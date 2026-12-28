#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KPS / Annul Contributors
"""Clean-room Apache-2.0 supervisor for Annul on Apple Silicon / MLX.

Creates the private AF_UNIX socketpair, 0600 MappedVerifyRows scratch slab, and
HMAC key pipe, synthesizes a vocab-only GGUF v3 header directly from an MLX
model's `tokenizer.json` when no `.gguf` vocab is supplied, launches native
macOS arm64 `annul_vellum_peer` + `annul_vellum_mlx_executor.py`, and drains
cleanly on SIGTERM/SIGINT.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional


MAPPED_SLOT_BYTES = 24 + (1 << 20) * 4  # 4,194,328 bytes/slot
DEFAULT_MLX_VENV_PYTHON = "~/venvs/mlx-inkling2/bin/python3"


# ---------------------------------------------------------------------------
# Pure-Python HuggingFace tokenizer.json -> Vocab-Only GGUF v3 Synthesizer
# ---------------------------------------------------------------------------

def _gguf_str(buf: bytearray, s: str) -> None:
    raw = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(raw)))
    buf.extend(raw)


def _gguf_kv_str(buf: bytearray, key: str, val: str) -> None:
    _gguf_str(buf, key)
    buf.extend(struct.pack("<I", 8))
    _gguf_str(buf, val)


def _gguf_kv_u32(buf: bytearray, key: str, val: int) -> None:
    _gguf_str(buf, key)
    buf.extend(struct.pack("<II", 4, val))


def _gguf_kv_bool(buf: bytearray, key: str, val: bool) -> None:
    _gguf_str(buf, key)
    buf.extend(struct.pack("<IB", 7, 1 if val else 0))


def _gguf_kv_str_array(buf: bytearray, key: str, vals: list[str]) -> None:
    _gguf_str(buf, key)
    buf.extend(struct.pack("<IIQ", 9, 8, len(vals)))
    for s in vals:
        _gguf_str(buf, s)


def _gguf_kv_i32_array(buf: bytearray, key: str, vals: list[int]) -> None:
    _gguf_str(buf, key)
    buf.extend(struct.pack("<IIQ", 9, 5, len(vals)))
    buf.extend(struct.pack(f"<{len(vals)}i", *vals))


def synthesize_vocab_gguf_from_hf_dir(model_dir: Path, out_path: Path) -> Path:
    """Convert a HuggingFace/MLX `tokenizer.json` into a vocab-only GGUF v3 file
    consumable directly by `annul_vellum_peer` (zero weights, ~10 MB)."""
    tok_json_path = model_dir / "tokenizer.json"
    if not tok_json_path.is_file():
        raise FileNotFoundError(f"missing tokenizer.json in {model_dir}")

    data = json.loads(tok_json_path.read_text(encoding="utf-8"))
    model_obj = data.get("model", {})
    vocab_map: dict[str, int] = model_obj.get("vocab", {})
    added_tokens: list[dict] = data.get("added_tokens", [])
    raw_merges = model_obj.get("merges", [])

    max_id = max(vocab_map.values(), default=-1)
    for tok in added_tokens:
        max_id = max(max_id, int(tok["id"]))
    n_vocab = max_id + 1
    if n_vocab <= 0:
        raise ValueError("tokenizer.json contains empty vocabulary")

    tokens = [""] * n_vocab
    token_types = [1] * n_vocab  # 1 = NORMAL
    for piece, idx in vocab_map.items():
        tokens[int(idx)] = piece
    for tok in added_tokens:
        idx = int(tok["id"])
        tokens[idx] = tok["content"]
        token_types[idx] = 3 if tok.get("special", False) else 4  # 3=CONTROL, 4=USER_DEFINED

    merges: list[str] = []
    for m in raw_merges:
        if isinstance(m, str):
            merges.append(m)
        elif isinstance(m, (list, tuple)) and len(m) == 2:
            merges.append(f"{m[0]} {m[1]}")

    # Locate Inkling2 canonical EOS/EOT and PAD IDs.
    piece_to_id = {p: i for i, p in enumerate(tokens)}
    eos_id = piece_to_id.get("<|content_model_end_sampling|>", 200006)
    pad_id = piece_to_id.get("<|endoftext|>", 199999)

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 0, 11))  # version=3, n_tensors=0, n_kv=11
    _gguf_kv_str(buf, "tokenizer.ggml.model", "gpt2")
    _gguf_kv_str(buf, "tokenizer.ggml.pre", "inkling2")
    _gguf_kv_str_array(buf, "tokenizer.ggml.tokens", tokens)
    _gguf_kv_i32_array(buf, "tokenizer.ggml.token_type", token_types)
    _gguf_kv_str_array(buf, "tokenizer.ggml.merges", merges)
    _gguf_kv_u32(buf, "tokenizer.ggml.eos_token_id", eos_id)
    _gguf_kv_u32(buf, "tokenizer.ggml.eot_token_id", eos_id)
    _gguf_kv_u32(buf, "tokenizer.ggml.padding_token_id", pad_id)
    _gguf_kv_bool(buf, "tokenizer.ggml.add_bos_token", False)
    _gguf_kv_bool(buf, "tokenizer.ggml.add_eos_token", False)
    _gguf_kv_bool(buf, "tokenizer.ggml.clean_spaces", False)

    tmp_path = out_path.with_suffix(".gguf.tmp")
    tmp_path.write_bytes(buf)
    os.replace(tmp_path, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Supervisor Process Management
# ---------------------------------------------------------------------------

def _create_private_mapped_file(directory: Path, lanes: int) -> Path:
    path = directory / f"annul_mlx_mapped_{os.getpid()}.bin"
    fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.ftruncate(fd, lanes * MAPPED_SLOT_BYTES)
    finally:
        os.close(fd)
    return path


def _resolve_executor_python(explicit: Optional[str], use_real_mlx: bool) -> str:
    if explicit:
        return explicit
    if use_real_mlx:
        venv_py = Path(os.path.expanduser(DEFAULT_MLX_VENV_PYTHON))
        if venv_py.is_file() and os.access(venv_py, os.X_OK):
            return str(venv_py)
    return sys.executable


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Launch 100% Apache-2.0 Annul peer + Apple Silicon MLX executor"
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", "--model-dir", dest="model", type=str, help="Path to MLX model directory (inkling2_loop)")
    src.add_argument("--mock-vocab", type=int, help="Run synthetic zero-weight executor with vocab size")
    ap.add_argument("--vocab-gguf", type=str, default="", help="Optional vocab-only GGUF path (auto-built from tokenizer.json if omitted)")
    ap.add_argument("--peer-bin", type=str, required=True, help="Path to compiled macOS arm64 annul_vellum_peer binary")
    ap.add_argument("--python", type=str, default="", help="Python interpreter for MLX executor (defaults to ~/venvs/mlx-inkling2 when --model is set)")
    ap.add_argument("--host", type=str, default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8145, help="HTTP listen port (default: 8145)")
    ap.add_argument("--lanes", type=int, default=2, help="Managed concurrency lanes (2..8)")
    ap.add_argument("--model-name", type=str, default="Inkling-2-Mini-Lean-MLX", help="Public OpenAI /v1/models ID")
    ap.add_argument("--prompt-budget", type=int, default=32768, help="Admitted prompt token budget")
    ap.add_argument("--draw-budget", type=int, default=4096, help="Admitted max decode tokens per request")
    ap.add_argument("--prefill-chunk", type=int, default=512, help="MLX prefill chunk size")
    ap.add_argument("--audience", type=str, default="annul-mlx-local", help="Signed scope audience")
    ap.add_argument("--kid", type=str, default="local-k1", help="Signed scope key ID")
    ap.add_argument("--mac-secret-file", type=str, default="", help="Optional path to 32..128-byte HMAC secret file (ephemeral random key if omitted)")
    ap.add_argument("--mock-text-ids", type=str, default="", help="Forwarded to executor in --mock-vocab mode")
    ap.add_argument("--mock-tool-ids", type=str, default="", help="Forwarded to executor in --mock-vocab mode")
    ap.add_argument("--mock-tool-trigger", type=int, default=-1, help="Forwarded to executor in --mock-vocab mode")
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if not (2 <= args.lanes <= 8):
        raise ValueError("--lanes must be in 2..8 for --http-managed mode")

    peer_bin = Path(args.peer_bin)
    if not peer_bin.is_file():
        raise FileNotFoundError(f"annul_vellum_peer binary not found: {peer_bin}")

    executor_script = Path(__file__).resolve().parent / "annul_vellum_mlx_executor.py"
    if not executor_script.is_file():
        raise FileNotFoundError(f"annul_vellum_mlx_executor.py not found: {executor_script}")

    run_dir = Path(tempfile.mkdtemp(prefix="annul_mlx_serve_"))
    os.chmod(run_dir, 0o700)

    peer_proc: Optional[subprocess.Popen] = None
    exec_proc: Optional[subprocess.Popen] = None
    peer_sock: Optional[socket.socket] = None
    exec_sock: Optional[socket.socket] = None

    try:
        if args.vocab_gguf:
            vocab_gguf = Path(args.vocab_gguf)
        elif args.model:
            vocab_gguf = synthesize_vocab_gguf_from_hf_dir(
                Path(args.model), run_dir / "vocab_only.gguf"
            )
        else:
            raise ValueError("--vocab-gguf is required when using --mock-vocab")

        mapped_path = _create_private_mapped_file(run_dir, args.lanes)
        peer_sock, exec_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)

        # Create 32..128-byte HMAC secret pipe for VellumHopVerifier.
        if args.mac_secret_file:
            secret_bytes = Path(args.mac_secret_file).read_bytes()
            if not (32 <= len(secret_bytes) <= 128):
                raise ValueError("--mac-secret-file must contain 32..128 raw bytes")
        else:
            secret_bytes = secrets.token_bytes(32)
        mac_r, mac_w = os.pipe()
        os.write(mac_w, secret_bytes)
        os.close(mac_w)

        env = os.environ.copy()
        env["ANNUL_WIDE_MAPPED_ROWS"] = str(mapped_path)
        env["ANNUL_WIDE_ELASTIC_LANES"] = "on"
        env["ANNUL_WIDE_MIXA_MIXED_GPU_FRAME"] = "on"

        exec_python = _resolve_executor_python(args.python or None, use_real_mlx=bool(args.model))
        exec_cmd = [
            exec_python,
            str(executor_script),
            "--lanes", str(args.lanes),
            "--prompt-budget", str(args.prompt_budget),
            "--draw-budget", str(args.draw_budget),
            "--ready-words", "4",
            "--ready-cap", "2",
            "--prefill-chunk", str(args.prefill_chunk),
        ]
        if args.model:
            exec_cmd.extend(["--model", args.model])
        else:
            exec_cmd.extend(["--mock-vocab", str(args.mock_vocab)])
            if args.mock_text_ids:
                exec_cmd.extend(["--mock-text-ids", args.mock_text_ids])
            if args.mock_tool_ids:
                exec_cmd.extend(["--mock-tool-ids", args.mock_tool_ids])
            if args.mock_tool_trigger >= 0:
                exec_cmd.extend(["--mock-tool-trigger", str(args.mock_tool_trigger)])

        peer_cmd = [
            str(peer_bin),
            str(vocab_gguf),
            "-",
            "--http-managed",
            str(args.port),
            args.model_name,
            args.audience,
            args.kid,
            str(mac_r),
            str(args.lanes),
            args.host,
        ]

        exec_proc = subprocess.Popen(
            exec_cmd,
            stdin=exec_sock.fileno(),
            stdout=exec_sock.fileno(),
            stderr=sys.stderr,
            env=env,
            close_fds=True,
        )
        peer_proc = subprocess.Popen(
            peer_cmd,
            stdin=peer_sock.fileno(),
            stdout=peer_sock.fileno(),
            stderr=sys.stderr,
            env=env,
            pass_fds=(mac_r,),
            close_fds=True,
        )
        os.close(mac_r)
        peer_sock.close()
        exec_sock.close()
        peer_sock = None
        exec_sock = None

        stopping = False

        def _handle_signal(signum: int, _frame: object) -> None:
            nonlocal stopping
            if stopping:
                return
            stopping = True
            if peer_proc is not None and peer_proc.poll() is None:
                peer_proc.send_signal(signal.SIGTERM)

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        # Either one gone ends the other: without its model the HTTP side could only answer with errors.
        while peer_proc.poll() is None and exec_proc.poll() is None:
            time.sleep(0.2)
        try:
            peer_rc = peer_proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            sys.stderr.write(f"ANNUL_MLX_EXECUTOR_GONE rc={exec_proc.returncode}, stopping\n")
            peer_proc.terminate()
            peer_rc = peer_proc.wait()
        try:
            exec_rc = exec_proc.wait(timeout=15.0)
        except subprocess.TimeoutExpired:
            exec_proc.terminate()
            exec_rc = exec_proc.wait(timeout=5.0)

        sys.stderr.write(f"ANNUL_MLX_SUPERVISOR_DRAINED status=[{peer_rc}, {exec_rc}]\n")
        sys.stderr.flush()
        return 0 if (peer_rc == 0 and exec_rc == 0) else 1
    finally:
        if peer_sock is not None:
            peer_sock.close()
        if exec_sock is not None:
            exec_sock.close()
        for proc in (peer_proc, exec_proc):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
        shutil.rmtree(run_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
