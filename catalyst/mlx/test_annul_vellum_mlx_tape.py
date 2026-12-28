#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KPS / Annul Contributors
"""End-to-end integration tests for the Annul Apple Silicon / MLX executor & supervisor.

Verifies:
  1. Private 0600 MappedVerifyRows zero-copy mmap layout & permission enforcement.
  2. HuggingFace tokenizer.json -> 200,058-vocab Inkling2 GGUF v3 synthesizer.
  3. Full binary wide-tape protocol over AF_UNIX socketpair:
     - Kind::ready 4-word handshake
     - Cold cache miss (reused=0) -> park_request -> warm same-scope hit (reused>0)
     - Monotonic scope_id eviction on same lane -> fenced wipe (reused=0)
     - Kind::done wipe -> subsequent return cold (reused=0)
     - ready_prefix_pull, multi_draft, cohort, keep, settle_token, shutdown -> closed
  4. Live 2-process HTTP test against a real compiled macOS arm64 `annul_vellum_peer`
     (--peer-bin <path>): /health, /v1/models, buffered & streaming /v1/chat/completions,
     required tool call through NativeInklingConstraintOwner, and clean SIGTERM drain.
"""

from __future__ import annotations

import argparse
import array
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Optional

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from annul_vellum_mlx_executor import (  # noqa: E402
    COHORT_STRUCT,
    Kind,
    MAPPED_SLOT_BYTES,
    MappedVerifyRows,
    WIDE_MINI_VOCAB,
    _read_exact,
    read_header,
    write_empty,
    write_frame,
    write_i32_frame,
    write_u32_frame,
)
from annul_vellum_mlx_serve import synthesize_vocab_gguf_from_hf_dir  # noqa: E402


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def _gpt2_byte_pieces() -> list[str]:
    direct = [False] * 256
    for lo, hi in ((ord("!"), ord("~")), (0xA1, 0xAC), (0xAE, 0xFF)):
        for b in range(lo, hi + 1):
            direct[b] = True
    out: list[str] = []
    extra = 0
    for b in range(256):
        if direct[b]:
            out.append(chr(b))
        else:
            out.append(chr(0x100 + extra))
            extra += 1
    return out


def write_synthetic_inkling2_hf_dir(model_dir: Path) -> tuple[Path, dict[str, int]]:
    """Create a synthetic 200,058-token Inkling2 HF tokenizer.json and synthesize GGUF."""
    model_dir.mkdir(parents=True, exist_ok=True)
    bytes_256 = _gpt2_byte_pieces()
    vocab: dict[str, int] = {}
    for b, ch in enumerate(bytes_256):
        vocab[ch] = b

    gi = bytes_256[ord(" ")]
    extra_words = [
        "Hello",
        gi + "MLX",
        "read_file",
        "README",
        ".md",
        '{"name":"read_file","args":{"path":"README.md"}}',
    ]
    next_id = 256
    for w in extra_words:
        vocab[w] = next_id
        next_id += 1

    # Pad normal vocab to 199,998 (matching exact Vellum-v1 normal range 0..199997).
    while next_id < 199998:
        vocab[f"p{next_id}"] = next_id
        next_id += 1

    ctrl_names = {
        199998: "<|unused|>",
        199999: "<|endoftext|>",
        200000: "<|message_user|>",
        200001: "<|message_model|>",
        200002: "<|message_system|>",
        200003: "<|message_tool|>",
        200004: "<|content_text|>",
        200005: "<|content_image|>",
        200006: "<|content_model_end_sampling|>",
        200008: "<|content_thinking|>",
        200010: "<|end_message|>",
        200022: "<|content_tool_error|>",
        200024: "<|content_xml|>",
        200028: "<|begin_of_text|>",
        200049: "<|content_invoke_tool_json|>",
        200057: "<|content_invoke_tool_text|>",
    }
    added_tokens = []
    for cid in range(199998, WIDE_MINI_VOCAB):
        name = ctrl_names.get(cid, f"<|unused_{cid}|>")
        added_tokens.append({"id": cid, "content": name, "special": True})

    tok_json = {
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": ["r e", "re a", "rea d"],
        },
        "added_tokens": added_tokens,
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    gguf_path = synthesize_vocab_gguf_from_hf_dir(model_dir, model_dir / "vocab_only.gguf")
    ids = {
        "Hello": vocab["Hello"],
        " MLX": vocab[gi + "MLX"],
        "!": vocab["!"],
        "read_file": vocab["read_file"],
        "tool_json": vocab['{"name":"read_file","args":{"path":"README.md"}}'],
        "message_model": 200001,
        "content_text": 200004,
        "end_sampling": 200006,
        "end_message": 200010,
        "content_xml": 200024,
        "invoke_tool_json": 200049,
    }
    return gguf_path, ids


def test_mapped_verify_rows(tmp_dir: Path) -> None:
    p = tmp_dir / "mapped_test.bin"
    fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.fchmod(fd, 0o600)
    os.ftruncate(fd, 2 * MAPPED_SLOT_BYTES)
    os.close(fd)

    prod = MappedVerifyRows(producer=True, path=str(p))
    cons = MappedVerifyRows(producer=False, path=str(p))
    try:
        require(bool(prod) and prod.slots == 2, "producer must map 2 slots")
        require(bool(cons) and cons.slots == 2, "consumer must map 2 slots")

        row0 = array.array("f", [1.5, -2.25, 3.75, 0.5]).tobytes()
        row1 = array.array("f", [-9.0, 4.0, 2.0, 1.0]).tobytes()
        seq0 = prod.publish_slot(0, 101, row0)
        seq1 = prod.publish_slot(1, 202, row1)
        require(seq0 == 1 and seq1 == 1, "initial slot sequences must be 1")
        require(cons.view_slot(0, 101, seq0, 4) == row0, "slot 0 float32 payload round-trip")
        require(cons.view_slot(1, 202, seq1, 4) == row1, "slot 1 float32 payload round-trip")

        # Verify refusal on non-0600 permissions.
        os.chmod(p, 0o644)
        refused = False
        try:
            _ = MappedVerifyRows(producer=False, path=str(p))
        except RuntimeError:
            refused = True
        require(refused, "MappedVerifyRows must refuse non-0600 permissions")
    finally:
        prod.close()
        cons.close()
    print("PASS mapped_verify_rows (2-slot 0600 mmap round-trip + permission refusal)")


def test_binary_wide_tape_protocol(tmp_dir: Path) -> None:
    mapped_file = tmp_dir / "tape_mapped.bin"
    fd = os.open(str(mapped_file), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    os.fchmod(fd, 0o600)
    os.ftruncate(fd, 2 * MAPPED_SLOT_BYTES)
    os.close(fd)

    s_peer, s_exec = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    env = os.environ.copy()
    env["ANNUL_WIDE_MAPPED_ROWS"] = str(mapped_file)

    vocab_n = 64
    exec_script = THIS_DIR / "annul_vellum_mlx_executor.py"
    proc = subprocess.Popen(
        [
            sys.executable,
            str(exec_script),
            "--mock-vocab", str(vocab_n),
            "--lanes", "2",
            "--prompt-budget", "4096",
            "--draw-budget", "512",
            "--ready-words", "4",
            "--ready-cap", "2",
            "--mock-text-ids", "5,6,7",
        ],
        stdin=s_exec.fileno(),
        stdout=s_exec.fileno(),
        stderr=subprocess.PIPE,
        env=env,
        close_fds=True,
    )
    s_exec.close()

    rfile = s_peer.makefile("rb", buffering=0)
    wfile = s_peer.makefile("wb", buffering=0)
    try:
        # 1. Kind::ready 4-word handshake
        rid, kind, cnt = read_header(rfile)
        require(kind == Kind.READY and cnt == 4, f"expected 4-word READY, got {kind} cnt={cnt}")
        ready_words = struct.unpack("<4i", _read_exact(rfile, 16))
        require(ready_words == (4096, 2, 512, 2), f"unexpected READY words: {ready_words}")

        def encode_cache_prompt(lane: int, scope: int, toks: list[int]) -> list[int]:
            lo = struct.unpack("<i", struct.pack("<I", scope & 0xFFFFFFFF))[0]
            hi = struct.unpack("<i", struct.pack("<I", (scope >> 32) & 0xFFFFFFFF))[0]
            ln = struct.unpack("<i", struct.pack("<I", lane & 0xFFFFFFFF))[0]
            return [ln, lo, hi] + toks

        # 2. Cold cache_prompt on lane 1, scope 10 -> reused=0 -> prefill -> park_request
        prompt1 = [1, 2, 3, 4, 8, 9]
        write_i32_frame(wfile, Kind.CACHE_PROMPT, encode_cache_prompt(1, 10, prompt1), 101)
        rid, kind, cnt = read_header(rfile)
        require(rid == 101 and kind == Kind.CACHE_INFO and cnt == 1, "cold cache_info")
        (reused,) = struct.unpack("<i", _read_exact(rfile, 4))
        require(reused == 0, f"expected cold reused=0, got {reused}")

        # Exercise ready_prefix_pull on first 3 tokens, then prefill_more on next 2, then prefill_last
        write_u32_frame(wfile, Kind.READY_PREFIX_PULL, [0, 3], 101)
        rid, kind, cnt = read_header(rfile)
        require(rid == 101 and kind == Kind.READY_PREFIX_CURSOR and cnt == 1, "ready_prefix_cursor")
        (cur,) = struct.unpack("<I", _read_exact(rfile, 4))
        require(cur == 3, f"expected cursor=3, got {cur}")

        write_i32_frame(wfile, Kind.PREFILL_MORE, prompt1[3:5], 101)
        rid, kind, cnt = read_header(rfile)
        require(rid == 101 and kind == Kind.PREFIX_READY and cnt == 0, "prefix_ready")

        write_i32_frame(wfile, Kind.PREFILL_LAST, [prompt1[-1]], 101)
        rid, kind, cnt = read_header(rfile)
        require(rid == 101 and kind == Kind.LOGITS and cnt == vocab_n, "prefill_last logits")
        logits = struct.unpack(f"<{vocab_n}f", _read_exact(rfile, vocab_n * 4))
        require(max(range(vocab_n), key=lambda i: logits[i]) == 5, "first scripted argmax==5")

        # Park lane 1 under scope 10
        write_empty(wfile, Kind.PARK_REQUEST, 101)
        rid, kind, cnt = read_header(rfile)
        require(rid == 101 and kind == Kind.RELEASED and cnt == 0, "park released")

        # 3. Warm return on lane 1, SAME scope 10 with extended prompt -> reused == 6!
        prompt2 = prompt1 + [10, 11]
        write_i32_frame(wfile, Kind.CACHE_PROMPT, encode_cache_prompt(1, 10, prompt2), 102)
        rid, kind, cnt = read_header(rfile)
        require(rid == 102 and kind == Kind.CACHE_INFO and cnt == 1, "warm cache_info")
        (reused,) = struct.unpack("<i", _read_exact(rfile, 4))
        require(reused == 6, f"expected warm reused=6, got {reused}")

        # Open lane 2 concurrently (scope 20) to test Kind::multi_draft across 2 slots!
        prompt_l2 = [12, 13, 14]
        write_i32_frame(wfile, Kind.CACHE_PROMPT, encode_cache_prompt(2, 20, prompt_l2), 201)
        rid, kind, cnt = read_header(rfile)
        (reused_l2,) = struct.unpack("<i", _read_exact(rfile, 4))
        require(rid == 201 and kind == Kind.CACHE_INFO and reused_l2 == 0, "lane 2 cold")

        write_i32_frame(wfile, Kind.PREFILL_MORE, prompt2[6:7], 102)
        require(read_header(rfile) == (102, Kind.PREFIX_READY, 0), "lane 1 prefill_more")
        write_i32_frame(wfile, Kind.PREFILL_LAST, [prompt2[-1]], 102)
        require(read_header(rfile) == (102, Kind.LOGITS, vocab_n), "lane 1 prefill_last")
        _read_exact(rfile, vocab_n * 4)

        write_i32_frame(wfile, Kind.PREFILL_MORE, prompt_l2[:2], 201)
        require(read_header(rfile) == (201, Kind.PREFIX_READY, 0), "lane 2 prefill_more")
        write_i32_frame(wfile, Kind.PREFILL_LAST, [prompt_l2[-1]], 201)
        require(read_header(rfile) == (201, Kind.LOGITS, vocab_n), "lane 2 prefill_last")
        _read_exact(rfile, vocab_n * 4)

        # 2-owner Kind::multi_draft
        md_payload = COHORT_STRUCT.pack(102, 5, 0) + COHORT_STRUCT.pack(201, 5, 0)
        write_frame(wfile, Kind.MULTI_DRAFT, md_payload, 2, 102)
        for expected_owner in (102, 201):
            rid, kind, cnt = read_header(rfile)
            require(rid == expected_owner and kind == Kind.LOGITS and cnt == vocab_n, "multi_draft logits")
            _read_exact(rfile, vocab_n * 4)

        # keep + settle_token
        write_i32_frame(wfile, Kind.KEEP, [1], 102)
        require(read_header(rfile) == (102, Kind.SETTLED, 0), "keep settled")
        write_i32_frame(wfile, Kind.SETTLE_TOKEN, [1, 6], 102)
        require(read_header(rfile) == (102, Kind.LOGITS, vocab_n), "settle_token logits")
        _read_exact(rfile, vocab_n * 4)

        # Park lane 1 (scope 10) and DONE-wipe lane 2 (scope 20)
        write_empty(wfile, Kind.PARK_REQUEST, 102)
        require(read_header(rfile) == (102, Kind.RELEASED, 0), "park lane 1")
        write_empty(wfile, Kind.DONE, 201)
        require(read_header(rfile) == (201, Kind.RELEASED, 0), "done lane 2")

        # 4. Monotonic scope_id eviction on lane 1 (scope 11 != 10, SAME prompt) -> MUST be reused=0!
        write_i32_frame(wfile, Kind.CACHE_PROMPT, encode_cache_prompt(1, 11, prompt2), 103)
        rid, kind, cnt = read_header(rfile)
        (reused_evict,) = struct.unpack("<i", _read_exact(rfile, 4))
        require(rid == 103 and kind == Kind.CACHE_INFO and reused_evict == 0,
                f"scope eviction must wipe slot (got reused={reused_evict})")
        write_empty(wfile, Kind.DONE, 103)
        require(read_header(rfile) == (103, Kind.RELEASED, 0), "done lane 1")

        # 5. Lane 2 returned after Kind::DONE with SAME scope 20 -> MUST be reused=0!
        write_i32_frame(wfile, Kind.CACHE_PROMPT, encode_cache_prompt(2, 20, prompt_l2), 202)
        rid, kind, cnt = read_header(rfile)
        (reused_after_done,) = struct.unpack("<i", _read_exact(rfile, 4))
        require(rid == 202 and kind == Kind.CACHE_INFO and reused_after_done == 0,
                f"Kind::DONE must wipe slot (got reused={reused_after_done})")
        write_empty(wfile, Kind.DONE, 202)
        require(read_header(rfile) == (202, Kind.RELEASED, 0), "done lane 2 again")

        # 6. Graceful shutdown -> Kind::closed
        write_empty(wfile, Kind.SHUTDOWN, 1)
        require(read_header(rfile) == (1, Kind.CLOSED, 0), "shutdown closed")
    finally:
        wfile.close()
        rfile.close()
        s_peer.close()

    stderr_txt = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    rc = proc.wait(timeout=10.0)
    require(rc == 0, f"executor exited rc={rc}: {stderr_txt}")
    require("MLX_EXECUTOR_DRAINED" in stderr_txt, f"missing drain receipt: {stderr_txt}")
    print("PASS binary_wide_tape_protocol (ready4, cold/warm hit, scope wipe, done wipe, multi_draft, shutdown)")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, body: Optional[dict] = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _http_sse(url: str, body: dict) -> tuple[int, str]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        return resp.status, resp.read().decode("utf-8")


def test_live_2process_peer_integration(tmp_dir: Path, peer_bin: Path) -> None:
    gguf_path, ids = write_synthetic_inkling2_hf_dir(tmp_dir / "hf_inkling2")
    port = _find_free_port()

    text_seq = [ids["message_model"], ids["content_text"], ids["Hello"], ids[" MLX"], ids["!"], ids["end_message"], ids["end_sampling"]]
    tool_seq = [ids["message_model"], ids["read_file"], ids["invoke_tool_json"], ids["tool_json"], ids["end_message"], ids["end_sampling"]]

    serve_script = THIS_DIR / "annul_vellum_mlx_serve.py"
    start = lambda: subprocess.Popen(  # noqa: E731
        [
            sys.executable,
            str(serve_script),
            "--mock-vocab", str(WIDE_MINI_VOCAB),
            "--vocab-gguf", str(gguf_path),
            "--peer-bin", str(peer_bin),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--lanes", "2",
            "--model-name", "Inkling-2-Mini-Lean-MLX",
            "--mock-text-ids", ",".join(str(x) for x in text_seq),
            "--mock-tool-ids", ",".join(str(x) for x in tool_seq),
            "--mock-tool-trigger", str(ids["content_xml"]),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"

    def wait_healthy() -> None:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                status, payload = _http_json(f"{base}/health")
                if status == 200 and (payload.get("ok") is True or payload.get("status") in ("ok", "listening")):
                    return
            except Exception:
                time.sleep(0.1)
        require(False, "supervisor failed to reach HTTP 200 /health")

    proc = start()
    try:
        wait_healthy()

        # 1. GET /v1/models and GET /slots
        st, models = _http_json(f"{base}/v1/models")
        require(st == 200 and models["data"][0]["id"] == "Inkling-2-Mini-Lean-MLX",
                f"unexpected /v1/models: {models}")
        st, slots = _http_json(f"{base}/slots")
        require(st == 200 and isinstance(slots, list) and len(slots) == 2,
                f"unexpected /slots: {slots}")

        # 2. Buffered text completion
        st, resp = _http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "Inkling-2-Mini-Lean-MLX",
                "messages": [{"role": "user", "content": "Say hello."}],
                "temperature": 0.0,
                "max_tokens": 32,
                "stream": False,
            },
        )
        require(st == 200, f"buffered text status={st}")
        content = resp["choices"][0]["message"]["content"]
        require(content == "Hello MLX!", f"unexpected buffered text content={content!r}")

        # 3. Streaming SSE text completion
        st, sse_body = _http_sse(
            f"{base}/v1/chat/completions",
            {
                "model": "Inkling-2-Mini-Lean-MLX",
                "messages": [{"role": "user", "content": "Stream hello."}],
                "temperature": 0.0,
                "max_tokens": 32,
                "stream": True,
            },
        )
        require(st == 200 and "data: [DONE]" in sse_body, f"SSE stream failed: {sse_body!r}")
        joined = ""
        for line in sse_body.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                chunk = json.loads(line[6:])
                delta = chunk["choices"][0].get("delta", {})
                if isinstance(delta.get("content"), str):
                    joined += delta["content"]
        require(joined == "Hello MLX!", f"unexpected streamed content={joined!r}")

        # 4. Required tool call through NativeInklingConstraintOwner!
        st, tool_resp = _http_json(
            f"{base}/v1/chat/completions",
            {
                "model": "Inkling-2-Mini-Lean-MLX",
                "messages": [{"role": "user", "content": "Read README.md."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "description": "Read a file",
                            "parameters": {
                                "type": "object",
                                "properties": {"path": {"type": "string"}},
                                "required": ["path"],
                                "additionalProperties": False,
                            },
                        },
                    }
                ],
                "tool_choice": "required",
                "temperature": 0.0,
                "max_tokens": 64,
                "stream": False,
            },
        )
        require(st == 200, f"tool call status={st}")
        tc = tool_resp["choices"][0]["message"]["tool_calls"][0]
        require(tc["function"]["name"] == "read_file", f"unexpected tool name: {tc}")
        require(json.loads(tc["function"]["arguments"]) == {"path": "README.md"},
                f"unexpected tool args: {tc}")

        # 5. A second turn goes on from the kept first one, for its owner only
        def cached(owner: str, more: list[dict[str, str]]) -> int:
            st, r = _http_json(
                f"{base}/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "Tell me about the river. " * 8}, *more],
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "scope_key": owner,
                },
            )
            require(st == 200, f"turn status={st}")
            return int(r["usage"]["prompt_tokens_details"]["cached_tokens"])

        more = [{"role": "assistant", "content": "Hello MLX!"}, {"role": "user", "content": "And the lamp?"}]
        require(cached("his", []) == 0, "a first turn cannot have been kept")
        require(cached("hers", more) == 0, "she was given his page")
        require(cached("his", more) > 0, "his first turn was not kept")

        # 6. Clean SIGTERM drain
        proc.send_signal(signal.SIGTERM)
        _out, err = proc.communicate(timeout=15.0)
        require(proc.returncode == 0, f"supervisor exited rc={proc.returncode}\n{err}")
        require("ANNUL_MLX_SUPERVISOR_DRAINED status=[0, 0]" in err, f"missing clean drain:\n{err}")

        # 7. Without its model the whole server ends, instead of answering with errors
        proc = start()
        wait_healthy()
        subprocess.run(["pkill", "-KILL", "-P", str(proc.pid), "-f", "annul_vellum_mlx_executor"], check=True)
        _out, err = proc.communicate(timeout=15.0)
        require(proc.returncode != 0 and "ANNUL_MLX_EXECUTOR_GONE" in err, f"outlived its model:\n{err}")
        print("PASS live_2process_peer_integration (health, models, text, SSE, required tool, kept turn, drain, dead model)")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()


def test_hybrid_prompt_boundary_snapshot_rollback() -> None:
    """Verify prompt-boundary snapshot rollback reuses full Turn-1 prompt on untrimmable hybrid caches."""
    from annul_vellum_mlx_executor import AnnulMlxExecutor, MockMlxBackend

    class UntrimmableHybridBackend(MockMlxBackend):
        def trim_cache(self, cache: dict, drop_tokens: int) -> bool:
            return drop_tokens == 0

        def snapshot_cache(self, cache: dict) -> dict:
            return {
                "tokens": list(cache["tokens"]),
                "gen_step": cache["gen_step"],
                "use_tool": cache["use_tool"],
            }

        def restore_cache(self, cache: dict, snapshot: dict) -> bool:
            cache["tokens"] = list(snapshot["tokens"])
            cache["gen_step"] = snapshot["gen_step"]
            cache["use_tool"] = snapshot["use_tool"]
            return True

    backend = UntrimmableHybridBackend(vocab_size=32, scripted_text_ids=[20, 21, 22])
    ex = AnnulMlxExecutor(backend=backend, lanes=2)

    s_peer, s_exec = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    import threading

    def _run_exec() -> None:
        with s_exec.makefile("rb", buffering=0) as r, s_exec.makefile("wb", buffering=0) as w:
            ex.serve(r, w)
        s_exec.close()

    t = threading.Thread(target=_run_exec, daemon=True)
    t.start()
    try:
        rfile = s_peer.makefile("rb", buffering=0)
        wfile = s_peer.makefile("wb", buffering=0)
        rid, kind, cnt = read_header(rfile)
        require(kind == Kind.READY and cnt == 4, "hybrid READY")
        _read_exact(rfile, 16)

        def encode_cp(lane: int, scope: int, toks: list[int]) -> list[int]:
            lo = struct.unpack("<i", struct.pack("<I", scope & 0xFFFFFFFF))[0]
            hi = struct.unpack("<i", struct.pack("<I", (scope >> 32) & 0xFFFFFFFF))[0]
            return [lane, lo, hi] + toks

        # Turn 1: prompt [1..6], decode 2 thinking/reply tokens [20, 21], park under scope 42.
        p1 = [1, 2, 3, 4, 5, 6]
        write_i32_frame(wfile, Kind.CACHE_PROMPT, encode_cp(1, 42, p1), 1)
        require(read_header(rfile) == (1, Kind.CACHE_INFO, 1), "t1 cache_info")
        require(struct.unpack("<i", _read_exact(rfile, 4))[0] == 0, "t1 cold")
        write_i32_frame(wfile, Kind.PREFILL_MORE, p1[:-1], 1)
        require(read_header(rfile) == (1, Kind.PREFIX_READY, 0), "t1 prefill_more")
        write_i32_frame(wfile, Kind.PREFILL_LAST, [p1[-1]], 1)
        require(read_header(rfile) == (1, Kind.LOGITS, 32), "t1 prefill_last")
        _read_exact(rfile, 32 * 4)
        for tok in (20, 21):
            write_i32_frame(wfile, Kind.TOKEN, [tok], 1)
            require(read_header(rfile) == (1, Kind.LOGITS, 32), "t1 decode")
            _read_exact(rfile, 32 * 4)
        write_empty(wfile, Kind.PARK_REQUEST, 1)
        require(read_header(rfile) == (1, Kind.RELEASED, 0), "t1 park")

        # Turn 2: prompt diverges right after p1 (thinking stripped: [1..6, 30, 31]).
        # Even though trim_cache() is False, snapshot rollback must reuse all 6 tokens!
        p2 = p1 + [30, 31]
        write_i32_frame(wfile, Kind.CACHE_PROMPT, encode_cp(1, 42, p2), 2)
        require(read_header(rfile) == (2, Kind.CACHE_INFO, 1), "t2 cache_info")
        (reused,) = struct.unpack("<i", _read_exact(rfile, 4))
        require(reused == 6, f"expected snapshot rollback reused=6, got {reused}")
        require(ex.slots[0].cache["tokens"] == p1, "cache restored to exact prompt boundary")

        write_empty(wfile, Kind.SHUTDOWN, 1)
        require(read_header(rfile) == (1, Kind.CLOSED, 0), "hybrid shutdown")
        rfile.close()
        wfile.close()
    finally:
        s_peer.close()
        t.join(timeout=5.0)
    print("PASS hybrid_prompt_boundary_snapshot_rollback (untrimmable cache reuses full Turn-1 prompt)")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Test Annul Apple Silicon / MLX wide-tape executor & supervisor")
    ap.add_argument("--peer-bin", type=str, default="", help="Optional compiled macOS arm64 annul_vellum_peer binary for live 2-process HTTP test")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    tmp_dir = Path(tempfile.mkdtemp(prefix="annul_mlx_test_"))
    try:
        test_mapped_verify_rows(tmp_dir)
        test_binary_wide_tape_protocol(tmp_dir)
        test_hybrid_prompt_boundary_snapshot_rollback()
        if args.peer_bin:
            test_live_2process_peer_integration(tmp_dir, Path(args.peer_bin))
        print("ANNUL_VELLUM_MLX_TAPE_TESTS_PASS")
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
