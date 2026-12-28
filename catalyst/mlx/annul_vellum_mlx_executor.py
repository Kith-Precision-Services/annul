#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KPS / Annul Contributors
"""Clean-room Apple Silicon / MLX executor for the Annul binary wide-tape protocol.

Speaks the exact binary wide-tape protocol and private 0600 MappedVerifyRows
zero-copy mmap contract used by `annul_vellum_peer`, backed by Apple Silicon
MLX (`mlx` + `mlx_lm`) or a deterministic `--mock-vocab` backend for zero-weight
CI and integration tests.
"""

from __future__ import annotations

import argparse
import array
import enum
import mmap
import os
import stat
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Optional


# ---------------------------------------------------------------------------
# Binary Wide-Tape Wire Constants (byte-for-byte compatible with annul_vellum_peer)
# ---------------------------------------------------------------------------

TAPE_GENERATION = 0x57494445
DEFAULT_REQUEST_ID = 1
MANAGED_LANE_CEILING = 8
MAX_ELEMENTS = 1 << 20
WIDE_MINI_VOCAB = 200058
PAIRED_PREFIX_ROWS = 2048
PAIRED_PREFIX_HEADER_WORDS = 8
PAIRED_PREFIX_WORDS = PAIRED_PREFIX_HEADER_WORDS + 2 * PAIRED_PREFIX_ROWS
READY_PREFIX_VERSION = 1
MIXED_GPU_FRAME_VERSION = 2

HEADER_STRUCT = struct.Struct("<QQII")  # generation_id, request_id, kind, count
COHORT_STRUCT = struct.Struct("<QiI")   # request_id, token, reserved
PROPOSAL_MASS_STRUCT = struct.Struct("<if")  # token, probability
STAMP_STRUCT = struct.Struct("<QQQ")    # request_id, sequence, count
MAPPED_SLOT_BYTES = STAMP_STRUCT.size + MAX_ELEMENTS * 4  # 4,194,328 bytes


class Kind(enum.IntEnum):
    PROMPT = 1
    LOGITS = 2
    TOKEN = 3
    DONE = 4
    RELEASED = 5
    READY = 6
    PROPOSALS = 7
    VERIFY_ROWS = 8
    KEEP = 9
    SETTLED = 10
    PLAIN_TOKEN = 11
    SHUTDOWN = 12
    CLOSED = 13
    PREFILL_BEGIN = 14
    PREFILL_MORE = 15
    PREFILL_LAST = 16
    PREFIX_READY = 17
    COHORT = 18
    CACHE_PROMPT = 19
    CACHE_INFO = 20
    PARK_REQUEST = 21
    PREFILL_SEAL = 22
    SETTLE_TOKEN = 23
    SAMPLED_PROPOSALS = 24
    PROPOSAL_SUPPORT = 25
    MAPPED_VERIFY_ROWS = 26
    PAIRED_PREFIX = 27
    READY_PREFIX_PULL = 28
    READY_PREFIX_CURSOR = 29
    MULTI_DRAFT = 30


# ---------------------------------------------------------------------------
# Zero-Copy Private 0600 MappedVerifyRows Producer / Consumer
# ---------------------------------------------------------------------------

class MappedVerifyRows:
    """Private 0600 1..8-slot shared-memory logit slab (4,194,328 B/slot)."""

    SLOT_BYTES = MAPPED_SLOT_BYTES

    def __init__(self, producer: bool, path: Optional[str] = None) -> None:
        self._producer = producer
        self._mm: Optional[mmap.mmap] = None
        self._slots = 0
        self._sequence = [0] * MANAGED_LANE_CEILING

        target = path if path is not None else os.environ.get("ANNUL_WIDE_MAPPED_ROWS", "")
        if not target:
            return
        if not target.startswith("/"):
            raise ValueError("mapped verify scratch path must be absolute")

        flags = (os.O_RDWR if producer else os.O_RDONLY) | os.O_CLOEXEC | os.O_NOFOLLOW
        fd = os.open(target, flags)
        try:
            st = os.fstat(fd)
            size = st.st_size
            nslots = size // self.SLOT_BYTES if (size >= self.SLOT_BYTES and size % self.SLOT_BYTES == 0) else 0
            private_ok = (
                1 <= nslots <= MANAGED_LANE_CEILING
                and stat.S_ISREG(st.st_mode)
                and st.st_uid == os.geteuid()
                and (st.st_mode & 0o777) == 0o600
                and st.st_nlink == 1
            )
            if not private_ok:
                raise RuntimeError("mapped verify scratch file failed 0600 ownership/size check")
            access = mmap.ACCESS_WRITE if producer else mmap.ACCESS_READ
            self._mm = mmap.mmap(fd, nslots * self.SLOT_BYTES, mmap.MAP_SHARED, access=access)
            self._slots = nslots
        finally:
            os.close(fd)

    def __bool__(self) -> bool:
        return self._mm is not None

    @property
    def slots(self) -> int:
        return self._slots

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
            self._slots = 0

    def publish_slot(self, slot: int, request_id: int, logits_f32: bytes | memoryview) -> int:
        if self._mm is None or not self._producer:
            raise RuntimeError("MappedVerifyRows not open as producer")
        n_bytes = len(logits_f32)
        if n_bytes == 0 or (n_bytes % 4) != 0:
            raise ValueError("logits buffer must be non-empty float32 aligned")
        count = n_bytes // 4
        if not (0 <= slot < self._slots) or request_id <= 0 or count > MAX_ELEMENTS:
            raise ValueError("invalid mapped verify publish arguments")

        base = slot * self.SLOT_BYTES
        seq = self._sequence[slot] + 1
        self._sequence[slot] = seq
        data_off = base + STAMP_STRUCT.size
        self._mm[data_off : data_off + n_bytes] = logits_f32
        self._mm[base : base + STAMP_STRUCT.size] = STAMP_STRUCT.pack(request_id, seq, count)
        return seq

    def view_slot(self, slot: int, request_id: int, sequence: int, count: int) -> bytes:
        if self._mm is None or self._producer:
            raise RuntimeError("MappedVerifyRows not open as consumer")
        if (
            not (0 <= slot < self._slots)
            or request_id <= 0
            or sequence != self._sequence[slot] + 1
            or count <= 0
            or count > MAX_ELEMENTS
        ):
            raise ValueError("invalid mapped verify view arguments")

        base = slot * self.SLOT_BYTES
        req_id, seq, cnt = STAMP_STRUCT.unpack(self._mm[base : base + STAMP_STRUCT.size])
        if req_id != request_id or seq != sequence or cnt != count:
            raise RuntimeError("mapped verify stamp mismatch")
        self._sequence[slot] = seq
        data_off = base + STAMP_STRUCT.size
        return bytes(self._mm[data_off : data_off + count * 4])


# ---------------------------------------------------------------------------
# Binary Tape Framing Helpers
# ---------------------------------------------------------------------------

def _read_exact(stream: BinaryIO, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("short read on binary wide tape")
        buf.extend(chunk)
    return bytes(buf)


def read_header(stream: BinaryIO) -> tuple[int, Kind, int]:
    raw = _read_exact(stream, HEADER_STRUCT.size)
    gen_id, req_id, kind_val, count = HEADER_STRUCT.unpack(raw)
    if gen_id != TAPE_GENERATION or req_id == 0:
        raise RuntimeError(f"invalid wide tape header gen={gen_id:#x} req={req_id}")
    return req_id, Kind(kind_val), count


def write_frame(stream: BinaryIO, kind: Kind, payload: bytes | memoryview, count: int, request_id: int) -> None:
    stream.write(HEADER_STRUCT.pack(TAPE_GENERATION, request_id, int(kind), count))
    if payload:
        stream.write(payload)
    stream.flush()


def write_i32_frame(stream: BinaryIO, kind: Kind, values: list[int], request_id: int) -> None:
    payload = struct.pack(f"<{len(values)}i", *values) if values else b""
    write_frame(stream, kind, payload, len(values), request_id)


def write_u32_frame(stream: BinaryIO, kind: Kind, values: list[int], request_id: int) -> None:
    payload = struct.pack(f"<{len(values)}I", *values) if values else b""
    write_frame(stream, kind, payload, len(values), request_id)


def write_u64_frame(stream: BinaryIO, kind: Kind, values: list[int], request_id: int) -> None:
    payload = struct.pack(f"<{len(values)}Q", *values) if values else b""
    write_frame(stream, kind, payload, len(values), request_id)


def write_empty(stream: BinaryIO, kind: Kind, request_id: int) -> None:
    write_frame(stream, kind, b"", 0, request_id)


def decode_cache_address(words: tuple[int, ...]) -> tuple[int, int]:
    lane = words[0] & 0xFFFFFFFF
    lo = words[1] & 0xFFFFFFFF
    hi = words[2] & 0xFFFFFFFF
    return lane, lo | (hi << 32)


def decode_paired_prefix(words: tuple[int, ...], leading_req: int) -> list[tuple[int, int, list[int]]]:
    if len(words) != PAIRED_PREFIX_WORDS:
        raise RuntimeError("invalid paired_prefix payload length")
    spans: list[tuple[int, int, list[int]]] = []
    for i in range(2):
        h = i * 4
        req_id = (words[h] & 0xFFFFFFFF) | ((words[h + 1] & 0xFFFFFFFF) << 32)
        pos = words[h + 2] & 0xFFFFFFFF
        n_rows = words[h + 3] & 0xFFFFFFFF
        if req_id == 0 or n_rows != PAIRED_PREFIX_ROWS:
            raise RuntimeError("invalid paired_prefix span header")
        tok_start = PAIRED_PREFIX_HEADER_WORDS + i * PAIRED_PREFIX_ROWS
        spans.append((req_id, pos, list(words[tok_start : tok_start + PAIRED_PREFIX_ROWS])))
    if spans[0][0] != leading_req or spans[0][0] == spans[1][0]:
        raise RuntimeError("invalid paired_prefix owner identities")
    return spans


# ---------------------------------------------------------------------------
# Backend Abstractions: Real Apple Silicon MLX & Deterministic Mock
# ---------------------------------------------------------------------------

class BaseModelBackend:
    """Abstract per-slot prefill/decode backend."""

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size

    def create_cache(self) -> Any:
        raise NotImplementedError

    def trim_cache(self, cache: Any, drop_tokens: int) -> bool:
        """Trim `drop_tokens` from the tail of `cache`. Returns False if untrimmable."""
        raise NotImplementedError

    def snapshot_cache(self, cache: Any) -> Any:
        """Optionally capture an exact rollback snapshot at a prompt boundary."""
        return None

    def restore_cache(self, cache: Any, snapshot: Any) -> bool:
        """Restore a snapshot captured by `snapshot_cache`."""
        return False

    def clear_device_cache(self) -> None:
        pass

    def peak_metal_gb(self) -> float:
        return 0.0

    def active_metal_gb(self) -> float:
        return 0.0

    def prefill_chunk(self, cache: Any, tokens: list[int]) -> None:
        raise NotImplementedError

    def eval_token(self, cache: Any, token: int) -> bytes:
        """Evaluate one token and return float32[vocab_size] bytes."""
        raise NotImplementedError


class MockMlxBackend(BaseModelBackend):
    """Deterministic zero-weight backend for CI & 2-process socketpair tests.

    Emits a scripted valid Inkling 2 response sequence (either text or tool call
    depending on prompt trigger tokens) so real `annul_vellum_peer` can be tested
    end-to-end without loading a 13 GB checkpoint.
    """

    def __init__(
        self,
        vocab_size: int = WIDE_MINI_VOCAB,
        scripted_text_ids: Optional[list[int]] = None,
        scripted_tool_ids: Optional[list[int]] = None,
        tool_detect_token: Optional[int] = None,
    ) -> None:
        super().__init__(vocab_size)
        self._text_ids = scripted_text_ids or [200001, 200004, 100, 200010, 200006]
        self._tool_ids = scripted_tool_ids
        self._tool_detect_token = tool_detect_token
        self._base_row = array.array("f", [-12.0]) * vocab_size

    def create_cache(self) -> dict[str, Any]:
        return {"tokens": [], "gen_step": 0, "use_tool": False}

    def trim_cache(self, cache: Any, drop_tokens: int) -> bool:
        if drop_tokens < 0 or drop_tokens > len(cache["tokens"]):
            return False
        if drop_tokens > 0:
            del cache["tokens"][-drop_tokens:]
        cache["gen_step"] = 0
        return True

    def prefill_chunk(self, cache: Any, tokens: list[int]) -> None:
        cache["tokens"].extend(tokens)
        cache["gen_step"] = 0  # a new prompt, a new answer
        if self._tool_detect_token is not None and self._tool_detect_token in tokens:
            cache["use_tool"] = True

    def eval_token(self, cache: Any, token: int) -> bytes:
        cache["tokens"].append(token)
        if self._tool_detect_token is not None and token == self._tool_detect_token:
            cache["use_tool"] = True
        seq = self._tool_ids if (cache["use_tool"] and self._tool_ids) else self._text_ids
        step = cache["gen_step"]
        target = seq[min(step, len(seq) - 1)]
        cache["gen_step"] = step + 1

        row = array.array("f", self._base_row)
        if 0 <= target < self.vocab_size:
            row[target] = 12.0
        # Add a modest runner-up token for stochastic/min-p tests.
        runner = (target + 1) % self.vocab_size
        row[runner] = -2.0
        return row.tobytes()


class RealMlxBackend(BaseModelBackend):
    """Apple Silicon MLX Metal backend using mlx_lm (inkling2_loop native)."""

    def __init__(self, model_dir: str, vocab_size: int = WIDE_MINI_VOCAB, prefill_chunk: int = 512) -> None:
        super().__init__(vocab_size)
        import mlx.core as mx
        import mlx_lm
        from mlx_lm.models import cache as mlx_cache

        self._mx = mx
        self._mlx_cache = mlx_cache
        self._prefill_chunk = max(1, prefill_chunk)

        t0 = time.monotonic()
        model_path = Path(model_dir)
        # Prefer strict load when available via mlx_lm.utils.load_model.
        try:
            from mlx_lm.utils import load_model

            self._model, _config = load_model(model_path, lazy=False, strict=True)
        except TypeError:
            self._model, _ = mlx_lm.load(str(model_path))
        dt = time.monotonic() - t0
        sys.stderr.write(
            f"MLX_MODEL_LOADED path={model_dir} vocab={vocab_size} load_s={dt:.2f} "
            f"active_metal_gb={self.active_metal_gb():.3f} peak_metal_gb={self.peak_metal_gb():.3f}\n"
        )
        sys.stderr.flush()

    def create_cache(self) -> Any:
        return self._mlx_cache.make_prompt_cache(self._model)

    def trim_cache(self, cache: Any, drop_tokens: int) -> bool:
        if drop_tokens == 0:
            return True
        if drop_tokens < 0 or cache is None:
            return False
        if not self._mlx_cache.can_trim_prompt_cache(cache):
            return False
        trimmed = self._mlx_cache.trim_prompt_cache(cache, drop_tokens)
        return trimmed == drop_tokens

    def _snapshot_entry(self, entry: Any) -> Any:
        mx = self._mx
        mc = self._mlx_cache
        if isinstance(entry, mc.CacheList):
            return ("list", [self._snapshot_entry(sub) for sub in entry.caches])
        if isinstance(entry, mc.RotatingKVCache):
            return (
                "rkv",
                mx.array(entry.keys) if entry.keys is not None else None,
                mx.array(entry.values) if entry.values is not None else None,
                int(entry.offset),
                int(entry._idx),
            )
        if isinstance(entry, mc.KVCache):
            # KVCache only appends at [offset:] and reads [:offset]; O(1) offset rollback.
            return ("kv", int(entry.offset))
        if isinstance(entry, mc.ArraysCache):
            return (
                "arr",
                [mx.array(x) if x is not None else None for x in entry.cache],
                mx.array(entry.left_padding) if entry.left_padding is not None else None,
                mx.array(entry.lengths) if entry.lengths is not None else None,
            )
        return None

    def _restore_entry(self, entry: Any, snap: Any) -> bool:
        if snap is None:
            return False
        mx = self._mx
        mc = self._mlx_cache
        tag = snap[0]
        if tag == "list" and isinstance(entry, mc.CacheList):
            subs = snap[1]
            if len(subs) != len(entry.caches):
                return False
            return all(self._restore_entry(sub, s) for sub, s in zip(entry.caches, subs))
        if tag == "rkv" and isinstance(entry, mc.RotatingKVCache):
            _, k, v, off, idx = snap
            entry.keys = mx.array(k) if k is not None else None
            entry.values = mx.array(v) if v is not None else None
            entry.offset = off
            entry._idx = idx
            return True
        if tag == "kv" and isinstance(entry, mc.KVCache):
            _, off = snap
            if off > entry.offset:
                return False
            entry.offset = off
            return True
        if tag == "arr" and isinstance(entry, mc.ArraysCache):
            _, arrs, lp, lengths = snap
            entry.cache = [mx.array(x) if x is not None else None for x in arrs]
            entry.left_padding = mx.array(lp) if lp is not None else None
            entry.lengths = mx.array(lengths) if lengths is not None else None
            return True
        return False

    def snapshot_cache(self, cache: Any) -> Any:
        if cache is None:
            return None
        snaps = [self._snapshot_entry(entry) for entry in cache]
        if any(s is None for s in snaps):
            return None
        return snaps

    def restore_cache(self, cache: Any, snapshot: Any) -> bool:
        if cache is None or snapshot is None or len(cache) != len(snapshot):
            return False
        return all(self._restore_entry(entry, snap) for entry, snap in zip(cache, snapshot))

    def clear_device_cache(self) -> None:
        self._mx.clear_cache()

    def peak_metal_gb(self) -> float:
        return float(self._mx.get_peak_memory()) / 1e9

    def active_metal_gb(self) -> float:
        return float(self._mx.get_active_memory()) / 1e9

    def prefill_chunk(self, cache: Any, tokens: list[int]) -> None:
        mx = self._mx
        for off in range(0, len(tokens), self._prefill_chunk):
            sub = tokens[off : off + self._prefill_chunk]
            inp = mx.array([sub], dtype=mx.int32)
            _ = self._model(inp, cache=cache)
            mx.eval([c.state for c in cache])

    def eval_token(self, cache: Any, token: int) -> bytes:
        mx = self._mx
        inp = mx.array([[token]], dtype=mx.int32)
        logits = self._model(inp, cache=cache)
        row = logits[0, -1, : self.vocab_size].astype(mx.float32)
        mx.eval(row, [c.state for c in cache])
        return memoryview(row).tobytes()


# ---------------------------------------------------------------------------
# Per-Slot Cache State & Wide-Tape Executor Loop
# ---------------------------------------------------------------------------

@dataclass
class SlotState:
    slot_idx: int
    scope_id: int = 0
    active_request_id: Optional[int] = None
    sealed: bool = False
    tokens: list[int] = field(default_factory=list)
    pending_prompt: list[int] = field(default_factory=list)
    cache: Any = None
    prompt_snap_len: int = 0
    prompt_snap: Any = None
    last_used: int = 0


class AnnulMlxExecutor:
    """Multi-slot wide-tape executor with monotonic scope_id LRU custody."""

    def __init__(
        self,
        backend: BaseModelBackend,
        lanes: int = 2,
        prompt_budget: int = 32768,
        draw_budget: int = 4096,
        ready_words: int = 4,
        ready_cap: int = MIXED_GPU_FRAME_VERSION,
        mapped: Optional[MappedVerifyRows] = None,
    ) -> None:
        if not (1 <= lanes <= MANAGED_LANE_CEILING):
            raise ValueError(f"lanes must be in 1..{MANAGED_LANE_CEILING}")
        self.backend = backend
        self.lanes = lanes
        self.prompt_budget = prompt_budget
        self.draw_budget = draw_budget
        self.ready_words = ready_words
        self.ready_cap = ready_cap
        self.mapped = mapped
        self.slots = [SlotState(slot_idx=i) for i in range(lanes)]
        self._req_to_slot: dict[int, int] = {}
        self._clock = 0
        self.stats = {
            "cache_hits": 0,
            "cache_misses": 0,
            "scope_wipes": 0,
            "done_wipes": 0,
            "prefill_tokens": 0,
            "decode_tokens": 0,
        }

    def _wipe_slot(self, st: SlotState, reason: str) -> None:
        if st.active_request_id is not None:
            self._req_to_slot.pop(st.active_request_id, None)
        st.active_request_id = None
        st.scope_id = 0
        st.sealed = False
        st.tokens.clear()
        st.pending_prompt.clear()
        st.cache = None
        st.prompt_snap_len = 0
        st.prompt_snap = None
        self.backend.clear_device_cache()
        if reason == "scope":
            self.stats["scope_wipes"] += 1
        elif reason == "done":
            self.stats["done_wipes"] += 1

    def _select_slot_for_cache(self, lane: int, scope_id: int) -> SlotState:
        if lane >= 1:
            if lane > self.lanes:
                raise RuntimeError(f"requested lane {lane} exceeds configured lanes={self.lanes}")
            return self.slots[lane - 1]
        # Auto-placement (lane == 0): prefer matching parked scope, else empty, else LRU idle.
        for st in self.slots:
            if st.active_request_id is None and st.scope_id == scope_id and scope_id != 0:
                return st
        for st in self.slots:
            if st.active_request_id is None and st.scope_id == 0:
                return st
        idle = [st for st in self.slots if st.active_request_id is None]
        if not idle:
            raise RuntimeError("no idle MLX slot available for cache_prompt")
        return min(idle, key=lambda s: s.last_used)

    def _slot_for_request(self, request_id: int, alloc_if_missing: bool = False) -> SlotState:
        idx = self._req_to_slot.get(request_id)
        if idx is not None:
            st = self.slots[idx]
            self._clock += 1
            st.last_used = self._clock
            return st
        if not alloc_if_missing:
            raise RuntimeError(f"unknown active request_id={request_id}")
        idle = [st for st in self.slots if st.active_request_id is None]
        if not idle:
            raise RuntimeError(f"no free slot for request_id={request_id}")
        st = min(idle, key=lambda s: s.last_used)
        self._wipe_slot(st, reason="scope")
        st.active_request_id = request_id
        st.cache = self.backend.create_cache()
        self._clock += 1
        st.last_used = self._clock
        self._req_to_slot[request_id] = st.slot_idx
        return st

    def _handle_cache_prompt(self, request_id: int, words: tuple[int, ...]) -> int:
        if len(words) < 4:
            raise RuntimeError("cache_prompt too short")
        lane, scope_id = decode_cache_address(words[:3])
        prompt_ids = list(words[3:])

        st = self._select_slot_for_cache(lane, scope_id)
        if st.active_request_id is not None and st.active_request_id != request_id:
            raise RuntimeError(f"slot {st.slot_idx} busy with request {st.active_request_id}")

        reused = 0
        if st.scope_id == scope_id and scope_id != 0 and st.sealed and st.cache is not None:
            # Compute longest common prefix capped at len(prompt) - 1 (last token runs in prefill_last).
            limit = min(len(st.tokens), len(prompt_ids) - 1)
            lcp = 0
            while lcp < limit and st.tokens[lcp] == prompt_ids[lcp]:
                lcp += 1
            drop = len(st.tokens) - lcp
            if drop == 0:
                reused = lcp
            elif lcp > 0 and self.backend.trim_cache(st.cache, drop):
                del st.tokens[lcp:]
                reused = lcp
            elif (
                st.prompt_snap is not None
                and st.prompt_snap_len > 0
                and lcp >= st.prompt_snap_len
                and self.backend.restore_cache(st.cache, st.prompt_snap)
            ):
                del st.tokens[st.prompt_snap_len:]
                reused = st.prompt_snap_len
            else:
                # Hybrid cache untrimmable backwards: wipe cleanly rather than corrupt state.
                self._wipe_slot(st, reason="scope")
                st.scope_id = scope_id
                st.cache = self.backend.create_cache()
                reused = 0
        else:
            # Different scope or cold slot: fenced wipe.
            if st.cache is not None or st.scope_id != 0:
                self._wipe_slot(st, reason="scope")
            st.scope_id = scope_id
            st.cache = self.backend.create_cache()
            reused = 0

        if reused > 0:
            self.stats["cache_hits"] += 1
        else:
            self.stats["cache_misses"] += 1

        st.active_request_id = request_id
        st.sealed = False
        st.pending_prompt = prompt_ids
        self._clock += 1
        st.last_used = self._clock
        self._req_to_slot[request_id] = st.slot_idx
        sys.stderr.write(
            f"MLX_CACHE_PROMPT req={request_id} slot={st.slot_idx} scope={scope_id} "
            f"prompt_toks={len(prompt_ids)} reused={reused} "
            f"cache_hits={self.stats['cache_hits']} peak_metal_gb={self.backend.peak_metal_gb():.3f}\n"
        )
        sys.stderr.flush()
        return reused

    def send_ready(self, out_stream: BinaryIO) -> None:
        if self.ready_words == 0:
            write_empty(out_stream, Kind.READY, DEFAULT_REQUEST_ID)
        elif self.ready_words == 1:
            write_i32_frame(out_stream, Kind.READY, [self.prompt_budget], DEFAULT_REQUEST_ID)
        elif self.ready_words == 2:
            write_i32_frame(out_stream, Kind.READY, [self.prompt_budget, self.lanes], DEFAULT_REQUEST_ID)
        elif self.ready_words == 3:
            write_i32_frame(
                out_stream,
                Kind.READY,
                [self.prompt_budget, self.lanes, self.draw_budget],
                DEFAULT_REQUEST_ID,
            )
        else:
            write_i32_frame(
                out_stream,
                Kind.READY,
                [self.prompt_budget, self.lanes, self.draw_budget, self.ready_cap],
                DEFAULT_REQUEST_ID,
            )

    def serve(self, in_stream: BinaryIO, out_stream: BinaryIO) -> None:
        self.send_ready(out_stream)

        while True:
            try:
                req_id, kind, count = read_header(in_stream)
            except EOFError:
                break

            if kind == Kind.CACHE_PROMPT:
                raw = _read_exact(in_stream, count * 4)
                words = struct.unpack(f"<{count}i", raw)
                reused = self._handle_cache_prompt(req_id, words)
                write_i32_frame(out_stream, Kind.CACHE_INFO, [reused], req_id)

            elif kind == Kind.PREFILL_BEGIN:
                if count:
                    _read_exact(in_stream, count * 4)
                st = self._slot_for_request(req_id, alloc_if_missing=True)
                st.tokens.clear()
                st.cache = self.backend.create_cache()
                write_empty(out_stream, Kind.PREFIX_READY, req_id)

            elif kind == Kind.PREFILL_MORE:
                raw = _read_exact(in_stream, count * 4)
                toks = list(struct.unpack(f"<{count}i", raw)) if count else []
                st = self._slot_for_request(req_id, alloc_if_missing=True)
                if toks:
                    self.backend.prefill_chunk(st.cache, toks)
                    st.tokens.extend(toks)
                    self.stats["prefill_tokens"] += len(toks)
                write_empty(out_stream, Kind.PREFIX_READY, req_id)

            elif kind == Kind.PREFILL_SEAL:
                if count:
                    _read_exact(in_stream, count)
                st = self._slot_for_request(req_id)
                st.sealed = True
                write_empty(out_stream, Kind.PREFIX_READY, req_id)

            elif kind == Kind.PAIRED_PREFIX:
                raw = _read_exact(in_stream, count * 4)
                words = struct.unpack(f"<{count}i", raw)
                spans = decode_paired_prefix(words, req_id)
                for owner_id, _pos, toks in spans:
                    st = self._slot_for_request(owner_id)
                    self.backend.prefill_chunk(st.cache, toks)
                    st.tokens.extend(toks)
                    self.stats["prefill_tokens"] += len(toks)
                for owner_id, _pos, _toks in spans:
                    write_empty(out_stream, Kind.PREFIX_READY, owner_id)

            elif kind == Kind.READY_PREFIX_PULL:
                raw = _read_exact(in_stream, count * 4)
                offset, end = struct.unpack("<2I", raw)
                st = self._slot_for_request(req_id)
                cur = offset
                if end > offset and st.pending_prompt:
                    quantum = min(end - offset, 1024)
                    chunk = st.pending_prompt[offset : offset + quantum]
                    if chunk:
                        self.backend.prefill_chunk(st.cache, chunk)
                        st.tokens.extend(chunk)
                        self.stats["prefill_tokens"] += len(chunk)
                        cur = offset + len(chunk)
                write_u32_frame(out_stream, Kind.READY_PREFIX_CURSOR, [cur], req_id)

            elif kind == Kind.PREFILL_LAST:
                raw = _read_exact(in_stream, count * 4)
                (last_tok,) = struct.unpack("<i", raw)
                st = self._slot_for_request(req_id, alloc_if_missing=True)
                logits_bytes = self.backend.eval_token(st.cache, last_tok)
                st.tokens.append(last_tok)
                self.stats["prefill_tokens"] += 1
                if st.scope_id != 0:
                    st.prompt_snap = self.backend.snapshot_cache(st.cache)
                    st.prompt_snap_len = len(st.tokens) if st.prompt_snap is not None else 0
                write_frame(out_stream, Kind.LOGITS, logits_bytes, self.backend.vocab_size, req_id)

            elif kind == Kind.PROMPT:
                raw = _read_exact(in_stream, count * 4)
                toks = list(struct.unpack(f"<{count}i", raw))
                st = self._slot_for_request(req_id, alloc_if_missing=True)
                st.tokens.clear()
                st.cache = self.backend.create_cache()
                if len(toks) > 1:
                    self.backend.prefill_chunk(st.cache, toks[:-1])
                    st.tokens.extend(toks[:-1])
                    self.stats["prefill_tokens"] += len(toks) - 1
                logits_bytes = self.backend.eval_token(st.cache, toks[-1])
                st.tokens.append(toks[-1])
                self.stats["prefill_tokens"] += 1
                write_frame(out_stream, Kind.LOGITS, logits_bytes, self.backend.vocab_size, req_id)

            elif kind in (Kind.TOKEN, Kind.PLAIN_TOKEN):
                raw = _read_exact(in_stream, count * 4)
                (tok,) = struct.unpack("<i", raw)
                st = self._slot_for_request(req_id)
                logits_bytes = self.backend.eval_token(st.cache, tok)
                st.tokens.append(tok)
                self.stats["decode_tokens"] += 1
                write_frame(out_stream, Kind.LOGITS, logits_bytes, self.backend.vocab_size, req_id)

            elif kind in (Kind.COHORT, Kind.MULTI_DRAFT):
                raw = _read_exact(in_stream, count * COHORT_STRUCT.size)
                items = [
                    COHORT_STRUCT.unpack_from(raw, i * COHORT_STRUCT.size)
                    for i in range(count)
                ]
                for owner_id, tok, _res in items:
                    st = self._slot_for_request(owner_id)
                    logits_bytes = self.backend.eval_token(st.cache, tok)
                    st.tokens.append(tok)
                    self.stats["decode_tokens"] += 1
                    write_frame(out_stream, Kind.LOGITS, logits_bytes, self.backend.vocab_size, owner_id)

            elif kind == Kind.KEEP:
                if count:
                    _read_exact(in_stream, count * 4)
                _ = self._slot_for_request(req_id)
                write_empty(out_stream, Kind.SETTLED, req_id)

            elif kind == Kind.SETTLE_TOKEN:
                raw = _read_exact(in_stream, count * 4)
                _keep_n, next_tok = struct.unpack("<2i", raw)
                st = self._slot_for_request(req_id)
                logits_bytes = self.backend.eval_token(st.cache, next_tok)
                st.tokens.append(next_tok)
                self.stats["decode_tokens"] += 1
                write_frame(out_stream, Kind.LOGITS, logits_bytes, self.backend.vocab_size, req_id)

            elif kind == Kind.PARK_REQUEST:
                if count:
                    _read_exact(in_stream, count)
                st = self._slot_for_request(req_id)
                self._req_to_slot.pop(req_id, None)
                st.active_request_id = None
                st.sealed = True
                st.pending_prompt.clear()
                write_empty(out_stream, Kind.RELEASED, req_id)

            elif kind == Kind.DONE:
                if count:
                    _read_exact(in_stream, count)
                if req_id in self._req_to_slot:
                    st = self.slots[self._req_to_slot[req_id]]
                    self._wipe_slot(st, reason="done")
                write_empty(out_stream, Kind.RELEASED, req_id)

            elif kind == Kind.SHUTDOWN:
                if count:
                    _read_exact(in_stream, count)
                for st in self.slots:
                    self._wipe_slot(st, reason="done")
                write_empty(out_stream, Kind.CLOSED, req_id)
                break

            else:
                raise RuntimeError(f"unsupported wide tape frame kind={kind}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Annul clean-room Apple Silicon / MLX wide-tape executor")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", type=str, help="Path to MLX model directory (inkling2_loop)")
    src.add_argument("--mock-vocab", type=int, help="Run synthetic zero-weight backend with given vocab size")
    ap.add_argument("--vocab-size", type=int, default=WIDE_MINI_VOCAB, help="Unpadded vocab size (default: 200058)")
    ap.add_argument("--lanes", type=int, default=2, help="Number of concurrent cache slots (1..8)")
    ap.add_argument("--prompt-budget", type=int, default=32768, help="Admitted prompt token budget")
    ap.add_argument("--draw-budget", type=int, default=4096, help="Admitted max decode tokens per request")
    ap.add_argument("--ready-words", type=int, default=4, choices=(0, 1, 2, 3, 4), help="Kind::ready int32 payload count")
    ap.add_argument("--ready-cap", type=int, default=MIXED_GPU_FRAME_VERSION, help="Capability word when ready-words==4")
    ap.add_argument("--prefill-chunk", type=int, default=512, help="MLX prefill chunk size")
    ap.add_argument("--mock-text-ids", type=str, default="", help="Comma-separated scripted text token IDs for --mock-vocab")
    ap.add_argument("--mock-tool-ids", type=str, default="", help="Comma-separated scripted tool token IDs for --mock-vocab")
    ap.add_argument("--mock-tool-trigger", type=int, default=-1, help="Prompt token ID that triggers --mock-tool-ids")
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)

    # Guard binary stdout tape before loading MLX so library logs never corrupt wire framing.
    tape_out_fd = os.dup(1)
    os.dup2(2, 1)
    in_stream = os.fdopen(0, "rb", buffering=0)
    out_stream = os.fdopen(tape_out_fd, "wb", buffering=0)

    mapped: Optional[MappedVerifyRows] = None
    try:
        m = MappedVerifyRows(producer=True)
        if m:
            mapped = m

        if args.mock_vocab is not None:
            text_ids = [int(x) for x in args.mock_text_ids.split(",") if x.strip()] or None
            tool_ids = [int(x) for x in args.mock_tool_ids.split(",") if x.strip()] or None
            trigger = args.mock_tool_trigger if args.mock_tool_trigger >= 0 else None
            backend: BaseModelBackend = MockMlxBackend(
                vocab_size=args.mock_vocab,
                scripted_text_ids=text_ids,
                scripted_tool_ids=tool_ids,
                tool_detect_token=trigger,
            )
        else:
            backend = RealMlxBackend(
                model_dir=args.model,
                vocab_size=args.vocab_size,
                prefill_chunk=args.prefill_chunk,
            )

        executor = AnnulMlxExecutor(
            backend=backend,
            lanes=args.lanes,
            prompt_budget=args.prompt_budget,
            draw_budget=args.draw_budget,
            ready_words=args.ready_words,
            ready_cap=args.ready_cap,
            mapped=mapped,
        )
        executor.serve(in_stream, out_stream)
        sys.stderr.write(
            f"MLX_EXECUTOR_DRAINED cache_hits={executor.stats['cache_hits']} "
            f"cache_misses={executor.stats['cache_misses']} "
            f"scope_wipes={executor.stats['scope_wipes']} "
            f"done_wipes={executor.stats['done_wipes']} "
            f"prefill_tokens={executor.stats['prefill_tokens']} "
            f"decode_tokens={executor.stats['decode_tokens']} "
            f"active_metal_gb={backend.active_metal_gb():.3f} "
            f"peak_metal_gb={backend.peak_metal_gb():.3f}\n"
        )
        sys.stderr.flush()
        return 0
    finally:
        if mapped is not None:
            mapped.close()
        out_stream.close()


if __name__ == "__main__":
    raise SystemExit(main())
