#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KPS / Annul Contributors
"""Polite on-policy rollout collector for Mistral 5 Nano (NemoChonk) SoloSpec training.

Queries a local OpenAI-compatible Annul Nano server (default http://127.0.0.1:28100),
strictly caps concurrency to --concurrency (default 2, leaving slots free), and backs
off automatically if any external caller is occupying slots.

Renders prompt_text and completion_text matching Mistral 5 Nano's exact chat markers:
  [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
  [AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]
  [MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS]
  [INST]...[/INST]
  [THINK]...[/THINK]
  [TOOL_CALLS]<name>[ARGS]<json>
  </s>
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


VALID_EFFORTS = ("low", "high", "max")


def normalize_effort(eff: str) -> str:
    e = eff.strip().lower()
    if e == "medium":
        return "high"
    if e in ("none", "off", "minimal"):
        return "low"
    if e not in VALID_EFFORTS:
        return "low"
    return e


def _extract_content(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        had_text = False
        for part in raw:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type", "text")
            if ptype == "text" and part.get("text"):
                sep = "\n\n" if had_text else ""
                parts.append(sep + str(part["text"]))
                had_text = True
            elif ptype == "thinking" and part.get("thinking"):
                parts.append(f"[THINK]{part['thinking']}")
                if part.get("closed", True):
                    parts.append("[/THINK]")
                had_text = False
        return "".join(parts)
    return str(raw)


def render_nano_prompt_text(
    messages: list[dict[str, Any]],
    reasoning_effort: str,
    tools: list[dict[str, Any]] | None = None,
) -> str:
    """Match render_mistral5_request() in serve/src/annul_nemochonk_serve.cpp."""
    eff = normalize_effort(reasoning_effort)
    tools_block = ""
    if tools:
        entries: list[str] = []
        for t in tools:
            fn = t.get("function", t)
            name = fn.get("name", "")
            if not name:
                continue
            desc = fn.get("description") or ""
            params = json.dumps(fn.get("parameters") or {}, separators=(", ", ": "))
            entries.append(
                '{"type": "function", "function": {"name": '
                + json.dumps(name)
                + ', "description": '
                + json.dumps(desc)
                + ', "parameters": '
                + params
                + "}}"
            )
        if entries:
            tools_block = "[AVAILABLE_TOOLS][" + ", ".join(entries) + "][/AVAILABLE_TOOLS]"

    settings_block = f'[MODEL_SETTINGS]{{"reasoning_effort": "{eff}"}}[/MODEL_SETTINGS]'

    out: list[str] = []
    first_user = True
    pending_calls: list[tuple[str, str, str]] = []
    pending_results: list[tuple[str, str]] = []

    n = len(messages)
    for i, m in enumerate(messages):
        role = m["role"]
        first = (i == 0) or (messages[i - 1]["role"] != role)
        last = (i + 1 == n) or (messages[i + 1]["role"] != role)
        if role in ("system", "developer"):
            out.append("[SYSTEM_PROMPT]" + _extract_content(m.get("content")) + "[/SYSTEM_PROMPT]")
        elif role == "user":
            if first_user:
                first_user = False
                out.append(tools_block)
                out.append(settings_block)
            if first:
                out.append("[INST]")
            out.append(_extract_content(m.get("content")))
            if last:
                out.append("[/INST]")
        elif role == "assistant":
            rc = m.get("reasoning_content")
            if rc:
                out.append(f"[THINK]{rc}[/THINK]")
            out.append(_extract_content(m.get("content")))
            if first:
                pending_calls.clear()
            for tc in m.get("tool_calls") or []:
                cid = tc.get("id", "")
                fn = tc.get("function") or {}
                cname = fn.get("name", "")
                raw_args = fn.get("arguments", "{}")
                cargs = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
                pending_calls.append((cid, cname, cargs or "{}"))
            if last:
                for _cid, cname, cargs in pending_calls:
                    out.append(f"[TOOL_CALLS]{cname}[ARGS]{cargs}")
                if not m.get("prefix", False):
                    out.append("</s>")
        elif role == "tool":
            pending_results.append((m.get("tool_call_id", ""), _extract_content(m.get("content"))))
            if last:
                matched_ids: set[str] = set()
                for cid, _cname, _cargs in pending_calls:
                    if not cid:
                        continue
                    matched_ids.add(cid)
                    for rid, rtxt in pending_results:
                        if rid == cid:
                            out.append(f"[TOOL_RESULTS]{rtxt}[/TOOL_RESULTS]")
                for rid, rtxt in pending_results:
                    if not rid or rid not in matched_ids:
                        out.append(f"[TOOL_RESULTS]{rtxt}[/TOOL_RESULTS]")
                pending_results.clear()
                pending_calls.clear()
    return "".join(out)


def render_nano_completion_text(msg: dict[str, Any], finish_reason: str | None) -> str:
    parts: list[str] = []
    rc = msg.get("reasoning_content")
    if rc:
        parts.append(f"[THINK]{rc}[/THINK]")
    content = msg.get("content")
    if content:
        parts.append(content)
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        if not isinstance(raw_args, str):
            raw_args = json.dumps(raw_args)
        parts.append(f"[TOOL_CALLS]{name}[ARGS]{raw_args}")
    if finish_reason == "stop":
        parts.append("</s>")
    return "".join(parts)


SAMPLE_TOOLS = [
    [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a slice of lines from a repository file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "code_search",
                "description": "Search symbols or regex patterns across indexed repositories.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_tests",
                "description": "Execute a targeted unit or integration test target.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string"},
                        "filter": {"type": "string"},
                    },
                    "required": ["target"],
                },
            },
        },
    ],
    [
        {
            "type": "function",
            "function": {
                "name": "query_metrics",
                "description": "Fetch time-series latency and throughput metrics for a service.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service": {"type": "string"},
                        "metric": {"type": "string"},
                        "window_minutes": {"type": "integer"},
                    },
                    "required": ["service", "metric"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "inspect_logs",
                "description": "Filter structured logs by severity and substring.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "unit": {"type": "string"},
                        "severity": {"type": "string"},
                        "contains": {"type": "string"},
                    },
                    "required": ["unit"],
                },
            },
        },
    ],
]


def build_prompt_bank() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate 300+ diverse train prompts + 25 heldout val prompts across 8 domains."""
    cpp_topics = [
        "a lock-free single-producer single-consumer ring buffer using std::atomic acquire/release semantics",
        "a compile-time fixed-capacity small_vector with proper alignment and exception-safe emplacement",
        "an intrusive doubly-linked LRU cache with O(1) lookup and eviction",
        "a zero-allocation streaming JSON tokenizer supporting escape sequences and numbers",
        "a slab/pool allocator for fixed-size objects with freelist recycling and alignment checks",
        "an arena bump allocator with checkpoint/rewind markers and power-of-two alignment",
        "a C++20 coroutine generator<T> with promise_type and input iterator support",
        "a constexpr FNV-1a and xxHash32 compile-time string hashing utility with transparent map lookup",
        "a flat open-addressing hash map using Robin Hood probing and backward-shift deletion",
        "a thread-safe bounded MPMC work-stealing deque with shutdown notification",
        "a lightweight span-based binary reader/writer for little-endian wire protocols",
        "a hierarchical timing wheel scheduler for millisecond-resolution timeouts",
        "an RAII file descriptor and mmap region wrapper with move semantics and error reporting",
        "a SIMD-friendly Structure-of-Arrays (SoA) particle buffer with batch update helper",
        "a compact bitset with fast find-first-set and popcount iteration using std::countr_zero",
        "a radix sort for 64-bit unsigned keys with 8-bit passes and histogram reuse",
        "a thread pool with std::jthread, stop_token cancellation, and packaged_task futures",
        "a minimal B+ tree leaf/internal node split implementation for integer keys",
        "a deterministic PRNG (xoshiro256** + splitmix64 seeding) with uniform bounded integer sampling",
        "a segmented array (chunked deque) providing pointer stability on growth",
        "a zero-copy HTTP/1.1 request line and header parser using std::string_view",
        "a sparse set ECS component storage supporting O(1) insert, erase, and dense iteration",
        "an interval tree for finding all overlapping half-open ranges [lo, hi)",
        "a memory-mapped write-ahead log (WAL) segment writer with CRC32 framing",
        "a scoped spinlock with exponential backoff and pause hints",
        "a compact UTF-8 decoder and validator returning codepoints and byte lengths",
        "a fixed-point Q16.16 arithmetic wrapper with saturating add/mul",
        "a DAG topological sorter with Kahn's algorithm and cycle extraction",
        "a reference-counted intrusive_ptr<T> with atomic control block",
        "a Bloom filter with double hashing and optimal bit/hash sizing helper",
        "a priority queue supporting decrease-key via an index handle table",
        "a fast base64 encoder/decoder operating on std::span<const std::byte>",
        "a generic expected<T, E> monadic result type with and_then and transform",
        "a cache-line padded per-thread counter aggregator with atomic snapshot",
        "a token bucket rate limiter using steady_clock without floating-point drift",
        "a 2D tile matrix transpose helper optimized for L1 cache blocking",
        "a command-line flag parser supporting short/long options and typed defaults",
        "a minimal ELF64 section header reader validating magic and bounds",
        "a lock-striped concurrent hash table with shared_mutex buckets",
        "a compact trie (prefix tree) using sorted edge vectors for memory efficiency",
        "a ring-buffered structured logger with batch flush to stderr",
        "a deterministic discrete-event simulator queue using min-heap",
        "a safe integer overflow-checked arithmetic library for int64_t",
        "a paged KV-cache page table allocator with free-list and reference counts",
    ]
    rust_topics = [
        "a zero-copy RESP incremental frame parser using &[u8]",
        "a typed arena allocator with generational indices (SlotMap) avoiding unsafe",
        "a lock-free ring buffer wrapper with safe Producer/Consumer split handles",
        "a bounded async channel with backpressure and graceful close using Notify",
        "a streaming CSV parser handling quoted fields and escaped quotes without extra allocations",
        "a compact prefix trie supporting longest-prefix lookup for IPv4 CIDR routes",
        "a clean state-machine parser for Server-Sent Events (SSE) chunks",
        "an LRU cache backed by Vec-indexed nodes (no Rc/RefCell) with O(1) operations",
        "a deterministic consistent hashing ring with virtual nodes",
        "a binary GGUF header reader validating magic, version, and KV entries",
        "a retry policy iterator with exponential backoff and deterministic jitter",
        "a rate-limited token bucket middleware struct with monotonic Instant tracking",
        "a Merkle tree builder and inclusion proof verifier over byte slices",
        "a rope data structure supporting O(log n) split and concatenate for text editing",
        "a mini expression evaluator (recursive descent) with variables and clear span errors",
        "a concurrent work queue with panic-safe worker threads and drain on Drop",
        "a compact bitmap chunk supporting union and intersection",
        "a zero-copy length-prefixed framing codec implementing Encoder and Decoder traits",
        "a safe read-only slice wrapper with alignment and bounds checks",
        "a topological task runner with bounded parallelism and fail-fast cancellation",
        "a Myers diff algorithm implementation returning minimal line edit scripts",
        "a rolling-window percentile sketch (histogram bucketed) for latency tracking",
        "a minimal JSON5 comment-stripping preprocessor preserving line numbers",
        "a trait-based dependency injection container for test doubles without macros",
        "a lock-free sequence counter (seqlock) for single-writer multi-reader telemetry",
        "a write-ahead log reader that recovers valid records up to a torn tail",
        "a compact interner mapping strings to NonZeroU32 symbols",
        "a structured error hierarchy implementing std::error::Error and Display cleanly",
        "a batched HTTP client queue coalescing identical inflight GET keys",
        "a quantized Q8_0 block encoder/decoder operating on 32-element f32 slices",
        "a simple B-tree map insertion with node splitting for u64 keys",
        "a deterministic PRNG and weighted alias-method sampler for discrete distributions",
        "a cooperative task scheduler using Pin and Waker primitives",
        "a clean CLI subcommand dispatcher with strict argument validation",
        "a streaming SHA-256 or CRC32C checksum accumulator with slice updates",
        "a memory-bounded byte ring buffer implementing std::io::Read and Write",
        "a DAG cycle detector returning the exact offending cycle path",
        "a zero-allocation glob pattern matcher supporting *, ?, and character classes",
    ]
    python_topics = [
        "an asyncio worker pool with bounded concurrency, per-task timeouts, and graceful SIGINT drain",
        "a streaming JSONL shuffler using external merge-sort for files larger than RAM",
        "a clean PyTorch custom autograd Function implementing straight-through STE quantization",
        "a NumPy vectorized Q8_0 block quantizer and dequantizer with max-abs error report",
        "an AST linter script that flags mutable default arguments and bare excepts with line numbers",
        "a minimal safetensors header reader/validator using only struct and json",
        "a deterministic reservoir sampler and stratified train/val splitter for JSONL datasets",
        "a decorator implementing TTL + LRU memoization with thread safety and cache stats",
        "a dependency graph resolver implementing topological ordering and version range checks",
        "a fast bisect-based time-series merger aligning irregular sensor timestamps",
        "a lightweight HTTP/1.1 async health-check prober with circuit breaker states",
        "a pure-Python BPE tokenizer trainer and encoder over UTF-8 byte sequences",
        "a dataclass-based config loader merging defaults, JSON files, and env overrides",
        "a profiling context manager tracking wall time, CPU time, and tracemalloc peak RSS",
        "a structured diff generator comparing two nested JSON schemas with path reporting",
        "a PyTorch RMSNorm + Clamped ReLU2 FFN module with optional LoRA adapter injection",
        "a sqlite3 write-batched event store with WAL mode and idempotent upserts",
        "a deterministic Gumbel-top-k sampler and nucleus (top-p) filter in NumPy",
        "a CLI log analyzer aggregating p50/p95/p99 latencies per endpoint from JSON logs",
        "a clean tar/zstd archive integrity verifier computing per-entry SHA-256 manifests",
        "a generator pipeline for chunking markdown documents while preserving heading hierarchy",
        "a coroutine-based rate limiter implementing leaky-bucket and burst allowance",
        "a PyTorch gradient accumulation and cosine-with-warmup learning rate scheduler",
        "a binary packing/unpacking utility for FP16/BF16 arrays using struct and memoryview",
        "a deadlock-free file lock manager using fcntl.flock with timeout and context manager",
        "a minimal Prometheus text-format metrics registry (Counter, Gauge, Histogram)",
        "a recursive descent SQL WHERE-clause parser compiling to Python predicate functions",
        "a streaming SSE (text/event-stream) client parser for OpenAI chat completions",
        "a memory-efficient bloom filter + HyperLogLog cardinality estimator in Python",
        "a multiprocessing map helper that preserves order and handles worker crashes cleanly",
        "a unit-test fixture generator creating deterministic synthetic graphs and trees",
        "a JSON-RPC 2.0 dispatcher with strict request validation and error codes",
        "a PyTorch KV-cache ring buffer for sliding-window attention with masking",
        "a compact priority scheduler for speculative decoding verification trees",
        "a file watcher polling mtime/inode changes with debounce callbacks",
        "a clean benchmark harness computing trimmed mean, median, IQR, and bootstrap CI",
        "a regex-free URL query parser and canonicalizer handling RFC 3986 percent-encoding",
        "a streaming multipart/form-data parser with bounded memory buffers",
        "a trie-based autocomplete engine ranking completions by frequency",
        "a lightweight DAG workflow runner with checkpoint resume on disk",
        "a vectorized cosine similarity top-k retriever in NumPy using chunked matmul",
        "a safe atomic file writer using temp file + fsync + os.replace",
        "a token-level Myers alignment helper comparing greedy vs speculative outputs",
        "a structured retry wrapper distinguishing transient HTTP 429/503 from fatal 4xx",
    ]
    ts_sql_shell_topics = [
        ("ts", "Write a TypeScript 5 generic finite state machine with exhaustive transition type-checking and side-effect hooks."),
        ("ts", "Write a TypeScript async semaphore and bounded concurrency mapWithLimit<T, R> preserving output order and aborting on AbortSignal."),
        ("ts", "Write a TypeScript recursive DeepReadonly<T> and PathValue<T, P> utility type suite with runtime getByPath helper."),
        ("ts", "Write a TypeScript streaming NDJSON parser using TransformStream with backpressure and malformed-line error handling."),
        ("ts", "Write a TypeScript circuit breaker + exponential backoff fetch wrapper honoring Retry-After headers."),
        ("ts", "Write a TypeScript LRU cache with byte-size accounting and optional TTL eviction."),
        ("ts", "Write a TypeScript discriminated-union JSON Schema validator producing path-annotated validation errors."),
        ("ts", "Write a TypeScript deterministic event emitter with typed topics, once(), and leak-free unsubscribe tokens."),
        ("ts", "Write a TypeScript token-bucket rate limiter keyed by client ID with periodic stale-bucket cleanup."),
        ("ts", "Write a TypeScript SSE stream consumer that reconstructs OpenAI tool_calls deltas into complete JSON objects."),
        ("ts", "Write a TypeScript structural diff function for plain JSON objects outputting RFC 6902 JSON Patch operations."),
        ("sql", "Write a PostgreSQL 16 query using recursive CTEs to compute the full dependency closure of a task DAG and detect cycles."),
        ("sql", "Write a PostgreSQL query using window functions to compute rolling 15-minute p50/p95/p99 request latencies and error rates per service."),
        ("sql", "Write a PostgreSQL migration and query pattern for a SKIP LOCKED job queue with lease timeouts, retries, and dead-lettering."),
        ("sql", "Write a PostgreSQL query detecting session gaps-and-islands where events > 30 minutes apart start a new session, returning duration and event count."),
        ("sql", "Write a PostgreSQL UPSERT pattern using MERGE or ON CONFLICT to maintain daily rollup aggregates idempotently from raw events."),
        ("sql", "Write a PostgreSQL query comparing week-over-week retention cohorts using FILTER clauses and date_trunc."),
        ("sql", "Write a PostgreSQL indexing and partitioning strategy (with DDL) for a 500M-row append-only telemetry table queried by (tenant_id, ts)."),
        ("sql", "Write a PostgreSQL query finding the top-3 highest-latency endpoints per host while excluding maintenance windows from a separate table."),
        ("sql", "Write a PostgreSQL query identifying duplicate or near-duplicate records via trigram similarity and deterministic tie-breaking."),
        ("sql", "Write a PostgreSQL query auditing monotonic sequence gaps in an invoice ledger and summarizing missing ranges."),
        ("sql", "Write a PostgreSQL advisory-lock + CTE pattern for atomic leader election with heartbeat expiry."),
        ("shell", "Write a strict POSIX/bash script (set -euo pipefail) that safely rotates logs, verifies sha256 checksums, and cleans up temp files via trap."),
        ("shell", "Write a bash script that inspects systemd service health, extracts recent error lines, and exits non-zero with a concise JSON summary."),
        ("shell", "Write a bash + awk one-file utility to parse /proc/<pid>/smaps_rollup and summarize RSS, PSS, and Swap across matching processes."),
        ("shell", "Write a bash deployment preflight script checking free disk, git clean state, port availability, and binary sha256 parity."),
        ("shell", "Write a bash wrapper using flock to guarantee single-instance cron execution with structured syslog/stderr timestamps."),
        ("shell", "Write a bash script using jq and curl to paginate a cursor-based REST API with polite rate limiting and retry on 429/5xx."),
        ("shell", "Write a systemd service unit and drop-in hardening config (MemoryMax, ProtectSystem, RestartSec) for an internal inference daemon."),
        ("shell", "Write a bash + awk script that computes per-status-code request counts and p95 response time from nginx access logs."),
        ("shell", "Write a bash script that verifies a tarball against a manifest.sha256 without trusting archive paths (path-traversal check)."),
        ("shell", "Write a bash helper that monitors a GPU/memory process and writes CSV telemetry every 5 seconds until the PID exits."),
        ("shell", "Write a clean Makefile with out-of-tree build dir, automatic header dependency tracking (-MMD -MP), and release/debug targets."),
    ]
    systems_topics = [
        "Explain how memory ordering (acquire, release, acq_rel, seq_cst) maps to ARM64 (LDAR/STLR) vs x86-64 (TSO) and when a DMB fence is strictly required.",
        "Design a paged KV-cache allocator for an LLM inference server supporting prefix sharing, copy-on-write forks, and speculative rollback.",
        "Explain how AMD RDNA3.5 Wave32 execution, LDS bank conflicts, and register pressure (VGPR/SGPR spills) impact GEMV vs WMMA GEMM throughput.",
        "Compare LSM-tree compaction strategies (size-tiered vs leveled vs FIFO) in terms of write amplification, read amplification, and space amplification.",
        "Walk through how Linux OOM killer scores processes (oom_score_adj, RSS vs anon vs file cache) and how systemd cgroup MemoryHigh/MemoryMax prevents collateral kills.",
        "Explain TCP congestion control differences between CUBIC and BBR, including how BBR estimates bottleneck bandwidth and min-RTT.",
        "Design a Raft log replication and snapshot installation protocol handling slow followers and split votes cleanly.",
        "Explain why false sharing degrades multi-core counters and show exact cache-line padding and sharding mitigations.",
        "Compare io_uring submission/completion rings against epoll for high-IOPS NVMe storage engines, including registered buffers and SQPOLL trade-offs.",
        "Explain how speculative decoding tree verification preserves exact target distribution (lossless rejection sampling) under both greedy and temperature sampling.",
        "Analyze unified memory (UMA) bandwidth bottlenecks on Strix Halo vs Apple M3 Ultra when serving MoE models with top-10 active experts.",
        "Explain how HTTP/1.1 keep-alive connection pooling interacts with server idle timeouts and why stale-socket retries must be limited to idempotent requests.",
        "Design a zero-downtime blue/green binary rollout with atomic symlink swap, readiness probing, and automatic rollback.",
        "Explain how block-wise quantization (Q8_0, MXFP4, TQ4) trades dequantization ALU cost for memory-bandwidth reduction during batch=1 decode vs batch=64 prefill.",
        "Compare futex-based mutexes, adaptive spinlocks, and read-copy-update (RCU) for read-heavy routing tables.",
        "Explain virtual memory page faults, transparent huge pages (THP), and madvise(MADV_DONTNEED) behavior when streaming 55 GB model files.",
        "Design a deterministic distributed rate limiter combining local token buckets with periodic reconciliation.",
        "Explain how GPU split-K / FlashAttention-2 online softmax avoids materializing the O(N^2) attention matrix and merges partial (m, l, o) reductions accurately.",
        "Compare gRPC/HTTP2 head-of-line blocking at the TCP layer against QUIC/HTTP3 stream independence.",
        "Explain how compiler auto-vectorization fails on aliased pointers and how restrict, loop unrolling, and SoA layouts unlock SIMD.",
        "Design a write-ahead log (WAL) with group commit, CRC32C checksumming, and crash recovery handling torn 4KB sectors.",
        "Explain the differences between copy-on-write B-trees (LMDB) and WAL-based B-trees (SQLite/PostgreSQL) for crash consistency and reader concurrency.",
        "Analyze how MQA-256 with sparse top-2048 indexer attention changes arithmetic intensity and KV-cache footprint at 128k context.",
        "Explain how dynamic batching / continuous batching schedulers balance prefill chunking (TTFT) against decode inter-token latency (ITL).",
        "Describe how to debug a subtle GPU numerical mismatch between F32 reference and BF16 WMMA kernels (accumulation order, rounding, denormals).",
        "Explain Linux epoll edge-triggered (EPOLLET) vs level-triggered pitfalls and why EAGAIN draining loops are mandatory.",
        "Design an observability pipeline with low-overhead histograms, trace sampling, and cardinality caps to prevent metric explosion.",
        "Explain how Gated Delta Product (GDP) linear attention recurrent states require per-node trace snapshots for speculative tree verification.",
        "Compare static vs dynamic LoRA serving (merged draft weights vs runtime B(Ax) projection) in terms of DRAM traffic and VRAM footprint.",
        "Explain how NUMA-aware memory allocation and CPU affinity prevent cross-socket latency spikes in multi-socket servers.",
        "Design a content-addressed artifact store with atomic hardlink deduplication and garbage collection.",
        "Explain how POSIX signals interact with multithreaded programs and why a dedicated sigwait thread or signalfd is preferred.",
        "Analyze the failure modes of distributed locks (GC pauses, clock drift) and how fencing tokens prevent split-brain writes.",
        "Explain how AVX-512 / NEON / dot-product instructions accelerate int8 matrix-vector multiplication and where memory bandwidth dominates.",
        "Design a backpressure-aware reverse proxy queue that inspects backend /slots health and emits Retry-After headers.",
        "Explain how ELF dynamic linking (PLT/GOT, RPATH vs RUNPATH) works on Linux and how to audit missing shared libraries cleanly.",
        "Compare arena allocation, slab allocation, and general-purpose allocators (jemalloc/mimalloc) for long-running C++ inference servers.",
        "Explain how CUDA/HIP stream synchronization, events, and AQL doorbell packets minimize host-to-GPU launch latency.",
    ]
    math_topics = [
        "Prove that for any n >= 1, the sum of the first n odd integers equals n^2, and generalize to the sum of consecutive odd blocks yielding n^3.",
        "Derive the exact expected accepted length E[L] of speculative decoding given per-position acceptance probabilities alpha_1, ..., alpha_B, and its gradient with respect to alpha_j.",
        "Prove the Cauchy-Schwarz inequality in an arbitrary real inner product space and characterize the exact equality condition.",
        "Derive the closed-form solution to Ridge Regression (L2-regularized least squares) via SVD and explain how regularization damps small singular values.",
        "Show that the KL divergence D_KL(P || Q) is always non-negative using Jensen's inequality, and explain the difference between forward KL and reverse KL mode behavior.",
        "Prove that every tree on n >= 1 vertices has exactly n - 1 edges and at least two leaves for n >= 2.",
        "Compute the expected number of trials until k consecutive heads appear in fair coin flips using a recurrence or Markov chain.",
        "Derive the online numerically stable softmax merge equations for combining two blocks (m_1, l_1, o_1) and (m_2, l_2, o_2).",
        "Prove that the total variation distance TV(p, q) = 0.5 * sum_x |p(x) - q(x)| equals 1 - sum_x min(p(x), q(x)) and relate it to optimal coupling acceptance probability.",
        "Show why the rank-r truncated SVD minimizes both Frobenius norm and spectral norm error (Eckart-Young-Mirsky theorem sketch).",
        "Solve the recurrence T(n) = 2*T(n/2) + n log n asymptotically and prove the bound via recursion tree.",
        "Prove that there are infinitely many primes congruent to 3 mod 4.",
        "Derive the variance of the sample mean under sampling without replacement (finite population correction factor).",
        "Explain the Gumbel-Max trick: prove that argmax_i (log p_i + G_i) where G_i ~ Gumbel(0, 1) i.i.d. is distributed exactly as Categorical(p).",
        "Prove that a real symmetric matrix has only real eigenvalues and eigenvectors corresponding to distinct eigenvalues are orthogonal.",
        "Derive the backpropagation gradient through RMSNorm y = (x / sqrt(mean(x^2) + eps)) * gamma.",
        "Compute the exact probability that a random permutation of n elements has no fixed points (derangements) and its limit as n -> infinity.",
        "Prove AM-GM for n positive real numbers using concavity of ln(x).",
        "Derive the orthogonality property of the 128-point Walsh-Hadamard transform H_128 and why <H x, H y> = <x, y> preserves inner products.",
        "Show that any connected graph where every vertex has even degree admits an Eulerian circuit.",
        "Derive the optimal step size and convergence rate of gradient descent on an L-smooth, mu-strongly convex quadratic.",
        "Prove Bayes' theorem for continuous densities and compute the Beta-Binomial posterior mean and variance.",
        "Analyze the collision probability in a hash table of size m with k insertions (birthday bound) and derive the tight exponential approximation.",
        "Prove that the determinant of a triangular matrix equals the product of its diagonal entries and explain why LU factorization enables O(n^3) determinants.",
        "Derive the exact memory complexity and arithmetic intensity (FLOPs/byte) of a BF16 LoRA update Y = X(W + s B A) vs merged W_draft = W + s B A.",
        "Prove the pigeonhole bound on active non-empty expert tiles in a grouped MoE layer with M tokens, top-k routing, E experts, and tile size T.",
        "Compute the expected number of bins with at least one ball when throwing m balls uniformly into n bins, and apply it to MoE expert activation.",
        "Prove that every bounded monotone sequence of real numbers converges (Bolzano-Weierstrass / completeness).",
        "Derive the exact AdamW update equations and explain why decoupled weight decay differs from L2 regularization under adaptive preconditioners.",
        "Prove Hall's Marriage Theorem for finite bipartite graphs (or give a clean augmenting-path proof).",
        "Compute the Shannon entropy of a Geometric(p) distribution and verify its units and boundary limits.",
        "Prove that the spectral radius of any matrix A is bounded above by every induced operator norm ||A||.",
        "Derive the closed-form sum of the geometric-arithmetico series sum_{k=1}^n k * r^k.",
        "Show that the harmonic series diverges using Cauchy condensation and bound H_n within [ln(n+1), 1 + ln(n)].",
        "Derive the bias-variance decomposition of expected squared prediction error.",
        "Prove Fermat's Little Theorem by considering the cyclic group (Z/pZ)*.",
        "Derive the Log-Sum-Exp smoothness constant and show why LSE(x) is convex.",
        "Explain Lagrange multipliers geometrically and solve max sum_i x_i ln(p_i / x_i) subject to sum_i x_i = 1.",
    ]
    tool_json_prompts = [
        ("tool", SAMPLE_TOOLS[0], "Find where `SoloSpecAdapter` is defined in the repository and inspect its first 40 lines."),
        ("tool", SAMPLE_TOOLS[0], "Search for `nemochonk_aql_engine` across the codebase and run the nemochonk engine unit tests."),
        ("tool", SAMPLE_TOOLS[0], "Inspect `keel/include/kps/keel/vellum_solospec.hpp` lines 495 to 540 to check SoloSpecConfig defaults."),
        ("tool", SAMPLE_TOOLS[0], "Search for `draft_shared_experts` and run the `nemochonk_engine_test` target filtered on `SoloSpec`."),
        ("tool", SAMPLE_TOOLS[1], "Check p99 decode latency for `nano-node-a` over the last 30 minutes and inspect error logs for `annul-nano-serve`."),
        ("tool", SAMPLE_TOOLS[1], "Investigate why `alias-queue.service` returned 502s in the last 15 minutes by checking metrics and logs."),
        ("tool", SAMPLE_TOOLS[1], "Fetch throughput metrics for `nano-node-b` over the last 60 minutes and check warning logs for OOM events."),
        ("tool", SAMPLE_TOOLS[0], "Locate `k_nc_sparse_mqa256_attn` and read its implementation around line 1116."),
        ("tool", SAMPLE_TOOLS[0], "Search for `upload_weights_aql` and verify how F32 weights are handled during model load."),
        ("tool", SAMPLE_TOOLS[0], "Run the `solospec_unit_test` suite with filter `TreeVerify` and inspect any failure files."),
        ("tool", None, "Convert the following release notes into a strict JSON object with keys `version`, `breaking_changes` (array of strings), `fixes` (array of `{id, summary}`), and `sha256` (null if absent): Release v2.4.1 fixes #412 (KV ring wrap) and #419 (GDP trace rollback). Breaking: removed --legacy-draft flag. Output ONLY valid JSON."),
        ("tool", None, "Produce a valid JSON Schema (draft 2020-12) for a SoloSpec adapter configuration object requiring `block_size` (int 2..32), `verify_nodes` (int 1..16), `mask_token_id` (int >= 0), `draft_shared_experts` (int 0..16), `draft_shared_eta` (number > 0), and `bidir_rel_bias_mode` (enum zero or abs_dist)."),
        ("tool", None, "Extract structured benchmark rows as a JSON array of `{host, concurrency, mode, tok_per_sec, accepted_len}` from this snippet: node-a C=1 greedy 33.8 tok/s (AL 1.0), mtp3 49.1 tok/s; node-a C=4 continuous 89.25 tok/s; node-b C=1 solospec tree8 125.5 tok/s (AL 3.25). Return ONLY valid JSON."),
        ("tool", None, "Write a minimal unified diff (git diff format) fixing an off-by-one bug where `if (idx <= len)` should be `if (idx < len)` in `src/ring.cpp` around line 42, plus a unit test assertion."),
        ("tool", None, "Output a compact JSON execution plan for migrating a 55 GB GGUF model between two hosts with checksum verification, rollback point, and disk precheck. Schema: `{steps: [{id, command, verify, rollback}]}`."),
        ("tool", None, "Parse this HTTP header block into a JSON object with lowercase keys and array values for duplicate headers:\nHTTP/1.1 200 OK\nContent-Type: application/json\nSet-Cookie: a=1; HttpOnly\nSet-Cookie: b=2; Secure\nX-Request-Id: req_9921\nCache-Control: no-store\nOutput ONLY JSON."),
        ("tool", None, "Generate a valid JSONL batch of 5 synthetic tool-call evaluation records, each with keys `prompt`, `expected_tool`, `expected_args`, and `difficulty` (easy, medium, or hard)."),
        ("tool", None, "Create an OpenAPI 3.1 JSON snippet describing `POST /v1/chat/completions` and `GET /slots` for a local inference server."),
        ("tool", None, "Transform this CSV into normalized JSON grouped by `layer_type` (`gdp` vs `dsa`) with aggregate counts and total bytes:\nlayer,layer_type,q_bytes,moe_bytes\n0,gdp,18874368,0\n3,dsa,25165824,1610612736\n4,gdp,18874368,1610612736\n7,dsa,25165824,1610612736\nOutput ONLY JSON."),
        ("tool", None, "Emit a strict JSON validation report for a GGUF model header checking: `n_blocks == 40`, `dim == 3072`, `n_head == 16`, `n_head_kv == 1`, `head_dim == 256`, `n_experts == 512`. Include `passed`, `checks`, and `warnings`."),
        ("tool", SAMPLE_TOOLS[1], "Query `memory_rss_bytes` and `tokens_per_second` for `nano-node-b` over the last 20 minutes to confirm headroom."),
        ("tool", SAMPLE_TOOLS[0], "Search the codebase for `SoloSpecCarryState` and read the surrounding 30 lines to verify carry slot indexing."),
        ("tool", SAMPLE_TOOLS[0], "Read `serve/src/annul_nemochonk_serve.cpp` lines 55 to 120 to check CLI flags."),
        ("tool", SAMPLE_TOOLS[1], "Check `annul-nano` logs at severity `error` containing `timeout` and fetch gateway `5xx_count` over the last 10 minutes."),
        ("tool", None, "Write a JSON configuration for a LoRA rank-compression sweep testing ranks [16, 32, 64, 128] with corresponding alpha scaling and target modules `attn_q,attn_k,attn_v,attn_output,attn_gate`."),
        ("tool", None, "Generate a structured JSON incident timeline from these notes: 02:10 alert fired on high queue depth; 02:14 found 4/4 slots stuck in long prefill; 02:19 enabled chunked prefill 512; 02:24 p95 TTFT dropped from 18s to 1.4s."),
        ("tool", None, "Format a strict JSON tool declaration for a `run_benchmark` tool accepting `endpoint_url`, `concurrency` (array of ints), `max_tokens`, `temperature`, and `prompts_file`."),
        ("tool", None, "Produce a JSON table comparing 4 quantization formats (`BF16`, `Q8_0`, `MXFP4`, `TQ4`) on `bits_per_weight`, `block_size`, `footprint_gb`, and `typical_use`."),
        ("tool", None, "Extract all function signatures and return types from this C++ header snippet into JSON `{functions: [{name, returns, params}]}`:\n`bool load_solospec(std::string_view adapter, std::string_view litetree, std::string& err);\nint32_t max_slots() const noexcept;\nvoid free_slot(int32_t slot) noexcept;`"),
        ("tool", None, "Generate a valid JSON manifest listing 3 training stages (`rollouts`, `lora_train`, `litetree_train`) with `inputs`, `outputs`, `estimated_minutes`, and `backend`."),
        ("tool", SAMPLE_TOOLS[0], "Search for `k_nc_mxfp4_moe_w1_grouped` and check whether `K=768` alignment is assumed."),
        ("tool", None, "Output a JSON object defining a 12-node speculative verification tree with `nodes: [{id, parent, depth, token_id, logp}]` where root is node 0 (parent -1) and branching occurs at depths 1 and 2."),
        ("tool", None, "Write a JSON diff summary object comparing baseline MTP-3 vs SoloSpec metrics: `{baseline_tps, solospec_tps, speedup_x, mean_accepted_len, lossless_verified}`."),
    ]
    prose_topics = [
        "Write a concise architectural RFC proposing how to share a single quantized MoE model body between verifier and block-diffusion drafter via attention LoRAs.",
        "Write a blameless postmortem for a subtle cache-coherency bug caused by forgetting to restore GDP conv/SSM state after a speculative verification rollback.",
        "Explain to a junior systems engineer how to choose between latency-optimized C=1 speculative decoding and throughput-optimized C=8 batched decoding.",
        "Write a clear code review checklist for auditing GPU attention and MoE kernels before promoting a new runtime binary to production.",
        "Draft a concise operational runbook for safely collecting on-policy rollouts from a live inference server without degrading interactive users.",
        "Compare the trade-offs of training a speculative drafter on quantized production weights (MXFP4/Q8_0 GGUF) versus BF16 teacher weights.",
        "Write a technical explanation of why on-policy rollouts dramatically improve speculative acceptance length compared to generic off-policy web text.",
        "Summarize the key engineering invariants required for lossless tree-based speculative decoding under temperature > 0 sampling.",
        "Write a short design note explaining how LiteTree 2-gram conditional rescoring fixes independence errors in parallel block-diffusion drafts.",
        "Write a crisp troubleshooting guide for diagnosing an unexpected drop in speculative acceptance length from 3.2 to 1.2 tokens/step.",
        "Explain why block-shared MoE routing cuts memory bandwidth during parallel drafting and how early-position reservation protects token-1 accuracy.",
        "Write an executive engineering summary comparing unified memory workstations (128 GB GPU UMA vs 192 GB Apple M3 Ultra) for 95B-class MoE training and serving.",
        "Draft a clear benchmark methodology document specifying warmup, seed control, concurrency levels, and statistical reporting for LLM serving speedups.",
        "Explain the intuition behind soft-embedding prediction carry across speculative verification steps and why it helps after partial rejections.",
        "Write a concise guide on clean-room Apache-2.0 implementation discipline when implementing algorithms from public research papers.",
        "Explain how hybrid linear attention (GDP) + sparse MQA-256 (DSA) layers differ in KV cache footprint and state rollback mechanics.",
        "Write a short note on why gradient checkpointing + on-the-fly MXFP4 dequantization makes LoRA fine-tuning feasible on single-node unified memory machines.",
        "Describe how to validate numerical parity between a PyTorch training harness and a C++/AQL inference runtime before running a long training job.",
        "Write a clear explanation of 3-stream wide residual hyper-connections and how diagonal retention + read/write weights stabilize deep networks.",
        "Draft a release checklist for shipping a new speculative adapter + LiteTree head artifact (checksums, parity tests, greedy match check, latency regression check).",
        "Explain how SVD rank compression (e.g., r=128 -> r=64) works on LoRA adapters and how to choose the deployment rank using retained spectral energy.",
        "Write a brief guide on diagnosing UMA transfer overhead vs GPU compute time when profiling an inference step.",
        "Explain the differences between Gated Delta Product (GDP) linear attention layers and Sparse MQA-256 (DSA) attention layers in hybrid architectures.",
        "Write a practical guide to avoiding OOM-killer casualties on shared lab hosts using systemd cgroup MemoryMax and swap monitoring.",
        "Summarize best practices for constructing a balanced held-out validation suite that accurately predicts real-world coding and reasoning speedup.",
        "Explain why F32 accumulation in softmax and RMSNorm remains essential even when weights and activations are stored in BF16/Q8_0/MXFP4.",
        "Write a concise memo comparing chain verification vs best-first tree verification when drafter top-1 accuracy is 65% vs 85%.",
        "Describe how TurboQuant FWHT-128 TQ4 quantization compresses 256-dim MQA KV caches by 3.56x while preserving inner-product accuracy.",
        "Write a short design review for an HTTP `/slots` polling guard that backs off cleanly when external traffic arrives.",
        "Explain how Gumbel hedging balances greedy high-probability branches against diverse sampling branches in tree construction.",
        "Write a clear onboarding overview of an end-to-end speculative decoding pipeline: rollout collection -> LoRA training -> LiteTree training -> runtime deployment.",
        "Draft a structured decision log entry weighing merged Q8_0 draft weights vs dynamic BF16 LoRA injection.",
        "Explain why measuring both greedy (T=0) and sampled (T=0.7) acceptance lengths is necessary to evaluate a speculative drafter fairly.",
        "Write a short engineering reflection on the value of testing edge cases (e.g., tree verify size <= 4, ragged layer types) before full-scale training.",
        "Describe how to design resumable, atomic JSONL data pipelines so multi-hour rollout jobs never corrupt or duplicate entries on interruption.",
        "Write a clear technical explanation of why token-level reasoning classification (`[THINK]`..`[/THINK]`) matters for accurate API usage ledgers.",
        "Summarize the memory budget breakdown (weights, KV cache, activations, LoRA gradients, optimizer states) for training a 40-layer hybrid MoE adapter.",
    ]

    all_items: list[dict[str, Any]] = []
    idx = 0

    def add(cat: str, prompt: str, tools: list[dict[str, Any]] | None = None) -> None:
        nonlocal idx
        # Nano reasoning efforts: "low" (minimal thinking) and "high" (thinking traces)
        effort = "high" if (idx % 5 == 0) else "low"
        temp = 0.0 if (idx % 2 == 0) else 0.6
        max_tok = 384 if effort == "low" else 512
        all_items.append({
            "category": cat,
            "reasoning_effort": effort,
            "temperature": temp,
            "max_tokens": max_tok,
            "messages": [{"role": "user", "content": prompt}],
            "tools": tools,
        })
        idx += 1

    for t in cpp_topics:
        add("cpp", f"Write clean, idiomatic C++20 code implementing {t}. Include brief comments explaining key invariants and edge cases.")
    for t in rust_topics:
        add("rust", f"Write clean, idiomatic Rust code implementing {t}. Include brief comments on ownership/invariants and a small unit test.")
    for t in python_topics:
        add("python", f"Write clean, well-typed Python 3 code implementing {t}. Keep dependencies minimal and include a brief usage example.")
    for cat, p in ts_sql_shell_topics:
        add(cat, p)
    for t in systems_topics:
        add("systems", t)
    for t in math_topics:
        add("math", t)
    for cat, tools, p in tool_json_prompts:
        add(cat, p, tools=tools)
    for t in prose_topics:
        add("prose", t)

    train_items: list[dict[str, Any]] = []
    val_items: list[dict[str, Any]] = []
    for i, item in enumerate(all_items):
        if len(val_items) < 25 and (i % 12 == 5):
            val_items.append(item)
        else:
            train_items.append(item)
    for i, it in enumerate(train_items):
        it["id"] = i
    for i, it in enumerate(val_items):
        it["id"] = i
    return train_items, val_items


class PoliteSlotGate:
    """Ensures we never exceed max_concurrency and pause whenever external callers use the serve."""

    def __init__(self, base_url: str, max_concurrency: int) -> None:
        self.slots_url = base_url.rstrip("/") + "/slots"
        self.health_url = base_url.rstrip("/") + "/health"
        self.max_concurrency = max_concurrency
        self._lock = threading.Lock()
        self._inflight = 0
        self.pauses = 0

    def check_health(self) -> dict[str, Any]:
        with urllib.request.urlopen(self.health_url, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _query_busy_slots(self) -> tuple[int, int]:
        try:
            with urllib.request.urlopen(self.slots_url, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            busy = sum(1 for s in data if s.get("is_processing"))
            return busy, len(data)
        except Exception:
            return self.max_concurrency, self.max_concurrency

    def acquire(self) -> None:
        backoff = 1.5
        while True:
            with self._lock:
                if self._inflight < self.max_concurrency:
                    busy, total = self._query_busy_slots()
                    external_busy = max(0, busy - self._inflight)
                    if external_busy == 0 and busy < min(self.max_concurrency, max(1, total - 1)):
                        self._inflight += 1
                        return
                    self.pauses += 1
            time.sleep(min(backoff, 10.0))
            backoff = min(backoff * 1.3, 10.0)

    def release(self) -> None:
        with self._lock:
            self._inflight = max(0, self._inflight - 1)


def collect_one(
    base_url: str,
    model: str,
    gate: PoliteSlotGate,
    item: dict[str, Any],
) -> dict[str, Any] | None:
    gate.acquire()
    try:
        payload: dict[str, Any] = {
            "model": model,
            "messages": item["messages"],
            "max_tokens": item["max_tokens"],
            "temperature": item["temperature"],
            "reasoning_effort": item["reasoning_effort"],
        }
        if item["temperature"] > 0.0:
            payload["top_p"] = 0.95
        if item.get("tools"):
            payload["tools"] = item["tools"]
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            base_url.rstrip("/") + "/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=240) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        choice = res["choices"][0]
        msg = choice["message"]
        finish_reason = choice.get("finish_reason")
        usage = res.get("usage", {})
        timings = res.get("timings", {})
        prompt_text = render_nano_prompt_text(
            item["messages"], item["reasoning_effort"], item.get("tools")
        )
        completion_text = render_nano_completion_text(msg, finish_reason)
        if not completion_text:
            return None
        return {
            "id": item["id"],
            "category": item["category"],
            "reasoning_effort": item["reasoning_effort"],
            "temperature": item["temperature"],
            "messages": item["messages"],
            "tools": item.get("tools"),
            "prompt_text": prompt_text,
            "completion_text": completion_text,
            "finish_reason": finish_reason,
            "prompt_tokens_srv": usage.get("prompt_tokens", 0),
            "completion_tokens_srv": usage.get("completion_tokens", 0),
            "predicted_per_second": round(float(timings.get("predicted_per_second", 0.0)), 2),
        }
    except Exception as e:
        print(f"[warn] id={item['id']} ({item['category']}) failed: {e}", file=sys.stderr, flush=True)
        return None
    finally:
        gate.release()


def run_split(
    name: str,
    items: list[dict[str, Any]],
    out_path: Path,
    base_url: str,
    model: str,
    concurrency: int,
) -> int:
    done_ids: set[int] = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done_ids.add(int(json.loads(line)["id"]))
                except Exception:
                    pass
    todo = [it for it in items if it["id"] not in done_ids]
    print(f"[{name}] total={len(items)} already_done={len(done_ids)} todo={len(todo)} -> {out_path}", flush=True)
    if not todo:
        return len(done_ids)

    gate = PoliteSlotGate(base_url, concurrency)
    health = gate.check_health()
    print(
        f"[{name}] server health ok={health.get('status')} backend={health.get('backend')} "
        f"slots_active={health.get('slots_active')}/{health.get('max_slots')}",
        flush=True,
    )
    write_lock = threading.Lock()
    completed = len(done_ids)
    total_toks = 0
    t0 = time.monotonic()

    with out_path.open("a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(collect_one, base_url, model, gate, it) for it in todo]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                if rec is None:
                    continue
                with write_lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    completed += 1
                    total_toks += int(rec.get("completion_tokens_srv", 0))
                    if completed % 10 == 0 or completed == len(items):
                        dt = max(0.001, time.monotonic() - t0)
                        print(
                            f"[{name}] {completed}/{len(items)} done | "
                            f"new_toks={total_toks} ({total_toks/dt:.1f} tok/s agg) | "
                            f"polite_pauses={gate.pauses} | elapsed={dt:.0f}s",
                            flush=True,
                        )
    return completed


def main() -> None:
    ap = argparse.ArgumentParser(description="Polite on-policy rollout collector for Mistral 5 Nano")
    ap.add_argument(
        "--base-url",
        default=os.environ.get("NANO_SERVE_URL", "http://127.0.0.1:28100"),
        help="OpenAI-compatible Nano server base URL (or env NANO_SERVE_URL)",
    )
    ap.add_argument("--model", default=os.environ.get("NANO_MODEL_ALIAS", "mistral5-nano"))
    ap.add_argument("--out-dir", default=os.environ.get("NANO_SOLOSPEC_DIR", "./solospec-nano-data"))
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--limit-train", type=int, default=0, help="Optional cap for smoke testing")
    ap.add_argument("--limit-val", type=int, default=0, help="Optional cap for smoke testing")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_items, val_items = build_prompt_bank()
    if args.limit_train > 0:
        train_items = train_items[: args.limit_train]
    if args.limit_val > 0:
        val_items = val_items[: args.limit_val]

    n_val = run_split("val", val_items, out_dir / "val_prompts.jsonl", args.base_url, args.model, args.concurrency)
    n_train = run_split("train", train_items, out_dir / "rollouts.jsonl", args.base_url, args.model, args.concurrency)
    print(f"[done] val={n_val} train={n_train} out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
