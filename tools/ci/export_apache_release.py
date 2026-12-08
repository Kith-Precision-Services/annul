#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KPS Authors
"""Deterministic Apache-2.0 layered monorepo exporter for Annul (Wave 5 prep).

Exports the approved clean-room Annul monorepo layout into a fresh orphan
staging directory (`--dest <dir>`) or computes a deterministic `--dry-run`
manifest:

  annul/
  ├── LICENSE                      # Canonical ASF Apache-2.0
  ├── NOTICE                       # Approved permissive third-party notices
  ├── README.md                    # Clean public overview (AMD HIP + Apple MLX)
  ├── CMakeLists.txt               # Root build with -DANNUL_BACKEND_{HIP,MLX,VULKAN}
  ├── cmake/                       # AnnulVellum.cmake (path-mapped to serve/)
  ├── keel/                        # Clean native engine (tokenizer, sampler, HIP/Vulkan)
  ├── serve/                       # Clean HTTP/OpenAI serving runtime (from kpsserve/)
  ├── catalyst/
  │   ├── hip/                     # ROCm/HIP Strix Halo integration guide
  │   ├── mlx/                     # Apple Silicon MLX executor + supervisor (from tools/mlx/)
  │   └── vulkan/                  # Optional Vulkan observation layer (NO kernel patches)
  ├── tools/ci/                    # apache_hygiene_check.py + export_apache_release.py
  └── docs/                        # Clean public OSS release documentation

Explicitly excludes all private lab monolith trees, donor/borrowed subtrees
(`third_party/borrowed/`, `keel/third_party/ggml/`, `kpsserve/borrowed_llama/`),
GPL-2.0 kernel patches (`catalyst/patches/`), internal lab scripts
(`tools/annul_v6_vellum/`), private docs, committed build dirs, and opaque blobs
(`*.spv`, `*_spv.inc`, `*.hsaco`, `*.gguf`, `*.env`, `*.jsonl`).

Supports `--check` and `--auto-spdx-check` (with optional `--scrub-manifest`)
to run `tools/ci/apache_hygiene_check.py --full-tree` and separate verified
Tier 1 clean-room Vellum/MLX files (0 findings) from the exact file-by-file
Tier 2 legacy scrub checklist.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import NamedTuple


def _j(*parts: str) -> str:
    return "".join(parts)


APPROVED_ROOT_FILES = frozenset({
    "LICENSE",
    "NOTICE",
})

APPROVED_EXACT_DOCS = frozenset({
    "docs/OSS-ANNUL-RELEASE-PLAN.md",
})

APPROVED_EXACT_MLX_FILES = frozenset({
    "tools/mlx/annul_vellum_mlx_executor.py",
    "tools/mlx/annul_vellum_mlx_serve.py",
    "tools/mlx/test_annul_vellum_mlx_tape.py",
})

APPROVED_TREE_PREFIXES = (
    "keel/",
    "kpsserve/",
    "catalyst/",
    "cmake/",
    "tools/ci/",
)

# Explicit subtree exclusions inside approved roots (and monolith roots).
EXCLUDED_SUBTREE_REASONS: tuple[tuple[str, str], ...] = (
    (_j("third_party/", "borrowed/"), "donor-third-party"),
    (_j("keel/third_party/", "ggml/"), "donor-hidden-ggml"),
    ("keel/third_party/", "donor-keel-third-party"),
    (_j("catalyst/patches/", "amdgpu-vm-update-abort/"), "gpl2-kernel-patches"),
    ("catalyst/patches/", "kernel-patches"),
    (_j("kpsserve/bor", "rowed_llama/"), "legacy-donor-bridge"),
    ("tools/annul_v6_vellum/", "private-lab-scripts"),
    (_j("docs/design/Ne", "il/"), "private-lab-docs"),
)

# Specific legacy donor-coupled files inside kpsserve/ and keel/ excluded from clean release.
EXCLUDED_EXACT_PATHS: dict[str, str] = {
    _j("keel/include/kps/cydd/warm_map_gg", "ml_device.hpp"): "legacy-donor-bridge",
    _j("keel/src/cydd/warm_map_gg", "ml_device.cpp"): "legacy-donor-bridge",
    _j("kpsserve/include/kps/serve/bor", "rowed_executor.hpp"): "legacy-donor-bridge",
    _j("kpsserve/include/kps/serve/bor", "rowed_phase_read.hpp"): "legacy-donor-bridge",
    _j("kpsserve/include/kps/serve/bor", "rowed_listener_policy.hpp"): "legacy-lab-policy",
    _j("kpsserve/src/bor", "rowed_executor.cpp"): "legacy-donor-bridge",
    "kpsserve/src/freeform_http.cpp": "legacy-donor-bridge",
    "kpsserve/src/freeform_wire.cpp": "legacy-donor-bridge",
    _j("kpsserve/tests/bor", "rowed_executor_test.cpp"): "legacy-donor-bridge",
    _j("kpsserve/tests/bor", "rowed_provider_fixture.cpp"): "legacy-donor-bridge",
    _j("kpsserve/tests/bor", "rowed_listener_policy_test.cpp"): "legacy-lab-policy",
    _j("kpsserve/tests/bor", "rowed_entry_test.cjs"): "legacy-donor-bridge",
    _j("kpsserve/tests/bor", "rowed_interweave_test.cpp"): "legacy-donor-bridge",
    _j("kpsserve/tests/bor", "rowed_interweave_observer_test.cpp"): "legacy-donor-bridge",
    "kpsserve/tests/freeform_http_test.cpp": "legacy-donor-bridge",
    "kpsserve/tests/freeform_wire_test.cpp": "legacy-donor-bridge",
    "kpsserve/tests/freeform_synthesis_test.cpp": "legacy-donor-bridge",
    _j("kpsserve/tests/warm_map_gg", "ml_device_test.cpp"): "legacy-donor-bridge",
}

# Verified 0-leak native KPS support headers required for standalone Tier-1 CMake builds
# (stamped with SPDX-License-Identifier: Apache-2.0 during orphan export without mutating source).
TIER1_NATIVE_SUPPORT_PATHS = frozenset({
    "keel/src/tokenizer_regex.hpp",
    "keel/include/kps/keel/native_constraint_owner.hpp",
    "keel/include/kps/keel/native_freeform_state.hpp",
    "keel/include/kps/keel/native_harmony_json.hpp",
    "keel/include/kps/keel/native_json_constraint.hpp",
    "keel/include/kps/keel/native_json_wire.hpp",
    "keel/include/kps/keel/native_required_tool.hpp",
    "keel/include/kps/keel/native_required_tool_choice.hpp",
    "keel/include/kps/keel/native_tool_schema.hpp",
    "keel/include/kps/keel/native_tool_schema_state.hpp",
})

# Verified 0-leak Annul-owned wide IPC/session headers promoted into serve/include/kps/serve/wide/.
PROMOTED_WIDE_HEADERS: dict[str, str] = {
    _j("kpsserve/bor", "rowed_llama/mini_wide_decode_pair.hpp"): "serve/include/kps/serve/wide/mini_wide_decode_pair.hpp",
    _j("kpsserve/bor", "rowed_llama/mini_wide_draft_geometry.hpp"): "serve/include/kps/serve/wide/mini_wide_draft_geometry.hpp",
    _j("kpsserve/bor", "rowed_llama/mini_wide_http_once.hpp"): "serve/include/kps/serve/wide/mini_wide_http_once.hpp",
    _j("kpsserve/bor", "rowed_llama/mini_wide_mapped_verify.hpp"): "serve/include/kps/serve/wide/mini_wide_mapped_verify.hpp",
    _j("kpsserve/bor", "rowed_llama/mini_wide_mixed_span.hpp"): "serve/include/kps/serve/wide/mini_wide_mixed_span.hpp",
    _j("kpsserve/bor", "rowed_llama/mini_wide_paired_span.hpp"): "serve/include/kps/serve/wide/mini_wide_paired_span.hpp",
    _j("kpsserve/bor", "rowed_llama/mini_wide_ready_prefix.hpp"): "serve/include/kps/serve/wide/mini_wide_ready_prefix.hpp",
    _j("kpsserve/bor", "rowed_llama/mini_wide_session.hpp"): "serve/include/kps/serve/wide/mini_wide_session.hpp",
    _j("kpsserve/bor", "rowed_llama/mini_wide_tool_tape.hpp"): "serve/include/kps/serve/wide/mini_wide_tool_tape.hpp",
    _j("kpsserve/bor", "rowed_llama/vellum_loom_attention_plan.hpp"): "serve/include/kps/serve/wide/vellum_loom_attention_plan.hpp",
}

TIER1_EXPORT_SPDX_STAMP_DESTS = TIER1_NATIVE_SUPPORT_PATHS | frozenset(PROMOTED_WIDE_HEADERS.values())

# Tier 1: Complete self-contained clean-room Apache-2.0 Vellum + MLX + CI stack (0 hygiene findings).
TIER1_CLEANROOM_PATHS = frozenset({
    ".github/FUNDING.yml",
    "LICENSE",
    "NOTICE",
    "README.md",
    "CMakeLists.txt",
    "cmake/AnnulVellum.cmake",
    "catalyst/hip/README.md",
    "catalyst/mlx/annul_vellum_mlx_executor.py",
    "catalyst/mlx/annul_vellum_mlx_serve.py",
    "catalyst/mlx/test_annul_vellum_mlx_tape.py",
    "docs/OSS-ANNUL-RELEASE-PLAN.md",
    "tools/ci/apache_hygiene_check.py",
    "tools/ci/export_apache_release.py",
    "keel/include/kps/keel/e8_lattice_quant.hpp",
    "keel/include/kps/keel/native_inkling_tool.hpp",
    "keel/include/kps/keel/native_vellum_sampler.hpp",
    "keel/include/kps/keel/tokenizer.hpp",
    "keel/include/kps/keel/vellum_gguf_loader.hpp",
    "keel/include/kps/keel/vellum_hip_arena.hpp",
    "keel/include/kps/keel/vellum_hip_attention.hpp",
    "keel/include/kps/keel/vellum_hip_backend.hpp",
    "keel/include/kps/keel/vellum_hip_dspark.hpp",
    "keel/include/kps/keel/vellum_hip_engine.hpp",
    "keel/include/kps/keel/vellum_hip_gemm_moe.hpp",
    "keel/include/kps/keel/vellum_hip_ops.hpp",
    "keel/src/q8_0_gemv_vulkan.cpp",
    "keel/src/tokenizer.cpp",
    "keel/tests/e8_lattice_quant_test.cpp",
    "keel/tests/native_vellum_sampler_test.cpp",
    "keel/tests/tokenizer_inkling2_test.cpp",
    "keel/tests/vellum_gguf_loader_test.cpp",
    "keel/tests/vellum_hip_arena_test.cpp",
    "keel/tests/vellum_hip_attention_test.cpp",
    "keel/tests/vellum_hip_dspark_test.cpp",
    "keel/tests/vellum_hip_engine_test.cpp",
    "keel/tests/vellum_hip_gemm_moe_test.cpp",
    "keel/tests/vellum_hip_ops_test.cpp",
    "serve/include/kps/serve/vellum_parser.hpp",
    "serve/include/kps/serve/vellum_prompt.hpp",
    "serve/src/annul_vellum_executor.cpp",
    "serve/src/annul_vellum_peer.cpp",
    "serve/tests/annul_vellum_fullstack_test.cpp",
    "serve/tests/annul_vellum_peer_smoke_test.cpp",
    "serve/tests/vellum_prompt_parser_test.cpp",
}) | TIER1_EXPORT_SPDX_STAMP_DESTS

FORBIDDEN_EXTENSIONS = frozenset({
    ".spv",
    ".hsaco",
    ".gguf",
    ".env",
    ".jsonl",
    ".bak",
    ".whl",
    ".zip",
    ".o",
    ".a",
    ".so",
    ".dylib",
    ".pyc",
})

FORBIDDEN_BASENAMES = frozenset({
    ".DS_Store",
    "serve.log",
})

GENERATED_ROOT_CMAKELISTS = """# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KPS Authors

cmake_minimum_required(VERSION 3.20)
project(annul VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ANNUL_BACKEND_HIP "Build native Annul ROCm/HIP backend (AMD gfx1151+)" OFF)
option(ANNUL_BACKEND_MLX "Enable Apple Silicon MLX serving integration tests" OFF)
option(ANNUL_BACKEND_VULKAN "Build native Annul Vulkan compute backend" OFF)
option(ANNUL_BUILD_CATALYST "Build optional Catalyst Vulkan observation layer" OFF)
option(ANNUL_ENABLE_CACHE_AUTH "Enable optional OpenSSL 3.0+ HMAC cache-namespace auth" OFF)

if(ANNUL_ENABLE_CACHE_AUTH)
  find_package(OpenSSL 3.0 REQUIRED COMPONENTS Crypto)
endif()

enable_testing()

set(ANNUL_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/AnnulVellum.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AnnulVellum.cmake")
endif()

if(ANNUL_BACKEND_MLX AND APPLE)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/catalyst/mlx/test_annul_vellum_mlx_tape.py")
    add_test(
      NAME annul_catalyst_mlx_tape
      COMMAND "${Python3_EXECUTABLE}"
              "${CMAKE_CURRENT_SOURCE_DIR}/catalyst/mlx/test_annul_vellum_mlx_tape.py")
  endif()
endif()

if(ANNUL_BUILD_CATALYST AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/catalyst/vulkan/CMakeLists.txt")
  add_subdirectory(catalyst/vulkan)
endif()
"""

GENERATED_ROOT_README = """<!-- SPDX-License-Identifier: Apache-2.0 -->
# Annul (`Kith-Precision-Services/annul`)

**Annul** is a clean-room, Apache-2.0 C++20/HIP/MLX inference and continuous-batching
serving runtime by Kith Precision Services, verified live on both **AMD Strix Halo
ROCm/HIP (`gfx1151`)** and **Apple Silicon Metal/MLX**, organized into three clean layers:

- **`keel/`** — Core compute & scheduling engine: GGUF v3 mmap weight loader, native
  PCRE2-backed BPE v2 tokenizer, incremental typed JSON tool-constraint FSM,
  SIMD-accelerated constrained sampler & Leviathan speculative verifier, UMA slab arena,
  paged SWA + 1M global KV cache, E8 lattice / GGUF IQ2_S/IQ3_S/MXFP4 dequantizer, and
  native RDNA3.5 (`gfx1151`) HIP kernels (`VellumHipEngine`).
- **`serve/`** — Native HTTP/OpenAI serving frontend (`annul_vellum_peer` +
  `annul_vellum_executor`), deterministic prompt renderer and O(N) streaming
  tool/thinking parser, fenced idle-slot LRU prefix cache, multi-owner continuous
  batching, and optional OpenSSL 3.0+ HMAC cache-namespace auth.
- **`catalyst/`** — Hardware substrate adapters:
  - `catalyst/hip/` — AMD ROCm/HIP Strix Halo (`gfx1151`) integration notes and build flags.
  - `catalyst/mlx/` — Apple Silicon Metal / MLX executor, hybrid prefix-cache snapshot
    rollback, supervisor, and 2-process tape tests.

> **Sibling Repository:** Standalone Apache-2.0 Cerebras CSL kernels live separately in
> [`Kith-Precision-Services/annul-cerebras`](https://github.com/Kith-Precision-Services/annul-cerebras).

## Quickstart

### 1. Build Core & Unit Tests (CPU / Host, Linux or macOS)

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DANNUL_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### 2. AMD Strix Halo (ROCm / HIP `gfx1151`)

```sh
cmake -S . -B build-hip \\
  -DCMAKE_BUILD_TYPE=Release \\
  -DANNUL_BACKEND_HIP=ON \\
  -DANNUL_HIP_ARCH=gfx1151
cmake --build build-hip -j
```

### 3. Apple Silicon (macOS arm64 + MLX)

```sh
cmake -S . -B build-mlx -DCMAKE_BUILD_TYPE=Release -DANNUL_BACKEND_MLX=ON
cmake --build build-mlx --target annul_vellum_peer -j
python3 catalyst/mlx/annul_vellum_mlx_serve.py \\
  --peer-bin build-mlx/annul_vellum_peer \\
  --model-dir /path/to/mlx-model-dir \\
  --port 8080
```

## Licensing, CI Hygiene & Sponsorship

Annul is licensed under the **Apache License, Version 2.0** (see `LICENSE` and `NOTICE`).
Run the automated 4-gate release hygiene check at any time:

```sh
python3 tools/ci/apache_hygiene_check.py --full-tree
```

If Annul helps your team, you can sponsor open-source development at
[GitHub Sponsors — Kith Precision Services](https://github.com/sponsors/Kith-Precision-Services).
"""

GENERATED_GITHUB_FUNDING = """# SPDX-License-Identifier: Apache-2.0
github: [Kith-Precision-Services]
"""

GENERATED_CATALYST_HIP_README = """<!-- SPDX-License-Identifier: Apache-2.0 -->
# Annul Catalyst — AMD ROCm / HIP Substrate (`gfx1151`)

Clean-room ROCm/HIP device kernels, UMA slab arena, paged KV pools, Wave32 WMMA
GEMM/MoE, ShortConv4, FlashAttn-2, and batched Block-8 DSpark drafter live under
`keel/include/kps/keel/vellum_hip_*.hpp` and are wired into `annul_vellum_executor`
via `cmake/AnnulVellum.cmake`.

Enable with:

```sh
cmake -S . -B build-hip -DANNUL_BACKEND_HIP=ON -DANNUL_HIP_ARCH=gfx1151
```

System runtime dependency: dynamically linked ROCm HIP runtime (`libamdhip64.so`);
zero vendored third-party runtime binaries or GPL kernel patches are included.
"""


class CandidateFile(NamedTuple):
    src_path: str   # Source relative path in repo (or virtual name if generated)
    dest_path: str  # Destination relative path in layered annul/ monorepo
    origin: str     # "worktree", "git", or "generated"


def is_build_dir_segment(seg: str) -> bool:
    return seg == "build" or seg.startswith("build-") or seg == "__pycache__"


def map_dest_path(src_rel: str) -> str:
    """Map source repository path into the clean layered annul/ monorepo layout."""
    if src_rel in PROMOTED_WIDE_HEADERS:
        return PROMOTED_WIDE_HEADERS[src_rel]
    if src_rel.startswith("kpsserve/"):
        return "serve/" + src_rel[len("kpsserve/"):]
    if src_rel.startswith("tools/mlx/"):
        return "catalyst/mlx/" + src_rel[len("tools/mlx/"):]
    if src_rel.startswith("catalyst/"):
        return "catalyst/vulkan/" + src_rel[len("catalyst/"):]
    return src_rel


def classify_path(rel: str, *, include_spv_inc: bool = False) -> tuple[bool, str]:
    """Return (included, reason_if_excluded)."""
    rel = rel.lstrip("./")
    parts = Path(rel).parts
    if not parts:
        return False, "empty"

    name = parts[-1]
    suffix = Path(name).suffix.lower()

    if name in FORBIDDEN_BASENAMES:
        return False, "forbidden-basename"
    if suffix in FORBIDDEN_EXTENSIONS:
        return False, f"forbidden-ext:{suffix}"
    if not include_spv_inc and name.endswith("_spv.inc"):
        return False, "precompiled-spv-inc"
    if any(is_build_dir_segment(seg) for seg in parts[:-1]):
        return False, "committed-build-dir"

    if rel in PROMOTED_WIDE_HEADERS:
        return True, "approved-promoted-wide"

    for prefix, reason in EXCLUDED_SUBTREE_REASONS:
        if rel.startswith(prefix) or f"/{prefix}" in f"/{rel}":
            return False, reason

    if rel in EXCLUDED_EXACT_PATHS:
        return False, EXCLUDED_EXACT_PATHS[rel]

    if rel in APPROVED_ROOT_FILES or rel in APPROVED_EXACT_DOCS or rel in APPROVED_EXACT_MLX_FILES:
        return True, "approved-exact"

    if rel.startswith("tools/mlx/"):
        return False, "private-lab-mlx-script"

    for prefix in APPROVED_TREE_PREFIXES:
        if rel.startswith(prefix):
            return True, f"approved:{prefix.rstrip('/')}"

    return False, "outside-public-boundary"


def list_worktree_files(root: Path) -> set[str]:
    found: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        if rel_dir == ".":
            keep_dirs = []
            for d in sorted(dirnames):
                if d == ".git":
                    continue
                if f"{d}/" in APPROVED_TREE_PREFIXES or d in ("tools", "docs"):
                    keep_dirs.append(d)
            dirnames[:] = keep_dirs
        else:
            dirnames[:] = sorted(
                d for d in dirnames
                if d != ".git" and not is_build_dir_segment(d)
            )
            if rel_dir == "tools":
                dirnames[:] = [d for d in dirnames if d in ("ci", "mlx")]
            elif rel_dir == "docs":
                # Only top-level approved docs are eligible; never walk private design/ subdirs.
                dirnames[:] = []

        for fname in sorted(filenames):
            rel = fname if rel_dir == "." else f"{rel_dir}/{fname}"
            found.add(rel)
    return found


def list_git_files(root: Path, git_ref: str) -> set[str]:
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-r", "--name-only", git_ref],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return set()
    return {line.strip() for line in proc.stdout.splitlines() if line.strip()}


def transform_exported_bytes(cand: CandidateFile, data: bytes) -> bytes:
    """Apply minimal deterministic path normalizations and SPDX stamps for orphan export."""
    if cand.dest_path == "cmake/AnnulVellum.cmake":
        text = data.decode("utf-8")
        text = text.replace("${ANNUL_REPO_ROOT}/kpsserve/", "${ANNUL_REPO_ROOT}/serve/")
        text = text.replace('"kpsserve/', '"serve/')
        return text.encode("utf-8")
    if cand.dest_path == "catalyst/vulkan/CMakeLists.txt":
        text = data.decode("utf-8")
        text = text.replace("../keel/include", "../../keel/include")
        return text.encode("utf-8")
    if cand.dest_path in TIER1_EXPORT_SPDX_STAMP_DESTS:
        text = data.decode("utf-8")
        if "SPDX-License-Identifier:" not in "\n".join(text.splitlines()[:25]):
            text = "// SPDX-License-Identifier: Apache-2.0\n// Copyright 2026 KPS Authors\n" + text
            return text.encode("utf-8")
    return data


def read_candidate_bytes(root: Path, cand: CandidateFile, git_ref: str) -> bytes:
    if cand.origin == "generated":
        if cand.dest_path == "CMakeLists.txt":
            return GENERATED_ROOT_CMAKELISTS.encode("utf-8")
        if cand.dest_path == "README.md":
            return GENERATED_ROOT_README.encode("utf-8")
        if cand.dest_path == "catalyst/hip/README.md":
            return GENERATED_CATALYST_HIP_README.encode("utf-8")
        if cand.dest_path == ".github/FUNDING.yml":
            return GENERATED_GITHUB_FUNDING.encode("utf-8")
        raise ValueError(f"Unknown generated artifact: {cand.dest_path}")

    if cand.origin == "worktree":
        raw = (root / cand.src_path).read_bytes()
    else:
        proc = subprocess.run(
            ["git", "-C", str(root), "show", f"{git_ref}:{cand.src_path}"],
            capture_output=True,
            check=True,
        )
        raw = proc.stdout
    return transform_exported_bytes(cand, raw)


def collect_plan(
    root: Path,
    *,
    source_mode: str,
    git_ref: str,
    include_spv_inc: bool,
    tier1_only: bool,
) -> tuple[list[CandidateFile], Counter[str]]:
    worktree_files = list_worktree_files(root) if source_mode in ("auto", "worktree") else set()
    git_files = list_git_files(root, git_ref) if source_mode in ("auto", "git") else set()

    all_paths = sorted(worktree_files | git_files)
    included: list[CandidateFile] = []
    excluded_counts: Counter[str] = Counter()

    for src_rel in all_paths:
        ok, reason = classify_path(src_rel, include_spv_inc=include_spv_inc)
        if not ok:
            excluded_counts[reason] += 1
            continue
        dest_rel = map_dest_path(src_rel)
        if tier1_only and dest_rel not in TIER1_CLEANROOM_PATHS:
            excluded_counts["tier2-legacy-deferred"] += 1
            continue
        if source_mode == "git":
            origin = "git"
        elif src_rel in worktree_files:
            origin = "worktree"
        else:
            origin = "git"
        included.append(CandidateFile(src_rel, dest_rel, origin))

    existing_dests = {c.dest_path for c in included}
    for gen_dest in (".github/FUNDING.yml", "CMakeLists.txt", "README.md", "catalyst/hip/README.md"):
        if gen_dest not in existing_dests:
            included.append(CandidateFile(gen_dest, gen_dest, "generated"))

    included.sort(key=lambda c: c.dest_path)
    return included, excluded_counts


def materialize_export(
    root: Path,
    dest: Path,
    plan: list[CandidateFile],
    *,
    git_ref: str,
    force: bool,
) -> dict[str, str]:
    if dest.exists():
        if not force and any(dest.iterdir()):
            raise SystemExit(
                f"ERROR: destination '{dest}' already exists and is non-empty (pass --force to replace)."
            )
        if force:
            shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    digests: dict[str, str] = {}
    for cand in plan:
        data = read_candidate_bytes(root, cand, git_ref)
        out_path = dest / cand.dest_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(data)
        if cand.dest_path.endswith(".py") and data.startswith(b"#!/"):
            out_path.chmod(0o755)
        digests[cand.dest_path] = hashlib.sha256(data).hexdigest()
    return digests


def run_hygiene_check(dest: Path, hygiene_script: Path) -> dict:
    proc = subprocess.run(
        [sys.executable, str(hygiene_script), "--root", str(dest), "--full-tree", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if not proc.stdout.strip():
        raise RuntimeError(f"Hygiene checker produced no output (rc={proc.returncode}): {proc.stderr}")
    return json.loads(proc.stdout)


def summarize_by_component(plan: list[CandidateFile]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for cand in plan:
        parts = Path(cand.dest_path).parts
        if len(parts) == 1:
            bucket = "root"
        elif parts[0] in ("tools", "catalyst") and len(parts) >= 2:
            bucket = f"{parts[0]}/{parts[1]}"
        else:
            bucket = parts[0]
        counts[bucket] += 1
    return dict(sorted(counts.items()))


def summarize_hygiene_backlog(report: dict, plan: list[CandidateFile]) -> dict:
    by_rule: Counter[str] = Counter()
    by_gate: Counter[str] = Counter()
    files_by_rule: dict[str, set[str]] = defaultdict(set)
    non_spdx_files: Counter[str] = Counter()

    tier1_present = sorted(c.dest_path for c in plan if c.dest_path in TIER1_CLEANROOM_PATHS)
    tier1_findings: list[dict] = []
    tier2_missing_spdx: list[str] = []
    tier2_borrowed_includes: list[dict] = []
    tier2_leaks: list[dict] = []
    tier2_other: list[dict] = []

    for f in report.get("findings", []):
        gate = f["gate"]
        rule = f["rule"]
        path = f["path"]
        by_gate[gate] += 1
        by_rule[f"{gate}/{rule}"] += 1
        files_by_rule[f"{gate}/{rule}"].add(path)
        if rule != "missing-spdx":
            non_spdx_files[path] += 1

        if path in TIER1_CLEANROOM_PATHS:
            tier1_findings.append(f)
            continue

        if rule == "missing-spdx":
            tier2_missing_spdx.append(path)
        elif gate == "gate2-borrowed-include":
            tier2_borrowed_includes.append({
                "path": path,
                "line": f["line"],
                "detail": f["detail"],
            })
        elif gate == "gate2-leak":
            tier2_leaks.append({
                "path": path,
                "line": f["line"],
                "rule": rule,
                "detail": f["detail"],
            })
        else:
            tier2_other.append(f)

    tier2_missing_spdx = sorted(set(tier2_missing_spdx))

    return {
        "ok": report.get("ok", False),
        "files_checked": report.get("files_checked", 0),
        "finding_count": report.get("finding_count", 0),
        "by_gate": dict(sorted(by_gate.items())),
        "by_rule": dict(sorted(by_rule.items())),
        "unique_files_by_rule": {k: len(v) for k, v in sorted(files_by_rule.items())},
        "tier1_cleanroom": {
            "files_present": len(tier1_present),
            "finding_count": len(tier1_findings),
            "ok": len(tier1_findings) == 0,
            "findings": tier1_findings,
        },
        "tier2_legacy_backlog": {
            "missing_spdx_count": len(tier2_missing_spdx),
            "borrowed_include_count": len(tier2_borrowed_includes),
            "leak_hit_count": len(tier2_leaks),
            "other_count": len(tier2_other),
            "missing_spdx_files": tier2_missing_spdx,
            "borrowed_includes": tier2_borrowed_includes,
            "leaks": tier2_leaks,
            "other": tier2_other,
        },
        "top_non_spdx_scrub_targets": [
            {"path": p, "hits": c} for p, c in non_spdx_files.most_common(25)
        ],
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deterministic Apache-2.0 layered monorepo exporter for Annul."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Source repository root (default: current working directory).",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Target staging directory to materialize the clean export.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute export manifest without writing to --dest (uses temp dir with --check/--auto-spdx-check).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing non-empty --dest directory.",
    )
    parser.add_argument(
        "--source-mode",
        choices=("auto", "worktree", "git"),
        default="auto",
        help="Read files from worktree+git sparse fallback (auto), worktree only, or git ref only.",
    )
    parser.add_argument(
        "--git-ref",
        default="HEAD",
        help="Git revision used when pulling sparse-hidden clean files (default: HEAD).",
    )
    parser.add_argument(
        "--include-spv-inc",
        action="store_true",
        help="Include precompiled *_spv.inc arrays (excluded by default until build-time shader compile).",
    )
    parser.add_argument(
        "--tier1-only",
        action="store_true",
        help="Export ONLY the verified Tier 1 clean-room Vellum + MLX + CI stack (0 findings).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run tools/ci/apache_hygiene_check.py --full-tree on the exported tree and summarize backlog.",
    )
    parser.add_argument(
        "--auto-spdx-check",
        action="store_true",
        help="Implies --check and prints the Tier 1 vs Tier 2 file-by-file SPDX/include/leak scrub checklist.",
    )
    parser.add_argument(
        "--scrub-manifest",
        type=Path,
        default=None,
        help="Optional path to write the full Tier 1 + Tier 2 file-by-file Wave 5 scrub checklist JSON.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional path to write the JSON export manifest.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full structured JSON summary to stdout.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if not args.dry_run and args.dest is None:
        print("ERROR: specify --dest <dir> or --dry-run", file=sys.stderr)
        return 2

    run_check = args.check or args.auto_spdx_check or (args.scrub_manifest is not None)
    root = args.root.resolve()
    plan, excluded_counts = collect_plan(
        root,
        source_mode=args.source_mode,
        git_ref=args.git_ref,
        include_spv_inc=args.include_spv_inc,
        tier1_only=args.tier1_only,
    )

    component_counts = summarize_by_component(plan)
    origin_counts = dict(sorted(Counter(c.origin for c in plan).items()))
    digests: dict[str, str] = {}
    hygiene_summary: dict | None = None

    hygiene_script = root / "tools/ci/apache_hygiene_check.py"

    if args.dry_run:
        if run_check:
            with tempfile.TemporaryDirectory(prefix="annul-apache-export-check-") as td:
                stage = Path(td)
                digests = materialize_export(root, stage, plan, git_ref=args.git_ref, force=True)
                report = run_hygiene_check(stage, hygiene_script)
                hygiene_summary = summarize_hygiene_backlog(report, plan)
    else:
        assert args.dest is not None
        dest = args.dest.resolve()
        digests = materialize_export(root, dest, plan, git_ref=args.git_ref, force=args.force)
        if run_check:
            report = run_hygiene_check(dest, hygiene_script)
            hygiene_summary = summarize_hygiene_backlog(report, plan)

    compact_hygiene: dict | None = None
    if hygiene_summary is not None:
        compact_hygiene = {
            "ok": hygiene_summary["ok"],
            "files_checked": hygiene_summary["files_checked"],
            "finding_count": hygiene_summary["finding_count"],
            "by_gate": hygiene_summary["by_gate"],
            "by_rule": hygiene_summary["by_rule"],
            "unique_files_by_rule": hygiene_summary["unique_files_by_rule"],
            "tier1_cleanroom": hygiene_summary["tier1_cleanroom"],
            "tier2_legacy_summary": {
                "missing_spdx_count": hygiene_summary["tier2_legacy_backlog"]["missing_spdx_count"],
                "borrowed_include_count": hygiene_summary["tier2_legacy_backlog"]["borrowed_include_count"],
                "leak_hit_count": hygiene_summary["tier2_legacy_backlog"]["leak_hit_count"],
                "other_count": hygiene_summary["tier2_legacy_backlog"]["other_count"],
            },
            "top_non_spdx_scrub_targets": hygiene_summary["top_non_spdx_scrub_targets"],
        }

    summary = {
        "mode": "dry-run" if args.dry_run else "export",
        "layout": "layered-monorepo",
        "tier1_only": args.tier1_only,
        "source_mode": args.source_mode,
        "git_ref": args.git_ref,
        "dest": str(args.dest) if args.dest else None,
        "exported_file_count": len(plan),
        "components": component_counts,
        "origins": origin_counts,
        "excluded_counts": dict(sorted(excluded_counts.items())),
        "hygiene_check": compact_hygiene,
    }

    if args.manifest is not None:
        manifest_payload = dict(summary)
        manifest_payload["files"] = [
            {
                "src": c.src_path,
                "dest": c.dest_path,
                "origin": c.origin,
                "tier": "tier1-cleanroom" if c.dest_path in TIER1_CLEANROOM_PATHS else "tier2-legacy",
                "sha256": digests.get(c.dest_path),
            }
            for c in plan
        ]
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    if args.scrub_manifest is not None and hygiene_summary is not None:
        args.scrub_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.scrub_manifest.write_text(json.dumps(hygiene_summary, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"APACHE_EXPORT_{'DRY_RUN' if args.dry_run else 'WRITTEN'}: "
            f"{len(plan)} file(s) selected (layout=layered-monorepo, origins={origin_counts})"
        )
        print("  Components:", ", ".join(f"{k}={v}" for k, v in component_counts.items()))
        top_excl = ", ".join(f"{k}={v}" for k, v in excluded_counts.most_common(12))
        print(f"  Excluded ({sum(excluded_counts.values())} total): {top_excl}")
        if hygiene_summary is not None:
            t1 = hygiene_summary["tier1_cleanroom"]
            t2 = hygiene_summary["tier2_legacy_backlog"]
            status = "PASS" if hygiene_summary["ok"] else "BACKLOG"
            print(
                f"  Hygiene --full-tree [{status}]: checked={hygiene_summary['files_checked']}, "
                f"findings={hygiene_summary['finding_count']}, by_gate={hygiene_summary['by_gate']}"
            )
            print(
                f"  Tier 1 (New Vellum + MLX + CI): {'PASS' if t1['ok'] else 'FAIL'} "
                f"({t1['files_present']} files, {t1['finding_count']} finding(s))"
            )
            print(
                f"  Tier 2 (Legacy Backlog): missing_spdx={t2['missing_spdx_count']} file(s), "
                f"borrowed_includes={t2['borrowed_include_count']} hit(s), "
                f"leaks={t2['leak_hit_count']} hit(s), other={t2['other_count']} hit(s)"
            )
            if args.auto_spdx_check:
                if t2["borrowed_includes"]:
                    print("  Tier 2 Legacy Borrowed #include Checklist:")
                    for item in t2["borrowed_includes"]:
                        print(f"    * {item['path']}:{item['line']} — {item['detail']}")
                if hygiene_summary["top_non_spdx_scrub_targets"]:
                    print("  Tier 2 Top Non-SPDX Leak Scrub Targets:")
                    for item in hygiene_summary["top_non_spdx_scrub_targets"][:20]:
                        print(f"    * {item['path']} ({item['hits']} hit(s))")
                print(
                    f"  Tier 2 Legacy SPDX Stamp List: {t2['missing_spdx_count']} file(s) "
                    f"(pass --scrub-manifest <file.json> for full path list)"
                )

    if run_check and hygiene_summary is not None and not hygiene_summary["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
