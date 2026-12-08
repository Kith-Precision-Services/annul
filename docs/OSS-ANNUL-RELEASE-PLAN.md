<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright 2026 KPS Authors -->
# Annul Open-Source Apache-2.0 Release Plan (`Kith-Precision-Services/annul`)

This document specifies the clean-room Apache-2.0 monorepo boundary, CMake build
toggles, third-party `NOTICE` inventory, and 4-gate CI hygiene checklist for
publishing **`Kith-Precision-Services/annul`** (`keel/`, `serve/`, `catalyst/`)
as a fresh-history public repository supporting both **AMD ROCm/HIP
(`gfx1151`+)** and **Apple Silicon Metal/MLX**, alongside the separate sibling
repository **`Kith-Precision-Services/annul-cerebras`** (standalone CSL kernels)
and GitHub Sponsors at `https://github.com/sponsors/Kith-Precision-Services`.

> **Release Invariant:** Never push or filter-rewrite the private monolith git
> history into a public remote. Always materialize the public release into a
> fresh orphan repository using `tools/ci/export_apache_release.py` and gate
> every commit with `tools/ci/apache_hygiene_check.py --full-tree`.

---

## 1. Layered Public Monorepo Layout (`annul/`)

```text
annul/
├── .github/FUNDING.yml             # GitHub Sponsors (Kith-Precision-Services)
├── LICENSE                         # Canonical ASF Apache License 2.0
├── NOTICE                          # KPS copyright + approved permissive notices
├── README.md                       # Public architecture & AMD HIP / Apple MLX quickstart
├── CMakeLists.txt                  # Root CMake entry exposing backend toggles
├── cmake/
│   └── AnnulVellum.cmake           # Clean-room Vellum targets & CTest suite
├── keel/                           # Core engine: GGUF v3, BPE v2, tool FSM, sampler,
│   ├── include/kps/keel/           # E8 lattice dequant, UMA arena, paged KV, HIP/Vulkan ops
│   ├── src/                        # Zero precompiled *.spv / *_spv.inc blobs
│   └── tests/
├── serve/                          # Native HTTP/OpenAI frontend (from clean kpsserve/)
│   ├── include/kps/serve/          # HttpEdge, VellumPrompt, VellumParser, scheduler, wide IPC
│   ├── src/                        # annul_vellum_peer, annul_vellum_executor
│   └── tests/
├── catalyst/                       # Hardware substrate adapters (zero GPL kernel patches)
│   ├── hip/                        # AMD ROCm/HIP Strix Halo (gfx1151) integration guide
│   ├── mlx/                        # Apple Silicon MLX executor, supervisor & 2-proc tape tests
│   └── vulkan/                     # Optional Vulkan observation & node byte-budget layer
├── tools/
│   └── ci/                         # apache_hygiene_check.py, export_apache_release.py
└── docs/
    └── OSS-ANNUL-RELEASE-PLAN.md   # Public release architecture & CI gate specification
```

### Explicitly Excluded from Public Export
- All donor/borrowed source trees: `third_party/borrowed/`, `keel/third_party/ggml/`, `kpsserve/borrowed_llama/`, and legacy donor bridges (`warm_map_ggml_device.*`, `borrowed_executor.*`, `freeform_{http,wire}.*`, `borrowed_listener_policy.*`).
- All GPL-2.0 Linux kernel patches: `catalyst/patches/` (`amdgpu-vm-update-abort/`).
- All private lab scripts, harness configs, monolith directories, committed build artifacts (`build/`, `build-*/`), and binary/model/transcript blobs (`*.spv`, `*_spv.inc`, `*.hsaco`, `*.gguf`, `*.env`, `*.jsonl`, `.DS_Store`, `*.o`, `*.a`, `*.so`, `*.dylib`).

---

## 2. CMake Build Toggles & Public Targets

| CMake Option | Default | Purpose | System Dependencies |
|---|---|---|---|
| `-DANNUL_BACKEND_HIP=ON\|OFF` | `OFF` | Compile clean-room `gfx1151`+ HIP kernels in `annul_vellum_executor` (`-DANNUL_HIP_ARCH=gfx1151`) | ROCm HIP SDK (`libamdhip64.so`) |
| `-DANNUL_BACKEND_MLX=ON\|OFF` | `OFF` | Register Apple Silicon MLX 2-process tape tests (`catalyst/mlx/`) | Python 3 + `mlx` / `mlx-lm` (macOS arm64) |
| `-DANNUL_BACKEND_VULKAN=ON\|OFF` | `OFF` | Enable native Vulkan compute backend (shaders compiled from `.comp` at build time) | Khronos Vulkan SDK + `glslc` |
| `-DANNUL_BUILD_CATALYST=ON\|OFF` | `OFF` | Build optional `VkLayer_KPS_catalyst` observation layer (`catalyst/vulkan/`) | `Vulkan::Headers`, `Vulkan::Vulkan` |
| `-DANNUL_ENABLE_CACHE_AUTH=ON\|OFF` | `OFF` | Enable optional HMAC-SHA256 cache-namespace verifier | `OpenSSL 3.0 REQUIRED` (`libcrypto.so.3`) |
| `-DANNUL_BUILD_TESTS=ON\|OFF` | `ON` | Register standalone clean-room unit & full-stack CTest targets | `Threads`, `PCRE2::8BIT` |
| `-DANNUL_ENABLE_SANITIZERS=ON\|OFF` | `OFF` | Compile & link targets with `-fsanitize=address,undefined` | Clang / GCC sanitizer runtime |

### Primary Public Targets
- `annul_keel_vellum` (`STATIC`) — Native GGUF BPE v2 tokenizer + clean-room Keel headers (`Threads`, `PCRE2::8BIT`).
- `annul_serve_vellum_http` (`STATIC`) — Native `HttpEdge` + optional OpenSSL 3.0+ HMAC cache-namespace verifier.
- `annul_vellum_peer` (`EXECUTABLE`, ~910 KB stripped of all donor code) — Zero-donor OpenAI/tool-calling frontend peer.
- `annul_vellum_executor` (`EXECUTABLE`, ~375 KB host / `gfx1151` HIP) — Zero-donor `VellumHipEngine` executor.
- `catalyst/mlx/annul_vellum_mlx_serve.py` + `annul_vellum_mlx_executor.py` — Clean-room Apple Silicon MLX serving stack.

---

## 3. Third-Party `NOTICE` & License Inventory

All retained runtime and build dependencies are verified **Apache-2.0 compatible**:

| Component | Link / Use | License | Disposition |
|---|---|---|---|
| **PCRE2 (`libpcre2-8`)** | Dynamic system lib for Keel Unicode BPE pre-tokenizer | `BSD-3-Clause` with exception | **KEEP** — credited in root `NOTICE` |
| **OpenAI `tiktoken` regexes** | GPT-2 / GPT-4o pre-tokenization patterns (if retained) | `MIT` | **KEEP** — credited in root `NOTICE` |
| **OpenSSL 3.0+ (`libcrypto.so.3`)** | Optional (`ANNUL_ENABLE_CACHE_AUTH=ON`) HMAC-SHA256 | `Apache-2.0` (pin `>= 3.0`) | **KEEP OPTIONAL** — legacy 1.1.1 rejected by Gate 3 |
| **`nlohmann/json`** | Optional unmodified upstream header (or `native_json_wire`) | `MIT` | **OPTIONAL** — credited in root `NOTICE` if enabled |
| **Khronos Vulkan SDK / Loader** | Optional (`ANNUL_BACKEND_VULKAN` / `ANNUL_BUILD_CATALYST`) | `Apache-2.0` / `MIT` | **KEEP OPTIONAL** — system SDK |
| **AMD ROCm / HIP Runtime** | Optional (`ANNUL_BACKEND_HIP`, dynamic `libamdhip64.so`) | `MIT` / `NCSA` / `Apache-2.0 WITH LLVM-exception` | **KEEP OPTIONAL** — system SDK |
| **ROCm HRX Loom + `llm.loom`** | Optional reproducible HSACO build path (no prebuilt blobs) | `Apache-2.0 WITH LLVM-exception` / `Apache-2.0` | **OPTIONAL** — credited in root `NOTICE` |
| **Apple MLX / `mlx-lm`** | Optional Python runtime on macOS arm64 (`catalyst/mlx/`) | `MIT` | **KEEP OPTIONAL** — external user-installed venv |

**Zero copyleft (`GPL`/`LGPL`/`AGPL`), zero `llama.cpp`, zero `ggml`, zero `Strata`, zero `cpp-httplib`, zero `minja`, zero `zstd`, and zero GPL `libatomic.so` bundles** ship in the public release.

---

## 4. Automated 4-Gate CI Hygiene Checklist

Every PR and release export runs `tools/ci/apache_hygiene_check.py`:

1. **Gate 1 — SPDX & Custody (`gate1-spdx`)**:
   - Canonical ASF Apache-2.0 `LICENSE` and non-empty `NOTICE` present at repo root.
   - Every source/header/script/shader/CMake file carries an allowlisted `SPDX-License-Identifier` (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `Zlib`) within its first 25 lines; fails immediately on `GPL`/`LGPL`/`AGPL`/`SSPL`/`CC-BY-NC`/`Proprietary` or missing headers.
2. **Gate 2 — Lab Leaks & Borrowed Includes (`gate2-leak`, `gate2-borrowed-include`)**:
   - Fails on private LAN IPs (`10.0.0.x`, `192.168.x.x`), hardcoded local/lab paths, internal hostnames/identities, private key / API token patterns, and any `#include` referencing donor headers.
3. **Gate 3 — Binary Symbol & Shared-Lib Closure (`gate3-binary`, `--binary <path>`)**:
   - Inspects compiled ELF/Mach-O binaries via `nm -C` and `ldd`/`otool -L`; enforces **0** donor symbols (`llama_*`, `ggml_*`, `strata_*`, `strata::`, `ggml::`, `ink2::`, `httplib::`, `jinja::`, `minja::`, `common_chat_*`, `common_peg*`, `common_sampler_*`, `common_tokenize`) and rejects `libllama`, `libggml`, `libstrata`, GPL `libatomic.so`, and legacy OpenSSL 1.1.
4. **Gate 4 — Forbidden Artifacts (`gate4-artifact`)**:
   - Fails on `.spv`, `.hsaco`, `.gguf`, `.env`, `.jsonl`, `.bak`, `.whl`, `.zip`, `.o`, `.a`, `.so`, `.dylib`, `.DS_Store`, committed `build/` / `build-*/` directories, and donor/kernel-patch subtrees.

---

## 5. Export & Verification Commands

### Tier 1 Immediate Clean-Room Export (0 Findings & 100% Standalone CTest Pass)
Exports the complete self-contained Apache-2.0 Vellum (HIP + CPU) + Apple Silicon MLX + CI stack (`64` files including `.github/FUNDING.yml`, the 10 verified native Keel support headers, and 10 promoted wide IPC headers, **0 findings**, standalone CMake + CTest buildable out of the box):

```sh
python3 tools/ci/export_apache_release.py --tier1-only --dry-run --check
python3 tools/ci/export_apache_release.py --tier1-only --dest /path/to/annul-apache-stage --check
cmake -S /path/to/annul-apache-stage -B /tmp/annul-stage-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/annul-stage-build -j
ctest --test-dir /tmp/annul-stage-build --output-on-failure
```

### Full Layered Monorepo Export + Wave 5 Legacy Scrub Checklist
Exports the full `keel/` + `serve/` + `catalyst/{hip,mlx,vulkan}/` tree and emits the exact file-by-file Tier 2 scrub manifest (separating verified Tier 1 files at 0 findings from legacy files awaiting SPDX stamping, legacy `#include` removal, and lab-name scrubbing):

```sh
python3 tools/ci/export_apache_release.py \
  --dry-run --auto-spdx-check \
  --scrub-manifest /tmp/annul-wave5-scrub.json
```
