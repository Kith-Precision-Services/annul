<!-- SPDX-License-Identifier: Apache-2.0 -->
# Annul (`Kith-Precision-Services/annul`)

**Annul** is a clean-room, Apache-2.0 C++20 / Catalyst-AQL / Catalyst-CUDA / HIP / MLX
inference and continuous-batching serving runtime by Kith Precision Services, verified live on
**AMD Strix Halo (`gfx1151`, direct `/dev/kfd` Catalyst-AQL with zero ROCm/HIP/HSA host linkage)**,
**NVIDIA Ampere RTX 3090 (`sm_86`, direct `libcuda.so.1` Catalyst-CUDA with zero `libcudart`/`libcublas` linkage)**,
and **Apple Silicon Metal/MLX**, organized into three clean layers:

- **`keel/`** — Core compute & scheduling engine: GGUF v3 mmap weight loader, native
  PCRE2-backed BPE v2 tokenizer, incremental typed JSON tool-constraint FSM,
  SIMD-accelerated constrained sampler & Leviathan speculative verifier, UMA / discrete-VRAM
  slab arena, paged SWA + 1M global KV cache with **zero-upcode 4-bit FWHT-TurboQuant (`TQ4`)
  and 8-bit (`TQ8`) KV compression + fused `inv_fwht` prefill epilogue** (`ANNUL_KV_QUANT=tq4|tq8|fp16`,
  `3.88×` smaller KV), E8 lattice / GGUF IQ2_S/IQ3_S/MXFP4 dequantizer, **64-lane elastic scaling**,
  and a single shared 250-kernel GPU codebase (`gpu_compat.hpp`) compiling with 0 spills to both
  **AMD RDNA3.5 (`gfx1151` HSACO)** and **NVIDIA Ampere (`sm_86` CUBIN)** (`VellumHipEngine`).
- **`serve/`** — Native HTTP/OpenAI serving frontend (`annul_vellum_peer` +
  `annul_vellum_executor`), deterministic prompt renderer and O(N) streaming
  tool/thinking parser, fenced idle-slot LRU prefix cache, multi-owner continuous
  batching (up to 64 elastic lanes), and optional OpenSSL 3.0+ HMAC cache-namespace auth.
- **`catalyst/`** — Hardware substrate adapters:
  - `catalyst/hip/` — AMD Strix Halo (`gfx1151`) Catalyst-AQL (`/dev/kfd`) & ROCm/HIP build flags.
  - `catalyst/mlx/` — Apple Silicon Metal / MLX executor, hybrid prefix-cache snapshot
    rollback, supervisor, and 2-process tape tests.

> **Benchmarks & Silicon Witness:**
> - AMD Strix Halo Catalyst-AQL (`gfx1151`): [`docs/STRIX-HALO-CATALYST-AQL-BENCHMARKS.md`](docs/STRIX-HALO-CATALYST-AQL-BENCHMARKS.md)
>   (Wave 10 deep `1M` TUI tool slates, 4-bit TurboQuant KV `32K..240K` parity & scaling, and `C1..C48` elastic curves).
> - NVIDIA RTX 3090 Catalyst-CUDA (`sm_86`, 24 GB GDDR6X): [`docs/RTX-3090-CATALYST-CUDA-BENCHMARKS.md`](docs/RTX-3090-CATALYST-CUDA-BENCHMARKS.md)
>   (0-spill 250-kernel CUBIN, zero `libcudart`/`libcublas`, `TQ4` + DSpark `77.5–95.2 tok/s` solo & `206.5 tok/s` 8-lane aggregate in 24 GB VRAM).
>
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
cmake -S . -B build-hip \
  -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_HIP=ON \
  -DANNUL_HIP_ARCH=gfx1151
cmake --build build-hip -j
```

### 3. NVIDIA Ampere RTX 3090 (Clean-Room Catalyst-CUDA `sm_86`, Zero `libcudart`/`libcublas`)

```sh
# 1. Compile the 250-kernel sm_86 CUBIN (0 local spills)
nvcc -cubin -arch=sm_86 -std=c++20 -O3 --use_fast_math --expt-relaxed-constexpr \
  -I keel/include keel/src/catalyst_vellum_kernels.cu -o vellum_sm86.cubin

# 2. Build the zero-cudart/zero-cublas Catalyst-CUDA executor & peer
cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_CUDA=ON \
  -DANNUL_BUILD_TESTS=OFF
cmake --build build-cuda --target annul_vellum_executor annul_vellum_peer -j
```

### 4. Apple Silicon (macOS arm64 + MLX)

```sh
cmake -S . -B build-mlx -DCMAKE_BUILD_TYPE=Release -DANNUL_BACKEND_MLX=ON
cmake --build build-mlx --target annul_vellum_peer -j
python3 catalyst/mlx/annul_vellum_mlx_serve.py \
  --peer-bin build-mlx/annul_vellum_peer \
  --model-dir /path/to/mlx-model-dir \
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
