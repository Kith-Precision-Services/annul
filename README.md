<!-- SPDX-License-Identifier: Apache-2.0 -->
# Annul (`Kith-Precision-Services/annul`)

**Annul** is a clean-room, Apache-2.0 C++20/Catalyst-AQL/HIP/MLX inference and
continuous-batching serving runtime by Kith Precision Services, verified live on
**AMD Strix Halo (`gfx1151`, direct `/dev/kfd` Catalyst-AQL with zero ROCm/HIP/HSA
host linkage)** and **Apple Silicon Metal/MLX**, organized into three clean layers:

- **`keel/`** — Core compute & scheduling engine: GGUF v3 mmap weight loader, native
  PCRE2-backed BPE v2 tokenizer, incremental typed JSON tool-constraint FSM,
  SIMD-accelerated constrained sampler & Leviathan speculative verifier, UMA slab arena,
  paged SWA + 1M global KV cache with **zero-upcode 4-bit FWHT-TurboQuant (`TQ4`) and
  8-bit (`TQ8`) KV compression** (`ANNUL_KV_QUANT=tq4|tq8|fp16`, `3.88×` smaller KV),
  E8 lattice / GGUF IQ2_S/IQ3_S/MXFP4 dequantizer, **64-lane elastic scaling**, and
  native RDNA3.5 (`gfx1151`) Catalyst-AQL / HIP kernels (`VellumHipEngine`).
- **`serve/`** — Native HTTP/OpenAI serving frontend (`annul_vellum_peer` +
  `annul_vellum_executor`), deterministic prompt renderer and O(N) streaming
  tool/thinking parser, fenced idle-slot LRU prefix cache, multi-owner continuous
  batching (up to 64 elastic lanes), and optional OpenSSL 3.0+ HMAC cache-namespace auth.
- **`catalyst/`** — Hardware substrate adapters:
  - `catalyst/hip/` — AMD Strix Halo (`gfx1151`) Catalyst-AQL (`/dev/kfd`) & ROCm/HIP build flags.
  - `catalyst/mlx/` — Apple Silicon Metal / MLX executor, hybrid prefix-cache snapshot
    rollback, supervisor, and 2-process tape tests.

> **Benchmarks & Silicon Witness:** See
> [`docs/STRIX-HALO-CATALYST-AQL-BENCHMARKS.md`](docs/STRIX-HALO-CATALYST-AQL-BENCHMARKS.md)
> for full AMD Strix Halo Catalyst-AQL results (Wave 10 deep `1M` TUI tool slates,
> 4-bit TurboQuant KV `32K..240K` parity & scaling, and `C1..C48` elastic curves).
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

### 3. Apple Silicon (macOS arm64 + MLX)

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
