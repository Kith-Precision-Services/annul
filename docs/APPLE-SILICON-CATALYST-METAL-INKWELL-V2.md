<!-- SPDX-License-Identifier: Apache-2.0 -->
# Apple Silicon (`arm64` Metal 3.1) — Clean-Room Catalyst-Metal + `TQ4` + DSpark Witness (Inkwell v2)

This document records verified Apple Silicon results for **Annul Catalyst-Metal** running
**Inkwell v2** (`Inkling-2-Small-Lean-v2-IQ2_XXS-IQ2_S.gguf`, `326.81B` total / `18.85B` active,
`10,053` ragged experts across `48` layers, `96.74 GB` / `90.10 GiB`) + **DSpark r1**
(`Inkling-2-Small-DSpark-reap-r1.gguf`, `3.54 GB` / `3.30 GiB`) on an
**Apple M3 Ultra (256 GiB Unified Memory, 60 GPU cores, 800 GB/s)**.

## Architecture Highlights

- **100% Clean-Room Apache-2.0 Direct `Metal.framework` Runtime (`0` Xcode, `0` llama/ggml, `0` MLX):**
  - `keel/include/kps/keel/catalyst_metal_runtime.hpp` and `keel/src/catalyst_metal_runtime.mm`
    compile and dispatch all **97 native Metal Shading Language 3.1 kernels** directly through
    `Metal.framework` (`MTLDevice`, `MTLComputePipelineState`, `MTLResourceStorageModeShared`,
    64-bit `MTLBuffer.gpuAddress` pointer-in-struct dispatch, `MTLDispatchTypeSerial` default ON,
    `commandBufferWithUnretainedReferences`, cached resident resource list, and
    `PrebakedMetalSequence` replay).
  - Builds cleanly with Apple Command Line Tools (`clang++` + `cmake` — **no Xcode app required**).
  - `otool -L annul_vellum_executor` links **only** `Metal.framework`, `Foundation.framework`,
    `libpcre2-8`, `libc++`, `libSystem`, and `libobjc` (**zero** `libllama`, `libggml`, `libmlx`,
    ROCm, HIP, CUDA, or Python).
- **Zero-Upcode 4-Bit FWHT-TurboQuant KV (`ANNUL_KV_QUANT=tq4`) Sharing `4M` Tokens Across `8 × 1M` Lanes:**
  - `4,194,304` (`4M`) shared paged Global KV tokens fit in **`33.0 GiB`** (`3.88×` smaller than
    FP16), letting **8 concurrent `1,048,576`-token (`1M`) lanes** run simultaneously on a
    256 GiB Apple M3 Ultra in **`142.5 GiB` wired** with **`97.5 GiB` wired headroom still free**
    (`18–19s` cold boot).
  - Full 64-bit byte-offset audit across the `MetalBufRegistry` UMA slab arena (`236 GiB` cap from
    `recommendedMaxWorkingSetSize = 240 GiB`).
- **Apple Silicon AGX Kernel Suite (`keel/src/metal/metal_{common,ops,dense,moe,attn,dspark}.metal`):**
  - **Zero-Spill Compile-Time `kM = 1, 2` GEMV + `simdgroup_bfloat8x8` / `half8x8` WMMA (`WMMA_M=4`):**
    Separates narrow decode GEMV from batched WMMA so Apple AGX never spills register arrays to
    thread stack.
  - **4-Row Coalesced `17-uint` `half4` Q8_0 Fast Path (`M = 4..8`, Zero Barriers):**
    Fuses 6-slab `QKV` and `W_o + ShortConv4` for `M = 4..8` with 4× input L1 reuse and FP32
    accumulation (`-28.5%` on `QKV` at `M=4`, `-35.0%` on `W_o + ShortConv4` at `M=4`).
  - **4-Token Batched Branchless Decode FlashAttention (Always Split, `DEC_DIRECT_C=99`):**
    Processes 4 KV tokens per inner iteration across split KV chunks (`-40%..-58%` decode attention
    time; `cos = 0.999999987..1.000000000`).
  - **Native `IQ2_XXS` / `IQ2_S` Ragged MoE + DSpark Block-8 Markov Drafter (`dl=1, mdl=0`):**
    Solo `C=1` uses DSpark depth 1 (`32+ tok/s`); multi-caller `C>=2` runs lockstep batched decode
    (`mdl=0`) for maximum aggregate throughput.

## Cross-Silicon Parity (Apple M3 Ultra Metal 3.1 vs AMD Strix Halo `gfx1151` Catalyst-AQL)

Verified against the AMD Strix Halo `gfx1151` `TQ4` reference logits (`0` NaN):

- `prefill_M140`: cosine **`0.999926`**, `top1 EQ`
- `prefill_M520`: cosine **`0.999974`** (`mean_abs = 0.095`), `top1 EQ`
- `decode_M1`: cosine **`0.997980`** (`mean_abs = 0.171`), **`252/252` `top1 EQ`**
- `decode_M3`: **`3/3` `top1 EQ`** (`0.999621..0.999978`)
- `decode_M6`: **`6/6` `top1 EQ`** (`0.999803..0.999982`)

## Verified Apple M3 Ultra Throughput (`8 × 1M` Lanes, `4M` Unified `TQ4` KV Pool, DSpark `dl=1, mdl=0`)

### Standalone Decode Microbench (`dl=0`, Unified `TQ4`, `WMMA_M=4`)

| Concurrency | `pos ~ 160` Step (ms) | `pos ~ 160` tok/s/lane (agg) | `pos ~ 1024` Step (ms) | `pos ~ 1024` tok/s/lane (agg) |
|---:|---:|---:|---:|---:|
| `C=4` | `59.45 ms` | **`16.82 / lane`** (`67.3 agg`) | `62.02 ms` | **`16.12 / lane`** (`64.5 agg`) |
| `C=6` | `77.04 ms` | **`12.98 / lane`** (`77.9 agg`) | `79.96 ms` | **`12.51 / lane`** (`75.0 agg`) |
| **`C=8`** | **`94.86 ms`** | **`10.54 / lane`** (**`84.33 agg`**) | **`99.04 ms`** | **`10.10 / lane`** (**`80.78 agg`**) |

### Live HTTP End-to-End Scaling (`8 × 1M`, `4,194,304` `TQ4` Pool, `142.5 GiB` Wired / `97.5 GiB` Free)

| Concurrency | Catalyst-Metal `lane_avg` | Catalyst-Metal **`pred_agg`** | Catalyst-Metal **`wall_agg`** | Legacy `llama.cpp` Metal (`4 × 1M` `f16` KV) | Speedup vs Legacy Metal |
|---:|---:|---:|---:|---:|---:|
| **`C=1`** (`128` tok) | **`32.38`** | **`32.38`** | **`29.21`** | `27.52` pred / `19.32` wall | **`+17.7%` pred / `+51.2%` wall** |
| **`C=2`** (`256` tok) | **`25.30 / lane`** | **`50.59`** | **`42.33`** | `33.88` pred / `27.14` wall | **`+49.3%` pred / `+56.0%` wall** |
| **`C=3`** (`384` tok) | **`17.49 / lane`** | **`52.48`** | **`45.41`** | `40.02` pred / `32.20` wall | **`+31.1%` pred / `+41.0%` wall** |
| **`C=4`** (`512` tok) | **`16.34 / lane`** | **`65.35`** | **`56.43`** | `42.72` pred / `34.51` wall | **`+53.0%` pred / `+63.5%` wall** |
| **`C=5`** (`640` tok) | **`14.43 / lane`** | **`72.15`** | **`62.56`** | N/A (`4`-lane cap) | `2×` lane capacity |
| **`C=6`** (`768` tok) | **`12.85 / lane`** | **`77.08`** | **`67.32`** | N/A (`4`-lane cap) | `2×` lane capacity |
| **`C=7`** (`896` tok) | **`11.59 / lane`** | **`81.13`** | **`67.51`** | N/A (`4`-lane cap) | `2×` lane capacity |
| **`C=8`** (`1024` tok) | **`10.54 / lane`** | **`84.36`** | **`74.28`** | N/A (`4`-lane cap) | **`10.54/lane`, `84.36` agg @ `C=8`** |

### Live Functional, Prefix-Cache & Edge Safety Witness (`10/10` PASS)

- **`21/21` CTests PASS** (including `annul_catalyst_metal_runtime_test` compiling & resolving all `97/97` MSL 3.1 kernels on Apple Silicon).
- **`apache_hygiene_check.py --full-tree --binary`**: **0 findings**.
- **Native OpenAI `tool_calls` (`tool_choice: "auto"`):** Exact JSON function call + `finish_reason: "tool_calls"`.
- **Greedy Determinism (`6/6`):** `unique = 1` across 6 consecutive identical requests.
- **Signed Prefix-Cache Warmth (`12,379` tokens, HMAC namespace isolation):** **`44.34s -> 0.55s` (`80.6×` speedup)**, `12,378/12,379` cached tokens, sibling namespace `0` cached.
- **Edge & Multi-Lane Safety:** Over-`1M` clean HTTP `400` refusal (`0.21s`), `2,478`-token signed park-release (`0` crashes), partial-prefix rollback (`434` cached, exact recall), `9`-namespace LRU eviction (`LANES=8`), and `9`-way concurrent overload (`8 × HTTP 200` + `1 × HTTP 503`, `0` sibling impact).

## Quickstart — Build & Serve on Apple Silicon (macOS `arm64`)

```sh
# 1. Build clean-room Catalyst-Metal executor, peer, and full CTest suite (no Xcode needed)
cmake -S . -B build-metal \
  -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_METAL=ON \
  -DANNUL_BUILD_TESTS=ON
cmake --build build-metal -j
ctest --test-dir build-metal --output-on-failure

# 2. Launch Inkwell v2 (8 x 1M lanes sharing a 4M unified TQ4 KV pool on 256 GiB Apple Silicon;
#    on 128 GiB Apple Silicon, use 4 lanes with --kv-pool-tokens 1048576)
export ANNUL_CATALYST_METAL_DIR="$PWD/keel/src/metal"
export ANNUL_KV_QUANT=tq4
export ANNUL_VELLUM_KV_POOL_TOKENS=4194304
export ANNUL_WIDE_ELASTIC_LANES=on
export ANNUL_WIDE_DSPARK_SAMPLED=on
export ANNUL_WIDE_DSPARK_MIXED=on
export ANNUL_WIDE_DRAFT_LIMIT=1
export ANNUL_WIDE_MULTI_DRAFT_LIMIT=0
export ANNUL_WIDE_SETTLE_AND_NEXT=on
export ANNUL_WIDE_MIXA_MIXED_GPU_FRAME=on
export ANNUL_WIDE_MIXA_PAIRED_GPU_PREFILL=on
export ANNUL_WIDE_PAIR_PREFILL=on
export ANNUL_WIDE_RETURN_PAIR_PREFILL=on
export ANNUL_WIDE_MIXED_SLICE_ROWS=2048

# Executor command (paired over a Unix socketpair with annul_vellum_peer):
./build-metal/annul_vellum_executor --tool-managed-cache \
  /path/to/Inkling-2-Small-Lean-v2-IQ2_XXS-IQ2_S.gguf \
  1048576 8192 \
  /path/to/Inkling-2-Small-DSpark-reap-r1.gguf \
  8 32768 \
  --kv-quant tq4 --kv-pool-tokens 4194304
```
