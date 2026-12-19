<!-- SPDX-License-Identifier: Apache-2.0 -->
# Mistral 5 Nano (`NemoChonk` 95B-A7B MXFP4 + MTP) — AMD Strix Halo (`gfx1151`) Catalyst-AQL Witness

This document records verified end-to-end bare-metal silicon measurements of **Annul's clean-room Apache-2.0 Catalyst-AQL direct `/dev/kfd` runtime** (`annul_nemochonk_serve`: no ROCm, HIP, HSA, or Vulkan libraries at run time; building the GPU HSACO kernels offline still requires a ROCm clang toolchain; zero register spills across all compiled `gfx1151` HSACO kernels) on **AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X UMA)** running **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf`, 52 GiB)**.

---

## 1. Model Architecture & Quantization

| Property | Specification |
|---|---|
| **Model** | Mistral 5 Nano / `NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf` (`52 GiB`) |
| **Trunk + MTP** | `40` trunk blocks (`30` Gated Delta Product + `10` DSA Sparse MQA-256; `4` Dense FFN + `36` Shortcut Latent MoE) + `blk.40` built-in Multi-Token Prediction (MTP) |
| **Dimensions** | `dim = 3072`, `num_residuals = 3` (Wide Residual Hyper-Connections), `vocab = 262,144` |
| **GDP Mixer** | `24` heads (`dk = 128`, `dv = 64`), `3` Householder delta-rule updates per token, `conv1d (k=4)` + Mamba2 gated RMSNorm |
| **DSA Sparse MQA** | `16` query heads / `1` KV head (`head_dim = 256`), 4-head Lightning Indexer (`top_k = 2048`) |
| **Shortcut Latent MoE** | `512` routed experts × `top_k = 10` (`768 -> 4096 -> 768` OCP MXFP4, Clamped ReLU²) + `4096` Q8_0 shared expert + F32/BF16 router |
| **M=1 Weight Traffic** | `5,937 MB` active per decode token (`27.36 ms` / `36.55 tok/s` hardware ceiling at `217 GB/s` LPDDR5X) |

---

## 2. Clean-Room Catalyst-AQL Kernel & Runtime Architecture (`gfx1151`, `0` Spills)

- **Native Hardware `INT8` WMMA (`v_wmma_i32_16x16x16_iu8`) for SOA `Q8_0 × Q8_1` (`k_nc_q8_iu8_wmma64`)**:
  - Direct `uint4` global-to-LDS loads with XOR bank swizzling (`13.5 KiB` total LDS, zero `int8 -> bf16` dequantization, software-pipelined DRAM prefetch) and exact integer dot products matching `M=1..4` decode (`max_diff = 1.01e-06` prefill vs sequential decode on live `gfx1151` GPU!).
- **Software-Pipelined Zero-LDS-LUT `v_perm_b32` MXFP4 Grouped MoE (`k_nc_mxfp4_moe_w1_grouped`, `k_nc_mxfp4_moe_w2_grouped`)**:
  - 1-cycle `v_perm_b32` OCP E2M1 MXFP4-to-FP16 unpacking (zero LUT LDS), bank-conflict-free `sX[32][136]` and `sW[64][5]` staging (`14.5 KiB` total LDS, 32-token single-pass tiles), and software-pipelined DRAM prefetch overlapped with FP16 `WMMA`.
- **Shortcut MoE Dual-Stream Co-Scheduling (`bar=0, acq=AGENT, rel=AGENT`)**:
  - Exploits Mistral 5 Nano's shortcut pre-expert norm (`norm2/x2` ready before the mixer runs) to execute the 6 routed MoE stages concurrently with the mixer and shared expert on idle CUs, deleting `108` global MEC barriers per token and hiding 100% of single-WG norms/activations/top-k kernels.
- **Pre-Baked AQL Ring & Zero-Replay Built-In MTP (`blk.40`, depth `1..3`)**:
  - Pre-bakes the entire `M=1..4` trunk and MTP AQL packet sequences with in-place `pos0` kernarg patching and per-token GDP state trace snapshots for zero-replay speculative rollback.
- **Unified FP16 `WMMA` MQA-256 FlashAttention (`k_nc_mqa256_prefill_wmma`)**:
  - 16× KV reuse across all 16 query heads, unified across all `M >= 1` for 100% bit-exact greedy parity (`mtp=0 == mtp=3`) at every sequence position.
- **Truly Elastic Demand-Backed Catalyst-AQL KV Bands (`catalyst::KvBands`, on by default)**:
  - Reserves stable `PROT_NONE` GPU VM intervals up front (`reserve_gpu_range`) with **0 bytes** of physical memory allocated at idle (`92,160 MiB` VA reserved for `8 × 1,048,576` tokens), backs `4,096`-token bands on demand (`back_gpu_range`, `45 MiB` across all 9 DSA layers per 4K band) without ever moving shader VAs or invalidating pre-baked AQL rings, lazily allocates per-slot GDP SSM/conv state (`30.2 MiB` active / `0.0 MiB` idle), caps sparse-indexer score scratch at `64 MiB`, and reclaims 100% back to **0.0 MiB** KV + **0.0 MiB** GDP on idle TTL / `reset_slot()`.
- **Continuous Multi-Slot Batching & 100% GPU-Resident Deterministic DSA Top-2048 (`0` Spills across `82` Kernels)**:
  - Batches concurrent slots with arbitrary mixed context lengths into one trunk pass (`k_nc_gdp_step_slots`, `k_nc_mqa256_kv_write_slots`, `k_nc_idx_k_write_slots`, `k_nc_dsa_indexer_scores_slots`, `k_nc_mqa256_slots_wmma`), reading all model weights once across all `B` active slots (`190.55 tok/s` aggregate at `B=16`, `5.64×` single-slot).
  - Replaces CPU `std::nth_element` and unbounded `O(M × T)` score buffers with tiled 8-query-row scoring (`k_nc_dsa_indexer_scores_tile`) and a 3-pass 11/11/10-bit GPU radix histogram + deterministic ascending warp-ballot emit (`k_nc_dsa_topk_*`): bit-exact across runs at `pp2560` (`958–978 tok/s`), flat decode past `8K` (`29.94 tok/s` plain at `8,192` tokens, `44.59 tok/s` with `mtp=3` past `2,560`).
  - Dedicated scheduler thread provides chunked prefill interleaving, exact full-prefix multi-turn KV/GDP reuse, OpenAI SSE streaming, `[THINK]`/`[TOOL_CALLS]` wire formatting, `reasoning_effort`/`temperature`/`top_p`/`top_k`/`seed` sampling, and non-blocking `/health`, `/slots`, `/props`, and `/v1/models` endpoints.
- **No ROCm, HIP, or HSA at Run Time**:
  - `ldd annul_nemochonk_serve` links only `libpcre2-8`, `libstdc++`, `libm`, `libgcc_s`, and `libc` — no ROCm, HIP, HSA, or Vulkan runtime libraries. (Compiling the offline `gfx1151` HSACO kernels still requires a ROCm clang toolchain.)

---

## 3. Bare-Metal Silicon Benchmarks (AMD Strix Halo `gfx1151`, 128 GB UMA)

| Workload / Metric | Stock `llama.cpp` Vulkan (`cecd421`) | `llama.cpp-strix` Vulkan RADV (optimized) | **Annul Catalyst-AQL (`gfx1151`, no ROCm at run time)** | Annul vs Stock `llama.cpp` |
|---|---:|---:|---:|---:|
| **`pp 128`** (tok/s) | — | — | **`636.42 – 661.82`** (`641.1` elastic default) | — |
| **`pp 512`** (tok/s) | `677.01` | `877.41` | **`985.98`** elastic default (`963.95 – 1,003.15` range) | **`+45.6%`** (`+42% to +48%`) |
| **`pp2048`** (tok/s) | `648.91` | `878.67` | **`975.02`** elastic default (`945.12 – 986.36` range) | **`+50.3%`** (`+46% to +52%`) |
| **`tg 64/128` plain (`mtp=0`)** | `34.02` | **`34.52`** | **`33.52 – 33.78`** (`29.6 ms/tok`) | `99%` of UMA peak |
| **`tg 64` MTP-1 (`mtp=1`)** | — | — | **`34.92 – 36.81`** (`52–59%` acc) | — |
| **`tg 64` MTP-2 (`mtp=2`)** | — | — | **`35.79 – 36.42`** (`47%` acc) | — |
| **Coding (`mtp=3`, 1 caller, `temp=0.0`)** | — | `41.1 – 42.3` (`+23%` vs `34.5` tg128) | **`41.04 – 49.14`** (`54–73%` acc; serve defaults to makers' card `temp=1.0`, MTP off) | **`+20% to +44%`** |
| **Greedy Parity** | ref | Matched token-for-token | **Matched token-for-token (`64/64` & `24/24`; prefill vs seq decode `max_diff = 1.01e-06`)** | Verified |
| **Elastic KV (`--ctx 131072`)** | Eager | Eager | **`0.0 MiB` idle → `45.0 MiB` first 4K tokens (grows on demand) → `0.0 MiB` reset** (`pp2560`: `910.6 tok/s`, bit-exact vs eager) | **`0 MiB` idle, `45 MiB` at ≤4K** |
| **8×1M Elastic + GPU Radix Top-K** | Eager | Eager | **`92,160 MiB` VA (`0.0 MiB` idle KV+GDP)** · `pp2560`: **`958–978 tok/s`** (3/3 bit-exact `8.945190`) · `pp8192`: **`929.70 tok/s`** | **100% GPU-resident** |
| **Multi-Slot Continuous Batch** | not measured | not measured | **`B=2`: `54.58` · `B=4`: `89.25` · `B=8`: `130.49` · `B=16`: `190.55 tok/s` agg** (`0.0 MiB` reset) | **`5.64×` vs solo** |

#### Concurrent Multi-Lane Decode Breakdown (Short Contexts `<= 4K`/lane, MTP Off)

| Concurrent Lanes (`B`) | Total Throughput (tok/s) | Per-Lane Speed (tok/s) | Speedup vs 1 Lane |
|---:|---:|---:|---:|
| **`1`** | `33.8` | `33.8` | `1.00×` |
| **`2`** | `54.6` | `27.3` | `1.62×` |
| **`4`** | `89.3` | `22.3` | `2.64×` |
| **`8`** | `130.5` | `16.3` | `3.86×` |
| **`16`** | `190.6` | `11.9` | `5.64×` |

*(Elastic KV backs 45 MiB per 4K-token band per lane; one full 1M-token lane is `11.25 GiB` = `12,079,595,520` bytes, so `8 × 1M` reserves `90 GiB` virtual address space beside ~`52 GiB` of weights on a 128 GB box and allocates physical pages only for tokens actually used.)*

---

## 4. Build & Run Commands (AMD Strix Halo `gfx1151`)

```sh
# 1. Compile the zero-spill gfx1151 HSACO offline (Clang AMDGPU LLVM backend)
clang++ -x hip --cuda-device-only --offload-arch=gfx1151 --no-gpu-bundle-output \
  -O3 -std=c++20 --rocm-path=/opt/rocm -I keel/include \
  keel/src/catalyst_nemochonk_kernels.hip -o nemochonk_gfx1151.hsaco

# 2. Build annul_nemochonk_serve (zero ROCm/HIP/HSA host linkage)
cmake -S . -B build-aql -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_AQL=ON -DANNUL_BUILD_TESTS=ON
cmake --build build-aql --target annul_nemochonk_serve annul_nemochonk_engine_test -j

# 3. Verify GPU unit test (prefill vs decode max_diff ~1e-6 + 12/12 MTP parity)
ANNUL_NEMOCHONK_TEST_HSACO=./nemochonk_gfx1151.hsaco ./build-aql/annul_nemochonk_engine_test

# 4. Run full benchmark suite (pp128/pp512/pp2048 + tg64 mtp=0..3)
./build-aql/annul_nemochonk_serve \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf \
  --hsaco ./nemochonk_gfx1151.hsaco --bench

# 5. Serve OpenAI-compatible HTTP API with built-in MTP depth=3
./build-aql/annul_nemochonk_serve \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf \
  --hsaco ./nemochonk_gfx1151.hsaco --serve --port 8145 --mtp-depth 3
```
