<!-- SPDX-License-Identifier: Apache-2.0 -->
# Mistral 5 Nano (`NemoChonk` 95B-A7B MXFP4 + MTP) — Catalyst-AQL & Catalyst-Metal Witness

This document records verified end-to-end bare-metal silicon measurements of **Annul's clean-room Apache-2.0 Catalyst runtime** (`annul_nemochonk_serve`) running **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf`, 52 GiB)** across:
- **AMD Ryzen AI Max+ 395 (`gfx1151` / Strix Halo, 40 CUs, 128 GB LPDDR5X UMA)** via direct `/dev/kfd` **Catalyst-AQL** (no ROCm, HIP, HSA, or Vulkan libraries at run time; building the zero-spill `gfx1151` HSACO offline uses ROCm clang).
- **Apple Silicon M3 Ultra (Unified Memory)** via **Catalyst-Metal** (AMX `stride=68` / `stride=36` persistent-accumulator GEMM, 1-cycle LUT MXFP4 MoE, FA2 Q-block prefill, FlashDecoding Split-K).

---

## 1. Model Architecture & Quantization

| Property | Specification |
|---|---|
| **Model** | Mistral 5 Nano / `NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf` (`52 GiB`) |
| **Trunk + MTP** | `40` trunk blocks (`30` Gated Delta Product + `10` DSA Sparse MQA-256; `4` Dense FFN + `36` Shortcut Latent MoE) + `blk.40` built-in Multi-Token Prediction (MTP) |
| **Dimensions** | `dim = 3072`, `num_residuals = 3` (Wide Residual Hyper-Connections), `vocab = 262,144` |
| **GDP Mixer** | `24` heads (`dk = 128`, `dv = 64`), `3` Householder delta-rule updates per token, `conv1d (k=4)` + Mamba2 gated RMSNorm |
| **DSA Sparse MQA** | `16` query heads / `1` KV head (`head_dim = 256`, pure NoPE), 4-head Lightning Indexer (`top_k = 2048`) |
| **Shortcut Latent MoE** | `512` routed experts × `top_k = 10` (`768 -> 4096 -> 768` OCP MXFP4, Clamped ReLU²) + `4096` Q8_0 shared expert + F32/BF16 router |
| **M=1 Weight Traffic** | `5,937 MB` active per decode token (`27.36 ms` / `36.55 tok/s` hardware ceiling at `217 GB/s` LPDDR5X) |

---

## 2. Clean-Room Runtime & Kernel Architecture (`v6`)

### 2.1 Catalyst-AQL (`gfx1151`, `0` Register Spills) & Catalyst-Metal (`M3 Ultra`)
- **Native Hardware `INT8` WMMA (`v_wmma_i32_16x16x16_iu8`) & `iu8` MoE (`gfx1151`)**:
  - `k_nc_q8_iu8_wmma64` / `k_nc_q8_iu8_wmma64_supertile` (`M > 64`) and `k_nc_mxfp4_moe_w1/w2_iu8_grouped` (`M >= 8`) use direct `uint4` global-to-LDS loads with XOR bank swizzling and exact integer dot products.
- **Catalyst-Metal (`M3 Ultra`) AMX & Split-K Kernels**:
  - `stride=68` / `stride=36` persistent-accumulator AMX GEMM, 1-cycle LUT MXFP4 MoE, `M=1` specialized `k_ncm_q8_multi_proj_m1` (`2–4 rows/sg` GEMV), FA2 Q-block prefill (`M >= 8`), and FlashDecoding Split-K (`n_attend >= 256`).
- **Shortcut MoE Dual-Stream Co-Scheduling (`bar=0, acq=AGENT, rel=AGENT`)**:
  - Executes routed MoE stages concurrently with the mixer and shared expert on idle CUs, hiding single-WG norms/activations/top-k kernels.
- **TurboQuant FWHT-128 TQ4 KV (`--kv-quant tq4`, default)**:
  - Orthogonal FWHT-128 Walsh-Hadamard rotation + Lloyd-Max 4-bit quantization across `head_dim = 256` pure NoPE KV (`144 B` row vs `512 B` FP16 = `3.56×` smaller) and `head_dim = 128` DSA `idx_k` (`80 B` row vs `256 B` FP16 = `3.20×` smaller), skipping `idx_k` allocation on `!has_dsa_indexer` (`blk.40`).
  - Reduces 4K-token elastic KV band footprint across all 9 DSA trunk layers from `45.00 MiB` (FP16) to **`12.94 MiB`** (`3.48×` smaller) and cuts `32 × 1M` virtual address reservation from `360.0 GiB` to **`103.5 GiB`**, while reclaiming 100% back to **`0.0 MiB` KV + `0.0 MiB` GDP** on idle TTL / `reset_slot()`.
- **SoloSpec + LiteTree + Adaptive B4 + Continuous Multi-Slot Batching**:
  - Supports LoRA/block-shared SoloSpec drafting (`--solospec-adapter`, `--solospec-litetree`), `InkwellPromptIndex` zero-draft prompt reuse (`--ink-prompt-reuse`), adaptive B4 cost selection (`--solospec-adaptive-b4`), 16-node sparse tree verification with zero-replay GDP trace snapshots, continuous batching (`K > 1` multi-slot `forward_decode_slots` + tool-call/structured-decode routing), immediate streaming disconnect cancellation, and dynamic `--min-slot-tps 10.0` / `--max-active-decode` admission control.
- **No ROCm, HIP, or HSA at Run Time (`Catalyst-AQL`)**:
  - `ldd annul_nemochonk_serve` links only standard system libraries (`libpcre2-8`, `libstdc++`, `libm`, `libgcc_s`, `libc`) — no ROCm, HIP, HSA, or Vulkan runtime libraries.

---

## 3. Bare-Metal Silicon Benchmarks — AMD Strix Halo (`gfx1151`, 128 GB UMA)

### 3.1 Pre-Edit FP16 Baseline vs `v6` (`TQ4 + SoloSpec + LiteTree + --min-slot-tps 10.0`) — Live HTTP

| Workload / Metric | Pre-Edit Baseline (`FP16`, Live HTTP) | **`v6` (`TQ4 + SoloSpec`, Live HTTP)** | Delta vs Baseline |
|---|---:|---:|---:|
| **`pp512`** (`tok/s` HTTP / internal) | `653.05` (`45.00 MiB` KV) | **`760.46`** (`846.2` internal, **`12.94 MiB`** KV) | **`+16.4%`**, **`3.48×` smaller KV** |
| **`pp2048`** (`tok/s` HTTP / internal) | `881.47` (`45.05 MiB` KV) | **`941.44`** (`955.1` internal, **`13.01 MiB`** KV) | **`+6.8%`**, **`3.46×` smaller KV** |
| **`pp5120`** (`tok/s` HTTP / internal) | `923.72` (`92.45 MiB` KV) | **`949.25`** (`956.4` internal, **`28.30 MiB`** KV) | **`+2.8%`**, **`3.27×` smaller KV** |
| **`pp32768`** (`tok/s` HTTP / internal) | `822.08` (`418.50 MiB` KV) | **`858.39`** (`860.2` internal, **`129.94 MiB`** KV) | **`+4.4%`**, **`3.22×` smaller KV** |
| **`tg128` plain (`mtp=0` / retired)** | `34.85` | **`35.38`** (`34.89` HTTP) | **`+1.5%`** (above `33.5` floor) |
| **`tg128_reuse`** (`InkwellPromptIndex`) | — | **`34.71`** (`160` tok, `34.49` HTTP) | Verbatim span reuse active |
| **`long_think_2048`** (`temp=0.0`, `[THINK]`) | — | **`36.49`** (`44.1%` SoloSpec acc, `#66777` exact) | Beats `mtp=0` on long thinking |
| **`4×` Concurrent `tool_choice=required`** | Serialized (`~19.9 s`) | **`8.56 s` wall-clock** (`481` total tok, `4/4` `tool_calls`) | **`2.3×` faster** via continuous batching |
| **Long-Context Passkey (`16K`–`128K`, TQ4)** | — | **4/4 Exact (`16K`, `32K`, `64K`, `128K` / `125,614` tok)** | `431.73 MiB` KV at `128K` |

*(Offline `--kv-quant fp16` vs `--kv-quant tq4` `--dump-logits 10` on the 95B model: identical top-1 token `id=34`, `5/5` exact top-5 token set match, and `25.88 MiB` vs `90.00 MiB` reserved KV at `ctx=8192` = `3.48×` reduction. Offline `--bench` with `tq4`: `pp512 = 988.09 tok/s`, `pp2048 = 963.98 tok/s`, `tg128 (mtp=0) = 33.25 tok/s`, `tg128 (mtp=1) = 36.27 tok/s`, idle/reset reclaim = `0.0 MiB` KV + `0.0 MiB` GDP.)*

### 3.2 Concurrent HTTP Decode Roofline (`--slots 32 --min-slot-tps 10.0`, `gfx1151`)

Measured via concurrent OpenAI `POST /v1/chat/completions` (`max_tokens=128`, `temperature=0.0`, uncached cold prompts):

| Concurrent Callers (`B`) | Total Wall Time (s) | Aggregate Throughput (tok/s) | Per-Caller Median (tok/s) | Admission Cap (`>= 10 tok/s`) |
|---:|---:|---:|---:|---|
| **`1`** | `4.829` | `26.51` | `26.52` | Active (`B=1`) |
| **`2`** | `5.370` | `47.67` | `23.98` | Active (`B=2`) |
| **`4`** | `7.272` | `70.40` | `17.86` | Active (`B=4`) |
| **`8`** | `10.760` | **`95.17`** | **`12.08`** (`11.90` min) | Active (`B=8 >= 10 tok/s`) |
| **`16`** | `22.933` | `89.30` | `8.03` (includes wait) | Gated by `--min-slot-tps 10.0` (throughput held flat) |
| **`24`** | `35.144` | `87.41` | `5.02` (includes wait) | Gated by `--min-slot-tps 10.0` (no collapse) |

*(Raw offline `--bench` with MTP off on `gfx1151`: `B=1: 33.8`, `B=2: 54.6`, `B=4: 89.3`, `B=8: 130.5`, `B=16: 190.6 tok/s` aggregate across `<=4K` slots.)*

---

## 4. Bare-Metal Silicon Benchmarks — Apple Silicon M3 Ultra (Catalyst-Metal)

### 4.1 Pre-Edit FP16 Baseline vs `v6` (`TQ4 + Metal AMX/Split-K + SoloSpec + --min-slot-tps 10.0`) — Live HTTP

| Workload / Metric | Pre-Edit Baseline (`FP16`, Live HTTP) | **`v6` (`TQ4 + Metal AMX + SoloSpec`, Live HTTP)** | Delta vs Baseline |
|---|---:|---:|---:|
| **`pp512`** (`tok/s` HTTP / internal) | `244.20` (`45.00 MiB` KV) | **`495.94`** (`516.69` internal, **`12.94 MiB`** KV) | **`+103%` (`2.03×`)**, **`3.48×` smaller KV** |
| **`pp2048`** (`tok/s` HTTP / internal) | `470.99` (`45.07 MiB` KV) | **`535.49`** (`540.03` internal, **`12.99 MiB`** KV) | **`+13.7%`**, **`3.47×` smaller KV** |
| **`pp5120`** (`tok/s` HTTP / internal) | `486.40` (`92.43 MiB` KV) | **`557.36`** (`560.17` internal, **`28.32 MiB`** KV) | **`+14.6%`**, **`3.26×` smaller KV** |
| **`pp32768`** (`tok/s` HTTP / internal) | `348.43` (`418.50 MiB` KV) | **`548.82`** (`549.57` internal, **`129.94 MiB`** KV) | **`+57.5%`**, **`3.22×` smaller KV** |
| **`tg128_plain_mtp0`** | `30.26` | **`41.40`** (`40.84` HTTP) | **`+36.8%`** |
| **`tg128_coding_solospec`** | `24.96` (`mtp=3`) | **`31.70`** (`31.49` HTTP) | **`+27.0%`** |
| **`tg128_reuse`** (`InkwellPromptIndex`) | — | **`38.90`** (`160` tok, `72/89` reuse acc) | Verbatim span reuse active |
| **`long_think_2048`** (`temp=0.0`, `[THINK]`) | — | **`41.84`** (`56.7%` SoloSpec acc; `512`-tok stream **`44.56`**) | Up to **`+47%`** over FP16 plain |
| **`4×` Concurrent `tool_choice=required`** | Serialized (`15.6–20.8 s`) | **`8.32 s` wall-clock** (`398` total tok, `4/4` `tool_calls`) | **`2.0–2.5×` faster** via continuous batching |
| **Long-Context Passkey (`16K`–`64K`, TQ4)** | — | **3/3 Exact (`16K`, `32K`, `64K` / `62,813` tok)** | `221.67 MiB` KV at `64K` |

### 4.2 Concurrent HTTP Decode Roofline (`--slots 32 --min-slot-tps 10.0`, `M3 Ultra`)

| Concurrent Callers (`B`) | Total Wall Time (s) | Aggregate Throughput (tok/s) | Per-Caller Median (tok/s) | Admission Cap (`>= 10 tok/s`) |
|---:|---:|---:|---:|---|
| **`1`** | `4.439` | `28.84` | `28.85` | Active (`B=1`) |
| **`2`** | `5.289` | `48.41` | `24.20` | Active (`B=2`) |
| **`4`** | `8.616` | **`59.42`** | **`14.95`** (`14.86` min) | Active (`B=4 >= 10 tok/s`) |
| **`8`** | `24.892` | `41.14` | `5.19` | Below `10 tok/s/caller` floor |
| **`16`** | `49.626` | `41.27` | `4.81` (includes wait) | Gated by `--min-slot-tps 10.0` (throughput held flat) |
| **`32`** | `99.197` | `41.29` | `2.49` (includes wait) | Gated by `--min-slot-tps 10.0` (no collapse) |

---

## 5. OpenAI Reasoning Ledger (`[THINK]`), Tool Calls & Client Cancellation

Verified across both Catalyst-AQL and Catalyst-Metal live HTTP endpoints (`stream=false` and `stream=true` with `stream_options.include_usage=true`):
- **Single-turn & Multi-turn `[THINK]` Accounting**: Exact non-zero `usage.completion_tokens`, `usage.completion_tokens_details.reasoning_tokens`, and `timings` (`prompt_n`, `cache_n`, `predicted_n`, `prompt_ms`, `predicted_ms`, `draft_proposed`, `draft_accepted`, `reuse_proposed`, `reuse_accepted`), with turn-to-turn `reasoning_content` stripping/echoing respected.
- **Sampled Tool Calling (`tool_choice="required"` & `"auto"`)**: Valid `finish_reason: "tool_calls"` and JSON arguments with SoloSpec active, plus concurrent `K > 1` batched execution across active slots.
- **Streaming Disconnect Cancellation**: Closing an active SSE client socket aborts slot generation and returns `slots_active` to `0` within `~0.25 s`.

---

## 6. Build & Run Commands

### 6.1 AMD Strix Halo (`gfx1151`, Catalyst-AQL)

```sh
# 1. Compile the zero-spill gfx1151 HSACO offline (Clang AMDGPU LLVM backend)
clang++ -x hip --cuda-device-only --offload-arch=gfx1151 --no-gpu-bundle-output \
  -O3 -std=c++20 --rocm-path=/opt/rocm -I keel/include \
  keel/src/catalyst_nemochonk_kernels.hip -o nemochonk_gfx1151.hsaco

# 2. Build annul_nemochonk_serve and unit tests (zero ROCm/HIP/HSA host linkage)
cmake -S . -B build-aql -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_AQL=ON -DANNUL_BUILD_TESTS=ON
cmake --build build-aql --target annul_nemochonk_serve annul_nemochonk_engine_test annul_turboquant_kv_test annul_vellum_solospec_test -j

# 3. Verify GPU unit & parity suite + server self-test
ANNUL_NEMOCHONK_TEST_HSACO=./nemochonk_gfx1151.hsaco ./build-aql/annul_nemochonk_engine_test
./build-aql/annul_nemochonk_serve --self-test

# 4. Run full benchmark suite (TQ4 default + optional SoloSpec)
./build-aql/annul_nemochonk_serve \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf \
  --hsaco ./nemochonk_gfx1151.hsaco --kv-quant tq4 --bench

# 5. Serve OpenAI-compatible HTTP API with TQ4 elastic KV, SoloSpec, and >=10 tok/s floor
./build-aql/annul_nemochonk_serve \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf \
  --hsaco ./nemochonk_gfx1151.hsaco \
  --slots 32 --ctx 1048576 --elastic-kv --kv-quant tq4 \
  --solospec-adapter /path/to/solospec-adapter \
  --solospec-litetree /path/to/solospec-adapter/litetree.safetensors \
  --ink-prompt-reuse --solospec-adaptive-b4 --min-slot-tps 10.0 \
  --serve --port 8145 --mtp-depth 3
```

### 6.2 Apple Silicon (`M3 Ultra`, Catalyst-Metal)

```sh
# 1. Build annul_nemochonk_serve and unit tests
cmake -S . -B build-metal -GNinja -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_METAL=ON -DANNUL_BUILD_TESTS=ON
cmake --build build-metal --target annul_nemochonk_serve annul_nemochonk_engine_test annul_turboquant_kv_test annul_vellum_solospec_test -j

# 2. Verify Metal unit, parity, and regression suites + server self-test
ctest --test-dir build-metal -R "nemochonk|turboquant|solospec" --output-on-failure
./build-metal/annul_nemochonk_serve --self-test

# 3. Serve OpenAI-compatible HTTP API
ANNUL_CATALYST_METAL_DIR=/path/to/keel/src/metal \
./build-metal/annul_nemochonk_serve \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf \
  --slots 32 --ctx 1048576 --elastic-kv --kv-quant tq4 \
  --solospec-adapter /path/to/solospec-adapter \
  --solospec-litetree /path/to/solospec-adapter/litetree.safetensors \
  --ink-prompt-reuse --solospec-adaptive-b4 --min-slot-tps 10.0 \
  --serve --port 8145 --mtp-depth 3
```
