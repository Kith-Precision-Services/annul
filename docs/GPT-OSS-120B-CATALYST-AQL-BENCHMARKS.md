<!-- SPDX-License-Identifier: Apache-2.0 -->
# `gpt-oss-120b` Family — AMD Strix Halo (`gfx1151`) Catalyst-AQL + `TQ4` Witness

This document records verified silicon and live HTTP+SSE results for **Annul's clean-room
Apache-2.0 Catalyst-AQL `gpt-oss-120b` serving runtime (`annul_hearth_serve`)** on
**AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X UMA)**.

`annul_hearth_serve` supports stock `gpt-oss-120b` multi-shard or single-file MXFP4 GGUFs
(including standard Hugging Face fine-tunes and optional load-time GGUF LoRA adapters) with
**zero ROCm/HIP/HSA/Vulkan/third-party runtime linkage** (`BAD_MAPPED_LIBS=0`, `KFD_MAPS=1`,
direct `/dev/kfd` AQL doorbells).

---

## 1. Architecture Highlights

- **36/36 Zero-Spill `gfx1151` HSACO Kernels (`keel/src/catalyst_hearth_kernels.hip`)**:
  Compiled strictly offline via `clang++ -x hip --cuda-device-only --offload-arch=gfx1151`
  with zero host HIP/HSA libraries and zero register spills across all 36 kernels (31 core
  `gpt-oss` kernels + 5 gated loop-sidecar kernels).
- **36-Layer Alternating SWA-128 / Global YaRN-RoPE + Attention Sinks + 128-Expert Top-4 MXFP4 MoE**:
  - **32B-Aligned SOA `Q8_0 × Q8_1` Hardware `sudot4`**: QKV, O-proj, and unembed weights
    are uploaded in 32-byte-aligned SOA `Q8_0` blocks and executed via RDNA3.5
    `v_dot4_i32_iu8` (`sudot4`) with `K=4096` channel stagger.
  - **`K_TILE=128` 64B-Coalesced Scale-Outside FP16 `WMMA32` / `WMMA64` MoE**:
    4 consecutive lanes issue contiguous `uint4` loads (64-byte cache-line coalesced) with
    LDS scale staging and Gate-then-Up shared buffer reuse (`sB` loaded once for both
    `gate` and `up` projections).
  - **Lean 32-VGPR 1-Row/Wave `M=1` MoE + Cooperative 4-Wave Single-Dispatch Decode Attention
    + Fused MoE Reduce & RMSNorm**: eliminates intermediate memory round-trips across
    both solo (`C=1`) and high-concurrency (`C=16..28`) batches.
- **64-Dim Zero-Upcode 4-Bit FWHT-TurboQuant (`TQ4`) Shared Global KV Pool (`28 × 128K = 3.67M` Tokens)**:
  - Stores `28 × 131,072 = 3,670,016` Global KV tokens in `33.5 GiB` (+ `2.2 GiB` SWA-128
    ring buffers) alongside `~60 GiB` MXFP4 model weights on a single 128 GB Strix Halo UMA
    system — no per-token un-rotation inside attention loops (`inv_fwht64` fused into the
    Wave32 BF16 WMMA FlashAttn-2 epilogue).
- **Production Serving & OpenAI Compatibility (`serve/include/kps/serve/hearth_server.hpp`, `hearth_harmony.hpp`)**:
  - Native OpenAI `/v1/chat/completions` (streaming SSE + non-stream), `/v1/models`,
    `/health`, `/props`, `/slots`, and `/lora-adapters`.
  - Streaming **Harmony** channel parser (`analysis` reasoning, `commentary` structured tool
    calls, `final` assistant content) with zero control-token leakage.
  - **Load-time GGUF LoRA Merging (`--lora <path>[:scale]`, repeatable)**: folds LoRA
    `A @ B` updates into `Q8_0` and `F32 -> BF16` weights during load with **zero runtime
    decode overhead**.
  - **Concurrency-Adaptive `ngram-map-k` Speculative Decoding (`--draft-max 31`)**:
    adapts per-slot draft depth to active concurrency (`C=1..28`), preserves per-slot n-gram
    tables across warm returns, and avoids indexing transient Harmony `analysis` tokens.
  - **Gated Loop-Sidecar Support (`--loop-sidecar <path>`, `--passes <N>`)**:
    Supports `general.type="loop"` GGUF sidecars for both `gpt-oss-120b` (36L, 128E, e.g.
    `[16,20)`) and `gpt-oss-20b` (24L, 32E, e.g. `[10,14)`), with zero-init `@2`/`@3` exact
    parity against bare `@1`, per-pass SWA/Global KV cache partitioning, and zero extra
    memory allocation when inactive.
  - **Recommended KV Quantization by Model Size**:
    Use `--kv-quant tq4` on `gpt-oss-120b` (enabling `28 × 128K = 3.67M` shared Global KV
    tokens in 128 GB UMA); for `gpt-oss-20b` (`24L × 32E`), **`--kv-quant fp16`** is
    recommended as the default (tiny KV footprint, zero quantization loss across coding/SWE).

---

## 2. Raw Catalyst-AQL GPU Step Latency Curve (`gfx1151`, `31/31` Zero-Spill HSACO)

Measured directly on idle AMD Strix Halo (`gfx1151`, 40 CUs, `TQ4` Global KV):

| Batch Rows (`M`) | GPU Step Latency | Theoretical Max Throughput (`M / step`) |
|---:|---:|---:|
| `M = 1` | **`19.98 ms`** | **`50.1 tok/s`** |
| `M = 16` | **`84.2 ms`** | **`190.1 tok/s`** |
| `M = 128` | **`324.9 ms`** | **`393.9 tok/s`** |
| `M = 208` | **`403.3 ms`** | **`515.7 tok/s`** |
| `M = 252` | **`478.4 ms`** | **`526.8 tok/s`** |
| `M = 364` | **`553.2 ms`** | **`658.0 tok/s`** |

---

## 3. Live End-to-End HTTP + OpenAI SSE Witness (`annul_hearth_serve`)

Configuration: `28` concurrent lanes, `3,670,016`-token (`28 × 128K`) `TQ4` shared Global
KV pool, `--speculative ngram-map-k --draft-max 31`, zero ROCm/HIP/HSA linkage
(`BAD_MAPPED_LIBS=0`, `KFD_MAPS=1`).

| Live Workload | Correctness / Quality | Decode Throughput | Wall / Aggregate Notes |
|---|---|---:|---|
| Exact Math (`17 * 23`) | **PASS** (`391` exact) | **`49.5 dec tok/s`** | Single-lane cold response |
| Harmony SSE Tool Call (`get_weather`) | **PASS** (`{"city":"Seattle"}`, `leaked=False`) | — | Clean `commentary` tool JSON, zero control-token leak |
| `C = 1` Cold Prose | **PASS** | **`49.0 dec tok/s`** | `draft = 8/19` |
| `C = 1` Warm Code (Turn 1) | **PASS** | **`90.4 dec tok/s`** | `draft = 319/338` (`94.4%` accept) |
| `C = 1` Warm Return (Turn 2) | **PASS** | **`93.8 dec tok/s`** | `draft = 330/345` (`95.7%` accept) |
| `C = 6` Cold Reasoning (`6/6` concurrent) | **6/6 PASS** | **`14.6 dec / lane`** (`87.8 dec_agg`) | `13.9 wall tok/s/lane` |
| `C = 16` Warm Concurrent (`FIXED400_W`, `16/16`) | **16/16 PASS** | **`427.0 dec_agg`** (`26.7 / lane`) | `335.9 wall_agg`, `78.4%` draft accept |
| `C = 28` Full-Slate Warm (`FIXED400_W`, `28/28`) | **28/28 PASS** | **`565.1 dec_agg`** (`20.2 / lane`) | `387.9 wall_agg`, `90.9%` draft accept |
| `32K` Needle-in-a-Haystack (`TQ4` Global KV) | **PASS** (`ZIRCON-4812-SIGMA` exact) | **`679–747 tok/s`** prefill | Verified long-context recall under 4-bit `TQ4` KV |

---

## 4. Build & Serve Quickstart (`gpt-oss-120b` on AMD Strix Halo `gfx1151`)

```sh
# 1. Compile the 31-kernel gfx1151 HSACO offline (zero host HIP/HSA runtime dependency)
clang++ -x hip --cuda-device-only --offload-arch=gfx1151 --no-gpu-bundle-output \
  -O3 -std=c++20 -ffast-math -I keel/include \
  keel/src/catalyst_hearth_kernels.hip -o catalyst_hearth_gfx1151.hsaco

# 2. Build annul_hearth_serve with Catalyst-AQL + native host AVX2 (-march=native)
cmake -S . -B build-hearth \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-march=native" \
  -DANNUL_BACKEND_CATALYST_AQL=ON \
  -DANNUL_BUILD_HEARTH_SERVE=ON \
  -DANNUL_BUILD_TESTS=ON
cmake --build build-hearth --target annul_hearth_serve -j

# 3. Serve any stock gpt-oss-120b GGUF or Hugging Face fine-tune (with optional --lora)
./build-hearth/annul_hearth_serve \
  --model /path/to/gpt-oss-120b-mxfp4-00001-of-00003.gguf \
  --hsaco ./catalyst_hearth_gfx1151.hsaco \
  --host 127.0.0.1 \
  --port 8081 \
  --alias gpt-oss-120b \
  --slots 28 \
  --ctx 131072 \
  --kv-quant tq4 \
  --kv-pool-tokens 3670016 \
  --speculative ngram-map-k \
  --draft-max 31
```

Optional load-time LoRA merge (repeatable, zero decode overhead) and gated loop-sidecar:

```sh
  --lora /path/to/adapter-f16.gguf:1.0 \
  --loop-sidecar /path/to/loop-gated-16-20.gguf --passes 3
```

For `gpt-oss-20b` (`24L × 32E`), pass `--kv-quant fp16` for full-precision Global KV cache.
