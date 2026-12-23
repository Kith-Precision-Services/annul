<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 KPS / Annul Contributors -->

# Muse Glimmer 1.5 (30B + DFlash-2 / House SoloSpec) — Clean-Room Catalyst-AQL, Catalyst-CUDA & Catalyst-Metal Engine

Annul provides a 100% clean-room Apache-2.0 inference and OpenAI-compatible serving stack (`annul_muse_serve`) for **Muse Glimmer 1.5 30B** (dense hybrid SWA-2048 + Full-Attention NoPE, 52 layers, 32Q:2KV 16:1 GQA with sigmoid attention gate, centered sandwich RMSNorm, logit softcap) with optional **DFlash-2** 5-layer parallel speculative decoding (`GroupedDynamicCausalConv` + `CandidateSelector`) and **House SoloSpec** self-speculative LoRA tree verification (`--solospec-adapter`, `--solospec-litetree`, `--solospec-adaptive-b4`, `--ink-prompt-reuse`).

Clean-room device kernels (`keel/include/kps/keel/muse_aql_kernels.hpp`, composing `hearth_aql_kernels.hpp` and `gpu_compat.hpp`, plus `keel/src/metal/metal_muse.metal`) run natively across three backends:

- **AMD RDNA3.5 (`gfx1151`)** via **Catalyst-AQL** (direct `/dev/kfd` user-mode AQL ring — zero ROCm, HIP, HSA, or Vulkan at run time)
- **NVIDIA Blackwell / Ampere+ (`sm_120` / `sm_86+`)** via **Catalyst-CUDA** (direct `libcuda.so.1` Driver API — zero `libcudart` or `libcublas` at run time)
- **Apple Silicon** via **Catalyst-Metal** (native Metal compute shaders — `metal_muse.metal` — with direct command-buffer dispatch)

---

## Key Architectural Features

1. **48 Custom Zero-Spill Device Kernels (`k_muse_*`)**:
   - OCP MXFP4 E2M1 + E8M0 SOA weight packing on load (`15.12 GiB` base 30B, `16.44 GiB` with DFlash-2 assistant, Q8_0 SOA `embed_tokens` + `lm_head`).
   - 1-cycle `v_perm_b32` (AMD) / `prmt.b32` (CUDA) register-only MXFP4 dequantization (`k_muse_mxfp4_gemv_m1`), 512B-coalesced `v_dot2` (`M=2..4`), software-pipelined FP16/INT8 WMMA (`k_muse_mxfp4_wmma16_hw` for `M=5..16`, `k_muse_mxfp4_wmma64_int8` for `M=17..127`, `k_muse_mxfp4_wmma128x64_int8` for prefill `M>=128`, fused `k_muse_swiglu_q8`), and `k_muse_q8_0_wmma16` (`M=2..16`) for `lm_head`.
   - Hardware FP16 WMMA 16:1 GQA FlashAttention fused with `* sigmoid(attn_gate)` (`k_muse_gqa16_wmma_attn_gate`).
   - Fused `post_norm + residual + next pre_norm + DFlash-2 FP16 tap capture` (`k_muse_post_res_pre_norm`), removing 104 barriers per forward pass.
   - Full GPU DFlash-2 pipeline (`k_muse_dflash_conv`, `k_muse_dflash_qk_norm_rope`, `k_muse_dflash_bidir_attn`, `k_muse_topk_f32` + GPU `hidden_projection`).
2. **Truly Elastic Demand-Backed Multi-Slot KV (`0.00 MiB` Idle, up to `1M` Context)**:
   - **39 SWA-2048 layers**: lazily allocated only when a slot becomes active (`0.00 MiB` idle), freed immediately on reset or idle TTL eviction.
   - **13 Full-Attention NoPE layers**: stable virtual-address demand-backed bands (`catalyst::KvBands` on AMD `/dev/kfd`; `catalyst_cuda::CudaElasticKvBand` via CUDA Virtual Memory Management `cuMemAddressReserve`/`cuMemCreate`/`cuMemMap`/`cuMemUnmap` on NVIDIA). Reserves full VA upfront with **`0.00 MiB` physical RAM/VRAM at idle**, backs pages on demand as sequence length grows, and reclaims back to `0.00 MiB` on reset, idle TTL expiry (`--slot-idle-ttl-s`, default `104400`, 29 hours), or memory-pressure LRU eviction (returning HTTP `507` if memory remains exhausted).
3. **OpenAI-Compatible HTTP Server (`--serve`)**:
   - Endpoints: `/health`, `/props` (with `honoured_params`), `/slots`, `/v1/models`, `/v1/chat/completions`.
   - Real incremental SSE streaming (`stream: true`, `stream_options.include_usage`) with separate `reasoning_content` (`to=self`), `content` (`to=user`), and `tool_calls` (`to=<tool_name>`, parsing both `<atem:function_calls>` XML and raw JSON arguments).
   - Full sampler (`temperature`, `top_p`, `min_p`, `top_k`, `seed`, `stop`), `developer` role support (HTTP `400` on unknown roles), `reasoning_effort` (`low`/`medium`/`high`/`xhigh`, or a whole number from 1 to 512), `tools` + `tool_choice` (`auto`/`none`/`required`/named tool), SWA-safe prefix KV reuse, and DFlash-2 greedy speculative acceleration.

---

## Bare-Metal Witness Benchmarks — AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 128 GiB LPDDR5X)

Measured live on bare metal via Catalyst-AQL (`muse_gfx1151.hsaco`, 0 SGPR spills / 0 VGPR spills across all 48 `k_muse_*` kernels, zero ROCm/HIP/HSA at run time):

| Benchmark | Result | Notes |
| --- | --- | --- |
| Warm load (30B MXFP4) | **`16.13 s`** | `15.12 GiB` weights, `0.00 MiB` idle KV |
| Warm load (30B + DFlash-2) | **`17.95 s`** | `16.44 GiB` weights, `0.00 MiB` idle KV |
| Prefill `pp128` | **`334.39 tok/s`** | `382.79 ms` |
| Prefill `pp512` | **`371.89 tok/s`** | `1,376.74 ms` |
| Prefill `pp2048` | **`337.74 tok/s`** | `6,063.87 ms` |
| Single-slot decode `tg64 (B=1)` | **`13.36 tok/s`** | `74.86 ms/tok` (`~202 GB/s` effective LPDDR5X) |
| Continuous batching `tg32 (B=2)` | **`24.67 agg tok/s`** | `12.34 tok/s/slot` |
| Continuous batching `tg32 (B=4)` | **`44.24 agg tok/s`** | `11.06 tok/s/slot` |
| Continuous batching `tg32 (B=8)` | **`75.03 agg tok/s`** | `9.38 tok/s/slot` |
| DFlash-2 greedy (`draft=15`, Python Dijkstra) | **`28.72 – 34.54 tok/s`** | `4.16 – 5.33 tok/step`, `draft = 23.24 ms`, `verify = 121.68 ms`, 100% bit-exact greedy parity vs `B=1` |
| Elastic KV `16 × 128K` (`--ctx 131072 --slots 16`) | **`26,624 MiB` VA reserved → `0.0 MiB` idle** | Peak active `1,196 MiB` (`B=8`) → `0.0 MiB` after reset |
| Elastic KV `8 × 1M` (`--ctx 1048576 --slots 8`) | **`106,496 MiB` VA reserved → `0.0 MiB` idle** | `13.35 tok/s` plain decode, zero overhead |

### PR #37 Bare-Metal Measurements (`--kv-quant tq4`, Pre-Baked AQL Ring `--graphs`)

Measured via `annul_muse_serve --bench` (`muse_gfx1151.hsaco`, 48/48 `k_muse_*` kernels zero spills, zero ROCm/HIP/HSA linkage) and live OpenAI HTTP serving:

| Benchmark | Pre-Edit Baseline (`23dcf33`) | PR #37 (`graphs=on`, `tq4`) | Notes |
| --- | --- | --- | --- |
| Warm load (30B MXFP4) | `16.13 s` | **`16.39 s`** (base) / **`20.37 s`** (+DFlash-2) | `15.12 GiB` / `16.44 GiB` weights, `0.00 MiB` idle KV, `3.55×` lower KV VA (`14,976 MiB` vs `53,248 MiB` at `--ctx 131072`) |
| Prefill `pp128` (`--bench`) | `334.39 tok/s` | **`316.79 tok/s`** (`404.05 ms`) | `next_tok=81` |
| Prefill `pp512` (`--bench`) | `371.89 tok/s` | **`369.17 tok/s`** (`1,386.91 ms`) | `next_tok=303` (`wmma128x64_int8` + `k_muse_swiglu_q8`) |
| Prefill `pp2048` (`--bench`) | `337.74 tok/s` | **`364.91 tok/s`** (`5,612.40 ms`) | **`+8.0%`** vs baseline (`next_tok=281`) |
| Prefill `pp5120` (`--bench`) | `—` | **`357.92 tok/s`** (`14,304.69 ms`) | `tg32 @5k`: `12.92 tok/s` (`77.39 ms/tok`) |
| Prefill `pp32k` (`--bench`, `--ctx 131072`) | `—` | **`332.93 tok/s`** (`98.42 s`) | `kv_res=160.88 MiB`, `next_tok=1000` (`+4.1%` vs initial INT8 tile) |
| Single-slot decode `tg64 (B=1)` | `13.36 tok/s` (`74.86 ms/tok`) | **`13.21 tok/s`** (`75.72 ms/tok`, base) | Profiled ungraphed (`--bench-profile`): `attn=20.07 ms`, `mlp=58.55 ms`, `lm_head=6.63 ms` (`85.31 ms/tok`) |
| Verify `M=16` (`--bench`) | `—` | **`99.29 ms/step`** (`161.14 tok/s` ceiling) | `<100 ms/step` with `100%` parity (`lm_head M=16 = 6.95 ms` profiled ungraphed) |
| SoloSpec (`16/52` draft layers, `rank=64`, `block=16, verify=12`, 100-step ckpt) | `—` | `5.93` (`t=0`) / `5.78` (`t=1`) tok/s | `draft=46.65–46.99 ms`, `verify=111.85–112.78 ms`, `mean_accepted=1.03` (`t=0`) / `1.02` (`t=1`) — runtime verified; adapter training continuing |
| Continuous batching `tg32 (B=2)` | `24.67 agg tok/s` | **`24.97 agg tok/s`** | `12.48 tok/s/slot` |
| Continuous batching `tg32 (B=4)` | `44.24 agg tok/s` | **`45.36 agg tok/s`** | `11.34 tok/s/slot` (**`+1.12 agg tok/s`** vs baseline) |
| Continuous batching `tg32 (B=8)` (`--slots 32 --ctx 1048576`) | `—` | **`85.83 agg tok/s`** | **`10.73 tok/s/slot`** (`wmma16_hw` + pre-baked graph, `>10 tok/s` OK) |
| Continuous batching `tg32 (B=16)` (`--slots 32 --ctx 1048576`) | `—` | **`163.82 agg tok/s`** | **`10.24 tok/s/slot`** (**`concurrency_knee max_B=16`** at `10.0 tok/s` floor) |
| Continuous batching `tg32 (B=28)` / `tg32 (B=32)` (`--ctx 1048576`) | `—` | **`170.97` / `191.67 agg tok/s`** | `6.11` / `5.99 tok/s/slot` (`peak_active=1,872.0 MiB`, `after_reset=0.0 MiB`) |
| Live HTTP `tg128` (`temp=0` DFlash-2 / `temp=1.0` card) | `28.65` / `12.87 tok/s` | `20.51` / `12.48 tok/s` | With `--kv-quant tq4 --ink-prompt-reuse --dflash-draft 15` |
| Long-context passkey (`12,567` tokens, `tq4`) | `—` | **`100%` (`749382` exact)** | Live HTTP `FA2_tq4` + `Split-K` + `graphs=on` (`37.31 s` TTFT) |
| Elastic KV `32 × 1M` (`--slots 32 --ctx 1048576`) | `0.0 MiB` | **`0.0 MiB`** idle / `after_reset` | `reserved=119,808.0 MiB` VA, `pool_limit=86,608.9 MiB` (`23,863,186 tok`), `peak_active=1,872.0 MiB` |

*Note*: NVIDIA RTX 3090 (`sm_86`, Catalyst-CUDA) and Apple M3 Ultra (`Catalyst-Metal`) full-model `--bench` & higher-acceptance SoloSpec adapter runs remain pending co-resident fleet workload windows and continued SoloSpec adapter training.

### Synthetic Unit-Test Parity (`annul_muse_engine_test`)

- **Host C++20 reference (ASan+UBSan)**: `[BF16-FP16KV]`, `[MXFP4-FP16KV]`, `[MXFP4-TQ4KV]` `max_diff=0.00e+00`; `[SoloSpec-FP16KV]` & `[SoloSpec-TQ4KV]` draft/tree/WAR-compaction PASS; `[>8K-TQ4]` `seq_len=8256` `max_diff=0.00e+00`.
- **Catalyst-AQL (`gfx1151`)**:
  - `[BF16-FP16KV]`: `tok=45 vs 45`, `max_diff=2.25e-04`, Split-K `len=301` `max_diff=4.43e-03`, 3-slot batched exact parity, Elastic KV `0 -> active -> 0`.
  - `[MXFP4-FP16KV]`: `tok=10 vs 10`, `max_diff=3.34e-03`, Split-K `len=301` `max_diff=1.73e-02`, `FA2 M=24` `md_seq=1.27e-02`, Graph vs ungraphed `0.00e+00`, `[SoloSpec-FP16KV]` `max_node_diff=3.63e-03` (`graph_diff=0.00e+00`).
  - `[MXFP4-TQ4KV]`: `tok=50 vs 50`, `max_diff=1.59e-02`, Split-K `len=301` `max_diff=5.47e-02`, `FA2 M=24` `md_seq=3.26e-02`, Graph vs ungraphed `0.00e+00`, `[SoloSpec-TQ4KV]` `max_node_diff=9.31e-03` (`graph_diff=0.00e+00`), `[>8K-TQ4]` `seq_len=8256` `tok=63 vs 63`, `max_diff=1.38e-02`.
- **Catalyst-Metal (Apple Silicon)**:
  - `[BF16-FP16KV]`: `tok=45 vs 45`, `max_diff=0.00e+00`, Split-K `len=301` `max_diff=5.20e-03`.
  - `[MXFP4-FP16KV]`: `tok=10 vs 10`, `max_diff=6.21e-03`, Split-K `len=301` `max_diff=3.26e-03`, `FA2 M=24` `md_seq=5.25e-03`, Graph vs ungraphed `0.00e+00`, `[SoloSpec-FP16KV]` `max_node_diff=6.48e-03` (`graph_diff=0.00e+00`).
  - `[MXFP4-TQ4KV]`: `tok=50 vs 50`, `max_diff=5.11e-02`, Split-K `len=301` `max_diff=1.04e-02`, `FA2 M=24` `md_seq=2.00e-02`, Graph vs ungraphed `0.00e+00`, `[SoloSpec-TQ4KV]` `max_node_diff=1.01e-01` (`graph_diff=0.00e+00`), `[>8K-TQ4]` `seq_len=8256` `tok=63 vs 63`, `max_diff=3.93e-03`.
- **Catalyst-CUDA (`sm_86`, `sm_120`)**: Offline `nvcc -cubin` compiles all 48 `k_muse_*` kernels (`49` `__global__` declarations due to `#ifdef __CUDACC__` split on `wmma128x64_int8`) with `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`.

---

## Build & Run

### 1. AMD Catalyst-AQL (`gfx1151`, zero ROCm at run time)

```bash
# Offline HSACO compile (only needs LLVM/clang++ once on any build host):
/opt/rocm/llvm/bin/clang++ -x hip --cuda-device-only --offload-arch=gfx1151 \
  --no-gpu-bundle-output -O3 -std=c++20 --rocm-path=/opt/rocm \
  -Ikeel/include keel/src/catalyst_muse_kernels.hip -o muse_gfx1151.hsaco

# Build server & unit test (zero ROCm linkage):
cmake -S . -B build-aql -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_AQL=ON -DANNUL_BUILD_MUSE_SERVE=ON
cmake --build build-aql --target annul_muse_serve annul_muse_engine_test -j

# Serve with TQ4 KV, House SoloSpec (or DFlash-2 --assistant), and 8x elastic 128K slots:
./build-aql/annul_muse_serve \
  --model /path/to/Muse-Glimmer-1.5-30B \
  --solospec-adapter /path/to/solospec-adapter \
  --solospec-adaptive-b4 --ink-prompt-reuse \
  --kv-quant tq4 --hsaco muse_gfx1151.hsaco \
  --serve --host 0.0.0.0 --port 8146 --ctx 131072 --slots 8
```

### 2. NVIDIA Catalyst-CUDA (`sm_120` Blackwell / `sm_86+`, zero `libcudart`/`libcublas`)

```bash
# Offline CUBIN compile:
nvcc -cubin -arch=sm_120 -O3 -std=c++20 -Ikeel/include \
  keel/src/catalyst_muse_kernels.cu -o muse_sm120.cubin

# Build server & unit test (only dlopens libcuda.so.1 at run time):
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_CUDA=ON -DANNUL_BUILD_MUSE_SERVE=ON
cmake --build build-cuda --target annul_muse_serve annul_muse_engine_test -j

# Serve with TQ4 KV, DFlash-2 (or --solospec-adapter), and elastic CUDA VMM KV bands:
./build-cuda/annul_muse_serve \
  --model /path/to/Muse-Glimmer-1.5-30B \
  --assistant /path/to/Muse-Glimmer-1.5-30B-assistant \
  --kv-quant tq4 --ink-prompt-reuse --cubin muse_sm120.cubin \
  --serve --host 0.0.0.0 --port 8146 --ctx 131072 --slots 8
```

### 3. Apple Silicon Catalyst-Metal

```bash
# Build server & unit test with Metal backend:
cmake -S . -B build-metal -DCMAKE_BUILD_TYPE=Release \
  -DANNUL_BACKEND_CATALYST_METAL=ON -DANNUL_BUILD_MUSE_SERVE=ON
cmake --build build-metal --target annul_muse_serve annul_muse_engine_test -j

# Run engine parity test & serve:
./build-metal/annul_muse_engine_test
./build-metal/annul_muse_serve \
  --model /path/to/Muse-Glimmer-1.5-30B \
  --solospec-adapter /path/to/solospec-adapter \
  --solospec-adaptive-b4 --ink-prompt-reuse --kv-quant tq4 \
  --serve --host 0.0.0.0 --port 8146 --ctx 131072 --slots 8
```
