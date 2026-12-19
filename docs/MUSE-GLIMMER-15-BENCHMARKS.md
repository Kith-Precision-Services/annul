<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 KPS / Annul Contributors -->

# Muse Glimmer 1.5 (30B + DFlash-2) — Clean-Room Catalyst-AQL & Catalyst-CUDA Engine

Annul provides a 100% clean-room Apache-2.0 inference and OpenAI-compatible serving stack (`annul_muse_serve`) for **Muse Glimmer 1.5 30B** (dense hybrid SWA-2048 + Full-Attention NoPE, 52 layers, 32Q:2KV 16:1 GQA with sigmoid attention gate, centered sandwich RMSNorm, logit softcap) with optional **DFlash-2** 5-layer parallel speculative decoding (including `GroupedDynamicCausalConv` and `CandidateSelector`).

A single clean-room kernel codebase (`keel/include/kps/keel/muse_aql_kernels.hpp`, composing `hearth_aql_kernels.hpp` and `gpu_compat.hpp`) compiles offline to both:

- **AMD RDNA3.5 (`gfx1151`)** via **Catalyst-AQL** (direct `/dev/kfd` user-mode AQL ring — zero ROCm, HIP, HSA, or Vulkan at run time)
- **NVIDIA Blackwell / Ampere+ (`sm_120` / `sm_86+`)** via **Catalyst-CUDA** (direct `libcuda.so.1` Driver API — zero `libcudart` or `libcublas` at run time)

---

## Key Architectural Features

1. **18 Custom Zero-Spill Device Kernels (`k_muse_*`)**:
   - OCP MXFP4 E2M1 + E8M0 SOA weight packing on load (`15.12 GiB` base 30B, `16.44 GiB` with DFlash-2 assistant, Q8_0 SOA `embed_tokens` + `lm_head`).
   - 1-cycle `v_perm_b32` (AMD) / `prmt.b32` (CUDA) register-only MXFP4 dequantization (`k_muse_mxfp4_gemv_m1`), 512B-coalesced `v_dot2` (`M=2..4`), software-pipelined 128-row 64B-coalesced FP16 WMMA (`k_muse_mxfp4_wmma16_hw` for `M=5..16`, `k_muse_mxfp4_wmma64` for prefill `M>16`), and software-pipelined 128-row 64B-coalesced `k_muse_q8_0_wmma16` (`M=2..16`) for `lm_head`.
   - Hardware FP16 WMMA 16:1 GQA FlashAttention fused with `* sigmoid(attn_gate)` (`k_muse_gqa16_wmma_attn_gate`).
   - Fused `post_norm + residual + next pre_norm + DFlash-2 FP16 tap capture` (`k_muse_post_res_pre_norm`), removing 104 barriers per forward pass.
   - Full GPU DFlash-2 pipeline (`k_muse_dflash_conv`, `k_muse_dflash_qk_norm_rope`, `k_muse_dflash_bidir_attn`, `k_muse_topk_f32` + GPU `hidden_projection`).
2. **Truly Elastic Demand-Backed Multi-Slot KV (`0.00 MiB` Idle, up to `1M` Context)**:
   - **39 SWA-2048 layers**: lazily allocated only when a slot becomes active (`0.00 MiB` idle), freed immediately on reset or idle TTL eviction.
   - **13 Full-Attention NoPE layers**: stable virtual-address demand-backed bands (`catalyst::KvBands` on AMD `/dev/kfd`; `catalyst_cuda::CudaElasticKvBand` via CUDA Virtual Memory Management `cuMemAddressReserve`/`cuMemCreate`/`cuMemMap`/`cuMemUnmap` on NVIDIA). Reserves full VA upfront with **`0.00 MiB` physical RAM/VRAM at idle**, backs pages on demand as sequence length grows, and reclaims back to `0.00 MiB` on reset, idle TTL expiry (`--slot-idle-ttl-s`, default `1800`), or memory-pressure LRU eviction (returning HTTP `507` if memory remains exhausted).
3. **OpenAI-Compatible HTTP Server (`--serve`)**:
   - Endpoints: `/health`, `/props` (with `honoured_params`), `/slots`, `/v1/models`, `/v1/chat/completions`.
   - Real incremental SSE streaming (`stream: true`, `stream_options.include_usage`) with separate `reasoning_content` (`to=self`), `content` (`to=user`), and `tool_calls` (`to=<tool_name>`, parsing both `<atem:function_calls>` XML and raw JSON arguments).
   - Full sampler (`temperature`, `top_p`, `min_p`, `top_k`, `seed`, `stop`), `developer` role support (HTTP `400` on unknown roles), `reasoning_effort` (`low`/`medium`/`high`/`xhigh`), `tools` + `tool_choice` (`auto`/`none`/`required`/named tool), SWA-safe prefix KV reuse, and DFlash-2 greedy speculative acceleration.

---

## Bare-Metal Witness Benchmarks — AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 128 GiB LPDDR5X)

Measured live on bare metal via Catalyst-AQL (`muse_gfx1151.hsaco`, 0 SGPR spills / 0 VGPR spills across all 18 `k_muse_*` kernels, zero ROCm/HIP/HSA at run time):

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

### Synthetic Unit-Test Parity (`annul_muse_engine_test`)

- **Host C++20 reference**: `[BF16]` & `[MXFP4]` `tok=45 vs 45`, `max_diff=0.00e+00`, 3-slot mixed-length batched decode exact parity.
- **Catalyst-AQL (`gfx1151`)**:
  - `[BF16]`: `tok=45 vs 45`, `max_diff=2.25e-04`, 3-slot batched exact parity, Elastic KV `0 -> active -> 0`.
  - `[MXFP4]`: `tok=10 vs 10`, `max_diff=4.62e-03`, 3-slot batched exact parity, Elastic KV `0 -> active -> 0`.
- **Catalyst-CUDA (`sm_120`)**: Offline `nvcc -cubin -arch=sm_120 -O3 -std=c++20` compiles all 18 `k_muse_*` kernels (`17/18` zero stack/spill, native `mma.sync.aligned.m16n8k16` Tensor Cores + `prmt.b32` + `dp4a`).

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

# Serve with DFlash-2 speculative decoding and 8x elastic 128K slots:
./build-aql/annul_muse_serve \
  --model /path/to/Muse-Glimmer-1.5-30B \
  --assistant /path/to/Muse-Glimmer-1.5-30B-assistant \
  --hsaco muse_gfx1151.hsaco \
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

# Serve with DFlash-2 and elastic CUDA VMM KV bands:
./build-cuda/annul_muse_serve \
  --model /path/to/Muse-Glimmer-1.5-30B \
  --assistant /path/to/Muse-Glimmer-1.5-30B-assistant \
  --cubin muse_sm120.cubin \
  --serve --host 0.0.0.0 --port 8146 --ctx 131072 --slots 8
```
