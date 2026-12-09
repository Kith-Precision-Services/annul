// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Concrete Clean-Room Vellum HIP Engine (`VellumHipEngine`).
//
// Composes all 6 clean-room Apache-2.0 pillars behind `kps::keel::VellumHipBackend`:
//   1. GGUF v3 + Mix-a / DSpark weight loader (`vellum_gguf_loader.hpp`)
//   2. Algorithmic E8 / 4D-odd lattice & Q8_0/F16/BF16 quant (`e8_lattice_quant.hpp`)
//   3. UMA slab arena, 64-tok FP16 paged KV, BF16 ShortConv rings & graph cache (`vellum_hip_arena.hpp`)
//   4. Dense BF16/Q8_0 linear, Top-8 router & Mix-a IQ2_S/IQ3_S/MXFP4 MoE (`vellum_hip_gemm_moe.hpp`)
//   5. RMSNorm, AttnRes, rank-64 loop controller, ShortConv4, QRKV & softcap unembed (`vellum_hip_ops.hpp`)
//   6. Wave32 SWA + Global Split-KV FlashAttn-2 (`vellum_hip_attention.hpp`)
//      & Batched Multi-Owner DSpark Block-8 drafter (`vellum_hip_dspark.hpp`)
//
// Dual execution:
//   - Host reference path (C++20, ASan+UBSan verifiable)
//   - Real AMD RDNA3.5 (`gfx1151`) HIP device upload + `hipLaunchKernelGGL` +
//     `hipGraph` capture/replay path under `#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)`
//
// Zero Strata, zero llama.cpp, zero ggml, zero zstd dependencies.

#pragma once

#if defined(ANNUL_HAS_CATALYST_AQL) && !defined(VELLUM_DEVICE_KERNELS_ONLY)
#include "kps/keel/catalyst_aql_runtime.hpp"
#include "kps/keel/catalyst_gov.hpp"
#include <atomic>
#include <filesystem>
#include <unistd.h>
#define ANNUL_HAS_CATALYST_BACKEND 1
#elif defined(ANNUL_HAS_CATALYST_CUDA) && !defined(VELLUM_DEVICE_KERNELS_ONLY)
#include "kps/keel/catalyst_cuda_runtime.hpp"
#include <atomic>
#include <filesystem>
#include <unistd.h>
#define ANNUL_HAS_CATALYST_BACKEND 1
#else
#define ANNUL_HAS_CATALYST_BACKEND 0
#endif

#if !ANNUL_HAS_CATALYST_BACKEND && !defined(VELLUM_DEVICE_KERNELS_ONLY) && \
    (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__))
#include <hip/hip_runtime.h>
#define ANNUL_VELLUM_LEGACY_HIP 1
#else
#define ANNUL_VELLUM_LEGACY_HIP 0
#endif

#if defined(VELLUM_DEVICE_KERNELS_ONLY) && (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__))
#include "kps/keel/gpu_compat.hpp"
#endif

#if ANNUL_HAS_CATALYST_BACKEND || ANNUL_VELLUM_LEGACY_HIP
#define ANNUL_VELLUM_HAS_GPU 1
#else
#define ANNUL_VELLUM_HAS_GPU 0
#endif

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/vellum_gguf_loader.hpp"
#include "kps/keel/vellum_hip_arena.hpp"
#include "kps/keel/vellum_hip_attention.hpp"
#include "kps/keel/vellum_hip_backend.hpp"
#include "kps/keel/vellum_hip_dspark.hpp"
#include "kps/keel/vellum_hip_gemm_moe.hpp"
#include "kps/keel/vellum_hip_ops.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace kps::keel {

// Lightweight descriptor for loading an in-memory synthetic Vellum model
// (used by host ASan+UBSan tests and full-stack loopback verification).
struct VellumSyntheticLayerSpec {
  bool is_swa = true;
  VellumQuantFormat gu_fmt = VellumQuantFormat::IQ3_S;
  VellumQuantFormat dn_fmt = VellumQuantFormat::IQ2_S;
  const float* attn_norm = nullptr;       // [D]
  const uint16_t* w_q = nullptr;          // [H*hd, D] BF16
  const uint16_t* w_k = nullptr;          // [KV*hd, D] BF16
  const uint16_t* w_v = nullptr;          // [KV*hd, D] BF16
  const uint16_t* w_gate = nullptr;       // [H*hd, D] BF16 (optional)
  const uint16_t* w_o = nullptr;          // [D, H*hd] BF16
  const uint16_t* w_rel = nullptr;        // [H*d_rel, D] BF16 (optional)
  const float* rel_bias = nullptr;        // [rel_extent * d_rel] (optional)
  const float* sink_logits = nullptr;     // [H] (optional)
  const float* k_conv = nullptr;          // [KV*hd * 4] (optional)
  const float* v_conv = nullptr;          // [KV*hd * 4] (optional)
  const float* post_attn_conv = nullptr;  // [D * 4] (optional)
  const float* ffn_norm = nullptr;        // [D]
  const uint16_t* w_router = nullptr;     // [n_experts, D] BF16
  const float* router_bias = nullptr;     // [n_experts] (optional)
  const uint8_t* gu_exps = nullptr;       // [n_experts, 2*inter, D] quantized
  size_t gu_expert_stride = 0;
  const uint8_t* dn_exps = nullptr;       // [n_experts, D, stored_dn_inter] quantized
  size_t dn_expert_stride = 0;
  const float* post_ffn_conv = nullptr;   // [D * 4] (optional)
};

struct VellumSyntheticModelSpec {
  VellumArchConfig arch{};
  const uint16_t* token_embd_bf16 = nullptr;  // [vocab_size, D]
  const float* token_embd_norm = nullptr;     // [D] (optional)
  const float* output_norm = nullptr;         // [D]
  const void* output_weight = nullptr;        // [vocab_size, D] in output_fmt
  VellumQuantFormat output_fmt = VellumQuantFormat::BF16;
  std::vector<VellumSyntheticLayerSpec> layers{};
  // Optional visit-to-physical-layer mapping (defaults to 0..layers.size()-1).
  std::vector<int32_t> visit_to_phys{};
};

// Device upload telemetry (populated when GGUF weights are uploaded into UMA slabs).
struct VellumDeviceUploadStats {
  size_t tensors_uploaded = 0;
  size_t bytes_uploaded = 0;
  size_t expert_slab_bytes = 0;
  size_t codebook_bytes = 0;
  bool dspark_uploaded = false;
};

namespace engine_hip_kernels {

struct EnginePtrs8 {
  const float* p[8];
};
static_assert(std::is_trivially_copyable_v<EnginePtrs8>);

struct MsgGateQkvSlabs {
  const float* h_cur[3];
  const uint16_t* h_cur_bf16[3];
  const float* h_msg[3];
  const uint16_t* h_msg_bf16[3];
  const uint16_t* w_down[3];
  float* z_out[3];
};
static_assert(std::is_trivially_copyable_v<MsgGateQkvSlabs>);

struct MsgGateUpSlabs {
  const float* h_cur[3];
  const uint16_t* h_cur_bf16[3];
  const float* h_msg[3];
  const uint16_t* h_msg_bf16[3];
  const float* z_f32[3];
  const uint16_t* w_forget[3];
  const uint16_t* w_gain[3];
  uint16_t* out_bf16[3];
};
static_assert(std::is_trivially_copyable_v<MsgGateUpSlabs>);

struct RmsNormBf16Slabs {
  const uint16_t* in_bf16[3];
  const float* weight[3];
  uint16_t* out_bf16[3];
  float* out_f32[3];
};
static_assert(std::is_trivially_copyable_v<RmsNormBf16Slabs>);

struct MsgGateDownSlabs {
  const float* h_cur[3];
  const float* h_msg[3];
  const uint16_t* w_down[3];
  float* inv_in[3];
  float* z_out[3];
};
static_assert(std::is_trivially_copyable_v<MsgGateDownSlabs>);

struct MsgGateApplySlabs {
  const float* h_cur[3];
  const float* h_msg[3];
  const float* z_in[3];
  const uint16_t* w_forget[3];
  const uint16_t* w_gain[3];
  float* out[3];
};
static_assert(std::is_trivially_copyable_v<MsgGateApplySlabs>);

struct RmsNormSlabs {
  const float* in[3];
  const float* weight[3];
  float* out[3];
  uint16_t* out_bf16[3];
};
static_assert(std::is_trivially_copyable_v<RmsNormSlabs>);

}  // namespace engine_hip_kernels

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
namespace engine_hip_kernels {

__device__ __forceinline__ float eng_bf16_to_f32(uint16_t b) noexcept {
  return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t eng_f32_to_bf16(float f) noexcept {
  const uint32_t bits = __float_as_uint(f);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
  }
  const uint32_t bias = 0x7fffu + ((bits >> 16u) & 1u);
  return static_cast<uint16_t>((bits + bias) >> 16u);
}

__global__ void __launch_bounds__(256) k_engine_embed_lookup_bf16(
    const uint16_t* __restrict__ embd_bf16,
    const int32_t* __restrict__ tokens,
    float* __restrict__ out,
    int32_t M,
    int32_t D) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (m >= M || d >= D) return;
  const int32_t tok = tokens[m];
  out[static_cast<size_t>(m) * static_cast<size_t>(D) + d] =
      eng_bf16_to_f32(embd_bf16[static_cast<size_t>(tok) * static_cast<size_t>(D) + d]);
}

__global__ void __launch_bounds__(256) k_engine_embed_lookup_q8_0(
    const uint8_t* __restrict__ embd_q8,
    const int32_t* __restrict__ tokens,
    float* __restrict__ out,
    int32_t M,
    int32_t D) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (m >= M || d >= D) return;
  const int32_t tok = tokens[m];
  const size_t row_bytes = (static_cast<size_t>(D) / quant::kQ8_0BlockElems) * quant::kQ8_0BlockBytes;
  const uint8_t* blk =
      embd_q8 + static_cast<size_t>(tok) * row_bytes +
      static_cast<size_t>(d >> 5) * quant::kQ8_0BlockBytes;
  const uint16_t dbits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8u);
  const float scale = __half2float(*reinterpret_cast<const __half*>(&dbits));
  const int8_t q = static_cast<int8_t>(blk[2 + (d & 31)]);
  out[static_cast<size_t>(m) * static_cast<size_t>(D) + d] = scale * static_cast<float>(q);
}

__global__ void __launch_bounds__(256) k_engine_f32_to_bf16(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    size_t n) {
  if ((n & 3u) == 0u) {
    const size_t i4 = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (i4 < (n >> 2u)) {
      const float4 v = reinterpret_cast<const float4*>(src)[i4];
      reinterpret_cast<uint2*>(dst)[i4] = make_uint2(
          static_cast<uint32_t>(eng_f32_to_bf16(v.x)) |
              (static_cast<uint32_t>(eng_f32_to_bf16(v.y)) << 16u),
          static_cast<uint32_t>(eng_f32_to_bf16(v.z)) |
              (static_cast<uint32_t>(eng_f32_to_bf16(v.w)) << 16u));
    }
    return;
  }
  const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (i < n) dst[i] = eng_f32_to_bf16(src[i]);
}

__global__ void __launch_bounds__(256) k_engine_copy_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    size_t n) {
  if ((n & 3u) == 0u &&
      ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
    const size_t i4 = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (i4 < (n >> 2u)) {
      reinterpret_cast<float4*>(dst)[i4] = reinterpret_cast<const float4*>(src)[i4];
    }
    return;
  }
  const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (i < n) dst[i] = src[i];
}

__global__ void __launch_bounds__(256) k_engine_copy_u16(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    size_t n) {
  if ((n & 7u) == 0u &&
      ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
    const size_t i8 = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (i8 < (n >> 3u)) {
      reinterpret_cast<uint4*>(dst)[i8] = reinterpret_cast<const uint4*>(src)[i8];
    }
    return;
  }
  const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (i < n) dst[i] = src[i];
}

__global__ void __launch_bounds__(256) k_engine_zero_f32(
    float* __restrict__ dst,
    size_t n) {
  if ((n & 3u) == 0u && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
    const size_t i4 = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (i4 < (n >> 2u)) {
      reinterpret_cast<float4*>(dst)[i4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    return;
  }
  const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (i < n) dst[i] = 0.0f;
}

__global__ void __launch_bounds__(256) k_engine_splitk_reduce4_f32(
    const float* __restrict__ part,
    float* __restrict__ dst,
    int32_t n_elems) {
  const int32_t n4 = n_elems >> 2;
  const int32_t i4 = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (i4 < n4) {
    const float4* p4 = reinterpret_cast<const float4*>(part);
    const float4 a = p4[i4];
    const float4 b = p4[n4 + i4];
    const float4 c = p4[2 * n4 + i4];
    const float4 d = p4[3 * n4 + i4];
    reinterpret_cast<float4*>(dst)[i4] =
        make_float4(a.x + b.x + c.x + d.x, a.y + b.y + c.y + d.y,
                    a.z + b.z + c.z + d.z, a.w + b.w + c.w + d.w);
  }
}

__global__ void __launch_bounds__(256) k_engine_vec_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (i < n) dst[i] += src[i];
}

__global__ void __launch_bounds__(256) k_engine_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (i < n) {
    const float g = gate[i];
    out[i] = (g / (1.0f + __expf(-g))) * up[i];
  }
}

__device__ __forceinline__ float eng_warp_sum32(float v) noexcept {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
  return v;
}

__global__ void __launch_bounds__(256) k_engine_unit_rmsnorm_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  __shared__ float smem[8];
  const float* xr = src + static_cast<size_t>(m) * static_cast<size_t>(D);
  float* yr = dst + static_cast<size_t>(m) * static_cast<size_t>(D);
  float ss = 0.0f;
  if ((D & 3) == 0 && D <= 3072) {
    const int32_t d4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    float4 cv[3];
#pragma unroll
    for (int32_t k = 0; k < 3; ++k) {
      const int32_t j = tid + k * 256;
      if (j < d4) {
        const float4 v = x4[j];
        cv[k] = v;
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
      }
    }
    ss = eng_warp_sum32(ss);
    if ((tid & 31) == 0) smem[tid >> 5] = ss;
    __syncthreads();
    float tot = (tid < 8) ? smem[tid] : 0.0f;
    tot = eng_warp_sum32(tot);
    if (tid == 0) smem[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    __syncthreads();
    const float inv = smem[0];
    float4* y4 = reinterpret_cast<float4*>(yr);
#pragma unroll
    for (int32_t k = 0; k < 3; ++k) {
      const int32_t j = tid + k * 256;
      if (j < d4) {
        const float4 v = cv[k];
        y4[j] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
      }
    }
    return;
  }
  if ((D & 3) == 0) {
    const int32_t d4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d4; j += 256) {
      const float4 v = x4[j];
      ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
  } else {
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < D; j += 256) {
      const float v = xr[j];
      ss += v * v;
    }
  }
  ss = eng_warp_sum32(ss);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
  __syncthreads();
  float tot = 0.0f;
  if (threadIdx.x < 8) tot = smem[threadIdx.x];
  tot = eng_warp_sum32(tot);
  if (threadIdx.x == 0) smem[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = smem[0];
  if ((D & 3) == 0) {
    const int32_t d4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    float4* y4 = reinterpret_cast<float4*>(yr);
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d4; j += 256) {
      const float4 v = x4[j];
      y4[j] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
  } else {
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < D; j += 256) {
      yr[j] = xr[j] * inv;
    }
  }
}

__global__ void __launch_bounds__(256) k_engine_unit_rmsnorm_bf16(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || (D & 3) != 0 || D > 3072) return;
  __shared__ float smem[8];
  const float* xr = src + static_cast<size_t>(m) * static_cast<size_t>(D);
  uint2* ybf2 = reinterpret_cast<uint2*>(dst + static_cast<size_t>(m) * static_cast<size_t>(D));
  const int32_t d4 = D >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(xr);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  float4 cv[3];
  float ss = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      const float4 v = x4[j];
      cv[k] = v;
      ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
  }
  ss = eng_warp_sum32(ss);
  if ((tid & 31) == 0) smem[tid >> 5] = ss;
  __syncthreads();
  float tot = (tid < 8) ? smem[tid] : 0.0f;
  tot = eng_warp_sum32(tot);
  if (tid == 0) smem[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = smem[0];
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      const float4 v = cv[k];
      ybf2[j] = make_uint2(
          static_cast<uint32_t>(eng_f32_to_bf16(v.x * inv)) |
              (static_cast<uint32_t>(eng_f32_to_bf16(v.y * inv)) << 16u),
          static_cast<uint32_t>(eng_f32_to_bf16(v.z * inv)) |
              (static_cast<uint32_t>(eng_f32_to_bf16(v.w * inv)) << 16u));
    }
  }
}

__device__ __forceinline__ void eng_lds_wg_barrier() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
  __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
  __syncthreads();
#endif
}

// Block-AttnRes depth mix over unit-RMSNormed source blocks (scale = 1/sqrt(D)).
// Compile-time NQ (1, 3, or 4) keeps all accumulators in registers (0 scratch spill!)
// and reads each source ONCE per pass (eliminates 3x-4x redundant UMA reads on Global & Looped!).
// Grid: (M), Block: 256. Output layout: [NQ, M, D].
template <int32_t NQ>
__global__ void __launch_bounds__(256) k_engine_attnres_depth_mix_f32(
    EnginePtrs8 sources,
    int32_t n_src,
    const float* __restrict__ queries,  // [NQ, D]
    float* __restrict__ out,            // [NQ, M, D]
    int32_t M,
    int32_t D) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || n_src <= 0) return;
  __shared__ float smem[NQ][8];
  __shared__ float logits[NQ][8];
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float scale = rsqrtf(static_cast<float>(D));
  const bool vec4 = ((D & 3) == 0);
  const int32_t d4 = D >> 2;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  for (int32_t s = 0; s < n_src; ++s) {
    const float* xs = sources.p[s] + row_off;
    float dot[NQ];
#pragma unroll
    for (int32_t qi = 0; qi < NQ; ++qi) dot[qi] = 0.0f;
    if (vec4) {
      const float4* xs4 = reinterpret_cast<const float4*>(xs);
      for (int32_t j = tid; j < d4; j += 256) {
        const float4 a = xs4[j];
#pragma unroll
        for (int32_t qi = 0; qi < NQ; ++qi) {
          const float4 b = reinterpret_cast<const float4*>(
              queries + static_cast<size_t>(qi) * static_cast<size_t>(D))[j];
          dot[qi] = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, dot[qi]))));
        }
      }
    } else {
      for (int32_t j = tid; j < D; j += 256) {
        const float a = xs[j];
#pragma unroll
        for (int32_t qi = 0; qi < NQ; ++qi) {
          dot[qi] += a * queries[static_cast<size_t>(qi) * static_cast<size_t>(D) + j];
        }
      }
    }
#pragma unroll
    for (int32_t qi = 0; qi < NQ; ++qi) {
      const float wd = eng_warp_sum32(dot[qi]);
      if (lane == 0) smem[qi][wave] = wd;
    }
    __syncthreads();
    if (wave == 0) {
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        float tot = (lane < 8) ? smem[qi][lane] : 0.0f;
        tot = eng_warp_sum32(tot);
        if (lane == 0) logits[qi][s] = tot * scale;
      }
    }
    __syncthreads();
  }
  if (tid < NQ) {
    float mx = logits[tid][0];
    for (int32_t s = 1; s < n_src; ++s) mx = fmaxf(mx, logits[tid][s]);
    float sum = 0.0f;
    for (int32_t s = 0; s < n_src; ++s) {
      logits[tid][s] = __expf(logits[tid][s] - mx);
      sum += logits[tid][s];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int32_t s = 0; s < n_src; ++s) logits[tid][s] *= inv;
  }
  __syncthreads();
  if (vec4) {
    for (int32_t j = tid; j < d4; j += 256) {
      float4 acc[NQ];
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) acc[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int32_t s = 0; s < n_src; ++s) {
        const float4 v = reinterpret_cast<const float4*>(sources.p[s] + row_off)[j];
#pragma unroll
        for (int32_t qi = 0; qi < NQ; ++qi) {
          const float w = logits[qi][s];
          acc[qi].x = fmaf(w, v.x, acc[qi].x);
          acc[qi].y = fmaf(w, v.y, acc[qi].y);
          acc[qi].z = fmaf(w, v.z, acc[qi].z);
          acc[qi].w = fmaf(w, v.w, acc[qi].w);
        }
      }
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        float* y = out + (static_cast<size_t>(qi) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                             static_cast<size_t>(D);
        reinterpret_cast<float4*>(y)[j] = acc[qi];
      }
    }
  } else {
    for (int32_t j = tid; j < D; j += 256) {
      float acc[NQ];
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) acc[qi] = 0.0f;
      for (int32_t s = 0; s < n_src; ++s) {
        const float v = sources.p[s][row_off + j];
#pragma unroll
        for (int32_t qi = 0; qi < NQ; ++qi) acc[qi] += logits[qi][s] * v;
      }
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        float* y = out + (static_cast<size_t>(qi) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                             static_cast<size_t>(D);
        y[j] = acc[qi];
      }
    }
  }
}

template <int32_t NQ>
__global__ void __launch_bounds__(256) k_engine_attnres_depth_mix_bf16(
    EnginePtrs8 sources,
    int32_t n_src,
    const float* __restrict__ queries,
    float* __restrict__ out,
    int32_t M,
    int32_t D,
    bool out_bf16 = false) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || n_src <= 0 || (D & 3) != 0) return;
  __shared__ float smem[NQ][8];
  __shared__ float logits[NQ][8];
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float scale = rsqrtf(static_cast<float>(D));
  const int32_t d4 = D >> 2;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  for (int32_t s = 0; s < n_src; ++s) {
    const uint2* xs2 = reinterpret_cast<const uint2*>(
        reinterpret_cast<const uint16_t*>(sources.p[s]) + row_off);
    float dot[NQ];
#pragma unroll
    for (int32_t qi = 0; qi < NQ; ++qi) dot[qi] = 0.0f;
    for (int32_t j = tid; j < d4; j += 256) {
      const uint2 u = xs2[j];
      const float ax = eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
      const float ay = eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
      const float az = eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
      const float aw = eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        const float4 b = reinterpret_cast<const float4*>(
            queries + static_cast<size_t>(qi) * static_cast<size_t>(D))[j];
        dot[qi] = fmaf(ax, b.x, fmaf(ay, b.y, fmaf(az, b.z, fmaf(aw, b.w, dot[qi]))));
      }
    }
#pragma unroll
    for (int32_t qi = 0; qi < NQ; ++qi) {
      const float wd = eng_warp_sum32(dot[qi]);
      if (lane == 0) smem[qi][wave] = wd;
    }
    __syncthreads();
    if (wave == 0) {
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        float tot = eng_warp_sum32((lane < 8) ? smem[qi][lane] : 0.0f);
        if (lane == 0) logits[qi][s] = tot * scale;
      }
    }
    __syncthreads();
  }
  if (tid < NQ) {
    float mx = logits[tid][0];
    for (int32_t s = 1; s < n_src; ++s) mx = fmaxf(mx, logits[tid][s]);
    float sum = 0.0f;
    for (int32_t s = 0; s < n_src; ++s) {
      logits[tid][s] = __expf(logits[tid][s] - mx);
      sum += logits[tid][s];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int32_t s = 0; s < n_src; ++s) logits[tid][s] *= inv;
  }
  __syncthreads();
  for (int32_t j = tid; j < d4; j += 256) {
    float4 acc[NQ];
#pragma unroll
    for (int32_t qi = 0; qi < NQ; ++qi) acc[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int32_t s = 0; s < n_src; ++s) {
      const uint2 u = reinterpret_cast<const uint2*>(
          reinterpret_cast<const uint16_t*>(sources.p[s]) + row_off)[j];
      const float vx = eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
      const float vy = eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
      const float vz = eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
      const float vw = eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        const float w = logits[qi][s];
        acc[qi].x = fmaf(w, vx, acc[qi].x);
        acc[qi].y = fmaf(w, vy, acc[qi].y);
        acc[qi].z = fmaf(w, vz, acc[qi].z);
        acc[qi].w = fmaf(w, vw, acc[qi].w);
      }
    }
#pragma unroll
    for (int32_t qi = 0; qi < NQ; ++qi) {
      if (out_bf16) {
        uint16_t* ybf = reinterpret_cast<uint16_t*>(out) +
                        (static_cast<size_t>(qi) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                            static_cast<size_t>(D);
        reinterpret_cast<uint2*>(ybf)[j] = make_uint2(
            static_cast<uint32_t>(eng_f32_to_bf16(acc[qi].x)) |
                (static_cast<uint32_t>(eng_f32_to_bf16(acc[qi].y)) << 16u),
            static_cast<uint32_t>(eng_f32_to_bf16(acc[qi].z)) |
                (static_cast<uint32_t>(eng_f32_to_bf16(acc[qi].w)) << 16u));
      } else {
        float* y = out + (static_cast<size_t>(qi) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                             static_cast<size_t>(D);
        reinterpret_cast<float4*>(y)[j] = acc[qi];
      }
    }
  }
}

// Fused unit-RMSNorm(cur_hidden) + Block-AttnRes depth mix (NQ = 1 or 3).
// Eliminates k_engine_unit_rmsnorm_f32 + d_normed_cur DRAM roundtrip!
// Requires (D & 3) == 0 && D <= 3072.
template <int32_t NQ>
__global__ void __launch_bounds__(256) k_engine_attnres_depth_mix_cur_f32(
    EnginePtrs8 completed_blocks,
    int32_t n_blocks,
    const float* __restrict__ cur_hidden,  // [M, D]
    const float* __restrict__ queries,     // [NQ, D]
    float* __restrict__ out,               // [NQ, M, D]
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || n_blocks <= 0 || n_blocks > 7) return;
  __shared__ float smem[7][NQ][8];
  __shared__ float smem_ss[8];
  __shared__ float logits[NQ][8];
  __shared__ float s_cur_inv;
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float scale = rsqrtf(static_cast<float>(D));
  const int32_t d4 = D >> 2;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  // 1. Load cur_hidden & queries ONCE into registers -> compute unit-RMSNorm inv & dot(cur, queries).
  const float4* cur4 = reinterpret_cast<const float4*>(cur_hidden + row_off);
  float4 h_reg[3];
  float4 q_reg[NQ][3];
  float cur_ss = 0.0f;
  float cur_dot[NQ];
#pragma unroll
  for (int32_t qi = 0; qi < NQ; ++qi) cur_dot[qi] = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      const float4 a = cur4[j];
      h_reg[k] = a;
      cur_ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, cur_ss))));
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        const float4 b = reinterpret_cast<const float4*>(
            queries + static_cast<size_t>(qi) * static_cast<size_t>(D))[j];
        q_reg[qi][k] = b;
        cur_dot[qi] = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, cur_dot[qi]))));
      }
    }
  }
  cur_ss = eng_warp_sum32(cur_ss);
  if (lane == 0) smem_ss[wave] = cur_ss;
#pragma unroll
  for (int32_t qi = 0; qi < NQ; ++qi) {
    const float wd = eng_warp_sum32(cur_dot[qi]);
    if (lane == 0) smem[0][qi][wave] = wd;
  }
  __syncthreads();
  if (wave == 0) {
    float tot_ss = eng_warp_sum32((lane < 8) ? smem_ss[lane] : 0.0f);
    if (lane == 0) s_cur_inv = rsqrtf(tot_ss / static_cast<float>(D) + eps);
  } else if (wave <= NQ) {
    const int32_t qi = wave - 1;
    // Wait until s_cur_inv is ready below; reduce cur_dot first.
    (void)qi;
  }
  __syncthreads();
  const float cur_inv = s_cur_inv;

  // 2. Dot products for completed blocks 0..n_blocks-1 using register-cached q_reg, SINGLE barrier!
  if (wave < NQ) {
    float tot = eng_warp_sum32((lane < 8) ? smem[0][wave][lane] : 0.0f);
    if (lane == 0) logits[wave][n_blocks] = tot * cur_inv * scale;
  }
  __syncthreads();
  for (int32_t s = 0; s < n_blocks; ++s) {
    const float4* xs4 = reinterpret_cast<const float4*>(completed_blocks.p[s] + row_off);
    float dot[NQ];
#pragma unroll
    for (int32_t qi = 0; qi < NQ; ++qi) dot[qi] = 0.0f;
#pragma unroll
    for (int32_t k = 0; k < 3; ++k) {
      const int32_t j = tid + k * 256;
      if (j < d4) {
        const float4 a = xs4[j];
#pragma unroll
        for (int32_t qi = 0; qi < NQ; ++qi) {
          const float4 b = q_reg[qi][k];
          dot[qi] = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, dot[qi]))));
        }
      }
    }
#pragma unroll
    for (int32_t qi = 0; qi < NQ; ++qi) {
      const float wd = eng_warp_sum32(dot[qi]);
      if (lane == 0) smem[s][qi][wave] = wd;
    }
  }
  __syncthreads();
  if (wave < NQ) {
    for (int32_t s = 0; s < n_blocks; ++s) {
      float tot = eng_warp_sum32((lane < 8) ? smem[s][wave][lane] : 0.0f);
      if (lane == 0) logits[wave][s] = tot * scale;
    }
  }
  __syncthreads();

  // 3. Softmax across n_blocks + 1 sources.
  const int32_t n_src = n_blocks + 1;
  if (tid < NQ) {
    float mx = logits[tid][0];
    for (int32_t s = 1; s < n_src; ++s) mx = fmaxf(mx, logits[tid][s]);
    float sum = 0.0f;
    for (int32_t s = 0; s < n_src; ++s) {
      logits[tid][s] = __expf(logits[tid][s] - mx);
      sum += logits[tid][s];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int32_t s = 0; s < n_src; ++s) logits[tid][s] *= inv;
  }
  __syncthreads();

  // 4. Weighted sum using register-cached h_reg + completed_blocks.
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      float4 acc[NQ];
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        const float wc = logits[qi][n_blocks] * cur_inv;
        acc[qi] = make_float4(h_reg[k].x * wc, h_reg[k].y * wc,
                              h_reg[k].z * wc, h_reg[k].w * wc);
      }
      for (int32_t s = 0; s < n_blocks; ++s) {
        const float4 v = reinterpret_cast<const float4*>(completed_blocks.p[s] + row_off)[j];
#pragma unroll
        for (int32_t qi = 0; qi < NQ; ++qi) {
          const float w = logits[qi][s];
          acc[qi].x = fmaf(w, v.x, acc[qi].x);
          acc[qi].y = fmaf(w, v.y, acc[qi].y);
          acc[qi].z = fmaf(w, v.z, acc[qi].z);
          acc[qi].w = fmaf(w, v.w, acc[qi].w);
        }
      }
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        float* y = out + (static_cast<size_t>(qi) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                             static_cast<size_t>(D);
        reinterpret_cast<float4*>(y)[j] = acc[qi];
      }
    }
  }
}

template <int32_t NQ>
__global__ void __launch_bounds__(256) k_engine_attnres_depth_mix_cur_bf16(
    EnginePtrs8 completed_blocks,
    int32_t n_blocks,
    const float* __restrict__ cur_hidden,
    const float* __restrict__ queries,
    float* __restrict__ out,
    int32_t M,
    int32_t D,
    float eps,
    bool out_bf16 = false,
    const int32_t* __restrict__ gather_rows = nullptr) {
  const int32_t m = gather_rows ? gather_rows[static_cast<int32_t>(blockIdx.x)]
                                : static_cast<int32_t>(blockIdx.x);
  if (m < 0 || m >= M || n_blocks <= 0 || n_blocks > 7 || (D & 3) != 0 || D > 3072) return;
  __shared__ float smem[7][NQ][8];
  __shared__ float smem_ss[8];
  __shared__ float logits[NQ][8];
  __shared__ float s_cur_inv;
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float scale = rsqrtf(static_cast<float>(D));
  const int32_t d4 = D >> 2;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  const float4* cur4 = reinterpret_cast<const float4*>(cur_hidden + row_off);
  float4 h_reg[3];
  float4 q_reg[NQ][3];
  float cur_ss = 0.0f;
  float cur_dot[NQ];
#pragma unroll
  for (int32_t qi = 0; qi < NQ; ++qi) cur_dot[qi] = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      const float4 a = cur4[j];
      h_reg[k] = a;
      cur_ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, cur_ss))));
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        const float4 b = reinterpret_cast<const float4*>(
            queries + static_cast<size_t>(qi) * static_cast<size_t>(D))[j];
        q_reg[qi][k] = b;
        cur_dot[qi] = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, cur_dot[qi]))));
      }
    }
  }
  cur_ss = eng_warp_sum32(cur_ss);
  if (lane == 0) smem_ss[wave] = cur_ss;
#pragma unroll
  for (int32_t qi = 0; qi < NQ; ++qi) {
    const float wd = eng_warp_sum32(cur_dot[qi]);
    if (lane == 0) smem[0][qi][wave] = wd;
  }
  __syncthreads();
  if (wave == 0) {
    float tot_ss = eng_warp_sum32((lane < 8) ? smem_ss[lane] : 0.0f);
    if (lane == 0) s_cur_inv = rsqrtf(tot_ss / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float cur_inv = s_cur_inv;

  if (wave < NQ) {
    float tot = eng_warp_sum32((lane < 8) ? smem[0][wave][lane] : 0.0f);
    if (lane == 0) logits[wave][n_blocks] = tot * cur_inv * scale;
  }
  __syncthreads();
  for (int32_t s = 0; s < n_blocks; ++s) {
    const uint2* xs2 = reinterpret_cast<const uint2*>(
        reinterpret_cast<const uint16_t*>(completed_blocks.p[s]) + row_off);
    float dot[NQ];
#pragma unroll
    for (int32_t qi = 0; qi < NQ; ++qi) dot[qi] = 0.0f;
#pragma unroll
    for (int32_t k = 0; k < 3; ++k) {
      const int32_t j = tid + k * 256;
      if (j < d4) {
        const uint2 u = xs2[j];
        const float ax = eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
        const float ay = eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
        const float az = eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
        const float aw = eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
#pragma unroll
        for (int32_t qi = 0; qi < NQ; ++qi) {
          const float4 b = q_reg[qi][k];
          dot[qi] = fmaf(ax, b.x, fmaf(ay, b.y, fmaf(az, b.z, fmaf(aw, b.w, dot[qi]))));
        }
      }
    }
#pragma unroll
    for (int32_t qi = 0; qi < NQ; ++qi) {
      const float wd = eng_warp_sum32(dot[qi]);
      if (lane == 0) smem[s][qi][wave] = wd;
    }
  }
  __syncthreads();
  if (wave < NQ) {
    for (int32_t s = 0; s < n_blocks; ++s) {
      float tot = eng_warp_sum32((lane < 8) ? smem[s][wave][lane] : 0.0f);
      if (lane == 0) logits[wave][s] = tot * scale;
    }
  }
  __syncthreads();

  const int32_t n_src = n_blocks + 1;
  if (tid < NQ) {
    float mx = logits[tid][0];
    for (int32_t s = 1; s < n_src; ++s) mx = fmaxf(mx, logits[tid][s]);
    float sum = 0.0f;
    for (int32_t s = 0; s < n_src; ++s) {
      logits[tid][s] = __expf(logits[tid][s] - mx);
      sum += logits[tid][s];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int32_t s = 0; s < n_src; ++s) logits[tid][s] *= inv;
  }
  __syncthreads();

#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      float4 acc[NQ];
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        const float wc = logits[qi][n_blocks] * cur_inv;
        acc[qi] = make_float4(h_reg[k].x * wc, h_reg[k].y * wc,
                              h_reg[k].z * wc, h_reg[k].w * wc);
      }
      for (int32_t s = 0; s < n_blocks; ++s) {
        const uint2 u = reinterpret_cast<const uint2*>(
            reinterpret_cast<const uint16_t*>(completed_blocks.p[s]) + row_off)[j];
        const float vx = eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
        const float vy = eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
        const float vz = eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
        const float vw = eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
#pragma unroll
        for (int32_t qi = 0; qi < NQ; ++qi) {
          const float w = logits[qi][s];
          acc[qi].x = fmaf(w, vx, acc[qi].x);
          acc[qi].y = fmaf(w, vy, acc[qi].y);
          acc[qi].z = fmaf(w, vz, acc[qi].z);
          acc[qi].w = fmaf(w, vw, acc[qi].w);
        }
      }
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        if (out_bf16) {
          uint16_t* ybf = reinterpret_cast<uint16_t*>(out) +
                          (static_cast<size_t>(qi) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                              static_cast<size_t>(D);
          reinterpret_cast<uint2*>(ybf)[j] = make_uint2(
              static_cast<uint32_t>(eng_f32_to_bf16(acc[qi].x)) |
                  (static_cast<uint32_t>(eng_f32_to_bf16(acc[qi].y)) << 16u),
              static_cast<uint32_t>(eng_f32_to_bf16(acc[qi].z)) |
                  (static_cast<uint32_t>(eng_f32_to_bf16(acc[qi].w)) << 16u));
        } else {
          float* y = out + (static_cast<size_t>(qi) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                               static_cast<size_t>(D);
          reinterpret_cast<float4*>(y)[j] = acc[qi];
        }
      }
    }
  }
}

template <int32_t NQ>
__global__ void __launch_bounds__(256) k_engine_attnres_depth_mix_cur_bf16_lds(
    EnginePtrs8 completed_blocks,
    int32_t n_blocks,
    const float* __restrict__ cur_hidden,
    const float* __restrict__ queries,
    float* __restrict__ out,
    int32_t M,
    int32_t D,
    float eps,
    bool out_bf16 = false,
    const int32_t* __restrict__ gather_rows = nullptr) {
  const int32_t m = gather_rows ? gather_rows[static_cast<int32_t>(blockIdx.x)]
                                : static_cast<int32_t>(blockIdx.x);
  if (m < 0 || m >= M || n_blocks <= 0 || n_blocks > 7 || (D & 7) != 0 || D > 2304) return;
  __shared__ float smem_w[8][NQ][8];
  __shared__ float smem_ss[8];
  __shared__ float logits[NQ][8];
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float scale = rsqrtf(static_cast<float>(D));
  const int32_t d4 = D >> 2;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  const float4* cur4 = reinterpret_cast<const float4*>(cur_hidden + row_off);
  float4 h_reg[3];
  float4 q_reg[NQ][3];
  uint2 b_reg[7][3];
  float cur_ss = 0.0f;
  float cur_dot[NQ];
#pragma unroll
  for (int32_t qi = 0; qi < NQ; ++qi) cur_dot[qi] = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      const float4 a = cur4[j];
      h_reg[k] = a;
      cur_ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, cur_ss))));
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        const float4 b = reinterpret_cast<const float4*>(
            queries + static_cast<size_t>(qi) * static_cast<size_t>(D))[j];
        q_reg[qi][k] = b;
        cur_dot[qi] = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, cur_dot[qi]))));
      }
    }
  }
  cur_ss = eng_warp_sum32(cur_ss);
  if (lane == 0) smem_ss[wave] = cur_ss;
#pragma unroll
  for (int32_t qi = 0; qi < NQ; ++qi) {
    const float wd = eng_warp_sum32(cur_dot[qi]);
    if (lane == 0) smem_w[7][qi][wave] = wd;
  }

#pragma unroll
  for (int32_t s = 0; s < 7; ++s) {
    if (s < n_blocks) {
      const uint2* xs2 = reinterpret_cast<const uint2*>(
          reinterpret_cast<const uint16_t*>(completed_blocks.p[s]) + row_off);
      float dot[NQ];
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) dot[qi] = 0.0f;
#pragma unroll
      for (int32_t k = 0; k < 3; ++k) {
        const int32_t j = tid + k * 256;
        if (j < d4) {
          const uint2 u = xs2[j];
          b_reg[s][k] = u;
          const float ax = eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
          const float ay = eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
          const float az = eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
          const float aw = eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
#pragma unroll
          for (int32_t qi = 0; qi < NQ; ++qi) {
            const float4 b = q_reg[qi][k];
            dot[qi] = fmaf(ax, b.x, fmaf(ay, b.y, fmaf(az, b.z, fmaf(aw, b.w, dot[qi]))));
          }
        }
      }
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        const float wd = eng_warp_sum32(dot[qi]);
        if (lane == 0) smem_w[s][qi][wave] = wd;
      }
    }
  }
  eng_lds_wg_barrier();

  const float tot_ss = eng_warp_sum32((lane < 8) ? smem_ss[lane] : 0.0f);
  const float cur_inv = rsqrtf(tot_ss / static_cast<float>(D) + eps);
  if (wave < NQ) {
    for (int32_t s = 0; s < n_blocks; ++s) {
      const float tot = eng_warp_sum32((lane < 8) ? smem_w[s][wave][lane] : 0.0f);
      if (lane == 0) logits[wave][s] = tot * scale;
    }
    const float tot_c = eng_warp_sum32((lane < 8) ? smem_w[7][wave][lane] : 0.0f);
    if (lane == 0) {
      logits[wave][n_blocks] = tot_c * cur_inv * scale;
      const int32_t n_src = n_blocks + 1;
      float mx = logits[wave][0];
      for (int32_t s = 1; s < n_src; ++s) mx = fmaxf(mx, logits[wave][s]);
      float sum = 0.0f;
      for (int32_t s = 0; s < n_src; ++s) {
        logits[wave][s] = __expf(logits[wave][s] - mx);
        sum += logits[wave][s];
      }
      const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
      for (int32_t s = 0; s < n_src; ++s) logits[wave][s] *= inv;
    }
  }
  eng_lds_wg_barrier();

#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      float4 acc[NQ];
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        const float wc = logits[qi][n_blocks] * cur_inv;
        acc[qi] = make_float4(h_reg[k].x * wc, h_reg[k].y * wc,
                              h_reg[k].z * wc, h_reg[k].w * wc);
      }
#pragma unroll
      for (int32_t s = 0; s < 7; ++s) {
        if (s < n_blocks) {
          const uint2 u = b_reg[s][k];
          const float vx = eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
          const float vy = eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
          const float vz = eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
          const float vw = eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
#pragma unroll
          for (int32_t qi = 0; qi < NQ; ++qi) {
            const float w = logits[qi][s];
            acc[qi].x = fmaf(w, vx, acc[qi].x);
            acc[qi].y = fmaf(w, vy, acc[qi].y);
            acc[qi].z = fmaf(w, vz, acc[qi].z);
            acc[qi].w = fmaf(w, vw, acc[qi].w);
          }
        }
      }
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        if (out_bf16) {
          uint16_t* ybf = reinterpret_cast<uint16_t*>(out) +
                          (static_cast<size_t>(qi) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                              static_cast<size_t>(D);
          reinterpret_cast<uint2*>(ybf)[j] = make_uint2(
              static_cast<uint32_t>(eng_f32_to_bf16(acc[qi].x)) |
                  (static_cast<uint32_t>(eng_f32_to_bf16(acc[qi].y)) << 16u),
              static_cast<uint32_t>(eng_f32_to_bf16(acc[qi].z)) |
                  (static_cast<uint32_t>(eng_f32_to_bf16(acc[qi].w)) << 16u));
        } else {
          float* y = out + (static_cast<size_t>(qi) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                               static_cast<size_t>(D);
          reinterpret_cast<float4*>(y)[j] = acc[qi];
        }
      }
    }
  }
}

// Fused unit-RMSNorm(cur_hidden) + Block-AttnRes(NQ=1) + weighted RMSNorm -> out_bf16 / out_f32!
// Eliminates BOTH d_normed_cur (151 MB) and d_ar_out (151 MB) DRAM roundtrips per call!
// Requires (D & 3) == 0 && D <= 3072 (<= 3 float4 per thread in registers, zero spill).
__global__ void __launch_bounds__(256) k_engine_attnres_rmsnorm_f32(
    EnginePtrs8 completed_blocks,
    int32_t n_blocks,
    const float* __restrict__ cur_hidden,  // [M, D] raw hidden (unit-RMSNormed in registers!)
    const float* __restrict__ query,       // [D]
    const float* __restrict__ norm_w,      // [D]
    float* __restrict__ out_f32,           // [M, D] (written when out_bf16 == nullptr)
    uint16_t* __restrict__ out_bf16,       // [M, D] optional BF16 output
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || n_blocks <= 0 || n_blocks > 7) return;
  __shared__ float smem[7][8];
  __shared__ float smem_ss[8];
  __shared__ float logits[8];
  __shared__ float s_inv;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d4 = D >> 2;
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float scale = rsqrtf(static_cast<float>(D));
  const float4* q4 = reinterpret_cast<const float4*>(query);

  // 1. Load cur_hidden & query into registers ONCE -> compute unit-RMSNorm inv + dot(normed_cur, query)!
  const float4* cur4 = reinterpret_cast<const float4*>(cur_hidden + row_off);
  float4 h_reg[3];
  float4 q_reg[3];
  float cur_ss = 0.0f;
  float cur_dot = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      const float4 a = cur4[j];
      const float4 qv = q4[j];
      h_reg[k] = a;
      q_reg[k] = qv;
      cur_ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, cur_ss))));
      cur_dot = fmaf(a.x, qv.x, fmaf(a.y, qv.y, fmaf(a.z, qv.z, fmaf(a.w, qv.w, cur_dot))));
    }
  }
  cur_ss = eng_warp_sum32(cur_ss);
  cur_dot = eng_warp_sum32(cur_dot);
  if (lane == 0) {
    smem_ss[wave] = cur_ss;
    smem[0][wave] = cur_dot;
  }
  __syncthreads();
  if (wave == 0) {
    float tot = eng_warp_sum32((lane < 8) ? smem_ss[lane] : 0.0f);
    if (lane == 0) s_inv = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float cur_inv = s_inv;
  if (wave == 0) {
    float tot = eng_warp_sum32((lane < 8) ? smem[0][lane] : 0.0f);
    if (lane == 0) logits[n_blocks] = tot * cur_inv * scale;
  }
  __syncthreads();

  // 2. Dot products for completed blocks 0..n_blocks-1 using register-cached q_reg, SINGLE barrier!
  for (int32_t s = 0; s < n_blocks; ++s) {
    const float4* xs4 = reinterpret_cast<const float4*>(completed_blocks.p[s] + row_off);
    float dot = 0.0f;
#pragma unroll
    for (int32_t k = 0; k < 3; ++k) {
      const int32_t j = tid + k * 256;
      if (j < d4) {
        const float4 a = xs4[j];
        const float4 qv = q_reg[k];
        dot = fmaf(a.x, qv.x, fmaf(a.y, qv.y, fmaf(a.z, qv.z, fmaf(a.w, qv.w, dot))));
      }
    }
    dot = eng_warp_sum32(dot);
    if (lane == 0) smem[s][wave] = dot;
  }
  __syncthreads();
  if (wave == 0) {
    for (int32_t s = 0; s < n_blocks; ++s) {
      float tot = eng_warp_sum32((lane < 8) ? smem[s][lane] : 0.0f);
      if (lane == 0) logits[s] = tot * scale;
    }
  }
  __syncthreads();

  // 3. Softmax over n_blocks + 1 sources.
  const int32_t n_src = n_blocks + 1;
  if (tid == 0) {
    float mx = logits[0];
    for (int32_t s = 1; s < n_src; ++s) mx = fmaxf(mx, logits[s]);
    float sum = 0.0f;
    for (int32_t s = 0; s < n_src; ++s) {
      logits[s] = __expf(logits[s] - mx);
      sum += logits[s];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int32_t s = 0; s < n_src; ++s) logits[s] *= inv;
  }
  __syncthreads();

  // 4. Weighted sum into registers (cur_hidden already in h_reg!) + accumulate RMSNorm sum_sq!
  const float w_cur = logits[n_blocks] * cur_inv;
  float4 acc[3];
  float rms_ss = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      float4 v = make_float4(h_reg[k].x * w_cur, h_reg[k].y * w_cur,
                             h_reg[k].z * w_cur, h_reg[k].w * w_cur);
      for (int32_t s = 0; s < n_blocks; ++s) {
        const float ws = logits[s];
        const float4 bs = reinterpret_cast<const float4*>(completed_blocks.p[s] + row_off)[j];
        v.x = fmaf(ws, bs.x, v.x);
        v.y = fmaf(ws, bs.y, v.y);
        v.z = fmaf(ws, bs.z, v.z);
        v.w = fmaf(ws, bs.w, v.w);
      }
      acc[k] = v;
      rms_ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, rms_ss))));
    }
  }
  rms_ss = eng_warp_sum32(rms_ss);
  if (lane == 0) smem_ss[wave] = rms_ss;
  __syncthreads();
  if (wave == 0) {
    float tot = eng_warp_sum32((lane < 8) ? smem_ss[lane] : 0.0f);
    if (lane == 0) s_inv = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_rms = s_inv;

  // 5. Final weighted RMSNorm store directly to out_bf16 (or out_f32)!
  const float4* nw4 = norm_w ? reinterpret_cast<const float4*>(norm_w) : nullptr;
  float4* y4 = out_f32 ? reinterpret_cast<float4*>(out_f32 + row_off) : nullptr;
  uint2* ybf2 = out_bf16 ? reinterpret_cast<uint2*>(out_bf16 + row_off) : nullptr;
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      const float4 v = acc[k];
      const float4 w = nw4 ? nw4[j] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
      const float4 res = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                     v.z * inv_rms * w.z, v.w * inv_rms * w.w);
      if (ybf2) {
        ybf2[j] = make_uint2(
            static_cast<uint32_t>(eng_f32_to_bf16(res.x)) |
                (static_cast<uint32_t>(eng_f32_to_bf16(res.y)) << 16u),
            static_cast<uint32_t>(eng_f32_to_bf16(res.z)) |
                (static_cast<uint32_t>(eng_f32_to_bf16(res.w)) << 16u));
      }
      if (y4) {
        y4[j] = res;
      }
    }
  }
}

__global__ void __launch_bounds__(256) k_engine_attnres_rmsnorm_bf16(
    EnginePtrs8 completed_blocks,
    int32_t n_blocks,
    const float* __restrict__ cur_hidden,
    const float* __restrict__ query,
    const float* __restrict__ norm_w,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_bf16,
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || n_blocks <= 0 || n_blocks > 7 || (D & 3) != 0 || D > 3072) return;
  __shared__ float smem[7][8];
  __shared__ float smem_ss[8];
  __shared__ float logits[8];
  __shared__ float s_inv;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d4 = D >> 2;
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float scale = rsqrtf(static_cast<float>(D));
  const float4* q4 = reinterpret_cast<const float4*>(query);

  const float4* cur4 = reinterpret_cast<const float4*>(cur_hidden + row_off);
  float4 h_reg[3];
  float4 q_reg[3];
  float cur_ss = 0.0f;
  float cur_dot = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      const float4 a = cur4[j];
      const float4 qv = q4[j];
      h_reg[k] = a;
      q_reg[k] = qv;
      cur_ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, cur_ss))));
      cur_dot = fmaf(a.x, qv.x, fmaf(a.y, qv.y, fmaf(a.z, qv.z, fmaf(a.w, qv.w, cur_dot))));
    }
  }
  cur_ss = eng_warp_sum32(cur_ss);
  cur_dot = eng_warp_sum32(cur_dot);
  if (lane == 0) {
    smem_ss[wave] = cur_ss;
    smem[0][wave] = cur_dot;
  }
  __syncthreads();
  if (wave == 0) {
    float tot = eng_warp_sum32((lane < 8) ? smem_ss[lane] : 0.0f);
    if (lane == 0) s_inv = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float cur_inv = s_inv;
  if (wave == 0) {
    float tot = eng_warp_sum32((lane < 8) ? smem[0][lane] : 0.0f);
    if (lane == 0) logits[n_blocks] = tot * cur_inv * scale;
  }
  __syncthreads();

  for (int32_t s = 0; s < n_blocks; ++s) {
    const uint2* xs2 = reinterpret_cast<const uint2*>(
        reinterpret_cast<const uint16_t*>(completed_blocks.p[s]) + row_off);
    float dot = 0.0f;
#pragma unroll
    for (int32_t k = 0; k < 3; ++k) {
      const int32_t j = tid + k * 256;
      if (j < d4) {
        const uint2 u = xs2[j];
        const float ax = eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
        const float ay = eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
        const float az = eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
        const float aw = eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
        const float4 qv = q_reg[k];
        dot = fmaf(ax, qv.x, fmaf(ay, qv.y, fmaf(az, qv.z, fmaf(aw, qv.w, dot))));
      }
    }
    dot = eng_warp_sum32(dot);
    if (lane == 0) smem[s][wave] = dot;
  }
  __syncthreads();
  if (wave == 0) {
    for (int32_t s = 0; s < n_blocks; ++s) {
      float tot = eng_warp_sum32((lane < 8) ? smem[s][lane] : 0.0f);
      if (lane == 0) logits[s] = tot * scale;
    }
  }
  __syncthreads();

  const int32_t n_src = n_blocks + 1;
  if (tid == 0) {
    float mx = logits[0];
    for (int32_t s = 1; s < n_src; ++s) mx = fmaxf(mx, logits[s]);
    float sum = 0.0f;
    for (int32_t s = 0; s < n_src; ++s) {
      logits[s] = __expf(logits[s] - mx);
      sum += logits[s];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int32_t s = 0; s < n_src; ++s) logits[s] *= inv;
  }
  __syncthreads();

  const float w_cur = logits[n_blocks] * cur_inv;
  float4 acc[3];
  float rms_ss = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      float4 v = make_float4(h_reg[k].x * w_cur, h_reg[k].y * w_cur,
                             h_reg[k].z * w_cur, h_reg[k].w * w_cur);
      for (int32_t s = 0; s < n_blocks; ++s) {
        const float ws = logits[s];
        const uint2 u = reinterpret_cast<const uint2*>(
            reinterpret_cast<const uint16_t*>(completed_blocks.p[s]) + row_off)[j];
        v.x = fmaf(ws, eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu)), v.x);
        v.y = fmaf(ws, eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u)), v.y);
        v.z = fmaf(ws, eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu)), v.z);
        v.w = fmaf(ws, eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u)), v.w);
      }
      acc[k] = v;
      rms_ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, rms_ss))));
    }
  }
  rms_ss = eng_warp_sum32(rms_ss);
  if (lane == 0) smem_ss[wave] = rms_ss;
  __syncthreads();
  if (wave == 0) {
    float tot = eng_warp_sum32((lane < 8) ? smem_ss[lane] : 0.0f);
    if (lane == 0) s_inv = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_rms = s_inv;

  const float4* nw4 = norm_w ? reinterpret_cast<const float4*>(norm_w) : nullptr;
  float4* y4 = out_f32 ? reinterpret_cast<float4*>(out_f32 + row_off) : nullptr;
  uint2* ybf2 = out_bf16 ? reinterpret_cast<uint2*>(out_bf16 + row_off) : nullptr;
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      const float4 v = acc[k];
      const float4 w = nw4 ? nw4[j] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
      const float4 res = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                     v.z * inv_rms * w.z, v.w * inv_rms * w.w);
      if (ybf2) {
        ybf2[j] = make_uint2(
            static_cast<uint32_t>(eng_f32_to_bf16(res.x)) |
                (static_cast<uint32_t>(eng_f32_to_bf16(res.y)) << 16u),
            static_cast<uint32_t>(eng_f32_to_bf16(res.z)) |
                (static_cast<uint32_t>(eng_f32_to_bf16(res.w)) << 16u));
      }
      if (y4) {
        y4[j] = res;
      }
    }
  }
}

// Rank-64 Inkling-2-Mini MessageGate controller:
//   s = concat(unit_rmsnorm(h), unit_rmsnorm(msg))
//   z = w_down @ s (rank=64)
//   f = tanh(w_forget @ z), g = tanh(w_gain @ z)
//   out = (1 - f) * h + g * msg
__global__ void __launch_bounds__(256) k_engine_message_gate_rank64_f32(
    const float* __restrict__ h_cur,
    const float* __restrict__ h_msg,
    const float* __restrict__ w_down,    // [rank, 2*D]
    const float* __restrict__ w_forget,  // [D, rank]
    const float* __restrict__ w_gain,    // [D, rank]
    float* __restrict__ out,
    int32_t M,
    int32_t D,
    int32_t rank,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  __shared__ float smem[8];
  __shared__ float inv_h;
  __shared__ float inv_m;
  __shared__ float z_buf[64];

  const float* hc = h_cur + static_cast<size_t>(m) * static_cast<size_t>(D);
  const float* hm = h_msg + static_cast<size_t>(m) * static_cast<size_t>(D);
  float* yr = out + static_cast<size_t>(m) * static_cast<size_t>(D);

  float ssh = 0.0f;
  float ssm = 0.0f;
  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < D; j += 256) {
    ssh += hc[j] * hc[j];
    ssm += hm[j] * hm[j];
  }
  ssh = eng_warp_sum32(ssh);
  ssm = eng_warp_sum32(ssm);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ssh;
  __syncthreads();
  float th = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
  th = eng_warp_sum32(th);
  if (threadIdx.x == 0) inv_h = rsqrtf(th / static_cast<float>(D) + eps);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ssm;
  __syncthreads();
  float tm = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
  tm = eng_warp_sum32(tm);
  if (threadIdx.x == 0) inv_m = rsqrtf(tm / static_cast<float>(D) + eps);
  __syncthreads();

  const float ih = inv_h;
  const float im = inv_m;
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  for (int32_t k = wave; k < rank; k += 8) {
    const float* wd = w_down + static_cast<size_t>(k) * static_cast<size_t>(2 * D);
    float acc = 0.0f;
    for (int32_t j = lane; j < D; j += 32) {
      acc += wd[j] * (hc[j] * ih) + wd[D + j] * (hm[j] * im);
    }
    acc = eng_warp_sum32(acc);
    if (lane == 0) z_buf[k] = acc;
  }
  __syncthreads();

  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < D; j += 256) {
    const float* wf = w_forget + static_cast<size_t>(j) * static_cast<size_t>(rank);
    const float* wg = w_gain + static_cast<size_t>(j) * static_cast<size_t>(rank);
    float df = 0.0f;
    float dg = 0.0f;
    for (int32_t k = 0; k < rank; ++k) {
      df += wf[k] * z_buf[k];
      dg += wg[k] * z_buf[k];
    }
    yr[j] = (1.0f - tanhf(df)) * hc[j] + tanhf(dg) * hm[j];
  }
}

// Fused unit-RMSNorm(cur_hidden) + Block-AttnRes(NQ=1) -> ar_out + MessageGate norm inv[M, 2]!
// Replaces 3 sequential kernels (unit_rmsnorm + attnres_depth_mix_1 + msggate_norms) with 1!
// Grid: M, Block: 256. Requires (D & 3) == 0 && D <= 3072 && n_blocks in 1..7.
__global__ void __launch_bounds__(256) k_engine_attnres_msggate_norms_f32(
    EnginePtrs8 completed_blocks,
    int32_t n_blocks,
    const float* __restrict__ cur_hidden,  // [M, D]
    const float* __restrict__ query,       // [D]
    const float* __restrict__ h_msg,       // [M, D]
    float* __restrict__ ar_out,            // [M, D]
    float* __restrict__ inv_out,           // [M, 2]
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || n_blocks <= 0 || n_blocks > 7) return;
  __shared__ float smem[8];
  __shared__ float smem2[8];
  __shared__ float logits[8];
  __shared__ float s_inv;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d4 = D >> 2;
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float scale = rsqrtf(static_cast<float>(D));
  const float4* q4 = reinterpret_cast<const float4*>(query);

  const float4* cur4 = reinterpret_cast<const float4*>(cur_hidden + row_off);
  float4 h_reg[3];
  float cur_ss = 0.0f;
  float cur_dot = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      const float4 a = cur4[j];
      const float4 qv = q4[j];
      h_reg[k] = a;
      cur_ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, cur_ss))));
      cur_dot = fmaf(a.x, qv.x, fmaf(a.y, qv.y, fmaf(a.z, qv.z, fmaf(a.w, qv.w, cur_dot))));
    }
  }
  cur_ss = eng_warp_sum32(cur_ss);
  if (lane == 0) smem[wave] = cur_ss;
  __syncthreads();
  if (wave == 0) {
    float tot = eng_warp_sum32((lane < 8) ? smem[lane] : 0.0f);
    if (lane == 0) s_inv = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float cur_inv = s_inv;

  cur_dot = eng_warp_sum32(cur_dot);
  if (lane == 0) smem[wave] = cur_dot;
  __syncthreads();
  if (wave == 0) {
    float tot = eng_warp_sum32((lane < 8) ? smem[lane] : 0.0f);
    if (lane == 0) logits[n_blocks] = tot * cur_inv * scale;
  }
  __syncthreads();

  for (int32_t s = 0; s < n_blocks; ++s) {
    const float4* xs4 = reinterpret_cast<const float4*>(completed_blocks.p[s] + row_off);
    float dot = 0.0f;
#pragma unroll
    for (int32_t k = 0; k < 3; ++k) {
      const int32_t j = tid + k * 256;
      if (j < d4) {
        const float4 a = xs4[j];
        const float4 qv = q4[j];
        dot = fmaf(a.x, qv.x, fmaf(a.y, qv.y, fmaf(a.z, qv.z, fmaf(a.w, qv.w, dot))));
      }
    }
    dot = eng_warp_sum32(dot);
    if (lane == 0) smem[wave] = dot;
    __syncthreads();
    if (wave == 0) {
      float tot = eng_warp_sum32((lane < 8) ? smem[lane] : 0.0f);
      if (lane == 0) logits[s] = tot * scale;
    }
    __syncthreads();
  }

  const int32_t n_src = n_blocks + 1;
  if (tid == 0) {
    float mx = logits[0];
    for (int32_t s = 1; s < n_src; ++s) mx = fmaxf(mx, logits[s]);
    float sum = 0.0f;
    for (int32_t s = 0; s < n_src; ++s) {
      logits[s] = __expf(logits[s] - mx);
      sum += logits[s];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int32_t s = 0; s < n_src; ++s) logits[s] *= inv;
  }
  __syncthreads();

  const float w_cur = logits[n_blocks] * cur_inv;
  float4* ar4 = reinterpret_cast<float4*>(ar_out + row_off);
  const float4* hm4 = reinterpret_cast<const float4*>(h_msg + row_off);
  float ssh = 0.0f;
  float ssm = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      float4 v = make_float4(h_reg[k].x * w_cur, h_reg[k].y * w_cur,
                             h_reg[k].z * w_cur, h_reg[k].w * w_cur);
      for (int32_t s = 0; s < n_blocks; ++s) {
        const float ws = logits[s];
        const float4 bs = reinterpret_cast<const float4*>(completed_blocks.p[s] + row_off)[j];
        v.x = fmaf(ws, bs.x, v.x);
        v.y = fmaf(ws, bs.y, v.y);
        v.z = fmaf(ws, bs.z, v.z);
        v.w = fmaf(ws, bs.w, v.w);
      }
      ar4[j] = v;
      const float4 mv = hm4[j];
      ssh = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ssh))));
      ssm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, ssm))));
    }
  }
  ssh = eng_warp_sum32(ssh);
  ssm = eng_warp_sum32(ssm);
  if (lane == 0) {
    smem[wave] = ssh;
    smem2[wave] = ssm;
  }
  __syncthreads();
  if (wave == 0) {
    const float th = eng_warp_sum32((lane < 8) ? smem[lane] : 0.0f);
    const float tm = eng_warp_sum32((lane < 8) ? smem2[lane] : 0.0f);
    if (lane == 0) {
      inv_out[static_cast<size_t>(m) * 2u] = rsqrtf(th / static_cast<float>(D) + eps);
      inv_out[static_cast<size_t>(m) * 2u + 1u] = rsqrtf(tm / static_cast<float>(D) + eps);
    }
  }
}

// 40-CU parallel BF16 MessageGate pipeline (eliminates 1-CU bottleneck & halves memory traffic):
//   Stage 1: compute inv_h, inv_m per row (grid: M, block: 256)
__global__ void __launch_bounds__(256) k_engine_msggate_norms_f32(
    const float* __restrict__ h_cur,
    const float* __restrict__ h_msg,
    float* __restrict__ inv_out,  // [M, 2] -> (inv_h, inv_m)
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  __shared__ float smem[8];
  const float* hc = h_cur + static_cast<size_t>(m) * static_cast<size_t>(D);
  const float* hm = h_msg + static_cast<size_t>(m) * static_cast<size_t>(D);
  float ssh = 0.0f;
  float ssm = 0.0f;
  const int32_t d4 = D >> 2;
  const float4* hc4 = reinterpret_cast<const float4*>(hc);
  const float4* hm4 = reinterpret_cast<const float4*>(hm);
  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d4; j += 256) {
    const float4 a = hc4[j];
    const float4 b = hm4[j];
    ssh = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ssh))));
    ssm = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ssm))));
  }
  ssh = eng_warp_sum32(ssh);
  ssm = eng_warp_sum32(ssm);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ssh;
  __syncthreads();
  float th = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
  th = eng_warp_sum32(th);
  if (threadIdx.x == 0) inv_out[static_cast<size_t>(m) * 2u] = rsqrtf(th / static_cast<float>(D) + eps);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ssm;
  __syncthreads();
  float tm = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
  tm = eng_warp_sum32(tm);
  if (threadIdx.x == 0) inv_out[static_cast<size_t>(m) * 2u + 1u] = rsqrtf(tm / static_cast<float>(D) + eps);
}

//   Stage 2: z = w_down_bf16 @ concat(hc * inv_h, hm * inv_m)
//   Grid: (ceil(rank / 4), M), Block: 128 (4 Wave32 warps, uint4 vectorized loads)
__global__ void __launch_bounds__(128) k_engine_msggate_down_bf16(
    const float* __restrict__ h_cur,
    const float* __restrict__ h_msg,
    const float* __restrict__ inv_in,
    const uint16_t* __restrict__ w_down_bf16,  // [rank, 2*D]
    float* __restrict__ z_out,                 // [M, rank]
    int32_t M,
    int32_t D,
    int32_t rank) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t k = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (k >= rank || m >= M) return;

  const float ih = inv_in[static_cast<size_t>(m) * 2u];
  const float im = inv_in[static_cast<size_t>(m) * 2u + 1u];
  const float* hc = h_cur + static_cast<size_t>(m) * static_cast<size_t>(D);
  const float* hm = h_msg + static_cast<size_t>(m) * static_cast<size_t>(D);
  const uint16_t* wd_h = w_down_bf16 + static_cast<size_t>(k) * static_cast<size_t>(2 * D);
  const uint16_t* wd_m = wd_h + static_cast<size_t>(D);

  float acc_h = 0.0f;
  float acc_m = 0.0f;
  const int32_t d8 = D >> 3;
  const uint4* wdh4 = reinterpret_cast<const uint4*>(wd_h);
  const uint4* wdm4 = reinterpret_cast<const uint4*>(wd_m);
  for (int32_t i8 = lane; i8 < d8; i8 += 32) {
    const int32_t col = i8 << 3;
    const uint4 wh = wdh4[i8];
    const uint4 wm = wdm4[i8];
    const float4 ch0 = *reinterpret_cast<const float4*>(hc + col);
    const float4 ch1 = *reinterpret_cast<const float4*>(hc + col + 4);
    const float4 cm0 = *reinterpret_cast<const float4*>(hm + col);
    const float4 cm1 = *reinterpret_cast<const float4*>(hm + col + 4);
    acc_h = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh.x & 0xffffu)), ch0.x, acc_h);
    acc_h = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh.x >> 16u)),    ch0.y, acc_h);
    acc_h = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh.y & 0xffffu)), ch0.z, acc_h);
    acc_h = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh.y >> 16u)),    ch0.w, acc_h);
    acc_h = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh.z & 0xffffu)), ch1.x, acc_h);
    acc_h = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh.z >> 16u)),    ch1.y, acc_h);
    acc_h = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh.w & 0xffffu)), ch1.z, acc_h);
    acc_h = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh.w >> 16u)),    ch1.w, acc_h);

    acc_m = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm.x & 0xffffu)), cm0.x, acc_m);
    acc_m = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm.x >> 16u)),    cm0.y, acc_m);
    acc_m = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm.y & 0xffffu)), cm0.z, acc_m);
    acc_m = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm.y >> 16u)),    cm0.w, acc_m);
    acc_m = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm.z & 0xffffu)), cm1.x, acc_m);
    acc_m = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm.z >> 16u)),    cm1.y, acc_m);
    acc_m = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm.w & 0xffffu)), cm1.z, acc_m);
    acc_m = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm.w >> 16u)),    cm1.w, acc_m);
  }
  const float tot = eng_warp_sum32(acc_h * ih + acc_m * im);
  if (lane == 0) z_out[static_cast<size_t>(m) * static_cast<size_t>(rank) + k] = tot;
}

//   Stage 3: coalesced apply out[m, j] = (1 - tanh(wf[j]@z)) * h[m, j] + tanh(wg[j]@z) * msg[m, j]
//   Grid: (ceil(D / 4), M), Block: 128 (4 Wave32 warps, coalesced uint32_t BF16 pair loads)
__global__ void __launch_bounds__(128) k_engine_msggate_apply_bf16(
    const float* __restrict__ h_cur,
    const float* __restrict__ h_msg,
    const float* __restrict__ z_in,              // [M, rank]
    const uint16_t* __restrict__ w_forget_bf16,  // [D, rank]
    const uint16_t* __restrict__ w_gain_bf16,    // [D, rank]
    float* __restrict__ out,
    int32_t M,
    int32_t D,
    int32_t rank) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t j = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (j >= D || m >= M) return;

  const float* zm = z_in + static_cast<size_t>(m) * static_cast<size_t>(rank);
  const uint16_t* wf = w_forget_bf16 + static_cast<size_t>(j) * static_cast<size_t>(rank);
  const uint16_t* wg = w_gain_bf16 + static_cast<size_t>(j) * static_cast<size_t>(rank);

  float df = 0.0f;
  float dg = 0.0f;
  for (int32_t k = lane * 2; k < rank; k += 64) {
    if (k + 1 < rank) {
      const uint32_t f2 = *reinterpret_cast<const uint32_t*>(wf + k);
      const uint32_t g2 = *reinterpret_cast<const uint32_t*>(wg + k);
      const float z0 = zm[k];
      const float z1 = zm[k + 1];
      df = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(f2 & 0xffffu)), z0, df);
      df = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(f2 >> 16u)),    z1, df);
      dg = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(g2 & 0xffffu)), z0, dg);
      dg = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(g2 >> 16u)),    z1, dg);
    } else {
      const float z0 = zm[k];
      df = fmaf(eng_bf16_to_f32(wf[k]), z0, df);
      dg = fmaf(eng_bf16_to_f32(wg[k]), z0, dg);
    }
  }
  df = eng_warp_sum32(df);
  dg = eng_warp_sum32(dg);
  if (lane == 0) {
    const size_t off = static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(j);
    out[off] = (1.0f - tanhf(df)) * h_cur[off] + tanhf(dg) * h_msg[off];
  }
}

// Multi-row MessageGate Down-Proj: Grid=(rank, 1, 1) = 64 WGs across 40 CUs, reads w_down ONCE across M!
template <int32_t kMaxM>
__global__ void __launch_bounds__(128) k_engine_msggate_down_bf16_multirow(
    const float* __restrict__ h_cur,
    const float* __restrict__ h_msg,
    const float* __restrict__ inv_in,
    const uint16_t* __restrict__ w_down_bf16,  // [rank, 2*D]
    float* __restrict__ z_out,                 // [M, rank]
    int32_t M,
    int32_t D,
    int32_t rank) {
  const int32_t k = static_cast<int32_t>(blockIdx.x);
  if (k >= rank) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  const uint16_t* wd_h = w_down_bf16 + static_cast<size_t>(k) * static_cast<size_t>(2 * D);
  const uint16_t* wd_m = wd_h + static_cast<size_t>(D);
  const int32_t d8 = D >> 3;
  const uint4* wdh4 = reinterpret_cast<const uint4*>(wd_h);
  const uint4* wdm4 = reinterpret_cast<const uint4*>(wd_m);

  float acc_h[kMaxM];
  float acc_m[kMaxM];
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) {
    acc_h[m] = 0.0f;
    acc_m[m] = 0.0f;
  }

  for (int32_t i8 = tid; i8 < d8; i8 += 128) {
    const int32_t col = i8 << 3;
    const uint4 wh = wdh4[i8];
    const uint4 wm = wdm4[i8];
    const float wh0 = eng_bf16_to_f32(static_cast<uint16_t>(wh.x & 0xffffu));
    const float wh1 = eng_bf16_to_f32(static_cast<uint16_t>(wh.x >> 16u));
    const float wh2 = eng_bf16_to_f32(static_cast<uint16_t>(wh.y & 0xffffu));
    const float wh3 = eng_bf16_to_f32(static_cast<uint16_t>(wh.y >> 16u));
    const float wh4 = eng_bf16_to_f32(static_cast<uint16_t>(wh.z & 0xffffu));
    const float wh5 = eng_bf16_to_f32(static_cast<uint16_t>(wh.z >> 16u));
    const float wh6 = eng_bf16_to_f32(static_cast<uint16_t>(wh.w & 0xffffu));
    const float wh7 = eng_bf16_to_f32(static_cast<uint16_t>(wh.w >> 16u));
    const float wm0 = eng_bf16_to_f32(static_cast<uint16_t>(wm.x & 0xffffu));
    const float wm1 = eng_bf16_to_f32(static_cast<uint16_t>(wm.x >> 16u));
    const float wm2 = eng_bf16_to_f32(static_cast<uint16_t>(wm.y & 0xffffu));
    const float wm3 = eng_bf16_to_f32(static_cast<uint16_t>(wm.y >> 16u));
    const float wm4 = eng_bf16_to_f32(static_cast<uint16_t>(wm.z & 0xffffu));
    const float wm5 = eng_bf16_to_f32(static_cast<uint16_t>(wm.z >> 16u));
    const float wm6 = eng_bf16_to_f32(static_cast<uint16_t>(wm.w & 0xffffu));
    const float wm7 = eng_bf16_to_f32(static_cast<uint16_t>(wm.w >> 16u));

    if constexpr (kMaxM == 1) {
      const float4 ch0 = *reinterpret_cast<const float4*>(h_cur + col);
      const float4 ch1 = *reinterpret_cast<const float4*>(h_cur + col + 4);
      const float4 cm0 = *reinterpret_cast<const float4*>(h_msg + col);
      const float4 cm1 = *reinterpret_cast<const float4*>(h_msg + col + 4);
      acc_h[0] = fmaf(wh0, ch0.x, fmaf(wh1, ch0.y, fmaf(wh2, ch0.z, fmaf(wh3, ch0.w, acc_h[0]))));
      acc_h[0] = fmaf(wh4, ch1.x, fmaf(wh5, ch1.y, fmaf(wh6, ch1.z, fmaf(wh7, ch1.w, acc_h[0]))));
      acc_m[0] = fmaf(wm0, cm0.x, fmaf(wm1, cm0.y, fmaf(wm2, cm0.z, fmaf(wm3, cm0.w, acc_m[0]))));
      acc_m[0] = fmaf(wm4, cm1.x, fmaf(wm5, cm1.y, fmaf(wm6, cm1.z, fmaf(wm7, cm1.w, acc_m[0]))));
    } else {
      for (int32_t m = 0; m < M && m < kMaxM; ++m) {
        const size_t ro = static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(col);
        const float4 ch0 = *reinterpret_cast<const float4*>(h_cur + ro);
        const float4 ch1 = *reinterpret_cast<const float4*>(h_cur + ro + 4);
        const float4 cm0 = *reinterpret_cast<const float4*>(h_msg + ro);
        const float4 cm1 = *reinterpret_cast<const float4*>(h_msg + ro + 4);
        acc_h[m] = fmaf(wh0, ch0.x, fmaf(wh1, ch0.y, fmaf(wh2, ch0.z, fmaf(wh3, ch0.w, acc_h[m]))));
        acc_h[m] = fmaf(wh4, ch1.x, fmaf(wh5, ch1.y, fmaf(wh6, ch1.z, fmaf(wh7, ch1.w, acc_h[m]))));
        acc_m[m] = fmaf(wm0, cm0.x, fmaf(wm1, cm0.y, fmaf(wm2, cm0.z, fmaf(wm3, cm0.w, acc_m[m]))));
        acc_m[m] = fmaf(wm4, cm1.x, fmaf(wm5, cm1.y, fmaf(wm6, cm1.z, fmaf(wm7, cm1.w, acc_m[m]))));
      }
    }
  }

  __shared__ float s_red[4][kMaxM];
  for (int32_t m = 0; m < M && m < kMaxM; ++m) {
    const float ih = inv_in[static_cast<size_t>(m) * 2u];
    const float im = inv_in[static_cast<size_t>(m) * 2u + 1u];
    const float v = eng_warp_sum32(acc_h[m] * ih + acc_m[m] * im);
    if (lane == 0) s_red[wave][m] = v;
  }
  __syncthreads();

  for (int32_t m = tid; m < M && m < kMaxM; m += 128) {
    z_out[static_cast<size_t>(m) * static_cast<size_t>(rank) + k] =
        s_red[0][m] + s_red[1][m] + s_red[2][m] + s_red[3][m];
  }
}

// Multi-row MessageGate Apply: Grid=(ceil(D/4), 1, 1) = 576 WGs, reads w_forget+w_gain ONCE across M!
template <int32_t kMaxM>
__global__ void __launch_bounds__(128) k_engine_msggate_apply_bf16_multirow(
    const float* __restrict__ h_cur,
    const float* __restrict__ h_msg,
    const float* __restrict__ z_in,              // [M, rank] (rank <= 64)
    const uint16_t* __restrict__ w_forget_bf16,  // [D, rank]
    const uint16_t* __restrict__ w_gain_bf16,    // [D, rank]
    float* __restrict__ out,
    int32_t M,
    int32_t D,
    int32_t rank) {
  __shared__ float sZ[kMaxM > 1 ? kMaxM : 1][kMaxM > 1 ? 64 : 1];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if constexpr (kMaxM > 1) {
    const int32_t tot_z = M * rank;
    for (int32_t idx = tid; idx < tot_z; idx += 128) {
      const int32_t m = idx / rank;
      const int32_t k = idx - m * rank;
      sZ[m][k] = z_in[idx];
    }
    __syncthreads();
  }

  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t j = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (j >= D) return;

  const uint16_t* wf = w_forget_bf16 + static_cast<size_t>(j) * static_cast<size_t>(rank);
  const uint16_t* wg = w_gain_bf16 + static_cast<size_t>(j) * static_cast<size_t>(rank);
  const int32_t k = lane * 2;
  float wf0 = 0.0f, wf1 = 0.0f, wg0 = 0.0f, wg1 = 0.0f;
  if (k + 1 < rank) {
    const uint32_t f2 = *reinterpret_cast<const uint32_t*>(wf + k);
    const uint32_t g2 = *reinterpret_cast<const uint32_t*>(wg + k);
    wf0 = eng_bf16_to_f32(static_cast<uint16_t>(f2 & 0xffffu));
    wf1 = eng_bf16_to_f32(static_cast<uint16_t>(f2 >> 16u));
    wg0 = eng_bf16_to_f32(static_cast<uint16_t>(g2 & 0xffffu));
    wg1 = eng_bf16_to_f32(static_cast<uint16_t>(g2 >> 16u));
  } else if (k < rank) {
    wf0 = eng_bf16_to_f32(wf[k]);
    wg0 = eng_bf16_to_f32(wg[k]);
  }

  for (int32_t m = 0; m < M && m < kMaxM; ++m) {
    float df = 0.0f;
    float dg = 0.0f;
    if constexpr (kMaxM == 1) {
      if (k + 1 < rank) {
        const float2 zv = *reinterpret_cast<const float2*>(z_in + k);
        df = fmaf(wf0, zv.x, wf1 * zv.y);
        dg = fmaf(wg0, zv.x, wg1 * zv.y);
      } else if (k < rank) {
        const float z0 = z_in[k];
        df = wf0 * z0;
        dg = wg0 * z0;
      }
    } else {
      if (k + 1 < rank) {
        const float z0 = sZ[m][k];
        const float z1 = sZ[m][k + 1];
        df = fmaf(wf0, z0, wf1 * z1);
        dg = fmaf(wg0, z0, wg1 * z1);
      } else if (k < rank) {
        const float z0 = sZ[m][k];
        df = wf0 * z0;
        dg = wg0 * z0;
      }
    }
    df = eng_warp_sum32(df);
    dg = eng_warp_sum32(dg);
    if (lane == 0) {
      const size_t off = static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(j);
      out[off] = (1.0f - tanhf(df)) * h_cur[off] + tanhf(dg) * h_msg[off];
    }
  }
}

// Fused MessageGate norm + BF16 pack: reads h_cur & h_msg ONCE (eliminates 19 GB/frame!).
// Grid: M, Block: 256. Writes out_bf16[m, 0..2D-1] = [h_cur*inv_h, h_msg*inv_m].
__global__ void __launch_bounds__(256) k_engine_msggate_norm_pack_bf16(
    const float* __restrict__ h_cur,
    const float* __restrict__ h_msg,
    uint16_t* __restrict__ out_bf16,
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  __shared__ float smem[8];
  __shared__ float s_inv[2];
  const float* hc = h_cur + static_cast<size_t>(m) * static_cast<size_t>(D);
  const float* hm = h_msg + static_cast<size_t>(m) * static_cast<size_t>(D);
  const int32_t d4 = D >> 2;
  const float4* hc4 = reinterpret_cast<const float4*>(hc);
  const float4* hm4 = reinterpret_cast<const float4*>(hm);
  float ssh = 0.0f;
  float ssm = 0.0f;
  if (D <= 3072) {
    // Single-pass register-cached path (<= 3 float4/thread -> halves h_cur + h_msg DRAM reads!).
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    float4 ca[3];
    float4 cb[3];
#pragma unroll
    for (int32_t k = 0; k < 3; ++k) {
      const int32_t j = tid + k * 256;
      if (j < d4) {
        const float4 a = hc4[j];
        const float4 b = hm4[j];
        ca[k] = a;
        cb[k] = b;
        ssh = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ssh))));
        ssm = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ssm))));
      }
    }
    ssh = eng_warp_sum32(ssh);
    ssm = eng_warp_sum32(ssm);
    if ((tid & 31) == 0) smem[tid >> 5] = ssh;
    __syncthreads();
    float th = (tid < 8) ? smem[tid] : 0.0f;
    th = eng_warp_sum32(th);
    if (tid == 0) s_inv[0] = rsqrtf(th / static_cast<float>(D) + eps);
    __syncthreads();
    if ((tid & 31) == 0) smem[tid >> 5] = ssm;
    __syncthreads();
    float tm = (tid < 8) ? smem[tid] : 0.0f;
    tm = eng_warp_sum32(tm);
    if (tid == 0) s_inv[1] = rsqrtf(tm / static_cast<float>(D) + eps);
    __syncthreads();

    const float ih = s_inv[0];
    const float im = s_inv[1];
    uint2* dst_h2 = reinterpret_cast<uint2*>(
        out_bf16 + static_cast<size_t>(m) * static_cast<size_t>(2 * D));
    uint2* dst_m2 = reinterpret_cast<uint2*>(
        out_bf16 + static_cast<size_t>(m) * static_cast<size_t>(2 * D) + static_cast<size_t>(D));
#pragma unroll
    for (int32_t k = 0; k < 3; ++k) {
      const int32_t j = tid + k * 256;
      if (j < d4) {
        const float4 a = ca[k];
        const float4 b = cb[k];
        dst_h2[j] = make_uint2(
            static_cast<uint32_t>(eng_f32_to_bf16(a.x * ih)) |
                (static_cast<uint32_t>(eng_f32_to_bf16(a.y * ih)) << 16u),
            static_cast<uint32_t>(eng_f32_to_bf16(a.z * ih)) |
                (static_cast<uint32_t>(eng_f32_to_bf16(a.w * ih)) << 16u));
        dst_m2[j] = make_uint2(
            static_cast<uint32_t>(eng_f32_to_bf16(b.x * im)) |
                (static_cast<uint32_t>(eng_f32_to_bf16(b.y * im)) << 16u),
            static_cast<uint32_t>(eng_f32_to_bf16(b.z * im)) |
                (static_cast<uint32_t>(eng_f32_to_bf16(b.w * im)) << 16u));
      }
    }
    return;
  }
  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d4; j += 256) {
    const float4 a = hc4[j];
    const float4 b = hm4[j];
    ssh = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ssh))));
    ssm = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ssm))));
  }
  ssh = eng_warp_sum32(ssh);
  ssm = eng_warp_sum32(ssm);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ssh;
  __syncthreads();
  float th = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
  th = eng_warp_sum32(th);
  if (threadIdx.x == 0) s_inv[0] = rsqrtf(th / static_cast<float>(D) + eps);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ssm;
  __syncthreads();
  float tm = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
  tm = eng_warp_sum32(tm);
  if (threadIdx.x == 0) s_inv[1] = rsqrtf(tm / static_cast<float>(D) + eps);
  __syncthreads();

  const float ih = s_inv[0];
  const float im = s_inv[1];
  uint2* dst_h2 = reinterpret_cast<uint2*>(
      out_bf16 + static_cast<size_t>(m) * static_cast<size_t>(2 * D));
  uint2* dst_m2 = reinterpret_cast<uint2*>(
      out_bf16 + static_cast<size_t>(m) * static_cast<size_t>(2 * D) + static_cast<size_t>(D));
  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d4; j += 256) {
    const float4 a = hc4[j];
    const float4 b = hm4[j];
    dst_h2[j] = make_uint2(
        static_cast<uint32_t>(eng_f32_to_bf16(a.x * ih)) |
            (static_cast<uint32_t>(eng_f32_to_bf16(a.y * ih)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(a.z * ih)) |
            (static_cast<uint32_t>(eng_f32_to_bf16(a.w * ih)) << 16u));
    dst_m2[j] = make_uint2(
        static_cast<uint32_t>(eng_f32_to_bf16(b.x * im)) |
            (static_cast<uint32_t>(eng_f32_to_bf16(b.y * im)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(b.z * im)) |
            (static_cast<uint32_t>(eng_f32_to_bf16(b.w * im)) << 16u));
  }
}

__device__ __forceinline__ void eng_msggate_norm_down_k64_impl(
    const float* __restrict__ h_cur,
    const uint16_t* __restrict__ h_cur_bf16,
    const float* __restrict__ h_msg,
    const uint16_t* __restrict__ h_msg_bf16,
    const uint16_t* __restrict__ w_down_bf16,  // [rank, 2*D]
    float* __restrict__ z_out,                 // [M, rank]
    int32_t M,
    int32_t D,
    int32_t rank,
    int32_t tile_n,
    int32_t tile_m,
    float eps) {
  using bf16_vec16_t = kps::keel::gpu_compat::bf16_vec16_t;
  using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;

  constexpr int32_t kBm = 64;
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 64;

  __shared__ alignas(16) uint16_t sX[kBm][kBk];
  __shared__ alignas(16) uint16_t sW[kBn][kBk];
  __shared__ float sInvH[kBm];
  __shared__ float sInvM[kBm];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 32;  // 0 or 32
  const int32_t wn = (wave & 1) * 32;   // 0 or 32
  const int32_t row_in_16 = lane & 15;

  const int32_t ld_r0 = tid >> 3;        // 0..15
  const int32_t ld_c = (tid & 7) << 3;   // 0..56 step 8
  const int32_t swz0 = ld_c ^ ((ld_r0 & 7) << 3);
  const int32_t row_swz = (row_in_16 & 7) << 3;
  const size_t w_stride = static_cast<size_t>(2 * D);

  auto pack8 = [](const float4& v0, const float4& v1) __attribute__((always_inline)) -> uint4 {
    return make_uint4(
        static_cast<uint32_t>(eng_f32_to_bf16(v0.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.y)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v0.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.w)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v1.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.y)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v1.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.w)) << 16u));
  };
  auto ld16_2x8 = [](const uint16_t* p0, const uint16_t* p1) __attribute__((always_inline)) -> bf16_vec16_t {
    const uint4 a = *reinterpret_cast<const uint4*>(p0);
    const uint4 b = *reinterpret_cast<const uint4*>(p1);
    uint32_t tmp[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    bf16_vec16_t v;
    __builtin_memcpy(&v, tmp, sizeof(v));
    return v;
  };
  auto acc_ss_bf16 = [](const uint4& u, float& ss) __attribute__((always_inline)) {
    const float f0 = eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
    const float f1 = eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
    const float f2 = eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
    const float f3 = eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
    const float f4 = eng_bf16_to_f32(static_cast<uint16_t>(u.z & 0xffffu));
    const float f5 = eng_bf16_to_f32(static_cast<uint16_t>(u.z >> 16u));
    const float f6 = eng_bf16_to_f32(static_cast<uint16_t>(u.w & 0xffffu));
    const float f7 = eng_bf16_to_f32(static_cast<uint16_t>(u.w >> 16u));
    ss = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, ss))));
    ss = fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, ss))));
  };

  auto run_half = [&](const float* __restrict__ h_src, const uint16_t* __restrict__ h_bf16,
                      size_t w_col_off, f32_vec8_t acc[2][2], float* s_inv) __attribute__((always_inline)) {
    auto run_k_tile = [&]() __attribute__((always_inline)) {
#pragma unroll
      for (int32_t ks = 0; ks < kBk; ks += 16) {
        const int32_t ks0 = ks ^ row_swz;
        const int32_t ks1 = (ks + 8) ^ row_swz;
        const bf16_vec16_t fa0 = ld16_2x8(&sX[wm + row_in_16][ks0], &sX[wm + row_in_16][ks1]);
        const bf16_vec16_t fa1 = ld16_2x8(&sX[wm + 16 + row_in_16][ks0], &sX[wm + 16 + row_in_16][ks1]);
        const bf16_vec16_t fb0 = ld16_2x8(&sW[wn + row_in_16][ks0], &sW[wn + row_in_16][ks1]);
        const bf16_vec16_t fb1 = ld16_2x8(&sW[wn + 16 + row_in_16][ks0], &sW[wn + 16 + row_in_16][ks1]);
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb0, acc[0][0]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb1, acc[0][1]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb0, acc[1][0]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb1, acc[1][1]);
        __builtin_amdgcn_sched_barrier(0);
      }
    };

    float ss0 = 0.0f;
    float ss1 = 0.0f;
    float ss2 = 0.0f;
    float ss3 = 0.0f;

    if (h_bf16 && tile_m + kBm <= M && tile_n + kBn <= rank && (D & 63) == 0 && D >= kBk) {
      const size_t step16_x = static_cast<size_t>(16) * static_cast<size_t>(D);
      const size_t step32_x = step16_x * 2u;
      const size_t step48_x = step16_x * 3u;
      const size_t step16_w = static_cast<size_t>(16) * w_stride;
      const size_t step32_w = step16_w * 2u;
      const size_t step48_w = step16_w * 3u;
      const uint16_t* x_p = h_bf16 + static_cast<size_t>(tile_m + ld_r0) * static_cast<size_t>(D) + ld_c;
      const uint16_t* w_p = w_down_bf16 + static_cast<size_t>(tile_n + ld_r0) * w_stride + w_col_off + ld_c;

      for (int32_t k0 = 0; k0 < D; k0 += kBk) {
        {
          const uint4 x0 = *reinterpret_cast<const uint4*>(x_p + k0);
          const uint4 x1 = *reinterpret_cast<const uint4*>(x_p + step16_x + k0);
          *reinterpret_cast<uint4*>(&sX[ld_r0][swz0]) = x0;
          *reinterpret_cast<uint4*>(&sX[ld_r0 + 16][swz0]) = x1;
          acc_ss_bf16(x0, ss0);
          acc_ss_bf16(x1, ss1);
        }
        {
          const uint4 x2 = *reinterpret_cast<const uint4*>(x_p + step32_x + k0);
          const uint4 x3 = *reinterpret_cast<const uint4*>(x_p + step48_x + k0);
          *reinterpret_cast<uint4*>(&sX[ld_r0 + 32][swz0]) = x2;
          *reinterpret_cast<uint4*>(&sX[ld_r0 + 48][swz0]) = x3;
          acc_ss_bf16(x2, ss2);
          acc_ss_bf16(x3, ss3);
        }
        *reinterpret_cast<uint4*>(&sW[ld_r0][swz0]) = *reinterpret_cast<const uint4*>(w_p + k0);
        *reinterpret_cast<uint4*>(&sW[ld_r0 + 16][swz0]) = *reinterpret_cast<const uint4*>(w_p + step16_w + k0);
        *reinterpret_cast<uint4*>(&sW[ld_r0 + 32][swz0]) = *reinterpret_cast<const uint4*>(w_p + step32_w + k0);
        *reinterpret_cast<uint4*>(&sW[ld_r0 + 48][swz0]) = *reinterpret_cast<const uint4*>(w_p + step48_w + k0);
        eng_lds_wg_barrier();
        run_k_tile();
        eng_lds_wg_barrier();
      }
    } else {
      for (int32_t k0 = 0; k0 < D; k0 += kBk) {
        const bool k_ok = (k0 + ld_c + 8 <= D);
#pragma unroll
        for (int32_t p = 0; p < 4; ++p) {
          const int32_t lr = ld_r0 + p * 16;
          const int32_t gm = tile_m + lr;
          const int32_t gn = tile_n + lr;
          uint4 xv = make_uint4(0u, 0u, 0u, 0u);
          if (gm < M && k_ok) {
            if (h_bf16) {
              xv = *reinterpret_cast<const uint4*>(
                  h_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(D) + ld_c + k0);
              if (p == 0) acc_ss_bf16(xv, ss0);
              else if (p == 1) acc_ss_bf16(xv, ss1);
              else if (p == 2) acc_ss_bf16(xv, ss2);
              else acc_ss_bf16(xv, ss3);
            } else {
              const float4 a0 = *reinterpret_cast<const float4*>(
                  h_src + static_cast<size_t>(gm) * static_cast<size_t>(D) + ld_c + k0);
              const float4 a1 = *reinterpret_cast<const float4*>(
                  h_src + static_cast<size_t>(gm) * static_cast<size_t>(D) + ld_c + k0 + 4);
              const float s =
                  fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w,
                  fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, a1.w * a1.w)))))));
              if (p == 0) ss0 += s;
              else if (p == 1) ss1 += s;
              else if (p == 2) ss2 += s;
              else ss3 += s;
              xv = pack8(a0, a1);
            }
          }
          *reinterpret_cast<uint4*>(&sX[lr][swz0]) = xv;
          *reinterpret_cast<uint4*>(&sW[lr][swz0]) = (gn < rank && k_ok)
              ? *reinterpret_cast<const uint4*>(
                    w_down_bf16 + static_cast<size_t>(gn) * w_stride + w_col_off + ld_c + k0)
              : make_uint4(0u, 0u, 0u, 0u);
        }
        eng_lds_wg_barrier();
        run_k_tile();
        eng_lds_wg_barrier();
      }
    }

    ss0 += __shfl_xor(ss0, 1, 8);
    ss0 += __shfl_xor(ss0, 2, 8);
    ss0 += __shfl_xor(ss0, 4, 8);
    ss1 += __shfl_xor(ss1, 1, 8);
    ss1 += __shfl_xor(ss1, 2, 8);
    ss1 += __shfl_xor(ss1, 4, 8);
    ss2 += __shfl_xor(ss2, 1, 8);
    ss2 += __shfl_xor(ss2, 2, 8);
    ss2 += __shfl_xor(ss2, 4, 8);
    ss3 += __shfl_xor(ss3, 1, 8);
    ss3 += __shfl_xor(ss3, 2, 8);
    ss3 += __shfl_xor(ss3, 4, 8);
    if ((tid & 7) == 0) {
      const float inv_d = 1.0f / static_cast<float>(D);
      s_inv[ld_r0] = rsqrtf(ss0 * inv_d + eps);
      s_inv[ld_r0 + 16] = rsqrtf(ss1 * inv_d + eps);
      s_inv[ld_r0 + 32] = rsqrtf(ss2 * inv_d + eps);
      s_inv[ld_r0 + 48] = rsqrtf(ss3 * inv_d + eps);
    }
  };

  f32_vec8_t acc_h[2][2]{};
  f32_vec8_t acc_m[2][2]{};
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        acc_h[im][in][i] = 0.0f;
        acc_m[im][in][i] = 0.0f;
      }
    }
  }

  run_half(h_cur, h_cur_bf16, 0u, acc_h, sInvH);
  run_half(h_msg, h_msg_bf16, static_cast<size_t>(D), acc_m, sInvM);
  eng_lds_wg_barrier();

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < rank) {
#pragma unroll
      for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t lm = wm + im * 16 + i * 2 + half_off;
          const int32_t gm = tile_m + lm;
          if (gm < M) {
            z_out[static_cast<size_t>(gm) * static_cast<size_t>(rank) + gn] =
                acc_h[im][in][i] * sInvH[lm] + acc_m[im][in][i] * sInvM[lm];
          }
        }
      }
    }
  }
}

// Track A Linear-Algebra Fused MessageGate Norm + Down-Proj WMMA (64x64 tile, 128 threads, kBk=64 swz8, 16.5 KB LDS).
// Exploits linearity: (h_cur * inv_h)@W0^T + (h_msg * inv_m)@W1^T == inv_h*(h_cur@W0^T) + inv_m*(h_msg@W1^T).
// Grid: (ceil(rank/64), ceil(M/64), 1), Block: 128. Requires (D & 7) == 0.
__global__ void __launch_bounds__(128) k_engine_msggate_norm_down_wmma(
    const float* __restrict__ h_cur,
    const float* __restrict__ h_msg,
    const uint16_t* __restrict__ w_down_bf16,  // [rank, 2*D]
    float* __restrict__ z_out,                 // [M, rank]
    int32_t M,
    int32_t D,
    int32_t rank,
    float eps) {
  using bf16_vec16_t = kps::keel::gpu_compat::bf16_vec16_t;
  using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;

  constexpr int32_t kBm = 64;
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 32;

  __shared__ alignas(16) uint16_t sX[kBm][kBk + 8];
  __shared__ alignas(16) uint16_t sW[kBn][kBk + 8];
  __shared__ float sInvH[kBm];
  __shared__ float sInvM[kBm];

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * kBn;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 32;  // 0 or 32
  const int32_t wn = (wave & 1) * 32;   // 0 or 32
  const int32_t row_in_16 = lane & 15;

  const int32_t ld_r0 = tid >> 2;       // 0..31
  const int32_t ld_c = (tid & 3) << 3;  // 0, 8, 16, 24
  const int32_t gm0 = tile_m + ld_r0;
  const int32_t gm1 = tile_m + ld_r0 + 32;
  const int32_t gn0 = tile_n + ld_r0;
  const int32_t gn1 = tile_n + ld_r0 + 32;
  const size_t w_stride = static_cast<size_t>(2 * D);

  auto pack8 = [](const float4& v0, const float4& v1) __attribute__((always_inline)) -> uint4 {
    return make_uint4(
        static_cast<uint32_t>(eng_f32_to_bf16(v0.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.y)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v0.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.w)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v1.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.y)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v1.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.w)) << 16u));
  };
  auto ld16 = [](const uint16_t* p) __attribute__((always_inline)) -> bf16_vec16_t {
    bf16_vec16_t v;
    const uint4 lo = *reinterpret_cast<const uint4*>(p);
    const uint4 hi = *reinterpret_cast<const uint4*>(p + 8);
    __builtin_memcpy(&v, &lo, 16);
    __builtin_memcpy(reinterpret_cast<char*>(&v) + 16, &hi, 16);
    return v;
  };

  auto run_half = [&](const float* __restrict__ h_src, size_t w_col_off,
                      f32_vec8_t acc[2][2], float* s_inv) __attribute__((always_inline)) {
    const float* x_r0 = (gm0 < M) ? (h_src + static_cast<size_t>(gm0) * static_cast<size_t>(D) + ld_c) : nullptr;
    const float* x_r1 = (gm1 < M) ? (h_src + static_cast<size_t>(gm1) * static_cast<size_t>(D) + ld_c) : nullptr;
    const uint16_t* w_r0 = (gn0 < rank) ? (w_down_bf16 + static_cast<size_t>(gn0) * w_stride + w_col_off + ld_c) : nullptr;
    const uint16_t* w_r1 = (gn1 < rank) ? (w_down_bf16 + static_cast<size_t>(gn1) * w_stride + w_col_off + ld_c) : nullptr;
    float ss0 = 0.0f;
    float ss1 = 0.0f;
    for (int32_t k0 = 0; k0 < D; k0 += kBk) {
      const bool k_ok = (k0 + ld_c + 8 <= D);
      if (x_r0 && k_ok) {
        const float4 a0 = *reinterpret_cast<const float4*>(x_r0 + k0);
        const float4 a1 = *reinterpret_cast<const float4*>(x_r0 + k0 + 4);
        ss0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, ss0))));
        ss0 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, ss0))));
        *reinterpret_cast<uint4*>(&sX[ld_r0][ld_c]) = pack8(a0, a1);
      } else {
        *reinterpret_cast<uint4*>(&sX[ld_r0][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
      }
      if (x_r1 && k_ok) {
        const float4 b0 = *reinterpret_cast<const float4*>(x_r1 + k0);
        const float4 b1 = *reinterpret_cast<const float4*>(x_r1 + k0 + 4);
        ss1 = fmaf(b0.x, b0.x, fmaf(b0.y, b0.y, fmaf(b0.z, b0.z, fmaf(b0.w, b0.w, ss1))));
        ss1 = fmaf(b1.x, b1.x, fmaf(b1.y, b1.y, fmaf(b1.z, b1.z, fmaf(b1.w, b1.w, ss1))));
        *reinterpret_cast<uint4*>(&sX[ld_r0 + 32][ld_c]) = pack8(b0, b1);
      } else {
        *reinterpret_cast<uint4*>(&sX[ld_r0 + 32][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
      }
      *reinterpret_cast<uint4*>(&sW[ld_r0][ld_c]) =
          (w_r0 && k_ok) ? *reinterpret_cast<const uint4*>(w_r0 + k0) : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sW[ld_r0 + 32][ld_c]) =
          (w_r1 && k_ok) ? *reinterpret_cast<const uint4*>(w_r1 + k0) : make_uint4(0u, 0u, 0u, 0u);
      __syncthreads();

#pragma unroll
      for (int32_t ks = 0; ks < kBk; ks += 16) {
        const bf16_vec16_t fa0 = ld16(&sX[wm + row_in_16][ks]);
        const bf16_vec16_t fa1 = ld16(&sX[wm + 16 + row_in_16][ks]);
        const bf16_vec16_t fb0 = ld16(&sW[wn + row_in_16][ks]);
        const bf16_vec16_t fb1 = ld16(&sW[wn + 16 + row_in_16][ks]);
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb0, acc[0][0]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb1, acc[0][1]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb0, acc[1][0]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb1, acc[1][1]);
      }
      __syncthreads();
    }
    ss0 += __shfl_xor(ss0, 1, 4);
    ss0 += __shfl_xor(ss0, 2, 4);
    ss1 += __shfl_xor(ss1, 1, 4);
    ss1 += __shfl_xor(ss1, 2, 4);
    if ((tid & 3) == 0) {
      const float inv_d = 1.0f / static_cast<float>(D);
      s_inv[ld_r0] = rsqrtf(ss0 * inv_d + eps);
      s_inv[ld_r0 + 32] = rsqrtf(ss1 * inv_d + eps);
    }
  };

  f32_vec8_t acc_h[2][2]{};
  f32_vec8_t acc_m[2][2]{};
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        acc_h[im][in][i] = 0.0f;
        acc_m[im][in][i] = 0.0f;
      }
    }
  }

  run_half(h_cur, 0u, acc_h, sInvH);
  run_half(h_msg, static_cast<size_t>(D), acc_m, sInvM);
  __syncthreads();

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < rank) {
#pragma unroll
      for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t lm = wm + im * 16 + i * 2 + half_off;
          const int32_t gm = tile_m + lm;
          if (gm < M) {
            z_out[static_cast<size_t>(gm) * static_cast<size_t>(rank) + gn] =
                acc_h[im][in][i] * sInvH[lm] + acc_m[im][in][i] * sInvM[lm];
          }
        }
      }
    }
  }
}

// Fused Q/K/V MessageGate Norm + Down-Proj WMMA: runs Q, K, V in ONE launch!
// Grid: (3 * ceil(rank/64), ceil(M/64), 1), Block: 128.
__global__ void __launch_bounds__(128, 2) k_engine_msggate_qkv_norm_down_wmma(
    MsgGateQkvSlabs slabs,
    int32_t M,
    int32_t D,
    int32_t rank,
    float eps) {
  const int32_t n_rank_tiles = (rank + 63) / 64;
  const int32_t si = static_cast<int32_t>(blockIdx.x) / n_rank_tiles;
  if (si >= 3) return;
  const int32_t tile_n = (static_cast<int32_t>(blockIdx.x) - si * n_rank_tiles) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  eng_msggate_norm_down_k64_impl(
      slabs.h_cur[si], slabs.h_cur_bf16[si], slabs.h_msg[si], slabs.h_msg_bf16[si],
      slabs.w_down[si], slabs.z_out[si], M, D, rank, tile_n, tile_m, eps);
}

// Split-K MessageGate Norm + Down-Proj WMMA across n_slabs (1 or 3) for M = 32..512.
// Grid: (n_slabs * split_k * ceil(rank/64), ceil(M/64), 1), Block: 128.
__global__ void __launch_bounds__(128) k_engine_msggate_qkv_norm_down_splitk_wmma(
    MsgGateQkvSlabs slabs,
    float* __restrict__ partial_buf,
    int32_t M,
    int32_t D,
    int32_t rank,
    int32_t n_slabs,
    int32_t split_k) {
  using bf16_vec16_t = kps::keel::gpu_compat::bf16_vec16_t;
  using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;

  constexpr int32_t kBm = 64;
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 32;

  const int32_t n_rank_tiles = (rank + kBn - 1) / kBn;
  const int32_t stride_si = split_k * n_rank_tiles;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t si = bx / stride_si;
  if (si >= n_slabs) return;
  const int32_t rem = bx - si * stride_si;
  const int32_t sk = rem / n_rank_tiles;
  const int32_t tile_n = (rem - sk * n_rank_tiles) * kBn;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;

  const int32_t total_kb = (D + kBk - 1) / kBk;
  const int32_t kb_per = (total_kb + split_k - 1) / split_k;
  const int32_t k_beg = sk * kb_per * kBk;
  const int32_t k_end_raw = (sk + 1) * kb_per * kBk;
  const int32_t k_end = (k_end_raw < D) ? k_end_raw : D;

  const float* __restrict__ h_cur = slabs.h_cur[si];
  const uint16_t* __restrict__ h_cur_bf16 = slabs.h_cur_bf16[si];
  const float* __restrict__ h_msg = slabs.h_msg[si];
  const uint16_t* __restrict__ h_msg_bf16 = slabs.h_msg_bf16[si];
  const uint16_t* __restrict__ w_down_bf16 = slabs.w_down[si];

  __shared__ alignas(16) uint16_t sX[kBm][kBk + 8];
  __shared__ alignas(16) uint16_t sW[kBn][kBk + 8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;
  const int32_t row_in_16 = lane & 15;

  const int32_t ld_r0 = tid >> 2;
  const int32_t ld_c = (tid & 3) << 3;
  const int32_t gm0 = tile_m + ld_r0;
  const int32_t gm1 = tile_m + ld_r0 + 32;
  const int32_t gn0 = tile_n + ld_r0;
  const int32_t gn1 = tile_n + ld_r0 + 32;
  const size_t w_stride = static_cast<size_t>(2 * D);

  auto pack8 = [](const float4& v0, const float4& v1) __attribute__((always_inline)) -> uint4 {
    return make_uint4(
        static_cast<uint32_t>(eng_f32_to_bf16(v0.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.y)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v0.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.w)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v1.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.y)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v1.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.w)) << 16u));
  };
  auto ld16 = [](const uint16_t* p) __attribute__((always_inline)) -> bf16_vec16_t {
    bf16_vec16_t v;
    const uint4 lo = *reinterpret_cast<const uint4*>(p);
    const uint4 hi = *reinterpret_cast<const uint4*>(p + 8);
    __builtin_memcpy(&v, &lo, 16);
    __builtin_memcpy(reinterpret_cast<char*>(&v) + 16, &hi, 16);
    return v;
  };
  auto acc_ss_bf16 = [](const uint4& u, float& ss) __attribute__((always_inline)) {
    const float f0 = eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
    const float f1 = eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
    const float f2 = eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
    const float f3 = eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
    const float f4 = eng_bf16_to_f32(static_cast<uint16_t>(u.z & 0xffffu));
    const float f5 = eng_bf16_to_f32(static_cast<uint16_t>(u.z >> 16u));
    const float f6 = eng_bf16_to_f32(static_cast<uint16_t>(u.w & 0xffffu));
    const float f7 = eng_bf16_to_f32(static_cast<uint16_t>(u.w >> 16u));
    ss = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, ss))));
    ss = fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, ss))));
  };

  const size_t total_chunks = static_cast<size_t>(n_slabs) * static_cast<size_t>(split_k);
  const size_t chunk_id = static_cast<size_t>(si) * static_cast<size_t>(split_k) + static_cast<size_t>(sk);
  const size_t mr = static_cast<size_t>(M) * static_cast<size_t>(rank);
  float* p_zh = partial_buf + chunk_id * mr;
  float* p_zm = partial_buf + (total_chunks + chunk_id) * mr;
  float* p_ssh = partial_buf + 2u * total_chunks * mr + chunk_id * static_cast<size_t>(M);
  float* p_ssm = partial_buf + 2u * total_chunks * mr + (total_chunks + chunk_id) * static_cast<size_t>(M);

  auto run_half = [&](const float* __restrict__ h_src, const uint16_t* __restrict__ h_bf16,
                      size_t w_col_off, f32_vec8_t acc[2][2], float* p_ss) __attribute__((always_inline)) {
    const float* x_r0 = (!h_bf16 && gm0 < M) ? (h_src + static_cast<size_t>(gm0) * static_cast<size_t>(D) + ld_c) : nullptr;
    const float* x_r1 = (!h_bf16 && gm1 < M) ? (h_src + static_cast<size_t>(gm1) * static_cast<size_t>(D) + ld_c) : nullptr;
    const uint16_t* xb_r0 = (h_bf16 && gm0 < M) ? (h_bf16 + static_cast<size_t>(gm0) * static_cast<size_t>(D) + ld_c) : nullptr;
    const uint16_t* xb_r1 = (h_bf16 && gm1 < M) ? (h_bf16 + static_cast<size_t>(gm1) * static_cast<size_t>(D) + ld_c) : nullptr;
    const uint16_t* w_r0 = (gn0 < rank) ? (w_down_bf16 + static_cast<size_t>(gn0) * w_stride + w_col_off + ld_c) : nullptr;
    const uint16_t* w_r1 = (gn1 < rank) ? (w_down_bf16 + static_cast<size_t>(gn1) * w_stride + w_col_off + ld_c) : nullptr;
    float ss0 = 0.0f;
    float ss1 = 0.0f;
    for (int32_t k0 = k_beg; k0 < k_end; k0 += kBk) {
      const bool k_ok = (k0 + ld_c + 8 <= D);
      if (xb_r0 && k_ok) {
        const uint4 u = *reinterpret_cast<const uint4*>(xb_r0 + k0);
        acc_ss_bf16(u, ss0);
        *reinterpret_cast<uint4*>(&sX[ld_r0][ld_c]) = u;
      } else if (x_r0 && k_ok) {
        const float4 a0 = *reinterpret_cast<const float4*>(x_r0 + k0);
        const float4 a1 = *reinterpret_cast<const float4*>(x_r0 + k0 + 4);
        ss0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, ss0))));
        ss0 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, ss0))));
        *reinterpret_cast<uint4*>(&sX[ld_r0][ld_c]) = pack8(a0, a1);
      } else {
        *reinterpret_cast<uint4*>(&sX[ld_r0][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
      }
      if (xb_r1 && k_ok) {
        const uint4 u = *reinterpret_cast<const uint4*>(xb_r1 + k0);
        acc_ss_bf16(u, ss1);
        *reinterpret_cast<uint4*>(&sX[ld_r0 + 32][ld_c]) = u;
      } else if (x_r1 && k_ok) {
        const float4 b0 = *reinterpret_cast<const float4*>(x_r1 + k0);
        const float4 b1 = *reinterpret_cast<const float4*>(x_r1 + k0 + 4);
        ss1 = fmaf(b0.x, b0.x, fmaf(b0.y, b0.y, fmaf(b0.z, b0.z, fmaf(b0.w, b0.w, ss1))));
        ss1 = fmaf(b1.x, b1.x, fmaf(b1.y, b1.y, fmaf(b1.z, b1.z, fmaf(b1.w, b1.w, ss1))));
        *reinterpret_cast<uint4*>(&sX[ld_r0 + 32][ld_c]) = pack8(b0, b1);
      } else {
        *reinterpret_cast<uint4*>(&sX[ld_r0 + 32][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
      }
      *reinterpret_cast<uint4*>(&sW[ld_r0][ld_c]) =
          (w_r0 && k_ok) ? *reinterpret_cast<const uint4*>(w_r0 + k0) : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sW[ld_r0 + 32][ld_c]) =
          (w_r1 && k_ok) ? *reinterpret_cast<const uint4*>(w_r1 + k0) : make_uint4(0u, 0u, 0u, 0u);
      __syncthreads();
#pragma unroll
      for (int32_t ks = 0; ks < kBk; ks += 16) {
        const bf16_vec16_t fa0 = ld16(&sX[wm + row_in_16][ks]);
        const bf16_vec16_t fa1 = ld16(&sX[wm + 16 + row_in_16][ks]);
        const bf16_vec16_t fb0 = ld16(&sW[wn + row_in_16][ks]);
        const bf16_vec16_t fb1 = ld16(&sW[wn + 16 + row_in_16][ks]);
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb0, acc[0][0]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb1, acc[0][1]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb0, acc[1][0]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb1, acc[1][1]);
      }
      __syncthreads();
    }
    ss0 += __shfl_xor(ss0, 1, 4);
    ss0 += __shfl_xor(ss0, 2, 4);
    ss1 += __shfl_xor(ss1, 1, 4);
    ss1 += __shfl_xor(ss1, 2, 4);
    if (tile_n == 0 && (tid & 3) == 0) {
      if (gm0 < M) p_ss[gm0] = ss0;
      if (gm1 < M) p_ss[gm1] = ss1;
    }
  };

  f32_vec8_t acc_h[2][2]{};
  f32_vec8_t acc_m[2][2]{};
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        acc_h[im][in][i] = 0.0f;
        acc_m[im][in][i] = 0.0f;
      }
    }
  }

  run_half(h_cur, h_cur_bf16, 0u, acc_h, p_ssh);
  run_half(h_msg, h_msg_bf16, static_cast<size_t>(D), acc_m, p_ssm);

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < rank) {
#pragma unroll
      for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t lm = wm + im * 16 + i * 2 + half_off;
          const int32_t gm = tile_m + lm;
          if (gm < M) {
            const size_t off = static_cast<size_t>(gm) * static_cast<size_t>(rank) + gn;
            p_zh[off] = acc_h[im][in][i];
            p_zm[off] = acc_m[im][in][i];
          }
        }
      }
    }
  }
}

// Grid: (n_slabs * ceil(M/4), 1, 1), Block: 256 (requires rank <= 64, split_k <= 32).
__global__ void __launch_bounds__(256) k_engine_msggate_qkv_norm_down_splitk_reduce(
    MsgGateQkvSlabs slabs,
    const float* __restrict__ partial_buf,
    int32_t M,
    int32_t D,
    int32_t rank,
    int32_t n_slabs,
    int32_t split_k,
    float eps) {
  const int32_t rows_blocks = (M + 3) / 4;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t si = bx / rows_blocks;
  if (si >= n_slabs) return;
  const int32_t rb = bx - si * rows_blocks;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t row_in_4 = tid >> 6;
  const int32_t col = tid & 63;
  const int32_t m = rb * 4 + row_in_4;

  __shared__ float sInvH[4];
  __shared__ float sInvM[4];

  const size_t total_chunks = static_cast<size_t>(n_slabs) * static_cast<size_t>(split_k);
  const size_t base_c = static_cast<size_t>(si) * static_cast<size_t>(split_k);
  const size_t mr = static_cast<size_t>(M) * static_cast<size_t>(rank);

  if (col < 32) {
    float sh = 0.0f;
    float sm = 0.0f;
    if (m < M && col < split_k) {
      const size_t c = base_c + static_cast<size_t>(col);
      sh = partial_buf[2u * total_chunks * mr + c * static_cast<size_t>(M) + static_cast<size_t>(m)];
      sm = partial_buf[2u * total_chunks * mr + (total_chunks + c) * static_cast<size_t>(M) + static_cast<size_t>(m)];
    }
    sh = eng_warp_sum32(sh);
    sm = eng_warp_sum32(sm);
    if (col == 0) {
      const float inv_d = 1.0f / static_cast<float>(D);
      sInvH[row_in_4] = rsqrtf(sh * inv_d + eps);
      sInvM[row_in_4] = rsqrtf(sm * inv_d + eps);
    }
  }
  __syncthreads();

  if (m < M && col < rank) {
    float sum_h = 0.0f;
    float sum_m = 0.0f;
    const size_t row_col = static_cast<size_t>(m) * static_cast<size_t>(rank) + static_cast<size_t>(col);
    for (int32_t sk = 0; sk < split_k; ++sk) {
      const size_t c = base_c + static_cast<size_t>(sk);
      sum_h += partial_buf[c * mr + row_col];
      sum_m += partial_buf[(total_chunks + c) * mr + row_col];
    }
    slabs.z_out[si][row_col] = sum_h * sInvH[row_in_4] + sum_m * sInvM[row_in_4];
  }
}

// Fast 32x32x32 BF16 WMMA GEMM (uint4 global + ds_read_b128 LDS) for narrow N (w_router).
// Grid: (ceil(N/32), ceil(M/32), 1), Block: 128. Requires (K & 7) == 0.
__global__ void __launch_bounds__(128) k_engine_bf16_wmma_32x32_u4(
    const uint16_t* __restrict__ W_bf16,
    const uint16_t* __restrict__ X_bf16,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  using bf16_vec16_t = kps::keel::gpu_compat::bf16_vec16_t;
  using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;

  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 32;
  constexpr int32_t kBk = 32;

  __shared__ alignas(16) uint16_t sX[kBm][kBk + 8];
  __shared__ alignas(16) uint16_t sW[kBn][kBk + 8];

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * kBn;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;
  const int32_t wn = (wave & 1) * 16;
  const int32_t row_in_16 = lane & 15;
  const int32_t ld_r = tid >> 2;
  const int32_t ld_c = (tid & 3) << 3;

  const int32_t gm_ld = tile_m + ld_r;
  const int32_t gn_ld = tile_n + ld_r;
  const uint16_t* x_r = (gm_ld < M) ? (X_bf16 + static_cast<size_t>(gm_ld) * static_cast<size_t>(K) + ld_c) : nullptr;
  const uint16_t* w_r = (gn_ld < N) ? (W_bf16 + static_cast<size_t>(gn_ld) * static_cast<size_t>(K) + ld_c) : nullptr;

  f32_vec8_t acc{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) acc[i] = 0.0f;

  auto ld16 = [](const uint16_t* p) __attribute__((always_inline)) -> bf16_vec16_t {
    bf16_vec16_t v;
    const uint4 lo = *reinterpret_cast<const uint4*>(p);
    const uint4 hi = *reinterpret_cast<const uint4*>(p + 8);
    __builtin_memcpy(&v, &lo, 16);
    __builtin_memcpy(reinterpret_cast<char*>(&v) + 16, &hi, 16);
    return v;
  };

  for (int32_t k0 = 0; k0 < K; k0 += kBk) {
    const bool k_ok = (k0 + ld_c + 8 <= K);
    *reinterpret_cast<uint4*>(&sX[ld_r][ld_c]) =
        (x_r && k_ok) ? *reinterpret_cast<const uint4*>(x_r + k0) : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sW[ld_r][ld_c]) =
        (w_r && k_ok) ? *reinterpret_cast<const uint4*>(w_r + k0) : make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const bf16_vec16_t fa = ld16(&sX[wm + row_in_16][ks]);
      const bf16_vec16_t fb = ld16(&sW[wn + row_in_16][ks]);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa, fb, acc);
    }
    __syncthreads();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = tile_n + wn + col;
  if (gn < N) {
    const float b_val = bias ? bias[gn] : 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = tile_m + wm + i * 2 + half_off;
      if (gm < M) {
        Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[i] + b_val;
      }
    }
  }
}

__device__ __forceinline__ float eng_fast_tanh(float x) noexcept {
  const float ax = fabsf(x);
  if (ax >= 9.0f) return copysignf(1.0f, x);
  const float e = exp2f(-2.8853900817779268147f * ax);
  return copysignf((1.0f - e) / (1.0f + e), x);
}

// Fused MessageGate up-proj (w_forget & w_gain @ z) + tanh combine in ONE WMMA pass!
// Eliminates df_tmp & dg_tmp writes/reads (-48 GB/frame at M=8192!).
// Grid: (ceil(D/64), ceil(M/128)), Block: 256 (8 waves, 128x64 tile, BK=32, 20 KB LDS).
__global__ void __launch_bounds__(256) k_engine_msggate_up_combine_wmma(
    const float* __restrict__ h_cur,
    const float* __restrict__ h_msg,
    const float* __restrict__ z_f32,             // [M, rank]
    const uint16_t* __restrict__ w_forget_bf16,  // [D, rank]
    const uint16_t* __restrict__ w_gain_bf16,    // [D, rank]
    float* __restrict__ out,                     // [M, D]
    int32_t M,
    int32_t D,
    int32_t rank) {
  using bf16_vec16_t = kps::keel::gpu_compat::bf16_vec16_t;
  using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 128;
  const int32_t wm = (wave >> 1) * 32;  // 0, 32, 64, 96
  const int32_t wn = (wave & 1) * 32;   // 0, 32
  const int32_t row_in_16 = lane & 15;

  __shared__ union {
    struct {
      alignas(16) uint16_t sZ[128][32 + 8];
      alignas(16) uint16_t sWf[64][32 + 8];
      alignas(16) uint16_t sWg[64][32 + 8];
    } gemm;
    struct {
      alignas(16) float sF[32][64 + 4];
      alignas(16) float sG[32][64 + 4];
    } epi;
  } sm;

  f32_vec8_t acc_f[2][2]{};
  f32_vec8_t acc_g[2][2]{};
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        acc_f[im][in][i] = 0.0f;
        acc_g[im][in][i] = 0.0f;
      }
    }
  }

  const int32_t zr0 = tid >> 2;         // 0..63
  const int32_t zc = (tid & 3) << 3;    // 0, 8, 16, 24
  const int32_t wr = tid >> 2;          // 0..63
  const int32_t wc = (tid & 3) << 3;    // 0, 8, 16, 24
  const int32_t gn_w = tile_n + wr;

  for (int32_t k0 = 0; k0 < rank; k0 += 32) {
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t lr = zr0 + p * 64;
      const int32_t gm = tile_m + lr;
      if (gm < M && (k0 + zc + 7) < rank) {
        const float* zp = z_f32 + static_cast<size_t>(gm) * static_cast<size_t>(rank) + k0 + zc;
        const float4 v0 = *reinterpret_cast<const float4*>(zp);
        const float4 v1 = *reinterpret_cast<const float4*>(zp + 4);
        *reinterpret_cast<uint4*>(&sm.gemm.sZ[lr][zc]) = make_uint4(
            static_cast<uint32_t>(eng_f32_to_bf16(v0.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.y)) << 16u),
            static_cast<uint32_t>(eng_f32_to_bf16(v0.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.w)) << 16u),
            static_cast<uint32_t>(eng_f32_to_bf16(v1.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.y)) << 16u),
            static_cast<uint32_t>(eng_f32_to_bf16(v1.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.w)) << 16u));
      } else {
        *reinterpret_cast<uint4*>(&sm.gemm.sZ[lr][zc]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (gn_w < D && (k0 + wc + 7) < rank) {
      const size_t woff = static_cast<size_t>(gn_w) * static_cast<size_t>(rank) + k0 + wc;
      *reinterpret_cast<uint4*>(&sm.gemm.sWf[wr][wc]) = *reinterpret_cast<const uint4*>(w_forget_bf16 + woff);
      *reinterpret_cast<uint4*>(&sm.gemm.sWg[wr][wc]) = *reinterpret_cast<const uint4*>(w_gain_bf16 + woff);
    } else {
      *reinterpret_cast<uint4*>(&sm.gemm.sWf[wr][wc]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sm.gemm.sWg[wr][wc]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    auto ld16 = [](const uint16_t* p) -> bf16_vec16_t {
      bf16_vec16_t v;
      const uint4 lo = *reinterpret_cast<const uint4*>(p);
      const uint4 hi = *reinterpret_cast<const uint4*>(p + 8);
      __builtin_memcpy(&v, &lo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&v) + 16, &hi, 16);
      return v;
    };
#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      const bf16_vec16_t fa0 = ld16(&sm.gemm.sZ[wm + row_in_16][ks]);
      const bf16_vec16_t fa1 = ld16(&sm.gemm.sZ[wm + 16 + row_in_16][ks]);
      const bf16_vec16_t ff0 = ld16(&sm.gemm.sWf[wn + row_in_16][ks]);
      const bf16_vec16_t ff1 = ld16(&sm.gemm.sWf[wn + 16 + row_in_16][ks]);
      const bf16_vec16_t fg0 = ld16(&sm.gemm.sWg[wn + row_in_16][ks]);
      const bf16_vec16_t fg1 = ld16(&sm.gemm.sWg[wn + 16 + row_in_16][ks]);
      acc_f[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, ff0, acc_f[0][0]);
      acc_f[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, ff1, acc_f[0][1]);
      acc_f[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, ff0, acc_f[1][0]);
      acc_f[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, ff1, acc_f[1][1]);
      acc_g[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fg0, acc_g[0][0]);
      acc_g[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fg1, acc_g[0][1]);
      acc_g[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fg0, acc_g[1][0]);
      acc_g[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fg1, acc_g[1][1]);
    }
    __syncthreads();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < D) {
#pragma unroll
      for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = tile_m + wm + im * 16 + i * 2 + half_off;
          if (gm < M) {
            const size_t off = static_cast<size_t>(gm) * static_cast<size_t>(D) + static_cast<size_t>(gn);
            out[off] = (1.0f - eng_fast_tanh(acc_f[im][in][i])) * h_cur[off] +
                       eng_fast_tanh(acc_g[im][in][i]) * h_msg[off];
          }
        }
      }
    }
  }
}

// Fused Multi-Slab (1 or 3) MessageGate Up-Proj + Tanh Combine -> BF16 (128x64 tile for M>=128).
// Cuts d_ctrl_tmp DRAM traffic in half (BF16 vs F32) and runs Q+K+V in ONE launch!
// Grid: (n_slabs * ceil(D/64), ceil(M/128), 1), Block: 256.
__global__ void __launch_bounds__(256, 2) k_engine_msggate_qkv_up_combine_bf16_wmma(
    MsgGateUpSlabs slabs,
    int32_t M,
    int32_t D,
    int32_t rank,
    int32_t n_slabs) {
  using bf16_vec16_t = kps::keel::gpu_compat::bf16_vec16_t;
  using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;

  const int32_t n_tiles = (D + 63) / 64;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t si = bx / n_tiles;
  if (si >= n_slabs) return;
  const int32_t tile_n = (bx - si * n_tiles) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 128;

  const float* __restrict__ h_cur = slabs.h_cur[si];
  const uint16_t* __restrict__ h_cur_bf16 = slabs.h_cur_bf16[si];
  const float* __restrict__ h_msg = slabs.h_msg[si];
  const uint16_t* __restrict__ h_msg_bf16 = slabs.h_msg_bf16[si];
  const float* __restrict__ z_f32 = slabs.z_f32[si];
  const uint16_t* __restrict__ w_forget_bf16 = slabs.w_forget[si];
  const uint16_t* __restrict__ w_gain_bf16 = slabs.w_gain[si];
  uint16_t* __restrict__ out_bf16 = slabs.out_bf16[si];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;
  const int32_t row_in_16 = lane & 15;

  __shared__ union {
    struct {
      alignas(16) uint16_t sZ[128][64];
      alignas(16) uint16_t sWf[64][64];
      alignas(16) uint16_t sWg[64][64];
    } gemm;
    struct {
      alignas(16) float sF[64][64];
      alignas(16) float sG[64][64];
    } epi;
  } sm;

  f32_vec8_t acc_f[2][2]{};
  f32_vec8_t acc_g[2][2]{};
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        acc_f[im][in][i] = 0.0f;
        acc_g[im][in][i] = 0.0f;
      }
    }
  }

  auto pack_z8 = [](const float4& v0, const float4& v1) __attribute__((always_inline)) -> uint4 {
    return make_uint4(
        static_cast<uint32_t>(eng_f32_to_bf16(v0.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.y)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v0.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.w)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v1.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.y)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v1.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.w)) << 16u));
  };
  auto ld16_2x8 = [](const uint16_t* p0, const uint16_t* p1) __attribute__((always_inline)) -> bf16_vec16_t {
    const uint4 a = *reinterpret_cast<const uint4*>(p0);
    const uint4 b = *reinterpret_cast<const uint4*>(p1);
    uint32_t tmp[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    bf16_vec16_t v;
    __builtin_memcpy(&v, tmp, sizeof(v));
    return v;
  };

  if (rank == 64) {
    const int32_t ld_r0 = tid >> 3;        // 0..31
    const int32_t ld_c = (tid & 7) << 3;   // 0..56 step 8
    const int32_t swz0 = ld_c ^ ((ld_r0 & 7) << 3);
    const int32_t row_swz = (row_in_16 & 7) << 3;

    uint4 z0{}, z1{}, z2{}, z3{};
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      const int32_t lr = ld_r0 + p * 32;
      const int32_t gm = tile_m + lr;
      uint4 zv = make_uint4(0u, 0u, 0u, 0u);
      if (gm < M) {
        const float* zp = z_f32 + static_cast<size_t>(gm) * 64u + ld_c;
        zv = pack_z8(*reinterpret_cast<const float4*>(zp), *reinterpret_cast<const float4*>(zp + 4));
      }
      if (p == 0) z0 = zv;
      else if (p == 1) z1 = zv;
      else if (p == 2) z2 = zv;
      else z3 = zv;
    }
    uint4 wf0{}, wf1{}, wg0{}, wg1{};
    const int32_t gn0 = tile_n + ld_r0;
    const int32_t gn1 = tile_n + ld_r0 + 32;
    if (gn0 < D) {
      const size_t woff = static_cast<size_t>(gn0) * 64u + ld_c;
      wf0 = *reinterpret_cast<const uint4*>(w_forget_bf16 + woff);
      wg0 = *reinterpret_cast<const uint4*>(w_gain_bf16 + woff);
    }
    if (gn1 < D) {
      const size_t woff = static_cast<size_t>(gn1) * 64u + ld_c;
      wf1 = *reinterpret_cast<const uint4*>(w_forget_bf16 + woff);
      wg1 = *reinterpret_cast<const uint4*>(w_gain_bf16 + woff);
    }
    *reinterpret_cast<uint4*>(&sm.gemm.sZ[ld_r0][swz0]) = z0;
    *reinterpret_cast<uint4*>(&sm.gemm.sZ[ld_r0 + 32][swz0]) = z1;
    *reinterpret_cast<uint4*>(&sm.gemm.sZ[ld_r0 + 64][swz0]) = z2;
    *reinterpret_cast<uint4*>(&sm.gemm.sZ[ld_r0 + 96][swz0]) = z3;
    *reinterpret_cast<uint4*>(&sm.gemm.sWf[ld_r0][swz0]) = wf0;
    *reinterpret_cast<uint4*>(&sm.gemm.sWf[ld_r0 + 32][swz0]) = wf1;
    *reinterpret_cast<uint4*>(&sm.gemm.sWg[ld_r0][swz0]) = wg0;
    *reinterpret_cast<uint4*>(&sm.gemm.sWg[ld_r0 + 32][swz0]) = wg1;
    eng_lds_wg_barrier();

#if defined(__CUDACC__)
#pragma unroll
    for (int32_t ks = 0; ks < 64; ks += 16) {
      const auto fa0 = kps::keel::gpu_compat::ld_ampere_a_swiz64(sm.gemm.sZ, wm, ks, lane);
      const auto fa1 = kps::keel::gpu_compat::ld_ampere_a_swiz64(sm.gemm.sZ, wm + 16, ks, lane);
      const auto ff0 = kps::keel::gpu_compat::ld_ampere_b_swiz64(sm.gemm.sWf, wn, ks, lane);
      const auto ff1 = kps::keel::gpu_compat::ld_ampere_b_swiz64(sm.gemm.sWf, wn + 16, ks, lane);
      const auto fg0 = kps::keel::gpu_compat::ld_ampere_b_swiz64(sm.gemm.sWg, wn, ks, lane);
      const auto fg1 = kps::keel::gpu_compat::ld_ampere_b_swiz64(sm.gemm.sWg, wn + 16, ks, lane);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, ff0, acc_f[0][0]);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, ff1, acc_f[0][1]);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, ff0, acc_f[1][0]);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, ff1, acc_f[1][1]);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fg0, acc_g[0][0]);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fg1, acc_g[0][1]);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fg0, acc_g[1][0]);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fg1, acc_g[1][1]);
    }
#else
#pragma unroll
    for (int32_t ks = 0; ks < 64; ks += 16) {
      const int32_t ks0 = ks ^ row_swz;
      const int32_t ks1 = (ks + 8) ^ row_swz;
      const bf16_vec16_t fa0 = ld16_2x8(&sm.gemm.sZ[wm + row_in_16][ks0], &sm.gemm.sZ[wm + row_in_16][ks1]);
      const bf16_vec16_t fa1 = ld16_2x8(&sm.gemm.sZ[wm + 16 + row_in_16][ks0], &sm.gemm.sZ[wm + 16 + row_in_16][ks1]);
      const bf16_vec16_t ff0 = ld16_2x8(&sm.gemm.sWf[wn + row_in_16][ks0], &sm.gemm.sWf[wn + row_in_16][ks1]);
      const bf16_vec16_t ff1 = ld16_2x8(&sm.gemm.sWf[wn + 16 + row_in_16][ks0], &sm.gemm.sWf[wn + 16 + row_in_16][ks1]);
      const bf16_vec16_t fg0 = ld16_2x8(&sm.gemm.sWg[wn + row_in_16][ks0], &sm.gemm.sWg[wn + row_in_16][ks1]);
      const bf16_vec16_t fg1 = ld16_2x8(&sm.gemm.sWg[wn + 16 + row_in_16][ks0], &sm.gemm.sWg[wn + 16 + row_in_16][ks1]);
      acc_f[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, ff0, acc_f[0][0]);
      acc_f[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, ff1, acc_f[0][1]);
      acc_f[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, ff0, acc_f[1][0]);
      acc_f[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, ff1, acc_f[1][1]);
      acc_g[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fg0, acc_g[0][0]);
      acc_g[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fg1, acc_g[0][1]);
      acc_g[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fg0, acc_g[1][0]);
      acc_g[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fg1, acc_g[1][1]);
      __builtin_amdgcn_sched_barrier(0);
    }
#endif
    eng_lds_wg_barrier();
  } else {
    const int32_t zr0 = tid >> 2;
    const int32_t zc = (tid & 3) << 3;
    const int32_t wr = tid >> 2;
    const int32_t wc = (tid & 3) << 3;
    const int32_t gn_w = tile_n + wr;

    for (int32_t k0 = 0; k0 < rank; k0 += 32) {
#pragma unroll
      for (int32_t p = 0; p < 2; ++p) {
        const int32_t lr = zr0 + p * 64;
        const int32_t gm = tile_m + lr;
        if (gm < M && (k0 + zc + 7) < rank) {
          const float* zp = z_f32 + static_cast<size_t>(gm) * static_cast<size_t>(rank) + k0 + zc;
          *reinterpret_cast<uint4*>(&sm.gemm.sZ[lr][zc]) =
              pack_z8(*reinterpret_cast<const float4*>(zp), *reinterpret_cast<const float4*>(zp + 4));
        } else {
          *reinterpret_cast<uint4*>(&sm.gemm.sZ[lr][zc]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      if (gn_w < D && (k0 + wc + 7) < rank) {
        const size_t woff = static_cast<size_t>(gn_w) * static_cast<size_t>(rank) + k0 + wc;
        *reinterpret_cast<uint4*>(&sm.gemm.sWf[wr][wc]) = *reinterpret_cast<const uint4*>(w_forget_bf16 + woff);
        *reinterpret_cast<uint4*>(&sm.gemm.sWg[wr][wc]) = *reinterpret_cast<const uint4*>(w_gain_bf16 + woff);
      } else {
        *reinterpret_cast<uint4*>(&sm.gemm.sWf[wr][wc]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sm.gemm.sWg[wr][wc]) = make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();

#if defined(__CUDACC__)
      const int32_t gid = lane >> 2;
      const int32_t t4 = (lane & 3) << 1;
      auto ld_lin_a = [&](const uint16_t (*arr)[64], int32_t rb, int32_t ks) __attribute__((always_inline))
          -> kps::keel::gpu_compat::AmpereFragA {
        return {
            *reinterpret_cast<const uint32_t*>(&arr[rb + gid][ks + t4]),
            *reinterpret_cast<const uint32_t*>(&arr[rb + gid + 8][ks + t4]),
            *reinterpret_cast<const uint32_t*>(&arr[rb + gid][ks + 8 + t4]),
            *reinterpret_cast<const uint32_t*>(&arr[rb + gid + 8][ks + 8 + t4]),
        };
      };
      auto ld_lin_b = [&](const uint16_t (*arr)[64], int32_t rb, int32_t ks) __attribute__((always_inline))
          -> kps::keel::gpu_compat::AmpereFragB {
        const auto t = ld_lin_a(arr, rb, ks);
        return {t.r0, t.r2, t.r1, t.r3};
      };
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const auto fa0 = ld_lin_a(sm.gemm.sZ, wm, ks);
        const auto fa1 = ld_lin_a(sm.gemm.sZ, wm + 16, ks);
        const auto ff0 = ld_lin_b(sm.gemm.sWf, wn, ks);
        const auto ff1 = ld_lin_b(sm.gemm.sWf, wn + 16, ks);
        const auto fg0 = ld_lin_b(sm.gemm.sWg, wn, ks);
        const auto fg1 = ld_lin_b(sm.gemm.sWg, wn + 16, ks);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, ff0, acc_f[0][0]);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, ff1, acc_f[0][1]);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, ff0, acc_f[1][0]);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, ff1, acc_f[1][1]);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fg0, acc_g[0][0]);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fg1, acc_g[0][1]);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fg0, acc_g[1][0]);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fg1, acc_g[1][1]);
      }
#else
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const bf16_vec16_t fa0 = ld16_2x8(&sm.gemm.sZ[wm + row_in_16][ks], &sm.gemm.sZ[wm + row_in_16][ks + 8]);
        const bf16_vec16_t fa1 = ld16_2x8(&sm.gemm.sZ[wm + 16 + row_in_16][ks], &sm.gemm.sZ[wm + 16 + row_in_16][ks + 8]);
        const bf16_vec16_t ff0 = ld16_2x8(&sm.gemm.sWf[wn + row_in_16][ks], &sm.gemm.sWf[wn + row_in_16][ks + 8]);
        const bf16_vec16_t ff1 = ld16_2x8(&sm.gemm.sWf[wn + 16 + row_in_16][ks], &sm.gemm.sWf[wn + 16 + row_in_16][ks + 8]);
        const bf16_vec16_t fg0 = ld16_2x8(&sm.gemm.sWg[wn + row_in_16][ks], &sm.gemm.sWg[wn + row_in_16][ks + 8]);
        const bf16_vec16_t fg1 = ld16_2x8(&sm.gemm.sWg[wn + 16 + row_in_16][ks], &sm.gemm.sWg[wn + 16 + row_in_16][ks + 8]);
        acc_f[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, ff0, acc_f[0][0]);
        acc_f[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, ff1, acc_f[0][1]);
        acc_f[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, ff0, acc_f[1][0]);
        acc_f[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, ff1, acc_f[1][1]);
        acc_g[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fg0, acc_g[0][0]);
        acc_g[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fg1, acc_g[0][1]);
        acc_g[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fg0, acc_g[1][0]);
        acc_g[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fg1, acc_g[1][1]);
      }
#endif
      __syncthreads();
    }
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t epi_r = tid >> 3;        // 0..31
  const int32_t epi_c8 = (tid & 7) << 3; // 0, 8, ..., 56
  const int32_t gn_epi = tile_n + epi_c8;
  const bool epi_c_ok = (gn_epi + 7 < D);
  const int32_t m_half_self = wave >> 2;
  const int32_t m_sub_self = (wave >> 1) & 1;

#pragma unroll
  for (int32_t m_grp = 0; m_grp < 2; ++m_grp) {
    if (m_half_self == m_grp) {
#pragma unroll
      for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
        for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
          for (int32_t i = 0; i < 8; ++i) {
#if defined(__CUDACC__)
            const int32_t lr_local = m_sub_self * 32 + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
            const int32_t lc = wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
#else
            const int32_t lr_local = m_sub_self * 32 + im * 16 + i * 2 + half_off;
            const int32_t lc = wn + in * 16 + col;
#endif
            const int32_t lc_swz = lc ^ ((lr_local & 3) << 2);
            sm.epi.sF[lr_local][lc_swz] = acc_f[im][in][i];
            sm.epi.sG[lr_local][lc_swz] = acc_g[im][in][i];
          }
        }
      }
    }
    eng_lds_wg_barrier();
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t lr = epi_r + p * 32;
      const int32_t gm_epi = tile_m + m_grp * 64 + lr;
      if (gm_epi < M) {
        const int32_t r_swz = (lr & 3) << 2;
        if (epi_c_ok) {
          const size_t off = static_cast<size_t>(gm_epi) * static_cast<size_t>(D) + static_cast<size_t>(gn_epi);
          float4 hc0, hc1;
          if (h_cur_bf16) {
            const uint4 cu = *reinterpret_cast<const uint4*>(h_cur_bf16 + off);
            hc0 = make_float4(
                eng_bf16_to_f32(static_cast<uint16_t>(cu.x & 0xffffu)),
                eng_bf16_to_f32(static_cast<uint16_t>(cu.x >> 16u)),
                eng_bf16_to_f32(static_cast<uint16_t>(cu.y & 0xffffu)),
                eng_bf16_to_f32(static_cast<uint16_t>(cu.y >> 16u)));
            hc1 = make_float4(
                eng_bf16_to_f32(static_cast<uint16_t>(cu.z & 0xffffu)),
                eng_bf16_to_f32(static_cast<uint16_t>(cu.z >> 16u)),
                eng_bf16_to_f32(static_cast<uint16_t>(cu.w & 0xffffu)),
                eng_bf16_to_f32(static_cast<uint16_t>(cu.w >> 16u)));
          } else {
            hc0 = *reinterpret_cast<const float4*>(h_cur + off);
            hc1 = *reinterpret_cast<const float4*>(h_cur + off + 4);
          }
          float4 hm0, hm1;
          if (h_msg_bf16) {
            const uint4 hu = *reinterpret_cast<const uint4*>(h_msg_bf16 + off);
            hm0 = make_float4(
                eng_bf16_to_f32(static_cast<uint16_t>(hu.x & 0xffffu)),
                eng_bf16_to_f32(static_cast<uint16_t>(hu.x >> 16u)),
                eng_bf16_to_f32(static_cast<uint16_t>(hu.y & 0xffffu)),
                eng_bf16_to_f32(static_cast<uint16_t>(hu.y >> 16u)));
            hm1 = make_float4(
                eng_bf16_to_f32(static_cast<uint16_t>(hu.z & 0xffffu)),
                eng_bf16_to_f32(static_cast<uint16_t>(hu.z >> 16u)),
                eng_bf16_to_f32(static_cast<uint16_t>(hu.w & 0xffffu)),
                eng_bf16_to_f32(static_cast<uint16_t>(hu.w >> 16u)));
          } else {
            hm0 = *reinterpret_cast<const float4*>(h_msg + off);
            hm1 = *reinterpret_cast<const float4*>(h_msg + off + 4);
          }
          const int32_t c4_0 = epi_c8 ^ r_swz;
          const int32_t c4_1 = (epi_c8 + 4) ^ r_swz;
          const float4 f0 = *reinterpret_cast<const float4*>(&sm.epi.sF[lr][c4_0]);
          const float4 f1 = *reinterpret_cast<const float4*>(&sm.epi.sF[lr][c4_1]);
          const float4 g0 = *reinterpret_cast<const float4*>(&sm.epi.sG[lr][c4_0]);
          const float4 g1 = *reinterpret_cast<const float4*>(&sm.epi.sG[lr][c4_1]);
          const float r0 = (1.0f - eng_fast_tanh(f0.x)) * hc0.x + eng_fast_tanh(g0.x) * hm0.x;
          const float r1 = (1.0f - eng_fast_tanh(f0.y)) * hc0.y + eng_fast_tanh(g0.y) * hm0.y;
          const float r2 = (1.0f - eng_fast_tanh(f0.z)) * hc0.z + eng_fast_tanh(g0.z) * hm0.z;
          const float r3 = (1.0f - eng_fast_tanh(f0.w)) * hc0.w + eng_fast_tanh(g0.w) * hm0.w;
          const float r4 = (1.0f - eng_fast_tanh(f1.x)) * hc1.x + eng_fast_tanh(g1.x) * hm1.x;
          const float r5 = (1.0f - eng_fast_tanh(f1.y)) * hc1.y + eng_fast_tanh(g1.y) * hm1.y;
          const float r6 = (1.0f - eng_fast_tanh(f1.z)) * hc1.z + eng_fast_tanh(g1.z) * hm1.z;
          const float r7 = (1.0f - eng_fast_tanh(f1.w)) * hc1.w + eng_fast_tanh(g1.w) * hm1.w;
          *reinterpret_cast<uint4*>(out_bf16 + off) = make_uint4(
              static_cast<uint32_t>(eng_f32_to_bf16(r0)) | (static_cast<uint32_t>(eng_f32_to_bf16(r1)) << 16u),
              static_cast<uint32_t>(eng_f32_to_bf16(r2)) | (static_cast<uint32_t>(eng_f32_to_bf16(r3)) << 16u),
              static_cast<uint32_t>(eng_f32_to_bf16(r4)) | (static_cast<uint32_t>(eng_f32_to_bf16(r5)) << 16u),
              static_cast<uint32_t>(eng_f32_to_bf16(r6)) | (static_cast<uint32_t>(eng_f32_to_bf16(r7)) << 16u));
        } else {
          for (int32_t dc = 0; dc < 8; ++dc) {
            if (gn_epi + dc < D) {
              const size_t off = static_cast<size_t>(gm_epi) * static_cast<size_t>(D) + static_cast<size_t>(gn_epi + dc);
              const float hc = h_cur_bf16 ? eng_bf16_to_f32(h_cur_bf16[off]) : h_cur[off];
              const float hm = h_msg_bf16 ? eng_bf16_to_f32(h_msg_bf16[off]) : h_msg[off];
              const int32_t c_swz = (epi_c8 + dc) ^ r_swz;
              const float val = (1.0f - eng_fast_tanh(sm.epi.sF[lr][c_swz])) * hc +
                                eng_fast_tanh(sm.epi.sG[lr][c_swz]) * hm;
              out_bf16[off] = eng_f32_to_bf16(val);
            }
          }
        }
      }
    }
    if (m_grp == 0) eng_lds_wg_barrier();
  }
}

// Low-M (32..127) 32x64 tile version (100% warp util across 4 warps, 12.5 KB LDS).
// Grid: (n_slabs * ceil(D/64), ceil(M/32), 1), Block: 128.
__global__ void __launch_bounds__(128) k_engine_msggate_qkv_up_combine_32x64_bf16_wmma(
    MsgGateUpSlabs slabs,
    int32_t M,
    int32_t D,
    int32_t rank,
    int32_t n_slabs) {
  using bf16_vec16_t = kps::keel::gpu_compat::bf16_vec16_t;
  using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;

  const int32_t n_tiles = (D + 63) / 64;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t si = bx / n_tiles;
  if (si >= n_slabs) return;
  const int32_t tile_n = (bx - si * n_tiles) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 32;

  const float* __restrict__ h_cur = slabs.h_cur[si];
  const uint16_t* __restrict__ h_cur_bf16 = slabs.h_cur_bf16[si];
  const float* __restrict__ h_msg = slabs.h_msg[si];
  const uint16_t* __restrict__ h_msg_bf16 = slabs.h_msg_bf16[si];
  const float* __restrict__ z_f32 = slabs.z_f32[si];
  const uint16_t* __restrict__ w_forget_bf16 = slabs.w_forget[si];
  const uint16_t* __restrict__ w_gain_bf16 = slabs.w_gain[si];
  uint16_t* __restrict__ out_bf16 = slabs.out_bf16[si];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wn = wave * 16;
  const int32_t row_in_16 = lane & 15;

  __shared__ alignas(16) uint16_t sZ[32][32 + 8];
  __shared__ alignas(16) uint16_t sWf[64][32 + 8];
  __shared__ alignas(16) uint16_t sWg[64][32 + 8];

  f32_vec8_t acc_f[2]{};
  f32_vec8_t acc_g[2]{};
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_f[im][i] = 0.0f;
      acc_g[im][i] = 0.0f;
    }
  }

  const int32_t zr = tid >> 2;
  const int32_t zc = (tid & 3) << 3;
  const int32_t wr0 = tid >> 2;       // 0..31
  const int32_t wc = (tid & 3) << 3;

  for (int32_t k0 = 0; k0 < rank; k0 += 32) {
    const int32_t gm_z = tile_m + zr;
    if (gm_z < M && (k0 + zc + 7) < rank) {
      const float* zp = z_f32 + static_cast<size_t>(gm_z) * static_cast<size_t>(rank) + k0 + zc;
      const float4 v0 = *reinterpret_cast<const float4*>(zp);
      const float4 v1 = *reinterpret_cast<const float4*>(zp + 4);
      *reinterpret_cast<uint4*>(&sZ[zr][zc]) = make_uint4(
          static_cast<uint32_t>(eng_f32_to_bf16(v0.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.y)) << 16u),
          static_cast<uint32_t>(eng_f32_to_bf16(v0.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.w)) << 16u),
          static_cast<uint32_t>(eng_f32_to_bf16(v1.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.y)) << 16u),
          static_cast<uint32_t>(eng_f32_to_bf16(v1.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.w)) << 16u));
    } else {
      *reinterpret_cast<uint4*>(&sZ[zr][zc]) = make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t lr = wr0 + p * 32;
      const int32_t gn_w = tile_n + lr;
      if (gn_w < D && (k0 + wc + 7) < rank) {
        const size_t woff = static_cast<size_t>(gn_w) * static_cast<size_t>(rank) + k0 + wc;
        *reinterpret_cast<uint4*>(&sWf[lr][wc]) = *reinterpret_cast<const uint4*>(w_forget_bf16 + woff);
        *reinterpret_cast<uint4*>(&sWg[lr][wc]) = *reinterpret_cast<const uint4*>(w_gain_bf16 + woff);
      } else {
        *reinterpret_cast<uint4*>(&sWf[lr][wc]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sWg[lr][wc]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    auto ld16 = [](const uint16_t* p) -> bf16_vec16_t {
      bf16_vec16_t v;
      const uint4 lo = *reinterpret_cast<const uint4*>(p);
      const uint4 hi = *reinterpret_cast<const uint4*>(p + 8);
      __builtin_memcpy(&v, &lo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&v) + 16, &hi, 16);
      return v;
    };
#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      const bf16_vec16_t fa0 = ld16(&sZ[row_in_16][ks]);
      const bf16_vec16_t fa1 = ld16(&sZ[16 + row_in_16][ks]);
      const bf16_vec16_t ff = ld16(&sWf[wn + row_in_16][ks]);
      const bf16_vec16_t fg = ld16(&sWg[wn + row_in_16][ks]);
      acc_f[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, ff, acc_f[0]);
      acc_f[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, ff, acc_f[1]);
      acc_g[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fg, acc_g[0]);
      acc_g[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fg, acc_g[1]);
    }
    __syncthreads();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = tile_n + wn + col;
  if (gn < D) {
#pragma unroll
    for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = tile_m + im * 16 + i * 2 + half_off;
        if (gm < M) {
          const size_t off = static_cast<size_t>(gm) * static_cast<size_t>(D) + static_cast<size_t>(gn);
          const float hc = h_cur_bf16 ? eng_bf16_to_f32(h_cur_bf16[off]) : h_cur[off];
          const float hm = h_msg_bf16 ? eng_bf16_to_f32(h_msg_bf16[off]) : h_msg[off];
          const float val = (1.0f - eng_fast_tanh(acc_f[im][i])) * hc +
                            eng_fast_tanh(acc_g[im][i]) * hm;
          out_bf16[off] = eng_f32_to_bf16(val);
        }
      }
    }
  }
}

// 3-slab SWA shared-h_cur MessageGate Up-Proj + Tanh Combine -> BF16 (32x64 tile, 256 threads, 20 KB LDS).
// Loads h_cur_bf16 ONCE into registers across Q, K, V (-67% h_cur DRAM reads across 22 SWA layers!).
// Grid: (ceil(D/64), ceil(M/32), 1), Block: 256. Requires rank == 64, (D & 7) == 0.
__global__ void __launch_bounds__(256) k_engine_msggate_qkv_up_combine_swa_bf16_wmma(
    MsgGateUpSlabs slabs,
    int32_t M,
    int32_t D,
    int32_t rank) {
  using bf16_vec16_t = kps::keel::gpu_compat::bf16_vec16_t;
  using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;
  if (rank != 64) return;

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 32;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 16;   // 0 or 16
  const int32_t wn = (wave & 3) * 16;    // 0, 16, 32, 48
  const int32_t row_in_16 = lane & 15;

  __shared__ union {
    struct {
      alignas(16) uint16_t sZ[32][64];
      alignas(16) uint16_t sWf[64][64];
      alignas(16) uint16_t sWg[64][64];
    } gemm;
    struct {
      alignas(16) float sF[32][64];
      alignas(16) float sG[32][64];
    } epi;
  } sm;

  auto pack_z8 = [](const float4& v0, const float4& v1) __attribute__((always_inline)) -> uint4 {
    return make_uint4(
        static_cast<uint32_t>(eng_f32_to_bf16(v0.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.y)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v0.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.w)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v1.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.y)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v1.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.w)) << 16u));
  };
  auto ld16_2x8 = [](const uint16_t* p0, const uint16_t* p1) __attribute__((always_inline)) -> bf16_vec16_t {
    const uint4 a = *reinterpret_cast<const uint4*>(p0);
    const uint4 b = *reinterpret_cast<const uint4*>(p1);
    uint32_t tmp[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    bf16_vec16_t v;
    __builtin_memcpy(&v, tmp, sizeof(v));
    return v;
  };

  f32_vec8_t acc_f[3]{};
  f32_vec8_t acc_g[3]{};
#pragma unroll
  for (int32_t si = 0; si < 3; ++si) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_f[si][i] = 0.0f;
      acc_g[si][i] = 0.0f;
    }
  }

  const int32_t ld_r0 = tid >> 3;        // 0..31
  const int32_t ld_c = (tid & 7) << 3;   // 0..56 step 8
  const int32_t swz0 = ld_c ^ ((ld_r0 & 7) << 3);
  const int32_t row_swz = (row_in_16 & 7) << 3;
  const int32_t gm_ld = tile_m + ld_r0;
  const int32_t gn0 = tile_n + ld_r0;
  const int32_t gn1 = tile_n + ld_r0 + 32;

  const uint4 cu = (gm_ld < M && (tile_n + ld_c + 7 < D))
      ? *reinterpret_cast<const uint4*>(
            slabs.h_cur_bf16[0] + static_cast<size_t>(gm_ld) * static_cast<size_t>(D) + static_cast<size_t>(tile_n + ld_c))
      : make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
  for (int32_t si = 0; si < 3; ++si) {
    uint4 zv = make_uint4(0u, 0u, 0u, 0u);
    if (gm_ld < M) {
      const float* zp = slabs.z_f32[si] + static_cast<size_t>(gm_ld) * 64u + ld_c;
      zv = pack_z8(*reinterpret_cast<const float4*>(zp), *reinterpret_cast<const float4*>(zp + 4));
    }
    uint4 wf0{}, wf1{}, wg0{}, wg1{};
    if (gn0 < D) {
      const size_t woff = static_cast<size_t>(gn0) * 64u + ld_c;
      wf0 = *reinterpret_cast<const uint4*>(slabs.w_forget[si] + woff);
      wg0 = *reinterpret_cast<const uint4*>(slabs.w_gain[si] + woff);
    }
    if (gn1 < D) {
      const size_t woff = static_cast<size_t>(gn1) * 64u + ld_c;
      wf1 = *reinterpret_cast<const uint4*>(slabs.w_forget[si] + woff);
      wg1 = *reinterpret_cast<const uint4*>(slabs.w_gain[si] + woff);
    }
    *reinterpret_cast<uint4*>(&sm.gemm.sZ[ld_r0][swz0]) = zv;
    *reinterpret_cast<uint4*>(&sm.gemm.sWf[ld_r0][swz0]) = wf0;
    *reinterpret_cast<uint4*>(&sm.gemm.sWf[ld_r0 + 32][swz0]) = wf1;
    *reinterpret_cast<uint4*>(&sm.gemm.sWg[ld_r0][swz0]) = wg0;
    *reinterpret_cast<uint4*>(&sm.gemm.sWg[ld_r0 + 32][swz0]) = wg1;
    eng_lds_wg_barrier();
#pragma unroll
    for (int32_t ks = 0; ks < 64; ks += 16) {
      const int32_t ks0 = ks ^ row_swz;
      const int32_t ks1 = (ks + 8) ^ row_swz;
      const bf16_vec16_t fa = ld16_2x8(&sm.gemm.sZ[wm + row_in_16][ks0], &sm.gemm.sZ[wm + row_in_16][ks1]);
      const bf16_vec16_t ff = ld16_2x8(&sm.gemm.sWf[wn + row_in_16][ks0], &sm.gemm.sWf[wn + row_in_16][ks1]);
      const bf16_vec16_t fg = ld16_2x8(&sm.gemm.sWg[wn + row_in_16][ks0], &sm.gemm.sWg[wn + row_in_16][ks1]);
      acc_f[si] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa, ff, acc_f[si]);
      acc_g[si] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa, fg, acc_g[si]);
      __builtin_amdgcn_sched_barrier(0);
    }
    eng_lds_wg_barrier();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn_epi = tile_n + ld_c;
  const bool epi_c_ok = (gn_epi + 7 < D);
  const int32_t r_swz = (ld_r0 & 3) << 2;
  const float4 hc0 = make_float4(
      eng_bf16_to_f32(static_cast<uint16_t>(cu.x & 0xffffu)),
      eng_bf16_to_f32(static_cast<uint16_t>(cu.x >> 16u)),
      eng_bf16_to_f32(static_cast<uint16_t>(cu.y & 0xffffu)),
      eng_bf16_to_f32(static_cast<uint16_t>(cu.y >> 16u)));
  const float4 hc1 = make_float4(
      eng_bf16_to_f32(static_cast<uint16_t>(cu.z & 0xffffu)),
      eng_bf16_to_f32(static_cast<uint16_t>(cu.z >> 16u)),
      eng_bf16_to_f32(static_cast<uint16_t>(cu.w & 0xffffu)),
      eng_bf16_to_f32(static_cast<uint16_t>(cu.w >> 16u)));

#pragma unroll
  for (int32_t si = 0; si < 3; ++si) {
    const int32_t lc = wn + col;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t lr_local = wm + i * 2 + half_off;
      const int32_t lc_swz = lc ^ ((lr_local & 3) << 2);
      sm.epi.sF[lr_local][lc_swz] = acc_f[si][i];
      sm.epi.sG[lr_local][lc_swz] = acc_g[si][i];
    }
    eng_lds_wg_barrier();
    if (gm_ld < M && epi_c_ok) {
      const size_t off = static_cast<size_t>(gm_ld) * static_cast<size_t>(D) + static_cast<size_t>(gn_epi);
      const uint4 hu = *reinterpret_cast<const uint4*>(slabs.h_msg_bf16[si] + off);
      const int32_t c4_0 = ld_c ^ r_swz;
      const int32_t c4_1 = (ld_c + 4) ^ r_swz;
      const float4 f0 = *reinterpret_cast<const float4*>(&sm.epi.sF[ld_r0][c4_0]);
      const float4 f1 = *reinterpret_cast<const float4*>(&sm.epi.sF[ld_r0][c4_1]);
      const float4 g0 = *reinterpret_cast<const float4*>(&sm.epi.sG[ld_r0][c4_0]);
      const float4 g1 = *reinterpret_cast<const float4*>(&sm.epi.sG[ld_r0][c4_1]);
      const float r0 = (1.0f - eng_fast_tanh(f0.x)) * hc0.x + eng_fast_tanh(g0.x) * eng_bf16_to_f32(static_cast<uint16_t>(hu.x & 0xffffu));
      const float r1 = (1.0f - eng_fast_tanh(f0.y)) * hc0.y + eng_fast_tanh(g0.y) * eng_bf16_to_f32(static_cast<uint16_t>(hu.x >> 16u));
      const float r2 = (1.0f - eng_fast_tanh(f0.z)) * hc0.z + eng_fast_tanh(g0.z) * eng_bf16_to_f32(static_cast<uint16_t>(hu.y & 0xffffu));
      const float r3 = (1.0f - eng_fast_tanh(f0.w)) * hc0.w + eng_fast_tanh(g0.w) * eng_bf16_to_f32(static_cast<uint16_t>(hu.y >> 16u));
      const float r4 = (1.0f - eng_fast_tanh(f1.x)) * hc1.x + eng_fast_tanh(g1.x) * eng_bf16_to_f32(static_cast<uint16_t>(hu.z & 0xffffu));
      const float r5 = (1.0f - eng_fast_tanh(f1.y)) * hc1.y + eng_fast_tanh(g1.y) * eng_bf16_to_f32(static_cast<uint16_t>(hu.z >> 16u));
      const float r6 = (1.0f - eng_fast_tanh(f1.z)) * hc1.z + eng_fast_tanh(g1.z) * eng_bf16_to_f32(static_cast<uint16_t>(hu.w & 0xffffu));
      const float r7 = (1.0f - eng_fast_tanh(f1.w)) * hc1.w + eng_fast_tanh(g1.w) * eng_bf16_to_f32(static_cast<uint16_t>(hu.w >> 16u));
      *reinterpret_cast<uint4*>(slabs.out_bf16[si] + off) = make_uint4(
          static_cast<uint32_t>(eng_f32_to_bf16(r0)) | (static_cast<uint32_t>(eng_f32_to_bf16(r1)) << 16u),
          static_cast<uint32_t>(eng_f32_to_bf16(r2)) | (static_cast<uint32_t>(eng_f32_to_bf16(r3)) << 16u),
          static_cast<uint32_t>(eng_f32_to_bf16(r4)) | (static_cast<uint32_t>(eng_f32_to_bf16(r5)) << 16u),
          static_cast<uint32_t>(eng_f32_to_bf16(r6)) | (static_cast<uint32_t>(eng_f32_to_bf16(r7)) << 16u));
    }
    if (si < 2) eng_lds_wg_barrier();
  }
}

template <int32_t kBlockThreads, int32_t kChunks>
__device__ __forceinline__ void eng_rmsnorm_bf16_slabs_impl(
    RmsNormBf16Slabs slabs,
    int32_t M,
    int32_t D,
    float eps,
    int32_t n_slabs) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t si = static_cast<int32_t>(blockIdx.y);
  if (m >= M || si >= n_slabs) return;

  constexpr int32_t kWaves = (kBlockThreads + 31) / 32;
  __shared__ float smem[kWaves];
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const uint16_t* xr = slabs.in_bf16[si] + row_off;
  const float* weight = slabs.weight[si];
  uint16_t* ybf = slabs.out_bf16[si] ? (slabs.out_bf16[si] + row_off) : nullptr;
  float* yf = slabs.out_f32[si] ? (slabs.out_f32[si] + row_off) : nullptr;

  const int32_t d8 = D >> 3;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint4* x4 = reinterpret_cast<const uint4*>(xr);
  float local_sq = 0.0f;

  if (d8 <= kChunks * kBlockThreads) {
    uint4 cv[kChunks];
#pragma unroll
    for (int32_t k = 0; k < kChunks; ++k) {
      const int32_t j = tid + k * kBlockThreads;
      if (j < d8) {
        const uint4 u = x4[j];
        cv[k] = u;
        const float f0 = eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
        const float f1 = eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
        const float f2 = eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
        const float f3 = eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
        const float f4 = eng_bf16_to_f32(static_cast<uint16_t>(u.z & 0xffffu));
        const float f5 = eng_bf16_to_f32(static_cast<uint16_t>(u.z >> 16u));
        const float f6 = eng_bf16_to_f32(static_cast<uint16_t>(u.w & 0xffffu));
        const float f7 = eng_bf16_to_f32(static_cast<uint16_t>(u.w >> 16u));
        local_sq = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, local_sq))));
        local_sq = fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, local_sq))));
      }
    }
    local_sq = eng_warp_sum32(local_sq);
    if ((tid & 31) == 0) smem[tid >> 5] = local_sq;
    eng_lds_wg_barrier();
    const float tot = eng_warp_sum32(((tid & 31) < kWaves) ? smem[tid & 31] : 0.0f);
    const float inv = rsqrtf(tot / static_cast<float>(D) + eps);

    const float4* w4 = weight ? reinterpret_cast<const float4*>(weight) : nullptr;
    uint4* ybf4 = ybf ? reinterpret_cast<uint4*>(ybf) : nullptr;
    float4* yf4 = yf ? reinterpret_cast<float4*>(yf) : nullptr;
#pragma unroll
    for (int32_t k = 0; k < kChunks; ++k) {
      const int32_t j = tid + k * kBlockThreads;
      if (j < d8) {
        const uint4 u = cv[k];
        const float4 w0 = w4 ? w4[j * 2] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 w1 = w4 ? w4[j * 2 + 1] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float r0 = eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu)) * inv * w0.x;
        const float r1 = eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u)) * inv * w0.y;
        const float r2 = eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu)) * inv * w0.z;
        const float r3 = eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u)) * inv * w0.w;
        const float r4 = eng_bf16_to_f32(static_cast<uint16_t>(u.z & 0xffffu)) * inv * w1.x;
        const float r5 = eng_bf16_to_f32(static_cast<uint16_t>(u.z >> 16u)) * inv * w1.y;
        const float r6 = eng_bf16_to_f32(static_cast<uint16_t>(u.w & 0xffffu)) * inv * w1.z;
        const float r7 = eng_bf16_to_f32(static_cast<uint16_t>(u.w >> 16u)) * inv * w1.w;
        if (ybf4) {
          ybf4[j] = make_uint4(
              static_cast<uint32_t>(eng_f32_to_bf16(r0)) | (static_cast<uint32_t>(eng_f32_to_bf16(r1)) << 16u),
              static_cast<uint32_t>(eng_f32_to_bf16(r2)) | (static_cast<uint32_t>(eng_f32_to_bf16(r3)) << 16u),
              static_cast<uint32_t>(eng_f32_to_bf16(r4)) | (static_cast<uint32_t>(eng_f32_to_bf16(r5)) << 16u),
              static_cast<uint32_t>(eng_f32_to_bf16(r6)) | (static_cast<uint32_t>(eng_f32_to_bf16(r7)) << 16u));
        }
        if (yf4) {
          yf4[j * 2] = make_float4(r0, r1, r2, r3);
          yf4[j * 2 + 1] = make_float4(r4, r5, r6, r7);
        }
      }
    }
  }
}

// Multi-slab BF16->BF16(+optional F32) register-cached RMSNorm (D <= 4096, (D & 7) == 0).
// Grid: (M, n_slabs, 1), Block: 256.
__global__ void __launch_bounds__(256) k_engine_rmsnorm_bf16_slabs(
    RmsNormBf16Slabs slabs,
    int32_t M,
    int32_t D,
    float eps,
    int32_t n_slabs) {
  eng_rmsnorm_bf16_slabs_impl<256, 2>(slabs, M, D, eps, n_slabs);
}

// Prefill WMMA MessageGate helpers: pack [hc*inv_h, hm*inv_m] into BF16 [M, 2*D] & combine.
__global__ void __launch_bounds__(256) k_engine_msggate_pack_bf16(
    const float* __restrict__ h_cur,
    const float* __restrict__ h_msg,
    const float* __restrict__ inv_in,
    uint16_t* __restrict__ out_bf16,  // [M, 2*D]
    int32_t M,
    int32_t D) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t j = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (m >= M || j >= D) return;
  const float ih = inv_in[static_cast<size_t>(m) * 2u];
  const float im = inv_in[static_cast<size_t>(m) * 2u + 1u];
  const size_t src = static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(j);
  const size_t dst = static_cast<size_t>(m) * static_cast<size_t>(2 * D) + static_cast<size_t>(j);
  out_bf16[dst] = eng_f32_to_bf16(h_cur[src] * ih);
  out_bf16[dst + static_cast<size_t>(D)] = eng_f32_to_bf16(h_msg[src] * im);
}

__global__ void __launch_bounds__(256) k_engine_msggate_combine_f32(
    const float* __restrict__ h_cur,
    const float* __restrict__ h_msg,
    const float* __restrict__ df_in,
    const float* __restrict__ dg_in,
    float* __restrict__ out,
    size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (i < n) {
    out[i] = (1.0f - tanhf(df_in[i])) * h_cur[i] + tanhf(dg_in[i]) * h_msg[i];
  }
}

// Inkling-2-Mini ShortConv4 (static + optional Global per-head dynamic taps):
//   Static:  out = (sum_{tap=0..3} w[c,tap]*x[t-3+tap] + x[t]) / sqrt(5)
//   Dynamic: out = (sum_{tap=0..3} (w[c,tap] + dyn[m,h,3-tap])*x[t-3+tap] + x[t]) / 3.0f
__global__ void __launch_bounds__(256) k_engine_shortconv4_decode_f32(
    const float* __restrict__ x_in,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const float* __restrict__ dyn_w,     // optional [M, n_kv, 4] (lag 0..3)
    int32_t head_dim,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    uint16_t* __restrict__ hist_live,
    uint16_t* __restrict__ hist_trace,
    int32_t n_visits,
    int32_t visit,
    int32_t channels,
    bool add_to_out = false) {
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (sp_idx >= n_spans || c >= channels) return;

  const auto sp = spans[sp_idx];
  const size_t ch = static_cast<size_t>(channels);
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;

  uint16_t t0 = hist_live[h_base + 0u * ch + static_cast<size_t>(c)];
  uint16_t t1 = hist_live[h_base + 1u * ch + static_cast<size_t>(c)];
  uint16_t t2 = hist_live[h_base + 2u * ch + static_cast<size_t>(c)];
  const float4 bw = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c) * 4u);
  const int32_t kv_h = (dyn_w && head_dim > 0) ? (c / head_dim) : 0;
  const int32_t n_kv = (dyn_w && head_dim > 0) ? (channels / head_dim) : 0;
  const float inv_norm = dyn_w ? (1.0f / 3.0f) : 0.4472135955f;  // 1/sqrt(9) vs 1/sqrt(5)

  if (hist_trace) {
    const size_t tr0 =
        ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
          static_cast<size_t>(visit)) * 5u + 0u) * 3u * ch;
    hist_trace[tr0 + 0u * ch + static_cast<size_t>(c)] = t0;
    hist_trace[tr0 + 1u * ch + static_cast<size_t>(c)] = t1;
    hist_trace[tr0 + 2u * ch + static_cast<size_t>(c)] = t2;
  }

  for (int32_t r = 0; r < sp.n_rows; ++r) {
    const int32_t row = sp.row_offset + r;
    const size_t row_off = static_cast<size_t>(row) * ch + static_cast<size_t>(c);
    const float xc = x_in[row_off];
    float w0 = bw.x, w1 = bw.y, w2 = bw.z, w3 = bw.w;
    if (dyn_w) {
      const float4 dw = *reinterpret_cast<const float4*>(
          dyn_w + (static_cast<size_t>(row) * static_cast<size_t>(n_kv) +
                   static_cast<size_t>(kv_h)) * 4u);
      w3 += dw.x;
      w2 += dw.y;
      w1 += dw.z;
      w0 += dw.w;
    }
    const float conv = w0 * eng_bf16_to_f32(t0) + w1 * eng_bf16_to_f32(t1) +
                       w2 * eng_bf16_to_f32(t2) + w3 * xc;
    const float val = (conv + xc) * inv_norm;
    if (add_to_out) {
      y_out[row_off] += val;
    } else {
      y_out[row_off] = val;
    }

    t0 = t1;
    t1 = t2;
    t2 = eng_f32_to_bf16(xc);

    if (hist_trace) {
      const size_t tr_base =
          ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
            static_cast<size_t>(visit)) * 5u + static_cast<size_t>(r + 1)) * 3u * ch;
      hist_trace[tr_base + 0u * ch + static_cast<size_t>(c)] = t0;
      hist_trace[tr_base + 1u * ch + static_cast<size_t>(c)] = t1;
      hist_trace[tr_base + 2u * ch + static_cast<size_t>(c)] = t2;
    }
  }
  hist_live[h_base + 0u * ch + static_cast<size_t>(c)] = t0;
  hist_live[h_base + 1u * ch + static_cast<size_t>(c)] = t1;
  hist_live[h_base + 2u * ch + static_cast<size_t>(c)] = t2;
}

// Wide-tile ShortConv4 prefill (32/64 rows/WG, float4 weight loads, sliding register taps).
__global__ void __launch_bounds__(256) k_engine_shortconv4_prefill_f32(
    const float* __restrict__ x_in,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const float* __restrict__ dyn_w,     // optional [M, n_kv, 4] (lag 0..3)
    int32_t head_dim,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const uint16_t* __restrict__ hist_in,
    uint16_t* __restrict__ hist_out,
    int32_t n_visits,
    int32_t visit,
    int32_t channels,
    bool add_to_out = false,
    int32_t rows_per_wg = 64) {
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t r0 = static_cast<int32_t>(blockIdx.y) * rows_per_wg;
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (sp_idx >= n_spans || c >= channels) return;
  const auto sp = spans[sp_idx];
  if (r0 >= sp.n_rows) return;

  const size_t ch = static_cast<size_t>(channels);
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;
  auto tap_val = [&](int32_t rel) -> float {
    if (rel < 0) return eng_bf16_to_f32(hist_in[h_base + static_cast<size_t>(rel + 3) * ch + c]);
    return x_in[static_cast<size_t>(sp.row_offset + rel) * ch + c];
  };
  float x0 = tap_val(r0 - 3);
  float x1 = tap_val(r0 - 2);
  float x2 = tap_val(r0 - 1);

  const float4 bw = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c) * 4u);
  const float bw0 = bw.x, bw1 = bw.y, bw2 = bw.z, bw3 = bw.w;
  const float inv_norm = dyn_w ? (1.0f / 3.0f) : 0.4472135955f;
  const int32_t kv_h = (dyn_w && head_dim > 0) ? (c / head_dim) : 0;
  const int32_t n_kv = (dyn_w && head_dim > 0) ? (channels / head_dim) : 0;
  const int32_t r_end = (r0 + rows_per_wg < sp.n_rows) ? (r0 + rows_per_wg) : sp.n_rows;

  for (int32_t r = r0; r < r_end; ++r) {
    const float x3 = x_in[static_cast<size_t>(sp.row_offset + r) * ch + c];
    float w0 = bw0, w1 = bw1, w2 = bw2, w3 = bw3;
    if (dyn_w && head_dim > 0) {
      const float4 dw = *reinterpret_cast<const float4*>(
          dyn_w + (static_cast<size_t>(sp.row_offset + r) * static_cast<size_t>(n_kv) +
                   static_cast<size_t>(kv_h)) * 4u);
      w3 += dw.x;
      w2 += dw.y;
      w1 += dw.z;
      w0 += dw.w;
    }
    const float val = (w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + x3) * inv_norm;
    const size_t dst_off = static_cast<size_t>(sp.row_offset + r) * ch + c;
    if (add_to_out) {
      y_out[dst_off] += val;
    } else {
      y_out[dst_off] = val;
    }
    x0 = x1;
    x1 = x2;
    x2 = x3;
  }
  (void)hist_out;
}

// Race-free separate ShortConv4 prefill ring commit (runs strictly after all r=0..n_rows-1 finish).
__global__ void __launch_bounds__(256) k_engine_shortconv4_prefill_commit_f32(
    const float* __restrict__ x_in,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    uint16_t* __restrict__ hist_live,
    int32_t n_visits,
    int32_t visit,
    int32_t channels) {
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (sp_idx >= n_spans || c >= channels) return;
  const auto sp = spans[sp_idx];
  if (sp.n_rows <= 0) return;

  const size_t ch = static_cast<size_t>(channels);
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;
  auto out_tap = [&](int32_t rel) -> uint16_t {
    if (rel < 0) return hist_live[h_base + static_cast<size_t>(rel + 3) * ch + c];
    return eng_f32_to_bf16(x_in[static_cast<size_t>(sp.row_offset + rel) * ch + c]);
  };
  // Read all 3 taps into registers BEFORE writing in-place (handles sp.n_rows < 3 cleanly!).
  const uint16_t t0 = out_tap(sp.n_rows - 3);
  const uint16_t t1 = out_tap(sp.n_rows - 2);
  const uint16_t t2 = out_tap(sp.n_rows - 1);
  hist_live[h_base + 0u * ch + c] = t0;
  hist_live[h_base + 1u * ch + c] = t1;
  hist_live[h_base + 2u * ch + c] = t2;
}

// Exact Inkling-2-Mini QRKV clip + V-norm + tau(Q, R) + FP16 paged KV store.
// One Wave32 per (head, row).
__global__ void __launch_bounds__(32) k_engine_qrkv_clip_store_paged_f32(
    const hip_ops::QrkvRowMeta* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ r_in,
    const float* __restrict__ q_clip_w,
    const float* __restrict__ r_clip_w,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    uint16_t* __restrict__ kv_pool_k,
    uint16_t* __restrict__ kv_pool_v,
    int32_t page_tokens,
    int32_t swa_ring_tokens,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t d_rel,
    float rms_eps,
    float qk_l2_clip,
    float rel_l2_clip,
    int32_t log_scale_floor,
    float log_scale_alpha) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (row >= n_rows || lane >= 32) return;

  const auto meta = rows[row];
  const bool is_global = (swa_ring_tokens <= 0);
  float tau = 1.0f;
  if (is_global && log_scale_floor > 0 && meta.pos >= log_scale_floor) {
    tau = 1.0f + log_scale_alpha *
                     logf(static_cast<float>(meta.pos + 1) / static_cast<float>(log_scale_floor));
  }

  if (h < n_q_heads) {
    // Q: ScaledL2Clip (NO RMSNorm) * tau — register-resident float4 fast path for head_dim==128!
    const size_t q_off = (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                          static_cast<size_t>(h)) * static_cast<size_t>(head_dim);
    const size_t qw_off = static_cast<size_t>(h) * static_cast<size_t>(head_dim);
    if (head_dim == 128) {
      const int32_t d4 = lane << 2;
      float4 qv = *reinterpret_cast<const float4*>(q_in + q_off + static_cast<size_t>(d4));
      if (q_clip_w) {
        const float4 qw = *reinterpret_cast<const float4*>(q_clip_w + qw_off + static_cast<size_t>(d4));
        qv.x *= qw.x;
        qv.y *= qw.y;
        qv.z *= qw.z;
        qv.w *= qw.w;
      }
      const float l2_sq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
      const float l2 = sqrtf(eng_warp_sum32(l2_sq));
      const float sc = fminf(qk_l2_clip / (l2 + 1e-6f), 1.0f) * tau;
      *reinterpret_cast<float4*>(q_out + q_off + static_cast<size_t>(d4)) =
          make_float4(qv.x * sc, qv.y * sc, qv.z * sc, qv.w * sc);
    } else {
      float l2_sq = 0.0f;
      for (int32_t j = lane; j < head_dim; j += 32) {
        const float w = q_clip_w ? q_clip_w[qw_off + j] : 1.0f;
        const float v = q_in[q_off + j] * w;
        q_out[q_off + j] = v;
        l2_sq += v * v;
      }
      const float l2 = sqrtf(eng_warp_sum32(l2_sq));
      const float sc = fminf(qk_l2_clip / (l2 + 1e-6f), 1.0f) * tau;
      for (int32_t j = lane; j < head_dim; j += 32) q_out[q_off + j] *= sc;
    }

    // R: ScaledL2Clip (NO RMSNorm) * tau
    if (r_in && r_out && d_rel > 0) {
      const size_t r_off = (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                            static_cast<size_t>(h)) * static_cast<size_t>(d_rel);
      const size_t rw_off = static_cast<size_t>(h) * static_cast<size_t>(d_rel);
      float rv = 0.0f;
      float rl2_sq = 0.0f;
      if (lane < d_rel) {
        const float w = r_clip_w ? r_clip_w[rw_off + lane] : 1.0f;
        rv = r_in[r_off + lane] * w;
        rl2_sq = rv * rv;
      }
      const float rl2 = sqrtf(eng_warp_sum32(rl2_sq));
      const float rsc = fminf(rel_l2_clip / (rl2 + 1e-6f), 1.0f) * tau;
      if (lane < d_rel) r_out[r_off + lane] = rv * rsc;
    }
  }

  if (h < n_kv_heads) {
    int32_t lpage, in_page;
    if (is_global && page_tokens == 64) {
      lpage = meta.pos >> 6;
      in_page = meta.pos & 63;
    } else if (!is_global && page_tokens == 64 && swa_ring_tokens == 2048) {
      const int32_t eff = meta.pos & 2047;
      lpage = eff >> 6;
      in_page = eff & 63;
    } else {
      const int32_t eff_pos = is_global ? meta.pos : (meta.pos % swa_ring_tokens);
      lpage = eff_pos / page_tokens;
      in_page = eff_pos % page_tokens;
    }
    const int32_t phys_page = page_table[meta.slot * max_pages_per_slot + lpage];
    if (phys_page < 0) return;

    const size_t kv_src = (static_cast<size_t>(row) * static_cast<size_t>(n_kv_heads) +
                           static_cast<size_t>(h)) * static_cast<size_t>(head_dim);
    const size_t kv_dst =
        ((static_cast<size_t>(phys_page) * static_cast<size_t>(page_tokens) +
          static_cast<size_t>(in_page)) * static_cast<size_t>(n_kv_heads) +
         static_cast<size_t>(h)) * static_cast<size_t>(head_dim);

    // K: L2Clip (NO RMSNorm); V: unweighted RMSNorm (NO L2Clip) — single-pass float4 -> uint2 FP16!
    if (head_dim == 128) {
      const int32_t d4 = lane << 2;
      const float4 kv = *reinterpret_cast<const float4*>(k_in + kv_src + static_cast<size_t>(d4));
      const float4 vv = *reinterpret_cast<const float4*>(v_in + kv_src + static_cast<size_t>(d4));
      const float kl2_sq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
      const float v_sq = fmaf(vv.x, vv.x, fmaf(vv.y, vv.y, fmaf(vv.z, vv.z, vv.w * vv.w)));
      const float kl2 = sqrtf(eng_warp_sum32(kl2_sq));
      const float ksc = fminf(qk_l2_clip / (kl2 + 1e-6f), 1.0f);
      const float v_inv = rsqrtf(eng_warp_sum32(v_sq) * (1.0f / 128.0f) + rms_eps);
      const __half kh0 = __float2half_rn(kv.x * ksc);
      const __half kh1 = __float2half_rn(kv.y * ksc);
      const __half kh2 = __float2half_rn(kv.z * ksc);
      const __half kh3 = __float2half_rn(kv.w * ksc);
      const __half vh0 = __float2half_rn(vv.x * v_inv);
      const __half vh1 = __float2half_rn(vv.y * v_inv);
      const __half vh2 = __float2half_rn(vv.z * v_inv);
      const __half vh3 = __float2half_rn(vv.w * v_inv);
      uint16_t k_arr[4] = {
          *reinterpret_cast<const uint16_t*>(&kh0), *reinterpret_cast<const uint16_t*>(&kh1),
          *reinterpret_cast<const uint16_t*>(&kh2), *reinterpret_cast<const uint16_t*>(&kh3)};
      uint16_t v_arr[4] = {
          *reinterpret_cast<const uint16_t*>(&vh0), *reinterpret_cast<const uint16_t*>(&vh1),
          *reinterpret_cast<const uint16_t*>(&vh2), *reinterpret_cast<const uint16_t*>(&vh3)};
      uint2 ku, vu;
      __builtin_memcpy(&ku, k_arr, 8);
      __builtin_memcpy(&vu, v_arr, 8);
      *reinterpret_cast<uint2*>(kv_pool_k + kv_dst + static_cast<size_t>(d4)) = ku;
      *reinterpret_cast<uint2*>(kv_pool_v + kv_dst + static_cast<size_t>(d4)) = vu;
    } else {
      float kl2_sq = 0.0f;
      float v_sq = 0.0f;
      for (int32_t j = lane; j < head_dim; j += 32) {
        const float kx = k_in[kv_src + j];
        const float vx = v_in[kv_src + j];
        kl2_sq += kx * kx;
        v_sq += vx * vx;
      }
      const float kl2 = sqrtf(eng_warp_sum32(kl2_sq));
      const float ksc = fminf(qk_l2_clip / (kl2 + 1e-6f), 1.0f);
      const float v_inv = rsqrtf(eng_warp_sum32(v_sq) / static_cast<float>(head_dim) + rms_eps);
      for (int32_t j = lane; j < head_dim; j += 32) {
        const __half kh = __float2half_rn(k_in[kv_src + j] * ksc);
        const __half vh = __float2half_rn(v_in[kv_src + j] * v_inv);
        kv_pool_k[kv_dst + j] = *reinterpret_cast<const uint16_t*>(&kh);
        kv_pool_v[kv_dst + j] = *reinterpret_cast<const uint16_t*>(&vh);
      }
    }
  }
}

// Zero-Upcode FWHT-TurboQuant QRKV Store (head_dim == 128, Global KV):
//   - Q: ScaledL2Clip * tau -> 7-stage FWHT R in registers -> q_out (zero extra memory traffic)
//   - R: ScaledL2Clip * tau -> r_out (unchanged)
//   - K: L2Clip -> 7-stage FWHT R -> TQ4 (4-bit Lloyd-Max + inner-product unbiased alpha_K = ||u||^2 / <u, z>)
//        or TQ8 (int8 + amax/127) -> coalesced 64B (TQ4) or 128B (TQ8) store + 2B FP16 scale
//   - V: RMSNorm -> 7-stage FWHT R -> TQ4 (4-bit Lloyd-Max + MSE-optimal alpha_V = <u, z> / ||z||^2)
//        or TQ8 (int8 + amax/127) -> coalesced 64B (TQ4) or 128B (TQ8) store + 2B FP16 scale
template <int32_t kKvBits>
__global__ void __launch_bounds__(32) k_engine_qrkv_clip_store_paged_tq_f32(
    const hip_ops::QrkvRowMeta* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ r_in,
    const float* __restrict__ q_clip_w,
    const float* __restrict__ r_clip_w,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    uint8_t* __restrict__ kv_pool_k,
    uint8_t* __restrict__ kv_pool_v,
    uint16_t* __restrict__ kv_scale_k,
    uint16_t* __restrict__ kv_scale_v,
    int32_t page_tokens,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t d_rel,
    float rms_eps,
    float qk_l2_clip,
    float rel_l2_clip,
    int32_t log_scale_floor,
    float log_scale_alpha) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (row >= n_rows || lane >= 32) return;

  const auto meta = rows[row];
  float tau = 1.0f;
  if (log_scale_floor > 0 && meta.pos >= log_scale_floor) {
    tau = 1.0f + log_scale_alpha *
                     logf(static_cast<float>(meta.pos + 1) / static_cast<float>(log_scale_floor));
  }
  const int32_t d4 = lane << 2;

  if (h < n_q_heads) {
    const size_t q_off = (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                          static_cast<size_t>(h)) * 128u;
    const size_t qw_off = static_cast<size_t>(h) * 128u;
    float4 qv = *reinterpret_cast<const float4*>(q_in + q_off + static_cast<size_t>(d4));
    if (q_clip_w) {
      const float4 qw = *reinterpret_cast<const float4*>(q_clip_w + qw_off + static_cast<size_t>(d4));
      qv.x *= qw.x; qv.y *= qw.y; qv.z *= qw.z; qv.w *= qw.w;
    }
    const float l2_sq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
    const float l2 = sqrtf(eng_warp_sum32(l2_sq));
    const float sc = fminf(qk_l2_clip / (l2 + 1e-6f), 1.0f) * tau;
    qv.x *= sc; qv.y *= sc; qv.z *= sc; qv.w *= sc;
    tq_kv::dev_fwht128_wave32_contig(qv, lane, /*inverse=*/false);
    *reinterpret_cast<float4*>(q_out + q_off + static_cast<size_t>(d4)) = qv;

    if (r_in && r_out && d_rel > 0) {
      const size_t r_off = (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                            static_cast<size_t>(h)) * static_cast<size_t>(d_rel);
      const size_t rw_off = static_cast<size_t>(h) * static_cast<size_t>(d_rel);
      float rv = 0.0f;
      float rl2_sq = 0.0f;
      if (lane < d_rel) {
        const float w = r_clip_w ? r_clip_w[rw_off + lane] : 1.0f;
        rv = r_in[r_off + lane] * w;
        rl2_sq = rv * rv;
      }
      const float rl2 = sqrtf(eng_warp_sum32(rl2_sq));
      const float rsc = fminf(rel_l2_clip / (rl2 + 1e-6f), 1.0f) * tau;
      if (lane < d_rel) r_out[r_off + lane] = rv * rsc;
    }
  }

  if (h < n_kv_heads) {
    const int32_t lpage = (page_tokens == 64) ? (meta.pos >> 6) : (meta.pos / page_tokens);
    const int32_t in_page = (page_tokens == 64) ? (meta.pos & 63) : (meta.pos % page_tokens);
    const int32_t phys_page = page_table[meta.slot * max_pages_per_slot + lpage];
    if (phys_page < 0) return;

    const size_t kv_src = (static_cast<size_t>(row) * static_cast<size_t>(n_kv_heads) +
                           static_cast<size_t>(h)) * 128u;
    const size_t head_idx =
        (static_cast<size_t>(phys_page) * static_cast<size_t>(page_tokens) +
         static_cast<size_t>(in_page)) * static_cast<size_t>(n_kv_heads) +
        static_cast<size_t>(h);

    float4 kv = *reinterpret_cast<const float4*>(k_in + kv_src + static_cast<size_t>(d4));
    float4 vv = *reinterpret_cast<const float4*>(v_in + kv_src + static_cast<size_t>(d4));
    const float kl2_sq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
    const float v_sq = fmaf(vv.x, vv.x, fmaf(vv.y, vv.y, fmaf(vv.z, vv.z, vv.w * vv.w)));
    const float kl2 = sqrtf(eng_warp_sum32(kl2_sq));
    const float ksc = fminf(qk_l2_clip / (kl2 + 1e-6f), 1.0f);
    const float v_inv = rsqrtf(eng_warp_sum32(v_sq) * (1.0f / 128.0f) + rms_eps);
    kv.x *= ksc; kv.y *= ksc; kv.z *= ksc; kv.w *= ksc;
    vv.x *= v_inv; vv.y *= v_inv; vv.z *= v_inv; vv.w *= v_inv;

    tq_kv::dev_fwht128_wave32_contig(kv, lane, /*inverse=*/false);
    tq_kv::dev_fwht128_wave32_contig(vv, lane, /*inverse=*/false);

    if constexpr (kKvBits == 4) {
      // K: 4-bit Lloyd-Max + inner-product unbiased scale alpha_K = ||u||^2 / <u, z_hat>.
      const float k_uu = eng_warp_sum32(fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w))));
      const float k_rms = sqrtf(k_uu * (1.0f / 128.0f));
      if (k_rms > 1e-12f) {
        const float k_inv = 1.0f / k_rms;
        const uint32_t q0 = tq_kv::dev_tq4_quantize(kv.x * k_inv);
        const uint32_t q1 = tq_kv::dev_tq4_quantize(kv.y * k_inv);
        const uint32_t q2 = tq_kv::dev_tq4_quantize(kv.z * k_inv);
        const uint32_t q3 = tq_kv::dev_tq4_quantize(kv.w * k_inv);
        const float c0 = tq_kv::dev_tq4_centroid(q0);
        const float c1 = tq_kv::dev_tq4_centroid(q1);
        const float c2 = tq_kv::dev_tq4_centroid(q2);
        const float c3 = tq_kv::dev_tq4_centroid(q3);
        const float k_uz = eng_warp_sum32(fmaf(kv.x, c0, fmaf(kv.y, c1, fmaf(kv.z, c2, kv.w * c3))));
        const float alpha_k = (k_uz > 1e-12f) ? (k_uu / k_uz) : k_rms;
        const uint16_t pack4 = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
        *reinterpret_cast<uint16_t*>(kv_pool_k + head_idx * 64u + static_cast<size_t>(lane << 1)) = pack4;
        if (lane == 0) {
          const __half sh = __float2half_rn(alpha_k);
          kv_scale_k[head_idx] = *reinterpret_cast<const uint16_t*>(&sh);
        }
      } else {
        *reinterpret_cast<uint16_t*>(kv_pool_k + head_idx * 64u + static_cast<size_t>(lane << 1)) = 0u;
        if (lane == 0) kv_scale_k[head_idx] = 0u;
      }

      // V: 4-bit Lloyd-Max + MSE-optimal scale alpha_V = <u, z_hat> / ||z_hat||^2.
      const float v_uu = eng_warp_sum32(fmaf(vv.x, vv.x, fmaf(vv.y, vv.y, fmaf(vv.z, vv.z, vv.w * vv.w))));
      const float v_rms = sqrtf(v_uu * (1.0f / 128.0f));
      if (v_rms > 1e-12f) {
        const float v_inv_r = 1.0f / v_rms;
        const uint32_t q0 = tq_kv::dev_tq4_quantize(vv.x * v_inv_r);
        const uint32_t q1 = tq_kv::dev_tq4_quantize(vv.y * v_inv_r);
        const uint32_t q2 = tq_kv::dev_tq4_quantize(vv.z * v_inv_r);
        const uint32_t q3 = tq_kv::dev_tq4_quantize(vv.w * v_inv_r);
        const float c0 = tq_kv::dev_tq4_centroid(q0);
        const float c1 = tq_kv::dev_tq4_centroid(q1);
        const float c2 = tq_kv::dev_tq4_centroid(q2);
        const float c3 = tq_kv::dev_tq4_centroid(q3);
        const float v_uz = eng_warp_sum32(fmaf(vv.x, c0, fmaf(vv.y, c1, fmaf(vv.z, c2, vv.w * c3))));
        const float v_zz = eng_warp_sum32(fmaf(c0, c0, fmaf(c1, c1, fmaf(c2, c2, c3 * c3))));
        const float alpha_v = (v_zz > 1e-12f) ? (v_uz / v_zz) : v_rms;
        const uint16_t pack4 = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
        *reinterpret_cast<uint16_t*>(kv_pool_v + head_idx * 64u + static_cast<size_t>(lane << 1)) = pack4;
        if (lane == 0) {
          const __half sh = __float2half_rn(alpha_v);
          kv_scale_v[head_idx] = *reinterpret_cast<const uint16_t*>(&sh);
        }
      } else {
        *reinterpret_cast<uint16_t*>(kv_pool_v + head_idx * 64u + static_cast<size_t>(lane << 1)) = 0u;
        if (lane == 0) kv_scale_v[head_idx] = 0u;
      }
    } else {
      // TQ8: FWHT-preconditioned symmetric int8 (128 B + 2 B FP16 scale).
      auto warp_max32 = [](float x) __attribute__((always_inline)) -> float {
        x = fmaxf(x, __shfl_xor(x, 16, 32));
        x = fmaxf(x, __shfl_xor(x, 8, 32));
        x = fmaxf(x, __shfl_xor(x, 4, 32));
        x = fmaxf(x, __shfl_xor(x, 2, 32));
        x = fmaxf(x, __shfl_xor(x, 1, 32));
        return x;
      };
      auto pack_q8 = [](float4 x, float inv_s) __attribute__((always_inline)) -> uint32_t {
        auto q = [&](float f) __attribute__((always_inline)) -> uint32_t {
          int32_t v = __float2int_rn(f * inv_s);
          v = (v < -127) ? -127 : ((v > 127) ? 127 : v);
          return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(v)));
        };
        return q(x.x) | (q(x.y) << 8u) | (q(x.z) << 16u) | (q(x.w) << 24u);
      };
      const float k_am = warp_max32(fmaxf(fmaxf(fabsf(kv.x), fabsf(kv.y)), fmaxf(fabsf(kv.z), fabsf(kv.w))));
      const float k_inv = (k_am > 1e-12f) ? (127.0f / k_am) : 0.0f;
      *reinterpret_cast<uint32_t*>(kv_pool_k + head_idx * 128u + static_cast<size_t>(d4)) = pack_q8(kv, k_inv);
      if (lane == 0) {
        const __half sh = __float2half_rn(k_am * (1.0f / 127.0f));
        kv_scale_k[head_idx] = (k_am > 1e-12f) ? *reinterpret_cast<const uint16_t*>(&sh) : 0u;
      }
      const float v_am = warp_max32(fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w))));
      const float v_inv_8 = (v_am > 1e-12f) ? (127.0f / v_am) : 0.0f;
      *reinterpret_cast<uint32_t*>(kv_pool_v + head_idx * 128u + static_cast<size_t>(d4)) = pack_q8(vv, v_inv_8);
      if (lane == 0) {
        const __half sh = __float2half_rn(v_am * (1.0f / 127.0f));
        kv_scale_v[head_idx] = (v_am > 1e-12f) ? *reinterpret_cast<const uint16_t*>(&sh) : 0u;
      }
    }
  }
}

__global__ void __launch_bounds__(256) k_engine_zero_slot_sconv_f32(
    uint16_t* __restrict__ hist_live,
    int32_t slot,
    int32_t n_visits,
    int32_t channels) {
  const int32_t v = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (v >= n_visits || c >= channels) return;
  const size_t ch = static_cast<size_t>(channels);
  const size_t base =
      (static_cast<size_t>(slot) * static_cast<size_t>(n_visits) + static_cast<size_t>(v)) *
      3u * ch;
  hist_live[base + 0u * ch + c] = 0u;
  hist_live[base + 1u * ch + c] = 0u;
  hist_live[base + 2u * ch + c] = 0u;
}

__global__ void __launch_bounds__(256) k_engine_broadcast_sink_f32(
    const float* __restrict__ sink_head,
    float* __restrict__ sink_all,
    int32_t M,
    int32_t H) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t h = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (m < M && h < H) sink_all[static_cast<size_t>(m) * static_cast<size_t>(H) + h] = sink_head[h];
}

// Wave32 BF16 unembed + softcap(30.0) for want_logits rows.
__global__ void __launch_bounds__(32) k_engine_unembed_softcap_bf16(
    const float* __restrict__ h_norm,
    const uint16_t* __restrict__ w_out_bf16,
    float* __restrict__ logits_out,
    int32_t n_logit_rows,
    int32_t hidden,
    int32_t vocab_unpadded,
    float softcap) {
  const int32_t out_i = static_cast<int32_t>(blockIdx.y);
  const int32_t v = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (out_i >= n_logit_rows || v >= vocab_unpadded || lane >= 32) return;

  const float* hr = h_norm + static_cast<size_t>(out_i) * static_cast<size_t>(hidden);
  const uint16_t* wr = w_out_bf16 + static_cast<size_t>(v) * static_cast<size_t>(hidden);
  float dot = 0.0f;
  for (int32_t j = lane; j < hidden; j += 32) {
    dot += hr[j] * eng_bf16_to_f32(wr[j]);
  }
  for (int32_t off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
  if (lane == 0) {
    logits_out[static_cast<size_t>(out_i) * static_cast<size_t>(vocab_unpadded) + v] =
        (softcap > 0.0f) ? (softcap * tanhf(dot / softcap)) : dot;
  }
}

// Parallel 256-thread zero-host-sync GPU expert bucket & striped tile ticket builder.
__global__ void __launch_bounds__(256) k_engine_moe_build_tickets(
    const int32_t* __restrict__ topk_ids,
    int32_t M,
    int32_t n_experts,
    int32_t top_k,
    int32_t tile_rows,
    int32_t max_tickets,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ bucket_token,
    int32_t* __restrict__ bucket_slot,
    hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    int32_t* __restrict__ num_tickets,
    int32_t* __restrict__ slot_to_bucket = nullptr) {
  if (blockIdx.x != 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t total = M * top_k;

  __shared__ int32_t s_cnt[128];
  __shared__ int32_t s_off[129];
  __shared__ int32_t s_cur[128];
  __shared__ int32_t s_wsum[4];
  __shared__ int32_t s_twsum[4];
  __shared__ int32_t s_nt;

  if (tid < 128) s_cnt[tid] = 0;
  __syncthreads();

  // 1. Parallel histogram across 256 threads in LDS.
  for (int32_t i = tid; i < total; i += 256) {
    const int32_t e = topk_ids[i];
    if (e >= 0 && e < n_experts && e < 128) {
      atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  // 2. Parallel Wave32 prefix sum across 128 experts + parallel ticket emission.
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  int32_t c = 0;
  int32_t v = 0;
  if (tid < 128) {
    c = (tid < n_experts) ? s_cnt[tid] : 0;
    v = c;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
      const int32_t up = __shfl_up(v, off, 32);
      if (lane >= off) v += up;
    }
    if (lane == 31) s_wsum[wave] = v;
  }
  __syncthreads();

  if (tid == 0) {
    const int32_t w0 = s_wsum[0];
    const int32_t w1 = s_wsum[1];
    const int32_t w2 = s_wsum[2];
    s_wsum[0] = 0;
    s_wsum[1] = w0;
    s_wsum[2] = w0 + w1;
    s_wsum[3] = w0 + w1 + w2;
  }
  __syncthreads();

  int32_t beg = 0;
  int32_t end = 0;
  int32_t t_cnt = 0;
  int32_t tv = 0;
  if (tid < 128) {
    end = v + s_wsum[wave];
    beg = end - c;
    s_cur[tid] = beg;
    s_off[tid] = beg;
    if (tid == 127) s_off[128] = end;
    t_cnt = (tid < n_experts && c > 0) ? ((c + tile_rows - 1) / tile_rows) : 0;
    tv = t_cnt;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
      const int32_t up = __shfl_up(tv, off, 32);
      if (lane >= off) tv += up;
    }
    if (lane == 31) s_twsum[wave] = tv;
  }
  __syncthreads();

  if (tid == 0) {
    const int32_t w0 = s_twsum[0];
    const int32_t w1 = s_twsum[1];
    const int32_t w2 = s_twsum[2];
    s_twsum[0] = 0;
    s_twsum[1] = w0;
    s_twsum[2] = w0 + w1;
    s_twsum[3] = w0 + w1 + w2;
  }
  __syncthreads();

  if (tid < 128) {
    const int32_t t_end = tv + s_twsum[wave];
    const int32_t t_beg = t_end - t_cnt;
    if (tid == 127) {
      const int32_t nt = (t_end < max_tickets) ? t_end : max_tickets;
      s_nt = nt;
      *num_tickets = nt;
    }
    for (int32_t k = 0; k < t_cnt; ++k) {
      if (t_beg + k < max_tickets) {
        const int32_t pos = beg + k * tile_rows;
        const int32_t cnt = ((end - pos) < tile_rows) ? (end - pos) : tile_rows;
        tickets[t_beg + k] = hip_gemm_moe::ExpertTileTicket{tid, pos, cnt};
      }
    }
  }
  __syncthreads();

  if (tid <= n_experts && tid <= 128) {
    expert_offsets[tid] = s_off[tid];
  }
  // 3. Parallel scatter into bucket_token / bucket_slot (and optional slot_to_bucket) via LDS atomicAdd.
  for (int32_t slot = tid; slot < total; slot += 256) {
    const int32_t e = topk_ids[slot];
    if (e >= 0 && e < n_experts && e < 128) {
      const int32_t dst = atomicAdd(&s_cur[e], 1);
      bucket_token[dst] = slot / top_k;
      bucket_slot[dst] = slot;
      if (slot_to_bucket) slot_to_bucket[slot] = dst;
    }
  }
  // 4. Parallel zero-fill of trailing unused tickets.
  const int32_t nt = s_nt;
  for (int32_t i = nt + tid; i < max_tickets; i += 256) {
    tickets[i] = hip_gemm_moe::ExpertTileTicket{0, 0, 0};
  }
}

// Fused M=1 Top-8 Sigmoid+Bias Router + Direct Ticket Builder (1 Wave32, 0 LDS, 0 atomics).
__global__ void __launch_bounds__(32) k_engine_router_top8_tickets_m1(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ bucket_token,
    int32_t* __restrict__ bucket_slot,
    hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    int32_t* __restrict__ num_tickets,
    float route_scale) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (lane >= 32) return;

  const int32_t e0 = lane * 4;
  const float4 lg4 = *reinterpret_cast<const float4*>(logits + e0);
  const float4 b4 = bias ? *reinterpret_cast<const float4*>(bias + e0)
                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float p[4];
  float sc[4];
  auto prep = [&](float lg, float b, int32_t idx) __attribute__((always_inline)) {
    float pv = 1.0f / (1.0f + __expf(-lg));
    if (!(pv == pv)) pv = 0.0f;
    p[idx] = pv;
    float s = pv + b;
    if (!(s == s)) s = -1e29f;
    sc[idx] = s;
  };
  prep(lg4.x, b4.x, 0);
  prep(lg4.y, b4.y, 1);
  prep(lg4.z, b4.z, 2);
  prep(lg4.w, b4.w, 3);

  float sum_p = 0.0f;
  int32_t my_cid = 0;
  float my_cp = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    float bv = sc[0];
    int32_t bi = e0;
    if (sc[1] > bv) { bv = sc[1]; bi = e0 + 1; }
    if (sc[2] > bv) { bv = sc[2]; bi = e0 + 2; }
    if (sc[3] > bv) { bv = sc[3]; bi = e0 + 3; }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 32);
      const int32_t oi = __shfl_xor(bi, off, 32);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    const int32_t win_lane = bi >> 2;
    const float local_win_p = (lane == win_lane) ? p[bi & 3] : 0.0f;
    const float win_p = __shfl(local_win_p, win_lane, 32);
    sum_p += win_p;
    if (lane == k) {
      my_cid = bi;
      my_cp = win_p;
    }
    if (lane == win_lane) {
      sc[bi & 3] = -1e30f;
    }
  }
  if (lane < 8) {
    const float inv = (sum_p > 0.0f) ? (route_scale / sum_p) : 0.0f;
    topk_ids[lane] = my_cid;
    topk_weights[lane] = my_cp * inv;
    bucket_token[lane] = 0;
    bucket_slot[lane] = lane;
    tickets[lane] = hip_gemm_moe::ExpertTileTicket{my_cid, lane, 1};
    if (lane == 0) *num_tickets = 8;
  }
}

// 40-CU parallel 3-stage bucket & striped tile ticket builder for large M.
inline constexpr int32_t kMoeParTicketBlocks = 40;

__global__ void __launch_bounds__(256) k_engine_moe_hist_blocks(
    const int32_t* __restrict__ topk_ids,
    int32_t total,
    int32_t n_experts,
    int32_t* __restrict__ blk_cnts) {
  __shared__ int32_t s_cnt[128];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 128) s_cnt[tid] = 0;
  __syncthreads();
  const int32_t chunk = (total + kMoeParTicketBlocks - 1) / kMoeParTicketBlocks;
  const int32_t beg = static_cast<int32_t>(blockIdx.x) * chunk;
  const int32_t end = (beg + chunk < total) ? (beg + chunk) : total;
  for (int32_t i = beg + tid; i < end; i += 256) {
    const int32_t e = topk_ids[i];
    if (e >= 0 && e < n_experts && e < 128) {
      atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();
  if (tid < 128) {
    blk_cnts[static_cast<int32_t>(blockIdx.x) * 128 + tid] = s_cnt[tid];
  }
}

__global__ void __launch_bounds__(128) k_engine_moe_scan_tickets(
    int32_t* __restrict__ blk_cnts,
    int32_t n_experts,
    int32_t tile_rows,
    int32_t max_tickets,
    int32_t* __restrict__ expert_offsets,
    hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    int32_t* __restrict__ num_tickets) {
  if (blockIdx.x != 0) return;
  const int32_t e = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = e >> 5;
  const int32_t lane = e & 31;
  __shared__ int32_t s_off[129];
  __shared__ int32_t s_wsum[4];
  __shared__ int32_t s_twsum[4];
  __shared__ int32_t s_nt;

  int32_t run = 0;
  if (e < n_experts && e < 128) {
    for (int32_t b = 0; b < kMoeParTicketBlocks; ++b) {
      const int32_t c = blk_cnts[b * 128 + e];
      blk_cnts[b * 128 + e] = run;
      run += c;
    }
  }

  int32_t v = run;
#pragma unroll
  for (int32_t off = 1; off < 32; off <<= 1) {
    const int32_t up = __shfl_up(v, off, 32);
    if (lane >= off) v += up;
  }
  if (lane == 31) s_wsum[wave] = v;
  __syncthreads();

  if (e == 0) {
    const int32_t w0 = s_wsum[0];
    const int32_t w1 = s_wsum[1];
    const int32_t w2 = s_wsum[2];
    s_wsum[0] = 0;
    s_wsum[1] = w0;
    s_wsum[2] = w0 + w1;
    s_wsum[3] = w0 + w1 + w2;
  }
  __syncthreads();

  const int32_t end = v + s_wsum[wave];
  const int32_t beg = end - run;
  s_off[e] = beg;
  if (e == 127) s_off[128] = end;

  const int32_t t_cnt = (e < n_experts && run > 0) ? ((run + tile_rows - 1) / tile_rows) : 0;
  int32_t tv = t_cnt;
#pragma unroll
  for (int32_t off = 1; off < 32; off <<= 1) {
    const int32_t up = __shfl_up(tv, off, 32);
    if (lane >= off) tv += up;
  }
  if (lane == 31) s_twsum[wave] = tv;
  __syncthreads();

  if (e == 0) {
    const int32_t w0 = s_twsum[0];
    const int32_t w1 = s_twsum[1];
    const int32_t w2 = s_twsum[2];
    s_twsum[0] = 0;
    s_twsum[1] = w0;
    s_twsum[2] = w0 + w1;
    s_twsum[3] = w0 + w1 + w2;
  }
  __syncthreads();

  const int32_t t_end = tv + s_twsum[wave];
  const int32_t t_beg = t_end - t_cnt;
  if (e == 127) {
    const int32_t nt = (t_end < max_tickets) ? t_end : max_tickets;
    s_nt = nt;
    *num_tickets = nt;
  }
  for (int32_t k = 0; k < t_cnt; ++k) {
    if (t_beg + k < max_tickets) {
      const int32_t pos = beg + k * tile_rows;
      const int32_t cnt = ((end - pos) < tile_rows) ? (end - pos) : tile_rows;
      tickets[t_beg + k] = hip_gemm_moe::ExpertTileTicket{e, pos, cnt};
    }
  }
  __syncthreads();

  if (e <= n_experts && e <= 128) {
    expert_offsets[e] = s_off[e];
  }
  if (e < n_experts && e < 128) {
    for (int32_t b = 0; b < kMoeParTicketBlocks; ++b) {
      blk_cnts[b * 128 + e] += beg;
    }
  }
  const int32_t nt = s_nt;
  for (int32_t i = nt + e; i < max_tickets; i += 128) {
    tickets[i] = hip_gemm_moe::ExpertTileTicket{0, 0, 0};
  }
}

__global__ void __launch_bounds__(256) k_engine_moe_scatter_slots(
    const int32_t* __restrict__ topk_ids,
    int32_t total,
    int32_t n_experts,
    int32_t top_k,
    const int32_t* __restrict__ blk_offs,
    int32_t* __restrict__ bucket_token,
    int32_t* __restrict__ bucket_slot,
    int32_t* __restrict__ slot_to_bucket) {
  __shared__ int32_t s_cur[128];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 128) {
    s_cur[tid] = blk_offs[static_cast<int32_t>(blockIdx.x) * 128 + tid];
  }
  __syncthreads();
  const int32_t chunk = (total + kMoeParTicketBlocks - 1) / kMoeParTicketBlocks;
  const int32_t beg = static_cast<int32_t>(blockIdx.x) * chunk;
  const int32_t end = (beg + chunk < total) ? (beg + chunk) : total;
  for (int32_t slot = beg + tid; slot < end; slot += 256) {
    const int32_t e = topk_ids[slot];
    if (e >= 0 && e < n_experts && e < 128) {
      const int32_t dst = atomicAdd(&s_cur[e], 1);
      bucket_token[dst] = slot / top_k;
      bucket_slot[dst] = slot;
      if (slot_to_bucket) slot_to_bucket[slot] = dst;
    }
  }
}

// Scatter act_bf16[M, D] into bucket-contiguous X_bucket_bf16[M * top_k, D] reading each X row ONCE.
__global__ void __launch_bounds__(256) k_engine_scatter_x_bf16(
    const uint16_t* __restrict__ X_bf16,
    const int32_t* __restrict__ slot_to_bucket,
    uint16_t* __restrict__ X_bucket,
    int32_t M,
    int32_t D,
    int32_t top_k) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M) return;
  __shared__ int32_t s_dst[32];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < top_k && tid < 32) {
    s_dst[tid] = slot_to_bucket[m * top_k + tid];
  }
  __syncthreads();
  if ((D & 7) == 0 && top_k <= 32) {
    const int32_t d8 = static_cast<int32_t>(blockIdx.x) * 256 + tid;
    const int32_t D8 = D >> 3;
    if (d8 >= D8) return;
    const uint4 xv = reinterpret_cast<const uint4*>(
        X_bf16 + static_cast<size_t>(m) * static_cast<size_t>(D))[d8];
    if (top_k == 8) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        reinterpret_cast<uint4*>(
            X_bucket + static_cast<size_t>(s_dst[k]) * static_cast<size_t>(D))[d8] = xv;
      }
    } else {
      for (int32_t k = 0; k < top_k; ++k) {
        reinterpret_cast<uint4*>(
            X_bucket + static_cast<size_t>(s_dst[k]) * static_cast<size_t>(D))[d8] = xv;
      }
    }
    return;
  }
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 256 + tid;
  if (d >= D) return;
  const uint16_t xv = X_bf16[static_cast<size_t>(m) * static_cast<size_t>(D) + d];
  for (int32_t k = 0; k < top_k; ++k) {
    const int32_t dst = (k < 32) ? s_dst[k] : slot_to_bucket[m * top_k + k];
    X_bucket[static_cast<size_t>(dst) * static_cast<size_t>(D) + d] = xv;
  }
}

// Device ShortConv4 trace commit: copies accepted step's 3-tap BF16 ring from
// trace[slot, visit, accepted_tokens, 0..2, c] back into live[slot, visit, 0..2, c].
// Slot 0 holds the pre-verify state (exact rollback when accepted_tokens == 0);
// slots 1..4 hold post-row 0..3 states.
__global__ void __launch_bounds__(256) k_engine_shortconv_commit_trace(
    uint16_t* __restrict__ hist_live,
    const uint16_t* __restrict__ hist_trace,
    int32_t slot,
    int32_t n_visits,
    int32_t accepted_idx,
    int32_t channels) {
  const int32_t v = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (v >= n_visits || c >= channels) return;
  const size_t ch = static_cast<size_t>(channels);
  const size_t live_base =
      (static_cast<size_t>(slot) * static_cast<size_t>(n_visits) + static_cast<size_t>(v)) *
      3u * ch;
  const size_t trace_base =
      ((static_cast<size_t>(slot) * static_cast<size_t>(n_visits) + static_cast<size_t>(v)) * 5u +
       static_cast<size_t>(accepted_idx)) * 3u * ch;
  hist_live[live_base + 0u * ch + static_cast<size_t>(c)] =
      hist_trace[trace_base + 0u * ch + static_cast<size_t>(c)];
  hist_live[live_base + 1u * ch + static_cast<size_t>(c)] =
      hist_trace[trace_base + 1u * ch + static_cast<size_t>(c)];
  hist_live[live_base + 2u * ch + static_cast<size_t>(c)] =
      hist_trace[trace_base + 2u * ch + static_cast<size_t>(c)];
}

// Split SwiGLU over concatenated [gate, up] ([M, 2 * inter]) -> [M, inter].
__global__ void __launch_bounds__(256) k_engine_swiglu_split_f32(
    const float* __restrict__ gu,
    float* __restrict__ out,
    int32_t M,
    int32_t inter) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  const size_t tot = static_cast<size_t>(M) * static_cast<size_t>(inter);
  if (idx >= tot) return;
  const size_t row = idx / static_cast<size_t>(inter);
  const size_t col = idx - row * static_cast<size_t>(inter);
  const float g = gu[row * static_cast<size_t>(2 * inter) + col];
  const float u = gu[row * static_cast<size_t>(2 * inter) + static_cast<size_t>(inter) + col];
  out[idx] = (g / (1.0f + __expf(-g))) * u;
}

// Zero-sync per-owner screened greedy/stochastic draw on GPU after candidate rescore.
__global__ void __launch_bounds__(256) k_engine_dspark_screened_draw(
    const int32_t* __restrict__ cand_ids,     // [K, C]
    const float* __restrict__ cand_logits,    // [K, C]
    const float* __restrict__ temps,          // [K] (<= 0 means greedy)
    const double* __restrict__ uniforms,      // [K]
    int32_t* __restrict__ out_tokens,         // [K * max_draft]
    int32_t K,
    int32_t C,
    int32_t step_idx,
    int32_t max_draft) {
  const int32_t si = static_cast<int32_t>(blockIdx.x);
  if (si >= K || threadIdx.x != 0) return;
  const size_t base = static_cast<size_t>(si) * static_cast<size_t>(C);
  const float temp = temps[si];
  int32_t best_idx = 0;
  float best_val = cand_logits[base];
  for (int32_t c = 1; c < C; ++c) {
    const float v = cand_logits[base + c];
    if (v > best_val || (v == best_val && cand_ids[base + c] < cand_ids[base + best_idx])) {
      best_val = v;
      best_idx = c;
    }
  }
  int32_t picked = cand_ids[base + best_idx];
  if (temp > 0.0f) {
    const float inv_t = 1.0f / temp;
    double z = 0.0;
    for (int32_t c = 0; c < C; ++c) {
      z += exp(static_cast<double>((cand_logits[base + c] - best_val) * inv_t));
    }
    double u = uniforms[si];
    if (!(u >= 0.0)) u = 0.0;
    if (u >= 1.0) u = 0.9999999999999999;
    double cdf = 0.0;
    const double inv_z = (z > 0.0) ? (1.0 / z) : 0.0;
    picked = cand_ids[base + C - 1];
    for (int32_t c = 0; c < C; ++c) {
      cdf += exp(static_cast<double>((cand_logits[base + c] - best_val) * inv_t)) * inv_z;
      if (u < cdf) {
        picked = cand_ids[base + c];
        break;
      }
    }
  }
  out_tokens[static_cast<size_t>(si) * static_cast<size_t>(max_draft) + step_idx] = picked;
}

// Multi-slab MessageGate norms for low-M (M < 32). Grid: (M, n_slabs, 1), Block: 256.
__global__ void __launch_bounds__(256) k_engine_msggate_norms_slabs_f32(
    MsgGateDownSlabs slabs,
    int32_t M,
    int32_t D,
    float eps,
    int32_t n_slabs) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t si = static_cast<int32_t>(blockIdx.y);
  if (m >= M || si >= n_slabs) return;

  __shared__ float smem[8];
  const float* hc = slabs.h_cur[si] + static_cast<size_t>(m) * static_cast<size_t>(D);
  const float* hm = slabs.h_msg[si] + static_cast<size_t>(m) * static_cast<size_t>(D);
  float* inv_out = slabs.inv_in[si];
  const int32_t d4 = D >> 2;
  const float4* hc4 = reinterpret_cast<const float4*>(hc);
  const float4* hm4 = reinterpret_cast<const float4*>(hm);
  float ssh = 0.0f;
  float ssm = 0.0f;
  for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d4; j += 256) {
    const float4 a = hc4[j];
    const float4 b = hm4[j];
    ssh = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ssh))));
    ssm = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ssm))));
  }
  ssh = eng_warp_sum32(ssh);
  ssm = eng_warp_sum32(ssm);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ssh;
  __syncthreads();
  float th = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
  th = eng_warp_sum32(th);
  if (threadIdx.x == 0) inv_out[static_cast<size_t>(m) * 2u] = rsqrtf(th / static_cast<float>(D) + eps);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ssm;
  __syncthreads();
  float tm = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
  tm = eng_warp_sum32(tm);
  if (threadIdx.x == 0) inv_out[static_cast<size_t>(m) * 2u + 1u] = rsqrtf(tm / static_cast<float>(D) + eps);
}

// Multi-slab Multi-Row MessageGate down-proj (1 rank channel/WG, 4x CU saturation on M < 32).
// Grid: (n_slabs * rank, 1, 1), Block: 128. Requires (D & 7) == 0, M <= kMaxM.
template <int32_t kMaxM>
__global__ void __launch_bounds__(128) k_engine_msggate_down_slabs_bf16(
    MsgGateDownSlabs slabs,
    int32_t M,
    int32_t D,
    int32_t rank,
    int32_t n_slabs) {
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t si = bx / rank;
  if (si >= n_slabs) return;
  const int32_t k = bx - si * rank;
  if (k >= rank) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  if constexpr (kMaxM == 1) {
    const float* __restrict__ h_cur = slabs.h_cur[si];
    const float* __restrict__ h_msg = slabs.h_msg[si];
    const uint16_t* __restrict__ wd_h = slabs.w_down[si] + static_cast<size_t>(k) * static_cast<size_t>(2 * D);
    const uint16_t* __restrict__ wd_m = wd_h + static_cast<size_t>(D);
    const int32_t d8 = D >> 3;
    const uint4* wdh4 = reinterpret_cast<const uint4*>(wd_h);
    const uint4* wdm4 = reinterpret_cast<const uint4*>(wd_m);
    float ah0 = 0.0f, ah1 = 0.0f, am0 = 0.0f, am1 = 0.0f;
    int32_t i8 = tid;
    for (; i8 + 128 < d8; i8 += 256) {
      const int32_t c0 = i8 << 3;
      const int32_t c1 = (i8 + 128) << 3;
      const uint4 wh0 = wdh4[i8];
      const uint4 wh1 = wdh4[i8 + 128];
      const uint4 wm0 = wdm4[i8];
      const uint4 wm1 = wdm4[i8 + 128];
      const float4 ch00 = *reinterpret_cast<const float4*>(h_cur + c0);
      const float4 ch01 = *reinterpret_cast<const float4*>(h_cur + c0 + 4);
      const float4 ch10 = *reinterpret_cast<const float4*>(h_cur + c1);
      const float4 ch11 = *reinterpret_cast<const float4*>(h_cur + c1 + 4);
      const float4 cm00 = *reinterpret_cast<const float4*>(h_msg + c0);
      const float4 cm01 = *reinterpret_cast<const float4*>(h_msg + c0 + 4);
      const float4 cm10 = *reinterpret_cast<const float4*>(h_msg + c1);
      const float4 cm11 = *reinterpret_cast<const float4*>(h_msg + c1 + 4);

      ah0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh0.x & 0xffffu)), ch00.x, ah0);
      ah0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh0.x >> 16u)),    ch00.y, ah0);
      ah0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh0.y & 0xffffu)), ch00.z, ah0);
      ah0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh0.y >> 16u)),    ch00.w, ah0);
      ah0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh0.z & 0xffffu)), ch01.x, ah0);
      ah0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh0.z >> 16u)),    ch01.y, ah0);
      ah0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh0.w & 0xffffu)), ch01.z, ah0);
      ah0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh0.w >> 16u)),    ch01.w, ah0);

      ah1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh1.x & 0xffffu)), ch10.x, ah1);
      ah1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh1.x >> 16u)),    ch10.y, ah1);
      ah1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh1.y & 0xffffu)), ch10.z, ah1);
      ah1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh1.y >> 16u)),    ch10.w, ah1);
      ah1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh1.z & 0xffffu)), ch11.x, ah1);
      ah1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh1.z >> 16u)),    ch11.y, ah1);
      ah1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh1.w & 0xffffu)), ch11.z, ah1);
      ah1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh1.w >> 16u)),    ch11.w, ah1);

      am0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm0.x & 0xffffu)), cm00.x, am0);
      am0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm0.x >> 16u)),    cm00.y, am0);
      am0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm0.y & 0xffffu)), cm00.z, am0);
      am0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm0.y >> 16u)),    cm00.w, am0);
      am0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm0.z & 0xffffu)), cm01.x, am0);
      am0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm0.z >> 16u)),    cm01.y, am0);
      am0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm0.w & 0xffffu)), cm01.z, am0);
      am0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm0.w >> 16u)),    cm01.w, am0);

      am1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm1.x & 0xffffu)), cm10.x, am1);
      am1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm1.x >> 16u)),    cm10.y, am1);
      am1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm1.y & 0xffffu)), cm10.z, am1);
      am1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm1.y >> 16u)),    cm10.w, am1);
      am1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm1.z & 0xffffu)), cm11.x, am1);
      am1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm1.z >> 16u)),    cm11.y, am1);
      am1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm1.w & 0xffffu)), cm11.z, am1);
      am1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm1.w >> 16u)),    cm11.w, am1);
    }
    if (i8 < d8) {
      const int32_t col = i8 << 3;
      const uint4 wh = wdh4[i8];
      const uint4 wm = wdm4[i8];
      const float4 ch0 = *reinterpret_cast<const float4*>(h_cur + col);
      const float4 ch1 = *reinterpret_cast<const float4*>(h_cur + col + 4);
      const float4 cm0 = *reinterpret_cast<const float4*>(h_msg + col);
      const float4 cm1 = *reinterpret_cast<const float4*>(h_msg + col + 4);
      ah0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh.x & 0xffffu)), ch0.x, ah0);
      ah0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh.x >> 16u)),    ch0.y, ah0);
      ah0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh.y & 0xffffu)), ch0.z, ah0);
      ah0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh.y >> 16u)),    ch0.w, ah0);
      ah0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh.z & 0xffffu)), ch1.x, ah0);
      ah0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh.z >> 16u)),    ch1.y, ah0);
      ah0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh.w & 0xffffu)), ch1.z, ah0);
      ah0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wh.w >> 16u)),    ch1.w, ah0);

      am0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm.x & 0xffffu)), cm0.x, am0);
      am0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm.x >> 16u)),    cm0.y, am0);
      am0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm.y & 0xffffu)), cm0.z, am0);
      am0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm.y >> 16u)),    cm0.w, am0);
      am0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm.z & 0xffffu)), cm1.x, am0);
      am0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm.z >> 16u)),    cm1.y, am0);
      am0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm.w & 0xffffu)), cm1.z, am0);
      am0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wm.w >> 16u)),    cm1.w, am0);
    }
    __shared__ float sRed[2][4];
    const float th = eng_warp_sum32(ah0 + ah1);
    const float tm = eng_warp_sum32(am0 + am1);
    if (lane == 0) {
      sRed[0][wave] = th;
      sRed[1][wave] = tm;
    }
    __syncthreads();
    if (tid == 0) {
      const float* inv_in = slabs.inv_in[si];
      const float sum_h = sRed[0][0] + sRed[0][1] + sRed[0][2] + sRed[0][3];
      const float sum_m = sRed[1][0] + sRed[1][1] + sRed[1][2] + sRed[1][3];
      slabs.z_out[si][k] = sum_h * inv_in[0] + sum_m * inv_in[1];
    }
    return;
  }

  __shared__ float sInvH[kMaxM];
  __shared__ float sInvM[kMaxM];
  __shared__ float sH[4][kMaxM];
  __shared__ float sOutH[kMaxM];
  const float* inv_in = slabs.inv_in[si];
  if (tid < M && tid < kMaxM) {
    sInvH[tid] = inv_in[static_cast<size_t>(tid) * 2u];
    sInvM[tid] = inv_in[static_cast<size_t>(tid) * 2u + 1u];
  }
  __syncthreads();

  const float* __restrict__ h_cur = slabs.h_cur[si];
  const float* __restrict__ h_msg = slabs.h_msg[si];
  const uint16_t* __restrict__ wd_h = slabs.w_down[si] + static_cast<size_t>(k) * static_cast<size_t>(2 * D);
  const uint16_t* __restrict__ wd_m = wd_h + static_cast<size_t>(D);
  float* __restrict__ z_out = slabs.z_out[si];
  const int32_t d8 = D >> 3;
  const uint4* wdh4 = reinterpret_cast<const uint4*>(wd_h);
  const uint4* wdm4 = reinterpret_cast<const uint4*>(wd_m);

  float acc[kMaxM];
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

  for (int32_t i8 = tid; i8 < d8; i8 += 128) {
    const uint4 wh = wdh4[i8];
    const float w0 = eng_bf16_to_f32(static_cast<uint16_t>(wh.x & 0xffffu));
    const float w1 = eng_bf16_to_f32(static_cast<uint16_t>(wh.x >> 16u));
    const float w2 = eng_bf16_to_f32(static_cast<uint16_t>(wh.y & 0xffffu));
    const float w3 = eng_bf16_to_f32(static_cast<uint16_t>(wh.y >> 16u));
    const float w4 = eng_bf16_to_f32(static_cast<uint16_t>(wh.z & 0xffffu));
    const float w5 = eng_bf16_to_f32(static_cast<uint16_t>(wh.z >> 16u));
    const float w6 = eng_bf16_to_f32(static_cast<uint16_t>(wh.w & 0xffffu));
    const float w7 = eng_bf16_to_f32(static_cast<uint16_t>(wh.w >> 16u));
    const int32_t col = i8 << 3;
#pragma unroll
    for (int32_t m = 0; m < kMaxM; ++m) {
      if (m < M) {
        const float* hc = h_cur + static_cast<size_t>(m) * static_cast<size_t>(D) + col;
        const float4 c0 = *reinterpret_cast<const float4*>(hc);
        const float4 c1 = *reinterpret_cast<const float4*>(hc + 4);
        acc[m] = fmaf(w0, c0.x, fmaf(w1, c0.y, fmaf(w2, c0.z, fmaf(w3, c0.w, acc[m]))));
        acc[m] = fmaf(w4, c1.x, fmaf(w5, c1.y, fmaf(w6, c1.z, fmaf(w7, c1.w, acc[m]))));
      }
    }
  }
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) {
    if (m < M) {
      const float tot = eng_warp_sum32(acc[m]);
      if (lane == 0) sH[wave][m] = tot;
    }
    acc[m] = 0.0f;
  }
  __syncthreads();
  if (tid < M && tid < kMaxM) {
    sOutH[tid] = (sH[0][tid] + sH[1][tid] + sH[2][tid] + sH[3][tid]) * sInvH[tid];
  }
  __syncthreads();

  for (int32_t i8 = tid; i8 < d8; i8 += 128) {
    const uint4 wm = wdm4[i8];
    const float w0 = eng_bf16_to_f32(static_cast<uint16_t>(wm.x & 0xffffu));
    const float w1 = eng_bf16_to_f32(static_cast<uint16_t>(wm.x >> 16u));
    const float w2 = eng_bf16_to_f32(static_cast<uint16_t>(wm.y & 0xffffu));
    const float w3 = eng_bf16_to_f32(static_cast<uint16_t>(wm.y >> 16u));
    const float w4 = eng_bf16_to_f32(static_cast<uint16_t>(wm.z & 0xffffu));
    const float w5 = eng_bf16_to_f32(static_cast<uint16_t>(wm.z >> 16u));
    const float w6 = eng_bf16_to_f32(static_cast<uint16_t>(wm.w & 0xffffu));
    const float w7 = eng_bf16_to_f32(static_cast<uint16_t>(wm.w >> 16u));
    const int32_t col = i8 << 3;
#pragma unroll
    for (int32_t m = 0; m < kMaxM; ++m) {
      if (m < M) {
        const float* hm = h_msg + static_cast<size_t>(m) * static_cast<size_t>(D) + col;
        const float4 c0 = *reinterpret_cast<const float4*>(hm);
        const float4 c1 = *reinterpret_cast<const float4*>(hm + 4);
        acc[m] = fmaf(w0, c0.x, fmaf(w1, c0.y, fmaf(w2, c0.z, fmaf(w3, c0.w, acc[m]))));
        acc[m] = fmaf(w4, c1.x, fmaf(w5, c1.y, fmaf(w6, c1.z, fmaf(w7, c1.w, acc[m]))));
      }
    }
  }
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) {
    if (m < M) {
      const float tot = eng_warp_sum32(acc[m]);
      if (lane == 0) sH[wave][m] = tot;
    }
  }
  __syncthreads();
  if (tid < M && tid < kMaxM) {
    const float tot_m = sH[0][tid] + sH[1][tid] + sH[2][tid] + sH[3][tid];
    z_out[static_cast<size_t>(tid) * static_cast<size_t>(rank) + k] = sOutH[tid] + tot_m * sInvM[tid];
  }
}

// Multi-slab Multi-Row MessageGate up-combine (rank == 64, M <= 31; loads w_forget/w_gain ONCE!).
// Grid: (n_slabs * ceil(D / 4), 1, 1), Block: 128.
__global__ void __launch_bounds__(128) k_engine_msggate_apply_slabs_bf16(
    MsgGateApplySlabs slabs,
    int32_t M,
    int32_t D,
    int32_t rank,
    int32_t n_slabs) {
  const int32_t n_tiles = (D + 3) / 4;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t si = bx / n_tiles;
  if (si >= n_slabs || rank != 64 || M > 31) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float* z_in = slabs.z_in[si];
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t j = (bx - si * n_tiles) * 4 + wave;
  if (j >= D) return;

  const uint32_t f2 = *reinterpret_cast<const uint32_t*>(
      slabs.w_forget[si] + static_cast<size_t>(j) * 64u + lane * 2);
  const uint32_t g2 = *reinterpret_cast<const uint32_t*>(
      slabs.w_gain[si] + static_cast<size_t>(j) * 64u + lane * 2);
  const float wf0 = eng_bf16_to_f32(static_cast<uint16_t>(f2 & 0xffffu));
  const float wf1 = eng_bf16_to_f32(static_cast<uint16_t>(f2 >> 16u));
  const float wg0 = eng_bf16_to_f32(static_cast<uint16_t>(g2 & 0xffffu));
  const float wg1 = eng_bf16_to_f32(static_cast<uint16_t>(g2 >> 16u));
  const float* __restrict__ h_cur = slabs.h_cur[si];
  const float* __restrict__ h_msg = slabs.h_msg[si];
  float* __restrict__ out = slabs.out[si];
  const int32_t k0 = lane * 2;
  for (int32_t m = 0; m < M; ++m) {
    const float2 zv = *reinterpret_cast<const float2*>(z_in + static_cast<size_t>(m) * 64u + k0);
    const float df = eng_warp_sum32(fmaf(wf0, zv.x, wf1 * zv.y));
    const float dg = eng_warp_sum32(fmaf(wg0, zv.x, wg1 * zv.y));
    if (lane == 0) {
      const size_t off = static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(j);
      out[off] = (1.0f - tanhf(df)) * h_cur[off] + tanhf(dg) * h_msg[off];
    }
  }
}

// Multi-slab F32->F32(+BF16) register-cached RMSNorm (D <= 3072, (D & 3) == 0).
// Grid: (M, n_slabs, 1), Block: 256.
__global__ void __launch_bounds__(256) k_engine_rmsnorm_slabs_f32(
    RmsNormSlabs slabs,
    int32_t M,
    int32_t D,
    float eps,
    int32_t n_slabs) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t si = static_cast<int32_t>(blockIdx.y);
  if (m >= M || si >= n_slabs) return;

  __shared__ float smem[8];
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float* xr = slabs.in[si] + row_off;
  const float* weight = slabs.weight[si];
  float* yr = slabs.out[si] ? (slabs.out[si] + row_off) : nullptr;
  uint16_t* ybf = slabs.out_bf16[si] ? (slabs.out_bf16[si] + row_off) : nullptr;
  const int32_t d4 = D >> 2;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float4* x4 = reinterpret_cast<const float4*>(xr);
  const float4* w4 = weight ? reinterpret_cast<const float4*>(weight) : nullptr;

  float4 cv[3];
  float local_sq = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      const float4 v = x4[j];
      cv[k] = v;
      local_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, local_sq))));
    }
  }
  local_sq = eng_warp_sum32(local_sq);
  if ((tid & 31) == 0) smem[tid >> 5] = local_sq;
  __syncthreads();
  if (tid < 32) {
    float tot = eng_warp_sum32((tid < 8) ? smem[tid] : 0.0f);
    if (tid == 0) smem[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv = smem[0];

  float4* y4 = yr ? reinterpret_cast<float4*>(yr) : nullptr;
  uint2* ybf2 = ybf ? reinterpret_cast<uint2*>(ybf) : nullptr;
#pragma unroll
  for (int32_t k = 0; k < 3; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      const float4 v = cv[k];
      const float4 w = w4 ? w4[j] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
      const float r0 = v.x * inv * w.x;
      const float r1 = v.y * inv * w.y;
      const float r2 = v.z * inv * w.z;
      const float r3 = v.w * inv * w.w;
      if (y4) y4[j] = make_float4(r0, r1, r2, r3);
      if (ybf2) {
        ybf2[j] = make_uint2(
            static_cast<uint32_t>(eng_f32_to_bf16(r0)) |
                (static_cast<uint32_t>(eng_f32_to_bf16(r1)) << 16u),
            static_cast<uint32_t>(eng_f32_to_bf16(r2)) |
                (static_cast<uint32_t>(eng_f32_to_bf16(r3)) << 16u));
      }
    }
  }
}

// Fused Prefill K+V ShortConv4 + K-L2Clip + V-RMSNorm + FP16 Paged KV Store (head_dim == 128, KV <= 8).
// Eliminates d_k_conv & d_v_conv DRAM write+read completely!
// Grid: (ceil(max_pf_rows / rows_per_wg), n_spans, 1), Block: 256 (KV Wave32s).
__global__ void __launch_bounds__(256) k_engine_sconv_kv_prefill_store_f32(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_w_c4,
    const float* __restrict__ v_w_c4,
    const float* __restrict__ k_dyn_w,
    const float* __restrict__ v_dyn_w,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const uint16_t* __restrict__ hist_k_live,
    const uint16_t* __restrict__ hist_v_live,
    int32_t n_visits,
    int32_t visit,
    const hip_ops::QrkvRowMeta* __restrict__ rows,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    uint16_t* __restrict__ kv_pool_k,
    uint16_t* __restrict__ kv_pool_v,
    int32_t page_tokens,
    int32_t swa_ring_tokens,
    int32_t n_kv_heads,
    float rms_eps,
    float qk_l2_clip,
    int32_t rows_per_wg) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t r0 = static_cast<int32_t>(blockIdx.x) * rows_per_wg;
  const bool split2 = (n_kv_heads <= 4 && rows_per_wg >= 2);
  const int32_t wg_grp = split2 ? (wave / n_kv_heads) : 0;
  const int32_t kv_h = split2 ? (wave - wg_grp * n_kv_heads) : wave;
  if (kv_h >= n_kv_heads || wg_grp >= 2 || sp_idx >= n_spans) return;
  const auto sp = spans[sp_idx];
  const int32_t half = split2 ? ((rows_per_wg + 1) >> 1) : rows_per_wg;
  const int32_t row_beg = r0 + wg_grp * half;
  const int32_t wg_end = (r0 + rows_per_wg < sp.n_rows) ? (r0 + rows_per_wg) : sp.n_rows;
  const int32_t r_end = (row_beg + half < wg_end) ? (row_beg + half) : wg_end;
  if (row_beg >= r_end) return;

  const int32_t d4 = lane << 2;
  const int32_t c0 = kv_h * 128 + d4;
  const size_t ch = static_cast<size_t>(n_kv_heads) * 128u;
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;

  const float4 kbw0 = *reinterpret_cast<const float4*>(k_w_c4 + static_cast<size_t>(c0) * 4u);
  const float4 kbw1 = *reinterpret_cast<const float4*>(k_w_c4 + static_cast<size_t>(c0 + 1) * 4u);
  const float4 kbw2 = *reinterpret_cast<const float4*>(k_w_c4 + static_cast<size_t>(c0 + 2) * 4u);
  const float4 kbw3 = *reinterpret_cast<const float4*>(k_w_c4 + static_cast<size_t>(c0 + 3) * 4u);
  const float4 vbw0 = *reinterpret_cast<const float4*>(v_w_c4 + static_cast<size_t>(c0) * 4u);
  const float4 vbw1 = *reinterpret_cast<const float4*>(v_w_c4 + static_cast<size_t>(c0 + 1) * 4u);
  const float4 vbw2 = *reinterpret_cast<const float4*>(v_w_c4 + static_cast<size_t>(c0 + 2) * 4u);
  const float4 vbw3 = *reinterpret_cast<const float4*>(v_w_c4 + static_cast<size_t>(c0 + 3) * 4u);

  auto load_tap4 = [&](const uint16_t* hist, const float* src, int32_t rel) -> float4 {
    if (rel < 0) {
      const uint2 u = *reinterpret_cast<const uint2*>(
          hist + h_base + static_cast<size_t>(rel + 3) * ch + static_cast<size_t>(c0));
      return make_float4(
          eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu)),
          eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u)),
          eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu)),
          eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u)));
    }
    return *reinterpret_cast<const float4*>(
        src + static_cast<size_t>(sp.row_offset + rel) * ch + static_cast<size_t>(c0));
  };

  float4 kx0 = load_tap4(hist_k_live, k_in, row_beg - 3);
  float4 kx1 = load_tap4(hist_k_live, k_in, row_beg - 2);
  float4 kx2 = load_tap4(hist_k_live, k_in, row_beg - 1);
  float4 vx0 = load_tap4(hist_v_live, v_in, row_beg - 3);
  float4 vx1 = load_tap4(hist_v_live, v_in, row_beg - 2);
  float4 vx2 = load_tap4(hist_v_live, v_in, row_beg - 1);

  const float inv_norm = k_dyn_w ? (1.0f / 3.0f) : 0.4472135955f;
  const bool is_global = (swa_ring_tokens <= 0);

  for (int32_t r = row_beg; r < r_end; ++r) {
    const int32_t row = sp.row_offset + r;
    const size_t src_off = static_cast<size_t>(row) * ch + static_cast<size_t>(c0);
    const auto meta = rows[row];
    int32_t lpage, in_page;
    if (is_global && page_tokens == 64) {
      lpage = meta.pos >> 6;
      in_page = meta.pos & 63;
    } else if (!is_global && page_tokens == 64 && swa_ring_tokens == 2048) {
      const int32_t eff = meta.pos & 2047;
      lpage = eff >> 6;
      in_page = eff & 63;
    } else {
      const int32_t eff_pos = is_global ? meta.pos : (meta.pos % swa_ring_tokens);
      lpage = eff_pos / page_tokens;
      in_page = eff_pos % page_tokens;
    }
    const int32_t phys_page = page_table[meta.slot * max_pages_per_slot + lpage];
    const size_t dw_off = k_dyn_w
        ? ((static_cast<size_t>(row) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(kv_h)) * 4u)
        : 0u;
    const size_t kv_dst = (phys_page >= 0)
        ? (((static_cast<size_t>(phys_page) * static_cast<size_t>(page_tokens) +
             static_cast<size_t>(in_page)) * static_cast<size_t>(n_kv_heads) +
            static_cast<size_t>(kv_h)) * 128u + static_cast<size_t>(d4))
        : 0u;

    auto conv_elem = [&](const float4& bw, const float4& dw,
                         float a0, float a1, float a2, float a3) -> float {
      return ((bw.x + dw.w) * a0 + (bw.y + dw.z) * a1 + (bw.z + dw.y) * a2 +
              (bw.w + dw.x) * a3 + a3) *
             inv_norm;
    };

    const float4 kx3 = *reinterpret_cast<const float4*>(k_in + src_off);
    if (phys_page >= 0) {
      const float4 kdw = k_dyn_w ? *reinterpret_cast<const float4*>(k_dyn_w + dw_off)
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const float kc0 = conv_elem(kbw0, kdw, kx0.x, kx1.x, kx2.x, kx3.x);
      const float kc1 = conv_elem(kbw1, kdw, kx0.y, kx1.y, kx2.y, kx3.y);
      const float kc2 = conv_elem(kbw2, kdw, kx0.z, kx1.z, kx2.z, kx3.z);
      const float kc3 = conv_elem(kbw3, kdw, kx0.w, kx1.w, kx2.w, kx3.w);
      const float kl2_sq = fmaf(kc0, kc0, fmaf(kc1, kc1, fmaf(kc2, kc2, kc3 * kc3)));
      const float kl2 = sqrtf(eng_warp_sum32(kl2_sq));
      const float ksc = fminf(qk_l2_clip / (kl2 + 1e-6f), 1.0f);
      const __half kh0 = __float2half_rn(kc0 * ksc);
      const __half kh1 = __float2half_rn(kc1 * ksc);
      const __half kh2 = __float2half_rn(kc2 * ksc);
      const __half kh3 = __float2half_rn(kc3 * ksc);
      uint16_t k_arr[4] = {
          *reinterpret_cast<const uint16_t*>(&kh0), *reinterpret_cast<const uint16_t*>(&kh1),
          *reinterpret_cast<const uint16_t*>(&kh2), *reinterpret_cast<const uint16_t*>(&kh3)};
      uint2 ku;
      __builtin_memcpy(&ku, k_arr, 8);
      *reinterpret_cast<uint2*>(kv_pool_k + kv_dst) = ku;
    }
    kx0 = kx1;
    kx1 = kx2;
    kx2 = kx3;
    __builtin_amdgcn_sched_barrier(0);

    const float4 vx3 = *reinterpret_cast<const float4*>(v_in + src_off);
    if (phys_page >= 0) {
      const float4 vdw = k_dyn_w ? *reinterpret_cast<const float4*>(v_dyn_w + dw_off)
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const float vc0 = conv_elem(vbw0, vdw, vx0.x, vx1.x, vx2.x, vx3.x);
      const float vc1 = conv_elem(vbw1, vdw, vx0.y, vx1.y, vx2.y, vx3.y);
      const float vc2 = conv_elem(vbw2, vdw, vx0.z, vx1.z, vx2.z, vx3.z);
      const float vc3 = conv_elem(vbw3, vdw, vx0.w, vx1.w, vx2.w, vx3.w);
      const float v_sq = fmaf(vc0, vc0, fmaf(vc1, vc1, fmaf(vc2, vc2, vc3 * vc3)));
      const float v_inv = rsqrtf(eng_warp_sum32(v_sq) * (1.0f / 128.0f) + rms_eps);
      const __half vh0 = __float2half_rn(vc0 * v_inv);
      const __half vh1 = __float2half_rn(vc1 * v_inv);
      const __half vh2 = __float2half_rn(vc2 * v_inv);
      const __half vh3 = __float2half_rn(vc3 * v_inv);
      uint16_t v_arr[4] = {
          *reinterpret_cast<const uint16_t*>(&vh0), *reinterpret_cast<const uint16_t*>(&vh1),
          *reinterpret_cast<const uint16_t*>(&vh2), *reinterpret_cast<const uint16_t*>(&vh3)};
      uint2 vu;
      __builtin_memcpy(&vu, v_arr, 8);
      *reinterpret_cast<uint2*>(kv_pool_v + kv_dst) = vu;
    }
    vx0 = vx1;
    vx1 = vx2;
    vx2 = vx3;
  }
}

// Combined race-free ShortConv4 K+V ring commit (1 launch instead of 2).
// Grid: (ceil(kv_dim / 256), n_spans, 1), Block: 256.
__global__ void __launch_bounds__(256) k_engine_sconv_kv_commit_f32(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    uint16_t* __restrict__ hist_k_live,
    uint16_t* __restrict__ hist_v_live,
    int32_t n_visits,
    int32_t visit,
    int32_t channels) {
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (sp_idx >= n_spans || c >= channels) return;
  const auto sp = spans[sp_idx];
  if (sp.n_rows <= 0) return;

  const size_t ch = static_cast<size_t>(channels);
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;
  auto out_tap = [&](const float* src, const uint16_t* hist, int32_t rel) -> uint16_t {
    if (rel < 0) return hist[h_base + static_cast<size_t>(rel + 3) * ch + c];
    return eng_f32_to_bf16(src[static_cast<size_t>(sp.row_offset + rel) * ch + c]);
  };
  const uint16_t kt0 = out_tap(k_in, hist_k_live, sp.n_rows - 3);
  const uint16_t kt1 = out_tap(k_in, hist_k_live, sp.n_rows - 2);
  const uint16_t kt2 = out_tap(k_in, hist_k_live, sp.n_rows - 1);
  const uint16_t vt0 = out_tap(v_in, hist_v_live, sp.n_rows - 3);
  const uint16_t vt1 = out_tap(v_in, hist_v_live, sp.n_rows - 2);
  const uint16_t vt2 = out_tap(v_in, hist_v_live, sp.n_rows - 1);
  hist_k_live[h_base + 0u * ch + c] = kt0;
  hist_k_live[h_base + 1u * ch + c] = kt1;
  hist_k_live[h_base + 2u * ch + c] = kt2;
  hist_v_live[h_base + 0u * ch + c] = vt0;
  hist_v_live[h_base + 1u * ch + c] = vt1;
  hist_v_live[h_base + 2u * ch + c] = vt2;
}

// Fused Decode/Verify K+V ShortConv4 + K-L2Clip + V-RMSNorm + FP16 Paged KV Store (+ trace).
// Grid: (n_spans, 1, 1), Block: 256 (KV Wave32s). Bit-exact BF16 history ring + trace!
__global__ void __launch_bounds__(256) k_engine_sconv_kv_decode_store_f32(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_w_c4,
    const float* __restrict__ v_w_c4,
    const float* __restrict__ k_dyn_w,
    const float* __restrict__ v_dyn_w,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    uint16_t* __restrict__ hist_k_live,
    uint16_t* __restrict__ hist_v_live,
    uint16_t* __restrict__ hist_k_trace,
    uint16_t* __restrict__ hist_v_trace,
    int32_t n_visits,
    int32_t visit,
    const hip_ops::QrkvRowMeta* __restrict__ rows,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    uint16_t* __restrict__ kv_pool_k,
    uint16_t* __restrict__ kv_pool_v,
    int32_t page_tokens,
    int32_t swa_ring_tokens,
    int32_t n_kv_heads,
    float rms_eps,
    float qk_l2_clip) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.x);
  if (wave >= n_kv_heads || sp_idx >= n_spans) return;

  const auto sp = spans[sp_idx];
  const int32_t d4 = lane << 2;
  const int32_t c0 = wave * 128 + d4;
  const size_t ch = static_cast<size_t>(n_kv_heads) * 128u;
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;

  uint2 kt0 = *reinterpret_cast<const uint2*>(hist_k_live + h_base + 0u * ch + c0);
  uint2 kt1 = *reinterpret_cast<const uint2*>(hist_k_live + h_base + 1u * ch + c0);
  uint2 kt2 = *reinterpret_cast<const uint2*>(hist_k_live + h_base + 2u * ch + c0);
  uint2 vt0 = *reinterpret_cast<const uint2*>(hist_v_live + h_base + 0u * ch + c0);
  uint2 vt1 = *reinterpret_cast<const uint2*>(hist_v_live + h_base + 1u * ch + c0);
  uint2 vt2 = *reinterpret_cast<const uint2*>(hist_v_live + h_base + 2u * ch + c0);

  if (hist_k_trace) {
    const size_t tr0 =
        ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
          static_cast<size_t>(visit)) * 5u + 0u) * 3u * ch;
    *reinterpret_cast<uint2*>(hist_k_trace + tr0 + 0u * ch + c0) = kt0;
    *reinterpret_cast<uint2*>(hist_k_trace + tr0 + 1u * ch + c0) = kt1;
    *reinterpret_cast<uint2*>(hist_k_trace + tr0 + 2u * ch + c0) = kt2;
    *reinterpret_cast<uint2*>(hist_v_trace + tr0 + 0u * ch + c0) = vt0;
    *reinterpret_cast<uint2*>(hist_v_trace + tr0 + 1u * ch + c0) = vt1;
    *reinterpret_cast<uint2*>(hist_v_trace + tr0 + 2u * ch + c0) = vt2;
  }

  const float4 kbw0 = *reinterpret_cast<const float4*>(k_w_c4 + static_cast<size_t>(c0) * 4u);
  const float4 kbw1 = *reinterpret_cast<const float4*>(k_w_c4 + static_cast<size_t>(c0 + 1) * 4u);
  const float4 kbw2 = *reinterpret_cast<const float4*>(k_w_c4 + static_cast<size_t>(c0 + 2) * 4u);
  const float4 kbw3 = *reinterpret_cast<const float4*>(k_w_c4 + static_cast<size_t>(c0 + 3) * 4u);
  const float4 vbw0 = *reinterpret_cast<const float4*>(v_w_c4 + static_cast<size_t>(c0) * 4u);
  const float4 vbw1 = *reinterpret_cast<const float4*>(v_w_c4 + static_cast<size_t>(c0 + 1) * 4u);
  const float4 vbw2 = *reinterpret_cast<const float4*>(v_w_c4 + static_cast<size_t>(c0 + 2) * 4u);
  const float4 vbw3 = *reinterpret_cast<const float4*>(v_w_c4 + static_cast<size_t>(c0 + 3) * 4u);

  const float inv_norm = k_dyn_w ? (1.0f / 3.0f) : 0.4472135955f;
  const bool is_global = (swa_ring_tokens <= 0);

  auto unpack4 = [](uint2 u) -> float4 {
    return make_float4(
        eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu)),
        eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u)),
        eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu)),
        eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u)));
  };
  auto pack4 = [](const float4& v) -> uint2 {
    return make_uint2(
        static_cast<uint32_t>(eng_f32_to_bf16(v.x)) |
            (static_cast<uint32_t>(eng_f32_to_bf16(v.y)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v.z)) |
            (static_cast<uint32_t>(eng_f32_to_bf16(v.w)) << 16u));
  };

  for (int32_t r = 0; r < sp.n_rows; ++r) {
    const int32_t row = sp.row_offset + r;
    const size_t src_off = static_cast<size_t>(row) * ch + static_cast<size_t>(c0);
    const float4 kx3 = *reinterpret_cast<const float4*>(k_in + src_off);
    const float4 vx3 = *reinterpret_cast<const float4*>(v_in + src_off);
    const float4 kx0 = unpack4(kt0);
    const float4 kx1 = unpack4(kt1);
    const float4 kx2 = unpack4(kt2);
    const float4 vx0 = unpack4(vt0);
    const float4 vx1 = unpack4(vt1);
    const float4 vx2 = unpack4(vt2);
    float4 kdw = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 vdw = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (k_dyn_w) {
      const size_t dw_off = (static_cast<size_t>(row) * static_cast<size_t>(n_kv_heads) +
                             static_cast<size_t>(wave)) * 4u;
      kdw = *reinterpret_cast<const float4*>(k_dyn_w + dw_off);
      vdw = *reinterpret_cast<const float4*>(v_dyn_w + dw_off);
    }

    auto conv_elem = [&](const float4& bw, const float4& dw,
                         float a0, float a1, float a2, float a3) -> float {
      return ((bw.x + dw.w) * a0 + (bw.y + dw.z) * a1 + (bw.z + dw.y) * a2 +
              (bw.w + dw.x) * a3 + a3) *
             inv_norm;
    };
    const float kc0 = conv_elem(kbw0, kdw, kx0.x, kx1.x, kx2.x, kx3.x);
    const float kc1 = conv_elem(kbw1, kdw, kx0.y, kx1.y, kx2.y, kx3.y);
    const float kc2 = conv_elem(kbw2, kdw, kx0.z, kx1.z, kx2.z, kx3.z);
    const float kc3 = conv_elem(kbw3, kdw, kx0.w, kx1.w, kx2.w, kx3.w);
    const float vc0 = conv_elem(vbw0, vdw, vx0.x, vx1.x, vx2.x, vx3.x);
    const float vc1 = conv_elem(vbw1, vdw, vx0.y, vx1.y, vx2.y, vx3.y);
    const float vc2 = conv_elem(vbw2, vdw, vx0.z, vx1.z, vx2.z, vx3.z);
    const float vc3 = conv_elem(vbw3, vdw, vx0.w, vx1.w, vx2.w, vx3.w);

    const float kl2_sq = fmaf(kc0, kc0, fmaf(kc1, kc1, fmaf(kc2, kc2, kc3 * kc3)));
    const float v_sq = fmaf(vc0, vc0, fmaf(vc1, vc1, fmaf(vc2, vc2, vc3 * vc3)));
    const float kl2 = sqrtf(eng_warp_sum32(kl2_sq));
    const float ksc = fminf(qk_l2_clip / (kl2 + 1e-6f), 1.0f);
    const float v_inv = rsqrtf(eng_warp_sum32(v_sq) * (1.0f / 128.0f) + rms_eps);

    const auto meta = rows[row];
    int32_t lpage, in_page;
    if (is_global && page_tokens == 64) {
      lpage = meta.pos >> 6;
      in_page = meta.pos & 63;
    } else if (!is_global && page_tokens == 64 && swa_ring_tokens == 2048) {
      const int32_t eff = meta.pos & 2047;
      lpage = eff >> 6;
      in_page = eff & 63;
    } else {
      const int32_t eff_pos = is_global ? meta.pos : (meta.pos % swa_ring_tokens);
      lpage = eff_pos / page_tokens;
      in_page = eff_pos % page_tokens;
    }
    const int32_t phys_page = page_table[meta.slot * max_pages_per_slot + lpage];
    if (phys_page >= 0) {
      const size_t kv_dst =
          ((static_cast<size_t>(phys_page) * static_cast<size_t>(page_tokens) +
            static_cast<size_t>(in_page)) * static_cast<size_t>(n_kv_heads) +
           static_cast<size_t>(wave)) * 128u + static_cast<size_t>(d4);
      const __half kh0 = __float2half_rn(kc0 * ksc);
      const __half kh1 = __float2half_rn(kc1 * ksc);
      const __half kh2 = __float2half_rn(kc2 * ksc);
      const __half kh3 = __float2half_rn(kc3 * ksc);
      const __half vh0 = __float2half_rn(vc0 * v_inv);
      const __half vh1 = __float2half_rn(vc1 * v_inv);
      const __half vh2 = __float2half_rn(vc2 * v_inv);
      const __half vh3 = __float2half_rn(vc3 * v_inv);
      uint16_t k_arr[4] = {
          *reinterpret_cast<const uint16_t*>(&kh0), *reinterpret_cast<const uint16_t*>(&kh1),
          *reinterpret_cast<const uint16_t*>(&kh2), *reinterpret_cast<const uint16_t*>(&kh3)};
      uint16_t v_arr[4] = {
          *reinterpret_cast<const uint16_t*>(&vh0), *reinterpret_cast<const uint16_t*>(&vh1),
          *reinterpret_cast<const uint16_t*>(&vh2), *reinterpret_cast<const uint16_t*>(&vh3)};
      uint2 ku, vu;
      __builtin_memcpy(&ku, k_arr, 8);
      __builtin_memcpy(&vu, v_arr, 8);
      *reinterpret_cast<uint2*>(kv_pool_k + kv_dst) = ku;
      *reinterpret_cast<uint2*>(kv_pool_v + kv_dst) = vu;
    }
    kt0 = kt1;
    kt1 = kt2;
    kt2 = pack4(kx3);
    vt0 = vt1;
    vt1 = vt2;
    vt2 = pack4(vx3);
    if (hist_k_trace) {
      const size_t tr_base =
          ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
            static_cast<size_t>(visit)) * 5u + static_cast<size_t>(r + 1)) * 3u * ch;
      *reinterpret_cast<uint2*>(hist_k_trace + tr_base + 0u * ch + c0) = kt0;
      *reinterpret_cast<uint2*>(hist_k_trace + tr_base + 1u * ch + c0) = kt1;
      *reinterpret_cast<uint2*>(hist_k_trace + tr_base + 2u * ch + c0) = kt2;
      *reinterpret_cast<uint2*>(hist_v_trace + tr_base + 0u * ch + c0) = vt0;
      *reinterpret_cast<uint2*>(hist_v_trace + tr_base + 1u * ch + c0) = vt1;
      *reinterpret_cast<uint2*>(hist_v_trace + tr_base + 2u * ch + c0) = vt2;
    }
  }
  *reinterpret_cast<uint2*>(hist_k_live + h_base + 0u * ch + c0) = kt0;
  *reinterpret_cast<uint2*>(hist_k_live + h_base + 1u * ch + c0) = kt1;
  *reinterpret_cast<uint2*>(hist_k_live + h_base + 2u * ch + c0) = kt2;
  *reinterpret_cast<uint2*>(hist_v_live + h_base + 0u * ch + c0) = vt0;
  *reinterpret_cast<uint2*>(hist_v_live + h_base + 1u * ch + c0) = vt1;
  *reinterpret_cast<uint2*>(hist_v_live + h_base + 2u * ch + c0) = vt2;
}

// 8-head/WG Q + R clip (head_dim == 128). Grid: (ceil(H / 8), M, 1), Block: 256.
// 1-head/WG Wave32 Q + R clip for M <= 4 (saturates all 40 CUs at M=1: 48 WGs vs 6).
// Grid: (H, M, 1), Block: 32.
__global__ void __launch_bounds__(32) k_engine_qr_clip_dec_f32(
    const hip_ops::QrkvRowMeta* __restrict__ rows,
    const float* __restrict__ q_in,
    const float* __restrict__ r_in,
    const float* __restrict__ q_clip_w,
    const float* __restrict__ r_clip_w,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    int32_t swa_ring_tokens,
    int32_t n_q_heads,
    int32_t d_rel,
    float qk_l2_clip,
    float rel_l2_clip,
    int32_t log_scale_floor,
    float log_scale_alpha) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t d4 = lane << 2;
  const size_t qw_off = static_cast<size_t>(h) * 128u;
  const float4 qw = q_clip_w
      ? *reinterpret_cast<const float4*>(q_clip_w + qw_off + static_cast<size_t>(d4))
      : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
  const auto meta = rows[row];
  float tau = 1.0f;
  if (swa_ring_tokens <= 0 && log_scale_floor > 0 && meta.pos >= log_scale_floor) {
    tau = 1.0f + log_scale_alpha *
                     logf(static_cast<float>(meta.pos + 1) / static_cast<float>(log_scale_floor));
  }
  const size_t q_off =
      (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(h)) * 128u;
  float4 qv = *reinterpret_cast<const float4*>(q_in + q_off + static_cast<size_t>(d4));
  qv.x *= qw.x;
  qv.y *= qw.y;
  qv.z *= qw.z;
  qv.w *= qw.w;
  const float l2_sq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
  const float l2 = sqrtf(eng_warp_sum32(l2_sq));
  const float sc = fminf(qk_l2_clip / (l2 + 1e-6f), 1.0f) * tau;
  *reinterpret_cast<float4*>(q_out + q_off + static_cast<size_t>(d4)) =
      make_float4(qv.x * sc, qv.y * sc, qv.z * sc, qv.w * sc);

  if (r_in && r_out && d_rel > 0) {
    const size_t r_off = (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                          static_cast<size_t>(h)) * static_cast<size_t>(d_rel);
    float rv = 0.0f;
    float rl2_sq = 0.0f;
    if (lane < d_rel) {
      const float rw = r_clip_w ? r_clip_w[static_cast<size_t>(h) * static_cast<size_t>(d_rel) + lane] : 1.0f;
      rv = r_in[r_off + lane] * rw;
      rl2_sq = rv * rv;
    }
    const float rl2 = sqrtf(eng_warp_sum32(rl2_sq));
    const float rsc = fminf(rel_l2_clip / (rl2 + 1e-6f), 1.0f) * tau;
    if (lane < d_rel) r_out[r_off + lane] = rv * rsc;
  }
}

// 8-head/WG Q + R clip (head_dim == 128). Grid: (ceil(H / 8), ceil(M / rows_per_wg), 1), Block: 256.
__global__ void __launch_bounds__(256) k_engine_qr_clip_f32(
    const hip_ops::QrkvRowMeta* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const float* __restrict__ r_in,
    const float* __restrict__ q_clip_w,
    const float* __restrict__ r_clip_w,
    float* __restrict__ q_out,
    float* __restrict__ r_out,
    int32_t swa_ring_tokens,
    int32_t n_q_heads,
    int32_t d_rel,
    float qk_l2_clip,
    float rel_l2_clip,
    int32_t log_scale_floor,
    float log_scale_alpha) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.x) * 8 + (tid >> 5);
  const int32_t lane = tid & 31;
  if (row >= n_rows || h >= n_q_heads) return;

  const auto meta = rows[row];
  const bool is_global = (swa_ring_tokens <= 0);
  float tau = 1.0f;
  if (is_global && log_scale_floor > 0 && meta.pos >= log_scale_floor) {
    tau = 1.0f + log_scale_alpha *
                     logf(static_cast<float>(meta.pos + 1) / static_cast<float>(log_scale_floor));
  }

  const int32_t d4 = lane << 2;
  const size_t q_off =
      (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(h)) * 128u;
  const size_t qw_off = static_cast<size_t>(h) * 128u;
  float4 qv = *reinterpret_cast<const float4*>(q_in + q_off + static_cast<size_t>(d4));
  if (q_clip_w) {
    const float4 qw = *reinterpret_cast<const float4*>(q_clip_w + qw_off + static_cast<size_t>(d4));
    qv.x *= qw.x;
    qv.y *= qw.y;
    qv.z *= qw.z;
    qv.w *= qw.w;
  }
  const float l2_sq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
  const float l2 = sqrtf(eng_warp_sum32(l2_sq));
  const float sc = fminf(qk_l2_clip / (l2 + 1e-6f), 1.0f) * tau;
  *reinterpret_cast<float4*>(q_out + q_off + static_cast<size_t>(d4)) =
      make_float4(qv.x * sc, qv.y * sc, qv.z * sc, qv.w * sc);

  if (r_in && r_out && d_rel > 0) {
    const size_t r_off = (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                          static_cast<size_t>(h)) * static_cast<size_t>(d_rel);
    const size_t rw_off = static_cast<size_t>(h) * static_cast<size_t>(d_rel);
    float rv = 0.0f;
    float rl2_sq = 0.0f;
    if (lane < d_rel) {
      const float w = r_clip_w ? r_clip_w[rw_off + lane] : 1.0f;
      rv = r_in[r_off + lane] * w;
      rl2_sq = rv * rv;
    }
    const float rl2 = sqrtf(eng_warp_sum32(rl2_sq));
    const float rsc = fminf(rel_l2_clip / (rl2 + 1e-6f), 1.0f) * tau;
    if (lane < d_rel) r_out[r_off + lane] = rv * rsc;
  }
}

// Fused Decode/Verify w_o GEMV + post_attn_conv + residual (+ optional trace) for M < 16.
// Eliminates d_o_proj DRAM roundtrip + 48 barriers!
// Grid: (ceil(D / 4), 1, 1), Block: 128.
template <int32_t kMaxM>
__global__ void __launch_bounds__(128) k_engine_w_o_sconv_decode(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ X,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    uint16_t* __restrict__ hist_live,
    uint16_t* __restrict__ hist_trace,
    int32_t n_visits,
    int32_t visit,
    int32_t M,
    int32_t D,
    int32_t q_dim,
    bool add_to_out) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;

  if constexpr (kMaxM == 1) {
    const int32_t sub_wave = wave >> 1;
    const int32_t w_pair = wave & 1;
    const int32_t c = static_cast<int32_t>(blockIdx.x) * 2 + sub_wave;
    const int32_t lane64 = (w_pair << 5) + lane;
    const int32_t k8_total = q_dim >> 3;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (c < D) {
      const uint4* w_v4 = reinterpret_cast<const uint4*>(
          W_bf16 + static_cast<size_t>(c) * static_cast<size_t>(q_dim));
      int32_t k8 = lane64;
      for (; k8 + 64 < k8_total; k8 += 128) {
        const uint4 wq0 = w_v4[k8];
        const uint4 wq1 = w_v4[k8 + 64];
        const int32_t c0 = k8 << 3;
        const int32_t c1 = (k8 + 64) << 3;
        const float4 x00 = *reinterpret_cast<const float4*>(X + c0);
        const float4 x01 = *reinterpret_cast<const float4*>(X + c0 + 4);
        const float4 x10 = *reinterpret_cast<const float4*>(X + c1);
        const float4 x11 = *reinterpret_cast<const float4*>(X + c1 + 4);
        acc0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq0.x & 0xffffu)), x00.x, acc0);
        acc0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq0.x >> 16u)),    x00.y, acc0);
        acc0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq0.y & 0xffffu)), x00.z, acc0);
        acc0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq0.y >> 16u)),    x00.w, acc0);
        acc0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq0.z & 0xffffu)), x01.x, acc0);
        acc0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq0.z >> 16u)),    x01.y, acc0);
        acc0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq0.w & 0xffffu)), x01.z, acc0);
        acc0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq0.w >> 16u)),    x01.w, acc0);

        acc1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq1.x & 0xffffu)), x10.x, acc1);
        acc1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq1.x >> 16u)),    x10.y, acc1);
        acc1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq1.y & 0xffffu)), x10.z, acc1);
        acc1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq1.y >> 16u)),    x10.w, acc1);
        acc1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq1.z & 0xffffu)), x11.x, acc1);
        acc1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq1.z >> 16u)),    x11.y, acc1);
        acc1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq1.w & 0xffffu)), x11.z, acc1);
        acc1 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq1.w >> 16u)),    x11.w, acc1);
      }
      if (k8 < k8_total) {
        const uint4 wq = w_v4[k8];
        const int32_t col = k8 << 3;
        const float4 x0 = *reinterpret_cast<const float4*>(X + col);
        const float4 x1 = *reinterpret_cast<const float4*>(X + col + 4);
        acc0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq.x & 0xffffu)), x0.x, acc0);
        acc0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq.x >> 16u)),    x0.y, acc0);
        acc0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq.y & 0xffffu)), x0.z, acc0);
        acc0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq.y >> 16u)),    x0.w, acc0);
        acc0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq.z & 0xffffu)), x1.x, acc0);
        acc0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq.z >> 16u)),    x1.y, acc0);
        acc0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq.w & 0xffffu)), x1.z, acc0);
        acc0 = fmaf(eng_bf16_to_f32(static_cast<uint16_t>(wq.w >> 16u)),    x1.w, acc0);
      }
    }
    __shared__ float sPair[2][2];
    const float wsum = eng_warp_sum32(acc0 + acc1);
    if (lane == 0) sPair[sub_wave][w_pair] = wsum;
    __syncthreads();
    if (c >= D || w_pair != 0 || lane != 0) return;
    const float xc = sPair[sub_wave][0] + sPair[sub_wave][1];

    const float4 bw = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c) * 4u);
    const float inv_norm = 0.4472135955f;
    const size_t ch = static_cast<size_t>(D);
    if (n_spans > 0) {
      const auto sp = spans[0];
      if (sp.n_rows > 0) {
        const size_t h_base =
            (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
             static_cast<size_t>(visit)) * 3u * ch;
        uint16_t t0 = hist_live[h_base + 0u * ch + static_cast<size_t>(c)];
        uint16_t t1 = hist_live[h_base + 1u * ch + static_cast<size_t>(c)];
        uint16_t t2 = hist_live[h_base + 2u * ch + static_cast<size_t>(c)];
        if (hist_trace) {
          const size_t tr0 =
              ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
                static_cast<size_t>(visit)) * 5u + 0u) * 3u * ch;
          hist_trace[tr0 + 0u * ch + static_cast<size_t>(c)] = t0;
          hist_trace[tr0 + 1u * ch + static_cast<size_t>(c)] = t1;
          hist_trace[tr0 + 2u * ch + static_cast<size_t>(c)] = t2;
        }
        const float conv = bw.x * eng_bf16_to_f32(t0) + bw.y * eng_bf16_to_f32(t1) +
                           bw.z * eng_bf16_to_f32(t2) + bw.w * xc + xc;
        const float val = conv * inv_norm;
        const size_t row_off = static_cast<size_t>(sp.row_offset) * ch + static_cast<size_t>(c);
        if (add_to_out) {
          y_out[row_off] += val;
        } else {
          y_out[row_off] = val;
        }
        t0 = t1;
        t1 = t2;
        t2 = eng_f32_to_bf16(xc);
        if (hist_trace) {
          const size_t tr_base =
              ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
                static_cast<size_t>(visit)) * 5u + 1u) * 3u * ch;
          hist_trace[tr_base + 0u * ch + static_cast<size_t>(c)] = t0;
          hist_trace[tr_base + 1u * ch + static_cast<size_t>(c)] = t1;
          hist_trace[tr_base + 2u * ch + static_cast<size_t>(c)] = t2;
        }
        hist_live[h_base + 0u * ch + static_cast<size_t>(c)] = t0;
        hist_live[h_base + 1u * ch + static_cast<size_t>(c)] = t1;
        hist_live[h_base + 2u * ch + static_cast<size_t>(c)] = t2;
      }
    }
    return;
  }

  const int32_t c = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (c >= D) return;

  const uint4* w_v4 = reinterpret_cast<const uint4*>(
      W_bf16 + static_cast<size_t>(c) * static_cast<size_t>(q_dim));
  const int32_t k8_total = q_dim >> 3;

  float acc[kMaxM];
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

  {
    int32_t k8 = lane;
    if constexpr (kMaxM == 4) {
      for (; k8 + 32 < k8_total; k8 += 64) {
        const uint4 wq0 = w_v4[k8];
        const uint4 wq1 = w_v4[k8 + 32];
        const int32_t c0 = k8 << 3;
        const int32_t c1 = (k8 + 32) << 3;
        const float w00 = eng_bf16_to_f32(static_cast<uint16_t>(wq0.x & 0xffffu));
        const float w01 = eng_bf16_to_f32(static_cast<uint16_t>(wq0.x >> 16u));
        const float w02 = eng_bf16_to_f32(static_cast<uint16_t>(wq0.y & 0xffffu));
        const float w03 = eng_bf16_to_f32(static_cast<uint16_t>(wq0.y >> 16u));
        const float w04 = eng_bf16_to_f32(static_cast<uint16_t>(wq0.z & 0xffffu));
        const float w05 = eng_bf16_to_f32(static_cast<uint16_t>(wq0.z >> 16u));
        const float w06 = eng_bf16_to_f32(static_cast<uint16_t>(wq0.w & 0xffffu));
        const float w07 = eng_bf16_to_f32(static_cast<uint16_t>(wq0.w >> 16u));
        const float w10 = eng_bf16_to_f32(static_cast<uint16_t>(wq1.x & 0xffffu));
        const float w11 = eng_bf16_to_f32(static_cast<uint16_t>(wq1.x >> 16u));
        const float w12 = eng_bf16_to_f32(static_cast<uint16_t>(wq1.y & 0xffffu));
        const float w13 = eng_bf16_to_f32(static_cast<uint16_t>(wq1.y >> 16u));
        const float w14 = eng_bf16_to_f32(static_cast<uint16_t>(wq1.z & 0xffffu));
        const float w15 = eng_bf16_to_f32(static_cast<uint16_t>(wq1.z >> 16u));
        const float w16 = eng_bf16_to_f32(static_cast<uint16_t>(wq1.w & 0xffffu));
        const float w17 = eng_bf16_to_f32(static_cast<uint16_t>(wq1.w >> 16u));
#pragma unroll
        for (int32_t m = 0; m < 4; ++m) {
          if (m < M) {
            const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(q_dim);
            const float4 x00 = *reinterpret_cast<const float4*>(xm + c0);
            const float4 x01 = *reinterpret_cast<const float4*>(xm + c0 + 4);
            const float4 x10 = *reinterpret_cast<const float4*>(xm + c1);
            const float4 x11 = *reinterpret_cast<const float4*>(xm + c1 + 4);
            acc[m] = fmaf(w00, x00.x, fmaf(w01, x00.y, fmaf(w02, x00.z, fmaf(w03, x00.w, acc[m]))));
            acc[m] = fmaf(w04, x01.x, fmaf(w05, x01.y, fmaf(w06, x01.z, fmaf(w07, x01.w, acc[m]))));
            acc[m] = fmaf(w10, x10.x, fmaf(w11, x10.y, fmaf(w12, x10.z, fmaf(w13, x10.w, acc[m]))));
            acc[m] = fmaf(w14, x11.x, fmaf(w15, x11.y, fmaf(w16, x11.z, fmaf(w17, x11.w, acc[m]))));
          }
        }
      }
    }
    for (; k8 < k8_total; k8 += 32) {
      const uint4 wq = w_v4[k8];
      const float w0 = eng_bf16_to_f32(static_cast<uint16_t>(wq.x & 0xffffu));
      const float w1 = eng_bf16_to_f32(static_cast<uint16_t>(wq.x >> 16u));
      const float w2 = eng_bf16_to_f32(static_cast<uint16_t>(wq.y & 0xffffu));
      const float w3 = eng_bf16_to_f32(static_cast<uint16_t>(wq.y >> 16u));
      const float w4 = eng_bf16_to_f32(static_cast<uint16_t>(wq.z & 0xffffu));
      const float w5 = eng_bf16_to_f32(static_cast<uint16_t>(wq.z >> 16u));
      const float w6 = eng_bf16_to_f32(static_cast<uint16_t>(wq.w & 0xffffu));
      const float w7 = eng_bf16_to_f32(static_cast<uint16_t>(wq.w >> 16u));
      const int32_t col = k8 << 3;
#pragma unroll
      for (int32_t m = 0; m < kMaxM; ++m) {
        if (m < M) {
          const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(q_dim) + col;
          const float4 x0 = *reinterpret_cast<const float4*>(xm);
          const float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
          acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc[m]))));
          acc[m] = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[m]))));
        }
      }
    }
  }

  __shared__ float sAcc[4][kMaxM];
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) {
    if (m < M) {
      const float v = eng_warp_sum32(acc[m]);
      if (lane == 0) sAcc[wave][m] = v;
    }
  }
  if (lane != 0) return;

  const float4 bw = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c) * 4u);
  const float inv_norm = 0.4472135955f;
  const size_t ch = static_cast<size_t>(D);
  for (int32_t sp_idx = 0; sp_idx < n_spans; ++sp_idx) {
    const auto sp = spans[sp_idx];
    const size_t h_base =
        (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
         static_cast<size_t>(visit)) * 3u * ch;
    uint16_t t0 = hist_live[h_base + 0u * ch + static_cast<size_t>(c)];
    uint16_t t1 = hist_live[h_base + 1u * ch + static_cast<size_t>(c)];
    uint16_t t2 = hist_live[h_base + 2u * ch + static_cast<size_t>(c)];
    if (hist_trace) {
      const size_t tr0 =
          ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
            static_cast<size_t>(visit)) * 5u + 0u) * 3u * ch;
      hist_trace[tr0 + 0u * ch + static_cast<size_t>(c)] = t0;
      hist_trace[tr0 + 1u * ch + static_cast<size_t>(c)] = t1;
      hist_trace[tr0 + 2u * ch + static_cast<size_t>(c)] = t2;
    }
    for (int32_t r = 0; r < sp.n_rows; ++r) {
      const int32_t row = sp.row_offset + r;
      const float xc = sAcc[wave][row];
      const float conv = bw.x * eng_bf16_to_f32(t0) + bw.y * eng_bf16_to_f32(t1) +
                         bw.z * eng_bf16_to_f32(t2) + bw.w * xc + xc;
      const float val = conv * inv_norm;
      const size_t row_off = static_cast<size_t>(row) * ch + static_cast<size_t>(c);
      if (add_to_out) {
        y_out[row_off] += val;
      } else {
        y_out[row_off] = val;
      }
      t0 = t1;
      t1 = t2;
      t2 = eng_f32_to_bf16(xc);
      if (hist_trace) {
        const size_t tr_base =
            ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
              static_cast<size_t>(visit)) * 5u + static_cast<size_t>(r + 1)) * 3u * ch;
        hist_trace[tr_base + 0u * ch + static_cast<size_t>(c)] = t0;
        hist_trace[tr_base + 1u * ch + static_cast<size_t>(c)] = t1;
        hist_trace[tr_base + 2u * ch + static_cast<size_t>(c)] = t2;
      }
    }
    hist_live[h_base + 0u * ch + static_cast<size_t>(c)] = t0;
    hist_live[h_base + 1u * ch + static_cast<size_t>(c)] = t1;
    hist_live[h_base + 2u * ch + static_cast<size_t>(c)] = t2;
  }
}

// Fused Decode/Verify MoE weighted_reduce + post_ffn_conv + residual (+ trace).
// Grid: (ceil(D / 256), n_spans, 1), Block: 256.
template <bool kBf16Slot>
__global__ void __launch_bounds__(256) k_engine_moe_reduce_sconv_decode(
    const void* __restrict__ slot_out_ptr,
    const float* __restrict__ topk_weights,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    uint16_t* __restrict__ hist_live,
    uint16_t* __restrict__ hist_trace,
    int32_t n_visits,
    int32_t visit,
    int32_t D,
    int32_t top_k) {
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (sp_idx >= n_spans || c >= D) return;

  const auto sp = spans[sp_idx];
  const size_t ch = static_cast<size_t>(D);
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;
  uint16_t t0 = hist_live[h_base + 0u * ch + static_cast<size_t>(c)];
  uint16_t t1 = hist_live[h_base + 1u * ch + static_cast<size_t>(c)];
  uint16_t t2 = hist_live[h_base + 2u * ch + static_cast<size_t>(c)];
  if (hist_trace) {
    const size_t tr0 =
        ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
          static_cast<size_t>(visit)) * 5u + 0u) * 3u * ch;
    hist_trace[tr0 + 0u * ch + static_cast<size_t>(c)] = t0;
    hist_trace[tr0 + 1u * ch + static_cast<size_t>(c)] = t1;
    hist_trace[tr0 + 2u * ch + static_cast<size_t>(c)] = t2;
  }

  const float4 bw = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c) * 4u);
  const float inv_norm = 0.4472135955f;
  const float* slot_f32 = static_cast<const float*>(slot_out_ptr);
  const uint16_t* slot_bf16 = static_cast<const uint16_t*>(slot_out_ptr);

  for (int32_t r = 0; r < sp.n_rows; ++r) {
    const int32_t row = sp.row_offset + r;
    float xc = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
      const int32_t slot = row * top_k + k;
      const size_t off = static_cast<size_t>(slot) * ch + static_cast<size_t>(c);
      const float sv = kBf16Slot ? eng_bf16_to_f32(slot_bf16[off]) : slot_f32[off];
      xc = fmaf(topk_weights[slot], sv, xc);
    }
    const float conv = bw.x * eng_bf16_to_f32(t0) + bw.y * eng_bf16_to_f32(t1) +
                       bw.z * eng_bf16_to_f32(t2) + bw.w * xc + xc;
    const size_t row_off = static_cast<size_t>(row) * ch + static_cast<size_t>(c);
    y_out[row_off] += conv * inv_norm;
    t0 = t1;
    t1 = t2;
    t2 = eng_f32_to_bf16(xc);
    if (hist_trace) {
      const size_t tr_base =
          ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
            static_cast<size_t>(visit)) * 5u + static_cast<size_t>(r + 1)) * 3u * ch;
      hist_trace[tr_base + 0u * ch + static_cast<size_t>(c)] = t0;
      hist_trace[tr_base + 1u * ch + static_cast<size_t>(c)] = t1;
      hist_trace[tr_base + 2u * ch + static_cast<size_t>(c)] = t2;
    }
  }
  hist_live[h_base + 0u * ch + static_cast<size_t>(c)] = t0;
  hist_live[h_base + 1u * ch + static_cast<size_t>(c)] = t1;
  hist_live[h_base + 2u * ch + static_cast<size_t>(c)] = t2;
}

// 4-channel vectorized Prefill ShortConv4 (float4 loads/stores, zero dyn_w).
// Grid: (ceil((channels/4)/256), ceil(max_pf_rows/rows_per_wg), n_spans), Block: 256.
__global__ void __launch_bounds__(256) k_engine_shortconv4_prefill_v4_f32(
    const float* __restrict__ x_in,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const uint16_t* __restrict__ hist_in,
    int32_t n_visits,
    int32_t visit,
    int32_t channels,
    bool add_to_out,
    int32_t rows_per_wg) {
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t r0 = static_cast<int32_t>(blockIdx.y) * rows_per_wg;
  const int32_t c4 = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t ch4 = channels >> 2;
  if (sp_idx >= n_spans || c4 >= ch4) return;
  const auto sp = spans[sp_idx];
  if (r0 >= sp.n_rows) return;

  const size_t ch = static_cast<size_t>(channels);
  const int32_t c0 = c4 << 2;
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;
  auto tap_val = [&](int32_t rel) -> float4 {
    if (rel < 0) {
      const uint2 u = *reinterpret_cast<const uint2*>(
          hist_in + h_base + static_cast<size_t>(rel + 3) * ch + static_cast<size_t>(c0));
      return make_float4(
          eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu)),
          eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u)),
          eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu)),
          eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u)));
    }
    return *reinterpret_cast<const float4*>(
        x_in + static_cast<size_t>(sp.row_offset + rel) * ch + static_cast<size_t>(c0));
  };

  float4 x0 = tap_val(r0 - 3);
  float4 x1 = tap_val(r0 - 2);
  float4 x2 = tap_val(r0 - 1);
  const float4 bw0 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0) * 4u);
  const float4 bw1 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 1) * 4u);
  const float4 bw2 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 2) * 4u);
  const float4 bw3 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 3) * 4u);
  const float inv_norm = 0.4472135955f;
  const int32_t r_end = (r0 + rows_per_wg < sp.n_rows) ? (r0 + rows_per_wg) : sp.n_rows;

  for (int32_t r = r0; r < r_end; ++r) {
    const size_t dst_off = static_cast<size_t>(sp.row_offset + r) * ch + static_cast<size_t>(c0);
    const float4 x3 = *reinterpret_cast<const float4*>(x_in + dst_off);
    const float v0 = (bw0.x * x0.x + bw0.y * x1.x + bw0.z * x2.x + bw0.w * x3.x + x3.x) * inv_norm;
    const float v1 = (bw1.x * x0.y + bw1.y * x1.y + bw1.z * x2.y + bw1.w * x3.y + x3.y) * inv_norm;
    const float v2 = (bw2.x * x0.z + bw2.y * x1.z + bw2.z * x2.z + bw2.w * x3.z + x3.z) * inv_norm;
    const float v3 = (bw3.x * x0.w + bw3.y * x1.w + bw3.z * x2.w + bw3.w * x3.w + x3.w) * inv_norm;
    if (add_to_out) {
      const float4 cur = *reinterpret_cast<const float4*>(y_out + dst_off);
      *reinterpret_cast<float4*>(y_out + dst_off) =
          make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
    } else {
      *reinterpret_cast<float4*>(y_out + dst_off) = make_float4(v0, v1, v2, v3);
    }
    x0 = x1;
    x1 = x2;
    x2 = x3;
  }
}

template <int32_t kBm, bool kBf16In>
__device__ __forceinline__ void eng_msggate_qkv_shared_cur_impl(
    MsgGateQkvSlabs slabs,
    int32_t M,
    int32_t D,
    int32_t rank,
    float eps) {
  using bf16_vec16_t = kps::keel::gpu_compat::bf16_vec16_t;
  using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;

  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 64;
  constexpr int32_t kWmTiles = kBm / 32;
  constexpr int32_t kXChunks = kBm / 32;
  if (rank != 64) return;

  __shared__ union {
    struct {
      alignas(16) uint16_t sX[kBm][kBk];
      alignas(16) uint16_t sW[3][kBn][kBk];
    } gemm;
    struct {
      alignas(16) uint16_t pad_x[kBm][kBk];
      alignas(16) float sInvH[kBm];
    } epi;
  } sm;

  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * (kBm / 2);
  const int32_t wn = (wave & 3) * 16;   // 0, 16, 32, 48
  const int32_t row_in_16 = lane & 15;
  const int32_t ld_r0 = tid >> 3;       // 0..31
  const int32_t ld_c = (tid & 7) << 3;  // 0..56 step 8
  const int32_t swz0 = ld_c ^ ((ld_r0 & 7) << 3);
  const int32_t row_swz = (row_in_16 & 7) << 3;
  const size_t w_stride = static_cast<size_t>(2 * D);

  auto pack8 = [](const float4& v0, const float4& v1) __attribute__((always_inline)) -> uint4 {
    return make_uint4(
        static_cast<uint32_t>(eng_f32_to_bf16(v0.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.y)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v0.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.w)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v1.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.y)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v1.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.w)) << 16u));
  };
  auto ld16_2x8 = [](const uint16_t* p0, const uint16_t* p1) __attribute__((always_inline)) -> bf16_vec16_t {
    const uint4 a = *reinterpret_cast<const uint4*>(p0);
    const uint4 b = *reinterpret_cast<const uint4*>(p1);
    uint32_t tmp[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    bf16_vec16_t v;
    __builtin_memcpy(&v, tmp, sizeof(v));
    return v;
  };
  auto acc_ss_bf16 = [](const uint4& u, float& ss_val) __attribute__((always_inline)) {
    const float f0 = eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
    const float f1 = eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
    const float f2 = eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
    const float f3 = eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
    const float f4 = eng_bf16_to_f32(static_cast<uint16_t>(u.z & 0xffffu));
    const float f5 = eng_bf16_to_f32(static_cast<uint16_t>(u.z >> 16u));
    const float f6 = eng_bf16_to_f32(static_cast<uint16_t>(u.w & 0xffffu));
    const float f7 = eng_bf16_to_f32(static_cast<uint16_t>(u.w >> 16u));
    ss_val = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, ss_val))));
    ss_val = fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, ss_val))));
  };

  f32_vec8_t acc_h[3][kWmTiles]{};
#pragma unroll
  for (int32_t si = 0; si < 3; ++si) {
#pragma unroll
    for (int32_t im = 0; im < kWmTiles; ++im) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc_h[si][im][i] = 0.0f;
    }
  }
  const float* h_cur = slabs.h_cur[0];
  const uint16_t* h_cur_bf16 = slabs.h_cur_bf16[0];
  float ss[kXChunks]{};
#pragma unroll
  for (int32_t p = 0; p < kXChunks; ++p) ss[p] = 0.0f;

  for (int32_t k0 = 0; k0 < D; k0 += kBk) {
    const bool k_ok = (k0 + ld_c + 8 <= D);
#pragma unroll
    for (int32_t p = 0; p < kXChunks; ++p) {
      const int32_t lr = ld_r0 + p * 32;
      const int32_t gm = tile_m + lr;
      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
      if (gm < M && k_ok) {
        if constexpr (kBf16In) {
          xv = *reinterpret_cast<const uint4*>(
              h_cur_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(D) + ld_c + k0);
          acc_ss_bf16(xv, ss[p]);
        } else if (h_cur_bf16) {
          xv = *reinterpret_cast<const uint4*>(
              h_cur_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(D) + ld_c + k0);
          acc_ss_bf16(xv, ss[p]);
        } else {
          const float4 a0 = *reinterpret_cast<const float4*>(
              h_cur + static_cast<size_t>(gm) * static_cast<size_t>(D) + ld_c + k0);
          const float4 a1 = *reinterpret_cast<const float4*>(
              h_cur + static_cast<size_t>(gm) * static_cast<size_t>(D) + ld_c + k0 + 4);
          ss[p] = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, ss[p]))));
          ss[p] = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, ss[p]))));
          xv = pack8(a0, a1);
        }
      }
      *reinterpret_cast<uint4*>(&sm.gemm.sX[lr][swz0]) = xv;
    }
#pragma unroll
    for (int32_t si = 0; si < 3; ++si) {
      const uint16_t* w_base = slabs.w_down[si];
      *reinterpret_cast<uint4*>(&sm.gemm.sW[si][ld_r0][swz0]) = k_ok
          ? *reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(ld_r0) * w_stride + ld_c + k0)
          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sm.gemm.sW[si][ld_r0 + 32][swz0]) = k_ok
          ? *reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(ld_r0 + 32) * w_stride + ld_c + k0)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    eng_lds_wg_barrier();
#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const int32_t ks0 = ks ^ row_swz;
      const int32_t ks1 = (ks + 8) ^ row_swz;
      bf16_vec16_t fa[kWmTiles];
#pragma unroll
      for (int32_t im = 0; im < kWmTiles; ++im) {
        fa[im] = ld16_2x8(
            &sm.gemm.sX[wm + im * 16 + row_in_16][ks0],
            &sm.gemm.sX[wm + im * 16 + row_in_16][ks1]);
      }
#pragma unroll
      for (int32_t si = 0; si < 3; ++si) {
        const bf16_vec16_t fb0 = ld16_2x8(
            &sm.gemm.sW[si][wn + row_in_16][ks0],
            &sm.gemm.sW[si][wn + row_in_16][ks1]);
#pragma unroll
        for (int32_t im = 0; im < kWmTiles; ++im) {
          acc_h[si][im] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa[im], fb0, acc_h[si][im]);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    eng_lds_wg_barrier();
  }
#pragma unroll
  for (int32_t p = 0; p < kXChunks; ++p) {
    ss[p] += __shfl_xor(ss[p], 1, 8);
    ss[p] += __shfl_xor(ss[p], 2, 8);
    ss[p] += __shfl_xor(ss[p], 4, 8);
    if ((tid & 7) == 0) {
      sm.epi.sInvH[ld_r0 + p * 32] = rsqrtf(ss[p] / static_cast<float>(D) + eps);
    }
  }
  eng_lds_wg_barrier();

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = wn + col;
#pragma unroll
  for (int32_t si = 0; si < 3; ++si) {
    float* z_out = slabs.z_out[si];
#pragma unroll
    for (int32_t im = 0; im < kWmTiles; ++im) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t lm = wm + im * 16 + i * 2 + half_off;
        const int32_t gm = tile_m + lm;
        if (gm < M) {
          z_out[static_cast<size_t>(gm) * 64u + gn] = acc_h[si][im][i] * sm.epi.sInvH[lm];
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256)
__attribute__((amdgpu_waves_per_eu(8, 8)))
k_engine_msggate_qkv_shared_cur_64_bf16_wmma(
    MsgGateQkvSlabs slabs, int32_t M, int32_t D, int32_t rank, float eps) {
  eng_msggate_qkv_shared_cur_impl<64, true>(slabs, M, D, rank, eps);
}

// Split Pass 1 & Pass 2 of SWA-shared 3-slab MessageGate Norm + Down-Proj (32x64, <= 96 VGPRs, 2 WGs/CU!).
// Pass 1: Read shared h_cur ONCE across Q, K, V -> writes z_out[0..2] = z_h * inv_h.
// Grid: (1, ceil(M/32), 1), Block: 256. Requires rank == 64, (D & 7) == 0.
__global__ void __launch_bounds__(256)
k_engine_msggate_qkv_shared_cur_wmma(
    MsgGateQkvSlabs slabs,
    int32_t M,
    int32_t D,
    int32_t rank,
    float eps) {
  eng_msggate_qkv_shared_cur_impl<32, false>(slabs, M, D, rank, eps);
}

// Pass 2: Read h_msg[si] across Q, K, V in parallel and add z_m * inv_m to z_out[si]!
// Grid: (3 * ceil(rank/64), ceil(M/64), 1), Block: 128 (16 KB LDS -> 4 WG/CU = 8 waves/SIMD).
__global__ void __launch_bounds__(128)
__attribute__((amdgpu_waves_per_eu(8, 16)))
k_engine_msggate_qkv_msg_add_wmma(
    MsgGateQkvSlabs slabs,
    int32_t M,
    int32_t D,
    int32_t rank,
    float eps) {
  using bf16_vec16_t = kps::keel::gpu_compat::bf16_vec16_t;
  using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;

  constexpr int32_t kBm = 64;
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 64;

  const int32_t n_tiles = (rank + kBn - 1) / kBn;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t si = bx / n_tiles;
  if (si >= 3) return;
  const int32_t tile_n = (bx - si * n_tiles) * kBn;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;

  __shared__ union {
    struct {
      alignas(16) uint16_t sX[kBm][kBk];
      alignas(16) uint16_t sW[kBn][kBk];
    } gemm;
    float sInvM[kBm];
  } sm;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;
  const int32_t row_in_16 = lane & 15;
  const int32_t ld_r0 = tid >> 3;        // 0..15
  const int32_t ld_c = (tid & 7) << 3;   // 0..56 step 8
  const int32_t swz0 = ld_c ^ ((ld_r0 & 7) << 3);
  const int32_t row_swz = (row_in_16 & 7) << 3;
  const size_t w_stride = static_cast<size_t>(2 * D);

  auto pack8 = [](const float4& v0, const float4& v1) __attribute__((always_inline)) -> uint4 {
    return make_uint4(
        static_cast<uint32_t>(eng_f32_to_bf16(v0.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.y)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v0.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v0.w)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v1.x)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.y)) << 16u),
        static_cast<uint32_t>(eng_f32_to_bf16(v1.z)) | (static_cast<uint32_t>(eng_f32_to_bf16(v1.w)) << 16u));
  };
  auto ld16_2x8 = [](const uint16_t* p0, const uint16_t* p1) __attribute__((always_inline)) -> bf16_vec16_t {
    const uint4 a = *reinterpret_cast<const uint4*>(p0);
    const uint4 b = *reinterpret_cast<const uint4*>(p1);
    uint32_t tmp[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    bf16_vec16_t v;
    __builtin_memcpy(&v, tmp, sizeof(v));
    return v;
  };
  auto acc_ss_bf16 = [](const uint4& u, float& ss) __attribute__((always_inline)) {
    const float f0 = eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu));
    const float f1 = eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u));
    const float f2 = eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu));
    const float f3 = eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u));
    const float f4 = eng_bf16_to_f32(static_cast<uint16_t>(u.z & 0xffffu));
    const float f5 = eng_bf16_to_f32(static_cast<uint16_t>(u.z >> 16u));
    const float f6 = eng_bf16_to_f32(static_cast<uint16_t>(u.w & 0xffffu));
    const float f7 = eng_bf16_to_f32(static_cast<uint16_t>(u.w >> 16u));
    ss = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, ss))));
    ss = fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, ss))));
  };

  f32_vec8_t acc_m[2][2]{};
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc_m[im][in][i] = 0.0f;
    }
  }
  const float* __restrict__ h_msg = slabs.h_msg[si];
  const uint16_t* __restrict__ h_msg_bf16 = slabs.h_msg_bf16[si];
  const uint16_t* __restrict__ w_base = slabs.w_down[si];
  float ms0 = 0.0f;
  float ms1 = 0.0f;
  float ms2 = 0.0f;
  float ms3 = 0.0f;

  auto run_k_tile = [&]() __attribute__((always_inline)) {
#pragma unroll 2
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const int32_t ks0 = ks ^ row_swz;
      const int32_t ks1 = (ks + 8) ^ row_swz;
      const bf16_vec16_t fa0 = ld16_2x8(&sm.gemm.sX[wm + row_in_16][ks0], &sm.gemm.sX[wm + row_in_16][ks1]);
      const bf16_vec16_t fa1 = ld16_2x8(&sm.gemm.sX[wm + 16 + row_in_16][ks0], &sm.gemm.sX[wm + 16 + row_in_16][ks1]);
      const bf16_vec16_t fb0 = ld16_2x8(&sm.gemm.sW[wn + row_in_16][ks0], &sm.gemm.sW[wn + row_in_16][ks1]);
      const bf16_vec16_t fb1 = ld16_2x8(&sm.gemm.sW[wn + 16 + row_in_16][ks0], &sm.gemm.sW[wn + 16 + row_in_16][ks1]);
      acc_m[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb0, acc_m[0][0]);
      acc_m[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb1, acc_m[0][1]);
      acc_m[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb0, acc_m[1][0]);
      acc_m[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb1, acc_m[1][1]);
      __builtin_amdgcn_sched_barrier(0);
    }
  };

  if (h_msg_bf16 && tile_m + kBm <= M && tile_n + kBn <= rank && (D & 63) == 0 && D >= kBk) {
    const size_t step16_x = static_cast<size_t>(16) * static_cast<size_t>(D);
    const size_t step32_x = step16_x * 2u;
    const size_t step48_x = step16_x * 3u;
    const size_t step16_w = static_cast<size_t>(16) * w_stride;
    const size_t step32_w = step16_w * 2u;
    const size_t step48_w = step16_w * 3u;
    const uint16_t* x_p = h_msg_bf16 + static_cast<size_t>(tile_m + ld_r0) * static_cast<size_t>(D) + ld_c;
    const uint16_t* w_p = w_base + static_cast<size_t>(tile_n + ld_r0) * w_stride + static_cast<size_t>(D) + ld_c;
    for (int32_t k0 = 0; k0 < D; k0 += kBk) {
      {
        const uint4 x0 = *reinterpret_cast<const uint4*>(x_p + k0);
        const uint4 x1 = *reinterpret_cast<const uint4*>(x_p + step16_x + k0);
        *reinterpret_cast<uint4*>(&sm.gemm.sX[ld_r0][swz0]) = x0;
        *reinterpret_cast<uint4*>(&sm.gemm.sX[ld_r0 + 16][swz0]) = x1;
        acc_ss_bf16(x0, ms0);
        acc_ss_bf16(x1, ms1);
      }
      {
        const uint4 x2 = *reinterpret_cast<const uint4*>(x_p + step32_x + k0);
        const uint4 x3 = *reinterpret_cast<const uint4*>(x_p + step48_x + k0);
        *reinterpret_cast<uint4*>(&sm.gemm.sX[ld_r0 + 32][swz0]) = x2;
        *reinterpret_cast<uint4*>(&sm.gemm.sX[ld_r0 + 48][swz0]) = x3;
        acc_ss_bf16(x2, ms2);
        acc_ss_bf16(x3, ms3);
      }
      *reinterpret_cast<uint4*>(&sm.gemm.sW[ld_r0][swz0]) = *reinterpret_cast<const uint4*>(w_p + k0);
      *reinterpret_cast<uint4*>(&sm.gemm.sW[ld_r0 + 16][swz0]) = *reinterpret_cast<const uint4*>(w_p + step16_w + k0);
      *reinterpret_cast<uint4*>(&sm.gemm.sW[ld_r0 + 32][swz0]) = *reinterpret_cast<const uint4*>(w_p + step32_w + k0);
      *reinterpret_cast<uint4*>(&sm.gemm.sW[ld_r0 + 48][swz0]) = *reinterpret_cast<const uint4*>(w_p + step48_w + k0);
      eng_lds_wg_barrier();
      run_k_tile();
      eng_lds_wg_barrier();
    }
  } else {
    for (int32_t k0 = 0; k0 < D; k0 += kBk) {
      const bool k_ok = (k0 + ld_c + 8 <= D);
#pragma unroll
      for (int32_t p = 0; p < 4; ++p) {
        const int32_t lr = ld_r0 + p * 16;
        const int32_t gm = tile_m + lr;
        const int32_t gn = tile_n + lr;
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (gm < M && k_ok) {
          if (h_msg_bf16) {
            xv = *reinterpret_cast<const uint4*>(
                h_msg_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(D) + ld_c + k0);
            if (p == 0) acc_ss_bf16(xv, ms0);
            else if (p == 1) acc_ss_bf16(xv, ms1);
            else if (p == 2) acc_ss_bf16(xv, ms2);
            else acc_ss_bf16(xv, ms3);
          } else {
            const float4 a0 = *reinterpret_cast<const float4*>(
                h_msg + static_cast<size_t>(gm) * static_cast<size_t>(D) + ld_c + k0);
            const float4 a1 = *reinterpret_cast<const float4*>(
                h_msg + static_cast<size_t>(gm) * static_cast<size_t>(D) + ld_c + k0 + 4);
            const float s =
                fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w,
                fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, a1.w * a1.w)))))));
            if (p == 0) ms0 += s;
            else if (p == 1) ms1 += s;
            else if (p == 2) ms2 += s;
            else ms3 += s;
            xv = pack8(a0, a1);
          }
        }
        *reinterpret_cast<uint4*>(&sm.gemm.sX[lr][swz0]) = xv;
        *reinterpret_cast<uint4*>(&sm.gemm.sW[lr][swz0]) = (gn < rank && k_ok)
            ? *reinterpret_cast<const uint4*>(
                  w_base + static_cast<size_t>(gn) * w_stride + static_cast<size_t>(D) + ld_c + k0)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      eng_lds_wg_barrier();
      run_k_tile();
      eng_lds_wg_barrier();
    }
  }
  ms0 += __shfl_xor(ms0, 1, 8);
  ms0 += __shfl_xor(ms0, 2, 8);
  ms0 += __shfl_xor(ms0, 4, 8);
  ms1 += __shfl_xor(ms1, 1, 8);
  ms1 += __shfl_xor(ms1, 2, 8);
  ms1 += __shfl_xor(ms1, 4, 8);
  ms2 += __shfl_xor(ms2, 1, 8);
  ms2 += __shfl_xor(ms2, 2, 8);
  ms2 += __shfl_xor(ms2, 4, 8);
  ms3 += __shfl_xor(ms3, 1, 8);
  ms3 += __shfl_xor(ms3, 2, 8);
  ms3 += __shfl_xor(ms3, 4, 8);
  if ((tid & 7) == 0) {
    const float inv_d = 1.0f / static_cast<float>(D);
    sm.sInvM[ld_r0] = rsqrtf(ms0 * inv_d + eps);
    sm.sInvM[ld_r0 + 16] = rsqrtf(ms1 * inv_d + eps);
    sm.sInvM[ld_r0 + 32] = rsqrtf(ms2 * inv_d + eps);
    sm.sInvM[ld_r0 + 48] = rsqrtf(ms3 * inv_d + eps);
  }
  eng_lds_wg_barrier();

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  float* z_out = slabs.z_out[si];
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < rank) {
#pragma unroll
      for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t lm = wm + im * 16 + i * 2 + half_off;
          const int32_t gm = tile_m + lm;
          if (gm < M) {
            z_out[static_cast<size_t>(gm) * static_cast<size_t>(rank) + gn] +=
                acc_m[im][in][i] * sm.sInvM[lm];
          }
        }
      }
    }
  }
}

// Fused Prefill w_o 128x128 BF16 WMMA (kBk=64 swz8 + lds_wg_barrier + L2 super-tiled) + post_attn_conv + residual (float4 epilogue).
// Eliminates 95%+ of d_o_proj DRAM roundtrip; keeps W_bf16 strips pinned in L2 across all m_tiles!
// Grid: (n_m_tiles * min(10, n_n_tiles), ceil(n_n_tiles / 10), 1), Block: 256.
__global__ void __launch_bounds__(256, 2) k_engine_w_o_sconv_prefill(
    const uint16_t* __restrict__ W_bf16,   // [D, q_dim]
    const uint16_t* __restrict__ X_bf16,   // [M, q_dim]
    float* __restrict__ y_out,             // [M, D] (d_hidden)
    float* __restrict__ o_proj_boundary,   // [M, D] (d_o_proj, boundary rows only)
    const float* __restrict__ weight_c4,   // [D, 4]
    int32_t M,
    int32_t D,
    int32_t K,                             // q_dim
    bool add_to_out) {
  using bf16_vec16_t = kps::keel::gpu_compat::bf16_vec16_t;
  using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;

  constexpr int32_t kBm = 128;
  constexpr int32_t kBn = 128;
  constexpr int32_t kBk = 64;
  constexpr int32_t kGroupN = 10;

  const int32_t n_m_tiles = (M + kBm - 1) / kBm;
  const int32_t n_n_tiles = (D + kBn - 1) / kBn;
  const int32_t gn_start = static_cast<int32_t>(blockIdx.y) * kGroupN;
  const int32_t gn_rem = n_n_tiles - gn_start;
  const int32_t gn_len = (gn_rem < kGroupN) ? gn_rem : kGroupN;
  const int32_t lin = static_cast<int32_t>(blockIdx.x);
  if (gn_len <= 0 || lin >= n_m_tiles * gn_len) return;
  const int32_t m_tile = lin / gn_len;
  const int32_t n_tile = gn_start + (lin - m_tile * gn_len);
  const int32_t tile_m = m_tile * kBm;
  const int32_t tile_n = n_tile * kBn;

  __shared__ union {
    struct {
      alignas(16) uint16_t sX[kBm][kBk];
      alignas(16) uint16_t sW[kBn][kBk];
    } gemm;
    struct {
      alignas(16) float sY[32][128 + 4];
      alignas(16) float sOv[2][3][128 + 4];
    } epi;
  } sm;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn_idx = (wave & 3);
  const int32_t row_in_16 = lane & 15;
  const int32_t ld_r0 = tid >> 3;        // 0..31
  const int32_t ld_c = (tid & 7) << 3;   // 0..56 step 8
  const int32_t swz0 = ld_c ^ ((ld_r0 & 7) << 3);
  const int32_t row_swz = (row_in_16 & 7) << 3;

  f32_vec8_t acc[4][2]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  auto ld16_2x8 = [](const uint16_t* p0, const uint16_t* p1) __attribute__((always_inline)) -> bf16_vec16_t {
    const uint4 a = *reinterpret_cast<const uint4*>(p0);
    const uint4 b = *reinterpret_cast<const uint4*>(p1);
    uint32_t tmp[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    bf16_vec16_t v;
    __builtin_memcpy(&v, tmp, sizeof(v));
    return v;
  };
  auto run_k_tile = [&]() __attribute__((always_inline)) {
    const int32_t wn_base = wn_idx * 32;
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const auto fb0 = kps::keel::gpu_compat::ld_ampere_b_swiz64(sm.gemm.sW, wn_base, ks, lane);
      const auto fb1 = kps::keel::gpu_compat::ld_ampere_b_swiz64(sm.gemm.sW, wn_base + 16, ks, lane);
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        const auto fa = kps::keel::gpu_compat::ld_ampere_a_swiz64(sm.gemm.sX, wm + im * 16, ks, lane);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb0, acc[im][0]);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb1, acc[im][1]);
      }
    }
#else
#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const int32_t ks0 = ks ^ row_swz;
      const int32_t ks1 = (ks + 8) ^ row_swz;
      const bf16_vec16_t fb0 = ld16_2x8(&sm.gemm.sW[wn_base + row_in_16][ks0], &sm.gemm.sW[wn_base + row_in_16][ks1]);
      const bf16_vec16_t fb1 = ld16_2x8(&sm.gemm.sW[wn_base + 16 + row_in_16][ks0], &sm.gemm.sW[wn_base + 16 + row_in_16][ks1]);
#pragma unroll
      for (int32_t im = 0; im < 4; im += 2) {
        const bf16_vec16_t fa0 = ld16_2x8(&sm.gemm.sX[wm + im * 16 + row_in_16][ks0], &sm.gemm.sX[wm + im * 16 + row_in_16][ks1]);
        const bf16_vec16_t fa1 = ld16_2x8(&sm.gemm.sX[wm + (im + 1) * 16 + row_in_16][ks0], &sm.gemm.sX[wm + (im + 1) * 16 + row_in_16][ks1]);
        acc[im][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb0, acc[im][0]);
        acc[im][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb1, acc[im][1]);
        acc[im + 1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb0, acc[im + 1][0]);
        acc[im + 1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb1, acc[im + 1][1]);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
#endif
  };

  if (tile_m + kBm <= M && tile_n + kBn <= D && (K & 63) == 0 && K >= kBk) {
    const size_t step32 = static_cast<size_t>(32) * static_cast<size_t>(K);
    const size_t step64 = step32 * 2u;
    const size_t step96 = step32 * 3u;
    const uint16_t* x_p = X_bf16 + static_cast<size_t>(tile_m + ld_r0) * static_cast<size_t>(K) + ld_c;
    const uint16_t* w_p = W_bf16 + static_cast<size_t>(tile_n + ld_r0) * static_cast<size_t>(K) + ld_c;
    uint4 px0 = *reinterpret_cast<const uint4*>(x_p);
    uint4 px1 = *reinterpret_cast<const uint4*>(x_p + step32);
    uint4 px2 = *reinterpret_cast<const uint4*>(x_p + step64);
    uint4 px3 = *reinterpret_cast<const uint4*>(x_p + step96);
    uint4 pw0 = *reinterpret_cast<const uint4*>(w_p);
    uint4 pw1 = *reinterpret_cast<const uint4*>(w_p + step32);
    uint4 pw2 = *reinterpret_cast<const uint4*>(w_p + step64);
    uint4 pw3 = *reinterpret_cast<const uint4*>(w_p + step96);

    for (int32_t k0 = kBk; k0 < K; k0 += kBk) {
      *reinterpret_cast<uint4*>(&sm.gemm.sX[ld_r0][swz0]) = px0;
      *reinterpret_cast<uint4*>(&sm.gemm.sX[ld_r0 + 32][swz0]) = px1;
      *reinterpret_cast<uint4*>(&sm.gemm.sX[ld_r0 + 64][swz0]) = px2;
      *reinterpret_cast<uint4*>(&sm.gemm.sX[ld_r0 + 96][swz0]) = px3;
      *reinterpret_cast<uint4*>(&sm.gemm.sW[ld_r0][swz0]) = pw0;
      *reinterpret_cast<uint4*>(&sm.gemm.sW[ld_r0 + 32][swz0]) = pw1;
      *reinterpret_cast<uint4*>(&sm.gemm.sW[ld_r0 + 64][swz0]) = pw2;
      *reinterpret_cast<uint4*>(&sm.gemm.sW[ld_r0 + 96][swz0]) = pw3;
      eng_lds_wg_barrier();

      x_p += kBk;
      w_p += kBk;
      px0 = *reinterpret_cast<const uint4*>(x_p);
      px1 = *reinterpret_cast<const uint4*>(x_p + step32);
      px2 = *reinterpret_cast<const uint4*>(x_p + step64);
      px3 = *reinterpret_cast<const uint4*>(x_p + step96);
      pw0 = *reinterpret_cast<const uint4*>(w_p);
      pw1 = *reinterpret_cast<const uint4*>(w_p + step32);
      pw2 = *reinterpret_cast<const uint4*>(w_p + step64);
      pw3 = *reinterpret_cast<const uint4*>(w_p + step96);

      run_k_tile();
      eng_lds_wg_barrier();
    }

    *reinterpret_cast<uint4*>(&sm.gemm.sX[ld_r0][swz0]) = px0;
    *reinterpret_cast<uint4*>(&sm.gemm.sX[ld_r0 + 32][swz0]) = px1;
    *reinterpret_cast<uint4*>(&sm.gemm.sX[ld_r0 + 64][swz0]) = px2;
    *reinterpret_cast<uint4*>(&sm.gemm.sX[ld_r0 + 96][swz0]) = px3;
    *reinterpret_cast<uint4*>(&sm.gemm.sW[ld_r0][swz0]) = pw0;
    *reinterpret_cast<uint4*>(&sm.gemm.sW[ld_r0 + 32][swz0]) = pw1;
    *reinterpret_cast<uint4*>(&sm.gemm.sW[ld_r0 + 64][swz0]) = pw2;
    *reinterpret_cast<uint4*>(&sm.gemm.sW[ld_r0 + 96][swz0]) = pw3;
    eng_lds_wg_barrier();
    run_k_tile();
    eng_lds_wg_barrier();
  } else {
    for (int32_t k0 = 0; k0 < K; k0 += kBk) {
      const bool k_ok = (k0 + ld_c + 8 <= K);
#pragma unroll
      for (int32_t p = 0; p < 4; ++p) {
        const int32_t lr = ld_r0 + p * 32;
        const int32_t gm = tile_m + lr;
        const int32_t gn = tile_n + lr;
        *reinterpret_cast<uint4*>(&sm.gemm.sX[lr][swz0]) =
            (gm < M && k_ok) ? *reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(K) + k0 + ld_c)
                             : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sm.gemm.sW[lr][swz0]) =
            (gn < D && k_ok) ? *reinterpret_cast<const uint4*>(W_bf16 + static_cast<size_t>(gn) * static_cast<size_t>(K) + k0 + ld_c)
                             : make_uint4(0u, 0u, 0u, 0u);
      }
      eng_lds_wg_barrier();
      run_k_tile();
      eng_lds_wg_barrier();
    }
  }

  const int32_t col16 = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t epi_c4 = (tid & 31) << 2;
  const int32_t epi_grp = tid >> 5;
  const int32_t gn4 = tile_n + epi_c4;
  const bool gn4_ok = (gn4 + 3 < D);
  const int32_t tile_rows = (M - tile_m < 128) ? (M - tile_m) : 128;
  const float inv_norm = 0.4472135955f;
  const size_t ch = static_cast<size_t>(D);

  float4 bw0{}, bw1{}, bw2{}, bw3{};
  if (gn4_ok) {
    bw0 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(gn4) * 4u);
    bw1 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(gn4 + 1) * 4u);
    bw2 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(gn4 + 2) * 4u);
    bw3 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(gn4 + 3) * 4u);
  }

#pragma unroll
  for (int32_t m_chunk = 0; m_chunk < 4; ++m_chunk) {
    const int32_t chunk_m0 = m_chunk * 32;
    if (chunk_m0 < tile_rows) {
      const int32_t chunk_rows = (tile_rows - chunk_m0 < 32) ? (tile_rows - chunk_m0) : 32;
      const bool writer = (m_chunk < 2) ? (wm == 0) : (wm != 0);
      if (writer) {
        const int32_t im_base = (m_chunk & 1) * 2;
        const int32_t wn_base = wn_idx * 32;
#pragma unroll
        for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
          for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
#if defined(__CUDACC__)
              const int32_t lr = im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
              const int32_t lc = wn_base + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
#else
              const int32_t lr = im * 16 + i * 2 + half_off;
              const int32_t lc = wn_base + in * 16 + col16;
#endif
              sm.epi.sY[lr][lc] = acc[im_base + im][in][i];
            }
          }
        }
      }
      eng_lds_wg_barrier();

      const int32_t r_start = epi_grp * 4;
      const int32_t r_end = (r_start + 4 < chunk_rows) ? (r_start + 4) : chunk_rows;
      if (r_start < r_end) {
        if (gn4_ok) {
          auto emit_row4 = [&](int32_t tile_r, const float4& x0, const float4& x1,
                               const float4& x2, const float4& x3) __attribute__((always_inline)) {
            const float v0 = (bw0.x * x0.x + bw0.y * x1.x + bw0.z * x2.x + bw0.w * x3.x + x3.x) * inv_norm;
            const float v1 = (bw1.x * x0.y + bw1.y * x1.y + bw1.z * x2.y + bw1.w * x3.y + x3.y) * inv_norm;
            const float v2 = (bw2.x * x0.z + bw2.y * x1.z + bw2.z * x2.z + bw2.w * x3.z + x3.z) * inv_norm;
            const float v3 = (bw3.x * x0.w + bw3.y * x1.w + bw3.z * x2.w + bw3.w * x3.w + x3.w) * inv_norm;
            const size_t dst = static_cast<size_t>(tile_m + tile_r) * ch + static_cast<size_t>(gn4);
            if (add_to_out) {
              const float4 cur = *reinterpret_cast<const float4*>(y_out + dst);
              *reinterpret_cast<float4*>(y_out + dst) =
                  make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
            } else {
              *reinterpret_cast<float4*>(y_out + dst) = make_float4(v0, v1, v2, v3);
            }
            if (tile_r >= tile_rows - 3) {
              *reinterpret_cast<float4*>(o_proj_boundary + dst) = x3;
            }
          };
          if (m_chunk == 0 && epi_grp == 0) {
            const int32_t b_end = (r_end < 3) ? r_end : 3;
            for (int32_t r = 0; r < b_end; ++r) {
              *reinterpret_cast<float4*>(o_proj_boundary + static_cast<size_t>(tile_m + r) * ch + gn4) =
                  *reinterpret_cast<const float4*>(&sm.epi.sY[r][epi_c4]);
            }
            if (r_end == 4) {
              const float4 x0 = *reinterpret_cast<const float4*>(&sm.epi.sY[0][epi_c4]);
              const float4 x1 = *reinterpret_cast<const float4*>(&sm.epi.sY[1][epi_c4]);
              const float4 x2 = *reinterpret_cast<const float4*>(&sm.epi.sY[2][epi_c4]);
              const float4 x3 = *reinterpret_cast<const float4*>(&sm.epi.sY[3][epi_c4]);
              emit_row4(3, x0, x1, x2, x3);
            }
          } else {
            float4 x0, x1, x2;
            if (epi_grp == 0) {
              const int32_t prev = (m_chunk - 1) & 1;
              x0 = *reinterpret_cast<const float4*>(&sm.epi.sOv[prev][0][epi_c4]);
              x1 = *reinterpret_cast<const float4*>(&sm.epi.sOv[prev][1][epi_c4]);
              x2 = *reinterpret_cast<const float4*>(&sm.epi.sOv[prev][2][epi_c4]);
            } else {
              x0 = *reinterpret_cast<const float4*>(&sm.epi.sY[r_start - 3][epi_c4]);
              x1 = *reinterpret_cast<const float4*>(&sm.epi.sY[r_start - 2][epi_c4]);
              x2 = *reinterpret_cast<const float4*>(&sm.epi.sY[r_start - 1][epi_c4]);
            }
            for (int32_t r = r_start; r < r_end; ++r) {
              const float4 x3 = *reinterpret_cast<const float4*>(&sm.epi.sY[r][epi_c4]);
              emit_row4(chunk_m0 + r, x0, x1, x2, x3);
              x0 = x1;
              x1 = x2;
              x2 = x3;
            }
          }
        } else {
          for (int32_t dc = 0; dc < 4; ++dc) {
            const int32_t gn = gn4 + dc;
            if (gn >= D) break;
            const float4 bw = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(gn) * 4u);
            if (m_chunk == 0 && epi_grp == 0) {
              const int32_t b_end = (r_end < 3) ? r_end : 3;
              for (int32_t r = 0; r < b_end; ++r) {
                o_proj_boundary[static_cast<size_t>(tile_m + r) * ch + gn] = sm.epi.sY[r][epi_c4 + dc];
              }
              if (r_end == 4) {
                const float x0 = sm.epi.sY[0][epi_c4 + dc];
                const float x1 = sm.epi.sY[1][epi_c4 + dc];
                const float x2 = sm.epi.sY[2][epi_c4 + dc];
                const float x3 = sm.epi.sY[3][epi_c4 + dc];
                const float val = (bw.x * x0 + bw.y * x1 + bw.z * x2 + bw.w * x3 + x3) * inv_norm;
                const size_t dst = static_cast<size_t>(tile_m + 3) * ch + gn;
                if (add_to_out) y_out[dst] += val;
                else y_out[dst] = val;
                if (3 >= tile_rows - 3) o_proj_boundary[dst] = x3;
              }
            } else {
              const int32_t prev = (m_chunk - 1) & 1;
              float x0 = (epi_grp == 0) ? sm.epi.sOv[prev][0][epi_c4 + dc] : sm.epi.sY[r_start - 3][epi_c4 + dc];
              float x1 = (epi_grp == 0) ? sm.epi.sOv[prev][1][epi_c4 + dc] : sm.epi.sY[r_start - 2][epi_c4 + dc];
              float x2 = (epi_grp == 0) ? sm.epi.sOv[prev][2][epi_c4 + dc] : sm.epi.sY[r_start - 1][epi_c4 + dc];
              for (int32_t r = r_start; r < r_end; ++r) {
                const float x3 = sm.epi.sY[r][epi_c4 + dc];
                const float val = (bw.x * x0 + bw.y * x1 + bw.z * x2 + bw.w * x3 + x3) * inv_norm;
                const size_t dst = static_cast<size_t>(tile_m + chunk_m0 + r) * ch + gn;
                if (add_to_out) y_out[dst] += val;
                else y_out[dst] = val;
                if (chunk_m0 + r >= tile_rows - 3) o_proj_boundary[dst] = x3;
                x0 = x1;
                x1 = x2;
                x2 = x3;
              }
            }
          }
        }
      }
      if (m_chunk < 3 && chunk_m0 + 32 < tile_rows) {
        if (tid < 32) {
          const int32_t cur = m_chunk & 1;
          *reinterpret_cast<float4*>(&sm.epi.sOv[cur][0][epi_c4]) =
              *reinterpret_cast<const float4*>(&sm.epi.sY[29][epi_c4]);
          *reinterpret_cast<float4*>(&sm.epi.sOv[cur][1][epi_c4]) =
              *reinterpret_cast<const float4*>(&sm.epi.sY[30][epi_c4]);
          *reinterpret_cast<float4*>(&sm.epi.sOv[cur][2][epi_c4]) =
              *reinterpret_cast<const float4*>(&sm.epi.sY[31][epi_c4]);
        }
        eng_lds_wg_barrier();
      }
    }
  }
}

// Boundary fixup kernel for k_engine_w_o_sconv_prefill: computes only rows 0, 1, 2 of each 128-row tile!
// Supports multi-span 128-row-aligned prompts (e.g. M=6144 = 3x2048).
// Grid: (ceil(D/256), ceil(M/128), 1), Block: 256.
__global__ void __launch_bounds__(256) k_engine_w_o_sconv_boundary_f32(
    const float* __restrict__ o_proj_boundary,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const uint16_t* __restrict__ hist_live,
    int32_t n_visits,
    int32_t visit,
    int32_t M,
    int32_t D,
    bool add_to_out) {
  const int32_t m_tile = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (c >= D) return;
  const int32_t r0 = m_tile * 128;
  if (r0 >= M) return;

  int32_t slot = spans[0].slot;
  int32_t span_start = spans[0].row_offset;
  for (int32_t s = 0; s < n_spans; ++s) {
    if (r0 >= spans[s].row_offset && r0 < spans[s].row_offset + spans[s].n_rows) {
      slot = spans[s].slot;
      span_start = spans[s].row_offset;
      break;
    }
  }
  const size_t ch = static_cast<size_t>(D);
  const size_t h_base =
      (static_cast<size_t>(slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;
  auto tap_val = [&](int32_t row) -> float {
    if (row < span_start) {
      return eng_bf16_to_f32(hist_live[h_base + static_cast<size_t>(row - span_start + 3) * ch + c]);
    }
    return o_proj_boundary[static_cast<size_t>(row) * ch + c];
  };
  float x0 = tap_val(r0 - 3);
  float x1 = tap_val(r0 - 2);
  float x2 = tap_val(r0 - 1);
  const float4 bw = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c) * 4u);
  const float inv_norm = 0.4472135955f;
  const int32_t r_end = (r0 + 3 < M) ? (r0 + 3) : M;
  for (int32_t r = r0; r < r_end; ++r) {
    const float x3 = o_proj_boundary[static_cast<size_t>(r) * ch + c];
    const float val = (bw.x * x0 + bw.y * x1 + bw.z * x2 + bw.w * x3 + x3) * inv_norm;
    const size_t dst = static_cast<size_t>(r) * ch + c;
    if (add_to_out) {
      y_out[dst] += val;
    } else {
      y_out[dst] = val;
    }
    x0 = x1;
    x1 = x2;
    x2 = x3;
  }
}

// Fused Prefill MoE weighted_reduce + post_ffn_conv + residual add.
// Eliminates 150 MB/visit (7.2 GB/fwd) d_moe_out DRAM roundtrip!
// Vectorized 4 channels/thread (uint2 BF16 / float4 F32) when (D & 3) == 0.
// Grid: (ceil((D/4) / 256), ceil(max_pf_rows / rows_per_wg), n_spans), Block: 256.
template <bool kBf16Slot>
__global__ void __launch_bounds__(256) k_engine_moe_reduce_sconv_prefill(
    const void* __restrict__ slot_out_ptr,
    const float* __restrict__ topk_weights,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const uint16_t* __restrict__ hist_live,
    int32_t n_visits,
    int32_t visit,
    int32_t D,
    int32_t top_k,
    int32_t rows_per_wg) {
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t r0 = static_cast<int32_t>(blockIdx.y) * rows_per_wg;
  const int32_t c4 = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t ch4 = D >> 2;
  if (sp_idx >= n_spans || c4 >= ch4) return;
  const auto sp = spans[sp_idx];
  if (r0 >= sp.n_rows) return;

  const int32_t c0 = c4 << 2;
  const size_t ch = static_cast<size_t>(D);
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;
  const float* slot_f32 = static_cast<const float*>(slot_out_ptr);
  const uint16_t* slot_bf16 = static_cast<const uint16_t*>(slot_out_ptr);

  auto eval_row = [&](int32_t rel) -> float4 {
    if (rel < 0) {
      const uint2 u = *reinterpret_cast<const uint2*>(
          hist_live + h_base + static_cast<size_t>(rel + 3) * ch + static_cast<size_t>(c0));
      return make_float4(
          eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu)),
          eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u)),
          eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu)),
          eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u)));
    }
    const int32_t row = sp.row_offset + rel;
    float4 xc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (kBf16Slot) {
      if (top_k == 8) {
        const size_t base_slot = static_cast<size_t>(row) * 8u;
        float wk[8];
        uint2 sv[8];
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          const size_t slot = base_slot + static_cast<size_t>(k);
          wk[k] = topk_weights[slot];
          sv[k] = *reinterpret_cast<const uint2*>(slot_bf16 + slot * ch + static_cast<size_t>(c0));
        }
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          const float w = wk[k];
          xc.x = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(sv[k].x & 0xffffu)), xc.x);
          xc.y = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(sv[k].x >> 16u)), xc.y);
          xc.z = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(sv[k].y & 0xffffu)), xc.z);
          xc.w = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(sv[k].y >> 16u)), xc.w);
        }
        return xc;
      }
    }
    for (int32_t k = 0; k < top_k; ++k) {
      const int32_t slot = row * top_k + k;
      const float w = topk_weights[slot];
      const size_t off = static_cast<size_t>(slot) * ch + static_cast<size_t>(c0);
      if constexpr (kBf16Slot) {
        const uint2 sv = *reinterpret_cast<const uint2*>(slot_bf16 + off);
        xc.x = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(sv.x & 0xffffu)), xc.x);
        xc.y = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(sv.x >> 16u)), xc.y);
        xc.z = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(sv.y & 0xffffu)), xc.z);
        xc.w = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(sv.y >> 16u)), xc.w);
      } else {
        const float4 sv = *reinterpret_cast<const float4*>(slot_f32 + off);
        xc.x = fmaf(w, sv.x, xc.x);
        xc.y = fmaf(w, sv.y, xc.y);
        xc.z = fmaf(w, sv.z, xc.z);
        xc.w = fmaf(w, sv.w, xc.w);
      }
    }
    return xc;
  };

  float4 x0 = eval_row(r0 - 3);
  float4 x1 = eval_row(r0 - 2);
  float4 x2 = eval_row(r0 - 1);
  const float4 bw0 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0) * 4u);
  const float4 bw1 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 1) * 4u);
  const float4 bw2 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 2) * 4u);
  const float4 bw3 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 3) * 4u);
  const float inv_norm = 0.4472135955f;
  const int32_t r_end = (r0 + rows_per_wg < sp.n_rows) ? (r0 + rows_per_wg) : sp.n_rows;

  for (int32_t r = r0; r < r_end; ++r) {
    const float4 x3 = eval_row(r);
    const float v0 = (bw0.x * x0.x + bw0.y * x1.x + bw0.z * x2.x + bw0.w * x3.x + x3.x) * inv_norm;
    const float v1 = (bw1.x * x0.y + bw1.y * x1.y + bw1.z * x2.y + bw1.w * x3.y + x3.y) * inv_norm;
    const float v2 = (bw2.x * x0.z + bw2.y * x1.z + bw2.z * x2.z + bw2.w * x3.z + x3.z) * inv_norm;
    const float v3 = (bw3.x * x0.w + bw3.y * x1.w + bw3.z * x2.w + bw3.w * x3.w + x3.w) * inv_norm;
    const size_t dst_off = static_cast<size_t>(sp.row_offset + r) * ch + static_cast<size_t>(c0);
    const float4 cur = *reinterpret_cast<const float4*>(y_out + dst_off);
    *reinterpret_cast<float4*>(y_out + dst_off) =
        make_float4(cur.x + v0, cur.y + v1, cur.z + v2, cur.w + v3);
    x0 = x1;
    x1 = x2;
    x2 = x3;
  }
}

// Vectorized 8-channel (uint4 BF16) Fused Prefill MoE weighted_reduce + post_ffn_conv + residual add
// for 8-aligned D (3 * 96 = 288 uint4s -> 100% wave utilization for D=2304).
__global__ void __launch_bounds__(96) k_engine_moe_reduce_sconv_prefill_u4_bf16(
    const void* __restrict__ slot_out_ptr,
    const float* __restrict__ topk_weights,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const uint16_t* __restrict__ hist_live,
    int32_t n_visits,
    int32_t visit,
    int32_t D,
    int32_t top_k,
    int32_t rows_per_wg) {
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t r0 = static_cast<int32_t>(blockIdx.y) * rows_per_wg;
  const int32_t c8 = static_cast<int32_t>(blockIdx.x) * 96 + static_cast<int32_t>(threadIdx.x);
  const int32_t ch8 = D >> 3;
  if (sp_idx >= n_spans || c8 >= ch8) return;
  const auto sp = spans[sp_idx];
  if (r0 >= sp.n_rows) return;

  const int32_t c0 = c8 << 3;
  const size_t ch = static_cast<size_t>(D);
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;
  const uint16_t* slot_bf16 = static_cast<const uint16_t*>(slot_out_ptr);

  auto eval_row = [&](int32_t rel, float4& o0, float4& o1) {
    if (rel < 0) {
      const uint4 u = *reinterpret_cast<const uint4*>(
          hist_live + h_base + static_cast<size_t>(rel + 3) * ch + static_cast<size_t>(c0));
      o0 = make_float4(
          eng_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu)),
          eng_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u)),
          eng_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu)),
          eng_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u)));
      o1 = make_float4(
          eng_bf16_to_f32(static_cast<uint16_t>(u.z & 0xffffu)),
          eng_bf16_to_f32(static_cast<uint16_t>(u.z >> 16u)),
          eng_bf16_to_f32(static_cast<uint16_t>(u.w & 0xffffu)),
          eng_bf16_to_f32(static_cast<uint16_t>(u.w >> 16u)));
      return;
    }
    const int32_t row = sp.row_offset + rel;
    o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (top_k == 8) {
      const size_t w_base = static_cast<size_t>(row) * 8u;
      const float4 w0 = *reinterpret_cast<const float4*>(topk_weights + w_base);
      const float4 w1 = *reinterpret_cast<const float4*>(topk_weights + w_base + 4u);
      const float ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
      uint4 sv[8];
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        sv[k] = *reinterpret_cast<const uint4*>(
            slot_bf16 + static_cast<size_t>(row * 8 + k) * ch + static_cast<size_t>(c0));
      }
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const float w = ws[k];
        const uint4 v = sv[k];
        o0.x = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(v.x & 0xffffu)), o0.x);
        o0.y = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(v.x >> 16u)), o0.y);
        o0.z = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(v.y & 0xffffu)), o0.z);
        o0.w = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(v.y >> 16u)), o0.w);
        o1.x = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(v.z & 0xffffu)), o1.x);
        o1.y = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(v.z >> 16u)), o1.y);
        o1.z = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(v.w & 0xffffu)), o1.z);
        o1.w = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(v.w >> 16u)), o1.w);
      }
    } else {
      for (int32_t k = 0; k < top_k; ++k) {
        const int32_t slot = row * top_k + k;
        const float w = topk_weights[slot];
        const uint4 sv = *reinterpret_cast<const uint4*>(
            slot_bf16 + static_cast<size_t>(slot) * ch + static_cast<size_t>(c0));
        o0.x = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(sv.x & 0xffffu)), o0.x);
        o0.y = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(sv.x >> 16u)), o0.y);
        o0.z = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(sv.y & 0xffffu)), o0.z);
        o0.w = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(sv.y >> 16u)), o0.w);
        o1.x = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(sv.z & 0xffffu)), o1.x);
        o1.y = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(sv.z >> 16u)), o1.y);
        o1.z = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(sv.w & 0xffffu)), o1.z);
        o1.w = fmaf(w, eng_bf16_to_f32(static_cast<uint16_t>(sv.w >> 16u)), o1.w);
      }
    }
  };

  float4 x0a, x0b, x1a, x1b, x2a, x2b;
  eval_row(r0 - 3, x0a, x0b);
  eval_row(r0 - 2, x1a, x1b);
  eval_row(r0 - 1, x2a, x2b);
  const float4 bw0 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 0) * 4u);
  const float4 bw1 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 1) * 4u);
  const float4 bw2 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 2) * 4u);
  const float4 bw3 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 3) * 4u);
  const float4 bw4 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 4) * 4u);
  const float4 bw5 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 5) * 4u);
  const float4 bw6 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 6) * 4u);
  const float4 bw7 = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c0 + 7) * 4u);
  const float inv_norm = 0.4472135955f;
  const int32_t r_end = (r0 + rows_per_wg < sp.n_rows) ? (r0 + rows_per_wg) : sp.n_rows;

  for (int32_t r = r0; r < r_end; ++r) {
    const size_t dst_off = static_cast<size_t>(sp.row_offset + r) * ch + static_cast<size_t>(c0);
    const float4 c0v = *reinterpret_cast<const float4*>(y_out + dst_off);
    const float4 c1v = *reinterpret_cast<const float4*>(y_out + dst_off + 4);
    float4 x3a, x3b;
    eval_row(r, x3a, x3b);
    *reinterpret_cast<float4*>(y_out + dst_off) = make_float4(
        c0v.x + (bw0.x * x0a.x + bw0.y * x1a.x + bw0.z * x2a.x + bw0.w * x3a.x + x3a.x) * inv_norm,
        c0v.y + (bw1.x * x0a.y + bw1.y * x1a.y + bw1.z * x2a.y + bw1.w * x3a.y + x3a.y) * inv_norm,
        c0v.z + (bw2.x * x0a.z + bw2.y * x1a.z + bw2.z * x2a.z + bw2.w * x3a.z + x3a.z) * inv_norm,
        c0v.w + (bw3.x * x0a.w + bw3.y * x1a.w + bw3.z * x2a.w + bw3.w * x3a.w + x3a.w) * inv_norm);
    *reinterpret_cast<float4*>(y_out + dst_off + 4) = make_float4(
        c1v.x + (bw4.x * x0b.x + bw4.y * x1b.x + bw4.z * x2b.x + bw4.w * x3b.x + x3b.x) * inv_norm,
        c1v.y + (bw5.x * x0b.y + bw5.y * x1b.y + bw5.z * x2b.y + bw5.w * x3b.y + x3b.y) * inv_norm,
        c1v.z + (bw6.x * x0b.z + bw6.y * x1b.z + bw6.z * x2b.z + bw6.w * x3b.z + x3b.z) * inv_norm,
        c1v.w + (bw7.x * x0b.w + bw7.y * x1b.w + bw7.z * x2b.w + bw7.w * x3b.w + x3b.w) * inv_norm);
    x0a = x1a; x0b = x1b; x1a = x2a; x1b = x2b; x2a = x3a; x2b = x3b;
  }
}

// Race-free ring commit for fused MoE reduce + ShortConv4 prefill.
// Grid: (ceil(D / 256), n_spans, 1), Block: 256.
template <bool kBf16Slot>
__global__ void __launch_bounds__(256) k_engine_moe_reduce_sconv_commit(
    const void* __restrict__ slot_out_ptr,
    const float* __restrict__ topk_weights,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    uint16_t* __restrict__ hist_live,
    int32_t n_visits,
    int32_t visit,
    int32_t D,
    int32_t top_k) {
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (sp_idx >= n_spans || c >= D) return;
  const auto sp = spans[sp_idx];
  if (sp.n_rows <= 0) return;

  const size_t ch = static_cast<size_t>(D);
  const size_t h_base =
      (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
       static_cast<size_t>(visit)) * 3u * ch;
  const float* slot_f32 = static_cast<const float*>(slot_out_ptr);
  const uint16_t* slot_bf16 = static_cast<const uint16_t*>(slot_out_ptr);

  auto out_tap = [&](int32_t rel) -> uint16_t {
    if (rel < 0) return hist_live[h_base + static_cast<size_t>(rel + 3) * ch + c];
    const int32_t row = sp.row_offset + rel;
    float xc = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
      const int32_t slot = row * top_k + k;
      const size_t off = static_cast<size_t>(slot) * ch + static_cast<size_t>(c);
      const float sv = kBf16Slot ? eng_bf16_to_f32(slot_bf16[off]) : slot_f32[off];
      xc = fmaf(topk_weights[slot], sv, xc);
    }
    return eng_f32_to_bf16(xc);
  };
  const uint16_t t0 = out_tap(sp.n_rows - 3);
  const uint16_t t1 = out_tap(sp.n_rows - 2);
  const uint16_t t2 = out_tap(sp.n_rows - 1);
  hist_live[h_base + 0u * ch + c] = t0;
  hist_live[h_base + 1u * ch + c] = t1;
  hist_live[h_base + 2u * ch + c] = t2;
}

}  // namespace engine_hip_kernels
#endif

#if !defined(VELLUM_DEVICE_KERNELS_ONLY)

#if ANNUL_HAS_CATALYST_BACKEND
namespace detail {

#if defined(ANNUL_HAS_CATALYST_AQL)
using CatalystKernelInfo = catalyst::AqlKernelInfo;
using CatalystModule = catalyst::HsacoModule;
#else
using CatalystKernelInfo = catalyst_cuda::CudaKernelInfo;
using CatalystModule = catalyst_cuda::CudaModule;
#endif

[[nodiscard]] inline std::string itanium_tag(
    std::string_view ns_outer,
    std::string_view ns_inner,
    std::string_view fn,
    std::string_view suffix = "E") {
  std::string out;
  if (!ns_outer.empty()) {
    out += std::to_string(ns_outer.size());
    out += ns_outer;
  }
  if (!ns_inner.empty()) {
    out += std::to_string(ns_inner.size());
    out += ns_inner;
  }
  out += std::to_string(fn.size());
  out += fn;
  out += suffix;
  return out;
}

[[nodiscard]] inline bool resolve_hsaco_kernel(
    const CatalystModule& mod,
    std::string_view ns_outer,
    std::string_view ns_inner,
    std::string_view fn,
    std::string_view suffix,
    const CatalystKernelInfo*& out,
    std::string& err) {
  out = nullptr;
  const std::string tag = itanium_tag(ns_outer, ns_inner, fn, suffix);
  const CatalystKernelInfo* hit = nullptr;
  size_t count = 0;
#if defined(ANNUL_HAS_CATALYST_AQL)
  const auto& klist = mod.parsed.kernels;
#else
  const auto& klist = mod.kernels;
#endif
  for (const auto& k : klist) {
    if (k.name.find(tag) != std::string::npos || k.symbol.find(tag) != std::string::npos) {
      hit = &k;
      ++count;
    }
  }
  if (count != 1u || !hit) {
    err = "Catalyst binary missing or ambiguous kernel for tag '" + tag + "' (matches=" +
          std::to_string(count) + ")";
    return false;
  }
#if defined(ANNUL_HAS_CATALYST_AQL)
  if (hit->private_segment_fixed_size > 0u) {
    err = "Catalyst-AQL kernel '" + hit->name + "' requires unsupported private scratch spill (" +
          std::to_string(hit->private_segment_fixed_size) + " B)";
    return false;
  }
#endif
  out = hit;
  return true;
}

struct CatalystKernelTable {
  const CatalystKernelInfo* embed_lookup_bf16 = nullptr;
  const CatalystKernelInfo* embed_lookup_q8_0 = nullptr;
  const CatalystKernelInfo* f32_to_bf16 = nullptr;
  const CatalystKernelInfo* copy_f32 = nullptr;
  const CatalystKernelInfo* copy_u16 = nullptr;
  const CatalystKernelInfo* zero_f32 = nullptr;
  const CatalystKernelInfo* splitk_reduce4_f32 = nullptr;
  const CatalystKernelInfo* vec_add_f32 = nullptr;
  const CatalystKernelInfo* unit_rmsnorm_f32 = nullptr;
  const CatalystKernelInfo* unit_rmsnorm_bf16 = nullptr;
  const CatalystKernelInfo* attnres_depth_mix_1 = nullptr;
  const CatalystKernelInfo* attnres_depth_mix_3 = nullptr;
  const CatalystKernelInfo* attnres_depth_mix_4 = nullptr;
  const CatalystKernelInfo* attnres_depth_mix_bf16_1 = nullptr;
  const CatalystKernelInfo* attnres_depth_mix_bf16_3 = nullptr;
  const CatalystKernelInfo* attnres_depth_mix_bf16_4 = nullptr;
  const CatalystKernelInfo* attnres_depth_mix_cur_1 = nullptr;
  const CatalystKernelInfo* attnres_depth_mix_cur_3 = nullptr;
  const CatalystKernelInfo* attnres_depth_mix_cur_bf16_1 = nullptr;
  const CatalystKernelInfo* attnres_depth_mix_cur_bf16_3 = nullptr;
  const CatalystKernelInfo* attnres_depth_mix_cur_bf16_lds_1 = nullptr;
  const CatalystKernelInfo* attnres_depth_mix_cur_bf16_lds_3 = nullptr;
  const CatalystKernelInfo* attnres_rmsnorm_f32 = nullptr;
  const CatalystKernelInfo* attnres_msggate_norms_f32 = nullptr;
  const CatalystKernelInfo* attnres_rmsnorm_bf16 = nullptr;
  const CatalystKernelInfo* msggate_norms_f32 = nullptr;
  const CatalystKernelInfo* msggate_down_bf16 = nullptr;
  const CatalystKernelInfo* msggate_apply_bf16 = nullptr;
  const CatalystKernelInfo* msggate_down_bf16_mr1 = nullptr;
  const CatalystKernelInfo* msggate_down_bf16_mr4 = nullptr;
  const CatalystKernelInfo* msggate_down_bf16_mr16 = nullptr;
  const CatalystKernelInfo* msggate_down_bf16_mr32 = nullptr;
  const CatalystKernelInfo* msggate_apply_bf16_mr1 = nullptr;
  const CatalystKernelInfo* msggate_apply_bf16_mr4 = nullptr;
  const CatalystKernelInfo* msggate_apply_bf16_mr16 = nullptr;
  const CatalystKernelInfo* msggate_apply_bf16_mr32 = nullptr;
  const CatalystKernelInfo* msggate_norm_pack_bf16 = nullptr;
  const CatalystKernelInfo* msggate_norm_down_wmma = nullptr;
  const CatalystKernelInfo* msggate_qkv_norm_down_wmma = nullptr;
  const CatalystKernelInfo* msggate_qkv_norm_down_splitk_wmma = nullptr;
  const CatalystKernelInfo* msggate_qkv_norm_down_splitk_reduce = nullptr;
  const CatalystKernelInfo* bf16_wmma_32x32_u4 = nullptr;
  const CatalystKernelInfo* msggate_qkv_shared_cur_wmma = nullptr;
  const CatalystKernelInfo* msggate_qkv_shared_cur_wmma_64 = nullptr;
  const CatalystKernelInfo* msggate_qkv_msg_add_wmma = nullptr;
  const CatalystKernelInfo* w_o_sconv_prefill = nullptr;
  const CatalystKernelInfo* w_o_sconv_boundary_f32 = nullptr;
  const CatalystKernelInfo* msggate_up_combine_wmma = nullptr;
  const CatalystKernelInfo* msggate_qkv_up_combine_bf16_wmma = nullptr;
  const CatalystKernelInfo* msggate_qkv_up_combine_32x64_bf16_wmma = nullptr;
  const CatalystKernelInfo* msggate_qkv_up_combine_swa_bf16_wmma = nullptr;
  const CatalystKernelInfo* rmsnorm_bf16_slabs = nullptr;
  const CatalystKernelInfo* msggate_norms_slabs_f32 = nullptr;
  const CatalystKernelInfo* msggate_down_slabs_mr1 = nullptr;
  const CatalystKernelInfo* msggate_down_slabs_mr4 = nullptr;
  const CatalystKernelInfo* msggate_down_slabs_mr8 = nullptr;
  const CatalystKernelInfo* msggate_down_slabs_mr15 = nullptr;
  const CatalystKernelInfo* msggate_down_slabs_mr24 = nullptr;
  const CatalystKernelInfo* msggate_down_slabs_mr31 = nullptr;
  const CatalystKernelInfo* msggate_apply_slabs_bf16 = nullptr;
  const CatalystKernelInfo* rmsnorm_slabs_f32 = nullptr;
  const CatalystKernelInfo* sconv_kv_prefill_store_f32 = nullptr;
  const CatalystKernelInfo* sconv_kv_commit_f32 = nullptr;
  const CatalystKernelInfo* sconv_kv_decode_store_f32 = nullptr;
  const CatalystKernelInfo* qr_clip_f32 = nullptr;
  const CatalystKernelInfo* qr_clip_dec_f32 = nullptr;
  const CatalystKernelInfo* w_o_sconv_dec_mr1 = nullptr;
  const CatalystKernelInfo* w_o_sconv_dec_mr4 = nullptr;
  const CatalystKernelInfo* w_o_sconv_dec_mr8 = nullptr;
  const CatalystKernelInfo* w_o_sconv_dec_mr15 = nullptr;
  const CatalystKernelInfo* moe_red_sconv_dec_f32 = nullptr;
  const CatalystKernelInfo* moe_red_sconv_dec_bf16 = nullptr;
  const CatalystKernelInfo* moe_red_sconv_pf_f32 = nullptr;
  const CatalystKernelInfo* moe_red_sconv_pf_bf16 = nullptr;
  const CatalystKernelInfo* moe_red_sconv_pf_u4_bf16 = nullptr;
  const CatalystKernelInfo* moe_red_sconv_commit_f32 = nullptr;
  const CatalystKernelInfo* moe_red_sconv_commit_bf16 = nullptr;
  const CatalystKernelInfo* shortconv4_prefill_v4_f32 = nullptr;
  const CatalystKernelInfo* shortconv4_decode_f32 = nullptr;
  const CatalystKernelInfo* shortconv4_prefill_f32 = nullptr;
  const CatalystKernelInfo* shortconv4_prefill_commit_f32 = nullptr;
  const CatalystKernelInfo* qrkv_clip_store_paged_f32 = nullptr;
  const CatalystKernelInfo* qrkv_clip_store_paged_tq4_f32 = nullptr;
  const CatalystKernelInfo* qrkv_clip_store_paged_tq8_f32 = nullptr;
  const CatalystKernelInfo* zero_slot_sconv_f32 = nullptr;
  const CatalystKernelInfo* unembed_softcap_bf16 = nullptr;
  const CatalystKernelInfo* router_top8_tickets_m1 = nullptr;
  const CatalystKernelInfo* moe_build_tickets = nullptr;
  const CatalystKernelInfo* moe_hist_blocks = nullptr;
  const CatalystKernelInfo* moe_scan_tickets = nullptr;
  const CatalystKernelInfo* moe_scatter_slots = nullptr;
  const CatalystKernelInfo* scatter_x_bf16 = nullptr;
  const CatalystKernelInfo* shortconv_commit_trace = nullptr;
  const CatalystKernelInfo* swiglu_split_f32 = nullptr;

  const CatalystKernelInfo* rmsnorm_f32 = nullptr;
  const CatalystKernelInfo* relpos_bias_proj_tiled16_f32 = nullptr;
  const CatalystKernelInfo* relpos_bias_proj_f32 = nullptr;
  const CatalystKernelInfo* final_rmsnorm_gather_f32 = nullptr;
  const CatalystKernelInfo* unembed_softcap_q8_0_mr1 = nullptr;
  const CatalystKernelInfo* unembed_softcap_q8_0_mr4 = nullptr;
  const CatalystKernelInfo* unembed_softcap_q8_0_mr16 = nullptr;
  const CatalystKernelInfo* unembed_softcap_q8_0_mr32 = nullptr;
  const CatalystKernelInfo* unembed_softcap_q8_0_wmma16 = nullptr;
  const CatalystKernelInfo* unembed_softcap_q8_0_wmma32 = nullptr;
  const CatalystKernelInfo* unembed_softcap_q8_0 = nullptr;
  const CatalystKernelInfo* unembed_softcap_f32 = nullptr;

  const CatalystKernelInfo* bf16_wmma_gemm = nullptr;
  const CatalystKernelInfo* bf16_wmma_gemm_64x64 = nullptr;
  const CatalystKernelInfo* bf16_wmma_gemm_128x128 = nullptr;
  const CatalystKernelInfo* bf16_wmma_gemm_128x128_fused6 = nullptr;
  const CatalystKernelInfo* bf16_wmma_gemm_32x128_fused6 = nullptr;
  const CatalystKernelInfo* bf16_wmma_gemm_32x64_bk32_fast = nullptr;
  const CatalystKernelInfo* bf16_wmma_gemm_32x32_fused6 = nullptr;
  const CatalystKernelInfo* bf16_wmma_gemm_32x32_splitk_fused6 = nullptr;
  const CatalystKernelInfo* bf16_wmma_gemm_16x32_fused6 = nullptr;
  const CatalystKernelInfo* bf16_gemv_vec8_mr1 = nullptr;
  const CatalystKernelInfo* bf16_gemv_vec8_mr4 = nullptr;
  const CatalystKernelInfo* bf16_gemv_vec8_mr8 = nullptr;
  const CatalystKernelInfo* bf16_gemv_vec8_mr15 = nullptr;
  const CatalystKernelInfo* bf16_gemv = nullptr;
  const CatalystKernelInfo* bf16_gemv_fused6_mr1 = nullptr;
  const CatalystKernelInfo* bf16_gemv_fused6_mr4 = nullptr;
  const CatalystKernelInfo* bf16_gemv_fused6_mr8 = nullptr;
  const CatalystKernelInfo* bf16_gemv_fused6_mr15 = nullptr;
  const CatalystKernelInfo* bf16_gemv_1row_wg_mr1 = nullptr;
  const CatalystKernelInfo* bf16_gemv_1row_wg_mr4 = nullptr;
  const CatalystKernelInfo* bf16_gemv_1row_wg_mr16 = nullptr;
  const CatalystKernelInfo* bf16_gemv_1row_wg_mr32 = nullptr;
  const CatalystKernelInfo* router_top8_sigmoid_bias = nullptr;
  // Format slot: 0 = IQ3_S (21), 1 = IQ2_S (22), 2 = MXFP4 (39).
  std::array<const CatalystKernelInfo*, 3> moe_w13_wmma128{};
  const CatalystKernelInfo* moe_w13_wmma128_hoist_iq2s = nullptr;
  const CatalystKernelInfo* moe_w13_wmma128_pack64_iq2s = nullptr;
  const CatalystKernelInfo* moe_w13_wmma128_hoist_iq3s = nullptr;
  const CatalystKernelInfo* moe_w13_wmma128_pack64_iq3s = nullptr;
  std::array<const CatalystKernelInfo*, 3> moe_w13_wmma64_bf16{};
  std::array<const CatalystKernelInfo*, 3> moe_w13_wmma64{};
  std::array<const CatalystKernelInfo*, 3> moe_w13_wmma16{};
  std::array<const CatalystKernelInfo*, 3> moe_w13_fast{};
  std::array<const CatalystKernelInfo*, 3> moe_w13_fast_c1{};
  std::array<const CatalystKernelInfo*, 3> moe_w13_fast_c4{};
  std::array<const CatalystKernelInfo*, 3> moe_w13_fast_c8{};
  std::array<const CatalystKernelInfo*, 3> moe_w2_wmma128{};
  const CatalystKernelInfo* moe_w2_wmma128_hoist_iq2s = nullptr;
  const CatalystKernelInfo* moe_w2_wmma128_pack64_iq2s = nullptr;
  const CatalystKernelInfo* moe_w2_wmma128_hoist_iq3s = nullptr;
  const CatalystKernelInfo* moe_w2_wmma128_pack64_iq3s = nullptr;
  std::array<const CatalystKernelInfo*, 3> moe_w2_wmma64_bf16{};
  std::array<const CatalystKernelInfo*, 3> moe_w2_wmma64{};
  std::array<const CatalystKernelInfo*, 3> moe_w2_wmma16{};
  std::array<const CatalystKernelInfo*, 3> moe_w2_fast{};
  std::array<const CatalystKernelInfo*, 3> moe_w2_fast_c1{};
  std::array<const CatalystKernelInfo*, 3> moe_w2_fast_c4{};
  std::array<const CatalystKernelInfo*, 3> moe_w2_fast_c8{};
  const CatalystKernelInfo* moe_weighted_reduce = nullptr;
  const CatalystKernelInfo* moe_weighted_reduce_bf16 = nullptr;

  const CatalystKernelInfo* flash_attn_decode_split_part_gqa_f16_mr1 = nullptr;
  const CatalystKernelInfo* flash_attn_decode_split_part_gqa_f16 = nullptr;
  const CatalystKernelInfo* flash_attn_decode_split_part_gqa_tq4_mr1 = nullptr;
  const CatalystKernelInfo* flash_attn_decode_split_part_gqa_tq4 = nullptr;
  const CatalystKernelInfo* flash_attn_decode_split_part_gqa_tq8_mr1 = nullptr;
  const CatalystKernelInfo* flash_attn_decode_split_part_gqa_tq8 = nullptr;
  const CatalystKernelInfo* flash_attn_decode_wmma_gqa3_f16 = nullptr;
  const CatalystKernelInfo* flash_attn_decode_wmma_gqa3_tq4 = nullptr;
  const CatalystKernelInfo* flash_attn_decode_wmma_gqa3_tq8 = nullptr;
  const CatalystKernelInfo* flash_attn_global_split_reduce_wave32_f32 = nullptr;
  const CatalystKernelInfo* flash_attn_global_split_reduce_tq_wave32_f32 = nullptr;
  const CatalystKernelInfo* flash_attn_inv_fwht_gate_f32 = nullptr;
  const CatalystKernelInfo* flash_attn_swa_wave32_f32 = nullptr;
  const CatalystKernelInfo* flash_attn_global_split_part_wave32_f32 = nullptr;
  const CatalystKernelInfo* flash_attn_prefill_wmma_q64_dsplit_f16 = nullptr;
  const CatalystKernelInfo* flash_attn_prefill_gqa3_q32_dsplit_f16 = nullptr;
  const CatalystKernelInfo* flash_attn_prefill_gqa3_q32_k64_swa_f16 = nullptr;
  const CatalystKernelInfo* flash_attn_prefill_gqa3_q32_k64_global_f16 = nullptr;
  const CatalystKernelInfo* flash_attn_prefill_gqa3_q32_k64_global_tq4 = nullptr;
  const CatalystKernelInfo* flash_attn_prefill_gqa3_q32_k64_global_tq8 = nullptr;
  const CatalystKernelInfo* flash_attn_prefill_gqa3_q32_k64_swa_f16rb_f16 = nullptr;
  const CatalystKernelInfo* flash_attn_prefill_gqa3_q32_k64_global_f16rb_f16 = nullptr;

  const CatalystKernelInfo* dspark_fuse_taps_scatter_frnn_bf16 = nullptr;
  const CatalystKernelInfo* dspark_fuse_taps_rmsnorm_f32 = nullptr;
  const CatalystKernelInfo* dspark_ctx_kv_norm_rope_scatter_bf16 = nullptr;
  const CatalystKernelInfo* dspark_embed_interleave_norm_multi = nullptr;
  const CatalystKernelInfo* dspark_split_qkv_norm_rope_multi = nullptr;
  const CatalystKernelInfo* dspark_pair_attn_multi_1 = nullptr;
  const CatalystKernelInfo* dspark_pair_attn_multi_4 = nullptr;
  const CatalystKernelInfo* dspark_pair_attn_multi_8 = nullptr;
  const CatalystKernelInfo* dspark_pair_attn_multi_16 = nullptr;
  const CatalystKernelInfo* dspark_pair_attn_reduce_1 = nullptr;
  const CatalystKernelInfo* dspark_pair_attn_reduce_4 = nullptr;
  const CatalystKernelInfo* dspark_pair_attn_reduce_8 = nullptr;
  const CatalystKernelInfo* dspark_pair_attn_reduce_16 = nullptr;
  const CatalystKernelInfo* dspark_gather_draft_rows = nullptr;
  const CatalystKernelInfo* dspark_init_markov_state = nullptr;
  const CatalystKernelInfo* dspark_unembed_screen_q8_0_4 = nullptr;
  const CatalystKernelInfo* dspark_unembed_screen_q8_0_8 = nullptr;
  const CatalystKernelInfo* dspark_markov_gru_step_bf16 = nullptr;
  const CatalystKernelInfo* dspark_markov_hidden_out_bf16 = nullptr;
  const CatalystKernelInfo* dspark_cand_rescore_q8_0_multi = nullptr;
  const CatalystKernelInfo* dspark_pick_step_multi = nullptr;

  [[nodiscard]] static constexpr size_t moe_fmt_index(VellumQuantFormat fmt) noexcept {
    if (fmt == VellumQuantFormat::IQ3_S) return 0u;
    if (fmt == VellumQuantFormat::IQ2_S) return 1u;
    return 2u;
  }

  [[nodiscard]] bool resolve_all(const CatalystModule& mod, std::string& err) {
    *this = {};
    auto r = [&](std::string_view ns_o, std::string_view ns_i, std::string_view fn,
                 std::string_view sfx, const CatalystKernelInfo*& dst) -> bool {
      return resolve_hsaco_kernel(mod, ns_o, ns_i, fn, sfx, dst, err);
    };

    if (!r("", "engine_hip_kernels", "k_engine_embed_lookup_bf16", "E", embed_lookup_bf16) ||
        !r("", "engine_hip_kernels", "k_engine_embed_lookup_q8_0", "E", embed_lookup_q8_0) ||
        !r("", "engine_hip_kernels", "k_engine_f32_to_bf16", "E", f32_to_bf16) ||
        !r("", "engine_hip_kernels", "k_engine_copy_f32", "E", copy_f32) ||
        !r("", "engine_hip_kernels", "k_engine_copy_u16", "E", copy_u16) ||
        !r("", "engine_hip_kernels", "k_engine_zero_f32", "E", zero_f32) ||
        !r("", "engine_hip_kernels", "k_engine_splitk_reduce4_f32", "E", splitk_reduce4_f32) ||
        !r("", "engine_hip_kernels", "k_engine_vec_add_f32", "E", vec_add_f32) ||
        !r("", "engine_hip_kernels", "k_engine_unit_rmsnorm_f32", "E", unit_rmsnorm_f32) ||
        !r("", "engine_hip_kernels", "k_engine_unit_rmsnorm_bf16", "E", unit_rmsnorm_bf16) ||
        !r("", "engine_hip_kernels", "k_engine_attnres_depth_mix_f32", "ILi1E", attnres_depth_mix_1) ||
        !r("", "engine_hip_kernels", "k_engine_attnres_depth_mix_f32", "ILi3E", attnres_depth_mix_3) ||
        !r("", "engine_hip_kernels", "k_engine_attnres_depth_mix_f32", "ILi4E", attnres_depth_mix_4) ||
        !r("", "engine_hip_kernels", "k_engine_attnres_depth_mix_bf16", "ILi1E", attnres_depth_mix_bf16_1) ||
        !r("", "engine_hip_kernels", "k_engine_attnres_depth_mix_bf16", "ILi3E", attnres_depth_mix_bf16_3) ||
        !r("", "engine_hip_kernels", "k_engine_attnres_depth_mix_bf16", "ILi4E", attnres_depth_mix_bf16_4) ||
        !r("", "engine_hip_kernels", "k_engine_attnres_depth_mix_cur_f32", "ILi1E", attnres_depth_mix_cur_1) ||
        !r("", "engine_hip_kernels", "k_engine_attnres_depth_mix_cur_f32", "ILi3E", attnres_depth_mix_cur_3) ||
        !r("", "engine_hip_kernels", "k_engine_attnres_depth_mix_cur_bf16", "ILi1E", attnres_depth_mix_cur_bf16_1) ||
        !r("", "engine_hip_kernels", "k_engine_attnres_depth_mix_cur_bf16", "ILi3E", attnres_depth_mix_cur_bf16_3) ||
        !r("", "engine_hip_kernels", "k_engine_attnres_depth_mix_cur_bf16_lds", "ILi1E", attnres_depth_mix_cur_bf16_lds_1) ||
        !r("", "engine_hip_kernels", "k_engine_attnres_depth_mix_cur_bf16_lds", "ILi3E", attnres_depth_mix_cur_bf16_lds_3) ||
        !r("", "engine_hip_kernels", "k_engine_attnres_rmsnorm_f32", "E", attnres_rmsnorm_f32) ||
        !r("", "engine_hip_kernels", "k_engine_attnres_msggate_norms_f32", "E", attnres_msggate_norms_f32) ||
        !r("", "engine_hip_kernels", "k_engine_attnres_rmsnorm_bf16", "E", attnres_rmsnorm_bf16) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_norms_f32", "E", msggate_norms_f32) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_down_bf16", "E", msggate_down_bf16) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_apply_bf16", "E", msggate_apply_bf16) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_down_bf16_multirow", "ILi1E", msggate_down_bf16_mr1) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_down_bf16_multirow", "ILi4E", msggate_down_bf16_mr4) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_down_bf16_multirow", "ILi16E", msggate_down_bf16_mr16) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_down_bf16_multirow", "ILi32E", msggate_down_bf16_mr32) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_apply_bf16_multirow", "ILi1E", msggate_apply_bf16_mr1) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_apply_bf16_multirow", "ILi4E", msggate_apply_bf16_mr4) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_apply_bf16_multirow", "ILi16E", msggate_apply_bf16_mr16) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_apply_bf16_multirow", "ILi32E", msggate_apply_bf16_mr32) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_norm_pack_bf16", "E", msggate_norm_pack_bf16) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_norm_down_wmma", "E", msggate_norm_down_wmma) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_qkv_norm_down_wmma", "E", msggate_qkv_norm_down_wmma) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_qkv_norm_down_splitk_wmma", "E", msggate_qkv_norm_down_splitk_wmma) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_qkv_norm_down_splitk_reduce", "E", msggate_qkv_norm_down_splitk_reduce) ||
        !r("", "engine_hip_kernels", "k_engine_bf16_wmma_32x32_u4", "E", bf16_wmma_32x32_u4) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_qkv_shared_cur_wmma", "E", msggate_qkv_shared_cur_wmma) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_qkv_shared_cur_64_bf16_wmma", "E", msggate_qkv_shared_cur_wmma_64) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_qkv_msg_add_wmma", "E", msggate_qkv_msg_add_wmma) ||
        !r("", "engine_hip_kernels", "k_engine_w_o_sconv_prefill", "E", w_o_sconv_prefill) ||
        !r("", "engine_hip_kernels", "k_engine_w_o_sconv_boundary_f32", "E", w_o_sconv_boundary_f32) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_up_combine_wmma", "E", msggate_up_combine_wmma) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_qkv_up_combine_bf16_wmma", "E", msggate_qkv_up_combine_bf16_wmma) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_qkv_up_combine_32x64_bf16_wmma", "E", msggate_qkv_up_combine_32x64_bf16_wmma) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_qkv_up_combine_swa_bf16_wmma", "E", msggate_qkv_up_combine_swa_bf16_wmma) ||
        !r("", "engine_hip_kernels", "k_engine_rmsnorm_bf16_slabs", "E", rmsnorm_bf16_slabs) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_norms_slabs_f32", "E", msggate_norms_slabs_f32) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_down_slabs_bf16", "ILi1E", msggate_down_slabs_mr1) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_down_slabs_bf16", "ILi4E", msggate_down_slabs_mr4) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_down_slabs_bf16", "ILi8E", msggate_down_slabs_mr8) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_down_slabs_bf16", "ILi15E", msggate_down_slabs_mr15) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_down_slabs_bf16", "ILi24E", msggate_down_slabs_mr24) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_down_slabs_bf16", "ILi31E", msggate_down_slabs_mr31) ||
        !r("", "engine_hip_kernels", "k_engine_msggate_apply_slabs_bf16", "E", msggate_apply_slabs_bf16) ||
        !r("", "engine_hip_kernels", "k_engine_rmsnorm_slabs_f32", "E", rmsnorm_slabs_f32) ||
        !r("", "engine_hip_kernels", "k_engine_sconv_kv_prefill_store_f32", "E", sconv_kv_prefill_store_f32) ||
        !r("", "engine_hip_kernels", "k_engine_sconv_kv_commit_f32", "E", sconv_kv_commit_f32) ||
        !r("", "engine_hip_kernels", "k_engine_sconv_kv_decode_store_f32", "E", sconv_kv_decode_store_f32) ||
        !r("", "engine_hip_kernels", "k_engine_qr_clip_f32", "E", qr_clip_f32) ||
        !r("", "engine_hip_kernels", "k_engine_qr_clip_dec_f32", "E", qr_clip_dec_f32) ||
        !r("", "engine_hip_kernels", "k_engine_w_o_sconv_decode", "ILi1E", w_o_sconv_dec_mr1) ||
        !r("", "engine_hip_kernels", "k_engine_w_o_sconv_decode", "ILi4E", w_o_sconv_dec_mr4) ||
        !r("", "engine_hip_kernels", "k_engine_w_o_sconv_decode", "ILi8E", w_o_sconv_dec_mr8) ||
        !r("", "engine_hip_kernels", "k_engine_w_o_sconv_decode", "ILi15E", w_o_sconv_dec_mr15) ||
        !r("", "engine_hip_kernels", "k_engine_moe_reduce_sconv_decode", "ILb0E", moe_red_sconv_dec_f32) ||
        !r("", "engine_hip_kernels", "k_engine_moe_reduce_sconv_decode", "ILb1E", moe_red_sconv_dec_bf16) ||
        !r("", "engine_hip_kernels", "k_engine_moe_reduce_sconv_prefill", "ILb0E", moe_red_sconv_pf_f32) ||
        !r("", "engine_hip_kernels", "k_engine_moe_reduce_sconv_prefill", "ILb1E", moe_red_sconv_pf_bf16) ||
        !r("", "engine_hip_kernels", "k_engine_moe_reduce_sconv_prefill_u4_bf16", "E", moe_red_sconv_pf_u4_bf16) ||
        !r("", "engine_hip_kernels", "k_engine_moe_reduce_sconv_commit", "ILb0E", moe_red_sconv_commit_f32) ||
        !r("", "engine_hip_kernels", "k_engine_moe_reduce_sconv_commit", "ILb1E", moe_red_sconv_commit_bf16) ||
        !r("", "engine_hip_kernels", "k_engine_shortconv4_prefill_v4_f32", "E", shortconv4_prefill_v4_f32) ||
        !r("", "engine_hip_kernels", "k_engine_shortconv4_decode_f32", "E", shortconv4_decode_f32) ||
        !r("", "engine_hip_kernels", "k_engine_shortconv4_prefill_f32", "E", shortconv4_prefill_f32) ||
        !r("", "engine_hip_kernels", "k_engine_shortconv4_prefill_commit_f32", "E", shortconv4_prefill_commit_f32) ||
        !r("", "engine_hip_kernels", "k_engine_qrkv_clip_store_paged_f32", "E", qrkv_clip_store_paged_f32) ||
        !r("", "engine_hip_kernels", "k_engine_qrkv_clip_store_paged_tq_f32", "ILi4E", qrkv_clip_store_paged_tq4_f32) ||
        !r("", "engine_hip_kernels", "k_engine_qrkv_clip_store_paged_tq_f32", "ILi8E", qrkv_clip_store_paged_tq8_f32) ||
        !r("", "engine_hip_kernels", "k_engine_zero_slot_sconv_f32", "E", zero_slot_sconv_f32) ||
        !r("", "engine_hip_kernels", "k_engine_unembed_softcap_bf16", "E", unembed_softcap_bf16) ||
        !r("", "engine_hip_kernels", "k_engine_router_top8_tickets_m1", "E", router_top8_tickets_m1) ||
        !r("", "engine_hip_kernels", "k_engine_moe_build_tickets", "E", moe_build_tickets) ||
        !r("", "engine_hip_kernels", "k_engine_moe_hist_blocks", "E", moe_hist_blocks) ||
        !r("", "engine_hip_kernels", "k_engine_moe_scan_tickets", "E", moe_scan_tickets) ||
        !r("", "engine_hip_kernels", "k_engine_moe_scatter_slots", "E", moe_scatter_slots) ||
        !r("", "engine_hip_kernels", "k_engine_scatter_x_bf16", "E", scatter_x_bf16) ||
        !r("", "engine_hip_kernels", "k_engine_shortconv_commit_trace", "E", shortconv_commit_trace) ||
        !r("", "engine_hip_kernels", "k_engine_swiglu_split_f32", "E", swiglu_split_f32)) {
      return false;
    }

    if (!r("", "hip_ops", "k_rmsnorm_f32", "E", rmsnorm_f32) ||
        !r("", "hip_ops", "k_relpos_bias_proj_tiled16_f32", "E", relpos_bias_proj_tiled16_f32) ||
        !r("", "hip_ops", "k_relpos_bias_proj_f32", "E", relpos_bias_proj_f32) ||
        !r("", "hip_ops", "k_final_rmsnorm_gather_f32", "E", final_rmsnorm_gather_f32) ||
        !r("", "hip_ops", "k_unembed_softcap_q8_0_multirow", "ILi1E", unembed_softcap_q8_0_mr1) ||
        !r("", "hip_ops", "k_unembed_softcap_q8_0_multirow", "ILi4E", unembed_softcap_q8_0_mr4) ||
        !r("", "hip_ops", "k_unembed_softcap_q8_0_multirow", "ILi16E", unembed_softcap_q8_0_mr16) ||
        !r("", "hip_ops", "k_unembed_softcap_q8_0_multirow", "ILi32E", unembed_softcap_q8_0_mr32) ||
        !r("", "hip_ops", "k_unembed_softcap_q8_0_wmma", "ILi16E", unembed_softcap_q8_0_wmma16) ||
        !r("", "hip_ops", "k_unembed_softcap_q8_0_wmma", "ILi32E", unembed_softcap_q8_0_wmma32) ||
        !r("", "hip_ops", "k_unembed_softcap_q8_0", "E", unembed_softcap_q8_0) ||
        !r("", "hip_ops", "k_unembed_softcap_f32", "E", unembed_softcap_f32)) {
      return false;
    }

    if (!r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_wmma_gemm", "E", bf16_wmma_gemm) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_wmma_gemm_64x64", "E", bf16_wmma_gemm_64x64) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_wmma_gemm_128x128", "E", bf16_wmma_gemm_128x128) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_wmma_gemm_128x128_fused6", "E", bf16_wmma_gemm_128x128_fused6) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_wmma_gemm_32x128_fused6", "E", bf16_wmma_gemm_32x128_fused6) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_wmma_gemm_32x64_bk32_fast", "E", bf16_wmma_gemm_32x64_bk32_fast) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_wmma_gemm_32x32_fused6", "E", bf16_wmma_gemm_32x32_fused6) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_wmma_gemm_32x32_splitk_fused6", "E", bf16_wmma_gemm_32x32_splitk_fused6) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_wmma_gemm_16x32_fused6", "E", bf16_wmma_gemm_16x32_fused6) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_gemv_vec8_multirow", "ILi1E", bf16_gemv_vec8_mr1) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_gemv_vec8_multirow", "ILi4E", bf16_gemv_vec8_mr4) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_gemv_vec8_multirow", "ILi8E", bf16_gemv_vec8_mr8) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_gemv_vec8_multirow", "ILi15E", bf16_gemv_vec8_mr15) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_gemv", "E", bf16_gemv) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_gemv_fused6", "ILi1E", bf16_gemv_fused6_mr1) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_gemv_fused6", "ILi4E", bf16_gemv_fused6_mr4) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_gemv_fused6", "ILi8E", bf16_gemv_fused6_mr8) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_gemv_fused6", "ILi15E", bf16_gemv_fused6_mr15) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_gemv_1row_wg_multirow", "ILi1E", bf16_gemv_1row_wg_mr1) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_gemv_1row_wg_multirow", "ILi4E", bf16_gemv_1row_wg_mr4) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_gemv_1row_wg_multirow", "ILi16E", bf16_gemv_1row_wg_mr16) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_bf16_gemv_1row_wg_multirow", "ILi32E", bf16_gemv_1row_wg_mr32) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_router_top8_sigmoid_bias", "E", router_top8_sigmoid_bias) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_weighted_reduce", "E", moe_weighted_reduce) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_weighted_reduce_bf16", "E", moe_weighted_reduce_bf16)) {
      return false;
    }

    static constexpr std::array<uint32_t, 3> kMoeFmts{
        static_cast<uint32_t>(VellumQuantFormat::IQ3_S),
        static_cast<uint32_t>(VellumQuantFormat::IQ2_S),
        static_cast<uint32_t>(VellumQuantFormat::MXFP4),
    };
    for (size_t fi = 0; fi < kMoeFmts.size(); ++fi) {
      const std::string sfx = "ILj" + std::to_string(kMoeFmts[fi]) + "E";
      const std::string sfx_c1 = "ILj" + std::to_string(kMoeFmts[fi]) + "ELi1EE";
      const std::string sfx_c4 = "ILj" + std::to_string(kMoeFmts[fi]) + "ELi4EE";
      const std::string sfx_c8 = "ILj" + std::to_string(kMoeFmts[fi]) + "ELi8EE";
      if (!r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w13_situ_wmma128", sfx, moe_w13_wmma128[fi]) ||
          !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w13_situ_wmma64_bf16", sfx, moe_w13_wmma64_bf16[fi]) ||
          !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w13_situ_wmma64", sfx, moe_w13_wmma64[fi]) ||
          !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w13_situ_wmma", sfx, moe_w13_wmma16[fi]) ||
          !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w13_situ_fast", sfx, moe_w13_fast[fi]) ||
          !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w13_situ_fast_mc", sfx_c1, moe_w13_fast_c1[fi]) ||
          !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w13_situ_fast_mc", sfx_c4, moe_w13_fast_c4[fi]) ||
          !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w13_situ_fast_mc", sfx_c8, moe_w13_fast_c8[fi]) ||
          !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w2_wmma128x128", sfx, moe_w2_wmma128[fi]) ||
          !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w2_wmma64x128_bf16", sfx, moe_w2_wmma64_bf16[fi]) ||
          !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w2_wmma64x128", sfx, moe_w2_wmma64[fi]) ||
          !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w2_wmma", sfx, moe_w2_wmma16[fi]) ||
          !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w2_fast", sfx, moe_w2_fast[fi]) ||
          !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w2_fast_mc", sfx_c1, moe_w2_fast_c1[fi]) ||
          !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w2_fast_mc", sfx_c4, moe_w2_fast_c4[fi]) ||
          !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w2_fast_mc", sfx_c8, moe_w2_fast_c8[fi])) {
        return false;
      }
    }
    if (!r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w13_situ_wmma128_hoist_iq2s", "E", moe_w13_wmma128_hoist_iq2s) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w13_situ_wmma128_pack64_iq2s", "E", moe_w13_wmma128_pack64_iq2s) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w13_situ_wmma128_hoist_iq3s", "E", moe_w13_wmma128_hoist_iq3s) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w13_situ_wmma128_pack64_iq3s", "E", moe_w13_wmma128_pack64_iq3s) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w2_wmma128x128_hoist_iq2s", "E", moe_w2_wmma128_hoist_iq2s) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w2_wmma128x128_pack64_iq2s", "E", moe_w2_wmma128_pack64_iq2s) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w2_wmma128x128_hoist_iq3s", "E", moe_w2_wmma128_hoist_iq3s) ||
        !r("hip_gemm_moe", "hip_kernels", "k_vellum_moe_grouped_w2_wmma128x128_pack64_iq3s", "E", moe_w2_wmma128_pack64_iq3s)) {
      return false;
    }

    if (!r("", "hip_attn", "k_flash_attn_decode_split_part_gqa_f16", "ILi1E", flash_attn_decode_split_part_gqa_f16_mr1) ||
        !r("", "hip_attn", "k_flash_attn_decode_split_part_gqa_f16", "ILi4E", flash_attn_decode_split_part_gqa_f16) ||
        !r("", "hip_attn", "k_flash_attn_decode_split_part_gqa_tq", "ILi1ELi4E", flash_attn_decode_split_part_gqa_tq4_mr1) ||
        !r("", "hip_attn", "k_flash_attn_decode_split_part_gqa_tq", "ILi4ELi4E", flash_attn_decode_split_part_gqa_tq4) ||
        !r("", "hip_attn", "k_flash_attn_decode_split_part_gqa_tq", "ILi1ELi8E", flash_attn_decode_split_part_gqa_tq8_mr1) ||
        !r("", "hip_attn", "k_flash_attn_decode_split_part_gqa_tq", "ILi4ELi8E", flash_attn_decode_split_part_gqa_tq8) ||
        !r("", "hip_attn", "k_flash_attn_decode_wmma_gqa3_f16", "E", flash_attn_decode_wmma_gqa3_f16) ||
        !r("", "hip_attn", "k_flash_attn_decode_wmma_gqa3_tq", "ILi4E", flash_attn_decode_wmma_gqa3_tq4) ||
        !r("", "hip_attn", "k_flash_attn_decode_wmma_gqa3_tq", "ILi8E", flash_attn_decode_wmma_gqa3_tq8) ||
        !r("", "hip_attn", "k_flash_attn_global_split_reduce_wave32_f32", "E", flash_attn_global_split_reduce_wave32_f32) ||
        !r("", "hip_attn", "k_flash_attn_global_split_reduce_tq_wave32_f32", "E", flash_attn_global_split_reduce_tq_wave32_f32) ||
        !r("", "hip_attn", "k_flash_attn_inv_fwht_gate_f32", "E", flash_attn_inv_fwht_gate_f32) ||
        !r("", "hip_attn", "k_flash_attn_swa_wave32_f32", "E", flash_attn_swa_wave32_f32) ||
        !r("", "hip_attn", "k_flash_attn_global_split_part_wave32_f32", "E", flash_attn_global_split_part_wave32_f32) ||
        !r("", "hip_attn", "k_flash_attn_prefill_wmma_q64_dsplit_f16", "E", flash_attn_prefill_wmma_q64_dsplit_f16) ||
        !r("", "hip_attn", "k_flash_attn_prefill_gqa3_q32_dsplit_f16", "E", flash_attn_prefill_gqa3_q32_dsplit_f16) ||
        !r("", "hip_attn", "k_flash_attn_prefill_gqa3_q32_k64_swa_f16", "E", flash_attn_prefill_gqa3_q32_k64_swa_f16) ||
        !r("", "hip_attn", "k_flash_attn_prefill_gqa3_q32_k64_global_f16", "E", flash_attn_prefill_gqa3_q32_k64_global_f16) ||
        !r("", "hip_attn", "k_flash_attn_prefill_gqa3_q32_k64_global_tq", "ILi4E", flash_attn_prefill_gqa3_q32_k64_global_tq4) ||
        !r("", "hip_attn", "k_flash_attn_prefill_gqa3_q32_k64_global_tq", "ILi8E", flash_attn_prefill_gqa3_q32_k64_global_tq8) ||
        !r("", "hip_attn", "k_flash_attn_prefill_gqa3_q32_k64_swa_f16rb_f16", "E", flash_attn_prefill_gqa3_q32_k64_swa_f16rb_f16) ||
        !r("", "hip_attn", "k_flash_attn_prefill_gqa3_q32_k64_global_f16rb_f16", "E", flash_attn_prefill_gqa3_q32_k64_global_f16rb_f16)) {
      return false;
    }

    if (!r("hip_dspark", "hip_kernels", "k_dspark_fuse_taps_scatter_frnn_bf16", "E", dspark_fuse_taps_scatter_frnn_bf16) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_fuse_taps_rmsnorm_f32", "E", dspark_fuse_taps_rmsnorm_f32) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_ctx_kv_norm_rope_scatter_bf16", "E", dspark_ctx_kv_norm_rope_scatter_bf16) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_embed_interleave_norm_multi", "E", dspark_embed_interleave_norm_multi) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_split_qkv_norm_rope_multi", "E", dspark_split_qkv_norm_rope_multi) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_pair_attn_multi", "ILi1E", dspark_pair_attn_multi_1) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_pair_attn_multi", "ILi4E", dspark_pair_attn_multi_4) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_pair_attn_multi", "ILi8E", dspark_pair_attn_multi_8) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_pair_attn_multi", "ILi16E", dspark_pair_attn_multi_16) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_pair_attn_reduce", "ILi1E", dspark_pair_attn_reduce_1) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_pair_attn_reduce", "ILi4E", dspark_pair_attn_reduce_4) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_pair_attn_reduce", "ILi8E", dspark_pair_attn_reduce_8) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_pair_attn_reduce", "ILi16E", dspark_pair_attn_reduce_16) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_gather_draft_rows", "E", dspark_gather_draft_rows) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_init_markov_state", "E", dspark_init_markov_state) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_unembed_screen_q8_0_multi", "ILi4E", dspark_unembed_screen_q8_0_4) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_unembed_screen_q8_0_multi", "ILi8E", dspark_unembed_screen_q8_0_8) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_markov_gru_step_bf16", "E", dspark_markov_gru_step_bf16) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_markov_hidden_out_bf16", "E", dspark_markov_hidden_out_bf16) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_cand_rescore_q8_0_multi", "E", dspark_cand_rescore_q8_0_multi) ||
        !r("hip_dspark", "hip_kernels", "k_dspark_pick_step_multi", "E", dspark_pick_step_multi)) {
      return false;
    }
    return true;
  }
};

#if defined(ANNUL_HAS_CATALYST_AQL)
class CatalystBurstBuilder {
 public:
  CatalystBurstBuilder(
      catalyst::KfdRuntime& rt,
      const catalyst::HsacoModule& mod)
      : rt_(rt), mod_(mod), hidden_ctx_(rt.hidden_kernarg_context()) {
    staging_.reserve(1024u * 256u);
    dispatches_.reserve(1024u);
  }

  void clear() noexcept {
    staging_.clear();
    dispatches_.clear();
    err_.clear();
    ok_ = true;
  }

  [[nodiscard]] bool ok() const noexcept { return ok_; }
  [[nodiscard]] const std::string& err() const noexcept { return err_; }
  [[nodiscard]] bool empty() const noexcept { return dispatches_.empty(); }

  template <typename... Args>
  bool emit(
      const CatalystKernelInfo* kernel,
      uint32_t gx,
      uint32_t gy,
      uint32_t gz,
      uint16_t bx,
      uint16_t by,
      uint16_t bz,
      const Args&... args) {
    if (!ok_) return false;
    if (!kernel) {
      err_ = "CatalystBurstBuilder: null AqlKernelInfo pointer";
      ok_ = false;
      return false;
    }
    if (gx == 0u || gy == 0u || gz == 0u || bx == 0u || by == 0u || bz == 0u) {
      err_ = "CatalystBurstBuilder: zero grid or block dimension for " + kernel->name;
      ok_ = false;
      return false;
    }
    const size_t align = std::max<size_t>(256u, kernel->kernarg_segment_align);
    const size_t off = (staging_.size() + (align - 1u)) & ~(align - 1u);
    const size_t seg_sz = std::max<size_t>(kernel->kernarg_segment_size, 1u);
    staging_.resize(off + seg_sz, 0u);
    std::span<uint8_t> dst(staging_.data() + off, kernel->kernarg_segment_size);
    catalyst::KernargPacker packer(*kernel, dst);
    if (!push_all(packer, args...)) {
      ok_ = false;
      return false;
    }
    if (!packer.finalize(gx, gy, gz, bx, by, bz, err_, hidden_ctx_)) {
      ok_ = false;
      return false;
    }
    catalyst::AqlKernelDispatchPacket pkt{};
    if (!rt_.make_dispatch_packet(
            mod_, *kernel, /*kernarg_va=*/0ull, gx, gy, gz, bx, by, bz, pkt, err_)) {
      ok_ = false;
      return false;
    }
    dispatches_.push_back(catalyst::PrebakedDispatch{pkt, off, kernel->kernarg_segment_size});
    return true;
  }

  template <typename... Args>
  bool emit_nobarrier(
      const CatalystKernelInfo* kernel,
      uint32_t gx,
      uint32_t gy,
      uint32_t gz,
      uint16_t bx,
      uint16_t by,
      uint16_t bz,
      const Args&... args) {
    if (!emit(kernel, gx, gy, gz, bx, by, bz, args...)) return false;
    dispatches_.back().packet.header &= static_cast<uint16_t>(~(1u << 8u));
    return true;
  }

  [[nodiscard]] bool bake_into(catalyst::PrebakedAqlSequence& seq, std::string& err) {
    if (!ok_) {
      err = err_;
      return false;
    }
    if (dispatches_.empty()) {
      seq.dispatches.clear();
      return true;
    }
    const size_t slab_bytes = std::max<size_t>(staging_.size() + 4096u, 8192u);
    if (!rt_.alloc_coherent_uma(slab_bytes, 256u, seq.owned_kernarg_slab, err)) {
      return false;
    }
    std::memcpy(seq.owned_kernarg_slab.cpu_ptr, staging_.data(), staging_.size());
    if (seq.owned_kernarg_slab.size > staging_.size()) {
      std::memset(seq.owned_kernarg_slab.cpu_bytes() + staging_.size(), 0,
                  seq.owned_kernarg_slab.size - staging_.size());
    }
    std::atomic_thread_fence(std::memory_order_release);
    seq.bind_owned_slab();
    seq.dispatches = std::move(dispatches_);
    for (auto& d : seq.dispatches) {
      d.packet.kernarg_address = seq.slab_dev_va + d.kernarg_offset;
    }
    return seq.finalize_fence_scopes(rt_.batch_signal_va(), err);
  }

  [[nodiscard]] bool submit_direct(
      catalyst::KfdBuffer& scratch_slab,
      bool wait_completion,
      std::string& err) {
    if (!ok_) {
      err = err_;
      return false;
    }
    if (dispatches_.empty()) return true;
    if (!rt_.synchronize(err)) return false;
    const size_t need = std::max<size_t>(staging_.size() + 4096u, 8192u);
    if (!scratch_slab.valid() || scratch_slab.size < need) {
      rt_.free_buffer(scratch_slab);
      if (!rt_.alloc_coherent_uma(need, 256u, scratch_slab, err)) return false;
    }
    std::memcpy(scratch_slab.cpu_ptr, staging_.data(), staging_.size());
    if (scratch_slab.size > staging_.size()) {
      std::memset(scratch_slab.cpu_bytes() + staging_.size(), 0,
                  scratch_slab.size - staging_.size());
    }
    std::atomic_thread_fence(std::memory_order_release);
    std::vector<catalyst::AqlKernelDispatchPacket> pkts;
    pkts.reserve(dispatches_.size());
    for (const auto& d : dispatches_) {
      catalyst::AqlKernelDispatchPacket p = d.packet;
      p.kernarg_address = scratch_slab.va + d.kernarg_offset;
      pkts.push_back(p);
    }
    const size_t ring_cap = rt_.config().queue_ring_packets;
    size_t pos = 0;
    while (pos < pkts.size()) {
      const size_t chunk = std::min(ring_cap, pkts.size() - pos);
      const bool is_last = (pos + chunk == pkts.size());
      const bool wait_chunk = is_last ? wait_completion : true;
      if (!rt_.submit_raw_burst(
              std::span<catalyst::AqlKernelDispatchPacket>(pkts.data() + pos, chunk),
              wait_chunk,
              err)) {
        return false;
      }
      pos += chunk;
    }
    return true;
  }

 private:
  template <typename T>
  bool push_one(catalyst::KernargPacker& p, const T& v) {
    if constexpr (std::is_pointer_v<T>) {
      return p.push_ptr(reinterpret_cast<uint64_t>(v), err_);
    } else if constexpr (std::is_same_v<T, std::nullptr_t>) {
      return p.push_ptr(0ull, err_);
    } else {
      return p.push<T>(v, err_);
    }
  }

  bool push_all(catalyst::KernargPacker&) noexcept { return true; }

  template <typename First, typename... Rest>
  bool push_all(catalyst::KernargPacker& p, const First& f, const Rest&... rest) {
    return push_one(p, f) && push_all(p, rest...);
  }

  catalyst::KfdRuntime& rt_;
  const catalyst::HsacoModule& mod_;
  catalyst::HiddenKernargContext hidden_ctx_{};
  std::vector<uint8_t> staging_{};
  std::vector<catalyst::PrebakedDispatch> dispatches_{};
  std::string err_{};
  bool ok_ = true;
};
#else  // defined(ANNUL_HAS_CATALYST_CUDA)
class CatalystBurstBuilder {
 public:
  CatalystBurstBuilder(catalyst_cuda::CudaRuntime& rt, const catalyst_cuda::CudaModule& mod) noexcept
      : rt_(rt), mod_(mod) {
    (void)mod_;
  }

  void clear() noexcept {
    arg_blob_.clear();
    arg_offsets_.clear();
    dispatches_.clear();
    err_.clear();
    ok_ = true;
  }

  [[nodiscard]] bool ok() const noexcept { return ok_; }
  [[nodiscard]] const std::string& err() const noexcept { return err_; }
  [[nodiscard]] bool empty() const noexcept { return dispatches_.empty(); }

  template <typename... Args>
  bool emit(
      const catalyst_cuda::CudaKernelInfo* kernel,
      uint32_t gx,
      uint32_t gy,
      uint32_t gz,
      uint16_t bx,
      uint16_t by,
      uint16_t bz,
      const Args&... args) {
    if (!ok_) return false;
    if (!kernel || !kernel->func) {
      err_ = "CatalystBurstBuilder(CUDA): null CudaKernelInfo pointer";
      ok_ = false;
      return false;
    }
    if (gx == 0u || gy == 0u || gz == 0u || bx == 0u || by == 0u || bz == 0u) {
      err_ = "CatalystBurstBuilder(CUDA): zero grid or block dimension for " + kernel->name;
      ok_ = false;
      return false;
    }
    catalyst_cuda::CudaDispatch d{};
    d.kernel = kernel;
    d.gx = gx;
    d.gy = gy;
    d.gz = gz;
    d.bx = bx;
    d.by = by;
    d.bz = bz;
    d.arg_data_offset = static_cast<uint32_t>(arg_blob_.size());
    d.arg_offsets_begin = static_cast<uint32_t>(arg_offsets_.size());
    push_all(args...);
    d.arg_count = static_cast<uint32_t>(arg_offsets_.size()) - d.arg_offsets_begin;
    dispatches_.push_back(d);
    return true;
  }

  template <typename... Args>
  bool emit_nobarrier(
      const catalyst_cuda::CudaKernelInfo* kernel,
      uint32_t gx,
      uint32_t gy,
      uint32_t gz,
      uint16_t bx,
      uint16_t by,
      uint16_t bz,
      const Args&... args) {
    return emit(kernel, gx, gy, gz, bx, by, bz, args...);
  }

  [[nodiscard]] bool bake_into(catalyst_cuda::PrebakedCudaSequence& seq, std::string& err) {
    if (!ok_) {
      err = err_;
      return false;
    }
    seq.dispatches = std::move(dispatches_);
    seq.arg_blob = std::move(arg_blob_);
    seq.arg_offsets = std::move(arg_offsets_);
    return rt_.capture_sequence(seq, err);
  }

  [[nodiscard]] bool submit_direct(
      int /*unused_scratch*/, bool wait_completion, std::string& err) {
    if (!ok_) {
      err = err_;
      return false;
    }
    if (dispatches_.empty()) return true;
    if (!rt_.ensure_context()) {
      err = "CatalystBurstBuilder(CUDA): context unavailable";
      return false;
    }
    std::vector<void*> ptrs;
    for (const auto& d : dispatches_) {
      ptrs.resize(d.arg_count);
      for (uint32_t i = 0; i < d.arg_count; ++i) {
        ptrs[i] = arg_blob_.data() + arg_offsets_[d.arg_offsets_begin + i];
      }
      if (!rt_.launch_raw(*d.kernel, d.gx, d.gy, d.gz, d.bx, d.by, d.bz, ptrs.data(), err)) {
        return false;
      }
    }
    return wait_completion ? rt_.synchronize(err) : true;
  }

 private:
  template <typename T>
  void push_one(const T& v) {
    if constexpr (std::is_same_v<T, std::nullptr_t>) {
      const uint64_t zero = 0ull;
      push_raw(&zero, sizeof(zero), alignof(uint64_t));
    } else if constexpr (std::is_pointer_v<T>) {
      const uint64_t p = reinterpret_cast<uint64_t>(v);
      push_raw(&p, sizeof(p), alignof(uint64_t));
    } else {
      push_raw(&v, sizeof(T), alignof(T));
    }
  }

  void push_raw(const void* data, size_t sz, size_t al) {
    const size_t align = std::max<size_t>(al, 1u);
    const size_t off = (arg_blob_.size() + (align - 1u)) & ~(align - 1u);
    arg_blob_.resize(off + sz);
    std::memcpy(arg_blob_.data() + off, data, sz);
    arg_offsets_.push_back(static_cast<uint32_t>(off));
  }

  void push_all() noexcept {}
  template <typename First, typename... Rest>
  void push_all(const First& f, const Rest&... rest) {
    push_one(f);
    push_all(rest...);
  }

  catalyst_cuda::CudaRuntime& rt_;
  const catalyst_cuda::CudaModule& mod_;
  std::vector<uint8_t> arg_blob_{};
  std::vector<uint32_t> arg_offsets_{};
  std::vector<catalyst_cuda::CudaDispatch> dispatches_{};
  std::string err_{};
  bool ok_ = true;
};
#endif

[[nodiscard]] inline std::string resolve_catalyst_hsaco_path(
    const VellumHipInitOptions& options, std::string& err) {
  std::vector<std::string> searched;
  if (!options.catalyst_hsaco_path.empty()) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(options.catalyst_hsaco_path, ec)) {
      return options.catalyst_hsaco_path;
    }
    err = "Catalyst-AQL HSACO not found at options.catalyst_hsaco_path: " +
          options.catalyst_hsaco_path;
    return {};
  }
  if (const char* env_p = std::getenv("ANNUL_CATALYST_HSACO"); env_p && *env_p) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(env_p, ec)) {
      return std::string(env_p);
    }
    err = "Catalyst-AQL HSACO not found at ANNUL_CATALYST_HSACO: " + std::string(env_p);
    return {};
  }
  char exe_buf[4096]{};
  const ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1u);
  if (n > 0) {
    exe_buf[n] = '\0';
    const std::filesystem::path exe_dir = std::filesystem::path(exe_buf).parent_path();
    const std::array<std::filesystem::path, 2> candidates{
        exe_dir / "vellum_gfx1151.hsaco",
        exe_dir / "build" / "vellum_gfx1151.hsaco",
    };
    for (const auto& c : candidates) {
      std::error_code ec;
      if (std::filesystem::is_regular_file(c, ec)) {
        return c.string();
      }
      searched.push_back(c.string());
    }
  }
  err = "Catalyst-AQL HSACO not found (checked options.catalyst_hsaco_path, "
        "ANNUL_CATALYST_HSACO";
  for (const auto& s : searched) {
    err += ", " + s;
  }
  err += ")";
  return {};
}

#if defined(ANNUL_HAS_CATALYST_CUDA)
[[nodiscard]] inline std::string resolve_catalyst_cubin_path(
    const VellumHipInitOptions& options, std::string& err) {
  std::vector<std::string> searched;
  if (!options.catalyst_hsaco_path.empty()) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(options.catalyst_hsaco_path, ec)) {
      return options.catalyst_hsaco_path;
    }
    err = "Catalyst-CUDA CUBIN not found at options.catalyst_hsaco_path: " +
          options.catalyst_hsaco_path;
    return {};
  }
  if (const char* env_p = std::getenv("ANNUL_CATALYST_CUBIN"); env_p && *env_p) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(env_p, ec)) {
      return std::string(env_p);
    }
    err = "Catalyst-CUDA CUBIN not found at ANNUL_CATALYST_CUBIN: " + std::string(env_p);
    return {};
  }
  char exe_buf[4096]{};
  const ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1u);
  if (n > 0) {
    exe_buf[n] = '\0';
    const std::filesystem::path exe_dir = std::filesystem::path(exe_buf).parent_path();
    const std::array<std::filesystem::path, 2> candidates{
        exe_dir / "vellum_sm86.cubin",
        exe_dir / "build" / "vellum_sm86.cubin",
    };
    for (const auto& c : candidates) {
      std::error_code ec;
      if (std::filesystem::is_regular_file(c, ec)) {
        return c.string();
      }
      searched.push_back(c.string());
    }
  }
  err = "Catalyst-CUDA CUBIN not found (checked options.catalyst_hsaco_path, ANNUL_CATALYST_CUBIN";
  for (const auto& s : searched) err += ", " + s;
  err += ")";
  return {};
}
#endif

}  // namespace detail
#endif  // ANNUL_HAS_CATALYST_BACKEND

#define VELLUM_HIP_K2(fn, a, b) fn<a, b>
#if ANNUL_HAS_CATALYST_BACKEND
#define VELLUM_GPU_LAUNCH(cat_field, hip_fn, gx, gy, gz, bx, by, bz, ...)                  \
  (void)active_burst_->emit(k_.cat_field,                                                  \
                            static_cast<uint32_t>(gx), static_cast<uint32_t>(gy),          \
                            static_cast<uint32_t>(gz), static_cast<uint16_t>(bx),          \
                            static_cast<uint16_t>(by), static_cast<uint16_t>(bz),          \
                            __VA_ARGS__)
#define VELLUM_GPU_LAUNCH_CONCURRENT(cat_field, hip_fn, gx, gy, gz, bx, by, bz, ...)       \
  (void)active_burst_->emit_nobarrier(k_.cat_field,                                        \
                                      static_cast<uint32_t>(gx), static_cast<uint32_t>(gy),\
                                      static_cast<uint32_t>(gz), static_cast<uint16_t>(bx),\
                                      static_cast<uint16_t>(by), static_cast<uint16_t>(bz),\
                                      __VA_ARGS__)
#elif ANNUL_VELLUM_LEGACY_HIP
#define VELLUM_GPU_LAUNCH(cat_field, hip_fn, gx, gy, gz, bx, by, bz, ...)                  \
  hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_fn),                                              \
                     dim3(static_cast<uint32_t>(gx), static_cast<uint32_t>(gy),            \
                          static_cast<uint32_t>(gz)),                                      \
                     dim3(static_cast<uint16_t>(bx), static_cast<uint16_t>(by),            \
                          static_cast<uint16_t>(bz)),                                      \
                     0, hip_stream_, __VA_ARGS__)
#define VELLUM_GPU_LAUNCH_CONCURRENT(cat_field, hip_fn, gx, gy, gz, bx, by, bz, ...)       \
  VELLUM_GPU_LAUNCH(cat_field, hip_fn, gx, gy, gz, bx, by, bz, __VA_ARGS__)
#endif

class VellumHipEngine final : public VellumHipBackend {
 public:
  VellumHipEngine() = default;
  ~VellumHipEngine() override { shutdown(); }

  VellumHipEngine(const VellumHipEngine&) = delete;
  VellumHipEngine& operator=(const VellumHipEngine&) = delete;

  bool init(const VellumHipInitOptions& options, std::string& err) override {
    if (options.max_slots < 1 || options.max_slots > kVellumMaxSlots) {
      err = "VellumHipEngine::init: max_slots must be in [1, " +
            std::to_string(kVellumMaxSlots) + "]";
      return false;
    }
    if (options.kv_page_tokens <= 0 || (options.swa_ring_tokens % options.kv_page_tokens) != 0) {
      err = "VellumHipEngine::init: swa_ring_tokens must be a positive multiple of kv_page_tokens";
      return false;
    }
    opts_ = options;
    if (const char* kvq = std::getenv("ANNUL_KV_QUANT"); kvq && *kvq) {
      const std::string_view v(kvq);
      if (v == "tq4" || v == "TQ4" || v == "q4" || v == "4") {
        opts_.global_kv_quant = tq_kv::VellumKvQuantMode::TQ4;
      } else if (v == "tq8" || v == "TQ8" || v == "q8_0" || v == "q8" || v == "8") {
        opts_.global_kv_quant = tq_kv::VellumKvQuantMode::TQ8;
      } else if (v == "fp16" || v == "FP16" || v == "16") {
        opts_.global_kv_quant = tq_kv::VellumKvQuantMode::FP16;
      }
    }
    dev_info_ = {};
    dev_info_.device_ordinal = options.device_ordinal;
    dev_info_.wavefront_size = 32;
    upload_stats_ = {};
    last_repack_receipt_ = {};

#if ANNUL_VELLUM_LEGACY_HIP
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) == hipSuccess &&
        options.device_ordinal >= 0 && options.device_ordinal < dev_count) {
      hipDeviceProp_t prop{};
      if (hipSetDevice(options.device_ordinal) == hipSuccess &&
          hipGetDeviceProperties(&prop, options.device_ordinal) == hipSuccess) {
        dev_info_.gcn_arch_name = prop.gcnArchName;
        dev_info_.compute_units = prop.multiProcessorCount;
        dev_info_.wavefront_size = prop.warpSize > 0 ? prop.warpSize : 32;
        dev_info_.is_uma = (prop.integrated != 0);
        dev_info_.total_vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
        if (hipStreamCreateWithFlags(&hip_stream_, hipStreamNonBlocking) == hipSuccess) {
          hip_device_active_ = true;
        }
      }
    }
#endif
    if (!hip_device_active_) {
      dev_info_.gcn_arch_name = "host-reference";
      dev_info_.compute_units = 1;
      dev_info_.is_uma = true;
    }

    hip_arena::UmaSlabArenaConfig arena_cfg{};
    arena_cfg.slab_bytes = options.uma_slab_bytes;
    arena_cfg.max_total_bytes = 112ull * 1024ull * 1024ull * 1024ull;
    arena_cfg.coherent_uma = true;
#if ANNUL_VELLUM_LEGACY_HIP
    if (hip_device_active_) {
      uma_arena_ = std::make_unique<hip_arena::UmaSlabArena>(
          arena_cfg, hip_arena::make_hip_uma_ops());
    } else {
      arena_cfg.slab_bytes = std::min<size_t>(options.uma_slab_bytes, 64ull * 1024ull * 1024ull);
      uma_arena_ = std::make_unique<hip_arena::UmaSlabArena>(
          arena_cfg, hip_arena::make_host_uma_ops());
    }
#else
    arena_cfg.slab_bytes = std::min<size_t>(options.uma_slab_bytes, 64ull * 1024ull * 1024ull);
    uma_arena_ = std::make_unique<hip_arena::UmaSlabArena>(
        arena_cfg, hip_arena::make_host_uma_ops());
#endif

#if ANNUL_HAS_CATALYST_BACKEND
    if (!options.catalyst_hsaco_path.empty()) {
      if (!ensure_catalyst_device_active(err)) {
        return false;
      }
    }
#endif

    initialized_ = true;
    return true;
  }

  // Optional external GGUF IQ2_S/IQ3_S codebook injection (defaults to clean-room
  // algorithmic E8 / 4D-odd lattice codebooks from e8_lattice_quant.hpp).
  void set_iq_codebooks(
      std::span<const uint64_t, quant::kIq2SCodebookSize> iq2s,
      std::span<const uint32_t, quant::kIq3SCodebookSize> iq3s) noexcept {
    iq2s_cb_ = iq2s;
    iq3s_cb_ = iq3s;
  }

  bool load_model(std::string_view gguf_path, std::string& err) override {
    if (!initialized_) {
      err = "VellumHipEngine::load_model: init() must be called first";
      return false;
    }
    try {
      model_doc_ = std::make_unique<GgufDocument>(GgufDocument::open(std::string(gguf_path)));
      gguf_model_ = std::make_unique<VellumModelWeights>(
          bind_vellum_model_weights(*model_doc_));
      arch_ = gguf_model_->config.arch;
      // Reserve 1024 extra tokens above swa_window (= 2048) so speculative-verify and
      // multi-turn park/reuse rollback up to 1024 generated tokens never overwrite live SWA KV!
      const int32_t min_safe_swa_ring =
          ((arch_.swa_window + 1024 + opts_.kv_page_tokens - 1) /
           opts_.kv_page_tokens) * opts_.kv_page_tokens;
      arch_.swa_ring = std::max(opts_.swa_ring_tokens, min_safe_swa_ring);
      synthetic_model_.reset();
      rebuild_visit_table_from_arch();
#if ANNUL_HAS_CATALYST_BACKEND
      if (!ensure_catalyst_device_active(err)) return false;
#endif
      if (!init_runtime_pools(false, err)) return false;
      if (!upload_gguf_model_to_arena(*gguf_model_, err)) return false;
      model_loaded_ = true;
      return true;
    } catch (const std::exception& ex) {
      err = std::string("VellumHipEngine::load_model: ") + ex.what();
      return false;
    }
  }

  bool load_dspark(std::string_view dspark_gguf_path, std::string& err) override {
    if (!initialized_) {
      err = "VellumHipEngine::load_dspark: init() must be called first";
      return false;
    }
    try {
      dspark_doc_ = std::make_unique<GgufDocument>(
          GgufDocument::open(std::string(dspark_gguf_path)));
      gguf_dspark_ = std::make_unique<VellumDSparkWeights>(
          bind_vellum_dspark_weights(*dspark_doc_));
      dspark_arch_ = gguf_dspark_->config.arch;
      synthetic_dspark_.reset();
      init_dspark_slots(std::min(opts_.max_ctx_per_slot, 65536));
      if (!upload_gguf_dspark_to_arena(*gguf_dspark_, err)) return false;
      dspark_loaded_ = true;
      return true;
    } catch (const std::exception& ex) {
      err = std::string("VellumHipEngine::load_dspark: ") + ex.what();
      return false;
    }
  }

  // Host-testable synthetic model loader (allocates data-backed FP16 KV pools).
  bool load_synthetic_model(const VellumSyntheticModelSpec& spec, std::string& err) {
    if (!initialized_) {
      err = "VellumHipEngine::load_synthetic_model: init() must be called first";
      return false;
    }
    if (!spec.arch.valid() || spec.layers.empty() || !spec.token_embd_bf16 ||
        !spec.output_weight) {
      err = "VellumHipEngine::load_synthetic_model: invalid model specification";
      return false;
    }
    arch_ = spec.arch;
    synthetic_model_ = spec;
    gguf_model_.reset();
    model_doc_.reset();
    rebuild_visit_table_from_synthetic(spec);
    if (!init_runtime_pools(true, err)) return false;
    model_loaded_ = true;
    return true;
  }

  bool load_synthetic_dspark(
      const hip_dspark::DSparkWeightsView& weights,
      int32_t dspark_slot_max_ctx,
      std::string& err) {
    if (!initialized_) {
      err = "VellumHipEngine::load_synthetic_dspark: init() must be called first";
      return false;
    }
    if (!weights.embed_bf16 || !weights.unembed_bf16 || !weights.mask_embed ||
        !weights.ctx_fc_bf16) {
      err = "VellumHipEngine::load_synthetic_dspark: missing required DSpark weight pointers";
      return false;
    }
    dspark_arch_ = weights.cfg;
    synthetic_dspark_ = weights;
    gguf_dspark_.reset();
    dspark_doc_.reset();
    init_dspark_slots(dspark_slot_max_ctx);
    dspark_loaded_ = true;
    return true;
  }

  void shutdown() noexcept override {
    invalidate_graphs();
#if ANNUL_HAS_CATALYST_BACKEND
    cat_fwd_graph_cache_.invalidate_all();
    cat_dspark_graph_cache_.invalidate_all();
#endif
#if ANNUL_VELLUM_LEGACY_HIP
    hip_fwd_graph_cache_.invalidate_all();
    hip_dspark_graph_cache_.invalidate_all();
    if (hip_stream_) {
      (void)hipStreamDestroy(hip_stream_);
      hip_stream_ = nullptr;
    }
    hip_device_active_ = false;
#endif
    dev_model_ = {};
    dev_dspark_ = {};
    dev_scratch_ = {};
    dev_kv_ = {};
    dev_iq2s_cb_ = {};
    dev_iq3s_cb_ = {};
    kv_mgr_.reset();
    sconv_k_.reset();
    sconv_v_.reset();
    sconv_post_attn_.reset();
    sconv_post_ffn_.reset();
    trace_k_.reset();
    trace_v_.reset();
    trace_post_attn_.reset();
    trace_post_ffn_.reset();
    dspark_slots_.clear();
    uma_arena_.reset();
#if defined(ANNUL_HAS_CATALYST_AQL)
    if (kfd_rt_ && kfd_rt_->is_initialized()) {
      kfd_rt_->free_buffer(direct_kernarg_slab_);
      kfd_rt_->unload_hsaco(hsaco_mod_);
      kfd_rt_->shutdown();
    }
    kfd_rt_.reset();
    k_ = {};
    hip_device_active_ = false;
#elif defined(ANNUL_HAS_CATALYST_CUDA)
    if (cuda_rt_ && cuda_rt_->is_initialized()) {
      cuda_rt_->unload_module(cuda_mod_);
      cuda_rt_->shutdown();
    }
    cuda_rt_.reset();
    k_ = {};
    hip_device_active_ = false;
#endif
    gguf_model_.reset();
    gguf_dspark_.reset();
    model_doc_.reset();
    dspark_doc_.reset();
    synthetic_model_.reset();
    synthetic_dspark_.reset();
    model_loaded_ = false;
    dspark_loaded_ = false;
    initialized_ = false;
  }

  [[nodiscard]] const VellumArchConfig& arch() const noexcept override { return arch_; }
  [[nodiscard]] const VellumDSparkConfig& dspark_arch() const noexcept override {
    return dspark_arch_;
  }
  [[nodiscard]] const VellumHipDeviceInfo& device_info() const noexcept override {
    return dev_info_;
  }
  [[nodiscard]] bool dspark_ready() const noexcept override { return dspark_loaded_; }
  [[nodiscard]] bool hip_device_active() const noexcept { return hip_device_active_; }
  [[nodiscard]] const VellumDeviceUploadStats& upload_stats() const noexcept {
    return upload_stats_;
  }
  [[nodiscard]] const hip_arena::KvRepackReceipt& last_repack_receipt() const noexcept {
    return last_repack_receipt_;
  }

  bool alloc_slot(int32_t slot, int32_t max_ctx, uint64_t scope_id, std::string& err) override {
    if (!kv_mgr_) {
      err = "VellumHipEngine::alloc_slot: model not loaded";
      return false;
    }
    if (!kv_mgr_->alloc_slot(slot, max_ctx, scope_id, err)) return false;
    wipe_slot_auxiliary(slot);
    sync_ptr_gen();
    return true;
  }

  bool reset_slot(int32_t slot, uint64_t new_scope_id, std::string& err) override {
    if (!kv_mgr_) {
      err = "VellumHipEngine::reset_slot: model not loaded";
      return false;
    }
    if (!kv_mgr_->reset_slot_for_scope(slot, new_scope_id, err)) return false;
    wipe_slot_auxiliary(slot);
    sync_ptr_gen();
    return true;
  }

  void free_slot(int32_t slot) noexcept override {
    if (!kv_mgr_) return;
    kv_mgr_->free_slot(slot);
    wipe_slot_auxiliary(slot);
    sync_ptr_gen();
  }

  [[nodiscard]] VellumSlotState slot_state(int32_t slot) const noexcept override {
    if (!kv_mgr_) return {};
    return kv_mgr_->slot_state(slot);
  }

  bool snapshot_slot(int32_t slot, std::string& err) override {
    if (!kv_mgr_) {
      err = "VellumHipEngine::snapshot_slot: model not loaded";
      return false;
    }
    if (!kv_mgr_->snapshot_slot(slot, kVellumMaxDecodeRowsPerOwner, err)) return false;
    if (sconv_k_) sconv_k_->snapshot_slot(slot);
    if (sconv_v_) sconv_v_->snapshot_slot(slot);
    if (sconv_post_attn_) sconv_post_attn_->snapshot_slot(slot);
    if (sconv_post_ffn_) sconv_post_ffn_->snapshot_slot(slot);
    return true;
  }

  bool commit_slot(int32_t slot, int32_t accepted_tokens, std::string& err) override {
    if (!kv_mgr_) {
      err = "VellumHipEngine::commit_slot: model not loaded";
      return false;
    }
    const VellumSlotState pre = kv_mgr_->slot_state(slot);
    if (!pre.has_snapshot) {
      err = "VellumHipEngine::commit_slot: no active snapshot on slot";
      return false;
    }
    if (!kv_mgr_->commit_slot(slot, accepted_tokens, err)) return false;
    const auto commit_sc = [&](hip_arena::VellumShortConvHistoryPool* pool,
                               hip_ops::ShortConvVisitTrace* trace) {
      if (!pool) return;
      if (accepted_tokens == 0) {
        (void)pool->rollback_slot(slot);
      } else if (trace) {
        (void)trace->commit_to_pool(slot, accepted_tokens, *pool);
      } else {
        (void)pool->commit_slot(slot, accepted_tokens);
      }
    };
    commit_sc(sconv_k_.get(), trace_k_.get());
    commit_sc(sconv_v_.get(), trace_v_.get());
    commit_sc(sconv_post_attn_.get(), trace_post_attn_.get());
    commit_sc(sconv_post_ffn_.get(), trace_post_ffn_.get());
#if ANNUL_VELLUM_HAS_GPU
    if (hip_device_active_ && dev_kv_.allocated && accepted_tokens >= 0 && accepted_tokens <= 4) {
      const int32_t nv = std::max(1, arch_.n_visits);
      const int32_t kv_dim = arch_.n_kv_heads * arch_.head_dim;
      const int32_t D = arch_.hidden;
      const int32_t acc_idx = accepted_tokens;
#if ANNUL_HAS_CATALYST_BACKEND
      auto cb = make_catalyst_burst();
      active_burst_ = &cb;
#endif
      auto dev_commit = [&](hip_arena::UmaSlice& live, const hip_arena::UmaSlice& tr, int32_t ch) {
        VELLUM_GPU_LAUNCH(
            shortconv_commit_trace, engine_hip_kernels::k_engine_shortconv_commit_trace,
            (ch + 255) / 256, nv, 1, 256, 1, 1,
            static_cast<uint16_t*>(live.dev_ptr),
            static_cast<const uint16_t*>(tr.dev_ptr),
            slot, nv, acc_idx, ch);
      };
      dev_commit(dev_kv_.sconv_k_live, dev_kv_.sconv_k_trace, kv_dim);
      dev_commit(dev_kv_.sconv_v_live, dev_kv_.sconv_v_trace, kv_dim);
      dev_commit(dev_kv_.sconv_pa_live, dev_kv_.sconv_pa_trace, D);
      dev_commit(dev_kv_.sconv_pf_live, dev_kv_.sconv_pf_trace, D);
#if ANNUL_HAS_CATALYST_BACKEND
      active_burst_ = nullptr;
      if (!cb.submit_direct(direct_kernarg_slab_, false, err)) return false;
#endif
    }
#endif
    const int32_t committed_len = pre.snap_seq_len + accepted_tokens;
    if (slot >= 0 && static_cast<size_t>(slot) < dspark_slots_.size()) {
      dspark_slots_[static_cast<size_t>(slot)].ctx_len =
          std::min(dspark_slots_[static_cast<size_t>(slot)].ctx_len, committed_len);
    }
    return true;
  }

  bool save_seal_checkpoint(int32_t slot, int32_t seq_len, std::string& err) override {
    if (slot < 0 || slot >= opts_.max_slots) {
      err = "VellumHipEngine::save_seal_checkpoint: slot out of range";
      return false;
    }
#if ANNUL_VELLUM_HAS_GPU
    if (hip_device_active_ && dev_kv_.allocated && dev_kv_.sconv_k_sealed.valid) {
      const size_t nv = static_cast<size_t>(std::max(1, arch_.n_visits));
      const size_t kv_dim = static_cast<size_t>(arch_.n_kv_heads) * static_cast<size_t>(arch_.head_dim);
      const size_t D = static_cast<size_t>(arch_.hidden);
      const size_t slot_kv_bytes = nv * 3u * kv_dim * sizeof(uint16_t);
      const size_t slot_d_bytes = nv * 3u * D * sizeof(uint16_t);
      const size_t off_kv = static_cast<size_t>(slot) * slot_kv_bytes;
      const size_t off_d = static_cast<size_t>(slot) * slot_d_bytes;
#if ANNUL_HAS_CATALYST_BACKEND
      auto cb = make_catalyst_burst();
      active_burst_ = &cb;
#endif
      auto copy_slot = [&](const hip_arena::UmaSlice& src, hip_arena::UmaSlice& dst,
                           size_t off, size_t nbytes) {
#if ANNUL_HAS_CATALYST_BACKEND
        emit_copy_u16(
            reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(src.dev_ptr) + off),
            reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(dst.dev_ptr) + off),
            nbytes / sizeof(uint16_t));
#else
        (void)hipMemcpyAsync(static_cast<uint8_t*>(dst.dev_ptr) + off,
                             static_cast<const uint8_t*>(src.dev_ptr) + off,
                             nbytes, hipMemcpyDeviceToDevice, hip_stream_);
#endif
      };
      copy_slot(dev_kv_.sconv_k_live, dev_kv_.sconv_k_sealed, off_kv, slot_kv_bytes);
      copy_slot(dev_kv_.sconv_v_live, dev_kv_.sconv_v_sealed, off_kv, slot_kv_bytes);
      copy_slot(dev_kv_.sconv_pa_live, dev_kv_.sconv_pa_sealed, off_d, slot_d_bytes);
      copy_slot(dev_kv_.sconv_pf_live, dev_kv_.sconv_pf_sealed, off_d, slot_d_bytes);
#if ANNUL_HAS_CATALYST_BACKEND
      active_burst_ = nullptr;
      if (!cb.submit_direct(direct_kernarg_slab_, false, err)) return false;
#endif
      dev_kv_.sealed_seq_len[static_cast<size_t>(slot)] = seq_len;
    }
#else
    (void)seq_len;
    (void)err;
#endif
    return true;
  }

  bool rollback_slot(int32_t slot, int32_t target_seq_len, std::string& err) override {
    if (!kv_mgr_) {
      err = "VellumHipEngine::rollback_slot: model not loaded";
      return false;
    }
    const VellumSlotState pre = kv_mgr_->slot_state(slot);
    if (pre.has_snapshot && target_seq_len == pre.snap_seq_len) {
      return commit_slot(slot, 0, err);
    }
#if ANNUL_VELLUM_HAS_GPU
    if (hip_device_active_ && dev_kv_.allocated && slot >= 0 && slot < opts_.max_slots) {
      if (target_seq_len < pre.seq_len) {
        const int32_t sealed_len = dev_kv_.sealed_seq_len[static_cast<size_t>(slot)];
        const int32_t delta = pre.seq_len - target_seq_len;
        const int32_t swa_guard = arch_.swa_ring - arch_.swa_window;
        if (target_seq_len != sealed_len || !dev_kv_.sconv_k_sealed.valid || delta > swa_guard) {
          err = "VellumHipEngine::rollback_slot: target_seq_len does not match seal checkpoint or exceeds SWA guard";
          return false;
        }
        const size_t nv = static_cast<size_t>(std::max(1, arch_.n_visits));
        const size_t kv_dim = static_cast<size_t>(arch_.n_kv_heads) * static_cast<size_t>(arch_.head_dim);
        const size_t D = static_cast<size_t>(arch_.hidden);
        const size_t slot_kv_bytes = nv * 3u * kv_dim * sizeof(uint16_t);
        const size_t slot_d_bytes = nv * 3u * D * sizeof(uint16_t);
        const size_t off_kv = static_cast<size_t>(slot) * slot_kv_bytes;
        const size_t off_d = static_cast<size_t>(slot) * slot_d_bytes;
#if ANNUL_HAS_CATALYST_BACKEND
        auto cb = make_catalyst_burst();
        active_burst_ = &cb;
#endif
        auto restore_slot = [&](const hip_arena::UmaSlice& src, hip_arena::UmaSlice& dst,
                                size_t off, size_t nbytes) {
#if ANNUL_HAS_CATALYST_BACKEND
          emit_copy_u16(
              reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(src.dev_ptr) + off),
              reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(dst.dev_ptr) + off),
              nbytes / sizeof(uint16_t));
#else
          (void)hipMemcpyAsync(static_cast<uint8_t*>(dst.dev_ptr) + off,
                               static_cast<const uint8_t*>(src.dev_ptr) + off,
                               nbytes, hipMemcpyDeviceToDevice, hip_stream_);
#endif
        };
        restore_slot(dev_kv_.sconv_k_sealed, dev_kv_.sconv_k_live, off_kv, slot_kv_bytes);
        restore_slot(dev_kv_.sconv_v_sealed, dev_kv_.sconv_v_live, off_kv, slot_kv_bytes);
        restore_slot(dev_kv_.sconv_pa_sealed, dev_kv_.sconv_pa_live, off_d, slot_d_bytes);
        restore_slot(dev_kv_.sconv_pf_sealed, dev_kv_.sconv_pf_live, off_d, slot_d_bytes);
#if ANNUL_HAS_CATALYST_BACKEND
        active_burst_ = nullptr;
        if (!cb.submit_direct(direct_kernarg_slab_, false, err)) return false;
#endif
      }
    }
#endif
    if (!kv_mgr_->rollback_slot(slot, target_seq_len, err)) return false;
    if (slot >= 0 && static_cast<size_t>(slot) < dspark_slots_.size()) {
      dspark_slots_[static_cast<size_t>(slot)].ctx_len =
          std::min(dspark_slots_[static_cast<size_t>(slot)].ctx_len, target_seq_len);
    }
    return true;
  }

  bool forward_mixed_frame(
      const VellumMixedFrame& frame,
      VellumForwardOutput& out,
      std::string& err) override {
    if (!model_loaded_ || !kv_mgr_) {
      err = "VellumHipEngine::forward_mixed_frame: model not loaded";
      return false;
    }
    if (!frame.validate(opts_.max_slots)) {
      err = "VellumHipEngine::forward_mixed_frame: invalid VellumMixedFrame";
      return false;
    }
    const int32_t logit_rows = frame.total_logit_rows();
    const size_t need_logits =
        static_cast<size_t>(logit_rows) * static_cast<size_t>(arch_.vocab_size);
    if (out.logits.size() < need_logits) {
      err = "VellumHipEngine::forward_mixed_frame: output logits buffer too small";
      return false;
    }

    // Validate slot positions and ensure global KV capacity for every owner span.
    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<size_t>(i)];
      const auto st = kv_mgr_->slot_state(d.slot);
      if (!st.allocated) {
        err = "VellumHipEngine::forward_mixed_frame: decode slot not allocated";
        return false;
      }
      const int32_t expected_pos = d.speculative_verify ? st.snap_seq_len : st.seq_len;
      if (d.speculative_verify && !st.has_snapshot) {
        err = "VellumHipEngine::forward_mixed_frame: verify span requires active snapshot";
        return false;
      }
      if (d.first_pos != expected_pos) {
        err = "VellumHipEngine::forward_mixed_frame: decode first_pos mismatch";
        return false;
      }
      if (!kv_mgr_->ensure_global_capacity(d.slot, d.first_pos + d.n_rows, err)) return false;
    }
    for (int32_t i = 0; i < frame.prefill_owners; ++i) {
      const auto& p = frame.prefill[static_cast<size_t>(i)];
      const auto st = kv_mgr_->slot_state(p.slot);
      if (!st.allocated || st.seq_len != p.first_pos) {
        err = "VellumHipEngine::forward_mixed_frame: prefill slot/pos mismatch";
        return false;
      }
      if (!kv_mgr_->ensure_global_capacity(p.slot, p.first_pos + p.n_rows, err)) return false;
    }

    if (synthetic_model_.has_value()) {
      if (frame.prefill_owners == 0 && frame.decode_owners > 0) {
        const hip_arena::VellumGraphKey gkey{
            static_cast<uint8_t>(frame.decode_owners),
            static_cast<uint8_t>(frame.decode[0].n_rows),
            hip_arena::VellumGraphMode::Greedy,
            0xF0u,
        };
        auto hit = forward_graph_cache_.lookup(gkey, kv_mgr_->ptr_gen());
        out.graph_replayed = hit.has_value();
        if (!hit.has_value()) {
          forward_graph_cache_.insert(
              gkey, reinterpret_cast<void*>(++next_graph_id_), kv_mgr_->ptr_gen());
        }
      } else {
        out.graph_replayed = false;
      }
      return run_synthetic_mixed_frame(*synthetic_model_, frame, out, err);
    }

#if ANNUL_VELLUM_HAS_GPU
    if (hip_device_active_ && dev_model_.uploaded) {
      return run_hip_mixed_frame(frame, out, err);
    }
#endif

    err = "VellumHipEngine::forward_mixed_frame: GGUF forward requires an active AMD HIP device";
    return false;
  }

  bool dspark_draft_many(
      const VellumDSparkBatchRequest& req,
      VellumDSparkBatchResult& out,
      std::string& err) override {
    if (!dspark_loaded_) {
      err = "VellumHipEngine::dspark_draft_many: DSpark drafter not loaded";
      return false;
    }
    if (synthetic_dspark_.has_value()) {
      return dspark_runner_.dspark_draft_many(*synthetic_dspark_, dspark_slots_, req, out, err);
    }
#if ANNUL_VELLUM_HAS_GPU
    if (hip_device_active_ && dev_dspark_.uploaded) {
      return run_hip_dspark_draft_many(req, out, err);
    }
#endif
    err = "VellumHipEngine::dspark_draft_many: GGUF DSpark requires an active AMD HIP device";
    return false;
  }

  void invalidate_graphs() noexcept override {
    std::string sync_err;
    (void)synchronize(sync_err);
    forward_graph_cache_.invalidate_all();
    dspark_runner_.set_ptr_gen(dspark_runner_.ptr_gen() + 1u);
#if ANNUL_HAS_CATALYST_BACKEND
    cat_fwd_graph_cache_.invalidate_all();
    cat_dspark_graph_cache_.invalidate_all();
#endif
#if ANNUL_VELLUM_LEGACY_HIP
    hip_fwd_graph_cache_.invalidate_all();
    hip_dspark_graph_cache_.invalidate_all();
#endif
  }

  bool repack_kv(std::string& err) override {
    if (!kv_mgr_) {
      err = "VellumHipEngine::repack_kv: model not loaded";
      return false;
    }
    if (!synchronize(err)) return false;

    hip_arena::KvPageMoveFn move_fn{};
    hip_arena::KvPageZeroFn zero_fn{};
    const bool has_gpu_pools = hip_device_active_ && dev_kv_.allocated;
    if (has_gpu_pools) {
      auto has_backing = [](const hip_arena::UmaSlice& s) {
#if defined(ANNUL_HAS_CATALYST_CUDA)
        return s.dev_ptr != nullptr;
#else
        return s.host_ptr != nullptr;
#endif
      };
      if (!has_backing(dev_kv_.glob_pool_k) || !has_backing(dev_kv_.glob_pool_v) ||
          !has_backing(dev_kv_.swa_pool_k) || !has_backing(dev_kv_.swa_pool_v)) {
        err = "VellumHipEngine::repack_kv: KV pool backing unavailable";
        return false;
      }
      move_fn = [this](hip_arena::KvPoolKind pool,
                       uint32_t dst_page_id,
                       uint32_t src_page_id,
                       size_t bytes_per_plane,
                       std::string& move_err) -> bool {
        const bool is_glob = (pool == hip_arena::KvPoolKind::Global);
        const size_t eff_bytes =
            (is_glob && dev_kv_.glob_page_bytes > 0) ? dev_kv_.glob_page_bytes : bytes_per_plane;
        auto& k_sl = is_glob ? dev_kv_.glob_pool_k : dev_kv_.swa_pool_k;
        auto& v_sl = is_glob ? dev_kv_.glob_pool_v : dev_kv_.swa_pool_v;
        const size_t src_off = static_cast<size_t>(src_page_id) * eff_bytes;
        const size_t dst_off = static_cast<size_t>(dst_page_id) * eff_bytes;
        if (src_off + eff_bytes > k_sl.bytes || dst_off + eff_bytes > k_sl.bytes ||
            src_off + eff_bytes > v_sl.bytes || dst_off + eff_bytes > v_sl.bytes) {
          move_err = "VellumHipEngine::repack_kv: KV page offset out of bounds";
          return false;
        }
        if (!copy_slice_d2d(k_sl, dst_off, k_sl, src_off, eff_bytes, move_err) ||
            !copy_slice_d2d(v_sl, dst_off, v_sl, src_off, eff_bytes, move_err)) {
          return false;
        }
        if (is_glob && dev_kv_.glob_scale_page_bytes > 0 &&
            dev_kv_.glob_scale_k.valid && dev_kv_.glob_scale_v.valid) {
          const size_t s_src = static_cast<size_t>(src_page_id) * dev_kv_.glob_scale_page_bytes;
          const size_t s_dst = static_cast<size_t>(dst_page_id) * dev_kv_.glob_scale_page_bytes;
          if (!copy_slice_d2d(dev_kv_.glob_scale_k, s_dst, dev_kv_.glob_scale_k, s_src,
                              dev_kv_.glob_scale_page_bytes, move_err) ||
              !copy_slice_d2d(dev_kv_.glob_scale_v, s_dst, dev_kv_.glob_scale_v, s_src,
                              dev_kv_.glob_scale_page_bytes, move_err)) {
            return false;
          }
        }
        return true;
      };
      zero_fn = [this](hip_arena::KvPoolKind pool,
                       uint32_t page_id,
                       size_t bytes_per_plane,
                       std::string& zero_err) -> bool {
        const bool is_glob = (pool == hip_arena::KvPoolKind::Global);
        const size_t eff_bytes =
            (is_glob && dev_kv_.glob_page_bytes > 0) ? dev_kv_.glob_page_bytes : bytes_per_plane;
        auto& k_sl = is_glob ? dev_kv_.glob_pool_k : dev_kv_.swa_pool_k;
        auto& v_sl = is_glob ? dev_kv_.glob_pool_v : dev_kv_.swa_pool_v;
        const size_t off = static_cast<size_t>(page_id) * eff_bytes;
        if (off + eff_bytes > k_sl.bytes || off + eff_bytes > v_sl.bytes) {
          zero_err = "VellumHipEngine::repack_kv: KV page zero offset out of bounds";
          return false;
        }
        if (!zero_slice_range(k_sl, off, eff_bytes, zero_err) ||
            !zero_slice_range(v_sl, off, eff_bytes, zero_err)) {
          return false;
        }
        if (is_glob && dev_kv_.glob_scale_page_bytes > 0 &&
            dev_kv_.glob_scale_k.valid && dev_kv_.glob_scale_v.valid) {
          const size_t s_off = static_cast<size_t>(page_id) * dev_kv_.glob_scale_page_bytes;
          if (!zero_slice_range(dev_kv_.glob_scale_k, s_off, dev_kv_.glob_scale_page_bytes, zero_err) ||
              !zero_slice_range(dev_kv_.glob_scale_v, s_off, dev_kv_.glob_scale_page_bytes, zero_err)) {
            return false;
          }
        }
        return true;
      };
    }

    hip_arena::KvRepackReceipt receipt{};
    if (!kv_mgr_->compact_kv_pages(receipt, err, move_fn, zero_fn, /*compact_swa=*/true)) {
      return false;
    }
    last_repack_receipt_ = receipt;

    if (receipt.changed) {
      sync_ptr_gen();
#if ANNUL_VELLUM_HAS_GPU
      if (has_gpu_pools) {
        if (!sync_device_page_tables(err)) return false;
      }
#endif
      invalidate_graphs();
    }
    return true;
  }

  bool synchronize(std::string& err) override {
#if defined(ANNUL_HAS_CATALYST_AQL)
    if (hip_device_active_ && kfd_rt_ && kfd_rt_->is_initialized()) {
      return kfd_rt_->synchronize(err);
    }
    (void)err;
#elif defined(ANNUL_HAS_CATALYST_CUDA)
    if (hip_device_active_ && cuda_rt_ && cuda_rt_->is_initialized()) {
      return cuda_rt_->synchronize(err);
    }
    (void)err;
#elif ANNUL_VELLUM_LEGACY_HIP
    if (hip_device_active_) {
      const hipError_t e = hip_stream_ ? hipStreamSynchronize(hip_stream_) : hipDeviceSynchronize();
      if (e != hipSuccess) {
        err = std::string("VellumHipEngine::synchronize: ") + hipGetErrorString(e);
        return false;
      }
    }
#else
    (void)err;
#endif
    return true;
  }

  [[nodiscard]] const hip_arena::VellumGraphCacheStats& dspark_graph_stats() const noexcept {
    return dspark_runner_.graph_stats();
  }
  [[nodiscard]] const hip_arena::VellumGraphCacheStats& forward_graph_stats() const noexcept {
    return forward_graph_cache_.stats();
  }

#if ANNUL_VELLUM_LEGACY_HIP
  static void verify_hip_kernel_symbols_linked() noexcept {
    (void)&hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm;
    (void)&hip_gemm_moe::hip_kernels::k_vellum_bf16_kv_coissue_wmma;
    (void)&hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv;
    (void)&hip_gemm_moe::hip_kernels::k_vellum_q8_0_gemv;
    (void)&hip_gemm_moe::hip_kernels::k_vellum_router_top8_sigmoid_bias;
    (void)&hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ;
    (void)&hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2;
    (void)&hip_gemm_moe::hip_kernels::k_vellum_moe_weighted_reduce;
    (void)&hip_ops::k_rmsnorm_f32;
    (void)&hip_ops::k_shortconv4_prefill_multi_f32;
    (void)&hip_ops::k_shortconv4_decode_verify_f32;
    (void)&hip_ops::k_qrkv_norm_clip_store_paged_f32;
    (void)&hip_ops::k_relpos_bias_proj_f32;
    (void)&hip_ops::k_final_rmsnorm_gather_f32;
    (void)&hip_ops::k_unembed_softcap_f32;
    (void)&hip_ops::k_unembed_softcap_q8_0;
    (void)&hip_attn::k_flash_attn_swa_wave32_f32;
    (void)&hip_attn::k_flash_attn_global_split_part_wave32_f32;
    (void)&hip_attn::k_flash_attn_global_split_reduce_wave32_f32;
    (void)&hip_attn::k_flash_attn_prefill_wmma_tile16_f16;
    (void)&hip_dspark::hip_kernels::k_dspark_scatter_ctx_bf16;
    (void)&hip_dspark::hip_kernels::k_embed_interleave_masks_multi;
    (void)&hip_dspark::hip_kernels::k_dspark_split_qkv_norm_rope_multi;
    (void)&hip_dspark::hip_kernels::k_dspark_pair_attn_multi<8>;
    (void)&hip_dspark::hip_kernels::k_dspark_pair_attn_reduce<8>;
    (void)&hip_dspark::hip_kernels::k_dspark_unembed_screen_multi<8>;
    (void)&hip_dspark::hip_kernels::k_dspark_cand_rescore_multi;
  }
#endif

 private:
  struct VisitEntry {
    int32_t visit_idx = 0;
    int32_t phys_layer = 0;
    bool is_swa = true;
    int32_t pool_visit_idx = 0;
    int32_t loop_pass = 0;
    bool is_loop = false;
  };

  struct DeviceLayerWeights {
    bool is_swa = true;
    bool has_loop_ctrl = false;
    VellumQuantFormat gu_fmt = VellumQuantFormat::IQ3_S;
    VellumQuantFormat dn_fmt = VellumQuantFormat::IQ2_S;
    VellumQuantFormat dense_fmt = VellumQuantFormat::BF16;
    hip_arena::UmaSlice attn_norm{};
    hip_arena::UmaSlice attn_q_inp_norm{};
    hip_arena::UmaSlice attn_k_inp_norm{};
    hip_arena::UmaSlice attn_v_inp_norm{};
    hip_arena::UmaSlice attn_res_query{};
    hip_arena::UmaSlice ffn_res_query{};
    hip_arena::UmaSlice w_q{};
    hip_arena::UmaSlice w_k{};
    hip_arena::UmaSlice w_v{};
    hip_arena::UmaSlice w_gate{};
    hip_arena::UmaSlice w_o{};
    hip_arena::UmaSlice w_rel{};
    hip_arena::UmaSlice rel_bias{};
    hip_arena::UmaSlice rel_bias_f16{};
    hip_arena::UmaSlice q_clip{};
    hip_arena::UmaSlice rel_clip{};
    hip_arena::UmaSlice sink_proj{};      // BF16 [H, D] linear projection
    hip_arena::UmaSlice k_conv{};
    hip_arena::UmaSlice v_conv{};
    hip_arena::UmaSlice k_conv_proj{};    // Global BF16 [KV*4, D]
    hip_arena::UmaSlice v_conv_proj{};    // Global BF16 [KV*4, D]
    hip_arena::UmaSlice post_attn_conv{};
    hip_arena::UmaSlice ffn_norm{};
    hip_arena::UmaSlice w_router{};
    hip_arena::UmaSlice router_bias{};
    hip_arena::UmaSlice gu_exps{};
    size_t gu_expert_stride = 0;
    hip_arena::UmaSlice dn_exps{};
    size_t dn_expert_stride = 0;
    hip_arena::UmaSlice post_ffn_conv{};
    // Loop controller weights (phys layers 6..17)
    hip_arena::UmaSlice loop_msg_query{};  // F32 [4, D]
    hip_arena::UmaSlice loop_q_down{}, loop_q_forget{}, loop_q_gain{};
    hip_arena::UmaSlice loop_k_down{}, loop_k_forget{}, loop_k_gain{};
    hip_arena::UmaSlice loop_v_down{}, loop_v_forget{}, loop_v_gain{};
    hip_arena::UmaSlice loop_ffn_down{}, loop_ffn_forget{}, loop_ffn_gain{};
  };

  struct DeviceModelWeights {
    bool uploaded = false;
    VellumQuantFormat embd_fmt = VellumQuantFormat::BF16;
    VellumQuantFormat output_fmt = VellumQuantFormat::Q8_0;
    int32_t attn_res_block_size = 6;
    int32_t loop_gate_rank = 64;
    hip_arena::UmaSlice token_embd{};
    hip_arena::UmaSlice token_embd_norm{};
    hip_arena::UmaSlice output_res_query{};
    hip_arena::UmaSlice output_norm{};
    hip_arena::UmaSlice output_weight{};
    std::vector<DeviceLayerWeights> layers{};
  };

  struct DeviceDSparkLayerWeights {
    bool is_swa = true;
    hip_arena::UmaSlice dflare_norm{};
    hip_arena::UmaSlice attn_norm{};
    hip_arena::UmaSlice w_qkv{};
    hip_arena::UmaSlice w_kv_ctx{};
    hip_arena::UmaSlice w_o{};
    hip_arena::UmaSlice ffn_norm{};
    hip_arena::UmaSlice w_gu{};
    hip_arena::UmaSlice w_down{};
    hip_arena::UmaSlice q_norm{};
    hip_arena::UmaSlice k_norm{};
    hip_arena::UmaSlice k_ctx_norm{};
  };

  struct DeviceDSparkWeights {
    bool uploaded = false;
    bool has_dspark_fuse = false;
    float fuse_w[4][4]{};       // Host-precomputed softmax rows of dspark_fuse.weight [4, 4]
    int32_t rope_dim = 128;     // Full 128-dim RoPE (matches dflash.rope.dimension_count)
    hip_arena::UmaSlice output_norm{};
    hip_arena::UmaSlice mask_embd{};
    hip_arena::UmaSlice dspark_norm{};
    hip_arena::UmaSlice rnn_proj_w{};
    hip_arena::UmaSlice rnn_proj_b{};
    hip_arena::UmaSlice markov_w1{};
    hip_arena::UmaSlice hidden_out_w{};
    hip_arena::UmaSlice hidden_out_b{};
    std::array<DeviceDSparkLayerWeights, hip_dspark::kDSparkLayers> layers{};
  };

  struct DeviceKvState {
    bool allocated = false;
    bool ds_allocated = false;
    uint64_t synced_ptr_gen = 0;
    int32_t max_glob_pages_per_slot = 0;
    int32_t ds_swa_ring_cap = 2048;
    int32_t ds_full_ring_cap = 0;
    int32_t ds_frnn_ring_cap = 0;
    hip_arena::UmaSlice swa_pool_k{};
    hip_arena::UmaSlice swa_pool_v{};
    hip_arena::UmaSlice glob_pool_k{};
    hip_arena::UmaSlice glob_pool_v{};
    hip_arena::UmaSlice glob_scale_k{};
    hip_arena::UmaSlice glob_scale_v{};
    size_t glob_page_bytes = 0;
    size_t glob_scale_page_bytes = 0;
    std::vector<hip_arena::UmaSlice> swa_pt{};
    std::vector<hip_arena::UmaSlice> glob_pt{};
    hip_arena::UmaSlice sconv_k_live{};
    hip_arena::UmaSlice sconv_k_trace{};
    hip_arena::UmaSlice sconv_k_sealed{};
    hip_arena::UmaSlice sconv_v_live{};
    hip_arena::UmaSlice sconv_v_trace{};
    hip_arena::UmaSlice sconv_v_sealed{};
    hip_arena::UmaSlice sconv_pa_live{};
    hip_arena::UmaSlice sconv_pa_trace{};
    hip_arena::UmaSlice sconv_pa_sealed{};
    hip_arena::UmaSlice sconv_pf_live{};
    hip_arena::UmaSlice sconv_pf_trace{};
    hip_arena::UmaSlice sconv_pf_sealed{};
    std::array<int32_t, kVellumMaxSlots> sealed_seq_len{};
    std::array<hip_arena::UmaSlice, hip_dspark::kDSparkLayers> ds_k_ptrs{};
    std::array<hip_arena::UmaSlice, hip_dspark::kDSparkLayers> ds_v_ptrs{};
    std::array<std::vector<hip_arena::UmaSlice>, hip_dspark::kDSparkLayers> ds_slot_k{};
    std::array<std::vector<hip_arena::UmaSlice>, hip_dspark::kDSparkLayers> ds_slot_v{};
    hip_arena::UmaSlice ds_frnn_ptrs{};
    std::vector<hip_arena::UmaSlice> ds_slot_frnn{};
  };

  struct DeviceScratchState {
    int32_t cap_rows = 0;
    int32_t cap_logit_rows = 0;
    uint64_t scratch_gen = 0;
    hip_arena::UmaSlice tokens{};
    hip_arena::UmaSlice row_meta{};
    hip_arena::UmaSlice attn_rows{};
    hip_arena::UmaSlice want_rows{};
    hip_arena::UmaSlice dec_spans{};
    hip_arena::UmaSlice pf_spans{};
    hip_arena::UmaSlice hidden{};
    hip_arena::UmaSlice prelude_hidden{};
    hip_arena::UmaSlice normed_cur{};
    hip_arena::UmaSlice norm{};
    hip_arena::UmaSlice norm_k{};
    hip_arena::UmaSlice norm_v{};
    hip_arena::UmaSlice attnres_out{};      // [3, M, D]
    hip_arena::UmaSlice msg_out{};          // [4, M, D]
    hip_arena::UmaSlice ctrl_tmp{};         // [3, M, D]
    hip_arena::UmaSlice msggate_inv{};      // [M, 2]
    hip_arena::UmaSlice msggate_z{};        // [M, 64]
    std::array<hip_arena::UmaSlice, 6> attnres_blocks{};  // completed unit-norm blocks
    std::array<hip_arena::UmaSlice, 2> loop_bank{};       // previous-pass core bank
    hip_arena::UmaSlice k_dyn_w{};          // [M, KV * 4]
    hip_arena::UmaSlice v_dyn_w{};          // [M, KV * 4]
    hip_arena::UmaSlice act_bf16{};
    hip_arena::UmaSlice q_raw{};
    hip_arena::UmaSlice k_raw{};
    hip_arena::UmaSlice v_raw{};
    hip_arena::UmaSlice k_conv{};
    hip_arena::UmaSlice v_conv{};
    hip_arena::UmaSlice q_norm{};
    hip_arena::UmaSlice r_raw{};
    hip_arena::UmaSlice r_clip{};
    hip_arena::UmaSlice rel_bias{};
    hip_arena::UmaSlice gate{};
    hip_arena::UmaSlice sink{};
    hip_arena::UmaSlice attn_out{};
    hip_arena::UmaSlice o_proj{};
    hip_arena::UmaSlice post_conv{};
    hip_arena::UmaSlice router_logits{};
    hip_arena::UmaSlice topk_ids{};
    hip_arena::UmaSlice topk_weights{};
    hip_arena::UmaSlice expert_offsets{};
    hip_arena::UmaSlice bucket_tok{};
    hip_arena::UmaSlice bucket_slot{};
    hip_arena::UmaSlice slot_to_bucket{};
    hip_arena::UmaSlice tickets{};
    hip_arena::UmaSlice num_tickets{};
    hip_arena::UmaSlice moe_mid{};
    hip_arena::UmaSlice moe_slot_out{};
    hip_arena::UmaSlice moe_out{};
    hip_arena::UmaSlice split_m{};
    hip_arena::UmaSlice split_l{};
    hip_arena::UmaSlice split_o{};
    hip_arena::UmaSlice final_norm{};
    hip_arena::UmaSlice logits{};
    // DSpark tap capture & batch scratch
    int32_t ds_tap_cap_rows = 0;
    std::array<hip_arena::UmaSlice, kVellumDSparkTapCount> ds_taps{};
    hip_arena::UmaSlice ds_ctx_fused{};
    hip_arena::UmaSlice ds_ctx_kv{};
    hip_arena::UmaSlice ds_slots{};
    hip_arena::UmaSlice ds_anchor_toks{};
    hip_arena::UmaSlice ds_anchor_pos{};
    hip_arena::UmaSlice ds_prev_toks{};
    hip_arena::UmaSlice ds_temps{};
    hip_arena::UmaSlice ds_uniforms{};
    hip_arena::UmaSlice ds_x{};
    hip_arena::UmaSlice ds_x_bf16{};
    hip_arena::UmaSlice ds_qkv{};
    hip_arena::UmaSlice ds_q{};
    hip_arena::UmaSlice ds_k{};
    hip_arena::UmaSlice ds_v{};
    hip_arena::UmaSlice ds_part_m{};
    hip_arena::UmaSlice ds_part_l{};
    hip_arena::UmaSlice ds_part_o{};
    hip_arena::UmaSlice ds_attn{};
    hip_arena::UmaSlice ds_proj{};
    hip_arena::UmaSlice ds_gu{};
    hip_arena::UmaSlice ds_mid{};
    hip_arena::UmaSlice ds_scr_cur{};
    hip_arena::UmaSlice ds_frnn{};
    hip_arena::UmaSlice ds_state_a{};
    hip_arena::UmaSlice ds_state_b{};
    hip_arena::UmaSlice ds_latent{};
    hip_arena::UmaSlice ds_cand_ids{};
    hip_arena::UmaSlice ds_cand_base{};
    hip_arena::UmaSlice ds_cand_out{};
    hip_arena::UmaSlice ds_corr{};
    hip_arena::UmaSlice ds_out_tokens{};
  };

  bool copy_bytes_to_slice(
      const void* src, size_t bytes, hip_arena::UmaSlice& dst, std::string& err) {
    auto sl = uma_arena_->allocate(bytes);
    if (!sl.has_value()) {
      err = "VellumHipEngine: UMA slab allocation failed (" + std::to_string(bytes) + " bytes)";
      return false;
    }
    if (sl->host_ptr) {
      std::memcpy(sl->host_ptr, src, bytes);
    } else {
#if defined(ANNUL_HAS_CATALYST_CUDA)
      if (!cuda_rt_ || !cuda_rt_->copy_h2d(sl->dev_ptr, src, bytes, err)) {
        return false;
      }
#elif ANNUL_VELLUM_LEGACY_HIP
      const hipError_t e = hipMemcpy(sl->dev_ptr, src, bytes, hipMemcpyHostToDevice);
      if (e != hipSuccess) {
        err = std::string("VellumHipEngine: hipMemcpy H2D failed: ") + hipGetErrorString(e);
        return false;
      }
#else
      err = "VellumHipEngine: non-host-mapped slice unavailable";
      return false;
#endif
    }
    dst = *sl;
    upload_stats_.tensors_uploaded += 1;
    upload_stats_.bytes_uploaded += bytes;
    return true;
  }

  static size_t tensor_elem_count(const GgufTensorView& tv) noexcept {
    if (!tv.valid() || tv.n_dims == 0) return 0;
    size_t n = 1;
    for (uint32_t d = 0; d < tv.n_dims && d < 4; ++d) {
      n *= static_cast<size_t>(tv.ne[d]);
    }
    return n;
  }

  bool decode_tensor_to_f32(
      const GgufTensorView& tv, std::vector<float>& out, std::string& err) const {
    const size_t total = tensor_elem_count(tv);
    out.assign(total, 0.0f);
    if (total == 0) return true;
    const size_t cols = static_cast<size_t>(tv.ne[0]);
    const size_t rows = total / std::max<size_t>(1, cols);
    const size_t row_bytes = quant_row_bytes(tv.format, cols);
    if (row_bytes == 0 || row_bytes * rows > tv.n_bytes) {
      err = "VellumHipEngine: invalid tensor byte layout: " + tv.name;
      return false;
    }
    for (size_t r = 0; r < rows; ++r) {
      if (!hip_gemm_moe::host_decode_quant_row(
              tv.format, tv.data + r * row_bytes, out.data() + r * cols, cols, iq2s_cb_, iq3s_cb_)) {
        err = "VellumHipEngine: failed decoding tensor: " + tv.name;
        return false;
      }
    }
    return true;
  }

  bool upload_tensor_raw(
      const GgufTensorView& tv, hip_arena::UmaSlice& dst, std::string& err) {
    return copy_bytes_to_slice(tv.data, tv.n_bytes, dst, err);
  }

  bool upload_tensor_as_f32(
      const GgufTensorView& tv, hip_arena::UmaSlice& dst, std::string& err) {
    if (tv.format == VellumQuantFormat::F32) {
      return upload_tensor_raw(tv, dst, err);
    }
    std::vector<float> tmp;
    if (!decode_tensor_to_f32(tv, tmp, err)) return false;
    return copy_bytes_to_slice(tmp.data(), tmp.size() * sizeof(float), dst, err);
  }

  bool upload_tensor_as_f16(
      const GgufTensorView& tv, hip_arena::UmaSlice& dst, std::string& err) {
    if (tv.format == VellumQuantFormat::F16) {
      return upload_tensor_raw(tv, dst, err);
    }
    std::vector<float> f32;
    if (!decode_tensor_to_f32(tv, f32, err)) return false;
    std::vector<uint16_t> f16(f32.size());
    for (size_t i = 0; i < f32.size(); ++i) f16[i] = quant::f32_to_f16(f32[i]);
    return copy_bytes_to_slice(f16.data(), f16.size() * sizeof(uint16_t), dst, err);
  }

  bool upload_tensor_as_bf16(
      const GgufTensorView& tv, hip_arena::UmaSlice& dst, std::string& err) {
    if (tv.format == VellumQuantFormat::BF16) {
      return upload_tensor_raw(tv, dst, err);
    }
    std::vector<float> f32;
    if (!decode_tensor_to_f32(tv, f32, err)) return false;
    std::vector<uint16_t> bf16(f32.size());
    for (size_t i = 0; i < f32.size(); ++i) bf16[i] = quant::f32_to_bf16(f32[i]);
    return copy_bytes_to_slice(bf16.data(), bf16.size() * sizeof(uint16_t), dst, err);
  }

  bool upload_codebooks_to_arena(std::string& err) {
    if (dev_iq2s_cb_.valid && dev_iq3s_cb_.valid) return true;
    const size_t b2 = iq2s_cb_.size_bytes();
    const size_t b3 = iq3s_cb_.size_bytes();
    if (!copy_bytes_to_slice(iq2s_cb_.data(), b2, dev_iq2s_cb_, err)) return false;
    if (!copy_bytes_to_slice(iq3s_cb_.data(), b3, dev_iq3s_cb_, err)) return false;
    upload_stats_.codebook_bytes = b2 + b3;
    return true;
  }

  bool upload_gguf_model_to_arena(const VellumModelWeights& m, std::string& err) {
    if (!hip_device_active_) {
      // In CPU-only host mode, keep zero-copy mmap pointers in gguf_model_ without
      // duplicating 10+ GiB into host RAM.
      return true;
    }
    if (!upload_codebooks_to_arena(err)) return false;

    dev_model_ = {};
    dev_model_.attn_res_block_size = static_cast<int32_t>(m.config.attn_res_block_size);
    dev_model_.loop_gate_rank = static_cast<int32_t>(m.config.loop_gate_rank);
    dev_model_.embd_fmt = m.token_embd.format;
    if (m.token_embd.format == VellumQuantFormat::Q8_0) {
      if (!upload_tensor_raw(m.token_embd, dev_model_.token_embd, err)) return false;
    } else {
      dev_model_.embd_fmt = VellumQuantFormat::BF16;
      if (!upload_tensor_as_bf16(m.token_embd, dev_model_.token_embd, err)) return false;
    }
    if (!upload_tensor_as_f32(m.token_embd_norm, dev_model_.token_embd_norm, err)) return false;
    if (!upload_tensor_as_f32(m.output_res_query, dev_model_.output_res_query, err)) return false;
    if (!upload_tensor_as_f32(m.output_norm, dev_model_.output_norm, err)) return false;
    dev_model_.output_fmt = m.output.format;
    if (m.output.format == VellumQuantFormat::Q8_0 ||
        m.output.format == VellumQuantFormat::BF16 ||
        m.output.format == VellumQuantFormat::F32) {
      if (!upload_tensor_raw(m.output, dev_model_.output_weight, err)) return false;
    } else {
      dev_model_.output_fmt = VellumQuantFormat::BF16;
      if (!upload_tensor_as_bf16(m.output, dev_model_.output_weight, err)) return false;
    }

    dev_model_.layers.resize(m.layers.size());
    for (size_t i = 0; i < m.layers.size(); ++i) {
      const auto& src = m.layers[i];
      auto& dst = dev_model_.layers[i];
      dst.is_swa = src.is_swa;
      dst.gu_fmt = src.ffn_gate_up_exps.format;
      dst.dn_fmt = src.ffn_down_exps.format;
      dst.dense_fmt = VellumQuantFormat::BF16;

      if (src.attn_norm.has_value()) {
        if (!upload_tensor_as_f32(*src.attn_norm, dst.attn_norm, err)) return false;
      }
      if (src.attn_q_inp_norm.has_value()) {
        if (!upload_tensor_as_f32(*src.attn_q_inp_norm, dst.attn_q_inp_norm, err)) return false;
      }
      if (src.attn_k_inp_norm.has_value()) {
        if (!upload_tensor_as_f32(*src.attn_k_inp_norm, dst.attn_k_inp_norm, err)) return false;
      }
      if (src.attn_v_inp_norm.has_value()) {
        if (!upload_tensor_as_f32(*src.attn_v_inp_norm, dst.attn_v_inp_norm, err)) return false;
      }
      if (src.attn_res_query.has_value()) {
        if (!upload_tensor_as_f32(*src.attn_res_query, dst.attn_res_query, err)) return false;
      }
      if (!upload_tensor_as_f32(src.ffn_res_query, dst.ffn_res_query, err)) return false;
      if (!upload_tensor_as_bf16(src.attn_q, dst.w_q, err)) return false;
      if (!upload_tensor_as_bf16(src.attn_k, dst.w_k, err)) return false;
      if (!upload_tensor_as_bf16(src.attn_v, dst.w_v, err)) return false;
      if (!upload_tensor_as_bf16(src.attn_gate, dst.w_gate, err)) return false;
      if (!upload_tensor_as_bf16(src.attn_output, dst.w_o, err)) return false;
      if (!upload_tensor_as_bf16(src.attn_rel, dst.w_rel, err)) return false;
      if (!upload_tensor_as_f32(src.attn_rel_bias, dst.rel_bias, err)) return false;
      if (!upload_tensor_as_f16(src.attn_rel_bias, dst.rel_bias_f16, err)) return false;
      if (!upload_tensor_as_f32(src.attn_q_clip, dst.q_clip, err)) return false;
      if (!upload_tensor_as_f32(src.attn_rel_clip, dst.rel_clip, err)) return false;
      if (!upload_tensor_as_bf16(src.attn_sink_proj, dst.sink_proj, err)) return false;
      if (!upload_tensor_as_f32(src.attn_k_conv, dst.k_conv, err)) return false;
      if (!upload_tensor_as_f32(src.attn_v_conv, dst.v_conv, err)) return false;
      if (src.attn_k_conv_proj.has_value()) {
        if (!upload_tensor_as_bf16(*src.attn_k_conv_proj, dst.k_conv_proj, err)) return false;
      }
      if (src.attn_v_conv_proj.has_value()) {
        if (!upload_tensor_as_bf16(*src.attn_v_conv_proj, dst.v_conv_proj, err)) return false;
      }
      if (!upload_tensor_as_f32(src.attn_post_conv, dst.post_attn_conv, err)) return false;
      if (!upload_tensor_as_f32(src.ffn_norm, dst.ffn_norm, err)) return false;
      if (!upload_tensor_as_bf16(src.ffn_gate_inp, dst.w_router, err)) return false;
      if (!upload_tensor_as_f32(src.exp_probs_b, dst.router_bias, err)) return false;
      if (!upload_tensor_as_f32(src.ffn_post_conv, dst.post_ffn_conv, err)) return false;

      if (src.loop_ctrl.has_value()) {
        const auto& lc = *src.loop_ctrl;
        if (!upload_tensor_as_f32(lc.msg_query, dst.loop_msg_query, err) ||
            !upload_tensor_as_bf16(lc.q_down, dst.loop_q_down, err) ||
            !upload_tensor_as_bf16(lc.q_forget, dst.loop_q_forget, err) ||
            !upload_tensor_as_bf16(lc.q_gain, dst.loop_q_gain, err) ||
            !upload_tensor_as_bf16(lc.k_down, dst.loop_k_down, err) ||
            !upload_tensor_as_bf16(lc.k_forget, dst.loop_k_forget, err) ||
            !upload_tensor_as_bf16(lc.k_gain, dst.loop_k_gain, err) ||
            !upload_tensor_as_bf16(lc.v_down, dst.loop_v_down, err) ||
            !upload_tensor_as_bf16(lc.v_forget, dst.loop_v_forget, err) ||
            !upload_tensor_as_bf16(lc.v_gain, dst.loop_v_gain, err) ||
            !upload_tensor_as_bf16(lc.ffn_down, dst.loop_ffn_down, err) ||
            !upload_tensor_as_bf16(lc.ffn_forget, dst.loop_ffn_forget, err) ||
            !upload_tensor_as_bf16(lc.ffn_gain, dst.loop_ffn_gain, err)) {
          return false;
        }
        dst.has_loop_ctrl = true;
      }

      // Upload packed Mix-a IQ2_S / IQ3_S / MXFP4 expert slabs verbatim (zero dequantization!).
      if (!upload_tensor_raw(src.ffn_gate_up_exps, dst.gu_exps, err)) return false;
      if (!upload_tensor_raw(src.ffn_down_exps, dst.dn_exps, err)) return false;
      dst.gu_expert_stride =
          src.ffn_gate_up_exps.n_bytes / static_cast<size_t>(std::max(1, arch_.n_experts));
      dst.dn_expert_stride =
          src.ffn_down_exps.n_bytes / static_cast<size_t>(std::max(1, arch_.n_experts));
      upload_stats_.expert_slab_bytes +=
          src.ffn_gate_up_exps.n_bytes + src.ffn_down_exps.n_bytes;
    }

    dev_model_.uploaded = true;
    return true;
  }

  bool upload_gguf_dspark_to_arena(const VellumDSparkWeights& ds, std::string& err) {
    if (!hip_device_active_) return true;
    dev_dspark_ = {};
    dev_dspark_.rope_dim = dspark_arch_.head_dim;
    if (!upload_tensor_as_f32(ds.output_norm, dev_dspark_.output_norm, err)) return false;
    if (!upload_tensor_as_f32(ds.mask_embd, dev_dspark_.mask_embd, err)) return false;
    if (ds.dspark_norm.has_value()) {
      if (!upload_tensor_as_f32(*ds.dspark_norm, dev_dspark_.dspark_norm, err)) return false;
    }
    if (!upload_tensor_as_bf16(ds.joint_proj_weight, dev_dspark_.rnn_proj_w, err)) return false;
    if (!upload_tensor_as_f32(ds.joint_proj_bias, dev_dspark_.rnn_proj_b, err)) return false;
    if (!upload_tensor_as_bf16(ds.markov_w1, dev_dspark_.markov_w1, err)) return false;
    if (ds.dspark_hidden_out_weight.has_value()) {
      if (!upload_tensor_as_bf16(*ds.dspark_hidden_out_weight, dev_dspark_.hidden_out_w, err)) {
        return false;
      }
    }
    if (ds.dspark_hidden_out_bias.has_value()) {
      if (!upload_tensor_as_f32(*ds.dspark_hidden_out_bias, dev_dspark_.hidden_out_b, err)) {
        return false;
      }
    }
    // Precompute softmax rows of dspark_fuse.weight [4, 4] (ch 0..2 = layers 0..2, ch 3 = f_rnn).
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) dev_dspark_.fuse_w[r][c] = 0.25f;
    }
    if (ds.dspark_fuse.has_value()) {
      std::vector<float> fw;
      if (!decode_tensor_to_f32(*ds.dspark_fuse, fw, err)) return false;
      if (fw.size() == 16u) {
        dev_dspark_.has_dspark_fuse = true;
        for (int r = 0; r < 4; ++r) {
          float mx = fw[static_cast<size_t>(r * 4)];
          for (int c = 1; c < 4; ++c) mx = std::max(mx, fw[static_cast<size_t>(r * 4 + c)]);
          float s = 0.0f;
          for (int c = 0; c < 4; ++c) {
            dev_dspark_.fuse_w[r][c] = std::exp(fw[static_cast<size_t>(r * 4 + c)] - mx);
            s += dev_dspark_.fuse_w[r][c];
          }
          for (int c = 0; c < 4; ++c) dev_dspark_.fuse_w[r][c] /= s;
        }
      }
    }

    const size_t nl = std::min<size_t>(ds.layers.size(), hip_dspark::kDSparkLayers);
    for (size_t l = 0; l < nl; ++l) {
      const auto& src = ds.layers[l];
      auto& dst = dev_dspark_.layers[l];
      dst.is_swa = src.is_swa;
      if (src.dflare_norm.has_value()) {
        if (!upload_tensor_as_f32(*src.dflare_norm, dst.dflare_norm, err)) return false;
      }
      if (!upload_tensor_as_f32(src.attn_norm, dst.attn_norm, err)) return false;
      if (!upload_tensor_as_bf16(src.attn_output, dst.w_o, err)) return false;
      if (!upload_tensor_as_f32(src.ffn_norm, dst.ffn_norm, err)) return false;
      if (!upload_tensor_as_bf16(src.ffn_down, dst.w_down, err)) return false;
      if (!upload_tensor_as_f32(src.attn_q_norm, dst.q_norm, err)) return false;
      if (!upload_tensor_as_f32(src.attn_k_norm, dst.k_norm, err)) return false;
      if (!upload_tensor_as_f32(src.attn_k_ctx_norm, dst.k_ctx_norm, err)) return false;

      // Concatenate Q, K, V BF16 rows into fused w_qkv slab.
      std::vector<float> fq, fk, fv;
      if (!decode_tensor_to_f32(src.attn_q, fq, err) ||
          !decode_tensor_to_f32(src.attn_k, fk, err) ||
          !decode_tensor_to_f32(src.attn_v, fv, err)) {
        return false;
      }
      std::vector<uint16_t> qkv_bf16(fq.size() + fk.size() + fv.size());
      for (size_t i = 0; i < fq.size(); ++i) qkv_bf16[i] = quant::f32_to_bf16(fq[i]);
      for (size_t i = 0; i < fk.size(); ++i) qkv_bf16[fq.size() + i] = quant::f32_to_bf16(fk[i]);
      for (size_t i = 0; i < fv.size(); ++i) {
        qkv_bf16[fq.size() + fk.size() + i] = quant::f32_to_bf16(fv[i]);
      }
      if (!copy_bytes_to_slice(
              qkv_bf16.data(), qkv_bf16.size() * sizeof(uint16_t), dst.w_qkv, err)) {
        return false;
      }

      // Concatenate K_ctx, V_ctx BF16 rows into fused w_kv_ctx slab.
      std::vector<float> fkc, fvc;
      if (!decode_tensor_to_f32(src.attn_k_ctx, fkc, err) ||
          !decode_tensor_to_f32(src.attn_v_ctx, fvc, err)) {
        return false;
      }
      std::vector<uint16_t> kvc_bf16(fkc.size() + fvc.size());
      for (size_t i = 0; i < fkc.size(); ++i) kvc_bf16[i] = quant::f32_to_bf16(fkc[i]);
      for (size_t i = 0; i < fvc.size(); ++i) kvc_bf16[fkc.size() + i] = quant::f32_to_bf16(fvc[i]);
      if (!copy_bytes_to_slice(
              kvc_bf16.data(), kvc_bf16.size() * sizeof(uint16_t), dst.w_kv_ctx, err)) {
        return false;
      }

      // Concatenate FFN Gate, Up BF16 rows into fused w_gu slab.
      std::vector<float> fg, fu;
      if (!decode_tensor_to_f32(src.ffn_gate, fg, err) ||
          !decode_tensor_to_f32(src.ffn_up, fu, err)) {
        return false;
      }
      std::vector<uint16_t> gu_bf16(fg.size() + fu.size());
      for (size_t i = 0; i < fg.size(); ++i) gu_bf16[i] = quant::f32_to_bf16(fg[i]);
      for (size_t i = 0; i < fu.size(); ++i) gu_bf16[fg.size() + i] = quant::f32_to_bf16(fu[i]);
      if (!copy_bytes_to_slice(
              gu_bf16.data(), gu_bf16.size() * sizeof(uint16_t), dst.w_gu, err)) {
        return false;
      }
    }
    dev_dspark_.uploaded = true;
    upload_stats_.dspark_uploaded = true;
    return true;
  }

  void rebuild_visit_table_from_arch() {
    visits_.clear();
    n_swa_visits_ = 0;
    n_global_visits_ = 0;
    if (arch_.n_visits == hip_ops::kInklingTotalVisits) {
      const auto sched = hip_ops::make_inkling2_visit_schedule();
      for (const auto& s : sched) {
        const bool is_swa = !s.is_global;
        const int32_t p_idx = is_swa ? n_swa_visits_++ : n_global_visits_++;
        visits_.push_back(VisitEntry{s.visit, s.phys_layer, is_swa, p_idx, s.loop_pass, s.is_loop});
      }
      return;
    }
    for (int32_t v = 0; v < arch_.n_visits; ++v) {
      const int32_t phys = v % arch_.n_phys_layers;
      const bool is_swa = ((phys + 1) % 6) != 0;
      const int32_t p_idx = is_swa ? n_swa_visits_++ : n_global_visits_++;
      visits_.push_back(VisitEntry{v, phys, is_swa, p_idx, 0, false});
    }
  }

  void rebuild_visit_table_from_synthetic(const VellumSyntheticModelSpec& spec) {
    visits_.clear();
    n_swa_visits_ = 0;
    n_global_visits_ = 0;
    const int32_t nv = spec.visit_to_phys.empty()
                           ? static_cast<int32_t>(spec.layers.size())
                           : static_cast<int32_t>(spec.visit_to_phys.size());
    arch_.n_visits = nv;
    arch_.n_phys_layers = static_cast<int32_t>(spec.layers.size());
    for (int32_t v = 0; v < nv; ++v) {
      const int32_t phys =
          spec.visit_to_phys.empty() ? v : spec.visit_to_phys[static_cast<size_t>(v)];
      const bool is_swa = spec.layers[static_cast<size_t>(phys)].is_swa;
      const int32_t p_idx = is_swa ? n_swa_visits_++ : n_global_visits_++;
      visits_.push_back(VisitEntry{v, phys, is_swa, p_idx, 0, false});
    }
  }

  bool init_runtime_pools(bool data_backed, std::string& err) {
    hip_arena::PagedKvConfig kv_cfg{};
    kv_cfg.max_slots = opts_.max_slots;
    kv_cfg.n_swa_visits = std::max(1, n_swa_visits_);
    kv_cfg.n_global_visits = std::max(1, n_global_visits_);
    kv_cfg.swa_ring_tokens = arch_.swa_ring;
    kv_cfg.page_tokens = opts_.kv_page_tokens;
    kv_cfg.n_kv_heads = arch_.n_kv_heads;
    kv_cfg.head_dim = arch_.head_dim;
    kv_cfg.max_global_ctx = opts_.max_ctx_per_slot;
    const uint32_t swa_pages_each = static_cast<uint32_t>(kv_cfg.swa_pages_per_slot());
    kv_cfg.swa_pool_pages =
        static_cast<uint32_t>(kv_cfg.max_slots) * static_cast<uint32_t>(kv_cfg.n_swa_visits) *
        swa_pages_each;
    if (data_backed) {
      const uint32_t max_g_pages_per_slot =
          static_cast<uint32_t>((std::min(opts_.max_ctx_per_slot, 4096) +
                                 kv_cfg.page_tokens - 1) / kv_cfg.page_tokens);
      kv_cfg.global_pool_pages =
          static_cast<uint32_t>(kv_cfg.max_slots) * static_cast<uint32_t>(kv_cfg.n_global_visits) *
          std::max<uint32_t>(max_g_pages_per_slot, 8u);
    } else {
      const int64_t total_g_tokens = compute_total_global_kv_tokens(opts_.global_kv_quant);
      const uint32_t total_g_pages_per_visit = static_cast<uint32_t>(std::max<int64_t>(
          64, (total_g_tokens + kv_cfg.page_tokens - 1) / kv_cfg.page_tokens));
      kv_cfg.global_pool_pages =
          static_cast<uint32_t>(kv_cfg.n_global_visits) * total_g_pages_per_visit;
    }
    kv_cfg.allocate_data_backing = data_backed;
    kv_mgr_ = std::make_unique<hip_arena::VellumPagedKvManager>(kv_cfg);

    const int32_t nv = std::max(1, arch_.n_visits);
    const int32_t kv_dim = arch_.n_kv_heads * arch_.head_dim;
    const int32_t D = arch_.hidden;
    sconv_k_ = std::make_unique<hip_arena::VellumShortConvHistoryPool>(opts_.max_slots, nv, kv_dim);
    sconv_v_ = std::make_unique<hip_arena::VellumShortConvHistoryPool>(opts_.max_slots, nv, kv_dim);
    sconv_post_attn_ =
        std::make_unique<hip_arena::VellumShortConvHistoryPool>(opts_.max_slots, nv, D);
    sconv_post_ffn_ =
        std::make_unique<hip_arena::VellumShortConvHistoryPool>(opts_.max_slots, nv, D);
    trace_k_ = std::make_unique<hip_ops::ShortConvVisitTrace>(opts_.max_slots, nv, kv_dim);
    trace_v_ = std::make_unique<hip_ops::ShortConvVisitTrace>(opts_.max_slots, nv, kv_dim);
    trace_post_attn_ = std::make_unique<hip_ops::ShortConvVisitTrace>(opts_.max_slots, nv, D);
    trace_post_ffn_ = std::make_unique<hip_ops::ShortConvVisitTrace>(opts_.max_slots, nv, D);
    (void)err;
    return true;
  }

  void init_dspark_slots(int32_t max_ctx_tokens) {
    dspark_slots_.resize(static_cast<size_t>(opts_.max_slots));
    if (!hip_device_active_) {
      const int32_t kv_dim = dspark_arch_.n_kv_heads * dspark_arch_.head_dim;
      for (auto& sl : dspark_slots_) {
        sl.allocate(max_ctx_tokens, kv_dim, dspark_arch_.markov_rank);
      }
    }
    sync_ptr_gen();
  }

  void wipe_slot_auxiliary(int32_t slot) noexcept {
    if (sconv_k_) sconv_k_->wipe_slot(slot);
    if (sconv_v_) sconv_v_->wipe_slot(slot);
    if (sconv_post_attn_) sconv_post_attn_->wipe_slot(slot);
    if (sconv_post_ffn_) sconv_post_ffn_->wipe_slot(slot);
    if (slot >= 0 && static_cast<size_t>(slot) < dspark_slots_.size()) {
      dspark_slots_[static_cast<size_t>(slot)].reset();
    }
#if ANNUL_VELLUM_HAS_GPU
    if (hip_device_active_ && dev_kv_.allocated && slot >= 0 && slot < opts_.max_slots) {
      const int32_t nv = std::max(1, arch_.n_visits);
      const int32_t kv_dim = arch_.n_kv_heads * arch_.head_dim;
      const int32_t D = arch_.hidden;
#if ANNUL_HAS_CATALYST_BACKEND
      auto cb = make_catalyst_burst();
      active_burst_ = &cb;
#endif
      auto dev_zero = [&](hip_arena::UmaSlice& live, int32_t ch) {
        VELLUM_GPU_LAUNCH(
            zero_slot_sconv_f32, engine_hip_kernels::k_engine_zero_slot_sconv_f32,
            (ch + 255) / 256, nv, 1, 256, 1, 1,
            static_cast<uint16_t*>(live.dev_ptr), slot, nv, ch);
      };
      dev_zero(dev_kv_.sconv_k_live, kv_dim);
      dev_zero(dev_kv_.sconv_v_live, kv_dim);
      dev_zero(dev_kv_.sconv_pa_live, D);
      dev_zero(dev_kv_.sconv_pf_live, D);
#if ANNUL_HAS_CATALYST_BACKEND
      active_burst_ = nullptr;
      std::string wipe_err;
      (void)cb.submit_direct(direct_kernarg_slab_, false, wipe_err);
#endif
      dev_kv_.sealed_seq_len[static_cast<size_t>(slot)] = -1;
    }
#endif
  }

  void sync_ptr_gen() noexcept {
    if (kv_mgr_) dspark_runner_.set_ptr_gen(kv_mgr_->ptr_gen());
  }

  [[nodiscard]] int32_t compute_glob_ctx_cap(tq_kv::VellumKvQuantMode gq) const noexcept {
    if (const char* ov = std::getenv("ANNUL_GLOB_CTX_CAP"); ov && *ov) {
      const int32_t v = std::atoi(ov);
      if (v >= 4096) return v;
    }
    const bool tight_vram = (dev_info_.total_vram_bytes > 0u &&
                             dev_info_.total_vram_bytes < 32ull * 1024ull * 1024ull * 1024ull);
    if (tight_vram) {
      // Exact VRAM budget for discrete 24 GiB cards (e.g. RTX 3090: 23.56 GiB total):
      // Reserve weights (~10.6 GiB) + per-slot SWA/DSpark (~410 MiB/slot) + M=2048 scratch/margin (~4.0 GiB).
      const size_t slots = static_cast<size_t>(std::max(1, opts_.max_slots));
      const size_t reserved = (10600ull + 4000ull) * 1024ull * 1024ull +
                              slots * 410ull * 1024ull * 1024ull;
      const size_t avail = (dev_info_.total_vram_bytes > reserved)
                               ? (dev_info_.total_vram_bytes - reserved)
                               : (1024ull * 1024ull * 1024ull);
      const size_t bytes_per_tok =
          static_cast<size_t>(std::max(1, n_global_visits_)) *
          static_cast<size_t>(std::max(1, arch_.n_kv_heads)) * 2u *
          (tq_kv::kv_head_payload_bytes(gq, arch_.head_dim) + tq_kv::kv_head_scale_bytes(gq));
      const int32_t max_toks =
          static_cast<int32_t>((avail / std::max<size_t>(bytes_per_tok, 1u)) / slots);
      const int32_t aligned = (max_toks / 4096) * 4096;
      return std::max(8192, std::min(aligned, 262144));
    }
    return (gq == tq_kv::VellumKvQuantMode::TQ4)
               ? 262144
               : ((gq == tq_kv::VellumKvQuantMode::TQ8) ? 131072 : 65536);
  }

  [[nodiscard]] int64_t compute_total_global_kv_tokens(tq_kv::VellumKvQuantMode gq) const noexcept {
    if (opts_.total_global_kv_tokens >= 4096) {
      return opts_.total_global_kv_tokens;
    }
    if (const char* ov = std::getenv("ANNUL_TOTAL_GLOB_KV_TOKENS"); ov && *ov) {
      const int64_t v = std::strtoll(ov, nullptr, 10);
      if (v >= 4096) return v;
    }
    const int32_t per_slot = std::min(opts_.max_ctx_per_slot, compute_glob_ctx_cap(gq));
    return static_cast<int64_t>(std::max(1, opts_.max_slots)) *
           static_cast<int64_t>(std::max(4096, per_slot));
  }

  [[nodiscard]] bool upload_slice_h2d(
      hip_arena::UmaSlice& dst, const void* src, size_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    if (dst.host_ptr) {
      std::memcpy(dst.host_ptr, src, bytes);
      return true;
    }
#if defined(ANNUL_HAS_CATALYST_CUDA)
    return cuda_rt_ && cuda_rt_->copy_h2d(dst.dev_ptr, src, bytes, err);
#else
    (void)err;
    return false;
#endif
  }

  [[nodiscard]] bool download_slice_d2h(
      void* dst, const hip_arena::UmaSlice& src, size_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    if (src.host_ptr) {
      if (dst != src.host_ptr) std::memcpy(dst, src.host_ptr, bytes);
      return true;
    }
#if defined(ANNUL_HAS_CATALYST_CUDA)
    return cuda_rt_ && cuda_rt_->copy_d2h(dst, src.dev_ptr, bytes, err);
#else
    (void)err;
    return false;
#endif
  }

  [[nodiscard]] bool copy_slice_d2d(
      hip_arena::UmaSlice& dst, size_t dst_off,
      const hip_arena::UmaSlice& src, size_t src_off,
      size_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    if (dst.host_ptr && src.host_ptr) {
      std::memcpy(static_cast<uint8_t*>(dst.host_ptr) + dst_off,
                  static_cast<const uint8_t*>(src.host_ptr) + src_off, bytes);
      return true;
    }
#if defined(ANNUL_HAS_CATALYST_CUDA)
    return cuda_rt_ &&
           cuda_rt_->copy_d2d(static_cast<uint8_t*>(dst.dev_ptr) + dst_off,
                              static_cast<const uint8_t*>(src.dev_ptr) + src_off, bytes, err);
#else
    (void)err;
    return false;
#endif
  }

  [[nodiscard]] bool zero_slice_range(
      hip_arena::UmaSlice& dst, size_t off, size_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    if (dst.host_ptr) {
      std::memset(static_cast<uint8_t*>(dst.host_ptr) + off, 0, bytes);
      return true;
    }
#if defined(ANNUL_HAS_CATALYST_CUDA)
    return cuda_rt_ &&
           cuda_rt_->memset_d8(static_cast<uint8_t*>(dst.dev_ptr) + off, 0u, bytes, err);
#else
    (void)err;
    return false;
#endif
  }

#if ANNUL_HAS_CATALYST_BACKEND
  detail::CatalystBurstBuilder make_catalyst_burst() noexcept {
#if defined(ANNUL_HAS_CATALYST_AQL)
    return detail::CatalystBurstBuilder(*kfd_rt_, hsaco_mod_);
#else
    return detail::CatalystBurstBuilder(*cuda_rt_, cuda_mod_);
#endif
  }
#endif

#if defined(ANNUL_HAS_CATALYST_AQL)
  bool ensure_catalyst_device_active(std::string& err) {
    if (hip_device_active_) return true;
    const std::string hsaco_path = detail::resolve_catalyst_hsaco_path(opts_, err);
    if (hsaco_path.empty()) return false;

    catalyst::KfdRuntimeConfig kcfg{};
    kcfg.device_ordinal = static_cast<uint32_t>(std::max(0, opts_.device_ordinal));
    if (const char* ec = std::getenv("ANNUL_CATALYST_EXT_COHERENT"); ec && ec[0] == '1') {
      kcfg.prefer_ext_coherent = true;
    }
    if (const char* pr = std::getenv("ANNUL_HIP_PROFILE"); pr && pr[0] == '1') {
      kcfg.enable_profiling = true;
    }
    if (kfd_rt_ && kfd_rt_->is_initialized()) {
      kfd_rt_->free_buffer(direct_kernarg_slab_);
      kfd_rt_->unload_hsaco(hsaco_mod_);
      kfd_rt_->shutdown();
    }
    kfd_rt_ = std::make_unique<catalyst::KfdRuntime>(kcfg);
    if (!kfd_rt_->init(err)) {
      kfd_rt_.reset();
      return false;
    }
    if (!kfd_rt_->load_hsaco_file(hsaco_path, hsaco_mod_, err)) {
      kfd_rt_->shutdown();
      kfd_rt_.reset();
      return false;
    }
    if (!k_.resolve_all(hsaco_mod_, err)) {
      kfd_rt_->unload_hsaco(hsaco_mod_);
      kfd_rt_->shutdown();
      kfd_rt_.reset();
      return false;
    }

    const auto& node = kfd_rt_->node();
    dev_info_ = {};
    dev_info_.device_ordinal = opts_.device_ordinal;
    dev_info_.gcn_arch_name = node.gcn_arch_name();
    if (dev_info_.gcn_arch_name.empty()) dev_info_.gcn_arch_name = "gfx1151";
    dev_info_.compute_units = static_cast<int32_t>(node.compute_units());
    dev_info_.wavefront_size = node.wave_front_size > 0 ? static_cast<int32_t>(node.wave_front_size) : 32;
    dev_info_.is_uma = (node.local_mem_size == 0);
    dev_info_.total_vram_bytes = 112ull * 1024ull * 1024ull * 1024ull;

    hip_arena::UmaSlabArenaConfig arena_cfg{};
    arena_cfg.slab_bytes = opts_.uma_slab_bytes;
    arena_cfg.max_total_bytes = 112ull * 1024ull * 1024ull * 1024ull;
    arena_cfg.coherent_uma = true;
    uma_arena_ = std::make_unique<hip_arena::UmaSlabArena>(
        arena_cfg, hip_arena::make_kfd_uma_ops(*kfd_rt_));

    hip_device_active_ = true;
    return true;
  }
#elif defined(ANNUL_HAS_CATALYST_CUDA)
  bool ensure_catalyst_device_active(std::string& err) {
    if (hip_device_active_) return true;
    const std::string cubin_path = detail::resolve_catalyst_cubin_path(opts_, err);
    if (cubin_path.empty()) return false;

    if (cuda_rt_ && cuda_rt_->is_initialized()) {
      cuda_rt_->unload_module(cuda_mod_);
      cuda_rt_->shutdown();
    }
    cuda_rt_ = std::make_unique<catalyst_cuda::CudaRuntime>();
    if (!cuda_rt_->init(std::max(0, opts_.device_ordinal), err)) {
      cuda_rt_.reset();
      return false;
    }
    if (!cuda_rt_->load_cubin_file(cubin_path, cuda_mod_, err)) {
      cuda_rt_->shutdown();
      cuda_rt_.reset();
      return false;
    }
    if (!k_.resolve_all(cuda_mod_, err)) {
      cuda_rt_->unload_module(cuda_mod_);
      cuda_rt_->shutdown();
      cuda_rt_.reset();
      return false;
    }

    dev_info_ = {};
    dev_info_.device_ordinal = opts_.device_ordinal;
    dev_info_.gcn_arch_name = cuda_rt_->arch_name();
    dev_info_.compute_units = cuda_rt_->sm_count();
    dev_info_.wavefront_size = cuda_rt_->warp_size();
    dev_info_.is_uma = false;
    dev_info_.total_vram_bytes = cuda_rt_->total_vram_bytes();

    hip_arena::UmaSlabArenaConfig arena_cfg{};
    arena_cfg.slab_bytes = std::min<size_t>(opts_.uma_slab_bytes, 64ull * 1024ull * 1024ull);
    arena_cfg.max_total_bytes = dev_info_.total_vram_bytes > 0u
                                    ? dev_info_.total_vram_bytes
                                    : (24ull * 1024ull * 1024ull * 1024ull);
    arena_cfg.coherent_uma = false;
    uma_arena_ = std::make_unique<hip_arena::UmaSlabArena>(
        arena_cfg, hip_arena::make_cuda_device_ops(*cuda_rt_));

    hip_device_active_ = true;
    return true;
  }
#endif

#if ANNUL_VELLUM_HAS_GPU
  void emit_copy_f32(const float* src, float* dst, size_t n) noexcept {
    if (n == 0) return;
#if ANNUL_HAS_CATALYST_BACKEND
    const size_t work = ((n & 3u) == 0u &&
                         ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u))
                            ? (n >> 2u)
                            : n;
    VELLUM_GPU_LAUNCH(
        copy_f32, engine_hip_kernels::k_engine_copy_f32,
        (work + 255u) / 256u, 1, 1, 256, 1, 1, src, dst, n);
#else
    (void)hipMemcpyAsync(dst, src, n * sizeof(float), hipMemcpyDeviceToDevice, hip_stream_);
#endif
  }

#if ANNUL_HAS_CATALYST_BACKEND
  void emit_copy_u16(const uint16_t* src, uint16_t* dst, size_t n) noexcept {
    if (n == 0) return;
    const size_t work = ((n & 7u) == 0u &&
                         ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u))
                            ? (n >> 3u)
                            : n;
    VELLUM_GPU_LAUNCH(
        copy_u16, engine_hip_kernels::k_engine_copy_u16,
        (work + 255u) / 256u, 1, 1, 256, 1, 1, src, dst, n);
  }
#endif

  bool sync_device_page_tables(std::string& err) {
    if (!dev_kv_.allocated || !kv_mgr_) return true;
#if ANNUL_HAS_CATALYST_BACKEND
    if (!synchronize(err)) return false;
#else
    (void)err;
#endif
    const int32_t swa_pages_each = arch_.swa_ring / opts_.kv_page_tokens;
    std::vector<int32_t> pt_host;
    for (int32_t sv = 0; sv < std::max(1, n_swa_visits_); ++sv) {
      pt_host.assign(static_cast<size_t>(opts_.max_slots * swa_pages_each), -1);
      for (int32_t s = 0; s < opts_.max_slots; ++s) {
        for (int32_t p = 0; p < swa_pages_each; ++p) {
          pt_host[static_cast<size_t>(s * swa_pages_each + p)] =
              kv_mgr_->swa_physical_page(s, sv, p * opts_.kv_page_tokens);
        }
      }
      auto& dst = dev_kv_.swa_pt[static_cast<size_t>(sv)];
#if ANNUL_HAS_CATALYST_BACKEND
      if (!upload_slice_h2d(dst, pt_host.data(), pt_host.size() * sizeof(int32_t), err)) return false;
#else
      (void)hipMemcpyAsync(
          dst.dev_ptr, pt_host.data(),
          pt_host.size() * sizeof(int32_t), hipMemcpyHostToDevice, hip_stream_);
#endif
    }
    for (int32_t gv = 0; gv < std::max(1, n_global_visits_); ++gv) {
      pt_host.assign(
          static_cast<size_t>(opts_.max_slots * dev_kv_.max_glob_pages_per_slot), -1);
      for (int32_t s = 0; s < opts_.max_slots; ++s) {
        for (int32_t p = 0; p < dev_kv_.max_glob_pages_per_slot; ++p) {
          pt_host[static_cast<size_t>(s * dev_kv_.max_glob_pages_per_slot + p)] =
              kv_mgr_->global_physical_page(s, gv, p * opts_.kv_page_tokens);
        }
      }
      auto& dst = dev_kv_.glob_pt[static_cast<size_t>(gv)];
#if ANNUL_HAS_CATALYST_BACKEND
      if (!upload_slice_h2d(dst, pt_host.data(), pt_host.size() * sizeof(int32_t), err)) return false;
#else
      (void)hipMemcpyAsync(
          dst.dev_ptr, pt_host.data(),
          pt_host.size() * sizeof(int32_t), hipMemcpyHostToDevice, hip_stream_);
#endif
    }
#if ANNUL_HAS_CATALYST_BACKEND
    std::atomic_thread_fence(std::memory_order_release);
#endif
    dev_kv_.synced_ptr_gen = kv_mgr_->ptr_gen();
    return true;
  }

  bool alloc_device_slice(size_t bytes, hip_arena::UmaSlice& dst, std::string& err) {
    if (dst.valid) uma_arena_->free(dst);
    auto sl = uma_arena_->allocate(std::max<size_t>(bytes, 256u));
    if (!sl.has_value()) {
      err = "VellumHipEngine: device scratch UMA allocation failed";
      return false;
    }
    dst = *sl;
    return true;
  }

  bool ensure_device_kv_and_scratch(int32_t M, int32_t logit_rows, std::string& err) {
    const int32_t D = arch_.hidden;
    const int32_t H = arch_.n_q_heads;
    const int32_t KV = arch_.n_kv_heads;
    const int32_t hd = arch_.head_dim;
    const int32_t q_dim = H * hd;
    const int32_t kv_dim = KV * hd;
    const int32_t nv = std::max(1, arch_.n_visits);

    if (!dev_kv_.allocated) {
      const int32_t swa_pages_each = arch_.swa_ring / opts_.kv_page_tokens;
      const size_t page_bytes =
          static_cast<size_t>(opts_.kv_page_tokens) * static_cast<size_t>(kv_dim) * sizeof(uint16_t);
      const tq_kv::VellumKvQuantMode gq =
          (hd == 128) ? opts_.global_kv_quant : tq_kv::VellumKvQuantMode::FP16;
      const size_t glob_page_bytes =
          static_cast<size_t>(opts_.kv_page_tokens) * static_cast<size_t>(KV) *
          tq_kv::kv_head_payload_bytes(gq, hd);
      const size_t glob_scale_page_bytes =
          static_cast<size_t>(opts_.kv_page_tokens) * static_cast<size_t>(KV) *
          tq_kv::kv_head_scale_bytes(gq);
      const size_t swa_pages =
          static_cast<size_t>(opts_.max_slots) * static_cast<size_t>(std::max(1, n_swa_visits_)) *
          static_cast<size_t>(swa_pages_each);
      const int64_t total_g_tokens = compute_total_global_kv_tokens(gq);
      const size_t total_g_pages_per_visit = static_cast<size_t>(std::max<int64_t>(
          64, (total_g_tokens + opts_.kv_page_tokens - 1) / opts_.kv_page_tokens));
      const size_t glob_pages =
          static_cast<size_t>(std::max(1, n_global_visits_)) * total_g_pages_per_visit;
      // Allow any single slot's page table to address the full shared pool up to max_ctx_per_slot
      // (e.g. 1M tokens per slot drawing elastically from an 8M shared TQ4 pool on Strix Halo!).
      const int32_t max_shared_pages = static_cast<int32_t>(std::min<size_t>(
          static_cast<size_t>(std::max(64, opts_.max_ctx_per_slot / opts_.kv_page_tokens)),
          total_g_pages_per_visit));
      const int32_t glob_pages_per_slot = std::max(64, max_shared_pages);
      dev_kv_.max_glob_pages_per_slot = glob_pages_per_slot;
      dev_kv_.glob_page_bytes = glob_page_bytes;
      dev_kv_.glob_scale_page_bytes = glob_scale_page_bytes;

      if (!alloc_device_slice(swa_pages * page_bytes, dev_kv_.swa_pool_k, err) ||
          !alloc_device_slice(swa_pages * page_bytes, dev_kv_.swa_pool_v, err) ||
          !alloc_device_slice(glob_pages * glob_page_bytes, dev_kv_.glob_pool_k, err) ||
          !alloc_device_slice(glob_pages * glob_page_bytes, dev_kv_.glob_pool_v, err)) {
        return false;
      }
      if (glob_scale_page_bytes > 0) {
        if (!alloc_device_slice(glob_pages * glob_scale_page_bytes, dev_kv_.glob_scale_k, err) ||
            !alloc_device_slice(glob_pages * glob_scale_page_bytes, dev_kv_.glob_scale_v, err)) {
          return false;
        }
      }
      dev_kv_.swa_pt.resize(static_cast<size_t>(std::max(1, n_swa_visits_)));
      for (auto& pt : dev_kv_.swa_pt) {
        if (!alloc_device_slice(
                static_cast<size_t>(opts_.max_slots) * static_cast<size_t>(swa_pages_each) *
                    sizeof(int32_t),
                pt, err)) {
          return false;
        }
      }
      dev_kv_.glob_pt.resize(static_cast<size_t>(std::max(1, n_global_visits_)));
      for (auto& pt : dev_kv_.glob_pt) {
        if (!alloc_device_slice(
                static_cast<size_t>(opts_.max_slots) * static_cast<size_t>(glob_pages_per_slot) *
                    sizeof(int32_t),
                pt, err)) {
          return false;
        }
      }
      const size_t sc_kv_bytes =
          static_cast<size_t>(opts_.max_slots) * static_cast<size_t>(nv) * 3u *
          static_cast<size_t>(kv_dim) * sizeof(uint16_t);
      const size_t sc_d_bytes =
          static_cast<size_t>(opts_.max_slots) * static_cast<size_t>(nv) * 3u *
          static_cast<size_t>(D) * sizeof(uint16_t);
      if (!alloc_device_slice(sc_kv_bytes, dev_kv_.sconv_k_live, err) ||
          !alloc_device_slice(sc_kv_bytes * 5u, dev_kv_.sconv_k_trace, err) ||
          !alloc_device_slice(sc_kv_bytes, dev_kv_.sconv_k_sealed, err) ||
          !alloc_device_slice(sc_kv_bytes, dev_kv_.sconv_v_live, err) ||
          !alloc_device_slice(sc_kv_bytes * 5u, dev_kv_.sconv_v_trace, err) ||
          !alloc_device_slice(sc_kv_bytes, dev_kv_.sconv_v_sealed, err) ||
          !alloc_device_slice(sc_d_bytes, dev_kv_.sconv_pa_live, err) ||
          !alloc_device_slice(sc_d_bytes * 5u, dev_kv_.sconv_pa_trace, err) ||
          !alloc_device_slice(sc_d_bytes, dev_kv_.sconv_pa_sealed, err) ||
          !alloc_device_slice(sc_d_bytes, dev_kv_.sconv_pf_live, err) ||
          !alloc_device_slice(sc_d_bytes * 5u, dev_kv_.sconv_pf_trace, err) ||
          !alloc_device_slice(sc_d_bytes, dev_kv_.sconv_pf_sealed, err)) {
        return false;
      }
      dev_kv_.sealed_seq_len.fill(-1);
#if ANNUL_HAS_CATALYST_BACKEND
      if (!zero_slice_range(dev_kv_.sconv_k_live, 0, sc_kv_bytes, err) ||
          !zero_slice_range(dev_kv_.sconv_v_live, 0, sc_kv_bytes, err) ||
          !zero_slice_range(dev_kv_.sconv_pa_live, 0, sc_d_bytes, err) ||
          !zero_slice_range(dev_kv_.sconv_pf_live, 0, sc_d_bytes, err)) {
        return false;
      }
      std::atomic_thread_fence(std::memory_order_release);
#else
      (void)hipMemsetAsync(dev_kv_.sconv_k_live.dev_ptr, 0, sc_kv_bytes, hip_stream_);
      (void)hipMemsetAsync(dev_kv_.sconv_v_live.dev_ptr, 0, sc_kv_bytes, hip_stream_);
      (void)hipMemsetAsync(dev_kv_.sconv_pa_live.dev_ptr, 0, sc_d_bytes, hip_stream_);
      (void)hipMemsetAsync(dev_kv_.sconv_pf_live.dev_ptr, 0, sc_d_bytes, hip_stream_);
#endif
      dev_kv_.allocated = true;
    }

    // Sync host KV page tables -> device whenever kv_mgr_->ptr_gen() advances.
    if (dev_kv_.synced_ptr_gen != kv_mgr_->ptr_gen()) {
      if (!sync_device_page_tables(err)) return false;
    }

    if (M <= dev_scratch_.cap_rows && logit_rows <= dev_scratch_.cap_logit_rows) return true;
#if ANNUL_HAS_CATALYST_BACKEND
    if (!synchronize(err)) return false;
#endif
    const int32_t new_m = std::max(M, std::max(32, dev_scratch_.cap_rows));
    const int32_t new_l = std::max(logit_rows, std::max(32, dev_scratch_.cap_logit_rows));
    const size_t uM = static_cast<size_t>(new_m);
    const size_t uL = static_cast<size_t>(new_l);
    const size_t uMK = uM * static_cast<size_t>(arch_.top_k);
    constexpr size_t kGlobalSplits = 32u;

    const size_t split_rows =
        (hd == 128) ? std::max<size_t>(
                          32u, static_cast<size_t>(opts_.max_slots) *
                                   static_cast<size_t>(kVellumMaxDecodeRowsPerOwner))
                    : uM;
    if (!alloc_device_slice(uM * sizeof(int32_t), dev_scratch_.tokens, err) ||
        !alloc_device_slice(uM * sizeof(hip_ops::QrkvRowMeta), dev_scratch_.row_meta, err) ||
        !alloc_device_slice(uM * sizeof(hip_attn::AttentionRowDesc), dev_scratch_.attn_rows, err) ||
        !alloc_device_slice(uL * sizeof(int32_t), dev_scratch_.want_rows, err) ||
        !alloc_device_slice(kVellumMaxDecodeOwners * sizeof(hip_ops::ShortConvSpanDesc),
                            dev_scratch_.dec_spans, err) ||
        !alloc_device_slice(kVellumMaxPrefillOwners * sizeof(hip_ops::ShortConvSpanDesc),
                            dev_scratch_.pf_spans, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.hidden, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.prelude_hidden, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.normed_cur, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.norm, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.norm_k, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.norm_v, err) ||
        !alloc_device_slice(3u * uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.attnres_out, err) ||
        !alloc_device_slice(4u * uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.msg_out, err) ||
        !alloc_device_slice(3u * uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.ctrl_tmp, err) ||
        !alloc_device_slice(3u * uM * 2u * sizeof(float), dev_scratch_.msggate_inv, err) ||
        !alloc_device_slice(3u * uM * static_cast<size_t>(std::max(64, dev_model_.loop_gate_rank)) * sizeof(float),
                            dev_scratch_.msggate_z, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(KV * 4) * sizeof(float), dev_scratch_.k_dyn_w, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(KV * 4) * sizeof(float), dev_scratch_.v_dyn_w, err) ||
        !alloc_device_slice(
            std::max<size_t>(
                uM * static_cast<size_t>(std::max(2 * D, q_dim)),
                static_cast<size_t>(opts_.max_slots) *
                    static_cast<size_t>(hip_dspark::kDSparkBlockSize) *
                    static_cast<size_t>(std::max({D, q_dim, dspark_arch_.inter}))) *
                sizeof(uint16_t),
            dev_scratch_.act_bf16, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(q_dim) * sizeof(float), dev_scratch_.q_raw, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(kv_dim) * sizeof(float), dev_scratch_.k_raw, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(kv_dim) * sizeof(float), dev_scratch_.v_raw, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(kv_dim) * sizeof(float), dev_scratch_.k_conv, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(kv_dim) * sizeof(float), dev_scratch_.v_conv, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(q_dim) * sizeof(float), dev_scratch_.q_norm, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(H * arch_.d_rel) * sizeof(float),
                            dev_scratch_.r_raw, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(H * arch_.d_rel) * sizeof(float),
                            dev_scratch_.r_clip, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(H * arch_.rel_extent) * sizeof(float),
                            dev_scratch_.rel_bias, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(q_dim) * sizeof(float), dev_scratch_.gate, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(H) * sizeof(float), dev_scratch_.sink, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(q_dim) * sizeof(float),
                            dev_scratch_.attn_out, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.o_proj, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float),
                            dev_scratch_.post_conv, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(arch_.n_experts) * sizeof(float),
                            dev_scratch_.router_logits, err) ||
        !alloc_device_slice(uMK * sizeof(int32_t), dev_scratch_.topk_ids, err) ||
        !alloc_device_slice(uMK * sizeof(float), dev_scratch_.topk_weights, err) ||
        !alloc_device_slice(static_cast<size_t>(arch_.n_experts + 1) * sizeof(int32_t),
                            dev_scratch_.expert_offsets, err) ||
        !alloc_device_slice(uMK * sizeof(int32_t), dev_scratch_.bucket_tok, err) ||
        !alloc_device_slice(uMK * sizeof(int32_t), dev_scratch_.bucket_slot, err) ||
        !alloc_device_slice(uMK * sizeof(int32_t), dev_scratch_.slot_to_bucket, err) ||
        !alloc_device_slice((uMK + static_cast<size_t>(arch_.n_experts)) *
                                sizeof(hip_gemm_moe::ExpertTileTicket),
                            dev_scratch_.tickets, err) ||
        !alloc_device_slice(sizeof(int32_t), dev_scratch_.num_tickets, err) ||
        !alloc_device_slice(uMK * static_cast<size_t>(arch_.inter) * sizeof(float),
                            dev_scratch_.moe_mid, err) ||
        !alloc_device_slice(uMK * static_cast<size_t>(D) * sizeof(float),
                            dev_scratch_.moe_slot_out, err) ||
        !alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), dev_scratch_.moe_out, err) ||
        !alloc_device_slice(split_rows * static_cast<size_t>(H) * kGlobalSplits * sizeof(float),
                            dev_scratch_.split_m, err) ||
        !alloc_device_slice(split_rows * static_cast<size_t>(H) * kGlobalSplits * sizeof(float),
                            dev_scratch_.split_l, err) ||
        !alloc_device_slice(split_rows * static_cast<size_t>(H) * kGlobalSplits * static_cast<size_t>(hd) *
                                sizeof(float),
                            dev_scratch_.split_o, err) ||
        !alloc_device_slice(uL * static_cast<size_t>(D) * sizeof(float),
                            dev_scratch_.final_norm, err) ||
        !alloc_device_slice(uL * static_cast<size_t>(arch_.vocab_size) * sizeof(float),
                            dev_scratch_.logits, err)) {
      return false;
    }
    for (auto& blk : dev_scratch_.attnres_blocks) {
      if (!alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), blk, err)) return false;
    }
    for (auto& lb : dev_scratch_.loop_bank) {
      if (!alloc_device_slice(uM * static_cast<size_t>(D) * sizeof(float), lb, err)) return false;
    }
    dev_scratch_.cap_rows = new_m;
    dev_scratch_.cap_logit_rows = new_l;
    ++dev_scratch_.scratch_gen;
    return true;
  }

  bool ensure_dspark_device_state(int32_t tap_rows, std::string& err) {
    const int32_t D = dspark_arch_.hidden;
    const int32_t H = dspark_arch_.n_q_heads;
    const int32_t KV = dspark_arch_.n_kv_heads;
    const int32_t hd = dspark_arch_.head_dim;
    const int32_t inter = dspark_arch_.inter;
    const int32_t R = dspark_arch_.markov_rank;
    const int32_t q_dim = H * hd;
    const int32_t kv_dim = KV * hd;
    const int32_t qkv_dim = q_dim + 2 * kv_dim;

    if (!dev_kv_.ds_allocated) {
      const int32_t swa_cap = std::max(2048, dspark_arch_.swa_window + 1024);
      int32_t ds_full_cap_limit =
          (dev_info_.total_vram_bytes > 0u &&
           dev_info_.total_vram_bytes < 32ull * 1024ull * 1024ull * 1024ull)
              ? 16384
              : (opts_.max_slots > 12 ? 32768 : 65536);
      if (const char* ds_ov = std::getenv("ANNUL_DSPARK_FULL_CAP"); ds_ov && *ds_ov) {
        const int32_t v = std::atoi(ds_ov);
        if (v >= 4096) ds_full_cap_limit = v;
      }
      const int32_t full_cap = std::max(4096, std::min(opts_.max_ctx_per_slot, ds_full_cap_limit));
      dev_kv_.ds_swa_ring_cap = swa_cap;
      dev_kv_.ds_full_ring_cap = full_cap;
      dev_kv_.ds_frnn_ring_cap = full_cap;

      for (int32_t l = 0; l < hip_dspark::kDSparkLayers; ++l) {
        const size_t li = static_cast<size_t>(l);
        const int32_t cap_l = dev_dspark_.layers[li].is_swa ? swa_cap : full_cap;
        const size_t ring_bytes =
            static_cast<size_t>(cap_l) * static_cast<size_t>(kv_dim) * sizeof(uint16_t);
        dev_kv_.ds_slot_k[li].resize(static_cast<size_t>(opts_.max_slots));
        dev_kv_.ds_slot_v[li].resize(static_cast<size_t>(opts_.max_slots));
        std::vector<uint16_t*> kptrs(static_cast<size_t>(opts_.max_slots));
        std::vector<uint16_t*> vptrs(static_cast<size_t>(opts_.max_slots));
        for (int32_t s = 0; s < opts_.max_slots; ++s) {
          if (!alloc_device_slice(ring_bytes, dev_kv_.ds_slot_k[li][static_cast<size_t>(s)], err) ||
              !alloc_device_slice(ring_bytes, dev_kv_.ds_slot_v[li][static_cast<size_t>(s)], err)) {
            return false;
          }
          kptrs[static_cast<size_t>(s)] =
              static_cast<uint16_t*>(dev_kv_.ds_slot_k[li][static_cast<size_t>(s)].dev_ptr);
          vptrs[static_cast<size_t>(s)] =
              static_cast<uint16_t*>(dev_kv_.ds_slot_v[li][static_cast<size_t>(s)].dev_ptr);
        }
        if (!copy_bytes_to_slice(kptrs.data(), kptrs.size() * sizeof(uint16_t*),
                                 dev_kv_.ds_k_ptrs[li], err) ||
            !copy_bytes_to_slice(vptrs.data(), vptrs.size() * sizeof(uint16_t*),
                                 dev_kv_.ds_v_ptrs[li], err)) {
          return false;
        }
      }
      const size_t frnn_bytes =
          static_cast<size_t>(full_cap) * static_cast<size_t>(D) * sizeof(uint16_t);
      dev_kv_.ds_slot_frnn.resize(static_cast<size_t>(opts_.max_slots));
      std::vector<uint16_t*> fptrs(static_cast<size_t>(opts_.max_slots));
      for (int32_t s = 0; s < opts_.max_slots; ++s) {
        if (!alloc_device_slice(frnn_bytes, dev_kv_.ds_slot_frnn[static_cast<size_t>(s)], err)) {
          return false;
        }
        fptrs[static_cast<size_t>(s)] =
            static_cast<uint16_t*>(dev_kv_.ds_slot_frnn[static_cast<size_t>(s)].dev_ptr);
      }
      if (!copy_bytes_to_slice(fptrs.data(), fptrs.size() * sizeof(uint16_t*),
                               dev_kv_.ds_frnn_ptrs, err)) {
        return false;
      }

      const size_t max_owners = static_cast<size_t>(std::max(1, opts_.max_slots));
      const size_t max_b = max_owners * static_cast<size_t>(hip_dspark::kDSparkBlockSize);
      constexpr size_t kMaxCand = 512u;
      if (!alloc_device_slice(max_owners * sizeof(int32_t), dev_scratch_.ds_slots, err) ||
          !alloc_device_slice(max_owners * sizeof(int32_t), dev_scratch_.ds_anchor_toks, err) ||
          !alloc_device_slice(max_owners * sizeof(int32_t), dev_scratch_.ds_anchor_pos, err) ||
          !alloc_device_slice(max_owners * sizeof(int32_t), dev_scratch_.ds_prev_toks, err) ||
          !alloc_device_slice(max_owners * sizeof(float), dev_scratch_.ds_temps, err) ||
          !alloc_device_slice(max_owners * kVellumMaxDSparkDraft * sizeof(double),
                              dev_scratch_.ds_uniforms, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(D) * sizeof(float), dev_scratch_.ds_x, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(std::max({D, inter, q_dim})) * sizeof(uint16_t),
                              dev_scratch_.ds_x_bf16, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(qkv_dim) * sizeof(float), dev_scratch_.ds_qkv, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(q_dim) * sizeof(float), dev_scratch_.ds_q, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(kv_dim) * sizeof(float), dev_scratch_.ds_k, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(kv_dim) * sizeof(float), dev_scratch_.ds_v, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(H) * 16u * sizeof(float),
                              dev_scratch_.ds_part_m, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(H) * 16u * sizeof(float),
                              dev_scratch_.ds_part_l, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(H) * 16u * static_cast<size_t>(hd) *
                                  sizeof(float),
                              dev_scratch_.ds_part_o, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(q_dim) * sizeof(float), dev_scratch_.ds_attn, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(D) * sizeof(float), dev_scratch_.ds_proj, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(2 * inter) * sizeof(float), dev_scratch_.ds_gu, err) ||
          !alloc_device_slice(max_b * static_cast<size_t>(inter) * sizeof(float), dev_scratch_.ds_mid, err) ||
          !alloc_device_slice(max_owners * kVellumMaxDSparkDraft * static_cast<size_t>(D) *
                                  sizeof(float),
                              dev_scratch_.ds_scr_cur, err) ||
          !alloc_device_slice(max_owners * static_cast<size_t>(D) * sizeof(float),
                              dev_scratch_.ds_frnn, err) ||
          !alloc_device_slice(max_owners * static_cast<size_t>(R) * sizeof(float),
                              dev_scratch_.ds_state_a, err) ||
          !alloc_device_slice(max_owners * static_cast<size_t>(R) * sizeof(float),
                              dev_scratch_.ds_state_b, err) ||
          !alloc_device_slice(max_owners * static_cast<size_t>(R) * sizeof(float),
                              dev_scratch_.ds_latent, err) ||
          !alloc_device_slice(max_owners * kVellumMaxDSparkDraft * kMaxCand *
                                  sizeof(int32_t),
                              dev_scratch_.ds_cand_ids, err) ||
          !alloc_device_slice(max_owners * kVellumMaxDSparkDraft * kMaxCand *
                                  sizeof(float),
                              dev_scratch_.ds_cand_base, err) ||
          !alloc_device_slice(max_owners * kMaxCand * sizeof(float),
                              dev_scratch_.ds_cand_out, err) ||
          !alloc_device_slice(max_owners * static_cast<size_t>(D) * sizeof(float),
                              dev_scratch_.ds_corr, err) ||
          !alloc_device_slice(max_owners * kVellumMaxDSparkDraft * sizeof(int32_t),
                              dev_scratch_.ds_out_tokens, err)) {
        return false;
      }
      dev_kv_.ds_allocated = true;
    }

    if (tap_rows > dev_scratch_.ds_tap_cap_rows) {
      const int32_t new_tr = std::max(tap_rows, std::max(32, dev_scratch_.ds_tap_cap_rows));
      for (int32_t t = 0; t < kVellumDSparkTapCount; ++t) {
        if (!alloc_device_slice(
                static_cast<size_t>(new_tr) * static_cast<size_t>(D) * sizeof(float),
                dev_scratch_.ds_taps[static_cast<size_t>(t)], err)) {
          return false;
        }
      }
      if (!alloc_device_slice(
              static_cast<size_t>(new_tr) * static_cast<size_t>(D) * sizeof(float),
              dev_scratch_.ds_ctx_fused, err) ||
          !alloc_device_slice(
              static_cast<size_t>(new_tr) * static_cast<size_t>(2 * kv_dim) * sizeof(float),
              dev_scratch_.ds_ctx_kv, err)) {
        return false;
      }
      dev_scratch_.ds_tap_cap_rows = new_tr;
      ++dev_scratch_.scratch_gen;
    }
    return true;
  }

  void launch_message_gate_hip(
      const float* d_h_cur,
      const float* d_h_msg,
      const uint16_t* d_w_down_bf16,
      const uint16_t* d_w_forget_bf16,
      const uint16_t* d_w_gain_bf16,
      float* d_out,
      int32_t M,
      int32_t D,
      int32_t rank,
      bool precomputed_inv = false) noexcept {
    if (M >= 33 && (D & 7) == 0 && (rank & 31) == 0) {
      auto* z_f32 = static_cast<float*>(dev_scratch_.msggate_z.dev_ptr);
      VELLUM_GPU_LAUNCH(
          msggate_norm_down_wmma,
          engine_hip_kernels::k_engine_msggate_norm_down_wmma,
          (rank + 63) / 64, (M + 63) / 64, 1, 128, 1, 1,
          d_h_cur, d_h_msg, d_w_down_bf16, z_f32, M, D, rank, arch_.rms_eps);
      VELLUM_GPU_LAUNCH(
          msggate_up_combine_wmma,
          engine_hip_kernels::k_engine_msggate_up_combine_wmma,
          (D + 63) / 64, (M + 127) / 128, 1, 256, 1, 1,
          d_h_cur, d_h_msg, z_f32, d_w_forget_bf16, d_w_gain_bf16, d_out, M, D, rank);
      return;
    }
    if (!precomputed_inv) {
      VELLUM_GPU_LAUNCH(
          msggate_norms_f32,
          engine_hip_kernels::k_engine_msggate_norms_f32,
          M, 1, 1, 256, 1, 1,
          d_h_cur, d_h_msg, static_cast<float*>(dev_scratch_.msggate_inv.dev_ptr),
          M, D, arch_.rms_eps);
    }
    if (M <= 32 && (D & 7) == 0 && rank <= 64) {
      const auto* inv_ptr = static_cast<const float*>(dev_scratch_.msggate_inv.dev_ptr);
      auto* z_ptr = static_cast<float*>(dev_scratch_.msggate_z.dev_ptr);
      const uint32_t dgx = static_cast<uint32_t>(rank);
      const uint32_t agx = static_cast<uint32_t>((D + 3) / 4);
      if (M == 1) {
        VELLUM_GPU_LAUNCH(
            msggate_down_bf16_mr1,
            engine_hip_kernels::k_engine_msggate_down_bf16_multirow<1>,
            dgx, 1, 1, 128, 1, 1,
            d_h_cur, d_h_msg, inv_ptr, d_w_down_bf16, z_ptr, M, D, rank);
        VELLUM_GPU_LAUNCH(
            msggate_apply_bf16_mr1,
            engine_hip_kernels::k_engine_msggate_apply_bf16_multirow<1>,
            agx, 1, 1, 128, 1, 1,
            d_h_cur, d_h_msg, z_ptr, d_w_forget_bf16, d_w_gain_bf16, d_out, M, D, rank);
      } else if (M <= 4) {
        VELLUM_GPU_LAUNCH(
            msggate_down_bf16_mr4,
            engine_hip_kernels::k_engine_msggate_down_bf16_multirow<4>,
            dgx, 1, 1, 128, 1, 1,
            d_h_cur, d_h_msg, inv_ptr, d_w_down_bf16, z_ptr, M, D, rank);
        VELLUM_GPU_LAUNCH(
            msggate_apply_bf16_mr4,
            engine_hip_kernels::k_engine_msggate_apply_bf16_multirow<4>,
            agx, 1, 1, 128, 1, 1,
            d_h_cur, d_h_msg, z_ptr, d_w_forget_bf16, d_w_gain_bf16, d_out, M, D, rank);
      } else if (M <= 16) {
        VELLUM_GPU_LAUNCH(
            msggate_down_bf16_mr16,
            engine_hip_kernels::k_engine_msggate_down_bf16_multirow<16>,
            dgx, 1, 1, 128, 1, 1,
            d_h_cur, d_h_msg, inv_ptr, d_w_down_bf16, z_ptr, M, D, rank);
        VELLUM_GPU_LAUNCH(
            msggate_apply_bf16_mr16,
            engine_hip_kernels::k_engine_msggate_apply_bf16_multirow<16>,
            agx, 1, 1, 128, 1, 1,
            d_h_cur, d_h_msg, z_ptr, d_w_forget_bf16, d_w_gain_bf16, d_out, M, D, rank);
      } else {
        VELLUM_GPU_LAUNCH(
            msggate_down_bf16_mr32,
            engine_hip_kernels::k_engine_msggate_down_bf16_multirow<32>,
            dgx, 1, 1, 128, 1, 1,
            d_h_cur, d_h_msg, inv_ptr, d_w_down_bf16, z_ptr, M, D, rank);
        VELLUM_GPU_LAUNCH(
            msggate_apply_bf16_mr32,
            engine_hip_kernels::k_engine_msggate_apply_bf16_multirow<32>,
            agx, 1, 1, 128, 1, 1,
            d_h_cur, d_h_msg, z_ptr, d_w_forget_bf16, d_w_gain_bf16, d_out, M, D, rank);
      }
      return;
    }
    VELLUM_GPU_LAUNCH(
        msggate_down_bf16,
        engine_hip_kernels::k_engine_msggate_down_bf16,
        (rank + 3) / 4, M, 1, 128, 1, 1,
        d_h_cur, d_h_msg, static_cast<const float*>(dev_scratch_.msggate_inv.dev_ptr),
        d_w_down_bf16, static_cast<float*>(dev_scratch_.msggate_z.dev_ptr),
        M, D, rank);
    VELLUM_GPU_LAUNCH(
        msggate_apply_bf16,
        engine_hip_kernels::k_engine_msggate_apply_bf16,
        (D + 3) / 4, M, 1, 128, 1, 1,
        d_h_cur, d_h_msg, static_cast<const float*>(dev_scratch_.msggate_z.dev_ptr),
        d_w_forget_bf16, d_w_gain_bf16, d_out, M, D, rank);
  }

  void launch_bf16_linear_hip(
      const uint16_t* d_w_bf16,
      const float* d_x_f32,
      const float* d_bias,
      float* d_y_f32,
      int32_t M,
      int32_t N,
      int32_t K,
      bool reuse_act_bf16 = false,
      const uint16_t* override_act_bf16 = nullptr) noexcept {
    if (M <= 32 && N <= 256 && (K & 7) == 0 && !override_act_bf16) {
      const uint32_t gx = static_cast<uint32_t>(N);
      if (M == 1) {
        VELLUM_GPU_LAUNCH(
            bf16_gemv_1row_wg_mr1,
            hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv_1row_wg_multirow<1>,
            gx, 1, 1, 32, 1, 1, d_w_bf16, d_x_f32, d_bias, d_y_f32, M, N, K);
      } else if (M <= 4) {
        VELLUM_GPU_LAUNCH(
            bf16_gemv_1row_wg_mr4,
            hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv_1row_wg_multirow<4>,
            gx, 1, 1, 128, 1, 1, d_w_bf16, d_x_f32, d_bias, d_y_f32, M, N, K);
      } else if (M <= 16) {
        VELLUM_GPU_LAUNCH(
            bf16_gemv_1row_wg_mr16,
            hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv_1row_wg_multirow<16>,
            gx, 1, 1, 128, 1, 1, d_w_bf16, d_x_f32, d_bias, d_y_f32, M, N, K);
      } else {
        VELLUM_GPU_LAUNCH(
            bf16_gemv_1row_wg_mr32,
            hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv_1row_wg_multirow<32>,
            gx, 1, 1, 128, 1, 1, d_w_bf16, d_x_f32, d_bias, d_y_f32, M, N, K);
      }
      return;
    }
    if (M >= 8 && ((K & 7) == 0 || M >= 16)) {
      const uint16_t* d_x_bf16 =
          override_act_bf16 ? override_act_bf16
                            : static_cast<const uint16_t*>(dev_scratch_.act_bf16.dev_ptr);
      if (!reuse_act_bf16 && !override_act_bf16) {
        const size_t total = static_cast<size_t>(M) * static_cast<size_t>(K);
        const size_t work = ((total & 3u) == 0u) ? (total >> 2u) : total;
        VELLUM_GPU_LAUNCH(
            f32_to_bf16,
            engine_hip_kernels::k_engine_f32_to_bf16,
            (work + 255u) / 256u, 1, 1, 256, 1, 1,
            d_x_f32, static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr), total);
      }
      if (M >= 128 && M <= 1023 && N <= 128 && (K & 7) == 0) {
        VELLUM_GPU_LAUNCH(
            bf16_wmma_32x32_u4,
            engine_hip_kernels::k_engine_bf16_wmma_32x32_u4,
            (N + 31) / 32, (M + 31) / 32, 1, 128, 1, 1,
            d_w_bf16, d_x_bf16,
            d_bias, d_y_f32, M, N, K);
      } else if (M >= 128 && N >= 128 && (K & 7) == 0) {
        VELLUM_GPU_LAUNCH(
            bf16_wmma_gemm_128x128,
            hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm_128x128,
            (N + 127) / 128, (M + 127) / 128, 1, 256, 1, 1,
            d_w_bf16, d_x_bf16,
            d_bias, d_y_f32, M, N, K);
      } else if (M >= 65 && (K & 7) == 0) {
        hip_gemm_moe::hip_kernels::FusedGemvSlabs6 sl1{};
        sl1.w[0] = d_w_bf16;
        sl1.y[0] = d_y_f32;
        sl1.n[0] = N;
        sl1.off[0] = 0;
        sl1.off[1] = (N + 127) / 128;
        VELLUM_GPU_LAUNCH(
            bf16_wmma_gemm_32x128_fused6,
            hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm_32x128_fused6,
            static_cast<uint32_t>(sl1.off[1]), static_cast<uint32_t>((M + 31) / 32), 1, 256, 1, 1,
            sl1, d_x_bf16, d_bias, M, K, 1);
      } else if (M <= 16 && (K & 63) == 0) {
        hip_gemm_moe::hip_kernels::FusedGemvSlabs6 sl1{};
        sl1.w[0] = d_w_bf16;
        sl1.y[0] = d_y_f32;
        sl1.n[0] = N;
        sl1.off[0] = 0;
        sl1.off[1] = (N + 31) / 32;
        VELLUM_GPU_LAUNCH(
            bf16_wmma_gemm_16x32_fused6,
            hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm_16x32_fused6,
            static_cast<uint32_t>(sl1.off[1]), 1, 1, 128, 1, 1,
            sl1, d_x_bf16, d_bias, M, K, 1);
      } else if (M <= 32 && !d_bias && N <= arch_.hidden && arch_.top_k >= 4 &&
                 (K & 31) == 0 && K >= 1024 && ((M * N) & 3) == 0 &&
                 dev_scratch_.moe_slot_out.dev_ptr != nullptr) {
        hip_gemm_moe::hip_kernels::FusedGemvSlabs6 sl1{};
        sl1.w[0] = d_w_bf16;
        sl1.y[0] = d_y_f32;
        sl1.n[0] = N;
        sl1.off[0] = 0;
        sl1.off[1] = (N + 31) / 32;
        auto* part_ptr = static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr);
        VELLUM_GPU_LAUNCH(
            bf16_wmma_gemm_32x32_splitk_fused6,
            hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm_32x32_splitk_fused6,
            static_cast<uint32_t>(sl1.off[1]), 1, 4, 128, 1, 1,
            sl1, d_x_bf16, part_ptr, M, K, 1, 4);
        const int32_t n_elems = M * N;
        VELLUM_GPU_LAUNCH(
            splitk_reduce4_f32,
            engine_hip_kernels::k_engine_splitk_reduce4_f32,
            static_cast<uint32_t>(((n_elems >> 2) + 255) / 256), 1, 1, 256, 1, 1,
            part_ptr, d_y_f32, n_elems);
      } else if (N >= 64 && (K & 7) == 0) {
        hip_gemm_moe::hip_kernels::FusedGemvSlabs6 sl1{};
        sl1.w[0] = d_w_bf16;
        sl1.y[0] = d_y_f32;
        sl1.n[0] = N;
        sl1.off[0] = 0;
        sl1.off[1] = (N + 63) / 64;
        VELLUM_GPU_LAUNCH(
            bf16_wmma_gemm_32x64_bk32_fast,
            hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm_32x64_bk32_fast,
            static_cast<uint32_t>(sl1.off[1]), static_cast<uint32_t>((M + 31) / 32), 1, 128, 1, 1,
            sl1, d_x_bf16, d_bias, M, K, 1);
      } else if ((K & 7) == 0) {
        hip_gemm_moe::hip_kernels::FusedGemvSlabs6 sl1{};
        sl1.w[0] = d_w_bf16;
        sl1.y[0] = d_y_f32;
        sl1.n[0] = N;
        sl1.off[0] = 0;
        sl1.off[1] = (N + 31) / 32;
        VELLUM_GPU_LAUNCH(
            bf16_wmma_gemm_32x32_fused6,
            hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm_32x32_fused6,
            static_cast<uint32_t>(sl1.off[1]), static_cast<uint32_t>((M + 31) / 32), 1, 128, 1, 1,
            sl1, d_x_bf16, d_bias, M, K, 1);
      } else {
        VELLUM_GPU_LAUNCH(
            bf16_wmma_gemm,
            hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm,
            (N + 31) / 32, (M + 31) / 32, 1, 128, 1, 1,
            d_w_bf16, d_x_bf16,
            d_bias, d_y_f32, M, N, K);
      }
    } else if ((K & 7) == 0) {
      const uint32_t gx = static_cast<uint32_t>((N + 3) / 4);
      if (M == 1) {
        VELLUM_GPU_LAUNCH(
            bf16_gemv_vec8_mr1,
            hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv_vec8_multirow<1>,
            gx, 1, 1, 128, 1, 1, d_w_bf16, d_x_f32, d_bias, d_y_f32, M, N, K);
      } else if (M <= 4) {
        VELLUM_GPU_LAUNCH(
            bf16_gemv_vec8_mr4,
            hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv_vec8_multirow<4>,
            gx, 1, 1, 128, 1, 1, d_w_bf16, d_x_f32, d_bias, d_y_f32, M, N, K);
      } else if (M <= 8) {
        VELLUM_GPU_LAUNCH(
            bf16_gemv_vec8_mr8,
            hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv_vec8_multirow<8>,
            gx, 1, 1, 128, 1, 1, d_w_bf16, d_x_f32, d_bias, d_y_f32, M, N, K);
      } else {
        VELLUM_GPU_LAUNCH(
            bf16_gemv_vec8_mr15,
            hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv_vec8_multirow<15>,
            gx, 1, 1, 128, 1, 1, d_w_bf16, d_x_f32, d_bias, d_y_f32, M, N, K);
      }
    } else {
      VELLUM_GPU_LAUNCH(
          bf16_gemv,
          hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv,
          (N + 3) / 4, M, 1, 128, 1, 1,
          d_w_bf16, d_x_f32, d_bias, d_y_f32, M, N, K);
    }
  }

  bool run_hip_mixed_frame(
      const VellumMixedFrame& frame,
      VellumForwardOutput& out,
      std::string& err) {
    const int32_t M_dec = frame.total_decode_rows();
    const int32_t M_pf = frame.total_prefill_rows();
    const int32_t M = M_dec + M_pf;
    const int32_t logit_rows = frame.total_logit_rows();
    const bool capture_taps = (dspark_loaded_ && dev_dspark_.uploaded && out.capture_dspark_taps);
    if (!ensure_device_kv_and_scratch(M, logit_rows, err)) return false;
    if (capture_taps && !ensure_dspark_device_state(M, err)) return false;

    const int32_t D = arch_.hidden;
    const int32_t H = arch_.n_q_heads;
    const int32_t KV = arch_.n_kv_heads;
    const int32_t hd = arch_.head_dim;
    const int32_t q_dim = H * hd;
    const int32_t kv_dim = KV * hd;
    const int32_t nv = std::max(1, arch_.n_visits);

    std::vector<int32_t> flat_tokens;
    flat_tokens.reserve(static_cast<size_t>(M));
    std::vector<hip_ops::QrkvRowMeta> row_meta;
    row_meta.reserve(static_cast<size_t>(M));
    std::vector<hip_ops::ShortConvSpanDesc> dec_spans;
    std::vector<hip_ops::ShortConvSpanDesc> pf_spans;
    int32_t cursor = 0;
    int32_t max_dec_pos = 0;
    int32_t max_dec_rows = 0;
    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<size_t>(i)];
      dec_spans.push_back(hip_ops::ShortConvSpanDesc{d.slot, cursor, d.n_rows});
      max_dec_pos = std::max(max_dec_pos, d.first_pos + d.n_rows - 1);
      max_dec_rows = std::max(max_dec_rows, d.n_rows);
      for (int32_t r = 0; r < d.n_rows; ++r) {
        flat_tokens.push_back(d.tokens[static_cast<size_t>(r)]);
        row_meta.push_back(hip_ops::QrkvRowMeta{d.slot, d.first_pos + r});
      }
      cursor += d.n_rows;
    }
    for (int32_t i = 0; i < frame.prefill_owners; ++i) {
      const auto& p = frame.prefill[static_cast<size_t>(i)];
      pf_spans.push_back(hip_ops::ShortConvSpanDesc{p.slot, cursor, p.n_rows});
      for (int32_t r = 0; r < p.n_rows; ++r) {
        flat_tokens.push_back(p.tokens[static_cast<size_t>(r)]);
        row_meta.push_back(hip_ops::QrkvRowMeta{p.slot, p.first_pos + r});
      }
      cursor += p.n_rows;
    }
    const auto attn_rows = hip_attn::build_attention_rows(frame);
    const auto want_rows = hip_ops::build_want_logits_indices(frame);

    const bool prof_on = []() {
      const char* v = std::getenv("ANNUL_HIP_PROFILE");
      return v != nullptr && v[0] == '1';
    }();
    enum ProfBucket : size_t {
      PB_H2D = 0, PB_EMBED, PB_ATTN_CTRL, PB_QKV, PB_SCONV_KV, PB_QRKV_REL,
      PB_ATTN, PB_O_SCONV, PB_FFN_CTRL, PB_ROUTER_TKT, PB_MOE_W13, PB_MOE_W2,
      PB_MOE_RED, PB_UNEMBED, PB_COUNT
    };
    std::array<double, PB_COUNT> prof_ms{};
    const auto prof_t0 = std::chrono::steady_clock::now();
#if ANNUL_HAS_CATALYST_BACKEND
    auto cb = make_catalyst_burst();
    auto prof_t_start = std::chrono::steady_clock::now();
    std::string prof_submit_err;
    auto prof_begin = [&]() {
      if (prof_on) prof_t_start = std::chrono::steady_clock::now();
    };
    auto prof_end = [&](ProfBucket b) {
      if (prof_on) {
        if (!cb.empty() && prof_submit_err.empty()) {
          if (!cb.submit_direct(direct_kernarg_slab_, true, prof_submit_err)) {
            cb.clear();
          } else {
            cb.clear();
          }
        }
        prof_ms[b] += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - prof_t_start).count();
      }
    };
    if (!synchronize(err)) return false;
    prof_begin();
    if (!upload_slice_h2d(dev_scratch_.tokens, flat_tokens.data(),
                          flat_tokens.size() * sizeof(int32_t), err) ||
        !upload_slice_h2d(dev_scratch_.row_meta, row_meta.data(),
                          row_meta.size() * sizeof(hip_ops::QrkvRowMeta), err) ||
        !upload_slice_h2d(dev_scratch_.attn_rows, attn_rows.data(),
                          attn_rows.size() * sizeof(hip_attn::AttentionRowDesc), err)) {
      return false;
    }
    if (!want_rows.empty()) {
      if (!upload_slice_h2d(dev_scratch_.want_rows, want_rows.data(),
                            want_rows.size() * sizeof(int32_t), err)) {
        return false;
      }
    }
    if (!dec_spans.empty()) {
      if (!upload_slice_h2d(dev_scratch_.dec_spans, dec_spans.data(),
                            dec_spans.size() * sizeof(hip_ops::ShortConvSpanDesc), err)) {
        return false;
      }
    }
    if (!pf_spans.empty()) {
      if (!upload_slice_h2d(dev_scratch_.pf_spans, pf_spans.data(),
                            pf_spans.size() * sizeof(hip_ops::ShortConvSpanDesc), err)) {
        return false;
      }
    }
    std::atomic_thread_fence(std::memory_order_release);
    prof_end(PB_H2D);
#else
    hipEvent_t prof_ev0 = nullptr;
    hipEvent_t prof_ev1 = nullptr;
    if (prof_on) {
      (void)hipEventCreate(&prof_ev0);
      (void)hipEventCreate(&prof_ev1);
    }
    auto prof_begin = [&]() {
      if (prof_on) (void)hipEventRecord(prof_ev0, hip_stream_);
    };
    auto prof_end = [&](ProfBucket b) {
      if (prof_on) {
        (void)hipEventRecord(prof_ev1, hip_stream_);
        (void)hipEventSynchronize(prof_ev1);
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, prof_ev0, prof_ev1);
        prof_ms[b] += static_cast<double>(ms);
      }
    };

    prof_begin();
    (void)hipMemcpyAsync(dev_scratch_.tokens.dev_ptr, flat_tokens.data(),
                         flat_tokens.size() * sizeof(int32_t), hipMemcpyHostToDevice, hip_stream_);
    (void)hipMemcpyAsync(dev_scratch_.row_meta.dev_ptr, row_meta.data(),
                         row_meta.size() * sizeof(hip_ops::QrkvRowMeta),
                         hipMemcpyHostToDevice, hip_stream_);
    (void)hipMemcpyAsync(dev_scratch_.attn_rows.dev_ptr, attn_rows.data(),
                         attn_rows.size() * sizeof(hip_attn::AttentionRowDesc),
                         hipMemcpyHostToDevice, hip_stream_);
    if (!want_rows.empty()) {
      (void)hipMemcpyAsync(dev_scratch_.want_rows.dev_ptr, want_rows.data(),
                           want_rows.size() * sizeof(int32_t), hipMemcpyHostToDevice, hip_stream_);
    }
    if (!dec_spans.empty()) {
      (void)hipMemcpyAsync(dev_scratch_.dec_spans.dev_ptr, dec_spans.data(),
                           dec_spans.size() * sizeof(hip_ops::ShortConvSpanDesc),
                           hipMemcpyHostToDevice, hip_stream_);
    }
    if (!pf_spans.empty()) {
      (void)hipMemcpyAsync(dev_scratch_.pf_spans.dev_ptr, pf_spans.data(),
                           pf_spans.size() * sizeof(hip_ops::ShortConvSpanDesc),
                           hipMemcpyHostToDevice, hip_stream_);
    }
    prof_end(PB_H2D);
#endif

    auto* d_hidden = static_cast<float*>(dev_scratch_.hidden.dev_ptr);
    auto* d_prelude = static_cast<float*>(dev_scratch_.prelude_hidden.dev_ptr);
    auto* d_normed_cur = static_cast<float*>(dev_scratch_.normed_cur.dev_ptr);
    auto* d_norm = static_cast<float*>(dev_scratch_.norm.dev_ptr);
    auto* d_norm_k = static_cast<float*>(dev_scratch_.norm_k.dev_ptr);
    auto* d_norm_v = static_cast<float*>(dev_scratch_.norm_v.dev_ptr);
    auto* d_ar_out = static_cast<float*>(dev_scratch_.attnres_out.dev_ptr);
    auto* d_msg_out = static_cast<float*>(dev_scratch_.msg_out.dev_ptr);
    auto* d_ctrl_tmp = static_cast<float*>(dev_scratch_.ctrl_tmp.dev_ptr);
    auto* d_k_dyn_w = static_cast<float*>(dev_scratch_.k_dyn_w.dev_ptr);
    auto* d_v_dyn_w = static_cast<float*>(dev_scratch_.v_dyn_w.dev_ptr);
    auto* d_q = static_cast<float*>(dev_scratch_.q_raw.dev_ptr);
    auto* d_k = static_cast<float*>(dev_scratch_.k_raw.dev_ptr);
    auto* d_v = static_cast<float*>(dev_scratch_.v_raw.dev_ptr);
    auto* d_k_conv = static_cast<float*>(dev_scratch_.k_conv.dev_ptr);
    auto* d_v_conv = static_cast<float*>(dev_scratch_.v_conv.dev_ptr);
    auto* d_q_norm = static_cast<float*>(dev_scratch_.q_norm.dev_ptr);
    auto* d_r = static_cast<float*>(dev_scratch_.r_raw.dev_ptr);
    auto* d_r_clip = static_cast<float*>(dev_scratch_.r_clip.dev_ptr);
    auto* d_rel_bias = static_cast<float*>(dev_scratch_.rel_bias.dev_ptr);
    auto* d_gate = static_cast<float*>(dev_scratch_.gate.dev_ptr);
    auto* d_sink = static_cast<float*>(dev_scratch_.sink.dev_ptr);
    auto* d_attn_out = static_cast<float*>(dev_scratch_.attn_out.dev_ptr);
    auto* d_o_proj = static_cast<float*>(dev_scratch_.o_proj.dev_ptr);
    auto* d_post_conv = static_cast<float*>(dev_scratch_.post_conv.dev_ptr);
    (void)d_post_conv;
    auto* d_moe_out = static_cast<float*>(dev_scratch_.moe_out.dev_ptr);

    auto launch_forward_body = [&]() {
    // 1. Token embedding lookup + token_embd_norm.
    prof_begin();
    if (dev_model_.embd_fmt == VellumQuantFormat::Q8_0) {
      VELLUM_GPU_LAUNCH(
          embed_lookup_q8_0,
          engine_hip_kernels::k_engine_embed_lookup_q8_0,
          (D + 255) / 256, M, 1, 256, 1, 1,
          static_cast<const uint8_t*>(dev_model_.token_embd.dev_ptr),
          static_cast<const int32_t*>(dev_scratch_.tokens.dev_ptr),
          d_hidden, M, D);
    } else {
      VELLUM_GPU_LAUNCH(
          embed_lookup_bf16,
          engine_hip_kernels::k_engine_embed_lookup_bf16,
          (D + 255) / 256, M, 1, 256, 1, 1,
          static_cast<const uint16_t*>(dev_model_.token_embd.dev_ptr),
          static_cast<const int32_t*>(dev_scratch_.tokens.dev_ptr),
          d_hidden, M, D);
    }
    if (dev_model_.token_embd_norm.valid) {
      VELLUM_GPU_LAUNCH(
          rmsnorm_f32,
          hip_ops::k_rmsnorm_f32,
          M, 1, 1, 256, 1, 1,
          d_hidden, static_cast<const float*>(dev_model_.token_embd_norm.dev_ptr),
          d_hidden, M, D, arch_.rms_eps, static_cast<uint16_t*>(nullptr));
    }
    prof_end(PB_EMBED);

    const int32_t swa_pages_each = arch_.swa_ring / opts_.kv_page_tokens;
    const size_t total_md = static_cast<size_t>(M) * static_cast<size_t>(D);
    const int32_t ar_blk_size = std::max(1, dev_model_.attn_res_block_size);
    const int32_t gate_rank = std::max(1, dev_model_.loop_gate_rank);
    constexpr int32_t kGlobalSplits = 32;
    constexpr int32_t kSwaDecodeSplits = 8;

    auto launch_sconv_hip = [&](const float* x_in, float* y_out, const float* w_c4,
                                const float* dyn_w, int32_t hd_for_dyn,
                                hip_arena::UmaSlice& live, hip_arena::UmaSlice& trace,
                                int32_t visit_idx, int32_t ch, bool add_to_out = false,
                                bool concurrent_decode = false) {
      if (!dec_spans.empty()) {
        if (concurrent_decode && pf_spans.empty()) {
          VELLUM_GPU_LAUNCH_CONCURRENT(
              shortconv4_decode_f32,
              engine_hip_kernels::k_engine_shortconv4_decode_f32,
              (ch + 255) / 256, dec_spans.size(), 1, 256, 1, 1,
              x_in, y_out, w_c4, dyn_w, hd_for_dyn,
              static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.dec_spans.dev_ptr),
              static_cast<int32_t>(dec_spans.size()),
              static_cast<uint16_t*>(live.dev_ptr), static_cast<uint16_t*>(trace.dev_ptr),
              nv, visit_idx, ch, add_to_out);
        } else {
          VELLUM_GPU_LAUNCH(
              shortconv4_decode_f32,
              engine_hip_kernels::k_engine_shortconv4_decode_f32,
              (ch + 255) / 256, dec_spans.size(), 1, 256, 1, 1,
              x_in, y_out, w_c4, dyn_w, hd_for_dyn,
              static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.dec_spans.dev_ptr),
              static_cast<int32_t>(dec_spans.size()),
              static_cast<uint16_t*>(live.dev_ptr), static_cast<uint16_t*>(trace.dev_ptr),
              nv, visit_idx, ch, add_to_out);
        }
      }
      if (!pf_spans.empty()) {
        int32_t max_pf_rows = 0;
        for (const auto& sp : pf_spans) max_pf_rows = std::max(max_pf_rows, sp.n_rows);
        const int32_t rows_per_wg = (max_pf_rows >= 1024 && ch >= 2048) ? 64 : 32;
        if (dyn_w == nullptr && (ch & 3) == 0) {
          VELLUM_GPU_LAUNCH(
              shortconv4_prefill_v4_f32,
              engine_hip_kernels::k_engine_shortconv4_prefill_v4_f32,
              ((ch >> 2) + 255) / 256, (max_pf_rows + rows_per_wg - 1) / rows_per_wg, pf_spans.size(), 256, 1, 1,
              x_in, y_out, w_c4,
              static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.pf_spans.dev_ptr),
              static_cast<int32_t>(pf_spans.size()),
              static_cast<const uint16_t*>(live.dev_ptr),
              nv, visit_idx, ch, add_to_out, rows_per_wg);
        } else {
          VELLUM_GPU_LAUNCH(
              shortconv4_prefill_f32,
              engine_hip_kernels::k_engine_shortconv4_prefill_f32,
              (ch + 255) / 256, (max_pf_rows + rows_per_wg - 1) / rows_per_wg, pf_spans.size(), 256, 1, 1,
              x_in, y_out, w_c4, dyn_w, hd_for_dyn,
              static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.pf_spans.dev_ptr),
              static_cast<int32_t>(pf_spans.size()),
              static_cast<const uint16_t*>(live.dev_ptr), static_cast<uint16_t*>(live.dev_ptr),
              nv, visit_idx, ch, add_to_out, rows_per_wg);
        }
        VELLUM_GPU_LAUNCH(
            shortconv4_prefill_commit_f32,
            engine_hip_kernels::k_engine_shortconv4_prefill_commit_f32,
            (ch + 255) / 256, pf_spans.size(), 1, 256, 1, 1,
            x_in,
            static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.pf_spans.dev_ptr),
            static_cast<int32_t>(pf_spans.size()),
            static_cast<uint16_t*>(live.dev_ptr),
            nv, visit_idx, ch);
      }
    };

    int32_t n_blocks = 0;
    int32_t prelude_nb = 0;
    int32_t bank_cnt = 0;
    bool prelude_saved = false;
    const bool ar_bf16 = (M >= 128 && (D & 3) == 0 && D <= 3072);

    // 2. Full 48-visit Inkling-2-Mini looped transformer forward on gfx1151!
    for (const auto& ve : visits_) {
      const auto& dl = dev_model_.layers[static_cast<size_t>(ve.phys_layer)];
      prof_begin();

      // Looped core state management (save prelude at pass 0 start; build bank & reset on pass > 0).
      if (ve.is_loop && ve.phys_layer == arch_.loop_start) {
        if (ve.loop_pass == 0 && !prelude_saved) {
          emit_copy_f32(d_hidden, d_prelude, total_md);
          prelude_nb = n_blocks;
          prelude_saved = true;
          bank_cnt = 0;
        } else if (ve.loop_pass > 0 && prelude_saved) {
          bank_cnt = 0;
          for (int32_t b = prelude_nb + 1; b < n_blocks && bank_cnt < 1; ++b) {
            if (ar_bf16) {
              emit_copy_u16(
                  static_cast<const uint16_t*>(
                      dev_scratch_.attnres_blocks[static_cast<size_t>(b)].dev_ptr),
                  static_cast<uint16_t*>(
                      dev_scratch_.loop_bank[static_cast<size_t>(bank_cnt)].dev_ptr),
                  total_md);
            } else {
              emit_copy_f32(
                  static_cast<const float*>(
                      dev_scratch_.attnres_blocks[static_cast<size_t>(b)].dev_ptr),
                  static_cast<float*>(
                      dev_scratch_.loop_bank[static_cast<size_t>(bank_cnt)].dev_ptr),
                  total_md);
            }
            ++bank_cnt;
          }
          if (ar_bf16) {
            VELLUM_GPU_LAUNCH_CONCURRENT(
                unit_rmsnorm_bf16,
                engine_hip_kernels::k_engine_unit_rmsnorm_bf16,
                M, 1, 1, 256, 1, 1,
                d_hidden,
                static_cast<uint16_t*>(dev_scratch_.loop_bank[static_cast<size_t>(bank_cnt)].dev_ptr),
                M, D, arch_.rms_eps);
          } else {
            VELLUM_GPU_LAUNCH_CONCURRENT(
                unit_rmsnorm_f32,
                engine_hip_kernels::k_engine_unit_rmsnorm_f32,
                M, 1, 1, 256, 1, 1,
                d_hidden,
                static_cast<float*>(dev_scratch_.loop_bank[static_cast<size_t>(bank_cnt)].dev_ptr),
                M, D, arch_.rms_eps);
          }
          ++bank_cnt;
          emit_copy_f32(d_prelude, d_hidden, total_md);
          n_blocks = prelude_nb;
        }
      }

      const bool has_msgs = (ve.is_loop && ve.loop_pass > 0 && dl.has_loop_ctrl && bank_cnt > 0);
      if (has_msgs) {
        engine_hip_kernels::EnginePtrs8 bptrs{};
        for (int32_t s = 0; s < bank_cnt; ++s) {
          bptrs.p[s] = static_cast<const float*>(dev_scratch_.loop_bank[static_cast<size_t>(s)].dev_ptr);
        }
        if (ar_bf16) {
          VELLUM_GPU_LAUNCH(
              attnres_depth_mix_bf16_4,
              engine_hip_kernels::k_engine_attnres_depth_mix_bf16<4>,
              M, 1, 1, 256, 1, 1,
              bptrs, bank_cnt, static_cast<const float*>(dl.loop_msg_query.dev_ptr),
              d_msg_out, M, D, false);
        } else {
          VELLUM_GPU_LAUNCH(
              attnres_depth_mix_4,
              engine_hip_kernels::k_engine_attnres_depth_mix_f32<4>,
              M, 1, 1, 256, 1, 1,
              bptrs, bank_cnt, static_cast<const float*>(dl.loop_msg_query.dev_ptr),
              d_msg_out, M, D);
        }
      }

      const bool fused_q_bf16 = (M >= 8);
      const bool skip_attn_f32 = (fused_q_bf16 && (D & 7) == 0);
      const bool shared_qkv_in = (ve.is_swa && !has_msgs);
      const float* d_k_in = d_norm;
      const float* d_v_in = d_norm;
      const uint16_t* d_k_in_bf16 = nullptr;
      const uint16_t* d_v_in_bf16 = nullptr;
      const bool can_fuse_attn_ar =
          (ve.phys_layer > 0 && dl.attn_res_query.valid && n_blocks > 0 && n_blocks <= 7 &&
           shared_qkv_in && (ve.phys_layer % ar_blk_size) != 0 && (D & 3) == 0 && D <= 3072);
      const bool save_block_here = ((ve.phys_layer % ar_blk_size) == 0 && n_blocks < 6);
      if (can_fuse_attn_ar) {
        engine_hip_kernels::EnginePtrs8 aptrs{};
        for (int32_t b = 0; b < n_blocks; ++b) {
          aptrs.p[b] = static_cast<const float*>(dev_scratch_.attnres_blocks[static_cast<size_t>(b)].dev_ptr);
        }
        if (ar_bf16) {
          VELLUM_GPU_LAUNCH(
              attnres_rmsnorm_bf16,
              engine_hip_kernels::k_engine_attnres_rmsnorm_bf16,
              M, 1, 1, 256, 1, 1,
              aptrs, n_blocks, d_hidden,
              static_cast<const float*>(dl.attn_res_query.dev_ptr),
              static_cast<const float*>(dl.attn_norm.dev_ptr),
              skip_attn_f32 ? static_cast<float*>(nullptr) : d_norm,
              fused_q_bf16 ? static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr)
                           : static_cast<uint16_t*>(nullptr),
              M, D, arch_.rms_eps);
        } else {
          VELLUM_GPU_LAUNCH(
              attnres_rmsnorm_f32,
              engine_hip_kernels::k_engine_attnres_rmsnorm_f32,
              M, 1, 1, 256, 1, 1,
              aptrs, n_blocks, d_hidden,
              static_cast<const float*>(dl.attn_res_query.dev_ptr),
              static_cast<const float*>(dl.attn_norm.dev_ptr),
              skip_attn_f32 ? static_cast<float*>(nullptr) : d_norm,
              fused_q_bf16 ? static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr)
                           : static_cast<uint16_t*>(nullptr),
              M, D, arch_.rms_eps);
        }
      } else {
        const float* q_src = d_hidden;
        const float* k_src = d_hidden;
        const float* v_src = d_hidden;
        bool q_inv_ready = false;
        const bool can_fuse_swa_loop1_ar =
            (ve.phys_layer > 0 && dl.attn_res_query.valid && n_blocks > 0 && n_blocks <= 7 &&
             ve.is_swa && has_msgs && M <= 32 && (ve.phys_layer % ar_blk_size) != 0 &&
             (D & 3) == 0 && D <= 3072);
        if (can_fuse_swa_loop1_ar) {
          engine_hip_kernels::EnginePtrs8 aptrs{};
          for (int32_t b = 0; b < n_blocks; ++b) {
            aptrs.p[b] = static_cast<const float*>(dev_scratch_.attnres_blocks[static_cast<size_t>(b)].dev_ptr);
          }
          VELLUM_GPU_LAUNCH(
              attnres_msggate_norms_f32,
              engine_hip_kernels::k_engine_attnres_msggate_norms_f32,
              M, 1, 1, 256, 1, 1,
              aptrs, n_blocks, d_hidden,
              static_cast<const float*>(dl.attn_res_query.dev_ptr),
              d_msg_out,
              d_ar_out, static_cast<float*>(dev_scratch_.msggate_inv.dev_ptr),
              M, D, arch_.rms_eps);
          q_src = d_ar_out;
          k_src = d_ar_out;
          v_src = d_ar_out;
          q_inv_ready = true;
        } else {
          const bool need_attnres = (ve.phys_layer > 0 && dl.attn_res_query.valid && n_blocks > 0);
          const bool can_fuse_cur = (need_attnres && !save_block_here && (D & 3) == 0 && D <= 3072);
          if (save_block_here || (need_attnres && !can_fuse_cur)) {
            void* norm_dst = save_block_here
                                 ? dev_scratch_.attnres_blocks[static_cast<size_t>(n_blocks)].dev_ptr
                                 : dev_scratch_.normed_cur.dev_ptr;
            if (ar_bf16) {
              if (has_msgs) {
                VELLUM_GPU_LAUNCH_CONCURRENT(
                    unit_rmsnorm_bf16,
                    engine_hip_kernels::k_engine_unit_rmsnorm_bf16,
                    M, 1, 1, 256, 1, 1,
                    d_hidden, static_cast<uint16_t*>(norm_dst), M, D, arch_.rms_eps);
              } else {
                VELLUM_GPU_LAUNCH(
                    unit_rmsnorm_bf16,
                    engine_hip_kernels::k_engine_unit_rmsnorm_bf16,
                    M, 1, 1, 256, 1, 1,
                    d_hidden, static_cast<uint16_t*>(norm_dst), M, D, arch_.rms_eps);
              }
            } else {
              if (has_msgs) {
                VELLUM_GPU_LAUNCH_CONCURRENT(
                    unit_rmsnorm_f32,
                    engine_hip_kernels::k_engine_unit_rmsnorm_f32,
                    M, 1, 1, 256, 1, 1,
                    d_hidden, static_cast<float*>(norm_dst), M, D, arch_.rms_eps);
              } else {
                VELLUM_GPU_LAUNCH(
                    unit_rmsnorm_f32,
                    engine_hip_kernels::k_engine_unit_rmsnorm_f32,
                    M, 1, 1, 256, 1, 1,
                    d_hidden, static_cast<float*>(norm_dst), M, D, arch_.rms_eps);
              }
            }
            if (need_attnres) {
              engine_hip_kernels::EnginePtrs8 aptrs{};
              for (int32_t b = 0; b < n_blocks; ++b) {
                aptrs.p[b] = static_cast<const float*>(dev_scratch_.attnres_blocks[static_cast<size_t>(b)].dev_ptr);
              }
              aptrs.p[n_blocks] = static_cast<const float*>(norm_dst);
              if (ar_bf16) {
                if (ve.is_swa) {
                  VELLUM_GPU_LAUNCH(
                      attnres_depth_mix_bf16_1,
                      engine_hip_kernels::k_engine_attnres_depth_mix_bf16<1>,
                      M, 1, 1, 256, 1, 1,
                      aptrs, n_blocks + 1, static_cast<const float*>(dl.attn_res_query.dev_ptr),
                      d_ar_out, M, D, false);
                } else {
                  VELLUM_GPU_LAUNCH(
                      attnres_depth_mix_bf16_3,
                      engine_hip_kernels::k_engine_attnres_depth_mix_bf16<3>,
                      M, 1, 1, 256, 1, 1,
                      aptrs, n_blocks + 1, static_cast<const float*>(dl.attn_res_query.dev_ptr),
                      d_ar_out, M, D, false);
                }
              } else if (ve.is_swa) {
                VELLUM_GPU_LAUNCH(
                    attnres_depth_mix_1,
                    engine_hip_kernels::k_engine_attnres_depth_mix_f32<1>,
                    M, 1, 1, 256, 1, 1,
                    aptrs, n_blocks + 1, static_cast<const float*>(dl.attn_res_query.dev_ptr),
                    d_ar_out, M, D);
              } else {
                VELLUM_GPU_LAUNCH(
                    attnres_depth_mix_3,
                    engine_hip_kernels::k_engine_attnres_depth_mix_f32<3>,
                    M, 1, 1, 256, 1, 1,
                    aptrs, n_blocks + 1, static_cast<const float*>(dl.attn_res_query.dev_ptr),
                    d_ar_out, M, D);
              }
              q_src = d_ar_out;
              k_src = ve.is_swa ? d_ar_out : (d_ar_out + total_md);
              v_src = ve.is_swa ? d_ar_out : (d_ar_out + 2u * total_md);
            }
          } else if (can_fuse_cur) {
            engine_hip_kernels::EnginePtrs8 aptrs{};
            for (int32_t b = 0; b < n_blocks; ++b) {
              aptrs.p[b] = static_cast<const float*>(dev_scratch_.attnres_blocks[static_cast<size_t>(b)].dev_ptr);
            }
            if (ar_bf16) {
              const bool use_ar_lds = (M >= 512 && n_blocks >= 2 && (D & 7) == 0 && D <= 2304);
              if (ve.is_swa) {
                if (use_ar_lds) {
                  if (has_msgs) {
                    VELLUM_GPU_LAUNCH_CONCURRENT(
                        attnres_depth_mix_cur_bf16_lds_1,
                        engine_hip_kernels::k_engine_attnres_depth_mix_cur_bf16_lds<1>,
                        M, 1, 1, 256, 1, 1,
                        aptrs, n_blocks, d_hidden, static_cast<const float*>(dl.attn_res_query.dev_ptr),
                        d_ar_out, M, D, arch_.rms_eps, false, static_cast<const int32_t*>(nullptr));
                  } else {
                    VELLUM_GPU_LAUNCH(
                        attnres_depth_mix_cur_bf16_lds_1,
                        engine_hip_kernels::k_engine_attnres_depth_mix_cur_bf16_lds<1>,
                        M, 1, 1, 256, 1, 1,
                        aptrs, n_blocks, d_hidden, static_cast<const float*>(dl.attn_res_query.dev_ptr),
                        d_ar_out, M, D, arch_.rms_eps, false, static_cast<const int32_t*>(nullptr));
                  }
                } else if (has_msgs) {
                  VELLUM_GPU_LAUNCH_CONCURRENT(
                      attnres_depth_mix_cur_bf16_1,
                      engine_hip_kernels::k_engine_attnres_depth_mix_cur_bf16<1>,
                      M, 1, 1, 256, 1, 1,
                      aptrs, n_blocks, d_hidden, static_cast<const float*>(dl.attn_res_query.dev_ptr),
                      d_ar_out, M, D, arch_.rms_eps, false, static_cast<const int32_t*>(nullptr));
                } else {
                  VELLUM_GPU_LAUNCH(
                      attnres_depth_mix_cur_bf16_1,
                      engine_hip_kernels::k_engine_attnres_depth_mix_cur_bf16<1>,
                      M, 1, 1, 256, 1, 1,
                      aptrs, n_blocks, d_hidden, static_cast<const float*>(dl.attn_res_query.dev_ptr),
                      d_ar_out, M, D, arch_.rms_eps, false, static_cast<const int32_t*>(nullptr));
                }
              } else {
                if (use_ar_lds) {
                  if (has_msgs) {
                    VELLUM_GPU_LAUNCH_CONCURRENT(
                        attnres_depth_mix_cur_bf16_lds_3,
                        engine_hip_kernels::k_engine_attnres_depth_mix_cur_bf16_lds<3>,
                        M, 1, 1, 256, 1, 1,
                        aptrs, n_blocks, d_hidden, static_cast<const float*>(dl.attn_res_query.dev_ptr),
                        d_ar_out, M, D, arch_.rms_eps, false, static_cast<const int32_t*>(nullptr));
                  } else {
                    VELLUM_GPU_LAUNCH(
                        attnres_depth_mix_cur_bf16_lds_3,
                        engine_hip_kernels::k_engine_attnres_depth_mix_cur_bf16_lds<3>,
                        M, 1, 1, 256, 1, 1,
                        aptrs, n_blocks, d_hidden, static_cast<const float*>(dl.attn_res_query.dev_ptr),
                        d_ar_out, M, D, arch_.rms_eps, false, static_cast<const int32_t*>(nullptr));
                  }
                } else if (has_msgs) {
                  VELLUM_GPU_LAUNCH_CONCURRENT(
                      attnres_depth_mix_cur_bf16_3,
                      engine_hip_kernels::k_engine_attnres_depth_mix_cur_bf16<3>,
                      M, 1, 1, 256, 1, 1,
                      aptrs, n_blocks, d_hidden, static_cast<const float*>(dl.attn_res_query.dev_ptr),
                      d_ar_out, M, D, arch_.rms_eps, false, static_cast<const int32_t*>(nullptr));
                } else {
                  VELLUM_GPU_LAUNCH(
                      attnres_depth_mix_cur_bf16_3,
                      engine_hip_kernels::k_engine_attnres_depth_mix_cur_bf16<3>,
                      M, 1, 1, 256, 1, 1,
                      aptrs, n_blocks, d_hidden, static_cast<const float*>(dl.attn_res_query.dev_ptr),
                      d_ar_out, M, D, arch_.rms_eps, false, static_cast<const int32_t*>(nullptr));
                }
              }
            } else if (ve.is_swa) {
              if (has_msgs) {
                VELLUM_GPU_LAUNCH_CONCURRENT(
                    attnres_depth_mix_cur_1,
                    engine_hip_kernels::k_engine_attnres_depth_mix_cur_f32<1>,
                    M, 1, 1, 256, 1, 1,
                    aptrs, n_blocks, d_hidden, static_cast<const float*>(dl.attn_res_query.dev_ptr),
                    d_ar_out, M, D, arch_.rms_eps);
              } else {
                VELLUM_GPU_LAUNCH(
                    attnres_depth_mix_cur_1,
                    engine_hip_kernels::k_engine_attnres_depth_mix_cur_f32<1>,
                    M, 1, 1, 256, 1, 1,
                    aptrs, n_blocks, d_hidden, static_cast<const float*>(dl.attn_res_query.dev_ptr),
                    d_ar_out, M, D, arch_.rms_eps);
              }
            } else {
              if (has_msgs) {
                VELLUM_GPU_LAUNCH_CONCURRENT(
                    attnres_depth_mix_cur_3,
                    engine_hip_kernels::k_engine_attnres_depth_mix_cur_f32<3>,
                    M, 1, 1, 256, 1, 1,
                    aptrs, n_blocks, d_hidden, static_cast<const float*>(dl.attn_res_query.dev_ptr),
                    d_ar_out, M, D, arch_.rms_eps);
              } else {
                VELLUM_GPU_LAUNCH(
                    attnres_depth_mix_cur_3,
                    engine_hip_kernels::k_engine_attnres_depth_mix_cur_f32<3>,
                    M, 1, 1, 256, 1, 1,
                    aptrs, n_blocks, d_hidden, static_cast<const float*>(dl.attn_res_query.dev_ptr),
                    d_ar_out, M, D, arch_.rms_eps);
              }
            }
            q_src = d_ar_out;
            k_src = ve.is_swa ? d_ar_out : (d_ar_out + total_md);
            v_src = ve.is_swa ? d_ar_out : (d_ar_out + 2u * total_md);
          }
        }

        if (has_msgs) {
          launch_message_gate_hip(
              q_src, d_msg_out,
              static_cast<const uint16_t*>(dl.loop_q_down.dev_ptr),
              static_cast<const uint16_t*>(dl.loop_q_forget.dev_ptr),
              static_cast<const uint16_t*>(dl.loop_q_gain.dev_ptr),
              d_ctrl_tmp, M, D, gate_rank, q_inv_ready);
          launch_message_gate_hip(
              k_src, d_msg_out + total_md,
              static_cast<const uint16_t*>(dl.loop_k_down.dev_ptr),
              static_cast<const uint16_t*>(dl.loop_k_forget.dev_ptr),
              static_cast<const uint16_t*>(dl.loop_k_gain.dev_ptr),
              d_ctrl_tmp + total_md, M, D, gate_rank);
          launch_message_gate_hip(
              v_src, d_msg_out + 2u * total_md,
              static_cast<const uint16_t*>(dl.loop_v_down.dev_ptr),
              static_cast<const uint16_t*>(dl.loop_v_forget.dev_ptr),
              static_cast<const uint16_t*>(dl.loop_v_gain.dev_ptr),
              d_ctrl_tmp + 2u * total_md, M, D, gate_rank);
          q_src = d_ctrl_tmp;
          k_src = d_ctrl_tmp + total_md;
          v_src = d_ctrl_tmp + 2u * total_md;
        }

        // Input RMSNorm(s): shared attn_norm on SWA, separate q/k/v_inp_norm on Global.
        const float* w_qnorm = static_cast<const float*>(
            (!ve.is_swa && dl.attn_q_inp_norm.valid) ? dl.attn_q_inp_norm.dev_ptr : dl.attn_norm.dev_ptr);
        const float* w_knorm = static_cast<const float*>(
            (!ve.is_swa && dl.attn_k_inp_norm.valid) ? dl.attn_k_inp_norm.dev_ptr : dl.attn_norm.dev_ptr);
        const float* w_vnorm = static_cast<const float*>(
            (!ve.is_swa && dl.attn_v_inp_norm.valid) ? dl.attn_v_inp_norm.dev_ptr : dl.attn_norm.dev_ptr);

        VELLUM_GPU_LAUNCH(
            rmsnorm_f32,
            hip_ops::k_rmsnorm_f32,
            M, 1, 1, 256, 1, 1,
            q_src, w_qnorm, skip_attn_f32 ? static_cast<float*>(nullptr) : d_norm, M, D, arch_.rms_eps,
            fused_q_bf16 ? static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr)
                         : static_cast<uint16_t*>(nullptr));
        if (!shared_qkv_in) {
          uint16_t* k_bf16_dst = fused_q_bf16 ? reinterpret_cast<uint16_t*>(d_norm_k)
                                              : static_cast<uint16_t*>(nullptr);
          uint16_t* v_bf16_dst = fused_q_bf16 ? reinterpret_cast<uint16_t*>(d_norm_v)
                                              : static_cast<uint16_t*>(nullptr);
          VELLUM_GPU_LAUNCH(
              rmsnorm_f32,
              hip_ops::k_rmsnorm_f32,
              M, 1, 1, 256, 1, 1,
              k_src, w_knorm, skip_attn_f32 ? static_cast<float*>(nullptr) : d_norm_k, M, D, arch_.rms_eps, k_bf16_dst);
          VELLUM_GPU_LAUNCH(
              rmsnorm_f32,
              hip_ops::k_rmsnorm_f32,
              M, 1, 1, 256, 1, 1,
              v_src, w_vnorm, skip_attn_f32 ? static_cast<float*>(nullptr) : d_norm_v, M, D, arch_.rms_eps, v_bf16_dst);
          d_k_in = d_norm_k;
          d_v_in = d_norm_v;
          d_k_in_bf16 = k_bf16_dst;
          d_v_in_bf16 = v_bf16_dst;
        }
      }

      // Q + K/V + Gate + Rel + linear Sink projections (+ Global dynamic ShortConv tap projections).
      // For M < 16 (decode/verify), fuse all projections sharing d_norm into ONE kernel launch!
      prof_end(PB_ATTN_CTRL);
      prof_begin();
      const float* k_dyn_ptr = nullptr;
      const float* v_dyn_ptr = nullptr;
      const bool has_dyn_conv = (!ve.is_swa && dl.k_conv_proj.valid && dl.v_conv_proj.valid);
      if (M < 8 && (D & 7) == 0) {
        hip_gemm_moe::hip_kernels::FusedGemvSlabs6 slabs{};
        int32_t ns = 0;
        auto add_slab = [&](const uint16_t* w, float* y, int32_t n_rows) {
          slabs.w[ns] = w;
          slabs.y[ns] = y;
          slabs.n[ns] = n_rows;
          slabs.off[ns + 1] = slabs.off[ns] + n_rows;
          ++ns;
        };
        slabs.off[0] = 0;
        add_slab(static_cast<const uint16_t*>(dl.w_q.dev_ptr), d_q, q_dim);
        add_slab(static_cast<const uint16_t*>(dl.w_gate.dev_ptr), d_gate, q_dim);
        add_slab(static_cast<const uint16_t*>(dl.w_rel.dev_ptr), d_r, H * arch_.d_rel);
        add_slab(static_cast<const uint16_t*>(dl.sink_proj.dev_ptr), d_sink, H);
        if (shared_qkv_in) {
          add_slab(static_cast<const uint16_t*>(dl.w_k.dev_ptr), d_k, kv_dim);
          add_slab(static_cast<const uint16_t*>(dl.w_v.dev_ptr), d_v, kv_dim);
        }
        auto fire_gemv_slabs = [&](const hip_gemm_moe::hip_kernels::FusedGemvSlabs6& g_sl,
                                   const float* x_ptr, int32_t g_ns, bool concurrent) {
          const uint32_t fgx = static_cast<uint32_t>((g_sl.off[g_ns] + 3) / 4);
          if (concurrent) {
            if (M == 1) {
              VELLUM_GPU_LAUNCH_CONCURRENT(bf16_gemv_fused6_mr1, hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv_fused6<1>, fgx, 1, 1, 128, 1, 1, g_sl, x_ptr, M, D, g_ns);
            } else if (M <= 4) {
              VELLUM_GPU_LAUNCH_CONCURRENT(bf16_gemv_fused6_mr4, hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv_fused6<4>, fgx, 1, 1, 128, 1, 1, g_sl, x_ptr, M, D, g_ns);
            } else {
              VELLUM_GPU_LAUNCH_CONCURRENT(bf16_gemv_fused6_mr8, hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv_fused6<8>, fgx, 1, 1, 128, 1, 1, g_sl, x_ptr, M, D, g_ns);
            }
          } else {
            if (M == 1) {
              VELLUM_GPU_LAUNCH(bf16_gemv_fused6_mr1, hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv_fused6<1>, fgx, 1, 1, 128, 1, 1, g_sl, x_ptr, M, D, g_ns);
            } else if (M <= 4) {
              VELLUM_GPU_LAUNCH(bf16_gemv_fused6_mr4, hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv_fused6<4>, fgx, 1, 1, 128, 1, 1, g_sl, x_ptr, M, D, g_ns);
            } else {
              VELLUM_GPU_LAUNCH(bf16_gemv_fused6_mr8, hip_gemm_moe::hip_kernels::k_vellum_bf16_gemv_fused6<8>, fgx, 1, 1, 128, 1, 1, g_sl, x_ptr, M, D, g_ns);
            }
          }
        };
        fire_gemv_slabs(slabs, d_norm, ns, /*concurrent=*/false);
        if (shared_qkv_in) {
          if (has_dyn_conv) {
            hip_gemm_moe::hip_kernels::FusedGemvSlabs6 sl_dyn{};
            int32_t ns_dyn = 0;
            sl_dyn.off[0] = 0;
            auto add_dyn = [&](const uint16_t* w, float* y, int32_t n_rows) {
              sl_dyn.w[ns_dyn] = w;
              sl_dyn.y[ns_dyn] = y;
              sl_dyn.n[ns_dyn] = n_rows;
              sl_dyn.off[ns_dyn + 1] = sl_dyn.off[ns_dyn] + n_rows;
              ++ns_dyn;
            };
            add_dyn(static_cast<const uint16_t*>(dl.k_conv_proj.dev_ptr), d_k_dyn_w, KV * 4);
            add_dyn(static_cast<const uint16_t*>(dl.v_conv_proj.dev_ptr), d_v_dyn_w, KV * 4);
            fire_gemv_slabs(sl_dyn, d_norm, ns_dyn, /*concurrent=*/true);
            k_dyn_ptr = d_k_dyn_w;
            v_dyn_ptr = d_v_dyn_w;
          }
        } else {
          hip_gemm_moe::hip_kernels::FusedGemvSlabs6 sl_k{};
          int32_t ns_k = 0;
          sl_k.off[0] = 0;
          auto add_k = [&](const uint16_t* w, float* y, int32_t n_rows) {
            sl_k.w[ns_k] = w;
            sl_k.y[ns_k] = y;
            sl_k.n[ns_k] = n_rows;
            sl_k.off[ns_k + 1] = sl_k.off[ns_k] + n_rows;
            ++ns_k;
          };
          add_k(static_cast<const uint16_t*>(dl.w_k.dev_ptr), d_k, kv_dim);
          if (has_dyn_conv) {
            add_k(static_cast<const uint16_t*>(dl.k_conv_proj.dev_ptr), d_k_dyn_w, KV * 4);
          }
          fire_gemv_slabs(sl_k, d_k_in, ns_k, /*concurrent=*/true);

          hip_gemm_moe::hip_kernels::FusedGemvSlabs6 sl_v{};
          int32_t ns_v = 0;
          sl_v.off[0] = 0;
          auto add_v = [&](const uint16_t* w, float* y, int32_t n_rows) {
            sl_v.w[ns_v] = w;
            sl_v.y[ns_v] = y;
            sl_v.n[ns_v] = n_rows;
            sl_v.off[ns_v + 1] = sl_v.off[ns_v] + n_rows;
            ++ns_v;
          };
          add_v(static_cast<const uint16_t*>(dl.w_v.dev_ptr), d_v, kv_dim);
          if (has_dyn_conv) {
            add_v(static_cast<const uint16_t*>(dl.v_conv_proj.dev_ptr), d_v_dyn_w, KV * 4);
            k_dyn_ptr = d_k_dyn_w;
            v_dyn_ptr = d_v_dyn_w;
          }
          fire_gemv_slabs(sl_v, d_v_in, ns_v, /*concurrent=*/true);
        }
      } else if (M >= 8 && (D & 7) == 0) {
        // Track A Fused6 BF16 WMMA: 128x128 for M>=128, 32x128 for M=65..127,
        // 32x32 for M=17..64 (or non-64-aligned K), 16x32 split-K for M=8..16!
        if (!fused_q_bf16) {
          const size_t total = static_cast<size_t>(M) * static_cast<size_t>(D);
          const size_t work = ((total & 3u) == 0u) ? (total >> 2u) : total;
          VELLUM_GPU_LAUNCH(
              f32_to_bf16,
              engine_hip_kernels::k_engine_f32_to_bf16,
              (work + 255u) / 256u, 1, 1, 256, 1, 1,
              d_norm, static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr), total);
        }
        const uint16_t* d_x_bf16 = static_cast<const uint16_t*>(dev_scratch_.act_bf16.dev_ptr);
        const int32_t n_m_tiles = (M + 127) / 128;
        const int32_t tile_n_div = (M >= 128) ? 128 : ((M >= 17) ? 64 : 32);
        auto fire_fused_gemm = [&](const hip_gemm_moe::hip_kernels::FusedGemvSlabs6& sl,
                                   int32_t n_sl, const uint16_t* x_b16, bool concurrent = false) {
          const int32_t total_nt = sl.off[n_sl];
          if (M >= 128) {
            const int32_t n_n_groups = (total_nt + 33) / 34;
            const int32_t gn_cap = (total_nt + n_n_groups - 1) / n_n_groups;
            if (concurrent) {
              VELLUM_GPU_LAUNCH_CONCURRENT(
                  bf16_wmma_gemm_128x128_fused6,
                  hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm_128x128_fused6,
                  static_cast<uint32_t>(n_m_tiles * gn_cap),
                  static_cast<uint32_t>(n_n_groups), 1, 256, 1, 1,
                  sl, x_b16, M, D, n_sl);
            } else {
              VELLUM_GPU_LAUNCH(
                  bf16_wmma_gemm_128x128_fused6,
                  hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm_128x128_fused6,
                  static_cast<uint32_t>(n_m_tiles * gn_cap),
                  static_cast<uint32_t>(n_n_groups), 1, 256, 1, 1,
                  sl, x_b16, M, D, n_sl);
            }
          } else if (M >= 17) {
            if (concurrent) {
              VELLUM_GPU_LAUNCH_CONCURRENT(
                  bf16_wmma_gemm_32x64_bk32_fast,
                  hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm_32x64_bk32_fast,
                  static_cast<uint32_t>(total_nt),
                  static_cast<uint32_t>((M + 31) / 32), 1, 128, 1, 1,
                  sl, x_b16, static_cast<const float*>(nullptr), M, D, n_sl);
            } else {
              VELLUM_GPU_LAUNCH(
                  bf16_wmma_gemm_32x64_bk32_fast,
                  hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm_32x64_bk32_fast,
                  static_cast<uint32_t>(total_nt),
                  static_cast<uint32_t>((M + 31) / 32), 1, 128, 1, 1,
                  sl, x_b16, static_cast<const float*>(nullptr), M, D, n_sl);
            }
          } else if ((D & 63) == 0) {
            if (concurrent) {
              VELLUM_GPU_LAUNCH_CONCURRENT(
                  bf16_wmma_gemm_16x32_fused6,
                  hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm_16x32_fused6,
                  static_cast<uint32_t>(total_nt), 1, 1, 128, 1, 1,
                  sl, x_b16, static_cast<const float*>(nullptr), M, D, n_sl);
            } else {
              VELLUM_GPU_LAUNCH(
                  bf16_wmma_gemm_16x32_fused6,
                  hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm_16x32_fused6,
                  static_cast<uint32_t>(total_nt), 1, 1, 128, 1, 1,
                  sl, x_b16, static_cast<const float*>(nullptr), M, D, n_sl);
            }
          } else {
            VELLUM_GPU_LAUNCH(
                bf16_wmma_gemm_32x32_fused6,
                hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm_32x32_fused6,
                static_cast<uint32_t>(total_nt),
                static_cast<uint32_t>((M + 31) / 32), 1, 128, 1, 1,
                sl, x_b16, static_cast<const float*>(nullptr), M, D, n_sl);
          }
        };
        hip_gemm_moe::hip_kernels::FusedGemvSlabs6 sl{};
        int32_t ns = 0;
        auto add_tile_slab = [&](hip_gemm_moe::hip_kernels::FusedGemvSlabs6& dst, int32_t& cnt,
                                 const uint16_t* w, float* y, int32_t n_rows) {
          dst.w[cnt] = w;
          dst.y[cnt] = y;
          dst.n[cnt] = n_rows;
          dst.off[cnt + 1] = dst.off[cnt] + (n_rows + tile_n_div - 1) / tile_n_div;
          ++cnt;
        };
        sl.off[0] = 0;
        add_tile_slab(sl, ns, static_cast<const uint16_t*>(dl.w_q.dev_ptr), d_q, q_dim);
        add_tile_slab(sl, ns, static_cast<const uint16_t*>(dl.w_gate.dev_ptr), d_gate, q_dim);
        add_tile_slab(sl, ns, static_cast<const uint16_t*>(dl.w_rel.dev_ptr), d_r, H * arch_.d_rel);
        add_tile_slab(sl, ns, static_cast<const uint16_t*>(dl.sink_proj.dev_ptr), d_sink, H);
        if (shared_qkv_in) {
          add_tile_slab(sl, ns, static_cast<const uint16_t*>(dl.w_k.dev_ptr), d_k, kv_dim);
          add_tile_slab(sl, ns, static_cast<const uint16_t*>(dl.w_v.dev_ptr), d_v, kv_dim);
          fire_fused_gemm(sl, ns, d_x_bf16);
          if (has_dyn_conv) {
            hip_gemm_moe::hip_kernels::FusedGemvSlabs6 sl_dyn{};
            const int32_t dyn_div = (M >= 128) ? 32 : tile_n_div;
            sl_dyn.off[0] = 0;
            sl_dyn.w[0] = static_cast<const uint16_t*>(dl.v_conv_proj.dev_ptr);
            sl_dyn.y[0] = d_v_dyn_w;
            sl_dyn.n[0] = KV * 4;
            sl_dyn.off[1] = (KV * 4 + dyn_div - 1) / dyn_div;
            sl_dyn.w[1] = static_cast<const uint16_t*>(dl.k_conv_proj.dev_ptr);
            sl_dyn.y[1] = d_k_dyn_w;
            sl_dyn.n[1] = KV * 4;
            sl_dyn.off[2] = sl_dyn.off[1] + (KV * 4 + dyn_div - 1) / dyn_div;
            if (M >= 128) {
              VELLUM_GPU_LAUNCH_CONCURRENT(
                  bf16_wmma_gemm_32x32_fused6,
                  hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm_32x32_fused6,
                  static_cast<uint32_t>(sl_dyn.off[2]),
                  static_cast<uint32_t>((M + 31) / 32), 1, 128, 1, 1,
                  sl_dyn, d_x_bf16, static_cast<const float*>(nullptr), M, D, 2);
            } else {
              fire_fused_gemm(sl_dyn, 2, d_x_bf16, /*concurrent=*/true);
            }
            k_dyn_ptr = d_k_dyn_w;
            v_dyn_ptr = d_v_dyn_w;
          }
        } else {
          fire_fused_gemm(sl, ns, d_x_bf16);
          if (d_k_in_bf16 != nullptr && d_v_in_bf16 != nullptr) {
            hip_gemm_moe::hip_kernels::FusedGemvSlabs6 sl_k{};
            int32_t ns_k = 0;
            sl_k.off[0] = 0;
            add_tile_slab(sl_k, ns_k, static_cast<const uint16_t*>(dl.w_k.dev_ptr), d_k, kv_dim);
            if (has_dyn_conv) {
              add_tile_slab(sl_k, ns_k, static_cast<const uint16_t*>(dl.k_conv_proj.dev_ptr), d_k_dyn_w, KV * 4);
            }
            fire_fused_gemm(sl_k, ns_k, d_k_in_bf16, /*concurrent=*/true);

            hip_gemm_moe::hip_kernels::FusedGemvSlabs6 sl_v{};
            int32_t ns_v = 0;
            sl_v.off[0] = 0;
            add_tile_slab(sl_v, ns_v, static_cast<const uint16_t*>(dl.w_v.dev_ptr), d_v, kv_dim);
            if (has_dyn_conv) {
              add_tile_slab(sl_v, ns_v, static_cast<const uint16_t*>(dl.v_conv_proj.dev_ptr), d_v_dyn_w, KV * 4);
              k_dyn_ptr = d_k_dyn_w;
              v_dyn_ptr = d_v_dyn_w;
            }
            fire_fused_gemm(sl_v, ns_v, d_v_in_bf16, /*concurrent=*/true);
          } else {
            launch_bf16_linear_hip(
                static_cast<const uint16_t*>(dl.w_k.dev_ptr), d_k_in, nullptr, d_k, M, kv_dim, D,
                d_k_in_bf16 != nullptr, d_k_in_bf16);
            launch_bf16_linear_hip(
                static_cast<const uint16_t*>(dl.w_v.dev_ptr), d_v_in, nullptr, d_v, M, kv_dim, D,
                d_v_in_bf16 != nullptr, d_v_in_bf16);
            if (has_dyn_conv) {
              launch_bf16_linear_hip(
                  static_cast<const uint16_t*>(dl.v_conv_proj.dev_ptr), d_v_in, nullptr,
                  d_v_dyn_w, M, KV * 4, D, d_v_in_bf16 != nullptr, d_v_in_bf16);
              launch_bf16_linear_hip(
                  static_cast<const uint16_t*>(dl.k_conv_proj.dev_ptr), d_k_in, nullptr,
                  d_k_dyn_w, M, KV * 4, D, d_k_in_bf16 != nullptr, d_k_in_bf16);
              k_dyn_ptr = d_k_dyn_w;
              v_dyn_ptr = d_v_dyn_w;
            }
          }
        }
      } else {
        launch_bf16_linear_hip(
            static_cast<const uint16_t*>(dl.w_q.dev_ptr), d_norm, nullptr, d_q, M, q_dim, D, fused_q_bf16);
        launch_bf16_linear_hip(
            static_cast<const uint16_t*>(dl.w_gate.dev_ptr), d_norm, nullptr, d_gate, M, q_dim, D, true);
        launch_bf16_linear_hip(
            static_cast<const uint16_t*>(dl.w_rel.dev_ptr), d_norm, nullptr,
            d_r, M, H * arch_.d_rel, D, true);
        launch_bf16_linear_hip(
            static_cast<const uint16_t*>(dl.sink_proj.dev_ptr), d_norm, nullptr, d_sink, M, H, D, true);
        if (shared_qkv_in && M >= 8) {
          launch_bf16_linear_hip(
              static_cast<const uint16_t*>(dl.w_k.dev_ptr), d_k_in, nullptr, d_k, M, kv_dim, D, true);
          launch_bf16_linear_hip(
              static_cast<const uint16_t*>(dl.w_v.dev_ptr), d_v_in, nullptr, d_v, M, kv_dim, D, true);
        } else {
          launch_bf16_linear_hip(
              static_cast<const uint16_t*>(dl.w_k.dev_ptr), d_k_in, nullptr, d_k, M, kv_dim, D,
              d_k_in_bf16 != nullptr, d_k_in_bf16);
          launch_bf16_linear_hip(
              static_cast<const uint16_t*>(dl.w_v.dev_ptr), d_v_in, nullptr, d_v, M, kv_dim, D,
              d_v_in_bf16 != nullptr, d_v_in_bf16);
        }
        if (has_dyn_conv) {
          launch_bf16_linear_hip(
              static_cast<const uint16_t*>(dl.v_conv_proj.dev_ptr), d_v_in, nullptr,
              d_v_dyn_w, M, KV * 4, D, d_v_in_bf16 != nullptr, d_v_in_bf16);
          launch_bf16_linear_hip(
              static_cast<const uint16_t*>(dl.k_conv_proj.dev_ptr), d_k_in, nullptr,
              d_k_dyn_w, M, KV * 4, D, d_k_in_bf16 != nullptr, d_k_in_bf16);
          k_dyn_ptr = d_k_dyn_w;
          v_dyn_ptr = d_v_dyn_w;
        }
      }

      // Owner-local ShortConv4 on K and V + QRKV L2-clip + V-norm + tau + FP16 paged KV store + RelPos!
      prof_end(PB_QKV);
      prof_begin();
      const int32_t* d_pt = static_cast<const int32_t*>(
          ve.is_swa ? dev_kv_.swa_pt[static_cast<size_t>(ve.pool_visit_idx)].dev_ptr
                    : dev_kv_.glob_pt[static_cast<size_t>(ve.pool_visit_idx)].dev_ptr);
      const int32_t pt_stride = ve.is_swa ? swa_pages_each : dev_kv_.max_glob_pages_per_slot;
      uint16_t* d_pool_k = static_cast<uint16_t*>(
          ve.is_swa ? dev_kv_.swa_pool_k.dev_ptr : dev_kv_.glob_pool_k.dev_ptr);
      uint16_t* d_pool_v = static_cast<uint16_t*>(
          ve.is_swa ? dev_kv_.swa_pool_v.dev_ptr : dev_kv_.glob_pool_v.dev_ptr);

      if (false && hd == 128) {
        bool launched_sconv_kv = false;
        if (!dec_spans.empty()) {
          VELLUM_GPU_LAUNCH(
              sconv_kv_decode_store_f32,
              engine_hip_kernels::k_engine_sconv_kv_decode_store_f32,
              dec_spans.size(), 1, 1, 256, 1, 1,
              d_k, d_v,
              static_cast<const float*>(dl.k_conv.dev_ptr),
              static_cast<const float*>(dl.v_conv.dev_ptr),
              k_dyn_ptr, v_dyn_ptr,
              static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.dec_spans.dev_ptr),
              static_cast<int32_t>(dec_spans.size()),
              static_cast<uint16_t*>(dev_kv_.sconv_k_live.dev_ptr),
              static_cast<uint16_t*>(dev_kv_.sconv_v_live.dev_ptr),
              static_cast<uint16_t*>(dev_kv_.sconv_k_trace.dev_ptr),
              static_cast<uint16_t*>(dev_kv_.sconv_v_trace.dev_ptr),
              nv, ve.visit_idx,
              static_cast<const hip_ops::QrkvRowMeta*>(dev_scratch_.row_meta.dev_ptr),
              d_pt, pt_stride, d_pool_k, d_pool_v,
              opts_.kv_page_tokens, ve.is_swa ? arch_.swa_ring : 0,
              KV, arch_.rms_eps, arch_.qk_l2_clip);
          launched_sconv_kv = true;
        }
        if (!pf_spans.empty()) {
          int32_t max_pf_rows = 0;
          for (const auto& sp : pf_spans) max_pf_rows = std::max(max_pf_rows, sp.n_rows);
          const int32_t rows_per_wg = (max_pf_rows <= 512) ? 16 : 32;
          VELLUM_GPU_LAUNCH(
              sconv_kv_prefill_store_f32,
              engine_hip_kernels::k_engine_sconv_kv_prefill_store_f32,
              (max_pf_rows + rows_per_wg - 1) / rows_per_wg, pf_spans.size(), 1, 256, 1, 1,
              d_k, d_v,
              static_cast<const float*>(dl.k_conv.dev_ptr),
              static_cast<const float*>(dl.v_conv.dev_ptr),
              k_dyn_ptr, v_dyn_ptr,
              static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.pf_spans.dev_ptr),
              static_cast<int32_t>(pf_spans.size()),
              static_cast<const uint16_t*>(dev_kv_.sconv_k_live.dev_ptr),
              static_cast<const uint16_t*>(dev_kv_.sconv_v_live.dev_ptr),
              nv, ve.visit_idx,
              static_cast<const hip_ops::QrkvRowMeta*>(dev_scratch_.row_meta.dev_ptr),
              d_pt, pt_stride, d_pool_k, d_pool_v,
              opts_.kv_page_tokens, ve.is_swa ? arch_.swa_ring : 0,
              KV, arch_.rms_eps, arch_.qk_l2_clip, rows_per_wg);
          VELLUM_GPU_LAUNCH(
              sconv_kv_commit_f32,
              engine_hip_kernels::k_engine_sconv_kv_commit_f32,
              (kv_dim + 255) / 256, pf_spans.size(), 1, 256, 1, 1,
              d_k, d_v,
              static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.pf_spans.dev_ptr),
              static_cast<int32_t>(pf_spans.size()),
              static_cast<uint16_t*>(dev_kv_.sconv_k_live.dev_ptr),
              static_cast<uint16_t*>(dev_kv_.sconv_v_live.dev_ptr),
              nv, ve.visit_idx, kv_dim);
          launched_sconv_kv = true;
        }
        prof_end(PB_SCONV_KV);
        prof_begin();
        if (M <= 4) {
          if (launched_sconv_kv) {
            VELLUM_GPU_LAUNCH_CONCURRENT(
                qr_clip_dec_f32,
                engine_hip_kernels::k_engine_qr_clip_dec_f32,
                H, M, 1, 32, 1, 1,
                static_cast<const hip_ops::QrkvRowMeta*>(dev_scratch_.row_meta.dev_ptr),
                d_q, d_r,
                static_cast<const float*>(dl.q_clip.dev_ptr),
                static_cast<const float*>(dl.rel_clip.dev_ptr),
                d_q_norm, d_r_clip,
                ve.is_swa ? arch_.swa_ring : 0,
                H, arch_.d_rel, arch_.qk_l2_clip, arch_.rel_l2_clip,
                hip_ops::kInklingLogScaleFloor, hip_ops::kInklingLogScaleAlpha);
          } else {
            VELLUM_GPU_LAUNCH(
                qr_clip_dec_f32,
                engine_hip_kernels::k_engine_qr_clip_dec_f32,
                H, M, 1, 32, 1, 1,
                static_cast<const hip_ops::QrkvRowMeta*>(dev_scratch_.row_meta.dev_ptr),
                d_q, d_r,
                static_cast<const float*>(dl.q_clip.dev_ptr),
                static_cast<const float*>(dl.rel_clip.dev_ptr),
                d_q_norm, d_r_clip,
                ve.is_swa ? arch_.swa_ring : 0,
                H, arch_.d_rel, arch_.qk_l2_clip, arch_.rel_l2_clip,
                hip_ops::kInklingLogScaleFloor, hip_ops::kInklingLogScaleAlpha);
          }
        } else if (launched_sconv_kv) {
          VELLUM_GPU_LAUNCH_CONCURRENT(
              qr_clip_f32,
              engine_hip_kernels::k_engine_qr_clip_f32,
              H / 8, M, 1, 256, 1, 1,
              static_cast<const hip_ops::QrkvRowMeta*>(dev_scratch_.row_meta.dev_ptr), M,
              d_q, d_r,
              static_cast<const float*>(dl.q_clip.dev_ptr),
              static_cast<const float*>(dl.rel_clip.dev_ptr),
              d_q_norm, d_r_clip,
              ve.is_swa ? arch_.swa_ring : 0,
              H, arch_.d_rel, arch_.qk_l2_clip, arch_.rel_l2_clip,
              hip_ops::kInklingLogScaleFloor, hip_ops::kInklingLogScaleAlpha);
        } else {
          VELLUM_GPU_LAUNCH(
              qr_clip_f32,
              engine_hip_kernels::k_engine_qr_clip_f32,
              H / 8, M, 1, 256, 1, 1,
              static_cast<const hip_ops::QrkvRowMeta*>(dev_scratch_.row_meta.dev_ptr), M,
              d_q, d_r,
              static_cast<const float*>(dl.q_clip.dev_ptr),
              static_cast<const float*>(dl.rel_clip.dev_ptr),
              d_q_norm, d_r_clip,
              ve.is_swa ? arch_.swa_ring : 0,
              H, arch_.d_rel, arch_.qk_l2_clip, arch_.rel_l2_clip,
              hip_ops::kInklingLogScaleFloor, hip_ops::kInklingLogScaleAlpha);
        }
      } else {
        launch_sconv_hip(
            d_k, d_k_conv, static_cast<const float*>(dl.k_conv.dev_ptr), k_dyn_ptr, hd,
            dev_kv_.sconv_k_live, dev_kv_.sconv_k_trace, ve.visit_idx, kv_dim);
        launch_sconv_hip(
            d_v, d_v_conv, static_cast<const float*>(dl.v_conv.dev_ptr), v_dyn_ptr, hd,
            dev_kv_.sconv_v_live, dev_kv_.sconv_v_trace, ve.visit_idx, kv_dim,
            /*add_to_out=*/false, /*concurrent_decode=*/true);

        prof_end(PB_SCONV_KV);
        prof_begin();
        const bool use_global_tq =
            (!ve.is_swa && hd == 128 && opts_.global_kv_quant != tq_kv::VellumKvQuantMode::FP16);
        const bool use_global_tq4 = (opts_.global_kv_quant == tq_kv::VellumKvQuantMode::TQ4);
        if (use_global_tq) {
          if (use_global_tq4) {
            VELLUM_GPU_LAUNCH(
                qrkv_clip_store_paged_tq4_f32,
                engine_hip_kernels::k_engine_qrkv_clip_store_paged_tq_f32<4>,
                H, M, 1, 32, 1, 1,
                static_cast<const hip_ops::QrkvRowMeta*>(dev_scratch_.row_meta.dev_ptr), M,
                d_q, d_k_conv, d_v_conv, d_r,
                static_cast<const float*>(dl.q_clip.dev_ptr),
                static_cast<const float*>(dl.rel_clip.dev_ptr),
                d_q_norm, d_r_clip,
                d_pt, pt_stride,
                static_cast<uint8_t*>(dev_kv_.glob_pool_k.dev_ptr),
                static_cast<uint8_t*>(dev_kv_.glob_pool_v.dev_ptr),
                static_cast<uint16_t*>(dev_kv_.glob_scale_k.dev_ptr),
                static_cast<uint16_t*>(dev_kv_.glob_scale_v.dev_ptr),
                opts_.kv_page_tokens,
                H, KV, arch_.d_rel, arch_.rms_eps, arch_.qk_l2_clip, arch_.rel_l2_clip,
                hip_ops::kInklingLogScaleFloor, hip_ops::kInklingLogScaleAlpha);
          } else {
            VELLUM_GPU_LAUNCH(
                qrkv_clip_store_paged_tq8_f32,
                engine_hip_kernels::k_engine_qrkv_clip_store_paged_tq_f32<8>,
                H, M, 1, 32, 1, 1,
                static_cast<const hip_ops::QrkvRowMeta*>(dev_scratch_.row_meta.dev_ptr), M,
                d_q, d_k_conv, d_v_conv, d_r,
                static_cast<const float*>(dl.q_clip.dev_ptr),
                static_cast<const float*>(dl.rel_clip.dev_ptr),
                d_q_norm, d_r_clip,
                d_pt, pt_stride,
                static_cast<uint8_t*>(dev_kv_.glob_pool_k.dev_ptr),
                static_cast<uint8_t*>(dev_kv_.glob_pool_v.dev_ptr),
                static_cast<uint16_t*>(dev_kv_.glob_scale_k.dev_ptr),
                static_cast<uint16_t*>(dev_kv_.glob_scale_v.dev_ptr),
                opts_.kv_page_tokens,
                H, KV, arch_.d_rel, arch_.rms_eps, arch_.qk_l2_clip, arch_.rel_l2_clip,
                hip_ops::kInklingLogScaleFloor, hip_ops::kInklingLogScaleAlpha);
          }
        } else {
          VELLUM_GPU_LAUNCH(
              qrkv_clip_store_paged_f32,
              engine_hip_kernels::k_engine_qrkv_clip_store_paged_f32,
              H, M, 1, 32, 1, 1,
              static_cast<const hip_ops::QrkvRowMeta*>(dev_scratch_.row_meta.dev_ptr), M,
              d_q, d_k_conv, d_v_conv, d_r,
              static_cast<const float*>(dl.q_clip.dev_ptr),
              static_cast<const float*>(dl.rel_clip.dev_ptr),
              d_q_norm, d_r_clip,
              d_pt, pt_stride, d_pool_k, d_pool_v,
              opts_.kv_page_tokens, ve.is_swa ? arch_.swa_ring : 0,
              H, KV, hd, arch_.d_rel, arch_.rms_eps, arch_.qk_l2_clip, arch_.rel_l2_clip,
              hip_ops::kInklingLogScaleFloor, hip_ops::kInklingLogScaleAlpha);
        }
      }

      const int32_t scalar_attn_rows = (hd == 128 && !pf_spans.empty()) ? M_dec : M;
      const bool inline_pf_rel_bias = (hd == 128 && !pf_spans.empty() && arch_.d_rel == 16);
      const int32_t rel_proj_rows = inline_pf_rel_bias ? scalar_attn_rows : M;
      if (rel_proj_rows > 0) {
        if (rel_proj_rows >= 1 && arch_.d_rel == 16) {
          const int32_t total_rh = rel_proj_rows * H;
          VELLUM_GPU_LAUNCH(
              relpos_bias_proj_tiled16_f32,
              hip_ops::k_relpos_bias_proj_tiled16_f32,
              (arch_.rel_extent + 63) / 64, (total_rh + 31) / 32, 1, 256, 1, 1,
              d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
              d_rel_bias, total_rh, arch_.rel_extent);
        } else {
          VELLUM_GPU_LAUNCH(
              relpos_bias_proj_f32,
              hip_ops::k_relpos_bias_proj_f32,
              (arch_.rel_extent + 255) / 256, H, rel_proj_rows, 256, 1, 1,
              d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
              d_rel_bias, rel_proj_rows, H, arch_.d_rel, arch_.rel_extent);
        }
      }

      // Wave32 SWA / Global Split-KV FlashAttn-2 (decode rows) + 64-Q WMMA FlashAttn-2 (prefill spans)!
      prof_end(PB_QRKV_REL);
      prof_begin();
      const bool use_global_tq_attn =
          (!ve.is_swa && hd == 128 && opts_.global_kv_quant != tq_kv::VellumKvQuantMode::FP16);
      const bool use_global_tq4_attn = (opts_.global_kv_quant == tq_kv::VellumKvQuantMode::TQ4);
      const uint16_t* d_glob_sc_k = static_cast<const uint16_t*>(dev_kv_.glob_scale_k.dev_ptr);
      const uint16_t* d_glob_sc_v = static_cast<const uint16_t*>(dev_kv_.glob_scale_v.dev_ptr);
      if (scalar_attn_rows > 0) {
        const bool use_gqa3_dec_split =
            (hd == 128 && KV > 0 && (H / KV) == 3 && !dec_spans.empty() && scalar_attn_rows == M_dec);
        if (use_gqa3_dec_split) {
#if ANNUL_VELLUM_LEGACY_HIP
          static_assert(sizeof(hip_attn::AttentionSpanDesc) == sizeof(hip_ops::ShortConvSpanDesc) &&
                            offsetof(hip_attn::AttentionSpanDesc, slot) == offsetof(hip_ops::ShortConvSpanDesc, slot) &&
                            offsetof(hip_attn::AttentionSpanDesc, row_offset) == offsetof(hip_ops::ShortConvSpanDesc, row_offset) &&
                            offsetof(hip_attn::AttentionSpanDesc, n_rows) == offsetof(hip_ops::ShortConvSpanDesc, n_rows),
                        "AttentionSpanDesc must match ShortConvSpanDesc layout");
#endif
          const int32_t max_dec_kspan =
              ve.is_swa ? std::min(arch_.swa_window, max_dec_pos + 1) : (max_dec_pos + 1);
          const int32_t n_sp = static_cast<int32_t>(dec_spans.size());
          const int32_t min_splits_cus = (40 + KV * n_sp - 1) / (KV * n_sp);
          const int32_t cap_splits =
              (KV * n_sp >= 64 && max_dec_kspan <= 2048) ? 6 : (ve.is_swa ? kSwaDecodeSplits : kGlobalSplits);
          const int32_t step_div = ve.is_swa ? 64 : 128;
          const int32_t n_splits = std::clamp(
              (max_dec_kspan + step_div - 1) / step_div,
              std::min(min_splits_cus, cap_splits), cap_splits);
          if (use_global_tq_attn) {
            if (M_dec >= 3 && max_dec_rows <= 4 && max_dec_kspan >= n_splits * 48) {
              if (use_global_tq4_attn) {
                VELLUM_GPU_LAUNCH(
                    flash_attn_decode_wmma_gqa3_tq4,
                    hip_attn::k_flash_attn_decode_wmma_gqa3_tq<4>,
                    KV, dec_spans.size(), n_splits, 64, 1, 1,
                    static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
#if ANNUL_HAS_CATALYST_BACKEND
                    static_cast<const void*>(dev_scratch_.dec_spans.dev_ptr),
#else
                    static_cast<const hip_attn::AttentionSpanDesc*>(dev_scratch_.dec_spans.dev_ptr),
#endif
                    static_cast<int32_t>(dec_spans.size()),
                    d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v, d_glob_sc_k, d_glob_sc_v,
                    d_rel_bias, d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_m.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_l.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_o.dev_ptr),
                    H, KV, opts_.kv_page_tokens,
                    arch_.swa_window, 0, n_splits,
                    arch_.d_rel, arch_.rel_extent, false);
              } else {
                VELLUM_GPU_LAUNCH(
                    flash_attn_decode_wmma_gqa3_tq8,
                    hip_attn::k_flash_attn_decode_wmma_gqa3_tq<8>,
                    KV, dec_spans.size(), n_splits, 64, 1, 1,
                    static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
#if ANNUL_HAS_CATALYST_BACKEND
                    static_cast<const void*>(dev_scratch_.dec_spans.dev_ptr),
#else
                    static_cast<const hip_attn::AttentionSpanDesc*>(dev_scratch_.dec_spans.dev_ptr),
#endif
                    static_cast<int32_t>(dec_spans.size()),
                    d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v, d_glob_sc_k, d_glob_sc_v,
                    d_rel_bias, d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_m.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_l.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_o.dev_ptr),
                    H, KV, opts_.kv_page_tokens,
                    arch_.swa_window, 0, n_splits,
                    arch_.d_rel, arch_.rel_extent, false);
              }
            } else if (max_dec_rows == 1) {
              if (use_global_tq4_attn) {
                VELLUM_GPU_LAUNCH(
                    flash_attn_decode_split_part_gqa_tq4_mr1,
                    VELLUM_HIP_K2(hip_attn::k_flash_attn_decode_split_part_gqa_tq, 1, 4),
                    KV, dec_spans.size(), n_splits, 96, 1, 1,
                    static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
#if ANNUL_HAS_CATALYST_BACKEND
                    static_cast<const void*>(dev_scratch_.dec_spans.dev_ptr),
#else
                    static_cast<const hip_attn::AttentionSpanDesc*>(dev_scratch_.dec_spans.dev_ptr),
#endif
                    static_cast<int32_t>(dec_spans.size()),
                    d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v, d_glob_sc_k, d_glob_sc_v,
                    d_rel_bias, d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_m.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_l.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_o.dev_ptr),
                    H, KV, opts_.kv_page_tokens,
                    arch_.swa_window, 0, n_splits,
                    arch_.d_rel, arch_.rel_extent, false);
              } else {
                VELLUM_GPU_LAUNCH(
                    flash_attn_decode_split_part_gqa_tq8_mr1,
                    VELLUM_HIP_K2(hip_attn::k_flash_attn_decode_split_part_gqa_tq, 1, 8),
                    KV, dec_spans.size(), n_splits, 96, 1, 1,
                    static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
#if ANNUL_HAS_CATALYST_BACKEND
                    static_cast<const void*>(dev_scratch_.dec_spans.dev_ptr),
#else
                    static_cast<const hip_attn::AttentionSpanDesc*>(dev_scratch_.dec_spans.dev_ptr),
#endif
                    static_cast<int32_t>(dec_spans.size()),
                    d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v, d_glob_sc_k, d_glob_sc_v,
                    d_rel_bias, d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_m.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_l.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_o.dev_ptr),
                    H, KV, opts_.kv_page_tokens,
                    arch_.swa_window, 0, n_splits,
                    arch_.d_rel, arch_.rel_extent, false);
              }
            } else {
              if (use_global_tq4_attn) {
                VELLUM_GPU_LAUNCH(
                    flash_attn_decode_split_part_gqa_tq4,
                    VELLUM_HIP_K2(hip_attn::k_flash_attn_decode_split_part_gqa_tq, 4, 4),
                    KV, dec_spans.size(), n_splits, 96, 1, 1,
                    static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
#if ANNUL_HAS_CATALYST_BACKEND
                    static_cast<const void*>(dev_scratch_.dec_spans.dev_ptr),
#else
                    static_cast<const hip_attn::AttentionSpanDesc*>(dev_scratch_.dec_spans.dev_ptr),
#endif
                    static_cast<int32_t>(dec_spans.size()),
                    d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v, d_glob_sc_k, d_glob_sc_v,
                    d_rel_bias, d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_m.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_l.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_o.dev_ptr),
                    H, KV, opts_.kv_page_tokens,
                    arch_.swa_window, 0, n_splits,
                    arch_.d_rel, arch_.rel_extent, false);
              } else {
                VELLUM_GPU_LAUNCH(
                    flash_attn_decode_split_part_gqa_tq8,
                    VELLUM_HIP_K2(hip_attn::k_flash_attn_decode_split_part_gqa_tq, 4, 8),
                    KV, dec_spans.size(), n_splits, 96, 1, 1,
                    static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
#if ANNUL_HAS_CATALYST_BACKEND
                    static_cast<const void*>(dev_scratch_.dec_spans.dev_ptr),
#else
                    static_cast<const hip_attn::AttentionSpanDesc*>(dev_scratch_.dec_spans.dev_ptr),
#endif
                    static_cast<int32_t>(dec_spans.size()),
                    d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v, d_glob_sc_k, d_glob_sc_v,
                    d_rel_bias, d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_m.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_l.dev_ptr),
                    static_cast<float*>(dev_scratch_.split_o.dev_ptr),
                    H, KV, opts_.kv_page_tokens,
                    arch_.swa_window, 0, n_splits,
                    arch_.d_rel, arch_.rel_extent, false);
              }
            }
            VELLUM_GPU_LAUNCH(
                flash_attn_global_split_reduce_tq_wave32_f32,
                hip_attn::k_flash_attn_global_split_reduce_tq_wave32_f32,
                H, scalar_attn_rows, 1, 32, 1, 1,
                static_cast<const float*>(dev_scratch_.split_m.dev_ptr),
                static_cast<const float*>(dev_scratch_.split_l.dev_ptr),
                static_cast<const float*>(dev_scratch_.split_o.dev_ptr),
                d_sink, d_gate, d_attn_out, scalar_attn_rows, H, hd, n_splits);
          } else {
            if (M_dec >= 3 && max_dec_rows <= 4 && max_dec_kspan >= n_splits * 48) {
              VELLUM_GPU_LAUNCH(
                  flash_attn_decode_wmma_gqa3_f16,
                  hip_attn::k_flash_attn_decode_wmma_gqa3_f16,
                  KV, dec_spans.size(), n_splits, 64, 1, 1,
                  static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
#if ANNUL_HAS_CATALYST_BACKEND
                  static_cast<const void*>(dev_scratch_.dec_spans.dev_ptr),
#else
                  static_cast<const hip_attn::AttentionSpanDesc*>(dev_scratch_.dec_spans.dev_ptr),
#endif
                  static_cast<int32_t>(dec_spans.size()),
                  d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v,
                  d_rel_bias, d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
                  static_cast<float*>(dev_scratch_.split_m.dev_ptr),
                  static_cast<float*>(dev_scratch_.split_l.dev_ptr),
                  static_cast<float*>(dev_scratch_.split_o.dev_ptr),
                  H, KV, opts_.kv_page_tokens,
                  arch_.swa_window, ve.is_swa ? arch_.swa_ring : 0, n_splits,
                  arch_.d_rel, arch_.rel_extent, ve.is_swa);
            } else if (max_dec_rows == 1) {
              VELLUM_GPU_LAUNCH(
                  flash_attn_decode_split_part_gqa_f16_mr1,
                  hip_attn::k_flash_attn_decode_split_part_gqa_f16<1>,
                  KV, dec_spans.size(), n_splits, 96, 1, 1,
                  static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
#if ANNUL_HAS_CATALYST_BACKEND
                  static_cast<const void*>(dev_scratch_.dec_spans.dev_ptr),
#else
                  static_cast<const hip_attn::AttentionSpanDesc*>(dev_scratch_.dec_spans.dev_ptr),
#endif
                  static_cast<int32_t>(dec_spans.size()),
                  d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v,
                  d_rel_bias, d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
                  static_cast<float*>(dev_scratch_.split_m.dev_ptr),
                  static_cast<float*>(dev_scratch_.split_l.dev_ptr),
                  static_cast<float*>(dev_scratch_.split_o.dev_ptr),
                  H, KV, opts_.kv_page_tokens,
                  arch_.swa_window, ve.is_swa ? arch_.swa_ring : 0, n_splits,
                  arch_.d_rel, arch_.rel_extent, ve.is_swa);
            } else {
              VELLUM_GPU_LAUNCH(
                  flash_attn_decode_split_part_gqa_f16,
                  hip_attn::k_flash_attn_decode_split_part_gqa_f16<4>,
                  KV, dec_spans.size(), n_splits, 96, 1, 1,
                  static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
#if ANNUL_HAS_CATALYST_BACKEND
                  static_cast<const void*>(dev_scratch_.dec_spans.dev_ptr),
#else
                  static_cast<const hip_attn::AttentionSpanDesc*>(dev_scratch_.dec_spans.dev_ptr),
#endif
                  static_cast<int32_t>(dec_spans.size()),
                  d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v,
                  d_rel_bias, d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
                  static_cast<float*>(dev_scratch_.split_m.dev_ptr),
                  static_cast<float*>(dev_scratch_.split_l.dev_ptr),
                  static_cast<float*>(dev_scratch_.split_o.dev_ptr),
                  H, KV, opts_.kv_page_tokens,
                  arch_.swa_window, ve.is_swa ? arch_.swa_ring : 0, n_splits,
                  arch_.d_rel, arch_.rel_extent, ve.is_swa);
            }
            VELLUM_GPU_LAUNCH(
                flash_attn_global_split_reduce_wave32_f32,
                hip_attn::k_flash_attn_global_split_reduce_wave32_f32,
                H, scalar_attn_rows, 1, 32, 1, 1,
                static_cast<const float*>(dev_scratch_.split_m.dev_ptr),
                static_cast<const float*>(dev_scratch_.split_l.dev_ptr),
                static_cast<const float*>(dev_scratch_.split_o.dev_ptr),
                d_sink, d_gate, d_attn_out, scalar_attn_rows, H, hd, n_splits);
          }
        } else if (ve.is_swa) {
          VELLUM_GPU_LAUNCH(
              flash_attn_swa_wave32_f32,
              hip_attn::k_flash_attn_swa_wave32_f32,
              H, scalar_attn_rows, 1, 32, 1, 1,
              static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
              scalar_attn_rows,
              d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v,
              d_rel_bias, d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
              d_sink, d_gate, d_attn_out,
              H, KV, hd, arch_.swa_window, arch_.swa_ring, opts_.kv_page_tokens,
              arch_.d_rel, arch_.rel_extent, true);
        } else {
          VELLUM_GPU_LAUNCH(
              flash_attn_global_split_part_wave32_f32,
              hip_attn::k_flash_attn_global_split_part_wave32_f32,
              H, scalar_attn_rows, kGlobalSplits, 32, 1, 1,
              static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
              scalar_attn_rows,
              d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v,
              d_rel_bias, d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
              static_cast<float*>(dev_scratch_.split_m.dev_ptr),
              static_cast<float*>(dev_scratch_.split_l.dev_ptr),
              static_cast<float*>(dev_scratch_.split_o.dev_ptr),
              H, KV, hd, opts_.kv_page_tokens, kGlobalSplits,
              arch_.d_rel, arch_.rel_extent, false, false,
              hip_ops::kInklingLogScaleFloor, hip_ops::kInklingLogScaleAlpha);
          VELLUM_GPU_LAUNCH(
              flash_attn_global_split_reduce_wave32_f32,
              hip_attn::k_flash_attn_global_split_reduce_wave32_f32,
              H, scalar_attn_rows, 1, 32, 1, 1,
              static_cast<const float*>(dev_scratch_.split_m.dev_ptr),
              static_cast<const float*>(dev_scratch_.split_l.dev_ptr),
              static_cast<const float*>(dev_scratch_.split_o.dev_ptr),
              d_sink, d_gate, d_attn_out, scalar_attn_rows, H, hd, kGlobalSplits);
        }
      }
      const bool fused_attn_bf16 = (hd == 128 && !pf_spans.empty() && scalar_attn_rows == 0 && M >= 16);
      if (hd == 128 && !pf_spans.empty()) {
        const bool use_gqa3_prefill = (KV > 0 && (H / KV) == 3 && (H % 3) == 0);
        for (const auto& sp : pf_spans) {
          if (use_gqa3_prefill) {
            const auto* rel_f16_ptr = static_cast<const uint16_t*>(dl.rel_bias_f16.dev_ptr);
            const bool use_k64_f16rb = false;
            if (use_global_tq_attn) {
              if (use_global_tq4_attn) {
                VELLUM_GPU_LAUNCH(
                    flash_attn_prefill_gqa3_q32_k64_global_tq4,
                    hip_attn::k_flash_attn_prefill_gqa3_q32_k64_global_tq<4>,
                    KV, (sp.n_rows + 31) / 32, 1, 384, 1, 1,
                    static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
                    sp.row_offset, sp.n_rows,
                    d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v, d_glob_sc_k, d_glob_sc_v,
                    inline_pf_rel_bias ? static_cast<const float*>(nullptr) : d_rel_bias,
                    d_sink, d_gate, d_attn_out,
                    H, KV, hd, opts_.kv_page_tokens,
                    arch_.swa_window, 0,
                    arch_.rel_extent, false,
                    inline_pf_rel_bias ? d_r_clip : static_cast<const float*>(nullptr),
                    inline_pf_rel_bias ? static_cast<const float*>(dl.rel_bias.dev_ptr)
                                       : static_cast<const float*>(nullptr),
                    fused_attn_bf16 ? static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr)
                                    : static_cast<uint16_t*>(nullptr));
              } else {
                VELLUM_GPU_LAUNCH(
                    flash_attn_prefill_gqa3_q32_k64_global_tq8,
                    hip_attn::k_flash_attn_prefill_gqa3_q32_k64_global_tq<8>,
                    KV, (sp.n_rows + 31) / 32, 1, 384, 1, 1,
                    static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
                    sp.row_offset, sp.n_rows,
                    d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v, d_glob_sc_k, d_glob_sc_v,
                    inline_pf_rel_bias ? static_cast<const float*>(nullptr) : d_rel_bias,
                    d_sink, d_gate, d_attn_out,
                    H, KV, hd, opts_.kv_page_tokens,
                    arch_.swa_window, 0,
                    arch_.rel_extent, false,
                    inline_pf_rel_bias ? d_r_clip : static_cast<const float*>(nullptr),
                    inline_pf_rel_bias ? static_cast<const float*>(dl.rel_bias.dev_ptr)
                                       : static_cast<const float*>(nullptr),
                    fused_attn_bf16 ? static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr)
                                    : static_cast<uint16_t*>(nullptr));
              }
            } else if (use_k64_f16rb && ve.is_swa) {
              VELLUM_GPU_LAUNCH(
                  flash_attn_prefill_gqa3_q32_k64_swa_f16rb_f16,
                  hip_attn::k_flash_attn_prefill_gqa3_q32_k64_swa_f16rb_f16,
                  KV, (sp.n_rows + 31) / 32, 1, 384, 1, 1,
                  static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
                  sp.row_offset, sp.n_rows,
                  d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v,
                  static_cast<const float*>(nullptr),
                  d_sink, d_gate, d_attn_out,
                  H, KV, hd, opts_.kv_page_tokens,
                  arch_.swa_window, arch_.swa_ring,
                  arch_.rel_extent, true,
                  d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
                  fused_attn_bf16 ? static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr)
                                  : static_cast<uint16_t*>(nullptr),
                  rel_f16_ptr);
            } else if (use_k64_f16rb) {
              VELLUM_GPU_LAUNCH(
                  flash_attn_prefill_gqa3_q32_k64_global_f16rb_f16,
                  hip_attn::k_flash_attn_prefill_gqa3_q32_k64_global_f16rb_f16,
                  KV, (sp.n_rows + 31) / 32, 1, 384, 1, 1,
                  static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
                  sp.row_offset, sp.n_rows,
                  d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v,
                  static_cast<const float*>(nullptr),
                  d_sink, d_gate, d_attn_out,
                  H, KV, hd, opts_.kv_page_tokens,
                  arch_.swa_window, 0,
                  arch_.rel_extent, false,
                  d_r_clip, static_cast<const float*>(dl.rel_bias.dev_ptr),
                  fused_attn_bf16 ? static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr)
                                  : static_cast<uint16_t*>(nullptr),
                  rel_f16_ptr);
            } else if (sp.n_rows <= 512) {
              VELLUM_GPU_LAUNCH(
                  flash_attn_prefill_gqa3_q32_dsplit_f16,
                  hip_attn::k_flash_attn_prefill_gqa3_q32_dsplit_f16,
                  KV, (sp.n_rows + 31) / 32, 1, 384, 1, 1,
                  static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
                  sp.row_offset, sp.n_rows,
                  d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v,
                  inline_pf_rel_bias ? static_cast<const float*>(nullptr) : d_rel_bias,
                  d_sink, d_gate, d_attn_out,
                  H, KV, hd, opts_.kv_page_tokens,
                  arch_.swa_window, ve.is_swa ? arch_.swa_ring : 0,
                  arch_.rel_extent, ve.is_swa,
                  inline_pf_rel_bias ? d_r_clip : static_cast<const float*>(nullptr),
                  inline_pf_rel_bias ? static_cast<const float*>(dl.rel_bias.dev_ptr)
                                     : static_cast<const float*>(nullptr),
                  fused_attn_bf16 ? static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr)
                                  : static_cast<uint16_t*>(nullptr));
            } else if (ve.is_swa) {
              VELLUM_GPU_LAUNCH(
                  flash_attn_prefill_gqa3_q32_k64_swa_f16,
                  hip_attn::k_flash_attn_prefill_gqa3_q32_k64_swa_f16,
                  KV, (sp.n_rows + 31) / 32, 1, 384, 1, 1,
                  static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
                  sp.row_offset, sp.n_rows,
                  d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v,
                  inline_pf_rel_bias ? static_cast<const float*>(nullptr) : d_rel_bias,
                  d_sink, d_gate, d_attn_out,
                  H, KV, hd, opts_.kv_page_tokens,
                  arch_.swa_window, arch_.swa_ring,
                  arch_.rel_extent, true,
                  inline_pf_rel_bias ? d_r_clip : static_cast<const float*>(nullptr),
                  inline_pf_rel_bias ? static_cast<const float*>(dl.rel_bias.dev_ptr)
                                     : static_cast<const float*>(nullptr),
                  fused_attn_bf16 ? static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr)
                                  : static_cast<uint16_t*>(nullptr));
            } else {
              VELLUM_GPU_LAUNCH(
                  flash_attn_prefill_gqa3_q32_k64_global_f16,
                  hip_attn::k_flash_attn_prefill_gqa3_q32_k64_global_f16,
                  KV, (sp.n_rows + 31) / 32, 1, 384, 1, 1,
                  static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
                  sp.row_offset, sp.n_rows,
                  d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v,
                  inline_pf_rel_bias ? static_cast<const float*>(nullptr) : d_rel_bias,
                  d_sink, d_gate, d_attn_out,
                  H, KV, hd, opts_.kv_page_tokens,
                  arch_.swa_window, 0,
                  arch_.rel_extent, false,
                  inline_pf_rel_bias ? d_r_clip : static_cast<const float*>(nullptr),
                  inline_pf_rel_bias ? static_cast<const float*>(dl.rel_bias.dev_ptr)
                                     : static_cast<const float*>(nullptr),
                  fused_attn_bf16 ? static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr)
                                  : static_cast<uint16_t*>(nullptr));
            }
          } else {
            VELLUM_GPU_LAUNCH(
                flash_attn_prefill_wmma_q64_dsplit_f16,
                hip_attn::k_flash_attn_prefill_wmma_q64_dsplit_f16,
                H, (sp.n_rows + 63) / 64, 1, 256, 1, 1,
                static_cast<const hip_attn::AttentionRowDesc*>(dev_scratch_.attn_rows.dev_ptr),
                sp.row_offset, sp.n_rows,
                d_q_norm, d_pt, pt_stride, d_pool_k, d_pool_v,
                inline_pf_rel_bias ? static_cast<const float*>(nullptr) : d_rel_bias,
                d_sink, d_gate, d_attn_out,
                H, KV, hd, opts_.kv_page_tokens,
                arch_.swa_window, ve.is_swa ? arch_.swa_ring : 0,
                arch_.rel_extent, ve.is_swa,
                inline_pf_rel_bias ? d_r_clip : static_cast<const float*>(nullptr),
                inline_pf_rel_bias ? static_cast<const float*>(dl.rel_bias.dev_ptr)
                                   : static_cast<const float*>(nullptr),
                fused_attn_bf16 ? static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr)
                                : static_cast<uint16_t*>(nullptr));
          }
        }
      }

      // O-proj + post-attn ShortConv4 + BlockAttentionResidual block boundary / residual add.
      prof_end(PB_ATTN);
      prof_begin();
      if (save_block_here) ++n_blocks;
      bool spans_128_ok = (!pf_spans.empty() && dec_spans.empty() && M >= 128 && D >= 128 &&
                           (D & 7) == 0 && (q_dim & 7) == 0 && fused_attn_bf16);
      if (spans_128_ok) {
        for (size_t si = 0; si < pf_spans.size(); ++si) {
          if ((pf_spans[si].row_offset & 127) != 0 ||
              ((pf_spans[si].n_rows & 127) != 0 && si + 1u < pf_spans.size())) {
            spans_128_ok = false;
            break;
          }
        }
      }
      if (M == 1 && !dec_spans.empty() && pf_spans.empty() && (D & 7) == 0 && (q_dim & 7) == 0) {
        const uint32_t w_gx = static_cast<uint32_t>((D + 1) / 2);
        const bool add_res = !save_block_here;
        VELLUM_GPU_LAUNCH(w_o_sconv_dec_mr1, engine_hip_kernels::k_engine_w_o_sconv_decode<1>, w_gx, 1, 1, 128, 1, 1, static_cast<const uint16_t*>(dl.w_o.dev_ptr), d_attn_out, d_hidden, static_cast<const float*>(dl.post_attn_conv.dev_ptr), static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.dec_spans.dev_ptr), static_cast<int32_t>(dec_spans.size()), static_cast<uint16_t*>(dev_kv_.sconv_pa_live.dev_ptr), static_cast<uint16_t*>(dev_kv_.sconv_pa_trace.dev_ptr), nv, ve.visit_idx, M, D, q_dim, add_res);
      } else if (M <= 4 && !dec_spans.empty() && pf_spans.empty() && (D & 7) == 0 && (q_dim & 7) == 0) {
        const uint32_t w_gx = static_cast<uint32_t>((D + 3) / 4);
        const bool add_res = !save_block_here;
        VELLUM_GPU_LAUNCH(w_o_sconv_dec_mr4, engine_hip_kernels::k_engine_w_o_sconv_decode<4>, w_gx, 1, 1, 128, 1, 1, static_cast<const uint16_t*>(dl.w_o.dev_ptr), d_attn_out, d_hidden, static_cast<const float*>(dl.post_attn_conv.dev_ptr), static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.dec_spans.dev_ptr), static_cast<int32_t>(dec_spans.size()), static_cast<uint16_t*>(dev_kv_.sconv_pa_live.dev_ptr), static_cast<uint16_t*>(dev_kv_.sconv_pa_trace.dev_ptr), nv, ve.visit_idx, M, D, q_dim, add_res);
      } else if (spans_128_ok) {
        const int32_t n_m_tiles_o = (M + 127) / 128;
        const int32_t n_n_tiles_o = (D + 127) / 128;
        const int32_t gn_cap_o = (n_n_tiles_o < 10) ? n_n_tiles_o : 10;
        const int32_t n_n_groups_o = (n_n_tiles_o + 9) / 10;
        VELLUM_GPU_LAUNCH(
            w_o_sconv_prefill,
            engine_hip_kernels::k_engine_w_o_sconv_prefill,
            static_cast<uint32_t>(n_m_tiles_o * gn_cap_o),
            static_cast<uint32_t>(n_n_groups_o), 1, 256, 1, 1,
            static_cast<const uint16_t*>(dl.w_o.dev_ptr),
            static_cast<const uint16_t*>(dev_scratch_.act_bf16.dev_ptr),
            d_hidden, d_o_proj,
            static_cast<const float*>(dl.post_attn_conv.dev_ptr),
            M, D, q_dim, !save_block_here);
        VELLUM_GPU_LAUNCH(
            w_o_sconv_boundary_f32,
            engine_hip_kernels::k_engine_w_o_sconv_boundary_f32,
            (D + 255) / 256, n_m_tiles_o, 1, 256, 1, 1,
            d_o_proj, d_hidden,
            static_cast<const float*>(dl.post_attn_conv.dev_ptr),
            static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.pf_spans.dev_ptr),
            static_cast<int32_t>(pf_spans.size()),
            static_cast<const uint16_t*>(dev_kv_.sconv_pa_live.dev_ptr),
            nv, ve.visit_idx, M, D, !save_block_here);
        VELLUM_GPU_LAUNCH(
            shortconv4_prefill_commit_f32,
            engine_hip_kernels::k_engine_shortconv4_prefill_commit_f32,
            (D + 255) / 256, pf_spans.size(), 1, 256, 1, 1,
            d_o_proj,
            static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.pf_spans.dev_ptr),
            static_cast<int32_t>(pf_spans.size()),
            static_cast<uint16_t*>(dev_kv_.sconv_pa_live.dev_ptr),
            nv, ve.visit_idx, D);
      } else {
        if (M >= 128 && D >= 128 && (D & 7) == 0 && (q_dim & 7) == 0 && fused_attn_bf16) {
          hip_gemm_moe::hip_kernels::FusedGemvSlabs6 sl_o{};
          sl_o.w[0] = static_cast<const uint16_t*>(dl.w_o.dev_ptr);
          sl_o.y[0] = d_o_proj;
          sl_o.n[0] = D;
          sl_o.off[0] = 0;
          sl_o.off[1] = (D + 127) / 128;
          const int32_t n_m_tiles_o = (M + 127) / 128;
          VELLUM_GPU_LAUNCH(
              bf16_wmma_gemm_128x128_fused6,
              hip_gemm_moe::hip_kernels::k_vellum_bf16_wmma_gemm_128x128_fused6,
              static_cast<uint32_t>(n_m_tiles_o * sl_o.off[1]), 1, 1, 256, 1, 1,
              sl_o, static_cast<const uint16_t*>(dev_scratch_.act_bf16.dev_ptr), M, q_dim, 1);
        } else {
          launch_bf16_linear_hip(
              static_cast<const uint16_t*>(dl.w_o.dev_ptr), d_attn_out, nullptr, d_o_proj, M, D, q_dim,
              fused_attn_bf16);
        }
        launch_sconv_hip(
            d_o_proj, d_hidden, static_cast<const float*>(dl.post_attn_conv.dev_ptr), nullptr, 0,
            dev_kv_.sconv_pa_live, dev_kv_.sconv_pa_trace, ve.visit_idx, D, /*add_to_out=*/!save_block_here);
      }

      // FFN input via BlockAttentionResidual + optional rank-64 MessageGate + RMSNorm.
      prof_end(PB_O_SCONV);
      prof_begin();
      const bool fused_ffn_bf16 = (M >= 33 && (D % 32) == 0 && (arch_.inter % 32) == 0);
      const bool router_bf16 = (M >= 64);
      const bool skip_ffn_f32 = (M >= 64 && (D % 32) == 0 && (arch_.inter % 32) == 0);
      const bool write_ffn_bf16 = (fused_ffn_bf16 || router_bf16);
      const bool can_fuse_ffn_ar =
          (dl.ffn_res_query.valid && n_blocks > 0 && n_blocks <= 7 && !has_msgs &&
           (D & 3) == 0 && D <= 3072);
      if (can_fuse_ffn_ar) {
        engine_hip_kernels::EnginePtrs8 fptrs{};
        for (int32_t b = 0; b < n_blocks; ++b) {
          fptrs.p[b] = static_cast<const float*>(dev_scratch_.attnres_blocks[static_cast<size_t>(b)].dev_ptr);
        }
        if (ar_bf16) {
          VELLUM_GPU_LAUNCH(
              attnres_rmsnorm_bf16,
              engine_hip_kernels::k_engine_attnres_rmsnorm_bf16,
              M, 1, 1, 256, 1, 1,
              fptrs, n_blocks, d_hidden,
              static_cast<const float*>(dl.ffn_res_query.dev_ptr),
              static_cast<const float*>(dl.ffn_norm.dev_ptr),
              skip_ffn_f32 ? static_cast<float*>(nullptr) : d_norm,
              write_ffn_bf16 ? static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr)
                             : static_cast<uint16_t*>(nullptr),
              M, D, arch_.rms_eps);
        } else {
          VELLUM_GPU_LAUNCH(
              attnres_rmsnorm_f32,
              engine_hip_kernels::k_engine_attnres_rmsnorm_f32,
              M, 1, 1, 256, 1, 1,
              fptrs, n_blocks, d_hidden,
              static_cast<const float*>(dl.ffn_res_query.dev_ptr),
              static_cast<const float*>(dl.ffn_norm.dev_ptr),
              skip_ffn_f32 ? static_cast<float*>(nullptr) : d_norm,
              write_ffn_bf16 ? static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr)
                             : static_cast<uint16_t*>(nullptr),
              M, D, arch_.rms_eps);
        }
      } else {
        const float* ffn_src = d_hidden;
        bool ffn_inv_ready = false;
        if (dl.ffn_res_query.valid && n_blocks > 0) {
          engine_hip_kernels::EnginePtrs8 fptrs{};
          for (int32_t b = 0; b < n_blocks; ++b) {
            fptrs.p[b] = static_cast<const float*>(dev_scratch_.attnres_blocks[static_cast<size_t>(b)].dev_ptr);
          }
          if (has_msgs && M <= 32 && n_blocks <= 7 && (D & 3) == 0 && D <= 3072) {
            VELLUM_GPU_LAUNCH(
                attnres_msggate_norms_f32,
                engine_hip_kernels::k_engine_attnres_msggate_norms_f32,
                M, 1, 1, 256, 1, 1,
                fptrs, n_blocks, d_hidden,
                static_cast<const float*>(dl.ffn_res_query.dev_ptr),
                d_msg_out + 3u * total_md,
                d_ar_out, static_cast<float*>(dev_scratch_.msggate_inv.dev_ptr),
                M, D, arch_.rms_eps);
            ffn_inv_ready = true;
          } else if ((D & 3) == 0 && D <= 3072) {
            if (ar_bf16) {
              if (M >= 512 && n_blocks >= 2 && (D & 7) == 0 && D <= 2304) {
                VELLUM_GPU_LAUNCH(
                    attnres_depth_mix_cur_bf16_lds_1,
                    engine_hip_kernels::k_engine_attnres_depth_mix_cur_bf16_lds<1>,
                    M, 1, 1, 256, 1, 1,
                    fptrs, n_blocks, d_hidden, static_cast<const float*>(dl.ffn_res_query.dev_ptr),
                    d_ar_out, M, D, arch_.rms_eps, false, static_cast<const int32_t*>(nullptr));
              } else {
                VELLUM_GPU_LAUNCH(
                    attnres_depth_mix_cur_bf16_1,
                    engine_hip_kernels::k_engine_attnres_depth_mix_cur_bf16<1>,
                    M, 1, 1, 256, 1, 1,
                    fptrs, n_blocks, d_hidden, static_cast<const float*>(dl.ffn_res_query.dev_ptr),
                    d_ar_out, M, D, arch_.rms_eps, false, static_cast<const int32_t*>(nullptr));
              }
            } else {
              VELLUM_GPU_LAUNCH(
                  attnres_depth_mix_cur_1,
                  engine_hip_kernels::k_engine_attnres_depth_mix_cur_f32<1>,
                  M, 1, 1, 256, 1, 1,
                  fptrs, n_blocks, d_hidden, static_cast<const float*>(dl.ffn_res_query.dev_ptr),
                  d_ar_out, M, D, arch_.rms_eps);
            }
          } else {
            VELLUM_GPU_LAUNCH(
                unit_rmsnorm_f32,
                engine_hip_kernels::k_engine_unit_rmsnorm_f32,
                M, 1, 1, 256, 1, 1,
                d_hidden, d_normed_cur, M, D, arch_.rms_eps);
            fptrs.p[n_blocks] = d_normed_cur;
            VELLUM_GPU_LAUNCH(
                attnres_depth_mix_1,
                engine_hip_kernels::k_engine_attnres_depth_mix_f32<1>,
                M, 1, 1, 256, 1, 1,
                fptrs, n_blocks + 1, static_cast<const float*>(dl.ffn_res_query.dev_ptr),
                d_ar_out, M, D);
          }
          ffn_src = d_ar_out;
        }
        if (has_msgs) {
          launch_message_gate_hip(
              ffn_src, d_msg_out + 3u * total_md,
              static_cast<const uint16_t*>(dl.loop_ffn_down.dev_ptr),
              static_cast<const uint16_t*>(dl.loop_ffn_forget.dev_ptr),
              static_cast<const uint16_t*>(dl.loop_ffn_gain.dev_ptr),
              d_ctrl_tmp, M, D, gate_rank, ffn_inv_ready);
          ffn_src = d_ctrl_tmp;
        }
        VELLUM_GPU_LAUNCH(
            rmsnorm_f32,
            hip_ops::k_rmsnorm_f32,
            M, 1, 1, 256, 1, 1,
            ffn_src, static_cast<const float*>(dl.ffn_norm.dev_ptr),
            skip_ffn_f32 ? static_cast<float*>(nullptr) : d_norm, M, D, arch_.rms_eps,
            write_ffn_bf16 ? static_cast<uint16_t*>(dev_scratch_.act_bf16.dev_ptr)
                           : static_cast<uint16_t*>(nullptr));
      }
      prof_end(PB_FFN_CTRL);
      prof_begin();
      const bool use_moe_wmma128 = (M >= 512 && (D % 32) == 0 && (arch_.inter % 32) == 0);
      const bool use_moe_wmma64 = (!use_moe_wmma128 && M >= 33 && (D % 32) == 0 && (arch_.inter % 32) == 0);
      const bool use_moe_wmma16 = false;
      const bool use_moe_bf16 = (use_moe_wmma128 || use_moe_wmma64) && fused_ffn_bf16;
      const int32_t moe_tile_rows =
          use_moe_wmma128 ? 128 : (use_moe_wmma64 ? 64 : (use_moe_wmma16 ? 16 : ((M <= 4) ? 4 : 8)));
      // Exact pigeonhole upper bound on non-empty tiles across n_experts:
      // at most 1 partial tail tile per expert + floor((M * top_k) / tile_rows) full tiles.
      const int32_t max_tickets = std::max(
          1, std::min(M * arch_.top_k, arch_.n_experts + (M * arch_.top_k) / moe_tile_rows));
      if (M == 1 && arch_.top_k == 8 && arch_.n_experts == 128 && !use_moe_bf16) {
        launch_bf16_linear_hip(
            static_cast<const uint16_t*>(dl.w_router.dev_ptr), d_norm, nullptr,
            static_cast<float*>(dev_scratch_.router_logits.dev_ptr), M, arch_.n_experts, D, router_bf16);
        VELLUM_GPU_LAUNCH(
            router_top8_tickets_m1,
            engine_hip_kernels::k_engine_router_top8_tickets_m1,
            1, 1, 1, 32, 1, 1,
            static_cast<const float*>(dev_scratch_.router_logits.dev_ptr),
            static_cast<const float*>(dl.router_bias.dev_ptr),
            static_cast<int32_t*>(dev_scratch_.topk_ids.dev_ptr),
            static_cast<float*>(dev_scratch_.topk_weights.dev_ptr),
            static_cast<int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
            static_cast<int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
            static_cast<hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
            static_cast<int32_t*>(dev_scratch_.num_tickets.dev_ptr),
            arch_.route_scale);
      } else {
        launch_bf16_linear_hip(
            static_cast<const uint16_t*>(dl.w_router.dev_ptr), d_norm, nullptr,
            static_cast<float*>(dev_scratch_.router_logits.dev_ptr), M, arch_.n_experts, D, router_bf16);
        VELLUM_GPU_LAUNCH(
            router_top8_sigmoid_bias,
            hip_gemm_moe::hip_kernels::k_vellum_router_top8_sigmoid_bias,
            (M + 3) / 4, 1, 1, 128, 1, 1,
            static_cast<const float*>(dev_scratch_.router_logits.dev_ptr),
            static_cast<const float*>(dl.router_bias.dev_ptr),
            static_cast<int32_t*>(dev_scratch_.topk_ids.dev_ptr),
            static_cast<float*>(dev_scratch_.topk_weights.dev_ptr),
            M, arch_.route_scale);
        constexpr int32_t kParBlocks = 40;
        const size_t par_blk_bytes = static_cast<size_t>(kParBlocks) * 128u * sizeof(int32_t);
        if (M >= 1024 && arch_.n_experts <= 128 &&
            dev_scratch_.moe_mid.bytes >= par_blk_bytes) {
          const int32_t total_slots = M * arch_.top_k;
          int32_t* d_blk_cnts = static_cast<int32_t*>(dev_scratch_.moe_mid.dev_ptr);
          int32_t* d_slot_to_bucket = use_moe_bf16
                                          ? static_cast<int32_t*>(dev_scratch_.slot_to_bucket.dev_ptr)
                                          : static_cast<int32_t*>(nullptr);
          VELLUM_GPU_LAUNCH(
              moe_hist_blocks,
              engine_hip_kernels::k_engine_moe_hist_blocks,
              static_cast<uint32_t>(kParBlocks), 1, 1, 256, 1, 1,
              static_cast<const int32_t*>(dev_scratch_.topk_ids.dev_ptr),
              total_slots, arch_.n_experts, d_blk_cnts);
          VELLUM_GPU_LAUNCH(
              moe_scan_tickets,
              engine_hip_kernels::k_engine_moe_scan_tickets,
              1, 1, 1, 128, 1, 1,
              d_blk_cnts, arch_.n_experts, moe_tile_rows, max_tickets,
              static_cast<int32_t*>(dev_scratch_.expert_offsets.dev_ptr),
              static_cast<hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
              static_cast<int32_t*>(dev_scratch_.num_tickets.dev_ptr));
          VELLUM_GPU_LAUNCH(
              moe_scatter_slots,
              engine_hip_kernels::k_engine_moe_scatter_slots,
              static_cast<uint32_t>(kParBlocks), 1, 1, 256, 1, 1,
              static_cast<const int32_t*>(dev_scratch_.topk_ids.dev_ptr),
              total_slots, arch_.n_experts, arch_.top_k, d_blk_cnts,
              static_cast<int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
              static_cast<int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
              d_slot_to_bucket);
        } else {
          VELLUM_GPU_LAUNCH(
              moe_build_tickets,
              engine_hip_kernels::k_engine_moe_build_tickets,
              1, 1, 1, 256, 1, 1,
              static_cast<const int32_t*>(dev_scratch_.topk_ids.dev_ptr),
              M, arch_.n_experts, arch_.top_k, moe_tile_rows, max_tickets,
              static_cast<int32_t*>(dev_scratch_.expert_offsets.dev_ptr),
              static_cast<int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
              static_cast<int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
              static_cast<hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
              static_cast<int32_t*>(dev_scratch_.num_tickets.dev_ptr),
              use_moe_bf16 ? static_cast<int32_t*>(dev_scratch_.slot_to_bucket.dev_ptr)
                           : static_cast<int32_t*>(nullptr));
        }
      }

      prof_end(PB_ROUTER_TKT);
      prof_begin();
      const bool use_moe_wmma = use_moe_wmma128 || use_moe_wmma64 || use_moe_wmma16;
      {
        const uint32_t w13_gx = static_cast<uint32_t>(
            use_moe_wmma ? ((arch_.inter + 63) / 64) : ((arch_.inter + 3) / 4));
        const uint32_t w13_gy = static_cast<uint32_t>(max_tickets);
        if (use_moe_bf16) {
          const uint16_t* d_norm_bf16 = static_cast<const uint16_t*>(dev_scratch_.act_bf16.dev_ptr);
          uint16_t* d_x_bucket_bf16 = static_cast<uint16_t*>(dev_scratch_.moe_slot_out.dev_ptr);
          uint16_t* d_mid_bf16 = static_cast<uint16_t*>(dev_scratch_.moe_mid.dev_ptr);
          VELLUM_GPU_LAUNCH(
              scatter_x_bf16,
              engine_hip_kernels::k_engine_scatter_x_bf16,
              (D + 2047) / 2048, M, 1, 256, 1, 1,
              d_norm_bf16,
              static_cast<const int32_t*>(dev_scratch_.slot_to_bucket.dev_ptr),
              d_x_bucket_bf16, M, D, arch_.top_k);
          if (use_moe_wmma128) {
            if (dl.gu_fmt == VellumQuantFormat::IQ2_S && M >= 512) {
              VELLUM_GPU_LAUNCH(
                  moe_w13_wmma128_hoist_iq2s,
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_wmma128_hoist_iq2s,
                  w13_gx, w13_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_x_bucket_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                  d_mid_bf16,
                  D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                  /*interleaved_gu=*/false);
              VELLUM_GPU_LAUNCH(
                  moe_w13_wmma128_pack64_iq2s,
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_wmma128_pack64_iq2s,
                  w13_gx, w13_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_x_bucket_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                  d_mid_bf16,
                  D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                  /*interleaved_gu=*/false);
            } else if (dl.gu_fmt == VellumQuantFormat::IQ3_S && M >= 512) {
              VELLUM_GPU_LAUNCH(
                  moe_w13_wmma128_hoist_iq3s,
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_wmma128_hoist_iq3s,
                  w13_gx, w13_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_x_bucket_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                  d_mid_bf16,
                  D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                  /*interleaved_gu=*/false);
              VELLUM_GPU_LAUNCH(
                  moe_w13_wmma128_pack64_iq3s,
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_wmma128_pack64_iq3s,
                  w13_gx, w13_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_x_bucket_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                  d_mid_bf16,
                  D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                  /*interleaved_gu=*/false);
            } else if (dl.gu_fmt == VellumQuantFormat::IQ2_S) {
              VELLUM_GPU_LAUNCH(
                  moe_w13_wmma128[1],
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_wmma128<
                      static_cast<uint32_t>(VellumQuantFormat::IQ2_S)>,
                  w13_gx, w13_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_x_bucket_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                  static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                  d_mid_bf16,
                  D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                  /*interleaved_gu=*/false);
            } else if (dl.gu_fmt == VellumQuantFormat::IQ3_S) {
              VELLUM_GPU_LAUNCH(
                  moe_w13_wmma128[0],
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_wmma128<
                      static_cast<uint32_t>(VellumQuantFormat::IQ3_S)>,
                  w13_gx, w13_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_x_bucket_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                  static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                  d_mid_bf16,
                  D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                  /*interleaved_gu=*/false);
            } else {
              VELLUM_GPU_LAUNCH(
                  moe_w13_wmma128[2],
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_wmma128<
                      static_cast<uint32_t>(VellumQuantFormat::MXFP4)>,
                  w13_gx, w13_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_x_bucket_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                  static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                  d_mid_bf16,
                  D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                  /*interleaved_gu=*/false);
            }
          } else {
            if (dl.gu_fmt == VellumQuantFormat::IQ2_S) {
              VELLUM_GPU_LAUNCH(
                  moe_w13_wmma64_bf16[1],
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_wmma64_bf16<
                      static_cast<uint32_t>(VellumQuantFormat::IQ2_S)>,
                  w13_gx, w13_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_x_bucket_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                  static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                  d_mid_bf16,
                  D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                  /*interleaved_gu=*/false);
            } else if (dl.gu_fmt == VellumQuantFormat::IQ3_S) {
              VELLUM_GPU_LAUNCH(
                  moe_w13_wmma64_bf16[0],
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_wmma64_bf16<
                      static_cast<uint32_t>(VellumQuantFormat::IQ3_S)>,
                  w13_gx, w13_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_x_bucket_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                  static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                  d_mid_bf16,
                  D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                  /*interleaved_gu=*/false);
            } else {
              VELLUM_GPU_LAUNCH(
                  moe_w13_wmma64_bf16[2],
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_wmma64_bf16<
                      static_cast<uint32_t>(VellumQuantFormat::MXFP4)>,
                  w13_gx, w13_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_x_bucket_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                  static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                  d_mid_bf16,
                  D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                  /*interleaved_gu=*/false);
            }
          }
        } else if (use_moe_wmma64) {
          if (dl.gu_fmt == VellumQuantFormat::IQ2_S) {
            VELLUM_GPU_LAUNCH(
                moe_w13_wmma64[1],
                hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_wmma64<
                    static_cast<uint32_t>(VellumQuantFormat::IQ2_S)>,
                w13_gx, w13_gy, 1, 256, 1, 1,
                static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_norm,
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_mid.dev_ptr),
                D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                /*interleaved_gu=*/false);
          } else if (dl.gu_fmt == VellumQuantFormat::IQ3_S) {
            VELLUM_GPU_LAUNCH(
                moe_w13_wmma64[0],
                hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_wmma64<
                    static_cast<uint32_t>(VellumQuantFormat::IQ3_S)>,
                w13_gx, w13_gy, 1, 256, 1, 1,
                static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_norm,
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_mid.dev_ptr),
                D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                /*interleaved_gu=*/false);
          } else {
            VELLUM_GPU_LAUNCH(
                moe_w13_wmma64[2],
                hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_wmma64<
                    static_cast<uint32_t>(VellumQuantFormat::MXFP4)>,
                w13_gx, w13_gy, 1, 256, 1, 1,
                static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_norm,
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_mid.dev_ptr),
                D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                /*interleaved_gu=*/false);
          }
        } else if (use_moe_wmma16) {
          if (dl.gu_fmt == VellumQuantFormat::IQ2_S) {
            VELLUM_GPU_LAUNCH(
                moe_w13_wmma16[1],
                hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_wmma<
                    static_cast<uint32_t>(VellumQuantFormat::IQ2_S)>,
                w13_gx, w13_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_norm,
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_mid.dev_ptr),
                D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                /*interleaved_gu=*/false);
          } else if (dl.gu_fmt == VellumQuantFormat::IQ3_S) {
            VELLUM_GPU_LAUNCH(
                moe_w13_wmma16[0],
                hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_wmma<
                    static_cast<uint32_t>(VellumQuantFormat::IQ3_S)>,
                w13_gx, w13_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_norm,
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_mid.dev_ptr),
                D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                /*interleaved_gu=*/false);
          } else {
            VELLUM_GPU_LAUNCH(
                moe_w13_wmma16[2],
                hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_wmma<
                    static_cast<uint32_t>(VellumQuantFormat::MXFP4)>,
                w13_gx, w13_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_norm,
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_mid.dev_ptr),
                D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                /*interleaved_gu=*/false);
          }
        } else if (M == 1) {
          if (dl.gu_fmt == VellumQuantFormat::IQ2_S) {
            VELLUM_GPU_LAUNCH(
                moe_w13_fast_c1[1],
                VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_fast_mc,
                    static_cast<uint32_t>(VellumQuantFormat::IQ2_S), 1),
                w13_gx, w13_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_norm,
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_mid.dev_ptr),
                D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                /*interleaved_gu=*/false);
          } else if (dl.gu_fmt == VellumQuantFormat::IQ3_S) {
            VELLUM_GPU_LAUNCH(
                moe_w13_fast_c1[0],
                VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_fast_mc,
                    static_cast<uint32_t>(VellumQuantFormat::IQ3_S), 1),
                w13_gx, w13_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_norm,
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_mid.dev_ptr),
                D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                /*interleaved_gu=*/false);
          } else {
            VELLUM_GPU_LAUNCH(
                moe_w13_fast_c1[2],
                VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_fast_mc,
                    static_cast<uint32_t>(VellumQuantFormat::MXFP4), 1),
                w13_gx, w13_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_norm,
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_mid.dev_ptr),
                D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                /*interleaved_gu=*/false);
          }
        } else if (M <= 4) {
          if (dl.gu_fmt == VellumQuantFormat::IQ2_S) {
            VELLUM_GPU_LAUNCH(
                moe_w13_fast_c4[1],
                VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_fast_mc,
                    static_cast<uint32_t>(VellumQuantFormat::IQ2_S), 4),
                w13_gx, w13_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_norm,
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_mid.dev_ptr),
                D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                /*interleaved_gu=*/false);
          } else if (dl.gu_fmt == VellumQuantFormat::IQ3_S) {
            VELLUM_GPU_LAUNCH(
                moe_w13_fast_c4[0],
                VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_fast_mc,
                    static_cast<uint32_t>(VellumQuantFormat::IQ3_S), 4),
                w13_gx, w13_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_norm,
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_mid.dev_ptr),
                D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                /*interleaved_gu=*/false);
          } else {
            VELLUM_GPU_LAUNCH(
                moe_w13_fast_c4[2],
                VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_fast_mc,
                    static_cast<uint32_t>(VellumQuantFormat::MXFP4), 4),
                w13_gx, w13_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_norm,
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_mid.dev_ptr),
                D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
                /*interleaved_gu=*/false);
          }
        } else if (dl.gu_fmt == VellumQuantFormat::IQ2_S) {
          VELLUM_GPU_LAUNCH(
              moe_w13_fast_c8[1],
              VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_fast_mc,
                  static_cast<uint32_t>(VellumQuantFormat::IQ2_S), 8),
              w13_gx, w13_gy, 1, 128, 1, 1,
              static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_norm,
              static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
              static_cast<const int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
              static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
              static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
              static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
              static_cast<float*>(dev_scratch_.moe_mid.dev_ptr),
              D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
              /*interleaved_gu=*/false);
        } else if (dl.gu_fmt == VellumQuantFormat::IQ3_S) {
          VELLUM_GPU_LAUNCH(
              moe_w13_fast_c8[0],
              VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_fast_mc,
                  static_cast<uint32_t>(VellumQuantFormat::IQ3_S), 8),
              w13_gx, w13_gy, 1, 128, 1, 1,
              static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_norm,
              static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
              static_cast<const int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
              static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
              static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
              static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
              static_cast<float*>(dev_scratch_.moe_mid.dev_ptr),
              D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
              /*interleaved_gu=*/false);
        } else {
          VELLUM_GPU_LAUNCH(
              moe_w13_fast_c8[2],
              VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w13_situ_fast_mc,
                  static_cast<uint32_t>(VellumQuantFormat::MXFP4), 8),
              w13_gx, w13_gy, 1, 128, 1, 1,
              static_cast<const uint8_t*>(dl.gu_exps.dev_ptr), dl.gu_expert_stride, d_norm,
              static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
              static_cast<const int32_t*>(dev_scratch_.bucket_tok.dev_ptr),
              static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
              static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
              static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
              static_cast<float*>(dev_scratch_.moe_mid.dev_ptr),
              D, arch_.inter, hip_gemm_moe::kDefaultSituBeta, hip_gemm_moe::kDefaultSituLinearBeta,
              /*interleaved_gu=*/false);
        }
      }
      prof_end(PB_MOE_W13);
      prof_begin();
      {
        const uint32_t w2_gx = static_cast<uint32_t>(
            (use_moe_wmma128 || use_moe_wmma64)
                ? ((D + 127) / 128)
                : (use_moe_wmma ? ((D + 63) / 64)
                                : ((M == 1) ? ((D + 7) / 8)
                                            : ((M <= 4) ? ((D + 15) / 16) : ((D + 7) / 8)))));
        const uint32_t w2_gy = static_cast<uint32_t>(max_tickets);
        if (use_moe_bf16) {
          const uint16_t* d_mid_bf16 = static_cast<const uint16_t*>(dev_scratch_.moe_mid.dev_ptr);
          uint16_t* d_slot_out_bf16 = static_cast<uint16_t*>(dev_scratch_.moe_slot_out.dev_ptr);
          if (use_moe_wmma128) {
            if (dl.dn_fmt == VellumQuantFormat::IQ2_S && M >= 512) {
              VELLUM_GPU_LAUNCH(
                  moe_w2_wmma128_hoist_iq2s,
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_wmma128x128_hoist_iq2s,
                  w2_gx, w2_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                  d_mid_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                  static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                  d_slot_out_bf16,
                  D, arch_.inter, arch_.stored_down_inter);
              VELLUM_GPU_LAUNCH(
                  moe_w2_wmma128_pack64_iq2s,
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_wmma128x128_pack64_iq2s,
                  w2_gx, w2_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                  d_mid_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                  static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                  d_slot_out_bf16,
                  D, arch_.inter, arch_.stored_down_inter);
            } else if (dl.dn_fmt == VellumQuantFormat::IQ3_S && M >= 512) {
              VELLUM_GPU_LAUNCH(
                  moe_w2_wmma128_hoist_iq3s,
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_wmma128x128_hoist_iq3s,
                  w2_gx, w2_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                  d_mid_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                  static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                  d_slot_out_bf16,
                  D, arch_.inter, arch_.stored_down_inter);
              VELLUM_GPU_LAUNCH(
                  moe_w2_wmma128_pack64_iq3s,
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_wmma128x128_pack64_iq3s,
                  w2_gx, w2_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                  d_mid_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                  static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                  d_slot_out_bf16,
                  D, arch_.inter, arch_.stored_down_inter);
            } else if (dl.dn_fmt == VellumQuantFormat::IQ2_S) {
              VELLUM_GPU_LAUNCH(
                  moe_w2_wmma128[1],
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_wmma128x128<
                      static_cast<uint32_t>(VellumQuantFormat::IQ2_S)>,
                  w2_gx, w2_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                  d_mid_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                  static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                  static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                  d_slot_out_bf16,
                  D, arch_.inter, arch_.stored_down_inter);
            } else if (dl.dn_fmt == VellumQuantFormat::IQ3_S) {
              VELLUM_GPU_LAUNCH(
                  moe_w2_wmma128[0],
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_wmma128x128<
                      static_cast<uint32_t>(VellumQuantFormat::IQ3_S)>,
                  w2_gx, w2_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                  d_mid_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                  static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                  static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                  d_slot_out_bf16,
                  D, arch_.inter, arch_.stored_down_inter);
            } else {
              VELLUM_GPU_LAUNCH(
                  moe_w2_wmma128[2],
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_wmma128x128<
                      static_cast<uint32_t>(VellumQuantFormat::MXFP4)>,
                  w2_gx, w2_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                  d_mid_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                  static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                  static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                  d_slot_out_bf16,
                  D, arch_.inter, arch_.stored_down_inter);
            }
          } else {
            if (dl.dn_fmt == VellumQuantFormat::IQ2_S) {
              VELLUM_GPU_LAUNCH(
                  moe_w2_wmma64_bf16[1],
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_wmma64x128_bf16<
                      static_cast<uint32_t>(VellumQuantFormat::IQ2_S)>,
                  w2_gx, w2_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                  d_mid_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                  static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                  static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                  d_slot_out_bf16,
                  D, arch_.inter, arch_.stored_down_inter);
            } else if (dl.dn_fmt == VellumQuantFormat::IQ3_S) {
              VELLUM_GPU_LAUNCH(
                  moe_w2_wmma64_bf16[0],
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_wmma64x128_bf16<
                      static_cast<uint32_t>(VellumQuantFormat::IQ3_S)>,
                  w2_gx, w2_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                  d_mid_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                  static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                  static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                  d_slot_out_bf16,
                  D, arch_.inter, arch_.stored_down_inter);
            } else {
              VELLUM_GPU_LAUNCH(
                  moe_w2_wmma64_bf16[2],
                  hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_wmma64x128_bf16<
                      static_cast<uint32_t>(VellumQuantFormat::MXFP4)>,
                  w2_gx, w2_gy, 1, 256, 1, 1,
                  static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                  d_mid_bf16,
                  static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                  static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                  static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                  static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                  d_slot_out_bf16,
                  D, arch_.inter, arch_.stored_down_inter);
            }
          }
        } else if (use_moe_wmma64) {
          if (dl.dn_fmt == VellumQuantFormat::IQ2_S) {
            VELLUM_GPU_LAUNCH(
                moe_w2_wmma64[1],
                hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_wmma64x128<
                    static_cast<uint32_t>(VellumQuantFormat::IQ2_S)>,
                w2_gx, w2_gy, 1, 256, 1, 1,
                static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                static_cast<const float*>(dev_scratch_.moe_mid.dev_ptr),
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr),
                D, arch_.inter, arch_.stored_down_inter);
          } else if (dl.dn_fmt == VellumQuantFormat::IQ3_S) {
            VELLUM_GPU_LAUNCH(
                moe_w2_wmma64[0],
                hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_wmma64x128<
                    static_cast<uint32_t>(VellumQuantFormat::IQ3_S)>,
                w2_gx, w2_gy, 1, 256, 1, 1,
                static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                static_cast<const float*>(dev_scratch_.moe_mid.dev_ptr),
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr),
                D, arch_.inter, arch_.stored_down_inter);
          } else {
            VELLUM_GPU_LAUNCH(
                moe_w2_wmma64[2],
                hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_wmma64x128<
                    static_cast<uint32_t>(VellumQuantFormat::MXFP4)>,
                w2_gx, w2_gy, 1, 256, 1, 1,
                static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                static_cast<const float*>(dev_scratch_.moe_mid.dev_ptr),
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr),
                D, arch_.inter, arch_.stored_down_inter);
          }
        } else if (use_moe_wmma16) {
          if (dl.dn_fmt == VellumQuantFormat::IQ2_S) {
            VELLUM_GPU_LAUNCH(
                moe_w2_wmma16[1],
                hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_wmma<
                    static_cast<uint32_t>(VellumQuantFormat::IQ2_S)>,
                w2_gx, w2_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                static_cast<const float*>(dev_scratch_.moe_mid.dev_ptr),
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr),
                D, arch_.inter, arch_.stored_down_inter);
          } else if (dl.dn_fmt == VellumQuantFormat::IQ3_S) {
            VELLUM_GPU_LAUNCH(
                moe_w2_wmma16[0],
                hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_wmma<
                    static_cast<uint32_t>(VellumQuantFormat::IQ3_S)>,
                w2_gx, w2_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                static_cast<const float*>(dev_scratch_.moe_mid.dev_ptr),
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr),
                D, arch_.inter, arch_.stored_down_inter);
          } else {
            VELLUM_GPU_LAUNCH(
                moe_w2_wmma16[2],
                hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_wmma<
                    static_cast<uint32_t>(VellumQuantFormat::MXFP4)>,
                w2_gx, w2_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                static_cast<const float*>(dev_scratch_.moe_mid.dev_ptr),
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr),
                D, arch_.inter, arch_.stored_down_inter);
          }
        } else if (M == 1) {
          if (dl.dn_fmt == VellumQuantFormat::IQ2_S) {
            VELLUM_GPU_LAUNCH(
                moe_w2_fast_c1[1],
                VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_fast_mc,
                    static_cast<uint32_t>(VellumQuantFormat::IQ2_S), 1),
                w2_gx, w2_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                static_cast<const float*>(dev_scratch_.moe_mid.dev_ptr),
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr),
                D, arch_.inter, arch_.stored_down_inter);
          } else if (dl.dn_fmt == VellumQuantFormat::IQ3_S) {
            VELLUM_GPU_LAUNCH(
                moe_w2_fast_c1[0],
                VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_fast_mc,
                    static_cast<uint32_t>(VellumQuantFormat::IQ3_S), 1),
                w2_gx, w2_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                static_cast<const float*>(dev_scratch_.moe_mid.dev_ptr),
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr),
                D, arch_.inter, arch_.stored_down_inter);
          } else {
            VELLUM_GPU_LAUNCH(
                moe_w2_fast_c1[2],
                VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_fast_mc,
                    static_cast<uint32_t>(VellumQuantFormat::MXFP4), 1),
                w2_gx, w2_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                static_cast<const float*>(dev_scratch_.moe_mid.dev_ptr),
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr),
                D, arch_.inter, arch_.stored_down_inter);
          }
        } else if (M <= 4) {
          if (dl.dn_fmt == VellumQuantFormat::IQ2_S) {
            VELLUM_GPU_LAUNCH(
                moe_w2_fast_c4[1],
                VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_fast_mc,
                    static_cast<uint32_t>(VellumQuantFormat::IQ2_S), 4),
                w2_gx, w2_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                static_cast<const float*>(dev_scratch_.moe_mid.dev_ptr),
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr),
                D, arch_.inter, arch_.stored_down_inter);
          } else if (dl.dn_fmt == VellumQuantFormat::IQ3_S) {
            VELLUM_GPU_LAUNCH(
                moe_w2_fast_c4[0],
                VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_fast_mc,
                    static_cast<uint32_t>(VellumQuantFormat::IQ3_S), 4),
                w2_gx, w2_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                static_cast<const float*>(dev_scratch_.moe_mid.dev_ptr),
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr),
                D, arch_.inter, arch_.stored_down_inter);
          } else {
            VELLUM_GPU_LAUNCH(
                moe_w2_fast_c4[2],
                VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_fast_mc,
                    static_cast<uint32_t>(VellumQuantFormat::MXFP4), 4),
                w2_gx, w2_gy, 1, 128, 1, 1,
                static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
                static_cast<const float*>(dev_scratch_.moe_mid.dev_ptr),
                static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
                static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
                static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
                static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
                static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr),
                D, arch_.inter, arch_.stored_down_inter);
          }
        } else if (dl.dn_fmt == VellumQuantFormat::IQ2_S) {
          VELLUM_GPU_LAUNCH(
              moe_w2_fast_c8[1],
              VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_fast_mc,
                  static_cast<uint32_t>(VellumQuantFormat::IQ2_S), 8),
              w2_gx, w2_gy, 1, 128, 1, 1,
              static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
              static_cast<const float*>(dev_scratch_.moe_mid.dev_ptr),
              static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
              static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
              static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
              static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
              static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr),
              D, arch_.inter, arch_.stored_down_inter);
        } else if (dl.dn_fmt == VellumQuantFormat::IQ3_S) {
          VELLUM_GPU_LAUNCH(
              moe_w2_fast_c8[0],
              VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_fast_mc,
                  static_cast<uint32_t>(VellumQuantFormat::IQ3_S), 8),
              w2_gx, w2_gy, 1, 128, 1, 1,
              static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
              static_cast<const float*>(dev_scratch_.moe_mid.dev_ptr),
              static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
              static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
              static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
              static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
              static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr),
              D, arch_.inter, arch_.stored_down_inter);
        } else {
          VELLUM_GPU_LAUNCH(
              moe_w2_fast_c8[2],
              VELLUM_HIP_K2(hip_gemm_moe::hip_kernels::k_vellum_moe_grouped_w2_fast_mc,
                  static_cast<uint32_t>(VellumQuantFormat::MXFP4), 8),
              w2_gx, w2_gy, 1, 128, 1, 1,
              static_cast<const uint8_t*>(dl.dn_exps.dev_ptr), dl.dn_expert_stride,
              static_cast<const float*>(dev_scratch_.moe_mid.dev_ptr),
              static_cast<const hip_gemm_moe::ExpertTileTicket*>(dev_scratch_.tickets.dev_ptr),
              static_cast<const int32_t*>(dev_scratch_.bucket_slot.dev_ptr),
              static_cast<const uint64_t*>(dev_iq2s_cb_.dev_ptr),
              static_cast<const uint32_t*>(dev_iq3s_cb_.dev_ptr),
              static_cast<float*>(dev_scratch_.moe_slot_out.dev_ptr),
              D, arch_.inter, arch_.stored_down_inter);
        }
      }
      prof_end(PB_MOE_W2);
      prof_begin();
      if (!dec_spans.empty() && pf_spans.empty() && max_dec_rows <= 4 && !use_moe_bf16) {
        VELLUM_GPU_LAUNCH(
            moe_red_sconv_dec_f32,
            engine_hip_kernels::k_engine_moe_reduce_sconv_decode<false>,
            (D + 255) / 256, dec_spans.size(), 1, 256, 1, 1,
            dev_scratch_.moe_slot_out.dev_ptr,
            static_cast<const float*>(dev_scratch_.topk_weights.dev_ptr),
            d_hidden,
            static_cast<const float*>(dl.post_ffn_conv.dev_ptr),
            static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.dec_spans.dev_ptr),
            static_cast<int32_t>(dec_spans.size()),
            static_cast<uint16_t*>(dev_kv_.sconv_pf_live.dev_ptr),
            static_cast<uint16_t*>(dev_kv_.sconv_pf_trace.dev_ptr),
            nv, ve.visit_idx, D, arch_.top_k);
      } else if (!pf_spans.empty() && dec_spans.empty() && M >= 512 && (D & 3) == 0) {
        int32_t max_pf_rows = 0;
        for (const auto& sp : pf_spans) max_pf_rows = std::max(max_pf_rows, sp.n_rows);
        const int32_t rows_per_wg = (max_pf_rows <= 512) ? 16 : 64;
        if (use_moe_bf16) {
          if ((D & 7) == 0) {
            VELLUM_GPU_LAUNCH(
                moe_red_sconv_pf_u4_bf16,
                engine_hip_kernels::k_engine_moe_reduce_sconv_prefill_u4_bf16,
                ((D >> 3) + 95) / 96, (max_pf_rows + rows_per_wg - 1) / rows_per_wg, pf_spans.size(), 96, 1, 1,
                dev_scratch_.moe_slot_out.dev_ptr,
                static_cast<const float*>(dev_scratch_.topk_weights.dev_ptr),
                d_hidden,
                static_cast<const float*>(dl.post_ffn_conv.dev_ptr),
                static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.pf_spans.dev_ptr),
                static_cast<int32_t>(pf_spans.size()),
                static_cast<const uint16_t*>(dev_kv_.sconv_pf_live.dev_ptr),
                nv, ve.visit_idx, D, arch_.top_k, rows_per_wg);
          } else {
            VELLUM_GPU_LAUNCH(
                moe_red_sconv_pf_bf16,
                engine_hip_kernels::k_engine_moe_reduce_sconv_prefill<true>,
                ((D >> 2) + 255) / 256, (max_pf_rows + rows_per_wg - 1) / rows_per_wg, pf_spans.size(), 256, 1, 1,
                dev_scratch_.moe_slot_out.dev_ptr,
                static_cast<const float*>(dev_scratch_.topk_weights.dev_ptr),
                d_hidden,
                static_cast<const float*>(dl.post_ffn_conv.dev_ptr),
                static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.pf_spans.dev_ptr),
                static_cast<int32_t>(pf_spans.size()),
                static_cast<const uint16_t*>(dev_kv_.sconv_pf_live.dev_ptr),
                nv, ve.visit_idx, D, arch_.top_k, rows_per_wg);
          }
          VELLUM_GPU_LAUNCH(
              moe_red_sconv_commit_bf16,
              engine_hip_kernels::k_engine_moe_reduce_sconv_commit<true>,
              (D + 255) / 256, pf_spans.size(), 1, 256, 1, 1,
              dev_scratch_.moe_slot_out.dev_ptr,
              static_cast<const float*>(dev_scratch_.topk_weights.dev_ptr),
              static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.pf_spans.dev_ptr),
              static_cast<int32_t>(pf_spans.size()),
              static_cast<uint16_t*>(dev_kv_.sconv_pf_live.dev_ptr),
              nv, ve.visit_idx, D, arch_.top_k);
        } else {
          VELLUM_GPU_LAUNCH(
              moe_red_sconv_pf_f32,
              engine_hip_kernels::k_engine_moe_reduce_sconv_prefill<false>,
              ((D >> 2) + 255) / 256, (max_pf_rows + rows_per_wg - 1) / rows_per_wg, pf_spans.size(), 256, 1, 1,
              dev_scratch_.moe_slot_out.dev_ptr,
              static_cast<const float*>(dev_scratch_.topk_weights.dev_ptr),
              d_hidden,
              static_cast<const float*>(dl.post_ffn_conv.dev_ptr),
              static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.pf_spans.dev_ptr),
              static_cast<int32_t>(pf_spans.size()),
              static_cast<const uint16_t*>(dev_kv_.sconv_pf_live.dev_ptr),
              nv, ve.visit_idx, D, arch_.top_k, rows_per_wg);
          VELLUM_GPU_LAUNCH(
              moe_red_sconv_commit_f32,
              engine_hip_kernels::k_engine_moe_reduce_sconv_commit<false>,
              (D + 255) / 256, pf_spans.size(), 1, 256, 1, 1,
              dev_scratch_.moe_slot_out.dev_ptr,
              static_cast<const float*>(dev_scratch_.topk_weights.dev_ptr),
              static_cast<const hip_ops::ShortConvSpanDesc*>(dev_scratch_.pf_spans.dev_ptr),
              static_cast<int32_t>(pf_spans.size()),
              static_cast<uint16_t*>(dev_kv_.sconv_pf_live.dev_ptr),
              nv, ve.visit_idx, D, arch_.top_k);
        }
      } else {
        if (use_moe_bf16) {
          const uint32_t mred_bx = static_cast<uint32_t>(((D & 7) == 0) ? (((D >> 3) + 255) / 256)
                                                                        : ((D + 255) / 256));
          VELLUM_GPU_LAUNCH(
              moe_weighted_reduce_bf16,
              hip_gemm_moe::hip_kernels::k_vellum_moe_weighted_reduce_bf16,
              mred_bx, M, 1, 256, 1, 1,
              static_cast<const uint16_t*>(dev_scratch_.moe_slot_out.dev_ptr),
              static_cast<const float*>(dev_scratch_.topk_weights.dev_ptr),
              d_moe_out, M, D, arch_.top_k);
        } else {
          const uint32_t mred_bx = static_cast<uint32_t>(((D & 3) == 0) ? (((D >> 2) + 255) / 256)
                                                                        : ((D + 255) / 256));
          VELLUM_GPU_LAUNCH(
              moe_weighted_reduce,
              hip_gemm_moe::hip_kernels::k_vellum_moe_weighted_reduce,
              mred_bx, M, 1, 256, 1, 1,
              static_cast<const float*>(dev_scratch_.moe_slot_out.dev_ptr),
              static_cast<const float*>(dev_scratch_.topk_weights.dev_ptr),
              d_moe_out, M, D, arch_.top_k);
        }

        // Post-FFN ShortConv4 fused directly into residual d_hidden (eliminates d_post_conv roundtrip!).
        launch_sconv_hip(
            d_moe_out, d_hidden, static_cast<const float*>(dl.post_ffn_conv.dev_ptr), nullptr, 0,
            dev_kv_.sconv_pf_live, dev_kv_.sconv_pf_trace, ve.visit_idx, D, /*add_to_out=*/true);
      }
      if (capture_taps) {
        const int32_t v1 = ve.visit_idx + 1;
        for (int32_t t = 0; t < kVellumDSparkTapCount; ++t) {
          if (v1 == dspark_arch_.tap_visits[static_cast<size_t>(t)]) {
            emit_copy_f32(
                d_hidden,
                static_cast<float*>(dev_scratch_.ds_taps[static_cast<size_t>(t)].dev_ptr),
                total_md);
          }
        }
      }
      prof_end(PB_MOE_RED);
    }

    // 2b. Zero-host-sync DSpark 4-tap fusion -> per-slot f_rnn + 3-layer K_ctx/V_ctx scatter!
    if (capture_taps) {
      const float* tap0 = static_cast<const float*>(dev_scratch_.ds_taps[0].dev_ptr);
      const float* tap1 = static_cast<const float*>(dev_scratch_.ds_taps[1].dev_ptr);
      const float* tap2 = static_cast<const float*>(dev_scratch_.ds_taps[2].dev_ptr);
      const float* tap3 = static_cast<const float*>(dev_scratch_.ds_taps[3].dev_ptr);
      const auto& fw_mat = dev_dspark_.fuse_w;
      const int32_t* d_row_sp = static_cast<const int32_t*>(dev_scratch_.row_meta.dev_ptr);

      VELLUM_GPU_LAUNCH(
          dspark_fuse_taps_scatter_frnn_bf16,
          hip_dspark::hip_kernels::k_dspark_fuse_taps_scatter_frnn_bf16,
          M, 1, 1, 256, 1, 1,
          tap0, tap1, tap2, tap3,
          fw_mat[3][0], fw_mat[3][1], fw_mat[3][2], fw_mat[3][3],
          dev_dspark_.dspark_norm.valid
              ? static_cast<const float*>(dev_dspark_.dspark_norm.dev_ptr)
              : static_cast<const float*>(nullptr),
          static_cast<uint16_t* const*>(dev_kv_.ds_frnn_ptrs.dev_ptr),
          d_row_sp, M, D, dev_kv_.ds_frnn_ring_cap, arch_.rms_eps);

      auto* d_ctx_fused = static_cast<float*>(dev_scratch_.ds_ctx_fused.dev_ptr);
      auto* d_ctx_kv = static_cast<float*>(dev_scratch_.ds_ctx_kv.dev_ptr);
      const int32_t ds_KV = dspark_arch_.n_kv_heads;
      const int32_t ds_hd = dspark_arch_.head_dim;
      const int32_t ds_kv_dim = ds_KV * ds_hd;
      for (int32_t l = 0; l < hip_dspark::kDSparkLayers; ++l) {
        const auto& dsl = dev_dspark_.layers[static_cast<size_t>(l)];
        VELLUM_GPU_LAUNCH(
            dspark_fuse_taps_rmsnorm_f32,
            hip_dspark::hip_kernels::k_dspark_fuse_taps_rmsnorm_f32,
            M, 1, 1, 256, 1, 1,
            tap0, tap1, tap2, tap3,
            fw_mat[l][0], fw_mat[l][1], fw_mat[l][2], fw_mat[l][3],
            dsl.dflare_norm.valid
                ? static_cast<const float*>(dsl.dflare_norm.dev_ptr)
                : static_cast<const float*>(nullptr),
            d_ctx_fused, M, D, arch_.rms_eps);
        launch_bf16_linear_hip(
            static_cast<const uint16_t*>(dsl.w_kv_ctx.dev_ptr),
            d_ctx_fused, nullptr, d_ctx_kv, M, 2 * ds_kv_dim, D, false);
        const int32_t ring_cap_l =
            dsl.is_swa ? dev_kv_.ds_swa_ring_cap : dev_kv_.ds_full_ring_cap;
        VELLUM_GPU_LAUNCH(
            dspark_ctx_kv_norm_rope_scatter_bf16,
            hip_dspark::hip_kernels::k_dspark_ctx_kv_norm_rope_scatter_bf16,
            2 * ds_KV, M, 1, 128, 1, 1,
            d_ctx_kv,
            dsl.k_ctx_norm.valid
                ? static_cast<const float*>(dsl.k_ctx_norm.dev_ptr)
                : static_cast<const float*>(nullptr),
            static_cast<uint16_t* const*>(dev_kv_.ds_k_ptrs[static_cast<size_t>(l)].dev_ptr),
            static_cast<uint16_t* const*>(dev_kv_.ds_v_ptrs[static_cast<size_t>(l)].dev_ptr),
            d_row_sp, M, ds_KV, ds_hd, ring_cap_l, dev_dspark_.rope_dim,
            arch_.rms_eps, dspark_arch_.rope_theta);
      }
    }

    // 3. Final BlockAttentionResidual depth mix + Final RMSNorm + want_logits-only softcap unembed!
    prof_begin();
    if (logit_rows > 0) {
      const float* final_in = d_hidden;
      if (dev_model_.output_res_query.valid && n_blocks > 0) {
        engine_hip_kernels::EnginePtrs8 optrs{};
        for (int32_t b = 0; b < n_blocks; ++b) {
          optrs.p[b] = static_cast<const float*>(dev_scratch_.attnres_blocks[static_cast<size_t>(b)].dev_ptr);
        }
        if ((D & 3) == 0 && D <= 3072) {
          if (ar_bf16) {
            VELLUM_GPU_LAUNCH(
                attnres_depth_mix_cur_bf16_1,
                engine_hip_kernels::k_engine_attnres_depth_mix_cur_bf16<1>,
                logit_rows, 1, 1, 256, 1, 1,
                optrs, n_blocks, d_hidden,
                static_cast<const float*>(dev_model_.output_res_query.dev_ptr),
                d_ar_out, M, D, arch_.rms_eps, false,
                static_cast<const int32_t*>(dev_scratch_.want_rows.dev_ptr));
          } else {
            VELLUM_GPU_LAUNCH(
                attnres_depth_mix_cur_1,
                engine_hip_kernels::k_engine_attnres_depth_mix_cur_f32<1>,
                M, 1, 1, 256, 1, 1,
                optrs, n_blocks, d_hidden,
                static_cast<const float*>(dev_model_.output_res_query.dev_ptr),
                d_ar_out, M, D, arch_.rms_eps);
          }
        } else {
          VELLUM_GPU_LAUNCH(
              unit_rmsnorm_f32,
              engine_hip_kernels::k_engine_unit_rmsnorm_f32,
              M, 1, 1, 256, 1, 1,
              d_hidden, d_normed_cur, M, D, arch_.rms_eps);
          optrs.p[n_blocks] = d_normed_cur;
          VELLUM_GPU_LAUNCH(
              attnres_depth_mix_1,
              engine_hip_kernels::k_engine_attnres_depth_mix_f32<1>,
              M, 1, 1, 256, 1, 1,
              optrs, n_blocks + 1, static_cast<const float*>(dev_model_.output_res_query.dev_ptr),
              d_ar_out, M, D);
        }
        final_in = d_ar_out;
      }
      VELLUM_GPU_LAUNCH(
          final_rmsnorm_gather_f32,
          hip_ops::k_final_rmsnorm_gather_f32,
          logit_rows, 1, 1, 256, 1, 1,
          final_in, static_cast<const int32_t*>(dev_scratch_.want_rows.dev_ptr),
          static_cast<const float*>(dev_model_.output_norm.dev_ptr),
          static_cast<float*>(dev_scratch_.final_norm.dev_ptr),
          logit_rows, D, arch_.rms_eps);
      if (dev_model_.output_fmt == VellumQuantFormat::Q8_0) {
        const uint32_t ugx = static_cast<uint32_t>((arch_.vocab_size + 3) / 4);
        const uint32_t wgx = static_cast<uint32_t>((arch_.vocab_size + 31) / 32);
        const auto* fn_base = static_cast<const float*>(dev_scratch_.final_norm.dev_ptr);
        auto* lg_base = static_cast<float*>(dev_scratch_.logits.dev_ptr);
        const int32_t step = ((D & 63) == 0) ? 32 : 16;
        for (int32_t row_off = 0; row_off < logit_rows; row_off += step) {
          const int32_t chunk = std::min(step, logit_rows - row_off);
          const float* fn_ptr = fn_base + static_cast<size_t>(row_off) * static_cast<size_t>(D);
          float* lg_ptr = lg_base + static_cast<size_t>(row_off) * static_cast<size_t>(arch_.vocab_size);
          if (chunk == 1) {
            VELLUM_GPU_LAUNCH(
                unembed_softcap_q8_0_mr1,
                hip_ops::k_unembed_softcap_q8_0_multirow<1>,
                ugx, 1, 1, 128, 1, 1,
                fn_ptr,
                static_cast<const uint8_t*>(dev_model_.output_weight.dev_ptr),
                lg_ptr,
                chunk, D, arch_.vocab_size, arch_.logit_softcap);
          } else if (chunk <= 16 && (D & 63) == 0) {
            VELLUM_GPU_LAUNCH(
                unembed_softcap_q8_0_wmma16,
                hip_ops::k_unembed_softcap_q8_0_wmma<16>,
                wgx, 1, 1, 128, 1, 1,
                fn_ptr,
                static_cast<const uint8_t*>(dev_model_.output_weight.dev_ptr),
                lg_ptr,
                chunk, D, arch_.vocab_size, arch_.logit_softcap);
          } else if (chunk <= 4) {
            VELLUM_GPU_LAUNCH(
                unembed_softcap_q8_0_mr4,
                hip_ops::k_unembed_softcap_q8_0_multirow<4>,
                ugx, 1, 1, 128, 1, 1,
                fn_ptr,
                static_cast<const uint8_t*>(dev_model_.output_weight.dev_ptr),
                lg_ptr,
                chunk, D, arch_.vocab_size, arch_.logit_softcap);
          } else if (chunk <= 16) {
            VELLUM_GPU_LAUNCH(
                unembed_softcap_q8_0_mr16,
                hip_ops::k_unembed_softcap_q8_0_multirow<16>,
                ugx, 1, 1, 128, 1, 1,
                fn_ptr,
                static_cast<const uint8_t*>(dev_model_.output_weight.dev_ptr),
                lg_ptr,
                chunk, D, arch_.vocab_size, arch_.logit_softcap);
          } else {
            VELLUM_GPU_LAUNCH(
                unembed_softcap_q8_0_wmma32,
                hip_ops::k_unembed_softcap_q8_0_wmma<32>,
                wgx, 1, 1, 128, 1, 1,
                fn_ptr,
                static_cast<const uint8_t*>(dev_model_.output_weight.dev_ptr),
                lg_ptr,
                chunk, D, arch_.vocab_size, arch_.logit_softcap);
          }
        }
      } else if (dev_model_.output_fmt == VellumQuantFormat::F32) {
        VELLUM_GPU_LAUNCH(
            unembed_softcap_f32,
            hip_ops::k_unembed_softcap_f32,
            arch_.vocab_size, logit_rows, 1, 32, 1, 1,
            static_cast<const float*>(dev_scratch_.final_norm.dev_ptr),
            static_cast<const float*>(dev_model_.output_weight.dev_ptr),
            static_cast<float*>(dev_scratch_.logits.dev_ptr),
            logit_rows, D, arch_.vocab_size, arch_.logit_softcap);
      } else {
        VELLUM_GPU_LAUNCH(
            unembed_softcap_bf16,
            engine_hip_kernels::k_engine_unembed_softcap_bf16,
            arch_.vocab_size, logit_rows, 1, 32, 1, 1,
            static_cast<const float*>(dev_scratch_.final_norm.dev_ptr),
            static_cast<const uint16_t*>(dev_model_.output_weight.dev_ptr),
            static_cast<float*>(dev_scratch_.logits.dev_ptr),
            logit_rows, D, arch_.vocab_size, arch_.logit_softcap);
      }
    }
    prof_end(PB_UNEMBED);
    };  // end launch_forward_body

    bool homogeneous_decode = (frame.decode_owners > 0 && logit_rows == M);
    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      if (frame.decode[static_cast<size_t>(i)].n_rows != frame.decode[0].n_rows) {
        homogeneous_decode = false;
        break;
      }
    }
    const bool use_fwd_graph =
        !prof_on && opts_.enable_hip_graphs &&
        frame.prefill_owners == 0 && homogeneous_decode;
#if ANNUL_HAS_CATALYST_BACKEND
    if (use_fwd_graph) {
      const hip_arena::VellumGraphKey gkey{
          static_cast<uint8_t>(frame.decode_owners),
          static_cast<uint8_t>(frame.decode[0].n_rows),
          hip_arena::VellumGraphMode::Greedy,
          capture_taps ? uint8_t{0xA1u} : uint8_t{0xA0u},
      };
      const uint64_t combined_gen =
          (kv_mgr_ ? kv_mgr_->ptr_gen() : 1u) ^ (dev_scratch_.scratch_gen << 32u);
      auto ghit = cat_fwd_graph_cache_.lookup(gkey, combined_gen);
      if (ghit.has_value()) {
        if (!cat_replay_prebaked(**ghit, /*wait_completion=*/true, err)) {
          return false;
        }
        out.graph_replayed = true;
      } else {
        active_burst_ = &cb;
        launch_forward_body();
        active_burst_ = nullptr;
        if (!cb.ok()) {
          err = cb.err();
          return false;
        }
        auto seq = std::make_unique<CatalystPrebakedSeq>();
        if (!cb.bake_into(*seq, err)) {
          return false;
        }
        CatalystPrebakedSeq* raw_seq = seq.release();
        cat_fwd_graph_cache_.insert(gkey, raw_seq, combined_gen);
        out.graph_replayed = false;
        if (!cat_replay_prebaked(*raw_seq, /*wait_completion=*/true, err)) {
          return false;
        }
      }
    } else {
      active_burst_ = &cb;
      launch_forward_body();
      active_burst_ = nullptr;
      out.graph_replayed = false;
      if (!cb.ok()) {
        err = cb.err();
        return false;
      }
      if (!prof_submit_err.empty()) {
        err = prof_submit_err;
        return false;
      }
      if (!prof_on) {
        if (!cb.submit_direct(direct_kernarg_slab_, /*wait_completion=*/true, err)) {
          return false;
        }
      }
    }

    if (logit_rows > 0) {
      const size_t copy_bytes =
          static_cast<size_t>(logit_rows) * static_cast<size_t>(arch_.vocab_size) * sizeof(float);
      std::atomic_thread_fence(std::memory_order_acquire);
      if (!download_slice_d2h(out.logits.data(), dev_scratch_.logits, copy_bytes, err)) {
        return false;
      }
    }
    if (prof_on) {
      const double wall_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - prof_t0).count();
      double gpu_sum = 0.0;
      for (double v : prof_ms) gpu_sum += v;
#if defined(ANNUL_HAS_CATALYST_AQL)
      const auto gov_s = catalyst_gov_.sample();
      const std::string gov_str = catalyst::CatalystGov::format_sample(gov_s);
#else
      const std::string gov_str = "cuda";
#endif
      std::fprintf(
          stderr,
          "ANNUL_HIP_PROF M=%d logit=%d wall=%.2fms gpu_sum=%.2fms | "
          "h2d=%.2f emb=%.2f actrl=%.2f qkv=%.2f sckv=%.2f qrkv=%.2f attn=%.2f "
          "oscv=%.2f fctrl=%.2f rtr=%.2f w13=%.2f w2=%.2f mred=%.2f unemb=%.2f | %s\n",
          M, logit_rows, wall_ms, gpu_sum,
          prof_ms[PB_H2D], prof_ms[PB_EMBED], prof_ms[PB_ATTN_CTRL], prof_ms[PB_QKV],
          prof_ms[PB_SCONV_KV], prof_ms[PB_QRKV_REL], prof_ms[PB_ATTN], prof_ms[PB_O_SCONV],
          prof_ms[PB_FFN_CTRL], prof_ms[PB_ROUTER_TKT], prof_ms[PB_MOE_W13], prof_ms[PB_MOE_W2],
          prof_ms[PB_MOE_RED], prof_ms[PB_UNEMBED],
          gov_str.c_str());
    }
#else
    if (use_fwd_graph) {
      const hip_arena::VellumGraphKey gkey{
          static_cast<uint8_t>(frame.decode_owners),
          static_cast<uint8_t>(frame.decode[0].n_rows),
          hip_arena::VellumGraphMode::Greedy,
          capture_taps ? uint8_t{0xA1u} : uint8_t{0xA0u},
      };
      const uint64_t combined_gen =
          (kv_mgr_ ? kv_mgr_->ptr_gen() : 1u) ^ (dev_scratch_.scratch_gen << 32u);
      auto ghit = hip_fwd_graph_cache_.lookup(gkey, combined_gen);
      if (ghit.has_value()) {
        (void)hipGraphLaunch(*ghit, hip_stream_);
        out.graph_replayed = true;
      } else if (hipStreamBeginCapture(hip_stream_, hipStreamCaptureModeRelaxed) == hipSuccess) {
        launch_forward_body();
        hipGraph_t g = nullptr;
        if (hipStreamEndCapture(hip_stream_, &g) == hipSuccess && g) {
          hipGraphExec_t exec = nullptr;
          if (hipGraphInstantiate(&exec, g, nullptr, nullptr, 0) == hipSuccess && exec) {
            hip_fwd_graph_cache_.insert(gkey, exec, combined_gen);
            (void)hipGraphLaunch(exec, hip_stream_);
          } else {
            launch_forward_body();
          }
          (void)hipGraphDestroy(g);
        } else {
          launch_forward_body();
        }
        out.graph_replayed = false;
      } else {
        launch_forward_body();
        out.graph_replayed = false;
      }
    } else {
      launch_forward_body();
      out.graph_replayed = false;
    }

    if (logit_rows > 0) {
      const size_t copy_bytes =
          static_cast<size_t>(logit_rows) * static_cast<size_t>(arch_.vocab_size) * sizeof(float);
      (void)hipMemcpyAsync(out.logits.data(), dev_scratch_.logits.dev_ptr,
                           copy_bytes, hipMemcpyDeviceToHost, hip_stream_);
    }

    const hipError_t sync_err = hipStreamSynchronize(hip_stream_);
    if (prof_on) {
      const double wall_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - prof_t0).count();
      double gpu_sum = 0.0;
      for (double v : prof_ms) gpu_sum += v;
      std::fprintf(
          stderr,
          "ANNUL_HIP_PROF M=%d logit=%d wall=%.2fms gpu_sum=%.2fms | "
          "h2d=%.2f emb=%.2f actrl=%.2f qkv=%.2f sckv=%.2f qrkv=%.2f attn=%.2f "
          "oscv=%.2f fctrl=%.2f rtr=%.2f w13=%.2f w2=%.2f mred=%.2f unemb=%.2f\n",
          M, logit_rows, wall_ms, gpu_sum,
          prof_ms[PB_H2D], prof_ms[PB_EMBED], prof_ms[PB_ATTN_CTRL], prof_ms[PB_QKV],
          prof_ms[PB_SCONV_KV], prof_ms[PB_QRKV_REL], prof_ms[PB_ATTN], prof_ms[PB_O_SCONV],
          prof_ms[PB_FFN_CTRL], prof_ms[PB_ROUTER_TKT], prof_ms[PB_MOE_W13], prof_ms[PB_MOE_W2],
          prof_ms[PB_MOE_RED], prof_ms[PB_UNEMBED]);
      (void)hipEventDestroy(prof_ev0);
      (void)hipEventDestroy(prof_ev1);
    }
    if (sync_err != hipSuccess) {
      err = std::string("VellumHipEngine::run_hip_mixed_frame sync failed: ") +
            hipGetErrorString(sync_err);
      return false;
    }
#endif

    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<size_t>(i)];
      if (!kv_mgr_->advance_tokens(d.slot, d.first_pos + d.n_rows, err)) return false;
    }
    for (int32_t i = 0; i < frame.prefill_owners; ++i) {
      const auto& p = frame.prefill[static_cast<size_t>(i)];
      if (!kv_mgr_->advance_tokens(p.slot, p.first_pos + p.n_rows, err)) return false;
    }
    return true;
  }

  template <int S>
  void launch_dspark_pair_attn_hip(
      const float* d_q,
      uint16_t* const* ck_ptrs,
      uint16_t* const* cv_ptrs,
      const float* d_k,
      const float* d_v,
      float* d_attn,
      int32_t K,
      int32_t B_tot,
      int32_t H,
      int32_t KV,
      int32_t swa_w,
      int32_t ring_cap) noexcept {
    if constexpr (S == 16) {
      VELLUM_GPU_LAUNCH(
          dspark_pair_attn_multi_16,
          hip_dspark::hip_kernels::k_dspark_pair_attn_multi<16>,
          H * 16, K * 4, 1, 128, 1, 1,
          d_q, ck_ptrs, cv_ptrs, d_k, d_v,
          static_cast<const int32_t*>(dev_scratch_.ds_slots.dev_ptr),
          static_cast<const int32_t*>(dev_scratch_.ds_anchor_pos.dev_ptr),
          static_cast<float*>(dev_scratch_.ds_part_m.dev_ptr),
          static_cast<float*>(dev_scratch_.ds_part_l.dev_ptr),
          static_cast<float*>(dev_scratch_.ds_part_o.dev_ptr),
          H, KV, swa_w, ring_cap);
      VELLUM_GPU_LAUNCH(
          dspark_pair_attn_reduce_16,
          hip_dspark::hip_kernels::k_dspark_pair_attn_reduce<16>,
          H, B_tot, 1, 128, 1, 1,
          static_cast<const float*>(dev_scratch_.ds_part_m.dev_ptr),
          static_cast<const float*>(dev_scratch_.ds_part_l.dev_ptr),
          static_cast<const float*>(dev_scratch_.ds_part_o.dev_ptr),
          d_attn, H);
    } else if constexpr (S == 8) {
      VELLUM_GPU_LAUNCH(
          dspark_pair_attn_multi_8,
          hip_dspark::hip_kernels::k_dspark_pair_attn_multi<8>,
          H * 8, K * 4, 1, 128, 1, 1,
          d_q, ck_ptrs, cv_ptrs, d_k, d_v,
          static_cast<const int32_t*>(dev_scratch_.ds_slots.dev_ptr),
          static_cast<const int32_t*>(dev_scratch_.ds_anchor_pos.dev_ptr),
          static_cast<float*>(dev_scratch_.ds_part_m.dev_ptr),
          static_cast<float*>(dev_scratch_.ds_part_l.dev_ptr),
          static_cast<float*>(dev_scratch_.ds_part_o.dev_ptr),
          H, KV, swa_w, ring_cap);
      VELLUM_GPU_LAUNCH(
          dspark_pair_attn_reduce_8,
          hip_dspark::hip_kernels::k_dspark_pair_attn_reduce<8>,
          H, B_tot, 1, 128, 1, 1,
          static_cast<const float*>(dev_scratch_.ds_part_m.dev_ptr),
          static_cast<const float*>(dev_scratch_.ds_part_l.dev_ptr),
          static_cast<const float*>(dev_scratch_.ds_part_o.dev_ptr),
          d_attn, H);
    } else if constexpr (S == 4) {
      VELLUM_GPU_LAUNCH(
          dspark_pair_attn_multi_4,
          hip_dspark::hip_kernels::k_dspark_pair_attn_multi<4>,
          H * 4, K * 4, 1, 128, 1, 1,
          d_q, ck_ptrs, cv_ptrs, d_k, d_v,
          static_cast<const int32_t*>(dev_scratch_.ds_slots.dev_ptr),
          static_cast<const int32_t*>(dev_scratch_.ds_anchor_pos.dev_ptr),
          static_cast<float*>(dev_scratch_.ds_part_m.dev_ptr),
          static_cast<float*>(dev_scratch_.ds_part_l.dev_ptr),
          static_cast<float*>(dev_scratch_.ds_part_o.dev_ptr),
          H, KV, swa_w, ring_cap);
      VELLUM_GPU_LAUNCH(
          dspark_pair_attn_reduce_4,
          hip_dspark::hip_kernels::k_dspark_pair_attn_reduce<4>,
          H, B_tot, 1, 128, 1, 1,
          static_cast<const float*>(dev_scratch_.ds_part_m.dev_ptr),
          static_cast<const float*>(dev_scratch_.ds_part_l.dev_ptr),
          static_cast<const float*>(dev_scratch_.ds_part_o.dev_ptr),
          d_attn, H);
    } else {
      VELLUM_GPU_LAUNCH(
          dspark_pair_attn_multi_1,
          hip_dspark::hip_kernels::k_dspark_pair_attn_multi<1>,
          H, K * 4, 1, 128, 1, 1,
          d_q, ck_ptrs, cv_ptrs, d_k, d_v,
          static_cast<const int32_t*>(dev_scratch_.ds_slots.dev_ptr),
          static_cast<const int32_t*>(dev_scratch_.ds_anchor_pos.dev_ptr),
          static_cast<float*>(dev_scratch_.ds_part_m.dev_ptr),
          static_cast<float*>(dev_scratch_.ds_part_l.dev_ptr),
          static_cast<float*>(dev_scratch_.ds_part_o.dev_ptr),
          H, KV, swa_w, ring_cap);
      VELLUM_GPU_LAUNCH(
          dspark_pair_attn_reduce_1,
          hip_dspark::hip_kernels::k_dspark_pair_attn_reduce<1>,
          H, B_tot, 1, 128, 1, 1,
          static_cast<const float*>(dev_scratch_.ds_part_m.dev_ptr),
          static_cast<const float*>(dev_scratch_.ds_part_l.dev_ptr),
          static_cast<const float*>(dev_scratch_.ds_part_o.dev_ptr),
          d_attn, H);
    }
  }

  bool run_hip_dspark_draft_many(
      const VellumDSparkBatchRequest& req,
      VellumDSparkBatchResult& out,
      std::string& err) {
    if (!req.validate(opts_.max_slots)) {
      err = "VellumHipEngine::run_hip_dspark_draft_many: invalid batch request";
      return false;
    }
    if (!ensure_device_kv_and_scratch(std::max(32, dev_scratch_.cap_rows),
                                      std::max(32, dev_scratch_.cap_logit_rows), err)) {
      return false;
    }
    if (!ensure_dspark_device_state(std::max(32, dev_scratch_.ds_tap_cap_rows), err)) {
      return false;
    }

    const int32_t K = req.count;
    const int32_t D = dspark_arch_.hidden;
    const int32_t H = dspark_arch_.n_q_heads;
    const int32_t KV = dspark_arch_.n_kv_heads;
    const int32_t hd = dspark_arch_.head_dim;
    const int32_t inter = dspark_arch_.inter;
    const int32_t R = dspark_arch_.markov_rank;
    const int32_t B_tot = K * hip_dspark::kDSparkBlockSize;
    const int32_t q_dim = H * hd;
    const int32_t kv_dim = KV * hd;
    const int32_t qkv_dim = q_dim + 2 * kv_dim;

    int32_t max_draft = 1;
    int32_t max_pos = 0;
    bool any_stochastic = false;
    std::array<int32_t, kVellumMaxDecodeOwners> h_slots{};
    std::array<int32_t, kVellumMaxDecodeOwners> h_toks{};
    std::array<int32_t, kVellumMaxDecodeOwners> h_pos{};
    std::array<float, kVellumMaxDecodeOwners> h_temps{};
    std::array<double, kVellumMaxDecodeOwners * kVellumMaxDSparkDraft> h_unifs{};
    for (int32_t si = 0; si < K; ++si) {
      const auto& o = req.owners[static_cast<size_t>(si)];
      h_slots[static_cast<size_t>(si)] = o.slot;
      h_toks[static_cast<size_t>(si)] = o.anchor_token;
      h_pos[static_cast<size_t>(si)] = o.anchor_pos;
      h_temps[static_cast<size_t>(si)] = o.draw.greedy ? 0.0f : o.draw.temperature;
      for (int32_t t = 0; t < kVellumMaxDSparkDraft; ++t) {
        h_unifs[static_cast<size_t>(si * kVellumMaxDSparkDraft + t)] =
            o.draw.uniforms[static_cast<size_t>(t)];
      }
      max_draft = std::max(max_draft, o.max_draft);
      max_pos = std::max(max_pos, o.anchor_pos);
      if (!o.draw.greedy && o.draw.temperature > 0.0f) any_stochastic = true;
    }

#if ANNUL_HAS_CATALYST_BACKEND
    if (!synchronize(err)) return false;
    if (!upload_slice_h2d(dev_scratch_.ds_slots, h_slots.data(),
                          static_cast<size_t>(K) * sizeof(int32_t), err) ||
        !upload_slice_h2d(dev_scratch_.ds_anchor_toks, h_toks.data(),
                          static_cast<size_t>(K) * sizeof(int32_t), err) ||
        !upload_slice_h2d(dev_scratch_.ds_anchor_pos, h_pos.data(),
                          static_cast<size_t>(K) * sizeof(int32_t), err) ||
        !upload_slice_h2d(dev_scratch_.ds_temps, h_temps.data(),
                          static_cast<size_t>(K) * sizeof(float), err) ||
        !upload_slice_h2d(dev_scratch_.ds_uniforms, h_unifs.data(),
                          static_cast<size_t>(K * kVellumMaxDSparkDraft) * sizeof(double), err)) {
      return false;
    }
    std::atomic_thread_fence(std::memory_order_release);
#else
    (void)hipMemcpyAsync(dev_scratch_.ds_slots.dev_ptr, h_slots.data(),
                         static_cast<size_t>(K) * sizeof(int32_t), hipMemcpyHostToDevice, hip_stream_);
    (void)hipMemcpyAsync(dev_scratch_.ds_anchor_toks.dev_ptr, h_toks.data(),
                         static_cast<size_t>(K) * sizeof(int32_t), hipMemcpyHostToDevice, hip_stream_);
    (void)hipMemcpyAsync(dev_scratch_.ds_anchor_pos.dev_ptr, h_pos.data(),
                         static_cast<size_t>(K) * sizeof(int32_t), hipMemcpyHostToDevice, hip_stream_);
    (void)hipMemcpyAsync(dev_scratch_.ds_temps.dev_ptr, h_temps.data(),
                         static_cast<size_t>(K) * sizeof(float), hipMemcpyHostToDevice, hip_stream_);
    (void)hipMemcpyAsync(dev_scratch_.ds_uniforms.dev_ptr, h_unifs.data(),
                         static_cast<size_t>(K * kVellumMaxDSparkDraft) * sizeof(double),
                         hipMemcpyHostToDevice, hip_stream_);
#endif

    const int32_t full_splits = hip_dspark::select_dspark_full_splits(K, max_pos);
    const auto gkey = hip_dspark::make_dspark_graph_key(K, max_draft, any_stochastic, full_splits);
    const uint64_t pgen = (kv_mgr_ ? kv_mgr_->ptr_gen() : 1u) ^ (dev_scratch_.scratch_gen << 32u);

    static const bool ds_prof = []() {
      const char* v = std::getenv("ANNUL_HIP_DSPARK_PROFILE");
      return v != nullptr && v[0] == '1';
    }();
    const auto t0 = std::chrono::steady_clock::now();

    auto launch_body = [&]() {
      auto* d_x = static_cast<float*>(dev_scratch_.ds_x.dev_ptr);
      auto* d_qkv = static_cast<float*>(dev_scratch_.ds_qkv.dev_ptr);
      auto* d_q = static_cast<float*>(dev_scratch_.ds_q.dev_ptr);
      auto* d_k = static_cast<float*>(dev_scratch_.ds_k.dev_ptr);
      auto* d_v = static_cast<float*>(dev_scratch_.ds_v.dev_ptr);
      auto* d_attn = static_cast<float*>(dev_scratch_.ds_attn.dev_ptr);
      auto* d_proj = static_cast<float*>(dev_scratch_.ds_proj.dev_ptr);
      auto* d_gu = static_cast<float*>(dev_scratch_.ds_gu.dev_ptr);
      auto* d_mid = static_cast<float*>(dev_scratch_.ds_mid.dev_ptr);
      auto* d_scr_cur = static_cast<float*>(dev_scratch_.ds_scr_cur.dev_ptr);
      auto* d_frnn = static_cast<float*>(dev_scratch_.ds_frnn.dev_ptr);
      auto* d_st_a = static_cast<float*>(dev_scratch_.ds_state_a.dev_ptr);
      auto* d_st_b = static_cast<float*>(dev_scratch_.ds_state_b.dev_ptr);
      auto* d_lat = static_cast<float*>(dev_scratch_.ds_latent.dev_ptr);
      auto* d_corr = static_cast<float*>(dev_scratch_.ds_corr.dev_ptr);
      auto* d_cand_ids = static_cast<int32_t*>(dev_scratch_.ds_cand_ids.dev_ptr);
      auto* d_cand_base = static_cast<float*>(dev_scratch_.ds_cand_base.dev_ptr);
      auto* d_cand_out = static_cast<float*>(dev_scratch_.ds_cand_out.dev_ptr);
      auto* d_prev_toks = static_cast<int32_t*>(dev_scratch_.ds_prev_toks.dev_ptr);

      // 1. Real Q8_0/BF16/F32 anchor embed + target token_embd_norm + 7 mask rows -> [K*8, D].
      VELLUM_GPU_LAUNCH(
          dspark_embed_interleave_norm_multi,
          hip_dspark::hip_kernels::k_dspark_embed_interleave_norm_multi,
          B_tot, 1, 1, 256, 1, 1,
          static_cast<const uint8_t*>(dev_model_.token_embd.dev_ptr),
          static_cast<uint32_t>(dev_model_.embd_fmt),
          dev_model_.token_embd_norm.valid
              ? static_cast<const float*>(dev_model_.token_embd_norm.dev_ptr)
              : static_cast<const float*>(nullptr),
          static_cast<const float*>(dev_dspark_.mask_embd.dev_ptr),
          static_cast<const int32_t*>(dev_scratch_.ds_anchor_toks.dev_ptr),
          d_x, K, D, arch_.rms_eps);

      // 2. 3-layer non-causal Block-8 transformer sharing BF16 weights across all K*8 rows.
      const size_t total_bd = static_cast<size_t>(B_tot) * static_cast<size_t>(D);
      const size_t total_bi = static_cast<size_t>(B_tot) * static_cast<size_t>(inter);
      for (int32_t l = 0; l < hip_dspark::kDSparkLayers; ++l) {
        const auto& dl = dev_dspark_.layers[static_cast<size_t>(l)];
        VELLUM_GPU_LAUNCH(
            rmsnorm_f32,
            hip_ops::k_rmsnorm_f32,
            B_tot, 1, 1, 256, 1, 1,
            d_x, static_cast<const float*>(dl.attn_norm.dev_ptr), d_proj, B_tot, D,
            arch_.rms_eps, static_cast<uint16_t*>(nullptr));
        launch_bf16_linear_hip(
            static_cast<const uint16_t*>(dl.w_qkv.dev_ptr), d_proj, nullptr, d_qkv, B_tot, qkv_dim, D);
        VELLUM_GPU_LAUNCH(
            dspark_split_qkv_norm_rope_multi,
            hip_dspark::hip_kernels::k_dspark_split_qkv_norm_rope_multi,
            H + 2 * KV, B_tot, 1, 128, 1, 1,
            d_qkv, static_cast<const float*>(dl.q_norm.dev_ptr),
            static_cast<const float*>(dl.k_norm.dev_ptr),
            static_cast<const int32_t*>(dev_scratch_.ds_anchor_pos.dev_ptr),
            d_q, d_k, d_v, H, KV, hd, dev_dspark_.rope_dim, arch_.rms_eps, dspark_arch_.rope_theta);

        auto* ck_ptrs = static_cast<uint16_t* const*>(dev_kv_.ds_k_ptrs[static_cast<size_t>(l)].dev_ptr);
        auto* cv_ptrs = static_cast<uint16_t* const*>(dev_kv_.ds_v_ptrs[static_cast<size_t>(l)].dev_ptr);
        const int32_t swa_w = dl.is_swa ? dspark_arch_.swa_window : 0;
        const int32_t ring_cap_l = dl.is_swa ? dev_kv_.ds_swa_ring_cap : dev_kv_.ds_full_ring_cap;
        const int32_t sp = dl.is_swa ? 1 : full_splits;
        if (sp == 16) {
          launch_dspark_pair_attn_hip<16>(
              d_q, ck_ptrs, cv_ptrs, d_k, d_v, d_attn, K, B_tot, H, KV, swa_w, ring_cap_l);
        } else if (sp == 8) {
          launch_dspark_pair_attn_hip<8>(
              d_q, ck_ptrs, cv_ptrs, d_k, d_v, d_attn, K, B_tot, H, KV, swa_w, ring_cap_l);
        } else if (sp == 4) {
          launch_dspark_pair_attn_hip<4>(
              d_q, ck_ptrs, cv_ptrs, d_k, d_v, d_attn, K, B_tot, H, KV, swa_w, ring_cap_l);
        } else {
          launch_dspark_pair_attn_hip<1>(
              d_q, ck_ptrs, cv_ptrs, d_k, d_v, d_attn, K, B_tot, H, KV, swa_w, ring_cap_l);
        }

        launch_bf16_linear_hip(
            static_cast<const uint16_t*>(dl.w_o.dev_ptr), d_attn, nullptr, d_proj, B_tot, D, q_dim);
        VELLUM_GPU_LAUNCH(
            vec_add_f32,
            engine_hip_kernels::k_engine_vec_add_f32,
            (total_bd + 255u) / 256u, 1, 1, 256, 1, 1,
            d_x, d_proj, total_bd);

        VELLUM_GPU_LAUNCH(
            rmsnorm_f32,
            hip_ops::k_rmsnorm_f32,
            B_tot, 1, 1, 256, 1, 1,
            d_x, static_cast<const float*>(dl.ffn_norm.dev_ptr), d_proj, B_tot, D,
            arch_.rms_eps, static_cast<uint16_t*>(nullptr));
        launch_bf16_linear_hip(
            static_cast<const uint16_t*>(dl.w_gu.dev_ptr), d_proj, nullptr, d_gu, B_tot, 2 * inter, D);
        VELLUM_GPU_LAUNCH(
            swiglu_split_f32,
            engine_hip_kernels::k_engine_swiglu_split_f32,
            (total_bi + 255u) / 256u, 1, 1, 256, 1, 1,
            d_gu, d_mid, B_tot, inter);
        launch_bf16_linear_hip(
            static_cast<const uint16_t*>(dl.w_down.dev_ptr), d_mid, nullptr, d_proj, B_tot, D, inter);
        VELLUM_GPU_LAUNCH(
            vec_add_f32,
            engine_hip_kernels::k_engine_vec_add_f32,
            (total_bd + 255u) / 256u, 1, 1, 256, 1, 1,
            d_x, d_proj, total_bd);
      }

      // 3. Draft final RMSNorm + draft-row gather + f_rnn load & Markov state init.
      VELLUM_GPU_LAUNCH(
          rmsnorm_f32,
          hip_ops::k_rmsnorm_f32,
          B_tot, 1, 1, 256, 1, 1,
          d_x, static_cast<const float*>(dev_dspark_.output_norm.dev_ptr), d_x, B_tot, D,
          arch_.rms_eps, static_cast<uint16_t*>(nullptr));
      const int32_t M_scr = K * max_draft;
      VELLUM_GPU_LAUNCH(
          dspark_gather_draft_rows,
          hip_dspark::hip_kernels::k_dspark_gather_draft_rows,
          (static_cast<size_t>(M_scr) * static_cast<size_t>(D) + 255u) / 256u, 1, 1, 256, 1, 1,
          d_x, d_scr_cur, K, max_draft, D);
      VELLUM_GPU_LAUNCH(
          dspark_init_markov_state,
          hip_dspark::hip_kernels::k_dspark_init_markov_state,
          (std::max(D, R) + 255) / 256, K, 1, 256, 1, 1,
          static_cast<uint16_t* const*>(dev_kv_.ds_frnn_ptrs.dev_ptr),
          static_cast<const int32_t*>(dev_scratch_.ds_slots.dev_ptr),
          static_cast<const int32_t*>(dev_scratch_.ds_anchor_pos.dev_ptr),
          static_cast<const int32_t*>(dev_scratch_.ds_anchor_toks.dev_ptr),
          d_frnn, d_st_a, d_prev_toks, K, D, R, dev_kv_.ds_frnn_ring_cap);

      // 4. Single-pass Q8_0 Top-512 base unembed screen (256 WGs x 2 = 512 candidates/row!).
      constexpr int32_t kScreenBlks = 256;
      constexpr int32_t kC = kScreenBlks * 2;
      for (int32_t t0_row = 0; t0_row < M_scr; t0_row += 8) {
        const int32_t cnt = std::min(8, M_scr - t0_row);
        if (cnt <= 4) {
          VELLUM_GPU_LAUNCH(
              dspark_unembed_screen_q8_0_4,
              hip_dspark::hip_kernels::k_dspark_unembed_screen_q8_0_multi<4>,
              kScreenBlks, 1, 1, 256, 1, 1,
              static_cast<const uint8_t*>(dev_model_.output_weight.dev_ptr),
              d_scr_cur + static_cast<size_t>(t0_row) * static_cast<size_t>(D),
              d_cand_base + static_cast<size_t>(t0_row) * static_cast<size_t>(kC),
              d_cand_ids + static_cast<size_t>(t0_row) * static_cast<size_t>(kC),
              cnt, D, arch_.vocab_size);
        } else {
          VELLUM_GPU_LAUNCH(
              dspark_unembed_screen_q8_0_8,
              hip_dspark::hip_kernels::k_dspark_unembed_screen_q8_0_multi<8>,
              kScreenBlks, 1, 1, 256, 1, 1,
              static_cast<const uint8_t*>(dev_model_.output_weight.dev_ptr),
              d_scr_cur + static_cast<size_t>(t0_row) * static_cast<size_t>(D),
              d_cand_base + static_cast<size_t>(t0_row) * static_cast<size_t>(kC),
              d_cand_ids + static_cast<size_t>(t0_row) * static_cast<size_t>(kC),
              cnt, D, arch_.vocab_size);
        }
      }

      // 5. Batched Rank-256 Markov GRU + 512-candidate Q8_0 rescore + parallel pick!
      // Tile Markov GRU & hidden_out in 8-owner chunks so register-resident 8-wide kernels scale cleanly to K <= 64.
      for (int32_t step = 1; step <= max_draft; ++step) {
        float* st_in = (step & 1) ? d_st_a : d_st_b;
        float* st_out = (step & 1) ? d_st_b : d_st_a;
        for (int32_t k0 = 0; k0 < K; k0 += 8) {
          const int32_t kc = std::min(8, K - k0);
          VELLUM_GPU_LAUNCH(
              dspark_markov_gru_step_bf16,
              hip_dspark::hip_kernels::k_dspark_markov_gru_step_bf16,
              (R + 7) / 8, 1, 1, 256, 1, 1,
              d_prev_toks + k0,
              st_in + static_cast<size_t>(k0) * static_cast<size_t>(R),
              st_out + static_cast<size_t>(k0) * static_cast<size_t>(R),
              d_lat + static_cast<size_t>(k0) * static_cast<size_t>(R),
              d_x + static_cast<size_t>(k0 * hip_dspark::kDSparkBlockSize) * static_cast<size_t>(D),
              d_frnn + static_cast<size_t>(k0) * static_cast<size_t>(D),
              static_cast<const uint16_t*>(dev_dspark_.markov_w1.dev_ptr),
              static_cast<const uint16_t*>(dev_dspark_.rnn_proj_w.dev_ptr),
              static_cast<const float*>(dev_dspark_.rnn_proj_b.dev_ptr),
              kc, step, D, R);
          VELLUM_GPU_LAUNCH(
              dspark_markov_hidden_out_bf16,
              hip_dspark::hip_kernels::k_dspark_markov_hidden_out_bf16,
              (D + 7) / 8, 1, 1, 256, 1, 1,
              d_lat + static_cast<size_t>(k0) * static_cast<size_t>(R),
              static_cast<const uint16_t*>(dev_dspark_.hidden_out_w.dev_ptr),
              static_cast<const float*>(dev_dspark_.hidden_out_b.dev_ptr),
              d_corr + static_cast<size_t>(k0) * static_cast<size_t>(D),
              kc, D, R);
        }
        VELLUM_GPU_LAUNCH(
            dspark_cand_rescore_q8_0_multi,
            hip_dspark::hip_kernels::k_dspark_cand_rescore_q8_0_multi,
            (kC + 7) / 8, K, 1, 256, 1, 1,
            static_cast<const uint8_t*>(dev_model_.output_weight.dev_ptr),
            d_cand_ids, d_cand_base, d_corr, d_cand_out,
            K, max_draft, step - 1, kC, D, arch_.vocab_size);
        VELLUM_GPU_LAUNCH(
            dspark_pick_step_multi,
            hip_dspark::hip_kernels::k_dspark_pick_step_multi,
            K, 1, 1, 256, 1, 1,
            d_cand_ids, d_cand_out,
            static_cast<const float*>(dev_scratch_.ds_temps.dev_ptr),
            static_cast<const double*>(dev_scratch_.ds_uniforms.dev_ptr),
            d_prev_toks,
            static_cast<int32_t*>(dev_scratch_.ds_out_tokens.dev_ptr),
            K, max_draft, step - 1, kC, arch_.logit_softcap);
      }
    };

    std::vector<int32_t> h_out(static_cast<size_t>(K * max_draft), 0);
#if ANNUL_HAS_CATALYST_BACKEND
    auto cb = make_catalyst_burst();
    if (opts_.enable_hip_graphs) {
      auto ghit = cat_dspark_graph_cache_.lookup(gkey, pgen);
      if (ghit.has_value()) {
        if (!cat_replay_prebaked(**ghit, /*wait_completion=*/true, err)) {
          return false;
        }
        out.graph_replayed = true;
      } else {
        active_burst_ = &cb;
        launch_body();
        active_burst_ = nullptr;
        if (!cb.ok()) {
          err = cb.err();
          return false;
        }
        auto seq = std::make_unique<CatalystPrebakedSeq>();
        if (!cb.bake_into(*seq, err)) {
          return false;
        }
        CatalystPrebakedSeq* raw_seq = seq.release();
        cat_dspark_graph_cache_.insert(gkey, raw_seq, pgen);
        out.graph_replayed = false;
        if (!cat_replay_prebaked(*raw_seq, /*wait_completion=*/true, err)) {
          return false;
        }
      }
    } else {
      active_burst_ = &cb;
      launch_body();
      active_burst_ = nullptr;
      out.graph_replayed = false;
      if (!cb.ok()) {
        err = cb.err();
        return false;
      }
      if (!cb.submit_direct(direct_kernarg_slab_, /*wait_completion=*/true, err)) {
        return false;
      }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    if (!download_slice_d2h(h_out.data(), dev_scratch_.ds_out_tokens,
                            h_out.size() * sizeof(int32_t), err)) {
      return false;
    }
    if (ds_prof) {
      const double ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "ANNUL_HIP_DSPARK K=%d n_draft=%d max_pos=%d splits=%d graph=%d wall=%.2fms\n",
                   K, max_draft, max_pos, full_splits, int(out.graph_replayed), ms);
    }
#else
    auto ghit = hip_dspark_graph_cache_.lookup(gkey, pgen);
    if (opts_.enable_hip_graphs && ghit.has_value()) {
      (void)hipGraphLaunch(*ghit, hip_stream_);
      out.graph_replayed = true;
    } else if (opts_.enable_hip_graphs &&
               hipStreamBeginCapture(hip_stream_, hipStreamCaptureModeRelaxed) == hipSuccess) {
      launch_body();
      hipGraph_t g = nullptr;
      if (hipStreamEndCapture(hip_stream_, &g) == hipSuccess && g) {
        hipGraphExec_t exec = nullptr;
        if (hipGraphInstantiate(&exec, g, nullptr, nullptr, 0) == hipSuccess && exec) {
          hip_dspark_graph_cache_.insert(gkey, exec, pgen);
          (void)hipGraphLaunch(exec, hip_stream_);
        } else {
          launch_body();
        }
        (void)hipGraphDestroy(g);
      } else {
        launch_body();
      }
      out.graph_replayed = false;
    } else {
      launch_body();
      out.graph_replayed = false;
    }

    (void)hipMemcpyAsync(h_out.data(), dev_scratch_.ds_out_tokens.dev_ptr,
                         h_out.size() * sizeof(int32_t), hipMemcpyDeviceToHost, hip_stream_);
    const hipError_t sync_err = hipStreamSynchronize(hip_stream_);
    if (ds_prof) {
      const double ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "ANNUL_HIP_DSPARK K=%d n_draft=%d max_pos=%d splits=%d graph=%d wall=%.2fms\n",
                   K, max_draft, max_pos, full_splits, int(out.graph_replayed), ms);
    }
    if (sync_err != hipSuccess) {
      err = std::string("VellumHipEngine::run_hip_dspark_draft_many sync failed: ") +
            hipGetErrorString(sync_err);
      return false;
    }
#endif

    out.count = K;
    for (int32_t si = 0; si < K; ++si) {
      auto& r = out.owners[static_cast<size_t>(si)];
      r = {};
      r.slot = h_slots[static_cast<size_t>(si)];
      r.n_drafted = req.owners[static_cast<size_t>(si)].max_draft;
      r.valid = true;
      for (int32_t t = 0; t < r.n_drafted; ++t) {
        r.tokens[static_cast<size_t>(t)] =
            h_out[static_cast<size_t>(si * max_draft + t)];
      }
    }
    return true;
  }
#endif  // ANNUL_VELLUM_HAS_GPU

  bool run_synthetic_mixed_frame(
      const VellumSyntheticModelSpec& model,
      const VellumMixedFrame& frame,
      VellumForwardOutput& out,
      std::string& err) {
    const int32_t M_dec = frame.total_decode_rows();
    const int32_t M_pf = frame.total_prefill_rows();
    const int32_t M = M_dec + M_pf;
    const int32_t D = arch_.hidden;
    const int32_t H = arch_.n_q_heads;
    const int32_t KV = arch_.n_kv_heads;
    const int32_t hd = arch_.head_dim;
    const int32_t q_dim = H * hd;
    const int32_t kv_dim = KV * hd;

    std::vector<int32_t> flat_tokens;
    flat_tokens.reserve(static_cast<size_t>(M));
    std::vector<hip_ops::QrkvRowMeta> row_meta;
    row_meta.reserve(static_cast<size_t>(M));
    std::vector<hip_ops::ShortConvSpanDesc> dec_spans;
    std::vector<hip_ops::ShortConvSpanDesc> pf_spans;

    int32_t row_cursor = 0;
    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<size_t>(i)];
      dec_spans.push_back(hip_ops::ShortConvSpanDesc{d.slot, row_cursor, d.n_rows});
      for (int32_t r = 0; r < d.n_rows; ++r) {
        flat_tokens.push_back(d.tokens[static_cast<size_t>(r)]);
        row_meta.push_back(hip_ops::QrkvRowMeta{d.slot, d.first_pos + r});
      }
      row_cursor += d.n_rows;
    }
    for (int32_t i = 0; i < frame.prefill_owners; ++i) {
      const auto& p = frame.prefill[static_cast<size_t>(i)];
      pf_spans.push_back(hip_ops::ShortConvSpanDesc{p.slot, row_cursor, p.n_rows});
      for (int32_t r = 0; r < p.n_rows; ++r) {
        flat_tokens.push_back(p.tokens[static_cast<size_t>(r)]);
        row_meta.push_back(hip_ops::QrkvRowMeta{p.slot, p.first_pos + r});
      }
      row_cursor += p.n_rows;
    }

    std::vector<float> hidden(static_cast<size_t>(M * D), 0.0f);
    for (int32_t m = 0; m < M; ++m) {
      const int32_t tok = flat_tokens[static_cast<size_t>(m)];
      if (tok < 0 || tok >= arch_.vocab_size) {
        err = "VellumHipEngine: token id out of vocab range";
        return false;
      }
      const uint16_t* erow =
          model.token_embd_bf16 + static_cast<size_t>(tok) * static_cast<size_t>(D);
      float* dst = hidden.data() + static_cast<size_t>(m * D);
      for (int32_t d = 0; d < D; ++d) dst[d] = quant::bf16_to_f32(erow[d]);
    }
    if (model.token_embd_norm) {
      hip_ops::rmsnorm_host(hidden.data(), model.token_embd_norm, hidden.data(), M, D, arch_.rms_eps);
    }

    std::vector<float> norm_buf(static_cast<size_t>(M * D), 0.0f);
    std::vector<float> q_raw(static_cast<size_t>(M * q_dim), 0.0f);
    std::vector<float> k_raw(static_cast<size_t>(M * kv_dim), 0.0f);
    std::vector<float> v_raw(static_cast<size_t>(M * kv_dim), 0.0f);
    std::vector<float> k_conv_out(static_cast<size_t>(M * kv_dim), 0.0f);
    std::vector<float> v_conv_out(static_cast<size_t>(M * kv_dim), 0.0f);
    std::vector<float> q_normed(static_cast<size_t>(M * q_dim), 0.0f);
    std::vector<float> gate_buf(static_cast<size_t>(M * q_dim), 0.0f);
    std::vector<float> r_raw(static_cast<size_t>(M * H * arch_.d_rel), 0.0f);
    std::vector<float> r_clipped(static_cast<size_t>(M * H * arch_.d_rel), 0.0f);
    std::vector<float> attn_out(static_cast<size_t>(M * q_dim), 0.0f);
    std::vector<float> o_proj(static_cast<size_t>(M * D), 0.0f);
    std::vector<float> post_conv(static_cast<size_t>(M * D), 0.0f);
    std::vector<float> router_logits(static_cast<size_t>(M * arch_.n_experts), 0.0f);
    std::vector<int32_t> topk_ids(static_cast<size_t>(M * arch_.top_k), 0);
    std::vector<float> topk_weights(static_cast<size_t>(M * arch_.top_k), 0.0f);
    std::vector<float> moe_out(static_cast<size_t>(M * D), 0.0f);

    std::array<std::vector<float>, kVellumDSparkTapCount> captured_taps;
    std::array<bool, kVellumDSparkTapCount> tap_captured{false, false, false, false};

    for (const auto& ve : visits_) {
      const auto& lw = model.layers[static_cast<size_t>(ve.phys_layer)];

      hip_ops::rmsnorm_host(hidden.data(), lw.attn_norm, norm_buf.data(), M, D, arch_.rms_eps);
      hip_gemm_moe::host_bf16_linear(lw.w_q, norm_buf.data(), nullptr, q_raw.data(), M, q_dim, D);
      hip_gemm_moe::host_bf16_kv_coissue(
          lw.w_k, lw.w_v, norm_buf.data(), k_raw.data(), v_raw.data(), M, kv_dim, kv_dim, D);
      const float* gate_ptr = nullptr;
      if (lw.w_gate) {
        hip_gemm_moe::host_bf16_linear(
            lw.w_gate, norm_buf.data(), nullptr, gate_buf.data(), M, q_dim, D);
        gate_ptr = gate_buf.data();
      }
      const float* r_in_ptr = nullptr;
      float* r_out_ptr = nullptr;
      if (lw.w_rel && lw.rel_bias) {
        hip_gemm_moe::host_bf16_linear(
            lw.w_rel, norm_buf.data(), nullptr, r_raw.data(), M, H * arch_.d_rel, D);
        r_in_ptr = r_raw.data();
        r_out_ptr = r_clipped.data();
      }

      const float* k_for_kv = k_raw.data();
      const float* v_for_kv = v_raw.data();
      if (lw.k_conv && lw.v_conv) {
        if (!dec_spans.empty()) {
          hip_ops::shortconv4_decode_verify_batch_host(
              k_raw.data(), k_conv_out.data(), lw.k_conv, nullptr, kv_dim,
              ve.visit_idx, dec_spans, *sconv_k_, trace_k_.get());
          hip_ops::shortconv4_decode_verify_batch_host(
              v_raw.data(), v_conv_out.data(), lw.v_conv, nullptr, kv_dim,
              ve.visit_idx, dec_spans, *sconv_v_, trace_v_.get());
        }
        if (!pf_spans.empty()) {
          hip_ops::shortconv4_prefill_multi_host(
              k_raw.data(), k_conv_out.data(), lw.k_conv, nullptr, kv_dim,
              ve.visit_idx, pf_spans, *sconv_k_);
          hip_ops::shortconv4_prefill_multi_host(
              v_raw.data(), v_conv_out.data(), lw.v_conv, nullptr, kv_dim,
              ve.visit_idx, pf_spans, *sconv_v_);
        }
        k_for_kv = k_conv_out.data();
        v_for_kv = v_conv_out.data();
      }

      hip_ops::QrkvConfig qrkv_cfg{};
      qrkv_cfg.n_q_heads = H;
      qrkv_cfg.n_kv_heads = KV;
      qrkv_cfg.head_dim = hd;
      qrkv_cfg.d_rel = arch_.d_rel;
      qrkv_cfg.rel_extent = arch_.rel_extent;
      qrkv_cfg.rms_eps = arch_.rms_eps;
      qrkv_cfg.qk_l2_clip = arch_.qk_l2_clip;
      qrkv_cfg.rel_l2_clip = arch_.rel_l2_clip;
      qrkv_cfg.is_global = !ve.is_swa;
      qrkv_cfg.visit_pool_idx = ve.pool_visit_idx;
      hip_ops::qrkv_norm_clip_store_host(
          qrkv_cfg, row_meta, q_raw.data(), k_for_kv, v_for_kv, r_in_ptr,
          nullptr, nullptr, nullptr, nullptr, nullptr,
          q_normed.data(), r_out_ptr, nullptr, kv_mgr_.get());

      hip_attn::VellumAttentionConfig attn_cfg{};
      attn_cfg.n_q_heads = H;
      attn_cfg.n_kv_heads = KV;
      attn_cfg.head_dim = hd;
      attn_cfg.swa_window = arch_.swa_window;
      attn_cfg.swa_ring_tokens = arch_.swa_ring;
      attn_cfg.d_rel = arch_.d_rel;
      attn_cfg.rel_extent = arch_.rel_extent;
      attn_cfg.is_global = !ve.is_swa;
      attn_cfg.visit_pool_idx = ve.pool_visit_idx;
      std::vector<float> sink_all;
      const float* sink_ptr = nullptr;
      if (lw.sink_logits) {
        sink_all.resize(static_cast<size_t>(M * H));
        for (int32_t m = 0; m < M; ++m) {
          std::memcpy(sink_all.data() + static_cast<size_t>(m * H),
                      lw.sink_logits, static_cast<size_t>(H) * sizeof(float));
        }
        sink_ptr = sink_all.data();
      }
      hip_attn::flash_attn_mixed_frame_host(
          attn_cfg, frame, q_normed.data(), *kv_mgr_, nullptr,
          r_out_ptr, lw.rel_bias, sink_ptr, gate_ptr, /*global_splits=*/4, attn_out.data());

      hip_gemm_moe::host_bf16_linear(lw.w_o, attn_out.data(), nullptr, o_proj.data(), M, D, q_dim);
      const float* attn_res_add = o_proj.data();
      if (lw.post_attn_conv) {
        if (!dec_spans.empty()) {
          hip_ops::shortconv4_decode_verify_batch_host(
              o_proj.data(), post_conv.data(), lw.post_attn_conv, nullptr, D,
              ve.visit_idx, dec_spans, *sconv_post_attn_, trace_post_attn_.get());
        }
        if (!pf_spans.empty()) {
          hip_ops::shortconv4_prefill_multi_host(
              o_proj.data(), post_conv.data(), lw.post_attn_conv, nullptr, D,
              ve.visit_idx, pf_spans, *sconv_post_attn_);
        }
        attn_res_add = post_conv.data();
      }
      for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += attn_res_add[i];

      hip_ops::rmsnorm_host(hidden.data(), lw.ffn_norm, norm_buf.data(), M, D, arch_.rms_eps);
      hip_gemm_moe::host_bf16_linear(
          lw.w_router, norm_buf.data(), nullptr, router_logits.data(), M, arch_.n_experts, D);
      if (!hip_gemm_moe::host_router_top8_sigmoid_bias(
              router_logits.data(), lw.router_bias, topk_ids.data(), topk_weights.data(), M,
              hip_gemm_moe::RouterConfig{arch_.n_experts, arch_.top_k, arch_.route_scale})) {
        err = "VellumHipEngine: router failed";
        return false;
      }
      const auto plan = hip_gemm_moe::host_build_expert_buckets(
          topk_ids.data(), M, arch_.n_experts, arch_.top_k, 16);
      hip_gemm_moe::MixAExpertLayerView moe_layer{};
      moe_layer.gu_fmt = lw.gu_fmt;
      moe_layer.dn_fmt = lw.dn_fmt;
      moe_layer.hidden = D;
      moe_layer.logical_inter = arch_.inter;
      moe_layer.stored_dn_inter = arch_.stored_down_inter;
      moe_layer.n_experts = arch_.n_experts;
      moe_layer.top_k = arch_.top_k;
      moe_layer.gu_base = lw.gu_exps;
      moe_layer.gu_expert_stride = lw.gu_expert_stride;
      moe_layer.dn_base = lw.dn_exps;
      moe_layer.dn_expert_stride = lw.dn_expert_stride;
      moe_layer.iq2s_cb = iq2s_cb_;
      moe_layer.iq3s_cb = iq3s_cb_;
      if (!hip_gemm_moe::host_moe_grouped_w13_situ_w2_reduce(
              moe_layer, norm_buf.data(), topk_weights.data(), plan, moe_out.data())) {
        err = "VellumHipEngine: grouped MoE failed";
        return false;
      }
      const float* ffn_res_add = moe_out.data();
      if (lw.post_ffn_conv) {
        if (!dec_spans.empty()) {
          hip_ops::shortconv4_decode_verify_batch_host(
              moe_out.data(), post_conv.data(), lw.post_ffn_conv, nullptr, D,
              ve.visit_idx, dec_spans, *sconv_post_ffn_, trace_post_ffn_.get());
        }
        if (!pf_spans.empty()) {
          hip_ops::shortconv4_prefill_multi_host(
              moe_out.data(), post_conv.data(), lw.post_ffn_conv, nullptr, D,
              ve.visit_idx, pf_spans, *sconv_post_ffn_);
        }
        ffn_res_add = post_conv.data();
      }
      for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += ffn_res_add[i];

      if (dspark_loaded_ && out.capture_dspark_taps && synthetic_dspark_.has_value()) {
        for (size_t ti = 0; ti < kVellumDSparkTapCount; ++ti) {
          const int32_t target_v = dspark_arch_.tap_visits[ti] % std::max(1, arch_.n_visits);
          if (ve.visit_idx == target_v) {
            captured_taps[ti] = hidden;
            tap_captured[ti] = true;
          }
        }
      }
    }

    if (dspark_loaded_ && out.capture_dspark_taps && synthetic_dspark_.has_value() &&
        tap_captured[0] && tap_captured[1] && tap_captured[2] && tap_captured[3]) {
      for (int32_t m = 0; m < M; ++m) {
        const int32_t sl = row_meta[static_cast<size_t>(m)].slot;
        const int32_t pos = row_meta[static_cast<size_t>(m)].pos;
        if (sl >= 0 && static_cast<size_t>(sl) < dspark_slots_.size() &&
            pos < dspark_slots_[static_cast<size_t>(sl)].max_ctx) {
          const size_t off = static_cast<size_t>(m * D);
          (void)hip_dspark::host_scatter_dspark_context(
              *synthetic_dspark_, dspark_slots_[static_cast<size_t>(sl)], pos,
              {captured_taps[0].data() + off, captured_taps[1].data() + off,
               captured_taps[2].data() + off, captured_taps[3].data() + off});
        }
      }
    }

    const auto want_rows = hip_ops::build_want_logits_indices(frame);
    if (!want_rows.empty()) {
      hip_ops::final_norm_unembed_softcap_host(
          hidden.data(), M, want_rows, model.output_norm, model.output_weight,
          model.output_fmt, D, arch_.vocab_size, out.logits.data(),
          arch_.rms_eps, arch_.logit_softcap);
    }

    for (int32_t i = 0; i < frame.decode_owners; ++i) {
      const auto& d = frame.decode[static_cast<size_t>(i)];
      if (!kv_mgr_->advance_tokens(d.slot, d.first_pos + d.n_rows, err)) return false;
    }
    for (int32_t i = 0; i < frame.prefill_owners; ++i) {
      const auto& p = frame.prefill[static_cast<size_t>(i)];
      if (!kv_mgr_->advance_tokens(p.slot, p.first_pos + p.n_rows, err)) return false;
    }
    return true;
  }

  VellumHipInitOptions opts_{};
  VellumArchConfig arch_{};
  VellumDSparkConfig dspark_arch_{};
  VellumHipDeviceInfo dev_info_{};
  VellumDeviceUploadStats upload_stats_{};
  bool initialized_ = false;
  bool hip_device_active_ = false;
  bool model_loaded_ = false;
  bool dspark_loaded_ = false;

  std::span<const uint64_t, quant::kIq2SCodebookSize> iq2s_cb_ =
      quant::gguf_iq2s_format_codebook();
  std::span<const uint32_t, quant::kIq3SCodebookSize> iq3s_cb_ =
      quant::gguf_iq3s_format_codebook();

  std::vector<VisitEntry> visits_{};
  int32_t n_swa_visits_ = 0;
  int32_t n_global_visits_ = 0;
  hip_arena::KvRepackReceipt last_repack_receipt_{};

#if defined(ANNUL_HAS_CATALYST_AQL)
  using CatalystPrebakedSeq = catalyst::PrebakedAqlSequence;
  [[nodiscard]] bool cat_replay_prebaked(
      CatalystPrebakedSeq& seq, bool wait_completion, std::string& err) {
    return kfd_rt_->submit_prebaked(seq, wait_completion, err);
  }
  std::unique_ptr<catalyst::KfdRuntime> kfd_rt_{};
  catalyst::HsacoModule hsaco_mod_{};
  detail::CatalystKernelTable k_{};
  catalyst::KfdBuffer direct_kernarg_slab_{};
  detail::CatalystBurstBuilder* active_burst_ = nullptr;
#elif defined(ANNUL_HAS_CATALYST_CUDA)
  using CatalystPrebakedSeq = catalyst_cuda::PrebakedCudaSequence;
  [[nodiscard]] bool cat_replay_prebaked(
      CatalystPrebakedSeq& seq, bool wait_completion, std::string& err) {
    return cuda_rt_->replay_sequence(seq, wait_completion, err);
  }
  std::unique_ptr<catalyst_cuda::CudaRuntime> cuda_rt_{};
  catalyst_cuda::CudaModule cuda_mod_{};
  detail::CatalystKernelTable k_{};
  int direct_kernarg_slab_ = 0;
  detail::CatalystBurstBuilder* active_burst_ = nullptr;
#endif

  std::unique_ptr<hip_arena::UmaSlabArena> uma_arena_{};
  std::unique_ptr<hip_arena::VellumPagedKvManager> kv_mgr_{};
  std::unique_ptr<hip_arena::VellumShortConvHistoryPool> sconv_k_{};
  std::unique_ptr<hip_arena::VellumShortConvHistoryPool> sconv_v_{};
  std::unique_ptr<hip_arena::VellumShortConvHistoryPool> sconv_post_attn_{};
  std::unique_ptr<hip_arena::VellumShortConvHistoryPool> sconv_post_ffn_{};
  std::unique_ptr<hip_ops::ShortConvVisitTrace> trace_k_{};
  std::unique_ptr<hip_ops::ShortConvVisitTrace> trace_v_{};
  std::unique_ptr<hip_ops::ShortConvVisitTrace> trace_post_attn_{};
  std::unique_ptr<hip_ops::ShortConvVisitTrace> trace_post_ffn_{};

  hip_arena::VellumGraphCache<void*> forward_graph_cache_{64};
  uintptr_t next_graph_id_ = 1;

  hip_arena::UmaSlice dev_iq2s_cb_{};
  hip_arena::UmaSlice dev_iq3s_cb_{};
  DeviceModelWeights dev_model_{};
  DeviceDSparkWeights dev_dspark_{};
  DeviceKvState dev_kv_{};
  DeviceScratchState dev_scratch_{};

#if defined(ANNUL_HAS_CATALYST_AQL)
  hip_arena::VellumGraphCache<catalyst::PrebakedAqlSequence*> cat_fwd_graph_cache_{
      64, [this](catalyst::PrebakedAqlSequence* seq) {
        if (!seq) return;
        if (kfd_rt_ && kfd_rt_->is_initialized()) {
          std::string sync_err;
          (void)kfd_rt_->synchronize(sync_err);
          kfd_rt_->free_buffer(seq->owned_kernarg_slab);
        }
        delete seq;
      }};
  hip_arena::VellumGraphCache<catalyst::PrebakedAqlSequence*> cat_dspark_graph_cache_{
      64, [this](catalyst::PrebakedAqlSequence* seq) {
        if (!seq) return;
        if (kfd_rt_ && kfd_rt_->is_initialized()) {
          std::string sync_err;
          (void)kfd_rt_->synchronize(sync_err);
          kfd_rt_->free_buffer(seq->owned_kernarg_slab);
        }
        delete seq;
      }};
  catalyst::CatalystGov catalyst_gov_{};
#elif defined(ANNUL_HAS_CATALYST_CUDA)
  hip_arena::VellumGraphCache<catalyst_cuda::PrebakedCudaSequence*> cat_fwd_graph_cache_{
      64, [this](catalyst_cuda::PrebakedCudaSequence* seq) {
        if (!seq) return;
        if (cuda_rt_ && cuda_rt_->is_initialized()) {
          std::string sync_err;
          (void)cuda_rt_->synchronize(sync_err);
          cuda_rt_->destroy_sequence(*seq);
        }
        delete seq;
      }};
  hip_arena::VellumGraphCache<catalyst_cuda::PrebakedCudaSequence*> cat_dspark_graph_cache_{
      64, [this](catalyst_cuda::PrebakedCudaSequence* seq) {
        if (!seq) return;
        if (cuda_rt_ && cuda_rt_->is_initialized()) {
          std::string sync_err;
          (void)cuda_rt_->synchronize(sync_err);
          cuda_rt_->destroy_sequence(*seq);
        }
        delete seq;
      }};
#endif

#if ANNUL_VELLUM_LEGACY_HIP
  hipStream_t hip_stream_ = nullptr;
  hip_arena::VellumGraphCache<hipGraphExec_t> hip_fwd_graph_cache_{
      64, [](hipGraphExec_t e) { if (e) (void)hipGraphExecDestroy(e); }};
  hip_arena::VellumGraphCache<hipGraphExec_t> hip_dspark_graph_cache_{
      64, [](hipGraphExec_t e) { if (e) (void)hipGraphExecDestroy(e); }};
#endif

  std::unique_ptr<GgufDocument> model_doc_{};
  std::unique_ptr<VellumModelWeights> gguf_model_{};

  std::unique_ptr<GgufDocument> dspark_doc_{};
  std::unique_ptr<VellumDSparkWeights> gguf_dspark_{};

  std::optional<VellumSyntheticModelSpec> synthetic_model_{};
  std::optional<hip_dspark::DSparkWeightsView> synthetic_dspark_{};
  std::vector<hip_dspark::DSparkSlotContext> dspark_slots_{};
  hip_dspark::DSparkBatchRunner dspark_runner_{64};
};

[[nodiscard]] inline std::unique_ptr<VellumHipBackend> make_vellum_hip_engine() {
  return std::make_unique<VellumHipEngine>();
}

#endif  // !defined(VELLUM_DEVICE_KERNELS_ONLY)

#if defined(VELLUM_GPU_LAUNCH)
#undef VELLUM_GPU_LAUNCH
#endif
#undef ANNUL_VELLUM_HAS_GPU
#undef ANNUL_VELLUM_LEGACY_HIP

}  // namespace kps::keel
