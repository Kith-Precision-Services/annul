// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 AMD AMDGPU (gfx1151 / gfx1201 Wave32) Device Kernels for Dory 2.0 (Dory2ForCausalLM).
// Compiled strictly offline (`clang++ -x hip --offload-device-only --no-gpu-bundle-output
// --offload-arch=gfx1151|gfx1201 -O3 -std=c++20`) and loaded directly via Catalyst-AQL (/dev/kfd).
// Zero ROCm/HIP host runtime headers or shared libraries.

#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>

#include "kps/keel/turboquant_kv.hpp"

#if !defined(DORY2_NO_PIXTRAL_KERNELS)
#include "kps/keel/gpu_compat.hpp"

namespace kps::keel::hearth_kernels {

__device__ __forceinline__ uint16_t dev_ld_u16(const uint8_t* p) noexcept {
  uint16_t v;
  __builtin_memcpy(&v, p, 2);
  return v;
}

__device__ __forceinline__ float dev_f16_to_f32(uint16_t bits) noexcept {
  kps::keel::gpu_compat::fp16_t h;
  __builtin_memcpy(&h, &bits, 2);
  return static_cast<float>(h);
}

__device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) noexcept {
  return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t dev_f32_to_bf16_rn(float x) noexcept {
  const uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
  const uint32_t lsb = (u >> 16u) & 1u;
  return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16u);
}

__device__ __forceinline__ kps::keel::gpu_compat::bf16_vec16_t dev_ld_bf16_frag16(
    const uint16_t* aligned_lds) noexcept {
  kps::keel::gpu_compat::bf16_vec16_t frag{};
  const uint4* p4 = reinterpret_cast<const uint4*>(aligned_lds);
  const uint4 tmp[2] = {p4[0], p4[1]};
  __builtin_memcpy(&frag, tmp, 32);
  return frag;
}

}  // namespace kps::keel::hearth_kernels

#include "kps/keel/muse_vision_kernels.hpp"
#include "kps/keel/pixtral_vision_kernels.hpp"
#endif  // !defined(DORY2_NO_PIXTRAL_KERNELS)

#if defined(__gfx1200__) || defined(__gfx1201__)
#define DORY2_AMD_GFX12 1
#else
#define DORY2_AMD_GFX12 0
#endif

namespace {

constexpr int kDoryHidden = 3072;
constexpr int kDoryGdpKeyHeads = 8;
constexpr int kDoryGdpKeyDim = 64;
constexpr int kDoryGdpValueHeads = 96;
constexpr int kDoryGdpValueDim = 32;
constexpr int kDoryGdpUpdates = 3;
constexpr int kDoryGdpGroupSize = 12;
constexpr int kDoryAttnQHeads = 24;
constexpr int kDoryAttnKvHeads = 8;
constexpr int kDoryAttnHeadDim = 128;

// Dory 2.0 BlendQ KV layout constants (exact match to dory2_stock_sequence.hpp):
//   K (TQ8): 8 * 128 B int8 payload + 8 * 2 B FP16 scales at offset 1024 = 1040 B/tok
//   V (TQ4): 8 *  64 B nibbles      + 8 * 2 B FP16 scales at offset  512 =  528 B/tok
constexpr uint32_t kDoryTq8KScaleOff = 1024u;
constexpr uint32_t kDoryTq8KRowBytes = 1040u;
constexpr uint32_t kDoryTq4VScaleOff = 512u;
constexpr uint32_t kDoryTq4VRowBytes = 528u;

using fp16_vec8_t = _Float16 __attribute__((ext_vector_type(8)));
using fp16_vec16_t = _Float16 __attribute__((ext_vector_type(16)));
using bf16_vec8_t = short __attribute__((ext_vector_type(8)));
using bf16_vec16_t = short __attribute__((ext_vector_type(16)));
using f32_vec8_t = float __attribute__((ext_vector_type(8)));
using i32_vec2_t = int32_t __attribute__((ext_vector_type(2)));
using i32_vec4_t = int32_t __attribute__((ext_vector_type(4)));
using i32_vec8_t = int32_t __attribute__((ext_vector_type(8)));

#if DORY2_AMD_GFX12
using fp16_wmma_frag_t = fp16_vec8_t;
using bf16_wmma_frag_t = bf16_vec8_t;
using iu8_wmma_frag_t = i32_vec2_t;
#else
using fp16_wmma_frag_t = fp16_vec16_t;
using bf16_wmma_frag_t = bf16_vec16_t;
using iu8_wmma_frag_t = i32_vec4_t;
#endif

// Wave32 16x16x16 WMMA C/D row index mapping (matches kps::keel::gpu_compat::wmma_row_off):
//   - RDNA3/3.5 (gfx11xx): row = 2*k + (lane >> 4), col = lane & 15
//   - RDNA4     (gfx12xx): row = (lane >> 4)*8 + k, col = lane & 15
__device__ __forceinline__ uint32_t dory_wmma_row_off(uint32_t lhi, uint32_t k) noexcept {
#if DORY2_AMD_GFX12
  return (lhi << 3u) + k;
#else
  return (k << 1u) + lhi;
#endif
}

__device__ __forceinline__ fp16_wmma_frag_t ld_fp16_wmma_frag(
    const _Float16* p, uint32_t lhi) noexcept {
#if DORY2_AMD_GFX12
  fp16_vec8_t v;
  __builtin_memcpy(&v, p + (lhi << 3u), 16);
  return v;
#else
  (void)lhi;
  fp16_vec16_t v;
  __builtin_memcpy(&v, p, 32);
  return v;
#endif
}

__device__ __forceinline__ f32_vec8_t dory_wmma_f16(
    fp16_wmma_frag_t a, fp16_wmma_frag_t b, f32_vec8_t c) noexcept {
#if DORY2_AMD_GFX12
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#endif
}

__device__ __forceinline__ bf16_wmma_frag_t ld_bf16_wmma_frag(
    const uint16_t* p, uint32_t lhi) noexcept {
#if DORY2_AMD_GFX12
  bf16_vec8_t v;
  __builtin_memcpy(&v, p + (lhi << 3u), 16);
  return v;
#else
  (void)lhi;
  bf16_vec16_t v;
  __builtin_memcpy(&v, p, 32);
  return v;
#endif
}

__device__ __forceinline__ f32_vec8_t dory_wmma_bf16(
    bf16_wmma_frag_t a, bf16_wmma_frag_t b, f32_vec8_t c) noexcept {
#if DORY2_AMD_GFX12
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#endif
}

__device__ __forceinline__ iu8_wmma_frag_t ld_iu8_wmma_frag(
    const uint4* p, uint32_t lhi) noexcept {
#if DORY2_AMD_GFX12
  const uint2 u = reinterpret_cast<const uint2*>(p)[lhi];
  return i32_vec2_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y)};
#else
  (void)lhi;
  const uint4 u = *p;
  return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                    static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
#endif
}

__device__ __forceinline__ i32_vec8_t dory_wmma_iu8(
    iu8_wmma_frag_t a, iu8_wmma_frag_t b, i32_vec8_t c) noexcept {
#if DORY2_AMD_GFX12
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#endif
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t h) noexcept {
  return __uint_as_float(static_cast<uint32_t>(h) << 16u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) noexcept {
  const uint32_t u = __float_as_uint(x);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  const uint32_t lsb = (u >> 16u) & 1u;
  return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) noexcept {
  _Float16 v;
  __builtin_memcpy(&v, &h, 2);
  return static_cast<float>(v);
}

__device__ __forceinline__ uint16_t f32_to_fp16_bits(float x) noexcept {
  _Float16 v = static_cast<_Float16>(x);
  uint16_t h;
  __builtin_memcpy(&h, &v, 2);
  return h;
}

__device__ __forceinline__ float dory_silu(float x) noexcept {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dory_sigmoid(float x) noexcept {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dory_softplus(float x) noexcept {
  return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ int32_t dory_dot4_i8(uint32_t a, uint32_t b, int32_t c) noexcept {
  return __builtin_amdgcn_sudot4(
      true, static_cast<int32_t>(a), true, static_cast<int32_t>(b), c, false);
}

__device__ __forceinline__ float warp_reduce_sum(float val) noexcept {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor(val, offset, 32);
  }
  return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) noexcept {
  __shared__ float s_warp[32];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  val = warp_reduce_sum(val);
  if (lane == 0) s_warp[wid] = val;
  __syncthreads();
  const int n_warps = static_cast<int>((blockDim.x + 31u) >> 5u);
  val = (static_cast<int>(threadIdx.x) < n_warps) ? s_warp[lane] : 0.0f;
  if (wid == 0) val = warp_reduce_sum(val);
  if (threadIdx.x == 0) s_warp[0] = val;
  __syncthreads();
  return s_warp[0];
}

// Shared Q8_0 (34B/block: fp16 scale + 32 int8s) aligned 32-bit unpack helper.
__device__ __forceinline__ void dory_q8_0_unpack_block(
    const uint8_t* __restrict__ w_q8,
    size_t blk_idx,
    bool odd_half,
    uint4& q_lo,
    uint4& q_hi,
    float& out_dw) noexcept {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(w_q8 + blk_idx * 34ull);
  const uint32_t* w32 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t{3u});
  const uint32_t w0 = w32[0];
  const uint16_t d_bits = odd_half ? static_cast<uint16_t>(w0 >> 16u)
                                   : static_cast<uint16_t>(w0 & 0xFFFFu);
  out_dw = fp16_bits_to_f32(d_bits);
  const uint32_t u1 = w32[1], u2 = w32[2], u3 = w32[3], u4 = w32[4];
  const uint32_t u5 = w32[5], u6 = w32[6], u7 = w32[7], u8 = w32[8];
  if (odd_half) {
    q_lo = make_uint4(u1, u2, u3, u4);
    q_hi = make_uint4(u5, u6, u7, u8);
  } else {
    q_lo = make_uint4(__builtin_amdgcn_alignbit(u1, w0, 16u),
                      __builtin_amdgcn_alignbit(u2, u1, 16u),
                      __builtin_amdgcn_alignbit(u3, u2, 16u),
                      __builtin_amdgcn_alignbit(u4, u3, 16u));
    q_hi = make_uint4(__builtin_amdgcn_alignbit(u5, u4, 16u),
                      __builtin_amdgcn_alignbit(u6, u5, 16u),
                      __builtin_amdgcn_alignbit(u7, u6, 16u),
                      __builtin_amdgcn_alignbit(u8, u7, 16u));
  }
}

__device__ __forceinline__ int32_t dory_q8_0_dot_block(
    const uint8_t* __restrict__ w_q8,
    size_t blk_idx,
    bool odd_half,
    const uint4& x_lo,
    const uint4& x_hi,
    float& out_dw) noexcept {
  uint4 q_lo, q_hi;
  dory_q8_0_unpack_block(w_q8, blk_idx, odd_half, q_lo, q_hi, out_dw);
  int32_t isum = 0;
  isum = dory_dot4_i8(q_lo.x, x_lo.x, isum);
  isum = dory_dot4_i8(q_lo.y, x_lo.y, isum);
  isum = dory_dot4_i8(q_lo.z, x_lo.z, isum);
  isum = dory_dot4_i8(q_lo.w, x_lo.w, isum);
  isum = dory_dot4_i8(q_hi.x, x_hi.x, isum);
  isum = dory_dot4_i8(q_hi.y, x_hi.y, isum);
  isum = dory_dot4_i8(q_hi.z, x_hi.z, isum);
  isum = dory_dot4_i8(q_hi.w, x_hi.w, isum);
  return isum;
}

// SUH sign-flip + FWHT-128 matching kps::keel::muse_exl3 / muse_fitq2 wire contract.
__device__ __forceinline__ float suh_sign_at(const uint8_t* __restrict__ bits, int32_t idx) noexcept {
  const uint8_t b = bits[idx >> 3];
  return ((b >> (idx & 7)) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void fwht128_warp(float4& v, int32_t lane) noexcept {
  {
    const float a0 = v.x, a1 = v.y, a2 = v.z, a3 = v.w;
    v.x = a0 + a1;
    v.y = a0 - a1;
    v.z = a2 + a3;
    v.w = a2 - a3;
  }
  {
    const float b0 = v.x, b1 = v.y, b2 = v.z, b3 = v.w;
    v.x = b0 + b2;
    v.y = b1 + b3;
    v.z = b0 - b2;
    v.w = b1 - b3;
  }
#pragma unroll
  for (int32_t mask = 1; mask <= 16; mask <<= 1) {
    const float px = __shfl_xor(v.x, mask, 32);
    const float py = __shfl_xor(v.y, mask, 32);
    const float pz = __shfl_xor(v.z, mask, 32);
    const float pw = __shfl_xor(v.w, mask, 32);
    if ((lane & mask) != 0) {
      v.x = px - v.x;
      v.y = py - v.y;
      v.z = pz - v.z;
      v.w = pw - v.w;
    } else {
      v.x = v.x + px;
      v.y = v.y + py;
      v.z = v.z + pz;
      v.w = v.w + pw;
    }
  }
  constexpr float kInvSqrt128 = 0.08838834764831844f;
  v.x *= kInvSqrt128;
  v.y *= kInvSqrt128;
  v.z *= kInvSqrt128;
  v.w *= kInvSqrt128;
}

__device__ __forceinline__ uint32_t fitq2_ring_u32(
    const uint32_t* __restrict__ words,
    uint32_t W,
    uint32_t start_bit) noexcept {
  const uint32_t w0 = start_bit >> 5;
  const uint32_t bo = start_bit & 31u;
  if (bo == 0u) return words[w0];
  const uint32_t w1 = (w0 + 1u == W) ? 0u : (w0 + 1u);
  return __builtin_amdgcn_alignbit(words[w0], words[w1], 32u - bo);
}

// Bit-exact mirror of kps::keel::muse_kernels::muse_fitq2_decode_step_i8x4.
template <int CODE_ID>
__device__ __forceinline__ uint32_t fitq2_decode_step_i8x4(
    const uint32_t* __restrict__ tile_w,
    uint32_t r,
    uint32_t p) noexcept {
  const uint32_t t = (r << 2) | p;
  if constexpr (CODE_ID == 3 || CODE_ID == 4 || CODE_ID == 5) {
    const uint32_t end_bit = (t + 1u) * 6u;
    const uint32_t start_bit = (end_bit >= 24u) ? (end_bit - 24u) : (end_bit + 360u);
    const uint32_t x_c = fitq2_ring_u32(tile_w, 12u, start_bit) >> 8u;
    const uint32_t k0 = (p == 0u) ? 0xA4B0A0D3u : (p == 1u) ? 0x56A38BFBu : (p == 2u) ? 0x67BC822Du : 0xED744423u;
    const uint32_t A = x_c * k0;
    const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
    if constexpr (CODE_ID == 3) {
      const uint32_t f = (tile_w[12u + r] >> (p << 1u)) & 0x03030303u;
      const uint32_t u = c + (f << 2u);
      return (u + 0x6B6B6B6Bu) ^ 0x80808080u;
    } else if constexpr (CODE_ID == 5) {
      const uint32_t fw = tile_w[12u + (r << 1u) + (p >> 1u)];
      const uint32_t f = (fw >> ((p & 1u) << 2u)) & 0x0F0F0F0Fu;
      const uint32_t u = c + (f << 2u);
      return (u + 0x53535353u) ^ 0x80808080u;
    } else {
      return (c + 0x71717171u) ^ 0x80808080u;
    }
  } else {
    constexpr uint32_t kS = (CODE_ID == 0) ? 8u : (CODE_ID == 1) ? 10u : 12u;
    constexpr uint32_t W = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : 24u;
    constexpr uint32_t kTotalBits = 64u * kS;
    const uint32_t end_bit = (t + 1u) * kS;
    const uint32_t start_bit = (end_bit >= 32u) ? (end_bit - 32u) : (end_bit + (kTotalBits - 32u));
    const uint32_t st = fitq2_ring_u32(tile_w, W, start_bit);
    const uint32_t kt = (p == 0u) ? 0x229C08B7u : (p == 1u) ? 0x1721C301u : (p == 2u) ? 0x1CBE79B1u : 0xEF93FDEDu;
    const uint32_t r1 = st * kt;
    const uint32_t t0 = r1 & 0x87878787u;
    const uint32_t u = ((t0 << 4u) | t0) + r1;
    return u ^ 0x80808080u;
  }
}

// Decode a pair of adjacent 4-weight steps (p0 = 2*half, p1 = p0 + 1) sharing fine-refinement word loads.
template <int CODE_ID>
__device__ __forceinline__ void fitq2_decode_pair_i8x4(
    const uint32_t* __restrict__ tile_w,
    uint32_t r,
    uint32_t p0,
    uint32_t& out_w0,
    uint32_t& out_w1) noexcept {
  if constexpr (CODE_ID == 3 || CODE_ID == 5) {
    const uint32_t t0 = (r << 2u) | p0;
    const uint32_t t1 = t0 + 1u;
    const uint32_t eb0 = (t0 + 1u) * 6u;
    const uint32_t eb1 = (t1 + 1u) * 6u;
    const uint32_t sb0 = (eb0 >= 24u) ? (eb0 - 24u) : (eb0 + 360u);
    const uint32_t sb1 = (eb1 >= 24u) ? (eb1 - 24u) : (eb1 + 360u);
    const uint32_t xc0 = fitq2_ring_u32(tile_w, 12u, sb0) >> 8u;
    const uint32_t xc1 = fitq2_ring_u32(tile_w, 12u, sb1) >> 8u;
    const uint32_t k0 = (p0 == 0u) ? 0xA4B0A0D3u : 0x67BC822Du;
    const uint32_t k1 = (p0 == 0u) ? 0x56A38BFBu : 0xED744423u;
    const uint32_t A0 = xc0 * k0;
    const uint32_t A1 = xc1 * k1;
    const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4u) & 0x0F0F0F0Fu);
    const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4u) & 0x0F0F0F0Fu);
    if constexpr (CODE_ID == 5) {
      // T5p5: load fine-refinement word ONCE for both p0 and p1!
      const uint32_t fw = tile_w[12u + (r << 1u) + (p0 >> 1u)];
      const uint32_t f0 = fw & 0x0F0F0F0Fu;
      const uint32_t f1 = (fw >> 4u) & 0x0F0F0F0Fu;
      out_w0 = ((c0 + (f0 << 2u)) + 0x53535353u) ^ 0x80808080u;
      out_w1 = ((c1 + (f1 << 2u)) + 0x53535353u) ^ 0x80808080u;
    } else {
      // T3p5: load fine-refinement word ONCE for both p0 and p1!
      const uint32_t fw = tile_w[12u + r];
      const uint32_t f0 = (fw >> (p0 << 1u)) & 0x03030303u;
      const uint32_t f1 = (fw >> ((p0 + 1u) << 1u)) & 0x03030303u;
      out_w0 = ((c0 + (f0 << 2u)) + 0x6B6B6B6Bu) ^ 0x80808080u;
      out_w1 = ((c1 + (f1 << 2u)) + 0x6B6B6B6Bu) ^ 0x80808080u;
    }
  } else {
    out_w0 = fitq2_decode_step_i8x4<CODE_ID>(tile_w, r, p0);
    out_w1 = fitq2_decode_step_i8x4<CODE_ID>(tile_w, r, p0 + 1u);
  }
}

template <int CODE_ID>
__device__ __forceinline__ iu8_wmma_frag_t fitq2_decode_wmma_frag(
    const uint32_t* __restrict__ tile_w,
    uint32_t r,
    uint32_t lhi) noexcept {
#if DORY2_AMD_GFX12
  uint32_t w0, w1;
  fitq2_decode_pair_i8x4<CODE_ID>(tile_w, r, lhi << 1u, w0, w1);
  return i32_vec2_t{static_cast<int32_t>(w0), static_cast<int32_t>(w1)};
#else
  (void)lhi;
  uint32_t w0, w1, w2, w3;
  fitq2_decode_pair_i8x4<CODE_ID>(tile_w, r, 0u, w0, w1);
  fitq2_decode_pair_i8x4<CODE_ID>(tile_w, r, 2u, w2, w3);
  return i32_vec4_t{static_cast<int32_t>(w0), static_cast<int32_t>(w1),
                    static_cast<int32_t>(w2), static_cast<int32_t>(w3)};
#endif
}

template <int CODE_ID>
__device__ __forceinline__ float fitq2_eval_row_superblocks(
    const uint32_t* __restrict__ row_tiles,
    const int8_t* __restrict__ x_q8_row,
    const float2* __restrict__ x_ds_row,
    uint32_t n_ksup,
    uint32_t wave,
    uint32_t l16,
    uint32_t lhi,
    float k_bias) noexcept {
  constexpr uint32_t kTW =
      (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u
      : (CODE_ID == 3) ? 28u : (CODE_ID == 4) ? 12u : 44u;
  const uint32_t p0 = lhi << 1u;
  float acc = 0.0f;
  for (uint32_t ks = wave; ks < n_ksup; ks += 8u) {
    int32_t isum = 0;
    const uint32_t* ks_tiles = row_tiles + static_cast<size_t>(ks) * 8u * kTW;
    const int8_t* xk = x_q8_row + static_cast<size_t>(ks << 7u);
#pragma unroll 1
    for (uint32_t ti = 0u; ti < 8u; ++ti) {
      const uint32_t* tw = ks_tiles + static_cast<size_t>(ti) * kTW;
      uint32_t w0, w1;
      fitq2_decode_pair_i8x4<CODE_ID>(tw, l16, p0, w0, w1);
      const uint2 xv = *reinterpret_cast<const uint2*>(xk + (ti << 4u) + (lhi << 3u));
      isum = dory_dot4_i8(w0, xv.x, isum);
      isum = dory_dot4_i8(w1, xv.y, isum);
    }
    const float2 ds = x_ds_row[ks];
    acc = fmaf(ds.x, static_cast<float>(isum), acc);
    if (lhi == 0u && k_bias != 0.0f) {
      acc = fmaf(k_bias, ds.y, acc);
    }
  }
  return acc;
}

}  // namespace

extern "C" {

// ---------------------------------------------------------------------------
// 0. In-Burst GPU Buffer Utility Kernels (MTYPE_NC-safe, zero host stalls)
// ---------------------------------------------------------------------------

// Copy n floats from src to dst inside an AQL burst.
// Grid: (ceil(n / 1024), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_copy_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t n) {
  const uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t base = i4 << 2u;
  if (base + 4u <= n) {
    reinterpret_cast<float4*>(dst)[i4] = reinterpret_cast<const float4*>(src)[i4];
  } else {
    for (uint32_t i = base; i < n; ++i) dst[i] = src[i];
  }
}

// Zero n floats inside an AQL burst.
// Grid: (ceil(n / 1024), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_zero_f32(
    float* __restrict__ dst,
    uint32_t n) {
  const uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t base = i4 << 2u;
  if (base + 4u <= n) {
    reinterpret_cast<float4*>(dst)[i4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  } else {
    for (uint32_t i = base; i < n; ++i) dst[i] = 0.0f;
  }
}

// ---------------------------------------------------------------------------
// 1. Conversion & Linear Projection Kernels (BF16 GEMV/WMMA, Q8_0, FTQ2)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) k_dory2_f32_to_bf16(
    const float* __restrict__ x,
    uint16_t* __restrict__ y_hi,
    uint16_t* __restrict__ y_lo,
    uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v = x[i];
    const uint16_t hi = f32_to_bf16_bits(v);
    y_hi[i] = hi;
    y_lo[i] = f32_to_bf16_bits(v - bf16_bits_to_f32(hi));
  }
}

// Vectorized uint4 (8x BF16 = 16B) 2-row-per-wave GEMV (reuses X registers 2x!).
// 4 waves/block = 8 output rows/block. Grid: (ceil(rows/8), batch, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemv_bf16(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row0 = (blockIdx.x * 4u + wid) * 2u;
  const uint32_t m = blockIdx.y;
  if (row0 >= rows || m >= batch) return;
  const bool has1 = (row0 + 1u < rows);

  const uint16_t* w_row0 = w_bf16 + static_cast<size_t>(row0) * cols;
  const uint16_t* w_row1 = has1 ? (w_row0 + cols) : w_row0;
  const float* x_row = x + static_cast<size_t>(m) * cols;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  if ((cols & 7u) == 0u) {
    const uint32_t n_vec = cols >> 3u;
    const uint4* wv0 = reinterpret_cast<const uint4*>(w_row0);
    const uint4* wv1 = reinterpret_cast<const uint4*>(w_row1);
    const float4* x_vec = reinterpret_cast<const float4*>(x_row);
    for (uint32_t v = lane; v < n_vec; v += 32u) {
      const float4 x0 = x_vec[v * 2u];
      const float4 x1 = x_vec[v * 2u + 1u];
      const uint4 p0 = wv0[v];
      acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.x & 0xFFFFu)), x0.x, acc0);
      acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.x >> 16u)), x0.y, acc0);
      acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.y & 0xFFFFu)), x0.z, acc0);
      acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.y >> 16u)), x0.w, acc0);
      acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.z & 0xFFFFu)), x1.x, acc0);
      acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.z >> 16u)), x1.y, acc0);
      acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.w & 0xFFFFu)), x1.z, acc0);
      acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.w >> 16u)), x1.w, acc0);
      if (has1) {
        const uint4 p1 = wv1[v];
        acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.x & 0xFFFFu)), x0.x, acc1);
        acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.x >> 16u)), x0.y, acc1);
        acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.y & 0xFFFFu)), x0.z, acc1);
        acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.y >> 16u)), x0.w, acc1);
        acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.z & 0xFFFFu)), x1.x, acc1);
        acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.z >> 16u)), x1.y, acc1);
        acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.w & 0xFFFFu)), x1.z, acc1);
        acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.w >> 16u)), x1.w, acc1);
      }
    }
  } else {
    for (uint32_t k = lane; k < cols; k += 32u) {
      const float xv = x_row[k];
      acc0 = fmaf(bf16_bits_to_f32(w_row0[k]), xv, acc0);
      if (has1) acc1 = fmaf(bf16_bits_to_f32(w_row1[k]), xv, acc1);
    }
  }

  acc0 = warp_reduce_sum(acc0);
  if (has1) acc1 = warp_reduce_sum(acc1);
  if (lane == 0u) {
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    float* dst0 = y + static_cast<size_t>(m) * stride + col_offset + row0;
    if (bias != nullptr) acc0 += bias[row0];
    if (add_mode) *dst0 += acc0;
    else *dst0 = acc0;
    if (has1) {
      if (bias != nullptr) acc1 += bias[row0 + 1u];
      if (add_mode) dst0[1] += acc1;
      else dst0[1] = acc1;
    }
  }
}

// AMD RDNA3.5 / RDNA4 (gfx1151 / gfx1201) Wave32 BF16 WMMA GEMM for M >= 2.
// Uses exact 2-term BF16 activation split (x = x_hi + x_lo, ~15-bit precision) while loading
// W_bf16 once per tile, achieving < 5e-3 parity vs FP32 host oracle across 124 layers.
// Tile: BM=64, BN=64, BK=32; Block: 128 (4 waves: 2x2, each wave computes 32x32).
// Grid: (ceil(N/64), ceil(M/64), 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemm_bf16_wmma(
    const uint16_t* __restrict__ w_bf16,
    const uint16_t* __restrict__ x_hi_bf16,
    const uint16_t* __restrict__ x_lo_bf16,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  constexpr uint32_t kBM = 64u;
  constexpr uint32_t kBN = 64u;
  constexpr uint32_t kBK = 32u;
  constexpr uint32_t kPadStride = 40u;

  __shared__ uint16_t sA_hi[kBM][kPadStride];
  __shared__ uint16_t sA_lo[kBM][kPadStride];
  __shared__ uint16_t sB[kBN][kPadStride];

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;   // 0..3
  const uint32_t lane = tid & 31u;
  const uint32_t l16 = lane & 15u;
  const uint32_t lhi = lane >> 4u;
  const uint32_t wm = (wave >> 1u) * 32u;
  const uint32_t wn = (wave & 1u) * 32u;

  const uint32_t block_n = blockIdx.x * kBN;
  const uint32_t block_m = blockIdx.y * kBM;
  if (block_n >= N || block_m >= M) return;

  f32_vec8_t acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
  }

  // 128 threads load 64 rows x 32 cols = 2 halves of 16 uint16s per row.
  const uint32_t load_row = tid >> 1u;          // 0..63
  const uint32_t load_col = (tid & 1u) << 4u;   // 0 or 16

  for (uint32_t k0 = 0u; k0 < K; k0 += kBK) {
    // Load sA_hi & sA_lo
    {
      const uint32_t gm = block_m + load_row;
      const uint32_t gk = k0 + load_col;
      if (gm < M && gk + 16u <= K) {
        const size_t off = static_cast<size_t>(gm) * K + gk;
        const uint4* src_hi = reinterpret_cast<const uint4*>(x_hi_bf16 + off);
        const uint4* src_lo = reinterpret_cast<const uint4*>(x_lo_bf16 + off);
        uint4* dst_hi = reinterpret_cast<uint4*>(&sA_hi[load_row][load_col]);
        uint4* dst_lo = reinterpret_cast<uint4*>(&sA_lo[load_row][load_col]);
        dst_hi[0] = src_hi[0];
        dst_hi[1] = src_hi[1];
        dst_lo[0] = src_lo[0];
        dst_lo[1] = src_lo[1];
      } else {
#pragma unroll
        for (uint32_t c = 0u; c < 16u; ++c) {
          const bool ok = (gm < M && gk + c < K);
          const size_t off = static_cast<size_t>(gm) * K + gk + c;
          sA_hi[load_row][load_col + c] = ok ? x_hi_bf16[off] : 0u;
          sA_lo[load_row][load_col + c] = ok ? x_lo_bf16[off] : 0u;
        }
      }
    }
    // Load sB from W_bf16
    {
      const uint32_t gn = block_n + load_row;
      const uint32_t gk = k0 + load_col;
      if (gn < N && gk + 16u <= K) {
        const uint4* src_w = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(gn) * K + gk);
        uint4* dst_w = reinterpret_cast<uint4*>(&sB[load_row][load_col]);
        dst_w[0] = src_w[0];
        dst_w[1] = src_w[1];
      } else {
#pragma unroll
        for (uint32_t c = 0u; c < 16u; ++c) {
          sB[load_row][load_col + c] =
              (gn < N && gk + c < K) ? w_bf16[static_cast<size_t>(gn) * K + gk + c] : 0u;
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (uint32_t ks = 0u; ks < 2u; ++ks) {
      const uint32_t ko = ks * 16u;
      const bf16_wmma_frag_t b0 = ld_bf16_wmma_frag(&sB[wn + l16][ko], lhi);
      const bf16_wmma_frag_t b1 = ld_bf16_wmma_frag(&sB[wn + 16u + l16][ko], lhi);
#pragma unroll
      for (uint32_t i = 0u; i < 2u; ++i) {
        const bf16_wmma_frag_t ah = ld_bf16_wmma_frag(&sA_hi[wm + i * 16u + l16][ko], lhi);
        acc[i][0] = dory_wmma_bf16(ah, b0, acc[i][0]);
        acc[i][1] = dory_wmma_bf16(ah, b1, acc[i][1]);
        const bf16_wmma_frag_t al = ld_bf16_wmma_frag(&sA_lo[wm + i * 16u + l16][ko], lhi);
        acc[i][0] = dory_wmma_bf16(al, b0, acc[i][0]);
        acc[i][1] = dory_wmma_bf16(al, b1, acc[i][1]);
      }
    }
    __syncthreads();
  }

  const uint32_t stride = (out_stride > 0u) ? out_stride : N;
#pragma unroll
  for (uint32_t j = 0u; j < 2u; ++j) {
    const uint32_t out_n = block_n + wn + j * 16u + l16;
    if (out_n >= N) continue;
    const float bv = (bias != nullptr) ? bias[out_n] : 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 2u; ++i) {
#pragma unroll
      for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t out_m = block_m + wm + i * 16u + dory_wmma_row_off(lhi, k);
        if (out_m < M) {
          float* dst = y + static_cast<size_t>(out_m) * stride + col_offset + out_n;
          const float v = acc[i][j][k] + bv;
          if (add_mode) *dst += v;
          else *dst = v;
        }
      }
    }
  }
}

// Native Q8_0 (34 bytes per 32-element block) scalar fallback GEMV.
// Grid: (ceil(rows/4), batch, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemv_q8_0(
    const uint8_t* __restrict__ w_q8,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 4u + wid;
  const uint32_t m = blockIdx.y;
  if (row >= rows || m >= batch) return;

  const uint32_t blocks_per_row = cols >> 5u;
  const size_t row_byte_base = static_cast<size_t>(row) * blocks_per_row * 34ull;
  const float* x_row = x + static_cast<size_t>(m) * cols;

  float acc = 0.0f;
  for (uint32_t b = lane; b < blocks_per_row; b += 32u) {
    const uint8_t* blk = w_q8 + row_byte_base + static_cast<size_t>(b) * 34ull;
    const uint16_t d_bits =
        static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8u);
    const float d = fp16_bits_to_f32(d_bits);
    const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2);
    const float* xb = x_row + (b << 5u);

    float bdot = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      bdot = fmaf(static_cast<float>(q[i]), xb[i], bdot);
    }
    acc = fmaf(d, bdot, acc);
  }

  acc = warp_reduce_sum(acc);
  if (lane == 0u) {
    if (bias != nullptr) acc += bias[row];
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    float* dst = y + static_cast<size_t>(m) * stride + col_offset + row;
    if (add_mode) *dst += acc;
    else *dst = acc;
  }
}

// Quantize X[M, K] (K % 32 == 0) into aligned Q8_1 blocks.
// Grid: (ceil(K / 1024), M, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_quant_x_q8_1(
    const float* __restrict__ x_f32,
    int32_t* __restrict__ x_q8_i32,
    float* __restrict__ x_d_f32,
    uint32_t M,
    uint32_t K) {
  const uint32_t tid = threadIdx.x;
  const uint32_t sub_blk = tid >> 3u;   // 0..31
  const uint32_t sub_lane = tid & 7u;   // 0..7
  const uint32_t blk = blockIdx.x * 32u + sub_blk;
  const uint32_t m = blockIdx.y;
  const uint32_t n_blks = K >> 5u;
  if (m >= M || blk >= n_blks) return;

  const float4 v = reinterpret_cast<const float4*>(
      x_f32 + static_cast<size_t>(m) * K + (blk << 5u))[sub_lane];
  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int off = 4; off >= 1; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, off, 8));
  }
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const int32_t q0 = min(127, max(-127, __float2int_rn(v.x * inv_d)));
  const int32_t q1 = min(127, max(-127, __float2int_rn(v.y * inv_d)));
  const int32_t q2 = min(127, max(-127, __float2int_rn(v.z * inv_d)));
  const int32_t q3 = min(127, max(-127, __float2int_rn(v.w * inv_d)));
  const uint32_t pk =
      (static_cast<uint32_t>(q0) & 0xFFu) |
      ((static_cast<uint32_t>(q1) & 0xFFu) << 8u) |
      ((static_cast<uint32_t>(q2) & 0xFFu) << 16u) |
      ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);

  x_q8_i32[static_cast<size_t>(m) * (K >> 2u) + (blk << 3u) + sub_lane] = static_cast<int32_t>(pk);
  if (sub_lane == 0u) {
    x_d_f32[static_cast<size_t>(m) * n_blks + blk] = d;
  }
}

// Aligned 32-bit v_alignbit_b32 + 8x v_dot4_i32_i8 Q8_0 GEMV (2-row-per-wave, divergence-free!).
// 4 waves/block = 8 output rows/block. Grid: (ceil(rows / 8), batch, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemv_q8_0_dp4a(
    const uint8_t* __restrict__ w_q8,
    const int32_t* __restrict__ x_q8_i32,
    const float* __restrict__ x_d_f32,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row0 = (blockIdx.x * 4u + wid) * 2u;
  const uint32_t m = blockIdx.y;
  if (row0 >= rows || m >= batch) return;
  const bool has1 = (row0 + 1u < rows);

  const uint32_t n_blks = cols >> 5u;
  const size_t row0_blk = static_cast<size_t>(row0) * n_blks;
  const size_t row1_blk = has1 ? (row0_blk + n_blks) : row0_blk;
  const int32_t* xm_q8 = x_q8_i32 + static_cast<size_t>(m) * (cols >> 2u);
  const float* xm_d = x_d_f32 + static_cast<size_t>(m) * n_blks;

  const bool r0_odd_evenb = (row0_blk & 1u) != 0u;
  const bool r1_odd_evenb = (row1_blk & 1u) != 0u;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  // 2-pass even/odd block stride eliminates 50%-lane parity divergence across the wave
  // while keeping all 64 consecutive blocks hot in L0/L1 and reusing X loads 2x across (row0, row1).
  for (uint32_t b_base = 0u; b_base < n_blks; b_base += 64u) {
    const uint32_t b0 = b_base + (lane << 1u);
    if (b0 < n_blks) {
      const float d_x = xm_d[b0];
      const uint4 x_lo = reinterpret_cast<const uint4*>(xm_q8 + (b0 << 3u))[0];
      const uint4 x_hi = reinterpret_cast<const uint4*>(xm_q8 + (b0 << 3u))[1];
      float dw0;
      const int32_t s0 = dory_q8_0_dot_block(w_q8, row0_blk + b0, r0_odd_evenb, x_lo, x_hi, dw0);
      acc0 = fmaf(dw0 * d_x, static_cast<float>(s0), acc0);
      if (has1) {
        float dw1;
        const int32_t s1 = dory_q8_0_dot_block(w_q8, row1_blk + b0, r1_odd_evenb, x_lo, x_hi, dw1);
        acc1 = fmaf(dw1 * d_x, static_cast<float>(s1), acc1);
      }
    }
    const uint32_t b1 = b0 + 1u;
    if (b1 < n_blks) {
      const float d_x = xm_d[b1];
      const uint4 x_lo = reinterpret_cast<const uint4*>(xm_q8 + (b1 << 3u))[0];
      const uint4 x_hi = reinterpret_cast<const uint4*>(xm_q8 + (b1 << 3u))[1];
      float dw0;
      const int32_t s0 = dory_q8_0_dot_block(w_q8, row0_blk + b1, !r0_odd_evenb, x_lo, x_hi, dw0);
      acc0 = fmaf(dw0 * d_x, static_cast<float>(s0), acc0);
      if (has1) {
        float dw1;
        const int32_t s1 = dory_q8_0_dot_block(w_q8, row1_blk + b1, !r1_odd_evenb, x_lo, x_hi, dw1);
        acc1 = fmaf(dw1 * d_x, static_cast<float>(s1), acc1);
      }
    }
  }

  acc0 = warp_reduce_sum(acc0);
  if (has1) acc1 = warp_reduce_sum(acc1);
  if (lane == 0u) {
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    float* dst0 = y + static_cast<size_t>(m) * stride + col_offset + row0;
    if (bias != nullptr) acc0 += bias[row0];
    if (add_mode) *dst0 += acc0;
    else *dst0 = acc0;
    if (has1) {
      if (bias != nullptr) acc1 += bias[row0 + 1u];
      if (add_mode) dst0[1] += acc1;
      else dst0[1] = acc1;
    }
  }
}

// AMD RDNA3.5 / RDNA4 (gfx1151 / gfx1201) Wave32 IU8 WMMA Q8_0 Prefill GEMM (M >= 8).
// Consumes packed 34B Q8_0 weights + Q8_1 activations (from k_dory2_quant_x_q8_1) directly
// into v_wmma_i32_16x16x16_iu8 with 18 KiB XOR-swizzled bank-conflict-free LDS and 0 spills!
// Tile: BM=64, BN=64, BK=128 (4 Q8_0 blocks); Block: 128 (4 waves: 2x2, each wave owns 32x32).
// Grid: (ceil(rows / 64), ceil(batch / 64), 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemm_q8_0_wmma(
    const uint8_t* __restrict__ w_q8,
    const int32_t* __restrict__ x_q8_i32,
    const float* __restrict__ x_d_f32,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  constexpr uint32_t kBM = 64u;
  constexpr uint32_t kBN = 64u;

  const uint32_t block_n = blockIdx.x * kBN;
  const uint32_t block_m = blockIdx.y * kBM;
  if (block_n >= rows || block_m >= batch) return;

  alignas(16) __shared__ uint4 sA[kBM][8];
  alignas(16) __shared__ uint4 sB[kBN][8];
  alignas(16) __shared__ float sAd[kBM][4];
  alignas(16) __shared__ float sBd[kBN][4];

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;   // 0..3
  const uint32_t lane = tid & 31u;
  const uint32_t l16 = lane & 15u;
  const uint32_t lhi = lane >> 4u;
  const uint32_t wm = (wave >> 1u) * 32u;
  const uint32_t wn = (wave & 1u) * 32u;
  const uint32_t sw_l = l16 & 7u;

  const uint32_t n_blks = cols >> 5u;
  const uint32_t m_rem = min(kBM, batch - block_m);
  const bool wave_has_m = (wm < m_rem);

  f32_vec8_t acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const uint32_t a_r0 = tid >> 3u;   // 0..15
  const uint32_t a_c8 = tid & 7u;    // 0..7 (16B chunks across 4 Q8 blocks)
  const uint32_t d_r0 = tid >> 2u;   // 0..31
  const uint32_t d_sb = tid & 3u;    // 0..3 (4 consecutive Q8 blocks per row = 136B coalesced!)

  for (uint32_t b0 = 0u; b0 < n_blks; b0 += 4u) {
    const uint32_t blk_cnt = min(4u, n_blks - b0);
    const bool a_in_k = ((a_c8 >> 1u) < blk_cnt);

    // 1. Load sA[64][8] (XOR-swizzled) & sAd[64][4]
#pragma unroll
    for (uint32_t mi = 0u; mi < 4u; ++mi) {
      const uint32_t mr = a_r0 + (mi << 4u);
      sA[mr][a_c8 ^ (mr & 7u)] = (mr < m_rem && a_in_k)
          ? *reinterpret_cast<const uint4*>(
                x_q8_i32 + static_cast<size_t>(block_m + mr) * (cols >> 2u) +
                (b0 << 3u) + (a_c8 << 2u))
          : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
      const uint32_t mr = d_r0 + (half << 5u);
      sAd[mr][d_sb] = (mr < m_rem && d_sb < blk_cnt)
          ? x_d_f32[static_cast<size_t>(block_m + mr) * n_blks + b0 + d_sb]
          : 0.0f;
    }

    // 2. Unpack 64 rows x 4 Q8_0 blocks into sB[64][8] (XOR-swizzled) & sBd[64][4]
    const bool b_in_k = (d_sb < blk_cnt);
#pragma unroll 1
    for (uint32_t half = 0u; half < 2u; ++half) {
      const uint32_t br = d_r0 + (half << 5u);
      const uint32_t gn = block_n + br;
      uint4 q_lo = make_uint4(0u, 0u, 0u, 0u);
      uint4 q_hi = make_uint4(0u, 0u, 0u, 0u);
      float dw = 0.0f;
      if (gn < rows && b_in_k) {
        const size_t blk_idx = static_cast<size_t>(gn) * n_blks + b0 + d_sb;
        dory_q8_0_unpack_block(w_q8, blk_idx, (blk_idx & 1u) != 0u, q_lo, q_hi, dw);
      }
      sB[br][(d_sb << 1u) ^ (br & 7u)] = q_lo;
      sB[br][((d_sb << 1u) | 1u) ^ (br & 7u)] = q_hi;
      sBd[br][d_sb] = dw;
    }
    __syncthreads();

    // 3. Wave32 IU8 WMMA (2x 16x16x16 per 32-elem Q8_0 block -> scale by wd * xd)
    if (wave_has_m) {
#pragma unroll 1
      for (uint32_t sb = 0u; sb < blk_cnt; ++sb) {
        const uint32_t c_lo = (sb << 1u) ^ sw_l;
        const uint32_t c_hi = ((sb << 1u) | 1u) ^ sw_l;
        const iu8_wmma_frag_t b0_lo = ld_iu8_wmma_frag(&sB[wn + l16][c_lo], lhi);
        const iu8_wmma_frag_t b0_hi = ld_iu8_wmma_frag(&sB[wn + l16][c_hi], lhi);
        const float wd0 = sBd[wn + l16][sb];
        const iu8_wmma_frag_t b1_lo = ld_iu8_wmma_frag(&sB[wn + 16u + l16][c_lo], lhi);
        const iu8_wmma_frag_t b1_hi = ld_iu8_wmma_frag(&sB[wn + 16u + l16][c_hi], lhi);
        const float wd1 = sBd[wn + 16u + l16][sb];

        {
          const iu8_wmma_frag_t a_lo = ld_iu8_wmma_frag(&sA[wm + l16][c_lo], lhi);
          const iu8_wmma_frag_t a_hi = ld_iu8_wmma_frag(&sA[wm + l16][c_hi], lhi);
          i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
          z0 = dory_wmma_iu8(a_lo, b0_lo, z0);
          z0 = dory_wmma_iu8(a_hi, b0_hi, z0);
          i32_vec8_t z1 = {0, 0, 0, 0, 0, 0, 0, 0};
          z1 = dory_wmma_iu8(a_lo, b1_lo, z1);
          z1 = dory_wmma_iu8(a_hi, b1_hi, z1);
#pragma unroll
          for (uint32_t k = 0u; k < 8u; ++k) {
            const float xd = sAd[wm + dory_wmma_row_off(lhi, k)][sb];
            acc00[k] = fmaf(wd0 * xd, static_cast<float>(z0[k]), acc00[k]);
            acc01[k] = fmaf(wd1 * xd, static_cast<float>(z1[k]), acc01[k]);
          }
        }
        if (wm + 16u < m_rem) {
          const iu8_wmma_frag_t a_lo = ld_iu8_wmma_frag(&sA[wm + 16u + l16][c_lo], lhi);
          const iu8_wmma_frag_t a_hi = ld_iu8_wmma_frag(&sA[wm + 16u + l16][c_hi], lhi);
          i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
          z0 = dory_wmma_iu8(a_lo, b0_lo, z0);
          z0 = dory_wmma_iu8(a_hi, b0_hi, z0);
          i32_vec8_t z1 = {0, 0, 0, 0, 0, 0, 0, 0};
          z1 = dory_wmma_iu8(a_lo, b1_lo, z1);
          z1 = dory_wmma_iu8(a_hi, b1_hi, z1);
#pragma unroll
          for (uint32_t k = 0u; k < 8u; ++k) {
            const float xd = sAd[wm + 16u + dory_wmma_row_off(lhi, k)][sb];
            acc10[k] = fmaf(wd0 * xd, static_cast<float>(z0[k]), acc10[k]);
            acc11[k] = fmaf(wd1 * xd, static_cast<float>(z1[k]), acc11[k]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (wave_has_m) {
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    const uint32_t out_n0 = block_n + wn + l16;
    const uint32_t out_n1 = block_n + wn + 16u + l16;
    if (out_n0 < rows) {
      const float bv = (bias != nullptr) ? bias[out_n0] : 0.0f;
#pragma unroll
      for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t r = dory_wmma_row_off(lhi, k);
        if (block_m + wm + r < batch) {
          float* dst = y + static_cast<size_t>(block_m + wm + r) * stride + col_offset + out_n0;
          const float v = acc00[k] + bv;
          if (add_mode) *dst += v; else *dst = v;
        }
        if (wm + 16u < m_rem && block_m + wm + 16u + r < batch) {
          float* dst = y + static_cast<size_t>(block_m + wm + 16u + r) * stride + col_offset + out_n0;
          const float v = acc10[k] + bv;
          if (add_mode) *dst += v; else *dst = v;
        }
      }
    }
    if (out_n1 < rows) {
      const float bv = (bias != nullptr) ? bias[out_n1] : 0.0f;
#pragma unroll
      for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t r = dory_wmma_row_off(lhi, k);
        if (block_m + wm + r < batch) {
          float* dst = y + static_cast<size_t>(block_m + wm + r) * stride + col_offset + out_n1;
          const float v = acc01[k] + bv;
          if (add_mode) *dst += v; else *dst = v;
        }
        if (wm + 16u < m_rem && block_m + wm + 16u + r < batch) {
          float* dst = y + static_cast<size_t>(block_m + wm + 16u + r) * stride + col_offset + out_n1;
          const float v = acc11[k] + bv;
          if (add_mode) *dst += v; else *dst = v;
        }
      }
    }
  }
}

// FITQ2 1-sided SUH Hadamard-128 input quantizer -> x_q8[M, K_pad] + x_ds[M, K_pad/128].
// Grid: (ceil(K_pad / 1024), M, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_fitq2_prep_x(
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ suh_bits,
    int8_t* __restrict__ x_q8,
    float2* __restrict__ x_ds,
    uint32_t M,
    uint32_t logical_K,
    uint32_t K_pad) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t blk = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= static_cast<int32_t>(M) || (blk << 7) >= static_cast<int32_t>(K_pad)) return;

  const int32_t c0 = (blk << 7) + (lane << 2);
  const float* xm = x_f32 + static_cast<size_t>(m) * logical_K;
  float4 v;
  if (suh_bits != nullptr) {
    v.x = (c0 + 0 < static_cast<int32_t>(logical_K)) ? (xm[c0 + 0] * suh_sign_at(suh_bits, c0 + 0)) : 0.0f;
    v.y = (c0 + 1 < static_cast<int32_t>(logical_K)) ? (xm[c0 + 1] * suh_sign_at(suh_bits, c0 + 1)) : 0.0f;
    v.z = (c0 + 2 < static_cast<int32_t>(logical_K)) ? (xm[c0 + 2] * suh_sign_at(suh_bits, c0 + 2)) : 0.0f;
    v.w = (c0 + 3 < static_cast<int32_t>(logical_K)) ? (xm[c0 + 3] * suh_sign_at(suh_bits, c0 + 3)) : 0.0f;
    fwht128_warp(v, lane);
  } else {
    v.x = (c0 + 0 < static_cast<int32_t>(logical_K)) ? xm[c0 + 0] : 0.0f;
    v.y = (c0 + 1 < static_cast<int32_t>(logical_K)) ? xm[c0 + 1] : 0.0f;
    v.z = (c0 + 2 < static_cast<int32_t>(logical_K)) ? xm[c0 + 2] : 0.0f;
    v.w = (c0 + 3 < static_cast<int32_t>(logical_K)) ? xm[c0 + 3] : 0.0f;
  }

  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int32_t off = 16; off >= 1; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, off, 32));
  }
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const int32_t q0 = min(127, max(-127, __float2int_rn(v.x * inv_d)));
  const int32_t q1 = min(127, max(-127, __float2int_rn(v.y * inv_d)));
  const int32_t q2 = min(127, max(-127, __float2int_rn(v.z * inv_d)));
  const int32_t q3 = min(127, max(-127, __float2int_rn(v.w * inv_d)));
  int32_t qsum = (q0 + q1) + (q2 + q3);
#pragma unroll
  for (int32_t off = 16; off >= 1; off >>= 1) {
    qsum += __shfl_xor(qsum, off, 32);
  }
  const uint32_t n_ksup = K_pad >> 7u;
  if (lane == 0) {
    x_ds[static_cast<size_t>(m) * n_ksup + blk] = make_float2(d, d * static_cast<float>(qsum));
  }
  const uint32_t pk =
      (static_cast<uint32_t>(q0) & 0xFFu) |
      ((static_cast<uint32_t>(q1) & 0xFFu) << 8u) |
      ((static_cast<uint32_t>(q2) & 0xFFu) << 16u) |
      ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
  *reinterpret_cast<uint32_t*>(
      x_q8 + static_cast<size_t>(m) * K_pad + (blk << 7) + (lane << 2)) = pk;
}

// Native FITQ2 ("FTQ2": T2=0, T2P5=1, T3=2, T3P5=3, T1P5=4, T5P5=5) GEMV (v_dot4_i32_i8).
// Grid: (rows >> 4, batch, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gemv_fitq2(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t K_pad,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t code_id,
    float centre_f32,
    uint32_t add_mode) {
  const uint32_t tr = blockIdx.x;
  const uint32_t m = blockIdx.y;
  if ((tr << 4u) >= rows || m >= batch) return;

  __shared__ float s_part[8][16];
  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t l16 = lane & 15u;
  const uint32_t lhi = lane >> 4u;
  const uint32_t n_ksup = K_pad >> 7u;
  const uint32_t tw =
      (code_id == 0u) ? 16u : (code_id == 1u) ? 20u : (code_id == 2u) ? 24u
      : (code_id == 3u) ? 28u : (code_id == 4u) ? 12u : 44u;
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4u) * tw;
  const uint32_t* row_tiles = tiles + static_cast<size_t>(tr) * row_stride_u32;
  const int8_t* xm_q8 = x_q8 + static_cast<size_t>(m) * K_pad;
  const float2* xm_ds = x_ds + static_cast<size_t>(m) * n_ksup;
  const float k_bias =
      (code_id == 3u || code_id == 4u || code_id == 5u) ? 0.0f : (128.0f - centre_f32);

  float acc = 0.0f;
  switch (code_id) {
    case 0u: acc = fitq2_eval_row_superblocks<0>(row_tiles, xm_q8, xm_ds, n_ksup, wave, l16, lhi, k_bias); break;
    case 1u: acc = fitq2_eval_row_superblocks<1>(row_tiles, xm_q8, xm_ds, n_ksup, wave, l16, lhi, k_bias); break;
    case 2u: acc = fitq2_eval_row_superblocks<2>(row_tiles, xm_q8, xm_ds, n_ksup, wave, l16, lhi, k_bias); break;
    case 3u: acc = fitq2_eval_row_superblocks<3>(row_tiles, xm_q8, xm_ds, n_ksup, wave, l16, lhi, k_bias); break;
    case 4u: acc = fitq2_eval_row_superblocks<4>(row_tiles, xm_q8, xm_ds, n_ksup, wave, l16, lhi, k_bias); break;
    default: acc = fitq2_eval_row_superblocks<5>(row_tiles, xm_q8, xm_ds, n_ksup, wave, l16, lhi, k_bias); break;
  }

  acc += __shfl_xor(acc, 16, 32);
  if (lane < 16u) {
    s_part[wave][lane] = acc;
  }
  __syncthreads();
  if (tid < 16u) {
    const uint32_t out_n = (tr << 4u) + tid;
    if (out_n < rows) {
      float val = s_eff[out_n] *
                  (s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] +
                   s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid]);
      if (bias != nullptr) val += bias[out_n];
      const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
      float* dst = y + static_cast<size_t>(m) * stride + col_offset + out_n;
      if (add_mode) *dst += val;
      else *dst = val;
    }
  }
}

// AMD RDNA3.5 / RDNA4 (gfx1151 / gfx1201) Wave32 IU8 WMMA FTQ2 Prefill GEMM (M >= 2).
// Tile: BM=64, BN=64 (4 N-tile-rows of 16), BK=128 (1 K_SUPER = 8 tiles of 16).
// Block: 128 threads (4 waves: 1x4 along N -> each wave owns 64 M-rows x 16 N-cols).
// Grid: (ceil(rows / 64), ceil(batch / 64), 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemm_fitq2_wmma(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t K_pad,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t code_id,
    float centre_f32,
    uint32_t add_mode) {
  constexpr uint32_t kBM = 64u;
  const uint32_t m_base = blockIdx.y * kBM;
  const uint32_t tiles_r = rows >> 4u;
  const uint32_t tr_base = blockIdx.x * 4u;
  if (m_base >= batch || tr_base >= tiles_r) return;

  alignas(16) __shared__ uint4 sXq[kBM][9];
  alignas(16) __shared__ float2 sXds[kBM];
  alignas(16) __shared__ uint32_t sW[4][352];

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t l16 = lane & 15u;
  const uint32_t lhi = lane >> 4u;
  const uint32_t c8 = tid & 7u;
  const uint32_t mr0 = tid >> 3u;

  const uint32_t tr = tr_base + wave;
  const bool has_row = (tr < tiles_r);
  const uint32_t n_ksup = K_pad >> 7u;
  const uint32_t tw =
      (code_id == 0u) ? 16u : (code_id == 1u) ? 20u : (code_id == 2u) ? 24u
      : (code_id == 3u) ? 28u : (code_id == 4u) ? 12u : 44u;
  const uint32_t sup_u32 = tw * 8u;
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4u) * tw;
  const uint32_t* row_tiles = has_row ? (tiles + static_cast<size_t>(tr) * row_stride_u32) : nullptr;
  const float k_bias =
      (code_id == 3u || code_id == 4u || code_id == 5u) ? 0.0f : (128.0f - centre_f32);
  const uint32_t m_rem = min(kBM, batch - m_base);

  f32_vec8_t acc[4];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) {
    acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  for (uint32_t ks = 0u; ks < n_ksup; ++ks) {
    const uint32_t gk = (ks << 7u) + (c8 << 4u);
#pragma unroll
    for (uint32_t mi = 0u; mi < 4u; ++mi) {
      const uint32_t mr = mr0 + (mi << 4u);
      sXq[mr][c8] = (mr < m_rem)
          ? *reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(m_base + mr) * K_pad + gk)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < kBM) {
      sXds[tid] = (tid < m_rem)
          ? x_ds[static_cast<size_t>(m_base + tid) * n_ksup + ks]
          : make_float2(0.0f, 0.0f);
    }
    if (has_row) {
      const uint32_t* src_w = row_tiles + static_cast<size_t>(ks) * sup_u32;
      for (uint32_t u = lane; u < sup_u32; u += 32u) {
        sW[wave][u] = src_w[u];
      }
    }
    __syncthreads();

    if (has_row) {
      i32_vec8_t ia[4];
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        ia[mt] = {0, 0, 0, 0, 0, 0, 0, 0};
      }
#pragma unroll 1
      for (uint32_t S = 0u; S < 8u; ++S) {
        const uint32_t* tw_ptr = sW[wave] + S * tw;
        iu8_wmma_frag_t b_vec;
        switch (code_id) {
          case 0u: b_vec = fitq2_decode_wmma_frag<0>(tw_ptr, l16, lhi); break;
          case 1u: b_vec = fitq2_decode_wmma_frag<1>(tw_ptr, l16, lhi); break;
          case 2u: b_vec = fitq2_decode_wmma_frag<2>(tw_ptr, l16, lhi); break;
          case 3u: b_vec = fitq2_decode_wmma_frag<3>(tw_ptr, l16, lhi); break;
          case 4u: b_vec = fitq2_decode_wmma_frag<4>(tw_ptr, l16, lhi); break;
          default: b_vec = fitq2_decode_wmma_frag<5>(tw_ptr, l16, lhi); break;
        }
#pragma unroll
        for (uint32_t mt = 0u; mt < 4u; ++mt) {
          if (mt > 0u && m_rem <= mt * 16u) break;
          const iu8_wmma_frag_t a_vec = ld_iu8_wmma_frag(&sXq[mt * 16u + l16][S], lhi);
          ia[mt] = dory_wmma_iu8(a_vec, b_vec, ia[mt]);
        }
      }

#pragma unroll
      for (uint32_t mt = 0u; mt < 4u; ++mt) {
        if (mt > 0u && m_rem <= mt * 16u) break;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
          const float2 ds = sXds[mt * 16u + dory_wmma_row_off(lhi, k)];
          acc[mt][k] = fmaf(ds.x, static_cast<float>(ia[mt][k]),
                            acc[mt][k] + k_bias * ds.y);
        }
      }
    }
    __syncthreads();
  }

  if (has_row) {
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    const uint32_t out_n = (tr << 4u) + l16;
    if (out_n < rows) {
      const float sc = s_eff[out_n];
      const float bi = (bias != nullptr) ? bias[out_n] : 0.0f;
#pragma unroll
      for (uint32_t mt = 0u; mt < 4u; ++mt) {
        if (mt > 0u && m_rem <= mt * 16u) break;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
          const uint32_t out_m = m_base + mt * 16u + dory_wmma_row_off(lhi, k);
          if (out_m < batch) {
            float* dst = y + static_cast<size_t>(out_m) * stride + col_offset + out_n;
            const float v = fmaf(sc, acc[mt][k], bi);
            if (add_mode) *dst += v;
            else *dst = v;
          }
        }
      }
    }
  }
}

// Exact BF16 Decision-Head Micro-Slice Overlay.
// Overwrites selected critical token IDs in logits[M, vocab] using packed BF16 rows.
// Grid: (ceil(n_slice / 4), M, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_lm_head_exact_slice_bf16(
    const uint16_t* __restrict__ slice_w_bf16,
    const int32_t* __restrict__ slice_token_ids,
    const float* __restrict__ x,
    float* __restrict__ logits,
    uint32_t n_slice,
    uint32_t cols,
    uint32_t vocab,
    uint32_t batch) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t s_idx = blockIdx.x * 4u + wid;
  const uint32_t m = blockIdx.y;
  if (s_idx >= n_slice || m >= batch) return;

  const uint16_t* w_row = slice_w_bf16 + static_cast<size_t>(s_idx) * cols;
  const float* x_row = x + static_cast<size_t>(m) * cols;
  float acc = 0.0f;
  const uint32_t n_vec = cols >> 3u;
  const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
  const float4* x_vec = reinterpret_cast<const float4*>(x_row);
  for (uint32_t v = lane; v < n_vec; v += 32u) {
    const uint4 wv = w_vec[v];
    const float4 x0 = x_vec[v * 2u];
    const float4 x1 = x_vec[v * 2u + 1u];
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)), x0.x, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16u)), x0.y, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)), x0.z, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16u)), x0.w, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)), x1.x, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.z >> 16u)), x1.y, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)), x1.z, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.w >> 16u)), x1.w, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) {
    const int32_t tok = slice_token_ids[s_idx];
    if (tok >= 0 && static_cast<uint32_t>(tok) < vocab) {
      logits[static_cast<size_t>(m) * vocab + static_cast<uint32_t>(tok)] = acc;
    }
  }
}

// Fast BF16 option-slice gather from full lm_head[vocab, cols] directly into compact out_logits[n_opts].
// Used by /v1/dory/score and z3_full_options probes (< 0.02 ms vs full 131K lm_head!).
// Grid: (ceil(n_opts / 4), 1, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_lm_head_gather_bf16(
    const uint16_t* __restrict__ lm_head_bf16,
    const int32_t* __restrict__ option_token_ids,
    const float* __restrict__ x,
    float* __restrict__ out_logits,
    uint32_t n_opts,
    uint32_t cols,
    uint32_t vocab) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t o_idx = blockIdx.x * 4u + wid;
  if (o_idx >= n_opts) return;

  const int32_t tok = option_token_ids[o_idx];
  if (tok < 0 || static_cast<uint32_t>(tok) >= vocab) {
    if (lane == 0u) out_logits[o_idx] = -1e30f;
    return;
  }

  const uint16_t* w_row = lm_head_bf16 + static_cast<size_t>(tok) * cols;
  float acc = 0.0f;
  const uint32_t n_vec = cols >> 3u;
  const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
  const float4* x_vec = reinterpret_cast<const float4*>(x);
  for (uint32_t v = lane; v < n_vec; v += 32u) {
    const uint4 wv = w_vec[v];
    const float4 x0 = x_vec[v * 2u];
    const float4 x1 = x_vec[v * 2u + 1u];
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)), x0.x, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16u)), x0.y, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)), x0.z, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16u)), x0.w, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)), x1.x, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.z >> 16u)), x1.y, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)), x1.z, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.w >> 16u)), x1.w, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) out_logits[o_idx] = acc;
}

// Fast Q8_0 option-slice gather from full Q8_0 lm_head[vocab, cols] into compact out_logits[n_opts].
// Bit-exact with k_dory2_gemv_q8_0_dp4a (< 0.02 ms vs full 131K Q8_0 lm_head!).
// Grid: (ceil(n_opts / 4), 1, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_lm_head_gather_q8_0(
    const uint8_t* __restrict__ lm_head_q8,
    const int32_t* __restrict__ option_token_ids,
    const int32_t* __restrict__ x_q8_i32,
    const float* __restrict__ x_d_f32,
    float* __restrict__ out_logits,
    uint32_t n_opts,
    uint32_t cols,
    uint32_t vocab) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t o_idx = blockIdx.x * 4u + wid;
  if (o_idx >= n_opts) return;

  const int32_t tok = option_token_ids[o_idx];
  if (tok < 0 || static_cast<uint32_t>(tok) >= vocab) {
    if (lane == 0u) out_logits[o_idx] = -1e30f;
    return;
  }

  const uint32_t n_blks = cols >> 5u;
  const size_t row_blk = static_cast<size_t>(tok) * n_blks;
  const bool row_odd_evenb = (row_blk & 1u) != 0u;
  float acc = 0.0f;
  for (uint32_t b_base = 0u; b_base < n_blks; b_base += 64u) {
    const uint32_t b0 = b_base + (lane << 1u);
    if (b0 < n_blks) {
      const float d_x = x_d_f32[b0];
      const uint4 x_lo = reinterpret_cast<const uint4*>(x_q8_i32 + (b0 << 3u))[0];
      const uint4 x_hi = reinterpret_cast<const uint4*>(x_q8_i32 + (b0 << 3u))[1];
      float dw;
      const int32_t isum = dory_q8_0_dot_block(lm_head_q8, row_blk + b0, row_odd_evenb, x_lo, x_hi, dw);
      acc = fmaf(dw * d_x, static_cast<float>(isum), acc);
    }
    const uint32_t b1 = b0 + 1u;
    if (b1 < n_blks) {
      const float d_x = x_d_f32[b1];
      const uint4 x_lo = reinterpret_cast<const uint4*>(x_q8_i32 + (b1 << 3u))[0];
      const uint4 x_hi = reinterpret_cast<const uint4*>(x_q8_i32 + (b1 << 3u))[1];
      float dw;
      const int32_t isum = dory_q8_0_dot_block(lm_head_q8, row_blk + b1, !row_odd_evenb, x_lo, x_hi, dw);
      acc = fmaf(dw * d_x, static_cast<float>(isum), acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) out_logits[o_idx] = acc;
}

// ---------------------------------------------------------------------------
// 2. Exact Dory 2.0 Structural / Conditioning / Activation Kernels
// ---------------------------------------------------------------------------

// RMSNorm: y[m, j] = x[m, j] * rsqrt(mean(x^2) + eps) * w[j].
// Grid: (M, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    uint32_t M,
    uint32_t D,
    float eps) {
  const uint32_t m = blockIdx.x;
  if (m >= M) return;
  const float* xm = x + static_cast<size_t>(m) * D;
  float* ym = y + static_cast<size_t>(m) * D;

  float sq = 0.0f;
  for (uint32_t j = threadIdx.x; j < D; j += blockDim.x) {
    const float v = xm[j];
    sq = fmaf(v, v, sq);
  }
  const float total_sq = block_reduce_sum(sq);
  const float inv = rsqrtf(total_sq / static_cast<float>(D) + eps);
  for (uint32_t j = threadIdx.x; j < D; j += blockDim.x) {
    ym[j] = xm[j] * inv * w[j];
  }
}

// Affine loop modulation: out[m, j] = (1 + gamma[j]) * normed[m, j] + beta[j].
// Grid: (ceil(M*D/256), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_affine_mod(
    const float* __restrict__ normed,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out,
    uint32_t M,
    uint32_t D) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = M * D;
  if (idx >= total) return;
  const uint32_t j = idx % D;
  out[idx] = fmaf(1.0f + gamma[j], normed[idx], beta[j]);
}

// Adapter gate scale: x[m, r] *= adapter_gate[r].
// Grid: (ceil(M*rank/256), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_adapter_scale(
    float* __restrict__ x,
    const float* __restrict__ adapter_gate,
    uint32_t M,
    uint32_t rank) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = M * rank;
  if (idx >= total) return;
  x[idx] *= adapter_gate[idx % rank];
}

// Gated residual add: out[m, j] = x[m, j] + (1 + gate[j]) * y[m, j].
// Grid: (ceil(M*D/256), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gated_residual(
    const float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ gate,
    float* __restrict__ out,
    uint32_t M,
    uint32_t D) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = M * D;
  if (idx >= total) return;
  const uint32_t j = idx % D;
  out[idx] = fmaf(1.0f + gate[j], y[idx], x[idx]);
}

// Elementwise add: out[i] = a[i] + b[i].
// Grid: (ceil(n/256), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_add(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

// ReLU-squared in-place: x[i] = max(0, x[i])^2.
// Grid: (ceil(n/256), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_relu2(float* __restrict__ x, uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float r = fmaxf(0.0f, x[i]);
    x[i] = r * r;
  }
}

// ---------------------------------------------------------------------------
// 3. Exact Dory 2.0 GDP (Gated DeltaProduct) Kernels
// ---------------------------------------------------------------------------

// Causal depthwise conv1d (k=4) + SiLU + 3-token conv state update.
// Grid: (ceil(channels/256), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gdp_conv1d_silu(
    const float* __restrict__ raw,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ conv_out,
    uint32_t T,
    uint32_t channels) {
  const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= channels) return;

  const float* w = conv_w + static_cast<size_t>(ch) * 4u;
  const float w0 = w[0];
  const float w1 = w[1];
  const float w2 = w[2];
  const float w3 = w[3];

  float s0 = conv_state[static_cast<size_t>(0u) * channels + ch];
  float s1 = conv_state[static_cast<size_t>(1u) * channels + ch];
  float s2 = conv_state[static_cast<size_t>(2u) * channels + ch];

  for (uint32_t t = 0u; t < T; ++t) {
    const float cur = raw[static_cast<size_t>(t) * channels + ch];
    float acc = s0 * w0;
    acc = fmaf(s1, w1, acc);
    acc = fmaf(s2, w2, acc);
    acc = fmaf(cur, w3, acc);
    conv_out[static_cast<size_t>(t) * channels + ch] = dory_silu(acc);
    s0 = s1;
    s1 = s2;
    s2 = cur;
  }

  conv_state[static_cast<size_t>(0u) * channels + ch] = s0;
  conv_state[static_cast<size_t>(1u) * channels + ch] = s1;
  conv_state[static_cast<size_t>(2u) * channels + ch] = s2;
}

// L2-normalize q (8 heads x 64, scale 1/(sqrt(sq+1e-6)*8)) and
// k (3*8 heads x 64, scale 1/sqrt(sq+1e-6)) from conv_out[T, channels].
// Grid: (32, T, 1), Block: (64, 1, 1).
__global__ void __launch_bounds__(64) k_dory2_gdp_qk_norm(
    const float* __restrict__ conv_out,
    float* __restrict__ q_norm,
    float* __restrict__ k_norm,
    uint32_t T,
    uint32_t channels,
    uint32_t k_offset,
    uint32_t q_offset) {
  const uint32_t head = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t d = threadIdx.x;
  if (t >= T || d >= 64u) return;

  __shared__ float s_warp[2];
  const float* src_row = conv_out + static_cast<size_t>(t) * channels;
  const bool is_q = (head < 8u);
  const float x = is_q ? src_row[q_offset + head * 64u + d]
                       : src_row[k_offset + (head - 8u) * 64u + d];

  float sq = warp_reduce_sum(x * x);
  if ((d & 31u) == 0u) s_warp[d >> 5u] = sq;
  __syncthreads();
  const float total_sq = s_warp[0] + s_warp[1];
  const float scale = is_q ? (rsqrtf(total_sq + 1e-6f) * 0.125f) : rsqrtf(total_sq + 1e-6f);
  const float y = x * scale;

  if (is_q) {
    q_norm[(static_cast<size_t>(t) * 8u + head) * 64u + d] = y;
  } else {
    k_norm[(static_cast<size_t>(t) * 24u + (head - 8u)) * 64u + d] = y;
  }
}

// Compute GDP decay and beta scalars for T tokens.
// Grid: (ceil(T * 288 / 256), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gdp_scalars(
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ decay_out,
    float* __restrict__ beta_out,
    uint32_t T) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total_beta = T * static_cast<uint32_t>(kDoryGdpUpdates * kDoryGdpValueHeads);
  if (idx < total_beta) {
    beta_out[idx] = dory_sigmoid(b_raw[idx]);
  }
  const uint32_t total_decay = T * static_cast<uint32_t>(kDoryGdpValueHeads);
  if (idx < total_decay) {
    const uint32_t vh = idx % static_cast<uint32_t>(kDoryGdpValueHeads);
    decay_out[idx] = expf(-expf(a_log[vh]) * dory_softplus(a_raw[idx] + dt_bias[vh]));
  }
}

// Zero-barrier 1-Wave32 exact 3-Householder recurrent GDP scan over S[96, 64, 32] in FP32 registers.
// Each lane holds S[0..63, col] in 64 VGPRs; k_vec/q_vec are wave-uniform (scalar L1 broadcast).
// ZERO LDS and ZERO __syncthreads() across all T tokens!
// Grid: (96, 1, 1), Block: (32, 1, 1).
__global__ void __launch_bounds__(32) k_dory2_gdp_scan(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ v_conv,
    const float* __restrict__ decay,
    const float* __restrict__ beta,
    float* __restrict__ state_s,
    float* __restrict__ readout_out,
    uint32_t T,
    uint32_t v_stride) {
  const int vh = static_cast<int>(blockIdx.x);
  if (vh >= kDoryGdpValueHeads) return;
  const int kh = vh / kDoryGdpGroupSize;
  const int col = static_cast<int>(threadIdx.x);

  float* sh = state_s + static_cast<size_t>(vh) * kDoryGdpKeyDim * kDoryGdpValueDim;
  float lane[kDoryGdpKeyDim];
#pragma unroll
  for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) {
    lane[kd] = sh[kd * kDoryGdpValueDim + col];
  }

  for (uint32_t t = 0u; t < T; ++t) {
    const float dec = decay[static_cast<size_t>(t) * kDoryGdpValueHeads + vh];
#pragma unroll
    for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) {
      lane[kd] *= dec;
    }

    const float* v_row = v_conv + static_cast<size_t>(t) * v_stride;
#pragma unroll 1
    for (int u = 0; u < kDoryGdpUpdates; ++u) {
      const size_t sub = static_cast<size_t>(t) * kDoryGdpUpdates + u;
      const float* k_vec = k_norm + (sub * kDoryGdpKeyHeads + kh) * kDoryGdpKeyDim;
      float sk = 0.0f;
#pragma unroll
      for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) {
        sk = fmaf(lane[kd], k_vec[kd], sk);
      }
      const float target = v_row[(u * kDoryGdpValueHeads + vh) * kDoryGdpValueDim + col];
      const float b = beta[sub * kDoryGdpValueHeads + vh];
      const float delta = b * (target - sk);
#pragma unroll
      for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) {
        lane[kd] = fmaf(delta, k_vec[kd], lane[kd]);
      }
    }

    const float* q_vec = q_norm + (static_cast<size_t>(t) * kDoryGdpKeyHeads + kh) * kDoryGdpKeyDim;
    float ro = 0.0f;
#pragma unroll
    for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) {
      ro = fmaf(lane[kd], q_vec[kd], ro);
    }
    readout_out[(static_cast<size_t>(t) * kDoryGdpValueHeads + vh) * kDoryGdpValueDim + col] = ro;
  }

#pragma unroll
  for (int kd = 0; kd < kDoryGdpKeyDim; ++kd) {
    sh[kd * kDoryGdpValueDim + col] = lane[kd];
  }
}

// Per key-head group (12*32 = 384 dims) gated RMSNorm.
// Grid: (8, T, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gdp_gated_rmsnorm(
    const float* __restrict__ readout,
    const float* __restrict__ z,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    uint32_t T,
    float eps) {
  constexpr uint32_t kGroupWidth = 384u;
  const uint32_t kh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  if (kh >= static_cast<uint32_t>(kDoryGdpKeyHeads) || t >= T) return;

  const size_t base = static_cast<size_t>(t) * kDoryHidden + kh * kGroupWidth;
  const float* nw = norm_w + kh * kGroupWidth;

  float sq = 0.0f;
  for (uint32_t j = threadIdx.x; j < kGroupWidth; j += blockDim.x) {
    const float g = readout[base + j] * dory_silu(z[base + j]);
    out[base + j] = g;
    sq = fmaf(g, g, sq);
  }
  const float total_sq = block_reduce_sum(sq);
  const float inv = rsqrtf(total_sq / static_cast<float>(kGroupWidth) + eps);
  for (uint32_t j = threadIdx.x; j < kGroupWidth; j += blockDim.x) {
    out[base + j] *= inv * nw[j];
  }
}

// ---------------------------------------------------------------------------
// 4. Full NoPE Causal GQA Attention (24Q:8KV, head_dim=128, FP16 KV Cache)
// ---------------------------------------------------------------------------

// Append T tokens of K, V (FP32) into FP16 KV cache starting at `pos`.
// Grid: (ceil(T * kv_dim / 256), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_kv_append_fp16(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    uint32_t T,
    uint32_t pos,
    uint32_t kv_dim) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = T * kv_dim;
  if (idx >= total) return;
  const uint32_t t = idx / kv_dim;
  const uint32_t d = idx % kv_dim;
  const size_t dst = static_cast<size_t>(pos + t) * kv_dim + d;
  k_cache[dst] = f32_to_fp16_bits(k_in[idx]);
  v_cache[dst] = f32_to_fp16_bits(v_in[idx]);
}

// Shared zero-barrier Wave32 cooperative decode attention implementation (head_dim=128).
// Each Wave32 owns the full 128-dim head (4 consecutive FP16 values/lane = coalesced 8B uint2 loads)
// and streams its strided slice of [0, seq_len) with ZERO __syncthreads() inside the KV loop,
// followed by a single LDS merge across active waves (4 or 8 waves per WG).
__device__ __forceinline__ void dory2_gqa_decode_coop_impl(
    const float* __restrict__ q_head,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out_head,
    uint32_t kvh,
    uint32_t seq_len) noexcept {
  constexpr float kScale = 0.08838834764831844f;  // 1 / sqrt(128)
  constexpr uint32_t kKvStride = static_cast<uint32_t>(kDoryAttnKvHeads * kDoryAttnHeadDim);

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t n_waves = blockDim.x >> 5u;
  const uint32_t d0 = lane << 2u;  // 0, 4, ..., 124

  const float4 qf = *reinterpret_cast<const float4*>(q_head + d0);
  const float q0 = qf.x * kScale;
  const float q1 = qf.y * kScale;
  const float q2 = qf.z * kScale;
  const float q3 = qf.w * kScale;

  float m_max = -1e38f;
  float l_sum = 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

  const size_t kv_head_off = static_cast<size_t>(kvh) * kDoryAttnHeadDim + d0;
  for (uint32_t tt = wid; tt < seq_len; tt += n_waves) {
    const size_t off = static_cast<size_t>(tt) * kKvStride + kv_head_off;
    _Float16 k4[4];
    __builtin_memcpy(k4, k_cache + off, 8);
    const float dot = fmaf(q0, static_cast<float>(k4[0]),
                      fmaf(q1, static_cast<float>(k4[1]),
                      fmaf(q2, static_cast<float>(k4[2]),
                           q3 * static_cast<float>(k4[3]))));
    const float score = warp_reduce_sum(dot);

    const float m_new = fmaxf(m_max, score);
    const float alpha = (m_max > -1e20f) ? expf(m_max - m_new) : 0.0f;
    const float p = expf(score - m_new);

    _Float16 v4[4];
    __builtin_memcpy(v4, v_cache + off, 8);
    acc0 = fmaf(p, static_cast<float>(v4[0]), acc0 * alpha);
    acc1 = fmaf(p, static_cast<float>(v4[1]), acc1 * alpha);
    acc2 = fmaf(p, static_cast<float>(v4[2]), acc2 * alpha);
    acc3 = fmaf(p, static_cast<float>(v4[3]), acc3 * alpha);
    l_sum = l_sum * alpha + p;
    m_max = m_new;
  }

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  alignas(16) __shared__ float s_acc[8][kDoryAttnHeadDim];

  if (lane == 0u) {
    s_m[wid] = m_max;
    s_l[wid] = l_sum;
  }
  *reinterpret_cast<float4*>(&s_acc[wid][d0]) = make_float4(acc0, acc1, acc2, acc3);
  __syncthreads();

  if (wid == 0u) {
    float m_all = -1e38f;
    for (uint32_t w = 0u; w < n_waves; ++w) {
      if (s_l[w] > 0.0f) {
        m_all = fmaxf(m_all, s_m[w]);
      }
    }
    float l_all = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint32_t w = 0u; w < n_waves; ++w) {
      const float lw = s_l[w];
      if (lw > 0.0f) {
        const float sc = expf(s_m[w] - m_all);
        l_all += lw * sc;
        const float4 a = *reinterpret_cast<const float4*>(&s_acc[w][d0]);
        o0 = fmaf(a.x, sc, o0);
        o1 = fmaf(a.y, sc, o1);
        o2 = fmaf(a.z, sc, o2);
        o3 = fmaf(a.w, sc, o3);
      }
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    *reinterpret_cast<float4*>(out_head + d0) =
        make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
  }
}

// Fast zero-barrier Wave32 cooperative causal NoPE GQA decode attention (T < 16).
// Grid: (24, T, 1), Block: (256, 1, 1) (8 waves splitting seq_len, 192 waves across 40 CUs at T=1).
__global__ void __launch_bounds__(256) k_dory2_gqa_decode_fast(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos) {
  const uint32_t qh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || t >= T) return;

  const size_t q_off = (static_cast<size_t>(t) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory2_gqa_decode_coop_impl(q + q_off, k_cache, v_cache, out + q_off, qh / 3u, pos + t + 1u);
}

// Legacy entry point routed directly to the zero-barrier cooperative decode kernel.
// Grid: (24, T, 1), Block: (128 or 256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gqa_attn(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos) {
  const uint32_t qh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || t >= T) return;

  const size_t q_off = (static_cast<size_t>(t) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory2_gqa_decode_coop_impl(q + q_off, k_cache, v_cache, out + q_off, qh / 3u, pos + t + 1u);
}

// Tiled FlashAttention-2 Wave32 FP16 WMMA16 Prefill for NoPE GQA (24Q:8KV, head_dim=128, T >= 16).
// Grid: (8 /* kvh */, ceil(T / 16), 1), Block: (96, 1, 1) (3 Wave32s, 1 wave per GQA head g=0..2).
// Shares one K_tile[32][128] + V_tile[128][32] across all 3 GQA heads (30.25 KiB LDS -> 2 WGs/CU).
// Compiles with 0 VGPR/SGPR spills on both gfx1151 and gfx1201.
__global__ void __launch_bounds__(96, 2) k_dory2_gqa_prefill_fa2_wmma(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos) {
  alignas(16) __shared__ _Float16 sQ[3][16][136];
  alignas(16) __shared__ _Float16 sVT[128][36];
  union KvProbUnion {
    _Float16 sK[32][136];
    _Float16 sP[3][16][40];
  };
  alignas(16) __shared__ KvProbUnion sKP;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5u;   // 0, 1, 2
  const uint32_t lane = tid & 31u;  // 0..31
  const uint32_t l16 = lane & 15u;  // 0..15
  const uint32_t lhi = lane >> 4u;  // 0..1

  const uint32_t kvh = blockIdx.x;
  const uint32_t q_base = blockIdx.y * 16u;
  if (kvh >= static_cast<uint32_t>(kDoryAttnKvHeads) || q_base >= T) return;
  const uint32_t qh = kvh * 3u + wid;

  constexpr float kScale = 0.08838834764831844f;  // 1 / sqrt(128)
  const uint32_t q_col = lane << 2u;

  // 1. Load Q[16, 128] scaled by 1/sqrt(128) into sQ[wid] (coalesced float4 per lane).
#pragma unroll
  for (uint32_t r = 0u; r < 16u; ++r) {
    const uint32_t qr = q_base + r;
    _Float16 q4[4] = {static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f),
                      static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f)};
    if (qr < T) {
      const float4 qf = *reinterpret_cast<const float4*>(
          q + (static_cast<size_t>(qr) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim + q_col);
      q4[0] = static_cast<_Float16>(qf.x * kScale);
      q4[1] = static_cast<_Float16>(qf.y * kScale);
      q4[2] = static_cast<_Float16>(qf.z * kScale);
      q4[3] = static_cast<_Float16>(qf.w * kScale);
    }
    __builtin_memcpy(&sQ[wid][r][q_col], q4, 8);
  }

  f32_vec8_t o[8];
#pragma unroll
  for (int db = 0; db < 8; ++db) {
    o[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }
  f32_vec8_t m_row = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
  f32_vec8_t l_row = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const uint32_t q_rem = min(16u, T - q_base);
  const uint32_t max_kv_len = pos + q_base + q_rem;
  const uint32_t kv_stride = static_cast<uint32_t>(kDoryAttnKvHeads * kDoryAttnHeadDim);
  const size_t kvh_off = static_cast<size_t>(kvh) * kDoryAttnHeadDim;

  // 2. Stream K/V in BN=32 causal blocks across [0, max_kv_len).
  for (uint32_t kv_base = 0u; kv_base < max_kv_len; kv_base += 32u) {
    // 2.0 Cooperatively load K[32, 128] -> sK and V[32, 128] -> transposed sVT[128, 32].
#pragma unroll 2
    for (uint32_t step = 0u; step < 6u; ++step) {
      const uint32_t idx = tid + step * 96u;
      if (idx < 512u) {
        const uint32_t r = idx >> 4u;          // 0..31
        const uint32_t c = (idx & 15u) << 3u;  // 0, 8, ..., 120
        const uint32_t kv_pos = kv_base + r;
        if (kv_pos < max_kv_len) {
          const size_t g_off = static_cast<size_t>(kv_pos) * kv_stride + kvh_off + c;
          *reinterpret_cast<uint4*>(&sKP.sK[r][c]) =
              *reinterpret_cast<const uint4*>(k_cache + g_off);

          const uint4 vv = *reinterpret_cast<const uint4*>(v_cache + g_off);
          _Float16 v8[8];
          __builtin_memcpy(v8, &vv, 16);
#pragma unroll
          for (uint32_t j = 0u; j < 8u; ++j) {
            sVT[c + j][r] = v8[j];
          }
        } else {
          *reinterpret_cast<uint4*>(&sKP.sK[r][c]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (uint32_t j = 0u; j < 8u; ++j) {
            sVT[c + j][r] = static_cast<_Float16>(0.0f);
          }
        }
      }
    }
    __syncthreads();

    // 2a. S[16, 32] = Q[16, 128] @ K[32, 128]^T via 16 Wave32 FP16 WMMAs.
    f32_vec8_t s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
    for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
      const fp16_wmma_frag_t a_frag = ld_fp16_wmma_frag(&sQ[wid][l16][ks], lhi);
      const fp16_wmma_frag_t b0_frag = ld_fp16_wmma_frag(&sKP.sK[l16][ks], lhi);
      s0 = dory_wmma_f16(a_frag, b0_frag, s0);
      const fp16_wmma_frag_t b1_frag = ld_fp16_wmma_frag(&sKP.sK[16u + l16][ks], lhi);
      s1 = dory_wmma_f16(a_frag, b1_frag, s1);
    }
    __syncthreads();

    // 2b. Causal mask + exact FP32 16-lane subgroup online softmax -> sP[wid][16][32].
    const uint32_t k0 = kv_base + l16;
    const uint32_t k1 = kv_base + 16u + l16;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
      const uint32_t r_in_w = dory_wmma_row_off(lhi, i);
      const uint32_t qr = q_base + r_in_w;
      const uint32_t q_pos = pos + qr;
      const bool valid_q = (qr < T);
      const bool v0 = valid_q && (k0 <= q_pos);
      const bool v1 = valid_q && (k1 <= q_pos);
      const float sv0 = v0 ? s0[i] : -1e30f;
      const float sv1 = v1 ? s1[i] : -1e30f;

      float rmax = fmaxf(sv0, sv1);
      rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 32));
      rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 32));
      rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
      rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 32));

      const float m_old = m_row[i];
      const float m_new = fmaxf(m_old, rmax);
      const float alpha = (m_old > -1e20f && m_new > -1e20f) ? expf(m_old - m_new) : 0.0f;
      const float p0 = (v0 && m_new > -1e20f) ? expf(sv0 - m_new) : 0.0f;
      const float p1 = (v1 && m_new > -1e20f) ? expf(sv1 - m_new) : 0.0f;

      float rsum = p0 + p1;
      rsum += __shfl_xor(rsum, 8, 32);
      rsum += __shfl_xor(rsum, 4, 32);
      rsum += __shfl_xor(rsum, 2, 32);
      rsum += __shfl_xor(rsum, 1, 32);

      m_row[i] = m_new;
      l_row[i] = l_row[i] * alpha + rsum;
#pragma unroll
      for (int db = 0; db < 8; ++db) {
        o[db][i] *= alpha;
      }

      sKP.sP[wid][r_in_w][l16] = static_cast<_Float16>(p0);
      sKP.sP[wid][r_in_w][16u + l16] = static_cast<_Float16>(p1);
    }
    __syncthreads();

    // 2c. O[16, 128] += P[16, 32] @ V[32, 128] via 16 Wave32 FP16 WMMAs.
#pragma unroll
    for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
      const fp16_wmma_frag_t p_frag = ld_fp16_wmma_frag(&sKP.sP[wid][l16][ks], lhi);
#pragma unroll
      for (int db = 0; db < 8; ++db) {
        const fp16_wmma_frag_t v_frag = ld_fp16_wmma_frag(&sVT[db * 16u + l16][ks], lhi);
        o[db] = dory_wmma_f16(p_frag, v_frag, o[db]);
      }
    }
    __syncthreads();
  }

  // 3. Final normalization and FP32 output store.
#pragma unroll
  for (uint32_t i = 0u; i < 8u; ++i) {
    const uint32_t qr = q_base + dory_wmma_row_off(lhi, i);
    if (qr < T) {
      const float inv_l = (l_row[i] > 0.0f) ? (1.0f / l_row[i]) : 0.0f;
      float* orow = out + (static_cast<size_t>(qr) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
#pragma unroll
      for (int db = 0; db < 8; ++db) {
        orow[db * 16u + l16] = o[db][i] * inv_l;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 4b. Full NoPE Causal GQA Attention — BlendQ KV (K=FWHT-128 TQ8, V=FWHT-128 TQ4)
//     Bit-exact with kps::keel::tq_kv (turboquant_kv.hpp) and Metal/CUDA/ZE.
// ---------------------------------------------------------------------------

// Shared Wave32 per-(token, kv_head) BlendQ KV quantization helper.
// One Wave32 (lane 0..31, 4 contiguous dims/lane) rotates K and V via FWHT-128(salt)
// and writes K as TQ8 (128B int8 + 2B FP16 scale at +1024) and V as TQ4 (64B nibbles
// + 2B FP16 MSE-optimal alpha_V at +512).
__device__ __forceinline__ void dory2_kv_append_blendq_head_impl(
    const float* __restrict__ k_head_in,
    const float* __restrict__ v_head_in,
    uint8_t* __restrict__ k_row_out,
    uint8_t* __restrict__ v_row_out,
    uint32_t vattn,
    uint32_t kvh,
    uint32_t lane,
    bool v_is_tq8 = false) noexcept {
  const uint32_t salt =
      kps::keel::tq_kv::dev_fwht_kv_salt(static_cast<int32_t>(vattn), static_cast<int32_t>(kvh));
  const uint32_t d4 = lane << 2u;
  const float tq4_lut = kps::keel::tq_kv::dev_tq4_lut_init(static_cast<int32_t>(lane));

  // K -> FWHT-128(salt) -> TQ8 symmetric int8 [-127..127] + FP16 scale
  float4 kv = *reinterpret_cast<const float4*>(k_head_in + d4);
  kps::keel::tq_kv::dev_fwht128_wave32_contig(
      kv, static_cast<int32_t>(lane), /*inverse=*/false, salt);
  float amax = fmaxf(fmaxf(fabsf(kv.x), fabsf(kv.y)), fmaxf(fabsf(kv.z), fabsf(kv.w)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, off, 32));
  }
  const uint16_t k_scale_bits = f32_to_fp16_bits(fmaxf(amax * (1.0f / 127.0f), 1e-8f));
  const float k_scale_f = fp16_bits_to_f32(k_scale_bits);
  auto quant_k_i8 = [k_scale_f](float x) noexcept -> uint32_t {
    if (!(k_scale_f > 0.0f)) return 0u;
    int32_t q = static_cast<int32_t>(rintf(x / k_scale_f));
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    return static_cast<uint32_t>(static_cast<int8_t>(q)) & 0xFFu;
  };
  const uint32_t k_pk4 = quant_k_i8(kv.x) | (quant_k_i8(kv.y) << 8u) |
                         (quant_k_i8(kv.z) << 16u) | (quant_k_i8(kv.w) << 24u);
  *reinterpret_cast<uint32_t*>(k_row_out + kvh * 128u + d4) = k_pk4;
  if (lane == 0u) {
    *reinterpret_cast<uint16_t*>(k_row_out + kDoryTq8KScaleOff + kvh * 2u) = k_scale_bits;
  }

  // V -> FWHT-128(salt) -> TQ8 symmetric int8 (v_is_tq8) or TQ4 Lloyd-Max
  float4 vv = *reinterpret_cast<const float4*>(v_head_in + d4);
  kps::keel::tq_kv::dev_fwht128_wave32_contig(
      vv, static_cast<int32_t>(lane), /*inverse=*/false, salt);
  if (v_is_tq8) {
    float v_amax = fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v_amax = fmaxf(v_amax, __shfl_xor(v_amax, off, 32));
    }
    const uint16_t v_scale_bits = f32_to_fp16_bits(fmaxf(v_amax * (1.0f / 127.0f), 1e-8f));
    const float v_scale_f = fp16_bits_to_f32(v_scale_bits);
    auto quant_v_i8 = [v_scale_f](float x) noexcept -> uint32_t {
      if (!(v_scale_f > 0.0f)) return 0u;
      int32_t q = static_cast<int32_t>(rintf(x / v_scale_f));
      q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
      return static_cast<uint32_t>(static_cast<int8_t>(q)) & 0xFFu;
    };
    const uint32_t v_pk4_i8 = quant_v_i8(vv.x) | (quant_v_i8(vv.y) << 8u) |
                              (quant_v_i8(vv.z) << 16u) | (quant_v_i8(vv.w) << 24u);
    *reinterpret_cast<uint32_t*>(v_row_out + kvh * 128u + d4) = v_pk4_i8;
    if (lane == 0u) {
      *reinterpret_cast<uint16_t*>(v_row_out + kDoryTq8KScaleOff + kvh * 2u) = v_scale_bits;
    }
    return;
  }
  float uu = fmaf(vv.x, vv.x, fmaf(vv.y, vv.y, fmaf(vv.z, vv.z, vv.w * vv.w)));
  uu = warp_reduce_sum(uu);
  const float rms = sqrtf(uu * (1.0f / 128.0f));
  uint16_t v_pk4 = 0u;
  uint16_t v_scale_bits = 0u;
  if (rms > 1e-12f) {
    const float inv_rms = 1.0f / rms;
    const uint32_t q0 = kps::keel::tq_kv::dev_tq4_quantize(vv.x * inv_rms);
    const uint32_t q1 = kps::keel::tq_kv::dev_tq4_quantize(vv.y * inv_rms);
    const uint32_t q2 = kps::keel::tq_kv::dev_tq4_quantize(vv.z * inv_rms);
    const uint32_t q3 = kps::keel::tq_kv::dev_tq4_quantize(vv.w * inv_rms);
    const float c0 = __shfl(tq4_lut, static_cast<int>(q0), 16);
    const float c1 = __shfl(tq4_lut, static_cast<int>(q1), 16);
    const float c2 = __shfl(tq4_lut, static_cast<int>(q2), 16);
    const float c3 = __shfl(tq4_lut, static_cast<int>(q3), 16);
    const float uz = warp_reduce_sum(fmaf(vv.x, c0, fmaf(vv.y, c1, fmaf(vv.z, c2, vv.w * c3))));
    const float zz = warp_reduce_sum(fmaf(c0, c0, fmaf(c1, c1, fmaf(c2, c2, c3 * c3))));
    const float alpha_v = uz / fmaxf(zz, 1e-12f);
    v_pk4 = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
    v_scale_bits = f32_to_fp16_bits(alpha_v);
  }
  *reinterpret_cast<uint16_t*>(v_row_out + kvh * 64u + (lane << 1u)) = v_pk4;
  if (lane == 0u) {
    *reinterpret_cast<uint16_t*>(v_row_out + kDoryTq4VScaleOff + kvh * 2u) = v_scale_bits;
  }
}

__device__ __forceinline__ int dory2_phys_tok(int tok_pos, const int* pt) noexcept {
  return (pt == nullptr) ? tok_pos : ((pt[tok_pos >> 4] << 4) | (tok_pos & 15));
}

// Append T tokens of K, V (FP32) into BlendQ KV cache (K=TQ8 1040B/tok, V=TQ4 528B/tok).
// Supports static contiguous KV (page_table == nullptr) or elastic paged KV (16 tok/page).
// Grid: (T, 1, 1), Block: (256, 1, 1) (8 Wave32s = 1 wave per KV head 0..7).
__global__ void __launch_bounds__(256) k_dory2_kv_append_blendq(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int* __restrict__ page_table) {
  const uint32_t t = blockIdx.x;
  const uint32_t kvh = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  if (t >= T || kvh >= static_cast<uint32_t>(kDoryAttnKvHeads)) return;

  const size_t src_off = (static_cast<size_t>(t) * kDoryAttnKvHeads + kvh) * kDoryAttnHeadDim;
  const size_t phys_tok =
      static_cast<size_t>(dory2_phys_tok(static_cast<int>(pos + t), page_table));
  uint8_t* k_row = k_cache + phys_tok * kDoryTq8KRowBytes;
  uint8_t* v_row = v_cache + phys_tok * kDoryTq4VRowBytes;
  dory2_kv_append_blendq_head_impl(
      k_in + src_off, v_in + src_off, k_row, v_row, vattn, kvh, lane);
}

// Shared zero-barrier Wave32 cooperative BlendQ decode attention (head_dim=128).
// Rotates Q ONCE on entry via FWHT-128(salt), dots directly against int8 TQ8 K * k_scale,
// accumulates O_rot += prob * (tq4_centroid(nibble) * v_scale) via 1-instr permute LUT,
// merges across active waves, and applies inverse FWHT-128(salt) ONCE on exit.
__device__ __forceinline__ void dory2_gqa_decode_coop_blendq_impl(
    const float* __restrict__ q_head,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out_head,
    uint32_t vattn,
    uint32_t kvh,
    uint32_t seq_len,
    const int* __restrict__ page_table,
    bool v_is_tq8 = false) noexcept {
  constexpr float kScale = 0.08838834764831844f;  // 1 / sqrt(128)

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t n_waves = blockDim.x >> 5u;
  const uint32_t d0 = lane << 2u;  // 0, 4, ..., 124
  const uint32_t salt =
      kps::keel::tq_kv::dev_fwht_kv_salt(static_cast<int32_t>(vattn), static_cast<int32_t>(kvh));
  const float tq4_lut = kps::keel::tq_kv::dev_tq4_lut_init(static_cast<int32_t>(lane));

  float4 qf = *reinterpret_cast<const float4*>(q_head + d0);
  kps::keel::tq_kv::dev_fwht128_wave32_contig(
      qf, static_cast<int32_t>(lane), /*inverse=*/false, salt);
  const float q0 = qf.x * kScale;
  const float q1 = qf.y * kScale;
  const float q2 = qf.z * kScale;
  const float q3 = qf.w * kScale;

  float m_max = -1e38f;
  float l_sum = 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

  const size_t k_head_off = static_cast<size_t>(kvh) * kDoryAttnHeadDim + d0;
  const size_t k_sc_off = static_cast<size_t>(kDoryTq8KScaleOff) + static_cast<size_t>(kvh) * 2u;
  const size_t v_row_bytes = v_is_tq8 ? kDoryTq8KRowBytes : kDoryTq4VRowBytes;
  const size_t v_head_off =
      v_is_tq8 ? k_head_off : (static_cast<size_t>(kvh) * (kDoryAttnHeadDim / 2u) + (lane << 1u));
  const size_t v_sc_off =
      static_cast<size_t>(v_is_tq8 ? kDoryTq8KScaleOff : kDoryTq4VScaleOff) + static_cast<size_t>(kvh) * 2u;

  for (uint32_t tt = wid; tt < seq_len; tt += n_waves) {
    const size_t phys_tt =
        static_cast<size_t>(dory2_phys_tok(static_cast<int>(tt), page_table));
    const uint8_t* k_row = k_cache + phys_tt * kDoryTq8KRowBytes;
    const uint32_t k_pk4 = *reinterpret_cast<const uint32_t*>(k_row + k_head_off);
    const float k_sc = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(k_row + k_sc_off));
    const float k0 = static_cast<float>(static_cast<int8_t>(k_pk4 & 0xFFu));
    const float k1 = static_cast<float>(static_cast<int8_t>((k_pk4 >> 8u) & 0xFFu));
    const float k2 = static_cast<float>(static_cast<int8_t>((k_pk4 >> 16u) & 0xFFu));
    const float k3 = static_cast<float>(static_cast<int8_t>((k_pk4 >> 24u) & 0xFFu));
    const float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
    const float score = warp_reduce_sum(dot) * k_sc;

    const float m_new = fmaxf(m_max, score);
    const float alpha = (m_max > -1e20f) ? expf(m_max - m_new) : 0.0f;
    const float p = expf(score - m_new);

    const uint8_t* v_row = v_cache + phys_tt * v_row_bytes;
    const float v_sc = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(v_row + v_sc_off));
    const float pv = p * v_sc;
    float c0, c1, c2, c3;
    if (v_is_tq8) {
      const uint32_t v_pk4_i8 = *reinterpret_cast<const uint32_t*>(v_row + v_head_off);
      c0 = static_cast<float>(static_cast<int8_t>(v_pk4_i8 & 0xFFu));
      c1 = static_cast<float>(static_cast<int8_t>((v_pk4_i8 >> 8u) & 0xFFu));
      c2 = static_cast<float>(static_cast<int8_t>((v_pk4_i8 >> 16u) & 0xFFu));
      c3 = static_cast<float>(static_cast<int8_t>((v_pk4_i8 >> 24u) & 0xFFu));
    } else {
      const uint16_t v_pk4 = *reinterpret_cast<const uint16_t*>(v_row + v_head_off);
      c0 = __shfl(tq4_lut, static_cast<int>(v_pk4 & 0x0Fu), 16);
      c1 = __shfl(tq4_lut, static_cast<int>((v_pk4 >> 4u) & 0x0Fu), 16);
      c2 = __shfl(tq4_lut, static_cast<int>((v_pk4 >> 8u) & 0x0Fu), 16);
      c3 = __shfl(tq4_lut, static_cast<int>((v_pk4 >> 12u) & 0x0Fu), 16);
    }
    acc0 = fmaf(pv, c0, acc0 * alpha);
    acc1 = fmaf(pv, c1, acc1 * alpha);
    acc2 = fmaf(pv, c2, acc2 * alpha);
    acc3 = fmaf(pv, c3, acc3 * alpha);
    l_sum = l_sum * alpha + p;
    m_max = m_new;
  }

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  alignas(16) __shared__ float s_acc[8][kDoryAttnHeadDim];

  if (lane == 0u) {
    s_m[wid] = m_max;
    s_l[wid] = l_sum;
  }
  *reinterpret_cast<float4*>(&s_acc[wid][d0]) = make_float4(acc0, acc1, acc2, acc3);
  __syncthreads();

  if (wid == 0u) {
    float m_all = -1e38f;
    for (uint32_t w = 0u; w < n_waves; ++w) {
      if (s_l[w] > 0.0f) {
        m_all = fmaxf(m_all, s_m[w]);
      }
    }
    float l_all = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint32_t w = 0u; w < n_waves; ++w) {
      const float lw = s_l[w];
      if (lw > 0.0f) {
        const float sc = expf(s_m[w] - m_all);
        l_all += lw * sc;
        const float4 a = *reinterpret_cast<const float4*>(&s_acc[w][d0]);
        o0 = fmaf(a.x, sc, o0);
        o1 = fmaf(a.y, sc, o1);
        o2 = fmaf(a.z, sc, o2);
        o3 = fmaf(a.w, sc, o3);
      }
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    float4 out_rot = make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
    kps::keel::tq_kv::dev_fwht128_wave32_contig(
        out_rot, static_cast<int32_t>(lane), /*inverse=*/true, salt);
    *reinterpret_cast<float4*>(out_head + d0) = out_rot;
  }
}

// Fast zero-barrier Wave32 cooperative causal NoPE GQA BlendQ decode attention (T < 16).
// Grid: (24, T, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gqa_decode_fast_blendq(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int* __restrict__ page_table) {
  const uint32_t qh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || t >= T) return;

  const size_t q_off = (static_cast<size_t>(t) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory2_gqa_decode_coop_blendq_impl(
      q + q_off, k_cache, v_cache, out + q_off, vattn, qh / 3u, pos + t + 1u, page_table);
}

// General entry point routed directly to the zero-barrier cooperative BlendQ decode kernel.
// Grid: (24, T, 1), Block: (128 or 256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gqa_attn_blendq(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int* __restrict__ page_table) {
  const uint32_t qh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || t >= T) return;

  const size_t q_off = (static_cast<size_t>(t) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory2_gqa_decode_coop_blendq_impl(
      q + q_off, k_cache, v_cache, out + q_off, vattn, qh / 3u, pos + t + 1u, page_table);
}

// Tiled FlashAttention-2 Wave32 FP16 WMMA16 Prefill for BlendQ KV (K=TQ8, V=TQ4, T >= 16).
// Rotates Q[16, 128] ONCE on entry via FWHT-128(salt), unpacks TQ8 K / TQ4 V tiles into
// shared sK[32][136] & transposed sVT[128][36] (30.25 KiB LDS -> 2 WGs/CU), runs WMMA16
// in rotated space, and inverse-rotates O ONCE on exit via aliased sKP.sOut (0 extra LDS).
// Grid: (8 /* kvh */, ceil(T / 16), 1), Block: (96, 1, 1).
__device__ __forceinline__ void dory2_gqa_prefill_fa2_tq_impl(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int* __restrict__ page_table,
    bool v_is_tq8) noexcept {
  alignas(16) __shared__ _Float16 sQ[3][16][136];
  alignas(16) __shared__ _Float16 sVT[128][36];
  union KvProbOutUnion {
    _Float16 sK[32][136];
    _Float16 sP[3][16][40];
    float sOut[3][2][128];
  };
  alignas(16) __shared__ KvProbOutUnion sKP;

  const uint32_t tid = threadIdx.x;
  const uint32_t wid = tid >> 5u;   // 0, 1, 2
  const uint32_t lane = tid & 31u;  // 0..31
  const uint32_t l16 = lane & 15u;  // 0..15
  const uint32_t lhi = lane >> 4u;  // 0..1

  const uint32_t kvh = blockIdx.x;
  const uint32_t q_base = blockIdx.y * 16u;
  if (kvh >= static_cast<uint32_t>(kDoryAttnKvHeads) || q_base >= T) return;
  const uint32_t qh = kvh * 3u + wid;

  constexpr float kScale = 0.08838834764831844f;  // 1 / sqrt(128)
  const uint32_t q_col = lane << 2u;
  const uint32_t salt =
      kps::keel::tq_kv::dev_fwht_kv_salt(static_cast<int32_t>(vattn), static_cast<int32_t>(kvh));
  const float tq4_lut = kps::keel::tq_kv::dev_tq4_lut_init(static_cast<int32_t>(lane));

  // 1. Load Q[16, 128], rotate ONCE via FWHT-128(salt), scale by 1/sqrt(128), store into sQ[wid].
#pragma unroll 1
  for (uint32_t r = 0u; r < 16u; ++r) {
    const uint32_t qr = q_base + r;
    float4 qf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (qr < T) {
      qf = *reinterpret_cast<const float4*>(
          q + (static_cast<size_t>(qr) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim + q_col);
      kps::keel::tq_kv::dev_fwht128_wave32_contig(
          qf, static_cast<int32_t>(lane), /*inverse=*/false, salt);
      qf.x *= kScale;
      qf.y *= kScale;
      qf.z *= kScale;
      qf.w *= kScale;
    }
    _Float16 q4[4] = {static_cast<_Float16>(qf.x), static_cast<_Float16>(qf.y),
                      static_cast<_Float16>(qf.z), static_cast<_Float16>(qf.w)};
    __builtin_memcpy(&sQ[wid][r][q_col], q4, 8);
  }

  f32_vec8_t o[8];
#pragma unroll
  for (int db = 0; db < 8; ++db) {
    o[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }
  f32_vec8_t m_row = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
  f32_vec8_t l_row = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const uint32_t q_rem = min(16u, T - q_base);
  const uint32_t max_kv_len = pos + q_base + q_rem;
  const size_t k_head_base = static_cast<size_t>(kvh) * kDoryAttnHeadDim;
  const size_t k_sc_off = static_cast<size_t>(kDoryTq8KScaleOff) + static_cast<size_t>(kvh) * 2u;
  const size_t v_head_base = static_cast<size_t>(kvh) * (kDoryAttnHeadDim / 2u);
  const size_t v_sc_off = static_cast<size_t>(kDoryTq4VScaleOff) + static_cast<size_t>(kvh) * 2u;

  // 2. Stream K (TQ8) / V (TQ4) in BN=32 causal blocks across [0, max_kv_len).
  // Each BN=32 block spans at most 2 logical 16-token pages -> hoist 2 scalar page lookups per tile.
  for (uint32_t kv_base = 0u; kv_base < max_kv_len; kv_base += 32u) {
    const uint32_t p0_base =
        (page_table == nullptr)
            ? kv_base
            : static_cast<uint32_t>(page_table[kv_base >> 4u] << 4);
    const uint32_t p1_base =
        (page_table == nullptr)
            ? (kv_base + 16u)
            : ((kv_base + 16u < max_kv_len)
                   ? static_cast<uint32_t>(page_table[(kv_base >> 4u) + 1u] << 4)
                   : 0u);
    // 2.0 Cooperatively unpack K[32, 128] -> sK and V[32, 128] -> transposed sVT[128, 32].
#pragma unroll 1
    for (uint32_t step = 0u; step < 6u; ++step) {
      const uint32_t idx = tid + step * 96u;
      if (idx < 512u) {
        const uint32_t r = idx >> 4u;          // 0..31
        const uint32_t c = (idx & 15u) << 3u;  // 0, 8, ..., 120
        const uint32_t kv_pos = kv_base + r;
        const bool valid_kv = (kv_pos < max_kv_len);
        const size_t phys_kv =
            valid_kv ? static_cast<size_t>(((r < 16u) ? p0_base : p1_base) | (r & 15u)) : 0u;
        if (valid_kv) {
          const uint8_t* k_row = k_cache + phys_kv * kDoryTq8KRowBytes;
          const uint2 k_pk8 = *reinterpret_cast<const uint2*>(k_row + k_head_base + c);
          const float k_sc = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(k_row + k_sc_off));
          *reinterpret_cast<uint4*>(&sKP.sK[r][c]) =
              kps::keel::tq_kv::dev_tq8_unpack8_f16(k_pk8, k_sc);
        } else {
          *reinterpret_cast<uint4*>(&sKP.sK[r][c]) = make_uint4(0u, 0u, 0u, 0u);
        }

        if (v_is_tq8) {
          uint2 v_pk8_i8 = make_uint2(0u, 0u);
          float v_sc = 0.0f;
          if (valid_kv) {
            const uint8_t* v_row = v_cache + phys_kv * kDoryTq8KRowBytes;
            v_pk8_i8 = *reinterpret_cast<const uint2*>(v_row + k_head_base + c);
            v_sc = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(v_row + k_sc_off));
          }
#pragma unroll
          for (uint32_t j = 0u; j < 4u; ++j) {
            sVT[c + j][r] = static_cast<_Float16>(
                static_cast<float>(static_cast<int8_t>((v_pk8_i8.x >> (j * 8u)) & 0xFFu)) * v_sc);
            sVT[c + 4u + j][r] = static_cast<_Float16>(
                static_cast<float>(static_cast<int8_t>((v_pk8_i8.y >> (j * 8u)) & 0xFFu)) * v_sc);
          }
        } else {
          uint32_t v_pk8 = 0u;
          float v_sc = 0.0f;
          if (valid_kv) {
            const uint8_t* v_row = v_cache + phys_kv * kDoryTq4VRowBytes;
            v_pk8 = *reinterpret_cast<const uint32_t*>(v_row + v_head_base + (c >> 1u));
            v_sc = fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(v_row + v_sc_off));
          }
#pragma unroll
          for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t nib = (v_pk8 >> (j * 4u)) & 0x0Fu;
            sVT[c + j][r] =
                static_cast<_Float16>(__shfl(tq4_lut, static_cast<int>(nib), 16) * v_sc);
          }
        }
      }
    }
    __syncthreads();

    // 2a. S[16, 32] = Q_rot[16, 128] @ K_rot[32, 128]^T via 16 Wave32 FP16 WMMAs.
    f32_vec8_t s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
    for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
      const fp16_wmma_frag_t a_frag = ld_fp16_wmma_frag(&sQ[wid][l16][ks], lhi);
      const fp16_wmma_frag_t b0_frag = ld_fp16_wmma_frag(&sKP.sK[l16][ks], lhi);
      s0 = dory_wmma_f16(a_frag, b0_frag, s0);
      const fp16_wmma_frag_t b1_frag = ld_fp16_wmma_frag(&sKP.sK[16u + l16][ks], lhi);
      s1 = dory_wmma_f16(a_frag, b1_frag, s1);
    }
    __syncthreads();

    // 2b. Causal mask + exact FP32 16-lane subgroup online softmax -> sP[wid][16][32].
    const uint32_t k0 = kv_base + l16;
    const uint32_t k1 = kv_base + 16u + l16;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
      const uint32_t r_in_w = dory_wmma_row_off(lhi, i);
      const uint32_t qr = q_base + r_in_w;
      const uint32_t q_pos = pos + qr;
      const bool valid_q = (qr < T);
      const bool v0 = valid_q && (k0 <= q_pos);
      const bool v1 = valid_q && (k1 <= q_pos);
      const float sv0 = v0 ? s0[i] : -1e30f;
      const float sv1 = v1 ? s1[i] : -1e30f;

      float rmax = fmaxf(sv0, sv1);
      rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 32));
      rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 32));
      rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
      rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 32));

      const float m_old = m_row[i];
      const float m_new = fmaxf(m_old, rmax);
      const float alpha = (m_old > -1e20f && m_new > -1e20f) ? expf(m_old - m_new) : 0.0f;
      const float p0 = (v0 && m_new > -1e20f) ? expf(sv0 - m_new) : 0.0f;
      const float p1 = (v1 && m_new > -1e20f) ? expf(sv1 - m_new) : 0.0f;

      float rsum = p0 + p1;
      rsum += __shfl_xor(rsum, 8, 32);
      rsum += __shfl_xor(rsum, 4, 32);
      rsum += __shfl_xor(rsum, 2, 32);
      rsum += __shfl_xor(rsum, 1, 32);

      m_row[i] = m_new;
      l_row[i] = l_row[i] * alpha + rsum;
#pragma unroll
      for (int db = 0; db < 8; ++db) {
        o[db][i] *= alpha;
      }

      sKP.sP[wid][r_in_w][l16] = static_cast<_Float16>(p0);
      sKP.sP[wid][r_in_w][16u + l16] = static_cast<_Float16>(p1);
    }
    __syncthreads();

    // 2c. O_rot[16, 128] += P[16, 32] @ V_rot[32, 128] via 16 Wave32 FP16 WMMAs.
#pragma unroll
    for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
      const fp16_wmma_frag_t p_frag = ld_fp16_wmma_frag(&sKP.sP[wid][l16][ks], lhi);
#pragma unroll
      for (int db = 0; db < 8; ++db) {
        const fp16_wmma_frag_t v_frag = ld_fp16_wmma_frag(&sVT[db * 16u + l16][ks], lhi);
        o[db] = dory_wmma_f16(p_frag, v_frag, o[db]);
      }
    }
    __syncthreads();
  }

  // 3. Normalize O_rot into aliased sKP.sOut, inverse FWHT-128 ONCE per row, coalesced float4 store.
#pragma unroll 1
  for (uint32_t i = 0u; i < 8u; ++i) {
    const float inv_l = (l_row[i] > 0.0f) ? (1.0f / l_row[i]) : 0.0f;
#pragma unroll
    for (int db = 0; db < 8; ++db) {
      sKP.sOut[wid][lhi][db * 16u + l16] = o[db][i] * inv_l;
    }
    __syncthreads();
#pragma unroll 1
    for (uint32_t h = 0u; h < 2u; ++h) {
      const uint32_t qr = q_base + dory_wmma_row_off(h, i);
      if (qr < T) {
        float4 ov = *reinterpret_cast<const float4*>(&sKP.sOut[wid][h][q_col]);
        kps::keel::tq_kv::dev_fwht128_wave32_contig(
            ov, static_cast<int32_t>(lane), /*inverse=*/true, salt);
        *reinterpret_cast<float4*>(
            out + (static_cast<size_t>(qr) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim + q_col) = ov;
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(96, 2) k_dory2_gqa_prefill_fa2_blendq(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int* __restrict__ page_table) {
  dory2_gqa_prefill_fa2_tq_impl(q, k_cache, v_cache, out, T, pos, vattn, page_table, false);
}

__global__ void __launch_bounds__(96, 2) k_dory2_gqa_prefill_fa2_tq8(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int* __restrict__ page_table) {
  dory2_gqa_prefill_fa2_tq_impl(q, k_cache, v_cache, out, T, pos, vattn, page_table, true);
}

__global__ void __launch_bounds__(256) k_dory2_kv_append_tq8(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int* __restrict__ page_table) {
  const uint32_t t = blockIdx.x;
  const uint32_t kvh = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  if (t >= T || kvh >= static_cast<uint32_t>(kDoryAttnKvHeads)) return;
  const size_t src_off = (static_cast<size_t>(t) * kDoryAttnKvHeads + kvh) * kDoryAttnHeadDim;
  const size_t phys_tok =
      static_cast<size_t>(dory2_phys_tok(static_cast<int>(pos + t), page_table));
  uint8_t* k_row = k_cache + phys_tok * kDoryTq8KRowBytes;
  uint8_t* v_row = v_cache + phys_tok * kDoryTq8KRowBytes;
  dory2_kv_append_blendq_head_impl(
      k_in + src_off, v_in + src_off, k_row, v_row, vattn, kvh, lane, true);
}

__global__ void __launch_bounds__(256) k_dory2_gqa_decode_fast_tq8(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int* __restrict__ page_table) {
  const uint32_t qh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || t >= T) return;
  const size_t q_off = (static_cast<size_t>(t) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory2_gqa_decode_coop_blendq_impl(
      q + q_off, k_cache, v_cache, out + q_off, vattn, qh / 3u, pos + t + 1u, page_table, true);
}

__global__ void __launch_bounds__(256) k_dory2_gqa_attn_tq8(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t T,
    uint32_t pos,
    uint32_t vattn,
    const int* __restrict__ page_table) {
  const uint32_t qh = blockIdx.x;
  const uint32_t t = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || t >= T) return;
  const size_t q_off = (static_cast<size_t>(t) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory2_gqa_decode_coop_blendq_impl(
      q + q_off, k_cache, v_cache, out + q_off, vattn, qh / 3u, pos + t + 1u, page_table, true);
}

// ---------------------------------------------------------------------------
// 5. ELR Loop Seam Entry & Adaptive-Delta State Update / Exit Kernels
// ---------------------------------------------------------------------------

// Loop seam entry. Grid: (M, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_seam_entry(
    const float* __restrict__ state,
    const float* __restrict__ h_in,
    const float* __restrict__ entry_norm,
    const float* __restrict__ entry_gamma,
    const float* __restrict__ entry_beta,
    const float* __restrict__ input_mix,
    float* __restrict__ loop_input_out,
    float* __restrict__ cur_out,
    uint32_t M,
    uint32_t D,
    uint32_t depth,
    float eps) {
  const uint32_t m = blockIdx.x;
  if (m >= M) return;
  const size_t row = static_cast<size_t>(m) * D;

  float sq = 0.0f;
  for (uint32_t j = threadIdx.x; j < D; j += blockDim.x) {
    const float li = state[row + j] + h_in[row + j];
    loop_input_out[row + j] = li;
    if (depth == 0u) {
      cur_out[row + j] = li;
    } else {
      sq = fmaf(li, li, sq);
    }
  }
  if (depth == 0u) return;

  const float total_sq = block_reduce_sum(sq);
  const float inv = rsqrtf(total_sq / static_cast<float>(D) + eps);
  for (uint32_t j = threadIdx.x; j < D; j += blockDim.x) {
    const float nrm = loop_input_out[row + j] * inv * entry_norm[j];
    cur_out[row + j] = fmaf(1.0f + entry_gamma[j], nrm,
                            fmaf(input_mix[j], h_in[row + j], entry_beta[j]));
  }
}

// State update + exit gate. Grid: (ceil(M * D / 256), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_state_update_exit(
    float* __restrict__ state,
    const float* __restrict__ cur,
    const float* __restrict__ update_proj,
    const float* __restrict__ base_alpha_raw,
    const float* __restrict__ exit_gate,
    uint32_t M,
    uint32_t D,
    uint32_t depth) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t total = M * D;
  if (idx >= total) return;
  const uint32_t j = idx % D;
  const float st = state[idx];
  const float beta = dory_sigmoid(update_proj[idx]) * dory_softplus(base_alpha_raw[j]);
  const float new_state = fmaf(beta, cur[idx] - st, st);
  const float prior = (depth == 0u) ? 1.0f : 0.0f;
  state[idx] = fmaf(prior + exit_gate[j], new_state - st, st);
}

// ---------------------------------------------------------------------------
// 6. Argmax & Calibration Hessian Accumulation Kernels
// ---------------------------------------------------------------------------

// Greedy argmax over vocab logits. Grid: (M, 1, 1) (M=1..8), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_argmax(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_idx,
    uint32_t vocab) {
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  const uint32_t row = blockIdx.x;
  const float* __restrict__ row_logits = logits + static_cast<size_t>(row) * vocab;

  float best_v = -1e38f;
  int32_t best_i = 0;
  for (uint32_t i = threadIdx.x; i < vocab; i += blockDim.x) {
    const float v = row_logits[i];
    if (i == threadIdx.x || v > best_v || (v == best_v && static_cast<int32_t>(i) < best_i)) {
      best_v = v;
      best_i = static_cast<int32_t>(i);
    }
  }
  s_val[threadIdx.x] = best_v;
  s_idx[threadIdx.x] = best_i;
  __syncthreads();

  for (uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
    if (threadIdx.x < stride) {
      const float ov = s_val[threadIdx.x + stride];
      const int32_t oi = s_idx[threadIdx.x + stride];
      if (ov > s_val[threadIdx.x] || (ov == s_val[threadIdx.x] && oi < s_idx[threadIdx.x])) {
        s_val[threadIdx.x] = ov;
        s_idx[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0u) {
    out_idx[row] = s_idx[0];
  }
}

// Accumulate diagonal of H = X^T X. Grid: (ceil(K/256), 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gram_diag(
    const float* __restrict__ x,
    float* __restrict__ diag_out,
    uint32_t M,
    uint32_t K) {
  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= K) return;
  float acc = 0.0f;
  for (uint32_t m = 0u; m < M; ++m) {
    const float v = x[static_cast<size_t>(m) * K + k];
    acc = fmaf(v, v, acc);
  }
  diag_out[k] = acc;
}

// Accumulate block-128 Gram matrices H_b[128, 128] = X_b^T X_b.
// Grid: (K / 128, 128, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gram_block128(
    const float* __restrict__ x,
    float* __restrict__ blk_out,
    uint32_t M,
    uint32_t K) {
  const uint32_t blk = blockIdx.x;
  const uint32_t i = blockIdx.y;
  const uint32_t j = threadIdx.x;
  const uint32_t c0 = blk * 128u;
  if (c0 + i >= K || c0 + j >= K) return;

  float acc = 0.0f;
  for (uint32_t m = 0u; m < M; ++m) {
    const float* xm = x + static_cast<size_t>(m) * K + c0;
    acc = fmaf(xm[i], xm[j], acc);
  }
  blk_out[(static_cast<size_t>(blk) * 128u + i) * 128u + j] = acc;
}

// ---------------------------------------------------------------------------
// 7. Wave A High-Throughput Kernels: Q8_0 SOA, Specialized T5p5, Fusions & C=32 Batch
// ---------------------------------------------------------------------------

// Gather selected rows from src[total_tok, D] into compact dst[n_rows, D].
// Grid: (n_rows, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gather_rows_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ row_indices,
    float* __restrict__ dst,
    uint32_t n_rows,
    uint32_t D) {
  const uint32_t r = blockIdx.x;
  if (r >= n_rows) return;
  const int32_t src_row = row_indices[r];
  if (src_row < 0) return;
  const float* sp = src + static_cast<size_t>(src_row) * D;
  float* dp = dst + static_cast<size_t>(r) * D;
  const uint32_t n4 = D >> 2u;
  const float4* sp4 = reinterpret_cast<const float4*>(sp);
  float4* dp4 = reinterpret_cast<float4*>(dp);
  for (uint32_t i = threadIdx.x; i < n4; i += 256u) {
    dp4[i] = sp4[i];
  }
}

// Q8_0 SOA (32B-aligned W_qs + FP16 W_d) x Q8_1 GEMV (2-row-per-wave, ZERO alignbit!).
// 4 waves/block = 8 output rows/block. Grid: (ceil(rows / 8), batch, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemv_q8_0_soa_dp4a(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    const int32_t* __restrict__ x_q8_i32,
    const float* __restrict__ x_d_f32,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row0 = (blockIdx.x * 4u + wid) * 2u;
  const uint32_t m = blockIdx.y;
  if (row0 >= rows || m >= batch) return;
  const bool has1 = (row0 + 1u < rows);

  const uint32_t n_blks = cols >> 5u;
  const uint4* w0 = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(row0) * cols);
  const uint4* w1 = has1 ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(row0 + 1u) * cols) : w0;
  const uint16_t* d0 = w_d + static_cast<size_t>(row0) * n_blks;
  const uint16_t* d1 = has1 ? (w_d + static_cast<size_t>(row0 + 1u) * n_blks) : d0;
  const uint4* xm_q8 = reinterpret_cast<const uint4*>(x_q8_i32 + static_cast<size_t>(m) * (cols >> 2u));
  const float* xm_d = x_d_f32 + static_cast<size_t>(m) * n_blks;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint32_t b = lane; b < n_blks; b += 32u) {
    const float d_x = xm_d[b];
    const uint4 x_lo = xm_q8[b * 2u];
    const uint4 x_hi = xm_q8[b * 2u + 1u];
    {
      const uint4 q_lo = w0[b * 2u];
      const uint4 q_hi = w0[b * 2u + 1u];
      int32_t isum = 0;
      isum = dory_dot4_i8(q_lo.x, x_lo.x, isum);
      isum = dory_dot4_i8(q_lo.y, x_lo.y, isum);
      isum = dory_dot4_i8(q_lo.z, x_lo.z, isum);
      isum = dory_dot4_i8(q_lo.w, x_lo.w, isum);
      isum = dory_dot4_i8(q_hi.x, x_hi.x, isum);
      isum = dory_dot4_i8(q_hi.y, x_hi.y, isum);
      isum = dory_dot4_i8(q_hi.z, x_hi.z, isum);
      isum = dory_dot4_i8(q_hi.w, x_hi.w, isum);
      acc0 = fmaf(fp16_bits_to_f32(d0[b]) * d_x, static_cast<float>(isum), acc0);
    }
    if (has1) {
      const uint4 q_lo = w1[b * 2u];
      const uint4 q_hi = w1[b * 2u + 1u];
      int32_t isum = 0;
      isum = dory_dot4_i8(q_lo.x, x_lo.x, isum);
      isum = dory_dot4_i8(q_lo.y, x_lo.y, isum);
      isum = dory_dot4_i8(q_lo.z, x_lo.z, isum);
      isum = dory_dot4_i8(q_lo.w, x_lo.w, isum);
      isum = dory_dot4_i8(q_hi.x, x_hi.x, isum);
      isum = dory_dot4_i8(q_hi.y, x_hi.y, isum);
      isum = dory_dot4_i8(q_hi.z, x_hi.z, isum);
      isum = dory_dot4_i8(q_hi.w, x_hi.w, isum);
      acc1 = fmaf(fp16_bits_to_f32(d1[b]) * d_x, static_cast<float>(isum), acc1);
    }
  }

  acc0 = warp_reduce_sum(acc0);
  if (has1) acc1 = warp_reduce_sum(acc1);
  if (lane == 0u) {
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    float* dst0 = y + static_cast<size_t>(m) * stride + col_offset + row0;
    if (bias != nullptr) acc0 += bias[row0];
    if (add_mode) *dst0 += acc0;
    else *dst0 = acc0;
    if (has1) {
      if (bias != nullptr) acc1 += bias[row0 + 1u];
      if (add_mode) dst0[1] += acc1;
      else dst0[1] = acc1;
    }
  }
}

// AMD Wave32 IU8 WMMA Q8_0 SOA GEMM (M >= 8, 100% coalesced uint4 loads, ZERO alignbit!).
// Tile: BM=64, BN=64, BK=128 (4 Q8_0 blocks); Block: 128 (4 waves: 2x2).
// Grid: (ceil(rows / 64), ceil(batch / 64), 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemm_q8_0_soa_wmma(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    const int32_t* __restrict__ x_q8_i32,
    const float* __restrict__ x_d_f32,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  constexpr uint32_t kBM = 64u;
  constexpr uint32_t kBN = 64u;

  const uint32_t block_n = blockIdx.x * kBN;
  const uint32_t block_m = blockIdx.y * kBM;
  if (block_n >= rows || block_m >= batch) return;

  alignas(16) __shared__ uint4 sA[kBM][8];
  alignas(16) __shared__ uint4 sB[kBN][8];
  alignas(16) __shared__ float sAd[kBM][4];
  alignas(16) __shared__ float sBd[kBN][4];

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t l16 = lane & 15u;
  const uint32_t lhi = lane >> 4u;
  const uint32_t wm = (wave >> 1u) * 32u;
  const uint32_t wn = (wave & 1u) * 32u;
  const uint32_t sw_l = l16 & 7u;

  const uint32_t n_blks = cols >> 5u;
  const uint32_t m_rem = min(kBM, batch - block_m);
  const bool wave_has_m = (wm < m_rem);

  f32_vec8_t acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const uint32_t a_r0 = tid >> 3u;   // 0..15
  const uint32_t a_c8 = tid & 7u;    // 0..7
  const uint32_t d_r0 = tid >> 2u;   // 0..31
  const uint32_t d_sb = tid & 3u;    // 0..3

  for (uint32_t b0 = 0u; b0 < n_blks; b0 += 4u) {
    const uint32_t blk_cnt = min(4u, n_blks - b0);
    const bool c_in_k = ((a_c8 >> 1u) < blk_cnt);

    // 1. Coalesced load sA[64][8] & sAd[64][4]
#pragma unroll
    for (uint32_t mi = 0u; mi < 4u; ++mi) {
      const uint32_t mr = a_r0 + (mi << 4u);
      sA[mr][a_c8 ^ (mr & 7u)] = (mr < m_rem && c_in_k)
          ? *reinterpret_cast<const uint4*>(
                x_q8_i32 + static_cast<size_t>(block_m + mr) * (cols >> 2u) +
                (b0 << 3u) + (a_c8 << 2u))
          : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
      const uint32_t mr = d_r0 + (half << 5u);
      sAd[mr][d_sb] = (mr < m_rem && d_sb < blk_cnt)
          ? x_d_f32[static_cast<size_t>(block_m + mr) * n_blks + b0 + d_sb]
          : 0.0f;
    }

    // 2. Coalesced load sB[64][8] & sBd[64][4] directly from 32B-aligned SOA W_qs & W_d!
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
      const uint32_t br = a_r0 + (ni << 4u);
      const uint32_t gn = block_n + br;
      sB[br][a_c8 ^ (br & 7u)] = (gn < rows && c_in_k)
          ? *reinterpret_cast<const uint4*>(
                w_qs + static_cast<size_t>(gn) * cols + (b0 << 5u) + (a_c8 << 4u))
          : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
      const uint32_t br = d_r0 + (half << 5u);
      const uint32_t gn = block_n + br;
      sBd[br][d_sb] = (gn < rows && d_sb < blk_cnt)
          ? fp16_bits_to_f32(w_d[static_cast<size_t>(gn) * n_blks + b0 + d_sb])
          : 0.0f;
    }
    __syncthreads();

    // 3. Wave32 IU8 WMMA
    if (wave_has_m) {
#pragma unroll 1
      for (uint32_t sb = 0u; sb < blk_cnt; ++sb) {
        const uint32_t c_lo = (sb << 1u) ^ sw_l;
        const uint32_t c_hi = ((sb << 1u) | 1u) ^ sw_l;
        const iu8_wmma_frag_t b0_lo = ld_iu8_wmma_frag(&sB[wn + l16][c_lo], lhi);
        const iu8_wmma_frag_t b0_hi = ld_iu8_wmma_frag(&sB[wn + l16][c_hi], lhi);
        const float wd0 = sBd[wn + l16][sb];
        const iu8_wmma_frag_t b1_lo = ld_iu8_wmma_frag(&sB[wn + 16u + l16][c_lo], lhi);
        const iu8_wmma_frag_t b1_hi = ld_iu8_wmma_frag(&sB[wn + 16u + l16][c_hi], lhi);
        const float wd1 = sBd[wn + 16u + l16][sb];

        {
          const iu8_wmma_frag_t a_lo = ld_iu8_wmma_frag(&sA[wm + l16][c_lo], lhi);
          const iu8_wmma_frag_t a_hi = ld_iu8_wmma_frag(&sA[wm + l16][c_hi], lhi);
          i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
          z0 = dory_wmma_iu8(a_lo, b0_lo, z0);
          z0 = dory_wmma_iu8(a_hi, b0_hi, z0);
          i32_vec8_t z1 = {0, 0, 0, 0, 0, 0, 0, 0};
          z1 = dory_wmma_iu8(a_lo, b1_lo, z1);
          z1 = dory_wmma_iu8(a_hi, b1_hi, z1);
#pragma unroll
          for (uint32_t k = 0u; k < 8u; ++k) {
            const float xd = sAd[wm + dory_wmma_row_off(lhi, k)][sb];
            acc00[k] = fmaf(wd0 * xd, static_cast<float>(z0[k]), acc00[k]);
            acc01[k] = fmaf(wd1 * xd, static_cast<float>(z1[k]), acc01[k]);
          }
        }
        if (wm + 16u < m_rem) {
          const iu8_wmma_frag_t a_lo = ld_iu8_wmma_frag(&sA[wm + 16u + l16][c_lo], lhi);
          const iu8_wmma_frag_t a_hi = ld_iu8_wmma_frag(&sA[wm + 16u + l16][c_hi], lhi);
          i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
          z0 = dory_wmma_iu8(a_lo, b0_lo, z0);
          z0 = dory_wmma_iu8(a_hi, b0_hi, z0);
          i32_vec8_t z1 = {0, 0, 0, 0, 0, 0, 0, 0};
          z1 = dory_wmma_iu8(a_lo, b1_lo, z1);
          z1 = dory_wmma_iu8(a_hi, b1_hi, z1);
#pragma unroll
          for (uint32_t k = 0u; k < 8u; ++k) {
            const float xd = sAd[wm + 16u + dory_wmma_row_off(lhi, k)][sb];
            acc10[k] = fmaf(wd0 * xd, static_cast<float>(z0[k]), acc10[k]);
            acc11[k] = fmaf(wd1 * xd, static_cast<float>(z1[k]), acc11[k]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (wave_has_m) {
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    const uint32_t out_n0 = block_n + wn + l16;
    const uint32_t out_n1 = block_n + wn + 16u + l16;
    if (out_n0 < rows) {
      const float bv = (bias != nullptr) ? bias[out_n0] : 0.0f;
#pragma unroll
      for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t r = dory_wmma_row_off(lhi, k);
        if (block_m + wm + r < batch) {
          float* dst = y + static_cast<size_t>(block_m + wm + r) * stride + col_offset + out_n0;
          const float v = acc00[k] + bv;
          if (add_mode) *dst += v; else *dst = v;
        }
        if (wm + 16u < m_rem && block_m + wm + 16u + r < batch) {
          float* dst = y + static_cast<size_t>(block_m + wm + 16u + r) * stride + col_offset + out_n0;
          const float v = acc10[k] + bv;
          if (add_mode) *dst += v; else *dst = v;
        }
      }
    }
    if (out_n1 < rows) {
      const float bv = (bias != nullptr) ? bias[out_n1] : 0.0f;
#pragma unroll
      for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t r = dory_wmma_row_off(lhi, k);
        if (block_m + wm + r < batch) {
          float* dst = y + static_cast<size_t>(block_m + wm + r) * stride + col_offset + out_n1;
          const float v = acc01[k] + bv;
          if (add_mode) *dst += v; else *dst = v;
        }
        if (wm + 16u < m_rem && block_m + wm + 16u + r < batch) {
          float* dst = y + static_cast<size_t>(block_m + wm + 16u + r) * stride + col_offset + out_n1;
          const float v = acc11[k] + bv;
          if (add_mode) *dst += v; else *dst = v;
        }
      }
    }
  }
}

// Fast Q8_0 SOA option-slice gather (single-row & packed multi-row).
// Grid: (ceil(n_opts / 4), 1, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_lm_head_gather_q8_0_soa_packed(
    const uint8_t* __restrict__ lm_head_qs,
    const uint16_t* __restrict__ lm_head_d,
    const int32_t* __restrict__ opt_tok_ids,
    const int32_t* __restrict__ opt_row_ids,
    const int32_t* __restrict__ x_q8_i32,
    const float* __restrict__ x_d_f32,
    float* __restrict__ out_logits,
    uint32_t n_opts,
    uint32_t cols,
    uint32_t vocab) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t o_idx = blockIdx.x * 4u + wid;
  if (o_idx >= n_opts) return;

  const int32_t tok = opt_tok_ids[o_idx];
  if (tok < 0 || static_cast<uint32_t>(tok) >= vocab) {
    if (lane == 0u) out_logits[o_idx] = -1e30f;
    return;
  }
  const uint32_t row = (opt_row_ids != nullptr) ? static_cast<uint32_t>(opt_row_ids[o_idx]) : 0u;
  const uint32_t n_blks = cols >> 5u;
  const uint4* wv = reinterpret_cast<const uint4*>(lm_head_qs + static_cast<size_t>(tok) * cols);
  const uint16_t* wd = lm_head_d + static_cast<size_t>(tok) * n_blks;
  const uint4* xv = reinterpret_cast<const uint4*>(x_q8_i32 + static_cast<size_t>(row) * (cols >> 2u));
  const float* xd = x_d_f32 + static_cast<size_t>(row) * n_blks;

  float acc = 0.0f;
  for (uint32_t b = lane; b < n_blks; b += 32u) {
    const uint4 q_lo = wv[b * 2u];
    const uint4 q_hi = wv[b * 2u + 1u];
    const uint4 x_lo = xv[b * 2u];
    const uint4 x_hi = xv[b * 2u + 1u];
    int32_t isum = 0;
    isum = dory_dot4_i8(q_lo.x, x_lo.x, isum);
    isum = dory_dot4_i8(q_lo.y, x_lo.y, isum);
    isum = dory_dot4_i8(q_lo.z, x_lo.z, isum);
    isum = dory_dot4_i8(q_lo.w, x_lo.w, isum);
    isum = dory_dot4_i8(q_hi.x, x_hi.x, isum);
    isum = dory_dot4_i8(q_hi.y, x_hi.y, isum);
    isum = dory_dot4_i8(q_hi.z, x_hi.z, isum);
    isum = dory_dot4_i8(q_hi.w, x_hi.w, isum);
    acc = fmaf(fp16_bits_to_f32(wd[b]) * xd[b], static_cast<float>(isum), acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) out_logits[o_idx] = acc;
}

// Fast packed BF16 multi-row option-slice gather.
// Grid: (ceil(n_opts / 4), 1, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_lm_head_gather_bf16_packed(
    const uint16_t* __restrict__ lm_head_bf16,
    const int32_t* __restrict__ opt_tok_ids,
    const int32_t* __restrict__ opt_row_ids,
    const float* __restrict__ x,
    float* __restrict__ out_logits,
    uint32_t n_opts,
    uint32_t cols,
    uint32_t vocab) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t o_idx = blockIdx.x * 4u + wid;
  if (o_idx >= n_opts) return;

  const int32_t tok = opt_tok_ids[o_idx];
  if (tok < 0 || static_cast<uint32_t>(tok) >= vocab) {
    if (lane == 0u) out_logits[o_idx] = -1e30f;
    return;
  }
  const uint32_t row = (opt_row_ids != nullptr) ? static_cast<uint32_t>(opt_row_ids[o_idx]) : 0u;
  const uint4* w_vec = reinterpret_cast<const uint4*>(lm_head_bf16 + static_cast<size_t>(tok) * cols);
  const float4* x_vec = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * cols);
  const uint32_t n_vec = cols >> 3u;
  float acc = 0.0f;
  for (uint32_t v = lane; v < n_vec; v += 32u) {
    const uint4 wv = w_vec[v];
    const float4 x0 = x_vec[v * 2u];
    const float4 x1 = x_vec[v * 2u + 1u];
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)), x0.x, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16u)), x0.y, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)), x0.z, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16u)), x0.w, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)), x1.x, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.z >> 16u)), x1.y, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)), x1.z, acc);
    acc = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(wv.w >> 16u)), x1.w, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0u) out_logits[o_idx] = acc;
}

// Specialized T5p5 (code_id == 5) M=1 GEMV (no runtime switch, no k_bias, compile-time kTW=44).
// Grid: (rows >> 4, batch, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gemv_fitq2_t5p5(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t K_pad,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  const uint32_t tr = blockIdx.x;
  const uint32_t m = blockIdx.y;
  if ((tr << 4u) >= rows || m >= batch) return;

  __shared__ float s_part[8][16];
  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t l16 = lane & 15u;
  const uint32_t lhi = lane >> 4u;
  const uint32_t n_ksup = K_pad >> 7u;
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4u) * 44u;
  const uint32_t* row_tiles = tiles + static_cast<size_t>(tr) * row_stride_u32;
  const int8_t* xm_q8 = x_q8 + static_cast<size_t>(m) * K_pad;
  const float2* xm_ds = x_ds + static_cast<size_t>(m) * n_ksup;

  float acc = fitq2_eval_row_superblocks<5>(row_tiles, xm_q8, xm_ds, n_ksup, wave, l16, lhi, 0.0f);
  acc += __shfl_xor(acc, 16, 32);
  if (lane < 16u) s_part[wave][lane] = acc;
  __syncthreads();
  if (tid < 16u) {
    const uint32_t out_n = (tr << 4u) + tid;
    if (out_n < rows) {
      float val = s_eff[out_n] *
                  (s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] +
                   s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid]);
      if (bias != nullptr) val += bias[out_n];
      const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
      float* dst = y + static_cast<size_t>(m) * stride + col_offset + out_n;
      if (add_mode) *dst += val;
      else *dst = val;
    }
  }
}

// Unpack T5p5 (code_id == 5) trellis tiles ONCE into WMMA-ready int8 tile layout:
//   w_i8_u4[ (tr * (K_pad >> 4) + ks * 8 + S) * 16 + r ] = 16 int8 weights (row r, K-tile S).
// Total footprint = rows * K_pad bytes (<= 36 MiB for Dory2 12288x3072), 100% coalesced 512B writes.
// 4 Wave32s/WG (1 wave per (tr, ks) superblock; lhi=0..1 decodes 2 adjacent S tiles in parallel!).
// Grid: (ceil((K_pad >> 7) / 4), rows >> 4, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_unpack_t5p5_i8(
    const uint32_t* __restrict__ tiles,
    uint4* __restrict__ w_i8_u4,
    uint32_t tiles_r,
    uint32_t K_pad) {
  constexpr uint32_t kTW = 44u;
  constexpr uint32_t kSupU32 = 352u;

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;   // 0..3
  const uint32_t lane = tid & 31u;   // 0..31
  const uint32_t l16 = lane & 15u;   // 0..15 (row within tile)
  const uint32_t lhi = lane >> 4u;   // 0..1 (adjacent S parity)
  const uint32_t n_ksup = K_pad >> 7u;
  const uint32_t ks = blockIdx.x * 4u + wave;
  const uint32_t tr = blockIdx.y;
  if (tr >= tiles_r) return;

  alignas(16) __shared__ uint32_t sW[4][kSupU32];
  const bool valid = (ks < n_ksup);
  if (valid) {
    const size_t src_row_stride = static_cast<size_t>(K_pad >> 4u) * kTW;
    const uint32_t* src = tiles + static_cast<size_t>(tr) * src_row_stride +
                          static_cast<size_t>(ks) * kSupU32;
#pragma unroll 1
    for (uint32_t u = lane; u < kSupU32; u += 32u) {
      sW[wave][u] = src[u];
    }
  }
  __syncthreads();

  if (valid) {
    // Each tr has (K_pad >> 4) tiles of 16 uint4s = K_pad uint4s; each ks has 8 * 16 = 128 uint4s.
    uint4* dst = w_i8_u4 + static_cast<size_t>(tr) * K_pad + (static_cast<size_t>(ks) << 7u);
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
      const uint32_t S = (c << 1u) | lhi;
      const uint32_t* tw = sW[wave] + S * kTW;
      uint32_t w0, w1, w2, w3;
      fitq2_decode_pair_i8x4<5>(tw, l16, 0u, w0, w1);
      fitq2_decode_pair_i8x4<5>(tw, l16, 2u, w2, w3);
      dst[(S << 4u) + l16] = make_uint4(w0, w1, w2, w3);
    }
  }
}

// Pure INT8 Wave32 IU8 WMMA GEMM consuming unpacked T5p5 tiles from k_dory2_unpack_t5p5_i8.
// 0.0-ULP bit-identical to k_dory2_gemm_fitq2_t5p5_wmma with ZERO trellis bit-unpack ALU!
// Tile: BM=64, BN=64 (4 waves in 2x2: each wave owns 32M x 32N = 2x2 16x16 WMMAs), BK=128.
// 8.25 KiB XOR-swizzled LDS (X only; W streams coalesced from GL2/MALL) -> 0 VGPR/SGPR spills!
// Grid: (ceil(rows / 64), ceil(batch / 64), 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemm_i8_wmma(
    const uint4* __restrict__ w_i8_u4,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t K_pad,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  constexpr uint32_t kBM = 64u;

  const uint32_t block_m = blockIdx.y * kBM;
  const uint32_t tiles_r = rows >> 4u;
  const uint32_t tr_base = blockIdx.x * 4u;
  if (block_m >= batch || tr_base >= tiles_r) return;

  alignas(16) __shared__ uint4 sA[kBM][8];
  alignas(16) __shared__ float sXds[kBM];

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;   // 0..3
  const uint32_t lane = tid & 31u;
  const uint32_t l16 = lane & 15u;
  const uint32_t lhi = lane >> 4u;
  const uint32_t wm = (wave >> 1u) * 32u;
  const uint32_t wn_tr = (wave & 1u) * 2u;
  const uint32_t sw_l = l16 & 7u;

  const uint32_t tr0 = tr_base + wn_tr;
  const uint32_t tr1 = tr0 + 1u;
  const bool has_n0 = (tr0 < tiles_r);
  const bool has_n1 = (tr1 < tiles_r);
  const uint32_t m_rem = min(kBM, batch - block_m);
  const bool has_m0 = (wm < m_rem);
  const bool has_m1 = (wm + 16u < m_rem);
  const uint32_t n_ksup = K_pad >> 7u;

  const uint4* w_row0 = has_n0 ? (w_i8_u4 + static_cast<size_t>(tr0) * K_pad) : nullptr;
  const uint4* w_row1 = has_n1 ? (w_i8_u4 + static_cast<size_t>(tr1) * K_pad) : nullptr;

  f32_vec8_t acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const uint32_t a_r0 = tid >> 3u;   // 0..15
  const uint32_t a_c8 = tid & 7u;    // 0..7

  for (uint32_t ks = 0u; ks < n_ksup; ++ks) {
    const uint32_t gk = (ks << 7u) + (a_c8 << 4u);
#pragma unroll
    for (uint32_t mi = 0u; mi < 4u; ++mi) {
      const uint32_t mr = a_r0 + (mi << 4u);
      sA[mr][a_c8 ^ (mr & 7u)] = (mr < m_rem)
          ? *reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(block_m + mr) * K_pad + gk)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < kBM) {
      sXds[tid] = (tid < m_rem)
          ? x_ds[static_cast<size_t>(block_m + tid) * n_ksup + ks].x
          : 0.0f;
    }
    __syncthreads();

    if (has_m0 && has_n0) {
      const uint4* w0_ks = w_row0 + (static_cast<size_t>(ks) << 7u);
      const uint4* w1_ks = has_n1 ? (w_row1 + (static_cast<size_t>(ks) << 7u)) : w0_ks;
      i32_vec8_t ia00 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t ia01 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t ia10 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t ia11 = {0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
      for (uint32_t S = 0u; S < 8u; ++S) {
        const uint32_t col = S ^ sw_l;
        const iu8_wmma_frag_t b0 = ld_iu8_wmma_frag(w0_ks + (S << 4u) + l16, lhi);
        const iu8_wmma_frag_t a0 = ld_iu8_wmma_frag(&sA[wm + l16][col], lhi);
        ia00 = dory_wmma_iu8(a0, b0, ia00);
        if (has_n1) {
          const iu8_wmma_frag_t b1 = ld_iu8_wmma_frag(w1_ks + (S << 4u) + l16, lhi);
          ia01 = dory_wmma_iu8(a0, b1, ia01);
          if (has_m1) {
            const iu8_wmma_frag_t a1 = ld_iu8_wmma_frag(&sA[wm + 16u + l16][col], lhi);
            ia10 = dory_wmma_iu8(a1, b0, ia10);
            ia11 = dory_wmma_iu8(a1, b1, ia11);
          }
        } else if (has_m1) {
          const iu8_wmma_frag_t a1 = ld_iu8_wmma_frag(&sA[wm + 16u + l16][col], lhi);
          ia10 = dory_wmma_iu8(a1, b0, ia10);
        }
      }

#pragma unroll
      for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t r = dory_wmma_row_off(lhi, k);
        const float dx0 = sXds[wm + r];
        acc00[k] = fmaf(dx0, static_cast<float>(ia00[k]), acc00[k]);
        if (has_n1) acc01[k] = fmaf(dx0, static_cast<float>(ia01[k]), acc01[k]);
        if (has_m1) {
          const float dx1 = sXds[wm + 16u + r];
          acc10[k] = fmaf(dx1, static_cast<float>(ia10[k]), acc10[k]);
          if (has_n1) acc11[k] = fmaf(dx1, static_cast<float>(ia11[k]), acc11[k]);
        }
      }
    }
    __syncthreads();
  }

  if (has_m0 && has_n0) {
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    const uint32_t out_n0 = (tr0 << 4u) + l16;
    if (out_n0 < rows) {
      const float sc0 = s_eff[out_n0];
      const float bi0 = (bias != nullptr) ? bias[out_n0] : 0.0f;
#pragma unroll
      for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t r = dory_wmma_row_off(lhi, k);
        const uint32_t out_m0 = block_m + wm + r;
        if (out_m0 < batch) {
          float* dst = y + static_cast<size_t>(out_m0) * stride + col_offset + out_n0;
          const float v = fmaf(sc0, acc00[k], bi0);
          if (add_mode) *dst += v;
          else *dst = v;
        }
        if (has_m1) {
          const uint32_t out_m1 = block_m + wm + 16u + r;
          if (out_m1 < batch) {
            float* dst = y + static_cast<size_t>(out_m1) * stride + col_offset + out_n0;
            const float v = fmaf(sc0, acc10[k], bi0);
            if (add_mode) *dst += v;
            else *dst = v;
          }
        }
      }
    }
    if (has_n1) {
      const uint32_t out_n1 = (tr1 << 4u) + l16;
      if (out_n1 < rows) {
        const float sc1 = s_eff[out_n1];
        const float bi1 = (bias != nullptr) ? bias[out_n1] : 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
          const uint32_t r = dory_wmma_row_off(lhi, k);
          const uint32_t out_m0 = block_m + wm + r;
          if (out_m0 < batch) {
            float* dst = y + static_cast<size_t>(out_m0) * stride + col_offset + out_n1;
            const float v = fmaf(sc1, acc01[k], bi1);
            if (add_mode) *dst += v;
            else *dst = v;
          }
          if (has_m1) {
            const uint32_t out_m1 = block_m + wm + 16u + r;
            if (out_m1 < batch) {
              float* dst = y + static_cast<size_t>(out_m1) * stride + col_offset + out_n1;
              const float v = fmaf(sc1, acc11[k], bi1);
              if (add_mode) *dst += v;
              else *dst = v;
            }
          }
        }
      }
    }
  }
}

// Specialized T5p5 (code_id == 5) Wave32 IU8 WMMA GEMM (M >= 2, BM=32, BN=64, BK=128).
// Cuts VGPR accumulator footprint in half vs generic 64x64 switch kernel -> higher CU occupancy & 0 spills!
// Grid: (ceil(rows / 64), ceil(batch / 32), 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemm_fitq2_t5p5_wmma(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t K_pad,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  constexpr uint32_t kBM = 32u;
  constexpr uint32_t kTW = 44u;
  constexpr uint32_t kSupU32 = 352u;

  const uint32_t m_base = blockIdx.y * kBM;
  const uint32_t tiles_r = rows >> 4u;
  const uint32_t tr_base = blockIdx.x * 4u;
  if (m_base >= batch || tr_base >= tiles_r) return;

  alignas(16) __shared__ uint4 sXq[kBM][9];
  alignas(16) __shared__ float2 sXds[kBM];
  alignas(16) __shared__ uint32_t sW[4][kSupU32];

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t l16 = lane & 15u;
  const uint32_t lhi = lane >> 4u;
  const uint32_t c8 = tid & 7u;
  const uint32_t mr0 = tid >> 3u;

  const uint32_t tr = tr_base + wave;
  const bool has_row = (tr < tiles_r);
  const uint32_t n_ksup = K_pad >> 7u;
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4u) * kTW;
  const uint32_t* row_tiles = has_row ? (tiles + static_cast<size_t>(tr) * row_stride_u32) : nullptr;
  const uint32_t m_rem = min(kBM, batch - m_base);

  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (uint32_t ks = 0u; ks < n_ksup; ++ks) {
    const uint32_t gk = (ks << 7u) + (c8 << 4u);
#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
      const uint32_t mr = mr0 + (mi << 4u);
      sXq[mr][c8] = (mr < m_rem)
          ? *reinterpret_cast<const uint4*>(x_q8 + static_cast<size_t>(m_base + mr) * K_pad + gk)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < kBM) {
      sXds[tid] = (tid < m_rem)
          ? x_ds[static_cast<size_t>(m_base + tid) * n_ksup + ks]
          : make_float2(0.0f, 0.0f);
    }
    if (has_row) {
      const uint32_t* src_w = row_tiles + static_cast<size_t>(ks) * kSupU32;
#pragma unroll 1
      for (uint32_t u = lane; u < kSupU32; u += 32u) {
        sW[wave][u] = src_w[u];
      }
    }
    __syncthreads();

    if (has_row) {
      i32_vec8_t ia0 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t ia1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
      for (uint32_t S = 0u; S < 8u; ++S) {
        const iu8_wmma_frag_t b_vec = fitq2_decode_wmma_frag<5>(sW[wave] + S * kTW, l16, lhi);
        const iu8_wmma_frag_t a0 = ld_iu8_wmma_frag(&sXq[l16][S], lhi);
        ia0 = dory_wmma_iu8(a0, b_vec, ia0);
        if (m_rem > 16u) {
          const iu8_wmma_frag_t a1 = ld_iu8_wmma_frag(&sXq[16u + l16][S], lhi);
          ia1 = dory_wmma_iu8(a1, b_vec, ia1);
        }
      }
#pragma unroll
      for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t r = dory_wmma_row_off(lhi, k);
        acc0[k] = fmaf(sXds[r].x, static_cast<float>(ia0[k]), acc0[k]);
        if (m_rem > 16u) {
          acc1[k] = fmaf(sXds[16u + r].x, static_cast<float>(ia1[k]), acc1[k]);
        }
      }
    }
    __syncthreads();
  }

  if (has_row) {
    const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
    const uint32_t out_n = (tr << 4u) + l16;
    if (out_n < rows) {
      const float sc = s_eff[out_n];
      const float bi = (bias != nullptr) ? bias[out_n] : 0.0f;
#pragma unroll
      for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t r = dory_wmma_row_off(lhi, k);
        const uint32_t out_m0 = m_base + r;
        if (out_m0 < batch) {
          float* dst = y + static_cast<size_t>(out_m0) * stride + col_offset + out_n;
          const float v = fmaf(sc, acc0[k], bi);
          if (add_mode) *dst += v;
          else *dst = v;
        }
        if (m_rem > 16u) {
          const uint32_t out_m1 = m_base + 16u + r;
          if (out_m1 < batch) {
            float* dst = y + static_cast<size_t>(out_m1) * stride + col_offset + out_n;
            const float v = fmaf(sc, acc1[k], bi);
            if (add_mode) *dst += v;
            else *dst = v;
          }
        }
      }
    }
  }
}

// Fused RMSNorm + affine loop modulation:
//   out[m, j] = (1 + gamma[j]) * (x[m, j] * rsqrt(mean(x^2) + eps) * w[j]) + beta[j].
// Grid: (M, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_rmsnorm_affine_mod(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out,
    uint32_t M,
    uint32_t D,
    float eps) {
  const uint32_t m = blockIdx.x;
  if (m >= M) return;
  const float* xm = x + static_cast<size_t>(m) * D;
  float* om = out + static_cast<size_t>(m) * D;

  float sq = 0.0f;
  for (uint32_t j = threadIdx.x; j < D; j += 256u) {
    const float v = xm[j];
    sq = fmaf(v, v, sq);
  }
  const float total_sq = block_reduce_sum(sq);
  const float inv = rsqrtf(total_sq / static_cast<float>(D) + eps);
  for (uint32_t j = threadIdx.x; j < D; j += 256u) {
    const float nrm = xm[j] * inv * w[j];
    om[j] = fmaf(1.0f + gamma[j], nrm, beta[j]);
  }
}

// Fused unconditioned residual add + next layer's RMSNorm:
//   x[m, j] += y[m, j]; out_normed[m, j] = RMSNorm(x[m], next_w)[j].
// Grid: (M, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_add_rmsnorm(
    float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ next_w,
    float* __restrict__ out_normed,
    uint32_t M,
    uint32_t D,
    float eps) {
  const uint32_t m = blockIdx.x;
  if (m >= M) return;
  float* xm = x + static_cast<size_t>(m) * D;
  const float* ym = y + static_cast<size_t>(m) * D;
  float* om = out_normed + static_cast<size_t>(m) * D;

  float sq = 0.0f;
  for (uint32_t j = threadIdx.x; j < D; j += 256u) {
    const float v = xm[j] + ym[j];
    xm[j] = v;
    sq = fmaf(v, v, sq);
  }
  const float total_sq = block_reduce_sum(sq);
  const float inv = rsqrtf(total_sq / static_cast<float>(D) + eps);
  for (uint32_t j = threadIdx.x; j < D; j += 256u) {
    om[j] = xm[j] * inv * next_w[j];
  }
}

// Fused gated residual add + next conditioned layer's RMSNorm + affine loop modulation:
//   x[m, j] += (1 + gate[j]) * y[m, j];
//   out_x_hat[m, j] = (1 + next_gamma[j]) * RMSNorm(x[m], next_w)[j] + next_beta[j].
// Grid: (M, 1, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gated_residual_rmsnorm_affine(
    float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ gate,
    const float* __restrict__ next_w,
    const float* __restrict__ next_gamma,
    const float* __restrict__ next_beta,
    float* __restrict__ out_x_hat,
    uint32_t M,
    uint32_t D,
    float eps) {
  const uint32_t m = blockIdx.x;
  if (m >= M) return;
  float* xm = x + static_cast<size_t>(m) * D;
  const float* ym = y + static_cast<size_t>(m) * D;
  float* om = out_x_hat + static_cast<size_t>(m) * D;

  float sq = 0.0f;
  for (uint32_t j = threadIdx.x; j < D; j += 256u) {
    const float v = fmaf(1.0f + gate[j], ym[j], xm[j]);
    xm[j] = v;
    sq = fmaf(v, v, sq);
  }
  const float total_sq = block_reduce_sum(sq);
  const float inv = rsqrtf(total_sq / static_cast<float>(D) + eps);
  for (uint32_t j = threadIdx.x; j < D; j += 256u) {
    const float nrm = xm[j] * inv * next_w[j];
    om[j] = fmaf(1.0f + next_gamma[j], nrm, next_beta[j]);
  }
}

// Fused adapter gate scale + BF16 cond_up_proj accumulate (x_hat += W_up @ (adapter * gate)).
// Eliminates standalone k_dory2_adapter_scale on BF16 conditioned layers for M <= 8!
// Grid: (ceil(rows / 8), batch, 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_adapter_scale_up_bf16(
    const uint16_t* __restrict__ w_up_bf16,
    const float* __restrict__ adapter_in,
    const float* __restrict__ adapter_gate,
    float* __restrict__ x_hat_io,
    uint32_t rows,
    uint32_t rank,
    uint32_t batch) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row0 = (blockIdx.x * 4u + wid) * 2u;
  const uint32_t m = blockIdx.y;
  if (row0 >= rows || m >= batch) return;
  const bool has1 = (row0 + 1u < rows);

  const uint4* wv0 = reinterpret_cast<const uint4*>(w_up_bf16 + static_cast<size_t>(row0) * rank);
  const uint4* wv1 = has1 ? reinterpret_cast<const uint4*>(w_up_bf16 + static_cast<size_t>(row0 + 1u) * rank) : wv0;
  const float4* av = reinterpret_cast<const float4*>(adapter_in + static_cast<size_t>(m) * rank);
  const float4* gv = reinterpret_cast<const float4*>(adapter_gate);
  const uint32_t n_vec = rank >> 3u;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint32_t v = lane; v < n_vec; v += 32u) {
    const float4 a0 = av[v * 2u];
    const float4 a1 = av[v * 2u + 1u];
    const float4 g0 = gv[v * 2u];
    const float4 g1 = gv[v * 2u + 1u];
    const float4 x0 = make_float4(a0.x * g0.x, a0.y * g0.y, a0.z * g0.z, a0.w * g0.w);
    const float4 x1 = make_float4(a1.x * g1.x, a1.y * g1.y, a1.z * g1.z, a1.w * g1.w);
    const uint4 p0 = wv0[v];
    acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.x & 0xFFFFu)), x0.x, acc0);
    acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.x >> 16u)), x0.y, acc0);
    acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.y & 0xFFFFu)), x0.z, acc0);
    acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.y >> 16u)), x0.w, acc0);
    acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.z & 0xFFFFu)), x1.x, acc0);
    acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.z >> 16u)), x1.y, acc0);
    acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.w & 0xFFFFu)), x1.z, acc0);
    acc0 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p0.w >> 16u)), x1.w, acc0);
    if (has1) {
      const uint4 p1 = wv1[v];
      acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.x & 0xFFFFu)), x0.x, acc1);
      acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.x >> 16u)), x0.y, acc1);
      acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.y & 0xFFFFu)), x0.z, acc1);
      acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.y >> 16u)), x0.w, acc1);
      acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.z & 0xFFFFu)), x1.x, acc1);
      acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.z >> 16u)), x1.y, acc1);
      acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.w & 0xFFFFu)), x1.z, acc1);
      acc1 = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(p1.w >> 16u)), x1.w, acc1);
    }
  }
  acc0 = warp_reduce_sum(acc0);
  if (has1) acc1 = warp_reduce_sum(acc1);
  if (lane == 0u) {
    float* dst0 = x_hat_io + static_cast<size_t>(m) * rows + row0;
    dst0[0] += acc0;
    if (has1) dst0[1] += acc1;
  }
}

// Single-launch fused M=1 / B-slot GDP step:
//   conv1d_silu + qk_norm + scalars + 3-Householder gdp_scan + gdp_gated_rmsnorm!
// Zero intermediate DRAM round-trips across all 5 ops, only 8 S-floats/thread -> 0 spills!
// Grid: (8, B, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gdp_step_m1_fused(
    const float* __restrict__ conv_raw,
    const float* __restrict__ conv_w,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ z,
    const float* __restrict__ gdp_norm_w,
    const uint64_t* __restrict__ slot_gdp_s_ptrs,
    const uint64_t* __restrict__ slot_gdp_conv_ptrs,
    const int32_t* __restrict__ batch_slots,
    float* __restrict__ out,
    uint32_t vgdp,
    uint32_t B,
    float eps) {
  const uint32_t kh = blockIdx.x;
  const uint32_t b = blockIdx.y;
  if (kh >= 8u || b >= B) return;

  const uint32_t tid = threadIdx.x;
  const int32_t sl = batch_slots[b];
  float* state_s = reinterpret_cast<float*>(static_cast<uintptr_t>(slot_gdp_s_ptrs[sl])) +
                   static_cast<size_t>(vgdp) * (96ull * 64ull * 32ull);
  float* conv_state = reinterpret_cast<float*>(static_cast<uintptr_t>(slot_gdp_conv_ptrs[sl])) +
                      static_cast<size_t>(vgdp) * (3ull * 11264ull);
  const float* raw_b = conv_raw + static_cast<size_t>(b) * 11264ull;

  __shared__ float s_q[64];
  __shared__ float s_k[3][64];
  __shared__ float s_dec[12];
  __shared__ float s_beta[3][12];
  __shared__ float s_red[8][32];
  __shared__ float s_delta[32];
  __shared__ float s_g[384];
  __shared__ float s_w[8];

  // 1. Precompute decay[12] and beta[3][12] for this key-head group.
  if (tid < 12u) {
    const uint32_t vh = kh * 12u + tid;
    s_dec[tid] = expf(-expf(a_log[vh]) * dory_softplus(a_raw[static_cast<size_t>(b) * 96u + vh] + dt_bias[vh]));
  }
  if (tid < 36u) {
    const uint32_t u = tid / 12u;
    const uint32_t g = tid % 12u;
    const uint32_t vh = kh * 12u + g;
    s_beta[u][g] = dory_sigmoid(b_raw[(static_cast<size_t>(b) * 3u + u) * 96u + vh]);
  }

  // 2. Conv1d + SiLU + L2-norm for q[kh] (h=0) and k[0..2, kh] (h=1..3).
  {
    const uint32_t h = tid >> 6u;  // 0..3
    const uint32_t d = tid & 63u;  // 0..63
    const uint32_t ch = (h == 0u) ? (10752u + kh * 64u + d)
                                  : (9216u + ((h - 1u) * 8u + kh) * 64u + d);
    const float* w = conv_w + static_cast<size_t>(ch) * 4u;
    const float s0 = conv_state[0ull * 11264ull + ch];
    const float s1 = conv_state[1ull * 11264ull + ch];
    const float s2 = conv_state[2ull * 11264ull + ch];
    const float cur = raw_b[ch];
    const float cv = dory_silu(fmaf(cur, w[3], fmaf(s2, w[2], fmaf(s1, w[1], s0 * w[0]))));
    conv_state[0ull * 11264ull + ch] = s1;
    conv_state[1ull * 11264ull + ch] = s2;
    conv_state[2ull * 11264ull + ch] = cur;

    float sq = warp_reduce_sum(cv * cv);
    if ((tid & 31u) == 0u) s_w[tid >> 5u] = sq;
    __syncthreads();
    const float tot = s_w[h * 2u] + s_w[h * 2u + 1u];
    const float sc = (h == 0u) ? (rsqrtf(tot + 1e-6f) * 0.125f) : rsqrtf(tot + 1e-6f);
    const float nv = cv * sc;
    if (h == 0u) s_q[d] = nv;
    else s_k[h - 1u][d] = nv;
  }
  __syncthreads();

  // 3. 3-Householder scan + v conv1d + gated readout over 12 value heads of kh.
  const uint32_t col = tid & 31u;
  const uint32_t grp = tid >> 5u;  // 0..7
  const float* z_base = z + static_cast<size_t>(b) * 3072ull + static_cast<size_t>(kh) * 384ull;

#pragma unroll 1
  for (uint32_t g = 0u; g < 12u; ++g) {
    const uint32_t vh = kh * 12u + g;
    float* sh = state_s + static_cast<size_t>(vh) * (64ull * 32ull);
    const float dec = s_dec[g];

    float lane_s[8];
#pragma unroll
    for (uint32_t n = 0u; n < 8u; ++n) {
      lane_s[n] = sh[(grp + 8u * n) * 32u + col] * dec;
    }

#pragma unroll 1
    for (uint32_t u = 0u; u < 3u; ++u) {
      float inner = 0.0f;
#pragma unroll
      for (uint32_t n = 0u; n < 8u; ++n) {
        inner = fmaf(lane_s[n], s_k[u][grp + 8u * n], inner);
      }
      s_red[grp][col] = inner;
      __syncthreads();
      if (grp == 0u) {
        const float sk = s_red[0][col] + s_red[1][col] + s_red[2][col] + s_red[3][col] +
                         s_red[4][col] + s_red[5][col] + s_red[6][col] + s_red[7][col];
        const uint32_t vch = (u * 96u + vh) * 32u + col;
        const float* vw = conv_w + static_cast<size_t>(vch) * 4u;
        const float vs0 = conv_state[0ull * 11264ull + vch];
        const float vs1 = conv_state[1ull * 11264ull + vch];
        const float vs2 = conv_state[2ull * 11264ull + vch];
        const float vcur = raw_b[vch];
        const float vconv = dory_silu(fmaf(vcur, vw[3], fmaf(vs2, vw[2], fmaf(vs1, vw[1], vs0 * vw[0]))));
        conv_state[0ull * 11264ull + vch] = vs1;
        conv_state[1ull * 11264ull + vch] = vs2;
        conv_state[2ull * 11264ull + vch] = vcur;
        s_delta[col] = s_beta[u][g] * (vconv - sk);
      }
      __syncthreads();
      const float delta = s_delta[col];
#pragma unroll
      for (uint32_t n = 0u; n < 8u; ++n) {
        lane_s[n] = fmaf(delta, s_k[u][grp + 8u * n], lane_s[n]);
      }
      __syncthreads();
    }

    float ro = 0.0f;
#pragma unroll
    for (uint32_t n = 0u; n < 8u; ++n) {
      sh[(grp + 8u * n) * 32u + col] = lane_s[n];
      ro = fmaf(lane_s[n], s_q[grp + 8u * n], ro);
    }
    s_red[grp][col] = ro;
    __syncthreads();
    if (grp == 0u) {
      const float ro_tot = s_red[0][col] + s_red[1][col] + s_red[2][col] + s_red[3][col] +
                           s_red[4][col] + s_red[5][col] + s_red[6][col] + s_red[7][col];
      const uint32_t j = g * 32u + col;
      s_g[j] = ro_tot * dory_silu(z_base[j]);
    }
    __syncthreads();
  }

  // 4. Per-key-head group (384 dims) RMSNorm directly in LDS -> write out[b, kh*384 + j].
  float sq = 0.0f;
  for (uint32_t j = tid; j < 384u; j += 256u) {
    const float gv = s_g[j];
    sq = fmaf(gv, gv, sq);
  }
  const float total_sq = block_reduce_sum(sq);
  const float inv = rsqrtf(total_sq / 384.0f + eps);
  const float* nw = gdp_norm_w + static_cast<size_t>(kh) * 384ull;
  float* out_b = out + static_cast<size_t>(b) * 3072ull + static_cast<size_t>(kh) * 384ull;
  for (uint32_t j = tid; j < 384u; j += 256u) {
    out_b[j] = s_g[j] * inv * nw[j];
  }
}

// Batched B-slot single-token FP16 KV cache append.
// Grid: (ceil(kv_dim / 256), B, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_kv_append_fp16_batched(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const uint64_t* __restrict__ slot_kv_k_ptrs,
    const uint64_t* __restrict__ slot_kv_v_ptrs,
    const int32_t* __restrict__ batch_slots,
    const uint32_t* __restrict__ batch_pos,
    uint32_t vattn,
    uint32_t max_ctx,
    uint32_t B,
    uint32_t kv_dim) {
  const uint32_t d = blockIdx.x * 256u + threadIdx.x;
  const uint32_t b = blockIdx.y;
  if (b >= B || d >= kv_dim) return;
  const int32_t sl = batch_slots[b];
  const uint32_t pos = batch_pos[b];
  const size_t layer_elems = static_cast<size_t>(max_ctx) * kv_dim;
  uint16_t* kc = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(slot_kv_k_ptrs[sl])) +
                 static_cast<size_t>(vattn) * layer_elems;
  uint16_t* vc = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(slot_kv_v_ptrs[sl])) +
                 static_cast<size_t>(vattn) * layer_elems;
  const size_t src = static_cast<size_t>(b) * kv_dim + d;
  const size_t dst = static_cast<size_t>(pos) * kv_dim + d;
  kc[dst] = f32_to_fp16_bits(k_in[src]);
  vc[dst] = f32_to_fp16_bits(v_in[src]);
}

// Batched B-slot single-token zero-barrier Wave32 cooperative NoPE GQA attention (24Q:8KV, D=128).
// Supports Block=(256,1,1) (8 waves, B<=2) or Block=(128,1,1) (4 waves, B>2).
// Grid: (24, B, 1), Block: (128 or 256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gqa_attn_batched(
    const float* __restrict__ q,
    const uint64_t* __restrict__ slot_kv_k_ptrs,
    const uint64_t* __restrict__ slot_kv_v_ptrs,
    const int32_t* __restrict__ batch_slots,
    const uint32_t* __restrict__ batch_pos,
    float* __restrict__ out,
    uint32_t vattn,
    uint32_t max_ctx,
    uint32_t B) {
  const uint32_t qh = blockIdx.x;
  const uint32_t b = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || b >= B) return;

  const int32_t sl = batch_slots[b];
  const uint32_t seq_len = batch_pos[b] + 1u;
  const uint32_t kv_stride = static_cast<uint32_t>(kDoryAttnKvHeads * kDoryAttnHeadDim);
  const size_t layer_elems = static_cast<size_t>(max_ctx) * kv_stride;
  const uint16_t* k_cache =
      reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(slot_kv_k_ptrs[sl])) +
      static_cast<size_t>(vattn) * layer_elems;
  const uint16_t* v_cache =
      reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(slot_kv_v_ptrs[sl])) +
      static_cast<size_t>(vattn) * layer_elems;

  const size_t q_off = (static_cast<size_t>(b) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory2_gqa_decode_coop_impl(q + q_off, k_cache, v_cache, out + q_off, qh / 3u, seq_len);
}

// Batched B-slot single-token BlendQ KV cache append (K=TQ8 1040B/tok, V=TQ4 528B/tok).
// Supports static contiguous KV (page_table == nullptr) or elastic paged KV (16 tok/page).
// Grid: (B, 1, 1), Block: (256, 1, 1) (8 Wave32s = 1 wave per KV head 0..7).
__global__ void __launch_bounds__(256) k_dory2_kv_append_blendq_batched(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const uint64_t* __restrict__ slot_kv_k_ptrs,
    const uint64_t* __restrict__ slot_kv_v_ptrs,
    const int32_t* __restrict__ batch_slots,
    const uint32_t* __restrict__ batch_pos,
    uint32_t vattn,
    uint32_t max_ctx,
    uint32_t B,
    const int* __restrict__ page_table,
    int page_table_stride) {
  const uint32_t b = blockIdx.x;
  const uint32_t kvh = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  if (b >= B || kvh >= static_cast<uint32_t>(kDoryAttnKvHeads)) return;

  const int32_t sl = batch_slots[b];
  const uint32_t pos = batch_pos[b];
  const int* slot_pt =
      (page_table != nullptr)
          ? (page_table + static_cast<size_t>(sl) * static_cast<size_t>(page_table_stride))
          : nullptr;
  const size_t phys_pos =
      static_cast<size_t>(dory2_phys_tok(static_cast<int>(pos), slot_pt));
  const size_t k_layer_bytes = static_cast<size_t>(max_ctx) * kDoryTq8KRowBytes;
  const size_t v_layer_bytes = static_cast<size_t>(max_ctx) * kDoryTq4VRowBytes;
  uint8_t* k_row = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(slot_kv_k_ptrs[sl])) +
                   static_cast<size_t>(vattn) * k_layer_bytes +
                   phys_pos * kDoryTq8KRowBytes;
  uint8_t* v_row = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(slot_kv_v_ptrs[sl])) +
                   static_cast<size_t>(vattn) * v_layer_bytes +
                   phys_pos * kDoryTq4VRowBytes;
  const size_t src_off = (static_cast<size_t>(b) * kDoryAttnKvHeads + kvh) * kDoryAttnHeadDim;
  dory2_kv_append_blendq_head_impl(
      k_in + src_off, v_in + src_off, k_row, v_row, vattn, kvh, lane);
}

// Batched B-slot single-token zero-barrier Wave32 cooperative BlendQ NoPE GQA attention.
// Supports static contiguous KV (page_table == nullptr) or elastic paged KV (16 tok/page).
// Supports Block=(256,1,1) (8 waves, B<=2) or Block=(128,1,1) (4 waves, B>2).
// Grid: (24, B, 1), Block: (128 or 256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gqa_attn_batched_blendq(
    const float* __restrict__ q,
    const uint64_t* __restrict__ slot_kv_k_ptrs,
    const uint64_t* __restrict__ slot_kv_v_ptrs,
    const int32_t* __restrict__ batch_slots,
    const uint32_t* __restrict__ batch_pos,
    float* __restrict__ out,
    uint32_t vattn,
    uint32_t max_ctx,
    uint32_t B,
    const int* __restrict__ page_table,
    int page_table_stride) {
  const uint32_t qh = blockIdx.x;
  const uint32_t b = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || b >= B) return;

  const int32_t sl = batch_slots[b];
  const uint32_t seq_len = batch_pos[b] + 1u;
  const int* slot_pt =
      (page_table != nullptr)
          ? (page_table + static_cast<size_t>(sl) * static_cast<size_t>(page_table_stride))
          : nullptr;
  const size_t k_layer_bytes = static_cast<size_t>(max_ctx) * kDoryTq8KRowBytes;
  const size_t v_layer_bytes = static_cast<size_t>(max_ctx) * kDoryTq4VRowBytes;
  const uint8_t* k_cache =
      reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(slot_kv_k_ptrs[sl])) +
      static_cast<size_t>(vattn) * k_layer_bytes;
  const uint8_t* v_cache =
      reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(slot_kv_v_ptrs[sl])) +
      static_cast<size_t>(vattn) * v_layer_bytes;

  const size_t q_off = (static_cast<size_t>(b) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory2_gqa_decode_coop_blendq_impl(
      q + q_off, k_cache, v_cache, out + q_off, vattn, qh / 3u, seq_len, slot_pt, false);
}

__global__ void __launch_bounds__(256) k_dory2_kv_append_tq8_batched(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const uint64_t* __restrict__ slot_kv_k_ptrs,
    const uint64_t* __restrict__ slot_kv_v_ptrs,
    const int32_t* __restrict__ batch_slots,
    const uint32_t* __restrict__ batch_pos,
    uint32_t vattn,
    uint32_t max_ctx,
    uint32_t B,
    const int* __restrict__ page_table,
    int page_table_stride) {
  const uint32_t b = blockIdx.x;
  const uint32_t kvh = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  if (b >= B || kvh >= static_cast<uint32_t>(kDoryAttnKvHeads)) return;
  const int32_t sl = batch_slots[b];
  const uint32_t pos = batch_pos[b];
  const int* slot_pt =
      (page_table != nullptr)
          ? (page_table + static_cast<size_t>(sl) * static_cast<size_t>(page_table_stride))
          : nullptr;
  const size_t phys_pos =
      static_cast<size_t>(dory2_phys_tok(static_cast<int>(pos), slot_pt));
  const size_t kv_layer_bytes = static_cast<size_t>(max_ctx) * kDoryTq8KRowBytes;
  uint8_t* k_row = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(slot_kv_k_ptrs[sl])) +
                   static_cast<size_t>(vattn) * kv_layer_bytes + phys_pos * kDoryTq8KRowBytes;
  uint8_t* v_row = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(slot_kv_v_ptrs[sl])) +
                   static_cast<size_t>(vattn) * kv_layer_bytes + phys_pos * kDoryTq8KRowBytes;
  const size_t src_off = (static_cast<size_t>(b) * kDoryAttnKvHeads + kvh) * kDoryAttnHeadDim;
  dory2_kv_append_blendq_head_impl(
      k_in + src_off, v_in + src_off, k_row, v_row, vattn, kvh, lane, true);
}

__global__ void __launch_bounds__(256) k_dory2_gqa_attn_batched_tq8(
    const float* __restrict__ q,
    const uint64_t* __restrict__ slot_kv_k_ptrs,
    const uint64_t* __restrict__ slot_kv_v_ptrs,
    const int32_t* __restrict__ batch_slots,
    const uint32_t* __restrict__ batch_pos,
    float* __restrict__ out,
    uint32_t vattn,
    uint32_t max_ctx,
    uint32_t B,
    const int* __restrict__ page_table,
    int page_table_stride) {
  const uint32_t qh = blockIdx.x;
  const uint32_t b = blockIdx.y;
  if (qh >= static_cast<uint32_t>(kDoryAttnQHeads) || b >= B) return;
  const int32_t sl = batch_slots[b];
  const uint32_t seq_len = batch_pos[b] + 1u;
  const int* slot_pt =
      (page_table != nullptr)
          ? (page_table + static_cast<size_t>(sl) * static_cast<size_t>(page_table_stride))
          : nullptr;
  const size_t kv_layer_bytes = static_cast<size_t>(max_ctx) * kDoryTq8KRowBytes;
  const uint8_t* k_cache =
      reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(slot_kv_k_ptrs[sl])) +
      static_cast<size_t>(vattn) * kv_layer_bytes;
  const uint8_t* v_cache =
      reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(slot_kv_v_ptrs[sl])) +
      static_cast<size_t>(vattn) * kv_layer_bytes;
  const size_t q_off = (static_cast<size_t>(b) * kDoryAttnQHeads + qh) * kDoryAttnHeadDim;
  dory2_gqa_decode_coop_blendq_impl(
      q + q_off, k_cache, v_cache, out + q_off, vattn, qh / 3u, seq_len, slot_pt, true);
}


// ---------------------------------------------------------------------------
// Wave-2 Roofline Kernels (M=1..8 Native 6.00-bpw T5P5 4-Way Quad MR8,
// Q8_0 SOA MR8 lm_head, BF16 Pair MR8, Fused ReLU^2 + FITQ2 Prep-X)
// ---------------------------------------------------------------------------

// Fused ReLU^2 + FITQ2 1-sided SUH Hadamard-128 input quantizer -> x_q8[M, K_pad] + x_ds[M, K_pad/128].
// Grid: (ceil(K_pad / 1024), M, 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_relu2_fitq2_prep_x(
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ suh_bits,
    int8_t* __restrict__ x_q8,
    float2* __restrict__ x_ds,
    uint32_t M,
    uint32_t logical_K,
    uint32_t K_pad) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t blk = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= static_cast<int32_t>(M) || (blk << 7) >= static_cast<int32_t>(K_pad)) return;

  const int32_t c0 = (blk << 7) + (lane << 2);
  const float* xm = x_f32 + static_cast<size_t>(m) * logical_K;
  auto r2 = [](float z) __device__ -> float {
    const float r = fmaxf(0.0f, z);
    return r * r;
  };
  float4 v;
  if (suh_bits != nullptr) {
    v.x = (c0 + 0 < static_cast<int32_t>(logical_K)) ? (r2(xm[c0 + 0]) * suh_sign_at(suh_bits, c0 + 0)) : 0.0f;
    v.y = (c0 + 1 < static_cast<int32_t>(logical_K)) ? (r2(xm[c0 + 1]) * suh_sign_at(suh_bits, c0 + 1)) : 0.0f;
    v.z = (c0 + 2 < static_cast<int32_t>(logical_K)) ? (r2(xm[c0 + 2]) * suh_sign_at(suh_bits, c0 + 2)) : 0.0f;
    v.w = (c0 + 3 < static_cast<int32_t>(logical_K)) ? (r2(xm[c0 + 3]) * suh_sign_at(suh_bits, c0 + 3)) : 0.0f;
    fwht128_warp(v, lane);
  } else {
    v.x = (c0 + 0 < static_cast<int32_t>(logical_K)) ? r2(xm[c0 + 0]) : 0.0f;
    v.y = (c0 + 1 < static_cast<int32_t>(logical_K)) ? r2(xm[c0 + 1]) : 0.0f;
    v.z = (c0 + 2 < static_cast<int32_t>(logical_K)) ? r2(xm[c0 + 2]) : 0.0f;
    v.w = (c0 + 3 < static_cast<int32_t>(logical_K)) ? r2(xm[c0 + 3]) : 0.0f;
  }

  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int32_t off = 16; off >= 1; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, off, 32));
  }
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const int32_t q0 = min(127, max(-127, __float2int_rn(v.x * inv_d)));
  const int32_t q1 = min(127, max(-127, __float2int_rn(v.y * inv_d)));
  const int32_t q2 = min(127, max(-127, __float2int_rn(v.z * inv_d)));
  const int32_t q3 = min(127, max(-127, __float2int_rn(v.w * inv_d)));
  int32_t qsum = (q0 + q1) + (q2 + q3);
#pragma unroll
  for (int32_t off = 16; off >= 1; off >>= 1) {
    qsum += __shfl_xor(qsum, off, 32);
  }
  const uint32_t n_ksup = K_pad >> 7u;
  if (lane == 0) {
    x_ds[static_cast<size_t>(m) * n_ksup + blk] = make_float2(d, d * static_cast<float>(qsum));
  }
  const uint32_t pk =
      (static_cast<uint32_t>(q0) & 0xFFu) |
      ((static_cast<uint32_t>(q1) & 0xFFu) << 8u) |
      ((static_cast<uint32_t>(q2) & 0xFFu) << 16u) |
      ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
  *reinterpret_cast<uint32_t*>(
      x_q8 + static_cast<size_t>(m) * K_pad + (blk << 7) + (lane << 2)) = pk;
}

// Multi-row M=1..8 Q8_0 SOA GEMV: reads each 402 MiB lm_head / Q8_0 block ONCE across up to 8 tokens!
// Grid: (ceil(rows / 8), ceil(batch / 8), 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemv_q8_0_soa_mr8(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    const int32_t* __restrict__ x_q8_i32,
    const float* __restrict__ x_d_f32,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t out_stride,
    uint32_t col_offset,
    uint32_t add_mode) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row0 = (blockIdx.x * 4u + wid) * 2u;
  const uint32_t m_base = blockIdx.y * 8u;
  if (row0 >= rows || m_base >= batch) return;
  const uint32_t m_cnt = min(8u, batch - m_base);
  const bool has1 = (row0 + 1u < rows);

  const uint32_t n_blks = cols >> 5u;
  const uint4* w0 = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(row0) * cols);
  const uint4* w1 = has1 ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(row0 + 1u) * cols) : w0;
  const uint16_t* d0 = w_d + static_cast<size_t>(row0) * n_blks;
  const uint16_t* d1 = has1 ? (w_d + static_cast<size_t>(row0 + 1u) * n_blks) : d0;

  float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (uint32_t b = lane; b < n_blks; b += 32u) {
    const uint4 q0_lo = w0[b * 2u];
    const uint4 q0_hi = w0[b * 2u + 1u];
    const float wd0 = fp16_bits_to_f32(d0[b]);
    uint4 q1_lo = q0_lo, q1_hi = q0_hi;
    float wd1 = 0.0f;
    if (has1) {
      q1_lo = w1[b * 2u];
      q1_hi = w1[b * 2u + 1u];
      wd1 = fp16_bits_to_f32(d1[b]);
    }
    for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
      const uint32_t m = m_base + mi;
      const uint4* xm_q8 = reinterpret_cast<const uint4*>(x_q8_i32 + static_cast<size_t>(m) * (cols >> 2u));
      const float d_x = x_d_f32[static_cast<size_t>(m) * n_blks + b];
      const uint4 x_lo = xm_q8[b * 2u];
      const uint4 x_hi = xm_q8[b * 2u + 1u];
      int32_t s0 = 0;
      s0 = dory_dot4_i8(q0_lo.x, x_lo.x, s0);
      s0 = dory_dot4_i8(q0_lo.y, x_lo.y, s0);
      s0 = dory_dot4_i8(q0_lo.z, x_lo.z, s0);
      s0 = dory_dot4_i8(q0_lo.w, x_lo.w, s0);
      s0 = dory_dot4_i8(q0_hi.x, x_hi.x, s0);
      s0 = dory_dot4_i8(q0_hi.y, x_hi.y, s0);
      s0 = dory_dot4_i8(q0_hi.z, x_hi.z, s0);
      s0 = dory_dot4_i8(q0_hi.w, x_hi.w, s0);
      acc0[mi] = fmaf(wd0 * d_x, static_cast<float>(s0), acc0[mi]);
      if (has1) {
        int32_t s1 = 0;
        s1 = dory_dot4_i8(q1_lo.x, x_lo.x, s1);
        s1 = dory_dot4_i8(q1_lo.y, x_lo.y, s1);
        s1 = dory_dot4_i8(q1_lo.z, x_lo.z, s1);
        s1 = dory_dot4_i8(q1_lo.w, x_lo.w, s1);
        s1 = dory_dot4_i8(q1_hi.x, x_hi.x, s1);
        s1 = dory_dot4_i8(q1_hi.y, x_hi.y, s1);
        s1 = dory_dot4_i8(q1_hi.z, x_hi.z, s1);
        s1 = dory_dot4_i8(q1_hi.w, x_hi.w, s1);
        acc1[mi] = fmaf(wd1 * d_x, static_cast<float>(s1), acc1[mi]);
      }
    }
  }

  const uint32_t stride = (out_stride > 0u) ? out_stride : rows;
  const float b0 = (bias != nullptr) ? bias[row0] : 0.0f;
  const float b1 = (has1 && bias != nullptr) ? bias[row0 + 1u] : 0.0f;
  for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
    const float v0 = warp_reduce_sum(acc0[mi]) + b0;
    const float v1 = has1 ? (warp_reduce_sum(acc1[mi]) + b1) : 0.0f;
    if (lane == 0u) {
      float* dst0 = y + static_cast<size_t>(m_base + mi) * stride + col_offset + row0;
      if (add_mode) *dst0 += v0;
      else *dst0 = v0;
      if (has1) {
        float* dst1 = dst0 + 1u;
        if (add_mode) *dst1 += v1;
        else *dst1 = v1;
      }
    }
  }
}

// Fused 2-way BF16 MR8 GEMV (GDP a_proj[96] + b_proj[288], zero f32_to_bf16 launch, M=1..256).
// Grid: (ceil((rows0 + rows1) / 4), ceil(batch / 8), 1), Block: (128, 1, 1).
__global__ void __launch_bounds__(128) k_dory2_gemv_bf16_mr8_pair(
    const uint16_t* __restrict__ w0,
    const uint16_t* __restrict__ w1,
    float* __restrict__ y0,
    float* __restrict__ y1,
    const float* __restrict__ x,
    uint32_t rows0,
    uint32_t rows1,
    uint32_t cols,
    uint32_t batch) {
  const uint32_t wid = threadIdx.x >> 5u;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g_row = blockIdx.x * 4u + wid;
  const uint32_t m_base = blockIdx.y * 8u;
  const uint32_t tot_rows = rows0 + rows1;
  if (g_row >= tot_rows || m_base >= batch) return;
  const uint32_t m_cnt = min(8u, batch - m_base);
  const bool is1 = (g_row >= rows0);
  const uint32_t r = is1 ? (g_row - rows0) : g_row;
  const uint32_t rows_m = is1 ? rows1 : rows0;
  const uint4* wv = reinterpret_cast<const uint4*>((is1 ? w1 : w0) + static_cast<size_t>(r) * cols);
  float* y_dst = is1 ? y1 : y0;
  const uint32_t n_vec = cols >> 3u;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (uint32_t v = lane; v < n_vec; v += 32u) {
    const uint4 p = wv[v];
    const float fw0 = bf16_bits_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu));
    const float fw1 = bf16_bits_to_f32(static_cast<uint16_t>(p.x >> 16u));
    const float fw2 = bf16_bits_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu));
    const float fw3 = bf16_bits_to_f32(static_cast<uint16_t>(p.y >> 16u));
    const float fw4 = bf16_bits_to_f32(static_cast<uint16_t>(p.z & 0xFFFFu));
    const float fw5 = bf16_bits_to_f32(static_cast<uint16_t>(p.z >> 16u));
    const float fw6 = bf16_bits_to_f32(static_cast<uint16_t>(p.w & 0xFFFFu));
    const float fw7 = bf16_bits_to_f32(static_cast<uint16_t>(p.w >> 16u));
    for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
      const float4* xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(m_base + mi) * cols);
      const float4 x0 = xv[v * 2u];
      const float4 x1 = xv[v * 2u + 1u];
      float a = acc[mi];
      a = fmaf(fw0, x0.x, a);
      a = fmaf(fw1, x0.y, a);
      a = fmaf(fw2, x0.z, a);
      a = fmaf(fw3, x0.w, a);
      a = fmaf(fw4, x1.x, a);
      a = fmaf(fw5, x1.y, a);
      a = fmaf(fw6, x1.z, a);
      a = fmaf(fw7, x1.w, a);
      acc[mi] = a;
    }
  }
  for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
    const float sum = warp_reduce_sum(acc[mi]);
    if (lane == 0u) {
      y_dst[static_cast<size_t>(m_base + mi) * rows_m + r] = sum;
    }
  }
}

// Native 6.00-bpw T5P5 M=1..8 4-Way Multi-Output MR8 GEMV (tile_r = 16, 0 ULP diff vs M=1!).
// Decodes each 16x16 T5P5 (44 u32) trellis tile ONCE in registers and dots against all M<=8 rows!
// Grid: (tg_total, ceil(batch / 8), 1), Block: (256, 1, 1).
__global__ void __launch_bounds__(256) k_dory2_gemv_fitq2_t5p5_mr8_quad(
    const uint32_t* __restrict__ tiles0, const float* __restrict__ s0, float* __restrict__ y0,
    uint32_t rows0, uint32_t stride0, uint32_t col_off0,
    const uint32_t* __restrict__ tiles1, const float* __restrict__ s1, float* __restrict__ y1,
    uint32_t rows1, uint32_t stride1, uint32_t col_off1,
    const uint32_t* __restrict__ tiles2, const float* __restrict__ s2, float* __restrict__ y2,
    uint32_t rows2, uint32_t stride2, uint32_t col_off2,
    const uint32_t* __restrict__ tiles3, const float* __restrict__ s3, float* __restrict__ y3,
    uint32_t rows3, uint32_t stride3, uint32_t col_off3,
    uint32_t tg_p1, uint32_t tg_p2, uint32_t tg_p3,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    uint32_t n_mats,
    uint32_t K_pad,
    uint32_t batch) {
  const uint32_t gx = blockIdx.x;
  const uint32_t m_base = blockIdx.y * 8u;
  if (m_base >= batch) return;
  const uint32_t m_cnt = min(8u, batch - m_base);

  uint32_t mi_mat = 0u;
  uint32_t tg_base = 0u;
  if (n_mats > 1u && gx >= tg_p1) { mi_mat = 1u; tg_base = tg_p1; }
  if (n_mats > 2u && gx >= tg_p2) { mi_mat = 2u; tg_base = tg_p2; }
  if (n_mats > 3u && gx >= tg_p3) { mi_mat = 3u; tg_base = tg_p3; }
  const uint32_t tr = gx - tg_base;

  const uint32_t* tiles = (mi_mat == 0u) ? tiles0 : (mi_mat == 1u) ? tiles1 : (mi_mat == 2u) ? tiles2 : tiles3;
  const float* s_eff    = (mi_mat == 0u) ? s0     : (mi_mat == 1u) ? s1     : (mi_mat == 2u) ? s2     : s3;
  float* y              = (mi_mat == 0u) ? y0     : (mi_mat == 1u) ? y1     : (mi_mat == 2u) ? y2     : y3;
  const uint32_t rows   = (mi_mat == 0u) ? rows0  : (mi_mat == 1u) ? rows1  : (mi_mat == 2u) ? rows2  : rows3;
  const uint32_t out_st = (mi_mat == 0u) ? stride0: (mi_mat == 1u) ? stride1: (mi_mat == 2u) ? stride2: stride3;
  const uint32_t col_off= (mi_mat == 0u) ? col_off0:(mi_mat == 1u) ? col_off1:(mi_mat == 2u) ? col_off2:col_off3;
  if ((tr << 4u) >= rows) return;

  __shared__ float s_part[8][8][16];
  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t l16 = lane & 15u;
  const uint32_t lhi = lane >> 4u;
  const uint32_t p0 = lhi << 1u;
  const uint32_t n_ksup = K_pad >> 7u;
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4u) * 44u;
  const uint32_t* row_tiles = tiles + static_cast<size_t>(tr) * row_stride_u32;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (uint32_t ks = wave; ks < n_ksup; ks += 8u) {
    int32_t isum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t* ks_tiles = row_tiles + static_cast<size_t>(ks) * 352u;
#pragma unroll 1
    for (uint32_t ti = 0u; ti < 8u; ++ti) {
      const uint32_t* tw = ks_tiles + static_cast<size_t>(ti) * 44u;
      uint32_t w0, w1;
      fitq2_decode_pair_i8x4<5>(tw, l16, p0, w0, w1);
      const size_t x_col_off = (static_cast<size_t>(ks) << 7u) + (ti << 4u) + (lhi << 3u);
      for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
        const uint2 xv = *reinterpret_cast<const uint2*>(
            x_q8 + static_cast<size_t>(m_base + mi) * K_pad + x_col_off);
        int32_t s = isum[mi];
        s = dory_dot4_i8(w0, xv.x, s);
        s = dory_dot4_i8(w1, xv.y, s);
        isum[mi] = s;
      }
    }
    for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
      const float2 ds = x_ds[static_cast<size_t>(m_base + mi) * n_ksup + ks];
      acc[mi] = fmaf(ds.x, static_cast<float>(isum[mi]), acc[mi]);
    }
  }

  for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
    float v = acc[mi] + __shfl_xor(acc[mi], 16, 32);
    if (lane < 16u) s_part[mi][wave][lane] = v;
  }
  __syncthreads();
  if (tid < 16u) {
    const uint32_t out_n = (tr << 4u) + tid;
    if (out_n < rows) {
      const float se = s_eff[out_n];
      const uint32_t stride = (out_st > 0u) ? out_st : rows;
      for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
        const float val = se * (s_part[mi][0][tid] + s_part[mi][1][tid] + s_part[mi][2][tid] +
                                s_part[mi][3][tid] + s_part[mi][4][tid] + s_part[mi][5][tid] +
                                s_part[mi][6][tid] + s_part[mi][7][tid]);
        y[static_cast<size_t>(m_base + mi) * stride + col_off + out_n] = val;
      }
    }
  }
}

}  // extern "C"
