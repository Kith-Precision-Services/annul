// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Muse Glimmer 1.5 Device Kernels (gfx1151 / Wave32).
//
// Composes with Hearth's proven zero-spill Q8_0 SOA / BF16 / argmax primitives,
// adding zero-spill RDNA3.5 (gfx1151) kernels for Muse Glimmer 1.5's exact math:
//   - Weightless RMSNorm token embeddings (with optional unnormed copy for DFlash-2)
//   - Centered sandwich RMSNorms (output = rms_norm(x, eps) * (1 + w)) with
//     fused post_norm + residual + next pre_norm (deleting 104 barriers/pass)
//   - 1-cycle v_perm_b32 OCP MXFP4 GEMV (M=1) & hardware FP16 WMMA64 (M>=2..512)
//   - QK weightless RMSNorm (* qk_scale_factor on Q) + NeoX RoPE (SWA) / NoPE (full)
//     + direct FP16 KV write (ring-wrapped for SWA, linear elastic bands for full)
//   - Hardware FP16 WMMA 16:1 GQA FlashAttention (32 Q : 2 KV, 16x KV reuse)
//     fused with * sigmoid(attn_gate), supporting both single-slot and batched slots
//   - Fused SwiGLU on concatenated [gate, up] projection
//   - Standard final RMSNorm + output_multiplier + Gemma-style tanh logit softcap

#pragma once

#include "kps/keel/muse_q8_tiles.hpp"
#include "kps/keel/hearth_aql_kernels.hpp"
#include "kps/keel/muse_lm_head_cuda.hpp"
#include "kps/keel/muse_shortlist_kernels.hpp"
#include "kps/keel/turboquant_kv.hpp"

#include <cstdint>

namespace kps::keel::muse_kernels {

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

using hearth_kernels::dev_bf16_to_f32;
using hearth_kernels::dev_f16_to_f32;
using hearth_kernels::dev_f32_to_bf16_rn;
using hearth_kernels::dev_f32_to_f16;
using hearth_kernels::dev_mxfp4_half_scale;
using hearth_kernels::dev_q8_gemv_b_start;

#if !defined(__CUDACC__)
// Universal 16-block LPDDR5X channel stagger for Wave32 WMMA tiles (gfx1151 covers
// K=1024/1536/2048/3072/4096/6656/19968; gfx12 preserves its pre-existing schedule).
__device__ __forceinline__ int32_t muse_wmma_b0_stagger(int32_t nblk, int32_t bx) noexcept {
#if !ANNUL_AMD_GFX12
  if ((nblk & 15) == 0 && nblk >= 32) {
    const int32_t n_g16 = nblk >> 4;
    const int32_t n_st = (n_g16 >= 8) ? 8 : n_g16;
    const int32_t g_step = (n_g16 >= 8) ? (n_g16 >> 3) : 1;
    return ((bx % n_st) * g_step) << 4;
  }
#else
  if ((nblk & 15) == 0 && nblk >= 128) return (bx & 7) << 4;
#endif
  if (nblk >= 128 && (nblk & 7) == 0) return (bx & 7) << 3;
  if (nblk >= 64 && (nblk & 3) == 0) return (bx & 3) << 4;
  return 0;
}

// Universal 32-block (or 16-block when nblk%32==16) LPDDR5X channel stagger for 32-lane MXFP4 GEMV.
__device__ __forceinline__ int32_t muse_mxfp4_gemv_b_start(int32_t nblk, int32_t wave_gid) noexcept {
  if ((nblk & 31) == 0 && nblk >= 64) {
    const int32_t n_g32 = nblk >> 5;
    return ((n_g32 >= 4) ? (wave_gid & 3) : (wave_gid % n_g32)) << 5;
  }
  if ((nblk & 15) == 0 && nblk >= 48) {
    const int32_t n_g32 = nblk >> 5;
    if (n_g32 >= 4) return (wave_gid & 3) << 5;
    if (n_g32 >= 2) return (wave_gid % n_g32) << 5;
    return (wave_gid % 3) << 4;
  }
  return 0;
}
#endif

using fp16_t = kps::keel::gpu_compat::fp16_t;
using fp16_vec2_t = kps::keel::gpu_compat::fp16_vec2_t;
using fp16_vec16_t = kps::keel::gpu_compat::fp16_vec16_t;
using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;

// Fast NeoX RoPE inv_freq helper for head_dim == 128: replaces 4 slow powf()
// calls/lane with 1 log2f() + 4 exp2f() (tighter than powf at 12K, ~0.004 at 131K).
__device__ __forceinline__ void muse_rope128_freqs(
    int32_t pos, int32_t d_pair0, float rope_theta, float (&freqs)[4]) noexcept {
  const float log2_step = -log2f(rope_theta) * (2.0f / 128.0f);
  const float fpos = static_cast<float>(pos);
  freqs[0] = fpos * exp2f(log2_step * static_cast<float>(d_pair0 + 0));
  freqs[1] = fpos * exp2f(log2_step * static_cast<float>(d_pair0 + 1));
  freqs[2] = fpos * exp2f(log2_step * static_cast<float>(d_pair0 + 2));
  freqs[3] = fpos * exp2f(log2_step * static_cast<float>(d_pair0 + 3));
}

__device__ __forceinline__ fp16_t muse_f32_to_fp16_val(float x) noexcept {
#if defined(__CUDACC__)
  return __float2half(x);
#else
  return static_cast<_Float16>(x);
#endif
}

__device__ __forceinline__ fp16_t muse_f16_bits_to_val(uint16_t bits) noexcept {
  fp16_t v;
  __builtin_memcpy(&v, &bits, 2);
  return v;
}

__device__ __forceinline__ void muse_scale_fp16x16(fp16_vec16_t& v, fp16_t s) noexcept {
#pragma unroll
  for (int32_t i = 0; i < 16; ++i) {
#if defined(__CUDACC__)
    v[i] = __hmul(v[i], s);
#else
    v[i] *= s;
#endif
  }
}

__device__ __forceinline__ void muse_unpack_i8x16_scaled_fp16(
    const uint4& q16, fp16_t d, fp16_vec16_t& out) noexcept {
  const uint32_t w[4] = {q16.x, q16.y, q16.z, q16.w};
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const uint32_t v = w[i];
    const float f0 = static_cast<float>(static_cast<int8_t>(v & 0xFFu));
    const float f1 = static_cast<float>(static_cast<int8_t>((v >> 8u) & 0xFFu));
    const float f2 = static_cast<float>(static_cast<int8_t>((v >> 16u) & 0xFFu));
    const float f3 = static_cast<float>(static_cast<int8_t>((v >> 24u) & 0xFFu));
#if defined(__CUDACC__)
    out[i * 4 + 0] = __hmul(__float2half(f0), d);
    out[i * 4 + 1] = __hmul(__float2half(f1), d);
    out[i * 4 + 2] = __hmul(__float2half(f2), d);
    out[i * 4 + 3] = __hmul(__float2half(f3), d);
#else
    out[i * 4 + 0] = static_cast<_Float16>(f0) * d;
    out[i * 4 + 1] = static_cast<_Float16>(f1) * d;
    out[i * 4 + 2] = static_cast<_Float16>(f2) * d;
    out[i * 4 + 3] = static_cast<_Float16>(f3) * d;
#endif
  }
}

__device__ __forceinline__ float muse_wave_sum(float v) noexcept {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
  return v;
}

__device__ __forceinline__ float muse_wave_max(float v) noexcept {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
  return v;
}

#if defined(__CUDACC__)
// Native Ampere/Blackwell Tensor Core helpers (zero __shfl_sync in K-loops).
// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32:
//   A: [M=16, K=16] row-major, B: [N=8, K=16] row-major (= [K=16, N=8] col-major),
//   D/C: [M=16, N=8] row-major. Lane (gid = lane>>2, tid4 = lane&3) owns:
//     a0=A[gid, 2*tid4..+1], a1=A[gid+8, 2*tid4..+1],
//     a2=A[gid, 2*tid4+8..+9], a3=A[gid+8, 2*tid4+8..+9]
//     b0=W[gid, 2*tid4..+1], b1=W[gid, 2*tid4+8..+9]
//     d0=D[gid, 2*tid4], d1=D[gid, 2*tid4+1], d2=D[gid+8, 2*tid4], d3=D[gid+8, 2*tid4+1]
__device__ __forceinline__ void muse_cuda_load_a_m16k16(
    const uint16_t* sX_base, int32_t stride_h, int32_t gid, int32_t tid4,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) noexcept {
  const int32_t c0 = tid4 * 2;
  a0 = *reinterpret_cast<const uint32_t*>(sX_base + gid * stride_h + c0);
  a1 = *reinterpret_cast<const uint32_t*>(sX_base + (gid + 8) * stride_h + c0);
  a2 = *reinterpret_cast<const uint32_t*>(sX_base + gid * stride_h + c0 + 8);
  a3 = *reinterpret_cast<const uint32_t*>(sX_base + (gid + 8) * stride_h + c0 + 8);
}

__device__ __forceinline__ uint32_t muse_cuda_i8x2_to_fp16x2(uint32_t p16) noexcept {
  // Exact for all int8 in [-128, 127]: XOR 0x8080 maps q -> q+128 in [0, 255];
  // placing byte 0x64 (exp=25 -> 1024.0h, 1 ULP=1.0) yields exact biased halves.
  const uint32_t u = (p16 & 0xFFFFu) ^ 0x8080u;
  const uint32_t h_bits = __byte_perm(u, 0x6464u, 0x5140u);
  __half2 h2;
  __builtin_memcpy(&h2, &h_bits, 4);
  h2 = __hsub2(h2, __float2half2_rn(1152.0f));
  uint32_t out;
  __builtin_memcpy(&out, &h2, 4);
  return out;
}

__device__ __forceinline__ void muse_cuda_store_m16n8_strided(
    float* y, int32_t M, int32_t N, int32_t dst_col_off, int32_t dst_stride,
    int32_t m_base, int32_t n_base, int32_t gid, int32_t tid4,
    const float acc[4], int32_t add_res) noexcept {
  const int32_t c0 = n_base + tid4 * 2;
  const int32_t c1 = c0 + 1;
  const int32_t r0 = m_base + gid;
  const int32_t r1 = r0 + 8;
  if (r0 < M) {
    float* row0 = y + static_cast<size_t>(r0) * dst_stride + dst_col_off;
    if (c0 < N) row0[c0] = add_res ? (row0[c0] + acc[0]) : acc[0];
    if (c1 < N) row0[c1] = add_res ? (row0[c1] + acc[1]) : acc[1];
  }
  if (r1 < M) {
    float* row1 = y + static_cast<size_t>(r1) * dst_stride + dst_col_off;
    if (c0 < N) row1[c0] = add_res ? (row1[c0] + acc[2]) : acc[2];
    if (c1 < N) row1[c1] = add_res ? (row1[c1] + acc[3]) : acc[3];
  }
}

__device__ __forceinline__ void muse_cuda_store_m16n8(
    float* y, int32_t M, int32_t N, int32_t m_base, int32_t n_base,
    int32_t gid, int32_t tid4, const float acc[4], int32_t add_res) noexcept {
  muse_cuda_store_m16n8_strided(y, M, N, 0, N, m_base, n_base, gid, tid4, acc, add_res);
}
#endif

__device__ __forceinline__ float muse_silu(float x) noexcept {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float muse_sigmoid(float x) noexcept {
  return 1.0f / (1.0f + __expf(-x));
}

// 1-cycle v_perm_b32 (AMD) / prmt.b32 (CUDA) exact OCP MXFP4 (2 * E2M1) -> packed FP16x2 (0 LDS).
// Byte 0 of 0x42403c00u is 0x00, so selector nibbles 0 for low bytes work identically on AMD & NVIDIA.
__device__ __forceinline__ uint32_t muse_mxfp4_pair_to_fp16x2(uint32_t n0, uint32_t n1) noexcept {
  const uint32_t sel = ((n0 & 7u) << 8u) | ((n1 & 7u) << 24u);
  const uint32_t mag = __builtin_amdgcn_perm(0x4a484644u, 0x42403c00u, sel);
  const uint32_t sgn = ((n0 & 8u) << 12u) | ((n1 & 8u) << 28u);
  return mag | sgn;
}

__device__ __forceinline__ uint32_t muse_mxfp4_byte_to_fp16x2(uint32_t byte) noexcept {
  return muse_mxfp4_pair_to_fp16x2(byte & 0xFu, (byte >> 4u) & 0xFu);
}

__device__ __forceinline__ void muse_unpack_mxfp4x16_lo(const uint4& w4, fp16_vec16_t& out) noexcept {
  uint32_t p[8];
  p[0] = muse_mxfp4_byte_to_fp16x2(w4.x & 0xFFu);
  p[1] = muse_mxfp4_byte_to_fp16x2((w4.x >> 8) & 0xFFu);
  p[2] = muse_mxfp4_byte_to_fp16x2((w4.x >> 16) & 0xFFu);
  p[3] = muse_mxfp4_byte_to_fp16x2((w4.x >> 24) & 0xFFu);
  p[4] = muse_mxfp4_byte_to_fp16x2(w4.y & 0xFFu);
  p[5] = muse_mxfp4_byte_to_fp16x2((w4.y >> 8) & 0xFFu);
  p[6] = muse_mxfp4_byte_to_fp16x2((w4.y >> 16) & 0xFFu);
  p[7] = muse_mxfp4_byte_to_fp16x2((w4.y >> 24) & 0xFFu);
  __builtin_memcpy(&out, p, 32);
}

__device__ __forceinline__ void muse_unpack_mxfp4x16_hi(const uint4& w4, fp16_vec16_t& out) noexcept {
  uint32_t p[8];
  p[0] = muse_mxfp4_byte_to_fp16x2(w4.z & 0xFFu);
  p[1] = muse_mxfp4_byte_to_fp16x2((w4.z >> 8) & 0xFFu);
  p[2] = muse_mxfp4_byte_to_fp16x2((w4.z >> 16) & 0xFFu);
  p[3] = muse_mxfp4_byte_to_fp16x2((w4.z >> 24) & 0xFFu);
  p[4] = muse_mxfp4_byte_to_fp16x2(w4.w & 0xFFu);
  p[5] = muse_mxfp4_byte_to_fp16x2((w4.w >> 8) & 0xFFu);
  p[6] = muse_mxfp4_byte_to_fp16x2((w4.w >> 16) & 0xFFu);
  p[7] = muse_mxfp4_byte_to_fp16x2((w4.w >> 24) & 0xFFu);
  __builtin_memcpy(&out, p, 32);
}

__device__ __forceinline__ float muse_dot_mxfp4x8_fdot2(
    uint32_t b4,
    const fp16_vec2_t xp[4]) noexcept {
  float s = 0.0f;
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const uint32_t bits = muse_mxfp4_byte_to_fp16x2((b4 >> (i * 8)) & 0xFFu);
    fp16_vec2_t w2;
    __builtin_memcpy(&w2, &bits, 4);
    s = __builtin_amdgcn_fdot2(w2, xp[i], s, false);
  }
  return s;
}

// A flag known when the kernel is compiled, passed as an argument so one lambda body serves both cases.
template <bool B>
struct MuseFlag { static constexpr bool value = B; };

__device__ __forceinline__ void muse_quant_q8_block32(
    float val,
    int32_t lane,
    int8_t* dst_qs,
    float* dst_d) noexcept {
  const float amax = muse_wave_max(fabsf(val));
  const float d = amax * (1.0f / 127.0f);
  const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const int32_t q = max(-127, min(127, __float2int_rn(val * id)));
  dst_qs[lane] = static_cast<int8_t>(q);
  if (lane == 0) *dst_d = d;
}

__device__ __forceinline__ uint4 muse_ld_cs_v4_u32(const uint4* ptr) noexcept {
#if defined(__CUDA_ARCH__)
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#else
  return *ptr;
#endif
}

__device__ __forceinline__ uint8_t muse_ld_cs_u8(const uint8_t* ptr) noexcept {
#if defined(__CUDA_ARCH__)
  uint32_t v;
  asm volatile("ld.global.cs.u8 %0, [%1];\n" : "=r"(v) : "l"(ptr));
  return static_cast<uint8_t>(v);
#else
  return *ptr;
#endif
}

__device__ __forceinline__ uint16_t muse_ld_cs_u16(const uint16_t* ptr) noexcept {
#if defined(__CUDA_ARCH__)
  uint16_t v;
  asm volatile("ld.global.cs.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
  return v;
#else
  return *ptr;
#endif
}

__device__ __forceinline__ int32_t muse_sdot4(uint32_t a, uint32_t b, int32_t acc) noexcept {
#if defined(__CUDACC__)
  return __dp4a(static_cast<int32_t>(a), static_cast<int32_t>(b), acc);
#else
  return __builtin_amdgcn_sudot4(true, static_cast<int32_t>(a), true, static_cast<int32_t>(b), acc, false);
#endif
}

__device__ __forceinline__ int32_t muse_sdot16(uint4 a, uint4 b, int32_t acc = 0) noexcept {
  acc = muse_sdot4(a.x, b.x, acc);
  acc = muse_sdot4(a.y, b.y, acc);
  acc = muse_sdot4(a.z, b.z, acc);
  acc = muse_sdot4(a.w, b.w, acc);
  return acc;
}

// Exact 100%-lossless 2 * E2M1 nibble -> signed int8_t in [-12, +12]:
//   +nibble [0..7] -> {0, +1, +2, +3, +4, +6, +8, +12}
//   -nibble [8..15]-> {0, -1, -2, -3, -4, -6, -8, -12}
// Combined with dev_mxfp4_half_scale(e) = 0.5 * 2^(e - 127), product is exact!
__device__ __forceinline__ uint32_t muse_unpack_mxfp4x4_i8(uint32_t w16) noexcept {
#if defined(__CUDACC__)
  const uint32_t s = w16 & 0x7777u;
  const uint32_t p = __byte_perm(0x03020100u, 0x0c080604u, s);
  const uint32_t n = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, s);
  const uint32_t sb = ((w16 & 0x0008u) >> 3u) | ((w16 & 0x0080u) << 1u) |
                      ((w16 & 0x0800u) << 5u) | ((w16 & 0x8000u) << 9u);
  const uint32_t m = sb * 0xFFu;
  return (p & ~m) | (n & m);
#else
  const uint32_t sel = (w16 & 7u) | (((w16 >> 4u) & 7u) << 8u) |
                       (((w16 >> 8u) & 7u) << 16u) | (((w16 >> 12u) & 7u) << 24u);
  const uint32_t p = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, sel);
  const uint32_t n = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, sel);
  const uint32_t sb = ((w16 & 0x0008u) >> 3u) | ((w16 & 0x0080u) << 1u) |
                      ((w16 & 0x0800u) << 5u) | ((w16 & 0x8000u) << 9u);
  const uint32_t m = sb * 0xFFu;
  return (p & ~m) | (n & m);
#endif
}

__device__ __forceinline__ void muse_unpack_mxfp4x8_i8x2(
    uint32_t w, uint32_t& out0, uint32_t& out1) noexcept {
#if defined(__CUDACC__)
  out0 = muse_unpack_mxfp4x4_i8(w);
  out1 = muse_unpack_mxfp4x4_i8(w >> 16u);
#else
  const uint32_t ev = w & 0x0f0f0f0fu;
  const uint32_t od = (w >> 4u) & 0x0f0f0f0fu;
  const uint32_t n03 = __builtin_amdgcn_perm(od, ev, 0x05010400u);
  const uint32_t n47 = __builtin_amdgcn_perm(od, ev, 0x07030602u);

  const uint32_t sel0 = n03 & 0x07070707u;
  const uint32_t p0 = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, sel0);
  const uint32_t q0 = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, sel0);
  const uint32_t m0 = ((n03 >> 3u) & 0x01010101u) * 0xFFu;
  out0 = (p0 & ~m0) | (q0 & m0);

  const uint32_t sel1 = n47 & 0x07070707u;
  const uint32_t p1 = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, sel1);
  const uint32_t q1 = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, sel1);
  const uint32_t m1 = ((n47 >> 3u) & 0x01010101u) * 0xFFu;
  out1 = (p1 & ~m1) | (q1 & m1);
#endif
}

// TQ4 4-bit Gaussian Lloyd-Max index [0..15] -> signed int8_t in [-127..+127].
// Scale factor to recover unit-scale centroid: kTq4I8Scale = 2.7325896f / 127.0f.
inline constexpr float kMuseTq4I8Scale = 2.7325896f / 127.0f;

__device__ __forceinline__ void muse_unpack_tq4x8_i8x2(
    uint32_t w, uint32_t& out0, uint32_t& out1) noexcept {
#if defined(__CUDACC__)
  auto u4 = [](uint32_t w16) __attribute__((always_inline)) -> uint32_t {
    const uint32_t s = w16 & 0x7777u;
    const uint32_t n = __byte_perm(0xc6b5a081u, 0xfaeee1d4u, s);
    const uint32_t p = __byte_perm(0x2c1f1206u, 0x7f604b3au, s);
    const uint32_t sb = ((w16 & 0x0008u) >> 3u) | ((w16 & 0x0080u) << 1u) |
                        ((w16 & 0x0800u) << 5u) | ((w16 & 0x8000u) << 9u);
    const uint32_t m = sb * 0xFFu;
    return (n & ~m) | (p & m);
  };
  out0 = u4(w);
  out1 = u4(w >> 16u);
#else
  const uint32_t ev = w & 0x0f0f0f0fu;
  const uint32_t od = (w >> 4u) & 0x0f0f0f0fu;
  const uint32_t n03 = __builtin_amdgcn_perm(od, ev, 0x05010400u);
  const uint32_t n47 = __builtin_amdgcn_perm(od, ev, 0x07030602u);

  const uint32_t sel0 = n03 & 0x07070707u;
  const uint32_t qn0 = __builtin_amdgcn_perm(0xfaeee1d4u, 0xc6b5a081u, sel0);
  const uint32_t qp0 = __builtin_amdgcn_perm(0x7f604b3au, 0x2c1f1206u, sel0);
  const uint32_t m0 = ((n03 >> 3u) & 0x01010101u) * 0xFFu;
  out0 = (qn0 & ~m0) | (qp0 & m0);

  const uint32_t sel1 = n47 & 0x07070707u;
  const uint32_t qn1 = __builtin_amdgcn_perm(0xfaeee1d4u, 0xc6b5a081u, sel1);
  const uint32_t qp1 = __builtin_amdgcn_perm(0x7f604b3au, 0x2c1f1206u, sel1);
  const uint32_t m1 = ((n47 >> 3u) & 0x01010101u) * 0xFFu;
  out1 = (qn1 & ~m1) | (qp1 & m1);
#endif
}

#if defined(__CUDACC__)
__device__ __forceinline__ void muse_cuda_mma_m16n8k32_s32_s8(
    int32_t d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    const int32_t c[4]) noexcept {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

__device__ __forceinline__ void muse_cuda_mma_m16n8k32_s32_u8_s8(
    int32_t d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    const int32_t c[4]) noexcept {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

__device__ __forceinline__ void muse_cuda_mma_m16n8k64_s32_s4(
    int32_t d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    const int32_t c[4]) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  auto s4_e = [](uint32_t v) __attribute__((always_inline)) -> uint32_t {
    const uint32_t lo = v & 0x0F0F0F0Fu; return lo + ((lo & 0x08080808u) * 0x1Eu);
  };
  auto s4_o = [](uint32_t v) __attribute__((always_inline)) -> uint32_t {
    const uint32_t hi = (v >> 4u) & 0x0F0F0F0Fu;
    return hi + ((hi & 0x08080808u) * 0x1Eu);
  };
  muse_cuda_mma_m16n8k32_s32_s8(d, s4_e(a0), s4_e(a1), s4_e(a2), s4_e(a3), s4_e(b0), s4_e(b1), c);
  muse_cuda_mma_m16n8k32_s32_s8(d, s4_o(a0), s4_o(a1), s4_o(a2), s4_o(a3), s4_o(b0), s4_o(b1), d);
#else
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void muse_cuda_cp_async_ca_16b(
    void* smem_ptr, const void* gmem_ptr, int32_t src_bytes) noexcept {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void muse_cuda_cp_async_ca_4b(
    void* smem_ptr, const void* gmem_ptr, int32_t src_bytes) noexcept {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void muse_cuda_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) noexcept {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}
#endif

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
// Blackwell SM120a/SM121a native block-scaled MXFP4 / MXF8F4 PTX 8.7 helpers.
// Compile-verified with CUDA 12.8 ptxas -arch=sm_120a; SFA/SFB {bid, tid} lane mapping
// must be parity-checked on live Blackwell hardware before routing default traffic.
__device__ __forceinline__ uint16_t muse_cuda_cvt_f32x2_e4m3x2(float a, float b) noexcept {
  uint16_t out;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(b), "f"(a));
  return out;
}

__device__ __forceinline__ uint8_t muse_cuda_cvt_f32x2_e2m1x2(float a, float b) noexcept {
  uint16_t out;
  asm volatile(
      "{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, %1, %2; cvt.u16.u8 %0, tmp; }\n"
      : "=h"(out)
      : "f"(b), "f"(a));
  return static_cast<uint8_t>(out & 0xFFu);
}

__device__ __forceinline__ void muse_cuda_mma_m16n8k64_mxf4_ue8m0(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    const float c[4],
    uint32_t sfa, uint16_t bid_a, uint16_t tid_a,
    uint32_t sfb, uint16_t bid_b, uint16_t tid_b) noexcept {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
      "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
        "r"(sfa), "h"(bid_a), "h"(tid_a),
        "r"(sfb), "h"(bid_b), "h"(tid_b));
}

__device__ __forceinline__ void muse_cuda_mma_m16n8k32_mxf8f4_ue8m0(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    const float c[4],
    uint32_t sfa, uint16_t bid_a, uint16_t tid_a,
    uint32_t sfb, uint16_t bid_b, uint16_t tid_b) noexcept {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
      "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
        "r"(sfa), "h"(bid_a), "h"(tid_a),
        "r"(sfb), "h"(bid_b), "h"(tid_b));
}

// Blackwell SM120a/SM121a mbarrier, cp.async.bulk (descriptor-free TMA) and PDL helpers.
__device__ __forceinline__ void muse_cuda_mbarrier_init(
    uint64_t* mbar, uint32_t arrive_count) noexcept {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(arrive_count) : "memory");
}

__device__ __forceinline__ void muse_cuda_mbarrier_arrive_expect_tx(
    uint64_t* mbar, uint32_t tx_bytes) noexcept {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
      :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void muse_cuda_mbarrier_wait_parity(
    uint64_t* mbar, uint32_t phase) noexcept {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "LAB_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra LAB_WAIT_%=;\n"
      "}\n"
      :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void muse_cuda_cp_async_bulk_cta(
    void* smem_ptr, const void* gmem_ptr, uint32_t bytes, uint64_t* mbar) noexcept {
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const uint32_t m_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
      :: "r"(s_addr), "l"(gmem_ptr), "r"(bytes), "r"(m_addr) : "memory");
}

__device__ __forceinline__ void muse_cuda_pdl_launch_dependents() noexcept {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}
__device__ __forceinline__ void muse_cuda_pdl_wait() noexcept {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
}
#else
__device__ __forceinline__ void muse_cuda_pdl_launch_dependents() noexcept {}
__device__ __forceinline__ void muse_cuda_pdl_wait() noexcept {}
#endif
#endif

// Block-wide 256-thread (8-wave) RMS reciprocal using caller-supplied 8-float
// wave reduction scratch and a dedicated scalar broadcast slot. Sequential
// reductions in one kernel must pass distinct (s_wave, s_inv) slots so wave 0
// cannot overwrite the prior broadcast before slower waves read it.
__device__ __forceinline__ float muse_wg256_inv_rms(
    float wave_ss,
    float* s_wave,
    float* s_inv,
    int32_t tid,
    int32_t wave,
    int32_t lane,
    int32_t D,
    float eps) noexcept {
  wave_ss = muse_wave_sum(wave_ss);
  if (lane == 0) s_wave[wave] = wave_ss;
  __syncthreads();
  float tot = (tid < 8) ? s_wave[tid] : 0.0f;
  tot = muse_wave_sum(tot);
  if (tid == 0) *s_inv = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  return *s_inv;
}

// ---------------------------------------------------------------------------
// 1. Token Embedding Lookup + Weightless RMSNorm (MuseGlimmerTextNormedEmbedding)
// fmt: 0 = Q8_0 SOA (qs + f16 scales), 1 = BF16, 2 = F32.
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_embed_norm(
    const uint8_t* __restrict__ emb_w,
    const uint16_t* __restrict__ emb_sc,  // Q8_0 SOA scales when fmt==0, else null
    int32_t emb_sc_stride,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out_h,            // normed residual [M, D]
    float* __restrict__ out_raw,          // optional unnormed embedding [M, D] (nullable)
    int32_t M,
    int32_t D,
    int32_t fmt,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t tok = token_ids[m];
  const int32_t nblk = D >> 5;

  __shared__ float s_wave[8];
  float ss = 0.0f;
  float* dst_h = out_h + static_cast<size_t>(m) * D;
  float* dst_r = out_raw ? (out_raw + static_cast<size_t>(m) * D) : nullptr;

  for (int32_t c = tid; c < D; c += 256) {
    float val = 0.0f;
    if (fmt == 0) {
      const int32_t b = c >> 5;
      const int8_t q = reinterpret_cast<const int8_t*>(emb_w)[static_cast<size_t>(tok) * D + c];
      const float d = dev_f16_to_f32(emb_sc[static_cast<size_t>(tok) * emb_sc_stride + b]);
      val = d * static_cast<float>(q);
    } else if (fmt == 1) {
      const uint16_t* row = reinterpret_cast<const uint16_t*>(emb_w) + static_cast<size_t>(tok) * D;
      val = dev_bf16_to_f32(row[c]);
    } else {
      const float* row = reinterpret_cast<const float*>(emb_w) + static_cast<size_t>(tok) * D;
      val = row[c];
    }
    dst_h[c] = val;
    if (dst_r) dst_r[c] = val;
    ss = fmaf(val, val, ss);
  }
  ss = muse_wave_sum(ss);
  if (lane == 0) s_wave[wave] = ss;
  __syncthreads();
  float tot = 0.0f;
  if (tid < 8) tot = s_wave[tid];
  tot = muse_wave_sum(tot);
  if (tid == 0) s_wave[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = s_wave[0];
  for (int32_t c = tid; c < D; c += 256) {
    dst_h[c] *= inv;
  }
}

// ---------------------------------------------------------------------------
// 2. Centered RMSNorm: y = rms_norm(x, eps) * (1.0f + w) -> f32 + f16 + bf16 (+ optional Q8_1).
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void muse_centered_rmsnorm_impl(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    int32_t M,
    int32_t D,
    float eps) noexcept {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ float s_wave[8];
  const float* xm = x + static_cast<size_t>(m) * D;
  float ss = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = xm[c];
    ss = fmaf(v, v, ss);
  }
  ss = muse_wave_sum(ss);
  if (lane == 0) s_wave[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_wave[tid] : 0.0f;
  tot = muse_wave_sum(tot);
  if (tid == 0) s_wave[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = s_wave[0];

  float* ym = out_f32 ? (out_f32 + static_cast<size_t>(m) * D) : nullptr;
  uint16_t* yf = out_f16 ? (out_f16 + static_cast<size_t>(m) * D) : nullptr;
  uint16_t* yb = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * D) : nullptr;
  const int32_t nblk = D >> 5;
  int8_t* qsm = out_qs ? (out_qs + static_cast<size_t>(m) * D) : nullptr;
  float* qdm = out_qd ? (out_qd + static_cast<size_t>(m) * nblk) : nullptr;
  for (int32_t c = tid; c < D; c += 256) {
    const float y = xm[c] * inv * (1.0f + w[c]);
    if (ym) ym[c] = y;
    if (yf) yf[c] = dev_f32_to_f16(y);
    if (yb) yb[c] = dev_f32_to_bf16_rn(y);
    if (qsm && qdm) {
      const int32_t b = c >> 5;
      muse_quant_q8_block32(y, lane, qsm + b * 32, qdm + b);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) k_muse_centered_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t M,
    int32_t D,
    float eps) {
  muse_centered_rmsnorm_impl(x, w, out_f32, out_f16, out_bf16, nullptr, nullptr, M, D, eps);
}

extern "C" __global__ void __launch_bounds__(256) k_muse_centered_rmsnorm_q8(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    int32_t M,
    int32_t D,
    float eps) {
  muse_centered_rmsnorm_impl(x, w, out_f32, out_f16, out_bf16, out_qs, out_qd, M, D, eps);
}

// ---------------------------------------------------------------------------
// 2B. Standalone Block-32 Q8_1 Quantizer: x[M, K] F32 -> out_qs[M, K] + out_qd[M, K/32].
// Grid: ((K / 32 + 7) / 8, M, 1), Block: 256 (8 wave32s, 1 wave per block-32).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_quant_x_q8_1(
    const float* __restrict__ x,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    int32_t M,
    int32_t K) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t nblk = K >> 5;
  const int32_t b = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || b >= nblk) return;

  const size_t base = static_cast<size_t>(m) * K + static_cast<size_t>(b) * 32u;
  const float val = x[base + lane];
  muse_quant_q8_block32(val, lane, out_qs + base, out_qd + static_cast<size_t>(m) * nblk + b);
}

// Shared Wave32 helper: quantize 128 floats (4 floats/lane -> 4 contiguous Q8_1 blocks of 32 floats)
// using 8-lane sub-warp butterfly max (ZERO LDS, ZERO barriers, bit-exact to k_muse_quant_x_q8_1).
__device__ __forceinline__ void muse_quant_q8_block32_x4_wave32(
    float4 v,
    int32_t lane,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    int32_t r_abs,
    int32_t qh,
    int32_t qdim) noexcept {
  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#if defined(__CUDACC__)
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 8));
#else
  amax = fmaxf(amax, __shfl_xor(amax, 4, 8));
  amax = fmaxf(amax, __shfl_xor(amax, 2, 8));
  amax = fmaxf(amax, __shfl_xor(amax, 1, 8));
#endif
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
  const size_t qs_off = static_cast<size_t>(r_abs) * static_cast<size_t>(qdim) +
                        static_cast<size_t>(qh) * 128u + static_cast<size_t>(lane << 2);
  *reinterpret_cast<uint32_t*>(out_qs + qs_off) = pk;
  if ((lane & 7) == 0) {
    const size_t qd_off = static_cast<size_t>(r_abs) * static_cast<size_t>(qdim >> 5) +
                          static_cast<size_t>(qh << 2) + static_cast<size_t>(lane >> 3);
    out_qd[qd_off] = d;
  }
}

// ---------------------------------------------------------------------------
// 3. Fused Post-Centered-RMSNorm + Residual Add + Optional Next Pre-Centered-RMSNorm.
// res[m, c] += rms_norm(delta[m], post_eps) * (1 + post_w[c])
// If pre_w != null:
//   next_out = rms_norm(res[m], pre_eps) * (1 + pre_w[c])  (when pre_centered != 0)
//   OR rms_norm(res[m], pre_eps) * pre_w[c]                (when pre_centered == 0, final norm!)
// Optional tap_dst != null: saves updated res[m] into tap_dst[m] (for DFlash-2 layer taps!).
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_post_res_pre_norm(
    float* __restrict__ res,
    const float* __restrict__ delta,
    const float* __restrict__ post_w,
    const float* __restrict__ pre_w,       // nullable
    float* __restrict__ out_f32,           // nullable
    uint16_t* __restrict__ out_f16,        // nullable
    uint16_t* __restrict__ out_bf16,       // nullable
    int8_t* __restrict__ out_qs,           // nullable (Q8_1 for final lm_head)
    float* __restrict__ out_qd,            // nullable
    float* __restrict__ tap_dst,           // nullable (optional DFlash-2 tap copy F32)
    uint16_t* __restrict__ tap_f16_dst,    // nullable (optional DFlash-2 tap copy FP16)
    int32_t tap_stride,                    // stride in elements between tokens in tap_dst (e.g. 5*D)
    int32_t M,
    int32_t D,
    float post_eps,
    float pre_eps,
    int32_t pre_centered) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  // Separate slots for post-norm and pre-norm avoid an intra-WG LDS WAR race
  // between reading inv1 and wave 0 writing ss2 with no barrier in between.
  __shared__ float s_wave1[8];
  __shared__ float s_inv1;
  __shared__ float s_wave2[8];
  __shared__ float s_inv2;
  float* rm = res + static_cast<size_t>(m) * D;
  const float* dm = delta + static_cast<size_t>(m) * D;

  float ss1 = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float d = dm[c];
    ss1 = fmaf(d, d, ss1);
  }
  const float inv1 = muse_wg256_inv_rms(ss1, s_wave1, &s_inv1, tid, wave, lane, D, post_eps);

  float* tapm = tap_dst ? (tap_dst + static_cast<size_t>(m) * tap_stride) : nullptr;
  uint16_t* tap16m = tap_f16_dst ? (tap_f16_dst + static_cast<size_t>(m) * tap_stride) : nullptr;
  float ss2 = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float h = rm[c] + dm[c] * inv1 * (1.0f + post_w[c]);
    rm[c] = h;
    if (tapm) tapm[c] = h;
    if (tap16m) tap16m[c] = dev_f32_to_f16(h);
    ss2 = fmaf(h, h, ss2);
  }
  if (!pre_w) return;

  const float inv2 = muse_wg256_inv_rms(ss2, s_wave2, &s_inv2, tid, wave, lane, D, pre_eps);

  float* ym = out_f32 ? (out_f32 + static_cast<size_t>(m) * D) : nullptr;
  uint16_t* yf = out_f16 ? (out_f16 + static_cast<size_t>(m) * D) : nullptr;
  uint16_t* yb = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * D) : nullptr;
  const int32_t nblk = D >> 5;
  int8_t* qsm = out_qs ? (out_qs + static_cast<size_t>(m) * D) : nullptr;
  float* qdm = out_qd ? (out_qd + static_cast<size_t>(m) * nblk) : nullptr;

  for (int32_t c = tid; c < D; c += 256) {
    const float wv = pre_centered ? (1.0f + pre_w[c]) : pre_w[c];
    const float y = rm[c] * inv2 * wv;
    if (ym) ym[c] = y;
    if (yf) yf[c] = dev_f32_to_f16(y);
    if (yb) yb[c] = dev_f32_to_bf16_rn(y);
    if (qsm && qdm) {
      const int32_t b = c >> 5;
      muse_quant_q8_block32(y, lane, qsm + b * 32, qdm + b);
    }
  }
}

// ---------------------------------------------------------------------------
// 4. 1-Cycle v_perm_b32 OCP MXFP4 GEMV (M = 1, 1 row/wave = 4 rows/WG, 512B coalesced bursts).
// Hits ~201 GB/s (93% of Strix Halo LPDDR5X peak) with 0 spills!
// Grid: ((N + 3) / 4, 1, 1), Block: 128.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_muse_mxfp4_gemv_m1(
    const uint8_t* __restrict__ w_qs,   // [N, K/2] packed MXFP4 nibbles
    const uint8_t* __restrict__ w_sc,   // [N, sc_stride] E8M0 scales
    int32_t sc_stride,
    const uint16_t* __restrict__ x_f16, // [K] FP16 activations
    float* __restrict__ y,              // [N] F32 output
    int32_t N,
    int32_t K,
    int32_t add_res) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (row >= N) return;

  const int32_t nblk = K >> 5;
  const uint4* wrow = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(row) * nblk * 16u);
  const uint8_t* srow = w_sc + static_cast<size_t>(row) * sc_stride;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_f16);

  float acc = 0.0f;
#pragma unroll 1
  for (int32_t b = lane; b < nblk; b += 32) {
    const uint4 wq = wrow[b];
    const float hs = dev_mxfp4_half_scale(srow[b]);
    const uint4 xa = x4[b * 4 + 0];
    const uint4 xb = x4[b * 4 + 1];
    const uint4 xc = x4[b * 4 + 2];
    const uint4 xd = x4[b * 4 + 3];
    fp16_vec2_t xp[4];
    float bs = 0.0f;
    __builtin_memcpy(xp, &xa, 16); bs += muse_dot_mxfp4x8_fdot2(wq.x, xp);
    __builtin_memcpy(xp, &xb, 16); bs += muse_dot_mxfp4x8_fdot2(wq.y, xp);
    __builtin_memcpy(xp, &xc, 16); bs += muse_dot_mxfp4x8_fdot2(wq.z, xp);
    __builtin_memcpy(xp, &xd, 16); bs += muse_dot_mxfp4x8_fdot2(wq.w, xp);
    acc = fmaf(hs, bs, acc);
  }
  acc = muse_wave_sum(acc);
  if (lane == 0) {
    y[row] = add_res ? (y[row] + acc) : acc;
  }
}

// ---------------------------------------------------------------------------
// 4B. 100%-Coalesced 512-Byte-Burst OCP MXFP4 Multi-Row GEMV (M = 2..16)!
// Reads each weight row ONCE in full 512-byte coalesced bursts (identical DRAM speed to M=1!),
// unpacks MXFP4 -> FP16 ONCE per block, and dots against up to 8 tokens/tile via v_dot2_f32_f16!
// Designed for continuous multi-slot batching (B=2..16) AND DFlash-2 block_size=16 verify!
// Grid: ((N + 3) / 4, (M + 7) / 8, 1), Block: 128.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_muse_mxfp4_wmma16(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const uint16_t* __restrict__ x_f16,  // [M, K] FP16 activations
    float* __restrict__ y,               // [M, N] F32 output
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t m_cnt = min(8, M - m_base);
  if (row >= N || m_cnt <= 0) return;

  const int32_t nblk = K >> 5;
  const uint4* wrow = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(row) * nblk * 16u);
  const uint8_t* srow = w_sc + static_cast<size_t>(row) * sc_stride;
  const uint4* x_base = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(m_base) * K);
  const size_t x_stride4 = static_cast<size_t>(K) >> 3;  // uint4s per row (8 FP16 per uint4)

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
  for (int32_t b = lane; b < nblk; b += 32) {
    const uint4 wq = wrow[b];
    const float hs = dev_mxfp4_half_scale(srow[b]);
    // Unpack 32 MXFP4 weights ONCE into 16 fp16_vec2 registers!
    fp16_vec2_t wv[16];
    auto unpack8 = [](uint32_t b4, fp16_vec2_t* dst) __attribute__((always_inline)) {
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const uint32_t bits = muse_mxfp4_byte_to_fp16x2((b4 >> (i * 8)) & 0xFFu);
        __builtin_memcpy(&dst[i], &bits, 4);
      }
    };
    unpack8(wq.x, &wv[0]);
    unpack8(wq.y, &wv[4]);
    unpack8(wq.z, &wv[8]);
    unpack8(wq.w, &wv[12]);

    for (int32_t m = 0; m < m_cnt; ++m) {
      const uint4* xm = x_base + static_cast<size_t>(m) * x_stride4 + static_cast<size_t>(b) * 4u;
      const uint4 xa = xm[0], xb = xm[1], xc = xm[2], xd = xm[3];
      fp16_vec2_t xp[4];
      float bs = 0.0f;
      __builtin_memcpy(xp, &xa, 16);
      bs = __builtin_amdgcn_fdot2(wv[0], xp[0], bs, false);
      bs = __builtin_amdgcn_fdot2(wv[1], xp[1], bs, false);
      bs = __builtin_amdgcn_fdot2(wv[2], xp[2], bs, false);
      bs = __builtin_amdgcn_fdot2(wv[3], xp[3], bs, false);
      __builtin_memcpy(xp, &xb, 16);
      bs = __builtin_amdgcn_fdot2(wv[4], xp[0], bs, false);
      bs = __builtin_amdgcn_fdot2(wv[5], xp[1], bs, false);
      bs = __builtin_amdgcn_fdot2(wv[6], xp[2], bs, false);
      bs = __builtin_amdgcn_fdot2(wv[7], xp[3], bs, false);
      __builtin_memcpy(xp, &xc, 16);
      bs = __builtin_amdgcn_fdot2(wv[8], xp[0], bs, false);
      bs = __builtin_amdgcn_fdot2(wv[9], xp[1], bs, false);
      bs = __builtin_amdgcn_fdot2(wv[10], xp[2], bs, false);
      bs = __builtin_amdgcn_fdot2(wv[11], xp[3], bs, false);
      __builtin_memcpy(xp, &xd, 16);
      bs = __builtin_amdgcn_fdot2(wv[12], xp[0], bs, false);
      bs = __builtin_amdgcn_fdot2(wv[13], xp[1], bs, false);
      bs = __builtin_amdgcn_fdot2(wv[14], xp[2], bs, false);
      bs = __builtin_amdgcn_fdot2(wv[15], xp[3], bs, false);
      acc[m] = fmaf(hs, bs, acc[m]);
    }
  }
  for (int32_t m = 0; m < m_cnt; ++m) {
    const float sum = muse_wave_sum(acc[m]);
    if (lane == 0) {
      float& dst = y[static_cast<size_t>(m_base + m) * N + row];
      dst = add_res ? (dst + sum) : sum;
    }
  }
}

// ---------------------------------------------------------------------------
// 4C. Coalesced 64-Row Hardware FP16 WMMA16 OCP MXFP4 GEMM (M = 5..16)!
// N_tile = 64 (4 waves x 16 N-rows/wave = 1 tile/wave, 8.6 KiB LDS -> high occupancy +
// 100% CU saturation on o_proj/mlp_down, full 64B coalescing, 8-channel b0_stagger).
#if !defined(__CUDACC__)
__device__ __forceinline__ uint4 muse_unpack_mxfp4x8_fp16_u4(uint32_t w) noexcept {
  return make_uint4(
      muse_mxfp4_pair_to_fp16x2(w & 0xFu, (w >> 4u) & 0xFu),
      muse_mxfp4_pair_to_fp16x2((w >> 8u) & 0xFu, (w >> 12u) & 0xFu),
      muse_mxfp4_pair_to_fp16x2((w >> 16u) & 0xFu, (w >> 20u) & 0xFu),
      muse_mxfp4_pair_to_fp16x2((w >> 24u) & 0xFu, (w >> 28u) & 0xFu));
}
#endif

// Grid: ((N + 63) / 64, 1, 1), Block: 128.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 3) k_muse_mxfp4_wmma16_hw(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const uint16_t* __restrict__ x_f16,  // [M, K] FP16 activations (M <= 16)
    float* __restrict__ y,               // [M, N] F32 output
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 64;
  if (wg_n >= N || M <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;

#if defined(__CUDACC__)
  const int32_t wave = tid >> 5;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  __shared__ uint16_t sX[16][136];
  __shared__ uint32_t sW[64][17];
  __shared__ uint8_t sSc[64][4];

  const int32_t nblk = K >> 5;
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  const int32_t wr0 = tid >> 2;
  const int32_t wb = tid & 3;
  const uint4* wp[2];
  const uint8_t* sp[2];
#pragma unroll
  for (int32_t p = 0; p < 2; ++p) {
    const int32_t gr = wg_n + p * 32 + wr0;
    wp[p] = (gr < N) ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(gr) * nblk * 16u) : nullptr;
    sp[p] = (gr < N) ? (w_sc + static_cast<size_t>(gr) * sc_stride) : nullptr;
  }

  auto prefetch_w = [&](int32_t b0, uint4 q[2], uint8_t sc[2]) {
    const int32_t bi = b0 + wb;
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      if (bi < nblk && wp[p]) {
        q[p] = wp[p][bi];
        sc[p] = sp[p][bi];
      } else {
        q[p] = make_uint4(0u, 0u, 0u, 0u);
        sc[p] = 0u;
      }
    }
  };

  uint4 pf_q[2];
  uint8_t pf_s[2];
  if (nblk > 0) prefetch_w(0, pf_q, pf_s);

  const int32_t x_col_grp = tid & 15;
  const int32_t x_row_off = tid >> 4;
  const uint32_t sft = static_cast<uint32_t>(tid4 * 8);

  for (int32_t b0 = 0; b0 < nblk; b0 += 4) {
    const int32_t blk_cnt = min(4, nblk - b0);
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t r = p * 32 + wr0;
      const int32_t wc = wb * 4;
      sW[r][wc + 0] = pf_q[p].x;
      sW[r][wc + 1] = pf_q[p].y;
      sW[r][wc + 2] = pf_q[p].z;
      sW[r][wc + 3] = pf_q[p].w;
      sSc[r][wb] = pf_s[p];
    }

    const int32_t k_off = b0 * 32 + x_col_grp * 8;
    const bool k_valid = (k_off < K);
#pragma unroll
    for (int32_t r0 = 0; r0 < 16; r0 += 8) {
      const int32_t mr = r0 + x_row_off;
      uint4 xv = (mr < M && k_valid)
          ? *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(mr) * K + k_off)
          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sX[mr][x_col_grp * 8]) = xv;
    }
    __syncthreads();

    if (b0 + 4 < nblk) prefetch_w(b0 + 4, pf_q, pf_s);

#pragma unroll
    for (int32_t sb = 0; sb < 4; ++sb) {
      if (sb >= blk_cnt) break;
      uint32_t a0_lo, a1_lo, a2_lo, a3_lo;
      uint32_t a0_hi, a1_hi, a2_hi, a3_hi;
      muse_cuda_load_a_m16k16(&sX[0][sb * 32], 136, gid, tid4, a0_lo, a1_lo, a2_lo, a3_lo);
      muse_cuda_load_a_m16k16(&sX[0][sb * 32 + 16], 136, gid, tid4, a0_hi, a1_hi, a2_hi, a3_hi);

#pragma unroll
      for (int32_t t = 0; t < 2; ++t) {
        const int32_t n_base = wave * 16 + t * 8;
        const int32_t lr = n_base + gid;
        const uint32_t* wptr = &sW[lr][sb * 4];
        const float hs0 = dev_mxfp4_half_scale(sSc[n_base + tid4 * 2 + 0][sb]);
        const float hs1 = dev_mxfp4_half_scale(sSc[n_base + tid4 * 2 + 1][sb]);
        const uint32_t b0_lo = muse_mxfp4_byte_to_fp16x2((wptr[0] >> sft) & 0xFFu);
        const uint32_t b1_lo = muse_mxfp4_byte_to_fp16x2((wptr[1] >> sft) & 0xFFu);
        const uint32_t b0_hi = muse_mxfp4_byte_to_fp16x2((wptr[2] >> sft) & 0xFFu);
        const uint32_t b1_hi = muse_mxfp4_byte_to_fp16x2((wptr[3] >> sft) & 0xFFu);
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        muse_cuda_mma_m16n8k16_f32_f16(d, a0_lo, a1_lo, a2_lo, a3_lo, b0_lo, b1_lo, d);
        muse_cuda_mma_m16n8k16_f32_f16(d, a0_hi, a1_hi, a2_hi, a3_hi, b0_hi, b1_hi, d);
        acc[t][0] = fmaf(hs0, d[0], acc[t][0]);
        acc[t][1] = fmaf(hs1, d[1], acc[t][1]);
        acc[t][2] = fmaf(hs0, d[2], acc[t][2]);
        acc[t][3] = fmaf(hs1, d[3], acc[t][3]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int32_t t = 0; t < 2; ++t) {
    muse_cuda_store_m16n8(y, M, N, 0, wg_n + wave * 16 + t * 8, gid, tid4, acc[t], add_res);
  }
#else
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 7;
  const int32_t wn = wave * 16;

  // XOR-swizzled pre-unpacked uint4 LDS (21 KiB -> 3 WGs/CU, 0 bank conflicts, 0 inner unpack!).
  __shared__ uint4 sX[16][16];
  __shared__ uint4 sW[64][16];
  __shared__ float sBd[64][4];

  const int32_t nblk = K >> 5;
  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int32_t wr0 = tid >> 2;
  const int32_t wb = tid & 3;
  const uint4* wp[2];
  const uint8_t* sp[2];
#pragma unroll
  for (int32_t p = 0; p < 2; ++p) {
    const int32_t gr = wg_n + p * 32 + wr0;
    wp[p] = (gr < N) ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(gr) * nblk * 16u) : nullptr;
    sp[p] = (gr < N) ? (w_sc + static_cast<size_t>(gr) * sc_stride) : nullptr;
  }

  const int32_t x_col = tid & 15;
  const int32_t x_row = tid >> 4;
  auto prefetch_wx = [&](int32_t b0, uint4 q[2], uint8_t sc[2],
                         uint4& xv0, uint4& xv1) __attribute__((always_inline)) {
    const int32_t bi = b0 + wb;
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      if (bi < nblk && wp[p]) {
        q[p] = wp[p][bi];
        sc[p] = sp[p][bi];
      } else {
        q[p] = make_uint4(0u, 0u, 0u, 0u);
        sc[p] = 0u;
      }
    }
    const int32_t k_off = b0 * 32 + x_col * 8;
    const bool k_valid = (k_off < K);
    xv0 = (x_row < M && k_valid)
        ? *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(x_row) * K + k_off)
        : make_uint4(0u, 0u, 0u, 0u);
    xv1 = (x_row + 8 < M && k_valid)
        ? *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(x_row + 8) * K + k_off)
        : make_uint4(0u, 0u, 0u, 0u);
  };

  const int32_t b0_stagger = muse_wmma_b0_stagger(nblk, static_cast<int32_t>(blockIdx.x));

  uint4 pf_q[2], pf_x0, pf_x1;
  uint8_t pf_s[2];
  if (nblk > 0) prefetch_wx(b0_stagger, pf_q, pf_s, pf_x0, pf_x1);

  auto run_tile = [&](int32_t b0, int32_t next_b0, bool do_pf) __attribute__((always_inline)) {
    const int32_t blk_cnt = min(4, nblk - b0);
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t r = p * 32 + wr0;
      const int32_t sw_r = r & 7;
      sW[r][(wb * 4 + 0) ^ sw_r] = muse_unpack_mxfp4x8_fp16_u4(pf_q[p].x);
      sW[r][(wb * 4 + 1) ^ sw_r] = muse_unpack_mxfp4x8_fp16_u4(pf_q[p].y);
      sW[r][(wb * 4 + 2) ^ sw_r] = muse_unpack_mxfp4x8_fp16_u4(pf_q[p].z);
      sW[r][(wb * 4 + 3) ^ sw_r] = muse_unpack_mxfp4x8_fp16_u4(pf_q[p].w);
      sBd[r][wb] = dev_mxfp4_half_scale(pf_s[p]);
    }
    sX[x_row][x_col ^ (x_row & 7)] = pf_x0;
    sX[x_row + 8][x_col ^ (x_row & 7)] = pf_x1;
    __syncthreads();

    if (do_pf) prefetch_wx(next_b0, pf_q, pf_s, pf_x0, pf_x1);

#pragma unroll 1
    for (int32_t sb = 0; sb < blk_cnt; ++sb) {
      uint4 ax[4], bx[4];
      ax[0] = sX[l16][(sb * 4 + 0) ^ sw_l];
      ax[1] = sX[l16][(sb * 4 + 1) ^ sw_l];
      bx[0] = sW[wn + l16][(sb * 4 + 0) ^ sw_l];
      bx[1] = sW[wn + l16][(sb * 4 + 1) ^ sw_l];
      ax[2] = sX[l16][(sb * 4 + 2) ^ sw_l];
      ax[3] = sX[l16][(sb * 4 + 3) ^ sw_l];
      bx[2] = sW[wn + l16][(sb * 4 + 2) ^ sw_l];
      bx[3] = sW[wn + l16][(sb * 4 + 3) ^ sw_l];
      fp16_vec16_t a_lo, b_lo, a_hi, b_hi;
      __builtin_memcpy(&a_lo, &ax[0], 32);
      __builtin_memcpy(&b_lo, &bx[0], 32);
      __builtin_memcpy(&a_hi, &ax[2], 32);
      __builtin_memcpy(&b_hi, &bx[2], 32);
      f32_vec8_t z0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      z0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a_lo, b_lo, z0);
      z0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a_hi, b_hi, z0);
      const float hs0 = sBd[wn + l16][sb];
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        acc0[k] = fmaf(hs0, z0[k], acc0[k]);
      }
    }
    __syncthreads();
  };

  for (int32_t b0 = b0_stagger; b0 < nblk; b0 += 4) {
    const bool has_next = (b0 + 4 < nblk) || (b0_stagger > 0);
    const int32_t nb = (b0 + 4 < nblk) ? (b0 + 4) : 0;
    run_tile(b0, nb, has_next);
  }
  for (int32_t b0 = 0; b0 < b0_stagger; b0 += 4) {
    run_tile(b0, b0 + 4, (b0 + 4) < b0_stagger);
  }

  const int32_t out_n0 = wg_n + wn + l16;
  if (out_n0 < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t m_idx = kps::keel::gpu_compat::wmma_row_off(lhi, k);
      if (m_idx < M) {
        float& dst = y[static_cast<size_t>(m_idx) * N + out_n0];
        dst = add_res ? (dst + acc0[k]) : acc0[k];
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 4D. Coalesced 64-Row Hardware FP16 WMMA16 Q8_0 SOA GEMM (M = 2..16, lm_head!).
// Eliminates wmma64's 75% wasted M-tiles and 32B uncoalesced loads on [202048, 6656]
// lm_head in both DFlash-2 draft (M=15) and verify (M=16) + batched decode (B=2..16)!
//   - 4 threads/row x 16B = FULL 64B cache-line coalesced int8 DRAM loads (2 blocks = 64 K)
//   - AQL: 10.5 KiB XOR-swizzled pre-unpacked LDS -> 4+ WGs/CU (0 inner unpack, 144+ GB/s)
// Grid: ((N + 63) / 64, 1, 1), Block: 128.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 4) k_muse_q8_0_wmma16(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const uint16_t* __restrict__ x_f16,  // [M, K] FP16 activations (M <= 16)
    float* __restrict__ y,               // [M, N] F32 output
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 64;
  if (wg_n >= N || M <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;

#if defined(__CUDACC__)
  const int32_t wave = tid >> 5;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  __shared__ uint16_t sX[16][72];
  __shared__ uint32_t sW[64][17];
  __shared__ uint16_t sD[64][2];

  const int32_t nblk = K >> 5;
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  const int32_t wr0 = tid >> 2;
  const int32_t wb = tid & 3;
  const uint4* wp[2];
  const uint16_t* dp[2];
#pragma unroll
  for (int32_t p = 0; p < 2; ++p) {
    const int32_t gr = wg_n + p * 32 + wr0;
    wp[p] = (gr < N) ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(gr) * K) : nullptr;
    dp[p] = (gr < N) ? (w_d + static_cast<size_t>(gr) * d_stride) : nullptr;
  }

  const int32_t q4_lim = nblk * 2;
  auto prefetch_q8 = [&](int32_t b0, uint4 q[2], uint16_t ds[2]) {
    const int32_t q4_idx = b0 * 2 + wb;
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      q[p] = (q4_idx < q4_lim && wp[p]) ? wp[p][q4_idx] : make_uint4(0u, 0u, 0u, 0u);
      ds[p] = (wb < 2 && b0 + wb < nblk && dp[p]) ? dp[p][b0 + wb] : 0u;
    }
  };
  uint4 pf_q[2];
  uint16_t pf_d[2];
  if (nblk > 0) prefetch_q8(0, pf_q, pf_d);

  const int32_t xr = tid >> 3;
  const int32_t xc = tid & 7;
  const int32_t wi_lo = tid4 >> 1;
  const uint32_t hsh = static_cast<uint32_t>((tid4 & 1) * 16);

  for (int32_t b0 = 0; b0 < nblk; b0 += 2) {
    const int32_t blk_cnt = min(2, nblk - b0);
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t r = p * 32 + wr0;
      const int32_t wc = wb * 4;
      sW[r][wc + 0] = pf_q[p].x;
      sW[r][wc + 1] = pf_q[p].y;
      sW[r][wc + 2] = pf_q[p].z;
      sW[r][wc + 3] = pf_q[p].w;
      if (wb < 2) sD[r][wb] = pf_d[p];
    }

    const int32_t k_off = b0 * 32 + xc * 8;
    const uint4 xv = (xr < M && k_off < K)
        ? *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(xr) * K + k_off)
        : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sX[xr][xc * 8]) = xv;
    __syncthreads();

    if (b0 + 2 < nblk) prefetch_q8(b0 + 2, pf_q, pf_d);

#pragma unroll
    for (int32_t sb = 0; sb < 2; ++sb) {
      if (sb >= blk_cnt) break;
      uint32_t a0_lo, a1_lo, a2_lo, a3_lo;
      uint32_t a0_hi, a1_hi, a2_hi, a3_hi;
      muse_cuda_load_a_m16k16(&sX[0][sb * 32], 72, gid, tid4, a0_lo, a1_lo, a2_lo, a3_lo);
      muse_cuda_load_a_m16k16(&sX[0][sb * 32 + 16], 72, gid, tid4, a0_hi, a1_hi, a2_hi, a3_hi);

#pragma unroll
      for (int32_t t = 0; t < 2; ++t) {
        const int32_t n_base = wave * 16 + t * 8;
        const int32_t lr = n_base + gid;
        const uint32_t* wptr = &sW[lr][sb * 8];
        const float d_sc0 = dev_f16_to_f32(sD[n_base + tid4 * 2 + 0][sb]);
        const float d_sc1 = dev_f16_to_f32(sD[n_base + tid4 * 2 + 1][sb]);
        const uint32_t b0_lo = muse_cuda_i8x2_to_fp16x2(wptr[wi_lo + 0] >> hsh);
        const uint32_t b1_lo = muse_cuda_i8x2_to_fp16x2(wptr[wi_lo + 2] >> hsh);
        const uint32_t b0_hi = muse_cuda_i8x2_to_fp16x2(wptr[wi_lo + 4] >> hsh);
        const uint32_t b1_hi = muse_cuda_i8x2_to_fp16x2(wptr[wi_lo + 6] >> hsh);
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        muse_cuda_mma_m16n8k16_f32_f16(d, a0_lo, a1_lo, a2_lo, a3_lo, b0_lo, b1_lo, d);
        muse_cuda_mma_m16n8k16_f32_f16(d, a0_hi, a1_hi, a2_hi, a3_hi, b0_hi, b1_hi, d);
        acc[t][0] = fmaf(d_sc0, d[0], acc[t][0]);
        acc[t][1] = fmaf(d_sc1, d[1], acc[t][1]);
        acc[t][2] = fmaf(d_sc0, d[2], acc[t][2]);
        acc[t][3] = fmaf(d_sc1, d[3], acc[t][3]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int32_t t = 0; t < 2; ++t) {
    muse_cuda_store_m16n8(y, M, N, 0, wg_n + wave * 16 + t * 8, gid, tid4, acc[t], add_res);
  }
#else
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 7;
  const int32_t wn = wave * 16;

  __shared__ uint4 sX[16][8];
  __shared__ uint4 sW[64][8];
  __shared__ float sD[64][2];

  const int32_t nblk = K >> 5;
  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int32_t wr0 = tid >> 2;
  const int32_t wb = tid & 3;
  const uint4* wp[2];
  const uint16_t* dp[2];
#pragma unroll
  for (int32_t p = 0; p < 2; ++p) {
    const int32_t gr = wg_n + p * 32 + wr0;
    wp[p] = (gr < N) ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(gr) * K) : nullptr;
    dp[p] = (gr < N) ? (w_d + static_cast<size_t>(gr) * d_stride) : nullptr;
  }

  const int32_t q4_lim = nblk * 2;
  const int32_t xr = tid >> 3;
  const int32_t xc = tid & 7;
  auto prefetch_q8 = [&](int32_t b0, uint4 q[2], uint16_t ds[2], uint4& xv) __attribute__((always_inline)) {
    const int32_t q4_idx = b0 * 2 + wb;
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      q[p] = (q4_idx < q4_lim && wp[p]) ? wp[p][q4_idx] : make_uint4(0u, 0u, 0u, 0u);
      ds[p] = (wb < 2 && b0 + wb < nblk && dp[p]) ? dp[p][b0 + wb] : 0u;
    }
    const int32_t k_off = b0 * 32 + xc * 8;
    xv = (xr < M && k_off < K)
        ? *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(xr) * K + k_off)
        : make_uint4(0u, 0u, 0u, 0u);
  };

  const int32_t b0_stagger = muse_wmma_b0_stagger(nblk, static_cast<int32_t>(blockIdx.x));

  uint4 pf_q[2], pf_x;
  uint16_t pf_d[2];
  if (nblk > 0) prefetch_q8(b0_stagger, pf_q, pf_d, pf_x);

  auto run_tile = [&](int32_t b0, int32_t next_b0, bool do_pf) __attribute__((always_inline)) {
    const int32_t blk_cnt = min(2, nblk - b0);
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t r = p * 32 + wr0;
      const int32_t sw_r = r & 7;
      fp16_vec16_t b_h;
      const int8_t* ptr = reinterpret_cast<const int8_t*>(&pf_q[p]);
#pragma unroll
      for (int32_t i = 0; i < 16; ++i) b_h[i] = static_cast<fp16_t>(ptr[i]);
      uint4 u[2];
      __builtin_memcpy(u, &b_h, 32);
      sW[r][(wb * 2 + 0) ^ sw_r] = u[0];
      sW[r][(wb * 2 + 1) ^ sw_r] = u[1];
      if (wb < 2) sD[r][wb] = dev_f16_to_f32(pf_d[p]);
    }
    sX[xr][xc ^ (xr & 7)] = pf_x;
    __syncthreads();

    if (do_pf) prefetch_q8(next_b0, pf_q, pf_d, pf_x);

#pragma unroll 1
    for (int32_t sb = 0; sb < blk_cnt; ++sb) {
      uint4 ax[4] = {
        sX[l16][(sb * 4 + 0) ^ sw_l], sX[l16][(sb * 4 + 1) ^ sw_l],
        sX[l16][(sb * 4 + 2) ^ sw_l], sX[l16][(sb * 4 + 3) ^ sw_l]
      };
      uint4 bx[4] = {
        sW[wn + l16][(sb * 4 + 0) ^ sw_l], sW[wn + l16][(sb * 4 + 1) ^ sw_l],
        sW[wn + l16][(sb * 4 + 2) ^ sw_l], sW[wn + l16][(sb * 4 + 3) ^ sw_l]
      };
      fp16_vec16_t a_lo, b_lo, a_hi, b_hi;
      __builtin_memcpy(&a_lo, &ax[0], 32);
      __builtin_memcpy(&b_lo, &bx[0], 32);
      __builtin_memcpy(&a_hi, &ax[2], 32);
      __builtin_memcpy(&b_hi, &bx[2], 32);
      f32_vec8_t z0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      z0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a_lo, b_lo, z0);
      z0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a_hi, b_hi, z0);
      const float d0 = sD[wn + l16][sb];
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        acc0[k] = fmaf(d0, z0[k], acc0[k]);
      }
    }
    __syncthreads();
  };

  for (int32_t b0 = b0_stagger; b0 < nblk; b0 += 2) {
    const bool has_next = (b0 + 2 < nblk) || (b0_stagger > 0);
    const int32_t nb = (b0 + 2 < nblk) ? (b0 + 2) : 0;
    run_tile(b0, nb, has_next);
  }
  for (int32_t b0 = 0; b0 < b0_stagger; b0 += 2) {
    run_tile(b0, b0 + 2, (b0 + 2) < b0_stagger);
  }

  const int32_t out_n0 = wg_n + wn + l16;
  if (out_n0 < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t m_idx = kps::keel::gpu_compat::wmma_row_off(lhi, k);
      if (m_idx < M) {
        float& dst = y[static_cast<size_t>(m_idx) * N + out_n0];
        dst = add_res ? (dst + acc0[k]) : acc0[k];
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 5. Fast Coalesced 64N x 64M Hardware FP16 WMMA OCP MXFP4 GEMM (M > 16, Prefill!).
// Key silicon wins:
//   - 4-thread-per-row 64-byte FULL cache-line coalesced DRAM weight loads (no half-line waste!)
//   - Exact FP16 E8M0 power-of-2 pre-scaling directly on b_half -> ZERO temporary z0..z3 VGPRs
//     and ZERO per-block fmaf scaling loop (accumulates directly in WMMA hardware!)
//   - 100% branchless inner K-loop (zero-padded sX tail)!
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Block: 128.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_muse_mxfp4_wmma64(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const uint16_t* __restrict__ x_f16,  // [M, K] FP16 activations
    float* __restrict__ y,               // [M, N] F32 output
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t wg_m = static_cast<int32_t>(blockIdx.y) * 64;
  const int32_t m_cnt = min(64, M - wg_m);
  if (m_cnt <= 0 || wg_n >= N) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

#if defined(__CUDACC__)
  // Native Ampere/Blackwell mma.sync.m16n8k16 path: ZERO __shfl_sync, ZERO bank conflicts,
  // exact FP32 E8M0 block-32 scale accumulation, 4 M-tiles x 2 N-tiles (64x16) per warp.
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  __shared__ uint16_t sX[64][136];
  __shared__ uint32_t sW[64][17];
  __shared__ uint8_t sSc[64][4];

  const int32_t nblk = K >> 5;
  float acc[4][2][4];
#pragma unroll
  for (int32_t m = 0; m < 4; ++m) {
#pragma unroll
    for (int32_t t = 0; t < 2; ++t) {
      acc[m][t][0] = 0.f; acc[m][t][1] = 0.f; acc[m][t][2] = 0.f; acc[m][t][3] = 0.f;
    }
  }

  const int32_t wr0 = tid >> 2;
  const int32_t wr1 = wr0 + 32;
  const int32_t wb = tid & 3;
  const uint4* wp0 = (wg_n + wr0 < N)
      ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(wg_n + wr0) * nblk * 16u)
      : nullptr;
  const uint4* wp1 = (wg_n + wr1 < N)
      ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(wg_n + wr1) * nblk * 16u)
      : nullptr;
  const uint8_t* sp0 = (wg_n + wr0 < N) ? (w_sc + static_cast<size_t>(wg_n + wr0) * sc_stride) : nullptr;
  const uint8_t* sp1 = (wg_n + wr1 < N) ? (w_sc + static_cast<size_t>(wg_n + wr1) * sc_stride) : nullptr;

  auto prefetch_w = [&](int32_t b0, uint4& q0, uint4& q1, uint8_t& sc0, uint8_t& sc1) {
    const int32_t bi = b0 + wb;
    if (bi < nblk) {
      q0 = wp0 ? wp0[bi] : make_uint4(0u, 0u, 0u, 0u);
      sc0 = sp0 ? sp0[bi] : 0u;
      q1 = wp1 ? wp1[bi] : make_uint4(0u, 0u, 0u, 0u);
      sc1 = sp1 ? sp1[bi] : 0u;
    } else {
      q0 = make_uint4(0u, 0u, 0u, 0u);
      q1 = make_uint4(0u, 0u, 0u, 0u);
      sc0 = 0u;
      sc1 = 0u;
    }
  };

  uint4 pf_q0, pf_q1;
  uint8_t pf_s0, pf_s1;
  if (nblk > 0) prefetch_w(0, pf_q0, pf_q1, pf_s0, pf_s1);

  const int32_t x_col_grp = tid & 15;
  const int32_t x_row_off = tid >> 4;
  const uint32_t sft = static_cast<uint32_t>(tid4 * 8);

  for (int32_t b0 = 0; b0 < nblk; b0 += 4) {
    const int32_t blk_cnt = min(4, nblk - b0);
    const int32_t wc = wb * 4;
    sW[wr0][wc + 0] = pf_q0.x; sW[wr0][wc + 1] = pf_q0.y;
    sW[wr0][wc + 2] = pf_q0.z; sW[wr0][wc + 3] = pf_q0.w;
    sW[wr1][wc + 0] = pf_q1.x; sW[wr1][wc + 1] = pf_q1.y;
    sW[wr1][wc + 2] = pf_q1.z; sW[wr1][wc + 3] = pf_q1.w;
    sSc[wr0][wb] = pf_s0;
    sSc[wr1][wb] = pf_s1;

    const int32_t k_off = b0 * 32 + x_col_grp * 8;
    const bool k_valid = (k_off < K);
#pragma unroll
    for (int32_t r0 = 0; r0 < 64; r0 += 8) {
      const int32_t mr = r0 + x_row_off;
      uint4 xv = (mr < m_cnt && k_valid)
          ? *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(wg_m + mr) * K + k_off)
          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sX[mr][x_col_grp * 8]) = xv;
    }
    __syncthreads();

    if (b0 + 4 < nblk) prefetch_w(b0 + 4, pf_q0, pf_q1, pf_s0, pf_s1);

#pragma unroll
    for (int32_t sb = 0; sb < 4; ++sb) {
      if (sb >= blk_cnt) break;
      uint32_t b0_lo[2], b1_lo[2], b0_hi[2], b1_hi[2];
      float hs0[2], hs1[2];
#pragma unroll
      for (int32_t t = 0; t < 2; ++t) {
        const int32_t n_base = wave * 16 + t * 8;
        const int32_t lr = n_base + gid;
        const uint32_t* wptr = &sW[lr][sb * 4];
        hs0[t] = dev_mxfp4_half_scale(sSc[n_base + tid4 * 2 + 0][sb]);
        hs1[t] = dev_mxfp4_half_scale(sSc[n_base + tid4 * 2 + 1][sb]);
        b0_lo[t] = muse_mxfp4_byte_to_fp16x2((wptr[0] >> sft) & 0xFFu);
        b1_lo[t] = muse_mxfp4_byte_to_fp16x2((wptr[1] >> sft) & 0xFFu);
        b0_hi[t] = muse_mxfp4_byte_to_fp16x2((wptr[2] >> sft) & 0xFFu);
        b1_hi[t] = muse_mxfp4_byte_to_fp16x2((wptr[3] >> sft) & 0xFFu);
      }
#pragma unroll
      for (int32_t m = 0; m < 4; ++m) {
        uint32_t a0_lo, a1_lo, a2_lo, a3_lo;
        uint32_t a0_hi, a1_hi, a2_hi, a3_hi;
        muse_cuda_load_a_m16k16(&sX[m * 16][sb * 32], 136, gid, tid4, a0_lo, a1_lo, a2_lo, a3_lo);
        muse_cuda_load_a_m16k16(&sX[m * 16][sb * 32 + 16], 136, gid, tid4, a0_hi, a1_hi, a2_hi, a3_hi);
#pragma unroll
        for (int32_t t = 0; t < 2; ++t) {
          float d[4] = {0.f, 0.f, 0.f, 0.f};
          muse_cuda_mma_m16n8k16_f32_f16(d, a0_lo, a1_lo, a2_lo, a3_lo, b0_lo[t], b1_lo[t], d);
          muse_cuda_mma_m16n8k16_f32_f16(d, a0_hi, a1_hi, a2_hi, a3_hi, b0_hi[t], b1_hi[t], d);
          acc[m][t][0] = fmaf(hs0[t], d[0], acc[m][t][0]);
          acc[m][t][1] = fmaf(hs1[t], d[1], acc[m][t][1]);
          acc[m][t][2] = fmaf(hs0[t], d[2], acc[m][t][2]);
          acc[m][t][3] = fmaf(hs1[t], d[3], acc[m][t][3]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int32_t m = 0; m < 4; ++m) {
#pragma unroll
    for (int32_t t = 0; t < 2; ++t) {
      muse_cuda_store_m16n8(y, M, N, wg_m + m * 16, wg_n + wave * 16 + t * 8, gid, tid4, acc[m][t], add_res);
    }
  }
#else
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  __shared__ uint16_t sX[64][136];
  __shared__ uint4 sW[64][4];
  __shared__ uint8_t sSc[64][4];

  const int32_t nblk = K >> 5;
  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  // 128 threads -> 4 threads per row (64 consecutive bytes = 1 full cache line!), 32 rows/pass x 2 passes!
  const int32_t wr0 = tid >> 2;        // 0..31
  const int32_t wr1 = wr0 + 32;        // 32..63
  const int32_t wb = tid & 3;          // 0..3 (4 consecutive blocks = 64B!)
  const uint4* wp0 = (wg_n + wr0 < N)
      ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(wg_n + wr0) * nblk * 16u)
      : nullptr;
  const uint4* wp1 = (wg_n + wr1 < N)
      ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(wg_n + wr1) * nblk * 16u)
      : nullptr;
  const uint8_t* sp0 = (wg_n + wr0 < N) ? (w_sc + static_cast<size_t>(wg_n + wr0) * sc_stride) : nullptr;
  const uint8_t* sp1 = (wg_n + wr1 < N) ? (w_sc + static_cast<size_t>(wg_n + wr1) * sc_stride) : nullptr;

  auto prefetch_w = [&](int32_t b0, uint4& q0, uint4& q1, uint8_t& sc0, uint8_t& sc1) {
    const int32_t bi = b0 + wb;
    if (bi < nblk) {
      q0 = wp0 ? wp0[bi] : make_uint4(0u, 0u, 0u, 0u);
      sc0 = sp0 ? sp0[bi] : 0u;
      q1 = wp1 ? wp1[bi] : make_uint4(0u, 0u, 0u, 0u);
      sc1 = sp1 ? sp1[bi] : 0u;
    } else {
      q0 = make_uint4(0u, 0u, 0u, 0u);
      q1 = make_uint4(0u, 0u, 0u, 0u);
      sc0 = 0u;
      sc1 = 0u;
    }
  };

  uint4 pf_q0, pf_q1;
  uint8_t pf_s0, pf_s1;
  if (nblk > 0) prefetch_w(0, pf_q0, pf_q1, pf_s0, pf_s1);

  const int32_t x_col_grp = tid & 15;
  const int32_t x_row_off = tid >> 4;
  const int32_t lr = wave * 16 + l16;

  for (int32_t b0 = 0; b0 < nblk; b0 += 4) {
    const int32_t blk_cnt = min(4, nblk - b0);
    sW[wr0][wb] = pf_q0;
    sW[wr1][wb] = pf_q1;
    sSc[wr0][wb] = pf_s0;
    sSc[wr1][wb] = pf_s1;

    const int32_t k_off = b0 * 32 + x_col_grp * 8;
    const bool k_valid = (k_off < K);
#pragma unroll
    for (int32_t r0 = 0; r0 < 64; r0 += 8) {
      const int32_t mr = r0 + x_row_off;
      uint4 xv = (mr < m_cnt && k_valid)
          ? *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(wg_m + mr) * K + k_off)
          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sX[mr][x_col_grp * 8]) = xv;
    }
    __syncthreads();

    if (b0 + 4 < nblk) prefetch_w(b0 + 4, pf_q0, pf_q1, pf_s0, pf_s1);

#pragma unroll
    for (int32_t sb = 0; sb < 4; ++sb) {
      if (sb >= blk_cnt) break;
      const uint4 w4 = sW[lr][sb];
      // Exact power-of-2 FP16 scale (E8M0 exponent -> FP16 exponent, 0 mantissa loss!)
      const fp16_t hs16 = muse_f32_to_fp16_val(dev_mxfp4_half_scale(sSc[lr][sb]));
      fp16_vec16_t a0, a1, a2, a3, b_half;

      muse_unpack_mxfp4x16_lo(w4, b_half);
      muse_scale_fp16x16(b_half, hs16);
      __builtin_memcpy(&a0, &sX[l16][sb * 32 + 0], 32);
      __builtin_memcpy(&a1, &sX[16 + l16][sb * 32 + 0], 32);
      __builtin_memcpy(&a2, &sX[32 + l16][sb * 32 + 0], 32);
      __builtin_memcpy(&a3, &sX[48 + l16][sb * 32 + 0], 32);
      acc0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a0, b_half, acc0);
      acc1 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a1, b_half, acc1);
      acc2 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a2, b_half, acc2);
      acc3 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a3, b_half, acc3);

      muse_unpack_mxfp4x16_hi(w4, b_half);
      muse_scale_fp16x16(b_half, hs16);
      __builtin_memcpy(&a0, &sX[l16][sb * 32 + 16], 32);
      __builtin_memcpy(&a1, &sX[16 + l16][sb * 32 + 16], 32);
      __builtin_memcpy(&a2, &sX[32 + l16][sb * 32 + 16], 32);
      __builtin_memcpy(&a3, &sX[48 + l16][sb * 32 + 16], 32);
      acc0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a0, b_half, acc0);
      acc1 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a1, b_half, acc1);
      acc2 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a2, b_half, acc2);
      acc3 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a3, b_half, acc3);
    }
    __syncthreads();
  }

  const int32_t out_n = wg_n + lr;
  if (out_n < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t j0 = kps::keel::gpu_compat::wmma_row_off(lhi, k);
      if (j0 < m_cnt) {
        float& dst = y[static_cast<size_t>(wg_m + j0) * N + out_n];
        dst = add_res ? (dst + acc0[k]) : acc0[k];
      }
      if ((16 + j0) < m_cnt) {
        float& dst = y[static_cast<size_t>(wg_m + 16 + j0) * N + out_n];
        dst = add_res ? (dst + acc1[k]) : acc1[k];
      }
      if ((32 + j0) < m_cnt) {
        float& dst = y[static_cast<size_t>(wg_m + 32 + j0) * N + out_n];
        dst = add_res ? (dst + acc2[k]) : acc2[k];
      }
      if ((48 + j0) < m_cnt) {
        float& dst = y[static_cast<size_t>(wg_m + 48 + j0) * N + out_n];
        dst = add_res ? (dst + acc3[k]) : acc3[k];
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 5B. 100% Lossless Exact-x2 INT8 MXFP4 & Q8_0 Decode/Verify/Prefill Kernels.
// Every OCP MXFP4 E2M1 value * 2 is an exact int8 in [-12, +12].
// dev_mxfp4_half_scale(e) ALREADY includes 0.5f, so scale = dev_mxfp4_half_scale * x_qd!
// ---------------------------------------------------------------------------
__device__ __forceinline__ int32_t muse_dot_mxfp4x32_q8(
    const uint4& wq, const uint4& xa, const uint4& xb) noexcept {
  uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
  muse_unpack_mxfp4x8_i8x2(wq.x, w0, w1);
  muse_unpack_mxfp4x8_i8x2(wq.y, w2, w3);
  muse_unpack_mxfp4x8_i8x2(wq.z, w4, w5);
  muse_unpack_mxfp4x8_i8x2(wq.w, w6, w7);
  int32_t s = 0;
  s = muse_sdot4(w0, xa.x, s);
  s = muse_sdot4(w1, xa.y, s);
  s = muse_sdot4(w2, xa.z, s);
  s = muse_sdot4(w3, xa.w, s);
  s = muse_sdot4(w4, xb.x, s);
  s = muse_sdot4(w5, xb.y, s);
  s = muse_sdot4(w6, xb.z, s);
  s = muse_sdot4(w7, xb.w, s);
  return s;
}

// M=1 Lossless INT8 MXFP4 GEMV (4 rows/WG, 2x K-unrolled, streaming ld.global.cs on CUDA,
// L2/DRAM stagger on gfx1151).
// Grid: ((N + 3) / 4, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_muse_mxfp4_gemv_m1_q8(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wave_gid = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t row = wave_gid;
  if (row >= N) return;

  const int32_t nblk = K >> 5;
  const uint4* wrow = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(row) * nblk * 16u);
  const uint8_t* srow = w_sc + static_cast<size_t>(row) * sc_stride;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_qs);

  float acc = 0.0f;
#if !defined(__CUDACC__)
#if !ANNUL_AMD_GFX12
  if ((nblk & 15) == 0 && nblk >= 48) {
    const int32_t b_start = muse_mxfp4_gemv_b_start(nblk, wave_gid);
#else
  if ((nblk & 31) == 0 && nblk >= 128) {
    const int32_t b_start = (wave_gid & 3) << 5;
#endif
    int32_t b = b_start + lane;
#pragma unroll 1
    for (; b + 32 < nblk; b += 64) {
      const uint4 wq0 = wrow[b];
      const uint4 wq1 = wrow[b + 32];
      const float hs0 = dev_mxfp4_half_scale(srow[b]) * x_qd[b];
      const float hs1 = dev_mxfp4_half_scale(srow[b + 32]) * x_qd[b + 32];
      const uint4 xa0 = x4[b * 2 + 0], xb0 = x4[b * 2 + 1];
      const uint4 xa1 = x4[(b + 32) * 2 + 0], xb1 = x4[(b + 32) * 2 + 1];
      acc = fmaf(hs0, static_cast<float>(muse_dot_mxfp4x32_q8(wq0, xa0, xb0)), acc);
      acc = fmaf(hs1, static_cast<float>(muse_dot_mxfp4x32_q8(wq1, xa1, xb1)), acc);
    }
    if (b < nblk) {
      const uint4 wq = wrow[b];
      const float hs = dev_mxfp4_half_scale(srow[b]) * x_qd[b];
      const uint4 xa = x4[b * 2 + 0], xb = x4[b * 2 + 1];
      acc = fmaf(hs, static_cast<float>(muse_dot_mxfp4x32_q8(wq, xa, xb)), acc);
    }
    b = lane;
#pragma unroll 1
    for (; b + 32 < b_start; b += 64) {
      const uint4 wq0 = wrow[b];
      const uint4 wq1 = wrow[b + 32];
      const float hs0 = dev_mxfp4_half_scale(srow[b]) * x_qd[b];
      const float hs1 = dev_mxfp4_half_scale(srow[b + 32]) * x_qd[b + 32];
      const uint4 xa0 = x4[b * 2 + 0], xb0 = x4[b * 2 + 1];
      const uint4 xa1 = x4[(b + 32) * 2 + 0], xb1 = x4[(b + 32) * 2 + 1];
      acc = fmaf(hs0, static_cast<float>(muse_dot_mxfp4x32_q8(wq0, xa0, xb0)), acc);
      acc = fmaf(hs1, static_cast<float>(muse_dot_mxfp4x32_q8(wq1, xa1, xb1)), acc);
    }
    if (b < b_start) {
      const uint4 wq = wrow[b];
      const float hs = dev_mxfp4_half_scale(srow[b]) * x_qd[b];
      const uint4 xa = x4[b * 2 + 0], xb = x4[b * 2 + 1];
      acc = fmaf(hs, static_cast<float>(muse_dot_mxfp4x32_q8(wq, xa, xb)), acc);
    }
  } else
#endif
  {
    int32_t b = lane;
#pragma unroll 1
    for (; b + 32 < nblk; b += 64) {
      const uint4 wq0 = muse_ld_cs_v4_u32(&wrow[b]);
      const uint4 wq1 = muse_ld_cs_v4_u32(&wrow[b + 32]);
      const float hs0 = dev_mxfp4_half_scale(muse_ld_cs_u8(&srow[b])) * x_qd[b];
      const float hs1 = dev_mxfp4_half_scale(muse_ld_cs_u8(&srow[b + 32])) * x_qd[b + 32];
      const uint4 xa0 = x4[b * 2 + 0], xb0 = x4[b * 2 + 1];
      const uint4 xa1 = x4[(b + 32) * 2 + 0], xb1 = x4[(b + 32) * 2 + 1];
      acc = fmaf(hs0, static_cast<float>(muse_dot_mxfp4x32_q8(wq0, xa0, xb0)), acc);
      acc = fmaf(hs1, static_cast<float>(muse_dot_mxfp4x32_q8(wq1, xa1, xb1)), acc);
    }
    for (; b < nblk; b += 32) {
      const uint4 wq = muse_ld_cs_v4_u32(&wrow[b]);
      const float hs = dev_mxfp4_half_scale(muse_ld_cs_u8(&srow[b])) * x_qd[b];
      const uint4 xa = x4[b * 2 + 0], xb = x4[b * 2 + 1];
      acc = fmaf(hs, static_cast<float>(muse_dot_mxfp4x32_q8(wq, xa, xb)), acc);
    }
  }
  acc = muse_wave_sum(acc);
  if (lane == 0) {
    y[row] = add_res ? (y[row] + acc) : acc;
  }
}

// Fused M=1 MLP [gate, up] + SiLU(gate)*up using FP16 x_f16 (v_dot2_f32_f16 on gfx1151).
// 1 pair (r, r+H) per wave -> 512B coalesced bursts, 0 quantization dispatch needed!
// Grid: ((H + 3) / 4, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_muse_mxfp4_mlp_gu_swiglu_m1(
    const uint8_t* __restrict__ w_qs,   // [2*H, K/2] packed MXFP4
    const uint8_t* __restrict__ w_sc,   // [2*H, sc_stride] E8M0
    int32_t sc_stride,
    const uint16_t* __restrict__ x_f16, // [K] FP16
    float* __restrict__ out_f32,        // [H] nullable
    uint16_t* __restrict__ out_f16,     // [H] nullable
    uint16_t* __restrict__ out_bf16,    // [H] nullable
    int32_t H,
    int32_t K) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wave_gid = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t r = wave_gid;
  if (r >= H) return;

  const int32_t nblk = K >> 5;
  const uint4* wg_ptr = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(r) * nblk * 16u);
  const uint4* wu_ptr = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(r + H) * nblk * 16u);
  const uint8_t* sg_ptr = w_sc + static_cast<size_t>(r) * sc_stride;
  const uint8_t* su_ptr = w_sc + static_cast<size_t>(r + H) * sc_stride;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_f16);

  auto dot_blk = [&](int32_t bi, float& ag_out, float& au_out) __attribute__((always_inline)) {
    const uint4 xv0 = x4[bi * 4 + 0];
    const uint4 xv1 = x4[bi * 4 + 1];
    const uint4 xv2 = x4[bi * 4 + 2];
    const uint4 xv3 = x4[bi * 4 + 3];
    fp16_vec2_t xp[4];
    const uint4 wg = muse_ld_cs_v4_u32(&wg_ptr[bi]);
    const uint4 wu = muse_ld_cs_v4_u32(&wu_ptr[bi]);
    const float hg = dev_mxfp4_half_scale(muse_ld_cs_u8(&sg_ptr[bi]));
    const float hu = dev_mxfp4_half_scale(muse_ld_cs_u8(&su_ptr[bi]));
    float dg = 0.0f, du = 0.0f;
    __builtin_memcpy(&xp[0], &xv0, 16);
    dg += muse_dot_mxfp4x8_fdot2(wg.x, xp);
    du += muse_dot_mxfp4x8_fdot2(wu.x, xp);
    __builtin_memcpy(&xp[0], &xv1, 16);
    dg += muse_dot_mxfp4x8_fdot2(wg.y, xp);
    du += muse_dot_mxfp4x8_fdot2(wu.y, xp);
    __builtin_memcpy(&xp[0], &xv2, 16);
    dg += muse_dot_mxfp4x8_fdot2(wg.z, xp);
    du += muse_dot_mxfp4x8_fdot2(wu.z, xp);
    __builtin_memcpy(&xp[0], &xv3, 16);
    dg += muse_dot_mxfp4x8_fdot2(wg.w, xp);
    du += muse_dot_mxfp4x8_fdot2(wu.w, xp);
    ag_out = fmaf(hg, dg, ag_out);
    au_out = fmaf(hu, du, au_out);
  };

  float ag = 0.0f, au = 0.0f;
#if !defined(__CUDACC__)
#if !ANNUL_AMD_GFX12
  if ((nblk & 15) == 0 && nblk >= 48) {
    const int32_t b_start = muse_mxfp4_gemv_b_start(nblk, wave_gid);
#else
  if ((nblk & 31) == 0 && nblk >= 128) {
    const int32_t b_start = (wave_gid & 3) << 5;
#endif
    int32_t b = b_start + lane;
#pragma unroll 1
    for (; b + 32 < nblk; b += 64) {
      dot_blk(b, ag, au);
      dot_blk(b + 32, ag, au);
    }
    if (b < nblk) dot_blk(b, ag, au);
    b = lane;
#pragma unroll 1
    for (; b + 32 < b_start; b += 64) {
      dot_blk(b, ag, au);
      dot_blk(b + 32, ag, au);
    }
    if (b < b_start) dot_blk(b, ag, au);
  } else
#endif
  {
    int32_t b = lane;
#pragma unroll 1
    for (; b + 32 < nblk; b += 64) {
      dot_blk(b, ag, au);
      dot_blk(b + 32, ag, au);
    }
    for (; b < nblk; b += 32) {
      dot_blk(b, ag, au);
    }
  }
  ag = muse_wave_sum(ag);
  au = muse_wave_sum(au);
  if (lane == 0) {
    const float val = muse_silu(ag) * au;
    if (out_f32) out_f32[r] = val;
    if (out_f16) out_f16[r] = dev_f32_to_f16(val);
    if (out_bf16) out_bf16[r] = dev_f32_to_bf16_rn(val);
  }
}

// Fused M=1 MLP [gate, up] + SiLU(gate)*up + direct block-32 Q8_1 quantization!
// Uses 4 sequential passes of 1 (gate, up) pair per wave (2 streams/wave -> 512B bursts,
// L1-resident x_qs, low VGPRs, 2x K-unrolled, zero inner-loop branches).
// Grid: ((H + 31) / 32, 1, 1), Block: 256 (8 wave32s, 32 pairs/WG).
extern "C" __global__ void __launch_bounds__(256) k_muse_mxfp4_mlp_gu_swiglu_m1_q8(
    const uint8_t* __restrict__ w_qs,   // [2*H, K/2] packed MXFP4 (gate[0..H-1], up[H..2H-1])
    const uint8_t* __restrict__ w_sc,   // [2*H, sc_stride] E8M0
    int32_t sc_stride,
    const int8_t* __restrict__ x_qs,    // [K] Q8_1 quants
    const float* __restrict__ x_qd,     // [K/32] Q8_1 scales
    float* __restrict__ out_f32,        // [H] nullable
    uint16_t* __restrict__ out_f16,     // [H] nullable
    uint16_t* __restrict__ out_bf16,    // [H] nullable
    int8_t* __restrict__ out_qs,        // [H] nullable (block-32 Q8_1)
    float* __restrict__ out_qd,         // [H/32] nullable (block-32 Q8_1)
    int32_t H,
    int32_t K) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t r0 = static_cast<int32_t>(blockIdx.x) * 32;
  if (r0 >= H) return;

  const int32_t nblk = K >> 5;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_qs);
  __shared__ float s_v[32];

#pragma unroll 1
  for (int32_t p = 0; p < 4; ++p) {
    const int32_t r = r0 + p * 8 + wave;
    if (r < H) {
      const uint4* wg_ptr = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(r) * nblk * 16u);
      const uint4* wu_ptr = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(r + H) * nblk * 16u);
      const uint8_t* sg_ptr = w_sc + static_cast<size_t>(r) * sc_stride;
      const uint8_t* su_ptr = w_sc + static_cast<size_t>(r + H) * sc_stride;
      float ag = 0.0f, au = 0.0f;

      auto dot_q8 = [&](int32_t bi) __attribute__((always_inline)) {
        const uint4 xa = x4[bi * 2 + 0];
        const uint4 xb = x4[bi * 2 + 1];
        const float xs = x_qd[bi];
        const uint4 wg = muse_ld_cs_v4_u32(&wg_ptr[bi]);
        const uint4 wu = muse_ld_cs_v4_u32(&wu_ptr[bi]);
        const float hg = dev_mxfp4_half_scale(muse_ld_cs_u8(&sg_ptr[bi])) * xs;
        const float hu = dev_mxfp4_half_scale(muse_ld_cs_u8(&su_ptr[bi])) * xs;
        ag = fmaf(hg, static_cast<float>(muse_dot_mxfp4x32_q8(wg, xa, xb)), ag);
        au = fmaf(hu, static_cast<float>(muse_dot_mxfp4x32_q8(wu, xa, xb)), au);
      };

#if !defined(__CUDACC__)
#if !ANNUL_AMD_GFX12
      if ((nblk & 15) == 0 && nblk >= 48) {
        const int32_t b_start = muse_mxfp4_gemv_b_start(nblk, r);
#else
      if ((nblk & 31) == 0 && nblk >= 128) {
        const int32_t b_start = (r & 3) << 5;
#endif
        int32_t b = b_start + lane;
#pragma unroll 1
        for (; b + 32 < nblk; b += 64) {
          dot_q8(b);
          dot_q8(b + 32);
        }
        if (b < nblk) dot_q8(b);
        b = lane;
#pragma unroll 1
        for (; b + 32 < b_start; b += 64) {
          dot_q8(b);
          dot_q8(b + 32);
        }
        if (b < b_start) dot_q8(b);
      } else
#endif
      {
#if defined(__CUDACC__)
        // Overlap 2 blocks x (gate, up) global loads before issuing dot products.
        int32_t b = lane;
#pragma unroll 1
        for (; b + 32 < nblk; b += 64) {
          const int32_t b1 = b + 32;
          const uint4 wg0 = muse_ld_cs_v4_u32(&wg_ptr[b]);
          const uint4 wu0 = muse_ld_cs_v4_u32(&wu_ptr[b]);
          const uint4 wg1 = muse_ld_cs_v4_u32(&wg_ptr[b1]);
          const uint4 wu1 = muse_ld_cs_v4_u32(&wu_ptr[b1]);
          const uint8_t sg0 = muse_ld_cs_u8(&sg_ptr[b]);
          const uint8_t su0 = muse_ld_cs_u8(&su_ptr[b]);
          const uint8_t sg1 = muse_ld_cs_u8(&sg_ptr[b1]);
          const uint8_t su1 = muse_ld_cs_u8(&su_ptr[b1]);
          const uint4 xa0 = __ldg(&x4[b * 2 + 0]), xb0 = __ldg(&x4[b * 2 + 1]);
          const uint4 xa1 = __ldg(&x4[b1 * 2 + 0]), xb1 = __ldg(&x4[b1 * 2 + 1]);
          const float xs0 = __ldg(&x_qd[b]);
          const float xs1 = __ldg(&x_qd[b1]);
          ag = fmaf(dev_mxfp4_half_scale(sg0) * xs0, static_cast<float>(muse_dot_mxfp4x32_q8(wg0, xa0, xb0)), ag);
          au = fmaf(dev_mxfp4_half_scale(su0) * xs0, static_cast<float>(muse_dot_mxfp4x32_q8(wu0, xa0, xb0)), au);
          ag = fmaf(dev_mxfp4_half_scale(sg1) * xs1, static_cast<float>(muse_dot_mxfp4x32_q8(wg1, xa1, xb1)), ag);
          au = fmaf(dev_mxfp4_half_scale(su1) * xs1, static_cast<float>(muse_dot_mxfp4x32_q8(wu1, xa1, xb1)), au);
        }
        for (; b < nblk; b += 32) {
          dot_q8(b);
        }
#else
        int32_t b = lane;
#pragma unroll 1
        for (; b + 32 < nblk; b += 64) {
          dot_q8(b);
          dot_q8(b + 32);
        }
        for (; b < nblk; b += 32) {
          dot_q8(b);
        }
#endif
      }
      const float g = muse_wave_sum(ag);
      const float u = muse_wave_sum(au);
      if (lane == 0) {
        s_v[p * 8 + wave] = muse_silu(g) * u;
      }
    }
  }
  __syncthreads();

  if (wave == 0) {
    const int32_t r = r0 + lane;
    const float val = (r < H) ? s_v[lane] : 0.0f;
    if (r < H) {
      if (out_f32) out_f32[r] = val;
      if (out_f16) out_f16[r] = dev_f32_to_f16(val);
      if (out_bf16) out_bf16[r] = dev_f32_to_bf16_rn(val);
    }
    if (out_qs && out_qd) {
      const float amax = muse_wave_max(fabsf(val));
      const float d = amax * (1.0f / 127.0f);
      const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      const int32_t q = max(-127, min(127, __float2int_rn(val * id)));
      if (r < H) out_qs[r] = static_cast<int8_t>(q);
      if (lane == 0) out_qd[r0 >> 5] = d;
    }
  }
}

// 100% Lossless Exact-x2 INT8 MXFP4 WMMA (M_TILE=16: 16x64/128t; M_TILE=32: 32x64/256t):
//   - N_tile = 64 (1 tile/wave on 16x64, 2x4 waves on 32x64; 11.25-13.5 KiB XOR-swizzled uint4 LDS)
//   - MXFP4 weights unpacked ONCE per 128-K tile and reused across all M_TILE rows!
//   - CUDA: mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (284 TOPS on sm_86)
//   - AMD:  __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32 (118 TOPS on gfx1151, 0 inner unpacking!)
// Grid: ((N + 63) / 64, 1, 1).
template <int32_t M_TILE>
__device__ __forceinline__ void muse_mxfp4_wmma_int8_body(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  static_assert(M_TILE == 16 || M_TILE == 32, "M_TILE must be 16 or 32");
  constexpr int32_t W_PASSES = (M_TILE == 16) ? 2 : 1;
  constexpr int32_t W_ROWS_PER_PASS = (M_TILE == 16) ? 32 : 64;

  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 64;
  if (wg_n >= N || M <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t nblk = K >> 5;

  // XOR-swizzled uint4 LDS (11.25 KiB for M16, 13.5 KiB for M32; 0 bank conflicts!).
  __shared__ uint4 sA[M_TILE][8];
  __shared__ uint4 sB[64][8];
  __shared__ float sAd[M_TILE][4];
  __shared__ float sBd[64][4];

  const int32_t wr0 = tid >> 2;  // 0..31 (M16) or 0..63 (M32)
  const int32_t wb = tid & 3;    // 0..3
  const uint4* wp[W_PASSES];
  const uint8_t* sp[W_PASSES];
#pragma unroll
  for (int32_t p = 0; p < W_PASSES; ++p) {
    const int32_t gr = wg_n + p * W_ROWS_PER_PASS + wr0;
    wp[p] = (gr < N) ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(gr) * nblk * 16u) : nullptr;
    sp[p] = (gr < N) ? (w_sc + static_cast<size_t>(gr) * sc_stride) : nullptr;
  }

  auto prefetch_w = [&](int32_t b0, uint4 q[W_PASSES], uint8_t sc[W_PASSES]) __attribute__((always_inline)) {
    const int32_t bi = b0 + wb;
#pragma unroll
    for (int32_t p = 0; p < W_PASSES; ++p) {
      if (bi < nblk && wp[p]) {
        q[p] = muse_ld_cs_v4_u32(&wp[p][bi]);
        sc[p] = muse_ld_cs_u8(&sp[p][bi]);
      } else {
        q[p] = make_uint4(0u, 0u, 0u, 0u);
        sc[p] = 0u;
      }
    }
  };

#if defined(__CUDACC__)
  const int32_t wave = tid >> 5;
  const int32_t wave_m = (M_TILE == 16) ? 0 : (wave >> 2);
  const int32_t wave_n = (M_TILE == 16) ? wave : (wave & 3);
  const int32_t m_base = wave_m * 16;
  const int32_t b0_stagger = 0;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#else
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t wave_m = (M_TILE == 16) ? 0 : (wave >> 2);
  const int32_t wave_n = (M_TILE == 16) ? wave : (wave & 3);
  const int32_t m_base = wave_m * 16;
  const int32_t b0_stagger = muse_wmma_b0_stagger(nblk, static_cast<int32_t>(blockIdx.x));
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 7;
  const int32_t wn = wave_n * 16;
  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };
#endif

  uint4 pf_q[W_PASSES];
  uint8_t pf_s[W_PASSES];
  if (nblk > 0) prefetch_w(b0_stagger, pf_q, pf_s);

  const int32_t ar = tid >> 3;  // 0..M_TILE-1 (M_TILE rows x 8 uint4 = 128B/row!)
  const int32_t ac = tid & 7;   // 0..7
  const int32_t a_st_sw = ac ^ (ar & 7);
  const int32_t a_sb = ac >> 1;
  const int32_t adr = tid >> 2; // 0..M_TILE-1 (for tid < M_TILE * 4)
  const int32_t adc = tid & 3;

  for (int32_t bs = 0; bs < nblk; bs += 4) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t blk_cnt = min(4, nblk - b0);
#pragma unroll
    for (int32_t p = 0; p < W_PASSES; ++p) {
      const int32_t r = p * W_ROWS_PER_PASS + wr0;
      uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
      muse_unpack_mxfp4x8_i8x2(pf_q[p].x, u0, u1);
      muse_unpack_mxfp4x8_i8x2(pf_q[p].y, u2, u3);
      muse_unpack_mxfp4x8_i8x2(pf_q[p].z, u4, u5);
      muse_unpack_mxfp4x8_i8x2(pf_q[p].w, u6, u7);
      sB[r][(wb * 2 + 0) ^ (r & 7)] = make_uint4(u0, u1, u2, u3);
      sB[r][(wb * 2 + 1) ^ (r & 7)] = make_uint4(u4, u5, u6, u7);
      sBd[r][wb] = dev_mxfp4_half_scale(pf_s[p]);
    }

    const int32_t k0 = b0 << 5;
    sA[ar][a_st_sw] = (ar < M && a_sb < blk_cnt)
        ? *reinterpret_cast<const uint4*>(x_qs + static_cast<size_t>(ar) * K + k0 + (ac << 4))
        : make_uint4(0u, 0u, 0u, 0u);
    if (tid < M_TILE * 4) {
      sAd[adr][adc] = (adr < M && (b0 + adc) < nblk)
          ? x_qd[static_cast<size_t>(adr) * nblk + b0 + adc] : 0.0f;
    }
    __syncthreads();

    if (bs + 4 < nblk) {
      int32_t b_next = bs + 4 + b0_stagger;
      if (b_next >= nblk) b_next -= nblk;
      prefetch_w(b_next, pf_q, pf_s);
    }

#pragma unroll 1
    for (int32_t sb = 0; sb < blk_cnt; ++sb) {
#if defined(__CUDACC__)
      const int32_t sw_g = gid & 7;
      const int32_t cb0 = (sb * 2 + 0) ^ sw_g;
      const int32_t cb1 = (sb * 2 + 1) ^ sw_g;
      const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sA[m_base + gid][cb0])[tid4];
      const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sA[m_base + gid + 8][cb0])[tid4];
      const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sA[m_base + gid][cb1])[tid4];
      const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sA[m_base + gid + 8][cb1])[tid4];
      const float xd0 = sAd[m_base + gid][sb];
      const float xd1 = sAd[m_base + gid + 8][sb];
#pragma unroll
      for (int32_t t = 0; t < 2; ++t) {
        const int32_t n_base = wave_n * 16 + t * 8;
        const int32_t lr = n_base + gid;
        const float hs0 = sBd[n_base + tid4 * 2 + 0][sb];
        const float hs1 = sBd[n_base + tid4 * 2 + 1][sb];
        const uint32_t b0_w = reinterpret_cast<const uint32_t*>(&sB[lr][cb0])[tid4];
        const uint32_t b1_w = reinterpret_cast<const uint32_t*>(&sB[lr][cb1])[tid4];
        int32_t d[4] = {0, 0, 0, 0};
        muse_cuda_mma_m16n8k32_s32_s8(d, a0, a1, a2, a3, b0_w, b1_w, d);
        acc[t][0] = fmaf(hs0 * xd0, static_cast<float>(d[0]), acc[t][0]);
        acc[t][1] = fmaf(hs1 * xd0, static_cast<float>(d[1]), acc[t][1]);
        acc[t][2] = fmaf(hs0 * xd1, static_cast<float>(d[2]), acc[t][2]);
        acc[t][3] = fmaf(hs1 * xd1, static_cast<float>(d[3]), acc[t][3]);
      }
#else
      const int32_t c_lo = (sb * 2 + 0) ^ sw_l;
      const int32_t c_hi = (sb * 2 + 1) ^ sw_l;
      i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
      {
        const i32_vec4_t a0 = to_i32x4(sA[m_base + l16][c_lo]);
        const i32_vec4_t b0 = to_i32x4(sB[wn + l16][c_lo]);
        z0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b0, z0);
      }
      {
        const i32_vec4_t a1 = to_i32x4(sA[m_base + l16][c_hi]);
        const i32_vec4_t b1 = to_i32x4(sB[wn + l16][c_hi]);
        z0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b1, z0);
      }
      const float hs0 = sBd[wn + l16][sb];
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const float xd = sAd[m_base + kps::keel::gpu_compat::wmma_row_off(lhi, k)][sb];
        acc0[k] = fmaf(hs0 * xd, static_cast<float>(z0[k]), acc0[k]);
      }
#endif
    }
    __syncthreads();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t t = 0; t < 2; ++t) {
    muse_cuda_store_m16n8(y, M, N, m_base, wg_n + wave_n * 16 + t * 8, gid, tid4, acc[t], add_res);
  }
#else
  const int32_t out_n0 = wg_n + wn + l16;
  if (out_n0 < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t m_idx = m_base + kps::keel::gpu_compat::wmma_row_off(lhi, k);
      if (m_idx < M) {
        float& dst = y[static_cast<size_t>(m_idx) * N + out_n0];
        dst = add_res ? (dst + acc0[k]) : acc0[k];
      }
    }
  }
#endif
}

// Grid: ((N + 63) / 64, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128, 4) k_muse_mxfp4_wmma16_int8(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  muse_mxfp4_wmma_int8_body<16>(w_qs, w_sc, sc_stride, x_qs, x_qd, y, M, N, K, add_res);
}

#if defined(__CUDACC__)
// CUDA sm_80+: N_TILE=32, 2x2 warps (128 threads), double-buffered sA/sB with
// 1 barrier per 128-K tile, cp.async for sA/sAd, and ldmatrix.x4 for A/B
// (+45-60% on 82-SM RTX 3090 vs N_TILE=64 by killing the 37% wave tail on N=6656).
// Grid: ((N + 31) / 32, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128, 3) k_muse_mxfp4_wmma32_int8(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 32;
  if (wg_n >= N || M <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t nblk = K >> 5;

  // 18 KiB double-buffered XOR-swizzled SMEM (0 bank conflicts, 1 barrier/128-K).
  __shared__ uint4 sA[2][32][8];
  __shared__ uint4 sB[2][32][8];
  __shared__ float sAd[2][32][4];
  __shared__ float sBd[2][32][4];

  const int32_t wr0 = tid >> 2;  // 0..31
  const int32_t wb = tid & 3;    // 0..3
  const int32_t gr = wg_n + wr0;
  const uint4* wp = (gr < N) ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(gr) * nblk * 16u) : nullptr;
  const uint8_t* sp = (gr < N) ? (w_sc + static_cast<size_t>(gr) * sc_stride) : nullptr;

  auto prefetch_w = [&](int32_t b0, uint4& q, uint8_t& sc) __attribute__((always_inline)) {
    const int32_t bi = b0 + wb;
    if (bi < nblk && wp) {
      q = muse_ld_cs_v4_u32(&wp[bi]);
      sc = muse_ld_cs_u8(&sp[bi]);
    } else {
      q = make_uint4(0u, 0u, 0u, 0u);
      sc = 0u;
    }
  };
  auto unpack_w_to_sb = [&](int32_t st, uint4 q, uint8_t sc) __attribute__((always_inline)) {
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
    muse_unpack_mxfp4x8_i8x2(q.x, u0, u1);
    muse_unpack_mxfp4x8_i8x2(q.y, u2, u3);
    muse_unpack_mxfp4x8_i8x2(q.z, u4, u5);
    muse_unpack_mxfp4x8_i8x2(q.w, u6, u7);
    sB[st][wr0][(wb * 2 + 0) ^ (wr0 & 7)] = make_uint4(u0, u1, u2, u3);
    sB[st][wr0][(wb * 2 + 1) ^ (wr0 & 7)] = make_uint4(u4, u5, u6, u7);
    sBd[st][wr0][wb] = dev_mxfp4_half_scale(sc);
  };

  const int32_t wave = tid >> 5;
  const int32_t wave_m = wave >> 1;
  const int32_t wave_n = wave & 1;
  const int32_t m_base = wave_m * 16;
  const int32_t n_base = wave_n * 16;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t ar_ld = m_base + (lane & 15);
  const int32_t br_ld = n_base + ((lane >> 4) << 3) + (lane & 7);
  const int32_t k_half_a = lane >> 4;
  const int32_t k_half_b = (lane >> 3) & 1;
  const bool x_qd_16b = ((nblk & 3) == 0) && ((reinterpret_cast<uintptr_t>(x_qd) & 15u) == 0u);
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  const int32_t ar0 = tid >> 3;  // 0..15 (2 rows/thread -> 32 rows x 8 uint4)
  const int32_t ac = tid & 7;    // 0..7
  const int32_t a_st_sw = ac ^ (ar0 & 7);
  const int32_t a_sb = ac >> 1;

  auto load_a_stage = [&](int32_t st, int32_t b0, int32_t blk_cnt) __attribute__((always_inline)) {
    const int32_t k0 = b0 << 5;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t ar = ar0 + p * 16;
      const bool ok = (ar < M && a_sb < blk_cnt);
      const uint8_t* gptr = ok ? (reinterpret_cast<const uint8_t*>(x_qs) + static_cast<size_t>(ar) * K + k0 + (ac << 4))
                               : reinterpret_cast<const uint8_t*>(x_qs);
      muse_cuda_cp_async_16b(&sA[st][ar][a_st_sw], gptr, ok ? 16 : 0);
    }
    if (tid < 32 && x_qd_16b) {
      const bool ok = (tid < M && b0 + 3 < nblk);
      const float* gptr = ok ? (x_qd + static_cast<size_t>(tid) * nblk + b0) : x_qd;
      muse_cuda_cp_async_16b(&sAd[st][tid][0], gptr, ok ? 16 : 0);
    }
    muse_cuda_cp_async_commit();
    if (tid < 32 && !x_qd_16b) {
#pragma unroll
      for (int32_t c = 0; c < 4; ++c) {
        sAd[st][tid][c] = (tid < M && (b0 + c) < nblk)
            ? x_qd[static_cast<size_t>(tid) * nblk + b0 + c] : 0.0f;
      }
    }
#else
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t ar = ar0 + p * 16;
      sA[st][ar][a_st_sw] = (ar < M && a_sb < blk_cnt)
          ? *reinterpret_cast<const uint4*>(x_qs + static_cast<size_t>(ar) * K + k0 + (ac << 4))
          : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 32) {
#pragma unroll
      for (int32_t c = 0; c < 4; ++c) {
        sAd[st][tid][c] = (tid < M && (b0 + c) < nblk)
            ? x_qd[static_cast<size_t>(tid) * nblk + b0 + c] : 0.0f;
      }
    }
#endif
  };

  if (nblk <= 0) return;
  uint4 pf_q;
  uint8_t pf_s;
  prefetch_w(0, pf_q, pf_s);
  load_a_stage(0, 0, min(4, nblk));
  unpack_w_to_sb(0, pf_q, pf_s);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  muse_cuda_cp_async_wait<0>();
#endif
  __syncthreads();

  for (int32_t bs = 0; bs < nblk; bs += 4) {
    const int32_t cur = (bs >> 2) & 1;
    const int32_t nxt = cur ^ 1;
    const int32_t blk_cnt = min(4, nblk - bs);
    const bool has_next = (bs + 4 < nblk);
    if (has_next) {
      prefetch_w(bs + 4, pf_q, pf_s);
      load_a_stage(nxt, bs + 4, min(4, nblk - (bs + 4)));
    }

#pragma unroll 1
    for (int32_t sb = 0; sb < blk_cnt; ++sb) {
      uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
      muse_cuda_ldmatrix_x4_b16(a0, a1, a2, a3, &sA[cur][ar_ld][(sb * 2 + k_half_a) ^ (ar_ld & 7)]);
      muse_cuda_ldmatrix_x4_b16(b00, b01, b10, b11, &sB[cur][br_ld][(sb * 2 + k_half_b) ^ (br_ld & 7)]);
#else
      const int32_t sw_g = gid & 7;
      const int32_t cb0 = (sb * 2 + 0) ^ sw_g;
      const int32_t cb1 = (sb * 2 + 1) ^ sw_g;
      a0 = reinterpret_cast<const uint32_t*>(&sA[cur][m_base + gid][cb0])[tid4];
      a1 = reinterpret_cast<const uint32_t*>(&sA[cur][m_base + gid + 8][cb0])[tid4];
      a2 = reinterpret_cast<const uint32_t*>(&sA[cur][m_base + gid][cb1])[tid4];
      a3 = reinterpret_cast<const uint32_t*>(&sA[cur][m_base + gid + 8][cb1])[tid4];
      b00 = reinterpret_cast<const uint32_t*>(&sB[cur][n_base + gid][cb0])[tid4];
      b01 = reinterpret_cast<const uint32_t*>(&sB[cur][n_base + gid][cb1])[tid4];
      b10 = reinterpret_cast<const uint32_t*>(&sB[cur][n_base + 8 + gid][cb0])[tid4];
      b11 = reinterpret_cast<const uint32_t*>(&sB[cur][n_base + 8 + gid][cb1])[tid4];
#endif
      const float xd0 = sAd[cur][m_base + gid][sb];
      const float xd1 = sAd[cur][m_base + gid + 8][sb];
      const float hs00 = sBd[cur][n_base + tid4 * 2 + 0][sb];
      const float hs01 = sBd[cur][n_base + tid4 * 2 + 1][sb];
      const float hs10 = sBd[cur][n_base + 8 + tid4 * 2 + 0][sb];
      const float hs11 = sBd[cur][n_base + 8 + tid4 * 2 + 1][sb];
      int32_t d0[4] = {0, 0, 0, 0};
      int32_t d1[4] = {0, 0, 0, 0};
      muse_cuda_mma_m16n8k32_s32_s8(d0, a0, a1, a2, a3, b00, b01, d0);
      muse_cuda_mma_m16n8k32_s32_s8(d1, a0, a1, a2, a3, b10, b11, d1);
      acc[0][0] = fmaf(hs00 * xd0, static_cast<float>(d0[0]), acc[0][0]);
      acc[0][1] = fmaf(hs01 * xd0, static_cast<float>(d0[1]), acc[0][1]);
      acc[0][2] = fmaf(hs00 * xd1, static_cast<float>(d0[2]), acc[0][2]);
      acc[0][3] = fmaf(hs01 * xd1, static_cast<float>(d0[3]), acc[0][3]);
      acc[1][0] = fmaf(hs10 * xd0, static_cast<float>(d1[0]), acc[1][0]);
      acc[1][1] = fmaf(hs11 * xd0, static_cast<float>(d1[1]), acc[1][1]);
      acc[1][2] = fmaf(hs10 * xd1, static_cast<float>(d1[2]), acc[1][2]);
      acc[1][3] = fmaf(hs11 * xd1, static_cast<float>(d1[3]), acc[1][3]);
    }

    if (has_next) {
      unpack_w_to_sb(nxt, pf_q, pf_s);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      muse_cuda_cp_async_wait<0>();
#endif
      __syncthreads();
    }
  }

#pragma unroll
  for (int32_t t = 0; t < 2; ++t) {
    muse_cuda_store_m16n8(y, M, N, m_base, wg_n + n_base + t * 8, gid, tid4, acc[t], add_res);
  }
}
#else
// AMD gfx1151: keep proven N_TILE=64, 2x4 waves (256 threads) — avoids doubling
// sA traffic and halving waves/WG on 40-CU Strix Halo.
// Grid: ((N + 63) / 64, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256, 2) k_muse_mxfp4_wmma32_int8(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  muse_mxfp4_wmma_int8_body<32>(w_qs, w_sc, sc_stride, x_qs, x_qd, y, M, N, K, add_res);
}
#endif

// 100% Lossless Exact-x2 INT8 MXFP4 64x128 WMMA GEMM (M > 16, Prefill!).
// k_nc_q8_iu8_wmma64 architecture:
//   - 64 x 128 tile (2x4 waves = 32x32 per wave, 256 threads, __launch_bounds__(256, 2))
//   - XOR-swizzled uint4 LDS: sA[64][4] (4 KiB) + sB[128][4] (8 KiB) + sAd/sBd (1.5 KiB) = 13.5 KiB!
//   - MXFP4 weights unpacked ONCE per 64x128x64 tile while staging sB (0 unpacking inside MMA loop!)
//   - kGroupN=18 L2 super-tiling + b0_stagger + double-buffered global prefetch
//   - #pragma unroll 1 on sb loop for high occupancy (<= 128 VGPRs on gfx1151, 2+ WGs/CU)
// Grid: ((N + 127) / 128, (M + 63) / 64, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256, 2) k_muse_mxfp4_wmma64_int8(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  constexpr int32_t kGroupN = 18;
  const int32_t n_tiles_n = static_cast<int32_t>(gridDim.x);
  const int32_t n_tiles_m = static_cast<int32_t>(gridDim.y);
  const int32_t lin = static_cast<int32_t>(blockIdx.y) * n_tiles_n + static_cast<int32_t>(blockIdx.x);
  const int32_t super_n_size = n_tiles_m * kGroupN;
  const int32_t g_idx = lin / super_n_size;
  const int32_t rem = lin - g_idx * super_n_size;
  const int32_t gn_start = g_idx * kGroupN;
  const int32_t gn_len = min(kGroupN, n_tiles_n - gn_start);
  const int32_t m_tile = rem / gn_len;
  const int32_t n_tile = gn_start + (rem - m_tile * gn_len);

  const int32_t tile_n = n_tile * 128;
  const int32_t tile_m = m_tile * 64;
  if (tile_n >= N || tile_m >= M) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
#if defined(__CUDACC__)
  const int32_t wave = tid >> 5;
#else
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
#endif
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 32;  // 0 or 32
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96
  const int32_t nblk = K >> 5;

  // XOR-swizzled uint4 tiles: 13.5 KiB total, 0 LDS bank conflicts, unpacked ONCE per tile!
  __shared__ uint4 sA[64][4];
  __shared__ uint4 sB[128][4];
  __shared__ float sAd[64][2];
  __shared__ float sBd[128][2];

  // Staging indices: 256 threads = 64 rows x 4 uint4 for sA; 128 rows x 2 blocks (32 nibbles each) for sB
  const int32_t r0 = tid >> 2;         // 0..63
  const int32_t c4 = tid & 3;          // 0..3
  const int32_t st_sw = c4 ^ (r0 & 3);
  const int32_t sub_b = c4 >> 1;       // 0..1
  const int32_t gm = tile_m + r0;

  const int32_t ad_r = tid >> 1;       // 0..63 (for tid < 128)
  const int32_t ad_sb = tid & 1;       // 0..1
  const int32_t bd_r = tid >> 1;       // 0..127
  const int32_t bd_sb = tid & 1;       // 0..1
  const int32_t gn = tile_n + bd_r;
  const uint4* w_ptr = (gn < N)
      ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(gn) * nblk * 16u) : nullptr;
  const uint8_t* ws_ptr = (gn < N) ? (w_sc + static_cast<size_t>(gn) * sc_stride) : nullptr;

#if defined(__CUDACC__)
  const int32_t b0_stagger = 0;
#else
  const int32_t b0_stagger = muse_wmma_b0_stagger(nblk, n_tile);
#endif

  auto fetch_tile = [&](int32_t bs, uint4& xa, uint4& wb, float& ad_v, uint8_t& bsc_v) __attribute__((always_inline)) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t blk_cnt = min(2, nblk - b0);
    const int32_t k0 = b0 << 5;
    xa = (gm < M && sub_b < blk_cnt)
        ? *reinterpret_cast<const uint4*>(x_qs + static_cast<size_t>(gm) * K + k0 + (c4 << 4))
        : make_uint4(0u, 0u, 0u, 0u);
    if (w_ptr && bd_sb < blk_cnt) {
      wb = muse_ld_cs_v4_u32(&w_ptr[b0 + bd_sb]);
      bsc_v = muse_ld_cs_u8(&ws_ptr[b0 + bd_sb]);
    } else {
      wb = make_uint4(0u, 0u, 0u, 0u);
      bsc_v = 0u;
    }
    ad_v = (tid < 128 && (tile_m + ad_r) < M && ad_sb < blk_cnt)
        ? x_qd[static_cast<size_t>(tile_m + ad_r) * nblk + b0 + ad_sb]
        : 0.0f;
  };

#if defined(__CUDACC__)
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  float acc[2][4][4];
#pragma unroll
  for (int32_t m = 0; m < 2; ++m) {
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      acc[m][t][0] = 0.f; acc[m][t][1] = 0.f; acc[m][t][2] = 0.f; acc[m][t][3] = 0.f;
    }
  }
#else
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 3;
  f32_vec8_t acc[2][2];
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }
  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };
#endif

  uint4 xa, wb;
  float ad_v;
  uint8_t bsc_v;
  if (nblk > 0) fetch_tile(0, xa, wb, ad_v, bsc_v);

  for (int32_t bs = 0; bs < nblk; bs += 2) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t blk_cnt = min(2, nblk - b0);

    sA[r0][st_sw] = xa;
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
    muse_unpack_mxfp4x8_i8x2(wb.x, u0, u1);
    muse_unpack_mxfp4x8_i8x2(wb.y, u2, u3);
    muse_unpack_mxfp4x8_i8x2(wb.z, u4, u5);
    muse_unpack_mxfp4x8_i8x2(wb.w, u6, u7);
    sB[bd_r][(bd_sb * 2 + 0) ^ (bd_r & 3)] = make_uint4(u0, u1, u2, u3);
    sB[bd_r][(bd_sb * 2 + 1) ^ (bd_r & 3)] = make_uint4(u4, u5, u6, u7);
    if (tid < 128) sAd[ad_r][ad_sb] = ad_v;
    sBd[bd_r][bd_sb] = dev_mxfp4_half_scale(bsc_v);
    __syncthreads();

    if (bs + 2 < nblk) {
      fetch_tile(bs + 2, xa, wb, ad_v, bsc_v);
    }

#pragma unroll 1
    for (int32_t sb = 0; sb < blk_cnt; ++sb) {
#if defined(__CUDACC__)
      const int32_t sw_g = gid & 3;
      const int32_t cb0 = (sb * 2 + 0) ^ sw_g;
      const int32_t cb1 = (sb * 2 + 1) ^ sw_g;
      uint32_t b0_w[4], b1_w[4];
      float hs0[4], hs1[4];
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t n_base = wn + t * 8;
        const int32_t lr = n_base + gid;  // (n_base & 3) == 0 -> (lr & 3) == sw_g!
        hs0[t] = sBd[n_base + tid4 * 2 + 0][sb];
        hs1[t] = sBd[n_base + tid4 * 2 + 1][sb];
        b0_w[t] = reinterpret_cast<const uint32_t*>(&sB[lr][cb0])[tid4];
        b1_w[t] = reinterpret_cast<const uint32_t*>(&sB[lr][cb1])[tid4];
      }
#pragma unroll
      for (int32_t m = 0; m < 2; ++m) {
        const int32_t mr0 = wm + m * 16 + gid;  // (mr0 & 3) == sw_g, ((mr0 + 8) & 3) == sw_g!
        const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sA[mr0][cb0])[tid4];
        const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sA[mr0 + 8][cb0])[tid4];
        const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sA[mr0][cb1])[tid4];
        const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sA[mr0 + 8][cb1])[tid4];
        const float xd0 = sAd[mr0][sb];
        const float xd1 = sAd[mr0 + 8][sb];
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          int32_t d[4] = {0, 0, 0, 0};
          muse_cuda_mma_m16n8k32_s32_s8(d, a0, a1, a2, a3, b0_w[t], b1_w[t], d);
          acc[m][t][0] = fmaf(hs0[t] * xd0, static_cast<float>(d[0]), acc[m][t][0]);
          acc[m][t][1] = fmaf(hs1[t] * xd0, static_cast<float>(d[1]), acc[m][t][1]);
          acc[m][t][2] = fmaf(hs0[t] * xd1, static_cast<float>(d[2]), acc[m][t][2]);
          acc[m][t][3] = fmaf(hs1[t] * xd1, static_cast<float>(d[3]), acc[m][t][3]);
        }
      }
#else
      const int32_t c_lo = (sb * 2 + 0) ^ sw_l;
      const int32_t c_hi = (sb * 2 + 1) ^ sw_l;
      i32_vec8_t z00 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t z01 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t z10 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t z11 = {0, 0, 0, 0, 0, 0, 0, 0};
      {
        const i32_vec4_t b0 = to_i32x4(sB[wn +  0 + l16][c_lo]);
        const i32_vec4_t b1 = to_i32x4(sB[wn + 16 + l16][c_lo]);
        const i32_vec4_t a0 = to_i32x4(sA[wm +  0 + l16][c_lo]);
        const i32_vec4_t a1 = to_i32x4(sA[wm + 16 + l16][c_lo]);
        __builtin_amdgcn_sched_barrier(0);
        z00 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b0, z00);
        z01 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b1, z01);
        z10 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b0, z10);
        z11 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b1, z11);
      }
      {
        const i32_vec4_t b0 = to_i32x4(sB[wn +  0 + l16][c_hi]);
        const i32_vec4_t b1 = to_i32x4(sB[wn + 16 + l16][c_hi]);
        const i32_vec4_t a0 = to_i32x4(sA[wm +  0 + l16][c_hi]);
        const i32_vec4_t a1 = to_i32x4(sA[wm + 16 + l16][c_hi]);
        z00 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b0, z00);
        z01 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b1, z01);
        z10 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b0, z10);
        z11 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b1, z11);
        __builtin_amdgcn_sched_barrier(0);
      }
      const float hs0 = sBd[wn +  0 + l16][sb];
      const float hs1 = sBd[wn + 16 + l16][sb];
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const float xd0 = sAd[wm +  0 + kps::keel::gpu_compat::wmma_row_off(lhi, k)][sb];
        const float xd1 = sAd[wm + 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k)][sb];
        acc[0][0][k] = fmaf(hs0 * xd0, static_cast<float>(z00[k]), acc[0][0][k]);
        acc[0][1][k] = fmaf(hs1 * xd0, static_cast<float>(z01[k]), acc[0][1][k]);
        acc[1][0][k] = fmaf(hs0 * xd1, static_cast<float>(z10[k]), acc[1][0][k]);
        acc[1][1][k] = fmaf(hs1 * xd1, static_cast<float>(z11[k]), acc[1][1][k]);
      }
#endif
    }
    __syncthreads();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t m = 0; m < 2; ++m) {
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      muse_cuda_store_m16n8(y, M, N, tile_m + wm + m * 16, tile_n + wn + t * 8, gid, tid4, acc[m][t], add_res);
    }
  }
#else
#pragma unroll
  for (int32_t j = 0; j < 2; ++j) {
    const int32_t out_n = tile_n + wn + j * 16 + l16;
    if (out_n >= N) continue;
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t out_m = tile_m + wm + i * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k);
        if (out_m < M) {
          float& dst = y[static_cast<size_t>(out_m) * N + out_n];
          dst = add_res ? (dst + acc[i][j][k]) : acc[i][j][k];
        }
      }
    }
  }
#endif
}

// 100% Lossless Exact-x2 INT8 MXFP4 128x64x64 WMMA GEMM (M >= 128, Prefill!).
// Doubles weight reuse across M (128 M-rows per tile, only 64 N-rows to unpack!),
// 13.5 KiB XOR-swizzled LDS (4+ WGs/CU LDS), kGroupN=36 L2 super-tiling (+14-59% vs 64x128).
// Grid: ((N + 63) / 64, (M + 127) / 128, 1), Block: 256.
#if defined(__CUDACC__)
extern "C" __global__ void __launch_bounds__(256, 2) k_muse_mxfp4_wmma128x64_int8(
#else
extern "C" __global__ void __launch_bounds__(256, 3) k_muse_mxfp4_wmma128x64_int8(
#endif
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  constexpr int32_t kGroupN = 36;
  const int32_t n_tiles_n = static_cast<int32_t>(gridDim.x);
  const int32_t n_tiles_m = static_cast<int32_t>(gridDim.y);
  const int32_t lin = static_cast<int32_t>(blockIdx.y) * n_tiles_n + static_cast<int32_t>(blockIdx.x);
  const int32_t super_n_size = n_tiles_m * kGroupN;
  const int32_t g_idx = lin / super_n_size;
  const int32_t rem = lin - g_idx * super_n_size;
  const int32_t gn_start = g_idx * kGroupN;
  const int32_t gn_len = min(kGroupN, n_tiles_n - gn_start);
  const int32_t m_tile = rem / gn_len;
  const int32_t n_tile = gn_start + (rem - m_tile * gn_len);

  const int32_t tile_n = n_tile * 64;
  const int32_t tile_m = m_tile * 128;
  if (tile_n >= N || tile_m >= M) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
#if defined(__CUDACC__)
  const int32_t wave = tid >> 5;
#else
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
#endif
  const int32_t lane = tid & 31;
  // 4x2 waves -> 32x32 per wave (2x2 tiles on AMD, 2x4 on CUDA)
  const int32_t wm = (wave >> 1) * 32;  // 0, 32, 64, 96
  const int32_t wn = (wave & 1) * 32;   // 0, 32
  const int32_t nblk = K >> 5;

  __shared__ uint4 sA[128][4];
  __shared__ uint4 sB[64][4];
  __shared__ float sAd[128][2];
  __shared__ float sBd[64][2];

  const int32_t ar = tid >> 2;         // 0..63 (2 passes -> 128 rows)
  const int32_t ac = tid & 3;          // 0..3
  const int32_t ab = ac >> 1;          // 0..1
  const int32_t br = tid >> 1;         // 0..127 (for sAd; tid < 128 -> 0..63 for sB/sBd)
  const int32_t bc = tid & 1;          // 0..1

  const int8_t* x_ptr0 = (tile_m + ar < M) ? (x_qs + static_cast<size_t>(tile_m + ar) * K + (ac << 4)) : nullptr;
  const int8_t* x_ptr1 = (tile_m + 64 + ar < M) ? (x_qs + static_cast<size_t>(tile_m + 64 + ar) * K + (ac << 4)) : nullptr;
  const float* xd_ptr = (tile_m + br < M) ? (x_qd + static_cast<size_t>(tile_m + br) * nblk + bc) : nullptr;
  const uint8_t* w_ptr = (tid < 128 && tile_n + br < N)
      ? (w_qs + static_cast<size_t>(tile_n + br) * nblk * 16u + (bc << 4)) : nullptr;
  const uint8_t* ws_ptr = (tid < 128 && tile_n + br < N)
      ? (w_sc + static_cast<size_t>(tile_n + br) * sc_stride + bc) : nullptr;

#if defined(__CUDACC__)
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  float acc[2][4][4];
#pragma unroll
  for (int32_t m = 0; m < 2; ++m) {
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      acc[m][t][0] = 0.f; acc[m][t][1] = 0.f; acc[m][t][2] = 0.f; acc[m][t][3] = 0.f;
    }
  }
#else
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 3;
  f32_vec8_t acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };
#endif

  uint4 va0 = make_uint4(0u, 0u, 0u, 0u), va1 = make_uint4(0u, 0u, 0u, 0u), vb = make_uint4(0u, 0u, 0u, 0u);
  float vad = 0.f;
  uint8_t vbd = 0u;
  auto fetch_tile = [&](int32_t b0) __attribute__((always_inline)) {
    const int32_t k0 = b0 << 5;
    const bool a_ok = ((b0 + ab) < nblk);
    va0 = (x_ptr0 && a_ok) ? *reinterpret_cast<const uint4*>(x_ptr0 + k0) : make_uint4(0u, 0u, 0u, 0u);
    va1 = (x_ptr1 && a_ok) ? *reinterpret_cast<const uint4*>(x_ptr1 + k0) : make_uint4(0u, 0u, 0u, 0u);
    vad = (xd_ptr && (b0 + bc) < nblk) ? xd_ptr[b0] : 0.f;
    if (w_ptr && (b0 + bc) < nblk) {
      vb = muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(w_ptr + (b0 << 4)));
      vbd = muse_ld_cs_u8(ws_ptr + b0);
    } else {
      vb = make_uint4(0u, 0u, 0u, 0u);
      vbd = 0u;
    }
  };
  if (nblk > 0) fetch_tile(0);

#pragma unroll 1
  for (int32_t b0 = 0; b0 < nblk; b0 += 2) {
    const int32_t blk_cnt = min(2, nblk - b0);
    sA[ar][ac ^ (ar & 3)] = va0;
    sA[64 + ar][ac ^ ((64 + ar) & 3)] = va1;
    sAd[br][bc] = vad;
    if (tid < 128) {
      uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
      muse_unpack_mxfp4x8_i8x2(vb.x, u0, u1);
      muse_unpack_mxfp4x8_i8x2(vb.y, u2, u3);
      muse_unpack_mxfp4x8_i8x2(vb.z, u4, u5);
      muse_unpack_mxfp4x8_i8x2(vb.w, u6, u7);
      sB[br][(bc * 2 + 0) ^ (br & 3)] = make_uint4(u0, u1, u2, u3);
      sB[br][(bc * 2 + 1) ^ (br & 3)] = make_uint4(u4, u5, u6, u7);
      sBd[br][bc] = dev_mxfp4_half_scale(vbd);
    }
    __syncthreads();
    if (b0 + 2 < nblk) fetch_tile(b0 + 2);

#pragma unroll 1
    for (int32_t sb = 0; sb < blk_cnt; ++sb) {
#if defined(__CUDACC__)
      const int32_t sw_g = gid & 3;
      const int32_t cb0 = (sb * 2 + 0) ^ sw_g;
      const int32_t cb1 = (sb * 2 + 1) ^ sw_g;
      uint32_t b0_w[4], b1_w[4];
      float hs0[4], hs1[4];
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t nr0 = wn + t * 8;
        b0_w[t] = reinterpret_cast<const uint32_t*>(&sB[nr0 + gid][cb0])[tid4];
        b1_w[t] = reinterpret_cast<const uint32_t*>(&sB[nr0 + gid][cb1])[tid4];
        hs0[t] = sBd[nr0 + tid4 * 2 + 0][sb];
        hs1[t] = sBd[nr0 + tid4 * 2 + 1][sb];
      }
#pragma unroll
      for (int32_t m = 0; m < 2; ++m) {
        const int32_t mr0 = wm + m * 16 + gid;
        const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sA[mr0][cb0])[tid4];
        const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sA[mr0 + 8][cb0])[tid4];
        const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sA[mr0][cb1])[tid4];
        const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sA[mr0 + 8][cb1])[tid4];
        const float xd0 = sAd[mr0][sb];
        const float xd1 = sAd[mr0 + 8][sb];
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          int32_t d[4] = {0, 0, 0, 0};
          muse_cuda_mma_m16n8k32_s32_s8(d, a0, a1, a2, a3, b0_w[t], b1_w[t], d);
          acc[m][t][0] = fmaf(hs0[t] * xd0, static_cast<float>(d[0]), acc[m][t][0]);
          acc[m][t][1] = fmaf(hs1[t] * xd0, static_cast<float>(d[1]), acc[m][t][1]);
          acc[m][t][2] = fmaf(hs0[t] * xd1, static_cast<float>(d[2]), acc[m][t][2]);
          acc[m][t][3] = fmaf(hs1[t] * xd1, static_cast<float>(d[3]), acc[m][t][3]);
        }
      }
#else
      const int32_t c_lo = (sb * 2 + 0) ^ sw_l;
      const int32_t c_hi = (sb * 2 + 1) ^ sw_l;
      i32_vec8_t z00 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t z01 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t z10 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t z11 = {0, 0, 0, 0, 0, 0, 0, 0};
      {
        const i32_vec4_t a0 = to_i32x4(sA[wm +  0 + l16][c_lo]);
        const i32_vec4_t a1 = to_i32x4(sA[wm + 16 + l16][c_lo]);
        const i32_vec4_t b0_ = to_i32x4(sB[wn +  0 + l16][c_lo]);
        const i32_vec4_t b1_ = to_i32x4(sB[wn + 16 + l16][c_lo]);
        z00 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b0_, z00);
        z01 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b1_, z01);
        z10 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b0_, z10);
        z11 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b1_, z11);
      }
      {
        const i32_vec4_t a0 = to_i32x4(sA[wm +  0 + l16][c_hi]);
        const i32_vec4_t a1 = to_i32x4(sA[wm + 16 + l16][c_hi]);
        const i32_vec4_t b0_ = to_i32x4(sB[wn +  0 + l16][c_hi]);
        const i32_vec4_t b1_ = to_i32x4(sB[wn + 16 + l16][c_hi]);
        z00 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b0_, z00);
        z01 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b1_, z01);
        z10 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b0_, z10);
        z11 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b1_, z11);
      }
      __builtin_amdgcn_sched_barrier(0);
      const float wd0 = sBd[wn +  0 + l16][sb];
      const float wd1 = sBd[wn + 16 + l16][sb];
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const float ad0 = sAd[wm +  0 + kps::keel::gpu_compat::wmma_row_off(lhi, k)][sb];
        const float ad1 = sAd[wm + 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k)][sb];
        acc00[k] = fmaf(ad0 * wd0, static_cast<float>(z00[k]), acc00[k]);
        acc01[k] = fmaf(ad0 * wd1, static_cast<float>(z01[k]), acc01[k]);
        acc10[k] = fmaf(ad1 * wd0, static_cast<float>(z10[k]), acc10[k]);
        acc11[k] = fmaf(ad1 * wd1, static_cast<float>(z11[k]), acc11[k]);
      }
#endif
    }
    __syncthreads();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t m = 0; m < 2; ++m) {
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      muse_cuda_store_m16n8(y, M, N, tile_m + wm + m * 16, tile_n + wn + t * 8, gid, tid4, acc[m][t], add_res);
    }
  }
#else
  const int32_t n0 = tile_n + wn + l16;
  const int32_t n1 = n0 + 16;
  if (n0 < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t m0 = tile_m + wm + kps::keel::gpu_compat::wmma_row_off(lhi, k);
      const int32_t m1 = m0 + 16;
      if (m0 < M) {
        float& d0 = y[static_cast<size_t>(m0) * N + n0];
        d0 = add_res ? (d0 + acc00[k]) : acc00[k];
      }
      if (m1 < M) {
        float& d1 = y[static_cast<size_t>(m1) * N + n0];
        d1 = add_res ? (d1 + acc10[k]) : acc10[k];
      }
    }
  }
  if (n1 < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t m0 = tile_m + wm + kps::keel::gpu_compat::wmma_row_off(lhi, k);
      const int32_t m1 = m0 + 16;
      if (m0 < M) {
        float& d0 = y[static_cast<size_t>(m0) * N + n1];
        d0 = add_res ? (d0 + acc01[k]) : acc01[k];
      }
      if (m1 < M) {
        float& d1 = y[static_cast<size_t>(m1) * N + n1];
        d1 = add_res ? (d1 + acc11[k]) : acc11[k];
      }
    }
  }
#endif
}

// Where an int8 kernel finds Q8 weight bytes. A positive d_stride is the row-major [N, K] layout.
// On AMD a negative d_stride marks 64-row x 128-byte tiles ([N/64][K/128][64][128]): a workgroup
// then streams one contiguous 8 KiB run per 4-block step instead of touching 64 separate pages.
struct MuseQ8Walk {
  const uint8_t* w_qs;
  int32_t K;
  bool tiled;

  __device__ __forceinline__ const uint4* row(int32_t gr) const noexcept {
    const size_t byte = tiled ? muse_q8::tile_row_offset(gr, K) : (static_cast<size_t>(gr) * K);
    return reinterpret_cast<const uint4*>(w_qs + byte);
  }
  // uint4 offset of 32-byte block b from its row pointer.
  __device__ __forceinline__ int32_t at(int32_t b) const noexcept {
    return tiled ? (((b >> 2) << 9) + ((b & 3) << 1)) : (b << 1);
  }
};

__device__ __forceinline__ MuseQ8Walk muse_q8_walk(const uint8_t* w_qs, int32_t K, int32_t& d_stride) noexcept {
#if defined(__CUDACC__)
  return MuseQ8Walk{w_qs, K, false};
#else
  const bool tiled = d_stride < 0;
  if (tiled) d_stride = -d_stride;
  return MuseQ8Walk{w_qs, K, tiled};
#endif
}

#if !defined(__CUDACC__)
// One wave of the tiled M=1 GEMV: 4 rows x 8 lanes, so every load is one contiguous 512-byte run.
__device__ __forceinline__ void muse_q8_0_gemv_m1_tiled(
    const uint8_t* __restrict__ w_qs, const uint16_t* __restrict__ w_d, int32_t d_stride,
    const int8_t* __restrict__ x_qs, const float* __restrict__ x_qd, float* __restrict__ y,
    int32_t N, int32_t K, int32_t add_res, int32_t n0, int32_t lane) noexcept {
  const int32_t row = n0 + (lane >> 3);
  if (n0 >= N) return;
  const int32_t c16 = lane & 7;  // 16-byte column inside the row's 128 bytes
  const uint4* wq = MuseQ8Walk{w_qs, K, true}.row(row) + c16;
  const uint16_t* wd = w_d + static_cast<size_t>(row) * d_stride + (c16 >> 1);
  const uint4* xq = reinterpret_cast<const uint4*>(x_qs) + c16;
  const float* xd = x_qd + (c16 >> 1);
  const int32_t n128 = K >> 7;
  // Neighbouring tiles start at different columns so they do not all pull on one memory channel.
  const int32_t k0 = ((n0 >> 6) * 5) % n128;
  float acc = 0.0f;
  auto run = [&](int32_t beg, int32_t end) __attribute__((always_inline)) {
#pragma unroll 4
    for (int32_t k = beg; k < end; ++k) {
      const float d = dev_f16_to_f32(wd[k << 2]) * xd[k << 2];
      acc = fmaf(d, static_cast<float>(muse_sdot16(wq[static_cast<size_t>(k) << 9], xq[k << 3])), acc);
    }
  };
  run(k0, n128);
  run(0, k0);
  acc += __shfl_xor(acc, 4, 8);
  acc += __shfl_xor(acc, 2, 8);
  acc += __shfl_xor(acc, 1, 8);
  if (c16 == 0) y[row] = add_res ? (y[row] + acc) : acc;
}
#endif

// Streaming Q8_0 SOA x Q8_1 M=1 GEMV (for 1.43 GB lm_head [202048, 6656]!).
// CUDA: ld.global.cs.v4.u32 streaming loads + __dp4a; gfx1151: N-staggered v_dot4_i32_i8.
// Grid: ((N + 7) / 8, 1, 1), Block: 128 (4 waves x 2 rows/wave = 8 rows/WG).
extern "C" __global__ void __launch_bounds__(128) k_muse_q8_0_gemv_m1_q8(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wave_gid = static_cast<int32_t>(blockIdx.x) * 4 + wave;
#if !defined(__CUDACC__)
  if (d_stride < 0) {
    muse_q8_0_gemv_m1_tiled(w_qs, w_d, -d_stride, x_qs, x_qd, y, N, K, add_res, wave_gid * 4, lane);
    return;
  }
#endif
  const int32_t n0 = wave_gid * 2;
  if (n0 >= N) return;
  const bool has1 = (n0 + 1 < N);

  const int32_t nblk = K >> 5;
  const uint4* wq0 = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(n0) * K);
  const uint4* wq1 = has1 ? (wq0 + (static_cast<size_t>(K) >> 4)) : wq0;
  const uint16_t* wd0 = w_d + static_cast<size_t>(n0) * d_stride;
  const uint16_t* wd1 = has1 ? (wd0 + d_stride) : wd0;
  const uint4* xq = reinterpret_cast<const uint4*>(x_qs);
  const int32_t blk_off = lane >> 1;  // 0..15 (16 Q8 blocks = 512B coalesced)
  const int32_t half = lane & 1;      // 0..1  (16 int8s = 1 uint4 load)

  float a0 = 0.0f, a1 = 0.0f;
#if !defined(__CUDACC__)
#if !ANNUL_AMD_GFX12
  if ((nblk & 15) == 0 && nblk >= 32) {
    const int32_t b_start = dev_q8_gemv_b_start(nblk, wave_gid);
#else
  if (nblk >= 128 && (nblk & 15) == 0) {
    const int32_t b_start = (wave_gid & 7) << 4;
#endif
    auto step1 = [&](int32_t b) __attribute__((always_inline)) {
      const int32_t idx16 = (b << 1) + half;
      const uint4 q0 = wq0[idx16];
      const uint4 q1 = wq1[idx16];
      const uint4 xv = xq[idx16];
      const float xs = x_qd[b];
      const float d0 = dev_f16_to_f32(wd0[b]) * xs;
      const float d1 = dev_f16_to_f32(wd1[b]) * xs;
      a0 = fmaf(d0, static_cast<float>(muse_sdot16(q0, xv)), a0);
      a1 = fmaf(d1, static_cast<float>(muse_sdot16(q1, xv)), a1);
    };
    int32_t b = b_start + blk_off;
#pragma unroll 1
    for (; b + 16 < nblk; b += 32) {
      step1(b);
      step1(b + 16);
    }
    if (b < nblk) step1(b);
    b = blk_off;
#pragma unroll 1
    for (; b + 16 < b_start; b += 32) {
      step1(b);
      step1(b + 16);
    }
    if (b < b_start) step1(b);
  } else
#endif
  {
    int32_t b = blk_off;
#pragma unroll 1
    for (; b + 16 < nblk; b += 32) {
      const int32_t i0 = (b << 1) + half;
      const int32_t i1 = ((b + 16) << 1) + half;
      const uint4 q0a = muse_ld_cs_v4_u32(&wq0[i0]);
      const uint4 q1a = muse_ld_cs_v4_u32(&wq1[i0]);
      const uint4 xva = xq[i0];
      const uint4 q0b = muse_ld_cs_v4_u32(&wq0[i1]);
      const uint4 q1b = muse_ld_cs_v4_u32(&wq1[i1]);
      const uint4 xvb = xq[i1];
      const float xsa = x_qd[b];
      const float d0a = dev_f16_to_f32(muse_ld_cs_u16(&wd0[b])) * xsa;
      const float d1a = dev_f16_to_f32(muse_ld_cs_u16(&wd1[b])) * xsa;
      const float xsb = x_qd[b + 16];
      const float d0b = dev_f16_to_f32(muse_ld_cs_u16(&wd0[b + 16])) * xsb;
      const float d1b = dev_f16_to_f32(muse_ld_cs_u16(&wd1[b + 16])) * xsb;
      a0 = fmaf(d0a, static_cast<float>(muse_sdot16(q0a, xva)), a0);
      a1 = fmaf(d1a, static_cast<float>(muse_sdot16(q1a, xva)), a1);
      a0 = fmaf(d0b, static_cast<float>(muse_sdot16(q0b, xvb)), a0);
      a1 = fmaf(d1b, static_cast<float>(muse_sdot16(q1b, xvb)), a1);
    }
    for (; b < nblk; b += 16) {
      const int32_t idx16 = (b << 1) + half;
      const uint4 q0 = muse_ld_cs_v4_u32(&wq0[idx16]);
      const uint4 q1 = muse_ld_cs_v4_u32(&wq1[idx16]);
      const uint4 xv = xq[idx16];
      const float xs = x_qd[b];
      const float d0 = dev_f16_to_f32(muse_ld_cs_u16(&wd0[b])) * xs;
      const float d1 = dev_f16_to_f32(muse_ld_cs_u16(&wd1[b])) * xs;
      a0 = fmaf(d0, static_cast<float>(muse_sdot16(q0, xv)), a0);
      a1 = fmaf(d1, static_cast<float>(muse_sdot16(q1, xv)), a1);
    }
  }
  a0 = muse_wave_sum(a0);
  a1 = muse_wave_sum(a1);
  if (lane == 0) {
    y[n0] = add_res ? (y[n0] + a0) : a0;
    if (has1) y[n0 + 1] = add_res ? (y[n0 + 1] + a1) : a1;
  }
}

#if !defined(__CUDACC__)
// The part of a multiplier's row that this thread holds. gfx12 gives a thread eight of the sixteen columns, so it loads
// those eight only. They stand in both halves, and the pick inside the multiply folds away.
__device__ __forceinline__ kps::keel::gpu_compat::i32_vec4_t muse_wmma_row_i8(const uint32_t* row) noexcept {
#if ANNUL_AMD_GFX12
  const uint32_t* mine = row + ((threadIdx.x & 31u) >> 4) * 2u;
  const int32_t lo = static_cast<int32_t>(mine[0]), hi = static_cast<int32_t>(mine[1]);
  return {lo, hi, lo, hi};
#else
  return {static_cast<int32_t>(row[0]), static_cast<int32_t>(row[1]), static_cast<int32_t>(row[2]), static_cast<int32_t>(row[3])};
#endif
}
__device__ __forceinline__ kps::keel::gpu_compat::i32_vec4_t muse_wmma_row_i8(const uint4& row) noexcept {
  return muse_wmma_row_i8(reinterpret_cast<const uint32_t*>(&row));
}
// The same for a row of sixteen half floats: `own` is the eight this thread holds, on gfx12.
__device__ __forceinline__ kps::keel::gpu_compat::fp16_vec16_t muse_wmma_row_f16_own(const uint4& own) noexcept {
  const uint4 both[2] = {own, own};
  kps::keel::gpu_compat::fp16_vec16_t out;
  __builtin_memcpy(&out, both, 32);
  return out;
}
__device__ __forceinline__ kps::keel::gpu_compat::fp16_vec16_t muse_wmma_row_f16(const uint16_t* row) noexcept {
#if ANNUL_AMD_GFX12
  return muse_wmma_row_f16_own(reinterpret_cast<const uint4*>(row)[(threadIdx.x & 31u) >> 4]);
#else
  kps::keel::gpu_compat::fp16_vec16_t out;
  __builtin_memcpy(&out, row, 32);
  return out;
#endif
}
#endif

// 100% Lossless INT8 Tensor Core / WMMA Q8_0 SOA x Q8_1 GEMM (M_TILE=16: 16x64/128t; M_TILE=32: 32x64/256t).
// N_tile = 64, 10.75-13.0 KiB XOR-swizzled uint4 LDS, 4 blocks/tile, 8-channel b0_stagger.
// Grid: ((N + 63) / 64, 1, 1).
template <int32_t M_TILE, bool kStrided = false>
__device__ __forceinline__ void muse_q8_0_wmma_int8_body(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res,
    int32_t dst_col_off = 0,
    int32_t dst_stride = 0) {
  static_assert(M_TILE == 16 || M_TILE == 32, "M_TILE must be 16 or 32");
  constexpr int32_t Q_PASSES = (M_TILE == 16) ? 4 : 2;
  constexpr int32_t D_PASSES = (M_TILE == 16) ? 2 : 1;
  constexpr int32_t D_ROWS_PER_PASS = (M_TILE == 16) ? 32 : 64;

  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t wg_m = static_cast<int32_t>(blockIdx.y) * M_TILE;
  if (wg_n >= N || wg_m >= M || M <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t nblk = K >> 5;

  // XOR-swizzled uint4 LDS: 10.75 KiB (M16) or 13.0 KiB (M32), 0 bank conflicts, ds_read/write_b128!
  __shared__ uint4 sA[M_TILE][8];
  __shared__ uint4 sB[64][8];
#if defined(__CUDACC__)
  __shared__ float sAd[M_TILE][4];
#else
  alignas(32) __shared__ float sAd[4][M_TILE];  // a wave's eight rows of one block stand together: two loads, not eight
#endif
  __shared__ uint16_t sD[64][4];

  const int32_t wr8 = tid >> 3;  // 0..M_TILE-1 (Q_PASSES -> 64 rows x 8 uint4 = 128B/row!)
  const int32_t wc8 = tid & 7;   // 0..7
  const MuseQ8Walk walk = muse_q8_walk(w_qs, K, d_stride);
  const uint4* wp[Q_PASSES];
#pragma unroll
  for (int32_t p = 0; p < Q_PASSES; ++p) {
    const int32_t gr = wg_n + p * M_TILE + wr8;
    wp[p] = (gr < N) ? walk.row(gr) : nullptr;
  }

  const int32_t wdr = tid >> 2;  // 0..D_ROWS_PER_PASS-1 (D_PASSES -> 64 rows x 4 scales)
  const int32_t wdc = tid & 3;   // 0..3
  const uint16_t* dp[D_PASSES];
#pragma unroll
  for (int32_t p = 0; p < D_PASSES; ++p) {
    const int32_t gr = wg_n + p * D_ROWS_PER_PASS + wdr;
    dp[p] = (gr < N) ? (w_d + static_cast<size_t>(gr) * d_stride) : nullptr;
  }

  const int32_t q4_lim = nblk * 2;
  auto prefetch_q8 = [&](int32_t b0, uint4 q[Q_PASSES], uint16_t ds[D_PASSES]) __attribute__((always_inline)) {
    const int32_t q4_idx = b0 * 2 + wc8;
    const int32_t w4_idx = walk.at(b0) + wc8;
#pragma unroll
    for (int32_t p = 0; p < Q_PASSES; ++p) {
      q[p] = (q4_idx < q4_lim && wp[p]) ? muse_ld_cs_v4_u32(&wp[p][w4_idx]) : make_uint4(0u, 0u, 0u, 0u);
    }
    const int32_t d_idx = b0 + wdc;
#pragma unroll
    for (int32_t p = 0; p < D_PASSES; ++p) {
      ds[p] = (d_idx < nblk && dp[p]) ? muse_ld_cs_u16(&dp[p][d_idx]) : 0u;
    }
  };

#if defined(__CUDACC__)
  const int32_t wave = tid >> 5;
  const int32_t wave_m = (M_TILE == 16) ? 0 : (wave >> 2);
  const int32_t wave_n = (M_TILE == 16) ? wave : (wave & 3);
  const int32_t m_base = wave_m * 16;
  const int32_t blk_beg = 0;
  const int32_t blk_end = nblk;
  const int32_t b0_stagger = 0;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#else
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t wave_m = (M_TILE == 16) ? 0 : (wave >> 2);
  const int32_t wave_n = (M_TILE == 16) ? wave : (wave & 3);
  const int32_t m_base = wave_m * 16;
  // Optional Split-K for narrow N (gridDim.z = k_splits): each slice covers its own block range and
  // writes [k_splits, M, N] partials for k_muse_q8_0_reduce_splitk.
  const int32_t k_splits = kStrided ? static_cast<int32_t>(gridDim.z) : 1;
  const int32_t k_sid = static_cast<int32_t>(blockIdx.z);
  const int32_t k_chunk = (k_splits > 1) ? ((((nblk + 3) >> 2) + k_splits - 1) / k_splits) * 4 : nblk;
  const int32_t blk_beg = min(nblk, k_sid * k_chunk);
  const int32_t blk_end = min(nblk, blk_beg + k_chunk);
  const int32_t b0_stagger = (k_splits > 1) ? 0 : muse_wmma_b0_stagger(nblk, static_cast<int32_t>(blockIdx.x));
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 7;
  const int32_t wn = wave_n * 16;
  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#endif

  const int32_t x_sw = wc8 ^ (wr8 & 7);
  const int32_t a_sb = wc8 >> 1;
  const int32_t xdr = tid >> 2;  // 0..M_TILE-1 (tid < M_TILE * 4)
  const int32_t xdc = tid & 3;
  // The activations of a tile and their scales, fetched a tile ahead with its weights.
  auto fetch_x = [&](int32_t b0, uint4& a, float& ad) __attribute__((always_inline)) {
    const int32_t gm_a = wg_m + wr8, gm_d = wg_m + xdr;
    a = (gm_a < M && a_sb < nblk - b0)
        ? *reinterpret_cast<const uint4*>(x_qs + static_cast<size_t>(gm_a) * K + (b0 << 5) + (wc8 << 4))
        : make_uint4(0u, 0u, 0u, 0u);
    ad = (tid < M_TILE * 4 && gm_d < M && (b0 + xdc) < nblk) ? x_qd[static_cast<size_t>(gm_d) * nblk + b0 + xdc] : 0.0f;
  };

  uint4 pf_q[Q_PASSES];
  uint16_t pf_d[D_PASSES];
  uint4 pf_a = make_uint4(0u, 0u, 0u, 0u);
  float pf_ad = 0.0f;
  if (blk_beg < blk_end) {
    prefetch_q8(blk_beg + b0_stagger, pf_q, pf_d);
    fetch_x(blk_beg + b0_stagger, pf_a, pf_ad);
  }

  for (int32_t bs = blk_beg; bs < blk_end; bs += 4) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t blk_cnt = min(4, nblk - b0);
#pragma unroll
    for (int32_t p = 0; p < Q_PASSES; ++p) {
      const int32_t r = p * M_TILE + wr8;
      sB[r][x_sw] = pf_q[p];
    }
#pragma unroll
    for (int32_t p = 0; p < D_PASSES; ++p) {
      sD[p * D_ROWS_PER_PASS + wdr][wdc] = pf_d[p];
    }

    sA[wr8][x_sw] = pf_a;
    if (tid < M_TILE * 4) {
#if defined(__CUDACC__)
      sAd[xdr][xdc] = pf_ad;
#else
      sAd[xdc][xdr] = pf_ad;
#endif
    }
#if defined(__CUDACC__)
    __syncthreads();
#else
    kps::keel::gpu_compat::lds_barrier();
#endif

    if (bs + 4 < blk_end) {
      int32_t b_next = bs + 4 + b0_stagger;
      if (b_next >= nblk) b_next -= nblk;
      prefetch_q8(b_next, pf_q, pf_d);
      fetch_x(b_next, pf_a, pf_ad);
    }

#pragma unroll 1
    for (int32_t sb = 0; sb < blk_cnt; ++sb) {
#if defined(__CUDACC__)
      const int32_t sw_g = gid & 7;
      const int32_t cb0 = (sb * 2 + 0) ^ sw_g;
      const int32_t cb1 = (sb * 2 + 1) ^ sw_g;
      const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sA[m_base + gid][cb0])[tid4];
      const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sA[m_base + gid + 8][cb0])[tid4];
      const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sA[m_base + gid][cb1])[tid4];
      const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sA[m_base + gid + 8][cb1])[tid4];
      const float xd0 = sAd[m_base + gid][sb];
      const float xd1 = sAd[m_base + gid + 8][sb];
#pragma unroll
      for (int32_t t = 0; t < 2; ++t) {
        const int32_t n_base = wave_n * 16 + t * 8;
        const int32_t lr = n_base + gid;
        const float d_sc0 = dev_f16_to_f32(sD[n_base + tid4 * 2 + 0][sb]);
        const float d_sc1 = dev_f16_to_f32(sD[n_base + tid4 * 2 + 1][sb]);
        const uint32_t b0_w = reinterpret_cast<const uint32_t*>(&sB[lr][cb0])[tid4];
        const uint32_t b1_w = reinterpret_cast<const uint32_t*>(&sB[lr][cb1])[tid4];
        int32_t d[4] = {0, 0, 0, 0};
        muse_cuda_mma_m16n8k32_s32_s8(d, a0, a1, a2, a3, b0_w, b1_w, d);
        acc[t][0] = fmaf(d_sc0 * xd0, static_cast<float>(d[0]), acc[t][0]);
        acc[t][1] = fmaf(d_sc1 * xd0, static_cast<float>(d[1]), acc[t][1]);
        acc[t][2] = fmaf(d_sc0 * xd1, static_cast<float>(d[2]), acc[t][2]);
        acc[t][3] = fmaf(d_sc1 * xd1, static_cast<float>(d[3]), acc[t][3]);
      }
#else
      const int32_t c_lo = (sb * 2 + 0) ^ sw_l;
      const int32_t c_hi = (sb * 2 + 1) ^ sw_l;
      i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
      z0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(
          muse_wmma_row_i8(sA[m_base + l16][c_lo]), muse_wmma_row_i8(sB[wn + l16][c_lo]), z0);
      z0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(
          muse_wmma_row_i8(sA[m_base + l16][c_hi]), muse_wmma_row_i8(sB[wn + l16][c_hi]), z0);
      const float d0 = dev_f16_to_f32(sD[wn + l16][sb]);
#if ANNUL_AMD_GFX12
      const float4* const xd4 = reinterpret_cast<const float4*>(&sAd[sb][m_base + lhi * 8]);
      const float4 xa = xd4[0], xb = xd4[1];
      const float xd[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#else
      float xd[8];
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) xd[k] = sAd[sb][m_base + kps::keel::gpu_compat::wmma_row_off(lhi, k)];
#endif
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) acc0[k] = fmaf(d0 * xd[k], static_cast<float>(z0[k]), acc0[k]);
#endif
    }
#if defined(__CUDACC__)
    __syncthreads();
#else
    kps::keel::gpu_compat::lds_barrier();
#endif
  }

#if defined(__CUDACC__)
  const int32_t out_stride = kStrided ? dst_stride : N;
  const int32_t out_off = kStrided ? dst_col_off : 0;
#pragma unroll
  for (int32_t t = 0; t < 2; ++t) {
    muse_cuda_store_m16n8_strided(
        y, M, N, out_off, out_stride, wg_m + m_base, wg_n + wave_n * 16 + t * 8, gid, tid4, acc[t], add_res);
  }
#else
  const int32_t out_n0 = wg_n + wn + l16;
  const bool to_partials = kStrided && k_splits > 1;
  const int32_t out_stride = (kStrided && !to_partials) ? dst_stride : N;
  const int32_t out_off = (kStrided && !to_partials) ? dst_col_off : 0;
  if (to_partials) {
    y += static_cast<size_t>(k_sid) * static_cast<size_t>(M) * static_cast<size_t>(N);
    add_res = 0;
  }
  if (out_n0 < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t m_idx = wg_m + m_base + kps::keel::gpu_compat::wmma_row_off(lhi, k);
      if (m_idx < M) {
        float& dst = y[static_cast<size_t>(m_idx) * out_stride + out_off + out_n0];
        dst = add_res ? (dst + acc0[k]) : acc0[k];
      }
    }
  }
#endif
}

// Grid: ((N + 63) / 64, (M + 15) / 16, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128, 4) k_muse_q8_0_wmma16_int8(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  muse_q8_0_wmma_int8_body<16, false>(w_qs, w_d, d_stride, x_qs, x_qd, y, M, N, K, add_res);
}

extern "C" __global__ void __launch_bounds__(128, 4) k_muse_q8_0_wmma16_int8_strided(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t add_res) {
  muse_q8_0_wmma_int8_body<16, true>(w_qs, w_d, d_stride, x_qs, x_qd, y, M, N, K, add_res, dst_col_off, dst_stride);
}

#if !defined(__CUDACC__) && !ANNUL_AMD_GFX12
// High-Occupancy 32-N-col Hardware INT8 WMMA 16x32 SOA Q8_0 GEMM (gfx1151, M <= 16).
// - Block: 64 (2 Wave32s x 16 N-cols = 32 N-cols/WG), 7424 B LDS, __launch_bounds__(64, 6), 0 spills.
// - Supports both row-major (d_stride > 0) and 64x128 tiled (d_stride < 0) Q8 weights via MuseQ8Walk,
//   optional Split-K (gridDim.z > 1) when kStrided, and has_hi_m guard skipping upper-8 loads/FMAs for M <= 8.
template <bool kStrided>
__device__ __forceinline__ void muse_q8_0_wmma16_32n_int8_body(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res,
    int32_t dst_col_off = 0,
    int32_t dst_stride = 0) noexcept {
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;

  const int32_t bn = static_cast<int32_t>(blockIdx.x);
  const int32_t bm = static_cast<int32_t>(blockIdx.y);
  const int32_t tile_n = bn * 32;
  const int32_t tile_m = bm * 16;
  if (M <= 0 || tile_n >= N || tile_m >= M) return;

  const bool has_hi_m = (tile_m + 8 < M);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..1
  const int32_t lane = tid & 31;
  const int32_t wn = wave * 16;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 7;
  const int32_t nblk = K >> 5;

  const MuseQ8Walk walk = muse_q8_walk(w_qs, K, d_stride);

  // LDS: 2048 + 4096 + 256 + 1024 = 7424 B (7.25 KiB) -> 6+ WGs/CU, 0 bank conflicts!
  __shared__ uint4 sA[16][8];
  __shared__ uint4 sB[32][8];
  __shared__ float sAd[16][4];
  __shared__ uint16_t sBd[32][16];

  f32_vec8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int32_t r0 = tid >> 3;         // 0..7
  const int32_t c8 = tid & 7;          // 0..7 (16B each = 128B contiguous cacheline/row!)
  const int32_t st_sw = c8 ^ (r0 & 7);
  const int32_t sub_b = c8 >> 1;       // 0..3
  const int32_t gm0 = tile_m + r0;
  const int32_t gm1 = tile_m + 8 + r0;
  const int32_t gn0 = tile_n + r0;
  const int32_t gn1 = tile_n + 8 + r0;
  const int32_t gn2 = tile_n + 16 + r0;
  const int32_t gn3 = tile_n + 24 + r0;
  const uint4* wp0 = (gn0 < N) ? walk.row(gn0) : nullptr;
  const uint4* wp1 = (gn1 < N) ? walk.row(gn1) : nullptr;
  const uint4* wp2 = (gn2 < N) ? walk.row(gn2) : nullptr;
  const uint4* wp3 = (gn3 < N) ? walk.row(gn3) : nullptr;
  const int32_t ad_r = tid >> 2;       // 0..15
  const int32_t ad_sb = tid & 3;       // 0..3
  const int32_t bd_r = tid >> 1;       // 0..31
  const int32_t bd_h = tid & 1;        // 0..1

  if (!has_hi_m) {
    sA[8 + r0][st_sw] = make_uint4(0u, 0u, 0u, 0u);
  }

  const int32_t k_splits = kStrided ? static_cast<int32_t>(gridDim.z) : 1;
  const int32_t k_sid = static_cast<int32_t>(blockIdx.z);
  const int32_t k_chunk = (k_splits > 1) ? ((((nblk + 3) >> 2) + k_splits - 1) / k_splits) * 4 : nblk;
  const int32_t blk_beg = min(nblk, k_sid * k_chunk);
  const int32_t blk_end = min(nblk, blk_beg + k_chunk);

  const bool fast_d16 = (k_splits == 1) && ((nblk & 15) == 0) && ((d_stride & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(w_d) & 15u) == 0u);
  const int32_t b0_stagger = (k_splits > 1) ? 0 : muse_wmma_b0_stagger(nblk, bn);

  auto fetch_tile = [&](int32_t bs, bool need_wd,
                        uint4& xa0, uint4& xa1,
                        uint4& wb0, uint4& wb1, uint4& wb2, uint4& wb3,
                        float& ad_v, uint4& wd_vec, uint16_t& wd_s0, uint16_t& wd_s1)
      __attribute__((always_inline)) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t blk_cnt = min(4, nblk - b0);
    const int32_t k0 = (b0 << 5) + (c8 << 4);
    const int32_t w4_idx = walk.at(b0) + c8;
    const bool in_k = (sub_b < blk_cnt);
    xa0 = (gm0 < M && in_k)
              ? *reinterpret_cast<const uint4*>(x_qs + static_cast<size_t>(gm0) * K + k0)
              : make_uint4(0u, 0u, 0u, 0u);
    if (has_hi_m) {
      xa1 = (gm1 < M && in_k)
                ? *reinterpret_cast<const uint4*>(x_qs + static_cast<size_t>(gm1) * K + k0)
                : make_uint4(0u, 0u, 0u, 0u);
    }
    wb0 = (wp0 && in_k) ? wp0[w4_idx] : make_uint4(0u, 0u, 0u, 0u);
    wb1 = (wp1 && in_k) ? wp1[w4_idx] : make_uint4(0u, 0u, 0u, 0u);
    wb2 = (wp2 && in_k) ? wp2[w4_idx] : make_uint4(0u, 0u, 0u, 0u);
    wb3 = (wp3 && in_k) ? wp3[w4_idx] : make_uint4(0u, 0u, 0u, 0u);
    ad_v = ((tile_m + ad_r) < M && ad_sb < blk_cnt)
               ? x_qd[static_cast<size_t>(tile_m + ad_r) * nblk + b0 + ad_sb]
               : 0.0f;
    if (fast_d16) {
      if (need_wd) {
        wd_vec = ((tile_n + bd_r) < N)
                     ? *reinterpret_cast<const uint4*>(
                           w_d + static_cast<size_t>(tile_n + bd_r) * d_stride + b0 + (bd_h << 3))
                     : make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      const int32_t d0 = bd_h << 1;
      wd_s0 = ((tile_n + bd_r) < N && d0 < blk_cnt)
                  ? w_d[static_cast<size_t>(tile_n + bd_r) * d_stride + b0 + d0]
                  : 0u;
      wd_s1 = ((tile_n + bd_r) < N && (d0 + 1) < blk_cnt)
                  ? w_d[static_cast<size_t>(tile_n + bd_r) * d_stride + b0 + d0 + 1]
                  : 0u;
    }
  };

  uint4 xa0 = make_uint4(0u, 0u, 0u, 0u), xa1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 wb0 = make_uint4(0u, 0u, 0u, 0u), wb1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 wb2 = make_uint4(0u, 0u, 0u, 0u), wb3 = make_uint4(0u, 0u, 0u, 0u);
  uint4 wd_vec = make_uint4(0u, 0u, 0u, 0u);
  float ad_v = 0.0f;
  uint16_t wd_s0 = 0u, wd_s1 = 0u;
  if (blk_beg < blk_end) {
    fetch_tile(blk_beg, true, xa0, xa1, wb0, wb1, wb2, wb3, ad_v, wd_vec, wd_s0, wd_s1);
  }

  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };

#pragma unroll 1
  for (int32_t bs = blk_beg; bs < blk_end; bs += 4) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t blk_cnt = min(4, nblk - b0);
    const bool store_wd = fast_d16 && ((bs & 15) == 0);

    sA[r0][st_sw] = xa0;
    if (has_hi_m) sA[8 + r0][st_sw] = xa1;
    sB[r0][st_sw] = wb0;
    sB[8 + r0][st_sw] = wb1;
    sB[16 + r0][st_sw] = wb2;
    sB[24 + r0][st_sw] = wb3;
    sAd[ad_r][ad_sb] = ad_v;
    if (store_wd) {
      *reinterpret_cast<uint4*>(&sBd[bd_r][bd_h << 3]) = wd_vec;
    } else if (!fast_d16) {
      const int32_t d0 = bd_h << 1;
      sBd[bd_r][d0 + 0] = wd_s0;
      sBd[bd_r][d0 + 1] = wd_s1;
    }
    kps::keel::gpu_compat::lds_barrier();

    if (bs + 4 < blk_end) {
      fetch_tile(bs + 4, ((bs + 4) & 15) == 0, xa0, xa1, wb0, wb1, wb2, wb3, ad_v, wd_vec, wd_s0, wd_s1);
    }

    const int32_t bd_base = fast_d16 ? (bs & 15) : 0;
#pragma unroll 1
    for (int32_t sb = 0; sb < blk_cnt; ++sb) {
      const int32_t c_lo = (sb * 2 + 0) ^ sw_l;
      const int32_t c_hi = (sb * 2 + 1) ^ sw_l;
      const i32_vec4_t b0_lo = to_i32x4(sB[wn + l16][c_lo]);
      const i32_vec4_t b0_hi = to_i32x4(sB[wn + l16][c_hi]);
      const float wd0 = dev_f16_to_f32(sBd[wn + l16][bd_base + sb]);
      const i32_vec4_t a_lo = to_i32x4(sA[l16][c_lo]);
      const i32_vec4_t a_hi = to_i32x4(sA[l16][c_hi]);
      i32_vec8_t z0 = {0, 0, 0, 0, 0, 0, 0, 0};
      z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_lo, true, b0_lo, z0, false);
      z0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_hi, true, b0_hi, z0, false);
#pragma unroll
      for (int32_t k = 0; k < 4; ++k) {
        const float xd = sAd[k * 2 + lhi][sb];
        acc[k] = fmaf(wd0 * xd, static_cast<float>(z0[k]), acc[k]);
      }
      if (has_hi_m) {
#pragma unroll
        for (int32_t k = 4; k < 8; ++k) {
          const float xd = sAd[k * 2 + lhi][sb];
          acc[k] = fmaf(wd0 * xd, static_cast<float>(z0[k]), acc[k]);
        }
      }
    }
    kps::keel::gpu_compat::lds_barrier();
  }

  const int32_t out_n = tile_n + wn + l16;
  if (out_n >= N) return;
  const bool to_partials = kStrided && k_splits > 1;
  const int32_t out_stride = (kStrided && !to_partials) ? dst_stride : N;
  const int32_t out_off = (kStrided && !to_partials) ? dst_col_off : 0;
  if (to_partials) {
    y += static_cast<size_t>(k_sid) * static_cast<size_t>(M) * static_cast<size_t>(N);
    add_res = 0;
  }
#pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    const int32_t out_m = tile_m + k * 2 + lhi;
    if (out_m < M) {
      float& dst = y[static_cast<size_t>(out_m) * out_stride + out_off + out_n];
      dst = add_res ? (dst + acc[k]) : acc[k];
    }
  }
  if (has_hi_m) {
#pragma unroll
    for (int32_t k = 4; k < 8; ++k) {
      const int32_t out_m = tile_m + k * 2 + lhi;
      if (out_m < M) {
        float& dst = y[static_cast<size_t>(out_m) * out_stride + out_off + out_n];
        dst = add_res ? (dst + acc[k]) : acc[k];
      }
    }
  }
}

// Grid: ((N + 31) / 32, (M + 15) / 16, 1), Block: 64.
extern "C" __global__ void __launch_bounds__(64, 6) k_muse_q8_0_wmma16_32n_int8(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  muse_q8_0_wmma16_32n_int8_body<false>(w_qs, w_d, d_stride, x_qs, x_qd, y, M, N, K, add_res);
}

// Grid: ((N + 31) / 32, (M + 15) / 16, k_splits), Block: 64.
extern "C" __global__ void __launch_bounds__(64, 6) k_muse_q8_0_wmma16_32n_int8_strided(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t add_res) {
  muse_q8_0_wmma16_32n_int8_body<true>(
      w_qs, w_d, d_stride, x_qs, x_qd, y, M, N, K, add_res, dst_col_off, dst_stride);
}
#endif

// Sums the Split-K partials of the strided int8 kernels above into y[m, dst_col_off + n].
// Grid: ((N + 255) / 256, M, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_q8_0_reduce_splitk(
    const float* __restrict__ partials,  // [k_splits, M, N]
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t k_splits,
    int32_t add_res) {
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || n >= N) return;
  const size_t mn = static_cast<size_t>(M) * static_cast<size_t>(N);
  const size_t src = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
  float sum = 0.0f;
  for (int32_t k = 0; k < k_splits; ++k) sum += partials[static_cast<size_t>(k) * mn + src];
  float& dst = y[static_cast<size_t>(m) * static_cast<size_t>(dst_stride) + static_cast<size_t>(dst_col_off + n)];
  dst = add_res ? (dst + sum) : sum;
}

// Grid: ((N + 63) / 64, (M + 31) / 32, 1), Block: 256 (2x4 waves covering 32x64).
extern "C" __global__ void __launch_bounds__(256, 2) k_muse_q8_0_wmma32_int8(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  muse_q8_0_wmma_int8_body<32, false>(w_qs, w_d, d_stride, x_qs, x_qd, y, M, N, K, add_res);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_muse_q8_0_wmma32_int8_strided(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t add_res) {
  muse_q8_0_wmma_int8_body<32, true>(w_qs, w_d, d_stride, x_qs, x_qd, y, M, N, K, add_res, dst_col_off, dst_stride);
}

#if defined(__CUDACC__)
// The strided kernels above for a matrix of few columns (K and V: 512, 256 in the Loop). There 64 columns a group make
// eight groups, thirty of the card's processors rest, and every step waits for memory. Here one warp takes 16 rows x 8
// columns by itself, with three tiles of 128 columns under way behind the one it multiplies, and waits for no neighbour.
// Same products in the same order: the same bits. Grid: ((N + 7) / 8, (M + 15) / 16, 1), Block: 32. K % 128 == 0.
extern "C" __global__ void __launch_bounds__(32) k_muse_q8_0_mma16_columns_int8_strided(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t add_res) {
  constexpr int32_t kBlocks = 4, kStages = 4;  // blocks of 32 columns a tile; tiles in shared memory
  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * 8, m_base = static_cast<int32_t>(blockIdx.y) * 16;
  if (n_base >= N || m_base >= M) return;
  struct Tile {
    alignas(16) uint4 x[16][9];  // nine to a row, so the eight rows a load reads lie in different banks
    alignas(16) uint4 w[8][9];
    alignas(16) float dx[16][kBlocks];
    alignas(16) uint16_t dw[8][kBlocks];
  };
  __shared__ Tile sT[kStages];
  const int32_t lane = static_cast<int32_t>(threadIdx.x), gid = lane >> 2, tid4 = lane & 3, c8 = lane & 7;
  const int32_t nblk = K >> 5, n_tiles = nblk / kBlocks;
  const auto fetch = [&](int32_t ti) __attribute__((always_inline)) {
    if (ti < n_tiles) {
      Tile& t = sT[ti & (kStages - 1)];
      const size_t at = static_cast<size_t>(ti) * (kBlocks * 32) + static_cast<size_t>(c8) * 16;
#pragma unroll
      for (int32_t q = 0; q < 4; ++q) {
        const int32_t r = (lane >> 3) + q * 4;
        const bool in = m_base + r < M;
        muse_cuda_fetch_16b(&t.x[r][c8], x_qs + (in ? static_cast<size_t>(m_base + r) * K + at : 0u), in);
      }
#pragma unroll
      for (int32_t q = 0; q < 2; ++q) {
        const int32_t r = (lane >> 3) + q * 4;
        const bool in = n_base + r < N;
        muse_cuda_fetch_16b(&t.w[r][c8], w_qs + (in ? static_cast<size_t>(n_base + r) * K + at : 0u), in);
      }
      if (lane < 16) {
        const bool in = m_base + lane < M;
        muse_cuda_fetch_16b(&t.dx[lane][0], x_qd + (in ? static_cast<size_t>(m_base + lane) * nblk + ti * kBlocks : 0u), in);
      } else if (lane < 24) {
        const int32_t r = lane - 16;
        const bool in = n_base + r < N;
        muse_cuda_fetch_8b(&t.dw[r][0], w_d + (in ? static_cast<size_t>(n_base + r) * d_stride + ti * kBlocks : 0u), in);
      }
    }
    muse_cuda_fetch_commit();
  };
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int32_t ti = 0; ti < kStages - 1; ++ti) fetch(ti);
  for (int32_t ti = 0; ti < n_tiles; ++ti) {
    muse_cuda_fetch_wait<kStages - 2>();
    __syncwarp();
    fetch(ti + kStages - 1);
    const Tile& t = sT[ti & (kStages - 1)];
    int32_t d[kBlocks][4] = {};
#pragma unroll
    for (int32_t sb = 0; sb < kBlocks; ++sb) {
      const auto word = [&](const uint4& q) __attribute__((always_inline)) { return reinterpret_cast<const uint32_t*>(&q)[tid4]; };
      muse_cuda_mma_m16n8k32_s32_s8(d[sb], word(t.x[gid][sb * 2]), word(t.x[gid + 8][sb * 2]), word(t.x[gid][sb * 2 + 1]),
                                    word(t.x[gid + 8][sb * 2 + 1]), word(t.w[gid][sb * 2]), word(t.w[gid][sb * 2 + 1]), d[sb]);
    }
#pragma unroll
    for (int32_t sb = 0; sb < kBlocks; ++sb) {
      const float c0 = dev_f16_to_f32(t.dw[tid4 * 2][sb]), c1 = dev_f16_to_f32(t.dw[tid4 * 2 + 1][sb]);
      const float x0 = t.dx[gid][sb], x1 = t.dx[gid + 8][sb];
      acc[0] = fmaf(c0 * x0, static_cast<float>(d[sb][0]), acc[0]);
      acc[1] = fmaf(c1 * x0, static_cast<float>(d[sb][1]), acc[1]);
      acc[2] = fmaf(c0 * x1, static_cast<float>(d[sb][2]), acc[2]);
      acc[3] = fmaf(c1 * x1, static_cast<float>(d[sb][3]), acc[3]);
    }
  }
  muse_cuda_store_m16n8_strided(y, M, N, dst_col_off, dst_stride, m_base, n_base, gid, tid4, acc, add_res);
}
#endif

// Single-pass Coalesced INT8 WMMA Q8_0 SOA x Q8_1 GEMM:
//   M_WAVES=1, N_TILE=32 (Block=128):       64M x 32N (13.3 KiB LDS -> 4 WGs/CU, 2x WG parallelism for N<=1024!)
//   M_WAVES=1, N_TILE=64 (Block=128/256):   64M x 64N (17.5 KiB LDS -> 3 WGs/CU; AMDGPU uses 256T 4x2 waves -> 12 waves/SIMD!)
//   M_WAVES=2, N_TILE=64 (Block=256):      128M x 64N (26.5 KiB LDS -> 2 WGs/CU, 2x fewer weight reads during prefill!)
template <int32_t M_WAVES, bool kStrided = false, int32_t N_TILE = 64, int32_t BLOCK_THREADS = (M_WAVES * 128)>
__device__ __forceinline__ void muse_q8_0_wmma64_int8_body(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res,
    int32_t dst_col_off = 0,
    int32_t dst_stride = 0) {
  static_assert(M_WAVES == 1 || M_WAVES == 2, "M_WAVES must be 1 or 2");
  static_assert(N_TILE == 32 || N_TILE == 64, "N_TILE must be 32 or 64");
  static_assert(!(M_WAVES == 2 && N_TILE == 32), "M_WAVES=2 requires N_TILE=64");
  static_assert(BLOCK_THREADS == 128 || BLOCK_THREADS == 256, "BLOCK_THREADS must be 128 or 256");
  constexpr int32_t kMTile = M_WAVES * 64;
  constexpr int32_t kNWaves = N_TILE / 16;                  // 2 or 4
  constexpr int32_t kMWavesEff = (BLOCK_THREADS / 32) / kNWaves;
  constexpr int32_t kMTilesPerWave = kMTile / (kMWavesEff * 16);
  constexpr int32_t kWRowStep = BLOCK_THREADS / 8; // 16 (Block=128) or 32 (Block=256)
  constexpr int32_t kWPasses = N_TILE / kWRowStep; // 2 (64x32, 64x64@256, 128x64@256) or 4 (64x64@128)
  constexpr int32_t kDRowStep = BLOCK_THREADS / 4; // 32 (Block=128) or 64 (Block=256)
  constexpr int32_t kDPasses = N_TILE / kDRowStep; // 1 (64x32, 64x64@256, 128x64@256) or 2 (64x64@128)
  constexpr int32_t kAPasses = kMTile / kWRowStep; // 2 (64x64@256) or 4 (others)
  constexpr int32_t kAdPasses = kMTile / kDRowStep; // 1 (64x64@256) or 2 (others)

  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * N_TILE;
  const int32_t wg_m = static_cast<int32_t>(blockIdx.y) * kMTile;
  if (wg_n >= N || wg_m >= M || M <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t nblk = K >> 5;

  __shared__ uint4 sA[kMTile][8];
  __shared__ uint4 sB[N_TILE][8];
  __shared__ float sAd[kMTile][4];
  __shared__ uint16_t sD[N_TILE][4];

  const int32_t wr8 = tid >> 3;  // 0..15 (M_WAVES=1) or 0..31 (M_WAVES=2)
  const int32_t wc8 = tid & 7;   // 0..7
  const MuseQ8Walk walk = muse_q8_walk(w_qs, K, d_stride);
  const uint4* wp[kWPasses];
#pragma unroll
  for (int32_t p = 0; p < kWPasses; ++p) {
    const int32_t gr = wg_n + p * kWRowStep + wr8;
    wp[p] = (gr < N) ? walk.row(gr) : nullptr;
  }

  const int32_t wdr = tid >> 2;  // 0..31 (M_WAVES=1) or 0..63 (M_WAVES=2)
  const int32_t wdc = tid & 3;   // 0..3
  const uint16_t* dp[kDPasses];
#pragma unroll
  for (int32_t p = 0; p < kDPasses; ++p) {
    const int32_t gr = wg_n + p * kDRowStep + wdr;
    dp[p] = (gr < N) ? (w_d + static_cast<size_t>(gr) * d_stride) : nullptr;
  }

  const int32_t q4_lim = nblk * 2;
  auto prefetch_q8 = [&](int32_t b0, uint4 q[kWPasses], uint16_t ds[kDPasses]) __attribute__((always_inline)) {
    const int32_t q4_idx = b0 * 2 + wc8;
    const int32_t w4_idx = walk.at(b0) + wc8;
#pragma unroll
    for (int32_t p = 0; p < kWPasses; ++p) {
#if !defined(__CUDACC__) && (!defined(ANNUL_AMD_GFX12) || !ANNUL_AMD_GFX12)
      if constexpr (M_WAVES == 1) {
        using u32_v4 = uint32_t __attribute__((ext_vector_type(4)));
        if (q4_idx < q4_lim && wp[p]) {
          const u32_v4 v = __builtin_nontemporal_load(reinterpret_cast<const u32_v4*>(&wp[p][w4_idx]));
          q[p] = make_uint4(v.x, v.y, v.z, v.w);
        } else {
          q[p] = make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
        q[p] = (q4_idx < q4_lim && wp[p]) ? muse_ld_cs_v4_u32(&wp[p][w4_idx]) : make_uint4(0u, 0u, 0u, 0u);
      }
#else
      q[p] = (q4_idx < q4_lim && wp[p]) ? muse_ld_cs_v4_u32(&wp[p][w4_idx]) : make_uint4(0u, 0u, 0u, 0u);
#endif
    }
    const int32_t d_idx = b0 + wdc;
#pragma unroll
    for (int32_t p = 0; p < kDPasses; ++p) {
      ds[p] = (d_idx < nblk && dp[p]) ? muse_ld_cs_u16(&dp[p][d_idx]) : 0u;
    }
  };

#if defined(__CUDACC__)
  const int32_t wave = tid >> 5;
  const int32_t wave_m = (kMWavesEff == 1) ? 0 : (wave / kNWaves);
  const int32_t wave_n = (kMWavesEff == 1) ? wave : (wave % kNWaves);
  const int32_t m_wave_off = wave_m * (kMTilesPerWave * 16);
  const int32_t b0_stagger = 0;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  float acc[kMTilesPerWave][2][4] = {};
#else
  // On AMDGPU, each wave computes kAmdMTilesPerWave x kAmdNTilesPerWave tiles:
  //   - M_WAVES=1, N_TILE=64, BLOCK=256: 4 M-waves x 2 N-waves -> 16M x 32N/wave (~100 VGPR -> 12 waves/SIMD!)
  //   - M_WAVES=2, N_TILE=64, BLOCK=256: 4 M-waves x 2 N-waves -> 32M x 32N/wave (2x2 outer-product)
  //   - M_WAVES=1, N_TILE=32, BLOCK=128: 2 M-waves x 2 N-waves -> 32M x 16N/wave (2x1)
  // Reuses sA & sAd 2x across N-tiles and issues independent WMMAs to hide 32-cycle WMMA latency.
  constexpr int32_t kAmdNTilesPerWave = (N_TILE == 64) ? 2 : 1;
  constexpr int32_t kAmdMWaves = (BLOCK_THREADS / 32) / 2;
  constexpr int32_t kAmdMTilesPerWave = kMTile / (kAmdMWaves * 16);
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t wave_m = wave >> 1;
  const int32_t wave_n = wave & 1;
  const int32_t m_wave_off = wave_m * (kAmdMTilesPerWave * 16);
  const int32_t b0_stagger = muse_wmma_b0_stagger(nblk, static_cast<int32_t>(blockIdx.x));
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 7;
  const int32_t wn = wave_n * (kAmdNTilesPerWave * 16);
  f32_vec8_t acc[kAmdMTilesPerWave][kAmdNTilesPerWave];
#pragma unroll
  for (int32_t mt = 0; mt < kAmdMTilesPerWave; ++mt) {
#pragma unroll
    for (int32_t nt = 0; nt < kAmdNTilesPerWave; ++nt) {
      acc[mt][nt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
  }
  auto to_i32x4 = [](uint4 u) __attribute__((always_inline)) -> i32_vec4_t {
    return i32_vec4_t{static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                      static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
  };
#endif

  uint4 pf_q[kWPasses];
  uint16_t pf_d[kDPasses];
  if (nblk > 0) prefetch_q8(b0_stagger, pf_q, pf_d);

  const int32_t x_sw = wc8 ^ (wr8 & 7);
  const int32_t a_sb = wc8 >> 1;
  const int32_t m_rem = min(kMTile, M - wg_m);

  for (int32_t bs = 0; bs < nblk; bs += 4) {
    int32_t b0 = bs + b0_stagger;
    if (b0 >= nblk) b0 -= nblk;
    const int32_t blk_cnt = min(4, nblk - b0);
#pragma unroll
    for (int32_t p = 0; p < kWPasses; ++p) {
      sB[p * kWRowStep + wr8][x_sw] = pf_q[p];
    }
#pragma unroll
    for (int32_t p = 0; p < kDPasses; ++p) {
      sD[p * kDRowStep + wdr][wdc] = pf_d[p];
    }

    const int32_t k0 = b0 << 5;
#pragma unroll
    for (int32_t p = 0; p < kAPasses; ++p) {
      const int32_t mr = p * kWRowStep + wr8;
      sA[mr][x_sw] = (mr < m_rem && a_sb < blk_cnt)
          ? *reinterpret_cast<const uint4*>(x_qs + static_cast<size_t>(wg_m + mr) * K + k0 + (wc8 << 4))
          : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int32_t p = 0; p < kAdPasses; ++p) {
      const int32_t mr = p * kDRowStep + wdr;
      sAd[mr][wdc] = (mr < m_rem && (b0 + wdc) < nblk)
          ? x_qd[static_cast<size_t>(wg_m + mr) * nblk + b0 + wdc] : 0.0f;
    }
    __syncthreads();

    if (bs + 4 < nblk) {
      int32_t b_next = bs + 4 + b0_stagger;
      if (b_next >= nblk) b_next -= nblk;
      prefetch_q8(b_next, pf_q, pf_d);
    }

#pragma unroll 1
    for (int32_t sb = 0; sb < blk_cnt; ++sb) {
#if defined(__CUDACC__)
      const int32_t sw_g = gid & 7;
      const int32_t cb0 = (sb * 2 + 0) ^ sw_g;
      const int32_t cb1 = (sb * 2 + 1) ^ sw_g;
#pragma unroll
      for (int32_t mt = 0; mt < kMTilesPerWave; ++mt) {
        const int32_t mb = m_wave_off + mt * 16;
        if (mb >= m_rem) break;
        const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sA[mb + gid][cb0])[tid4];
        const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sA[mb + gid + 8][cb0])[tid4];
        const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sA[mb + gid][cb1])[tid4];
        const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sA[mb + gid + 8][cb1])[tid4];
        const float xd0 = sAd[mb + gid][sb];
        const float xd1 = sAd[mb + gid + 8][sb];
#pragma unroll
        for (int32_t t = 0; t < 2; ++t) {
          const int32_t n_base = wave_n * 16 + t * 8;
          const int32_t lr = n_base + gid;
          const float d_sc0 = dev_f16_to_f32(sD[n_base + tid4 * 2 + 0][sb]);
          const float d_sc1 = dev_f16_to_f32(sD[n_base + tid4 * 2 + 1][sb]);
          const uint32_t b0_w = reinterpret_cast<const uint32_t*>(&sB[lr][cb0])[tid4];
          const uint32_t b1_w = reinterpret_cast<const uint32_t*>(&sB[lr][cb1])[tid4];
          int32_t d[4] = {0, 0, 0, 0};
          muse_cuda_mma_m16n8k32_s32_s8(d, a0, a1, a2, a3, b0_w, b1_w, d);
          acc[mt][t][0] = fmaf(d_sc0 * xd0, static_cast<float>(d[0]), acc[mt][t][0]);
          acc[mt][t][1] = fmaf(d_sc1 * xd0, static_cast<float>(d[1]), acc[mt][t][1]);
          acc[mt][t][2] = fmaf(d_sc0 * xd1, static_cast<float>(d[2]), acc[mt][t][2]);
          acc[mt][t][3] = fmaf(d_sc1 * xd1, static_cast<float>(d[3]), acc[mt][t][3]);
        }
      }
#else
      const int32_t c_lo = (sb * 2 + 0) ^ sw_l;
      const int32_t c_hi = (sb * 2 + 1) ^ sw_l;
      i32_vec8_t z[kAmdMTilesPerWave][kAmdNTilesPerWave];
#pragma unroll
      for (int32_t mt = 0; mt < kAmdMTilesPerWave; ++mt) {
#pragma unroll
        for (int32_t nt = 0; nt < kAmdNTilesPerWave; ++nt) {
          z[mt][nt] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
      }
      {
        const i32_vec4_t a0 = to_i32x4(sA[m_wave_off + l16][c_lo]);
        const i32_vec4_t b0 = to_i32x4(sB[wn + l16][c_lo]);
        z[0][0] = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b0, z[0][0]);
        if constexpr (kAmdMTilesPerWave == 2) {
          const i32_vec4_t a1 = to_i32x4(sA[m_wave_off + 16 + l16][c_lo]);
          z[1][0] = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b0, z[1][0]);
          if constexpr (kAmdNTilesPerWave == 2) {
            const i32_vec4_t b1 = to_i32x4(sB[wn + 16 + l16][c_lo]);
            z[0][1] = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b1, z[0][1]);
            z[1][1] = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b1, z[1][1]);
          }
        } else if constexpr (kAmdNTilesPerWave == 2) {
          const i32_vec4_t b1 = to_i32x4(sB[wn + 16 + l16][c_lo]);
          z[0][1] = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b1, z[0][1]);
        }
      }
      {
        const i32_vec4_t a0 = to_i32x4(sA[m_wave_off + l16][c_hi]);
        const i32_vec4_t b0 = to_i32x4(sB[wn + l16][c_hi]);
        z[0][0] = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b0, z[0][0]);
        if constexpr (kAmdMTilesPerWave == 2) {
          const i32_vec4_t a1 = to_i32x4(sA[m_wave_off + 16 + l16][c_hi]);
          z[1][0] = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b0, z[1][0]);
          if constexpr (kAmdNTilesPerWave == 2) {
            const i32_vec4_t b1 = to_i32x4(sB[wn + 16 + l16][c_hi]);
            z[0][1] = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b1, z[0][1]);
            z[1][1] = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b1, z[1][1]);
          }
        } else if constexpr (kAmdNTilesPerWave == 2) {
          const i32_vec4_t b1 = to_i32x4(sB[wn + 16 + l16][c_hi]);
          z[0][1] = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b1, z[0][1]);
        }
      }
      const float d0 = dev_f16_to_f32(sD[wn + l16][sb]);
      const float d1 = (kAmdNTilesPerWave == 2) ? dev_f16_to_f32(sD[wn + 16 + l16][sb]) : 0.0f;
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t ro = kps::keel::gpu_compat::wmma_row_off(lhi, k);
        const float xd0 = sAd[m_wave_off + ro][sb];
        acc[0][0][k] = fmaf(d0 * xd0, static_cast<float>(z[0][0][k]), acc[0][0][k]);
        if constexpr (kAmdNTilesPerWave == 2) {
          acc[0][1][k] = fmaf(d1 * xd0, static_cast<float>(z[0][1][k]), acc[0][1][k]);
        }
        if constexpr (kAmdMTilesPerWave == 2) {
          const float xd1 = sAd[m_wave_off + 16 + ro][sb];
          acc[1][0][k] = fmaf(d0 * xd1, static_cast<float>(z[1][0][k]), acc[1][0][k]);
          if constexpr (kAmdNTilesPerWave == 2) {
            acc[1][1][k] = fmaf(d1 * xd1, static_cast<float>(z[1][1][k]), acc[1][1][k]);
          }
        }
      }
#endif
    }
    __syncthreads();
  }

  const int32_t out_stride = kStrided ? dst_stride : N;
  const int32_t out_off = kStrided ? dst_col_off : 0;
#if defined(__CUDACC__)
#pragma unroll
  for (int32_t mt = 0; mt < kMTilesPerWave; ++mt) {
    const int32_t mb = m_wave_off + mt * 16;
    if (mb >= m_rem) break;
#pragma unroll
    for (int32_t t = 0; t < 2; ++t) {
      muse_cuda_store_m16n8_strided(
          y, M, N, out_off, out_stride, wg_m + mb, wg_n + wave_n * 16 + t * 8, gid, tid4, acc[mt][t], add_res);
    }
  }
#else
#pragma unroll
  for (int32_t nt = 0; nt < kAmdNTilesPerWave; ++nt) {
    const int32_t out_n0 = wg_n + wn + nt * 16 + l16;
    if (out_n0 < N) {
#pragma unroll
      for (int32_t mt = 0; mt < kAmdMTilesPerWave; ++mt) {
        const int32_t mb = m_wave_off + mt * 16;
        if (mb < m_rem) {
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) {
            const int32_t m_idx = wg_m + mb + kps::keel::gpu_compat::wmma_row_off(lhi, k);
            if (m_idx < M) {
              float& dst = y[static_cast<size_t>(m_idx) * out_stride + out_off + out_n0];
              dst = add_res ? (dst + acc[mt][nt][k]) : acc[mt][nt][k];
            }
          }
        }
      }
    }
  }
#endif
}

// Grid: ((N + 31) / 32, (M + 63) / 64, 1), Block: 128 (2x2 waves covering 64M x 32N, 4 WGs/CU).
extern "C" __global__ void __launch_bounds__(128, 4) k_muse_q8_0_wmma64x32_int8(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  muse_q8_0_wmma64_int8_body<1, false, 32>(w_qs, w_d, d_stride, x_qs, x_qd, y, M, N, K, add_res);
}

extern "C" __global__ void __launch_bounds__(128, 4) k_muse_q8_0_wmma64x32_int8_strided(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t add_res) {
  muse_q8_0_wmma64_int8_body<1, true, 32>(w_qs, w_d, d_stride, x_qs, x_qd, y, M, N, K, add_res, dst_col_off, dst_stride);
}

// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Block: 256 (AMDGPU, 4x2 waves -> 12 waves/SIMD) or 128 (CUDA).
#if defined(__CUDACC__)
extern "C" __global__ void __launch_bounds__(128, 3) k_muse_q8_0_wmma64_int8(
#else
extern "C" __global__ void __launch_bounds__(256, 3) k_muse_q8_0_wmma64_int8(
#endif
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
#if defined(__CUDACC__)
  muse_q8_0_wmma64_int8_body<1, false, 64, 128>(w_qs, w_d, d_stride, x_qs, x_qd, y, M, N, K, add_res);
#else
  muse_q8_0_wmma64_int8_body<1, false, 64, 256>(w_qs, w_d, d_stride, x_qs, x_qd, y, M, N, K, add_res);
#endif
}

#if defined(__CUDACC__)
extern "C" __global__ void __launch_bounds__(128, 3) k_muse_q8_0_wmma64_int8_strided(
#else
extern "C" __global__ void __launch_bounds__(256, 3) k_muse_q8_0_wmma64_int8_strided(
#endif
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t add_res) {
#if defined(__CUDACC__)
  muse_q8_0_wmma64_int8_body<1, true, 64, 128>(w_qs, w_d, d_stride, x_qs, x_qd, y, M, N, K, add_res, dst_col_off, dst_stride);
#else
  muse_q8_0_wmma64_int8_body<1, true, 64, 256>(w_qs, w_d, d_stride, x_qs, x_qd, y, M, N, K, add_res, dst_col_off, dst_stride);
#endif
}

// Grid: ((N + 63) / 64, (M + 127) / 128, 1), Block: 256 (2x4 waves covering 128M x 64N).
extern "C" __global__ void __launch_bounds__(256, 2) k_muse_q8_0_wmma128x64_int8(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  muse_q8_0_wmma64_int8_body<2, false>(w_qs, w_d, d_stride, x_qs, x_qd, y, M, N, K, add_res);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_muse_q8_0_wmma128x64_int8_strided(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t add_res) {
  muse_q8_0_wmma64_int8_body<2, true>(w_qs, w_d, d_stride, x_qs, x_qd, y, M, N, K, add_res, dst_col_off, dst_stride);
}

// ---------------------------------------------------------------------------
// 6. QK Weightless RMSNorm (* qk_scale_factor on Q) + NeoX RoPE (or NoPE) + FP16 KV Write.
// Input qkvg[M, qkvg_stride] layout per row:
//   Q: [0 .. n_heads*hd - 1]
//   G: [n_heads*hd .. 2*n_heads*hd - 1]
//   K: [2*n_heads*hd .. 2*n_heads*hd + n_kv*hd - 1]
//   V: [2*n_heads*hd + n_kv*hd .. 2*n_heads*hd + 2*n_kv*hd - 1]
// Supports BOTH single-slot (slot_pos == null: pos = pos0 + m, k/v_cache direct)
// AND batched multi-slot (slot_pos != null: pos = slot_pos[m], k/v_cache = slot_k/v_ptrs[m]).
// Grid: (n_heads + n_kv, M, 1), Block: 64 (half of head_dim=128 -> exact NeoX rotate_half!).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(64) k_muse_qk_norm_rope_kv_write(
    float* __restrict__ qkvg,
    uint16_t* __restrict__ k_cache_single,
    uint16_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,  // nullable
    const uint64_t* __restrict__ slot_v_ptrs,  // nullable
    const int32_t* __restrict__ slot_pos,      // nullable
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,   // > 0 for sliding-window ring wrap, 0 for linear full-attention
    float rope_theta,     // 0.0f => NoPE
    float qk_eps,
    float qk_scale_factor) {
  const int32_t h_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || h_idx >= n_heads + n_kv) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t half_hd = head_dim >> 1;
  const int32_t qdim = n_heads * head_dim;
  const int32_t kvdim = n_kv * head_dim;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  float* row = qkvg + static_cast<size_t>(m) * stride;

  const int32_t pos = slot_pos ? slot_pos[m] : (pos0 + m);
  const bool is_q = (h_idx < n_heads);
  const int32_t kh = is_q ? h_idx : (h_idx - n_heads);
  float* vec = is_q ? (row + static_cast<size_t>(kh) * head_dim)
                    : (row + 2 * qdim + static_cast<size_t>(kh) * head_dim);

  __shared__ float s_sum[2];
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  float x0 = 0.0f, x1 = 0.0f;
  float ss = 0.0f;
  if (tid < half_hd) {
    x0 = vec[tid];
    x1 = vec[tid + half_hd];
    ss = fmaf(x0, x0, x1 * x1);
  }
  ss = muse_wave_sum(ss);
  if (lane == 0) s_sum[wave] = ss;
  __syncthreads();
  const float inv = rsqrtf((s_sum[0] + s_sum[1]) / static_cast<float>(head_dim) + qk_eps);
  const float mult = is_q ? (inv * qk_scale_factor) : inv;

  if (tid < half_hd) {
    float y0 = x0 * mult;
    float y1 = x1 * mult;
    if (rope_theta > 0.0f) {
      const float freq = static_cast<float>(pos) * exp2f(-log2f(rope_theta) * static_cast<float>(2 * tid) / static_cast<float>(head_dim));
      float s_val, c_val;
      __sincosf(freq, &s_val, &c_val);
      const float r0 = y0 * c_val - y1 * s_val;
      const float r1 = y1 * c_val + y0 * s_val;
      y0 = r0;
      y1 = r1;
    }
    if (is_q) {
      vec[tid] = y0;
      vec[tid + half_hd] = y1;
    } else {
      const int32_t wpos = (swa_window > 0) ? (pos % swa_window) : pos;
      uint16_t* kc = slot_k_ptrs ? reinterpret_cast<uint16_t*>(slot_k_ptrs[m]) : k_cache_single;
      uint16_t* vc = slot_v_ptrs ? reinterpret_cast<uint16_t*>(slot_v_ptrs[m]) : v_cache_single;
      uint16_t* kdst = kc + static_cast<size_t>(wpos) * kvdim + static_cast<size_t>(kh) * head_dim;
      uint16_t* vdst = vc + static_cast<size_t>(wpos) * kvdim + static_cast<size_t>(kh) * head_dim;
      const float* vsrc = row + 2 * qdim + kvdim + static_cast<size_t>(kh) * head_dim;
      kdst[tid] = dev_f32_to_f16(y0);
      kdst[tid + half_hd] = dev_f32_to_f16(y1);
      vdst[tid] = dev_f32_to_f16(vsrc[tid]);
      vdst[tid + half_hd] = dev_f32_to_f16(vsrc[tid + half_hd]);
    }
  }
}

__device__ __forceinline__ int32_t muse_tq8_row_bytes(int32_t n_kv) noexcept {
  return ((n_kv * 130 + 15) & ~15);
}

// Shared Wave32 TQ8 quantization helper (FWHT-128 rotated float4/lane -> 4 int8/lane + FP16 scale).
__device__ __forceinline__ void muse_quant_tq8_wave32(
    float4 u, uint32_t& out_pk4, uint16_t& out_sc) noexcept {
  float amax = fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(u.z), fabsf(u.w)));
  amax = muse_wave_max(amax);
  if (!(amax > 1e-12f)) {
    out_pk4 = 0u;
    out_sc = 0u;
    return;
  }
  const float sc = amax * (1.0f / 127.0f);
  const float inv_sc = 127.0f / amax;
  const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(u.x * inv_sc))))));
  const uint32_t q1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(u.y * inv_sc))))));
  const uint32_t q2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(u.z * inv_sc))))));
  const uint32_t q3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(u.w * inv_sc))))));
  out_pk4 = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
  out_sc = dev_f32_to_f16(sc);
}

// Shared Wave32 TQ4 quantization helper (FWHT-128 rotated float4/lane -> 4 nibbles/lane + FP16 scale).
__device__ __forceinline__ void muse_quant_tq4_wave32(
    float4 u, bool is_key, uint16_t& out_pk, uint16_t& out_sc) noexcept {
  const float uu = muse_wave_sum(u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w);
  const float rms = sqrtf(uu * (1.0f / 128.0f));
  if (!(rms > 1e-12f)) {
    out_pk = 0u;
    out_sc = 0u;
    return;
  }
  const float inv_rms = 1.0f / rms;
  const uint32_t q0 = tq_kv::dev_tq4_quantize(u.x * inv_rms);
  const uint32_t q1 = tq_kv::dev_tq4_quantize(u.y * inv_rms);
  const uint32_t q2 = tq_kv::dev_tq4_quantize(u.z * inv_rms);
  const uint32_t q3 = tq_kv::dev_tq4_quantize(u.w * inv_rms);
  const float c0 = tq_kv::dev_tq4_centroid(q0);
  const float c1 = tq_kv::dev_tq4_centroid(q1);
  const float c2 = tq_kv::dev_tq4_centroid(q2);
  const float c3 = tq_kv::dev_tq4_centroid(q3);
  const float uz = muse_wave_sum(u.x * c0 + u.y * c1 + u.z * c2 + u.w * c3);
  const float zz = muse_wave_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
  const float alpha = is_key ? ((uz > 1e-12f) ? (uu / uz) : rms)
                             : ((zz > 1e-12f) ? (uz / zz) : rms);
  out_pk = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
  out_sc = dev_f32_to_f16(alpha);
}

// ---------------------------------------------------------------------------
// 6b. House TurboQuant FWHT-128 TQ4 QK Weightless RMSNorm + NeoX RoPE/NoPE
//     + Zero-Upcode Q Forward-FWHT + TQ4 KV Write (head_dim == 128).
// Composes kps::keel::tq_kv::dev_fwht128_wave32_contig + dev_tq4_quantize!
// Row layout per token: [n_kv * 64 B packed 4-bit nibbles | n_kv * 2 B FP16 scales]
// padded to 16 B (tq4_row_bytes = ((n_kv * 66 + 15) & ~15)).
// Grid: (n_heads + n_kv, M, 1), Block: 32 (1 wave32 per head, 4 contiguous dims/lane!).
// ---------------------------------------------------------------------------
template <bool kIsKTq8>
__device__ __forceinline__ void muse_qk_norm_rope_kv_write_tq_impl(
    float* __restrict__ qkvg,
    uint8_t* __restrict__ k_cache_single,
    uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ slot_pos,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    float rope_theta,
    float qk_eps,
    float qk_scale_factor,
    int32_t salt_layer) noexcept {
  const int32_t h_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || h_idx >= n_heads + n_kv || head_dim != 128) return;

  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t d4 = lane << 2;
  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  float* row = qkvg + static_cast<size_t>(m) * stride;

  const int32_t pos = slot_pos ? slot_pos[m] : (pos0 + m);
  const bool is_q = (h_idx < n_heads);
  const int32_t kh = is_q ? h_idx : (h_idx - n_heads);
  const int32_t G = n_heads / n_kv;
  const uint32_t salt = tq_kv::dev_fwht_kv_salt(salt_layer, is_q ? (kh / G) : kh);
  float* vec = is_q ? (row + static_cast<size_t>(kh) * 128u)
                    : (row + static_cast<size_t>(2 * qdim) + static_cast<size_t>(kh) * 128u);

  float4 v = *reinterpret_cast<const float4*>(vec + d4);
  float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  ss = muse_wave_sum(ss);
  const float inv = rsqrtf(ss * (1.0f / 128.0f) + qk_eps) * (is_q ? qk_scale_factor : 1.0f);
  v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;

  if (rope_theta > 0.0f) {
    const float px = __shfl_xor(v.x, 16, 32);
    const float py = __shfl_xor(v.y, 16, 32);
    const float pz = __shfl_xor(v.z, 16, 32);
    const float pw = __shfl_xor(v.w, 16, 32);
    const bool is_hi = (lane >= 16);
    const int32_t d_pair0 = (lane & 15) << 2;
    float freqs[4];
    muse_rope128_freqs(pos, d_pair0, rope_theta, freqs);
    auto rot1 = [&](float self_v, float partner_v, float freq) __attribute__((always_inline)) -> float {
      float s_val, c_val;
      __sincosf(freq, &s_val, &c_val);
      return is_hi ? (self_v * c_val + partner_v * s_val) : (self_v * c_val - partner_v * s_val);
    };
    v.x = rot1(v.x, px, freqs[0]);
    v.y = rot1(v.y, py, freqs[1]);
    v.z = rot1(v.z, pz, freqs[2]);
    v.w = rot1(v.w, pw, freqs[3]);
  }

  tq_kv::dev_fwht128_wave32_contig(v, lane, /*inverse=*/false, salt);
  if (is_q) {
    *reinterpret_cast<float4*>(vec + d4) = v;
    return;
  }

  const float* vsrc = row + 2 * qdim + kvdim + static_cast<size_t>(kh) * 128u;
  float4 vv = *reinterpret_cast<const float4*>(vsrc + d4);
  tq_kv::dev_fwht128_wave32_contig(vv, lane, /*inverse=*/false, salt);

  const int32_t wpos = (swa_ring_cap > 0) ? (pos % swa_ring_cap) : pos;
  uint8_t* kc = slot_k_ptrs ? reinterpret_cast<uint8_t*>(slot_k_ptrs[m]) : k_cache_single;
  uint8_t* vc = slot_v_ptrs ? reinterpret_cast<uint8_t*>(slot_v_ptrs[m]) : v_cache_single;
  const int32_t k_rb = kIsKTq8 ? muse_tq8_row_bytes(n_kv) : tq4_row_bytes;
  uint8_t* krow = kc + static_cast<size_t>(wpos) * static_cast<size_t>(k_rb);
  uint8_t* vrow = vc + static_cast<size_t>(wpos) * static_cast<size_t>(tq4_row_bytes);
  if constexpr (kIsKTq8) {
    uint32_t k_pk4 = 0u;
    uint16_t k_sc = 0u;
    muse_quant_tq8_wave32(v, k_pk4, k_sc);
    reinterpret_cast<uint32_t*>(krow + static_cast<size_t>(kh) * 128u)[lane] = k_pk4;
    if (lane == 0) {
      *reinterpret_cast<uint16_t*>(krow + static_cast<size_t>(n_kv) * 128u + static_cast<size_t>(kh) * 2u) = k_sc;
    }
  } else {
    uint16_t k_pk = 0u, k_sc = 0u;
    muse_quant_tq4_wave32(v, true, k_pk, k_sc);
    reinterpret_cast<uint16_t*>(krow + static_cast<size_t>(kh) * 64u)[lane] = k_pk;
    if (lane == 0) {
      *reinterpret_cast<uint16_t*>(krow + static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kh) * 2u) = k_sc;
    }
  }
  uint16_t v_pk = 0u, v_sc = 0u;
  muse_quant_tq4_wave32(vv, false, v_pk, v_sc);
  reinterpret_cast<uint16_t*>(vrow + static_cast<size_t>(kh) * 64u)[lane] = v_pk;
  if (lane == 0) {
    *reinterpret_cast<uint16_t*>(vrow + static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kh) * 2u) = v_sc;
  }
}

extern "C" __global__ void __launch_bounds__(32) k_muse_qk_norm_rope_kv_write_tq4(
    float* __restrict__ qkvg,
    uint8_t* __restrict__ k_cache_single,
    uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ slot_pos,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    float rope_theta,
    float qk_eps,
    float qk_scale_factor,
    int32_t salt_layer) {
  muse_qk_norm_rope_kv_write_tq_impl<false>(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs, slot_pos,
      pos0, M, n_heads, n_kv, head_dim, swa_ring_cap, tq4_row_bytes,
      rope_theta, qk_eps, qk_scale_factor, salt_layer);
}

extern "C" __global__ void __launch_bounds__(32) k_muse_qk_norm_rope_kv_write_tq8k(
    float* __restrict__ qkvg,
    uint8_t* __restrict__ k_cache_single,
    uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ slot_pos,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    float rope_theta,
    float qk_eps,
    float qk_scale_factor,
    int32_t salt_layer) {
  muse_qk_norm_rope_kv_write_tq_impl<true>(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs, slot_pos,
      pos0, M, n_heads, n_kv, head_dim, swa_ring_cap, tq4_row_bytes,
      rope_theta, qk_eps, qk_scale_factor, salt_layer);
}

// ---------------------------------------------------------------------------
// 7. Hardware FP16 WMMA / Native CUDA MMA 16:1 GQA FlashAttention + Fused * sigmoid(gate).
// Works for n_heads / n_kv <= 16 and head_dim == 128 (Muse Glimmer 1.5: 32:2 = 16:1!).
// Each WG (128 threads = 4 wave32s) owns 1 KV head and all G = (n_heads/n_kv) Q heads for token m.
// Shared helper `muse_gqa16_attn_range` runs vectorized uint4 KV loads + zero-shuffle native
// Ampere/Blackwell mma.sync.m16n8k16 (CUDA) or 1-cycle v_wmma_f32_16x16x16_f16_w32 (RDNA3.5)
// over an arbitrary KV range [t_base, t_base + range_len), powering BOTH:
//   - k_muse_gqa16_wmma_attn_gate   (single-pass direct fused * sigmoid(gate), grid=(n_kv, M, 1))
//   - k_muse_gqa16_flash_split      (FlashDecoding Split-K over seq_len, grid=(n_kv, M, n_splits))
//   - k_muse_gqa16_flash_reduce_gate(exact LSE reduction + * sigmoid(gate), grid=(n_heads, M, 1))
// ---------------------------------------------------------------------------
struct MuseGqa16Shared {
  uint16_t sQ[16][136];
  union {
    uint16_t k[16][136];
    uint16_t vt[128][20];
  } sKV;
  float sS[4][16][16];
  uint16_t sP[16][20];
  float s_m[16];
  float s_l[16];
  float s_alpha[16];
};

__device__ __forceinline__ void muse_gqa16_load_q_init(
    MuseGqa16Shared& sh,
    const float* __restrict__ q_ptr,
    int32_t G,
    int32_t head_dim,
    int32_t tid) noexcept {
  const float scale = rsqrtf(static_cast<float>(head_dim));
  // 128 threads load 16 * 128 = 2048 floats via 256 float4 loads (2 per thread).
  const int32_t col4 = (tid & 31) << 2;
  const int32_t gh_base = tid >> 5;
#pragma unroll
  for (int32_t r = 0; r < 4; ++r) {
    const int32_t gh = gh_base + r * 4;
    if (gh < G) {
      const float4 qv = *reinterpret_cast<const float4*>(q_ptr + static_cast<size_t>(gh) * 128u + col4);
      sh.sQ[gh][col4 + 0] = dev_f32_to_f16(qv.x * scale);
      sh.sQ[gh][col4 + 1] = dev_f32_to_f16(qv.y * scale);
      sh.sQ[gh][col4 + 2] = dev_f32_to_f16(qv.z * scale);
      sh.sQ[gh][col4 + 3] = dev_f32_to_f16(qv.w * scale);
    } else {
      sh.sQ[gh][col4 + 0] = 0u;
      sh.sQ[gh][col4 + 1] = 0u;
      sh.sQ[gh][col4 + 2] = 0u;
      sh.sQ[gh][col4 + 3] = 0u;
    }
  }
  if (tid < 16) {
    sh.s_m[tid] = -1e30f;
    sh.s_l[tid] = 0.0f;
    sh.s_alpha[tid] = 0.0f;
  }
  __syncthreads();
}

__device__ __forceinline__ void muse_gqa16_load_k_tile(
    MuseGqa16Shared& sh,
    const uint16_t* __restrict__ kc,
    int32_t t_base,
    int32_t t_cnt,
    int32_t kvdim,
    int32_t kvh,
    int32_t swa_ring_cap,
    int32_t tid) noexcept {
  // 16 tokens * 128 FP16 = 256 uint4s -> 2 vectorized 128-bit loads per thread.
  const int32_t ti0 = tid >> 4;          // 0..7
  const int32_t d8 = (tid & 15) << 3;    // 0..120 (multiple of 8 FP16 = 16 bytes)
  const size_t kh_off = static_cast<size_t>(kvh) * 128u + static_cast<size_t>(d8);
#pragma unroll
  for (int32_t pass = 0; pass < 2; ++pass) {
    const int32_t ti = ti0 + pass * 8;
    uint4 v = {0u, 0u, 0u, 0u};
    if (ti < t_cnt) {
      const int32_t t_abs = t_base + ti;
      const int32_t slot_t = (swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs;
      v = *reinterpret_cast<const uint4*>(kc + static_cast<size_t>(slot_t) * kvdim + kh_off);
    }
    *reinterpret_cast<uint4*>(&sh.sKV.k[ti][d8]) = v;
  }
}

__device__ __forceinline__ void muse_gqa16_load_vt_tile(
    MuseGqa16Shared& sh,
    const uint16_t* __restrict__ vc,
    int32_t t_base,
    int32_t t_cnt,
    int32_t kvdim,
    int32_t kvh,
    int32_t swa_ring_cap,
    int32_t tid) noexcept {
  const int32_t ti0 = tid >> 4;
  const int32_t d8 = (tid & 15) << 3;
  const size_t kh_off = static_cast<size_t>(kvh) * 128u + static_cast<size_t>(d8);
#pragma unroll
  for (int32_t pass = 0; pass < 2; ++pass) {
    const int32_t ti = ti0 + pass * 8;
    uint4 v = {0u, 0u, 0u, 0u};
    if (ti < t_cnt) {
      const int32_t t_abs = t_base + ti;
      const int32_t slot_t = (swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs;
      v = *reinterpret_cast<const uint4*>(vc + static_cast<size_t>(slot_t) * kvdim + kh_off);
    }
    sh.sKV.vt[d8 + 0][ti] = static_cast<uint16_t>(v.x & 0xFFFFu);
    sh.sKV.vt[d8 + 1][ti] = static_cast<uint16_t>(v.x >> 16u);
    sh.sKV.vt[d8 + 2][ti] = static_cast<uint16_t>(v.y & 0xFFFFu);
    sh.sKV.vt[d8 + 3][ti] = static_cast<uint16_t>(v.y >> 16u);
    sh.sKV.vt[d8 + 4][ti] = static_cast<uint16_t>(v.z & 0xFFFFu);
    sh.sKV.vt[d8 + 5][ti] = static_cast<uint16_t>(v.z >> 16u);
    sh.sKV.vt[d8 + 6][ti] = static_cast<uint16_t>(v.w & 0xFFFFu);
    sh.sKV.vt[d8 + 7][ti] = static_cast<uint16_t>(v.w >> 16u);
  }
}

template <bool kIsKTq8 = false>
__device__ __forceinline__ void muse_gqa16_load_k_tile_tq4(
    MuseGqa16Shared& sh,
    const uint8_t* __restrict__ kc,
    int32_t t_base,
    int32_t t_cnt,
    int32_t tq4_row_bytes,
    int32_t n_kv,
    int32_t kvh,
    int32_t swa_ring_cap,
    int32_t tid) noexcept {
  // 16 tokens * 64 B (TQ4) or 128 B (TQ8) -> 2 coalesced loads/thread.
  const int32_t ti0 = tid >> 4;          // 0..7
  const int32_t w8 = tid & 15;           // 0..15 (8 dims)
  const int32_t d8 = w8 << 3;            // 0..120
  const int32_t k_rb = kIsKTq8 ? muse_tq8_row_bytes(n_kv) : tq4_row_bytes;
  const size_t pay_off = kIsKTq8 ? (static_cast<size_t>(kvh) * 128u + static_cast<size_t>(w8) * 8u)
                                 : (static_cast<size_t>(kvh) * 64u + static_cast<size_t>(w8) * 4u);
  const size_t sc_off = kIsKTq8 ? (static_cast<size_t>(n_kv) * 128u + static_cast<size_t>(kvh) * 2u)
                                : (static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u);
#pragma unroll
  for (int32_t pass = 0; pass < 2; ++pass) {
    const int32_t ti = ti0 + pass * 8;
    if (ti < t_cnt) {
      const int32_t t_abs = t_base + ti;
      const int32_t slot_t = (swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs;
      const uint8_t* rp = kc + static_cast<size_t>(slot_t) * static_cast<size_t>(k_rb);
      const float sc = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(rp + sc_off));
      if constexpr (kIsKTq8) {
        const uint2 pk8 = *reinterpret_cast<const uint2*>(rp + pay_off);
        *reinterpret_cast<uint4*>(&sh.sKV.k[ti][d8]) = tq_kv::dev_tq8_unpack8_f16(pk8, sc);
      } else {
        const uint32_t pk = *reinterpret_cast<const uint32_t*>(rp + pay_off);
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          sh.sKV.k[ti][d8 + j] = dev_f32_to_f16(tq_kv::dev_tq4_centroid((pk >> (j * 4)) & 0xFu) * sc);
        }
      }
    } else {
      *reinterpret_cast<uint4*>(&sh.sKV.k[ti][d8]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

__device__ __forceinline__ void muse_gqa16_load_vt_tile_tq4(
    MuseGqa16Shared& sh,
    const uint8_t* __restrict__ vc,
    int32_t t_base,
    int32_t t_cnt,
    int32_t tq4_row_bytes,
    int32_t n_kv,
    int32_t kvh,
    int32_t swa_ring_cap,
    int32_t tid) noexcept {
  const int32_t ti0 = tid >> 4;
  const int32_t w8 = tid & 15;
  const int32_t d8 = w8 << 3;
  const size_t pay_off = static_cast<size_t>(kvh) * 64u + static_cast<size_t>(w8) * 4u;
  const size_t sc_off = static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u;
#pragma unroll
  for (int32_t pass = 0; pass < 2; ++pass) {
    const int32_t ti = ti0 + pass * 8;
    if (ti < t_cnt) {
      const int32_t t_abs = t_base + ti;
      const int32_t slot_t = (swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs;
      const uint8_t* rp = vc + static_cast<size_t>(slot_t) * static_cast<size_t>(tq4_row_bytes);
      const uint32_t pk = *reinterpret_cast<const uint32_t*>(rp + pay_off);
      const float sc = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(rp + sc_off));
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) {
        sh.sKV.vt[d8 + j][ti] = dev_f32_to_f16(tq_kv::dev_tq4_centroid((pk >> (j * 4)) & 0xFu) * sc);
      }
    } else {
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) sh.sKV.vt[d8 + j][ti] = 0u;
    }
  }
}

__device__ __forceinline__ void muse_gqa16_online_softmax(
    MuseGqa16Shared& sh,
    int32_t t_cnt,
    int32_t tid) noexcept {
  if (tid < 16) {
    const int32_t gh = tid;
    float row_max = sh.s_m[gh];
#pragma unroll
    for (int32_t ti = 0; ti < 16; ++ti) {
      if (ti < t_cnt) {
        const float v = sh.sS[0][gh][ti] + sh.sS[1][gh][ti] + sh.sS[2][gh][ti] + sh.sS[3][gh][ti];
        sh.sS[0][gh][ti] = v;
        row_max = fmaxf(row_max, v);
      }
    }
    const float alpha = __expf(sh.s_m[gh] - row_max);
    float row_sum = sh.s_l[gh] * alpha;
#pragma unroll
    for (int32_t ti = 0; ti < 16; ++ti) {
      const float p = (ti < t_cnt) ? __expf(sh.sS[0][gh][ti] - row_max) : 0.0f;
      row_sum += p;
      sh.sP[gh][ti] = dev_f32_to_f16(p);
    }
    sh.s_m[gh] = row_max;
    sh.s_l[gh] = row_sum;
    sh.s_alpha[gh] = alpha;
  }
}

#if defined(__CUDACC__)
template <bool kTq4 = false, bool kIsKTq8 = false>
__device__ __forceinline__ void muse_gqa16_attn_range_cuda(
    MuseGqa16Shared& sh,
    const void* __restrict__ kc_raw,
    const void* __restrict__ vc_raw,
    int32_t t_base,
    int32_t range_len,
    int32_t kv_stride_or_dim,
    int32_t n_kv,
    int32_t kvh,
    int32_t swa_ring_cap,
    int32_t tid,
    int32_t wave,
    int32_t lane,
    float o_c[4][4]) noexcept {
  const int32_t gid = lane >> 2;     // 0..7
  const int32_t tid4 = lane & 3;     // 0..3
  const int32_t d_base = wave * 32;
  const int32_t c0 = tid4 * 2;
#pragma unroll
  for (int32_t t = 0; t < 4; ++t) {
    o_c[t][0] = 0.0f; o_c[t][1] = 0.0f; o_c[t][2] = 0.0f; o_c[t][3] = 0.0f;
  }

  for (int32_t tb = 0; tb < range_len; tb += 16) {
    const int32_t t_cnt = min(16, range_len - tb);
    if constexpr (kTq4) {
      muse_gqa16_load_k_tile_tq4<kIsKTq8>(sh, reinterpret_cast<const uint8_t*>(kc_raw),
                                          t_base + tb, t_cnt, kv_stride_or_dim, n_kv, kvh, swa_ring_cap, tid);
    } else {
      muse_gqa16_load_k_tile(sh, reinterpret_cast<const uint16_t*>(kc_raw),
                             t_base + tb, t_cnt, kv_stride_or_dim, kvh, swa_ring_cap, tid);
    }
    __syncthreads();

    // Native zero-shuffle Ampere/Blackwell Tensor Core Q*K^T (2 K-steps of 16 per warp = 32 dims)
    float sc_lo[4] = {0.f, 0.f, 0.f, 0.f};
    float sc_hi[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      const int32_t d = d_base + ks;
      uint32_t a0, a1, a2, a3;
      muse_cuda_load_a_m16k16(&sh.sQ[0][d], 136, gid, tid4, a0, a1, a2, a3);
      const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&sh.sKV.k[gid][d + c0]);
      const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&sh.sKV.k[gid][d + c0 + 8]);
      const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&sh.sKV.k[gid + 8][d + c0]);
      const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&sh.sKV.k[gid + 8][d + c0 + 8]);
      muse_cuda_mma_m16n8k16_f32_f16(sc_lo, a0, a1, a2, a3, b0_lo, b1_lo, sc_lo);
      muse_cuda_mma_m16n8k16_f32_f16(sc_hi, a0, a1, a2, a3, b0_hi, b1_hi, sc_hi);
    }
    sh.sS[wave][gid][c0]         = sc_lo[0];
    sh.sS[wave][gid][c0 + 1]     = sc_lo[1];
    sh.sS[wave][gid + 8][c0]     = sc_lo[2];
    sh.sS[wave][gid + 8][c0 + 1] = sc_lo[3];
    sh.sS[wave][gid][c0 + 8]     = sc_hi[0];
    sh.sS[wave][gid][c0 + 9]     = sc_hi[1];
    sh.sS[wave][gid + 8][c0 + 8] = sc_hi[2];
    sh.sS[wave][gid + 8][c0 + 9] = sc_hi[3];
    __syncthreads();

    muse_gqa16_online_softmax(sh, t_cnt, tid);
    if constexpr (kTq4) {
      muse_gqa16_load_vt_tile_tq4(sh, reinterpret_cast<const uint8_t*>(vc_raw),
                                  t_base + tb, t_cnt, kv_stride_or_dim, n_kv, kvh, swa_ring_cap, tid);
    } else {
      muse_gqa16_load_vt_tile(sh, reinterpret_cast<const uint16_t*>(vc_raw),
                              t_base + tb, t_cnt, kv_stride_or_dim, kvh, swa_ring_cap, tid);
    }
    __syncthreads();

    const float a_lo = sh.s_alpha[gid];
    const float a_hi = sh.s_alpha[gid + 8];
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      o_c[t][0] *= a_lo; o_c[t][1] *= a_lo;
      o_c[t][2] *= a_hi; o_c[t][3] *= a_hi;
    }

    uint32_t pa0, pa1, pa2, pa3;
    muse_cuda_load_a_m16k16(&sh.sP[0][0], 20, gid, tid4, pa0, pa1, pa2, pa3);
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      const int32_t dr = d_base + t * 8 + gid;
      const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sh.sKV.vt[dr][c0]);
      const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sh.sKV.vt[dr][c0 + 8]);
      muse_cuda_mma_m16n8k16_f32_f16(o_c[t], pa0, pa1, pa2, pa3, vb0, vb1, o_c[t]);
    }
    __syncthreads();
  }
}
#else
template <bool kTq4 = false, bool kIsKTq8 = false>
__device__ __forceinline__ void muse_gqa16_attn_range_hip(
    MuseGqa16Shared& sh,
    const void* __restrict__ kc_raw,
    const void* __restrict__ vc_raw,
    int32_t t_base,
    int32_t range_len,
    int32_t kv_stride_or_dim,
    int32_t n_kv,
    int32_t kvh,
    int32_t swa_ring_cap,
    int32_t tid,
    int32_t wave,
    int32_t lane,
    f32_vec8_t& o0,
    f32_vec8_t& o1) noexcept {
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t d_base = wave * 32;
  o0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  o1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int32_t tb = 0; tb < range_len; tb += 16) {
    const int32_t t_cnt = min(16, range_len - tb);
    if constexpr (kTq4) {
      muse_gqa16_load_k_tile_tq4<kIsKTq8>(sh, reinterpret_cast<const uint8_t*>(kc_raw),
                                          t_base + tb, t_cnt, kv_stride_or_dim, n_kv, kvh, swa_ring_cap, tid);
    } else {
      muse_gqa16_load_k_tile(sh, reinterpret_cast<const uint16_t*>(kc_raw),
                             t_base + tb, t_cnt, kv_stride_or_dim, kvh, swa_ring_cap, tid);
    }
    __syncthreads();

    f32_vec8_t sc_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    fp16_vec16_t qa, kb;
    __builtin_memcpy(&qa, &sh.sQ[l16][d_base + 0], 32);
    __builtin_memcpy(&kb, &sh.sKV.k[l16][d_base + 0], 32);
    sc_acc = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(qa, kb, sc_acc);
    __builtin_memcpy(&qa, &sh.sQ[l16][d_base + 16], 32);
    __builtin_memcpy(&kb, &sh.sKV.k[l16][d_base + 16], 32);
    sc_acc = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(qa, kb, sc_acc);
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      sh.sS[wave][kps::keel::gpu_compat::wmma_row_off(lhi, k)][l16] = sc_acc[k];
    }
    __syncthreads();

    muse_gqa16_online_softmax(sh, t_cnt, tid);
    if constexpr (kTq4) {
      muse_gqa16_load_vt_tile_tq4(sh, reinterpret_cast<const uint8_t*>(vc_raw),
                                  t_base + tb, t_cnt, kv_stride_or_dim, n_kv, kvh, swa_ring_cap, tid);
    } else {
      muse_gqa16_load_vt_tile(sh, reinterpret_cast<const uint16_t*>(vc_raw),
                              t_base + tb, t_cnt, kv_stride_or_dim, kvh, swa_ring_cap, tid);
    }
    __syncthreads();

#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const float a = sh.s_alpha[kps::keel::gpu_compat::wmma_row_off(lhi, k)];
      o0[k] *= a;
      o1[k] *= a;
    }
    fp16_vec16_t pa, vb0, vb1;
    __builtin_memcpy(&pa, &sh.sP[l16][0], 32);
    __builtin_memcpy(&vb0, &sh.sKV.vt[d_base + l16][0], 32);
    __builtin_memcpy(&vb1, &sh.sKV.vt[d_base + 16 + l16][0], 32);
    o0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(pa, vb0, o0);
    o1 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(pa, vb1, o1);
    __syncthreads();
  }
}
#endif

// Grid: (n_kv, M, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_wmma_attn_gate(
    const float* __restrict__ qkvg,
    const uint16_t* __restrict__ k_cache_single,
    const uint16_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,  // nullable
    const uint64_t* __restrict__ slot_v_ptrs,  // nullable
    const int32_t* __restrict__ slot_pos,      // nullable
    float* __restrict__ out_f32,               // [M, n_heads * hd]
    uint16_t* __restrict__ out_f16,            // [M, n_heads * hd] (nullable)
    uint16_t* __restrict__ out_bf16,           // [M, n_heads * hd] (nullable)
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap) {
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (kvh >= n_kv || m >= M) return;

  const int32_t G = n_heads / n_kv;
  const int32_t q_base = kvh * G;
  const int32_t qdim = n_heads * head_dim;
  const int32_t kvdim = n_kv * head_dim;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float* row = qkvg + static_cast<size_t>(m) * stride;
  const float* q_ptr = row + static_cast<size_t>(q_base) * head_dim;
  const float* g_ptr = row + qdim + static_cast<size_t>(q_base) * head_dim;

  const int32_t pos = slot_pos ? slot_pos[m] : (pos0 + m);
  const int32_t t_end = pos + 1;
  const int32_t t_start = (swa_window > 0 && t_end > swa_window) ? (t_end - swa_window) : 0;
  const int32_t seq_len = t_end - t_start;
  const uint16_t* kc = slot_k_ptrs ? reinterpret_cast<const uint16_t*>(slot_k_ptrs[m]) : k_cache_single;
  const uint16_t* vc = slot_v_ptrs ? reinterpret_cast<const uint16_t*>(slot_v_ptrs[m]) : v_cache_single;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  __shared__ MuseGqa16Shared sh;
  muse_gqa16_load_q_init(sh, q_ptr, G, head_dim, tid);

  const int32_t d_base = wave * 32;

#if defined(__CUDACC__)
  float o_c[4][4];
  muse_gqa16_attn_range_cuda<false>(sh, kc, vc, t_start, seq_len, kvdim, n_kv, kvh, swa_ring_cap, tid, wave, lane, o_c);
  float* om = out_f32 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * head_dim;
  uint16_t* of = out_f16 ? (out_f16 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * head_dim) : nullptr;
  uint16_t* ob = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * head_dim) : nullptr;
  const int32_t gid = lane >> 2;
  const int32_t c0 = (lane & 3) * 2;
  const float inv0 = (sh.s_l[gid] > 0.0f) ? (1.0f / sh.s_l[gid]) : 0.0f;
  const float inv1 = (sh.s_l[gid + 8] > 0.0f) ? (1.0f / sh.s_l[gid + 8]) : 0.0f;
#pragma unroll
  for (int32_t t = 0; t < 4; ++t) {
    const int32_t col0 = d_base + t * 8 + c0;
    if (gid < G) {
      const size_t i0 = static_cast<size_t>(gid) * 128u + col0;
      const float v0 = (o_c[t][0] * inv0) * muse_sigmoid(g_ptr[i0]);
      const float v1 = (o_c[t][1] * inv0) * muse_sigmoid(g_ptr[i0 + 1]);
      om[i0] = v0; om[i0 + 1] = v1;
      if (of) { of[i0] = dev_f32_to_f16(v0); of[i0 + 1] = dev_f32_to_f16(v1); }
      if (ob) { ob[i0] = dev_f32_to_bf16_rn(v0); ob[i0 + 1] = dev_f32_to_bf16_rn(v1); }
    }
    if (gid + 8 < G) {
      const size_t i1 = static_cast<size_t>(gid + 8) * 128u + col0;
      const float v2 = (o_c[t][2] * inv1) * muse_sigmoid(g_ptr[i1]);
      const float v3 = (o_c[t][3] * inv1) * muse_sigmoid(g_ptr[i1 + 1]);
      om[i1] = v2; om[i1 + 1] = v3;
      if (of) { of[i1] = dev_f32_to_f16(v2); of[i1 + 1] = dev_f32_to_f16(v3); }
      if (ob) { ob[i1] = dev_f32_to_bf16_rn(v2); ob[i1 + 1] = dev_f32_to_bf16_rn(v3); }
    }
  }
#else
  f32_vec8_t o0, o1;
  muse_gqa16_attn_range_hip<false>(sh, kc, vc, t_start, seq_len, kvdim, n_kv, kvh, swa_ring_cap, tid, wave, lane, o0, o1);
  float* om = out_f32 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * head_dim;
  uint16_t* of = out_f16 ? (out_f16 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * head_dim) : nullptr;
  uint16_t* ob = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * head_dim) : nullptr;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
    if (gh < G) {
      const float inv_l = (sh.s_l[gh] > 0.0f) ? (1.0f / sh.s_l[gh]) : 0.0f;
      const size_t idx0 = static_cast<size_t>(gh) * 128u + d_base + l16;
      const size_t idx1 = idx0 + 16;
      const float v0 = (o0[k] * inv_l) * muse_sigmoid(g_ptr[idx0]);
      const float v1 = (o1[k] * inv_l) * muse_sigmoid(g_ptr[idx1]);
      om[idx0] = v0; om[idx1] = v1;
      if (of) { of[idx0] = dev_f32_to_f16(v0); of[idx1] = dev_f32_to_f16(v1); }
      if (ob) { ob[idx0] = dev_f32_to_bf16_rn(v0); ob[idx1] = dev_f32_to_bf16_rn(v1); }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 7b. FlashDecoding Split-K Phase 1: partitions seq_len across blockIdx.z in [0..n_splits-1]
// so single-request and small-batch decode saturates all GPU SMs / CUs at 2K..1M context!
// Grid: (n_kv, M, n_splits), Block: 128.
// Partial buffers:
//   o_part: [M, n_heads, n_splits, head_dim] F32 (unnormalized sum exp(s - m_split) * V)
//   m_part: [M, n_heads, n_splits] F32
//   l_part: [M, n_heads, n_splits] F32
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_flash_split(
    const float* __restrict__ qkvg,
    const uint16_t* __restrict__ k_cache_single,
    const uint16_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ slot_pos,
    float* __restrict__ o_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t n_splits) {
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  if (kvh >= n_kv || m >= M || split_id >= n_splits) return;

  const int32_t G = n_heads / n_kv;
  const int32_t q_base = kvh * G;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const int32_t pos = slot_pos ? slot_pos[m] : (pos0 + m);
  const int32_t t_end = pos + 1;
  const int32_t t_start = (swa_window > 0 && t_end > swa_window) ? (t_end - swa_window) : 0;
  const int32_t seq_len = t_end - t_start;
  const int32_t chunk = (seq_len + n_splits - 1) / n_splits;
  const int32_t s_lo = split_id * chunk;
  const int32_t s_hi = min(seq_len, s_lo + chunk);
  const int32_t range_len = s_hi - s_lo;

  if (range_len <= 0) {
    if (tid < G) {
      const size_t ml_idx = (static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + tid)) * n_splits + split_id;
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const int32_t qdim = n_heads * head_dim;
  const int32_t kvdim = n_kv * head_dim;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float* q_ptr = qkvg + static_cast<size_t>(m) * stride + static_cast<size_t>(q_base) * head_dim;
  const uint16_t* kc = slot_k_ptrs ? reinterpret_cast<const uint16_t*>(slot_k_ptrs[m]) : k_cache_single;
  const uint16_t* vc = slot_v_ptrs ? reinterpret_cast<const uint16_t*>(slot_v_ptrs[m]) : v_cache_single;

  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d_base = wave * 32;
  __shared__ MuseGqa16Shared sh;
  muse_gqa16_load_q_init(sh, q_ptr, G, head_dim, tid);

#if defined(__CUDACC__)
  float o_c[4][4];
  muse_gqa16_attn_range_cuda<false>(sh, kc, vc, t_start + s_lo, range_len, kvdim, n_kv, kvh, swa_ring_cap, tid, wave, lane, o_c);
  const int32_t gid = lane >> 2;
  const int32_t c0 = (lane & 3) * 2;
#pragma unroll
  for (int32_t t = 0; t < 4; ++t) {
    const int32_t col0 = d_base + t * 8 + c0;
    if (gid < G) {
      const size_t o_base =
          ((static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + gid)) * n_splits + split_id) * 128u;
      o_part[o_base + col0] = o_c[t][0];
      o_part[o_base + col0 + 1] = o_c[t][1];
    }
    if (gid + 8 < G) {
      const size_t o_base =
          ((static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + gid + 8)) * n_splits + split_id) * 128u;
      o_part[o_base + col0] = o_c[t][2];
      o_part[o_base + col0 + 1] = o_c[t][3];
    }
  }
#else
  f32_vec8_t o0, o1;
  muse_gqa16_attn_range_hip<false>(sh, kc, vc, t_start + s_lo, range_len, kvdim, n_kv, kvh, swa_ring_cap, tid, wave, lane, o0, o1);
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
    if (gh < G) {
      const size_t o_base =
          ((static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + gh)) * n_splits + split_id) * 128u;
      o_part[o_base + d_base + l16] = o0[k];
      o_part[o_base + d_base + 16 + l16] = o1[k];
    }
  }
#endif
  if (tid < G) {
    const size_t ml_idx = (static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + tid)) * n_splits + split_id;
    m_part[ml_idx] = sh.s_m[tid];
    l_part[ml_idx] = sh.s_l[tid];
  }
}

// ---------------------------------------------------------------------------
// 7c. FlashDecoding Split-K Phase 2: Exact LSE reduction across n_splits <= 64
// + optional inverse FWHT-128 (when is_tq4 != 0) + fused * sigmoid(gate).
// Grid: (n_heads, M, 1), Block: 128 (1 thread per head_dim element!).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_flash_reduce_gate(
    const float* __restrict__ qkvg,
    const float* __restrict__ o_part,
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t n_splits,
    int32_t is_tq4,
    int32_t salt_layer) {
  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (qh >= n_heads || m >= M || d >= head_dim) return;

  __shared__ float s_m[64];
  __shared__ float s_l[64];
  __shared__ float s_w[64];
  __shared__ float s_o[128];
  __shared__ float s_inv_l;

  const size_t ml_base = (static_cast<size_t>(m) * n_heads + static_cast<size_t>(qh)) * n_splits;
  if (d < n_splits) {
    s_m[d] = m_part[ml_base + d];
    s_l[d] = l_part[ml_base + d];
  }
  __syncthreads();

  if (d == 0) {
    float m_tot = -1e30f;
    for (int32_t s = 0; s < n_splits; ++s) {
      if (s_l[s] > 0.0f) m_tot = fmaxf(m_tot, s_m[s]);
    }
    float l_tot = 0.0f;
    for (int32_t s = 0; s < n_splits; ++s) {
      if (s_l[s] > 0.0f) {
        const float w = __expf(s_m[s] - m_tot);
        s_w[s] = w;
        l_tot = fmaf(w, s_l[s], l_tot);
      } else {
        s_w[s] = 0.0f;
      }
    }
    s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  }
  __syncthreads();

  float o_acc = 0.0f;
  const size_t o_base = ml_base * static_cast<size_t>(head_dim) + static_cast<size_t>(d);
  for (int32_t s = 0; s < n_splits; ++s) {
    const float w = s_w[s];
    if (w > 0.0f) {
      o_acc = fmaf(w, o_part[o_base + static_cast<size_t>(s) * head_dim], o_acc);
    }
  }

  float o_val = o_acc * s_inv_l;
  if (is_tq4 != 0 && head_dim == 128) {
    s_o[d] = o_val;
    __syncthreads();
    if (d < 32) {
      float4 ov = *reinterpret_cast<const float4*>(&s_o[d * 4]);
      tq_kv::dev_fwht128_wave32_contig(ov, d, /*inverse=*/true,
                                       tq_kv::dev_fwht_kv_salt(salt_layer, qh / (n_heads / n_kv)));
      *reinterpret_cast<float4*>(&s_o[d * 4]) = ov;
    }
    __syncthreads();
    o_val = s_o[d];
  }

  const int32_t qdim = n_heads * head_dim;
  const int32_t kvdim = n_kv * head_dim;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float g = qkvg[static_cast<size_t>(m) * stride + qdim + static_cast<size_t>(qh) * head_dim + d];
  const float v = o_val * muse_sigmoid(g);
  const size_t out_idx = static_cast<size_t>(m) * qdim + static_cast<size_t>(qh) * head_dim + d;
  out_f32[out_idx] = v;
  if (out_f16) out_f16[out_idx] = dev_f32_to_f16(v);
  if (out_bf16) out_bf16[out_idx] = dev_f32_to_bf16_rn(v);
}

// ---------------------------------------------------------------------------
// 7d. House TurboQuant TQ4 Single-Pass Attention + Inverse FWHT-128 + * sigmoid(gate).
// Grid: (n_kv, M, 1), Block: 128.
// ---------------------------------------------------------------------------
template <bool kIsKTq8>
__device__ __forceinline__ void muse_gqa16_wmma_attn_gate_tq_impl(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ slot_pos,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t salt_layer) noexcept {
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (kvh >= n_kv || m >= M || head_dim != 128) return;

  const int32_t G = n_heads / n_kv;
  const int32_t q_base = kvh * G;
  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float* row = qkvg + static_cast<size_t>(m) * stride;
  const float* q_ptr = row + static_cast<size_t>(q_base) * 128u;
  const float* g_ptr = row + qdim + static_cast<size_t>(q_base) * 128u;

  const int32_t pos = slot_pos ? slot_pos[m] : (pos0 + m);
  const int32_t t_end = pos + 1;
  const int32_t t_start = (swa_window > 0 && t_end > swa_window) ? (t_end - swa_window) : 0;
  const int32_t seq_len = t_end - t_start;
  const uint8_t* kc = slot_k_ptrs ? reinterpret_cast<const uint8_t*>(slot_k_ptrs[m]) : k_cache_single;
  const uint8_t* vc = slot_v_ptrs ? reinterpret_cast<const uint8_t*>(slot_v_ptrs[m]) : v_cache_single;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  __shared__ MuseGqa16Shared sh;
  muse_gqa16_load_q_init(sh, q_ptr, G, 128, tid);

  const int32_t d_base = wave * 32;
#if defined(__CUDACC__)
  float o_c[4][4];
  muse_gqa16_attn_range_cuda<true, kIsKTq8>(sh, kc, vc, t_start, seq_len, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, wave, lane, o_c);
  const int32_t gid = lane >> 2;
  const int32_t c0 = (lane & 3) * 2;
  const float inv0 = (sh.s_l[gid] > 0.0f) ? (1.0f / sh.s_l[gid]) : 0.0f;
  const float inv1 = (sh.s_l[gid + 8] > 0.0f) ? (1.0f / sh.s_l[gid + 8]) : 0.0f;
  __syncthreads();
  float (*sO)[128] = reinterpret_cast<float (*)[128]>(&sh);
#pragma unroll
  for (int32_t t = 0; t < 4; ++t) {
    const int32_t col0 = d_base + t * 8 + c0;
    if (gid < G) {
      sO[gid][col0] = o_c[t][0] * inv0;
      sO[gid][col0 + 1] = o_c[t][1] * inv0;
    }
    if (gid + 8 < G) {
      sO[gid + 8][col0] = o_c[t][2] * inv1;
      sO[gid + 8][col0 + 1] = o_c[t][3] * inv1;
    }
  }
#else
  f32_vec8_t o0, o1;
  muse_gqa16_attn_range_hip<true, kIsKTq8>(sh, kc, vc, t_start, seq_len, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, wave, lane, o0, o1);
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  float inv_cache[8];
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
    inv_cache[k] = (gh < G && sh.s_l[gh] > 0.0f) ? (1.0f / sh.s_l[gh]) : 0.0f;
  }
  __syncthreads();
  float (*sO)[128] = reinterpret_cast<float (*)[128]>(&sh);
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
    if (gh < G) {
      sO[gh][d_base + l16] = o0[k] * inv_cache[k];
      sO[gh][d_base + 16 + l16] = o1[k] * inv_cache[k];
    }
  }
#endif
  __syncthreads();

  float* om = out_f32 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * 128u;
  uint16_t* of = out_f16 ? (out_f16 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * 128u) : nullptr;
  uint16_t* ob = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * 128u) : nullptr;
  const uint32_t salt = tq_kv::dev_fwht_kv_salt(salt_layer, kvh);
  const int32_t d4 = lane << 2;
  for (int32_t gh = wave; gh < G; gh += 4) {
    float4 ov = *reinterpret_cast<const float4*>(&sO[gh][d4]);
    tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true, salt);
    const size_t base = static_cast<size_t>(gh) * 128u + d4;
    const float4 gv = *reinterpret_cast<const float4*>(g_ptr + base);
    const float v0 = ov.x * muse_sigmoid(gv.x);
    const float v1 = ov.y * muse_sigmoid(gv.y);
    const float v2 = ov.z * muse_sigmoid(gv.z);
    const float v3 = ov.w * muse_sigmoid(gv.w);
    om[base + 0] = v0; om[base + 1] = v1; om[base + 2] = v2; om[base + 3] = v3;
    if (of) {
      of[base + 0] = dev_f32_to_f16(v0); of[base + 1] = dev_f32_to_f16(v1);
      of[base + 2] = dev_f32_to_f16(v2); of[base + 3] = dev_f32_to_f16(v3);
    }
    if (ob) {
      ob[base + 0] = dev_f32_to_bf16_rn(v0); ob[base + 1] = dev_f32_to_bf16_rn(v1);
      ob[base + 2] = dev_f32_to_bf16_rn(v2); ob[base + 3] = dev_f32_to_bf16_rn(v3);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_wmma_attn_gate_tq4(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ slot_pos,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t salt_layer) {
  muse_gqa16_wmma_attn_gate_tq_impl<false>(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs, slot_pos,
      out_f32, out_f16, out_bf16, pos0, M, n_heads, n_kv, head_dim,
      swa_window, swa_ring_cap, tq4_row_bytes, salt_layer);
}

extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_wmma_attn_gate_tq8k(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ slot_pos,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t salt_layer) {
  muse_gqa16_wmma_attn_gate_tq_impl<true>(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs, slot_pos,
      out_f32, out_f16, out_bf16, pos0, M, n_heads, n_kv, head_dim,
      swa_window, swa_ring_cap, tq4_row_bytes, salt_layer);
}

// ---------------------------------------------------------------------------
// 7e. House TurboQuant TQ4 FlashDecoding Split-K Phase 1 (3.56x lower KV BW!).
// Grid: (n_kv, M, n_splits), Block: 128.
// ---------------------------------------------------------------------------
template <bool kIsKTq8>
__device__ __forceinline__ void muse_gqa16_flash_split_tq_impl(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ slot_pos,
    float* __restrict__ o_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t n_splits) noexcept {
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  if (kvh >= n_kv || m >= M || split_id >= n_splits || head_dim != 128) return;

  const int32_t G = n_heads / n_kv;
  const int32_t q_base = kvh * G;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const int32_t pos = slot_pos ? slot_pos[m] : (pos0 + m);
  const int32_t t_end = pos + 1;
  const int32_t t_start = (swa_window > 0 && t_end > swa_window) ? (t_end - swa_window) : 0;
  const int32_t seq_len = t_end - t_start;
  const int32_t chunk = (seq_len + n_splits - 1) / n_splits;
  const int32_t s_lo = split_id * chunk;
  const int32_t s_hi = min(seq_len, s_lo + chunk);
  const int32_t range_len = s_hi - s_lo;

  if (range_len <= 0) {
    if (tid < G) {
      const size_t ml_idx = (static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + tid)) * n_splits + split_id;
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float* q_ptr = qkvg + static_cast<size_t>(m) * stride + static_cast<size_t>(q_base) * 128u;
  const uint8_t* kc = slot_k_ptrs ? reinterpret_cast<const uint8_t*>(slot_k_ptrs[m]) : k_cache_single;
  const uint8_t* vc = slot_v_ptrs ? reinterpret_cast<const uint8_t*>(slot_v_ptrs[m]) : v_cache_single;

  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d_base = wave * 32;
  __shared__ MuseGqa16Shared sh;
  muse_gqa16_load_q_init(sh, q_ptr, G, 128, tid);

#if defined(__CUDACC__)
  float o_c[4][4];
  muse_gqa16_attn_range_cuda<true, kIsKTq8>(sh, kc, vc, t_start + s_lo, range_len, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, wave, lane, o_c);
  const int32_t gid = lane >> 2;
  const int32_t c0 = (lane & 3) * 2;
#pragma unroll
  for (int32_t t = 0; t < 4; ++t) {
    const int32_t col0 = d_base + t * 8 + c0;
    if (gid < G) {
      const size_t o_base =
          ((static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + gid)) * n_splits + split_id) * 128u;
      o_part[o_base + col0] = o_c[t][0];
      o_part[o_base + col0 + 1] = o_c[t][1];
    }
    if (gid + 8 < G) {
      const size_t o_base =
          ((static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + gid + 8)) * n_splits + split_id) * 128u;
      o_part[o_base + col0] = o_c[t][2];
      o_part[o_base + col0 + 1] = o_c[t][3];
    }
  }
#else
  f32_vec8_t o0, o1;
  muse_gqa16_attn_range_hip<true, kIsKTq8>(sh, kc, vc, t_start + s_lo, range_len, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, wave, lane, o0, o1);
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
    if (gh < G) {
      const size_t o_base =
          ((static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + gh)) * n_splits + split_id) * 128u;
      o_part[o_base + d_base + l16] = o0[k];
      o_part[o_base + d_base + 16 + l16] = o1[k];
    }
  }
#endif
  if (tid < G) {
    const size_t ml_idx = (static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + tid)) * n_splits + split_id;
    m_part[ml_idx] = sh.s_m[tid];
    l_part[ml_idx] = sh.s_l[tid];
  }
}

extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_flash_split_tq4(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ slot_pos,
    float* __restrict__ o_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t n_splits) {
  muse_gqa16_flash_split_tq_impl<false>(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs, slot_pos,
      o_part, m_part, l_part, pos0, M, n_heads, n_kv, head_dim,
      swa_window, swa_ring_cap, tq4_row_bytes, n_splits);
}

extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_flash_split_tq8k(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ slot_pos,
    float* __restrict__ o_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t n_splits) {
  muse_gqa16_flash_split_tq_impl<true>(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs, slot_pos,
      o_part, m_part, l_part, pos0, M, n_heads, n_kv, head_dim,
      swa_window, swa_ring_cap, tq4_row_bytes, n_splits);
}

// ---------------------------------------------------------------------------
// 7f. FlashAttention-2 Q-Block Prefill (FP16 KV, Q_block = 16, K_block = 32, G_tile = 4).
// Eliminates M-fold KV cache reloads during prefill, fuses * sigmoid(attn_gate).
// Grid: (n_kv * ((G + 3) / 4), (M + 15) / 16, 1), Block: 128 (4 waves = 4 Q heads/WG).
// ---------------------------------------------------------------------------
#if !defined(__CUDACC__)
template <bool USE_SOUT, typename EpilogueFn>
__device__ __forceinline__ void muse_gqa16_prefill_fa2_f16_amd_impl(
    const float* __restrict__ qkvg,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    EpilogueFn&& epilogue) noexcept {
  if (head_dim != 128 || M <= 0) return;
  const int32_t G = n_heads / n_kv;
  const int32_t g_grp_cnt = (G + 3) / 4;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = bx / g_grp_cnt;
  const int32_t g_grp = bx - kvh * g_grp_cnt;
  const int32_t q_base = static_cast<int32_t>(blockIdx.y) * 16;
  const int32_t q_cnt = min(16, M - q_base);
  if (kvh >= n_kv || q_cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gh = g_grp * 4 + wave;
  const bool active_wave = (gh < G);
  const int32_t qh = kvh * G + gh;

  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float scale = rsqrtf(128.0f);

  union Fa2Shared {
    struct {
      union {
        uint16_t k[32][136];
        uint16_t vt[128][36];
      } sKV;
      uint16_t sP[4][16][36];
    } kvp;
    float sOut[4][2][128];
  };
  __shared__ Fa2Shared sh;

  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  fp16_vec16_t q_frag[8];
  if (active_wave && l16 < q_cnt) {
    const float* qp = qkvg + static_cast<size_t>(q_base + l16) * stride + static_cast<size_t>(qh) * 128u;
#pragma unroll
    for (int32_t ks = 0; ks < 8; ++ks) {
      const int32_t d = ks * 16;
      const float4 q0 = *reinterpret_cast<const float4*>(qp + d + 0);
      const float4 q1 = *reinterpret_cast<const float4*>(qp + d + 4);
      const float4 q2 = *reinterpret_cast<const float4*>(qp + d + 8);
      const float4 q3 = *reinterpret_cast<const float4*>(qp + d + 12);
      q_frag[ks][0]  = static_cast<fp16_t>(q0.x * scale);
      q_frag[ks][1]  = static_cast<fp16_t>(q0.y * scale);
      q_frag[ks][2]  = static_cast<fp16_t>(q0.z * scale);
      q_frag[ks][3]  = static_cast<fp16_t>(q0.w * scale);
      q_frag[ks][4]  = static_cast<fp16_t>(q1.x * scale);
      q_frag[ks][5]  = static_cast<fp16_t>(q1.y * scale);
      q_frag[ks][6]  = static_cast<fp16_t>(q1.z * scale);
      q_frag[ks][7]  = static_cast<fp16_t>(q1.w * scale);
      q_frag[ks][8]  = static_cast<fp16_t>(q2.x * scale);
      q_frag[ks][9]  = static_cast<fp16_t>(q2.y * scale);
      q_frag[ks][10] = static_cast<fp16_t>(q2.z * scale);
      q_frag[ks][11] = static_cast<fp16_t>(q2.w * scale);
      q_frag[ks][12] = static_cast<fp16_t>(q3.x * scale);
      q_frag[ks][13] = static_cast<fp16_t>(q3.y * scale);
      q_frag[ks][14] = static_cast<fp16_t>(q3.z * scale);
      q_frag[ks][15] = static_cast<fp16_t>(q3.w * scale);
    }
  } else {
#pragma unroll
    for (int32_t ks = 0; ks < 8; ++ks) {
#pragma unroll
      for (int32_t i = 0; i < 16; ++i) q_frag[ks][i] = static_cast<fp16_t>(0.0f);
    }
  }
  f32_vec8_t o_acc[8];
#pragma unroll
  for (int32_t db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_cur[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float l_cur[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int32_t wg_t_end = pos0 + q_base + q_cnt;
  const int32_t wg_t_start = (swa_window > 0 && (pos0 + q_base + 1) > swa_window)
      ? (pos0 + q_base + 1 - swa_window) : 0;

  const int32_t ti0 = tid >> 4;        // 0..7
  const int32_t d8 = (tid & 15) << 3;  // 0..120
  const size_t kh_off = static_cast<size_t>(kvh) * 128u + static_cast<size_t>(d8);

  for (int32_t kb = wg_t_start; kb < wg_t_end; kb += 32) {
    const int32_t t_cnt = min(32, wg_t_end - kb);
#pragma unroll
    for (int32_t pass = 0; pass < 4; ++pass) {
      const int32_t ti = ti0 + pass * 8;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      if (ti < t_cnt) {
        const int32_t t_abs = kb + ti;
        const int32_t slot_t = (swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs;
        kv = *reinterpret_cast<const uint4*>(k_cache + static_cast<size_t>(slot_t) * kvdim + kh_off);
      }
      *reinterpret_cast<uint4*>(&sh.kvp.sKV.k[ti][d8]) = kv;
    }
    __syncthreads();

    f32_vec8_t s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (active_wave) {
#pragma unroll
      for (int32_t ks = 0; ks < 8; ++ks) {
        const int32_t d = ks * 16;
        fp16_vec16_t kb0, kb1;
        __builtin_memcpy(&kb0, &sh.kvp.sKV.k[l16][d], 32);
        __builtin_memcpy(&kb1, &sh.kvp.sKV.k[16 + l16][d], 32);
        s0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(q_frag[ks], kb0, s0);
        s1 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(q_frag[ks], kb1, s1);
      }
    }
    __syncthreads();

#pragma unroll
    for (int32_t pass = 0; pass < 4; ++pass) {
      const int32_t ti = ti0 + pass * 8;
      uint4 vv = make_uint4(0u, 0u, 0u, 0u);
      if (ti < t_cnt) {
        const int32_t t_abs = kb + ti;
        const int32_t slot_t = (swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs;
        vv = *reinterpret_cast<const uint4*>(v_cache + static_cast<size_t>(slot_t) * kvdim + kh_off);
      }
      sh.kvp.sKV.vt[d8 + 0][ti] = static_cast<uint16_t>(vv.x & 0xFFFFu);
      sh.kvp.sKV.vt[d8 + 1][ti] = static_cast<uint16_t>(vv.x >> 16u);
      sh.kvp.sKV.vt[d8 + 2][ti] = static_cast<uint16_t>(vv.y & 0xFFFFu);
      sh.kvp.sKV.vt[d8 + 3][ti] = static_cast<uint16_t>(vv.y >> 16u);
      sh.kvp.sKV.vt[d8 + 4][ti] = static_cast<uint16_t>(vv.z & 0xFFFFu);
      sh.kvp.sKV.vt[d8 + 5][ti] = static_cast<uint16_t>(vv.z >> 16u);
      sh.kvp.sKV.vt[d8 + 6][ti] = static_cast<uint16_t>(vv.w & 0xFFFFu);
      sh.kvp.sKV.vt[d8 + 7][ti] = static_cast<uint16_t>(vv.w >> 16u);
    }

    if (active_wave) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t r_local = kps::keel::gpu_compat::wmma_row_off(lhi, k);
        const int32_t q_pos = pos0 + q_base + r_local;
        const int32_t ts = (swa_window > 0 && (q_pos + 1) > swa_window) ? (q_pos + 1 - swa_window) : 0;
        const int32_t te = q_pos + 1;
        const int32_t kp0 = kb + l16;
        const int32_t kp1 = kb + 16 + l16;
        const bool v0 = (r_local < q_cnt) && (l16 < t_cnt) && (kp0 >= ts) && (kp0 < te);
        const bool v1 = (r_local < q_cnt) && (16 + l16 < t_cnt) && (kp1 >= ts) && (kp1 < te);
        const float x0 = v0 ? s0[k] : -INFINITY;
        const float x1 = v1 ? s1[k] : -INFINITY;
        float tmax = fmaxf(x0, x1);
        tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));
        if (isfinite(tmax)) {
          const float m_new = fmaxf(m_cur[k], tmax);
          const float alpha = isfinite(m_cur[k]) ? __expf(m_cur[k] - m_new) : 0.0f;
          const float p0 = v0 ? __expf(x0 - m_new) : 0.0f;
          const float p1 = v1 ? __expf(x1 - m_new) : 0.0f;
          float psum = p0 + p1;
          psum += __shfl_xor(psum, 8, 16);
          psum += __shfl_xor(psum, 4, 16);
          psum += __shfl_xor(psum, 2, 16);
          psum += __shfl_xor(psum, 1, 16);
          m_cur[k] = m_new;
          l_cur[k] = l_cur[k] * alpha + psum;
#pragma unroll
          for (int32_t db = 0; db < 8; ++db) o_acc[db][k] *= alpha;
          sh.kvp.sP[wave][r_local][l16] = dev_f32_to_f16(p0);
          sh.kvp.sP[wave][r_local][16 + l16] = dev_f32_to_f16(p1);
        } else {
          sh.kvp.sP[wave][r_local][l16] = 0u;
          sh.kvp.sP[wave][r_local][16 + l16] = 0u;
        }
      }
    }
    __syncthreads();

    if (active_wave) {
#pragma unroll 1
      for (int32_t kt = 0; kt < 2; ++kt) {
        if (kt * 16 >= t_cnt) break;
        const int32_t k_off = kt * 16;
        fp16_vec16_t pa, vb;
        __builtin_memcpy(&pa, &sh.kvp.sP[wave][l16][k_off], 32);
#pragma unroll
        for (int32_t db = 0; db < 8; ++db) {
          __builtin_memcpy(&vb, &sh.kvp.sKV.vt[db * 16 + l16][k_off], 32);
          o_acc[db] = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(pa, vb, o_acc[db]);
        }
      }
    }
    if (kb + 32 < wg_t_end) __syncthreads();
  }

  if constexpr (USE_SOUT) {
    __syncthreads();
  }
  if (!active_wave) return;
  epilogue(o_acc, l_cur, qkvg, q_base, q_cnt, qh, qdim, n_heads, stride, lane, l16, lhi, sh.sOut[wave]);
}

// Fused FP16 KV prefill FA2 -> block-32 Q8_1 epilogue (eliminates attn_out F32 + act_f16/bf16 + quant_x_q8_1!).
extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_prefill_fa2_f16_q8_1(
    const float* __restrict__ qkvg,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap) {
  muse_gqa16_prefill_fa2_f16_amd_impl<true>(
      qkvg, k_cache, v_cache, pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap,
      [&](const f32_vec8_t o_acc[8], const float l_cur[8], const float* qkvg_p,
          int32_t q_base, int32_t q_cnt, int32_t qh, int32_t qdim, int32_t /*n_heads_v*/,
          int32_t stride, int32_t lane, int32_t l16, int32_t lhi, float (*sOut)[128])
          __attribute__((always_inline)) {
#pragma unroll 1
        for (int32_t k = 0; k < 8; ++k) {
          const int32_t r_my = kps::keel::gpu_compat::wmma_row_off(lhi, k);
          if (r_my < q_cnt) {
            const int32_t r_abs = q_base + r_my;
            const float inv_l = (l_cur[k] > 0.0f) ? (1.0f / l_cur[k]) : 0.0f;
            const float* gp = qkvg_p + static_cast<size_t>(r_abs) * stride + qdim + static_cast<size_t>(qh) * 128u;
#pragma unroll
            for (int32_t db = 0; db < 8; ++db) {
              const int32_t d = db * 16 + l16;
              sOut[lhi][d] = (o_acc[db][k] * inv_l) * muse_sigmoid(gp[d]);
            }
          }
          kps::keel::gpu_compat::wait_lds();
#pragma unroll
          for (int32_t h = 0; h < 2; ++h) {
            const int32_t r_loc = kps::keel::gpu_compat::wmma_row_off(h, k);
            if (r_loc < q_cnt) {
              const float4 v = *reinterpret_cast<const float4*>(&sOut[h][lane << 2]);
              muse_quant_q8_block32_x4_wave32(v, lane, out_qs, out_qd, q_base + r_loc, qh, qdim);
            }
          }
        }
      });
}
#endif

extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_prefill_fa2(
    const float* __restrict__ qkvg,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap) {
#if !defined(__CUDACC__)
  muse_gqa16_prefill_fa2_f16_amd_impl<false>(
      qkvg, k_cache, v_cache, pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap,
      [&](const f32_vec8_t o_acc[8], const float l_cur[8], const float* qkvg_p,
          int32_t q_base, int32_t q_cnt, int32_t qh, int32_t qdim, int32_t /*n_heads_v*/,
          int32_t stride, int32_t /*lane*/, int32_t l16, int32_t lhi, float (*/*sOut*/)[128])
          __attribute__((always_inline)) {
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          const int32_t r_local = kps::keel::gpu_compat::wmma_row_off(lhi, k);
          if (r_local < q_cnt) {
            const int32_t r_abs = q_base + r_local;
            const float inv_l = (l_cur[k] > 0.0f) ? (1.0f / l_cur[k]) : 0.0f;
            const float* gp = qkvg_p + static_cast<size_t>(r_abs) * stride + qdim + static_cast<size_t>(qh) * 128u;
            const size_t o_off = static_cast<size_t>(r_abs) * qdim + static_cast<size_t>(qh) * 128u;
#pragma unroll
            for (int32_t db = 0; db < 8; ++db) {
              const int32_t d = db * 16 + l16;
              const float v = (o_acc[db][k] * inv_l) * muse_sigmoid(gp[d]);
              out_f32[o_off + d] = v;
              if (out_f16) out_f16[o_off + d] = dev_f32_to_f16(v);
              if (out_bf16) out_bf16[o_off + d] = dev_f32_to_bf16_rn(v);
            }
          }
        }
      });
#else
  if (head_dim != 128 || M <= 0) return;
  const int32_t G = n_heads / n_kv;
  const int32_t g_grp_cnt = (G + 3) / 4;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = bx / g_grp_cnt;
  const int32_t g_grp = bx - kvh * g_grp_cnt;
  const int32_t q_base = static_cast<int32_t>(blockIdx.y) * 16;
  const int32_t q_cnt = min(16, M - q_base);
  if (kvh >= n_kv || q_cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gh = g_grp * 4 + wave;
  const bool active_wave = (gh < G);
  const int32_t qh = kvh * G + gh;

  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float scale = rsqrtf(128.0f);

  // Keys and values of the 32 positions after these are on their way while these are worked on; both used to be waited for,
  // one after the other, with four stops a tile.
  struct Fa2Shared {
    alignas(16) uint16_t k[2][32][136];
    alignas(16) uint16_t v[2][32][136];
    alignas(16) uint16_t p[4][16][40];
  };
  __shared__ Fa2Shared sh;

  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t c0 = tid4 * 2;
  uint32_t q_a0[8], q_a1[8], q_a2[8], q_a3[8];
  auto pack2_scaled = [&](const float* p) __attribute__((always_inline)) -> uint32_t {
    const float2 f = *reinterpret_cast<const float2*>(p);
    const __half2 h2 = __floats2half2_rn(f.x * scale, f.y * scale);
    uint32_t out;
    __builtin_memcpy(&out, &h2, 4);
    return out;
  };
  if (active_wave) {
    const int32_t r0 = q_base + gid;
    const int32_t r1 = q_base + gid + 8;
    const float* qp0 = (gid < q_cnt) ? (qkvg + static_cast<size_t>(r0) * stride + static_cast<size_t>(qh) * 128u) : nullptr;
    const float* qp1 = (gid + 8 < q_cnt) ? (qkvg + static_cast<size_t>(r1) * stride + static_cast<size_t>(qh) * 128u) : nullptr;
#pragma unroll
    for (int32_t ks = 0; ks < 8; ++ks) {
      const int32_t d = ks * 16 + c0;
      q_a0[ks] = qp0 ? pack2_scaled(qp0 + d) : 0u;
      q_a1[ks] = qp1 ? pack2_scaled(qp1 + d) : 0u;
      q_a2[ks] = qp0 ? pack2_scaled(qp0 + d + 8) : 0u;
      q_a3[ks] = qp1 ? pack2_scaled(qp1 + d + 8) : 0u;
    }
  }
  float o_c[16][4];
#pragma unroll
  for (int32_t t = 0; t < 16; ++t) {
    o_c[t][0] = 0.0f; o_c[t][1] = 0.0f; o_c[t][2] = 0.0f; o_c[t][3] = 0.0f;
  }
  float m_lo = -INFINITY, l_lo = 0.0f;
  float m_hi = -INFINITY, l_hi = 0.0f;

  const int32_t wg_t_end = pos0 + q_base + q_cnt;
  const int32_t wg_t_start = (swa_window > 0 && (pos0 + q_base + 1) > swa_window)
      ? (pos0 + q_base + 1 - swa_window) : 0;
  const auto starts_at = [&](int32_t q_pos) __attribute__((always_inline)) {
    return (swa_window > 0 && (q_pos + 1) > swa_window) ? (q_pos + 1 - swa_window) : 0;
  };
  // Positions every one of the sixteen rows sees.
  const int32_t open_from = starts_at(pos0 + q_base + 15), open_to = pos0 + q_base + 1;

  const int32_t ti0 = tid >> 4;        // 0..7
  const int32_t d8 = (tid & 15) << 3;  // 0..120
  const size_t kh_off = static_cast<size_t>(kvh) * 128u + static_cast<size_t>(d8);
  const auto fetch = [&](int32_t buf, int32_t kb) __attribute__((always_inline)) {
#pragma unroll
    for (int32_t pass = 0; pass < 4; ++pass) {
      const int32_t ti = ti0 + pass * 8;
      const bool in = kb + ti < wg_t_end;
      const int32_t t_abs = kb + ti;
      const size_t at = in ? static_cast<size_t>((swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs) * kvdim + kh_off : 0u;
      muse_cuda_fetch_16b(&sh.k[buf][ti][d8], k_cache + at, in);
      muse_cuda_fetch_16b(&sh.v[buf][ti][d8], v_cache + at, in);
    }
    muse_cuda_fetch_commit();
  };
  const auto weigh = [&](int32_t r_local, const float (&x)[8], float m_new, bool all, float (&p)[8]) __attribute__((always_inline)) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) p[k] = (all || isfinite(x[k])) ? __expf(x[k] - m_new) : 0.0f;
#pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
      *reinterpret_cast<uint32_t*>(&sh.p[wave][r_local][k * 8 + c0]) =
          static_cast<uint32_t>(dev_f32_to_f16(p[k * 2])) | (static_cast<uint32_t>(dev_f32_to_f16(p[k * 2 + 1])) << 16);
    }
  };
  const auto widest = [&](const float (&x)[8]) __attribute__((always_inline)) {
    float t = fmaxf(fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])), fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7])));
    t = fmaxf(t, __shfl_xor_sync(0xFFFFFFFFu, t, 1, 4));
    return fmaxf(t, __shfl_xor_sync(0xFFFFFFFFu, t, 2, 4));
  };
  // The whole warp must come here, also for rows with nothing in sight: lanes trade values for all of it at once.
  const auto sum_of = [&](const float (&p)[8]) __attribute__((always_inline)) {
    float t = (p[0] + p[1] + p[2] + p[3]) + (p[4] + p[5] + p[6] + p[7]);
    t += __shfl_xor_sync(0xFFFFFFFFu, t, 1, 4);
    return t + __shfl_xor_sync(0xFFFFFFFFu, t, 2, 4);
  };
  const auto carry = [&](float psum, float m_new, float alpha, float& m_r, float& l_r, int32_t o_slot) __attribute__((always_inline)) {
    m_r = m_new;
    l_r = l_r * alpha + psum;
#pragma unroll
    for (int32_t t = 0; t < 16; ++t) {
      o_c[t][o_slot + 0] *= alpha;
      o_c[t][o_slot + 1] *= alpha;
    }
  };

  int32_t buf = 0;
  if (wg_t_start < wg_t_end) fetch(0, wg_t_start);
  for (int32_t kb = wg_t_start; kb < wg_t_end; kb += 32, buf ^= 1) {
    const int32_t t_cnt = min(32, wg_t_end - kb);
    muse_cuda_fetch_wait<0>();
    __syncthreads();  // these positions are in, and nobody still reads the buffers the next ones go to
    if (kb + 32 < wg_t_end) fetch(buf ^ 1, kb + 32);
    if (!active_wave) continue;

    float s[4][4];  // positions 0..7, 8..15, 16..23, 24..31 against rows gid and gid + 8
#pragma unroll
    for (int32_t t = 0; t < 16; ++t) s[t >> 2][t & 3] = 0.f;
#pragma unroll
    for (int32_t ks = 0; ks < 8; ++ks) {
#pragma unroll
      for (int32_t half = 0; half < 2; ++half) {
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        muse_cuda_ldmatrix_x4_b16(b0_lo, b1_lo, b0_hi, b1_hi,
                                  &sh.k[buf][half * 16 + (lane & 7) + (lane >> 4) * 8][ks * 16 + (lane & 8)]);
        muse_cuda_mma_m16n8k16_f32_f16(s[half * 2], q_a0[ks], q_a1[ks], q_a2[ks], q_a3[ks], b0_lo, b1_lo, s[half * 2]);
        muse_cuda_mma_m16n8k16_f32_f16(s[half * 2 + 1], q_a0[ks], q_a1[ks], q_a2[ks], q_a3[ks], b0_hi, b1_hi, s[half * 2 + 1]);
      }
    }

    const bool open = q_cnt == 16 && t_cnt == 32 && kb >= open_from && kb + 32 <= open_to;
    const auto row = [&](int32_t r_local, int32_t o, float& m_r, float& l_r) __attribute__((always_inline)) {
      float x[8] = {s[0][o], s[0][o + 1], s[1][o], s[1][o + 1], s[2][o], s[2][o + 1], s[3][o], s[3][o + 1]};
      float p[8];
      if (open) {  // no question a place; before the first tile m_r is minus infinity and its exponential zero
        const float m_new = fmaxf(m_r, widest(x));
        weigh(r_local, x, m_new, true, p);
        carry(sum_of(p), m_new, __expf(m_r - m_new), m_r, l_r, o);
        return;
      }
      const int32_t q_pos = pos0 + q_base + r_local;
      const int32_t ts = starts_at(q_pos), te = q_pos + 1;
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t kl = (k >> 1) * 8 + c0 + (k & 1), kp = kb + kl;
        if (!(r_local < q_cnt && kl < t_cnt && kp >= ts && kp < te)) x[k] = -INFINITY;
      }
      const float tmax = widest(x);
      const bool row_valid = isfinite(tmax);
      const float m_new = row_valid ? fmaxf(m_r, tmax) : m_r;
      weigh(r_local, x, m_new, false, p);
      const float psum = sum_of(p);
      if (row_valid) carry(psum, m_new, isfinite(m_r) ? __expf(m_r - m_new) : 0.0f, m_r, l_r, o);
    };
    row(gid, 0, m_lo, l_lo);
    row(gid + 8, 2, m_hi, l_hi);
    __syncwarp();

#pragma unroll
    for (int32_t kt = 0; kt < 2; ++kt) {
      if (kt * 16 >= t_cnt) break;
      uint32_t pa0, pa1, pa2, pa3;
      muse_cuda_ldmatrix_x4_b16(pa0, pa1, pa2, pa3, &sh.p[wave][lane & 15][kt * 16 + (lane >> 4) * 8]);
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        uint32_t vb0_lo, vb1_lo, vb0_hi, vb1_hi;
        muse_cuda_ldmatrix_x4_trans_b16(vb0_lo, vb1_lo, vb0_hi, vb1_hi,
                                        &sh.v[buf][kt * 16 + (lane & 15)][db * 16 + (lane >> 4) * 8]);
        muse_cuda_mma_m16n8k16_f32_f16(o_c[db * 2 + 0], pa0, pa1, pa2, pa3, vb0_lo, vb1_lo, o_c[db * 2 + 0]);
        muse_cuda_mma_m16n8k16_f32_f16(o_c[db * 2 + 1], pa0, pa1, pa2, pa3, vb0_hi, vb1_hi, o_c[db * 2 + 1]);
      }
    }
  }

  if (!active_wave) return;
#if defined(__CUDACC__)
  const float inv0 = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  const float inv1 = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
  const int32_t r0 = q_base + gid;
  const int32_t r1 = q_base + gid + 8;
  const float* gp0 = (gid < q_cnt) ? (qkvg + static_cast<size_t>(r0) * stride + qdim + static_cast<size_t>(qh) * 128u) : nullptr;
  const float* gp1 = (gid + 8 < q_cnt) ? (qkvg + static_cast<size_t>(r1) * stride + qdim + static_cast<size_t>(qh) * 128u) : nullptr;
  const size_t o_off0 = static_cast<size_t>(r0) * qdim + static_cast<size_t>(qh) * 128u;
  const size_t o_off1 = static_cast<size_t>(r1) * qdim + static_cast<size_t>(qh) * 128u;
#pragma unroll
  for (int32_t t = 0; t < 16; ++t) {
    const int32_t col0 = t * 8 + c0;
    if (gp0) {
      const float v0 = (o_c[t][0] * inv0) * muse_sigmoid(gp0[col0]);
      const float v1 = (o_c[t][1] * inv0) * muse_sigmoid(gp0[col0 + 1]);
      out_f32[o_off0 + col0] = v0; out_f32[o_off0 + col0 + 1] = v1;
      if (out_f16) { out_f16[o_off0 + col0] = dev_f32_to_f16(v0); out_f16[o_off0 + col0 + 1] = dev_f32_to_f16(v1); }
      if (out_bf16) { out_bf16[o_off0 + col0] = dev_f32_to_bf16_rn(v0); out_bf16[o_off0 + col0 + 1] = dev_f32_to_bf16_rn(v1); }
    }
    if (gp1) {
      const float v2 = (o_c[t][2] * inv1) * muse_sigmoid(gp1[col0]);
      const float v3 = (o_c[t][3] * inv1) * muse_sigmoid(gp1[col0 + 1]);
      out_f32[o_off1 + col0] = v2; out_f32[o_off1 + col0 + 1] = v3;
      if (out_f16) { out_f16[o_off1 + col0] = dev_f32_to_f16(v2); out_f16[o_off1 + col0 + 1] = dev_f32_to_f16(v3); }
      if (out_bf16) { out_bf16[o_off1 + col0] = dev_f32_to_bf16_rn(v2); out_bf16[o_off1 + col0 + 1] = dev_f32_to_bf16_rn(v3); }
    }
  }
#endif
#endif
}

// ---------------------------------------------------------------------------
// 7g. FlashAttention-2 Q-Block Prefill (TQ4 FWHT-128 KV, INT8 Tensor Core / WMMA).
// Q is already FWHT-128 rotated in qkvg; quantizes Q to int8, dots against TQ4->int8 LUT,
// runs u8*s8 P*V, and applies inverse FWHT-128 + * sigmoid(attn_gate) once on exit!
// Grid: (n_kv * ((G + 3) / 4), (M + 15) / 16, 1), Block: 128 (<= 17 KiB LDS).
// ---------------------------------------------------------------------------
template <bool kIsKTq8>
__device__ __forceinline__ void muse_gqa16_prefill_fa2_tq_impl(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t salt_layer) noexcept {
  if (head_dim != 128 || M <= 0) return;
  const int32_t G = n_heads / n_kv;
  const int32_t g_grp_cnt = (G + 3) / 4;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = bx / g_grp_cnt;
  const int32_t g_grp = bx - kvh * g_grp_cnt;
  const int32_t q_base = static_cast<int32_t>(blockIdx.y) * 16;
  const int32_t q_cnt = min(16, M - q_base);
  if (kvh >= n_kv || q_cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gh = g_grp * 4 + wave;
  const bool active_wave = (gh < G);
  const int32_t qh = kvh * G + gh;

  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float scale = rsqrtf(128.0f);

  struct Fa2Tq4Shared {
    union {
      uint32_t q_i8[4][16][33];
      float o_f32[4][128];
    } q_or_o;
#if defined(__CUDACC__)
    struct {
      uint32_t k_i8[32][33];
      uint32_t vt_i8[128][9];
    } kv;
#else
    union {
      uint32_t k_i8[32][33];
      uint32_t vt_i8[128][9];
    } kv;
#endif
    uint32_t p_u8[4][16][9];
    float q_sc[4][16];
    float k_sc[32];
    float v_sc[32];
    float p_sc[4][16];
  };
  __shared__ Fa2Tq4Shared sh;

  // Quantize [16, 128] Q for this wave directly to int8 in sh.q_or_o.q_i8[wave]
  for (int32_t r = 0; r < 16; ++r) {
    if (active_wave && r < q_cnt) {
      const float* qp = qkvg + static_cast<size_t>(q_base + r) * stride + static_cast<size_t>(qh) * 128u;
      const float4 qv = *reinterpret_cast<const float4*>(qp + lane * 4);
      float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
      amax = muse_wave_max(amax);
      const float d = amax * (1.0f / 127.0f) * scale;
      const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.x * id))))));
      const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.y * id))))));
      const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.z * id))))));
      const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.w * id))))));
      sh.q_or_o.q_i8[wave][r][lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
      if (lane == 0) sh.q_sc[wave][r] = d;
    } else {
      sh.q_or_o.q_i8[wave][r][lane] = 0u;
      if (lane == 0) sh.q_sc[wave][r] = 0.0f;
    }
  }
  __syncthreads();

#if defined(__CUDACC__)
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  float o_c[16][4];
#pragma unroll
  for (int32_t t = 0; t < 16; ++t) {
    o_c[t][0] = 0.0f; o_c[t][1] = 0.0f; o_c[t][2] = 0.0f; o_c[t][3] = 0.0f;
  }
  float m_lo = -INFINITY, l_lo = 0.0f;
  float m_hi = -INFINITY, l_hi = 0.0f;
#else
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  f32_vec8_t o_acc[8];
#pragma unroll
  for (int32_t db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_cur[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float l_cur[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#endif

  const int32_t wg_t_end = pos0 + q_base + q_cnt;
  const int32_t wg_t_start = (swa_window > 0 && (pos0 + q_base + 1) > swa_window)
      ? (pos0 + q_base + 1 - swa_window) : 0;

  const int32_t ti0 = tid >> 4;  // 0..7
  const int32_t w4 = tid & 15;   // 0..15 (8 dims)
  const int32_t k_rb = kIsKTq8 ? muse_tq8_row_bytes(n_kv) : tq4_row_bytes;
  const size_t k_pay_off = kIsKTq8 ? (static_cast<size_t>(kvh) * 128u + static_cast<size_t>(w4) * 8u)
                                   : (static_cast<size_t>(kvh) * 64u + static_cast<size_t>(w4) * 4u);
  const size_t k_sc_off = kIsKTq8 ? (static_cast<size_t>(n_kv) * 128u + static_cast<size_t>(kvh) * 2u)
                                  : (static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u);
  const size_t pay_off = static_cast<size_t>(kvh) * 64u + static_cast<size_t>(w4) * 4u;
  const size_t sc_off = static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u;
  const uint32_t salt = tq_kv::dev_fwht_kv_salt(salt_layer, kvh);

  for (int32_t kb = wg_t_start; kb < wg_t_end; kb += 32) {
    const int32_t t_cnt = min(32, wg_t_end - kb);
#pragma unroll
    for (int32_t pass = 0; pass < 4; ++pass) {
      const int32_t ti = ti0 + pass * 8;
      uint32_t u0 = 0u, u1 = 0u;
      if (ti < t_cnt) {
        const int32_t t_abs = kb + ti;
        const int32_t slot_t = (swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs;
        const uint8_t* rp = k_cache + static_cast<size_t>(slot_t) * static_cast<size_t>(k_rb);
        if constexpr (kIsKTq8) {
          const uint2 pk8 = *reinterpret_cast<const uint2*>(rp + k_pay_off);
          u0 = pk8.x;
          u1 = pk8.y;
        } else {
          const uint32_t pk = *reinterpret_cast<const uint32_t*>(rp + pay_off);
          muse_unpack_tq4x8_i8x2(pk, u0, u1);
        }
      }
      sh.kv.k_i8[ti][w4 * 2 + 0] = u0;
      sh.kv.k_i8[ti][w4 * 2 + 1] = u1;
    }
    if (tid < 32) {
      if (tid < t_cnt) {
        const int32_t t_abs = kb + tid;
        const int32_t slot_t = (swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs;
        const size_t k_row_off = static_cast<size_t>(slot_t) * static_cast<size_t>(k_rb) + k_sc_off;
        const size_t v_row_off = static_cast<size_t>(slot_t) * static_cast<size_t>(tq4_row_bytes) + sc_off;
        const float ksc_raw = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(k_cache + k_row_off));
        sh.k_sc[tid] = kIsKTq8 ? ksc_raw : (ksc_raw * kMuseTq4I8Scale);
        sh.v_sc[tid] = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(v_cache + v_row_off)) * kMuseTq4I8Scale;
      } else {
        sh.k_sc[tid] = 0.0f;
        sh.v_sc[tid] = 0.0f;
      }
    }
    __syncthreads();

#if defined(__CUDACC__)
    int32_t s_i[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    if (active_wave) {
#pragma unroll
      for (int32_t ks = 0; ks < 4; ++ks) {
        const int32_t xk = ks * 8;
        const uint32_t a0 = sh.q_or_o.q_i8[wave][gid][xk + tid4];
        const uint32_t a1 = sh.q_or_o.q_i8[wave][gid + 8][xk + tid4];
        const uint32_t a2 = sh.q_or_o.q_i8[wave][gid][xk + tid4 + 4];
        const uint32_t a3 = sh.q_or_o.q_i8[wave][gid + 8][xk + tid4 + 4];
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const int32_t kr = t * 8 + gid;
          const uint32_t b0 = sh.kv.k_i8[kr][xk + tid4];
          const uint32_t b1 = sh.kv.k_i8[kr][xk + tid4 + 4];
          muse_cuda_mma_m16n8k32_s32_s8(s_i[t], a0, a1, a2, a3, b0, b1, s_i[t]);
        }
      }
    }
    __syncthreads();

    // Load V TQ4 transposed into sh.kv.vt_i8[128][9] (4 uint32_t/token = 8 dims/thread)
#pragma unroll
    for (int32_t pass = 0; pass < 4; ++pass) {
      const int32_t ti = ti0 + pass * 8;
      uint32_t u0 = 0u, u1 = 0u;
      if (ti < t_cnt) {
        const int32_t t_abs = kb + ti;
        const int32_t slot_t = (swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs;
        const uint8_t* rp = v_cache + static_cast<size_t>(slot_t) * static_cast<size_t>(tq4_row_bytes);
        const uint32_t pk = *reinterpret_cast<const uint32_t*>(rp + pay_off);
        muse_unpack_tq4x8_i8x2(pk, u0, u1);
      }
      int8_t* vt_base = reinterpret_cast<int8_t*>(&sh.kv.vt_i8[w4 * 8][0]);
      const int32_t row_st = 36;
      vt_base[0 * row_st + ti] = static_cast<int8_t>(u0 & 0xFFu);
      vt_base[1 * row_st + ti] = static_cast<int8_t>((u0 >> 8u) & 0xFFu);
      vt_base[2 * row_st + ti] = static_cast<int8_t>((u0 >> 16u) & 0xFFu);
      vt_base[3 * row_st + ti] = static_cast<int8_t>((u0 >> 24u) & 0xFFu);
      vt_base[4 * row_st + ti] = static_cast<int8_t>(u1 & 0xFFu);
      vt_base[5 * row_st + ti] = static_cast<int8_t>((u1 >> 8u) & 0xFFu);
      vt_base[6 * row_st + ti] = static_cast<int8_t>((u1 >> 16u) & 0xFFu);
      vt_base[7 * row_st + ti] = static_cast<int8_t>((u1 >> 24u) & 0xFFu);
    }

    if (active_wave) {
      const int32_t c0 = tid4 * 2;
      auto softmax_tq4_row = [&](int32_t r_local, int32_t slot, float& m_r, float& l_r, int32_t o_slot) __attribute__((always_inline)) {
        const int32_t q_pos = pos0 + q_base + r_local;
        const int32_t ts = (swa_window > 0 && (q_pos + 1) > swa_window) ? (q_pos + 1 - swa_window) : 0;
        const int32_t te = q_pos + 1;
        const float qsc = sh.q_sc[wave][r_local];
        float xv[8];
        float tmax = -INFINITY;
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const int32_t kl0 = t * 8 + c0;
          const int32_t kl1 = kl0 + 1;
          const int32_t kp0 = kb + kl0;
          const int32_t kp1 = kb + kl1;
          const float v0 = (r_local < q_cnt && kl0 < t_cnt && kp0 >= ts && kp0 < te)
              ? (static_cast<float>(s_i[t][slot + 0]) * (qsc * sh.k_sc[kl0])) : -INFINITY;
          const float v1 = (r_local < q_cnt && kl1 < t_cnt && kp1 >= ts && kp1 < te)
              ? (static_cast<float>(s_i[t][slot + 1]) * (qsc * sh.k_sc[kl1])) : -INFINITY;
          xv[t * 2 + 0] = v0;
          xv[t * 2 + 1] = v1;
          tmax = fmaxf(tmax, fmaxf(v0, v1));
        }
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1, 4));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2, 4));
        uint8_t* pr = reinterpret_cast<uint8_t*>(&sh.p_u8[wave][r_local][0]);
        const bool row_valid = isfinite(tmax);
        const float m_new = row_valid ? fmaxf(m_r, tmax) : m_r;
        const float alpha = (row_valid && isfinite(m_r)) ? __expf(m_r - m_new) : 0.0f;
        float pv[8];
        float psum = 0.0f;
        float pt_max = 0.0f;
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const float p0 = (row_valid && isfinite(xv[t * 2 + 0])) ? __expf(xv[t * 2 + 0] - m_new) : 0.0f;
          const float p1 = (row_valid && isfinite(xv[t * 2 + 1])) ? __expf(xv[t * 2 + 1] - m_new) : 0.0f;
          psum += p0 + p1;
          const float pt0 = p0 * sh.v_sc[t * 8 + c0 + 0];
          const float pt1 = p1 * sh.v_sc[t * 8 + c0 + 1];
          pv[t * 2 + 0] = pt0;
          pv[t * 2 + 1] = pt1;
          pt_max = fmaxf(pt_max, fmaxf(pt0, pt1));
        }
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1, 4);
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2, 4);
        pt_max = fmaxf(pt_max, __shfl_xor_sync(0xFFFFFFFFu, pt_max, 1, 4));
        pt_max = fmaxf(pt_max, __shfl_xor_sync(0xFFFFFFFFu, pt_max, 2, 4));
        if (row_valid) {
          m_r = m_new;
          l_r = l_r * alpha + psum;
#pragma unroll
          for (int32_t tt = 0; tt < 16; ++tt) {
            o_c[tt][o_slot + 0] *= alpha;
            o_c[tt][o_slot + 1] *= alpha;
          }
          const float inv_pt = (pt_max > 0.0f) ? (255.0f / pt_max) : 0.0f;
          if (tid4 == 0) sh.p_sc[wave][r_local] = pt_max * (1.0f / 255.0f);
#pragma unroll
          for (int32_t t = 0; t < 4; ++t) {
            pr[t * 8 + c0 + 0] = static_cast<uint8_t>(min(255, max(0, __float2int_rn(pv[t * 2 + 0] * inv_pt))));
            pr[t * 8 + c0 + 1] = static_cast<uint8_t>(min(255, max(0, __float2int_rn(pv[t * 2 + 1] * inv_pt))));
          }
        } else {
          if (tid4 == 0) sh.p_sc[wave][r_local] = 0.0f;
#pragma unroll
          for (int32_t t = 0; t < 4; ++t) {
            pr[t * 8 + c0 + 0] = 0u;
            pr[t * 8 + c0 + 1] = 0u;
          }
        }
      };
      softmax_tq4_row(gid, 0, m_lo, l_lo, 0);
      softmax_tq4_row(gid + 8, 2, m_hi, l_hi, 2);
    }
    __syncthreads();

    if (active_wave) {
      const uint32_t pa0 = sh.p_u8[wave][gid][tid4];
      const uint32_t pa1 = sh.p_u8[wave][gid + 8][tid4];
      const uint32_t pa2 = sh.p_u8[wave][gid][tid4 + 4];
      const uint32_t pa3 = sh.p_u8[wave][gid + 8][tid4 + 4];
      const float psc0 = sh.p_sc[wave][gid];
      const float psc1 = sh.p_sc[wave][gid + 8];
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        const int32_t d0 = db * 16 + gid;
        const int32_t d1 = d0 + 8;
        int32_t dlo[4] = {0, 0, 0, 0};
        int32_t dhi[4] = {0, 0, 0, 0};
        muse_cuda_mma_m16n8k32_s32_u8_s8(dlo, pa0, pa1, pa2, pa3,
                                         sh.kv.vt_i8[d0][tid4], sh.kv.vt_i8[d0][tid4 + 4], dlo);
        muse_cuda_mma_m16n8k32_s32_u8_s8(dhi, pa0, pa1, pa2, pa3,
                                         sh.kv.vt_i8[d1][tid4], sh.kv.vt_i8[d1][tid4 + 4], dhi);
        o_c[db * 2 + 0][0] = fmaf(psc0, static_cast<float>(dlo[0]), o_c[db * 2 + 0][0]);
        o_c[db * 2 + 0][1] = fmaf(psc0, static_cast<float>(dlo[1]), o_c[db * 2 + 0][1]);
        o_c[db * 2 + 0][2] = fmaf(psc1, static_cast<float>(dlo[2]), o_c[db * 2 + 0][2]);
        o_c[db * 2 + 0][3] = fmaf(psc1, static_cast<float>(dlo[3]), o_c[db * 2 + 0][3]);
        o_c[db * 2 + 1][0] = fmaf(psc0, static_cast<float>(dhi[0]), o_c[db * 2 + 1][0]);
        o_c[db * 2 + 1][1] = fmaf(psc0, static_cast<float>(dhi[1]), o_c[db * 2 + 1][1]);
        o_c[db * 2 + 1][2] = fmaf(psc1, static_cast<float>(dhi[2]), o_c[db * 2 + 1][2]);
        o_c[db * 2 + 1][3] = fmaf(psc1, static_cast<float>(dhi[3]), o_c[db * 2 + 1][3]);
      }
    }
#else
    i32_vec8_t s0 = {0, 0, 0, 0, 0, 0, 0, 0};
    i32_vec8_t s1 = {0, 0, 0, 0, 0, 0, 0, 0};
    if (active_wave) {
#pragma unroll
      for (int32_t ks = 0; ks < 8; ++ks) {
        const int32_t xk = ks * 4;
        const i32_vec4_t qa = {static_cast<int32_t>(sh.q_or_o.q_i8[wave][l16][xk + 0]),
                               static_cast<int32_t>(sh.q_or_o.q_i8[wave][l16][xk + 1]),
                               static_cast<int32_t>(sh.q_or_o.q_i8[wave][l16][xk + 2]),
                               static_cast<int32_t>(sh.q_or_o.q_i8[wave][l16][xk + 3])};
        const i32_vec4_t kb0 = {static_cast<int32_t>(sh.kv.k_i8[l16][xk + 0]),
                                static_cast<int32_t>(sh.kv.k_i8[l16][xk + 1]),
                                static_cast<int32_t>(sh.kv.k_i8[l16][xk + 2]),
                                static_cast<int32_t>(sh.kv.k_i8[l16][xk + 3])};
        const i32_vec4_t kb1 = {static_cast<int32_t>(sh.kv.k_i8[16 + l16][xk + 0]),
                                static_cast<int32_t>(sh.kv.k_i8[16 + l16][xk + 1]),
                                static_cast<int32_t>(sh.kv.k_i8[16 + l16][xk + 2]),
                                static_cast<int32_t>(sh.kv.k_i8[16 + l16][xk + 3])};
        s0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(qa, kb0, s0);
        s1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(qa, kb1, s1);
      }
    }
    __syncthreads();

#pragma unroll
    for (int32_t pass = 0; pass < 4; ++pass) {
      const int32_t ti = ti0 + pass * 8;
      uint32_t u0 = 0u, u1 = 0u;
      if (ti < t_cnt) {
        const int32_t t_abs = kb + ti;
        const int32_t slot_t = (swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs;
        const uint8_t* rp = v_cache + static_cast<size_t>(slot_t) * static_cast<size_t>(tq4_row_bytes);
        const uint32_t pk = *reinterpret_cast<const uint32_t*>(rp + pay_off);
        muse_unpack_tq4x8_i8x2(pk, u0, u1);
      }
      int8_t* vt_base = reinterpret_cast<int8_t*>(&sh.kv.vt_i8[w4 * 8][0]);
      const int32_t row_st = 36;
      vt_base[0 * row_st + ti] = static_cast<int8_t>(u0 & 0xFFu);
      vt_base[1 * row_st + ti] = static_cast<int8_t>((u0 >> 8u) & 0xFFu);
      vt_base[2 * row_st + ti] = static_cast<int8_t>((u0 >> 16u) & 0xFFu);
      vt_base[3 * row_st + ti] = static_cast<int8_t>((u0 >> 24u) & 0xFFu);
      vt_base[4 * row_st + ti] = static_cast<int8_t>(u1 & 0xFFu);
      vt_base[5 * row_st + ti] = static_cast<int8_t>((u1 >> 8u) & 0xFFu);
      vt_base[6 * row_st + ti] = static_cast<int8_t>((u1 >> 16u) & 0xFFu);
      vt_base[7 * row_st + ti] = static_cast<int8_t>((u1 >> 24u) & 0xFFu);
    }

    if (active_wave) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t r_local = kps::keel::gpu_compat::wmma_row_off(lhi, k);
        const int32_t q_pos = pos0 + q_base + r_local;
        const int32_t ts = (swa_window > 0 && (q_pos + 1) > swa_window) ? (q_pos + 1 - swa_window) : 0;
        const int32_t te = q_pos + 1;
        const int32_t kp0 = kb + l16;
        const int32_t kp1 = kb + 16 + l16;
        const float qsc = sh.q_sc[wave][r_local];
        const bool v0 = (r_local < q_cnt) && (l16 < t_cnt) && (kp0 >= ts) && (kp0 < te);
        const bool v1 = (r_local < q_cnt) && (16 + l16 < t_cnt) && (kp1 >= ts) && (kp1 < te);
        const float x0 = v0 ? (static_cast<float>(s0[k]) * (qsc * sh.k_sc[l16])) : -INFINITY;
        const float x1 = v1 ? (static_cast<float>(s1[k]) * (qsc * sh.k_sc[16 + l16])) : -INFINITY;
        float tmax = fmaxf(x0, x1);
        tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));
        uint8_t* pr = reinterpret_cast<uint8_t*>(&sh.p_u8[wave][r_local][0]);
        if (isfinite(tmax)) {
          const float m_prev = m_cur[k];
          const bool need_rescale = isfinite(m_prev) && (tmax > m_prev);
          const float m_new = need_rescale ? tmax : (isfinite(m_prev) ? m_prev : tmax);
          const float alpha = need_rescale ? __expf(m_prev - m_new) : 1.0f;
          const float p0 = v0 ? __expf(x0 - m_new) : 0.0f;
          const float p1 = v1 ? __expf(x1 - m_new) : 0.0f;
          float psum = p0 + p1;
          psum += __shfl_xor(psum, 8, 16);
          psum += __shfl_xor(psum, 4, 16);
          psum += __shfl_xor(psum, 2, 16);
          psum += __shfl_xor(psum, 1, 16);
          const float pt0 = p0 * sh.v_sc[l16];
          const float pt1 = p1 * sh.v_sc[16 + l16];
          float pt_max = fmaxf(pt0, pt1);
          pt_max = fmaxf(pt_max, __shfl_xor(pt_max, 8, 16));
          pt_max = fmaxf(pt_max, __shfl_xor(pt_max, 4, 16));
          pt_max = fmaxf(pt_max, __shfl_xor(pt_max, 2, 16));
          pt_max = fmaxf(pt_max, __shfl_xor(pt_max, 1, 16));
          m_cur[k] = m_new;
          if (need_rescale) {
            l_cur[k] = l_cur[k] * alpha + psum;
#pragma unroll
            for (int32_t db = 0; db < 8; ++db) o_acc[db][k] *= alpha;
          } else {
            l_cur[k] += psum;
          }
          const float inv_pt = (pt_max > 0.0f) ? (255.0f / pt_max) : 0.0f;
          if (l16 == 0) sh.p_sc[wave][r_local] = pt_max * (1.0f / 255.0f);
          pr[l16] = static_cast<uint8_t>(min(255, max(0, __float2int_rn(pt0 * inv_pt))));
          pr[16 + l16] = static_cast<uint8_t>(min(255, max(0, __float2int_rn(pt1 * inv_pt))));
        } else {
          if (l16 == 0) sh.p_sc[wave][r_local] = 0.0f;
          pr[l16] = 0u;
          pr[16 + l16] = 0u;
        }
      }
    }
    __syncthreads();

    if (active_wave) {
      const i32_vec4_t pa_lo = {static_cast<int32_t>(sh.p_u8[wave][l16][0]), static_cast<int32_t>(sh.p_u8[wave][l16][1]),
                                static_cast<int32_t>(sh.p_u8[wave][l16][2]), static_cast<int32_t>(sh.p_u8[wave][l16][3])};
      const i32_vec4_t pa_hi = {static_cast<int32_t>(sh.p_u8[wave][l16][4]), static_cast<int32_t>(sh.p_u8[wave][l16][5]),
                                static_cast<int32_t>(sh.p_u8[wave][l16][6]), static_cast<int32_t>(sh.p_u8[wave][l16][7])};
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        const int32_t d = db * 16 + l16;
        const i32_vec4_t vb_lo = {static_cast<int32_t>(sh.kv.vt_i8[d][0]), static_cast<int32_t>(sh.kv.vt_i8[d][1]),
                                  static_cast<int32_t>(sh.kv.vt_i8[d][2]), static_cast<int32_t>(sh.kv.vt_i8[d][3])};
        const i32_vec4_t vb_hi = {static_cast<int32_t>(sh.kv.vt_i8[d][4]), static_cast<int32_t>(sh.kv.vt_i8[d][5]),
                                  static_cast<int32_t>(sh.kv.vt_i8[d][6]), static_cast<int32_t>(sh.kv.vt_i8[d][7])};
        i32_vec8_t dpv = {0, 0, 0, 0, 0, 0, 0, 0};
        dpv = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<false, true, false>(pa_lo, vb_lo, dpv);
        dpv = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<false, true, false>(pa_hi, vb_hi, dpv);
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          o_acc[db][k] = fmaf(sh.p_sc[wave][kps::keel::gpu_compat::wmma_row_off(lhi, k)], static_cast<float>(dpv[k]), o_acc[db][k]);
        }
      }
    }
#endif
    if (kb + 32 < wg_t_end) __syncthreads();
  }

  // Epilogue: inverse FWHT-128 per row using sh.q_or_o.o_f32[wave][128] + * sigmoid(gate)!
  __syncthreads();
  const int32_t d4 = lane << 2;
#if defined(__CUDACC__)
  if (!active_wave) return;
  const int32_t c0 = tid4 * 2;
  const float inv0 = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  const float inv1 = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
  for (int32_t r = 0; r < q_cnt; ++r) {
    if (gid == r) {
#pragma unroll
      for (int32_t t = 0; t < 16; ++t) {
        sh.q_or_o.o_f32[wave][t * 8 + c0 + 0] = o_c[t][0] * inv0;
        sh.q_or_o.o_f32[wave][t * 8 + c0 + 1] = o_c[t][1] * inv0;
      }
    } else if (gid + 8 == r) {
#pragma unroll
      for (int32_t t = 0; t < 16; ++t) {
        sh.q_or_o.o_f32[wave][t * 8 + c0 + 0] = o_c[t][2] * inv1;
        sh.q_or_o.o_f32[wave][t * 8 + c0 + 1] = o_c[t][3] * inv1;
      }
    }
    __syncwarp();
    float4 ov = *reinterpret_cast<const float4*>(&sh.q_or_o.o_f32[wave][d4]);
    tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true, salt);
    const int32_t r_abs = q_base + r;
    const size_t base = static_cast<size_t>(r_abs) * stride + qdim + static_cast<size_t>(qh) * 128u + d4;
    const float4 gv = *reinterpret_cast<const float4*>(qkvg + base);
    const size_t o_off = static_cast<size_t>(r_abs) * qdim + static_cast<size_t>(qh) * 128u + d4;
    const float v0 = ov.x * muse_sigmoid(gv.x);
    const float v1 = ov.y * muse_sigmoid(gv.y);
    const float v2 = ov.z * muse_sigmoid(gv.z);
    const float v3 = ov.w * muse_sigmoid(gv.w);
    out_f32[o_off + 0] = v0; out_f32[o_off + 1] = v1; out_f32[o_off + 2] = v2; out_f32[o_off + 3] = v3;
    if (out_f16) {
      out_f16[o_off + 0] = dev_f32_to_f16(v0); out_f16[o_off + 1] = dev_f32_to_f16(v1);
      out_f16[o_off + 2] = dev_f32_to_f16(v2); out_f16[o_off + 3] = dev_f32_to_f16(v3);
    }
    if (out_bf16) {
      out_bf16[o_off + 0] = dev_f32_to_bf16_rn(v0); out_bf16[o_off + 1] = dev_f32_to_bf16_rn(v1);
      out_bf16[o_off + 2] = dev_f32_to_bf16_rn(v2); out_bf16[o_off + 3] = dev_f32_to_bf16_rn(v3);
    }
  }
#else
  if (active_wave) {
    for (int32_t r = 0; r < q_cnt; ++r) {
      const int32_t k = kps::keel::gpu_compat::wmma_row_k(r);
      if (lhi == kps::keel::gpu_compat::wmma_row_lhi(r)) {
        const float inv_l = (l_cur[k] > 0.0f) ? (1.0f / l_cur[k]) : 0.0f;
#pragma unroll
        for (int32_t db = 0; db < 8; ++db) {
          sh.q_or_o.o_f32[wave][db * 16 + l16] = o_acc[db][k] * inv_l;
        }
      }
      // sh.q_or_o.o_f32[wave] is strictly per-wave; avoid cross-wave barriers.
      kps::keel::gpu_compat::wait_lds();
      float4 ov = *reinterpret_cast<const float4*>(&sh.q_or_o.o_f32[wave][d4]);
      asm volatile("" ::: "memory");
      tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true, salt);
      const int32_t r_abs = q_base + r;
      const size_t base = static_cast<size_t>(r_abs) * stride + qdim + static_cast<size_t>(qh) * 128u + d4;
      const float4 gv = *reinterpret_cast<const float4*>(qkvg + base);
      const size_t o_off = static_cast<size_t>(r_abs) * qdim + static_cast<size_t>(qh) * 128u + d4;
      const float v0 = ov.x * muse_sigmoid(gv.x);
      const float v1 = ov.y * muse_sigmoid(gv.y);
      const float v2 = ov.z * muse_sigmoid(gv.z);
      const float v3 = ov.w * muse_sigmoid(gv.w);
      out_f32[o_off + 0] = v0; out_f32[o_off + 1] = v1; out_f32[o_off + 2] = v2; out_f32[o_off + 3] = v3;
      if (out_f16) {
        out_f16[o_off + 0] = dev_f32_to_f16(v0); out_f16[o_off + 1] = dev_f32_to_f16(v1);
        out_f16[o_off + 2] = dev_f32_to_f16(v2); out_f16[o_off + 3] = dev_f32_to_f16(v3);
      }
      if (out_bf16) {
        out_bf16[o_off + 0] = dev_f32_to_bf16_rn(v0); out_bf16[o_off + 1] = dev_f32_to_bf16_rn(v1);
        out_bf16[o_off + 2] = dev_f32_to_bf16_rn(v2); out_bf16[o_off + 3] = dev_f32_to_bf16_rn(v3);
      }
    }
  }
#endif
}

extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_prefill_fa2_tq4(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t salt_layer) {
  muse_gqa16_prefill_fa2_tq_impl<false>(
      qkvg, k_cache, v_cache, out_f32, out_f16, out_bf16,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes, salt_layer);
}

extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_prefill_fa2_tq8k(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t salt_layer) {
  muse_gqa16_prefill_fa2_tq_impl<true>(
      qkvg, k_cache, v_cache, out_f32, out_f16, out_bf16,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes, salt_layer);
}

// ---------------------------------------------------------------------------
// 8. Fused SwiGLU on concatenated [M, 2*H] (gate[0..H-1], up[H..2*H-1]) -> f32 + f16 + bf16.
// Grid: ((H + 255) / 256, M, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_swiglu(
    const float* __restrict__ gu,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t M,
    int32_t H) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (c >= H || m >= M) return;
  const float* row = gu + static_cast<size_t>(m) * (2 * H);
  const float v = muse_silu(row[c]) * row[H + c];
  const size_t idx = static_cast<size_t>(m) * H + c;
  if (out_f32) out_f32[idx] = v;
  if (out_f16) out_f16[idx] = dev_f32_to_f16(v);
  if (out_bf16) out_bf16[idx] = dev_f32_to_bf16_rn(v);
}

// 8B. Fused SwiGLU + direct block-32 Q8_1 quantization (M >= 2, H % 32 == 0).
// Eliminates separate k_muse_quant_x_q8_1 launch + [M, H] FP32 DRAM roundtrip!
// Grid: ((H / 32 + 7) / 8, M, 1), Block: 256 (8 wave32s, 1 wave per block-32).
extern "C" __global__ void __launch_bounds__(256) k_muse_swiglu_q8(
    const float* __restrict__ gu,
    float* __restrict__ out_f32,      // nullable [M, H]
    uint16_t* __restrict__ out_f16,   // nullable [M, H]
    uint16_t* __restrict__ out_bf16,  // nullable [M, H]
    int8_t* __restrict__ out_qs,      // [M, H]
    float* __restrict__ out_qd,       // [M, H/32]
    int32_t M,
    int32_t H) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t nblk = H >> 5;
  const int32_t b = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || b >= nblk) return;

  const int32_t c = b * 32 + lane;
  const float* row = gu + static_cast<size_t>(m) * (2 * H);
  const float v = muse_silu(row[c]) * row[H + c];
  const size_t idx = static_cast<size_t>(m) * H + c;
  if (out_f32) out_f32[idx] = v;
  if (out_f16) out_f16[idx] = dev_f32_to_f16(v);
  if (out_bf16) out_bf16[idx] = dev_f32_to_bf16_rn(v);
  if (out_qs && out_qd) {
    muse_quant_q8_block32(v, lane, out_qs + static_cast<size_t>(m) * H + static_cast<size_t>(b) * 32u,
                          out_qd + static_cast<size_t>(m) * nblk + b);
  }
}

// ---------------------------------------------------------------------------
// 9. Muse Glimmer Logit Multiplier + Tanh Softcap:
// logits[i] = cap * tanhf((logits[i] * mult) / cap)  (if cap > 0, else logits[i] * mult).
// Grid: ((V + 255) / 256, M, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_logit_softcap(
    float* __restrict__ logits,
    int32_t M,
    int32_t V,
    float output_multiplier,
    float softcap) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (c >= V || m >= M) return;
  const size_t idx = static_cast<size_t>(m) * V + c;
  float x = logits[idx] * output_multiplier;
  if (softcap > 0.0f) {
    x = softcap * tanhf(x / softcap);
  }
  logits[idx] = x;
}

// ---------------------------------------------------------------------------
// 10. Generic Small/Fallback GQA Attention (for synthetic unit tests with head_dim != 128).
// Grid: (n_heads, M, 1), Block: 128.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_muse_gqa_generic_attn_gate(
    const float* __restrict__ qkvg,
    const uint16_t* __restrict__ k_cache_single,
    const uint16_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ slot_pos,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap) {
  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (qh >= n_heads || m >= M) return;
  const int32_t kvh = qh / (n_heads / n_kv);
  const int32_t qdim = n_heads * head_dim;
  const int32_t kvdim = n_kv * head_dim;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float* row = qkvg + static_cast<size_t>(m) * stride;
  const float* q_ptr = row + static_cast<size_t>(qh) * head_dim;
  const float* g_ptr = row + qdim + static_cast<size_t>(qh) * head_dim;

  const int32_t pos = slot_pos ? slot_pos[m] : (pos0 + m);
  const int32_t t_end = pos + 1;
  const int32_t t_start = (swa_window > 0 && t_end > swa_window) ? (t_end - swa_window) : 0;
  const uint16_t* kc = slot_k_ptrs ? reinterpret_cast<const uint16_t*>(slot_k_ptrs[m]) : k_cache_single;
  const uint16_t* vc = slot_v_ptrs ? reinterpret_cast<const uint16_t*>(slot_v_ptrs[m]) : v_cache_single;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  __shared__ float s_w[4];

  const float scale = rsqrtf(static_cast<float>(head_dim));
  const float qv = (tid < head_dim) ? (q_ptr[tid] * scale) : 0.0f;
  float run_max = -1e30f;
  float run_sum = 0.0f;
  float acc = 0.0f;

  for (int32_t t = t_start; t < t_end; ++t) {
    const int32_t slot_t = (swa_ring_cap > 0) ? (t % swa_ring_cap) : t;
    const size_t koff = static_cast<size_t>(slot_t) * kvdim + static_cast<size_t>(kvh) * head_dim;
    float dot = (tid < head_dim) ? (qv * dev_f16_to_f32(kc[koff + tid])) : 0.0f;
    dot = muse_wave_sum(dot);
    if (lane == 0) s_w[wave] = dot;
    __syncthreads();
    const float score = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    const float new_max = fmaxf(run_max, score);
    const float alpha = __expf(run_max - new_max);
    const float p = __expf(score - new_max);
    run_sum = run_sum * alpha + p;
    run_max = new_max;
    const float vv = (tid < head_dim) ? dev_f16_to_f32(vc[koff + tid]) : 0.0f;
    acc = fmaf(p, vv, acc * alpha);
    __syncthreads();
  }
  if (tid < head_dim) {
    const float v = (acc / run_sum) * muse_sigmoid(g_ptr[tid]);
    const size_t idx = static_cast<size_t>(m) * qdim + static_cast<size_t>(qh) * head_dim + tid;
    out_f32[idx] = v;
    if (out_f16) out_f16[idx] = dev_f32_to_f16(v);
    if (out_bf16) out_bf16[idx] = dev_f32_to_bf16_rn(v);
  }
}

// ===========================================================================
// DFlash-2 Speculative Decoding Assistant Kernels (5-layer Block Diffusion)
// ===========================================================================

// ---------------------------------------------------------------------------
// 11. Standard RMSNorm (NOT 1 + w): y = rms_norm(x, eps) * w -> f32 + f16 + bf16 + optional Q8_1.
// Used by DFlash-2 hidden_norm, input_layernorm, post_attention_layernorm, and final norm.
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ float s_wave[8];
  const float* xm = x + static_cast<size_t>(m) * D;
  float ss = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = xm[c];
    ss = fmaf(v, v, ss);
  }
  ss = muse_wave_sum(ss);
  if (lane == 0) s_wave[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_wave[tid] : 0.0f;
  tot = muse_wave_sum(tot);
  if (tid == 0) s_wave[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = s_wave[0];

  float* ym = out_f32 ? (out_f32 + static_cast<size_t>(m) * D) : nullptr;
  uint16_t* yf = out_f16 ? (out_f16 + static_cast<size_t>(m) * D) : nullptr;
  uint16_t* yb = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * D) : nullptr;
  const int32_t nblk = D >> 5;
  int8_t* qsm = out_qs ? (out_qs + static_cast<size_t>(m) * D) : nullptr;
  float* qdm = out_qd ? (out_qd + static_cast<size_t>(m) * nblk) : nullptr;

  for (int32_t c = tid; c < D; c += 256) {
    const float y = xm[c] * inv * w[c];
    if (ym) ym[c] = y;
    if (yf) yf[c] = dev_f32_to_f16(y);
    if (yb) yb[c] = dev_f32_to_bf16_rn(y);
    if (qsm && qdm) {
      const int32_t b = c >> 5;
      muse_quant_q8_block32(y, lane, qsm + b * 32, qdm + b);
    }
  }
}

// ---------------------------------------------------------------------------
// 12. DFlash-2 Two-Tap Grouped Dynamic Causal Convolution (prepare side=0, finish side=1).
// base_kernel: [2, 2, D] F32; dyn_proj: [M, 2, 2, n_groups] F32 (from kernel_projection).
// For each token t in [0..M-1] and channel c in [0..D-1] (grp = c / group_size):
//   w0 = base_kernel[side, 0, c] + dyn_proj[t, side, 0, grp]
//   w1 = base_kernel[side, 1, c] + dyn_proj[t, side, 1, grp]
//   y[t, c] = w0 * x[t, c] + (t > 0 ? w1 * x[t - 1, c] : 0)
// If add_res != 0: res[t, c] += y[t, c] (fused finish + residual!).
// Grid: ((D + 255) / 256, M, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_dflash_conv(
    const float* __restrict__ x,           // [M, D]
    const float* __restrict__ base_kernel, // [2, 2, D] F32
    const float* __restrict__ dyn_proj,    // [M, 4 * n_groups] F32
    float* __restrict__ res,               // nullable: if add_res != 0, res += y
    float* __restrict__ out_f32,           // nullable
    uint16_t* __restrict__ out_f16,        // nullable
    uint16_t* __restrict__ out_bf16,       // nullable
    int32_t M,
    int32_t D,
    int32_t group_size,
    int32_t side,                          // 0 = prepare (pre-sublayer), 1 = finish (post-sublayer)
    int32_t add_res) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  if (c >= D || t >= M) return;

  const int32_t n_groups = D / group_size;
  const int32_t grp = c / group_size;
  const float* bk0 = base_kernel + static_cast<size_t>(side * 2 + 0) * D;
  const float* bk1 = base_kernel + static_cast<size_t>(side * 2 + 1) * D;
  const float* dt = dyn_proj + static_cast<size_t>(t) * (4 * n_groups);
  const float w0 = bk0[c] + dt[(side * 2 + 0) * n_groups + grp];
  const float w1 = bk1[c] + dt[(side * 2 + 1) * n_groups + grp];

  const float x_cur = x[static_cast<size_t>(t) * D + c];
  const float x_prev = (t > 0) ? x[static_cast<size_t>(t - 1) * D + c] : 0.0f;
  const float y = fmaf(w0, x_cur, w1 * x_prev);
  const size_t idx = static_cast<size_t>(t) * D + c;
  if (add_res && res) {
    res[idx] += y;
  }
  if (out_f32) out_f32[idx] = y;
  if (out_f16) out_f16[idx] = dev_f32_to_f16(y);
  if (out_bf16) out_bf16[idx] = dev_f32_to_bf16_rn(y);
}

// ---------------------------------------------------------------------------
// 13. DFlash-2 Qwen3 Weighted QK-Norm + NeoX RoPE + FP16 KV Write (Context or Draft).
// If is_q != 0: normalizes Q[M, n_heads, hd] in-place with q_norm_w[hd] + RoPE(pos0 + m).
// If is_q == 0: normalizes K[M, n_kv, hd] with k_norm_w[hd] + RoPE(pos0 + m), writes K & V
//   into ring cache (swa_ring_cap > 0 -> (pos0+m)%swa_ring_cap) OR linear draft scratch (swa_ring_cap == 0)!
// Grid: (n_h, M, 1), Block: 64 (for head_dim == 128).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(64) k_muse_dflash_qk_norm_rope(
    float* __restrict__ qk_in,         // [M, n_h * hd] (modified in-place for Q; read for K)
    const float* __restrict__ v_in,    // [M, n_kv * hd] (only when is_q == 0)
    const float* __restrict__ norm_w,  // [hd] F32
    uint16_t* __restrict__ k_dst,      // [cap, n_kv * hd] FP16 (only when is_q == 0)
    uint16_t* __restrict__ v_dst,      // [cap, n_kv * hd] FP16 (only when is_q == 0)
    int32_t pos0,
    int32_t M,
    int32_t n_h,
    int32_t head_dim,
    int32_t swa_ring_cap,              // > 0: write at (pos0+m)%swa_ring_cap; 0: write at m
    int32_t is_q,
    float rope_theta,
    float eps) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (h >= n_h || m >= M) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t half_hd = head_dim >> 1;
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_dim = n_h * head_dim;
  float* vec = qk_in + static_cast<size_t>(m) * row_dim + static_cast<size_t>(h) * head_dim;

  __shared__ float s_sum[2];
  float x0 = 0.0f, x1 = 0.0f, ss = 0.0f;
  if (tid < half_hd) {
    x0 = vec[tid];
    x1 = vec[tid + half_hd];
    ss = fmaf(x0, x0, x1 * x1);
  }
  ss = muse_wave_sum(ss);
  if (lane == 0) s_sum[wave] = ss;
  __syncthreads();
  const float inv = rsqrtf((s_sum[0] + s_sum[1]) / static_cast<float>(head_dim) + eps);

  if (tid < half_hd) {
    float y0 = x0 * inv * norm_w[tid];
    float y1 = x1 * inv * norm_w[tid + half_hd];
    if (rope_theta > 0.0f) {
      const float freq = static_cast<float>(pos0 + m) *
                         powf(rope_theta, -static_cast<float>(2 * tid) / static_cast<float>(head_dim));
      float s_val, c_val;
      __sincosf(freq, &s_val, &c_val);
      const float r0 = y0 * c_val - y1 * s_val;
      const float r1 = y1 * c_val + y0 * s_val;
      y0 = r0;
      y1 = r1;
    }
    if (is_q) {
      vec[tid] = y0;
      vec[tid + half_hd] = y1;
    } else {
      const int32_t wpos = (swa_ring_cap > 0) ? ((pos0 + m) % swa_ring_cap) : m;
      const size_t off = static_cast<size_t>(wpos) * row_dim + static_cast<size_t>(h) * head_dim;
      const float* vr = v_in + static_cast<size_t>(m) * row_dim + static_cast<size_t>(h) * head_dim;
      k_dst[off + tid] = dev_f32_to_f16(y0);
      k_dst[off + tid + half_hd] = dev_f32_to_f16(y1);
      v_dst[off + tid] = dev_f32_to_f16(vr[tid]);
      v_dst[off + tid + half_hd] = dev_f32_to_f16(vr[tid + half_hd]);
    }
  }
}

// ---------------------------------------------------------------------------
// 13b. DFlash-2 Qwen3 Weighted QK-Norm + NeoX RoPE + FWHT-128 (+ TQ4 ctx KV write).
// Unified single/batched kernel for head_dim == 128 (Grid: (n_h, M, 1), Block: 32).
//   mode == 0: Q in-place (norm + RoPE + forward FWHT-128)
//   mode == 1: draft block K,V (norm + RoPE + forward FWHT-128 -> linear FP16)
//   mode == 2: context ring K,V (norm + RoPE + forward FWHT-128 -> TQ4 ring at tq4_row_bytes)
// When pos_bases != nullptr: pos = pos_bases[m / B_blk] + (m % B_blk); else pos = pos0 + m.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(32) k_muse_dflash_qk_norm_rope_tq4(
    float* __restrict__ qk_in,
    const float* __restrict__ v_in,
    const float* __restrict__ norm_w,
    uint8_t* __restrict__ k_dst,
    uint8_t* __restrict__ v_dst,
    const int32_t* __restrict__ pos_bases,
    int32_t B_blk,
    int32_t pos0,
    int32_t M,
    int32_t n_h,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t mode,
    float rope_theta,
    float eps) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (h >= n_h || m >= M) return;

  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t d4 = lane << 2;
  const int32_t row_dim = n_h * 128;
  const int32_t pos = (pos_bases != nullptr && B_blk > 0)
                          ? (pos_bases[m / B_blk] + (m % B_blk))
                          : (pos0 + m);
  float* vec = qk_in + static_cast<size_t>(m) * row_dim + static_cast<size_t>(h) * 128u;
  float4 v = *reinterpret_cast<const float4*>(vec + d4);
  const float ss = muse_wave_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
  const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
  const float4 nw = *reinterpret_cast<const float4*>(norm_w + d4);
  v.x *= inv * nw.x;
  v.y *= inv * nw.y;
  v.z *= inv * nw.z;
  v.w *= inv * nw.w;

  if (rope_theta > 0.0f) {
    const float px = __shfl_xor(v.x, 16, 32);
    const float py = __shfl_xor(v.y, 16, 32);
    const float pz = __shfl_xor(v.z, 16, 32);
    const float pw = __shfl_xor(v.w, 16, 32);
    const bool is_hi = (lane >= 16);
    const int32_t d_pair0 = (lane & 15) << 2;
    float freqs[4];
    muse_rope128_freqs(pos, d_pair0, rope_theta, freqs);
    auto rot1 = [&](float self_v, float partner_v, float freq) __attribute__((always_inline)) -> float {
      float s_val, c_val;
      __sincosf(freq, &s_val, &c_val);
      return is_hi ? (self_v * c_val + partner_v * s_val) : (self_v * c_val - partner_v * s_val);
    };
    v.x = rot1(v.x, px, freqs[0]);
    v.y = rot1(v.y, py, freqs[1]);
    v.z = rot1(v.z, pz, freqs[2]);
    v.w = rot1(v.w, pw, freqs[3]);
  }

  tq_kv::dev_fwht128_wave32_contig(v, lane, /*inverse=*/false);
  if (mode == 0) {
    *reinterpret_cast<float4*>(vec + d4) = v;
    return;
  }

  const float* vr = v_in + static_cast<size_t>(m) * row_dim + static_cast<size_t>(h) * 128u;
  float4 vv = *reinterpret_cast<const float4*>(vr + d4);
  tq_kv::dev_fwht128_wave32_contig(vv, lane, /*inverse=*/false);

  if (mode == 1) {
    const size_t off = static_cast<size_t>(m) * row_dim + static_cast<size_t>(h) * 128u + d4;
    uint16_t* kd = reinterpret_cast<uint16_t*>(k_dst);
    uint16_t* vd = reinterpret_cast<uint16_t*>(v_dst);
    kd[off + 0] = dev_f32_to_f16(v.x);
    kd[off + 1] = dev_f32_to_f16(v.y);
    kd[off + 2] = dev_f32_to_f16(v.z);
    kd[off + 3] = dev_f32_to_f16(v.w);
    vd[off + 0] = dev_f32_to_f16(vv.x);
    vd[off + 1] = dev_f32_to_f16(vv.y);
    vd[off + 2] = dev_f32_to_f16(vv.z);
    vd[off + 3] = dev_f32_to_f16(vv.w);
    return;
  }

  uint16_t k_pk = 0u, k_sc = 0u, v_pk = 0u, v_sc = 0u;
  muse_quant_tq4_wave32(v, true, k_pk, k_sc);
  muse_quant_tq4_wave32(vv, false, v_pk, v_sc);
  const int32_t wpos = (swa_ring_cap > 0) ? (pos % swa_ring_cap) : pos;
  uint8_t* krow = k_dst + static_cast<size_t>(wpos) * static_cast<size_t>(tq4_row_bytes);
  uint8_t* vrow = v_dst + static_cast<size_t>(wpos) * static_cast<size_t>(tq4_row_bytes);
  reinterpret_cast<uint16_t*>(krow + static_cast<size_t>(h) * 64u)[lane] = k_pk;
  reinterpret_cast<uint16_t*>(vrow + static_cast<size_t>(h) * 64u)[lane] = v_pk;
  if (lane == 0) {
    const size_t sc_off = static_cast<size_t>(n_h) * 64u + static_cast<size_t>(h) * 2u;
    *reinterpret_cast<uint16_t*>(krow + sc_off) = k_sc;
    *reinterpret_cast<uint16_t*>(vrow + sc_off) = v_sc;
  }
}

// ---------------------------------------------------------------------------
// 14. DFlash-2 Bidirectional Cross-Context + Block-Diffusion Attention (32:8 GQA, hd=128).
// Each draft token m in [0..B_blk-1] attends to:
//   (a) Cached context K/V in [ctx_start .. ctx_len-1] (SWA-2048 ring)
//   (b) ALL B_blk draft K/V in [0 .. B_blk-1] (bidirectional within the draft block!)
// Grid: (n_heads, B_blk, 1) on AMDGPU; (n_heads, 1, 1) on CUDA HMMA, Block: 128.
// ---------------------------------------------------------------------------
#if defined(__CUDACC__)
// Shared Tensor Core HMMA CUDA DFlash-2 bidirectional attention body (m16n8k16 FP16->FP32, head_dim=128).
// Composed by single-slot & batched FP16 and TQ4 DFlash-2 bidirectional attention kernels.
template <bool TQ4_KV>
__device__ __forceinline__ void muse_dflash_bidir_attn_hmma_cuda_body(
    const float* __restrict__ q_blk,
    const void* __restrict__ ctx_k,
    const void* __restrict__ ctx_v,
    const uint16_t* __restrict__ blk_k_b,
    const uint16_t* __restrict__ blk_v_b,
    float* __restrict__ out_f32_b,
    uint16_t* __restrict__ out_f16_b,
    int32_t ctx_len,
    int32_t B_blk,
    int32_t n_heads,
    int32_t n_kv,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t qh) noexcept {
  const int32_t kvh = qh / (n_heads / n_kv);
  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t min_ctx_start = (swa_window > 0 && ctx_len + 1 > swa_window)
                                    ? max(0, ctx_len + 1 - swa_window) : 0;

  __shared__ alignas(16) uint16_t sQ[16][128];
  __shared__ alignas(16) uint16_t sK[2][32][128];
  __shared__ alignas(16) uint16_t sV[2][32][136];
  __shared__ alignas(16) float    sS[16][32];
  __shared__ alignas(16) uint16_t sP[16][32];
  __shared__ float sAlpha[16];
  __shared__ float sRunMax[16];
  __shared__ float sRunSum[16];

  const float scale_log2 = rsqrtf(128.0f) * 1.4426950408889634f;
  const int32_t lr0 = tid >> 4;
  const int32_t lc  = (tid & 15) * 8;
  const int32_t n_ctx_tiles = (ctx_len > min_ctx_start) ? ((ctx_len - min_ctx_start + 31) / 32) : 0;
  const int32_t n_blk_tiles = (B_blk + 31) / 32;
  const int32_t n_tot_tiles = n_ctx_tiles + n_blk_tiles;

  auto issue_kv_tile = [&](int32_t buf, int32_t ti) __attribute__((always_inline)) {
    const bool from_blk = (ti >= n_ctx_tiles);
    const int32_t t_base = from_blk ? ((ti - n_ctx_tiles) * 32) : (min_ctx_start + ti * 32);
    const int32_t t_cnt = from_blk ? min(32, B_blk - t_base) : min(32, ctx_len - t_base);
    const size_t tq4_sc_off = static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u;
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      const int32_t r = lr0 + p * 8;
      if (r < t_cnt) {
        if constexpr (TQ4_KV) {
          if (from_blk) {
            const size_t off = static_cast<size_t>(t_base + r) * kvdim + static_cast<size_t>(kvh) * 128u + lc;
            *reinterpret_cast<uint4*>(&sK[buf][r][lc]) = *reinterpret_cast<const uint4*>(blk_k_b + off);
            *reinterpret_cast<uint4*>(&sV[buf][r][lc]) = *reinterpret_cast<const uint4*>(blk_v_b + off);
          } else {
            const int32_t st = (swa_ring_cap > 0) ? ((t_base + r) % swa_ring_cap) : (t_base + r);
            const uint8_t* krow = reinterpret_cast<const uint8_t*>(ctx_k) +
                                  static_cast<size_t>(st) * static_cast<size_t>(tq4_row_bytes);
            const uint8_t* vrow = reinterpret_cast<const uint8_t*>(ctx_v) +
                                  static_cast<size_t>(st) * static_cast<size_t>(tq4_row_bytes);
            const size_t pk_off = static_cast<size_t>(kvh) * 64u + static_cast<size_t>(lc >> 1);
            const uint32_t k_pk = *reinterpret_cast<const uint32_t*>(krow + pk_off);
            const uint32_t v_pk = *reinterpret_cast<const uint32_t*>(vrow + pk_off);
            const float k_sc = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(krow + tq4_sc_off));
            const float v_sc = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(vrow + tq4_sc_off));
            *reinterpret_cast<uint4*>(&sK[buf][r][lc]) = tq_kv::dev_tq4_unpack8_f16(k_pk, k_sc);
            *reinterpret_cast<uint4*>(&sV[buf][r][lc]) = tq_kv::dev_tq4_unpack8_f16(v_pk, v_sc);
          }
        } else {
          const uint16_t* kp = nullptr;
          const uint16_t* vp = nullptr;
          if (from_blk) {
            const size_t off = static_cast<size_t>(t_base + r) * kvdim + static_cast<size_t>(kvh) * 128u + lc;
            kp = blk_k_b + off;
            vp = blk_v_b + off;
          } else {
            const int32_t st = (swa_ring_cap > 0) ? ((t_base + r) % swa_ring_cap) : (t_base + r);
            const size_t off = static_cast<size_t>(st) * kvdim + static_cast<size_t>(kvh) * 128u + lc;
            kp = reinterpret_cast<const uint16_t*>(ctx_k) + off;
            vp = reinterpret_cast<const uint16_t*>(ctx_v) + off;
          }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          muse_cuda_cp_async_16b(&sK[buf][r][lc], kp, 16);
          muse_cuda_cp_async_16b(&sV[buf][r][lc], vp, 16);
#else
          *reinterpret_cast<uint4*>(&sK[buf][r][lc]) = *reinterpret_cast<const uint4*>(kp);
          *reinterpret_cast<uint4*>(&sV[buf][r][lc]) = *reinterpret_cast<const uint4*>(vp);
#endif
        }
      } else {
        if constexpr (TQ4_KV) {
          *reinterpret_cast<uint4*>(&sK[buf][r][lc]) = make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(&sV[buf][r][lc]) = make_uint4(0u, 0u, 0u, 0u);
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          muse_cuda_cp_async_16b(&sK[buf][r][lc], blk_k_b, 0);
          muse_cuda_cp_async_16b(&sV[buf][r][lc], blk_v_b, 0);
#else
          *reinterpret_cast<uint4*>(&sK[buf][r][lc]) = make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(&sV[buf][r][lc]) = make_uint4(0u, 0u, 0u, 0u);
#endif
        }
      }
    }
    if constexpr (!TQ4_KV) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      muse_cuda_cp_async_commit();
#endif
    }
  };

  for (int32_t m_base = 0; m_base < B_blk; m_base += 16) {
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t r = lr0 + p * 8;
      const int32_t m = m_base + r;
      if (m < B_blk) {
        const float* qp = q_blk + static_cast<size_t>(m) * qdim + static_cast<size_t>(qh) * 128u + lc;
        const float4 q0 = *reinterpret_cast<const float4*>(qp + 0);
        const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);
        sQ[r][lc + 0] = dev_f32_to_f16(q0.x * scale_log2);
        sQ[r][lc + 1] = dev_f32_to_f16(q0.y * scale_log2);
        sQ[r][lc + 2] = dev_f32_to_f16(q0.z * scale_log2);
        sQ[r][lc + 3] = dev_f32_to_f16(q0.w * scale_log2);
        sQ[r][lc + 4] = dev_f32_to_f16(q1.x * scale_log2);
        sQ[r][lc + 5] = dev_f32_to_f16(q1.y * scale_log2);
        sQ[r][lc + 6] = dev_f32_to_f16(q1.z * scale_log2);
        sQ[r][lc + 7] = dev_f32_to_f16(q1.w * scale_log2);
      } else {
        *reinterpret_cast<uint4*>(&sQ[r][lc]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (tid < 16) {
      sRunMax[tid] = -1e30f;
      sRunSum[tid] = 0.0f;
    }

    float O[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};

    if (n_tot_tiles > 0) issue_kv_tile(0, 0);
    __syncthreads();

#pragma unroll 1
    for (int32_t ti = 0; ti < n_tot_tiles; ++ti) {
      const int32_t cur = ti & 1;
      if constexpr (!TQ4_KV) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        muse_cuda_cp_async_wait<0>();
#endif
      }
      __syncthreads();
      if (ti + 1 < n_tot_tiles) issue_kv_tile(cur ^ 1, ti + 1);

      const bool from_blk = (ti >= n_ctx_tiles);
      const int32_t t_base = from_blk ? ((ti - n_ctx_tiles) * 32) : (min_ctx_start + ti * 32);
      const int32_t t_cnt = from_blk ? min(32, B_blk - t_base) : min(32, ctx_len - t_base);

      float s_acc[4] = {0.f, 0.f, 0.f, 0.f};
      const int32_t k_row = wave * 8 + gid;
#pragma unroll
      for (int32_t k = 0; k < 128; k += 16) {
        uint32_t a0, a1, a2, a3;
        muse_cuda_load_a_m16k16(&sQ[0][k], 128, gid, tid4, a0, a1, a2, a3);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[cur][k_row][k + tid4 * 2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[cur][k_row][k + tid4 * 2 + 8]);
        muse_cuda_mma_m16n8k16_f32_f16(s_acc, a0, a1, a2, a3, b0, b1, s_acc);
      }
      const int32_t sc0 = wave * 8 + tid4 * 2;
      sS[gid][sc0 + 0]     = s_acc[0];
      sS[gid][sc0 + 1]     = s_acc[1];
      sS[gid + 8][sc0 + 0] = s_acc[2];
      sS[gid + 8][sc0 + 1] = s_acc[3];
      __syncthreads();

#pragma unroll
      for (int32_t ri = 0; ri < 4; ++ri) {
        const int32_t r = wave * 4 + ri;
        const int32_t m_r = m_base + r;
        const int32_t my_start = (swa_window > 0 && ctx_len + m_r + 1 > swa_window)
                                     ? max(0, ctx_len + m_r + 1 - swa_window) : 0;
        const bool valid_kv = (lane < t_cnt) && (from_blk || (t_base + lane >= my_start));
        const float val = valid_kv ? sS[r][lane] : -1e30f;
        const float tile_max = muse_wave_max(val);
        float alpha = 1.0f;
        float p = 0.0f;
        if (tile_max > -1e29f) {
          const float prev_max = sRunMax[r];
          const float new_max = fmaxf(prev_max, tile_max);
          alpha = exp2f(prev_max - new_max);
          p = valid_kv ? exp2f(val - new_max) : 0.0f;
          const float tsum = muse_wave_sum(p);
          if (lane == 0) {
            sRunSum[r] = sRunSum[r] * alpha + tsum;
            sRunMax[r] = new_max;
          }
        }
        sP[r][lane] = dev_f32_to_f16(p);
        if (lane == 0) sAlpha[r] = alpha;
      }
      __syncthreads();

      const float al0 = sAlpha[gid];
      const float al1 = sAlpha[gid + 8];
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        O[t][0] *= al0; O[t][1] *= al0;
        O[t][2] *= al1; O[t][3] *= al1;
      }
#pragma unroll
      for (int32_t k_kv = 0; k_kv < 32; k_kv += 16) {
        uint32_t a0, a1, a2, a3;
        muse_cuda_load_a_m16k16(&sP[0][k_kv], 32, gid, tid4, a0, a1, a2, a3);
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const int32_t d_col = wave * 32 + t * 8 + gid;
          const uint32_t b0 = static_cast<uint32_t>(sV[cur][k_kv + tid4 * 2 + 0][d_col]) |
                              (static_cast<uint32_t>(sV[cur][k_kv + tid4 * 2 + 1][d_col]) << 16u);
          const uint32_t b1 = static_cast<uint32_t>(sV[cur][k_kv + tid4 * 2 + 8][d_col]) |
                              (static_cast<uint32_t>(sV[cur][k_kv + tid4 * 2 + 9][d_col]) << 16u);
          muse_cuda_mma_m16n8k16_f32_f16(O[t], a0, a1, a2, a3, b0, b1, O[t]);
        }
      }
    }

    const float inv0 = (sRunSum[gid] > 0.0f) ? (1.0f / sRunSum[gid]) : 0.0f;
    const float inv1 = (sRunSum[gid + 8] > 0.0f) ? (1.0f / sRunSum[gid + 8]) : 0.0f;
    const int32_t m0 = m_base + gid;
    const int32_t m1 = m0 + 8;
    if constexpr (TQ4_KV) {
      // Wait for all waves to finish reading sK before reusing sK as [16][128] FP32 scratch for inverse FWHT-128.
      __syncthreads();
      float (*sOut)[128] = reinterpret_cast<float (*)[128]>(&sK[0][0][0]);
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t d0 = wave * 32 + t * 8 + tid4 * 2;
        sOut[gid][d0 + 0] = O[t][0] * inv0;
        sOut[gid][d0 + 1] = O[t][1] * inv0;
        sOut[gid + 8][d0 + 0] = O[t][2] * inv1;
        sOut[gid + 8][d0 + 1] = O[t][3] * inv1;
      }
      __syncthreads();
      for (int32_t r = wave; r < 16; r += 4) {
        const int32_t mr = m_base + r;
        if (mr < B_blk) {
          float4 ov = *reinterpret_cast<const float4*>(&sOut[r][lane * 4]);
          tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true);
          const size_t oi = static_cast<size_t>(mr) * qdim + static_cast<size_t>(qh) * 128u + lane * 4;
          *reinterpret_cast<float4*>(out_f32_b + oi) = ov;
          if (out_f16_b) {
            out_f16_b[oi + 0] = dev_f32_to_f16(ov.x);
            out_f16_b[oi + 1] = dev_f32_to_f16(ov.y);
            out_f16_b[oi + 2] = dev_f32_to_f16(ov.z);
            out_f16_b[oi + 3] = dev_f32_to_f16(ov.w);
          }
        }
      }
    } else {
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t d0 = wave * 32 + t * 8 + tid4 * 2;
        if (m0 < B_blk) {
          const size_t oi = static_cast<size_t>(m0) * qdim + static_cast<size_t>(qh) * 128u + d0;
          const float v0 = O[t][0] * inv0;
          const float v1 = O[t][1] * inv0;
          out_f32_b[oi + 0] = v0;
          out_f32_b[oi + 1] = v1;
          if (out_f16_b) {
            out_f16_b[oi + 0] = dev_f32_to_f16(v0);
            out_f16_b[oi + 1] = dev_f32_to_f16(v1);
          }
        }
        if (m1 < B_blk) {
          const size_t oi = static_cast<size_t>(m1) * qdim + static_cast<size_t>(qh) * 128u + d0;
          const float v2 = O[t][2] * inv1;
          const float v3 = O[t][3] * inv1;
          out_f32_b[oi + 0] = v2;
          out_f32_b[oi + 1] = v3;
          if (out_f16_b) {
            out_f16_b[oi + 0] = dev_f32_to_f16(v2);
            out_f16_b[oi + 1] = dev_f32_to_f16(v3);
          }
        }
      }
    }
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(128, 2) k_muse_dflash_bidir_attn(
    const float* __restrict__ q,
    const uint16_t* __restrict__ ctx_k,
    const uint16_t* __restrict__ ctx_v,
    const uint16_t* __restrict__ blk_k,
    const uint16_t* __restrict__ blk_v,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int32_t ctx_len,
    int32_t B_blk,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap) {
  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  if (qh >= n_heads || n_kv <= 0 || B_blk <= 0) return;
  if (head_dim == 128) {
    muse_dflash_bidir_attn_hmma_cuda_body<false>(
        q, ctx_k, ctx_v, blk_k, blk_v, out_f32, out_f16,
        ctx_len, B_blk, n_heads, n_kv, swa_window, swa_ring_cap, 0, qh);
    return;
  }
  const int32_t kvh = qh / (n_heads / n_kv);
  const int32_t qdim = n_heads * head_dim;
  const int32_t kvdim = n_kv * head_dim;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  __shared__ float s_w[4];
  const float scale = rsqrtf(static_cast<float>(head_dim));
  for (int32_t m = 0; m < B_blk; ++m) {
    const float* q_ptr = q + static_cast<size_t>(m) * qdim + static_cast<size_t>(qh) * head_dim;
    const int32_t q_pos = ctx_len + m;
    const int32_t ctx_start = (swa_window > 0 && q_pos + 1 > swa_window)
                                  ? max(0, q_pos + 1 - swa_window) : 0;
    const float qv = (tid < head_dim) ? (q_ptr[tid] * scale) : 0.0f;
    float run_max = -1e30f, run_sum = 0.0f, acc = 0.0f;
    for (int32_t t = ctx_start; t < ctx_len; ++t) {
      const int32_t st = (swa_ring_cap > 0) ? (t % swa_ring_cap) : t;
      const size_t koff = static_cast<size_t>(st) * kvdim + static_cast<size_t>(kvh) * head_dim;
      float dot = muse_wave_sum((tid < head_dim) ? (qv * dev_f16_to_f32(ctx_k[koff + tid])) : 0.0f);
      if (lane == 0) s_w[wave] = dot;
      __syncthreads();
      const float score = s_w[0] + s_w[1] + s_w[2] + s_w[3];
      const float new_max = fmaxf(run_max, score);
      const float alpha = __expf(run_max - new_max);
      const float p = __expf(score - new_max);
      run_sum = run_sum * alpha + p;
      run_max = new_max;
      acc = fmaf(p, (tid < head_dim) ? dev_f16_to_f32(ctx_v[koff + tid]) : 0.0f, acc * alpha);
      __syncthreads();
    }
    for (int32_t j = 0; j < B_blk; ++j) {
      const size_t koff = static_cast<size_t>(j) * kvdim + static_cast<size_t>(kvh) * head_dim;
      float dot = muse_wave_sum((tid < head_dim) ? (qv * dev_f16_to_f32(blk_k[koff + tid])) : 0.0f);
      if (lane == 0) s_w[wave] = dot;
      __syncthreads();
      const float score = s_w[0] + s_w[1] + s_w[2] + s_w[3];
      const float new_max = fmaxf(run_max, score);
      const float alpha = __expf(run_max - new_max);
      const float p = __expf(score - new_max);
      run_sum = run_sum * alpha + p;
      run_max = new_max;
      acc = fmaf(p, (tid < head_dim) ? dev_f16_to_f32(blk_v[koff + tid]) : 0.0f, acc * alpha);
      __syncthreads();
    }
    if (tid < head_dim) {
      const float v = (run_sum > 0.0f) ? (acc / run_sum) : 0.0f;
      const size_t idx = static_cast<size_t>(m) * qdim + static_cast<size_t>(qh) * head_dim + tid;
      out_f32[idx] = v;
      if (out_f16) out_f16[idx] = dev_f32_to_f16(v);
    }
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(128, 2) k_muse_dflash_bidir_attn_tq4(
    const float* __restrict__ q,
    const uint8_t* __restrict__ ctx_k,
    const uint8_t* __restrict__ ctx_v,
    const uint16_t* __restrict__ blk_k,
    const uint16_t* __restrict__ blk_v,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int32_t ctx_len,
    int32_t B_blk,
    int32_t n_heads,
    int32_t n_kv,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes) {
  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  if (qh >= n_heads || n_kv <= 0 || B_blk <= 0) return;
  muse_dflash_bidir_attn_hmma_cuda_body<true>(
      q, ctx_k, ctx_v, blk_k, blk_v, out_f32, out_f16,
      ctx_len, B_blk, n_heads, n_kv, swa_window, swa_ring_cap, tq4_row_bytes, qh);
}
#else
extern "C" __global__ void __launch_bounds__(128) k_muse_dflash_bidir_attn(
    const float* __restrict__ q,          // [B_blk, n_heads * hd]
    const uint16_t* __restrict__ ctx_k,   // [swa_ring_cap, n_kv * hd]
    const uint16_t* __restrict__ ctx_v,   // [swa_ring_cap, n_kv * hd]
    const uint16_t* __restrict__ blk_k,   // [B_blk, n_kv * hd]
    const uint16_t* __restrict__ blk_v,   // [B_blk, n_kv * hd]
    float* __restrict__ out_f32,          // [B_blk, n_heads * hd]
    uint16_t* __restrict__ out_f16,       // nullable
    int32_t ctx_len,                      // total committed context positions
    int32_t B_blk,                        // draft block size (16)
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap) {
  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (qh >= n_heads || m >= B_blk) return;

  const int32_t kvh = qh / (n_heads / n_kv);
  const int32_t qdim = n_heads * head_dim;
  const int32_t kvdim = n_kv * head_dim;
  const float* q_ptr = q + static_cast<size_t>(m) * qdim + static_cast<size_t>(qh) * head_dim;

  const int32_t q_pos = ctx_len + m;
  const int32_t ctx_start = (swa_window > 0 && q_pos + 1 > swa_window)
                                ? max(0, q_pos + 1 - swa_window)
                                : 0;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  __shared__ float s_w[4];

  const float scale = rsqrtf(static_cast<float>(head_dim));
  const float qv = (tid < head_dim) ? (q_ptr[tid] * scale) : 0.0f;
  float run_max = -1e30f;
  float run_sum = 0.0f;
  float acc = 0.0f;

  // 1. Attend over cached context keys [ctx_start .. ctx_len-1]
  for (int32_t t = ctx_start; t < ctx_len; ++t) {
    const int32_t st = (swa_ring_cap > 0) ? (t % swa_ring_cap) : t;
    const size_t koff = static_cast<size_t>(st) * kvdim + static_cast<size_t>(kvh) * head_dim;
    float dot = (tid < head_dim) ? (qv * dev_f16_to_f32(ctx_k[koff + tid])) : 0.0f;
    dot = muse_wave_sum(dot);
    if (lane == 0) s_w[wave] = dot;
    __syncthreads();
    const float score = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    const float new_max = fmaxf(run_max, score);
    const float alpha = __expf(run_max - new_max);
    const float p = __expf(score - new_max);
    run_sum = run_sum * alpha + p;
    run_max = new_max;
    const float vv = (tid < head_dim) ? dev_f16_to_f32(ctx_v[koff + tid]) : 0.0f;
    acc = fmaf(p, vv, acc * alpha);
    __syncthreads();
  }

  // 2. Attend bidirectionally over all B_blk draft block keys [0 .. B_blk-1]
  for (int32_t j = 0; j < B_blk; ++j) {
    const size_t koff = static_cast<size_t>(j) * kvdim + static_cast<size_t>(kvh) * head_dim;
    float dot = (tid < head_dim) ? (qv * dev_f16_to_f32(blk_k[koff + tid])) : 0.0f;
    dot = muse_wave_sum(dot);
    if (lane == 0) s_w[wave] = dot;
    __syncthreads();
    const float score = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    const float new_max = fmaxf(run_max, score);
    const float alpha = __expf(run_max - new_max);
    const float p = __expf(score - new_max);
    run_sum = run_sum * alpha + p;
    run_max = new_max;
    const float vv = (tid < head_dim) ? dev_f16_to_f32(blk_v[koff + tid]) : 0.0f;
    acc = fmaf(p, vv, acc * alpha);
    __syncthreads();
  }

  if (tid < head_dim) {
    const float v = (run_sum > 0.0f) ? (acc / run_sum) : 0.0f;
    const size_t idx = static_cast<size_t>(m) * qdim + static_cast<size_t>(qh) * head_dim + tid;
    out_f32[idx] = v;
    if (out_f16) out_f16[idx] = dev_f32_to_f16(v);
  }
}

// Single-slot AMDGPU DFlash-2 TQ4 bidirectional attention (any G >= 1, head_dim == 128).
// Grid: (n_heads, B_blk, 1), Block: 32 (1 wave32 = 32 lanes x float4; zero LDS/barriers).
extern "C" __global__ void __launch_bounds__(32) k_muse_dflash_bidir_attn_tq4(
    const float* __restrict__ q,
    const uint8_t* __restrict__ ctx_k,
    const uint8_t* __restrict__ ctx_v,
    const uint16_t* __restrict__ blk_k,
    const uint16_t* __restrict__ blk_v,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int32_t ctx_len,
    int32_t B_blk,
    int32_t n_heads,
    int32_t n_kv,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes) {
  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (qh >= n_heads || m >= B_blk || n_kv <= 0) return;

  const int32_t kvh = qh / (n_heads / n_kv);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t d4 = lane << 2;
  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t q_pos = ctx_len + m;
  const int32_t ctx_start = (swa_window > 0 && q_pos + 1 > swa_window)
                                ? max(0, q_pos + 1 - swa_window) : 0;

  const float scale = rsqrtf(128.0f);
  float4 qv = *reinterpret_cast<const float4*>(
      q + static_cast<size_t>(m) * qdim + static_cast<size_t>(qh) * 128u + d4);
  qv.x *= scale; qv.y *= scale; qv.z *= scale; qv.w *= scale;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float run_max = -1e30f;
  float run_sum = 0.0f;
  const size_t sc_off = static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u;

  for (int32_t t = ctx_start; t < ctx_len; ++t) {
    const int32_t st = (swa_ring_cap > 0) ? (t % swa_ring_cap) : t;
    const uint8_t* krow = ctx_k + static_cast<size_t>(st) * static_cast<size_t>(tq4_row_bytes);
    const uint8_t* vrow = ctx_v + static_cast<size_t>(st) * static_cast<size_t>(tq4_row_bytes);
    const uint16_t k_pk = reinterpret_cast<const uint16_t*>(krow + static_cast<size_t>(kvh) * 64u)[lane];
    const uint16_t v_pk = reinterpret_cast<const uint16_t*>(vrow + static_cast<size_t>(kvh) * 64u)[lane];
    const float k_sc = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(krow + sc_off));
    const float v_sc = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(vrow + sc_off));
    const float4 kv = tq_kv::dev_tq4_unpack4_f32(k_pk, k_sc);
    const float4 vv = tq_kv::dev_tq4_unpack4_f32(v_pk, v_sc);
    const float score = muse_wave_sum(fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))));
    const float new_max = fmaxf(run_max, score);
    const float alpha = __expf(run_max - new_max);
    const float p = __expf(score - new_max);
    run_sum = run_sum * alpha + p;
    run_max = new_max;
    acc.x = fmaf(p, vv.x, acc.x * alpha);
    acc.y = fmaf(p, vv.y, acc.y * alpha);
    acc.z = fmaf(p, vv.z, acc.z * alpha);
    acc.w = fmaf(p, vv.w, acc.w * alpha);
  }
  for (int32_t j = 0; j < B_blk; ++j) {
    const size_t koff = static_cast<size_t>(j) * kvdim + static_cast<size_t>(kvh) * 128u + d4;
    const float4 kv = make_float4(dev_f16_to_f32(blk_k[koff + 0]), dev_f16_to_f32(blk_k[koff + 1]),
                                  dev_f16_to_f32(blk_k[koff + 2]), dev_f16_to_f32(blk_k[koff + 3]));
    const float4 vv = make_float4(dev_f16_to_f32(blk_v[koff + 0]), dev_f16_to_f32(blk_v[koff + 1]),
                                  dev_f16_to_f32(blk_v[koff + 2]), dev_f16_to_f32(blk_v[koff + 3]));
    const float score = muse_wave_sum(fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))));
    const float new_max = fmaxf(run_max, score);
    const float alpha = __expf(run_max - new_max);
    const float p = __expf(score - new_max);
    run_sum = run_sum * alpha + p;
    run_max = new_max;
    acc.x = fmaf(p, vv.x, acc.x * alpha);
    acc.y = fmaf(p, vv.y, acc.y * alpha);
    acc.z = fmaf(p, vv.z, acc.z * alpha);
    acc.w = fmaf(p, vv.w, acc.w * alpha);
  }

  const float inv = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
  float4 ov = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
  tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true);
  const size_t oi = static_cast<size_t>(m) * qdim + static_cast<size_t>(qh) * 128u + d4;
  *reinterpret_cast<float4*>(out_f32 + oi) = ov;
  if (out_f16) {
    out_f16[oi + 0] = dev_f32_to_f16(ov.x);
    out_f16[oi + 1] = dev_f32_to_f16(ov.y);
    out_f16[oi + 2] = dev_f32_to_f16(ov.z);
    out_f16[oi + 3] = dev_f32_to_f16(ov.w);
  }
}
#endif

// ---------------------------------------------------------------------------
// 15. Fast Single-Pass GPU Top-K (K <= 32) over [M, V] F32 logits for DFlash-2 CandidateSelector!
// Replaces 11 ms single-thread CPU scan over 3M floats with a 0.08 ms coalesced GPU pass!
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_topk_f32(
    const float* __restrict__ logits,  // [M, V]
    float* __restrict__ out_vals,      // [M, K]
    int32_t* __restrict__ out_ids,     // [M, K]
    int32_t M,
    int32_t V,
    int32_t K) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float* row = logits + static_cast<size_t>(m) * V;

  // Each thread keeps its own top-4 candidates (1024 total across 256 threads -> 8 KiB LDS)
  float lv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  int32_t li[4] = {-1, -1, -1, -1};
  for (int32_t v = tid; v < V; v += 256) {
    const float x = row[v];
    if (x > lv[3]) {
      lv[3] = x; li[3] = v;
      if (lv[3] > lv[2]) { float tv = lv[2]; int32_t ti = li[2]; lv[2] = lv[3]; li[2] = li[3]; lv[3] = tv; li[3] = ti; }
      if (lv[2] > lv[1]) { float tv = lv[1]; int32_t ti = li[1]; lv[1] = lv[2]; li[1] = li[2]; lv[2] = tv; li[2] = ti; }
      if (lv[1] > lv[0]) { float tv = lv[0]; int32_t ti = li[0]; lv[0] = lv[1]; li[0] = li[1]; lv[1] = tv; li[1] = ti; }
    }
  }

  __shared__ float s_v[1024];
  __shared__ int32_t s_i[1024];
  __shared__ float s_wv[8];
  __shared__ int32_t s_wi[8];
  __shared__ int32_t s_wpos[8];
#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    s_v[tid * 4 + j] = lv[j];
    s_i[tid * 4 + j] = li[j];
  }
  __syncthreads();

  // Extract top K elements via K parallel block-wide argmax passes over 1024 LDS entries (~2 us total!)
  for (int32_t k = 0; k < K; ++k) {
    float bv = -1e30f;
    int32_t bi = -1;
    int32_t bpos = -1;
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const int32_t pos = tid * 4 + j;
      const float cv = s_v[pos];
      if (cv > bv) { bv = cv; bi = s_i[pos]; bpos = pos; }
    }
    // Wave32 argmax
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 32);
      const int32_t oi = __shfl_xor(bi, off, 32);
      const int32_t op = __shfl_xor(bpos, off, 32);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bpos = op; }
    }
    if (lane == 0) {
      s_wv[wave] = bv;
      s_wi[wave] = bi;
      s_wpos[wave] = bpos;
    }
    __syncthreads();
    if (tid == 0) {
      float gv = s_wv[0];
      int32_t gi = s_wi[0];
      int32_t gp = s_wpos[0];
      for (int32_t w = 1; w < 8; ++w) {
        if (s_wv[w] > gv || (s_wv[w] == gv && s_wi[w] < gi)) {
          gv = s_wv[w]; gi = s_wi[w]; gp = s_wpos[w];
        }
      }
      out_vals[static_cast<size_t>(m) * K + k] = gv;
      out_ids[static_cast<size_t>(m) * K + k] = gi;
      if (gp >= 0) s_v[gp] = -1e30f;
    }
    __syncthreads();
  }
}

// ===========================================================================
// 16. House SoloSpec & Unified Graph-Meta ABI Kernels
// ===========================================================================

// ---------------------------------------------------------------------------
// 16a. SoloSpec (FP16) & Runtime (FP32) LoRA Hooks:
//      z[M, rank] = x @ A^T, y += (z @ B^T) * lora_scale.
//   8-row register-batched A/B reuse (8x lower weight DRAM BW on M >= 8):
//   k_muse_lora_down[_f32]:   Grid: (rank, (M + 7) / 8, 1), Block: 256.
//   k_muse_lora_up_add[_f32]: Grid: ((out_dim + 15) / 16, (M + 7) / 8, 1), Block: 128.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float muse_lora_elem_to_f32(uint16_t v) {
  return dev_f16_to_f32(v);
}
__device__ __forceinline__ float muse_lora_elem_to_f32(float v) {
  return v;
}

template <typename WeightT>
__device__ __forceinline__ void muse_lora_down_body(
    const float* __restrict__ x_f32,     // nullable (if null, reads x_f16)
    const uint16_t* __restrict__ x_f16,  // nullable
    const WeightT* __restrict__ a_w,     // [rank, in_dim]
    float* __restrict__ z_f32,           // [M, rank] FP32
    int32_t M,
    int32_t in_dim,
    int32_t rank) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t cnt = min(8, M - m0);
  if (r >= rank || cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const WeightT* arow = a_w + static_cast<size_t>(r) * in_dim;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (x_f32) {
    const float* xbase = x_f32 + static_cast<size_t>(m0) * in_dim;
    if (cnt == 8) {
      for (int32_t c = tid; c < in_dim; c += 256) {
        const float aw = muse_lora_elem_to_f32(arow[c]);
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          acc[i] = fmaf(xbase[static_cast<size_t>(i) * in_dim + c], aw, acc[i]);
        }
      }
    } else {
      for (int32_t c = tid; c < in_dim; c += 256) {
        const float aw = muse_lora_elem_to_f32(arow[c]);
        for (int32_t i = 0; i < cnt; ++i) {
          acc[i] = fmaf(xbase[static_cast<size_t>(i) * in_dim + c], aw, acc[i]);
        }
      }
    }
  } else if (x_f16) {
    const uint16_t* xbase = x_f16 + static_cast<size_t>(m0) * in_dim;
    if (cnt == 8) {
      for (int32_t c = tid; c < in_dim; c += 256) {
        const float aw = muse_lora_elem_to_f32(arow[c]);
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          acc[i] = fmaf(dev_f16_to_f32(xbase[static_cast<size_t>(i) * in_dim + c]), aw, acc[i]);
        }
      }
    } else {
      for (int32_t c = tid; c < in_dim; c += 256) {
        const float aw = muse_lora_elem_to_f32(arow[c]);
        for (int32_t i = 0; i < cnt; ++i) {
          acc[i] = fmaf(dev_f16_to_f32(xbase[static_cast<size_t>(i) * in_dim + c]), aw, acc[i]);
        }
      }
    }
  }

  __shared__ float s_w[8][8];
  for (int32_t i = 0; i < cnt; ++i) {
    const float ws = muse_wave_sum(acc[i]);
    if (lane == 0) s_w[i][wave] = ws;
  }
  __syncthreads();
  if (wave < cnt) {
    const float tot = muse_wave_sum((lane < 8) ? s_w[wave][lane] : 0.0f);
    if (lane == 0) z_f32[static_cast<size_t>(m0 + wave) * rank + r] = tot;
  }
}

template <typename WeightT>
__device__ __forceinline__ void muse_lora_up_add_body(
    const float* __restrict__ z_f32,     // [M, rank] FP32
    const WeightT* __restrict__ b_w,     // [out_dim, rank]
    float* __restrict__ y,               // [M, y_stride] F32 (updated in-place!)
    int32_t y_stride,
    int32_t M,
    int32_t out_dim,
    int32_t rank,
    float lora_scale) {
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t cnt = min(8, M - m0);
  if (cnt <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t o = static_cast<int32_t>(blockIdx.x) * 16 + (tid >> 3);
  const int32_t l8 = tid & 7;

  __shared__ float s_z[8][256];
  const int32_t r_smem = min(rank, 256);
  for (int32_t i = 0; i < cnt; ++i) {
    const float* zm = z_f32 + static_cast<size_t>(m0 + i) * rank;
    for (int32_t r = tid; r < r_smem; r += 128) {
      s_z[i][r] = zm[r];
    }
  }
  __syncthreads();

  if (o >= out_dim) return;
  const WeightT* brow = b_w + static_cast<size_t>(o) * rank;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (cnt == 8 && rank <= 256) {
    for (int32_t r = l8; r < rank; r += 8) {
      const float bw = muse_lora_elem_to_f32(brow[r]);
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        acc[i] = fmaf(s_z[i][r], bw, acc[i]);
      }
    }
  } else {
    for (int32_t r = l8; r < rank; r += 8) {
      const float bw = muse_lora_elem_to_f32(brow[r]);
      for (int32_t i = 0; i < cnt; ++i) {
        const float zv = (r < 256) ? s_z[i][r] : z_f32[static_cast<size_t>(m0 + i) * rank + r];
        acc[i] = fmaf(zv, bw, acc[i]);
      }
    }
  }
  for (int32_t i = 0; i < cnt; ++i) {
    float v = acc[i];
    v += __shfl_xor(v, 4, 8);
    v += __shfl_xor(v, 2, 8);
    v += __shfl_xor(v, 1, 8);
    if (l8 == 0) {
      y[static_cast<size_t>(m0 + i) * y_stride + o] += v * lora_scale;
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) k_muse_lora_down(
    const float* __restrict__ x_f32,     // nullable (if null, reads x_f16)
    const uint16_t* __restrict__ x_f16,  // nullable
    const uint16_t* __restrict__ a_f16,  // [rank, in_dim] FP16
    float* __restrict__ z_f32,           // [M, rank] FP32
    int32_t M,
    int32_t in_dim,
    int32_t rank) {
  muse_lora_down_body<uint16_t>(x_f32, x_f16, a_f16, z_f32, M, in_dim, rank);
}

extern "C" __global__ void __launch_bounds__(128) k_muse_lora_up_add(
    const float* __restrict__ z_f32,     // [M, rank] FP32
    const uint16_t* __restrict__ b_f16,  // [out_dim, rank] FP16
    float* __restrict__ y,               // [M, y_stride] F32 (updated in-place!)
    int32_t y_stride,
    int32_t M,
    int32_t out_dim,
    int32_t rank,
    float lora_scale) {
  muse_lora_up_add_body<uint16_t>(z_f32, b_f16, y, y_stride, M, out_dim, rank, lora_scale);
}

extern "C" __global__ void __launch_bounds__(256) k_muse_lora_down_f32(
    const float* __restrict__ x_f32,     // nullable (if null, reads x_f16)
    const uint16_t* __restrict__ x_f16,  // nullable
    const float* __restrict__ a_f32,     // [rank, in_dim] FP32
    float* __restrict__ z_f32,           // [M, rank] FP32
    int32_t M,
    int32_t in_dim,
    int32_t rank) {
  muse_lora_down_body<float>(x_f32, x_f16, a_f32, z_f32, M, in_dim, rank);
}

extern "C" __global__ void __launch_bounds__(128) k_muse_lora_up_add_f32(
    const float* __restrict__ z_f32,     // [M, rank] FP32
    const float* __restrict__ b_f32,     // [out_dim, rank] FP32
    float* __restrict__ y,               // [M, y_stride] F32 (updated in-place!)
    int32_t y_stride,
    int32_t M,
    int32_t out_dim,
    int32_t rank,
    float lora_scale) {
  muse_lora_up_add_body<float>(z_f32, b_f32, y, y_stride, M, out_dim, rank, lora_scale);
}

// 16-row register-batched FP16 LoRA for M in 9..16 (e.g. SoloSpec B_blk=16, r<=128):
// halves A/B DRAM reads vs 8-row tile while keeping LDS at 8 KiB and zero spills.
extern "C" __global__ void __launch_bounds__(256) k_muse_lora_down_m16(
    const float* __restrict__ x_f32,     // nullable (if null, reads x_f16)
    const uint16_t* __restrict__ x_f16,  // nullable
    const uint16_t* __restrict__ a_f16,  // [rank, in_dim] FP16
    float* __restrict__ z_f32,           // [M, rank] FP32
    int32_t M,
    int32_t in_dim,
    int32_t rank) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 16;
  const int32_t cnt = min(16, M - m0);
  if (r >= rank || cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const uint16_t* arow = a_f16 + static_cast<size_t>(r) * in_dim;

  float acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                   0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (x_f32) {
    const float* xbase = x_f32 + static_cast<size_t>(m0) * in_dim;
    if (cnt == 16) {
      for (int32_t c = tid; c < in_dim; c += 256) {
        const float aw = dev_f16_to_f32(arow[c]);
#pragma unroll
        for (int32_t i = 0; i < 16; ++i) {
          acc[i] = fmaf(xbase[static_cast<size_t>(i) * in_dim + c], aw, acc[i]);
        }
      }
    } else {
      for (int32_t c = tid; c < in_dim; c += 256) {
        const float aw = dev_f16_to_f32(arow[c]);
        for (int32_t i = 0; i < cnt; ++i) {
          acc[i] = fmaf(xbase[static_cast<size_t>(i) * in_dim + c], aw, acc[i]);
        }
      }
    }
  } else if (x_f16) {
    const uint16_t* xbase = x_f16 + static_cast<size_t>(m0) * in_dim;
    if (cnt == 16) {
      for (int32_t c = tid; c < in_dim; c += 256) {
        const float aw = dev_f16_to_f32(arow[c]);
#pragma unroll
        for (int32_t i = 0; i < 16; ++i) {
          acc[i] = fmaf(dev_f16_to_f32(xbase[static_cast<size_t>(i) * in_dim + c]), aw, acc[i]);
        }
      }
    } else {
      for (int32_t c = tid; c < in_dim; c += 256) {
        const float aw = dev_f16_to_f32(arow[c]);
        for (int32_t i = 0; i < cnt; ++i) {
          acc[i] = fmaf(dev_f16_to_f32(xbase[static_cast<size_t>(i) * in_dim + c]), aw, acc[i]);
        }
      }
    }
  }

  __shared__ float s_w[16][8];
  for (int32_t i = 0; i < cnt; ++i) {
    const float ws = muse_wave_sum(acc[i]);
    if (lane == 0) s_w[i][wave] = ws;
  }
  __syncthreads();
  for (int32_t i = wave; i < cnt; i += 8) {
    const float tot = muse_wave_sum((lane < 8) ? s_w[i][lane] : 0.0f);
    if (lane == 0) z_f32[static_cast<size_t>(m0 + i) * rank + r] = tot;
  }
}

extern "C" __global__ void __launch_bounds__(128) k_muse_lora_up_add_m16(
    const float* __restrict__ z_f32,     // [M, rank] FP32
    const uint16_t* __restrict__ b_f16,  // [out_dim, rank] FP16
    float* __restrict__ y,               // [M, y_stride] F32 (updated in-place!)
    int32_t y_stride,
    int32_t M,
    int32_t out_dim,
    int32_t rank,
    float lora_scale) {
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 16;
  const int32_t cnt = min(16, M - m0);
  if (cnt <= 0 || rank > 256) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t o = static_cast<int32_t>(blockIdx.x) * 16 + (tid >> 3);
  const int32_t l8 = tid & 7;

  __shared__ float s_z[16][256];
  for (int32_t i = 0; i < cnt; ++i) {
    const float* zm = z_f32 + static_cast<size_t>(m0 + i) * rank;
    for (int32_t r = tid; r < rank; r += 128) {
      s_z[i][r] = zm[r];
    }
  }
  __syncthreads();

  if (o >= out_dim) return;
  const uint16_t* brow = b_f16 + static_cast<size_t>(o) * rank;
  float acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                   0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (cnt == 16) {
    for (int32_t r = l8; r < rank; r += 8) {
      const float bw = dev_f16_to_f32(brow[r]);
#pragma unroll
      for (int32_t i = 0; i < 16; ++i) {
        acc[i] = fmaf(s_z[i][r], bw, acc[i]);
      }
    }
  } else {
    for (int32_t r = l8; r < rank; r += 8) {
      const float bw = dev_f16_to_f32(brow[r]);
      for (int32_t i = 0; i < cnt; ++i) {
        acc[i] = fmaf(s_z[i][r], bw, acc[i]);
      }
    }
  }
  for (int32_t i = 0; i < cnt; ++i) {
    float v = acc[i];
    v += __shfl_xor(v, 4, 8);
    v += __shfl_xor(v, 2, 8);
    v += __shfl_xor(v, 1, 8);
    if (l8 == 0) {
      y[static_cast<size_t>(m0 + i) * y_stride + o] += v * lora_scale;
    }
  }
}

// Hardware WMMA16 (16x16x16 FP16->FP32) FP16 LoRA for M in 16..64:
// Reads A/B weights from VRAM exactly ONCE across all M <= 64 rows (4x less
// weight traffic than m16 at C=4 / M=64) while coalescing global loads/stores
// and aliasing the wave-reduction buffer with sX to keep LDS at 12-20 KiB.
//   k_muse_lora_down_wmma:   Grid: (rank / 16, 1, 1),          Block: 256 (N_TILE=16, BK=128)
//   k_muse_lora_up_add_wmma: Grid: ((out_dim + 31) / 32, 1, 1), Block: 256 (N_TILE=32, BK=64)
__device__ __forceinline__ uint2 muse_pack_f4_to_f16x4(float4 v) noexcept {
  fp16_t h[4] = {muse_f32_to_fp16_val(v.x), muse_f32_to_fp16_val(v.y),
                 muse_f32_to_fp16_val(v.z), muse_f32_to_fp16_val(v.w)};
  uint2 out;
  __builtin_memcpy(&out, h, 8);
  return out;
}

template <int32_t kNBlocks, int32_t kBk>
struct alignas(16) MuseLoraWmmaSharedX {
  union {
    uint4 u4[64][kBk / 8];
    uint2 u2[64][kBk / 4];
    float red[kNBlocks][8 / kNBlocks][16][16];
  };
};

template <int32_t kNBlocks, int32_t kBk, bool kAddScaled, bool kAllowX16, int32_t kMTiles>
__device__ __forceinline__ void muse_lora_wmma_impl(
    const float* __restrict__ x_f32,
    const uint16_t* __restrict__ x_f16,
    const uint16_t* __restrict__ w_f16,
    float* __restrict__ y,
    int32_t y_stride,
    int32_t M,
    int32_t N,
    int32_t K,
    float scale,
    MuseLoraWmmaSharedX<kNBlocks, kBk>& sh_x,
    uint4 (&sh_w)[kNBlocks * 16][kBk / 8]) {
  constexpr int32_t kNTile = kNBlocks * 16;
  constexpr int32_t kBkU4 = kBk / 8;
  constexpr int32_t kBkF4 = kBk / 4;
  constexpr int32_t kWaveK = 8 / kNBlocks;
  constexpr int32_t kXRowsPerStep = 256 / kBkF4;
  constexpr int32_t kEpRowsPerStep = 256 / kNTile;
  static_assert(kWaveK * 16 == kBk, "kWaveK * 16 must equal kBk");
  static_assert(kNTile * kBkU4 == 256, "kNTile * kBkU4 must map 1 uint4 per thread");

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t wn_idx = wave & (kNBlocks - 1);
  const int32_t wk_idx = wave / kNBlocks;
  const int32_t wn = wn_idx * 16;
  const int32_t c0 = wk_idx * 2;
  const int32_t c1 = c0 + 1;
  const int32_t n0 = static_cast<int32_t>(blockIdx.x) * kNTile;

  const int32_t wr = tid / kBkU4;
  const int32_t wc = tid & (kBkU4 - 1);
  const int32_t w_row = n0 + wr;
  const bool w_row_ok = (w_row < N);
  const uint16_t* w_ptr = w_row_ok ? (w_f16 + static_cast<size_t>(w_row) * K) : nullptr;

  auto load_w = [&](int32_t k0) __attribute__((always_inline)) -> uint4 {
    const int32_t k_col = k0 + wc * 8;
    return (w_row_ok && k_col < K)
        ? *reinterpret_cast<const uint4*>(w_ptr + k_col)
        : make_uint4(0u, 0u, 0u, 0u);
  };

  f32_vec8_t acc[kMTiles];
#pragma unroll
  for (int32_t mt = 0; mt < kMTiles; ++mt) {
    acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  uint4 pf_w = load_w(0);
  const int32_t xr = tid / kBkF4;
  const int32_t xc = tid & (kBkF4 - 1);
  const int32_t sw_l = l16 & 7;

  for (int32_t k0 = 0; k0 < K; k0 += kBk) {
    sh_w[wr][wc ^ (wr & 7)] = pf_w;
    if (!kAllowX16 || x_f32 != nullptr) {
      const int32_t k_col = k0 + xc * 4;
      const bool k_ok = (k_col < K);
#pragma unroll
      for (int32_t m_off = 0; m_off < kMTiles * 16; m_off += kXRowsPerStep) {
        const int32_t m_row = m_off + xr;
        const float4 fv = (m_row < M && k_ok)
            ? *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_row) * K + k_col)
            : make_float4(0.f, 0.f, 0.f, 0.f);
        sh_x.u2[m_row][((xc >> 1) ^ (m_row & 7)) * 2 + (xc & 1)] = muse_pack_f4_to_f16x4(fv);
      }
    } else {
      const int32_t k_col = k0 + wc * 8;
      const bool k_ok = (k_col < K);
#pragma unroll
      for (int32_t m_off = 0; m_off < kMTiles * 16; m_off += kNTile) {
        const int32_t m_row = m_off + wr;
        sh_x.u4[m_row][wc ^ (m_row & 7)] = (m_row < M && k_ok)
            ? *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(m_row) * K + k_col)
            : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    if (k0 + kBk < K) pf_w = load_w(k0 + kBk);

    const uint4 b_pair[2] = {sh_w[wn + l16][c0 ^ sw_l], sh_w[wn + l16][c1 ^ sw_l]};
    fp16_vec16_t b_frag;
    __builtin_memcpy(&b_frag, b_pair, 32);

#pragma unroll
    for (int32_t mt = 0; mt < kMTiles; ++mt) {
      const int32_t r = mt * 16 + l16;
      const uint4 a_pair[2] = {sh_x.u4[r][c0 ^ sw_l], sh_x.u4[r][c1 ^ sw_l]};
      fp16_vec16_t a_frag;
      __builtin_memcpy(&a_frag, a_pair, 32);
      acc[mt] = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a_frag, b_frag, acc[mt]);
    }
    __syncthreads();
  }

  const int32_t ep_cc = tid & (kNTile - 1);
  const int32_t ep_wn = ep_cc >> 4;
  const int32_t ep_col16 = ep_cc & 15;
  const int32_t ep_rr0 = tid / kNTile;
  const int32_t n_idx = n0 + ep_cc;

#pragma unroll
  for (int32_t mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t r = kps::keel::gpu_compat::wmma_row_off(lhi, k);
      sh_x.red[wn_idx][wk_idx][r][l16] = acc[mt][k];
    }
    __syncthreads();
    if (n_idx < N) {
#pragma unroll
      for (int32_t rr = ep_rr0; rr < 16; rr += kEpRowsPerStep) {
        const int32_t m_idx = mt * 16 + rr;
        if (m_idx < M) {
          float sum = 0.0f;
#pragma unroll
          for (int32_t s = 0; s < kWaveK; ++s) {
            sum += sh_x.red[ep_wn][s][rr][ep_col16];
          }
          float& dst = y[static_cast<size_t>(m_idx) * y_stride + n_idx];
          dst = kAddScaled ? (dst + sum * scale) : sum;
        }
      }
    }
    if (mt + 1 < kMTiles) __syncthreads();
  }
}

template <int32_t kNBlocks, int32_t kBk, bool kAddScaled, bool kAllowX16>
__device__ __forceinline__ void muse_lora_wmma_dispatch(
    const float* __restrict__ x_f32,
    const uint16_t* __restrict__ x_f16,
    const uint16_t* __restrict__ w_f16,
    float* __restrict__ y,
    int32_t y_stride,
    int32_t M,
    int32_t N,
    int32_t K,
    float scale,
    MuseLoraWmmaSharedX<kNBlocks, kBk>& sh_x,
    uint4 (&sh_w)[kNBlocks * 16][kBk / 8]) {
  if (M <= 16) {
    muse_lora_wmma_impl<kNBlocks, kBk, kAddScaled, kAllowX16, 1>(
        x_f32, x_f16, w_f16, y, y_stride, M, N, K, scale, sh_x, sh_w);
  } else if (M <= 32) {
    muse_lora_wmma_impl<kNBlocks, kBk, kAddScaled, kAllowX16, 2>(
        x_f32, x_f16, w_f16, y, y_stride, M, N, K, scale, sh_x, sh_w);
  } else if (M <= 48) {
    muse_lora_wmma_impl<kNBlocks, kBk, kAddScaled, kAllowX16, 3>(
        x_f32, x_f16, w_f16, y, y_stride, M, N, K, scale, sh_x, sh_w);
  } else {
    muse_lora_wmma_impl<kNBlocks, kBk, kAddScaled, kAllowX16, 4>(
        x_f32, x_f16, w_f16, y, y_stride, M, N, K, scale, sh_x, sh_w);
  }
}

extern "C" __global__ void __launch_bounds__(256, 2) k_muse_lora_down_wmma(
    const float* __restrict__ x_f32,     // nullable (if null, reads x_f16)
    const uint16_t* __restrict__ x_f16,  // nullable
    const uint16_t* __restrict__ a_f16,  // [rank, in_dim] FP16
    float* __restrict__ z_f32,           // [M, rank] FP32
    int32_t M,
    int32_t in_dim,
    int32_t rank) {
  if (M <= 0 || M > 64 || (in_dim & 15) != 0 || (rank & 15) != 0) return;
  if (x_f32 == nullptr && x_f16 == nullptr) return;
  __shared__ MuseLoraWmmaSharedX<1, 128> sh_x;
  __shared__ uint4 sh_w[16][16];
  muse_lora_wmma_dispatch<1, 128, false, true>(
      x_f32, x_f16, a_f16, z_f32, rank, M, rank, in_dim, 1.0f, sh_x, sh_w);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_muse_lora_up_add_wmma(
    const float* __restrict__ z_f32,     // [M, rank] FP32
    const uint16_t* __restrict__ b_f16,  // [out_dim, rank] FP16
    float* __restrict__ y,               // [M, y_stride] F32 (updated in-place!)
    int32_t y_stride,
    int32_t M,
    int32_t out_dim,
    int32_t rank,
    float lora_scale) {
  if (M <= 0 || M > 64 || (rank & 15) != 0 || (out_dim & 15) != 0) return;
  __shared__ MuseLoraWmmaSharedX<2, 64> sh_x;
  __shared__ uint4 sh_w[32][8];
  muse_lora_wmma_dispatch<2, 64, true, false>(
      z_f32, nullptr, b_f16, y, y_stride, M, out_dim, rank, lora_scale, sh_x, sh_w);
}

// ---------------------------------------------------------------------------
// 16b. SoloSpec Soft-Embedding Draft Block + Weightless RMSNorm (embed_norm convention).
// fmt: 0 = Q8_0 SOA, 1 = BF16, 2 = F32.
// Grid: (B, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_solospec_soft_embed(
    const uint8_t* __restrict__ emb_w,
    const uint16_t* __restrict__ emb_sc,      // Q8_0 SOA scales when fmt==0, else null
    int32_t emb_sc_stride,
    const int32_t* __restrict__ slot_tok_ids, // [B, max_k]
    const float* __restrict__ slot_probs,     // [B, max_k]
    const int32_t* __restrict__ slot_counts,  // [B]
    float* __restrict__ out_h,                // [B, D] normed residual
    float* __restrict__ out_raw,              // nullable [B, D]
    int32_t B,
    int32_t max_k,
    int32_t D,
    int32_t fmt,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= B) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t k_cnt = max(1, min(max_k, slot_counts[m]));
  const int32_t* toks = slot_tok_ids + static_cast<size_t>(m) * max_k;
  const float* probs = slot_probs + static_cast<size_t>(m) * max_k;

  __shared__ float s_wave[8];
  float ss = 0.0f;
  float* dst_h = out_h + static_cast<size_t>(m) * D;
  float* dst_r = out_raw ? (out_raw + static_cast<size_t>(m) * D) : nullptr;

  for (int32_t c = tid; c < D; c += 256) {
    float val = 0.0f;
    for (int32_t k = 0; k < k_cnt; ++k) {
      const int32_t tok = toks[k];
      const float p = probs[k];
      if (p == 0.0f || tok < 0) continue;
      float e = 0.0f;
      if (fmt == 0) {
        const int32_t b = c >> 5;
        const int8_t q = reinterpret_cast<const int8_t*>(emb_w)[static_cast<size_t>(tok) * D + c];
        const float d = dev_f16_to_f32(emb_sc[static_cast<size_t>(tok) * emb_sc_stride + b]);
        e = d * static_cast<float>(q);
      } else if (fmt == 1) {
        e = dev_bf16_to_f32(reinterpret_cast<const uint16_t*>(emb_w)[static_cast<size_t>(tok) * D + c]);
      } else {
        e = reinterpret_cast<const float*>(emb_w)[static_cast<size_t>(tok) * D + c];
      }
      val = fmaf(p, e, val);
    }
    dst_h[c] = val;
    if (dst_r) dst_r[c] = val;
    ss = fmaf(val, val, ss);
  }
  ss = muse_wave_sum(ss);
  if (lane == 0) s_wave[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_wave[tid] : 0.0f;
  tot = muse_wave_sum(tot);
  if (tid == 0) s_wave[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = s_wave[0];
  for (int32_t c = tid; c < D; c += 256) {
    dst_h[c] *= inv;
  }
}

// ---------------------------------------------------------------------------
// 16c. Tree & Graph-Meta QK-Norm + Decoupled RoPE + Physical KV Write (FP16 & TQ4).
// RoPE position = dev_rope_pos ? dev_rope_pos[m] : (base_p + m)
// KV write slot = dev_kv_pos ? dev_kv_pos[m] : (base_p + m), wrapped mod swa_ring_cap.
//   k_muse_qk_norm_rope_kv_write_tree:     Grid (n_heads + n_kv, M, 1), Block 64.
//   k_muse_qk_norm_rope_kv_write_tree_tq4: Grid (n_heads + n_kv, M, 1), Block 32.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(64) k_muse_qk_norm_rope_kv_write_tree(
    float* __restrict__ qkvg,
    uint16_t* __restrict__ k_cache_single,
    uint16_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,  // nullable
    const uint64_t* __restrict__ slot_v_ptrs,  // nullable
    const int32_t* __restrict__ dev_rope_pos,  // nullable (logical_pos[m] for RoPE)
    const int32_t* __restrict__ dev_kv_pos,    // nullable (physical KV write slot[m])
    const int32_t* __restrict__ dev_base_pos,  // nullable (*dev_base_pos + m fallback)
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_ring_cap,
    float rope_theta,
    float qk_eps,
    float qk_scale_factor) {
  const int32_t h_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || h_idx >= n_heads + n_kv) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t half_hd = head_dim >> 1;
  const int32_t qdim = n_heads * head_dim;
  const int32_t kvdim = n_kv * head_dim;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  float* row = qkvg + static_cast<size_t>(m) * stride;

  const int32_t base_p = dev_base_pos ? (*dev_base_pos) : pos0;
  const int32_t rope_pos = dev_rope_pos ? dev_rope_pos[m] : (base_p + m);
  const int32_t kv_pos = dev_kv_pos ? dev_kv_pos[m] : (base_p + m);

  const bool is_q = (h_idx < n_heads);
  const int32_t kh = is_q ? h_idx : (h_idx - n_heads);
  float* vec = is_q ? (row + static_cast<size_t>(kh) * head_dim)
                    : (row + 2 * qdim + static_cast<size_t>(kh) * head_dim);

  __shared__ float s_sum[2];
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  float x0 = 0.0f, x1 = 0.0f, ss = 0.0f;
  if (tid < half_hd) {
    x0 = vec[tid];
    x1 = vec[tid + half_hd];
    ss = fmaf(x0, x0, x1 * x1);
  }
  ss = muse_wave_sum(ss);
  if (lane == 0) s_sum[wave] = ss;
  __syncthreads();
  const float inv = rsqrtf((s_sum[0] + s_sum[1]) / static_cast<float>(head_dim) + qk_eps);
  const float mult = is_q ? (inv * qk_scale_factor) : inv;

  if (tid < half_hd) {
    float y0 = x0 * mult;
    float y1 = x1 * mult;
    if (rope_theta > 0.0f) {
      const float freq = static_cast<float>(rope_pos) * exp2f(-log2f(rope_theta) * static_cast<float>(2 * tid) / static_cast<float>(head_dim));
      float s_val, c_val;
      __sincosf(freq, &s_val, &c_val);
      const float r0 = y0 * c_val - y1 * s_val;
      const float r1 = y1 * c_val + y0 * s_val;
      y0 = r0;
      y1 = r1;
    }
    if (is_q) {
      vec[tid] = y0;
      vec[tid + half_hd] = y1;
    } else {
      const int32_t wpos = (swa_ring_cap > 0) ? (kv_pos % swa_ring_cap) : kv_pos;
      uint16_t* kc = slot_k_ptrs ? reinterpret_cast<uint16_t*>(slot_k_ptrs[m]) : k_cache_single;
      uint16_t* vc = slot_v_ptrs ? reinterpret_cast<uint16_t*>(slot_v_ptrs[m]) : v_cache_single;
      uint16_t* kdst = kc + static_cast<size_t>(wpos) * kvdim + static_cast<size_t>(kh) * head_dim;
      uint16_t* vdst = vc + static_cast<size_t>(wpos) * kvdim + static_cast<size_t>(kh) * head_dim;
      const float* vsrc = row + 2 * qdim + kvdim + static_cast<size_t>(kh) * head_dim;
      kdst[tid] = dev_f32_to_f16(y0);
      kdst[tid + half_hd] = dev_f32_to_f16(y1);
      vdst[tid] = dev_f32_to_f16(vsrc[tid]);
      vdst[tid + half_hd] = dev_f32_to_f16(vsrc[tid + half_hd]);
    }
  }
}

template <bool kIsKTq8>
__device__ __forceinline__ void muse_qk_norm_rope_kv_write_tree_tq_impl(
    float* __restrict__ qkvg,
    uint8_t* __restrict__ k_cache_single,
    uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ dev_rope_pos,
    const int32_t* __restrict__ dev_kv_pos,
    const int32_t* __restrict__ dev_base_pos,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    float rope_theta,
    float qk_eps,
    float qk_scale_factor,
    int32_t salt_layer) noexcept {
  const int32_t h_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || h_idx >= n_heads + n_kv || head_dim != 128) return;

  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t d4 = lane << 2;
  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  float* row = qkvg + static_cast<size_t>(m) * stride;

  const int32_t base_p = dev_base_pos ? (*dev_base_pos) : pos0;
  const int32_t rope_pos = dev_rope_pos ? dev_rope_pos[m] : (base_p + m);
  const int32_t kv_pos = dev_kv_pos ? dev_kv_pos[m] : (base_p + m);

  const bool is_q = (h_idx < n_heads);
  const int32_t kh = is_q ? h_idx : (h_idx - n_heads);
  const int32_t G = n_heads / n_kv;
  const uint32_t salt = tq_kv::dev_fwht_kv_salt(salt_layer, is_q ? (kh / G) : kh);
  float* vec = is_q ? (row + static_cast<size_t>(kh) * 128u)
                    : (row + static_cast<size_t>(2 * qdim) + static_cast<size_t>(kh) * 128u);

  float4 v = *reinterpret_cast<const float4*>(vec + d4);
  float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  ss = muse_wave_sum(ss);
  const float inv = rsqrtf(ss * (1.0f / 128.0f) + qk_eps) * (is_q ? qk_scale_factor : 1.0f);
  v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;

  if (rope_theta > 0.0f) {
    const float px = __shfl_xor(v.x, 16, 32);
    const float py = __shfl_xor(v.y, 16, 32);
    const float pz = __shfl_xor(v.z, 16, 32);
    const float pw = __shfl_xor(v.w, 16, 32);
    const bool is_hi = (lane >= 16);
    const int32_t d_pair0 = (lane & 15) << 2;
    float freqs[4];
    muse_rope128_freqs(rope_pos, d_pair0, rope_theta, freqs);
    auto rot1 = [&](float self_v, float partner_v, float freq) __attribute__((always_inline)) -> float {
      float s_val, c_val;
      __sincosf(freq, &s_val, &c_val);
      return is_hi ? (self_v * c_val + partner_v * s_val) : (self_v * c_val - partner_v * s_val);
    };
    v.x = rot1(v.x, px, freqs[0]);
    v.y = rot1(v.y, py, freqs[1]);
    v.z = rot1(v.z, pz, freqs[2]);
    v.w = rot1(v.w, pw, freqs[3]);
  }

  tq_kv::dev_fwht128_wave32_contig(v, lane, /*inverse=*/false, salt);
  if (is_q) {
    *reinterpret_cast<float4*>(vec + d4) = v;
    return;
  }

  const float* vsrc = row + 2 * qdim + kvdim + static_cast<size_t>(kh) * 128u;
  float4 vv = *reinterpret_cast<const float4*>(vsrc + d4);
  tq_kv::dev_fwht128_wave32_contig(vv, lane, /*inverse=*/false, salt);

  const int32_t wpos = (swa_ring_cap > 0) ? (kv_pos % swa_ring_cap) : kv_pos;
  uint8_t* kc = slot_k_ptrs ? reinterpret_cast<uint8_t*>(slot_k_ptrs[m]) : k_cache_single;
  uint8_t* vc = slot_v_ptrs ? reinterpret_cast<uint8_t*>(slot_v_ptrs[m]) : v_cache_single;
  const int32_t k_rb = kIsKTq8 ? muse_tq8_row_bytes(n_kv) : tq4_row_bytes;
  uint8_t* krow = kc + static_cast<size_t>(wpos) * static_cast<size_t>(k_rb);
  uint8_t* vrow = vc + static_cast<size_t>(wpos) * static_cast<size_t>(tq4_row_bytes);
  if constexpr (kIsKTq8) {
    uint32_t k_pk4 = 0u;
    uint16_t k_sc = 0u;
    muse_quant_tq8_wave32(v, k_pk4, k_sc);
    reinterpret_cast<uint32_t*>(krow + static_cast<size_t>(kh) * 128u)[lane] = k_pk4;
    if (lane == 0) {
      *reinterpret_cast<uint16_t*>(krow + static_cast<size_t>(n_kv) * 128u + static_cast<size_t>(kh) * 2u) = k_sc;
    }
  } else {
    uint16_t k_pk = 0u, k_sc = 0u;
    muse_quant_tq4_wave32(v, true, k_pk, k_sc);
    reinterpret_cast<uint16_t*>(krow + static_cast<size_t>(kh) * 64u)[lane] = k_pk;
    if (lane == 0) {
      *reinterpret_cast<uint16_t*>(krow + static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kh) * 2u) = k_sc;
    }
  }
  uint16_t v_pk = 0u, v_sc = 0u;
  muse_quant_tq4_wave32(vv, false, v_pk, v_sc);
  reinterpret_cast<uint16_t*>(vrow + static_cast<size_t>(kh) * 64u)[lane] = v_pk;
  if (lane == 0) {
    *reinterpret_cast<uint16_t*>(vrow + static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kh) * 2u) = v_sc;
  }
}

extern "C" __global__ void __launch_bounds__(32) k_muse_qk_norm_rope_kv_write_tree_tq4(
    float* __restrict__ qkvg,
    uint8_t* __restrict__ k_cache_single,
    uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ dev_rope_pos,
    const int32_t* __restrict__ dev_kv_pos,
    const int32_t* __restrict__ dev_base_pos,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    float rope_theta,
    float qk_eps,
    float qk_scale_factor,
    int32_t salt_layer) {
  muse_qk_norm_rope_kv_write_tree_tq_impl<false>(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs,
      dev_rope_pos, dev_kv_pos, dev_base_pos, pos0, M, n_heads, n_kv, head_dim,
      swa_ring_cap, tq4_row_bytes, rope_theta, qk_eps, qk_scale_factor, salt_layer);
}

extern "C" __global__ void __launch_bounds__(32) k_muse_qk_norm_rope_kv_write_tree_tq8k(
    float* __restrict__ qkvg,
    uint8_t* __restrict__ k_cache_single,
    uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ dev_rope_pos,
    const int32_t* __restrict__ dev_kv_pos,
    const int32_t* __restrict__ dev_base_pos,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    float rope_theta,
    float qk_eps,
    float qk_scale_factor,
    int32_t salt_layer) {
  muse_qk_norm_rope_kv_write_tree_tq_impl<true>(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs,
      dev_rope_pos, dev_kv_pos, dev_base_pos, pos0, M, n_heads, n_kv, head_dim,
      swa_ring_cap, tq4_row_bytes, rope_theta, qk_eps, qk_scale_factor, salt_layer);
}

// ---------------------------------------------------------------------------
// 16d. SoloSpec Tree-Masked & Bidirectional Draft GQA-16 Attention + Split-K.
// Supports:
//   - Causal prefix [t_start .. base_pos - 1]
//   - Tree nodes [base_pos .. base_pos + M - 1] masked by ancestry_mask[m] (is_bidir == 0)
//     OR bidirectional draft block [base_pos .. base_pos + M - 1] (is_bidir != 0)
//   - Dynamic graph_meta_buf_ overrides: dev_base_pos, dev_rope_pos, dev_ancestry_mask, dev_n_splits_ptr.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void muse_gqa16_online_softmax_masked(
    MuseGqa16Shared& sh,
    int32_t t_cnt,
    uint32_t valid_mask,
    int32_t tid) noexcept {
  if (tid < 16) {
    const int32_t gh = tid;
    if (valid_mask == 0u || t_cnt <= 0) {
      sh.s_alpha[gh] = 1.0f;
#pragma unroll
      for (int32_t ti = 0; ti < 16; ++ti) sh.sP[gh][ti] = 0u;
      return;
    }
    const bool has_prev = (sh.s_m[gh] > -1e29f);
    float row_max = has_prev ? sh.s_m[gh] : -1e30f;
#pragma unroll
    for (int32_t ti = 0; ti < 16; ++ti) {
      if (ti < t_cnt && ((valid_mask & (1u << ti)) != 0u)) {
        const float v = sh.sS[0][gh][ti] + sh.sS[1][gh][ti] + sh.sS[2][gh][ti] + sh.sS[3][gh][ti];
        sh.sS[0][gh][ti] = v;
        row_max = fmaxf(row_max, v);
      }
    }
    const float alpha = has_prev ? __expf(sh.s_m[gh] - row_max) : 0.0f;
    float row_sum = sh.s_l[gh] * alpha;
#pragma unroll
    for (int32_t ti = 0; ti < 16; ++ti) {
      const float p = (ti < t_cnt && ((valid_mask & (1u << ti)) != 0u)) ? __expf(sh.sS[0][gh][ti] - row_max) : 0.0f;
      row_sum += p;
      sh.sP[gh][ti] = dev_f32_to_f16(p);
    }
    sh.s_m[gh] = row_max;
    sh.s_l[gh] = row_sum;
    sh.s_alpha[gh] = alpha;
  }
}

__device__ __forceinline__ uint32_t muse_tree_tile_valid_mask(
    int32_t tb,
    int32_t t_cnt,
    int32_t m,
    int32_t M,
    int32_t q_pos,
    int32_t base_pos,
    int32_t swa_window,
    int32_t is_bidir,
    uint32_t mask_m,
    const int32_t* __restrict__ dev_rope_pos) noexcept {
  uint32_t vm = 0u;
  for (int32_t ti = 0; ti < t_cnt; ++ti) {
    const int32_t j = tb + ti;
    if (j >= M) break;
    bool vis = (is_bidir != 0) ? true : (mask_m != 0u ? ((mask_m & (1u << j)) != 0u) : (j <= m));
    if (vis && swa_window > 0) {
      const int32_t k_pos = (is_bidir == 0 && dev_rope_pos) ? dev_rope_pos[j] : (base_pos + j);
      if ((q_pos - k_pos) >= swa_window) vis = false;
    }
    if (vis) vm |= (1u << ti);
  }
  return vm;
}

template <bool kTq4 = false, bool kIsKTq8 = false>
__device__ __forceinline__ void muse_gqa16_attn_range_accum(
    MuseGqa16Shared& sh,
    const void* __restrict__ kc_raw,
    const void* __restrict__ vc_raw,
    int32_t t_base,
    int32_t range_len,
    int32_t kv_stride_or_dim,
    int32_t n_kv,
    int32_t kvh,
    int32_t swa_ring_cap,
    bool is_tree_tail,
    int32_t m,
    int32_t M,
    int32_t q_pos,
    int32_t base_pos,
    int32_t swa_window,
    int32_t is_bidir,
    uint32_t mask_m,
    const int32_t* __restrict__ dev_rope_pos,
    int32_t tid,
    int32_t wave,
    int32_t lane,
#if defined(__CUDACC__)
    float o_c[4][4]
#else
    f32_vec8_t& o0,
    f32_vec8_t& o1
#endif
) noexcept {
  const int32_t d_base = wave * 32;
#if defined(__CUDACC__)
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t c0 = tid4 * 2;
#else
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
#endif

  for (int32_t tb = 0; tb < range_len; tb += 16) {
    const int32_t t_cnt = min(16, range_len - tb);
    const uint32_t valid_mask = is_tree_tail
        ? muse_tree_tile_valid_mask(tb, t_cnt, m, M, q_pos, base_pos, swa_window, is_bidir, mask_m, dev_rope_pos)
        : ((t_cnt == 16) ? 0xFFFFu : ((1u << t_cnt) - 1u));
    if (valid_mask == 0u) continue;

    if constexpr (kTq4) {
      muse_gqa16_load_k_tile_tq4<kIsKTq8>(sh, reinterpret_cast<const uint8_t*>(kc_raw),
                                          t_base + tb, t_cnt, kv_stride_or_dim, n_kv, kvh, swa_ring_cap, tid);
    } else {
      muse_gqa16_load_k_tile(sh, reinterpret_cast<const uint16_t*>(kc_raw),
                             t_base + tb, t_cnt, kv_stride_or_dim, kvh, swa_ring_cap, tid);
    }
    __syncthreads();

#if defined(__CUDACC__)
    float sc_lo[4] = {0.f, 0.f, 0.f, 0.f};
    float sc_hi[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      const int32_t d = d_base + ks;
      uint32_t a0, a1, a2, a3;
      muse_cuda_load_a_m16k16(&sh.sQ[0][d], 136, gid, tid4, a0, a1, a2, a3);
      const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&sh.sKV.k[gid][d + c0]);
      const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&sh.sKV.k[gid][d + c0 + 8]);
      const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&sh.sKV.k[gid + 8][d + c0]);
      const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&sh.sKV.k[gid + 8][d + c0 + 8]);
      muse_cuda_mma_m16n8k16_f32_f16(sc_lo, a0, a1, a2, a3, b0_lo, b1_lo, sc_lo);
      muse_cuda_mma_m16n8k16_f32_f16(sc_hi, a0, a1, a2, a3, b0_hi, b1_hi, sc_hi);
    }
    sh.sS[wave][gid][c0]         = sc_lo[0];
    sh.sS[wave][gid][c0 + 1]     = sc_lo[1];
    sh.sS[wave][gid + 8][c0]     = sc_lo[2];
    sh.sS[wave][gid + 8][c0 + 1] = sc_lo[3];
    sh.sS[wave][gid][c0 + 8]     = sc_hi[0];
    sh.sS[wave][gid][c0 + 9]     = sc_hi[1];
    sh.sS[wave][gid + 8][c0 + 8] = sc_hi[2];
    sh.sS[wave][gid + 8][c0 + 9] = sc_hi[3];
#else
    f32_vec8_t sc_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    fp16_vec16_t qa, kb;
    __builtin_memcpy(&qa, &sh.sQ[l16][d_base + 0], 32);
    __builtin_memcpy(&kb, &sh.sKV.k[l16][d_base + 0], 32);
    sc_acc = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(qa, kb, sc_acc);
    __builtin_memcpy(&qa, &sh.sQ[l16][d_base + 16], 32);
    __builtin_memcpy(&kb, &sh.sKV.k[l16][d_base + 16], 32);
    sc_acc = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(qa, kb, sc_acc);
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      sh.sS[wave][kps::keel::gpu_compat::wmma_row_off(lhi, k)][l16] = sc_acc[k];
    }
#endif
    __syncthreads();

    muse_gqa16_online_softmax_masked(sh, t_cnt, valid_mask, tid);
    if constexpr (kTq4) {
      muse_gqa16_load_vt_tile_tq4(sh, reinterpret_cast<const uint8_t*>(vc_raw),
                                  t_base + tb, t_cnt, kv_stride_or_dim, n_kv, kvh, swa_ring_cap, tid);
    } else {
      muse_gqa16_load_vt_tile(sh, reinterpret_cast<const uint16_t*>(vc_raw),
                              t_base + tb, t_cnt, kv_stride_or_dim, kvh, swa_ring_cap, tid);
    }
    __syncthreads();

#if defined(__CUDACC__)
    const float a_lo = sh.s_alpha[gid];
    const float a_hi = sh.s_alpha[gid + 8];
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      o_c[t][0] *= a_lo; o_c[t][1] *= a_lo;
      o_c[t][2] *= a_hi; o_c[t][3] *= a_hi;
    }
    uint32_t pa0, pa1, pa2, pa3;
    muse_cuda_load_a_m16k16(&sh.sP[0][0], 20, gid, tid4, pa0, pa1, pa2, pa3);
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      const int32_t dr = d_base + t * 8 + gid;
      const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&sh.sKV.vt[dr][c0]);
      const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&sh.sKV.vt[dr][c0 + 8]);
      muse_cuda_mma_m16n8k16_f32_f16(o_c[t], pa0, pa1, pa2, pa3, vb0, vb1, o_c[t]);
    }
#else
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const float a = sh.s_alpha[kps::keel::gpu_compat::wmma_row_off(lhi, k)];
      o0[k] *= a;
      o1[k] *= a;
    }
    fp16_vec16_t pa, vb0, vb1;
    __builtin_memcpy(&pa, &sh.sP[l16][0], 32);
    __builtin_memcpy(&vb0, &sh.sKV.vt[d_base + l16][0], 32);
    __builtin_memcpy(&vb1, &sh.sKV.vt[d_base + 16 + l16][0], 32);
    o0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(pa, vb0, o0);
    o1 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(pa, vb1, o1);
#endif
    __syncthreads();
  }
}

// Single-pass Tree / Bidir-Draft / Graph-Meta GQA-16 Attention (FP16 KV).
// Grid: (n_kv, M, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_tree_attn_gate(
    const float* __restrict__ qkvg,
    const uint16_t* __restrict__ k_cache_single,
    const uint16_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,       // nullable
    const uint64_t* __restrict__ slot_v_ptrs,       // nullable
    const int32_t* __restrict__ dev_rope_pos,       // nullable (logical_pos[m])
    const int32_t* __restrict__ dev_base_pos,       // nullable (*dev_base_pos)
    const uint32_t* __restrict__ dev_ancestry_mask, // nullable (ancestry_mask[m])
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t is_bidir) {
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (kvh >= n_kv || m >= M || head_dim != 128) return;

  const int32_t G = n_heads / n_kv;
  const int32_t q_base = kvh * G;
  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float* row = qkvg + static_cast<size_t>(m) * stride;
  const float* q_ptr = row + static_cast<size_t>(q_base) * 128u;
  const float* g_ptr = row + qdim + static_cast<size_t>(q_base) * 128u;

  const bool is_batched = (slot_k_ptrs != nullptr);
  const bool batched_bidir = (is_batched && is_bidir != 0 && dev_ancestry_mask != nullptr);
  const int32_t base_p = dev_base_pos ? (*dev_base_pos) : pos0;
  const int32_t q_pos = dev_rope_pos ? dev_rope_pos[m] : (base_p + m);
  const bool tree_or_bidir = (!is_batched && (dev_ancestry_mask != nullptr || is_bidir != 0));
  const int32_t prefix_end = batched_bidir ? static_cast<int32_t>(dev_ancestry_mask[m])
                                           : (tree_or_bidir ? base_p : (q_pos + 1));
  const int32_t t_start = (swa_window > 0 && (q_pos + 1) > swa_window)
      ? min(prefix_end, max(0, q_pos + 1 - swa_window)) : 0;
  const int32_t prefix_len = max(0, prefix_end - t_start);
  const uint32_t mask_m = dev_ancestry_mask ? dev_ancestry_mask[m] : 0u;
  const uint16_t* kc = slot_k_ptrs ? reinterpret_cast<const uint16_t*>(slot_k_ptrs[m]) : k_cache_single;
  const uint16_t* vc = slot_v_ptrs ? reinterpret_cast<const uint16_t*>(slot_v_ptrs[m]) : v_cache_single;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d_base = wave * 32;
  __shared__ MuseGqa16Shared sh;
  muse_gqa16_load_q_init(sh, q_ptr, G, 128, tid);

#if defined(__CUDACC__)
  float o_c[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                     {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  if (prefix_len > 0) {
    muse_gqa16_attn_range_accum<false>(
        sh, kc, vc, t_start, prefix_len, kvdim, n_kv, kvh, swa_ring_cap,
        false, m, M, q_pos, base_p, swa_window, 0, 0u, dev_rope_pos, tid, wave, lane, o_c);
  }
  if (tree_or_bidir) {
    muse_gqa16_attn_range_accum<false>(
        sh, kc, vc, base_p, M, kvdim, n_kv, kvh, swa_ring_cap,
        true, m, M, q_pos, base_p, swa_window, is_bidir, mask_m, dev_rope_pos, tid, wave, lane, o_c);
  }
  float* om = out_f32 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * 128u;
  uint16_t* of = out_f16 ? (out_f16 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * 128u) : nullptr;
  uint16_t* ob = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * 128u) : nullptr;
  const int32_t gid = lane >> 2;
  const int32_t c0 = (lane & 3) * 2;
  const float inv0 = (sh.s_l[gid] > 0.0f) ? (1.0f / sh.s_l[gid]) : 0.0f;
  const float inv1 = (sh.s_l[gid + 8] > 0.0f) ? (1.0f / sh.s_l[gid + 8]) : 0.0f;
#pragma unroll
  for (int32_t t = 0; t < 4; ++t) {
    const int32_t col0 = d_base + t * 8 + c0;
    if (gid < G) {
      const size_t i0 = static_cast<size_t>(gid) * 128u + col0;
      const float v0 = (o_c[t][0] * inv0) * muse_sigmoid(g_ptr[i0]);
      const float v1 = (o_c[t][1] * inv0) * muse_sigmoid(g_ptr[i0 + 1]);
      om[i0] = v0; om[i0 + 1] = v1;
      if (of) { of[i0] = dev_f32_to_f16(v0); of[i0 + 1] = dev_f32_to_f16(v1); }
      if (ob) { ob[i0] = dev_f32_to_bf16_rn(v0); ob[i0 + 1] = dev_f32_to_bf16_rn(v1); }
    }
    if (gid + 8 < G) {
      const size_t i1 = static_cast<size_t>(gid + 8) * 128u + col0;
      const float v2 = (o_c[t][2] * inv1) * muse_sigmoid(g_ptr[i1]);
      const float v3 = (o_c[t][3] * inv1) * muse_sigmoid(g_ptr[i1 + 1]);
      om[i1] = v2; om[i1 + 1] = v3;
      if (of) { of[i1] = dev_f32_to_f16(v2); of[i1 + 1] = dev_f32_to_f16(v3); }
      if (ob) { ob[i1] = dev_f32_to_bf16_rn(v2); ob[i1 + 1] = dev_f32_to_bf16_rn(v3); }
    }
  }
#else
  f32_vec8_t o0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t o1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (prefix_len > 0) {
    muse_gqa16_attn_range_accum<false>(
        sh, kc, vc, t_start, prefix_len, kvdim, n_kv, kvh, swa_ring_cap,
        false, m, M, q_pos, base_p, swa_window, 0, 0u, dev_rope_pos, tid, wave, lane, o0, o1);
  }
  if (tree_or_bidir) {
    muse_gqa16_attn_range_accum<false>(
        sh, kc, vc, base_p, M, kvdim, n_kv, kvh, swa_ring_cap,
        true, m, M, q_pos, base_p, swa_window, is_bidir, mask_m, dev_rope_pos, tid, wave, lane, o0, o1);
  }
  float* om = out_f32 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * 128u;
  uint16_t* of = out_f16 ? (out_f16 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * 128u) : nullptr;
  uint16_t* ob = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * 128u) : nullptr;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
    if (gh < G) {
      const float inv_l = (sh.s_l[gh] > 0.0f) ? (1.0f / sh.s_l[gh]) : 0.0f;
      const size_t idx0 = static_cast<size_t>(gh) * 128u + d_base + l16;
      const size_t idx1 = idx0 + 16;
      const float v0 = (o0[k] * inv_l) * muse_sigmoid(g_ptr[idx0]);
      const float v1 = (o1[k] * inv_l) * muse_sigmoid(g_ptr[idx1]);
      om[idx0] = v0; om[idx1] = v1;
      if (of) { of[idx0] = dev_f32_to_f16(v0); of[idx1] = dev_f32_to_f16(v1); }
      if (ob) { ob[idx0] = dev_f32_to_bf16_rn(v0); ob[idx1] = dev_f32_to_bf16_rn(v1); }
    }
  }
#endif
}

// Single-pass Tree / Bidir-Draft / Graph-Meta GQA-16 Attention (TQ4 KV).
// Grid: (n_kv, M, 1), Block: 128.
template <bool kIsKTq8>
__device__ __forceinline__ void muse_gqa16_tree_attn_gate_tq_impl(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ dev_rope_pos,
    const int32_t* __restrict__ dev_base_pos,
    const uint32_t* __restrict__ dev_ancestry_mask,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t is_bidir,
    int32_t salt_layer) noexcept {
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (kvh >= n_kv || m >= M || head_dim != 128) return;

  const int32_t G = n_heads / n_kv;
  const int32_t q_base = kvh * G;
  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float* row = qkvg + static_cast<size_t>(m) * stride;
  const float* q_ptr = row + static_cast<size_t>(q_base) * 128u;
  const float* g_ptr = row + qdim + static_cast<size_t>(q_base) * 128u;

  const bool is_batched = (slot_k_ptrs != nullptr);
  const bool batched_bidir = (is_batched && is_bidir != 0 && dev_ancestry_mask != nullptr);
  const int32_t base_p = dev_base_pos ? (*dev_base_pos) : pos0;
  const int32_t q_pos = dev_rope_pos ? dev_rope_pos[m] : (base_p + m);
  const bool tree_or_bidir = (!is_batched && (dev_ancestry_mask != nullptr || is_bidir != 0));
  const int32_t prefix_end = batched_bidir ? static_cast<int32_t>(dev_ancestry_mask[m])
                                           : (tree_or_bidir ? base_p : (q_pos + 1));
  const int32_t t_start = (swa_window > 0 && (q_pos + 1) > swa_window)
      ? min(prefix_end, max(0, q_pos + 1 - swa_window)) : 0;
  const int32_t prefix_len = max(0, prefix_end - t_start);
  const uint32_t mask_m = dev_ancestry_mask ? dev_ancestry_mask[m] : 0u;
  const uint8_t* kc = slot_k_ptrs ? reinterpret_cast<const uint8_t*>(slot_k_ptrs[m]) : k_cache_single;
  const uint8_t* vc = slot_v_ptrs ? reinterpret_cast<const uint8_t*>(slot_v_ptrs[m]) : v_cache_single;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d_base = wave * 32;
  __shared__ MuseGqa16Shared sh;
  muse_gqa16_load_q_init(sh, q_ptr, G, 128, tid);

#if defined(__CUDACC__)
  float o_c[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                     {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  if (prefix_len > 0) {
    muse_gqa16_attn_range_accum<true, kIsKTq8>(
        sh, kc, vc, t_start, prefix_len, tq4_row_bytes, n_kv, kvh, swa_ring_cap,
        false, m, M, q_pos, base_p, swa_window, 0, 0u, dev_rope_pos, tid, wave, lane, o_c);
  }
  if (tree_or_bidir) {
    muse_gqa16_attn_range_accum<true, kIsKTq8>(
        sh, kc, vc, base_p, M, tq4_row_bytes, n_kv, kvh, swa_ring_cap,
        true, m, M, q_pos, base_p, swa_window, is_bidir, mask_m, dev_rope_pos, tid, wave, lane, o_c);
  }
  const int32_t gid = lane >> 2;
  const int32_t c0 = (lane & 3) * 2;
  const float inv0 = (sh.s_l[gid] > 0.0f) ? (1.0f / sh.s_l[gid]) : 0.0f;
  const float inv1 = (sh.s_l[gid + 8] > 0.0f) ? (1.0f / sh.s_l[gid + 8]) : 0.0f;
  __syncthreads();
  float (*sO)[128] = reinterpret_cast<float (*)[128]>(&sh);
#pragma unroll
  for (int32_t t = 0; t < 4; ++t) {
    const int32_t col0 = d_base + t * 8 + c0;
    if (gid < G) {
      sO[gid][col0] = o_c[t][0] * inv0;
      sO[gid][col0 + 1] = o_c[t][1] * inv0;
    }
    if (gid + 8 < G) {
      sO[gid + 8][col0] = o_c[t][2] * inv1;
      sO[gid + 8][col0 + 1] = o_c[t][3] * inv1;
    }
  }
#else
  f32_vec8_t o0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t o1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (prefix_len > 0) {
    muse_gqa16_attn_range_accum<true, kIsKTq8>(
        sh, kc, vc, t_start, prefix_len, tq4_row_bytes, n_kv, kvh, swa_ring_cap,
        false, m, M, q_pos, base_p, swa_window, 0, 0u, dev_rope_pos, tid, wave, lane, o0, o1);
  }
  if (tree_or_bidir) {
    muse_gqa16_attn_range_accum<true, kIsKTq8>(
        sh, kc, vc, base_p, M, tq4_row_bytes, n_kv, kvh, swa_ring_cap,
        true, m, M, q_pos, base_p, swa_window, is_bidir, mask_m, dev_rope_pos, tid, wave, lane, o0, o1);
  }
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  float inv_cache[8];
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
    inv_cache[k] = (gh < G && sh.s_l[gh] > 0.0f) ? (1.0f / sh.s_l[gh]) : 0.0f;
  }
  __syncthreads();
  float (*sO)[128] = reinterpret_cast<float (*)[128]>(&sh);
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
    if (gh < G) {
      sO[gh][d_base + l16] = o0[k] * inv_cache[k];
      sO[gh][d_base + 16 + l16] = o1[k] * inv_cache[k];
    }
  }
#endif
  __syncthreads();

  float* om = out_f32 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * 128u;
  uint16_t* of = out_f16 ? (out_f16 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * 128u) : nullptr;
  uint16_t* ob = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * 128u) : nullptr;
  const uint32_t salt = tq_kv::dev_fwht_kv_salt(salt_layer, kvh);
  const int32_t d4 = lane << 2;
  for (int32_t gh = wave; gh < G; gh += 4) {
    float4 ov = *reinterpret_cast<const float4*>(&sO[gh][d4]);
    tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true, salt);
    const size_t base = static_cast<size_t>(gh) * 128u + d4;
    const float4 gv = *reinterpret_cast<const float4*>(g_ptr + base);
    const float v0 = ov.x * muse_sigmoid(gv.x);
    const float v1 = ov.y * muse_sigmoid(gv.y);
    const float v2 = ov.z * muse_sigmoid(gv.z);
    const float v3 = ov.w * muse_sigmoid(gv.w);
    om[base + 0] = v0; om[base + 1] = v1; om[base + 2] = v2; om[base + 3] = v3;
    if (of) {
      of[base + 0] = dev_f32_to_f16(v0); of[base + 1] = dev_f32_to_f16(v1);
      of[base + 2] = dev_f32_to_f16(v2); of[base + 3] = dev_f32_to_f16(v3);
    }
    if (ob) {
      ob[base + 0] = dev_f32_to_bf16_rn(v0); ob[base + 1] = dev_f32_to_bf16_rn(v1);
      ob[base + 2] = dev_f32_to_bf16_rn(v2); ob[base + 3] = dev_f32_to_bf16_rn(v3);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_tree_attn_gate_tq4(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ dev_rope_pos,
    const int32_t* __restrict__ dev_base_pos,
    const uint32_t* __restrict__ dev_ancestry_mask,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t is_bidir,
    int32_t salt_layer) {
  muse_gqa16_tree_attn_gate_tq_impl<false>(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs,
      dev_rope_pos, dev_base_pos, dev_ancestry_mask, out_f32, out_f16, out_bf16,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes, is_bidir, salt_layer);
}

extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_tree_attn_gate_tq8k(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ dev_rope_pos,
    const int32_t* __restrict__ dev_base_pos,
    const uint32_t* __restrict__ dev_ancestry_mask,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t is_bidir,
    int32_t salt_layer) {
  muse_gqa16_tree_attn_gate_tq_impl<true>(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs,
      dev_rope_pos, dev_base_pos, dev_ancestry_mask, out_f32, out_f16, out_bf16,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes, is_bidir, salt_layer);
}

// FlashDecoding Split-K Phase 1 for Tree / Bidir-Draft / Graph-Meta (FP16 KV).
// Grid: (n_kv, M, n_splits), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_flash_split_tree(
    const float* __restrict__ qkvg,
    const uint16_t* __restrict__ k_cache_single,
    const uint16_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ dev_rope_pos,
    const int32_t* __restrict__ dev_base_pos,
    const uint32_t* __restrict__ dev_ancestry_mask,
    const int32_t* __restrict__ dev_n_splits_ptr,
    float* __restrict__ o_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t n_splits,
    int32_t is_bidir) {
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  const int32_t active_splits = dev_n_splits_ptr ? (*dev_n_splits_ptr) : n_splits;
  if (kvh >= n_kv || m >= M || split_id >= n_splits || head_dim != 128) return;

  const int32_t G = n_heads / n_kv;
  const int32_t q_base = kvh * G;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if (split_id >= active_splits) {
    if (tid < G) {
      const size_t ml_idx = (static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + tid)) * n_splits + split_id;
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const bool is_batched = (slot_k_ptrs != nullptr);
  const bool batched_bidir = (is_batched && is_bidir != 0 && dev_ancestry_mask != nullptr);
  const int32_t base_p = dev_base_pos ? (*dev_base_pos) : pos0;
  const int32_t q_pos = dev_rope_pos ? dev_rope_pos[m] : (base_p + m);
  const bool tree_or_bidir = (!is_batched && (dev_ancestry_mask != nullptr || is_bidir != 0));
  const int32_t prefix_end = batched_bidir ? static_cast<int32_t>(dev_ancestry_mask[m])
                                           : (tree_or_bidir ? base_p : (q_pos + 1));
  const int32_t t_start = (swa_window > 0 && (q_pos + 1) > swa_window)
      ? min(prefix_end, max(0, q_pos + 1 - swa_window)) : 0;
  const int32_t seq_len = max(0, prefix_end - t_start);
  const int32_t chunk = (seq_len + active_splits - 1) / max(1, active_splits);
  const int32_t s_lo = split_id * chunk;
  const int32_t s_hi = min(seq_len, s_lo + chunk);
  const int32_t range_len = max(0, s_hi - s_lo);
  const bool do_tail = (split_id == 0 && tree_or_bidir);

  if (range_len <= 0 && !do_tail) {
    if (tid < G) {
      const size_t ml_idx = (static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + tid)) * n_splits + split_id;
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float* q_ptr = qkvg + static_cast<size_t>(m) * stride + static_cast<size_t>(q_base) * 128u;
  const uint16_t* kc = slot_k_ptrs ? reinterpret_cast<const uint16_t*>(slot_k_ptrs[m]) : k_cache_single;
  const uint16_t* vc = slot_v_ptrs ? reinterpret_cast<const uint16_t*>(slot_v_ptrs[m]) : v_cache_single;
  const uint32_t mask_m = dev_ancestry_mask ? dev_ancestry_mask[m] : 0u;

  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d_base = wave * 32;
  __shared__ MuseGqa16Shared sh;
  muse_gqa16_load_q_init(sh, q_ptr, G, 128, tid);

#if defined(__CUDACC__)
  float o_c[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                     {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  if (range_len > 0) {
    muse_gqa16_attn_range_accum<false>(
        sh, kc, vc, t_start + s_lo, range_len, kvdim, n_kv, kvh, swa_ring_cap,
        false, m, M, q_pos, base_p, swa_window, 0, 0u, dev_rope_pos, tid, wave, lane, o_c);
  }
  if (do_tail) {
    muse_gqa16_attn_range_accum<false>(
        sh, kc, vc, base_p, M, kvdim, n_kv, kvh, swa_ring_cap,
        true, m, M, q_pos, base_p, swa_window, is_bidir, mask_m, dev_rope_pos, tid, wave, lane, o_c);
  }
  const int32_t gid = lane >> 2;
  const int32_t c0 = (lane & 3) * 2;
#pragma unroll
  for (int32_t t = 0; t < 4; ++t) {
    const int32_t col0 = d_base + t * 8 + c0;
    if (gid < G) {
      const size_t o_base =
          ((static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + gid)) * n_splits + split_id) * 128u;
      o_part[o_base + col0] = o_c[t][0];
      o_part[o_base + col0 + 1] = o_c[t][1];
    }
    if (gid + 8 < G) {
      const size_t o_base =
          ((static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + gid + 8)) * n_splits + split_id) * 128u;
      o_part[o_base + col0] = o_c[t][2];
      o_part[o_base + col0 + 1] = o_c[t][3];
    }
  }
#else
  f32_vec8_t o0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t o1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (range_len > 0) {
    muse_gqa16_attn_range_accum<false>(
        sh, kc, vc, t_start + s_lo, range_len, kvdim, n_kv, kvh, swa_ring_cap,
        false, m, M, q_pos, base_p, swa_window, 0, 0u, dev_rope_pos, tid, wave, lane, o0, o1);
  }
  if (do_tail) {
    muse_gqa16_attn_range_accum<false>(
        sh, kc, vc, base_p, M, kvdim, n_kv, kvh, swa_ring_cap,
        true, m, M, q_pos, base_p, swa_window, is_bidir, mask_m, dev_rope_pos, tid, wave, lane, o0, o1);
  }
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
    if (gh < G) {
      const size_t o_base =
          ((static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + gh)) * n_splits + split_id) * 128u;
      o_part[o_base + d_base + l16] = o0[k];
      o_part[o_base + d_base + 16 + l16] = o1[k];
    }
  }
#endif
  if (tid < G) {
    const size_t ml_idx = (static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + tid)) * n_splits + split_id;
    m_part[ml_idx] = sh.s_m[tid];
    l_part[ml_idx] = sh.s_l[tid];
  }
}

// FlashDecoding Split-K Phase 1 for Tree / Bidir-Draft / Graph-Meta (TQ4 KV).
// Grid: (n_kv, M, n_splits), Block: 128.
template <bool kIsKTq8>
__device__ __forceinline__ void muse_gqa16_flash_split_tree_tq_impl(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ dev_rope_pos,
    const int32_t* __restrict__ dev_base_pos,
    const uint32_t* __restrict__ dev_ancestry_mask,
    const int32_t* __restrict__ dev_n_splits_ptr,
    float* __restrict__ o_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t n_splits,
    int32_t is_bidir) noexcept {
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  const int32_t active_splits = dev_n_splits_ptr ? (*dev_n_splits_ptr) : n_splits;
  if (kvh >= n_kv || m >= M || split_id >= n_splits || head_dim != 128) return;

  const int32_t G = n_heads / n_kv;
  const int32_t q_base = kvh * G;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if (split_id >= active_splits) {
    if (tid < G) {
      const size_t ml_idx = (static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + tid)) * n_splits + split_id;
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const bool is_batched = (slot_k_ptrs != nullptr);
  const bool batched_bidir = (is_batched && is_bidir != 0 && dev_ancestry_mask != nullptr);
  const int32_t base_p = dev_base_pos ? (*dev_base_pos) : pos0;
  const int32_t q_pos = dev_rope_pos ? dev_rope_pos[m] : (base_p + m);
  const bool tree_or_bidir = (!is_batched && (dev_ancestry_mask != nullptr || is_bidir != 0));
  const int32_t prefix_end = batched_bidir ? static_cast<int32_t>(dev_ancestry_mask[m])
                                           : (tree_or_bidir ? base_p : (q_pos + 1));
  const int32_t t_start = (swa_window > 0 && (q_pos + 1) > swa_window)
      ? min(prefix_end, max(0, q_pos + 1 - swa_window)) : 0;
  const int32_t seq_len = max(0, prefix_end - t_start);
  const int32_t chunk = (seq_len + active_splits - 1) / max(1, active_splits);
  const int32_t s_lo = split_id * chunk;
  const int32_t s_hi = min(seq_len, s_lo + chunk);
  const int32_t range_len = max(0, s_hi - s_lo);
  const bool do_tail = (split_id == 0 && tree_or_bidir);

  if (range_len <= 0 && !do_tail) {
    if (tid < G) {
      const size_t ml_idx = (static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + tid)) * n_splits + split_id;
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float* q_ptr = qkvg + static_cast<size_t>(m) * stride + static_cast<size_t>(q_base) * 128u;
  const uint8_t* kc = slot_k_ptrs ? reinterpret_cast<const uint8_t*>(slot_k_ptrs[m]) : k_cache_single;
  const uint8_t* vc = slot_v_ptrs ? reinterpret_cast<const uint8_t*>(slot_v_ptrs[m]) : v_cache_single;
  const uint32_t mask_m = dev_ancestry_mask ? dev_ancestry_mask[m] : 0u;

  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t d_base = wave * 32;
  __shared__ MuseGqa16Shared sh;
  muse_gqa16_load_q_init(sh, q_ptr, G, 128, tid);

#if defined(__CUDACC__)
  float o_c[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                     {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  if (range_len > 0) {
    muse_gqa16_attn_range_accum<true, kIsKTq8>(
        sh, kc, vc, t_start + s_lo, range_len, tq4_row_bytes, n_kv, kvh, swa_ring_cap,
        false, m, M, q_pos, base_p, swa_window, 0, 0u, dev_rope_pos, tid, wave, lane, o_c);
  }
  if (do_tail) {
    muse_gqa16_attn_range_accum<true, kIsKTq8>(
        sh, kc, vc, base_p, M, tq4_row_bytes, n_kv, kvh, swa_ring_cap,
        true, m, M, q_pos, base_p, swa_window, is_bidir, mask_m, dev_rope_pos, tid, wave, lane, o_c);
  }
  const int32_t gid = lane >> 2;
  const int32_t c0 = (lane & 3) * 2;
#pragma unroll
  for (int32_t t = 0; t < 4; ++t) {
    const int32_t col0 = d_base + t * 8 + c0;
    if (gid < G) {
      const size_t o_base =
          ((static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + gid)) * n_splits + split_id) * 128u;
      o_part[o_base + col0] = o_c[t][0];
      o_part[o_base + col0 + 1] = o_c[t][1];
    }
    if (gid + 8 < G) {
      const size_t o_base =
          ((static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + gid + 8)) * n_splits + split_id) * 128u;
      o_part[o_base + col0] = o_c[t][2];
      o_part[o_base + col0 + 1] = o_c[t][3];
    }
  }
#else
  f32_vec8_t o0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t o1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (range_len > 0) {
    muse_gqa16_attn_range_accum<true, kIsKTq8>(
        sh, kc, vc, t_start + s_lo, range_len, tq4_row_bytes, n_kv, kvh, swa_ring_cap,
        false, m, M, q_pos, base_p, swa_window, 0, 0u, dev_rope_pos, tid, wave, lane, o0, o1);
  }
  if (do_tail) {
    muse_gqa16_attn_range_accum<true, kIsKTq8>(
        sh, kc, vc, base_p, M, tq4_row_bytes, n_kv, kvh, swa_ring_cap,
        true, m, M, q_pos, base_p, swa_window, is_bidir, mask_m, dev_rope_pos, tid, wave, lane, o0, o1);
  }
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
    if (gh < G) {
      const size_t o_base =
          ((static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + gh)) * n_splits + split_id) * 128u;
      o_part[o_base + d_base + l16] = o0[k];
      o_part[o_base + d_base + 16 + l16] = o1[k];
    }
  }
#endif
  if (tid < G) {
    const size_t ml_idx = (static_cast<size_t>(m) * n_heads + static_cast<size_t>(q_base + tid)) * n_splits + split_id;
    m_part[ml_idx] = sh.s_m[tid];
    l_part[ml_idx] = sh.s_l[tid];
  }
}

extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_flash_split_tree_tq4(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ dev_rope_pos,
    const int32_t* __restrict__ dev_base_pos,
    const uint32_t* __restrict__ dev_ancestry_mask,
    const int32_t* __restrict__ dev_n_splits_ptr,
    float* __restrict__ o_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t n_splits,
    int32_t is_bidir) {
  muse_gqa16_flash_split_tree_tq_impl<false>(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs,
      dev_rope_pos, dev_base_pos, dev_ancestry_mask, dev_n_splits_ptr,
      o_part, m_part, l_part, pos0, M, n_heads, n_kv, head_dim,
      swa_window, swa_ring_cap, tq4_row_bytes, n_splits, is_bidir);
}

extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_flash_split_tree_tq8k(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ dev_rope_pos,
    const int32_t* __restrict__ dev_base_pos,
    const uint32_t* __restrict__ dev_ancestry_mask,
    const int32_t* __restrict__ dev_n_splits_ptr,
    float* __restrict__ o_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t n_splits,
    int32_t is_bidir) {
  muse_gqa16_flash_split_tree_tq_impl<true>(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs,
      dev_rope_pos, dev_base_pos, dev_ancestry_mask, dev_n_splits_ptr,
      o_part, m_part, l_part, pos0, M, n_heads, n_kv, head_dim,
      swa_window, swa_ring_cap, tq4_row_bytes, n_splits, is_bidir);
}

// FlashDecoding Split-K Phase 2 with graph-meta dev_n_splits_ptr override.
// Note: o_part/m_part/l_part strides use max `n_splits_stride`, while reduction loops over `active_splits`.
// Grid: (n_heads, M, 1), Block: 128.
// kQ8: the gated output is also packed for the 8-bit o_proj, exactly as k_muse_quant_x_q8_1 packs it (a wave is a block).
template <bool kQ8>
__device__ __forceinline__ void muse_flash_reduce_gate_body(
    const float* __restrict__ qkvg,
    const float* __restrict__ o_part,
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    const int32_t* __restrict__ dev_n_splits_ptr,  // nullable
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t n_splits_stride,
    int32_t is_tq4,
    int32_t salt_layer,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd) {
  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (qh >= n_heads || m >= M || d >= head_dim) return;

  const int32_t active_splits = min(n_splits_stride, dev_n_splits_ptr ? (*dev_n_splits_ptr) : n_splits_stride);
  __shared__ float s_m[64];
  __shared__ float s_l[64];
  __shared__ float s_w[64];
  __shared__ float s_o[128];
  __shared__ float s_inv_l;

  const size_t ml_base = (static_cast<size_t>(m) * n_heads + static_cast<size_t>(qh)) * n_splits_stride;
  if (d < active_splits) {
    s_m[d] = m_part[ml_base + d];
    s_l[d] = l_part[ml_base + d];
  }
  __syncthreads();

  if (d == 0) {
    float m_tot = -1e30f;
    for (int32_t s = 0; s < active_splits; ++s) {
      if (s_l[s] > 0.0f) m_tot = fmaxf(m_tot, s_m[s]);
    }
    float l_tot = 0.0f;
    for (int32_t s = 0; s < active_splits; ++s) {
      if (s_l[s] > 0.0f) {
        const float w = __expf(s_m[s] - m_tot);
        s_w[s] = w;
        l_tot = fmaf(w, s_l[s], l_tot);
      } else {
        s_w[s] = 0.0f;
      }
    }
    s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  }
  __syncthreads();

  float o_acc = 0.0f;
  const size_t o_base = ml_base * static_cast<size_t>(head_dim) + static_cast<size_t>(d);
  for (int32_t s = 0; s < active_splits; ++s) {
    const float w = s_w[s];
    if (w > 0.0f) {
      o_acc = fmaf(w, o_part[o_base + static_cast<size_t>(s) * head_dim], o_acc);
    }
  }

  float o_val = o_acc * s_inv_l;
  if (is_tq4 != 0 && head_dim == 128) {
    s_o[d] = o_val;
    __syncthreads();
    if (d < 32) {
      float4 ov = *reinterpret_cast<const float4*>(&s_o[d * 4]);
      tq_kv::dev_fwht128_wave32_contig(ov, d, /*inverse=*/true,
                                       tq_kv::dev_fwht_kv_salt(salt_layer, qh / (n_heads / n_kv)));
      *reinterpret_cast<float4*>(&s_o[d * 4]) = ov;
    }
    __syncthreads();
    o_val = s_o[d];
  }

  const int32_t qdim = n_heads * head_dim;
  const int32_t kvdim = n_kv * head_dim;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float g = qkvg[static_cast<size_t>(m) * stride + qdim + static_cast<size_t>(qh) * head_dim + d];
  const float v = o_val * muse_sigmoid(g);
  const size_t out_idx = static_cast<size_t>(m) * qdim + static_cast<size_t>(qh) * head_dim + d;
  out_f32[out_idx] = v;
  if (out_f16) out_f16[out_idx] = dev_f32_to_f16(v);
  if (out_bf16) out_bf16[out_idx] = dev_f32_to_bf16_rn(v);
  if constexpr (kQ8) {
    const size_t blk = out_idx >> 5;
    muse_quant_q8_block32(v, d & 31, out_qs + (blk << 5), out_qd + blk);
  }
}

extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_flash_reduce_gate_meta(
    const float* __restrict__ qkvg,
    const float* __restrict__ o_part,
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    const int32_t* __restrict__ dev_n_splits_ptr,  // nullable
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t n_splits_stride,
    int32_t is_tq4,
    int32_t salt_layer) {
  muse_flash_reduce_gate_body<false>(qkvg, o_part, m_part, l_part, dev_n_splits_ptr, out_f32, out_f16, out_bf16,
                                     M, n_heads, n_kv, head_dim, n_splits_stride, is_tq4, salt_layer, nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_flash_reduce_gate_meta_q8(
    const float* __restrict__ qkvg,
    const float* __restrict__ o_part,
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    const int32_t* __restrict__ dev_n_splits_ptr,  // nullable
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t n_splits_stride,
    int32_t is_tq4,
    int32_t salt_layer) {
  muse_flash_reduce_gate_body<true>(qkvg, o_part, m_part, l_part, dev_n_splits_ptr, out_f32, out_f16, out_bf16,
                                     M, n_heads, n_kv, head_dim, n_splits_stride, is_tq4, salt_layer, out_qs, out_qd);
}

// ---------------------------------------------------------------------------
// 16e. WAR-Safe GPU KV Tree Path Compaction (FP16 & TQ4).
// Stages all `keep <= 32` accepted KV vectors into LDS + __syncthreads() BEFORE
// writing [base_pos .. base_pos + keep - 1] (mod ring_cap when ring_cap > 0).
// Supports multi-layer single-launch (layer_k_ptrs != null, Grid=(n_kv, n_layers, 1))
// OR single-layer unit-test mode (layer_k_ptrs == null, Grid=(n_kv, 1, 1)).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_muse_kv_tree_compact(
    uint16_t* __restrict__ k_cache_single,          // nullable when layer_k_ptrs != null
    uint16_t* __restrict__ v_cache_single,          // nullable when layer_v_ptrs != null
    const uint64_t* __restrict__ layer_k_ptrs,      // nullable [n_layers]
    const uint64_t* __restrict__ layer_v_ptrs,      // nullable [n_layers]
    const int32_t* __restrict__ layer_ring_caps,    // nullable [n_layers]
    const int32_t* __restrict__ accepted_path,      // [keep] node indices in [0..n_nodes-1]
    const int32_t* __restrict__ dev_base_pos,       // nullable
    const int32_t* __restrict__ dev_keep,           // nullable
    int32_t base_pos,
    int32_t keep,
    int32_t n_layers,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_ring_cap) {
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t layer = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (kvh >= n_kv || layer >= n_layers || d >= head_dim || head_dim > 128) return;

  const int32_t bp = dev_base_pos ? (*dev_base_pos) : base_pos;
  const int32_t kp = min(32, dev_keep ? (*dev_keep) : keep);
  if (kp <= 0) return;

  const int32_t ring_cap = layer_ring_caps ? layer_ring_caps[layer] : swa_ring_cap;
  uint16_t* kc = layer_k_ptrs ? reinterpret_cast<uint16_t*>(layer_k_ptrs[layer]) : k_cache_single;
  uint16_t* vc = layer_v_ptrs ? reinterpret_cast<uint16_t*>(layer_v_ptrs[layer]) : v_cache_single;
  const int32_t kvdim = n_kv * head_dim;
  const size_t kh_off = static_cast<size_t>(kvh) * head_dim + d;

  __shared__ uint16_t sK[32][128];
  __shared__ uint16_t sV[32][128];
  for (int32_t i = 0; i < kp; ++i) {
    const int32_t src_pos = bp + accepted_path[i];
    const int32_t src_slot = (ring_cap > 0) ? (src_pos % ring_cap) : src_pos;
    sK[i][d] = kc[static_cast<size_t>(src_slot) * kvdim + kh_off];
    sV[i][d] = vc[static_cast<size_t>(src_slot) * kvdim + kh_off];
  }
  __syncthreads();

  for (int32_t i = 0; i < kp; ++i) {
    const int32_t dst_pos = bp + i;
    const int32_t dst_slot = (ring_cap > 0) ? (dst_pos % ring_cap) : dst_pos;
    kc[static_cast<size_t>(dst_slot) * kvdim + kh_off] = sK[i][d];
    vc[static_cast<size_t>(dst_slot) * kvdim + kh_off] = sV[i][d];
  }
}

extern "C" __global__ void __launch_bounds__(64) k_muse_kv_tree_compact_tq4(
    uint8_t* __restrict__ k_cache_single,
    uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ layer_k_ptrs,
    const uint64_t* __restrict__ layer_v_ptrs,
    const int32_t* __restrict__ layer_ring_caps,
    const int32_t* __restrict__ accepted_path,
    const int32_t* __restrict__ dev_base_pos,
    const int32_t* __restrict__ dev_keep,
    int32_t base_pos,
    int32_t keep,
    int32_t n_layers,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes) {
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t layer = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (kvh >= n_kv || layer >= n_layers || head_dim != 128) return;

  const int32_t bp = dev_base_pos ? (*dev_base_pos) : base_pos;
  const int32_t kp = min(32, dev_keep ? (*dev_keep) : keep);
  if (kp <= 0) return;

  const int32_t ring_cap = layer_ring_caps ? layer_ring_caps[layer] : swa_ring_cap;
  uint8_t* kc = layer_k_ptrs ? reinterpret_cast<uint8_t*>(layer_k_ptrs[layer]) : k_cache_single;
  uint8_t* vc = layer_v_ptrs ? reinterpret_cast<uint8_t*>(layer_v_ptrs[layer]) : v_cache_single;
  const size_t pay_off = static_cast<size_t>(kvh) * 64u;
  const size_t sc_off = static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u;

  __shared__ uint16_t sK_pay[32][32];
  __shared__ uint16_t sV_pay[32][32];
  __shared__ uint16_t sK_sc[32];
  __shared__ uint16_t sV_sc[32];

  for (int32_t i = 0; i < kp; ++i) {
    const int32_t src_pos = bp + accepted_path[i];
    const int32_t src_slot = (ring_cap > 0) ? (src_pos % ring_cap) : src_pos;
    const size_t row_off = static_cast<size_t>(src_slot) * static_cast<size_t>(tq4_row_bytes);
    if (tid < 32) {
      sK_pay[i][tid] = reinterpret_cast<const uint16_t*>(kc + row_off + pay_off)[tid];
      sV_pay[i][tid] = reinterpret_cast<const uint16_t*>(vc + row_off + pay_off)[tid];
    } else if (tid == 32) {
      sK_sc[i] = *reinterpret_cast<const uint16_t*>(kc + row_off + sc_off);
      sV_sc[i] = *reinterpret_cast<const uint16_t*>(vc + row_off + sc_off);
    }
  }
  __syncthreads();

  for (int32_t i = 0; i < kp; ++i) {
    const int32_t dst_pos = bp + i;
    const int32_t dst_slot = (ring_cap > 0) ? (dst_pos % ring_cap) : dst_pos;
    const size_t row_off = static_cast<size_t>(dst_slot) * static_cast<size_t>(tq4_row_bytes);
    if (tid < 32) {
      reinterpret_cast<uint16_t*>(kc + row_off + pay_off)[tid] = sK_pay[i][tid];
      reinterpret_cast<uint16_t*>(vc + row_off + pay_off)[tid] = sV_pay[i][tid];
    } else if (tid == 32) {
      *reinterpret_cast<uint16_t*>(kc + row_off + sc_off) = sK_sc[i];
      *reinterpret_cast<uint16_t*>(vc + row_off + sc_off) = sV_sc[i];
    }
  }
}

template <int32_t kMaxKeep>
__device__ __forceinline__ void muse_kv_tree_compact_tq8k_impl(
    uint8_t* __restrict__ k_cache_single,
    uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ layer_k_ptrs,
    const uint64_t* __restrict__ layer_v_ptrs,
    const int32_t* __restrict__ layer_ring_caps,
    const int32_t* __restrict__ accepted_path,
    const int32_t* __restrict__ dev_base_pos,
    const int32_t* __restrict__ dev_keep,
    int32_t base_pos,
    int32_t keep,
    int32_t n_layers,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes) noexcept {
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t layer = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (kvh >= n_kv || layer >= n_layers || head_dim != 128) return;
  const int32_t bp = dev_base_pos ? (*dev_base_pos) : base_pos;
  const int32_t kp = min(kMaxKeep, dev_keep ? (*dev_keep) : keep);
  if (kp <= 0) return;
  const int32_t ring_cap = layer_ring_caps ? layer_ring_caps[layer] : swa_ring_cap;
  uint8_t* kc = layer_k_ptrs ? reinterpret_cast<uint8_t*>(layer_k_ptrs[layer]) : k_cache_single;
  uint8_t* vc = layer_v_ptrs ? reinterpret_cast<uint8_t*>(layer_v_ptrs[layer]) : v_cache_single;
  const int32_t k_rb = muse_tq8_row_bytes(n_kv);
  const size_t k_pay_off = static_cast<size_t>(kvh) * 128u;
  const size_t k_sc_off = static_cast<size_t>(n_kv) * 128u + static_cast<size_t>(kvh) * 2u;
  const size_t v_pay_off = static_cast<size_t>(kvh) * 64u;
  const size_t v_sc_off = static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u;
  __shared__ uint16_t sK_pay[kMaxKeep][64];
  __shared__ uint16_t sV_pay[kMaxKeep][32];
  __shared__ uint16_t sK_sc[kMaxKeep];
  __shared__ uint16_t sV_sc[kMaxKeep];
  for (int32_t i = 0; i < kp; ++i) {
    const int32_t src_pos = bp + accepted_path[i];
    const int32_t src_slot = (ring_cap > 0) ? (src_pos % ring_cap) : src_pos;
    const size_t k_off = static_cast<size_t>(src_slot) * static_cast<size_t>(k_rb);
    const size_t v_off = static_cast<size_t>(src_slot) * static_cast<size_t>(tq4_row_bytes);
    if (tid < 64) {
      sK_pay[i][tid] = reinterpret_cast<const uint16_t*>(kc + k_off + k_pay_off)[tid];
    }
    if (tid < 32) {
      sV_pay[i][tid] = reinterpret_cast<const uint16_t*>(vc + v_off + v_pay_off)[tid];
    } else if (tid == 32) {
      sK_sc[i] = *reinterpret_cast<const uint16_t*>(kc + k_off + k_sc_off);
      sV_sc[i] = *reinterpret_cast<const uint16_t*>(vc + v_off + v_sc_off);
    }
  }
  __syncthreads();
  for (int32_t i = 0; i < kp; ++i) {
    const int32_t dst_pos = bp + i;
    const int32_t dst_slot = (ring_cap > 0) ? (dst_pos % ring_cap) : dst_pos;
    const size_t k_off = static_cast<size_t>(dst_slot) * static_cast<size_t>(k_rb);
    const size_t v_off = static_cast<size_t>(dst_slot) * static_cast<size_t>(tq4_row_bytes);
    if (tid < 64) {
      reinterpret_cast<uint16_t*>(kc + k_off + k_pay_off)[tid] = sK_pay[i][tid];
    }
    if (tid < 32) {
      reinterpret_cast<uint16_t*>(vc + v_off + v_pay_off)[tid] = sV_pay[i][tid];
    } else if (tid == 32) {
      *reinterpret_cast<uint16_t*>(kc + k_off + k_sc_off) = sK_sc[i];
      *reinterpret_cast<uint16_t*>(vc + v_off + v_sc_off) = sV_sc[i];
    }
  }
}

extern "C" __global__ void __launch_bounds__(64) k_muse_kv_tree_compact_tq8k(
    uint8_t* __restrict__ k_cache_single,
    uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ layer_k_ptrs,
    const uint64_t* __restrict__ layer_v_ptrs,
    const int32_t* __restrict__ layer_ring_caps,
    const int32_t* __restrict__ accepted_path,
    const int32_t* __restrict__ dev_base_pos,
    const int32_t* __restrict__ dev_keep,
    int32_t base_pos,
    int32_t keep,
    int32_t n_layers,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes) {
  muse_kv_tree_compact_tq8k_impl<32>(
      k_cache_single, v_cache_single, layer_k_ptrs, layer_v_ptrs, layer_ring_caps,
      accepted_path, dev_base_pos, dev_keep, base_pos, keep, n_layers, n_kv, head_dim,
      swa_ring_cap, tq4_row_bytes);
}

// ---------------------------------------------------------------------------
// 20. Zero-Scale Split Bit-Plane 2-Bit lm_head Shortlist Kernels (AQL + CUDA).
// ---------------------------------------------------------------------------

static constexpr float kMuseLm1bOptScale = 0.7978845608f;

__device__ __forceinline__ uint32_t muse_ld_cs_u32(const uint32_t* ptr) noexcept {
#if defined(__CUDA_ARCH__)
  uint32_t v;
  asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
  return v;
#else
  return *ptr;
#endif
}

__device__ __forceinline__ uint32_t muse_lm2b_pair_fp16x2(uint32_t li) noexcept {
  // Exact Lloyd-Max levels in IEEE-754 FP16: 0.4528 ~= 0x373E, 1.5104 ~= 0x3E0A.
  const uint32_t m0 = (li & 4u) ? 0x3E0Au : 0x373Eu;
  const uint32_t m1 = (li & 8u) ? 0x3E0Au : 0x373Eu;
  const uint32_t s0 = (li & 1u) ? 0u : 0x8000u;
  const uint32_t s1 = (li & 2u) ? 0u : 0x8000u;
  return (m0 | s0) | ((m1 | s1) << 16u);
}

// Vectorized float32 fill for sentinel initialization outside shortlisted rows.
// Grid: ((count + 1023) / 1024, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_fill_f32(
    float* __restrict__ dst,
    int32_t count,
    float value) {
  const int32_t idx4 = (static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x)) * 4;
  if (idx4 >= count) return;
  if (idx4 + 3 < count && (reinterpret_cast<uintptr_t>(dst + idx4) & 15u) == 0u) {
    *reinterpret_cast<float4*>(dst + idx4) = make_float4(value, value, value, value);
  } else {
    for (int32_t i = idx4; i < count && i < idx4 + 4; ++i) dst[i] = value;
  }
}

// M == 1 Pass 1: bank-conflict-free 4-bit nibble LUT in shared memory (16 KiB: [8][16][32]).
// Grid: ((V + 255) / 256, 1, 1), Block: 256 (8 waves x 32 rows/wave = 256 rows/WG).
extern "C" __global__ void __launch_bounds__(256) k_muse_lm_head_1b_score(
    const uint32_t* __restrict__ plane0,
    const uint16_t* __restrict__ row_scale,
    int32_t words_per_row,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ out_scores,
    int32_t V) {
  const int32_t wg_r = static_cast<int32_t>(blockIdx.x) * 256;
  if (wg_r >= V) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t w_r0 = wg_r + wave * 32;
  const int32_t nblk = words_per_row;
  const size_t wpr = static_cast<size_t>(nblk);

  __shared__ float s_lut[8][16][32];
  float acc[32];
#pragma unroll
  for (int32_t r = 0; r < 32; ++r) acc[r] = 0.0f;

  const int32_t k_nib = wave;
  for (int32_t k0 = 0; k0 < nblk; k0 += 32) {
    const int32_t b = k0 + lane;
    const int32_t x_base = (b << 5) + (k_nib << 2);
    const float x0 = (b < nblk) ? dev_f16_to_f32(x_f16[x_base + 0]) : 0.0f;
    const float x1 = (b < nblk) ? dev_f16_to_f32(x_f16[x_base + 1]) : 0.0f;
    const float x2 = (b < nblk) ? dev_f16_to_f32(x_f16[x_base + 2]) : 0.0f;
    const float x3 = (b < nblk) ? dev_f16_to_f32(x_f16[x_base + 3]) : 0.0f;
    const float a00 = -x0 - x1, a01 =  x0 - x1, a10 = -x0 + x1, a11 =  x0 + x1;
    const float b00 = -x2 - x3, b01 =  x2 - x3, b10 = -x2 + x3, b11 =  x2 + x3;
    s_lut[k_nib][ 0][lane] = a00 + b00; s_lut[k_nib][ 1][lane] = a01 + b00;
    s_lut[k_nib][ 2][lane] = a10 + b00; s_lut[k_nib][ 3][lane] = a11 + b00;
    s_lut[k_nib][ 4][lane] = a00 + b01; s_lut[k_nib][ 5][lane] = a01 + b01;
    s_lut[k_nib][ 6][lane] = a10 + b01; s_lut[k_nib][ 7][lane] = a11 + b01;
    s_lut[k_nib][ 8][lane] = a00 + b10; s_lut[k_nib][ 9][lane] = a01 + b10;
    s_lut[k_nib][10][lane] = a10 + b10; s_lut[k_nib][11][lane] = a11 + b10;
    s_lut[k_nib][12][lane] = a00 + b11; s_lut[k_nib][13][lane] = a01 + b11;
    s_lut[k_nib][14][lane] = a10 + b11; s_lut[k_nib][15][lane] = a11 + b11;
    __syncthreads();

    if (b < nblk && w_r0 < V) {
      const uint32_t* p = plane0 + static_cast<size_t>(w_r0) * wpr + b;
      const int32_t n_valid = min(32, V - w_r0);
      if (n_valid == 32) {
#pragma unroll
        for (int32_t r = 0; r < 32; ++r) {
          const uint32_t w = muse_ld_cs_u32(p + static_cast<size_t>(r) * wpr);
          acc[r] += s_lut[0][w & 15u][lane] + s_lut[1][(w >> 4u) & 15u][lane]
                  + s_lut[2][(w >> 8u) & 15u][lane] + s_lut[3][(w >> 12u) & 15u][lane]
                  + s_lut[4][(w >> 16u) & 15u][lane] + s_lut[5][(w >> 20u) & 15u][lane]
                  + s_lut[6][(w >> 24u) & 15u][lane] + s_lut[7][(w >> 28u) & 15u][lane];
        }
      } else {
#pragma unroll
        for (int32_t r = 0; r < 32; ++r) {
          if (r < n_valid) {
            const uint32_t w = muse_ld_cs_u32(p + static_cast<size_t>(r) * wpr);
            acc[r] += s_lut[0][w & 15u][lane] + s_lut[1][(w >> 4u) & 15u][lane]
                    + s_lut[2][(w >> 8u) & 15u][lane] + s_lut[3][(w >> 12u) & 15u][lane]
                    + s_lut[4][(w >> 16u) & 15u][lane] + s_lut[5][(w >> 20u) & 15u][lane]
                    + s_lut[6][(w >> 24u) & 15u][lane] + s_lut[7][(w >> 28u) & 15u][lane];
          }
        }
      }
    }
    __syncthreads();
  }
  const int32_t n_valid = min(32, max(0, V - w_r0));
#pragma unroll
  for (int32_t r = 0; r < 32; ++r) {
    if (r < n_valid) {
      const float v = muse_wave_sum(acc[r]);
      if (lane == 0) {
        const int32_t gr = w_r0 + r;
        out_scores[gr] = v * dev_f16_to_f32(row_scale[gr]) * kMuseLm1bOptScale;
      }
    }
  }
}

// M == 1 Pass 2: refine K1 candidate rows using exact FP16 Lloyd-Max 2-bit levels.
// Grid: ((count + 3) / 4, 1, 1), Block: 128 (4 waves x 1 row/wave).
extern "C" __global__ void __launch_bounds__(128) k_muse_lm_head_2b_score_gather(
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const uint16_t* __restrict__ row_scale,
    int32_t words_per_row,
    const int32_t* __restrict__ in_ids,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ out_scores,
    int32_t count) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (idx >= count) return;
  const int32_t r = in_ids[idx];
  const int32_t nblk = words_per_row;
  const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(nblk);
  const uint32_t* p0 = plane0 + row_off;
  const uint32_t* p1 = plane1 + row_off;

  float acc = 0.0f;
#pragma unroll 1
  for (int32_t b = lane; b < nblk; b += 32) {
    const uint32_t sw = muse_ld_cs_u32(&p0[b]);
    const uint32_t mw = muse_ld_cs_u32(&p1[b]);
    const int32_t xb = b << 5;
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      const uint32_t li = ((sw >> (j * 2)) & 3u) | (((mw >> (j * 2)) & 3u) << 2u);
      const uint32_t w2 = muse_lm2b_pair_fp16x2(li);
      const float w0 = dev_f16_to_f32(static_cast<uint16_t>(w2 & 0xFFFFu));
      const float w1 = dev_f16_to_f32(static_cast<uint16_t>(w2 >> 16u));
      acc = fmaf(w0, dev_f16_to_f32(x_f16[xb + j * 2 + 0]), acc);
      acc = fmaf(w1, dev_f16_to_f32(x_f16[xb + j * 2 + 1]), acc);
    }
  }
  acc = muse_wave_sum(acc);
  if (lane == 0) {
    out_scores[idx] = acc * dev_f16_to_f32(row_scale[r]);
  }
}

// 64B-coalesced K_TILE=512 (16 words/row) hardware Tensor Core / WMMA16 2-bit Lloyd-Max GEMM.
#if defined(__CUDACC__)
template <bool kSupportM64>
__device__ __forceinline__ void muse_lm_head_2b_score_batch_cuda_body(
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const uint16_t* __restrict__ row_scale,
    int32_t words_per_row,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ out_scores,
    int32_t M,
    int32_t V) noexcept {
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 64;
  if (wg_n >= V || M <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t nblk = words_per_row;
  const int32_t K = nblk << 5;
  const int32_t wr = tid >> 1;      // 0..63
  const int32_t wb = tid & 1;       // 0..1
  const int32_t xr = tid >> 3;      // 0..15
  const int32_t xc = (tid & 7) << 3;
  const bool has_hi_m = (M > 16);
  const bool has_m2 = kSupportM64 && (M > 32);
  const bool has_m3 = kSupportM64 && (M > 48);

  // Double-buffered sP0/sP1 via 16-byte cp.async.cg (uint4 = 4 words/copy, 2 copies/thread for 64x16!)
  __shared__ alignas(16) uint32_t sP0[2][64][16];
  __shared__ alignas(16) uint32_t sP1[2][64][16];
  __shared__ alignas(16) uint16_t sX[kSupportM64 ? 64 : 32][72];
  __shared__ alignas(16) uint32_t sW[64][36];

  const int32_t pr = tid >> 2;          // 0..31 (2 passes -> 64 rows)
  const int32_t pc4 = (tid & 3) << 2;   // 0, 4, 8, 12 (4 uint32 = 16 bytes)
  const bool aligned_p = ((nblk & 3) == 0) &&
                         (((reinterpret_cast<uintptr_t>(plane0) | reinterpret_cast<uintptr_t>(plane1)) & 15u) == 0u);

  auto issue_planes = [&](int32_t buf, int32_t b_tile) __attribute__((always_inline)) {
    const int32_t bc = b_tile + pc4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (aligned_p && bc + 4 <= nblk) {
#pragma unroll
      for (int32_t pass = 0; pass < 2; ++pass) {
        const int32_t r_loc = pr + pass * 32;
        const int32_t gn = wg_n + r_loc;
        const int32_t sz = (gn < V) ? 16 : 0;
        const size_t off = (gn < V) ? (static_cast<size_t>(gn) * nblk + bc) : 0u;
        muse_cuda_cp_async_16b(&sP0[buf][r_loc][pc4], &plane0[off], sz);
        muse_cuda_cp_async_16b(&sP1[buf][r_loc][pc4], &plane1[off], sz);
      }
      muse_cuda_cp_async_commit();
      return;
    }
#endif
    const int32_t lr8 = tid >> 4;
    const int32_t lc16 = tid & 15;
    const int32_t bc1 = b_tile + lc16;
#pragma unroll
    for (int32_t p = 0; p < 8; ++p) {
      const int32_t r_loc = p * 8 + lr8;
      const int32_t gn = wg_n + r_loc;
      if (bc1 < nblk && gn < V) {
        const size_t off = static_cast<size_t>(gn) * nblk + bc1;
        sP0[buf][r_loc][lc16] = muse_ld_cs_u32(&plane0[off]);
        sP1[buf][r_loc][lc16] = muse_ld_cs_u32(&plane1[off]);
      } else {
        sP0[buf][r_loc][lc16] = 0u;
        sP1[buf][r_loc][lc16] = 0u;
      }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    muse_cuda_cp_async_commit();
#endif
  };

  float acc_lo[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float acc_hi[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float acc_m2[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  float acc_m3[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  const int32_t n_tiles = (nblk + 15) >> 4;
  if (n_tiles > 0) issue_planes(0, 0);

  for (int32_t ti = 0; ti < n_tiles; ++ti) {
    const int32_t b_tile = ti << 4;
    const int32_t cur = ti & 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    muse_cuda_cp_async_wait<0>();
#endif
    __syncthreads();
    if (ti + 1 < n_tiles) issue_planes(cur ^ 1, b_tile + 16);

    const int32_t sub_lim = min(16, nblk - b_tile);
    for (int32_t sub = 0; sub < sub_lim; sub += 2) {
      const int32_t k0 = (b_tile + sub) << 5;
      const int32_t bi = sub + wb;
      *reinterpret_cast<uint4*>(&sX[xr][xc]) = (xr < M && k0 + xc < K)
          ? *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(xr) * K + k0 + xc)
          : make_uint4(0u, 0u, 0u, 0u);
      if (has_hi_m) {
        const int32_t xr_hi = xr + 16;
        *reinterpret_cast<uint4*>(&sX[xr_hi][xc]) = (xr_hi < M && k0 + xc < K)
            ? *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(xr_hi) * K + k0 + xc)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      if constexpr (kSupportM64) {
        if (has_m2) {
          const int32_t xr_2 = xr + 32;
          *reinterpret_cast<uint4*>(&sX[xr_2][xc]) = (xr_2 < M && k0 + xc < K)
              ? *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(xr_2) * K + k0 + xc)
              : make_uint4(0u, 0u, 0u, 0u);
        }
        if (has_m3) {
          const int32_t xr_3 = xr + 48;
          *reinterpret_cast<uint4*>(&sX[xr_3][xc]) = (xr_3 < M && k0 + xc < K)
              ? *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(xr_3) * K + k0 + xc)
              : make_uint4(0u, 0u, 0u, 0u);
        }
      }
      uint32_t* sw_dst = &sW[wr][wb * 16];
      if (bi < sub_lim) {
        const uint32_t sw = sP0[cur][wr][bi];
        const uint32_t mw = sP1[cur][wr][bi];
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          const uint32_t li = ((sw >> (j * 2)) & 3u) | (((mw >> (j * 2)) & 3u) << 2u);
          sw_dst[j] = muse_lm2b_pair_fp16x2(li);
        }
      } else {
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) sw_dst[j] = 0u;
      }
      __syncthreads();
      const int32_t k_lim = min(64, K - k0);
#pragma unroll
      for (int32_t ks = 0; ks < 64; ks += 16) {
        if (ks >= k_lim) break;
        uint32_t a0, a1, a2, a3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        muse_cuda_ldmatrix_x4_b16(a0, a1, a2, a3, &sX[lane & 15][ks + ((lane >> 4) << 3)]);
#else
        muse_cuda_load_a_m16k16(&sX[0][ks], 72, gid, tid4, a0, a1, a2, a3);
#endif
        uint32_t ah0 = 0u, ah1 = 0u, ah2 = 0u, ah3 = 0u;
        uint32_t a2_0 = 0u, a2_1 = 0u, a2_2 = 0u, a2_3 = 0u;
        uint32_t a3_0 = 0u, a3_1 = 0u, a3_2 = 0u, a3_3 = 0u;
        if (has_hi_m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
          muse_cuda_ldmatrix_x4_b16(ah0, ah1, ah2, ah3, &sX[16 + (lane & 15)][ks + ((lane >> 4) << 3)]);
#else
          muse_cuda_load_a_m16k16(&sX[16][ks], 72, gid, tid4, ah0, ah1, ah2, ah3);
#endif
        }
        if constexpr (kSupportM64) {
          if (has_m2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
            muse_cuda_ldmatrix_x4_b16(a2_0, a2_1, a2_2, a2_3, &sX[32 + (lane & 15)][ks + ((lane >> 4) << 3)]);
#else
            muse_cuda_load_a_m16k16(&sX[32][ks], 72, gid, tid4, a2_0, a2_1, a2_2, a2_3);
#endif
          }
          if (has_m3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
            muse_cuda_ldmatrix_x4_b16(a3_0, a3_1, a3_2, a3_3, &sX[48 + (lane & 15)][ks + ((lane >> 4) << 3)]);
#else
            muse_cuda_load_a_m16k16(&sX[48][ks], 72, gid, tid4, a3_0, a3_1, a3_2, a3_3);
#endif
          }
        }
#pragma unroll
        for (int32_t t = 0; t < 2; ++t) {
          const int32_t lr = wave * 16 + t * 8 + gid;
          const uint32_t* wptr = &sW[lr][ks >> 1];
          const uint32_t b0 = wptr[tid4];
          const uint32_t b1 = wptr[tid4 + 4];
          muse_cuda_mma_m16n8k16_f32_f16(acc_lo[t], a0, a1, a2, a3, b0, b1, acc_lo[t]);
          if (has_hi_m) muse_cuda_mma_m16n8k16_f32_f16(acc_hi[t], ah0, ah1, ah2, ah3, b0, b1, acc_hi[t]);
          if constexpr (kSupportM64) {
            if (has_m2) muse_cuda_mma_m16n8k16_f32_f16(acc_m2[t], a2_0, a2_1, a2_2, a2_3, b0, b1, acc_m2[t]);
            if (has_m3) muse_cuda_mma_m16n8k16_f32_f16(acc_m3[t], a3_0, a3_1, a3_2, a3_3, b0, b1, acc_m3[t]);
          }
        }
      }
      __syncthreads();
    }
  }
#pragma unroll
  for (int32_t t = 0; t < 2; ++t) {
    const int32_t n_base = wg_n + wave * 16 + t * 8;
    const int32_t c0 = n_base + tid4 * 2;
    const int32_t c1 = c0 + 1;
    const float sc0 = (c0 < V) ? dev_f16_to_f32(row_scale[c0]) : 0.0f;
    const float sc1 = (c1 < V) ? dev_f16_to_f32(row_scale[c1]) : 0.0f;
    auto store_m16 = [&](int32_t m_base, const float acc_v[4]) __attribute__((always_inline)) {
      const int32_t r0 = m_base + gid, r1 = m_base + gid + 8;
      if (r0 < M) {
        if (c0 < V) out_scores[static_cast<size_t>(r0) * V + c0] = acc_v[0] * sc0;
        if (c1 < V) out_scores[static_cast<size_t>(r0) * V + c1] = acc_v[1] * sc1;
      }
      if (r1 < M) {
        if (c0 < V) out_scores[static_cast<size_t>(r1) * V + c0] = acc_v[2] * sc0;
        if (c1 < V) out_scores[static_cast<size_t>(r1) * V + c1] = acc_v[3] * sc1;
      }
    };
    store_m16(0, acc_lo[t]);
    if (has_hi_m) store_m16(16, acc_hi[t]);
    if constexpr (kSupportM64) {
      if (has_m2) store_m16(32, acc_m2[t]);
      if (has_m3) store_m16(48, acc_m3[t]);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 2) k_muse_lm_head_2b_score_batch_m64(
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const uint16_t* __restrict__ row_scale,
    int32_t words_per_row,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ out_scores,
    int32_t M,
    int32_t V) {
  muse_lm_head_2b_score_batch_cuda_body<true>(plane0, plane1, row_scale, words_per_row, x_f16, out_scores, M, V);
}
#endif

// Supports M <= 32 in ONE 336 MB plane0+plane1 read with zero extra shared memory!
// Zero per-block scales inside K-loop; row_scale applied once at store time!
// Grid: ((V + 63) / 64, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128, 2) k_muse_lm_head_2b_score_batch(
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const uint16_t* __restrict__ row_scale,
    int32_t words_per_row,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ out_scores,
    int32_t M,
    int32_t V) {
#if defined(__CUDACC__)
  muse_lm_head_2b_score_batch_cuda_body<false>(plane0, plane1, row_scale, words_per_row, x_f16, out_scores, M, V);
#else
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 64;
  if (wg_n >= V || M <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t nblk = words_per_row;
  const int32_t K = nblk << 5;
  const int32_t lr8 = tid >> 4;
  const int32_t lc16 = tid & 15;
  const int32_t wr = tid >> 1;
  const int32_t wb = tid & 1;
  const int32_t xr = tid >> 3;
  const int32_t xc = (tid & 7) << 3;
  const bool has_hi_m = (M > 16);
  __shared__ uint32_t sP0[64][16];
  __shared__ uint32_t sP1[64][16];
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t sw_l = l16 & 7;
  const int32_t wn = wave * 16;

  __shared__ uint4 sX[32][8];
  __shared__ uint4 sW[64][8];
  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int32_t b_tile = 0; b_tile < nblk; b_tile += 16) {
    const int32_t bc = b_tile + lc16;
#pragma unroll
    for (int32_t p = 0; p < 8; ++p) {
      const int32_t r_loc = p * 8 + lr8;
      const int32_t gn = wg_n + r_loc;
      if (bc < nblk && gn < V) {
        const size_t off = static_cast<size_t>(gn) * nblk + bc;
        sP0[r_loc][lc16] = plane0[off];
        sP1[r_loc][lc16] = plane1[off];
      } else {
        sP0[r_loc][lc16] = 0u;
        sP1[r_loc][lc16] = 0u;
      }
    }
    __syncthreads();
    const int32_t sub_lim = min(16, nblk - b_tile);
    for (int32_t sub = 0; sub < sub_lim; sub += 2) {
      const int32_t blk_cnt = min(2, sub_lim - sub);
      const int32_t bi = sub + wb;
      const int32_t sw_r = wr & 7;
      uint32_t pairs[16];
      if (bi < sub_lim) {
        const uint32_t sw = sP0[wr][bi];
        const uint32_t mw = sP1[wr][bi];
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
          const uint32_t li = ((sw >> (j * 2)) & 3u) | (((mw >> (j * 2)) & 3u) << 2u);
          pairs[j] = muse_lm2b_pair_fp16x2(li);
        }
      } else {
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) pairs[j] = 0u;
      }
      uint4 u4[4];
      __builtin_memcpy(u4, pairs, 64);
#pragma unroll
      for (int32_t q = 0; q < 4; ++q) sW[wr][(wb * 4 + q) ^ sw_r] = u4[q];
      const int32_t k_off = (b_tile + sub) * 32 + xc;
      const uint4 xv = (xr < M && k_off < K)
          ? *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(xr) * K + k_off)
          : make_uint4(0u, 0u, 0u, 0u);
      sX[xr][(xc >> 3) ^ (xr & 7)] = xv;
      if (has_hi_m) {
        const int32_t xr_hi = xr + 16;
        const uint4 xv_hi = (xr_hi < M && k_off < K)
            ? *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(xr_hi) * K + k_off)
            : make_uint4(0u, 0u, 0u, 0u);
        sX[xr_hi][(xc >> 3) ^ (xr & 7)] = xv_hi;
      }
      __syncthreads();
#pragma unroll 1
      for (int32_t sb = 0; sb < blk_cnt; ++sb) {
        uint4 ax[4] = {
          sX[l16][(sb * 4 + 0) ^ sw_l], sX[l16][(sb * 4 + 1) ^ sw_l],
          sX[l16][(sb * 4 + 2) ^ sw_l], sX[l16][(sb * 4 + 3) ^ sw_l]
        };
        uint4 bx[4] = {
          sW[wn + l16][(sb * 4 + 0) ^ sw_l], sW[wn + l16][(sb * 4 + 1) ^ sw_l],
          sW[wn + l16][(sb * 4 + 2) ^ sw_l], sW[wn + l16][(sb * 4 + 3) ^ sw_l]
        };
        fp16_vec16_t a_lo, b_lo, a_hi, b_hi;
        __builtin_memcpy(&a_lo, &ax[0], 32);
        __builtin_memcpy(&b_lo, &bx[0], 32);
        __builtin_memcpy(&a_hi, &ax[2], 32);
        __builtin_memcpy(&b_hi, &bx[2], 32);
        acc0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a_lo, b_lo, acc0);
        acc0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a_hi, b_hi, acc0);
        if (has_hi_m) {
          uint4 ax1[4] = {
            sX[16 + l16][(sb * 4 + 0) ^ sw_l], sX[16 + l16][(sb * 4 + 1) ^ sw_l],
            sX[16 + l16][(sb * 4 + 2) ^ sw_l], sX[16 + l16][(sb * 4 + 3) ^ sw_l]
          };
          fp16_vec16_t a1_lo, a1_hi;
          __builtin_memcpy(&a1_lo, &ax1[0], 32);
          __builtin_memcpy(&a1_hi, &ax1[2], 32);
          acc1 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a1_lo, b_lo, acc1);
          acc1 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a1_hi, b_hi, acc1);
        }
      }
      __syncthreads();
    }
  }
  const int32_t out_n0 = wg_n + wn + l16;
  if (out_n0 < V) {
    const float sc = dev_f16_to_f32(row_scale[out_n0]);
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t m_idx = kps::keel::gpu_compat::wmma_row_off(lhi, k);
      if (m_idx < M) out_scores[static_cast<size_t>(m_idx) * V + out_n0] = acc0[k] * sc;
    }
    if (has_hi_m) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t m_idx = 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k);
        if (m_idx < M) out_scores[static_cast<size_t>(m_idx) * V + out_n0] = acc1[k] * sc;
      }
    }
  }
#endif
}

#if !defined(__CUDACC__) && ANNUL_AMD_GFX12  // gfx11 has k_muse_lm_head_2b_score_regb below, 5% faster there at 32 rows
// Eight Lloyd-Max weights from eight sign bits and eight size bits, as muse_lm2b_pair_fp16x2 makes them two at a time:
// 0x373E, plus 0x06CC for the larger level, the sign on top. Each bit pair 2j, 2j+1 is laid at 0 and 16 of a word first.
__device__ __forceinline__ uint4 muse_lm2b_octet_fp16(uint32_t signs, uint32_t sizes) noexcept {
  const uint32_t m = sizes & 0xFFu, s = ~signs & 0xFFu;
  const uint32_t mm = m | (m << 15u);
  uint32_t ss = s | (s << 15u);
  asm("" : "+v"(ss));  // else the shifts below are folded into four slow 32-bit multiplies
  const auto pair = [&](uint32_t j) __attribute__((always_inline)) {
    return (((mm >> j) & 0x10001u) * 0x06CCu + 0x373E373Eu) | ((ss << (15u - j)) & 0x80008000u);
  };
  return make_uint4(pair(0u), pair(2u), pair(4u), pair(6u));
}

// One group of 256 words. The rows of x go through shared memory once for all of them; k_muse_lm_head_2b_score_batch
// reads them again for every 64. Each lane builds the weights it multiplies in its own registers, and planes and x are
// fetched a step ahead. Every score adds up in the same order as there, so it is the same bit for bit.
template <bool HI>
__device__ __forceinline__ void muse_lm_head_2b_score_n256_body(
    const uint32_t* __restrict__ plane0, const uint32_t* __restrict__ plane1, const uint16_t* __restrict__ row_scale,
    int32_t words_per_row, const uint16_t* __restrict__ x_f16, float* __restrict__ out_scores, int32_t M, int32_t V) noexcept {
  using kps::keel::gpu_compat::wmma_f32_16x16x16_f16;
  __shared__ uint4 sX[2][32][8];  // 64 columns of 32 rows: the step being multiplied, and the next
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t l16 = tid & 15, lhi = (tid >> 4) & 1;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 256 + wave * 16 + l16;
  const bool mine = n < V;
  const int32_t K = words_per_row << 5, steps = words_per_row >> 1, tiles = words_per_row >> 4;
  const int32_t xr = tid >> 4, xc = tid & 15;  // each thread brings 4 numbers of x a step
  const auto fetch_x = [&](int32_t step) __attribute__((always_inline)) {
    return (xr < M && step < steps) ? *reinterpret_cast<const uint2*>(x_f16 + static_cast<size_t>(xr) * K + step * 64 + xc * 4)
                                    : make_uint2(0u, 0u);
  };
  const auto put_x = [&](int32_t buf, uint2 v) __attribute__((always_inline)) {
    if (HI || xr < 16) reinterpret_cast<uint2*>(&sX[buf][xr][(xc >> 1) ^ (xr & 7)])[xc & 1] = v;
  };
  const auto fetch_w = [&](const uint32_t* plane, int32_t tile, uint4 (&w)[4]) __attribute__((always_inline)) {
    const uint4* src = reinterpret_cast<const uint4*>(plane + static_cast<size_t>(mine ? n : 0) * words_per_row + min(tile, tiles - 1) * 16);
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) w[i] = src[i];
  };
  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  uint4 s_now[4], m_now[4], s_next[4], m_next[4];
  fetch_w(plane0, 0, s_now);
  fetch_w(plane1, 0, m_now);
  put_x(0, fetch_x(0));
  kps::keel::gpu_compat::lds_barrier();
#pragma unroll 1
  for (int32_t tile = 0; tile < tiles; ++tile) {
    fetch_w(plane0, tile + 1, s_next);
    fetch_w(plane1, tile + 1, m_next);
#pragma unroll
    for (int32_t q = 0; q < 8; ++q) {
      const int32_t buf = q & 1;
      const uint2 ahead = fetch_x(tile * 8 + q + 1);
#pragma unroll
      for (int32_t h = 0; h < 4; ++h) {  // 16 columns each
        const int32_t w = q * 2 + (h >> 1);
        const uint32_t sw = reinterpret_cast<const uint32_t*>(s_now)[w], mw = reinterpret_cast<const uint32_t*>(m_now)[w];
        const uint32_t at = static_cast<uint32_t>(h & 1) * 16u;
#if ANNUL_AMD_GFX12
        // A thread holds eight of the sixteen columns here, so it builds and loads those eight only.
        const auto half = [](const uint4& v) __attribute__((always_inline)) {
          kps::keel::gpu_compat::fp16_vec8_t out;
          __builtin_memcpy(&out, &v, 16);
          return out;
        };
        const auto b = half(muse_lm2b_octet_fp16(sw >> (at + lhi * 8u), mw >> (at + lhi * 8u)));
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(half(sX[buf][l16][(h * 2 + lhi) ^ (l16 & 7)]), b, acc0);
        if constexpr (HI) {
          acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(half(sX[buf][16 + l16][(h * 2 + lhi) ^ (l16 & 7)]), b, acc1);
        }
#else
        const auto x_part = [&](int32_t row) __attribute__((always_inline)) {
          uint4 v[2] = {sX[buf][row][(h * 2) ^ (row & 7)], sX[buf][row][(h * 2 + 1) ^ (row & 7)]};
          fp16_vec16_t out;
          __builtin_memcpy(&out, v, 32);
          return out;
        };
        uint4 wv[2] = {muse_lm2b_octet_fp16(sw >> at, mw >> at), muse_lm2b_octet_fp16(sw >> (at + 8u), mw >> (at + 8u))};
        fp16_vec16_t b;
        __builtin_memcpy(&b, wv, 32);
        acc0 = wmma_f32_16x16x16_f16(x_part(l16), b, acc0);
        if constexpr (HI) acc1 = wmma_f32_16x16x16_f16(x_part(16 + l16), b, acc1);
#endif
      }
      put_x(buf ^ 1, ahead);
      kps::keel::gpu_compat::lds_barrier();
    }
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) s_now[i] = s_next[i], m_now[i] = m_next[i];
  }
  if (!mine) return;
  const float sc = dev_f16_to_f32(row_scale[n]);
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t m = kps::keel::gpu_compat::wmma_row_off(lhi, k);
    if (m < M) out_scores[static_cast<size_t>(m) * V + n] = acc0[k] * sc;
    if (HI && m + 16 < M) out_scores[static_cast<size_t>(m + 16) * V + n] = acc1[k] * sc;
  }
}

// M <= 32, words_per_row a multiple of 16. Grid: ((V + 255) / 256, 1, 1), Block: 512.
extern "C" __global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(4, 16))) k_muse_lm_head_2b_score_batch_n256(
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const uint16_t* __restrict__ row_scale,
    int32_t words_per_row,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ out_scores,
    int32_t M,
    int32_t V) {
  if (M > 16) muse_lm_head_2b_score_n256_body<true>(plane0, plane1, row_scale, words_per_row, x_f16, out_scores, M, V);
  else muse_lm_head_2b_score_n256_body<false>(plane0, plane1, row_scale, words_per_row, x_f16, out_scores, M, V);
}
#endif

#if !defined(__CUDACC__) && !ANNUL_AMD_GFX12
// Shared memory only: __syncthreads() would also wait for the reads fetched ahead.
__device__ __forceinline__ __attribute__((convergent)) void muse_lm2b_lds_barrier() noexcept {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// Word scoring over the 2-bit planes on gfx11, up to 32 rows in one read of the planes: the same bits as
// k_muse_lm_head_2b_score_batch, which waited for its planes every 512 columns and for its inputs every 64, with nothing
// else to do meanwhile. Here both are fetched while the tile before them multiplies, weights are unpacked straight into
// registers, and there is one barrier for 128 columns. 128 words a group instead of 64 halves the input reads.
// Grid: ((V + 127) / 128, 1, 1), Block: 256. Needs words_per_row % 16 == 0.
extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 16))) k_muse_lm_head_2b_score_regb(
    const uint32_t* __restrict__ plane0,
    const uint32_t* __restrict__ plane1,
    const uint16_t* __restrict__ row_scale,
    int32_t words_per_row,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ out_scores,
    int32_t M,
    int32_t V) {
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 128;
  if (wg_n >= V || M <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t K = words_per_row << 5;
  const int32_t tiles = K >> 7;
  const int32_t n0 = wg_n + wave * 16;
  const bool hi = M > 16;

  __shared__ alignas(16) uint4 sX[2][16][32];      // [stage][8 inputs][row]
  __shared__ alignas(16) uint4 sP[8][2][16][4];    // [wave][plane][word row][32 x 4 columns]: this wave's own

  const int32_t xr = (lane & 7) | ((wave & 3) << 3);
  const int32_t xc = (lane >> 3) + ((wave >> 2) << 2);
  const uint4* const xp = reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(min(xr, M - 1)) * static_cast<size_t>(K)) + xc;
  const uint4* const pp = reinterpret_cast<const uint4*>(
      (lhi ? plane1 : plane0) + static_cast<size_t>(min(n0 + l16, V - 1)) * static_cast<size_t>(words_per_row));

  uint4 x0, x1, p0, p1, p2, p3;  // spelled out: as arrays they went to scratch memory
  const auto fetch_x = [&](int32_t t) __attribute__((always_inline)) {
    x0 = xp[t * 16];
    x1 = xp[t * 16 + 8];
  };
  const auto put_x = [&](int32_t stage) __attribute__((always_inline)) {
    sX[stage][xc][xr] = x0;
    sX[stage][xc + 8][xr] = x1;
  };
  const auto fetch_p = [&](int32_t t) __attribute__((always_inline)) {
    p0 = pp[t];
    p1 = pp[t + 1];
    p2 = pp[t + 2];
    p3 = pp[t + 3];
  };
  const auto put_p = [&]() __attribute__((always_inline)) {
    uint4* const to = sP[wave][lhi][l16];
    to[0] = p0;
    to[1] = p1;
    to[2] = p2;
    to[3] = p3;
  };
  fetch_x(0);
  fetch_p(0);
  put_x(0);
  put_p();
  if (tiles > 4) fetch_p(4);
  muse_lm2b_lds_barrier();

  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int32_t t = 0; t < tiles; ++t) {
    const int32_t cur = t & 1;
    const bool more = t + 1 < tiles;
    if (more) fetch_x(t + 1);
    const uint32_t* const sign_w = reinterpret_cast<const uint32_t*>(&sP[wave][0][l16][t & 3]);
    const uint32_t* const size_w = reinterpret_cast<const uint32_t*>(&sP[wave][1][l16][t & 3]);
#pragma unroll
    for (int32_t w = 0; w < 4; ++w) {
      const uint32_t minus = ~sign_w[w];
      const uint32_t size = size_w[w];
#pragma unroll
      for (int32_t h = 0; h < 2; ++h) {
        // Even columns' bits in the low half, odd ones' in the high half, two apart: a pair is then one shift away.
        const uint32_t z = h ? size >> 16 : size, g = h ? minus >> 16 : minus;
        const uint32_t big = (z & 0x5555u) | ((z & 0xAAAAu) << 15);
        const uint32_t neg = (g & 0x5555u) | ((g & 0xAAAAu) << 15);
        uint32_t b8[8];
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          // FP16 0x373E (0.4528) or 0x3E0A (1.5104), 0x06CC apart.
          b8[j] = (((big >> (2 * j)) & 0x00010001u) * 0x06CCu + 0x373E373Eu) | ((neg << (15 - 2 * j)) & 0x80008000u);
        }
        fp16_vec16_t b, a0;
        __builtin_memcpy(&b, b8, 32);
        const int32_t s = 4 * w + 2 * h;
        const uint4 u[2] = {sX[cur][s][l16], sX[cur][s + 1][l16]};
        __builtin_memcpy(&a0, u, 32);
        acc0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a0, b, acc0);
        if (hi) {
          fp16_vec16_t a1;
          const uint4 v[2] = {sX[cur][s][l16 + 16], sX[cur][s + 1][l16 + 16]};
          __builtin_memcpy(&a1, v, 32);
          acc1 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a1, b, acc1);
        }
      }
    }
    if (more) {
      put_x(cur ^ 1);
      if ((t & 3) == 3) {
        put_p();
        if (t + 5 < tiles) fetch_p(t + 5);
      }
      muse_lm2b_lds_barrier();
    }
  }
  const int32_t n = n0 + l16;
  if (n < V) {
    const float sc = dev_f16_to_f32(row_scale[n]);
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t r = kps::keel::gpu_compat::wmma_row_off(lhi, k);
      if (r < M) out_scores[static_cast<size_t>(r) * V + n] = acc0[k] * sc;
      if (r + 16 < M) out_scores[static_cast<size_t>(r + 16) * V + n] = acc1[k] * sc;
    }
  }
}
#endif

// Exact Q8_0 SOA x Q8_1 gather on shortlisted rows only + fused softcap scatter and/or compact output.
// Grid: ((id_stride + 3) / 4, M, 1), Block: 128 (4 waves x 1 candidate/wave).
extern "C" __global__ void __launch_bounds__(128) k_muse_q8_0_gemv_gather(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ cand_counts,
    int32_t id_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ logits,
    float* __restrict__ out_compact_logits,
    int32_t M,
    int32_t V,
    int32_t K,
    int32_t apply_softcap,
    float output_multiplier,
    float softcap) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t ci = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (m >= M || ci >= cand_counts[m]) return;
  const int32_t tok = cand_ids[static_cast<size_t>(m) * id_stride + ci];
  if (tok < 0 || tok >= V) return;

  const int32_t nblk = K >> 5;
  const uint4* wq = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(tok) * K);
  const uint16_t* wd = w_d + static_cast<size_t>(tok) * d_stride;
  const uint4* xq = reinterpret_cast<const uint4*>(x_qs + static_cast<size_t>(m) * K);
  const float* xd = x_qd + static_cast<size_t>(m) * nblk;

  const int32_t blk_off = lane >> 1;
  const int32_t half = lane & 1;
  float acc = 0.0f;
  int32_t b = blk_off;
#pragma unroll 1
  for (; b + 16 < nblk; b += 32) {
    const int32_t i0 = (b << 1) + half;
    const int32_t i1 = ((b + 16) << 1) + half;
    const uint4 q0 = muse_ld_cs_v4_u32(&wq[i0]);
    const uint4 q1 = muse_ld_cs_v4_u32(&wq[i1]);
    const uint4 x0 = xq[i0];
    const uint4 x1 = xq[i1];
    acc = fmaf(dev_f16_to_f32(muse_ld_cs_u16(&wd[b])) * xd[b], static_cast<float>(muse_sdot16(q0, x0)), acc);
    acc = fmaf(dev_f16_to_f32(muse_ld_cs_u16(&wd[b + 16])) * xd[b + 16], static_cast<float>(muse_sdot16(q1, x1)), acc);
  }
  for (; b < nblk; b += 16) {
    const int32_t i0 = (b << 1) + half;
    const uint4 q0 = muse_ld_cs_v4_u32(&wq[i0]);
    const uint4 x0 = xq[i0];
    acc = fmaf(dev_f16_to_f32(muse_ld_cs_u16(&wd[b])) * xd[b], static_cast<float>(muse_sdot16(q0, x0)), acc);
  }
  acc = muse_wave_sum(acc);
  if (lane == 0) {
    float v = acc;
    if (apply_softcap != 0) {
      v *= output_multiplier;
      if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    }
    if (logits != nullptr) {
      logits[static_cast<size_t>(m) * V + tok] = v;
    }
    if (out_compact_logits != nullptr) {
      out_compact_logits[static_cast<size_t>(m) * id_stride + ci] = v;
    }
  }
}

// ---------------------------------------------------------------------------
// 11. Prefill Turbo (AMD gfx1151 + NVIDIA CUDA sm_80+ / Blackwell sm_120a+):
//   - k_muse_gqa16_prefill_fa2_tq4_w8: 8 waves/warps per WG (2 WGs/KV head),
//     halving redundant TQ4 KV loads/unpacks with barrier-free per-wave epilogue.
//   - Had128 + group-128 signed int4 (iu4) Tensor Core prefill engine:
//       * AMD:  v_wmma_i32_16x16x16_iu4_w32
//       * CUDA: mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 (568 TOP/s on sm_86)
//   - Had128 + group-256 signed int8 (iu8_g256) Tensor Core prefill engine:
//       * AMD:  v_wmma_i32_16x16x16_iu8_w32
//       * CUDA: mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (284 TOP/s on sm_86)
//   - Optional SM120a/SM121a native block-scaled MXFP4 / MXF8F4 PTX 8.7 kernels.
// ---------------------------------------------------------------------------
inline constexpr float kMuseLog2e = 1.4426950408889634f;

__device__ __forceinline__ float muse_exp2f(float x) noexcept {
#if defined(__CUDACC__)
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
#else
  float r;
  asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
  return r;
#endif
}

__device__ __forceinline__ float muse_rcpf(float x) noexcept {
#if defined(__CUDACC__)
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
#else
  return __builtin_amdgcn_rcpf(x);
#endif
}

__device__ __forceinline__ int32_t muse_fa2_ring_slot_fast(
    int32_t t_abs, int32_t swa_ring_cap, bool has_ring) noexcept {
  if (!has_ring) return t_abs;
  return ((swa_ring_cap & (swa_ring_cap - 1)) == 0)
      ? (t_abs & (swa_ring_cap - 1))
      : (t_abs % swa_ring_cap);
}

#if defined(__CUDACC__)
__device__ __forceinline__ uint32_t muse_transpose_4x4_bytes_w32(
    uint32_t x, int32_t lane) noexcept {
  const uint32_t x1 = __shfl_xor_sync(0xFFFFFFFFu, x, 1, 4);
  const uint32_t y = ((lane & 1) == 0) ? __byte_perm(x, x1, 0x6240u)
                                       : __byte_perm(x1, x, 0x7351u);
  const uint32_t y1 = __shfl_xor_sync(0xFFFFFFFFu, y, 2, 4);
  return ((lane & 2) == 0) ? __byte_perm(y, y1, 0x5410u)
                           : __byte_perm(y1, y, 0x7632u);
}
#else
// Zero-LDS, zero-ds_bpermute 16-lane DPP reductions (RDNA3/RDNA3.5/RDNA4).
__device__ __forceinline__ float muse_dpp_row16_max(float x) noexcept {
  float t;
  asm("v_max_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(x)); x = t;
  asm("v_max_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(x)); x = t;
  asm("v_max_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(x)); x = t;
  asm("v_max_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(x));
  return t;
}

__device__ __forceinline__ float muse_dpp_row16_sum(float x) noexcept {
  float t;
  asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(x)); x = t;
  asm("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(x)); x = t;
  asm("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(x)); x = t;
  asm("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(x));
  return t;
}

__device__ __forceinline__ uint32_t muse_dpp_pack4_u8(uint32_t b) noexcept {
  uint32_t b1, p2, hi;
  asm("v_mov_b32_dpp %0, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(b1) : "v"(b));
  p2 = b | (b1 << 8u);
  asm("v_mov_b32_dpp %0, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(hi) : "v"(p2));
  return p2 | (hi << 16u);
}

// 4x4 byte transpose among the four lanes of a quad: byte i of lane j becomes byte j of lane i.
__device__ __forceinline__ uint32_t muse_quad_xpose_u8(uint32_t u, int32_t lane) noexcept {
  uint32_t p, q;
  asm("v_mov_b32_dpp %0, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(p) : "v"(u));
  const uint32_t x = __builtin_amdgcn_perm(p, u, (lane & 1) ? 0x03070105u : 0x06020400u);
  asm("v_mov_b32_dpp %0, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(q) : "v"(x));
  return __builtin_amdgcn_perm(q, x, (lane & 2) ? 0x03020706u : 0x05040100u);
}

// 2-stage butterfly 4x4 byte transpose across t4 = (lane >> 2) & 3 (lanes ^4, ^8).
__device__ __forceinline__ uint32_t muse_xpose_4x4_t4(uint32_t u, int32_t t4) noexcept {
  const uint32_t p = __shfl_xor(u, 4, 16);
  const uint32_t x = (t4 & 1)
      ? __builtin_amdgcn_perm(u, p, 0x07030501u)
      : __builtin_amdgcn_perm(p, u, 0x06020400u);
  const uint32_t q = __shfl_xor(x, 8, 16);
  return (t4 & 2)
      ? __builtin_amdgcn_perm(x, q, 0x07060302u)
      : __builtin_amdgcn_perm(q, x, 0x05040100u);
}
#endif

template <bool kIsKTq8 = false, typename EpilogueFn>
__device__ __forceinline__ void muse_gqa16_prefill_fa2_tq4_w8_impl(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t salt_layer,
    EpilogueFn&& emit_head) noexcept {
  if (head_dim != 128 || M <= 0) return;
  const int32_t G = n_heads / n_kv;
  const int32_t g_grp_cnt = (G + 7) / 8;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = bx / g_grp_cnt;
  const int32_t g_grp = bx - kvh * g_grp_cnt;
  const int32_t q_base = static_cast<int32_t>(blockIdx.y) * 16;
  const int32_t q_cnt = min(16, M - q_base);
  if (kvh >= n_kv || q_cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gh = g_grp * 8 + wave;
  const bool active_wave = (gh < G);
  const int32_t qh = kvh * G + gh;

  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float scale_log2e = rsqrtf(128.0f) * kMuseLog2e;
  const bool has_ring = (swa_ring_cap > 0);
  const int32_t wg_t_end = pos0 + q_base + q_cnt;
  const int32_t wg_t_start = (swa_window > 0 && (pos0 + q_base + 1) > swa_window)
      ? (pos0 + q_base + 1 - swa_window) : 0;
  const int32_t ts_max = (swa_window > 0 && (pos0 + q_base + 16) > swa_window)
      ? (pos0 + q_base + 16 - swa_window) : 0;
  const int32_t te_min = pos0 + q_base + 1;
  const size_t row_bytes = static_cast<size_t>(tq4_row_bytes);
  const size_t k_row_bytes = kIsKTq8 ? static_cast<size_t>(muse_tq8_row_bytes(n_kv)) : row_bytes;
  const size_t sc_off = static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u;
  const size_t k_sc_off = kIsKTq8 ? (static_cast<size_t>(n_kv) * 128u + static_cast<size_t>(kvh) * 2u) : sc_off;

#if defined(__CUDACC__)
  struct Fa2Tq4W8Shared {
    union {
      uint32_t q_init[8][16][32];
      struct {
        union {
          uint32_t k_i8[64][33];
          float o_f32[8][128];
        } ko;
        uint32_t vt_i8[128][17];
      } kv;
    } main_buf;
    uint32_t p_u8[8][16][17];
    float k_sc[64];
    float v_sc[64];
    float p_sc[8][16];
  };
  __shared__ Fa2Tq4W8Shared sh;

  for (int32_t r = 0; r < 16; ++r) {
    if (active_wave && r < q_cnt) {
      const float* qp = qkvg + static_cast<size_t>(q_base + r) * stride + static_cast<size_t>(qh) * 128u;
      const float4 qv = *reinterpret_cast<const float4*>(qp + lane * 4);
      float amax = muse_wave_max(fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w))));
      const float d = amax * (1.0f / 127.0f) * scale_log2e;
      const float id = (amax > 0.0f) ? (127.0f * muse_rcpf(amax)) : 0.0f;
      const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.x * id))))));
      const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.y * id))))));
      const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.z * id))))));
      const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.w * id))))));
      sh.main_buf.q_init[wave][r][lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
      if (lane == 0) sh.p_sc[wave][r] = d;
    } else {
      sh.main_buf.q_init[wave][r][lane] = 0u;
      if (lane == 0) sh.p_sc[wave][r] = 0.0f;
    }
  }
  kps::keel::gpu_compat::wait_lds();

  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  uint32_t qa[4][4];
#pragma unroll
  for (int32_t ks = 0; ks < 4; ++ks) {
    const int32_t xk = ks * 8;
    qa[ks][0] = sh.main_buf.q_init[wave][gid][xk + tid4];
    qa[ks][1] = sh.main_buf.q_init[wave][gid + 8][xk + tid4];
    qa[ks][2] = sh.main_buf.q_init[wave][gid][xk + tid4 + 4];
    qa[ks][3] = sh.main_buf.q_init[wave][gid + 8][xk + tid4 + 4];
  }
  const float q_sc_lo = sh.p_sc[wave][gid];
  const float q_sc_hi = sh.p_sc[wave][gid + 8];
  float o_c[16][4];
#pragma unroll
  for (int32_t t = 0; t < 16; ++t) {
    o_c[t][0] = 0.0f; o_c[t][1] = 0.0f; o_c[t][2] = 0.0f; o_c[t][3] = 0.0f;
  }
  float m_lo = -INFINITY, l_lo = 0.0f;
  float m_hi = -INFINITY, l_hi = 0.0f;
  __syncthreads();

  const int32_t ti0 = tid >> 4;
  const int32_t w4 = tid & 15;
  const size_t k_pay_off = kIsKTq8 ? (static_cast<size_t>(kvh) * 128u + static_cast<size_t>(w4) * 8u)
                                   : (static_cast<size_t>(kvh) * 64u + static_cast<size_t>(w4) * 4u);
  const int32_t t4 = tid & 3;
  const int32_t v_w4 = (tid >> 2) & 15;
  const int32_t v_tg0 = tid >> 6;
  const size_t v_pay_off = static_cast<size_t>(kvh) * 64u + static_cast<size_t>(v_w4) * 4u;

  for (int32_t kb = wg_t_start; kb < wg_t_end; kb += 64) {
    const int32_t t_cnt = min(64, wg_t_end - kb);
    const bool full_interior = (q_cnt == 16) && (kb >= ts_max) && (kb + 64 <= te_min);
    uint2 pk8_arr[4];
    uint32_t pk_arr[4];
    uint32_t pv_arr[4];
    uint16_t ksc_raw = 0u;
    uint16_t vsc_raw = 0u;
    if (full_interior && !has_ring) {
      const uint8_t* kp_base = k_cache + static_cast<size_t>(kb) * k_row_bytes + k_pay_off;
      const uint8_t* vp_base = v_cache + static_cast<size_t>(kb) * row_bytes + v_pay_off;
#pragma unroll
      for (int32_t pass = 0; pass < 4; ++pass) {
        if constexpr (kIsKTq8) {
          pk8_arr[pass] = *reinterpret_cast<const uint2*>(kp_base + static_cast<size_t>(ti0 + pass * 16) * k_row_bytes);
        } else {
          pk_arr[pass] = *reinterpret_cast<const uint32_t*>(kp_base + static_cast<size_t>(ti0 + pass * 16) * row_bytes);
        }
        pv_arr[pass] = *reinterpret_cast<const uint32_t*>(vp_base + static_cast<size_t>((v_tg0 + pass * 4) * 4 + t4) * row_bytes);
      }
      if (tid < 64) {
        const size_t k_ro = static_cast<size_t>(kb + tid) * k_row_bytes + k_sc_off;
        const size_t v_ro = static_cast<size_t>(kb + tid) * row_bytes + sc_off;
        ksc_raw = *reinterpret_cast<const uint16_t*>(k_cache + k_ro);
        vsc_raw = *reinterpret_cast<const uint16_t*>(v_cache + v_ro);
      }
    } else {
#pragma unroll
      for (int32_t pass = 0; pass < 4; ++pass) {
        const int32_t tik = ti0 + pass * 16;
        const int32_t tiv = (v_tg0 + pass * 4) * 4 + t4;
        if constexpr (kIsKTq8) {
          pk8_arr[pass] = (tik < t_cnt)
              ? *reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(muse_fa2_ring_slot_fast(kb + tik, swa_ring_cap, has_ring)) * k_row_bytes + k_pay_off)
              : make_uint2(0u, 0u);
        } else {
          pk_arr[pass] = (tik < t_cnt)
              ? *reinterpret_cast<const uint32_t*>(k_cache + static_cast<size_t>(muse_fa2_ring_slot_fast(kb + tik, swa_ring_cap, has_ring)) * row_bytes + k_pay_off)
              : 0u;
        }
        pv_arr[pass] = (tiv < t_cnt)
            ? *reinterpret_cast<const uint32_t*>(v_cache + static_cast<size_t>(muse_fa2_ring_slot_fast(kb + tiv, swa_ring_cap, has_ring)) * row_bytes + v_pay_off)
            : 0u;
      }
      if (tid < t_cnt) {
        const size_t slot_s = static_cast<size_t>(muse_fa2_ring_slot_fast(kb + tid, swa_ring_cap, has_ring));
        ksc_raw = *reinterpret_cast<const uint16_t*>(k_cache + slot_s * k_row_bytes + k_sc_off);
        vsc_raw = *reinterpret_cast<const uint16_t*>(v_cache + slot_s * row_bytes + sc_off);
      }
    }
#pragma unroll
    for (int32_t pass = 0; pass < 4; ++pass) {
      const int32_t ti = ti0 + pass * 16;
      uint32_t u0, u1;
      if constexpr (kIsKTq8) {
        u0 = pk8_arr[pass].x;
        u1 = pk8_arr[pass].y;
      } else {
        muse_unpack_tq4x8_i8x2(pk_arr[pass], u0, u1);
      }
      sh.main_buf.kv.ko.k_i8[ti][w4 * 2 + 0] = u0;
      sh.main_buf.kv.ko.k_i8[ti][w4 * 2 + 1] = u1;
    }
#pragma unroll
    for (int32_t pass = 0; pass < 4; ++pass) {
      const int32_t tg = v_tg0 + pass * 4;
      uint32_t u0, u1;
      muse_unpack_tq4x8_i8x2(pv_arr[pass], u0, u1);
      sh.main_buf.kv.vt_i8[v_w4 * 8 + t4][tg] = muse_transpose_4x4_bytes_w32(u0, lane);
      sh.main_buf.kv.vt_i8[v_w4 * 8 + 4 + t4][tg] = muse_transpose_4x4_bytes_w32(u1, lane);
    }
    if (tid < 64) {
      sh.k_sc[tid] = kIsKTq8 ? dev_f16_to_f32(ksc_raw) : (dev_f16_to_f32(ksc_raw) * kMuseTq4I8Scale);
      sh.v_sc[tid] = dev_f16_to_f32(vsc_raw) * kMuseTq4I8Scale;
    }
    __syncthreads();

    int32_t s_i[8][4] = {};
    if (active_wave) {
#pragma unroll
      for (int32_t ks = 0; ks < 4; ++ks) {
        const int32_t xk = ks * 8;
#pragma unroll
        for (int32_t t = 0; t < 8; ++t) {
          const int32_t kr = t * 8 + gid;
          const uint32_t b0 = sh.main_buf.kv.ko.k_i8[kr][xk + tid4];
          const uint32_t b1 = sh.main_buf.kv.ko.k_i8[kr][xk + tid4 + 4];
          muse_cuda_mma_m16n8k32_s32_s8(s_i[t], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1, s_i[t]);
        }
      }
      const int32_t c0 = tid4 * 2;
      auto softmax_tq4_row = [&](int32_t r_local, int32_t slot, float qsc, float& m_r, float& l_r, int32_t o_slot) __attribute__((always_inline)) {
        float xv[16];
        float tmax = -INFINITY;
        if (full_interior) {
#pragma unroll
          for (int32_t t = 0; t < 8; ++t) {
            const float v0 = static_cast<float>(s_i[t][slot + 0]) * (qsc * sh.k_sc[t * 8 + c0 + 0]);
            const float v1 = static_cast<float>(s_i[t][slot + 1]) * (qsc * sh.k_sc[t * 8 + c0 + 1]);
            xv[t * 2 + 0] = v0; xv[t * 2 + 1] = v1;
            tmax = fmaxf(tmax, fmaxf(v0, v1));
          }
        } else {
          const int32_t q_pos = pos0 + q_base + r_local;
          const int32_t ts = (swa_window > 0 && (q_pos + 1) > swa_window) ? (q_pos + 1 - swa_window) : 0;
          const int32_t te = q_pos + 1;
#pragma unroll
          for (int32_t t = 0; t < 8; ++t) {
            const int32_t kl0 = t * 8 + c0;
            const int32_t kl1 = kl0 + 1;
            const int32_t kp0 = kb + kl0;
            const int32_t kp1 = kb + kl1;
            const float v0 = (r_local < q_cnt && kl0 < t_cnt && kp0 >= ts && kp0 < te)
                ? (static_cast<float>(s_i[t][slot + 0]) * (qsc * sh.k_sc[kl0])) : -INFINITY;
            const float v1 = (r_local < q_cnt && kl1 < t_cnt && kp1 >= ts && kp1 < te)
                ? (static_cast<float>(s_i[t][slot + 1]) * (qsc * sh.k_sc[kl1])) : -INFINITY;
            xv[t * 2 + 0] = v0; xv[t * 2 + 1] = v1;
            tmax = fmaxf(tmax, fmaxf(v0, v1));
          }
        }
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1, 4));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2, 4));
        const bool row_valid = full_interior ? true : isfinite(tmax);
        const float m_prev = m_r;
        const bool need_rescale = row_valid && (tmax > m_prev) && (l_r > 0.0f);
        const float m_new = row_valid ? ((tmax > m_prev) ? tmax : m_prev) : m_prev;
        const float alpha = need_rescale ? muse_exp2f(m_prev - m_new) : 1.0f;
        float psum = 0.0f;
        float pt_max = 0.0f;
#pragma unroll
        for (int32_t t = 0; t < 8; ++t) {
          const float p0 = (row_valid && (full_interior || isfinite(xv[t * 2 + 0]))) ? muse_exp2f(xv[t * 2 + 0] - m_new) : 0.0f;
          const float p1 = (row_valid && (full_interior || isfinite(xv[t * 2 + 1]))) ? muse_exp2f(xv[t * 2 + 1] - m_new) : 0.0f;
          psum += p0 + p1;
          const float pt0 = p0 * sh.v_sc[t * 8 + c0 + 0];
          const float pt1 = p1 * sh.v_sc[t * 8 + c0 + 1];
          xv[t * 2 + 0] = pt0; xv[t * 2 + 1] = pt1;
          pt_max = fmaxf(pt_max, fmaxf(pt0, pt1));
        }
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1, 4);
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2, 4);
        pt_max = fmaxf(pt_max, __shfl_xor_sync(0xFFFFFFFFu, pt_max, 1, 4));
        pt_max = fmaxf(pt_max, __shfl_xor_sync(0xFFFFFFFFu, pt_max, 2, 4));
        if (row_valid) {
          m_r = m_new;
          if (need_rescale) {
            l_r = l_r * alpha + psum;
#pragma unroll
            for (int32_t tt = 0; tt < 16; ++tt) {
              o_c[tt][o_slot + 0] *= alpha;
              o_c[tt][o_slot + 1] *= alpha;
            }
          } else {
            l_r += psum;
          }
          if (tid4 == 0) sh.p_sc[wave][r_local] = pt_max * (1.0f / 255.0f);
        } else {
          if (tid4 == 0) sh.p_sc[wave][r_local] = 0.0f;
        }
        const float inv_pt = (row_valid && pt_max > 0.0f) ? (255.0f * muse_rcpf(pt_max)) : 0.0f;
        uint32_t* pr32 = &sh.p_u8[wave][r_local][0];
#pragma unroll
        for (int32_t t = 0; t < 8; ++t) {
          const uint32_t q0 = row_valid ? static_cast<uint32_t>(min(255, max(0, __float2int_rn(xv[t * 2 + 0] * inv_pt)))) : 0u;
          const uint32_t q1 = row_valid ? static_cast<uint32_t>(min(255, max(0, __float2int_rn(xv[t * 2 + 1] * inv_pt)))) : 0u;
          const uint32_t p16 = q0 | (q1 << 8u);
          const uint32_t p32 = p16 | (__shfl_xor_sync(0xFFFFFFFFu, p16, 1, 4) << 16u);
          if ((tid4 & 1) == 0) pr32[t * 2 + (tid4 >> 1)] = p32;
        }
      };
      softmax_tq4_row(gid, 0, q_sc_lo, m_lo, l_lo, 0);
      softmax_tq4_row(gid + 8, 2, q_sc_hi, m_hi, l_hi, 2);
    }
    __syncwarp();

    if (active_wave) {
      uint32_t pa[2][4];
#pragma unroll
      for (int32_t kt = 0; kt < 2; ++kt) {
        const int32_t ko = kt * 8;
        pa[kt][0] = sh.p_u8[wave][gid][ko + tid4];
        pa[kt][1] = sh.p_u8[wave][gid + 8][ko + tid4];
        pa[kt][2] = sh.p_u8[wave][gid][ko + tid4 + 4];
        pa[kt][3] = sh.p_u8[wave][gid + 8][ko + tid4 + 4];
      }
      const float psc0 = sh.p_sc[wave][gid];
      const float psc1 = sh.p_sc[wave][gid + 8];
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        const int32_t d0 = db * 16 + gid;
        const int32_t d1 = d0 + 8;
        int32_t dlo[4] = {0, 0, 0, 0};
        int32_t dhi[4] = {0, 0, 0, 0};
#pragma unroll
        for (int32_t kt = 0; kt < 2; ++kt) {
          const int32_t ko = kt * 8;
          muse_cuda_mma_m16n8k32_s32_u8_s8(
              dlo, pa[kt][0], pa[kt][1], pa[kt][2], pa[kt][3],
              sh.main_buf.kv.vt_i8[d0][ko + tid4], sh.main_buf.kv.vt_i8[d0][ko + tid4 + 4], dlo);
          muse_cuda_mma_m16n8k32_s32_u8_s8(
              dhi, pa[kt][0], pa[kt][1], pa[kt][2], pa[kt][3],
              sh.main_buf.kv.vt_i8[d1][ko + tid4], sh.main_buf.kv.vt_i8[d1][ko + tid4 + 4], dhi);
        }
        o_c[db * 2 + 0][0] = fmaf(psc0, static_cast<float>(dlo[0]), o_c[db * 2 + 0][0]);
        o_c[db * 2 + 0][1] = fmaf(psc0, static_cast<float>(dlo[1]), o_c[db * 2 + 0][1]);
        o_c[db * 2 + 0][2] = fmaf(psc1, static_cast<float>(dlo[2]), o_c[db * 2 + 0][2]);
        o_c[db * 2 + 0][3] = fmaf(psc1, static_cast<float>(dlo[3]), o_c[db * 2 + 0][3]);
        o_c[db * 2 + 1][0] = fmaf(psc0, static_cast<float>(dhi[0]), o_c[db * 2 + 1][0]);
        o_c[db * 2 + 1][1] = fmaf(psc0, static_cast<float>(dhi[1]), o_c[db * 2 + 1][1]);
        o_c[db * 2 + 1][2] = fmaf(psc1, static_cast<float>(dhi[2]), o_c[db * 2 + 1][2]);
        o_c[db * 2 + 1][3] = fmaf(psc1, static_cast<float>(dhi[3]), o_c[db * 2 + 1][3]);
      }
    }
    if (kb + 64 < wg_t_end) __syncthreads();
  }

  __syncthreads();
  if (!active_wave) return;
  const int32_t d4 = lane << 2;
  const int32_t c0 = tid4 * 2;
  const float inv0 = (l_lo > 0.0f) ? muse_rcpf(l_lo) : 0.0f;
  const float inv1 = (l_hi > 0.0f) ? muse_rcpf(l_hi) : 0.0f;
  for (int32_t r = 0; r < q_cnt; ++r) {
    if (gid == r) {
#pragma unroll
      for (int32_t t = 0; t < 16; ++t) {
        sh.main_buf.kv.ko.o_f32[wave][t * 8 + c0 + 0] = o_c[t][0] * inv0;
        sh.main_buf.kv.ko.o_f32[wave][t * 8 + c0 + 1] = o_c[t][1] * inv0;
      }
    } else if (gid + 8 == r) {
#pragma unroll
      for (int32_t t = 0; t < 16; ++t) {
        sh.main_buf.kv.ko.o_f32[wave][t * 8 + c0 + 0] = o_c[t][2] * inv1;
        sh.main_buf.kv.ko.o_f32[wave][t * 8 + c0 + 1] = o_c[t][3] * inv1;
      }
    }
    __syncwarp();
    float4 ov = *reinterpret_cast<const float4*>(&sh.main_buf.kv.ko.o_f32[wave][d4]);
    tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true,
                                     tq_kv::dev_fwht_kv_salt(salt_layer, kvh));
    const int32_t r_abs = q_base + r;
    const size_t base = static_cast<size_t>(r_abs) * stride + qdim + static_cast<size_t>(qh) * 128u + d4;
    const float4 gv = *reinterpret_cast<const float4*>(qkvg + base);
    const size_t o_off = static_cast<size_t>(r_abs) * qdim + static_cast<size_t>(qh) * 128u + d4;
    const float v0 = ov.x * muse_rcpf(1.0f + muse_exp2f(-gv.x * kMuseLog2e));
    const float v1 = ov.y * muse_rcpf(1.0f + muse_exp2f(-gv.y * kMuseLog2e));
    const float v2 = ov.z * muse_rcpf(1.0f + muse_exp2f(-gv.z * kMuseLog2e));
    const float v3 = ov.w * muse_rcpf(1.0f + muse_exp2f(-gv.w * kMuseLog2e));
    emit_head(r_abs, qh, qdim, n_heads, lane, d4, make_float4(v0, v1, v2, v3));
  }
#else
  // AMD RDNA3.5/RDNA4 (gfx1151/gfx1201): 31,616 B LDS (2 WGs/CU = 16 waves/CU),
  // coalesced global_load_b128 for K & V, double-buffered prefetch, 2-stage butterfly
  // V transpose (0 ds_store_b8), zero-LDS DPP row16 reductions (17 vs 121 ds_bpermute),
  // 1-insn v_exp_f32 (0 v_ldexp), and 2 WG barriers per 32-token tile.
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  __shared__ union {
    uint32_t q_i8[8][16][33];
    float o_f32[8][128];
  } q_or_o;
  __shared__ uint32_t k_i8[32][33];
  __shared__ uint32_t vt_i8[128][9];
  __shared__ uint32_t p_u8[8][16][9];
  __shared__ float q_sc[8][16];
  __shared__ float k_sc[32];
  __shared__ float v_sc[32];
  __shared__ float p_sc[8][16];

  for (int32_t r = 0; r < 16; ++r) {
    if (active_wave && r < q_cnt) {
      const float* qp = qkvg + static_cast<size_t>(q_base + r) * stride + static_cast<size_t>(qh) * 128u;
      const float4 qv = *reinterpret_cast<const float4*>(qp + lane * 4);
      float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
      amax = muse_dpp_row16_max(amax);
      amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
      const float d = amax * (1.0f / 127.0f) * scale_log2e;
      const float id = (amax > 0.0f) ? (127.0f * muse_rcpf(amax)) : 0.0f;
      const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.x * id))))));
      const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.y * id))))));
      const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.z * id))))));
      const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.w * id))))));
      q_or_o.q_i8[wave][r][lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
      if (lane == 0) q_sc[wave][r] = d;
    } else {
      q_or_o.q_i8[wave][r][lane] = 0u;
      if (lane == 0) q_sc[wave][r] = 0.0f;
    }
  }
  __syncthreads();

  f32_vec8_t o_acc[8];
#pragma unroll
  for (int32_t db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_cur[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float l_cur[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const bool is_v_ldr = (tid >= 128);
  const int32_t lt = tid & 127;
  const int32_t l_tok = lt >> 2;
  const int32_t l_seg = lt & 3;
  const int32_t l_tg = l_tok >> 2;
  const int32_t l_t4 = l_tok & 3;
  const size_t my_row_bytes = (!is_v_ldr && kIsKTq8) ? k_row_bytes : row_bytes;
  const size_t pay_off = (!is_v_ldr && kIsKTq8)
      ? (static_cast<size_t>(kvh) * 128u + static_cast<size_t>(l_seg) * 32u)
      : (static_cast<size_t>(kvh) * 64u + static_cast<size_t>(l_seg) * 16u);
  const uint8_t* my_cache = is_v_ldr ? v_cache : k_cache;
  const int32_t sc_tok = tid & 31;
  const bool is_v_sc = (tid >= 32);
  const uint8_t* sc_ptr = is_v_sc ? v_cache : k_cache;
  const size_t my_sc_row_bytes = (!is_v_sc && kIsKTq8) ? k_row_bytes : row_bytes;
  const size_t my_sc_off = (!is_v_sc && kIsKTq8) ? k_sc_off : sc_off;
  const int32_t pw = l16 >> 2;
  const bool is_pw = ((l16 & 3) == 0);

  uint4 pf_pk = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_pk2 = make_uint4(0u, 0u, 0u, 0u);
  uint16_t pf_sr = 0u;
  auto load_one = [&](int32_t kb, uint4& pk, uint4& pk2, uint16_t& sr) __attribute__((always_inline)) {
    const int32_t t_cnt = min(32, wg_t_end - kb);
    const bool fi = (q_cnt == 16) && (kb >= ts_max) && (kb + 32 <= te_min);
    if (fi || l_tok < t_cnt) {
      const int32_t slot_t = muse_fa2_ring_slot_fast(kb + l_tok, swa_ring_cap, has_ring);
      const uint8_t* lp = my_cache + static_cast<size_t>(slot_t) * my_row_bytes + pay_off;
      pk = *reinterpret_cast<const uint4*>(lp);
      if constexpr (kIsKTq8) {
        if (!is_v_ldr) pk2 = *reinterpret_cast<const uint4*>(lp + 16u);
      }
    } else {
      pk = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (kIsKTq8) pk2 = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 64 && (fi || sc_tok < t_cnt)) {
      const int32_t slot_s = muse_fa2_ring_slot_fast(kb + sc_tok, swa_ring_cap, has_ring);
      sr = *reinterpret_cast<const uint16_t*>(sc_ptr + static_cast<size_t>(slot_s) * my_sc_row_bytes + my_sc_off);
    } else {
      sr = 0u;
    }
  };
  auto store_one = [&](const uint4& w, const uint4& w2, uint16_t sr) __attribute__((always_inline)) {
    uint32_t u0, u1;
    if (!is_v_ldr) {
      if constexpr (kIsKTq8) {
        k_i8[l_tok][l_seg * 8 + 0] = w.x;  k_i8[l_tok][l_seg * 8 + 1] = w.y;
        k_i8[l_tok][l_seg * 8 + 2] = w.z;  k_i8[l_tok][l_seg * 8 + 3] = w.w;
        k_i8[l_tok][l_seg * 8 + 4] = w2.x; k_i8[l_tok][l_seg * 8 + 5] = w2.y;
        k_i8[l_tok][l_seg * 8 + 6] = w2.z; k_i8[l_tok][l_seg * 8 + 7] = w2.w;
      } else {
        muse_unpack_tq4x8_i8x2(w.x, u0, u1); k_i8[l_tok][l_seg * 8 + 0] = u0; k_i8[l_tok][l_seg * 8 + 1] = u1;
        muse_unpack_tq4x8_i8x2(w.y, u0, u1); k_i8[l_tok][l_seg * 8 + 2] = u0; k_i8[l_tok][l_seg * 8 + 3] = u1;
        muse_unpack_tq4x8_i8x2(w.z, u0, u1); k_i8[l_tok][l_seg * 8 + 4] = u0; k_i8[l_tok][l_seg * 8 + 5] = u1;
        muse_unpack_tq4x8_i8x2(w.w, u0, u1); k_i8[l_tok][l_seg * 8 + 6] = u0; k_i8[l_tok][l_seg * 8 + 7] = u1;
      }
    } else {
      muse_unpack_tq4x8_i8x2(w.x, u0, u1);
      vt_i8[l_seg * 32 +  0 + l_t4][l_tg] = muse_xpose_4x4_t4(u0, l_t4);
      vt_i8[l_seg * 32 +  4 + l_t4][l_tg] = muse_xpose_4x4_t4(u1, l_t4);
      muse_unpack_tq4x8_i8x2(w.y, u0, u1);
      vt_i8[l_seg * 32 +  8 + l_t4][l_tg] = muse_xpose_4x4_t4(u0, l_t4);
      vt_i8[l_seg * 32 + 12 + l_t4][l_tg] = muse_xpose_4x4_t4(u1, l_t4);
      muse_unpack_tq4x8_i8x2(w.z, u0, u1);
      vt_i8[l_seg * 32 + 16 + l_t4][l_tg] = muse_xpose_4x4_t4(u0, l_t4);
      vt_i8[l_seg * 32 + 20 + l_t4][l_tg] = muse_xpose_4x4_t4(u1, l_t4);
      muse_unpack_tq4x8_i8x2(w.w, u0, u1);
      vt_i8[l_seg * 32 + 24 + l_t4][l_tg] = muse_xpose_4x4_t4(u0, l_t4);
      vt_i8[l_seg * 32 + 28 + l_t4][l_tg] = muse_xpose_4x4_t4(u1, l_t4);
    }
    if (tid < 32) k_sc[sc_tok] = kIsKTq8 ? dev_f16_to_f32(sr) : (dev_f16_to_f32(sr) * kMuseTq4I8Scale);
    else if (tid < 64) v_sc[sc_tok] = dev_f16_to_f32(sr) * kMuseTq4I8Scale;
  };

  if (wg_t_start < wg_t_end) load_one(wg_t_start, pf_pk, pf_pk2, pf_sr);

  for (int32_t kb = wg_t_start; kb < wg_t_end; kb += 32) {
    const bool full_interior = (q_cnt == 16) && (kb >= ts_max) && (kb + 32 <= te_min);
    const int32_t t_cnt = min(32, wg_t_end - kb);
    store_one(pf_pk, pf_pk2, pf_sr);
    __syncthreads();
    if (kb + 32 < wg_t_end) load_one(kb + 32, pf_pk, pf_pk2, pf_sr);

    if (active_wave) {
      i32_vec8_t s0 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t s1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int32_t ks = 0; ks < 8; ++ks) {
        const int32_t xk = ks * 4;
        const i32_vec4_t qa = {static_cast<int32_t>(q_or_o.q_i8[wave][l16][xk + 0]),
                               static_cast<int32_t>(q_or_o.q_i8[wave][l16][xk + 1]),
                               static_cast<int32_t>(q_or_o.q_i8[wave][l16][xk + 2]),
                               static_cast<int32_t>(q_or_o.q_i8[wave][l16][xk + 3])};
        const i32_vec4_t kb0 = {static_cast<int32_t>(k_i8[l16][xk + 0]),
                                static_cast<int32_t>(k_i8[l16][xk + 1]),
                                static_cast<int32_t>(k_i8[l16][xk + 2]),
                                static_cast<int32_t>(k_i8[l16][xk + 3])};
        const i32_vec4_t kb1 = {static_cast<int32_t>(k_i8[16 + l16][xk + 0]),
                                static_cast<int32_t>(k_i8[16 + l16][xk + 1]),
                                static_cast<int32_t>(k_i8[16 + l16][xk + 2]),
                                static_cast<int32_t>(k_i8[16 + l16][xk + 3])};
        s0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(qa, kb0, s0);
        s1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(qa, kb1, s1);
      }
      const float ksc0 = k_sc[l16], ksc1 = k_sc[16 + l16];
      const float vsc0 = v_sc[l16], vsc1 = v_sc[16 + l16];
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t r_local = kps::keel::gpu_compat::wmma_row_off(lhi, k);
        const float qsc = q_sc[wave][r_local];
        bool v0, v1;
        if (full_interior) {
          v0 = true; v1 = true;
        } else {
          const int32_t q_pos = pos0 + q_base + r_local;
          const int32_t ts = (swa_window > 0 && (q_pos + 1) > swa_window) ? (q_pos + 1 - swa_window) : 0;
          const int32_t te = q_pos + 1;
          const int32_t kp0 = kb + l16;
          const int32_t kp1 = kb + 16 + l16;
          v0 = (r_local < q_cnt) && (l16 < t_cnt) && (kp0 >= ts) && (kp0 < te);
          v1 = (r_local < q_cnt) && (16 + l16 < t_cnt) && (kp1 >= ts) && (kp1 < te);
        }
        const float x0 = v0 ? (static_cast<float>(s0[k]) * (qsc * ksc0)) : -INFINITY;
        const float x1 = v1 ? (static_cast<float>(s1[k]) * (qsc * ksc1)) : -INFINITY;
        float tmax = muse_dpp_row16_max(fmaxf(x0, x1));
        const bool row_valid = full_interior ? true : isfinite(tmax);
        const float m_prev = m_cur[k];
        if (row_valid) {
          const bool gt = (tmax > m_prev);
          const float m_new = gt ? tmax : m_prev;
          const float p0 = v0 ? muse_exp2f(x0 - m_new) : 0.0f;
          const float p1 = v1 ? muse_exp2f(x1 - m_new) : 0.0f;
          float psum = muse_dpp_row16_sum(p0 + p1);
          const float pt0 = p0 * vsc0, pt1 = p1 * vsc1;
          float pt_max = muse_dpp_row16_max(fmaxf(pt0, pt1));
          m_cur[k] = m_new;
          if (gt && l_cur[k] > 0.0f) {
            const float alpha = muse_exp2f(m_prev - m_new);
            l_cur[k] = l_cur[k] * alpha + psum;
#pragma unroll
            for (int32_t db = 0; db < 8; ++db) o_acc[db][k] *= alpha;
          } else {
            l_cur[k] += psum;
          }
          if (l16 == 0) p_sc[wave][r_local] = pt_max * (1.0f / 255.0f);
          const float inv_pt = (pt_max > 0.0f) ? (255.0f * muse_rcpf(pt_max)) : 0.0f;
          const uint32_t pk0 = muse_dpp_pack4_u8(static_cast<uint32_t>(min(255, max(0, __float2int_rn(pt0 * inv_pt)))));
          const uint32_t pk1 = muse_dpp_pack4_u8(static_cast<uint32_t>(min(255, max(0, __float2int_rn(pt1 * inv_pt)))));
          if (is_pw) {
            p_u8[wave][r_local][pw] = pk0;
            p_u8[wave][r_local][pw + 4] = pk1;
          }
        } else {
          if (l16 == 0) p_sc[wave][r_local] = 0.0f;
          if (is_pw) {
            p_u8[wave][r_local][pw] = 0u;
            p_u8[wave][r_local][pw + 4] = 0u;
          }
        }
      }
      kps::keel::gpu_compat::wait_lds();
      const i32_vec4_t pa0 = {static_cast<int32_t>(p_u8[wave][l16][0]), static_cast<int32_t>(p_u8[wave][l16][1]),
                              static_cast<int32_t>(p_u8[wave][l16][2]), static_cast<int32_t>(p_u8[wave][l16][3])};
      const i32_vec4_t pa1 = {static_cast<int32_t>(p_u8[wave][l16][4]), static_cast<int32_t>(p_u8[wave][l16][5]),
                              static_cast<int32_t>(p_u8[wave][l16][6]), static_cast<int32_t>(p_u8[wave][l16][7])};
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        const int32_t d = db * 16 + l16;
        const i32_vec4_t vb0 = {static_cast<int32_t>(vt_i8[d][0]), static_cast<int32_t>(vt_i8[d][1]),
                                static_cast<int32_t>(vt_i8[d][2]), static_cast<int32_t>(vt_i8[d][3])};
        const i32_vec4_t vb1 = {static_cast<int32_t>(vt_i8[d][4]), static_cast<int32_t>(vt_i8[d][5]),
                                static_cast<int32_t>(vt_i8[d][6]), static_cast<int32_t>(vt_i8[d][7])};
        i32_vec8_t dpv = {0, 0, 0, 0, 0, 0, 0, 0};
        dpv = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<false, true, false>(pa0, vb0, dpv);
        dpv = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<false, true, false>(pa1, vb1, dpv);
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          o_acc[db][k] = fmaf(p_sc[wave][kps::keel::gpu_compat::wmma_row_off(lhi, k)], static_cast<float>(dpv[k]), o_acc[db][k]);
        }
      }
    }
    if (kb + 32 < wg_t_end) __syncthreads();
  }

  __syncthreads();
  if (!active_wave) return;
  const int32_t d4 = lane << 2;
  for (int32_t r = 0; r < q_cnt; ++r) {
    const int32_t k = kps::keel::gpu_compat::wmma_row_k(r);
    if (lhi == kps::keel::gpu_compat::wmma_row_lhi(r)) {
      const float inv_l = (l_cur[k] > 0.0f) ? muse_rcpf(l_cur[k]) : 0.0f;
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        q_or_o.o_f32[wave][db * 16 + l16] = o_acc[db][k] * inv_l;
      }
    }
    kps::keel::gpu_compat::wait_lds();
    float4 ov = *reinterpret_cast<const float4*>(&q_or_o.o_f32[wave][d4]);
    asm volatile("" ::: "memory");
    tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true,
                                     tq_kv::dev_fwht_kv_salt(salt_layer, kvh));
    const int32_t r_abs = q_base + r;
    const size_t base = static_cast<size_t>(r_abs) * stride + qdim + static_cast<size_t>(qh) * 128u + d4;
    const float4 gv = *reinterpret_cast<const float4*>(qkvg + base);
    const size_t o_off = static_cast<size_t>(r_abs) * qdim + static_cast<size_t>(qh) * 128u + d4;
    const float v0 = ov.x * muse_rcpf(1.0f + muse_exp2f(-gv.x * kMuseLog2e));
    const float v1 = ov.y * muse_rcpf(1.0f + muse_exp2f(-gv.y * kMuseLog2e));
    const float v2 = ov.z * muse_rcpf(1.0f + muse_exp2f(-gv.z * kMuseLog2e));
    const float v3 = ov.w * muse_rcpf(1.0f + muse_exp2f(-gv.w * kMuseLog2e));
    emit_head(r_abs, qh, qdim, n_heads, lane, d4, make_float4(v0, v1, v2, v3));
  }
#endif
}

extern "C" __global__ void __launch_bounds__(256) k_muse_gqa16_prefill_fa2_tq4_w8(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t salt_layer) {
  muse_gqa16_prefill_fa2_tq4_w8_impl<false>(
      qkvg, k_cache, v_cache, pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes,
      salt_layer,
      [&](int32_t r_abs, int32_t qh, int32_t qdim, int32_t /*n_heads*/, int32_t /*lane*/, int32_t d4, float4 v) __attribute__((always_inline)) {
        const size_t o_off = static_cast<size_t>(r_abs) * qdim + static_cast<size_t>(qh) * 128u + d4;
        out_f32[o_off + 0] = v.x; out_f32[o_off + 1] = v.y; out_f32[o_off + 2] = v.z; out_f32[o_off + 3] = v.w;
        if (out_f16) {
          out_f16[o_off + 0] = dev_f32_to_f16(v.x); out_f16[o_off + 1] = dev_f32_to_f16(v.y);
          out_f16[o_off + 2] = dev_f32_to_f16(v.z); out_f16[o_off + 3] = dev_f32_to_f16(v.w);
        }
        if (out_bf16) {
          out_bf16[o_off + 0] = dev_f32_to_bf16_rn(v.x); out_bf16[o_off + 1] = dev_f32_to_bf16_rn(v.y);
          out_bf16[o_off + 2] = dev_f32_to_bf16_rn(v.z); out_bf16[o_off + 3] = dev_f32_to_bf16_rn(v.w);
        }
      });
}

extern "C" __global__ void __launch_bounds__(256) k_muse_gqa16_prefill_fa2_tq8k_w8(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t salt_layer) {
  muse_gqa16_prefill_fa2_tq4_w8_impl<true>(
      qkvg, k_cache, v_cache, pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes,
      salt_layer,
      [&](int32_t r_abs, int32_t qh, int32_t qdim, int32_t /*n_heads*/, int32_t /*lane*/, int32_t d4, float4 v) __attribute__((always_inline)) {
        const size_t o_off = static_cast<size_t>(r_abs) * qdim + static_cast<size_t>(qh) * 128u + d4;
        out_f32[o_off + 0] = v.x; out_f32[o_off + 1] = v.y; out_f32[o_off + 2] = v.z; out_f32[o_off + 3] = v.w;
        if (out_f16) {
          out_f16[o_off + 0] = dev_f32_to_f16(v.x); out_f16[o_off + 1] = dev_f32_to_f16(v.y);
          out_f16[o_off + 2] = dev_f32_to_f16(v.z); out_f16[o_off + 3] = dev_f32_to_f16(v.w);
        }
        if (out_bf16) {
          out_bf16[o_off + 0] = dev_f32_to_bf16_rn(v.x); out_bf16[o_off + 1] = dev_f32_to_bf16_rn(v.y);
          out_bf16[o_off + 2] = dev_f32_to_bf16_rn(v.z); out_bf16[o_off + 3] = dev_f32_to_bf16_rn(v.w);
        }
      });
}

// Fused 8-wave TQ4/TQ8K KV prefill FA2 -> block-32 Q8_1 epilogue (0 extra LDS, 0 barriers, bit-exact).
template <bool kIsKTq8>
__device__ __forceinline__ void muse_gqa16_prefill_fa2_tq_w8_q8_1_entry(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t salt_layer) noexcept {
  muse_gqa16_prefill_fa2_tq4_w8_impl<kIsKTq8>(
      qkvg, k_cache, v_cache, pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes,
      salt_layer,
      [&](int32_t r_abs, int32_t qh, int32_t qdim, int32_t /*n_heads*/, int32_t lane, int32_t /*d4*/, float4 v) __attribute__((always_inline)) {
        muse_quant_q8_block32_x4_wave32(v, lane, out_qs, out_qd, r_abs, qh, qdim);
      });
}

extern "C" __global__ void __launch_bounds__(256) k_muse_gqa16_prefill_fa2_tq4_w8_q8_1(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t salt_layer) {
  muse_gqa16_prefill_fa2_tq_w8_q8_1_entry<false>(
      qkvg, k_cache, v_cache, out_qs, out_qd, pos0, M, n_heads, n_kv, head_dim,
      swa_window, swa_ring_cap, tq4_row_bytes, salt_layer);
}

extern "C" __global__ void __launch_bounds__(256) k_muse_gqa16_prefill_fa2_tq8k_w8_q8_1(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t salt_layer) {
  muse_gqa16_prefill_fa2_tq_w8_q8_1_entry<true>(
      qkvg, k_cache, v_cache, out_qs, out_qd, pos0, M, n_heads, n_kv, head_dim,
      swa_window, swa_ring_cap, tq4_row_bytes, salt_layer);
}

// Shared Wave32 helper: applies orthogonal FWHT-128 and packs signed int4 [-7..+7]
// in contiguous 4-dim-per-lane order (lane * 4 .. lane * 4 + 3 -> uint16_t at out_q4 + lane * 2).
__device__ __forceinline__ void muse_fwht128_pack_s4_wave32(
    float4 v,
    int32_t lane,
    float clip,
    uint8_t* __restrict__ out_q4,
    float* __restrict__ out_d) noexcept {
  tq_kv::dev_fwht128_wave32_contig(v, lane, /*inverse=*/false);
  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  amax = muse_wave_max(amax);
  const float eff_clip = (clip > 0.0f) ? clip : 1.0f;
  const float range = amax * eff_clip;
  const float d = range * (1.0f / 7.0f);
  const float inv = (range > 1e-30f) ? (7.0f / range) : 0.0f;
  const uint32_t q0 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v.x * inv)))) & 0xFu;
  const uint32_t q1 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v.y * inv)))) & 0xFu;
  const uint32_t q2 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v.z * inv)))) & 0xFu;
  const uint32_t q3 = static_cast<uint32_t>(max(-7, min(7, __float2int_rn(v.w * inv)))) & 0xFu;
  *reinterpret_cast<uint16_t*>(out_q4 + static_cast<size_t>(lane) * 2u) =
      static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
  if (lane == 0) *out_d = d;
}

// Offline GPU shadow packer: Mxfp4Soa [N, K] (K % 128 == 0) -> Had128+g128 signed int4 + FP32 scale.
// Grid: (K / 128, (N + 7) / 8, 1), Block: 256 (8 wave32s, 1 wave per (row, 128-dim group)).
extern "C" __global__ void __launch_bounds__(256) k_muse_pack_mxfp4_had128_q4(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    uint8_t* __restrict__ out_q4,
    float* __restrict__ out_d,
    int32_t N,
    int32_t K,
    float clip) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n_grp = K >> 7;
  const int32_t g = static_cast<int32_t>(blockIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y) * 8 + wave;
  if (g >= n_grp || row >= N) return;

  const size_t q_off = static_cast<size_t>(row) * static_cast<size_t>(K >> 1) +
                       static_cast<size_t>(g) * 64u;
  const uint16_t pk4 = *reinterpret_cast<const uint16_t*>(w_qs + q_off + static_cast<size_t>(lane) * 2u);
  const uint32_t i8x4 = muse_unpack_mxfp4x4_i8(pk4);
  const int32_t sub_blk = g * 4 + (lane >> 3);
  const float sc = dev_mxfp4_half_scale(w_sc[static_cast<size_t>(row) * sc_stride + sub_blk]);
  const float4 v = make_float4(
      static_cast<float>(static_cast<int8_t>(i8x4 & 0xFFu)) * sc,
      static_cast<float>(static_cast<int8_t>((i8x4 >> 8u) & 0xFFu)) * sc,
      static_cast<float>(static_cast<int8_t>((i8x4 >> 16u) & 0xFFu)) * sc,
      static_cast<float>(static_cast<int8_t>((i8x4 >> 24u) & 0xFFu)) * sc);
  muse_fwht128_pack_s4_wave32(
      v, lane, clip, out_q4 + q_off, out_d + static_cast<size_t>(row) * n_grp + g);
}

// Offline/streaming GPU shadow packer: Q8_0 SoA [N, K] (K % 128 == 0) -> Had128+g128 signed int4 + FP32 scale.
// Grid: (K / 128, (N + 7) / 8, 1), Block: 256 (8 wave32s, 1 wave per (row, 128-dim group)).
extern "C" __global__ void __launch_bounds__(256) k_muse_pack_q8_had128_q4(
    const int8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t sc_stride,
    uint8_t* __restrict__ out_q4,
    float* __restrict__ out_d,
    int32_t N,
    int32_t K,
    float clip) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n_grp = K >> 7;
  const int32_t g = static_cast<int32_t>(blockIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y) * 8 + wave;
  if (g >= n_grp || row >= N) return;

  const size_t q8_off = static_cast<size_t>(row) * static_cast<size_t>(K) +
                        static_cast<size_t>(g) * 128u + static_cast<size_t>(lane) * 4u;
  const uint32_t i8x4 = *reinterpret_cast<const uint32_t*>(w_qs + q8_off);
  const int32_t sub_blk = g * 4 + (lane >> 3);
  const float sc = dev_f16_to_f32(w_d[static_cast<size_t>(row) * sc_stride + sub_blk]);
  const float4 v = make_float4(
      static_cast<float>(static_cast<int8_t>(i8x4 & 0xFFu)) * sc,
      static_cast<float>(static_cast<int8_t>((i8x4 >> 8u) & 0xFFu)) * sc,
      static_cast<float>(static_cast<int8_t>((i8x4 >> 16u) & 0xFFu)) * sc,
      static_cast<float>(static_cast<int8_t>((i8x4 >> 24u) & 0xFFu)) * sc);
  const size_t q4_off = static_cast<size_t>(row) * static_cast<size_t>(K >> 1) +
                        static_cast<size_t>(g) * 64u;
  muse_fwht128_pack_s4_wave32(
      v, lane, clip, out_q4 + q4_off, out_d + static_cast<size_t>(row) * n_grp + g);
}

// Activation quantizer: F32 [M, K] (K % 128 == 0) -> Had128+g128 signed int4 + FP32 scale.
// Grid: (((K / 128) + 7) / 8, M, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_quant_x_had128_q4(
    const float* __restrict__ x,
    uint8_t* __restrict__ out_q4,
    float* __restrict__ out_d,
    int32_t M,
    int32_t K,
    float clip) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n_grp = K >> 7;
  const int32_t g = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || g >= n_grp) return;

  const size_t x_off = static_cast<size_t>(m) * K + static_cast<size_t>(g) * 128u + static_cast<size_t>(lane) * 4u;
  const float4 v = *reinterpret_cast<const float4*>(x + x_off);
  const size_t q_off = static_cast<size_t>(m) * static_cast<size_t>(K >> 1) + static_cast<size_t>(g) * 64u;
  muse_fwht128_pack_s4_wave32(
      v, lane, clip, out_q4 + q_off, out_d + static_cast<size_t>(m) * n_grp + g);
}

// Fused SwiGLU + Had128+g128 signed int4 quantizer: gu[M, 2*H] (H % 128 == 0).
// Grid: (((H / 128) + 7) / 8, M, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_swiglu_had128_q4(
    const float* __restrict__ gu,
    float* __restrict__ out_f32,   // nullable [M, H]
    uint8_t* __restrict__ out_q4,
    float* __restrict__ out_d,
    int32_t M,
    int32_t H,
    float clip) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n_grp = H >> 7;
  const int32_t g = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || g >= n_grp) return;

  const size_t col = static_cast<size_t>(g) * 128u + static_cast<size_t>(lane) * 4u;
  const float* row = gu + static_cast<size_t>(m) * (2 * H);
  const float4 gt = *reinterpret_cast<const float4*>(row + col);
  const float4 up = *reinterpret_cast<const float4*>(row + H + col);
  const float4 v = make_float4(
      muse_silu(gt.x) * up.x,
      muse_silu(gt.y) * up.y,
      muse_silu(gt.z) * up.z,
      muse_silu(gt.w) * up.w);
  if (out_f32) {
    *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * H + col) = v;
  }
  const size_t q_off = static_cast<size_t>(m) * static_cast<size_t>(H >> 1) + static_cast<size_t>(g) * 64u;
  muse_fwht128_pack_s4_wave32(
      v, lane, clip, out_q4 + q_off, out_d + static_cast<size_t>(m) * n_grp + g);
}

// House Had128+g128 INT4 Tensor Core GEMM (64x128x128 tile for high occupancy).
//   - CUDA: mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 + STAGES=3 cp.async + ldmatrix.x4 (38.25 KiB SMEM)
//   - AMD:  v_wmma_i32_16x16x16_iu4_w32 + padded LDS prefetch (15.75 KiB LDS, <=120 VGPRs)
// Grid: ((N + 127) / 128, (M + 63) / 64, 1), Block: 256.
#if defined(__CUDACC__)
extern "C" __global__ void __launch_bounds__(256, 2) k_muse_mxfp4_wmma128x128_iu4(
#else
extern "C" __global__ void __launch_bounds__(256) k_muse_mxfp4_wmma128x128_iu4(
#endif
    const uint8_t* __restrict__ w_q4,
    const float* __restrict__ w_q4d,
    const uint8_t* __restrict__ x_q4,
    const float* __restrict__ x_q4d,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  constexpr int32_t kGroupN = 16;
  const int32_t n_tiles_n = static_cast<int32_t>(gridDim.x);
  const int32_t n_tiles_m = static_cast<int32_t>(gridDim.y);
  const int32_t lin = static_cast<int32_t>(blockIdx.y) * n_tiles_n + static_cast<int32_t>(blockIdx.x);
  const int32_t super_n_size = n_tiles_m * kGroupN;
  const int32_t g_idx = lin / super_n_size;
  const int32_t rem = lin - g_idx * super_n_size;
  const int32_t gn_start = g_idx * kGroupN;
  const int32_t gn_len = min(kGroupN, n_tiles_n - gn_start);
  const int32_t m_tile = rem / gn_len;
  const int32_t n_tile = gn_start + (rem - m_tile * gn_len);

  const int32_t tile_m = m_tile * 64;
  const int32_t tile_n = n_tile * 128;
  if (tile_m >= M || tile_n >= N) return;

#if defined(__CUDACC__)
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  // 2x4 warps -> 32x32 per warp (2x4 m16n8 tiles -> only 32 acc + 32 iacc regs!).
  const int32_t wm = (wave >> 2) * 32;  // 0, 32
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96
  const int32_t n_grp = K >> 7;
  const size_t row_bytes = static_cast<size_t>(K >> 1);

  constexpr int32_t kStages = 3;
  // Raw 36 KiB buffer shared cleanly by sA/sB during the K-loop and sY (64x128 FP32 = 32 KiB) in the epilogue.
  __shared__ alignas(16) uint8_t smem_ab[kStages * (64 + 128) * 4 * sizeof(uint4)];
  __shared__ alignas(16) float sAd4[2][64][4];
  __shared__ alignas(16) float sBd4[2][128][4];
  uint4 (*const sA)[64][4] = reinterpret_cast<uint4(*)[64][4]>(smem_ab);
  uint4 (*const sB)[128][4] = reinterpret_cast<uint4(*)[128][4]>(smem_ab + kStages * 64 * 4 * sizeof(uint4));

  const int32_t ar = tid >> 2;  // 0..63
  const int32_t ac = tid & 3;   // 0..3
  const int32_t sw_a0 = ac ^ (ar & 3);
  const int32_t sw_a1 = ac ^ ((64 + ar) & 3);
  const bool full_fast = (tile_m + 64 <= M) && (tile_n + 128 <= N) && ((n_grp & 3) == 0) &&
                         (((reinterpret_cast<uintptr_t>(x_q4d) | reinterpret_cast<uintptr_t>(w_q4d)) & 15u) == 0u);

  float acc[2][4][4];
#pragma unroll
  for (int32_t m = 0; m < 2; ++m) {
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      acc[m][t][0] = 0.f; acc[m][t][1] = 0.f; acc[m][t][2] = 0.f; acc[m][t][3] = 0.f;
    }
  }

  auto run_k_loop = [&](auto full_fast_tag) __attribute__((always_inline)) {
    constexpr bool kFullFast = (sizeof(full_fast_tag) == 1);
    const bool valid_x0 = kFullFast ? true : (tile_m + ar < M);
    const bool valid_w0 = kFullFast ? true : (tile_n + ar < N);
    const bool valid_w1 = kFullFast ? true : (tile_n + 64 + ar < N);
    const uint8_t* x_ptr0 = valid_x0 ? (x_q4 + static_cast<size_t>(tile_m + ar) * row_bytes + (ac << 4)) : x_q4;
    const uint8_t* w_ptr0 = valid_w0 ? (w_q4 + static_cast<size_t>(tile_n + ar) * row_bytes + (ac << 4)) : w_q4;
    const uint8_t* w_ptr1 = valid_w1 ? (w_q4 + static_cast<size_t>(tile_n + 64 + ar) * row_bytes + (ac << 4)) : w_q4;
    const bool valid_xd = (tid < 64) && (kFullFast || (tile_m + tid < M));
    const bool valid_wd = (tid >= 128) && (kFullFast || (tile_n + (tid - 128) < N));
    const float* xd_ptr = valid_xd ? (x_q4d + static_cast<size_t>(tile_m + tid) * n_grp) : x_q4d;
    const float* wd_ptr = valid_wd ? (w_q4d + static_cast<size_t>(tile_n + (tid - 128)) * n_grp) : w_q4d;

    auto issue_grp = [&](int32_t buf, int32_t g) __attribute__((always_inline)) {
      const size_t g_off = static_cast<size_t>(g) * 64u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      muse_cuda_cp_async_16b(&sA[buf][ar][sw_a0], x_ptr0 + g_off, kFullFast ? 16 : (valid_x0 ? 16 : 0));
      muse_cuda_cp_async_16b(&sB[buf][ar][sw_a0], w_ptr0 + g_off, kFullFast ? 16 : (valid_w0 ? 16 : 0));
      muse_cuda_cp_async_16b(&sB[buf][64 + ar][sw_a1], w_ptr1 + g_off, kFullFast ? 16 : (valid_w1 ? 16 : 0));
      const int32_t sb = (g >> 2) & 1;
      if constexpr (kFullFast) {
        if ((g & 3) == 0) {
          if (tid < 64) muse_cuda_cp_async_ca_16b(&sAd4[sb][tid][0], xd_ptr + g, 16);
          else if (tid >= 128) muse_cuda_cp_async_ca_16b(&sBd4[sb][tid - 128][0], wd_ptr + g, 16);
        }
      } else {
        const int32_t sg = g & 3;
        if (tid < 64) muse_cuda_cp_async_ca_4b(&sAd4[sb][tid][sg], xd_ptr + g, valid_xd ? 4 : 0);
        else if (tid >= 128) muse_cuda_cp_async_ca_4b(&sBd4[sb][tid - 128][sg], wd_ptr + g, valid_wd ? 4 : 0);
      }
      muse_cuda_cp_async_commit();
#else
      sA[buf][ar][sw_a0] = valid_x0 ? *reinterpret_cast<const uint4*>(x_ptr0 + g_off) : make_uint4(0u, 0u, 0u, 0u);
      sB[buf][ar][sw_a0] = valid_w0 ? *reinterpret_cast<const uint4*>(w_ptr0 + g_off) : make_uint4(0u, 0u, 0u, 0u);
      sB[buf][64 + ar][sw_a1] = valid_w1 ? *reinterpret_cast<const uint4*>(w_ptr1 + g_off) : make_uint4(0u, 0u, 0u, 0u);
      const int32_t sb = (g >> 2) & 1;
      const int32_t sg = g & 3;
      if (tid < 64) sAd4[sb][tid][sg] = valid_xd ? xd_ptr[g] : 0.f;
      else if (tid >= 128) sBd4[sb][tid - 128][sg] = valid_wd ? wd_ptr[g] : 0.f;
#endif
    };

    if (n_grp > 0) issue_grp(0, 0);
    if (n_grp > 1) issue_grp(1, 1);

#pragma unroll 1
    for (int32_t g = 0; g < n_grp; ++g) {
      const int32_t cur = g % kStages;
      const int32_t sb = (g >> 2) & 1;
      const int32_t sg = g & 3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if (g + 1 < n_grp) muse_cuda_cp_async_wait<1>();
      else muse_cuda_cp_async_wait<0>();
#endif
      __syncthreads();
      if (g + 2 < n_grp) issue_grp((g + 2) % kStages, g + 2);

      int32_t iacc[2][4][4];
#pragma unroll
      for (int32_t m = 0; m < 2; ++m) {
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          iacc[m][t][0] = 0; iacc[m][t][1] = 0; iacc[m][t][2] = 0; iacc[m][t][3] = 0;
        }
      }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#pragma unroll 1
#else
#pragma unroll
#endif
      for (int32_t u = 0; u < 2; ++u) {
        const int32_t row_a0 = wm + (lane & 15);
        const int32_t row_a1 = wm + 16 + (lane & 15);
        const int32_t col_a0 = (u * 2 + (lane >> 4)) ^ (row_a0 & 3);
        const int32_t col_a1 = (u * 2 + (lane >> 4)) ^ (row_a1 & 3);
        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        muse_cuda_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sA[cur][row_a0][col_a0]);
        muse_cuda_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sA[cur][row_a1][col_a1]);
#else
        const int32_t sw_g = gid & 3;
        const int32_t cb0 = (u * 2 + 0) ^ sw_g;
        const int32_t cb1 = (u * 2 + 1) ^ sw_g;
        a0_0 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + gid][cb0])[tid4];
        a1_0 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + gid + 8][cb0])[tid4];
        a2_0 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + gid][cb1])[tid4];
        a3_0 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + gid + 8][cb1])[tid4];
        a0_1 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + 16 + gid][cb0])[tid4];
        a1_1 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + 16 + gid + 8][cb0])[tid4];
        a2_1 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + 16 + gid][cb1])[tid4];
        a3_1 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + 16 + gid + 8][cb1])[tid4];
#endif
#pragma unroll
        for (int32_t p = 0; p < 2; ++p) {
          uint32_t b0_0, b1_0, b0_1, b1_1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
          const int32_t row_b = wn + p * 16 + (lane & 7) + ((lane >> 4) << 3);
          const int32_t col_b = (u * 2 + ((lane >> 3) & 1)) ^ (row_b & 3);
          muse_cuda_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sB[cur][row_b][col_b]);
#else
          const int32_t sw_g = gid & 3;
          const int32_t cb0 = (u * 2 + 0) ^ sw_g;
          const int32_t cb1 = (u * 2 + 1) ^ sw_g;
          const int32_t nr0 = wn + p * 16 + gid;
          b0_0 = reinterpret_cast<const uint32_t*>(&sB[cur][nr0][cb0])[tid4];
          b1_0 = reinterpret_cast<const uint32_t*>(&sB[cur][nr0][cb1])[tid4];
          b0_1 = reinterpret_cast<const uint32_t*>(&sB[cur][nr0 + 8][cb0])[tid4];
          b1_1 = reinterpret_cast<const uint32_t*>(&sB[cur][nr0 + 8][cb1])[tid4];
#endif
          muse_cuda_mma_m16n8k64_s32_s4(iacc[0][p * 2 + 0], a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, iacc[0][p * 2 + 0]);
          muse_cuda_mma_m16n8k64_s32_s4(iacc[1][p * 2 + 0], a0_1, a1_1, a2_1, a3_1, b0_0, b1_0, iacc[1][p * 2 + 0]);
          muse_cuda_mma_m16n8k64_s32_s4(iacc[0][p * 2 + 1], a0_0, a1_0, a2_0, a3_0, b0_1, b1_1, iacc[0][p * 2 + 1]);
          muse_cuda_mma_m16n8k64_s32_s4(iacc[1][p * 2 + 1], a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, iacc[1][p * 2 + 1]);
        }
      }

#pragma unroll
      for (int32_t m = 0; m < 2; ++m) {
        const float ad0 = sAd4[sb][wm + m * 16 + gid][sg];
        const float ad1 = sAd4[sb][wm + m * 16 + gid + 8][sg];
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const float bd0 = sBd4[sb][wn + t * 8 + tid4 * 2 + 0][sg];
          const float bd1 = sBd4[sb][wn + t * 8 + tid4 * 2 + 1][sg];
          acc[m][t][0] = fmaf(ad0 * bd0, static_cast<float>(iacc[m][t][0]), acc[m][t][0]);
          acc[m][t][1] = fmaf(ad0 * bd1, static_cast<float>(iacc[m][t][1]), acc[m][t][1]);
          acc[m][t][2] = fmaf(ad1 * bd0, static_cast<float>(iacc[m][t][2]), acc[m][t][2]);
          acc[m][t][3] = fmaf(ad1 * bd1, static_cast<float>(iacc[m][t][3]), acc[m][t][3]);
        }
      }
    }
  };
  struct BoolTrue { char _[1]; };
  struct BoolFalse { char _[2]; };
  if (full_fast) run_k_loop(BoolTrue{});
  else run_k_loop(BoolFalse{});

  if (tile_m + 64 <= M && tile_n + 128 <= N && ((N & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u)) {
    __syncthreads();
    float* sY = reinterpret_cast<float*>(smem_ab);
#pragma unroll
    for (int32_t m = 0; m < 2; ++m) {
      const int32_t r0 = wm + m * 16 + gid;
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t c0 = wn + t * 8 + tid4 * 2;
        sY[r0 * 128 + c0 + 0] = acc[m][t][0];
        sY[r0 * 128 + c0 + 1] = acc[m][t][1];
        sY[(r0 + 8) * 128 + c0 + 0] = acc[m][t][2];
        sY[(r0 + 8) * 128 + c0 + 1] = acc[m][t][3];
      }
    }
    __syncthreads();
    const int32_t col4 = (tid & 31) * 4;
    const int32_t row0 = tid >> 5;
#pragma unroll
    for (int32_t rr = 0; rr < 64; rr += 8) {
      float4 v = *reinterpret_cast<const float4*>(&sY[(rr + row0) * 128 + col4]);
      float4* dst = reinterpret_cast<float4*>(y + static_cast<size_t>(tile_m + rr + row0) * N + tile_n + col4);
      if (add_res) {
        const float4 prev = *dst;
        v.x += prev.x; v.y += prev.y; v.z += prev.z; v.w += prev.w;
      }
      *dst = v;
    }
  } else {
#pragma unroll
    for (int32_t m = 0; m < 2; ++m) {
      const int32_t om0 = tile_m + wm + m * 16 + gid;
      const int32_t om1 = om0 + 8;
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t on0 = tile_n + wn + t * 8 + tid4 * 2 + 0;
        const int32_t on1 = on0 + 1;
        if (om0 < M) {
          if (on0 < N) { float& dst = y[static_cast<size_t>(om0) * N + on0]; dst = add_res ? (dst + acc[m][t][0]) : acc[m][t][0]; }
          if (on1 < N) { float& dst = y[static_cast<size_t>(om0) * N + on1]; dst = add_res ? (dst + acc[m][t][1]) : acc[m][t][1]; }
        }
        if (om1 < M) {
          if (on0 < N) { float& dst = y[static_cast<size_t>(om1) * N + on0]; dst = add_res ? (dst + acc[m][t][2]) : acc[m][t][2]; }
          if (on1 < N) { float& dst = y[static_cast<size_t>(om1) * N + on1]; dst = add_res ? (dst + acc[m][t][3]) : acc[m][t][3]; }
        }
      }
    }
  }
#else
  using i32_vec2_t = int32_t __attribute__((ext_vector_type(2)));
  using kps::keel::gpu_compat::i32_vec8_t;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  // 2x4 waves -> 32x32 per wave (2x2 tiles -> 32 acc + 16 iacc regs!).
  const int32_t wm = (wave >> 2) * 32;  // 0, 32
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96
  const int32_t n_grp = K >> 7;
  const size_t row_bytes = static_cast<size_t>(K >> 1);

  __shared__ uint4 sA[64][5];
  __shared__ uint4 sB[128][5];
  __shared__ float sAd[64];
  __shared__ float sBd[128];

  const int32_t ar = tid >> 2;  // 0..63
  const int32_t ac = tid & 3;   // 0..3
  const uint8_t* x_ptr0 = (tile_m + ar < M) ? (x_q4 + static_cast<size_t>(tile_m + ar) * row_bytes + (ac << 4)) : nullptr;
  const uint8_t* w_ptr0 = (tile_n + ar < N) ? (w_q4 + static_cast<size_t>(tile_n + ar) * row_bytes + (ac << 4)) : nullptr;
  const uint8_t* w_ptr1 = (tile_n + 64 + ar < N) ? (w_q4 + static_cast<size_t>(tile_n + 64 + ar) * row_bytes + (ac << 4)) : nullptr;
  const float* xd_ptr = (tid < 64 && tile_m + tid < M) ? (x_q4d + static_cast<size_t>(tile_m + tid) * n_grp) : nullptr;
  const float* wd_ptr = (tid >= 128 && tile_n + (tid - 128) < N) ? (w_q4d + static_cast<size_t>(tile_n + (tid - 128)) * n_grp) : nullptr;

  f32_vec8_t acc[2][2];
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
      acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
  }

  uint4 va0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 vb0 = make_uint4(0u, 0u, 0u, 0u), vb1 = make_uint4(0u, 0u, 0u, 0u);
  float vsc = 0.f;
  auto fetch_grp = [&](int32_t g) __attribute__((always_inline)) {
    const size_t g_off = static_cast<size_t>(g) * 64u;
    va0 = x_ptr0 ? *reinterpret_cast<const uint4*>(x_ptr0 + g_off) : make_uint4(0u, 0u, 0u, 0u);
    vb0 = w_ptr0 ? muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(w_ptr0 + g_off)) : make_uint4(0u, 0u, 0u, 0u);
    vb1 = w_ptr1 ? muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(w_ptr1 + g_off)) : make_uint4(0u, 0u, 0u, 0u);
    vsc = (tid < 64) ? (xd_ptr ? xd_ptr[g] : 0.f) : (wd_ptr ? wd_ptr[g] : 0.f);
  };
  if (n_grp > 0) fetch_grp(0);

#pragma unroll 1
  for (int32_t g = 0; g < n_grp; ++g) {
    sA[ar][ac] = va0;
    sB[ar][ac] = vb0;
    sB[64 + ar][ac] = vb1;
    if (tid < 64) sAd[tid] = vsc;
    else if (tid >= 128) sBd[tid - 128] = vsc;
    __syncthreads();
    if (g + 1 < n_grp) fetch_grp(g + 1);
    __builtin_amdgcn_sched_barrier(0);

    const float bd0 = sBd[wn + l16];
    const float bd1 = sBd[wn + 16 + l16];
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      i32_vec8_t ia0 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t ia1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
      for (int32_t u = 0; u < 4; ++u) {
        const uint4 ua = sA[wm + i * 16 + l16][u];
        const uint4 ub0 = sB[wn + l16][u];
        const uint4 ub1 = sB[wn + 16 + l16][u];
        __builtin_amdgcn_sched_barrier(0);
        const i32_vec2_t a_lo = {static_cast<int32_t>(ua.x), static_cast<int32_t>(ua.y)};
        const i32_vec2_t b0_lo = {static_cast<int32_t>(ub0.x), static_cast<int32_t>(ub0.y)};
        const i32_vec2_t b1_lo = {static_cast<int32_t>(ub1.x), static_cast<int32_t>(ub1.y)};
        ia0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a_lo, b0_lo, ia0);
        ia1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a_lo, b1_lo, ia1);
        const i32_vec2_t a_hi = {static_cast<int32_t>(ua.z), static_cast<int32_t>(ua.w)};
        const i32_vec2_t b0_hi = {static_cast<int32_t>(ub0.z), static_cast<int32_t>(ub0.w)};
        const i32_vec2_t b1_hi = {static_cast<int32_t>(ub1.z), static_cast<int32_t>(ub1.w)};
        ia0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a_hi, b0_hi, ia0);
        ia1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu4<true, true, false>(a_hi, b1_hi, ia1);
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const float ad = sAd[wm + i * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k)];
        acc[i][0][k] = fmaf(ad * bd0, static_cast<float>(ia0[k]), acc[i][0][k]);
        acc[i][1][k] = fmaf(ad * bd1, static_cast<float>(ia1[k]), acc[i][1][k]);
      }
    }
    if (g + 1 < n_grp) __syncthreads();
  }

#pragma unroll
  for (int32_t j = 0; j < 2; ++j) {
    const int32_t out_n = tile_n + wn + j * 16 + l16;
    if (out_n >= N) continue;
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t out_m = tile_m + wm + i * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k);
        if (out_m < M) {
          float& dst = y[static_cast<size_t>(out_m) * N + out_n];
          dst = add_res ? (dst + acc[i][j][k]) : acc[i][j][k];
        }
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 11b. Near-Lossless Had128+g256 INT8 Prefill Engine:
//   Applies two orthogonal FWHT-128 blocks per 256-elem group with a single
//   FP32 scale per 256 elems (~0.8-1.0% RMSE vs MXFP4 even with 100x outliers).
//   Eliminates per-tile MXFP4 unpacking and cuts FP32 scale FMAs 8x vs g32.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void muse_fwht128x2_pack_s8_wave32(
    float4 v0,
    float4 v1,
    int32_t lane,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_d) noexcept {
  tq_kv::dev_fwht128_wave32_contig(v0, lane, /*inverse=*/false);
  tq_kv::dev_fwht128_wave32_contig(v1, lane, /*inverse=*/false);
  float amax = fmaxf(
      fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
      fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
  amax = muse_wave_max(amax);
  const float d = amax * (1.0f / 127.0f);
  const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  auto pack4 = [&](float4 v) __attribute__((always_inline)) -> uint32_t {
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v.x * inv))))));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v.y * inv))))));
    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v.z * inv))))));
    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v.w * inv))))));
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
  };
  *reinterpret_cast<uint32_t*>(out_q8 + static_cast<size_t>(lane) * 4u) = pack4(v0);
  *reinterpret_cast<uint32_t*>(out_q8 + 128u + static_cast<size_t>(lane) * 4u) = pack4(v1);
  if (lane == 0) *out_d = d;
}

// Offline GPU shadow packer: Mxfp4Soa [N, K] (K % 256 == 0) -> Had128+g256 INT8 + FP32 scale.
// Grid: (K / 256, (N + 7) / 8, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_pack_mxfp4_had128_q8_g256(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_d,
    int32_t N,
    int32_t K) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n_grp = K >> 8;
  const int32_t g = static_cast<int32_t>(blockIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y) * 8 + wave;
  if (g >= n_grp || row >= N) return;

  auto load_half = [&](int32_t half) __attribute__((always_inline)) -> float4 {
    const int32_t g128 = g * 2 + half;
    const size_t q_off = static_cast<size_t>(row) * static_cast<size_t>(K >> 1) +
                         static_cast<size_t>(g128) * 64u + static_cast<size_t>(lane) * 2u;
    const uint16_t pk4 = *reinterpret_cast<const uint16_t*>(w_qs + q_off);
    const uint32_t i8x4 = muse_unpack_mxfp4x4_i8(pk4);
    const int32_t sub_blk = g128 * 4 + (lane >> 3);
    const float sc = dev_mxfp4_half_scale(w_sc[static_cast<size_t>(row) * sc_stride + sub_blk]);
    return make_float4(
        static_cast<float>(static_cast<int8_t>(i8x4 & 0xFFu)) * sc,
        static_cast<float>(static_cast<int8_t>((i8x4 >> 8u) & 0xFFu)) * sc,
        static_cast<float>(static_cast<int8_t>((i8x4 >> 16u) & 0xFFu)) * sc,
        static_cast<float>(static_cast<int8_t>((i8x4 >> 24u) & 0xFFu)) * sc);
  };
  muse_fwht128x2_pack_s8_wave32(
      load_half(0), load_half(1), lane,
      out_q8 + static_cast<size_t>(row) * K + static_cast<size_t>(g) * 256u,
      out_d + static_cast<size_t>(row) * n_grp + g);
}

// Activation quantizer: F32 [M, K] (K % 256 == 0) -> Had128+g256 INT8 + FP32 scale.
// Grid: (((K / 256) + 7) / 8, M, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_quant_x_had128_q8_g256(
    const float* __restrict__ x,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_d,
    int32_t M,
    int32_t K) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n_grp = K >> 8;
  const int32_t g = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || g >= n_grp) return;

  const size_t x_off = static_cast<size_t>(m) * K + static_cast<size_t>(g) * 256u + static_cast<size_t>(lane) * 4u;
  const float4 v0 = *reinterpret_cast<const float4*>(x + x_off);
  const float4 v1 = *reinterpret_cast<const float4*>(x + x_off + 128u);
  muse_fwht128x2_pack_s8_wave32(
      v0, v1, lane,
      out_q8 + static_cast<size_t>(m) * K + static_cast<size_t>(g) * 256u,
      out_d + static_cast<size_t>(m) * n_grp + g);
}

// Fused SwiGLU + Had128+g256 INT8 quantizer: gu[M, 2*H] (H % 256 == 0).
// Grid: (((H / 256) + 7) / 8, M, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_swiglu_had128_q8_g256(
    const float* __restrict__ gu,
    float* __restrict__ out_f32,   // nullable [M, H]
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_d,
    int32_t M,
    int32_t H) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n_grp = H >> 8;
  const int32_t g = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || g >= n_grp) return;

  const size_t col0 = static_cast<size_t>(g) * 256u + static_cast<size_t>(lane) * 4u;
  const float* row = gu + static_cast<size_t>(m) * (2 * H);
  const float4 gt0 = *reinterpret_cast<const float4*>(row + col0);
  const float4 up0 = *reinterpret_cast<const float4*>(row + H + col0);
  const float4 v0 = make_float4(
      muse_silu(gt0.x) * up0.x, muse_silu(gt0.y) * up0.y,
      muse_silu(gt0.z) * up0.z, muse_silu(gt0.w) * up0.w);
  const float4 gt1 = *reinterpret_cast<const float4*>(row + col0 + 128u);
  const float4 up1 = *reinterpret_cast<const float4*>(row + H + col0 + 128u);
  const float4 v1 = make_float4(
      muse_silu(gt1.x) * up1.x, muse_silu(gt1.y) * up1.y,
      muse_silu(gt1.z) * up1.z, muse_silu(gt1.w) * up1.w);
  if (out_f32) {
    *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * H + col0) = v0;
    *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(m) * H + col0 + 128u) = v1;
  }
  muse_fwht128x2_pack_s8_wave32(
      v0, v1, lane,
      out_q8 + static_cast<size_t>(m) * H + static_cast<size_t>(g) * 256u,
      out_d + static_cast<size_t>(m) * n_grp + g);
}

// House Had128+g256 INT8 Tensor Core GEMM (64x128x64 sub-tiles, 1 scale/256).
//   - CUDA: mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 + STAGES=3 cp.async + ldmatrix.x4 (37.5 KiB SMEM)
//   - AMD:  v_wmma_i32_16x16x16_iu8_w32 + padded LDS prefetch (15.75 KiB LDS, <=120 VGPRs)
// Grid: ((N + 127) / 128, (M + 63) / 64, 1), Block: 256.
#if defined(__CUDACC__)
extern "C" __global__ void __launch_bounds__(256, 2) k_muse_mxfp4_wmma128x128_iu8_g256(
#else
extern "C" __global__ void __launch_bounds__(256) k_muse_mxfp4_wmma128x128_iu8_g256(
#endif
    const int8_t* __restrict__ w_q8,
    const float* __restrict__ w_q8d,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_q8d,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  constexpr int32_t kGroupN = 16;
  const int32_t n_tiles_n = static_cast<int32_t>(gridDim.x);
  const int32_t n_tiles_m = static_cast<int32_t>(gridDim.y);
  const int32_t lin = static_cast<int32_t>(blockIdx.y) * n_tiles_n + static_cast<int32_t>(blockIdx.x);
  const int32_t super_n_size = n_tiles_m * kGroupN;
  const int32_t g_idx = lin / super_n_size;
  const int32_t rem = lin - g_idx * super_n_size;
  const int32_t gn_start = g_idx * kGroupN;
  const int32_t gn_len = min(kGroupN, n_tiles_n - gn_start);
  const int32_t m_tile = rem / gn_len;
  const int32_t n_tile = gn_start + (rem - m_tile * gn_len);

  const int32_t tile_m = m_tile * 64;
  const int32_t tile_n = n_tile * 128;
  if (tile_m >= M || tile_n >= N) return;

#if defined(__CUDACC__)
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t wm = (wave >> 2) * 32;  // 0, 32
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96
  const int32_t n_grp = K >> 8;
  const int32_t n_sub = n_grp * 4;
  const size_t row_bytes = static_cast<size_t>(K);

  constexpr int32_t kStages = 3;
  // Raw 36 KiB buffer shared cleanly by sA/sB during the K-loop and sY (64x128 FP32 = 32 KiB) in the epilogue.
  __shared__ alignas(16) uint8_t smem_ab[kStages * (64 + 128) * 4 * sizeof(uint4)];
  __shared__ alignas(16) float sAd[2][64];
  __shared__ alignas(16) float sBd[2][128];
  uint4 (*const sA)[64][4] = reinterpret_cast<uint4(*)[64][4]>(smem_ab);
  uint4 (*const sB)[128][4] = reinterpret_cast<uint4(*)[128][4]>(smem_ab + kStages * 64 * 4 * sizeof(uint4));

  const int32_t ar = tid >> 2;  // 0..63
  const int32_t ac = tid & 3;   // 0..3
  const int32_t sw_a0 = ac ^ (ar & 3);
  const int32_t sw_a1 = ac ^ ((64 + ar) & 3);
  const bool valid_x0 = (tile_m + ar < M);
  const bool valid_w0 = (tile_n + ar < N);
  const bool valid_w1 = (tile_n + 64 + ar < N);
  const int8_t* x_ptr0 = valid_x0 ? (x_q8 + static_cast<size_t>(tile_m + ar) * row_bytes + (ac << 4)) : x_q8;
  const int8_t* w_ptr0 = valid_w0 ? (w_q8 + static_cast<size_t>(tile_n + ar) * row_bytes + (ac << 4)) : w_q8;
  const int8_t* w_ptr1 = valid_w1 ? (w_q8 + static_cast<size_t>(tile_n + 64 + ar) * row_bytes + (ac << 4)) : w_q8;
  const bool valid_xd = (tid < 64) && (tile_m + tid < M);
  const bool valid_wd = (tid >= 128) && (tile_n + (tid - 128) < N);
  const float* xd_ptr = valid_xd ? (x_q8d + static_cast<size_t>(tile_m + tid) * n_grp) : x_q8d;
  const float* wd_ptr = valid_wd ? (w_q8d + static_cast<size_t>(tile_n + (tid - 128)) * n_grp) : w_q8d;

  float acc[2][4][4];
#pragma unroll
  for (int32_t m = 0; m < 2; ++m) {
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      acc[m][t][0] = 0.f; acc[m][t][1] = 0.f; acc[m][t][2] = 0.f; acc[m][t][3] = 0.f;
    }
  }

  auto issue_sub = [&](int32_t buf, int32_t s) __attribute__((always_inline)) {
    const size_t k_off = static_cast<size_t>(s) * 64u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    muse_cuda_cp_async_16b(&sA[buf][ar][sw_a0], x_ptr0 + k_off, valid_x0 ? 16 : 0);
    muse_cuda_cp_async_16b(&sB[buf][ar][sw_a0], w_ptr0 + k_off, valid_w0 ? 16 : 0);
    muse_cuda_cp_async_16b(&sB[buf][64 + ar][sw_a1], w_ptr1 + k_off, valid_w1 ? 16 : 0);
    if ((s & 3) == 0) {
      const int32_t g_s = s >> 2;
      const int32_t gbuf = g_s & 1;
      if (tid < 64) muse_cuda_cp_async_ca_4b(&sAd[gbuf][tid], xd_ptr + g_s, valid_xd ? 4 : 0);
      else if (tid >= 128) muse_cuda_cp_async_ca_4b(&sBd[gbuf][tid - 128], wd_ptr + g_s, valid_wd ? 4 : 0);
    }
    muse_cuda_cp_async_commit();
#else
    sA[buf][ar][sw_a0] = valid_x0 ? *reinterpret_cast<const uint4*>(x_ptr0 + k_off) : make_uint4(0u, 0u, 0u, 0u);
    sB[buf][ar][sw_a0] = valid_w0 ? *reinterpret_cast<const uint4*>(w_ptr0 + k_off) : make_uint4(0u, 0u, 0u, 0u);
    sB[buf][64 + ar][sw_a1] = valid_w1 ? *reinterpret_cast<const uint4*>(w_ptr1 + k_off) : make_uint4(0u, 0u, 0u, 0u);
    if ((s & 3) == 0) {
      const int32_t g_s = s >> 2;
      const int32_t gbuf = g_s & 1;
      if (tid < 64) sAd[gbuf][tid] = valid_xd ? xd_ptr[g_s] : 0.f;
      else if (tid >= 128) sBd[gbuf][tid - 128] = valid_wd ? wd_ptr[g_s] : 0.f;
    }
#endif
  };

  if (n_sub > 0) issue_sub(0, 0);
  if (n_sub > 1) issue_sub(1, 1);

#pragma unroll 1
  for (int32_t g = 0; g < n_grp; ++g) {
    const int32_t gbuf = g & 1;

    int32_t iacc[2][4][4];
#pragma unroll
    for (int32_t m = 0; m < 2; ++m) {
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        iacc[m][t][0] = 0; iacc[m][t][1] = 0; iacc[m][t][2] = 0; iacc[m][t][3] = 0;
      }
    }

#pragma unroll 1
    for (int32_t sh = 0; sh < 4; ++sh) {
      const int32_t cur_s = g * 4 + sh;
      const int32_t cur = cur_s % kStages;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if (cur_s + 1 < n_sub) muse_cuda_cp_async_wait<1>();
      else muse_cuda_cp_async_wait<0>();
#endif
      __syncthreads();
      if (cur_s + 2 < n_sub) issue_sub((cur_s + 2) % kStages, cur_s + 2);

#pragma unroll
      for (int32_t u = 0; u < 2; ++u) {
        const int32_t row_a0 = wm + (lane & 15);
        const int32_t row_a1 = wm + 16 + (lane & 15);
        const int32_t col_a0 = (u * 2 + (lane >> 4)) ^ (row_a0 & 3);
        const int32_t col_a1 = (u * 2 + (lane >> 4)) ^ (row_a1 & 3);
        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        muse_cuda_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sA[cur][row_a0][col_a0]);
        muse_cuda_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sA[cur][row_a1][col_a1]);
#else
        const int32_t sw_g = gid & 3;
        const int32_t cb0 = (u * 2 + 0) ^ sw_g;
        const int32_t cb1 = (u * 2 + 1) ^ sw_g;
        a0_0 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + gid][cb0])[tid4];
        a1_0 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + gid + 8][cb0])[tid4];
        a2_0 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + gid][cb1])[tid4];
        a3_0 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + gid + 8][cb1])[tid4];
        a0_1 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + 16 + gid][cb0])[tid4];
        a1_1 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + 16 + gid + 8][cb0])[tid4];
        a2_1 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + 16 + gid][cb1])[tid4];
        a3_1 = reinterpret_cast<const uint32_t*>(&sA[cur][wm + 16 + gid + 8][cb1])[tid4];
#endif
#pragma unroll
        for (int32_t p = 0; p < 2; ++p) {
          uint32_t b0_0, b1_0, b0_1, b1_1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
          const int32_t row_b = wn + p * 16 + (lane & 7) + ((lane >> 4) << 3);
          const int32_t col_b = (u * 2 + ((lane >> 3) & 1)) ^ (row_b & 3);
          muse_cuda_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sB[cur][row_b][col_b]);
#else
          const int32_t sw_g = gid & 3;
          const int32_t cb0 = (u * 2 + 0) ^ sw_g;
          const int32_t cb1 = (u * 2 + 1) ^ sw_g;
          const int32_t nr0 = wn + p * 16 + gid;
          b0_0 = reinterpret_cast<const uint32_t*>(&sB[cur][nr0][cb0])[tid4];
          b1_0 = reinterpret_cast<const uint32_t*>(&sB[cur][nr0][cb1])[tid4];
          b0_1 = reinterpret_cast<const uint32_t*>(&sB[cur][nr0 + 8][cb0])[tid4];
          b1_1 = reinterpret_cast<const uint32_t*>(&sB[cur][nr0 + 8][cb1])[tid4];
#endif
          muse_cuda_mma_m16n8k32_s32_s8(iacc[0][p * 2 + 0], a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, iacc[0][p * 2 + 0]);
          muse_cuda_mma_m16n8k32_s32_s8(iacc[1][p * 2 + 0], a0_1, a1_1, a2_1, a3_1, b0_0, b1_0, iacc[1][p * 2 + 0]);
          muse_cuda_mma_m16n8k32_s32_s8(iacc[0][p * 2 + 1], a0_0, a1_0, a2_0, a3_0, b0_1, b1_1, iacc[0][p * 2 + 1]);
          muse_cuda_mma_m16n8k32_s32_s8(iacc[1][p * 2 + 1], a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, iacc[1][p * 2 + 1]);
        }
      }
    }

    const float ad0_0 = sAd[gbuf][wm + gid];
    const float ad1_0 = sAd[gbuf][wm + gid + 8];
    const float ad0_1 = sAd[gbuf][wm + 16 + gid];
    const float ad1_1 = sAd[gbuf][wm + 16 + gid + 8];
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      const float bd0 = sBd[gbuf][wn + t * 8 + tid4 * 2 + 0];
      const float bd1 = sBd[gbuf][wn + t * 8 + tid4 * 2 + 1];
      acc[0][t][0] = fmaf(ad0_0 * bd0, static_cast<float>(iacc[0][t][0]), acc[0][t][0]);
      acc[0][t][1] = fmaf(ad0_0 * bd1, static_cast<float>(iacc[0][t][1]), acc[0][t][1]);
      acc[0][t][2] = fmaf(ad1_0 * bd0, static_cast<float>(iacc[0][t][2]), acc[0][t][2]);
      acc[0][t][3] = fmaf(ad1_0 * bd1, static_cast<float>(iacc[0][t][3]), acc[0][t][3]);
      acc[1][t][0] = fmaf(ad0_1 * bd0, static_cast<float>(iacc[1][t][0]), acc[1][t][0]);
      acc[1][t][1] = fmaf(ad0_1 * bd1, static_cast<float>(iacc[1][t][1]), acc[1][t][1]);
      acc[1][t][2] = fmaf(ad1_1 * bd0, static_cast<float>(iacc[1][t][2]), acc[1][t][2]);
      acc[1][t][3] = fmaf(ad1_1 * bd1, static_cast<float>(iacc[1][t][3]), acc[1][t][3]);
    }
  }

  if (tile_m + 64 <= M && tile_n + 128 <= N && ((N & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u)) {
    __syncthreads();
    float* sY = reinterpret_cast<float*>(smem_ab);
#pragma unroll
    for (int32_t m = 0; m < 2; ++m) {
      const int32_t r0 = wm + m * 16 + gid;
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t c0 = wn + t * 8 + tid4 * 2;
        sY[r0 * 128 + c0 + 0] = acc[m][t][0];
        sY[r0 * 128 + c0 + 1] = acc[m][t][1];
        sY[(r0 + 8) * 128 + c0 + 0] = acc[m][t][2];
        sY[(r0 + 8) * 128 + c0 + 1] = acc[m][t][3];
      }
    }
    __syncthreads();
    const int32_t col4 = (tid & 31) * 4;
    const int32_t row0 = tid >> 5;
#pragma unroll
    for (int32_t rr = 0; rr < 64; rr += 8) {
      float4 v = *reinterpret_cast<const float4*>(&sY[(rr + row0) * 128 + col4]);
      float4* dst = reinterpret_cast<float4*>(y + static_cast<size_t>(tile_m + rr + row0) * N + tile_n + col4);
      if (add_res) {
        const float4 prev = *dst;
        v.x += prev.x; v.y += prev.y; v.z += prev.z; v.w += prev.w;
      }
      *dst = v;
    }
  } else {
#pragma unroll
    for (int32_t m = 0; m < 2; ++m) {
      const int32_t om0 = tile_m + wm + m * 16 + gid;
      const int32_t om1 = om0 + 8;
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t on0 = tile_n + wn + t * 8 + tid4 * 2 + 0;
        const int32_t on1 = on0 + 1;
        if (om0 < M) {
          if (on0 < N) { float& dst = y[static_cast<size_t>(om0) * N + on0]; dst = add_res ? (dst + acc[m][t][0]) : acc[m][t][0]; }
          if (on1 < N) { float& dst = y[static_cast<size_t>(om0) * N + on1]; dst = add_res ? (dst + acc[m][t][1]) : acc[m][t][1]; }
        }
        if (om1 < M) {
          if (on0 < N) { float& dst = y[static_cast<size_t>(om1) * N + on0]; dst = add_res ? (dst + acc[m][t][2]) : acc[m][t][2]; }
          if (on1 < N) { float& dst = y[static_cast<size_t>(om1) * N + on1]; dst = add_res ? (dst + acc[m][t][3]) : acc[m][t][3]; }
        }
      }
    }
  }
#else
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  // 2x4 waves -> 32x32 per wave (2x2 tiles -> 32 acc + 16 iacc regs!).
  const int32_t wm = (wave >> 2) * 32;  // 0, 32
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96
  const int32_t n_grp = K >> 8;
  const size_t row_bytes = static_cast<size_t>(K);

  __shared__ uint4 sA[64][5];
  __shared__ uint4 sB[128][5];
  __shared__ float sAd[64];
  __shared__ float sBd[128];

  const int32_t ar = tid >> 2;  // 0..63
  const int32_t ac = tid & 3;   // 0..3
  const int8_t* x_ptr0 = (tile_m + ar < M) ? (x_q8 + static_cast<size_t>(tile_m + ar) * row_bytes + (ac << 4)) : nullptr;
  const int8_t* w_ptr0 = (tile_n + ar < N) ? (w_q8 + static_cast<size_t>(tile_n + ar) * row_bytes + (ac << 4)) : nullptr;
  const int8_t* w_ptr1 = (tile_n + 64 + ar < N) ? (w_q8 + static_cast<size_t>(tile_n + 64 + ar) * row_bytes + (ac << 4)) : nullptr;
  const float* xd_ptr = (tid < 64 && tile_m + tid < M) ? (x_q8d + static_cast<size_t>(tile_m + tid) * n_grp) : nullptr;
  const float* wd_ptr = (tid >= 128 && tile_n + (tid - 128) < N) ? (w_q8d + static_cast<size_t>(tile_n + (tid - 128)) * n_grp) : nullptr;

  f32_vec8_t acc[2][2];
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
      acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
  }

  const int32_t n_sub = n_grp * 4;
  uint4 va0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 vb0 = make_uint4(0u, 0u, 0u, 0u), vb1 = make_uint4(0u, 0u, 0u, 0u);
  auto fetch_sub = [&](int32_t s) __attribute__((always_inline)) {
    const size_t k_off = static_cast<size_t>(s) * 64u;
    va0 = x_ptr0 ? *reinterpret_cast<const uint4*>(x_ptr0 + k_off) : make_uint4(0u, 0u, 0u, 0u);
    vb0 = w_ptr0 ? muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(w_ptr0 + k_off)) : make_uint4(0u, 0u, 0u, 0u);
    vb1 = w_ptr1 ? muse_ld_cs_v4_u32(reinterpret_cast<const uint4*>(w_ptr1 + k_off)) : make_uint4(0u, 0u, 0u, 0u);
  };
  if (n_sub > 0) fetch_sub(0);

#pragma unroll 1
  for (int32_t g = 0; g < n_grp; ++g) {
    if (tid < 64) sAd[tid] = xd_ptr ? xd_ptr[g] : 0.f;
    else if (tid >= 128) sBd[tid - 128] = wd_ptr ? wd_ptr[g] : 0.f;

    i32_vec8_t iacc[2][2];
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
      for (int32_t j = 0; j < 2; ++j) {
        iacc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};
      }
    }

#pragma unroll 1
    for (int32_t sh = 0; sh < 4; ++sh) {
      const int32_t cur_s = g * 4 + sh;
      sA[ar][ac] = va0;
      sB[ar][ac] = vb0;
      sB[64 + ar][ac] = vb1;
      __syncthreads();
      if (cur_s + 1 < n_sub) fetch_sub(cur_s + 1);
      __builtin_amdgcn_sched_barrier(0);

#pragma unroll 1
      for (int32_t u = 0; u < 4; ++u) {
        const uint4 ua0 = sA[wm + l16][u];
        const uint4 ua1 = sA[wm + 16 + l16][u];
        const uint4 ub0 = sB[wn + l16][u];
        const uint4 ub1 = sB[wn + 16 + l16][u];
        __builtin_amdgcn_sched_barrier(0);
        const i32_vec4_t a0 = {static_cast<int32_t>(ua0.x), static_cast<int32_t>(ua0.y),
                               static_cast<int32_t>(ua0.z), static_cast<int32_t>(ua0.w)};
        const i32_vec4_t a1 = {static_cast<int32_t>(ua1.x), static_cast<int32_t>(ua1.y),
                               static_cast<int32_t>(ua1.z), static_cast<int32_t>(ua1.w)};
        const i32_vec4_t b0 = {static_cast<int32_t>(ub0.x), static_cast<int32_t>(ub0.y),
                               static_cast<int32_t>(ub0.z), static_cast<int32_t>(ub0.w)};
        const i32_vec4_t b1 = {static_cast<int32_t>(ub1.x), static_cast<int32_t>(ub1.y),
                               static_cast<int32_t>(ub1.z), static_cast<int32_t>(ub1.w)};
        iacc[0][0] = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b0, iacc[0][0]);
        iacc[0][1] = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b1, iacc[0][1]);
        iacc[1][0] = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b0, iacc[1][0]);
        iacc[1][1] = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b1, iacc[1][1]);
        __builtin_amdgcn_sched_barrier(0);
      }
      if (cur_s + 1 < n_sub) __syncthreads();
    }

    const float bd0 = sBd[wn + l16];
    const float bd1 = sBd[wn + 16 + l16];
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const float ad = sAd[wm + i * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k)];
        acc[i][0][k] = fmaf(ad * bd0, static_cast<float>(iacc[i][0][k]), acc[i][0][k]);
        acc[i][1][k] = fmaf(ad * bd1, static_cast<float>(iacc[i][1][k]), acc[i][1][k]);
      }
    }
    if (g + 1 < n_grp) __syncthreads();
  }

#pragma unroll
  for (int32_t j = 0; j < 2; ++j) {
    const int32_t out_n = tile_n + wn + j * 16 + l16;
    if (out_n >= N) continue;
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t out_m = tile_m + wm + i * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k);
        if (out_m < M) {
          float& dst = y[static_cast<size_t>(out_m) * N + out_n];
          dst = add_res ? (dst + acc[i][j][k]) : acc[i][j][k];
        }
      }
    }
  }
#endif
}

#if defined(__CUDACC__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
// ---------------------------------------------------------------------------
// 11c. Blackwell SM120a/SM121a Native OCP MXFP4 / MXF8F4 Prefill Kernels.
// Zero shadow VRAM: reads packed E2M1 weights + UE8M0 block-32 scales directly.
// PTX-8.7 compile-verified on CUDA 12.8 sm_120a (0 spills); NOT auto-dispatched
// by muse_glimmer_engine.hpp until verified on live Blackwell hardware.
// ---------------------------------------------------------------------------
// Activation packer: F32 [M, K] (K % 32 == 0) -> OCP MXFP8 E4M3 + UE8M0 scale/32.
// Grid: (((K / 32) + 7) / 8, M, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_quant_x_mxf8_e4m3(
    const float* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_ue8m0,
    int32_t M,
    int32_t K) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t nblk = K >> 5;
  const int32_t blk = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || blk >= nblk) return;

  const float v = x[static_cast<size_t>(m) * K + static_cast<size_t>(blk) * 32u + lane];
  float amax = muse_wave_max(fabsf(v));
  int32_t exp_e = 0;
  uint8_t ue8 = 0u;
  float inv_sc = 0.0f;
  if (amax > 0.0f) {
    // E4M3 max finite = 448.0; pick power-of-two scale >= amax / 448.0.
    const float raw = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(raw);
    exp_e = static_cast<int32_t>((bits >> 23u) & 0xFFu);
    if ((bits & 0x007FFFFFu) != 0u && exp_e < 254) ++exp_e;
    ue8 = static_cast<uint8_t>(min(254, max(1, exp_e)));
    inv_sc = __uint_as_float(static_cast<uint32_t>(254 - ue8) << 23u);
  }
  const float s = v * inv_sc;
  const float s_hi = __shfl_xor_sync(0xFFFFFFFFu, s, 1, 32);
  if ((lane & 1) == 0) {
    const uint16_t p = muse_cuda_cvt_f32x2_e4m3x2(s, s_hi);
    *reinterpret_cast<uint16_t*>(out_fp8 + static_cast<size_t>(m) * K + static_cast<size_t>(blk) * 32u + lane) = p;
  }
  if (lane == 0) out_ue8m0[static_cast<size_t>(m) * nblk + blk] = ue8;
}

// Native SM120a/SM121a MXF8F4 GEMM: E4M3 x[M,K] + UE8M0 x E2M1 w[N,K] + UE8M0 -> F32 y[M,N].
// Zero shadow VRAM! Double-buffered cp.async (24 KiB SMEM).
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Block: 128 (4 warps, 32x32/warp -> 2x4 m16n8k32).
extern "C" __global__ void __launch_bounds__(128, 2) k_muse_mxfp4_bw_mxf8f4_64x64(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sc,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  if (tile_n >= N || tile_m >= M) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;
  const int32_t nblk = K >> 5;

  // Each K=64 step holds 2 block-32 tiles: sA[64][64B] + sB[64][32B] per buffer.
  __shared__ uint4 sA[2][64][4];
  __shared__ uint4 sB[2][64][2];
  __shared__ uint8_t sAs[2][64][2];
  __shared__ uint8_t sBs[2][64][2];

  const int32_t ar = tid >> 1;  // 0..63
  const int32_t ac = tid & 1;   // 0..1 (32B/thread = 2 x 16B)
  const bool vx = (tile_m + ar < M);
  const bool vw = (tile_n + ar < N);
  const uint8_t* xp = vx ? (x_fp8 + static_cast<size_t>(tile_m + ar) * K + ac * 32) : x_fp8;
  const uint8_t* wp = vw ? (w_qs + static_cast<size_t>(tile_n + ar) * (static_cast<size_t>(nblk) * 16u) + ac * 16) : w_qs;
  const uint8_t* xsp = vx ? (x_sc + static_cast<size_t>(tile_m + ar) * nblk) : nullptr;
  const uint8_t* wsp = vw ? (w_sc + static_cast<size_t>(tile_n + ar) * sc_stride) : nullptr;

  float acc[2][4][4];
#pragma unroll
  for (int32_t m = 0; m < 2; ++m)
#pragma unroll
    for (int32_t t = 0; t < 4; ++t)
      acc[m][t][0] = acc[m][t][1] = acc[m][t][2] = acc[m][t][3] = 0.f;

  auto issue = [&](int32_t buf, int32_t b0) __attribute__((always_inline)) {
    const int32_t ok = (b0 + ac < nblk);
    muse_cuda_cp_async_16b(&sA[buf][ar][ac * 2 + 0], xp + static_cast<size_t>(b0) * 32u, (vx && ok) ? 16 : 0);
    muse_cuda_cp_async_16b(&sA[buf][ar][ac * 2 + 1], xp + static_cast<size_t>(b0) * 32u + 16u, (vx && ok) ? 16 : 0);
    muse_cuda_cp_async_16b(&sB[buf][ar][ac], wp + static_cast<size_t>(b0) * 16u, (vw && ok) ? 16 : 0);
    muse_cuda_cp_async_commit();
  };

  uint8_t sfa_pf = 0u, sfb_pf = 0u;
  if (nblk > 0) {
    issue(0, 0);
    sfa_pf = (xsp && ac < nblk) ? xsp[ac] : 0u;
    sfb_pf = (wsp && ac < nblk) ? wsp[ac] : 0u;
  }

#pragma unroll 1
  for (int32_t b0 = 0; b0 < nblk; b0 += 2) {
    const int32_t cur = (b0 >> 1) & 1;
    sAs[cur][ar][ac] = sfa_pf;
    sBs[cur][ar][ac] = sfb_pf;
    muse_cuda_cp_async_wait<0>();
    __syncthreads();
    if (b0 + 2 < nblk) {
      issue(cur ^ 1, b0 + 2);
      sfa_pf = (xsp && b0 + 2 + ac < nblk) ? xsp[b0 + 2 + ac] : 0u;
      sfb_pf = (wsp && b0 + 2 + ac < nblk) ? wsp[b0 + 2 + ac] : 0u;
    }

#pragma unroll
    for (int32_t sb = 0; sb < 2; ++sb) {
      const uint16_t bid0 = 0u, tid0 = 0u;
#pragma unroll
      for (int32_t m = 0; m < 2; ++m) {
        const int32_t mr0 = wm + m * 16 + gid;
        const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sA[cur][mr0][sb * 2 + 0])[tid4];
        const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sA[cur][mr0 + 8][sb * 2 + 0])[tid4];
        const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sA[cur][mr0][sb * 2 + 1])[tid4];
        const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sA[cur][mr0 + 8][sb * 2 + 1])[tid4];
        const uint32_t sfa = static_cast<uint32_t>(sAs[cur][mr0 + (lane & 1) * 8][sb]);
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const int32_t nr = wn + t * 8 + gid;
          const uint32_t b0_r = reinterpret_cast<const uint32_t*>(&sB[cur][nr][sb])[tid4 & 1];
          const uint32_t b1_r = reinterpret_cast<const uint32_t*>(&sB[cur][nr][sb])[(tid4 & 1) + 2];
          const uint32_t sfb = static_cast<uint32_t>(sBs[cur][nr][sb]);
          muse_cuda_mma_m16n8k32_mxf8f4_ue8m0(acc[m][t], a0, a1, a2, a3, b0_r, b1_r, acc[m][t],
                                              sfa, bid0, tid0, sfb, bid0, tid0);
        }
      }
    }
  }

#pragma unroll
  for (int32_t m = 0; m < 2; ++m) {
    const int32_t om0 = tile_m + wm + m * 16 + gid;
    const int32_t om1 = om0 + 8;
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      const int32_t on0 = tile_n + wn + t * 8 + tid4 * 2;
      const int32_t on1 = on0 + 1;
      if (om0 < M) {
        if (on0 < N) { float& dst = y[static_cast<size_t>(om0) * N + on0]; dst = add_res ? (dst + acc[m][t][0]) : acc[m][t][0]; }
        if (on1 < N) { float& dst = y[static_cast<size_t>(om0) * N + on1]; dst = add_res ? (dst + acc[m][t][1]) : acc[m][t][1]; }
      }
      if (om1 < M) {
        if (on0 < N) { float& dst = y[static_cast<size_t>(om1) * N + on0]; dst = add_res ? (dst + acc[m][t][2]) : acc[m][t][2]; }
        if (on1 < N) { float& dst = y[static_cast<size_t>(om1) * N + on1]; dst = add_res ? (dst + acc[m][t][3]) : acc[m][t][3]; }
      }
    }
  }
}

// Native SM120a/SM121a MXFP4 (E2M1 x E2M1) GEMM with zero shadow VRAM.
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Block: 128 (4 warps, 32x32/warp -> 2x4 m16n8k64).
extern "C" __global__ void __launch_bounds__(128, 2) k_muse_mxfp4_bw_mxf4_64x64(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  if (tile_n >= N || tile_m >= M) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;
  const int32_t nblk = K >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * 16u;

  __shared__ uint4 sA[2][64][2];
  __shared__ uint4 sB[2][64][2];
  __shared__ uint8_t sAs[2][64][2];
  __shared__ uint8_t sBs[2][64][2];

  const int32_t ar = tid >> 1;  // 0..63
  const int32_t ac = tid & 1;   // 0..1 (16B/thread = 32 E2M1)
  const bool vx = (tile_m + ar < M);
  const bool vw = (tile_n + ar < N);
  const uint8_t* xp = vx ? (x_fp4 + static_cast<size_t>(tile_m + ar) * row_bytes + ac * 16) : x_fp4;
  const uint8_t* wp = vw ? (w_qs + static_cast<size_t>(tile_n + ar) * row_bytes + ac * 16) : w_qs;
  const uint8_t* xsp = vx ? (x_sc + static_cast<size_t>(tile_m + ar) * nblk) : nullptr;
  const uint8_t* wsp = vw ? (w_sc + static_cast<size_t>(tile_n + ar) * sc_stride) : nullptr;

  float acc[2][4][4];
#pragma unroll
  for (int32_t m = 0; m < 2; ++m)
#pragma unroll
    for (int32_t t = 0; t < 4; ++t)
      acc[m][t][0] = acc[m][t][1] = acc[m][t][2] = acc[m][t][3] = 0.f;

  auto issue = [&](int32_t buf, int32_t b0) __attribute__((always_inline)) {
    const int32_t ok = (b0 + ac < nblk);
    muse_cuda_cp_async_16b(&sA[buf][ar][ac], xp + static_cast<size_t>(b0) * 16u, (vx && ok) ? 16 : 0);
    muse_cuda_cp_async_16b(&sB[buf][ar][ac], wp + static_cast<size_t>(b0) * 16u, (vw && ok) ? 16 : 0);
    muse_cuda_cp_async_commit();
  };

  uint8_t sfa_pf = 0u, sfb_pf = 0u;
  if (nblk > 0) {
    issue(0, 0);
    sfa_pf = (xsp && ac < nblk) ? xsp[ac] : 0u;
    sfb_pf = (wsp && ac < nblk) ? wsp[ac] : 0u;
  }

#pragma unroll 1
  for (int32_t b0 = 0; b0 < nblk; b0 += 2) {
    const int32_t cur = (b0 >> 1) & 1;
    sAs[cur][ar][ac] = sfa_pf;
    sBs[cur][ar][ac] = sfb_pf;
    muse_cuda_cp_async_wait<0>();
    __syncthreads();
    if (b0 + 2 < nblk) {
      issue(cur ^ 1, b0 + 2);
      sfa_pf = (xsp && b0 + 2 + ac < nblk) ? xsp[b0 + 2 + ac] : 0u;
      sfb_pf = (wsp && b0 + 2 + ac < nblk) ? wsp[b0 + 2 + ac] : 0u;
    }

    const uint16_t bid0 = 0u, tid0 = 0u;
#pragma unroll
    for (int32_t m = 0; m < 2; ++m) {
      const int32_t mr0 = wm + m * 16 + gid;
      const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sA[cur][mr0][0])[tid4];
      const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sA[cur][mr0 + 8][0])[tid4];
      const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sA[cur][mr0][1])[tid4];
      const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sA[cur][mr0 + 8][1])[tid4];
      const int32_t sfa_r = mr0 + (lane & 1) * 8;
      const uint32_t sfa = static_cast<uint32_t>(sAs[cur][sfa_r][0]) |
                           (static_cast<uint32_t>(sAs[cur][sfa_r][1]) << 8u);
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t nr = wn + t * 8 + gid;
        const uint32_t b0_r = reinterpret_cast<const uint32_t*>(&sB[cur][nr][0])[tid4];
        const uint32_t b1_r = reinterpret_cast<const uint32_t*>(&sB[cur][nr][1])[tid4];
        const uint32_t sfb = static_cast<uint32_t>(sBs[cur][nr][0]) |
                             (static_cast<uint32_t>(sBs[cur][nr][1]) << 8u);
        muse_cuda_mma_m16n8k64_mxf4_ue8m0(acc[m][t], a0, a1, a2, a3, b0_r, b1_r, acc[m][t],
                                          sfa, bid0, tid0, sfb, bid0, tid0);
      }
    }
  }

#pragma unroll
  for (int32_t m = 0; m < 2; ++m) {
    const int32_t om0 = tile_m + wm + m * 16 + gid;
    const int32_t om1 = om0 + 8;
#pragma unroll
    for (int32_t t = 0; t < 4; ++t) {
      const int32_t on0 = tile_n + wn + t * 8 + tid4 * 2;
      const int32_t on1 = on0 + 1;
      if (om0 < M) {
        if (on0 < N) { float& dst = y[static_cast<size_t>(om0) * N + on0]; dst = add_res ? (dst + acc[m][t][0]) : acc[m][t][0]; }
        if (on1 < N) { float& dst = y[static_cast<size_t>(om0) * N + on1]; dst = add_res ? (dst + acc[m][t][1]) : acc[m][t][1]; }
      }
      if (om1 < M) {
        if (on0 < N) { float& dst = y[static_cast<size_t>(om1) * N + on0]; dst = add_res ? (dst + acc[m][t][2]) : acc[m][t][2]; }
        if (on1 < N) { float& dst = y[static_cast<size_t>(om1) * N + on1]; dst = add_res ? (dst + acc[m][t][3]) : acc[m][t][3]; }
      }
    }
  }
}

// Native SM120a/SM121a high-intensity MXFP4 (E2M1 x E2M1) 128x128 GEMM.
// 4-stage cp.async.bulk + mbarrier async pipeline (34 KiB SMEM <= 48 KiB static limit),
// kGroupN=16 L2 super-tile swizzle, ldmatrix.x4 for A and B, float4 coalesced sY epilogue,
// and griddepcontrol.launch_dependents (PDL) overlap hint.
// NOTE: NOT auto-dispatched yet; SFA/SFB {bid, tid} lane mapping must be parity-checked
// on live Blackwell hardware before routing default traffic.
// Grid: ((N + 127) / 128, (M + 127) / 128, 1), Block: 512 (4x4 warps, 32x32/warp).
extern "C" __global__ void __launch_bounds__(512, 1) k_muse_mxfp4_bw_mxf4_128x128(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  constexpr int32_t kGroupN = 16;
  const int32_t n_tiles_n = static_cast<int32_t>(gridDim.x);
  const int32_t n_tiles_m = static_cast<int32_t>(gridDim.y);
  const int32_t lin = static_cast<int32_t>(blockIdx.y) * n_tiles_n + static_cast<int32_t>(blockIdx.x);
  const int32_t super_n_size = n_tiles_m * kGroupN;
  const int32_t g_idx = lin / super_n_size;
  const int32_t rem = lin - g_idx * super_n_size;
  const int32_t gn_start = g_idx * kGroupN;
  const int32_t gn_len = min(kGroupN, n_tiles_n - gn_start);
  const int32_t m_tile = rem / gn_len;
  const int32_t n_tile = gn_start + (rem - m_tile * gn_len);

  const int32_t tile_m = m_tile * 128;
  const int32_t tile_n = n_tile * 128;
  if (tile_m >= M || tile_n >= N) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t wm = (wave >> 2) * 32;  // 0, 32, 64, 96
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96
  const int32_t nblk = K >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * 16u;

  constexpr int32_t kStages = 4;
  // 32 KiB shared buffer holds 4 stages of sA/sB (16 + 16 KiB) and 64x128 FP32 sY epilogue.
  __shared__ alignas(16) uint8_t smem_ab[kStages * (128 + 128) * 2 * sizeof(uint4)];
  __shared__ alignas(16) uint8_t sAs[kStages][128][2];
  __shared__ alignas(16) uint8_t sBs[kStages][128][2];
  __shared__ alignas(8) uint64_t mbar[kStages];
  uint4 (*const sA)[128][2] = reinterpret_cast<uint4(*)[128][2]>(smem_ab);
  uint4 (*const sB)[128][2] = reinterpret_cast<uint4(*)[128][2]>(smem_ab + kStages * 128 * 2 * sizeof(uint4));

  const int32_t row_bulk = tid & 127;
  const int32_t ar = tid >> 1;  // 0..255 (tail fallback uses tid < 256)
  const int32_t ac = tid & 1;   // 0..1
  const bool full_fast = (tile_m + 128 <= M) && (tile_n + 128 <= N) && ((nblk & 1) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x_fp4) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w_qs) & 15u) == 0u);

  if (tid < kStages) {
    // 256 loader threads each pair arrive_expect_tx(32) with their own 32 B bulk copy (race-free).
    muse_cuda_mbarrier_init(&mbar[tid], 256u);
  }
  __syncthreads();

  float acc[2][4][4];
#pragma unroll
  for (int32_t m = 0; m < 2; ++m)
#pragma unroll
    for (int32_t t = 0; t < 4; ++t)
      acc[m][t][0] = acc[m][t][1] = acc[m][t][2] = acc[m][t][3] = 0.f;

  const int32_t n_iters = (nblk + 1) >> 1;
  if (full_fast) {
    const uint8_t* xp_b = x_fp4 + static_cast<size_t>(tile_m + row_bulk) * row_bytes;
    const uint8_t* wp_b = w_qs + static_cast<size_t>(tile_n + row_bulk) * row_bytes;
    const uint8_t* xsp = x_sc + static_cast<size_t>(tile_m + row_bulk) * nblk;
    const uint8_t* wsp = w_sc + static_cast<size_t>(tile_n + row_bulk) * sc_stride;

    auto issue_bulk = [&](int32_t it) __attribute__((always_inline)) {
      const int32_t st = it & (kStages - 1);
      const size_t off = static_cast<size_t>(it) * 32u;
      if (tid < 128) {
        muse_cuda_mbarrier_arrive_expect_tx(&mbar[st], 32u);
        muse_cuda_cp_async_bulk_cta(&sA[st][row_bulk][0], xp_b + off, 32u, &mbar[st]);
        *reinterpret_cast<uint16_t*>(&sAs[st][row_bulk][0]) =
            *reinterpret_cast<const uint16_t*>(xsp + it * 2);
      } else if (tid < 256) {
        muse_cuda_mbarrier_arrive_expect_tx(&mbar[st], 32u);
        muse_cuda_cp_async_bulk_cta(&sB[st][row_bulk][0], wp_b + off, 32u, &mbar[st]);
        *reinterpret_cast<uint16_t*>(&sBs[st][row_bulk][0]) =
            *reinterpret_cast<const uint16_t*>(wsp + it * 2);
      }
    };

    const int32_t preload = min(kStages - 1, n_iters);
    for (int32_t it = 0; it < preload; ++it) issue_bulk(it);

#pragma unroll 1
    for (int32_t it = 0; it < n_iters; ++it) {
      const int32_t cur = it & (kStages - 1);
      const uint32_t phase = static_cast<uint32_t>((it / kStages) & 1);
      muse_cuda_mbarrier_wait_parity(&mbar[cur], phase);
      if (it + kStages - 1 < n_iters) issue_bulk(it + kStages - 1);
      __syncthreads();

      const uint16_t bid0 = 0u, tid0 = 0u;
      uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
      for (int32_t m = 0; m < 2; ++m) {
        const int32_t row_a = wm + m * 16 + (lane & 15);
        muse_cuda_ldmatrix_x4(a0[m], a1[m], a2[m], a3[m], &sA[cur][row_a][lane >> 4]);
      }
#pragma unroll
      for (int32_t tp = 0; tp < 2; ++tp) {
        const int32_t t0 = tp * 2;
        const int32_t row_b = wn + (t0 + (lane >> 4)) * 8 + (lane & 7);
        uint32_t b00, b01, b10, b11;
        muse_cuda_ldmatrix_x4(b00, b01, b10, b11, &sB[cur][row_b][(lane >> 3) & 1]);
        const uint32_t sfb0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sBs[cur][wn + t0 * 8 + gid][0]));
        const uint32_t sfb1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sBs[cur][wn + (t0 + 1) * 8 + gid][0]));
#pragma unroll
        for (int32_t m = 0; m < 2; ++m) {
          const int32_t sfa_r = wm + m * 16 + gid + (lane & 1) * 8;
          const uint32_t sfa = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sAs[cur][sfa_r][0]));
          muse_cuda_mma_m16n8k64_mxf4_ue8m0(acc[m][t0], a0[m], a1[m], a2[m], a3[m], b00, b01, acc[m][t0],
                                            sfa, bid0, tid0, sfb0, bid0, tid0);
          muse_cuda_mma_m16n8k64_mxf4_ue8m0(acc[m][t0 + 1], a0[m], a1[m], a2[m], a3[m], b10, b11, acc[m][t0 + 1],
                                            sfa, bid0, tid0, sfb1, bid0, tid0);
        }
      }
      __syncthreads();
    }
  } else {
    const bool vx = (tid < 256) && (tile_m + ar < M);
    const bool vw = (tid < 256) && (tile_n + ar < N);
    const uint8_t* xp = vx ? (x_fp4 + static_cast<size_t>(tile_m + ar) * row_bytes + ac * 16) : x_fp4;
    const uint8_t* wp = vw ? (w_qs + static_cast<size_t>(tile_n + ar) * row_bytes + ac * 16) : w_qs;
    const uint8_t* xsp = vx ? (x_sc + static_cast<size_t>(tile_m + ar) * nblk) : nullptr;
    const uint8_t* wsp = vw ? (w_sc + static_cast<size_t>(tile_n + ar) * sc_stride) : nullptr;

    auto issue_ca = [&](int32_t buf, int32_t b0) __attribute__((always_inline)) {
      if (tid < 256) {
        const bool ok = (b0 + ac < nblk);
        muse_cuda_cp_async_ca_16b(&sA[buf][ar][ac], xp + static_cast<size_t>(b0) * 16u, (vx && ok) ? 16 : 0);
        muse_cuda_cp_async_ca_16b(&sB[buf][ar][ac], wp + static_cast<size_t>(b0) * 16u, (vw && ok) ? 16 : 0);
        sAs[buf][ar][ac] = (xsp && ok) ? xsp[b0 + ac] : 0u;
        sBs[buf][ar][ac] = (wsp && ok) ? wsp[b0 + ac] : 0u;
      }
      muse_cuda_cp_async_commit();
    };
    if (nblk > 0) issue_ca(0, 0);
#pragma unroll 1
    for (int32_t b0 = 0; b0 < nblk; b0 += 2) {
      const int32_t cur = (b0 >> 1) & 1;
      muse_cuda_cp_async_wait<0>();
      __syncthreads();
      if (b0 + 2 < nblk) issue_ca(cur ^ 1, b0 + 2);
      const uint16_t bid0 = 0u, tid0 = 0u;
#pragma unroll
      for (int32_t m = 0; m < 2; ++m) {
        const int32_t mr0 = wm + m * 16 + gid;
        const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sA[cur][mr0][0])[tid4];
        const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sA[cur][mr0 + 8][0])[tid4];
        const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sA[cur][mr0][1])[tid4];
        const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sA[cur][mr0 + 8][1])[tid4];
        const int32_t sfa_r = mr0 + (lane & 1) * 8;
        const uint32_t sfa = static_cast<uint32_t>(sAs[cur][sfa_r][0]) |
                             (static_cast<uint32_t>(sAs[cur][sfa_r][1]) << 8u);
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const int32_t nr = wn + t * 8 + gid;
          const uint32_t b0_r = reinterpret_cast<const uint32_t*>(&sB[cur][nr][0])[tid4];
          const uint32_t b1_r = reinterpret_cast<const uint32_t*>(&sB[cur][nr][1])[tid4];
          const uint32_t sfb = static_cast<uint32_t>(sBs[cur][nr][0]) |
                               (static_cast<uint32_t>(sBs[cur][nr][1]) << 8u);
          muse_cuda_mma_m16n8k64_mxf4_ue8m0(acc[m][t], a0, a1, a2, a3, b0_r, b1_r, acc[m][t],
                                            sfa, bid0, tid0, sfb, bid0, tid0);
        }
      }
    }
  }

  // Signal dependent kernels on Blackwell PDL while flushing epilogue stores.
  muse_cuda_pdl_launch_dependents();

  if (tile_m + 128 <= M && tile_n + 128 <= N && ((N & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u)) {
    float* sY = reinterpret_cast<float*>(smem_ab);
    for (int32_t half = 0; half < 2; ++half) {
      __syncthreads();
      const int32_t wm_h = wm - half * 64;
      if (wm_h >= 0 && wm_h < 64) {
#pragma unroll
        for (int32_t m = 0; m < 2; ++m) {
          const int32_t r0 = wm_h + m * 16 + gid;
#pragma unroll
          for (int32_t t = 0; t < 4; ++t) {
            const int32_t c0 = wn + t * 8 + tid4 * 2;
            sY[r0 * 128 + c0 + 0] = acc[m][t][0];
            sY[r0 * 128 + c0 + 1] = acc[m][t][1];
            sY[(r0 + 8) * 128 + c0 + 0] = acc[m][t][2];
            sY[(r0 + 8) * 128 + c0 + 1] = acc[m][t][3];
          }
        }
      }
      __syncthreads();
      const int32_t col4 = (tid & 31) * 4;
      const int32_t row0 = tid >> 5;
#pragma unroll
      for (int32_t rr = 0; rr < 64; rr += 16) {
        float4 v = *reinterpret_cast<const float4*>(&sY[(rr + row0) * 128 + col4]);
        float4* dst = reinterpret_cast<float4*>(
            y + static_cast<size_t>(tile_m + half * 64 + rr + row0) * N + tile_n + col4);
        if (add_res) {
          const float4 prev = *dst;
          v.x += prev.x; v.y += prev.y; v.z += prev.z; v.w += prev.w;
        }
        *dst = v;
      }
    }
  } else {
#pragma unroll
    for (int32_t m = 0; m < 2; ++m) {
      const int32_t om0 = tile_m + wm + m * 16 + gid;
      const int32_t om1 = om0 + 8;
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t on0 = tile_n + wn + t * 8 + tid4 * 2;
        const int32_t on1 = on0 + 1;
        if (om0 < M) {
          if (on0 < N) { float& dst = y[static_cast<size_t>(om0) * N + on0]; dst = add_res ? (dst + acc[m][t][0]) : acc[m][t][0]; }
          if (on1 < N) { float& dst = y[static_cast<size_t>(om0) * N + on1]; dst = add_res ? (dst + acc[m][t][1]) : acc[m][t][1]; }
        }
        if (om1 < M) {
          if (on0 < N) { float& dst = y[static_cast<size_t>(om1) * N + on0]; dst = add_res ? (dst + acc[m][t][2]) : acc[m][t][2]; }
          if (on1 < N) { float& dst = y[static_cast<size_t>(om1) * N + on1]; dst = add_res ? (dst + acc[m][t][3]) : acc[m][t][3]; }
        }
      }
    }
  }
}
#endif  // SM120a / SM121a

// ---------------------------------------------------------------------------
// House Tail Hidden-Fusion SoloSpec kernels (exact FP32, zero-spill).
// ---------------------------------------------------------------------------

// Per-tap non-centered RMSNorm: out[k, c] = x[k, c] * rsqrt(mean(x_k^2) + eps) * w[k, c].
// Grid: (K, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_tail_fusion_norm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int32_t K,
    int32_t D,
    float eps) {
  const int32_t k = static_cast<int32_t>(blockIdx.x);
  if (k >= K || D <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const size_t off = static_cast<size_t>(k) * static_cast<size_t>(D);
  const float* xk = x + off;
  const float* wk = w + off;
  float* ok = out + off;

  float ss = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = xk[c];
    ss = fmaf(v, v, ss);
  }
  ss = muse_wave_sum(ss);
  __shared__ float s_wave[8];
  if (lane == 0) s_wave[wave] = ss;
  __syncthreads();
  float tot = 0.0f;
  if (tid < 8) tot = s_wave[tid];
  tot = muse_wave_sum(tot);
  if (tid == 0) s_wave[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = s_wave[0];
  for (int32_t c = tid; c < D; c += 256) {
    ok[c] = xk[c] * inv * wk[c];
  }
}

// Exact FP32 M=1 GEMV with optional SiLU: y[n] = (apply_silu ? silu(dot) : dot).
// Grid: ((N + 3) / 4, 1, 1), Block: 128 (4 wave32s, 1 row/wave).
extern "C" __global__ void __launch_bounds__(128) k_muse_tail_fusion_gemv(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t N,
    int32_t K,
    int32_t apply_silu) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (n >= N || K <= 0) return;

  const size_t row_off = static_cast<size_t>(n) * static_cast<size_t>(K);
  float acc = 0.0f;
  if ((K & 3) == 0) {
    const int32_t k4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w + row_off);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int32_t i = lane; i < k4; i += 32) {
      const float4 wv = w4[i];
      const float4 xv = x4[i];
      acc = fmaf(wv.x, xv.x, acc);
      acc = fmaf(wv.y, xv.y, acc);
      acc = fmaf(wv.z, xv.z, acc);
      acc = fmaf(wv.w, xv.w, acc);
    }
  } else {
    const float* wr = w + row_off;
    for (int32_t i = lane; i < K; i += 32) {
      acc = fmaf(wr[i], x[i], acc);
    }
  }
  acc = muse_wave_sum(acc);
  if (lane == 0) {
    y[n] = (apply_silu != 0) ? muse_silu(acc) : acc;
  }
}

// BF16-weight M=1 GEMV with optional SiLU for TailFusion fc_down/fc_up (2x less VRAM & BW).
// Grid: ((N + 3) / 4, 1, 1), Block: 128 (4 wave32s, 1 row/wave).
extern "C" __global__ void __launch_bounds__(128) k_muse_tail_fusion_gemv_bf16(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t N,
    int32_t K,
    int32_t apply_silu) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (n >= N || K <= 0) return;

  const size_t row_off = static_cast<size_t>(n) * static_cast<size_t>(K);
  float acc = 0.0f;
  if ((K & 3) == 0) {
    const int32_t k4 = K >> 2;
    const uint2* w2 = reinterpret_cast<const uint2*>(w_bf16 + row_off);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int32_t i = lane; i < k4; i += 32) {
      const uint2 wp = w2[i];
      const float4 xv = x4[i];
      const float w0 = __uint_as_float((wp.x & 0xFFFFu) << 16);
      const float w1 = __uint_as_float(wp.x & 0xFFFF0000u);
      const float w2f = __uint_as_float((wp.y & 0xFFFFu) << 16);
      const float w3 = __uint_as_float(wp.y & 0xFFFF0000u);
      acc = fmaf(w0, xv.x, acc);
      acc = fmaf(w1, xv.y, acc);
      acc = fmaf(w2f, xv.z, acc);
      acc = fmaf(w3, xv.w, acc);
    }
  } else {
    const uint16_t* wr = w_bf16 + row_off;
    for (int32_t i = lane; i < K; i += 32) {
      const float wf = __uint_as_float(static_cast<uint32_t>(wr[i]) << 16);
      acc = fmaf(wf, x[i], acc);
    }
  }
  acc = muse_wave_sum(acc);
  if (lane == 0) {
    y[n] = (apply_silu != 0) ? muse_silu(acc) : acc;
  }
}

// Non-centered RMSNorm(ctx_raw) * out_norm_w + in-place inject + optional depthwise slot_conv_w [3, D]:
//   pre[j, c] = h[j, c] + pos_emb[j, c] + slot_gate[j, c] * fused_ctx[c]
//   out[j, c] = pre[j, c] + w0[c]*pre[j-1, c] + w1[c]*pre[j, c] + w2[c]*pre[j+1, c]
// Optionally writes fused_ctx[c] to fused_ctx_out (when non-null) for downstream per-layer re-injection.
// Grid: (1, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_tail_fusion_norm_inject(
    const float* __restrict__ ctx_raw,
    const float* __restrict__ out_norm_w,
    const float* __restrict__ pos_emb,
    const float* __restrict__ slot_gate,
    const float* __restrict__ slot_conv_w,
    float* __restrict__ fused_ctx_out,
    float* __restrict__ h_inout,
    int32_t B,
    int32_t D,
    float eps) {
  if (B <= 0 || D <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  float ss = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = ctx_raw[c];
    ss = fmaf(v, v, ss);
  }
  ss = muse_wave_sum(ss);
  __shared__ float s_wave[8];
  if (lane == 0) s_wave[wave] = ss;
  __syncthreads();
  float tot = 0.0f;
  if (tid < 8) tot = s_wave[tid];
  tot = muse_wave_sum(tot);
  if (tid == 0) s_wave[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = s_wave[0];
  for (int32_t c = tid; c < D; c += 256) {
    const float fc = ctx_raw[c] * inv * out_norm_w[c];
    if (fused_ctx_out != nullptr) fused_ctx_out[c] = fc;
    if (slot_conv_w == nullptr) {
      for (int32_t j = 0; j < B; ++j) {
        const size_t idx = static_cast<size_t>(j) * static_cast<size_t>(D) + static_cast<size_t>(c);
        h_inout[idx] += pos_emb[idx] + slot_gate[idx] * fc;
      }
    } else {
      const float w0 = slot_conv_w[static_cast<size_t>(c)];
      const float w1 = slot_conv_w[static_cast<size_t>(D) + static_cast<size_t>(c)];
      const float w2 = slot_conv_w[static_cast<size_t>(2) * static_cast<size_t>(D) + static_cast<size_t>(c)];
      const auto load_pre = [&](int32_t j) noexcept -> float {
        const size_t idx = static_cast<size_t>(j) * static_cast<size_t>(D) + static_cast<size_t>(c);
        return h_inout[idx] + pos_emb[idx] + slot_gate[idx] * fc;
      };
      float prev = 0.0f;
      float cur = load_pre(0);
      for (int32_t j = 0; j < B; ++j) {
        const float next = (j + 1 < B) ? load_pre(j + 1) : 0.0f;
        const size_t idx = static_cast<size_t>(j) * static_cast<size_t>(D) + static_cast<size_t>(c);
        h_inout[idx] = fmaf(w0, prev, fmaf(w1, cur, fmaf(w2, next, cur)));
        prev = cur;
        cur = next;
      }
    }
  }
}

// Per-layer residual bidirectional slot conv + fused verifier context re-injection (li >= 1):
//   out[j, c] = h[j, c] + w0*h[j-1, c] + w1*h[j, c] + w2*h[j+1, c] + gate[j, c] * fused_ctx[c]
// Grid: (1, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_tail_fusion_layer_mix(
    const float* __restrict__ fused_ctx,
    const float* __restrict__ layer_slot_conv_w,
    const float* __restrict__ layer_ctx_gate,
    float* __restrict__ h_inout,
    int32_t B,
    int32_t D) {
  if (B <= 0 || D <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  for (int32_t c = tid; c < D; c += 256) {
    const float fc = fused_ctx[c];
    const float w0 = layer_slot_conv_w[static_cast<size_t>(c)];
    const float w1 = layer_slot_conv_w[static_cast<size_t>(D) + static_cast<size_t>(c)];
    const float w2 = layer_slot_conv_w[static_cast<size_t>(2) * static_cast<size_t>(D) + static_cast<size_t>(c)];
    float prev = 0.0f;
    float cur = h_inout[static_cast<size_t>(c)];
    for (int32_t j = 0; j < B; ++j) {
      const float next = (j + 1 < B) ? h_inout[static_cast<size_t>(j + 1) * static_cast<size_t>(D) + static_cast<size_t>(c)] : 0.0f;
      const size_t idx = static_cast<size_t>(j) * static_cast<size_t>(D) + static_cast<size_t>(c);
      const float g = layer_ctx_gate[idx];
      h_inout[idx] = fmaf(g, fc, fmaf(w0, prev, fmaf(w1, cur, fmaf(w2, next, cur))));
      prev = cur;
      cur = next;
    }
  }
}

// Per-layer DFlash-2-style grouped dynamic causal conv for SoloSpec TailFusion:
//   x_out[m, c] = (bk0[c] + dyn[m, g]) * x_in[m, c] + (t > 0 ? (bk1[c] + dyn[m, n_groups + g]) * x_in[m - 1, c] : 0)
// where t = m % B_blk (resetting x_prev at per-stream block boundaries), g = c / group_size.
// Grid: ((D + 255) / 256, M, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_tail_fusion_dyn_conv(
    const float* __restrict__ x_in,
    const float* __restrict__ bk_base,
    const float* __restrict__ dyn_proj,
    float* __restrict__ x_out,
    int32_t M,
    int32_t B_blk,
    int32_t D,
    int32_t group_size) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (c >= D || m >= M || B_blk <= 0 || group_size <= 0) return;

  const int32_t t = m % B_blk;
  const int32_t n_groups = D / group_size;
  const int32_t grp = c / group_size;
  const float* bk0 = bk_base;
  const float* bk1 = bk_base + static_cast<size_t>(D);
  const float* dt = dyn_proj + static_cast<size_t>(m) * static_cast<size_t>(2 * n_groups);
  const float w0 = bk0[c] + dt[grp];
  const float w1 = bk1[c] + dt[n_groups + grp];

  const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(c);
  const float x_cur = x_in[idx];
  const float x_prev = (t > 0) ? x_in[idx - static_cast<size_t>(D)] : 0.0f;
  x_out[idx] = fmaf(w0, x_cur, w1 * x_prev);
}

// Batched non-centered RMSNorm with shared 1D weight w[D] for Core->Readout bridge:
//   out[m, c] = x[m, c] * rsqrt(mean(x_m^2) + eps) * w[c]
// Grid: (M, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_tail_fusion_bridge_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || D <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const size_t off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float* xm = x + off;
  float* om = out + off;

  float ss = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = xm[c];
    ss = fmaf(v, v, ss);
  }
  ss = muse_wave_sum(ss);
  __shared__ float s_wave[8];
  if (lane == 0) s_wave[wave] = ss;
  __syncthreads();
  float tot = 0.0f;
  if (tid < 8) tot = s_wave[tid];
  tot = muse_wave_sum(tot);
  if (tid == 0) s_wave[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = s_wave[0];
  for (int32_t c = tid; c < D; c += 256) {
    om[c] = xm[c] * inv * w[c];
  }
}

// Batched FP32 GEMM for small M (Core->Readout bridge):
//   y[m, n] = (add_residual ? y[m, n] : 0) + (apply_silu ? silu(dot(w[n], x[m])) : dot(w[n], x[m]))
// Grid: ((N + 3) / 4, M, 1), Block: 128 (4 wave32s, 1 output row/wave).
extern "C" __global__ void __launch_bounds__(128) k_muse_tail_fusion_gemm_m(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t apply_silu,
    int32_t add_residual) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || n >= N || K <= 0) return;

  const size_t w_off = static_cast<size_t>(n) * static_cast<size_t>(K);
  const size_t x_off = static_cast<size_t>(m) * static_cast<size_t>(K);
  float acc = 0.0f;
  if ((K & 3) == 0) {
    const int32_t k4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w + w_off);
    const float4* x4 = reinterpret_cast<const float4*>(x + x_off);
    for (int32_t i = lane; i < k4; i += 32) {
      const float4 wv = w4[i];
      const float4 xv = x4[i];
      acc = fmaf(wv.x, xv.x, acc);
      acc = fmaf(wv.y, xv.y, acc);
      acc = fmaf(wv.z, xv.z, acc);
      acc = fmaf(wv.w, xv.w, acc);
    }
  } else {
    const float* wr = w + w_off;
    const float* xr = x + x_off;
    for (int32_t i = lane; i < K; i += 32) {
      acc = fmaf(wr[i], xr[i], acc);
    }
  }
  acc = muse_wave_sum(acc);
  if (lane == 0) {
    const float v = (apply_silu != 0) ? muse_silu(acc) : acc;
    const size_t y_idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
    y[y_idx] = (add_residual != 0) ? (y[y_idx] + v) : v;
  }
}

// Copies n_elems floats on GPU: dst[i] = src[src_off_elems + i].
// Grid: ((n_elems + 255) / 256, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_tail_fusion_copy(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t src_off_elems,
    int32_t n_elems) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (i >= n_elems) return;
  dst[i] = src[static_cast<size_t>(src_off_elems) + static_cast<size_t>(i)];
}

// Fused TailFusion accepted-tap copy driven directly from TreeVerify's device path & keep:
//   last_node = clamp(dev_path[clamp(*dev_keep, 1, V_b) - 1], 0, V_b - 1)
//   dst[i] = src[(row_base + last_node) * n_elems + i]
// Grid: ((n_elems + 255) / 256, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_tail_fusion_copy_from_path(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int32_t* __restrict__ dev_path,
    const int32_t* __restrict__ dev_keep,
    int32_t row_base,
    int32_t V_b,
    int32_t n_elems) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (i >= n_elems || V_b <= 0) return;
  const int32_t kp = max(1, min(V_b, *dev_keep));
  const int32_t last_node = max(0, min(V_b - 1, dev_path[kp - 1]));
  const size_t src_off = static_cast<size_t>(row_base + last_node) * static_cast<size_t>(n_elems);
  dst[i] = src[src_off + static_cast<size_t>(i)];
}

// Batched per-tap non-centered RMSNorm for TapCrossAttn ring commit:
//   out[m, k, c] = x[m, k, c] * rsqrt(mean(x_{m,k}^2) + eps) * w[k, c]
// Grid: (K, M, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_tail_fusion_norm_batch(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int32_t M,
    int32_t K,
    int32_t D,
    float eps) {
  const int32_t k = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || k >= K || D <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const size_t w_off = static_cast<size_t>(k) * static_cast<size_t>(D);
  const size_t x_off = (static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)) * static_cast<size_t>(D);
  const float* xk = x + x_off;
  const float* wk = w + w_off;
  float* ok = out + x_off;

  float ss = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = xk[c];
    ss = fmaf(v, v, ss);
  }
  ss = muse_wave_sum(ss);
  __shared__ float s_wave[8];
  if (lane == 0) s_wave[wave] = ss;
  __syncthreads();
  float tot = 0.0f;
  if (tid < 8) tot = s_wave[tid];
  tot = muse_wave_sum(tot);
  if (tid == 0) s_wave[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = s_wave[0];
  for (int32_t c = tid; c < D; c += 256) {
    ok[c] = xk[c] * inv * wk[c];
  }
}

// Batched BF16-weight GEMM for TailFusion ring commit (fc_down/fc_up stored as BF16 on AQL):
//   y[m, n] = (add_residual ? y[m, n] : 0) + (apply_silu ? silu(dot(w[n], x[m])) : dot(w[n], x[m]))
// Grid: ((N + 3) / 4, M, 1), Block: 128 (4 wave32s, 1 output row/wave).
extern "C" __global__ void __launch_bounds__(128) k_muse_tail_fusion_gemm_m_bf16(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t apply_silu,
    int32_t add_residual) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || n >= N || K <= 0) return;

  const size_t w_off = static_cast<size_t>(n) * static_cast<size_t>(K);
  const size_t x_off = static_cast<size_t>(m) * static_cast<size_t>(K);
  float acc = 0.0f;
  if ((K & 3) == 0) {
    const int32_t k4 = K >> 2;
    const uint2* w2 = reinterpret_cast<const uint2*>(w_bf16 + w_off);
    const float4* x4 = reinterpret_cast<const float4*>(x + x_off);
    for (int32_t i = lane; i < k4; i += 32) {
      const uint2 wp = w2[i];
      const float4 xv = x4[i];
      acc = fmaf(__uint_as_float((wp.x & 0xFFFFu) << 16), xv.x, acc);
      acc = fmaf(__uint_as_float(wp.x & 0xFFFF0000u), xv.y, acc);
      acc = fmaf(__uint_as_float((wp.y & 0xFFFFu) << 16), xv.z, acc);
      acc = fmaf(__uint_as_float(wp.y & 0xFFFF0000u), xv.w, acc);
    }
  } else {
    const uint16_t* wr = w_bf16 + w_off;
    const float* xr = x + x_off;
    for (int32_t i = lane; i < K; i += 32) {
      acc = fmaf(__uint_as_float(static_cast<uint32_t>(wr[i]) << 16), xr[i], acc);
    }
  }
  acc = muse_wave_sum(acc);
  if (lane == 0) {
    const float v = (apply_silu != 0) ? muse_silu(acc) : acc;
    const size_t y_idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
    y[y_idx] = (add_residual != 0) ? (y[y_idx] + v) : v;
  }
}

// Register-tiled multi-row BF16-weight GEMM with optional device-driven active-row cap.
// Reads each BF16 weight row once per TM=8 tile across up to 8 FP32 input rows using explicit
// scalar accumulators (zero dynamic local array indexing -> zero VGPR spill on gfx1201).
// When dev_kp != nullptr: m_eff = min(max(1, min(V_b, *dev_kp)), M); unused tiles exit immediately.
// Grid: ((N + 3) / 4, (M + 7) / 8, 1), Block: 128 (4 wave32s, 1 output row/wave).
extern "C" __global__ void __launch_bounds__(128) k_muse_tail_fusion_gemm_m_bf16_tiled(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int32_t* __restrict__ dev_kp,
    int32_t M,
    int32_t V_b,
    int32_t N,
    int32_t K,
    int32_t apply_silu,
    int32_t add_residual) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t m_eff = (dev_kp != nullptr) ? min(max(1, min(V_b, *dev_kp)), M) : M;
  const int32_t m0 = static_cast<int32_t>(blockIdx.y) * 8;
  if (m0 >= m_eff || n >= N || K <= 0) return;

  const int32_t m_tile = min(8, m_eff - m0);
  const size_t w_off = static_cast<size_t>(n) * static_cast<size_t>(K);
  const size_t k_sz = static_cast<size_t>(K);
  auto store_row = [&](int32_t r, float acc) {
    acc = muse_wave_sum(acc);
    if (lane == 0) {
      const float v = (apply_silu != 0) ? muse_silu(acc) : acc;
      const size_t y_idx = static_cast<size_t>(m0 + r) * static_cast<size_t>(N) + static_cast<size_t>(n);
      y[y_idx] = (add_residual != 0) ? (y[y_idx] + v) : v;
    }
  };
  auto unpack_fma4 = [](const uint2& wp, const float4& xv, float& acc) {
    acc = fmaf(__uint_as_float((wp.x & 0xFFFFu) << 16), xv.x, acc);
    acc = fmaf(__uint_as_float(wp.x & 0xFFFF0000u), xv.y, acc);
    acc = fmaf(__uint_as_float((wp.y & 0xFFFFu) << 16), xv.z, acc);
    acc = fmaf(__uint_as_float(wp.y & 0xFFFF0000u), xv.w, acc);
  };

  if (m_tile == 1) {
    float a0 = 0.0f;
    const float* x0 = x + static_cast<size_t>(m0) * k_sz;
    if ((K & 3) == 0) {
      const int32_t k4 = K >> 2;
      const uint2* w2 = reinterpret_cast<const uint2*>(w_bf16 + w_off);
      const float4* x4_0 = reinterpret_cast<const float4*>(x0);
      for (int32_t i = lane; i < k4; i += 32) {
        unpack_fma4(w2[i], x4_0[i], a0);
      }
    } else {
      const uint16_t* wr = w_bf16 + w_off;
      for (int32_t i = lane; i < K; i += 32) {
        const float wf = __uint_as_float(static_cast<uint32_t>(wr[i]) << 16);
        a0 = fmaf(wf, x0[i], a0);
      }
    }
    store_row(0, a0);
  } else if (m_tile <= 4) {
    const int32_t mt1 = m_tile - 1;
    const float* x0 = x + static_cast<size_t>(m0) * k_sz;
    const float* x1 = x + static_cast<size_t>(m0 + min(1, mt1)) * k_sz;
    const float* x2 = x + static_cast<size_t>(m0 + min(2, mt1)) * k_sz;
    const float* x3 = x + static_cast<size_t>(m0 + min(3, mt1)) * k_sz;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if ((K & 3) == 0) {
      const int32_t k4 = K >> 2;
      const uint2* w2 = reinterpret_cast<const uint2*>(w_bf16 + w_off);
      const float4* x4_0 = reinterpret_cast<const float4*>(x0);
      const float4* x4_1 = reinterpret_cast<const float4*>(x1);
      const float4* x4_2 = reinterpret_cast<const float4*>(x2);
      const float4* x4_3 = reinterpret_cast<const float4*>(x3);
      for (int32_t i = lane; i < k4; i += 32) {
        const uint2 wp = w2[i];
        unpack_fma4(wp, x4_0[i], a0);
        unpack_fma4(wp, x4_1[i], a1);
        unpack_fma4(wp, x4_2[i], a2);
        unpack_fma4(wp, x4_3[i], a3);
      }
    } else {
      const uint16_t* wr = w_bf16 + w_off;
      for (int32_t i = lane; i < K; i += 32) {
        const float wf = __uint_as_float(static_cast<uint32_t>(wr[i]) << 16);
        a0 = fmaf(wf, x0[i], a0);
        a1 = fmaf(wf, x1[i], a1);
        a2 = fmaf(wf, x2[i], a2);
        a3 = fmaf(wf, x3[i], a3);
      }
    }
    store_row(0, a0);
    if (m_tile > 1) store_row(1, a1);
    if (m_tile > 2) store_row(2, a2);
    if (m_tile > 3) store_row(3, a3);
  } else {
    const int32_t mt1 = m_tile - 1;
    const float* x0 = x + static_cast<size_t>(m0) * k_sz;
    const float* x1 = x + static_cast<size_t>(m0 + min(1, mt1)) * k_sz;
    const float* x2 = x + static_cast<size_t>(m0 + min(2, mt1)) * k_sz;
    const float* x3 = x + static_cast<size_t>(m0 + min(3, mt1)) * k_sz;
    const float* x4 = x + static_cast<size_t>(m0 + min(4, mt1)) * k_sz;
    const float* x5 = x + static_cast<size_t>(m0 + min(5, mt1)) * k_sz;
    const float* x6 = x + static_cast<size_t>(m0 + min(6, mt1)) * k_sz;
    const float* x7 = x + static_cast<size_t>(m0 + min(7, mt1)) * k_sz;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    if ((K & 3) == 0) {
      const int32_t k4 = K >> 2;
      const uint2* w2 = reinterpret_cast<const uint2*>(w_bf16 + w_off);
      const float4* x4_0 = reinterpret_cast<const float4*>(x0);
      const float4* x4_1 = reinterpret_cast<const float4*>(x1);
      const float4* x4_2 = reinterpret_cast<const float4*>(x2);
      const float4* x4_3 = reinterpret_cast<const float4*>(x3);
      const float4* x4_4 = reinterpret_cast<const float4*>(x4);
      const float4* x4_5 = reinterpret_cast<const float4*>(x5);
      const float4* x4_6 = reinterpret_cast<const float4*>(x6);
      const float4* x4_7 = reinterpret_cast<const float4*>(x7);
      for (int32_t i = lane; i < k4; i += 32) {
        const uint2 wp = w2[i];
        unpack_fma4(wp, x4_0[i], a0);
        unpack_fma4(wp, x4_1[i], a1);
        unpack_fma4(wp, x4_2[i], a2);
        unpack_fma4(wp, x4_3[i], a3);
        unpack_fma4(wp, x4_4[i], a4);
        unpack_fma4(wp, x4_5[i], a5);
        unpack_fma4(wp, x4_6[i], a6);
        unpack_fma4(wp, x4_7[i], a7);
      }
    } else {
      const uint16_t* wr = w_bf16 + w_off;
      for (int32_t i = lane; i < K; i += 32) {
        const float wf = __uint_as_float(static_cast<uint32_t>(wr[i]) << 16);
        a0 = fmaf(wf, x0[i], a0);
        a1 = fmaf(wf, x1[i], a1);
        a2 = fmaf(wf, x2[i], a2);
        a3 = fmaf(wf, x3[i], a3);
        a4 = fmaf(wf, x4[i], a4);
        a5 = fmaf(wf, x5[i], a5);
        a6 = fmaf(wf, x6[i], a6);
        a7 = fmaf(wf, x7[i], a7);
      }
    }
    store_row(0, a0);
    store_row(1, a1);
    store_row(2, a2);
    store_row(3, a3);
    store_row(4, a4);
    if (m_tile > 5) store_row(5, a5);
    if (m_tile > 6) store_row(6, a6);
    if (m_tile > 7) store_row(7, a7);
  }
}

// Gathers the last n_eff = min(clamp(*dev_kp, 1, V_b), max_cap) accepted-path raw tap rows.
// Grid: ((in_d + 255) / 256, max_cap, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_tail_fusion_gather_path_taps(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int32_t* __restrict__ dev_path,
    const int32_t* __restrict__ dev_kp,
    int32_t row_base,
    int32_t V_b,
    int32_t in_d,
    int32_t max_cap) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t k = static_cast<int32_t>(blockIdx.y);
  if (i >= in_d || k >= max_cap || V_b <= 0 || max_cap <= 0) return;
  const int32_t kp = max(1, min(V_b, *dev_kp));
  const int32_t n_eff = min(kp, max_cap);
  if (k >= n_eff) return;
  const int32_t nid = max(0, min(V_b - 1, dev_path[kp - n_eff + k]));
  const size_t src_off = static_cast<size_t>(row_base + nid) * static_cast<size_t>(in_d);
  dst[static_cast<size_t>(k) * static_cast<size_t>(in_d) + static_cast<size_t>(i)] =
      src[src_off + static_cast<size_t>(i)];
}

// Writes projected K_tap/V_tap F32 rows into a slot's BF16 rolling ring [L, W, 2, d_tap].
// Grid: ((d_tap + 255) / 256, max_cap, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_tail_fusion_ring_store_bf16(
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    uint16_t* __restrict__ ring_bf16,
    const int32_t* __restrict__ dev_kp,
    int32_t layer_idx,
    int32_t W,
    int32_t d_tap,
    int32_t max_cap,
    int32_t V_b,
    int32_t base_pos) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t k = static_cast<int32_t>(blockIdx.y);
  if (c >= d_tap || k >= max_cap || W <= 0 || layer_idx < 0 || max_cap <= 0) return;
  int32_t pos_k = base_pos + k;
  if (dev_kp != nullptr) {
    const int32_t kp = max(1, min(V_b, *dev_kp));
    const int32_t n_eff = min(kp, max_cap);
    if (k >= n_eff) return;
    pos_k = base_pos + (kp - n_eff) + k;
  }
  const int32_t ridx = pos_k % W;
  const size_t src_idx = static_cast<size_t>(k) * static_cast<size_t>(d_tap) + static_cast<size_t>(c);
  const size_t dst_off =
      ((static_cast<size_t>(layer_idx) * static_cast<size_t>(W) + static_cast<size_t>(ridx)) * 2u) *
          static_cast<size_t>(d_tap) +
      static_cast<size_t>(c);
  ring_bf16[dst_off] = dev_f32_to_bf16_rn(k_f32[src_idx]);
  ring_bf16[dst_off + static_cast<size_t>(d_tap)] = dev_f32_to_bf16_rn(v_f32[src_idx]);
}

// Rolling multi-position fused-tap cross-attention (TapCrossAttn), strictly zero-spill
// (online softmax with 0 shared memory and 0 local arrays; fast 1-pass for hd <= 128).
// Grid: (H, M, 1), Block: 32 (1 wave32 per (head, draft row)).
extern "C" __global__ void __launch_bounds__(32) k_muse_tail_fusion_tap_attn(
    const float* __restrict__ q,
    const uint64_t* __restrict__ row_ring_ptrs,
    const int32_t* __restrict__ row_ring_pos,
    const int32_t* __restrict__ row_j,
    const float* __restrict__ rel_bias_l,
    float* __restrict__ out,
    int32_t M,
    int32_t H,
    int32_t hd,
    int32_t W,
    int32_t layer_idx,
    float scale) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (h >= H || m >= M || hd <= 0 || W <= 0 || layer_idx < 0) return;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t d_tap = H * hd;
  const size_t q_off = static_cast<size_t>(m) * static_cast<size_t>(d_tap) +
                       static_cast<size_t>(h) * static_cast<size_t>(hd);
  const float* q_row = q + q_off;
  float* o_row = out + q_off;

  const uint64_t ring_va = row_ring_ptrs[m];
  const int32_t win_pos = row_ring_pos[m];
  if (ring_va == 0ull || win_pos <= 0) {
    for (int32_t i = lane; i < hd; i += 32) o_row[i] = 0.0f;
    return;
  }

  const int32_t W_eff = (win_pos < W) ? win_pos : W;
  const int32_t start_p = win_pos - W_eff;
  const int32_t j = row_j[m];
  const int32_t rb_max = W + 15;
  const uint16_t* ring_l =
      reinterpret_cast<const uint16_t*>(ring_va) +
      static_cast<size_t>(layer_idx) * static_cast<size_t>(W) * 2u * static_cast<size_t>(d_tap);
  const float* rb_row = rel_bias_l + static_cast<size_t>(h) * static_cast<size_t>(W + 16);

  if (hd <= 128) {
    const int32_t i0 = lane;
    const int32_t i1 = lane + 32;
    const int32_t i2 = lane + 64;
    const int32_t i3 = lane + 96;
    const float q0 = (i0 < hd) ? q_row[i0] : 0.0f;
    const float q1 = (i1 < hd) ? q_row[i1] : 0.0f;
    const float q2 = (i2 < hd) ? q_row[i2] : 0.0f;
    const float q3 = (i3 < hd) ? q_row[i3] : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    for (int32_t w = 0; w < W_eff; ++w) {
      const int32_t ridx = (start_p + w) % W;
      const uint16_t* k_row =
          ring_l + (static_cast<size_t>(ridx) * 2u) * static_cast<size_t>(d_tap) +
          static_cast<size_t>(h) * static_cast<size_t>(hd);
      const uint16_t* v_row = k_row + static_cast<size_t>(d_tap);
      float dot = 0.0f;
      if (i0 < hd) dot = fmaf(q0, __uint_as_float(static_cast<uint32_t>(k_row[i0]) << 16), dot);
      if (i1 < hd) dot = fmaf(q1, __uint_as_float(static_cast<uint32_t>(k_row[i1]) << 16), dot);
      if (i2 < hd) dot = fmaf(q2, __uint_as_float(static_cast<uint32_t>(k_row[i2]) << 16), dot);
      if (i3 < hd) dot = fmaf(q3, __uint_as_float(static_cast<uint32_t>(k_row[i3]) << 16), dot);
      dot = muse_wave_sum(dot);
      int32_t dist = (W_eff - w) + j;
      if (dist > rb_max) dist = rb_max;
      const float sc = fmaf(dot, scale, rb_row[dist]);
      const float n_max = (w == 0) ? sc : fmaxf(m_max, sc);
      const float alpha = (w == 0) ? 0.0f : expf(m_max - n_max);
      const float p = expf(sc - n_max);
      m_max = n_max;
      l_sum = fmaf(l_sum, alpha, p);
      if (i0 < hd) o0 = fmaf(o0, alpha, p * __uint_as_float(static_cast<uint32_t>(v_row[i0]) << 16));
      if (i1 < hd) o1 = fmaf(o1, alpha, p * __uint_as_float(static_cast<uint32_t>(v_row[i1]) << 16));
      if (i2 < hd) o2 = fmaf(o2, alpha, p * __uint_as_float(static_cast<uint32_t>(v_row[i2]) << 16));
      if (i3 < hd) o3 = fmaf(o3, alpha, p * __uint_as_float(static_cast<uint32_t>(v_row[i3]) << 16));
    }
    const float inv_l = 1.0f / l_sum;
    if (i0 < hd) o_row[i0] = o0 * inv_l;
    if (i1 < hd) o_row[i1] = o1 * inv_l;
    if (i2 < hd) o_row[i2] = o2 * inv_l;
    if (i3 < hd) o_row[i3] = o3 * inv_l;
    return;
  }

  float m_max = -3.402823466e+38f;
  float l_sum = 0.0f;
  for (int32_t w = 0; w < W_eff; ++w) {
    const int32_t ridx = (start_p + w) % W;
    const uint16_t* k_row =
        ring_l + (static_cast<size_t>(ridx) * 2u) * static_cast<size_t>(d_tap) +
        static_cast<size_t>(h) * static_cast<size_t>(hd);
    float dot = 0.0f;
    for (int32_t i = lane; i < hd; i += 32) {
      dot = fmaf(q_row[i], __uint_as_float(static_cast<uint32_t>(k_row[i]) << 16), dot);
    }
    dot = muse_wave_sum(dot);
    int32_t dist = (W_eff - w) + j;
    if (dist > rb_max) dist = rb_max;
    const float sc = fmaf(dot, scale, rb_row[dist]);
    const float n_max = (w == 0) ? sc : fmaxf(m_max, sc);
    const float alpha = (w == 0) ? 0.0f : expf(m_max - n_max);
    m_max = n_max;
    l_sum = fmaf(l_sum, alpha, expf(sc - n_max));
  }
  const float inv_l = 1.0f / l_sum;
  for (int32_t c0 = 0; c0 < hd; c0 += 128) {
    const int32_t i0 = c0 + lane;
    const int32_t i1 = c0 + lane + 32;
    const int32_t i2 = c0 + lane + 64;
    const int32_t i3 = c0 + lane + 96;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int32_t w = 0; w < W_eff; ++w) {
      const int32_t ridx = (start_p + w) % W;
      const uint16_t* k_row =
          ring_l + (static_cast<size_t>(ridx) * 2u) * static_cast<size_t>(d_tap) +
          static_cast<size_t>(h) * static_cast<size_t>(hd);
      const uint16_t* v_row = k_row + static_cast<size_t>(d_tap);
      float dot = 0.0f;
      for (int32_t i = lane; i < hd; i += 32) {
        dot = fmaf(q_row[i], __uint_as_float(static_cast<uint32_t>(k_row[i]) << 16), dot);
      }
      dot = muse_wave_sum(dot);
      int32_t dist = (W_eff - w) + j;
      if (dist > rb_max) dist = rb_max;
      const float p = expf(fmaf(dot, scale, rb_row[dist]) - m_max) * inv_l;
      if (i0 < hd) o0 = fmaf(p, __uint_as_float(static_cast<uint32_t>(v_row[i0]) << 16), o0);
      if (i1 < hd) o1 = fmaf(p, __uint_as_float(static_cast<uint32_t>(v_row[i1]) << 16), o1);
      if (i2 < hd) o2 = fmaf(p, __uint_as_float(static_cast<uint32_t>(v_row[i2]) << 16), o2);
      if (i3 < hd) o3 = fmaf(p, __uint_as_float(static_cast<uint32_t>(v_row[i3]) << 16), o3);
    }
    if (i0 < hd) o_row[i0] = o0;
    if (i1 < hd) o_row[i1] = o1;
    if (i2 < hd) o_row[i2] = o2;
    if (i3 < hd) o_row[i3] = o3;
  }
}

// In-block soft-embedding refine: converts pass p's top-K logits at row (b*B + j - 1)
// into a normalized top-K probability distribution in soft_toks/soft_probs/soft_cnts
// at row (b*B + j) for j = 1..B-1 (anchor row b*B + 0 stays untouched).
// Grid: (C * (B - 1), 1, 1), Block: 32 (1 wave32 per refined slot).
extern "C" __global__ void __launch_bounds__(32) k_muse_solospec_refine_soft_carry(
    const float* __restrict__ topk_vals,
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ soft_toks,
    float* __restrict__ soft_probs,
    int32_t* __restrict__ soft_cnts,
    int32_t B,
    int32_t Ktop,
    int32_t Kcarry,
    int32_t Kmax) {
  if (B <= 1 || Ktop <= 0 || Kcarry <= 0 || Kmax <= 0) return;
  const int32_t idx = static_cast<int32_t>(blockIdx.x);
  const int32_t b = idx / (B - 1);
  const int32_t j = 1 + (idx % (B - 1));
  const int32_t src_row = b * B + (j - 1);
  const int32_t dst_row = b * B + j;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t K = min(32, min(Kcarry, min(Ktop, Kmax)));

  int32_t tok = -1;
  float val = -1e30f;
  bool valid = false;
  if (lane < K) {
    tok = topk_ids[static_cast<size_t>(src_row) * static_cast<size_t>(Ktop) + static_cast<size_t>(lane)];
    val = topk_vals[static_cast<size_t>(src_row) * static_cast<size_t>(Ktop) + static_cast<size_t>(lane)];
    valid = (tok >= 0 && isfinite(val));
    if (!valid) val = -1e30f;
  }
  const float mx = muse_wave_max(val);
  const float e = valid ? expf(val - mx) : 0.0f;
  const float sum = muse_wave_sum(e);
  if (sum > 0.0f) {
    if (lane < K) {
      const size_t dst_off = static_cast<size_t>(dst_row) * static_cast<size_t>(Kmax) + static_cast<size_t>(lane);
      soft_toks[dst_off] = valid ? tok : 0;
      soft_probs[dst_off] = valid ? (e / sum) : 0.0f;
    }
    if (lane == 0) soft_cnts[dst_row] = K;
  }
}

// Precompute BF16 LiteTree codebook [V, R] = scale * (E[V, D] @ W[R, D]^T + bias[R]) once at load.
// Grid: (V, 1, 1), Block: 128 (4 wave32s; E[v] stays hot in L1 across all R rows).
extern "C" __global__ void __launch_bounds__(128) k_muse_litetree_embed_cb(
    const uint8_t* __restrict__ emb_w,
    const uint16_t* __restrict__ emb_sc,
    int32_t emb_sc_stride,
    int32_t fmt,
    const float* __restrict__ w_mat,
    const float* __restrict__ bias,
    uint16_t* __restrict__ out_bf16,
    int32_t V,
    int32_t R,
    int32_t D,
    float scale) {
  const int32_t v = static_cast<int32_t>(blockIdx.x);
  if (v >= V || R <= 0 || D <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const size_t e_off = static_cast<size_t>(v) * static_cast<size_t>(D);
  const uint16_t* sc_row = (fmt == 0 && emb_sc != nullptr)
      ? (emb_sc + static_cast<size_t>(v) * static_cast<size_t>(emb_sc_stride))
      : nullptr;

  for (int32_t r = wave; r < R; r += 4) {
    const float* wr = w_mat + static_cast<size_t>(r) * static_cast<size_t>(D);
    float acc = 0.0f;
    for (int32_t c = lane; c < D; c += 32) {
      float e = 0.0f;
      if (fmt == 0) {
        const int8_t q = reinterpret_cast<const int8_t*>(emb_w)[e_off + static_cast<size_t>(c)];
        e = dev_f16_to_f32(sc_row[c >> 5]) * static_cast<float>(q);
      } else if (fmt == 1) {
        e = dev_bf16_to_f32(reinterpret_cast<const uint16_t*>(emb_w)[e_off + static_cast<size_t>(c)]);
      } else {
        e = reinterpret_cast<const float*>(emb_w)[e_off + static_cast<size_t>(c)];
      }
      acc = fmaf(e, wr[c], acc);
    }
    acc = muse_wave_sum(acc);
    if (lane == 0) {
      const float b = (bias != nullptr) ? bias[r] : 0.0f;
      out_bf16[static_cast<size_t>(v) * static_cast<size_t>(R) + static_cast<size_t>(r)] =
          dev_f32_to_bf16_rn((acc + b) * scale);
    }
  }
}

// Per-step LiteTree context projection: out[m, r] = scale * (dot(h[m, :], w_ctx[r, :]) + b_ctx[r]).
// Grid: ((R + 3) / 4, M, 1), Block: 128 (4 wave32s).
extern "C" __global__ void __launch_bounds__(128) k_muse_litetree_ctx_proj(
    const float* __restrict__ h_in,
    const float* __restrict__ w_ctx,
    const float* __restrict__ b_ctx,
    float* __restrict__ out_f32,
    int32_t M,
    int32_t R,
    int32_t D,
    float scale) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t r = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (r >= R || m >= M || D <= 0) return;

  const float* hm = h_in + static_cast<size_t>(m) * static_cast<size_t>(D);
  const float* wr = w_ctx + static_cast<size_t>(r) * static_cast<size_t>(D);
  float acc = 0.0f;
  if ((D & 3) == 0) {
    const int32_t d4 = D >> 2;
    const float4* h4 = reinterpret_cast<const float4*>(hm);
    const float4* w4 = reinterpret_cast<const float4*>(wr);
    for (int32_t i = lane; i < d4; i += 32) {
      const float4 hv = h4[i];
      const float4 wv = w4[i];
      acc = fmaf(hv.x, wv.x, acc);
      acc = fmaf(hv.y, wv.y, acc);
      acc = fmaf(hv.z, wv.z, acc);
      acc = fmaf(hv.w, wv.w, acc);
    }
  } else {
    for (int32_t c = lane; c < D; c += 32) acc = fmaf(hm[c], wr[c], acc);
  }
  acc = muse_wave_sum(acc);
  if (lane == 0) {
    const float b = (b_ctx != nullptr) ? b_ctx[r] : 0.0f;
    out_f32[static_cast<size_t>(m) * static_cast<size_t>(R) + static_cast<size_t>(r)] = (acc + b) * scale;
  }
}

// ---------------------------------------------------------------------------
// Opt-in M==1 Exact-Gate Sparse MLP (--mlp-sparse-keep < 1.0, graph-capturable).
// Works identically on AMD gfx1151 (AQL/HIP) and NVIDIA sm_86/sm_120 (CUDA):
//   1) k_muse_mxfp4_mlp_gate_m1_q8: exact MXFP4 gate_proj -> silu(g) + 512-bin log hist
//   2) k_muse_mlp_sparse_select: 2 KB hist scan -> deterministic scalar tau + self-zero hist
//   3) k_muse_mxfp4_mlp_up_sparse_m1_q8: direct threshold-gated up_proj (0 indirection)
//   4) k_muse_mxfp4_mlp_down_sparse_m1: P=246 coalesced row-streaming over [H, D] mlp_down_t
//   5) k_muse_mlp_down_sparse_reduce: deterministic P-way reduction -> delta[0..D-1]
// ---------------------------------------------------------------------------

__device__ __forceinline__ int32_t muse_sparse_bin(float a) noexcept {
  if (!(a > 1e-6f)) return 0;
  const int32_t b = static_cast<int32_t>((log2f(a) + 12.0f) * 32.0f);
  return (b < 1) ? 1 : ((b > 511) ? 511 : b);
}

__device__ __forceinline__ float muse_sparse_bin_lo(int32_t b) noexcept {
  return (b <= 0) ? 0.0f : exp2f(static_cast<float>(b) * (1.0f / 32.0f) - 12.0f);
}

__device__ __forceinline__ float muse_mxfp4_row_dot_q8(
    const uint4* __restrict__ wrow,
    const uint8_t* __restrict__ srow,
    const uint4* __restrict__ x4,
    const float* __restrict__ x_qd,
    int32_t nblk,
    int32_t row,
    int32_t lane) noexcept {
  float acc = 0.0f;
  auto step_blk = [&](int32_t bi) __attribute__((always_inline)) {
    const uint4 wq = muse_ld_cs_v4_u32(&wrow[bi]);
    const float hs = dev_mxfp4_half_scale(muse_ld_cs_u8(&srow[bi])) * x_qd[bi];
    const uint4 xa = x4[bi * 2 + 0];
    const uint4 xb = x4[bi * 2 + 1];
    acc = fmaf(hs, static_cast<float>(muse_dot_mxfp4x32_q8(wq, xa, xb)), acc);
  };
#if !defined(__CUDACC__)
#if !ANNUL_AMD_GFX12
  if ((nblk & 15) == 0 && nblk >= 48) {
    const int32_t b_start = muse_mxfp4_gemv_b_start(nblk, row);
#else
  if ((nblk & 31) == 0 && nblk >= 128) {
    const int32_t b_start = (row & 3) << 5;
#endif
    int32_t b = b_start + lane;
#pragma unroll 1
    for (; b + 32 < nblk; b += 64) { step_blk(b); step_blk(b + 32); }
    if (b < nblk) step_blk(b);
    b = lane;
#pragma unroll 1
    for (; b + 32 < b_start; b += 64) { step_blk(b); step_blk(b + 32); }
    if (b < b_start) step_blk(b);
  } else
#endif
  {
    (void)row;
    int32_t b = lane;
#pragma unroll 1
    for (; b + 32 < nblk; b += 64) { step_blk(b); step_blk(b + 32); }
    for (; b < nblk; b += 32) { step_blk(b); }
  }
  return muse_wave_sum(acc);
}

// Grid: ((H + 3) / 4, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_muse_mxfp4_mlp_gate_m1_q8(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    float* __restrict__ gate_silu,
    uint32_t* __restrict__ hist,
    int32_t H,
    int32_t K) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (row >= H) return;

  const int32_t nblk = K >> 5;
  const uint4* wrow = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(row) * nblk * 16u);
  const uint8_t* srow = w_sc + static_cast<size_t>(row) * sc_stride;
  const float acc = muse_mxfp4_row_dot_q8(
      wrow, srow, reinterpret_cast<const uint4*>(x_qs), x_qd, nblk, row, lane);
  if (lane == 0) {
    const float v = muse_silu(acc);
    gate_silu[row] = v;
    if (hist != nullptr) atomicAdd(&hist[muse_sparse_bin(fabsf(v))], 1u);
  }
}

// Grid: (1, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_mlp_sparse_select(
    const float* __restrict__ gate_silu,
    uint32_t* __restrict__ hist,
    float* __restrict__ tau_out,
    int32_t H,
    int32_t K_keep) {
  (void)gate_silu;
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  if (K_keep >= H) {
    hist[tid] = 0u;
    hist[tid + 256u] = 0u;
    if (tid == 0u) tau_out[0] = 0.0f;
    return;
  }
  __shared__ uint32_t s_hist[512];
  s_hist[tid] = hist[tid];
  s_hist[tid + 256u] = hist[tid + 256u];
  hist[tid] = 0u;
  hist[tid + 256u] = 0u;
  __syncthreads();
  if (tid == 0u) {
    uint32_t cum = 0u;
    int32_t tau_bin = 0;
    const uint32_t target = static_cast<uint32_t>(K_keep);
    for (int32_t b = 511; b >= 0; --b) {
      cum += s_hist[b];
      if (cum >= target) { tau_bin = b; break; }
    }
    tau_out[0] = muse_sparse_bin_lo(tau_bin);
  }
}

// Grid: ((H + 3) / 4, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_muse_mxfp4_mlp_up_sparse_m1_q8(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const int8_t* __restrict__ x_qs,
    const float* __restrict__ x_qd,
    const float* __restrict__ gate_silu,
    const float* __restrict__ tau_in,
    float* __restrict__ act_val,
    int32_t H,
    int32_t K,
    int32_t K_keep) {
  (void)K_keep;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (row >= H) return;

  const float g = gate_silu[row];
  if (fabsf(g) < tau_in[0]) {
    if (lane == 0) act_val[row] = 0.0f;
    return;
  }
  const int32_t nblk = K >> 5;
  const int32_t urow = row + H;
  const uint4* wrow = reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(urow) * nblk * 16u);
  const uint8_t* srow = w_sc + static_cast<size_t>(urow) * sc_stride;
  const float acc = muse_mxfp4_row_dot_q8(
      wrow, srow, reinterpret_cast<const uint4*>(x_qs), x_qd, nblk, row, lane);
  if (lane == 0) act_val[row] = g * acc;
}

__device__ __forceinline__ void muse_mxfp4_i8x8_fma(
    uint32_t w, float s, float4& a0, float4& a1) noexcept {
  uint32_t u0 = 0u, u1 = 0u;
  muse_unpack_mxfp4x8_i8x2(w, u0, u1);
  a0.x = fmaf(static_cast<float>(static_cast<int8_t>(u0 & 0xFFu)), s, a0.x);
  a0.y = fmaf(static_cast<float>(static_cast<int8_t>((u0 >> 8u) & 0xFFu)), s, a0.y);
  a0.z = fmaf(static_cast<float>(static_cast<int8_t>((u0 >> 16u) & 0xFFu)), s, a0.z);
  a0.w = fmaf(static_cast<float>(static_cast<int8_t>((u0 >> 24u) & 0xFFu)), s, a0.w);
  a1.x = fmaf(static_cast<float>(static_cast<int8_t>(u1 & 0xFFu)), s, a1.x);
  a1.y = fmaf(static_cast<float>(static_cast<int8_t>((u1 >> 8u) & 0xFFu)), s, a1.y);
  a1.z = fmaf(static_cast<float>(static_cast<int8_t>((u1 >> 16u) & 0xFFu)), s, a1.z);
  a1.w = fmaf(static_cast<float>(static_cast<int8_t>((u1 >> 24u) & 0xFFu)), s, a1.w);
}

// Exact IEEE-754 branchless E2M1 decode via subnormal exponent 2^-126 (scaled by 2^127
// with dev_mxfp4_half_scale = 0.5 * 2^(e-127) -> exact product, zero LUT/shared/bank conflicts).
// Falls back to exact int8 unpack whenever |s_raw| >= 1.0f so FP32 can never overflow.
__device__ __forceinline__ float muse_e2m1_sub_f32(uint32_t w, uint32_t sh) noexcept {
  const uint32_t n = (w >> sh) & 15u;
#if defined(__CUDACC__)
  return __uint_as_float(((n & 8u) << 28u) | ((n & 7u) << 22u));
#else
  return __builtin_bit_cast(float, ((n & 8u) << 28u) | ((n & 7u) << 22u));
#endif
}

__device__ __forceinline__ void muse_mxfp4_e2m1_bits_fma(
    uint32_t w, float s127, float4& a0, float4& a1) noexcept {
  a0.x = fmaf(muse_e2m1_sub_f32(w,  0u), s127, a0.x);
  a0.y = fmaf(muse_e2m1_sub_f32(w,  4u), s127, a0.y);
  a0.z = fmaf(muse_e2m1_sub_f32(w,  8u), s127, a0.z);
  a0.w = fmaf(muse_e2m1_sub_f32(w, 12u), s127, a0.w);
  a1.x = fmaf(muse_e2m1_sub_f32(w, 16u), s127, a1.x);
  a1.y = fmaf(muse_e2m1_sub_f32(w, 20u), s127, a1.y);
  a1.z = fmaf(muse_e2m1_sub_f32(w, 24u), s127, a1.z);
  a1.w = fmaf(muse_e2m1_sub_f32(w, 28u), s127, a1.w);
}

// Grid: (P, 1, 1), Block: 256. P=246 saturates 82 SMs (3x) and 40 CUs (~6x).
extern "C" __global__ void __launch_bounds__(256) k_muse_mxfp4_mlp_down_sparse_m1(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const float* __restrict__ act_val,
    float* __restrict__ partials,
    int32_t H,
    int32_t D,
    int32_t P) {
  const int32_t p = static_cast<int32_t>(blockIdx.x);
  if (p >= P) return;
  const int32_t nblk = D >> 5;
  const uint4* w_base = reinterpret_cast<const uint4*>(w_qs);
  float* p_out = partials + static_cast<size_t>(p) * D;
  constexpr float kScale127 = 1.70141183460469231732e+38f;  // 2^127 exact (pairs w/ 0.5 * 2^-126)

  for (int32_t b = static_cast<int32_t>(threadIdx.x); b < nblk; b += 256) {
    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = acc0, acc2 = acc0, acc3 = acc0;
    float4 acc4 = acc0, acc5 = acc0, acc6 = acc0, acc7 = acc0;
#pragma unroll 1
    for (int32_t j = p; j < H; j += P) {
      const float av = act_val[j];
      if (av == 0.0f) continue;
      const float s = av * dev_mxfp4_half_scale(muse_ld_cs_u8(&w_sc[static_cast<size_t>(j) * sc_stride + b]));
      const uint4 wq = muse_ld_cs_v4_u32(&w_base[static_cast<size_t>(j) * nblk + b]);
#if defined(__CUDACC__)
      if (fabsf(s) < 1.0f) {
        const float s127 = s * kScale127;
        muse_mxfp4_e2m1_bits_fma(wq.x, s127, acc0, acc1);
        muse_mxfp4_e2m1_bits_fma(wq.y, s127, acc2, acc3);
        muse_mxfp4_e2m1_bits_fma(wq.z, s127, acc4, acc5);
        muse_mxfp4_e2m1_bits_fma(wq.w, s127, acc6, acc7);
      } else
#endif
      {
        muse_mxfp4_i8x8_fma(wq.x, s, acc0, acc1);
        muse_mxfp4_i8x8_fma(wq.y, s, acc2, acc3);
        muse_mxfp4_i8x8_fma(wq.z, s, acc4, acc5);
        muse_mxfp4_i8x8_fma(wq.w, s, acc6, acc7);
      }
    }
    float4* dst4 = reinterpret_cast<float4*>(p_out + static_cast<size_t>(b << 5));
    dst4[0] = acc0; dst4[1] = acc1; dst4[2] = acc2; dst4[3] = acc3;
    dst4[4] = acc4; dst4[5] = acc5; dst4[6] = acc6; dst4[7] = acc7;
  }
}

// Grid: ((D + 255) / 256, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_mlp_down_sparse_reduce(
    const float* __restrict__ partials,
    float* __restrict__ out_f32,
    int32_t D,
    int32_t P) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (c >= D) return;
  float sum = 0.0f;
  for (int32_t p = 0; p < P; ++p) {
    sum += partials[static_cast<size_t>(p) * D + c];
  }
  out_f32[c] = sum;
}

// ---------------------------------------------------------------------------
// 21. Shared-KV INT8 WMMA/MMA Tree Attention (TQ4 KV, 64-bit ancestry mask).
//
// Each workgroup handles up to 8 query nodes [wg_m .. wg_m + 7] belonging to
// ONE sequence/KV head (all 16 Q heads per wave!). All 8 waves collaboratively
// load K and V TQ4 tiles [32, 128] into LDS/SMEM ONCE (8x less KV DRAM traffic
// than Grid=(n_kv, M, 1)!), and reuse the verified INT8 WMMA/MMA path from
// k_muse_gqa16_prefill_fa2_tq4.
//
// Supports:
//   - Single-slot TreeVerify up to M=64 (64-bit uint64_t ancestry_mask)
//   - Batched multi-stream TreeVerify (dev_row_base_pos, dev_row_tail_off,
//     dev_row_tail_len; every 8-row tile belongs to one stream)
//   - Optional Split-K (o_part != nullptr && n_splits > 1) writing partial
//     buffers compatible with k_muse_gqa16_flash_reduce_gate_meta!
//   - Direct fused inverse FWHT-128 + * sigmoid(gate) epilogue when n_splits == 1.
//
// Grid: (n_kv, (M + 7) / 8, n_splits), Block: 256 (8 Wave32s). LDS: ~27 KiB.
// ---------------------------------------------------------------------------
#if !defined(__CUDACC__)
// Running softmax of a look-back over one tile of 32 stored words, for the 8 rows a thread holds (16 threads share a row).
// score(k, head, x0, x1) gives a thread its two scores, sees(word) says if its rows may see a word, put(k, head, p0, p1)
// takes the weights. all_seen is one answer for the whole tile, true for all but the edge tiles, and then nothing is
// asked: a row with no maximum yet holds -inf, whose scale is 2^-inf = 0; a row that keeps its maximum is scaled by
// 2^0 = 1. rescale[] holds what the sums so far must be multiplied by; false when that is 1 for every row of the wave.
template <typename FScore, typename FSees, typename FPut>
__device__ __forceinline__ bool muse_tile_softmax8(bool all_seen, int32_t G, int32_t lhi, int32_t l16, float (&m_cur)[8],
                                                   float (&l_cur)[8], float (&rescale)[8], FScore&& score, FSees&& sees,
                                                   FPut&& put) {
#pragma clang fp contract(off)  // a score times its scale is rounded before the maximum is taken off, on every path
  bool moved = false;
  if (all_seen && G == 16) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
      float x0, x1;
      score(k, gh, x0, x1);
      const float m_new = fmaxf(m_cur[k], muse_dpp_row16_max(fmaxf(x0, x1)));
      rescale[k] = muse_exp2f(m_cur[k] - m_new);
      moved |= (m_cur[k] != m_new);
      m_cur[k] = m_new;
      const float p0 = muse_exp2f(x0 - m_new);
      const float p1 = muse_exp2f(x1 - m_new);
      l_cur[k] = fmaf(l_cur[k], rescale[k], muse_dpp_row16_sum(p0 + p1));
      put(k, gh, p0, p1);
    }
    return __any(moved) != 0;
  }
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
    const bool v0 = gh < G && sees(l16);
    const bool v1 = gh < G && sees(16 + l16);
    float x0, x1;
    score(k, gh, x0, x1);
    if (!v0) x0 = -INFINITY;
    if (!v1) x1 = -INFINITY;
    const float tmax = muse_dpp_row16_max(fmaxf(x0, x1));
    float p0 = 0.0f, p1 = 0.0f;
    rescale[k] = 1.0f;
    if (isfinite(tmax)) {
      const float m_new = fmaxf(m_cur[k], tmax);
      rescale[k] = muse_exp2f(m_cur[k] - m_new);
      moved |= (m_cur[k] != m_new);
      m_cur[k] = m_new;
      if (v0) p0 = muse_exp2f(x0 - m_new);
      if (v1) p1 = muse_exp2f(x1 - m_new);
      l_cur[k] = fmaf(l_cur[k], rescale[k], muse_dpp_row16_sum(p0 + p1));
    }
    put(k, gh, p0, p1);
  }
  return __any(moved) != 0;
}
#endif

template <bool kIsKTq8>
__device__ __forceinline__ void muse_gqa16_tree_shared_tq_impl(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,       // nullable [M]
    const uint64_t* __restrict__ slot_v_ptrs,       // nullable [M]
    const int32_t* __restrict__ dev_rope_pos,       // nullable [M]
    const int32_t* __restrict__ dev_base_pos,       // nullable scalar (single-slot)
    const uint64_t* __restrict__ dev_ancestry_mask, // nullable [M] (64-bit local mask)
    const int32_t* __restrict__ dev_row_base_pos,   // nullable [M] (batched)
    const int32_t* __restrict__ dev_row_tail_off,   // nullable [M] (batched)
    const int32_t* __restrict__ dev_row_tail_len,   // nullable [M] (batched)
    const int32_t* __restrict__ dev_n_splits_ptr,   // nullable scalar
    float* __restrict__ out_f32,                    // nullable when split-K
    uint16_t* __restrict__ out_f16,                 // nullable
    uint16_t* __restrict__ out_bf16,                // nullable
    float* __restrict__ o_part,                     // nullable when n_splits == 1
    float* __restrict__ m_part,                     // nullable when n_splits == 1
    float* __restrict__ l_part,                     // nullable when n_splits == 1
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t n_splits,
    int32_t is_bidir,
    int32_t salt_layer) noexcept {
  if (head_dim != 128 || M <= 0) return;
  const int32_t G = n_heads / n_kv;
  if (G > 16) return;
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t gy_tot = static_cast<int32_t>(gridDim.y);
  const int32_t wg_stride =
      (slot_k_ptrs != nullptr && gy_tot > 0 && (M % gy_tot) == 0 && (M / gy_tot) > 0 && (M / gy_tot) < 8)
          ? (M / gy_tot)
          : 8;
  const int32_t wg_m = static_cast<int32_t>(blockIdx.y) * wg_stride;
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  const int32_t active_splits = dev_n_splits_ptr ? (*dev_n_splits_ptr) : n_splits;
  if (kvh >= n_kv || wg_m >= M || split_id >= n_splits) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t m_row = wg_m + wave;
  const int32_t q_cnt = min(wg_stride, M - wg_m);
  const int32_t q_base = kvh * G;
  const bool active_wave = (wave < q_cnt);

  if (split_id >= active_splits) {
    if (m_part != nullptr && l_part != nullptr && active_wave && lane < G) {
      const size_t ml_idx =
          (static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + lane)) * n_splits + split_id;
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const bool is_batched = (slot_k_ptrs != nullptr);
  const uint8_t* kc = is_batched ? reinterpret_cast<const uint8_t*>(slot_k_ptrs[wg_m]) : k_cache_single;
  const uint8_t* vc = is_batched ? reinterpret_cast<const uint8_t*>(slot_v_ptrs[wg_m]) : v_cache_single;
  const int32_t base_p = dev_row_base_pos ? dev_row_base_pos[wg_m] : (dev_base_pos ? (*dev_base_pos) : pos0);
  const int32_t tail_off = dev_row_tail_off ? dev_row_tail_off[wg_m] : 0;
  const int32_t tail_len = dev_row_tail_len ? dev_row_tail_len[wg_m] : M;

  const int32_t q_pos_w = dev_rope_pos ? dev_rope_pos[min(m_row, M - 1)] : (base_p + min(m_row, M - 1));
  const int32_t t_start_w = (swa_window > 0 && (q_pos_w + 1) > swa_window)
      ? min(base_p, max(0, q_pos_w + 1 - swa_window)) : 0;
  int32_t wg_t_start = base_p;
  int32_t wg_t_start_max = 0;
  for (int32_t r = 0; r < q_cnt; ++r) {
    const int32_t qp = dev_rope_pos ? dev_rope_pos[wg_m + r] : (base_p + wg_m + r);
    const int32_t ts = (swa_window > 0 && (qp + 1) > swa_window)
        ? min(base_p, max(0, qp + 1 - swa_window)) : 0;
    if (ts < wg_t_start) wg_t_start = ts;
    if (ts > wg_t_start_max) wg_t_start_max = ts;
  }
  const int32_t prefix_len = max(0, base_p - wg_t_start);
  const int32_t chunk = (prefix_len + max(1, active_splits) - 1) / max(1, active_splits);
  const int32_t s_lo = split_id * chunk;
  const int32_t s_hi = min(prefix_len, s_lo + chunk);
  const int32_t range_len = max(0, s_hi - s_lo);
  const bool do_tail = (split_id == 0 && tail_len > 0);
  const bool use_split_out = (o_part != nullptr && m_part != nullptr && l_part != nullptr && n_splits > 1);

  if (range_len <= 0 && !do_tail) {
    if (use_split_out && active_wave && lane < G) {
      const size_t ml_idx =
          (static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + lane)) * n_splits + split_id;
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float scale = rsqrtf(128.0f);

#if defined(__CUDACC__)
  const uint64_t mask_w = (dev_ancestry_mask && active_wave) ? dev_ancestry_mask[m_row] : 0ull;
  struct TreeSharedTq4 {
    union {
      uint32_t q_i8[8][16][33];
      float o_f32[8][128];
    } q_or_o;
    struct {
      alignas(16) uint32_t k_i8[32][36];
      uint32_t vt_i8[128][9];
      float k_sc[32];
      float v_sc[32];
    } kv[2];  // the tile that is worked on, and the one after it on its way
    uint32_t p_u8[8][16][9];
    float q_sc[8][16];
    float p_sc[8][16];
  };
  __shared__ TreeSharedTq4 sh;

  // Each wave quantizes its query node's G (16) Q heads -> INT8 in sh.q_or_o.q_i8[wave].
  const float* row_q_ptr = active_wave
      ? (qkvg + static_cast<size_t>(m_row) * stride + static_cast<size_t>(q_base) * 128u)
      : nullptr;
  for (int32_t gh = 0; gh < 16; ++gh) {
    if (active_wave && gh < G) {
      const float4 qv = *reinterpret_cast<const float4*>(row_q_ptr + static_cast<size_t>(gh) * 128u + lane * 4);
      float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
      amax = muse_wave_max(amax);
      const float d = amax * (1.0f / 127.0f) * scale;
      const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.x * id))))));
      const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.y * id))))));
      const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.z * id))))));
      const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.w * id))))));
      sh.q_or_o.q_i8[wave][gh][lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
      if (lane == 0) sh.q_sc[wave][gh] = d;
    } else {
      sh.q_or_o.q_i8[wave][gh][lane] = 0u;
      if (lane == 0) sh.q_sc[wave][gh] = 0.0f;
    }
  }
  __syncthreads();

  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  float o_c[16][4];
#pragma unroll
  for (int32_t t = 0; t < 16; ++t) {
    o_c[t][0] = 0.0f; o_c[t][1] = 0.0f; o_c[t][2] = 0.0f; o_c[t][3] = 0.0f;
  }
  float m_lo = -INFINITY, l_lo = 0.0f;
  float m_hi = -INFINITY, l_hi = 0.0f;

  // Collaborative 256-thread load mapping: 32 tokens x 16 uint32_t/token = 512 loads (2 passes of 256!).
  const int32_t ti0 = tid >> 4;  // 0..15
  const int32_t w4 = tid & 15;   // 0..15 (8 dims)
  const int32_t k_rb = kIsKTq8 ? muse_tq8_row_bytes(n_kv) : tq4_row_bytes;
  const size_t k_sc_off = kIsKTq8 ? (static_cast<size_t>(n_kv) * 128u + static_cast<size_t>(kvh) * 2u)
                                  : (static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u);
  const size_t pay_off = static_cast<size_t>(kvh) * 64u + static_cast<size_t>(w4) * 4u;
  const size_t sc_off = static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u;
  const int32_t t4 = tid & 3;
  const int32_t v_w4 = (tid >> 2) & 15;
  const int32_t v_tg0 = tid >> 6;  // 0..3
  const size_t v_pay_off = static_cast<size_t>(kvh) * 64u + static_cast<size_t>(v_w4) * 4u;

  // What a thread asks for of the next tile, right after everyone has begun this one: 8-bit keys go straight to shared
  // memory, 4-bit words and the scales wait in registers until they are unpacked.
  uint32_t nx_k[2] = {0u, 0u}, nx_v[2] = {0u, 0u};
  uint16_t nx_ksc = 0u, nx_vsc = 0u;
  auto fetch_tile = [&](int32_t buf, int32_t kb_abs, int32_t t_cnt) __attribute__((always_inline)) {
    const auto slot_of = [&](int32_t ti) __attribute__((always_inline)) {
      const int32_t t_abs = kb_abs + ti;
      return static_cast<size_t>((swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs);
    };
    if constexpr (kIsKTq8) {
      const int32_t ti = tid >> 3, c16 = tid & 7;
      const bool in = ti < t_cnt;
      muse_cuda_fetch_16b(&sh.kv[buf].k_i8[ti][c16 * 4],
                          kc + (in ? slot_of(ti) * static_cast<size_t>(k_rb) + static_cast<size_t>(kvh) * 128u + static_cast<size_t>(c16) * 16u : 0u), in);
      muse_cuda_fetch_commit();
    }
#pragma unroll
    for (int32_t pass = 0; pass < 2; ++pass) {
      const int32_t ti = ti0 + pass * 16;
      const int32_t tiv = (v_tg0 + pass * 4) * 4 + t4;
      if constexpr (!kIsKTq8) {
        nx_k[pass] = (ti < t_cnt)
            ? *reinterpret_cast<const uint32_t*>(kc + slot_of(ti) * static_cast<size_t>(tq4_row_bytes) + pay_off) : 0u;
      }
      nx_v[pass] = (tiv < t_cnt)
          ? *reinterpret_cast<const uint32_t*>(vc + slot_of(tiv) * static_cast<size_t>(tq4_row_bytes) + v_pay_off) : 0u;
    }
    if (tid < t_cnt && tid < 32) {
      nx_ksc = *reinterpret_cast<const uint16_t*>(kc + slot_of(tid) * static_cast<size_t>(k_rb) + k_sc_off);
      nx_vsc = *reinterpret_cast<const uint16_t*>(vc + slot_of(tid) * static_cast<size_t>(tq4_row_bytes) + sc_off);
    }
  };
  auto unpack_tile = [&](int32_t buf, int32_t t_cnt) __attribute__((always_inline)) {
    auto& kv = sh.kv[buf];
#pragma unroll
    for (int32_t pass = 0; pass < 2; ++pass) {
      const int32_t ti = ti0 + pass * 16, tg = v_tg0 + pass * 4;
      uint32_t u0, u1;
      if constexpr (!kIsKTq8) {
        muse_unpack_tq4x8_i8x2(nx_k[pass], u0, u1);
        kv.k_i8[ti][w4 * 2 + 0] = u0;
        kv.k_i8[ti][w4 * 2 + 1] = u1;
      }
      muse_unpack_tq4x8_i8x2(nx_v[pass], u0, u1);
      kv.vt_i8[v_w4 * 8 + t4][tg] = muse_transpose_4x4_bytes_w32(u0, lane);
      kv.vt_i8[v_w4 * 8 + 4 + t4][tg] = muse_transpose_4x4_bytes_w32(u1, lane);
    }
    if (tid < 32) {
      kv.k_sc[tid] = (tid < t_cnt) ? (dev_f16_to_f32(nx_ksc) * (kIsKTq8 ? 1.0f : kMuseTq4I8Scale)) : 0.0f;
      kv.v_sc[tid] = (tid < t_cnt) ? (dev_f16_to_f32(nx_vsc) * kMuseTq4I8Scale) : 0.0f;
    }
  };

  auto run_tile = [&](int32_t buf, int32_t kb_abs, int32_t t_cnt, bool is_tail, int32_t tail_tb) {
    const auto& kv = sh.kv[buf];
    auto is_vis = [&](int32_t ti_loc) -> bool {
      if (ti_loc >= t_cnt) return false;
      if (!is_tail) {
        const int32_t kp = kb_abs + ti_loc;
        return (kp >= t_start_w) && (kp < base_p);
      }
      const int32_t j = tail_tb + ti_loc;
      if (j >= tail_len) return false;
      bool vis = (is_bidir != 0) ? true : ((mask_w != 0ull) ? (((mask_w >> static_cast<uint32_t>(j)) & 1ull) != 0ull)
                                                             : ((tail_off + j) <= m_row));
      if (vis && swa_window > 0) {
        const int32_t k_pos = (is_bidir == 0 && dev_rope_pos) ? dev_rope_pos[tail_off + j] : (base_p + j);
        if ((q_pos_w - k_pos) >= swa_window) vis = false;
      }
      return vis;
    };

    int32_t s_i[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    if (active_wave) {
#pragma unroll
      for (int32_t ks = 0; ks < 4; ++ks) {
        const int32_t xk = ks * 8;
        const uint32_t a0 = sh.q_or_o.q_i8[wave][gid][xk + tid4];
        const uint32_t a1 = sh.q_or_o.q_i8[wave][gid + 8][xk + tid4];
        const uint32_t a2 = sh.q_or_o.q_i8[wave][gid][xk + tid4 + 4];
        const uint32_t a3 = sh.q_or_o.q_i8[wave][gid + 8][xk + tid4 + 4];
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const int32_t kr = t * 8 + gid;
          const uint32_t b0 = kv.k_i8[kr][xk + tid4];
          const uint32_t b1 = kv.k_i8[kr][xk + tid4 + 4];
          muse_cuda_mma_m16n8k32_s32_s8(s_i[t], a0, a1, a2, a3, b0, b1, s_i[t]);
        }
      }
      const int32_t c0 = tid4 * 2;
      const uint32_t m4 = 0xFu << (gid * 4);
      // Inside the walk every place is seen: no question a place, no branch, and the same numbers.
      const bool open = !is_tail && t_cnt == 32 && G == 16 && kb_abs >= t_start_w && kb_abs + 32 <= base_p;
      auto sm_open = [&](int32_t gh_loc, int32_t slot, float& m_r, float& l_r, int32_t o_slot) __attribute__((always_inline)) {
        const float qsc = sh.q_sc[wave][gh_loc];
        float xv[8];
        float tmax = -INFINITY;
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const int32_t kl0 = t * 8 + c0;
          xv[t * 2 + 0] = static_cast<float>(s_i[t][slot + 0]) * (qsc * kv.k_sc[kl0]);
          xv[t * 2 + 1] = static_cast<float>(s_i[t][slot + 1]) * (qsc * kv.k_sc[kl0 + 1]);
          tmax = fmaxf(tmax, fmaxf(xv[t * 2 + 0], xv[t * 2 + 1]));
        }
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1, 4));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2, 4));
        const float m_prev = m_r;
        const bool need_rescale = (tmax > m_prev) && (l_r > 0.0f);
        const float m_new = (tmax > m_prev) ? tmax : m_prev;
        float pv[8];
        float psum = 0.0f, pt_max = 0.0f;
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const float p0 = __expf(xv[t * 2 + 0] - m_new), p1 = __expf(xv[t * 2 + 1] - m_new);
          psum += p0 + p1;
          pv[t * 2 + 0] = p0 * kv.v_sc[t * 8 + c0 + 0];
          pv[t * 2 + 1] = p1 * kv.v_sc[t * 8 + c0 + 1];
          pt_max = fmaxf(pt_max, fmaxf(pv[t * 2 + 0], pv[t * 2 + 1]));
        }
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1, 4);
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2, 4);
        pt_max = fmaxf(pt_max, __shfl_xor_sync(0xFFFFFFFFu, pt_max, 1, 4));
        pt_max = fmaxf(pt_max, __shfl_xor_sync(0xFFFFFFFFu, pt_max, 2, 4));
        m_r = m_new;
        if (need_rescale) {
          const float alpha = __expf(m_prev - m_new);
          l_r = l_r * alpha + psum;
#pragma unroll
          for (int32_t tt = 0; tt < 16; ++tt) {
            o_c[tt][o_slot + 0] *= alpha;
            o_c[tt][o_slot + 1] *= alpha;
          }
        } else {
          l_r += psum;
        }
        if (tid4 == 0) sh.p_sc[wave][gh_loc] = pt_max * (1.0f / 255.0f);
        const float inv_pt = (pt_max > 0.0f) ? (255.0f * muse_rcpf(pt_max)) : 0.0f;
        uint32_t* pr32 = &sh.p_u8[wave][gh_loc][0];
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const uint32_t q0 = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pv[t * 2 + 0] * inv_pt))));
          const uint32_t q1 = static_cast<uint32_t>(min(255, max(0, __float2int_rn(pv[t * 2 + 1] * inv_pt))));
          const uint32_t p16 = q0 | (q1 << 8u);
          const uint32_t p32 = p16 | (__shfl_xor_sync(0xFFFFFFFFu, p16, 1, 4) << 16u);
          if ((tid4 & 1) == 0) pr32[t * 2 + (tid4 >> 1)] = p32;
        }
      };
      auto sm_row = [&](int32_t gh_loc, int32_t slot, float& m_r, float& l_r, int32_t o_slot) __attribute__((always_inline)) {
        const float qsc = sh.q_sc[wave][gh_loc];
        float xv[8];
        float tmax = -INFINITY;
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const int32_t kl0 = t * 8 + c0;
          const int32_t kl1 = kl0 + 1;
          const float v0 = (gh_loc < G && is_vis(kl0)) ? (static_cast<float>(s_i[t][slot + 0]) * (qsc * kv.k_sc[kl0])) : -INFINITY;
          const float v1 = (gh_loc < G && is_vis(kl1)) ? (static_cast<float>(s_i[t][slot + 1]) * (qsc * kv.k_sc[kl1])) : -INFINITY;
          xv[t * 2 + 0] = v0; xv[t * 2 + 1] = v1;
          tmax = fmaxf(tmax, fmaxf(v0, v1));
        }
        tmax = fmaxf(tmax, __shfl_xor_sync(m4, tmax, 1, 4));
        tmax = fmaxf(tmax, __shfl_xor_sync(m4, tmax, 2, 4));
        uint32_t* pr32 = &sh.p_u8[wave][gh_loc][0];
        const bool row_valid = isfinite(tmax);
        const float m_prev = m_r;
        const bool need_rescale = row_valid && (tmax > m_prev) && (l_r > 0.0f);
        const float m_new = row_valid ? ((tmax > m_prev) ? tmax : m_prev) : m_prev;
        const float alpha = need_rescale ? __expf(m_prev - m_new) : 1.0f;
        float pv[8];
        float psum = 0.0f, pt_max = 0.0f;
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const float p0 = (row_valid && isfinite(xv[t * 2 + 0])) ? __expf(xv[t * 2 + 0] - m_new) : 0.0f;
          const float p1 = (row_valid && isfinite(xv[t * 2 + 1])) ? __expf(xv[t * 2 + 1] - m_new) : 0.0f;
          psum += p0 + p1;
          const float pt0 = p0 * kv.v_sc[t * 8 + c0 + 0];
          const float pt1 = p1 * kv.v_sc[t * 8 + c0 + 1];
          pv[t * 2 + 0] = pt0; pv[t * 2 + 1] = pt1;
          pt_max = fmaxf(pt_max, fmaxf(pt0, pt1));
        }
        psum += __shfl_xor_sync(m4, psum, 1, 4);
        psum += __shfl_xor_sync(m4, psum, 2, 4);
        pt_max = fmaxf(pt_max, __shfl_xor_sync(m4, pt_max, 1, 4));
        pt_max = fmaxf(pt_max, __shfl_xor_sync(m4, pt_max, 2, 4));
        if (row_valid) {
          m_r = m_new;
          if (need_rescale) {
            l_r = l_r * alpha + psum;
#pragma unroll
            for (int32_t tt = 0; tt < 16; ++tt) {
              o_c[tt][o_slot + 0] *= alpha;
              o_c[tt][o_slot + 1] *= alpha;
            }
          } else {
            l_r += psum;
          }
          if (tid4 == 0) sh.p_sc[wave][gh_loc] = pt_max * (1.0f / 255.0f);
        } else {
          if (tid4 == 0) sh.p_sc[wave][gh_loc] = 0.0f;
        }
        const float inv_pt = (row_valid && pt_max > 0.0f) ? (255.0f * muse_rcpf(pt_max)) : 0.0f;
#pragma unroll
        for (int32_t t = 0; t < 4; ++t) {
          const uint32_t q0 = row_valid ? static_cast<uint32_t>(min(255, max(0, __float2int_rn(pv[t * 2 + 0] * inv_pt)))) : 0u;
          const uint32_t q1 = row_valid ? static_cast<uint32_t>(min(255, max(0, __float2int_rn(pv[t * 2 + 1] * inv_pt)))) : 0u;
          const uint32_t p16 = q0 | (q1 << 8u);
          const uint32_t p32 = p16 | (__shfl_xor_sync(m4, p16, 1, 4) << 16u);
          if ((tid4 & 1) == 0) pr32[t * 2 + (tid4 >> 1)] = p32;
        }
      };
      if (open) {
        sm_open(gid, 0, m_lo, l_lo, 0);
        sm_open(gid + 8, 2, m_hi, l_hi, 2);
      } else {
        sm_row(gid, 0, m_lo, l_lo, 0);
        sm_row(gid + 8, 2, m_hi, l_hi, 2);
      }
      __syncwarp();
    }

    if (active_wave) {
      const uint32_t pa0 = sh.p_u8[wave][gid][tid4];
      const uint32_t pa1 = sh.p_u8[wave][gid + 8][tid4];
      const uint32_t pa2 = sh.p_u8[wave][gid][tid4 + 4];
      const uint32_t pa3 = sh.p_u8[wave][gid + 8][tid4 + 4];
      const float psc0 = sh.p_sc[wave][gid];
      const float psc1 = sh.p_sc[wave][gid + 8];
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        const int32_t d0 = db * 16 + gid;
        const int32_t d1 = d0 + 8;
        int32_t dlo[4] = {0, 0, 0, 0};
        int32_t dhi[4] = {0, 0, 0, 0};
        muse_cuda_mma_m16n8k32_s32_u8_s8(dlo, pa0, pa1, pa2, pa3,
                                         kv.vt_i8[d0][tid4], kv.vt_i8[d0][tid4 + 4], dlo);
        muse_cuda_mma_m16n8k32_s32_u8_s8(dhi, pa0, pa1, pa2, pa3,
                                         kv.vt_i8[d1][tid4], kv.vt_i8[d1][tid4 + 4], dhi);
        o_c[db * 2 + 0][0] = fmaf(psc0, static_cast<float>(dlo[0]), o_c[db * 2 + 0][0]);
        o_c[db * 2 + 0][1] = fmaf(psc0, static_cast<float>(dlo[1]), o_c[db * 2 + 0][1]);
        o_c[db * 2 + 0][2] = fmaf(psc1, static_cast<float>(dlo[2]), o_c[db * 2 + 0][2]);
        o_c[db * 2 + 0][3] = fmaf(psc1, static_cast<float>(dlo[3]), o_c[db * 2 + 0][3]);
        o_c[db * 2 + 1][0] = fmaf(psc0, static_cast<float>(dhi[0]), o_c[db * 2 + 1][0]);
        o_c[db * 2 + 1][1] = fmaf(psc0, static_cast<float>(dhi[1]), o_c[db * 2 + 1][1]);
        o_c[db * 2 + 1][2] = fmaf(psc1, static_cast<float>(dhi[2]), o_c[db * 2 + 1][2]);
        o_c[db * 2 + 1][3] = fmaf(psc1, static_cast<float>(dhi[3]), o_c[db * 2 + 1][3]);
      }
    }
  };

  const int32_t n_pref_t = (range_len + 31) >> 5;
  const int32_t n_all_t = n_pref_t + (do_tail ? ((tail_len + 31) >> 5) : 0);
  const auto with_tile = [&](int32_t i, auto&& fn) __attribute__((always_inline)) {
    const bool is_tail = i >= n_pref_t;
    const int32_t at = is_tail ? (i - n_pref_t) * 32 : s_lo + i * 32;
    fn((is_tail ? base_p : wg_t_start) + at, min(32, (is_tail ? tail_len : s_hi) - at), is_tail, is_tail ? at : 0);
  };
  const auto fetch = [&](int32_t i) __attribute__((always_inline)) {
    with_tile(i, [&](int32_t kb_abs, int32_t t_cnt, bool, int32_t) __attribute__((always_inline)) { fetch_tile(i & 1, kb_abs, t_cnt); });
  };
  if (n_all_t > 0) fetch(0);
  for (int32_t i = 0; i < n_all_t; ++i) {
    with_tile(i, [&](int32_t, int32_t t_cnt, bool, int32_t) __attribute__((always_inline)) { unpack_tile(i & 1, t_cnt); });
    if constexpr (kIsKTq8) muse_cuda_fetch_wait<0>();
    __syncthreads();  // tile i is in for all, and nobody still reads the buffer the next one goes to
    if (i + 1 < n_all_t) fetch(i + 1);
    with_tile(i, [&](int32_t kb_abs, int32_t t_cnt, bool is_tail, int32_t tb) __attribute__((always_inline)) {
      run_tile(i & 1, kb_abs, t_cnt, is_tail, tb);
    });
  }
  __syncthreads();  // the answer takes the queries' place
#else
  // AMD RDNA3.5/RDNA4 (gfx1151/gfx1201): 31,616 B LDS (2 WGs/CU), coalesced b128
  // K/V prefetch overlapped with QK+Softmax+PV, 2-stage butterfly V transpose (0 ds_store_b8),
  // zero-LDS DPP row16 reductions & u8 pack, 1-insn v_exp_f32, 2 WG barriers/tile, 100% dense exact.
  struct TreeSharedTq4 {
    union {
      uint32_t q_i8[8][16][33];
      float o_f32[8][128];
    } q_or_o;
    uint32_t k_i8[32][33];
    uint32_t vt_i8[128][9];
    uint32_t p_u8[8][16][9];
    float q_sc[8][16];
    float k_sc[32];
    float v_sc[32];
    float p_sc[8][16];
  };
  __shared__ TreeSharedTq4 sh;

  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const float scale_log2e = scale * kMuseLog2e;

  const float* row_q_ptr = active_wave
      ? (qkvg + static_cast<size_t>(m_row) * stride + static_cast<size_t>(q_base) * 128u)
      : nullptr;
  for (int32_t gh = 0; gh < 16; ++gh) {
    if (active_wave && gh < G) {
      const float4 qv = *reinterpret_cast<const float4*>(row_q_ptr + static_cast<size_t>(gh) * 128u + lane * 4);
      float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
      amax = muse_dpp_row16_max(amax);
      amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
      const float d = amax * (1.0f / 127.0f) * scale_log2e;
      const float id = (amax > 0.0f) ? (127.0f * muse_rcpf(amax)) : 0.0f;
      const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.x * id))))));
      const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.y * id))))));
      const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.z * id))))));
      const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.w * id))))));
      sh.q_or_o.q_i8[wave][gh][lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
      if (lane == 0) sh.q_sc[wave][gh] = d;
    } else {
      sh.q_or_o.q_i8[wave][gh][lane] = 0u;
      if (lane == 0) sh.q_sc[wave][gh] = 0.0f;
    }
  }
  kps::keel::gpu_compat::lds_barrier();

  f32_vec8_t o_acc[8];
#pragma unroll
  for (int32_t db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_cur[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float l_cur[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const bool has_ring = (swa_ring_cap > 0);
  const size_t row_bytes = static_cast<size_t>(tq4_row_bytes);
  const size_t k_row_bytes = static_cast<size_t>(kIsKTq8 ? muse_tq8_row_bytes(n_kv) : tq4_row_bytes);
  const size_t sc_off = static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u;
  const size_t k_sc_off = static_cast<size_t>(n_kv) * 128u + static_cast<size_t>(kvh) * 2u;

  const int32_t n_pref_tiles = (range_len > 0) ? ((range_len + 31) >> 5) : 0;
  const int32_t n_tail_tiles = do_tail ? ((tail_len + 31) >> 5) : 0;
  const int32_t n_tot_tiles = n_pref_tiles + n_tail_tiles;

  uint4 pf_pk = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_pk_hi = make_uint4(0u, 0u, 0u, 0u);
  uint16_t pf_sr = 0u;
  // kFull: a tile of 32 stored words, all of them visible to every row here. All but the edge tiles are, and one test
  // for the whole group then replaces one a lane.
  auto load_tile_as = [&](auto full, int32_t ti, uint4& pk, uint4& pk_hi, uint16_t& sr) __attribute__((always_inline)) {
    constexpr bool kFull = decltype(full)::value;
    const bool is_tail = !kFull && (ti >= n_pref_tiles);
    const int32_t kb_abs = is_tail ? (base_p + ((ti - n_pref_tiles) << 5))
                                   : (wg_t_start + s_lo + (ti << 5));
    const int32_t t_cnt = is_tail ? min(32, tail_len - ((ti - n_pref_tiles) << 5))
                                  : min(32, s_hi - (s_lo + (ti << 5)));
    const int32_t lt = tid & 127;
    const int32_t l_tok = lt >> 2;
    const int32_t l_seg = lt & 3;
    const uint8_t* my_cache = (tid >= 128) ? vc : kc;
    const bool is_k_load = (tid < 128);
    if (kFull || l_tok < t_cnt) {
      const int32_t slot_t = muse_fa2_ring_slot_fast(kb_abs + l_tok, swa_ring_cap, has_ring);
      if (kIsKTq8 && is_k_load) {
        const size_t k_off = static_cast<size_t>(slot_t) * k_row_bytes + static_cast<size_t>(kvh) * 128u + static_cast<size_t>(l_seg) * 32u;
        pk = *reinterpret_cast<const uint4*>(kc + k_off);
        pk_hi = *reinterpret_cast<const uint4*>(kc + k_off + 16u);
      } else {
        const size_t pay_off = static_cast<size_t>(kvh) * 64u + static_cast<size_t>(l_seg) * 16u;
        pk = *reinterpret_cast<const uint4*>(my_cache + static_cast<size_t>(slot_t) * row_bytes + pay_off);
        pk_hi = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      pk = make_uint4(0u, 0u, 0u, 0u);
      pk_hi = make_uint4(0u, 0u, 0u, 0u);
    }
    const int32_t sc_tok = tid & 31;
    if (tid < 64 && (kFull || sc_tok < t_cnt)) {
      const bool is_v_sc = (tid >= 32);
      const uint8_t* sc_ptr = is_v_sc ? vc : kc;
      const size_t s_rb = (!is_v_sc && kIsKTq8) ? k_row_bytes : row_bytes;
      const size_t s_off = (!is_v_sc && kIsKTq8) ? k_sc_off : sc_off;
      const int32_t slot_s = muse_fa2_ring_slot_fast(kb_abs + sc_tok, swa_ring_cap, has_ring);
      sr = *reinterpret_cast<const uint16_t*>(sc_ptr + static_cast<size_t>(slot_s) * s_rb + s_off);
    } else {
      sr = 0u;
    }
  };
  auto load_tile = [&](int32_t ti, uint4& pk, uint4& pk_hi, uint16_t& sr) __attribute__((always_inline)) {
    if (((ti + 1) << 5) <= range_len) load_tile_as(MuseFlag<true>{}, ti, pk, pk_hi, sr);
    else load_tile_as(MuseFlag<false>{}, ti, pk, pk_hi, sr);
  };
  auto store_tile = [&](const uint4& w, const uint4& wh, uint16_t sr) __attribute__((always_inline)) {
    const int32_t lt = tid & 127;
    const int32_t l_tok = lt >> 2;
    const int32_t l_seg = lt & 3;
    uint32_t u0, u1;
    if (tid < 128) {
      if constexpr (kIsKTq8) {
        sh.k_i8[l_tok][l_seg * 8 + 0] = w.x;  sh.k_i8[l_tok][l_seg * 8 + 1] = w.y;
        sh.k_i8[l_tok][l_seg * 8 + 2] = w.z;  sh.k_i8[l_tok][l_seg * 8 + 3] = w.w;
        sh.k_i8[l_tok][l_seg * 8 + 4] = wh.x; sh.k_i8[l_tok][l_seg * 8 + 5] = wh.y;
        sh.k_i8[l_tok][l_seg * 8 + 6] = wh.z; sh.k_i8[l_tok][l_seg * 8 + 7] = wh.w;
      } else {
        muse_unpack_tq4x8_i8x2(w.x, u0, u1); sh.k_i8[l_tok][l_seg * 8 + 0] = u0; sh.k_i8[l_tok][l_seg * 8 + 1] = u1;
        muse_unpack_tq4x8_i8x2(w.y, u0, u1); sh.k_i8[l_tok][l_seg * 8 + 2] = u0; sh.k_i8[l_tok][l_seg * 8 + 3] = u1;
        muse_unpack_tq4x8_i8x2(w.z, u0, u1); sh.k_i8[l_tok][l_seg * 8 + 4] = u0; sh.k_i8[l_tok][l_seg * 8 + 5] = u1;
        muse_unpack_tq4x8_i8x2(w.w, u0, u1); sh.k_i8[l_tok][l_seg * 8 + 6] = u0; sh.k_i8[l_tok][l_seg * 8 + 7] = u1;
      }
    } else {
      const int32_t l_tg = l_tok >> 2;
      const int32_t l_t4 = l_tok & 3;
      muse_unpack_tq4x8_i8x2(w.x, u0, u1);
      sh.vt_i8[l_seg * 32 +  0 + l_t4][l_tg] = muse_xpose_4x4_t4(u0, l_t4);
      sh.vt_i8[l_seg * 32 +  4 + l_t4][l_tg] = muse_xpose_4x4_t4(u1, l_t4);
      muse_unpack_tq4x8_i8x2(w.y, u0, u1);
      sh.vt_i8[l_seg * 32 +  8 + l_t4][l_tg] = muse_xpose_4x4_t4(u0, l_t4);
      sh.vt_i8[l_seg * 32 + 12 + l_t4][l_tg] = muse_xpose_4x4_t4(u1, l_t4);
      muse_unpack_tq4x8_i8x2(w.z, u0, u1);
      sh.vt_i8[l_seg * 32 + 16 + l_t4][l_tg] = muse_xpose_4x4_t4(u0, l_t4);
      sh.vt_i8[l_seg * 32 + 20 + l_t4][l_tg] = muse_xpose_4x4_t4(u1, l_t4);
      muse_unpack_tq4x8_i8x2(w.w, u0, u1);
      sh.vt_i8[l_seg * 32 + 24 + l_t4][l_tg] = muse_xpose_4x4_t4(u0, l_t4);
      sh.vt_i8[l_seg * 32 + 28 + l_t4][l_tg] = muse_xpose_4x4_t4(u1, l_t4);
    }
    const int32_t sc_tok = tid & 31;
    if (tid < 32) sh.k_sc[sc_tok] = dev_f16_to_f32(sr) * (kIsKTq8 ? 1.0f : kMuseTq4I8Scale);
    else if (tid < 64) sh.v_sc[sc_tok] = dev_f16_to_f32(sr) * kMuseTq4I8Scale;
  };

  if (n_tot_tiles > 0) load_tile(0, pf_pk, pf_pk_hi, pf_sr);

  for (int32_t ti = 0; ti < n_tot_tiles; ++ti) {
    const bool is_tail = (ti >= n_pref_tiles);
    const int32_t tail_tb = is_tail ? ((ti - n_pref_tiles) << 5) : 0;
    const int32_t kb_abs = is_tail ? (base_p + tail_tb) : (wg_t_start + s_lo + (ti << 5));
    const int32_t t_cnt = is_tail ? min(32, tail_len - tail_tb) : min(32, s_hi - (s_lo + (ti << 5)));
    const bool full_interior = (!is_tail) && (t_cnt == 32) && (kb_abs >= wg_t_start_max) && (kb_abs + 32 <= base_p);

    store_tile(pf_pk, pf_pk_hi, pf_sr);
    kps::keel::gpu_compat::lds_barrier();
    if (ti + 1 < n_tot_tiles) load_tile(ti + 1, pf_pk, pf_pk_hi, pf_sr);

    if (active_wave) {
      i32_vec8_t s0 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t s1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
      for (int32_t ks = 0; ks < 8; ++ks) {
        const int32_t xk = ks * 4;
        const i32_vec4_t qa = muse_wmma_row_i8(&sh.q_or_o.q_i8[wave][l16][xk]);
        const i32_vec4_t kb0 = muse_wmma_row_i8(&sh.k_i8[l16][xk]);
        const i32_vec4_t kb1 = muse_wmma_row_i8(&sh.k_i8[16 + l16][xk]);
        s0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(qa, kb0, s0);
        s1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(qa, kb1, s1);
      }

      uint64_t mask_w = 0ull;
      if (is_tail && dev_ancestry_mask != nullptr) mask_w = dev_ancestry_mask[m_row];
      auto is_vis = [&](int32_t ti_loc) -> bool {
        if (ti_loc >= t_cnt) return false;
        if (!is_tail) {
          const int32_t kp = kb_abs + ti_loc;
          return (kp >= t_start_w) && (kp < base_p);
        }
        const int32_t j = tail_tb + ti_loc;
        if (j >= tail_len) return false;
        bool vis = (is_bidir != 0) ? true : ((mask_w != 0ull) ? (((mask_w >> static_cast<uint32_t>(j)) & 1ull) != 0ull)
                                                               : ((tail_off + j) <= m_row));
        if (vis && swa_window > 0) {
          const int32_t k_pos = (is_bidir == 0 && dev_rope_pos) ? dev_rope_pos[tail_off + j] : (base_p + j);
          if ((q_pos_w - k_pos) >= swa_window) vis = false;
        }
        return vis;
      };

      const int32_t pw = l16 >> 2;
#if ANNUL_AMD_GFX12
      uint32_t pk0 = 0u, pk1 = 0u;
#endif
      const float ksc0 = sh.k_sc[l16], ksc1 = sh.k_sc[16 + l16];
      const float vsc0 = sh.v_sc[l16], vsc1 = sh.v_sc[16 + l16];
      float rescale[8];
      const bool moved = muse_tile_softmax8(
          full_interior, G, lhi, l16, m_cur, l_cur, rescale,
          [&](int32_t k, int32_t gh, float& x0, float& x1) __attribute__((always_inline)) {
            const float qsc = sh.q_sc[wave][gh];
            x0 = static_cast<float>(s0[k]) * (qsc * ksc0);
            x1 = static_cast<float>(s1[k]) * (qsc * ksc1);
          },
          is_vis,
          [&](int32_t k, int32_t gh, float p0, float p1) __attribute__((always_inline)) {
            const float pt0 = p0 * vsc0;
            const float pt1 = p1 * vsc1;
            const float pt_max = muse_dpp_row16_max(fmaxf(pt0, pt1));
            if (l16 == 0) sh.p_sc[wave][gh] = pt_max * (1.0f / 255.0f);
            const float inv_pt = (pt_max > 0.0f) ? (255.0f * muse_rcpf(pt_max)) : 0.0f;
#if ANNUL_AMD_GFX12
            // Four rows of one word fill a register, then the quad turns them into one row of four words a lane.
            pk0 = __builtin_amdgcn_cvt_pk_u8_f32(pt0 * inv_pt, k & 3, (k & 3) ? pk0 : 0u);
            pk1 = __builtin_amdgcn_cvt_pk_u8_f32(pt1 * inv_pt, k & 3, (k & 3) ? pk1 : 0u);
            if ((k & 3) == 3) {
              const int32_t row = kps::keel::gpu_compat::wmma_row_off(lhi, (k & 4) + (l16 & 3));
              sh.p_u8[wave][row][pw] = muse_quad_xpose_u8(pk0, lane);
              sh.p_u8[wave][row][pw + 4] = muse_quad_xpose_u8(pk1, lane);
            }
#else
            // One row at a time on gfx11: the four-row form needs 192 registers and 36 bytes of scratch there, this one 189 and none.
            const auto byte_of = [&](float w) __attribute__((always_inline)) {
              return muse_dpp_pack4_u8(static_cast<uint32_t>(min(255, max(0, __float2int_rn(w * inv_pt)))));
            };
            const uint32_t row0 = byte_of(pt0), row1 = byte_of(pt1);
            if ((l16 & 3) == 0) {
              sh.p_u8[wave][gh][pw] = row0;
              sh.p_u8[wave][gh][pw + 4] = row1;
            }
#endif
          });
      if (moved) {
#pragma unroll
        for (int32_t db = 0; db < 8; ++db) {
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) o_acc[db][k] *= rescale[k];
        }
      }

      kps::keel::gpu_compat::wait_lds();
      const i32_vec4_t pa_lo = muse_wmma_row_i8(&sh.p_u8[wave][l16][0]);
      const i32_vec4_t pa_hi = muse_wmma_row_i8(&sh.p_u8[wave][l16][4]);
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        const int32_t d = db * 16 + l16;
        const i32_vec4_t vb_lo = muse_wmma_row_i8(&sh.vt_i8[d][0]);
        const i32_vec4_t vb_hi = muse_wmma_row_i8(&sh.vt_i8[d][4]);
        i32_vec8_t dpv = {0, 0, 0, 0, 0, 0, 0, 0};
        dpv = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<false, true, false>(pa_lo, vb_lo, dpv);
        dpv = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<false, true, false>(pa_hi, vb_hi, dpv);
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          o_acc[db][k] = fmaf(sh.p_sc[wave][kps::keel::gpu_compat::wmma_row_off(lhi, k)], static_cast<float>(dpv[k]), o_acc[db][k]);
        }
      }
    }
    if (ti + 1 < n_tot_tiles) kps::keel::gpu_compat::lds_barrier();
  }
  kps::keel::gpu_compat::lds_barrier();
#endif

  if (!active_wave) return;

  if (use_split_out) {
#if defined(__CUDACC__)
    const int32_t c0 = tid4 * 2;
    if (tid4 == 0 && gid < G) {
      const size_t ml = (static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + gid)) * n_splits + split_id;
      m_part[ml] = m_lo; l_part[ml] = l_lo;
    }
    if (tid4 == 0 && gid + 8 < G) {
      const size_t ml = (static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + gid + 8)) * n_splits + split_id;
      m_part[ml] = m_hi; l_part[ml] = l_hi;
    }
#pragma unroll
    for (int32_t t = 0; t < 16; ++t) {
      const int32_t col0 = t * 8 + c0;
      if (gid < G) {
        const size_t ob = ((static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + gid)) * n_splits + split_id) * 128u;
        o_part[ob + col0] = o_c[t][0]; o_part[ob + col0 + 1] = o_c[t][1];
      }
      if (gid + 8 < G) {
        const size_t ob = ((static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + gid + 8)) * n_splits + split_id) * 128u;
        o_part[ob + col0] = o_c[t][2]; o_part[ob + col0 + 1] = o_c[t][3];
      }
    }
#else
    constexpr float kLn2 = 0.69314718055994530942f;
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
      if (gh < G) {
        const size_t ml = (static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + gh)) * n_splits + split_id;
        if (l16 == 0) {
          m_part[ml] = isfinite(m_cur[k]) ? (m_cur[k] * kLn2) : -1e30f;
          l_part[ml] = l_cur[k];
        }
        const size_t ob = ml * 128u;
#pragma unroll
        for (int32_t db = 0; db < 8; ++db) o_part[ob + db * 16 + l16] = o_acc[db][k];
      }
    }
#endif
    return;
  }

  // Fused single-pass epilogue: inverse FWHT-128 per head + * sigmoid(gate)
  const float* g_ptr = qkvg + static_cast<size_t>(m_row) * stride + qdim + static_cast<size_t>(q_base) * 128u;
  float* om = out_f32 + static_cast<size_t>(m_row) * qdim + static_cast<size_t>(q_base) * 128u;
  uint16_t* of = out_f16 ? (out_f16 + static_cast<size_t>(m_row) * qdim + static_cast<size_t>(q_base) * 128u) : nullptr;
  uint16_t* ob = out_bf16 ? (out_bf16 + static_cast<size_t>(m_row) * qdim + static_cast<size_t>(q_base) * 128u) : nullptr;
  const int32_t d4 = lane << 2;
  float* wo = &sh.q_or_o.o_f32[wave][0];

#if defined(__CUDACC__)
  const int32_t c0 = tid4 * 2;
  const float inv0 = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  const float inv1 = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
  for (int32_t gh = 0; gh < G; ++gh) {
    if (gh < 8) {
      if (gid == gh) {
#pragma unroll
        for (int32_t t = 0; t < 16; ++t) {
          wo[t * 8 + c0 + 0] = o_c[t][0] * inv0;
          wo[t * 8 + c0 + 1] = o_c[t][1] * inv0;
        }
      }
    } else {
      if (gid + 8 == gh) {
#pragma unroll
        for (int32_t t = 0; t < 16; ++t) {
          wo[t * 8 + c0 + 0] = o_c[t][2] * inv1;
          wo[t * 8 + c0 + 1] = o_c[t][3] * inv1;
        }
      }
    }
    __syncwarp();
    float4 ov = *reinterpret_cast<const float4*>(wo + d4);
    tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true,
                                     tq_kv::dev_fwht_kv_salt(salt_layer, kvh));
    const size_t base = static_cast<size_t>(gh) * 128u + d4;
    const float4 gv = *reinterpret_cast<const float4*>(g_ptr + base);
    const float v0 = ov.x * muse_sigmoid(gv.x);
    const float v1 = ov.y * muse_sigmoid(gv.y);
    const float v2 = ov.z * muse_sigmoid(gv.z);
    const float v3 = ov.w * muse_sigmoid(gv.w);
    om[base + 0] = v0; om[base + 1] = v1; om[base + 2] = v2; om[base + 3] = v3;
    if (of) {
      of[base + 0] = dev_f32_to_f16(v0); of[base + 1] = dev_f32_to_f16(v1);
      of[base + 2] = dev_f32_to_f16(v2); of[base + 3] = dev_f32_to_f16(v3);
    }
    if (ob) {
      ob[base + 0] = dev_f32_to_bf16_rn(v0); ob[base + 1] = dev_f32_to_bf16_rn(v1);
      ob[base + 2] = dev_f32_to_bf16_rn(v2); ob[base + 3] = dev_f32_to_bf16_rn(v3);
    }
    __syncwarp();
  }
#else
  // Safe wave32 head-by-head store using exact owner half-wave
  for (int32_t gh = 0; gh < G; ++gh) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      if (kps::keel::gpu_compat::wmma_row_off(lhi, k) == gh) {
        const float inv_l = (l_cur[k] > 0.0f) ? (1.0f / l_cur[k]) : 0.0f;
#pragma unroll
        for (int32_t db = 0; db < 8; ++db) wo[db * 16 + l16] = o_acc[db][k] * inv_l;
      }
    }
    __builtin_amdgcn_wave_barrier();
    float4 ov = *reinterpret_cast<const float4*>(wo + d4);
    tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true,
                                     tq_kv::dev_fwht_kv_salt(salt_layer, kvh));
    const size_t base = static_cast<size_t>(gh) * 128u + d4;
    const float4 gv = *reinterpret_cast<const float4*>(g_ptr + base);
    const float v0 = ov.x * muse_sigmoid(gv.x);
    const float v1 = ov.y * muse_sigmoid(gv.y);
    const float v2 = ov.z * muse_sigmoid(gv.z);
    const float v3 = ov.w * muse_sigmoid(gv.w);
    om[base + 0] = v0; om[base + 1] = v1; om[base + 2] = v2; om[base + 3] = v3;
    if (of) {
      of[base + 0] = dev_f32_to_f16(v0); of[base + 1] = dev_f32_to_f16(v1);
      of[base + 2] = dev_f32_to_f16(v2); of[base + 3] = dev_f32_to_f16(v3);
    }
    if (ob) {
      ob[base + 0] = dev_f32_to_bf16_rn(v0); ob[base + 1] = dev_f32_to_bf16_rn(v1);
      ob[base + 2] = dev_f32_to_bf16_rn(v2); ob[base + 3] = dev_f32_to_bf16_rn(v3);
    }
    __builtin_amdgcn_wave_barrier();
  }
#endif
}

extern "C" __global__ void __launch_bounds__(256) k_muse_gqa16_tree_shared_tq4(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ dev_rope_pos,
    const int32_t* __restrict__ dev_base_pos,
    const uint64_t* __restrict__ dev_ancestry_mask,
    const int32_t* __restrict__ dev_row_base_pos,
    const int32_t* __restrict__ dev_row_tail_off,
    const int32_t* __restrict__ dev_row_tail_len,
    const int32_t* __restrict__ dev_n_splits_ptr,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ o_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t n_splits,
    int32_t is_bidir,
    int32_t salt_layer) {
  muse_gqa16_tree_shared_tq_impl<false>(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs,
      dev_rope_pos, dev_base_pos, dev_ancestry_mask,
      dev_row_base_pos, dev_row_tail_off, dev_row_tail_len, dev_n_splits_ptr,
      out_f32, out_f16, out_bf16, o_part, m_part, l_part,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap,
      tq4_row_bytes, n_splits, is_bidir, salt_layer);
}

// Above 192 registers a compute unit holds one of these workgroups; at 192 or fewer it holds two.
#if !defined(__CUDACC__)
__attribute__((amdgpu_num_vgpr(192)))
#endif
extern "C" __global__ void __launch_bounds__(256) k_muse_gqa16_tree_shared_tq8k(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache_single,
    const uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,
    const uint64_t* __restrict__ slot_v_ptrs,
    const int32_t* __restrict__ dev_rope_pos,
    const int32_t* __restrict__ dev_base_pos,
    const uint64_t* __restrict__ dev_ancestry_mask,
    const int32_t* __restrict__ dev_row_base_pos,
    const int32_t* __restrict__ dev_row_tail_off,
    const int32_t* __restrict__ dev_row_tail_len,
    const int32_t* __restrict__ dev_n_splits_ptr,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ o_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t n_splits,
    int32_t is_bidir,
    int32_t salt_layer) {
  muse_gqa16_tree_shared_tq_impl<true>(
      qkvg, k_cache_single, v_cache_single, slot_k_ptrs, slot_v_ptrs,
      dev_rope_pos, dev_base_pos, dev_ancestry_mask,
      dev_row_base_pos, dev_row_tail_off, dev_row_tail_len, dev_n_splits_ptr,
      out_f32, out_f16, out_bf16, o_part, m_part, l_part,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap,
      tq4_row_bytes, n_splits, is_bidir, salt_layer);
}

// ---------------------------------------------------------------------------
// 21b. Shared-KV Multi-Query Tree Verify Attention (FP16 exact, up to M=64, split-K).
// Same ABI & semantics as k_muse_gqa16_tree_shared_tq4 minus tq4_row_bytes:
//   - Single-slot TreeVerify up to M=64 (64-bit uint64_t ancestry_mask)
//   - Batched multi-stream GPU tree verify (slot_k_ptrs + dev_row_* arrays)
//   - Split-K partial outputs compatible with k_muse_gqa16_flash_reduce_gate_meta(is_tq4=0)
// Grid: (n_kv, (M + 7) / 8, n_splits), Block: 256 (8 Wave32s).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_gqa16_tree_shared(
    const float* __restrict__ qkvg,
    const uint16_t* __restrict__ k_cache_single,
    const uint16_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ slot_k_ptrs,       // nullable [M]
    const uint64_t* __restrict__ slot_v_ptrs,       // nullable [M]
    const int32_t* __restrict__ dev_rope_pos,       // nullable [M]
    const int32_t* __restrict__ dev_base_pos,       // nullable scalar (single-slot)
    const uint64_t* __restrict__ dev_ancestry_mask, // nullable [M] (64-bit local mask)
    const int32_t* __restrict__ dev_row_base_pos,   // nullable [M] (batched)
    const int32_t* __restrict__ dev_row_tail_off,   // nullable [M] (batched)
    const int32_t* __restrict__ dev_row_tail_len,   // nullable [M] (batched)
    const int32_t* __restrict__ dev_n_splits_ptr,   // nullable scalar
    float* __restrict__ out_f32,                    // nullable when split-K
    uint16_t* __restrict__ out_f16,                 // nullable
    uint16_t* __restrict__ out_bf16,                // nullable
    float* __restrict__ o_part,                     // nullable when n_splits == 1
    float* __restrict__ m_part,                     // nullable when n_splits == 1
    float* __restrict__ l_part,                     // nullable when n_splits == 1
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t n_splits,
    int32_t is_bidir) {
  if (head_dim != 128 || M <= 0) return;
  const int32_t G = n_heads / n_kv;
  if (G > 16) return;
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t gy_tot = static_cast<int32_t>(gridDim.y);
  const int32_t wg_stride =
      (slot_k_ptrs != nullptr && gy_tot > 0 && (M % gy_tot) == 0 && (M / gy_tot) > 0 && (M / gy_tot) < 8)
          ? (M / gy_tot)
          : 8;
  const int32_t wg_m = static_cast<int32_t>(blockIdx.y) * wg_stride;
  const int32_t split_id = static_cast<int32_t>(blockIdx.z);
  const int32_t active_splits = dev_n_splits_ptr ? (*dev_n_splits_ptr) : n_splits;
  if (kvh >= n_kv || wg_m >= M || split_id >= n_splits) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t m_row = wg_m + wave;
  const int32_t q_cnt = min(wg_stride, M - wg_m);
  const int32_t q_base = kvh * G;
  const bool active_wave = (wave < q_cnt);

  if (split_id >= active_splits) {
    if (m_part != nullptr && l_part != nullptr && active_wave && lane < G) {
      const size_t ml_idx =
          (static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + lane)) * n_splits + split_id;
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const bool is_batched = (slot_k_ptrs != nullptr);
  const uint16_t* kc = is_batched ? reinterpret_cast<const uint16_t*>(slot_k_ptrs[wg_m]) : k_cache_single;
  const uint16_t* vc = is_batched ? reinterpret_cast<const uint16_t*>(slot_v_ptrs[wg_m]) : v_cache_single;
  const int32_t base_p = dev_row_base_pos ? dev_row_base_pos[wg_m] : (dev_base_pos ? (*dev_base_pos) : pos0);
  const int32_t tail_off = dev_row_tail_off ? dev_row_tail_off[wg_m] : 0;
  const int32_t tail_len = dev_row_tail_len ? dev_row_tail_len[wg_m] : M;

  const int32_t q_pos_w = dev_rope_pos ? dev_rope_pos[min(m_row, M - 1)] : (base_p + min(m_row, M - 1));
  const int32_t t_start_w = (swa_window > 0 && (q_pos_w + 1) > swa_window)
      ? min(base_p, max(0, q_pos_w + 1 - swa_window)) : 0;
  int32_t wg_t_start = base_p;
  int32_t wg_t_start_max = 0;
  for (int32_t r = 0; r < q_cnt; ++r) {
    const int32_t qp = dev_rope_pos ? dev_rope_pos[wg_m + r] : (base_p + wg_m + r);
    const int32_t ts = (swa_window > 0 && (qp + 1) > swa_window)
        ? min(base_p, max(0, qp + 1 - swa_window)) : 0;
    if (ts < wg_t_start) wg_t_start = ts;
    if (ts > wg_t_start_max) wg_t_start_max = ts;
  }
  const int32_t prefix_len = max(0, base_p - wg_t_start);
  const int32_t chunk = (prefix_len + max(1, active_splits) - 1) / max(1, active_splits);
  const int32_t s_lo = split_id * chunk;
  const int32_t s_hi = min(prefix_len, s_lo + chunk);
  const int32_t range_len = max(0, s_hi - s_lo);
  const bool do_tail = (split_id == 0 && tail_len > 0);
  const bool use_split_out = (o_part != nullptr && m_part != nullptr && l_part != nullptr && n_splits > 1);

  if (range_len <= 0 && !do_tail) {
    if (use_split_out && active_wave && lane < G) {
      const size_t ml_idx =
          (static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + lane)) * n_splits + split_id;
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float scale = rsqrtf(128.0f);
  const bool has_ring = (swa_ring_cap > 0);
  const size_t kh_off = static_cast<size_t>(kvh) * 128u;
  const uint64_t mask_w = (dev_ancestry_mask && active_wave) ? dev_ancestry_mask[m_row] : 0ull;

  const int32_t n_pref_tiles = (range_len > 0) ? ((range_len + 31) >> 5) : 0;
  const int32_t n_tail_tiles = do_tail ? ((tail_len + 31) >> 5) : 0;
  const int32_t n_tot_tiles = n_pref_tiles + n_tail_tiles;
  const float* row_q_ptr = active_wave
      ? (qkvg + static_cast<size_t>(m_row) * stride + static_cast<size_t>(q_base) * 128u)
      : nullptr;

#if defined(__CUDACC__)
  struct TreeSharedF16Cuda {
    alignas(16) uint16_t k_f16[2][2][16][136];
    alignas(16) uint16_t v_f16[2][2][16][136];
    alignas(16) uint16_t p_f16[8][16][24];
  };
  __shared__ TreeSharedF16Cuda sh;

  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t c0 = tid4 * 2;
  auto pack_q_f16x2 = [&](int32_t gh, int32_t col) -> uint32_t {
    if (!active_wave || gh >= G) return 0u;
    const float* qp = row_q_ptr + static_cast<size_t>(gh) * 128u + col;
    return static_cast<uint32_t>(dev_f32_to_f16(qp[0])) |
           (static_cast<uint32_t>(dev_f32_to_f16(qp[1])) << 16u);
  };
  uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
#pragma unroll
  for (int32_t ks = 0; ks < 8; ++ks) {
    const int32_t d = ks * 16;
    qa0[ks] = pack_q_f16x2(gid, d + c0);
    qa1[ks] = pack_q_f16x2(gid + 8, d + c0);
    qa2[ks] = pack_q_f16x2(gid, d + c0 + 8);
    qa3[ks] = pack_q_f16x2(gid + 8, d + c0 + 8);
  }

  float o_c[16][4];
#pragma unroll
  for (int32_t t = 0; t < 16; ++t) {
    o_c[t][0] = 0.0f; o_c[t][1] = 0.0f; o_c[t][2] = 0.0f; o_c[t][3] = 0.0f;
  }
  float m_lo = -INFINITY, l_lo = 0.0f;
  float m_hi = -INFINITY, l_hi = 0.0f;

  const int32_t ti0 = tid >> 4;  // 0..15
  const int32_t w8 = tid & 15;   // 0..15 (8 FP16s = 1 uint4)
  const int32_t d8 = w8 << 3;

  // A tile is two subtiles of sixteen keys and values. The tile after this one is on its way while this one is worked on.
  auto fetch_subtile = [&](int32_t buf, int32_t half, int32_t kb_abs, int32_t t_cnt) __attribute__((always_inline)) {
    const bool in = ti0 < t_cnt;
    const int32_t slot_t = in ? muse_fa2_ring_slot_fast(kb_abs + ti0, swa_ring_cap, has_ring) : 0;
    const size_t roff = static_cast<size_t>(slot_t) * static_cast<size_t>(kvdim) + kh_off + d8;
    muse_cuda_fetch_16b(&sh.k_f16[buf][half][ti0][d8], kc + roff, in);
    muse_cuda_fetch_16b(&sh.v_f16[buf][half][ti0][d8], vc + roff, in);
  };

  // The scores of both subtiles go side by side: four sums that do not wait for each other where two did.
  float sc[2][2][4];
  auto score_tile = [&](int32_t buf) __attribute__((always_inline)) {
#pragma unroll
    for (int32_t c = 0; c < 16; ++c) sc[c >> 3][(c >> 2) & 1][c & 3] = 0.f;
#pragma unroll
    for (int32_t ks = 0; ks < 8; ++ks) {
#pragma unroll
      for (int32_t half = 0; half < 2; ++half) {
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        muse_cuda_ldmatrix_x4_b16(b0_lo, b1_lo, b0_hi, b1_hi,
                                  &sh.k_f16[buf][half][(lane & 7) + (lane >> 4) * 8][ks * 16 + (lane & 8)]);
        muse_cuda_mma_m16n8k16_f32_f16(sc[half][0], qa0[ks], qa1[ks], qa2[ks], qa3[ks], b0_lo, b1_lo, sc[half][0]);
        muse_cuda_mma_m16n8k16_f32_f16(sc[half][1], qa0[ks], qa1[ks], qa2[ks], qa3[ks], b0_hi, b1_hi, sc[half][1]);
      }
    }
  };

  auto run_subtile = [&](int32_t buf, int32_t half, int32_t kb_abs, int32_t t_cnt, bool is_tail, int32_t tail_tb) {
    const float* sc_lo = sc[half][0];
    const float* sc_hi = sc[half][1];
    if (active_wave) {
      auto is_vis = [&](int32_t ti_loc) -> bool {
        if (ti_loc >= t_cnt) return false;
        if (!is_tail) {
          const int32_t kp = kb_abs + ti_loc;
          return (kp >= t_start_w) && (kp < base_p);
        }
        const int32_t j = tail_tb + ti_loc;
        if (j >= tail_len) return false;
        bool vis = (is_bidir != 0) ? true : ((mask_w != 0ull) ? (((mask_w >> static_cast<uint32_t>(j)) & 1ull) != 0ull)
                                                               : ((tail_off + j) <= m_row));
        if (vis && swa_window > 0) {
          const int32_t k_pos = (is_bidir == 0 && dev_rope_pos) ? dev_rope_pos[tail_off + j] : (base_p + j);
          if ((q_pos_w - k_pos) >= swa_window) vis = false;
        }
        return vis;
      };

      // Inside the walk every place is seen: no question a place, no branch. Same numbers: before the first tile m_r is
      // minus infinity, whose exponential is the zero the other way writes down.
      const bool open = !is_tail && t_cnt == 16 && G == 16 && kb_abs >= t_start_w && kb_abs + 16 <= base_p;
      auto sm_open = [&](int32_t gh_loc, float s0, float s1, float s2, float s3,
                         float& m_r, float& l_r, int32_t o_slot) __attribute__((always_inline)) {
        const float x0 = s0 * scale, x1 = s1 * scale, x2 = s2 * scale, x3 = s3 * scale;
        float tmax = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1, 4));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2, 4));
        const float m_new = fmaxf(m_r, tmax);
        const float alpha = __expf(m_r - m_new);
        const float p0 = __expf(x0 - m_new), p1 = __expf(x1 - m_new), p2 = __expf(x2 - m_new), p3 = __expf(x3 - m_new);
        float psum = (p0 + p1) + (p2 + p3);
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1, 4);
        psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2, 4);
        m_r = m_new;
        l_r = l_r * alpha + psum;
#pragma unroll
        for (int32_t t = 0; t < 16; ++t) {
          o_c[t][o_slot + 0] *= alpha;
          o_c[t][o_slot + 1] *= alpha;
        }
        *reinterpret_cast<uint32_t*>(&sh.p_f16[wave][gh_loc][c0]) =
            static_cast<uint32_t>(dev_f32_to_f16(p0)) | (static_cast<uint32_t>(dev_f32_to_f16(p1)) << 16);
        *reinterpret_cast<uint32_t*>(&sh.p_f16[wave][gh_loc][c0 + 8]) =
            static_cast<uint32_t>(dev_f32_to_f16(p2)) | (static_cast<uint32_t>(dev_f32_to_f16(p3)) << 16);
      };
      auto sm_half = [&](int32_t gh_loc, float s0, float s1, float s2, float s3,
                         float& m_r, float& l_r, int32_t o_slot) {
        const bool rg = (gh_loc < G);
        const float x0 = (rg && is_vis(c0 + 0)) ? (s0 * scale) : -INFINITY;
        const float x1 = (rg && is_vis(c0 + 1)) ? (s1 * scale) : -INFINITY;
        const float x2 = (rg && is_vis(c0 + 8)) ? (s2 * scale) : -INFINITY;
        const float x3 = (rg && is_vis(c0 + 9)) ? (s3 * scale) : -INFINITY;
        float tmax = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1, 4));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2, 4));
        if (isfinite(tmax)) {
          const float m_new = isfinite(m_r) ? fmaxf(m_r, tmax) : tmax;
          const float alpha = isfinite(m_r) ? __expf(m_r - m_new) : 0.0f;
          const float p0 = isfinite(x0) ? __expf(x0 - m_new) : 0.0f;
          const float p1 = isfinite(x1) ? __expf(x1 - m_new) : 0.0f;
          const float p2 = isfinite(x2) ? __expf(x2 - m_new) : 0.0f;
          const float p3 = isfinite(x3) ? __expf(x3 - m_new) : 0.0f;
          float psum = (p0 + p1) + (p2 + p3);
          psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 1, 4);
          psum += __shfl_xor_sync(0xFFFFFFFFu, psum, 2, 4);
          m_r = m_new;
          l_r = l_r * alpha + psum;
#pragma unroll
          for (int32_t t = 0; t < 16; ++t) {
            o_c[t][o_slot + 0] *= alpha;
            o_c[t][o_slot + 1] *= alpha;
          }
          sh.p_f16[wave][gh_loc][c0 + 0] = dev_f32_to_f16(p0);
          sh.p_f16[wave][gh_loc][c0 + 1] = dev_f32_to_f16(p1);
          sh.p_f16[wave][gh_loc][c0 + 8] = dev_f32_to_f16(p2);
          sh.p_f16[wave][gh_loc][c0 + 9] = dev_f32_to_f16(p3);
        } else {
          sh.p_f16[wave][gh_loc][c0 + 0] = 0u;
          sh.p_f16[wave][gh_loc][c0 + 1] = 0u;
          sh.p_f16[wave][gh_loc][c0 + 8] = 0u;
          sh.p_f16[wave][gh_loc][c0 + 9] = 0u;
        }
      };
      if (open) {
        sm_open(gid, sc_lo[0], sc_lo[1], sc_hi[0], sc_hi[1], m_lo, l_lo, 0);
        sm_open(gid + 8, sc_lo[2], sc_lo[3], sc_hi[2], sc_hi[3], m_hi, l_hi, 2);
      } else {
        sm_half(gid, sc_lo[0], sc_lo[1], sc_hi[0], sc_hi[1], m_lo, l_lo, 0);
        sm_half(gid + 8, sc_lo[2], sc_lo[3], sc_hi[2], sc_hi[3], m_hi, l_hi, 2);
      }
      __syncwarp();

      uint32_t pa0, pa1, pa2, pa3;
      muse_cuda_load_a_m16k16(&sh.p_f16[wave][0][0], 24, gid, tid4, pa0, pa1, pa2, pa3);
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        uint32_t vb0_lo, vb1_lo, vb0_hi, vb1_hi;  // turned while they are read: a tensor core wants the positions inside
        muse_cuda_ldmatrix_x4_trans_b16(vb0_lo, vb1_lo, vb0_hi, vb1_hi,
                                        &sh.v_f16[buf][half][lane & 15][db * 16 + (lane >> 4) * 8]);
        muse_cuda_mma_m16n8k16_f32_f16(o_c[db * 2 + 0], pa0, pa1, pa2, pa3, vb0_lo, vb1_lo, o_c[db * 2 + 0]);
        muse_cuda_mma_m16n8k16_f32_f16(o_c[db * 2 + 1], pa0, pa1, pa2, pa3, vb0_hi, vb1_hi, o_c[db * 2 + 1]);
      }
    }
  };

  const int32_t n_pref_sub = (range_len + 15) >> 4;
  const int32_t n_sub = n_pref_sub + (do_tail ? ((tail_len + 15) >> 4) : 0);
  const auto with_subtile = [&](int32_t i, auto&& fn) __attribute__((always_inline)) {
    const bool is_tail = i >= n_pref_sub;
    const int32_t at = is_tail ? (i - n_pref_sub) * 16 : s_lo + i * 16;
    fn((is_tail ? base_p : wg_t_start) + at, min(16, (is_tail ? tail_len : s_hi) - at), is_tail, is_tail ? at : 0);
  };
  const auto fetch = [&](int32_t ti) __attribute__((always_inline)) {
#pragma unroll
    for (int32_t half = 0; half < 2; ++half) {
      if (ti * 2 + half >= n_sub) break;
      with_subtile(ti * 2 + half, [&](int32_t kb_abs, int32_t t_cnt, bool, int32_t) __attribute__((always_inline)) {
        fetch_subtile(ti & 1, half, kb_abs, t_cnt);
      });
    }
    muse_cuda_fetch_commit();
  };
  const int32_t n_tiles32 = (n_sub + 1) >> 1;
  if (n_tiles32 > 0) fetch(0);
  for (int32_t ti = 0; ti < n_tiles32; ++ti) {
    muse_cuda_fetch_wait<0>();
    __syncthreads();  // tile ti is in, and nobody still reads the buffer the next one goes to
    if (ti + 1 < n_tiles32) fetch(ti + 1);
    if (active_wave) score_tile(ti & 1);
#pragma unroll
    for (int32_t half = 0; half < 2; ++half) {
      if (ti * 2 + half >= n_sub) break;
      with_subtile(ti * 2 + half, [&](int32_t kb_abs, int32_t t_cnt, bool is_tail, int32_t tb) __attribute__((always_inline)) {
        run_subtile(ti & 1, half, kb_abs, t_cnt, is_tail, tb);
      });
    }
  }
#else
  // AMD RDNA3.5/RDNA4 (gfx1151/gfx1201): 24 KiB LDS, exact FP16 WMMA, 0 quantization, 0 FWHT.
  struct TreeSharedF16 {
    uint16_t k_f16[32][128];
    uint16_t vt_f16[128][32];
    uint16_t p_f16[8][16][32];
  };
  alignas(32) __shared__ TreeSharedF16 sh;

  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const float scale_log2e = scale * kMuseLog2e;

  f32_vec8_t o_acc[8];
#pragma unroll
  for (int32_t db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_cur[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float l_cur[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int32_t ti0 = tid >> 4;  // 0..15
  const int32_t w8 = tid & 15;   // 0..15
  const int32_t d8 = w8 << 3;

  auto store_v = [&](int32_t row, const uint4& vv) __attribute__((always_inline)) {
    sh.vt_f16[d8 + 0][row] = static_cast<uint16_t>(vv.x & 0xFFFFu);
    sh.vt_f16[d8 + 1][row] = static_cast<uint16_t>(vv.x >> 16u);
    sh.vt_f16[d8 + 2][row] = static_cast<uint16_t>(vv.y & 0xFFFFu);
    sh.vt_f16[d8 + 3][row] = static_cast<uint16_t>(vv.y >> 16u);
    sh.vt_f16[d8 + 4][row] = static_cast<uint16_t>(vv.z & 0xFFFFu);
    sh.vt_f16[d8 + 5][row] = static_cast<uint16_t>(vv.z >> 16u);
    sh.vt_f16[d8 + 6][row] = static_cast<uint16_t>(vv.w & 0xFFFFu);
    sh.vt_f16[d8 + 7][row] = static_cast<uint16_t>(vv.w >> 16u);
  };

  // A tile's keys and values, fetched while the one before it is multiplied.
  uint4 k0, k1, v0, v1;
  auto load_tile_as = [&](auto full, int32_t ti) __attribute__((always_inline)) {
    constexpr bool kFull = decltype(full)::value;  // 32 stored words: one test for the group, not one a lane
    const bool is_tail = !kFull && (ti >= n_pref_tiles);
    const int32_t kb_abs = is_tail ? (base_p + ((ti - n_pref_tiles) << 5)) : (wg_t_start + s_lo + (ti << 5));
    const int32_t t_cnt = is_tail ? min(32, tail_len - ((ti - n_pref_tiles) << 5)) : min(32, s_hi - (s_lo + (ti << 5)));
    k0 = k1 = v0 = v1 = make_uint4(0u, 0u, 0u, 0u);
    if (kFull || ti0 < t_cnt) {
      const int32_t s0 = muse_fa2_ring_slot_fast(kb_abs + ti0, swa_ring_cap, has_ring);
      const size_t o0 = static_cast<size_t>(s0) * static_cast<size_t>(kvdim) + kh_off + d8;
      k0 = *reinterpret_cast<const uint4*>(kc + o0);
      v0 = *reinterpret_cast<const uint4*>(vc + o0);
    }
    if (kFull || ti0 + 16 < t_cnt) {
      const int32_t s1 = muse_fa2_ring_slot_fast(kb_abs + ti0 + 16, swa_ring_cap, has_ring);
      const size_t o1 = static_cast<size_t>(s1) * static_cast<size_t>(kvdim) + kh_off + d8;
      k1 = *reinterpret_cast<const uint4*>(kc + o1);
      v1 = *reinterpret_cast<const uint4*>(vc + o1);
    }
  };
  auto load_tile = [&](int32_t ti) __attribute__((always_inline)) {
    if (((ti + 1) << 5) <= range_len) load_tile_as(MuseFlag<true>{}, ti);
    else load_tile_as(MuseFlag<false>{}, ti);
  };
#if ANNUL_AMD_GFX12
  // The query never changes, so each thread keeps its own eight columns of every sixteen in registers.
  uint4 q_own[8];
#pragma unroll
  for (int32_t ks = 0; ks < 8; ++ks) {
    q_own[ks] = make_uint4(0u, 0u, 0u, 0u);
    if (active_wave && l16 < G) {
      const float* qp = row_q_ptr + static_cast<size_t>(l16) * 128u + ks * 16 + lhi * 8;
      uint16_t qt[8];
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) qt[j] = dev_f32_to_f16(qp[j]);
      __builtin_memcpy(&q_own[ks], qt, 16);
    }
  }
#endif
  if (n_tot_tiles > 0) load_tile(0);

  for (int32_t ti = 0; ti < n_tot_tiles; ++ti) {
    const bool is_tail = (ti >= n_pref_tiles);
    const int32_t tail_tb = is_tail ? ((ti - n_pref_tiles) << 5) : 0;
    const int32_t kb_abs = is_tail ? (base_p + tail_tb) : (wg_t_start + s_lo + (ti << 5));
    const int32_t t_cnt = is_tail ? min(32, tail_len - tail_tb) : min(32, s_hi - (s_lo + (ti << 5)));
    const bool full_interior = (!is_tail) && (t_cnt == 32) && (kb_abs >= wg_t_start_max) && (kb_abs + 32 <= base_p);

    *reinterpret_cast<uint4*>(&sh.k_f16[ti0][d8]) = k0;
    *reinterpret_cast<uint4*>(&sh.k_f16[ti0 + 16][d8]) = k1;
    store_v(ti0, v0);
    store_v(ti0 + 16, v1);
    kps::keel::gpu_compat::lds_barrier();
    if (ti + 1 < n_tot_tiles) load_tile(ti + 1);

    if (active_wave) {
      f32_vec8_t s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      f32_vec8_t s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if ANNUL_AMD_GFX12
#pragma unroll  // else q_own is indexed at run time, and lives in slow stack memory
#else
#pragma unroll 1
#endif
      for (int32_t ks = 0; ks < 8; ++ks) {
        const int32_t d = ks * 16;
#if ANNUL_AMD_GFX12
        const fp16_vec16_t qf = muse_wmma_row_f16_own(q_own[ks]);
#else
        uint16_t qt[16];
        if (l16 < G) {
          const float* qp = row_q_ptr + static_cast<size_t>(l16) * 128u + d;
#pragma unroll
          for (int32_t j = 0; j < 16; ++j) qt[j] = dev_f32_to_f16(qp[j]);
        } else {
#pragma unroll
          for (int32_t j = 0; j < 16; ++j) qt[j] = 0u;
        }
        fp16_vec16_t qf;
        __builtin_memcpy(&qf, qt, 32);
#endif
        s0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(qf, muse_wmma_row_f16(&sh.k_f16[l16][d]), s0);
        s1 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(qf, muse_wmma_row_f16(&sh.k_f16[16 + l16][d]), s1);
      }

      auto is_vis = [&](int32_t ti_loc) -> bool {
        if (ti_loc >= t_cnt) return false;
        if (!is_tail) {
          const int32_t kp = kb_abs + ti_loc;
          return (kp >= t_start_w) && (kp < base_p);
        }
        const int32_t j = tail_tb + ti_loc;
        if (j >= tail_len) return false;
        bool vis = (is_bidir != 0) ? true : ((mask_w != 0ull) ? (((mask_w >> static_cast<uint32_t>(j)) & 1ull) != 0ull)
                                                               : ((tail_off + j) <= m_row));
        if (vis && swa_window > 0) {
          const int32_t k_pos = (is_bidir == 0 && dev_rope_pos) ? dev_rope_pos[tail_off + j] : (base_p + j);
          if ((q_pos_w - k_pos) >= swa_window) vis = false;
        }
        return vis;
      };

      float rescale[8];
      const bool moved = muse_tile_softmax8(
          full_interior, G, lhi, l16, m_cur, l_cur, rescale,
          [&](int32_t k, int32_t, float& x0, float& x1) __attribute__((always_inline)) {
            x0 = s0[k] * scale_log2e;
            x1 = s1[k] * scale_log2e;
          },
          is_vis,
          [&](int32_t, int32_t gh, float p0, float p1) __attribute__((always_inline)) {
            sh.p_f16[wave][gh][l16] = dev_f32_to_f16(p0);
            sh.p_f16[wave][gh][16 + l16] = dev_f32_to_f16(p1);
          });
      if (moved) {
#pragma unroll
        for (int32_t db = 0; db < 8; ++db) {
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) o_acc[db][k] *= rescale[k];
        }
      }

      kps::keel::gpu_compat::wait_lds();
#pragma unroll 1
      for (int32_t kt = 0; kt < 2; ++kt) {
        if (kt * 16 >= t_cnt) break;
        const int32_t k_off = kt * 16;
        const fp16_vec16_t pa = muse_wmma_row_f16(&sh.p_f16[wave][l16][k_off]);
#pragma unroll
        for (int32_t db = 0; db < 8; ++db) {
          o_acc[db] = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(pa, muse_wmma_row_f16(&sh.vt_f16[db * 16 + l16][k_off]), o_acc[db]);
        }
      }
    }
    if (ti + 1 < n_tot_tiles) kps::keel::gpu_compat::lds_barrier();
  }
#endif

  if (!active_wave) return;

  if (use_split_out) {
#if defined(__CUDACC__)
    if (tid4 == 0 && gid < G) {
      const size_t ml = (static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + gid)) * n_splits + split_id;
      m_part[ml] = m_lo; l_part[ml] = l_lo;
    }
    if (tid4 == 0 && gid + 8 < G) {
      const size_t ml = (static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + gid + 8)) * n_splits + split_id;
      m_part[ml] = m_hi; l_part[ml] = l_hi;
    }
#pragma unroll
    for (int32_t t = 0; t < 16; ++t) {
      const int32_t col0 = t * 8 + c0;
      if (gid < G) {
        const size_t ob = ((static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + gid)) * n_splits + split_id) * 128u;
        o_part[ob + col0] = o_c[t][0]; o_part[ob + col0 + 1] = o_c[t][1];
      }
      if (gid + 8 < G) {
        const size_t ob = ((static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + gid + 8)) * n_splits + split_id) * 128u;
        o_part[ob + col0] = o_c[t][2]; o_part[ob + col0 + 1] = o_c[t][3];
      }
    }
#else
    constexpr float kLn2 = 0.69314718055994530942f;
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
      if (gh < G) {
        const size_t ml = (static_cast<size_t>(m_row) * n_heads + static_cast<size_t>(q_base + gh)) * n_splits + split_id;
        if (l16 == 0) {
          m_part[ml] = isfinite(m_cur[k]) ? (m_cur[k] * kLn2) : -1e30f;
          l_part[ml] = l_cur[k];
        }
        const size_t ob = ml * 128u;
#pragma unroll
        for (int32_t db = 0; db < 8; ++db) o_part[ob + db * 16 + l16] = o_acc[db][k];
      }
    }
#endif
    return;
  }

  const float* g_ptr = qkvg + static_cast<size_t>(m_row) * stride + qdim + static_cast<size_t>(q_base) * 128u;
  float* om = out_f32 + static_cast<size_t>(m_row) * qdim + static_cast<size_t>(q_base) * 128u;
  uint16_t* of = out_f16 ? (out_f16 + static_cast<size_t>(m_row) * qdim + static_cast<size_t>(q_base) * 128u) : nullptr;
  uint16_t* ob = out_bf16 ? (out_bf16 + static_cast<size_t>(m_row) * qdim + static_cast<size_t>(q_base) * 128u) : nullptr;
#if defined(__CUDACC__)
  const float inv0 = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  const float inv1 = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
#pragma unroll
  for (int32_t t = 0; t < 16; ++t) {
    const int32_t col0 = t * 8 + c0;
    if (gid < G) {
      const size_t base = static_cast<size_t>(gid) * 128u + col0;
      const float v0 = (o_c[t][0] * inv0) * muse_sigmoid(g_ptr[base]);
      const float v1 = (o_c[t][1] * inv0) * muse_sigmoid(g_ptr[base + 1]);
      om[base] = v0; om[base + 1] = v1;
      if (of) { of[base] = dev_f32_to_f16(v0); of[base + 1] = dev_f32_to_f16(v1); }
      if (ob) { ob[base] = dev_f32_to_bf16_rn(v0); ob[base + 1] = dev_f32_to_bf16_rn(v1); }
    }
    if (gid + 8 < G) {
      const size_t base = static_cast<size_t>(gid + 8) * 128u + col0;
      const float v2 = (o_c[t][2] * inv1) * muse_sigmoid(g_ptr[base]);
      const float v3 = (o_c[t][3] * inv1) * muse_sigmoid(g_ptr[base + 1]);
      om[base] = v2; om[base + 1] = v3;
      if (of) { of[base] = dev_f32_to_f16(v2); of[base + 1] = dev_f32_to_f16(v3); }
      if (ob) { ob[base] = dev_f32_to_bf16_rn(v2); ob[base + 1] = dev_f32_to_bf16_rn(v3); }
    }
  }
#else
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gh = kps::keel::gpu_compat::wmma_row_off(lhi, k);
    if (gh < G) {
      const float inv_l = (l_cur[k] > 0.0f) ? (1.0f / l_cur[k]) : 0.0f;
      const size_t gbase = static_cast<size_t>(gh) * 128u;
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        const int32_t d = db * 16 + l16;
        const float v = (o_acc[db][k] * inv_l) * muse_sigmoid(g_ptr[gbase + d]);
        om[gbase + d] = v;
        if (of) of[gbase + d] = dev_f32_to_f16(v);
        if (ob) ob[gbase + d] = dev_f32_to_bf16_rn(v);
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 22. 64-Node KV Tree Compaction (FP16 & TQ4).
// Grid: (n_kv, n_layers, 1).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_muse_kv_tree_compact64(
    uint16_t* __restrict__ k_cache_single,
    uint16_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ layer_k_ptrs,
    const uint64_t* __restrict__ layer_v_ptrs,
    const int32_t* __restrict__ layer_ring_caps,
    const int32_t* __restrict__ accepted_path,
    const int32_t* __restrict__ dev_base_pos,
    const int32_t* __restrict__ dev_keep,
    int32_t base_pos,
    int32_t keep,
    int32_t n_layers,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_ring_cap) {
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t layer = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (kvh >= n_kv || layer >= n_layers || d >= head_dim || head_dim > 128) return;
  const int32_t bp = dev_base_pos ? (*dev_base_pos) : base_pos;
  const int32_t kp = min(64, dev_keep ? (*dev_keep) : keep);
  if (kp <= 0) return;
  const int32_t ring_cap = layer_ring_caps ? layer_ring_caps[layer] : swa_ring_cap;
  uint16_t* kc = layer_k_ptrs ? reinterpret_cast<uint16_t*>(layer_k_ptrs[layer]) : k_cache_single;
  uint16_t* vc = layer_v_ptrs ? reinterpret_cast<uint16_t*>(layer_v_ptrs[layer]) : v_cache_single;
  const int32_t kvdim = n_kv * head_dim;
  const size_t kh_off = static_cast<size_t>(kvh) * head_dim + d;
  __shared__ uint16_t sK[64][128];
  __shared__ uint16_t sV[64][128];
  for (int32_t i = 0; i < kp; ++i) {
    const int32_t src_pos = bp + accepted_path[i];
    const int32_t src_slot = (ring_cap > 0) ? (src_pos % ring_cap) : src_pos;
    sK[i][d] = kc[static_cast<size_t>(src_slot) * kvdim + kh_off];
    sV[i][d] = vc[static_cast<size_t>(src_slot) * kvdim + kh_off];
  }
  __syncthreads();
  for (int32_t i = 0; i < kp; ++i) {
    const int32_t dst_pos = bp + i;
    const int32_t dst_slot = (ring_cap > 0) ? (dst_pos % ring_cap) : dst_pos;
    kc[static_cast<size_t>(dst_slot) * kvdim + kh_off] = sK[i][d];
    vc[static_cast<size_t>(dst_slot) * kvdim + kh_off] = sV[i][d];
  }
}

extern "C" __global__ void __launch_bounds__(64) k_muse_kv_tree_compact64_tq4(
    uint8_t* __restrict__ k_cache_single,
    uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ layer_k_ptrs,
    const uint64_t* __restrict__ layer_v_ptrs,
    const int32_t* __restrict__ layer_ring_caps,
    const int32_t* __restrict__ accepted_path,
    const int32_t* __restrict__ dev_base_pos,
    const int32_t* __restrict__ dev_keep,
    int32_t base_pos,
    int32_t keep,
    int32_t n_layers,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes) {
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t layer = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (kvh >= n_kv || layer >= n_layers || head_dim != 128) return;
  const int32_t bp = dev_base_pos ? (*dev_base_pos) : base_pos;
  const int32_t kp = min(64, dev_keep ? (*dev_keep) : keep);
  if (kp <= 0) return;
  const int32_t ring_cap = layer_ring_caps ? layer_ring_caps[layer] : swa_ring_cap;
  uint8_t* kc = layer_k_ptrs ? reinterpret_cast<uint8_t*>(layer_k_ptrs[layer]) : k_cache_single;
  uint8_t* vc = layer_v_ptrs ? reinterpret_cast<uint8_t*>(layer_v_ptrs[layer]) : v_cache_single;
  const size_t pay_off = static_cast<size_t>(kvh) * 64u;
  const size_t sc_off = static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u;
  __shared__ uint16_t sK_pay[64][32];
  __shared__ uint16_t sV_pay[64][32];
  __shared__ uint16_t sK_sc[64];
  __shared__ uint16_t sV_sc[64];
  for (int32_t i = 0; i < kp; ++i) {
    const int32_t src_pos = bp + accepted_path[i];
    const int32_t src_slot = (ring_cap > 0) ? (src_pos % ring_cap) : src_pos;
    const size_t row_off = static_cast<size_t>(src_slot) * static_cast<size_t>(tq4_row_bytes);
    if (tid < 32) {
      sK_pay[i][tid] = reinterpret_cast<const uint16_t*>(kc + row_off + pay_off)[tid];
      sV_pay[i][tid] = reinterpret_cast<const uint16_t*>(vc + row_off + pay_off)[tid];
    } else if (tid == 32) {
      sK_sc[i] = *reinterpret_cast<const uint16_t*>(kc + row_off + sc_off);
      sV_sc[i] = *reinterpret_cast<const uint16_t*>(vc + row_off + sc_off);
    }
  }
  __syncthreads();
  for (int32_t i = 0; i < kp; ++i) {
    const int32_t dst_pos = bp + i;
    const int32_t dst_slot = (ring_cap > 0) ? (dst_pos % ring_cap) : dst_pos;
    const size_t row_off = static_cast<size_t>(dst_slot) * static_cast<size_t>(tq4_row_bytes);
    if (tid < 32) {
      reinterpret_cast<uint16_t*>(kc + row_off + pay_off)[tid] = sK_pay[i][tid];
      reinterpret_cast<uint16_t*>(vc + row_off + pay_off)[tid] = sV_pay[i][tid];
    } else if (tid == 32) {
      *reinterpret_cast<uint16_t*>(kc + row_off + sc_off) = sK_sc[i];
      *reinterpret_cast<uint16_t*>(vc + row_off + sc_off) = sV_sc[i];
    }
  }
}

extern "C" __global__ void __launch_bounds__(64) k_muse_kv_tree_compact64_tq8k(
    uint8_t* __restrict__ k_cache_single,
    uint8_t* __restrict__ v_cache_single,
    const uint64_t* __restrict__ layer_k_ptrs,
    const uint64_t* __restrict__ layer_v_ptrs,
    const int32_t* __restrict__ layer_ring_caps,
    const int32_t* __restrict__ accepted_path,
    const int32_t* __restrict__ dev_base_pos,
    const int32_t* __restrict__ dev_keep,
    int32_t base_pos,
    int32_t keep,
    int32_t n_layers,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes) {
  muse_kv_tree_compact_tq8k_impl<64>(
      k_cache_single, v_cache_single, layer_k_ptrs, layer_v_ptrs, layer_ring_caps,
      accepted_path, dev_base_pos, dev_keep, base_pos, keep, n_layers, n_kv, head_dim,
      swa_ring_cap, tq4_row_bytes);
}

// ---------------------------------------------------------------------------
// 23. DFlash-2 Accepted-Path Tap Gather (FP16 and/or FP32).
// Compacts df_tap_buf_[src_row_base + accepted_path[i]] -> dst[dst_row_off + i].
// Grid: ((tap_dim + 255) / 256, max_keep, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_dflash2_compact_taps(
    const uint16_t* __restrict__ src_f16,
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_f16,
    float* __restrict__ dst_f32,
    const int32_t* __restrict__ accepted_path,
    const int32_t* __restrict__ dev_keep,
    int32_t src_row_base,
    int32_t dst_row_off,
    int32_t tap_dim,
    int32_t max_keep) {
  const int32_t i = static_cast<int32_t>(blockIdx.y);
  const int32_t kp = dev_keep ? min(max_keep, *dev_keep) : max_keep;
  if (i >= kp) return;
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (c >= tap_dim) return;
  const int32_t src_row = src_row_base + accepted_path[i];
  const int32_t dst_row = dst_row_off + i;
  const size_t si = static_cast<size_t>(src_row) * static_cast<size_t>(tap_dim) + c;
  const size_t di = static_cast<size_t>(dst_row) * static_cast<size_t>(tap_dim) + c;
  if (src_f16 && dst_f16) dst_f16[di] = src_f16[si];
  if (src_f32 && dst_f32) dst_f32[di] = src_f32[si];
}

// ---------------------------------------------------------------------------
// 24. Fast Tiled DFlash-2 Bidirectional Attention (32:8 GQA, hd=128, FP16 KV).
// One WG per (kvh, block_idx, m_in_block): 4 waves own the 4 Q heads sharing
// KV head kvh, cooperatively loading 16 K/V rows per barrier (16x fewer barriers
// and 4x KV reuse vs scalar k_muse_dflash_bidir_attn!).
// Also supports batched blocks via blockIdx.y = b_idx * B_blk + m (AMDGPU) or (n_heads, C, 1) (CUDA HMMA).
// Grid: (n_kv, n_blocks * B_blk, 1) on AMDGPU; (n_heads, C, 1) on CUDA, Block: 128 (4 Wave32s).
// ---------------------------------------------------------------------------
#if defined(__CUDACC__)
extern "C" __global__ void __launch_bounds__(128, 2) k_muse_dflash_bidir_attn_tiled(
    const float* __restrict__ q,
    const uint64_t* __restrict__ ctx_k_ptrs,
    const uint64_t* __restrict__ ctx_v_ptrs,
    const int32_t* __restrict__ ctx_lens,
    const uint16_t* __restrict__ blk_k,
    const uint16_t* __restrict__ blk_v,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int32_t B_blk,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap) {
  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t b_idx = static_cast<int32_t>(blockIdx.y);
  if (qh >= n_heads || head_dim != 128 || n_kv <= 0 || B_blk <= 0) return;
  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const size_t q_off = static_cast<size_t>(b_idx * B_blk) * qdim;
  const size_t kv_off = static_cast<size_t>(b_idx * B_blk) * kvdim;
  muse_dflash_bidir_attn_hmma_cuda_body<false>(
      q + q_off,
      reinterpret_cast<const uint16_t*>(ctx_k_ptrs[b_idx]),
      reinterpret_cast<const uint16_t*>(ctx_v_ptrs[b_idx]),
      blk_k + kv_off,
      blk_v + kv_off,
      out_f32 + q_off,
      out_f16 ? (out_f16 + q_off) : nullptr,
      ctx_lens[b_idx], B_blk, n_heads, n_kv, swa_window, swa_ring_cap, 0, qh);
}

extern "C" __global__ void __launch_bounds__(128, 2) k_muse_dflash_bidir_attn_tiled_tq4(
    const float* __restrict__ q,
    const uint64_t* __restrict__ ctx_k_ptrs,
    const uint64_t* __restrict__ ctx_v_ptrs,
    const int32_t* __restrict__ ctx_lens,
    const uint16_t* __restrict__ blk_k,
    const uint16_t* __restrict__ blk_v,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int32_t B_blk,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes) {
  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t b_idx = static_cast<int32_t>(blockIdx.y);
  if (qh >= n_heads || head_dim != 128 || n_kv <= 0 || B_blk <= 0) return;
  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const size_t q_off = static_cast<size_t>(b_idx * B_blk) * qdim;
  const size_t kv_off = static_cast<size_t>(b_idx * B_blk) * kvdim;
  muse_dflash_bidir_attn_hmma_cuda_body<true>(
      q + q_off,
      reinterpret_cast<const uint8_t*>(ctx_k_ptrs[b_idx]),
      reinterpret_cast<const uint8_t*>(ctx_v_ptrs[b_idx]),
      blk_k + kv_off,
      blk_v + kv_off,
      out_f32 + q_off,
      out_f16 ? (out_f16 + q_off) : nullptr,
      ctx_lens[b_idx], B_blk, n_heads, n_kv, swa_window, swa_ring_cap, tq4_row_bytes, qh);
}
#else
template <bool TQ4_KV>
__device__ __forceinline__ void muse_dflash_bidir_attn_tiled_amd_body(
    const float* __restrict__ q,
    const uint64_t* __restrict__ ctx_k_ptrs,
    const uint64_t* __restrict__ ctx_v_ptrs,
    const int32_t* __restrict__ ctx_lens,
    const uint16_t* __restrict__ blk_k,
    const uint16_t* __restrict__ blk_v,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int32_t B_blk,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes) noexcept {
  const int32_t kvh = static_cast<int32_t>(blockIdx.x);
  const int32_t bm = static_cast<int32_t>(blockIdx.y);
  if (kvh >= n_kv || head_dim != 128) return;
  const int32_t G = n_heads / n_kv;
  if (G != 4) return;
  const int32_t b_idx = bm / B_blk;
  const int32_t m = bm - b_idx * B_blk;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t qh = kvh * 4 + wave;
  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;

  const uint8_t* ctx_k = reinterpret_cast<const uint8_t*>(ctx_k_ptrs[b_idx]);
  const uint8_t* ctx_v = reinterpret_cast<const uint8_t*>(ctx_v_ptrs[b_idx]);
  const int32_t ctx_len = ctx_lens[b_idx];
  const int32_t q_pos = ctx_len + m;
  const int32_t ctx_start = (swa_window > 0 && q_pos + 1 > swa_window)
                                ? max(0, q_pos + 1 - swa_window) : 0;

  __shared__ float sK[16][128];
  __shared__ float sV[16][128];

  const float scale = rsqrtf(128.0f);
  const float* q_ptr = q + static_cast<size_t>(bm) * qdim + static_cast<size_t>(qh) * 128u + lane * 4;
  float4 qv = *reinterpret_cast<const float4*>(q_ptr);
  qv.x *= scale; qv.y *= scale; qv.z *= scale; qv.w *= scale;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float run_max = -1e30f;
  float run_sum = 0.0f;

  // Collaborative load: 128 threads x 8 dims/pass x 2 passes = 16 rows x 128 dims.
  const int32_t lr = tid >> 4;   // 0..7
  const int32_t lc = (tid & 15) * 8; // 0..120 (8 dims per thread)
  const size_t tq4_sc_off = static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u;

  auto process_tile = [&](int32_t t_cnt, bool from_blk, int32_t t_base) __attribute__((always_inline)) {
    const int32_t st0 = (!from_blk && swa_ring_cap > 0) ? (t_base % swa_ring_cap) : t_base;
    auto ring_slot = [&](int32_t r) __attribute__((always_inline)) -> int32_t {
      const int32_t st = st0 + r;
      return (swa_ring_cap > 0 && st >= swa_ring_cap) ? (st - swa_ring_cap) : st;
    };
#pragma unroll
    for (int32_t pass = 0; pass < 2; ++pass) {
      const int32_t r = lr + pass * 8;
      if (r < t_cnt) {
        if constexpr (TQ4_KV) {
          if (from_blk) {
            const size_t off = static_cast<size_t>(b_idx * B_blk + t_base + r) * kvdim + static_cast<size_t>(kvh) * 128u + lc;
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
              sK[r][lc + i] = dev_f16_to_f32(blk_k[off + i]);
              sV[r][lc + i] = dev_f16_to_f32(blk_v[off + i]);
            }
          } else {
            const int32_t st = ring_slot(r);
            const uint8_t* krow = ctx_k + static_cast<size_t>(st) * static_cast<size_t>(tq4_row_bytes);
            const uint8_t* vrow = ctx_v + static_cast<size_t>(st) * static_cast<size_t>(tq4_row_bytes);
            const size_t pk_off = static_cast<size_t>(kvh) * 64u + static_cast<size_t>(lc >> 1);
            const uint32_t k_pk = *reinterpret_cast<const uint32_t*>(krow + pk_off);
            const uint32_t v_pk = *reinterpret_cast<const uint32_t*>(vrow + pk_off);
            const float k_sc = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(krow + tq4_sc_off));
            const float v_sc = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(vrow + tq4_sc_off));
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
              sK[r][lc + i] = tq_kv::dev_tq4_centroid((k_pk >> (i * 4)) & 15u) * k_sc;
              sV[r][lc + i] = tq_kv::dev_tq4_centroid((v_pk >> (i * 4)) & 15u) * v_sc;
            }
          }
        } else {
          const uint16_t* kp = nullptr;
          const uint16_t* vp = nullptr;
          if (from_blk) {
            const size_t off = static_cast<size_t>(b_idx * B_blk + t_base + r) * kvdim + static_cast<size_t>(kvh) * 128u + lc;
            kp = blk_k + off; vp = blk_v + off;
          } else {
            const int32_t st = ring_slot(r);
            const size_t off = static_cast<size_t>(st) * kvdim + static_cast<size_t>(kvh) * 128u + lc;
            kp = reinterpret_cast<const uint16_t*>(ctx_k) + off;
            vp = reinterpret_cast<const uint16_t*>(ctx_v) + off;
          }
#pragma unroll
          for (int32_t i = 0; i < 8; ++i) {
            sK[r][lc + i] = dev_f16_to_f32(kp[i]);
            sV[r][lc + i] = dev_f16_to_f32(vp[i]);
          }
        }
      } else {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          sK[r][lc + i] = 0.0f;
          sV[r][lc + i] = 0.0f;
        }
      }
    }
    __syncthreads();
    const int32_t d4 = lane * 4;
    // The tile's 16 rows at once: a row that waits for the row before it leaves the compute unit idle.
    float dot[16];
#pragma unroll
    for (int32_t r = 0; r < 16; ++r) {
      const float4 kv = *reinterpret_cast<const float4*>(&sK[r][d4]);
      dot[r] = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
    }
#pragma unroll
    for (int32_t r = 0; r < 16; ++r) {
      const float sum = muse_wave_sum(dot[r]);
      dot[r] = (r < t_cnt) ? sum : -1e30f;
    }
    float new_max = run_max;
#pragma unroll
    for (int32_t r = 0; r < 16; ++r) new_max = fmaxf(new_max, dot[r]);
    const float alpha = __expf(run_max - new_max);
    run_max = new_max;
    run_sum *= alpha;
    acc.x *= alpha; acc.y *= alpha; acc.z *= alpha; acc.w *= alpha;
#pragma unroll
    for (int32_t r = 0; r < 16; ++r) {
      const float p = __expf(dot[r] - new_max);
      const float4 vv = *reinterpret_cast<const float4*>(&sV[r][d4]);
      run_sum += p;
      acc.x = fmaf(p, vv.x, acc.x);
      acc.y = fmaf(p, vv.y, acc.y);
      acc.z = fmaf(p, vv.z, acc.z);
      acc.w = fmaf(p, vv.w, acc.w);
    }
    __syncthreads();
  };

  for (int32_t tb = ctx_start; tb < ctx_len; tb += 16) {
    process_tile(min(16, ctx_len - tb), false, tb);
  }
  for (int32_t jb = 0; jb < B_blk; jb += 16) {
    process_tile(min(16, B_blk - jb), true, jb);
  }

  const float inv = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
  const int32_t d4 = lane * 4;
  const size_t oi = static_cast<size_t>(bm) * qdim + static_cast<size_t>(qh) * 128u + d4;
  float4 ov = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
  if constexpr (TQ4_KV) {
    tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true);
  }
  *reinterpret_cast<float4*>(out_f32 + oi) = ov;
  if (out_f16) {
    out_f16[oi + 0] = dev_f32_to_f16(ov.x);
    out_f16[oi + 1] = dev_f32_to_f16(ov.y);
    out_f16[oi + 2] = dev_f32_to_f16(ov.z);
    out_f16[oi + 3] = dev_f32_to_f16(ov.w);
  }
}

extern "C" __global__ void __launch_bounds__(128) k_muse_dflash_bidir_attn_tiled(
    const float* __restrict__ q,
    const uint64_t* __restrict__ ctx_k_ptrs,
    const uint64_t* __restrict__ ctx_v_ptrs,
    const int32_t* __restrict__ ctx_lens,
    const uint16_t* __restrict__ blk_k,
    const uint16_t* __restrict__ blk_v,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int32_t B_blk,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap) {
  muse_dflash_bidir_attn_tiled_amd_body<false>(
      q, ctx_k_ptrs, ctx_v_ptrs, ctx_lens, blk_k, blk_v, out_f32, out_f16,
      B_blk, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, 0);
}

extern "C" __global__ void __launch_bounds__(128) k_muse_dflash_bidir_attn_tiled_tq4(
    const float* __restrict__ q,
    const uint64_t* __restrict__ ctx_k_ptrs,
    const uint64_t* __restrict__ ctx_v_ptrs,
    const int32_t* __restrict__ ctx_lens,
    const uint16_t* __restrict__ blk_k,
    const uint16_t* __restrict__ blk_v,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int32_t B_blk,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes) {
  muse_dflash_bidir_attn_tiled_amd_body<true>(
      q, ctx_k_ptrs, ctx_v_ptrs, ctx_lens, blk_k, blk_v, out_f32, out_f16,
      B_blk, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes);
}

// Four TQ4 indices, one a byte, to their unit centroids (tq_kv::dev_tq4_centroid) as half floats, two a word.
__device__ __forceinline__ uint2 muse_tq4x4_fp16(uint32_t n) noexcept {
  const uint32_t neg = (~n >> 3u) & 0x01010101u;  // indices 0..7 are the negatives, largest first
  const uint32_t mag = (n ^ ((neg << 3u) - neg)) & 0x07070707u;
  const uint32_t lo = __builtin_amdgcn_perm(0x77237906u, 0x8a41351cu, mag);
  const uint32_t hi = __builtin_amdgcn_perm(0x41403e3du, 0x3b393630u, mag) | (neg << 7u);
  return make_uint2(__builtin_amdgcn_perm(hi, lo, 0x05010400u), __builtin_amdgcn_perm(hi, lo, 0x07030602u));
}

// The drafter's look-back for a block of up to 16 guesses and one KV head: its 4 query heads (one a wave) share every stored
// word, loaded and unpacked once, and multiply 16 guesses by 32 words at a time. k_muse_dflash_bidir_attn_tiled_tq4 loads
// the window again for every guess. Same arguments; n_heads == 4 n_kv, B_blk <= 16 (past eight callers it is 6). Grid: (n_kv, n_blocks, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_muse_dflash_bidir_attn_shared_tq4(
    const float* __restrict__ q,
    const uint64_t* __restrict__ ctx_k_ptrs,
    const uint64_t* __restrict__ ctx_v_ptrs,
    const int32_t* __restrict__ ctx_lens,
    const uint16_t* __restrict__ blk_k,
    const uint16_t* __restrict__ blk_v,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int32_t B_blk,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes) {
  using kps::keel::gpu_compat::wmma_f32_16x16x16_f16;
  using kps::keel::gpu_compat::wmma_row_off;
  constexpr int32_t kRows = 16;  // rows of a matrix step; a smaller block leaves the last ones empty
  const int32_t kvh = static_cast<int32_t>(blockIdx.x), b = static_cast<int32_t>(blockIdx.y);
  if (kvh >= n_kv || head_dim != 128 || B_blk <= 0 || B_blk > kRows || n_heads != 4 * n_kv) return;
  union Shared {
    struct {
      uint16_t k[32][128];
      uint16_t vt[128][32];
      uint16_t p[4][kRows][32];
      float k_sc[32], v_sc[32];
#if !ANNUL_AMD_GFX12
      uint16_t q[4][kRows][128];
#endif
    } t;
    float o[4][kRows][128];
  };
  alignas(32) __shared__ Shared sh;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5, lane = tid & 31, l16 = lane & 15, lhi = lane >> 4;
  const int32_t qdim = n_heads * 128, kvdim = n_kv * 128;
  const uint8_t* ck = reinterpret_cast<const uint8_t*>(ctx_k_ptrs[b]);
  const uint8_t* cv = reinterpret_cast<const uint8_t*>(ctx_v_ptrs[b]);
  const int32_t ctx_len = ctx_lens[b];
  const auto first_seen = [&](int32_t m) __attribute__((always_inline)) -> int32_t {
    return (swa_window > 0) ? max(0, ctx_len + m + 1 - swa_window) : 0;
  };
  const int32_t first = min(ctx_len, first_seen(0)), last_first = first_seen(B_blk - 1);
  const int32_t n_ctx = (ctx_len - first + 31) >> 5;  // tiles of stored words; the block's own 16 make one more
  const float scale = rsqrtf(128.0f) * kMuseLog2e;

  const float* q_row = q + (static_cast<size_t>(b) * B_blk + min(l16, B_blk - 1)) * qdim + static_cast<size_t>(kvh * 4 + wave) * 128u;
#if ANNUL_AMD_GFX12
  uint4 q_own[8];  // a thread's eight columns of every sixteen
#endif
#pragma unroll
  for (int32_t ks = 0; ks < 8; ++ks) {
    uint16_t qt[8];
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) qt[j] = dev_f32_to_f16(q_row[ks * 16 + lhi * 8 + j]);
#if ANNUL_AMD_GFX12
    __builtin_memcpy(&q_own[ks], qt, 16);
#else
    __builtin_memcpy(&sh.t.q[wave][l16][ks * 16 + lhi * 8], qt, 16);
#endif
  }

  const int32_t tok = tid >> 2, seg = tid & 3, sc_tok = tid & 31;  // a thread brings 32 columns of one word
  uint4 raw_k = make_uint4(0u, 0u, 0u, 0u), raw_v = raw_k;
  float raw_sc = 0.0f;
  const auto fetch = [&](int32_t ti) __attribute__((always_inline)) {
    const int32_t t0 = first + (ti << 5), n = min(32, ctx_len - t0);
    const int32_t s0 = (swa_ring_cap > 0) ? (t0 % swa_ring_cap) : t0;
    const auto slot = [&](int32_t t) __attribute__((always_inline)) -> size_t {
      const int32_t at = s0 + t;
      return static_cast<size_t>((swa_ring_cap > 0 && at >= swa_ring_cap) ? (at - swa_ring_cap) : at) * static_cast<size_t>(tq4_row_bytes);
    };
    raw_k = raw_v = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
    raw_sc = 0.0f;
    if (tok < n) {
      const size_t at = slot(tok) + static_cast<size_t>(kvh) * 64u + static_cast<size_t>(seg) * 16u;
      raw_k = *reinterpret_cast<const uint4*>(ck + at);
      raw_v = *reinterpret_cast<const uint4*>(cv + at);
    }
    if (tid < 64 && sc_tok < n) {
      const uint8_t* c = (tid < 32) ? ck : cv;
      raw_sc = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(c + slot(sc_tok) + static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u));
    }
  };
  const auto put_v = [&](int32_t d, uint32_t two) __attribute__((always_inline)) {
    sh.t.vt[d][tok] = static_cast<uint16_t>(two & 0xFFFFu);
    sh.t.vt[d + 1][tok] = static_cast<uint16_t>(two >> 16u);
  };
  const auto store_ctx = [&]() __attribute__((always_inline)) {
    const uint32_t kw[4] = {raw_k.x, raw_k.y, raw_k.z, raw_k.w}, vw[4] = {raw_v.x, raw_v.y, raw_v.z, raw_v.w};
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {  // eight columns each
      const auto eight = [](uint32_t w) __attribute__((always_inline)) -> uint4 {
        const uint32_t ev = w & 0x0f0f0f0fu, od = (w >> 4u) & 0x0f0f0f0fu;
        const uint2 a = muse_tq4x4_fp16(__builtin_amdgcn_perm(od, ev, 0x05010400u));
        const uint2 c = muse_tq4x4_fp16(__builtin_amdgcn_perm(od, ev, 0x07030602u));
        return make_uint4(a.x, a.y, c.x, c.y);
      };
      const int32_t d = seg * 32 + i * 8;
      *reinterpret_cast<uint4*>(&sh.t.k[tok][d]) = eight(kw[i]);
      const uint4 v = eight(vw[i]);
      put_v(d, v.x); put_v(d + 2, v.y); put_v(d + 4, v.z); put_v(d + 6, v.w);
    }
    if (tid < 32) sh.t.k_sc[sc_tok] = raw_sc;
    else if (tid < 64) sh.t.v_sc[sc_tok] = raw_sc;
  };
  const auto store_blk = [&]() __attribute__((always_inline)) {
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      const int32_t d = seg * 32 + i * 8;
      uint4 kq = make_uint4(0u, 0u, 0u, 0u), v = kq;
      if (tok < B_blk) {
        const size_t at = (static_cast<size_t>(b) * B_blk + tok) * kvdim + static_cast<size_t>(kvh) * 128u + d;
        kq = *reinterpret_cast<const uint4*>(blk_k + at);
        v = *reinterpret_cast<const uint4*>(blk_v + at);
      }
      *reinterpret_cast<uint4*>(&sh.t.k[tok][d]) = kq;
      put_v(d, v.x); put_v(d + 2, v.y); put_v(d + 4, v.z); put_v(d + 6, v.w);
    }
    if (tid < 32) sh.t.k_sc[sc_tok] = 1.0f;
    else if (tid < 64) sh.t.v_sc[sc_tok] = 1.0f;
  };

  f32_vec8_t o_acc[8];
#pragma unroll
  for (int32_t db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_cur[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float l_cur[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if (n_ctx > 0) fetch(0);
#pragma unroll 1
  for (int32_t ti = 0; ti <= n_ctx; ++ti) {
    const bool own = (ti == n_ctx);  // the block's own guesses, all of which see each other
    const int32_t t0 = first + (ti << 5), n = own ? B_blk : min(32, ctx_len - t0);
    const bool all_seen = !own && n == 32 && t0 >= last_first;
    if (own) store_blk();
    else store_ctx();
    kps::keel::gpu_compat::lds_barrier();
    if (ti + 1 < n_ctx) fetch(ti + 1);

    f32_vec8_t s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, s1 = s0;
#pragma unroll
    for (int32_t ks = 0; ks < 8; ++ks) {
#if ANNUL_AMD_GFX12
      const fp16_vec16_t qf = muse_wmma_row_f16_own(q_own[ks]);
#else
      const fp16_vec16_t qf = muse_wmma_row_f16(&sh.t.q[wave][l16][ks * 16]);
#endif
      s0 = wmma_f32_16x16x16_f16(qf, muse_wmma_row_f16(&sh.t.k[l16][ks * 16]), s0);
      s1 = wmma_f32_16x16x16_f16(qf, muse_wmma_row_f16(&sh.t.k[16 + l16][ks * 16]), s1);
    }
    const float ksc0 = scale * sh.t.k_sc[l16], ksc1 = scale * sh.t.k_sc[16 + l16];
    const float vsc0 = sh.t.v_sc[l16], vsc1 = sh.t.v_sc[16 + l16];
    float rescale[8];
    const bool moved = muse_tile_softmax8(
        all_seen, kRows, lhi, l16, m_cur, l_cur, rescale,
        [&](int32_t k, int32_t m, float& x0, float& x1) __attribute__((always_inline)) {
          x0 = s0[k] * ksc0;
          x1 = s1[k] * ksc1;
          if (!all_seen && !own) {  // the window's edge: a later guess sees fewer of the oldest words
            if (t0 + l16 < first_seen(m)) x0 = -INFINITY;
            if (t0 + 16 + l16 < first_seen(m)) x1 = -INFINITY;
          }
        },
        [&](int32_t t) __attribute__((always_inline)) { return t < n; },
        [&](int32_t, int32_t m, float p0, float p1) __attribute__((always_inline)) {
          sh.t.p[wave][m][l16] = dev_f32_to_f16(p0 * vsc0);
          sh.t.p[wave][m][16 + l16] = dev_f32_to_f16(p1 * vsc1);
        });
    if (moved) {
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) o_acc[db][k] *= rescale[k];
      }
    }
    kps::keel::gpu_compat::wait_lds();
#pragma unroll
    for (int32_t kt = 0; kt < 2; ++kt) {
      const fp16_vec16_t pa = muse_wmma_row_f16(&sh.t.p[wave][l16][kt * 16]);
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        o_acc[db] = wmma_f32_16x16x16_f16(pa, muse_wmma_row_f16(&sh.t.vt[db * 16 + l16][kt * 16]), o_acc[db]);
      }
    }
    kps::keel::gpu_compat::lds_barrier();
  }

  // A thread holds one column of every sixteen for 8 guesses; the inverse transform wants a whole guess in one wave.
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const float inv = (l_cur[k] > 0.0f) ? (1.0f / l_cur[k]) : 0.0f;
#pragma unroll
    for (int32_t db = 0; db < 8; ++db) sh.o[wave][wmma_row_off(lhi, k)][db * 16 + l16] = o_acc[db][k] * inv;
  }
  kps::keel::gpu_compat::wait_lds();
  const int32_t d4 = lane * 4;
#pragma unroll 1
  for (int32_t m = 0; m < B_blk; ++m) {
    float4 v = *reinterpret_cast<const float4*>(&sh.o[wave][m][d4]);
    tq_kv::dev_fwht128_wave32_contig(v, lane, /*inverse=*/true);
    const size_t at = (static_cast<size_t>(b) * B_blk + m) * qdim + static_cast<size_t>(kvh * 4 + wave) * 128u + d4;
    *reinterpret_cast<float4*>(out_f32 + at) = v;
    if (out_f16) {
      out_f16[at + 0] = dev_f32_to_f16(v.x);
      out_f16[at + 1] = dev_f32_to_f16(v.y);
      out_f16[at + 2] = dev_f32_to_f16(v.z);
      out_f16[at + 3] = dev_f32_to_f16(v.w);
    }
  }
}
#endif

// Batched DFlash-2 conv: resets x_prev to 0 at every block boundary (t % B_blk == 0).
// Grid: ((D + 255) / 256, n_blocks * B_blk, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_dflash_conv_batch(
    const float* __restrict__ x,
    const float* __restrict__ base_kernel,
    const float* __restrict__ dyn_proj,
    float* __restrict__ res,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t M,
    int32_t B_blk,
    int32_t D,
    int32_t group_size,
    int32_t side,
    int32_t add_res) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  if (c >= D || t >= M || B_blk <= 0) return;
  const int32_t t_loc = t % B_blk;
  const int32_t n_groups = D / group_size;
  const int32_t grp = c / group_size;
  const float* bk0 = base_kernel + static_cast<size_t>(side * 2 + 0) * D;
  const float* bk1 = base_kernel + static_cast<size_t>(side * 2 + 1) * D;
  const float* dt = dyn_proj + static_cast<size_t>(t) * (4 * n_groups);
  const float w0 = bk0[c] + dt[(side * 2 + 0) * n_groups + grp];
  const float w1 = bk1[c] + dt[(side * 2 + 1) * n_groups + grp];
  const float x_cur = x[static_cast<size_t>(t) * D + c];
  const float x_prev = (t_loc > 0) ? x[static_cast<size_t>(t - 1) * D + c] : 0.0f;
  const float y = fmaf(w0, x_cur, w1 * x_prev);
  const size_t idx = static_cast<size_t>(t) * D + c;
  if (add_res && res) res[idx] += y;
  if (out_f32) out_f32[idx] = y;
  if (out_f16) out_f16[idx] = dev_f32_to_f16(y);
  if (out_bf16) out_bf16[idx] = dev_f32_to_bf16_rn(y);
}

// Batched DFlash-2 QK-Norm + RoPE (per-block pos_bases[b_idx] + m_in_block).
// Also supports batched context-KV write when is_q == 0 && k_dst_ptrs != nullptr!
// Grid: (n_h, n_blocks * B_blk, 1), Block: 64.
extern "C" __global__ void __launch_bounds__(64) k_muse_dflash_qk_norm_rope_batch(
    float* __restrict__ qk_in,
    const float* __restrict__ v_in,
    const float* __restrict__ norm_w,
    uint16_t* __restrict__ blk_k_dst,
    uint16_t* __restrict__ blk_v_dst,
    const int32_t* __restrict__ pos_bases,
    int32_t B_blk,
    int32_t M,
    int32_t n_h,
    int32_t head_dim,
    int32_t is_q,
    float rope_theta,
    float eps) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (h >= n_h || m >= M || B_blk <= 0) return;
  const int32_t b_idx = m / B_blk;
  const int32_t m_loc = m - b_idx * B_blk;
  const int32_t pos = pos_bases[b_idx] + m_loc;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t half_hd = head_dim >> 1;
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_dim = n_h * head_dim;
  float* vec = qk_in + static_cast<size_t>(m) * row_dim + static_cast<size_t>(h) * head_dim;
  __shared__ float s_sum[2];
  float x0 = 0.0f, x1 = 0.0f, ss = 0.0f;
  if (tid < half_hd) {
    x0 = vec[tid];
    x1 = vec[tid + half_hd];
    ss = fmaf(x0, x0, x1 * x1);
  }
  ss = muse_wave_sum(ss);
  if (lane == 0) s_sum[wave] = ss;
  __syncthreads();
  const float inv = rsqrtf((s_sum[0] + s_sum[1]) / static_cast<float>(head_dim) + eps);
  if (tid < half_hd) {
    float y0 = x0 * inv * norm_w[tid];
    float y1 = x1 * inv * norm_w[tid + half_hd];
    if (rope_theta > 0.0f) {
      const float freq = static_cast<float>(pos) *
                         powf(rope_theta, -static_cast<float>(2 * tid) / static_cast<float>(head_dim));
      float s_val, c_val;
      __sincosf(freq, &s_val, &c_val);
      const float r0 = y0 * c_val - y1 * s_val;
      const float r1 = y1 * c_val + y0 * s_val;
      y0 = r0; y1 = r1;
    }
    if (is_q) {
      vec[tid] = y0;
      vec[tid + half_hd] = y1;
    } else {
      const size_t off = static_cast<size_t>(m) * row_dim + static_cast<size_t>(h) * head_dim;
      const float* vr = v_in + off;
      blk_k_dst[off + tid] = dev_f32_to_f16(y0);
      blk_k_dst[off + tid + half_hd] = dev_f32_to_f16(y1);
      blk_v_dst[off + tid] = dev_f32_to_f16(vr[tid]);
      blk_v_dst[off + tid + half_hd] = dev_f32_to_f16(vr[tid + half_hd]);
    }
  }
}

// ---------------------------------------------------------------------------
// Cross-Slot GPU KV Prefix Cloning (Full-Attn contiguous & SWA/DFlash-2 ring)
// Copies immutable KV prefix rows GPU-to-GPU at full HBM/UMA bandwidth (<1 ms
// for 32k tokens = ~130 MiB) across active/idle slots and pinned checkpoints.
// ---------------------------------------------------------------------------

// Copies [0..n_rows) across n_layers with 16 rows/WG (Block=256, 16 threads/row).
// Grid: ((n_rows + 15) / 16, n_layers, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_kv_clone_2d(
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src,
    uint64_t dst_layer_stride,
    uint64_t src_layer_stride,
    int32_t row_bytes,
    int32_t n_layers,
    int32_t n_rows) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t local_r = tid >> 4;   // 0..15
  const int32_t lane16 = tid & 15;    // 0..15
  const int32_t r = static_cast<int32_t>(blockIdx.x) * 16 + local_r;
  const int32_t l = static_cast<int32_t>(blockIdx.y);
  if (r >= n_rows || l >= n_layers) return;
  uint8_t* d = dst + static_cast<uint64_t>(l) * dst_layer_stride +
               static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);
  const uint8_t* s = src + static_cast<uint64_t>(l) * src_layer_stride +
                     static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);
  const int32_t n_u4 = row_bytes >> 4;
  uint4* d4 = reinterpret_cast<uint4*>(d);
  const uint4* s4 = reinterpret_cast<const uint4*>(s);
  for (int32_t i = lane16; i < n_u4; i += 16) {
    d4[i] = s4[i];
  }
  const int32_t tail_off = n_u4 << 4;
  for (int32_t b = tail_off + lane16; b < row_bytes; b += 16) {
    d[b] = s[b];
  }
}

// Copies [pos_start .. pos_start + n_rows) across n_layers with optional ring wrap.
// ring_cap > 0 indexes at (pos % ring_cap); ring_cap == 0 indexes packed [0..n_rows).
// Handles slot->slot, slot->snapshot, and snapshot->slot with one kernel.
// Grid: ((n_rows + 15) / 16, n_layers, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_kv_clone_ring(
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src,
    uint64_t dst_layer_stride,
    uint64_t src_layer_stride,
    int32_t row_bytes,
    int32_t n_layers,
    int32_t pos_start,
    int32_t n_rows,
    int32_t dst_ring_cap,
    int32_t src_ring_cap) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t local_r = tid >> 4;
  const int32_t lane16 = tid & 15;
  const int32_t i_row = static_cast<int32_t>(blockIdx.x) * 16 + local_r;
  const int32_t l = static_cast<int32_t>(blockIdx.y);
  if (i_row >= n_rows || l >= n_layers) return;
  const int32_t pos = pos_start + i_row;
  const int32_t dst_r = (dst_ring_cap > 0) ? (pos % dst_ring_cap) : i_row;
  const int32_t src_r = (src_ring_cap > 0) ? (pos % src_ring_cap) : i_row;
  uint8_t* d = dst + static_cast<uint64_t>(l) * dst_layer_stride +
               static_cast<uint64_t>(dst_r) * static_cast<uint64_t>(row_bytes);
  const uint8_t* s = src + static_cast<uint64_t>(l) * src_layer_stride +
                     static_cast<uint64_t>(src_r) * static_cast<uint64_t>(row_bytes);
  const int32_t n_u4 = row_bytes >> 4;
  uint4* d4 = reinterpret_cast<uint4*>(d);
  const uint4* s4 = reinterpret_cast<const uint4*>(s);
  for (int32_t i = lane16; i < n_u4; i += 16) {
    d4[i] = s4[i];
  }
  const int32_t tail_off = n_u4 << 4;
  for (int32_t b = tail_off + lane16; b < row_bytes; b += 16) {
    d[b] = s[b];
  }
}

// ---------------------------------------------------------------------------
// O(L) NoPE Page-Centroid Sparse Full Attention (64-token pages, TQ4 FWHT-128)
// Entry layout per (page, kvh): 144 B = int8_t mu[128] + float scale + 12B pad.
// Because Muse Glimmer 1.5's 13 full-attention layers are NoPE (rope_theta=0),
// keys within a 64-token page are never rotated out of phase, making per-head
// max-vote centroid scoring razor-sharp at 32k..1M context.
// ---------------------------------------------------------------------------
inline constexpr int32_t kMuseCentroidPageToks = 64;
inline constexpr int32_t kMuseCentroidEntryBytes = 144;

__device__ __forceinline__ int32_t muse_wave_sum_i32(int32_t v) noexcept {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
  return v;
}

// Builds 64-token NoPE key centroids directly from TQ4 k_cache.
// Grid: (n_pages, n_kv, 1), Block: 128 (4 waves x 32 lanes = 128 dims).
extern "C" __global__ void __launch_bounds__(128) k_muse_build_kv_page_centroids_tq4(
    const uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ page_centroids,
    int32_t page_start,
    int32_t n_pages,
    int32_t n_kv,
    int32_t tq4_row_bytes) {
  const int32_t p_rel = static_cast<int32_t>(blockIdx.x);
  const int32_t kvh = static_cast<int32_t>(blockIdx.y);
  if (p_rel >= n_pages || kvh >= n_kv) return;
  const int32_t p = page_start + p_rel;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const size_t row_bytes = static_cast<size_t>(tq4_row_bytes);
  const size_t sc_off = static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u;
  const int32_t w4 = tid >> 3;        // 0..15 (32-bit word within 64B TQ4 head)
  const int32_t nib = tid & 7;        // 0..7 (element within 8-nibble word)
  const size_t pay_off = static_cast<size_t>(kvh) * 64u + static_cast<size_t>(w4) * 4u;

  float acc = 0.0f;
  const int32_t t0 = p * kMuseCentroidPageToks;
#pragma unroll 4
  for (int32_t i = 0; i < kMuseCentroidPageToks; ++i) {
    const uint8_t* rp = k_cache + static_cast<size_t>(t0 + i) * row_bytes;
    const uint32_t pk = *reinterpret_cast<const uint32_t*>(rp + pay_off);
    const float ksc = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(rp + sc_off)) * kMuseTq4I8Scale;
    uint32_t u0, u1;
    muse_unpack_tq4x8_i8x2(pk, u0, u1);
    const uint32_t uw = (nib < 4) ? u0 : u1;
    const int8_t qv = static_cast<int8_t>((uw >> ((nib & 3) * 8)) & 0xFFu);
    acc = fmaf(static_cast<float>(qv), ksc, acc);
  }
  const float mu = acc * (1.0f / static_cast<float>(kMuseCentroidPageToks));
  float amax = fabsf(mu);
  amax = muse_wave_max(amax);
  __shared__ float s_wmax[4];
  if (lane == 0) s_wmax[wave] = amax;
  __syncthreads();
  const float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
  const float inv = (gmax > 1e-30f) ? (127.0f / gmax) : 0.0f;
  const int8_t q_mu = static_cast<int8_t>(max(-127, min(127, __float2int_rn(mu * inv))));
  uint8_t* dst = page_centroids + (static_cast<size_t>(p) * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) *
                 static_cast<size_t>(kMuseCentroidEntryBytes);
  dst[tid] = static_cast<uint8_t>(q_mu);
  if (tid == 0) {
    *reinterpret_cast<float*>(dst + 128) = gmax * (1.0f / 127.0f);
  }
}

// Stage 0 for O(L) NoPE Sparse Full Attention (AMD gfx1151 & CUDA sm_86+):
// Computes per-head max-vote INT8 centroid scores over middle 64-token pages and
// writes the selected 32-token KV block indices (in backward order: local -> top-K -> sink)
// for each (kv_head_group, q_block) WG. Zero spills, ~40 VGPRs, <15 us per layer.
// Grid: (n_kv * ((G + 7) / 8), (M + 15) / 16, 1), Block: 256.
inline constexpr int32_t kMuseSparseMaxBlocks = 320;  // up to 160 pages = 10,240 attended tokens

extern "C" __global__ void __launch_bounds__(256) k_muse_select_sparse_pages_tq4(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ page_centroids,
    uint16_t* __restrict__ out_kblks,
    int32_t* __restrict__ out_counts,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t n_valid_pages,
    int32_t sparse_k_pages) {
  if (M <= 0) return;
  const int32_t G = n_heads / n_kv;
  const int32_t g_grp_cnt = (G + 7) / 8;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t by = static_cast<int32_t>(blockIdx.y);
  const int32_t kvh = bx / g_grp_cnt;
  const int32_t g_grp = bx - kvh * g_grp_cnt;
  const int32_t q_base = by * 16;
  const int32_t q_cnt = min(16, M - q_base);
  if (kvh >= n_kv || q_cnt <= 0) return;

  const int32_t wg_idx = by * static_cast<int32_t>(gridDim.x) + bx;
  uint16_t* dst_blks = out_kblks + static_cast<size_t>(wg_idx) * static_cast<size_t>(kMuseSparseMaxBlocks);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gh = g_grp * 8 + wave;
  const bool active_wave = (gh < G);
  const int32_t qh = kvh * G + gh;
  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const int32_t wg_t_end = pos0 + q_base + q_cnt;

  constexpr int32_t kSinkPages = 2;     // first 128 tokens always attended
  constexpr int32_t kLocalPages = 16;   // last 1024 tokens before q_base always attended
  constexpr int32_t kMaxPages = kMuseSparseMaxBlocks / 2;
  const int32_t total_pages = (wg_t_end + 63) >> 6;
  const int32_t local_start_p = max(kSinkPages, ((pos0 + q_base) >> 6) - kLocalPages);
  const int32_t mid_end_p = min(local_start_p, n_valid_pages);
  const int32_t mid_cnt = max(0, mid_end_p - kSinkPages);
  const int32_t eff_k = min(max(0, sparse_k_pages), kMaxPages - kSinkPages - kLocalPages - 2);

  __shared__ uint32_t q_mean_i8[8][32];
  __shared__ float q_mean_sc[8];
  __shared__ float mid_scores[1024];

  if (mid_cnt > eff_k && eff_k > 0) {
    float4 qm_sum = make_float4(0.f, 0.f, 0.f, 0.f);
    if (active_wave) {
#pragma unroll 1
      for (int32_t r = 0; r < q_cnt; ++r) {
        const float* qp = qkvg + static_cast<size_t>(q_base + r) * stride + static_cast<size_t>(qh) * 128u;
        const float4 qv = *reinterpret_cast<const float4*>(qp + lane * 4);
        qm_sum.x += qv.x; qm_sum.y += qv.y; qm_sum.z += qv.z; qm_sum.w += qv.w;
      }
    }
    float am = fmaxf(fmaxf(fabsf(qm_sum.x), fabsf(qm_sum.y)), fmaxf(fabsf(qm_sum.z), fabsf(qm_sum.w)));
    am = muse_wave_max(am);
    const float id = (am > 0.0f) ? (127.0f * muse_rcpf(am)) : 0.0f;
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qm_sum.x * id))))));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qm_sum.y * id))))));
    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qm_sum.z * id))))));
    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qm_sum.w * id))))));
    q_mean_i8[wave][lane] = active_wave ? (b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u)) : 0u;
    if (lane == 0) q_mean_sc[wave] = active_wave ? (am * (1.0f / (127.0f * static_cast<float>(q_cnt)))) : 0.0f;
    __syncthreads();

    const int32_t score_cnt = min(mid_cnt, 1024);
#pragma unroll 1
    for (int32_t idx = wave; idx < score_cnt; idx += 8) {
      const int32_t p = kSinkPages + idx;
      const uint8_t* cp = page_centroids +
          (static_cast<size_t>(p) * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) *
          static_cast<size_t>(kMuseCentroidEntryBytes);
      const uint32_t cw = *reinterpret_cast<const uint32_t*>(cp + lane * 4);
      const float csc = *reinterpret_cast<const float*>(cp + 128);
      float best_h = -INFINITY;
#pragma unroll 1
      for (int32_t hw = 0; hw < 8; ++hw) {
        if (g_grp * 8 + hw < G) {
          int32_t dp = muse_sdot4(q_mean_i8[hw][lane], cw, 0);
          dp = muse_wave_sum_i32(dp);
          best_h = fmaxf(best_h, static_cast<float>(dp) * q_mean_sc[hw] * csc);
        }
      }
      if (lane == 0) mid_scores[idx] = best_h;
    }
    __syncthreads();

    if (wave == 0) {
      int32_t out_n = 0;
      auto emit_page = [&](int32_t p) __attribute__((always_inline)) {
        const int32_t hi = p * 2 + 1;
        const int32_t lo = p * 2;
        if (hi * 32 < wg_t_end && out_n < kMuseSparseMaxBlocks) {
          if (lane == 0) dst_blks[out_n] = static_cast<uint16_t>(hi);
          ++out_n;
        }
        if (lo * 32 < wg_t_end && out_n < kMuseSparseMaxBlocks) {
          if (lane == 0) dst_blks[out_n] = static_cast<uint16_t>(lo);
          ++out_n;
        }
      };
#pragma unroll 1
      for (int32_t p = total_pages - 1; p >= local_start_p; --p) emit_page(p);
#pragma unroll 1
      for (int32_t pick = 0; pick < eff_k && out_n + 2 <= kMuseSparseMaxBlocks - 2 * kSinkPages; ++pick) {
        float bv = -INFINITY;
        int32_t bi = -1;
#pragma unroll 1
        for (int32_t i = lane; i < score_cnt; i += 32) {
          const float v = mid_scores[i];
          if (v > bv) { bv = v; bi = i; }
        }
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_xor(bv, off, 32);
          const int32_t oi = __shfl_xor(bi, off, 32);
          if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (bi < 0 || !isfinite(bv)) break;
        emit_page(kSinkPages + bi);
        if (lane == 0) mid_scores[bi] = -INFINITY;
        kps::keel::gpu_compat::wait_lds();
        asm volatile("" ::: "memory");
      }
#pragma unroll 1
      for (int32_t p = min(kSinkPages, total_pages) - 1; p >= 0; --p) emit_page(p);
      if (lane == 0) out_counts[wg_idx] = out_n;
    }
  } else {
    if (tid == 0) {
      int32_t out_n = 0;
      const int32_t n_blk = (wg_t_end + 31) >> 5;
#pragma unroll 1
      for (int32_t b = n_blk - 1; b >= 0 && out_n < kMuseSparseMaxBlocks; --b) {
        dst_blks[out_n++] = static_cast<uint16_t>(b);
      }
      out_counts[wg_idx] = out_n;
    }
  }
}

// Sparse NoPE Full-Attention FA2 (AMD gfx1151, 0 spills, <32 KiB LDS = 2 WGs/CU):
// Consumes pre-selected 32-token KV block list from k_muse_select_sparse_pages_tq4.
// Grid: (n_kv * ((G + 7) / 8), (M + 15) / 16, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_gqa16_prefill_fa2_tq4_w8_sparse(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const uint16_t* __restrict__ sel_kblks_in,
    const int32_t* __restrict__ sel_counts_in,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t tq4_row_bytes,
    int32_t salt_layer) {
  if (head_dim != 128 || M <= 0) return;
  const int32_t G = n_heads / n_kv;
  const int32_t g_grp_cnt = (G + 7) / 8;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t by = static_cast<int32_t>(blockIdx.y);
  const int32_t kvh = bx / g_grp_cnt;
  const int32_t g_grp = bx - kvh * g_grp_cnt;
  const int32_t q_base = by * 16;
  const int32_t q_cnt = min(16, M - q_base);
  if (kvh >= n_kv || q_cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gh = g_grp * 8 + wave;
  const bool active_wave = (gh < G);
  const int32_t qh = kvh * G + gh;

  const int32_t qdim = n_heads * 128;
  const int32_t kvdim = n_kv * 128;
  const int32_t stride = 2 * qdim + 2 * kvdim;
  const float scale_log2e = rsqrtf(128.0f) * kMuseLog2e;
  const int32_t wg_t_end = pos0 + q_base + q_cnt;
  const int32_t te_min = pos0 + q_base + 1;
  const size_t row_bytes = static_cast<size_t>(tq4_row_bytes);
  const size_t sc_off = static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u;

  const int32_t wg_idx = by * static_cast<int32_t>(gridDim.x) + bx;
  const int32_t n_kblk = sel_counts_in[wg_idx];
  const uint16_t* my_kblks = sel_kblks_in + static_cast<size_t>(wg_idx) * static_cast<size_t>(kMuseSparseMaxBlocks);

#if !defined(__CUDACC__)
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  __shared__ union {
    uint32_t q_i8[8][16][33];
    float o_f32[8][128];
  } q_or_o;
  __shared__ uint32_t k_i8[32][33];
  __shared__ uint32_t vt_i8[128][9];
  __shared__ uint32_t p_u8[8][16][9];
  __shared__ float q_sc[8][16];
  __shared__ float k_sc[32];
  __shared__ float v_sc[32];
  __shared__ float p_sc[8][16];
  __shared__ uint16_t s_kblks[kMuseSparseMaxBlocks];

  for (int32_t i = tid; i < n_kblk; i += 256) {
    s_kblks[i] = my_kblks[i];
  }
  for (int32_t r = 0; r < 16; ++r) {
    if (active_wave && r < q_cnt) {
      const float* qp = qkvg + static_cast<size_t>(q_base + r) * stride + static_cast<size_t>(qh) * 128u;
      const float4 qv = *reinterpret_cast<const float4*>(qp + lane * 4);
      float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
      amax = muse_dpp_row16_max(amax);
      amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
      const float d = amax * (1.0f / 127.0f) * scale_log2e;
      const float id = (amax > 0.0f) ? (127.0f * muse_rcpf(amax)) : 0.0f;
      const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.x * id))))));
      const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.y * id))))));
      const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.z * id))))));
      const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv.w * id))))));
      q_or_o.q_i8[wave][r][lane] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
      if (lane == 0) q_sc[wave][r] = d;
    } else {
      q_or_o.q_i8[wave][r][lane] = 0u;
      if (lane == 0) q_sc[wave][r] = 0.0f;
    }
  }
  __syncthreads();

  f32_vec8_t o_acc[8];
#pragma unroll
  for (int32_t db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m_cur[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float l_cur[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const bool is_v_ldr = (tid >= 128);
  const int32_t lt = tid & 127;
  const int32_t l_tok = lt >> 2;
  const int32_t l_seg = lt & 3;
  const int32_t l_tg = l_tok >> 2;
  const int32_t l_t4 = l_tok & 3;
  const size_t pay_off = static_cast<size_t>(kvh) * 64u + static_cast<size_t>(l_seg) * 16u;
  const uint8_t* my_cache = is_v_ldr ? v_cache : k_cache;
  const int32_t sc_tok = tid & 31;
  const uint8_t* sc_ptr = (tid >= 32) ? v_cache : k_cache;
  const int32_t pw = l16 >> 2;
  const bool is_pw = ((l16 & 3) == 0);

  uint4 pf_pk = make_uint4(0u, 0u, 0u, 0u);
  uint16_t pf_sr = 0u;
  auto load_one = [&](int32_t kb, uint4& pk, uint16_t& sr) __attribute__((always_inline)) {
    const int32_t t_cnt = min(32, wg_t_end - kb);
    if (l_tok < t_cnt) {
      pk = *reinterpret_cast<const uint4*>(my_cache + static_cast<size_t>(kb + l_tok) * row_bytes + pay_off);
    } else {
      pk = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 64 && sc_tok < t_cnt) {
      sr = *reinterpret_cast<const uint16_t*>(sc_ptr + static_cast<size_t>(kb + sc_tok) * row_bytes + sc_off);
    } else {
      sr = 0u;
    }
  };
  auto store_one = [&](const uint4& w, uint16_t sr) __attribute__((always_inline)) {
    uint32_t u0, u1;
    if (!is_v_ldr) {
      muse_unpack_tq4x8_i8x2(w.x, u0, u1); k_i8[l_tok][l_seg * 8 + 0] = u0; k_i8[l_tok][l_seg * 8 + 1] = u1;
      muse_unpack_tq4x8_i8x2(w.y, u0, u1); k_i8[l_tok][l_seg * 8 + 2] = u0; k_i8[l_tok][l_seg * 8 + 3] = u1;
      muse_unpack_tq4x8_i8x2(w.z, u0, u1); k_i8[l_tok][l_seg * 8 + 4] = u0; k_i8[l_tok][l_seg * 8 + 5] = u1;
      muse_unpack_tq4x8_i8x2(w.w, u0, u1); k_i8[l_tok][l_seg * 8 + 6] = u0; k_i8[l_tok][l_seg * 8 + 7] = u1;
    } else {
      muse_unpack_tq4x8_i8x2(w.x, u0, u1);
      vt_i8[l_seg * 32 +  0 + l_t4][l_tg] = muse_xpose_4x4_t4(u0, l_t4);
      vt_i8[l_seg * 32 +  4 + l_t4][l_tg] = muse_xpose_4x4_t4(u1, l_t4);
      muse_unpack_tq4x8_i8x2(w.y, u0, u1);
      vt_i8[l_seg * 32 +  8 + l_t4][l_tg] = muse_xpose_4x4_t4(u0, l_t4);
      vt_i8[l_seg * 32 + 12 + l_t4][l_tg] = muse_xpose_4x4_t4(u1, l_t4);
      muse_unpack_tq4x8_i8x2(w.z, u0, u1);
      vt_i8[l_seg * 32 + 16 + l_t4][l_tg] = muse_xpose_4x4_t4(u0, l_t4);
      vt_i8[l_seg * 32 + 20 + l_t4][l_tg] = muse_xpose_4x4_t4(u1, l_t4);
      muse_unpack_tq4x8_i8x2(w.w, u0, u1);
      vt_i8[l_seg * 32 + 24 + l_t4][l_tg] = muse_xpose_4x4_t4(u0, l_t4);
      vt_i8[l_seg * 32 + 28 + l_t4][l_tg] = muse_xpose_4x4_t4(u1, l_t4);
    }
    if (tid < 32) k_sc[sc_tok] = dev_f16_to_f32(sr) * kMuseTq4I8Scale;
    else if (tid < 64) v_sc[sc_tok] = dev_f16_to_f32(sr) * kMuseTq4I8Scale;
  };

  if (n_kblk > 0) load_one(static_cast<int32_t>(s_kblks[0]) * 32, pf_pk, pf_sr);
  for (int32_t bi = 0; bi < n_kblk; ++bi) {
    const int32_t kb = static_cast<int32_t>(s_kblks[bi]) * 32;
    const int32_t t_cnt = min(32, wg_t_end - kb);
    const bool full_interior = (q_cnt == 16) && (kb + 32 <= te_min);
    store_one(pf_pk, pf_sr);
    __syncthreads();
    if (bi + 1 < n_kblk) load_one(static_cast<int32_t>(s_kblks[bi + 1]) * 32, pf_pk, pf_sr);

    if (active_wave) {
      i32_vec8_t s0 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t s1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int32_t ks = 0; ks < 8; ++ks) {
        const int32_t xk = ks * 4;
        const i32_vec4_t qa = {static_cast<int32_t>(q_or_o.q_i8[wave][l16][xk + 0]),
                               static_cast<int32_t>(q_or_o.q_i8[wave][l16][xk + 1]),
                               static_cast<int32_t>(q_or_o.q_i8[wave][l16][xk + 2]),
                               static_cast<int32_t>(q_or_o.q_i8[wave][l16][xk + 3])};
        const i32_vec4_t kb0 = {static_cast<int32_t>(k_i8[l16][xk + 0]),
                                static_cast<int32_t>(k_i8[l16][xk + 1]),
                                static_cast<int32_t>(k_i8[l16][xk + 2]),
                                static_cast<int32_t>(k_i8[l16][xk + 3])};
        const i32_vec4_t kb1 = {static_cast<int32_t>(k_i8[16 + l16][xk + 0]),
                                static_cast<int32_t>(k_i8[16 + l16][xk + 1]),
                                static_cast<int32_t>(k_i8[16 + l16][xk + 2]),
                                static_cast<int32_t>(k_i8[16 + l16][xk + 3])};
        s0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(qa, kb0, s0);
        s1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(qa, kb1, s1);
      }
      const float ksc0 = k_sc[l16], ksc1 = k_sc[16 + l16];
      const float vsc0 = v_sc[l16], vsc1 = v_sc[16 + l16];
      uint32_t active_mask = 0u;
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t r_local = kps::keel::gpu_compat::wmma_row_off(lhi, k);
        const float qsc = q_sc[wave][r_local];
        bool v0, v1;
        if (full_interior) {
          v0 = true; v1 = true;
        } else {
          const int32_t te = pos0 + q_base + r_local + 1;
          v0 = (r_local < q_cnt) && (l16 < t_cnt) && (kb + l16 < te);
          v1 = (r_local < q_cnt) && (16 + l16 < t_cnt) && (kb + 16 + l16 < te);
        }
        const float x0 = v0 ? (static_cast<float>(s0[k]) * (qsc * ksc0)) : -INFINITY;
        const float x1 = v1 ? (static_cast<float>(s1[k]) * (qsc * ksc1)) : -INFINITY;
        float tmax = muse_dpp_row16_max(fmaxf(x0, x1));
        const bool row_valid = full_interior ? true : isfinite(tmax);
        const float m_prev = m_cur[k];
        const bool row_sig = row_valid && (!(l_cur[k] > 0.0f) || (tmax >= m_prev - 18.0f));
        if (row_sig) {
          active_mask |= 1u;
          const bool gt = (tmax > m_prev);
          const float m_new = gt ? tmax : m_prev;
          const float p0 = v0 ? muse_exp2f(x0 - m_new) : 0.0f;
          const float p1 = v1 ? muse_exp2f(x1 - m_new) : 0.0f;
          float psum = muse_dpp_row16_sum(p0 + p1);
          const float pt0 = p0 * vsc0, pt1 = p1 * vsc1;
          float pt_max = muse_dpp_row16_max(fmaxf(pt0, pt1));
          m_cur[k] = m_new;
          if (gt && l_cur[k] > 0.0f) {
            const float alpha = muse_exp2f(m_prev - m_new);
            l_cur[k] = l_cur[k] * alpha + psum;
#pragma unroll
            for (int32_t db = 0; db < 8; ++db) o_acc[db][k] *= alpha;
          } else {
            l_cur[k] += psum;
          }
          if (l16 == 0) p_sc[wave][r_local] = pt_max * (1.0f / 255.0f);
          const float inv_pt = (pt_max > 0.0f) ? (255.0f * muse_rcpf(pt_max)) : 0.0f;
          const uint32_t pk0 = muse_dpp_pack4_u8(static_cast<uint32_t>(min(255, max(0, __float2int_rn(pt0 * inv_pt)))));
          const uint32_t pk1 = muse_dpp_pack4_u8(static_cast<uint32_t>(min(255, max(0, __float2int_rn(pt1 * inv_pt)))));
          if (is_pw) {
            p_u8[wave][r_local][pw] = pk0;
            p_u8[wave][r_local][pw + 4] = pk1;
          }
        } else {
          if (l16 == 0) p_sc[wave][r_local] = 0.0f;
          if (is_pw) {
            p_u8[wave][r_local][pw] = 0u;
            p_u8[wave][r_local][pw + 4] = 0u;
          }
        }
      }
      if (__any(active_mask != 0u)) {
        kps::keel::gpu_compat::wait_lds();
        const i32_vec4_t pa0 = {static_cast<int32_t>(p_u8[wave][l16][0]), static_cast<int32_t>(p_u8[wave][l16][1]),
                                static_cast<int32_t>(p_u8[wave][l16][2]), static_cast<int32_t>(p_u8[wave][l16][3])};
        const i32_vec4_t pa1 = {static_cast<int32_t>(p_u8[wave][l16][4]), static_cast<int32_t>(p_u8[wave][l16][5]),
                                static_cast<int32_t>(p_u8[wave][l16][6]), static_cast<int32_t>(p_u8[wave][l16][7])};
#pragma unroll
        for (int32_t db = 0; db < 8; ++db) {
          const int32_t d = db * 16 + l16;
          const i32_vec4_t vb0 = {static_cast<int32_t>(vt_i8[d][0]), static_cast<int32_t>(vt_i8[d][1]),
                                  static_cast<int32_t>(vt_i8[d][2]), static_cast<int32_t>(vt_i8[d][3])};
          const i32_vec4_t vb1 = {static_cast<int32_t>(vt_i8[d][4]), static_cast<int32_t>(vt_i8[d][5]),
                                  static_cast<int32_t>(vt_i8[d][6]), static_cast<int32_t>(vt_i8[d][7])};
          i32_vec8_t dpv = {0, 0, 0, 0, 0, 0, 0, 0};
          dpv = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<false, true, false>(pa0, vb0, dpv);
          dpv = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<false, true, false>(pa1, vb1, dpv);
#pragma unroll
          for (int32_t k = 0; k < 8; ++k) {
            o_acc[db][k] = fmaf(p_sc[wave][kps::keel::gpu_compat::wmma_row_off(lhi, k)], static_cast<float>(dpv[k]), o_acc[db][k]);
          }
        }
      }
    }
    if (bi + 1 < n_kblk) __syncthreads();
  }

  __syncthreads();
  if (!active_wave) return;
  const int32_t d4 = lane << 2;
  for (int32_t r = 0; r < q_cnt; ++r) {
    const int32_t k = kps::keel::gpu_compat::wmma_row_k(r);
    if (lhi == kps::keel::gpu_compat::wmma_row_lhi(r)) {
      const float inv_l = (l_cur[k] > 0.0f) ? muse_rcpf(l_cur[k]) : 0.0f;
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        q_or_o.o_f32[wave][db * 16 + l16] = o_acc[db][k] * inv_l;
      }
    }
    kps::keel::gpu_compat::wait_lds();
    float4 ov = *reinterpret_cast<const float4*>(&q_or_o.o_f32[wave][d4]);
    asm volatile("" ::: "memory");
    tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true,
                                     tq_kv::dev_fwht_kv_salt(salt_layer, kvh));
    const int32_t r_abs = q_base + r;
    const size_t base = static_cast<size_t>(r_abs) * stride + qdim + static_cast<size_t>(qh) * 128u + d4;
    const float4 gv = *reinterpret_cast<const float4*>(qkvg + base);
    const size_t o_off = static_cast<size_t>(r_abs) * qdim + static_cast<size_t>(qh) * 128u + d4;
    const float v0 = ov.x * muse_rcpf(1.0f + muse_exp2f(-gv.x * kMuseLog2e));
    const float v1 = ov.y * muse_rcpf(1.0f + muse_exp2f(-gv.y * kMuseLog2e));
    const float v2 = ov.z * muse_rcpf(1.0f + muse_exp2f(-gv.z * kMuseLog2e));
    const float v3 = ov.w * muse_rcpf(1.0f + muse_exp2f(-gv.w * kMuseLog2e));
    out_f32[o_off + 0] = v0; out_f32[o_off + 1] = v1; out_f32[o_off + 2] = v2; out_f32[o_off + 3] = v3;
    if (out_f16) {
      out_f16[o_off + 0] = dev_f32_to_f16(v0); out_f16[o_off + 1] = dev_f32_to_f16(v1);
      out_f16[o_off + 2] = dev_f32_to_f16(v2); out_f16[o_off + 3] = dev_f32_to_f16(v3);
    }
    if (out_bf16) {
      out_bf16[o_off + 0] = dev_f32_to_bf16_rn(v0); out_bf16[o_off + 1] = dev_f32_to_bf16_rn(v1);
      out_bf16[o_off + 2] = dev_f32_to_bf16_rn(v2); out_bf16[o_off + 3] = dev_f32_to_bf16_rn(v3);
    }
  }
#else
  (void)my_kblks; (void)n_kblk; (void)out_f32; (void)out_f16; (void)out_bf16;
  (void)scale_log2e; (void)te_min; (void)row_bytes; (void)sc_off;
#endif
}

// ---------------------------------------------------------------------------
// Muse Glimmer 1.5 Gated Loop-Sidecar Kernels (4-Site GlimmerLoopCtrls, <= 32 VGPRs)
// ---------------------------------------------------------------------------

// Copy src -> dst_copy (nullable) and/or write scaleless RMSNorm(src, eps) into dst_state[state_idx, m, :].
// Grid: (M, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_loop_copy_rms(
    const float* __restrict__ src,       // [M, D]
    float* __restrict__ dst_copy,        // [M, D] or nullptr
    float* __restrict__ dst_state,       // [S, M, D] or nullptr
    int32_t state_idx,
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (m >= M) return;

  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float* x = src + row_off;
  const int32_t d4 = D >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x);

  float ss = 0.0f;
  if (dst_copy) {
    float4* c4 = reinterpret_cast<float4*>(dst_copy + row_off);
    for (int32_t c = tid; c < d4; c += 256) {
      const float4 v = x4[c];
      c4[c] = v;
      ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
  } else if (dst_state) {
    for (int32_t c = tid; c < d4; c += 256) {
      const float4 v = x4[c];
      ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
  }
  if (!dst_state) return;

  const int32_t lane = tid & 31;
  const int32_t wave = tid >> 5;
  ss = muse_wave_sum(ss);
  __shared__ float sSum[8];
  if (lane == 0) sSum[wave] = ss;
  __syncthreads();
  __shared__ float sInv;
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += sSum[w];
    sInv = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv = sInv;
  float4* st4 = reinterpret_cast<float4*>(
      dst_state + (static_cast<size_t>(state_idx) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                      static_cast<size_t>(D));
  for (int32_t c = tid; c < d4; c += 256) {
    const float4 v = x4[c];
    st4[c] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
  }
}

// Mix S previous-pass RMS-normed states [S, M, D] using query [4, D] -> out_msgs [4, M, D].
// scores[c, s] = dot(query[c], states[s, m]) / sqrt(D), softmax over s in 0..S, weighted sum.
// Grid: (M, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_loop_messages(
    const float* __restrict__ states,    // [S, M, D]
    const float* __restrict__ query,     // [4, D]
    float* __restrict__ out_msgs,        // [4, M, D]
    int32_t M,
    int32_t S,
    int32_t D) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wave = tid >> 5;
  if (m >= M || S <= 0) return;

  const int32_t d4 = D >> 2;
  const float scale = rsqrtf(static_cast<float>(D));
  __shared__ float sRed[4][8];
  __shared__ float sW[4][32];

  const float4* q4_0 = reinterpret_cast<const float4*>(query + 0u * static_cast<size_t>(D));
  const float4* q4_1 = reinterpret_cast<const float4*>(query + 1u * static_cast<size_t>(D));
  const float4* q4_2 = reinterpret_cast<const float4*>(query + 2u * static_cast<size_t>(D));
  const float4* q4_3 = reinterpret_cast<const float4*>(query + 3u * static_cast<size_t>(D));

  for (int32_t s = 0; s < S; ++s) {
    const float4* st4 = reinterpret_cast<const float4*>(
        states + (static_cast<size_t>(s) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                     static_cast<size_t>(D));
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int32_t i = tid; i < d4; i += 256) {
      const float4 sv = st4[i];
      const float4 q0 = q4_0[i];
      const float4 q1 = q4_1[i];
      const float4 q2 = q4_2[i];
      const float4 q3 = q4_3[i];
      d0 = fmaf(sv.x, q0.x, fmaf(sv.y, q0.y, fmaf(sv.z, q0.z, fmaf(sv.w, q0.w, d0))));
      d1 = fmaf(sv.x, q1.x, fmaf(sv.y, q1.y, fmaf(sv.z, q1.z, fmaf(sv.w, q1.w, d1))));
      d2 = fmaf(sv.x, q2.x, fmaf(sv.y, q2.y, fmaf(sv.z, q2.z, fmaf(sv.w, q2.w, d2))));
      d3 = fmaf(sv.x, q3.x, fmaf(sv.y, q3.y, fmaf(sv.z, q3.z, fmaf(sv.w, q3.w, d3))));
    }
    d0 = muse_wave_sum(d0);
    d1 = muse_wave_sum(d1);
    d2 = muse_wave_sum(d2);
    d3 = muse_wave_sum(d3);
    if (lane == 0) {
      sRed[0][wave] = d0;
      sRed[1][wave] = d1;
      sRed[2][wave] = d2;
      sRed[3][wave] = d3;
    }
    __syncthreads();
    if (tid < 4) {
      float tot = 0.0f;
      for (int w = 0; w < 8; ++w) tot += sRed[tid][w];
      sW[tid][s] = tot * scale;
    }
    __syncthreads();
  }

  if (tid < 4) {
    const int32_t c = tid;
    float mx = sW[c][0];
    for (int32_t s = 1; s < S; ++s) mx = fmaxf(mx, sW[c][s]);
    float sum = 0.0f;
    for (int32_t s = 0; s < S; ++s) {
      const float e = expf(sW[c][s] - mx);
      sW[c][s] = e;
      sum += e;
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(S));
    for (int32_t s = 0; s < S; ++s) sW[c][s] *= inv;
  }
  __syncthreads();

  for (int32_t i = tid; i < d4; i += 256) {
    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int32_t s = 0; s < S; ++s) {
      const float4* st4 = reinterpret_cast<const float4*>(
          states + (static_cast<size_t>(s) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                       static_cast<size_t>(D));
      const float4 v = st4[i];
      const float w0 = sW[0][s], w1 = sW[1][s], w2 = sW[2][s], w3 = sW[3][s];
      acc0.x = fmaf(w0, v.x, acc0.x); acc0.y = fmaf(w0, v.y, acc0.y);
      acc0.z = fmaf(w0, v.z, acc0.z); acc0.w = fmaf(w0, v.w, acc0.w);
      acc1.x = fmaf(w1, v.x, acc1.x); acc1.y = fmaf(w1, v.y, acc1.y);
      acc1.z = fmaf(w1, v.z, acc1.z); acc1.w = fmaf(w1, v.w, acc1.w);
      acc2.x = fmaf(w2, v.x, acc2.x); acc2.y = fmaf(w2, v.y, acc2.y);
      acc2.z = fmaf(w2, v.z, acc2.z); acc2.w = fmaf(w2, v.w, acc2.w);
      acc3.x = fmaf(w3, v.x, acc3.x); acc3.y = fmaf(w3, v.y, acc3.y);
      acc3.z = fmaf(w3, v.z, acc3.z); acc3.w = fmaf(w3, v.w, acc3.w);
    }
    reinterpret_cast<float4*>(out_msgs + (0u * static_cast<size_t>(M) + m) * D)[i] = acc0;
    reinterpret_cast<float4*>(out_msgs + (1u * static_cast<size_t>(M) + m) * D)[i] = acc1;
    reinterpret_cast<float4*>(out_msgs + (2u * static_cast<size_t>(M) + m) * D)[i] = acc2;
    reinterpret_cast<float4*>(out_msgs + (3u * static_cast<size_t>(M) + m) * D)[i] = acc3;
  }
}

// Prepare concatenated RMS-normed inputs cat[m, 0..2D) = [rms(x, eps); rms(msg, eps)].
// Grid: (M, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_loop_ctrl_prep(
    const float* __restrict__ x,         // [M, D]
    const float* __restrict__ msg,       // [M, D]
    float* __restrict__ out_cat,         // [M, 2*D]
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wave = tid >> 5;
  if (m >= M) return;

  const int32_t d4 = D >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * D);
  const float4* m4 = reinterpret_cast<const float4*>(msg + static_cast<size_t>(m) * D);
  float ssx = 0.0f, ssm = 0.0f;
  for (int32_t i = tid; i < d4; i += 256) {
    const float4 xv = x4[i];
    const float4 mv = m4[i];
    ssx = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ssx))));
    ssm = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, ssm))));
  }
  ssx = muse_wave_sum(ssx);
  ssm = muse_wave_sum(ssm);
  __shared__ float sX[8], sM[8], sInvX, sInvM;
  if (lane == 0) { sX[wave] = ssx; sM[wave] = ssm; }
  __syncthreads();
  if (tid == 0) {
    float tx = 0.0f, tm = 0.0f;
    for (int w = 0; w < 8; ++w) { tx += sX[w]; tm += sM[w]; }
    sInvX = rsqrtf(tx / static_cast<float>(D) + eps);
    sInvM = rsqrtf(tm / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float ix = sInvX, im = sInvM;
  float4* c0 = reinterpret_cast<float4*>(out_cat + static_cast<size_t>(m) * (2u * D));
  float4* c1 = reinterpret_cast<float4*>(out_cat + static_cast<size_t>(m) * (2u * D) + D);
  for (int32_t i = tid; i < d4; i += 256) {
    const float4 xv = x4[i];
    const float4 mv = m4[i];
    c0[i] = make_float4(xv.x * ix, xv.y * ix, xv.z * ix, xv.w * ix);
    c1[i] = make_float4(mv.x * im, mv.y * im, mv.z * im, mv.w * im);
  }
}

// Bottleneck projection z[m, r] = dot(cat[m, 0..2D), down_w[r, 0..2D)).
// Grid: (R, M, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_muse_loop_ctrl_down(
    const float* __restrict__ cat,       // [M, 2*D]
    const float* __restrict__ down_w,    // [R, 2*D]
    float* __restrict__ out_z,           // [M, R]
    int32_t M,
    int32_t R,
    int32_t two_D) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wave = tid >> 5;
  if (r >= R || m >= M) return;

  const int32_t k4 = two_D >> 2;
  const float4* c4 = reinterpret_cast<const float4*>(cat + static_cast<size_t>(m) * two_D);
  const float4* w4 = reinterpret_cast<const float4*>(down_w + static_cast<size_t>(r) * two_D);
  float acc = 0.0f;
  for (int32_t i = tid; i < k4; i += 128) {
    const float4 cv = c4[i];
    const float4 wv = w4[i];
    acc = fmaf(cv.x, wv.x, fmaf(cv.y, wv.y, fmaf(cv.z, wv.z, fmaf(cv.w, wv.w, acc))));
  }
  acc = muse_wave_sum(acc);
  __shared__ float sRed[4];
  if (lane == 0) sRed[wave] = acc;
  __syncthreads();
  if (tid == 0) {
    out_z[static_cast<size_t>(m) * R + r] = sRed[0] + sRed[1] + sRed[2] + sRed[3];
  }
}

// Apply gain & forget gates:
//   g = tanhf(dot(z[m], gain_w[d])), f = tanhf(dot(z[m], forget_w[d]))
//   out[m, d] = x[m, d] - f * x[m, d] + g * msg[m, d]
// Grid: ((D + 3) / 4, M, 1), Block: 128 (4 waves = 4 output dims per WG).
extern "C" __global__ void __launch_bounds__(128) k_muse_loop_ctrl_apply(
    const float* __restrict__ x,         // [M, D]
    const float* __restrict__ msg,       // [M, D]
    const float* __restrict__ z,         // [M, R]
    const float* __restrict__ gain_w,    // [D, R]
    const float* __restrict__ forget_w,  // [D, R]
    float* __restrict__ out,             // [M, D]
    int32_t M,
    int32_t D,
    int32_t R) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t wave = tid >> 5;
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (d >= D || m >= M) return;

  const float* zm = z + static_cast<size_t>(m) * R;
  const float* gw = gain_w + static_cast<size_t>(d) * R;
  const float* fw = forget_w + static_cast<size_t>(d) * R;
  float g_lin = 0.0f, f_lin = 0.0f;
  for (int32_t r = lane; r < R; r += 32) {
    const float zv = zm[r];
    g_lin = fmaf(zv, gw[r], g_lin);
    f_lin = fmaf(zv, fw[r], f_lin);
  }
  g_lin = muse_wave_sum(g_lin);
  f_lin = muse_wave_sum(f_lin);
  if (lane == 0) {
    const size_t idx = static_cast<size_t>(m) * D + d;
    const float xv = x[idx];
    const float mv = msg[idx];
    const float g = tanhf(g_lin);
    const float f = tanhf(f_lin);
    out[idx] = xv - f * xv + g * mv;
  }
}

// M-tiled bottleneck projection z[M, R] = cat[M, 2D] @ down_w^T[R, 2D] (M >= 4).
// Tiles M by 32 and R by 8 (1 float accumulator/thread, 5.28 KiB LDS, 0 spills),
// loading down_w once per 32 tokens and cutting workgroups 256x vs M=1 GEMV.
// Optional Split-K (kSplitK=true, gridDim.z = k_splits) fills all CUs when M <= 64!
template <bool kSplitK>
__device__ __forceinline__ void muse_loop_ctrl_down_m32_impl(
    const float* __restrict__ cat,       // [M, 2*D]
    const float* __restrict__ down_w,    // [R, 2*D]
    float* __restrict__ out_buf,         // [M, R] (kSplitK=false) or [k_splits, M, R] (kSplitK=true)
    int32_t M,
    int32_t R,
    int32_t two_D) noexcept {
  const int32_t r_base = static_cast<int32_t>(blockIdx.x) * 8;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 32;
  if (r_base >= R || m_base >= M) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t out_mr = tid >> 3;   // 0..31
  const int32_t out_rr = tid & 7;    // 0..7
  const int32_t w_rr = tid >> 5;     // 0..7
  const int32_t w_kk = tid & 31;     // 0..31
  const int32_t c_mr = tid >> 3;     // 0..31
  const int32_t c_k4 = tid & 7;      // 0..7 (x4 floats = 32)

  __shared__ float sCat[32][33];
  __shared__ float sW[8][33];

  const int32_t c_gm = m_base + c_mr;
  const int32_t w_gr = r_base + w_rr;
  const bool c_valid_m = (c_gm < M);
  const bool w_valid_r = (w_gr < R);
  const float* cat_row = c_valid_m ? (cat + static_cast<size_t>(c_gm) * static_cast<size_t>(two_D)) : nullptr;
  const float* w_row = w_valid_r ? (down_w + static_cast<size_t>(w_gr) * static_cast<size_t>(two_D)) : nullptr;

  int32_t k_beg = 0;
  int32_t k_end = two_D;
  if constexpr (kSplitK) {
    const int32_t k_splits = static_cast<int32_t>(gridDim.z);
    const int32_t k_sid = static_cast<int32_t>(blockIdx.z);
    const int32_t n_k32 = (two_D + 31) >> 5;
    const int32_t chunk_k32 = (n_k32 + k_splits - 1) / k_splits;
    k_beg = min(two_D, (k_sid * chunk_k32) << 5);
    k_end = min(two_D, ((k_sid + 1) * chunk_k32) << 5);
  }

  float acc = 0.0f;
  for (int32_t k0 = k_beg; k0 < k_end; k0 += 32) {
    const int32_t kc = k0 + (c_k4 << 2);
    if (c_valid_m && (kc + 3 < k_end)) {
      const float4 v = *reinterpret_cast<const float4*>(cat_row + kc);
      sCat[c_mr][(c_k4 << 2) + 0] = v.x;
      sCat[c_mr][(c_k4 << 2) + 1] = v.y;
      sCat[c_mr][(c_k4 << 2) + 2] = v.z;
      sCat[c_mr][(c_k4 << 2) + 3] = v.w;
    } else {
      for (int32_t j = 0; j < 4; ++j) {
        sCat[c_mr][(c_k4 << 2) + j] = (c_valid_m && (kc + j < k_end)) ? cat_row[kc + j] : 0.0f;
      }
    }
    const int32_t kw = k0 + w_kk;
    sW[w_rr][w_kk] = (w_valid_r && (kw < k_end)) ? w_row[kw] : 0.0f;
    __syncthreads();

#pragma unroll 4
    for (int32_t k = 0; k < 32; ++k) {
      acc = fmaf(sCat[out_mr][k], sW[out_rr][k], acc);
    }
    __syncthreads();
  }

  const int32_t gm = m_base + out_mr;
  const int32_t gr = r_base + out_rr;
  if (gm < M && gr < R) {
    const size_t base_off = kSplitK
        ? (static_cast<size_t>(blockIdx.z) * static_cast<size_t>(M) * static_cast<size_t>(R))
        : size_t{0};
    out_buf[base_off + static_cast<size_t>(gm) * static_cast<size_t>(R) + static_cast<size_t>(gr)] = acc;
  }
}

// Grid: ((R + 7) / 8, (M + 31) / 32, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_loop_ctrl_down_m32(
    const float* __restrict__ cat,       // [M, 2*D]
    const float* __restrict__ down_w,    // [R, 2*D]
    float* __restrict__ out_z,           // [M, R]
    int32_t M,
    int32_t R,
    int32_t two_D) {
  muse_loop_ctrl_down_m32_impl<false>(cat, down_w, out_z, M, R, two_D);
}

// Grid: ((R + 7) / 8, (M + 31) / 32, k_splits), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_loop_ctrl_down_m32_splitk(
    const float* __restrict__ cat,       // [M, 2*D]
    const float* __restrict__ down_w,    // [R, 2*D]
    float* __restrict__ partials,        // [k_splits, M, R]
    int32_t M,
    int32_t R,
    int32_t two_D) {
  muse_loop_ctrl_down_m32_impl<true>(cat, down_w, partials, M, R, two_D);
}

// Deterministic Split-K partial reduction for k_muse_loop_ctrl_down_m32_splitk.
// Grid: ((M * R + 255) / 256, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_loop_ctrl_down_reduce(
    const float* __restrict__ partials,  // [k_splits, M, R]
    float* __restrict__ out_z,           // [M, R]
    int32_t M,
    int32_t R,
    int32_t k_splits) {
  const int32_t total = M * R;
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (idx >= total) return;
  float sum = 0.0f;
  for (int32_t s = 0; s < k_splits; ++s) {
    sum += partials[static_cast<size_t>(s) * static_cast<size_t>(total) + static_cast<size_t>(idx)];
  }
  out_z[idx] = sum;
}

// Fused single-pass RMS-norm + bottleneck projection (M >= 4, 1 <= R <= 64, (D & 3) == 0):
//   z[m, r] = inv_x[m] * dot(x[m], W[r, 0..D)) + inv_m[m] * dot(msg[m], W[r, D..2D))
// Eliminates the [M, 2*D] FP32 loop_cat DRAM buffer and computes all R <= 64 outputs in one WG
// per 32-row tile (10x less DRAM traffic vs prep + R/8 down_m32 on 109 MiB loop_cat).
// Tiles: M=32, R=64, K=32, 2x4 outputs/thread, 12.6 KiB LDS (zero spills).
// Optional Split-K (kSplitK=true, gridDim.z = k_splits) splits D across CUs when M <= 512.
template <bool kSplitK>
__device__ __forceinline__ void muse_loop_ctrl_prep_down_m32_r64_impl(
    const float* __restrict__ x,         // [M, D]
    const float* __restrict__ msg,       // [M, D]
    const float* __restrict__ down_w,    // [R, 2*D]
    float* __restrict__ out_buf,         // [M, R] (!kSplitK) or [2, k_splits, M, R] (kSplitK)
    float* __restrict__ ss_part,         // nullptr (!kSplitK) or [2, k_splits, M] (kSplitK)
    int32_t M,
    int32_t R,
    int32_t D,
    float eps) noexcept {
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 32;
  if (m_base >= M || R <= 0 || R > 64 || D <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t c_mr = tid >> 3;       // 0..31 (row inside 32-row tile)
  const int32_t c_k4 = tid & 7;        // 0..7  (x4 floats = 32)
  const int32_t out_mr0 = tid >> 4;    // 0..15 (rows out_mr0, out_mr0 + 16)
  const int32_t out_rc0 = tid & 15;    // 0..15 (cols out_rc0 + 0, 16, 32, 48)
  const int32_t c_gm = m_base + c_mr;
  const bool c_valid_m = (c_gm < M);
  const int32_t two_D = D << 1;
  const int32_t k_off = c_k4 << 2;

  __shared__ float sX[32][33];
  __shared__ float sW[64][33];
  __shared__ float sSSx[32];
  __shared__ float sSSm[32];

  int32_t d_beg = 0;
  int32_t d_end = D;
  if constexpr (kSplitK) {
    const int32_t k_splits = static_cast<int32_t>(gridDim.z);
    const int32_t k_sid = static_cast<int32_t>(blockIdx.z);
    const int32_t n_d32 = (D + 31) >> 5;
    const int32_t chunk_d32 = (n_d32 + k_splits - 1) / k_splits;
    d_beg = min(D, (k_sid * chunk_d32) << 5);
    d_end = min(D, ((k_sid + 1) * chunk_d32) << 5);
  }

  auto load_w_row = [&](const float* w_row, int32_t s_r, int32_t kc) {
    if (w_row != nullptr && (kc + 3 < d_end)) {
      const float4 wv = *reinterpret_cast<const float4*>(w_row + kc);
      sW[s_r][k_off + 0] = wv.x;
      sW[s_r][k_off + 1] = wv.y;
      sW[s_r][k_off + 2] = wv.z;
      sW[s_r][k_off + 3] = wv.w;
    } else {
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        sW[s_r][k_off + j] = (w_row != nullptr && (kc + j < d_end)) ? w_row[kc + j] : 0.0f;
      }
    }
  };

#if defined(__CUDACC__)
  // Rows and weights of the next 32 columns are asked for before these are multiplied; with one thing after the other a
  // group of its own on a processor did little but wait. Same sums in the same order.
  __shared__ float sX2[32][33];
  __shared__ float sW2[64][33];
  auto run_half_ahead = [&](const float* src, int32_t w_d_off, float (&acc)[2][4], float& row_ss) {
    row_ss = 0.0f;
    const float4 none = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float* src_row = src + static_cast<size_t>(c_valid_m ? c_gm : m_base) * static_cast<size_t>(D) + k_off;
    const float* w_row = down_w + static_cast<size_t>(c_mr) * static_cast<size_t>(two_D) + w_d_off + k_off;
    const float* w_row1 = w_row + 32 * static_cast<size_t>(two_D);
    float4 nx = none, nw0 = none, nw1 = none;
    const auto fetch = [&](int32_t d0) __attribute__((always_inline)) {
      if (d0 >= d_end) return;
      nx = c_valid_m ? *reinterpret_cast<const float4*>(src_row + d0) : none;
      nw0 = (c_mr < R) ? *reinterpret_cast<const float4*>(w_row + d0) : none;
      nw1 = (c_mr + 32 < R) ? *reinterpret_cast<const float4*>(w_row1 + d0) : none;
    };
    const auto put = [&](float* to, const float4& v) __attribute__((always_inline)) {
      to[0] = v.x; to[1] = v.y; to[2] = v.z; to[3] = v.w;
    };
    const bool both = M - m_base > 16;
    const auto tile = [&](float (*bx)[33], float (*bw)[33], int32_t d0) __attribute__((always_inline)) {
      put(&bx[c_mr][k_off], nx);
      put(&bw[c_mr][k_off], nw0);
      put(&bw[c_mr + 32][k_off], nw1);
      float sx = fmaf(nx.x, nx.x, fmaf(nx.y, nx.y, fmaf(nx.z, nx.z, nx.w * nx.w)));
      sx += __shfl_xor_sync(0xFFFFFFFFu, sx, 4, 8);
      sx += __shfl_xor_sync(0xFFFFFFFFu, sx, 2, 8);
      sx += __shfl_xor_sync(0xFFFFFFFFu, sx, 1, 8);
      if (c_k4 == 0 && c_valid_m) row_ss += sx;
      __syncthreads();  // these columns are in, and nobody still reads the pair of buffers the next ones go to
      fetch(d0 + 32);
#pragma unroll 4
      for (int32_t k = 0; k < 32; ++k) {
        const float x0 = bx[out_mr0][k];
        const float x1 = both ? bx[out_mr0 + 16][k] : 0.0f;
#pragma unroll
        for (int32_t c = 0; c < 4; ++c) {
          const float wv = bw[out_rc0 + (c << 4)][k];
          acc[0][c] = fmaf(x0, wv, acc[0][c]);
          if (both) acc[1][c] = fmaf(x1, wv, acc[1][c]);
        }
      }
    };
    fetch(d_beg);
    for (int32_t d0 = d_beg; d0 < d_end; d0 += 64) {
      tile(sX, sW, d0);
      if (d0 + 32 < d_end) tile(sX2, sW2, d0 + 32);
    }
    __syncthreads();
  };
#endif

  auto run_half = [&](const float* src, int32_t w_d_off, float (&acc)[2][4], float& row_ss) {
    row_ss = 0.0f;
    const float* src_row =
        c_valid_m ? (src + static_cast<size_t>(c_gm) * static_cast<size_t>(D)) : nullptr;
    const float* w0_row =
        (c_mr < R) ? (down_w + static_cast<size_t>(c_mr) * static_cast<size_t>(two_D) + w_d_off) : nullptr;
    const float* w1_row =
        (c_mr + 32 < R) ? (down_w + static_cast<size_t>(c_mr + 32) * static_cast<size_t>(two_D) + w_d_off) : nullptr;
    for (int32_t d0 = d_beg; d0 < d_end; d0 += 32) {
      const int32_t kc = d0 + k_off;
      float sx = 0.0f;
      if (c_valid_m && (kc + 3 < d_end)) {
        const float4 xv = *reinterpret_cast<const float4*>(src_row + kc);
        sX[c_mr][k_off + 0] = xv.x;
        sX[c_mr][k_off + 1] = xv.y;
        sX[c_mr][k_off + 2] = xv.z;
        sX[c_mr][k_off + 3] = xv.w;
        sx = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
      } else {
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          const float vv = (c_valid_m && (kc + j < d_end)) ? src_row[kc + j] : 0.0f;
          sX[c_mr][k_off + j] = vv;
          sx = fmaf(vv, vv, sx);
        }
      }
#if defined(__CUDACC__)
      sx += __shfl_xor_sync(0xFFFFFFFFu, sx, 4, 8);
      sx += __shfl_xor_sync(0xFFFFFFFFu, sx, 2, 8);
      sx += __shfl_xor_sync(0xFFFFFFFFu, sx, 1, 8);
#else
      sx += __shfl_xor(sx, 4, 8);
      sx += __shfl_xor(sx, 2, 8);
      sx += __shfl_xor(sx, 1, 8);
#endif
      if (c_k4 == 0 && c_valid_m) row_ss += sx;
      load_w_row(w0_row, c_mr, kc);
      load_w_row(w1_row, c_mr + 32, kc);
      __syncthreads();

#pragma unroll 4
      for (int32_t k = 0; k < 32; ++k) {
        const float x0 = sX[out_mr0][k];
        const float x1 = sX[out_mr0 + 16][k];
#pragma unroll
        for (int32_t c = 0; c < 4; ++c) {
          const float wv = sW[out_rc0 + (c << 4)][k];
          acc[0][c] = fmaf(x0, wv, acc[0][c]);
          acc[1][c] = fmaf(x1, wv, acc[1][c]);
        }
      }
      __syncthreads();
    }
  };

  float acc_x[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
  float acc_m[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
  float row_ssx = 0.0f;
  float row_ssm = 0.0f;
#if defined(__CUDACC__)
  if ((D & 31) == 0) {
    run_half_ahead(x, 0, acc_x, row_ssx);
    run_half_ahead(msg, D, acc_m, row_ssm);
  } else
#endif
  {
    run_half(x, 0, acc_x, row_ssx);
    run_half(msg, D, acc_m, row_ssm);
  }

  if constexpr (kSplitK) {
    const size_t k_splits = static_cast<size_t>(gridDim.z);
    const size_t k_sid = static_cast<size_t>(blockIdx.z);
    const size_t plane = k_splits * static_cast<size_t>(M) * static_cast<size_t>(R);
    const size_t base = k_sid * static_cast<size_t>(M) * static_cast<size_t>(R);
    if (c_k4 == 0 && c_valid_m) {
      const size_t ss_plane = k_splits * static_cast<size_t>(M);
      const size_t ss_idx = k_sid * static_cast<size_t>(M) + static_cast<size_t>(c_gm);
      ss_part[ss_idx] = row_ssx;
      ss_part[ss_plane + ss_idx] = row_ssm;
    }
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
      const int32_t gm = m_base + out_mr0 + (j << 4);
      if (gm < M) {
        const size_t roff = base + static_cast<size_t>(gm) * static_cast<size_t>(R);
#pragma unroll
        for (int32_t c = 0; c < 4; ++c) {
          const int32_t gr = out_rc0 + (c << 4);
          if (gr < R) {
            out_buf[roff + static_cast<size_t>(gr)] = acc_x[j][c];
            out_buf[plane + roff + static_cast<size_t>(gr)] = acc_m[j][c];
          }
        }
      }
    }
  } else {
    if (c_k4 == 0 && c_valid_m) {
      sSSx[c_mr] = row_ssx;
      sSSm[c_mr] = row_ssm;
    }
    __syncthreads();
    const float inv_d = 1.0f / static_cast<float>(D);
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
      const int32_t lr = out_mr0 + (j << 4);
      const int32_t gm = m_base + lr;
      if (gm < M) {
        const float ix = rsqrtf(sSSx[lr] * inv_d + eps);
        const float im = rsqrtf(sSSm[lr] * inv_d + eps);
        const size_t roff = static_cast<size_t>(gm) * static_cast<size_t>(R);
#pragma unroll
        for (int32_t c = 0; c < 4; ++c) {
          const int32_t gr = out_rc0 + (c << 4);
          if (gr < R) {
            out_buf[roff + static_cast<size_t>(gr)] = acc_x[j][c] * ix + acc_m[j][c] * im;
          }
        }
      }
    }
  }
}

// Grid: (1, (M + 31) / 32, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_loop_ctrl_prep_down_m32_r64(
    const float* __restrict__ x,         // [M, D]
    const float* __restrict__ msg,       // [M, D]
    const float* __restrict__ down_w,    // [R, 2*D]
    float* __restrict__ out_z,           // [M, R]
    int32_t M,
    int32_t R,
    int32_t D,
    float eps) {
  muse_loop_ctrl_prep_down_m32_r64_impl<false>(x, msg, down_w, out_z, nullptr, M, R, D, eps);
}

// Grid: (1, (M + 31) / 32, k_splits), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_loop_ctrl_prep_down_m32_r64_splitk(
    const float* __restrict__ x,         // [M, D]
    const float* __restrict__ msg,       // [M, D]
    const float* __restrict__ down_w,    // [R, 2*D]
    float* __restrict__ partials,        // [2, k_splits, M, R]
    float* __restrict__ ss_part,         // [2, k_splits, M]
    int32_t M,
    int32_t R,
    int32_t D,
    float eps) {
  muse_loop_ctrl_prep_down_m32_r64_impl<true>(x, msg, down_w, partials, ss_part, M, R, D, eps);
}

// Deterministic Split-K reducer for k_muse_loop_ctrl_prep_down_m32_r64_splitk.
// Grid: (M, 1, 1), Block: 64.
extern "C" __global__ void __launch_bounds__(64) k_muse_loop_ctrl_prep_down_r64_reduce(
    const float* __restrict__ partials,  // [2, k_splits, M, R]
    const float* __restrict__ ss_part,   // [2, k_splits, M]
    float* __restrict__ out_z,           // [M, R]
    int32_t M,
    int32_t R,
    int32_t D,
    int32_t k_splits,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t r = static_cast<int32_t>(threadIdx.x);
  if (m >= M || R <= 0 || R > 64 || D <= 0) return;

  __shared__ float sInvX, sInvM;
  if (r == 0) {
    const size_t ss_plane = static_cast<size_t>(k_splits) * static_cast<size_t>(M);
    float ssx = 0.0f, ssm = 0.0f;
    for (int32_t s = 0; s < k_splits; ++s) {
      const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(M) + static_cast<size_t>(m);
      ssx += ss_part[idx];
      ssm += ss_part[ss_plane + idx];
    }
    const float inv_d = 1.0f / static_cast<float>(D);
    sInvX = rsqrtf(ssx * inv_d + eps);
    sInvM = rsqrtf(ssm * inv_d + eps);
  }
  __syncthreads();

  if (r < R) {
    const size_t stride = static_cast<size_t>(M) * static_cast<size_t>(R);
    const size_t plane = static_cast<size_t>(k_splits) * stride;
    const size_t base = static_cast<size_t>(m) * static_cast<size_t>(R) + static_cast<size_t>(r);
    float sx = 0.0f, sm = 0.0f;
    for (int32_t s = 0; s < k_splits; ++s) {
      const size_t off = static_cast<size_t>(s) * stride + base;
      sx += partials[off];
      sm += partials[plane + off];
    }
    out_z[base] = sx * sInvX + sm * sInvM;
  }
}

// M-tiled gain & forget gate apply (M >= 8):
//   g = tanhf(dot(z[m], gain_w[d])), f = tanhf(dot(z[m], forget_w[d]))
//   out[m, d] = x[m, d] - f * x[m, d] + g * msg[m, d]
// Tiles M by 32 and D by 32 (R_CHUNK=32, 12.67 KiB LDS, 8 float accs/thread, 100% active lanes),
// cutting workgroups 256x and global weight reads 32x vs M=1 GEMV.
// Grid: ((D + 31) / 32, (M + 31) / 32, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_loop_ctrl_apply_m32(
    const float* __restrict__ x,         // [M, D]
    const float* __restrict__ msg,       // [M, D]
    const float* __restrict__ z,         // [M, R]
    const float* __restrict__ gain_w,    // [D, R]
    const float* __restrict__ forget_w,  // [D, R]
    float* __restrict__ out,             // [M, D]
    int32_t M,
    int32_t D,
    int32_t R) {
  const int32_t d_base = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 32;
  if (d_base >= D || m_base >= M) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t mr0 = tid >> 5;   // 0..7 (each thread computes 4 rows: mr0 + 0, 8, 16, 24)
  const int32_t dc = tid & 31;    // 0..31 (coalesced D output column)
  const int32_t gd = d_base + dc;

  __shared__ float sZ[32][33];
  __shared__ float sG[32][33];
  __shared__ float sF[32][33];

  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

  for (int32_t r0 = 0; r0 < R; r0 += 32) {
    const int32_t rc = r0 + dc;
    const bool r_ok = (rc < R);
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const int32_t loc = mr0 + j * 8;
      const int32_t gm = m_base + loc;
      const int32_t d_ld = d_base + loc;
      sZ[loc][dc] = (gm < M && r_ok) ? z[static_cast<size_t>(gm) * static_cast<size_t>(R) + rc] : 0.0f;
      sG[loc][dc] = (d_ld < D && r_ok) ? gain_w[static_cast<size_t>(d_ld) * static_cast<size_t>(R) + rc] : 0.0f;
      sF[loc][dc] = (d_ld < D && r_ok) ? forget_w[static_cast<size_t>(d_ld) * static_cast<size_t>(R) + rc] : 0.0f;
    }
    __syncthreads();

    const int32_t r_lim = min(32, R - r0);
    for (int32_t r = 0; r < r_lim; ++r) {
      const float gw = sG[dc][r];
      const float fw = sF[dc][r];
      const float z0 = sZ[mr0 + 0][r];
      const float z1 = sZ[mr0 + 8][r];
      const float z2 = sZ[mr0 + 16][r];
      const float z3 = sZ[mr0 + 24][r];
      g0 = fmaf(z0, gw, g0); f0 = fmaf(z0, fw, f0);
      g1 = fmaf(z1, gw, g1); f1 = fmaf(z1, fw, f1);
      g2 = fmaf(z2, gw, g2); f2 = fmaf(z2, fw, f2);
      g3 = fmaf(z3, gw, g3); f3 = fmaf(z3, fw, f3);
    }
    __syncthreads();
  }

  if (gd < D) {
    const float gv[4] = {g0, g1, g2, g3};
    const float fv[4] = {f0, f1, f2, f3};
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const int32_t gm = m_base + mr0 + j * 8;
      if (gm < M) {
        const size_t idx = static_cast<size_t>(gm) * static_cast<size_t>(D) + static_cast<size_t>(gd);
        const float xv = x[idx];
        const float mv = msg[idx];
        const float g = tanhf(gv[j]);
        const float f = tanhf(fv[j]);
        out[idx] = xv - f * xv + g * mv;
      }
    }
  }
}

// Compute per-row scale-invariant angular delta between cur_states[0, m, :] and prev_states[0, m, :]:
//   out_deltas[m] = ||cur - prev||_2 / (||cur||_2 + 1e-6f)
// Bounded in [0, 2] for RMS-normalized states (sqrt(2 * (1 - cos(cur, prev)))).
// Grid: (M, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_loop_rel_delta(
    const float* __restrict__ cur_states,   // [S, M, D] (reads state_idx=0)
    const float* __restrict__ prev_states,  // [S, M, D] (reads state_idx=0)
    float* __restrict__ out_deltas,         // [M]
    int32_t M,
    int32_t D) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (m >= M) return;

  const int32_t d4 = D >> 2;
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float4* c4 = reinterpret_cast<const float4*>(cur_states + row_off);
  const float4* p4 = reinterpret_cast<const float4*>(prev_states + row_off);

  float diff_sq = 0.0f;
  float cur_sq = 0.0f;
  for (int32_t i = tid; i < d4; i += 256) {
    const float4 cv = c4[i];
    const float4 pv = p4[i];
    const float dx = cv.x - pv.x;
    const float dy = cv.y - pv.y;
    const float dz = cv.z - pv.z;
    const float dw = cv.w - pv.w;
    diff_sq = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, fmaf(dw, dw, diff_sq))));
    cur_sq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, cur_sq))));
  }
  diff_sq = muse_wave_sum(diff_sq);
  cur_sq = muse_wave_sum(cur_sq);
  const int32_t lane = tid & 31;
  const int32_t wave = tid >> 5;
  __shared__ float sDiff[8];
  __shared__ float sCur[8];
  if (lane == 0) {
    sDiff[wave] = diff_sq;
    sCur[wave] = cur_sq;
  }
  __syncthreads();
  if (tid == 0) {
    float td = 0.0f, tc = 0.0f;
    for (int w = 0; w < 8; ++w) {
      td += sDiff[w];
      tc += sCur[w];
    }
    out_deltas[m] = sqrtf(td) / (sqrtf(tc) + 1e-6f);
  }
}

// Copy M K/V rows (row_bytes each) from source pass cache to destination pass cache.
// Works identically for TQ4 and FP16 KV caches (raw byte copy with uint4 fast path).
// Grid: (M, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_muse_loop_copy_kv_rows(
    const uint8_t* __restrict__ src_k_single,
    const uint8_t* __restrict__ src_v_single,
    uint8_t* __restrict__ dst_k_single,
    uint8_t* __restrict__ dst_v_single,
    const uint64_t* __restrict__ src_k_ptrs,  // nullable [M]
    const uint64_t* __restrict__ src_v_ptrs,  // nullable [M]
    const uint64_t* __restrict__ dst_k_ptrs,  // nullable [M]
    const uint64_t* __restrict__ dst_v_ptrs,  // nullable [M]
    const int32_t* __restrict__ dev_kv_pos,   // nullable [M]
    const int32_t* __restrict__ dev_base_pos, // nullable
    int32_t pos0,
    int32_t M,
    int32_t row_bytes,
    int32_t swa_ring_cap) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (m >= M || row_bytes <= 0) return;

  const int32_t base_p = dev_base_pos ? (*dev_base_pos) : pos0;
  const int32_t kv_pos = dev_kv_pos ? dev_kv_pos[m] : (base_p + m);
  const int32_t wpos = (swa_ring_cap > 0) ? (kv_pos % swa_ring_cap) : kv_pos;
  const size_t off = static_cast<size_t>(wpos) * static_cast<size_t>(row_bytes);

  const uint8_t* sk = (src_k_ptrs ? reinterpret_cast<const uint8_t*>(src_k_ptrs[m]) : src_k_single) + off;
  const uint8_t* sv = (src_v_ptrs ? reinterpret_cast<const uint8_t*>(src_v_ptrs[m]) : src_v_single) + off;
  uint8_t* dk = (dst_k_ptrs ? reinterpret_cast<uint8_t*>(dst_k_ptrs[m]) : dst_k_single) + off;
  uint8_t* dv = (dst_v_ptrs ? reinterpret_cast<uint8_t*>(dst_v_ptrs[m]) : dst_v_single) + off;

  const bool aligned16 =
      (((reinterpret_cast<uintptr_t>(sk) | reinterpret_cast<uintptr_t>(sv) |
         reinterpret_cast<uintptr_t>(dk) | reinterpret_cast<uintptr_t>(dv) |
         static_cast<uintptr_t>(row_bytes)) & 15u) == 0u);
  if (aligned16) {
    const int32_t n16 = row_bytes >> 4;
    const uint4* sk4 = reinterpret_cast<const uint4*>(sk);
    const uint4* sv4 = reinterpret_cast<const uint4*>(sv);
    uint4* dk4 = reinterpret_cast<uint4*>(dk);
    uint4* dv4 = reinterpret_cast<uint4*>(dv);
    for (int32_t i = tid; i < n16; i += 128) {
      dk4[i] = sk4[i];
      dv4[i] = sv4[i];
    }
  } else {
    for (int32_t i = tid; i < row_bytes; i += 128) {
      dk[i] = sk[i];
      dv[i] = sv[i];
    }
  }
}

// Per-token selective loop compaction: gather M_act rows [idx[i]] from src -> contiguous dst [M_act, D].
// Grid: (M_act, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_loop_gather_rows_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int32_t* __restrict__ idx,
    int32_t M_act,
    int32_t D) {
  const int32_t i = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (i >= M_act || D <= 0) return;
  const int32_t src_row = idx[i];
  const float* s = src + static_cast<size_t>(src_row) * static_cast<size_t>(D);
  float* d = dst + static_cast<size_t>(i) * static_cast<size_t>(D);
  if ((D & 3) == 0) {
    const int32_t d4 = D >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(s);
    float4* d4p = reinterpret_cast<float4*>(d);
    for (int32_t c = tid; c < d4; c += 256) d4p[c] = s4[c];
  } else {
    for (int32_t c = tid; c < D; c += 256) d[c] = s[c];
  }
}

// Per-token selective loop compaction: scatter M_act rows from contiguous src [M_act, D] -> dst[idx[i] * dst_stride].
// Supports both FP32 (h_saved / taps) and optional FP16 (DFlash-2 / PP taps) in one dispatch.
// Grid: (M_act, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_muse_loop_scatter_rows(
    const float* __restrict__ src,
    float* __restrict__ dst_f32,
    uint16_t* __restrict__ dst_f16,
    const int32_t* __restrict__ idx,
    int32_t M_act,
    int32_t D,
    int32_t dst_stride) {
  const int32_t i = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (i >= M_act || D <= 0) return;
  const int32_t dst_row = idx[i];
  const float* s = src + static_cast<size_t>(i) * static_cast<size_t>(D);
  const size_t dst_off = static_cast<size_t>(dst_row) * static_cast<size_t>(dst_stride);
  if (dst_f32 && !dst_f16 && ((D & 3) == 0) && ((dst_stride & 3) == 0)) {
    const int32_t d4 = D >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(s);
    float4* d4p = reinterpret_cast<float4*>(dst_f32 + dst_off);
    for (int32_t c = tid; c < d4; c += 256) d4p[c] = s4[c];
    return;
  }
  float* df = dst_f32 ? (dst_f32 + dst_off) : nullptr;
  uint16_t* dh = dst_f16 ? (dst_f16 + dst_off) : nullptr;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = s[c];
    if (df) df[c] = v;
    if (dh) dh[c] = dev_f32_to_f16(v);
  }
}

// Device-local VRAM staging copy & zero kernels (0 spills, vectorized uint4 fast path).
extern "C" __global__ void __launch_bounds__(256) k_muse_memcpy_bytes(
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src,
    uint64_t n_bytes) {
  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ull;
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u;
  if (aligned16) {
    const uint64_t n16 = n_bytes >> 4u;
    uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
    const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
    for (uint64_t i = tid; i < n16; i += stride) d4[i] = s4[i];
    const uint64_t tail_base = n16 << 4u;
    for (uint64_t i = tail_base + tid; i < n_bytes; i += stride) dst[i] = src[i];
  } else {
    for (uint64_t i = tid; i < n_bytes; i += stride) dst[i] = src[i];
  }
}

extern "C" __global__ void __launch_bounds__(256) k_muse_memset_zero(
    uint8_t* __restrict__ dst,
    uint64_t n_bytes) {
  const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ull;
  if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
    const uint64_t n16 = n_bytes >> 4u;
    uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (uint64_t i = tid; i < n16; i += stride) d4[i] = z4;
    const uint64_t tail_base = n16 << 4u;
    for (uint64_t i = tail_base + tid; i < n_bytes; i += stride) dst[i] = 0u;
  } else {
    for (uint64_t i = tid; i < n_bytes; i += stride) dst[i] = 0u;
  }
}

#endif  // __HIP_PLATFORM_AMD__ || __HIPCC__ || __CUDACC__

}  // namespace kps::keel::muse_kernels
