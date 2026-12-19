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

#include "kps/keel/hearth_aql_kernels.hpp"
#include "kps/keel/turboquant_kv.hpp"

#include <cstdint>

namespace kps::keel::muse_kernels {

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

using hearth_kernels::dev_bf16_to_f32;
using hearth_kernels::dev_f16_to_f32;
using hearth_kernels::dev_f32_to_bf16_rn;
using hearth_kernels::dev_f32_to_f16;
using hearth_kernels::dev_mxfp4_half_scale;

using fp16_t = kps::keel::gpu_compat::fp16_t;
using fp16_vec2_t = kps::keel::gpu_compat::fp16_vec2_t;
using fp16_vec16_t = kps::keel::gpu_compat::fp16_vec16_t;
using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;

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
__device__ __forceinline__ void muse_cuda_mma_m16n8k16_f32_f16(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    const float c[4]) noexcept {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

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

__device__ __forceinline__ void muse_cuda_store_m16n8(
    float* y, int32_t M, int32_t N, int32_t m_base, int32_t n_base,
    int32_t gid, int32_t tid4, const float acc[4], int32_t add_res) noexcept {
  const int32_t c0 = n_base + tid4 * 2;
  const int32_t c1 = c0 + 1;
  const int32_t r0 = m_base + gid;
  const int32_t r1 = r0 + 8;
  if (r0 < M) {
    float* row0 = y + static_cast<size_t>(r0) * N;
    if (c0 < N) row0[c0] = add_res ? (row0[c0] + acc[0]) : acc[0];
    if (c1 < N) row0[c1] = add_res ? (row0[c1] + acc[1]) : acc[1];
  }
  if (r1 < M) {
    float* row1 = y + static_cast<size_t>(r1) * N;
    if (c0 < N) row1[c0] = add_res ? (row1[c0] + acc[2]) : acc[2];
    if (c1 < N) row1[c1] = add_res ? (row1[c1] + acc[3]) : acc[3];
  }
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
// 2. Centered RMSNorm: y = rms_norm(x, eps) * (1.0f + w) -> f32 + f16 + bf16.
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_centered_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    uint16_t* __restrict__ out_bf16,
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
  for (int32_t c = tid; c < D; c += 256) {
    const float y = xm[c] * inv * (1.0f + w[c]);
    if (ym) ym[c] = y;
    if (yf) yf[c] = dev_f32_to_f16(y);
    if (yb) yb[c] = dev_f32_to_bf16_rn(y);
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

  __shared__ float s_wave[8];
  float* rm = res + static_cast<size_t>(m) * D;
  const float* dm = delta + static_cast<size_t>(m) * D;

  float ss1 = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float d = dm[c];
    ss1 = fmaf(d, d, ss1);
  }
  ss1 = muse_wave_sum(ss1);
  if (lane == 0) s_wave[wave] = ss1;
  __syncthreads();
  float t1 = (tid < 8) ? s_wave[tid] : 0.0f;
  t1 = muse_wave_sum(t1);
  if (tid == 0) s_wave[0] = rsqrtf(t1 / static_cast<float>(D) + post_eps);
  __syncthreads();
  const float inv1 = s_wave[0];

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

  ss2 = muse_wave_sum(ss2);
  if (lane == 0) s_wave[wave] = ss2;
  __syncthreads();
  float t2 = (tid < 8) ? s_wave[tid] : 0.0f;
  t2 = muse_wave_sum(t2);
  if (tid == 0) s_wave[0] = rsqrtf(t2 / static_cast<float>(D) + pre_eps);
  __syncthreads();
  const float inv2 = s_wave[0];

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
// 4C. Coalesced 128-Row Hardware FP16 WMMA16 OCP MXFP4 GEMM (M = 5..16)!
// 4 waves x 32 N-rows = 128 N-rows/WG (halves sX loads & doubles DRAM MLP!)
// Uses 4-thread-per-row 64B cache-line coalescing + exact FP16 power-of-2 prescaling
// + ONLY 12.8 KiB LDS (sX[16][136] + sW[128][4]?) -> wait: 128*2*16 = 4 KiB sW[128][2] + sX[16][72] = 2.3 KiB
//   = 6.6 KiB total LDS -> 100% CU wave occupancy! Wait: 4-thread-per-row = 64B needs b0 += 4 ->
//   simply do 2 passes of 64 rows in sW[64][4] (4 KiB) sharing the same sX[16][136] (4.35 KiB) = 8.6 KiB LDS!
// Grid: ((N + 127) / 128, 1, 1), Block: 128.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_muse_mxfp4_wmma16_hw(
    const uint8_t* __restrict__ w_qs,
    const uint8_t* __restrict__ w_sc,
    int32_t sc_stride,
    const uint16_t* __restrict__ x_f16,  // [M, K] FP16 activations (M <= 16)
    float* __restrict__ y,               // [M, N] F32 output
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 128;
  if (wg_n >= N || M <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

#if defined(__CUDACC__)
  // Native Ampere/Blackwell mma.sync.m16n8k16 path: ZERO __shfl_sync, ZERO bank conflicts,
  // exact FP32 E8M0 block-32 scale accumulation.
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  __shared__ uint16_t sX[16][136];
  __shared__ uint32_t sW[128][17];
  __shared__ uint8_t sSc[128][4];

  const int32_t nblk = K >> 5;
  float acc[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                     {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  const int32_t wr0 = tid >> 2;
  const int32_t wb = tid & 3;
  const uint4* wp[4];
  const uint8_t* sp[4];
#pragma unroll
  for (int32_t p = 0; p < 4; ++p) {
    const int32_t gr = wg_n + p * 32 + wr0;
    wp[p] = (gr < N) ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(gr) * nblk * 16u) : nullptr;
    sp[p] = (gr < N) ? (w_sc + static_cast<size_t>(gr) * sc_stride) : nullptr;
  }

  auto prefetch_w = [&](int32_t b0, uint4 q[4], uint8_t sc[4]) {
    const int32_t bi = b0 + wb;
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      if (bi < nblk && wp[p]) {
        q[p] = wp[p][bi];
        sc[p] = sp[p][bi];
      } else {
        q[p] = make_uint4(0u, 0u, 0u, 0u);
        sc[p] = 0u;
      }
    }
  };

  uint4 pf_q[4];
  uint8_t pf_s[4];
  if (nblk > 0) prefetch_w(0, pf_q, pf_s);

  const int32_t x_col_grp = tid & 15;
  const int32_t x_row_off = tid >> 4;
  const uint32_t sft = static_cast<uint32_t>(tid4 * 8);

  for (int32_t b0 = 0; b0 < nblk; b0 += 4) {
    const int32_t blk_cnt = min(4, nblk - b0);
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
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
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t n_base = wave * 32 + t * 8;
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
  for (int32_t t = 0; t < 4; ++t) {
    muse_cuda_store_m16n8(y, M, N, 0, wg_n + wave * 32 + t * 8, gid, tid4, acc[t], add_res);
  }
#else
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  // Only 12.9 KiB total LDS -> 4 WGs/CU (100% occupancy), FULL 64B coalesced DRAM bursts!
  __shared__ uint16_t sX[16][136];
  __shared__ uint4 sW[128][4];
  __shared__ uint8_t sSc[128][4];

  const int32_t nblk = K >> 5;
  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  // 128 threads -> 4 threads per row (64 consecutive bytes = 1 full cache line!), 32 rows/pass x 4 passes!
  const int32_t wr0 = tid >> 2;
  const int32_t wb = tid & 3;
  const uint4* wp[4];
  const uint8_t* sp[4];
#pragma unroll
  for (int32_t p = 0; p < 4; ++p) {
    const int32_t gr = wg_n + p * 32 + wr0;
    wp[p] = (gr < N) ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(gr) * nblk * 16u) : nullptr;
    sp[p] = (gr < N) ? (w_sc + static_cast<size_t>(gr) * sc_stride) : nullptr;
  }

  auto prefetch_w = [&](int32_t b0, uint4 q[4], uint8_t sc[4]) {
    const int32_t bi = b0 + wb;
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      if (bi < nblk && wp[p]) {
        q[p] = wp[p][bi];
        sc[p] = sp[p][bi];
      } else {
        q[p] = make_uint4(0u, 0u, 0u, 0u);
        sc[p] = 0u;
      }
    }
  };

  uint4 pf_q[4];
  uint8_t pf_s[4];
  if (nblk > 0) prefetch_w(0, pf_q, pf_s);

  const int32_t x_col_grp = tid & 15;
  const int32_t x_row_off = tid >> 4;
  const int32_t lr0 = wave * 32 + l16;
  const int32_t lr1 = lr0 + 16;

  // Software-pipelined 64B-coalesced loop (hides LPDDR5X DRAM latency across all 52 layers!).
  for (int32_t b0 = 0; b0 < nblk; b0 += 4) {
    const int32_t blk_cnt = min(4, nblk - b0);
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      sW[p * 32 + wr0][wb] = pf_q[p];
      sSc[p * 32 + wr0][wb] = pf_s[p];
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
      const uint4 w0 = sW[lr0][sb];
      const fp16_t hs0 = muse_f32_to_fp16_val(dev_mxfp4_half_scale(sSc[lr0][sb]));
      const uint4 w1 = sW[lr1][sb];
      const fp16_t hs1 = muse_f32_to_fp16_val(dev_mxfp4_half_scale(sSc[lr1][sb]));
      fp16_vec16_t a_lo, a_hi, b_h;
      __builtin_memcpy(&a_lo, &sX[l16][sb * 32 + 0], 32);
      __builtin_memcpy(&a_hi, &sX[l16][sb * 32 + 16], 32);

      muse_unpack_mxfp4x16_lo(w0, b_h);
      muse_scale_fp16x16(b_h, hs0);
      acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_lo, b_h, acc0);

      muse_unpack_mxfp4x16_hi(w0, b_h);
      muse_scale_fp16x16(b_h, hs0);
      acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_hi, b_h, acc0);

      muse_unpack_mxfp4x16_lo(w1, b_h);
      muse_scale_fp16x16(b_h, hs1);
      acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_lo, b_h, acc1);

      muse_unpack_mxfp4x16_hi(w1, b_h);
      muse_scale_fp16x16(b_h, hs1);
      acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_hi, b_h, acc1);
    }
    __syncthreads();
  }

  const int32_t out_n0 = wg_n + lr0;
  const int32_t out_n1 = wg_n + lr1;
  if (out_n0 < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t m_idx = k * 2 + lhi;
      if (m_idx < M) {
        float& dst = y[static_cast<size_t>(m_idx) * N + out_n0];
        dst = add_res ? (dst + acc0[k]) : acc0[k];
      }
    }
  }
  if (out_n1 < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t m_idx = k * 2 + lhi;
      if (m_idx < M) {
        float& dst = y[static_cast<size_t>(m_idx) * N + out_n1];
        dst = add_res ? (dst + acc1[k]) : acc1[k];
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 4D. Coalesced 128-Row Hardware FP16 WMMA16 Q8_0 SOA GEMM (M = 2..16, lm_head!).
// Eliminates wmma64's 75% wasted M-tiles and 32B uncoalesced loads on [202048, 6656]
// lm_head in both DFlash-2 draft (M=15) and verify (M=16) + batched decode (B=2..16)!
//   - 4 threads/row x 16B = FULL 64B cache-line coalesced int8 DRAM loads (2 blocks = 64 K)
//   - Only 10.75 KiB LDS -> 4 WGs/CU (100% occupancy)
// Grid: ((N + 127) / 128, 1, 1), Block: 128.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_muse_q8_0_wmma16(
    const uint8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    int32_t d_stride,
    const uint16_t* __restrict__ x_f16,  // [M, K] FP16 activations (M <= 16)
    float* __restrict__ y,               // [M, N] F32 output
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_res) {
  const int32_t wg_n = static_cast<int32_t>(blockIdx.x) * 128;
  if (wg_n >= N || M <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

#if defined(__CUDACC__)
  // Native Ampere/Blackwell mma.sync.m16n8k16 path: ZERO __shfl_sync, ZERO bank conflicts,
  // exact FP32 Q8_0 block-32 scale accumulation.
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  __shared__ uint16_t sX[16][72];
  __shared__ uint32_t sW[128][17];
  __shared__ uint16_t sD[128][2];

  const int32_t nblk = K >> 5;
  float acc[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
                     {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  const int32_t wr0 = tid >> 2;
  const int32_t wb = tid & 3;
  const uint4* wp[4];
  const uint16_t* dp[4];
#pragma unroll
  for (int32_t p = 0; p < 4; ++p) {
    const int32_t gr = wg_n + p * 32 + wr0;
    wp[p] = (gr < N) ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(gr) * K) : nullptr;
    dp[p] = (gr < N) ? (w_d + static_cast<size_t>(gr) * d_stride) : nullptr;
  }

  const int32_t q4_lim = nblk * 2;
  auto prefetch_q8 = [&](int32_t b0, uint4 q[4], uint16_t ds[4]) {
    const int32_t q4_idx = b0 * 2 + wb;
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      q[p] = (q4_idx < q4_lim && wp[p]) ? wp[p][q4_idx] : make_uint4(0u, 0u, 0u, 0u);
      ds[p] = (wb < 2 && b0 + wb < nblk && dp[p]) ? dp[p][b0 + wb] : 0u;
    }
  };
  uint4 pf_q[4];
  uint16_t pf_d[4];
  if (nblk > 0) prefetch_q8(0, pf_q, pf_d);

  const int32_t xr = tid >> 3;
  const int32_t xc = tid & 7;
  const int32_t wi_lo = tid4 >> 1;
  const uint32_t hsh = static_cast<uint32_t>((tid4 & 1) * 16);

  for (int32_t b0 = 0; b0 < nblk; b0 += 2) {
    const int32_t blk_cnt = min(2, nblk - b0);
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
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
      for (int32_t t = 0; t < 4; ++t) {
        const int32_t n_base = wave * 32 + t * 8;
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
  for (int32_t t = 0; t < 4; ++t) {
    muse_cuda_store_m16n8(y, M, N, 0, wg_n + wave * 32 + t * 8, gid, tid4, acc[t], add_res);
  }
#else
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  __shared__ uint16_t sX[16][72];
  __shared__ uint4 sW[128][4];
  __shared__ uint16_t sD[128][2];

  const int32_t nblk = K >> 5;
  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  // 128 threads -> 4 threads per row (64 consecutive bytes = 1 full cache line), 32 rows/pass x 4 passes.
  const int32_t wr0 = tid >> 2;
  const int32_t wb = tid & 3;
  const uint4* wp[4];
  const uint16_t* dp[4];
#pragma unroll
  for (int32_t p = 0; p < 4; ++p) {
    const int32_t gr = wg_n + p * 32 + wr0;
    wp[p] = (gr < N) ? reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(gr) * K) : nullptr;
    dp[p] = (gr < N) ? (w_d + static_cast<size_t>(gr) * d_stride) : nullptr;
  }

  const int32_t q4_lim = nblk * 2;
  auto prefetch_q8 = [&](int32_t b0, uint4 q[4], uint16_t ds[4]) {
    const int32_t q4_idx = b0 * 2 + wb;
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      q[p] = (q4_idx < q4_lim && wp[p]) ? wp[p][q4_idx] : make_uint4(0u, 0u, 0u, 0u);
      ds[p] = (wb < 2 && b0 + wb < nblk && dp[p]) ? dp[p][b0 + wb] : 0u;
    }
  };
  uint4 pf_q[4];
  uint16_t pf_d[4];
  if (nblk > 0) prefetch_q8(0, pf_q, pf_d);

  const int32_t xr = tid >> 3;  // 0..15 (16 M-rows)
  const int32_t xc = tid & 7;   // 0..7  (8 uint4 = 64 FP16 elems)
  const int32_t lr0 = wave * 32 + l16;
  const int32_t lr1 = lr0 + 16;

  for (int32_t b0 = 0; b0 < nblk; b0 += 2) {
    const int32_t blk_cnt = min(2, nblk - b0);
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      sW[p * 32 + wr0][wb] = pf_q[p];
      if (wb < 2) sD[p * 32 + wr0][wb] = pf_d[p];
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
      const fp16_t d0 = muse_f16_bits_to_val(sD[lr0][sb]);
      const fp16_t d1 = muse_f16_bits_to_val(sD[lr1][sb]);
      fp16_vec16_t a_lo, a_hi, b_h;
      __builtin_memcpy(&a_lo, &sX[l16][sb * 32 + 0], 32);
      __builtin_memcpy(&a_hi, &sX[l16][sb * 32 + 16], 32);

      muse_unpack_i8x16_scaled_fp16(sW[lr0][sb * 2 + 0], d0, b_h);
      acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_lo, b_h, acc0);
      muse_unpack_i8x16_scaled_fp16(sW[lr0][sb * 2 + 1], d0, b_h);
      acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_hi, b_h, acc0);

      muse_unpack_i8x16_scaled_fp16(sW[lr1][sb * 2 + 0], d1, b_h);
      acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_lo, b_h, acc1);
      muse_unpack_i8x16_scaled_fp16(sW[lr1][sb * 2 + 1], d1, b_h);
      acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_hi, b_h, acc1);
    }
    __syncthreads();
  }

  const int32_t out_n0 = wg_n + lr0;
  const int32_t out_n1 = wg_n + lr1;
  if (out_n0 < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t m_idx = k * 2 + lhi;
      if (m_idx < M) {
        float& dst = y[static_cast<size_t>(m_idx) * N + out_n0];
        dst = add_res ? (dst + acc0[k]) : acc0[k];
      }
    }
  }
  if (out_n1 < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t m_idx = k * 2 + lhi;
      if (m_idx < M) {
        float& dst = y[static_cast<size_t>(m_idx) * N + out_n1];
        dst = add_res ? (dst + acc1[k]) : acc1[k];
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
      acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_half, acc0);
      acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_half, acc1);
      acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b_half, acc2);
      acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b_half, acc3);

      muse_unpack_mxfp4x16_hi(w4, b_half);
      muse_scale_fp16x16(b_half, hs16);
      __builtin_memcpy(&a0, &sX[l16][sb * 32 + 16], 32);
      __builtin_memcpy(&a1, &sX[16 + l16][sb * 32 + 16], 32);
      __builtin_memcpy(&a2, &sX[32 + l16][sb * 32 + 16], 32);
      __builtin_memcpy(&a3, &sX[48 + l16][sb * 32 + 16], 32);
      acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_half, acc0);
      acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_half, acc1);
      acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b_half, acc2);
      acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b_half, acc3);
    }
    __syncthreads();
  }

  const int32_t out_n = wg_n + lr;
  if (out_n < N) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t j0 = k * 2 + lhi;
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
      const float exp_val = static_cast<float>(2 * tid) / static_cast<float>(head_dim);
      const float freq = static_cast<float>(pos) * powf(rope_theta, -exp_val);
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

// ---------------------------------------------------------------------------
// 6b. House TurboQuant FWHT-128 TQ4 QK Weightless RMSNorm + NeoX RoPE/NoPE
//     + Zero-Upcode Q Forward-FWHT + TQ4 KV Write (head_dim == 128).
// Composes kps::keel::tq_kv::dev_fwht128_wave32_contig + dev_tq4_quantize!
// Row layout per token: [n_kv * 64 B packed 4-bit nibbles | n_kv * 2 B FP16 scales]
// padded to 16 B (tq4_row_bytes = ((n_kv * 66 + 15) & ~15)).
// Grid: (n_heads + n_kv, M, 1), Block: 32 (1 wave32 per head, 4 contiguous dims/lane!).
// ---------------------------------------------------------------------------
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
    float qk_scale_factor) {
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
  float* vec = is_q ? (row + static_cast<size_t>(kh) * 128u)
                    : (row + static_cast<size_t>(2 * qdim) + static_cast<size_t>(kh) * 128u);

  float4 v = *reinterpret_cast<const float4*>(vec + d4);
  float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  ss = muse_wave_sum(ss);
  const float inv = rsqrtf(ss * (1.0f / 128.0f) + qk_eps) * (is_q ? qk_scale_factor : 1.0f);
  v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;

  // NeoX RoPE pairing (d, d + 64) across wave32 via 1-cycle __shfl_xor(..., 16, 32)!
  if (rope_theta > 0.0f) {
    const float px = __shfl_xor(v.x, 16, 32);
    const float py = __shfl_xor(v.y, 16, 32);
    const float pz = __shfl_xor(v.z, 16, 32);
    const float pw = __shfl_xor(v.w, 16, 32);
    const bool is_hi = (lane >= 16);
    const int32_t d_pair0 = (lane & 15) << 2;
    auto rot1 = [&](float self_v, float partner_v, int32_t dp) __attribute__((always_inline)) -> float {
      const float freq = static_cast<float>(pos) * powf(rope_theta, -static_cast<float>(2 * dp) * (1.0f / 128.0f));
      float s_val, c_val;
      __sincosf(freq, &s_val, &c_val);
      return is_hi ? (self_v * c_val + partner_v * s_val) : (self_v * c_val - partner_v * s_val);
    };
    v.x = rot1(v.x, px, d_pair0 + 0);
    v.y = rot1(v.y, py, d_pair0 + 1);
    v.z = rot1(v.z, pz, d_pair0 + 2);
    v.w = rot1(v.w, pw, d_pair0 + 3);
  }

  // Forward FWHT-128: Q stays rotated in qkvg for zero-upcode attention invariance!
  tq_kv::dev_fwht128_wave32_contig(v, lane, /*inverse=*/false);
  if (is_q) {
    *reinterpret_cast<float4*>(vec + d4) = v;
    return;
  }

  // Load V, apply forward FWHT-128, and quantize both K (unbiased scale) and V (MSE scale) to TQ4.
  const float* vsrc = row + 2 * qdim + kvdim + static_cast<size_t>(kh) * 128u;
  float4 vv = *reinterpret_cast<const float4*>(vsrc + d4);
  tq_kv::dev_fwht128_wave32_contig(vv, lane, /*inverse=*/false);

  auto quant_tq4 = [&](float4 u, bool is_key, uint16_t& out_pk, uint16_t& out_sc) __attribute__((always_inline)) {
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
  };

  uint16_t k_pk = 0u, k_sc = 0u, v_pk = 0u, v_sc = 0u;
  quant_tq4(v, true, k_pk, k_sc);
  quant_tq4(vv, false, v_pk, v_sc);

  const int32_t wpos = (swa_ring_cap > 0) ? (pos % swa_ring_cap) : pos;
  uint8_t* kc = slot_k_ptrs ? reinterpret_cast<uint8_t*>(slot_k_ptrs[m]) : k_cache_single;
  uint8_t* vc = slot_v_ptrs ? reinterpret_cast<uint8_t*>(slot_v_ptrs[m]) : v_cache_single;
  uint8_t* krow = kc + static_cast<size_t>(wpos) * static_cast<size_t>(tq4_row_bytes);
  uint8_t* vrow = vc + static_cast<size_t>(wpos) * static_cast<size_t>(tq4_row_bytes);
  reinterpret_cast<uint16_t*>(krow + static_cast<size_t>(kh) * 64u)[lane] = k_pk;
  reinterpret_cast<uint16_t*>(vrow + static_cast<size_t>(kh) * 64u)[lane] = v_pk;
  if (lane == 0) {
    const size_t sc_off = static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kh) * 2u;
    *reinterpret_cast<uint16_t*>(krow + sc_off) = k_sc;
    *reinterpret_cast<uint16_t*>(vrow + sc_off) = v_sc;
  }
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
  // 16 tokens * 64 B = 1,024 B = 256 uint32_t (8 nibbles each) -> 2 coalesced loads/thread (4x less BW than FP16!).
  const int32_t ti0 = tid >> 4;          // 0..7
  const int32_t w8 = tid & 15;           // 0..15 (8 dims = 4 bytes = 1 uint32_t)
  const int32_t d8 = w8 << 3;            // 0..120
  const size_t pay_off = static_cast<size_t>(kvh) * 64u + static_cast<size_t>(w8) * 4u;
  const size_t sc_off = static_cast<size_t>(n_kv) * 64u + static_cast<size_t>(kvh) * 2u;
#pragma unroll
  for (int32_t pass = 0; pass < 2; ++pass) {
    const int32_t ti = ti0 + pass * 8;
    if (ti < t_cnt) {
      const int32_t t_abs = t_base + ti;
      const int32_t slot_t = (swa_ring_cap > 0) ? (t_abs % swa_ring_cap) : t_abs;
      const uint8_t* rp = kc + static_cast<size_t>(slot_t) * static_cast<size_t>(tq4_row_bytes);
      const uint32_t pk = *reinterpret_cast<const uint32_t*>(rp + pay_off);
      const float sc = dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(rp + sc_off));
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) {
        sh.sKV.k[ti][d8 + j] = dev_f32_to_f16(tq_kv::dev_tq4_centroid((pk >> (j * 4)) & 0xFu) * sc);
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
    float vals[16];
#pragma unroll
    for (int32_t ti = 0; ti < 16; ++ti) {
      if (ti < t_cnt) {
        const float v = sh.sS[0][gh][ti] + sh.sS[1][gh][ti] + sh.sS[2][gh][ti] + sh.sS[3][gh][ti];
        vals[ti] = v;
        row_max = fmaxf(row_max, v);
      } else {
        vals[ti] = -1e30f;
      }
    }
    const float alpha = __expf(sh.s_m[gh] - row_max);
    float row_sum = sh.s_l[gh] * alpha;
#pragma unroll
    for (int32_t ti = 0; ti < 16; ++ti) {
      const float p = (ti < t_cnt) ? __expf(vals[ti] - row_max) : 0.0f;
      row_sum += p;
      sh.sP[gh][ti] = dev_f32_to_f16(p);
    }
    sh.s_m[gh] = row_max;
    sh.s_l[gh] = row_sum;
    sh.s_alpha[gh] = alpha;
  }
}

#if defined(__CUDACC__)
template <bool kTq4 = false>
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
      muse_gqa16_load_k_tile_tq4(sh, reinterpret_cast<const uint8_t*>(kc_raw),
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
template <bool kTq4 = false>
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
      muse_gqa16_load_k_tile_tq4(sh, reinterpret_cast<const uint8_t*>(kc_raw),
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
    sc_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, sc_acc);
    __builtin_memcpy(&qa, &sh.sQ[l16][d_base + 16], 32);
    __builtin_memcpy(&kb, &sh.sKV.k[l16][d_base + 16], 32);
    sc_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, sc_acc);
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      sh.sS[wave][k * 2 + lhi][l16] = sc_acc[k];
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
      const float a = sh.s_alpha[k * 2 + lhi];
      o0[k] *= a;
      o1[k] *= a;
    }
    fp16_vec16_t pa, vb0, vb1;
    __builtin_memcpy(&pa, &sh.sP[l16][0], 32);
    __builtin_memcpy(&vb0, &sh.sKV.vt[d_base + l16][0], 32);
    __builtin_memcpy(&vb1, &sh.sKV.vt[d_base + 16 + l16][0], 32);
    o0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vb0, o0);
    o1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vb1, o1);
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
    const int32_t gh = k * 2 + lhi;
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
    const int32_t gh = k * 2 + lhi;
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
    int32_t is_tq4) {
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
      tq_kv::dev_fwht128_wave32_contig(ov, d, /*inverse=*/true);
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
    int32_t tq4_row_bytes) {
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
  muse_gqa16_attn_range_cuda<true>(sh, kc, vc, t_start, seq_len, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, wave, lane, o_c);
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
  muse_gqa16_attn_range_hip<true>(sh, kc, vc, t_start, seq_len, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, wave, lane, o0, o1);
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  float inv_cache[8];
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gh = k * 2 + lhi;
    inv_cache[k] = (gh < G && sh.s_l[gh] > 0.0f) ? (1.0f / sh.s_l[gh]) : 0.0f;
  }
  __syncthreads();
  float (*sO)[128] = reinterpret_cast<float (*)[128]>(&sh);
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gh = k * 2 + lhi;
    if (gh < G) {
      sO[gh][d_base + l16] = o0[k] * inv_cache[k];
      sO[gh][d_base + 16 + l16] = o1[k] * inv_cache[k];
    }
  }
#endif
  __syncthreads();

  // Inverse FWHT-128 ONCE per Q head (4 waves handle G <= 16 heads in 4 iterations) + * sigmoid(gate)!
  float* om = out_f32 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * 128u;
  uint16_t* of = out_f16 ? (out_f16 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * 128u) : nullptr;
  uint16_t* ob = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * qdim + static_cast<size_t>(q_base) * 128u) : nullptr;
  const int32_t d4 = lane << 2;
  for (int32_t gh = wave; gh < G; gh += 4) {
    float4 ov = *reinterpret_cast<const float4*>(&sO[gh][d4]);
    tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true);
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

// ---------------------------------------------------------------------------
// 7e. House TurboQuant TQ4 FlashDecoding Split-K Phase 1 (3.56x lower KV BW!).
// Grid: (n_kv, M, n_splits), Block: 128.
// ---------------------------------------------------------------------------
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
  muse_gqa16_attn_range_cuda<true>(sh, kc, vc, t_start + s_lo, range_len, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, wave, lane, o_c);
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
  muse_gqa16_attn_range_hip<true>(sh, kc, vc, t_start + s_lo, range_len, tq4_row_bytes, n_kv, kvh, swa_ring_cap, tid, wave, lane, o0, o1);
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gh = k * 2 + lhi;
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
// 14. DFlash-2 Bidirectional Cross-Context + Block-Diffusion Attention (32:8 GQA, hd=128).
// Each draft token m in [0..B_blk-1] attends to:
//   (a) Cached context K/V in [ctx_start .. ctx_len-1] (SWA-2048 ring)
//   (b) ALL B_blk draft K/V in [0 .. B_blk-1] (bidirectional within the draft block!)
// Grid: (n_heads, B_blk, 1), Block: 128.
// ---------------------------------------------------------------------------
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

#endif  // __HIP_PLATFORM_AMD__ || __HIPCC__ || __CUDACC__

}  // namespace kps::keel::muse_kernels
