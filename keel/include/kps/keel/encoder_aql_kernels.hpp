// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Bidirectional Encoder Device Kernels (gfx1151 / Wave32).
//
// One compact, shared kernel set compiled offline to encoder_gfx1151.hsaco
// (zero host HIP/HSA runtime dependencies) covering:
//   - BERT / XLM-RoBERTa dense embedding (bge-m3)
//   - DistilBERT-MLM sparse SPLADE (opensearch-neural-sparse-v2-mlm)
//   - ModernBERT cross-encoder reranking (gte-reranker-modernbert-base)
//
// Every kernel uses FP32 accumulation for clean parity with the CPU reference.

#pragma once

#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
#include "kps/keel/gpu_compat.hpp"
#endif

namespace kps::keel::encoder_kernels {


#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
using fp16_t = kps::keel::gpu_compat::fp16_t;

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
__device__ __forceinline__ float enc_f16_to_f32(uint16_t bits) noexcept {
  const fp16_t h = __builtin_bit_cast(fp16_t, bits);
  return static_cast<float>(h);
}

__device__ __forceinline__ fp16_t enc_f32_to_f16(float v) noexcept {
  const float clamped = fmaxf(-65504.0f, fminf(65504.0f, v));
  return static_cast<fp16_t>(clamped);
}
#elif defined(__CUDACC__)
__device__ __forceinline__ float enc_f16_to_f32(uint16_t bits) noexcept {
  return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ fp16_t enc_f32_to_f16(
    float v) noexcept {
  const float clamped = fmaxf(-65504.0f, fminf(65504.0f, v));
  return __float2half(clamped);
}
#endif

struct alignas(8) enc_f16x4_t {
  fp16_t v[4];
};

__device__ __forceinline__ float enc_wave_sum(float v) noexcept {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    v += __shfl_xor(v, off, 32);
  }
  return v;
}

__device__ __forceinline__ float enc_wave_max(float v) noexcept {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor(v, off, 32));
  }
  return v;
}

__device__ __forceinline__ float enc_gelu(float x, int32_t tanh_approx) noexcept {
  if (tanh_approx != 0) {
    const float k0 = 0.7978845608f;  // sqrt(2/pi)
    return 0.5f * x * (1.0f + tanhf(k0 * (x + 0.044715f * x * x * x)));
  }
  return 0.5f * x * (1.0f + erff(x * 0.7071067812f));
}

// ---------------------------------------------------------------------------
// 1. Token (+ optional Position + optional TokenType[0]) Embedding Gather
//    Supports packed varlen batches via optional pos_ids[t] (nullptr => pos=t).
//    Grid: (total_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void enc_embed_gather_f16_f32(
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ pos_ids,
    const uint16_t* __restrict__ tok_embd,
    const float* __restrict__ pos_embd,
    const float* __restrict__ type_embd,
    float* __restrict__ out,
    int32_t seq_len,
    int32_t hidden,
    int32_t tok_is_f32,
    int32_t pos_is_f16,
    int32_t type_is_f16) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= seq_len) return;
  const int32_t id = ids[t];
  const int32_t pos = (pos_ids != nullptr) ? pos_ids[t] : t;
  const float* tok_f32 = reinterpret_cast<const float*>(tok_embd);
  const uint16_t* pos_f16 = reinterpret_cast<const uint16_t*>(pos_embd);
  const uint16_t* type_f16 = reinterpret_cast<const uint16_t*>(type_embd);
  const int64_t row_tok = static_cast<int64_t>(id) * hidden;
  const int64_t row_pos = static_cast<int64_t>(pos) * hidden;
  const int64_t row_out = static_cast<int64_t>(t) * hidden;

  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden; d += 256) {
    float v = tok_is_f32 ? tok_f32[row_tok + d] : enc_f16_to_f32(tok_embd[row_tok + d]);
    if (pos_embd != nullptr) {
      v += pos_is_f16 ? enc_f16_to_f32(pos_f16[row_pos + d]) : pos_embd[row_pos + d];
    }
    if (type_embd != nullptr) {
      v += type_is_f16 ? enc_f16_to_f32(type_f16[d]) : type_embd[d];
    }
    out[row_out + d] = v;
  }
}

// ---------------------------------------------------------------------------
// 2. LayerNorm (affine or bias-free) with optional fused residual add:
//    if residual != nullptr: tmp = x + residual; if write_sum: residual_out = tmp
//    Grid: (seq_len, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void enc_layernorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int32_t seq_len,
    int32_t hidden,
    float eps,
    int32_t gamma_is_f16,
    int32_t beta_is_f16) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= seq_len) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const int64_t off = static_cast<int64_t>(t) * hidden;

  __shared__ float s_sum[8];
  __shared__ float s_sq[8];

  float sum = 0.0f;
  for (int32_t d = tid; d < hidden; d += 256) {
    float v = x[off + d];
    if (residual != nullptr) v += residual[off + d];
    sum += v;
  }
  sum = enc_wave_sum(sum);
  if (lane == 0) s_sum[warp] = sum;
  __syncthreads();
  float mean = 0.0f;
  if (warp == 0) {
    mean = (lane < 8) ? s_sum[lane] : 0.0f;
    mean = enc_wave_sum(mean) / static_cast<float>(hidden);
    if (lane == 0) s_sum[0] = mean;
  }
  __syncthreads();
  mean = s_sum[0];

  float sq = 0.0f;
  for (int32_t d = tid; d < hidden; d += 256) {
    float v = x[off + d];
    if (residual != nullptr) v += residual[off + d];
    const float diff = v - mean;
    sq += diff * diff;
  }
  sq = enc_wave_sum(sq);
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  float inv_std = 0.0f;
  if (warp == 0) {
    float total_sq = (lane < 8) ? s_sq[lane] : 0.0f;
    total_sq = enc_wave_sum(total_sq);
    if (lane == 0) s_sq[0] = rsqrtf(total_sq / static_cast<float>(hidden) + eps);
  }
  __syncthreads();
  inv_std = s_sq[0];

  const uint16_t* g16 = reinterpret_cast<const uint16_t*>(gamma);
  const uint16_t* b16 = reinterpret_cast<const uint16_t*>(beta);
  for (int32_t d = tid; d < hidden; d += 256) {
    float v = x[off + d];
    if (residual != nullptr) v += residual[off + d];
    const float g = gamma_is_f16 ? enc_f16_to_f32(g16[d]) : gamma[d];
    float y = (v - mean) * inv_std * g;
    if (beta != nullptr) {
      y += beta_is_f16 ? enc_f16_to_f32(b16[d]) : beta[d];
    }
    out[off + d] = y;
  }
}

// ---------------------------------------------------------------------------
// 3. Residual Add: out[i] = a[i] + b[i]
//    Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void enc_residual_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int32_t n) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x * 256 + threadIdx.x);
  if (idx < n) out[idx] = a[idx] + b[idx];
}

// ---------------------------------------------------------------------------
// 4a. Fast Coalesced Small-M GEMV/GEMM (M < 4, small N, & general fallback):
//     Y[M, N] = X[M, K] * W[N, K]^T + bias[N]
//     One Wave32 per output col n, up to 4 rows per wave (128-bit uint4 W loads).
//     Grid: (ceil(N/8), ceil(M/4), 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2) void enc_gemm_f16_f32(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int32_t m,
    int32_t k,
    int32_t n,
    int32_t w_is_f32,
    int32_t b_is_f16) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gn = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t r0 = static_cast<int32_t>(blockIdx.y) * 4;
  if (gn >= n || r0 >= m) return;

  const float* x0 = x + static_cast<int64_t>(r0) * k;
  const float* x1 = (r0 + 1 < m) ? (x + static_cast<int64_t>(r0 + 1) * k) : nullptr;
  const float* x2 = (r0 + 2 < m) ? (x + static_cast<int64_t>(r0 + 2) * k) : nullptr;
  const float* x3 = (r0 + 3 < m) ? (x + static_cast<int64_t>(r0 + 3) * k) : nullptr;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const int64_t wrow = static_cast<int64_t>(gn) * k;

  if (w_is_f32 == 0 && (k & 7) == 0) {
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w + wrow);
    const float4* x0_f4 = reinterpret_cast<const float4*>(x0);
    const float4* x1_f4 = x1 ? reinterpret_cast<const float4*>(x1) : nullptr;
    const float4* x2_f4 = x2 ? reinterpret_cast<const float4*>(x2) : nullptr;
    const float4* x3_f4 = x3 ? reinterpret_cast<const float4*>(x3) : nullptr;
    const int32_t k8 = k >> 3;
    for (int32_t j = lane; j < k8; j += 32) {
      const uint4 wpk = w_u4[j];
      const float w0 = enc_f16_to_f32(static_cast<uint16_t>(wpk.x & 0xFFFFu));
      const float w1 = enc_f16_to_f32(static_cast<uint16_t>(wpk.x >> 16u));
      const float w2 = enc_f16_to_f32(static_cast<uint16_t>(wpk.y & 0xFFFFu));
      const float w3 = enc_f16_to_f32(static_cast<uint16_t>(wpk.y >> 16u));
      const float w4 = enc_f16_to_f32(static_cast<uint16_t>(wpk.z & 0xFFFFu));
      const float w5 = enc_f16_to_f32(static_cast<uint16_t>(wpk.z >> 16u));
      const float w6 = enc_f16_to_f32(static_cast<uint16_t>(wpk.w & 0xFFFFu));
      const float w7 = enc_f16_to_f32(static_cast<uint16_t>(wpk.w >> 16u));
      const int32_t j2 = j << 1;

      const float4 a0 = x0_f4[j2];
      const float4 b0 = x0_f4[j2 + 1];
      acc0 = fmaf(a0.x, w0, fmaf(a0.y, w1, fmaf(a0.z, w2, fmaf(a0.w, w3, acc0))));
      acc0 = fmaf(b0.x, w4, fmaf(b0.y, w5, fmaf(b0.z, w6, fmaf(b0.w, w7, acc0))));
      if (x1_f4) {
        const float4 a = x1_f4[j2];
        const float4 b = x1_f4[j2 + 1];
        acc1 = fmaf(a.x, w0, fmaf(a.y, w1, fmaf(a.z, w2, fmaf(a.w, w3, acc1))));
        acc1 = fmaf(b.x, w4, fmaf(b.y, w5, fmaf(b.z, w6, fmaf(b.w, w7, acc1))));
      }
      if (x2_f4) {
        const float4 a = x2_f4[j2];
        const float4 b = x2_f4[j2 + 1];
        acc2 = fmaf(a.x, w0, fmaf(a.y, w1, fmaf(a.z, w2, fmaf(a.w, w3, acc2))));
        acc2 = fmaf(b.x, w4, fmaf(b.y, w5, fmaf(b.z, w6, fmaf(b.w, w7, acc2))));
      }
      if (x3_f4) {
        const float4 a = x3_f4[j2];
        const float4 b = x3_f4[j2 + 1];
        acc3 = fmaf(a.x, w0, fmaf(a.y, w1, fmaf(a.z, w2, fmaf(a.w, w3, acc3))));
        acc3 = fmaf(b.x, w4, fmaf(b.y, w5, fmaf(b.z, w6, fmaf(b.w, w7, acc3))));
      }
    }
  } else if (w_is_f32 != 0 && (k & 3) == 0) {
    const float4* w_f4 = reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(w) + wrow);
    const float4* x0_f4 = reinterpret_cast<const float4*>(x0);
    const float4* x1_f4 = x1 ? reinterpret_cast<const float4*>(x1) : nullptr;
    const float4* x2_f4 = x2 ? reinterpret_cast<const float4*>(x2) : nullptr;
    const float4* x3_f4 = x3 ? reinterpret_cast<const float4*>(x3) : nullptr;
    const int32_t k4 = k >> 2;
    for (int32_t j = lane; j < k4; j += 32) {
      const float4 wv = w_f4[j];
      const float4 v0 = x0_f4[j];
      acc0 = fmaf(v0.x, wv.x, fmaf(v0.y, wv.y, fmaf(v0.z, wv.z, fmaf(v0.w, wv.w, acc0))));
      if (x1_f4) { const float4 v = x1_f4[j]; acc1 = fmaf(v.x, wv.x, fmaf(v.y, wv.y, fmaf(v.z, wv.z, fmaf(v.w, wv.w, acc1)))); }
      if (x2_f4) { const float4 v = x2_f4[j]; acc2 = fmaf(v.x, wv.x, fmaf(v.y, wv.y, fmaf(v.z, wv.z, fmaf(v.w, wv.w, acc2)))); }
      if (x3_f4) { const float4 v = x3_f4[j]; acc3 = fmaf(v.x, wv.x, fmaf(v.y, wv.y, fmaf(v.z, wv.z, fmaf(v.w, wv.w, acc3)))); }
    }
  } else {
    const float* w_f32 = reinterpret_cast<const float*>(w) + wrow;
    const uint16_t* w_f16 = w + wrow;
    for (int32_t j = lane; j < k; j += 32) {
      const float wv = w_is_f32 ? w_f32[j] : enc_f16_to_f32(w_f16[j]);
      acc0 = fmaf(x0[j], wv, acc0);
      if (x1) acc1 = fmaf(x1[j], wv, acc1);
      if (x2) acc2 = fmaf(x2[j], wv, acc2);
      if (x3) acc3 = fmaf(x3[j], wv, acc3);
    }
  }

  acc0 = enc_wave_sum(acc0);
  if (x1) acc1 = enc_wave_sum(acc1);
  if (x2) acc2 = enc_wave_sum(acc2);
  if (x3) acc3 = enc_wave_sum(acc3);

  if (lane == 0) {
    float bv = 0.0f;
    if (bias != nullptr) {
      const uint16_t* b16 = reinterpret_cast<const uint16_t*>(bias);
      bv = b_is_f16 ? enc_f16_to_f32(b16[gn]) : bias[gn];
    }
    y[static_cast<int64_t>(r0) * n + gn] = acc0 + bv;
    if (x1) y[static_cast<int64_t>(r0 + 1) * n + gn] = acc1 + bv;
    if (x2) y[static_cast<int64_t>(r0 + 2) * n + gn] = acc2 + bv;
    if (x3) y[static_cast<int64_t>(r0 + 3) * n + gn] = acc3 + bv;
  }
}

#if defined(__CUDACC__)
// NVIDIA: one 16x16x16 step straight from two padded shared tiles, C += A * B^T,
// with C in the card's own layout. enc_mma16_done brings C into the layout the
// code after the K loop reads, once instead of at every step.
template <int32_t kRowsA, int32_t kStrideA, int32_t kRowsB, int32_t kStrideB>
__device__ __forceinline__ void enc_mma16_step(
    const fp16_t (&a)[kRowsA][kStrideA], int32_t row_a,
    const fp16_t (&b)[kRowsB][kStrideB], int32_t row_b,
    int32_t ks, int32_t lane, kps::keel::gpu_compat::f32_vec8_t& c) noexcept {
  kps::keel::gpu_compat::ampere_mma_16x16x16_acc<false>(
      kps::keel::gpu_compat::ld_ampere_a_strided(&a[0][0], kStrideA, row_a, ks, lane),
      kps::keel::gpu_compat::ld_ampere_b_strided(&b[0][0], kStrideB, row_b, ks, lane), c);
}

__device__ __forceinline__ void enc_mma16_done(kps::keel::gpu_compat::f32_vec8_t& c, int32_t lane) noexcept {
  c = kps::keel::gpu_compat::ampere_c_to_rdna35(c, lane);
}
#endif

// ---------------------------------------------------------------------------
// 4b. Wave32 Hardware FP16 WMMA Tiled GEMM (M >= 12):
//     Y[M, N] = X[M, K] * W[N, K]^T + bias[N]
//     Tile: 64x64x64, Block: (256, 1, 1) = 8 Wave32s (4M x 2N, each 16x32).
//     FP16 WMMA inputs with exact FP32 accumulation & FP32 bias epilogue.
//     Zero VGPR/SGPR spills, zero scratch, standard __syncthreads() only.
//     Grid: (ceil(N/64), ceil(M/64), 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2) void enc_gemm_f16_f32_wmma(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int32_t m,
    int32_t k,
    int32_t n,
    int32_t w_is_f32,
    int32_t b_is_f16) {
  __shared__ alignas(16) fp16_t sX[64][72];
  __shared__ alignas(16) fp16_t sW[64][72];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  const int32_t row0 = static_cast<int32_t>(blockIdx.y) * 64;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t wm = (wave >> 1) * 16;   // 0, 16, 32, 48
  const int32_t wn = (wave & 1) * 32;    // 0, 32

  kps::keel::gpu_compat::f32_vec8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
  kps::keel::gpu_compat::f32_vec8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

  const float* w_f32 = reinterpret_cast<const float*>(w);
  const bool k_aligned4 = ((k & 3) == 0);
  const bool k_aligned8 = ((k & 7) == 0);

  const int32_t x_r_base = tid >> 4;        // 0..15
  const int32_t x_c = (tid & 15) << 2;      // 0, 4, ..., 60
  const int32_t w_r_base = tid >> 3;        // 0..31
  const int32_t w_c = (tid & 7) << 3;       // 0, 8, ..., 56

  for (int32_t k0 = 0; k0 < k; k0 += 64) {
    // 1. Load 64x64 tile of X (FP32 -> FP16) into sX.
    const int32_t x_gk = k0 + x_c;
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      const int32_t r = x_r_base + p * 16;
      const int32_t gr = row0 + r;
      enc_f16x4_t packed = {{static_cast<fp16_t>(0.0f), static_cast<fp16_t>(0.0f),
                             static_cast<fp16_t>(0.0f), static_cast<fp16_t>(0.0f)}};
      if (gr < m) {
        const float* xr = x + static_cast<int64_t>(gr) * k + x_gk;
        if (k_aligned4 && x_gk + 4 <= k) {
          const float4 fv = *reinterpret_cast<const float4*>(xr);
          packed.v[0] = enc_f32_to_f16(fv.x);
          packed.v[1] = enc_f32_to_f16(fv.y);
          packed.v[2] = enc_f32_to_f16(fv.z);
          packed.v[3] = enc_f32_to_f16(fv.w);
        } else {
          if (x_gk + 0 < k) packed.v[0] = enc_f32_to_f16(xr[0]);
          if (x_gk + 1 < k) packed.v[1] = enc_f32_to_f16(xr[1]);
          if (x_gk + 2 < k) packed.v[2] = enc_f32_to_f16(xr[2]);
          if (x_gk + 3 < k) packed.v[3] = enc_f32_to_f16(xr[3]);
        }
      }
      *reinterpret_cast<enc_f16x4_t*>(&sX[r][x_c]) = packed;
    }

    // 2. Load 64x64 tile of W into sW (128-bit coalesced uint4 on F16 hot path).
    if (w_is_f32 == 0) {
      const int32_t w_gk = k0 + w_c;
#pragma unroll
      for (int32_t p = 0; p < 2; ++p) {
        const int32_t r = w_r_base + p * 32;
        const int32_t gn = col0 + r;
        if (gn < n && k_aligned8 && w_gk + 8 <= k) {
          const uint4 wv = *reinterpret_cast<const uint4*>(
              w + static_cast<int64_t>(gn) * k + w_gk);
          *reinterpret_cast<uint4*>(&sW[r][w_c]) = wv;
        } else {
          uint16_t* dst = reinterpret_cast<uint16_t*>(&sW[r][w_c]);
          const uint16_t* src = (gn < n) ? (w + static_cast<int64_t>(gn) * k + w_gk) : nullptr;
#pragma unroll
          for (int32_t j = 0; j < 8; ++j) {
            dst[j] = (src != nullptr && w_gk + j < k) ? src[j] : 0u;
          }
        }
      }
    } else {
      const int32_t w_gk = k0 + x_c;
#pragma unroll
      for (int32_t p = 0; p < 4; ++p) {
        const int32_t r = x_r_base + p * 16;
        const int32_t gn = col0 + r;
        enc_f16x4_t packed = {{static_cast<fp16_t>(0.0f), static_cast<fp16_t>(0.0f),
                               static_cast<fp16_t>(0.0f), static_cast<fp16_t>(0.0f)}};
        if (gn < n) {
          const float* wr = w_f32 + static_cast<int64_t>(gn) * k + w_gk;
          if (k_aligned4 && w_gk + 4 <= k) {
            const float4 fv = *reinterpret_cast<const float4*>(wr);
            packed.v[0] = enc_f32_to_f16(fv.x);
            packed.v[1] = enc_f32_to_f16(fv.y);
            packed.v[2] = enc_f32_to_f16(fv.z);
            packed.v[3] = enc_f32_to_f16(fv.w);
          } else {
            if (w_gk + 0 < k) packed.v[0] = enc_f32_to_f16(wr[0]);
            if (w_gk + 1 < k) packed.v[1] = enc_f32_to_f16(wr[1]);
            if (w_gk + 2 < k) packed.v[2] = enc_f32_to_f16(wr[2]);
            if (w_gk + 3 < k) packed.v[3] = enc_f32_to_f16(wr[3]);
          }
        }
        *reinterpret_cast<enc_f16x4_t*>(&sW[r][x_c]) = packed;
      }
    }

    __syncthreads();

    // 3. Hardware Wave32 FP16 WMMA compute across BK=64 (4 steps of 16).
    if (row0 + wm < m) {
#pragma unroll
      for (int32_t ks = 0; ks < 64; ks += 16) {
#if defined(__CUDACC__)
        enc_mma16_step(sX, wm, sW, wn, ks, lane, acc0);
        enc_mma16_step(sX, wm, sW, wn + 16, ks, lane, acc1);
#else
        kps::keel::gpu_compat::fp16_vec16_t a_frag;
        kps::keel::gpu_compat::fp16_vec16_t b_frag;
        const uint4 alo = *reinterpret_cast<const uint4*>(&sX[wm + l16][ks]);
        const uint4 ahi = *reinterpret_cast<const uint4*>(&sX[wm + l16][ks + 8]);
        __builtin_memcpy(&a_frag, &alo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&a_frag) + 16, &ahi, 16);

        const uint4 b0lo = *reinterpret_cast<const uint4*>(&sW[wn + l16][ks]);
        const uint4 b0hi = *reinterpret_cast<const uint4*>(&sW[wn + l16][ks + 8]);
        __builtin_memcpy(&b_frag, &b0lo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &b0hi, 16);
        acc0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a_frag, b_frag, acc0);

        const uint4 b1lo = *reinterpret_cast<const uint4*>(&sW[wn + 16 + l16][ks]);
        const uint4 b1hi = *reinterpret_cast<const uint4*>(&sW[wn + 16 + l16][ks + 8]);
        __builtin_memcpy(&b_frag, &b1lo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &b1hi, 16);
        acc1 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a_frag, b_frag, acc1);
#endif
        __builtin_amdgcn_sched_barrier(0);
      }
    }

    __syncthreads();
  }

#if defined(__CUDACC__)
  enc_mma16_done(acc0, lane);
  enc_mma16_done(acc1, lane);
#endif

  // 4. FP32 bias epilogue and bounds-checked store.
  const uint16_t* b16 = reinterpret_cast<const uint16_t*>(bias);
  const int32_t gn0 = col0 + wn + l16;
  const int32_t gn1 = col0 + wn + 16 + l16;

  if (gn0 < n) {
    float bv0 = 0.0f;
    if (bias != nullptr) {
      bv0 = b_is_f16 ? enc_f16_to_f32(b16[gn0]) : bias[gn0];
    }
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gr = row0 + wm + kps::keel::gpu_compat::wmma_row_off(lhi, i);
      if (gr < m) {
        y[static_cast<int64_t>(gr) * n + gn0] = acc0[i] + bv0;
      }
    }
  }
  if (gn1 < n) {
    float bv1 = 0.0f;
    if (bias != nullptr) {
      bv1 = b_is_f16 ? enc_f16_to_f32(b16[gn1]) : bias[gn1];
    }
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gr = row0 + wm + kps::keel::gpu_compat::wmma_row_off(lhi, i);
      if (gr < m) {
        y[static_cast<int64_t>(gr) * n + gn1] = acc1[i] + bv1;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 4c. High-Intensity Wave32 FP16 WMMA Tiled GEMM (M >= 48, N >= 256):
//     Y[M, N] = X[M, K] * W[N, K]^T + bias[N]
//     Tile: 64x128x32, Block: (256, 1, 1) = 8 Wave32s (2M x 4N, each 32x32).
//     33% less DRAM traffic (halves FP32 X re-reads) and 2x WMMA compute/LDS
//     vs 64x64. 15 KB bank-conflict-free LDS, zero spills, zero scratch.
//     Grid: (ceil(N/128), ceil(M/64), 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2) void enc_gemm_f16_f32_wmma_64x128(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int32_t m,
    int32_t k,
    int32_t n,
    int32_t w_is_f32,
    int32_t b_is_f16) {
  __shared__ alignas(16) fp16_t sX[64][40];
  __shared__ alignas(16) fp16_t sW[128][40];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;

  const int32_t row0 = static_cast<int32_t>(blockIdx.y) * 64;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * 128;
  const int32_t wm = (wave >> 2) * 32;  // 0, 32
  const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96

  kps::keel::gpu_compat::f32_vec8_t acc00 = {0, 0, 0, 0, 0, 0, 0, 0};
  kps::keel::gpu_compat::f32_vec8_t acc01 = {0, 0, 0, 0, 0, 0, 0, 0};
  kps::keel::gpu_compat::f32_vec8_t acc10 = {0, 0, 0, 0, 0, 0, 0, 0};
  kps::keel::gpu_compat::f32_vec8_t acc11 = {0, 0, 0, 0, 0, 0, 0, 0};

  const float* w_f32 = reinterpret_cast<const float*>(w);
  const bool k_aligned4 = ((k & 3) == 0);
  const bool k_aligned8 = ((k & 7) == 0);

  const int32_t x_r_base = tid >> 3;     // 0..31
  const int32_t x_c = (tid & 7) << 2;    // 0, 4, ..., 28
  const int32_t w_r_base = tid >> 2;     // 0..63
  const int32_t w_c = (tid & 3) << 3;    // 0, 8, 16, 24

  for (int32_t k0 = 0; k0 < k; k0 += 32) {
    // 1. Load 64x32 tile of X (FP32 -> FP16) into sX.
    const int32_t x_gk = k0 + x_c;
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t r = x_r_base + p * 32;
      const int32_t gr = row0 + r;
      enc_f16x4_t packed = {{static_cast<fp16_t>(0.0f), static_cast<fp16_t>(0.0f),
                             static_cast<fp16_t>(0.0f), static_cast<fp16_t>(0.0f)}};
      if (gr < m) {
        const float* xr = x + static_cast<int64_t>(gr) * k + x_gk;
        if (k_aligned4 && x_gk + 4 <= k) {
          const float4 fv = *reinterpret_cast<const float4*>(xr);
          packed.v[0] = enc_f32_to_f16(fv.x);
          packed.v[1] = enc_f32_to_f16(fv.y);
          packed.v[2] = enc_f32_to_f16(fv.z);
          packed.v[3] = enc_f32_to_f16(fv.w);
        } else {
          if (x_gk + 0 < k) packed.v[0] = enc_f32_to_f16(xr[0]);
          if (x_gk + 1 < k) packed.v[1] = enc_f32_to_f16(xr[1]);
          if (x_gk + 2 < k) packed.v[2] = enc_f32_to_f16(xr[2]);
          if (x_gk + 3 < k) packed.v[3] = enc_f32_to_f16(xr[3]);
        }
      }
      *reinterpret_cast<enc_f16x4_t*>(&sX[r][x_c]) = packed;
    }

    // 2. Load 128x32 tile of W into sW (128-bit coalesced uint4 on F16 hot path).
    if (w_is_f32 == 0) {
      const int32_t w_gk = k0 + w_c;
#pragma unroll
      for (int32_t p = 0; p < 2; ++p) {
        const int32_t r = w_r_base + p * 64;
        const int32_t gn = col0 + r;
        if (gn < n && k_aligned8 && w_gk + 8 <= k) {
          const uint4 wv = *reinterpret_cast<const uint4*>(
              w + static_cast<int64_t>(gn) * k + w_gk);
          *reinterpret_cast<uint4*>(&sW[r][w_c]) = wv;
        } else {
          uint16_t* dst = reinterpret_cast<uint16_t*>(&sW[r][w_c]);
          const uint16_t* src = (gn < n) ? (w + static_cast<int64_t>(gn) * k + w_gk) : nullptr;
#pragma unroll
          for (int32_t j = 0; j < 8; ++j) {
            dst[j] = (src != nullptr && w_gk + j < k) ? src[j] : 0u;
          }
        }
      }
    } else {
      const int32_t w_gk = k0 + x_c;
#pragma unroll
      for (int32_t p = 0; p < 4; ++p) {
        const int32_t r = x_r_base + p * 32;
        const int32_t gn = col0 + r;
        enc_f16x4_t packed = {{static_cast<fp16_t>(0.0f), static_cast<fp16_t>(0.0f),
                               static_cast<fp16_t>(0.0f), static_cast<fp16_t>(0.0f)}};
        if (gn < n) {
          const float* wr = w_f32 + static_cast<int64_t>(gn) * k + w_gk;
          if (k_aligned4 && w_gk + 4 <= k) {
            const float4 fv = *reinterpret_cast<const float4*>(wr);
            packed.v[0] = enc_f32_to_f16(fv.x);
            packed.v[1] = enc_f32_to_f16(fv.y);
            packed.v[2] = enc_f32_to_f16(fv.z);
            packed.v[3] = enc_f32_to_f16(fv.w);
          } else {
            if (w_gk + 0 < k) packed.v[0] = enc_f32_to_f16(wr[0]);
            if (w_gk + 1 < k) packed.v[1] = enc_f32_to_f16(wr[1]);
            if (w_gk + 2 < k) packed.v[2] = enc_f32_to_f16(wr[2]);
            if (w_gk + 3 < k) packed.v[3] = enc_f32_to_f16(wr[3]);
          }
        }
        *reinterpret_cast<enc_f16x4_t*>(&sW[r][x_c]) = packed;
      }
    }

    __syncthreads();

    // 3. Hardware Wave32 FP16 WMMA compute across BK=32 (2 steps of 16, 4 WMMAs/step).
    if (row0 + wm < m) {
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
#if defined(__CUDACC__)
        enc_mma16_step(sX, wm, sW, wn, ks, lane, acc00);
        enc_mma16_step(sX, wm + 16, sW, wn, ks, lane, acc10);
        enc_mma16_step(sX, wm, sW, wn + 16, ks, lane, acc01);
        enc_mma16_step(sX, wm + 16, sW, wn + 16, ks, lane, acc11);
#else
        kps::keel::gpu_compat::fp16_vec16_t a0_frag, a1_frag, b_frag;
        const uint4 a0lo = *reinterpret_cast<const uint4*>(&sX[wm + l16][ks]);
        const uint4 a0hi = *reinterpret_cast<const uint4*>(&sX[wm + l16][ks + 8]);
        __builtin_memcpy(&a0_frag, &a0lo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&a0_frag) + 16, &a0hi, 16);

        const uint4 a1lo = *reinterpret_cast<const uint4*>(&sX[wm + 16 + l16][ks]);
        const uint4 a1hi = *reinterpret_cast<const uint4*>(&sX[wm + 16 + l16][ks + 8]);
        __builtin_memcpy(&a1_frag, &a1lo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&a1_frag) + 16, &a1hi, 16);

        const uint4 b0lo = *reinterpret_cast<const uint4*>(&sW[wn + l16][ks]);
        const uint4 b0hi = *reinterpret_cast<const uint4*>(&sW[wn + l16][ks + 8]);
        __builtin_memcpy(&b_frag, &b0lo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &b0hi, 16);
        acc00 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a0_frag, b_frag, acc00);
        acc10 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a1_frag, b_frag, acc10);

        const uint4 b1lo = *reinterpret_cast<const uint4*>(&sW[wn + 16 + l16][ks]);
        const uint4 b1hi = *reinterpret_cast<const uint4*>(&sW[wn + 16 + l16][ks + 8]);
        __builtin_memcpy(&b_frag, &b1lo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &b1hi, 16);
        acc01 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a0_frag, b_frag, acc01);
        acc11 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a1_frag, b_frag, acc11);
#endif
      }
    }

    __syncthreads();
  }

#if defined(__CUDACC__)
  enc_mma16_done(acc00, lane);
  enc_mma16_done(acc01, lane);
  enc_mma16_done(acc10, lane);
  enc_mma16_done(acc11, lane);
#endif

  // 4. FP32 bias epilogue and bounds-checked store.
  const uint16_t* b16 = reinterpret_cast<const uint16_t*>(bias);
  const int32_t gn0 = col0 + wn + l16;
  const int32_t gn1 = col0 + wn + 16 + l16;

  if (gn0 < n) {
    float bv0 = 0.0f;
    if (bias != nullptr) {
      bv0 = b_is_f16 ? enc_f16_to_f32(b16[gn0]) : bias[gn0];
    }
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t r_off = kps::keel::gpu_compat::wmma_row_off(lhi, i);
      const int32_t gr0 = row0 + wm + r_off;
      const int32_t gr1 = row0 + wm + 16 + r_off;
      if (gr0 < m) y[static_cast<int64_t>(gr0) * n + gn0] = acc00[i] + bv0;
      if (gr1 < m) y[static_cast<int64_t>(gr1) * n + gn0] = acc10[i] + bv0;
    }
  }
  if (gn1 < n) {
    float bv1 = 0.0f;
    if (bias != nullptr) {
      bv1 = b_is_f16 ? enc_f16_to_f32(b16[gn1]) : bias[gn1];
    }
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t r_off = kps::keel::gpu_compat::wmma_row_off(lhi, i);
      const int32_t gr0 = row0 + wm + r_off;
      const int32_t gr1 = row0 + wm + 16 + r_off;
      if (gr0 < m) y[static_cast<int64_t>(gr0) * n + gn1] = acc01[i] + bv1;
      if (gr1 < m) y[static_cast<int64_t>(gr1) * n + gn1] = acc11[i] + bv1;
    }
  }
}

// ---------------------------------------------------------------------------
// 5. NeoX Half-Split RoPE on fused QKV [total_tokens, 3 * n_heads * head_dim]
//    Supports packed varlen batches via optional pos_ids[t] (nullptr => pos=t).
//    Grid: (total_tokens, n_heads, 1), Block: (64, 1, 1) (supports head_dim <= 128)
// ---------------------------------------------------------------------------
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
// AMD keeps this expression exactly (its machine code must stay identical).
__device__ __forceinline__ float enc_rope_freq(float rope_theta, int32_t p, int32_t head_dim) noexcept {
  return powf(rope_theta, -2.0f * static_cast<float>(p) / static_cast<float>(head_dim));
}
#elif defined(__CUDACC__)
// Same value, correctly rounded: the exponent is formed in float as today,
// then the power is taken in double and rounded back to float. The multiply
// by the position and the cos/sin stay in float on both platforms.
__device__ __forceinline__ float enc_rope_freq(float rope_theta, int32_t p, int32_t head_dim) noexcept {
  const float exponent = -2.0f * static_cast<float>(p) / static_cast<float>(head_dim);
  return static_cast<float>(pow(static_cast<double>(rope_theta), static_cast<double>(exponent)));
}
#endif
extern "C" __global__ void enc_rope_neox_qkv_f32(
    float* __restrict__ qkv,
    const int32_t* __restrict__ pos_ids,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float rope_theta) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t half = head_dim >> 1;
  const int32_t p = static_cast<int32_t>(threadIdx.x);
  if (t >= seq_len || h >= n_heads || p >= half) return;

  const int32_t pos = (pos_ids != nullptr) ? pos_ids[t] : t;
  const int32_t hidden = n_heads * head_dim;
  const float freq = static_cast<float>(pos) * enc_rope_freq(rope_theta, p, head_dim);
  const float c = cosf(freq);
  const float s = sinf(freq);
  const int64_t base = static_cast<int64_t>(t) * (3 * hidden) + static_cast<int64_t>(h) * head_dim;

  // Apply to Q (offset 0) and K (offset hidden).
  for (int32_t part = 0; part < 2; ++part) {
    float* ptr = qkv + base + static_cast<int64_t>(part) * hidden;
    const float x0 = ptr[p];
    const float x1 = ptr[p + half];
    ptr[p] = x0 * c - x1 * s;
    ptr[p + half] = x0 * s + x1 * c;
  }
}

// ---------------------------------------------------------------------------
// 6. Tiled Bidirectional FlashAttention-Style Online-Softmax Attention
//    Supports separate Q/K/V or fused QKV, head_dim <= 128 (optimized for 64),
//    both global (swa_half_window == 0) and bidirectional SWA (|q-k| <= swa_half_window),
//    and packed varlen batches via optional (seq_offsets, blk_seq_id, blk_q_off)
//    so every WG stays 100% inside a single sequence [seq_start, seq_end) with
//    zero cross-sequence leakage and zero O(N^2) global scratch.
//    8 Wave32s per WG (BQ=8 queries sharing BK=32 K/V tiles in LDS).
//    Grid: (n_q_blocks, n_heads, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2) void enc_bidir_attn_f32(
    const float* __restrict__ q_ptr,
    const float* __restrict__ k_ptr,
    const float* __restrict__ v_ptr,
    float* __restrict__ out,
    const int32_t* __restrict__ seq_offsets,
    const int32_t* __restrict__ blk_seq_id,
    const int32_t* __restrict__ blk_q_off,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    int32_t qkv_stride,
    int32_t swa_half_window) {
  __shared__ float sK[32][128];
  __shared__ float sV[32][128];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  if (h >= n_heads) return;

  int32_t seq_start = 0;
  int32_t seq_len_local = seq_len;
  int32_t qi_local_lo = static_cast<int32_t>(blockIdx.x) * 8;
  if (seq_offsets != nullptr) {
    const int32_t b = blk_seq_id[blockIdx.x];
    seq_start = seq_offsets[b];
    seq_len_local = seq_offsets[b + 1] - seq_start;
    qi_local_lo = blk_q_off[blockIdx.x];
  }
  if (qi_local_lo >= seq_len_local) return;

  const int32_t qi_local = qi_local_lo + warp;
  const int32_t qi_global = seq_start + qi_local;
  const int32_t hidden = n_heads * head_dim;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const int64_t h_off = static_cast<int64_t>(h) * head_dim;
  const bool q_valid = (qi_local < seq_len_local);
  const bool hd64 = (head_dim <= 64);

  float qv0 = 0.0f, qv1 = 0.0f, qv2 = 0.0f, qv3 = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  if (q_valid) {
    const float* qr = q_ptr + static_cast<int64_t>(qi_global) * qkv_stride + h_off;
    if (lane < head_dim) qv0 = qr[lane];
    if (lane + 32 < head_dim) qv1 = qr[lane + 32];
    if (!hd64) {
      if (lane + 64 < head_dim) qv2 = qr[lane + 64];
      if (lane + 96 < head_dim) qv3 = qr[lane + 96];
    }
  }

  const int32_t qi_hi = (qi_local_lo + 7 < seq_len_local) ? (qi_local_lo + 7) : (seq_len_local - 1);
  const int32_t wg_k_start = (swa_half_window > 0 && qi_local_lo > swa_half_window)
                                 ? (qi_local_lo - swa_half_window)
                                 : 0;
  const int32_t wg_k_end = (swa_half_window > 0 && qi_hi + swa_half_window + 1 < seq_len_local)
                               ? (qi_hi + swa_half_window + 1)
                               : seq_len_local;

  const int32_t q_k_start = (swa_half_window > 0 && qi_local > swa_half_window)
                                ? (qi_local - swa_half_window)
                                : 0;
  const int32_t q_k_end = (swa_half_window > 0 && qi_local + swa_half_window + 1 < seq_len_local)
                              ? (qi_local + swa_half_window + 1)
                              : seq_len_local;

  float m = -1e30f;
  float l = 0.0f;

  for (int32_t kb = wg_k_start; kb < wg_k_end; kb += 32) {
    const int32_t kn = (wg_k_end - kb < 32) ? (wg_k_end - kb) : 32;

    // Cooperatively load BK=32 rows of K and V into LDS (8 warps x 4 rows/warp).
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      const int32_t r = warp * 4 + p;
      if (r < kn) {
        const int64_t kv_off = static_cast<int64_t>(seq_start + kb + r) * qkv_stride + h_off;
        const float* kr = k_ptr + kv_off;
        const float* vr = v_ptr + kv_off;
        if (lane < head_dim) {
          sK[r][lane] = kr[lane];
          sV[r][lane] = vr[lane];
        }
        if (lane + 32 < head_dim) {
          sK[r][lane + 32] = kr[lane + 32];
          sV[r][lane + 32] = vr[lane + 32];
        }
        if (!hd64) {
          if (lane + 64 < head_dim) {
            sK[r][lane + 64] = kr[lane + 64];
            sV[r][lane + 64] = vr[lane + 64];
          }
          if (lane + 96 < head_dim) {
            sK[r][lane + 96] = kr[lane + 96];
            sV[r][lane + 96] = vr[lane + 96];
          }
        }
      }
    }
    __syncthreads();

    if (q_valid) {
      float my_score = -1e30f;
      for (int32_t j = 0; j < kn; ++j) {
        const int32_t kp = kb + j;
        if (kp >= q_k_start && kp < q_k_end) {
          float dot = 0.0f;
          if (lane < head_dim) dot = fmaf(qv0, sK[j][lane], dot);
          if (lane + 32 < head_dim) dot = fmaf(qv1, sK[j][lane + 32], dot);
          if (!hd64) {
            if (lane + 64 < head_dim) dot = fmaf(qv2, sK[j][lane + 64], dot);
            if (lane + 96 < head_dim) dot = fmaf(qv3, sK[j][lane + 96], dot);
          }
          const float score = enc_wave_sum(dot) * scale;
          if (lane == j) my_score = score;
        }
      }

      const float tile_max = enc_wave_max(my_score);
      if (tile_max > -1e29f) {
        const float m_new = fmaxf(m, tile_max);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        acc0 *= alpha;
        acc1 *= alpha;
        if (!hd64) {
          acc2 *= alpha;
          acc3 *= alpha;
        }
        const float my_p = (my_score > -1e29f) ? expf(my_score - m_new) : 0.0f;
        const float tile_sum = enc_wave_sum(my_p);
        l = l * alpha + tile_sum;
        m = m_new;

        for (int32_t j = 0; j < kn; ++j) {
          const int32_t kp = kb + j;
          if (kp >= q_k_start && kp < q_k_end) {
            const float pj = __shfl(my_p, j, 32);
            if (lane < head_dim) acc0 = fmaf(pj, sV[j][lane], acc0);
            if (lane + 32 < head_dim) acc1 = fmaf(pj, sV[j][lane + 32], acc1);
            if (!hd64) {
              if (lane + 64 < head_dim) acc2 = fmaf(pj, sV[j][lane + 64], acc2);
              if (lane + 96 < head_dim) acc3 = fmaf(pj, sV[j][lane + 96], acc3);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  if (q_valid) {
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* orow = out + static_cast<int64_t>(qi_global) * hidden + h_off;
    if (lane < head_dim) orow[lane] = acc0 * inv_l;
    if (lane + 32 < head_dim) orow[lane + 32] = acc1 * inv_l;
    if (!hd64) {
      if (lane + 64 < head_dim) orow[lane + 64] = acc2 * inv_l;
      if (lane + 96 < head_dim) orow[lane + 96] = acc3 * inv_l;
    }
  }
}

// ---------------------------------------------------------------------------
// 6b. Wave32 Hardware FP16 WMMA Bidirectional FlashAttention-2 (head_dim == 64)
//     Tile: BQ=64 (4 Wave32s x 16 queries/wave), BK=32, D=64, Block=(128,1,1).
//     Uses v_wmma_f32_16x16x16_f16 for both Q*K^T and P*V with exact FP32
//     16-lane subgroup online softmax, supporting global and bidirectional
//     SWA (|q-k| <= swa_half_window) plus packed varlen block tables.
//     23.5 KB bank-conflict-free LDS, zero spills, zero scratch, __syncthreads().
//     Grid: (n_q_blocks_bq64, n_heads, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 2) void enc_bidir_attn_f32_wmma(
    const float* __restrict__ q_ptr,
    const float* __restrict__ k_ptr,
    const float* __restrict__ v_ptr,
    float* __restrict__ out,
    const int32_t* __restrict__ seq_offsets,
    const int32_t* __restrict__ blk_seq_id,
    const int32_t* __restrict__ blk_q_off,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    int32_t qkv_stride,
    int32_t swa_half_window) {
  __shared__ alignas(16) fp16_t sQ[64][72];
  __shared__ alignas(16) fp16_t sK[32][72];
  __shared__ alignas(16) fp16_t sVT[64][40];
  __shared__ alignas(16) fp16_t sP[64][40];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;   // 0..3
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  if (h >= n_heads || head_dim != 64) return;

  int32_t seq_start = 0;
  int32_t seq_len_local = seq_len;
  int32_t qi_local_lo = static_cast<int32_t>(blockIdx.x) * 64;
  if (seq_offsets != nullptr) {
    const int32_t b = blk_seq_id[blockIdx.x];
    seq_start = seq_offsets[b];
    seq_len_local = seq_offsets[b + 1] - seq_start;
    qi_local_lo = blk_q_off[blockIdx.x];
  }
  if (qi_local_lo >= seq_len_local) return;

  const int32_t hidden = n_heads * 64;
  const int64_t h_off = static_cast<int64_t>(h) * 64;
  constexpr float kScale = 0.125f;  // 1 / sqrt(64)

  // 1. Load Q[BQ=64, 64] scaled by 1/sqrt(64) into sQ (128 threads x 8 float4s).
  const int32_t ld_r_base = tid >> 4;     // 0..7
  const int32_t ld_c = (tid & 15) << 2;   // 0, 4, ..., 60
#pragma unroll
  for (int32_t p = 0; p < 8; ++p) {
    const int32_t r = ld_r_base + p * 8;
    const int32_t qr = qi_local_lo + r;
    enc_f16x4_t qpk = {{static_cast<fp16_t>(0.0f), static_cast<fp16_t>(0.0f),
                        static_cast<fp16_t>(0.0f), static_cast<fp16_t>(0.0f)}};
    if (qr < seq_len_local) {
      const float4 qf = *reinterpret_cast<const float4*>(
          q_ptr + static_cast<int64_t>(seq_start + qr) * qkv_stride + h_off + ld_c);
      qpk.v[0] = enc_f32_to_f16(qf.x * kScale);
      qpk.v[1] = enc_f32_to_f16(qf.y * kScale);
      qpk.v[2] = enc_f32_to_f16(qf.z * kScale);
      qpk.v[3] = enc_f32_to_f16(qf.w * kScale);
    }
    *reinterpret_cast<enc_f16x4_t*>(&sQ[r][ld_c]) = qpk;
  }
  __syncthreads();

  kps::keel::gpu_compat::f32_vec8_t o0 = {0, 0, 0, 0, 0, 0, 0, 0};
  kps::keel::gpu_compat::f32_vec8_t o1 = {0, 0, 0, 0, 0, 0, 0, 0};
  kps::keel::gpu_compat::f32_vec8_t o2 = {0, 0, 0, 0, 0, 0, 0, 0};
  kps::keel::gpu_compat::f32_vec8_t o3 = {0, 0, 0, 0, 0, 0, 0, 0};
  kps::keel::gpu_compat::f32_vec8_t m_row = {
      -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
  kps::keel::gpu_compat::f32_vec8_t l_row = {0, 0, 0, 0, 0, 0, 0, 0};

  const int32_t qi_hi = (qi_local_lo + 63 < seq_len_local) ? (qi_local_lo + 63) : (seq_len_local - 1);
  const int32_t wg_k_start = (swa_half_window > 0 && qi_local_lo > swa_half_window)
                                 ? (qi_local_lo - swa_half_window)
                                 : 0;
  const int32_t wg_k_end = (swa_half_window > 0 && qi_hi + swa_half_window + 1 < seq_len_local)
                               ? (qi_hi + swa_half_window + 1)
                               : seq_len_local;

  const int32_t wq_off = warp * 16;

  // 2. Stream K/V in BK=32 tiles across [wg_k_start, wg_k_end).
  for (int32_t kb = wg_k_start; kb < wg_k_end; kb += 32) {
    const int32_t kn = (wg_k_end - kb < 32) ? (wg_k_end - kb) : 32;

    // Load sK[32][64] and transposed sVT[64][32] (4 float4s/thread each).
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      const int32_t r = ld_r_base + p * 8;
      if (r < kn) {
        const int64_t kv_off = static_cast<int64_t>(seq_start + kb + r) * qkv_stride + h_off + ld_c;
        const float4 kf = *reinterpret_cast<const float4*>(k_ptr + kv_off);
        enc_f16x4_t kpk = {{enc_f32_to_f16(kf.x), enc_f32_to_f16(kf.y),
                            enc_f32_to_f16(kf.z), enc_f32_to_f16(kf.w)}};
        *reinterpret_cast<enc_f16x4_t*>(&sK[r][ld_c]) = kpk;

        const float4 vf = *reinterpret_cast<const float4*>(v_ptr + kv_off);
        sVT[ld_c + 0][r] = enc_f32_to_f16(vf.x);
        sVT[ld_c + 1][r] = enc_f32_to_f16(vf.y);
        sVT[ld_c + 2][r] = enc_f32_to_f16(vf.z);
        sVT[ld_c + 3][r] = enc_f32_to_f16(vf.w);
      } else {
        enc_f16x4_t zpk = {{static_cast<fp16_t>(0.0f), static_cast<fp16_t>(0.0f),
                            static_cast<fp16_t>(0.0f), static_cast<fp16_t>(0.0f)}};
        *reinterpret_cast<enc_f16x4_t*>(&sK[r][ld_c]) = zpk;
        sVT[ld_c + 0][r] = static_cast<fp16_t>(0.0f);
        sVT[ld_c + 1][r] = static_cast<fp16_t>(0.0f);
        sVT[ld_c + 2][r] = static_cast<fp16_t>(0.0f);
        sVT[ld_c + 3][r] = static_cast<fp16_t>(0.0f);
      }
    }
    __syncthreads();

    // 2a. S[16, 32] = Q[16, 64] @ K[32, 64]^T via 8 Wave32 FP16 WMMAs.
    kps::keel::gpu_compat::f32_vec8_t s0 = {0, 0, 0, 0, 0, 0, 0, 0};
    kps::keel::gpu_compat::f32_vec8_t s1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int32_t ks = 0; ks < 64; ks += 16) {
#if defined(__CUDACC__)
      enc_mma16_step(sQ, wq_off, sK, 0, ks, lane, s0);
      enc_mma16_step(sQ, wq_off, sK, 16, ks, lane, s1);
#else
      kps::keel::gpu_compat::fp16_vec16_t a_frag, b_frag;
      const uint4 alo = *reinterpret_cast<const uint4*>(&sQ[wq_off + l16][ks]);
      const uint4 ahi = *reinterpret_cast<const uint4*>(&sQ[wq_off + l16][ks + 8]);
      __builtin_memcpy(&a_frag, &alo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&a_frag) + 16, &ahi, 16);

      const uint4 b0lo = *reinterpret_cast<const uint4*>(&sK[l16][ks]);
      const uint4 b0hi = *reinterpret_cast<const uint4*>(&sK[l16][ks + 8]);
      __builtin_memcpy(&b_frag, &b0lo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &b0hi, 16);
      s0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a_frag, b_frag, s0);

      const uint4 b1lo = *reinterpret_cast<const uint4*>(&sK[16 + l16][ks]);
      const uint4 b1hi = *reinterpret_cast<const uint4*>(&sK[16 + l16][ks + 8]);
      __builtin_memcpy(&b_frag, &b1lo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &b1hi, 16);
      s1 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a_frag, b_frag, s1);
#endif
    }

#if defined(__CUDACC__)
    enc_mma16_done(s0, lane);
    enc_mma16_done(s1, lane);
#endif

    // 2b. Exact FP32 16-lane subgroup online softmax + mask -> sP[64][32].
    const int32_t k0 = kb + l16;
    const int32_t k1 = kb + 16 + l16;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t r_in_w = kps::keel::gpu_compat::wmma_row_off(lhi, i);
      const int32_t srow = wq_off + r_in_w;
      const int32_t qr = qi_local_lo + srow;

      const bool v0 = (k0 < wg_k_end) &&
                      (swa_half_window <= 0 ||
                       (k0 >= qr - swa_half_window && k0 <= qr + swa_half_window));
      const bool v1 = (k1 < wg_k_end) &&
                      (swa_half_window <= 0 ||
                       (k1 >= qr - swa_half_window && k1 <= qr + swa_half_window));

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
      o0[i] *= alpha;
      o1[i] *= alpha;
      o2[i] *= alpha;
      o3[i] *= alpha;

      sP[srow][l16] = static_cast<fp16_t>(p0);
      sP[srow][16 + l16] = static_cast<fp16_t>(p1);
    }
    __syncthreads();

    // 2c. O[16, 64] += P[16, 32] @ V[32, 64] via 8 Wave32 FP16 WMMAs.
#if defined(__CUDACC__)
    kps::keel::gpu_compat::f32_vec8_t t0{}, t1{}, t2{}, t3{};
#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      enc_mma16_step(sP, wq_off, sVT, 0, ks, lane, t0);
      enc_mma16_step(sP, wq_off, sVT, 16, ks, lane, t1);
      enc_mma16_step(sP, wq_off, sVT, 32, ks, lane, t2);
      enc_mma16_step(sP, wq_off, sVT, 48, ks, lane, t3);
    }
    enc_mma16_done(t0, lane);
    enc_mma16_done(t1, lane);
    enc_mma16_done(t2, lane);
    enc_mma16_done(t3, lane);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      o0[i] += t0[i];
      o1[i] += t1[i];
      o2[i] += t2[i];
      o3[i] += t3[i];
    }
#else
#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      kps::keel::gpu_compat::fp16_vec16_t p_frag, v_frag;
      const uint4 plo = *reinterpret_cast<const uint4*>(&sP[wq_off + l16][ks]);
      const uint4 phi = *reinterpret_cast<const uint4*>(&sP[wq_off + l16][ks + 8]);
      __builtin_memcpy(&p_frag, &plo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&p_frag) + 16, &phi, 16);

      const uint4 v0lo = *reinterpret_cast<const uint4*>(&sVT[0 + l16][ks]);
      const uint4 v0hi = *reinterpret_cast<const uint4*>(&sVT[0 + l16][ks + 8]);
      __builtin_memcpy(&v_frag, &v0lo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&v_frag) + 16, &v0hi, 16);
      o0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(p_frag, v_frag, o0);

      const uint4 v1lo = *reinterpret_cast<const uint4*>(&sVT[16 + l16][ks]);
      const uint4 v1hi = *reinterpret_cast<const uint4*>(&sVT[16 + l16][ks + 8]);
      __builtin_memcpy(&v_frag, &v1lo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&v_frag) + 16, &v1hi, 16);
      o1 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(p_frag, v_frag, o1);

      const uint4 v2lo = *reinterpret_cast<const uint4*>(&sVT[32 + l16][ks]);
      const uint4 v2hi = *reinterpret_cast<const uint4*>(&sVT[32 + l16][ks + 8]);
      __builtin_memcpy(&v_frag, &v2lo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&v_frag) + 16, &v2hi, 16);
      o2 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(p_frag, v_frag, o2);

      const uint4 v3lo = *reinterpret_cast<const uint4*>(&sVT[48 + l16][ks]);
      const uint4 v3hi = *reinterpret_cast<const uint4*>(&sVT[48 + l16][ks + 8]);
      __builtin_memcpy(&v_frag, &v3lo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&v_frag) + 16, &v3hi, 16);
      o3 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(p_frag, v_frag, o3);
    }
#endif
    __syncthreads();
  }

  // 3. Final normalization and coalesced FP32 output store.
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t qr_local = qi_local_lo + wq_off + kps::keel::gpu_compat::wmma_row_off(lhi, i);
    if (qr_local < seq_len_local) {
      const float inv_l = (l_row[i] > 0.0f) ? (1.0f / l_row[i]) : 0.0f;
      float* orow = out + static_cast<int64_t>(seq_start + qr_local) * hidden + h_off;
      orow[0 + l16] = o0[i] * inv_l;
      orow[16 + l16] = o1[i] * inv_l;
      orow[32 + l16] = o2[i] * inv_l;
      orow[48 + l16] = o3[i] * inv_l;
    }
  }
}

// ---------------------------------------------------------------------------
// 7. GELU in-place: tanh_approx==0 => erf exact; ==1 => tanh approx
//    Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void enc_gelu_f32(
    float* __restrict__ x, int32_t n, int32_t tanh_approx) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x * 256 + threadIdx.x);
  if (idx < n) x[idx] = enc_gelu(x[idx], tanh_approx);
}

// ---------------------------------------------------------------------------
// 8. GeGLU: out[t, d] = gelu(inp[t, d]) * inp[t, ff + d]
//    Grid: (ceil(ff / 256), seq_len, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void enc_geglu_f32(
    const float* __restrict__ inp,
    float* __restrict__ out,
    int32_t seq_len,
    int32_t ff,
    int32_t tanh_approx) {
  const int32_t t = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(blockIdx.x * 256 + threadIdx.x);
  if (t >= seq_len || d >= ff) return;
  const int64_t in_row = static_cast<int64_t>(t) * (2 * ff);
  out[static_cast<int64_t>(t) * ff + d] =
      enc_gelu(inp[in_row + d], tanh_approx) * inp[in_row + ff + d];
}

// ---------------------------------------------------------------------------
// 9. Pooling: mode==0 CLS (first token of seq), mode==1 Mean; optional L2 norm
//    Supports packed varlen batches via optional seq_offsets[B+1] (Grid.x = B).
//    Grid: (B, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void enc_pool_f32(
    const float* __restrict__ hidden_seq,
    float* __restrict__ out,
    const int32_t* __restrict__ seq_offsets,
    int32_t seq_len,
    int32_t hidden,
    int32_t mode,
    int32_t l2_norm) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  __shared__ float s_sq[8];

  const int32_t seq_start = (seq_offsets != nullptr) ? seq_offsets[b] : 0;
  const int32_t seq_end = (seq_offsets != nullptr) ? seq_offsets[b + 1] : seq_len;
  const int32_t slen = seq_end - seq_start;
  float* out_b = out + static_cast<int64_t>(b) * hidden;

  float sq = 0.0f;
  const float inv_s = (slen > 0) ? (1.0f / static_cast<float>(slen)) : 0.0f;
  for (int32_t d = tid; d < hidden; d += 256) {
    float v = 0.0f;
    if (mode == 0) {
      v = (slen > 0) ? hidden_seq[static_cast<int64_t>(seq_start) * hidden + d] : 0.0f;
    } else {
      for (int32_t t = seq_start; t < seq_end; ++t) {
        v += hidden_seq[static_cast<int64_t>(t) * hidden + d];
      }
      v *= inv_s;
    }
    out_b[d] = v;
    sq += v * v;
  }
  if (l2_norm == 0) return;
  sq = enc_wave_sum(sq);
  if (lane == 0) s_sq[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float total = (lane < 8) ? s_sq[lane] : 0.0f;
    total = enc_wave_sum(total);
    if (lane == 0) s_sq[0] = (total > 0.0f) ? rsqrtf(total) : 1.0f;
  }
  __syncthreads();
  const float inv_n = s_sq[0];
  for (int32_t d = tid; d < hidden; d += 256) out_b[d] *= inv_n;
}

// ---------------------------------------------------------------------------
// 10. Fused SPLADE Max-Pool:
//     out[b, v] = max_{t in seq_b} log(1 + max(0, dot(h[t], E[v]) + bias[v]))
//     Supports packed varlen batches via optional seq_offsets[B+1] (Grid.y = B).
//     Grid: (ceil(vocab / 8), B, 1), Block: (256, 1, 1) (1 Wave32 per vocab row)
// ---------------------------------------------------------------------------
extern "C" __global__ void enc_splade_pool_f32(
    const float* __restrict__ h,
    const uint16_t* __restrict__ embd,
    const float* __restrict__ bias,
    float* __restrict__ out,
    const int32_t* __restrict__ seq_offsets,
    int32_t seq_len,
    int32_t hidden,
    int32_t vocab_size,
    int32_t embd_is_f32,
    int32_t bias_is_f16) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t v = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  if (v >= vocab_size) return;

  const int32_t b = static_cast<int32_t>(blockIdx.y);
  const int32_t seq_start = (seq_offsets != nullptr) ? seq_offsets[b] : 0;
  const int32_t seq_end = (seq_offsets != nullptr) ? seq_offsets[b + 1] : seq_len;

  const float* embd_f32 = reinterpret_cast<const float*>(embd);
  const uint16_t* b16 = reinterpret_cast<const uint16_t*>(bias);
  const float bv = (bias != nullptr)
                       ? (bias_is_f16 ? enc_f16_to_f32(b16[v]) : bias[v])
                       : 0.0f;
  const int64_t row = static_cast<int64_t>(v) * hidden;

  float best = 0.0f;
  for (int32_t t = seq_start; t < seq_end; ++t) {
    const float* ht = h + static_cast<int64_t>(t) * hidden;
    float dot = 0.0f;
    for (int32_t d = lane; d < hidden; d += 32) {
      const float ev = embd_is_f32 ? embd_f32[row + d] : enc_f16_to_f32(embd[row + d]);
      dot = fmaf(ht[d], ev, dot);
    }
    const float logit = enc_wave_sum(dot) + bv;
    if (logit > 0.0f) {
      best = fmaxf(best, log1pf(logit));
    }
  }
  if (lane == 0) out[static_cast<int64_t>(b) * vocab_size + v] = best;
}

#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace kps::keel::encoder_kernels
