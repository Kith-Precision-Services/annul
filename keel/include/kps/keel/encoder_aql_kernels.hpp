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

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

__device__ __forceinline__ float enc_f16_to_f32(uint16_t bits) noexcept {
  const _Float16 h = __builtin_bit_cast(_Float16, bits);
  return static_cast<float>(h);
}

__device__ __forceinline__ _Float16 enc_f32_to_f16(float v) noexcept {
  const float clamped = fmaxf(-65504.0f, fminf(65504.0f, v));
  return static_cast<_Float16>(clamped);
}

struct alignas(8) enc_f16x4_t {
  _Float16 v[4];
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
// 4a. Fast Coalesced Small-M GEMV/GEMM (M < 16 & general fallback):
//     Y[M, N] = X[M, K] * W[N, K]^T + bias[N]
//     One Wave32 per output col n, up to 4 rows per wave (reads W once/4 rows).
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

  if (w_is_f32 == 0 && (k & 3) == 0) {
    const uint2* w_u2 = reinterpret_cast<const uint2*>(w + wrow);
    const float4* x0_f4 = reinterpret_cast<const float4*>(x0);
    const float4* x1_f4 = x1 ? reinterpret_cast<const float4*>(x1) : nullptr;
    const float4* x2_f4 = x2 ? reinterpret_cast<const float4*>(x2) : nullptr;
    const float4* x3_f4 = x3 ? reinterpret_cast<const float4*>(x3) : nullptr;
    const int32_t k4 = k >> 2;
    for (int32_t j = lane; j < k4; j += 32) {
      const uint2 wpk = w_u2[j];
      const float w0 = enc_f16_to_f32(static_cast<uint16_t>(wpk.x & 0xFFFFu));
      const float w1 = enc_f16_to_f32(static_cast<uint16_t>(wpk.x >> 16u));
      const float w2 = enc_f16_to_f32(static_cast<uint16_t>(wpk.y & 0xFFFFu));
      const float w3 = enc_f16_to_f32(static_cast<uint16_t>(wpk.y >> 16u));

      const float4 v0 = x0_f4[j];
      acc0 = fmaf(v0.x, w0, fmaf(v0.y, w1, fmaf(v0.z, w2, fmaf(v0.w, w3, acc0))));
      if (x1_f4) {
        const float4 v1 = x1_f4[j];
        acc1 = fmaf(v1.x, w0, fmaf(v1.y, w1, fmaf(v1.z, w2, fmaf(v1.w, w3, acc1))));
      }
      if (x2_f4) {
        const float4 v2 = x2_f4[j];
        acc2 = fmaf(v2.x, w0, fmaf(v2.y, w1, fmaf(v2.z, w2, fmaf(v2.w, w3, acc2))));
      }
      if (x3_f4) {
        const float4 v3 = x3_f4[j];
        acc3 = fmaf(v3.x, w0, fmaf(v3.y, w1, fmaf(v3.z, w2, fmaf(v3.w, w3, acc3))));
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
      if (x1_f4) {
        const float4 v1 = x1_f4[j];
        acc1 = fmaf(v1.x, wv.x, fmaf(v1.y, wv.y, fmaf(v1.z, wv.z, fmaf(v1.w, wv.w, acc1))));
      }
      if (x2_f4) {
        const float4 v2 = x2_f4[j];
        acc2 = fmaf(v2.x, wv.x, fmaf(v2.y, wv.y, fmaf(v2.z, wv.z, fmaf(v2.w, wv.w, acc2))));
      }
      if (x3_f4) {
        const float4 v3 = x3_f4[j];
        acc3 = fmaf(v3.x, wv.x, fmaf(v3.y, wv.y, fmaf(v3.z, wv.z, fmaf(v3.w, wv.w, acc3))));
      }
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

// ---------------------------------------------------------------------------
// 4b. Wave32 Hardware FP16 WMMA Tiled GEMM (M >= 16):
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
  __shared__ _Float16 sX[64][72];
  __shared__ _Float16 sW[64][72];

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
      enc_f16x4_t packed = {{static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f),
                             static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f)}};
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
        enc_f16x4_t packed = {{static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f),
                               static_cast<_Float16>(0.0f), static_cast<_Float16>(0.0f)}};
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
        __builtin_amdgcn_sched_barrier(0);
      }
    }

    __syncthreads();
  }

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
// 5. NeoX Half-Split RoPE on fused QKV [total_tokens, 3 * n_heads * head_dim]
//    Supports packed varlen batches via optional pos_ids[t] (nullptr => pos=t).
//    Grid: (total_tokens, n_heads, 1), Block: (64, 1, 1) (supports head_dim <= 128)
// ---------------------------------------------------------------------------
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
  const float freq = static_cast<float>(pos) *
                     powf(rope_theta, -2.0f * static_cast<float>(p) / static_cast<float>(head_dim));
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

#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

}  // namespace kps::keel::encoder_kernels
