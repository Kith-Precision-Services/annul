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
//    Grid: (seq_len, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void enc_embed_gather_f16_f32(
    const int32_t* __restrict__ ids,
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
  const float* tok_f32 = reinterpret_cast<const float*>(tok_embd);
  const uint16_t* pos_f16 = reinterpret_cast<const uint16_t*>(pos_embd);
  const uint16_t* type_f16 = reinterpret_cast<const uint16_t*>(type_embd);
  const int64_t row_tok = static_cast<int64_t>(id) * hidden;
  const int64_t row_pos = static_cast<int64_t>(t) * hidden;

  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < hidden; d += 256) {
    float v = tok_is_f32 ? tok_f32[row_tok + d] : enc_f16_to_f32(tok_embd[row_tok + d]);
    if (pos_embd != nullptr) {
      v += pos_is_f16 ? enc_f16_to_f32(pos_f16[row_pos + d]) : pos_embd[row_pos + d];
    }
    if (type_embd != nullptr) {
      v += type_is_f16 ? enc_f16_to_f32(type_f16[d]) : type_embd[d];
    }
    out[row_pos + d] = v;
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
// 4. Tiled GEMM: Y[M, N] = X[M, K] * W[N, K]^T + bias[N]
//    W is F16 (w_is_f32==0) or F32 (w_is_f32==1), row-major [N, K].
//    Grid: (ceil(N/32), ceil(M/32), 1), Block: (16, 16, 1) -> 2x2 output/thread
// ---------------------------------------------------------------------------
extern "C" __global__ void enc_gemm_f16_f32(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int32_t m,
    int32_t k,
    int32_t n,
    int32_t w_is_f32,
    int32_t b_is_f16) {
  __shared__ float s_x[32][33];
  __shared__ float s_w[32][33];

  const int32_t tx = static_cast<int32_t>(threadIdx.x);  // 0..15
  const int32_t ty = static_cast<int32_t>(threadIdx.y);  // 0..15
  const int32_t tid = ty * 16 + tx;                      // 0..255
  const int32_t row0 = static_cast<int32_t>(blockIdx.y) * 32;
  const int32_t col0 = static_cast<int32_t>(blockIdx.x) * 32;

  const float* w_f32 = reinterpret_cast<const float*>(w);
  float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

  for (int32_t k0 = 0; k0 < k; k0 += 32) {
    // Load 32x32 tiles (4 elements per thread).
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      const int32_t idx = tid + i * 256;
      const int32_t r = idx >> 5;
      const int32_t c = idx & 31;
      const int32_t gr = row0 + r;
      const int32_t gk = k0 + c;
      s_x[r][c] = (gr < m && gk < k) ? x[static_cast<int64_t>(gr) * k + gk] : 0.0f;
      const int32_t gn = col0 + r;
      float wv = 0.0f;
      if (gn < n && gk < k) {
        const int64_t woff = static_cast<int64_t>(gn) * k + gk;
        wv = w_is_f32 ? w_f32[woff] : enc_f16_to_f32(w[woff]);
      }
      s_w[r][c] = wv;
    }
    __syncthreads();

    const int32_t r_a = ty * 2;
    const int32_t c_b = tx * 2;
#pragma unroll
    for (int32_t kk = 0; kk < 32; ++kk) {
      const float x0 = s_x[r_a + 0][kk];
      const float x1 = s_x[r_a + 1][kk];
      const float w0 = s_w[c_b + 0][kk];
      const float w1 = s_w[c_b + 1][kk];
      acc00 = fmaf(x0, w0, acc00);
      acc01 = fmaf(x0, w1, acc01);
      acc10 = fmaf(x1, w0, acc10);
      acc11 = fmaf(x1, w1, acc11);
    }
    __syncthreads();
  }

  const uint16_t* b16 = reinterpret_cast<const uint16_t*>(bias);
  auto store = [&](int32_t dr, int32_t dc, float val) {
    const int32_t gr = row0 + ty * 2 + dr;
    const int32_t gn = col0 + tx * 2 + dc;
    if (gr < m && gn < n) {
      if (bias != nullptr) {
        val += b_is_f16 ? enc_f16_to_f32(b16[gn]) : bias[gn];
      }
      y[static_cast<int64_t>(gr) * n + gn] = val;
    }
  };
  store(0, 0, acc00);
  store(0, 1, acc01);
  store(1, 0, acc10);
  store(1, 1, acc11);
}

// ---------------------------------------------------------------------------
// 5. NeoX Half-Split RoPE on fused QKV [seq, 3 * n_heads * head_dim]
//    Grid: (seq_len, n_heads, 1), Block: (64, 1, 1) (supports head_dim <= 128)
// ---------------------------------------------------------------------------
extern "C" __global__ void enc_rope_neox_qkv_f32(
    float* __restrict__ qkv,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float rope_theta) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t half = head_dim >> 1;
  const int32_t p = static_cast<int32_t>(threadIdx.x);
  if (t >= seq_len || h >= n_heads || p >= half) return;

  const int32_t hidden = n_heads * head_dim;
  const float freq = static_cast<float>(t) *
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
// 6. Bidirectional Online-Softmax Attention (supports separate Q/K/V or fused QKV)
//    One Wave32 per (query_pos, head). Supports head_dim <= 128 (4 regs/lane).
//    swa_half_window == 0 => full bidirectional; > 0 => |q - k| <= swa_half_window.
//    Grid: (seq_len, n_heads, 1), Block: (32, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void enc_bidir_attn_f32(
    const float* __restrict__ q_ptr,
    const float* __restrict__ k_ptr,
    const float* __restrict__ v_ptr,
    float* __restrict__ out,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    int32_t qkv_stride,
    int32_t swa_half_window) {
  const int32_t qi = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (qi >= seq_len || h >= n_heads) return;

  const int32_t hidden = n_heads * head_dim;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const int64_t h_off = static_cast<int64_t>(h) * head_dim;
  const float* qr = q_ptr + static_cast<int64_t>(qi) * qkv_stride + h_off;

  float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t d = lane + i * 32;
    if (d < head_dim) qv[i] = qr[d];
  }

  const int32_t k_start = (swa_half_window > 0 && qi > swa_half_window)
                              ? (qi - swa_half_window)
                              : 0;
  const int32_t k_end = (swa_half_window > 0 && qi + swa_half_window + 1 < seq_len)
                            ? (qi + swa_half_window + 1)
                            : seq_len;

  float m = -1e30f;
  float l = 0.0f;
  for (int32_t ki = k_start; ki < k_end; ++ki) {
    const float* kr = k_ptr + static_cast<int64_t>(ki) * qkv_stride + h_off;
    const float* vr = v_ptr + static_cast<int64_t>(ki) * qkv_stride + h_off;
    float dot = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      const int32_t d = lane + i * 32;
      if (d < head_dim) dot = fmaf(qv[i], kr[d], dot);
    }
    const float score = enc_wave_sum(dot) * scale;
    const float m_new = fmaxf(m, score);
    const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
    const float p = expf(score - m_new);
    l = l * alpha + p;
    m = m_new;
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      const int32_t d = lane + i * 32;
      if (d < head_dim) acc[i] = acc[i] * alpha + p * vr[d];
    }
  }

  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  float* orow = out + static_cast<int64_t>(qi) * hidden + h_off;
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t d = lane + i * 32;
    if (d < head_dim) orow[d] = acc[i] * inv_l;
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
// 9. Pooling: mode==0 CLS (row 0), mode==1 Mean; optional L2 normalize
//    Grid: (1, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void enc_pool_f32(
    const float* __restrict__ hidden_seq,
    float* __restrict__ out,
    int32_t seq_len,
    int32_t hidden,
    int32_t mode,
    int32_t l2_norm) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  __shared__ float s_sq[8];

  float sq = 0.0f;
  const float inv_s = (seq_len > 0) ? (1.0f / static_cast<float>(seq_len)) : 0.0f;
  for (int32_t d = tid; d < hidden; d += 256) {
    float v = 0.0f;
    if (mode == 0) {
      v = hidden_seq[d];
    } else {
      for (int32_t t = 0; t < seq_len; ++t) v += hidden_seq[static_cast<int64_t>(t) * hidden + d];
      v *= inv_s;
    }
    out[d] = v;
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
  for (int32_t d = tid; d < hidden; d += 256) out[d] *= inv_n;
}

// ---------------------------------------------------------------------------
// 10. Fused SPLADE Max-Pool:
//     out[v] = max_{t in 0..seq} log(1 + max(0, dot(h[t], E[v]) + bias[v]))
//     Avoids materializing a [seq, vocab] buffer!
//     Grid: (ceil(vocab / 8), 1, 1), Block: (256, 1, 1) (1 Wave32 per vocab row)
// ---------------------------------------------------------------------------
extern "C" __global__ void enc_splade_pool_f32(
    const float* __restrict__ h,
    const uint16_t* __restrict__ embd,
    const float* __restrict__ bias,
    float* __restrict__ out,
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

  const float* embd_f32 = reinterpret_cast<const float*>(embd);
  const uint16_t* b16 = reinterpret_cast<const uint16_t*>(bias);
  const float bv = (bias != nullptr)
                       ? (bias_is_f16 ? enc_f16_to_f32(b16[v]) : bias[v])
                       : 0.0f;
  const int64_t row = static_cast<int64_t>(v) * hidden;

  float best = 0.0f;
  for (int32_t t = 0; t < seq_len; ++t) {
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
  if (lane == 0) out[v] = best;
}

#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

}  // namespace kps::keel::encoder_kernels
