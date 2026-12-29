// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Shared Clean-Room DFlash-2 Device Kernels (AMDGPU / CUDA).
//
// Defined once and composed into both Muse Glimmer 1.5 (`muse_aql_kernels.hpp`)
// and Mistral 5 NemoChonk (`catalyst_nemochonk_kernels.hip`):
//   - k_muse_swiglu               : Fused SwiGLU on concatenated [gate | up] -> F32 + F16 + BF16
//   - k_muse_dflash_conv          : Two-tap grouped dynamic causal conv (prepare side=0 / finish side=1 + res)
//   - k_muse_dflash_qk_norm_rope  : Weighted QK-Norm + NeoX RoPE + FP16 KV write (ring or linear)
//   - k_muse_dflash_bidir_attn    : Bidirectional context-window + block-diffusion attention (AMDGPU)
//   - k_dflash2_scatter_tap       : On-GPU [M, D] F32 trunk tap scatter into [M, K_taps * D] F32 + BF16

#pragma once

#include "kps/keel/hearth_aql_kernels.hpp"

#include <cstdint>

namespace kps::keel::dflash2_kernels {

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

using hearth_kernels::dev_f16_to_f32;
using hearth_kernels::dev_f32_to_bf16_rn;
using hearth_kernels::dev_f32_to_f16;

__device__ __forceinline__ float df2_wave_sum(float v) noexcept {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
  return v;
}

__device__ __forceinline__ float df2_silu(float x) noexcept {
  return x / (1.0f + __expf(-x));
}

// ---------------------------------------------------------------------------
// 1. Fused SwiGLU on concatenated [M, 2*H] (gate[0..H-1], up[H..2*H-1]) -> f32 + f16 + bf16.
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
  const float v = df2_silu(row[c]) * row[H + c];
  const size_t idx = static_cast<size_t>(m) * H + c;
  if (out_f32) out_f32[idx] = v;
  if (out_f16) out_f16[idx] = dev_f32_to_f16(v);
  if (out_bf16) out_bf16[idx] = dev_f32_to_bf16_rn(v);
}

// ---------------------------------------------------------------------------
// 2. DFlash-2 Two-Tap Grouped Dynamic Causal Convolution (prepare side=0, finish side=1).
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
// 3. DFlash-2 Qwen3 Weighted QK-Norm + NeoX RoPE + FP16 KV Write (Context or Draft).
// If is_q != 0: normalizes Q[M, n_heads, hd] in-place with q_norm_w[hd] + RoPE(pos0 + m).
// If is_q == 0: normalizes K[M, n_kv, hd] with k_norm_w[hd] + RoPE(pos0 + m), writes K & V
//   into ring cache (swa_ring_cap > 0 -> (pos0+m)%swa_ring_cap) OR linear draft scratch (swa_ring_cap == 0).
// Grid: (n_h, M, 1), Block: 64 (for head_dim <= 128).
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
  ss = df2_wave_sum(ss);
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

#if !defined(__CUDACC__)
// ---------------------------------------------------------------------------
// 4. DFlash-2 Cross-Context + Block-Diffusion Attention (AMDGPU).
// B_blk > 0: bidirectional within block [0 .. B_blk-1].
// B_blk < 0: causal within block [0 .. m] with |B_blk| rows (zero-ABI-break sentinel).
// Grid: (n_heads, |B_blk|, 1), Block: 128.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_muse_dflash_bidir_attn(
    const float* __restrict__ q,          // [|B_blk|, n_heads * hd]
    const uint16_t* __restrict__ ctx_k,   // [swa_ring_cap, n_kv * hd]
    const uint16_t* __restrict__ ctx_v,   // [swa_ring_cap, n_kv * hd]
    const uint16_t* __restrict__ blk_k,   // [|B_blk|, n_kv * hd]
    const uint16_t* __restrict__ blk_v,   // [|B_blk|, n_kv * hd]
    float* __restrict__ out_f32,          // [|B_blk|, n_heads * hd]
    uint16_t* __restrict__ out_f16,       // nullable
    int32_t ctx_len,                      // total committed context positions
    int32_t B_blk,                        // >0 bidir, <0 causal within block
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap) {
  const bool is_causal = (B_blk < 0);
  const int32_t abs_B = is_causal ? -B_blk : B_blk;
  const int32_t qh = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (qh >= n_heads || m >= abs_B || abs_B <= 0) return;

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
    dot = df2_wave_sum(dot);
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

  // 2. Attend over draft block keys: [0 .. m] when causal, [0 .. abs_B-1] when bidirectional
  const int32_t j_end = is_causal ? (m + 1) : abs_B;
  for (int32_t j = 0; j < j_end; ++j) {
    const size_t koff = static_cast<size_t>(j) * kvdim + static_cast<size_t>(kvh) * head_dim;
    float dot = (tid < head_dim) ? (qv * dev_f16_to_f32(blk_k[koff + tid])) : 0.0f;
    dot = df2_wave_sum(dot);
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
#endif  // !defined(__CUDACC__)

// ---------------------------------------------------------------------------
// 5. On-GPU Trunk Tap Scatter: [M, D] F32 -> [M, K_taps * D] F32 + BF16 at tap_idx.
// Grid: ((D + 255) / 256, M, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_dflash2_scatter_tap(
    const float* __restrict__ src_f32,   // [M, D]
    float* __restrict__ dst_f32,         // [M, K_taps * D] (nullable)
    uint16_t* __restrict__ dst_bf16,     // [M, K_taps * D] (nullable)
    int32_t M,
    int32_t D,
    int32_t K_taps,
    int32_t tap_idx) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (c >= D || m >= M) return;
  const float v = src_f32[static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(c)];
  const size_t out_idx =
      (static_cast<size_t>(m) * static_cast<size_t>(K_taps) + static_cast<size_t>(tap_idx)) *
          static_cast<size_t>(D) +
      static_cast<size_t>(c);
  if (dst_f32) dst_f32[out_idx] = v;
  if (dst_bf16) dst_bf16[out_idx] = dev_f32_to_bf16_rn(v);
}

#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace kps::keel::dflash2_kernels
