// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Offline AMDGPU (gfx1151 / gfx1201) Muse Glimmer 1.5
// Vision Tower Kernels (ViT-G/14 Perception Encoder + Pixel Shuffle + Adapter).
//
// Included by catalyst_muse_kernels.hip after muse_aql_kernels.hpp so all
// hearth_kernels BF16 helpers and gpu_compat::wmma_f32_16x16x16_bf16 are reused.

#pragma once

#include <cmath>
#include <cstdint>

namespace kps::keel::muse_vision_kernels {

using kps::keel::gpu_compat::bf16_vec16_t;
using kps::keel::gpu_compat::f32_vec8_t;
using kps::keel::hearth_kernels::dev_bf16_to_f32;
using kps::keel::hearth_kernels::dev_f16_to_f32;
using kps::keel::hearth_kernels::dev_f32_to_bf16_rn;
using kps::keel::hearth_kernels::dev_ld_bf16_frag16;
using kps::keel::hearth_kernels::dev_ld_u16;

__device__ __forceinline__ float vis_gelu_exact(float x) noexcept {
  // Exact erf GELU matching PyTorch ACT2FN["gelu"] (tanh-free).
  // Clamp huge magnitude to prevent NaN in erff on strict IEEE paths.
  if (x > 10.0f) return x;
  if (x < -10.0f) return 0.0f;
  return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float vis_gelu_tanh(float x) noexcept {
  // PyTorch tanh-approximated GELU matching Qwen4 ViT ACT2FN["gelu_pytorch_tanh"].
  if (x > 10.0f) return x;
  if (x < -10.0f) return 0.0f;
  const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float vis_wave_sum(float v) noexcept {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
  return v;
}

__device__ __forceinline__ float vis_wave_max(float v) noexcept {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
  return v;
}

// ---------------------------------------------------------------------------
// 1. Wave32 BF16xBF16 -> FP32 WMMA 64x64 GEMM (arbitrary K, tail-safe M/N/K).
//    Supports optional BF16 bias, exact GELU epilogue, residual add into out_f32,
//    and optional BF16 direct output (avoiding FP32 DRAM roundtrips).
//    Grid: (ceil(N / 64), ceil(M / 64), 1), Block: 128 (2x2 waves, each 32x32).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) k_muse_vis_bf16_wmma64(
    const uint16_t* __restrict__ X_bf16,    // [M, K]
    const uint16_t* __restrict__ W_bf16,    // [N, K] (PyTorch Linear layout)
    const uint16_t* __restrict__ bias_bf16, // [N] or null
    float* __restrict__ out_f32,            // [M, N] or null
    uint16_t* __restrict__ out_bf16,        // [M, N] or null
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual,
    int32_t act_gelu) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  if (tile_n >= N || tile_m >= M) return;

  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;
  const int32_t nblk = (K + 31) >> 5;

  // Stride 40 BF16s (80 bytes) prevents LDS bank conflicts across 32 lanes.
  __shared__ uint16_t sA[64][40];
  __shared__ uint16_t sB[64][40];

  f32_vec8_t acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
  }

  const int32_t load_row = tid >> 1;  // 0..63
  const int32_t load_half = tid & 1;  // 0..1 (16 BF16s each)
  const int32_t g_m = tile_m + load_row;
  const int32_t g_n = tile_n + load_row;

  for (int32_t blk = 0; blk < nblk; ++blk) {
    const int32_t k0 = blk << 5;
    const int32_t kc = k0 + load_half * 16;
    uint4* da = reinterpret_cast<uint4*>(&sA[load_row][load_half * 16]);
    uint4* db = reinterpret_cast<uint4*>(&sB[load_row][load_half * 16]);

    if (kc + 16 <= K) {
      if (g_m < M) {
        const uint4* xp = reinterpret_cast<const uint4*>(
            X_bf16 + static_cast<size_t>(g_m) * static_cast<size_t>(K) + kc);
        da[0] = xp[0];
        da[1] = xp[1];
      } else {
        da[0] = make_uint4(0u, 0u, 0u, 0u);
        da[1] = make_uint4(0u, 0u, 0u, 0u);
      }
      if (g_n < N) {
        const uint4* wp = reinterpret_cast<const uint4*>(
            W_bf16 + static_cast<size_t>(g_n) * static_cast<size_t>(K) + kc);
        db[0] = wp[0];
        db[1] = wp[1];
      } else {
        db[0] = make_uint4(0u, 0u, 0u, 0u);
        db[1] = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      uint16_t* da16 = &sA[load_row][load_half * 16];
      uint16_t* db16 = &sB[load_row][load_half * 16];
      const uint16_t* xrow = (g_m < M) ? (X_bf16 + static_cast<size_t>(g_m) * static_cast<size_t>(K)) : nullptr;
      const uint16_t* wrow = (g_n < N) ? (W_bf16 + static_cast<size_t>(g_n) * static_cast<size_t>(K)) : nullptr;
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const int32_t k = kc + c;
        da16[c] = (xrow && k < K) ? xrow[k] : 0u;
        db16[c] = (wrow && k < K) ? wrow[k] : 0u;
      }
    }
    __syncthreads();

#if defined(__CUDACC__)
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int32_t ko = ks * 16;
      kps::keel::gpu_compat::AmpereFragA a_frag[2];
      kps::keel::gpu_compat::AmpereFragB b_frag[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        a_frag[i] = kps::keel::gpu_compat::ld_ampere_a_strided(&sA[0][0], 40, wm + i * 16, ko, lane);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        b_frag[j] = kps::keel::gpu_compat::ld_ampere_b_strided(&sB[0][0], 40, wn + j * 16, ko, lane);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(a_frag[i], b_frag[j], acc[i][j]);
        }
      }
    }
#else
    const int32_t l16 = lane & 15;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int32_t ko = ks * 16;
      bf16_vec16_t a_frag[2];
      bf16_vec16_t b_frag[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) a_frag[i] = dev_ld_bf16_frag16(&sA[wm + i * 16 + l16][ko]);
#pragma unroll
      for (int j = 0; j < 2; ++j) b_frag[j] = dev_ld_bf16_frag16(&sB[wn + j * 16 + l16][ko]);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          acc[i][j] = kps::keel::gpu_compat::wmma_f32_16x16x16_bf16(a_frag[i], b_frag[j], acc[i][j]);
        }
      }
    }
#endif
    __syncthreads();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int32_t out_m = tile_m + wm + i * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, k);
        const int32_t out_n = tile_n + wn + j * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, k);
        if (out_m < M && out_n < N) {
          const float bv = bias_bf16 ? dev_bf16_to_f32(bias_bf16[out_n]) : 0.0f;
          const size_t idx = static_cast<size_t>(out_m) * static_cast<size_t>(N) + out_n;
          float v = acc[i][j][k] + bv;
          if (act_gelu == 1) v = vis_gelu_exact(v);
          else if (act_gelu == 2) v = vis_gelu_tanh(v);
          if (out_f32) {
            const float res = add_residual ? (out_f32[idx] + v) : v;
            out_f32[idx] = res;
            if (out_bf16) out_bf16[idx] = dev_f32_to_bf16_rn(res);
          } else if (out_bf16) {
            out_bf16[idx] = dev_f32_to_bf16_rn(v);
          }
        }
      }
    }
  }
#else
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int32_t out_n = tile_n + wn + j * 16 + l16;
      if (out_n >= N) continue;
      const float bv = bias_bf16 ? dev_bf16_to_f32(bias_bf16[out_n]) : 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int32_t out_m = tile_m + wm + i * 16 + kps::keel::gpu_compat::wmma_row_off(lhi, k);
        if (out_m < M) {
          const size_t idx = static_cast<size_t>(out_m) * static_cast<size_t>(N) + out_n;
          float v = acc[i][j][k] + bv;
          if (act_gelu == 1) v = vis_gelu_exact(v);
          else if (act_gelu == 2) v = vis_gelu_tanh(v);
          if (out_f32) {
            const float res = add_residual ? (out_f32[idx] + v) : v;
            out_f32[idx] = res;
            if (out_bf16) out_bf16[idx] = dev_f32_to_bf16_rn(res);
          } else if (out_bf16) {
            out_bf16[idx] = dev_f32_to_bf16_rn(v);
          }
        }
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 2. Patch Embed + Bilinear Pos Table + ln_pre + Window-Index Gather.
//    Reads raster patch embeddings [S, D], adds 4-tap bilinear pos table,
//    writes FP32 residual hidden_win[dst, :] and BF16 norm_win[dst, :] where
//    orig = window_index[dst].
//    Grid: (S, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_vis_pos_ln_gather_bf16(
    const float* __restrict__ patch_f32,     // [S, D]
    const uint16_t* __restrict__ pos_table,  // [pos_table_rows, D] BF16
    const int32_t* __restrict__ pos_idx,     // [S * 4]
    const float* __restrict__ pos_w,         // [S * 4]
    const int32_t* __restrict__ win_idx,     // [S]
    const uint16_t* __restrict__ ln_w,       // [D] BF16
    const uint16_t* __restrict__ ln_b,       // [D] BF16
    float* __restrict__ out_h_f32,           // [S, D]
    uint16_t* __restrict__ out_norm_bf16,    // [S, D]
    int32_t S,
    int32_t D,
    float eps) {
  const int32_t dst = static_cast<int32_t>(blockIdx.x);
  if (dst >= S) return;
  const int32_t orig = win_idx[dst];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  const float* prow = patch_f32 + static_cast<size_t>(orig) * static_cast<size_t>(D);
  float* hrow = out_h_f32 + static_cast<size_t>(dst) * static_cast<size_t>(D);
  uint16_t* nrow = out_norm_bf16 + static_cast<size_t>(dst) * static_cast<size_t>(D);
  const int32_t i0 = pos_idx[orig * 4 + 0];
  const int32_t i1 = pos_idx[orig * 4 + 1];
  const int32_t i2 = pos_idx[orig * 4 + 2];
  const int32_t i3 = pos_idx[orig * 4 + 3];
  const float w0 = pos_w[orig * 4 + 0];
  const float w1 = pos_w[orig * 4 + 1];
  const float w2 = pos_w[orig * 4 + 2];
  const float w3 = pos_w[orig * 4 + 3];

  const uint16_t* p0 = pos_table + static_cast<size_t>(i0) * static_cast<size_t>(D);
  const uint16_t* p1 = pos_table + static_cast<size_t>(i1) * static_cast<size_t>(D);
  const uint16_t* p2 = pos_table + static_cast<size_t>(i2) * static_cast<size_t>(D);
  const uint16_t* p3 = pos_table + static_cast<size_t>(i3) * static_cast<size_t>(D);

  __shared__ float s_sum[8];
  __shared__ float s_sq[8];

  float local_sum = 0.0f;
  float local_sq = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float pe = w0 * dev_bf16_to_f32(p0[c]) + w1 * dev_bf16_to_f32(p1[c]) +
                     w2 * dev_bf16_to_f32(p2[c]) + w3 * dev_bf16_to_f32(p3[c]);
    const float x = prow[c] + pe;
    hrow[c] = x;
    local_sum += x;
    local_sq = fmaf(x, x, local_sq);
  }
  local_sum = vis_wave_sum(local_sum);
  local_sq = vis_wave_sum(local_sq);
  if (lane == 0) {
    s_sum[wave] = local_sum;
    s_sq[wave] = local_sq;
  }
  __syncthreads();

  float total_sum = 0.0f, total_sq = 0.0f;
  if (wave == 0) {
    total_sum = vis_wave_sum(lane < 8 ? s_sum[lane] : 0.0f);
    total_sq = vis_wave_sum(lane < 8 ? s_sq[lane] : 0.0f);
    if (lane == 0) {
      const float mean = total_sum / static_cast<float>(D);
      const float var = fmaxf(0.0f, total_sq / static_cast<float>(D) - mean * mean);
      s_sum[0] = mean;
      s_sq[0] = rsqrtf(var + eps);
    }
  }
  __syncthreads();

  const float mean = s_sum[0];
  const float inv_std = s_sq[0];
  for (int32_t c = tid; c < D; c += 256) {
    const float xn = (hrow[c] - mean) * inv_std;
    const float y = xn * dev_bf16_to_f32(ln_w[c]) + dev_bf16_to_f32(ln_b[c]);
    nrow[c] = dev_f32_to_bf16_rn(y);
  }
}

// ---------------------------------------------------------------------------
// 3. Row-wise LayerNorm (with weight + bias) outputting BF16 directly.
//    Grid: (S, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_vis_layernorm_bf16(
    const float* __restrict__ in_f32,
    const uint16_t* __restrict__ ln_w,
    const uint16_t* __restrict__ ln_b,
    uint16_t* __restrict__ out_bf16,
    int32_t S,
    int32_t D,
    float eps) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (r >= S) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float* xrow = in_f32 + static_cast<size_t>(r) * static_cast<size_t>(D);
  uint16_t* yrow = out_bf16 + static_cast<size_t>(r) * static_cast<size_t>(D);

  __shared__ float s_sum[8];
  __shared__ float s_sq[8];

  float local_sum = 0.0f;
  float local_sq = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float x = xrow[c];
    local_sum += x;
    local_sq = fmaf(x, x, local_sq);
  }
  local_sum = vis_wave_sum(local_sum);
  local_sq = vis_wave_sum(local_sq);
  if (lane == 0) {
    s_sum[wave] = local_sum;
    s_sq[wave] = local_sq;
  }
  __syncthreads();

  if (wave == 0) {
    const float total_sum = vis_wave_sum(lane < 8 ? s_sum[lane] : 0.0f);
    const float total_sq = vis_wave_sum(lane < 8 ? s_sq[lane] : 0.0f);
    if (lane == 0) {
      const float mean = total_sum / static_cast<float>(D);
      const float var = fmaxf(0.0f, total_sq / static_cast<float>(D) - mean * mean);
      s_sum[0] = mean;
      s_sq[0] = rsqrtf(var + eps);
    }
  }
  __syncthreads();

  const float mean = s_sum[0];
  const float inv_std = s_sq[0];
  for (int32_t c = tid; c < D; c += 256) {
    const float xn = (xrow[c] - mean) * inv_std;
    yrow[c] = dev_f32_to_bf16_rn(xn * dev_bf16_to_f32(ln_w[c]) + dev_bf16_to_f32(ln_b[c]));
  }
}

// ---------------------------------------------------------------------------
// 4. In-place 2D Axial RoPE on Vision Q and K ([S, H * head_dim]).
//    Uses rotate_half(x) = [-x[hd/2..hd-1], x[0..hd/2-1]].
//    Grid: (S, H, 1), Block: 64 (covers half_hd = 48).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(64) k_muse_vis_rope2d_f32(
    float* __restrict__ q_f32,
    float* __restrict__ k_f32,
    const float* __restrict__ cos_tbl,  // [S, head_dim]
    const float* __restrict__ sin_tbl,  // [S, head_dim]
    int32_t S,
    int32_t H,
    int32_t head_dim) {
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  const int32_t half_hd = head_dim >> 1;
  if (s >= S || h >= H || d >= half_hd) return;

  const size_t base = (static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(h)) *
                      static_cast<size_t>(head_dim);
  const size_t cb = static_cast<size_t>(s) * static_cast<size_t>(head_dim);
  const float c0 = cos_tbl[cb + d];
  const float s0 = sin_tbl[cb + d];
  const float c1 = cos_tbl[cb + d + half_hd];
  const float s1 = sin_tbl[cb + d + half_hd];

  const float q0 = q_f32[base + d];
  const float q1 = q_f32[base + d + half_hd];
  q_f32[base + d] = q0 * c0 - q1 * s0;
  q_f32[base + d + half_hd] = q1 * c1 + q0 * s1;

  const float k0 = k_f32[base + d];
  const float k1 = k_f32[base + d + half_hd];
  k_f32[base + d] = k0 * c0 - k1 * s0;
  k_f32[base + d + half_hd] = k1 * c1 + k0 * s1;
}

// ---------------------------------------------------------------------------
// 5. Bidirectional Multi-Segment Online-Softmax FlashAttention.
//    Supports head_dim <= 96 (covers Biweave Qwen4 ViT head_dim=72 and Muse ViT-G/14 head_dim=96).
//    - CUDA (__CUDACC__): Native Ampere+ BF16 Tensor Core FlashAttention-2
//      (Br=64, Bc=32, 4 warps x 16 Q-rows, zero-shuffle mma.sync.m16n8k16 for QK^T and PV,
//      FP32 online softmax & O-accumulation). Grid: (ceil(max_seg_len / 64), n_heads, n_segs), Block: 128.
//    - AMD HIP: FP32 online softmax (Br=4, Bc=32). Grid: (ceil(max_seg_len / 4), n_heads, n_segs), Block: 128.
// ---------------------------------------------------------------------------
#if defined(__CUDACC__)
__device__ __forceinline__ uint32_t vis_pack_bf16x2(float a, float b) noexcept {
  const uint32_t lo = static_cast<uint32_t>(dev_f32_to_bf16_rn(a));
  const uint32_t hi = static_cast<uint32_t>(dev_f32_to_bf16_rn(b));
  return lo | (hi << 16u);
}

__device__ __forceinline__ float vis_quad_max(float v) noexcept {
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
  return v;
}

__device__ __forceinline__ float vis_quad_sum(float v) noexcept {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  return v;
}
#endif

extern "C" __global__ void __launch_bounds__(128) k_muse_vis_attn_f32(
    const float* __restrict__ q_f32,       // [S, H * hd]
    const float* __restrict__ k_f32,       // [S, H * hd]
    const float* __restrict__ v_f32,       // [S, H * hd]
    const int32_t* __restrict__ cu_lens,   // [n_segs + 1]
    uint16_t* __restrict__ out_bf16,       // [S, H * hd]
    int32_t H,
    int32_t head_dim,
    int32_t n_segs,
    float scale) {
  const int32_t seg = static_cast<int32_t>(blockIdx.z);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  if (seg >= n_segs || h >= H) return;

  const int32_t seg_start = cu_lens[seg];
  const int32_t seg_end = cu_lens[seg + 1];
  const int32_t seg_len = seg_end - seg_start;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_stride = H * head_dim;
  const int32_t h_off = h * head_dim;

#if defined(__CUDACC__)
  const int32_t q_block_base = static_cast<int32_t>(blockIdx.x) * 64;
  if (q_block_base >= seg_len) return;

  const int32_t q_warp_base = q_block_base + wave * 16;
  const int32_t gid = lane >> 2;
  const int32_t t4 = lane & 3;
  const int32_t r_lo = q_warp_base + gid;
  const int32_t r_hi = q_warp_base + gid + 8;
  const int32_t n_hd16 = (head_dim + 15) >> 4;
  const int32_t n_hd_pad = n_hd16 << 4;

  // Load 16x(n_hd16*16) scaled Q tile directly into Ampere MMA A-fragments (zero SMEM).
  kps::keel::gpu_compat::AmpereFragA q_frag[6];
  f32_vec8_t o_acc[6];
#pragma unroll
  for (int c = 0; c < 6; ++c) {
    o_acc[c] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (c < n_hd16) {
      const int32_t d0 = c * 16 + (t4 << 1);
      const int32_t d1 = d0 + 1;
      const int32_t d2 = d0 + 8;
      const int32_t d3 = d0 + 9;
      const float* qp_lo = (r_lo < seg_len)
                               ? (q_f32 + static_cast<size_t>(seg_start + r_lo) * row_stride + h_off)
                               : nullptr;
      const float* qp_hi = (r_hi < seg_len)
                               ? (q_f32 + static_cast<size_t>(seg_start + r_hi) * row_stride + h_off)
                               : nullptr;
      auto ldq = [&](const float* p, int32_t d) noexcept -> float {
        return (p && d < head_dim) ? (p[d] * scale) : 0.0f;
      };
      q_frag[c].r0 = vis_pack_bf16x2(ldq(qp_lo, d0), ldq(qp_lo, d1));
      q_frag[c].r1 = vis_pack_bf16x2(ldq(qp_hi, d0), ldq(qp_hi, d1));
      q_frag[c].r2 = vis_pack_bf16x2(ldq(qp_lo, d2), ldq(qp_lo, d3));
      q_frag[c].r3 = vis_pack_bf16x2(ldq(qp_hi, d2), ldq(qp_hi, d3));
    } else {
      q_frag[c] = {0u, 0u, 0u, 0u};
    }
  }

  float m_lo = -1e30f;
  float l_lo = 0.0f;
  float m_hi = -1e30f;
  float l_hi = 0.0f;

  // 14,336 B shared memory total (zero bank conflicts on both sK and transposed sVt).
  __shared__ uint16_t sK[32][104];
  __shared__ uint16_t sVt[96][40];

  const int32_t c0_0 = (t4 << 1);
  const int32_t c0_1 = c0_0 + 1;
  const int32_t c0_4 = c0_0 + 8;
  const int32_t c0_5 = c0_0 + 9;
  const int32_t c1_0 = c0_0 + 16;
  const int32_t c1_1 = c0_0 + 17;
  const int32_t c1_4 = c0_0 + 24;
  const int32_t c1_5 = c0_0 + 25;

  for (int32_t k0 = 0; k0 < seg_len; k0 += 32) {
    const int32_t k_cnt = min(32, seg_len - k0);
    for (int32_t r = wave; r < 32; r += 4) {
      const bool valid_r = (r < k_cnt);
      const size_t goff = valid_r
                              ? (static_cast<size_t>(seg_start + k0 + r) * row_stride + h_off)
                              : 0u;
      for (int32_t d = lane; d < n_hd_pad; d += 32) {
        const uint16_t kv = (valid_r && d < head_dim) ? dev_f32_to_bf16_rn(k_f32[goff + d]) : 0u;
        const uint16_t vv = (valid_r && d < head_dim) ? dev_f32_to_bf16_rn(v_f32[goff + d]) : 0u;
        sK[r][d] = kv;
        sVt[d][r] = vv;
      }
    }
    __syncthreads();

    if (q_warp_base < seg_len) {
      f32_vec8_t s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      f32_vec8_t s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int c = 0; c < 6; ++c) {
        if (c < n_hd16) {
          const auto kb0 = kps::keel::gpu_compat::ld_ampere_b_strided(&sK[0][0], 104, 0, c * 16, lane);
          const auto kb1 = kps::keel::gpu_compat::ld_ampere_b_strided(&sK[0][0], 104, 16, c * 16, lane);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(q_frag[c], kb0, s0);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(q_frag[c], kb1, s1);
        }
      }

      if (k_cnt < 32) {
        if (c0_0 >= k_cnt) { s0.v[0] = -1e30f; s0.v[2] = -1e30f; }
        if (c0_1 >= k_cnt) { s0.v[1] = -1e30f; s0.v[3] = -1e30f; }
        if (c0_4 >= k_cnt) { s0.v[4] = -1e30f; s0.v[6] = -1e30f; }
        if (c0_5 >= k_cnt) { s0.v[5] = -1e30f; s0.v[7] = -1e30f; }
        if (c1_0 >= k_cnt) { s1.v[0] = -1e30f; s1.v[2] = -1e30f; }
        if (c1_1 >= k_cnt) { s1.v[1] = -1e30f; s1.v[3] = -1e30f; }
        if (c1_4 >= k_cnt) { s1.v[4] = -1e30f; s1.v[6] = -1e30f; }
        if (c1_5 >= k_cnt) { s1.v[5] = -1e30f; s1.v[7] = -1e30f; }
      }

      float tmax_lo = fmaxf(fmaxf(fmaxf(s0.v[0], s0.v[1]), fmaxf(s0.v[4], s0.v[5])),
                            fmaxf(fmaxf(s1.v[0], s1.v[1]), fmaxf(s1.v[4], s1.v[5])));
      float tmax_hi = fmaxf(fmaxf(fmaxf(s0.v[2], s0.v[3]), fmaxf(s0.v[6], s0.v[7])),
                            fmaxf(fmaxf(s1.v[2], s1.v[3]), fmaxf(s1.v[6], s1.v[7])));
      tmax_lo = vis_quad_max(tmax_lo);
      tmax_hi = vis_quad_max(tmax_hi);

      const float m_new_lo = fmaxf(m_lo, tmax_lo);
      const float m_new_hi = fmaxf(m_hi, tmax_hi);
      const float alpha_lo = expf(m_lo - m_new_lo);
      const float alpha_hi = expf(m_hi - m_new_hi);

#pragma unroll
      for (int c = 0; c < 6; ++c) {
        if (c < n_hd16) {
          o_acc[c].v[0] *= alpha_lo;
          o_acc[c].v[1] *= alpha_lo;
          o_acc[c].v[4] *= alpha_lo;
          o_acc[c].v[5] *= alpha_lo;
          o_acc[c].v[2] *= alpha_hi;
          o_acc[c].v[3] *= alpha_hi;
          o_acc[c].v[6] *= alpha_hi;
          o_acc[c].v[7] *= alpha_hi;
        }
      }

      const float p0_0 = (c0_0 < k_cnt) ? expf(s0.v[0] - m_new_lo) : 0.0f;
      const float p0_1 = (c0_1 < k_cnt) ? expf(s0.v[1] - m_new_lo) : 0.0f;
      const float p0_4 = (c0_4 < k_cnt) ? expf(s0.v[4] - m_new_lo) : 0.0f;
      const float p0_5 = (c0_5 < k_cnt) ? expf(s0.v[5] - m_new_lo) : 0.0f;
      const float p1_0 = (c1_0 < k_cnt) ? expf(s1.v[0] - m_new_lo) : 0.0f;
      const float p1_1 = (c1_1 < k_cnt) ? expf(s1.v[1] - m_new_lo) : 0.0f;
      const float p1_4 = (c1_4 < k_cnt) ? expf(s1.v[4] - m_new_lo) : 0.0f;
      const float p1_5 = (c1_5 < k_cnt) ? expf(s1.v[5] - m_new_lo) : 0.0f;

      const float p0_2 = (c0_0 < k_cnt) ? expf(s0.v[2] - m_new_hi) : 0.0f;
      const float p0_3 = (c0_1 < k_cnt) ? expf(s0.v[3] - m_new_hi) : 0.0f;
      const float p0_6 = (c0_4 < k_cnt) ? expf(s0.v[6] - m_new_hi) : 0.0f;
      const float p0_7 = (c0_5 < k_cnt) ? expf(s0.v[7] - m_new_hi) : 0.0f;
      const float p1_2 = (c1_0 < k_cnt) ? expf(s1.v[2] - m_new_hi) : 0.0f;
      const float p1_3 = (c1_1 < k_cnt) ? expf(s1.v[3] - m_new_hi) : 0.0f;
      const float p1_6 = (c1_4 < k_cnt) ? expf(s1.v[6] - m_new_hi) : 0.0f;
      const float p1_7 = (c1_5 < k_cnt) ? expf(s1.v[7] - m_new_hi) : 0.0f;

      const float psum_lo = vis_quad_sum((p0_0 + p0_1) + (p0_4 + p0_5) + (p1_0 + p1_1) + (p1_4 + p1_5));
      const float psum_hi = vis_quad_sum((p0_2 + p0_3) + (p0_6 + p0_7) + (p1_2 + p1_3) + (p1_6 + p1_7));
      l_lo = l_lo * alpha_lo + psum_lo;
      l_hi = l_hi * alpha_hi + psum_hi;
      m_lo = m_new_lo;
      m_hi = m_new_hi;

      const kps::keel::gpu_compat::AmpereFragA p_frag0 = {
          vis_pack_bf16x2(p0_0, p0_1),
          vis_pack_bf16x2(p0_2, p0_3),
          vis_pack_bf16x2(p0_4, p0_5),
          vis_pack_bf16x2(p0_6, p0_7),
      };
      const kps::keel::gpu_compat::AmpereFragA p_frag1 = {
          vis_pack_bf16x2(p1_0, p1_1),
          vis_pack_bf16x2(p1_2, p1_3),
          vis_pack_bf16x2(p1_4, p1_5),
          vis_pack_bf16x2(p1_6, p1_7),
      };

#pragma unroll
      for (int c = 0; c < 6; ++c) {
        if (c < n_hd16) {
          const auto vb0 = kps::keel::gpu_compat::ld_ampere_b_strided(&sVt[0][0], 40, c * 16, 0, lane);
          const auto vb1 = kps::keel::gpu_compat::ld_ampere_b_strided(&sVt[0][0], 40, c * 16, 16, lane);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(p_frag0, vb0, o_acc[c]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(p_frag1, vb1, o_acc[c]);
        }
      }
    }
    __syncthreads();
  }

  if (q_warp_base < seg_len) {
    const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
#pragma unroll
    for (int c = 0; c < 6; ++c) {
      if (c < n_hd16) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int32_t q_rel = q_warp_base + kps::keel::gpu_compat::ampere_d_row_off(lane, k);
          const int32_t d = c * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, k);
          if (q_rel < seg_len && d < head_dim) {
            const float inv_l = ((k & 2) == 0) ? inv_l_lo : inv_l_hi;
            out_bf16[static_cast<size_t>(seg_start + q_rel) * row_stride + h_off + d] =
                dev_f32_to_bf16_rn(o_acc[c].v[k] * inv_l);
          }
        }
      }
    }
  }
#else
  const int32_t q_base_rel = static_cast<int32_t>(blockIdx.x) * 4;
  if (q_base_rel >= seg_len) return;

  const int32_t q_rel = q_base_rel + wave;
  const bool q_valid = (q_rel < seg_len);
  const int32_t q_idx = seg_start + q_rel;

  float q_reg[3] = {0.0f, 0.0f, 0.0f};
  float o_acc[3] = {0.0f, 0.0f, 0.0f};
  if (q_valid) {
    const float* qp = q_f32 + static_cast<size_t>(q_idx) * row_stride + h_off;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int32_t d = lane + j * 32;
      if (d < head_dim) q_reg[j] = qp[d] * scale;
    }
  }

  float m_run = -1e30f;
  float l_run = 0.0f;

  // BC=32, HD<=96 -> 25,600 bytes LDS total.
  __shared__ float sK[32][100];
  __shared__ float sV[32][100];

  for (int32_t k0 = 0; k0 < seg_len; k0 += 32) {
    const int32_t k_cnt = min(32, seg_len - k0);
    // Cooperative load of K and V tile [k_cnt, head_dim]
    for (int32_t idx = tid; idx < 32 * head_dim; idx += 128) {
      const int32_t r = idx / head_dim;
      const int32_t d = idx - r * head_dim;
      if (r < k_cnt) {
        const size_t goff = static_cast<size_t>(seg_start + k0 + r) * row_stride + h_off + d;
        sK[r][d] = k_f32[goff];
        sV[r][d] = v_f32[goff];
      } else {
        sK[r][d] = 0.0f;
        sV[r][d] = 0.0f;
      }
    }
    __syncthreads();

    if (q_valid) {
      for (int32_t r = 0; r < k_cnt; ++r) {
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int32_t d = lane + j * 32;
          if (d < head_dim) dot = fmaf(q_reg[j], sK[r][d], dot);
        }
        const float score = vis_wave_sum(dot);
        const float m_new = fmaxf(m_run, score);
        const float alpha = expf(m_run - m_new);
        const float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int32_t d = lane + j * 32;
          if (d < head_dim) o_acc[j] = fmaf(p, sV[r][d], o_acc[j] * alpha);
        }
      }
    }
    __syncthreads();
  }

  if (q_valid) {
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    uint16_t* op = out_bf16 + static_cast<size_t>(q_idx) * row_stride + h_off;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int32_t d = lane + j * 32;
      if (d < head_dim) op[d] = dev_f32_to_bf16_rn(o_acc[j] * inv_l);
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 6. Fused Reverse-Window-Permute + ln_post + 2x2 Pixel Shuffle ([dim, 4]).
//    merged_src_idx[m*4 + k] = inv_window_index[pixel_shuffle_idx[m*4 + k]].
//    Writes directly to out_merged_bf16[m, c * 4 + k] ([N_merged, D * 4]).
//    Grid: (N_merged, 4, 1), Block: 256 (one block per (merged_tok, subpatch k)).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_vis_unperm_ln_shuffle_bf16(
    const float* __restrict__ hidden_win_f32,   // [S, D]
    const int32_t* __restrict__ merged_src_idx, // [N_merged * 4]
    const uint16_t* __restrict__ ln_w,          // [D] BF16
    const uint16_t* __restrict__ ln_b,          // [D] BF16
    uint16_t* __restrict__ out_merged_bf16,     // [N_merged, D * 4]
    int32_t N_merged,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t k = static_cast<int32_t>(blockIdx.y);
  if (m >= N_merged || k >= 4) return;
  const int32_t src_row = merged_src_idx[m * 4 + k];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  const float* xrow = hidden_win_f32 + static_cast<size_t>(src_row) * static_cast<size_t>(D);
  uint16_t* yrow = out_merged_bf16 + static_cast<size_t>(m) * static_cast<size_t>(D * 4);

  __shared__ float s_sum[8];
  __shared__ float s_sq[8];

  float local_sum = 0.0f;
  float local_sq = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float x = xrow[c];
    local_sum += x;
    local_sq = fmaf(x, x, local_sq);
  }
  local_sum = vis_wave_sum(local_sum);
  local_sq = vis_wave_sum(local_sq);
  if (lane == 0) {
    s_sum[wave] = local_sum;
    s_sq[wave] = local_sq;
  }
  __syncthreads();

  if (wave == 0) {
    const float total_sum = vis_wave_sum(lane < 8 ? s_sum[lane] : 0.0f);
    const float total_sq = vis_wave_sum(lane < 8 ? s_sq[lane] : 0.0f);
    if (lane == 0) {
      const float mean = total_sum / static_cast<float>(D);
      const float var = fmaxf(0.0f, total_sq / static_cast<float>(D) - mean * mean);
      s_sum[0] = mean;
      s_sq[0] = rsqrtf(var + eps);
    }
  }
  __syncthreads();

  const float mean = s_sum[0];
  const float inv_std = s_sq[0];
  for (int32_t c = tid; c < D; c += 256) {
    const float xn = (xrow[c] - mean) * inv_std;
    const float y = xn * dev_bf16_to_f32(ln_w[c]) + dev_bf16_to_f32(ln_b[c]);
    yrow[c * 4 + k] = dev_f32_to_bf16_rn(y);
  }
}

// ---------------------------------------------------------------------------
// 7. In-place Weightless RMSNorm (perception_emb_norm).
//    Grid: (N_merged, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_vis_rmsnorm_f32(
    float* __restrict__ x_f32,
    int32_t rows,
    int32_t D,
    float eps) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (r >= rows) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  float* row = x_f32 + static_cast<size_t>(r) * static_cast<size_t>(D);

  __shared__ float s_sq[8];
  float ss = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = row[c];
    ss = fmaf(v, v, ss);
  }
  ss = vis_wave_sum(ss);
  if (lane == 0) s_sq[wave] = ss;
  __syncthreads();
  if (wave == 0) {
    const float total = vis_wave_sum(lane < 8 ? s_sq[lane] : 0.0f);
    if (lane == 0) s_sq[0] = rsqrtf(total / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv = s_sq[0];
  for (int32_t c = tid; c < D; c += 256) row[c] *= inv;
}

// ---------------------------------------------------------------------------
// 7b. In-place Learned-Gamma RMSNorm (Biweave vision_proj / audio_proj norm.gamma).
//     Grid: (N_merged, 1, 1), Block: 256. Preserves FP32 radial scale & sign flips.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_vis_rmsnorm_gamma_f32(
    float* __restrict__ x_f32,
    const float* __restrict__ gamma_f32,
    int32_t rows,
    int32_t D,
    float eps) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (r >= rows) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  float* row = x_f32 + static_cast<size_t>(r) * static_cast<size_t>(D);

  __shared__ float s_sq[8];
  float ss = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float v = row[c];
    ss = fmaf(v, v, ss);
  }
  ss = vis_wave_sum(ss);
  if (lane == 0) s_sq[wave] = ss;
  __syncthreads();
  if (wave == 0) {
    const float total = vis_wave_sum(lane < 8 ? s_sq[lane] : 0.0f);
    if (lane == 0) s_sq[0] = rsqrtf(total / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv = s_sq[0];
  for (int32_t c = tid; c < D; c += 256) {
    row[c] = (row[c] * inv) * gamma_f32[c];
  }
}

// ---------------------------------------------------------------------------
// 8. Scatter precomputed vision embeddings into LLM residual h_off rows.
//    Grid: (n_rows, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_scatter_rows_f32(
    const float* __restrict__ src_embeds,   // [n_rows, D]
    const int32_t* __restrict__ dst_rows,   // [n_rows] row index in [0, M)
    float* __restrict__ out_h_f32,          // [M, D]
    int32_t n_rows,
    int32_t D) {
  const int32_t i = static_cast<int32_t>(blockIdx.x);
  if (i >= n_rows) return;
  const int32_t dst = dst_rows[i];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float* sp = src_embeds + static_cast<size_t>(i) * static_cast<size_t>(D);
  float* dp = out_h_f32 + static_cast<size_t>(dst) * static_cast<size_t>(D);
  for (int32_t c = tid; c < D; c += 256) dp[c] = sp[c];
}

// ---------------------------------------------------------------------------
// 9. Biweave Qwen4 ViT: In-place bilinear 4-corner pos_embed add (no ln_pre).
//    Grid: (S, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_biweave_vis_pos_add_f32(
    float* __restrict__ hidden_f32,          // [S, D]
    const uint16_t* __restrict__ pos_table,  // [2304, D] BF16
    const int32_t* __restrict__ pos_idx,     // [S * 4]
    const float* __restrict__ pos_w,         // [S * 4]
    int32_t S,
    int32_t D) {
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  if (s >= S) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  float* hrow = hidden_f32 + static_cast<size_t>(s) * static_cast<size_t>(D);
  const int32_t base4 = s * 4;
  const uint16_t* p0 = pos_table + static_cast<size_t>(pos_idx[base4 + 0]) * static_cast<size_t>(D);
  const uint16_t* p1 = pos_table + static_cast<size_t>(pos_idx[base4 + 1]) * static_cast<size_t>(D);
  const uint16_t* p2 = pos_table + static_cast<size_t>(pos_idx[base4 + 2]) * static_cast<size_t>(D);
  const uint16_t* p3 = pos_table + static_cast<size_t>(pos_idx[base4 + 3]) * static_cast<size_t>(D);
  const float w0 = pos_w[base4 + 0];
  const float w1 = pos_w[base4 + 1];
  const float w2 = pos_w[base4 + 2];
  const float w3 = pos_w[base4 + 3];
  for (int32_t c = tid; c < D; c += 256) {
    const float pe = w0 * dev_bf16_to_f32(p0[c]) + w1 * dev_bf16_to_f32(p1[c]) +
                     w2 * dev_bf16_to_f32(p2[c]) + w3 * dev_bf16_to_f32(p3[c]);
    hrow[c] += pe;
  }
}

// ---------------------------------------------------------------------------
// 10. Biweave Qwen4 ViT: Pre-merge `merger.norm` (LayerNorm eps=1e-6) emitting
//     contiguous subpatch-major BF16 `[S, D] == [N_merged, 4*D]` (patches are
//     already ordered `(t, bh, bw, mh, mw)`). Uses centered two-pass variance.
//     Grid: (S, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_biweave_vis_merge_norm_bf16(
    const float* __restrict__ hidden_f32,   // [S, D]
    const uint16_t* __restrict__ ln_w,      // [D] BF16
    const uint16_t* __restrict__ ln_b,      // [D] BF16
    uint16_t* __restrict__ out_merged_bf16, // [S, D] == [N_merged, 4 * D]
    int32_t S,
    int32_t D,
    float eps) {
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  if (s >= S) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float* xrow = hidden_f32 + static_cast<size_t>(s) * static_cast<size_t>(D);
  uint16_t* yrow = out_merged_bf16 + static_cast<size_t>(s) * static_cast<size_t>(D);

  __shared__ float s_red[8];

  float local_sum = 0.0f;
  for (int32_t c = tid; c < D; c += 256) local_sum += xrow[c];
  local_sum = vis_wave_sum(local_sum);
  if (lane == 0) s_red[wave] = local_sum;
  __syncthreads();

  if (wave == 0) {
    const float total_sum = vis_wave_sum(lane < 8 ? s_red[lane] : 0.0f);
    if (lane == 0) s_red[0] = total_sum / static_cast<float>(D);
  }
  __syncthreads();
  const float mean = s_red[0];

  float local_var = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float d = xrow[c] - mean;
    local_var = fmaf(d, d, local_var);
  }
  local_var = vis_wave_sum(local_var);
  if (lane == 0) s_red[wave] = local_var;
  __syncthreads();

  if (wave == 0) {
    const float total_var = vis_wave_sum(lane < 8 ? s_red[lane] : 0.0f);
    if (lane == 0) s_red[0] = rsqrtf(total_var / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_std = s_red[0];

  for (int32_t c = tid; c < D; c += 256) {
    const float xn = (xrow[c] - mean) * inv_std;
    yrow[c] = dev_f32_to_bf16_rn(xn * dev_bf16_to_f32(ln_w[c]) + dev_bf16_to_f32(ln_b[c]));
  }
}

// ---------------------------------------------------------------------------
// 11. Biweave Q8_0 -> BF16 Dequantizer (canonical 34-byte GGUF Q8_0 blocks,
//     no had128 rotation). Each 32-lane wave owns one 32-element Q8_0 block
//     (2B FP16 scale + 32B int8 quants -> coalesced 64B BF16 store into a
//     caller-owned per-engine/per-stream <= 10.1 MiB L2/MALL scratch tile
//     feeding k_muse_vis_bf16_wmma64; never backed by static global device state).
//     Zero quants emit exact +0.0 (0x0000) BF16 so zero-padded tails stay exact.
//     Recommended Grid: (ceil((rows * (cols / 32)) / 8), 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_biweave_dequant_q8_0_to_bf16(
    const uint8_t* __restrict__ src_q8,   // [rows, (cols / 32) * 34] canonical GGUF Q8_0
    uint16_t* __restrict__ dst_bf16,      // [rows, cols] per-stream BF16 scratch tile
    int32_t rows,
    int32_t cols) {
  if (rows <= 0 || cols <= 0 || (cols & 31) != 0) return;
  const size_t n_blocks = static_cast<size_t>(rows) * static_cast<size_t>(cols >> 5);
  const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
  const size_t wave_gid =
      (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
       static_cast<size_t>(threadIdx.x)) >> 5u;
  const size_t wave_stride =
      (static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x)) >> 5u;
  if (wave_stride == 0u) return;

  for (size_t blk = wave_gid; blk < n_blocks; blk += wave_stride) {
    const uint8_t* bp = src_q8 + blk * 34u;
    const float d0 = (lane == 0u) ? dev_f16_to_f32(dev_ld_u16(bp)) : 0.0f;
    const float scale = __shfl(d0, 0, 32);
    const int8_t q = static_cast<int8_t>(bp[2u + lane]);
    dst_bf16[(blk << 5u) + lane] =
        (q == 0) ? uint16_t{0u} : dev_f32_to_bf16_rn(scale * static_cast<float>(q));
  }
}

// ---------------------------------------------------------------------------
// 11b. Biweave Zero-Tail Clamp Helper for Gear-1 BF16 WMMA Padded Buffers.
//      Explicitly zeroes columns [active_cols .. stride) of every row (e.g.
//      Qwen4 ViT Block 134/135 tail [4304 .. 4352)) so uninitialized scratch
//      bytes can never trigger 0.0f * NaN = NaN on BF16 WMMA or corrupt Q8_1
//      block-134 amax. Grid: (rows, 1, 1), Block: 64.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(64) k_biweave_zero_tail_bf16_f32(
    float* __restrict__ buf_f32,          // [rows, stride] or null
    uint16_t* __restrict__ buf_bf16,      // [rows, stride] or null
    int32_t rows,
    int32_t stride,
    int32_t active_cols) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (r >= rows || active_cols < 0 || active_cols >= stride) return;
  const size_t row_base = static_cast<size_t>(r) * static_cast<size_t>(stride);
  for (int32_t c = active_cols + static_cast<int32_t>(threadIdx.x);
       c < stride;
       c += static_cast<int32_t>(blockDim.x)) {
    if (buf_f32) buf_f32[row_base + static_cast<size_t>(c)] = 0.0f;
    if (buf_bf16) buf_bf16[row_base + static_cast<size_t>(c)] = 0u;
  }
}

// ---------------------------------------------------------------------------
// 12. Biweave Direct Q8_0 Weight x F32/BF16 Activation Tiled GEMM (64x64x32).
//     Zero-spill FP32 tiled GEMM (canonical GGML_TYPE_Q8_0, no had128) for
//     Qwen3-ASR AuT ([1024,1024], [4096,1024], [1024,4096], [1024,7680]) and
//     Qwen4 ViT fallback (no BF16 scratch tile).
//     - n_active > 0: explicitly clamps output columns [n_active .. N) to exact
//       0.0f / 0x0000 (e.g. fc1 with N=4352, n_active=4304 for Block-134 safety).
//     - k_active > 0: clamps loads for k >= k_active to exact 0.0f without
//       reading X (e.g. fc2 with K=4352, k_active=4304 -> impossible 0*NaN).
//     Grid: (ceil(N / 64), ceil(M / 64), 1), Block: 256 (16x16 threads x 4x4).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_biweave_q8_0_gemm_f32(
    const float* __restrict__ X_f32,        // [M, K] FP32 activations or null
    const uint16_t* __restrict__ X_bf16,    // [M, K] BF16 activations or null
    const uint8_t* __restrict__ W_q8,       // [N, (K / 32) * 34] canonical GGUF Q8_0
    const float* __restrict__ bias_f32,     // [N] (or [n_active]) FP32 bias or null
    const uint16_t* __restrict__ bias_bf16, // [N] (or [n_active]) BF16 bias or null
    float* __restrict__ out_f32,            // [M, N] FP32 output or null
    uint16_t* __restrict__ out_bf16,        // [M, N] BF16 output or null
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual,
    int32_t act_gelu,
    int32_t n_active,
    int32_t k_active) {
  if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return;
  if (!X_f32 && !X_bf16) return;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  if (tile_n >= N || tile_m >= M) return;

  const int32_t n_lim = (n_active > 0 && n_active < N) ? n_active : N;
  const int32_t k_lim = (k_active > 0 && k_active < K) ? k_active : K;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t tx = tid & 15;             // 0..15 (N sub-lane)
  const int32_t ty = tid >> 4;             // 0..15 (M sub-lane)
  const int32_t load_row = tid >> 2;       // 0..63
  const int32_t load_c = (tid & 3) << 3;   // 0, 8, 16, 24
  const int32_t g_m = tile_m + load_row;
  const int32_t g_n = tile_n + load_row;
  const int32_t nblk = K >> 5;
  const size_t w_row_bytes = static_cast<size_t>(nblk) * 34u;

  // 16,896 B shared memory total (stride 33 floats -> zero bank conflicts).
  __shared__ float sA[64][33];
  __shared__ float sW[64][33];

  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
  }

  for (int32_t blk = 0; blk < nblk; ++blk) {
    const int32_t k0 = blk << 5;
    const int32_t kc = k0 + load_c;
    if (g_m < M && kc < k_lim) {
      const size_t x_off = static_cast<size_t>(g_m) * static_cast<size_t>(K) +
                           static_cast<size_t>(kc);
      if (X_f32) {
        const float* xp = X_f32 + x_off;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          sA[load_row][load_c + e] = (kc + e < k_lim) ? xp[e] : 0.0f;
        }
      } else {
        const uint16_t* xp = X_bf16 + x_off;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          sA[load_row][load_c + e] = (kc + e < k_lim) ? dev_bf16_to_f32(xp[e]) : 0.0f;
        }
      }
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) sA[load_row][load_c + e] = 0.0f;
    }

    if (g_n < n_lim && kc < k_lim) {
      const uint8_t* bp = W_q8 + static_cast<size_t>(g_n) * w_row_bytes +
                          static_cast<size_t>(blk) * 34u;
      const float d = dev_f16_to_f32(dev_ld_u16(bp));
      const uint8_t* qp = bp + 2u + load_c;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        sW[load_row][load_c + e] =
            (kc + e < k_lim) ? (d * static_cast<float>(static_cast<int8_t>(qp[e]))) : 0.0f;
      }
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) sW[load_row][load_c + e] = 0.0f;
    }
    __syncthreads();

#pragma unroll 4
    for (int k = 0; k < 32; ++k) {
      float a_reg[4];
      float w_reg[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) a_reg[i] = sA[ty + i * 16][k];
#pragma unroll
      for (int j = 0; j < 4; ++j) w_reg[j] = sW[tx + j * 16][k];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[i][j] = fmaf(a_reg[i], w_reg[j], acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int32_t out_n = tile_n + tx + j * 16;
    if (out_n >= N) continue;
    const bool in_active_n = (out_n < n_lim);
    const float bv = in_active_n
        ? (bias_f32 ? bias_f32[out_n] : (bias_bf16 ? dev_bf16_to_f32(bias_bf16[out_n]) : 0.0f))
        : 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t out_m = tile_m + ty + i * 16;
      if (out_m < M) {
        const size_t idx = static_cast<size_t>(out_m) * static_cast<size_t>(N) +
                           static_cast<size_t>(out_n);
        if (!in_active_n) {
          if (out_f32) out_f32[idx] = 0.0f;
          if (out_bf16) out_bf16[idx] = 0u;
        } else {
          float v = acc[i][j] + bv;
          if (act_gelu == 1) v = vis_gelu_exact(v);
          else if (act_gelu == 2) v = vis_gelu_tanh(v);
          if (out_f32) {
            const float res = add_residual ? (out_f32[idx] + v) : v;
            out_f32[idx] = res;
            if (out_bf16) out_bf16[idx] = dev_f32_to_bf16_rn(res);
          } else if (out_bf16) {
            out_bf16[idx] = dev_f32_to_bf16_rn(v);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 13. Biweave BF16 <-> FP32 Vector Casts & Tiled FP32 GEMM (Conv2d + Projectors)
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_biweave_bf16_to_f32(
    const uint16_t* __restrict__ src_bf16,
    float* __restrict__ dst_f32,
    int32_t n) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (idx < n) dst_f32[idx] = dev_bf16_to_f32(src_bf16[idx]);
}

extern "C" __global__ void __launch_bounds__(256) k_biweave_f32_to_bf16(
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_bf16,
    int32_t n) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (idx < n) dst_bf16[idx] = dev_f32_to_bf16_rn(src_f32[idx]);
}

// Grid: (ceil(N / 64), ceil(M / 64), 1), Block: 256 (16x16 threads x 4x4).
extern "C" __global__ void __launch_bounds__(256) k_biweave_f32_gemm_tiled(
    const float* __restrict__ X_f32,      // [M, K]
    const float* __restrict__ W_f32,      // [N, K]
    const float* __restrict__ bias_f32,   // [N] or null
    float* __restrict__ out_f32,          // [M, N]
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t add_residual,
    int32_t act_gelu) {
  if (M <= 0 || N <= 0 || K <= 0 || !X_f32 || !W_f32 || !out_f32) return;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 64;
  if (tile_n >= N || tile_m >= M) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t tx = tid & 15;
  const int32_t ty = tid >> 4;
  const int32_t load_row = tid >> 2;      // 0..63
  const int32_t load_c = (tid & 3) << 2;  // 0, 4, 8, 12
  const int32_t g_m = tile_m + load_row;
  const int32_t g_n = tile_n + load_row;

  __shared__ float sA[64][17];
  __shared__ float sW[64][17];

  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
  }

  for (int32_t k0 = 0; k0 < K; k0 += 16) {
    const int32_t kc = k0 + load_c;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      sA[load_row][load_c + e] =
          (g_m < M && (kc + e) < K)
              ? X_f32[static_cast<size_t>(g_m) * static_cast<size_t>(K) + static_cast<size_t>(kc + e)]
              : 0.0f;
      sW[load_row][load_c + e] =
          (g_n < N && (kc + e) < K)
              ? W_f32[static_cast<size_t>(g_n) * static_cast<size_t>(K) + static_cast<size_t>(kc + e)]
              : 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 16; ++k) {
      float a_reg[4], w_reg[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) a_reg[i] = sA[ty + i * 16][k];
#pragma unroll
      for (int j = 0; j < 4; ++j) w_reg[j] = sW[tx + j * 16][k];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a_reg[i], w_reg[j], acc[i][j]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int32_t out_n = tile_n + tx + j * 16;
    if (out_n >= N) continue;
    const float bv = bias_f32 ? bias_f32[out_n] : 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t out_m = tile_m + ty + i * 16;
      if (out_m < M) {
        const size_t idx = static_cast<size_t>(out_m) * static_cast<size_t>(N) + static_cast<size_t>(out_n);
        float v = acc[i][j] + bv;
        if (act_gelu == 1) v = vis_gelu_exact(v);
        else if (act_gelu == 2) v = vis_gelu_tanh(v);
        out_f32[idx] = add_residual ? (out_f32[idx] + v) : v;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 14. Biweave Qwen3-ASR AuT GPU Kernels: FP32 LayerNorm, Conv2d Helpers & SDPA
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_biweave_layernorm_f32(
    const float* __restrict__ in_f32,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ out_f32,
    int32_t rows,
    int32_t D,
    float eps) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (r >= rows) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float* xrow = in_f32 + static_cast<size_t>(r) * static_cast<size_t>(D);
  float* yrow = out_f32 + static_cast<size_t>(r) * static_cast<size_t>(D);

  __shared__ float s_red[8];
  float lsum = 0.0f;
  for (int32_t c = tid; c < D; c += 256) lsum += xrow[c];
  lsum = vis_wave_sum(lsum);
  if (lane == 0) s_red[wave] = lsum;
  __syncthreads();
  if (wave == 0) {
    const float tot = vis_wave_sum(lane < 8 ? s_red[lane] : 0.0f);
    if (lane == 0) s_red[0] = tot / static_cast<float>(D);
  }
  __syncthreads();
  const float mean = s_red[0];

  float lvar = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float d = xrow[c] - mean;
    lvar = fmaf(d, d, lvar);
  }
  lvar = vis_wave_sum(lvar);
  if (lane == 0) s_red[wave] = lvar;
  __syncthreads();
  if (wave == 0) {
    const float tot = vis_wave_sum(lane < 8 ? s_red[lane] : 0.0f);
    if (lane == 0) s_red[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv_std = s_red[0];

  for (int32_t c = tid; c < D; c += 256) {
    yrow[c] = (xrow[c] - mean) * inv_std * ln_w[c] + ln_b[c];
  }
}

// Grid: (ceil(C_in * 9 / 128), B * H_out * W_out, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_biweave_im2col_k3_s2_p1_f32(
    const float* __restrict__ src,
    float* __restrict__ col,
    int32_t B,
    int32_t C_in,
    int32_t H_in,
    int32_t W_in,
    int32_t H_out,
    int32_t W_out) {
  const int32_t K = C_in * 9;
  const int32_t k = static_cast<int32_t>(blockIdx.x) * 128 + static_cast<int32_t>(threadIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t out_hw = H_out * W_out;
  if (k >= K || row >= B * out_hw) return;

  const int32_t b = row / out_hw;
  const int32_t rem = row - b * out_hw;
  const int32_t oh = rem / W_out;
  const int32_t ow = rem - oh * W_out;
  const int32_t ic = k / 9;
  const int32_t k9 = k - ic * 9;
  const int32_t kh = k9 / 3;
  const int32_t kw = k9 - kh * 3;
  const int32_t ih = oh * 2 - 1 + kh;
  const int32_t iw = ow * 2 - 1 + kw;

  float val = 0.0f;
  if (ih >= 0 && ih < H_in && iw >= 0 && iw < W_in) {
    const size_t src_off =
        ((static_cast<size_t>(b) * static_cast<size_t>(C_in) + static_cast<size_t>(ic)) *
             static_cast<size_t>(H_in) +
         static_cast<size_t>(ih)) *
            static_cast<size_t>(W_in) +
        static_cast<size_t>(iw);
    val = src[src_off];
  }
  col[static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(k)] = val;
}

// Grid: (ceil(C / 256), B * HW, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_biweave_nhwc_to_nchw_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t B,
    int32_t HW,
    int32_t C) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  if (c >= C || row >= B * HW) return;
  const int32_t b = row / HW;
  const int32_t hw = row - b * HW;
  dst[(static_cast<size_t>(b) * static_cast<size_t>(C) + static_cast<size_t>(c)) *
          static_cast<size_t>(HW) +
      static_cast<size_t>(hw)] =
      src[static_cast<size_t>(row) * static_cast<size_t>(C) + static_cast<size_t>(c)];
}

// Grid: (ceil(C * F3 / 256), N, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_biweave_aut_unpad_f32(
    const float* __restrict__ src_nhwc,
    const int32_t* __restrict__ tok_chunk,
    const int32_t* __restrict__ tok_t,
    float* __restrict__ dst,
    int32_t N,
    int32_t F3,
    int32_t T3,
    int32_t C) {
  const int32_t CF = C * F3;
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  if (idx >= CF || tok >= N) return;
  const int32_t c = idx / F3;
  const int32_t f = idx - c * F3;
  const int32_t b = tok_chunk[tok];
  const int32_t t = tok_t[tok];
  const size_t src_off =
      ((static_cast<size_t>(b) * static_cast<size_t>(F3) + static_cast<size_t>(f)) *
           static_cast<size_t>(T3) +
       static_cast<size_t>(t)) *
          static_cast<size_t>(C) +
      static_cast<size_t>(c);
  dst[static_cast<size_t>(tok) * static_cast<size_t>(CF) + static_cast<size_t>(idx)] = src_nhwc[src_off];
}

// Grid: (ceil(D / 256), N, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_biweave_aut_add_pos_f32(
    float* __restrict__ hidden,
    const float* __restrict__ pos_table,
    const int32_t* __restrict__ tok_t,
    int32_t N,
    int32_t D) {
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  if (d >= D || tok >= N) return;
  const int32_t pt = tok_t[tok];
  hidden[static_cast<size_t>(tok) * static_cast<size_t>(D) + static_cast<size_t>(d)] +=
      pos_table[static_cast<size_t>(pt) * static_cast<size_t>(D) + static_cast<size_t>(d)];
}

// FP32 Multi-Segment Online-Softmax FlashAttention for AuT (HD <= 96, exact FP32 output).
// Grid: (ceil(max_seg_len / 4), n_heads, n_segs), Block: 128.
extern "C" __global__ void __launch_bounds__(128) k_biweave_aut_attn_f32(
    const float* __restrict__ q_f32,
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    const int32_t* __restrict__ cu_lens,
    float* __restrict__ out_f32,
    int32_t H,
    int32_t head_dim,
    int32_t n_segs,
    float scale) {
  const int32_t seg = static_cast<int32_t>(blockIdx.z);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  if (seg >= n_segs || h >= H || head_dim > 96) return;

  const int32_t seg_start = cu_lens[seg];
  const int32_t seg_end = cu_lens[seg + 1];
  const int32_t seg_len = seg_end - seg_start;
  const int32_t q_base_rel = static_cast<int32_t>(blockIdx.x) * 4;
  if (q_base_rel >= seg_len) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_stride = H * head_dim;
  const int32_t h_off = h * head_dim;
  const int32_t q_rel = q_base_rel + wave;
  const bool q_valid = (q_rel < seg_len);
  const int32_t q_idx = seg_start + q_rel;

  float q_reg[3] = {0.0f, 0.0f, 0.0f};
  float o_acc[3] = {0.0f, 0.0f, 0.0f};
  if (q_valid) {
    const float* qp = q_f32 + static_cast<size_t>(q_idx) * row_stride + h_off;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int32_t d = lane + j * 32;
      if (d < head_dim) q_reg[j] = qp[d] * scale;
    }
  }

  float m_run = -1e30f;
  float l_run = 0.0f;

  __shared__ float sK[32][100];
  __shared__ float sV[32][100];

  for (int32_t k0 = 0; k0 < seg_len; k0 += 32) {
    const int32_t k_cnt = min(32, seg_len - k0);
    for (int32_t idx = tid; idx < 32 * head_dim; idx += 128) {
      const int32_t r = idx / head_dim;
      const int32_t d = idx - r * head_dim;
      if (r < k_cnt) {
        const size_t goff = static_cast<size_t>(seg_start + k0 + r) * row_stride + h_off + d;
        sK[r][d] = k_f32[goff];
        sV[r][d] = v_f32[goff];
      } else {
        sK[r][d] = 0.0f;
        sV[r][d] = 0.0f;
      }
    }
    __syncthreads();

    if (q_valid) {
      for (int32_t r = 0; r < k_cnt; ++r) {
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int32_t d = lane + j * 32;
          if (d < head_dim) dot = fmaf(q_reg[j], sK[r][d], dot);
        }
        const float score = vis_wave_sum(dot);
        const float m_new = fmaxf(m_run, score);
        const float alpha = expf(m_run - m_new);
        const float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int32_t d = lane + j * 32;
          if (d < head_dim) o_acc[j] = fmaf(p, sV[r][d], o_acc[j] * alpha);
        }
      }
    }
    __syncthreads();
  }

  if (q_valid) {
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    float* op = out_f32 + static_cast<size_t>(q_idx) * row_stride + h_off;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int32_t d = lane + j * 32;
      if (d < head_dim) op[d] = o_acc[j] * inv_l;
    }
  }
}

// ---------------------------------------------------------------------------
// 15. GPU Vision Preprocess: Separable Antialiased Bicubic RGB Resize +
//     Normalize + Locked (t, bh, bw, mh, mw) Block-Ordered 2D/3D Patchify
// ---------------------------------------------------------------------------
__device__ __forceinline__ float dev_bw_bicubic_weight(float x) noexcept {
  const float ax = fabsf(x);
  constexpr float a = -0.5f;
  if (ax < 1.0f) {
    return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
  }
  if (ax < 2.0f) {
    return (((a * ax - 5.0f * a) * ax + 8.0f * a) * ax - 4.0f * a);
  }
  return 0.0f;
}

// Grid: (ceil(dst_w / 16), ceil(src_h / 16), 1), Block: (16, 16, 1).
extern "C" __global__ void __launch_bounds__(256) k_biweave_resize_bicubic_h_f32(
    const float* __restrict__ src_rgb,
    float* __restrict__ tmp_rgb,
    int32_t src_w,
    int32_t src_h,
    int32_t dst_w,
    int32_t antialias) {
  const int32_t dx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const int32_t sy = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
  if (dx >= dst_w || sy >= src_h) return;

  const size_t dst_off = (static_cast<size_t>(sy) * static_cast<size_t>(dst_w) + static_cast<size_t>(dx)) * 3u;
  if (src_w == dst_w) {
    const size_t src_off = (static_cast<size_t>(sy) * static_cast<size_t>(src_w) + static_cast<size_t>(dx)) * 3u;
    tmp_rgb[dst_off + 0u] = src_rgb[src_off + 0u];
    tmp_rgb[dst_off + 1u] = src_rgb[src_off + 1u];
    tmp_rgb[dst_off + 2u] = src_rgb[src_off + 2u];
    return;
  }

  const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
  const float fscale_x = (antialias != 0 && scale_x > 1.0f) ? scale_x : 1.0f;
  const float support_x = 2.0f * fscale_x;
  const float center = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
  const int32_t x_min = max(0, static_cast<int32_t>(floorf(center - support_x)));
  const int32_t x_max = min(src_w - 1, static_cast<int32_t>(ceilf(center + support_x)));

  float wsum = 0.0f;
  for (int32_t sx = x_min; sx <= x_max; ++sx) {
    wsum += dev_bw_bicubic_weight((static_cast<float>(sx) - center) / fscale_x);
  }
  const float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 0.0f;

  float r = 0.0f, g = 0.0f, b = 0.0f;
  const size_t srow = static_cast<size_t>(sy) * static_cast<size_t>(src_w) * 3u;
  for (int32_t sx = x_min; sx <= x_max; ++sx) {
    const float w = dev_bw_bicubic_weight((static_cast<float>(sx) - center) / fscale_x) * inv_w;
    const size_t idx = srow + static_cast<size_t>(sx) * 3u;
    r = fmaf(src_rgb[idx + 0u], w, r);
    g = fmaf(src_rgb[idx + 1u], w, g);
    b = fmaf(src_rgb[idx + 2u], w, b);
  }
  tmp_rgb[dst_off + 0u] = r;
  tmp_rgb[dst_off + 1u] = g;
  tmp_rgb[dst_off + 2u] = b;
}

// Grid: (ceil(dst_w / 16), ceil(dst_h / 16), 1), Block: (16, 16, 1).
extern "C" __global__ void __launch_bounds__(256) k_biweave_resize_v_patchify(
    const float* __restrict__ tmp0_rgb,
    const float* __restrict__ tmp1_rgb,
    float* __restrict__ out_2d_f32,
    float* __restrict__ out_3d_f32,
    uint16_t* __restrict__ out_3d_bf16,
    int32_t src_h,
    int32_t dst_w,
    int32_t dst_h,
    int32_t t_idx,
    int32_t patch_size,
    int32_t merge_size,
    int32_t antialias,
    float mean0,
    float mean1,
    float mean2,
    float inv_std0,
    float inv_std1,
    float inv_std2) {
  const int32_t dx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const int32_t dy = static_cast<int32_t>(blockIdx.y * blockDim.y + threadIdx.y);
  if (dx >= dst_w || dy >= dst_h) return;

  float r0 = 0.0f, g0 = 0.0f, b0 = 0.0f;
  float r1 = 0.0f, g1 = 0.0f, b1 = 0.0f;
  const bool has_f1 = (tmp1_rgb != nullptr);

  if (src_h == dst_h) {
    const size_t off = (static_cast<size_t>(dy) * static_cast<size_t>(dst_w) + static_cast<size_t>(dx)) * 3u;
    r0 = tmp0_rgb[off + 0u];
    g0 = tmp0_rgb[off + 1u];
    b0 = tmp0_rgb[off + 2u];
    if (has_f1) {
      r1 = tmp1_rgb[off + 0u];
      g1 = tmp1_rgb[off + 1u];
      b1 = tmp1_rgb[off + 2u];
    }
  } else {
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    const float fscale_y = (antialias != 0 && scale_y > 1.0f) ? scale_y : 1.0f;
    const float support_y = 2.0f * fscale_y;
    const float center = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
    const int32_t y_min = max(0, static_cast<int32_t>(floorf(center - support_y)));
    const int32_t y_max = min(src_h - 1, static_cast<int32_t>(ceilf(center + support_y)));

    float wsum = 0.0f;
    for (int32_t sy = y_min; sy <= y_max; ++sy) {
      wsum += dev_bw_bicubic_weight((static_cast<float>(sy) - center) / fscale_y);
    }
    const float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 0.0f;

    for (int32_t sy = y_min; sy <= y_max; ++sy) {
      const float w = dev_bw_bicubic_weight((static_cast<float>(sy) - center) / fscale_y) * inv_w;
      const size_t off = (static_cast<size_t>(sy) * static_cast<size_t>(dst_w) + static_cast<size_t>(dx)) * 3u;
      r0 = fmaf(tmp0_rgb[off + 0u], w, r0);
      g0 = fmaf(tmp0_rgb[off + 1u], w, g0);
      b0 = fmaf(tmp0_rgb[off + 2u], w, b0);
      if (has_f1) {
        r1 = fmaf(tmp1_rgb[off + 0u], w, r1);
        g1 = fmaf(tmp1_rgb[off + 1u], w, g1);
        b1 = fmaf(tmp1_rgb[off + 2u], w, b1);
      }
    }
  }

  auto clamp01 = [](float v) noexcept { return fminf(1.0f, fmaxf(0.0f, v)); };
  const float v0_0 = (clamp01(r0) - mean0) * inv_std0;
  const float v0_1 = (clamp01(g0) - mean1) * inv_std1;
  const float v0_2 = (clamp01(b0) - mean2) * inv_std2;

  const float v1_0 = has_f1 ? ((clamp01(r1) - mean0) * inv_std0) : v0_0;
  const float v1_1 = has_f1 ? ((clamp01(g1) - mean1) * inv_std1) : v0_1;
  const float v1_2 = has_f1 ? ((clamp01(b1) - mean2) * inv_std2) : v0_2;

  const int32_t P = patch_size;
  const int32_t M = merge_size;
  const int32_t gy = dy / P;
  const int32_t py = dy % P;
  const int32_t gx = dx / P;
  const int32_t px = dx % P;
  const int32_t bh = gy / M;
  const int32_t mh = gy % M;
  const int32_t bw = gx / M;
  const int32_t mw = gx % M;
  const int32_t merged_h = dst_h / (P * M);
  const int32_t merged_w = dst_w / (P * M);

  const size_t patch_idx =
      static_cast<size_t>((((t_idx * merged_h + bh) * merged_w + bw) * M + mh) * M + mw);
  const size_t pp = static_cast<size_t>(py * P + px);
  const size_t pp_area = static_cast<size_t>(P * P);

  if (out_2d_f32) {
    float* dst2 = out_2d_f32 + patch_idx * (3u * pp_area);
    dst2[0u * pp_area + pp] = v0_0;
    dst2[1u * pp_area + pp] = v0_1;
    dst2[2u * pp_area + pp] = v0_2;
  }
  if (out_3d_f32) {
    float* dst3 = out_3d_f32 + patch_idx * (6u * pp_area);
    dst3[0u * pp_area + pp] = v0_0;
    dst3[1u * pp_area + pp] = v1_0;
    dst3[2u * pp_area + pp] = v0_1;
    dst3[3u * pp_area + pp] = v1_1;
    dst3[4u * pp_area + pp] = v0_2;
    dst3[5u * pp_area + pp] = v1_2;
  }
  if (out_3d_bf16) {
    uint16_t* dstb = out_3d_bf16 + patch_idx * (6u * pp_area);
    dstb[0u * pp_area + pp] = dev_f32_to_bf16_rn(v0_0);
    dstb[1u * pp_area + pp] = dev_f32_to_bf16_rn(v1_0);
    dstb[2u * pp_area + pp] = dev_f32_to_bf16_rn(v0_1);
    dstb[3u * pp_area + pp] = dev_f32_to_bf16_rn(v1_1);
    dstb[4u * pp_area + pp] = dev_f32_to_bf16_rn(v0_2);
    dstb[5u * pp_area + pp] = dev_f32_to_bf16_rn(v1_2);
  }
}

// ---------------------------------------------------------------------------
// 16. GPU Audio Preprocess: 16 kHz Reflect-Pad + Periodic Hann STFT (400/160)
//     + Slaney Whisper-128 Mel Filterbank + Log10 + Global Max-8 Clamp + Chunk Pack
// ---------------------------------------------------------------------------
__device__ __forceinline__ int32_t dev_bw_reflect_index(int32_t raw_i, int32_t n_samples) noexcept {
  if (n_samples <= 1) return 0;
  int32_t idx = raw_i;
  while (idx < 0 || idx >= n_samples) {
    if (idx < 0) idx = -idx;
    if (idx >= n_samples) idx = 2 * (n_samples - 1) - idx;
  }
  return idx;
}

// Grid: (total_frames, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_biweave_whisper_stft_mel_f32(
    const float* __restrict__ pcm,
    const float* __restrict__ w_cos,
    const float* __restrict__ w_sin,
    const float* __restrict__ mel_filters,
    float* __restrict__ out_mel,
    float* __restrict__ frame_max,
    int32_t n_samples,
    int32_t total_frames,
    int32_t num_mel_bins) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= total_frames) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ float s_pcm[400];
  __shared__ float s_mag2[201];
  __shared__ float s_red[8];

  const int32_t base_i = t * 160 - 200;
  for (int32_t n = tid; n < 400; n += 256) {
    s_pcm[n] = (n_samples > 0) ? pcm[dev_bw_reflect_index(base_i + n, n_samples)] : 0.0f;
  }
  __syncthreads();

  if (tid < 201) {
    const float* wc = w_cos + static_cast<size_t>(tid) * 400u;
    const float* ws = w_sin + static_cast<size_t>(tid) * 400u;
    float re = 0.0f;
    float im = 0.0f;
    for (int32_t n = 0; n < 400; ++n) {
      const float x = s_pcm[n];
      re = fmaf(x, wc[n], re);
      im = fmaf(x, ws[n], im);
    }
    s_mag2[tid] = fmaf(re, re, im * im);
  }
  __syncthreads();

  float my_lm = -1e30f;
  if (tid < num_mel_bins) {
    const float* mf = mel_filters + static_cast<size_t>(tid) * 201u;
    float e = 0.0f;
    for (int32_t k = 0; k < 201; ++k) {
      e = fmaf(mf[k], s_mag2[k], e);
    }
    my_lm = log10f(fmaxf(1e-10f, e));
    out_mel[static_cast<size_t>(tid) * static_cast<size_t>(total_frames) + static_cast<size_t>(t)] = my_lm;
  }

  const float wmx = vis_wave_max(my_lm);
  if (lane == 0) s_red[wave] = wmx;
  __syncthreads();

  if (wave == 0) {
    const float v = (lane < 8) ? s_red[lane] : -1e30f;
    const float tot_mx = vis_wave_max(v);
    if (lane == 0) frame_max[t] = tot_mx;
  }
}

// Grid: (ceil((num_mel_bins * total_frames) / 256), 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) k_biweave_whisper_logmel_norm_f32(
    float* __restrict__ mel,
    const float* __restrict__ frame_max,
    int32_t total_frames,
    int32_t num_mel_bins) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ float s_red[8];
  float local_mx = -1e30f;
  for (int32_t t = tid; t < total_frames; t += 256) {
    local_mx = fmaxf(local_mx, frame_max[t]);
  }
  const float wmx = vis_wave_max(local_mx);
  if (lane == 0) s_red[wave] = wmx;
  __syncthreads();

  if (wave == 0) {
    const float v = (lane < 8) ? s_red[lane] : -1e30f;
    const float gmx = vis_wave_max(v);
    if (lane == 0) s_red[0] = gmx - 8.0f;
  }
  __syncthreads();

  const float floor_val = s_red[0];
  const size_t total = static_cast<size_t>(num_mel_bins) * static_cast<size_t>(total_frames);
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(tid);
  if (idx < total) {
    mel[idx] = (fmaxf(mel[idx], floor_val) + 4.0f) * 0.25f;
  }
}

// Grid: (ceil(T0 / 64), F0, B), Block: 64.
extern "C" __global__ void __launch_bounds__(64) k_biweave_pack_mel_chunks_f32(
    const float* __restrict__ mel,
    const int32_t* __restrict__ chunk_starts,
    const int32_t* __restrict__ chunk_lens,
    float* __restrict__ x0_padded,
    int32_t B,
    int32_t F0,
    int32_t T0,
    int32_t mel_frames) {
  const int32_t t = static_cast<int32_t>(blockIdx.x) * 64 + static_cast<int32_t>(threadIdx.x);
  const int32_t f = static_cast<int32_t>(blockIdx.y);
  const int32_t b = static_cast<int32_t>(blockIdx.z);
  if (t >= T0 || f >= F0 || b >= B) return;

  const int32_t cstart = chunk_starts[b];
  const int32_t clen = chunk_lens[b];
  const float val = (t < clen)
                        ? mel[static_cast<size_t>(f) * static_cast<size_t>(mel_frames) +
                              static_cast<size_t>(cstart + t)]
                        : 0.0f;
  x0_padded[(static_cast<size_t>(b) * static_cast<size_t>(F0) + static_cast<size_t>(f)) *
                static_cast<size_t>(T0) +
            static_cast<size_t>(t)] = val;
}

}  // namespace kps::keel::muse_vision_kernels
