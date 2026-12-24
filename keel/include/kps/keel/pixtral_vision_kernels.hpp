// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Offline AMDGPU (gfx1151 / Wave32) Pixtral Vision Kernels
// for Mistral 5 NemoChonk-Nano.
//
// Included by catalyst_nemochonk_kernels.hip after muse_vision_kernels.hpp so
// k_muse_vis_bf16_wmma64 and k_muse_vis_rope2d_f32 are reused directly.

#pragma once

#include <cmath>
#include <cstdint>

namespace kps::keel::pixtral_vision_kernels {

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

using kps::keel::hearth_kernels::dev_bf16_to_f32;
using kps::keel::hearth_kernels::dev_f32_to_bf16_rn;

__device__ __forceinline__ float pix_wave_sum(float v) noexcept {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
  return v;
}

__device__ __forceinline__ float pix_silu(float x) noexcept {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float pix_gelu_tanh(float x) noexcept {
  if (x > 10.0f) return x;
  if (x < -10.0f) return 0.0f;
  constexpr float kSqrt2OverPi = 0.79788456080286535588f;
  constexpr float kCoeff = 0.044715f;
  const float x3 = x * x * x;
  return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x3)));
}

// ---------------------------------------------------------------------------
// 1. Row-wise RMSNorm (BF16 weight, no bias) with optional residual add into in_f32
//    and optional in-place scaled writeback (used for Pixtral ln_pre before layer 0).
//    Grid: (S, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_pixtral_rmsnorm_bf16(
    float* __restrict__ in_f32,             // [S, D] (updated in place if add_f32 != null or write_in_f32 != 0)
    const float* __restrict__ add_f32,      // [S, D] or null
    const uint16_t* __restrict__ norm_w,    // [D] BF16
    uint16_t* __restrict__ out_bf16,        // [S, D] BF16 or null
    int32_t S,
    int32_t D,
    float eps,
    int32_t write_in_f32) {
  const int32_t r = static_cast<int32_t>(blockIdx.x);
  if (r >= S) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  float* xrow = in_f32 + static_cast<size_t>(r) * static_cast<size_t>(D);
  const float* arow = add_f32 ? (add_f32 + static_cast<size_t>(r) * static_cast<size_t>(D)) : nullptr;
  uint16_t* yrow = out_bf16 ? (out_bf16 + static_cast<size_t>(r) * static_cast<size_t>(D)) : nullptr;

  __shared__ float s_sq[8];
  float local_sq = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    float x = xrow[c];
    if (arow) {
      x += arow[c];
      xrow[c] = x;
    }
    local_sq = fmaf(x, x, local_sq);
  }
  local_sq = pix_wave_sum(local_sq);
  if (lane == 0) s_sq[wave] = local_sq;
  __syncthreads();

  if (wave == 0) {
    const float total_sq = pix_wave_sum(lane < 8 ? s_sq[lane] : 0.0f);
    if (lane == 0) s_sq[0] = rsqrtf(total_sq / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = s_sq[0];
  for (int32_t c = tid; c < D; c += 256) {
    const float y = xrow[c] * inv_rms * dev_bf16_to_f32(norm_w[c]);
    if (write_in_f32) xrow[c] = y;
    if (yrow) yrow[c] = dev_f32_to_bf16_rn(y);
  }
}

// ---------------------------------------------------------------------------
// 2. Bidirectional Full Online-Softmax FlashAttention for head_dim = 128 (FP32 exact).
//    One workgroup handles 8 Q rows (8 waves of 32 lanes, 4 dims/lane, zero branches).
//    BC = 16 -> sK[16][132] + sV[16][132] = 16,896 bytes LDS (high occupancy, zero spills).
//    Grid: (ceil(S / 8), H, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_pixtral_attn_hd128_f32(
    const float* __restrict__ q_f32,    // [S, H * 128]
    const float* __restrict__ k_f32,    // [S, H * 128]
    const float* __restrict__ v_f32,    // [S, H * 128]
    uint16_t* __restrict__ out_bf16,    // [S, H * 128]
    int32_t S,
    int32_t H,
    float scale) {
  constexpr int32_t kHd = 128;
  constexpr int32_t kBc = 16;
  constexpr int32_t kBq = 8;

  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t q_base = static_cast<int32_t>(blockIdx.x) * kBq;
  if (h >= H || q_base >= S) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row_stride = H * kHd;
  const int32_t h_off = h * kHd;

  const int32_t q_idx = q_base + wave;
  const bool q_valid = (q_idx < S);

  float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (q_valid) {
    const float* qp = q_f32 + static_cast<size_t>(q_idx) * static_cast<size_t>(row_stride) + h_off;
#pragma unroll
    for (int j = 0; j < 4; ++j) q_reg[j] = qp[lane + j * 32] * scale;
  }

  float m_run = -1e30f;
  float l_run = 0.0f;

  __shared__ float sK[kBc][kHd + 4];
  __shared__ float sV[kBc][kHd + 4];

  for (int32_t k0 = 0; k0 < S; k0 += kBc) {
    const int32_t k_cnt = min(kBc, S - k0);
    // 256 threads cooperatively load kBc * 128 = 2048 floats (8 floats/thread).
#pragma unroll
    for (int step = 0; step < 8; ++step) {
      const int32_t idx = tid + step * 256;
      const int32_t r = idx >> 7;
      const int32_t d = idx & 127;
      if (r < k_cnt) {
        const size_t goff = static_cast<size_t>(k0 + r) * static_cast<size_t>(row_stride) + h_off + d;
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
        for (int j = 0; j < 4; ++j) {
          dot = fmaf(q_reg[j], sK[r][lane + j * 32], dot);
        }
        const float score = pix_wave_sum(dot);
        const float m_new = fmaxf(m_run, score);
        const float alpha = expf(m_run - m_new);
        const float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          o_acc[j] = fmaf(p, sV[r][lane + j * 32], o_acc[j] * alpha);
        }
      }
    }
    __syncthreads();
  }

  if (q_valid) {
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    uint16_t* op = out_bf16 + static_cast<size_t>(q_idx) * static_cast<size_t>(row_stride) + h_off;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      op[lane + j * 32] = dev_f32_to_bf16_rn(o_acc[j] * inv_l);
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Fused SwiGLU -> BF16: out[i] = bf16(silu(gate[i]) * up[i]).
//    Grid: (ceil(n / 256), 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_pixtral_swiglu_bf16(
    const float* __restrict__ gate_f32,
    const float* __restrict__ up_f32,
    uint16_t* __restrict__ out_bf16,
    int32_t n_elems) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (i >= n_elems) return;
  out_bf16[i] = dev_f32_to_bf16_rn(pix_silu(gate_f32[i]) * up_f32[i]);
}

// ---------------------------------------------------------------------------
// 4. GELU(tanh) -> BF16 for Pixtral projector MLP (projector_gelu_tanh_approximate=true).
//    Grid: (ceil(n / 256), 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_pixtral_gelu_tanh_bf16(
    const float* __restrict__ in_f32,
    uint16_t* __restrict__ out_bf16,
    int32_t n_elems) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (i >= n_elems) return;
  out_bf16[i] = dev_f32_to_bf16_rn(pix_gelu_tanh(in_f32[i]));
}

// ---------------------------------------------------------------------------
// 5. Fused pre_mm_projector_norm (RMSNorm) + 2x2 Spatial Patch Merge (F.unfold).
//    Writes out_merged_bf16[m, d * 4 + k] (exact (d, kh, kw) layout).
//    Grid: (N_merged, 4, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_pixtral_patch_merge_bf16(
    const float* __restrict__ hidden_f32,     // [S, D]
    const int32_t* __restrict__ src_idx,      // [N_merged * 4]
    const uint16_t* __restrict__ norm_w,      // [D] BF16
    uint16_t* __restrict__ out_merged_bf16,   // [N_merged, D * 4]
    int32_t N_merged,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t k = static_cast<int32_t>(blockIdx.y);
  if (m >= N_merged || k >= 4) return;
  const int32_t src_row = src_idx[m * 4 + k];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  const float* xrow = hidden_f32 + static_cast<size_t>(src_row) * static_cast<size_t>(D);
  uint16_t* yrow = out_merged_bf16 + static_cast<size_t>(m) * static_cast<size_t>(D * 4);

  __shared__ float s_sq[8];
  float local_sq = 0.0f;
  for (int32_t c = tid; c < D; c += 256) {
    const float x = xrow[c];
    local_sq = fmaf(x, x, local_sq);
  }
  local_sq = pix_wave_sum(local_sq);
  if (lane == 0) s_sq[wave] = local_sq;
  __syncthreads();

  if (wave == 0) {
    const float total_sq = pix_wave_sum(lane < 8 ? s_sq[lane] : 0.0f);
    if (lane == 0) s_sq[0] = rsqrtf(total_sq / static_cast<float>(D) + eps);
  }
  __syncthreads();

  const float inv_rms = s_sq[0];
  for (int32_t c = tid; c < D; c += 256) {
    yrow[c * 4 + k] = dev_f32_to_bf16_rn(xrow[c] * inv_rms * dev_bf16_to_f32(norm_w[c]));
  }
}

// ---------------------------------------------------------------------------
// 6. Scatter projected vision embeddings into all wide-residual streams [M, S, D].
//    Grid: (n_rows, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_nc_scatter_embeds_streams_f32(
    const float* __restrict__ src_embeds,   // [n_rows, D]
    const int32_t* __restrict__ dst_rows,   // [n_rows] row index in [0, M)
    float* __restrict__ streams,            // [M, num_streams, D]
    int32_t n_rows,
    int32_t D,
    int32_t num_streams) {
  const int32_t i = static_cast<int32_t>(blockIdx.x);
  if (i >= n_rows) return;
  const int32_t dst = dst_rows[i];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float* sp = src_embeds + static_cast<size_t>(i) * static_cast<size_t>(D);
  for (int32_t c = tid; c < D; c += 256) {
    const float val = sp[c];
    for (int32_t s = 0; s < num_streams; ++s) {
      streams[(static_cast<size_t>(dst) * static_cast<size_t>(num_streams) + static_cast<size_t>(s)) *
                  static_cast<size_t>(D) +
              static_cast<size_t>(c)] = val;
    }
  }
}

// ---------------------------------------------------------------------------
// 7. In-place interleaved 2D axial RoPE matching native Mistral Pixtral
//    (view_as_complex over adjacent (2*i, 2*i+1) pairs).
//    cos_tbl, sin_tbl: [S, head_dim / 2].
//    Grid: (S, H, 1), Block: 64 (covers half_hd = 64).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(64) k_pixtral_rope2d_interleaved_f32(
    float* __restrict__ q_f32,
    float* __restrict__ k_f32,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int32_t S,
    int32_t H,
    int32_t head_dim) {
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t i = static_cast<int32_t>(threadIdx.x);
  const int32_t half_hd = head_dim >> 1;
  if (s >= S || h >= H || i >= half_hd) return;

  const size_t base = (static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(h)) *
                      static_cast<size_t>(head_dim) +
                      static_cast<size_t>(i << 1);
  const size_t cb = static_cast<size_t>(s) * static_cast<size_t>(half_hd) + static_cast<size_t>(i);
  const float c = cos_tbl[cb];
  const float sn = sin_tbl[cb];

  const float q0 = q_f32[base];
  const float q1 = q_f32[base + 1];
  q_f32[base] = q0 * c - q1 * sn;
  q_f32[base + 1] = q0 * sn + q1 * c;

  const float k0 = k_f32[base];
  const float k1 = k_f32[base + 1];
  k_f32[base] = k0 * c - k1 * sn;
  k_f32[base + 1] = k0 * sn + k1 * c;
}

#endif  // __HIP_PLATFORM_AMD__ || __HIPCC__ || __CUDACC__

}  // namespace kps::keel::pixtral_vision_kernels
