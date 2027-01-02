// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Intel Xe2 (bmg-g31 / bmg-g21) Muse Glimmer 1.5
// Vision Tower Kernels (ViT-G/14 Perception Encoder + Pixel Shuffle + Adapter).
//
// Matches keel/include/kps/keel/muse_vision_kernels.hpp kernel names and ABIs
// identically, targeting Xe2 simd16 GRF<=128 zero spills via DPAS.bf16 k16.

#ifndef ANNUL_MUSE_VISION_ZE_CL
#define ANNUL_MUSE_VISION_ZE_CL

#include "muse_core_ze.cl"

#ifndef ZE_LOG2E
#define ZE_LOG2E 1.4426950408889634f
#endif

inline float ze_vis_gelu_exact(float x) {
  if (x > 10.0f) return x;
  if (x < -10.0f) return 0.0f;
  return 0.5f * x * (1.0f + erf(x * 0.70710678118654752440f));
}

inline float ze_vis_gelu_tanh(float x) {
  if (x > 10.0f) return x;
  if (x < -10.0f) return 0.0f;
  float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + tanh(inner));
}

// ---------------------------------------------------------------------------
// 1. Xe2 XMX DPAS.bf16 64x64 GEMM (arbitrary M, N, K; tail-safe).
//    Grid: (ceil(N/64), ceil(M/64), 1), Local: 256 (4 N-tiles x 4 M-quarters).
//    Each subgroup computes 16x16 = 2 x float8 DPAS.bf16 tiles (16 acc regs -> 0 spill).
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_vis_bf16_wmma64(
    __global const ushort* X_bf16,
    __global const ushort* W_bf16,
    __global const ushort* bias_bf16,
    __global float* out_f32,
    __global ushort* out_bf16,
    int M, int N, int K,
    int add_residual, int act_gelu) {
  int tile_n = (int)get_group_id(0) * 64;
  int tile_m = (int)get_group_id(1) * 64;
  if (tile_n >= N || tile_m >= M) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 3;
  int m_grp = sg >> 2;  // 0..3 -> 16 rows per subgroup
  int rn = n_grp * 16 + lane;
  int gn = tile_n + rn;
  int n_active = (gn < N);
  int m_base = tile_m + m_grp * 16;
  int m_tile_rem = min(64, M - tile_m);
  int n_tile_rem = min(64, N - tile_n);

  // Stride 33 ushorts / 17 uints avoids SLM bank conflicts across 16 lanes.
  __local ushort sA[64][33];
  __local uint sB[64][17];
  float8 acc0 = (float8)(0.0f);
  float8 acc1 = (float8)(0.0f);

  int n_k32 = K >> 5;
  __attribute__((opencl_unroll_hint(1)))
  for (int blk = 0; blk < n_k32; ++blk) {
    int k0 = blk << 5;
    // 64 rows x 4 chunks (8 ushorts each) = 256 chunks -> 1 chunk per thread!
    int r = tid >> 2;
    int u = tid & 3;
    int c = u << 3;
    if (r < m_tile_rem) {
      __global const ushort* xp = X_bf16 + (size_t)(tile_m + r) * (size_t)K + (size_t)(k0 + c);
      #pragma unroll
      for (int e = 0; e < 8; ++e) sA[r][c + e] = xp[e];
    } else {
      #pragma unroll
      for (int e = 0; e < 8; ++e) sA[r][c + e] = 0u;
    }
    if (r < n_tile_rem) {
      __global const ushort* wp = W_bf16 + (size_t)(tile_n + r) * (size_t)K + (size_t)(k0 + c);
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        sB[r][(u << 2) + e] = (uint)wp[e * 2] | ((uint)wp[e * 2 + 1] << 16u);
      }
    } else {
      #pragma unroll
      for (int e = 0; e < 4; ++e) sB[r][(u << 2) + e] = 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (n_active) {
      int mr0 = m_grp * 16;
      int mr1 = mr0 + 8;
      int has0 = (tile_m + mr0 < M);
      int has1 = (tile_m + mr1 < M);
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        int b0 = h << 3;
        int8 bv = as_int8((uint8)(
            sB[rn][b0 + 0], sB[rn][b0 + 1], sB[rn][b0 + 2], sB[rn][b0 + 3],
            sB[rn][b0 + 4], sB[rn][b0 + 5], sB[rn][b0 + 6], sB[rn][b0 + 7]));
        int kc = (h << 4) + lane;
        if (has0) {
          short8 av0 = as_short8((ushort8)(
              sA[mr0 + 0][kc], sA[mr0 + 1][kc], sA[mr0 + 2][kc], sA[mr0 + 3][kc],
              sA[mr0 + 4][kc], sA[mr0 + 5][kc], sA[mr0 + 6][kc], sA[mr0 + 7][kc]));
          acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(av0, bv, acc0);
        }
        if (has1) {
          short8 av1 = as_short8((ushort8)(
              sA[mr1 + 0][kc], sA[mr1 + 1][kc], sA[mr1 + 2][kc], sA[mr1 + 3][kc],
              sA[mr1 + 4][kc], sA[mr1 + 5][kc], sA[mr1 + 6][kc], sA[mr1 + 7][kc]));
          acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(av1, bv, acc1);
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // Exact scalar tail for K % 32 (e.g. patch_embed K = 3 * 14 * 14 = 588).
  int k_tail = n_k32 << 5;
  if (k_tail < K && n_active) {
    __global const ushort* wr = W_bf16 + (size_t)gn * (size_t)K;
    for (int t = 0; t < 2; ++t) {
      int mr = m_base + t * 8;
      int rem = min(8, M - mr);
      if (rem <= 0) break;
      float ta[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int k = k_tail; k < K; ++k) {
        float wv = ze_bf16_to_f32(wr[k]);
        for (int r = 0; r < rem; ++r) {
          ta[r] = fma(wv, ze_bf16_to_f32(X_bf16[(size_t)(mr + r) * (size_t)K + (size_t)k]), ta[r]);
        }
      }
      float8 tv = (float8)(ta[0], ta[1], ta[2], ta[3], ta[4], ta[5], ta[6], ta[7]);
      if (t == 0) acc0 += tv;
      else acc1 += tv;
    }
  }

  if (n_active) {
    float bv = bias_bf16 ? ze_bf16_to_f32(bias_bf16[gn]) : 0.0f;
    for (int t = 0; t < 2; ++t) {
      float8 av = (t == 0) ? acc0 : acc1;
      int mr = m_base + t * 8;
      float a[8] = {av.s0, av.s1, av.s2, av.s3, av.s4, av.s5, av.s6, av.s7};
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        int out_m = mr + r;
        if (out_m < M) {
          size_t idx = (size_t)out_m * (size_t)N + (size_t)gn;
          float v = a[r] + bv;
          if (act_gelu == 1) v = ze_vis_gelu_exact(v);
          else if (act_gelu == 2) v = ze_vis_gelu_tanh(v);
          if (out_f32) {
            float res = add_residual ? (out_f32[idx] + v) : v;
            out_f32[idx] = res;
            if (out_bf16) out_bf16[idx] = ze_f32_to_bf16_rn(res);
          } else if (out_bf16) {
            out_bf16[idx] = ze_f32_to_bf16_rn(v);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Patch Embed + Bilinear Pos Table + ln_pre + Window-Index Gather.
//    Grid: (S, 1, 1), Local: 256.
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_vis_pos_ln_gather_bf16(
    __global const float* patch_f32,
    __global const ushort* pos_table,
    __global const int* pos_idx,
    __global const float* pos_w,
    __global const int* win_idx,
    __global const ushort* ln_w,
    __global const ushort* ln_b,
    __global float* out_h_f32,
    __global ushort* out_norm_bf16,
    int S, int D, float eps) {
  int dst = (int)get_group_id(0);
  if (dst >= S) return;
  int orig = win_idx[dst];
  int tid = (int)get_local_id(0);

  __global const float* prow = patch_f32 + (size_t)orig * (size_t)D;
  __global float* hrow = out_h_f32 + (size_t)dst * (size_t)D;
  __global ushort* nrow = out_norm_bf16 + (size_t)dst * (size_t)D;
  int i0 = pos_idx[orig * 4 + 0], i1 = pos_idx[orig * 4 + 1],
      i2 = pos_idx[orig * 4 + 2], i3 = pos_idx[orig * 4 + 3];
  float w0 = pos_w[orig * 4 + 0], w1 = pos_w[orig * 4 + 1],
        w2 = pos_w[orig * 4 + 2], w3 = pos_w[orig * 4 + 3];
  __global const ushort* p0 = pos_table + (size_t)i0 * (size_t)D;
  __global const ushort* p1 = pos_table + (size_t)i1 * (size_t)D;
  __global const ushort* p2 = pos_table + (size_t)i2 * (size_t)D;
  __global const ushort* p3 = pos_table + (size_t)i3 * (size_t)D;

  __local float s16[16];
  float local_sum = 0.0f, local_sq = 0.0f;
  for (int c = tid; c < D; c += 256) {
    float pe = w0 * ze_bf16_to_f32(p0[c]) + w1 * ze_bf16_to_f32(p1[c]) +
               w2 * ze_bf16_to_f32(p2[c]) + w3 * ze_bf16_to_f32(p3[c]);
    float x = prow[c] + pe;
    hrow[c] = x;
    local_sum += x;
    local_sq = fma(x, x, local_sq);
  }
  float total_sum = ze_wg256_sum(local_sum, s16, tid);
  float total_sq = ze_wg256_sum(local_sq, s16, tid);
  float mean = total_sum / (float)D;
  float var = fmax(0.0f, total_sq / (float)D - mean * mean);
  float inv_std = rsqrt(var + eps);
  for (int c = tid; c < D; c += 256) {
    float xn = (hrow[c] - mean) * inv_std;
    nrow[c] = ze_f32_to_bf16_rn(xn * ze_bf16_to_f32(ln_w[c]) + ze_bf16_to_f32(ln_b[c]));
  }
}

// ---------------------------------------------------------------------------
// 3. Row-wise LayerNorm (with weight + bias) -> BF16.
//    Grid: (S, 1, 1), Local: 256.
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_vis_layernorm_bf16(
    __global const float* in_f32,
    __global const ushort* ln_w,
    __global const ushort* ln_b,
    __global ushort* out_bf16,
    int S, int D, float eps) {
  int r = (int)get_group_id(0);
  if (r >= S) return;
  int tid = (int)get_local_id(0);
  __global const float* xrow = in_f32 + (size_t)r * (size_t)D;
  __global ushort* yrow = out_bf16 + (size_t)r * (size_t)D;
  __local float s16[16];
  float local_sum = 0.0f, local_sq = 0.0f;
  for (int c = tid; c < D; c += 256) {
    float x = xrow[c];
    local_sum += x;
    local_sq = fma(x, x, local_sq);
  }
  float total_sum = ze_wg256_sum(local_sum, s16, tid);
  float total_sq = ze_wg256_sum(local_sq, s16, tid);
  float mean = total_sum / (float)D;
  float var = fmax(0.0f, total_sq / (float)D - mean * mean);
  float inv_std = rsqrt(var + eps);
  for (int c = tid; c < D; c += 256) {
    float xn = (xrow[c] - mean) * inv_std;
    yrow[c] = ze_f32_to_bf16_rn(xn * ze_bf16_to_f32(ln_w[c]) + ze_bf16_to_f32(ln_b[c]));
  }
}

// ---------------------------------------------------------------------------
// 4. In-place 2D Axial RoPE on Vision Q and K ([S, H * head_dim]).
//    Grid: (S, H, 1), Local: 64.
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_vis_rope2d_f32(
    __global float* q_f32,
    __global float* k_f32,
    __global const float* cos_tbl,
    __global const float* sin_tbl,
    int S, int H, int head_dim) {
  int s = (int)get_group_id(0);
  int h = (int)get_group_id(1);
  int d = (int)get_local_id(0);
  int half_hd = head_dim >> 1;
  if (s >= S || h >= H || d >= half_hd) return;
  size_t base = ((size_t)s * (size_t)H + (size_t)h) * (size_t)head_dim;
  size_t cb = (size_t)s * (size_t)head_dim;
  float c0 = cos_tbl[cb + d], s0 = sin_tbl[cb + d];
  float c1 = cos_tbl[cb + d + half_hd], s1 = sin_tbl[cb + d + half_hd];
  float q0 = q_f32[base + d], q1 = q_f32[base + d + half_hd];
  q_f32[base + d] = q0 * c0 - q1 * s0;
  q_f32[base + d + half_hd] = q1 * c1 + q0 * s1;
  float k0 = k_f32[base + d], k1 = k_f32[base + d + half_hd];
  k_f32[base + d] = k0 * c0 - k1 * s0;
  k_f32[base + d + half_hd] = k1 * c1 + k0 * s1;
}

// ---------------------------------------------------------------------------
// 5. Bidirectional Multi-Segment Online-Softmax FlashAttention (FP32, hd <= 96).
//    Grid: (ceil(max_seg_len / 4), n_heads, n_segs), Local: 128 (4 Q rows x 2 KV-parity sgs).
//    6 floats/lane x 16 lanes = 96 dims -> zero per-token barriers, 1 final merge.
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_vis_attn_f32(
    __global const float* q_f32,
    __global const float* k_f32,
    __global const float* v_f32,
    __global const int* cu_lens,
    __global ushort* out_bf16,
    int H, int head_dim, int n_segs, float scale) {
  int seg = (int)get_group_id(2);
  int h = (int)get_group_id(1);
  if (seg >= n_segs || h >= H || head_dim > 96) return;

  int seg_start = cu_lens[seg];
  int seg_end = cu_lens[seg + 1];
  int seg_len = seg_end - seg_start;
  int q_base_rel = (int)get_group_id(0) * 4;
  if (q_base_rel >= seg_len) return;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int q_row = sg >> 1;   // 0..3
  int r_par = sg & 1;    // 0..1 KV parity
  int row_stride = H * head_dim;
  int h_off = h * head_dim;
  int q_rel = q_base_rel + q_row;
  int q_valid = (q_rel < seg_len);
  int q_idx = seg_start + q_rel;

  float q_reg[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float o_acc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float lscale = scale * ZE_LOG2E;
  if (q_valid) {
    __global const float* qp = q_f32 + (size_t)q_idx * (size_t)row_stride + (size_t)h_off;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
      int d = lane + j * 16;
      if (d < head_dim) q_reg[j] = qp[d] * lscale;
    }
  }
  float m_run = -1e30f;
  float l_run = 0.0f;

  // 25,600 B SLM total for BC=32, HD<=96.
  __local float sK[32][100];
  __local float sV[32][100];
  __local float sM[4][2];
  __local float sL[4][2];

  for (int k0 = 0; k0 < seg_len; k0 += 32) {
    int k_cnt = min(32, seg_len - k0);
    for (int idx = tid; idx < k_cnt * head_dim; idx += 128) {
      int r = idx / head_dim;
      int d = idx - r * head_dim;
      size_t goff = (size_t)(seg_start + k0 + r) * (size_t)row_stride + (size_t)h_off + (size_t)d;
      sK[r][d] = k_f32[goff];
      sV[r][d] = v_f32[goff];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (q_valid) {
      for (int r = r_par; r < k_cnt; r += 2) {
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
          int d = lane + j * 16;
          if (d < head_dim) dot = fma(q_reg[j], sK[r][d], dot);
        }
        float score = sub_group_reduce_add(dot);
        float m_new = fmax(m_run, score);
        float alpha = exp2(m_run - m_new);
        float p = exp2(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
          int d = lane + j * 16;
          if (d < head_dim) o_acc[j] = fma(p, sV[r][d], o_acc[j] * alpha);
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  // Reuse dead sK[0..7][0..95] (3 KiB) for single 2-way merge per Q row.
  __local float* sO = (__local float*)sK;
  if (lane == 0) { sM[q_row][r_par] = m_run; sL[q_row][r_par] = l_run; }
  __local float* my_o = sO + (size_t)(q_row * 2 + r_par) * 96u;
  #pragma unroll
  for (int j = 0; j < 6; ++j) my_o[lane + j * 16] = o_acc[j];
  barrier(CLK_LOCAL_MEM_FENCE);

  if (q_valid && r_par == 0) {
    float m0 = sM[q_row][0], m1 = sM[q_row][1];
    float l0 = sL[q_row][0], l1 = sL[q_row][1];
    float nm = fmax(m0, m1);
    float w0 = (l0 > 0.0f) ? exp2(m0 - nm) : 0.0f;
    float w1 = (l1 > 0.0f) ? exp2(m1 - nm) : 0.0f;
    float den = l0 * w0 + l1 * w1;
    float inv_l = (den > 0.0f) ? (1.0f / den) : 0.0f;
    __local const float* o0p = sO + (size_t)(q_row * 2 + 0) * 96u;
    __local const float* o1p = sO + (size_t)(q_row * 2 + 1) * 96u;
    __global ushort* op = out_bf16 + (size_t)q_idx * (size_t)row_stride + (size_t)h_off;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
      int d = lane + j * 16;
      if (d < head_dim) {
        op[d] = ze_f32_to_bf16_rn((o0p[d] * w0 + o1p[d] * w1) * inv_l);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 6. Fused Reverse-Window-Permute + ln_post + 2x2 Pixel Shuffle ([dim, 4]).
//    Grid: (N_merged, 4, 1), Local: 256.
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_vis_unperm_ln_shuffle_bf16(
    __global const float* hidden_win_f32,
    __global const int* merged_src_idx,
    __global const ushort* ln_w,
    __global const ushort* ln_b,
    __global ushort* out_merged_bf16,
    int N_merged, int D, float eps) {
  int m = (int)get_group_id(0);
  int k = (int)get_group_id(1);
  if (m >= N_merged || k >= 4) return;
  int src_row = merged_src_idx[m * 4 + k];
  int tid = (int)get_local_id(0);
  __global const float* xrow = hidden_win_f32 + (size_t)src_row * (size_t)D;
  __global ushort* yrow = out_merged_bf16 + (size_t)m * (size_t)(D * 4);
  __local float s16[16];
  float local_sum = 0.0f, local_sq = 0.0f;
  for (int c = tid; c < D; c += 256) {
    float x = xrow[c];
    local_sum += x;
    local_sq = fma(x, x, local_sq);
  }
  float total_sum = ze_wg256_sum(local_sum, s16, tid);
  float total_sq = ze_wg256_sum(local_sq, s16, tid);
  float mean = total_sum / (float)D;
  float var = fmax(0.0f, total_sq / (float)D - mean * mean);
  float inv_std = rsqrt(var + eps);
  for (int c = tid; c < D; c += 256) {
    float xn = (xrow[c] - mean) * inv_std;
    yrow[c * 4 + k] = ze_f32_to_bf16_rn(xn * ze_bf16_to_f32(ln_w[c]) + ze_bf16_to_f32(ln_b[c]));
  }
}

// ---------------------------------------------------------------------------
// 7. In-place Weightless RMSNorm (perception_emb_norm).
//    Grid: (rows, 1, 1), Local: 256.
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_vis_rmsnorm_f32(
    __global float* x_f32, int rows, int D, float eps) {
  int r = (int)get_group_id(0);
  if (r >= rows) return;
  int tid = (int)get_local_id(0);
  __global float* row = x_f32 + (size_t)r * (size_t)D;
  __local float s16[16];
  float ss = 0.0f;
  for (int c = tid; c < D; c += 256) {
    float v = row[c];
    ss = fma(v, v, ss);
  }
  float total = ze_wg256_sum(ss, s16, tid);
  float inv = rsqrt(total / (float)D + eps);
  for (int c = tid; c < D; c += 256) row[c] *= inv;
}

// ---------------------------------------------------------------------------
// 7b. In-place Learned-Gamma RMSNorm (Biweave vision_proj / audio_proj norm.gamma).
//     Grid: (rows, 1, 1), Local: 256.
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_vis_rmsnorm_gamma_f32(
    __global float* x_f32, __global const float* gamma_f32, int rows, int D, float eps) {
  int r = (int)get_group_id(0);
  if (r >= rows) return;
  int tid = (int)get_local_id(0);
  __global float* row = x_f32 + (size_t)r * (size_t)D;
  __local float s16[16];
  float ss = 0.0f;
  for (int c = tid; c < D; c += 256) {
    float v = row[c];
    ss = fma(v, v, ss);
  }
  float total = ze_wg256_sum(ss, s16, tid);
  float inv = rsqrt(total / (float)D + eps);
  for (int c = tid; c < D; c += 256) {
    row[c] = (row[c] * inv) * gamma_f32[c];
  }
}

// ---------------------------------------------------------------------------
// 8. Scatter precomputed vision embeddings into LLM residual h_off rows.
//    Grid: (n_rows, 1, 1), Local: 256.
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_scatter_rows_f32(
    __global const float* src_embeds,
    __global const int* dst_rows,
    __global float* out_h_f32,
    int n_rows, int D) {
  int i = (int)get_group_id(0);
  if (i >= n_rows) return;
  int dst = dst_rows[i];
  int tid = (int)get_local_id(0);
  __global const float* sp = src_embeds + (size_t)i * (size_t)D;
  __global float* dp = out_h_f32 + (size_t)dst * (size_t)D;
  for (int c = tid; c < D; c += 256) dp[c] = sp[c];
}

// ---------------------------------------------------------------------------
// 9. Biweave Qwen4 ViT: In-place bilinear 4-corner pos_embed add (no ln_pre).
//    Grid: (S, 1, 1), Local: 256.
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_vis_pos_add_f32(
    __global float* hidden_f32,
    __global const ushort* pos_table,
    __global const int* pos_idx,
    __global const float* pos_w,
    int S, int D) {
  int s = (int)get_group_id(0);
  if (s >= S) return;
  int tid = (int)get_local_id(0);
  __global float* hrow = hidden_f32 + (size_t)s * (size_t)D;
  int base4 = s * 4;
  __global const ushort* p0 = pos_table + (size_t)pos_idx[base4 + 0] * (size_t)D;
  __global const ushort* p1 = pos_table + (size_t)pos_idx[base4 + 1] * (size_t)D;
  __global const ushort* p2 = pos_table + (size_t)pos_idx[base4 + 2] * (size_t)D;
  __global const ushort* p3 = pos_table + (size_t)pos_idx[base4 + 3] * (size_t)D;
  float w0 = pos_w[base4 + 0];
  float w1 = pos_w[base4 + 1];
  float w2 = pos_w[base4 + 2];
  float w3 = pos_w[base4 + 3];
  for (int c = tid; c < D; c += 256) {
    float pe = w0 * ze_bf16_to_f32(p0[c]) + w1 * ze_bf16_to_f32(p1[c]) +
               w2 * ze_bf16_to_f32(p2[c]) + w3 * ze_bf16_to_f32(p3[c]);
    hrow[c] += pe;
  }
}

// ---------------------------------------------------------------------------
// 10. Biweave Qwen4 ViT: Pre-merge merger.norm (two-pass centered LayerNorm).
//     Grid: (S, 1, 1), Local: 256.
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_vis_merge_norm_bf16(
    __global const float* hidden_f32,
    __global const ushort* ln_w,
    __global const ushort* ln_b,
    __global ushort* out_merged_bf16,
    int S, int D, float eps) {
  int s = (int)get_group_id(0);
  if (s >= S) return;
  int tid = (int)get_local_id(0);
  __global const float* xrow = hidden_f32 + (size_t)s * (size_t)D;
  __global ushort* yrow = out_merged_bf16 + (size_t)s * (size_t)D;
  __local float s16[16];

  float local_sum = 0.0f;
  for (int c = tid; c < D; c += 256) local_sum += xrow[c];
  float mean = ze_wg256_sum(local_sum, s16, tid) / (float)D;

  float local_var = 0.0f;
  for (int c = tid; c < D; c += 256) {
    float d = xrow[c] - mean;
    local_var = fma(d, d, local_var);
  }
  float inv_std = rsqrt(ze_wg256_sum(local_var, s16, tid) / (float)D + eps);

  for (int c = tid; c < D; c += 256) {
    float xn = (xrow[c] - mean) * inv_std;
    yrow[c] = ze_f32_to_bf16_rn(xn * ze_bf16_to_f32(ln_w[c]) + ze_bf16_to_f32(ln_b[c]));
  }
}

// ---------------------------------------------------------------------------
// 11. Biweave Q8_0 -> BF16 Dequantizer (canonical 34-byte GGUF Q8_0 blocks,
//     no had128 rotation). Each simd16 subgroup has uniform Q8_0 block index
//     (idx >> 5) for any multiple-of-16 local size -> 1 scale broadcast per
//     subgroup, coalesced BF16 writes into a caller-owned per-engine/per-stream
//     <= 10.1 MiB L2 scratch tile. Zero quants emit exact +0.0 (0x0000) BF16.
//     Recommended Grid: (ceil((rows * (cols / 32)) / 8), 1, 1), Local: 256.
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_dequant_q8_0_to_bf16(
    __global const uchar* src_q8,
    __global ushort* dst_bf16,
    int rows,
    int cols) {
  if (rows <= 0 || cols <= 0 || (cols & 31) != 0) return;
  size_t total_elems = (size_t)rows * (size_t)cols;
  size_t gid = (size_t)get_global_id(0);
  size_t gstride = (size_t)get_global_size(0);
  int lane = (int)get_sub_group_local_id();

  for (size_t idx = gid; idx < total_elems; idx += gstride) {
    size_t blk = idx >> 5u;
    uint in_blk = (uint)(idx & 31u);
    __global const uchar* bp = src_q8 + blk * 34u;
    float d0 = 0.0f;
    if (lane == 0) {
      ushort d_bits = (ushort)bp[0] | ((ushort)bp[1] << 8u);
      d0 = ze_f16_to_f32(d_bits);
    }
    float scale = sub_group_broadcast(d0, 0);
    char q = (char)bp[2u + in_blk];
    dst_bf16[idx] = (q == 0) ? (ushort)0u : ze_f32_to_bf16_rn(scale * (float)q);
  }
}

// ---------------------------------------------------------------------------
// 11b. Biweave Zero-Tail Clamp Helper for Gear-1 BF16 DPAS Padded Buffers.
//      Explicitly zeroes columns [active_cols .. stride) of every row (e.g.
//      Qwen4 ViT Block 134/135 tail [4304 .. 4352)) so uninitialized scratch
//      bytes can never trigger 0.0f * NaN = NaN on DPAS or corrupt Q8_1 amax.
//      Grid: (rows, 1, 1), Local: 64.
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_zero_tail_bf16_f32(
    __global float* buf_f32,
    __global ushort* buf_bf16,
    int rows,
    int stride,
    int active_cols) {
  int r = (int)get_group_id(0);
  if (r >= rows || active_cols < 0 || active_cols >= stride) return;
  size_t row_base = (size_t)r * (size_t)stride;
  int tid = (int)get_local_id(0);
  int lsize = (int)get_local_size(0);
  for (int c = active_cols + tid; c < stride; c += lsize) {
    if (buf_f32) buf_f32[row_base + (size_t)c] = 0.0f;
    if (buf_bf16) buf_bf16[row_base + (size_t)c] = (ushort)0u;
  }
}

inline void ze_biweave_store_elem(
    __global float* out_f32,
    __global ushort* out_bf16,
    size_t idx,
    float v,
    int in_active_n,
    int add_residual,
    int act_gelu) {
  if (!in_active_n) {
    if (out_f32) out_f32[idx] = 0.0f;
    if (out_bf16) out_bf16[idx] = (ushort)0u;
    return;
  }
  if (act_gelu == 1) v = ze_vis_gelu_exact(v);
  else if (act_gelu == 2) v = ze_vis_gelu_tanh(v);
  if (out_f32) {
    float res = add_residual ? (out_f32[idx] + v) : v;
    out_f32[idx] = res;
    if (out_bf16) out_bf16[idx] = ze_f32_to_bf16_rn(res);
  } else if (out_bf16) {
    out_bf16[idx] = ze_f32_to_bf16_rn(v);
  }
}

// ---------------------------------------------------------------------------
// 12. Biweave Direct Q8_0 Weight x F32/BF16 Activation Tiled GEMM (64x64x32).
//     Zero-spill GRF=128 FP32 tiled GEMM (canonical GGML_TYPE_Q8_0, no had128)
//     for Qwen3-ASR AuT and ViT fallback. Explicit float4 accumulators guarantee
//     priv=0, spill=0 on Intel Xe2.
//     - n_active > 0: explicitly clamps output columns [n_active .. N) to 0.
//     - k_active > 0: clamps loads for k >= k_active to 0 without reading X.
//     Grid: (ceil(N / 64), ceil(M / 64), 1), Local: 256 (16x16 threads x 4x4).
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_q8_0_gemm_f32(
    __global const float* X_f32,
    __global const ushort* X_bf16,
    __global const uchar* W_q8,
    __global const float* bias_f32,
    __global const ushort* bias_bf16,
    __global float* out_f32,
    __global ushort* out_bf16,
    int M, int N, int K,
    int add_residual, int act_gelu,
    int n_active, int k_active) {
  if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return;
  if (!X_f32 && !X_bf16) return;
  int tile_n = (int)get_group_id(0) * 64;
  int tile_m = (int)get_group_id(1) * 64;
  if (tile_n >= N || tile_m >= M) return;

  int n_lim = (n_active > 0 && n_active < N) ? n_active : N;
  int k_lim = (k_active > 0 && k_active < K) ? k_active : K;

  int tid = (int)get_local_id(0);
  int tx = tid & 15;             // 0..15 (N sub-lane, matches simd16 lane)
  int ty = tid >> 4;             // 0..15 (M sub-lane, matches subgroup id)
  int load_row = tid >> 2;       // 0..63
  int load_c = (tid & 3) << 3;   // 0, 8, 16, 24
  int g_m = tile_m + load_row;
  int g_n = tile_n + load_row;
  int nblk = K >> 5;
  size_t w_row_bytes = (size_t)nblk * 34u;

  // 16,896 B SLM total (stride 33 floats -> zero SLM bank conflicts).
  __local float sA[64][33];
  __local float sW[64][33];

  float4 acc0 = (float4)(0.0f);
  float4 acc1 = (float4)(0.0f);
  float4 acc2 = (float4)(0.0f);
  float4 acc3 = (float4)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (int blk = 0; blk < nblk; ++blk) {
    int k0 = blk << 5;
    int kc = k0 + load_c;
    if (g_m < M && kc < k_lim) {
      size_t x_off = (size_t)g_m * (size_t)K + (size_t)kc;
      if (X_f32) {
        __global const float* xp = X_f32 + x_off;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          sA[load_row][load_c + e] = (kc + e < k_lim) ? xp[e] : 0.0f;
        }
      } else {
        __global const ushort* xp = X_bf16 + x_off;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          sA[load_row][load_c + e] = (kc + e < k_lim) ? ze_bf16_to_f32(xp[e]) : 0.0f;
        }
      }
    } else {
      #pragma unroll
      for (int e = 0; e < 8; ++e) sA[load_row][load_c + e] = 0.0f;
    }

    if (g_n < n_lim && kc < k_lim) {
      __global const uchar* bp = W_q8 + (size_t)g_n * w_row_bytes + (size_t)blk * 34u;
      ushort d_bits = (ushort)bp[0] | ((ushort)bp[1] << 8u);
      float d = ze_f16_to_f32(d_bits);
      __global const uchar* qp = bp + 2u + load_c;
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        sW[load_row][load_c + e] = (kc + e < k_lim) ? (d * (float)((char)qp[e])) : 0.0f;
      }
    } else {
      #pragma unroll
      for (int e = 0; e < 8; ++e) sW[load_row][load_c + e] = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __attribute__((opencl_unroll_hint(4)))
    for (int k = 0; k < 32; ++k) {
      float4 wv = (float4)(
          sW[tx + 0][k], sW[tx + 16][k], sW[tx + 32][k], sW[tx + 48][k]);
      acc0 = fma((float4)(sA[ty + 0][k]),  wv, acc0);
      acc1 = fma((float4)(sA[ty + 16][k]), wv, acc1);
      acc2 = fma((float4)(sA[ty + 32][k]), wv, acc2);
      acc3 = fma((float4)(sA[ty + 48][k]), wv, acc3);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  int n0 = tile_n + tx;
  int n1 = n0 + 16;
  int n2 = n0 + 32;
  int n3 = n0 + 48;
  float b0 = (n0 < n_lim) ? (bias_f32 ? bias_f32[n0] : (bias_bf16 ? ze_bf16_to_f32(bias_bf16[n0]) : 0.0f)) : 0.0f;
  float b1 = (n1 < n_lim) ? (bias_f32 ? bias_f32[n1] : (bias_bf16 ? ze_bf16_to_f32(bias_bf16[n1]) : 0.0f)) : 0.0f;
  float b2 = (n2 < n_lim) ? (bias_f32 ? bias_f32[n2] : (bias_bf16 ? ze_bf16_to_f32(bias_bf16[n2]) : 0.0f)) : 0.0f;
  float b3 = (n3 < n_lim) ? (bias_f32 ? bias_f32[n3] : (bias_bf16 ? ze_bf16_to_f32(bias_bf16[n3]) : 0.0f)) : 0.0f;
  float4 bv = (float4)(b0, b1, b2, b3);

  #define ZE_BIWEAVE_Q8_STORE_ROW(ROW_OFF, ACC_V) do { \
    int out_m = tile_m + ty + (ROW_OFF); \
    if (out_m < M) { \
      float4 vv = (ACC_V) + bv; \
      size_t rbase = (size_t)out_m * (size_t)N; \
      if (n0 < N) ze_biweave_store_elem(out_f32, out_bf16, rbase + (size_t)n0, vv.s0, n0 < n_lim, add_residual, act_gelu); \
      if (n1 < N) ze_biweave_store_elem(out_f32, out_bf16, rbase + (size_t)n1, vv.s1, n1 < n_lim, add_residual, act_gelu); \
      if (n2 < N) ze_biweave_store_elem(out_f32, out_bf16, rbase + (size_t)n2, vv.s2, n2 < n_lim, add_residual, act_gelu); \
      if (n3 < N) ze_biweave_store_elem(out_f32, out_bf16, rbase + (size_t)n3, vv.s3, n3 < n_lim, add_residual, act_gelu); \
    } \
  } while (0)

  ZE_BIWEAVE_Q8_STORE_ROW(0, acc0);
  ZE_BIWEAVE_Q8_STORE_ROW(16, acc1);
  ZE_BIWEAVE_Q8_STORE_ROW(32, acc2);
  ZE_BIWEAVE_Q8_STORE_ROW(48, acc3);

  #undef ZE_BIWEAVE_Q8_STORE_ROW
}

// ---------------------------------------------------------------------------
// 13. Biweave BF16 <-> FP32 Vector Casts & Tiled FP32 GEMM (Conv2d + Projectors)
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_bf16_to_f32(
    __global const ushort* src_bf16,
    __global float* dst_f32,
    int n) {
  int idx = (int)get_global_id(0);
  if (idx < n) dst_f32[idx] = ze_bf16_to_f32(src_bf16[idx]);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_f32_to_bf16(
    __global const float* src_f32,
    __global ushort* dst_bf16,
    int n) {
  int idx = (int)get_global_id(0);
  if (idx < n) dst_bf16[idx] = ze_f32_to_bf16_rn(src_f32[idx]);
}

// Grid: (ceil(N / 64), ceil(M / 64), 1), Local: 256.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_f32_gemm_tiled(
    __global const float* X_f32,
    __global const float* W_f32,
    __global const float* bias_f32,
    __global float* out_f32,
    int M, int N, int K,
    int add_residual, int act_gelu) {
  if (M <= 0 || N <= 0 || K <= 0 || !X_f32 || !W_f32 || !out_f32) return;
  int tile_n = (int)get_group_id(0) * 64;
  int tile_m = (int)get_group_id(1) * 64;
  if (tile_n >= N || tile_m >= M) return;

  int tid = (int)get_local_id(0);
  int tx = tid & 15;
  int ty = tid >> 4;
  int load_row = tid >> 2;
  int load_c = (tid & 3) << 2;
  int g_m = tile_m + load_row;
  int g_n = tile_n + load_row;

  __local float sA[64][17];
  __local float sW[64][17];

  float4 acc0 = (float4)(0.0f);
  float4 acc1 = (float4)(0.0f);
  float4 acc2 = (float4)(0.0f);
  float4 acc3 = (float4)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (int k0 = 0; k0 < K; k0 += 16) {
    int kc = k0 + load_c;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      sA[load_row][load_c + e] =
          (g_m < M && (kc + e) < K) ? X_f32[(size_t)g_m * (size_t)K + (size_t)(kc + e)] : 0.0f;
      sW[load_row][load_c + e] =
          (g_n < N && (kc + e) < K) ? W_f32[(size_t)g_n * (size_t)K + (size_t)(kc + e)] : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      float4 wv = (float4)(sW[tx + 0][k], sW[tx + 16][k], sW[tx + 32][k], sW[tx + 48][k]);
      acc0 = fma((float4)(sA[ty + 0][k]),  wv, acc0);
      acc1 = fma((float4)(sA[ty + 16][k]), wv, acc1);
      acc2 = fma((float4)(sA[ty + 32][k]), wv, acc2);
      acc3 = fma((float4)(sA[ty + 48][k]), wv, acc3);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  int n0 = tile_n + tx, n1 = n0 + 16, n2 = n0 + 32, n3 = n0 + 48;
  float4 bv = (float4)(
      (bias_f32 && n0 < N) ? bias_f32[n0] : 0.0f,
      (bias_f32 && n1 < N) ? bias_f32[n1] : 0.0f,
      (bias_f32 && n2 < N) ? bias_f32[n2] : 0.0f,
      (bias_f32 && n3 < N) ? bias_f32[n3] : 0.0f);

  #define ZE_BIWEAVE_F32_STORE_ROW(ROW_OFF, ACC_V) do { \
    int out_m = tile_m + ty + (ROW_OFF); \
    if (out_m < M) { \
      float4 vv = (ACC_V) + bv; \
      size_t rbase = (size_t)out_m * (size_t)N; \
      if (n0 < N) ze_biweave_store_elem(out_f32, 0, rbase + (size_t)n0, vv.s0, 1, add_residual, act_gelu); \
      if (n1 < N) ze_biweave_store_elem(out_f32, 0, rbase + (size_t)n1, vv.s1, 1, add_residual, act_gelu); \
      if (n2 < N) ze_biweave_store_elem(out_f32, 0, rbase + (size_t)n2, vv.s2, 1, add_residual, act_gelu); \
      if (n3 < N) ze_biweave_store_elem(out_f32, 0, rbase + (size_t)n3, vv.s3, 1, add_residual, act_gelu); \
    } \
  } while (0)

  ZE_BIWEAVE_F32_STORE_ROW(0, acc0);
  ZE_BIWEAVE_F32_STORE_ROW(16, acc1);
  ZE_BIWEAVE_F32_STORE_ROW(32, acc2);
  ZE_BIWEAVE_F32_STORE_ROW(48, acc3);

  #undef ZE_BIWEAVE_F32_STORE_ROW
}

// ---------------------------------------------------------------------------
// 14. Biweave Qwen3-ASR AuT GPU Kernels: FP32 LayerNorm, Conv2d Helpers & SDPA
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_layernorm_f32(
    __global const float* in_f32,
    __global const float* ln_w,
    __global const float* ln_b,
    __global float* out_f32,
    int rows, int D, float eps) {
  int r = (int)get_group_id(0);
  if (r >= rows) return;
  int tid = (int)get_local_id(0);
  __global const float* xrow = in_f32 + (size_t)r * (size_t)D;
  __global float* yrow = out_f32 + (size_t)r * (size_t)D;
  __local float s16[16];

  float lsum = 0.0f;
  for (int c = tid; c < D; c += 256) lsum += xrow[c];
  float mean = ze_wg256_sum(lsum, s16, tid) / (float)D;

  float lvar = 0.0f;
  for (int c = tid; c < D; c += 256) {
    float d = xrow[c] - mean;
    lvar = fma(d, d, lvar);
  }
  float inv_std = rsqrt(ze_wg256_sum(lvar, s16, tid) / (float)D + eps);
  for (int c = tid; c < D; c += 256) {
    yrow[c] = (xrow[c] - mean) * inv_std * ln_w[c] + ln_b[c];
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_im2col_k3_s2_p1_f32(
    __global const float* src,
    __global float* col,
    int B, int C_in, int H_in, int W_in, int H_out, int W_out) {
  int K = C_in * 9;
  int k = (int)get_group_id(0) * 128 + (int)get_local_id(0);
  int row = (int)get_group_id(1);
  int out_hw = H_out * W_out;
  if (k >= K || row >= B * out_hw) return;

  int b = row / out_hw;
  int rem = row - b * out_hw;
  int oh = rem / W_out;
  int ow = rem - oh * W_out;
  int ic = k / 9;
  int k9 = k - ic * 9;
  int kh = k9 / 3;
  int kw = k9 - kh * 3;
  int ih = oh * 2 - 1 + kh;
  int iw = ow * 2 - 1 + kw;

  float val = 0.0f;
  if (ih >= 0 && ih < H_in && iw >= 0 && iw < W_in) {
    size_t src_off = (((size_t)b * (size_t)C_in + (size_t)ic) * (size_t)H_in + (size_t)ih) *
                         (size_t)W_in + (size_t)iw;
    val = src[src_off];
  }
  col[(size_t)row * (size_t)K + (size_t)k] = val;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_nhwc_to_nchw_f32(
    __global const float* src,
    __global float* dst,
    int B, int HW, int C) {
  int c = (int)get_group_id(0) * 256 + (int)get_local_id(0);
  int row = (int)get_group_id(1);
  if (c >= C || row >= B * HW) return;
  int b = row / HW;
  int hw = row - b * HW;
  dst[((size_t)b * (size_t)C + (size_t)c) * (size_t)HW + (size_t)hw] =
      src[(size_t)row * (size_t)C + (size_t)c];
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_aut_unpad_f32(
    __global const float* src_nhwc,
    __global const int* tok_chunk,
    __global const int* tok_t,
    __global float* dst,
    int N, int F3, int T3, int C) {
  int CF = C * F3;
  int idx = (int)get_group_id(0) * 256 + (int)get_local_id(0);
  int tok = (int)get_group_id(1);
  if (idx >= CF || tok >= N) return;
  int c = idx / F3;
  int f = idx - c * F3;
  int b = tok_chunk[tok];
  int t = tok_t[tok];
  size_t src_off = (((size_t)b * (size_t)F3 + (size_t)f) * (size_t)T3 + (size_t)t) *
                       (size_t)C + (size_t)c;
  dst[(size_t)tok * (size_t)CF + (size_t)idx] = src_nhwc[src_off];
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_aut_add_pos_f32(
    __global float* hidden,
    __global const float* pos_table,
    __global const int* tok_t,
    int N, int D) {
  int d = (int)get_group_id(0) * 256 + (int)get_local_id(0);
  int tok = (int)get_group_id(1);
  if (d >= D || tok >= N) return;
  int pt = tok_t[tok];
  hidden[(size_t)tok * (size_t)D + (size_t)d] += pos_table[(size_t)pt * (size_t)D + (size_t)d];
}

// Grid: (ceil(max_seg_len / 4), n_heads, n_segs), Local: 128.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_aut_attn_f32(
    __global const float* q_f32,
    __global const float* k_f32,
    __global const float* v_f32,
    __global const int* cu_lens,
    __global float* out_f32,
    int H, int head_dim, int n_segs, float scale) {
  int seg = (int)get_group_id(2);
  int h = (int)get_group_id(1);
  if (seg >= n_segs || h >= H || head_dim > 96) return;

  int seg_start = cu_lens[seg];
  int seg_end = cu_lens[seg + 1];
  int seg_len = seg_end - seg_start;
  int q_base_rel = (int)get_group_id(0) * 4;
  if (q_base_rel >= seg_len) return;

  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int q_row = sg >> 1;
  int r_par = sg & 1;
  int row_stride = H * head_dim;
  int h_off = h * head_dim;
  int q_rel = q_base_rel + q_row;
  int q_valid = (q_rel < seg_len);
  int q_idx = seg_start + q_rel;

  float q_reg[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float o_acc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float lscale = scale * ZE_LOG2E;
  if (q_valid) {
    __global const float* qp = q_f32 + (size_t)q_idx * (size_t)row_stride + (size_t)h_off;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
      int d = lane + j * 16;
      if (d < head_dim) q_reg[j] = qp[d] * lscale;
    }
  }
  float m_run = -1e30f;
  float l_run = 0.0f;

  __local float sK[32][100];
  __local float sV[32][100];
  __local float sM[4][2];
  __local float sL[4][2];

  for (int k0 = 0; k0 < seg_len; k0 += 32) {
    int k_cnt = min(32, seg_len - k0);
    for (int idx = tid; idx < k_cnt * head_dim; idx += 128) {
      int r = idx / head_dim;
      int d = idx - r * head_dim;
      size_t goff = (size_t)(seg_start + k0 + r) * (size_t)row_stride + (size_t)h_off + (size_t)d;
      sK[r][d] = k_f32[goff];
      sV[r][d] = v_f32[goff];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (q_valid) {
      for (int r = r_par; r < k_cnt; r += 2) {
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
          int d = lane + j * 16;
          if (d < head_dim) dot = fma(q_reg[j], sK[r][d], dot);
        }
        float score = sub_group_reduce_add(dot);
        float m_new = fmax(m_run, score);
        float alpha = exp2(m_run - m_new);
        float p = exp2(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
          int d = lane + j * 16;
          if (d < head_dim) o_acc[j] = fma(p, sV[r][d], o_acc[j] * alpha);
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  __local float* sO = (__local float*)sK;
  if (lane == 0) { sM[q_row][r_par] = m_run; sL[q_row][r_par] = l_run; }
  __local float* my_o = sO + (size_t)(q_row * 2 + r_par) * 96u;
  #pragma unroll
  for (int j = 0; j < 6; ++j) my_o[lane + j * 16] = o_acc[j];
  barrier(CLK_LOCAL_MEM_FENCE);

  if (q_valid && r_par == 0) {
    float m0 = sM[q_row][0], m1 = sM[q_row][1];
    float l0 = sL[q_row][0], l1 = sL[q_row][1];
    float nm = fmax(m0, m1);
    float w0 = (l0 > 0.0f) ? exp2(m0 - nm) : 0.0f;
    float w1 = (l1 > 0.0f) ? exp2(m1 - nm) : 0.0f;
    float den = l0 * w0 + l1 * w1;
    float inv_l = (den > 0.0f) ? (1.0f / den) : 0.0f;
    __local const float* o0p = sO + (size_t)(q_row * 2 + 0) * 96u;
    __local const float* o1p = sO + (size_t)(q_row * 2 + 1) * 96u;
    __global float* op = out_f32 + (size_t)q_idx * (size_t)row_stride + (size_t)h_off;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
      int d = lane + j * 16;
      if (d < head_dim) op[d] = (o0p[d] * w0 + o1p[d] * w1) * inv_l;
    }
  }
}

// ---------------------------------------------------------------------------
// 15. GPU Vision Preprocess: Separable Antialiased Bicubic RGB Resize +
//     Normalize + Locked (t, bh, bw, mh, mw) Block-Ordered 2D/3D Patchify
// ---------------------------------------------------------------------------
inline float ze_bw_bicubic_weight(float x) {
  float ax = fabs(x);
  float a = -0.5f;
  if (ax < 1.0f) return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
  if (ax < 2.0f) return (((a * ax - 5.0f * a) * ax + 8.0f * a) * ax - 4.0f * a);
  return 0.0f;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_resize_bicubic_h_f32(
    __global const float* src_rgb,
    __global float* tmp_rgb,
    int src_w, int src_h, int dst_w, int antialias) {
  int dx = (int)get_global_id(0);
  int sy = (int)get_global_id(1);
  if (dx >= dst_w || sy >= src_h) return;

  size_t dst_off = ((size_t)sy * (size_t)dst_w + (size_t)dx) * 3u;
  if (src_w == dst_w) {
    size_t src_off = ((size_t)sy * (size_t)src_w + (size_t)dx) * 3u;
    tmp_rgb[dst_off + 0u] = src_rgb[src_off + 0u];
    tmp_rgb[dst_off + 1u] = src_rgb[src_off + 1u];
    tmp_rgb[dst_off + 2u] = src_rgb[src_off + 2u];
    return;
  }

  float scale_x = (float)src_w / (float)dst_w;
  float fscale_x = (antialias != 0 && scale_x > 1.0f) ? scale_x : 1.0f;
  float support_x = 2.0f * fscale_x;
  float center = ((float)dx + 0.5f) * scale_x - 0.5f;
  int x_min = max(0, (int)floor(center - support_x));
  int x_max = min(src_w - 1, (int)ceil(center + support_x));

  float wsum = 0.0f;
  for (int sx = x_min; sx <= x_max; ++sx) {
    wsum += ze_bw_bicubic_weight(((float)sx - center) / fscale_x);
  }
  float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 0.0f;

  float r = 0.0f, g = 0.0f, b = 0.0f;
  size_t srow = (size_t)sy * (size_t)src_w * 3u;
  for (int sx = x_min; sx <= x_max; ++sx) {
    float w = ze_bw_bicubic_weight(((float)sx - center) / fscale_x) * inv_w;
    size_t idx = srow + (size_t)sx * 3u;
    r = fma(src_rgb[idx + 0u], w, r);
    g = fma(src_rgb[idx + 1u], w, g);
    b = fma(src_rgb[idx + 2u], w, b);
  }
  tmp_rgb[dst_off + 0u] = r;
  tmp_rgb[dst_off + 1u] = g;
  tmp_rgb[dst_off + 2u] = b;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_resize_v_patchify(
    __global const float* tmp0_rgb,
    __global const float* tmp1_rgb,
    __global float* out_2d_f32,
    __global float* out_3d_f32,
    __global ushort* out_3d_bf16,
    int src_h, int dst_w, int dst_h, int t_idx,
    int patch_size, int merge_size, int antialias,
    float mean0, float mean1, float mean2,
    float inv_std0, float inv_std1, float inv_std2) {
  int dx = (int)get_global_id(0);
  int dy = (int)get_global_id(1);
  if (dx >= dst_w || dy >= dst_h) return;

  float r0 = 0.0f, g0 = 0.0f, b0 = 0.0f;
  float r1 = 0.0f, g1 = 0.0f, b1 = 0.0f;
  int has_f1 = (tmp1_rgb != 0);

  if (src_h == dst_h) {
    size_t off = ((size_t)dy * (size_t)dst_w + (size_t)dx) * 3u;
    r0 = tmp0_rgb[off + 0u];
    g0 = tmp0_rgb[off + 1u];
    b0 = tmp0_rgb[off + 2u];
    if (has_f1) {
      r1 = tmp1_rgb[off + 0u];
      g1 = tmp1_rgb[off + 1u];
      b1 = tmp1_rgb[off + 2u];
    }
  } else {
    float scale_y = (float)src_h / (float)dst_h;
    float fscale_y = (antialias != 0 && scale_y > 1.0f) ? scale_y : 1.0f;
    float support_y = 2.0f * fscale_y;
    float center = ((float)dy + 0.5f) * scale_y - 0.5f;
    int y_min = max(0, (int)floor(center - support_y));
    int y_max = min(src_h - 1, (int)ceil(center + support_y));

    float wsum = 0.0f;
    for (int sy = y_min; sy <= y_max; ++sy) {
      wsum += ze_bw_bicubic_weight(((float)sy - center) / fscale_y);
    }
    float inv_w = (wsum > 1e-8f) ? (1.0f / wsum) : 0.0f;

    for (int sy = y_min; sy <= y_max; ++sy) {
      float w = ze_bw_bicubic_weight(((float)sy - center) / fscale_y) * inv_w;
      size_t off = ((size_t)sy * (size_t)dst_w + (size_t)dx) * 3u;
      r0 = fma(tmp0_rgb[off + 0u], w, r0);
      g0 = fma(tmp0_rgb[off + 1u], w, g0);
      b0 = fma(tmp0_rgb[off + 2u], w, b0);
      if (has_f1) {
        r1 = fma(tmp1_rgb[off + 0u], w, r1);
        g1 = fma(tmp1_rgb[off + 1u], w, g1);
        b1 = fma(tmp1_rgb[off + 2u], w, b1);
      }
    }
  }

  float v0_0 = (clamp(r0, 0.0f, 1.0f) - mean0) * inv_std0;
  float v0_1 = (clamp(g0, 0.0f, 1.0f) - mean1) * inv_std1;
  float v0_2 = (clamp(b0, 0.0f, 1.0f) - mean2) * inv_std2;

  float v1_0 = has_f1 ? ((clamp(r1, 0.0f, 1.0f) - mean0) * inv_std0) : v0_0;
  float v1_1 = has_f1 ? ((clamp(g1, 0.0f, 1.0f) - mean1) * inv_std1) : v0_1;
  float v1_2 = has_f1 ? ((clamp(b1, 0.0f, 1.0f) - mean2) * inv_std2) : v0_2;

  int P = patch_size;
  int M = merge_size;
  int gy = dy / P;
  int py = dy % P;
  int gx = dx / P;
  int px = dx % P;
  int bh = gy / M;
  int mh = gy % M;
  int bw = gx / M;
  int mw = gx % M;
  int merged_h = dst_h / (P * M);
  int merged_w = dst_w / (P * M);

  size_t patch_idx = (size_t)(((((t_idx * merged_h + bh) * merged_w + bw) * M + mh) * M + mw));
  size_t pp = (size_t)(py * P + px);
  size_t pp_area = (size_t)(P * P);

  if (out_2d_f32) {
    __global float* dst2 = out_2d_f32 + patch_idx * (3u * pp_area);
    dst2[0u * pp_area + pp] = v0_0;
    dst2[1u * pp_area + pp] = v0_1;
    dst2[2u * pp_area + pp] = v0_2;
  }
  if (out_3d_f32) {
    __global float* dst3 = out_3d_f32 + patch_idx * (6u * pp_area);
    dst3[0u * pp_area + pp] = v0_0;
    dst3[1u * pp_area + pp] = v1_0;
    dst3[2u * pp_area + pp] = v0_1;
    dst3[3u * pp_area + pp] = v1_1;
    dst3[4u * pp_area + pp] = v0_2;
    dst3[5u * pp_area + pp] = v1_2;
  }
  if (out_3d_bf16) {
    __global ushort* dstb = out_3d_bf16 + patch_idx * (6u * pp_area);
    dstb[0u * pp_area + pp] = ze_f32_to_bf16_rn(v0_0);
    dstb[1u * pp_area + pp] = ze_f32_to_bf16_rn(v1_0);
    dstb[2u * pp_area + pp] = ze_f32_to_bf16_rn(v0_1);
    dstb[3u * pp_area + pp] = ze_f32_to_bf16_rn(v1_1);
    dstb[4u * pp_area + pp] = ze_f32_to_bf16_rn(v0_2);
    dstb[5u * pp_area + pp] = ze_f32_to_bf16_rn(v1_2);
  }
}

// ---------------------------------------------------------------------------
// 16. GPU Audio Preprocess: 16 kHz Reflect-Pad + Periodic Hann STFT (400/160)
//     + Slaney Whisper-128 Mel Filterbank + Log10 + Global Max-8 Clamp + Chunk Pack
// ---------------------------------------------------------------------------
inline int ze_bw_reflect_index(int raw_i, int n_samples) {
  if (n_samples <= 1) return 0;
  int idx = raw_i;
  while (idx < 0 || idx >= n_samples) {
    if (idx < 0) idx = -idx;
    if (idx >= n_samples) idx = 2 * (n_samples - 1) - idx;
  }
  return idx;
}

inline float ze_wg256_max(float v, __local float* s16, int tid) {
  int sg = tid >> 4;
  int lane = tid & 15;
  float smx = sub_group_reduce_max(v);
  if (lane == 0) s16[sg] = smx;
  barrier(CLK_LOCAL_MEM_FENCE);
  float top = (sg == 0) ? sub_group_reduce_max(s16[lane]) : -1e30f;
  if (tid == 0) s16[0] = top;
  barrier(CLK_LOCAL_MEM_FENCE);
  return s16[0];
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_whisper_stft_mel_f32(
    __global const float* pcm,
    __global const float* w_cos,
    __global const float* w_sin,
    __global const float* mel_filters,
    __global float* out_mel,
    __global float* frame_max,
    int n_samples, int total_frames, int num_mel_bins) {
  int t = (int)get_group_id(0);
  if (t >= total_frames) return;
  int tid = (int)get_local_id(0);

  __local float s_pcm[400];
  __local float s_mag2[201];
  __local float s16[16];

  int base_i = t * 160 - 200;
  for (int n = tid; n < 400; n += 256) {
    s_pcm[n] = (n_samples > 0) ? pcm[ze_bw_reflect_index(base_i + n, n_samples)] : 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (tid < 201) {
    __global const float* wc = w_cos + (size_t)tid * 400u;
    __global const float* ws = w_sin + (size_t)tid * 400u;
    float re = 0.0f, im = 0.0f;
    for (int n = 0; n < 400; ++n) {
      float x = s_pcm[n];
      re = fma(x, wc[n], re);
      im = fma(x, ws[n], im);
    }
    s_mag2[tid] = fma(re, re, im * im);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  float my_lm = -1e30f;
  if (tid < num_mel_bins) {
    __global const float* mf = mel_filters + (size_t)tid * 201u;
    float e = 0.0f;
    for (int k = 0; k < 201; ++k) e = fma(mf[k], s_mag2[k], e);
    my_lm = log10(fmax(1e-10f, e));
    out_mel[(size_t)tid * (size_t)total_frames + (size_t)t] = my_lm;
  }
  float tot_mx = ze_wg256_max(my_lm, s16, tid);
  if (tid == 0) frame_max[t] = tot_mx;
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_whisper_logmel_norm_f32(
    __global float* mel,
    __global const float* frame_max,
    int total_frames, int num_mel_bins) {
  int tid = (int)get_local_id(0);
  __local float s16[16];
  float local_mx = -1e30f;
  for (int t = tid; t < total_frames; t += 256) {
    local_mx = fmax(local_mx, frame_max[t]);
  }
  float floor_val = ze_wg256_max(local_mx, s16, tid) - 8.0f;
  size_t total = (size_t)num_mel_bins * (size_t)total_frames;
  size_t idx = (size_t)get_group_id(0) * 256u + (size_t)tid;
  if (idx < total) {
    mel[idx] = (fmax(mel[idx], floor_val) + 4.0f) * 0.25f;
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_biweave_pack_mel_chunks_f32(
    __global const float* mel,
    __global const int* chunk_starts,
    __global const int* chunk_lens,
    __global float* x0_padded,
    int B, int F0, int T0, int mel_frames) {
  int t = (int)get_group_id(0) * 64 + (int)get_local_id(0);
  int f = (int)get_group_id(1);
  int b = (int)get_group_id(2);
  if (t >= T0 || f >= F0 || b >= B) return;

  int cstart = chunk_starts[b];
  int clen = chunk_lens[b];
  float val = (t < clen) ? mel[(size_t)f * (size_t)mel_frames + (size_t)(cstart + t)] : 0.0f;
  x0_padded[((size_t)b * (size_t)F0 + (size_t)f) * (size_t)T0 + (size_t)t] = val;
}

#endif
