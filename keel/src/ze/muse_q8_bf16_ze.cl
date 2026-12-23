// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Intel Xe2 (bmg-g31 / bmg-g21) Q8_0 SOA & BF16 Linear Kernels.
//
// Powers all 104 Q8_0 k/v projections, Q8_0 256-pad lm_head [202240, 6656],
// and BF16 DFlash-2 assistant projections with zero register spills.

#ifndef ANNUL_MUSE_Q8_BF16_ZE_CL
#define ANNUL_MUSE_Q8_BF16_ZE_CL

#include "muse_core_ze.cl"

// ---------------------------------------------------------------------------
// 1. Q8_0 SOA x Q8_1 GEMV M=1 (Grid: (ceil(N/8), 1, 1), Local: 128)
//    4 logical 32-lane groups (8 simd16 subgroups), 2 rows per group = 8 rows/WG.
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_hearth_q8_0_gemv_m1(
    __global const uchar* W_qs,
    __global const ushort* W_d,
    int d_row_stride,
    __global const float* bias,
    __global const char* X_qs,
    __global const float* X_d,
    __global float* Y,
    int N,
    int K,
    int add_residual) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int wave = tid >> 5;
  int lane32 = tid & 31;
  int n0 = ((int)get_group_id(0) * 4 + wave) * 2;
  int has0 = (n0 < N);
  int has1 = (n0 + 1 < N);

  int nblk = K >> 5;
  __global const uint4* wq0 =
      has0 ? (__global const uint4*)(W_qs + (size_t)n0 * (size_t)K) : 0;
  __global const uint4* wq1 =
      has1 ? (__global const uint4*)(W_qs + (size_t)(n0 + 1) * (size_t)K) : 0;
  __global const ushort* wd0 =
      has0 ? (W_d + (size_t)n0 * (size_t)d_row_stride) : 0;
  __global const ushort* wd1 =
      has1 ? (W_d + (size_t)(n0 + 1) * (size_t)d_row_stride) : 0;
  __global const uint4* xq = (__global const uint4*)X_qs;

  int blk_off = lane32 >> 1;
  int half_id = lane32 & 1;
  float a0 = 0.0f, a1 = 0.0f;
  if (has0) {
    for (int b = blk_off; b < nblk; b += 16) {
      int idx16 = (b << 1) + half_id;
      uint4 xv = xq[idx16];
      float xs = X_d[b];
      uint4 q0 = wq0[idx16];
      float d0 = ze_f16_to_f32(wd0[b]) * xs;
      a0 = fma(d0, (float)ze_sdot16(q0, xv), a0);
      if (has1) {
        uint4 q1 = wq1[idx16];
        float d1 = ze_f16_to_f32(wd1[b]) * xs;
        a1 = fma(d1, (float)ze_sdot16(q1, xv), a1);
      }
    }
  }
  a0 = sub_group_reduce_add(a0);
  a1 = sub_group_reduce_add(a1);
  __local float s0[8];
  __local float s1[8];
  if (lane == 0) {
    s0[sg] = a0;
    s1[sg] = a1;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane32 == 0 && has0) {
    float v0 = s0[wave * 2] + s0[wave * 2 + 1] + (bias ? bias[n0] : 0.0f);
    Y[n0] = add_residual ? (Y[n0] + v0) : v0;
    if (has1) {
      float v1 = s1[wave * 2] + s1[wave * 2 + 1] + (bias ? bias[n0 + 1] : 0.0f);
      Y[n0 + 1] = add_residual ? (Y[n0 + 1] + v1) : v1;
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Q8_0 SOA x Q8_1 GEMV Multi M<=16 (Grid: (ceil(N/4), 1, 1), Local: 128)
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_hearth_q8_0_gemv_multi(
    __global const uchar* W_qs,
    __global const ushort* W_d,
    int d_row_stride,
    __global const float* bias,
    __global const char* X_qs,
    __global const float* X_d,
    __global float* Y,
    int M,
    int N,
    int K,
    int add_residual) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int wave = tid >> 5;
  int lane32 = tid & 31;
  int n = (int)get_group_id(0) * 4 + wave;
  int active = (n < N);
  int nblk = K >> 5;
  __global const uint4* wq =
      active ? (__global const uint4*)(W_qs + (size_t)n * (size_t)K) : 0;
  __global const ushort* wd =
      active ? (W_d + (size_t)n * (size_t)d_row_stride) : 0;
  int blk_off = lane32 >> 1;
  int half_id = lane32 & 1;

  float acc[16];
  for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
  if (active) {
    __attribute__((opencl_unroll_hint(1)))
    for (int b = blk_off; b < nblk; b += 16) {
      int idx16 = (b << 1) + half_id;
      uint4 q16 = wq[idx16];
      float d = ze_f16_to_f32(wd[b]);
      for (int m = 0; m < M && m < 16; ++m) {
        uint4 xv = ((__global const uint4*)(X_qs + (size_t)m * (size_t)K))[idx16];
        float xs = X_d[(size_t)m * (size_t)nblk + (size_t)b];
        acc[m] = fma(d * xs, (float)ze_sdot16(q16, xv), acc[m]);
      }
    }
  }
  __local float sr[8];
  float b0 = (active && bias) ? bias[n] : 0.0f;
  for (int m = 0; m < M && m < 16; ++m) {
    float s = sub_group_reduce_add(acc[m]);
    if (lane == 0) sr[sg] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane32 == 0 && active) {
      float tot = sr[wave * 2] + sr[wave * 2 + 1] + b0;
      size_t i0 = (size_t)m * (size_t)N + (size_t)n;
      Y[i0] = add_residual ? (Y[i0] + tot) : tot;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// ---------------------------------------------------------------------------
// 3. Q8_0 SOA x FP16 GEMM (M<=16): k_muse_q8_0_wmma16
//    Grid: (ceil(N/64), 1, 1), Local: 128 (8 simd16 subgroups, 8 rows/subgroup).
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_q8_0_wmma16(
    __global const uchar* w_qs,
    __global const ushort* w_d,
    int d_stride,
    __global const ushort* x_f16,
    __global float* y,
    int M,
    int N,
    int K,
    int add_res) {
  int wg_n = (int)get_group_id(0) * 64;
  if (wg_n >= N || M <= 0) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int nblk = K >> 5;
  // Each thread owns 1 N-row? 128 threads, 64 rows -> 2 threads per row (r = tid & 63, k_half = tid >> 6)!
  int r = tid & 63;
  int kh = tid >> 6;
  int gn = wg_n + r;
  int active = (gn < N);

  __local float sX[16][32];
  float acc[16];
  for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

  __global const char* wr = active ? ((__global const char*)w_qs + (size_t)gn * (size_t)K) : 0;
  __global const ushort* dr = active ? (w_d + (size_t)gn * (size_t)d_stride) : 0;

  __attribute__((opencl_unroll_hint(1)))
  for (int b = 0; b < nblk; ++b) {
    // Load [M, 32] FP16 -> F32 into SLM (512 elems across 128 threads = 4/thr)
    for (int idx = tid; idx < M * 32; idx += 128) {
      int m = idx >> 5;
      int k = idx & 31;
      sX[m][k] = ze_f16_to_f32(x_f16[(size_t)m * (size_t)K + (size_t)(b * 32 + k)]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active) {
      float d = ze_f16_to_f32(dr[b]);
      int k0 = kh * 16;
      float wv[16];
      __global const char* wb = wr + (size_t)(b * 32 + k0);
      for (int i = 0; i < 16; ++i) wv[i] = d * (float)wb[i];
      for (int m = 0; m < M && m < 16; ++m) {
        float s = 0.0f;
        for (int i = 0; i < 16; ++i) s = fma(wv[i], sX[m][k0 + i], s);
        acc[m] += s;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  __local float sOut[64];
  for (int m = 0; m < M && m < 16; ++m) {
    if (kh == 1) sOut[r] = acc[m];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (kh == 0 && active) {
      float v = acc[m] + sOut[r];
      size_t oi = (size_t)m * (size_t)N + (size_t)gn;
      y[oi] = add_res ? (y[oi] + v) : v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  (void)sg;
  (void)lane;
}

// ---------------------------------------------------------------------------
// 4. Q8_0 SOA x BF16 GEMM (M>=17): k_hearth_q8_0_wmma64
//    Grid: (ceil(N/64), ceil(M/64), 1), Local: 128.
//    Tile 64x64: processes 4 sub-blocks of M=16 so SLM stays tiny (2 KiB) & 0 spills!
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_hearth_q8_0_wmma64(
    __global const uchar* W_qs,
    __global const ushort* W_d,
    int d_row_stride,
    __global const float* bias,
    __global const ushort* X_bf16,
    __global float* Y,
    int M,
    int N,
    int K,
    int add_residual) {
  int wg_n = (int)get_group_id(0) * 64;
  int m_tile0 = (int)get_group_id(1) * 64;
  if (wg_n >= N || m_tile0 >= M) return;
  int tid = (int)get_local_id(0);
  int r = tid & 63;
  int kh = tid >> 6;
  int gn = wg_n + r;
  int active = (gn < N);
  int nblk = K >> 5;
  __global const char* wr = active ? ((__global const char*)W_qs + (size_t)gn * (size_t)K) : 0;
  __global const ushort* dr = active ? (W_d + (size_t)gn * (size_t)d_row_stride) : 0;
  float b_val = (active && bias) ? bias[gn] : 0.0f;

  __local float sX[16][32];
  __local float sOut[64];

  for (int m_sub = 0; m_sub < 64; m_sub += 16) {
    int m_base = m_tile0 + m_sub;
    int m_rem = min(16, M - m_base);
    if (m_rem <= 0) break;
    float acc[16];
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int b = 0; b < nblk; ++b) {
      for (int idx = tid; idx < m_rem * 32; idx += 128) {
        int m = idx >> 5;
        int k = idx & 31;
        sX[m][k] = ze_bf16_to_f32(X_bf16[(size_t)(m_base + m) * (size_t)K + (size_t)(b * 32 + k)]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (active) {
        float d = ze_f16_to_f32(dr[b]);
        int k0 = kh * 16;
        float wv[16];
        __global const char* wb = wr + (size_t)(b * 32 + k0);
        for (int i = 0; i < 16; ++i) wv[i] = d * (float)wb[i];
        for (int m = 0; m < m_rem; ++m) {
          float s = 0.0f;
          for (int i = 0; i < 16; ++i) s = fma(wv[i], sX[m][k0 + i], s);
          acc[m] += s;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int m = 0; m < m_rem; ++m) {
      if (kh == 1) sOut[r] = acc[m];
      barrier(CLK_LOCAL_MEM_FENCE);
      if (kh == 0 && active) {
        float v = acc[m] + sOut[r] + b_val;
        size_t oi = (size_t)(m_base + m) * (size_t)N + (size_t)gn;
        Y[oi] = add_residual ? (Y[oi] + v) : v;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

// ---------------------------------------------------------------------------
// 5. BF16 Linear Kernels (DFlash-2 Assistant & BF16 Fallback)
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_hearth_bf16_gemv_m1(
    __global const ushort* W,
    __global const float* bias,
    __global const float* X,
    __global float* Y,
    int N,
    int K,
    int add_residual) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int wave = tid >> 5;
  int lane32 = tid & 31;
  int n0 = ((int)get_group_id(0) * 4 + wave) * 2;
  int has0 = (n0 < N);
  int has1 = (n0 + 1 < N);
  __global const ushort* w0 = has0 ? (W + (size_t)n0 * (size_t)K) : 0;
  __global const ushort* w1 = has1 ? (W + (size_t)(n0 + 1) * (size_t)K) : 0;
  float a0 = 0.0f, a1 = 0.0f;
  if (has0) {
    for (int c = lane32; c < K; c += 32) {
      float xv = X[c];
      a0 = fma(ze_bf16_to_f32(w0[c]), xv, a0);
      if (has1) a1 = fma(ze_bf16_to_f32(w1[c]), xv, a1);
    }
  }
  a0 = sub_group_reduce_add(a0);
  a1 = sub_group_reduce_add(a1);
  __local float s0[8];
  __local float s1[8];
  if (lane == 0) { s0[sg] = a0; s1[sg] = a1; }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane32 == 0 && has0) {
    float v0 = s0[wave * 2] + s0[wave * 2 + 1] + (bias ? bias[n0] : 0.0f);
    Y[n0] = add_residual ? (Y[n0] + v0) : v0;
    if (has1) {
      float v1 = s1[wave * 2] + s1[wave * 2 + 1] + (bias ? bias[n0 + 1] : 0.0f);
      Y[n0 + 1] = add_residual ? (Y[n0 + 1] + v1) : v1;
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_hearth_bf16_gemv_multi(
    __global const ushort* W,
    __global const float* bias,
    __global const float* X,
    __global float* Y,
    int M,
    int N,
    int K,
    int add_residual) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int wave = tid >> 5;
  int lane32 = tid & 31;
  int n0 = ((int)get_group_id(0) * 4 + wave) * 2;
  int m_base = (int)get_group_id(1) * 8;
  int m_cnt = min(8, M - m_base);
  if (m_cnt <= 0) return;
  int has0 = (n0 < N);
  int has1 = (n0 + 1 < N);
  __global const ushort* w0 = has0 ? (W + (size_t)n0 * (size_t)K) : 0;
  __global const ushort* w1 = has1 ? (W + (size_t)(n0 + 1) * (size_t)K) : 0;
  float a0[8];
  float a1[8];
  for (int m = 0; m < 8; ++m) {
    a0[m] = 0.0f;
    a1[m] = 0.0f;
  }
  if (has0) {
    for (int c = lane32; c < K; c += 32) {
      float wv0 = ze_bf16_to_f32(w0[c]);
      float wv1 = has1 ? ze_bf16_to_f32(w1[c]) : 0.0f;
      for (int m = 0; m < m_cnt; ++m) {
        float xv = X[(size_t)(m_base + m) * (size_t)K + (size_t)c];
        a0[m] = fma(wv0, xv, a0[m]);
        if (has1) a1[m] = fma(wv1, xv, a1[m]);
      }
    }
  }
  __local float sr0[8];
  __local float sr1[8];
  float b0 = (has0 && bias) ? bias[n0] : 0.0f;
  float b1 = (has1 && bias) ? bias[n0 + 1] : 0.0f;
  for (int m = 0; m < m_cnt; ++m) {
    float s0 = sub_group_reduce_add(a0[m]);
    float s1 = sub_group_reduce_add(a1[m]);
    if (lane == 0) {
      sr0[sg] = s0;
      sr1[sg] = s1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane32 == 0 && has0) {
      float tot0 = sr0[wave * 2] + sr0[wave * 2 + 1] + b0;
      size_t oi0 = (size_t)(m_base + m) * (size_t)N + (size_t)n0;
      Y[oi0] = add_residual ? (Y[oi0] + tot0) : tot0;
      if (has1) {
        float tot1 = sr1[wave * 2] + sr1[wave * 2 + 1] + b1;
        size_t oi1 = oi0 + 1u;
        Y[oi1] = add_residual ? (Y[oi1] + tot1) : tot1;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_hearth_bf16_wmma64(
    __global const ushort* W,
    __global const float* bias,
    __global const ushort* X_bf16,
    __global float* Y,
    int M,
    int N,
    int K,
    int add_residual) {
  int wg_n = (int)get_group_id(0) * 64;
  int m_tile0 = (int)get_group_id(1) * 64;
  if (wg_n >= N || m_tile0 >= M) return;
  int tid = (int)get_local_id(0);
  int r = tid & 63;
  int kh = tid >> 6;
  int gn = wg_n + r;
  int active = (gn < N);
  __global const ushort* wr = active ? (W + (size_t)gn * (size_t)K) : 0;
  float b_val = (active && bias) ? bias[gn] : 0.0f;

  __local float sX[8][32];
  __local float sOut[64];
  for (int m_sub = 0; m_sub < 64; m_sub += 8) {
    int m_base = m_tile0 + m_sub;
    int m_rem = min(8, M - m_base);
    if (m_rem <= 0) break;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int k0 = 0; k0 < K; k0 += 32) {
      int k_cnt = min(32, K - k0);
      for (int idx = tid; idx < m_rem * 32; idx += 128) {
        int m = idx >> 5;
        int k = idx & 31;
        sX[m][k] = (k < k_cnt) ? ze_bf16_to_f32(X_bf16[(size_t)(m_base + m) * (size_t)K + (size_t)(k0 + k)]) : 0.0f;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (active) {
        int ks = kh * 16;
        for (int i = 0; i < 16; ++i) {
          float w = (ks + i < k_cnt) ? ze_bf16_to_f32(wr[k0 + ks + i]) : 0.0f;
          int kk = ks + i;
          if (m_rem > 0) a0 = fma(w, sX[0][kk], a0);
          if (m_rem > 1) a1 = fma(w, sX[1][kk], a1);
          if (m_rem > 2) a2 = fma(w, sX[2][kk], a2);
          if (m_rem > 3) a3 = fma(w, sX[3][kk], a3);
          if (m_rem > 4) a4 = fma(w, sX[4][kk], a4);
          if (m_rem > 5) a5 = fma(w, sX[5][kk], a5);
          if (m_rem > 6) a6 = fma(w, sX[6][kk], a6);
          if (m_rem > 7) a7 = fma(w, sX[7][kk], a7);
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    #define ZE_BF16_STORE_M(IDX, ACC)                                                        \
      if ((IDX) < m_rem) {                                                                   \
        if (kh == 1) sOut[r] = (ACC);                                                        \
        barrier(CLK_LOCAL_MEM_FENCE);                                                        \
        if (kh == 0 && active) {                                                             \
          float v = (ACC) + sOut[r] + b_val;                                                 \
          size_t oi = (size_t)(m_base + (IDX)) * (size_t)N + (size_t)gn;                     \
          Y[oi] = add_residual ? (Y[oi] + v) : v;                                            \
        }                                                                                    \
        barrier(CLK_LOCAL_MEM_FENCE);                                                        \
      }
    ZE_BF16_STORE_M(0, a0) ZE_BF16_STORE_M(1, a1) ZE_BF16_STORE_M(2, a2) ZE_BF16_STORE_M(3, a3)
    ZE_BF16_STORE_M(4, a4) ZE_BF16_STORE_M(5, a5) ZE_BF16_STORE_M(6, a6) ZE_BF16_STORE_M(7, a7)
    #undef ZE_BF16_STORE_M
  }
}

// ---------------------------------------------------------------------------
// 8. Zero-Scale Split Bit-Plane 2-Bit lm_head Shortlist Kernels (5 kernels)
// ---------------------------------------------------------------------------

#define ZE_LM_1B_OPT_SCALE 0.7978845608f

inline uint ze_lm2b_pair_fp16x2(uint li) {
  uint m0 = (li & 4u) ? 0x3E0Au : 0x373Eu;
  uint m1 = (li & 8u) ? 0x3E0Au : 0x373Eu;
  uint s0 = (li & 1u) ? 0u : 0x8000u;
  uint s1 = (li & 2u) ? 0u : 0x8000u;
  return (m0 | s0) | ((m1 | s1) << 16u);
}

inline int ze_sl_is_finite_f32(float v) {
  return (as_uint(v) & 0x7FFFFFFFu) < 0x7F800000u;
}

// M == 1 Pass 1: 4-bit nibble LUT in SLM (16 KiB: [8][16][32]).
// Grid: ((V + 255) / 256, 1, 1), Local: 256 (8 logical 32-lane waves = 16 simd16 subgroups).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_lm_head_1b_score(
    __global const uint* plane0,
    __global const ushort* row_scale,
    int words_per_row,
    __global const ushort* x_f16,
    __global float* out_scores,
    int V) {
  int wg_r = (int)get_group_id(0) * 256;
  if (wg_r >= V) return;
  int tid = (int)get_local_id(0);
  int wave = tid >> 5;
  int lane32 = tid & 31;
  int sg = tid >> 4;
  int lane16 = tid & 15;
  int w_r0 = wg_r + wave * 32;
  int nblk = words_per_row;
  size_t wpr = (size_t)nblk;

  __local float s_lut[8][16][32];
  __local float s_red[16];
  float acc[32];
  for (int r = 0; r < 32; ++r) acc[r] = 0.0f;

  int k_nib = wave;
  __attribute__((opencl_unroll_hint(1)))
  for (int k0 = 0; k0 < nblk; k0 += 32) {
    int b = k0 + lane32;
    int x_base = (b << 5) + (k_nib << 2);
    float x0 = (b < nblk) ? ze_f16_to_f32(x_f16[x_base + 0]) : 0.0f;
    float x1 = (b < nblk) ? ze_f16_to_f32(x_f16[x_base + 1]) : 0.0f;
    float x2 = (b < nblk) ? ze_f16_to_f32(x_f16[x_base + 2]) : 0.0f;
    float x3 = (b < nblk) ? ze_f16_to_f32(x_f16[x_base + 3]) : 0.0f;
    float a00 = -x0 - x1, a01 =  x0 - x1, a10 = -x0 + x1, a11 =  x0 + x1;
    float b00 = -x2 - x3, b01 =  x2 - x3, b10 = -x2 + x3, b11 =  x2 + x3;
    s_lut[k_nib][ 0][lane32] = a00 + b00; s_lut[k_nib][ 1][lane32] = a01 + b00;
    s_lut[k_nib][ 2][lane32] = a10 + b00; s_lut[k_nib][ 3][lane32] = a11 + b00;
    s_lut[k_nib][ 4][lane32] = a00 + b01; s_lut[k_nib][ 5][lane32] = a01 + b01;
    s_lut[k_nib][ 6][lane32] = a10 + b01; s_lut[k_nib][ 7][lane32] = a11 + b01;
    s_lut[k_nib][ 8][lane32] = a00 + b10; s_lut[k_nib][ 9][lane32] = a01 + b10;
    s_lut[k_nib][10][lane32] = a10 + b10; s_lut[k_nib][11][lane32] = a11 + b10;
    s_lut[k_nib][12][lane32] = a00 + b11; s_lut[k_nib][13][lane32] = a01 + b11;
    s_lut[k_nib][14][lane32] = a10 + b11; s_lut[k_nib][15][lane32] = a11 + b11;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (b < nblk && w_r0 < V) {
      __global const uint* p = plane0 + (size_t)w_r0 * wpr + (size_t)b;
      int n_valid = min(32, V - w_r0);
      __attribute__((opencl_unroll_hint(1)))
      for (int r = 0; r < n_valid; ++r) {
        uint w = p[(size_t)r * wpr];
        acc[r] += s_lut[0][w & 15u][lane32] + s_lut[1][(w >> 4u) & 15u][lane32]
                + s_lut[2][(w >> 8u) & 15u][lane32] + s_lut[3][(w >> 12u) & 15u][lane32]
                + s_lut[4][(w >> 16u) & 15u][lane32] + s_lut[5][(w >> 20u) & 15u][lane32]
                + s_lut[6][(w >> 24u) & 15u][lane32] + s_lut[7][(w >> 28u) & 15u][lane32];
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  int n_valid = min(32, max(0, V - w_r0));
  for (int r = 0; r < 32; ++r) {
    float s16 = sub_group_reduce_add(r < n_valid ? acc[r] : 0.0f);
    if (lane16 == 0) s_red[sg] = s16;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane32 == 0 && r < n_valid) {
      int gr = w_r0 + r;
      float tot = s_red[wave * 2] + s_red[wave * 2 + 1];
      out_scores[gr] = tot * ze_f16_to_f32(row_scale[gr]) * ZE_LM_1B_OPT_SCALE;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// M == 1 Pass 2: refine K1 candidate rows using exact FP16 Lloyd-Max 2-bit levels.
// Grid: ((count + 3) / 4, 1, 1), Local: 128 (4 logical 32-lane waves = 8 simd16 subgroups).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_lm_head_2b_score_gather(
    __global const uint* plane0,
    __global const uint* plane1,
    __global const ushort* row_scale,
    int words_per_row,
    __global const int* in_ids,
    __global const ushort* x_f16,
    __global float* out_scores,
    int count) {
  int tid = (int)get_local_id(0);
  int wave = tid >> 5;
  int lane32 = tid & 31;
  int sg = tid >> 4;
  int lane16 = tid & 15;
  int idx = (int)get_group_id(0) * 4 + wave;
  int active = (idx < count);
  int r = active ? in_ids[idx] : 0;
  int nblk = words_per_row;
  size_t row_off = active ? ((size_t)r * (size_t)nblk) : 0;

  float acc = 0.0f;
  if (active) {
    __global const uint* p0 = plane0 + row_off;
    __global const uint* p1 = plane1 + row_off;
    __attribute__((opencl_unroll_hint(1)))
    for (int b = lane32; b < nblk; b += 32) {
      uint sw = p0[b];
      uint mw = p1[b];
      int xb = b << 5;
      for (int j = 0; j < 16; ++j) {
        uint li = ((sw >> (j * 2)) & 3u) | (((mw >> (j * 2)) & 3u) << 2u);
        uint w2 = ze_lm2b_pair_fp16x2(li);
        float w0 = ze_f16_to_f32((ushort)(w2 & 0xFFFFu));
        float w1 = ze_f16_to_f32((ushort)(w2 >> 16u));
        acc = fma(w0, ze_f16_to_f32(x_f16[xb + j * 2 + 0]), acc);
        acc = fma(w1, ze_f16_to_f32(x_f16[xb + j * 2 + 1]), acc);
      }
    }
  }
  __local float s_red[8];
  float s16 = sub_group_reduce_add(acc);
  if (lane16 == 0) s_red[sg] = s16;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane32 == 0 && active) {
    out_scores[idx] = (s_red[wave * 2] + s_red[wave * 2 + 1]) * ze_f16_to_f32(row_scale[r]);
  }
}

// Batched 2-bit Lloyd-Max score for M <= 32 (Grid: ((V + 63) / 64, 1, 1), Local: 128).
// Splits M into 2 sub-tiles of 16 so GRF usage stays tiny (0 spills).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_lm_head_2b_score_batch(
    __global const uint* plane0,
    __global const uint* plane1,
    __global const ushort* row_scale,
    int words_per_row,
    __global const ushort* x_f16,
    __global float* out_scores,
    int M,
    int V) {
  int wg_n = (int)get_group_id(0) * 64;
  if (wg_n >= V || M <= 0) return;
  int tid = (int)get_local_id(0);
  int r = tid & 63;
  int kh = tid >> 6;
  int gn = wg_n + r;
  int active = (gn < V);
  int nblk = words_per_row;
  int K = nblk << 5;
  __global const uint* p0 = active ? (plane0 + (size_t)gn * (size_t)nblk) : 0;
  __global const uint* p1 = active ? (plane1 + (size_t)gn * (size_t)nblk) : 0;
  float rsc = active ? ze_f16_to_f32(row_scale[gn]) : 0.0f;

  __local float sX[8][32];
  __local float sOut[64];

  for (int m_base = 0; m_base < M && m_base < 32; m_base += 8) {
    int m_rem = min(8, M - m_base);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (int b = 0; b < nblk; ++b) {
      for (int idx = tid; idx < m_rem * 32; idx += 128) {
        int m = idx >> 5;
        int k = idx & 31;
        sX[m][k] = ze_f16_to_f32(x_f16[(size_t)(m_base + m) * (size_t)K + (size_t)(b * 32 + k)]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (active) {
        uint sw = p0[b];
        uint mw = p1[b];
        int j0 = kh * 8;
        int k0 = kh * 16;
        for (int j = 0; j < 8; ++j) {
          int jj = j0 + j;
          uint li = ((sw >> (jj * 2)) & 3u) | (((mw >> (jj * 2)) & 3u) << 2u);
          uint w2 = ze_lm2b_pair_fp16x2(li);
          float w0 = ze_f16_to_f32((ushort)(w2 & 0xFFFFu));
          float w1 = ze_f16_to_f32((ushort)(w2 >> 16u));
          int kk0 = k0 + j * 2;
          int kk1 = kk0 + 1;
          if (m_rem > 0) { a0 = fma(w0, sX[0][kk0], a0); a0 = fma(w1, sX[0][kk1], a0); }
          if (m_rem > 1) { a1 = fma(w0, sX[1][kk0], a1); a1 = fma(w1, sX[1][kk1], a1); }
          if (m_rem > 2) { a2 = fma(w0, sX[2][kk0], a2); a2 = fma(w1, sX[2][kk1], a2); }
          if (m_rem > 3) { a3 = fma(w0, sX[3][kk0], a3); a3 = fma(w1, sX[3][kk1], a3); }
          if (m_rem > 4) { a4 = fma(w0, sX[4][kk0], a4); a4 = fma(w1, sX[4][kk1], a4); }
          if (m_rem > 5) { a5 = fma(w0, sX[5][kk0], a5); a5 = fma(w1, sX[5][kk1], a5); }
          if (m_rem > 6) { a6 = fma(w0, sX[6][kk0], a6); a6 = fma(w1, sX[6][kk1], a6); }
          if (m_rem > 7) { a7 = fma(w0, sX[7][kk0], a7); a7 = fma(w1, sX[7][kk1], a7); }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    #define ZE_LM2B_STORE_M(IDX, ACC)                                                        \
      if ((IDX) < m_rem) {                                                                   \
        if (kh == 1) sOut[r] = (ACC);                                                        \
        barrier(CLK_LOCAL_MEM_FENCE);                                                        \
        if (kh == 0 && active) {                                                             \
          out_scores[(size_t)(m_base + (IDX)) * (size_t)V + (size_t)gn] = ((ACC) + sOut[r]) * rsc; \
        }                                                                                    \
        barrier(CLK_LOCAL_MEM_FENCE);                                                        \
      }
    ZE_LM2B_STORE_M(0, a0) ZE_LM2B_STORE_M(1, a1) ZE_LM2B_STORE_M(2, a2) ZE_LM2B_STORE_M(3, a3)
    ZE_LM2B_STORE_M(4, a4) ZE_LM2B_STORE_M(5, a5) ZE_LM2B_STORE_M(6, a6) ZE_LM2B_STORE_M(7, a7)
    #undef ZE_LM2B_STORE_M
  }
}

// Uniform linear-range 1024-bin histogram select.
// Grid: (M, 1, 1), Local: 256.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_lm_head_topk_radix(
    __global const float* scores,
    __global const int* in_ids,
    __global const int* force_ids,
    __global const int* dev_n_force,
    int n_force_scalar,
    __global int* out_ids,
    __global int* out_counts,
    __global float* out_margins,
    int M,
    int N_in,
    int K,
    int id_stride,
    int vocab_size) {
  int m = (int)get_group_id(0);
  if (m >= M) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;

  __local uint s_hist[1024];
  __local float s_min[16];
  __local float s_max[16];
  __local int s_force[32];
  __local uint s_seen_force[32];
  __local float s_lo;
  __local float s_hi;
  __local float s_gmax;
  __local uint s_rem;
  __local uint s_gt;
  __local uint s_eq;
  __local int s_done;
  __local int s_n_force;

  __global const float* row = scores + (size_t)m * (size_t)N_in;
  __global int* out_row = out_ids + (size_t)m * (size_t)id_stride;

  if (tid == 0) {
    int nf = (force_ids != 0) ? ((dev_n_force != 0) ? (*dev_n_force) : n_force_scalar) : 0;
    s_n_force = max(0, min(32, nf));
    s_rem = (uint)max(0, min(K, N_in));
    s_gt = 0u;
    s_eq = 0u;
    s_done = 0;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int nf = s_n_force;
  if (tid < 32) {
    s_force[tid] = (tid < nf) ? force_ids[tid] : -1;
    s_seen_force[tid] = 0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (N_in <= K) {
    int n_emit = min(N_in, id_stride);
    for (int i = tid; i < n_emit; i += 256) {
      int tok = (in_ids != 0) ? in_ids[i] : i;
      out_row[i] = tok;
      for (int j = 0; j < nf; ++j) {
        if (s_force[j] == tok) s_seen_force[j] = 1u;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
      int wr = n_emit;
      for (int j = 0; j < nf && wr < id_stride; ++j) {
        int fid = s_force[j];
        if (fid >= 0 && fid < vocab_size && s_seen_force[j] == 0u) out_row[wr++] = fid;
      }
      if (out_counts != 0) out_counts[m] = wr;
      if (out_margins != 0) out_margins[m] = 1e30f;
    }
    return;
  }

  float lmin = 3.402823466e+38f;
  float lmax = -3.402823466e+38f;
  int lhas = 0;
  for (int i = tid; i < N_in; i += 256) {
    float val = row[i];
    if (ze_sl_is_finite_f32(val)) {
      lmin = lhas ? fmin(lmin, val) : val;
      lmax = lhas ? fmax(lmax, val) : val;
      lhas = 1;
    }
  }
  float wmin = sub_group_reduce_min(lhas ? lmin : 3.402823466e+38f);
  float wmax = sub_group_reduce_max(lhas ? lmax : -3.402823466e+38f);
  if (lane == 0) { s_min[sg] = wmin; s_max[sg] = wmax; }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (tid == 0) {
    float gmn = s_min[0], gmx = s_max[0];
    for (int s = 1; s < 16; ++s) {
      gmn = fmin(gmn, s_min[s]);
      gmx = fmax(gmx, s_max[s]);
    }
    s_lo = gmn;
    s_hi = gmx;
    s_gmax = gmx;
    if (!(gmx > gmn)) s_done = 1;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (int pass = 0; pass < 3 && s_done == 0; ++pass) {
    for (int h = tid; h < 1024; h += 256) s_hist[h] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    float lo = s_lo;
    float hi = s_hi;
    float span = hi - lo;
    float inv = (span > 0.0f) ? (1023.0f / span) : 0.0f;
    for (int i = tid; i < N_in; i += 256) {
      float val = row[i];
      if (ze_sl_is_finite_f32(val) && val >= lo && val <= hi) {
        int bin = clamp((int)((val - lo) * inv), 0, 1023);
        atomic_add(&s_hist[bin], 1u);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
      uint rem = s_rem;
      uint cum = 0u;
      int pick = 0;
      uint pcnt = 0u;
      for (int b = 1023; b >= 0; --b) {
        uint cnt = s_hist[b];
        if (cum + cnt >= rem) { pick = b; pcnt = cnt; break; }
        cum += cnt;
      }
      float step = span / 1023.0f;
      float eps = 1e-6f * fmax(1.0f, fmax(fabs(lo), fabs(hi)));
      float nlo = fmax(lo, lo + (float)pick * step - eps);
      float nhi = fmin(hi, lo + (float)(pick + 1) * step + eps);
      s_rem = rem - cum;
      s_lo = nlo;
      s_hi = nhi;
      if (pcnt <= 64u || (nhi - nlo) <= eps * 2.0f) s_done = 1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  float thr_lo = s_lo;
  float thr_hi = s_hi;
  uint target_k = (uint)min(K, id_stride);

  for (int i = tid; i < N_in; i += 256) {
    float val = row[i];
    if (ze_sl_is_finite_f32(val) && val > thr_hi) {
      uint pos = atomic_add(&s_gt, 1u);
      if (pos < target_k) {
        int tok = (in_ids != 0) ? in_ids[i] : i;
        out_row[pos] = tok;
        for (int j = 0; j < nf; ++j) {
          if (s_force[j] == tok) s_seen_force[j] = 1u;
        }
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  uint n_gt = min(s_gt, target_k);
  if (n_gt < target_k) {
    for (int i = tid; i < N_in; i += 256) {
      float val = row[i];
      if (!ze_sl_is_finite_f32(val) || (val >= thr_lo && val <= thr_hi)) {
        uint p = atomic_add(&s_eq, 1u);
        uint pos = n_gt + p;
        if (pos < target_k) {
          int tok = (in_ids != 0) ? in_ids[i] : i;
          out_row[pos] = tok;
          for (int j = 0; j < nf; ++j) {
            if (s_force[j] == tok) s_seen_force[j] = 1u;
          }
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (tid == 0) {
    int wr = (int)min(n_gt + s_eq, target_k);
    for (int j = 0; j < nf && wr < id_stride; ++j) {
      int fid = s_force[j];
      if (fid >= 0 && fid < vocab_size && s_seen_force[j] == 0u) out_row[wr++] = fid;
    }
    if (out_counts != 0) out_counts[m] = wr;
    if (out_margins != 0) out_margins[m] = s_gmax - thr_lo;
  }
}

// Exact Q8_0 SOA x Q8_1 gather on shortlisted rows + fused softcap.
// Grid: ((id_stride + 3) / 4, M, 1), Local: 128 (4 logical 32-lane waves = 8 simd16 subgroups).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_q8_0_gemv_gather(
    __global const uchar* w_qs,
    __global const ushort* w_d,
    int d_stride,
    __global const int* cand_ids,
    __global const int* cand_counts,
    int id_stride,
    __global const char* x_qs,
    __global const float* x_qd,
    __global float* logits,
    __global float* out_compact_logits,
    int M,
    int V,
    int K,
    int apply_softcap,
    float output_multiplier,
    float softcap) {
  int m = (int)get_group_id(1);
  int tid = (int)get_local_id(0);
  int wave = tid >> 5;
  int lane32 = tid & 31;
  int sg = tid >> 4;
  int lane16 = tid & 15;
  int ci = (int)get_group_id(0) * 4 + wave;
  int active = (m < M && ci < cand_counts[m]);
  int tok = active ? cand_ids[(size_t)m * (size_t)id_stride + (size_t)ci] : -1;
  if (tok < 0 || tok >= V) active = 0;

  int nblk = K >> 5;
  int blk_off = lane32 >> 1;
  int half_id = lane32 & 1;
  float acc = 0.0f;
  if (active) {
    __global const uint4* wq = (__global const uint4*)(w_qs + (size_t)tok * (size_t)K);
    __global const ushort* wd = w_d + (size_t)tok * (size_t)d_stride;
    __global const uint4* xq = (__global const uint4*)(x_qs + (size_t)m * (size_t)K);
    __global const float* xd = x_qd + (size_t)m * (size_t)nblk;
    __attribute__((opencl_unroll_hint(1)))
    for (int b = blk_off; b < nblk; b += 16) {
      int idx16 = (b << 1) + half_id;
      uint4 q0 = wq[idx16];
      uint4 x0 = xq[idx16];
      acc = fma(ze_f16_to_f32(wd[b]) * xd[b], (float)ze_sdot16(q0, x0), acc);
    }
  }
  __local float s_red[8];
  float s16 = sub_group_reduce_add(acc);
  if (lane16 == 0) s_red[sg] = s16;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane32 == 0 && active) {
    float v = s_red[wave * 2] + s_red[wave * 2 + 1];
    if (apply_softcap != 0) {
      v *= output_multiplier;
      if (softcap > 0.0f) v = softcap * tanh(v / softcap);
    }
    if (logits != 0) logits[(size_t)m * (size_t)V + (size_t)tok] = v;
    if (out_compact_logits != 0) out_compact_logits[(size_t)m * (size_t)id_stride + (size_t)ci] = v;
  }
}

#endif  // ANNUL_MUSE_Q8_BF16_ZE_CL
