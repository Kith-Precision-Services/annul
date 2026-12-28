// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Intel Xe2 (bmg-g31 / bmg-g21) Q8_0 SOA & BF16 Linear Kernels.
//
// Uses native Xe2 XMX DPAS.s8 (`intel_sub_group_i8_i8_matrix_mad_k32`),
// DPAS.bf16 (`intel_sub_group_bf16_bf16_matrix_mad_k16`), and
// DPAS.f16 (`intel_sub_group_f16_f16_matrix_mad_k16`) across Q8_0 k/v projections,
// 202K lm_head (+ 2-bit shortlist), and BF16 DFlash-2 assistant projections.

#ifndef ANNUL_MUSE_Q8_BF16_ZE_CL
#define ANNUL_MUSE_Q8_BF16_ZE_CL

#include "muse_core_ze.cl"
#include "../../include/kps/keel/muse_q8_tiles.hpp"

#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// Q8 layer weights come row-major (scale stride > 0) or in muse_q8_tiles.hpp tiles (scale stride < 0).
// Byte offset of row `r`, column `c`; tiled weights run contiguously only inside 128 bytes.
inline size_t ze_q8_at(int r, int c, int K, int tiled) {
  return tiled ? (MUSE_Q8_TILE_ROW_OFFSET(r, K) + MUSE_Q8_TILE_COL_OFFSET(c))
               : ((size_t)r * (size_t)K + (size_t)c);
}

// ---------------------------------------------------------------------------
// 1. Q8_0 SOA x Q8_1 GEMV M=1 — K-Coalesced uint4 Bursts (0 SLM, 0 Barriers!)
//    Grid: (ceil(N/16), 1, 1), Local: 128 (8 simd16 subgroups x 2 rows = 16 rows/WG).
//    All 16 lanes sweep contiguous 256B chunks (8 Q8_0 blocks = 4 x 64B cachelines),
//    sharing X_qs/X_d across both rows with 100% cacheline utilization.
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
  int r0 = (int)get_group_id(0) * 16 + (sg << 1);
  int has0 = (r0 < N);
  if (!has0) return;
  int r1 = r0 + 1;
  int has1 = (r1 < N);
  int n16 = K >> 4;
  int tiled = (d_row_stride < 0);
  d_row_stride = abs(d_row_stride);
  __global const ushort* d0 = W_d + (size_t)r0 * (size_t)d_row_stride;
  __global const ushort* d1 = has1 ? (W_d + (size_t)r1 * (size_t)d_row_stride) : 0;
  __global const uint4* x4 = (__global const uint4*)X_qs;

  float acc0 = 0.0f, acc1 = 0.0f;
  __attribute__((opencl_unroll_hint(1)))
  for (int i = lane; i < n16; i += 16) {
    int b = i >> 1;
    uint4 xv = x4[i];
    float xd = X_d[b];
    int dp0 = ze_sdot16(*(__global const uint4*)(W_qs + ze_q8_at(r0, i << 4, K, tiled)), xv);
    acc0 = fma(ze_f16_to_f32(d0[b]) * xd, (float)dp0, acc0);
    if (has1) {
      int dp1 = ze_sdot16(*(__global const uint4*)(W_qs + ze_q8_at(r1, i << 4, K, tiled)), xv);
      acc1 = fma(ze_f16_to_f32(d1[b]) * xd, (float)dp1, acc1);
    }
  }
  acc0 = sub_group_reduce_add(acc0);
  if (has1) acc1 = sub_group_reduce_add(acc1);
  if (lane == 0) {
    float v0 = acc0 + (bias ? bias[r0] : 0.0f);
    Y[r0] = add_residual ? (Y[r0] + v0) : v0;
    if (has1) {
      float v1 = acc1 + (bias ? bias[r1] : 0.0f);
      Y[r1] = add_residual ? (Y[r1] + v1) : v1;
    }
  }
}

// ---------------------------------------------------------------------------
// 2. Q8_0 SOA x Q8_1 GEMV Multi M<=16 Using Native Xe2 XMX DPAS.8x8
//    Grid: (ceil(N/64), 1, 1), Local: 64 (4 simd16 subgroups = 4 N-tiles).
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
  int wg_n = (int)get_group_id(0) * 64;
  if (wg_n >= N || M <= 0) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int gn = wg_n + sg * 16 + lane;
  int active = (gn < N);
  int nblk = K >> 5;
  int m_rem = min(16, M);
  int m_max = M - 1;
  __global const uint4* wq4 =
      active ? (__global const uint4*)(W_qs + (size_t)gn * (size_t)K) : 0;
  __global const ushort* wd =
      active ? (W_d + (size_t)gn * (size_t)d_row_stride) : 0;
  __global const ushort* x_u16 = (__global const ushort*)X_qs;
  size_t row_u16 = (size_t)(K >> 1);

  float8 acc0 = (float8)(0.0f);
  float8 acc1 = (float8)(0.0f);
  if (active) {
    __attribute__((opencl_unroll_hint(1)))
    for (int b = 0; b < nblk; ++b) {
      uint4 lo = wq4[(b << 1) + 0];
      uint4 hi = wq4[(b << 1) + 1];
      int8 wv = as_int8((uint8)(lo, hi));
      float d_w = ze_f16_to_f32(wd[b]);
      size_t kb = (size_t)(b << 4);
      #define _LD_A8(B0) as_short8((ushort8)( \
          intel_sub_group_block_read_us(x_u16 + (size_t)min((B0)+0, m_max) * row_u16 + kb), \
          intel_sub_group_block_read_us(x_u16 + (size_t)min((B0)+1, m_max) * row_u16 + kb), \
          intel_sub_group_block_read_us(x_u16 + (size_t)min((B0)+2, m_max) * row_u16 + kb), \
          intel_sub_group_block_read_us(x_u16 + (size_t)min((B0)+3, m_max) * row_u16 + kb), \
          intel_sub_group_block_read_us(x_u16 + (size_t)min((B0)+4, m_max) * row_u16 + kb), \
          intel_sub_group_block_read_us(x_u16 + (size_t)min((B0)+5, m_max) * row_u16 + kb), \
          intel_sub_group_block_read_us(x_u16 + (size_t)min((B0)+6, m_max) * row_u16 + kb), \
          intel_sub_group_block_read_us(x_u16 + (size_t)min((B0)+7, m_max) * row_u16 + kb)))
      int8 i0 = intel_sub_group_i8_i8_matrix_mad_k32(_LD_A8(0), wv, (int8)(0));
      float8 d0 = (float8)(
          X_d[(size_t)min(0,m_max)*nblk+b], X_d[(size_t)min(1,m_max)*nblk+b],
          X_d[(size_t)min(2,m_max)*nblk+b], X_d[(size_t)min(3,m_max)*nblk+b],
          X_d[(size_t)min(4,m_max)*nblk+b], X_d[(size_t)min(5,m_max)*nblk+b],
          X_d[(size_t)min(6,m_max)*nblk+b], X_d[(size_t)min(7,m_max)*nblk+b]);
      acc0 = fma(d0 * d_w, convert_float8(i0), acc0);
      if (m_rem > 8) {
        int8 i1 = intel_sub_group_i8_i8_matrix_mad_k32(_LD_A8(8), wv, (int8)(0));
        float8 d1 = (float8)(
            X_d[(size_t)min(8,m_max)*nblk+b],  X_d[(size_t)min(9,m_max)*nblk+b],
            X_d[(size_t)min(10,m_max)*nblk+b], X_d[(size_t)min(11,m_max)*nblk+b],
            X_d[(size_t)min(12,m_max)*nblk+b], X_d[(size_t)min(13,m_max)*nblk+b],
            X_d[(size_t)min(14,m_max)*nblk+b], X_d[(size_t)min(15,m_max)*nblk+b]);
        acc1 = fma(d1 * d_w, convert_float8(i1), acc1);
      }
      #undef _LD_A8
    }
    float b_val = bias ? bias[gn] : 0.0f;
    float a0[8] = {acc0.s0,acc0.s1,acc0.s2,acc0.s3,acc0.s4,acc0.s5,acc0.s6,acc0.s7};
    for (int i = 0; i < 8 && i < m_rem; ++i) {
      size_t oi = (size_t)i * (size_t)N + (size_t)gn;
      float v = a0[i] + b_val;
      Y[oi] = add_residual ? (Y[oi] + v) : v;
    }
    if (m_rem > 8) {
      float a1[8] = {acc1.s0,acc1.s1,acc1.s2,acc1.s3,acc1.s4,acc1.s5,acc1.s6,acc1.s7};
      for (int i = 0; i < 8 && (8 + i) < m_rem; ++i) {
        size_t oi = (size_t)(8 + i) * (size_t)N + (size_t)gn;
        float v = a1[i] + b_val;
        Y[oi] = add_residual ? (Y[oi] + v) : v;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Q8_0 SOA x Q8_1 Native Xe2 XMX DPAS.8x8 Kernels (16 / 32 / 64)
//    Exact arg contract for muse_glimmer_engine.hpp k_.q8_wmma{16,32,64}_int8!
//    - dpas16_int8: Grid (ceil(N/64), 1, 1), Local 128 (4 N-tiles x 2 M-halves)
//    - dpas32_int8: Grid (ceil(N/64), 1, 1), Local 256 (4 N-tiles x 4 M-quarters)
//    - dpas64_int8: Grid (ceil(N/64), ceil(M/64), 1), Local 128 (4 N x 2 M-halves, 4x8=32 rows/sg)
// ---------------------------------------------------------------------------

#define ZE_Q8_DPAS_STORE8_STRIDED(ACC, M_OFF, DST_COL_OFF, DST_STRIDE)                        \
  do {                                                                                        \
    float _a[8] = {(ACC).s0,(ACC).s1,(ACC).s2,(ACC).s3,(ACC).s4,(ACC).s5,(ACC).s6,(ACC).s7};  \
    for (int _i = 0; _i < 8 && ((M_OFF) + _i) < m_rem; ++_i) {                                \
      size_t _oi = (size_t)(m_base + (M_OFF) + _i) * (size_t)(DST_STRIDE)                     \
                 + (size_t)((DST_COL_OFF) + gn);                                              \
      Y[_oi] = add_res ? (Y[_oi] + _a[_i]) : _a[_i];                                          \
    }                                                                                         \
  } while (0)

#define ZE_Q8_DPAS_STORE8(ACC, M_OFF) ZE_Q8_DPAS_STORE8_STRIDED(ACC, M_OFF, 0, N)

// Coalesced BF16 W loader: 64 rows x 32 bf16 = 4096 B into bank-conflict-free sW[64][17] (4.25 KiB).
inline void ze_load_w_bf16_coalesced(
    __global const ushort* W, int wg_n, int N, int K, int k0,
    int tid, int n_thr, __local uint sW[64][17]) {
  for (int idx = tid; idx < 256; idx += n_thr) {
    int r = idx >> 2;
    int u4 = idx & 3;
    int gn = wg_n + r;
    uint4 v = (gn < N)
        ? *((__global const uint4*)(W + (size_t)gn * (size_t)K + (size_t)(k0 + (u4 << 3))))
        : (uint4)(0u);
    int c = u4 << 2;
    sW[r][c + 0] = v.x; sW[r][c + 1] = v.y; sW[r][c + 2] = v.z; sW[r][c + 3] = v.w;
  }
}

inline void ze_q8_0_dpas16_int8_impl(
    __global const uchar* W_qs,
    __global const ushort* W_d,
    int d_stride,
    __global const char* X_qs,
    __global const float* X_d,
    __global float* Y,
    int M, int N, int K,
    int dst_col_off, int dst_stride, int add_res,
    __local short sX[16][16],
    __local float sXd[16]) {
  int wg_n = (int)get_group_id(0) * 64;
  int m_tile = (int)get_group_id(1) * 16;
  if (wg_n >= N || m_tile >= M) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 3;
  int m_grp = sg >> 2;
  int gn = wg_n + n_grp * 16 + lane;
  int active = (gn < N);
  int m_base = m_tile + m_grp * 8;
  int m_rem = max(0, min(8, M - m_base));
  int m_tile_rem = min(16, M - m_tile);
  int nblk = K >> 5;
  int tiled = (d_stride < 0);
  d_stride = abs(d_stride);
  __global const ushort* wd = active ? (W_d + (size_t)gn * (size_t)d_stride) : 0;
  __global const uint* x_u32 = (__global const uint*)X_qs;
  int row_u32 = K >> 2;

  float8 acc0 = (float8)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (int b = 0; b < nblk; ++b) {
    // 16 rows x 32 bytes = 128 uint32 -> 1 uint32 per thread across 128 threads!
    int mr = tid >> 3;
    int col = tid & 7;
    ((__local uint*)sX[mr])[col] = (mr < m_tile_rem)
        ? x_u32[(size_t)(m_tile + mr) * (size_t)row_u32 + (b << 3) + col] : 0u;
    if (tid < 16) sXd[tid] = (tid < m_tile_rem)
        ? X_d[(size_t)(m_tile + tid) * (size_t)nblk + (size_t)b] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active && m_rem > 0) {
      __global const uint4* wq4 = (__global const uint4*)(W_qs + ze_q8_at(gn, b << 5, K, tiled));
      int8 wv = as_int8((uint8)(wq4[0], wq4[1]));
      int mb = m_grp * 8;
      short8 a0 = (short8)(sX[mb+0][lane], sX[mb+1][lane], sX[mb+2][lane], sX[mb+3][lane],
                           sX[mb+4][lane], sX[mb+5][lane], sX[mb+6][lane], sX[mb+7][lane]);
      int8 i0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, wv, (int8)(0));
      float d_w = ze_f16_to_f32(wd[b]);
      float8 d0 = (float8)(sXd[mb+0], sXd[mb+1], sXd[mb+2], sXd[mb+3],
                           sXd[mb+4], sXd[mb+5], sXd[mb+6], sXd[mb+7]);
      acc0 = fma(d0 * d_w, convert_float8(i0), acc0);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (active && m_rem > 0) {
    ZE_Q8_DPAS_STORE8_STRIDED(acc0, 0, dst_col_off, dst_stride);
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_q8_0_dpas16_int8(
    __global const uchar* W_qs,
    __global const ushort* W_d,
    int d_stride,
    __global const char* X_qs,
    __global const float* X_d,
    __global float* Y,
    int M, int N, int K, int add_res) {
  __local short __attribute__((aligned(4))) sX[16][16];
  __local float sXd[16];
  ze_q8_0_dpas16_int8_impl(W_qs, W_d, d_stride, X_qs, X_d, Y, M, N, K, 0, N, add_res, sX, sXd);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_q8_0_dpas16_int8_strided(
    __global const uchar* W_qs,
    __global const ushort* W_d,
    int d_stride,
    __global const char* X_qs,
    __global const float* X_d,
    __global float* Y,
    int M, int N, int K, int dst_col_off, int dst_stride, int add_res) {
  __local short __attribute__((aligned(4))) sX[16][16];
  __local float sXd[16];
  ze_q8_0_dpas16_int8_impl(
      W_qs, W_d, d_stride, X_qs, X_d, Y, M, N, K, dst_col_off, dst_stride, add_res, sX, sXd);
}

inline void ze_q8_0_dpas32_int8_impl(
    __global const uchar* W_qs,
    __global const ushort* W_d,
    int d_stride,
    __global const char* X_qs,
    __global const float* X_d,
    __global float* Y,
    int M, int N, int K,
    int dst_col_off, int dst_stride, int add_res,
    __local short sX[32][16],
    __local float sXd[32]) {
  int wg_n = (int)get_group_id(0) * 64;
  int m_tile = (int)get_group_id(1) * 32;
  if (wg_n >= N || m_tile >= M) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 3;
  int m_grp = sg >> 2;
  int gn = wg_n + n_grp * 16 + lane;
  int active = (gn < N);
  int m_base = m_tile + m_grp * 8;
  int m_rem = max(0, min(8, M - m_base));
  int m_tile_rem = min(32, M - m_tile);
  int nblk = K >> 5;
  int tiled = (d_stride < 0);
  d_stride = abs(d_stride);
  __global const ushort* wd = active ? (W_d + (size_t)gn * (size_t)d_stride) : 0;
  __global const uint* x_u32 = (__global const uint*)X_qs;
  int row_u32 = K >> 2;

  float8 acc0 = (float8)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (int b = 0; b < nblk; ++b) {
    // 32 rows x 32 bytes = 256 uint32 -> 1 uint32 per thread across 256 threads!
    int mr = tid >> 3;
    int col = tid & 7;
    ((__local uint*)sX[mr])[col] = (mr < m_tile_rem)
        ? x_u32[(size_t)(m_tile + mr) * (size_t)row_u32 + (b << 3) + col] : 0u;
    if (tid < 32) sXd[tid] = (tid < m_tile_rem)
        ? X_d[(size_t)(m_tile + tid) * (size_t)nblk + (size_t)b] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active && m_rem > 0) {
      __global const uint4* wq4 = (__global const uint4*)(W_qs + ze_q8_at(gn, b << 5, K, tiled));
      int8 wv = as_int8((uint8)(wq4[0], wq4[1]));
      int mb = m_grp * 8;
      short8 a0 = (short8)(sX[mb+0][lane], sX[mb+1][lane], sX[mb+2][lane], sX[mb+3][lane],
                           sX[mb+4][lane], sX[mb+5][lane], sX[mb+6][lane], sX[mb+7][lane]);
      int8 i0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, wv, (int8)(0));
      float d_w = ze_f16_to_f32(wd[b]);
      float8 d0 = (float8)(sXd[mb+0], sXd[mb+1], sXd[mb+2], sXd[mb+3],
                           sXd[mb+4], sXd[mb+5], sXd[mb+6], sXd[mb+7]);
      acc0 = fma(d0 * d_w, convert_float8(i0), acc0);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (active && m_rem > 0) {
    ZE_Q8_DPAS_STORE8_STRIDED(acc0, 0, dst_col_off, dst_stride);
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_q8_0_dpas32_int8(
    __global const uchar* W_qs,
    __global const ushort* W_d,
    int d_stride,
    __global const char* X_qs,
    __global const float* X_d,
    __global float* Y,
    int M, int N, int K, int add_res) {
  __local short __attribute__((aligned(4))) sX[32][16];
  __local float sXd[32];
  ze_q8_0_dpas32_int8_impl(W_qs, W_d, d_stride, X_qs, X_d, Y, M, N, K, 0, N, add_res, sX, sXd);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_q8_0_dpas32_int8_strided(
    __global const uchar* W_qs,
    __global const ushort* W_d,
    int d_stride,
    __global const char* X_qs,
    __global const float* X_d,
    __global float* Y,
    int M, int N, int K, int dst_col_off, int dst_stride, int add_res) {
  __local short __attribute__((aligned(4))) sX[32][16];
  __local float sXd[32];
  ze_q8_0_dpas32_int8_impl(
      W_qs, W_d, d_stride, X_qs, X_d, Y, M, N, K, dst_col_off, dst_stride, add_res, sX, sXd);
}

// Coalesced SLM-staged Q8_0 x Q8_1 XMX DPAS.8x8 (64 M x 64 N, Local 128).
// Loads 2 K-blocks (64 B = 1 full cacheline per N-row) via 100% coalesced uint4 bursts
// into bank-conflict-free sW[2][8][64] (zero 4 KiB-strided gathers, zero duplicate loads).
inline void ze_q8_0_dpas64_int8_impl(
    __global const uchar* W_qs,
    __global const ushort* W_d,
    int d_stride,
    __global const char* X_qs,
    __global const float* X_d,
    __global float* Y,
    int M, int N, int K,
    int dst_col_off, int dst_stride, int add_res,
    __local short sX[2][64][16],
    __local float sXd[2][64],
    __local uint sW[2][8][64],
    __local float sWd[2][64]) {
  int wg_n = (int)get_group_id(0) * 64;
  int m_tile = (int)get_group_id(1) * 64;
  if (wg_n >= N || m_tile >= M) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 3;
  int m_grp = sg >> 2;
  int n_loc = (n_grp << 4) + lane;
  int gn = wg_n + n_loc;
  int active = (gn < N);
  int m_base = m_tile + m_grp * 32;
  int m_rem = max(0, min(32, M - m_base));
  int m_tile_rem = min(64, M - m_tile);
  int nblk = K >> 5;
  int tiled = (d_stride < 0);
  d_stride = abs(d_stride);
  __global const uint* x_u32 = (__global const uint*)X_qs;
  int row_u32 = K >> 2;

  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (int b0 = 0; b0 < nblk; b0 += 2) {
    int has_b1 = (b0 + 1 < nblk);
    // Cooperative coalesced W_qs load: 64 rows x 4 uint4s = 256 uint4s -> 2 uint4s/thr.
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
      int idx = tid + step * 128;
      int rw = idx >> 2;
      int u4 = idx & 3;
      int kb = u4 >> 1;
      int u0 = (u4 & 1) << 2;
      int rn = wg_n + rw;
      uint4 v = (rn < N && (kb == 0 || has_b1))
          ? ((__global const uint4*)(W_qs + ze_q8_at(rn, (b0 + kb) << 5, K, tiled)))[u4 & 1]
          : (uint4)(0u);
      sW[kb][u0 + 0][rw] = v.x;
      sW[kb][u0 + 1][rw] = v.y;
      sW[kb][u0 + 2][rw] = v.z;
      sW[kb][u0 + 3][rw] = v.w;
    }
    // Cooperative W_d load: 64 rows x 2 blocks = 128 halves -> 1/thr.
    {
      int rw = tid >> 1;
      int kb = tid & 1;
      int rn = wg_n + rw;
      sWd[kb][rw] = (rn < N && (kb == 0 || has_b1))
          ? ze_f16_to_f32(W_d[(size_t)rn * (size_t)d_stride + (size_t)(b0 + kb)])
          : 0.0f;
    }
    // Cooperative coalesced X_qs load: 64 rows x 4 uint4s = 256 uint4s -> 2 uint4s/thr.
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
      int idx = tid + step * 128;
      int mr = idx >> 2;
      int u4 = idx & 3;
      int kb = u4 >> 1;
      int half_u = u4 & 1;
      uint4 xv = (mr < m_tile_rem && (kb == 0 || has_b1))
          ? *((__global const uint4*)(x_u32 + (size_t)(m_tile + mr) * (size_t)row_u32 + (size_t)((b0 + kb) << 3) + (size_t)(half_u << 2)))
          : (uint4)(0u);
      ((__local uint4*)sX[kb][mr])[half_u] = xv;
    }
    {
      int mr = tid >> 1;
      int kb = tid & 1;
      sXd[kb][mr] = (mr < m_tile_rem && (kb == 0 || has_b1))
          ? X_d[(size_t)(m_tile + mr) * (size_t)nblk + (size_t)(b0 + kb)]
          : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active && m_rem > 0) {
      int mb = m_grp * 32;
      int kb_lim = has_b1 ? 2 : 1;
      __attribute__((opencl_unroll_hint(1)))
      for (int kb = 0; kb < kb_lim; ++kb) {
        int8 wv = as_int8((uint8)(
            sW[kb][0][n_loc], sW[kb][1][n_loc], sW[kb][2][n_loc], sW[kb][3][n_loc],
            sW[kb][4][n_loc], sW[kb][5][n_loc], sW[kb][6][n_loc], sW[kb][7][n_loc]));
        float d_w = sWd[kb][n_loc];
        #define _Q8_STEP64(ACC, OFF)                                                             \
          do {                                                                                   \
            short8 _a = (short8)(sX[kb][mb+(OFF)+0][lane], sX[kb][mb+(OFF)+1][lane],             \
                                 sX[kb][mb+(OFF)+2][lane], sX[kb][mb+(OFF)+3][lane],             \
                                 sX[kb][mb+(OFF)+4][lane], sX[kb][mb+(OFF)+5][lane],             \
                                 sX[kb][mb+(OFF)+6][lane], sX[kb][mb+(OFF)+7][lane]);            \
            int8 _is = intel_sub_group_i8_i8_matrix_mad_k32(_a, wv, (int8)(0));                  \
            float8 _dv = (float8)(sXd[kb][mb+(OFF)+0], sXd[kb][mb+(OFF)+1],                      \
                                  sXd[kb][mb+(OFF)+2], sXd[kb][mb+(OFF)+3],                      \
                                  sXd[kb][mb+(OFF)+4], sXd[kb][mb+(OFF)+5],                      \
                                  sXd[kb][mb+(OFF)+6], sXd[kb][mb+(OFF)+7]);                     \
            (ACC) = fma(_dv * d_w, convert_float8(_is), (ACC));                                  \
          } while (0)
        _Q8_STEP64(acc0, 0);
        if (m_rem > 8) _Q8_STEP64(acc1, 8);
        if (m_rem > 16) _Q8_STEP64(acc2, 16);
        if (m_rem > 24) _Q8_STEP64(acc3, 24);
        #undef _Q8_STEP64
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (active && m_rem > 0) {
    ZE_Q8_DPAS_STORE8_STRIDED(acc0, 0, dst_col_off, dst_stride);
    if (m_rem > 8) ZE_Q8_DPAS_STORE8_STRIDED(acc1, 8, dst_col_off, dst_stride);
    if (m_rem > 16) ZE_Q8_DPAS_STORE8_STRIDED(acc2, 16, dst_col_off, dst_stride);
    if (m_rem > 24) ZE_Q8_DPAS_STORE8_STRIDED(acc3, 24, dst_col_off, dst_stride);
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_q8_0_dpas64_int8(
    __global const uchar* W_qs,
    __global const ushort* W_d,
    int d_stride,
    __global const char* X_qs,
    __global const float* X_d,
    __global float* Y,
    int M, int N, int K, int add_res) {
  __local short __attribute__((aligned(16))) sX[2][64][16];
  __local float sXd[2][64];
  __local uint __attribute__((aligned(16))) sW[2][8][64];
  __local float sWd[2][64];
  ze_q8_0_dpas64_int8_impl(
      W_qs, W_d, d_stride, X_qs, X_d, Y, M, N, K, 0, N, add_res, sX, sXd, sW, sWd);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_q8_0_dpas64_int8_strided(
    __global const uchar* W_qs,
    __global const ushort* W_d,
    int d_stride,
    __global const char* X_qs,
    __global const float* X_d,
    __global float* Y,
    int M, int N, int K, int dst_col_off, int dst_stride, int add_res) {
  __local short __attribute__((aligned(16))) sX[2][64][16];
  __local float sXd[2][64];
  __local uint __attribute__((aligned(16))) sW[2][8][64];
  __local float sWd[2][64];
  ze_q8_0_dpas64_int8_impl(
      W_qs, W_d, d_stride, X_qs, X_d, Y, M, N, K, dst_col_off, dst_stride, add_res, sX, sXd, sW, sWd);
}

// Coalesced SLM-staged Q8_0 x Q8_1 XMX DPAS.8x8 (128 M x 64 N, Local 256).
// 16 subgroups = 4 M-groups (32 rows each) x 4 N-groups (16 cols each).
// Shares 1 coalesced 64B-cacheline weight tile across 4 M-groups (4x weight reuse,
// 13.5 KiB SLM, 2x fewer WG barriers, 0 spills @ GRF=128).
// Grid: (ceil(N/64), ceil(M/128), 1), Local: 256.
inline void ze_q8_0_dpas128_int8_impl(
    __global const uchar* W_qs,
    __global const ushort* W_d,
    int d_stride,
    __global const char* X_qs,
    __global const float* X_d,
    __global float* Y,
    int M, int N, int K,
    int dst_col_off, int dst_stride, int add_res,
    __local short sX[2][128][16],
    __local float sXd[2][128],
    __local uint sW[2][8][64],
    __local float sWd[2][64]) {
  int wg_n = (int)get_group_id(0) * 64;
  int m_tile = (int)get_group_id(1) * 128;
  if (wg_n >= N || m_tile >= M) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 3;
  int m_grp = sg >> 2;
  int n_loc = (n_grp << 4) + lane;
  int gn = wg_n + n_loc;
  int active = (gn < N);
  int m_base = m_tile + m_grp * 32;
  int m_rem = max(0, min(32, M - m_base));
  int m_tile_rem = min(128, M - m_tile);
  int nblk = K >> 5;
  int tiled = (d_stride < 0);
  d_stride = abs(d_stride);
  __global const uint* x_u32 = (__global const uint*)X_qs;
  int row_u32 = K >> 2;

  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (int b0 = 0; b0 < nblk; b0 += 2) {
    int has_b1 = (b0 + 1 < nblk);
    // 64 N-rows x 4 uint4s = 256 uint4s -> 1 coalesced uint4/thr (1 full 64B cacheline/row).
    {
      int rw = tid >> 2;
      int u4 = tid & 3;
      int kb = u4 >> 1;
      int u0 = (u4 & 1) << 2;
      int rn = wg_n + rw;
      uint4 v = (rn < N && (kb == 0 || has_b1))
          ? ((__global const uint4*)(W_qs + ze_q8_at(rn, (b0 + kb) << 5, K, tiled)))[u4 & 1]
          : (uint4)(0u);
      sW[kb][u0 + 0][rw] = v.x;
      sW[kb][u0 + 1][rw] = v.y;
      sW[kb][u0 + 2][rw] = v.z;
      sW[kb][u0 + 3][rw] = v.w;
    }
    if (tid < 128) {
      int rw = tid >> 1;
      int kb = tid & 1;
      int rn = wg_n + rw;
      sWd[kb][rw] = (rn < N && (kb == 0 || has_b1))
          ? ze_f16_to_f32(W_d[(size_t)rn * (size_t)d_stride + (size_t)(b0 + kb)])
          : 0.0f;
    }
    // 128 M-rows x 4 uint4s = 512 uint4s -> 2 coalesced uint4s/thr.
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
      int idx = tid + step * 256;
      int mr = idx >> 2;
      int u4 = idx & 3;
      int kb = u4 >> 1;
      int half_u = u4 & 1;
      uint4 xv = (mr < m_tile_rem && (kb == 0 || has_b1))
          ? *((__global const uint4*)(x_u32 + (size_t)(m_tile + mr) * (size_t)row_u32 + (size_t)((b0 + kb) << 3) + (size_t)(half_u << 2)))
          : (uint4)(0u);
      ((__local uint4*)sX[kb][mr])[half_u] = xv;
    }
    {
      int mr = tid >> 1;
      int kb = tid & 1;
      sXd[kb][mr] = (mr < m_tile_rem && (kb == 0 || has_b1))
          ? X_d[(size_t)(m_tile + mr) * (size_t)nblk + (size_t)(b0 + kb)]
          : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active && m_rem > 0) {
      int mb = m_grp * 32;
      int kb_lim = has_b1 ? 2 : 1;
      #pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        if (kb >= kb_lim) break;
        int8 wv = as_int8((uint8)(
            sW[kb][0][n_loc], sW[kb][1][n_loc], sW[kb][2][n_loc], sW[kb][3][n_loc],
            sW[kb][4][n_loc], sW[kb][5][n_loc], sW[kb][6][n_loc], sW[kb][7][n_loc]));
        float d_w = sWd[kb][n_loc];
        #define _Q8_STEP128(ACC, OFF)                                                            \
          do {                                                                                   \
            short8 _a = (short8)(sX[kb][mb+(OFF)+0][lane], sX[kb][mb+(OFF)+1][lane],             \
                                 sX[kb][mb+(OFF)+2][lane], sX[kb][mb+(OFF)+3][lane],             \
                                 sX[kb][mb+(OFF)+4][lane], sX[kb][mb+(OFF)+5][lane],             \
                                 sX[kb][mb+(OFF)+6][lane], sX[kb][mb+(OFF)+7][lane]);            \
            int8 _is = intel_sub_group_i8_i8_matrix_mad_k32(_a, wv, (int8)(0));                  \
            float8 _dv = (float8)(sXd[kb][mb+(OFF)+0], sXd[kb][mb+(OFF)+1],                      \
                                  sXd[kb][mb+(OFF)+2], sXd[kb][mb+(OFF)+3],                      \
                                  sXd[kb][mb+(OFF)+4], sXd[kb][mb+(OFF)+5],                      \
                                  sXd[kb][mb+(OFF)+6], sXd[kb][mb+(OFF)+7]);                     \
            (ACC) = fma(_dv * d_w, convert_float8(_is), (ACC));                                  \
          } while (0)
        _Q8_STEP128(acc0, 0);
        if (m_rem > 8) _Q8_STEP128(acc1, 8);
        if (m_rem > 16) _Q8_STEP128(acc2, 16);
        if (m_rem > 24) _Q8_STEP128(acc3, 24);
        #undef _Q8_STEP128
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (active && m_rem > 0) {
    ZE_Q8_DPAS_STORE8_STRIDED(acc0, 0, dst_col_off, dst_stride);
    if (m_rem > 8) ZE_Q8_DPAS_STORE8_STRIDED(acc1, 8, dst_col_off, dst_stride);
    if (m_rem > 16) ZE_Q8_DPAS_STORE8_STRIDED(acc2, 16, dst_col_off, dst_stride);
    if (m_rem > 24) ZE_Q8_DPAS_STORE8_STRIDED(acc3, 24, dst_col_off, dst_stride);
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_q8_0_dpas128_int8(
    __global const uchar* W_qs,
    __global const ushort* W_d,
    int d_stride,
    __global const char* X_qs,
    __global const float* X_d,
    __global float* Y,
    int M, int N, int K, int add_res) {
  __local short __attribute__((aligned(16))) sX[2][128][16];
  __local float sXd[2][128];
  __local uint __attribute__((aligned(16))) sW[2][8][64];
  __local float sWd[2][64];
  ze_q8_0_dpas128_int8_impl(
      W_qs, W_d, d_stride, X_qs, X_d, Y, M, N, K, 0, N, add_res, sX, sXd, sW, sWd);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_q8_0_dpas128_int8_strided(
    __global const uchar* W_qs,
    __global const ushort* W_d,
    int d_stride,
    __global const char* X_qs,
    __global const float* X_d,
    __global float* Y,
    int M, int N, int K, int dst_col_off, int dst_stride, int add_res) {
  __local short __attribute__((aligned(16))) sX[2][128][16];
  __local float sXd[2][128];
  __local uint __attribute__((aligned(16))) sW[2][8][64];
  __local float sWd[2][64];
  ze_q8_0_dpas128_int8_impl(
      W_qs, W_d, d_stride, X_qs, X_d, Y, M, N, K, dst_col_off, dst_stride, add_res, sX, sXd, sW, sWd);
}

// Legacy FP16 / BF16 Q8_0 fallback entrypoints (kept for module parity).
// High-occupancy K-split Q8_0 SOA x Q8_1 XMX DPAS.8x8 for wide matrices (e.g. DFlash-2!).
// Grid: (ceil(N/16), ceil(M/(M_TILES*8)), 1), Local: 128 (8 simd16 K-splits, 0 WG barriers in K!).
// Loads 4 Q8_0 blocks (128 B = 2 full 64 B cachelines) per row via 100% coalesced uint2 bursts, one step ahead,
// into subgroup-private bank-conflict-free s_w[8][16][33] (16.5 KiB), reuses s_w as s_red.
// Exact arg contract matches k_muse_q8_0_dpas{16,32}_int8 (requires (K & 127) == 0).
#define ZE_Q8_KS_LOAD_A_ROW8(BASE_ROW, B_IDX)                                                 \
  as_short8((ushort8)(                                                                        \
      intel_sub_group_block_read_us(x_u16 + (size_t)min((BASE_ROW)+0, m_max) * row_u16 + (size_t)((B_IDX) << 4)), \
      intel_sub_group_block_read_us(x_u16 + (size_t)min((BASE_ROW)+1, m_max) * row_u16 + (size_t)((B_IDX) << 4)), \
      intel_sub_group_block_read_us(x_u16 + (size_t)min((BASE_ROW)+2, m_max) * row_u16 + (size_t)((B_IDX) << 4)), \
      intel_sub_group_block_read_us(x_u16 + (size_t)min((BASE_ROW)+3, m_max) * row_u16 + (size_t)((B_IDX) << 4)), \
      intel_sub_group_block_read_us(x_u16 + (size_t)min((BASE_ROW)+4, m_max) * row_u16 + (size_t)((B_IDX) << 4)), \
      intel_sub_group_block_read_us(x_u16 + (size_t)min((BASE_ROW)+5, m_max) * row_u16 + (size_t)((B_IDX) << 4)), \
      intel_sub_group_block_read_us(x_u16 + (size_t)min((BASE_ROW)+6, m_max) * row_u16 + (size_t)((B_IDX) << 4)), \
      intel_sub_group_block_read_us(x_u16 + (size_t)min((BASE_ROW)+7, m_max) * row_u16 + (size_t)((B_IDX) << 4))))

#define ZE_Q8_KS_SCALE_ACC(ACC, ISUM, BASE_ROW, B_IDX, DW)                                    \
  do {                                                                                        \
    float8 _d = (float8)(                                                                     \
        X_d[(size_t)min((BASE_ROW)+0, m_max) * (size_t)nblk + (size_t)(B_IDX)],               \
        X_d[(size_t)min((BASE_ROW)+1, m_max) * (size_t)nblk + (size_t)(B_IDX)],               \
        X_d[(size_t)min((BASE_ROW)+2, m_max) * (size_t)nblk + (size_t)(B_IDX)],               \
        X_d[(size_t)min((BASE_ROW)+3, m_max) * (size_t)nblk + (size_t)(B_IDX)],               \
        X_d[(size_t)min((BASE_ROW)+4, m_max) * (size_t)nblk + (size_t)(B_IDX)],               \
        X_d[(size_t)min((BASE_ROW)+5, m_max) * (size_t)nblk + (size_t)(B_IDX)],               \
        X_d[(size_t)min((BASE_ROW)+6, m_max) * (size_t)nblk + (size_t)(B_IDX)],               \
        X_d[(size_t)min((BASE_ROW)+7, m_max) * (size_t)nblk + (size_t)(B_IDX)]);              \
    (ACC) = fma(_d * (DW), convert_float8(ISUM), (ACC));                                      \
  } while (0)

#define ZE_Q8_KS_REDUCE_8_STRIDED(ACC, OFF, K_SPLITS, DST_COL_OFF, DST_STRIDE)                \
  do {                                                                                        \
    __local float* _sr = s_red_f + (size_t)sg * 128u + (size_t)lane;                          \
    _sr[0*16] = (ACC).s0; _sr[1*16] = (ACC).s1; _sr[2*16] = (ACC).s2; _sr[3*16] = (ACC).s3;   \
    _sr[4*16] = (ACC).s4; _sr[5*16] = (ACC).s5; _sr[6*16] = (ACC).s6; _sr[7*16] = (ACC).s7;   \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    if (sg < 8 && active) {                                                                   \
      int _r = sg;                                                                            \
      if ((OFF) + _r < m_rem) {                                                               \
        float _s = 0.0f;                                                                      \
        _Pragma("unroll")                                                                     \
        for (int _k = 0; _k < (K_SPLITS); ++_k) _s += s_red_f[_k * 128 + _r * 16 + lane];     \
        size_t _oi = (size_t)(m_base + (OFF) + _r) * (size_t)(DST_STRIDE)                     \
                   + (size_t)((DST_COL_OFF) + gn);                                            \
        Y[_oi] = add_res ? (Y[_oi] + _s) : _s;                                                \
      }                                                                                       \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
  } while (0)

// Starts loading 16 rows x 128 B of step BK into registers. A 16-row workgroup never crosses a 64-row tile,
// so tiled weights are one contiguous 2 KiB run and row-major weights step by K.
#define ZE_Q8_KS_FETCH(BK)                                                                          \
  do {                                                                                              \
    __global const uchar* _w = W_qs + ze_q8_at(wg_n, (BK) << 7, K, tiled) + (size_t)(lane << 3);    \
    _Pragma("unroll")                                                                               \
    for (int _r = 0; _r < 16; ++_r)                                                                 \
      w_next[_r] = (wg_n + _r < N) ? *((__global const uint2*)(_w + (size_t)_r * w_row_b)) : (uint2)(0u);\
  } while (0)

#define DEFINE_ZE_Q8_DPAS_KS_INT8_BODY(M_TILES, K_SPLITS, DST_COL_OFF, DST_STRIDE)            \
  const int kMRows = (M_TILES) * 8;                                                           \
  int wg_n = (int)get_group_id(0) * 16;                                                       \
  int m_base = (int)get_group_id(1) * kMRows;                                                 \
  if (wg_n >= N || m_base >= M) return;                                                       \
  int m_rem = min(kMRows, M - m_base);                                                        \
  int m_max = M - 1;                                                                          \
  int tid = (int)get_local_id(0);                                                             \
  int sg = tid >> 4;                                                                          \
  int lane = tid & 15;                                                                        \
  int gn = wg_n + lane;                                                                       \
  int active = (gn < N);                                                                      \
  int nblk = K >> 5;                                                                          \
  int n_k4 = K >> 7;                                                                          \
  int tiled = (d_stride < 0);                                                                 \
  int wd_stride = abs(d_stride);                                                              \
  size_t w_row_b = tiled ? (size_t)MUSE_Q8_TILE_BYTES : (size_t)K;                            \
  size_t row_u16 = (size_t)(K >> 1);                                                          \
  __global const ushort* x_u16 = (__global const ushort*)X_qs;                                \
                                                                                              \
  __local uint __attribute__((aligned(16))) s_w[K_SPLITS][16][33];                            \
  __local float s_wd[K_SPLITS][16][4];                                                        \
  __local float* s_red_f = (__local float*)s_w;                                               \
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);                                        \
  float8 acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);                                        \
  float8 acc4 = (float8)(0.0f), acc5 = (float8)(0.0f);                                        \
                                                                                              \
  uint2 w_next[16];                                                                           \
  if (sg < n_k4) ZE_Q8_KS_FETCH(sg);                                                          \
  __attribute__((opencl_unroll_hint(1)))                                                      \
  for (int bk = sg; bk < n_k4; bk += (K_SPLITS)) {                                            \
    int b0 = bk << 2;                                                                         \
    _Pragma("unroll")                                                                         \
    for (int r = 0; r < 16; ++r) {                                                            \
      s_w[sg][r][(lane << 1) + 0] = w_next[r].x;                                              \
      s_w[sg][r][(lane << 1) + 1] = w_next[r].y;                                              \
    }                                                                                         \
    if (bk + (K_SPLITS) < n_k4) ZE_Q8_KS_FETCH(bk + (K_SPLITS));                              \
    if (active) {                                                                             \
      __global const ushort* wd_row = W_d + (size_t)gn * (size_t)wd_stride + (size_t)b0;      \
      _Pragma("unroll")                                                                       \
      for (int j = 0; j < 4; ++j) s_wd[sg][lane][j] = ze_f16_to_f32(wd_row[j]);               \
    } else {                                                                                  \
      _Pragma("unroll")                                                                       \
      for (int j = 0; j < 4; ++j) s_wd[sg][lane][j] = 0.0f;                                   \
    }                                                                                         \
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                   \
    _Pragma("unroll")                                                                         \
    for (int j = 0; j < 4; ++j) {                                                             \
      int b = b0 + j;                                                                         \
      int c0 = j << 3;                                                                        \
      int8 wv = as_int8((uint8)(                                                              \
          s_w[sg][lane][c0 + 0], s_w[sg][lane][c0 + 1],                                       \
          s_w[sg][lane][c0 + 2], s_w[sg][lane][c0 + 3],                                       \
          s_w[sg][lane][c0 + 4], s_w[sg][lane][c0 + 5],                                       \
          s_w[sg][lane][c0 + 6], s_w[sg][lane][c0 + 7]));                                     \
      float dw = s_wd[sg][lane][j];                                                           \
      int8 i0 = intel_sub_group_i8_i8_matrix_mad_k32(ZE_Q8_KS_LOAD_A_ROW8(m_base + 0, b), wv, (int8)(0)); \
      ZE_Q8_KS_SCALE_ACC(acc0, i0, m_base + 0, b, dw);                                        \
      if ((M_TILES) >= 2 && m_rem > 8) {                                                      \
        int8 i1 = intel_sub_group_i8_i8_matrix_mad_k32(ZE_Q8_KS_LOAD_A_ROW8(m_base + 8, b), wv, (int8)(0)); \
        ZE_Q8_KS_SCALE_ACC(acc1, i1, m_base + 8, b, dw);                                      \
      }                                                                                       \
      if ((M_TILES) >= 4 && m_rem > 16) {                                                     \
        int8 i2 = intel_sub_group_i8_i8_matrix_mad_k32(ZE_Q8_KS_LOAD_A_ROW8(m_base + 16, b), wv, (int8)(0)); \
        ZE_Q8_KS_SCALE_ACC(acc2, i2, m_base + 16, b, dw);                                     \
      }                                                                                       \
      if ((M_TILES) >= 4 && m_rem > 24) {                                                     \
        int8 i3 = intel_sub_group_i8_i8_matrix_mad_k32(ZE_Q8_KS_LOAD_A_ROW8(m_base + 24, b), wv, (int8)(0)); \
        ZE_Q8_KS_SCALE_ACC(acc3, i3, m_base + 24, b, dw);                                     \
      }                                                                                       \
      if ((M_TILES) >= 6 && m_rem > 32) {                                                     \
        int8 i4 = intel_sub_group_i8_i8_matrix_mad_k32(ZE_Q8_KS_LOAD_A_ROW8(m_base + 32, b), wv, (int8)(0)); \
        ZE_Q8_KS_SCALE_ACC(acc4, i4, m_base + 32, b, dw);                                     \
      }                                                                                       \
      if ((M_TILES) >= 6 && m_rem > 40) {                                                     \
        int8 i5 = intel_sub_group_i8_i8_matrix_mad_k32(ZE_Q8_KS_LOAD_A_ROW8(m_base + 40, b), wv, (int8)(0)); \
        ZE_Q8_KS_SCALE_ACC(acc5, i5, m_base + 40, b, dw);                                     \
      }                                                                                       \
    }                                                                                         \
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                   \
  }                                                                                           \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  ZE_Q8_KS_REDUCE_8_STRIDED(acc0, 0, K_SPLITS, DST_COL_OFF, DST_STRIDE);                      \
  if ((M_TILES) >= 2 && m_rem > 8)  ZE_Q8_KS_REDUCE_8_STRIDED(acc1, 8, K_SPLITS, DST_COL_OFF, DST_STRIDE);  \
  if ((M_TILES) >= 4 && m_rem > 16) ZE_Q8_KS_REDUCE_8_STRIDED(acc2, 16, K_SPLITS, DST_COL_OFF, DST_STRIDE); \
  if ((M_TILES) >= 4 && m_rem > 24) ZE_Q8_KS_REDUCE_8_STRIDED(acc3, 24, K_SPLITS, DST_COL_OFF, DST_STRIDE); \
  if ((M_TILES) >= 6 && m_rem > 32) ZE_Q8_KS_REDUCE_8_STRIDED(acc4, 32, K_SPLITS, DST_COL_OFF, DST_STRIDE); \
  if ((M_TILES) >= 6 && m_rem > 40) ZE_Q8_KS_REDUCE_8_STRIDED(acc5, 40, K_SPLITS, DST_COL_OFF, DST_STRIDE);

#define DEFINE_ZE_Q8_DPAS_KS_INT8(KNAME, M_TILES, K_SPLITS)                                   \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uchar* W_qs,                                                               \
    __global const ushort* W_d,                                                               \
    int d_stride,                                                                             \
    __global const char* X_qs,                                                                \
    __global const float* X_d,                                                                \
    __global float* Y,                                                                        \
    int M, int N, int K, int add_res) {                                                       \
  DEFINE_ZE_Q8_DPAS_KS_INT8_BODY(M_TILES, K_SPLITS, 0, N)                                     \
}

#define DEFINE_ZE_Q8_DPAS_KS_INT8_STRIDED(KNAME, M_TILES, K_SPLITS)                           \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uchar* W_qs,                                                               \
    __global const ushort* W_d,                                                               \
    int d_stride,                                                                             \
    __global const char* X_qs,                                                                \
    __global const float* X_d,                                                                \
    __global float* Y,                                                                        \
    int M, int N, int K, int dst_col_off, int dst_stride, int add_res) {                      \
  DEFINE_ZE_Q8_DPAS_KS_INT8_BODY(M_TILES, K_SPLITS, dst_col_off, dst_stride)                  \
}

DEFINE_ZE_Q8_DPAS_KS_INT8(k_muse_q8_0_dpas16_ks_int8, 2, 8)
DEFINE_ZE_Q8_DPAS_KS_INT8(k_muse_q8_0_dpas32_ks_int8, 4, 8)
DEFINE_ZE_Q8_DPAS_KS_INT8(k_muse_q8_0_dpas48_ks_int8, 6, 8)
DEFINE_ZE_Q8_DPAS_KS_INT8(k_muse_q8_0_dpas16_ks16_int8, 2, 16)
DEFINE_ZE_Q8_DPAS_KS_INT8(k_muse_q8_0_dpas32_ks16_int8, 4, 16)
DEFINE_ZE_Q8_DPAS_KS_INT8(k_muse_q8_0_dpas48_ks16_int8, 6, 16)
DEFINE_ZE_Q8_DPAS_KS_INT8_STRIDED(k_muse_q8_0_dpas16_ks16_int8_strided, 2, 16)
DEFINE_ZE_Q8_DPAS_KS_INT8_STRIDED(k_muse_q8_0_dpas32_ks16_int8_strided, 4, 16)
DEFINE_ZE_Q8_DPAS_KS_INT8_STRIDED(k_muse_q8_0_dpas48_ks16_int8_strided, 6, 16)
// K/V is 512 rows x 6656: 32 workgroups x 26 splits, two even 128-byte steps each.
DEFINE_ZE_Q8_DPAS_KS_INT8_STRIDED(k_muse_q8_0_dpas16_ks26_int8_strided, 2, 26)
DEFINE_ZE_Q8_DPAS_KS_INT8_STRIDED(k_muse_q8_0_dpas32_ks26_int8_strided, 4, 26)

// Coalesced zero-K-barrier K-split Q8_0 SOA x FP16 XMX DPAS.f16 (replaces scalar wmma16).
// Grid: (ceil(N/16), 1, 1), Local: 128 (8 simd16 K-splits/N-tile, 8 KiB epilogue SLM).
// Packs 2x uint4 raw signed-byte weights -> exact FP16, applying block scale d once after DPAS.
inline uint ze_pack_i8_pair_f16(int lo, int hi) {
  return (uint)ze_f32_to_f16((float)lo) | ((uint)ze_f32_to_f16((float)hi) << 16u);
}

inline int8 ze_unpack_u4_to_f16_b(uint4 w) {
  char4 c0 = as_char4(w.x), c1 = as_char4(w.y), c2 = as_char4(w.z), c3 = as_char4(w.w);
  return as_int8((uint8)(
      ze_pack_i8_pair_f16(c0.x, c0.y), ze_pack_i8_pair_f16(c0.z, c0.w),
      ze_pack_i8_pair_f16(c1.x, c1.y), ze_pack_i8_pair_f16(c1.z, c1.w),
      ze_pack_i8_pair_f16(c2.x, c2.y), ze_pack_i8_pair_f16(c2.z, c2.w),
      ze_pack_i8_pair_f16(c3.x, c3.y), ze_pack_i8_pair_f16(c3.z, c3.w)));
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_q8_0_wmma16_ks(
    __global const uchar* w_qs, __global const ushort* w_d, int d_stride,
    __global const ushort* x_f16, __global float* y,
    int M, int N, int K, int add_res) {
  int tr = (int)get_group_id(0);
  int gn = (tr << 4) + ((int)get_local_id(0) & 15);
  if ((tr << 4) >= N || M <= 0) return;
  int sg = (int)get_local_id(0) >> 4;
  int lane = (int)get_local_id(0) & 15;
  int active = (gn < N);
  int m_rem = min(16, M);
  int m_max = M - 1;
  int nblk = K >> 5;
  __global const uint4* wq4 = active ? (__global const uint4*)(w_qs + (size_t)gn * (size_t)K) : 0;
  __global const ushort* dr = active ? (w_d + (size_t)gn * (size_t)d_stride) : 0;
  __local float s_red[8][128];
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
  if (active) {
    __attribute__((opencl_unroll_hint(1)))
    for (int b = sg; b < nblk; b += 8) {
      float d = ze_f16_to_f32(dr[b]);
      int8 b0 = ze_unpack_u4_to_f16_b(wq4[(b << 1) + 0]);
      int8 b1 = ze_unpack_u4_to_f16_b(wq4[(b << 1) + 1]);
      size_t k0 = (size_t)(b << 5);
      #define _LD_F16_A8(R0, KO) as_short8((ushort8)( \
          intel_sub_group_block_read_us(x_f16 + (size_t)min((R0)+0, m_max) * (size_t)K + (KO)), \
          intel_sub_group_block_read_us(x_f16 + (size_t)min((R0)+1, m_max) * (size_t)K + (KO)), \
          intel_sub_group_block_read_us(x_f16 + (size_t)min((R0)+2, m_max) * (size_t)K + (KO)), \
          intel_sub_group_block_read_us(x_f16 + (size_t)min((R0)+3, m_max) * (size_t)K + (KO)), \
          intel_sub_group_block_read_us(x_f16 + (size_t)min((R0)+4, m_max) * (size_t)K + (KO)), \
          intel_sub_group_block_read_us(x_f16 + (size_t)min((R0)+5, m_max) * (size_t)K + (KO)), \
          intel_sub_group_block_read_us(x_f16 + (size_t)min((R0)+6, m_max) * (size_t)K + (KO)), \
          intel_sub_group_block_read_us(x_f16 + (size_t)min((R0)+7, m_max) * (size_t)K + (KO))))
      float8 p0 = intel_sub_group_f16_f16_matrix_mad_k16(_LD_F16_A8(0, k0), b0, (float8)(0.0f));
      p0 = intel_sub_group_f16_f16_matrix_mad_k16(_LD_F16_A8(0, k0 + 16u), b1, p0);
      acc0 = fma((float8)(d), p0, acc0);
      if (m_rem > 8) {
        float8 p1 = intel_sub_group_f16_f16_matrix_mad_k16(_LD_F16_A8(8, k0), b0, (float8)(0.0f));
        p1 = intel_sub_group_f16_f16_matrix_mad_k16(_LD_F16_A8(8, k0 + 16u), b1, p1);
        acc1 = fma((float8)(d), p1, acc1);
      }
      #undef _LD_F16_A8
    }
  }
  #define _RED_F16_8(ACC, OFF)                                                                \
    do {                                                                                      \
      s_red[sg][(0 << 4) + lane] = (ACC).s0; s_red[sg][(1 << 4) + lane] = (ACC).s1;           \
      s_red[sg][(2 << 4) + lane] = (ACC).s2; s_red[sg][(3 << 4) + lane] = (ACC).s3;           \
      s_red[sg][(4 << 4) + lane] = (ACC).s4; s_red[sg][(5 << 4) + lane] = (ACC).s5;           \
      s_red[sg][(6 << 4) + lane] = (ACC).s6; s_red[sg][(7 << 4) + lane] = (ACC).s7;           \
      barrier(CLK_LOCAL_MEM_FENCE);                                                           \
      if (active && (OFF) + sg < m_rem) {                                                     \
        float _s = 0.0f;                                                                      \
        _Pragma("unroll")                                                                     \
        for (int _k = 0; _k < 8; ++_k) _s += s_red[_k][(sg << 4) + lane];                     \
        size_t _oi = (size_t)((OFF) + sg) * (size_t)N + (size_t)gn;                           \
        y[_oi] = add_res ? (y[_oi] + _s) : _s;                                                \
      }                                                                                       \
      barrier(CLK_LOCAL_MEM_FENCE);                                                           \
    } while (0)
  _RED_F16_8(acc0, 0);
  if (m_rem > 8) _RED_F16_8(acc1, 8);
  #undef _RED_F16_8
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_q8_0_wmma16(
    __global const uchar* w_qs, __global const ushort* w_d, int d_stride,
    __global const ushort* x_f16, __global float* y,
    int M, int N, int K, int add_res) {
  int wg_n = (int)get_group_id(0) * 64;
  if (wg_n >= N || M <= 0) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 3;
  int m_grp = sg >> 2;
  int gn = wg_n + n_grp * 16 + lane;
  int active = (gn < N);
  int m_base = m_grp * 8;
  int m_rem = max(0, min(8, M - m_base));
  int nblk = K >> 5;
  __global const char* wr = active ? ((__global const char*)w_qs + (size_t)gn * (size_t)K) : 0;
  __global const ushort* dr = active ? (w_d + (size_t)gn * (size_t)d_stride) : 0;
  __local ushort sX[16][32];
  float8 acc = (float8)(0.0f);
  __attribute__((opencl_unroll_hint(1)))
  for (int b = 0; b < nblk; ++b) {
    for (int idx = tid; idx < M * 32; idx += 128) {
      int m = idx >> 5, k = idx & 31;
      sX[m][k] = x_f16[(size_t)m * (size_t)K + (size_t)(b * 32 + k)];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active && m_rem > 0) {
      float d = ze_f16_to_f32(dr[b]);
      __global const char* wb = wr + (size_t)(b * 32);
      for (int h = 0; h < 2; ++h) {
        int ko = h * 16;
        uint b_arr[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          ushort w0 = ze_f32_to_f16((float)wb[ko + 2 * j + 0] * d);
          ushort w1 = ze_f32_to_f16((float)wb[ko + 2 * j + 1] * d);
          b_arr[j] = (uint)w0 | ((uint)w1 << 16u);
        }
        int8 bv = as_int8((uint8)(b_arr[0], b_arr[1], b_arr[2], b_arr[3],
                                  b_arr[4], b_arr[5], b_arr[6], b_arr[7]));
        int kc = ko + lane;
        short8 av = as_short8((ushort8)(
            sX[m_base+0][kc], sX[m_base+1][kc], sX[m_base+2][kc], sX[m_base+3][kc],
            sX[m_base+4][kc], sX[m_base+5][kc], sX[m_base+6][kc], sX[m_base+7][kc]));
        acc = intel_sub_group_f16_f16_matrix_mad_k16(av, bv, acc);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (active && m_rem > 0) {
    float a[8] = {acc.s0,acc.s1,acc.s2,acc.s3,acc.s4,acc.s5,acc.s6,acc.s7};
    for (int i = 0; i < 8 && i < m_rem; ++i) {
      size_t oi = (size_t)(m_base + i) * (size_t)N + (size_t)gn;
      y[oi] = add_res ? (y[oi] + a[i]) : a[i];
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_hearth_q8_0_wmma64(
    __global const uchar* W_qs, __global const ushort* W_d, int d_row_stride,
    __global const float* bias, __global const ushort* X_bf16, __global float* Y,
    int M, int N, int K, int add_residual) {
  int wg_n = (int)get_group_id(0) * 64;
  int m_tile = (int)get_group_id(1) * 64;
  if (wg_n >= N || m_tile >= M) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 3;
  int m_grp = sg >> 2;
  int gn = wg_n + n_grp * 16 + lane;
  int active = (gn < N);
  int m_base = m_tile + m_grp * 16;
  int m_rem = max(0, min(16, M - m_base));
  int m_tile_rem = min(64, M - m_tile);
  int nblk = K >> 5;
  __global const char* wr = active ? ((__global const char*)W_qs + (size_t)gn * (size_t)K) : 0;
  __global const ushort* dr = active ? (W_d + (size_t)gn * (size_t)d_row_stride) : 0;
  float b_val = (active && bias) ? bias[gn] : 0.0f;
  __local ushort sX[64][32];
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
  __attribute__((opencl_unroll_hint(1)))
  for (int b = 0; b < nblk; ++b) {
    for (int idx = tid; idx < m_tile_rem * 32; idx += 256) {
      int m = idx >> 5, k = idx & 31;
      sX[m][k] = X_bf16[(size_t)(m_tile + m) * (size_t)K + (size_t)(b * 32 + k)];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active && m_rem > 0) {
      float d = ze_f16_to_f32(dr[b]);
      __global const char* wb = wr + (size_t)(b * 32);
      int mb = m_grp * 16;
      for (int h = 0; h < 2; ++h) {
        int ko = h * 16;
        uint b_arr[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          ushort w0 = ze_f32_to_bf16_rn((float)wb[ko + 2 * j + 0] * d);
          ushort w1 = ze_f32_to_bf16_rn((float)wb[ko + 2 * j + 1] * d);
          b_arr[j] = (uint)w0 | ((uint)w1 << 16u);
        }
        int8 bv = as_int8((uint8)(b_arr[0], b_arr[1], b_arr[2], b_arr[3],
                                  b_arr[4], b_arr[5], b_arr[6], b_arr[7]));
        int kc = ko + lane;
        #define _BF_Q8(ACC, OFF) \
          do { short8 _a = as_short8((ushort8)(sX[mb+(OFF)+0][kc],sX[mb+(OFF)+1][kc],sX[mb+(OFF)+2][kc],sX[mb+(OFF)+3][kc], \
                                               sX[mb+(OFF)+4][kc],sX[mb+(OFF)+5][kc],sX[mb+(OFF)+6][kc],sX[mb+(OFF)+7][kc])); \
               (ACC) = intel_sub_group_bf16_bf16_matrix_mad_k16(_a, bv, (ACC)); } while (0)
        _BF_Q8(acc0, 0);
        if (m_rem > 8) _BF_Q8(acc1, 8);
        #undef _BF_Q8
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (active && m_rem > 0) {
    #define _ST_Q8(ACC, OFF) \
      do { float _a[8] = {(ACC).s0,(ACC).s1,(ACC).s2,(ACC).s3,(ACC).s4,(ACC).s5,(ACC).s6,(ACC).s7}; \
           for (int _i = 0; _i < 8 && ((OFF)+_i) < m_rem; ++_i) { \
             size_t _oi = (size_t)(m_base+(OFF)+_i)*(size_t)N+(size_t)gn; \
             float _v = _a[_i] + b_val; Y[_oi] = add_residual ? (Y[_oi]+_v) : _v; } } while (0)
    _ST_Q8(acc0, 0);
    if (m_rem > 8) _ST_Q8(acc1, 8);
    #undef _ST_Q8
  }
}

// ---------------------------------------------------------------------------
// 4. BF16 Linear Kernels (DFlash-2 Assistant!) — True Xe2 XMX DPAS.bf16!
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_hearth_bf16_gemv_m1(
    __global const ushort* W,
    __global const float* bias,
    __global const float* X,
    __global float* Y,
    int N, int K, int add_residual) {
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
    int k8 = K >> 3;
    __global const uint4* w0_4 = (__global const uint4*)w0;
    __global const uint4* w1_4 = (__global const uint4*)w1;
    __global const float4* x4 = (__global const float4*)X;
    for (int i = lane32; i < k8; i += 32) {
      float4 xa = x4[(i << 1) + 0];
      float4 xb = x4[(i << 1) + 1];
      uint4 p0 = w0_4[i];
      a0 = fma(ze_bf16_to_f32((ushort)(p0.x & 0xFFFFu)), xa.x, a0);
      a0 = fma(ze_bf16_to_f32((ushort)(p0.x >> 16u)), xa.y, a0);
      a0 = fma(ze_bf16_to_f32((ushort)(p0.y & 0xFFFFu)), xa.z, a0);
      a0 = fma(ze_bf16_to_f32((ushort)(p0.y >> 16u)), xa.w, a0);
      a0 = fma(ze_bf16_to_f32((ushort)(p0.z & 0xFFFFu)), xb.x, a0);
      a0 = fma(ze_bf16_to_f32((ushort)(p0.z >> 16u)), xb.y, a0);
      a0 = fma(ze_bf16_to_f32((ushort)(p0.w & 0xFFFFu)), xb.z, a0);
      a0 = fma(ze_bf16_to_f32((ushort)(p0.w >> 16u)), xb.w, a0);
      if (has1) {
        uint4 p1 = w1_4[i];
        a1 = fma(ze_bf16_to_f32((ushort)(p1.x & 0xFFFFu)), xa.x, a1);
        a1 = fma(ze_bf16_to_f32((ushort)(p1.x >> 16u)), xa.y, a1);
        a1 = fma(ze_bf16_to_f32((ushort)(p1.y & 0xFFFFu)), xa.z, a1);
        a1 = fma(ze_bf16_to_f32((ushort)(p1.y >> 16u)), xa.w, a1);
        a1 = fma(ze_bf16_to_f32((ushort)(p1.z & 0xFFFFu)), xb.x, a1);
        a1 = fma(ze_bf16_to_f32((ushort)(p1.z >> 16u)), xb.y, a1);
        a1 = fma(ze_bf16_to_f32((ushort)(p1.w & 0xFFFFu)), xb.z, a1);
        a1 = fma(ze_bf16_to_f32((ushort)(p1.w >> 16u)), xb.w, a1);
      }
    }
    for (int c = (k8 << 3) + lane32; c < K; c += 32) {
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

// DFlash-2 assistant hot path (M<=16 -> Xe2 XMX DPAS.8x8 BF16, SINGLE pass gy=1!).
// Grid: (ceil(N/64), 1, 1), Local: 128 (8 subgroups = 4 N-tiles x 2 M-halves).
// Coalesced uint4 W[64][32] bursts into bank-conflict-free sW[64][17] (4.25 KiB SLM),
// eliminating both the 4x-8x strided DRAM overfetch and the 2x gy=2 weight re-read!
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_hearth_bf16_gemv_multi(
    __global const ushort* W,
    __global const float* bias,
    __global const float* X,
    __global float* Y,
    int M, int N, int K, int add_residual) {
  int wg_n = (int)get_group_id(0) * 64;
  int m_tile = (int)get_group_id(1) * 16;
  if (wg_n >= N || m_tile >= M) return;
  int m_tile_rem = min(16, M - m_tile);
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 3;   // 4 N-tiles = 64 cols
  int m_grp = sg >> 2;  // 2 M-halves = rows 0..7 and 8..15 (zero K-split reduction!)
  int rn = n_grp * 16 + lane;
  int gn = wg_n + rn;
  int active = (gn < N);
  int m_off = m_grp * 8;
  int m_base = m_tile + m_off;
  int m_rem = max(0, min(8, M - m_base));

  __local ushort sX[16][32];
  __local uint sW[64][17];
  float8 acc = (float8)(0.0f);
  int n_k32 = K >> 5;

  __attribute__((opencl_unroll_hint(1)))
  for (int kb = 0; kb < n_k32; ++kb) {
    int k0 = kb << 5;
    for (int idx = tid; idx < m_tile_rem * 32; idx += 128) {
      int m = idx >> 5, k = idx & 31;
      sX[m][k] = ze_f32_to_bf16_rn(X[(size_t)(m_tile + m) * (size_t)K + (size_t)(k0 + k)]);
    }
    ze_load_w_bf16_coalesced(W, wg_n, N, K, k0, tid, 128, sW);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active && m_rem > 0) {
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        int b0 = h << 3;
        int8 bv = as_int8((uint8)(
            sW[rn][b0 + 0], sW[rn][b0 + 1], sW[rn][b0 + 2], sW[rn][b0 + 3],
            sW[rn][b0 + 4], sW[rn][b0 + 5], sW[rn][b0 + 6], sW[rn][b0 + 7]));
        int kc = (h << 4) + lane;
        short8 av = as_short8((ushort8)(
            sX[m_off + 0][kc], (m_rem > 1) ? sX[m_off + 1][kc] : (ushort)0,
            (m_rem > 2) ? sX[m_off + 2][kc] : (ushort)0, (m_rem > 3) ? sX[m_off + 3][kc] : (ushort)0,
            (m_rem > 4) ? sX[m_off + 4][kc] : (ushort)0, (m_rem > 5) ? sX[m_off + 5][kc] : (ushort)0,
            (m_rem > 6) ? sX[m_off + 6][kc] : (ushort)0, (m_rem > 7) ? sX[m_off + 7][kc] : (ushort)0));
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(av, bv, acc);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  // Tail K % 32 (if any)
  int k_tail = n_k32 << 5;
  if (k_tail < K && active && m_rem > 0) {
    __global const ushort* wr = W + (size_t)gn * (size_t)K;
    float a[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    for (int k = k_tail; k < K; ++k) {
      float wv = ze_bf16_to_f32(wr[k]);
      for (int m = 0; m < m_rem; ++m) a[m] = fma(wv, X[(size_t)(m_base + m) * (size_t)K + (size_t)k], a[m]);
    }
    acc += (float8)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
  }

  if (active && m_rem > 0) {
    float b_val = bias ? bias[gn] : 0.0f;
    float a[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
    for (int i = 0; i < 8 && i < m_rem; ++i) {
      size_t oi = (size_t)(m_base + i) * (size_t)N + (size_t)gn;
      float v = a[i] + b_val;
      Y[oi] = add_residual ? (Y[oi] + v) : v;
    }
  }
}

// BF16 WMMA64 (M > 16) — True Xe2 XMX DPAS.8x8 BF16 with coalesced sW[64][17]!
// Grid: (ceil(N/64), ceil(M/64), 1), Local: 256 (4 N-tiles x 4 M-quarters, 16 rows/sg -> 0 spills).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_hearth_bf16_wmma64(
    __global const ushort* W,
    __global const float* bias,
    __global const ushort* X_bf16,
    __global float* Y,
    int M, int N, int K, int add_residual) {
  int wg_n = (int)get_group_id(0) * 64;
  int m_tile = (int)get_group_id(1) * 64;
  if (wg_n >= N || m_tile >= M) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 3;
  int m_grp = sg >> 2;
  int rn = n_grp * 16 + lane;
  int gn = wg_n + rn;
  int active = (gn < N);
  int m_base = m_tile + m_grp * 16;
  int m_rem = max(0, min(16, M - m_base));
  int m_tile_rem = min(64, M - m_tile);
  __global const ushort* wr = active ? (W + (size_t)gn * (size_t)K) : 0;
  float b_val = (active && bias) ? bias[gn] : 0.0f;

  __local ushort sX[64][32];
  __local uint sW[64][17];
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (int k0 = 0; k0 < K; k0 += 32) {
    int k_cnt = min(32, K - k0);
    for (int idx = tid; idx < m_tile_rem * 32; idx += 256) {
      int m = idx >> 5, k = idx & 31;
      sX[m][k] = (k < k_cnt) ? X_bf16[(size_t)(m_tile + m) * (size_t)K + (size_t)(k0 + k)] : (ushort)0;
    }
    if (k_cnt == 32) ze_load_w_bf16_coalesced(W, wg_n, N, K, k0, tid, 256, sW);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active && m_rem > 0) {
      int mb = m_grp * 16;
      for (int h = 0; h < 2; ++h) {
        int ko = h * 16;
        if (ko >= k_cnt) break;
        int8 bv;
        if (k_cnt == 32) {
          int b0 = h << 3;
          bv = as_int8((uint8)(
              sW[rn][b0 + 0], sW[rn][b0 + 1], sW[rn][b0 + 2], sW[rn][b0 + 3],
              sW[rn][b0 + 4], sW[rn][b0 + 5], sW[rn][b0 + 6], sW[rn][b0 + 7]));
        } else {
          uint ba[8];
          for (int j = 0; j < 8; ++j) {
            int c0 = k0 + ko + 2 * j;
            ushort e0 = (ko + 2 * j < k_cnt) ? wr[c0] : (ushort)0;
            ushort e1 = (ko + 2 * j + 1 < k_cnt) ? wr[c0 + 1] : (ushort)0;
            ba[j] = (uint)e0 | ((uint)e1 << 16u);
          }
          bv = as_int8((uint8)(ba[0], ba[1], ba[2], ba[3], ba[4], ba[5], ba[6], ba[7]));
        }
        int kc = ko + lane;
        #define _BF_STEP(ACC, OFF) \
          do { short8 _a = as_short8((ushort8)(sX[mb+(OFF)+0][kc],sX[mb+(OFF)+1][kc],sX[mb+(OFF)+2][kc],sX[mb+(OFF)+3][kc], \
                                               sX[mb+(OFF)+4][kc],sX[mb+(OFF)+5][kc],sX[mb+(OFF)+6][kc],sX[mb+(OFF)+7][kc])); \
               (ACC) = intel_sub_group_bf16_bf16_matrix_mad_k16(_a, bv, (ACC)); } while (0)
        _BF_STEP(acc0, 0);
        if (m_rem > 8) _BF_STEP(acc1, 8);
        #undef _BF_STEP
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (active && m_rem > 0) {
    #define _BF_ST(ACC, OFF) \
      do { float _a[8] = {(ACC).s0,(ACC).s1,(ACC).s2,(ACC).s3,(ACC).s4,(ACC).s5,(ACC).s6,(ACC).s7}; \
           for (int _i = 0; _i < 8 && ((OFF)+_i) < m_rem; ++_i) { \
             size_t _oi = (size_t)(m_base+(OFF)+_i)*(size_t)N+(size_t)gn; \
             float _v = _a[_i] + b_val; Y[_oi] = add_residual ? (Y[_oi]+_v) : _v; } } while (0)
    _BF_ST(acc0, 0);
    if (m_rem > 8) _BF_ST(acc1, 8);
    #undef _BF_ST
  }
}

// ---------------------------------------------------------------------------
// 5. Zero-Scale Split Bit-Plane 2-Bit lm_head Shortlist Kernels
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
// Batched epilogue reduces 32 rows with 2 barriers total (down from 66 -> 4!).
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
  // Reuse s_lut as reduction scratch [16][32] -> 1 barrier total for all 32 rows!
  __local float* s_red = (__local float*)s_lut;
  int n_valid = min(32, max(0, V - w_r0));
  for (int r = 0; r < n_valid; ++r) {
    float s16 = sub_group_reduce_add(acc[r]);
    if (lane16 == 0) s_red[sg * 32 + r] = s16;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane32 < n_valid) {
    int gr = w_r0 + lane32;
    float tot = s_red[(wave * 2) * 32 + lane32] + s_red[(wave * 2 + 1) * 32 + lane32];
    out_scores[gr] = tot * ze_f16_to_f32(row_scale[gr]) * ZE_LM_1B_OPT_SCALE;
  }
}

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
      #pragma unroll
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

// Batched 2-bit Lloyd-Max score using TRUE Xe2 XMX DPAS.8x8 FP16!
// Grid: ((V + 63) / 64, 1, 1), Local: 128 (4 N-tiles x 2 M-halves, 16 rows/sg -> M<=32).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_lm_head_2b_score_batch(
    __global const uint* plane0,
    __global const uint* plane1,
    __global const ushort* row_scale,
    int words_per_row,
    __global const ushort* x_f16,
    __global float* out_scores,
    int M, int V) {
  int wg_n = (int)get_group_id(0) * 64;
  if (wg_n >= V || M <= 0) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 3;   // 4 N-tiles = 64 vocab rows
  int m_grp = sg >> 2;  // 2 M-halves = 32 tokens
  int gn = wg_n + n_grp * 16 + lane;
  int active = (gn < V);
  int m_eff = min(32, M);
  int m_base = m_grp * 16;
  int m_rem = max(0, min(16, m_eff - m_base));
  int nblk = words_per_row;
  int K = nblk << 5;
  __global const uint* p0 = active ? (plane0 + (size_t)gn * (size_t)nblk) : 0;
  __global const uint* p1 = active ? (plane1 + (size_t)gn * (size_t)nblk) : 0;
  float rsc = active ? ze_f16_to_f32(row_scale[gn]) : 0.0f;

  __local ushort sX[32][32];
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (int b = 0; b < nblk; ++b) {
    for (int idx = tid; idx < m_eff * 32; idx += 128) {
      int m = idx >> 5, k = idx & 31;
      sX[m][k] = x_f16[(size_t)m * (size_t)K + (size_t)(b * 32 + k)];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active && m_rem > 0) {
      uint sw = p0[b];
      uint mw = p1[b];
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        int j0 = h * 8;
        uint b_arr[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          int jj = j0 + j;
          uint li = ((sw >> (jj * 2)) & 3u) | (((mw >> (jj * 2)) & 3u) << 2u);
          b_arr[j] = ze_lm2b_pair_fp16x2(li);
        }
        int8 bv = as_int8((uint8)(b_arr[0], b_arr[1], b_arr[2], b_arr[3],
                                  b_arr[4], b_arr[5], b_arr[6], b_arr[7]));
        int kc = h * 16 + lane;
        short8 a0 = as_short8((ushort8)(
            sX[m_base+0][kc], sX[m_base+1][kc], sX[m_base+2][kc], sX[m_base+3][kc],
            sX[m_base+4][kc], sX[m_base+5][kc], sX[m_base+6][kc], sX[m_base+7][kc]));
        acc0 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bv, acc0);
        if (m_rem > 8) {
          short8 a1 = as_short8((ushort8)(
              sX[m_base+8][kc],  sX[m_base+9][kc],  sX[m_base+10][kc], sX[m_base+11][kc],
              sX[m_base+12][kc], sX[m_base+13][kc], sX[m_base+14][kc], sX[m_base+15][kc]));
          acc1 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bv, acc1);
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (active && m_rem > 0) {
    float a0[8] = {acc0.s0,acc0.s1,acc0.s2,acc0.s3,acc0.s4,acc0.s5,acc0.s6,acc0.s7};
    for (int i = 0; i < 8 && i < m_rem; ++i) {
      out_scores[(size_t)(m_base + i) * (size_t)V + (size_t)gn] = a0[i] * rsc;
    }
    if (m_rem > 8) {
      float a1[8] = {acc1.s0,acc1.s1,acc1.s2,acc1.s3,acc1.s4,acc1.s5,acc1.s6,acc1.s7};
      for (int i = 0; i < 8 && (8 + i) < m_rem; ++i) {
        out_scores[(size_t)(m_base + 8 + i) * (size_t)V + (size_t)gn] = a1[i] * rsc;
      }
    }
  }
}

// High-BW 8-way K-split 2-bit Lloyd-Max shortlist score (2.9x faster M<=16, 3.6x faster M<=32!).
// Grid: (ceil(V/16), 1, 1), Local: 128 (8 simd16 K-splits, uint4 coalesced planes, zero K barriers).
// Uses intel_sub_group_block_read_us4 (M<=16) / us2 (M<=32) for L1-cached X loads.
// Requires (words_per_row & 3) == 0 and (K & 15) == 0 (tail handled safely by sg == 0).
inline int8 ze_lm2b_unpack_k16(uint sw, uint mw, int j0) {
  uint b0 = ze_lm2b_pair_fp16x2(((sw >> ((j0+0)*2)) & 3u) | (((mw >> ((j0+0)*2)) & 3u) << 2u));
  uint b1 = ze_lm2b_pair_fp16x2(((sw >> ((j0+1)*2)) & 3u) | (((mw >> ((j0+1)*2)) & 3u) << 2u));
  uint b2 = ze_lm2b_pair_fp16x2(((sw >> ((j0+2)*2)) & 3u) | (((mw >> ((j0+2)*2)) & 3u) << 2u));
  uint b3 = ze_lm2b_pair_fp16x2(((sw >> ((j0+3)*2)) & 3u) | (((mw >> ((j0+3)*2)) & 3u) << 2u));
  uint b4 = ze_lm2b_pair_fp16x2(((sw >> ((j0+4)*2)) & 3u) | (((mw >> ((j0+4)*2)) & 3u) << 2u));
  uint b5 = ze_lm2b_pair_fp16x2(((sw >> ((j0+5)*2)) & 3u) | (((mw >> ((j0+5)*2)) & 3u) << 2u));
  uint b6 = ze_lm2b_pair_fp16x2(((sw >> ((j0+6)*2)) & 3u) | (((mw >> ((j0+6)*2)) & 3u) << 2u));
  uint b7 = ze_lm2b_pair_fp16x2(((sw >> ((j0+7)*2)) & 3u) | (((mw >> ((j0+7)*2)) & 3u) << 2u));
  return as_int8((uint8)(b0, b1, b2, b3, b4, b5, b6, b7));
}

#define ZE_LM2B_LOAD_PAIR4(BASE_ROW, KO, A0, A1, A2, A3)                                      \
  do {                                                                                        \
    ushort4 _r0 = intel_sub_group_block_read_us4(x_f16 + (size_t)min((BASE_ROW)+0, m_max) * (size_t)K + (size_t)(KO)); \
    ushort4 _r1 = intel_sub_group_block_read_us4(x_f16 + (size_t)min((BASE_ROW)+1, m_max) * (size_t)K + (size_t)(KO)); \
    ushort4 _r2 = intel_sub_group_block_read_us4(x_f16 + (size_t)min((BASE_ROW)+2, m_max) * (size_t)K + (size_t)(KO)); \
    ushort4 _r3 = intel_sub_group_block_read_us4(x_f16 + (size_t)min((BASE_ROW)+3, m_max) * (size_t)K + (size_t)(KO)); \
    ushort4 _r4 = intel_sub_group_block_read_us4(x_f16 + (size_t)min((BASE_ROW)+4, m_max) * (size_t)K + (size_t)(KO)); \
    ushort4 _r5 = intel_sub_group_block_read_us4(x_f16 + (size_t)min((BASE_ROW)+5, m_max) * (size_t)K + (size_t)(KO)); \
    ushort4 _r6 = intel_sub_group_block_read_us4(x_f16 + (size_t)min((BASE_ROW)+6, m_max) * (size_t)K + (size_t)(KO)); \
    ushort4 _r7 = intel_sub_group_block_read_us4(x_f16 + (size_t)min((BASE_ROW)+7, m_max) * (size_t)K + (size_t)(KO)); \
    (A0) = as_short8((ushort8)(_r0.s0,_r1.s0,_r2.s0,_r3.s0,_r4.s0,_r5.s0,_r6.s0,_r7.s0));     \
    (A1) = as_short8((ushort8)(_r0.s1,_r1.s1,_r2.s1,_r3.s1,_r4.s1,_r5.s1,_r6.s1,_r7.s1));     \
    (A2) = as_short8((ushort8)(_r0.s2,_r1.s2,_r2.s2,_r3.s2,_r4.s2,_r5.s2,_r6.s2,_r7.s2));     \
    (A3) = as_short8((ushort8)(_r0.s3,_r1.s3,_r2.s3,_r3.s3,_r4.s3,_r5.s3,_r6.s3,_r7.s3));     \
  } while (0)

#define ZE_LM2B_US2_STEP(BASE_ROW, KO, BV0, BV1, ACC)                                         \
  do {                                                                                        \
    ushort2 _r0 = intel_sub_group_block_read_us2(x_f16 + (size_t)min((BASE_ROW)+0, m_max) * (size_t)K + (size_t)(KO)); \
    ushort2 _r1 = intel_sub_group_block_read_us2(x_f16 + (size_t)min((BASE_ROW)+1, m_max) * (size_t)K + (size_t)(KO)); \
    ushort2 _r2 = intel_sub_group_block_read_us2(x_f16 + (size_t)min((BASE_ROW)+2, m_max) * (size_t)K + (size_t)(KO)); \
    ushort2 _r3 = intel_sub_group_block_read_us2(x_f16 + (size_t)min((BASE_ROW)+3, m_max) * (size_t)K + (size_t)(KO)); \
    ushort2 _r4 = intel_sub_group_block_read_us2(x_f16 + (size_t)min((BASE_ROW)+4, m_max) * (size_t)K + (size_t)(KO)); \
    ushort2 _r5 = intel_sub_group_block_read_us2(x_f16 + (size_t)min((BASE_ROW)+5, m_max) * (size_t)K + (size_t)(KO)); \
    ushort2 _r6 = intel_sub_group_block_read_us2(x_f16 + (size_t)min((BASE_ROW)+6, m_max) * (size_t)K + (size_t)(KO)); \
    ushort2 _r7 = intel_sub_group_block_read_us2(x_f16 + (size_t)min((BASE_ROW)+7, m_max) * (size_t)K + (size_t)(KO)); \
    (ACC) = intel_sub_group_f16_f16_matrix_mad_k16(as_short8((ushort8)(_r0.s0,_r1.s0,_r2.s0,_r3.s0,_r4.s0,_r5.s0,_r6.s0,_r7.s0)), (BV0), (ACC)); \
    (ACC) = intel_sub_group_f16_f16_matrix_mad_k16(as_short8((ushort8)(_r0.s1,_r1.s1,_r2.s1,_r3.s1,_r4.s1,_r5.s1,_r6.s1,_r7.s1)), (BV1), (ACC)); \
  } while (0)

#define ZE_LM2B_REDUCE_8(ACC, OFF)                                                            \
  do {                                                                                        \
    __local float* _sr = &s_red[sg][lane];                                                    \
    _sr[0*16] = (ACC).s0; _sr[1*16] = (ACC).s1; _sr[2*16] = (ACC).s2; _sr[3*16] = (ACC).s3;   \
    _sr[4*16] = (ACC).s4; _sr[5*16] = (ACC).s5; _sr[6*16] = (ACC).s6; _sr[7*16] = (ACC).s7;   \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    if (sg < 8 && active && ((OFF) + sg) < m_eff) {                                           \
      float _s = s_red[0][sg*16+lane] + s_red[1][sg*16+lane] + s_red[2][sg*16+lane] + s_red[3][sg*16+lane] \
               + s_red[4][sg*16+lane] + s_red[5][sg*16+lane] + s_red[6][sg*16+lane] + s_red[7][sg*16+lane]; \
      out_scores[(size_t)((OFF) + sg) * (size_t)V + (size_t)gn] = _s * rsc;                   \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
  } while (0)

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_lm_head_2b_score_batch_m16_ks8(
    __global const uint* plane0, __global const uint* plane1,
    __global const ushort* row_scale, int words_per_row,
    __global const ushort* x_f16, __global float* out_scores,
    int M, int V) {
  int wg_n = (int)get_group_id(0) * 16;
  if (wg_n >= V || M <= 0) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int gn = wg_n + lane;
  int active = (gn < V);
  int m_eff = min(16, M);
  int m_max = m_eff - 1;
  int nblk = words_per_row;
  int K = nblk << 5;
  __global const uint* p0 = active ? (plane0 + (size_t)gn * (size_t)nblk) : 0;
  __global const uint* p1 = active ? (plane1 + (size_t)gn * (size_t)nblk) : 0;
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);
  int n4 = nblk >> 2;
  __attribute__((opencl_unroll_hint(1)))
  for (int i = sg; i < n4; i += 8) {
    int b0 = i << 2;
    uint4 s4 = active ? *((__global const uint4*)(p0 + b0)) : (uint4)(0u);
    uint4 m4 = active ? *((__global const uint4*)(p1 + b0)) : (uint4)(0u);
    uint swa[2] = {s4.x, s4.z}, mwa[2] = {m4.x, m4.z};
    uint swb[2] = {s4.y, s4.w}, mwb[2] = {m4.y, m4.w};
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      int ko = (b0 + h * 2) << 5;
      int8 bv0 = ze_lm2b_unpack_k16(swa[h], mwa[h], 0);
      int8 bv1 = ze_lm2b_unpack_k16(swa[h], mwa[h], 8);
      int8 bv2 = ze_lm2b_unpack_k16(swb[h], mwb[h], 0);
      int8 bv3 = ze_lm2b_unpack_k16(swb[h], mwb[h], 8);
      short8 a0, a1, a2, a3;
      ZE_LM2B_LOAD_PAIR4(0, ko, a0, a1, a2, a3);
      acc0 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bv0, acc0);
      acc0 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bv1, acc0);
      acc0 = intel_sub_group_f16_f16_matrix_mad_k16(a2, bv2, acc0);
      acc0 = intel_sub_group_f16_f16_matrix_mad_k16(a3, bv3, acc0);
      if (m_eff > 8) {
        ZE_LM2B_LOAD_PAIR4(8, ko, a0, a1, a2, a3);
        acc1 = intel_sub_group_f16_f16_matrix_mad_k16(a0, bv0, acc1);
        acc1 = intel_sub_group_f16_f16_matrix_mad_k16(a1, bv1, acc1);
        acc1 = intel_sub_group_f16_f16_matrix_mad_k16(a2, bv2, acc1);
        acc1 = intel_sub_group_f16_f16_matrix_mad_k16(a3, bv3, acc1);
      }
    }
  }
  if (sg == 0) {
    for (int b = n4 << 2; b < nblk; ++b) {
      uint sw = active ? p0[b] : 0u;
      uint mw = active ? p1[b] : 0u;
      int ko = b << 5;
      int8 bv0 = ze_lm2b_unpack_k16(sw, mw, 0);
      int8 bv1 = ze_lm2b_unpack_k16(sw, mw, 8);
      ZE_LM2B_US2_STEP(0, ko, bv0, bv1, acc0);
      if (m_eff > 8) ZE_LM2B_US2_STEP(8, ko, bv0, bv1, acc1);
    }
  }
  __local float s_red[8][128];
  float rsc = active ? ze_f16_to_f32(row_scale[gn]) : 0.0f;
  ZE_LM2B_REDUCE_8(acc0, 0);
  if (m_eff > 8) ZE_LM2B_REDUCE_8(acc1, 8);
}

#define DEFINE_ZE_LM2B_SCORE_BATCH_KS8(KNAME, M_MAX, M_TILES)                                 \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* plane0, __global const uint* plane1,                                 \
    __global const ushort* row_scale, int words_per_row,                                      \
    __global const ushort* x_f16, __global float* out_scores,                                 \
    int M, int V) {                                                                           \
  int wg_n = (int)get_group_id(0) * 16;                                                       \
  if (wg_n >= V || M <= 0) return;                                                            \
  int tid = (int)get_local_id(0);                                                             \
  int sg = tid >> 4;                                                                          \
  int lane = tid & 15;                                                                        \
  int gn = wg_n + lane;                                                                       \
  int active = (gn < V);                                                                      \
  int m_eff = min((M_MAX), M);                                                                \
  int m_max = m_eff - 1;                                                                      \
  int nblk = words_per_row;                                                                   \
  int K = nblk << 5;                                                                          \
  __global const uint* p0 = active ? (plane0 + (size_t)gn * (size_t)nblk) : 0;                \
  __global const uint* p1 = active ? (plane1 + (size_t)gn * (size_t)nblk) : 0;                \
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);                                        \
  float8 acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);                                        \
  float8 acc4 = (float8)(0.0f), acc5 = (float8)(0.0f);                                        \
  float8 acc6 = (float8)(0.0f), acc7 = (float8)(0.0f);                                        \
  int n4 = nblk >> 2;                                                                         \
  __attribute__((opencl_unroll_hint(1)))                                                      \
  for (int i = sg; i < n4; i += 8) {                                                          \
    int b0 = i << 2;                                                                          \
    uint4 s4 = active ? *((__global const uint4*)(p0 + b0)) : (uint4)(0u);                    \
    uint4 m4 = active ? *((__global const uint4*)(p1 + b0)) : (uint4)(0u);                    \
    uint swa[4] = {s4.x, s4.y, s4.z, s4.w}, mwa[4] = {m4.x, m4.y, m4.z, m4.w};                \
    _Pragma("unroll")                                                                         \
    for (int j = 0; j < 4; ++j) {                                                             \
      int ko = (b0 + j) << 5;                                                                 \
      int8 bv0 = ze_lm2b_unpack_k16(swa[j], mwa[j], 0);                                       \
      int8 bv1 = ze_lm2b_unpack_k16(swa[j], mwa[j], 8);                                       \
      ZE_LM2B_US2_STEP(0, ko, bv0, bv1, acc0);                                                \
      if ((M_TILES) >= 2 && m_eff > 8)  ZE_LM2B_US2_STEP(8,  ko, bv0, bv1, acc1);             \
      if ((M_TILES) >= 4 && m_eff > 16) ZE_LM2B_US2_STEP(16, ko, bv0, bv1, acc2);             \
      if ((M_TILES) >= 4 && m_eff > 24) ZE_LM2B_US2_STEP(24, ko, bv0, bv1, acc3);             \
      if ((M_TILES) >= 6 && m_eff > 32) ZE_LM2B_US2_STEP(32, ko, bv0, bv1, acc4);             \
      if ((M_TILES) >= 6 && m_eff > 40) ZE_LM2B_US2_STEP(40, ko, bv0, bv1, acc5);             \
      if ((M_TILES) >= 8 && m_eff > 48) ZE_LM2B_US2_STEP(48, ko, bv0, bv1, acc6);             \
      if ((M_TILES) >= 8 && m_eff > 56) ZE_LM2B_US2_STEP(56, ko, bv0, bv1, acc7);             \
    }                                                                                         \
  }                                                                                           \
  if (sg == 0) {                                                                              \
    for (int b = n4 << 2; b < nblk; ++b) {                                                    \
      uint sw = active ? p0[b] : 0u;                                                          \
      uint mw = active ? p1[b] : 0u;                                                          \
      int ko = b << 5;                                                                        \
      int8 bv0 = ze_lm2b_unpack_k16(sw, mw, 0);                                               \
      int8 bv1 = ze_lm2b_unpack_k16(sw, mw, 8);                                               \
      ZE_LM2B_US2_STEP(0, ko, bv0, bv1, acc0);                                                \
      if ((M_TILES) >= 2 && m_eff > 8)  ZE_LM2B_US2_STEP(8,  ko, bv0, bv1, acc1);             \
      if ((M_TILES) >= 4 && m_eff > 16) ZE_LM2B_US2_STEP(16, ko, bv0, bv1, acc2);             \
      if ((M_TILES) >= 4 && m_eff > 24) ZE_LM2B_US2_STEP(24, ko, bv0, bv1, acc3);             \
      if ((M_TILES) >= 6 && m_eff > 32) ZE_LM2B_US2_STEP(32, ko, bv0, bv1, acc4);             \
      if ((M_TILES) >= 6 && m_eff > 40) ZE_LM2B_US2_STEP(40, ko, bv0, bv1, acc5);             \
      if ((M_TILES) >= 8 && m_eff > 48) ZE_LM2B_US2_STEP(48, ko, bv0, bv1, acc6);             \
      if ((M_TILES) >= 8 && m_eff > 56) ZE_LM2B_US2_STEP(56, ko, bv0, bv1, acc7);             \
    }                                                                                         \
  }                                                                                           \
  __local float s_red[8][128];                                                                \
  float rsc = active ? ze_f16_to_f32(row_scale[gn]) : 0.0f;                                   \
  ZE_LM2B_REDUCE_8(acc0, 0);                                                                  \
  if ((M_TILES) >= 2 && m_eff > 8)  ZE_LM2B_REDUCE_8(acc1, 8);                                \
  if ((M_TILES) >= 4 && m_eff > 16) ZE_LM2B_REDUCE_8(acc2, 16);                               \
  if ((M_TILES) >= 4 && m_eff > 24) ZE_LM2B_REDUCE_8(acc3, 24);                               \
  if ((M_TILES) >= 6 && m_eff > 32) ZE_LM2B_REDUCE_8(acc4, 32);                               \
  if ((M_TILES) >= 6 && m_eff > 40) ZE_LM2B_REDUCE_8(acc5, 40);                               \
  if ((M_TILES) >= 8 && m_eff > 48) ZE_LM2B_REDUCE_8(acc6, 48);                               \
  if ((M_TILES) >= 8 && m_eff > 56) ZE_LM2B_REDUCE_8(acc7, 56);                               \
}

DEFINE_ZE_LM2B_SCORE_BATCH_KS8(k_muse_lm_head_2b_score_batch_m32_ks8, 32, 4)
DEFINE_ZE_LM2B_SCORE_BATCH_KS8(k_muse_lm_head_2b_score_batch_m48_ks8, 48, 6)
DEFINE_ZE_LM2B_SCORE_BATCH_KS8(k_muse_lm_head_2b_score_batch_m64_ks8, 64, 8)

// Goes over this lane's scores: the kept ones, or the whole row in blocks of 64 a thread. VAL and IDX are free in BODY.
#define ZE_SL_WALK(BODY)                                                                      \
  for (int _b = sg << 6; _b < N_in; _b += 1024) {                                             \
    float4 _v;                                                                                \
    if (_b + 64 <= N_in) _v = as_float4(intel_sub_group_block_read4((__global const uint*)(row + _b)));         \
    else { int _i = _b + lane; _v = (float4)(_i < N_in ? row[_i] : 0.0f, _i + 16 < N_in ? row[_i + 16] : 0.0f,   \
                                             _i + 32 < N_in ? row[_i + 32] : 0.0f, _i + 48 < N_in ? row[_i + 48] : 0.0f); } \
    { float VAL = _v.x; int IDX = _b + lane; if (IDX < N_in) { BODY } }                       \
    { float VAL = _v.y; int IDX = _b + 16 + lane; if (IDX < N_in) { BODY } }                  \
    { float VAL = _v.z; int IDX = _b + 32 + lane; if (IDX < N_in) { BODY } }                  \
    { float VAL = _v.w; int IDX = _b + 48 + lane; if (IDX < N_in) { BODY } }                  \
  }
#define ZE_SL_EACH(BODY)                                                                      \
  do {                                                                                        \
    if (!whole) { for (int _q = 0; _q < n_kept; ++_q) { float VAL = s_kept[tid][_q]; int IDX = ((int)s_kept_at[tid][_q] >> 2 << 10) + (sg << 6) + (((int)s_kept_at[tid][_q] & 3) << 4) + lane; BODY } } \
    else { ZE_SL_WALK(BODY) }                                                                 \
  } while (0)
#define ZE_SL_KEPT 32

// The short list: the K highest scores of a row. Two walks over the row, then only over the scores each lane kept: those not below
// the lowest of the 256 lanes' second best, about one in 100. Where a lane finds more than it can keep, or the list ends below that mark, the row
// is walked whole. A lane counts first and starts where those before it end, so one row gives one list.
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
    int M, int N_in, int K, int id_stride, int vocab_size) {
  int m = (int)get_group_id(0);
  if (m >= M) return;
  int tid = (int)get_local_id(0), sg = tid >> 4, lane = tid & 15;
  __local uint s_hist[1024];
  __local float s_kept[256][ZE_SL_KEPT];
  __local ushort s_kept_at[256][ZE_SL_KEPT];  // the how manieth of its lane
  __local float s_min[16], s_max[16], s_low[16];
  __local uint s_above[256], s_edge[256];
  __local int s_force[256];
  __local uint s_seen_force[256];
  __local float s_lo, s_hi, s_gmax, s_mark;
  __local uint s_rem, s_gt, s_eq;
  __local int s_done, s_n_force, s_whole;
  __global const float* row = scores + (size_t)m * (size_t)N_in;
  __global int* out_row = out_ids + (size_t)m * (size_t)id_stride;

  if (tid == 0) {
    int nf0 = (force_ids != 0) ? ((dev_n_force != 0) ? (*dev_n_force) : n_force_scalar) : 0;
    s_n_force = max(0, min(256, nf0));
    s_rem = (uint)max(0, min(K, N_in));
    s_gt = 0u; s_eq = 0u; s_done = 0; s_whole = 0;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int nf = s_n_force;
  s_force[tid] = (tid < nf) ? force_ids[tid] : -1;
  s_seen_force[tid] = 0u;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (N_in <= K) {
    int n_emit = min(N_in, id_stride);
    for (int i = tid; i < n_emit; i += 256) {
      int tok = (in_ids != 0) ? in_ids[i] : i;
      out_row[i] = tok;
      for (int j = 0; j < nf; ++j) if (s_force[j] == tok) s_seen_force[j] = 1u;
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

  float lmin = 3.402823466e+38f, lmax = -3.402823466e+38f, lnext = -3.402823466e+38f;
  int odd = 0, n_kept = 0, whole = 1;
  ZE_SL_WALK(if (ze_sl_is_finite_f32(VAL)) { lmin = fmin(lmin, VAL); lnext = fmax(lnext, fmin(lmax, VAL)); lmax = fmax(lmax, VAL); } else odd = 1;)
  float wmin = sub_group_reduce_min(lmin), wmax = sub_group_reduce_max(lmax), wlow = sub_group_reduce_min(lnext);
  if (lane == 0) { s_min[sg] = wmin; s_max[sg] = wmax; s_low[sg] = wlow; }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (tid == 0) {
    float gmn = s_min[0], gmx = s_max[0], low = s_low[0];
    for (int s = 1; s < 16; ++s) { gmn = fmin(gmn, s_min[s]); gmx = fmax(gmx, s_max[s]); low = fmin(low, s_low[s]); }
    s_lo = gmn; s_hi = gmx; s_gmax = gmx; s_mark = low;
    if (!(gmx > gmn)) s_done = 1;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (s_done == 0) {
    float mark = s_mark;
    ZE_SL_WALK(if (!(VAL < mark)) { if (n_kept < ZE_SL_KEPT) { s_kept[tid][n_kept] = VAL; s_kept_at[tid][n_kept] = (ushort)((IDX >> 10 << 2) | ((IDX >> 4) & 3)); } ++n_kept; })
    if (n_kept > ZE_SL_KEPT || odd) s_whole = 1;  // a score that is no number counts as wanted wherever it lies
    barrier(CLK_LOCAL_MEM_FENCE);
    whole = s_whole;
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  for (int pass = 0; pass < 3 && s_done == 0; ++pass) {
    for (int h = tid; h < 1024; h += 256) s_hist[h] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    float lo = s_lo, hi = s_hi, span = hi - lo;
    float inv = (span > 0.0f) ? (1023.0f / span) : 0.0f;
    ZE_SL_EACH(if (ze_sl_is_finite_f32(VAL) && VAL >= lo && VAL <= hi) atomic_inc(&s_hist[clamp((int)((VAL - lo) * inv), 0, 1023)]););
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
      uint rem = s_rem, cum = 0u, pcnt = 0u;
      int pick = -1;
      for (int b = 1023; b >= 0; --b) {
        uint cnt = s_hist[b];
        if (cum + cnt >= rem) { pick = b; pcnt = cnt; break; }
        cum += cnt;
      }
      int found = pick >= 0;
      pick = max(pick, 0);
      float step = span / 1023.0f;
      float eps = 1e-6f * fmax(1.0f, fmax(fabs(lo), fabs(hi)));
      float nlo = fmax(lo, lo + (float)pick * step - eps);
      float nhi = fmin(hi, lo + (float)(pick + 1) * step + eps);
      if (!whole && !(found && nlo >= s_mark)) {
        s_whole = 1;  // the edge lies below what was kept: this round again, over the whole row
      } else {
        s_rem = rem - cum; s_lo = nlo; s_hi = nhi;
        if (pcnt <= 64u || (nhi - nlo) <= eps * 2.0f) s_done = 1;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!whole && s_whole != 0) { whole = 1; --pass; }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  float thr_lo = s_lo, thr_hi = s_hi;
  uint target_k = (uint)min(K, id_stride), n_above = 0u, n_edge = 0u;
#define ZE_SL_SORT(UP, EDGE)                                                                  \
  if (ze_sl_is_finite_f32(VAL) && VAL > thr_hi) { UP; } else if (!ze_sl_is_finite_f32(VAL) || VAL >= thr_lo) { EDGE; }
  ZE_SL_EACH(ZE_SL_SORT(++n_above, ++n_edge));
  s_above[tid] = n_above; s_edge[tid] = n_edge;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (tid == 0) {
    uint a = 0u, e = 0u;
    for (int t = 0; t < 256; ++t) { uint na = s_above[t], ne = s_edge[t]; s_above[t] = a; s_edge[t] = e; a += na; e += ne; }
    s_gt = a; s_eq = e;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  uint n_gt = min(s_gt, target_k), at_above = s_above[tid], at_edge = n_gt + s_edge[tid];
#define ZE_SL_PUT(POS)                                                                        \
  do {                                                                                        \
    uint _p = (POS);                                                                          \
    if (_p < target_k) {                                                                      \
      int tok = (in_ids != 0) ? in_ids[IDX] : IDX;                                            \
      out_row[_p] = tok;                                                                      \
      for (int j = 0; j < nf; ++j) if (s_force[j] == tok) s_seen_force[j] = 1u;               \
    }                                                                                         \
  } while (0)
  ZE_SL_EACH(ZE_SL_SORT(ZE_SL_PUT(at_above++), ZE_SL_PUT(at_edge++)));
  barrier(CLK_LOCAL_MEM_FENCE);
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

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_q8_0_gemv_gather(
    __global const uchar* w_qs, __global const ushort* w_d, int d_stride,
    __global const int* cand_ids, __global const int* cand_counts, int id_stride,
    __global const char* x_qs, __global const float* x_qd,
    __global float* logits, __global float* out_compact_logits,
    int M, int V, int K, int apply_softcap, float output_multiplier, float softcap) {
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
  int n16 = K >> 4;
  float acc = 0.0f;
  if (active) {
    __global const uint4* wq = (__global const uint4*)(w_qs + (size_t)tok * (size_t)K);
    __global const ushort* wd = w_d + (size_t)tok * (size_t)d_stride;
    __global const uint4* xq = (__global const uint4*)(x_qs + (size_t)m * (size_t)K);
    __global const float* xd = x_qd + (size_t)m * (size_t)nblk;
    // 100% contiguous 512B wave bursts (2x in-flight MLP, eliminates 32B stride waste!).
    int i = lane32;
    __attribute__((opencl_unroll_hint(1)))
    for (; i + 32 < n16; i += 64) {
      int i1 = i + 32;
      uint4 q0 = wq[i], q1 = wq[i1];
      uint4 x0 = xq[i], x1 = xq[i1];
      int b0 = i >> 1, b1 = i1 >> 1;
      acc = fma(ze_f16_to_f32(wd[b0]) * xd[b0], (float)ze_sdot16(q0, x0), acc);
      acc = fma(ze_f16_to_f32(wd[b1]) * xd[b1], (float)ze_sdot16(q1, x1), acc);
    }
    if (i < n16) {
      int b0 = i >> 1;
      acc = fma(ze_f16_to_f32(wd[b0]) * xd[b0], (float)ze_sdot16(wq[i], xq[i]), acc);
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

// ---------------------------------------------------------------------------
// Q8_0 matrix for 64 rows and up: the group lays its 64 rows out once a step as the multiplier's own operands (8 rows x 32 columns a
// block), a step ahead, and each of its 16 subgroups takes 16 output columns. Same sums in the same order as the dpas64/dpas128 int8
// kernels, so the same bits. Grid: (ceil(M / 64), ceil(N / 256)), local 256: groups on the same weights stand next to each other, and
// all but the first find them in the card's cache. Needs K % 128 == 0.
// ---------------------------------------------------------------------------
#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable
typedef struct { uint8 b[4]; ushort4 d; } Q8xW;      // 128 columns of 16 rows, one row a lane, and their four scales
typedef struct { ushort4 r[4]; float d; } Q8xA;      // 128 columns of this subgroup's four rows, and one of their 16 scales a lane
inline Q8xW q8x_fetch_w(__global const uchar* W, __global const ushort* Wd, int n, int N, int ks, int K, int tiled, int sd) {
  Q8xW w; __global const uint8* p = (__global const uint8*)(W + ze_q8_at(min(n, N - 1), ks << 7, K, tiled));
  w.b[0] = vload8(0, (__global const uint*)p); w.b[1] = vload8(1, (__global const uint*)p); w.b[2] = vload8(2, (__global const uint*)p); w.b[3] = vload8(3, (__global const uint*)p);
  w.d = vload4(0, Wd + (size_t)min(n, N - 1) * (size_t)sd + (size_t)(ks << 2)); return w;
}
inline Q8xA q8x_fetch_a(__global const char* X, __global const float* Xd, int row0, int m_max, int ks, int K, int lane) {
  Q8xA a;
  #pragma unroll
  for (int i = 0; i < 4; ++i) a.r[i] = intel_sub_group_block_read_us4((__global const ushort*)(X + (size_t)min(row0 + i, m_max) * (size_t)K + (size_t)(ks << 7)));
  a.d = Xd[(size_t)min(row0 + (lane >> 2), m_max) * (size_t)(K >> 5) + (size_t)((ks << 2) + (lane & 3))]; return a;
}
inline void q8x_place(Q8xA a, int sg, int lane, __local ushort* s_a, __local float* s_d) {
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    int r = (sg << 2) + i, o = ((r >> 3) << 9) + ((r & 7) << 4);
    intel_sub_group_block_write_us(s_a + o, a.r[i].s0); intel_sub_group_block_write_us(s_a + o + 128, a.r[i].s1);
    intel_sub_group_block_write_us(s_a + o + 256, a.r[i].s2); intel_sub_group_block_write_us(s_a + o + 384, a.r[i].s3);
  }
  s_d[((lane & 3) << 6) + (sg << 2) + (lane >> 2)] = a.d;
}
#define Q8X_A(R8, C) as_short8(intel_sub_group_block_read_us8((__local const ushort*)(sa + ((R8) << 9) + ((C) << 7))))
#define Q8X_R(R) sub_group_broadcast(((R) < 16) ? dx.s0 : ((R) < 32) ? dx.s1 : ((R) < 48) ? dx.s2 : dx.s3, (R) & 15)
#define Q8X_R8(R) (float8)(Q8X_R(R), Q8X_R((R) + 1), Q8X_R((R) + 2), Q8X_R((R) + 3), Q8X_R((R) + 4), Q8X_R((R) + 5), Q8X_R((R) + 6), Q8X_R((R) + 7))
#define Q8X_MUL(R8, P) { int8 _is = intel_sub_group_i8_i8_matrix_mad_k32(P, bw, (int8)(0)); acc[R8] = fma(Q8X_R8((R8) * 8) * dw, convert_float8(_is), acc[R8]); }
inline void q8x_body(
    __global const uchar* W_qs, __global const ushort* W_d, int d_stride, __global const char* X_qs, __global const float* X_d, __global float* Y,
    int M, int N, int K, int dst_col_off, int dst_stride, int add_res, __local ushort s_a[2][4096], __local float s_d[2][256]) {
  int n0 = (int)get_group_id(1) * 256, m_base = (int)get_group_id(0) * 64; if (n0 >= N || m_base >= M) return;
  int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id(), n = n0 + (sg << 4) + lane, m_max = M - 1, n_k4 = K >> 7, tiled = d_stride < 0, sd = abs(d_stride);
  int mine = (n0 + (sg << 4)) < N; float8 acc[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = (float8)(0.0f);
  Q8xW wn = q8x_fetch_w(W_qs, W_d, n, N, 0, K, tiled, sd); Q8xA an = q8x_fetch_a(X_qs, X_d, m_base + (sg << 2), m_max, 0, K, lane); int w = 0;
  __attribute__((opencl_unroll_hint(1)))
  for (int ks = 0; ks < n_k4; ++ks, w ^= 1) {
    q8x_place(an, sg, lane, s_a[w], s_d[w]); intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE); Q8xW wc = wn;
    if (ks + 1 < n_k4) { an = q8x_fetch_a(X_qs, X_d, m_base + (sg << 2), m_max, ks + 1, K, lane); wn = q8x_fetch_w(W_qs, W_d, n, N, ks + 1, K, tiled, sd); }
    float4 dws = (float4)(ze_f16_to_f32(wc.d.s0), ze_f16_to_f32(wc.d.s1), ze_f16_to_f32(wc.d.s2), ze_f16_to_f32(wc.d.s3));
    intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE); __local const ushort* sa = s_a[w];
    if (mine) {
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        int8 bw = as_int8(wc.b[c]); float dw = dws[c]; float4 dx = as_float4(intel_sub_group_block_read4((__local const uint*)(s_d[w] + (c << 6))));
        short8 p = Q8X_A(0, c), q = Q8X_A(1, c), r = Q8X_A(2, c), t = Q8X_A(3, c);
        Q8X_MUL(0, p) p = Q8X_A(4, c); Q8X_MUL(1, q) q = Q8X_A(5, c); Q8X_MUL(2, r) r = Q8X_A(6, c); Q8X_MUL(3, t) t = Q8X_A(7, c);
        Q8X_MUL(4, p) Q8X_MUL(5, q) Q8X_MUL(6, r) Q8X_MUL(7, t)
      }
    }
  }
  if (n >= N) return;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v[8] = {acc[i].s0, acc[i].s1, acc[i].s2, acc[i].s3, acc[i].s4, acc[i].s5, acc[i].s6, acc[i].s7};
    #pragma unroll
    for (int r = 0; r < 8; ++r) if (m_base + i * 8 + r < M) { size_t o = (size_t)(m_base + i * 8 + r) * (size_t)dst_stride + (size_t)(dst_col_off + n); Y[o] = add_res ? (Y[o] + v[r]) : v[r]; }
  }
}
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void k_muse_q8_0_x8r_int8(__global const uchar* W_qs, __global const ushort* W_d, int d_stride, __global const char* X_qs, __global const float* X_d, __global float* Y, int M, int N, int K, int add_res) {
  __local ushort __attribute__((aligned(64))) s_a[2][4096]; __local float __attribute__((aligned(64))) s_d[2][256];
  q8x_body(W_qs, W_d, d_stride, X_qs, X_d, Y, M, N, K, 0, N, add_res, s_a, s_d);
}
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void k_muse_q8_0_x8r_int8_strided(__global const uchar* W_qs, __global const ushort* W_d, int d_stride, __global const char* X_qs, __global const float* X_d, __global float* Y, int M, int N, int K, int dst_col_off, int dst_stride, int add_res) {
  __local ushort __attribute__((aligned(64))) s_a[2][4096]; __local float __attribute__((aligned(64))) s_d[2][256];
  q8x_body(W_qs, W_d, d_stride, X_qs, X_d, Y, M, N, K, dst_col_off, dst_stride, add_res, s_a, s_d);
}

// ---------------------------------------------------------------------------
// Q8_0 matrix for up to 32 rows, K split over the group: the k_muse_q8_0_dpas{16,32}_ks{,16}_int8 kernels with the same splits, the
// same order of sums and the same bits. Each lane loads its own output row, which is already the multiplier's operand, a step ahead;
// a row of activations comes 128 columns at a time and all their scales in one load, in place of 144 loads of 4 to 32 bytes.
// ---------------------------------------------------------------------------
#define Q8K_A(T, S) as_short8((ushort8)(a[(T) * 8 + 0].S, a[(T) * 8 + 1].S, a[(T) * 8 + 2].S, a[(T) * 8 + 3].S, a[(T) * 8 + 4].S, a[(T) * 8 + 5].S, a[(T) * 8 + 6].S, a[(T) * 8 + 7].S))
#define Q8K_R(T, S, R) sub_group_broadcast(dx[(T) >> 1].S, (((T) & 1) << 3) + (R))
#define Q8K_D(T, S) (float8)(Q8K_R(T, S, 0), Q8K_R(T, S, 1), Q8K_R(T, S, 2), Q8K_R(T, S, 3), Q8K_R(T, S, 4), Q8K_R(T, S, 5), Q8K_R(T, S, 6), Q8K_R(T, S, 7))
#define Q8K_MUL(T, S) { int8 _is = intel_sub_group_i8_i8_matrix_mad_k32(Q8K_A(T, S), bw, (int8)(0)); acc[T] = fma(Q8K_D(T, S) * dw, convert_float8(_is), acc[T]); }
#define Q8K_COLS(C, S, TILES) { int8 bw = as_int8(wc.b[C]); float dw = ze_f16_to_f32(wc.d.S); Q8K_MUL(0, S) if (m_rem > 8) Q8K_MUL(1, S) \
    if ((TILES) > 2) { if (m_rem > 16) Q8K_MUL(2, S) if (m_rem > 24) Q8K_MUL(3, S) } }
#define DEFINE_ZE_Q8K(KNAME, TILES, KS, EXTRA_ARGS, DST_COL_OFF, DST_STRIDE)                  \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__attribute__((reqd_work_group_size((KS) * 16, 1, 1)))                                        \
__kernel void KNAME(__global const uchar* W_qs, __global const ushort* W_d, int d_stride, __global const char* X_qs, __global const float* X_d, \
                    __global float* Y, int M, int N, int K EXTRA_ARGS, int add_res) {         \
  const int rows = (TILES) * 8;                                                               \
  int wg_n = (int)get_group_id(0) * 16, m_base = (int)get_group_id(1) * rows;                 \
  if (wg_n >= N || m_base >= M) return;                                                       \
  int sg = (int)get_sub_group_id(), lane = (int)get_sub_group_local_id(), n = wg_n + lane;    \
  int m_rem = min(rows, M - m_base), m_max = M - 1, n_k4 = K >> 7, tiled = d_stride < 0, sd = abs(d_stride); \
  __local float __attribute__((aligned(64))) s_red[KS][(TILES) * 8][16];                      \
  float8 acc[TILES];                                                                          \
  _Pragma("unroll")                                                                           \
  for (int i = 0; i < (TILES); ++i) acc[i] = (float8)(0.0f);                                  \
  Q8xW wn;                                                                                    \
  if (sg < n_k4) wn = q8x_fetch_w(W_qs, W_d, n, N, sg, K, tiled, sd);                         \
  __attribute__((opencl_unroll_hint(1)))                                                      \
  for (int ks = sg; ks < n_k4; ks += (KS)) {                                                  \
    ushort4 a[(TILES) * 8]; float4 dx[((TILES) + 1) >> 1];                                    \
    _Pragma("unroll")                                                                         \
    for (int i = 0; i < (TILES) * 8; ++i)                                                     \
      a[i] = intel_sub_group_block_read_us4((__global const ushort*)(X_qs + (uint)(min(m_base + i, m_max) * K + (ks << 7)))); \
    _Pragma("unroll")                                                                         \
    for (int i = 0; i < (((TILES) + 1) >> 1); ++i)                                            \
      dx[i] = vload4(0, X_d + (uint)(min(m_base + (i << 4) + lane, m_max) * (K >> 5) + (ks << 2))); \
    Q8xW wc = wn;                                                                             \
    if (ks + (KS) < n_k4) wn = q8x_fetch_w(W_qs, W_d, n, N, ks + (KS), K, tiled, sd);         \
    Q8K_COLS(0, s0, TILES) Q8K_COLS(1, s1, TILES) Q8K_COLS(2, s2, TILES) Q8K_COLS(3, s3, TILES) \
  }                                                                                           \
  _Pragma("unroll")                                                                           \
  for (int i = 0; i < (TILES); ++i)                                                           \
    intel_sub_group_block_write8((__local uint*)&s_red[sg][i * 8][0], as_uint8(acc[i]));      \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  _Pragma("unroll")                                                                           \
  for (int r = (sg & 7); r < (((KS) == 8 || sg < 8) ? rows : 0); r += 8) {                    \
    if (r < m_rem && n < N) {                                                                 \
      float v = 0.0f;                                                                         \
      _Pragma("unroll")                                                                       \
      for (int k = 0; k < (KS); ++k) v += s_red[k][r][lane];                                  \
      size_t o = (size_t)(m_base + r) * (size_t)(DST_STRIDE) + (size_t)((DST_COL_OFF) + n);   \
      Y[o] = add_res ? (Y[o] + v) : v;                                                        \
    }                                                                                         \
  }                                                                                           \
}
#define Q8K_COMMA ,
DEFINE_ZE_Q8K(k_muse_q8_0_own16_ks_int8, 2, 8, , 0, N)
DEFINE_ZE_Q8K(k_muse_q8_0_own32_ks_int8, 4, 8, , 0, N)
DEFINE_ZE_Q8K(k_muse_q8_0_own16_ks16_int8_strided, 2, 16, Q8K_COMMA int dst_col_off Q8K_COMMA int dst_stride, dst_col_off, dst_stride)
DEFINE_ZE_Q8K(k_muse_q8_0_own32_ks16_int8_strided, 4, 16, Q8K_COMMA int dst_col_off Q8K_COMMA int dst_stride, dst_col_off, dst_stride)

#endif  // ANNUL_MUSE_Q8_BF16_ZE_CL
