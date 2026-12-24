// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Intel Xe2 (bmg-g31 / bmg-g21) OCP MXFP4 (E2M1 + E8M0)
// Linear & Fused SwiGLU Kernels.
//
// Layout matches DevMatKind::Mxfp4Soa:
//   W_qs: [N, K/32, 16] bytes (byte i packs low=blk[2*i], high=blk[2*i+1] E2M1)
//   W_sc: [N, sc_stride] bytes (biased E8M0 scale S = 2^(e - 127), e=0 => 0.0f)
//
// Exact lossless integer representation:
//   2 * E2M1 is exact in int8: {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}.
//   Multiplying the block scale by 0.5f yields exact FP32 products on both
//   ze_sdot16 (M=1) and native Xe2 XMX DPAS.s8 (`intel_sub_group_i8_i8_matrix_mad_k32`).

#ifndef ANNUL_MUSE_MXFP4_ZE_CL
#define ANNUL_MUSE_MXFP4_ZE_CL

#include "muse_core_ze.cl"

#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

inline float ze_e8m0_half_to_f32(uchar e) {
  return (e == 0u) ? 0.0f : (as_float(((uint)e) << 23u) * 0.5f);
}

inline uint ze_e2m1_x2_byte(uint nib) {
  uint m = (0xC8643210u >> ((nib & 7u) << 2u)) & 0xFu;
  return ((nib & 8u) ? (0u - m) : m) & 0xFFu;
}

inline uint2 ze_e2m1_x2_u32(uint w) {
  uint lo = ze_e2m1_x2_byte(w & 0xFu) |
            (ze_e2m1_x2_byte((w >> 4u) & 0xFu) << 8u) |
            (ze_e2m1_x2_byte((w >> 8u) & 0xFu) << 16u) |
            (ze_e2m1_x2_byte((w >> 12u) & 0xFu) << 24u);
  uint hi = ze_e2m1_x2_byte((w >> 16u) & 0xFu) |
            (ze_e2m1_x2_byte((w >> 20u) & 0xFu) << 8u) |
            (ze_e2m1_x2_byte((w >> 24u) & 0xFu) << 16u) |
            (ze_e2m1_x2_byte((w >> 28u) & 0xFu) << 24u);
  return (uint2)(lo, hi);
}

inline int8 ze_mxfp4_unpack_blk32_s8(uint4 q4) {
  uint2 u0 = ze_e2m1_x2_u32(q4.x);
  uint2 u1 = ze_e2m1_x2_u32(q4.y);
  uint2 u2 = ze_e2m1_x2_u32(q4.z);
  uint2 u3 = ze_e2m1_x2_u32(q4.w);
  return as_int8((uint8)(u0.x, u0.y, u1.x, u1.y, u2.x, u2.y, u3.x, u3.y));
}

// ---------------------------------------------------------------------------
// 1. MXFP4 x Q8_1 GEMV M=1 — K-Coalesced uint4 Bursts, 0 SLM, 0 Barriers!
//    Grid: (ceil(N/16), 1, 1), Local: 128 (8 simd16 subgroups x 2 rows = 16 rows/WG).
//    Matches k_hearth_q8_0_gemv_m1: shares X_qs/X_qd across both rows.
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_mxfp4_gemv_m1_q8(
    __global const uchar* W_qs,
    __global const uchar* W_sc,
    int sc_stride,
    __global const char* X_qs,
    __global const float* X_qd,
    __global float* Y,
    int N,
    int K,
    int add_res) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int r0 = (int)get_group_id(0) * 16 + (sg << 1);
  if (r0 >= N) return;
  int r1 = r0 + 1;
  int has1 = (r1 < N);
  int nblk = K >> 5;
  __global const uint4* w0_4 = (__global const uint4*)(W_qs + (size_t)r0 * (size_t)nblk * 16u);
  __global const uint4* w1_4 = has1 ? (__global const uint4*)(W_qs + (size_t)r1 * (size_t)nblk * 16u) : 0;
  __global const uchar* s0 = W_sc + (size_t)r0 * (size_t)sc_stride;
  __global const uchar* s1 = has1 ? (W_sc + (size_t)r1 * (size_t)sc_stride) : 0;
  __global const uint4* x4 = (__global const uint4*)X_qs;

  float acc0 = 0.0f, acc1 = 0.0f;
  __attribute__((opencl_unroll_hint(1)))
  for (int b = lane; b < nblk; b += 16) {
    uint4 xl = x4[(b << 1) + 0];
    uint4 xh = x4[(b << 1) + 1];
    float xd = X_qd[b];
    int8 wv0 = ze_mxfp4_unpack_blk32_s8(w0_4[b]);
    int dp0 = ze_sdot16((uint4)((uint)wv0.s0, (uint)wv0.s1, (uint)wv0.s2, (uint)wv0.s3), xl) +
              ze_sdot16((uint4)((uint)wv0.s4, (uint)wv0.s5, (uint)wv0.s6, (uint)wv0.s7), xh);
    acc0 = fma(ze_e8m0_half_to_f32(s0[b]) * xd, (float)dp0, acc0);
    if (has1) {
      int8 wv1 = ze_mxfp4_unpack_blk32_s8(w1_4[b]);
      int dp1 = ze_sdot16((uint4)((uint)wv1.s0, (uint)wv1.s1, (uint)wv1.s2, (uint)wv1.s3), xl) +
                ze_sdot16((uint4)((uint)wv1.s4, (uint)wv1.s5, (uint)wv1.s6, (uint)wv1.s7), xh);
      acc1 = fma(ze_e8m0_half_to_f32(s1[b]) * xd, (float)dp1, acc1);
    }
  }
  acc0 = sub_group_reduce_add(acc0);
  if (has1) acc1 = sub_group_reduce_add(acc1);
  if (lane == 0) {
    Y[r0] = add_res ? (Y[r0] + acc0) : acc0;
    if (has1) Y[r1] = add_res ? (Y[r1] + acc1) : acc1;
  }
}

// ---------------------------------------------------------------------------
// 2. Fused MXFP4 Gate+Up + SwiGLU + Optional Q8_1 Quant M=1
//    Grid: (ceil(H/32), 1, 1), Local: 256 (16 simd16 = 32 output rows = 1 Q8_1 blk).
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_mxfp4_mlp_gu_swiglu_m1_q8(
    __global const uchar* W_qs,
    __global const uchar* W_sc,
    int sc_stride,
    __global const char* X_qs,
    __global const float* X_qd,
    __global float* out_mlp_h,
    __global ushort* out_act_f16,
    __global ushort* out_act_bf16,
    __global char* out_mlp_q8_qs,
    __global float* out_mlp_q8_d,
    int H,
    int D) {
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int h_base = (int)get_group_id(0) * 32;
  int r0 = h_base + sg * 2;
  int r1 = r0 + 1;
  int has0 = (r0 < H);
  int has1 = (r1 < H);
  int nblk = D >> 5;
  size_t row_q4 = (size_t)nblk;

  __global const uint4* wq_base = (__global const uint4*)W_qs;
  __global const uint4* x4 = (__global const uint4*)X_qs;

  float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
  __attribute__((opencl_unroll_hint(1)))
  for (int b = lane; b < nblk; b += 16) {
    uint4 xl = x4[(b << 1) + 0];
    uint4 xh = x4[(b << 1) + 1];
    float xd = X_qd[b];
    if (has0) {
      int8 wg0 = ze_mxfp4_unpack_blk32_s8(wq_base[(size_t)r0 * row_q4 + (size_t)b]);
      int8 wu0 = ze_mxfp4_unpack_blk32_s8(wq_base[(size_t)(r0 + H) * row_q4 + (size_t)b]);
      int dpg0 = ze_sdot16((uint4)((uint)wg0.s0, (uint)wg0.s1, (uint)wg0.s2, (uint)wg0.s3), xl) +
                 ze_sdot16((uint4)((uint)wg0.s4, (uint)wg0.s5, (uint)wg0.s6, (uint)wg0.s7), xh);
      int dpu0 = ze_sdot16((uint4)((uint)wu0.s0, (uint)wu0.s1, (uint)wu0.s2, (uint)wu0.s3), xl) +
                 ze_sdot16((uint4)((uint)wu0.s4, (uint)wu0.s5, (uint)wu0.s6, (uint)wu0.s7), xh);
      float sg0 = ze_e8m0_half_to_f32(W_sc[(size_t)r0 * (size_t)sc_stride + (size_t)b]) * xd;
      float su0 = ze_e8m0_half_to_f32(W_sc[(size_t)(r0 + H) * (size_t)sc_stride + (size_t)b]) * xd;
      g0 = fma(sg0, (float)dpg0, g0);
      u0 = fma(su0, (float)dpu0, u0);
    }
    if (has1) {
      int8 wg1 = ze_mxfp4_unpack_blk32_s8(wq_base[(size_t)r1 * row_q4 + (size_t)b]);
      int8 wu1 = ze_mxfp4_unpack_blk32_s8(wq_base[(size_t)(r1 + H) * row_q4 + (size_t)b]);
      int dpg1 = ze_sdot16((uint4)((uint)wg1.s0, (uint)wg1.s1, (uint)wg1.s2, (uint)wg1.s3), xl) +
                 ze_sdot16((uint4)((uint)wg1.s4, (uint)wg1.s5, (uint)wg1.s6, (uint)wg1.s7), xh);
      int dpu1 = ze_sdot16((uint4)((uint)wu1.s0, (uint)wu1.s1, (uint)wu1.s2, (uint)wu1.s3), xl) +
                 ze_sdot16((uint4)((uint)wu1.s4, (uint)wu1.s5, (uint)wu1.s6, (uint)wu1.s7), xh);
      float sg1 = ze_e8m0_half_to_f32(W_sc[(size_t)r1 * (size_t)sc_stride + (size_t)b]) * xd;
      float su1 = ze_e8m0_half_to_f32(W_sc[(size_t)(r1 + H) * (size_t)sc_stride + (size_t)b]) * xd;
      g1 = fma(sg1, (float)dpg1, g1);
      u1 = fma(su1, (float)dpu1, u1);
    }
  }
  g0 = sub_group_reduce_add(g0);
  u0 = sub_group_reduce_add(u0);
  g1 = sub_group_reduce_add(g1);
  u1 = sub_group_reduce_add(u1);

  __local float s_v[32];
  if (lane == 0) {
    float v0 = has0 ? (ze_silu(g0) * u0) : 0.0f;
    float v1 = has1 ? (ze_silu(g1) * u1) : 0.0f;
    s_v[sg * 2] = v0;
    s_v[sg * 2 + 1] = v1;
    if (has0) {
      if (out_mlp_h) out_mlp_h[r0] = v0;
      if (out_act_f16) out_act_f16[r0] = ze_f32_to_f16(v0);
      if (out_act_bf16) out_act_bf16[r0] = ze_f32_to_bf16_rn(v0);
    }
    if (has1) {
      if (out_mlp_h) out_mlp_h[r1] = v1;
      if (out_act_f16) out_act_f16[r1] = ze_f32_to_f16(v1);
      if (out_act_bf16) out_act_bf16[r1] = ze_f32_to_bf16_rn(v1);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (out_mlp_q8_qs && out_mlp_q8_d && sg == 0) {
    int ob = h_base >> 5;
    ze_quant_q8_block32_sg16(
        s_v[lane], (h_base + lane) < H,
        s_v[16 + lane], (h_base + 16 + lane) < H,
        lane,
        out_mlp_q8_qs + (size_t)h_base,
        out_mlp_q8_d + (size_t)ob);
  }
}

#define ZE_MXFP4_DPAS_STORE8(ACC, OFF)                                                        \
  do {                                                                                        \
    float _a[8] = {(ACC).s0, (ACC).s1, (ACC).s2, (ACC).s3,                                    \
                   (ACC).s4, (ACC).s5, (ACC).s6, (ACC).s7};                                   \
    for (int _i = 0; _i < 8 && ((OFF) + _i) < m_rem; ++_i) {                                  \
      size_t _oi = (size_t)(m_base + (OFF) + _i) * (size_t)N + (size_t)gn;                    \
      Y[_oi] = add_res ? (Y[_oi] + _a[_i]) : _a[_i];                                          \
    }                                                                                         \
  } while (0)

#define ZE_MXFP4_DPAS_STEP(ACC, OFF)                                                          \
  do {                                                                                        \
    short8 _a = (short8)(sX[mb + (OFF) + 0][lane], sX[mb + (OFF) + 1][lane],                  \
                         sX[mb + (OFF) + 2][lane], sX[mb + (OFF) + 3][lane],                  \
                         sX[mb + (OFF) + 4][lane], sX[mb + (OFF) + 5][lane],                  \
                         sX[mb + (OFF) + 6][lane], sX[mb + (OFF) + 7][lane]);                 \
    int8 _i0 = intel_sub_group_i8_i8_matrix_mad_k32(_a, wv, (int8)(0));                       \
    float8 _d0 = (float8)(sXd[mb + (OFF) + 0], sXd[mb + (OFF) + 1],                           \
                          sXd[mb + (OFF) + 2], sXd[mb + (OFF) + 3],                           \
                          sXd[mb + (OFF) + 4], sXd[mb + (OFF) + 5],                           \
                          sXd[mb + (OFF) + 6], sXd[mb + (OFF) + 7]);                          \
    (ACC) = fma(_d0 * d_w, convert_float8(_i0), (ACC));                                       \
  } while (0)

// ---------------------------------------------------------------------------
// 3 & 4. Coalesced Zero-WG-Barrier K-Split MXFP4 x Q8_1 XMX DPAS.s8 k32
//    Grid: (ceil(N/16), 1, 1), Local: 128 (8 simd16 K-splits/N-tile, 0 WG barriers in K!).
//    Loads 4 contiguous MXFP4 blocks (64B = 1 full cacheline) per row via coalesced
//    4-lane uint4 bursts, unpacks to exact int8 (2*E2M1) into bank-conflict-free
//    s_w[8][16][33] (16.5 KiB), broadcasts X via intel_sub_group_block_read_us.
// ---------------------------------------------------------------------------
#define ZE_MXFP4_KS_LOAD_A_ROW8(BASE_ROW, B_IDX)                                              \
  as_short8((ushort8)(                                                                        \
      intel_sub_group_block_read_us(x_u16 + (size_t)min((BASE_ROW)+0, m_max) * row_u16 + (size_t)((B_IDX) << 4)), \
      intel_sub_group_block_read_us(x_u16 + (size_t)min((BASE_ROW)+1, m_max) * row_u16 + (size_t)((B_IDX) << 4)), \
      intel_sub_group_block_read_us(x_u16 + (size_t)min((BASE_ROW)+2, m_max) * row_u16 + (size_t)((B_IDX) << 4)), \
      intel_sub_group_block_read_us(x_u16 + (size_t)min((BASE_ROW)+3, m_max) * row_u16 + (size_t)((B_IDX) << 4)), \
      intel_sub_group_block_read_us(x_u16 + (size_t)min((BASE_ROW)+4, m_max) * row_u16 + (size_t)((B_IDX) << 4)), \
      intel_sub_group_block_read_us(x_u16 + (size_t)min((BASE_ROW)+5, m_max) * row_u16 + (size_t)((B_IDX) << 4)), \
      intel_sub_group_block_read_us(x_u16 + (size_t)min((BASE_ROW)+6, m_max) * row_u16 + (size_t)((B_IDX) << 4)), \
      intel_sub_group_block_read_us(x_u16 + (size_t)min((BASE_ROW)+7, m_max) * row_u16 + (size_t)((B_IDX) << 4))))

#define ZE_MXFP4_KS_SCALE_ACC(ACC, ISUM, BASE_ROW, B_IDX, DW)                                 \
  do {                                                                                        \
    float8 _d = (float8)(                                                                     \
        X_qd[(size_t)min((BASE_ROW)+0, m_max) * (size_t)nblk + (size_t)(B_IDX)],              \
        X_qd[(size_t)min((BASE_ROW)+1, m_max) * (size_t)nblk + (size_t)(B_IDX)],              \
        X_qd[(size_t)min((BASE_ROW)+2, m_max) * (size_t)nblk + (size_t)(B_IDX)],              \
        X_qd[(size_t)min((BASE_ROW)+3, m_max) * (size_t)nblk + (size_t)(B_IDX)],              \
        X_qd[(size_t)min((BASE_ROW)+4, m_max) * (size_t)nblk + (size_t)(B_IDX)],              \
        X_qd[(size_t)min((BASE_ROW)+5, m_max) * (size_t)nblk + (size_t)(B_IDX)],              \
        X_qd[(size_t)min((BASE_ROW)+6, m_max) * (size_t)nblk + (size_t)(B_IDX)],              \
        X_qd[(size_t)min((BASE_ROW)+7, m_max) * (size_t)nblk + (size_t)(B_IDX)]);             \
    (ACC) = fma(_d * (DW), convert_float8(ISUM), (ACC));                                      \
  } while (0)

#define ZE_MXFP4_KS_REDUCE_8(ACC, OFF)                                                        \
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
        for (int _k = 0; _k < 8; ++_k) _s += s_red_f[_k * 128 + _r * 16 + lane];              \
        size_t _oi = (size_t)((OFF) + _r) * (size_t)N + (size_t)gn;                           \
        Y[_oi] = add_res ? (Y[_oi] + _s) : _s;                                                \
      }                                                                                       \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
  } while (0)

#define DEFINE_ZE_MXFP4_DPAS_KS_INT8(KNAME, M_TILES)                                          \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uchar* W_qs,                                                               \
    __global const uchar* W_sc,                                                               \
    int sc_stride,                                                                            \
    __global const char* X_qs,                                                                \
    __global const float* X_qd,                                                               \
    __global float* Y,                                                                        \
    int M, int N, int K, int add_res) {                                                       \
  int tr = (int)get_group_id(0);                                                              \
  int wg_n = tr << 4;                                                                         \
  if (wg_n >= N || M <= 0) return;                                                            \
  int tid = (int)get_local_id(0);                                                             \
  int sg = tid >> 4;                                                                          \
  int lane = tid & 15;                                                                        \
  int gn = wg_n + lane;                                                                       \
  int active = (gn < N);                                                                      \
  int m_rem = min((M_TILES) * 8, M);                                                          \
  int m_max = M - 1;                                                                          \
  int nblk = K >> 5;                                                                          \
  __global const ushort* x_u16 = (__global const ushort*)X_qs;                                \
  size_t row_u16 = (size_t)(K >> 1);                                                          \
                                                                                              \
  __local uint  s_w[8][16][33];                                                               \
  __local float s_wd[8][16][4];                                                               \
  __local float* s_red_f = (__local float*)s_w;                                               \
                                                                                              \
  float8 acc0 = (float8)(0.0f);                                                               \
  float8 acc1 = (float8)(0.0f);                                                               \
  float8 acc2 = (float8)(0.0f);                                                               \
  float8 acc3 = (float8)(0.0f);                                                               \
                                                                                              \
  int rl = lane >> 2;                                                                         \
  int cl = lane & 3;                                                                          \
  __attribute__((opencl_unroll_hint(1)))                                                      \
  for (int b0 = sg * 4; b0 < nblk; b0 += 32) {                                                \
    int b_ld = b0 + cl;                                                                       \
    int b_ok = (b_ld < nblk);                                                                 \
    _Pragma("unroll")                                                                         \
    for (int rs = 0; rs < 16; rs += 4) {                                                      \
      int r = rs + rl;                                                                        \
      int gr = wg_n + r;                                                                      \
      int c0 = cl << 3;                                                                       \
      if (gr < N && b_ok) {                                                                   \
        __global const uint4* wp =                                                            \
            (__global const uint4*)(W_qs + (size_t)gr * (size_t)nblk * 16u) + (size_t)b_ld;   \
        int8 wv = ze_mxfp4_unpack_blk32_s8(*wp);                                              \
        s_w[sg][r][c0 + 0] = (uint)wv.s0; s_w[sg][r][c0 + 1] = (uint)wv.s1;                   \
        s_w[sg][r][c0 + 2] = (uint)wv.s2; s_w[sg][r][c0 + 3] = (uint)wv.s3;                   \
        s_w[sg][r][c0 + 4] = (uint)wv.s4; s_w[sg][r][c0 + 5] = (uint)wv.s5;                   \
        s_w[sg][r][c0 + 6] = (uint)wv.s6; s_w[sg][r][c0 + 7] = (uint)wv.s7;                   \
        s_wd[sg][r][cl] = ze_e8m0_half_to_f32(                                                \
            W_sc[(size_t)gr * (size_t)sc_stride + (size_t)b_ld]);                             \
      } else {                                                                                \
        _Pragma("unroll")                                                                     \
        for (int w = 0; w < 8; ++w) s_w[sg][r][c0 + w] = 0u;                                  \
        s_wd[sg][r][cl] = 0.0f;                                                               \
      }                                                                                       \
    }                                                                                         \
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                   \
    _Pragma("unroll")                                                                         \
    for (int j = 0; j < 4; ++j) {                                                             \
      int b = b0 + j;                                                                         \
      if (b < nblk) {                                                                         \
        int c0 = j << 3;                                                                      \
        int8 wv = as_int8((uint8)(                                                            \
            s_w[sg][lane][c0 + 0], s_w[sg][lane][c0 + 1],                                     \
            s_w[sg][lane][c0 + 2], s_w[sg][lane][c0 + 3],                                     \
            s_w[sg][lane][c0 + 4], s_w[sg][lane][c0 + 5],                                     \
            s_w[sg][lane][c0 + 6], s_w[sg][lane][c0 + 7]));                                   \
        float dw = s_wd[sg][lane][j];                                                         \
        int8 i0 = intel_sub_group_i8_i8_matrix_mad_k32(ZE_MXFP4_KS_LOAD_A_ROW8(0, b), wv, (int8)(0)); \
        ZE_MXFP4_KS_SCALE_ACC(acc0, i0, 0, b, dw);                                            \
        if ((M_TILES) >= 2 && m_rem > 8) {                                                    \
          int8 i1 = intel_sub_group_i8_i8_matrix_mad_k32(ZE_MXFP4_KS_LOAD_A_ROW8(8, b), wv, (int8)(0)); \
          ZE_MXFP4_KS_SCALE_ACC(acc1, i1, 8, b, dw);                                          \
        }                                                                                     \
        if ((M_TILES) >= 4 && m_rem > 16) {                                                   \
          int8 i2 = intel_sub_group_i8_i8_matrix_mad_k32(ZE_MXFP4_KS_LOAD_A_ROW8(16, b), wv, (int8)(0)); \
          ZE_MXFP4_KS_SCALE_ACC(acc2, i2, 16, b, dw);                                         \
        }                                                                                     \
        if ((M_TILES) >= 4 && m_rem > 24) {                                                   \
          int8 i3 = intel_sub_group_i8_i8_matrix_mad_k32(ZE_MXFP4_KS_LOAD_A_ROW8(24, b), wv, (int8)(0)); \
          ZE_MXFP4_KS_SCALE_ACC(acc3, i3, 24, b, dw);                                         \
        }                                                                                     \
      }                                                                                       \
    }                                                                                         \
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                   \
  }                                                                                           \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  ZE_MXFP4_KS_REDUCE_8(acc0, 0);                                                              \
  if ((M_TILES) >= 2 && m_rem > 8)  ZE_MXFP4_KS_REDUCE_8(acc1, 8);                            \
  if ((M_TILES) >= 4 && m_rem > 16) ZE_MXFP4_KS_REDUCE_8(acc2, 16);                           \
  if ((M_TILES) >= 4 && m_rem > 24) ZE_MXFP4_KS_REDUCE_8(acc3, 24);                           \
}

DEFINE_ZE_MXFP4_DPAS_KS_INT8(k_muse_mxfp4_wmma16_int8, 2)
DEFINE_ZE_MXFP4_DPAS_KS_INT8(k_muse_mxfp4_wmma32_int8, 4)

#undef DEFINE_ZE_MXFP4_DPAS_KS_INT8
#undef ZE_MXFP4_KS_REDUCE_8
#undef ZE_MXFP4_KS_SCALE_ACC
#undef ZE_MXFP4_KS_LOAD_A_ROW8

// ---------------------------------------------------------------------------
// 5. MXFP4 x Q8_1 DPAS.s8 k32 — Prefill 128x64 (N=128, M=64, 256 threads)
//    Grid: (ceil(N/128), ceil(M/64), 1), Local: 256 (8 N-tiles x 2 M-halves).
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_mxfp4_wmma64_int8(
    __global const uchar* W_qs,
    __global const uchar* W_sc,
    int sc_stride,
    __global const char* X_qs,
    __global const float* X_qd,
    __global float* Y,
    int M, int N, int K, int add_res) {
  int wg_n = (int)get_group_id(0) * 128;
  int m_tile = (int)get_group_id(1) * 64;
  if (wg_n >= N || m_tile >= M) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 7;
  int m_grp = sg >> 3;
  int gn = wg_n + n_grp * 16 + lane;
  int active = (gn < N);
  int m_base = m_tile + m_grp * 32;
  int m_rem = max(0, min(32, M - m_base));
  int m_tile_rem = min(64, M - m_tile);
  int nblk = K >> 5;
  __global const uint4* wq4 = active ? (__global const uint4*)(W_qs + (size_t)gn * (size_t)nblk * 16u) : 0;
  __global const uchar* wsc = active ? (W_sc + (size_t)gn * (size_t)sc_stride) : 0;
  __global const uint* x_u32 = (__global const uint*)X_qs;
  int row_u32 = K >> 2;

  __local short __attribute__((aligned(4))) sX[64][16];
  __local float sXd[64];
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f),
         acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (int b = 0; b < nblk; ++b) {
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
      int idx = tid + step * 256;
      int mr = idx >> 3;
      int col = idx & 7;
      ((__local uint*)sX[mr])[col] = (mr < m_tile_rem)
          ? x_u32[(size_t)(m_tile + mr) * (size_t)row_u32 + (b << 3) + col] : 0u;
    }
    if (tid < 64) sXd[tid] = (tid < m_tile_rem)
        ? X_qd[(size_t)(m_tile + tid) * (size_t)nblk + (size_t)b] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active && m_rem > 0) {
      int8 wv = ze_mxfp4_unpack_blk32_s8(wq4[b]);
      float d_w = ze_e8m0_half_to_f32(wsc[b]);
      int mb = m_grp * 32;
      ZE_MXFP4_DPAS_STEP(acc0, 0);
      if (m_rem > 8)  ZE_MXFP4_DPAS_STEP(acc1, 8);
      if (m_rem > 16) ZE_MXFP4_DPAS_STEP(acc2, 16);
      if (m_rem > 24) ZE_MXFP4_DPAS_STEP(acc3, 24);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (active && m_rem > 0) {
    ZE_MXFP4_DPAS_STORE8(acc0, 0);
    if (m_rem > 8)  ZE_MXFP4_DPAS_STORE8(acc1, 8);
    if (m_rem > 16) ZE_MXFP4_DPAS_STORE8(acc2, 16);
    if (m_rem > 24) ZE_MXFP4_DPAS_STORE8(acc3, 24);
  }
}

// ---------------------------------------------------------------------------
// 6. MXFP4 x Q8_1 DPAS.s8 k32 — Prefill 64x128 (N=64, M=128, 256 threads)
//    Grid: (ceil(N/64), ceil(M/128), 1), Local: 256 (4 N-tiles x 4 M-quarters).
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_mxfp4_wmma128x64_int8(
    __global const uchar* W_qs,
    __global const uchar* W_sc,
    int sc_stride,
    __global const char* X_qs,
    __global const float* X_qd,
    __global float* Y,
    int M, int N, int K, int add_res) {
  int wg_n = (int)get_group_id(0) * 64;
  int m_tile = (int)get_group_id(1) * 128;
  if (wg_n >= N || m_tile >= M) return;
  int tid = (int)get_local_id(0);
  int sg = tid >> 4;
  int lane = tid & 15;
  int n_grp = sg & 3;
  int m_grp = sg >> 2;
  int gn = wg_n + n_grp * 16 + lane;
  int active = (gn < N);
  int m_base = m_tile + m_grp * 32;
  int m_rem = max(0, min(32, M - m_base));
  int m_tile_rem = min(128, M - m_tile);
  int nblk = K >> 5;
  __global const uint4* wq4 = active ? (__global const uint4*)(W_qs + (size_t)gn * (size_t)nblk * 16u) : 0;
  __global const uchar* wsc = active ? (W_sc + (size_t)gn * (size_t)sc_stride) : 0;
  __global const uint* x_u32 = (__global const uint*)X_qs;
  int row_u32 = K >> 2;

  __local short __attribute__((aligned(4))) sX[128][16];
  __local float sXd[128];
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f),
         acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (int b = 0; b < nblk; ++b) {
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
      int idx = tid + step * 256;
      int mr = idx >> 3;
      int col = idx & 7;
      ((__local uint*)sX[mr])[col] = (mr < m_tile_rem)
          ? x_u32[(size_t)(m_tile + mr) * (size_t)row_u32 + (b << 3) + col] : 0u;
    }
    if (tid < 128) sXd[tid] = (tid < m_tile_rem)
        ? X_qd[(size_t)(m_tile + tid) * (size_t)nblk + (size_t)b] : 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (active && m_rem > 0) {
      int8 wv = ze_mxfp4_unpack_blk32_s8(wq4[b]);
      float d_w = ze_e8m0_half_to_f32(wsc[b]);
      int mb = m_grp * 32;
      ZE_MXFP4_DPAS_STEP(acc0, 0);
      if (m_rem > 8)  ZE_MXFP4_DPAS_STEP(acc1, 8);
      if (m_rem > 16) ZE_MXFP4_DPAS_STEP(acc2, 16);
      if (m_rem > 24) ZE_MXFP4_DPAS_STEP(acc3, 24);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (active && m_rem > 0) {
    ZE_MXFP4_DPAS_STORE8(acc0, 0);
    if (m_rem > 8)  ZE_MXFP4_DPAS_STORE8(acc1, 8);
    if (m_rem > 16) ZE_MXFP4_DPAS_STORE8(acc2, 16);
    if (m_rem > 24) ZE_MXFP4_DPAS_STORE8(acc3, 24);
  }
}

#undef ZE_MXFP4_DPAS_STEP
#undef ZE_MXFP4_DPAS_STORE8

#endif // ANNUL_MUSE_MXFP4_ZE_CL
