// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Intel Xe2 Battlemage (bmg-g31 / bmg-g21) FITQ2-3.03 Kernels.
//
// Targets offline ocloc compilation (`ocloc compile -device bmg-g31 -options '-cl-std=CL3.0
// -cl-intel-greater-than-4GB-buffer-required'`) into native .zebin for Catalyst-ZE.
//
// Implements the exact locked "FTQ2" wire contract:
//   - Register-only 128-pt FWHT + LSB-first suh + symmetric int8 quant + exact
//     quantized-x SyAv bias identity (x_ds = {d, d * sum(x_q8)}).
//   - Zero-LDS SWAR trellis dequantization (t2/t2p5/t3 SyAv & t3p5 zero-bias [-21..+21]).
//   - Native Xe2 simd16 XMX DPAS.s8 (`intel_sub_group_i8_i8_matrix_mad_k32`) where each
//     lane owns 1 weight row across 2 consecutive 16x16 FITQ2 tiles (K=32, zero weight
//     SLM, zero transpose, zero store shuffle, 1 FP32 rescale per K_SUPER=128).

#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#define FITQ2_INV_SQRT_128 0.08838834764831845f
#define FITQ2_SYAV_BIAS_I8 1.64453125f  // 128.0f - 32347.0f / 256.0f

// ---------------------------------------------------------------------------
// SWAR Trellis Decode Helpers (Exact 1-to-1 Match to muse_fitq2_kernels.hpp)
// ---------------------------------------------------------------------------

inline float fitq2_sign_at(__global const uchar* suh_bits, int c) {
  uchar b = suh_bits[c >> 3];
  return ((b >> (c & 7)) & 1u) ? -1.0f : 1.0f;
}

inline uint fitq2_tile_words(int code_id) {
  return (code_id == 0) ? 16u : (code_id == 1) ? 20u : (code_id == 2) ? 24u : 28u;
}

inline uint fitq2_ring_u32(__global const uint* words, uint W, uint start_bit) {
  uint w0 = start_bit >> 5;
  uint bo = start_bit & 31u;
  if (bo == 0u) return words[w0];
  uint w1 = (w0 + 1u == W) ? 0u : (w0 + 1u);
  return (words[w0] << bo) | (words[w1] >> (32u - bo));
}

inline uint fitq2_decode_step_t3p5(__global const uint* tw, uint r, uint p) {
  uint t = (r << 2) | p;
  uint end_bit = (t + 1u) * 6u;
  uint start_bit = (end_bit >= 24u) ? (end_bit - 24u) : (end_bit + 360u);
  uint x_c = fitq2_ring_u32(tw, 12u, start_bit) >> 8u;
  uint k0 = (p == 0u) ? 0xA4B0A0D3u
          : (p == 1u) ? 0x56A38BFBu
          : (p == 2u) ? 0x67BC822Du
                      : 0xED744423u;
  uint a = x_c * k0;
  uint c = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
  uint f = (tw[12u + r] >> (p << 1u)) & 0x03030303u;
  uint u = c + (f << 2u);
  return (u + 0x6B6B6B6Bu) ^ 0x80808080u;
}

inline uint fitq2_decode_step_syav(
    __global const uint* tw, uint k_s, uint W, uint total_bits, uint r, uint p) {
  uint t = (r << 2) | p;
  uint end_bit = (t + 1u) * k_s;
  uint start_bit = (end_bit >= 32u) ? (end_bit - 32u) : (end_bit + (total_bits - 32u));
  uint st = fitq2_ring_u32(tw, W, start_bit);
  uint kt = (p == 0u) ? 0x229C08B7u
          : (p == 1u) ? 0x1721C301u
          : (p == 2u) ? 0x1CBE79B1u
                      : 0xEF93FDEDu;
  uint r1 = st * kt;
  uint u = (r1 & 0x87878787u) * 0x11u + r1;
  return u ^ 0x80808080u;
}

inline uint4 fitq2_decode_row16_t3(__global const uint* tw, uint r) {
  return (uint4)(
      fitq2_decode_step_syav(tw, 12u, 24u, 768u, r, 0u),
      fitq2_decode_step_syav(tw, 12u, 24u, 768u, r, 1u),
      fitq2_decode_step_syav(tw, 12u, 24u, 768u, r, 2u),
      fitq2_decode_step_syav(tw, 12u, 24u, 768u, r, 3u));
}

inline uint4 fitq2_decode_row16_t3p5(__global const uint* tw, uint r) {
  return (uint4)(
      fitq2_decode_step_t3p5(tw, r, 0u),
      fitq2_decode_step_t3p5(tw, r, 1u),
      fitq2_decode_step_t3p5(tw, r, 2u),
      fitq2_decode_step_t3p5(tw, r, 3u));
}

inline uint4 fitq2_decode_row16_gen(__global const uint* tw, int cid, uint r) {
  if (cid == 3) return fitq2_decode_row16_t3p5(tw, r);
  uint k_s = (cid == 0) ? 8u : (cid == 1) ? 10u : 12u;
  uint W = (cid == 0) ? 16u : (cid == 1) ? 20u : 24u;
  uint tb = 64u * k_s;
  return (uint4)(
      fitq2_decode_step_syav(tw, k_s, W, tb, r, 0u),
      fitq2_decode_step_syav(tw, k_s, W, tb, r, 1u),
      fitq2_decode_step_syav(tw, k_s, W, tb, r, 2u),
      fitq2_decode_step_syav(tw, k_s, W, tb, r, 3u));
}

// ---------------------------------------------------------------------------
// 1. Register-Only 128-pt FWHT + suh + Symmetric Int8 Quantizer (simd16)
//    Each subgroup of 16 lanes processes one 128-element K_SUPER block
//    (8 contiguous floats per lane -> 3 local butterfly stages + 4 shfl_xor).
//    Grid: gx = ceil((K_pad/128) / 8), gy = M; local = (128, 1, 1) = 8 subgroups.
// ---------------------------------------------------------------------------

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_fitq2_prep_x(
    __global const float* x_f32,
    __global const uchar* suh_bits,
    __global char* x_q8,
    __global float2* x_ds,
    int M,
    int logical_K,
    int K_pad) {
  int lid = (int)get_local_id(0);
  int sg = lid >> 4;
  int lane = lid & 15;
  int blk = (int)get_group_id(0) * 8 + sg;
  int m = (int)get_group_id(1);
  if (m >= M || (blk << 7) >= K_pad) return;

  int c0 = (blk << 7) + (lane << 3);
  __global const float* xm = x_f32 + (size_t)m * (size_t)logical_K;
  float v[8];
  if (suh_bits != 0) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int c = c0 + i;
      v[i] = (c < logical_K) ? (xm[c] * fitq2_sign_at(suh_bits, c)) : 0.0f;
    }
    // Stage 0: stride 1
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
      float a = v[i], b = v[i + 1];
      v[i] = a + b;
      v[i + 1] = a - b;
    }
    // Stage 1: stride 2
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
      float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
      v[i] = a0 + b0;
      v[i + 1] = a1 + b1;
      v[i + 2] = a0 - b0;
      v[i + 3] = a1 - b1;
    }
    // Stage 2: stride 4
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float a = v[i], b = v[i + 4];
      v[i] = a + b;
      v[i + 4] = a - b;
    }
    // Stages 3..6: strides 8, 16, 32, 64 across 16 subgroup lanes
    #pragma unroll
    for (uint mask = 1u; mask <= 8u; mask <<= 1) {
      int hi = (lane & (int)mask) != 0;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        float other = intel_sub_group_shuffle_xor(v[i], mask);
        v[i] = hi ? (other - v[i]) : (v[i] + other);
      }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= FITQ2_INV_SQRT_128;
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int c = c0 + i;
      v[i] = (c < logical_K) ? xm[c] : 0.0f;
    }
  }

  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmax(amax, fabs(v[i]));
  amax = sub_group_reduce_max(amax);

  float d = amax * (1.0f / 127.0f);
  float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int q[8];
  int qsum = 0;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int qi = clamp((int)rint(v[i] * inv_d), -127, 127);
    q[i] = qi;
    qsum += qi;
  }
  qsum = sub_group_reduce_add(qsum);

  int n_ksup = K_pad >> 7;
  if (lane == 0) {
    x_ds[(size_t)m * (size_t)n_ksup + (size_t)blk] = (float2)(d, d * (float)qsum);
  }
  uint pk0 = ((uint)q[0] & 0xFFu) | (((uint)q[1] & 0xFFu) << 8u) |
             (((uint)q[2] & 0xFFu) << 16u) | (((uint)q[3] & 0xFFu) << 24u);
  uint pk1 = ((uint)q[4] & 0xFFu) | (((uint)q[5] & 0xFFu) << 8u) |
             (((uint)q[6] & 0xFFu) << 16u) | (((uint)q[7] & 0xFFu) << 24u);
  __global uint2* dst = (__global uint2*)(x_q8 + (size_t)m * (size_t)K_pad + (size_t)c0);
  *dst = (uint2)(pk0, pk1);
}

// ---------------------------------------------------------------------------
// 2. M=1 GEMV Using Native Xe2 XMX DPAS.8x1 (simd16, 8 subgroups = 128 thr)
//    Grid: gx = ceil((N/16) / 2), gy = 1; local = (128, 1, 1).
//    Each WG computes 2 output tiles (32 rows), K split across 8 subgroups.
// ---------------------------------------------------------------------------

#define DEFINE_FITQ2_GEMV_M1(KNAME, FIXED_CID)                                                \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles,                                                               \
    __global const float* s_eff,                                                              \
    __global const char* x_q8,                                                                \
    __global const float2* x_ds,                                                              \
    __global float* y_out,                                                                    \
    int N,                                                                                    \
    int K_pad,                                                                                \
    int dst_col_off,                                                                          \
    int code_id,                                                                              \
    int add_mode) {                                                                           \
  int wg_x = (int)get_group_id(0);                                                            \
  int tiles_r = (N + 15) >> 4;                                                                \
  int tr0 = wg_x << 1;                                                                        \
  if (tr0 >= tiles_r) return;                                                                 \
  int tr1 = tr0 + 1;                                                                          \
  int has_t1 = (tr1 < tiles_r);                                                               \
  int lid = (int)get_local_id(0);                                                             \
  int sg = lid >> 4;                                                                          \
  int lane = lid & 15;                                                                        \
  int cid = (FIXED_CID >= 0) ? FIXED_CID : code_id;                                           \
  uint tw_u32 = (FIXED_CID == 2) ? 24u : (FIXED_CID == 3) ? 28u : fitq2_tile_words(cid);      \
  float bias = (FIXED_CID == 3) ? 0.0f : (cid == 3 ? 0.0f : FITQ2_SYAV_BIAS_I8);              \
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;                                  \
  __global const uint* rt0 = tiles + (size_t)tr0 * row_stride;                                \
  __global const uint* rt1 = has_t1 ? (tiles + (size_t)tr1 * row_stride) : 0;                 \
  __global const short* x_i16 = (__global const short*)x_q8;                                  \
  int n_ksup = K_pad >> 7;                                                                    \
  float acc0 = 0.0f;                                                                          \
  float acc1 = 0.0f;                                                                          \
  for (int ks = sg; ks < n_ksup; ks += 8) {                                                   \
    float2 ds = x_ds[ks];                                                                     \
    __global const uint* tb0 = rt0 + (size_t)(ks * 8) * (size_t)tw_u32;                       \
    __global const uint* tb1 = has_t1 ? (rt1 + (size_t)(ks * 8) * (size_t)tw_u32) : 0;        \
    int isum0 = 0;                                                                            \
    int isum1 = 0;                                                                            \
    __attribute__((opencl_unroll_hint(1)))                                                    \
    for (int c = 0; c < 4; ++c) {                                                             \
      short ax = x_i16[(ks << 6) + (c << 4) + lane];                                          \
      __global const uint* t0a = tb0 + (size_t)(2 * c) * (size_t)tw_u32;                      \
      __global const uint* t0b = t0a + (size_t)tw_u32;                                        \
      uint4 lo0 = (FIXED_CID == 2) ? fitq2_decode_row16_t3(t0a, (uint)lane)                   \
                : (FIXED_CID == 3) ? fitq2_decode_row16_t3p5(t0a, (uint)lane)                 \
                                   : fitq2_decode_row16_gen(t0a, cid, (uint)lane);            \
      uint4 hi0 = (FIXED_CID == 2) ? fitq2_decode_row16_t3(t0b, (uint)lane)                   \
                : (FIXED_CID == 3) ? fitq2_decode_row16_t3p5(t0b, (uint)lane)                 \
                                   : fitq2_decode_row16_gen(t0b, cid, (uint)lane);            \
      int8 b0 = as_int8((uint8)(lo0, hi0));                                                   \
      isum0 = intel_sub_group_i8_i8_matrix_mad_k32(ax, b0, isum0);                            \
      if (has_t1) {                                                                           \
        __global const uint* t1a = tb1 + (size_t)(2 * c) * (size_t)tw_u32;                    \
        __global const uint* t1b = t1a + (size_t)tw_u32;                                      \
        uint4 lo1 = (FIXED_CID == 2) ? fitq2_decode_row16_t3(t1a, (uint)lane)                 \
                  : (FIXED_CID == 3) ? fitq2_decode_row16_t3p5(t1a, (uint)lane)               \
                                     : fitq2_decode_row16_gen(t1a, cid, (uint)lane);          \
        uint4 hi1 = (FIXED_CID == 2) ? fitq2_decode_row16_t3(t1b, (uint)lane)                 \
                  : (FIXED_CID == 3) ? fitq2_decode_row16_t3p5(t1b, (uint)lane)               \
                                     : fitq2_decode_row16_gen(t1b, cid, (uint)lane);          \
        int8 b1 = as_int8((uint8)(lo1, hi1));                                                 \
        isum1 = intel_sub_group_i8_i8_matrix_mad_k32(ax, b1, isum1);                          \
      }                                                                                       \
    }                                                                                         \
    acc0 = fma(ds.x, (float)isum0, acc0);                                                     \
    if (has_t1) acc1 = fma(ds.x, (float)isum1, acc1);                                         \
    if (bias != 0.0f) {                                                                       \
      acc0 = fma(bias, ds.y, acc0);                                                           \
      if (has_t1) acc1 = fma(bias, ds.y, acc1);                                               \
    }                                                                                         \
  }                                                                                           \
  __local float s_red[2][8][16];                                                              \
  s_red[0][sg][lane] = acc0;                                                                  \
  s_red[1][sg][lane] = acc1;                                                                  \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  if (sg == 0) {                                                                              \
    float sum0 = 0.0f;                                                                        \
    __attribute__((opencl_unroll_hint))                                                       \
    for (int s = 0; s < 8; ++s) sum0 += s_red[0][s][lane];                                    \
    int n0 = (tr0 << 4) + lane;                                                               \
    if (n0 < N) {                                                                             \
      float v0 = sum0 * s_eff[n0];                                                            \
      if (add_mode) y_out[dst_col_off + n0] += v0;                                            \
      else y_out[dst_col_off + n0] = v0;                                                      \
    }                                                                                         \
  } else if (sg == 1 && has_t1) {                                                             \
    float sum1 = 0.0f;                                                                        \
    __attribute__((opencl_unroll_hint))                                                       \
    for (int s = 0; s < 8; ++s) sum1 += s_red[1][s][lane];                                    \
    int n1 = (tr1 << 4) + lane;                                                               \
    if (n1 < N) {                                                                             \
      float v1 = sum1 * s_eff[n1];                                                            \
      if (add_mode) y_out[dst_col_off + n1] += v1;                                            \
      else y_out[dst_col_off + n1] = v1;                                                      \
    }                                                                                         \
  }                                                                                           \
}

DEFINE_FITQ2_GEMV_M1(k_muse_fitq2_t3_gemv_m1, 2)
DEFINE_FITQ2_GEMV_M1(k_muse_fitq2_t3p5_gemv_m1, 3)
DEFINE_FITQ2_GEMV_M1(k_muse_fitq2_gemv_m1, -1)

// ---------------------------------------------------------------------------
// 3. Multi-Token XMX DPAS.8x8 GEMM (M_TILES=2 -> M=16, M_TILES=4 -> M=32)
//    4 subgroups = 64 threads per WG -> 64 output cols (N) per WG.
//    Each subgroup decodes int8 b ONCE per K=32 chunk and fires M_TILES XMX
//    dpas.8x8 instructions reusing b directly in GRFs (zero weight SLM!).
// ---------------------------------------------------------------------------

#define DEFINE_FITQ2_DPAS(KNAME, FIXED_CID, M_TILES)                                          \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles,                                                               \
    __global const float* s_eff,                                                              \
    __global const char* x_q8,                                                                \
    __global const float2* x_ds,                                                              \
    __global float* y_out,                                                                    \
    int M,                                                                                    \
    int N,                                                                                    \
    int K_pad,                                                                                \
    int dst_col_off,                                                                          \
    int dst_stride,                                                                           \
    int code_id,                                                                              \
    int add_mode) {                                                                           \
  const int kMRows = (M_TILES) * 8;                                                           \
  int wg_x = (int)get_group_id(0);                                                            \
  int m_base = (int)get_group_id(1) * kMRows;                                                 \
  int tiles_r = (N + 15) >> 4;                                                                \
  int lid = (int)get_local_id(0);                                                             \
  int sg = lid >> 4;                                                                          \
  int lane = lid & 15;                                                                        \
  int tr = (wg_x << 2) + sg;                                                                  \
  int valid_n = (tr < tiles_r);                                                               \
  if (m_base >= M) return;                                                                    \
  int m_rem = min(kMRows, M - m_base);                                                        \
  int cid = (FIXED_CID >= 0) ? FIXED_CID : code_id;                                           \
  uint tw_u32 = (FIXED_CID == 2) ? 24u : (FIXED_CID == 3) ? 28u : fitq2_tile_words(cid);      \
  float bias = (FIXED_CID == 3) ? 0.0f : (cid == 3 ? 0.0f : FITQ2_SYAV_BIAS_I8);              \
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;                                  \
  __global const uint* rt = valid_n ? (tiles + (size_t)tr * row_stride) : 0;                  \
  __global const uint* x_u32 = (__global const uint*)x_q8;                                    \
  int n_ksup = K_pad >> 7;                                                                    \
                                                                                              \
  __local short __attribute__((aligned(4))) s_xq[(M_TILES) * 8][64];                          \
  __local float2 s_xds[(M_TILES) * 8];                                                        \
                                                                                              \
  float8 acc0 = (float8)(0.0f);                                                               \
  float8 acc1 = (float8)(0.0f);                                                               \
  float8 acc2 = (float8)(0.0f);                                                               \
  float8 acc3 = (float8)(0.0f);                                                               \
                                                                                              \
  for (int ks = 0; ks < n_ksup; ++ks) {                                                       \
    /* Stage M_ROWS x 128 int8 (= 32 uint32/row) into SLM cooperatively across 64 thr */      \
    int row_stride_u32 = K_pad >> 2;                                                          \
    int ks_u32 = ks << 5;                                                                     \
    for (int idx = lid; idx < kMRows * 32; idx += 64) {                                       \
      int mr = idx >> 5;                                                                      \
      int u_col = idx & 31;                                                                   \
      uint v = (mr < m_rem)                                                                   \
                   ? x_u32[(size_t)(m_base + mr) * (size_t)row_stride_u32 + ks_u32 + u_col]   \
                   : 0u;                                                                      \
      ((__local uint*)s_xq[mr])[u_col] = v;                                                   \
    }                                                                                         \
    if (lid < kMRows) {                                                                       \
      s_xds[lid] = (lid < m_rem)                                                              \
                       ? x_ds[(size_t)(m_base + lid) * (size_t)n_ksup + (size_t)ks]           \
                       : (float2)(0.0f, 0.0f);                                                \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
                                                                                              \
    if (valid_n) {                                                                            \
      __global const uint* tb = rt + (size_t)(ks * 8) * (size_t)tw_u32;                       \
      int8 isum0 = (int8)(0);                                                                 \
      int8 isum1 = (int8)(0);                                                                 \
      int8 isum2 = (int8)(0);                                                                 \
      int8 isum3 = (int8)(0);                                                                 \
      __attribute__((opencl_unroll_hint(1)))                                                  \
      for (int c = 0; c < 4; ++c) {                                                           \
        __global const uint* ta = tb + (size_t)(2 * c) * (size_t)tw_u32;                      \
        __global const uint* tbb = ta + (size_t)tw_u32;                                       \
        uint4 lo = (FIXED_CID == 2) ? fitq2_decode_row16_t3(ta, (uint)lane)                   \
                 : (FIXED_CID == 3) ? fitq2_decode_row16_t3p5(ta, (uint)lane)                 \
                                    : fitq2_decode_row16_gen(ta, cid, (uint)lane);            \
        uint4 hi = (FIXED_CID == 2) ? fitq2_decode_row16_t3(tbb, (uint)lane)                  \
                 : (FIXED_CID == 3) ? fitq2_decode_row16_t3p5(tbb, (uint)lane)                \
                                    : fitq2_decode_row16_gen(tbb, cid, (uint)lane);           \
        int8 b = as_int8((uint8)(lo, hi));                                                    \
        int k_off = (c << 4) + lane;                                                          \
        short8 a0 = (short8)(s_xq[0][k_off], s_xq[1][k_off], s_xq[2][k_off], s_xq[3][k_off],  \
                             s_xq[4][k_off], s_xq[5][k_off], s_xq[6][k_off], s_xq[7][k_off]); \
        isum0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b, isum0);                           \
        if ((M_TILES) >= 2 && m_rem > 8) {                                                    \
          short8 a1 = (short8)(s_xq[8][k_off],  s_xq[9][k_off],  s_xq[10][k_off], s_xq[11][k_off], \
                               s_xq[12][k_off], s_xq[13][k_off], s_xq[14][k_off], s_xq[15][k_off]);\
          isum1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b, isum1);                         \
        }                                                                                     \
        if ((M_TILES) >= 4 && m_rem > 16) {                                                   \
          short8 a2 = (short8)(s_xq[16][k_off], s_xq[17][k_off], s_xq[18][k_off], s_xq[19][k_off], \
                               s_xq[20][k_off], s_xq[21][k_off], s_xq[22][k_off], s_xq[23][k_off]);\
          isum2 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b, isum2);                         \
        }                                                                                     \
        if ((M_TILES) >= 4 && m_rem > 24) {                                                   \
          short8 a3 = (short8)(s_xq[24][k_off], s_xq[25][k_off], s_xq[26][k_off], s_xq[27][k_off], \
                               s_xq[28][k_off], s_xq[29][k_off], s_xq[30][k_off], s_xq[31][k_off]);\
          isum3 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b, isum3);                         \
        }                                                                                     \
      }                                                                                       \
      float8 d0 = (float8)(s_xds[0].x, s_xds[1].x, s_xds[2].x, s_xds[3].x,                    \
                           s_xds[4].x, s_xds[5].x, s_xds[6].x, s_xds[7].x);                   \
      acc0 = fma(d0, convert_float8(isum0), acc0);                                            \
      if (bias != 0.0f) {                                                                     \
        float8 y0 = (float8)(s_xds[0].y, s_xds[1].y, s_xds[2].y, s_xds[3].y,                  \
                             s_xds[4].y, s_xds[5].y, s_xds[6].y, s_xds[7].y);                 \
        acc0 = fma((float8)(bias), y0, acc0);                                                 \
      }                                                                                       \
      if ((M_TILES) >= 2 && m_rem > 8) {                                                      \
        float8 d1 = (float8)(s_xds[8].x,  s_xds[9].x,  s_xds[10].x, s_xds[11].x,              \
                             s_xds[12].x, s_xds[13].x, s_xds[14].x, s_xds[15].x);             \
        acc1 = fma(d1, convert_float8(isum1), acc1);                                          \
        if (bias != 0.0f) {                                                                   \
          float8 y1 = (float8)(s_xds[8].y,  s_xds[9].y,  s_xds[10].y, s_xds[11].y,            \
                               s_xds[12].y, s_xds[13].y, s_xds[14].y, s_xds[15].y);           \
          acc1 = fma((float8)(bias), y1, acc1);                                               \
        }                                                                                     \
      }                                                                                       \
      if ((M_TILES) >= 4 && m_rem > 16) {                                                     \
        float8 d2 = (float8)(s_xds[16].x, s_xds[17].x, s_xds[18].x, s_xds[19].x,              \
                             s_xds[20].x, s_xds[21].x, s_xds[22].x, s_xds[23].x);             \
        acc2 = fma(d2, convert_float8(isum2), acc2);                                          \
        if (bias != 0.0f) {                                                                   \
          float8 y2 = (float8)(s_xds[16].y, s_xds[17].y, s_xds[18].y, s_xds[19].y,            \
                               s_xds[20].y, s_xds[21].y, s_xds[22].y, s_xds[23].y);           \
          acc2 = fma((float8)(bias), y2, acc2);                                               \
        }                                                                                     \
      }                                                                                       \
      if ((M_TILES) >= 4 && m_rem > 24) {                                                     \
        float8 d3 = (float8)(s_xds[24].x, s_xds[25].x, s_xds[26].x, s_xds[27].x,              \
                             s_xds[28].x, s_xds[29].x, s_xds[30].x, s_xds[31].x);             \
        acc3 = fma(d3, convert_float8(isum3), acc3);                                          \
        if (bias != 0.0f) {                                                                   \
          float8 y3 = (float8)(s_xds[24].y, s_xds[25].y, s_xds[26].y, s_xds[27].y,            \
                               s_xds[28].y, s_xds[29].y, s_xds[30].y, s_xds[31].y);           \
          acc3 = fma((float8)(bias), y3, acc3);                                               \
        }                                                                                     \
      }                                                                                       \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
  }                                                                                           \
                                                                                              \
  if (valid_n) {                                                                              \
    int out_n = (tr << 4) + lane;                                                             \
    if (out_n < N) {                                                                          \
      float sc = s_eff[out_n];                                                                \
      float a0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7}; \
      for (int i = 0; i < 8 && i < m_rem; ++i) {                                              \
        size_t idx = (size_t)(m_base + i) * (size_t)dst_stride + (size_t)(dst_col_off + out_n); \
        float v = a0[i] * sc;                                                                 \
        if (add_mode) y_out[idx] += v; else y_out[idx] = v;                                   \
      }                                                                                       \
      if ((M_TILES) >= 2 && m_rem > 8) {                                                      \
        float a1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7}; \
        for (int i = 0; i < 8 && (8 + i) < m_rem; ++i) {                                      \
          size_t idx = (size_t)(m_base + 8 + i) * (size_t)dst_stride + (size_t)(dst_col_off + out_n); \
          float v = a1[i] * sc;                                                               \
          if (add_mode) y_out[idx] += v; else y_out[idx] = v;                                 \
        }                                                                                     \
      }                                                                                       \
      if ((M_TILES) >= 4 && m_rem > 16) {                                                     \
        float a2[8] = {acc2.s0, acc2.s1, acc2.s2, acc2.s3, acc2.s4, acc2.s5, acc2.s6, acc2.s7}; \
        for (int i = 0; i < 8 && (16 + i) < m_rem; ++i) {                                     \
          size_t idx = (size_t)(m_base + 16 + i) * (size_t)dst_stride + (size_t)(dst_col_off + out_n); \
          float v = a2[i] * sc;                                                               \
          if (add_mode) y_out[idx] += v; else y_out[idx] = v;                                 \
        }                                                                                     \
      }                                                                                       \
      if ((M_TILES) >= 4 && m_rem > 24) {                                                     \
        float a3[8] = {acc3.s0, acc3.s1, acc3.s2, acc3.s3, acc3.s4, acc3.s5, acc3.s6, acc3.s7}; \
        for (int i = 0; i < 8 && (24 + i) < m_rem; ++i) {                                     \
          size_t idx = (size_t)(m_base + 24 + i) * (size_t)dst_stride + (size_t)(dst_col_off + out_n); \
          float v = a3[i] * sc;                                                               \
          if (add_mode) y_out[idx] += v; else y_out[idx] = v;                                 \
        }                                                                                     \
      }                                                                                       \
    }                                                                                         \
  }                                                                                           \
}

DEFINE_FITQ2_DPAS(k_muse_fitq2_t3_dpas16, 2, 2)
DEFINE_FITQ2_DPAS(k_muse_fitq2_t3p5_dpas16, 3, 2)
DEFINE_FITQ2_DPAS(k_muse_fitq2_dpas16, -1, 2)

DEFINE_FITQ2_DPAS(k_muse_fitq2_t3_dpas32, 2, 4)
DEFINE_FITQ2_DPAS(k_muse_fitq2_t3p5_dpas32, 3, 4)
DEFINE_FITQ2_DPAS(k_muse_fitq2_dpas32, -1, 4)

// ---------------------------------------------------------------------------
// 4. Fused SwiGLU + FITQ2 had128 prep_x (optionally emits unrotated sw_f32 for LoRA)
//    Grid: gx = ceil((H_pad/128) / 8), gy = M; local = (128, 1, 1) = 8 subgroups.
// ---------------------------------------------------------------------------
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_fitq2_swiglu_prep_x(
    __global const float* gu_f32,
    __global const uchar* suh_bits,
    __global float* sw_f32,
    __global char* x_q8,
    __global float2* x_ds,
    int M,
    int H,
    int H_pad) {
  int lid = (int)get_local_id(0);
  int sg = lid >> 4;
  int lane = lid & 15;
  int blk = (int)get_group_id(0) * 8 + sg;
  int m = (int)get_group_id(1);
  if (m >= M || (blk << 7) >= H_pad) return;

  int c0 = (blk << 7) + (lane << 3);
  __global const float* row = gu_f32 + (size_t)m * (size_t)(2 * H);
  __global const float* gate = row;
  __global const float* up = row + H;
  __global float* sw_row = sw_f32 ? (sw_f32 + (size_t)m * (size_t)H) : 0;

  float v[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int c = c0 + i;
    float val = 0.0f;
    if (c < H) {
      float g = gate[c];
      val = (g / (1.0f + exp(-g))) * up[c];
      if (sw_row) sw_row[c] = val;
    }
    v[i] = (suh_bits && c < H) ? (val * fitq2_sign_at(suh_bits, c)) : val;
  }
  if (suh_bits) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
      float a = v[i], b = v[i + 1];
      v[i] = a + b;
      v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
      float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
      v[i] = a0 + b0; v[i + 1] = a1 + b1;
      v[i + 2] = a0 - b0; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float a = v[i], b = v[i + 4];
      v[i] = a + b;
      v[i + 4] = a - b;
    }
    #pragma unroll
    for (uint mask = 1u; mask <= 8u; mask <<= 1) {
      int hi = (lane & (int)mask) != 0;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        float other = intel_sub_group_shuffle_xor(v[i], mask);
        v[i] = hi ? (other - v[i]) : (v[i] + other);
      }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= FITQ2_INV_SQRT_128;
  }

  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmax(amax, fabs(v[i]));
  amax = sub_group_reduce_max(amax);

  float d = amax * (1.0f / 127.0f);
  float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int q[8];
  int qsum = 0;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int qi = clamp((int)rint(v[i] * inv_d), -127, 127);
    q[i] = qi;
    qsum += qi;
  }
  qsum = sub_group_reduce_add(qsum);

  int n_ksup = H_pad >> 7;
  if (lane == 0) {
    x_ds[(size_t)m * (size_t)n_ksup + (size_t)blk] = (float2)(d, d * (float)qsum);
  }
  uint pk0 = ((uint)q[0] & 0xFFu) | (((uint)q[1] & 0xFFu) << 8u) |
             (((uint)q[2] & 0xFFu) << 16u) | (((uint)q[3] & 0xFFu) << 24u);
  uint pk1 = ((uint)q[4] & 0xFFu) | (((uint)q[5] & 0xFFu) << 8u) |
             (((uint)q[6] & 0xFFu) << 16u) | (((uint)q[7] & 0xFFu) << 24u);
  __global uint2* dst = (__global uint2*)(x_q8 + (size_t)m * (size_t)H_pad + (size_t)c0);
  *dst = (uint2)(pk0, pk1);
}

// ---------------------------------------------------------------------------
// 5. Fused Pair GEMV M=1 & Zero-SLM K-Split XMX DPAS (16/32, Single & Pair)
//    Specialized t3/t3p5 loops hoisted OUTSIDE K-loop + zero K-loop barriers!
// ---------------------------------------------------------------------------

#define FITQ2_GEMV_M1_BODY(DEC_FN, HAS_BIAS)                                                  \
  for (int ks = sg; ks < n_ksup; ks += 8) {                                                   \
    float2 ds = x_ds[ks];                                                                     \
    __global const uint* tb0 = rt0 + (size_t)(ks * 8) * (size_t)tw_u32;                       \
    __global const uint* tb1 = has_t1 ? (rt1 + (size_t)(ks * 8) * (size_t)tw_u32) : 0;        \
    int isum0 = 0, isum1 = 0;                                                                 \
    __attribute__((opencl_unroll_hint(1)))                                                    \
    for (int c = 0; c < 4; ++c) {                                                             \
      short ax = x_i16[(ks << 6) + (c << 4) + lane];                                          \
      __global const uint* t0a = tb0 + (size_t)(2 * c) * (size_t)tw_u32;                      \
      int8 b0 = as_int8((uint8)(DEC_FN(t0a, (uint)lane),                                      \
                                DEC_FN(t0a + (size_t)tw_u32, (uint)lane)));                   \
      isum0 = intel_sub_group_i8_i8_matrix_mad_k32(ax, b0, isum0);                            \
      if (has_t1) {                                                                           \
        __global const uint* t1a = tb1 + (size_t)(2 * c) * (size_t)tw_u32;                    \
        int8 b1 = as_int8((uint8)(DEC_FN(t1a, (uint)lane),                                    \
                                  DEC_FN(t1a + (size_t)tw_u32, (uint)lane)));                 \
        isum1 = intel_sub_group_i8_i8_matrix_mad_k32(ax, b1, isum1);                          \
      }                                                                                       \
    }                                                                                         \
    acc0 = fma(ds.x, (float)isum0, acc0);                                                     \
    if (has_t1) acc1 = fma(ds.x, (float)isum1, acc1);                                         \
    if (HAS_BIAS) {                                                                           \
      acc0 = fma(FITQ2_SYAV_BIAS_I8, ds.y, acc0);                                             \
      if (has_t1) acc1 = fma(FITQ2_SYAV_BIAS_I8, ds.y, acc1);                                 \
    }                                                                                         \
  }

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_fitq2_gemv_m1_pair(
    __global const uint* tiles0, __global const float* s_eff0,
    __global const uint* tiles1, __global const float* s_eff1,
    __global const char* x_q8, __global const float2* x_ds,
    __global float* y_out,
    int N0, int N1, int K_pad,
    int dst_col_off0, int dst_col_off1,
    int code_id0, int code_id1) {
  int wg_x = (int)get_group_id(0);
  int tr_tot0 = (N0 + 15) >> 4;
  int tr_tot1 = (N1 + 15) >> 4;
  int n_wg0 = (tr_tot0 + 1) >> 1;
  int is_m0 = (wg_x < n_wg0);
  int lwg = is_m0 ? wg_x : (wg_x - n_wg0);
  int tiles_r = is_m0 ? tr_tot0 : tr_tot1;
  int tr0 = lwg << 1;
  if (tr0 >= tiles_r) return;
  int tr1 = tr0 + 1;
  int has_t1 = (tr1 < tiles_r);
  int N = is_m0 ? N0 : N1;
  int dst_off = is_m0 ? dst_col_off0 : dst_col_off1;
  int cid = is_m0 ? code_id0 : code_id1;
  __global const uint* tiles = is_m0 ? tiles0 : tiles1;
  __global const float* s_eff = is_m0 ? s_eff0 : s_eff1;

  int lid = (int)get_local_id(0);
  int sg = lid >> 4;
  int lane = lid & 15;
  uint tw_u32 = (cid == 2) ? 24u : ((cid == 3) ? 28u : fitq2_tile_words(cid));
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;
  __global const uint* rt0 = tiles + (size_t)tr0 * row_stride;
  __global const uint* rt1 = has_t1 ? (tiles + (size_t)tr1 * row_stride) : 0;
  __global const short* x_i16 = (__global const short*)x_q8;
  int n_ksup = K_pad >> 7;
  float acc0 = 0.0f, acc1 = 0.0f;
  if (cid == 2) {
    FITQ2_GEMV_M1_BODY(fitq2_decode_row16_t3, 1)
  } else if (cid == 3) {
    FITQ2_GEMV_M1_BODY(fitq2_decode_row16_t3p5, 0)
  } else {
    float bias = (cid == 3) ? 0.0f : FITQ2_SYAV_BIAS_I8;
    for (int ks = sg; ks < n_ksup; ks += 8) {
      float2 ds = x_ds[ks];
      __global const uint* tb0 = rt0 + (size_t)(ks * 8) * (size_t)tw_u32;
      __global const uint* tb1 = has_t1 ? (rt1 + (size_t)(ks * 8) * (size_t)tw_u32) : 0;
      int isum0 = 0, isum1 = 0;
      __attribute__((opencl_unroll_hint(1)))
      for (int c = 0; c < 4; ++c) {
        short ax = x_i16[(ks << 6) + (c << 4) + lane];
        __global const uint* t0a = tb0 + (size_t)(2 * c) * (size_t)tw_u32;
        int8 b0 = as_int8((uint8)(fitq2_decode_row16_gen(t0a, cid, (uint)lane),
                                  fitq2_decode_row16_gen(t0a + (size_t)tw_u32, cid, (uint)lane)));
        isum0 = intel_sub_group_i8_i8_matrix_mad_k32(ax, b0, isum0);
        if (has_t1) {
          __global const uint* t1a = tb1 + (size_t)(2 * c) * (size_t)tw_u32;
          int8 b1 = as_int8((uint8)(fitq2_decode_row16_gen(t1a, cid, (uint)lane),
                                    fitq2_decode_row16_gen(t1a + (size_t)tw_u32, cid, (uint)lane)));
          isum1 = intel_sub_group_i8_i8_matrix_mad_k32(ax, b1, isum1);
        }
      }
      acc0 = fma(ds.x, (float)isum0, acc0);
      if (has_t1) acc1 = fma(ds.x, (float)isum1, acc1);
      if (bias != 0.0f) {
        acc0 = fma(bias, ds.y, acc0);
        if (has_t1) acc1 = fma(bias, ds.y, acc1);
      }
    }
  }
  __local float s_red[2][8][16];
  s_red[0][sg][lane] = acc0;
  s_red[1][sg][lane] = acc1;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0) {
    float sum0 = 0.0f;
    for (int s = 0; s < 8; ++s) sum0 += s_red[0][s][lane];
    int n0 = (tr0 << 4) + lane;
    if (n0 < N) y_out[dst_off + n0] = sum0 * s_eff[n0];
  } else if (sg == 1 && has_t1) {
    float sum1 = 0.0f;
    for (int s = 0; s < 8; ++s) sum1 += s_red[1][s][lane];
    int n1 = (tr1 << 4) + lane;
    if (n1 < N) y_out[dst_off + n1] = sum1 * s_eff[n1];
  }
}

// Zero-SLM K-Split XMX DPAS.8x8 body (NO barriers inside K-loop! Full L2/L1 x_q8 reuse!).
// Each WG owns 1 output tile (16 rows) and splits K across K_SPLITS simd16 subgroups.
#define FITQ2_ROW(IDX) (min(m_base + (IDX), m_max))

#define FITQ2_DPAS_KS_LOAD_A(B, KOFF) \
  (short8)(x_i16[(size_t)FITQ2_ROW((B)+0) * row_i16 + (KOFF)], x_i16[(size_t)FITQ2_ROW((B)+1) * row_i16 + (KOFF)], \
           x_i16[(size_t)FITQ2_ROW((B)+2) * row_i16 + (KOFF)], x_i16[(size_t)FITQ2_ROW((B)+3) * row_i16 + (KOFF)], \
           x_i16[(size_t)FITQ2_ROW((B)+4) * row_i16 + (KOFF)], x_i16[(size_t)FITQ2_ROW((B)+5) * row_i16 + (KOFF)], \
           x_i16[(size_t)FITQ2_ROW((B)+6) * row_i16 + (KOFF)], x_i16[(size_t)FITQ2_ROW((B)+7) * row_i16 + (KOFF)])

#define FITQ2_DPAS_KS_SCALE_ACC(ACC, ISUM, B, HAS_BIAS)                                       \
  do {                                                                                        \
    float2 q0 = x_ds[(size_t)FITQ2_ROW((B)+0) * n_ksup + ks];                                 \
    float2 q1 = x_ds[(size_t)FITQ2_ROW((B)+1) * n_ksup + ks];                                 \
    float2 q2 = x_ds[(size_t)FITQ2_ROW((B)+2) * n_ksup + ks];                                 \
    float2 q3 = x_ds[(size_t)FITQ2_ROW((B)+3) * n_ksup + ks];                                 \
    float2 q4 = x_ds[(size_t)FITQ2_ROW((B)+4) * n_ksup + ks];                                 \
    float2 q5 = x_ds[(size_t)FITQ2_ROW((B)+5) * n_ksup + ks];                                 \
    float2 q6 = x_ds[(size_t)FITQ2_ROW((B)+6) * n_ksup + ks];                                 \
    float2 q7 = x_ds[(size_t)FITQ2_ROW((B)+7) * n_ksup + ks];                                 \
    float8 dv = (float8)(q0.x, q1.x, q2.x, q3.x, q4.x, q5.x, q6.x, q7.x);                     \
    (ACC) = fma(dv, convert_float8(ISUM), (ACC));                                             \
    if (HAS_BIAS) {                                                                           \
      float8 yv = (float8)(q0.y, q1.y, q2.y, q3.y, q4.y, q5.y, q6.y, q7.y);                   \
      (ACC) = fma((float8)(FITQ2_SYAV_BIAS_I8), yv, (ACC));                                   \
    }                                                                                         \
  } while (0)

#define FITQ2_DPAS_KS_LOOP(M_TILES, K_SPLITS, DEC_EXPR, HAS_BIAS)                             \
  for (int ks = sg; ks < n_ksup; ks += (K_SPLITS)) {                                          \
    __global const uint* tb = rt + (size_t)(ks * 8) * (size_t)tw_u32;                         \
    int8 isum0 = (int8)(0), isum1 = (int8)(0), isum2 = (int8)(0), isum3 = (int8)(0);          \
    int k_base = (ks << 6) + lane;                                                            \
    __attribute__((opencl_unroll_hint(1)))                                                    \
    for (int c = 0; c < 4; ++c) {                                                             \
      __global const uint* ta = tb + (size_t)(2 * c) * (size_t)tw_u32;                        \
      __global const uint* tbb = ta + (size_t)tw_u32;                                         \
      uint4 lo = DEC_EXPR(ta);                                                                \
      uint4 hi = DEC_EXPR(tbb);                                                               \
      int8 b = as_int8((uint8)(lo, hi));                                                      \
      int k_off = k_base + (c << 4);                                                          \
      short8 a0 = FITQ2_DPAS_KS_LOAD_A(0, k_off);                                             \
      isum0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b, isum0);                             \
      if ((M_TILES) >= 2 && m_rem > 8) {                                                      \
        short8 a1 = FITQ2_DPAS_KS_LOAD_A(8, k_off);                                           \
        isum1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b, isum1);                           \
      }                                                                                       \
      if ((M_TILES) >= 4 && m_rem > 16) {                                                     \
        short8 a2 = FITQ2_DPAS_KS_LOAD_A(16, k_off);                                          \
        isum2 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b, isum2);                           \
      }                                                                                       \
      if ((M_TILES) >= 4 && m_rem > 24) {                                                     \
        short8 a3 = FITQ2_DPAS_KS_LOAD_A(24, k_off);                                          \
        isum3 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b, isum3);                           \
      }                                                                                       \
    }                                                                                         \
    FITQ2_DPAS_KS_SCALE_ACC(acc0, isum0, 0, HAS_BIAS);                                        \
    if ((M_TILES) >= 2 && m_rem > 8) {                                                        \
      FITQ2_DPAS_KS_SCALE_ACC(acc1, isum1, 8, HAS_BIAS);                                      \
    }                                                                                         \
    if ((M_TILES) >= 4 && m_rem > 16) {                                                       \
      FITQ2_DPAS_KS_SCALE_ACC(acc2, isum2, 16, HAS_BIAS);                                     \
    }                                                                                         \
    if ((M_TILES) >= 4 && m_rem > 24) {                                                       \
      FITQ2_DPAS_KS_SCALE_ACC(acc3, isum3, 24, HAS_BIAS);                                     \
    }                                                                                         \
  }

#define FITQ2_DEC_T3(PTR) fitq2_decode_row16_t3((PTR), (uint)lane)
#define FITQ2_DEC_T3P5(PTR) fitq2_decode_row16_t3p5((PTR), (uint)lane)
#define FITQ2_DEC_GEN(PTR) fitq2_decode_row16_gen((PTR), cid, (uint)lane)

#define FITQ2_DPAS_KS_REDUCE_1(VAL, ROW_IDX, K_SPLITS, ADD_MODE_EXPR)                         \
  do {                                                                                        \
    if ((ROW_IDX) < m_rem) {                                                                  \
      s_red[sg][lane] = (VAL);                                                                \
      barrier(CLK_LOCAL_MEM_FENCE);                                                           \
      if (sg == 0 && out_n < N) {                                                             \
        float tot = 0.0f;                                                                     \
        for (int s = 0; s < (K_SPLITS); ++s) tot += s_red[s][lane];                           \
        size_t idx = (size_t)(m_base + (ROW_IDX)) * (size_t)dst_stride                        \
                     + (size_t)(dst_off + out_n);                                             \
        float v = tot * sc;                                                                   \
        if (ADD_MODE_EXPR) y_out[idx] += v; else y_out[idx] = v;                              \
      }                                                                                       \
      barrier(CLK_LOCAL_MEM_FENCE);                                                           \
    }                                                                                         \
  } while (0)

#define FITQ2_DPAS_KS_REDUCE_8(ACC_VEC, M_OFF, K_SPLITS, ADD_MODE_EXPR)                       \
  do {                                                                                        \
    FITQ2_DPAS_KS_REDUCE_1((ACC_VEC).s0, (M_OFF) + 0, K_SPLITS, ADD_MODE_EXPR);               \
    FITQ2_DPAS_KS_REDUCE_1((ACC_VEC).s1, (M_OFF) + 1, K_SPLITS, ADD_MODE_EXPR);               \
    FITQ2_DPAS_KS_REDUCE_1((ACC_VEC).s2, (M_OFF) + 2, K_SPLITS, ADD_MODE_EXPR);               \
    FITQ2_DPAS_KS_REDUCE_1((ACC_VEC).s3, (M_OFF) + 3, K_SPLITS, ADD_MODE_EXPR);               \
    FITQ2_DPAS_KS_REDUCE_1((ACC_VEC).s4, (M_OFF) + 4, K_SPLITS, ADD_MODE_EXPR);               \
    FITQ2_DPAS_KS_REDUCE_1((ACC_VEC).s5, (M_OFF) + 5, K_SPLITS, ADD_MODE_EXPR);               \
    FITQ2_DPAS_KS_REDUCE_1((ACC_VEC).s6, (M_OFF) + 6, K_SPLITS, ADD_MODE_EXPR);               \
    FITQ2_DPAS_KS_REDUCE_1((ACC_VEC).s7, (M_OFF) + 7, K_SPLITS, ADD_MODE_EXPR);               \
  } while (0)

// Single-matrix Zero-SLM K-Split XMX DPAS
// Grid: gx = (N + 15) / 16, gy = ceil(M / (M_TILES*8)), local = (K_SPLITS*16, 1, 1).
#define DEFINE_FITQ2_DPAS_KS(KNAME, FIXED_CID, M_TILES, K_SPLITS)                             \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles, __global const float* s_eff,                                  \
    __global const char* x_q8, __global const float2* x_ds,                                   \
    __global float* y_out,                                                                    \
    int M, int N, int K_pad,                                                                  \
    int dst_col_off, int dst_stride,                                                          \
    int code_id, int add_mode) {                                                              \
  const int kMRows = (M_TILES) * 8;                                                           \
  int tr = (int)get_group_id(0);                                                              \
  int m_base = (int)get_group_id(1) * kMRows;                                                 \
  int tiles_r = (N + 15) >> 4;                                                                \
  if (tr >= tiles_r || m_base >= M) return;                                                   \
  int m_rem = min(kMRows, M - m_base);                                                        \
  int lid = (int)get_local_id(0);                                                             \
  int sg = lid >> 4;                                                                          \
  int lane = lid & 15;                                                                        \
  int cid = (FIXED_CID >= 0) ? FIXED_CID : code_id;                                           \
  uint tw_u32 = (FIXED_CID == 2) ? 24u : ((FIXED_CID == 3) ? 28u : fitq2_tile_words(cid));    \
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;                                  \
  __global const uint* rt = tiles + (size_t)tr * row_stride;                                  \
  __global const short* x_i16 = (__global const short*)x_q8;                                  \
  size_t row_i16 = (size_t)(K_pad >> 1);                                                      \
  int n_ksup = K_pad >> 7;                                                                    \
  int dst_off = dst_col_off;                                                                  \
  int m_max = M - 1;                                                                          \
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f); \
  if (FIXED_CID == 2) {                                                                       \
    FITQ2_DPAS_KS_LOOP(M_TILES, K_SPLITS, FITQ2_DEC_T3, 1)                                    \
  } else if (FIXED_CID == 3) {                                                                \
    FITQ2_DPAS_KS_LOOP(M_TILES, K_SPLITS, FITQ2_DEC_T3P5, 0)                                  \
  } else {                                                                                    \
    FITQ2_DPAS_KS_LOOP(M_TILES, K_SPLITS, FITQ2_DEC_GEN, (cid != 3))                          \
  }                                                                                           \
  __local float s_red[K_SPLITS][16];                                                          \
  int out_n = (tr << 4) + lane;                                                               \
  float sc = (out_n < N) ? s_eff[out_n] : 0.0f;                                               \
  FITQ2_DPAS_KS_REDUCE_8(acc0, 0, K_SPLITS, add_mode);                                        \
  if ((M_TILES) >= 2 && m_rem > 8) {                                                          \
    FITQ2_DPAS_KS_REDUCE_8(acc1, 8, K_SPLITS, add_mode);                                      \
  }                                                                                           \
  if ((M_TILES) >= 4 && m_rem > 16) {                                                         \
    FITQ2_DPAS_KS_REDUCE_8(acc2, 16, K_SPLITS, add_mode);                                     \
  }                                                                                           \
  if ((M_TILES) >= 4 && m_rem > 24) {                                                         \
    FITQ2_DPAS_KS_REDUCE_8(acc3, 24, K_SPLITS, add_mode);                                     \
  }                                                                                           \
}

DEFINE_FITQ2_DPAS_KS(k_muse_fitq2_t3_dpas16_ks, 2, 2, 8)
DEFINE_FITQ2_DPAS_KS(k_muse_fitq2_t3p5_dpas16_ks, 3, 2, 8)
DEFINE_FITQ2_DPAS_KS(k_muse_fitq2_dpas16_ks, -1, 2, 8)

DEFINE_FITQ2_DPAS_KS(k_muse_fitq2_t3_dpas32_ks, 2, 4, 4)
DEFINE_FITQ2_DPAS_KS(k_muse_fitq2_t3p5_dpas32_ks, 3, 4, 4)
DEFINE_FITQ2_DPAS_KS(k_muse_fitq2_dpas32_ks, -1, 4, 4)

#define FITQ2_DPAS_KS_PAIR_EPILOGUE(M_TILES, K_SPLITS)                                        \
  do {                                                                                        \
    FITQ2_DPAS_KS_REDUCE_8(acc0, 0, K_SPLITS, 0);                                             \
    if ((M_TILES) >= 2 && m_rem > 8) {                                                        \
      FITQ2_DPAS_KS_REDUCE_8(acc1, 8, K_SPLITS, 0);                                           \
    }                                                                                         \
    if ((M_TILES) >= 4 && m_rem > 16) {                                                       \
      FITQ2_DPAS_KS_REDUCE_8(acc2, 16, K_SPLITS, 0);                                          \
    }                                                                                         \
    if ((M_TILES) >= 4 && m_rem > 24) {                                                       \
      FITQ2_DPAS_KS_REDUCE_8(acc3, 24, K_SPLITS, 0);                                          \
    }                                                                                         \
  } while (0)

// Pair Zero-SLM K-Split XMX DPAS (hoists cid==2/cid==3 with disjoint live ranges -> 0 spills!)
// Grid: gx = (N0+15)/16 + (N1+15)/16, gy = ceil(M / (M_TILES*8)), local = (K_SPLITS*16, 1, 1).
#define DEFINE_FITQ2_DPAS_KS_PAIR(KNAME, M_TILES, K_SPLITS)                                   \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles0, __global const float* s_eff0,                                \
    __global const uint* tiles1, __global const float* s_eff1,                                \
    __global const char* x_q8, __global const float2* x_ds,                                   \
    __global float* y_out,                                                                    \
    int M, int N0, int N1, int K_pad,                                                         \
    int dst_col_off0, int dst_col_off1, int dst_stride,                                       \
    int code_id0, int code_id1) {                                                             \
  const int kMRows = (M_TILES) * 8;                                                           \
  int wg_x = (int)get_group_id(0);                                                            \
  int m_base = (int)get_group_id(1) * kMRows;                                                 \
  int tr0_tot = (N0 + 15) >> 4;                                                               \
  int tr1_tot = (N1 + 15) >> 4;                                                               \
  int is_m0 = (wg_x < tr0_tot);                                                               \
  int tr = is_m0 ? wg_x : (wg_x - tr0_tot);                                                   \
  int tiles_r = is_m0 ? tr0_tot : tr1_tot;                                                    \
  if (tr >= tiles_r || m_base >= M) return;                                                   \
  int N = is_m0 ? N0 : N1;                                                                    \
  int dst_off = is_m0 ? dst_col_off0 : dst_col_off1;                                          \
  int cid = is_m0 ? code_id0 : code_id1;                                                      \
  __global const uint* tiles = is_m0 ? tiles0 : tiles1;                                       \
  __global const float* s_eff = is_m0 ? s_eff0 : s_eff1;                                      \
  int m_rem = min(kMRows, M - m_base);                                                        \
  int lid = (int)get_local_id(0);                                                             \
  int sg = lid >> 4;                                                                          \
  int lane = lid & 15;                                                                        \
  uint tw_u32 = (cid == 2) ? 24u : ((cid == 3) ? 28u : fitq2_tile_words(cid));                \
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;                                  \
  __global const uint* rt = tiles + (size_t)tr * row_stride;                                  \
  __global const short* x_i16 = (__global const short*)x_q8;                                  \
  size_t row_i16 = (size_t)(K_pad >> 1);                                                      \
  int n_ksup = K_pad >> 7;                                                                    \
  int m_max = M - 1;                                                                          \
  __local float s_red[K_SPLITS][16];                                                          \
  int out_n = (tr << 4) + lane;                                                               \
  float sc = (out_n < N) ? s_eff[out_n] : 0.0f;                                               \
  if (cid == 2) {                                                                             \
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f); \
    FITQ2_DPAS_KS_LOOP(M_TILES, K_SPLITS, FITQ2_DEC_T3, 1)                                    \
    FITQ2_DPAS_KS_PAIR_EPILOGUE(M_TILES, K_SPLITS);                                           \
    return;                                                                                   \
  }                                                                                           \
  if (cid == 3) {                                                                             \
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f); \
    FITQ2_DPAS_KS_LOOP(M_TILES, K_SPLITS, FITQ2_DEC_T3P5, 0)                                  \
    FITQ2_DPAS_KS_PAIR_EPILOGUE(M_TILES, K_SPLITS);                                           \
    return;                                                                                   \
  }                                                                                           \
  {                                                                                           \
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f); \
    FITQ2_DPAS_KS_LOOP(M_TILES, K_SPLITS, FITQ2_DEC_GEN, (cid != 3))                          \
    FITQ2_DPAS_KS_PAIR_EPILOGUE(M_TILES, K_SPLITS);                                           \
  }                                                                                           \
}

DEFINE_FITQ2_DPAS_KS_PAIR(k_muse_fitq2_dpas16_pair, 2, 8)

// 0-spill M=32 pair kernel: runs two M=16 halves (half GRFs -> 0 spills on bmg-g31).
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_fitq2_dpas32_pair(
    __global const uint* tiles0, __global const float* s_eff0,
    __global const uint* tiles1, __global const float* s_eff1,
    __global const char* x_q8, __global const float2* x_ds,
    __global float* y_out,
    int M, int N0, int N1, int K_pad,
    int dst_col_off0, int dst_col_off1, int dst_stride,
    int code_id0, int code_id1) {
  int wg_x = (int)get_group_id(0);
  int m_tile = (int)get_group_id(1) * 32;
  int tr0_tot = (N0 + 15) >> 4;
  int tr1_tot = (N1 + 15) >> 4;
  int is_m0 = (wg_x < tr0_tot);
  int tr = is_m0 ? wg_x : (wg_x - tr0_tot);
  int tiles_r = is_m0 ? tr0_tot : tr1_tot;
  if (tr >= tiles_r || m_tile >= M) return;
  int N = is_m0 ? N0 : N1;
  int dst_off = is_m0 ? dst_col_off0 : dst_col_off1;
  int cid = is_m0 ? code_id0 : code_id1;
  __global const uint* tiles = is_m0 ? tiles0 : tiles1;
  __global const float* s_eff = is_m0 ? s_eff0 : s_eff1;
  int lid = (int)get_local_id(0);
  int sg = lid >> 4;
  int lane = lid & 15;
  uint tw_u32 = (cid == 2) ? 24u : ((cid == 3) ? 28u : fitq2_tile_words(cid));
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;
  __global const uint* rt = tiles + (size_t)tr * row_stride;
  __global const short* x_i16 = (__global const short*)x_q8;
  size_t row_i16 = (size_t)(K_pad >> 1);
  int n_ksup = K_pad >> 7;
  int m_max = M - 1;
  __local float s_red[4][16];
  int out_n = (tr << 4) + lane;
  float sc = (out_n < N) ? s_eff[out_n] : 0.0f;
  for (int m_half = 0; m_half < 32; m_half += 16) {
    int m_base = m_tile + m_half;
    if (m_base >= M) break;
    int m_rem = min(16, M - m_base);
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);
    if (cid == 2) {
      FITQ2_DPAS_KS_LOOP(2, 4, FITQ2_DEC_T3, 1)
    } else if (cid == 3) {
      FITQ2_DPAS_KS_LOOP(2, 4, FITQ2_DEC_T3P5, 0)
    } else {
      FITQ2_DPAS_KS_LOOP(2, 4, FITQ2_DEC_GEN, (cid != 3))
    }
    FITQ2_DPAS_KS_REDUCE_8(acc0, 0, 4, 0);
    if (m_rem > 8) {
      FITQ2_DPAS_KS_REDUCE_8(acc1, 8, 4, 0);
    }
  }
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_fitq2_reduce_splitk(
    __global const float* partials,
    __global const float* s_eff,
    __global float* y_out,
    int M,
    int N,
    int dst_col_off,
    int dst_stride,
    int k_splits,
    int add_mode) {
  int n = (int)get_group_id(0) * 256 + (int)get_local_id(0);
  int m = (int)get_group_id(1);
  if (m >= M || n >= N) return;
  size_t mn = (size_t)M * (size_t)N;
  size_t src_idx = (size_t)m * (size_t)N + (size_t)n;
  float sum = 0.0f;
  for (int s = 0; s < k_splits; ++s) sum += partials[(size_t)s * mn + src_idx];
  float val = sum * s_eff[n];
  size_t dst_idx = (size_t)m * (size_t)dst_stride + (size_t)(dst_col_off + n);
  if (add_mode) y_out[dst_idx] += val;
  else y_out[dst_idx] = val;
}
