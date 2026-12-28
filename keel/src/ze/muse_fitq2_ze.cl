// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Intel Xe2 Battlemage (bmg-g31 / bmg-g21) FITQ2-3.03 Kernels.
//
// Targets offline ocloc compilation (`ocloc compile -device bmg-g31 -options '-cl-std=CL3.0
// -cl-intel-greater-than-4GB-buffer-required' -internal_options '-ze-intel-enable-auto-large-GRF-mode'`)
// into native .zebin for Catalyst-ZE (see `tools/ze_compile_audit.py`).
//
// Implements the exact locked "FTQ2" wire contract:
//   - Register-only 128-pt FWHT + LSB-first suh + symmetric int8 quant + exact
//     quantized-x SyAv bias identity (x_ds = {d, d * sum(x_q8)}).
//   - Coalesced uint4/uint2 K_SUPER bursts double-buffered into subgroup-private SLM
//     + branchless precomputed ring-window SWAR trellis dequantization.
//   - Native Xe2 simd16 XMX DPAS.s8 (`intel_sub_group_i8_i8_matrix_mad_k32`) across
//     M=1 (dpas.8x1), M=16/32 (dpas.8x8 with block_read_us4), M=128x64 prefill, and
//     fused t3 MLP gate+up+SwiGLU+FWHT128+quant.

#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define FITQ2_INV_SQRT_128 0.08838834764831845f
#define FITQ2_SYAV_BIAS_I8 1.64453125f  // 128.0f - 32347.0f / 256.0f
#define FITQ2_SYAV_SCALE_S4 16.0f
#define FITQ2_SYAV_BIAS_S4  9.14453125f // 135.5f - 32347.0f / 256.0f
#define FITQ2_SYAV_BIAS_S4_UNIT 0.571533203125f // FITQ2_SYAV_BIAS_S4 / 16.0f (exact power-of-2 scale)
#define FITQ2_T3P5_SCALE_S4 3.0f
#define FITQ2_T3P5_BIAS_S4  1.0f        // 22.0f - 21.0f
#define FITQ2_T3P5_BIAS_S4_UNIT 0.333333343f // FITQ2_T3P5_BIAS_S4 / 3.0f
#define FITQ2_T1P5_SCALE_S4 2.0f
#define FITQ2_T1P5_BIAS_S4  1.5f        // 16.5f - 15.0f
#define FITQ2_T1P5_BIAS_S4_UNIT 0.75f   // FITQ2_T1P5_BIAS_S4 / 2.0f

// SOA subgroup-private decoded weight pack/load helpers (16 lanes x 8 uints = 128 uints per c,
// zero SLM bank conflicts across Xe2 32-bank SLM, single decode shared across M-tiles/M-groups).
#define FITQ2_STORE_DEC8_SOA(SW_DEC, C_IDX, V0, V1, V2, V3, V4, V5, V6, V7, LANE)             \
  do {                                                                                        \
    __local uint* _sd = (SW_DEC) + ((size_t)(C_IDX) << 7) + (size_t)(LANE);                   \
    _sd[0u * 16u] = (V0); _sd[1u * 16u] = (V1); _sd[2u * 16u] = (V2); _sd[3u * 16u] = (V3);   \
    _sd[4u * 16u] = (V4); _sd[5u * 16u] = (V5); _sd[6u * 16u] = (V6); _sd[7u * 16u] = (V7);   \
  } while (0)

#define FITQ2_LOAD_DEC8_SOA(SW_DEC, C_IDX, LANE)                                              \
  as_int8((uint8)(                                                                            \
      (SW_DEC)[((size_t)(C_IDX) << 7) + 0u * 16u + (size_t)(LANE)],                           \
      (SW_DEC)[((size_t)(C_IDX) << 7) + 1u * 16u + (size_t)(LANE)],                           \
      (SW_DEC)[((size_t)(C_IDX) << 7) + 2u * 16u + (size_t)(LANE)],                           \
      (SW_DEC)[((size_t)(C_IDX) << 7) + 3u * 16u + (size_t)(LANE)],                           \
      (SW_DEC)[((size_t)(C_IDX) << 7) + 4u * 16u + (size_t)(LANE)],                           \
      (SW_DEC)[((size_t)(C_IDX) << 7) + 5u * 16u + (size_t)(LANE)],                           \
      (SW_DEC)[((size_t)(C_IDX) << 7) + 6u * 16u + (size_t)(LANE)],                           \
      (SW_DEC)[((size_t)(C_IDX) << 7) + 7u * 16u + (size_t)(LANE)]))

// ---------------------------------------------------------------------------
// Shared Bit-Window & Trellis Helpers (Exact Match to muse_fitq2_kernels.hpp)
// ---------------------------------------------------------------------------

inline float fitq2_sign_at(__global const uchar* suh_bits, int c) {
  uchar b = suh_bits[c >> 3];
  return ((b >> (c & 7)) & 1u) ? -1.0f : 1.0f;
}

inline uint fitq2_tile_words(int code_id) {
  return (code_id == 0) ? 16u : (code_id == 1) ? 20u : (code_id == 2) ? 24u : (code_id == 3) ? 28u : 12u;
}

inline uint fitq2_ring_slm_u32(
    __local const uint* tw, uint w0, uint w1, uint bo, uint mask_hi) {
  uint a = tw[w0];
  uint b = tw[w1];
  return (a << bo) | ((b >> ((32u - bo) & 31u)) & mask_hi);
}

typedef struct {
  uint w0_0, w1_0, bo_0, m0;
  uint w0_1, w1_1, bo_1, m1;
  uint w0_2, w1_2, bo_2, m2;
  uint w0_3, w1_3, bo_3, m3;
} Fitq2WinParams;

inline Fitq2WinParams fitq2_make_win_params(uint k_s, uint W, uint win_bits, uint r) {
  Fitq2WinParams wp;
  uint total_bits = 64u * k_s;
  uint t0 = r << 2;

  uint eb = (t0 + 1u) * k_s;
  uint sb = (eb >= win_bits) ? (eb - win_bits) : (eb + (total_bits - win_bits));
  wp.w0_0 = sb >> 5;
  wp.bo_0 = sb & 31u;
  wp.w1_0 = (wp.bo_0 == 0u) ? wp.w0_0 : ((wp.w0_0 + 1u == W) ? 0u : (wp.w0_0 + 1u));
  wp.m0 = (wp.bo_0 == 0u) ? 0u : 0xFFFFFFFFu;

  eb = (t0 + 2u) * k_s;
  sb = (eb >= win_bits) ? (eb - win_bits) : (eb + (total_bits - win_bits));
  wp.w0_1 = sb >> 5;
  wp.bo_1 = sb & 31u;
  wp.w1_1 = (wp.bo_1 == 0u) ? wp.w0_1 : ((wp.w0_1 + 1u == W) ? 0u : (wp.w0_1 + 1u));
  wp.m1 = (wp.bo_1 == 0u) ? 0u : 0xFFFFFFFFu;

  eb = (t0 + 3u) * k_s;
  sb = (eb >= win_bits) ? (eb - win_bits) : (eb + (total_bits - win_bits));
  wp.w0_2 = sb >> 5;
  wp.bo_2 = sb & 31u;
  wp.w1_2 = (wp.bo_2 == 0u) ? wp.w0_2 : ((wp.w0_2 + 1u == W) ? 0u : (wp.w0_2 + 1u));
  wp.m2 = (wp.bo_2 == 0u) ? 0u : 0xFFFFFFFFu;

  eb = (t0 + 4u) * k_s;
  sb = (eb >= win_bits) ? (eb - win_bits) : (eb + (total_bits - win_bits));
  wp.w0_3 = sb >> 5;
  wp.bo_3 = sb & 31u;
  wp.w1_3 = (wp.bo_3 == 0u) ? wp.w0_3 : ((wp.w0_3 + 1u == W) ? 0u : (wp.w0_3 + 1u));
  wp.m3 = (wp.bo_3 == 0u) ? 0u : 0xFFFFFFFFu;

  return wp;
}

inline uint fitq2_ring_u32(__global const uint* words, uint W, uint start_bit) {
  uint w0 = start_bit >> 5;
  uint bo = start_bit & 31u;
  if (bo == 0u) return words[w0];
  uint w1 = (w0 + 1u == W) ? 0u : (w0 + 1u);
  return (words[w0] << bo) | (words[w1] >> (32u - bo));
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
  uint m = r1 & 0x87878787u;
  uint u = ((m << 4u) | m) + r1;
  return u ^ 0x80808080u;
}

// Zero-upscale s4 projection helpers (exact canonical affine bins, in registers):
//   - SyAv (cid 0..2): q_s4 = (q_i8 >> 4) in [-8, +7], midpoint 16*q_s4 + 135.5
//   - t3p5 (cid 3):    q_s4 = ((q_u8 * 86) >> 8) - 7 in [-7, +7], midpoint 3*q_s4 + 22.0
inline uint fitq2_pack_i8x8_to_s4(uint u0, uint u1) {
  uint a = (u0 >> 4u) & 0x0F0F0F0Fu;
  a |= (a >> 4u);
  uint b = (u1 >> 4u) & 0x0F0F0F0Fu;
  b |= (b >> 4u);
  return (a & 0xFFu) | ((a >> 8u) & 0xFF00u) |
         ((b & 0xFFu) << 16u) | ((b & 0x00FF0000u) << 8u);
}

inline uint fitq2_decode_step_t3p5_s4_lo16(
    __global const uint* tw, uint fword, uint r, uint p) {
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
  uint f = (fword >> (p << 1u)) & 0x03030303u;
  uint u = c + (f << 2u);  // 4 bytes in [0..42]
  uint q_lo = (((u & 0x00FF00FFu) * 86u) >> 8u) & 0x000F000Fu;
  uint q_hi = ((((u >> 8u) & 0x00FF00FFu) * 86u) >> 8u) & 0x000F000Fu;
  uint s_lo = (q_lo + 0x00090009u) & 0x000F000Fu;
  uint s_hi = (q_hi + 0x00090009u) & 0x000F000Fu;
  uint p4 = s_lo | (s_hi << 4u);
  return (p4 & 0xFFu) | ((p4 >> 8u) & 0xFF00u);
}

inline uint2 fitq2_decode_row16_s4_t3(__global const uint* tw, uint r) {
  uint u0 = fitq2_decode_step_syav(tw, 12u, 24u, 768u, r, 0u);
  uint u1 = fitq2_decode_step_syav(tw, 12u, 24u, 768u, r, 1u);
  uint u2 = fitq2_decode_step_syav(tw, 12u, 24u, 768u, r, 2u);
  uint u3 = fitq2_decode_step_syav(tw, 12u, 24u, 768u, r, 3u);
  return (uint2)(fitq2_pack_i8x8_to_s4(u0, u1), fitq2_pack_i8x8_to_s4(u2, u3));
}

inline uint2 fitq2_decode_row16_s4_t3p5(__global const uint* tw, uint r) {
  uint fw = tw[12u + r];
  uint w0 = fitq2_decode_step_t3p5_s4_lo16(tw, fw, r, 0u) |
            (fitq2_decode_step_t3p5_s4_lo16(tw, fw, r, 1u) << 16u);
  uint w1 = fitq2_decode_step_t3p5_s4_lo16(tw, fw, r, 2u) |
            (fitq2_decode_step_t3p5_s4_lo16(tw, fw, r, 3u) << 16u);
  return (uint2)(w0, w1);
}

inline uint fitq2_t1p5_u_to_s4_lo16(uint u) {
  uint q = ((u >> 1u) & 0x0F0F0F0Fu) ^ 0x08080808u;
  q |= (q >> 4u);
  return (q & 0xFFu) | ((q >> 8u) & 0xFF00u);
}

inline uint fitq2_decode_step_t1p5_s4_lo16(
    __global const uint* tw, uint r, uint p) {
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
  return fitq2_t1p5_u_to_s4_lo16(c);
}

inline uint2 fitq2_decode_row16_s4_t1p5(__global const uint* tw, uint r) {
  uint w0 = fitq2_decode_step_t1p5_s4_lo16(tw, r, 0u) |
            (fitq2_decode_step_t1p5_s4_lo16(tw, r, 1u) << 16u);
  uint w1 = fitq2_decode_step_t1p5_s4_lo16(tw, r, 2u) |
            (fitq2_decode_step_t1p5_s4_lo16(tw, r, 3u) << 16u);
  return (uint2)(w0, w1);
}

inline uint2 fitq2_decode_row16_s4_gen(__global const uint* tw, int cid, uint r) {
  if (cid == 3) return fitq2_decode_row16_s4_t3p5(tw, r);
  if (cid == 4) return fitq2_decode_row16_s4_t1p5(tw, r);
  uint k_s = (cid == 0) ? 8u : (cid == 1) ? 10u : 12u;
  uint W = (cid == 0) ? 16u : (cid == 1) ? 20u : 24u;
  uint tb = 64u * k_s;
  uint u0 = fitq2_decode_step_syav(tw, k_s, W, tb, r, 0u);
  uint u1 = fitq2_decode_step_syav(tw, k_s, W, tb, r, 1u);
  uint u2 = fitq2_decode_step_syav(tw, k_s, W, tb, r, 2u);
  uint u3 = fitq2_decode_step_syav(tw, k_s, W, tb, r, 3u);
  return (uint2)(fitq2_pack_i8x8_to_s4(u0, u1), fitq2_pack_i8x8_to_s4(u2, u3));
}

// Shared register-only 128-pt FWHT across 16 subgroup lanes (8 contiguous floats/lane).
inline void fitq2_fwht128_simd16(float v[8], int lane) {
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
}

// Shared symmetric s4 [-7, +7] quantize + packed nibble store for 128-element K_SUPER block.
// Takes float8 by value so IGC keeps all 8 lanes strictly in GRFs (0 private/scratch ops).
inline void fitq2_quant_store_s4_simd16(
    float8 v, float clip,
    __global uchar* x_q4, __global float2* x_ds,
    int m, int blk, int K_pad, int n_ksup, int lane) {
  float4 a0 = fmax(fabs(v.lo), fabs(v.hi));
  float2 a1 = fmax(a0.lo, a0.hi);
  float amax = sub_group_reduce_max(fmax(a1.x, a1.y));

  float eff_clip = (clip > 0.0f) ? clip : 0.90f;
  float d = (amax * eff_clip) * (1.0f / 7.0f);
  float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
  int8 qi = clamp(convert_int8(rint(v * inv_d)), (int8)(-7), (int8)(7));
  int qsum = (qi.s0 + qi.s1) + (qi.s2 + qi.s3) + (qi.s4 + qi.s5) + (qi.s6 + qi.s7);
  qsum = sub_group_reduce_add(qsum);
  uint pk = ((uint)(qi.s0 & 0xF))        | (((uint)(qi.s1 & 0xF)) << 4u)  |
            (((uint)(qi.s2 & 0xF)) << 8u) | (((uint)(qi.s3 & 0xF)) << 12u) |
            (((uint)(qi.s4 & 0xF)) << 16u)| (((uint)(qi.s5 & 0xF)) << 20u) |
            (((uint)(qi.s6 & 0xF)) << 24u)| (((uint)(qi.s7 & 0xF)) << 28u);

  if (lane == 0) {
    x_ds[(size_t)m * (size_t)n_ksup + (size_t)blk] = (float2)(d, d * (float)qsum);
  }
  ((__global uint*)x_q4)[(size_t)m * (size_t)(K_pad >> 3) + (size_t)(blk << 4) + (size_t)lane] = pk;
}

inline Fitq2WinParams fitq2_make_win_params_cid(int cid, uint r) {
  if (cid == 3 || cid == 4) return fitq2_make_win_params(6u, 12u, 24u, r);
  uint k_s = (cid == 0) ? 8u : (cid == 1) ? 10u : 12u;
  uint W = (cid == 0) ? 16u : (cid == 1) ? 20u : 24u;
  return fitq2_make_win_params(k_s, W, 32u, r);
}

// ---------------------------------------------------------------------------
// Shared Ring-Window & SWAR Trellis Decoders (Defined Once, Reused i8 + s4)
// ---------------------------------------------------------------------------

// Fast specialized t3 (kS=12, W=24) window extractor: 3 SLM words (2.67x fewer send.slm),
// zero Fitq2WinParams (-16 GRFs/thr), constant shifts (even r: bo=12, odd r: bo=28).
inline uint4 fitq2_t3_win4_from_abc(uint a, uint b, uint c, uint odd) {
  if (odd == 0u) {
    return (uint4)(
        (a << 12u) | (b >> 20u),
        (a << 24u) | (b >> 8u),
        (b << 4u)  | (c >> 28u),
        (b << 16u) | (c >> 16u));
  }
  return (uint4)(
      (a << 28u) | (b >> 4u),
      (b << 8u)  | (c >> 24u),
      (b << 20u) | (c >> 12u),
      c);
}

inline uint4 fitq2_t3_win4_slm(__local const uint* tw, uint r) {
  uint odd = r & 1u;
  uint w0 = (r == 0u) ? 23u : ((3u * (r >> 1)) - (1u - odd));
  uint w1 = (r == 0u) ? 0u : (w0 + 1u);
  uint w2 = (r == 0u) ? 1u : (w0 + 2u);
  return fitq2_t3_win4_from_abc(tw[w0], tw[w1], tw[w2], odd);
}

inline uint4 fitq2_syav_from_win4(uint4 st) {
  uint r0 = st.x * 0x229C08B7u;
  uint r1 = st.y * 0x1721C301u;
  uint r2 = st.z * 0x1CBE79B1u;
  uint r3 = st.w * 0xEF93FDEDu;
  return (uint4)(
      ((r0 & 0x87878787u) * 0x11u + r0) ^ 0x80808080u,
      ((r1 & 0x87878787u) * 0x11u + r1) ^ 0x80808080u,
      ((r2 & 0x87878787u) * 0x11u + r2) ^ 0x80808080u,
      ((r3 & 0x87878787u) * 0x11u + r3) ^ 0x80808080u);
}

inline uint4 fitq2_dec16_syav_slm(__local const uint* tw, Fitq2WinParams wp) {
  return fitq2_syav_from_win4((uint4)(
      fitq2_ring_slm_u32(tw, wp.w0_0, wp.w1_0, wp.bo_0, wp.m0),
      fitq2_ring_slm_u32(tw, wp.w0_1, wp.w1_1, wp.bo_1, wp.m1),
      fitq2_ring_slm_u32(tw, wp.w0_2, wp.w1_2, wp.bo_2, wp.m2),
      fitq2_ring_slm_u32(tw, wp.w0_3, wp.w1_3, wp.bo_3, wp.m3)));
}

inline uint4 fitq2_dec16_t3_slm(__local const uint* tw, uint r) {
  return fitq2_syav_from_win4(fitq2_t3_win4_slm(tw, r));
}

// Fast specialized t2 (kS=8, W=16, total_bits=512, win=32) window extractor:
// 2 SLM words, constant byte shifts (8, 16, 24, 0), zero Fitq2WinParams!
inline uint4 fitq2_t2_win4_slm(__local const uint* tw, uint r) {
  uint a = tw[(r == 0u) ? 15u : (r - 1u)];
  uint b = tw[r];
  return (uint4)(
      (a << 8u)  | (b >> 24u),
      (a << 16u) | (b >> 16u),
      (a << 24u) | (b >> 8u),
      b);
}

inline uint4 fitq2_dec16_t2_slm(__local const uint* tw, uint r) {
  return fitq2_syav_from_win4(fitq2_t2_win4_slm(tw, r));
}

inline uint2 fitq2_dec16_t2_s4_slm(__local const uint* tw, uint r) {
  uint4 u = fitq2_dec16_t2_slm(tw, r);
  return (uint2)(fitq2_pack_i8x8_to_s4(u.x, u.y), fitq2_pack_i8x8_to_s4(u.z, u.w));
}

// Fast 2-word pre-aligned 32-bit specialized t3p5 (kS=6, W=12, total_bits=384, win=24) extractor:
// sb0 = (24*r + 366) % 384 => s0 is always in {6, 14, 22, 30} (never 0).
// Pre-aligning the 42-bit stream into (a, b) once replaces 6 selects + 4 variable shifts with
// 2 variable shifts + constant bitfields, returning the 4 pre-shifted 24-bit x_c words directly.
inline uint4 fitq2_t3p5_xc4_slm(__local const uint* tw, uint r) {
  uint bit0 = (r == 0u) ? 366u : (24u * r - 18u);
  uint i0 = bit0 >> 5;
  uint s0 = bit0 & 31u;
  uint i1 = (i0 == 11u) ? 0u : (i0 + 1u);
  uint i2 = (i1 == 11u) ? 0u : (i1 + 1u);
  uint w0 = tw[i0], w1 = tw[i1], w2 = tw[i2];
  uint sh = 32u - s0;
  uint a = (w0 << s0) | (w1 >> sh);
  uint b = (w1 << s0) | (w2 >> sh);
  return (uint4)(
      a >> 8u,
      (a >> 2u) & 0x00FFFFFFu,
      ((a & 0x000FFFFFu) << 4u) | (b >> 28u),
      ((a & 0x00003FFFu) << 10u) | (b >> 22u));
}

inline uint4 fitq2_dec16_t3p5_slm(__local const uint* tw, uint r) {
  uint fw = tw[12u + r];
  uint4 xc = fitq2_t3p5_xc4_slm(tw, r);
  uint a0 = xc.x * 0xA4B0A0D3u;
  uint a1 = xc.y * 0x56A38BFBu;
  uint a2 = xc.z * 0x67BC822Du;
  uint a3 = xc.w * 0xED744423u;
  uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu);
  uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu);
  uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu);
  uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu);
  uint f0 = (fw & 0x03030303u) << 2u;
  uint f1 = ((fw >> 2u) & 0x03030303u) << 2u;
  uint f2 = ((fw >> 4u) & 0x03030303u) << 2u;
  uint f3 = ((fw >> 6u) & 0x03030303u) << 2u;
  return (uint4)(
      ((c0 + f0) + 0x6B6B6B6Bu) ^ 0x80808080u,
      ((c1 + f1) + 0x6B6B6B6Bu) ^ 0x80808080u,
      ((c2 + f2) + 0x6B6B6B6Bu) ^ 0x80808080u,
      ((c3 + f3) + 0x6B6B6B6Bu) ^ 0x80808080u);
}

inline uint4 fitq2_dec16_t1p5_slm(__local const uint* tw, uint r) {
  uint4 xc = fitq2_t3p5_xc4_slm(tw, r);
  uint a0 = xc.x * 0xA4B0A0D3u;
  uint a1 = xc.y * 0x56A38BFBu;
  uint a2 = xc.z * 0x67BC822Du;
  uint a3 = xc.w * 0xED744423u;
  uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu);
  uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu);
  uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu);
  uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu);
  return (uint4)(
      (c0 + 0x71717171u) ^ 0x80808080u,
      (c1 + 0x71717171u) ^ 0x80808080u,
      (c2 + 0x71717171u) ^ 0x80808080u,
      (c3 + 0x71717171u) ^ 0x80808080u);
}

inline uint4 fitq2_dec16_gen_slm(__local const uint* tw, int cid, Fitq2WinParams wp, uint r) {
  return (cid == 3) ? fitq2_dec16_t3p5_slm(tw, r)
                    : ((cid == 4) ? fitq2_dec16_t1p5_slm(tw, r) : fitq2_dec16_syav_slm(tw, wp));
}

// Fast SLM-backed s4 decoders composing the exact shared win4 + i8 helpers (0 global scalar reads).
// Each byte of u is in [0..42]: (x * 86 + 0x0900) >> 8 == ((x * 86) >> 8) + 9 with zero 16-bit carry.
inline uint fitq2_t3p5_u_to_s4_lo16(uint u) {
  uint s_lo = (((u & 0x00FF00FFu) * 86u + 0x09000900u) >> 8u) & 0x000F000Fu;
  uint s_hi = ((((u >> 8u) & 0x00FF00FFu) * 86u + 0x09000900u) >> 4u) & 0x00F000F0u;
  uint p4 = s_lo | s_hi;
  return (p4 & 0xFFu) | ((p4 >> 8u) & 0xFF00u);
}

inline uint2 fitq2_dec16_t3_s4_slm(__local const uint* tw, uint r) {
  uint4 u = fitq2_dec16_t3_slm(tw, r);
  return (uint2)(fitq2_pack_i8x8_to_s4(u.x, u.y), fitq2_pack_i8x8_to_s4(u.z, u.w));
}

inline uint2 fitq2_dec16_t3p5_s4_slm(__local const uint* tw, uint r) {
  uint fw = tw[12u + r];
  uint4 xc = fitq2_t3p5_xc4_slm(tw, r);
  uint a0 = xc.x * 0xA4B0A0D3u;
  uint a1 = xc.y * 0x56A38BFBu;
  uint a2 = xc.z * 0x67BC822Du;
  uint a3 = xc.w * 0xED744423u;
  uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu);
  uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu);
  uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu);
  uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu);
  uint u0 = c0 + ((fw & 0x03030303u) << 2u);
  uint u1 = c1 + (((fw >> 2u) & 0x03030303u) << 2u);
  uint u2 = c2 + (((fw >> 4u) & 0x03030303u) << 2u);
  uint u3 = c3 + (((fw >> 6u) & 0x03030303u) << 2u);
  uint w0 = fitq2_t3p5_u_to_s4_lo16(u0) | (fitq2_t3p5_u_to_s4_lo16(u1) << 16u);
  uint w1 = fitq2_t3p5_u_to_s4_lo16(u2) | (fitq2_t3p5_u_to_s4_lo16(u3) << 16u);
  return (uint2)(w0, w1);
}

inline uint2 fitq2_dec16_t1p5_s4_slm(__local const uint* tw, uint r) {
  uint4 xc = fitq2_t3p5_xc4_slm(tw, r);
  uint a0 = xc.x * 0xA4B0A0D3u;
  uint a1 = xc.y * 0x56A38BFBu;
  uint a2 = xc.z * 0x67BC822Du;
  uint a3 = xc.w * 0xED744423u;
  uint c0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu);
  uint c1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu);
  uint c2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu);
  uint c3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu);
  uint w0 = fitq2_t1p5_u_to_s4_lo16(c0) | (fitq2_t1p5_u_to_s4_lo16(c1) << 16u);
  uint w1 = fitq2_t1p5_u_to_s4_lo16(c2) | (fitq2_t1p5_u_to_s4_lo16(c3) << 16u);
  return (uint2)(w0, w1);
}

inline uint2 fitq2_dec16_gen_s4_slm(__local const uint* tw, int cid, Fitq2WinParams wp, uint r) {
  if (cid == 3) return fitq2_dec16_t3p5_s4_slm(tw, r);
  if (cid == 4) return fitq2_dec16_t1p5_s4_slm(tw, r);
  uint4 u = fitq2_dec16_syav_slm(tw, wp);
  return (uint2)(fitq2_pack_i8x8_to_s4(u.x, u.y), fitq2_pack_i8x8_to_s4(u.z, u.w));
}

// Coalesced K_SUPER burst loaders (16 lanes x uint4 = 256B per burst!).
typedef struct {
  uint4 v0, v1, v2;
  uint2 tail;
} Fitq2KSupT3p5;

typedef struct {
  uint4 v0, v1;
} Fitq2KSupT2;

inline Fitq2KSupT2 fitq2_load_ksup_t2(__global const uint* p, int lane) {
  __global const uint4* p4 = (__global const uint4*)p;
  Fitq2KSupT2 k;
  k.v0 = p4[lane];
  k.v1 = p4[16 + lane];
  return k;
}

inline void fitq2_store_ksup_t2(__local uint* sw, Fitq2KSupT2 k, int lane) {
  __local uint4* s4 = (__local uint4*)sw;
  s4[lane] = k.v0;
  s4[16 + lane] = k.v1;
}

typedef struct {
  uint4 v0, v1, v2;
} Fitq2KSupT3;

inline Fitq2KSupT3 fitq2_load_ksup_t3(__global const uint* p, int lane) {
  __global const uint4* p4 = (__global const uint4*)p;
  Fitq2KSupT3 k;
  k.v0 = p4[lane];
  k.v1 = p4[16 + lane];
  k.v2 = p4[32 + lane];
  return k;
}

inline void fitq2_store_ksup_t3(__local uint* sw, Fitq2KSupT3 k, int lane) {
  __local uint4* s4 = (__local uint4*)sw;
  s4[lane] = k.v0;
  s4[16 + lane] = k.v1;
  s4[32 + lane] = k.v2;
}

inline Fitq2KSupT3p5 fitq2_load_ksup_t3p5(__global const uint* p, int lane) {
  __global const uint4* p4 = (__global const uint4*)p;
  Fitq2KSupT3p5 k;
  k.v0 = p4[lane];
  k.v1 = p4[16 + lane];
  k.v2 = p4[32 + lane];
  k.tail = ((__global const uint2*)(p + 192))[lane];
  return k;
}

inline void fitq2_store_ksup_t3p5(__local uint* sw, Fitq2KSupT3p5 k, int lane) {
  __local uint4* s4 = (__local uint4*)sw;
  s4[lane] = k.v0;
  s4[16 + lane] = k.v1;
  s4[32 + lane] = k.v2;
  ((__local uint2*)(sw + 192))[lane] = k.tail;
}

inline Fitq2KSupT3p5 fitq2_load_ksup_gen(__global const uint* p, int cid, int lane) {
  __global const uint4* p4 = (__global const uint4*)p;
  Fitq2KSupT3p5 k;
  k.v0 = p4[lane];
  if (cid == 4) {
    k.v1 = (uint4)(0u);
    k.v2 = (uint4)(0u);
    k.tail = ((__global const uint2*)(p + 64))[lane];
    return k;
  }
  k.v1 = p4[16 + lane];
  k.v2 = (cid == 2 || cid == 3) ? p4[32 + lane] : (uint4)(0u);
  if (cid == 1) {
    k.tail = ((__global const uint2*)(p + 128))[lane];
  } else if (cid == 3) {
    k.tail = ((__global const uint2*)(p + 192))[lane];
  } else {
    k.tail = (uint2)(0u);
  }
  return k;
}

inline void fitq2_store_ksup_gen(__local uint* sw, Fitq2KSupT3p5 k, int cid, int lane) {
  __local uint4* s4 = (__local uint4*)sw;
  s4[lane] = k.v0;
  if (cid == 4) {
    ((__local uint2*)(sw + 64))[lane] = k.tail;
    return;
  }
  s4[16 + lane] = k.v1;
  if (cid == 2 || cid == 3) s4[32 + lane] = k.v2;
  if (cid == 1) {
    ((__local uint2*)(sw + 128))[lane] = k.tail;
  } else if (cid == 3) {
    ((__local uint2*)(sw + 192))[lane] = k.tail;
  }
}

// Register-only 128-pt FWHT across 16 lanes x 8 floats/lane + symmetric int8 quant store.
inline void fitq2_fwht128_quant_store_sg16(
    float v[8],
    int has_suh,
    __global char* x_q8,
    __global float2* x_ds,
    int m,
    int blk,
    int K_pad,
    int lane) {
  if (has_suh) {
    fitq2_fwht128_simd16(v, lane);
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
  int c0 = (blk << 7) + (lane << 3);
  __global uint2* dst = (__global uint2*)(x_q8 + (size_t)m * (size_t)K_pad + (size_t)c0);
  *dst = (uint2)(pk0, pk1);
}

// ---------------------------------------------------------------------------
// 1. Register-Only 128-pt FWHT + suh + Symmetric Int8 Quantizer (simd16)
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
  if (c0 + 7 < logical_K) {
    float4 a = vload4(0, xm + c0);
    float4 b = vload4(1, xm + c0);
    if (suh_bits != 0) {
      uchar sb = suh_bits[c0 >> 3];
      v[0] = (sb & 1u) ? -a.x : a.x;
      v[1] = (sb & 2u) ? -a.y : a.y;
      v[2] = (sb & 4u) ? -a.z : a.z;
      v[3] = (sb & 8u) ? -a.w : a.w;
      v[4] = (sb & 16u) ? -b.x : b.x;
      v[5] = (sb & 32u) ? -b.y : b.y;
      v[6] = (sb & 64u) ? -b.z : b.z;
      v[7] = (sb & 128u) ? -b.w : b.w;
    } else {
      v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
      v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int c = c0 + i;
      float val = (c < logical_K) ? xm[c] : 0.0f;
      v[i] = (suh_bits != 0 && c < logical_K) ? (val * fitq2_sign_at(suh_bits, c)) : val;
    }
  }
  fitq2_fwht128_quant_store_sg16(v, suh_bits != 0, x_q8, x_ds, m, blk, K_pad, lane);
}

// ---------------------------------------------------------------------------
// 2. M=1 Coalesced Double-Buffered XMX DPAS.8x1 GEMV (simd16, 8 sg = 128 thr)
//    Loads an entire 8-tile K_SUPER block (512..896 B) via 2..4 uint4/uint2
//    bursts, double-buffered across ks into subgroup-private SLM (zero
//    global loads & zero branches in the inner 4-chunk DPAS loop).
//    Grid: gx = ceil((N/16) / 2), gy = 1; local = (128, 1, 1).
// ---------------------------------------------------------------------------

#define FITQ2_M1_EVAL_SLM(SW_PTR, TW_U32, AX_VEC, DEC_CALL, ISUM)                             \
  do {                                                                                        \
    uint4 _lo, _hi;                                                                           \
    __local const uint* _t;                                                                   \
    _t = (SW_PTR) + 0u * (TW_U32);  _lo = DEC_CALL(_t); _hi = DEC_CALL(_t + (TW_U32));        \
    (ISUM) = intel_sub_group_i8_i8_matrix_mad_k32((AX_VEC).s0, as_int8((uint8)(_lo, _hi)), (ISUM)); \
    _t = (SW_PTR) + 2u * (TW_U32);  _lo = DEC_CALL(_t); _hi = DEC_CALL(_t + (TW_U32));        \
    (ISUM) = intel_sub_group_i8_i8_matrix_mad_k32((AX_VEC).s1, as_int8((uint8)(_lo, _hi)), (ISUM)); \
    _t = (SW_PTR) + 4u * (TW_U32);  _lo = DEC_CALL(_t); _hi = DEC_CALL(_t + (TW_U32));        \
    (ISUM) = intel_sub_group_i8_i8_matrix_mad_k32((AX_VEC).s2, as_int8((uint8)(_lo, _hi)), (ISUM)); \
    _t = (SW_PTR) + 6u * (TW_U32);  _lo = DEC_CALL(_t); _hi = DEC_CALL(_t + (TW_U32));        \
    (ISUM) = intel_sub_group_i8_i8_matrix_mad_k32((AX_VEC).s3, as_int8((uint8)(_lo, _hi)), (ISUM)); \
  } while (0)

#define FITQ2_M1_EVAL_SW_PAIR(TW_U32, DEC_CALL, HAS_BIAS, DS_VAL, AX_VAL)                     \
  do {                                                                                        \
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                   \
    int _isum0 = 0;                                                                           \
    FITQ2_M1_EVAL_SLM(sw0, (TW_U32), (AX_VAL), DEC_CALL, _isum0);                             \
    acc0 = fma((DS_VAL).x, (float)_isum0, acc0);                                              \
    if (has_t1) {                                                                             \
      int _isum1 = 0;                                                                         \
      FITQ2_M1_EVAL_SLM(sw1, (TW_U32), (AX_VAL), DEC_CALL, _isum1);                           \
      acc1 = fma((DS_VAL).x, (float)_isum1, acc1);                                            \
    }                                                                                         \
    if (HAS_BIAS) bias_sum += (DS_VAL).y;                                                     \
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                   \
  } while (0)

#define FITQ2_M1_LOOP_BODY(LOAD_FN, STORE_FN, KS_TYPE, TW_U32, DEC_CALL, HAS_BIAS)            \
  do {                                                                                        \
    size_t _ks_u32 = 8u * (size_t)(TW_U32);                                                   \
    if (sg < n_ksup) {                                                                        \
      KS_TYPE _next0 = LOAD_FN(rt0 + (size_t)sg * _ks_u32);                                   \
      KS_TYPE _next1;                                                                         \
      if (has_t1) _next1 = LOAD_FN(rt1 + (size_t)sg * _ks_u32);                               \
      __attribute__((opencl_unroll_hint(1)))                                                  \
      for (int ks = sg; ks < n_ksup; ks += 8) {                                               \
        STORE_FN(sw0, _next0);                                                                \
        if (has_t1) STORE_FN(sw1, _next1);                                                    \
        float2 ds = x_ds[ks];                                                                 \
        short4 ax = as_short4(intel_sub_group_block_read_us4(x_u16 + (ks << 6)));             \
        if (ks + 8 < n_ksup) {                                                                \
          _next0 = LOAD_FN(rt0 + (size_t)(ks + 8) * _ks_u32);                                 \
          if (has_t1) _next1 = LOAD_FN(rt1 + (size_t)(ks + 8) * _ks_u32);                     \
        }                                                                                     \
        FITQ2_M1_EVAL_SW_PAIR((TW_U32), DEC_CALL, HAS_BIAS, ds, ax);                          \
      }                                                                                       \
      if (HAS_BIAS) {                                                                         \
        acc0 = fma(FITQ2_SYAV_BIAS_I8, bias_sum, acc0);                                       \
        if (has_t1) acc1 = fma(FITQ2_SYAV_BIAS_I8, bias_sum, acc1);                           \
      }                                                                                       \
    }                                                                                         \
  } while (0)

// Low-GRF generic loop (no cross-iter prefetch): keeps Fitq2WinParams + runtime cid
// strictly spill-free under GRF=128 without holding _next0/_next1 live across EVAL_SLM.
#define FITQ2_M1_LOOP_BODY_NOPF(LOAD_FN, STORE_FN, TW_U32, DEC_CALL, HAS_BIAS)                \
  do {                                                                                        \
    size_t _ks_u32 = 8u * (size_t)(TW_U32);                                                   \
    if (sg < n_ksup) {                                                                        \
      __attribute__((opencl_unroll_hint(1)))                                                  \
      for (int ks = sg; ks < n_ksup; ks += 8) {                                               \
        STORE_FN(sw0, LOAD_FN(rt0 + (size_t)ks * _ks_u32));                                   \
        if (has_t1) STORE_FN(sw1, LOAD_FN(rt1 + (size_t)ks * _ks_u32));                       \
        float2 ds = x_ds[ks];                                                                 \
        short4 ax = as_short4(intel_sub_group_block_read_us4(x_u16 + (ks << 6)));             \
        FITQ2_M1_EVAL_SW_PAIR((TW_U32), DEC_CALL, HAS_BIAS, ds, ax);                          \
      }                                                                                       \
      if (HAS_BIAS) {                                                                         \
        acc0 = fma(FITQ2_SYAV_BIAS_I8, bias_sum, acc0);                                       \
        if (has_t1) acc1 = fma(FITQ2_SYAV_BIAS_I8, bias_sum, acc1);                           \
      }                                                                                       \
    }                                                                                         \
  } while (0)

// Double-buffered subgroup-private SLM loop for t3 (kS=12, W=24):
// 2 sub_group_barriers per ks (down from 4) and ZERO indirect GRF a0.0 stalls!
#define FITQ2_M1_LOOP_T3_DB()                                                                 \
  do {                                                                                        \
    const size_t _ks_u32 = 192u;                                                              \
    if (sg < n_ksup) {                                                                        \
      Fitq2KSupT3 _next0 = fitq2_load_ksup_t3(rt0 + (size_t)sg * _ks_u32, lane);              \
      Fitq2KSupT3 _next1;                                                                     \
      if (has_t1) _next1 = fitq2_load_ksup_t3(rt1 + (size_t)sg * _ks_u32, lane);              \
      __attribute__((opencl_unroll_hint(1)))                                                  \
      for (int ks = sg; ks < n_ksup; ks += 8) {                                               \
        fitq2_store_ksup_t3(sw0, _next0, lane);                                               \
        if (has_t1) fitq2_store_ksup_t3(sw1, _next1, lane);                                   \
        float2 ds = x_ds[ks];                                                                 \
        short4 ax = as_short4(intel_sub_group_block_read_us4(x_u16 + (ks << 6)));             \
        if (ks + 8 < n_ksup) {                                                                \
          _next0 = fitq2_load_ksup_t3(rt0 + (size_t)(ks + 8) * _ks_u32, lane);                \
          if (has_t1) _next1 = fitq2_load_ksup_t3(rt1 + (size_t)(ks + 8) * _ks_u32, lane);    \
        }                                                                                     \
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                               \
        int isum0 = 0;                                                                        \
        FITQ2_M1_EVAL_SLM(sw0, 24u, ax, FITQ2_DC_T3, isum0);                                  \
        acc0 = fma(ds.x, (float)isum0, acc0);                                                 \
        if (has_t1) {                                                                         \
          int isum1 = 0;                                                                      \
          FITQ2_M1_EVAL_SLM(sw1, 24u, ax, FITQ2_DC_T3, isum1);                                \
          acc1 = fma(ds.x, (float)isum1, acc1);                                               \
        }                                                                                     \
        bias_sum += ds.y;                                                                     \
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                               \
      }                                                                                       \
      acc0 = fma(FITQ2_SYAV_BIAS_I8, bias_sum, acc0);                                         \
      if (has_t1) acc1 = fma(FITQ2_SYAV_BIAS_I8, bias_sum, acc1);                             \
    }                                                                                         \
  } while (0)

#define FITQ2_LD_T2(P) fitq2_load_ksup_t2((P), lane)
#define FITQ2_ST_T2(S, K) fitq2_store_ksup_t2((S), (K), lane)
#define FITQ2_DC_T2(T) fitq2_dec16_t2_slm((T), (uint)lane)
#define FITQ2_LD_T3(P) fitq2_load_ksup_t3((P), lane)
#define FITQ2_ST_T3(S, K) fitq2_store_ksup_t3((S), (K), lane)
#define FITQ2_DC_T3(T) fitq2_dec16_t3_slm((T), (uint)lane)
#define FITQ2_LD_T3P5(P) fitq2_load_ksup_t3p5((P), lane)
#define FITQ2_ST_T3P5(S, K) fitq2_store_ksup_t3p5((S), (K), lane)
#define FITQ2_DC_T3P5(T) fitq2_dec16_t3p5_slm((T), (uint)lane)
#define FITQ2_LD_GEN(P) fitq2_load_ksup_gen((P), cid, lane)
#define FITQ2_ST_GEN(S, K) fitq2_store_ksup_gen((S), (K), cid, lane)
#define FITQ2_DC_GEN(T) fitq2_dec16_gen_slm((T), cid, wp, (uint)lane)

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
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;                                  \
  __global const uint* rt0 = tiles + (size_t)tr0 * row_stride;                                \
  __global const uint* rt1 = has_t1 ? (tiles + (size_t)tr1 * row_stride) : 0;                 \
  __global const ushort* x_u16 = (__global const ushort*)x_q8;                                \
  int n_ksup = K_pad >> 7;                                                                    \
  float acc0 = 0.0f, acc1 = 0.0f, bias_sum = 0.0f;                                            \
  __local uint __attribute__((aligned(16))) s_w[2][8][(FIXED_CID == 2) ? 192 : 224];          \
  __local uint* sw0 = s_w[0][sg];                                                             \
  __local uint* sw1 = s_w[1][sg];                                                             \
  if (FIXED_CID == 2) {                                                                       \
    FITQ2_M1_LOOP_T3_DB();                                                                    \
  } else {                                                                                    \
    if (FIXED_CID == 3) {                                                                     \
      FITQ2_M1_LOOP_BODY(FITQ2_LD_T3P5, FITQ2_ST_T3P5, Fitq2KSupT3p5, 28u, FITQ2_DC_T3P5, 0); \
    } else {                                                                                  \
      Fitq2WinParams wp = fitq2_make_win_params_cid(cid, (uint)lane);                         \
      FITQ2_M1_LOOP_BODY_NOPF(FITQ2_LD_GEN, FITQ2_ST_GEN, tw_u32, FITQ2_DC_GEN, (cid != 3 && cid != 4));  \
    }                                                                                         \
  }                                                                                           \
  __local float s_red[2][8][16];                                                              \
  s_red[0][sg][lane] = acc0;                                                                  \
  s_red[1][sg][lane] = acc1;                                                                  \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  if (sg == 0) {                                                                              \
    float sum0 = s_red[0][0][lane] + s_red[0][1][lane] + s_red[0][2][lane] + s_red[0][3][lane] \
               + s_red[0][4][lane] + s_red[0][5][lane] + s_red[0][6][lane] + s_red[0][7][lane]; \
    int n0 = (tr0 << 4) + lane;                                                               \
    if (n0 < N) {                                                                             \
      float v0 = sum0 * s_eff[n0];                                                            \
      if (add_mode) y_out[dst_col_off + n0] += v0; else y_out[dst_col_off + n0] = v0;         \
    }                                                                                         \
  } else if (sg == 1 && has_t1) {                                                             \
    float sum1 = s_red[1][0][lane] + s_red[1][1][lane] + s_red[1][2][lane] + s_red[1][3][lane] \
               + s_red[1][4][lane] + s_red[1][5][lane] + s_red[1][6][lane] + s_red[1][7][lane]; \
    int n1 = (tr1 << 4) + lane;                                                               \
    if (n1 < N) {                                                                             \
      float v1 = sum1 * s_eff[n1];                                                            \
      if (add_mode) y_out[dst_col_off + n1] += v1; else y_out[dst_col_off + n1] = v1;         \
    }                                                                                         \
  }                                                                                           \
}

DEFINE_FITQ2_GEMV_M1(k_muse_fitq2_t3_gemv_m1, 2)
DEFINE_FITQ2_GEMV_M1(k_muse_fitq2_t3p5_gemv_m1, 3)
DEFINE_FITQ2_GEMV_M1(k_muse_fitq2_gemv_m1, -1)

// Pair M=1 GEMV (hoists cid==2/3 specialized double-buffered loops -> 0 branches, 0 spills!)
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
  __global const ushort* x_u16 = (__global const ushort*)x_q8;
  int n_ksup = K_pad >> 7;
  __local uint __attribute__((aligned(16))) s_w[2][8][224];
  __local uint* sw0 = s_w[0][sg];
  __local uint* sw1 = s_w[1][sg];
  float acc0 = 0.0f, acc1 = 0.0f, bias_sum = 0.0f;
  if (cid == 2) {
    FITQ2_M1_LOOP_T3_DB();
  } else {
    if (cid == 3) {
      #define _LD(P) fitq2_load_ksup_t3p5((P), lane)
      #define _ST(S, K) fitq2_store_ksup_t3p5((S), (K), lane)
      #define _DC(T) fitq2_dec16_t3p5_slm((T), (uint)lane)
      FITQ2_M1_LOOP_BODY(_LD, _ST, Fitq2KSupT3p5, 28u, _DC, 0);
      #undef _LD
      #undef _ST
      #undef _DC
    } else {
      Fitq2WinParams wp = fitq2_make_win_params_cid(cid, (uint)lane);
      #define _LD(P) fitq2_load_ksup_gen((P), cid, lane)
      #define _ST(S, K) fitq2_store_ksup_gen((S), (K), cid, lane)
      #define _DC(T) fitq2_dec16_gen_slm((T), cid, wp, (uint)lane)
      FITQ2_M1_LOOP_BODY_NOPF(_LD, _ST, tw_u32, _DC, (cid != 3 && cid != 4));
      #undef _LD
      #undef _ST
      #undef _DC
    }
  }
  __local float s_red[2][8][16];
  s_red[0][sg][lane] = acc0;
  s_red[1][sg][lane] = acc1;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0) {
    float sum0 = s_red[0][0][lane] + s_red[0][1][lane] + s_red[0][2][lane] + s_red[0][3][lane]
               + s_red[0][4][lane] + s_red[0][5][lane] + s_red[0][6][lane] + s_red[0][7][lane];
    int n0 = (tr0 << 4) + lane;
    if (n0 < N) y_out[dst_off + n0] = sum0 * s_eff[n0];
  } else if (sg == 1 && has_t1) {
    float sum1 = s_red[1][0][lane] + s_red[1][1][lane] + s_red[1][2][lane] + s_red[1][3][lane]
               + s_red[1][4][lane] + s_red[1][5][lane] + s_red[1][6][lane] + s_red[1][7][lane];
    int n1 = (tr1 << 4) + lane;
    if (n1 < N) y_out[dst_off + n1] = sum1 * s_eff[n1];
  }
}

// Specialized (t3p5, t2) M=1 pair GEMV for Crown Q(cid=3) + Gate(cid=0):
// Both halves run double-buffered zero-WinParams specialized loops!
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_fitq2_t3p5_t2_gemv_m1_pair(
    __global const uint* tiles0, __global const float* s_eff0,
    __global const uint* tiles1, __global const float* s_eff1,
    __global const char* x_q8, __global const float2* x_ds,
    __global float* y_out,
    int N0, int N1, int K_pad,
    int dst_col_off0, int dst_col_off1,
    int code_id0, int code_id1) {
  (void)code_id0; (void)code_id1;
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
  __global const uint* tiles = is_m0 ? tiles0 : tiles1;
  __global const float* s_eff = is_m0 ? s_eff0 : s_eff1;

  int lid = (int)get_local_id(0);
  int sg = lid >> 4;
  int lane = lid & 15;
  uint tw_u32 = is_m0 ? 28u : 16u;
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;
  __global const uint* rt0 = tiles + (size_t)tr0 * row_stride;
  __global const uint* rt1 = has_t1 ? (tiles + (size_t)tr1 * row_stride) : 0;
  __global const ushort* x_u16 = (__global const ushort*)x_q8;
  int n_ksup = K_pad >> 7;
  __local uint __attribute__((aligned(16))) s_w[2][8][224];
  __local uint* sw0 = s_w[0][sg];
  __local uint* sw1 = s_w[1][sg];
  float acc0 = 0.0f, acc1 = 0.0f, bias_sum = 0.0f;
  if (is_m0) {
    FITQ2_M1_LOOP_BODY(FITQ2_LD_T3P5, FITQ2_ST_T3P5, Fitq2KSupT3p5, 28u, FITQ2_DC_T3P5, 0);
  } else {
    FITQ2_M1_LOOP_BODY(FITQ2_LD_T2, FITQ2_ST_T2, Fitq2KSupT2, 16u, FITQ2_DC_T2, 1);
  }
  __local float s_red[2][8][16];
  s_red[0][sg][lane] = acc0;
  s_red[1][sg][lane] = acc1;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0) {
    float sum0 = s_red[0][0][lane] + s_red[0][1][lane] + s_red[0][2][lane] + s_red[0][3][lane]
               + s_red[0][4][lane] + s_red[0][5][lane] + s_red[0][6][lane] + s_red[0][7][lane];
    int n0 = (tr0 << 4) + lane;
    if (n0 < N) y_out[dst_off + n0] = sum0 * s_eff[n0];
  } else if (sg == 1 && has_t1) {
    float sum1 = s_red[1][0][lane] + s_red[1][1][lane] + s_red[1][2][lane] + s_red[1][3][lane]
               + s_red[1][4][lane] + s_red[1][5][lane] + s_red[1][6][lane] + s_red[1][7][lane];
    int n1 = (tr1 << 4) + lane;
    if (n1 < N) y_out[dst_off + n1] = sum1 * s_eff[n1];
  }
}

// ---------------------------------------------------------------------------
// 3. Multi-Token XMX DPAS.8x8 K-Split (M=16/32, Single & Pair)
//    - Coalesced uint4/uint2 K_SUPER bursts double-buffered in subgroup SLM.
//    - Coalesced intel_sub_group_block_read_us4 A loads (128B/row = all 4 c
//      steps in exact dpas.8x8 lane order, ZERO A SLM, ZERO K-loop barriers!).
//    - Single-barrier batched epilogue reduction (down from 32/64 barriers -> 2/4!).
// ---------------------------------------------------------------------------

#define FITQ2_ROW(IDX) (min(m_base + (IDX), m_max))

#define FITQ2_KS_LOAD_A_TILE8(BASE_ROW, AX0, AX1, AX2, AX3)                                   \
  do {                                                                                        \
    size_t _koff_u16 = (size_t)(ks << 6);                                                     \
    ushort4 _r0 = intel_sub_group_block_read_us4(x_u16 + (size_t)FITQ2_ROW((BASE_ROW)+0) * row_i16 + _koff_u16); \
    ushort4 _r1 = intel_sub_group_block_read_us4(x_u16 + (size_t)FITQ2_ROW((BASE_ROW)+1) * row_i16 + _koff_u16); \
    ushort4 _r2 = intel_sub_group_block_read_us4(x_u16 + (size_t)FITQ2_ROW((BASE_ROW)+2) * row_i16 + _koff_u16); \
    ushort4 _r3 = intel_sub_group_block_read_us4(x_u16 + (size_t)FITQ2_ROW((BASE_ROW)+3) * row_i16 + _koff_u16); \
    ushort4 _r4 = intel_sub_group_block_read_us4(x_u16 + (size_t)FITQ2_ROW((BASE_ROW)+4) * row_i16 + _koff_u16); \
    ushort4 _r5 = intel_sub_group_block_read_us4(x_u16 + (size_t)FITQ2_ROW((BASE_ROW)+5) * row_i16 + _koff_u16); \
    ushort4 _r6 = intel_sub_group_block_read_us4(x_u16 + (size_t)FITQ2_ROW((BASE_ROW)+6) * row_i16 + _koff_u16); \
    ushort4 _r7 = intel_sub_group_block_read_us4(x_u16 + (size_t)FITQ2_ROW((BASE_ROW)+7) * row_i16 + _koff_u16); \
    (AX0) = as_short8((ushort8)(_r0.s0, _r1.s0, _r2.s0, _r3.s0, _r4.s0, _r5.s0, _r6.s0, _r7.s0)); \
    (AX1) = as_short8((ushort8)(_r0.s1, _r1.s1, _r2.s1, _r3.s1, _r4.s1, _r5.s1, _r6.s1, _r7.s1)); \
    (AX2) = as_short8((ushort8)(_r0.s2, _r1.s2, _r2.s2, _r3.s2, _r4.s2, _r5.s2, _r6.s2, _r7.s2)); \
    (AX3) = as_short8((ushort8)(_r0.s3, _r1.s3, _r2.s3, _r3.s3, _r4.s3, _r5.s3, _r6.s3, _r7.s3)); \
  } while (0)

#define FITQ2_KS_LOAD_TILE8(BASE_ROW, AX0, AX1, AX2, AX3, D_VEC, Y_VEC)                       \
  do {                                                                                        \
    FITQ2_KS_LOAD_A_TILE8((BASE_ROW), (AX0), (AX1), (AX2), (AX3));                            \
    float2 _q0 = x_ds[(size_t)FITQ2_ROW((BASE_ROW)+0) * n_ksup + ks];                         \
    float2 _q1 = x_ds[(size_t)FITQ2_ROW((BASE_ROW)+1) * n_ksup + ks];                         \
    float2 _q2 = x_ds[(size_t)FITQ2_ROW((BASE_ROW)+2) * n_ksup + ks];                         \
    float2 _q3 = x_ds[(size_t)FITQ2_ROW((BASE_ROW)+3) * n_ksup + ks];                         \
    float2 _q4 = x_ds[(size_t)FITQ2_ROW((BASE_ROW)+4) * n_ksup + ks];                         \
    float2 _q5 = x_ds[(size_t)FITQ2_ROW((BASE_ROW)+5) * n_ksup + ks];                         \
    float2 _q6 = x_ds[(size_t)FITQ2_ROW((BASE_ROW)+6) * n_ksup + ks];                         \
    float2 _q7 = x_ds[(size_t)FITQ2_ROW((BASE_ROW)+7) * n_ksup + ks];                         \
    (D_VEC) = (float8)(_q0.x, _q1.x, _q2.x, _q3.x, _q4.x, _q5.x, _q6.x, _q7.x);               \
    (Y_VEC) = (float8)(_q0.y, _q1.y, _q2.y, _q3.y, _q4.y, _q5.y, _q6.y, _q7.y);               \
  } while (0)

// Stream A rows on the fly per c-step (low GRF!) while B stays decoded in registers across M_TILES!
#define FITQ2_KS_LOAD_A_ROW8(BASE_ROW, C_IDX)                                                 \
  as_short8((ushort8)(                                                                        \
      intel_sub_group_block_read_us(x_u16 + (size_t)FITQ2_ROW((BASE_ROW)+0) * row_i16 + (size_t)((ks << 6) + ((C_IDX) << 4))), \
      intel_sub_group_block_read_us(x_u16 + (size_t)FITQ2_ROW((BASE_ROW)+1) * row_i16 + (size_t)((ks << 6) + ((C_IDX) << 4))), \
      intel_sub_group_block_read_us(x_u16 + (size_t)FITQ2_ROW((BASE_ROW)+2) * row_i16 + (size_t)((ks << 6) + ((C_IDX) << 4))), \
      intel_sub_group_block_read_us(x_u16 + (size_t)FITQ2_ROW((BASE_ROW)+3) * row_i16 + (size_t)((ks << 6) + ((C_IDX) << 4))), \
      intel_sub_group_block_read_us(x_u16 + (size_t)FITQ2_ROW((BASE_ROW)+4) * row_i16 + (size_t)((ks << 6) + ((C_IDX) << 4))), \
      intel_sub_group_block_read_us(x_u16 + (size_t)FITQ2_ROW((BASE_ROW)+5) * row_i16 + (size_t)((ks << 6) + ((C_IDX) << 4))), \
      intel_sub_group_block_read_us(x_u16 + (size_t)FITQ2_ROW((BASE_ROW)+6) * row_i16 + (size_t)((ks << 6) + ((C_IDX) << 4))), \
      intel_sub_group_block_read_us(x_u16 + (size_t)FITQ2_ROW((BASE_ROW)+7) * row_i16 + (size_t)((ks << 6) + ((C_IDX) << 4)))))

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

#define FITQ2_KS_EVAL_LOOP_EX(M_TILES, KS_INIT, K_SPLITS, LOAD_FN, STORE_FN, KS_TYPE, TW_U32, DEC_CALL, HAS_BIAS, USE_TILE8) \
  do {                                                                                        \
    size_t _ks_u32 = 8u * (size_t)(TW_U32);                                                   \
    int _ks0 = (KS_INIT);                                                                     \
    if (_ks0 < n_ksup) {                                                                      \
      KS_TYPE _next = LOAD_FN(rt + (size_t)_ks0 * _ks_u32);                                   \
      __attribute__((opencl_unroll_hint(1)))                                                  \
      for (int ks = _ks0; ks < n_ksup; ks += (K_SPLITS)) {                                    \
        STORE_FN(sw, _next);                                                                  \
        if (ks + (K_SPLITS) < n_ksup) {                                                       \
          _next = LOAD_FN(rt + (size_t)(ks + (K_SPLITS)) * _ks_u32);                          \
        }                                                                                     \
        short8 _a0c0, _a0c1, _a0c2, _a0c3;                                                    \
        float8 _d0, _y0;                                                                      \
        if (USE_TILE8) {                                                                      \
          FITQ2_KS_LOAD_TILE8(0, _a0c0, _a0c1, _a0c2, _a0c3, _d0, _y0);                       \
        }                                                                                     \
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                               \
        int8 isum0 = (int8)(0), isum1 = (int8)(0), isum2 = (int8)(0), isum3 = (int8)(0);      \
        __attribute__((opencl_unroll_hint(1)))                                                \
        for (int c = 0; c < 4; ++c) {                                                         \
          __local const uint* ta = sw + (size_t)(2 * c) * (size_t)(TW_U32);                   \
          int8 b = as_int8((uint8)(DEC_CALL(ta), DEC_CALL(ta + (size_t)(TW_U32))));           \
          short8 a0 = (USE_TILE8)                                                             \
              ? ((c == 0) ? _a0c0 : ((c == 1) ? _a0c1 : ((c == 2) ? _a0c2 : _a0c3)))          \
              : FITQ2_KS_LOAD_A_ROW8(0, c);                                                   \
          isum0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b, isum0);                         \
          if ((M_TILES) >= 2 && m_rem > 8) {                                                  \
            short8 a1 = FITQ2_KS_LOAD_A_ROW8(8, c);                                           \
            isum1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b, isum1);                       \
          }                                                                                   \
          if ((M_TILES) >= 4 && m_rem > 16) {                                                 \
            short8 a2 = FITQ2_KS_LOAD_A_ROW8(16, c);                                          \
            isum2 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b, isum2);                       \
          }                                                                                   \
          if ((M_TILES) >= 4 && m_rem > 24) {                                                 \
            short8 a3 = FITQ2_KS_LOAD_A_ROW8(24, c);                                          \
            isum3 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b, isum3);                       \
          }                                                                                   \
        }                                                                                     \
        if (USE_TILE8) {                                                                      \
          acc0 = fma(_d0, convert_float8(isum0), acc0);                                       \
          if (HAS_BIAS) acc0 = fma((float8)(FITQ2_SYAV_BIAS_I8), _y0, acc0);                  \
        } else {                                                                              \
          FITQ2_DPAS_KS_SCALE_ACC(acc0, isum0, 0, HAS_BIAS);                                  \
        }                                                                                     \
        if ((M_TILES) >= 2 && m_rem > 8) FITQ2_DPAS_KS_SCALE_ACC(acc1, isum1, 8, HAS_BIAS);   \
        if ((M_TILES) >= 4 && m_rem > 16) FITQ2_DPAS_KS_SCALE_ACC(acc2, isum2, 16, HAS_BIAS); \
        if ((M_TILES) >= 4 && m_rem > 24) FITQ2_DPAS_KS_SCALE_ACC(acc3, isum3, 24, HAS_BIAS); \
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                               \
      }                                                                                       \
    }                                                                                         \
  } while (0)

#define FITQ2_KS_EVAL_LOOP(M_TILES, K_SPLITS, LOAD_FN, STORE_FN, KS_TYPE, TW_U32, DEC_CALL, HAS_BIAS) \
  FITQ2_KS_EVAL_LOOP_EX(M_TILES, sg, K_SPLITS, LOAD_FN, STORE_FN, KS_TYPE, TW_U32, DEC_CALL, HAS_BIAS, 1)

#define FITQ2_KS_EVAL_LOOP_LOWGRF(M_TILES, K_SPLITS, LOAD_FN, STORE_FN, KS_TYPE, TW_U32, DEC_CALL, HAS_BIAS) \
  FITQ2_KS_EVAL_LOOP_EX(M_TILES, sg, K_SPLITS, LOAD_FN, STORE_FN, KS_TYPE, TW_U32, DEC_CALL, HAS_BIAS, 0)

// Flat-indexed batched 8-row epilogue reduction (allows reusing dead s_w SLM as s_red).
#define FITQ2_KS_REDUCE_8(ACC_VEC, M_OFF, K_SPLITS, ADD_MODE_EXPR)                            \
  do {                                                                                        \
    s_red_f[(sg << 7) + (0 << 4) + lane] = (ACC_VEC).s0;                                      \
    s_red_f[(sg << 7) + (1 << 4) + lane] = (ACC_VEC).s1;                                      \
    s_red_f[(sg << 7) + (2 << 4) + lane] = (ACC_VEC).s2;                                      \
    s_red_f[(sg << 7) + (3 << 4) + lane] = (ACC_VEC).s3;                                      \
    s_red_f[(sg << 7) + (4 << 4) + lane] = (ACC_VEC).s4;                                      \
    s_red_f[(sg << 7) + (5 << 4) + lane] = (ACC_VEC).s5;                                      \
    s_red_f[(sg << 7) + (6 << 4) + lane] = (ACC_VEC).s6;                                      \
    s_red_f[(sg << 7) + (7 << 4) + lane] = (ACC_VEC).s7;                                      \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    if (sg < (K_SPLITS) && out_n < N) {                                                       \
      for (int _r = sg; _r < 8 && ((M_OFF) + _r) < m_rem; _r += (K_SPLITS)) {                 \
        float _tot = 0.0f;                                                                    \
        _Pragma("unroll")                                                                     \
        for (int _s = 0; _s < (K_SPLITS); ++_s) _tot += s_red_f[(_s << 7) + (_r << 4) + lane];\
        size_t _idx = (size_t)(m_base + (M_OFF) + _r) * (size_t)dst_stride                    \
                      + (size_t)(dst_off + out_n);                                            \
        float _v = _tot * sc;                                                                 \
        if (ADD_MODE_EXPR) y_out[_idx] += _v; else y_out[_idx] = _v;                          \
      }                                                                                       \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
  } while (0)

#define FITQ2_KS_EPILOGUE(M_TILES, K_SPLITS, ADD_MODE_EXPR)                                   \
  do {                                                                                        \
    FITQ2_KS_REDUCE_8(acc0, 0, K_SPLITS, ADD_MODE_EXPR);                                      \
    if ((M_TILES) >= 2 && m_rem > 8)  FITQ2_KS_REDUCE_8(acc1, 8, K_SPLITS, ADD_MODE_EXPR);    \
    if ((M_TILES) >= 4 && m_rem > 16) FITQ2_KS_REDUCE_8(acc2, 16, K_SPLITS, ADD_MODE_EXPR);   \
    if ((M_TILES) >= 4 && m_rem > 24) FITQ2_KS_REDUCE_8(acc3, 24, K_SPLITS, ADD_MODE_EXPR);   \
    if ((M_TILES) >= 8 && m_rem > 32) FITQ2_KS_REDUCE_8(acc4, 32, K_SPLITS, ADD_MODE_EXPR);   \
    if ((M_TILES) >= 8 && m_rem > 40) FITQ2_KS_REDUCE_8(acc5, 40, K_SPLITS, ADD_MODE_EXPR);   \
    if ((M_TILES) >= 8 && m_rem > 48) FITQ2_KS_REDUCE_8(acc6, 48, K_SPLITS, ADD_MODE_EXPR);   \
    if ((M_TILES) >= 8 && m_rem > 56) FITQ2_KS_REDUCE_8(acc7, 56, K_SPLITS, ADD_MODE_EXPR);   \
  } while (0)

// Register-direct U4 (block_read_us4) M-tile evaluation: decodes b0..b3 ONCE straight into
// registers (zero s_wdec SLM -> 6-7 KiB total!) and issues 4x fewer L1 sends across all M-tiles.
#define FITQ2_KS_MTILE_U4(BASE_ROW, ACC, HAS_BIAS)                                            \
  do {                                                                                        \
    short8 _ac0, _ac1, _ac2, _ac3;                                                            \
    float8 _dv, _yv;                                                                          \
    FITQ2_KS_LOAD_TILE8((BASE_ROW), _ac0, _ac1, _ac2, _ac3, _dv, _yv);                        \
    int8 _is = (int8)(0);                                                                     \
    _is = intel_sub_group_i8_i8_matrix_mad_k32(_ac0, _b0, _is);                               \
    _is = intel_sub_group_i8_i8_matrix_mad_k32(_ac1, _b1, _is);                               \
    _is = intel_sub_group_i8_i8_matrix_mad_k32(_ac2, _b2, _is);                               \
    _is = intel_sub_group_i8_i8_matrix_mad_k32(_ac3, _b3, _is);                               \
    (ACC) = fma(_dv, convert_float8(_is), (ACC));                                             \
    if (HAS_BIAS) (ACC) = fma((float8)(FITQ2_SYAV_BIAS_I8), _yv, (ACC));                      \
  } while (0)

// Weight loads kept in flight ahead of the K loop. These kernels compile to 256 registers, so the card runs
// 4 threads per vector engine: one 896 B load each is under 1 MB in flight, too little to fill memory.
#ifndef FITQ2_FETCH_AHEAD
#define FITQ2_FETCH_AHEAD 3
#endif
// Declares _next (superblock KS0 of BASE, UNIT words each) and the ones after it, STEP apart.
#define FITQ2_FETCH_BEGIN(KS_TYPE, LOAD_FN, BASE, UNIT, KS0, STEP)                            \
  KS_TYPE _next = LOAD_FN((BASE) + (size_t)(KS0) * (UNIT)), _next1, _next2;                   \
  if (FITQ2_FETCH_AHEAD >= 2 && (KS0) + (STEP) < n_ksup)                                      \
    _next1 = LOAD_FN((BASE) + (size_t)((KS0) + (STEP)) * (UNIT));                             \
  if (FITQ2_FETCH_AHEAD >= 3 && (KS0) + 2 * (STEP) < n_ksup)                                  \
    _next2 = LOAD_FN((BASE) + (size_t)((KS0) + 2 * (STEP)) * (UNIT));
// Once _next is stored: move the queue up one and start the newest load.
#define FITQ2_FETCH_ADVANCE(LOAD_FN, BASE, UNIT, KS, STEP)                                    \
  do {                                                                                        \
    int _kn = (KS) + FITQ2_FETCH_AHEAD * (STEP);                                              \
    if (FITQ2_FETCH_AHEAD >= 2) _next = _next1;                                               \
    if (FITQ2_FETCH_AHEAD >= 3) _next1 = _next2;                                              \
    if (_kn < n_ksup) {                                                                       \
      if (FITQ2_FETCH_AHEAD >= 3) _next2 = LOAD_FN((BASE) + (size_t)_kn * (UNIT));            \
      else if (FITQ2_FETCH_AHEAD == 2) _next1 = LOAD_FN((BASE) + (size_t)_kn * (UNIT));       \
      else _next = LOAD_FN((BASE) + (size_t)_kn * (UNIT));                                    \
    }                                                                                         \
  } while (0)

#define FITQ2_KS_EVAL_LOOP_U4(M_TILES, K_SPLITS, LOAD_FN, STORE_FN, KS_TYPE, TW_U32, DEC_CALL, HAS_BIAS) \
  do {                                                                                        \
    size_t _ks_u32 = 8u * (size_t)(TW_U32);                                                   \
    int _ks0 = sg;                                                                            \
    if (_ks0 < n_ksup) {                                                                      \
      FITQ2_FETCH_BEGIN(KS_TYPE, LOAD_FN, rt, _ks_u32, _ks0, K_SPLITS)                        \
      __attribute__((opencl_unroll_hint(1)))                                                  \
      for (int ks = _ks0; ks < n_ksup; ks += (K_SPLITS)) {                                    \
        STORE_FN(sw, _next);                                                                  \
        FITQ2_FETCH_ADVANCE(LOAD_FN, rt, _ks_u32, ks, K_SPLITS);                              \
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                               \
        int8 _b0 = as_int8((uint8)(DEC_CALL(sw + 0u * (size_t)(TW_U32)), DEC_CALL(sw + 1u * (size_t)(TW_U32)))); \
        int8 _b1 = as_int8((uint8)(DEC_CALL(sw + 2u * (size_t)(TW_U32)), DEC_CALL(sw + 3u * (size_t)(TW_U32)))); \
        int8 _b2 = as_int8((uint8)(DEC_CALL(sw + 4u * (size_t)(TW_U32)), DEC_CALL(sw + 5u * (size_t)(TW_U32)))); \
        int8 _b3 = as_int8((uint8)(DEC_CALL(sw + 6u * (size_t)(TW_U32)), DEC_CALL(sw + 7u * (size_t)(TW_U32)))); \
        FITQ2_KS_MTILE_U4(0, acc0, HAS_BIAS);                                                 \
        if ((M_TILES) >= 2 && m_rem > 8)  FITQ2_KS_MTILE_U4(8, acc1, HAS_BIAS);               \
        if ((M_TILES) >= 4 && m_rem > 16) FITQ2_KS_MTILE_U4(16, acc2, HAS_BIAS);              \
        if ((M_TILES) >= 4 && m_rem > 24) FITQ2_KS_MTILE_U4(24, acc3, HAS_BIAS);              \
        if ((M_TILES) >= 8 && m_rem > 32) FITQ2_KS_MTILE_U4(32, acc4, HAS_BIAS);              \
        if ((M_TILES) >= 8 && m_rem > 40) FITQ2_KS_MTILE_U4(40, acc5, HAS_BIAS);              \
        if ((M_TILES) >= 8 && m_rem > 48) FITQ2_KS_MTILE_U4(48, acc6, HAS_BIAS);              \
        if ((M_TILES) >= 8 && m_rem > 56) FITQ2_KS_MTILE_U4(56, acc7, HAS_BIAS);              \
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                               \
      }                                                                                       \
    }                                                                                         \
  } while (0)

#define FITQ2_KS_EVAL_LOOP_M32_U4(K_SPLITS, LOAD_FN, STORE_FN, KS_TYPE, TW_U32, DEC_CALL, HAS_BIAS) \
  FITQ2_KS_EVAL_LOOP_U4(4, K_SPLITS, LOAD_FN, STORE_FN, KS_TYPE, TW_U32, DEC_CALL, HAS_BIAS)

// Single-matrix K-Split XMX DPAS (gx=(N+15)/16, gy=ceil(M/(M_TILES*8)), bx=K_SPLITS*16).
// Uses register-direct U4 (block_read_us4) across M_TILES=2/4/8 (M=16/32/64) with zero WG
// barriers in K and compact 6-7 KiB SLM (eliminates gy=2 double weight reads at M=33..64!).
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
  __global const ushort* x_u16 = (__global const ushort*)x_q8;                                \
  size_t row_i16 = (size_t)(K_pad >> 1);                                                      \
  int n_ksup = K_pad >> 7;                                                                    \
  int dst_off = dst_col_off;                                                                  \
  int m_max = M - 1;                                                                          \
  __local uint __attribute__((aligned(16))) s_w[K_SPLITS][(FIXED_CID == 2) ? 192 : 224];      \
  __local uint* sw = s_w[sg];                                                                 \
  __local float* s_red_f = (__local float*)s_w;                                               \
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f); \
  float8 acc4 = (float8)(0.0f), acc5 = (float8)(0.0f), acc6 = (float8)(0.0f), acc7 = (float8)(0.0f); \
  if (FIXED_CID == 2) {                                                                       \
    Fitq2WinParams wp = fitq2_make_win_params(12u, 24u, 32u, (uint)lane);                     \
    FITQ2_KS_EVAL_LOOP_U4(M_TILES, K_SPLITS, FITQ2_LD_T3, FITQ2_ST_T3, Fitq2KSupT3, 24u, FITQ2_DC_T3, 1); \
  } else if (FIXED_CID == 3) {                                                                \
    Fitq2WinParams wp = fitq2_make_win_params(6u, 12u, 24u, (uint)lane);                      \
    FITQ2_KS_EVAL_LOOP_U4(M_TILES, K_SPLITS, FITQ2_LD_T3P5, FITQ2_ST_T3P5, Fitq2KSupT3p5, 28u, FITQ2_DC_T3P5, 0); \
  } else {                                                                                    \
    Fitq2WinParams wp = fitq2_make_win_params_cid(cid, (uint)lane);                           \
    FITQ2_KS_EVAL_LOOP_U4(M_TILES, K_SPLITS, FITQ2_LD_GEN, FITQ2_ST_GEN, Fitq2KSupT3p5, tw_u32, FITQ2_DC_GEN, (cid != 3 && cid != 4)); \
  }                                                                                           \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  int out_n = (tr << 4) + lane;                                                               \
  float sc = (out_n < N) ? s_eff[out_n] : 0.0f;                                               \
  FITQ2_KS_EPILOGUE(M_TILES, K_SPLITS, add_mode);                                             \
}

DEFINE_FITQ2_DPAS_KS(k_muse_fitq2_t3_dpas16_ks, 2, 2, 8)
DEFINE_FITQ2_DPAS_KS(k_muse_fitq2_t3p5_dpas16_ks, 3, 2, 8)
DEFINE_FITQ2_DPAS_KS(k_muse_fitq2_dpas16_ks, -1, 2, 8)

DEFINE_FITQ2_DPAS_KS(k_muse_fitq2_t3_dpas32_ks, 2, 4, 8)
DEFINE_FITQ2_DPAS_KS(k_muse_fitq2_t3p5_dpas32_ks, 3, 4, 8)
DEFINE_FITQ2_DPAS_KS(k_muse_fitq2_dpas32_ks, -1, 4, 8)

DEFINE_FITQ2_DPAS_KS(k_muse_fitq2_t3_dpas64_ks, 2, 8, 8)
DEFINE_FITQ2_DPAS_KS(k_muse_fitq2_t3p5_dpas64_ks, 3, 8, 8)

// Shared compact-SLM A helpers for M=16/32/64 INT8 kernels (coalesced uint4 staging, 0 L1 thrash).
#define FITQ2_SLM_A8(XQ_BUF, R0, KO)                                                          \
  as_short8((ushort8)(                                                                        \
      (XQ_BUF)[(R0)+0][(KO)], (XQ_BUF)[(R0)+1][(KO)], (XQ_BUF)[(R0)+2][(KO)], (XQ_BUF)[(R0)+3][(KO)], \
      (XQ_BUF)[(R0)+4][(KO)], (XQ_BUF)[(R0)+5][(KO)], (XQ_BUF)[(R0)+6][(KO)], (XQ_BUF)[(R0)+7][(KO)]))

#define FITQ2_SLM_SCALE_ACC(ACC, ISUM, XDS_BUF, R0, HAS_BIAS)                                 \
  do {                                                                                        \
    float8 _dv = (float8)((XDS_BUF)[(R0)+0].x, (XDS_BUF)[(R0)+1].x, (XDS_BUF)[(R0)+2].x, (XDS_BUF)[(R0)+3].x, \
                          (XDS_BUF)[(R0)+4].x, (XDS_BUF)[(R0)+5].x, (XDS_BUF)[(R0)+6].x, (XDS_BUF)[(R0)+7].x); \
    (ACC) = fma(_dv, convert_float8((ISUM)), (ACC));                                          \
    if (HAS_BIAS) {                                                                           \
      float8 _yv = (float8)((XDS_BUF)[(R0)+0].y, (XDS_BUF)[(R0)+1].y, (XDS_BUF)[(R0)+2].y, (XDS_BUF)[(R0)+3].y, \
                            (XDS_BUF)[(R0)+4].y, (XDS_BUF)[(R0)+5].y, (XDS_BUF)[(R0)+6].y, (XDS_BUF)[(R0)+7].y); \
      (ACC) = fma((float8)(FITQ2_SYAV_BIAS_I8), _yv, (ACC));                                  \
    }                                                                                         \
  } while (0)

// Pair K-Split XMX DPAS (hoists cid==2/3 with disjoint live ranges -> 0 spills, 6-7 KiB SLM!)
#define DEFINE_FITQ2_DPAS_KS_PAIR(KNAME, FIXED_CID, M_TILES, K_SPLITS)                        \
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
  int cid = (FIXED_CID >= 0) ? FIXED_CID : (is_m0 ? code_id0 : code_id1);                     \
  __global const uint* tiles = is_m0 ? tiles0 : tiles1;                                       \
  __global const float* s_eff = is_m0 ? s_eff0 : s_eff1;                                      \
  int m_rem = min(kMRows, M - m_base);                                                        \
  int lid = (int)get_local_id(0);                                                             \
  int sg = lid >> 4;                                                                          \
  int lane = lid & 15;                                                                        \
  uint tw_u32 = (FIXED_CID == 2) ? 24u : ((cid == 2) ? 24u : ((cid == 3) ? 28u : fitq2_tile_words(cid))); \
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;                                  \
  __global const uint* rt = tiles + (size_t)tr * row_stride;                                  \
  __global const ushort* x_u16 = (__global const ushort*)x_q8;                                \
  size_t row_i16 = (size_t)(K_pad >> 1);                                                      \
  int n_ksup = K_pad >> 7;                                                                    \
  int m_max = M - 1;                                                                          \
  __local uint __attribute__((aligned(16))) s_w[K_SPLITS][(FIXED_CID == 2) ? 192 : 224];      \
  __local uint* sw = s_w[sg];                                                                 \
  __local float* s_red_f = (__local float*)s_w;                                               \
  int out_n = (tr << 4) + lane;                                                               \
  float sc = (out_n < N) ? s_eff[out_n] : 0.0f;                                               \
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f); \
  float8 acc4 = (float8)(0.0f), acc5 = (float8)(0.0f), acc6 = (float8)(0.0f), acc7 = (float8)(0.0f); \
  if ((M_TILES) >= 4) {                                                                       \
    if (FIXED_CID == 2) {                                                                     \
      Fitq2WinParams wp = fitq2_make_win_params(12u, 24u, 32u, (uint)lane);                   \
      FITQ2_KS_EVAL_LOOP_U4(M_TILES, K_SPLITS, FITQ2_LD_T3, FITQ2_ST_T3, Fitq2KSupT3, 24u, FITQ2_DC_T3, 1); \
    } else if (cid == 2) {                                                                    \
      FITQ2_KS_EVAL_LOOP_U4(M_TILES, K_SPLITS, FITQ2_LD_T3, FITQ2_ST_T3, Fitq2KSupT3, 24u, FITQ2_DC_T3, 1); \
    } else if (cid == 3) {                                                                    \
      FITQ2_KS_EVAL_LOOP_U4(M_TILES, K_SPLITS, FITQ2_LD_T3P5, FITQ2_ST_T3P5, Fitq2KSupT3p5, 28u, FITQ2_DC_T3P5, 0); \
    } else {                                                                                  \
      Fitq2WinParams wp = fitq2_make_win_params_cid(cid, (uint)lane);                         \
      FITQ2_KS_EVAL_LOOP_U4(M_TILES, K_SPLITS, FITQ2_LD_GEN, FITQ2_ST_GEN, Fitq2KSupT3p5, tw_u32, FITQ2_DC_GEN, (cid != 3 && cid != 4)); \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    FITQ2_KS_EPILOGUE(M_TILES, K_SPLITS, 0);                                                  \
    return;                                                                                   \
  }                                                                                           \
  if (FIXED_CID == 2) {                                                                       \
    Fitq2WinParams wp = fitq2_make_win_params(12u, 24u, 32u, (uint)lane);                     \
    FITQ2_KS_EVAL_LOOP(M_TILES, K_SPLITS, FITQ2_LD_T3, FITQ2_ST_T3, Fitq2KSupT3, 24u, FITQ2_DC_T3, 1); \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    FITQ2_KS_EPILOGUE(M_TILES, K_SPLITS, 0);                                                  \
    return;                                                                                   \
  }                                                                                           \
  if (cid == 2) {                                                                             \
    FITQ2_KS_EVAL_LOOP_LOWGRF(M_TILES, K_SPLITS, FITQ2_LD_T3, FITQ2_ST_T3, Fitq2KSupT3, 24u, FITQ2_DC_T3, 1); \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    FITQ2_KS_EPILOGUE(M_TILES, K_SPLITS, 0);                                                  \
    return;                                                                                   \
  }                                                                                           \
  if (cid == 3) {                                                                             \
    FITQ2_KS_EVAL_LOOP_LOWGRF(M_TILES, K_SPLITS, FITQ2_LD_T3P5, FITQ2_ST_T3P5, Fitq2KSupT3p5, 28u, FITQ2_DC_T3P5, 0); \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    FITQ2_KS_EPILOGUE(M_TILES, K_SPLITS, 0);                                                  \
    return;                                                                                   \
  }                                                                                           \
  {                                                                                           \
    Fitq2WinParams wp = fitq2_make_win_params_cid(cid, (uint)lane);                           \
    FITQ2_KS_EVAL_LOOP_LOWGRF(M_TILES, K_SPLITS, FITQ2_LD_GEN, FITQ2_ST_GEN, Fitq2KSupT3p5, tw_u32, FITQ2_DC_GEN, (cid != 3 && cid != 4)); \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    FITQ2_KS_EPILOGUE(M_TILES, K_SPLITS, 0);                                                  \
  }                                                                                           \
}

DEFINE_FITQ2_DPAS_KS_PAIR(k_muse_fitq2_dpas16_pair, -1, 2, 8)
DEFINE_FITQ2_DPAS_KS_PAIR(k_muse_fitq2_t3_dpas16_pair, 2, 2, 8)
DEFINE_FITQ2_DPAS_KS_PAIR(k_muse_fitq2_dpas32_pair, -1, 4, 8)
DEFINE_FITQ2_DPAS_KS_PAIR(k_muse_fitq2_t3_dpas32_pair, 2, 4, 8)
DEFINE_FITQ2_DPAS_KS_PAIR(k_muse_fitq2_t3_dpas64_pair, 2, 8, 8)

// Specialized (t3p5, t2) K-Split XMX DPAS pair (full U4 register-direct on both halves!)
#define DEFINE_FITQ2_T3P5_T2_DPAS_KS_PAIR(KNAME, M_TILES, K_SPLITS)                           \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles0, __global const float* s_eff0,                                \
    __global const uint* tiles1, __global const float* s_eff1,                                \
    __global const char* x_q8, __global const float2* x_ds,                                   \
    __global float* y_out,                                                                    \
    int M, int N0, int N1, int K_pad,                                                         \
    int dst_col_off0, int dst_col_off1, int dst_stride,                                       \
    int code_id0, int code_id1) {                                                             \
  (void)code_id0; (void)code_id1;                                                             \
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
  __global const uint* tiles = is_m0 ? tiles0 : tiles1;                                       \
  __global const float* s_eff = is_m0 ? s_eff0 : s_eff1;                                      \
  int m_rem = min(kMRows, M - m_base);                                                        \
  int lid = (int)get_local_id(0);                                                             \
  int sg = lid >> 4;                                                                          \
  int lane = lid & 15;                                                                        \
  uint tw_u32 = is_m0 ? 28u : 16u;                                                            \
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;                                  \
  __global const uint* rt = tiles + (size_t)tr * row_stride;                                  \
  __global const ushort* x_u16 = (__global const ushort*)x_q8;                                \
  size_t row_i16 = (size_t)(K_pad >> 1);                                                      \
  int n_ksup = K_pad >> 7;                                                                    \
  int m_max = M - 1;                                                                          \
  __local uint __attribute__((aligned(16))) s_w[K_SPLITS][224];                               \
  __local uint* sw = s_w[sg];                                                                 \
  __local float* s_red_f = (__local float*)s_w;                                               \
  int out_n = (tr << 4) + lane;                                                               \
  float sc = (out_n < N) ? s_eff[out_n] : 0.0f;                                               \
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f); \
  float8 acc4 = (float8)(0.0f), acc5 = (float8)(0.0f), acc6 = (float8)(0.0f), acc7 = (float8)(0.0f); \
  if (is_m0) {                                                                                \
    FITQ2_KS_EVAL_LOOP_U4(M_TILES, K_SPLITS, FITQ2_LD_T3P5, FITQ2_ST_T3P5, Fitq2KSupT3p5, 28u, FITQ2_DC_T3P5, 0); \
  } else {                                                                                    \
    FITQ2_KS_EVAL_LOOP_U4(M_TILES, K_SPLITS, FITQ2_LD_T2, FITQ2_ST_T2, Fitq2KSupT2, 16u, FITQ2_DC_T2, 1); \
  }                                                                                           \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  FITQ2_KS_EPILOGUE(M_TILES, K_SPLITS, 0);                                                    \
}

DEFINE_FITQ2_T3P5_T2_DPAS_KS_PAIR(k_muse_fitq2_t3p5_t2_dpas16_pair, 2, 8)
DEFINE_FITQ2_T3P5_T2_DPAS_KS_PAIR(k_muse_fitq2_t3p5_t2_dpas32_pair, 4, 8)
DEFINE_FITQ2_T3P5_T2_DPAS_KS_PAIR(k_muse_fitq2_t3p5_t2_dpas64_pair, 8, 8)

// ---------------------------------------------------------------------------
// 4. Legacy Shared-SLM XMX DPAS16/32 + NEW 128x64 Prefill XMX DPAS.8x8
//    128x64 prefill: bx=256 (16 subgroups = 4 M-groups x 4 N-tiles).
//    Each subgroup owns 32 M-rows (4 float8 accs = 32 GRFs) x 16 N-cols.
//    Weights are loaded ONCE per 128x64 tile (4x less DRAM vs dpas32_ks!)
//    into s_w[4][kTW*8] and shared across all 4 M-groups!
//    Grid: gx = ceil(N/64), gy = ceil(M/128), local = (256, 1, 1).
// ---------------------------------------------------------------------------

#define FITQ2_PREFILL_STORE8(ACC, M_OFF)                                                      \
  do {                                                                                        \
    float _a[8] = {(ACC).s0,(ACC).s1,(ACC).s2,(ACC).s3,(ACC).s4,(ACC).s5,(ACC).s6,(ACC).s7};  \
    for (int _i = 0; _i < 8 && ((M_OFF) + _i) < m_loc_rem; ++_i) {                            \
      size_t _idx = (size_t)(m_base + m_grp * 32 + (M_OFF) + _i) * (size_t)dst_stride         \
                    + (size_t)(dst_col_off + out_n);                                          \
      float _v = _a[_i] * sc;                                                                 \
      if (add_mode) y_out[_idx] += _v; else y_out[_idx] = _v;                                 \
    }                                                                                         \
  } while (0)

// Shared SOA subgroup-private decoded weight pack/load helpers are defined above FITQ2_KS_REDUCE_8.

#define DEFINE_FITQ2_DPAS128_PREFILL(KNAME, FIXED_CID)                                        \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles, __global const float* s_eff,                                  \
    __global const char* x_q8, __global const float2* x_ds,                                   \
    __global float* y_out,                                                                    \
    int M, int N, int K_pad,                                                                  \
    int dst_col_off, int dst_stride,                                                          \
    int code_id, int add_mode) {                                                              \
  int wg_x = (int)get_group_id(0);                                                            \
  int m_base = (int)get_group_id(1) * 128;                                                    \
  int tiles_r = (N + 15) >> 4;                                                                \
  if (m_base >= M) return;                                                                    \
  int m_rem = min(128, M - m_base);                                                           \
  int lid = (int)get_local_id(0);                                                             \
  int sg = lid >> 4;                                                                          \
  int lane = lid & 15;                                                                        \
  int n_grp = sg & 3;     /* 0..3 -> 4 N-tiles = 64 cols */                                   \
  int m_grp = sg >> 2;    /* 0..3 -> 4 M-quarters = 128 rows */                               \
  int tr = (wg_x << 2) + n_grp;                                                               \
  int valid_n = (tr < tiles_r);                                                               \
  int m_loc_rem = max(0, min(32, m_rem - m_grp * 32));                                        \
  int cid = (FIXED_CID >= 0) ? FIXED_CID : code_id;                                           \
  uint tw_u32 = (FIXED_CID == 2) ? 24u : ((FIXED_CID == 3) ? 28u : fitq2_tile_words(cid));    \
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;                                  \
  __global const uint* rt = valid_n ? (tiles + (size_t)tr * row_stride) : 0;                  \
  __global const uint* x_u32 = (__global const uint*)x_q8;                                    \
  int n_ksup = K_pad >> 7;                                                                    \
  int row_stride_u32 = K_pad >> 2;                                                            \
  float bias = (FIXED_CID == 3) ? 0.0f : ((cid == 3 || cid == 4) ? 0.0f : FITQ2_SYAV_BIAS_I8); \
                                                                                              \
  /* 16 KiB A + 1 KiB x_ds + 3.5 KiB raw B + 8 KiB pre-decoded i8 B = 28.5 KiB SLM! */        \
  __local short __attribute__((aligned(16))) s_xq[128][64];                                   \
  __local float2 s_xds[128];                                                                  \
  __local uint __attribute__((aligned(16))) s_w[4][(FIXED_CID == 2) ? 192 : 224];             \
  __local uint __attribute__((aligned(16))) s_wdec[4][512];                                   \
  __local uint* sw = s_w[n_grp];                                                              \
  __local uint* sw_dec = s_wdec[n_grp];                                                       \
                                                                                              \
  Fitq2WinParams wp = (FIXED_CID == 2) ? fitq2_make_win_params(12u, 24u, 32u, (uint)lane)     \
                    : (FIXED_CID == 3) ? fitq2_make_win_params(6u, 12u, 24u, (uint)lane)      \
                                       : fitq2_make_win_params_cid(cid, (uint)lane);          \
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f); \
  size_t ks_u32 = 8u * (size_t)tw_u32;                                                        \
                                                                                              \
  __attribute__((opencl_unroll_hint(1)))                                                      \
  for (int ks = 0; ks < n_ksup; ++ks) {                                                       \
    /* Cooperative 128x128 int8 (= 1024 uint4) load: 256 thr x 4 uint4 each! */               \
    int ks_u32_col = ks << 5;                                                                 \
    _Pragma("unroll")                                                                         \
    for (int step = 0; step < 4; ++step) {                                                    \
      int idx = lid + step * 256;                                                             \
      int mr = idx >> 3;                                                                      \
      int u4 = idx & 7;                                                                       \
      uint4 v = (mr < m_rem)                                                                  \
          ? *((__global const uint4*)(x_u32 + (size_t)(m_base + mr) * (size_t)row_stride_u32 + ks_u32_col + (u4 << 2))) \
          : (uint4)(0u);                                                                      \
      ((__local uint4*)s_xq[mr])[u4] = v;                                                     \
    }                                                                                         \
    if (lid < 128) {                                                                          \
      s_xds[lid] = (lid < m_rem)                                                              \
          ? x_ds[(size_t)(m_base + lid) * (size_t)n_ksup + (size_t)ks]                        \
          : (float2)(0.0f, 0.0f);                                                             \
    }                                                                                         \
    /* m_grp == 0 loads compressed weights; ALL 4 m_grps decode 1 c-chunk each in parallel (4x decode!). */ \
    if (m_grp == 0 && valid_n) {                                                              \
      __global const uint* wp_g = rt + (size_t)ks * ks_u32;                                   \
      if (FIXED_CID == 2) {                                                                   \
        fitq2_store_ksup_t3(sw, fitq2_load_ksup_t3(wp_g, lane), lane);                        \
      } else if (FIXED_CID == 3) {                                                            \
        fitq2_store_ksup_t3p5(sw, fitq2_load_ksup_t3p5(wp_g, lane), lane);                    \
      } else {                                                                                \
        fitq2_store_ksup_gen(sw, fitq2_load_ksup_gen(wp_g, cid, lane), cid, lane);            \
      }                                                                                       \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    if (valid_n) {                                                                            \
      __local const uint* ta = sw + (size_t)(2 * m_grp) * (size_t)tw_u32;                     \
      uint4 lo = (FIXED_CID == 2) ? fitq2_dec16_t3_slm(ta, (uint)lane)                        \
               : (FIXED_CID == 3) ? fitq2_dec16_t3p5_slm(ta, (uint)lane)                      \
                                  : fitq2_dec16_gen_slm(ta, cid, wp, (uint)lane);             \
      uint4 hi = (FIXED_CID == 2) ? fitq2_dec16_t3_slm(ta + tw_u32, (uint)lane)               \
               : (FIXED_CID == 3) ? fitq2_dec16_t3p5_slm(ta + tw_u32, (uint)lane)             \
                                  : fitq2_dec16_gen_slm(ta + tw_u32, cid, wp, (uint)lane);    \
      FITQ2_STORE_DEC8_SOA(sw_dec, m_grp, lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w, lane); \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
                                                                                              \
    if (valid_n && m_loc_rem > 0) {                                                           \
      int mb = m_grp * 32;                                                                    \
      if (FIXED_CID >= 0) {                                                                   \
        int8 isum0 = (int8)(0), isum1 = (int8)(0);                                            \
        __attribute__((opencl_unroll_hint(1)))                                                \
        for (int c = 0; c < 4; ++c) {                                                         \
          int8 b = FITQ2_LOAD_DEC8_SOA(sw_dec, c, lane);                                      \
          int ko = (c << 4) + lane;                                                           \
          short8 a0 = (short8)(s_xq[mb+0][ko], s_xq[mb+1][ko], s_xq[mb+2][ko], s_xq[mb+3][ko],  \
                               s_xq[mb+4][ko], s_xq[mb+5][ko], s_xq[mb+6][ko], s_xq[mb+7][ko]); \
          isum0 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b, isum0);                         \
          if (m_loc_rem > 8) {                                                                \
            short8 a1 = (short8)(s_xq[mb+8][ko],  s_xq[mb+9][ko],  s_xq[mb+10][ko], s_xq[mb+11][ko], \
                                 s_xq[mb+12][ko], s_xq[mb+13][ko], s_xq[mb+14][ko], s_xq[mb+15][ko]); \
            isum1 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b, isum1);                       \
          }                                                                                   \
        }                                                                                     \
        float8 d0 = (float8)(s_xds[mb+0].x, s_xds[mb+1].x, s_xds[mb+2].x, s_xds[mb+3].x,      \
                             s_xds[mb+4].x, s_xds[mb+5].x, s_xds[mb+6].x, s_xds[mb+7].x);     \
        acc0 = fma(d0, convert_float8(isum0), acc0);                                          \
        if (bias != 0.0f) {                                                                   \
          float8 y0 = (float8)(s_xds[mb+0].y, s_xds[mb+1].y, s_xds[mb+2].y, s_xds[mb+3].y,    \
                               s_xds[mb+4].y, s_xds[mb+5].y, s_xds[mb+6].y, s_xds[mb+7].y);   \
          acc0 = fma((float8)(bias), y0, acc0);                                               \
        }                                                                                     \
        if (m_loc_rem > 8) {                                                                  \
          float8 d1 = (float8)(s_xds[mb+8].x,  s_xds[mb+9].x,  s_xds[mb+10].x, s_xds[mb+11].x,\
                               s_xds[mb+12].x, s_xds[mb+13].x, s_xds[mb+14].x, s_xds[mb+15].x);\
          acc1 = fma(d1, convert_float8(isum1), acc1);                                        \
          if (bias != 0.0f) {                                                                 \
            float8 y1 = (float8)(s_xds[mb+8].y,  s_xds[mb+9].y,  s_xds[mb+10].y, s_xds[mb+11].y,\
                                 s_xds[mb+12].y, s_xds[mb+13].y, s_xds[mb+14].y, s_xds[mb+15].y);\
            acc1 = fma((float8)(bias), y1, acc1);                                             \
          }                                                                                   \
        }                                                                                     \
        if (m_loc_rem > 16) {                                                                 \
          int8 isum2 = (int8)(0), isum3 = (int8)(0);                                          \
          __attribute__((opencl_unroll_hint(1)))                                              \
          for (int c = 0; c < 4; ++c) {                                                       \
            int8 b = FITQ2_LOAD_DEC8_SOA(sw_dec, c, lane);                                    \
            int ko = (c << 4) + lane;                                                         \
            short8 a2 = (short8)(s_xq[mb+16][ko], s_xq[mb+17][ko], s_xq[mb+18][ko], s_xq[mb+19][ko], \
                                 s_xq[mb+20][ko], s_xq[mb+21][ko], s_xq[mb+22][ko], s_xq[mb+23][ko]); \
            isum2 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b, isum2);                       \
            if (m_loc_rem > 24) {                                                             \
              short8 a3 = (short8)(s_xq[mb+24][ko], s_xq[mb+25][ko], s_xq[mb+26][ko], s_xq[mb+27][ko], \
                                   s_xq[mb+28][ko], s_xq[mb+29][ko], s_xq[mb+30][ko], s_xq[mb+31][ko]); \
              isum3 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b, isum3);                     \
            }                                                                                 \
          }                                                                                   \
          float8 d2 = (float8)(s_xds[mb+16].x, s_xds[mb+17].x, s_xds[mb+18].x, s_xds[mb+19].x,\
                               s_xds[mb+20].x, s_xds[mb+21].x, s_xds[mb+22].x, s_xds[mb+23].x);\
          acc2 = fma(d2, convert_float8(isum2), acc2);                                        \
          if (bias != 0.0f) {                                                                 \
            float8 y2 = (float8)(s_xds[mb+16].y, s_xds[mb+17].y, s_xds[mb+18].y, s_xds[mb+19].y,\
                                 s_xds[mb+20].y, s_xds[mb+21].y, s_xds[mb+22].y, s_xds[mb+23].y);\
            acc2 = fma((float8)(bias), y2, acc2);                                             \
          }                                                                                   \
          if (m_loc_rem > 24) {                                                               \
            float8 d3 = (float8)(s_xds[mb+24].x, s_xds[mb+25].x, s_xds[mb+26].x, s_xds[mb+27].x,\
                                 s_xds[mb+28].x, s_xds[mb+29].x, s_xds[mb+30].x, s_xds[mb+31].x);\
            acc3 = fma(d3, convert_float8(isum3), acc3);                                      \
            if (bias != 0.0f) {                                                               \
              float8 y3 = (float8)(s_xds[mb+24].y, s_xds[mb+25].y, s_xds[mb+26].y, s_xds[mb+27].y,\
                                   s_xds[mb+28].y, s_xds[mb+29].y, s_xds[mb+30].y, s_xds[mb+31].y);\
              acc3 = fma((float8)(bias), y3, acc3);                                           \
            }                                                                                 \
          }                                                                                   \
        }                                                                                     \
      } else {                                                                                \
        __attribute__((opencl_unroll_hint(1)))                                                \
        for (int c = 0; c < 4; ++c) {                                                         \
          int8 b = FITQ2_LOAD_DEC8_SOA(sw_dec, c, lane);                                      \
          int ko = (c << 4) + lane;                                                           \
          short8 a0 = (short8)(s_xq[mb+0][ko], s_xq[mb+1][ko], s_xq[mb+2][ko], s_xq[mb+3][ko],  \
                               s_xq[mb+4][ko], s_xq[mb+5][ko], s_xq[mb+6][ko], s_xq[mb+7][ko]); \
          acc0 = fma((float8)(s_xds[mb+0].x, s_xds[mb+1].x, s_xds[mb+2].x, s_xds[mb+3].x,     \
                              s_xds[mb+4].x, s_xds[mb+5].x, s_xds[mb+6].x, s_xds[mb+7].x),    \
                     convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a0, b, (int8)(0))), acc0); \
          if (m_loc_rem > 8) {                                                                \
            short8 a1 = (short8)(s_xq[mb+8][ko],  s_xq[mb+9][ko],  s_xq[mb+10][ko], s_xq[mb+11][ko], \
                                 s_xq[mb+12][ko], s_xq[mb+13][ko], s_xq[mb+14][ko], s_xq[mb+15][ko]); \
            acc1 = fma((float8)(s_xds[mb+8].x,  s_xds[mb+9].x,  s_xds[mb+10].x, s_xds[mb+11].x, \
                                s_xds[mb+12].x, s_xds[mb+13].x, s_xds[mb+14].x, s_xds[mb+15].x), \
                       convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a1, b, (int8)(0))), acc1); \
          }                                                                                   \
          if (m_loc_rem > 16) {                                                               \
            short8 a2 = (short8)(s_xq[mb+16][ko], s_xq[mb+17][ko], s_xq[mb+18][ko], s_xq[mb+19][ko], \
                                 s_xq[mb+20][ko], s_xq[mb+21][ko], s_xq[mb+22][ko], s_xq[mb+23][ko]); \
            acc2 = fma((float8)(s_xds[mb+16].x, s_xds[mb+17].x, s_xds[mb+18].x, s_xds[mb+19].x, \
                                s_xds[mb+20].x, s_xds[mb+21].x, s_xds[mb+22].x, s_xds[mb+23].x), \
                       convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a2, b, (int8)(0))), acc2); \
          }                                                                                   \
          if (m_loc_rem > 24) {                                                               \
            short8 a3 = (short8)(s_xq[mb+24][ko], s_xq[mb+25][ko], s_xq[mb+26][ko], s_xq[mb+27][ko], \
                                 s_xq[mb+28][ko], s_xq[mb+29][ko], s_xq[mb+30][ko], s_xq[mb+31][ko]); \
            acc3 = fma((float8)(s_xds[mb+24].x, s_xds[mb+25].x, s_xds[mb+26].x, s_xds[mb+27].x, \
                                s_xds[mb+28].x, s_xds[mb+29].x, s_xds[mb+30].x, s_xds[mb+31].x), \
                       convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(a3, b, (int8)(0))), acc3); \
          }                                                                                   \
        }                                                                                     \
        if (bias != 0.0f) {                                                                   \
          acc0 = fma((float8)(bias), (float8)(s_xds[mb+0].y, s_xds[mb+1].y, s_xds[mb+2].y, s_xds[mb+3].y, \
                                              s_xds[mb+4].y, s_xds[mb+5].y, s_xds[mb+6].y, s_xds[mb+7].y), acc0); \
          if (m_loc_rem > 8)                                                                  \
            acc1 = fma((float8)(bias), (float8)(s_xds[mb+8].y, s_xds[mb+9].y, s_xds[mb+10].y, s_xds[mb+11].y, \
                                                s_xds[mb+12].y, s_xds[mb+13].y, s_xds[mb+14].y, s_xds[mb+15].y), acc1); \
          if (m_loc_rem > 16)                                                                 \
            acc2 = fma((float8)(bias), (float8)(s_xds[mb+16].y, s_xds[mb+17].y, s_xds[mb+18].y, s_xds[mb+19].y, \
                                                s_xds[mb+20].y, s_xds[mb+21].y, s_xds[mb+22].y, s_xds[mb+23].y), acc2); \
          if (m_loc_rem > 24)                                                                 \
            acc3 = fma((float8)(bias), (float8)(s_xds[mb+24].y, s_xds[mb+25].y, s_xds[mb+26].y, s_xds[mb+27].y, \
                                                s_xds[mb+28].y, s_xds[mb+29].y, s_xds[mb+30].y, s_xds[mb+31].y), acc3); \
        }                                                                                     \
      }                                                                                       \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
  }                                                                                           \
  if (valid_n && m_loc_rem > 0) {                                                             \
    int out_n = (tr << 4) + lane;                                                             \
    if (out_n < N) {                                                                          \
      float sc = s_eff[out_n];                                                                \
      FITQ2_PREFILL_STORE8(acc0, 0);                                                          \
      if (m_loc_rem > 8) FITQ2_PREFILL_STORE8(acc1, 8);                                       \
      if (m_loc_rem > 16) FITQ2_PREFILL_STORE8(acc2, 16);                                     \
      if (m_loc_rem > 24) FITQ2_PREFILL_STORE8(acc3, 24);                                     \
    }                                                                                         \
  }                                                                                           \
}

DEFINE_FITQ2_DPAS128_PREFILL(k_muse_fitq2_t3_dpas128_prefill, 2)
DEFINE_FITQ2_DPAS128_PREFILL(k_muse_fitq2_t3p5_dpas128_prefill, 3)
DEFINE_FITQ2_DPAS128_PREFILL(k_muse_fitq2_dpas128_prefill, -1)

// 4b. High-Occupancy 64x64 INT8 SLM XMX DPAS (bx=256 = 4 M-quarters of 16 rows x 4 N-tiles).
//     - Only 16 GRFs of accumulators (acc0, acc1) -> GRF=128, 0 B spill, 3 WGs/Xe-core!
//     - Compact 20 KiB SLM (<= 32 KiB Xe2 occupancy cliff!) + 4-way parallel decode (m_grp = c).
//     - Grid: gx = ceil(N / 64), gy = ceil(M / 64); local = (256, 1, 1). SLM = 20 KiB.
#define DEFINE_FITQ2_DPAS64_SLM(KNAME, TW_U32, KSUP_W, KSUP_T, LD_FN, ST_FN, DEC_FN, HAS_BIAS) \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles, __global const float* s_eff,                                  \
    __global const char* x_q8, __global const float2* x_ds,                                   \
    __global float* y_out,                                                                    \
    int M, int N, int K_pad,                                                                  \
    int dst_col_off, int dst_stride,                                                          \
    int code_id, int add_mode) {                                                              \
  (void)code_id;                                                                              \
  int wg_x = (int)get_group_id(0);                                                            \
  int m_base = (int)get_group_id(1) * 64;                                                     \
  int tiles_r = (N + 15) >> 4;                                                                \
  if (m_base >= M) return;                                                                    \
  int m_rem = min(64, M - m_base);                                                            \
  int lid = (int)get_local_id(0);                                                             \
  int sg = lid >> 4;                                                                          \
  int lane = lid & 15;                                                                        \
  int n_grp = sg & 3;                                                                         \
  int m_grp = sg >> 2;                                                                        \
  int mb = m_grp * 16;                                                                        \
  int tr = (wg_x << 2) + n_grp;                                                               \
  int valid_n = (tr < tiles_r);                                                               \
  int m_loc_rem = max(0, min(16, m_rem - mb));                                                \
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)(TW_U32);                                \
  __global const uint* rt = valid_n ? (tiles + (size_t)tr * row_stride) : 0;                  \
  __global const uint* x_u32 = (__global const uint*)x_q8;                                    \
  int n_ksup = K_pad >> 7;                                                                    \
  int row_stride_u32 = K_pad >> 2;                                                            \
                                                                                              \
  __local short __attribute__((aligned(16))) s_xq[64][64];                                    \
  __local float2 s_xds[64];                                                                   \
  __local uint __attribute__((aligned(16))) s_w[4][KSUP_W];                                   \
  __local uint __attribute__((aligned(16))) s_wdec[4][512];                                   \
  __local uint* sw = s_w[n_grp];                                                              \
  __local uint* sw_dec = s_wdec[n_grp];                                                       \
                                                                                              \
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);                                        \
  if (n_ksup > 0) {                                                                           \
    KSUP_T next_w;                                                                            \
    if (m_grp == 0 && valid_n) next_w = LD_FN(rt, lane);                                      \
    int r_t0 = lid >> 3;                                                                      \
    int u4 = lid & 7;                                                                         \
    __attribute__((opencl_unroll_hint(1)))                                                    \
    for (int ks = 0; ks < n_ksup; ++ks) {                                                     \
      int ks_u32_col = ks << 5;                                                               \
      ((__local uint4*)s_xq[r_t0])[u4] = (r_t0 < m_rem)                                       \
          ? *((__global const uint4*)(x_u32 + (size_t)(m_base + r_t0) * (size_t)row_stride_u32 + ks_u32_col + (u4 << 2))) \
          : (uint4)(0u);                                                                      \
      ((__local uint4*)s_xq[r_t0 + 32])[u4] = ((r_t0 + 32) < m_rem)                           \
          ? *((__global const uint4*)(x_u32 + (size_t)(m_base + r_t0 + 32) * (size_t)row_stride_u32 + ks_u32_col + (u4 << 2))) \
          : (uint4)(0u);                                                                      \
      if (lid < 64) {                                                                         \
        s_xds[lid] = (lid < m_rem)                                                            \
            ? x_ds[(size_t)(m_base + lid) * (size_t)n_ksup + (size_t)ks]                      \
            : (float2)(0.0f, 0.0f);                                                           \
      }                                                                                       \
      if (m_grp == 0 && valid_n) {                                                            \
        ST_FN(sw, next_w, lane);                                                              \
        if (ks + 1 < n_ksup) next_w = LD_FN(rt + (size_t)(ks + 1) * (size_t)(KSUP_W), lane);  \
      }                                                                                       \
      barrier(CLK_LOCAL_MEM_FENCE);                                                           \
      if (valid_n) {                                                                          \
        __local const uint* ta = sw + (size_t)(2 * m_grp) * (size_t)(TW_U32);                 \
        uint4 lo = DEC_FN(ta, (uint)lane);                                                    \
        uint4 hi = DEC_FN(ta + (TW_U32), (uint)lane);                                         \
        FITQ2_STORE_DEC8_SOA(sw_dec, m_grp, lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w, lane); \
      }                                                                                       \
      barrier(CLK_LOCAL_MEM_FENCE);                                                           \
      if (valid_n && m_loc_rem > 0) {                                                         \
        int8 isum0 = (int8)(0), isum1 = (int8)(0);                                            \
        __attribute__((opencl_unroll_hint(1)))                                                \
        for (int c = 0; c < 4; ++c) {                                                         \
          int8 b = FITQ2_LOAD_DEC8_SOA(sw_dec, c, lane);                                      \
          int ko = (c << 4) + lane;                                                           \
          isum0 = intel_sub_group_i8_i8_matrix_mad_k32(FITQ2_SLM_A8(s_xq, mb + 0, ko), b, isum0); \
          if (m_loc_rem > 8) {                                                                \
            isum1 = intel_sub_group_i8_i8_matrix_mad_k32(FITQ2_SLM_A8(s_xq, mb + 8, ko), b, isum1); \
          }                                                                                   \
        }                                                                                     \
        FITQ2_SLM_SCALE_ACC(acc0, isum0, s_xds, mb + 0, HAS_BIAS);                            \
        if (m_loc_rem > 8) FITQ2_SLM_SCALE_ACC(acc1, isum1, s_xds, mb + 8, HAS_BIAS);         \
      }                                                                                       \
      barrier(CLK_LOCAL_MEM_FENCE);                                                           \
    }                                                                                         \
  }                                                                                           \
  if (valid_n && m_loc_rem > 0) {                                                             \
    int out_n = (tr << 4) + lane;                                                             \
    if (out_n < N) {                                                                          \
      float sc = s_eff[out_n];                                                                \
      float a0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7}; \
      for (int i = 0; i < 8 && i < m_loc_rem; ++i) {                                          \
        size_t idx = (size_t)(m_base + mb + i) * (size_t)dst_stride + (size_t)(dst_col_off + out_n); \
        float v = a0[i] * sc;                                                                 \
        if (add_mode) y_out[idx] += v; else y_out[idx] = v;                                   \
      }                                                                                       \
      if (m_loc_rem > 8) {                                                                    \
        float a1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7}; \
        for (int i = 0; i < 8 && (8 + i) < m_loc_rem; ++i) {                                  \
          size_t idx = (size_t)(m_base + mb + 8 + i) * (size_t)dst_stride + (size_t)(dst_col_off + out_n); \
          float v = a1[i] * sc;                                                               \
          if (add_mode) y_out[idx] += v; else y_out[idx] = v;                                 \
        }                                                                                     \
      }                                                                                       \
    }                                                                                         \
  }                                                                                           \
}

DEFINE_FITQ2_DPAS64_SLM(k_muse_fitq2_t3_dpas64_slm,
    24u, 192, Fitq2KSupT3, fitq2_load_ksup_t3, fitq2_store_ksup_t3, fitq2_dec16_t3_slm, 1)
DEFINE_FITQ2_DPAS64_SLM(k_muse_fitq2_t3p5_dpas64_slm,
    28u, 224, Fitq2KSupT3p5, fitq2_load_ksup_t3p5, fitq2_store_ksup_t3p5, fitq2_dec16_t3p5_slm, 0)

// ---------------------------------------------------------------------------
// 5. Fused SwiGLU + FITQ2 had128 prep_x (fallback for LoRA / t3p5 down)
//    Grid: gx = ceil((H_pad/128) / 8), gy = M; local = (128, 1, 1).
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
  fitq2_fwht128_quant_store_sg16(v, suh_bits != 0, x_q8, x_ds, m, blk, H_pad, lane);
}

// ---------------------------------------------------------------------------
// 6. Fused t3 MLP gate + up + SwiGLU + mlp_down suh + FWHT-128 + quant
//    Eliminates [M, 2*H] FP32 DRAM round-trip & separate swiglu_prep_x!
//    - m1:  local=128 (8 sg = 8 N-tiles = 128 cols), Grid: (H/128, 1, 1)
//    - m16: local=128 (8 sg = 8 N-tiles = 128 cols), Grid: (H/128, ceil(M/16), 1)
//    - m32: local=256 (16 sg = 2 M-halves x 8 N-tiles), Grid: (H/128, ceil(M/32), 1)
// ---------------------------------------------------------------------------

#define DEFINE_FITQ2_MLP_GU_SWIGLU_M1(KNAME, TW_U32, KSUP_WORDS, KSUP_T, LD_FN, ST_FN, DEC_FN, HAS_BIAS) \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles_g, __global const float* s_eff_g,                              \
    __global const uint* tiles_u, __global const float* s_eff_u,                              \
    __global const char* x_q8, __global const float2* x_ds,                                   \
    __global const uchar* suh_bits_dn,                                                        \
    __global char* x_q8_dn, __global float2* x_ds_dn,                                         \
    int M, int H, int K_pad) {                                                                \
  (void)M;                                                                                    \
  int blk = (int)get_group_id(0);                                                             \
  if ((blk << 7) >= H) return;                                                                \
  int lid = (int)get_local_id(0);                                                             \
  int sg = lid >> 4;                                                                          \
  int lane = lid & 15;                                                                        \
  int tr = (blk << 3) + sg;                                                                   \
  int n_ksup = K_pad >> 7;                                                                    \
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)(TW_U32);                                \
  __global const uint* tg = tiles_g + (size_t)tr * row_stride;                                \
  __global const uint* tu = tiles_u + (size_t)tr * row_stride;                                \
  __global const ushort* x_u16 = (__global const ushort*)x_q8;                                \
  __local uint __attribute__((aligned(16))) s_w[8][KSUP_WORDS];                               \
  __local uint* sw = s_w[sg];                                                                 \
                                                                                              \
  float accG = 0.0f, accU = 0.0f, bias_sum = 0.0f;                                            \
  if (n_ksup > 0) {                                                                           \
    KSUP_T next_g = LD_FN(tg, lane);                                                          \
    __attribute__((opencl_unroll_hint(1)))                                                    \
    for (int ks = 0; ks < n_ksup; ++ks) {                                                     \
      ST_FN(sw, next_g, lane);                                                                \
      KSUP_T pf_u = LD_FN(tu + (size_t)ks * (size_t)(KSUP_WORDS), lane);                      \
      float2 ds = x_ds[ks];                                                                   \
      short4 ax = as_short4(intel_sub_group_block_read_us4(x_u16 + (ks << 6)));               \
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                 \
      int ig = 0;                                                                             \
      FITQ2_M1_EVAL_SLM(sw, TW_U32, ax, DEC_FN, ig);                                          \
      accG = fma(ds.x, (float)ig, accG);                                                      \
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                 \
      ST_FN(sw, pf_u, lane);                                                                  \
      if (ks + 1 < n_ksup) next_g = LD_FN(tg + (size_t)(ks + 1) * (size_t)(KSUP_WORDS), lane);\
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                 \
      int iu = 0;                                                                             \
      FITQ2_M1_EVAL_SLM(sw, TW_U32, ax, DEC_FN, iu);                                          \
      accU = fma(ds.x, (float)iu, accU);                                                      \
      if (HAS_BIAS) bias_sum += ds.y;                                                         \
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                 \
    }                                                                                         \
    if (HAS_BIAS) {                                                                           \
      accG = fma(FITQ2_SYAV_BIAS_I8, bias_sum, accG);                                         \
      accU = fma(FITQ2_SYAV_BIAS_I8, bias_sum, accU);                                         \
    }                                                                                         \
  }                                                                                           \
                                                                                              \
  int out_c = (blk << 7) + (sg << 4) + lane;                                                  \
  float g = accG * s_eff_g[out_c];                                                            \
  float u = accU * s_eff_u[out_c];                                                            \
  float val = (g / (1.0f + native_exp(-g))) * u;                                              \
  if (suh_bits_dn != 0) val *= fitq2_sign_at(suh_bits_dn, out_c);                             \
                                                                                              \
  __local float sH[128];                                                                      \
  sH[(sg << 4) + lane] = val;                                                                 \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  if (sg == 0) {                                                                              \
    float v[8];                                                                               \
    int c0 = lane << 3;                                                                       \
    _Pragma("unroll")                                                                         \
    for (int i = 0; i < 8; ++i) v[i] = sH[c0 + i];                                            \
    fitq2_fwht128_quant_store_sg16(v, suh_bits_dn != 0, x_q8_dn, x_ds_dn, 0, blk, H, lane);   \
  }                                                                                           \
}

DEFINE_FITQ2_MLP_GU_SWIGLU_M1(k_muse_fitq2_t3_mlp_gu_swiglu_m1,
    24u, 192, Fitq2KSupT3, fitq2_load_ksup_t3, fitq2_store_ksup_t3, FITQ2_DC_T3, 1)
DEFINE_FITQ2_MLP_GU_SWIGLU_M1(k_muse_fitq2_t3p5_mlp_gu_swiglu_m1,
    28u, 224, Fitq2KSupT3p5, fitq2_load_ksup_t3p5, fitq2_store_ksup_t3p5, FITQ2_DC_T3P5, 0)

// Fused FITQ2 (t3 / t3p5) INT8 MLP for M=16 (M_TILES=2), M=32 (M_TILES=4), M=64 (M_TILES=8):
// - local=256 (16 sg = 2 GU-halves x 8 N-tiles): gu_grp=0 computes Gate, gu_grp=1 computes Up.
// - ZERO duplicate weight decode (2x fewer trellis decodes!) & ZERO WG barriers in the K loop!
// - Reads L2-resident x_q8 directly via block_read_us4 (FITQ2_KS_MTILE_U4), eliminating s_xq
//   (16 KiB SLM total, 0 B spill on all; IGC picks 256 registers).
// - Epilogue overlays sG[16][128]+sU[16][128] (16 KiB) in M_TILES/2 passes of 16 rows.
#define DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_GU256(KNAME, M_TILES, TW, KSUP_W, KSUP_T, LD_FN, ST_FN, DEC_FN, BIAS_I8, SW_W) \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles_g, __global const float* s_eff_g,                              \
    __global const uint* tiles_u, __global const float* s_eff_u,                              \
    __global const char* x_q8, __global const float2* x_ds,                                   \
    __global const uchar* suh_bits_dn,                                                        \
    __global char* x_q8_dn, __global float2* x_ds_dn,                                         \
    int M, int H, int K_pad) {                                                                \
  const int kMRows = (M_TILES) * 8;                                                           \
  const int kPasses = (M_TILES) >> 1;                                                         \
  int blk = (int)get_group_id(0);                                                             \
  int m_base = (int)get_group_id(1) * kMRows;                                                 \
  if (m_base >= M || (blk << 7) >= H) return;                                                 \
  int lid = (int)get_local_id(0);                                                             \
  int sg = lid >> 4;                                                                          \
  int lane = lid & 15;                                                                        \
  int n_grp = sg & 7;                                                                         \
  int gu_grp = sg >> 3;                                                                       \
  int m_rem = min(kMRows, M - m_base);                                                        \
  int m_max = M - 1;                                                                          \
  int tr = (blk << 3) + n_grp;                                                                \
  int n_ksup = K_pad >> 7;                                                                    \
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)(TW);                                    \
  __global const uint* t_mine = (gu_grp == 0 ? tiles_g : tiles_u) + (size_t)tr * row_stride;  \
  __global const ushort* x_u16 = (__global const ushort*)x_q8;                                \
  size_t row_i16 = (size_t)(K_pad >> 1);                                                      \
                                                                                              \
  __local union {                                                                             \
    uint s_w[16][SW_W];                                                                       \
    struct {                                                                                  \
      float sG[16][128];                                                                      \
      float sU[16][128];                                                                      \
    } epi;                                                                                    \
  } __attribute__((aligned(16))) sm;                                                          \
  __local uint* sw = sm.s_w[sg];                                                              \
                                                                                              \
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f); \
  float8 acc4 = (float8)(0.0f), acc5 = (float8)(0.0f), acc6 = (float8)(0.0f), acc7 = (float8)(0.0f); \
  if (n_ksup > 0) {                                                                           \
    FITQ2_FETCH_BEGIN(KSUP_T, LD_FN, t_mine, (size_t)(KSUP_W), 0, 1)                          \
    __attribute__((opencl_unroll_hint(1)))                                                    \
    for (int ks = 0; ks < n_ksup; ++ks) {                                                     \
      ST_FN(sw, _next);                                                                       \
      FITQ2_FETCH_ADVANCE(LD_FN, t_mine, (size_t)(KSUP_W), ks, 1);                            \
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                 \
      int8 _b0 = as_int8((uint8)(DEC_FN(sw + 0u * (size_t)(TW), (uint)lane), DEC_FN(sw + 1u * (size_t)(TW), (uint)lane))); \
      int8 _b1 = as_int8((uint8)(DEC_FN(sw + 2u * (size_t)(TW), (uint)lane), DEC_FN(sw + 3u * (size_t)(TW), (uint)lane))); \
      int8 _b2 = as_int8((uint8)(DEC_FN(sw + 4u * (size_t)(TW), (uint)lane), DEC_FN(sw + 5u * (size_t)(TW), (uint)lane))); \
      int8 _b3 = as_int8((uint8)(DEC_FN(sw + 6u * (size_t)(TW), (uint)lane), DEC_FN(sw + 7u * (size_t)(TW), (uint)lane))); \
      FITQ2_KS_MTILE_U4(0, acc0, BIAS_I8);                                                    \
      if (m_rem >  8) FITQ2_KS_MTILE_U4( 8, acc1, BIAS_I8);                                   \
      if ((M_TILES) >= 4 && m_rem > 16) FITQ2_KS_MTILE_U4(16, acc2, BIAS_I8);                 \
      if ((M_TILES) >= 4 && m_rem > 24) FITQ2_KS_MTILE_U4(24, acc3, BIAS_I8);                 \
      if ((M_TILES) >= 8 && m_rem > 32) FITQ2_KS_MTILE_U4(32, acc4, BIAS_I8);                 \
      if ((M_TILES) >= 8 && m_rem > 40) FITQ2_KS_MTILE_U4(40, acc5, BIAS_I8);                 \
      if ((M_TILES) >= 8 && m_rem > 48) FITQ2_KS_MTILE_U4(48, acc6, BIAS_I8);                 \
      if ((M_TILES) >= 8 && m_rem > 56) FITQ2_KS_MTILE_U4(56, acc7, BIAS_I8);                 \
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                 \
    }                                                                                         \
  }                                                                                           \
                                                                                              \
  /* Epilogue: kPasses passes of 16 rows reusing sm.epi (16 KiB), all 16 sg active. */        \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  int out_c = (blk << 7) + (n_grp << 4) + lane;                                               \
  float my_sc = (gu_grp == 0) ? s_eff_g[out_c] : (s_eff_u[out_c] * ((suh_bits_dn != 0) ? fitq2_sign_at(suh_bits_dn, out_c) : 1.0f)); \
  int loc_c = (n_grp << 4) + lane;                                                            \
  __attribute__((opencl_unroll_hint(1)))                                                      \
  for (int pass = 0; pass < kPasses; ++pass) {                                                \
    int r_base = pass << 4;                                                                   \
    if (r_base < m_rem) {                                                                     \
      __local float (*s_dst)[128] = (gu_grp == 0) ? sm.epi.sG : sm.epi.sU;                    \
      float8 a0 = (pass == 0) ? acc0 : ((pass == 1) ? acc2 : ((pass == 2) ? acc4 : acc6));    \
      float av0[8] = {a0.s0, a0.s1, a0.s2, a0.s3, a0.s4, a0.s5, a0.s6, a0.s7};                \
      for (int r = 0; r < 8 && (r_base + r) < m_rem; ++r) {                                   \
        float v = av0[r] * my_sc;                                                             \
        if (gu_grp == 0) v = v / (1.0f + native_exp(-v));                                     \
        s_dst[r][loc_c] = v;                                                                  \
      }                                                                                       \
      if (r_base + 8 < m_rem) {                                                               \
        float8 a1 = (pass == 0) ? acc1 : ((pass == 1) ? acc3 : ((pass == 2) ? acc5 : acc7));  \
        float av1[8] = {a1.s0, a1.s1, a1.s2, a1.s3, a1.s4, a1.s5, a1.s6, a1.s7};              \
        for (int r = 0; r < 8 && (r_base + 8 + r) < m_rem; ++r) {                             \
          float v = av1[r] * my_sc;                                                           \
          if (gu_grp == 0) v = v / (1.0f + native_exp(-v));                                   \
          s_dst[8 + r][loc_c] = v;                                                            \
        }                                                                                     \
      }                                                                                       \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    int gm = m_base + r_base + sg;                                                            \
    if (gm < M) {                                                                             \
      float v[8];                                                                             \
      int c0 = lane << 3;                                                                     \
      _Pragma("unroll")                                                                       \
      for (int i = 0; i < 8; ++i) v[i] = sm.epi.sG[sg][c0 + i] * sm.epi.sU[sg][c0 + i];       \
      fitq2_fwht128_quant_store_sg16(v, suh_bits_dn != 0, x_q8_dn, x_ds_dn, gm, blk, H, lane);\
    }                                                                                         \
    if (pass + 1 < kPasses) barrier(CLK_LOCAL_MEM_FENCE);                                     \
  }                                                                                           \
}

DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_GU256(k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m16,
    2, 24u, 192, Fitq2KSupT3, FITQ2_LD_T3, FITQ2_ST_T3, fitq2_dec16_t3_slm, 1, 192)
DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_GU256(k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x_m16,
    2, 28u, 224, Fitq2KSupT3p5, FITQ2_LD_T3P5, FITQ2_ST_T3P5, fitq2_dec16_t3p5_slm, 0, 224)

DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_GU256(k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m32,
    4, 24u, 192, Fitq2KSupT3, FITQ2_LD_T3, FITQ2_ST_T3, fitq2_dec16_t3_slm, 1, 192)
DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_GU256(k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x_m32,
    4, 28u, 224, Fitq2KSupT3p5, FITQ2_LD_T3P5, FITQ2_ST_T3P5, fitq2_dec16_t3p5_slm, 0, 224)

// M=64 fused FITQ2 (t3 / t3p5) INT8 MLP: local=256 (16 sg = 2 GU-halves x 8 N-tiles).
// - gu_grp=0 computes all 64 rows of Gate, gu_grp=1 computes all 64 rows of Up:
//   ZERO duplicate trellis decode (2x fewer VALU decodes vs m_grp-split!).
// - Stages x_q8 ONCE per WG into compact s_xq[64][64] (8 KiB SLM; total 22.5 KiB < 24 KiB),
//   avoiding L2 thrash on cold multi-layer weights (M=64 decode & M=1024 non-IU4 loop prefill).
#define DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_M64_SLM(KNAME, TW, KSUP_W, KSUP_T, LD_FN, ST_FN, DEC_FN, BIAS_I8, SW_W) \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles_g, __global const float* s_eff_g,                              \
    __global const uint* tiles_u, __global const float* s_eff_u,                              \
    __global const char* x_q8, __global const float2* x_ds,                                   \
    __global const uchar* suh_bits_dn,                                                        \
    __global char* x_q8_dn, __global float2* x_ds_dn,                                         \
    int M, int H, int K_pad) {                                                                \
  int blk = (int)get_group_id(0);                                                             \
  int m_base = (int)get_group_id(1) * 64;                                                     \
  if (m_base >= M || (blk << 7) >= H) return;                                                 \
  int lid = (int)get_local_id(0);                                                             \
  int sg = lid >> 4;                                                                          \
  int lane = lid & 15;                                                                        \
  int n_grp = sg & 7;                                                                         \
  int gu_grp = sg >> 3;                                                                       \
  int m_rem = min(64, M - m_base);                                                            \
  int m_max = M - 1;                                                                          \
  int tr = (blk << 3) + n_grp;                                                                \
  int n_ksup = K_pad >> 7;                                                                    \
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)(TW);                                    \
  __global const uint* t_mine = (gu_grp == 0 ? tiles_g : tiles_u) + (size_t)tr * row_stride;  \
                                                                                              \
  __local union {                                                                             \
    struct {                                                                                  \
      uint s_w[16][SW_W];                                                                     \
      ushort s_xq[64][64];                                                                    \
      float2 s_xds[64];                                                                       \
    } k;                                                                                      \
    struct {                                                                                  \
      float sG[16][128];                                                                      \
      float sU[16][128];                                                                      \
    } epi;                                                                                    \
  } __attribute__((aligned(16))) sm;                                                          \
  __local uint* sw = sm.k.s_w[sg];                                                            \
                                                                                              \
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f); \
  float8 acc4 = (float8)(0.0f), acc5 = (float8)(0.0f), acc6 = (float8)(0.0f), acc7 = (float8)(0.0f); \
  if (n_ksup > 0) {                                                                           \
    KSUP_T next_w = LD_FN(t_mine, lane);                                                      \
    int u4 = lid & 7;                                                                         \
    int r_t0 = lid >> 3;                                                                      \
    __attribute__((opencl_unroll_hint(1)))                                                    \
    for (int ks = 0; ks < n_ksup; ++ks) {                                                     \
      size_t x_koff = (size_t)(ks << 7);                                                      \
      ((__local uint4*)sm.k.s_xq[r_t0])[u4] =                                                 \
          ((__global const uint4*)(x_q8 + (size_t)min(m_base + r_t0, m_max) * (size_t)K_pad + x_koff))[u4]; \
      ((__local uint4*)sm.k.s_xq[r_t0 + 32])[u4] =                                            \
          ((__global const uint4*)(x_q8 + (size_t)min(m_base + r_t0 + 32, m_max) * (size_t)K_pad + x_koff))[u4]; \
      if (lid < 64) {                                                                         \
        sm.k.s_xds[lid] = x_ds[(size_t)min(m_base + lid, m_max) * (size_t)n_ksup + (size_t)ks]; \
      }                                                                                       \
      ST_FN(sw, next_w, lane);                                                                \
      if (ks + 1 < n_ksup) next_w = LD_FN(t_mine + (size_t)(ks + 1) * (size_t)(KSUP_W), lane);\
      barrier(CLK_LOCAL_MEM_FENCE);                                                           \
      int8 i0 = (int8)(0), i1 = (int8)(0), i2 = (int8)(0), i3 = (int8)(0);                    \
      int8 i4 = (int8)(0), i5 = (int8)(0), i6 = (int8)(0), i7 = (int8)(0);                    \
      __attribute__((opencl_unroll_hint(1)))                                                  \
      for (int c = 0; c < 4; ++c) {                                                           \
        __local const uint* ta = sw + (size_t)(2 * c) * (size_t)(TW);                         \
        int8 b = as_int8((uint8)(DEC_FN(ta, (uint)lane), DEC_FN(ta + (TW), (uint)lane)));     \
        int ko = (c << 4) + lane;                                                             \
        i0 = intel_sub_group_i8_i8_matrix_mad_k32(FITQ2_SLM_A8(sm.k.s_xq,  0, ko), b, i0);    \
        if (m_rem >  8) i1 = intel_sub_group_i8_i8_matrix_mad_k32(FITQ2_SLM_A8(sm.k.s_xq,  8, ko), b, i1); \
        if (m_rem > 16) i2 = intel_sub_group_i8_i8_matrix_mad_k32(FITQ2_SLM_A8(sm.k.s_xq, 16, ko), b, i2); \
        if (m_rem > 24) i3 = intel_sub_group_i8_i8_matrix_mad_k32(FITQ2_SLM_A8(sm.k.s_xq, 24, ko), b, i3); \
        if (m_rem > 32) i4 = intel_sub_group_i8_i8_matrix_mad_k32(FITQ2_SLM_A8(sm.k.s_xq, 32, ko), b, i4); \
        if (m_rem > 40) i5 = intel_sub_group_i8_i8_matrix_mad_k32(FITQ2_SLM_A8(sm.k.s_xq, 40, ko), b, i5); \
        if (m_rem > 48) i6 = intel_sub_group_i8_i8_matrix_mad_k32(FITQ2_SLM_A8(sm.k.s_xq, 48, ko), b, i6); \
        if (m_rem > 56) i7 = intel_sub_group_i8_i8_matrix_mad_k32(FITQ2_SLM_A8(sm.k.s_xq, 56, ko), b, i7); \
      }                                                                                       \
      FITQ2_SLM_SCALE_ACC(acc0, i0, sm.k.s_xds,  0, BIAS_I8);                                 \
      if (m_rem >  8) FITQ2_SLM_SCALE_ACC(acc1, i1, sm.k.s_xds,  8, BIAS_I8);                 \
      if (m_rem > 16) FITQ2_SLM_SCALE_ACC(acc2, i2, sm.k.s_xds, 16, BIAS_I8);                 \
      if (m_rem > 24) FITQ2_SLM_SCALE_ACC(acc3, i3, sm.k.s_xds, 24, BIAS_I8);                 \
      if (m_rem > 32) FITQ2_SLM_SCALE_ACC(acc4, i4, sm.k.s_xds, 32, BIAS_I8);                 \
      if (m_rem > 40) FITQ2_SLM_SCALE_ACC(acc5, i5, sm.k.s_xds, 40, BIAS_I8);                 \
      if (m_rem > 48) FITQ2_SLM_SCALE_ACC(acc6, i6, sm.k.s_xds, 48, BIAS_I8);                 \
      if (m_rem > 56) FITQ2_SLM_SCALE_ACC(acc7, i7, sm.k.s_xds, 56, BIAS_I8);                 \
      barrier(CLK_LOCAL_MEM_FENCE);                                                           \
    }                                                                                         \
  }                                                                                           \
                                                                                              \
  /* Epilogue: 4 passes of 16 rows reusing sm.epi (16 KiB), all 16 sg active. */              \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  int out_c = (blk << 7) + (n_grp << 4) + lane;                                               \
  float my_sc = (gu_grp == 0) ? s_eff_g[out_c] : (s_eff_u[out_c] * ((suh_bits_dn != 0) ? fitq2_sign_at(suh_bits_dn, out_c) : 1.0f)); \
  int loc_c = (n_grp << 4) + lane;                                                            \
  __attribute__((opencl_unroll_hint(1)))                                                      \
  for (int pass = 0; pass < 4; ++pass) {                                                      \
    int r_base = pass << 4;                                                                   \
    if (r_base < m_rem) {                                                                     \
      __local float (*s_dst)[128] = (gu_grp == 0) ? sm.epi.sG : sm.epi.sU;                    \
      float8 a0 = (pass == 0) ? acc0 : ((pass == 1) ? acc2 : ((pass == 2) ? acc4 : acc6));    \
      float av0[8] = {a0.s0, a0.s1, a0.s2, a0.s3, a0.s4, a0.s5, a0.s6, a0.s7};                \
      for (int r = 0; r < 8 && (r_base + r) < m_rem; ++r) {                                   \
        float v = av0[r] * my_sc;                                                             \
        if (gu_grp == 0) v = v / (1.0f + native_exp(-v));                                     \
        s_dst[r][loc_c] = v;                                                                  \
      }                                                                                       \
      if (r_base + 8 < m_rem) {                                                               \
        float8 a1 = (pass == 0) ? acc1 : ((pass == 1) ? acc3 : ((pass == 2) ? acc5 : acc7));  \
        float av1[8] = {a1.s0, a1.s1, a1.s2, a1.s3, a1.s4, a1.s5, a1.s6, a1.s7};              \
        for (int r = 0; r < 8 && (r_base + 8 + r) < m_rem; ++r) {                             \
          float v = av1[r] * my_sc;                                                           \
          if (gu_grp == 0) v = v / (1.0f + native_exp(-v));                                   \
          s_dst[8 + r][loc_c] = v;                                                            \
        }                                                                                     \
      }                                                                                       \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    int gm = m_base + r_base + sg;                                                            \
    if (gm < M) {                                                                             \
      float v[8];                                                                             \
      int c0 = lane << 3;                                                                     \
      _Pragma("unroll")                                                                       \
      for (int i = 0; i < 8; ++i) v[i] = sm.epi.sG[sg][c0 + i] * sm.epi.sU[sg][c0 + i];       \
      fitq2_fwht128_quant_store_sg16(v, suh_bits_dn != 0, x_q8_dn, x_ds_dn, gm, blk, H, lane);\
    }                                                                                         \
    if (pass < 3) barrier(CLK_LOCAL_MEM_FENCE);                                               \
  }                                                                                           \
}

DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_M64_SLM(k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m64,
    24u, 192, Fitq2KSupT3, fitq2_load_ksup_t3, fitq2_store_ksup_t3, fitq2_dec16_t3_slm, 1, 192)
DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_M64_SLM(k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x_m64,
    28u, 224, Fitq2KSupT3p5, fitq2_load_ksup_t3p5, fitq2_store_ksup_t3p5, fitq2_dec16_t3p5_slm, 0, 224)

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

// ---------------------------------------------------------------------------
// 7. Native Zero-Upscale FITQ2-3.03 IU4 (s4 x s4) Prefill Kernels
//    Uses native Xe2 4-bit XMX DPAS (`intel_sub_group_i4_i4_matrix_mad_k64`):
//    2x XMX throughput (K=64 nibbles/instruction, only c=0,1 per K_SUPER=128!),
//    zero weight upscaling, zero weight SLM, zero register spills.
// ---------------------------------------------------------------------------

// 6a. Register-only 128-pt FWHT + suh + symmetric s4 [-7, +7] quantizer (simd16)
//     Grid: gx = ceil((K_pad/128) / 8), gy = M; local = (128, 1, 1) = 8 subgroups.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_fitq2_prep_x_s4(
    __global const float* x_f32,
    __global const uchar* suh_bits,
    __global uchar* x_q4,
    __global float2* x_ds,
    int M,
    int logical_K,
    int K_pad,
    float clip) {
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
    fitq2_fwht128_simd16(v, lane);
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int c = c0 + i;
      v[i] = (c < logical_K) ? xm[c] : 0.0f;
    }
  }
  fitq2_quant_store_s4_simd16(
      (float8)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]),
      clip, x_q4, x_ds, m, blk, K_pad, K_pad >> 7, lane);
}

// 6b. Fused SwiGLU + suh + 128-pt FWHT + symmetric s4 [-7, +7] quantizer (simd16)
//     Grid: gx = ceil((H_pad/128) / 8), gy = M; local = (128, 1, 1) = 8 subgroups.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_fitq2_swiglu_prep_x_s4(
    __global const float* gu_f32,
    __global const uchar* suh_bits,
    __global float* sw_f32,
    __global uchar* x_q4,
    __global float2* x_ds,
    int M,
    int H,
    int H_pad,
    float clip) {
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
      val = (g / (1.0f + native_exp(-g))) * up[c];
      if (sw_row) sw_row[c] = val;
    }
    v[i] = (suh_bits && c < H) ? (val * fitq2_sign_at(suh_bits, c)) : val;
  }
  if (suh_bits) {
    fitq2_fwht128_simd16(v, lane);
  }
  fitq2_quant_store_s4_simd16(
      (float8)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]),
      clip, x_q4, x_ds, m, blk, H_pad, H_pad >> 7, lane);
}

// 6c. Prefill XMX DPAS.8x8 s4 x s4 GEMM (4 subgroups = 64 thr -> 64 N-cols/WG)
//     M_TILES=4 -> 32x64 (2.25 KiB SLM), M_TILES=8 -> 64x64 (4.5 KiB SLM).
//     Per-c immediate FMA keeps only ONE int8 isum live (0 register spills!).
//     Grid: gx = ceil(N / 64), gy = ceil(M / (M_TILES * 8)); local = (64, 1, 1).
#define FITQ2_IU4_LOAD_A_SLM_BUF(XQ_BUF, R0, KOFF)                                            \
  (short8)((XQ_BUF)[(R0)+0][(KOFF)], (XQ_BUF)[(R0)+1][(KOFF)], (XQ_BUF)[(R0)+2][(KOFF)], (XQ_BUF)[(R0)+3][(KOFF)], \
           (XQ_BUF)[(R0)+4][(KOFF)], (XQ_BUF)[(R0)+5][(KOFF)], (XQ_BUF)[(R0)+6][(KOFF)], (XQ_BUF)[(R0)+7][(KOFF)])

#define FITQ2_IU4_LOAD_A_SLM(R0, KOFF) FITQ2_IU4_LOAD_A_SLM_BUF(s_xq, (R0), (KOFF))

#define FITQ2_IU4_DPAS_FMA(ACC, R0, KOFF, B_MAT, SCALE_F)                                     \
  do {                                                                                        \
    short8 a_v = FITQ2_IU4_LOAD_A_SLM((R0), (KOFF));                                          \
    int8 isum = intel_sub_group_i4_i4_matrix_mad_k64(a_v, (B_MAT), (int8)(0));                \
    float8 d_v = (float8)(s_xds[(R0)+0].x, s_xds[(R0)+1].x, s_xds[(R0)+2].x, s_xds[(R0)+3].x, \
                          s_xds[(R0)+4].x, s_xds[(R0)+5].x, s_xds[(R0)+6].x, s_xds[(R0)+7].x);\
    (ACC) = fma(d_v * (SCALE_F), convert_float8(isum), (ACC));                                \
  } while (0)

#define FITQ2_IU4_ADD_BIAS(ACC, R0, BIAS_F)                                                   \
  do {                                                                                        \
    float8 y_v = (float8)(s_xds[(R0)+0].y, s_xds[(R0)+1].y, s_xds[(R0)+2].y, s_xds[(R0)+3].y, \
                          s_xds[(R0)+4].y, s_xds[(R0)+5].y, s_xds[(R0)+6].y, s_xds[(R0)+7].y);\
    (ACC) = fma((float8)(BIAS_F), y_v, (ACC));                                                \
  } while (0)

#define FITQ2_IU4_STORE_8(ACC, R0)                                                            \
  do {                                                                                        \
    float av[8] = {(ACC).s0, (ACC).s1, (ACC).s2, (ACC).s3,                                    \
                   (ACC).s4, (ACC).s5, (ACC).s6, (ACC).s7};                                   \
    for (int i = 0; i < 8 && ((R0) + i) < m_rem; ++i) {                                       \
      size_t idx = (size_t)(m_base + (R0) + i) * (size_t)dst_stride                           \
                   + (size_t)(dst_col_off + out_n);                                           \
      float v = av[i] * sc;                                                                   \
      if (add_mode) y_out[idx] += v; else y_out[idx] = v;                                     \
    }                                                                                         \
  } while (0)

#define DEFINE_FITQ2_DPAS_IU4(KNAME, FIXED_CID, M_TILES)                                      \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles,                                                               \
    __global const float* s_eff,                                                              \
    __global const uchar* x_q4,                                                               \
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
  uint tw_u32 = (FIXED_CID == 2) ? 24u : ((FIXED_CID == 3) ? 28u : fitq2_tile_words(cid));    \
  float s_scale = (FIXED_CID == 2) ? FITQ2_SYAV_SCALE_S4                                      \
                : (FIXED_CID == 3) ? FITQ2_T3P5_SCALE_S4                                      \
                                   : ((cid == 3) ? FITQ2_T3P5_SCALE_S4                        \
                                                 : ((cid == 4) ? FITQ2_T1P5_SCALE_S4 : FITQ2_SYAV_SCALE_S4)); \
  float s_bias  = (FIXED_CID == 2) ? FITQ2_SYAV_BIAS_S4                                       \
                : (FIXED_CID == 3) ? FITQ2_T3P5_BIAS_S4                                       \
                                   : ((cid == 3) ? FITQ2_T3P5_BIAS_S4                         \
                                                 : ((cid == 4) ? FITQ2_T1P5_BIAS_S4 : FITQ2_SYAV_BIAS_S4)); \
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;                                  \
  __global const uint* rt = valid_n ? (tiles + (size_t)tr * row_stride) : 0;                  \
  __global const uint* x_u32 = (__global const uint*)x_q4;                                    \
  int row_stride_u32 = K_pad >> 3;                                                            \
  int n_ksup = K_pad >> 7;                                                                    \
                                                                                              \
  __local short __attribute__((aligned(4))) s_xq[(M_TILES) * 8][32];                          \
  __local float2 s_xds[(M_TILES) * 8];                                                        \
  __local uint __attribute__((aligned(16))) s_w[4][(FIXED_CID == 2) ? 192 : 224];             \
  __local uint* sw = s_w[sg];                                                                 \
  Fitq2WinParams wp = (FIXED_CID == 2) ? fitq2_make_win_params(12u, 24u, 32u, (uint)lane)     \
                    : (FIXED_CID == 3) ? fitq2_make_win_params(6u, 12u, 24u, (uint)lane)      \
                                       : fitq2_make_win_params_cid(cid, (uint)lane);          \
  size_t ks_u32_w = 8u * (size_t)tw_u32;                                                      \
                                                                                              \
  float8 acc0 = (float8)(0.0f);                                                               \
  float8 acc1 = (float8)(0.0f);                                                               \
  float8 acc2 = (float8)(0.0f);                                                               \
  float8 acc3 = (float8)(0.0f);                                                               \
  float8 acc4 = (float8)(0.0f);                                                               \
  float8 acc5 = (float8)(0.0f);                                                               \
  float8 acc6 = (float8)(0.0f);                                                               \
  float8 acc7 = (float8)(0.0f);                                                               \
                                                                                              \
  __attribute__((opencl_unroll_hint(1)))                                                      \
  for (int ks = 0; ks < n_ksup; ++ks) {                                                       \
    int ks_u32 = ks << 4;                                                                     \
    for (int idx = lid; idx < kMRows * 16; idx += 64) {                                       \
      int mr = idx >> 4;                                                                      \
      int u_col = idx & 15;                                                                   \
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
    if (valid_n) {                                                                            \
      __global const uint* wp_g = rt + (size_t)ks * ks_u32_w;                                 \
      if (FIXED_CID == 2) {                                                                   \
        fitq2_store_ksup_t3(sw, fitq2_load_ksup_t3(wp_g, lane), lane);                        \
      } else if (FIXED_CID == 3) {                                                            \
        fitq2_store_ksup_t3p5(sw, fitq2_load_ksup_t3p5(wp_g, lane), lane);                    \
      } else {                                                                                \
        fitq2_store_ksup_gen(sw, fitq2_load_ksup_gen(wp_g, cid, lane), cid, lane);            \
      }                                                                                       \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
                                                                                              \
    if (valid_n) {                                                                            \
      __attribute__((opencl_unroll_hint(1)))                                                  \
      for (int c = 0; c < 2; ++c) {                                                           \
        __local const uint* ta = sw + (size_t)(4 * c) * (size_t)tw_u32;                       \
        uint2 w0 = (FIXED_CID == 2) ? fitq2_dec16_t3_s4_slm(ta, (uint)lane)                   \
                 : (FIXED_CID == 3) ? fitq2_dec16_t3p5_s4_slm(ta, (uint)lane)                 \
                                    : fitq2_dec16_gen_s4_slm(ta, cid, wp, (uint)lane);        \
        ta += (size_t)tw_u32;                                                                 \
        uint2 w1 = (FIXED_CID == 2) ? fitq2_dec16_t3_s4_slm(ta, (uint)lane)                   \
                 : (FIXED_CID == 3) ? fitq2_dec16_t3p5_s4_slm(ta, (uint)lane)                 \
                                    : fitq2_dec16_gen_s4_slm(ta, cid, wp, (uint)lane);        \
        ta += (size_t)tw_u32;                                                                 \
        uint2 w2 = (FIXED_CID == 2) ? fitq2_dec16_t3_s4_slm(ta, (uint)lane)                   \
                 : (FIXED_CID == 3) ? fitq2_dec16_t3p5_s4_slm(ta, (uint)lane)                 \
                                    : fitq2_dec16_gen_s4_slm(ta, cid, wp, (uint)lane);        \
        ta += (size_t)tw_u32;                                                                 \
        uint2 w3 = (FIXED_CID == 2) ? fitq2_dec16_t3_s4_slm(ta, (uint)lane)                   \
                 : (FIXED_CID == 3) ? fitq2_dec16_t3p5_s4_slm(ta, (uint)lane)                 \
                                    : fitq2_dec16_gen_s4_slm(ta, cid, wp, (uint)lane);        \
        int8 b = as_int8((uint8)(w0, w1, w2, w3));                                            \
        int k_off = (c << 4) + lane;                                                          \
        FITQ2_IU4_DPAS_FMA(acc0, 0, k_off, b, s_scale);                                       \
        if ((M_TILES) >= 2 && m_rem > 8)  FITQ2_IU4_DPAS_FMA(acc1, 8,  k_off, b, s_scale);    \
        if ((M_TILES) >= 4 && m_rem > 16) FITQ2_IU4_DPAS_FMA(acc2, 16, k_off, b, s_scale);    \
        if ((M_TILES) >= 4 && m_rem > 24) FITQ2_IU4_DPAS_FMA(acc3, 24, k_off, b, s_scale);    \
        if ((M_TILES) >= 8 && m_rem > 32) FITQ2_IU4_DPAS_FMA(acc4, 32, k_off, b, s_scale);    \
        if ((M_TILES) >= 8 && m_rem > 40) FITQ2_IU4_DPAS_FMA(acc5, 40, k_off, b, s_scale);    \
        if ((M_TILES) >= 8 && m_rem > 48) FITQ2_IU4_DPAS_FMA(acc6, 48, k_off, b, s_scale);    \
        if ((M_TILES) >= 8 && m_rem > 56) FITQ2_IU4_DPAS_FMA(acc7, 56, k_off, b, s_scale);    \
      }                                                                                       \
      FITQ2_IU4_ADD_BIAS(acc0, 0, s_bias);                                                    \
      if ((M_TILES) >= 2 && m_rem > 8)  FITQ2_IU4_ADD_BIAS(acc1, 8,  s_bias);                 \
      if ((M_TILES) >= 4 && m_rem > 16) FITQ2_IU4_ADD_BIAS(acc2, 16, s_bias);                 \
      if ((M_TILES) >= 4 && m_rem > 24) FITQ2_IU4_ADD_BIAS(acc3, 24, s_bias);                 \
      if ((M_TILES) >= 8 && m_rem > 32) FITQ2_IU4_ADD_BIAS(acc4, 32, s_bias);                 \
      if ((M_TILES) >= 8 && m_rem > 40) FITQ2_IU4_ADD_BIAS(acc5, 40, s_bias);                 \
      if ((M_TILES) >= 8 && m_rem > 48) FITQ2_IU4_ADD_BIAS(acc6, 48, s_bias);                 \
      if ((M_TILES) >= 8 && m_rem > 56) FITQ2_IU4_ADD_BIAS(acc7, 56, s_bias);                 \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
  }                                                                                           \
                                                                                              \
  if (valid_n) {                                                                              \
    int out_n = (tr << 4) + lane;                                                             \
    if (out_n < N) {                                                                          \
      float sc = s_eff[out_n];                                                                \
      FITQ2_IU4_STORE_8(acc0, 0);                                                             \
      if ((M_TILES) >= 2 && m_rem > 8)  FITQ2_IU4_STORE_8(acc1, 8);                           \
      if ((M_TILES) >= 4 && m_rem > 16) FITQ2_IU4_STORE_8(acc2, 16);                          \
      if ((M_TILES) >= 4 && m_rem > 24) FITQ2_IU4_STORE_8(acc3, 24);                          \
      if ((M_TILES) >= 8 && m_rem > 32) FITQ2_IU4_STORE_8(acc4, 32);                          \
      if ((M_TILES) >= 8 && m_rem > 40) FITQ2_IU4_STORE_8(acc5, 40);                          \
      if ((M_TILES) >= 8 && m_rem > 48) FITQ2_IU4_STORE_8(acc6, 48);                          \
      if ((M_TILES) >= 8 && m_rem > 56) FITQ2_IU4_STORE_8(acc7, 56);                          \
    }                                                                                         \
  }                                                                                           \
}

DEFINE_FITQ2_DPAS_IU4(k_muse_fitq2_t3_dpas32_iu4, 2, 4)
DEFINE_FITQ2_DPAS_IU4(k_muse_fitq2_t3p5_dpas32_iu4, 3, 4)
DEFINE_FITQ2_DPAS_IU4(k_muse_fitq2_dpas32_iu4, -1, 4)

// 0-spill, 0-scratch 64x64 t3 prefill kernel (1 weight decode amortized over 64 tokens!).
DEFINE_FITQ2_DPAS_IU4(k_muse_fitq2_t3_dpas64_iu4, 2, 8)

// 6c-2. 128x64 IU4 Prefill Rocket (bx=256 = 4 M-quarters x 4 N-tiles sharing s_w[4]!)
//       4x less weight DRAM than dpas32_iu4, uint4 bursts, 3-word s4 decoders, only c=0,1.
//       Grid: gx = ceil(N / 64), gy = ceil(M / 128); local = (256, 1, 1).
#define FITQ2_IU4_128_STORE8(ACC, R0)                                                         \
  do {                                                                                        \
    float av[8] = {(ACC).s0, (ACC).s1, (ACC).s2, (ACC).s3,                                    \
                   (ACC).s4, (ACC).s5, (ACC).s6, (ACC).s7};                                   \
    for (int i = 0; i < 8 && ((R0) + i) < m_loc_rem; ++i) {                                   \
      size_t idx = (size_t)(m_base + mb + (R0) + i) * (size_t)dst_stride                      \
                   + (size_t)(dst_col_off + out_n);                                           \
      float v = av[i] * sc;                                                                   \
      if (add_mode) y_out[idx] += v; else y_out[idx] = v;                                     \
    }                                                                                         \
  } while (0)

#define DEFINE_FITQ2_DPAS128_IU4(KNAME, FIXED_CID)                                            \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles,                                                               \
    __global const float* s_eff,                                                              \
    __global const uchar* x_q4,                                                               \
    __global const float2* x_ds,                                                              \
    __global float* y_out,                                                                    \
    int M, int N, int K_pad,                                                                  \
    int dst_col_off, int dst_stride,                                                          \
    int code_id, int add_mode) {                                                              \
  int wg_x = (int)get_group_id(0);                                                            \
  int m_base = (int)get_group_id(1) * 128;                                                    \
  int tiles_r = (N + 15) >> 4;                                                                \
  if (m_base >= M) return;                                                                    \
  int m_rem = min(128, M - m_base);                                                           \
  int lid = (int)get_local_id(0);                                                             \
  int sg = lid >> 4;                                                                          \
  int lane = lid & 15;                                                                        \
  int n_grp = sg & 3;                                                                         \
  int m_grp = sg >> 2;                                                                        \
  int mb = m_grp * 32;                                                                        \
  int tr = (wg_x << 2) + n_grp;                                                               \
  int valid_n = (tr < tiles_r);                                                               \
  int m_loc_rem = max(0, min(32, m_rem - mb));                                                \
  int cid = (FIXED_CID >= 0) ? FIXED_CID : code_id;                                           \
  uint tw_u32 = (FIXED_CID == 2) ? 24u : ((FIXED_CID == 3) ? 28u : fitq2_tile_words(cid));    \
  float s_scale = (FIXED_CID == 2) ? FITQ2_SYAV_SCALE_S4                                      \
                : (FIXED_CID == 3) ? FITQ2_T3P5_SCALE_S4                                      \
                                   : ((cid == 3) ? FITQ2_T3P5_SCALE_S4                        \
                                                 : ((cid == 4) ? FITQ2_T1P5_SCALE_S4 : FITQ2_SYAV_SCALE_S4)); \
  float s_bias  = (FIXED_CID == 2) ? FITQ2_SYAV_BIAS_S4                                       \
                : (FIXED_CID == 3) ? FITQ2_T3P5_BIAS_S4                                       \
                                   : ((cid == 3) ? FITQ2_T3P5_BIAS_S4                         \
                                                 : ((cid == 4) ? FITQ2_T1P5_BIAS_S4 : FITQ2_SYAV_BIAS_S4)); \
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;                                  \
  __global const uint* rt = valid_n ? (tiles + (size_t)tr * row_stride) : 0;                  \
  __global const uint* x_u32 = (__global const uint*)x_q4;                                    \
  int row_stride_u32 = K_pad >> 3;                                                            \
  int n_ksup = K_pad >> 7;                                                                    \
  size_t ks_u32_w = 8u * (size_t)tw_u32;                                                      \
                                                                                              \
  /* 8 KiB A + 1 KiB x_ds + 3.5 KiB raw B + 4 KiB pre-decoded s4 B = 16.5 KiB SLM! */       \
  __local short __attribute__((aligned(16))) s_xq[128][32];                                   \
  __local float2 s_xds[128];                                                                  \
  __local uint __attribute__((aligned(16))) s_w[4][(FIXED_CID == 2) ? 192 : 224];             \
  __local uint __attribute__((aligned(16))) s_wdec[4][256];                                   \
  __local uint* sw = s_w[n_grp];                                                              \
  __local uint* sw_dec = s_wdec[n_grp];                                                       \
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f); \
                                                                                              \
  __attribute__((opencl_unroll_hint(1)))                                                      \
  for (int ks = 0; ks < n_ksup; ++ks) {                                                       \
    int ks_u32 = ks << 4;                                                                     \
    _Pragma("unroll")                                                                         \
    for (int step = 0; step < 2; ++step) {                                                    \
      int idx = lid + step * 256;                                                             \
      int mr = idx >> 2;                                                                      \
      int u4 = idx & 3;                                                                       \
      uint4 v = (mr < m_rem)                                                                  \
          ? *((__global const uint4*)(x_u32 + (size_t)(m_base + mr) * (size_t)row_stride_u32 + ks_u32 + (u4 << 2))) \
          : (uint4)(0u);                                                                      \
      ((__local uint4*)s_xq[mr])[u4] = v;                                                     \
    }                                                                                         \
    if (lid < 128) {                                                                          \
      s_xds[lid] = (lid < m_rem)                                                              \
          ? x_ds[(size_t)(m_base + lid) * (size_t)n_ksup + (size_t)ks]                        \
          : (float2)(0.0f, 0.0f);                                                             \
    }                                                                                         \
    if (m_grp == 0 && valid_n) {                                                              \
      __global const uint* wp_g = rt + (size_t)ks * ks_u32_w;                                 \
      if (FIXED_CID == 2) {                                                                   \
        fitq2_store_ksup_t3(sw, fitq2_load_ksup_t3(wp_g, lane), lane);                        \
      } else if (FIXED_CID == 3) {                                                            \
        fitq2_store_ksup_t3p5(sw, fitq2_load_ksup_t3p5(wp_g, lane), lane);                    \
      } else {                                                                                \
        fitq2_store_ksup_gen(sw, fitq2_load_ksup_gen(wp_g, cid, lane), cid, lane);            \
      }                                                                                       \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    /* All 4 m_grps decode 2 tiles each in parallel -> 4x faster s4 decode, 0 spills! */      \
    if (valid_n) {                                                                            \
      int dec_c = m_grp >> 1;                                                                 \
      int dec_h = m_grp & 1;                                                                  \
      __local const uint* ta = sw + (size_t)(2 * m_grp) * (size_t)tw_u32;                     \
      uint2 w0, w1;                                                                           \
      if (FIXED_CID == 2) {                                                                   \
        w0 = fitq2_dec16_t3_s4_slm(ta, (uint)lane);                                           \
        w1 = fitq2_dec16_t3_s4_slm(ta + tw_u32, (uint)lane);                                  \
      } else if (FIXED_CID == 3) {                                                            \
        w0 = fitq2_dec16_t3p5_s4_slm(ta, (uint)lane);                                         \
        w1 = fitq2_dec16_t3p5_s4_slm(ta + tw_u32, (uint)lane);                                \
      } else {                                                                                \
        Fitq2WinParams wp = fitq2_make_win_params_cid(cid, (uint)lane);                       \
        w0 = fitq2_dec16_gen_s4_slm(ta, cid, wp, (uint)lane);                                 \
        w1 = fitq2_dec16_gen_s4_slm(ta + tw_u32, cid, wp, (uint)lane);                        \
      }                                                                                       \
      __local uint* sd = sw_dec + ((size_t)dec_c << 7) + ((size_t)(dec_h << 2) * 16u) + (size_t)lane; \
      sd[0u * 16u] = w0.x; sd[1u * 16u] = w0.y; sd[2u * 16u] = w1.x; sd[3u * 16u] = w1.y;     \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
                                                                                              \
    if (valid_n && m_loc_rem > 0) {                                                           \
      int8 isum0 = (int8)(0), isum1 = (int8)(0), isum2 = (int8)(0), isum3 = (int8)(0);        \
      __attribute__((opencl_unroll_hint(1)))                                                  \
      for (int c = 0; c < 2; ++c) {                                                           \
        int8 b = FITQ2_LOAD_DEC8_SOA(sw_dec, c, lane);                                        \
        int k_off = (c << 4) + lane;                                                          \
        isum0 = intel_sub_group_i4_i4_matrix_mad_k64(FITQ2_IU4_LOAD_A_SLM(mb + 0, k_off), b, isum0); \
        if (m_loc_rem > 8)  isum1 = intel_sub_group_i4_i4_matrix_mad_k64(FITQ2_IU4_LOAD_A_SLM(mb + 8,  k_off), b, isum1); \
        if (m_loc_rem > 16) isum2 = intel_sub_group_i4_i4_matrix_mad_k64(FITQ2_IU4_LOAD_A_SLM(mb + 16, k_off), b, isum2); \
        if (m_loc_rem > 24) isum3 = intel_sub_group_i4_i4_matrix_mad_k64(FITQ2_IU4_LOAD_A_SLM(mb + 24, k_off), b, isum3); \
      }                                                                                       \
      float8 d0 = (float8)(s_xds[mb+0].x, s_xds[mb+1].x, s_xds[mb+2].x, s_xds[mb+3].x,        \
                           s_xds[mb+4].x, s_xds[mb+5].x, s_xds[mb+6].x, s_xds[mb+7].x);       \
      acc0 = fma(d0 * s_scale, convert_float8(isum0), acc0);                                  \
      FITQ2_IU4_ADD_BIAS(acc0, mb + 0, s_bias);                                               \
      if (m_loc_rem > 8) {                                                                    \
        float8 d1 = (float8)(s_xds[mb+8].x,  s_xds[mb+9].x,  s_xds[mb+10].x, s_xds[mb+11].x,  \
                             s_xds[mb+12].x, s_xds[mb+13].x, s_xds[mb+14].x, s_xds[mb+15].x); \
        acc1 = fma(d1 * s_scale, convert_float8(isum1), acc1);                                \
        FITQ2_IU4_ADD_BIAS(acc1, mb + 8, s_bias);                                             \
      }                                                                                       \
      if (m_loc_rem > 16) {                                                                   \
        float8 d2 = (float8)(s_xds[mb+16].x, s_xds[mb+17].x, s_xds[mb+18].x, s_xds[mb+19].x,  \
                             s_xds[mb+20].x, s_xds[mb+21].x, s_xds[mb+22].x, s_xds[mb+23].x); \
        acc2 = fma(d2 * s_scale, convert_float8(isum2), acc2);                                \
        FITQ2_IU4_ADD_BIAS(acc2, mb + 16, s_bias);                                            \
      }                                                                                       \
      if (m_loc_rem > 24) {                                                                   \
        float8 d3 = (float8)(s_xds[mb+24].x, s_xds[mb+25].x, s_xds[mb+26].x, s_xds[mb+27].x,  \
                             s_xds[mb+28].x, s_xds[mb+29].x, s_xds[mb+30].x, s_xds[mb+31].x); \
        acc3 = fma(d3 * s_scale, convert_float8(isum3), acc3);                                \
        FITQ2_IU4_ADD_BIAS(acc3, mb + 24, s_bias);                                            \
      }                                                                                       \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
  }                                                                                           \
  if (valid_n && m_loc_rem > 0) {                                                             \
    int out_n = (tr << 4) + lane;                                                             \
    if (out_n < N) {                                                                          \
      float sc = s_eff[out_n];                                                                \
      FITQ2_IU4_128_STORE8(acc0, 0);                                                          \
      if (m_loc_rem > 8)  FITQ2_IU4_128_STORE8(acc1, 8);                                      \
      if (m_loc_rem > 16) FITQ2_IU4_128_STORE8(acc2, 16);                                     \
      if (m_loc_rem > 24) FITQ2_IU4_128_STORE8(acc3, 24);                                     \
    }                                                                                         \
  }                                                                                           \
}

DEFINE_FITQ2_DPAS128_IU4(k_muse_fitq2_t3_dpas128_iu4, 2)
DEFINE_FITQ2_DPAS128_IU4(k_muse_fitq2_t3p5_dpas128_iu4, 3)
DEFINE_FITQ2_DPAS128_IU4(k_muse_fitq2_dpas128_iu4, -1)

// 6c-2b. High-Occupancy 64x64 IU4 XMX DPAS (bx=256 = 4 M-quarters of 16 rows x 4 N-tiles).
//        Coalesced 256B K_SUPER loads + double-buffered s_xq[2] & s_wdec[2] -> 2 WG barriers/ks,
//        20.5 KiB SLM, GRF=128 (0 B spill, 4 WGs/Xe-core!).
//        Grid: gx = ceil(N / 64), gy = ceil(M / 64); local = (256, 1, 1).
#define DEFINE_FITQ2_DPAS64_SLM_IU4(KNAME, TW_U32, KSUP_W, KSUP_T, LD_FN, ST_FN, DEC_FN, SCALE_F, BIAS_UNIT_F) \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles, __global const float* s_eff,                                  \
    __global const uchar* x_q4, __global const float2* x_ds,                                  \
    __global float* y_out,                                                                    \
    int M, int N, int K_pad,                                                                  \
    int dst_col_off, int dst_stride,                                                          \
    int code_id, int add_mode) {                                                              \
  (void)code_id;                                                                              \
  int wg_x = (int)get_group_id(0);                                                            \
  int m_base = (int)get_group_id(1) * 64;                                                     \
  int tiles_r = (N + 15) >> 4;                                                                \
  if (m_base >= M) return;                                                                    \
  int m_rem = min(64, M - m_base);                                                            \
  int lid = (int)get_local_id(0);                                                             \
  int sg = lid >> 4;                                                                          \
  int lane = lid & 15;                                                                        \
  int n_grp = sg & 3;                                                                         \
  int m_grp = sg >> 2;                                                                        \
  int mb = m_grp * 16;                                                                        \
  int tr = (wg_x << 2) + n_grp;                                                               \
  int valid_n = (tr < tiles_r);                                                               \
  int m_loc_rem = max(0, min(16, m_rem - mb));                                                \
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)(TW_U32);                                \
  __global const uint* rt = valid_n ? (tiles + (size_t)tr * row_stride) : 0;                  \
  __global const uint* x_u32 = (__global const uint*)x_q4;                                    \
  int row_stride_u32 = K_pad >> 3;                                                            \
  int n_ksup = K_pad >> 7;                                                                    \
                                                                                              \
  __local short __attribute__((aligned(16))) s_xq[2][64][32];                                 \
  __local float2 s_xds[2][64];                                                                \
  __local uint __attribute__((aligned(16))) s_w[4][KSUP_W];                                   \
  __local uint __attribute__((aligned(16))) s_wdec[2][4][256];                                \
  __local uint* sw = s_w[n_grp];                                                              \
                                                                                              \
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f);                                        \
  if (n_ksup > 0) {                                                                           \
    KSUP_T next_w;                                                                            \
    if (m_grp == 0 && valid_n) next_w = LD_FN(rt, lane);                                      \
    int mr = lid >> 2;                                                                        \
    int u4 = lid & 3;                                                                         \
    int dec_c = m_grp >> 1;                                                                   \
    int dec_h = m_grp & 1;                                                                    \
    __attribute__((opencl_unroll_hint(1)))                                                    \
    for (int ks = 0; ks < n_ksup; ++ks) {                                                     \
      int buf = ks & 1;                                                                       \
      int ks_u32 = ks << 4;                                                                   \
      ((__local uint4*)s_xq[buf][mr])[u4] = (mr < m_rem)                                      \
          ? *((__global const uint4*)(x_u32 + (size_t)(m_base + mr) * (size_t)row_stride_u32 + ks_u32 + (u4 << 2))) \
          : (uint4)(0u);                                                                      \
      if (lid < 64) {                                                                         \
        s_xds[buf][lid] = (lid < m_rem)                                                       \
            ? x_ds[(size_t)(m_base + lid) * (size_t)n_ksup + (size_t)ks]                      \
            : (float2)(0.0f, 0.0f);                                                           \
      }                                                                                       \
      if (m_grp == 0 && valid_n) {                                                            \
        ST_FN(sw, next_w, lane);                                                              \
        if (ks + 1 < n_ksup) next_w = LD_FN(rt + (size_t)(ks + 1) * (size_t)(KSUP_W), lane);  \
      }                                                                                       \
      barrier(CLK_LOCAL_MEM_FENCE);                                                           \
      if (valid_n) {                                                                          \
        __local const uint* ta = sw + (size_t)(2 * m_grp) * (size_t)(TW_U32);                 \
        uint2 w0 = DEC_FN(ta, (uint)lane);                                                    \
        uint2 w1 = DEC_FN(ta + (TW_U32), (uint)lane);                                         \
        __local uint* sd = s_wdec[buf][n_grp] + ((size_t)dec_c << 7) + ((size_t)(dec_h << 2) * 16u) + (size_t)lane; \
        sd[0u * 16u] = w0.x; sd[1u * 16u] = w0.y; sd[2u * 16u] = w1.x; sd[3u * 16u] = w1.y;   \
      }                                                                                       \
      barrier(CLK_LOCAL_MEM_FENCE);                                                           \
      if (valid_n && m_loc_rem > 0) {                                                         \
        __local const uint* sw_dec = s_wdec[buf][n_grp];                                      \
        int8 is0 = intel_sub_group_i4_i4_matrix_mad_k64(FITQ2_IU4_LOAD_A_SLM_BUF(s_xq[buf], mb + 0, lane), FITQ2_LOAD_DEC8_SOA(sw_dec, 0, lane), (int8)(0)); \
        is0 = intel_sub_group_i4_i4_matrix_mad_k64(FITQ2_IU4_LOAD_A_SLM_BUF(s_xq[buf], mb + 0, 16 + lane), FITQ2_LOAD_DEC8_SOA(sw_dec, 1, lane), is0); \
        float8 d0 = (float8)(s_xds[buf][mb+0].x, s_xds[buf][mb+1].x, s_xds[buf][mb+2].x, s_xds[buf][mb+3].x, \
                             s_xds[buf][mb+4].x, s_xds[buf][mb+5].x, s_xds[buf][mb+6].x, s_xds[buf][mb+7].x); \
        float8 y0 = (float8)(s_xds[buf][mb+0].y, s_xds[buf][mb+1].y, s_xds[buf][mb+2].y, s_xds[buf][mb+3].y, \
                             s_xds[buf][mb+4].y, s_xds[buf][mb+5].y, s_xds[buf][mb+6].y, s_xds[buf][mb+7].y); \
        acc0 += fma(d0, convert_float8(is0), (float8)(BIAS_UNIT_F) * y0);                     \
        if (m_loc_rem > 8) {                                                                  \
          int8 is1 = intel_sub_group_i4_i4_matrix_mad_k64(FITQ2_IU4_LOAD_A_SLM_BUF(s_xq[buf], mb + 8, lane), FITQ2_LOAD_DEC8_SOA(sw_dec, 0, lane), (int8)(0)); \
          is1 = intel_sub_group_i4_i4_matrix_mad_k64(FITQ2_IU4_LOAD_A_SLM_BUF(s_xq[buf], mb + 8, 16 + lane), FITQ2_LOAD_DEC8_SOA(sw_dec, 1, lane), is1); \
          float8 d1 = (float8)(s_xds[buf][mb+8].x,  s_xds[buf][mb+9].x,  s_xds[buf][mb+10].x, s_xds[buf][mb+11].x, \
                               s_xds[buf][mb+12].x, s_xds[buf][mb+13].x, s_xds[buf][mb+14].x, s_xds[buf][mb+15].x); \
          float8 y1 = (float8)(s_xds[buf][mb+8].y,  s_xds[buf][mb+9].y,  s_xds[buf][mb+10].y, s_xds[buf][mb+11].y, \
                               s_xds[buf][mb+12].y, s_xds[buf][mb+13].y, s_xds[buf][mb+14].y, s_xds[buf][mb+15].y); \
          acc1 += fma(d1, convert_float8(is1), (float8)(BIAS_UNIT_F) * y1);                   \
        }                                                                                     \
      }                                                                                       \
    }                                                                                         \
  }                                                                                           \
  if (valid_n && m_loc_rem > 0) {                                                             \
    int out_n = (tr << 4) + lane;                                                             \
    if (out_n < N) {                                                                          \
      float sc = s_eff[out_n] * (SCALE_F);                                                    \
      FITQ2_IU4_128_STORE8(acc0, 0);                                                          \
      if (m_loc_rem > 8) FITQ2_IU4_128_STORE8(acc1, 8);                                       \
    }                                                                                         \
  }                                                                                           \
}

DEFINE_FITQ2_DPAS64_SLM_IU4(k_muse_fitq2_t3_dpas64_slm_iu4,
    24u, 192, Fitq2KSupT3, fitq2_load_ksup_t3, fitq2_store_ksup_t3, fitq2_dec16_t3_s4_slm,
    FITQ2_SYAV_SCALE_S4, FITQ2_SYAV_BIAS_S4_UNIT)
DEFINE_FITQ2_DPAS64_SLM_IU4(k_muse_fitq2_t3p5_dpas64_slm_iu4,
    28u, 224, Fitq2KSupT3p5, fitq2_load_ksup_t3p5, fitq2_store_ksup_t3p5, fitq2_dec16_t3p5_s4_slm,
    FITQ2_T3P5_SCALE_S4, FITQ2_T3P5_BIAS_S4_UNIT)

// 6c-3. 128x128 t3 IU4 Prefill Super-Tile (bx=256 = 4 M-quarters x 4 n_grp, 2 N-tiles/sg!).
//       Halves A (s_xq) DRAM & SLM write/read traffic, doubles DPAS ops per barrier (16 vs 8),
//       and hoists exact power-of-2 scale 16.0f into the epilogue (zero inner-loop scale muls!).
//       Grid: gx = ceil(N / 128), gy = ceil(M / 128); local = (256, 1, 1). SLM: 20-20.5 KiB.
#define DEFINE_FITQ2_DPAS128X128_IU4(KNAME, TW_U32, KSUP_WORDS, KSUP_T, LD_FN, ST_FN, DEC_FN, SCALE_F, BIAS_UNIT_F) \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles,                                                               \
    __global const float* s_eff,                                                              \
    __global const uchar* x_q4,                                                               \
    __global const float2* x_ds,                                                              \
    __global float* y_out,                                                                    \
    int M, int N, int K_pad,                                                                  \
    int dst_col_off, int dst_stride,                                                          \
    int code_id, int add_mode) {                                                              \
  (void)code_id;                                                                              \
  int wg_x = (int)get_group_id(0);                                                            \
  int m_base = (int)get_group_id(1) * 128;                                                    \
  int tiles_r = (N + 15) >> 4;                                                                \
  if (m_base >= M) return;                                                                    \
  int m_rem = min(128, M - m_base);                                                           \
  int lid = (int)get_local_id(0);                                                             \
  int sg = lid >> 4;                                                                          \
  int lane = lid & 15;                                                                        \
  int n_grp = sg & 3;                                                                         \
  int m_grp = sg >> 2;                                                                        \
  int mb = m_grp * 32;                                                                        \
  int tr0 = (wg_x << 3) + (n_grp << 1);                                                       \
  int tr1 = tr0 + 1;                                                                          \
  int vn0 = (tr0 < tiles_r);                                                                  \
  int vn1 = (tr1 < tiles_r);                                                                  \
  int m_loc_rem = max(0, min(32, m_rem - mb));                                                \
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)(TW_U32);                                \
  __global const uint* rt0 = vn0 ? (tiles + (size_t)tr0 * row_stride) : 0;                    \
  __global const uint* rt1 = vn1 ? (tiles + (size_t)tr1 * row_stride) : 0;                    \
  __global const uint* x_u32 = (__global const uint*)x_q4;                                    \
  int row_stride_u32 = K_pad >> 3;                                                            \
  int n_ksup = K_pad >> 7;                                                                    \
                                                                                              \
  __local short __attribute__((aligned(16))) s_xq[128][32];                                   \
  __local float2 s_xds[128];                                                                  \
  __local uint __attribute__((aligned(16))) s_w[2][4][KSUP_WORDS];                            \
  __local uint __attribute__((aligned(16))) s_wdec[2][4][256];                                \
  __local uint* sw0 = s_w[0][n_grp];                                                          \
  __local uint* sw1 = s_w[1][n_grp];                                                          \
  __local uint* swd0 = s_wdec[0][n_grp];                                                      \
  __local uint* swd1 = s_wdec[1][n_grp];                                                      \
                                                                                              \
  float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f), a3 = (float8)(0.0f);  \
  float8 b0 = (float8)(0.0f), b1 = (float8)(0.0f), b2 = (float8)(0.0f), b3 = (float8)(0.0f);  \
                                                                                              \
  __attribute__((opencl_unroll_hint(1)))                                                      \
  for (int ks = 0; ks < n_ksup; ++ks) {                                                       \
    int ks_u32 = ks << 4;                                                                     \
    for (int step = 0; step < 2; ++step) {                                                    \
      int idx = lid + step * 256;                                                             \
      int mr = idx >> 2;                                                                      \
      int u4 = idx & 3;                                                                       \
      uint4 v = (mr < m_rem)                                                                  \
          ? *((__global const uint4*)(x_u32 + (size_t)(m_base + mr) * (size_t)row_stride_u32 + ks_u32 + (u4 << 2))) \
          : (uint4)(0u);                                                                      \
      ((__local uint4*)s_xq[mr])[u4] = v;                                                     \
    }                                                                                         \
    if (lid < 128) {                                                                          \
      s_xds[lid] = (lid < m_rem)                                                              \
          ? x_ds[(size_t)(m_base + lid) * (size_t)n_ksup + (size_t)ks]                        \
          : (float2)(0.0f, 0.0f);                                                             \
    }                                                                                         \
    /* Parallel raw load (m_grp 0 -> rt0, m_grp 1 -> rt1) + 4-way parallel decode across m_grp 0..3! */ \
    size_t k_off_w = (size_t)ks * (size_t)(KSUP_WORDS);                                       \
    if (m_grp == 0 && vn0) ST_FN(sw0, LD_FN(rt0 + k_off_w, lane), lane);                      \
    if (m_grp == 1 && vn1) ST_FN(sw1, LD_FN(rt1 + k_off_w, lane), lane);                      \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    {                                                                                         \
      int is_t1 = m_grp & 1;                                                                  \
      int dec_c = m_grp >> 1;                                                                 \
      if ((is_t1 ? vn1 : vn0) != 0) {                                                         \
        __local const uint* ta = (is_t1 ? sw1 : sw0) + (size_t)(4 * dec_c) * (size_t)(TW_U32); \
        uint2 w0 = DEC_FN(ta, (uint)lane);                                                    \
        uint2 w1 = DEC_FN(ta + (TW_U32), (uint)lane);                                         \
        uint2 w2 = DEC_FN(ta + 2u * (TW_U32), (uint)lane);                                    \
        uint2 w3 = DEC_FN(ta + 3u * (TW_U32), (uint)lane);                                    \
        FITQ2_STORE_DEC8_SOA(is_t1 ? swd1 : swd0, dec_c, w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y, lane); \
      }                                                                                       \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
                                                                                              \
    if (m_loc_rem > 0 && (vn0 || vn1)) {                                                      \
      __attribute__((opencl_unroll_hint(4)))                                                  \
      for (int _r0 = 0; _r0 < 32; _r0 += 8) {                                                 \
        if (_r0 == 0 || m_loc_rem > _r0) {                                                    \
          short8 _av0 = FITQ2_IU4_LOAD_A_SLM(mb + _r0, lane);                                 \
          short8 _av1 = FITQ2_IU4_LOAD_A_SLM(mb + _r0, 16 + lane);                            \
          float8 _dv = (float8)(s_xds[mb+_r0+0].x, s_xds[mb+_r0+1].x, s_xds[mb+_r0+2].x, s_xds[mb+_r0+3].x, \
                                s_xds[mb+_r0+4].x, s_xds[mb+_r0+5].x, s_xds[mb+_r0+6].x, s_xds[mb+_r0+7].x); \
          float8 _yv = (float8)(s_xds[mb+_r0+0].y, s_xds[mb+_r0+1].y, s_xds[mb+_r0+2].y, s_xds[mb+_r0+3].y, \
                                s_xds[mb+_r0+4].y, s_xds[mb+_r0+5].y, s_xds[mb+_r0+6].y, s_xds[mb+_r0+7].y); \
          if (vn0) {                                                                          \
            int8 _is = intel_sub_group_i4_i4_matrix_mad_k64(_av0, FITQ2_LOAD_DEC8_SOA(swd0, 0, lane), (int8)(0)); \
            _is = intel_sub_group_i4_i4_matrix_mad_k64(_av1, FITQ2_LOAD_DEC8_SOA(swd0, 1, lane), _is); \
            float8 _delta = fma(_dv, convert_float8(_is), (float8)(BIAS_UNIT_F) * _yv);       \
            if (_r0 == 0) a0 += _delta; else if (_r0 == 8) a1 += _delta;                      \
            else if (_r0 == 16) a2 += _delta; else a3 += _delta;                              \
          }                                                                                   \
          if (vn1) {                                                                          \
            int8 _is = intel_sub_group_i4_i4_matrix_mad_k64(_av0, FITQ2_LOAD_DEC8_SOA(swd1, 0, lane), (int8)(0)); \
            _is = intel_sub_group_i4_i4_matrix_mad_k64(_av1, FITQ2_LOAD_DEC8_SOA(swd1, 1, lane), _is); \
            float8 _delta = fma(_dv, convert_float8(_is), (float8)(BIAS_UNIT_F) * _yv);       \
            if (_r0 == 0) b0 += _delta; else if (_r0 == 8) b1 += _delta;                      \
            else if (_r0 == 16) b2 += _delta; else b3 += _delta;                              \
          }                                                                                   \
        }                                                                                     \
      }                                                                                       \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
  }                                                                                           \
  if (m_loc_rem > 0) {                                                                        \
    if (vn0) {                                                                                \
      int out_n = (tr0 << 4) + lane;                                                          \
      if (out_n < N) {                                                                        \
        float sc = s_eff[out_n] * (SCALE_F);                                                  \
        FITQ2_IU4_128_STORE8(a0, 0);                                                          \
        if (m_loc_rem > 8)  FITQ2_IU4_128_STORE8(a1, 8);                                      \
        if (m_loc_rem > 16) FITQ2_IU4_128_STORE8(a2, 16);                                     \
        if (m_loc_rem > 24) FITQ2_IU4_128_STORE8(a3, 24);                                     \
      }                                                                                       \
    }                                                                                         \
    if (vn1) {                                                                                \
      int out_n = (tr1 << 4) + lane;                                                          \
      if (out_n < N) {                                                                        \
        float sc = s_eff[out_n] * (SCALE_F);                                                  \
        FITQ2_IU4_128_STORE8(b0, 0);                                                          \
        if (m_loc_rem > 8)  FITQ2_IU4_128_STORE8(b1, 8);                                      \
        if (m_loc_rem > 16) FITQ2_IU4_128_STORE8(b2, 16);                                     \
        if (m_loc_rem > 24) FITQ2_IU4_128_STORE8(b3, 24);                                     \
      }                                                                                       \
    }                                                                                         \
  }                                                                                           \
}

DEFINE_FITQ2_DPAS128X128_IU4(k_muse_fitq2_t2_dpas128x128_iu4,
    16u, 128, Fitq2KSupT2, fitq2_load_ksup_t2, fitq2_store_ksup_t2, fitq2_dec16_t2_s4_slm,
    FITQ2_SYAV_SCALE_S4, FITQ2_SYAV_BIAS_S4_UNIT)
DEFINE_FITQ2_DPAS128X128_IU4(k_muse_fitq2_t3_dpas128x128_iu4,
    24u, 192, Fitq2KSupT3, fitq2_load_ksup_t3, fitq2_store_ksup_t3, fitq2_dec16_t3_s4_slm,
    FITQ2_SYAV_SCALE_S4, FITQ2_SYAV_BIAS_S4_UNIT)
DEFINE_FITQ2_DPAS128X128_IU4(k_muse_fitq2_t3p5_dpas128x128_iu4,
    28u, 224, Fitq2KSupT3p5, fitq2_load_ksup_t3p5, fitq2_store_ksup_t3p5, fitq2_dec16_t3p5_s4_slm,
    FITQ2_T3P5_SCALE_S4, FITQ2_T3P5_BIAS_S4_UNIT)

// 6d. Fused t3 MLP gate+up DPAS.s4.s4 + SiLU + mlp_down.suh + FWHT128 + x_q4/x_ds
//     Grid: gx = H / 128, gy = ceil(M / 32); local = (128, 1, 1) = 8 simd16 subgroups.
//     Single subgroup-private s_wdec[8][256] reused for gate then up (and aliased as s_h),
//     tile-by-tile int32 c=0..1 accumulation, hoisted 16.0f scale, and looped epilogue.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m32_iu4(
    __global const uint* tiles_g,
    __global const float* s_eff_g,
    __global const uint* tiles_u,
    __global const float* s_eff_u,
    __global const uchar* x_q4,
    __global const float2* x_ds,
    __global const uchar* suh_bits_dn,
    __global uchar* x_q4_dn,
    __global float2* x_ds_dn,
    int M,
    int H,
    int K_pad,
    float clip) {
  int blk = (int)get_group_id(0);
  int m_base = (int)get_group_id(1) * 32;
  if ((blk << 7) >= H || m_base >= M) return;
  int m_rem = min(32, M - m_base);
  int lid = (int)get_local_id(0);
  int sg = lid >> 4;
  int lane = lid & 15;
  int tr = (blk << 3) + sg;
  const uint tw_u32 = 24u;
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;
  __global const uint* rg = tiles_g + (size_t)tr * row_stride;
  __global const uint* ru = tiles_u + (size_t)tr * row_stride;
  __global const uint* x_u32 = (__global const uint*)x_q4;
  int row_stride_u32 = K_pad >> 3;
  int n_ksup = K_pad >> 7;

  /* 2 KiB A + 256 B x_ds + 6 KiB raw B + 8 KiB decoded s4 B (reused as 4 KiB s_h) = 16.25 KiB. */
  __local short __attribute__((aligned(4))) s_xq[32][32];
  __local float2 s_xds[32];
  __local uint __attribute__((aligned(16))) s_w[8][192];
  __local uint __attribute__((aligned(16))) s_wdec[8][256];
  __local uint* sw = s_w[sg];
  __local uint* sw_dec = s_wdec[sg];

  float8 ag0 = (float8)(0.0f), ag1 = (float8)(0.0f), ag2 = (float8)(0.0f), ag3 = (float8)(0.0f);
  float8 au0 = (float8)(0.0f), au1 = (float8)(0.0f), au2 = (float8)(0.0f), au3 = (float8)(0.0f);

  #define _M32_IU4_TILE(ACC, R0)                                                              \
    do {                                                                                      \
      int8 _isum = intel_sub_group_i4_i4_matrix_mad_k64(                                      \
          FITQ2_IU4_LOAD_A_SLM((R0), lane), FITQ2_LOAD_DEC8_SOA(sw_dec, 0, lane), (int8)(0)); \
      _isum = intel_sub_group_i4_i4_matrix_mad_k64(                                           \
          FITQ2_IU4_LOAD_A_SLM((R0), 16 + lane), FITQ2_LOAD_DEC8_SOA(sw_dec, 1, lane), _isum);\
      float8 _dv = (float8)(s_xds[(R0)+0].x, s_xds[(R0)+1].x, s_xds[(R0)+2].x, s_xds[(R0)+3].x, \
                            s_xds[(R0)+4].x, s_xds[(R0)+5].x, s_xds[(R0)+6].x, s_xds[(R0)+7].x); \
      float8 _yv = (float8)(s_xds[(R0)+0].y, s_xds[(R0)+1].y, s_xds[(R0)+2].y, s_xds[(R0)+3].y, \
                            s_xds[(R0)+4].y, s_xds[(R0)+5].y, s_xds[(R0)+6].y, s_xds[(R0)+7].y); \
      (ACC) = fma(_dv, convert_float8(_isum), (ACC));                                         \
      (ACC) = fma((float8)(FITQ2_SYAV_BIAS_S4_UNIT), _yv, (ACC));                             \
    } while (0)
  #define _M32_IU4_PASS(RPTR, A0, A1, A2, A3)                                                 \
    do {                                                                                      \
      fitq2_store_ksup_t3(sw, fitq2_load_ksup_t3((RPTR) + (size_t)ks * 192u, lane), lane);    \
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                 \
      __attribute__((opencl_unroll_hint(1)))                                                  \
      for (int c = 0; c < 2; ++c) {                                                           \
        __local const uint* _t0 = sw + (size_t)(4 * c) * 24u;                                 \
        uint2 _w0 = fitq2_dec16_t3_s4_slm(_t0, (uint)lane);                                   \
        uint2 _w1 = fitq2_dec16_t3_s4_slm(_t0 + 24u, (uint)lane);                             \
        uint2 _w2 = fitq2_dec16_t3_s4_slm(_t0 + 48u, (uint)lane);                             \
        uint2 _w3 = fitq2_dec16_t3_s4_slm(_t0 + 72u, (uint)lane);                             \
        FITQ2_STORE_DEC8_SOA(sw_dec, c, _w0.x, _w0.y, _w1.x, _w1.y, _w2.x, _w2.y, _w3.x, _w3.y, lane); \
      }                                                                                       \
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                 \
      _M32_IU4_TILE((A0), 0);                                                                 \
      if (m_rem > 8)  _M32_IU4_TILE((A1), 8);                                                 \
      if (m_rem > 16) _M32_IU4_TILE((A2), 16);                                                \
      if (m_rem > 24) _M32_IU4_TILE((A3), 24);                                                \
    } while (0)

  __attribute__((opencl_unroll_hint(1)))
  for (int ks = 0; ks < n_ksup; ++ks) {
    int ks_u32 = ks << 4;
    for (int idx = lid; idx < 32 * 16; idx += 128) {
      int mr = idx >> 4;
      int u_col = idx & 15;
      uint v = (mr < m_rem)
                   ? x_u32[(size_t)(m_base + mr) * (size_t)row_stride_u32 + ks_u32 + u_col]
                   : 0u;
      ((__local uint*)s_xq[mr])[u_col] = v;
    }
    if (lid < 32) {
      s_xds[lid] = (lid < m_rem)
                       ? x_ds[(size_t)(m_base + lid) * (size_t)n_ksup + (size_t)ks]
                       : (float2)(0.0f, 0.0f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    _M32_IU4_PASS(rg, ag0, ag1, ag2, ag3);
    _M32_IU4_PASS(ru, au0, au1, au2, au3);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  #undef _M32_IU4_PASS
  #undef _M32_IU4_TILE

  __local float* s_h_f = (__local float*)s_wdec;
  int col = (blk << 7) + (sg << 4) + lane;
  float sc_g = s_eff_g[col] * FITQ2_SYAV_SCALE_S4;
  float sc_u = s_eff_u[col] * FITQ2_SYAV_SCALE_S4;
  float sgn_dn = (suh_bits_dn != 0) ? fitq2_sign_at(suh_bits_dn, col) : 1.0f;
  int h_c = (sg << 4) + lane;

  __attribute__((opencl_unroll_hint(1)))
  for (int pass = 0; pass < 4; ++pass) {
    int r_off = pass << 3;
    if (r_off < m_rem) {
      float8 ga = (pass == 0) ? ag0 : ((pass == 1) ? ag1 : ((pass == 2) ? ag2 : ag3));
      float8 ua = (pass == 0) ? au0 : ((pass == 1) ? au1 : ((pass == 2) ? au2 : au3));
      float gv[8] = {ga.s0, ga.s1, ga.s2, ga.s3, ga.s4, ga.s5, ga.s6, ga.s7};
      float uv[8] = {ua.s0, ua.s1, ua.s2, ua.s3, ua.s4, ua.s5, ua.s6, ua.s7};
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        float g = gv[r] * sc_g;
        s_h_f[r * 128 + h_c] = (g / (1.0f + exp(-g))) * (uv[r] * sc_u) * sgn_dn;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      int gm = m_base + r_off + sg;
      if (gm < M) {
        float v[8];
        int h0 = lane << 3;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = s_h_f[sg * 128 + h0 + i];
        if (suh_bits_dn != 0) fitq2_fwht128_simd16(v, lane);
        fitq2_quant_store_s4_simd16(
            (float8)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]),
            clip, x_q4_dn, x_ds_dn, gm, blk, H, H >> 7, lane);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
  }
}

// 6e. M=64 fused FITQ2 (t3 / t3p5 / mixed) MLP gate+up DPAS.s4.s4 + SiLU + mlp_down.suh + FWHT128 + x_q4/x_ds
//     bx=256 (16 sg = 2 M-halves x 8 N-tiles), shares s_w[8] across BOTH M-halves (2x less DRAM)!
//     Grid: gx = H / 128, gy = ceil(M / 64); local = (256, 1, 1).
#define DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_M64_IU4(KNAME, TW_G, KSUP_G, KSUP_T_G, LD_G, ST_G, DEC_G, SC_G, BIAS_G, \
                                                  TW_U, KSUP_U, KSUP_T_U, LD_U, ST_U, DEC_U, SC_U, BIAS_U, SW_W) \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles_g,                                                             \
    __global const float* s_eff_g,                                                            \
    __global const uint* tiles_u,                                                             \
    __global const float* s_eff_u,                                                            \
    __global const uchar* x_q4,                                                               \
    __global const float2* x_ds,                                                              \
    __global const uchar* suh_bits_dn,                                                        \
    __global uchar* x_q4_dn,                                                                  \
    __global float2* x_ds_dn,                                                                 \
    int M, int H, int K_pad, float clip) {                                                    \
  int blk = (int)get_group_id(0);                                                             \
  int m_tile = (int)get_group_id(1) * 64;                                                     \
  if ((blk << 7) >= H || m_tile >= M) return;                                                 \
  int m_tile_rem = min(64, M - m_tile);                                                       \
  int lid = (int)get_local_id(0);                                                             \
  int sg = lid >> 4;                                                                          \
  int lane = lid & 15;                                                                        \
  int n_grp = sg & 7;                                                                         \
  int m_grp = sg >> 3;                                                                        \
  int mb = m_grp * 32;                                                                        \
  int m_base = m_tile + mb;                                                                   \
  int m_rem = max(0, min(32, M - m_base));                                                    \
  int tr = (blk << 3) + n_grp;                                                                \
  size_t row_stride_g = (size_t)(K_pad >> 4) * (size_t)(TW_G);                                \
  size_t row_stride_u = (size_t)(K_pad >> 4) * (size_t)(TW_U);                                \
  __global const uint* rg = tiles_g + (size_t)tr * row_stride_g;                              \
  __global const uint* ru = tiles_u + (size_t)tr * row_stride_u;                              \
  __global const uint* x_u32 = (__global const uint*)x_q4;                                    \
  int row_stride_u32 = K_pad >> 3;                                                            \
  int n_ksup = K_pad >> 7;                                                                    \
                                                                                              \
  /* 4 KiB s_xq + 0.5 KiB s_xds + 14 KiB s_w_raw[2] + 8 KiB 1-c s_wdec[2] = 26.5 KiB (<32 KiB -> 2 WGs/Xe-core!). */ \
  __local short __attribute__((aligned(16))) s_xq[64][32];                                    \
  __local float2 s_xds[64];                                                                   \
  __local uint __attribute__((aligned(16))) s_w_raw[2][8][SW_W];                              \
  __local uint __attribute__((aligned(16))) s_wdec[2][8][128];                                \
  __local uint* sw_g = s_w_raw[0][n_grp];                                                     \
  __local uint* sw_u = s_w_raw[1][n_grp];                                                     \
  __local uint* swg = s_wdec[0][n_grp];                                                       \
  __local uint* swu = s_wdec[1][n_grp];                                                       \
                                                                                              \
  float8 ag0 = (float8)(0.0f), ag1 = (float8)(0.0f), ag2 = (float8)(0.0f), ag3 = (float8)(0.0f); \
  float8 au0 = (float8)(0.0f), au1 = (float8)(0.0f), au2 = (float8)(0.0f), au3 = (float8)(0.0f); \
                                                                                              \
  if (n_ksup > 0) {                                                                           \
    int mr = lid >> 2;                                                                        \
    int u4 = lid & 3;                                                                         \
    __attribute__((opencl_unroll_hint(1)))                                                    \
    for (int ks = 0; ks < n_ksup; ++ks) {                                                     \
      int ks_u32 = ks << 4;                                                                   \
      ((__local uint4*)s_xq[mr])[u4] = (mr < m_tile_rem)                                      \
          ? *((__global const uint4*)(x_u32 + (size_t)(m_tile + mr) * (size_t)row_stride_u32 + ks_u32 + (u4 << 2))) \
          : (uint4)(0u);                                                                      \
      if (lid < 64) {                                                                         \
        s_xds[lid] = (lid < m_tile_rem)                                                       \
            ? x_ds[(size_t)(m_tile + lid) * (size_t)n_ksup + (size_t)ks]                      \
            : (float2)(0.0f, 0.0f);                                                           \
      }                                                                                       \
      if (m_grp == 0) {                                                                       \
        ST_G(sw_g, LD_G(rg + (size_t)ks * (size_t)(KSUP_G), lane), lane);                     \
      } else {                                                                                \
        ST_U(sw_u, LD_U(ru + (size_t)ks * (size_t)(KSUP_U), lane), lane);                     \
      }                                                                                       \
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                 \
      __attribute__((opencl_unroll_hint(1)))                                                  \
      for (int c = 0; c < 2; ++c) {                                                           \
        if (m_grp == 0) {                                                                     \
          __local const uint* tg0 = sw_g + (size_t)(4 * c) * (size_t)(TW_G);                  \
          uint2 w0 = DEC_G(tg0, (uint)lane);                                                  \
          uint2 w1 = DEC_G(tg0 + (TW_G), (uint)lane);                                         \
          uint2 w2 = DEC_G(tg0 + 2u * (TW_G), (uint)lane);                                    \
          uint2 w3 = DEC_G(tg0 + 3u * (TW_G), (uint)lane);                                    \
          FITQ2_STORE_DEC8_SOA(swg, 0, w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y, lane); \
        } else {                                                                              \
          __local const uint* tu0 = sw_u + (size_t)(4 * c) * (size_t)(TW_U);                  \
          uint2 w0 = DEC_U(tu0, (uint)lane);                                                  \
          uint2 w1 = DEC_U(tu0 + (TW_U), (uint)lane);                                         \
          uint2 w2 = DEC_U(tu0 + 2u * (TW_U), (uint)lane);                                    \
          uint2 w3 = DEC_U(tu0 + 3u * (TW_U), (uint)lane);                                    \
          FITQ2_STORE_DEC8_SOA(swu, 0, w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y, lane); \
        }                                                                                     \
        barrier(CLK_LOCAL_MEM_FENCE);                                                         \
        if (m_rem > 0) {                                                                      \
          int8 bg = FITQ2_LOAD_DEC8_SOA(swg, 0, lane);                                        \
          int8 bu = FITQ2_LOAD_DEC8_SOA(swu, 0, lane);                                        \
          int ko = (c << 4) + lane;                                                           \
          __attribute__((opencl_unroll_hint(4)))                                              \
          for (int _r0 = 0; _r0 < 32; _r0 += 8) {                                             \
            if (_r0 == 0 || m_rem > _r0) {                                                    \
              short8 _av = FITQ2_IU4_LOAD_A_SLM(mb + _r0, ko);                                \
              float8 _dv = (float8)(s_xds[mb+_r0+0].x, s_xds[mb+_r0+1].x, s_xds[mb+_r0+2].x, s_xds[mb+_r0+3].x, \
                                    s_xds[mb+_r0+4].x, s_xds[mb+_r0+5].x, s_xds[mb+_r0+6].x, s_xds[mb+_r0+7].x); \
              float8 _dg = _dv * convert_float8(intel_sub_group_i4_i4_matrix_mad_k64(_av, bg, (int8)(0))); \
              float8 _du = _dv * convert_float8(intel_sub_group_i4_i4_matrix_mad_k64(_av, bu, (int8)(0))); \
              if (c == 0) {                                                                   \
                float8 _yv = (float8)(s_xds[mb+_r0+0].y, s_xds[mb+_r0+1].y, s_xds[mb+_r0+2].y, s_xds[mb+_r0+3].y, \
                                      s_xds[mb+_r0+4].y, s_xds[mb+_r0+5].y, s_xds[mb+_r0+6].y, s_xds[mb+_r0+7].y); \
                _dg = fma((float8)(BIAS_G), _yv, _dg);                                        \
                _du = fma((float8)(BIAS_U), _yv, _du);                                        \
              }                                                                               \
              if (_r0 == 0) { ag0 += _dg; au0 += _du; }                                       \
              else if (_r0 == 8) { ag1 += _dg; au1 += _du; }                                  \
              else if (_r0 == 16) { ag2 += _dg; au2 += _du; }                                 \
              else { ag3 += _dg; au3 += _du; }                                                \
            }                                                                                 \
          }                                                                                   \
        }                                                                                     \
        barrier(CLK_LOCAL_MEM_FENCE);                                                         \
      }                                                                                       \
    }                                                                                         \
  }                                                                                           \
                                                                                              \
  /* Reuse dead s_w_raw (12-14 KiB >= 8 KiB == 16 * 128 floats) as s_h_f. */                  \
  __local float* s_h_f = (__local float*)s_w_raw;                                             \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  int col = (blk << 7) + (n_grp << 4) + lane;                                                 \
  float sc_g = s_eff_g[col] * (SC_G);                                                         \
  float sc_u = s_eff_u[col] * (SC_U);                                                         \
  float sgn_dn = (suh_bits_dn != 0) ? fitq2_sign_at(suh_bits_dn, col) : 1.0f;                 \
  int h_c = (n_grp << 4) + lane;                                                              \
  __attribute__((opencl_unroll_hint(1)))                                                      \
  for (int pass = 0; pass < 4; ++pass) {                                                      \
    int r_off = pass << 3;                                                                    \
    if (r_off < m_rem) {                                                                      \
      float8 ga = (pass == 0) ? ag0 : ((pass == 1) ? ag1 : ((pass == 2) ? ag2 : ag3));        \
      float8 ua = (pass == 0) ? au0 : ((pass == 1) ? au1 : ((pass == 2) ? au2 : au3));        \
      float gv[8] = {ga.s0, ga.s1, ga.s2, ga.s3, ga.s4, ga.s5, ga.s6, ga.s7};                 \
      float uv[8] = {ua.s0, ua.s1, ua.s2, ua.s3, ua.s4, ua.s5, ua.s6, ua.s7};                 \
      for (int r = 0; r < 8; ++r) {                                                           \
        float g = gv[r] * sc_g;                                                               \
        s_h_f[(m_grp * 8 + r) * 128 + h_c] = (g / (1.0f + native_exp(-g))) * (uv[r] * sc_u) * sgn_dn; \
      }                                                                                       \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    int gm = m_tile + (m_grp * 32) + r_off + n_grp;                                           \
    if (gm < M) {                                                                             \
      float v[8];                                                                             \
      int h0 = lane << 3;                                                                     \
      for (int i = 0; i < 8; ++i) v[i] = s_h_f[(m_grp * 8 + n_grp) * 128 + h0 + i];           \
      if (suh_bits_dn != 0) fitq2_fwht128_simd16(v, lane);                                    \
      fitq2_quant_store_s4_simd16(                                                            \
          (float8)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]),                           \
          clip, x_q4_dn, x_ds_dn, gm, blk, H, H >> 7, lane);                                  \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
  }                                                                                           \
}

DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_M64_IU4(k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m64_iu4,
    24u, 192, Fitq2KSupT3, fitq2_load_ksup_t3, fitq2_store_ksup_t3, fitq2_dec16_t3_s4_slm, FITQ2_SYAV_SCALE_S4, FITQ2_SYAV_BIAS_S4_UNIT,
    24u, 192, Fitq2KSupT3, fitq2_load_ksup_t3, fitq2_store_ksup_t3, fitq2_dec16_t3_s4_slm, FITQ2_SYAV_SCALE_S4, FITQ2_SYAV_BIAS_S4_UNIT, 192)
DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_M64_IU4(k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x_m64_iu4,
    28u, 224, Fitq2KSupT3p5, fitq2_load_ksup_t3p5, fitq2_store_ksup_t3p5, fitq2_dec16_t3p5_s4_slm, FITQ2_T3P5_SCALE_S4, FITQ2_T3P5_BIAS_S4_UNIT,
    28u, 224, Fitq2KSupT3p5, fitq2_load_ksup_t3p5, fitq2_store_ksup_t3p5, fitq2_dec16_t3p5_s4_slm, FITQ2_T3P5_SCALE_S4, FITQ2_T3P5_BIAS_S4_UNIT, 224)
DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_M64_IU4(k_muse_fitq2_t3_t3p5_mlp_gu_swiglu_prep_x_m64_iu4,
    24u, 192, Fitq2KSupT3, fitq2_load_ksup_t3, fitq2_store_ksup_t3, fitq2_dec16_t3_s4_slm, FITQ2_SYAV_SCALE_S4, FITQ2_SYAV_BIAS_S4_UNIT,
    28u, 224, Fitq2KSupT3p5, fitq2_load_ksup_t3p5, fitq2_store_ksup_t3p5, fitq2_dec16_t3p5_s4_slm, FITQ2_T3P5_SCALE_S4, FITQ2_T3P5_BIAS_S4_UNIT, 224)
DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_M64_IU4(k_muse_fitq2_t3p5_t3_mlp_gu_swiglu_prep_x_m64_iu4,
    28u, 224, Fitq2KSupT3p5, fitq2_load_ksup_t3p5, fitq2_store_ksup_t3p5, fitq2_dec16_t3p5_s4_slm, FITQ2_T3P5_SCALE_S4, FITQ2_T3P5_BIAS_S4_UNIT,
    24u, 192, Fitq2KSupT3, fitq2_load_ksup_t3, fitq2_store_ksup_t3, fitq2_dec16_t3_s4_slm, FITQ2_SYAV_SCALE_S4, FITQ2_SYAV_BIAS_S4_UNIT, 224)

// 6f. M=128 fused FITQ2 (t3 / t3p5 / mixed) MLP gate+up DPAS.s4.s4 + SiLU + mlp_down.suh + FWHT128 + x_q4/x_ds
//     bx=512 (32 sg = 4 M-groups of 32 rows x 8 N-tiles):
//     - 2x less DRAM weight reads vs m64_iu4 (gy = ceil(M/128) instead of ceil(M/64))
//     - Parallel gate & up decode: m_grp==0 decodes gate while m_grp==1 simultaneously decodes up!
//     - 1 coalesced uint4 activation load per thread across all 512 threads (s_xq[128][32]).
//     - Total SLM = 39 KiB (<= 64 KiB Battlemage SLM), GRF=128, 0 spills.
#define DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_M128_IU4(KNAME, TW_G, KSUP_G, KSUP_T_G, LD_G, ST_G, DEC_G, SC_G, BIAS_G, \
                                                   TW_U, KSUP_U, KSUP_T_U, LD_U, ST_U, DEC_U, SC_U, BIAS_U, SW_G, SW_U) \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles_g,                                                             \
    __global const float* s_eff_g,                                                            \
    __global const uint* tiles_u,                                                             \
    __global const float* s_eff_u,                                                            \
    __global const uchar* x_q4,                                                               \
    __global const float2* x_ds,                                                              \
    __global const uchar* suh_bits_dn,                                                        \
    __global uchar* x_q4_dn,                                                                  \
    __global float2* x_ds_dn,                                                                 \
    int M, int H, int K_pad, float clip) {                                                    \
  int blk = (int)get_group_id(0);                                                             \
  int m_tile = (int)get_group_id(1) * 128;                                                    \
  if ((blk << 7) >= H || m_tile >= M) return;                                                 \
  int m_tile_rem = min(128, M - m_tile);                                                      \
  int lid = (int)get_local_id(0);                                                             \
  int sg = lid >> 4;                                                                          \
  int lane = lid & 15;                                                                        \
  int n_grp = sg & 7;                                                                         \
  int m_grp = sg >> 3;                                                                        \
  int mb = m_grp * 32;                                                                        \
  int m_base = m_tile + mb;                                                                   \
  int m_rem = max(0, min(32, M - m_base));                                                    \
  int tr = (blk << 3) + n_grp;                                                                \
  size_t row_stride_g = (size_t)(K_pad >> 4) * (size_t)(TW_G);                                \
  size_t row_stride_u = (size_t)(K_pad >> 4) * (size_t)(TW_U);                                \
  __global const uint* rg = tiles_g + (size_t)tr * row_stride_g;                              \
  __global const uint* ru = tiles_u + (size_t)tr * row_stride_u;                              \
  __global const uint* x_u32 = (__global const uint*)x_q4;                                    \
  int row_stride_u32 = K_pad >> 3;                                                            \
  int n_ksup = K_pad >> 7;                                                                    \
                                                                                              \
  __local short __attribute__((aligned(16))) s_xq[128][32];                                   \
  __local float2 s_xds[128];                                                                  \
  __local uint __attribute__((aligned(16))) s_wg_raw[8][SW_G];                                \
  __local uint __attribute__((aligned(16))) s_wu_raw[8][SW_U];                                \
  __local uint __attribute__((aligned(16))) s_wdec[16][256];                                  \
  __local uint* swg_raw = s_wg_raw[n_grp];                                                    \
  __local uint* swu_raw = s_wu_raw[n_grp];                                                    \
  __local uint* swg = s_wdec[n_grp];                                                          \
  __local uint* swu = s_wdec[8 + n_grp];                                                      \
                                                                                              \
  float8 ag0 = (float8)(0.0f), ag1 = (float8)(0.0f), ag2 = (float8)(0.0f), ag3 = (float8)(0.0f); \
  float8 au0 = (float8)(0.0f), au1 = (float8)(0.0f), au2 = (float8)(0.0f), au3 = (float8)(0.0f); \
                                                                                              \
  if (n_ksup > 0) {                                                                           \
    __attribute__((opencl_unroll_hint(1)))                                                    \
    for (int ks = 0; ks < n_ksup; ++ks) {                                                     \
      int ks_u32 = ks << 4;                                                                   \
      int mr = lid >> 2;                                                                      \
      int u4 = lid & 3;                                                                       \
      uint4 xv = (mr < m_tile_rem)                                                            \
          ? *((__global const uint4*)(x_u32 + (size_t)(m_tile + mr) * (size_t)row_stride_u32 + ks_u32 + (u4 << 2))) \
          : (uint4)(0u);                                                                      \
      ((__local uint4*)s_xq[mr])[u4] = xv;                                                    \
      if (lid < 128) {                                                                        \
        s_xds[lid] = (lid < m_tile_rem)                                                       \
            ? x_ds[(size_t)(m_tile + lid) * (size_t)n_ksup + (size_t)ks]                      \
            : (float2)(0.0f, 0.0f);                                                           \
      }                                                                                       \
      if (m_grp == 0) {                                                                       \
        ST_G(swg_raw, LD_G(rg + (size_t)ks * (size_t)(KSUP_G), lane), lane);                  \
      } else if (m_grp == 1) {                                                                \
        ST_U(swu_raw, LD_U(ru + (size_t)ks * (size_t)(KSUP_U), lane), lane);                  \
      }                                                                                       \
      barrier(CLK_LOCAL_MEM_FENCE);                                                           \
      /* All 4 m_grps decode in parallel: 0=G c0, 1=U c0, 2=G c1, 3=U c1 -> 2x faster decode! */ \
      {                                                                                       \
        int dec_c = m_grp >> 1;                                                               \
        if ((m_grp & 1) == 0) {                                                               \
          __local const uint* tg0 = swg_raw + (size_t)(4 * dec_c) * (size_t)(TW_G);           \
          uint2 w0 = DEC_G(tg0, (uint)lane);                                                  \
          uint2 w1 = DEC_G(tg0 + (TW_G), (uint)lane);                                         \
          uint2 w2 = DEC_G(tg0 + 2u * (TW_G), (uint)lane);                                    \
          uint2 w3 = DEC_G(tg0 + 3u * (TW_G), (uint)lane);                                    \
          FITQ2_STORE_DEC8_SOA(swg, dec_c, w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y, lane); \
        } else {                                                                              \
          __local const uint* tu0 = swu_raw + (size_t)(4 * dec_c) * (size_t)(TW_U);           \
          uint2 w0 = DEC_U(tu0, (uint)lane);                                                  \
          uint2 w1 = DEC_U(tu0 + (TW_U), (uint)lane);                                         \
          uint2 w2 = DEC_U(tu0 + 2u * (TW_U), (uint)lane);                                    \
          uint2 w3 = DEC_U(tu0 + 3u * (TW_U), (uint)lane);                                    \
          FITQ2_STORE_DEC8_SOA(swu, dec_c, w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y, lane); \
        }                                                                                     \
      }                                                                                       \
      barrier(CLK_LOCAL_MEM_FENCE);                                                           \
      if (m_rem > 0) {                                                                        \
        __attribute__((opencl_unroll_hint(4)))                                                \
        for (int _r0 = 0; _r0 < 32; _r0 += 8) {                                               \
          if (_r0 == 0 || m_rem > _r0) {                                                      \
            short8 _av0 = FITQ2_IU4_LOAD_A_SLM(mb + _r0, lane);                               \
            short8 _av1 = FITQ2_IU4_LOAD_A_SLM(mb + _r0, 16 + lane);                          \
            int8 _ig = intel_sub_group_i4_i4_matrix_mad_k64(_av0, FITQ2_LOAD_DEC8_SOA(swg, 0, lane), (int8)(0)); \
            _ig = intel_sub_group_i4_i4_matrix_mad_k64(_av1, FITQ2_LOAD_DEC8_SOA(swg, 1, lane), _ig); \
            int8 _iu = intel_sub_group_i4_i4_matrix_mad_k64(_av0, FITQ2_LOAD_DEC8_SOA(swu, 0, lane), (int8)(0)); \
            _iu = intel_sub_group_i4_i4_matrix_mad_k64(_av1, FITQ2_LOAD_DEC8_SOA(swu, 1, lane), _iu); \
            float8 _dv = (float8)(s_xds[mb+_r0+0].x, s_xds[mb+_r0+1].x, s_xds[mb+_r0+2].x, s_xds[mb+_r0+3].x, \
                                  s_xds[mb+_r0+4].x, s_xds[mb+_r0+5].x, s_xds[mb+_r0+6].x, s_xds[mb+_r0+7].x); \
            float8 _yv = (float8)(s_xds[mb+_r0+0].y, s_xds[mb+_r0+1].y, s_xds[mb+_r0+2].y, s_xds[mb+_r0+3].y, \
                                  s_xds[mb+_r0+4].y, s_xds[mb+_r0+5].y, s_xds[mb+_r0+6].y, s_xds[mb+_r0+7].y); \
            float8 _dg = fma(_dv, convert_float8(_ig), (float8)(BIAS_G) * _yv);               \
            float8 _du = fma(_dv, convert_float8(_iu), (float8)(BIAS_U) * _yv);               \
            if (_r0 == 0) { ag0 += _dg; au0 += _du; }                                         \
            else if (_r0 == 8) { ag1 += _dg; au1 += _du; }                                    \
            else if (_r0 == 16) { ag2 += _dg; au2 += _du; }                                   \
            else { ag3 += _dg; au3 += _du; }                                                  \
          }                                                                                   \
        }                                                                                     \
      }                                                                                       \
      barrier(CLK_LOCAL_MEM_FENCE);                                                           \
    }                                                                                         \
  }                                                                                           \
                                                                                              \
  /* Reuse contiguous s_wdec (16 * 256 uints == 32 * 128 floats = 16 KiB) for 4 passes of 32 rows. */ \
  __local float* s_h_f = (__local float*)s_wdec;                                              \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  int col = (blk << 7) + (n_grp << 4) + lane;                                                 \
  float sc_g = s_eff_g[col] * (SC_G);                                                         \
  float sc_u = s_eff_u[col] * (SC_U);                                                         \
  float sgn_dn = (suh_bits_dn != 0) ? fitq2_sign_at(suh_bits_dn, col) : 1.0f;                 \
  int h_c = (n_grp << 4) + lane;                                                              \
  __attribute__((opencl_unroll_hint(1)))                                                      \
  for (int pass = 0; pass < 4; ++pass) {                                                      \
    int r_off = pass << 3;                                                                    \
    if (r_off < m_rem) {                                                                      \
      float8 ga = (pass == 0) ? ag0 : ((pass == 1) ? ag1 : ((pass == 2) ? ag2 : ag3));        \
      float8 ua = (pass == 0) ? au0 : ((pass == 1) ? au1 : ((pass == 2) ? au2 : au3));        \
      float gv[8] = {ga.s0, ga.s1, ga.s2, ga.s3, ga.s4, ga.s5, ga.s6, ga.s7};                 \
      float uv[8] = {ua.s0, ua.s1, ua.s2, ua.s3, ua.s4, ua.s5, ua.s6, ua.s7};                 \
      for (int r = 0; r < 8; ++r) {                                                           \
        float g = gv[r] * sc_g;                                                               \
        s_h_f[(m_grp * 8 + r) * 128 + h_c] = (g / (1.0f + native_exp(-g))) * (uv[r] * sc_u) * sgn_dn; \
      }                                                                                       \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    int gm = m_tile + (m_grp * 32) + r_off + n_grp;                                           \
    if (gm < M) {                                                                             \
      float v[8];                                                                             \
      int h0 = lane << 3;                                                                     \
      for (int i = 0; i < 8; ++i) v[i] = s_h_f[(m_grp * 8 + n_grp) * 128 + h0 + i];           \
      if (suh_bits_dn != 0) fitq2_fwht128_simd16(v, lane);                                    \
      fitq2_quant_store_s4_simd16(                                                            \
          (float8)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]),                           \
          clip, x_q4_dn, x_ds_dn, gm, blk, H, H >> 7, lane);                                  \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
  }                                                                                           \
}

DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_M128_IU4(k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m128_iu4,
    24u, 192, Fitq2KSupT3, fitq2_load_ksup_t3, fitq2_store_ksup_t3, fitq2_dec16_t3_s4_slm, FITQ2_SYAV_SCALE_S4, FITQ2_SYAV_BIAS_S4_UNIT,
    24u, 192, Fitq2KSupT3, fitq2_load_ksup_t3, fitq2_store_ksup_t3, fitq2_dec16_t3_s4_slm, FITQ2_SYAV_SCALE_S4, FITQ2_SYAV_BIAS_S4_UNIT, 192, 192)
DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_M128_IU4(k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x_m128_iu4,
    28u, 224, Fitq2KSupT3p5, fitq2_load_ksup_t3p5, fitq2_store_ksup_t3p5, fitq2_dec16_t3p5_s4_slm, FITQ2_T3P5_SCALE_S4, FITQ2_T3P5_BIAS_S4_UNIT,
    28u, 224, Fitq2KSupT3p5, fitq2_load_ksup_t3p5, fitq2_store_ksup_t3p5, fitq2_dec16_t3p5_s4_slm, FITQ2_T3P5_SCALE_S4, FITQ2_T3P5_BIAS_S4_UNIT, 224, 224)
DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_M128_IU4(k_muse_fitq2_t3_t3p5_mlp_gu_swiglu_prep_x_m128_iu4,
    24u, 192, Fitq2KSupT3, fitq2_load_ksup_t3, fitq2_store_ksup_t3, fitq2_dec16_t3_s4_slm, FITQ2_SYAV_SCALE_S4, FITQ2_SYAV_BIAS_S4_UNIT,
    28u, 224, Fitq2KSupT3p5, fitq2_load_ksup_t3p5, fitq2_store_ksup_t3p5, fitq2_dec16_t3p5_s4_slm, FITQ2_T3P5_SCALE_S4, FITQ2_T3P5_BIAS_S4_UNIT, 192, 224)
DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_M128_IU4(k_muse_fitq2_t3p5_t3_mlp_gu_swiglu_prep_x_m128_iu4,
    28u, 224, Fitq2KSupT3p5, fitq2_load_ksup_t3p5, fitq2_store_ksup_t3p5, fitq2_dec16_t3p5_s4_slm, FITQ2_T3P5_SCALE_S4, FITQ2_T3P5_BIAS_S4_UNIT,
    24u, 192, Fitq2KSupT3, fitq2_load_ksup_t3, fitq2_store_ksup_t3, fitq2_dec16_t3_s4_slm, FITQ2_SYAV_SCALE_S4, FITQ2_SYAV_BIAS_S4_UNIT, 224, 192)

// ---------------------------------------------------------------------------
// 8. Backwards-Compatible Single-WG XMX DPAS16/32 (used by runtime unit test)
//    4 subgroups = 64 thr -> 64 N-cols/WG, coalesced bursts in s_w[4], 0 K-barriers on B.
// ---------------------------------------------------------------------------
#define FITQ2_LEG_ST(ACC, OFF)                                                                \
  do { float _a[8] = {(ACC).s0,(ACC).s1,(ACC).s2,(ACC).s3,(ACC).s4,(ACC).s5,(ACC).s6,(ACC).s7}; \
       for (int _i = 0; _i < 8 && ((OFF)+_i) < m_rem; ++_i) {                                 \
         size_t _idx = (size_t)(m_base+(OFF)+_i)*(size_t)dst_stride + (size_t)(dst_col_off+out_n); \
         float _v = _a[_i] * sc;                                                              \
         if (add_mode) y_out[_idx] += _v; else y_out[_idx] = _v; } } while (0)

#define DEFINE_FITQ2_DPAS_LEGACY(KNAME, FIXED_CID, M_TILES)                                   \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles, __global const float* s_eff,                                  \
    __global const char* x_q8, __global const float2* x_ds,                                   \
    __global float* y_out,                                                                    \
    int M, int N, int K_pad,                                                                  \
    int dst_col_off, int dst_stride,                                                          \
    int code_id, int add_mode) {                                                              \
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
  int m_max = M - 1;                                                                          \
  int cid = (FIXED_CID >= 0) ? FIXED_CID : code_id;                                           \
  uint tw_u32 = (FIXED_CID == 2) ? 24u : ((FIXED_CID == 3) ? 28u : fitq2_tile_words(cid));    \
  size_t row_stride = (size_t)(K_pad >> 4) * (size_t)tw_u32;                                  \
  __global const uint* rt = valid_n ? (tiles + (size_t)tr * row_stride) : 0;                  \
  __global const ushort* x_u16 = (__global const ushort*)x_q8;                                \
  size_t row_i16 = (size_t)(K_pad >> 1);                                                      \
  int n_ksup = K_pad >> 7;                                                                    \
  __local uint __attribute__((aligned(16))) s_w[4][(FIXED_CID == 2) ? 192 : 224];             \
  __local uint* sw = s_w[sg];                                                                 \
  float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f); \
  if (valid_n) {                                                                              \
    if (FIXED_CID == 2) {                                                                     \
      FITQ2_KS_EVAL_LOOP_EX(M_TILES, 0, 1, FITQ2_LD_T3, FITQ2_ST_T3, Fitq2KSupT3, 24u, FITQ2_DC_T3, 1, 1); \
    } else if (FIXED_CID == 3) {                                                              \
      FITQ2_KS_EVAL_LOOP_EX(M_TILES, 0, 1, FITQ2_LD_T3P5, FITQ2_ST_T3P5, Fitq2KSupT3p5, 28u, FITQ2_DC_T3P5, 0, 1); \
    } else {                                                                                  \
      Fitq2WinParams wp = fitq2_make_win_params_cid(cid, (uint)lane);                         \
      FITQ2_KS_EVAL_LOOP_EX(M_TILES, 0, 1, FITQ2_LD_GEN, FITQ2_ST_GEN, Fitq2KSupT3p5, tw_u32, FITQ2_DC_GEN, (cid != 3 && cid != 4), 1); \
    }                                                                                         \
    int out_n = (tr << 4) + lane;                                                             \
    if (out_n < N) {                                                                          \
      float sc = s_eff[out_n];                                                                \
      FITQ2_LEG_ST(acc0, 0);                                                                  \
      if ((M_TILES) >= 2 && m_rem > 8) FITQ2_LEG_ST(acc1, 8);                                 \
      if ((M_TILES) >= 4 && m_rem > 16) FITQ2_LEG_ST(acc2, 16);                               \
      if ((M_TILES) >= 4 && m_rem > 24) FITQ2_LEG_ST(acc3, 24);                               \
    }                                                                                         \
  }                                                                                           \
}

DEFINE_FITQ2_DPAS_LEGACY(k_muse_fitq2_t3_dpas16, 2, 2)
DEFINE_FITQ2_DPAS_LEGACY(k_muse_fitq2_t3p5_dpas16, 3, 2)
DEFINE_FITQ2_DPAS_LEGACY(k_muse_fitq2_dpas16, -1, 2)

DEFINE_FITQ2_DPAS_LEGACY(k_muse_fitq2_t3_dpas32, 2, 4)
DEFINE_FITQ2_DPAS_LEGACY(k_muse_fitq2_t3p5_dpas32, 3, 4)
DEFINE_FITQ2_DPAS_LEGACY(k_muse_fitq2_dpas32, -1, 4)

// ---------------------------------------------------------------------------
// 11. Runtime Had128+g128 INT4 Shadow Kernels for Q8_0 Projections (o_proj)
//     Reuses fitq2_fwht128_simd16 + native Xe2 DPAS.s4 (600 TOPS on B70).
// ---------------------------------------------------------------------------

inline float fitq2_f16_to_f32(ushort h) {
  uint sign = ((uint)(h & 0x8000u)) << 16u;
  uint exp = (uint)((h >> 10u) & 0x1Fu);
  uint mant = (uint)(h & 0x03FFu);
  if (exp == 0u) {
    if (mant == 0u) return as_float(sign);
    float f = (float)mant * 5.960464477539063e-8f;
    return sign ? -f : f;
  }
  if (exp == 31u) return as_float(sign | 0x7F800000u | (mant << 13u));
  return as_float(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

inline void fitq2_had128_store_s4_scalar_d(
    float v[8], float clip,
    __global uchar* out_q4, __global float* out_d,
    int row, int blk, int K, int n_grp, int lane) {
  fitq2_fwht128_simd16(v, lane);
  float amax = fmax(fmax(fmax(fabs(v[0]), fabs(v[1])), fmax(fabs(v[2]), fabs(v[3]))),
                    fmax(fmax(fabs(v[4]), fabs(v[5])), fmax(fabs(v[6]), fabs(v[7]))));
  amax = sub_group_reduce_max(amax);
  float eff_clip = (clip > 0.0f) ? clip : 0.90f;
  float range = amax * eff_clip;
  float d = range * (1.0f / 7.0f);
  float inv = (range > 1e-30f) ? (7.0f / range) : 0.0f;
  uint pk = 0u;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int qi = clamp((int)rint(v[i] * inv), -7, 7);
    pk |= ((uint)(qi & 0xF)) << (uint)(i * 4);
  }
  if (lane == 0) out_d[(size_t)row * (size_t)n_grp + (size_t)blk] = d;
  ((__global uint*)out_q4)[(size_t)row * (size_t)(K >> 3) + (size_t)(blk << 4) + (size_t)lane] = pk;
}

// Offline/streaming GPU shadow packer: Q8_0 SoA [N, K] (K % 128 == 0) -> Had128+g128 signed int4 + FP32 scale.
// Grid: (K / 128, (N + 7) / 8, 1), Local: (128, 1, 1) = 8 simd16 subgroups.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_pack_q8_had128_q4(
    __global const char* w_qs,
    __global const ushort* w_d,
    int sc_stride,
    __global uchar* out_q4,
    __global float* out_d,
    int N,
    int K,
    float clip) {
  int lid = (int)get_local_id(0);
  int sg = lid >> 4;
  int lane = lid & 15;
  int n_grp = K >> 7;
  int g = (int)get_group_id(0);
  int row = (int)get_group_id(1) * 8 + sg;
  if (g >= n_grp || row >= N) return;

  size_t q8_off = (size_t)row * (size_t)K + (size_t)g * 128u + (size_t)(lane << 3);
  int sub_blk = g * 4 + (lane >> 2);
  float sc = fitq2_f16_to_f32(w_d[(size_t)row * (size_t)sc_stride + (size_t)sub_blk]);
  char8 qv = *((__global const char8*)(w_qs + q8_off));
  float v[8] = {
      (float)qv.s0 * sc, (float)qv.s1 * sc, (float)qv.s2 * sc, (float)qv.s3 * sc,
      (float)qv.s4 * sc, (float)qv.s5 * sc, (float)qv.s6 * sc, (float)qv.s7 * sc};
  fitq2_had128_store_s4_scalar_d(v, clip, out_q4, out_d, row, g, K, n_grp, lane);
}

// Activation quantizer: F32 [M, K] (K % 128 == 0) -> Had128+g128 signed int4 + FP32 scale.
// Grid: (((K / 128) + 7) / 8, M, 1), Local: (128, 1, 1) = 8 simd16 subgroups.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_quant_x_had128_q4(
    __global const float* x,
    __global uchar* out_q4,
    __global float* out_d,
    int M,
    int K,
    float clip) {
  int lid = (int)get_local_id(0);
  int sg = lid >> 4;
  int lane = lid & 15;
  int n_grp = K >> 7;
  int g = (int)get_group_id(0) * 8 + sg;
  int m = (int)get_group_id(1);
  if (m >= M || g >= n_grp) return;

  size_t x_off = (size_t)m * (size_t)K + (size_t)g * 128u + (size_t)(lane << 3);
  float4 v0 = *((__global const float4*)(x + x_off));
  float4 v1 = *((__global const float4*)(x + x_off + 4u));
  float v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
  fitq2_had128_store_s4_scalar_d(v, clip, out_q4, out_d, m, g, K, n_grp, lane);
}

// 128x128 Had128+g128 INT4 x INT4 XMX DPAS.s4 GEMM (600 TOPS on Xe2 B70).
// Grid: (ceil(N / 128), ceil(M / 128), 1), Local: (256, 1, 1) = 16 simd16 subgroups.
// 100% cooperative subgroup loads into 17.5 KiB bank-conflict-free SLM; 0 spills.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_mxfp4_wmma128x128_iu4(
    __global const uchar* w_q4,
    __global const float* w_q4d,
    __global const uchar* x_q4,
    __global const float* x_q4d,
    __global float* y,
    int M,
    int N,
    int K,
    int add_res) {
  int tile_n = (int)get_group_id(0) * 128;
  int tile_m = (int)get_group_id(1) * 128;
  if (tile_m >= M || tile_n >= N) return;
  int m_rem = min(128, M - tile_m);
  int n_rem = min(128, N - tile_n);

  int lid = (int)get_local_id(0);
  int sg = lid >> 4;
  int lane = lid & 15;
  int n_grp = sg & 3;
  int m_grp = sg >> 2;
  int mb = m_grp * 32;
  int nb0 = n_grp * 32;
  int nb1 = nb0 + 16;
  int m_loc_rem = max(0, min(32, m_rem - mb));
  int vn0 = (nb0 + lane < n_rem);
  int vn1 = (nb1 + lane < n_rem);

  __global const uint* w_u32 = (__global const uint*)w_q4;
  __global const uint* x_u32 = (__global const uint*)x_q4;
  size_t row_stride_u32 = (size_t)(K >> 3);
  int n_ksup = K >> 7;

  __local short __attribute__((aligned(16))) s_xq[128][32];
  __local float s_xd[128];
  __local uint __attribute__((aligned(16))) s_wq[128][17];
  __local float s_wd[128];

  float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f), a3 = (float8)(0.0f);
  float8 b0 = (float8)(0.0f), b1 = (float8)(0.0f), b2 = (float8)(0.0f), b3 = (float8)(0.0f);

  __attribute__((opencl_unroll_hint(1)))
  for (int ks = 0; ks < n_ksup; ++ks) {
    size_t ks_u32 = (size_t)(ks << 4);
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
      int idx = lid + step * 256;
      int mr = idx >> 2;
      int u4 = idx & 3;
      uint4 xv = (mr < m_rem)
          ? *((__global const uint4*)(x_u32 + (size_t)(tile_m + mr) * row_stride_u32 + ks_u32 + (size_t)(u4 << 2)))
          : (uint4)(0u);
      ((__local uint4*)s_xq[mr])[u4] = xv;
      uint4 wv = (mr < n_rem)
          ? *((__global const uint4*)(w_u32 + (size_t)(tile_n + mr) * row_stride_u32 + ks_u32 + (size_t)(u4 << 2)))
          : (uint4)(0u);
      s_wq[mr][(u4 << 2) + 0] = wv.x;
      s_wq[mr][(u4 << 2) + 1] = wv.y;
      s_wq[mr][(u4 << 2) + 2] = wv.z;
      s_wq[mr][(u4 << 2) + 3] = wv.w;
    }
    if (lid < 128) {
      s_xd[lid] = (lid < m_rem) ? x_q4d[(size_t)(tile_m + lid) * (size_t)n_ksup + (size_t)ks] : 0.0f;
    } else {
      int nr = lid - 128;
      s_wd[nr] = (nr < n_rem) ? w_q4d[(size_t)(tile_n + nr) * (size_t)n_ksup + (size_t)ks] : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (m_loc_rem > 0) {
      int w_r0 = nb0 + lane;
      int w_r1 = nb1 + lane;
      float wd0 = vn0 ? s_wd[w_r0] : 0.0f;
      float wd1 = vn1 ? s_wd[w_r1] : 0.0f;
      // Split k=0..63 (c=0) and k=64..127 (c=1) to keep live B-tile GRFs <= 16 (0 register spills).
      __attribute__((opencl_unroll_hint(1)))
      for (int c = 0; c < 2; ++c) {
        int u0 = c * 8;
        int k_off = (c << 4) + lane;
        int8 bw0 = vn0 ? as_int8((uint8)(s_wq[w_r0][u0 + 0], s_wq[w_r0][u0 + 1], s_wq[w_r0][u0 + 2], s_wq[w_r0][u0 + 3],
                                         s_wq[w_r0][u0 + 4], s_wq[w_r0][u0 + 5], s_wq[w_r0][u0 + 6], s_wq[w_r0][u0 + 7]))
                       : (int8)(0);
        int8 bw1 = vn1 ? as_int8((uint8)(s_wq[w_r1][u0 + 0], s_wq[w_r1][u0 + 1], s_wq[w_r1][u0 + 2], s_wq[w_r1][u0 + 3],
                                         s_wq[w_r1][u0 + 4], s_wq[w_r1][u0 + 5], s_wq[w_r1][u0 + 6], s_wq[w_r1][u0 + 7]))
                       : (int8)(0);
        __attribute__((opencl_unroll_hint(4)))
        for (int _r0 = 0; _r0 < 32; _r0 += 8) {
          if (_r0 == 0 || m_loc_rem > _r0) {
            short8 _av = FITQ2_IU4_LOAD_A_SLM(mb + _r0, k_off);
            float8 _dv = (float8)(s_xd[mb+_r0+0], s_xd[mb+_r0+1], s_xd[mb+_r0+2], s_xd[mb+_r0+3],
                                  s_xd[mb+_r0+4], s_xd[mb+_r0+5], s_xd[mb+_r0+6], s_xd[mb+_r0+7]);
            if (vn0) {
              int8 _is = intel_sub_group_i4_i4_matrix_mad_k64(_av, bw0, (int8)(0));
              float8 _delta = convert_float8(_is) * (_dv * wd0);
              if (_r0 == 0) a0 += _delta; else if (_r0 == 8) a1 += _delta;
              else if (_r0 == 16) a2 += _delta; else a3 += _delta;
            }
            if (vn1) {
              int8 _is = intel_sub_group_i4_i4_matrix_mad_k64(_av, bw1, (int8)(0));
              float8 _delta = convert_float8(_is) * (_dv * wd1);
              if (_r0 == 0) b0 += _delta; else if (_r0 == 8) b1 += _delta;
              else if (_r0 == 16) b2 += _delta; else b3 += _delta;
            }
          }
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (m_loc_rem > 0) {
    if (vn0) {
      int out_n = tile_n + nb0 + lane;
      float8 avs[4] = {a0, a1, a2, a3};
      for (int q = 0; q < 4; ++q) {
        int rbase = q * 8;
        if (rbase >= m_loc_rem) break;
        float vals[8] = {avs[q].s0, avs[q].s1, avs[q].s2, avs[q].s3,
                         avs[q].s4, avs[q].s5, avs[q].s6, avs[q].s7};
        for (int i = 0; i < 8 && (rbase + i) < m_loc_rem; ++i) {
          size_t idx = (size_t)(tile_m + mb + rbase + i) * (size_t)N + (size_t)out_n;
          if (add_res) y[idx] += vals[i]; else y[idx] = vals[i];
        }
      }
    }
    if (vn1) {
      int out_n = tile_n + nb1 + lane;
      float8 bvs[4] = {b0, b1, b2, b3};
      for (int q = 0; q < 4; ++q) {
        int rbase = q * 8;
        if (rbase >= m_loc_rem) break;
        float vals[8] = {bvs[q].s0, bvs[q].s1, bvs[q].s2, bvs[q].s3,
                         bvs[q].s4, bvs[q].s5, bvs[q].s6, bvs[q].s7};
        for (int i = 0; i < 8 && (rbase + i) < m_loc_rem; ++i) {
          size_t idx = (size_t)(tile_m + mb + rbase + i) * (size_t)N + (size_t)out_n;
          if (add_res) y[idx] += vals[i]; else y[idx] = vals[i];
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Block activations ("x8"): eight rows by 32 columns stored as one 256-byte block, the exact operand of one dpas.8x8,
// so one load replaces eight and nothing is reshuffled. Row block r8, column block kb sits at (r8 * (K_pad >> 5) + kb) * 256.
// Scales: 64 rows of one 128-column step lie together, ((m >> 6) * n_ksup + ks) * 64 + (m & 63).
// Same int8 values and the same sums as the row-major kernels above: gate, up and the 16- and 32-row down are bit-identical.
//
// The loads must be in flight while the thread unpacks. Laid out this way but fetched on demand, these were slower
// than the row-major kernels.
// ---------------------------------------------------------------------------
#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable

typedef struct { uint8 a; uint4 b; uint2 c; } X8Raw_t3p5;  // one 128-column step of 16 rows: 8 trellis tiles of 28 words
inline X8Raw_t3p5 x8_load_t3p5(__global const uint* p) {
  X8Raw_t3p5 r;
  r.a = intel_sub_group_block_read8(p);
  r.b = intel_sub_group_block_read4(p + 128);
  r.c = intel_sub_group_block_read2(p + 192);
  return r;
}
inline void x8_store_t3p5(__local uint* s, X8Raw_t3p5 r) {
  intel_sub_group_block_write8(s, r.a);
  intel_sub_group_block_write4(s + 128, r.b);
  intel_sub_group_block_write2(s + 192, r.c);
}

typedef struct { uint8 a; } X8Raw_t2;  // the same step in the 2-bit code: 8 tiles of 16 words
inline X8Raw_t2 x8_load_t2(__global const uint* p) { X8Raw_t2 r; r.a = intel_sub_group_block_read8(p); return r; }
inline void x8_store_t2(__local uint* s, X8Raw_t2 r) { intel_sub_group_block_write8(s, r.a); }

// Each half of a lane reads its own two words, worked out once per thread. The start bit is never a multiple of 32.
typedef struct { uint j0, j1, k0, k1, sa, ta, sb, tb; } X8Win;
inline X8Win x8_win(uint r) {
  X8Win w;
  uint a = (24u * r + 366u) % 384u, b = (24u * r + 378u) % 384u;
  w.j0 = a >> 5; w.j1 = (w.j0 == 11u) ? 0u : w.j0 + 1u;
  w.k0 = b >> 5; w.k1 = (w.k0 == 11u) ? 0u : w.k0 + 1u;
  w.sa = a & 31u; w.ta = 32u - w.sa; w.sb = b & 31u; w.tb = 32u - w.sb;
  return w;
}
inline uint x8_codes(uint a, uint f4) {
  uint hi = (a >> 4) & 0x0F0F0F0Fu;
  return ((a - hi * 15u) + f4 + 0x6B6B6B6Bu) ^ 0x80808080u;
}
inline uint4 x8_dec_t3p5(__local const uint* tw, X8Win w, uint lane) {
  uint a = (tw[w.j0] << w.sa) | (tw[w.j1] >> w.ta), b = (tw[w.k0] << w.sb) | (tw[w.k1] >> w.tb), fw = tw[12u + lane];
  return (uint4)(x8_codes((a >> 8) * 0xA4B0A0D3u, (fw << 2) & 0x0C0C0C0Cu),
                 x8_codes(((a >> 2) & 0x00FFFFFFu) * 0x56A38BFBu, fw & 0x0C0C0C0Cu),
                 x8_codes((b >> 8) * 0x67BC822Du, (fw >> 2) & 0x0C0C0C0Cu),
                 x8_codes(((b >> 2) & 0x00FFFFFFu) * 0xED744423u, (fw >> 4) & 0x0C0C0C0Cu));
}

inline void x8_fwht128_quant_store(float v[8], int has_suh, __global uchar* x8, __global float* x_dt, __global float* x_yt,
                                   int m, int blk, int K_pad, int lane) {
  if (has_suh) fitq2_fwht128_simd16(v, lane);
  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmax(amax, fabs(v[i]));
  amax = sub_group_reduce_max(amax);
  float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  uint pk[2] = {0u, 0u};
  int qsum = 0;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int q = clamp((int)rint(v[i] * inv_d), -127, 127);
    pk[i >> 2] |= ((uint)q & 0xFFu) << ((i & 3) * 8);
    qsum += q;
  }
  float d = amax * (1.0f / 127.0f);
  size_t so = ((size_t)(m >> 6) * (size_t)(K_pad >> 7) + (size_t)blk) * 64u + (size_t)(m & 63);
  if (x_yt != 0) qsum = sub_group_reduce_add(qsum);
  if (lane == 0) x_dt[so] = d;
  if (lane == 0 && x_yt != 0) x_yt[so] = d * (float)qsum;
  size_t o = (((size_t)(m >> 3) * (size_t)(K_pad >> 5) + (size_t)(blk * 4 + (lane >> 2))) << 8) +
             (size_t)(((m & 7) << 5) + ((lane & 3) << 3));
  *(__global uint2*)(x8 + o) = (uint2)(pk[0], pk[1]);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k_muse_fitq2_prep_x8(
    __global const float* x_f32, __global const uchar* suh_bits, __global uchar* x8, __global float* x_dt,
    __global float* x_yt, int M, int logical_K, int K_pad) {
  int lid = (int)get_local_id(0), lane = lid & 15;
  int blk = (int)get_group_id(0) * 8 + (lid >> 4), m = (int)get_group_id(1);
  if (m >= M || (blk << 7) >= K_pad) return;
  int c0 = (blk << 7) + (lane << 3);
  __global const float* xm = x_f32 + (size_t)m * (size_t)logical_K;
  float v[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int c = c0 + i;
    float val = (c < logical_K) ? xm[c] : 0.0f;
    v[i] = (suh_bits != 0 && c < logical_K) ? (val * fitq2_sign_at(suh_bits, c)) : val;
  }
  x8_fwht128_quant_store(v, suh_bits != 0, x8, x_dt, x_yt, m, blk, K_pad, lane);
}

#define X8_DEC_t3p5(T) x8_dec_t3p5(sw + (T) * 28, wp, (uint)lane)
#define X8_DEC_t2(T) fitq2_dec16_t2_slm(sw + (T) * 16, (uint)lane)
// Four trellis tiles at a time, one stage for all four before the next: done tile by tile, each step waits on the last.
// Gate and up only: 11 to 15% sooner there, but the one-matrix and Q+gate kernels lost up to 8%.
inline void x8_dec4_t3p5(__local const uint* sw, X8Win w, uint lane, int8* b0, int8* b1) {
  uint a[4], b[4], f[4], p[16];
  #pragma unroll
  for (int t = 0; t < 4; ++t) { __local const uint* tw = sw + t * 28; a[t] = tw[w.j0]; p[t] = tw[w.j1]; b[t] = tw[w.k0]; p[4 + t] = tw[w.k1]; f[t] = tw[12u + lane]; }
  #pragma unroll
  for (int t = 0; t < 4; ++t) { a[t] = (a[t] << w.sa) | (p[t] >> w.ta); b[t] = (b[t] << w.sb) | (p[4 + t] >> w.tb); }
  #pragma unroll
  for (int t = 0; t < 4; ++t) { p[t * 4] = a[t] >> 8; p[t * 4 + 1] = (a[t] >> 2) & 0x00FFFFFFu; p[t * 4 + 2] = b[t] >> 8; p[t * 4 + 3] = (b[t] >> 2) & 0x00FFFFFFu; }
  #pragma unroll
  for (int t = 0; t < 4; ++t) { p[t * 4] *= 0xA4B0A0D3u; p[t * 4 + 1] *= 0x56A38BFBu; p[t * 4 + 2] *= 0x67BC822Du; p[t * 4 + 3] *= 0xED744423u; }
  uint h[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) h[i] = p[i] >> 4;
  #pragma unroll
  for (int i = 0; i < 16; ++i) h[i] &= 0x0F0F0F0Fu;
  #pragma unroll
  for (int i = 0; i < 16; ++i) p[i] -= h[i] * 15u;
  #pragma unroll
  for (int t = 0; t < 4; ++t) { h[t * 4] = f[t] << 2; h[t * 4 + 1] = f[t]; h[t * 4 + 2] = f[t] >> 2; h[t * 4 + 3] = f[t] >> 4; }
  #pragma unroll
  for (int i = 0; i < 16; ++i) h[i] &= 0x0C0C0C0Cu;
  #pragma unroll
  for (int i = 0; i < 16; ++i) p[i] = p[i] + h[i] + 0x6B6B6B6Bu;
  #pragma unroll
  for (int i = 0; i < 16; ++i) p[i] ^= 0x80808080u;
  *b0 = as_int8((uint8)(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]));
  *b1 = as_int8((uint8)(p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15]));
}
#define X8_WEIGHTS_STAGED                                                                     \
  int8 _b0, _b1, _b2, _b3;                                                                    \
  x8_dec4_t3p5(sw, wp, (uint)lane, &_b0, &_b1);                                               \
  x8_dec4_t3p5(sw + 112, wp, (uint)lane, &_b2, &_b3)
#define X8_WEIGHTS(F)                                                                           \
  int8 _b0 = as_int8((uint8)(X8_DEC_##F(0), X8_DEC_##F(1))), _b1 = as_int8((uint8)(X8_DEC_##F(2), X8_DEC_##F(3))); \
  int8 _b2 = as_int8((uint8)(X8_DEC_##F(4), X8_DEC_##F(5))), _b3 = as_int8((uint8)(X8_DEC_##F(6), X8_DEC_##F(7)))
#define X8_DT(KS) intel_sub_group_block_read4((__global const uint*)x_dt + ((size_t)(m_base >> 6) * n_ksup + (KS)) * 64)
#define X8_ROW(V, R) as_float(sub_group_broadcast(((R) < 16) ? (V).s0 : ((R) < 32) ? (V).s1 : ((R) < 48) ? (V).s2 : (V).s3, (R) & 15))
#define X8_ROW8(V, R) (float8)(X8_ROW(V, R), X8_ROW(V, (R) + 1), X8_ROW(V, (R) + 2), X8_ROW(V, (R) + 3), X8_ROW(V, (R) + 4), X8_ROW(V, (R) + 5), X8_ROW(V, (R) + 6), X8_ROW(V, (R) + 7))
#define X8_YT(KS) intel_sub_group_block_read4((__global const uint*)x_yt + ((size_t)(m_base >> 6) * n_ksup + (KS)) * 64)
#define X8_MUL(P, R8, ACC, BIAS)                                                              \
  do {                                                                                        \
    int8 _is = intel_sub_group_i8_i8_matrix_mad_k32(P##0, _b0, (int8)(0));                    \
    _is = intel_sub_group_i8_i8_matrix_mad_k32(P##1, _b1, _is);                               \
    _is = intel_sub_group_i8_i8_matrix_mad_k32(P##2, _b2, _is);                               \
    _is = intel_sub_group_i8_i8_matrix_mad_k32(P##3, _b3, _is);                               \
    (ACC) = fma(X8_ROW8(_dv, (R8) * 8), convert_float8(_is), (ACC));                          \
    if (BIAS) (ACC) = fma((float8)(FITQ2_SYAV_BIAS_I8), X8_ROW8(_yv, (R8) * 8), (ACC));       \
  } while (0)
// Row blocks 0 and 1 are loaded by the caller; each multiply starts the load two blocks ahead.
#define X8_ROWS(MT, LD, BIAS)                                                                 \
  do {                                                                                        \
    X8_MUL(_p, 0, acc0, BIAS); if ((MT) > 2) LD(_p, 2);                                             \
    X8_MUL(_q, 1, acc1, BIAS); if ((MT) > 2) LD(_q, 3);                                             \
    if ((MT) > 2) { X8_MUL(_p, 2, acc2, BIAS); if ((MT) > 4) LD(_p, 4); X8_MUL(_q, 3, acc3, BIAS); if ((MT) > 4) LD(_q, 5); } \
    if ((MT) > 4) { X8_MUL(_p, 4, acc4, BIAS); LD(_p, 6); X8_MUL(_q, 5, acc5, BIAS); LD(_q, 7); X8_MUL(_p, 6, acc6, BIAS); X8_MUL(_q, 7, acc7, BIAS); } \
  } while (0)
#define X8_ACCS float8 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f, acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f

// Every thread fetches its own activations from the card's cache, before it unpacks.
#define X8_BLK(R8, C) as_short8(intel_sub_group_block_read_us8((__global const ushort*)(x8 + (((size_t)(r8_base + (R8)) * k32_row + (size_t)(ks * 4 + (C))) << 8))))
#define X8_LD(P, R8) do { P##0 = X8_BLK(R8, 0); P##1 = X8_BLK(R8, 1); P##2 = X8_BLK(R8, 2); P##3 = X8_BLK(R8, 3); } while (0)
#define X8_KLOOP(F, WORDS, BIAS, BASE, KS0, STEP, MT)                                         \
  do {                                                                                        \
    if ((KS0) < n_ksup) {                                                                     \
      X8Raw_##F _n0 = x8_load_##F((BASE) + (size_t)(KS0) * (WORDS)), _n1;                               \
      if ((KS0) + (STEP) < n_ksup) _n1 = x8_load_##F((BASE) + (size_t)((KS0) + (STEP)) * (WORDS));  \
      __attribute__((opencl_unroll_hint(1)))                                                  \
      for (int ks = (KS0); ks < n_ksup; ks += (STEP)) {                                       \
        short8 _p0, _p1, _p2, _p3, _q0, _q1, _q2, _q3;                                        \
        X8_LD(_p, 0); X8_LD(_q, 1);                                                           \
        uint4 _dv = X8_DT(ks), _yv = (uint4)(0u); if (BIAS) _yv = X8_YT(ks);                   \
        x8_store_##F(sw, _n0); _n0 = _n1;                                                       \
        if (ks + 2 * (STEP) < n_ksup) _n1 = x8_load_##F((BASE) + (size_t)(ks + 2 * (STEP)) * (WORDS)); \
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                               \
        X8_WEIGHTS(F);                                                                         \
        X8_ROWS(MT, X8_LD, BIAS);                                                                   \
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                               \
      }                                                                                       \
    }                                                                                         \
  } while (0)

// The group copies each step's rows into local memory once, a step ahead (two buffers, one split barrier). Faster from 32 rows up.
#define X8_SRC(KS) ((__global const uint*)(x8 + (((size_t)(r8_base + (sg >> 1)) * k32_row + (size_t)((KS) * 4 + (sg & 1) * 2)) << 8)))
#define X8_LDS(P, R8)                                                                         \
  do {                                                                                        \
    __local const ushort* _s = (__local const ushort*)(s_a[ks & 1] + (R8) * 512);             \
    P##0 = as_short8(intel_sub_group_block_read_us8(_s)); P##1 = as_short8(intel_sub_group_block_read_us8(_s + 128)); \
    P##2 = as_short8(intel_sub_group_block_read_us8(_s + 256)); P##3 = as_short8(intel_sub_group_block_read_us8(_s + 384)); \
  } while (0)
#define X8_KLOOP_SHARED(BASE, MT)                                                             \
  do {                                                                                        \
    X8Raw_t3p5 _n0 = x8_load_t3p5((BASE)), _n1;                                                       \
    if (1 < n_ksup) _n1 = x8_load_t3p5((BASE) + 224);                                            \
    uint8 _an = (sg < (MT) * 2) ? intel_sub_group_block_read8(X8_SRC(0)) : (uint8)(0u);       \
    uint4 _dn = X8_DT(0);                                                                     \
    __attribute__((opencl_unroll_hint(1)))                                                    \
    for (int ks = 0; ks < n_ksup; ++ks) {                                                     \
      if (sg < (MT) * 2) intel_sub_group_block_write8((__local uint*)(s_a[ks & 1] + sg * 256), _an); \
      x8_store_t3p5(sw, _n0);                                                                    \
      intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);                                   \
      uint4 _dv = _dn, _yv = (uint4)(0u);                                                                      \
      _n0 = _n1;                                                                              \
      if (ks + 1 < n_ksup) { if (sg < (MT) * 2) _an = intel_sub_group_block_read8(X8_SRC(ks + 1)); _dn = X8_DT(ks + 1); } \
      if (ks + 2 < n_ksup) _n1 = x8_load_t3p5((BASE) + (size_t)(ks + 2) * 224);                  \
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                 \
      X8_WEIGHTS_STAGED;                                                                           \
      intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);                                     \
      short8 _p0, _p1, _p2, _p3, _q0, _q1, _q2, _q3;                                          \
      X8_LDS(_p, 0); X8_LDS(_q, 1);                                                           \
      X8_ROWS(MT, X8_LDS, 0);                                                                    \
    }                                                                                         \
  } while (0)

// Gate, up, SwiGLU and the next matrix's activations. Local 256: 16 subgroups = gate or up x 8 sets of 16 columns.
#define DEFINE_FITQ2_MLP_X8(KNAME, MT, SHARED_DECL, KLOOP)                                    \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles_g, __global const float* s_eff_g,                              \
    __global const uint* tiles_u, __global const float* s_eff_u,                              \
    __global const uchar* x8, __global const float* x_dt,                                     \
    __global const uchar* suh_bits_dn, __global uchar* x8_dn, __global float* x_dt_dn,        \
    int M, int H, int K_pad) {                                                                \
  const int kMRows = (MT) * 8;                                                                \
  int blk = (int)get_group_id(0), m_base = (int)get_group_id(1) * kMRows;                     \
  if (m_base >= M || (blk << 7) >= H) return;                                                 \
  int lid = (int)get_local_id(0), sg = lid >> 4, lane = lid & 15, n_grp = sg & 7, gu_grp = sg >> 3; \
  int n_ksup = K_pad >> 7, r8_base = m_base >> 3;                                             \
  size_t k32_row = (size_t)(K_pad >> 5);                                                      \
  __global const uint* t_mine = (gu_grp == 0 ? tiles_g : tiles_u) +                           \
      (size_t)((blk << 3) + n_grp) * (size_t)(K_pad >> 4) * 28u;                              \
  __local union { uint s_w[16][256]; struct { float sG[16][128]; float sU[16][128]; } epi; } __attribute__((aligned(64))) sm; \
  SHARED_DECL                                                                                 \
  __local uint* sw = sm.s_w[sg];                                                              \
  X8Win wp = x8_win((uint)lane);                                                              \
  X8_ACCS;                                                                                    \
  KLOOP;                                                                                      \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  int out_c = (blk << 7) + (n_grp << 4) + lane, loc_c = (n_grp << 4) + lane;                  \
  float my_sc = (gu_grp == 0) ? s_eff_g[out_c]                                                \
                              : (s_eff_u[out_c] * ((suh_bits_dn != 0) ? fitq2_sign_at(suh_bits_dn, out_c) : 1.0f)); \
  __attribute__((opencl_unroll_hint(1)))                                                      \
  for (int pass = 0; pass < ((MT) >> 1); ++pass) {                                            \
    float8 a0 = (pass == 0) ? acc0 : ((pass == 1) ? acc2 : ((pass == 2) ? acc4 : acc6));      \
    float8 a1 = (pass == 0) ? acc1 : ((pass == 1) ? acc3 : ((pass == 2) ? acc5 : acc7));      \
    float av[16] = {a0.s0, a0.s1, a0.s2, a0.s3, a0.s4, a0.s5, a0.s6, a0.s7,                   \
                    a1.s0, a1.s1, a1.s2, a1.s3, a1.s4, a1.s5, a1.s6, a1.s7};                  \
    __local float (*s_dst)[128] = (gu_grp == 0) ? sm.epi.sG : sm.epi.sU;                      \
    _Pragma("unroll")                                                                         \
    for (int r = 0; r < 16; ++r) {                                                            \
      float v = av[r] * my_sc;                                                                \
      if (gu_grp == 0) v = v / (1.0f + native_exp(-v));                                       \
      s_dst[r][loc_c] = v;                                                                    \
    }                                                                                         \
    barrier(CLK_LOCAL_MEM_FENCE);                                                             \
    int gm = m_base + (pass << 4) + sg;                                                       \
    if (gm < M) {                                                                             \
      float v[8];                                                                             \
      int c0 = lane << 3;                                                                     \
      _Pragma("unroll")                                                                       \
      for (int i = 0; i < 8; ++i) v[i] = sm.epi.sG[sg][c0 + i] * sm.epi.sU[sg][c0 + i];       \
      x8_fwht128_quant_store(v, suh_bits_dn != 0, x8_dn, x_dt_dn, 0, gm, blk, H, lane);          \
    }                                                                                         \
    if (pass + 1 < ((MT) >> 1)) barrier(CLK_LOCAL_MEM_FENCE);                                 \
  }                                                                                           \
}
#define X8_NO_YT __global const float* x_yt = 0;
#define X8_SHARED_BUFFERS __local ushort __attribute__((aligned(64))) s_a[2][4096];
DEFINE_FITQ2_MLP_X8(k_muse_fitq2_t3p5_mlp_x8_m16, 2, X8_NO_YT, X8_KLOOP(t3p5, 224, 0, t_mine, 0, 1, 2))
DEFINE_FITQ2_MLP_X8(k_muse_fitq2_t3p5_mlp_x8_m32, 4, X8_SHARED_BUFFERS, X8_KLOOP_SHARED(t_mine, 4))
DEFINE_FITQ2_MLP_X8(k_muse_fitq2_t3p5_mlp_x8_m64, 8, X8_SHARED_BUFFERS, X8_KLOOP_SHARED(t_mine, 8))

// One matrix, K split across the 8 subgroups of a 128-wide group; one group per 16 output columns.
#define DEFINE_FITQ2_KS_X8(KNAME, MT)                                                         \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles, __global const float* s_eff,                                  \
    __global const uchar* x8, __global const float* x_dt, __global float* y_out,              \
    int M, int N, int K_pad, int dst_col_off, int dst_stride, int code_id, int add_mode) {    \
  const int kMRows = (MT) * 8;                                                                \
  int tr = (int)get_group_id(0), m_base = (int)get_group_id(1) * kMRows;                      \
  if (tr >= ((N + 15) >> 4) || m_base >= M) return;                                           \
  int m_rem = min(kMRows, M - m_base), lid = (int)get_local_id(0), sg = lid >> 4, lane = lid & 15; \
  int n_ksup = K_pad >> 7, r8_base = m_base >> 3, dst_off = dst_col_off;                      \
  size_t k32_row = (size_t)(K_pad >> 5);                                                      \
  __global const uint* rt = tiles + (size_t)tr * (size_t)(K_pad >> 4) * 28u;                  \
  __local uint __attribute__((aligned(64))) s_w[8][256];                                      \
  __local uint* sw = s_w[sg];                                                                 \
  __local float* s_red_f = (__local float*)s_w;                                               \
  X8Win wp = x8_win((uint)lane);                                                              \
  X8_NO_YT                                                                                    \
  X8_ACCS;                                                                                    \
  X8_KLOOP(t3p5, 224, 0, rt, sg, 8, MT);                                                                    \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  int out_n = (tr << 4) + lane;                                                               \
  float sc = (out_n < N) ? s_eff[out_n] : 0.0f;                                               \
  FITQ2_KS_EPILOGUE(MT, 8, add_mode);                                                         \
}
DEFINE_FITQ2_KS_X8(k_muse_fitq2_t3p5_x8_m16_ks, 2)
DEFINE_FITQ2_KS_X8(k_muse_fitq2_t3p5_x8_m32_ks, 4)
DEFINE_FITQ2_KS_X8(k_muse_fitq2_t3p5_x8_m64_ks, 8)

// Attention Q (t3p5) and its output gate (t2) read the same activations: one launch, a group per 16 columns of either.
#define DEFINE_FITQ2_QG_X8(KNAME, MT)                                                         \
__attribute__((intel_reqd_sub_group_size(16)))                                                \
__kernel void KNAME(                                                                          \
    __global const uint* tiles0, __global const float* s_eff0,                                \
    __global const uint* tiles1, __global const float* s_eff1,                                \
    __global const uchar* x8, __global const float* x_dt, __global const float* x_yt, __global float* y_out, \
    int M, int N0, int N1, int K_pad, int dst_col_off0, int dst_col_off1, int dst_stride) {   \
  const int kMRows = (MT) * 8;                                                                \
  int wg = (int)get_group_id(0), m_base = (int)get_group_id(1) * kMRows, n0 = (N0 + 15) >> 4; \
  int is_q = (wg < n0), tr = is_q ? wg : wg - n0, N = is_q ? N0 : N1;                         \
  if (tr >= ((N + 15) >> 4) || m_base >= M) return;                                           \
  int m_rem = min(kMRows, M - m_base), lid = (int)get_local_id(0), sg = lid >> 4, lane = lid & 15; \
  int n_ksup = K_pad >> 7, r8_base = m_base >> 3, dst_off = is_q ? dst_col_off0 : dst_col_off1; \
  size_t k32_row = (size_t)(K_pad >> 5);                                                      \
  __global const uint* rt = (is_q ? tiles0 : tiles1) + (size_t)tr * (size_t)(K_pad >> 4) * (is_q ? 28u : 16u); \
  __local uint __attribute__((aligned(64))) s_w[8][256];                                      \
  __local uint* sw = s_w[sg];                                                                 \
  __local float* s_red_f = (__local float*)s_w;                                               \
  X8Win wp = x8_win((uint)lane);                                                              \
  X8_ACCS;                                                                                    \
  if (is_q) X8_KLOOP(t3p5, 224, 0, rt, sg, 8, MT);                                            \
  else X8_KLOOP(t2, 128, 1, rt, sg, 8, MT);                                                   \
  barrier(CLK_LOCAL_MEM_FENCE);                                                               \
  int out_n = (tr << 4) + lane;                                                               \
  float sc = (out_n < N) ? (is_q ? s_eff0 : s_eff1)[out_n] : 0.0f;                            \
  FITQ2_KS_EPILOGUE(MT, 8, 0);                                                                \
}
DEFINE_FITQ2_QG_X8(k_muse_fitq2_t3p5_t2_x8_m16_pair, 2)
DEFINE_FITQ2_QG_X8(k_muse_fitq2_t3p5_t2_x8_m32_pair, 4)
DEFINE_FITQ2_QG_X8(k_muse_fitq2_t3p5_t2_x8_m64_pair, 8)

// ---------------------------------------------------------------------------
// 128 rows for one fetch and one unpacking of the weights. Two threads stand on the same 16 columns, 64 rows each. Each fetches and
// unpacks half of every 128-column step and hands it to the other through local memory. Same integers, same order of sums.
// Local 512, the 32 threads of a whole core. Groups that read the same weights stand next to each other: rows run fastest.
// ---------------------------------------------------------------------------
typedef struct { uint4 a; uint2 b; uint c; } X8Half;  // four trellis tiles of 28 words
inline X8Half x8_load_half(__global const uint* p) {
  X8Half r;
  r.a = intel_sub_group_block_read4(p);
  r.b = intel_sub_group_block_read2(p + 64);
  r.c = intel_sub_group_block_read(p + 96);
  return r;
}
inline void x8_store_half(__local uint* s, X8Half r) {
  intel_sub_group_block_write4(s, r.a);
  intel_sub_group_block_write2(s + 64, r.b);
  intel_sub_group_block_write(s + 96, r.c);
}
#define X8D_SRC(KS) ((__global const uint*)(x8 + (((size_t)(r8_base + (sg >> 1)) * k32_row + (size_t)((KS) * 4 + (sg & 1) * 2)) << 8)))
#define X8D_DT(KS) intel_sub_group_block_read4((__global const uint*)x_dt + ((size_t)((m_base >> 6) + rg) * n_ksup + (KS)) * 64)
#define X8D_LDS(P, R8)                                                                        \
  do {                                                                                        \
    __local const ushort* _s = (__local const ushort*)(s_a[ks & 1] + ((rg << 3) + (R8)) * 512); \
    P##0 = as_short8(intel_sub_group_block_read_us8(_s)); P##1 = as_short8(intel_sub_group_block_read_us8(_s + 128)); \
    P##2 = as_short8(intel_sub_group_block_read_us8(_s + 256)); P##3 = as_short8(intel_sub_group_block_read_us8(_s + 384)); \
  } while (0)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(512, 1, 1)))
__kernel void k_muse_fitq2_t3p5_mlp_x8_m128(
    __global const uint* tiles_g, __global const float* s_eff_g,
    __global const uint* tiles_u, __global const float* s_eff_u,
    __global const uchar* x8, __global const float* x_dt,
    __global const uchar* suh_bits_dn, __global uchar* x8_dn, __global float* x_dt_dn,
    int M, int H, int K_pad) {
  int blk = (int)get_group_id(1), m_base = (int)get_group_id(0) * 128;
  if (m_base >= M || (blk << 7) >= H) return;
  int lid = (int)get_local_id(0), sg = lid >> 4, lane = lid & 15, rg = sg >> 4, n_grp = sg & 7, gu_grp = (sg >> 3) & 1;
  int n_ksup = K_pad >> 7, r8_base = m_base >> 3;
  size_t k32_row = (size_t)(K_pad >> 5);
  __global const uint* t_mine = (gu_grp == 0 ? tiles_g : tiles_u) + (size_t)((blk << 3) + n_grp) * (size_t)(K_pad >> 4) * 28u + (size_t)(rg * 112);
  __local uint __attribute__((aligned(64))) s_raw[32][112];
  __local ushort __attribute__((aligned(64))) s_a[2][8192];
  __local union { uint dec[2][32][256]; struct { float sG[2][16][128]; float sU[2][16][128]; } epi; } __attribute__((aligned(64))) sm;
  __local uint* sw = s_raw[sg];
  X8Win wp = x8_win((uint)lane);
  X8_ACCS;
  {
    X8Half _n0 = x8_load_half(t_mine), _n1;
    if (1 < n_ksup) _n1 = x8_load_half(t_mine + 224);
    uint8 _an = intel_sub_group_block_read8(X8D_SRC(0));
    uint4 _dn = X8D_DT(0);
    __attribute__((opencl_unroll_hint(1)))
    for (int ks = 0; ks < n_ksup; ++ks) {
      intel_sub_group_block_write8((__local uint*)(s_a[ks & 1] + sg * 256), _an);
      x8_store_half(sw, _n0);
      uint4 _dv = _dn, _yv = (uint4)(0u);
      _n0 = _n1;
      if (ks + 1 < n_ksup) { _an = intel_sub_group_block_read8(X8D_SRC(ks + 1)); _dn = X8D_DT(ks + 1); }
      if (ks + 2 < n_ksup) _n1 = x8_load_half(t_mine + (size_t)(ks + 2) * 224);
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);
      int8 _h0, _h1;
      x8_dec4_t3p5(sw, wp, (uint)lane, &_h0, &_h1);
      __local uint* s_mine = sm.dec[ks & 1][sg];
      intel_sub_group_block_write8(s_mine, as_uint8(_h0));
      intel_sub_group_block_write8(s_mine + 128, as_uint8(_h1));
      intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);
      intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
      __local const uint* s_his = sm.dec[ks & 1][sg ^ 16];
      int8 _o0 = as_int8(intel_sub_group_block_read8(s_his)), _o1 = as_int8(intel_sub_group_block_read8(s_his + 128));
      int8 _b0 = rg ? _o0 : _h0, _b1 = rg ? _o1 : _h1, _b2 = rg ? _h0 : _o0, _b3 = rg ? _h1 : _o1;
      short8 _p0, _p1, _p2, _p3, _q0, _q1, _q2, _q3;
      X8D_LDS(_p, 0); X8D_LDS(_q, 1);
      X8_ROWS(8, X8D_LDS, 0);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int out_c = (blk << 7) + (n_grp << 4) + lane, loc_c = (n_grp << 4) + lane;
  float my_sc = (gu_grp == 0) ? s_eff_g[out_c] : (s_eff_u[out_c] * ((suh_bits_dn != 0) ? fitq2_sign_at(suh_bits_dn, out_c) : 1.0f));
  __attribute__((opencl_unroll_hint(1)))
  for (int pass = 0; pass < 4; ++pass) {
    float8 a0 = (pass == 0) ? acc0 : ((pass == 1) ? acc2 : ((pass == 2) ? acc4 : acc6));
    float8 a1 = (pass == 0) ? acc1 : ((pass == 1) ? acc3 : ((pass == 2) ? acc5 : acc7));
    float av[16] = {a0.s0, a0.s1, a0.s2, a0.s3, a0.s4, a0.s5, a0.s6, a0.s7, a1.s0, a1.s1, a1.s2, a1.s3, a1.s4, a1.s5, a1.s6, a1.s7};
    __local float (*s_dst)[128] = (gu_grp == 0) ? sm.epi.sG[rg] : sm.epi.sU[rg];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      float v = av[r] * my_sc;
      if (gu_grp == 0) v = v / (1.0f + native_exp(-v));
      s_dst[r][loc_c] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int row = sg & 15, gm = m_base + (rg << 6) + (pass << 4) + row;
    if (gm < M) {
      float v[8];
      int c0 = lane << 3;
      #pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = sm.epi.sG[rg][row][c0 + i] * sm.epi.sU[rg][row][c0 + i];
      x8_fwht128_quant_store(v, suh_bits_dn != 0, x8_dn, x_dt_dn, 0, gm, blk, H, lane);
    }
    if (pass < 3) barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// One matrix, 128 output columns by 128 rows a group: its 16 threads share the rows as gate and up do, instead of each reading rows of
// its own for a part of K. One running sum a column, so the last bit may differ from the kernels that split K.
typedef struct { uint4 a; } X8Half_t2;
typedef X8Half X8Half_t3p5;
inline X8Half_t3p5 x8_load_half_t3p5(__global const uint* p) { return x8_load_half(p); }
inline X8Half_t2 x8_load_half_t2(__global const uint* p) { X8Half_t2 r; r.a = intel_sub_group_block_read4(p); return r; }
inline void x8_store_half_t3p5(__local uint* s, X8Half_t3p5 r) { x8_store_half(s, r); }
inline void x8_store_half_t2(__local uint* s, X8Half_t2 r) { intel_sub_group_block_write4(s, r.a); }
#define X8E_DEC_t3p5 x8_dec4_t3p5(s_mine, wp, (uint)lane, &_h0, &_h1)
#define X8E_DEC_t2                                                                            \
  _h0 = as_int8((uint8)(fitq2_dec16_t2_slm(s_mine, (uint)lane), fitq2_dec16_t2_slm(s_mine + 16, (uint)lane))); \
  _h1 = as_int8((uint8)(fitq2_dec16_t2_slm(s_mine + 32, (uint)lane), fitq2_dec16_t2_slm(s_mine + 48, (uint)lane)))
#define X8E_SRC(KS) ((__global const uint*)(x8 + (((size_t)(r8_base + sg) * k32_row + (size_t)((KS) * 4)) << 8)))
#define X8E_DT(P, KS) intel_sub_group_block_read4((__global const uint*)(P) + ((size_t)((m_base >> 6) + rg) * n_ksup + (KS)) * 64)
#define X8E_KLOOP(F, WORDS, HALF, BIAS, BASE)                                                 \
  do {                                                                                        \
    __global const uint* _w = (BASE) + rg * (HALF);                                           \
    X8Half_##F _n0 = x8_load_half_##F(_w), _n1;                                               \
    if (1 < n_ksup) _n1 = x8_load_half_##F(_w + (WORDS));                                     \
    uint8 _an = intel_sub_group_block_read8(X8E_SRC(0)), _am = intel_sub_group_block_read8(X8E_SRC(0) + 128); \
    uint4 _dn = X8E_DT(x_dt, 0), _yn = (uint4)(0u);                                           \
    if (BIAS) _yn = X8E_DT(x_yt, 0);                                                          \
    __attribute__((opencl_unroll_hint(1)))                                                    \
    for (int ks = 0; ks < n_ksup; ++ks) {                                                     \
      __local uint* s_mine = s_dec[ks & 1][sg];                                               \
      intel_sub_group_block_write8((__local uint*)(s_a[ks & 1] + sg * 512), _an);             \
      intel_sub_group_block_write8((__local uint*)(s_a[ks & 1] + sg * 512 + 256), _am);       \
      x8_store_half_##F(s_mine, _n0);                                                         \
      uint4 _dv = _dn, _yv = _yn;                                                             \
      _n0 = _n1;                                                                              \
      if (ks + 1 < n_ksup) {                                                                  \
        _an = intel_sub_group_block_read8(X8E_SRC(ks + 1)); _am = intel_sub_group_block_read8(X8E_SRC(ks + 1) + 128); \
        _dn = X8E_DT(x_dt, ks + 1); if (BIAS) _yn = X8E_DT(x_yt, ks + 1);                     \
      }                                                                                       \
      if (ks + 2 < n_ksup) _n1 = x8_load_half_##F(_w + (size_t)(ks + 2) * (WORDS));           \
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                 \
      int8 _h0, _h1;                                                                          \
      X8E_DEC_##F;                                                                            \
      sub_group_barrier(CLK_LOCAL_MEM_FENCE);                                                 \
      intel_sub_group_block_write8(s_mine, as_uint8(_h0));                                    \
      intel_sub_group_block_write8(s_mine + 128, as_uint8(_h1));                              \
      intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);                                   \
      intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);                                     \
      __local const uint* s_his = s_dec[ks & 1][sg ^ 8];                                      \
      int8 _o0 = as_int8(intel_sub_group_block_read8(s_his)), _o1 = as_int8(intel_sub_group_block_read8(s_his + 128)); \
      int8 _b0 = rg ? _o0 : _h0, _b1 = rg ? _o1 : _h1, _b2 = rg ? _h0 : _o0, _b3 = rg ? _h1 : _o1; \
      short8 _p0, _p1, _p2, _p3, _q0, _q1, _q2, _q3;                                          \
      X8D_LDS(_p, 0); X8D_LDS(_q, 1);                                                         \
      X8_ROWS(8, X8D_LDS, BIAS);                                                              \
    }                                                                                         \
  } while (0)
#define X8E_LOCALS                                                                            \
  __local ushort __attribute__((aligned(64))) s_a[2][8192];                                   \
  __local uint __attribute__((aligned(64))) s_dec[2][16][256]
#define X8E_THREAD                                                                            \
  int lid = (int)get_local_id(0), sg = lid >> 4, lane = lid & 15, rg = sg >> 3, cg = sg & 7;  \
  int n_ksup = K_pad >> 7, r8_base = m_base >> 3;                                             \
  size_t k32_row = (size_t)(K_pad >> 5);                                                      \
  X8Win wp = x8_win((uint)lane);                                                              \
  X8_ACCS
#define X8E_OUT8(ACC, R8, ADD)                                                                \
  do {                                                                                        \
    float8 _v = (ACC) * sc;                                                                   \
    float _f[8] = {_v.s0, _v.s1, _v.s2, _v.s3, _v.s4, _v.s5, _v.s6, _v.s7};                   \
    _Pragma("unroll")                                                                         \
    for (int _r = 0; _r < 8; ++_r) {                                                          \
      int _m = m_base + (rg << 6) + (R8) * 8 + _r;                                            \
      if (_m < M && out_n < N) {                                                              \
        size_t _i = (size_t)_m * (size_t)dst_stride + (size_t)(dst_off + out_n);              \
        if (ADD) y_out[_i] += _f[_r]; else y_out[_i] = _f[_r];                                \
      }                                                                                       \
    }                                                                                         \
  } while (0)
#define X8E_OUT(ADD) do { X8E_OUT8(acc0, 0, ADD); X8E_OUT8(acc1, 1, ADD); X8E_OUT8(acc2, 2, ADD); X8E_OUT8(acc3, 3, ADD); \
                          X8E_OUT8(acc4, 4, ADD); X8E_OUT8(acc5, 5, ADD); X8E_OUT8(acc6, 6, ADD); X8E_OUT8(acc7, 7, ADD); } while (0)

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void k_muse_fitq2_t3p5_x8_m128(
    __global const uint* tiles, __global const float* s_eff,
    __global const uchar* x8, __global const float* x_dt, __global float* y_out,
    int M, int N, int K_pad, int dst_col_off, int dst_stride, int code_id, int add_mode) {
  int blk = (int)get_group_id(1), m_base = (int)get_group_id(0) * 128, dst_off = dst_col_off;
  if ((blk << 7) >= N || m_base >= M) return;
  X8E_LOCALS;
  X8E_THREAD;
  X8_NO_YT
  X8E_KLOOP(t3p5, 224, 112, 0, tiles + (size_t)((blk << 3) + cg) * (size_t)(K_pad >> 4) * 28u);
  int out_n = (blk << 7) + (cg << 4) + lane;
  float sc = (out_n < N) ? s_eff[out_n] : 0.0f;
  X8E_OUT(add_mode);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void k_muse_fitq2_t3p5_t2_x8_m128_pair(
    __global const uint* tiles0, __global const float* s_eff0,
    __global const uint* tiles1, __global const float* s_eff1,
    __global const uchar* x8, __global const float* x_dt, __global const float* x_yt, __global float* y_out,
    int M, int N0, int N1, int K_pad, int dst_col_off0, int dst_col_off1, int dst_stride) {
  int wg = (int)get_group_id(1), m_base = (int)get_group_id(0) * 128, n0 = (N0 + 127) >> 7;
  int is_q = (wg < n0), blk = is_q ? wg : wg - n0, N = is_q ? N0 : N1, dst_off = is_q ? dst_col_off0 : dst_col_off1;
  if ((blk << 7) >= N || m_base >= M) return;
  X8E_LOCALS;
  X8E_THREAD;
  size_t t = (size_t)((blk << 3) + cg) * (size_t)(K_pad >> 4);
  if (is_q) X8E_KLOOP(t3p5, 224, 112, 0, tiles0 + t * 28u);
  else X8E_KLOOP(t2, 128, 64, 1, tiles1 + t * 16u);
  int out_n = (blk << 7) + (cg << 4) + lane;
  float sc = (out_n < N) ? (is_q ? s_eff0 : s_eff1)[out_n] : 0.0f;
  X8E_OUT(0);
}
