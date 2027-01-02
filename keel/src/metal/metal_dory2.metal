// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Metal 3.1 Device Kernels for Dory 2.0
// (Dory2ForCausalLM / Tetractys v4).
//
// Self-contained MSL 3.1 (compiles both standalone via `xcrun -sdk macosx metal`
// and when prepended by `metal_common.metal` via `MetalModule::load_directory`):
//   - Native FTQ2 (T2=0, T2P5=1, T3=2, T3P5=3, T1P5=4, T5P5=5) + SUH Hadamard-128
//     using exact int8xint8 simdgroup_half8x8 -> simdgroup_float8x8 AMX (M>=2)
//     and 8-way K-split SIMD32 dot4 GEMV (M=1)
//   - Q8_0 SOA using SIMD32 dot4 GEMV (M=1) and simdgroup_float8x8 AMX (M>=2)
//   - BF16 using SIMD32 GEMV (M=1) and simdgroup_float8x8 AMX (M>=2) + Helix-r32
//   - Fast lm_head exact-slice overlay and option gather for BOTH BF16 and Q8_0 SOA
//   - Full Dory 2.0 structural, ELR loop conditioning, FP32 GDP (incl. fused M=1/B-slot),
//     NoPE GQA (simdgroup_half8x8 FlashAttention-2 prefill + zero-barrier split-KV decode),
//     seam entry, state update/exit, argmax, and diag/block-128 Hessian accumulation.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant int   kDory2Hidden        = 3072;
constant int   kDory2GdpKeyHeads   = 8;
constant int   kDory2GdpKeyDim     = 64;
constant int   kDory2GdpValueHeads = 96;
constant int   kDory2GdpValueDim   = 32;
constant int   kDory2GdpUpdates    = 3;
constant int   kDory2GdpGroupSize  = 12;
constant int   kDory2AttnQHeads    = 24;
constant int   kDory2AttnKvHeads   = 8;
constant int   kDory2AttnHeadDim   = 128;
constant float kDory2InvSqrt128    = 0.08838834764831845f;

// ---------------------------------------------------------------------------
// Shared Conversion, Math & SIMD32 Reduction Helpers
// ---------------------------------------------------------------------------

inline float dory2_f16_to_f32(ushort h) {
  return float(as_type<half>(h));
}

inline ushort dory2_f32_to_f16(float f) {
  return as_type<ushort>(half(f));
}

inline float dory2_bf16_to_f32(ushort b) {
  return as_type<float>(uint(b) << 16u);
}

inline ushort dory2_f32_to_bf16_rn(float f) {
  const uint u = as_type<uint>(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16u) | 0x0040u);
  const uint rb = 0x7FFFu + ((u >> 16u) & 1u);
  return ushort((u + rb) >> 16u);
}

inline float dory2_silu(float x) {
  return x / (1.0f + exp(-x));
}

inline float dory2_sigmoid(float x) {
  return 1.0f / (1.0f + exp(-x));
}

inline float dory2_softplus(float x) {
  return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline int dory2_dot4_i8(uint a, uint b) {
  const char4 va = as_type<char4>(a);
  const char4 vb = as_type<char4>(b);
  return int(va.x) * int(vb.x) + int(va.y) * int(vb.y) +
         int(va.z) * int(vb.z) + int(va.w) * int(vb.w);
}

inline int dory2_sdot16(uint4 a, uint4 b) {
  return dory2_dot4_i8(a.x, b.x) + dory2_dot4_i8(a.y, b.y) +
         dory2_dot4_i8(a.z, b.z) + dory2_dot4_i8(a.w, b.w);
}

inline float dory2_tg256_sum(float v, threadgroup float* s8, uint tid) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const float s = simd_sum(v);
  if (lane == 0u) s8[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = (lane < 8u) ? s8[lane] : 0.0f;
  tot = simd_sum(tot);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return tot;
}

inline half4 dory2_unpack_i8x4_h4(uint pk) {
  const char4 c = as_type<char4>(pk);
  return half4(half(c.x), half(c.y), half(c.z), half(c.w));
}

inline float4 dory2_unpack_i8x4_f4(uint pk, float sc) {
  const char4 c = as_type<char4>(pk);
  return float4(float(c.x), float(c.y), float(c.z), float(c.w)) * sc;
}

// ---------------------------------------------------------------------------
// Shared FTQ2 Bit-Window, FWHT-128 & Trellis Decoders (code_id 0..5)
// ---------------------------------------------------------------------------

inline float dory2_suh_sign_at(device const uchar* suh_bits, int c) {
  const uchar b = suh_bits[c >> 3];
  return ((b >> (c & 7)) & 1u) ? -1.0f : 1.0f;
}

inline uint dory2_fitq2_tile_words(uint code_id) {
  return (code_id == 0u) ? 16u
       : (code_id == 1u) ? 20u
       : (code_id == 2u) ? 24u
       : (code_id == 3u) ? 28u
       : (code_id == 4u) ? 12u
                         : 44u;
}

inline uint dory2_fitq2_ring_tg_u32(
    threadgroup const uint* tw, uint w0, uint w1, uint bo, uint mask_hi) {
  const uint a = tw[w0];
  const uint b = tw[w1];
  return (a << bo) | ((b >> ((32u - bo) & 31u)) & mask_hi);
}

struct Dory2Fitq2WinParams {
  uint w0_0, w1_0, bo_0, m0;
  uint w0_1, w1_1, bo_1, m1;
  uint w0_2, w1_2, bo_2, m2;
  uint w0_3, w1_3, bo_3, m3;
};

inline Dory2Fitq2WinParams dory2_fitq2_make_win_params(uint k_s, uint W, uint win_bits, uint r) {
  Dory2Fitq2WinParams wp;
  const uint total_bits = 64u * k_s;
  const uint t0 = r << 2u;

  uint eb = (t0 + 1u) * k_s;
  uint sb = (eb >= win_bits) ? (eb - win_bits) : (eb + (total_bits - win_bits));
  wp.w0_0 = sb >> 5u;
  wp.bo_0 = sb & 31u;
  wp.w1_0 = (wp.bo_0 == 0u) ? wp.w0_0 : ((wp.w0_0 + 1u == W) ? 0u : (wp.w0_0 + 1u));
  wp.m0 = (wp.bo_0 == 0u) ? 0u : 0xFFFFFFFFu;

  eb = (t0 + 2u) * k_s;
  sb = (eb >= win_bits) ? (eb - win_bits) : (eb + (total_bits - win_bits));
  wp.w0_1 = sb >> 5u;
  wp.bo_1 = sb & 31u;
  wp.w1_1 = (wp.bo_1 == 0u) ? wp.w0_1 : ((wp.w0_1 + 1u == W) ? 0u : (wp.w0_1 + 1u));
  wp.m1 = (wp.bo_1 == 0u) ? 0u : 0xFFFFFFFFu;

  eb = (t0 + 3u) * k_s;
  sb = (eb >= win_bits) ? (eb - win_bits) : (eb + (total_bits - win_bits));
  wp.w0_2 = sb >> 5u;
  wp.bo_2 = sb & 31u;
  wp.w1_2 = (wp.bo_2 == 0u) ? wp.w0_2 : ((wp.w0_2 + 1u == W) ? 0u : (wp.w0_2 + 1u));
  wp.m2 = (wp.bo_2 == 0u) ? 0u : 0xFFFFFFFFu;

  eb = (t0 + 4u) * k_s;
  sb = (eb >= win_bits) ? (eb - win_bits) : (eb + (total_bits - win_bits));
  wp.w0_3 = sb >> 5u;
  wp.bo_3 = sb & 31u;
  wp.w1_3 = (wp.bo_3 == 0u) ? wp.w0_3 : ((wp.w0_3 + 1u == W) ? 0u : (wp.w0_3 + 1u));
  wp.m3 = (wp.bo_3 == 0u) ? 0u : 0xFFFFFFFFu;

  return wp;
}

inline Dory2Fitq2WinParams dory2_fitq2_make_win_params_cid(uint cid, uint r) {
  if (cid == 3u || cid == 4u || cid == 5u) return dory2_fitq2_make_win_params(6u, 12u, 24u, r);
  const uint k_s = (cid == 0u) ? 8u : (cid == 1u) ? 10u : 12u;
  const uint W = (cid == 0u) ? 16u : (cid == 1u) ? 20u : 24u;
  return dory2_fitq2_make_win_params(k_s, W, 32u, r);
}

inline uint4 dory2_fitq2_syav_from_win4(uint4 st) {
  const uint r0 = st.x * 0x229C08B7u;
  const uint r1 = st.y * 0x1721C301u;
  const uint r2 = st.z * 0x1CBE79B1u;
  const uint r3 = st.w * 0xEF93FDEDu;
  return uint4(
      ((r0 & 0x87878787u) * 0x11u + r0) ^ 0x80808080u,
      ((r1 & 0x87878787u) * 0x11u + r1) ^ 0x80808080u,
      ((r2 & 0x87878787u) * 0x11u + r2) ^ 0x80808080u,
      ((r3 & 0x87878787u) * 0x11u + r3) ^ 0x80808080u);
}

inline uint4 dory2_fitq2_dec16_syav_tg(threadgroup const uint* tw, Dory2Fitq2WinParams wp) {
  return dory2_fitq2_syav_from_win4(uint4(
      dory2_fitq2_ring_tg_u32(tw, wp.w0_0, wp.w1_0, wp.bo_0, wp.m0),
      dory2_fitq2_ring_tg_u32(tw, wp.w0_1, wp.w1_1, wp.bo_1, wp.m1),
      dory2_fitq2_ring_tg_u32(tw, wp.w0_2, wp.w1_2, wp.bo_2, wp.m2),
      dory2_fitq2_ring_tg_u32(tw, wp.w0_3, wp.w1_3, wp.bo_3, wp.m3)));
}

inline uint4 dory2_fitq2_dec16_t3_tg(threadgroup const uint* tw, uint r) {
  const uint odd = r & 1u;
  const uint w0 = (r == 0u) ? 23u : ((3u * (r >> 1u)) - (1u - odd));
  const uint w1 = (r == 0u) ? 0u : (w0 + 1u);
  const uint w2 = (r == 0u) ? 1u : (w0 + 2u);
  const uint a = tw[w0], b = tw[w1], c = tw[w2];
  const uint4 st = (odd == 0u)
      ? uint4((a << 12u) | (b >> 20u), (a << 24u) | (b >> 8u),
              (b << 4u) | (c >> 28u), (b << 16u) | (c >> 16u))
      : uint4((a << 28u) | (b >> 4u), (b << 8u) | (c >> 24u),
              (b << 20u) | (c >> 12u), c);
  return dory2_fitq2_syav_from_win4(st);
}

inline uint4 dory2_fitq2_coarse_xc4_tg(threadgroup const uint* tw, uint r) {
  const uint bit0 = (r == 0u) ? 366u : (24u * r - 18u);
  const uint i0 = bit0 >> 5u;
  const uint s0 = bit0 & 31u;
  const uint i1 = (i0 == 11u) ? 0u : (i0 + 1u);
  const uint i2 = (i1 == 11u) ? 0u : (i1 + 1u);
  const uint w0 = tw[i0], w1 = tw[i1], w2 = tw[i2];
  const uint sh = 32u - s0;
  const uint a = (w0 << s0) | (w1 >> sh);
  const uint b = (w1 << s0) | (w2 >> sh);
  return uint4(
      a >> 8u,
      (a >> 2u) & 0x00FFFFFFu,
      ((a & 0x000FFFFFu) << 4u) | (b >> 28u),
      ((a & 0x00003FFFu) << 10u) | (b >> 22u));
}

inline uint4 dory2_fitq2_coarse_c4_tg(threadgroup const uint* tw, uint r) {
  const uint4 xc = dory2_fitq2_coarse_xc4_tg(tw, r);
  const uint a0 = xc.x * 0xA4B0A0D3u;
  const uint a1 = xc.y * 0x56A38BFBu;
  const uint a2 = xc.z * 0x67BC822Du;
  const uint a3 = xc.w * 0xED744423u;
  return uint4(
      (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu),
      (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu),
      (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu),
      (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu));
}

inline uint4 dory2_fitq2_dec16_t1p5_tg(threadgroup const uint* tw, uint r) {
  const uint4 c = dory2_fitq2_coarse_c4_tg(tw, r);
  return uint4(
      (c.x + 0x71717171u) ^ 0x80808080u,
      (c.y + 0x71717171u) ^ 0x80808080u,
      (c.z + 0x71717171u) ^ 0x80808080u,
      (c.w + 0x71717171u) ^ 0x80808080u);
}

inline uint4 dory2_fitq2_dec16_t3p5_tg(threadgroup const uint* tw, uint r) {
  const uint fw = tw[12u + r];
  const uint4 c = dory2_fitq2_coarse_c4_tg(tw, r);
  const uint f0 = (fw & 0x03030303u) << 2u;
  const uint f1 = ((fw >> 2u) & 0x03030303u) << 2u;
  const uint f2 = ((fw >> 4u) & 0x03030303u) << 2u;
  const uint f3 = ((fw >> 6u) & 0x03030303u) << 2u;
  return uint4(
      ((c.x + f0) + 0x6B6B6B6Bu) ^ 0x80808080u,
      ((c.y + f1) + 0x6B6B6B6Bu) ^ 0x80808080u,
      ((c.z + f2) + 0x6B6B6B6Bu) ^ 0x80808080u,
      ((c.w + f3) + 0x6B6B6B6Bu) ^ 0x80808080u);
}

inline uint4 dory2_fitq2_dec16_t5p5_tg(threadgroup const uint* tw, uint r) {
  const uint fw0 = tw[12u + (r << 1u) + 0u];
  const uint fw1 = tw[12u + (r << 1u) + 1u];
  const uint4 c = dory2_fitq2_coarse_c4_tg(tw, r);
  const uint f0 = (fw0 & 0x0F0F0F0Fu) << 2u;
  const uint f1 = ((fw0 >> 4u) & 0x0F0F0F0Fu) << 2u;
  const uint f2 = (fw1 & 0x0F0F0F0Fu) << 2u;
  const uint f3 = ((fw1 >> 4u) & 0x0F0F0F0Fu) << 2u;
  return uint4(
      ((c.x + f0) + 0x53535353u) ^ 0x80808080u,
      ((c.y + f1) + 0x53535353u) ^ 0x80808080u,
      ((c.z + f2) + 0x53535353u) ^ 0x80808080u,
      ((c.w + f3) + 0x53535353u) ^ 0x80808080u);
}

inline uint4 dory2_fitq2_dec16_gen_tg(
    threadgroup const uint* tw, uint cid, Dory2Fitq2WinParams wp, uint r) {
  if (cid == 5u) return dory2_fitq2_dec16_t5p5_tg(tw, r);
  if (cid == 3u) return dory2_fitq2_dec16_t3p5_tg(tw, r);
  if (cid == 4u) return dory2_fitq2_dec16_t1p5_tg(tw, r);
  if (cid == 2u) return dory2_fitq2_dec16_t3_tg(tw, r);
  return dory2_fitq2_dec16_syav_tg(tw, wp);
}

// Direct L1-cached device-memory FTQ2 tile decoders (zero TG sTile copy overhead!).
inline uint dory2_fitq2_ring_dev_u32(
    device const uint* tw, uint w0, uint w1, uint bo, uint mask_hi) {
  const uint a = tw[w0];
  const uint b = tw[w1];
  return (a << bo) | ((b >> ((32u - bo) & 31u)) & mask_hi);
}

inline uint4 dory2_fitq2_dec16_syav_dev(device const uint* tw, Dory2Fitq2WinParams wp) {
  return dory2_fitq2_syav_from_win4(uint4(
      dory2_fitq2_ring_dev_u32(tw, wp.w0_0, wp.w1_0, wp.bo_0, wp.m0),
      dory2_fitq2_ring_dev_u32(tw, wp.w0_1, wp.w1_1, wp.bo_1, wp.m1),
      dory2_fitq2_ring_dev_u32(tw, wp.w0_2, wp.w1_2, wp.bo_2, wp.m2),
      dory2_fitq2_ring_dev_u32(tw, wp.w0_3, wp.w1_3, wp.bo_3, wp.m3)));
}

inline uint4 dory2_fitq2_dec16_t3_dev(device const uint* tw, uint r) {
  const uint odd = r & 1u;
  const uint w0 = (r == 0u) ? 23u : ((3u * (r >> 1u)) - (1u - odd));
  const uint w1 = (r == 0u) ? 0u : (w0 + 1u);
  const uint w2 = (r == 0u) ? 1u : (w0 + 2u);
  const uint a = tw[w0], b = tw[w1], c = tw[w2];
  const uint4 st = (odd == 0u)
      ? uint4((a << 12u) | (b >> 20u), (a << 24u) | (b >> 8u),
              (b << 4u) | (c >> 28u), (b << 16u) | (c >> 16u))
      : uint4((a << 28u) | (b >> 4u), (b << 8u) | (c >> 24u),
              (b << 20u) | (c >> 12u), c);
  return dory2_fitq2_syav_from_win4(st);
}

inline uint4 dory2_fitq2_coarse_c4_dev(device const uint* tw, uint r) {
  const uint bit0 = (r == 0u) ? 366u : (24u * r - 18u);
  const uint i0 = bit0 >> 5u;
  const uint s0 = bit0 & 31u;
  const uint i1 = (i0 == 11u) ? 0u : (i0 + 1u);
  const uint i2 = (i1 == 11u) ? 0u : (i1 + 1u);
  const uint w0 = tw[i0], w1 = tw[i1], w2 = tw[i2];
  const uint sh = 32u - s0;
  const uint a = (w0 << s0) | (w1 >> sh);
  const uint b = (w1 << s0) | (w2 >> sh);
  const uint a0 = (a >> 8u) * 0xA4B0A0D3u;
  const uint a1 = ((a >> 2u) & 0x00FFFFFFu) * 0x56A38BFBu;
  const uint a2 = (((a & 0x000FFFFFu) << 4u) | (b >> 28u)) * 0x67BC822Du;
  const uint a3 = (((a & 0x00003FFFu) << 10u) | (b >> 22u)) * 0xED744423u;
  return uint4(
      (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu),
      (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu),
      (a2 & 0x0F0F0F0Fu) + ((a2 >> 4u) & 0x0F0F0F0Fu),
      (a3 & 0x0F0F0F0Fu) + ((a3 >> 4u) & 0x0F0F0F0Fu));
}

inline uint4 dory2_fitq2_dec16_t1p5_dev(device const uint* tw, uint r) {
  const uint4 c = dory2_fitq2_coarse_c4_dev(tw, r);
  return uint4(
      (c.x + 0x71717171u) ^ 0x80808080u,
      (c.y + 0x71717171u) ^ 0x80808080u,
      (c.z + 0x71717171u) ^ 0x80808080u,
      (c.w + 0x71717171u) ^ 0x80808080u);
}

inline uint4 dory2_fitq2_dec16_t3p5_dev(device const uint* tw, uint r) {
  const uint fw = tw[12u + r];
  const uint4 c = dory2_fitq2_coarse_c4_dev(tw, r);
  const uint f0 = (fw & 0x03030303u) << 2u;
  const uint f1 = ((fw >> 2u) & 0x03030303u) << 2u;
  const uint f2 = ((fw >> 4u) & 0x03030303u) << 2u;
  const uint f3 = ((fw >> 6u) & 0x03030303u) << 2u;
  return uint4(
      ((c.x + f0) + 0x6B6B6B6Bu) ^ 0x80808080u,
      ((c.y + f1) + 0x6B6B6B6Bu) ^ 0x80808080u,
      ((c.z + f2) + 0x6B6B6B6Bu) ^ 0x80808080u,
      ((c.w + f3) + 0x6B6B6B6Bu) ^ 0x80808080u);
}

inline uint4 dory2_fitq2_dec16_t5p5_dev(device const uint* tw, uint r) {
  const uint fw0 = tw[12u + (r << 1u) + 0u];
  const uint fw1 = tw[12u + (r << 1u) + 1u];
  const uint4 c = dory2_fitq2_coarse_c4_dev(tw, r);
  const uint f0 = (fw0 & 0x0F0F0F0Fu) << 2u;
  const uint f1 = ((fw0 >> 4u) & 0x0F0F0F0Fu) << 2u;
  const uint f2 = (fw1 & 0x0F0F0F0Fu) << 2u;
  const uint f3 = ((fw1 >> 4u) & 0x0F0F0F0Fu) << 2u;
  return uint4(
      ((c.x + f0) + 0x53535353u) ^ 0x80808080u,
      ((c.y + f1) + 0x53535353u) ^ 0x80808080u,
      ((c.z + f2) + 0x53535353u) ^ 0x80808080u,
      ((c.w + f3) + 0x53535353u) ^ 0x80808080u);
}

inline uint4 dory2_fitq2_dec16_gen_dev(
    device const uint* tw, uint cid, Dory2Fitq2WinParams wp, uint r) {
  if (cid == 5u) return dory2_fitq2_dec16_t5p5_dev(tw, r);
  if (cid == 3u) return dory2_fitq2_dec16_t3p5_dev(tw, r);
  if (cid == 4u) return dory2_fitq2_dec16_t1p5_dev(tw, r);
  if (cid == 2u) return dory2_fitq2_dec16_t3_dev(tw, r);
  return dory2_fitq2_dec16_syav_dev(tw, wp);
}

inline half4 dory2_unpack_i8x4_scaled_h4(uint pk, float sc) {
  const char4 c = as_type<char4>(pk);
  return half4(float4(float(c.x), float(c.y), float(c.z), float(c.w)) * sc);
}

inline void dory2_fitq2_copy_ksup_16(
    threadgroup uint* sw, device const uint* p, uint sup_u32, uint r) {
  device const uint4* p4 = (device const uint4*)p;
  threadgroup uint4* s4 = (threadgroup uint4*)sw;
  const uint n_vec4 = sup_u32 >> 6u;
  for (uint v = 0u; v < n_vec4; ++v) {
    s4[(v << 4u) + r] = p4[(v << 4u) + r];
  }
  const uint done = n_vec4 << 6u;
  if (done < sup_u32) {
    ((threadgroup uint2*)(sw + done))[r] = ((device const uint2*)(p + done))[r];
  }
}

inline void dory2_fitq2_copy_ksup_t5p5_16(
    threadgroup uint* sw, device const uint* p, uint r) {
  device const uint4* p4 = (device const uint4*)p;
  threadgroup uint4* s4 = (threadgroup uint4*)sw;
  s4[0u * 16u + r] = p4[0u * 16u + r];
  s4[1u * 16u + r] = p4[1u * 16u + r];
  s4[2u * 16u + r] = p4[2u * 16u + r];
  s4[3u * 16u + r] = p4[3u * 16u + r];
  s4[4u * 16u + r] = p4[4u * 16u + r];
  ((threadgroup uint2*)(sw + 320u))[r] = ((device const uint2*)(p + 320u))[r];
}

// Register-only 128-pt FWHT across 32 SIMD lanes (4 contiguous floats per lane).
inline void dory2_fwht128_simd32(thread float4& v, uint lane) {
  {
    const float a0 = v.x + v.y, b0 = v.x - v.y;
    const float a1 = v.z + v.w, b1 = v.z - v.w;
    v.x = a0 + a1;
    v.y = b0 + b1;
    v.z = a0 - a1;
    v.w = b0 - b1;
  }
  for (ushort mask = 1u; mask < 32u; mask <<= 1u) {
    const bool hi = (lane & uint(mask)) != 0u;
    const float ox = simd_shuffle_xor(v.x, mask);
    const float oy = simd_shuffle_xor(v.y, mask);
    const float oz = simd_shuffle_xor(v.z, mask);
    const float ow = simd_shuffle_xor(v.w, mask);
    v.x = hi ? (ox - v.x) : (v.x + ox);
    v.y = hi ? (oy - v.y) : (v.y + oy);
    v.z = hi ? (oz - v.z) : (v.z + oz);
    v.w = hi ? (ow - v.w) : (v.w + ow);
  }
  v *= kDory2InvSqrt128;
}

// ===========================================================================
// 0. Buffer Utility & Conversion Kernels
// ===========================================================================

struct Dory2CopyF32Args {
  device const float* src;
  device float*       dst;
  uint                n;
};

// Grid: (ceil(n / 1024), 1, 1), Block: (256, 1, 1).
kernel void k_dory2_copy_f32(
    constant Dory2CopyF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint i4 = tgid.x * 256u + tid;
  const uint base = i4 << 2u;
  if (base + 4u <= a.n) {
    ((device float4*)a.dst)[i4] = ((device const float4*)a.src)[i4];
  } else {
    for (uint i = base; i < a.n; ++i) a.dst[i] = a.src[i];
  }
}

struct Dory2ZeroF32Args {
  device float* dst;
  uint          n;
};

// Grid: (ceil(n / 1024), 1, 1), Block: (256, 1, 1).
kernel void k_dory2_zero_f32(
    constant Dory2ZeroF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint i4 = tgid.x * 256u + tid;
  const uint base = i4 << 2u;
  if (base + 4u <= a.n) {
    ((device float4*)a.dst)[i4] = float4(0.0f);
  } else {
    for (uint i = base; i < a.n; ++i) a.dst[i] = 0.0f;
  }
}

struct Dory2F32ToBf16Args {
  device const float* x;
  device ushort*      y_hi;
  device ushort*      y_lo;
  uint                n;
};

// Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1).
kernel void k_dory2_f32_to_bf16(
    constant Dory2F32ToBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint i = tgid.x * 256u + tid;
  if (i < a.n) {
    const float v = a.x[i];
    const ushort hi = dory2_f32_to_bf16_rn(v);
    a.y_hi[i] = hi;
    a.y_lo[i] = dory2_f32_to_bf16_rn(v - dory2_bf16_to_f32(hi));
  }
}

// ===========================================================================
// 1. BF16 Linear Kernels (M=1 SIMD32 GEMV + M>=2 simdgroup_float8x8 AMX GEMM)
// ===========================================================================

struct Dory2GemvBf16Args {
  device const ushort* w_bf16;
  device const float*  x;
  device const float*  bias;
  device float*        y;
  uint                 rows;
  uint                 cols;
  uint                 batch;
  uint                 out_stride;
  uint                 col_offset;
  uint                 add_mode;
};

// 2 rows per 32-lane simdgroup -> 8 rows/TG.
// Grid: (ceil(rows / 8), batch, 1), Block: (128, 1, 1).
kernel void k_dory2_gemv_bf16(
    constant Dory2GemvBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint row0 = tgid.x * 8u + (sg << 1u);
  const uint m = tgid.y;
  if (row0 >= a.rows || m >= a.batch) return;
  const bool has1 = (row0 + 1u < a.rows);

  device const ushort* wr0 = a.w_bf16 + ulong(row0) * ulong(a.cols);
  device const ushort* wr1 = has1 ? (wr0 + ulong(a.cols)) : wr0;
  device const float* xr = a.x + ulong(m) * ulong(a.cols);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  if ((a.cols & 7u) == 0u) {
    const uint n_vec = a.cols >> 3u;
    device const uint4* wv0 = (device const uint4*)wr0;
    device const uint4* wv1 = (device const uint4*)wr1;
    device const float4* xv = (device const float4*)xr;
    for (uint v = lane; v < n_vec; v += 32u) {
      const float4 x0 = xv[v * 2u];
      const float4 x1 = xv[v * 2u + 1u];
      const uint4 p0 = wv0[v];
      acc0 = fma(dory2_bf16_to_f32(ushort(p0.x & 0xFFFFu)), x0.x, acc0);
      acc0 = fma(dory2_bf16_to_f32(ushort(p0.x >> 16u)), x0.y, acc0);
      acc0 = fma(dory2_bf16_to_f32(ushort(p0.y & 0xFFFFu)), x0.z, acc0);
      acc0 = fma(dory2_bf16_to_f32(ushort(p0.y >> 16u)), x0.w, acc0);
      acc0 = fma(dory2_bf16_to_f32(ushort(p0.z & 0xFFFFu)), x1.x, acc0);
      acc0 = fma(dory2_bf16_to_f32(ushort(p0.z >> 16u)), x1.y, acc0);
      acc0 = fma(dory2_bf16_to_f32(ushort(p0.w & 0xFFFFu)), x1.z, acc0);
      acc0 = fma(dory2_bf16_to_f32(ushort(p0.w >> 16u)), x1.w, acc0);
      if (has1) {
        const uint4 p1 = wv1[v];
        acc1 = fma(dory2_bf16_to_f32(ushort(p1.x & 0xFFFFu)), x0.x, acc1);
        acc1 = fma(dory2_bf16_to_f32(ushort(p1.x >> 16u)), x0.y, acc1);
        acc1 = fma(dory2_bf16_to_f32(ushort(p1.y & 0xFFFFu)), x0.z, acc1);
        acc1 = fma(dory2_bf16_to_f32(ushort(p1.y >> 16u)), x0.w, acc1);
        acc1 = fma(dory2_bf16_to_f32(ushort(p1.z & 0xFFFFu)), x1.x, acc1);
        acc1 = fma(dory2_bf16_to_f32(ushort(p1.z >> 16u)), x1.y, acc1);
        acc1 = fma(dory2_bf16_to_f32(ushort(p1.w & 0xFFFFu)), x1.z, acc1);
        acc1 = fma(dory2_bf16_to_f32(ushort(p1.w >> 16u)), x1.w, acc1);
      }
    }
  } else {
    for (uint k = lane; k < a.cols; k += 32u) {
      const float xv = xr[k];
      acc0 = fma(dory2_bf16_to_f32(wr0[k]), xv, acc0);
      if (has1) acc1 = fma(dory2_bf16_to_f32(wr1[k]), xv, acc1);
    }
  }

  acc0 = simd_sum(acc0);
  if (has1) acc1 = simd_sum(acc1);
  if (lane == 0u) {
    const uint stride = (a.out_stride > 0u) ? a.out_stride : a.rows;
    device float* dst0 = a.y + ulong(m) * ulong(stride) + ulong(a.col_offset + row0);
    if (a.bias != nullptr) acc0 += a.bias[row0];
    dst0[0] = (a.add_mode != 0u) ? (dst0[0] + acc0) : acc0;
    if (has1) {
      if (a.bias != nullptr) acc1 += a.bias[row0 + 1u];
      dst0[1] = (a.add_mode != 0u) ? (dst0[1] + acc1) : acc1;
    }
  }
}

struct Dory2GemmBf16Args {
  device const ushort* w_bf16;
  device const float*  x;
  device const float*  bias;
  device float*        y;
  uint                 M;
  uint                 N;
  uint                 K;
  uint                 out_stride;
  uint                 col_offset;
  uint                 add_mode;
};

// Zero-spill exact FP32-input x BF16-weight simdgroup_float8x8 AMX GEMM.
// Tile: BM=64, BN=64, BK=16; Block: 256 (8 SGs arranged 4M x 2N -> 16x32 = 8 accs/SG, zero spill!).
// TG mem: 10,240 B (sX[64][20] + sW[64][20], aliased with 2-half sC[32][64] = 8,192 B).
// Grid: (ceil(N / 64), ceil(M / 64), 1), Block: (256, 1, 1).
kernel void k_dory2_gemm_bf16(
    constant Dory2GemmBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const uint wg_n = tgid.x * 64u;
  const uint m_tile = tgid.y * 64u;
  if (wg_n >= a.N || m_tile >= a.M) return;

  threadgroup uint s_tg[2560];
  threadgroup float* sX = (threadgroup float*)(s_tg + 0);     // [64][20] (5,120 B)
  threadgroup float* sW = (threadgroup float*)(s_tg + 1280);  // [64][20] (5,120 B)
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);     // [32][64] (8,192 B)

  const uint wm = (sg >> 1u) * 16u;  // 0, 16, 32, 48
  const uint wn = (sg & 1u) * 32u;   // 0, 32
  const uint m_tile_rem = min(64u, a.M - m_tile);

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const uint lr = tid >> 2u;          // 0..63
  const uint lc = (tid & 3u) << 2u;   // 0, 4, 8, 12 (4 elements per thread)
  const uint gm_ld = m_tile + lr;
  const uint gn_ld = wg_n + lr;
  const bool x_ok = (lr < m_tile_rem);
  const bool w_ok = (gn_ld < a.N);
  const bool sg_active = (wm < m_tile_rem);

  for (uint k0 = 0u; k0 < a.K; k0 += 16u) {
    const uint k_cnt = min(16u, a.K - k0);
    float4 xv = float4(0.0f);
    if (x_ok) {
      device const float* xp = a.x + ulong(gm_ld) * ulong(a.K) + ulong(k0 + lc);
      if (lc + 4u <= k_cnt) {
        xv = *((device const float4*)xp);
      } else {
        xv = float4((lc + 0u < k_cnt) ? xp[0] : 0.0f,
                    (lc + 1u < k_cnt) ? xp[1] : 0.0f,
                    (lc + 2u < k_cnt) ? xp[2] : 0.0f,
                    (lc + 3u < k_cnt) ? xp[3] : 0.0f);
      }
    }
    *((threadgroup float4*)(sX + lr * 20u + lc)) = xv;

    float4 wv = float4(0.0f);
    if (w_ok) {
      device const ushort* wp = a.w_bf16 + ulong(gn_ld) * ulong(a.K) + ulong(k0 + lc);
      if (lc + 4u <= k_cnt && ((a.K & 3u) == 0u)) {
        const uint2 p = *((device const uint2*)wp);
        wv = float4(dory2_bf16_to_f32(ushort(p.x & 0xFFFFu)),
                    dory2_bf16_to_f32(ushort(p.x >> 16u)),
                    dory2_bf16_to_f32(ushort(p.y & 0xFFFFu)),
                    dory2_bf16_to_f32(ushort(p.y >> 16u)));
      } else {
        wv = float4((lc + 0u < k_cnt) ? dory2_bf16_to_f32(wp[0]) : 0.0f,
                    (lc + 1u < k_cnt) ? dory2_bf16_to_f32(wp[1]) : 0.0f,
                    (lc + 2u < k_cnt) ? dory2_bf16_to_f32(wp[2]) : 0.0f,
                    (lc + 3u < k_cnt) ? dory2_bf16_to_f32(wp[3]) : 0.0f);
      }
    }
    *((threadgroup float4*)(sW + lr * 20u + lc)) = wv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
#pragma unroll
      for (uint ks = 0u; ks < 16u; ks += 8u) {
        if (ks >= k_cnt) break;
        simdgroup_float8x8 fa0, fa1;
        simdgroup_load(fa0, sX + (wm + 0u) * 20u + ks, 20, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + (wm + 8u) * 20u + ks, 20, ulong2(0, 0), false);
#pragma unroll
        for (uint in = 0u; in < 4u; ++in) {
          simdgroup_float8x8 fb;
          simdgroup_load(fb, sW + (wn + in * 8u) * 20u + ks, 20, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
          simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint stride = (a.out_stride > 0u) ? a.out_stride : a.N;
  const uint my_half = sg >> 2u;  // 0 (rows 0..31) or 1 (rows 32..63)
  for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
    const uint m_base = m_tile + half_idx * 32u;
    if (m_base >= a.M) break;
    if (my_half == half_idx) {
      const uint lwm = wm - half_idx * 32u;
#pragma unroll
      for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
        for (uint in = 0u; in < 4u; ++in) {
          simdgroup_store(acc[im][in], sC + (lwm + im * 8u) * 64u + (wn + in * 8u), 64, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint h_rem = min(32u, a.M - m_base);
    const uint out_elems = h_rem * 64u;
    for (uint idx = tid; idx < out_elems; idx += 256u) {
      const uint mr = idx >> 6u;
      const uint nr = idx & 63u;
      const uint gn = wg_n + nr;
      if (gn < a.N) {
        const float bv = (a.bias != nullptr) ? a.bias[gn] : 0.0f;
        const float v = sC[idx] + bv;
        const ulong oi = ulong(m_base + mr) * ulong(stride) + ulong(a.col_offset + gn);
        a.y[oi] = (a.add_mode != 0u) ? (a.y[oi] + v) : v;
      }
    }
    if (half_idx == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ===========================================================================
// 2. Q8_0 SOA Linear Kernels (Quantize X + M=1 GEMV + M>=2 simdgroup_float8x8)
// ===========================================================================

struct Dory2QuantXQ8Args {
  device const float* x_f32;
  device char*        x_q8;
  device float*       x_d;
  uint                M;
  uint                K;
};

// Zero-barrier Q8_1 block-32 quantizer: 1 simdgroup (32 lanes) owns 1 block of 32 floats.
// Grid: (ceil((K / 32) / 8), M, 1), Block: (256, 1, 1).
kernel void k_dory2_quant_x_q8_1(
    constant Dory2QuantXQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint nblk = a.K >> 5u;
  const uint b = tgid.x * 8u + sg;
  const uint m = tgid.y;
  if (m >= a.M || b >= nblk) return;

  const ulong base = ulong(m) * ulong(a.K) + (ulong(b) << 5u);
  const float y0 = a.x_f32[base + ulong(lane)];
  const float amax = simd_max(fabs(y0));
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  a.x_q8[base + ulong(lane)] = char(clamp(int(rint(y0 * inv_d)), -127, 127));
  if (lane == 0u) {
    a.x_d[ulong(m) * ulong(nblk) + ulong(b)] = d;
  }
}

struct Dory2GemvQ8Args {
  device const uchar*  w_qs;
  device const ushort* w_d;
  device const char*   x_qs;
  device const float*  x_d;
  device const float*  bias;
  device float*        y;
  uint                 rows;
  uint                 cols;
  uint                 batch;
  uint                 out_stride;
  uint                 col_offset;
  uint                 add_mode;
};

// Q8_0 SOA x Q8_1 K-coalesced uint4 SIMD32 GEMV (2 rows/sg = 8 rows/TG, 0 TG mem).
// Grid: (ceil(rows / 8), batch, 1), Block: (128, 1, 1).
kernel void k_dory2_gemv_q8_0_soa(
    constant Dory2GemvQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint r0 = tgid.x * 8u + (sg << 1u);
  const uint m = tgid.y;
  if (r0 >= a.rows || m >= a.batch) return;
  const bool has1 = (r0 + 1u < a.rows);

  const uint n16 = a.cols >> 4u;
  const uint nblk = a.cols >> 5u;
  device const uint4* w0 = (device const uint4*)(a.w_qs + ulong(r0) * ulong(a.cols));
  device const uint4* w1 = has1 ? (device const uint4*)(a.w_qs + ulong(r0 + 1u) * ulong(a.cols)) : w0;
  device const ushort* d0 = a.w_d + ulong(r0) * ulong(nblk);
  device const ushort* d1 = has1 ? (a.w_d + ulong(r0 + 1u) * ulong(nblk)) : d0;
  device const uint4* x4 = (device const uint4*)(a.x_qs + ulong(m) * ulong(a.cols));
  device const float* xd = a.x_d + ulong(m) * ulong(nblk);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint i = lane; i < n16; i += 32u) {
    const uint b = i >> 1u;
    const uint4 xv = x4[i];
    const float xdv = xd[b];
    const int dp0 = dory2_sdot16(w0[i], xv);
    acc0 = fma(dory2_f16_to_f32(d0[b]) * xdv, float(dp0), acc0);
    if (has1) {
      const int dp1 = dory2_sdot16(w1[i], xv);
      acc1 = fma(dory2_f16_to_f32(d1[b]) * xdv, float(dp1), acc1);
    }
  }
  acc0 = simd_sum(acc0);
  if (has1) acc1 = simd_sum(acc1);
  if (lane == 0u) {
    const uint stride = (a.out_stride > 0u) ? a.out_stride : a.rows;
    device float* dst0 = a.y + ulong(m) * ulong(stride) + ulong(a.col_offset + r0);
    if (a.bias != nullptr) acc0 += a.bias[r0];
    dst0[0] = (a.add_mode != 0u) ? (dst0[0] + acc0) : acc0;
    if (has1) {
      if (a.bias != nullptr) acc1 += a.bias[r0 + 1u];
      dst0[1] = (a.add_mode != 0u) ? (dst0[1] + acc1) : acc1;
    }
  }
}

// Zero-spill multi-row Q8_0 SOA x Q8_1 GEMV (4 batch rows sharing 1 weight load, exact FP32).
// Grid: (ceil(rows / 8), ceil(batch / 4), 1), Block: (128, 1, 1).
kernel void k_dory2_gemv_q8_0_soa_multi(
    constant Dory2GemvQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint r0 = tgid.x * 8u + (sg << 1u);
  const uint m_base = tgid.y * 4u;
  if (r0 >= a.rows || m_base >= a.batch) return;
  const uint m_cnt = min(4u, a.batch - m_base);
  const bool has1 = (r0 + 1u < a.rows);

  const uint m0 = m_base;
  const uint m1 = min(m_base + 1u, a.batch - 1u);
  const uint m2 = min(m_base + 2u, a.batch - 1u);
  const uint m3 = min(m_base + 3u, a.batch - 1u);

  const uint n16 = a.cols >> 4u;
  const uint nblk = a.cols >> 5u;
  device const uint4* w0 = (device const uint4*)(a.w_qs + ulong(r0) * ulong(a.cols));
  device const uint4* w1 = has1 ? (device const uint4*)(a.w_qs + ulong(r0 + 1u) * ulong(a.cols)) : w0;
  device const ushort* d0 = a.w_d + ulong(r0) * ulong(nblk);
  device const ushort* d1 = has1 ? (a.w_d + ulong(r0 + 1u) * ulong(nblk)) : d0;

  device const uint4* x0 = (device const uint4*)(a.x_qs + ulong(m0) * ulong(a.cols));
  device const uint4* x1 = (device const uint4*)(a.x_qs + ulong(m1) * ulong(a.cols));
  device const uint4* x2 = (device const uint4*)(a.x_qs + ulong(m2) * ulong(a.cols));
  device const uint4* x3 = (device const uint4*)(a.x_qs + ulong(m3) * ulong(a.cols));
  device const float* xd0 = a.x_d + ulong(m0) * ulong(nblk);
  device const float* xd1 = a.x_d + ulong(m1) * ulong(nblk);
  device const float* xd2 = a.x_d + ulong(m2) * ulong(nblk);
  device const float* xd3 = a.x_d + ulong(m3) * ulong(nblk);

  float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
  float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
  for (uint i = lane; i < n16; i += 32u) {
    const uint b = i >> 1u;
    const uint4 wv0 = w0[i];
    const float fd0 = dory2_f16_to_f32(d0[b]);
    const uint4 xv0 = x0[i]; const float dx0 = xd0[b];
    const uint4 xv1 = x1[i]; const float dx1 = xd1[b];
    const uint4 xv2 = x2[i]; const float dx2 = xd2[b];
    const uint4 xv3 = x3[i]; const float dx3 = xd3[b];
    a0_0 = fma(fd0 * dx0, float(dory2_sdot16(wv0, xv0)), a0_0);
    a0_1 = fma(fd0 * dx1, float(dory2_sdot16(wv0, xv1)), a0_1);
    a0_2 = fma(fd0 * dx2, float(dory2_sdot16(wv0, xv2)), a0_2);
    a0_3 = fma(fd0 * dx3, float(dory2_sdot16(wv0, xv3)), a0_3);
    if (has1) {
      const uint4 wv1 = w1[i];
      const float fd1 = dory2_f16_to_f32(d1[b]);
      a1_0 = fma(fd1 * dx0, float(dory2_sdot16(wv1, xv0)), a1_0);
      a1_1 = fma(fd1 * dx1, float(dory2_sdot16(wv1, xv1)), a1_1);
      a1_2 = fma(fd1 * dx2, float(dory2_sdot16(wv1, xv2)), a1_2);
      a1_3 = fma(fd1 * dx3, float(dory2_sdot16(wv1, xv3)), a1_3);
    }
  }
  const uint stride = (a.out_stride > 0u) ? a.out_stride : a.rows;
  const float b0 = (a.bias != nullptr) ? a.bias[r0] : 0.0f;
  const float b1 = (has1 && a.bias != nullptr) ? a.bias[r0 + 1u] : 0.0f;
  a0_0 = simd_sum(a0_0); a0_1 = simd_sum(a0_1); a0_2 = simd_sum(a0_2); a0_3 = simd_sum(a0_3);
  if (has1) {
    a1_0 = simd_sum(a1_0); a1_1 = simd_sum(a1_1); a1_2 = simd_sum(a1_2); a1_3 = simd_sum(a1_3);
  }
  if (lane == 0u) {
    const float v0[4] = {a0_0 + b0, a0_1 + b0, a0_2 + b0, a0_3 + b0};
    const float v1[4] = {a1_0 + b1, a1_1 + b1, a1_2 + b1, a1_3 + b1};
    for (uint mi = 0u; mi < m_cnt; ++mi) {
      device float* dst0 = a.y + ulong(m_base + mi) * ulong(stride) + ulong(a.col_offset + r0);
      dst0[0] = (a.add_mode != 0u) ? (dst0[0] + v0[mi]) : v0[mi];
      if (has1) dst0[1] = (a.add_mode != 0u) ? (dst0[1] + v1[mi]) : v1[mi];
    }
  }
}

struct Dory2GemmQ8Args {
  device const uchar*  w_qs;
  device const ushort* w_d;
  device const char*   x_qs;
  device const float*  x_d;
  device const float*  bias;
  device float*        y;
  uint                 M;
  uint                 N;
  uint                 K;
  uint                 out_stride;
  uint                 col_offset;
  uint                 add_mode;
};

// Zero-spill exact FP32-scaled Q8_0 SOA x Q8_1 simdgroup_float8x8 AMX GEMM.
// Tile: BM=64, BN=64, BK=16; Block: 256 (8 SGs arranged 4M x 2N -> 16x32 = 8 accs/SG, zero spill!).
// TG mem: 10,240 B (sX[64][20] + sW[64][20], aliased with 2-half sC[32][64] = 8,192 B).
// Grid: (ceil(N / 64), ceil(M / 64), 1), Block: (256, 1, 1).
kernel void k_dory2_gemm_q8_0(
    constant Dory2GemmQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const uint wg_n = tgid.x * 64u;
  const uint m_tile = tgid.y * 64u;
  if (wg_n >= a.N || m_tile >= a.M) return;

  threadgroup uint s_tg[2560];
  threadgroup float* sX = (threadgroup float*)(s_tg + 0);     // [64][20] (5,120 B)
  threadgroup float* sW = (threadgroup float*)(s_tg + 1280);  // [64][20] (5,120 B)
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);     // [32][64] (8,192 B)

  const uint wm = (sg >> 1u) * 16u;
  const uint wn = (sg & 1u) * 32u;
  const uint m_tile_rem = min(64u, a.M - m_tile);
  const uint nblk = a.K >> 5u;

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const uint lr = tid >> 2u;          // 0..63
  const uint lc = (tid & 3u) << 2u;   // 0, 4, 8, 12 (4 int8s per thread)
  const uint gm_ld = m_tile + lr;
  const uint gn_ld = wg_n + lr;
  const bool x_ok = (lr < m_tile_rem);
  const bool w_ok = (gn_ld < a.N);
  const bool sg_active = (wm < m_tile_rem);

  for (uint b = 0u; b < nblk; ++b) {
    const float xsc = x_ok ? a.x_d[ulong(gm_ld) * ulong(nblk) + ulong(b)] : 0.0f;
    const float wsc = w_ok ? dory2_f16_to_f32(a.w_d[ulong(gn_ld) * ulong(nblk) + ulong(b)]) : 0.0f;

    for (uint half_b = 0u; half_b < 2u; ++half_b) {
      const uint k_off = (b << 5u) + (half_b << 4u) + lc;
      float4 xv = float4(0.0f);
      if (x_ok) {
        const uint pk = *((device const uint*)(a.x_qs + ulong(gm_ld) * ulong(a.K) + ulong(k_off)));
        xv = dory2_unpack_i8x4_f4(pk, xsc);
      }
      *((threadgroup float4*)(sX + lr * 20u + lc)) = xv;

      float4 wv = float4(0.0f);
      if (w_ok) {
        const uint pk = *((device const uint*)(a.w_qs + ulong(gn_ld) * ulong(a.K) + ulong(k_off)));
        wv = dory2_unpack_i8x4_f4(pk, wsc);
      }
      *((threadgroup float4*)(sW + lr * 20u + lc)) = wv;
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
#pragma unroll
        for (uint ks = 0u; ks < 16u; ks += 8u) {
          simdgroup_float8x8 fa0, fa1;
          simdgroup_load(fa0, sX + (wm + 0u) * 20u + ks, 20, ulong2(0, 0), false);
          simdgroup_load(fa1, sX + (wm + 8u) * 20u + ks, 20, ulong2(0, 0), false);
#pragma unroll
          for (uint in = 0u; in < 4u; ++in) {
            simdgroup_float8x8 fb;
            simdgroup_load(fb, sW + (wn + in * 8u) * 20u + ks, 20, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
            simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint stride = (a.out_stride > 0u) ? a.out_stride : a.N;
  const uint my_half = sg >> 2u;
  for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
    const uint m_base = m_tile + half_idx * 32u;
    if (m_base >= a.M) break;
    if (my_half == half_idx) {
      const uint lwm = wm - half_idx * 32u;
#pragma unroll
      for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
        for (uint in = 0u; in < 4u; ++in) {
          simdgroup_store(acc[im][in], sC + (lwm + im * 8u) * 64u + (wn + in * 8u), 64, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint h_rem = min(32u, a.M - m_base);
    const uint out_elems = h_rem * 64u;
    for (uint idx = tid; idx < out_elems; idx += 256u) {
      const uint mr = idx >> 6u;
      const uint nr = idx & 63u;
      const uint gn = wg_n + nr;
      if (gn < a.N) {
        const float bv = (a.bias != nullptr) ? a.bias[gn] : 0.0f;
        const float v = sC[idx] + bv;
        const ulong oi = ulong(m_base + mr) * ulong(stride) + ulong(a.col_offset + gn);
        a.y[oi] = (a.add_mode != 0u) ? (a.y[oi] + v) : v;
      }
    }
    if (half_idx == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ===========================================================================
// 3. Native FTQ2 Linear Kernels (code_id 0..5 including T5P5=5)
// ===========================================================================

struct Dory2Fitq2PrepXArgs {
  device const float* x_f32;
  device const uchar* suh_bits;
  device char*        x_q8;
  device float2*      x_ds;
  uint                M;
  uint                logical_K;
  uint                K_pad;
};

// Register-only 128-pt FWHT + SUH sign-flip + symmetric int8 quantizer (SIMD32).
// Grid: (ceil((K_pad / 128) / 8), M, 1), Block: (256, 1, 1).
kernel void k_dory2_fitq2_prep_x(
    constant Dory2Fitq2PrepXArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint blk = tgid.x * 8u + sg;
  const uint m = tgid.y;
  if (m >= a.M || (blk << 7u) >= a.K_pad) return;

  const uint c0 = (blk << 7u) + (lane << 2u);
  device const float* xm = a.x_f32 + ulong(m) * ulong(a.logical_K);
  float4 v = float4(0.0f);
  if (c0 + 3u < a.logical_K) {
    v = *((device const float4*)(xm + c0));
    if (a.suh_bits != nullptr) {
      const uchar sb = a.suh_bits[c0 >> 3u] >> ((lane & 1u) << 2u);
      v.x = (sb & 1u) ? -v.x : v.x;
      v.y = (sb & 2u) ? -v.y : v.y;
      v.z = (sb & 4u) ? -v.z : v.z;
      v.w = (sb & 8u) ? -v.w : v.w;
    }
  } else {
    float tmp[4];
    for (uint i = 0u; i < 4u; ++i) {
      const uint c = c0 + i;
      const float val = (c < a.logical_K) ? xm[c] : 0.0f;
      tmp[i] = (a.suh_bits != nullptr && c < a.logical_K)
                   ? (val * dory2_suh_sign_at(a.suh_bits, int(c)))
                   : val;
    }
    v = float4(tmp[0], tmp[1], tmp[2], tmp[3]);
  }

  if (a.suh_bits != nullptr) {
    dory2_fwht128_simd32(v, lane);
  }

  float amax = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
  amax = simd_max(amax);

  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const int q0 = clamp(int(rint(v.x * inv_d)), -127, 127);
  const int q1 = clamp(int(rint(v.y * inv_d)), -127, 127);
  const int q2 = clamp(int(rint(v.z * inv_d)), -127, 127);
  const int q3 = clamp(int(rint(v.w * inv_d)), -127, 127);
  const int qsum = simd_sum(q0 + q1 + q2 + q3);

  const uint n_ksup = a.K_pad >> 7u;
  if (lane == 0u) {
    a.x_ds[ulong(m) * ulong(n_ksup) + ulong(blk)] = float2(d, d * float(qsum));
  }
  const uint pk = (uint(q0) & 0xFFu) | ((uint(q1) & 0xFFu) << 8u) |
                  ((uint(q2) & 0xFFu) << 16u) | ((uint(q3) & 0xFFu) << 24u);
  *((device uint*)(a.x_q8 + ulong(m) * ulong(a.K_pad) + ulong(c0))) = pk;
}

struct Dory2GemvFitq2T5p5Args {
  device const uint*   tiles;
  device const float*  s_eff;
  device const char*   x_q8;
  device const float2* x_ds;
  device const float*  bias;
  device float*        y;
  uint                 rows;
  uint                 K_pad;
  uint                 batch;
  uint                 out_stride;
  uint                 col_offset;
  uint                 add_mode;
};

// Specialized T5P5 (code_id=5) M=1 GEMV (2 tile-rows = 32 outputs/TG, 8 K-splits).
// Grid: (ceil((rows >> 4) / 2), batch, 1), Block: (128, 1, 1).
kernel void k_dory2_gemv_fitq2_t5p5(
    constant Dory2GemvFitq2T5p5Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint tiles_r = a.rows >> 4u;
  const uint tr0 = tgid.x << 1u;
  const uint m = tgid.y;
  if (tr0 >= tiles_r || m >= a.batch) return;
  const uint tr1 = tr0 + 1u;
  const bool has_t1 = (tr1 < tiles_r);

  const uint wg_k = tid >> 4u;  // 0..7
  const uint r = tid & 15u;     // 0..15 row inside 16x16 tile
  const uint n_ksup = a.K_pad >> 7u;
  const ulong row_stride = ulong(a.K_pad >> 4u) * 44ul;
  device const uint* rt0 = a.tiles + ulong(tr0) * row_stride;
  device const uint* rt1 = has_t1 ? (a.tiles + ulong(tr1) * row_stride) : rt0;
  device const uint4* x4 = (device const uint4*)(a.x_q8 + ulong(m) * ulong(a.K_pad));
  device const float2* xm_ds = a.x_ds + ulong(m) * ulong(n_ksup);

  threadgroup uint s_w[2][8][352];  // 22,528 B (<= 32 KiB)
  threadgroup uint* sw0 = s_w[0][wg_k];
  threadgroup uint* sw1 = s_w[1][wg_k];

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint ks = wg_k; ks < n_ksup; ks += 8u) {
    dory2_fitq2_copy_ksup_t5p5_16(sw0, rt0 + ulong(ks) * 352ul, r);
    if (has_t1) dory2_fitq2_copy_ksup_t5p5_16(sw1, rt1 + ulong(ks) * 352ul, r);
    const float2 ds = xm_ds[ks];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    int isum0 = 0;
    int isum1 = 0;
    const ulong x_base = ulong(ks) << 3u;
#pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
      const uint4 xv = x4[x_base + ulong(t)];
      const uint4 w0 = dory2_fitq2_dec16_t5p5_tg(sw0 + t * 44u, r);
      isum0 += dory2_sdot16(w0, xv);
      if (has_t1) {
        const uint4 w1 = dory2_fitq2_dec16_t5p5_tg(sw1 + t * 44u, r);
        isum1 += dory2_sdot16(w1, xv);
      }
    }
    acc0 = fma(ds.x, float(isum0), acc0);
    if (has_t1) acc1 = fma(ds.x, float(isum1), acc1);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* s_red = (threadgroup float*)s_w;  // [2][8][16] = 256 floats
  s_red[wg_k * 16u + r] = acc0;
  s_red[128u + wg_k * 16u + r] = acc1;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint stride = (a.out_stride > 0u) ? a.out_stride : a.rows;
  if (wg_k == 0u) {
    float sum0 = 0.0f;
    for (uint k = 0u; k < 8u; ++k) sum0 += s_red[k * 16u + r];
    const uint n0 = (tr0 << 4u) + r;
    if (n0 < a.rows) {
      const float v0 = sum0 * a.s_eff[n0] + ((a.bias != nullptr) ? a.bias[n0] : 0.0f);
      const ulong oi = ulong(m) * ulong(stride) + ulong(a.col_offset + n0);
      a.y[oi] = (a.add_mode != 0u) ? (a.y[oi] + v0) : v0;
    }
  } else if (wg_k == 1u && has_t1) {
    float sum1 = 0.0f;
    for (uint k = 0u; k < 8u; ++k) sum1 += s_red[128u + k * 16u + r];
    const uint n1 = (tr1 << 4u) + r;
    if (n1 < a.rows) {
      const float v1 = sum1 * a.s_eff[n1] + ((a.bias != nullptr) ? a.bias[n1] : 0.0f);
      const ulong oi = ulong(m) * ulong(stride) + ulong(a.col_offset + n1);
      a.y[oi] = (a.add_mode != 0u) ? (a.y[oi] + v1) : v1;
    }
  }
}

// Zero-spill multi-row specialized T5P5 (code_id=5) GEMV (4 batch rows, 2 tile-rows, 0 stack spills).
// Bit-identical FP32 reduction order to k_dory2_gemv_fitq2_t5p5 for M=2..8 speculative verify.
// Grid: (ceil((rows >> 4) / 2), ceil(batch / 4), 1), Block: (128, 1, 1).
kernel void k_dory2_gemv_fitq2_t5p5_multi(
    constant Dory2GemvFitq2T5p5Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint tiles_r = a.rows >> 4u;
  const uint tr0 = tgid.x << 1u;
  const uint m_base = tgid.y * 4u;
  if (tr0 >= tiles_r || m_base >= a.batch) return;
  const uint m_cnt = min(4u, a.batch - m_base);
  const uint tr1 = tr0 + 1u;
  const bool has_t1 = (tr1 < tiles_r);

  const uint m0 = m_base;
  const uint m1 = min(m_base + 1u, a.batch - 1u);
  const uint m2 = min(m_base + 2u, a.batch - 1u);
  const uint m3 = min(m_base + 3u, a.batch - 1u);

  const uint wg_k = tid >> 4u;  // 0..7
  const uint r = tid & 15u;     // 0..15 row inside 16x16 tile
  const uint n_ksup = a.K_pad >> 7u;
  const ulong row_stride = ulong(a.K_pad >> 4u) * 44ul;
  device const uint* rt0 = a.tiles + ulong(tr0) * row_stride;
  device const uint* rt1 = has_t1 ? (a.tiles + ulong(tr1) * row_stride) : rt0;

  device const uint4* x0 = (device const uint4*)(a.x_q8 + ulong(m0) * ulong(a.K_pad));
  device const uint4* x1 = (device const uint4*)(a.x_q8 + ulong(m1) * ulong(a.K_pad));
  device const uint4* x2 = (device const uint4*)(a.x_q8 + ulong(m2) * ulong(a.K_pad));
  device const uint4* x3 = (device const uint4*)(a.x_q8 + ulong(m3) * ulong(a.K_pad));
  device const float2* ds0 = a.x_ds + ulong(m0) * ulong(n_ksup);
  device const float2* ds1 = a.x_ds + ulong(m1) * ulong(n_ksup);
  device const float2* ds2 = a.x_ds + ulong(m2) * ulong(n_ksup);
  device const float2* ds3 = a.x_ds + ulong(m3) * ulong(n_ksup);

  threadgroup uint s_w[2][8][352];  // 22,528 B (<= 32 KiB)
  threadgroup uint* sw0 = s_w[0][wg_k];
  threadgroup uint* sw1 = s_w[1][wg_k];

  float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
  float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
  for (uint ks = wg_k; ks < n_ksup; ks += 8u) {
    dory2_fitq2_copy_ksup_t5p5_16(sw0, rt0 + ulong(ks) * 352ul, r);
    if (has_t1) dory2_fitq2_copy_ksup_t5p5_16(sw1, rt1 + ulong(ks) * 352ul, r);
    const float sc0 = ds0[ks].x;
    const float sc1 = ds1[ks].x;
    const float sc2 = ds2[ks].x;
    const float sc3 = ds3[ks].x;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    int i0_0 = 0, i0_1 = 0, i0_2 = 0, i0_3 = 0;
    int i1_0 = 0, i1_1 = 0, i1_2 = 0, i1_3 = 0;
    const ulong x_base = ulong(ks) << 3u;
#pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
      const ulong xi = x_base + ulong(t);
      const uint4 xv0 = x0[xi];
      const uint4 xv1 = x1[xi];
      const uint4 xv2 = x2[xi];
      const uint4 xv3 = x3[xi];
      const uint4 w0 = dory2_fitq2_dec16_t5p5_tg(sw0 + t * 44u, r);
      i0_0 += dory2_sdot16(w0, xv0);
      i0_1 += dory2_sdot16(w0, xv1);
      i0_2 += dory2_sdot16(w0, xv2);
      i0_3 += dory2_sdot16(w0, xv3);
      if (has_t1) {
        const uint4 w1 = dory2_fitq2_dec16_t5p5_tg(sw1 + t * 44u, r);
        i1_0 += dory2_sdot16(w1, xv0);
        i1_1 += dory2_sdot16(w1, xv1);
        i1_2 += dory2_sdot16(w1, xv2);
        i1_3 += dory2_sdot16(w1, xv3);
      }
    }
    a0_0 = fma(sc0, float(i0_0), a0_0);
    a0_1 = fma(sc1, float(i0_1), a0_1);
    a0_2 = fma(sc2, float(i0_2), a0_2);
    a0_3 = fma(sc3, float(i0_3), a0_3);
    if (has_t1) {
      a1_0 = fma(sc0, float(i1_0), a1_0);
      a1_1 = fma(sc1, float(i1_1), a1_1);
      a1_2 = fma(sc2, float(i1_2), a1_2);
      a1_3 = fma(sc3, float(i1_3), a1_3);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* s_red = (threadgroup float*)s_w;  // [2][4][8][16] = 1024 floats
  s_red[(0u * 8u + wg_k) * 16u + r] = a0_0;
  s_red[(1u * 8u + wg_k) * 16u + r] = a0_1;
  s_red[(2u * 8u + wg_k) * 16u + r] = a0_2;
  s_red[(3u * 8u + wg_k) * 16u + r] = a0_3;
  s_red[512u + (0u * 8u + wg_k) * 16u + r] = a1_0;
  s_red[512u + (1u * 8u + wg_k) * 16u + r] = a1_1;
  s_red[512u + (2u * 8u + wg_k) * 16u + r] = a1_2;
  s_red[512u + (3u * 8u + wg_k) * 16u + r] = a1_3;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint stride = (a.out_stride > 0u) ? a.out_stride : a.rows;
  if (wg_k < m_cnt) {
    const uint mi = wg_k;
    const uint m = m_base + mi;
    float sum0 = 0.0f;
    for (uint k = 0u; k < 8u; ++k) sum0 += s_red[(mi * 8u + k) * 16u + r];
    const uint n0 = (tr0 << 4u) + r;
    if (n0 < a.rows) {
      const float v0 = sum0 * a.s_eff[n0] + ((a.bias != nullptr) ? a.bias[n0] : 0.0f);
      const ulong oi = ulong(m) * ulong(stride) + ulong(a.col_offset + n0);
      a.y[oi] = (a.add_mode != 0u) ? (a.y[oi] + v0) : v0;
    }
  } else if (wg_k >= 4u && (wg_k - 4u) < m_cnt && has_t1) {
    const uint mi = wg_k - 4u;
    const uint m = m_base + mi;
    float sum1 = 0.0f;
    for (uint k = 0u; k < 8u; ++k) sum1 += s_red[512u + (mi * 8u + k) * 16u + r];
    const uint n1 = (tr1 << 4u) + r;
    if (n1 < a.rows) {
      const float v1 = sum1 * a.s_eff[n1] + ((a.bias != nullptr) ? a.bias[n1] : 0.0f);
      const ulong oi = ulong(m) * ulong(stride) + ulong(a.col_offset + n1);
      a.y[oi] = (a.add_mode != 0u) ? (a.y[oi] + v1) : v1;
    }
  }
}

struct Dory2GemvFitq2GenArgs {
  device const uint*   tiles;
  device const float*  s_eff;
  device const char*   x_q8;
  device const float2* x_ds;
  device const float*  bias;
  device float*        y;
  uint                 rows;
  uint                 K_pad;
  uint                 batch;
  uint                 out_stride;
  uint                 col_offset;
  uint                 code_id;
  float                centre_f32;
  uint                 add_mode;
};

// Generic FTQ2 (code_id 0..5) M=1 GEMV (1 tile-row = 16 outputs/TG, 8 K-splits).
// Grid: (rows >> 4, batch, 1), Block: (128, 1, 1).
kernel void k_dory2_gemv_fitq2_gen(
    constant Dory2GemvFitq2GenArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint tiles_r = a.rows >> 4u;
  const uint tr = tgid.x;
  const uint m = tgid.y;
  if (tr >= tiles_r || m >= a.batch) return;

  const uint wg_k = tid >> 4u;  // 0..7
  const uint r = tid & 15u;     // 0..15
  const uint n_ksup = a.K_pad >> 7u;
  const uint tw_u32 = dory2_fitq2_tile_words(a.code_id);
  const uint sup_u32 = tw_u32 << 3u;
  const ulong row_stride = ulong(a.K_pad >> 4u) * ulong(tw_u32);
  device const uint* rt = a.tiles + ulong(tr) * row_stride;
  device const uint4* x4 = (device const uint4*)(a.x_q8 + ulong(m) * ulong(a.K_pad));
  device const float2* xm_ds = a.x_ds + ulong(m) * ulong(n_ksup);
  const float k_bias = (a.code_id == 3u || a.code_id == 4u || a.code_id == 5u)
                           ? 0.0f
                           : (128.0f - a.centre_f32);

  threadgroup uint s_w[8][352];  // 11,264 B
  threadgroup uint* sw = s_w[wg_k];
  const Dory2Fitq2WinParams wp = dory2_fitq2_make_win_params_cid(a.code_id, r);

  float acc = 0.0f;
  float bias_sum = 0.0f;
  for (uint ks = wg_k; ks < n_ksup; ks += 8u) {
    dory2_fitq2_copy_ksup_16(sw, rt + ulong(ks) * ulong(sup_u32), sup_u32, r);
    const float2 ds = xm_ds[ks];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    int isum = 0;
    const ulong x_base = ulong(ks) << 3u;
    for (uint t = 0u; t < 8u; ++t) {
      const uint4 xv = x4[x_base + ulong(t)];
      const uint4 w = dory2_fitq2_dec16_gen_tg(sw + t * tw_u32, a.code_id, wp, r);
      isum += dory2_sdot16(w, xv);
    }
    acc = fma(ds.x, float(isum), acc);
    if (k_bias != 0.0f) bias_sum += ds.y;
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (k_bias != 0.0f) acc = fma(k_bias, bias_sum, acc);

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* s_red = (threadgroup float*)s_w;  // [8][16]
  s_red[wg_k * 16u + r] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (wg_k == 0u) {
    float sum = 0.0f;
    for (uint k = 0u; k < 8u; ++k) sum += s_red[k * 16u + r];
    const uint out_n = (tr << 4u) + r;
    if (out_n < a.rows) {
      const float v = sum * a.s_eff[out_n] + ((a.bias != nullptr) ? a.bias[out_n] : 0.0f);
      const uint stride = (a.out_stride > 0u) ? a.out_stride : a.rows;
      const ulong oi = ulong(m) * ulong(stride) + ulong(a.col_offset + out_n);
      a.y[oi] = (a.add_mode != 0u) ? (a.y[oi] + v) : v;
    }
  }
}

// Zero-spill Apple9/Apple10 T5P5 (code_id=5) M>64 simdgroup_half8x8 -> float8x8 AMX GEMM!
// Tile: BM=64, BN=64, BK_sub=64 (2 sub-steps/K_SUPER -> 4 barriers per K=128).
// Block: 256 (8 SGs arranged 4M x 2N -> 16x32 = EXACTLY 8 accs/SG, ZERO SPILL on M3 Ultra!).
// Each of 256 threads does 1 coalesced uint4 X-load + 1 L1-cached T5P5 tile-row decode.
// TG mem: EXACTLY 16,384 B (sX[64][64] + sW[64][64] half, aliased with 2-half sC[32][64]) -> 2 WGs/core!
// Grid: (ceil(rows / 64), ceil(batch / 64), 1), Block: (256, 1, 1).
kernel void k_dory2_gemm_fitq2_t5p5(
    constant Dory2GemvFitq2T5p5Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const uint m_tile = tgid.y * 64u;
  const uint tiles_r = a.rows >> 4u;
  const uint tr_base = tgid.x * 4u;
  if (m_tile >= a.batch || tr_base >= tiles_r) return;

  threadgroup uint s_tg[4096];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);      // [64][64] (8,192 B)
  threadgroup half*  sW = (threadgroup half*)(s_tg + 2048);   // [64][64] (8,192 B)
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);     // [32][64] (8,192 B, 2-half epilogue)

  const uint wm = (sg >> 1u) * 16u;  // 0, 16, 32, 48
  const uint wn = (sg & 1u) * 32u;   // 0, 32
  const uint m_tile_rem = min(64u, a.batch - m_tile);
  const uint n_ksup = a.K_pad >> 7u;
  const ulong row_stride = ulong(a.K_pad >> 4u) * 44ul;

  // 256 threads -> 64 M-rows x 4 uint4s (64 bytes) = 1 uint4/thread!
  const uint xr = tid >> 2u;            // 0..63
  const uint xseg = (tid & 3u) << 4u;   // 0, 16, 32, 48
  const bool x_ok = (xr < m_tile_rem);

  // 256 threads -> 4 row-tiles x 4 K-tiles x 16 rows = 1 T5P5 decode/thread!
  const uint wt = tid >> 6u;            // 0..3 row-tile
  const uint kt = (tid >> 4u) & 3u;     // 0..3 K-tile inside 64-col half
  const uint rr = tid & 15u;            // 0..15 row inside 16x16 tile
  const uint nr = (wt << 4u) + rr;      // 0..63 N-row
  const bool w_ok = (tr_base + wt < tiles_r);
  device const uint* w_rt = w_ok ? (a.tiles + ulong(tr_base + wt) * row_stride) : nullptr;
  const bool sg_active = (wm < m_tile_rem);

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  for (uint ks = 0u; ks < n_ksup; ++ks) {
    const float xsc = x_ok ? a.x_ds[ulong(m_tile + xr) * ulong(n_ksup) + ulong(ks)].x : 0.0f;

    for (uint hk = 0u; hk < 2u; ++hk) {
      threadgroup half4* dx = (threadgroup half4*)(sX + xr * 64u + xseg);
      if (x_ok) {
        const uint4 p = *((device const uint4*)(
            a.x_q8 + ulong(m_tile + xr) * ulong(a.K_pad) +
            (ulong(ks) << 7u) + (ulong(hk) << 6u) + ulong(xseg)));
        dx[0] = dory2_unpack_i8x4_scaled_h4(p.x, xsc);
        dx[1] = dory2_unpack_i8x4_scaled_h4(p.y, xsc);
        dx[2] = dory2_unpack_i8x4_scaled_h4(p.z, xsc);
        dx[3] = dory2_unpack_i8x4_scaled_h4(p.w, xsc);
      } else {
        dx[0] = half4(0.0h); dx[1] = half4(0.0h);
        dx[2] = half4(0.0h); dx[3] = half4(0.0h);
      }

      threadgroup half4* dw = (threadgroup half4*)(sW + nr * 64u + (kt << 4u));
      if (w_ok) {
        device const uint* tw = w_rt + ulong((ks << 3u) + (hk << 2u) + kt) * 44ul;
        const uint4 wq = dory2_fitq2_dec16_t5p5_dev(tw, rr);
        dw[0] = dory2_unpack_i8x4_h4(wq.x);
        dw[1] = dory2_unpack_i8x4_h4(wq.y);
        dw[2] = dory2_unpack_i8x4_h4(wq.z);
        dw[3] = dory2_unpack_i8x4_h4(wq.w);
      } else {
        dw[0] = half4(0.0h); dw[1] = half4(0.0h);
        dw[2] = half4(0.0h); dw[3] = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
#pragma unroll
        for (uint sub = 0u; sub < 64u; sub += 8u) {
          simdgroup_half8x8 fa0, fa1;
          simdgroup_load(fa0, sX + (wm + 0u) * 64u + sub, 64, ulong2(0, 0), false);
          simdgroup_load(fa1, sX + (wm + 8u) * 64u + sub, 64, ulong2(0, 0), false);
#pragma unroll
          for (uint in = 0u; in < 4u; ++in) {
            simdgroup_half8x8 fb;
            simdgroup_load(fb, sW + (wn + in * 8u) * 64u + sub, 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
            simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint stride = (a.out_stride > 0u) ? a.out_stride : a.rows;
  const uint my_half = sg >> 2u;
  for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
    const uint m_base = m_tile + half_idx * 32u;
    if (m_base >= a.batch) break;
    if (my_half == half_idx) {
      const uint lwm = wm - half_idx * 32u;
#pragma unroll
      for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
        for (uint in = 0u; in < 4u; ++in) {
          simdgroup_store(acc[im][in], sC + (lwm + im * 8u) * 64u + (wn + in * 8u), 64, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint h_rem = min(32u, a.batch - m_base);
    const uint out_elems = h_rem * 64u;
    for (uint idx = tid; idx < out_elems; idx += 256u) {
      const uint mr = idx >> 6u;
      const uint nr_o = idx & 63u;
      const uint gn = (tr_base << 4u) + nr_o;
      if (gn < a.rows) {
        const float sc = a.s_eff[gn];
        const float bi = (a.bias != nullptr) ? a.bias[gn] : 0.0f;
        const float v = fma(sc, sC[idx], bi);
        const ulong oi = ulong(m_base + mr) * ulong(stride) + ulong(a.col_offset + gn);
        a.y[oi] = (a.add_mode != 0u) ? (a.y[oi] + v) : v;
      }
    }
    if (half_idx == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Lean low-M (2 <= M <= 192, e.g. C=1 prefill) T5P5 AMX GEMM:
// High-throughput exact-FP32-scaled T5P5 AMX GEMM for M=2..16 (4-way K-split, BM=8, BN=32).
// Coalesced TG staging + exact int8->half AMX accumulation over 128-col superblocks + FP32 xsc scale.
// Grid: (ceil((rows >> 4) / 2), ceil(batch / 8), 1), Block: (128, 1, 1).
kernel void k_dory2_gemm_fitq2_t5p5_m8_amx(
    constant Dory2GemvFitq2T5p5Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const uint tiles_r = a.rows >> 4u;
  const uint tr0 = tgid.x << 1u;
  const uint m_base = tgid.y * 8u;
  if (tr0 >= tiles_r || m_base >= a.batch) return;
  const uint m_cnt = min(8u, a.batch - m_base);
  const uint tr1 = tr0 + 1u;
  const bool has_t1 = (tr1 < tiles_r);
  const uint lane = tid & 31u;

  const uint n_ksup = a.K_pad >> 7u;
  const ulong row_stride = ulong(a.K_pad >> 4u) * 44ul;
  device const uint* rt0 = a.tiles + ulong(tr0) * row_stride;
  device const uint* rt1 = has_t1 ? (a.tiles + ulong(tr1) * row_stride) : rt0;

  // 10,624 B total TG memory (3+ TGs/core, zero cross-SG barriers inside ks loop).
  // Accumulates even (ks%8==sg) and odd (ks%8==sg+4) K-superblocks separately so the
  // final 8-bucket sum matches k_dory2_gemv_fitq2_t5p5 bit-for-bit (0 ULP diff!).
  threadgroup uint  s_raw[4][2][44];
  threadgroup half  sW[4][32][16];
  threadgroup half  sX[4][8][16];
  threadgroup float sC[4][8][32];

  const uint xr = lane >> 2u;          // 0..7
  const uint xc = (lane & 3u) << 2u;   // 0, 4, 8, 12
  const bool x_ok = (xr < m_cnt);
  const uint w_half = lane >> 4u;      // 0 or 1
  const uint w_row = lane & 15u;       // 0..15
  const bool w_ok = (w_half == 0u) || has_t1;

  float ev0 = 0.0f, ev1 = 0.0f, ev2 = 0.0f, ev3 = 0.0f;
  float ev4 = 0.0f, ev5 = 0.0f, ev6 = 0.0f, ev7 = 0.0f;
  float od0 = 0.0f, od1 = 0.0f, od2 = 0.0f, od3 = 0.0f;
  float od4 = 0.0f, od5 = 0.0f, od6 = 0.0f, od7 = 0.0f;

  for (uint ks = sg; ks < n_ksup; ks += 4u) {
    simdgroup_float8x8 ks_acc[4];
#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      ks_acc[in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const ulong ks_tile_base = ulong(ks) * 352ul;
    const ulong ks_col_base = ulong(ks) << 7u;
#pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
      const ulong t_off = ks_tile_base + ulong(t) * 44ul;
      s_raw[sg][0][lane] = rt0[t_off + ulong(lane)];
      if (lane < 12u) s_raw[sg][0][lane + 32u] = rt0[t_off + ulong(lane + 32u)];
      if (has_t1) {
        s_raw[sg][1][lane] = rt1[t_off + ulong(lane)];
        if (lane < 12u) s_raw[sg][1][lane + 32u] = rt1[t_off + ulong(lane + 32u)];
      }

      const uint pk = x_ok ? *((device const uint*)(
          a.x_q8 + ulong(m_base + xr) * ulong(a.K_pad) + ks_col_base + (ulong(t) << 4u) + ulong(xc)))
                           : 0u;
      *((threadgroup half4*)(&sX[sg][xr][xc])) = dory2_unpack_i8x4_h4(pk);
      simdgroup_barrier(mem_flags::mem_threadgroup);

      threadgroup half4* dw = (threadgroup half4*)(&sW[sg][lane][0]);
      if (w_ok) {
        const uint4 wq = dory2_fitq2_dec16_t5p5_tg(s_raw[sg][w_half], w_row);
        dw[0] = dory2_unpack_i8x4_h4(wq.x);
        dw[1] = dory2_unpack_i8x4_h4(wq.y);
        dw[2] = dory2_unpack_i8x4_h4(wq.z);
        dw[3] = dory2_unpack_i8x4_h4(wq.w);
      } else {
        dw[0] = half4(0.0h); dw[1] = half4(0.0h);
        dw[2] = half4(0.0h); dw[3] = half4(0.0h);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (uint sub = 0u; sub < 16u; sub += 8u) {
        simdgroup_half8x8 fa;
        simdgroup_load(fa, &sX[sg][0][sub], 16, ulong2(0, 0), false);
#pragma unroll
        for (uint in = 0u; in < 4u; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, &sW[sg][in * 8u][sub], 16, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(ks_acc[in], fa, fb, ks_acc[in]);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      simdgroup_store(ks_acc[in], &sC[sg][0][in * 8u], 32, ulong2(0, 0), false);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float sc0 = a.x_ds[ulong(m_base + 0u) * ulong(n_ksup) + ulong(ks)].x;
    const float sc1 = (1u < m_cnt) ? a.x_ds[ulong(m_base + 1u) * ulong(n_ksup) + ulong(ks)].x : 0.0f;
    const float sc2 = (2u < m_cnt) ? a.x_ds[ulong(m_base + 2u) * ulong(n_ksup) + ulong(ks)].x : 0.0f;
    const float sc3 = (3u < m_cnt) ? a.x_ds[ulong(m_base + 3u) * ulong(n_ksup) + ulong(ks)].x : 0.0f;
    const float sc4 = (4u < m_cnt) ? a.x_ds[ulong(m_base + 4u) * ulong(n_ksup) + ulong(ks)].x : 0.0f;
    const float sc5 = (5u < m_cnt) ? a.x_ds[ulong(m_base + 5u) * ulong(n_ksup) + ulong(ks)].x : 0.0f;
    const float sc6 = (6u < m_cnt) ? a.x_ds[ulong(m_base + 6u) * ulong(n_ksup) + ulong(ks)].x : 0.0f;
    const float sc7 = (7u < m_cnt) ? a.x_ds[ulong(m_base + 7u) * ulong(n_ksup) + ulong(ks)].x : 0.0f;
    if ((ks & 4u) == 0u) {
      ev0 = fma(sc0, sC[sg][0][lane], ev0);
      ev1 = fma(sc1, sC[sg][1][lane], ev1);
      ev2 = fma(sc2, sC[sg][2][lane], ev2);
      ev3 = fma(sc3, sC[sg][3][lane], ev3);
      ev4 = fma(sc4, sC[sg][4][lane], ev4);
      ev5 = fma(sc5, sC[sg][5][lane], ev5);
      ev6 = fma(sc6, sC[sg][6][lane], ev6);
      ev7 = fma(sc7, sC[sg][7][lane], ev7);
    } else {
      od0 = fma(sc0, sC[sg][0][lane], od0);
      od1 = fma(sc1, sC[sg][1][lane], od1);
      od2 = fma(sc2, sC[sg][2][lane], od2);
      od3 = fma(sc3, sC[sg][3][lane], od3);
      od4 = fma(sc4, sC[sg][4][lane], od4);
      od5 = fma(sc5, sC[sg][5][lane], od5);
      od6 = fma(sc6, sC[sg][6][lane], od6);
      od7 = fma(sc7, sC[sg][7][lane], od7);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Alias sW (4096 B) as sC_od (4096 B) for exact 8-bucket left-to-right reduction!
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* sC_od = (threadgroup float*)(&sW[0][0][0]);  // [4][8][32] = 4096 B
  sC[sg][0][lane] = ev0; sC[sg][1][lane] = ev1; sC[sg][2][lane] = ev2; sC[sg][3][lane] = ev3;
  sC[sg][4][lane] = ev4; sC[sg][5][lane] = ev5; sC[sg][6][lane] = ev6; sC[sg][7][lane] = ev7;
  sC_od[(sg * 8u + 0u) * 32u + lane] = od0;
  sC_od[(sg * 8u + 1u) * 32u + lane] = od1;
  sC_od[(sg * 8u + 2u) * 32u + lane] = od2;
  sC_od[(sg * 8u + 3u) * 32u + lane] = od3;
  sC_od[(sg * 8u + 4u) * 32u + lane] = od4;
  sC_od[(sg * 8u + 5u) * 32u + lane] = od5;
  sC_od[(sg * 8u + 6u) * 32u + lane] = od6;
  sC_od[(sg * 8u + 7u) * 32u + lane] = od7;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint gn = (tr0 << 4u) + lane;
  if (gn < a.rows) {
    const float se = a.s_eff[gn];
    const float bv = (a.bias != nullptr) ? a.bias[gn] : 0.0f;
    const uint stride = (a.out_stride > 0u) ? a.out_stride : a.rows;
    for (uint mi = sg; mi < m_cnt; mi += 4u) {
      float sum = 0.0f;
      sum += sC[0][mi][lane];
      sum += sC[1][mi][lane];
      sum += sC[2][mi][lane];
      sum += sC[3][mi][lane];
      sum += sC_od[(0u * 8u + mi) * 32u + lane];
      sum += sC_od[(1u * 8u + mi) * 32u + lane];
      sum += sC_od[(2u * 8u + mi) * 32u + lane];
      sum += sC_od[(3u * 8u + mi) * 32u + lane];
      const float v = sum * se + bv;
      const ulong oi = ulong(m_base + mi) * ulong(stride) + ulong(a.col_offset + gn);
      a.y[oi] = (a.add_mode != 0u) ? (a.y[oi] + v) : v;
    }
  }
}

// Tile: BM=32, BN=64, BK_sub=64; Block: 128 (4 SGs: 2M x 2N -> 16x32 = 8 accs/SG, 12.75 KiB TG!).
// Doubles GPU wave count on 60-core M3 Ultra at C=1 (M=133 -> 240 TGs = exact 4 waves!).
// Grid: (ceil(rows / 64), ceil(batch / 32), 1), Block: (128, 1, 1).
kernel void k_dory2_gemm_fitq2_t5p5_m32(
    constant Dory2GemvFitq2T5p5Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const uint m_tile = tgid.y * 32u;
  const uint tiles_r = a.rows >> 4u;
  const uint tr_base = tgid.x * 4u;
  if (m_tile >= a.batch || tr_base >= tiles_r) return;

  // sX[32][68] (4,352 B) + sW[64][68] (8,704 B) = 13,056 B (<= 16 KiB), aliased with sC[32][64] (8,192 B).
  threadgroup uint s_tg[3264];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);      // [32][68]
  threadgroup half*  sW = (threadgroup half*)(s_tg + 1088);   // [64][68]
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);     // [32][64]

  const uint wm = (sg >> 1u) * 16u;  // 0 or 16
  const uint wn = (sg & 1u) * 32u;   // 0 or 32
  const uint m_tile_rem = min(32u, a.batch - m_tile);
  const uint n_ksup = a.K_pad >> 7u;
  const ulong row_stride = ulong(a.K_pad >> 4u) * 44ul;

  // 128 threads -> 32 M-rows x 4 uint4s (64 bytes) = 1 uint4/thread!
  const uint xr = tid >> 2u;            // 0..31
  const uint xseg = (tid & 3u) << 4u;   // 0, 16, 32, 48
  const bool x_ok = (xr < m_tile_rem);

  const uint wt = tid >> 5u;            // 0..3 row-tile
  const uint kh = (tid >> 4u) & 1u;     // 0..1 pair of 16-col tiles
  const uint rr = tid & 15u;            // 0..15 row inside 16x16 tile
  const uint nr = (wt << 4u) + rr;      // 0..63 N-row
  const bool w_ok = (tr_base + wt < tiles_r);
  device const uint* w_rt = w_ok ? (a.tiles + ulong(tr_base + wt) * row_stride) : nullptr;
  const bool sg_active = (wm < m_tile_rem);

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  for (uint ks = 0u; ks < n_ksup; ++ks) {
    const float xsc = x_ok ? a.x_ds[ulong(m_tile + xr) * ulong(n_ksup) + ulong(ks)].x : 0.0f;

    for (uint hk = 0u; hk < 2u; ++hk) {
      threadgroup half4* dx = (threadgroup half4*)(sX + xr * 68u + xseg);
      if (x_ok) {
        const uint4 p = *((device const uint4*)(
            a.x_q8 + ulong(m_tile + xr) * ulong(a.K_pad) +
            (ulong(ks) << 7u) + (ulong(hk) << 6u) + ulong(xseg)));
        dx[0] = dory2_unpack_i8x4_scaled_h4(p.x, xsc);
        dx[1] = dory2_unpack_i8x4_scaled_h4(p.y, xsc);
        dx[2] = dory2_unpack_i8x4_scaled_h4(p.z, xsc);
        dx[3] = dory2_unpack_i8x4_scaled_h4(p.w, xsc);
      } else {
        dx[0] = half4(0.0h); dx[1] = half4(0.0h);
        dx[2] = half4(0.0h); dx[3] = half4(0.0h);
      }

      threadgroup half4* dw = (threadgroup half4*)(sW + nr * 68u + (kh << 5u));
      if (w_ok) {
        device const uint* tw0 = w_rt + ulong((ks << 3u) + (hk << 2u) + (kh << 1u)) * 44ul;
        const uint4 wq0 = dory2_fitq2_dec16_t5p5_dev(tw0, rr);
        const uint4 wq1 = dory2_fitq2_dec16_t5p5_dev(tw0 + 44u, rr);
        dw[0] = dory2_unpack_i8x4_h4(wq0.x);
        dw[1] = dory2_unpack_i8x4_h4(wq0.y);
        dw[2] = dory2_unpack_i8x4_h4(wq0.z);
        dw[3] = dory2_unpack_i8x4_h4(wq0.w);
        dw[4] = dory2_unpack_i8x4_h4(wq1.x);
        dw[5] = dory2_unpack_i8x4_h4(wq1.y);
        dw[6] = dory2_unpack_i8x4_h4(wq1.z);
        dw[7] = dory2_unpack_i8x4_h4(wq1.w);
      } else {
        for (uint q = 0u; q < 8u; ++q) dw[q] = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
#pragma unroll
        for (uint sub = 0u; sub < 64u; sub += 8u) {
          simdgroup_half8x8 fa0, fa1;
          simdgroup_load(fa0, sX + (wm + 0u) * 68u + sub, 68, ulong2(0, 0), false);
          simdgroup_load(fa1, sX + (wm + 8u) * 68u + sub, 68, ulong2(0, 0), false);
#pragma unroll
          for (uint in = 0u; in < 4u; ++in) {
            simdgroup_half8x8 fb;
            simdgroup_load(fb, sW + (wn + in * 8u) * 68u + sub, 68, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
            simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

#pragma unroll
  for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      simdgroup_store(acc[im][in], sC + (wm + im * 8u) * 64u + (wn + in * 8u), 64, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint stride = (a.out_stride > 0u) ? a.out_stride : a.rows;
  const uint out_elems = m_tile_rem * 64u;
  for (uint idx = tid; idx < out_elems; idx += 128u) {
    const uint mr = idx >> 6u;
    const uint nr_o = idx & 63u;
    const uint gm = m_tile + mr;
    const uint gn = (tr_base << 4u) + nr_o;
    if (gn < a.rows) {
      const float sc = a.s_eff[gn];
      const float bi = (a.bias != nullptr) ? a.bias[gn] : 0.0f;
      const float v = fma(sc, sC[idx], bi);
      const ulong oi = ulong(gm) * ulong(stride) + ulong(a.col_offset + gn);
      a.y[oi] = (a.add_mode != 0u) ? (a.y[oi] + v) : v;
    }
  }
}

// ===========================================================================
// 3B. Wave C: T5P5 -> INT8 Unpack-Once & Pure Aligned INT8 AMX GEMM/GEMV
// ===========================================================================

struct Dory2UnpackT5p5I8Args {
  device const uint* tiles;
  device char*       w_i8;
  uint               rows;
  uint               K_pad;
};

// Unpacks T5P5 16x16 tiles ONCE into coalesced row-major int8_t [rows, K_pad].
// 16 K-tiles x 16 rows = 256 threads/TG, 1 uint4 (16 bytes) store/thread!
// Grid: (((K_pad >> 4) + 15) / 16, rows >> 4, 1), Block: (256, 1, 1).
kernel void k_dory2_unpack_t5p5_i8(
    constant Dory2UnpackT5p5I8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint tr = tgid.y;
  const uint tc = tgid.x * 16u + (tid >> 4u);
  const uint rr = tid & 15u;
  const uint n_tc = a.K_pad >> 4u;
  if (tc >= n_tc || (tr << 4u) >= a.rows) return;
  device const uint* tw = a.tiles + (ulong(tr) * ulong(n_tc) + ulong(tc)) * 44ul;
  const uint4 wq = dory2_fitq2_dec16_t5p5_dev(tw, rr);
  const uint row = (tr << 4u) + rr;
  *((device uint4*)(a.w_i8 + ulong(row) * ulong(a.K_pad) + (ulong(tc) << 4u))) = wq;
}

struct Dory2GemmI8Args {
  device const char*   w_i8;
  device const float*  s_eff;
  device const char*   x_q8;
  device const float2* x_ds;
  device const float*  bias;
  device float*        y;
  uint                 rows;
  uint                 K_pad;
  uint                 batch;
  uint                 out_stride;
  uint                 col_offset;
  uint                 add_mode;
};

// Pure aligned INT8 M=1 GEMV (2 rows/sg = 8 rows/TG, 0 TG mem, 0 trellis ALU!).
// Grid: (ceil(rows / 8), batch, 1), Block: (128, 1, 1).
kernel void k_dory2_gemv_i8(
    constant Dory2GemmI8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint r0 = tgid.x * 8u + (sg << 1u);
  const uint m = tgid.y;
  if (r0 >= a.rows || m >= a.batch) return;
  const bool has1 = (r0 + 1u < a.rows);

  const uint n_ksup = a.K_pad >> 7u;
  device const uint4* w0 = (device const uint4*)(a.w_i8 + ulong(r0) * ulong(a.K_pad));
  device const uint4* w1 = has1 ? (device const uint4*)(a.w_i8 + ulong(r0 + 1u) * ulong(a.K_pad)) : w0;
  device const uint4* x4 = (device const uint4*)(a.x_q8 + ulong(m) * ulong(a.K_pad));
  device const float2* xm_ds = a.x_ds + ulong(m) * ulong(n_ksup);

  const uint sub = lane & 7u;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint ks = lane >> 3u; ks < n_ksup; ks += 4u) {
    const uint idx = (ks << 3u) + sub;
    const float d = xm_ds[ks].x;
    const uint4 xv = x4[idx];
    acc0 = fma(d, float(dory2_sdot16(w0[idx], xv)), acc0);
    if (has1) acc1 = fma(d, float(dory2_sdot16(w1[idx], xv)), acc1);
  }
  acc0 = simd_sum(acc0);
  if (has1) acc1 = simd_sum(acc1);
  if (lane == 0u) {
    const uint stride = (a.out_stride > 0u) ? a.out_stride : a.rows;
    device float* dst0 = a.y + ulong(m) * ulong(stride) + ulong(a.col_offset + r0);
    const float v0 = fma(a.s_eff[r0], acc0, (a.bias != nullptr) ? a.bias[r0] : 0.0f);
    dst0[0] = (a.add_mode != 0u) ? (dst0[0] + v0) : v0;
    if (has1) {
      const float v1 = fma(a.s_eff[r0 + 1u], acc1, (a.bias != nullptr) ? a.bias[r0 + 1u] : 0.0f);
      dst0[1] = (a.add_mode != 0u) ? (dst0[1] + v1) : v1;
    }
  }
}

// Zero-spill multi-row aligned INT8 GEMV (4 batch rows sharing 1 weight load, bit-exact with M=1).
// Grid: (ceil(rows / 8), ceil(batch / 4), 1), Block: (128, 1, 1).
kernel void k_dory2_gemv_i8_multi(
    constant Dory2GemmI8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint r0 = tgid.x * 8u + (sg << 1u);
  const uint m_base = tgid.y * 4u;
  if (r0 >= a.rows || m_base >= a.batch) return;
  const uint m_cnt = min(4u, a.batch - m_base);
  const bool has1 = (r0 + 1u < a.rows);

  const uint m0 = m_base;
  const uint m1 = min(m_base + 1u, a.batch - 1u);
  const uint m2 = min(m_base + 2u, a.batch - 1u);
  const uint m3 = min(m_base + 3u, a.batch - 1u);

  const uint n_ksup = a.K_pad >> 7u;
  device const uint4* w0 = (device const uint4*)(a.w_i8 + ulong(r0) * ulong(a.K_pad));
  device const uint4* w1 = has1 ? (device const uint4*)(a.w_i8 + ulong(r0 + 1u) * ulong(a.K_pad)) : w0;
  device const uint4* x0 = (device const uint4*)(a.x_q8 + ulong(m0) * ulong(a.K_pad));
  device const uint4* x1 = (device const uint4*)(a.x_q8 + ulong(m1) * ulong(a.K_pad));
  device const uint4* x2 = (device const uint4*)(a.x_q8 + ulong(m2) * ulong(a.K_pad));
  device const uint4* x3 = (device const uint4*)(a.x_q8 + ulong(m3) * ulong(a.K_pad));
  device const float2* ds0 = a.x_ds + ulong(m0) * ulong(n_ksup);
  device const float2* ds1 = a.x_ds + ulong(m1) * ulong(n_ksup);
  device const float2* ds2 = a.x_ds + ulong(m2) * ulong(n_ksup);
  device const float2* ds3 = a.x_ds + ulong(m3) * ulong(n_ksup);

  const uint sub = lane & 7u;
  float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
  float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
  for (uint ks = lane >> 3u; ks < n_ksup; ks += 4u) {
    const uint idx = (ks << 3u) + sub;
    const uint4 wv0 = w0[idx];
    const uint4 xv0 = x0[idx]; const float d0 = ds0[ks].x;
    const uint4 xv1 = x1[idx]; const float d1 = ds1[ks].x;
    const uint4 xv2 = x2[idx]; const float d2 = ds2[ks].x;
    const uint4 xv3 = x3[idx]; const float d3 = ds3[ks].x;
    a0_0 = fma(d0, float(dory2_sdot16(wv0, xv0)), a0_0);
    a0_1 = fma(d1, float(dory2_sdot16(wv0, xv1)), a0_1);
    a0_2 = fma(d2, float(dory2_sdot16(wv0, xv2)), a0_2);
    a0_3 = fma(d3, float(dory2_sdot16(wv0, xv3)), a0_3);
    if (has1) {
      const uint4 wv1 = w1[idx];
      a1_0 = fma(d0, float(dory2_sdot16(wv1, xv0)), a1_0);
      a1_1 = fma(d1, float(dory2_sdot16(wv1, xv1)), a1_1);
      a1_2 = fma(d2, float(dory2_sdot16(wv1, xv2)), a1_2);
      a1_3 = fma(d3, float(dory2_sdot16(wv1, xv3)), a1_3);
    }
  }
  const uint stride = (a.out_stride > 0u) ? a.out_stride : a.rows;
  const float b0 = (a.bias != nullptr) ? a.bias[r0] : 0.0f;
  const float b1 = (has1 && a.bias != nullptr) ? a.bias[r0 + 1u] : 0.0f;
  a0_0 = simd_sum(a0_0); a0_1 = simd_sum(a0_1); a0_2 = simd_sum(a0_2); a0_3 = simd_sum(a0_3);
  if (has1) {
    a1_0 = simd_sum(a1_0); a1_1 = simd_sum(a1_1); a1_2 = simd_sum(a1_2); a1_3 = simd_sum(a1_3);
  }
  if (lane == 0u) {
    const float v0[4] = {
        fma(a.s_eff[r0], a0_0, b0), fma(a.s_eff[r0], a0_1, b0),
        fma(a.s_eff[r0], a0_2, b0), fma(a.s_eff[r0], a0_3, b0)};
    const float v1[4] = {
        has1 ? fma(a.s_eff[r0 + 1u], a1_0, b1) : 0.0f,
        has1 ? fma(a.s_eff[r0 + 1u], a1_1, b1) : 0.0f,
        has1 ? fma(a.s_eff[r0 + 1u], a1_2, b1) : 0.0f,
        has1 ? fma(a.s_eff[r0 + 1u], a1_3, b1) : 0.0f};
    for (uint mi = 0u; mi < m_cnt; ++mi) {
      device float* dst0 = a.y + ulong(m_base + mi) * ulong(stride) + ulong(a.col_offset + r0);
      dst0[0] = (a.add_mode != 0u) ? (dst0[0] + v0[mi]) : v0[mi];
      if (has1) dst0[1] = (a.add_mode != 0u) ? (dst0[1] + v1[mi]) : v1[mi];
    }
  }
}

// Pure aligned INT8 simdgroup_half8x8 -> float8x8 AMX GEMM with register prefetch!
// Tile: BM=64, BN=64, BK=64, stride=64; Block: 256 (8 SGs: 4M x 2N -> 16x32 = 8 accs/SG, ZERO SPILL!).
// TG mem: EXACTLY 16,384 B (sX[64][64] + sW[64][64] half, aliased with 2-half sC[32][64]) -> 2 WGs/core!
// Grid: (ceil(rows / 64), ceil(batch / 64), 1), Block: (256, 1, 1).
kernel void k_dory2_gemm_i8_amx(
    constant Dory2GemmI8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const uint m_tile = tgid.y * 64u;
  const uint n_tile = tgid.x * 64u;
  if (m_tile >= a.batch || n_tile >= a.rows) return;

  threadgroup uint s_tg[4096];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);      // [64][64] (8,192 B)
  threadgroup half*  sW = (threadgroup half*)(s_tg + 2048);   // [64][64] (8,192 B)
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);     // [32][64] (8,192 B)

  const uint wm = (sg >> 1u) * 16u;
  const uint wn = (sg & 1u) * 32u;
  const uint m_tile_rem = min(64u, a.batch - m_tile);
  const uint n_ksup = a.K_pad >> 7u;
  const uint n_steps = n_ksup << 1u;  // 64 K-cols per step

  const uint r = tid >> 2u;           // 0..63
  const uint seg = (tid & 3u) << 4u;  // 0, 16, 32, 48
  const bool x_ok = (r < m_tile_rem);
  const bool w_ok = (n_tile + r < a.rows);
  const bool sg_active = (wm < m_tile_rem);

  device const char* x_row = x_ok ? (a.x_q8 + ulong(m_tile + r) * ulong(a.K_pad)) : nullptr;
  device const char* w_row = w_ok ? (a.w_i8 + ulong(n_tile + r) * ulong(a.K_pad)) : nullptr;
  device const float2* ds_row = x_ok ? (a.x_ds + ulong(m_tile + r) * ulong(n_ksup)) : nullptr;

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  // Prefetch step 0 into registers
  uint4 pf_x = (n_steps > 0u && x_ok) ? *((device const uint4*)(x_row + seg)) : uint4(0u);
  uint4 pf_w = (n_steps > 0u && w_ok) ? *((device const uint4*)(w_row + seg)) : uint4(0u);
  float pf_xsc = (n_steps > 0u && x_ok) ? ds_row[0].x : 0.0f;

  for (uint step = 0u; step < n_steps; ++step) {
    threadgroup half4* dx = (threadgroup half4*)(sX + r * 64u + seg);
    if (x_ok) {
      dx[0] = dory2_unpack_i8x4_scaled_h4(pf_x.x, pf_xsc);
      dx[1] = dory2_unpack_i8x4_scaled_h4(pf_x.y, pf_xsc);
      dx[2] = dory2_unpack_i8x4_scaled_h4(pf_x.z, pf_xsc);
      dx[3] = dory2_unpack_i8x4_scaled_h4(pf_x.w, pf_xsc);
    } else {
      dx[0] = half4(0.0h); dx[1] = half4(0.0h);
      dx[2] = half4(0.0h); dx[3] = half4(0.0h);
    }

    threadgroup half4* dw = (threadgroup half4*)(sW + r * 64u + seg);
    if (w_ok) {
      dw[0] = dory2_unpack_i8x4_h4(pf_w.x);
      dw[1] = dory2_unpack_i8x4_h4(pf_w.y);
      dw[2] = dory2_unpack_i8x4_h4(pf_w.z);
      dw[3] = dory2_unpack_i8x4_h4(pf_w.w);
    } else {
      dw[0] = half4(0.0h); dw[1] = half4(0.0h);
      dw[2] = half4(0.0h); dw[3] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Issue global prefetch for step + 1 overlapping all 8 AMX rounds!
    const uint next = step + 1u;
    if (next < n_steps) {
      const ulong k_off = (ulong(next) << 6u) + ulong(seg);
      if (x_ok) {
        pf_x = *((device const uint4*)(x_row + k_off));
        if ((next & 1u) == 0u) pf_xsc = ds_row[next >> 1u].x;
      }
      if (w_ok) {
        pf_w = *((device const uint4*)(w_row + k_off));
      }
    }

    if (sg_active) {
#pragma unroll
      for (uint sub = 0u; sub < 64u; sub += 8u) {
        simdgroup_half8x8 fa0, fa1;
        simdgroup_load(fa0, sX + (wm + 0u) * 64u + sub, 64, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + (wm + 8u) * 64u + sub, 64, ulong2(0, 0), false);
#pragma unroll
        for (uint in = 0u; in < 4u; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, sW + (wn + in * 8u) * 64u + sub, 64, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
          simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
        }
      }
    }
    if (next < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint stride = (a.out_stride > 0u) ? a.out_stride : a.rows;
  const uint my_half = sg >> 2u;
  for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
    const uint m_base = m_tile + half_idx * 32u;
    if (m_base >= a.batch) break;
    if (my_half == half_idx) {
      const uint lwm = wm - half_idx * 32u;
#pragma unroll
      for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
        for (uint in = 0u; in < 4u; ++in) {
          simdgroup_store(acc[im][in], sC + (lwm + im * 8u) * 64u + (wn + in * 8u), 64, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint h_rem = min(32u, a.batch - m_base);
    const uint out_elems = h_rem * 64u;
    for (uint idx = tid; idx < out_elems; idx += 256u) {
      const uint mr = idx >> 6u;
      const uint nr_o = idx & 63u;
      const uint gn = n_tile + nr_o;
      if (gn < a.rows) {
        const float sc = a.s_eff[gn];
        const float bi = (a.bias != nullptr) ? a.bias[gn] : 0.0f;
        const float v = fma(sc, sC[idx], bi);
        const ulong oi = ulong(m_base + mr) * ulong(stride) + ulong(a.col_offset + gn);
        a.y[oi] = (a.add_mode != 0u) ? (a.y[oi] + v) : v;
      }
    }
    if (half_idx == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Lean low-M (2 <= M <= 64) pure aligned INT8 AMX GEMM:
// Tile: BM=32, BN=64, BK=64, stride=64; Block: 128 (4 SGs: 2M x 2N -> 16x32 = 8 accs/SG, 12 KiB TG!).
// Grid: (ceil(rows / 64), ceil(batch / 32), 1), Block: (128, 1, 1).
kernel void k_dory2_gemm_i8_amx_m32(
    constant Dory2GemmI8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const uint m_tile = tgid.y * 32u;
  const uint n_tile = tgid.x * 64u;
  if (m_tile >= a.batch || n_tile >= a.rows) return;

  threadgroup uint s_tg[3072];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);      // [32][64] (4,096 B)
  threadgroup half*  sW = (threadgroup half*)(s_tg + 1024);   // [64][64] (8,192 B)
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);     // [32][64] (8,192 B)

  const uint wm = (sg >> 1u) * 16u;
  const uint wn = (sg & 1u) * 32u;
  const uint m_tile_rem = min(32u, a.batch - m_tile);
  const uint n_ksup = a.K_pad >> 7u;
  const uint n_steps = n_ksup << 1u;

  const uint xr = tid >> 2u;           // 0..31
  const uint xseg = (tid & 3u) << 4u;  // 0, 16, 32, 48
  const bool x_ok = (xr < m_tile_rem);

  const uint wr = tid >> 1u;           // 0..63
  const uint wseg = (tid & 1u) << 5u;  // 0 or 32 (2 uint4s/thread)
  const bool w_ok = (n_tile + wr < a.rows);
  const bool sg_active = (wm < m_tile_rem);

  device const char* x_row = x_ok ? (a.x_q8 + ulong(m_tile + xr) * ulong(a.K_pad)) : nullptr;
  device const char* w_row = w_ok ? (a.w_i8 + ulong(n_tile + wr) * ulong(a.K_pad)) : nullptr;
  device const float2* ds_row = x_ok ? (a.x_ds + ulong(m_tile + xr) * ulong(n_ksup)) : nullptr;

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  for (uint step = 0u; step < n_steps; ++step) {
    const ulong k_base = ulong(step) << 6u;
    const float xsc = x_ok ? ds_row[step >> 1u].x : 0.0f;

    threadgroup half4* dx = (threadgroup half4*)(sX + xr * 64u + xseg);
    if (x_ok) {
      const uint4 p = *((device const uint4*)(x_row + k_base + ulong(xseg)));
      dx[0] = dory2_unpack_i8x4_scaled_h4(p.x, xsc);
      dx[1] = dory2_unpack_i8x4_scaled_h4(p.y, xsc);
      dx[2] = dory2_unpack_i8x4_scaled_h4(p.z, xsc);
      dx[3] = dory2_unpack_i8x4_scaled_h4(p.w, xsc);
    } else {
      dx[0] = half4(0.0h); dx[1] = half4(0.0h);
      dx[2] = half4(0.0h); dx[3] = half4(0.0h);
    }

    threadgroup half4* dw = (threadgroup half4*)(sW + wr * 64u + wseg);
    if (w_ok) {
      device const uint4* wp = (device const uint4*)(w_row + k_base + ulong(wseg));
      const uint4 w0 = wp[0];
      const uint4 w1 = wp[1];
      dw[0] = dory2_unpack_i8x4_h4(w0.x);
      dw[1] = dory2_unpack_i8x4_h4(w0.y);
      dw[2] = dory2_unpack_i8x4_h4(w0.z);
      dw[3] = dory2_unpack_i8x4_h4(w0.w);
      dw[4] = dory2_unpack_i8x4_h4(w1.x);
      dw[5] = dory2_unpack_i8x4_h4(w1.y);
      dw[6] = dory2_unpack_i8x4_h4(w1.z);
      dw[7] = dory2_unpack_i8x4_h4(w1.w);
    } else {
      for (uint q = 0u; q < 8u; ++q) dw[q] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
#pragma unroll
      for (uint sub = 0u; sub < 64u; sub += 8u) {
        simdgroup_half8x8 fa0, fa1;
        simdgroup_load(fa0, sX + (wm + 0u) * 64u + sub, 64, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + (wm + 8u) * 64u + sub, 64, ulong2(0, 0), false);
#pragma unroll
        for (uint in = 0u; in < 4u; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, sW + (wn + in * 8u) * 64u + sub, 64, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
          simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      simdgroup_store(acc[im][in], sC + (wm + im * 8u) * 64u + (wn + in * 8u), 64, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint stride = (a.out_stride > 0u) ? a.out_stride : a.rows;
  const uint out_elems = m_tile_rem * 64u;
  for (uint idx = tid; idx < out_elems; idx += 128u) {
    const uint mr = idx >> 6u;
    const uint nr_o = idx & 63u;
    const uint gm = m_tile + mr;
    const uint gn = n_tile + nr_o;
    if (gn < a.rows) {
      const float sc = a.s_eff[gn];
      const float bi = (a.bias != nullptr) ? a.bias[gn] : 0.0f;
      const float v = fma(sc, sC[idx], bi);
      const ulong oi = ulong(gm) * ulong(stride) + ulong(a.col_offset + gn);
      a.y[oi] = (a.add_mode != 0u) ? (a.y[oi] + v) : v;
    }
  }
}

// Zero-spill EXACT-INT8 Generic FTQ2 (code_id 0..5) M>=2 simdgroup_half8x8 -> float8x8 AMX GEMM!
// Keeps x_q8 and w_q as exact int8 integers in half (bit-exact int8xint8 dot -> <1e-6 FP32 parity!)
// Tile: BM=64, BN=64, BK_sub=64; Block: 256 (8 SGs arranged 4M x 2N -> 8 accs/SG, ZERO SPILL!).
// Grid: (ceil(rows / 64), ceil(batch / 64), 1), Block: (256, 1, 1).
kernel void k_dory2_gemm_fitq2_gen(
    constant Dory2GemvFitq2GenArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const uint m_tile = tgid.y * 64u;
  const uint tiles_r = a.rows >> 4u;
  const uint tr_base = tgid.x * 4u;
  if (m_tile >= a.batch || tr_base >= tiles_r) return;

  threadgroup uint   s_tg[4352];
  threadgroup float2 sXds[64];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);      // [64][68] (8,704 B)
  threadgroup half*  sW = (threadgroup half*)(s_tg + 2176);   // [64][68] (8,704 B)
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);     // [64][64] (16,384 B <= 17,408 B)

  const uint wm = (sg >> 1u) * 16u;
  const uint wn = (sg & 1u) * 32u;
  const uint m_tile_rem = min(64u, a.batch - m_tile);
  const uint n_ksup = a.K_pad >> 7u;
  const uint tw_u32 = dory2_fitq2_tile_words(a.code_id);
  const ulong row_stride = ulong(a.K_pad >> 4u) * ulong(tw_u32);
  const float k_bias = (a.code_id == 3u || a.code_id == 4u || a.code_id == 5u)
                           ? 0.0f
                           : (128.0f - a.centre_f32);

  const uint xr = tid >> 2u;
  const uint xseg = (tid & 3u) << 4u;
  const bool x_ok = (xr < m_tile_rem);

  const uint wt = tid >> 6u;
  const uint kt = (tid >> 4u) & 3u;
  const uint rr = tid & 15u;
  const uint nr = (wt << 4u) + rr;
  const bool w_ok = (tr_base + wt < tiles_r);
  device const uint* w_rt = w_ok ? (a.tiles + ulong(tr_base + wt) * row_stride) : nullptr;
  const Dory2Fitq2WinParams wp = dory2_fitq2_make_win_params_cid(a.code_id, rr);
  const bool sg_active = (wm < m_tile_rem);

  float acc_out[16];
#pragma unroll
  for (uint i = 0u; i < 16u; ++i) acc_out[i] = 0.0f;

  for (uint ks = 0u; ks < n_ksup; ++ks) {
    if (tid < 64u) {
      sXds[tid] = (tid < m_tile_rem)
          ? a.x_ds[ulong(m_tile + tid) * ulong(n_ksup) + ulong(ks)]
          : float2(0.0f, 0.0f);
    }

    simdgroup_float8x8 isum[2][4];
#pragma unroll
    for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
      for (uint in = 0u; in < 4u; ++in) {
        isum[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
    }

    for (uint hk = 0u; hk < 2u; ++hk) {
      threadgroup half4* dx = (threadgroup half4*)(sX + xr * 68u + xseg);
      if (x_ok) {
        const uint4 p = *((device const uint4*)(
            a.x_q8 + ulong(m_tile + xr) * ulong(a.K_pad) +
            (ulong(ks) << 7u) + (ulong(hk) << 6u) + ulong(xseg)));
        dx[0] = dory2_unpack_i8x4_h4(p.x);
        dx[1] = dory2_unpack_i8x4_h4(p.y);
        dx[2] = dory2_unpack_i8x4_h4(p.z);
        dx[3] = dory2_unpack_i8x4_h4(p.w);
      } else {
        dx[0] = half4(0.0h); dx[1] = half4(0.0h);
        dx[2] = half4(0.0h); dx[3] = half4(0.0h);
      }

      threadgroup half4* dw = (threadgroup half4*)(sW + nr * 68u + (kt << 4u));
      if (w_ok) {
        device const uint* tw = w_rt + ulong((ks << 3u) + (hk << 2u) + kt) * ulong(tw_u32);
        const uint4 wq = dory2_fitq2_dec16_gen_dev(tw, a.code_id, wp, rr);
        dw[0] = dory2_unpack_i8x4_h4(wq.x);
        dw[1] = dory2_unpack_i8x4_h4(wq.y);
        dw[2] = dory2_unpack_i8x4_h4(wq.z);
        dw[3] = dory2_unpack_i8x4_h4(wq.w);
      } else {
        dw[0] = half4(0.0h); dw[1] = half4(0.0h);
        dw[2] = half4(0.0h); dw[3] = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
#pragma unroll
        for (uint sub = 0u; sub < 64u; sub += 8u) {
          simdgroup_half8x8 fa0, fa1;
          simdgroup_load(fa0, sX + (wm + 0u) * 68u + sub, 68, ulong2(0, 0), false);
          simdgroup_load(fa1, sX + (wm + 8u) * 68u + sub, 68, ulong2(0, 0), false);
#pragma unroll
          for (uint in = 0u; in < 4u; ++in) {
            simdgroup_half8x8 fb;
            simdgroup_load(fb, sW + (wn + in * 8u) * 68u + sub, 68, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(isum[0][in], fa0, fb, isum[0][in]);
            simdgroup_multiply_accumulate(isum[1][in], fa1, fb, isum[1][in]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
      for (uint in = 0u; in < 4u; ++in) {
        simdgroup_store(isum[im][in], sC + (wm + im * 8u) * 64u + (wn + in * 8u), 64, ulong2(0, 0), false);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
      const uint idx = i * 256u + tid;
      const uint mr = idx >> 6u;
      acc_out[i] = fma(sXds[mr].x, sC[idx], acc_out[i]);
      if (k_bias != 0.0f) acc_out[i] = fma(k_bias, sXds[mr].y, acc_out[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint stride = (a.out_stride > 0u) ? a.out_stride : a.rows;
#pragma unroll
  for (uint i = 0u; i < 16u; ++i) {
    const uint idx = i * 256u + tid;
    const uint mr = idx >> 6u;
    const uint nr_o = idx & 63u;
    const uint gm = m_tile + mr;
    const uint gn = (tr_base << 4u) + nr_o;
    if (gm < a.batch && gn < a.rows) {
      const float sc = a.s_eff[gn];
      const float bi = (a.bias != nullptr) ? a.bias[gn] : 0.0f;
      const float v = fma(sc, acc_out[i], bi);
      const ulong oi = ulong(gm) * ulong(stride) + ulong(a.col_offset + gn);
      a.y[oi] = (a.add_mode != 0u) ? (a.y[oi] + v) : v;
    }
  }
}

// ===========================================================================
// 4. LM Head Exact Slice & Option Gather (BOTH BF16 and Q8_0 SOA)
// ===========================================================================

struct Dory2LmHeadExactSliceBf16Args {
  device const ushort* slice_w_bf16;
  device const int*    slice_token_ids;
  device const float*  x;
  device float*        logits;
  uint                 n_slice;
  uint                 cols;
  uint                 vocab;
  uint                 batch;
};

// Grid: (ceil(n_slice / 4), batch, 1), Block: (128, 1, 1).
kernel void k_dory2_lm_head_exact_slice_bf16(
    constant Dory2LmHeadExactSliceBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint s_idx = tgid.x * 4u + sg;
  const uint m = tgid.y;
  if (s_idx >= a.n_slice || m >= a.batch) return;

  device const uint4* wv = (device const uint4*)(a.slice_w_bf16 + ulong(s_idx) * ulong(a.cols));
  device const float4* xv = (device const float4*)(a.x + ulong(m) * ulong(a.cols));
  const uint n_vec = a.cols >> 3u;
  float acc = 0.0f;
  for (uint v = lane; v < n_vec; v += 32u) {
    const uint4 p = wv[v];
    const float4 x0 = xv[v * 2u];
    const float4 x1 = xv[v * 2u + 1u];
    acc = fma(dory2_bf16_to_f32(ushort(p.x & 0xFFFFu)), x0.x, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.x >> 16u)), x0.y, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.y & 0xFFFFu)), x0.z, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.y >> 16u)), x0.w, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.z & 0xFFFFu)), x1.x, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.z >> 16u)), x1.y, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.w & 0xFFFFu)), x1.z, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.w >> 16u)), x1.w, acc);
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    const int tok = a.slice_token_ids[s_idx];
    if (tok >= 0 && uint(tok) < a.vocab) {
      a.logits[ulong(m) * ulong(a.vocab) + ulong(uint(tok))] = acc;
    }
  }
}

struct Dory2LmHeadGatherBf16Args {
  device const ushort* lm_head_bf16;
  device const int*    option_token_ids;
  device const float*  x;
  device float*        out_logits;
  uint                 n_opts;
  uint                 cols;
  uint                 vocab;
};

// Grid: (ceil(n_opts / 4), 1, 1), Block: (128, 1, 1).
kernel void k_dory2_lm_head_gather_bf16(
    constant Dory2LmHeadGatherBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint o_idx = tgid.x * 4u + sg;
  if (o_idx >= a.n_opts) return;

  const int tok = a.option_token_ids[o_idx];
  if (tok < 0 || uint(tok) >= a.vocab) {
    if (lane == 0u) a.out_logits[o_idx] = -1e30f;
    return;
  }

  device const uint4* wv = (device const uint4*)(a.lm_head_bf16 + ulong(uint(tok)) * ulong(a.cols));
  device const float4* xv = (device const float4*)a.x;
  const uint n_vec = a.cols >> 3u;
  float acc = 0.0f;
  for (uint v = lane; v < n_vec; v += 32u) {
    const uint4 p = wv[v];
    const float4 x0 = xv[v * 2u];
    const float4 x1 = xv[v * 2u + 1u];
    acc = fma(dory2_bf16_to_f32(ushort(p.x & 0xFFFFu)), x0.x, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.x >> 16u)), x0.y, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.y & 0xFFFFu)), x0.z, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.y >> 16u)), x0.w, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.z & 0xFFFFu)), x1.x, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.z >> 16u)), x1.y, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.w & 0xFFFFu)), x1.z, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.w >> 16u)), x1.w, acc);
  }
  acc = simd_sum(acc);
  if (lane == 0u) a.out_logits[o_idx] = acc;
}

struct Dory2LmHeadGatherBf16PackedArgs {
  device const ushort* lm_head_bf16;
  device const int*    opt_tok_ids;
  device const int*    opt_row_ids;
  device const float*  x;
  device float*        out_logits;
  uint                 n_opts;
  uint                 cols;
  uint                 vocab;
};

// Grid: (ceil(n_opts / 4), 1, 1), Block: (128, 1, 1).
kernel void k_dory2_lm_head_gather_bf16_packed(
    constant Dory2LmHeadGatherBf16PackedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint o_idx = tgid.x * 4u + sg;
  if (o_idx >= a.n_opts) return;

  const int tok = a.opt_tok_ids[o_idx];
  if (tok < 0 || uint(tok) >= a.vocab) {
    if (lane == 0u) a.out_logits[o_idx] = -1e30f;
    return;
  }
  const uint row = (a.opt_row_ids != nullptr) ? uint(a.opt_row_ids[o_idx]) : 0u;
  device const uint4* wv = (device const uint4*)(a.lm_head_bf16 + ulong(uint(tok)) * ulong(a.cols));
  device const float4* xv = (device const float4*)(a.x + ulong(row) * ulong(a.cols));
  const uint n_vec = a.cols >> 3u;
  float acc = 0.0f;
  for (uint v = lane; v < n_vec; v += 32u) {
    const uint4 p = wv[v];
    const float4 x0 = xv[v * 2u];
    const float4 x1 = xv[v * 2u + 1u];
    acc = fma(dory2_bf16_to_f32(ushort(p.x & 0xFFFFu)), x0.x, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.x >> 16u)), x0.y, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.y & 0xFFFFu)), x0.z, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.y >> 16u)), x0.w, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.z & 0xFFFFu)), x1.x, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.z >> 16u)), x1.y, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.w & 0xFFFFu)), x1.z, acc);
    acc = fma(dory2_bf16_to_f32(ushort(p.w >> 16u)), x1.w, acc);
  }
  acc = simd_sum(acc);
  if (lane == 0u) a.out_logits[o_idx] = acc;
}

struct Dory2LmHeadExactSliceQ8Args {
  device const uchar*  slice_w_qs;
  device const ushort* slice_w_d;
  device const int*    slice_token_ids;
  device const char*   x_qs;
  device const float*  x_d;
  device float*        logits;
  uint                 n_slice;
  uint                 cols;
  uint                 vocab;
  uint                 batch;
};

// Grid: (ceil(n_slice / 4), batch, 1), Block: (128, 1, 1).
kernel void k_dory2_lm_head_exact_slice_q8_0(
    constant Dory2LmHeadExactSliceQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint s_idx = tgid.x * 4u + sg;
  const uint m = tgid.y;
  if (s_idx >= a.n_slice || m >= a.batch) return;

  const uint n16 = a.cols >> 4u;
  const uint nblk = a.cols >> 5u;
  device const uint4* wv = (device const uint4*)(a.slice_w_qs + ulong(s_idx) * ulong(a.cols));
  device const ushort* wd = a.slice_w_d + ulong(s_idx) * ulong(nblk);
  device const uint4* x4 = (device const uint4*)(a.x_qs + ulong(m) * ulong(a.cols));
  device const float* xd = a.x_d + ulong(m) * ulong(nblk);

  float acc = 0.0f;
  for (uint i = lane; i < n16; i += 32u) {
    const uint b = i >> 1u;
    const int dp = dory2_sdot16(wv[i], x4[i]);
    acc = fma(dory2_f16_to_f32(wd[b]) * xd[b], float(dp), acc);
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    const int tok = a.slice_token_ids[s_idx];
    if (tok >= 0 && uint(tok) < a.vocab) {
      a.logits[ulong(m) * ulong(a.vocab) + ulong(uint(tok))] = acc;
    }
  }
}

struct Dory2LmHeadGatherQ8Args {
  device const uchar*  lm_head_qs;
  device const ushort* lm_head_d;
  device const int*    option_token_ids;
  device const char*   x_qs;
  device const float*  x_d;
  device float*        out_logits;
  uint                 n_opts;
  uint                 cols;
  uint                 vocab;
};

// Grid: (ceil(n_opts / 4), 1, 1), Block: (128, 1, 1).
kernel void k_dory2_lm_head_gather_q8_0(
    constant Dory2LmHeadGatherQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint o_idx = tgid.x * 4u + sg;
  if (o_idx >= a.n_opts) return;

  const int tok = a.option_token_ids[o_idx];
  if (tok < 0 || uint(tok) >= a.vocab) {
    if (lane == 0u) a.out_logits[o_idx] = -1e30f;
    return;
  }

  const uint n16 = a.cols >> 4u;
  const uint nblk = a.cols >> 5u;
  device const uint4* wv = (device const uint4*)(a.lm_head_qs + ulong(uint(tok)) * ulong(a.cols));
  device const ushort* wd = a.lm_head_d + ulong(uint(tok)) * ulong(nblk);
  device const uint4* x4 = (device const uint4*)a.x_qs;

  float acc = 0.0f;
  for (uint i = lane; i < n16; i += 32u) {
    const uint b = i >> 1u;
    const int dp = dory2_sdot16(wv[i], x4[i]);
    acc = fma(dory2_f16_to_f32(wd[b]) * a.x_d[b], float(dp), acc);
  }
  acc = simd_sum(acc);
  if (lane == 0u) a.out_logits[o_idx] = acc;
}

struct Dory2LmHeadGatherQ8PackedArgs {
  device const uchar*  lm_head_qs;
  device const ushort* lm_head_d;
  device const int*    opt_tok_ids;
  device const int*    opt_row_ids;
  device const char*   x_qs;
  device const float*  x_d;
  device float*        out_logits;
  uint                 n_opts;
  uint                 cols;
  uint                 vocab;
};

// Grid: (ceil(n_opts / 4), 1, 1), Block: (128, 1, 1).
kernel void k_dory2_lm_head_gather_q8_0_packed(
    constant Dory2LmHeadGatherQ8PackedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint o_idx = tgid.x * 4u + sg;
  if (o_idx >= a.n_opts) return;

  const int tok = a.opt_tok_ids[o_idx];
  if (tok < 0 || uint(tok) >= a.vocab) {
    if (lane == 0u) a.out_logits[o_idx] = -1e30f;
    return;
  }
  const uint row = (a.opt_row_ids != nullptr) ? uint(a.opt_row_ids[o_idx]) : 0u;
  const uint n16 = a.cols >> 4u;
  const uint nblk = a.cols >> 5u;
  device const uint4* wv = (device const uint4*)(a.lm_head_qs + ulong(uint(tok)) * ulong(a.cols));
  device const ushort* wd = a.lm_head_d + ulong(uint(tok)) * ulong(nblk);
  device const uint4* x4 = (device const uint4*)(a.x_qs + ulong(row) * ulong(a.cols));
  device const float* xd = a.x_d + ulong(row) * ulong(nblk);

  float acc = 0.0f;
  for (uint i = lane; i < n16; i += 32u) {
    const uint b = i >> 1u;
    const int dp = dory2_sdot16(wv[i], x4[i]);
    acc = fma(dory2_f16_to_f32(wd[b]) * xd[b], float(dp), acc);
  }
  acc = simd_sum(acc);
  if (lane == 0u) a.out_logits[o_idx] = acc;
}

// ===========================================================================
// 5. Structural, Loop Conditioning & Activation Kernels
// ===========================================================================

struct Dory2RmsNormArgs {
  device const float* x;
  device const float* w;
  device float*       y;
  uint                M;
  uint                D;
  float               eps;
};

// Grid: (M, 1, 1), Block: (256, 1, 1).
kernel void k_dory2_rmsnorm(
    constant Dory2RmsNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint m = tgid.x;
  if (m >= a.M) return;
  threadgroup float s8[8];
  device const float* xm = a.x + ulong(m) * ulong(a.D);
  device float* ym = a.y + ulong(m) * ulong(a.D);

  float sq = 0.0f;
  for (uint j = tid; j < a.D; j += 256u) {
    const float v = xm[j];
    sq = fma(v, v, sq);
  }
  const float total_sq = dory2_tg256_sum(sq, s8, tid);
  const float inv = rsqrt(total_sq / float(a.D) + a.eps);
  for (uint j = tid; j < a.D; j += 256u) {
    ym[j] = xm[j] * inv * a.w[j];
  }
}

struct Dory2AffineModArgs {
  device const float* normed;
  device const float* gamma;
  device const float* beta;
  device float*       out;
  uint                M;
  uint                D;
};

// Grid: (ceil(M * D / 256), 1, 1), Block: (256, 1, 1).
kernel void k_dory2_affine_mod(
    constant Dory2AffineModArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint idx = tgid.x * 256u + tid;
  const uint total = a.M * a.D;
  if (idx >= total) return;
  const uint j = idx % a.D;
  a.out[idx] = fma(1.0f + a.gamma[j], a.normed[idx], a.beta[j]);
}

struct Dory2AdapterScaleArgs {
  device float*       x;
  device const float* adapter_gate;
  uint                M;
  uint                rank;
};

// Grid: (ceil(M * rank / 256), 1, 1), Block: (256, 1, 1).
kernel void k_dory2_adapter_scale(
    constant Dory2AdapterScaleArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint idx = tgid.x * 256u + tid;
  const uint total = a.M * a.rank;
  if (idx >= total) return;
  a.x[idx] *= a.adapter_gate[idx % a.rank];
}

struct Dory2GatedResidualArgs {
  device const float* x;
  device const float* y;
  device const float* gate;
  device float*       out;
  uint                M;
  uint                D;
};

// Grid: (ceil(M * D / 256), 1, 1), Block: (256, 1, 1).
kernel void k_dory2_gated_residual(
    constant Dory2GatedResidualArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint idx = tgid.x * 256u + tid;
  const uint total = a.M * a.D;
  if (idx >= total) return;
  const uint j = idx % a.D;
  a.out[idx] = fma(1.0f + a.gate[j], a.y[idx], a.x[idx]);
}

struct Dory2AddArgs {
  device const float* a_in;
  device const float* b_in;
  device float*       out;
  uint                n;
};

// Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1).
kernel void k_dory2_add(
    constant Dory2AddArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint i = tgid.x * 256u + tid;
  if (i < a.n) a.out[i] = a.a_in[i] + a.b_in[i];
}

struct Dory2Relu2Args {
  device float* x;
  uint          n;
};

// Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1).
kernel void k_dory2_relu2(
    constant Dory2Relu2Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint i = tgid.x * 256u + tid;
  if (i < a.n) {
    const float r = max(0.0f, a.x[i]);
    a.x[i] = r * r;
  }
}

struct Dory2RmsNormAffineModArgs {
  device const float* x;
  device const float* w;
  device const float* gamma;
  device const float* beta;
  device float*       out;
  uint                M;
  uint                D;
  float               eps;
};

// Grid: (M, 1, 1), Block: (256, 1, 1).
kernel void k_dory2_rmsnorm_affine_mod(
    constant Dory2RmsNormAffineModArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint m = tgid.x;
  if (m >= a.M) return;
  threadgroup float s8[8];
  device const float* xm = a.x + ulong(m) * ulong(a.D);
  device float* om = a.out + ulong(m) * ulong(a.D);

  float sq = 0.0f;
  for (uint j = tid; j < a.D; j += 256u) {
    const float v = xm[j];
    sq = fma(v, v, sq);
  }
  const float total_sq = dory2_tg256_sum(sq, s8, tid);
  const float inv = rsqrt(total_sq / float(a.D) + a.eps);
  for (uint j = tid; j < a.D; j += 256u) {
    const float nrm = xm[j] * inv * a.w[j];
    om[j] = fma(1.0f + a.gamma[j], nrm, a.beta[j]);
  }
}

struct Dory2AddRmsNormArgs {
  device float*       x;
  device const float* y;
  device const float* next_w;
  device float*       out_normed;
  uint                M;
  uint                D;
  float               eps;
};

// Grid: (M, 1, 1), Block: (256, 1, 1). Exact-order reduction for 0-ULP parity with fb42961.
kernel void k_dory2_add_rmsnorm(
    constant Dory2AddRmsNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint m = tgid.x;
  if (m >= a.M) return;
  threadgroup float s8[8];
  device float* xm = a.x + ulong(m) * ulong(a.D);
  device const float* ym = a.y + ulong(m) * ulong(a.D);
  device float* om = a.out_normed + ulong(m) * ulong(a.D);

  float sq = 0.0f;
  for (uint j = tid; j < a.D; j += 256u) {
    const float v = xm[j] + ym[j];
    xm[j] = v;
    sq = fma(v, v, sq);
  }
  const float total_sq = dory2_tg256_sum(sq, s8, tid);
  const float inv = rsqrt(total_sq / float(a.D) + a.eps);
  for (uint j = tid; j < a.D; j += 256u) {
    om[j] = xm[j] * inv * a.next_w[j];
  }
}

struct Dory2GatedResidualRmsNormAffineArgs {
  device float*       x;
  device const float* y;
  device const float* gate;
  device const float* next_w;
  device const float* next_gamma;
  device const float* next_beta;
  device float*       out_x_hat;
  uint                M;
  uint                D;
  float               eps;
};

// Grid: (M, 1, 1), Block: (256, 1, 1). Exact-order reduction for 0-ULP parity with fb42961.
kernel void k_dory2_gated_residual_rmsnorm_affine(
    constant Dory2GatedResidualRmsNormAffineArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint m = tgid.x;
  if (m >= a.M) return;
  threadgroup float s8[8];
  device float* xm = a.x + ulong(m) * ulong(a.D);
  device const float* ym = a.y + ulong(m) * ulong(a.D);
  device float* om = a.out_x_hat + ulong(m) * ulong(a.D);

  float sq = 0.0f;
  for (uint j = tid; j < a.D; j += 256u) {
    const float v = fma(1.0f + a.gate[j], ym[j], xm[j]);
    xm[j] = v;
    sq = fma(v, v, sq);
  }
  const float total_sq = dory2_tg256_sum(sq, s8, tid);
  const float inv = rsqrt(total_sq / float(a.D) + a.eps);
  for (uint j = tid; j < a.D; j += 256u) {
    const float nrm = xm[j] * inv * a.next_w[j];
    om[j] = fma(1.0f + a.next_gamma[j], nrm, a.next_beta[j]);
  }
}

struct Dory2AdapterScaleUpBf16Args {
  device const ushort* w_up_bf16;
  device const float*  adapter_in;
  device const float*  adapter_gate;
  device float*        x_hat_io;
  uint                 rows;
  uint                 rank;
  uint                 batch;
};

// 2 rows/sg = 8 rows/TG. Grid: (ceil(rows / 8), batch, 1), Block: (128, 1, 1).
kernel void k_dory2_adapter_scale_up_bf16(
    constant Dory2AdapterScaleUpBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint row0 = tgid.x * 8u + (sg << 1u);
  const uint m = tgid.y;
  if (row0 >= a.rows || m >= a.batch) return;
  const bool has1 = (row0 + 1u < a.rows);

  device const uint4* wv0 = (device const uint4*)(a.w_up_bf16 + ulong(row0) * ulong(a.rank));
  device const uint4* wv1 = has1 ? (device const uint4*)(a.w_up_bf16 + ulong(row0 + 1u) * ulong(a.rank)) : wv0;
  device const float4* av = (device const float4*)(a.adapter_in + ulong(m) * ulong(a.rank));
  device const float4* gv = (device const float4*)a.adapter_gate;
  const uint n_vec = a.rank >> 3u;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint v = lane; v < n_vec; v += 32u) {
    const float4 x0 = av[v * 2u] * gv[v * 2u];
    const float4 x1 = av[v * 2u + 1u] * gv[v * 2u + 1u];
    const uint4 p0 = wv0[v];
    acc0 = fma(dory2_bf16_to_f32(ushort(p0.x & 0xFFFFu)), x0.x, acc0);
    acc0 = fma(dory2_bf16_to_f32(ushort(p0.x >> 16u)), x0.y, acc0);
    acc0 = fma(dory2_bf16_to_f32(ushort(p0.y & 0xFFFFu)), x0.z, acc0);
    acc0 = fma(dory2_bf16_to_f32(ushort(p0.y >> 16u)), x0.w, acc0);
    acc0 = fma(dory2_bf16_to_f32(ushort(p0.z & 0xFFFFu)), x1.x, acc0);
    acc0 = fma(dory2_bf16_to_f32(ushort(p0.z >> 16u)), x1.y, acc0);
    acc0 = fma(dory2_bf16_to_f32(ushort(p0.w & 0xFFFFu)), x1.z, acc0);
    acc0 = fma(dory2_bf16_to_f32(ushort(p0.w >> 16u)), x1.w, acc0);
    if (has1) {
      const uint4 p1 = wv1[v];
      acc1 = fma(dory2_bf16_to_f32(ushort(p1.x & 0xFFFFu)), x0.x, acc1);
      acc1 = fma(dory2_bf16_to_f32(ushort(p1.x >> 16u)), x0.y, acc1);
      acc1 = fma(dory2_bf16_to_f32(ushort(p1.y & 0xFFFFu)), x0.z, acc1);
      acc1 = fma(dory2_bf16_to_f32(ushort(p1.y >> 16u)), x0.w, acc1);
      acc1 = fma(dory2_bf16_to_f32(ushort(p1.z & 0xFFFFu)), x1.x, acc1);
      acc1 = fma(dory2_bf16_to_f32(ushort(p1.z >> 16u)), x1.y, acc1);
      acc1 = fma(dory2_bf16_to_f32(ushort(p1.w & 0xFFFFu)), x1.z, acc1);
      acc1 = fma(dory2_bf16_to_f32(ushort(p1.w >> 16u)), x1.w, acc1);
    }
  }
  acc0 = simd_sum(acc0);
  if (has1) acc1 = simd_sum(acc1);
  if (lane == 0u) {
    device float* dst0 = a.x_hat_io + ulong(m) * ulong(a.rows) + ulong(row0);
    dst0[0] += acc0;
    if (has1) dst0[1] += acc1;
  }
}

// ===========================================================================
// 6. Exact Dory 2.0 GDP (Gated DeltaProduct) Kernels (FP32 State)
// ===========================================================================

struct Dory2GdpConv1dArgs {
  device const float* raw;
  device const float* conv_w;
  device float*       conv_state;
  device float*       conv_out;
  uint                T;
  uint                channels;
};

// Grid: (ceil(channels / 256), 1, 1), Block: (256, 1, 1).
kernel void k_dory2_gdp_conv1d_silu(
    constant Dory2GdpConv1dArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint ch = tgid.x * 256u + tid;
  if (ch >= a.channels) return;

  device const float* w = a.conv_w + ulong(ch) * 4ul;
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  float s0 = a.conv_state[0ul * ulong(a.channels) + ulong(ch)];
  float s1 = a.conv_state[1ul * ulong(a.channels) + ulong(ch)];
  float s2 = a.conv_state[2ul * ulong(a.channels) + ulong(ch)];

  for (uint t = 0u; t < a.T; ++t) {
    const float cur = a.raw[ulong(t) * ulong(a.channels) + ulong(ch)];
    const float acc = fma(cur, w3, fma(s2, w2, fma(s1, w1, s0 * w0)));
    a.conv_out[ulong(t) * ulong(a.channels) + ulong(ch)] = dory2_silu(acc);
    s0 = s1;
    s1 = s2;
    s2 = cur;
  }

  a.conv_state[0ul * ulong(a.channels) + ulong(ch)] = s0;
  a.conv_state[1ul * ulong(a.channels) + ulong(ch)] = s1;
  a.conv_state[2ul * ulong(a.channels) + ulong(ch)] = s2;
}

struct Dory2GdpQkNormArgs {
  device const float* conv_out;
  device float*       q_norm;
  device float*       k_norm;
  uint                T;
  uint                channels;
  uint                k_offset;
  uint                q_offset;
};

// Grid: (32, T, 1), Block: (64, 1, 1).
kernel void k_dory2_gdp_qk_norm(
    constant Dory2GdpQkNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint head = tgid.x;
  const uint t = tgid.y;
  if (t >= a.T) return;
  const uint d = tid;
  const uint sg = d >> 5u;
  const uint lane = d & 31u;

  threadgroup float s_sg[2];
  device const float* src_row = a.conv_out + ulong(t) * ulong(a.channels);
  const bool is_q = (head < 8u);
  const float x = is_q ? src_row[a.q_offset + head * 64u + d]
                       : src_row[a.k_offset + (head - 8u) * 64u + d];

  const float sq = simd_sum(x * x);
  if (lane == 0u) s_sg[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total_sq = s_sg[0] + s_sg[1];
  const float scale = is_q ? (rsqrt(total_sq + 1e-6f) * 0.125f) : rsqrt(total_sq + 1e-6f);
  const float y = x * scale;

  if (is_q) {
    a.q_norm[(ulong(t) * 8ul + ulong(head)) * 64ul + ulong(d)] = y;
  } else {
    a.k_norm[(ulong(t) * 24ul + ulong(head - 8u)) * 64ul + ulong(d)] = y;
  }
}

struct Dory2GdpScalarsArgs {
  device const float* a_raw;
  device const float* b_raw;
  device const float* a_log;
  device const float* dt_bias;
  device float*       decay_out;
  device float*       beta_out;
  uint                T;
};

// Grid: (ceil(T * 288 / 256), 1, 1), Block: (256, 1, 1).
kernel void k_dory2_gdp_scalars(
    constant Dory2GdpScalarsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint idx = tgid.x * 256u + tid;
  const uint total_beta = a.T * uint(kDory2GdpUpdates * kDory2GdpValueHeads);
  if (idx < total_beta) {
    a.beta_out[idx] = dory2_sigmoid(a.b_raw[idx]);
  }
  const uint total_decay = a.T * uint(kDory2GdpValueHeads);
  if (idx < total_decay) {
    const uint vh = idx % uint(kDory2GdpValueHeads);
    a.decay_out[idx] = exp(-exp(a.a_log[vh]) * dory2_softplus(a.a_raw[idx] + a.dt_bias[vh]));
  }
}

struct Dory2PackedSliceMeta {
  int  slot;
  uint tok_off;
  uint tok_len;
  uint start_pos;
};

struct Dory2GdpConv1dPackedArgs {
  device const float*                raw;
  device const float*                conv_w;
  device const ulong*                slot_gdp_conv_ptrs;
  device const Dory2PackedSliceMeta* slices;
  device float*                      conv_out;
  uint                               vgdp;
  uint                               n_slices;
  uint                               channels;
};

// Single-dispatch multi-slot causal conv1d + SiLU across all B packed slices!
// Grid: (ceil(channels / 256), n_slices, 1), Block: (256, 1, 1).
kernel void k_dory2_gdp_conv1d_silu_packed(
    constant Dory2GdpConv1dPackedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint ch = tgid.x * 256u + tid;
  const uint si = tgid.y;
  if (ch >= a.channels || si >= a.n_slices) return;

  const Dory2PackedSliceMeta sl = a.slices[si];
  device float* conv_state =
      reinterpret_cast<device float*>(a.slot_gdp_conv_ptrs[sl.slot]) +
      ulong(a.vgdp) * ulong(3u * a.channels);
  device const float* raw_s = a.raw + ulong(sl.tok_off) * ulong(a.channels);
  device float* out_s = a.conv_out + ulong(sl.tok_off) * ulong(a.channels);

  device const float* w = a.conv_w + ulong(ch) * 4ul;
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  float s0 = conv_state[0ul * ulong(a.channels) + ulong(ch)];
  float s1 = conv_state[1ul * ulong(a.channels) + ulong(ch)];
  float s2 = conv_state[2ul * ulong(a.channels) + ulong(ch)];

  for (uint t = 0u; t < sl.tok_len; ++t) {
    const float cur = raw_s[ulong(t) * ulong(a.channels) + ulong(ch)];
    const float acc = fma(cur, w3, fma(s2, w2, fma(s1, w1, s0 * w0)));
    out_s[ulong(t) * ulong(a.channels) + ulong(ch)] = dory2_silu(acc);
    s0 = s1;
    s1 = s2;
    s2 = cur;
  }

  conv_state[0ul * ulong(a.channels) + ulong(ch)] = s0;
  conv_state[1ul * ulong(a.channels) + ulong(ch)] = s1;
  conv_state[2ul * ulong(a.channels) + ulong(ch)] = s2;
}

struct Dory2GdpScanArgs {
  device const float* q_norm;
  device const float* k_norm;
  device const float* v_conv;
  device const float* decay;
  device const float* beta;
  device float*       state_s;
  device float*       readout_out;
  uint                T;
  uint                v_stride;
};

// Shared 128-thread (4 simdgroups splitting K=64 -> 4x16, float4 st[4] = ONLY 16 floats/thread!)
// 3-Householder GDP scan with 7 barriers/token (separate s_part + s_delta + s_ro -> zero races!).
inline void dory2_gdp_scan_128_core(
    device const float* q_norm,
    device const float* k_norm,
    device const float* v_conv,
    device const float* decay,
    device const float* beta,
    device float*       state_s,
    device float*       readout_out,
    uint                T,
    uint                v_stride,
    int                 vh,
    uint                tid,
    threadgroup float   s_part[4][32],
    threadgroup float   s_delta[32],
    threadgroup float   s_ro[4][32]) {
  const int kh = vh / kDory2GdpGroupSize;
  const uint qk = tid >> 5u;      // 0..3 quarter of K=64 (16 K rows each)
  const uint col = tid & 31u;     // 0..31 value dim
  const uint k_off_v4 = qk << 2u;
  const uint k_off_row = qk << 4u;

  device float* sh = state_s + ulong(vh) * ulong(kDory2GdpKeyDim * kDory2GdpValueDim);
  float4 st[4];
#pragma unroll
  for (uint m = 0u; m < 4u; ++m) {
    const uint kd0 = k_off_row + (m << 2u);
    st[m] = float4(
        sh[(kd0 + 0u) * uint(kDory2GdpValueDim) + col],
        sh[(kd0 + 1u) * uint(kDory2GdpValueDim) + col],
        sh[(kd0 + 2u) * uint(kDory2GdpValueDim) + col],
        sh[(kd0 + 3u) * uint(kDory2GdpValueDim) + col]);
  }

  for (uint t = 0u; t < T; ++t) {
    const float dec = decay[ulong(t) * ulong(kDory2GdpValueHeads) + ulong(vh)];
#pragma unroll
    for (uint m = 0u; m < 4u; ++m) st[m] *= dec;

    device const float* v_row = v_conv + ulong(t) * ulong(v_stride);
#pragma unroll
    for (int u = 0; u < kDory2GdpUpdates; ++u) {
      const ulong sub = ulong(t) * ulong(kDory2GdpUpdates) + ulong(u);
      device const float4* k4 = (device const float4*)(
          k_norm + (sub * ulong(kDory2GdpKeyHeads) + ulong(kh)) * ulong(kDory2GdpKeyDim)) + k_off_v4;
      const float4 kv0 = k4[0], kv1 = k4[1], kv2 = k4[2], kv3 = k4[3];
      const float sk_q =
          fma(st[0].x, kv0.x, fma(st[0].y, kv0.y, fma(st[0].z, kv0.z, st[0].w * kv0.w))) +
          fma(st[1].x, kv1.x, fma(st[1].y, kv1.y, fma(st[1].z, kv1.z, st[1].w * kv1.w))) +
          fma(st[2].x, kv2.x, fma(st[2].y, kv2.y, fma(st[2].z, kv2.z, st[2].w * kv2.w))) +
          fma(st[3].x, kv3.x, fma(st[3].y, kv3.y, fma(st[3].z, kv3.z, st[3].w * kv3.w)));
      s_part[qk][col] = sk_q;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (qk == 0u) {
        const float sk = (s_part[0][col] + s_part[1][col]) + (s_part[2][col] + s_part[3][col]);
        const float target =
            v_row[(uint(u) * uint(kDory2GdpValueHeads) + uint(vh)) * uint(kDory2GdpValueDim) + col];
        const float b = beta[sub * ulong(kDory2GdpValueHeads) + ulong(vh)];
        s_delta[col] = b * (target - sk);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float delta = s_delta[col];
      st[0] = fma(float4(delta), kv0, st[0]);
      st[1] = fma(float4(delta), kv1, st[1]);
      st[2] = fma(float4(delta), kv2, st[2]);
      st[3] = fma(float4(delta), kv3, st[3]);
    }

    device const float4* q4 = (device const float4*)(
        q_norm + (ulong(t) * ulong(kDory2GdpKeyHeads) + ulong(kh)) * ulong(kDory2GdpKeyDim)) + k_off_v4;
    const float4 qv0 = q4[0], qv1 = q4[1], qv2 = q4[2], qv3 = q4[3];
    const float ro_q =
        fma(st[0].x, qv0.x, fma(st[0].y, qv0.y, fma(st[0].z, qv0.z, st[0].w * qv0.w))) +
        fma(st[1].x, qv1.x, fma(st[1].y, qv1.y, fma(st[1].z, qv1.z, st[1].w * qv1.w))) +
        fma(st[2].x, qv2.x, fma(st[2].y, qv2.y, fma(st[2].z, qv2.z, st[2].w * qv2.w))) +
        fma(st[3].x, qv3.x, fma(st[3].y, qv3.y, fma(st[3].z, qv3.z, st[3].w * qv3.w)));
    s_ro[qk][col] = ro_q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qk == 0u) {
      readout_out[(ulong(t) * ulong(kDory2GdpValueHeads) + ulong(vh)) * ulong(kDory2GdpValueDim) + ulong(col)] =
          (s_ro[0][col] + s_ro[1][col]) + (s_ro[2][col] + s_ro[3][col]);
    }
  }

#pragma unroll
  for (uint m = 0u; m < 4u; ++m) {
    const uint kd0 = k_off_row + (m << 2u);
    sh[(kd0 + 0u) * uint(kDory2GdpValueDim) + col] = st[m].x;
    sh[(kd0 + 1u) * uint(kDory2GdpValueDim) + col] = st[m].y;
    sh[(kd0 + 2u) * uint(kDory2GdpValueDim) + col] = st[m].z;
    sh[(kd0 + 3u) * uint(kDory2GdpValueDim) + col] = st[m].w;
  }
}

// Low-register 128-thread 3-Householder recurrent GDP scan in FP32.
// Grid: (96, 1, 1), Block: (128, 1, 1).
kernel void k_dory2_gdp_scan(
    constant Dory2GdpScanArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int vh = int(tgid.x);
  if (vh >= kDory2GdpValueHeads) return;
  threadgroup float s_part[4][32];
  threadgroup float s_delta[32];
  threadgroup float s_ro[4][32];
  dory2_gdp_scan_128_core(
      a.q_norm, a.k_norm, a.v_conv, a.decay, a.beta, a.state_s, a.readout_out,
      a.T, a.v_stride, vh, tid, s_part, s_delta, s_ro);
}

struct Dory2GdpScanPackedArgs {
  device const float*                q_norm;
  device const float*                k_norm;
  device const float*                v_conv;
  device const float*                decay;
  device const float*                beta;
  device const ulong*                slot_gdp_s_ptrs;
  device const Dory2PackedSliceMeta* slices;
  device float*                      readout_out;
  uint                               vgdp;
  uint                               n_slices;
  uint                               v_stride;
};

// Single-dispatch multi-slot GDP scan across all B packed slices (96 * B parallel TGs!).
// Grid: (96, n_slices, 1), Block: (128, 1, 1).
kernel void k_dory2_gdp_scan_packed(
    constant Dory2GdpScanPackedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int vh = int(tgid.x);
  const uint si = tgid.y;
  if (vh >= kDory2GdpValueHeads || si >= a.n_slices) return;

  const Dory2PackedSliceMeta sl = a.slices[si];
  device float* state_s =
      reinterpret_cast<device float*>(a.slot_gdp_s_ptrs[sl.slot]) +
      ulong(a.vgdp) * ulong(96u * 64u * 32u);
  threadgroup float s_part[4][32];
  threadgroup float s_delta[32];
  threadgroup float s_ro[4][32];
  dory2_gdp_scan_128_core(
      a.q_norm + ulong(sl.tok_off) * 512ul,
      a.k_norm + ulong(sl.tok_off) * 1536ul,
      a.v_conv + ulong(sl.tok_off) * ulong(a.v_stride),
      a.decay + ulong(sl.tok_off) * 96ul,
      a.beta + ulong(sl.tok_off) * 288ul,
      state_s,
      a.readout_out + ulong(sl.tok_off) * 3072ul,
      sl.tok_len, a.v_stride, vh, tid, s_part, s_delta, s_ro);
}

struct Dory2GdpGatedRmsNormArgs {
  device const float* readout;
  device const float* z;
  device const float* norm_w;
  device float*       out;
  uint                T;
  float               eps;
};

// Grid: (8, T, 1), Block: (256, 1, 1).
kernel void k_dory2_gdp_gated_rmsnorm(
    constant Dory2GdpGatedRmsNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint kh = tgid.x;
  const uint t = tgid.y;
  if (kh >= uint(kDory2GdpKeyHeads) || t >= a.T) return;

  threadgroup float s8[8];
  const ulong base = ulong(t) * ulong(kDory2Hidden) + ulong(kh) * 384ul;
  device const float* nw = a.norm_w + ulong(kh) * 384ul;

  float sq = 0.0f;
  for (uint j = tid; j < 384u; j += 256u) {
    const float g = a.readout[base + ulong(j)] * dory2_silu(a.z[base + ulong(j)]);
    a.out[base + ulong(j)] = g;
    sq = fma(g, g, sq);
  }
  const float total_sq = dory2_tg256_sum(sq, s8, tid);
  const float inv = rsqrt(total_sq / 384.0f + a.eps);
  for (uint j = tid; j < 384u; j += 256u) {
    a.out[base + ulong(j)] *= inv * nw[j];
  }
}

struct Dory2GdpStepM1FusedArgs {
  device const float* conv_raw;
  device const float* conv_w;
  device const float* a_raw;
  device const float* b_raw;
  device const float* a_log;
  device const float* dt_bias;
  device const float* z;
  device const float* gdp_norm_w;
  device const ulong* slot_gdp_s_ptrs;
  device const ulong* slot_gdp_conv_ptrs;
  device const int*   batch_slots;
  device float*       out;
  uint                vgdp;
  uint                B;
  float               eps;
};

// Single-launch fused M=1 / B-slot GDP step:
//   conv1d_silu + qk_norm + scalars + 3-Householder gdp_scan + gdp_gated_rmsnorm!
// Grid: (8, B, 1), Block: (256, 1, 1).
kernel void k_dory2_gdp_step_m1_fused(
    constant Dory2GdpStepM1FusedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint kh = tgid.x;
  const uint b = tgid.y;
  if (kh >= 8u || b >= a.B) return;

  const int sl = a.batch_slots[b];
  device float* state_s =
      reinterpret_cast<device float*>(a.slot_gdp_s_ptrs[sl]) +
      ulong(a.vgdp) * ulong(96u * 64u * 32u);
  device float* conv_state =
      reinterpret_cast<device float*>(a.slot_gdp_conv_ptrs[sl]) +
      ulong(a.vgdp) * ulong(3u * 11264u);
  device const float* raw_b = a.conv_raw + ulong(b) * 11264ul;

  threadgroup float s_q[64];
  threadgroup float s_k[3][64];
  threadgroup float s_dec[12];
  threadgroup float s_beta[3][12];
  threadgroup float s_red[8][32];
  threadgroup float s_delta[32];
  threadgroup float s_g[384];
  threadgroup float s_sg[8];

  if (tid < 12u) {
    const uint vh = kh * 12u + tid;
    s_dec[tid] = exp(-exp(a.a_log[vh]) * dory2_softplus(a.a_raw[ulong(b) * 96ul + ulong(vh)] + a.dt_bias[vh]));
  }
  if (tid < 36u) {
    const uint u = tid / 12u;
    const uint g = tid % 12u;
    const uint vh = kh * 12u + g;
    s_beta[u][g] = dory2_sigmoid(a.b_raw[(ulong(b) * 3ul + ulong(u)) * 96ul + ulong(vh)]);
  }

  {
    const uint h = tid >> 6u;    // 0..3 (0=q, 1..3=k[0..2])
    const uint d = tid & 63u;    // 0..63
    const uint ch = (h == 0u) ? (10752u + kh * 64u + d)
                              : (9216u + ((h - 1u) * 8u + kh) * 64u + d);
    device const float* w = a.conv_w + ulong(ch) * 4ul;
    const float s0 = conv_state[0ul * 11264ul + ulong(ch)];
    const float s1 = conv_state[1ul * 11264ul + ulong(ch)];
    const float s2 = conv_state[2ul * 11264ul + ulong(ch)];
    const float cur = raw_b[ch];
    const float cv = dory2_silu(fma(cur, w[3], fma(s2, w[2], fma(s1, w[1], s0 * w[0]))));
    conv_state[0ul * 11264ul + ulong(ch)] = s1;
    conv_state[1ul * 11264ul + ulong(ch)] = s2;
    conv_state[2ul * 11264ul + ulong(ch)] = cur;

    const float sq = simd_sum(cv * cv);
    if ((tid & 31u) == 0u) s_sg[tid >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = s_sg[h * 2u] + s_sg[h * 2u + 1u];
    const float sc = (h == 0u) ? (rsqrt(tot + 1e-6f) * 0.125f) : rsqrt(tot + 1e-6f);
    const float nv = cv * sc;
    if (h == 0u) s_q[d] = nv;
    else s_k[h - 1u][d] = nv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col = tid & 31u;
  const uint grp = tid >> 5u;  // 0..7
  device const float* z_base = a.z + ulong(b) * 3072ul + ulong(kh) * 384ul;

  for (uint g = 0u; g < 12u; ++g) {
    const uint vh = kh * 12u + g;
    device float* sh = state_s + ulong(vh) * ulong(64u * 32u);
    const float dec = s_dec[g];

    float lane_s[8];
#pragma unroll
    for (uint n = 0u; n < 8u; ++n) {
      lane_s[n] = sh[(grp + 8u * n) * 32u + col] * dec;
    }

    for (uint u = 0u; u < 3u; ++u) {
      float inner = 0.0f;
#pragma unroll
      for (uint n = 0u; n < 8u; ++n) {
        inner = fma(lane_s[n], s_k[u][grp + 8u * n], inner);
      }
      s_red[grp][col] = inner;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (grp == 0u) {
        const float sk = s_red[0][col] + s_red[1][col] + s_red[2][col] + s_red[3][col]
                       + s_red[4][col] + s_red[5][col] + s_red[6][col] + s_red[7][col];
        const uint vch = (u * 96u + vh) * 32u + col;
        device const float* vw = a.conv_w + ulong(vch) * 4ul;
        const float vs0 = conv_state[0ul * 11264ul + ulong(vch)];
        const float vs1 = conv_state[1ul * 11264ul + ulong(vch)];
        const float vs2 = conv_state[2ul * 11264ul + ulong(vch)];
        const float vcur = raw_b[vch];
        const float vconv = dory2_silu(fma(vcur, vw[3], fma(vs2, vw[2], fma(vs1, vw[1], vs0 * vw[0]))));
        conv_state[0ul * 11264ul + ulong(vch)] = vs1;
        conv_state[1ul * 11264ul + ulong(vch)] = vs2;
        conv_state[2ul * 11264ul + ulong(vch)] = vcur;
        s_delta[col] = s_beta[u][g] * (vconv - sk);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float delta = s_delta[col];
#pragma unroll
      for (uint n = 0u; n < 8u; ++n) {
        lane_s[n] = fma(delta, s_k[u][grp + 8u * n], lane_s[n]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float ro = 0.0f;
#pragma unroll
    for (uint n = 0u; n < 8u; ++n) {
      sh[(grp + 8u * n) * 32u + col] = lane_s[n];
      ro = fma(lane_s[n], s_q[grp + 8u * n], ro);
    }
    s_red[grp][col] = ro;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (grp == 0u) {
      const float ro_tot = s_red[0][col] + s_red[1][col] + s_red[2][col] + s_red[3][col]
                         + s_red[4][col] + s_red[5][col] + s_red[6][col] + s_red[7][col];
      const uint j = g * 32u + col;
      s_g[j] = ro_tot * dory2_silu(z_base[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float sq = 0.0f;
  for (uint j = tid; j < 384u; j += 256u) {
    const float gv = s_g[j];
    sq = fma(gv, gv, sq);
  }
  const float total_sq = dory2_tg256_sum(sq, s_sg, tid);
  const float inv = rsqrt(total_sq / 384.0f + a.eps);
  device const float* nw = a.gdp_norm_w + ulong(kh) * 384ul;
  device float* out_b = a.out + ulong(b) * 3072ul + ulong(kh) * 384ul;
  for (uint j = tid; j < 384u; j += 256u) {
    out_b[j] = s_g[j] * inv * nw[j];
  }
}

// ===========================================================================
// 7. Full NoPE Causal GQA Attention (24Q:8KV, head_dim=128, FP16 KV Cache)
// ===========================================================================

struct Dory2KvAppendFp16Args {
  device const float* k_in;
  device const float* v_in;
  device ushort*      k_cache;
  device ushort*      v_cache;
  uint                T;
  uint                pos;
  uint                kv_dim;
};

// Grid: (ceil(T * kv_dim / 256), 1, 1), Block: (256, 1, 1).
kernel void k_dory2_kv_append_fp16(
    constant Dory2KvAppendFp16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint idx = tgid.x * 256u + tid;
  const uint total = a.T * a.kv_dim;
  if (idx >= total) return;
  const uint t = idx / a.kv_dim;
  const uint d = idx % a.kv_dim;
  const ulong dst = ulong(a.pos + t) * ulong(a.kv_dim) + ulong(d);
  a.k_cache[dst] = dory2_f32_to_f16(a.k_in[idx]);
  a.v_cache[dst] = dory2_f32_to_f16(a.v_in[idx]);
}

struct Dory2KvAppendFp16BatchedArgs {
  device const float* k_in;
  device const float* v_in;
  device const ulong* slot_kv_k_ptrs;
  device const ulong* slot_kv_v_ptrs;
  device const int*   batch_slots;
  device const uint*  batch_pos;
  uint                vattn;
  uint                max_ctx;
  uint                B;
  uint                kv_dim;
};

// Grid: (ceil(kv_dim / 256), B, 1), Block: (256, 1, 1).
kernel void k_dory2_kv_append_fp16_batched(
    constant Dory2KvAppendFp16BatchedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint d = tgid.x * 256u + tid;
  const uint b = tgid.y;
  if (b >= a.B || d >= a.kv_dim) return;
  const int sl = a.batch_slots[b];
  const uint pos = a.batch_pos[b];
  const ulong layer_elems = ulong(a.max_ctx) * ulong(a.kv_dim);
  device ushort* kc = reinterpret_cast<device ushort*>(a.slot_kv_k_ptrs[sl]) + ulong(a.vattn) * layer_elems;
  device ushort* vc = reinterpret_cast<device ushort*>(a.slot_kv_v_ptrs[sl]) + ulong(a.vattn) * layer_elems;
  const ulong src = ulong(b) * ulong(a.kv_dim) + ulong(d);
  const ulong dst = ulong(pos) * ulong(a.kv_dim) + ulong(d);
  kc[dst] = dory2_f32_to_f16(a.k_in[src]);
  vc[dst] = dory2_f32_to_f16(a.v_in[src]);
}

// Zero-barrier-in-KV-loop SIMD32 split-KV causal NoPE GQA decode core.
// 4 simdgroups (128 threads): each simdgroup owns full head_dim=128 (4 dims/lane)
// and strides seq_len by 4 with 0 barriers in KV loop + 1 final online-softmax merge.
inline void dory2_gqa_decode_sg32_core(
    device const float*  q_vec,
    device const ushort* k_cache,
    device const ushort* v_cache,
    device float*        out_vec,
    uint                 kvh,
    uint                 seq_len,
    uint                 tid,
    threadgroup float*   s_m,
    threadgroup float*   s_l,
    threadgroup float    s_o[4][128]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const float4 qv = ((device const float4*)q_vec)[lane] * kDory2InvSqrt128;

  float m_max = -1e38f;
  float l_sum = 0.0f;
  float4 o_acc = float4(0.0f);

  const ulong kv_head_off = ulong(kvh) * ulong(kDory2AttnHeadDim);
  for (uint tt = sg; tt < seq_len; tt += 4u) {
    const ulong off = ulong(tt) * ulong(kDory2AttnKvHeads * kDory2AttnHeadDim) + kv_head_off;
    const half4 kh4 = ((device const half4*)(k_cache + off))[lane];
    const float4 kf = float4(kh4);
    const float dot = fma(qv.x, kf.x, fma(qv.y, kf.y, fma(qv.z, kf.z, qv.w * kf.w)));
    const float score = simd_sum(dot);
    const float m_new = max(m_max, score);
    const float alpha = exp(m_max - m_new);
    const float p = exp(score - m_new);
    const half4 vh4 = ((device const half4*)(v_cache + off))[lane];
    const float4 vf = float4(vh4);
    o_acc = fma(float4(p), vf, o_acc * alpha);
    l_sum = l_sum * alpha + p;
    m_max = m_new;
  }

  if (lane == 0u) {
    s_m[sg] = m_max;
    s_l[sg] = l_sum;
  }
  ((threadgroup float4*)s_o[sg])[lane] = o_acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float m_global = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
  float l_tot = 0.0f;
  float o_tot = 0.0f;
#pragma unroll
  for (uint s = 0u; s < 4u; ++s) {
    const float ls = s_l[s];
    if (ls > 0.0f) {
      const float w = exp(s_m[s] - m_global);
      l_tot = fma(ls, w, l_tot);
      o_tot = fma(s_o[s][tid], w, o_tot);
    }
  }
  out_vec[tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
}

struct Dory2GqaSingleArgs {
  device const float*  q;
  device const ushort* k_cache;
  device const ushort* v_cache;
  device float*        out;
  uint                 T;
  uint                 pos;
};

// Grid: (24, T, 1), Block: (128, 1, 1).
kernel void k_dory2_gqa_decode_fast(
    constant Dory2GqaSingleArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint qh = tgid.x;
  const uint t = tgid.y;
  if (qh >= uint(kDory2AttnQHeads) || t >= a.T) return;

  threadgroup float s_m[4];
  threadgroup float s_l[4];
  threadgroup float s_o[4][128];
  const ulong q_base = (ulong(t) * ulong(kDory2AttnQHeads) + ulong(qh)) * ulong(kDory2AttnHeadDim);
  dory2_gqa_decode_sg32_core(
      a.q + q_base, a.k_cache, a.v_cache, a.out + q_base,
      qh / 3u, a.pos + t + 1u, tid, s_m, s_l, s_o);
}

// Legacy alias sharing identical zero-barrier SIMD32 split-KV core.
// Grid: (24, T, 1), Block: (128, 1, 1).
kernel void k_dory2_gqa_attn(
    constant Dory2GqaSingleArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint qh = tgid.x;
  const uint t = tgid.y;
  if (qh >= uint(kDory2AttnQHeads) || t >= a.T) return;

  threadgroup float s_m[4];
  threadgroup float s_l[4];
  threadgroup float s_o[4][128];
  const ulong q_base = (ulong(t) * ulong(kDory2AttnQHeads) + ulong(qh)) * ulong(kDory2AttnHeadDim);
  dory2_gqa_decode_sg32_core(
      a.q + q_base, a.k_cache, a.v_cache, a.out + q_base,
      qh / 3u, a.pos + t + 1u, tid, s_m, s_l, s_o);
}

struct Dory2GqaBatchedArgs {
  device const float* q;
  device const ulong* slot_kv_k_ptrs;
  device const ulong* slot_kv_v_ptrs;
  device const int*   batch_slots;
  device const uint*  batch_pos;
  device float*       out;
  uint                vattn;
  uint                max_ctx;
  uint                B;
};

// Grid: (24, B, 1), Block: (128, 1, 1).
kernel void k_dory2_gqa_attn_batched(
    constant Dory2GqaBatchedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint qh = tgid.x;
  const uint b = tgid.y;
  if (qh >= uint(kDory2AttnQHeads) || b >= a.B) return;

  const int sl = a.batch_slots[b];
  const uint seq_len = a.batch_pos[b] + 1u;
  const uint kv_stride = uint(kDory2AttnKvHeads * kDory2AttnHeadDim);
  const ulong layer_elems = ulong(a.max_ctx) * ulong(kv_stride);
  device const ushort* k_cache =
      reinterpret_cast<device const ushort*>(a.slot_kv_k_ptrs[sl]) + ulong(a.vattn) * layer_elems;
  device const ushort* v_cache =
      reinterpret_cast<device const ushort*>(a.slot_kv_v_ptrs[sl]) + ulong(a.vattn) * layer_elems;

  threadgroup float s_m[4];
  threadgroup float s_l[4];
  threadgroup float s_o[4][128];
  const ulong q_base = (ulong(b) * ulong(kDory2AttnQHeads) + ulong(qh)) * ulong(kDory2AttnHeadDim);
  dory2_gqa_decode_sg32_core(
      a.q + q_base, k_cache, v_cache, a.out + q_base,
      qh / 3u, seq_len, tid, s_m, s_l, s_o);
}

// Hardware AMX simdgroup_half8x8 -> simdgroup_float8x8 FlashAttention-2 Prefill for NoPE GQA.
// 1 TG = 1 KV head x 3 GQA heads x BM=16 query tokens (6 simdgroups = 192 threads)
// sharing ONE BN=32 FP16 K/V tile (48x KV reuse).
// TG mem: sKV (16,384 B, initially reused for sQ[48][128]) + sS (6,144 B) + sP (3,072 B) = 25,600 B (<= 32 KiB).
// Grid: (8, ceil(T / 16), 1), Block: (192, 1, 1).
kernel void k_dory2_gqa_prefill_fa2(
    constant Dory2GqaSingleArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const uint kvh = tgid.x;
  const uint t0 = tgid.y * 16u;
  if (kvh >= uint(kDory2AttnKvHeads) || t0 >= a.T) return;

  const uint g = sg >> 1u;              // 0..2 GQA head
  const uint m_half = sg & 1u;          // 0..1 (8 rows each)
  const uint qh = kvh * 3u + g;
  const uint q_t0 = t0 + (m_half << 3u);

  threadgroup half  sKV[8192];          // 16,384 B: sQ[48][128] during init, then sK[32][128] + sV[32][128]
  threadgroup float sS[6][8][32];       // 6,144 B (per-sg private S[8][32] & dO_chunk[8][32])
  threadgroup half  sP[6][8][32];       // 3,072 B (per-sg private P[8][32])

  threadgroup half* sK = sKV;
  threadgroup half* sV = sKV + 4096;

  // Stage scaled Q[48][128] into sKV (12,288 B <= 16,384 B) and load into q_frag[16].
  for (uint idx = tid; idx < 48u * 32u; idx += 192u) {
    const uint row = idx >> 5u;         // 0..47 = sg_idx * 8 + r
    const uint d4 = (idx & 31u) << 2u;  // 0, 4, ..., 124
    const uint r_sg = row >> 3u;
    const uint r_g = r_sg >> 1u;
    const uint r_mh = r_sg & 1u;
    const uint r_loc = row & 7u;
    const uint qt = t0 + (r_mh << 3u) + r_loc;
    half4 hv = half4(0.0h);
    if (qt < a.T) {
      const ulong q_off = (ulong(qt) * ulong(kDory2AttnQHeads) + ulong(kvh * 3u + r_g)) * 128ul + ulong(d4);
      const float4 fv = *((device const float4*)(a.q + q_off)) * kDory2InvSqrt128;
      hv = half4(fv);
    }
    *((threadgroup half4*)(sKV + row * 128u + d4)) = hv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_half8x8 q_frag[16];
  threadgroup const half* q_sg = sKV + sg * (8u * 128u);
#pragma unroll
  for (uint d = 0u; d < 16u; ++d) {
    simdgroup_load(q_frag[d], q_sg + d * 8u, 128, ulong2(0, 0), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float m_max[8];
  float l_sum[8];
  float o_reg[8][4];
#pragma unroll
  for (uint r = 0u; r < 8u; ++r) {
    m_max[r] = -1e38f;
    l_sum[r] = 0.0f;
    o_reg[r][0] = 0.0f; o_reg[r][1] = 0.0f;
    o_reg[r][2] = 0.0f; o_reg[r][3] = 0.0f;
  }

  const uint max_q_pos = a.pos + min(t0 + 15u, a.T - 1u);
  const ulong kv_head_off = ulong(kvh) * 128ul;
  const ulong kv_stride = ulong(kDory2AttnKvHeads * kDory2AttnHeadDim);

  for (uint kv0 = 0u; kv0 <= max_q_pos; kv0 += 32u) {
    // Coalesced uint4 (8 halfs) load of BN=32 FP16 K and V rows into sK, sV.
    for (uint idx = tid; idx < 32u * 16u; idx += 192u) {
      const uint r = idx >> 4u;         // 0..31
      const uint u4 = idx & 15u;        // 0..15 (8 halfs each)
      const uint kv_pos = kv0 + r;
      uint4 kv_v = uint4(0u);
      uint4 vv_v = uint4(0u);
      if (kv_pos <= max_q_pos) {
        const ulong base = ulong(kv_pos) * kv_stride + kv_head_off;
        kv_v = ((device const uint4*)(a.k_cache + base))[u4];
        vv_v = ((device const uint4*)(a.v_cache + base))[u4];
      }
      ((threadgroup uint4*)(sK + r * 128u))[u4] = kv_v;
      ((threadgroup uint4*)(sV + r * 128u))[u4] = vv_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. S[8, 32] = Q[8, 128] @ K[32, 128]^T via simdgroup_half8x8 -> float8x8 AMX.
    simdgroup_float8x8 s_tile[4];
#pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      s_tile[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
#pragma unroll
    for (uint d = 0u; d < 16u; ++d) {
#pragma unroll
      for (uint c = 0u; c < 4u; ++c) {
        simdgroup_half8x8 kf;
        simdgroup_load(kf, sK + (c * 8u) * 128u + d * 8u, 128, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s_tile[c], q_frag[d], kf, s_tile[c]);
      }
    }
#pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      simdgroup_store(s_tile[c], &sS[sg][0][0] + c * 8u, 32, ulong2(0, 0), false);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Causal online softmax across 32 KV tokens (1 lane per KV token).
    float alpha[8];
    const uint kv_tok = kv0 + lane;
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint qt = q_t0 + r;
      const uint qpos = a.pos + qt;
      if (qt < a.T && kv0 <= qpos) {
        const bool ok = (kv_tok <= qpos && kv_tok <= max_q_pos);
        const float sv = ok ? sS[sg][r][lane] : -1e38f;
        const float rm = simd_max(sv);
        const float mn = max(m_max[r], rm);
        const float al = exp(m_max[r] - mn);
        const float pv = ok ? exp(sv - mn) : 0.0f;
        const float rs = simd_sum(pv);
        l_sum[r] = l_sum[r] * al + rs;
        m_max[r] = mn;
        alpha[r] = al;
        sP[sg][r][lane] = half(pv);
      } else {
        alpha[r] = 1.0f;
        sP[sg][r][lane] = 0.0h;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. dO[8, 128] = P[8, 32] @ V[32, 128] in 4 D-quarters of 32 dims via AMX.
    simdgroup_half8x8 p_frag[4];
#pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      simdgroup_load(p_frag[c], &sP[sg][0][0] + c * 8u, 32, ulong2(0, 0), false);
    }
#pragma unroll
    for (uint dq = 0u; dq < 4u; ++dq) {
      simdgroup_float8x8 do_tile[4];
#pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        do_tile[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
#pragma unroll
      for (uint c = 0u; c < 4u; ++c) {
#pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          simdgroup_half8x8 vf;
          simdgroup_load(vf, sV + (c * 8u) * 128u + dq * 32u + j * 8u, 128, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(do_tile[j], p_frag[c], vf, do_tile[j]);
        }
      }
#pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        simdgroup_store(do_tile[j], &sS[sg][0][0] + j * 8u, 32, ulong2(0, 0), false);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        o_reg[r][dq] = fma(o_reg[r][dq], alpha[r], sS[sg][r][lane]);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Write normalized FP32 outputs.
#pragma unroll
  for (uint r = 0u; r < 8u; ++r) {
    const uint qt = q_t0 + r;
    if (qt < a.T) {
      const float inv = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
      device float* dst = a.out + (ulong(qt) * ulong(kDory2AttnQHeads) + ulong(qh)) * 128ul;
      dst[0u + lane] = o_reg[r][0] * inv;
      dst[32u + lane] = o_reg[r][1] * inv;
      dst[64u + lane] = o_reg[r][2] * inv;
      dst[96u + lane] = o_reg[r][3] * inv;
    }
  }
}

struct Dory2KvAppendFp16PackedArgs {
  device const float*                k_in;
  device const float*                v_in;
  device const ulong*                slot_kv_k_ptrs;
  device const ulong*                slot_kv_v_ptrs;
  device const Dory2PackedSliceMeta* slices;
  uint                               vattn;
  uint                               max_ctx;
  uint                               n_slices;
  uint                               kv_dim;
};

// Single-dispatch multi-slot FP16 KV append across all B packed slices!
// Grid: (ceil(max_slice_len * kv_dim / 256), n_slices, 1), Block: (256, 1, 1).
kernel void k_dory2_kv_append_fp16_packed(
    constant Dory2KvAppendFp16PackedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint si = tgid.y;
  if (si >= a.n_slices) return;
  const Dory2PackedSliceMeta sl = a.slices[si];
  const uint idx = tgid.x * 256u + tid;
  const uint total = sl.tok_len * a.kv_dim;
  if (idx >= total) return;

  const uint t = idx / a.kv_dim;
  const uint d = idx % a.kv_dim;
  const ulong layer_elems = ulong(a.max_ctx) * ulong(a.kv_dim);
  device ushort* kc = reinterpret_cast<device ushort*>(a.slot_kv_k_ptrs[sl.slot]) + ulong(a.vattn) * layer_elems;
  device ushort* vc = reinterpret_cast<device ushort*>(a.slot_kv_v_ptrs[sl.slot]) + ulong(a.vattn) * layer_elems;
  const ulong src = ulong(sl.tok_off + t) * ulong(a.kv_dim) + ulong(d);
  const ulong dst = ulong(sl.start_pos + t) * ulong(a.kv_dim) + ulong(d);
  kc[dst] = dory2_f32_to_f16(a.k_in[src]);
  vc[dst] = dory2_f32_to_f16(a.v_in[src]);
}

struct Dory2GqaPackedArgs {
  device const float*                q;
  device const ulong*                slot_kv_k_ptrs;
  device const ulong*                slot_kv_v_ptrs;
  device const Dory2PackedSliceMeta* slices;
  device float*                      out;
  uint                               vattn;
  uint                               max_ctx;
  uint                               n_slices;
};

// Single-dispatch multi-slot SIMD32 split-KV decode across all B packed slices (max_slice_len < 16).
// Grid: (24, max_slice_len, n_slices), Block: (128, 1, 1).
kernel void k_dory2_gqa_decode_packed(
    constant Dory2GqaPackedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint qh = tgid.x;
  const uint t = tgid.y;
  const uint si = tgid.z;
  if (qh >= uint(kDory2AttnQHeads) || si >= a.n_slices) return;
  const Dory2PackedSliceMeta sl = a.slices[si];
  if (t >= sl.tok_len) return;

  const uint kv_stride = uint(kDory2AttnKvHeads * kDory2AttnHeadDim);
  const ulong layer_elems = ulong(a.max_ctx) * ulong(kv_stride);
  device const ushort* k_cache =
      reinterpret_cast<device const ushort*>(a.slot_kv_k_ptrs[sl.slot]) + ulong(a.vattn) * layer_elems;
  device const ushort* v_cache =
      reinterpret_cast<device const ushort*>(a.slot_kv_v_ptrs[sl.slot]) + ulong(a.vattn) * layer_elems;

  threadgroup float s_m[4];
  threadgroup float s_l[4];
  threadgroup float s_o[4][128];
  const ulong q_base = (ulong(sl.tok_off + t) * ulong(kDory2AttnQHeads) + ulong(qh)) * ulong(kDory2AttnHeadDim);
  dory2_gqa_decode_sg32_core(
      a.q + q_base, k_cache, v_cache, a.out + q_base,
      qh / 3u, sl.start_pos + t + 1u, tid, s_m, s_l, s_o);
}

// Single-dispatch multi-slot hardware AMX FlashAttention-2 prefill across all B packed slices!
// Grid: (8, ceil(max_slice_len / 16), n_slices), Block: (192, 1, 1).
kernel void k_dory2_gqa_prefill_fa2_packed(
    constant Dory2GqaPackedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const uint kvh = tgid.x;
  const uint t0 = tgid.y * 16u;
  const uint si = tgid.z;
  if (kvh >= uint(kDory2AttnKvHeads) || si >= a.n_slices) return;
  const Dory2PackedSliceMeta sl = a.slices[si];
  if (t0 >= sl.tok_len) return;

  const uint T = sl.tok_len;
  const uint pos = sl.start_pos;
  const uint kv_stride_u = uint(kDory2AttnKvHeads * kDory2AttnHeadDim);
  const ulong layer_elems = ulong(a.max_ctx) * ulong(kv_stride_u);
  device const ushort* k_cache =
      reinterpret_cast<device const ushort*>(a.slot_kv_k_ptrs[sl.slot]) + ulong(a.vattn) * layer_elems;
  device const ushort* v_cache =
      reinterpret_cast<device const ushort*>(a.slot_kv_v_ptrs[sl.slot]) + ulong(a.vattn) * layer_elems;
  device const float* q_slice = a.q + ulong(sl.tok_off) * ulong(kDory2Hidden);
  device float* out_slice = a.out + ulong(sl.tok_off) * ulong(kDory2Hidden);

  const uint g = sg >> 1u;
  const uint m_half = sg & 1u;
  const uint qh = kvh * 3u + g;
  const uint q_t0 = t0 + (m_half << 3u);

  threadgroup half  sKV[8192];
  threadgroup float sS[6][8][32];
  threadgroup half  sP[6][8][32];
  threadgroup half* sK = sKV;
  threadgroup half* sV = sKV + 4096;

  for (uint idx = tid; idx < 48u * 32u; idx += 192u) {
    const uint row = idx >> 5u;
    const uint d4 = (idx & 31u) << 2u;
    const uint r_sg = row >> 3u;
    const uint r_g = r_sg >> 1u;
    const uint r_mh = r_sg & 1u;
    const uint r_loc = row & 7u;
    const uint qt = t0 + (r_mh << 3u) + r_loc;
    half4 hv = half4(0.0h);
    if (qt < T) {
      const ulong q_off = (ulong(qt) * ulong(kDory2AttnQHeads) + ulong(kvh * 3u + r_g)) * 128ul + ulong(d4);
      const float4 fv = *((device const float4*)(q_slice + q_off)) * kDory2InvSqrt128;
      hv = half4(fv);
    }
    *((threadgroup half4*)(sKV + row * 128u + d4)) = hv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_half8x8 q_frag[16];
  threadgroup const half* q_sg = sKV + sg * (8u * 128u);
#pragma unroll
  for (uint d = 0u; d < 16u; ++d) {
    simdgroup_load(q_frag[d], q_sg + d * 8u, 128, ulong2(0, 0), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float m_max[8];
  float l_sum[8];
  float o_reg[8][4];
#pragma unroll
  for (uint r = 0u; r < 8u; ++r) {
    m_max[r] = -1e38f;
    l_sum[r] = 0.0f;
    o_reg[r][0] = 0.0f; o_reg[r][1] = 0.0f;
    o_reg[r][2] = 0.0f; o_reg[r][3] = 0.0f;
  }

  const uint max_q_pos = pos + min(t0 + 15u, T - 1u);
  const ulong kv_head_off = ulong(kvh) * 128ul;
  const ulong kv_stride = ulong(kv_stride_u);

  for (uint kv0 = 0u; kv0 <= max_q_pos; kv0 += 32u) {
    for (uint idx = tid; idx < 32u * 16u; idx += 192u) {
      const uint r = idx >> 4u;
      const uint u4 = idx & 15u;
      const uint kv_pos = kv0 + r;
      uint4 kv_v = uint4(0u);
      uint4 vv_v = uint4(0u);
      if (kv_pos <= max_q_pos) {
        const ulong base = ulong(kv_pos) * kv_stride + kv_head_off;
        kv_v = ((device const uint4*)(k_cache + base))[u4];
        vv_v = ((device const uint4*)(v_cache + base))[u4];
      }
      ((threadgroup uint4*)(sK + r * 128u))[u4] = kv_v;
      ((threadgroup uint4*)(sV + r * 128u))[u4] = vv_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 s_tile[4];
#pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      s_tile[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
#pragma unroll
    for (uint d = 0u; d < 16u; ++d) {
#pragma unroll
      for (uint c = 0u; c < 4u; ++c) {
        simdgroup_half8x8 kf;
        simdgroup_load(kf, sK + (c * 8u) * 128u + d * 8u, 128, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s_tile[c], q_frag[d], kf, s_tile[c]);
      }
    }
#pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      simdgroup_store(s_tile[c], &sS[sg][0][0] + c * 8u, 32, ulong2(0, 0), false);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float alpha[8];
    const uint kv_tok = kv0 + lane;
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint qt = q_t0 + r;
      const uint qpos = pos + qt;
      if (qt < T && kv0 <= qpos) {
        const bool ok = (kv_tok <= qpos && kv_tok <= max_q_pos);
        const float sv = ok ? sS[sg][r][lane] : -1e38f;
        const float rm = simd_max(sv);
        const float mn = max(m_max[r], rm);
        const float al = exp(m_max[r] - mn);
        const float pv = ok ? exp(sv - mn) : 0.0f;
        const float rs = simd_sum(pv);
        l_sum[r] = l_sum[r] * al + rs;
        m_max[r] = mn;
        alpha[r] = al;
        sP[sg][r][lane] = half(pv);
      } else {
        alpha[r] = 1.0f;
        sP[sg][r][lane] = 0.0h;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 p_frag[4];
#pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      simdgroup_load(p_frag[c], &sP[sg][0][0] + c * 8u, 32, ulong2(0, 0), false);
    }
#pragma unroll
    for (uint dq = 0u; dq < 4u; ++dq) {
      simdgroup_float8x8 do_tile[4];
#pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        do_tile[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
#pragma unroll
      for (uint c = 0u; c < 4u; ++c) {
#pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          simdgroup_half8x8 vf;
          simdgroup_load(vf, sV + (c * 8u) * 128u + dq * 32u + j * 8u, 128, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(do_tile[j], p_frag[c], vf, do_tile[j]);
        }
      }
#pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        simdgroup_store(do_tile[j], &sS[sg][0][0] + j * 8u, 32, ulong2(0, 0), false);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        o_reg[r][dq] = fma(o_reg[r][dq], alpha[r], sS[sg][r][lane]);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (uint r = 0u; r < 8u; ++r) {
    const uint qt = q_t0 + r;
    if (qt < T) {
      const float inv = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
      device float* dst = out_slice + (ulong(qt) * ulong(kDory2AttnQHeads) + ulong(qh)) * 128ul;
      dst[0u + lane] = o_reg[r][0] * inv;
      dst[32u + lane] = o_reg[r][1] * inv;
      dst[64u + lane] = o_reg[r][2] * inv;
      dst[96u + lane] = o_reg[r][3] * inv;
    }
  }
}

// ===========================================================================
// 7b. Dory 2.0 BlendQ KV Cache (K=FWHT-128 TQ8 1040 B/tok, V=FWHT-128 TQ4 528 B/tok)
//     Bit-identical math to metal_common.metal / metal_muse.metal TurboQuant-128;
//     self-contained so metal_dory2.metal compiles both standalone and after
//     metal_common.metal with zero symbol collisions.
// ===========================================================================

constant ulong kDory2Tq8KRowBytes = 1040ul;  // 8*128 int8 payload + 8*2 fp16 scales
constant ulong kDory2Tq8KScaleOff = 1024ul;
constant ulong kDory2Tq4VRowBytes = 528ul;   // 8*64 nibbles payload + 8*2 fp16 scales
constant ulong kDory2Tq4VScaleOff = 512ul;

constant uint kDory2TqFwhtSignMask0 = 0x9e3779b9u;
constant uint kDory2TqFwhtSignMask1 = 0x7f4a7c15u;
constant uint kDory2TqFwhtSignMask2 = 0xf39cc060u;
constant uint kDory2TqFwhtSignMask3 = 0x4b9ace1du;

constant float kDory2Tq4Centroids[16] = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f,
};

inline uint dory2_tq_splitmix32(uint x) {
  x += 0x9e3779b9u;
  x = (x ^ (x >> 16u)) * 0x85ebca6bu;
  x = (x ^ (x >> 13u)) * 0xc2b2ae35u;
  return x ^ (x >> 16u);
}

inline uint dory2_tq_fwht_kv_salt(int layer_idx, int kv_head) {
  return (layer_idx < 0) ? 0u : dory2_tq_splitmix32(uint(layer_idx) * 131u + uint(kv_head));
}

inline float dory2_tq_fwht_sign(int d, uint salt) {
  const uint word = ((d < 32) ? kDory2TqFwhtSignMask0
                   : (d < 64) ? kDory2TqFwhtSignMask1
                   : (d < 96) ? kDory2TqFwhtSignMask2
                              : kDory2TqFwhtSignMask3) ^ salt;
  return ((word >> uint(d & 31)) & 1u) ? 1.0f : -1.0f;
}

inline float dory2_tq4_centroid(uint idx) {
  return kDory2Tq4Centroids[idx & 15u];
}

inline uint dory2_tq4_quantize(float xn) {
  if (xn >= 0.0f) {
    if (xn >= 1.0992858f) {
      return (xn >= 1.8435318f) ? ((xn >= 2.4008034f) ? 15u : 14u)
                                : ((xn >= 1.4371388f) ? 13u : 12u);
    } else {
      return (xn >= 0.5224037f) ? ((xn >= 0.7995498f) ? 11u : 10u)
                                : ((xn >= 0.2582216f) ? 9u : 8u);
    }
  } else {
    if (xn >= -1.0992858f) {
      return (xn >= -0.5224037f) ? ((xn >= -0.2582216f) ? 7u : 6u)
                                 : ((xn >= -0.7995498f) ? 5u : 4u);
    } else {
      return (xn >= -1.8435318f) ? ((xn >= -1.4371388f) ? 3u : 2u)
                                 : ((xn >= -2.4008034f) ? 1u : 0u);
    }
  }
}

// 32-lane simdgroup 128-dim signed FWHT for contiguous float4 layout (d = lane*4 + 0..3).
inline void dory2_tq_fwht128_simd32(thread float4& v, uint lane, bool inverse, uint salt) {
  const int d4 = int(lane << 2u);
  if (!inverse) {
    v.x *= dory2_tq_fwht_sign(d4 + 0, salt);
    v.y *= dory2_tq_fwht_sign(d4 + 1, salt);
    v.z *= dory2_tq_fwht_sign(d4 + 2, salt);
    v.w *= dory2_tq_fwht_sign(d4 + 3, salt);
  }
  dory2_fwht128_simd32(v, lane);
  if (inverse) {
    v.x *= dory2_tq_fwht_sign(d4 + 0, salt);
    v.y *= dory2_tq_fwht_sign(d4 + 1, salt);
    v.z *= dory2_tq_fwht_sign(d4 + 2, salt);
    v.w *= dory2_tq_fwht_sign(d4 + 3, salt);
  }
}

// 32-lane simdgroup 128-dim signed FWHT for strided layout (d = lane + i*32, i in 0..3).
inline void dory2_tq_fwht128_simd32_strided(thread float o[4], uint lane, bool inverse, uint salt) {
  const int il = int(lane);
  if (!inverse) {
    o[0] *= dory2_tq_fwht_sign(il + 0, salt);
    o[1] *= dory2_tq_fwht_sign(il + 32, salt);
    o[2] *= dory2_tq_fwht_sign(il + 64, salt);
    o[3] *= dory2_tq_fwht_sign(il + 96, salt);
  }
  for (ushort mask = 1u; mask < 32u; mask <<= 1u) {
    const float sgn = ((lane & uint(mask)) != 0u) ? -1.0f : 1.0f;
    o[0] = simd_shuffle_xor(o[0], mask) + sgn * o[0];
    o[1] = simd_shuffle_xor(o[1], mask) + sgn * o[1];
    o[2] = simd_shuffle_xor(o[2], mask) + sgn * o[2];
    o[3] = simd_shuffle_xor(o[3], mask) + sgn * o[3];
  }
  {
    const float a0 = o[0] + o[1], b0 = o[0] - o[1];
    const float a1 = o[2] + o[3], b1 = o[2] - o[3];
    o[0] = (a0 + a1) * kDory2InvSqrt128;
    o[1] = (b0 + b1) * kDory2InvSqrt128;
    o[2] = (a0 - a1) * kDory2InvSqrt128;
    o[3] = (b0 - b1) * kDory2InvSqrt128;
  }
  if (inverse) {
    o[0] *= dory2_tq_fwht_sign(il + 0, salt);
    o[1] *= dory2_tq_fwht_sign(il + 32, salt);
    o[2] *= dory2_tq_fwht_sign(il + 64, salt);
    o[3] *= dory2_tq_fwht_sign(il + 96, salt);
  }
}

inline int dory2_phys_tok(int tok_pos, device const int* pt) {
  return (pt == nullptr) ? tok_pos : ((pt[tok_pos >> 4] << 4) | (tok_pos & 15));
}

// Quantize and store one 128-dim KV head (K as TQ8, V as TQ4 or TQ8) across 32 SIMD lanes.
inline void dory2_blendq_quant_write_kv_head(
    device const float* k_head_in,
    device const float* v_head_in,
    device uchar*       k_row_out,
    device uchar*       v_row_out,
    uint                kvh,
    uint                vattn,
    uint                lane,
    bool                v_is_tq8 = false) {
  const uint salt = dory2_tq_fwht_kv_salt(int(vattn), int(kvh));

  // 1. K -> FWHT-128 -> symmetric int8 TQ8
  float4 kv = ((device const float4*)k_head_in)[lane];
  dory2_tq_fwht128_simd32(kv, lane, false, salt);
  float amax = max(max(fabs(kv.x), fabs(kv.y)), max(fabs(kv.z), fabs(kv.w)));
  amax = simd_max(amax);
  const half k_scale = half(max(amax * (1.0f / 127.0f), 1e-8f));
  const float k_inv_s = (float(k_scale) > 0.0f) ? (1.0f / float(k_scale)) : 0.0f;
  const uint qk0 = uint(uchar(char(clamp(int(rint(kv.x * k_inv_s)), -127, 127))));
  const uint qk1 = uint(uchar(char(clamp(int(rint(kv.y * k_inv_s)), -127, 127))));
  const uint qk2 = uint(uchar(char(clamp(int(rint(kv.z * k_inv_s)), -127, 127))));
  const uint qk3 = uint(uchar(char(clamp(int(rint(kv.w * k_inv_s)), -127, 127))));
  ((device uint*)(k_row_out + ulong(kvh) * 128ul))[lane] =
      qk0 | (qk1 << 8u) | (qk2 << 16u) | (qk3 << 24u);
  if (lane == 0u) {
    *reinterpret_cast<device half*>(k_row_out + kDory2Tq8KScaleOff + ulong(kvh) * 2ul) = k_scale;
  }

  // 2. V -> FWHT-128 -> TQ8 symmetric int8 (when v_is_tq8) or Lloyd-Max 4-bit TQ4
  float4 vv = ((device const float4*)v_head_in)[lane];
  dory2_tq_fwht128_simd32(vv, lane, false, salt);
  if (v_is_tq8) {
    float v_amax = max(max(fabs(vv.x), fabs(vv.y)), max(fabs(vv.z), fabs(vv.w)));
    v_amax = simd_max(v_amax);
    const half v_scale = half(max(v_amax * (1.0f / 127.0f), 1e-8f));
    const float v_inv_s = (float(v_scale) > 0.0f) ? (1.0f / float(v_scale)) : 0.0f;
    const uint qv0 = uint(uchar(char(clamp(int(rint(vv.x * v_inv_s)), -127, 127))));
    const uint qv1 = uint(uchar(char(clamp(int(rint(vv.y * v_inv_s)), -127, 127))));
    const uint qv2 = uint(uchar(char(clamp(int(rint(vv.z * v_inv_s)), -127, 127))));
    const uint qv3 = uint(uchar(char(clamp(int(rint(vv.w * v_inv_s)), -127, 127))));
    ((device uint*)(v_row_out + ulong(kvh) * 128ul))[lane] =
        qv0 | (qv1 << 8u) | (qv2 << 16u) | (qv3 << 24u);
    if (lane == 0u) {
      *reinterpret_cast<device half*>(v_row_out + kDory2Tq8KScaleOff + ulong(kvh) * 2ul) = v_scale;
    }
    return;
  }
  const float uu = simd_sum(dot(vv, vv));
  const float rms = sqrt(uu * (1.0f / 128.0f));
  ushort v_pk = 0u;
  half v_scale = half(0.0h);
  if (rms > 1e-8f) {
    const float inv_rms = 1.0f / rms;
    const uint qv0 = dory2_tq4_quantize(vv.x * inv_rms);
    const uint qv1 = dory2_tq4_quantize(vv.y * inv_rms);
    const uint qv2 = dory2_tq4_quantize(vv.z * inv_rms);
    const uint qv3 = dory2_tq4_quantize(vv.w * inv_rms);
    const float4 z_hat = float4(
        dory2_tq4_centroid(qv0), dory2_tq4_centroid(qv1),
        dory2_tq4_centroid(qv2), dory2_tq4_centroid(qv3));
    const float uz = simd_sum(dot(vv, z_hat));
    const float zz = simd_sum(dot(z_hat, z_hat));
    v_scale = half(uz / max(zz, 1e-12f));
    v_pk = ushort(qv0 | (qv1 << 4u) | (qv2 << 8u) | (qv3 << 12u));
  }
  ((device ushort*)(v_row_out + ulong(kvh) * 64ul))[lane] = v_pk;
  if (lane == 0u) {
    *reinterpret_cast<device half*>(v_row_out + kDory2Tq4VScaleOff + ulong(kvh) * 2ul) = v_scale;
  }
}

struct Dory2KvAppendBlendqArgs {
  device const float* k_in;
  device const float* v_in;
  device uchar*       k_cache;
  device uchar*       v_cache;
  uint                T;
  uint                pos;
  uint                vattn;
  device const int*   page_table;
};

// Grid: (8, T, 1), Block: (32, 1, 1).
kernel void k_dory2_kv_append_blendq(
    constant Dory2KvAppendBlendqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const uint kvh = tgid.x;
  const uint t = tgid.y;
  if (kvh >= uint(kDory2AttnKvHeads) || t >= a.T) return;
  const ulong src_off = (ulong(t) * ulong(kDory2AttnKvHeads) + ulong(kvh)) * 128ul;
  const int phys = dory2_phys_tok(int(a.pos + t), a.page_table);
  device uchar* k_row = a.k_cache + ulong(phys) * kDory2Tq8KRowBytes;
  device uchar* v_row = a.v_cache + ulong(phys) * kDory2Tq4VRowBytes;
  dory2_blendq_quant_write_kv_head(
      a.k_in + src_off, a.v_in + src_off, k_row, v_row, kvh, a.vattn, lane);
}

struct Dory2KvAppendBlendqBatchedArgs {
  device const float* k_in;
  device const float* v_in;
  device const ulong* slot_kv_k_ptrs;
  device const ulong* slot_kv_v_ptrs;
  device const int*   batch_slots;
  device const uint*  batch_pos;
  uint                vattn;
  uint                kv_stride_toks;
  uint                B;
  device const int*   page_table;
  int                 page_table_stride;
};

// Grid: (8, B, 1), Block: (32, 1, 1).
kernel void k_dory2_kv_append_blendq_batched(
    constant Dory2KvAppendBlendqBatchedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const uint kvh = tgid.x;
  const uint b = tgid.y;
  if (kvh >= uint(kDory2AttnKvHeads) || b >= a.B) return;
  const int sl = a.batch_slots[b];
  const uint pos = a.batch_pos[b];
  device const int* slot_pt =
      (a.page_table != nullptr) ? (a.page_table + ulong(sl) * ulong(a.page_table_stride)) : nullptr;
  const int phys = dory2_phys_tok(int(pos), slot_pt);
  const ulong k_layer = ulong(a.kv_stride_toks) * kDory2Tq8KRowBytes;
  const ulong v_layer = ulong(a.kv_stride_toks) * kDory2Tq4VRowBytes;
  device uchar* k_row = reinterpret_cast<device uchar*>(a.slot_kv_k_ptrs[sl]) +
                        ulong(a.vattn) * k_layer + ulong(phys) * kDory2Tq8KRowBytes;
  device uchar* v_row = reinterpret_cast<device uchar*>(a.slot_kv_v_ptrs[sl]) +
                        ulong(a.vattn) * v_layer + ulong(phys) * kDory2Tq4VRowBytes;
  const ulong src_off = (ulong(b) * ulong(kDory2AttnKvHeads) + ulong(kvh)) * 128ul;
  dory2_blendq_quant_write_kv_head(
      a.k_in + src_off, a.v_in + src_off, k_row, v_row, kvh, a.vattn, lane);
}

struct Dory2KvAppendBlendqPackedArgs {
  device const float*                k_in;
  device const float*                v_in;
  device const ulong*                slot_kv_k_ptrs;
  device const ulong*                slot_kv_v_ptrs;
  device const Dory2PackedSliceMeta* slices;
  uint                               vattn;
  uint                               kv_stride_toks;
  uint                               n_slices;
  device const int*                  page_table;
  int                                page_table_stride;
};

// Grid: (8, max_slice_len, n_slices), Block: (32, 1, 1).
kernel void k_dory2_kv_append_blendq_packed(
    constant Dory2KvAppendBlendqPackedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const uint kvh = tgid.x;
  const uint t = tgid.y;
  const uint si = tgid.z;
  if (kvh >= uint(kDory2AttnKvHeads) || si >= a.n_slices) return;
  const Dory2PackedSliceMeta sl = a.slices[si];
  if (t >= sl.tok_len) return;
  device const int* slot_pt =
      (a.page_table != nullptr) ? (a.page_table + ulong(sl.slot) * ulong(a.page_table_stride)) : nullptr;
  const int phys = dory2_phys_tok(int(sl.start_pos + t), slot_pt);
  const ulong k_layer = ulong(a.kv_stride_toks) * kDory2Tq8KRowBytes;
  const ulong v_layer = ulong(a.kv_stride_toks) * kDory2Tq4VRowBytes;
  device uchar* k_row = reinterpret_cast<device uchar*>(a.slot_kv_k_ptrs[sl.slot]) +
                        ulong(a.vattn) * k_layer + ulong(phys) * kDory2Tq8KRowBytes;
  device uchar* v_row = reinterpret_cast<device uchar*>(a.slot_kv_v_ptrs[sl.slot]) +
                        ulong(a.vattn) * v_layer + ulong(phys) * kDory2Tq4VRowBytes;
  const ulong src_off = (ulong(sl.tok_off + t) * ulong(kDory2AttnKvHeads) + ulong(kvh)) * 128ul;
  dory2_blendq_quant_write_kv_head(
      a.k_in + src_off, a.v_in + src_off, k_row, v_row, kvh, a.vattn, lane);
}

// Zero-barrier-in-KV-loop SIMD32 split-KV causal NoPE GQA decode core for BlendQ KV.
// Rotates Q ONCE in registers, dots Q_rot against TQ8 K & accumulates TQ4 V in rotated
// space (zero per-token WHT!), then applies ONE inverse FWHT-128 after the 4-SG merge.
inline void dory2_gqa_decode_blendq_sg32_core(
    device const float* q_vec,
    device const uchar* k_cache,
    device const uchar* v_cache,
    device const int*   page_table,
    device float*       out_vec,
    uint                kvh,
    uint                vattn,
    uint                seq_len,
    uint                tid,
    threadgroup float*  s_m,
    threadgroup float*  s_l,
    threadgroup float4  s_o[4][32],
    bool                v_is_tq8 = false) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint salt = dory2_tq_fwht_kv_salt(int(vattn), int(kvh));

  float4 qv = ((device const float4*)q_vec)[lane] * kDory2InvSqrt128;
  dory2_tq_fwht128_simd32(qv, lane, false, salt);

  float m_max = -1e38f;
  float l_sum = 0.0f;
  float4 o_acc = float4(0.0f);

  const ulong k_head_off = ulong(kvh) * 128ul;
  const ulong k_sc_off = kDory2Tq8KScaleOff + ulong(kvh) * 2ul;
  const ulong v_row_bytes = v_is_tq8 ? kDory2Tq8KRowBytes : kDory2Tq4VRowBytes;
  const ulong v_head_off = v_is_tq8 ? k_head_off : (ulong(kvh) * 64ul);
  const ulong v_sc_off = (v_is_tq8 ? kDory2Tq8KScaleOff : kDory2Tq4VScaleOff) + ulong(kvh) * 2ul;

  for (uint tt = sg; tt < seq_len; tt += 4u) {
    const int phys = dory2_phys_tok(int(tt), page_table);
    device const uchar* kr = k_cache + ulong(phys) * kDory2Tq8KRowBytes;
    const uint k_pk4 = ((device const uint*)(kr + k_head_off))[lane];
    const float k_sc = float(*reinterpret_cast<device const half*>(kr + k_sc_off));
    const char4 kc = as_type<char4>(k_pk4);
    const float dot_raw = fma(qv.x, float(kc.x), fma(qv.y, float(kc.y),
                          fma(qv.z, float(kc.z), qv.w * float(kc.w))));
    const float score = simd_sum(dot_raw) * k_sc;

    const float m_new = max(m_max, score);
    const float alpha = exp(m_max - m_new);
    const float p = exp(score - m_new);

    device const uchar* vr = v_cache + ulong(phys) * v_row_bytes;
    const float v_sc = float(*reinterpret_cast<device const half*>(vr + v_sc_off));
    float4 vc;
    if (v_is_tq8) {
      const uint v_pk4 = ((device const uint*)(vr + v_head_off))[lane];
      const char4 v_i8 = as_type<char4>(v_pk4);
      vc = float4(float(v_i8.x), float(v_i8.y), float(v_i8.z), float(v_i8.w));
    } else {
      const ushort v_pk = ((device const ushort*)(vr + v_head_off))[lane];
      vc = float4(
          dory2_tq4_centroid(v_pk & 15u),
          dory2_tq4_centroid((v_pk >> 4u) & 15u),
          dory2_tq4_centroid((v_pk >> 8u) & 15u),
          dory2_tq4_centroid((v_pk >> 12u) & 15u));
    }
    const float pv = p * v_sc;
    o_acc = fma(float4(pv), vc, o_acc * alpha);
    l_sum = l_sum * alpha + p;
    m_max = m_new;
  }

  if (lane == 0u) {
    s_m[sg] = m_max;
    s_l[sg] = l_sum;
  }
  s_o[sg][lane] = o_acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float m_global = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
    float l_tot = 0.0f;
    float4 o_tot = float4(0.0f);
#pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      const float ls = s_l[s];
      if (ls > 0.0f) {
        const float w = exp(s_m[s] - m_global);
        l_tot = fma(ls, w, l_tot);
        o_tot = fma(s_o[s][lane], float4(w), o_tot);
      }
    }
    float4 o_rot = (l_tot > 0.0f) ? (o_tot / l_tot) : float4(0.0f);
    dory2_tq_fwht128_simd32(o_rot, lane, true, salt);
    ((device float4*)out_vec)[lane] = o_rot;
  }
}

struct Dory2GqaSingleBlendqArgs {
  device const float* q;
  device const uchar* k_cache;
  device const uchar* v_cache;
  device float*       out;
  uint                T;
  uint                pos;
  uint                vattn;
  device const int*   page_table;
};

struct Dory2GqaBatchedBlendqArgs {
  device const float* q;
  device const ulong* slot_kv_k_ptrs;
  device const ulong* slot_kv_v_ptrs;
  device const int*   batch_slots;
  device const uint*  batch_pos;
  device float*       out;
  uint                vattn;
  uint                kv_stride_toks;
  uint                B;
  device const int*   page_table;
  int                 page_table_stride;
};

struct Dory2GqaPackedBlendqArgs {
  device const float*                q;
  device const ulong*                slot_kv_k_ptrs;
  device const ulong*                slot_kv_v_ptrs;
  device const Dory2PackedSliceMeta* slices;
  device float*                      out;
  uint                               vattn;
  uint                               kv_stride_toks;
  uint                               n_slices;
  device const int*                  page_table;
  int                                page_table_stride;
};

// Grid: (24, T, 1), Block: (128, 1, 1).
kernel void k_dory2_gqa_decode_fast_blendq(
    constant Dory2GqaSingleBlendqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint qh = tgid.x;
  const uint t = tgid.y;
  if (qh >= uint(kDory2AttnQHeads) || t >= a.T) return;

  threadgroup float  s_m[4];
  threadgroup float  s_l[4];
  threadgroup float4 s_o[4][32];
  const ulong q_base = (ulong(t) * ulong(kDory2AttnQHeads) + ulong(qh)) * ulong(kDory2AttnHeadDim);
  dory2_gqa_decode_blendq_sg32_core(
      a.q + q_base, a.k_cache, a.v_cache, a.page_table, a.out + q_base,
      qh / 3u, a.vattn, a.pos + t + 1u, tid, s_m, s_l, s_o);
}

// Legacy alias matching k_dory2_gqa_attn.
// Grid: (24, T, 1), Block: (128, 1, 1).
kernel void k_dory2_gqa_attn_blendq(
    constant Dory2GqaSingleBlendqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint qh = tgid.x;
  const uint t = tgid.y;
  if (qh >= uint(kDory2AttnQHeads) || t >= a.T) return;

  threadgroup float  s_m[4];
  threadgroup float  s_l[4];
  threadgroup float4 s_o[4][32];
  const ulong q_base = (ulong(t) * ulong(kDory2AttnQHeads) + ulong(qh)) * ulong(kDory2AttnHeadDim);
  dory2_gqa_decode_blendq_sg32_core(
      a.q + q_base, a.k_cache, a.v_cache, a.page_table, a.out + q_base,
      qh / 3u, a.vattn, a.pos + t + 1u, tid, s_m, s_l, s_o);
}

// Grid: (24, B, 1), Block: (128, 1, 1).
kernel void k_dory2_gqa_attn_batched_blendq(
    constant Dory2GqaBatchedBlendqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint qh = tgid.x;
  const uint b = tgid.y;
  if (qh >= uint(kDory2AttnQHeads) || b >= a.B) return;

  const int sl = a.batch_slots[b];
  const uint seq_len = a.batch_pos[b] + 1u;
  device const int* slot_pt =
      (a.page_table != nullptr) ? (a.page_table + ulong(sl) * ulong(a.page_table_stride)) : nullptr;
  const ulong k_layer = ulong(a.kv_stride_toks) * kDory2Tq8KRowBytes;
  const ulong v_layer = ulong(a.kv_stride_toks) * kDory2Tq4VRowBytes;
  device const uchar* k_cache =
      reinterpret_cast<device const uchar*>(a.slot_kv_k_ptrs[sl]) + ulong(a.vattn) * k_layer;
  device const uchar* v_cache =
      reinterpret_cast<device const uchar*>(a.slot_kv_v_ptrs[sl]) + ulong(a.vattn) * v_layer;

  threadgroup float  s_m[4];
  threadgroup float  s_l[4];
  threadgroup float4 s_o[4][32];
  const ulong q_base = (ulong(b) * ulong(kDory2AttnQHeads) + ulong(qh)) * ulong(kDory2AttnHeadDim);
  dory2_gqa_decode_blendq_sg32_core(
      a.q + q_base, k_cache, v_cache, slot_pt, a.out + q_base,
      qh / 3u, a.vattn, seq_len, tid, s_m, s_l, s_o);
}

// Grid: (24, max_slice_len, n_slices), Block: (128, 1, 1).
kernel void k_dory2_gqa_decode_packed_blendq(
    constant Dory2GqaPackedBlendqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint qh = tgid.x;
  const uint t = tgid.y;
  const uint si = tgid.z;
  if (qh >= uint(kDory2AttnQHeads) || si >= a.n_slices) return;
  const Dory2PackedSliceMeta sl = a.slices[si];
  if (t >= sl.tok_len) return;

  device const int* slot_pt =
      (a.page_table != nullptr) ? (a.page_table + ulong(sl.slot) * ulong(a.page_table_stride)) : nullptr;
  const ulong k_layer = ulong(a.kv_stride_toks) * kDory2Tq8KRowBytes;
  const ulong v_layer = ulong(a.kv_stride_toks) * kDory2Tq4VRowBytes;
  device const uchar* k_cache =
      reinterpret_cast<device const uchar*>(a.slot_kv_k_ptrs[sl.slot]) + ulong(a.vattn) * k_layer;
  device const uchar* v_cache =
      reinterpret_cast<device const uchar*>(a.slot_kv_v_ptrs[sl.slot]) + ulong(a.vattn) * v_layer;

  threadgroup float  s_m[4];
  threadgroup float  s_l[4];
  threadgroup float4 s_o[4][32];
  const ulong q_base = (ulong(sl.tok_off + t) * ulong(kDory2AttnQHeads) + ulong(qh)) * ulong(kDory2AttnHeadDim);
  dory2_gqa_decode_blendq_sg32_core(
      a.q + q_base, k_cache, v_cache, slot_pt, a.out + q_base,
      qh / 3u, a.vattn, sl.start_pos + t + 1u, tid, s_m, s_l, s_o);
}

// Shared Hardware AMX simdgroup_half8x8 -> float8x8 FlashAttention-2 Prefill core for BlendQ KV.
// Rotates Q[48][128] once into sKV in registers, unpacks BN=32 TQ8 K & TQ4 V tiles into sK/sV
// in rotated space (zero per-token WHT!), runs AMX QK^T & PV, and applies ONE inverse
// strided FWHT-128 per output row in registers.
inline void dory2_gqa_prefill_fa2_blendq_core(
    device const float* q_slice,
    device const uchar* k_cache,
    device const uchar* v_cache,
    device const int*   page_table,
    device float*       out_slice,
    uint                T,
    uint                pos,
    uint                kvh,
    uint                t0,
    uint                vattn,
    uint                tid,
    uint                sg,
    uint                lane,
    threadgroup half*   sKV,
    threadgroup float   sS[6][8][32],
    threadgroup half    sP[6][8][32],
    bool                v_is_tq8 = false) {
  const uint g = sg >> 1u;              // 0..2 GQA head
  const uint m_half = sg & 1u;          // 0..1 (8 rows each)
  const uint qh = kvh * 3u + g;
  const uint q_t0 = t0 + (m_half << 3u);
  const uint salt = dory2_tq_fwht_kv_salt(int(vattn), int(kvh));

  threadgroup half* sK = sKV;
  threadgroup half* sV = sKV + 4096;

  // 1. Each simdgroup rotates its 8 Q rows via FWHT-128 and stages half4 into sKV.
  const uint d4 = lane << 2u;
#pragma unroll
  for (uint r = 0u; r < 8u; ++r) {
    const uint qt = q_t0 + r;
    float4 fv = float4(0.0f);
    if (qt < T) {
      const ulong q_off = (ulong(qt) * ulong(kDory2AttnQHeads) + ulong(qh)) * 128ul + ulong(d4);
      fv = *((device const float4*)(q_slice + q_off)) * kDory2InvSqrt128;
      dory2_tq_fwht128_simd32(fv, lane, false, salt);
    }
    *((threadgroup half4*)(sKV + (sg * 8u + r) * 128u + d4)) = half4(fv);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_half8x8 q_frag[16];
  threadgroup const half* q_sg = sKV + sg * (8u * 128u);
#pragma unroll
  for (uint d = 0u; d < 16u; ++d) {
    simdgroup_load(q_frag[d], q_sg + d * 8u, 128, ulong2(0, 0), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float m_max[8];
  float l_sum[8];
  float o_reg[8][4];
#pragma unroll
  for (uint r = 0u; r < 8u; ++r) {
    m_max[r] = -1e38f;
    l_sum[r] = 0.0f;
    o_reg[r][0] = 0.0f; o_reg[r][1] = 0.0f;
    o_reg[r][2] = 0.0f; o_reg[r][3] = 0.0f;
  }

  const uint max_q_pos = pos + min(t0 + 15u, T - 1u);
  const ulong k_head_off = ulong(kvh) * 128ul;
  const ulong k_sc_off = kDory2Tq8KScaleOff + ulong(kvh) * 2ul;
  const ulong v_row_bytes = v_is_tq8 ? kDory2Tq8KRowBytes : kDory2Tq4VRowBytes;
  const ulong v_head_off = v_is_tq8 ? k_head_off : (ulong(kvh) * 64ul);
  const ulong v_sc_off = (v_is_tq8 ? kDory2Tq8KScaleOff : kDory2Tq4VScaleOff) + ulong(kvh) * 2ul;

  for (uint kv0 = 0u; kv0 <= max_q_pos; kv0 += 32u) {
    // Coalesced unpack of BN=32 TQ8 K and TQ4 V rows into sK, sV (rotated space).
    for (uint idx = tid; idx < 32u * 32u; idx += 192u) {
      const uint r = idx >> 5u;         // 0..31
      const uint ld = idx & 31u;        // 0..31 (4 dims each)
      const uint kv_pos = kv0 + r;
      half4 kh4 = half4(0.0h);
      half4 vh4 = half4(0.0h);
      if (kv_pos <= max_q_pos) {
        const int phys = dory2_phys_tok(int(kv_pos), page_table);
        device const uchar* kr = k_cache + ulong(phys) * kDory2Tq8KRowBytes;
        const uint k_pk4 = ((device const uint*)(kr + k_head_off))[ld];
        const float k_sc = float(*reinterpret_cast<device const half*>(kr + k_sc_off));
        const char4 kc = as_type<char4>(k_pk4);
        kh4 = half4(float4(float(kc.x), float(kc.y), float(kc.z), float(kc.w)) * k_sc);

        device const uchar* vr = v_cache + ulong(phys) * v_row_bytes;
        const float v_sc = float(*reinterpret_cast<device const half*>(vr + v_sc_off));
        if (v_is_tq8) {
          const uint v_pk4 = ((device const uint*)(vr + v_head_off))[ld];
          const char4 vc = as_type<char4>(v_pk4);
          vh4 = half4(float4(float(vc.x), float(vc.y), float(vc.z), float(vc.w)) * v_sc);
        } else {
          const ushort v_pk = ((device const ushort*)(vr + v_head_off))[ld];
          vh4 = half4(
              dory2_tq4_centroid(v_pk & 15u) * v_sc,
              dory2_tq4_centroid((v_pk >> 4u) & 15u) * v_sc,
              dory2_tq4_centroid((v_pk >> 8u) & 15u) * v_sc,
              dory2_tq4_centroid((v_pk >> 12u) & 15u) * v_sc);
        }
      }
      ((threadgroup half4*)(sK + r * 128u))[ld] = kh4;
      ((threadgroup half4*)(sV + r * 128u))[ld] = vh4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. S[8, 32] = Q_rot[8, 128] @ K_rot[32, 128]^T via AMX.
    simdgroup_float8x8 s_tile[4];
#pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      s_tile[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
#pragma unroll
    for (uint d = 0u; d < 16u; ++d) {
#pragma unroll
      for (uint c = 0u; c < 4u; ++c) {
        simdgroup_half8x8 kf;
        simdgroup_load(kf, sK + (c * 8u) * 128u + d * 8u, 128, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s_tile[c], q_frag[d], kf, s_tile[c]);
      }
    }
#pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      simdgroup_store(s_tile[c], &sS[sg][0][0] + c * 8u, 32, ulong2(0, 0), false);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Causal online softmax across 32 KV tokens.
    float alpha[8];
    const uint kv_tok = kv0 + lane;
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const uint qt = q_t0 + r;
      const uint qpos = pos + qt;
      if (qt < T && kv0 <= qpos) {
        const bool ok = (kv_tok <= qpos && kv_tok <= max_q_pos);
        const float sv = ok ? sS[sg][r][lane] : -1e38f;
        const float rm = simd_max(sv);
        const float mn = max(m_max[r], rm);
        const float al = exp(m_max[r] - mn);
        const float pv = ok ? exp(sv - mn) : 0.0f;
        const float rs = simd_sum(pv);
        l_sum[r] = l_sum[r] * al + rs;
        m_max[r] = mn;
        alpha[r] = al;
        sP[sg][r][lane] = half(pv);
      } else {
        alpha[r] = 1.0f;
        sP[sg][r][lane] = 0.0h;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 4. dO_rot[8, 128] = P[8, 32] @ V_rot[32, 128] in 4 D-quarters via AMX.
    simdgroup_half8x8 p_frag[4];
#pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      simdgroup_load(p_frag[c], &sP[sg][0][0] + c * 8u, 32, ulong2(0, 0), false);
    }
#pragma unroll
    for (uint dq = 0u; dq < 4u; ++dq) {
      simdgroup_float8x8 do_tile[4];
#pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        do_tile[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
#pragma unroll
      for (uint c = 0u; c < 4u; ++c) {
#pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
          simdgroup_half8x8 vf;
          simdgroup_load(vf, sV + (c * 8u) * 128u + dq * 32u + j * 8u, 128, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(do_tile[j], p_frag[c], vf, do_tile[j]);
        }
      }
#pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        simdgroup_store(do_tile[j], &sS[sg][0][0] + j * 8u, 32, ulong2(0, 0), false);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        o_reg[r][dq] = fma(o_reg[r][dq], alpha[r], sS[sg][r][lane]);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 5. Normalize and apply ONE inverse strided FWHT-128 per row in registers.
#pragma unroll
  for (uint r = 0u; r < 8u; ++r) {
    const uint qt = q_t0 + r;
    if (qt < T) {
      const float inv = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
      float o_row[4] = {
          o_reg[r][0] * inv,
          o_reg[r][1] * inv,
          o_reg[r][2] * inv,
          o_reg[r][3] * inv,
      };
      dory2_tq_fwht128_simd32_strided(o_row, lane, true, salt);
      device float* dst = out_slice + (ulong(qt) * ulong(kDory2AttnQHeads) + ulong(qh)) * 128ul;
      dst[0u + lane] = o_row[0];
      dst[32u + lane] = o_row[1];
      dst[64u + lane] = o_row[2];
      dst[96u + lane] = o_row[3];
    }
  }
}

// Grid: (8, ceil(T / 16), 1), Block: (192, 1, 1).
kernel void k_dory2_gqa_prefill_fa2_blendq(
    constant Dory2GqaSingleBlendqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const uint kvh = tgid.x;
  const uint t0 = tgid.y * 16u;
  if (kvh >= uint(kDory2AttnKvHeads) || t0 >= a.T) return;

  threadgroup half  sKV[8192];
  threadgroup float sS[6][8][32];
  threadgroup half  sP[6][8][32];
  dory2_gqa_prefill_fa2_blendq_core(
      a.q, a.k_cache, a.v_cache, a.page_table, a.out,
      a.T, a.pos, kvh, t0, a.vattn, tid, sg, lane, sKV, sS, sP);
}

// Grid: (8, ceil(max_slice_len / 16), n_slices), Block: (192, 1, 1).
kernel void k_dory2_gqa_prefill_fa2_packed_blendq(
    constant Dory2GqaPackedBlendqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const uint kvh = tgid.x;
  const uint t0 = tgid.y * 16u;
  const uint si = tgid.z;
  if (kvh >= uint(kDory2AttnKvHeads) || si >= a.n_slices) return;
  const Dory2PackedSliceMeta sl = a.slices[si];
  if (t0 >= sl.tok_len) return;

  device const int* slot_pt =
      (a.page_table != nullptr) ? (a.page_table + ulong(sl.slot) * ulong(a.page_table_stride)) : nullptr;
  const ulong k_layer = ulong(a.kv_stride_toks) * kDory2Tq8KRowBytes;
  const ulong v_layer = ulong(a.kv_stride_toks) * kDory2Tq4VRowBytes;
  device const uchar* k_cache =
      reinterpret_cast<device const uchar*>(a.slot_kv_k_ptrs[sl.slot]) + ulong(a.vattn) * k_layer;
  device const uchar* v_cache =
      reinterpret_cast<device const uchar*>(a.slot_kv_v_ptrs[sl.slot]) + ulong(a.vattn) * v_layer;
  device const float* q_slice = a.q + ulong(sl.tok_off) * ulong(kDory2Hidden);
  device float* out_slice = a.out + ulong(sl.tok_off) * ulong(kDory2Hidden);

  threadgroup half  sKV[8192];
  threadgroup float sS[6][8][32];
  threadgroup half  sP[6][8][32];
  dory2_gqa_prefill_fa2_blendq_core(
      q_slice, k_cache, v_cache, slot_pt, out_slice,
      sl.tok_len, sl.start_pos, kvh, t0, a.vattn, tid, sg, lane, sKV, sS, sP, false);
}

// ---------------------------------------------------------------------------
// 7c. Dory 2.0 Full TQ8 KV Cache Entrypoints (K=FWHT-128 TQ8, V=FWHT-128 TQ8)
// ---------------------------------------------------------------------------

kernel void k_dory2_kv_append_tq8(
    constant Dory2KvAppendBlendqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const uint kvh = tgid.x;
  const uint t = tgid.y;
  if (kvh >= uint(kDory2AttnKvHeads) || t >= a.T) return;
  const ulong src_off = (ulong(t) * ulong(kDory2AttnKvHeads) + ulong(kvh)) * 128ul;
  const int phys = dory2_phys_tok(int(a.pos + t), a.page_table);
  device uchar* k_row = a.k_cache + ulong(phys) * kDory2Tq8KRowBytes;
  device uchar* v_row = a.v_cache + ulong(phys) * kDory2Tq8KRowBytes;
  dory2_blendq_quant_write_kv_head(
      a.k_in + src_off, a.v_in + src_off, k_row, v_row, kvh, a.vattn, lane, true);
}

kernel void k_dory2_kv_append_tq8_batched(
    constant Dory2KvAppendBlendqBatchedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const uint kvh = tgid.x;
  const uint b = tgid.y;
  if (kvh >= uint(kDory2AttnKvHeads) || b >= a.B) return;
  const int sl = a.batch_slots[b];
  const uint pos = a.batch_pos[b];
  device const int* slot_pt =
      (a.page_table != nullptr) ? (a.page_table + ulong(sl) * ulong(a.page_table_stride)) : nullptr;
  const int phys = dory2_phys_tok(int(pos), slot_pt);
  const ulong kv_layer = ulong(a.kv_stride_toks) * kDory2Tq8KRowBytes;
  device uchar* k_row = reinterpret_cast<device uchar*>(a.slot_kv_k_ptrs[sl]) +
                        ulong(a.vattn) * kv_layer + ulong(phys) * kDory2Tq8KRowBytes;
  device uchar* v_row = reinterpret_cast<device uchar*>(a.slot_kv_v_ptrs[sl]) +
                        ulong(a.vattn) * kv_layer + ulong(phys) * kDory2Tq8KRowBytes;
  const ulong src_off = (ulong(b) * ulong(kDory2AttnKvHeads) + ulong(kvh)) * 128ul;
  dory2_blendq_quant_write_kv_head(
      a.k_in + src_off, a.v_in + src_off, k_row, v_row, kvh, a.vattn, lane, true);
}

kernel void k_dory2_kv_append_tq8_packed(
    constant Dory2KvAppendBlendqPackedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const uint kvh = tgid.x;
  const uint t = tgid.y;
  const uint si = tgid.z;
  if (kvh >= uint(kDory2AttnKvHeads) || si >= a.n_slices) return;
  const Dory2PackedSliceMeta sl = a.slices[si];
  if (t >= sl.tok_len) return;
  device const int* slot_pt =
      (a.page_table != nullptr) ? (a.page_table + ulong(sl.slot) * ulong(a.page_table_stride)) : nullptr;
  const int phys = dory2_phys_tok(int(sl.start_pos + t), slot_pt);
  const ulong kv_layer = ulong(a.kv_stride_toks) * kDory2Tq8KRowBytes;
  device uchar* k_row = reinterpret_cast<device uchar*>(a.slot_kv_k_ptrs[sl.slot]) +
                        ulong(a.vattn) * kv_layer + ulong(phys) * kDory2Tq8KRowBytes;
  device uchar* v_row = reinterpret_cast<device uchar*>(a.slot_kv_v_ptrs[sl.slot]) +
                        ulong(a.vattn) * kv_layer + ulong(phys) * kDory2Tq8KRowBytes;
  const ulong src_off = (ulong(sl.tok_off + t) * ulong(kDory2AttnKvHeads) + ulong(kvh)) * 128ul;
  dory2_blendq_quant_write_kv_head(
      a.k_in + src_off, a.v_in + src_off, k_row, v_row, kvh, a.vattn, lane, true);
}

kernel void k_dory2_gqa_decode_fast_tq8(
    constant Dory2GqaSingleBlendqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint qh = tgid.x;
  const uint t = tgid.y;
  if (qh >= uint(kDory2AttnQHeads) || t >= a.T) return;
  threadgroup float  s_m[4];
  threadgroup float  s_l[4];
  threadgroup float4 s_o[4][32];
  const ulong q_base = (ulong(t) * ulong(kDory2AttnQHeads) + ulong(qh)) * ulong(kDory2AttnHeadDim);
  dory2_gqa_decode_blendq_sg32_core(
      a.q + q_base, a.k_cache, a.v_cache, a.page_table, a.out + q_base,
      qh / 3u, a.vattn, a.pos + t + 1u, tid, s_m, s_l, s_o, true);
}

kernel void k_dory2_gqa_attn_tq8(
    constant Dory2GqaSingleBlendqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint qh = tgid.x;
  const uint t = tgid.y;
  if (qh >= uint(kDory2AttnQHeads) || t >= a.T) return;
  threadgroup float  s_m[4];
  threadgroup float  s_l[4];
  threadgroup float4 s_o[4][32];
  const ulong q_base = (ulong(t) * ulong(kDory2AttnQHeads) + ulong(qh)) * ulong(kDory2AttnHeadDim);
  dory2_gqa_decode_blendq_sg32_core(
      a.q + q_base, a.k_cache, a.v_cache, a.page_table, a.out + q_base,
      qh / 3u, a.vattn, a.pos + t + 1u, tid, s_m, s_l, s_o, true);
}

kernel void k_dory2_gqa_attn_batched_tq8(
    constant Dory2GqaBatchedBlendqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint qh = tgid.x;
  const uint b = tgid.y;
  if (qh >= uint(kDory2AttnQHeads) || b >= a.B) return;
  const int sl = a.batch_slots[b];
  const uint seq_len = a.batch_pos[b] + 1u;
  device const int* slot_pt =
      (a.page_table != nullptr) ? (a.page_table + ulong(sl) * ulong(a.page_table_stride)) : nullptr;
  const ulong kv_layer = ulong(a.kv_stride_toks) * kDory2Tq8KRowBytes;
  device const uchar* k_cache =
      reinterpret_cast<device const uchar*>(a.slot_kv_k_ptrs[sl]) + ulong(a.vattn) * kv_layer;
  device const uchar* v_cache =
      reinterpret_cast<device const uchar*>(a.slot_kv_v_ptrs[sl]) + ulong(a.vattn) * kv_layer;
  threadgroup float  s_m[4];
  threadgroup float  s_l[4];
  threadgroup float4 s_o[4][32];
  const ulong q_base = (ulong(b) * ulong(kDory2AttnQHeads) + ulong(qh)) * ulong(kDory2AttnHeadDim);
  dory2_gqa_decode_blendq_sg32_core(
      a.q + q_base, k_cache, v_cache, slot_pt, a.out + q_base,
      qh / 3u, a.vattn, seq_len, tid, s_m, s_l, s_o, true);
}

kernel void k_dory2_gqa_decode_packed_tq8(
    constant Dory2GqaPackedBlendqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint qh = tgid.x;
  const uint t = tgid.y;
  const uint si = tgid.z;
  if (qh >= uint(kDory2AttnQHeads) || si >= a.n_slices) return;
  const Dory2PackedSliceMeta sl = a.slices[si];
  if (t >= sl.tok_len) return;
  device const int* slot_pt =
      (a.page_table != nullptr) ? (a.page_table + ulong(sl.slot) * ulong(a.page_table_stride)) : nullptr;
  const ulong kv_layer = ulong(a.kv_stride_toks) * kDory2Tq8KRowBytes;
  device const uchar* k_cache =
      reinterpret_cast<device const uchar*>(a.slot_kv_k_ptrs[sl.slot]) + ulong(a.vattn) * kv_layer;
  device const uchar* v_cache =
      reinterpret_cast<device const uchar*>(a.slot_kv_v_ptrs[sl.slot]) + ulong(a.vattn) * kv_layer;
  threadgroup float  s_m[4];
  threadgroup float  s_l[4];
  threadgroup float4 s_o[4][32];
  const ulong q_base = (ulong(sl.tok_off + t) * ulong(kDory2AttnQHeads) + ulong(qh)) * ulong(kDory2AttnHeadDim);
  dory2_gqa_decode_blendq_sg32_core(
      a.q + q_base, k_cache, v_cache, slot_pt, a.out + q_base,
      qh / 3u, a.vattn, sl.start_pos + t + 1u, tid, s_m, s_l, s_o, true);
}

kernel void k_dory2_gqa_prefill_fa2_tq8(
    constant Dory2GqaSingleBlendqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const uint kvh = tgid.x;
  const uint t0 = tgid.y * 16u;
  if (kvh >= uint(kDory2AttnKvHeads) || t0 >= a.T) return;
  threadgroup half  sKV[8192];
  threadgroup float sS[6][8][32];
  threadgroup half  sP[6][8][32];
  dory2_gqa_prefill_fa2_blendq_core(
      a.q, a.k_cache, a.v_cache, a.page_table, a.out,
      a.T, a.pos, kvh, t0, a.vattn, tid, sg, lane, sKV, sS, sP, true);
}

kernel void k_dory2_gqa_prefill_fa2_packed_tq8(
    constant Dory2GqaPackedBlendqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const uint kvh = tgid.x;
  const uint t0 = tgid.y * 16u;
  const uint si = tgid.z;
  if (kvh >= uint(kDory2AttnKvHeads) || si >= a.n_slices) return;
  const Dory2PackedSliceMeta sl = a.slices[si];
  if (t0 >= sl.tok_len) return;
  device const int* slot_pt =
      (a.page_table != nullptr) ? (a.page_table + ulong(sl.slot) * ulong(a.page_table_stride)) : nullptr;
  const ulong kv_layer = ulong(a.kv_stride_toks) * kDory2Tq8KRowBytes;
  device const uchar* k_cache =
      reinterpret_cast<device const uchar*>(a.slot_kv_k_ptrs[sl.slot]) + ulong(a.vattn) * kv_layer;
  device const uchar* v_cache =
      reinterpret_cast<device const uchar*>(a.slot_kv_v_ptrs[sl.slot]) + ulong(a.vattn) * kv_layer;
  device const float* q_slice = a.q + ulong(sl.tok_off) * ulong(kDory2Hidden);
  device float* out_slice = a.out + ulong(sl.tok_off) * ulong(kDory2Hidden);
  threadgroup half  sKV[8192];
  threadgroup float sS[6][8][32];
  threadgroup half  sP[6][8][32];
  dory2_gqa_prefill_fa2_blendq_core(
      q_slice, k_cache, v_cache, slot_pt, out_slice,
      sl.tok_len, sl.start_pos, kvh, t0, a.vattn, tid, sg, lane, sKV, sS, sP, true);
}

// ===========================================================================
// 8. ELR Loop Seam Entry & Adaptive-Delta State Update / Exit Kernels
// ===========================================================================

struct Dory2SeamEntryArgs {
  device const float* state;
  device const float* h_in;
  device const float* entry_norm;
  device const float* entry_gamma;
  device const float* entry_beta;
  device const float* input_mix;
  device float*       loop_input_out;
  device float*       cur_out;
  uint                M;
  uint                D;
  uint                depth;
  float               eps;
};

// Grid: (M, 1, 1), Block: (256, 1, 1).
kernel void k_dory2_seam_entry(
    constant Dory2SeamEntryArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint m = tgid.x;
  if (m >= a.M) return;
  threadgroup float s8[8];
  const ulong row = ulong(m) * ulong(a.D);

  float sq = 0.0f;
  for (uint j = tid; j < a.D; j += 256u) {
    const float li = a.state[row + ulong(j)] + a.h_in[row + ulong(j)];
    a.loop_input_out[row + ulong(j)] = li;
    if (a.depth == 0u) {
      a.cur_out[row + ulong(j)] = li;
    } else {
      sq = fma(li, li, sq);
    }
  }
  if (a.depth == 0u) return;

  const float total_sq = dory2_tg256_sum(sq, s8, tid);
  const float inv = rsqrt(total_sq / float(a.D) + a.eps);
  for (uint j = tid; j < a.D; j += 256u) {
    const float nrm = a.loop_input_out[row + ulong(j)] * inv * a.entry_norm[j];
    a.cur_out[row + ulong(j)] = fma(1.0f + a.entry_gamma[j], nrm,
                                    fma(a.input_mix[j], a.h_in[row + ulong(j)], a.entry_beta[j]));
  }
}

struct Dory2StateUpdateExitArgs {
  device float*       state;
  device const float* cur;
  device const float* update_proj;
  device const float* base_alpha_raw;
  device const float* exit_gate;
  uint                M;
  uint                D;
  uint                depth;
};

// Grid: (ceil(M * D / 256), 1, 1), Block: (256, 1, 1).
kernel void k_dory2_state_update_exit(
    constant Dory2StateUpdateExitArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint idx = tgid.x * 256u + tid;
  const uint total = a.M * a.D;
  if (idx >= total) return;
  const uint j = idx % a.D;
  const float st = a.state[idx];
  const float beta = dory2_sigmoid(a.update_proj[idx]) * dory2_softplus(a.base_alpha_raw[j]);
  const float new_state = fma(beta, a.cur[idx] - st, st);
  const float prior = (a.depth == 0u) ? 1.0f : 0.0f;
  a.state[idx] = fma(prior + a.exit_gate[j], new_state - st, st);
}

// ===========================================================================
// 9. Argmax, Row Gather & Calibration Hessian Accumulation Kernels
// ===========================================================================

struct Dory2ArgmaxArgs {
  device const float* logits;
  device int*         out_idx;
  uint                vocab;
};

// Grid: (M, 1, 1) (M=1 for single token, M=2..8 for batched verify), Block: (256, 1, 1).
kernel void k_dory2_argmax(
    constant Dory2ArgmaxArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tgid.x;
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  device const float* row_logits = a.logits + ulong(row) * ulong(a.vocab);

  float bv = -1e38f;
  int bi = 0;
  for (uint i = tid; i < a.vocab; i += 256u) {
    const float v = row_logits[i];
    if (i == tid || v > bv || (v == bv && int(i) < bi)) {
      bv = v;
      bi = int(i);
    }
  }
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_xor(bv, off);
    const int oi = simd_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  threadgroup float sv[8];
  threadgroup int si[8];
  if (lane == 0u) {
    sv[sg] = bv;
    si[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float gv = sv[0];
    int gi = si[0];
    for (uint s = 1u; s < 8u; ++s) {
      if (sv[s] > gv || (sv[s] == gv && si[s] < gi)) {
        gv = sv[s];
        gi = si[s];
      }
    }
    a.out_idx[row] = gi;
  }
}

struct Dory2GramArgs {
  device const float* x;
  device float*       out;
  uint                M;
  uint                K;
};

// Grid: (ceil(K / 256), 1, 1), Block: (256, 1, 1).
kernel void k_dory2_gram_diag(
    constant Dory2GramArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint k = tgid.x * 256u + tid;
  if (k >= a.K) return;
  float acc = 0.0f;
  for (uint m = 0u; m < a.M; ++m) {
    const float v = a.x[ulong(m) * ulong(a.K) + ulong(k)];
    acc = fma(v, v, acc);
  }
  a.out[k] = acc;
}

// Grid: (K / 128, 128, 1), Block: (128, 1, 1).
kernel void k_dory2_gram_block128(
    constant Dory2GramArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint blk = tgid.x;
  const uint i = tgid.y;
  const uint j = tid;
  const uint c0 = blk * 128u;
  if (c0 + i >= a.K || c0 + j >= a.K) return;

  float acc = 0.0f;
  for (uint m = 0u; m < a.M; ++m) {
    device const float* xm = a.x + ulong(m) * ulong(a.K) + ulong(c0);
    acc = fma(xm[i], xm[j], acc);
  }
  a.out[(ulong(blk) * 128ul + ulong(i)) * 128ul + ulong(j)] = acc;
}

struct Dory2GatherRowsF32Args {
  device const float* src;
  device const int*   row_indices;
  device float*       dst;
  uint                n_rows;
  uint                D;
};

// Grid: (n_rows, 1, 1), Block: (256, 1, 1).
kernel void k_dory2_gather_rows_f32(
    constant Dory2GatherRowsF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint r = tgid.x;
  if (r >= a.n_rows) return;
  const int src_row = a.row_indices[r];
  if (src_row < 0) return;
  device const float4* sp4 = (device const float4*)(a.src + ulong(uint(src_row)) * ulong(a.D));
  device float4* dp4 = (device float4*)(a.dst + ulong(r) * ulong(a.D));
  const uint n4 = a.D >> 2u;
  for (uint i = tid; i < n4; i += 256u) {
    dp4[i] = sp4[i];
  }
}

// ===========================================================================
// 10. Track 1 Overhaul: Pillar 1 (MR8 / AMX Verify + Fused LoRA-256 + Multi-Out),
//     Pillar 2 (Compact-WY32 Parallel GDP Scan), Fused GDP (T<=8),
//     Fused ReLU2+Prep, and Fast simdgroup_half8x8 Q8_0 Prefill GEMM
// ===========================================================================

inline float dory2_sdot16_f32(uint4 a, uint4 b) {
  const char4 a0 = as_type<char4>(a.x), b0 = as_type<char4>(b.x);
  const char4 a1 = as_type<char4>(a.y), b1 = as_type<char4>(b.y);
  const char4 a2 = as_type<char4>(a.z), b2 = as_type<char4>(b.z);
  const char4 a3 = as_type<char4>(a.w), b3 = as_type<char4>(b.w);
  return dot(float4(a0), float4(b0)) + dot(float4(a1), float4(b1)) +
         dot(float4(a2), float4(b2)) + dot(float4(a3), float4(b3));
}

// ---------------------------------------------------------------------------
// 10A. Fused Loop-Conditioner LoRA-256 (Q8_0 & BF16, M=1..8)
//      Both 1-launch (single-TG coalesced) and 2-launch (multi-TG 60-core saturated)
// ---------------------------------------------------------------------------

struct Dory2CondLora256Bf16Args {
  device const ushort* w_down_bf16;
  device const ushort* w_up_bf16;
  device const float*  adapter_gate;
  device const float*  x_in;
  device float*        x_hat_io;
  uint                 hidden;
  uint                 rank;
  uint                 batch;
};

// Single-launch coalesced BF16 LoRA-256 (M=1..8).
// Grid: (ceil(batch / 8), 1, 1), Block: (256, 1, 1) (8 simdgroups).
kernel void k_dory2_cond_lora256_mr8(
    constant Dory2CondLora256Bf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  (void)tid;
  const uint m_base = tgid.x * 8u;
  if (m_base >= a.batch) return;
  const uint m_cnt = min(8u, a.batch - m_base);
  const uint H = a.hidden;
  const uint R = a.rank;
  const uint n_vec_h = H >> 3u;
  const uint n_vec_r = R >> 3u;

  threadgroup float s_z[8][256];

  for (uint r = sg; r < R; r += 8u) {
    device const uint4* wd = (device const uint4*)(a.w_down_bf16 + ulong(r) * ulong(H));
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint v = lane; v < n_vec_h; v += 32u) {
      const uint4 p = wd[v];
      const float4 w0 = float4(
          dory2_bf16_to_f32(ushort(p.x & 0xFFFFu)), dory2_bf16_to_f32(ushort(p.x >> 16u)),
          dory2_bf16_to_f32(ushort(p.y & 0xFFFFu)), dory2_bf16_to_f32(ushort(p.y >> 16u)));
      const float4 w1 = float4(
          dory2_bf16_to_f32(ushort(p.z & 0xFFFFu)), dory2_bf16_to_f32(ushort(p.z >> 16u)),
          dory2_bf16_to_f32(ushort(p.w & 0xFFFFu)), dory2_bf16_to_f32(ushort(p.w >> 16u)));
      for (uint mi = 0u; mi < m_cnt; ++mi) {
        device const float4* xv = (device const float4*)(a.x_in + ulong(m_base + mi) * ulong(H));
        acc[mi] += dot(w0, xv[v * 2u]) + dot(w1, xv[v * 2u + 1u]);
      }
    }
    const float g = a.adapter_gate[r];
    for (uint mi = 0u; mi < m_cnt; ++mi) {
      const float s = simd_sum(acc[mi]);
      if (lane == 0u) s_z[mi][r] = s * g;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint j = sg; j < H; j += 8u) {
    device const uint4* wu = (device const uint4*)(a.w_up_bf16 + ulong(j) * ulong(R));
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint v = lane; v < n_vec_r; v += 32u) {
      const uint4 p = wu[v];
      const float4 w0 = float4(
          dory2_bf16_to_f32(ushort(p.x & 0xFFFFu)), dory2_bf16_to_f32(ushort(p.x >> 16u)),
          dory2_bf16_to_f32(ushort(p.y & 0xFFFFu)), dory2_bf16_to_f32(ushort(p.y >> 16u)));
      const float4 w1 = float4(
          dory2_bf16_to_f32(ushort(p.z & 0xFFFFu)), dory2_bf16_to_f32(ushort(p.z >> 16u)),
          dory2_bf16_to_f32(ushort(p.w & 0xFFFFu)), dory2_bf16_to_f32(ushort(p.w >> 16u)));
      const uint r0 = v << 3u;
      for (uint mi = 0u; mi < m_cnt; ++mi) {
        const float4 z0 = *((threadgroup const float4*)(&s_z[mi][r0]));
        const float4 z1 = *((threadgroup const float4*)(&s_z[mi][r0 + 4u]));
        acc[mi] += dot(w0, z0) + dot(w1, z1);
      }
    }
    for (uint mi = 0u; mi < m_cnt; ++mi) {
      const float s = simd_sum(acc[mi]);
      if (lane == 0u) a.x_hat_io[ulong(m_base + mi) * ulong(H) + ulong(j)] += s;
    }
  }
}

struct Dory2CondLora256Q8Args {
  device const uchar*  wd_qs;
  device const ushort* wd_d;
  device const uchar*  wu_qs;
  device const ushort* wu_d;
  device const float*  adapter_gate;
  device const float*  x_in;
  device float*        x_hat_io;
  uint                 hidden;
  uint                 rank;
  uint                 batch;
};

// Single-launch coalesced Q8_0 LoRA-256 (M=1..8, zero quant_x_q8_1, zero adapter_scale!).
// Grid: (ceil(batch / 8), 1, 1), Block: (256, 1, 1).
kernel void k_dory2_cond_lora256_q8_mr8(
    constant Dory2CondLora256Q8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  (void)tid;
  const uint m_base = tgid.x * 8u;
  if (m_base >= a.batch) return;
  const uint m_cnt = min(8u, a.batch - m_base);
  const uint H = a.hidden;
  const uint R = a.rank;
  const uint nblk_h = H >> 5u;
  const uint n16_h = H >> 4u;
  const uint nblk_r = R >> 5u;

  threadgroup float s_z[8][256];

  for (uint r = sg; r < R; r += 8u) {
    device const uint4* wq = (device const uint4*)(a.wd_qs + ulong(r) * ulong(H));
    device const ushort* wd = a.wd_d + ulong(r) * ulong(nblk_h);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = lane; i < n16_h; i += 32u) {
      const float sc = dory2_f16_to_f32(wd[i >> 1u]);
      const uint4 pk = wq[i];
      const float4 w0 = dory2_unpack_i8x4_f4(pk.x, sc);
      const float4 w1 = dory2_unpack_i8x4_f4(pk.y, sc);
      const float4 w2 = dory2_unpack_i8x4_f4(pk.z, sc);
      const float4 w3 = dory2_unpack_i8x4_f4(pk.w, sc);
      const uint x4_off = i << 2u;
      for (uint mi = 0u; mi < m_cnt; ++mi) {
        device const float4* xv = (device const float4*)(a.x_in + ulong(m_base + mi) * ulong(H)) + x4_off;
        acc[mi] += dot(w0, xv[0]) + dot(w1, xv[1]) + dot(w2, xv[2]) + dot(w3, xv[3]);
      }
    }
    const float g = a.adapter_gate[r];
    for (uint mi = 0u; mi < m_cnt; ++mi) {
      const float s = simd_sum(acc[mi]);
      if (lane == 0u) s_z[mi][r] = s * g;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // R=256 -> 32 lanes x 8 int8s (uint2) = full 256-col row in ONE coalesced load!
  const uint blk_lane = lane >> 2u;
  const uint z_off = lane << 3u;
  for (uint j = sg; j < H; j += 8u) {
    device const uint2* wq = (device const uint2*)(a.wu_qs + ulong(j) * ulong(R));
    const float sc = dory2_f16_to_f32(a.wu_d[ulong(j) * ulong(nblk_r) + ulong(blk_lane)]);
    const uint2 pk = wq[lane];
    const float4 w0 = dory2_unpack_i8x4_f4(pk.x, sc);
    const float4 w1 = dory2_unpack_i8x4_f4(pk.y, sc);
    for (uint mi = 0u; mi < m_cnt; ++mi) {
      const float4 z0 = *((threadgroup const float4*)(&s_z[mi][z_off]));
      const float4 z1 = *((threadgroup const float4*)(&s_z[mi][z_off + 4u]));
      const float s = simd_sum(dot(w0, z0) + dot(w1, z1));
      if (lane == 0u) a.x_hat_io[ulong(m_base + mi) * ulong(H) + ulong(j)] += s;
    }
  }
}

struct Dory2GatedResRmsNormAffineQ8Args {
  device float*       x;
  device const float* y;
  device const float* gate;
  device const float* next_w;
  device const float* next_gamma;
  device const float* next_beta;
  device float*       out_x_hat;
  device char*        out_q8;
  device float*       out_d;
  uint                M;
  uint                D;
  float               eps;
};

// Fused GatedResidual + RMSNorm + Affine + Q8_1 block-32 quantizer (writes BOTH out_x_hat AND Q8_1!).
// Eliminates redundant quant_x_q8_1 and 256x re-quantization in LoRA down_proj with 0-ULP parity!
// Grid: (M, 1, 1), Block: (256, 1, 1).
kernel void k_dory2_gated_residual_rmsnorm_affine_q8(
    constant Dory2GatedResRmsNormAffineQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint m = tgid.x;
  if (m >= a.M) return;
  threadgroup float s8[8];
  threadgroup float s_v[3072];  // 12,288 B: avoids device-memory hazard & DRAM re-read!
  device float* xm = a.x + ulong(m) * ulong(a.D);
  device const float* ym = a.y + ulong(m) * ulong(a.D);
  device float* om = a.out_x_hat + ulong(m) * ulong(a.D);
  device char* qm = a.out_q8 + ulong(m) * ulong(a.D);
  const uint nblk = a.D >> 5u;
  device float* dm = a.out_d + ulong(m) * ulong(nblk);

  float sq = 0.0f;
  for (uint j = tid; j < a.D; j += 256u) {
    const float v = fma(1.0f + a.gate[j], ym[j], xm[j]);
    xm[j] = v;
    s_v[j] = v;
    sq = fma(v, v, sq);
  }
  const float total_sq = dory2_tg256_sum(sq, s8, tid);
  const float inv = rsqrt(total_sq / float(a.D) + a.eps);

  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  for (uint b = sg; b < nblk; b += 8u) {
    const uint j = (b << 5u) + lane;
    const float nrm = s_v[j] * inv * a.next_w[j];
    const float xh = fma(1.0f + a.next_gamma[j], nrm, a.next_beta[j]);
    om[j] = xh;
    const float amax = simd_max(fabs(xh));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    qm[j] = char(clamp(int(rint(xh * inv_d)), -127, 127));
    if (lane == 0u) dm[b] = d;
  }
}

struct Dory2RmsNormAffineModQ8Args {
  device const float* x;
  device const float* w;
  device const float* gamma;
  device const float* beta;
  device float*       out_x_hat;
  device char*        out_q8;
  device float*       out_d;
  uint                M;
  uint                D;
  float               eps;
};

// Fused RMSNorm + Affine + Q8_1 block-32 quantizer (for first conditioned layer l=14 / l=38).
// Grid: (M, 1, 1), Block: (256, 1, 1).
kernel void k_dory2_rmsnorm_affine_mod_q8(
    constant Dory2RmsNormAffineModQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint m = tgid.x;
  if (m >= a.M) return;
  threadgroup float s8[8];
  device const float* xm = a.x + ulong(m) * ulong(a.D);
  device float* om = a.out_x_hat + ulong(m) * ulong(a.D);
  device char* qm = a.out_q8 + ulong(m) * ulong(a.D);
  const uint nblk = a.D >> 5u;
  device float* dm = a.out_d + ulong(m) * ulong(nblk);

  float sq = 0.0f;
  for (uint j = tid; j < a.D; j += 256u) {
    const float v = xm[j];
    sq = fma(v, v, sq);
  }
  const float total_sq = dory2_tg256_sum(sq, s8, tid);
  const float inv = rsqrt(total_sq / float(a.D) + a.eps);

  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  for (uint b = sg; b < nblk; b += 8u) {
    const uint j = (b << 5u) + lane;
    const float nrm = xm[j] * inv * a.w[j];
    const float xh = fma(1.0f + a.gamma[j], nrm, a.beta[j]);
    om[j] = xh;
    const float amax = simd_max(fabs(xh));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    qm[j] = char(clamp(int(rint(xh * inv_d)), -127, 127));
    if (lane == 0u) dm[b] = d;
  }
}

struct Dory2CondLoraDownQ8Args {
  device const uchar*  wd_qs;
  device const ushort* wd_d;
  device const float*  adapter_gate;
  device const char*   x_qs;
  device const float*  x_d;
  device float*        adapter_out;
  uint                 hidden;
  uint                 rank;
  uint                 batch;
};

// Lean M=1 60-core-saturated Q8_0 LoRA down_proj + adapter_gate reading pre-quantized Q8_1!
// Zero redundant quantization, 0-ULP bit-exact with quant_x_q8_1 + gemv_q8_0_soa + adapter_scale!
// Grid: (ceil(rank / 4), 1, 1), Block: (128, 1, 1).
kernel void k_dory2_cond_lora_down_scale_q8_m1(
    constant Dory2CondLoraDownQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint r = tgid.x * 4u + sg;
  if (r >= a.rank) return;
  const uint H = a.hidden;
  const uint nblk_h = H >> 5u;
  const uint n16_h = H >> 4u;

  device const uint4* wq = (device const uint4*)(a.wd_qs + ulong(r) * ulong(H));
  device const ushort* wd = a.wd_d + ulong(r) * ulong(nblk_h);
  device const uint4* x4 = (device const uint4*)a.x_qs;
  device const float* xd = a.x_d;
  float acc = 0.0f;
  for (uint i = lane; i < n16_h; i += 32u) {
    const uint b = i >> 1u;
    acc = fma(dory2_f16_to_f32(wd[b]) * xd[b], dory2_sdot16_f32(wq[i], x4[i]), acc);
  }
  const float s = simd_sum(acc);
  if (lane == 0u) a.adapter_out[r] = s * a.adapter_gate[r];
}

struct Dory2CondLoraUpQ8Args {
  device const uchar*  wu_qs;
  device const ushort* wu_d;
  device const float*  adapter_in;
  device float*        x_hat_io;
  uint                 hidden;
  uint                 rank;
  uint                 batch;
};

// Lean M=1 60-core-saturated Q8_0 LoRA up_proj + residual add (zero register bloat, 320 B TG mem!).
// Grid: (ceil(hidden / 16), 1, 1), Block: (128, 1, 1).
kernel void k_dory2_cond_lora_up_add_q8_m1(
    constant Dory2CondLoraUpQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint j_base = tgid.x * 16u;
  if (j_base >= a.hidden) return;
  const uint R = a.rank;
  const uint nblk_r = R >> 5u;
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;

  threadgroup uint  s_z_q8_u[64];  // 256 B
  threadgroup float s_z_d[8];      //  32 B
  threadgroup char* s_z_q8 = (threadgroup char*)(&s_z_q8_u[0]);
  for (uint bl = sg; bl < nblk_r; bl += 4u) {
    const uint col = (bl << 5u) + lane;
    const float y0 = a.adapter_in[col];
    const float amax = simd_max(fabs(y0));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    s_z_q8[col] = char(clamp(int(rint(y0 * inv_d)), -127, 127));
    if (lane == 0u) s_z_d[bl] = d;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n16_r = R >> 4u;
  const bool active = (lane < n16_r);
  const uint bl = lane >> 1u;
  const uint4 xv = active ? ((threadgroup const uint4*)(&s_z_q8_u[0]))[lane] : uint4(0u);
  const float xdv = active ? s_z_d[bl] : 0.0f;
  for (uint rl = 0u; rl < 4u; ++rl) {
    const uint j = j_base + sg * 4u + rl;
    if (j >= a.hidden) break;
    float contrib = 0.0f;
    if (active) {
      device const uint4* wq = (device const uint4*)(a.wu_qs + ulong(j) * ulong(R));
      const float wdv = dory2_f16_to_f32(a.wu_d[ulong(j) * ulong(nblk_r) + ulong(bl)]);
      contrib = fma(wdv * xdv, dory2_sdot16_f32(wq[lane], xv), 0.0f);
    }
    const float s = simd_sum(contrib);
    if (lane == 0u) a.x_hat_io[j] += s;
  }
}

// Zero-spill unrolled M=2..8 Q8_0 LoRA down_proj + adapter_gate reading pre-quantized Q8_1!
// Grid: (ceil(rank / 4), ceil(batch / 8), 1), Block: (128, 1, 1).
kernel void k_dory2_cond_lora_down_scale_q8_mr8(
    constant Dory2CondLoraDownQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint r = tgid.x * 4u + sg;
  const uint m_base = tgid.y * 8u;
  if (r >= a.rank || m_base >= a.batch) return;
  const uint m_cnt = min(8u, a.batch - m_base);
  const uint H = a.hidden;
  const uint nblk_h = H >> 5u;
  const uint n16_h = H >> 4u;

  device const uint4* wq = (device const uint4*)(a.wd_qs + ulong(r) * ulong(H));
  device const ushort* wd = a.wd_d + ulong(r) * ulong(nblk_h);
  const float g = a.adapter_gate[r];

  const uint m0 = m_base;
  const uint m1 = min(m_base + 1u, a.batch - 1u);
  const uint m2 = min(m_base + 2u, a.batch - 1u);
  const uint m3 = min(m_base + 3u, a.batch - 1u);
  device const uint4* x0 = (device const uint4*)(a.x_qs + ulong(m0) * ulong(H));
  device const uint4* x1 = (device const uint4*)(a.x_qs + ulong(m1) * ulong(H));
  device const uint4* x2 = (device const uint4*)(a.x_qs + ulong(m2) * ulong(H));
  device const uint4* x3 = (device const uint4*)(a.x_qs + ulong(m3) * ulong(H));
  device const float* d0 = a.x_d + ulong(m0) * ulong(nblk_h);
  device const float* d1 = a.x_d + ulong(m1) * ulong(nblk_h);
  device const float* d2 = a.x_d + ulong(m2) * ulong(nblk_h);
  device const float* d3 = a.x_d + ulong(m3) * ulong(nblk_h);

  if (m_cnt <= 4u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lane; i < n16_h; i += 32u) {
      const uint b = i >> 1u;
      const float wdv = dory2_f16_to_f32(wd[b]);
      const uint4 wv = wq[i];
      a0 = fma(wdv * d0[b], dory2_sdot16_f32(wv, x0[i]), a0);
      a1 = fma(wdv * d1[b], dory2_sdot16_f32(wv, x1[i]), a1);
      a2 = fma(wdv * d2[b], dory2_sdot16_f32(wv, x2[i]), a2);
      a3 = fma(wdv * d3[b], dory2_sdot16_f32(wv, x3[i]), a3);
    }
    a0 = simd_sum(a0) * g; a1 = simd_sum(a1) * g; a2 = simd_sum(a2) * g; a3 = simd_sum(a3) * g;
    if (lane == 0u) {
      a.adapter_out[ulong(m_base + 0u) * ulong(a.rank) + ulong(r)] = a0;
      if (1u < m_cnt) a.adapter_out[ulong(m_base + 1u) * ulong(a.rank) + ulong(r)] = a1;
      if (2u < m_cnt) a.adapter_out[ulong(m_base + 2u) * ulong(a.rank) + ulong(r)] = a2;
      if (3u < m_cnt) a.adapter_out[ulong(m_base + 3u) * ulong(a.rank) + ulong(r)] = a3;
    }
    return;
  }

  const uint m4 = min(m_base + 4u, a.batch - 1u);
  const uint m5 = min(m_base + 5u, a.batch - 1u);
  const uint m6 = min(m_base + 6u, a.batch - 1u);
  const uint m7 = min(m_base + 7u, a.batch - 1u);
  device const uint4* x4 = (device const uint4*)(a.x_qs + ulong(m4) * ulong(H));
  device const uint4* x5 = (device const uint4*)(a.x_qs + ulong(m5) * ulong(H));
  device const uint4* x6 = (device const uint4*)(a.x_qs + ulong(m6) * ulong(H));
  device const uint4* x7 = (device const uint4*)(a.x_qs + ulong(m7) * ulong(H));
  device const float* d4 = a.x_d + ulong(m4) * ulong(nblk_h);
  device const float* d5 = a.x_d + ulong(m5) * ulong(nblk_h);
  device const float* d6 = a.x_d + ulong(m6) * ulong(nblk_h);
  device const float* d7 = a.x_d + ulong(m7) * ulong(nblk_h);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (uint i = lane; i < n16_h; i += 32u) {
    const uint b = i >> 1u;
    const float wdv = dory2_f16_to_f32(wd[b]);
    const uint4 wv = wq[i];
    a0 = fma(wdv * d0[b], dory2_sdot16_f32(wv, x0[i]), a0);
    a1 = fma(wdv * d1[b], dory2_sdot16_f32(wv, x1[i]), a1);
    a2 = fma(wdv * d2[b], dory2_sdot16_f32(wv, x2[i]), a2);
    a3 = fma(wdv * d3[b], dory2_sdot16_f32(wv, x3[i]), a3);
    a4 = fma(wdv * d4[b], dory2_sdot16_f32(wv, x4[i]), a4);
    a5 = fma(wdv * d5[b], dory2_sdot16_f32(wv, x5[i]), a5);
    a6 = fma(wdv * d6[b], dory2_sdot16_f32(wv, x6[i]), a6);
    a7 = fma(wdv * d7[b], dory2_sdot16_f32(wv, x7[i]), a7);
  }
  const float vals[8] = {
      simd_sum(a0) * g, simd_sum(a1) * g, simd_sum(a2) * g, simd_sum(a3) * g,
      simd_sum(a4) * g, simd_sum(a5) * g, simd_sum(a6) * g, simd_sum(a7) * g};
  if (lane == 0u) {
    for (uint mi = 0u; mi < m_cnt; ++mi) {
      a.adapter_out[ulong(m_base + mi) * ulong(a.rank) + ulong(r)] = vals[mi];
    }
  }
}

// Multi-TG 60-core-saturated Q8_0 LoRA up_proj + residual add (M=1..8, 4 rows/sg = 16 rows/TG -> 192 TGs!).
// Stages Q8_1-quantized adapter_in in 2.25 KiB TG memory (0 ULP parity with quant_x_q8_1 + gemv_q8_0_soa!).
// Grid: (ceil(hidden / 16), ceil(batch / 8), 1), Block: (128, 1, 1).
kernel void k_dory2_cond_lora_up_add_q8_mr8(
    constant Dory2CondLoraUpQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint m_base = tgid.y * 8u;
  const uint j_base = tgid.x * 16u;
  if (j_base >= a.hidden || m_base >= a.batch) return;
  const uint m_cnt = min(8u, a.batch - m_base);
  const uint R = a.rank;
  const uint nblk_r = R >> 5u;
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;

  threadgroup uint  s_z_q8_u[8][64];  // 2,048 B (16B-aligned storage for char[8][256])
  threadgroup float s_z_d[8][8];      //   256 B
  threadgroup char* s_z_q8 = (threadgroup char*)(&s_z_q8_u[0][0]);
  const uint total_blks = m_cnt * nblk_r;
  for (uint gb = sg; gb < total_blks; gb += 4u) {
    const uint mi = gb / nblk_r;
    const uint bl = gb % nblk_r;
    const uint col = (bl << 5u) + lane;
    const float y0 = a.adapter_in[ulong(m_base + mi) * ulong(R) + ulong(col)];
    const float amax = simd_max(fabs(y0));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    s_z_q8[mi * 256u + col] = char(clamp(int(rint(y0 * inv_d)), -127, 127));
    if (lane == 0u) s_z_d[mi][bl] = d;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n16_r = R >> 4u;  // 16
  const bool active = (lane < n16_r);
  const uint bl = lane >> 1u;
  for (uint rl = 0u; rl < 4u; ++rl) {
    const uint j = j_base + sg * 4u + rl;
    if (j >= a.hidden) break;
    uint4 wv = uint4(0u);
    float wdv = 0.0f;
    if (active) {
      device const uint4* wq = (device const uint4*)(a.wu_qs + ulong(j) * ulong(R));
      wv = wq[lane];
      wdv = dory2_f16_to_f32(a.wu_d[ulong(j) * ulong(nblk_r) + ulong(bl)]);
    }
    for (uint mi = 0u; mi < m_cnt; ++mi) {
      float contrib = 0.0f;
      if (active) {
        const uint4 xv = ((threadgroup const uint4*)(&s_z_q8_u[mi][0]))[lane];
        contrib = fma(wdv * s_z_d[mi][bl], dory2_sdot16_f32(wv, xv), 0.0f);
      }
      const float s = simd_sum(contrib);
      if (lane == 0u) a.x_hat_io[ulong(m_base + mi) * ulong(a.hidden) + ulong(j)] += s;
    }
  }
}

struct Dory2AdapterScaleQuantQ8Args {
  device const float* x_f32;
  device const float* adapter_gate;
  device char*        x_q8;
  device float*       x_d;
  uint                M;
  uint                K;
};

// Fused adapter_gate scale + Q8_1 block-32 quantizer (eliminates k_adapter_scale in prefill!).
// Grid: (ceil((K / 32) / 8), M, 1), Block: (256, 1, 1).
kernel void k_dory2_adapter_scale_quant_q8_1(
    constant Dory2AdapterScaleQuantQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint nblk = a.K >> 5u;
  const uint b = tgid.x * 8u + sg;
  const uint m = tgid.y;
  if (m >= a.M || b >= nblk) return;

  const uint col = (b << 5u) + lane;
  const ulong base = ulong(m) * ulong(a.K) + ulong(col);
  const float y0 = a.x_f32[base] * a.adapter_gate[col];
  const float amax = simd_max(fabs(y0));
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  a.x_q8[base] = char(clamp(int(rint(y0 * inv_d)), -127, 127));
  if (lane == 0u) {
    a.x_d[ulong(m) * ulong(nblk) + ulong(b)] = d;
  }
}

// ---------------------------------------------------------------------------
// 10B. Multi-Output Shared-Input GEMV (M=1) & Hardware AMX Verify (M=2..8)
//      Unpacked INT8 (1..4 matrices), Q8_0 SOA (1..4 matrices), BF16 (1..2 matrices)
// ---------------------------------------------------------------------------

struct Dory2I8MultiOutArgs {
  device const char*   w_i8[4];
  device const float*  s_eff[4];
  device const float*  bias[4];
  device float*        y[4];
  uint                 rows[4];
  uint                 out_stride[4];
  uint                 col_offset[4];
  uint                 tg_prefix[5];
  device const char*   x_q8;
  device const float2* x_ds;
  uint                 n_mats;
  uint                 K_pad;
  uint                 batch;
  uint                 add_mode;
};

// Lean M=1 multi-output (1..4 shared-input matrices, e.g. GDP v+k+q+z) unpacked-INT8 GEMV!
// Minimal register footprint (only acc0, acc1) -> max occupancy on Apple9/Apple10!
// Grid: (tg_prefix[n_mats], 1, 1), Block: (128, 1, 1).
kernel void k_dory2_gemv_i8_quad(
    constant Dory2I8MultiOutArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  uint mi_mat = 0u;
  const uint gx = tgid.x;
  if (a.n_mats > 1u && gx >= a.tg_prefix[1]) mi_mat = 1u;
  if (a.n_mats > 2u && gx >= a.tg_prefix[2]) mi_mat = 2u;
  if (a.n_mats > 3u && gx >= a.tg_prefix[3]) mi_mat = 3u;
  const uint local_tgx = gx - a.tg_prefix[mi_mat];
  const uint rows = a.rows[mi_mat];
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint r0 = local_tgx * 8u + (sg << 1u);
  if (r0 >= rows) return;
  const bool has1 = (r0 + 1u < rows);

  const uint n_ksup = a.K_pad >> 7u;
  device const char* wm = a.w_i8[mi_mat];
  device const uint4* w0 = (device const uint4*)(wm + ulong(r0) * ulong(a.K_pad));
  device const uint4* w1 = has1 ? (device const uint4*)(wm + ulong(r0 + 1u) * ulong(a.K_pad)) : w0;
  device const uint4* x4 = (device const uint4*)a.x_q8;
  device const float2* xm_ds = a.x_ds;

  const uint sub = lane & 7u;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint ks = lane >> 3u; ks < n_ksup; ks += 4u) {
    const uint idx = (ks << 3u) + sub;
    const float d = xm_ds[ks].x;
    const uint4 xv = x4[idx];
    acc0 = fma(d, dory2_sdot16_f32(w0[idx], xv), acc0);
    if (has1) acc1 = fma(d, dory2_sdot16_f32(w1[idx], xv), acc1);
  }
  acc0 = simd_sum(acc0);
  if (has1) acc1 = simd_sum(acc1);
  if (lane == 0u) {
    device float* dst0 = a.y[mi_mat] + ulong(a.col_offset[mi_mat] + r0);
    device const float* se = a.s_eff[mi_mat];
    device const float* bi = a.bias[mi_mat];
    const float v0 = fma(se[r0], acc0, (bi != nullptr) ? bi[r0] : 0.0f);
    dst0[0] = (a.add_mode != 0u) ? (dst0[0] + v0) : v0;
    if (has1) {
      const float v1 = fma(se[r0 + 1u], acc1, (bi != nullptr) ? bi[r0 + 1u] : 0.0f);
      dst0[1] = (a.add_mode != 0u) ? (dst0[1] + v1) : v1;
    }
  }
}

// Zero-spill unrolled M=2..8 multi-output unpacked-INT8 MR8 GEMV (2 rows/sg = 8 rows/TG, 2x X-reuse!).
// Explicit scalar registers for M<=4 (default self-spec verify!) + exact 1x weight read across all M<=8.
// 0-ULP bit-exact with M=1 k_dory2_gemv_i8 for 100% lossless Self-Spec verification!
// Grid: (tg_prefix[n_mats], ceil(batch / 8), 1), Block: (128, 1, 1).
kernel void k_dory2_gemv_i8_mr8_quad(
    constant Dory2I8MultiOutArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  uint mi_mat = 0u;
  const uint gx = tgid.x;
  if (a.n_mats > 1u && gx >= a.tg_prefix[1]) mi_mat = 1u;
  if (a.n_mats > 2u && gx >= a.tg_prefix[2]) mi_mat = 2u;
  if (a.n_mats > 3u && gx >= a.tg_prefix[3]) mi_mat = 3u;
  const uint local_tgx = gx - a.tg_prefix[mi_mat];
  const uint rows = a.rows[mi_mat];
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint r0 = local_tgx * 8u + (sg << 1u);
  const uint m_base = tgid.y * 8u;
  if (r0 >= rows || m_base >= a.batch) return;
  const uint m_cnt = min(8u, a.batch - m_base);
  const bool has1 = (r0 + 1u < rows);

  const uint n_ksup = a.K_pad >> 7u;
  device const char* wm = a.w_i8[mi_mat];
  device const uint4* w0 = (device const uint4*)(wm + ulong(r0) * ulong(a.K_pad));
  device const uint4* w1 = has1 ? (device const uint4*)(wm + ulong(r0 + 1u) * ulong(a.K_pad)) : w0;
  const uint sub = lane & 7u;
  const uint stride = (a.out_stride[mi_mat] > 0u) ? a.out_stride[mi_mat] : rows;
  device const float* se = a.s_eff[mi_mat];
  device const float* bi = a.bias[mi_mat];
  const float se0 = se[r0];
  const float se1 = has1 ? se[r0 + 1u] : 0.0f;
  const float bv0 = (bi != nullptr) ? bi[r0] : 0.0f;
  const float bv1 = (has1 && bi != nullptr) ? bi[r0 + 1u] : 0.0f;

  const uint m0 = m_base;
  const uint m1 = min(m_base + 1u, a.batch - 1u);
  const uint m2 = min(m_base + 2u, a.batch - 1u);
  const uint m3 = min(m_base + 3u, a.batch - 1u);
  device const uint4* x0 = (device const uint4*)(a.x_q8 + ulong(m0) * ulong(a.K_pad));
  device const uint4* x1 = (device const uint4*)(a.x_q8 + ulong(m1) * ulong(a.K_pad));
  device const uint4* x2 = (device const uint4*)(a.x_q8 + ulong(m2) * ulong(a.K_pad));
  device const uint4* x3 = (device const uint4*)(a.x_q8 + ulong(m3) * ulong(a.K_pad));
  device const float2* ds0 = a.x_ds + ulong(m0) * ulong(n_ksup);
  device const float2* ds1 = a.x_ds + ulong(m1) * ulong(n_ksup);
  device const float2* ds2 = a.x_ds + ulong(m2) * ulong(n_ksup);
  device const float2* ds3 = a.x_ds + ulong(m3) * ulong(n_ksup);

  if (m_cnt <= 4u) {
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    for (uint ks = lane >> 3u; ks < n_ksup; ks += 4u) {
      const uint idx = (ks << 3u) + sub;
      const uint4 wv0 = w0[idx];
      const uint4 xv0 = x0[idx]; const float d0 = ds0[ks].x;
      const uint4 xv1 = x1[idx]; const float d1 = ds1[ks].x;
      const uint4 xv2 = x2[idx]; const float d2 = ds2[ks].x;
      const uint4 xv3 = x3[idx]; const float d3 = ds3[ks].x;
      a0_0 = fma(d0, dory2_sdot16_f32(wv0, xv0), a0_0);
      a0_1 = fma(d1, dory2_sdot16_f32(wv0, xv1), a0_1);
      a0_2 = fma(d2, dory2_sdot16_f32(wv0, xv2), a0_2);
      a0_3 = fma(d3, dory2_sdot16_f32(wv0, xv3), a0_3);
      if (has1) {
        const uint4 wv1 = w1[idx];
        a1_0 = fma(d0, dory2_sdot16_f32(wv1, xv0), a1_0);
        a1_1 = fma(d1, dory2_sdot16_f32(wv1, xv1), a1_1);
        a1_2 = fma(d2, dory2_sdot16_f32(wv1, xv2), a1_2);
        a1_3 = fma(d3, dory2_sdot16_f32(wv1, xv3), a1_3);
      }
    }
    const float v0[4] = {
        fma(se0, simd_sum(a0_0), bv0), fma(se0, simd_sum(a0_1), bv0),
        fma(se0, simd_sum(a0_2), bv0), fma(se0, simd_sum(a0_3), bv0)};
    const float v1[4] = {
        has1 ? fma(se1, simd_sum(a1_0), bv1) : 0.0f,
        has1 ? fma(se1, simd_sum(a1_1), bv1) : 0.0f,
        has1 ? fma(se1, simd_sum(a1_2), bv1) : 0.0f,
        has1 ? fma(se1, simd_sum(a1_3), bv1) : 0.0f};
    if (lane == 0u) {
      for (uint mi = 0u; mi < m_cnt; ++mi) {
        device float* dst0 = a.y[mi_mat] + ulong(m_base + mi) * ulong(stride) + ulong(a.col_offset[mi_mat] + r0);
        dst0[0] = (a.add_mode != 0u) ? (dst0[0] + v0[mi]) : v0[mi];
        if (has1) dst0[1] = (a.add_mode != 0u) ? (dst0[1] + v1[mi]) : v1[mi];
      }
    }
    return;
  }

  // M=5..8: compute 2 rows sequentially per weight-cached pass (8 scalar accs/row -> ZERO spills!).
  const uint m4 = min(m_base + 4u, a.batch - 1u);
  const uint m5 = min(m_base + 5u, a.batch - 1u);
  const uint m6 = min(m_base + 6u, a.batch - 1u);
  const uint m7 = min(m_base + 7u, a.batch - 1u);
  device const uint4* x4 = (device const uint4*)(a.x_q8 + ulong(m4) * ulong(a.K_pad));
  device const uint4* x5 = (device const uint4*)(a.x_q8 + ulong(m5) * ulong(a.K_pad));
  device const uint4* x6 = (device const uint4*)(a.x_q8 + ulong(m6) * ulong(a.K_pad));
  device const uint4* x7 = (device const uint4*)(a.x_q8 + ulong(m7) * ulong(a.K_pad));
  device const float2* ds4 = a.x_ds + ulong(m4) * ulong(n_ksup);
  device const float2* ds5 = a.x_ds + ulong(m5) * ulong(n_ksup);
  device const float2* ds6 = a.x_ds + ulong(m6) * ulong(n_ksup);
  device const float2* ds7 = a.x_ds + ulong(m7) * ulong(n_ksup);

  for (uint rl = 0u; rl < 2u; ++rl) {
    if (rl == 1u && !has1) break;
    const uint r = r0 + rl;
    device const uint4* wr = (rl == 0u) ? w0 : w1;
    const float ser = (rl == 0u) ? se0 : se1;
    const float bvr = (rl == 0u) ? bv0 : bv1;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint ks = lane >> 3u; ks < n_ksup; ks += 4u) {
      const uint idx = (ks << 3u) + sub;
      const uint4 wv = wr[idx];
      a0 = fma(ds0[ks].x, dory2_sdot16_f32(wv, x0[idx]), a0);
      a1 = fma(ds1[ks].x, dory2_sdot16_f32(wv, x1[idx]), a1);
      a2 = fma(ds2[ks].x, dory2_sdot16_f32(wv, x2[idx]), a2);
      a3 = fma(ds3[ks].x, dory2_sdot16_f32(wv, x3[idx]), a3);
      a4 = fma(ds4[ks].x, dory2_sdot16_f32(wv, x4[idx]), a4);
      if (m_cnt > 5u) a5 = fma(ds5[ks].x, dory2_sdot16_f32(wv, x5[idx]), a5);
      if (m_cnt > 6u) a6 = fma(ds6[ks].x, dory2_sdot16_f32(wv, x6[idx]), a6);
      if (m_cnt > 7u) a7 = fma(ds7[ks].x, dory2_sdot16_f32(wv, x7[idx]), a7);
    }
    const float vs[8] = {
        fma(ser, simd_sum(a0), bvr), fma(ser, simd_sum(a1), bvr),
        fma(ser, simd_sum(a2), bvr), fma(ser, simd_sum(a3), bvr),
        fma(ser, simd_sum(a4), bvr), fma(ser, simd_sum(a5), bvr),
        fma(ser, simd_sum(a6), bvr), fma(ser, simd_sum(a7), bvr)};
    if (lane == 0u) {
      for (uint mi = 0u; mi < m_cnt; ++mi) {
        device float* dst = a.y[mi_mat] + ulong(m_base + mi) * ulong(stride) + ulong(a.col_offset[mi_mat] + r);
        *dst = (a.add_mode != 0u) ? (*dst + vs[mi]) : vs[mi];
      }
    }
  }
}

// Zero-spill Hardware AMX (simdgroup_half8x8 -> float8x8) M=2..8 Unpacked INT8 GEMM!
// Supports 1..4 shared-input matrices in ONE dispatch, 1x weight read across all M<=8!
// Tile: BM=8, BN=32, 4-way K-split, TG mem = 9,216 B (3-4 TGs/core), 0 spills!
// Grid: (tg_prefix[n_mats], ceil(batch / 8), 1), Block: (128, 1, 1).
kernel void k_dory2_gemm_i8_m8_amx_quad(
    constant Dory2I8MultiOutArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  uint mi_mat = 0u;
  const uint gx = tgid.x;
  if (a.n_mats > 1u && gx >= a.tg_prefix[1]) mi_mat = 1u;
  if (a.n_mats > 2u && gx >= a.tg_prefix[2]) mi_mat = 2u;
  if (a.n_mats > 3u && gx >= a.tg_prefix[3]) mi_mat = 3u;
  const uint local_tgx = gx - a.tg_prefix[mi_mat];
  const uint rows = a.rows[mi_mat];
  const uint n_base = local_tgx * 32u;
  const uint m_base = tgid.y * 8u;
  if (n_base >= rows || m_base >= a.batch) return;
  const uint m_cnt = min(8u, a.batch - m_base);
  const uint lane = tid & 31u;

  const uint n_ksup = a.K_pad >> 7u;
  device const char* w_mat = a.w_i8[mi_mat];
  const uint gn_w = n_base + lane;
  const bool w_ok = (gn_w < rows);
  device const char* w_row = w_ok ? (w_mat + ulong(gn_w) * ulong(a.K_pad)) : nullptr;

  const uint xr = lane >> 2u;         // 0..7
  const uint xc = (lane & 3u) << 2u;  // 0, 4, 8, 12
  const bool x_ok = (xr < m_cnt);
  device const char* x_row = x_ok ? (a.x_q8 + ulong(m_base + xr) * ulong(a.K_pad)) : nullptr;

  // 9,216 B total TG memory (sW[4][32][16] + sX[4][8][16] + sC[4][8][32])
  threadgroup half  sW[4][32][16];
  threadgroup half  sX[4][8][16];
  threadgroup float sC[4][8][32];

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (uint ks = sg; ks < n_ksup; ks += 4u) {
    simdgroup_float8x8 ks_acc[4];
#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      ks_acc[in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const ulong ks_col_base = ulong(ks) << 7u;
#pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
      const ulong t_col = ks_col_base + (ulong(t) << 4u);
      const uint pk_x = x_ok ? *((device const uint*)(x_row + t_col + ulong(xc))) : 0u;
      *((threadgroup half4*)(&sX[sg][xr][xc])) = dory2_unpack_i8x4_h4(pk_x);

      threadgroup half4* dw = (threadgroup half4*)(&sW[sg][lane][0]);
      if (w_ok) {
        const uint4 wq = *((device const uint4*)(w_row + t_col));
        dw[0] = dory2_unpack_i8x4_h4(wq.x);
        dw[1] = dory2_unpack_i8x4_h4(wq.y);
        dw[2] = dory2_unpack_i8x4_h4(wq.z);
        dw[3] = dory2_unpack_i8x4_h4(wq.w);
      } else {
        dw[0] = half4(0.0h); dw[1] = half4(0.0h);
        dw[2] = half4(0.0h); dw[3] = half4(0.0h);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (uint sub = 0u; sub < 16u; sub += 8u) {
        simdgroup_half8x8 fa;
        simdgroup_load(fa, &sX[sg][0][sub], 16, ulong2(0, 0), false);
#pragma unroll
        for (uint in = 0u; in < 4u; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, &sW[sg][in * 8u][sub], 16, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(ks_acc[in], fa, fb, ks_acc[in]);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      simdgroup_store(ks_acc[in], &sC[sg][0][in * 8u], 32, ulong2(0, 0), false);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint mi = 0u; mi < m_cnt; ++mi) {
      const float sc = a.x_ds[ulong(m_base + mi) * ulong(n_ksup) + ulong(ks)].x;
      acc[mi] = fma(sc, sC[sg][mi][lane], acc[mi]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint mi = 0u; mi < m_cnt; ++mi) {
    sC[sg][mi][lane] = acc[mi];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (w_ok) {
    const float se = a.s_eff[mi_mat][gn_w];
    device const float* bi_p = a.bias[mi_mat];
    const float bv = (bi_p != nullptr) ? bi_p[gn_w] : 0.0f;
    const uint stride = (a.out_stride[mi_mat] > 0u) ? a.out_stride[mi_mat] : rows;
    device float* ym = a.y[mi_mat];
    const uint col_off = a.col_offset[mi_mat];
    for (uint mi = sg; mi < m_cnt; mi += 4u) {
      const float sum = (sC[0][mi][lane] + sC[1][mi][lane]) +
                        (sC[2][mi][lane] + sC[3][mi][lane]);
      const float v = fma(se, sum, bv);
      const ulong oi = ulong(m_base + mi) * ulong(stride) + ulong(col_off + gn_w);
      ym[oi] = (a.add_mode != 0u) ? (ym[oi] + v) : v;
    }
  }
}

struct Dory2Q8MultiOutArgs {
  device const uchar*  w_qs[4];
  device const ushort* w_d[4];
  device const float*  bias[4];
  device float*        y[4];
  uint                 rows[4];
  uint                 out_stride[4];
  uint                 col_offset[4];
  uint                 tg_prefix[5];
  device const char*   x_qs;
  device const float*  x_d;
  uint                 n_mats;
  uint                 cols;
  uint                 batch;
  uint                 add_mode;
};

// Lean M=1 multi-output (1..4 shared-input Q8_0 matrices, e.g. FullAttn q+k+v & lm_head) Q8_0 SOA GEMV!
// Minimal register footprint (only acc0, acc1) -> max occupancy on Apple9/Apple10!
// Grid: (tg_prefix[n_mats], 1, 1), Block: (128, 1, 1).
kernel void k_dory2_gemv_q8_0_quad(
    constant Dory2Q8MultiOutArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  uint mi_mat = 0u;
  const uint gx = tgid.x;
  if (a.n_mats > 1u && gx >= a.tg_prefix[1]) mi_mat = 1u;
  if (a.n_mats > 2u && gx >= a.tg_prefix[2]) mi_mat = 2u;
  if (a.n_mats > 3u && gx >= a.tg_prefix[3]) mi_mat = 3u;
  const uint local_tgx = gx - a.tg_prefix[mi_mat];
  const uint rows = a.rows[mi_mat];
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint r0 = local_tgx * 8u + (sg << 1u);
  if (r0 >= rows) return;
  const bool has1 = (r0 + 1u < rows);

  const uint n16 = a.cols >> 4u;
  const uint nblk = a.cols >> 5u;
  device const uchar* wqs = a.w_qs[mi_mat];
  device const ushort* wds = a.w_d[mi_mat];
  device const uint4* w0 = (device const uint4*)(wqs + ulong(r0) * ulong(a.cols));
  device const uint4* w1 = has1 ? (device const uint4*)(wqs + ulong(r0 + 1u) * ulong(a.cols)) : w0;
  device const ushort* d0 = wds + ulong(r0) * ulong(nblk);
  device const ushort* d1 = has1 ? (wds + ulong(r0 + 1u) * ulong(nblk)) : d0;
  device const uint4* x4 = (device const uint4*)a.x_qs;
  device const float* xd = a.x_d;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint i = lane; i < n16; i += 32u) {
    const uint b = i >> 1u;
    const uint4 xv = x4[i];
    const float xdv = xd[b];
    acc0 = fma(dory2_f16_to_f32(d0[b]) * xdv, dory2_sdot16_f32(w0[i], xv), acc0);
    if (has1) {
      acc1 = fma(dory2_f16_to_f32(d1[b]) * xdv, dory2_sdot16_f32(w1[i], xv), acc1);
    }
  }
  acc0 = simd_sum(acc0);
  if (has1) acc1 = simd_sum(acc1);
  if (lane == 0u) {
    device float* dst0 = a.y[mi_mat] + ulong(a.col_offset[mi_mat] + r0);
    device const float* bi = a.bias[mi_mat];
    if (bi != nullptr) acc0 += bi[r0];
    dst0[0] = (a.add_mode != 0u) ? (dst0[0] + acc0) : acc0;
    if (has1) {
      if (bi != nullptr) acc1 += bi[r0 + 1u];
      dst0[1] = (a.add_mode != 0u) ? (dst0[1] + acc1) : acc1;
    }
  }
}

// Zero-spill unrolled M=2..8 multi-output Q8_0 SOA MR8 GEMV (2 rows/sg = 8 rows/TG, 2x X-reuse!).
// Explicit scalar registers for M<=4 + zero-spill M=5..8, 1x weight read, 0-ULP bit-exact with M=1!
// Grid: (tg_prefix[n_mats], ceil(batch / 8), 1), Block: (128, 1, 1).
kernel void k_dory2_gemv_q8_0_mr8_quad(
    constant Dory2Q8MultiOutArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  uint mi_mat = 0u;
  const uint gx = tgid.x;
  if (a.n_mats > 1u && gx >= a.tg_prefix[1]) mi_mat = 1u;
  if (a.n_mats > 2u && gx >= a.tg_prefix[2]) mi_mat = 2u;
  if (a.n_mats > 3u && gx >= a.tg_prefix[3]) mi_mat = 3u;
  const uint local_tgx = gx - a.tg_prefix[mi_mat];
  const uint rows = a.rows[mi_mat];
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint r0 = local_tgx * 8u + (sg << 1u);
  const uint m_base = tgid.y * 8u;
  if (r0 >= rows || m_base >= a.batch) return;
  const uint m_cnt = min(8u, a.batch - m_base);
  const bool has1 = (r0 + 1u < rows);

  const uint n16 = a.cols >> 4u;
  const uint nblk = a.cols >> 5u;
  device const uchar* wqs = a.w_qs[mi_mat];
  device const ushort* wds = a.w_d[mi_mat];
  device const uint4* w0 = (device const uint4*)(wqs + ulong(r0) * ulong(a.cols));
  device const uint4* w1 = has1 ? (device const uint4*)(wqs + ulong(r0 + 1u) * ulong(a.cols)) : w0;
  device const ushort* wd0 = wds + ulong(r0) * ulong(nblk);
  device const ushort* wd1 = has1 ? (wds + ulong(r0 + 1u) * ulong(nblk)) : wd0;
  const uint stride = (a.out_stride[mi_mat] > 0u) ? a.out_stride[mi_mat] : rows;
  device const float* bi = a.bias[mi_mat];
  const float bv0 = (bi != nullptr) ? bi[r0] : 0.0f;
  const float bv1 = (has1 && bi != nullptr) ? bi[r0 + 1u] : 0.0f;

  const uint m0 = m_base;
  const uint m1 = min(m_base + 1u, a.batch - 1u);
  const uint m2 = min(m_base + 2u, a.batch - 1u);
  const uint m3 = min(m_base + 3u, a.batch - 1u);
  device const uint4* x0 = (device const uint4*)(a.x_qs + ulong(m0) * ulong(a.cols));
  device const uint4* x1 = (device const uint4*)(a.x_qs + ulong(m1) * ulong(a.cols));
  device const uint4* x2 = (device const uint4*)(a.x_qs + ulong(m2) * ulong(a.cols));
  device const uint4* x3 = (device const uint4*)(a.x_qs + ulong(m3) * ulong(a.cols));
  device const float* d0 = a.x_d + ulong(m0) * ulong(nblk);
  device const float* d1 = a.x_d + ulong(m1) * ulong(nblk);
  device const float* d2 = a.x_d + ulong(m2) * ulong(nblk);
  device const float* d3 = a.x_d + ulong(m3) * ulong(nblk);

  if (m_cnt <= 4u) {
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    for (uint i = lane; i < n16; i += 32u) {
      const uint b = i >> 1u;
      const uint4 wv0 = w0[i];
      const float fd0 = dory2_f16_to_f32(wd0[b]);
      const uint4 xv0 = x0[i]; const float dx0 = d0[b];
      const uint4 xv1 = x1[i]; const float dx1 = d1[b];
      const uint4 xv2 = x2[i]; const float dx2 = d2[b];
      const uint4 xv3 = x3[i]; const float dx3 = d3[b];
      a0_0 = fma(fd0 * dx0, dory2_sdot16_f32(wv0, xv0), a0_0);
      a0_1 = fma(fd0 * dx1, dory2_sdot16_f32(wv0, xv1), a0_1);
      a0_2 = fma(fd0 * dx2, dory2_sdot16_f32(wv0, xv2), a0_2);
      a0_3 = fma(fd0 * dx3, dory2_sdot16_f32(wv0, xv3), a0_3);
      if (has1) {
        const uint4 wv1 = w1[i];
        const float fd1 = dory2_f16_to_f32(wd1[b]);
        a1_0 = fma(fd1 * dx0, dory2_sdot16_f32(wv1, xv0), a1_0);
        a1_1 = fma(fd1 * dx1, dory2_sdot16_f32(wv1, xv1), a1_1);
        a1_2 = fma(fd1 * dx2, dory2_sdot16_f32(wv1, xv2), a1_2);
        a1_3 = fma(fd1 * dx3, dory2_sdot16_f32(wv1, xv3), a1_3);
      }
    }
    const float v0[4] = {
        simd_sum(a0_0) + bv0, simd_sum(a0_1) + bv0, simd_sum(a0_2) + bv0, simd_sum(a0_3) + bv0};
    const float v1[4] = {
        has1 ? (simd_sum(a1_0) + bv1) : 0.0f, has1 ? (simd_sum(a1_1) + bv1) : 0.0f,
        has1 ? (simd_sum(a1_2) + bv1) : 0.0f, has1 ? (simd_sum(a1_3) + bv1) : 0.0f};
    if (lane == 0u) {
      for (uint mi = 0u; mi < m_cnt; ++mi) {
        device float* dst0 = a.y[mi_mat] + ulong(m_base + mi) * ulong(stride) + ulong(a.col_offset[mi_mat] + r0);
        dst0[0] = (a.add_mode != 0u) ? (dst0[0] + v0[mi]) : v0[mi];
        if (has1) dst0[1] = (a.add_mode != 0u) ? (dst0[1] + v1[mi]) : v1[mi];
      }
    }
    return;
  }

  const uint m4 = min(m_base + 4u, a.batch - 1u);
  const uint m5 = min(m_base + 5u, a.batch - 1u);
  const uint m6 = min(m_base + 6u, a.batch - 1u);
  const uint m7 = min(m_base + 7u, a.batch - 1u);
  device const uint4* x4 = (device const uint4*)(a.x_qs + ulong(m4) * ulong(a.cols));
  device const uint4* x5 = (device const uint4*)(a.x_qs + ulong(m5) * ulong(a.cols));
  device const uint4* x6 = (device const uint4*)(a.x_qs + ulong(m6) * ulong(a.cols));
  device const uint4* x7 = (device const uint4*)(a.x_qs + ulong(m7) * ulong(a.cols));
  device const float* d4 = a.x_d + ulong(m4) * ulong(nblk);
  device const float* d5 = a.x_d + ulong(m5) * ulong(nblk);
  device const float* d6 = a.x_d + ulong(m6) * ulong(nblk);
  device const float* d7 = a.x_d + ulong(m7) * ulong(nblk);

  for (uint rl = 0u; rl < 2u; ++rl) {
    if (rl == 1u && !has1) break;
    const uint r = r0 + rl;
    device const uint4* wr = (rl == 0u) ? w0 : w1;
    device const ushort* wdr = (rl == 0u) ? wd0 : wd1;
    const float bvr = (rl == 0u) ? bv0 : bv1;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint i = lane; i < n16; i += 32u) {
      const uint b = i >> 1u;
      const uint4 wv = wr[i];
      const float fd = dory2_f16_to_f32(wdr[b]);
      a0 = fma(fd * d0[b], dory2_sdot16_f32(wv, x0[i]), a0);
      a1 = fma(fd * d1[b], dory2_sdot16_f32(wv, x1[i]), a1);
      a2 = fma(fd * d2[b], dory2_sdot16_f32(wv, x2[i]), a2);
      a3 = fma(fd * d3[b], dory2_sdot16_f32(wv, x3[i]), a3);
      a4 = fma(fd * d4[b], dory2_sdot16_f32(wv, x4[i]), a4);
      if (m_cnt > 5u) a5 = fma(fd * d5[b], dory2_sdot16_f32(wv, x5[i]), a5);
      if (m_cnt > 6u) a6 = fma(fd * d6[b], dory2_sdot16_f32(wv, x6[i]), a6);
      if (m_cnt > 7u) a7 = fma(fd * d7[b], dory2_sdot16_f32(wv, x7[i]), a7);
    }
    const float vs[8] = {
        simd_sum(a0) + bvr, simd_sum(a1) + bvr, simd_sum(a2) + bvr, simd_sum(a3) + bvr,
        simd_sum(a4) + bvr, simd_sum(a5) + bvr, simd_sum(a6) + bvr, simd_sum(a7) + bvr};
    if (lane == 0u) {
      for (uint mi = 0u; mi < m_cnt; ++mi) {
        device float* dst = a.y[mi_mat] + ulong(m_base + mi) * ulong(stride) + ulong(a.col_offset[mi_mat] + r);
        *dst = (a.add_mode != 0u) ? (*dst + vs[mi]) : vs[mi];
      }
    }
  }
}

// Zero-spill Hardware AMX (simdgroup_half8x8 -> float8x8) M=2..8 Q8_0 SOA GEMM!
// Supports 1..4 shared-input Q8_0 matrices in ONE dispatch, 1x weight read across all M<=8
// (including 402 MiB lm_head on Self-Spec verify!).
// Grid: (tg_prefix[n_mats], ceil(batch / 8), 1), Block: (128, 1, 1).
kernel void k_dory2_gemm_q8_0_m8_amx_quad(
    constant Dory2Q8MultiOutArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  uint mi_mat = 0u;
  const uint gx = tgid.x;
  if (a.n_mats > 1u && gx >= a.tg_prefix[1]) mi_mat = 1u;
  if (a.n_mats > 2u && gx >= a.tg_prefix[2]) mi_mat = 2u;
  if (a.n_mats > 3u && gx >= a.tg_prefix[3]) mi_mat = 3u;
  const uint local_tgx = gx - a.tg_prefix[mi_mat];
  const uint rows = a.rows[mi_mat];
  const uint n_base = local_tgx * 32u;
  const uint m_base = tgid.y * 8u;
  if (n_base >= rows || m_base >= a.batch) return;
  const uint m_cnt = min(8u, a.batch - m_base);
  const uint lane = tid & 31u;

  const uint nblk = a.cols >> 5u;
  const uint gn_w = n_base + lane;
  const bool w_ok = (gn_w < rows);
  device const uchar* w_row = w_ok ? (a.w_qs[mi_mat] + ulong(gn_w) * ulong(a.cols)) : nullptr;
  device const ushort* wd_row = w_ok ? (a.w_d[mi_mat] + ulong(gn_w) * ulong(nblk)) : nullptr;

  const uint xr = lane >> 2u;         // 0..7
  const uint xc = (lane & 3u) << 2u;  // 0, 4, 8, 12
  const bool x_ok = (xr < m_cnt);
  device const char* x_row = x_ok ? (a.x_qs + ulong(m_base + xr) * ulong(a.cols)) : nullptr;

  threadgroup half  sW[4][32][16];
  threadgroup half  sX[4][8][16];
  threadgroup float sC[4][8][32];

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (uint b = sg; b < nblk; b += 4u) {
    simdgroup_float8x8 blk_acc[4];
#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      blk_acc[in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const ulong b_col_base = ulong(b) << 5u;
#pragma unroll
    for (uint t = 0u; t < 2u; ++t) {
      const ulong t_col = b_col_base + (ulong(t) << 4u);
      const uint pk_x = x_ok ? *((device const uint*)(x_row + t_col + ulong(xc))) : 0u;
      *((threadgroup half4*)(&sX[sg][xr][xc])) = dory2_unpack_i8x4_h4(pk_x);

      threadgroup half4* dw = (threadgroup half4*)(&sW[sg][lane][0]);
      if (w_ok) {
        const uint4 wq = *((device const uint4*)(w_row + t_col));
        dw[0] = dory2_unpack_i8x4_h4(wq.x);
        dw[1] = dory2_unpack_i8x4_h4(wq.y);
        dw[2] = dory2_unpack_i8x4_h4(wq.z);
        dw[3] = dory2_unpack_i8x4_h4(wq.w);
      } else {
        dw[0] = half4(0.0h); dw[1] = half4(0.0h);
        dw[2] = half4(0.0h); dw[3] = half4(0.0h);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (uint sub = 0u; sub < 16u; sub += 8u) {
        simdgroup_half8x8 fa;
        simdgroup_load(fa, &sX[sg][0][sub], 16, ulong2(0, 0), false);
#pragma unroll
        for (uint in = 0u; in < 4u; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, &sW[sg][in * 8u][sub], 16, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(blk_acc[in], fa, fb, blk_acc[in]);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      simdgroup_store(blk_acc[in], &sC[sg][0][in * 8u], 32, ulong2(0, 0), false);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float wd_v = w_ok ? dory2_f16_to_f32(wd_row[b]) : 0.0f;
    for (uint mi = 0u; mi < m_cnt; ++mi) {
      const float xd_v = a.x_d[ulong(m_base + mi) * ulong(nblk) + ulong(b)];
      acc[mi] = fma(wd_v * xd_v, sC[sg][mi][lane], acc[mi]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint mi = 0u; mi < m_cnt; ++mi) {
    sC[sg][mi][lane] = acc[mi];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (w_ok) {
    device const float* bi_p = a.bias[mi_mat];
    const float bv = (bi_p != nullptr) ? bi_p[gn_w] : 0.0f;
    const uint stride = (a.out_stride[mi_mat] > 0u) ? a.out_stride[mi_mat] : rows;
    device float* ym = a.y[mi_mat];
    const uint col_off = a.col_offset[mi_mat];
    for (uint mi = sg; mi < m_cnt; mi += 4u) {
      const float v = ((sC[0][mi][lane] + sC[1][mi][lane]) +
                       (sC[2][mi][lane] + sC[3][mi][lane])) + bv;
      const ulong oi = ulong(m_base + mi) * ulong(stride) + ulong(col_off + gn_w);
      ym[oi] = (a.add_mode != 0u) ? (ym[oi] + v) : v;
    }
  }
}

struct Dory2Bf16PairMr8Args {
  device const ushort* w0;
  device const ushort* w1;
  device float*        y0;
  device float*        y1;
  device const float*  x;
  uint                 rows0;
  uint                 rows1;
  uint                 cols;
  uint                 batch;
};

inline float dory2_bf16_dot8_fma(
    float ac, float w00, float w01, float w02, float w03,
    float w10, float w11, float w12, float w13,
    device const float4* xv, uint v) {
  const float4 x0 = xv[v * 2u];
  const float4 x1 = xv[v * 2u + 1u];
  ac = fma(w00, x0.x, ac); ac = fma(w01, x0.y, ac);
  ac = fma(w02, x0.z, ac); ac = fma(w03, x0.w, ac);
  ac = fma(w10, x1.x, ac); ac = fma(w11, x1.y, ac);
  ac = fma(w12, x1.z, ac); ac = fma(w13, x1.w, ac);
  return ac;
}

// Zero-spill fused 2-way BF16 MR8 GEMV (GDP a_proj[96] + b_proj[288] = 384 rows -> 96 TGs @ 1 row/sg!).
// Grid: (ceil((rows0 + rows1) / 4), ceil(batch / 8), 1), Block: (128, 1, 1).
kernel void k_dory2_gemv_bf16_mr8_pair(
    constant Dory2Bf16PairMr8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint g_row = tgid.x * 4u + sg;
  const uint m_base = tgid.y * 8u;
  const uint tot_rows = a.rows0 + a.rows1;
  if (g_row >= tot_rows || m_base >= a.batch) return;
  const uint m_cnt = min(8u, a.batch - m_base);
  const bool is1 = (g_row >= a.rows0);
  const uint r = is1 ? (g_row - a.rows0) : g_row;
  const uint rows_m = is1 ? a.rows1 : a.rows0;
  device const uint4* wv = (device const uint4*)((is1 ? a.w1 : a.w0) + ulong(r) * ulong(a.cols));
  device float* y_dst = is1 ? a.y1 : a.y0;
  const uint n_vec = a.cols >> 3u;

  if (m_cnt == 1u) {
    device const float4* xv = (device const float4*)(a.x + ulong(m_base) * ulong(a.cols));
    float ac = 0.0f;
    for (uint v = lane; v < n_vec; v += 32u) {
      const uint4 p = wv[v];
      const float4 x0 = xv[v * 2u];
      const float4 x1 = xv[v * 2u + 1u];
      ac = fma(dory2_bf16_to_f32(ushort(p.x & 0xFFFFu)), x0.x, ac);
      ac = fma(dory2_bf16_to_f32(ushort(p.x >> 16u)), x0.y, ac);
      ac = fma(dory2_bf16_to_f32(ushort(p.y & 0xFFFFu)), x0.z, ac);
      ac = fma(dory2_bf16_to_f32(ushort(p.y >> 16u)), x0.w, ac);
      ac = fma(dory2_bf16_to_f32(ushort(p.z & 0xFFFFu)), x1.x, ac);
      ac = fma(dory2_bf16_to_f32(ushort(p.z >> 16u)), x1.y, ac);
      ac = fma(dory2_bf16_to_f32(ushort(p.w & 0xFFFFu)), x1.z, ac);
      ac = fma(dory2_bf16_to_f32(ushort(p.w >> 16u)), x1.w, ac);
    }
    const float s = simd_sum(ac);
    if (lane == 0u) y_dst[ulong(m_base) * ulong(rows_m) + ulong(r)] = s;
    return;
  }

  device const float4* xv0 = (device const float4*)(a.x + ulong(m_base) * ulong(a.cols));
  device const float4* xv1 = (device const float4*)(a.x + ulong(min(m_base + 1u, a.batch - 1u)) * ulong(a.cols));
  device const float4* xv2 = (device const float4*)(a.x + ulong(min(m_base + 2u, a.batch - 1u)) * ulong(a.cols));
  device const float4* xv3 = (device const float4*)(a.x + ulong(min(m_base + 3u, a.batch - 1u)) * ulong(a.cols));

  if (m_cnt <= 4u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint v = lane; v < n_vec; v += 32u) {
      const uint4 p = wv[v];
      const float w00 = dory2_bf16_to_f32(ushort(p.x & 0xFFFFu));
      const float w01 = dory2_bf16_to_f32(ushort(p.x >> 16u));
      const float w02 = dory2_bf16_to_f32(ushort(p.y & 0xFFFFu));
      const float w03 = dory2_bf16_to_f32(ushort(p.y >> 16u));
      const float w10 = dory2_bf16_to_f32(ushort(p.z & 0xFFFFu));
      const float w11 = dory2_bf16_to_f32(ushort(p.z >> 16u));
      const float w12 = dory2_bf16_to_f32(ushort(p.w & 0xFFFFu));
      const float w13 = dory2_bf16_to_f32(ushort(p.w >> 16u));
      a0 = dory2_bf16_dot8_fma(a0, w00, w01, w02, w03, w10, w11, w12, w13, xv0, v);
      a1 = dory2_bf16_dot8_fma(a1, w00, w01, w02, w03, w10, w11, w12, w13, xv1, v);
      a2 = dory2_bf16_dot8_fma(a2, w00, w01, w02, w03, w10, w11, w12, w13, xv2, v);
      a3 = dory2_bf16_dot8_fma(a3, w00, w01, w02, w03, w10, w11, w12, w13, xv3, v);
    }
    const float vs[4] = {simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3)};
    if (lane == 0u) {
      for (uint mi = 0u; mi < m_cnt; ++mi) y_dst[ulong(m_base + mi) * ulong(rows_m) + ulong(r)] = vs[mi];
    }
    return;
  }

  device const float4* xv4 = (device const float4*)(a.x + ulong(min(m_base + 4u, a.batch - 1u)) * ulong(a.cols));
  device const float4* xv5 = (device const float4*)(a.x + ulong(min(m_base + 5u, a.batch - 1u)) * ulong(a.cols));
  device const float4* xv6 = (device const float4*)(a.x + ulong(min(m_base + 6u, a.batch - 1u)) * ulong(a.cols));
  device const float4* xv7 = (device const float4*)(a.x + ulong(min(m_base + 7u, a.batch - 1u)) * ulong(a.cols));
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (uint v = lane; v < n_vec; v += 32u) {
    const uint4 p = wv[v];
    const float w00 = dory2_bf16_to_f32(ushort(p.x & 0xFFFFu));
    const float w01 = dory2_bf16_to_f32(ushort(p.x >> 16u));
    const float w02 = dory2_bf16_to_f32(ushort(p.y & 0xFFFFu));
    const float w03 = dory2_bf16_to_f32(ushort(p.y >> 16u));
    const float w10 = dory2_bf16_to_f32(ushort(p.z & 0xFFFFu));
    const float w11 = dory2_bf16_to_f32(ushort(p.z >> 16u));
    const float w12 = dory2_bf16_to_f32(ushort(p.w & 0xFFFFu));
    const float w13 = dory2_bf16_to_f32(ushort(p.w >> 16u));
    a0 = dory2_bf16_dot8_fma(a0, w00, w01, w02, w03, w10, w11, w12, w13, xv0, v);
    a1 = dory2_bf16_dot8_fma(a1, w00, w01, w02, w03, w10, w11, w12, w13, xv1, v);
    a2 = dory2_bf16_dot8_fma(a2, w00, w01, w02, w03, w10, w11, w12, w13, xv2, v);
    a3 = dory2_bf16_dot8_fma(a3, w00, w01, w02, w03, w10, w11, w12, w13, xv3, v);
    a4 = dory2_bf16_dot8_fma(a4, w00, w01, w02, w03, w10, w11, w12, w13, xv4, v);
    a5 = dory2_bf16_dot8_fma(a5, w00, w01, w02, w03, w10, w11, w12, w13, xv5, v);
    a6 = dory2_bf16_dot8_fma(a6, w00, w01, w02, w03, w10, w11, w12, w13, xv6, v);
    a7 = dory2_bf16_dot8_fma(a7, w00, w01, w02, w03, w10, w11, w12, w13, xv7, v);
  }
  const float vs[8] = {
      simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3),
      simd_sum(a4), simd_sum(a5), simd_sum(a6), simd_sum(a7)};
  if (lane == 0u) {
    for (uint mi = 0u; mi < m_cnt; ++mi) y_dst[ulong(m_base + mi) * ulong(rows_m) + ulong(r)] = vs[mi];
  }
}

// Fast exact-FP32 Q8_0 SOA x Q8_1 simdgroup_float8x8 AMX GEMM with BK=32 (1 full Q8 block/step -> 2x fewer barriers!).
// 0-ULP exact FP32 parity with k_dory2_gemm_q8_0, TG mem = 18,432 B (<= 32 KiB).
// Grid: (ceil(N / 64), ceil(M / 64), 1), Block: (256, 1, 1).
kernel void k_dory2_gemm_q8_0_bk32(
    constant Dory2GemmQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const uint wg_n = tgid.x * 64u;
  const uint m_tile = tgid.y * 64u;
  if (wg_n >= a.N || m_tile >= a.M) return;

  threadgroup uint s_tg[4608];
  threadgroup float* sX = (threadgroup float*)(s_tg + 0);     // [64][36] (9,216 B)
  threadgroup float* sW = (threadgroup float*)(s_tg + 2304);  // [64][36] (9,216 B)
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);     // [32][64] (8,192 B)

  const uint wm = (sg >> 1u) * 16u;
  const uint wn = (sg & 1u) * 32u;
  const uint m_tile_rem = min(64u, a.M - m_tile);
  const uint nblk = a.K >> 5u;

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const uint lr = tid >> 2u;          // 0..63
  const uint lc = (tid & 3u) << 3u;   // 0, 8, 16, 24 (8 int8s = uint2 per thread)
  const uint gm_ld = m_tile + lr;
  const uint gn_ld = wg_n + lr;
  const bool x_ok = (lr < m_tile_rem);
  const bool w_ok = (gn_ld < a.N);
  const bool sg_active = (wm < m_tile_rem);
  device const char* x_row = x_ok ? (a.x_qs + ulong(gm_ld) * ulong(a.K)) : nullptr;
  device const uchar* w_row = w_ok ? (a.w_qs + ulong(gn_ld) * ulong(a.K)) : nullptr;

  for (uint b = 0u; b < nblk; ++b) {
    const float xsc = x_ok ? a.x_d[ulong(gm_ld) * ulong(nblk) + ulong(b)] : 0.0f;
    const float wsc = w_ok ? dory2_f16_to_f32(a.w_d[ulong(gn_ld) * ulong(nblk) + ulong(b)]) : 0.0f;
    const ulong k_off = (ulong(b) << 5u) + ulong(lc);

    threadgroup float4* dx = (threadgroup float4*)(sX + lr * 36u + lc);
    if (x_ok) {
      const uint2 pk = *((device const uint2*)(x_row + k_off));
      dx[0] = dory2_unpack_i8x4_f4(pk.x, xsc);
      dx[1] = dory2_unpack_i8x4_f4(pk.y, xsc);
    } else {
      dx[0] = float4(0.0f); dx[1] = float4(0.0f);
    }

    threadgroup float4* dw = (threadgroup float4*)(sW + lr * 36u + lc);
    if (w_ok) {
      const uint2 pk = *((device const uint2*)(w_row + k_off));
      dw[0] = dory2_unpack_i8x4_f4(pk.x, wsc);
      dw[1] = dory2_unpack_i8x4_f4(pk.y, wsc);
    } else {
      dw[0] = float4(0.0f); dw[1] = float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
#pragma unroll
      for (uint ks = 0u; ks < 32u; ks += 8u) {
        simdgroup_float8x8 fa0, fa1;
        simdgroup_load(fa0, sX + (wm + 0u) * 36u + ks, 36, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + (wm + 8u) * 36u + ks, 36, ulong2(0, 0), false);
#pragma unroll
        for (uint in = 0u; in < 4u; ++in) {
          simdgroup_float8x8 fb;
          simdgroup_load(fb, sW + (wn + in * 8u) * 36u + ks, 36, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
          simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint stride = (a.out_stride > 0u) ? a.out_stride : a.N;
  const uint my_half = sg >> 2u;
  for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
    const uint m_base = m_tile + half_idx * 32u;
    if (m_base >= a.M) break;
    if (my_half == half_idx) {
      const uint lwm = wm - half_idx * 32u;
#pragma unroll
      for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
        for (uint in = 0u; in < 4u; ++in) {
          simdgroup_store(acc[im][in], sC + (lwm + im * 8u) * 64u + (wn + in * 8u), 64, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint h_rem = min(32u, a.M - m_base);
    const uint out_elems = h_rem * 64u;
    for (uint idx = tid; idx < out_elems; idx += 256u) {
      const uint mr = idx >> 6u;
      const uint nr = idx & 63u;
      const uint gn = wg_n + nr;
      if (gn < a.N) {
        const float bv = (a.bias != nullptr) ? a.bias[gn] : 0.0f;
        const float v = sC[idx] + bv;
        const ulong oi = ulong(m_base + mr) * ulong(stride) + ulong(a.col_offset + gn);
        a.y[oi] = (a.add_mode != 0u) ? (a.y[oi] + v) : v;
      }
    }
    if (half_idx == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Fast simdgroup_half8x8 -> float8x8 AMX Q8_0 Prefill GEMM (BM=64, BN=64, BK=64 = 2 Q8 blocks!).
// 2x AMX throughput and 4x fewer barriers than simdgroup_float8x8 k_dory2_gemm_q8_0!
// Scales by 16.0f in half (prevents FP16 subnormals on tiny weights) and multiplies by 1/256 at epilogue.
// Grid: (ceil(N / 64), ceil(M / 64), 1), Block: (256, 1, 1).
kernel void k_dory2_gemm_q8_0_amx_h8(
    constant Dory2GemmQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const uint wg_n = tgid.x * 64u;
  const uint m_tile = tgid.y * 64u;
  if (wg_n >= a.N || m_tile >= a.M) return;

  threadgroup uint s_tg[4096];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);      // [64][64] (8,192 B)
  threadgroup half*  sW = (threadgroup half*)(s_tg + 2048);   // [64][64] (8,192 B)
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);     // [32][64] (8,192 B)

  const uint wm = (sg >> 1u) * 16u;
  const uint wn = (sg & 1u) * 32u;
  const uint m_tile_rem = min(64u, a.M - m_tile);
  const uint nblk = a.K >> 5u;

  const uint r = tid >> 2u;           // 0..63
  const uint seg = (tid & 3u) << 4u;  // 0, 16, 32, 48
  const uint b_loc = (tid >> 1u) & 1u;  // 0 (cols 0..31) or 1 (cols 32..63)
  const bool x_ok = (r < m_tile_rem);
  const bool w_ok = (wg_n + r < a.N);
  const bool sg_active = (wm < m_tile_rem);

  device const char* x_row = x_ok ? (a.x_qs + ulong(m_tile + r) * ulong(a.K)) : nullptr;
  device const float* xd_row = x_ok ? (a.x_d + ulong(m_tile + r) * ulong(nblk)) : nullptr;
  device const uchar* w_row = w_ok ? (a.w_qs + ulong(wg_n + r) * ulong(a.K)) : nullptr;
  device const ushort* wd_row = w_ok ? (a.w_d + ulong(wg_n + r) * ulong(nblk)) : nullptr;

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  for (uint b0 = 0u; b0 < nblk; b0 += 2u) {
    const uint b = b0 + b_loc;
    const bool b_ok = (b < nblk);
    const ulong k_off = (ulong(b0) << 5u) + ulong(seg);

    threadgroup half4* dx = (threadgroup half4*)(sX + r * 64u + seg);
    if (x_ok && b_ok) {
      const float xsc = xd_row[b] * 16.0f;
      const uint4 p = *((device const uint4*)(x_row + k_off));
      dx[0] = dory2_unpack_i8x4_scaled_h4(p.x, xsc);
      dx[1] = dory2_unpack_i8x4_scaled_h4(p.y, xsc);
      dx[2] = dory2_unpack_i8x4_scaled_h4(p.z, xsc);
      dx[3] = dory2_unpack_i8x4_scaled_h4(p.w, xsc);
    } else {
      dx[0] = half4(0.0h); dx[1] = half4(0.0h);
      dx[2] = half4(0.0h); dx[3] = half4(0.0h);
    }

    threadgroup half4* dw = (threadgroup half4*)(sW + r * 64u + seg);
    if (w_ok && b_ok) {
      const float wsc = dory2_f16_to_f32(wd_row[b]) * 16.0f;
      const uint4 p = *((device const uint4*)(w_row + k_off));
      dw[0] = dory2_unpack_i8x4_scaled_h4(p.x, wsc);
      dw[1] = dory2_unpack_i8x4_scaled_h4(p.y, wsc);
      dw[2] = dory2_unpack_i8x4_scaled_h4(p.z, wsc);
      dw[3] = dory2_unpack_i8x4_scaled_h4(p.w, wsc);
    } else {
      dw[0] = half4(0.0h); dw[1] = half4(0.0h);
      dw[2] = half4(0.0h); dw[3] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_active) {
#pragma unroll
      for (uint sub = 0u; sub < 64u; sub += 8u) {
        simdgroup_half8x8 fa0, fa1;
        simdgroup_load(fa0, sX + (wm + 0u) * 64u + sub, 64, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + (wm + 8u) * 64u + sub, 64, ulong2(0, 0), false);
#pragma unroll
        for (uint in = 0u; in < 4u; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, sW + (wn + in * 8u) * 64u + sub, 64, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
          simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint stride = (a.out_stride > 0u) ? a.out_stride : a.N;
  const uint my_half = sg >> 2u;
  constexpr float kInv256 = 1.0f / 256.0f;
  for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
    const uint m_base = m_tile + half_idx * 32u;
    if (m_base >= a.M) break;
    if (my_half == half_idx) {
      const uint lwm = wm - half_idx * 32u;
#pragma unroll
      for (uint im = 0u; im < 2u; ++im) {
#pragma unroll
        for (uint in = 0u; in < 4u; ++in) {
          simdgroup_store(acc[im][in], sC + (lwm + im * 8u) * 64u + (wn + in * 8u), 64, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint h_rem = min(32u, a.M - m_base);
    const uint out_elems = h_rem * 64u;
    for (uint idx = tid; idx < out_elems; idx += 256u) {
      const uint mr = idx >> 6u;
      const uint nr = idx & 63u;
      const uint gn = wg_n + nr;
      if (gn < a.N) {
        const float bv = (a.bias != nullptr) ? a.bias[gn] : 0.0f;
        const float v = fma(sC[idx], kInv256, bv);
        const ulong oi = ulong(m_base + mr) * ulong(stride) + ulong(a.col_offset + gn);
        a.y[oi] = (a.add_mode != 0u) ? (a.y[oi] + v) : v;
      }
    }
    if (half_idx == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---------------------------------------------------------------------------
// 10C. Fused MLP ReLU^2 + FTQ2 Prep-X / Q8_1 Quant (Saves 53 dispatches + 5.2 MiB/tok)
// ---------------------------------------------------------------------------

// Grid: (ceil((K_pad / 128) / 8), M, 1), Block: (256, 1, 1).
kernel void k_dory2_relu2_fitq2_prep_x(
    constant Dory2Fitq2PrepXArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint blk = tgid.x * 8u + sg;
  const uint m = tgid.y;
  if (m >= a.M || (blk << 7u) >= a.K_pad) return;

  const uint c0 = (blk << 7u) + (lane << 2u);
  device const float* xm = a.x_f32 + ulong(m) * ulong(a.logical_K);
  float4 v = float4(0.0f);
  if (c0 + 3u < a.logical_K) {
    v = max(float4(0.0f), *((device const float4*)(xm + c0)));
    v = v * v;
    if (a.suh_bits != nullptr) {
      const uchar sb = a.suh_bits[c0 >> 3u] >> ((lane & 1u) << 2u);
      v.x = (sb & 1u) ? -v.x : v.x;
      v.y = (sb & 2u) ? -v.y : v.y;
      v.z = (sb & 4u) ? -v.z : v.z;
      v.w = (sb & 8u) ? -v.w : v.w;
    }
  } else {
    float tmp[4];
    for (uint i = 0u; i < 4u; ++i) {
      const uint c = c0 + i;
      const float r = (c < a.logical_K) ? max(0.0f, xm[c]) : 0.0f;
      const float val = r * r;
      tmp[i] = (a.suh_bits != nullptr && c < a.logical_K)
                   ? (val * dory2_suh_sign_at(a.suh_bits, int(c)))
                   : val;
    }
    v = float4(tmp[0], tmp[1], tmp[2], tmp[3]);
  }

  if (a.suh_bits != nullptr) {
    dory2_fwht128_simd32(v, lane);
  }

  float amax = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
  amax = simd_max(amax);

  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const int q0 = clamp(int(rint(v.x * inv_d)), -127, 127);
  const int q1 = clamp(int(rint(v.y * inv_d)), -127, 127);
  const int q2 = clamp(int(rint(v.z * inv_d)), -127, 127);
  const int q3 = clamp(int(rint(v.w * inv_d)), -127, 127);
  const int qsum = simd_sum(q0 + q1 + q2 + q3);

  const uint n_ksup = a.K_pad >> 7u;
  if (lane == 0u) {
    a.x_ds[ulong(m) * ulong(n_ksup) + ulong(blk)] = float2(d, d * float(qsum));
  }
  const uint pk = (uint(q0) & 0xFFu) | ((uint(q1) & 0xFFu) << 8u) |
                  ((uint(q2) & 0xFFu) << 16u) | ((uint(q3) & 0xFFu) << 24u);
  *((device uint*)(a.x_q8 + ulong(m) * ulong(a.K_pad) + ulong(c0))) = pk;
}

// Grid: (ceil((K / 32) / 8), M, 1), Block: (256, 1, 1).
kernel void k_dory2_relu2_quant_x_q8_1(
    constant Dory2QuantXQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint nblk = a.K >> 5u;
  const uint b = tgid.x * 8u + sg;
  const uint m = tgid.y;
  if (m >= a.M || b >= nblk) return;

  const ulong base = ulong(m) * ulong(a.K) + (ulong(b) << 5u);
  const float r = max(0.0f, a.x_f32[base + ulong(lane)]);
  const float y0 = r * r;
  const float amax = simd_max(fabs(y0));
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  a.x_q8[base + ulong(lane)] = char(clamp(int(rint(y0 * inv_d)), -127, 127));
  if (lane == 0u) {
    a.x_d[ulong(m) * ulong(nblk) + ulong(b)] = d;
  }
}

// ---------------------------------------------------------------------------
// 10D. Fused 96-TG GDP Kernels for T=1..8 (Decode & Self-Spec Verify)
//      Cuts 6 dispatches -> 3 dispatches per GDP layer (-168 dispatches/tok!)
//      and keeps all 60 M3 Ultra cores saturated with 0 d_conv_out_ V-traffic!
// ---------------------------------------------------------------------------

struct Dory2GdpQkConvNormArgs {
  device const float* raw;
  device const float* conv_w;
  device float*       conv_state;
  device float*       q_norm;
  device float*       k_norm;
  uint                T;
  uint                channels;
  uint                k_offset;
  uint                q_offset;
};

// Causal conv1d + SiLU + L2 norm for Q (8 heads) and K (24 heads) only (2,048 channels).
// Grid: (32, 1, 1), Block: (64, 1, 1).
kernel void k_dory2_gdp_qk_conv_norm(
    constant Dory2GdpQkConvNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint head = tgid.x;
  const uint d = tid;
  const uint sg = d >> 5u;
  const uint lane = d & 31u;
  const bool is_q = (head < 8u);
  const uint ch = is_q ? (a.q_offset + head * 64u + d)
                       : (a.k_offset + (head - 8u) * 64u + d);

  device const float* w = a.conv_w + ulong(ch) * 4ul;
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  float s0 = a.conv_state[0ul * ulong(a.channels) + ulong(ch)];
  float s1 = a.conv_state[1ul * ulong(a.channels) + ulong(ch)];
  float s2 = a.conv_state[2ul * ulong(a.channels) + ulong(ch)];

  threadgroup float s_sg[2];
  for (uint t = 0u; t < a.T; ++t) {
    const float cur = a.raw[ulong(t) * ulong(a.channels) + ulong(ch)];
    const float cv = dory2_silu(fma(cur, w3, fma(s2, w2, fma(s1, w1, s0 * w0))));
    s0 = s1;
    s1 = s2;
    s2 = cur;

    const float sq = simd_sum(cv * cv);
    if (lane == 0u) s_sg[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = s_sg[0] + s_sg[1];
    const float sc = is_q ? (rsqrt(tot + 1e-6f) * 0.125f) : rsqrt(tot + 1e-6f);
    const float nv = cv * sc;
    if (is_q) {
      a.q_norm[(ulong(t) * 8ul + ulong(head)) * 64ul + ulong(d)] = nv;
    } else {
      a.k_norm[(ulong(t) * 24ul + ulong(head - 8u)) * 64ul + ulong(d)] = nv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  a.conv_state[0ul * ulong(a.channels) + ulong(ch)] = s0;
  a.conv_state[1ul * ulong(a.channels) + ulong(ch)] = s1;
  a.conv_state[2ul * ulong(a.channels) + ulong(ch)] = s2;
}

struct Dory2GdpVconvScanFusedArgs {
  device const float* raw;
  device const float* conv_w;
  device float*       conv_state;
  device const float* q_norm;
  device const float* k_norm;
  device const float* a_raw;
  device const float* b_raw;
  device const float* a_log;
  device const float* dt_bias;
  device float*       state_s;
  device float*       readout_out;
  uint                T;
  uint                channels;
};

// Race-free 96-TG fused private-V conv1d+SiLU + scalars + 3-Householder GDP scan (T=1..8).
// Each TG owns strictly disjoint V channels & GDP state (ZERO inter-TG WAR hazards on any core count!).
// Grid: (96, 1, 1), Block: (128, 1, 1).
kernel void k_dory2_gdp_vconv_scan_fused(
    constant Dory2GdpVconvScanFusedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint vh = tgid.x;
  if (vh >= uint(kDory2GdpValueHeads)) return;
  const uint kh = vh / uint(kDory2GdpGroupSize);
  const uint qk = tid >> 5u;      // 0..3 quarter of K=64
  const uint col = tid & 31u;     // 0..31 value dim
  const uint k_off_v4 = qk << 2u;
  const uint k_off_row = qk << 4u;

  const bool owns_v = (qk < 3u);
  const uint vch = owns_v ? ((qk * uint(kDory2GdpValueHeads) + vh) * 32u + col) : 0u;
  float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
  float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f;
  if (owns_v) {
    device const float* w = a.conv_w + ulong(vch) * 4ul;
    vw0 = w[0]; vw1 = w[1]; vw2 = w[2]; vw3 = w[3];
    vs0 = a.conv_state[0ul * ulong(a.channels) + ulong(vch)];
    vs1 = a.conv_state[1ul * ulong(a.channels) + ulong(vch)];
    vs2 = a.conv_state[2ul * ulong(a.channels) + ulong(vch)];
  }
  const float alog_exp = exp(a.a_log[vh]);
  const float dtb = a.dt_bias[vh];

  device float* sh = a.state_s + ulong(vh) * ulong(kDory2GdpKeyDim * kDory2GdpValueDim);
  float4 st[4];
#pragma unroll
  for (uint m = 0u; m < 4u; ++m) {
    const uint kd0 = k_off_row + (m << 2u);
    st[m] = float4(
        sh[(kd0 + 0u) * 32u + col], sh[(kd0 + 1u) * 32u + col],
        sh[(kd0 + 2u) * 32u + col], sh[(kd0 + 3u) * 32u + col]);
  }

  threadgroup float s_part[4][32];
  threadgroup float s_delta[32];
  threadgroup float s_ro[4][32];
  threadgroup float s_vconv[3][32];

  for (uint t = 0u; t < a.T; ++t) {
    if (owns_v) {
      const float cur = a.raw[ulong(t) * ulong(a.channels) + ulong(vch)];
      const float cv = dory2_silu(fma(cur, vw3, fma(vs2, vw2, fma(vs1, vw1, vs0 * vw0))));
      vs0 = vs1; vs1 = vs2; vs2 = cur;
      s_vconv[qk][col] = cv;
    }
    const float dec = exp(-alog_exp * dory2_softplus(a.a_raw[ulong(t) * 96ul + ulong(vh)] + dtb));
#pragma unroll
    for (uint m = 0u; m < 4u; ++m) st[m] *= dec;
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint u = 0u; u < 3u; ++u) {
      const ulong sub = ulong(t) * 3ul + ulong(u);
      device const float4* k4 = (device const float4*)(
          a.k_norm + (sub * 8ul + ulong(kh)) * 64ul) + k_off_v4;
      const float4 kv0 = k4[0], kv1 = k4[1], kv2 = k4[2], kv3 = k4[3];
      const float sk_q =
          fma(st[0].x, kv0.x, fma(st[0].y, kv0.y, fma(st[0].z, kv0.z, st[0].w * kv0.w))) +
          fma(st[1].x, kv1.x, fma(st[1].y, kv1.y, fma(st[1].z, kv1.z, st[1].w * kv1.w))) +
          fma(st[2].x, kv2.x, fma(st[2].y, kv2.y, fma(st[2].z, kv2.z, st[2].w * kv2.w))) +
          fma(st[3].x, kv3.x, fma(st[3].y, kv3.y, fma(st[3].z, kv3.z, st[3].w * kv3.w)));
      s_part[qk][col] = sk_q;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (qk == 0u) {
        const float sk = (s_part[0][col] + s_part[1][col]) + (s_part[2][col] + s_part[3][col]);
        const float b = dory2_sigmoid(a.b_raw[sub * 96ul + ulong(vh)]);
        s_delta[col] = b * (s_vconv[u][col] - sk);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float delta = s_delta[col];
      st[0] = fma(float4(delta), kv0, st[0]);
      st[1] = fma(float4(delta), kv1, st[1]);
      st[2] = fma(float4(delta), kv2, st[2]);
      st[3] = fma(float4(delta), kv3, st[3]);
    }

    device const float4* q4 = (device const float4*)(
        a.q_norm + (ulong(t) * 8ul + ulong(kh)) * 64ul) + k_off_v4;
    const float4 qv0 = q4[0], qv1 = q4[1], qv2 = q4[2], qv3 = q4[3];
    const float ro_q =
        fma(st[0].x, qv0.x, fma(st[0].y, qv0.y, fma(st[0].z, qv0.z, st[0].w * qv0.w))) +
        fma(st[1].x, qv1.x, fma(st[1].y, qv1.y, fma(st[1].z, qv1.z, st[1].w * qv1.w))) +
        fma(st[2].x, qv2.x, fma(st[2].y, qv2.y, fma(st[2].z, qv2.z, st[2].w * qv2.w))) +
        fma(st[3].x, qv3.x, fma(st[3].y, qv3.y, fma(st[3].z, qv3.z, st[3].w * qv3.w)));
    s_ro[qk][col] = ro_q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qk == 0u) {
      a.readout_out[(ulong(t) * 96ul + ulong(vh)) * 32ul + ulong(col)] =
          (s_ro[0][col] + s_ro[1][col]) + (s_ro[2][col] + s_ro[3][col]);
    }
    if (t + 1u < a.T) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (owns_v) {
    a.conv_state[0ul * ulong(a.channels) + ulong(vch)] = vs0;
    a.conv_state[1ul * ulong(a.channels) + ulong(vch)] = vs1;
    a.conv_state[2ul * ulong(a.channels) + ulong(vch)] = vs2;
  }
#pragma unroll
  for (uint m = 0u; m < 4u; ++m) {
    const uint kd0 = k_off_row + (m << 2u);
    sh[(kd0 + 0u) * 32u + col] = st[m].x;
    sh[(kd0 + 1u) * 32u + col] = st[m].y;
    sh[(kd0 + 2u) * 32u + col] = st[m].z;
    sh[(kd0 + 3u) * 32u + col] = st[m].w;
  }
}

struct Dory2GdpGatedRmsNormQ8Args {
  device const float* readout;
  device const float* z;
  device const float* norm_w;
  device char*        out_q8;
  device float*       out_d;
  uint                T;
  float               eps;
};

// Fused GDP Gated RMSNorm + Q8_1 block-32 quantizer (384 dims = exactly 12 Q8 blocks!).
// Eliminates k_quant_x_q8_1 and d_attn_out_ DRAM round-trip before Q8_0 o_proj!
// Grid: (8, T, 1), Block: (256, 1, 1).
kernel void k_dory2_gdp_gated_rmsnorm_q8(
    constant Dory2GdpGatedRmsNormQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const uint kh = tgid.x;
  const uint t = tgid.y;
  if (kh >= uint(kDory2GdpKeyHeads) || t >= a.T) return;

  threadgroup float s8[8];
  threadgroup float s_g[384];
  const ulong base = ulong(t) * ulong(kDory2Hidden) + ulong(kh) * 384ul;
  device const float* nw = a.norm_w + ulong(kh) * 384ul;

  float sq = 0.0f;
  for (uint j = tid; j < 384u; j += 256u) {
    const float g = a.readout[base + ulong(j)] * dory2_silu(a.z[base + ulong(j)]);
    s_g[j] = g;
    sq = fma(g, g, sq);
  }
  const float total_sq = dory2_tg256_sum(sq, s8, tid);
  const float inv = rsqrt(total_sq / 384.0f + a.eps);
  for (uint j = tid; j < 384u; j += 256u) {
    s_g[j] *= inv * nw[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 12 blocks of 32 across 8 simdgroups (sg 0..7 do blocks 0..7, sg 0..3 do blocks 8..11).
  const uint sg = tid >> 5u;
  const uint lane = tid & 31u;
  const uint nblk_row = uint(kDory2Hidden) >> 5u;  // 96
  for (uint bl = sg; bl < 12u; bl += 8u) {
    const uint j = (bl << 5u) + lane;
    const float y = s_g[j];
    const float amax = simd_max(fabs(y));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    a.out_q8[base + ulong(j)] = char(clamp(int(rint(y * inv_d)), -127, 127));
    if (lane == 0u) {
      a.out_d[ulong(t) * ulong(nblk_row) + ulong(kh * 12u + bl)] = d;
    }
  }
}

// ---------------------------------------------------------------------------
// 10E. Pillar 2: Chunkwise Compact-WY32 3-Householder Parallel GDP Scan (T >= 16)
//      Apple Silicon <=32 KiB TG-memory compliant + zero-spill 128-thread prop!
// ---------------------------------------------------------------------------

struct Dory2Wy32ChunkTask {
  uint slice_idx;
  uint tok_off;
  uint chunk_len;
  uint pad0;
};

struct Dory2GdpWy32GramArgs {
  device const float*              q_norm;
  device const float*              k_norm;
  device const Dory2Wy32ChunkTask* tasks;
  device float*                    out_kk;
  device float*                    out_qk;
  uint                             total_chunks;
};

// Grid: (8, total_chunks, 1), Block: (128, 1, 1) (4 simdgroups).
// TG mem: s_k[96][64] (24,576 B) + s_q[16][64] (4,096 B) + s_tile[4][64] (1,024 B) = 29,696 B (<= 32 KiB)!
kernel void k_dory2_gdp_wy32_gram_kh8(
    constant Dory2GdpWy32GramArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const uint kh = tgid.x;
  const uint ctask = tgid.y;
  if (kh >= 8u || ctask >= a.total_chunks) return;

  const Dory2Wy32ChunkTask tk = a.tasks[ctask];
  const uint asteps = tk.chunk_len * 3u;
  const uint lane = tid & 31u;

  threadgroup float s_k[96][64];     // 24,576 B
  threadgroup float s_q[16][64];     //  4,096 B (2 halves of 16 rows for Q*K^T)
  threadgroup float s_tile[4][64];   //  1,024 B (per-sg 8x8 tile epilogue)

  for (uint idx = tid; idx < 96u * 64u; idx += 128u) {
    const uint i = idx >> 6u;
    const uint d = idx & 63u;
    float v = 0.0f;
    if (i < asteps) {
      const ulong sub = ulong(tk.tok_off) * 3ul + ulong(i);
      v = a.k_norm[(sub * 8ul + ulong(kh)) * 64ul + ulong(d)];
    }
    s_k[i][d] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 1. K * K^T [96, 96] via simdgroup_float8x8 (hardware transpose on B!).
  device float* kk_dst = a.out_kk + (ulong(ctask) * 8ul + ulong(kh)) * 9216ul;
  for (uint tile_id = sg; tile_id < 144u; tile_id += 4u) {
    const uint tr = tile_id / 12u;
    const uint tc = tile_id % 12u;
    if (tr >= tc) {
      simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (uint kd = 0u; kd < 64u; kd += 8u) {
        simdgroup_float8x8 mA, mB;
        simdgroup_load(mA, &s_k[tr * 8u][kd], 64ul, ulong2(0, 0), false);
        simdgroup_load(mB, &s_k[tc * 8u][kd], 64ul, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, mA, mB, acc);
      }
      simdgroup_store(acc, &s_tile[sg][0], 8ul, ulong2(0, 0), false);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint k = lane; k < 64u; k += 32u) {
        const uint r = tr * 8u + (k >> 3u);
        const uint c = tc * 8u + (k & 7u);
        kk_dst[ulong(r) * 96ul + ulong(c)] = (c < r && r < asteps) ? s_tile[sg][k] : 0.0f;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      for (uint k = lane; k < 64u; k += 32u) {
        const uint r = tr * 8u + (k >> 3u);
        const uint c = tc * 8u + (k & 7u);
        kk_dst[ulong(r) * 96ul + ulong(c)] = 0.0f;
      }
    }
  }

  // 2. Q * K^T [32, 96] in 2 halves of 16 Q-rows.
  device float* qk_dst = a.out_qk + (ulong(ctask) * 8ul + ulong(kh)) * 3072ul;
  for (uint qh_half = 0u; qh_half < 2u; ++qh_half) {
    const uint t_off = qh_half * 16u;
    for (uint idx = tid; idx < 16u * 64u; idx += 128u) {
      const uint t_loc = idx >> 6u;
      const uint d = idx & 63u;
      const uint t = t_off + t_loc;
      s_q[t_loc][d] = (t < tk.chunk_len)
                          ? a.q_norm[(ulong(tk.tok_off + t) * 8ul + ulong(kh)) * 64ul + ulong(d)]
                          : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tile_id = sg; tile_id < 24u; tile_id += 4u) {
      const uint tr = tile_id / 12u;  // 0..1
      const uint tc = tile_id % 12u;  // 0..11
      simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (uint kd = 0u; kd < 64u; kd += 8u) {
        simdgroup_float8x8 mA, mB;
        simdgroup_load(mA, &s_q[tr * 8u][kd], 64ul, ulong2(0, 0), false);
        simdgroup_load(mB, &s_k[tc * 8u][kd], 64ul, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, mA, mB, acc);
      }
      simdgroup_store(acc, &s_tile[sg][0], 8ul, ulong2(0, 0), false);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint k = lane; k < 64u; k += 32u) {
        const uint t = t_off + tr * 8u + (k >> 3u);
        const uint j = tc * 8u + (k & 7u);
        qk_dst[ulong(t) * 96ul + ulong(j)] =
            (t < tk.chunk_len && j <= (t * 3u + 2u)) ? s_tile[sg][k] : 0.0f;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct Dory2GdpWy32SolveArgs {
  device const float*              k_norm;
  device const float*              v_conv;
  device const float*              decay;
  device const float*              beta;
  device const float*              gram_kk;
  device const Dory2Wy32ChunkTask* tasks;
  device float*                    out_u;
  device float*                    out_w;
  uint                             total_chunks;
  uint                             v_stride;
};

// Zero-spill Hardware AMX Block-16 Compact-WY32 triangular solver!
// Off-diagonal 16 x r0 x 32 updates run on simdgroup_float8x8 AMX (90% of FLOPs!);
// only the tiny 16x16 diagonal triangle runs scalar forward-sub in TG memory!
// Grid: (96, total_chunks, 3), Block: (128, 1, 1) (4 simdgroups).
// TG mem: s_X[96][32] (12,288) + s_L_blk[16][96] (6,144) + s_g_pair[32][32] (4,096)
//       + s_tile[4][64] (1,024) + s_d_tok[32] (128) + s_g_init[32] (128) = 23,808 B (<= 32 KiB)!
kernel void k_dory2_gdp_wy32_solve(
    constant Dory2GdpWy32SolveArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const uint vh = tgid.x;
  const uint ctask = tgid.y;
  const uint strip = tgid.z;  // 0=U[0..31], 1=W[0..31], 2=W[32..63]
  if (vh >= 96u || ctask >= a.total_chunks || strip >= 3u) return;
  const uint kh = vh / 12u;
  const uint lane = tid & 31u;

  const Dory2Wy32ChunkTask tk = a.tasks[ctask];
  const uint clen = tk.chunk_len;
  const uint asteps = clen * 3u;

  threadgroup float s_d_tok[32];
  threadgroup float s_g_init[32];
  threadgroup float s_g_pair[32][32];
  threadgroup float s_L_blk[16][96];
  threadgroup float s_X[96][32];
  threadgroup float s_tile[4][64];

  if (tid < 32u) {
    s_d_tok[tid] = (tid < clen)
                       ? a.decay[ulong(tk.tok_off + tid) * 96ul + ulong(vh)]
                       : 1.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float p = 1.0f;
    for (uint t = 0u; t < 32u; ++t) { p *= s_d_tok[t]; s_g_init[t] = p; }
  }
  if (tid < 32u) {
    for (uint t_hi = 0u; t_hi < tid; ++t_hi) s_g_pair[t_hi][tid] = 0.0f;
    s_g_pair[tid][tid] = 1.0f;
    float p = 1.0f;
    for (uint t_hi = tid + 1u; t_hi < 32u; ++t_hi) {
      p *= s_d_tok[t_hi];
      s_g_pair[t_hi][tid] = p;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < 96u * 32u; idx += 128u) {
    const uint i = idx >> 5u;
    const uint col = idx & 31u;
    float v0 = 0.0f;
    if (i < asteps) {
      const uint ti = i / 3u;
      const uint ui = i % 3u;
      const ulong sub_i = ulong(tk.tok_off) * 3ul + ulong(i);
      const float bi = a.beta[sub_i * 96ul + ulong(vh)];
      if (strip == 0u) {
        const float v = a.v_conv[ulong(tk.tok_off + ti) * ulong(a.v_stride) +
                                 ulong(ui * 96u + vh) * 32ul + ulong(col)];
        v0 = bi * v;
      } else {
        const uint d = (strip - 1u) * 32u + col;
        const float k = a.k_norm[(sub_i * 8ul + ulong(kh)) * 64ul + ulong(d)];
        v0 = (bi * s_g_init[ti]) * k;
      }
    }
    s_X[i][col] = v0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float* kk_base = a.gram_kk + (ulong(ctask) * 8ul + ulong(kh)) * 9216ul;

  for (uint b = 0u; b < 6u; ++b) {
    const uint r0 = b * 16u;
    if (r0 >= asteps) break;
    const uint r_lim = min(r0 + 16u, asteps);

    for (uint idx = tid; idx < 1536u; idx += 128u) {
      const uint lr = idx / 96u;
      const uint j = idx % 96u;
      const uint i = r0 + lr;
      float lv = 0.0f;
      if (i < r_lim && j < i) {
        const ulong sub_i = ulong(tk.tok_off) * 3ul + ulong(i);
        const float bi = a.beta[sub_i * 96ul + ulong(vh)];
        lv = bi * s_g_pair[i / 3u][j / 3u] * kk_base[ulong(i) * 96ul + ulong(j)];
      }
      s_L_blk[lr][j] = lv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Hardware AMX off-diagonal block update: s_X[r0..r0+15, 0..31] -= s_L_blk[0..15, 0..r0-1] @ s_X[0..r0-1, 0..31]!
    if (b > 0u) {
      const uint tc = sg;  // 4 simdgroups own the 4 8-col tiles tc=0..3
      for (uint tr = 0u; tr < 2u; ++tr) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kb = 0u; kb < r0; kb += 8u) {
          simdgroup_float8x8 mL, mX;
          simdgroup_load(mL, &s_L_blk[tr * 8u][kb], 96ul, ulong2(0, 0), false);
          simdgroup_load(mX, &s_X[kb][tc * 8u], 32ul, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(acc, mL, mX, acc);
        }
        simdgroup_store(acc, &s_tile[sg][0], 8ul, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < 64u; k += 32u) {
          const uint ii = r0 + tr * 8u + (k >> 3u);
          const uint cc = tc * 8u + (k & 7u);
          if (ii < r_lim) s_X[ii][cc] -= s_tile[sg][k];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Tiny 16x16 diagonal triangle forward-substitution (sg 0 owns all 32 columns!).
    if (sg == 0u) {
      for (uint lr = 1u; lr < (r_lim - r0); ++lr) {
        const uint i = r0 + lr;
        float acc = s_X[i][lane];
        for (uint lj = 0u; lj < lr; ++lj) {
          acc = fma(-s_L_blk[lr][r0 + lj], s_X[r0 + lj][lane], acc);
        }
        s_X[i][lane] = acc;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (strip == 0u) {
    device float* u_dst = a.out_u + (ulong(vh) * ulong(a.total_chunks) + ulong(ctask)) * 3072ul;
    for (uint idx = tid; idx < 96u * 32u; idx += 128u) {
      u_dst[idx] = s_X[idx >> 5u][idx & 31u];
    }
  } else {
    const uint d0 = (strip - 1u) * 32u;
    device float* w_dst = a.out_w + (ulong(vh) * ulong(a.total_chunks) + ulong(ctask)) * 6144ul;
    for (uint idx = tid; idx < 96u * 32u; idx += 128u) {
      w_dst[ulong(idx >> 5u) * 64ul + ulong(d0 + (idx & 31u))] = s_X[idx >> 5u][idx & 31u];
    }
  }
}

struct Dory2GdpWy32PropPackedArgs {
  device const float*                q_norm;
  device const float*                k_norm;
  device const float*                decay;
  device const float*                gram_qk;
  device const float*                wy_u;
  device const float*                wy_w;
  device const ulong*                slot_gdp_s_ptrs;
  device const Dory2PackedSliceMeta* slices;
  device const uint*                 slice_task_base;
  device float*                      readout_out;
  uint                               total_chunks;
  uint                               n_slices;
  uint                               vgdp;
};

// Zero-spill Hardware AMX (simdgroup_float8x8) Chunkwise Compact-WY32 state propagation!
// All 4 GEMMs (W@S, Q@S, QK@delta, K^T@delta) run on hardware AMX with 28.25 KiB TG mem!
// Grid: (96, n_slices, 1), Block: (128, 1, 1) (4 simdgroups).
kernel void k_dory2_gdp_wy32_prop_packed(
    constant Dory2GdpWy32PropPackedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const uint vh = tgid.x;
  const uint si = tgid.y;
  if (vh >= 96u || si >= a.n_slices) return;
  const uint kh = vh / 12u;
  const uint lane = tid & 31u;

  const Dory2PackedSliceMeta sl = a.slices[si];
  if (sl.tok_len == 0u) return;

  device float* sh =
      reinterpret_cast<device float*>(a.slot_gdp_s_ptrs[sl.slot]) +
      (ulong(a.vgdp) * 96ul + ulong(vh)) * 2048ul;

  threadgroup float s_S[64][32];       //  8,192 B
  threadgroup float s_delta[96][32];   // 12,288 B
  threadgroup float s_g_pair[32][32];  //  4,096 B
  threadgroup float s_qk_s[8][96];     //  3,072 B
  threadgroup float s_tile[4][64];     //  1,024 B
  threadgroup float s_d_tok[32];       //    128 B
  threadgroup float s_g_init[32];      //    128 B
  // Total TG mem = 28,928 B (28.25 KiB <= 32 KiB)!

  for (uint idx = tid; idx < 2048u; idx += 128u) {
    s_S[idx >> 5u][idx & 31u] = sh[idx];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_chunks = (sl.tok_len + 31u) / 32u;
  const uint base_task = a.slice_task_base[si];

  for (uint ci = 0u; ci < n_chunks; ++ci) {
    const uint t0 = sl.tok_off + ci * 32u;
    const uint clen = min(32u, sl.tok_off + sl.tok_len - t0);
    const uint asteps = clen * 3u;
    const uint ctask = base_task + ci;

    if (tid < 32u) {
      s_d_tok[tid] = (tid < clen)
                         ? a.decay[ulong(t0 + tid) * 96ul + ulong(vh)]
                         : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float p = 1.0f;
      for (uint t = 0u; t < 32u; ++t) { p *= s_d_tok[t]; s_g_init[t] = p; }
    }
    if (tid < 32u) {
      for (uint t_hi = 0u; t_hi < tid; ++t_hi) s_g_pair[t_hi][tid] = 0.0f;
      s_g_pair[tid][tid] = 1.0f;
      float p = 1.0f;
      for (uint t_hi = tid + 1u; t_hi < 32u; ++t_hi) {
        p *= s_d_tok[t_hi];
        s_g_pair[t_hi][tid] = p;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* u_mat = a.wy_u + (ulong(vh) * ulong(a.total_chunks) + ulong(ctask)) * 3072ul;
    device const float* w_mat = a.wy_w + (ulong(vh) * ulong(a.total_chunks) + ulong(ctask)) * 6144ul;
    device const float* qk_mat = a.gram_qk + (ulong(ctask) * 8ul + ulong(kh)) * 3072ul;

    // 1. s_delta[96, 32] = U[96, 32] - W[96, 64] @ s_S[64, 32] via simdgroup_float8x8 AMX!
    const uint n_tr = (asteps + 7u) >> 3u;
    for (uint tile_id = sg; tile_id < n_tr * 4u; tile_id += 4u) {
      const uint tr = tile_id >> 2u;
      const uint tc = tile_id & 3u;
      simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (uint kd = 0u; kd < 64u; kd += 8u) {
        simdgroup_float8x8 mW, mS;
        simdgroup_load(mW, w_mat + ulong(tr * 8u) * 64ul + ulong(kd), 64ul, ulong2(0, 0), false);
        simdgroup_load(mS, &s_S[kd][tc * 8u], 32ul, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc, mW, mS, acc);
      }
      simdgroup_store(acc, &s_tile[sg][0], 8ul, ulong2(0, 0), false);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint k = lane; k < 64u; k += 32u) {
        const uint ii = tr * 8u + (k >> 3u);
        const uint cc = tc * 8u + (k & 7u);
        s_delta[ii][cc] = (ii < asteps) ? (u_mat[ulong(ii) * 32ul + ulong(cc)] - s_tile[sg][k]) : 0.0f;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint idx = tid + n_tr * 256u; idx < 3072u; idx += 128u) {
      s_delta[idx >> 5u][idx & 31u] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Readout[clen, 32] = g_init * (Q[clen, 64] @ s_S[64, 32]) + (g_pair * QK) @ s_delta[96, 32] via AMX!
    const uint n_qtr = (clen + 7u) >> 3u;
    const uint n_k12 = (asteps + 7u) >> 3u;
    for (uint qtr = 0u; qtr < n_qtr; ++qtr) {
      const uint t_base = qtr * 8u;
      for (uint idx = tid; idx < 8u * 96u; idx += 128u) {
        const uint lr = idx / 96u;
        const uint j = idx % 96u;
        const uint t = t_base + lr;
        s_qk_s[lr][j] = (t < clen && j < asteps)
                            ? (s_g_pair[t][j / 3u] * qk_mat[ulong(t) * 96ul + ulong(j)])
                            : 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 4 simdgroups own the 4 column tiles tc = 0..3 of readout[t_base..t_base+7, 0..31]!
      const uint tc = sg;
      simdgroup_float8x8 acc_q = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      device const float* q_base = a.q_norm + (ulong(t0 + t_base) * 8ul + ulong(kh)) * 64ul;
      if (t_base + 8u <= clen) {
        for (uint kd = 0u; kd < 64u; kd += 8u) {
          simdgroup_float8x8 mQ, mS;
          simdgroup_load(mQ, q_base + ulong(kd), 512ul, ulong2(0, 0), false);
          simdgroup_load(mS, &s_S[kd][tc * 8u], 32ul, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(acc_q, mQ, mS, acc_q);
        }
      } else {
        // Tail strip (<8 tokens): stage Q rows safely into s_tile[sg] or compute directly.
        simdgroup_store(acc_q, &s_tile[sg][0], 8ul, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < 64u; k += 32u) {
          const uint lr = k >> 3u;
          const uint cc = tc * 8u + (k & 7u);
          float qs = 0.0f;
          if (t_base + lr < clen) {
            device const float* qv = a.q_norm + (ulong(t0 + t_base + lr) * 8ul + ulong(kh)) * 64ul;
            for (uint d = 0u; d < 64u; ++d) qs = fma(qv[d], s_S[d][cc], qs);
          }
          s_tile[sg][k] = qs;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(acc_q, &s_tile[sg][0], 8ul, ulong2(0, 0), false);
      }

      simdgroup_float8x8 acc_d = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (uint kb = 0u; kb < n_k12; ++kb) {
        simdgroup_float8x8 mQK, mD;
        simdgroup_load(mQK, &s_qk_s[0][kb * 8u], 96ul, ulong2(0, 0), false);
        simdgroup_load(mD, &s_delta[kb * 8u][tc * 8u], 32ul, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc_d, mQK, mD, acc_d);
      }

      simdgroup_store(acc_q, &s_tile[sg][0], 8ul, ulong2(0, 0), false);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      float q_loc[2];
      q_loc[0] = s_tile[sg][lane];
      q_loc[1] = s_tile[sg][lane + 32u];
      simdgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_store(acc_d, &s_tile[sg][0], 8ul, ulong2(0, 0), false);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint p = 0u; p < 2u; ++p) {
        const uint k = lane + p * 32u;
        const uint t = t_base + (k >> 3u);
        const uint cc = tc * 8u + (k & 7u);
        if (t < clen) {
          a.readout_out[(ulong(t0 + t) * 96ul + ulong(vh)) * 32ul + ulong(cc)] =
              fma(s_g_init[t], q_loc[p], s_tile[sg][k]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Chunk-end state update: s_S[64, 32] = g_all * s_S + K^T[64, 96] @ (g_pair * s_delta)[96, 32] via AMX!
    const uint t_last = clen - 1u;
    const float g_all = s_g_init[t_last];
    for (uint idx = tid; idx < asteps * 32u; idx += 128u) {
      const uint j = idx >> 5u;
      const uint c = idx & 31u;
      s_delta[j][c] *= s_g_pair[t_last][j / 3u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 32 tiles of 8x8 for s_S[64, 32]: 8 tiles per simdgroup!
    device const float* k_base = a.k_norm + (ulong(t0) * 3ul * 8ul + ulong(kh)) * 64ul;
    for (uint tile_id = sg; tile_id < 32u; tile_id += 4u) {
      const uint tr = tile_id >> 2u;  // 0..7 (K-dim block of 8)
      const uint tc = tile_id & 3u;   // 0..3 (V-dim block of 8)
      simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (uint kb = 0u; kb < n_k12; ++kb) {
        const uint j0 = kb * 8u;
        simdgroup_float8x8 mK, mD;
        if (j0 + 8u <= asteps) {
          simdgroup_load(mK, k_base + ulong(j0) * 512ul + ulong(tr * 8u), 512ul, ulong2(0, 0), true);
        } else {
          // Tail j block: load safely into s_tile[sg] transposed!
          for (uint k = lane; k < 64u; k += 32u) {
            const uint dk = k >> 3u;
            const uint jl = k & 7u;
            s_tile[sg][k] = (j0 + jl < asteps)
                                ? k_base[ulong(j0 + jl) * 512ul + ulong(tr * 8u + dk)]
                                : 0.0f;
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
          simdgroup_load(mK, &s_tile[sg][0], 8ul, ulong2(0, 0), false);
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_load(mD, &s_delta[j0][tc * 8u], 32ul, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc, mK, mD, acc);
      }
      simdgroup_store(acc, &s_tile[sg][0], 8ul, ulong2(0, 0), false);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint k = lane; k < 64u; k += 32u) {
        const uint kd = tr * 8u + (k >> 3u);
        const uint cc = tc * 8u + (k & 7u);
        s_S[kd][cc] = fma(g_all, s_S[kd][cc], s_tile[sg][k]);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint idx = tid; idx < 2048u; idx += 128u) {
    sh[idx] = s_S[idx >> 5u][idx & 31u];
  }
}

// ---------------------------------------------------------------------------
// 11. Wave-2 Native 6.00-bpw T5P5 4-Way Multi-Output Fusion (M=1 GEMV & M=2..8 AMX)
//     Eliminates the +33.3% unpacked-INT8 DRAM bandwidth tax while keeping
//     full 4-way super-projection fusion (GDP v+k+q+z, FullAttn q+k+v) at 0 ULP diff!
// ---------------------------------------------------------------------------

struct Dory2Fitq2T5p5MultiOutArgs {
  device const uint*   tiles[4];
  device const float*  s_eff[4];
  device const float*  bias[4];
  device float*        y[4];
  uint                 rows[4];
  uint                 out_stride[4];
  uint                 col_offset[4];
  uint                 tg_prefix[5];
  device const char*   x_q8;
  device const float2* x_ds;
  uint                 n_mats;
  uint                 K_pad;
  uint                 batch;
  uint                 add_mode;
};

// Native 6.00-bpw T5P5 M=1 4-way multi-output GEMV (tile_r = 32, 0 ULP diff vs k_dory2_gemv_fitq2_t5p5).
// Grid: (tg_prefix[n_mats], batch, 1), Block: (128, 1, 1).
kernel void k_dory2_gemv_fitq2_t5p5_quad(
    constant Dory2Fitq2T5p5MultiOutArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  uint mi_mat = 0u;
  const uint gx = tgid.x;
  if (a.n_mats > 1u && gx >= a.tg_prefix[1]) mi_mat = 1u;
  if (a.n_mats > 2u && gx >= a.tg_prefix[2]) mi_mat = 2u;
  if (a.n_mats > 3u && gx >= a.tg_prefix[3]) mi_mat = 3u;
  const uint local_tgx = gx - a.tg_prefix[mi_mat];

  const uint rows = a.rows[mi_mat];
  const uint tiles_r = rows >> 4u;
  const uint tr0 = local_tgx << 1u;
  const uint m = tgid.y;
  if (tr0 >= tiles_r || m >= a.batch) return;
  const uint tr1 = tr0 + 1u;
  const bool has_t1 = (tr1 < tiles_r);

  const uint wg_k = tid >> 4u;  // 0..7
  const uint r = tid & 15u;     // 0..15 row inside 16x16 tile
  const uint n_ksup = a.K_pad >> 7u;
  const ulong row_stride = ulong(a.K_pad >> 4u) * 44ul;
  device const uint* mat_tiles = a.tiles[mi_mat];
  device const uint* rt0 = mat_tiles + ulong(tr0) * row_stride;
  device const uint* rt1 = has_t1 ? (mat_tiles + ulong(tr1) * row_stride) : rt0;
  device const uint4* x4 = (device const uint4*)(a.x_q8 + ulong(m) * ulong(a.K_pad));
  device const float2* xm_ds = a.x_ds + ulong(m) * ulong(n_ksup);

  threadgroup uint s_w[2][8][352];
  threadgroup uint* sw0 = s_w[0][wg_k];
  threadgroup uint* sw1 = s_w[1][wg_k];

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint ks = wg_k; ks < n_ksup; ks += 8u) {
    dory2_fitq2_copy_ksup_t5p5_16(sw0, rt0 + ulong(ks) * 352ul, r);
    if (has_t1) dory2_fitq2_copy_ksup_t5p5_16(sw1, rt1 + ulong(ks) * 352ul, r);
    const float2 ds = xm_ds[ks];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    int isum0 = 0;
    int isum1 = 0;
    const ulong x_base = ulong(ks) << 3u;
#pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
      const uint4 xv = x4[x_base + ulong(t)];
      const uint4 w0 = dory2_fitq2_dec16_t5p5_tg(sw0 + t * 44u, r);
      isum0 += dory2_sdot16(w0, xv);
      if (has_t1) {
        const uint4 w1 = dory2_fitq2_dec16_t5p5_tg(sw1 + t * 44u, r);
        isum1 += dory2_sdot16(w1, xv);
      }
    }
    acc0 = fma(ds.x, float(isum0), acc0);
    if (has_t1) acc1 = fma(ds.x, float(isum1), acc1);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* s_red = (threadgroup float*)s_w;
  s_red[wg_k * 16u + r] = acc0;
  s_red[128u + wg_k * 16u + r] = acc1;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float* se_ptr = a.s_eff[mi_mat];
  device const float* b_ptr = a.bias[mi_mat];
  device float* y_ptr = a.y[mi_mat];
  const uint out_st = a.out_stride[mi_mat];
  const uint col_off = a.col_offset[mi_mat];
  const uint stride = (out_st > 0u) ? out_st : rows;
  if (wg_k == 0u) {
    float sum0 = 0.0f;
    for (uint k = 0u; k < 8u; ++k) sum0 += s_red[k * 16u + r];
    const uint n0 = (tr0 << 4u) + r;
    if (n0 < rows) {
      const float v0 = sum0 * se_ptr[n0] + ((b_ptr != nullptr) ? b_ptr[n0] : 0.0f);
      const ulong oi = ulong(m) * ulong(stride) + ulong(col_off + n0);
      y_ptr[oi] = (a.add_mode != 0u) ? (y_ptr[oi] + v0) : v0;
    }
  } else if (wg_k == 1u && has_t1) {
    float sum1 = 0.0f;
    for (uint k = 0u; k < 8u; ++k) sum1 += s_red[128u + k * 16u + r];
    const uint n1 = (tr1 << 4u) + r;
    if (n1 < rows) {
      const float v1 = sum1 * se_ptr[n1] + ((b_ptr != nullptr) ? b_ptr[n1] : 0.0f);
      const ulong oi = ulong(m) * ulong(stride) + ulong(col_off + n1);
      y_ptr[oi] = (a.add_mode != 0u) ? (y_ptr[oi] + v1) : v1;
    }
  }
}

// Native 6.00-bpw T5P5 M=2..8 4-way multi-output Hardware AMX GEMM (tile_r = 32, BM = 8).
// Uses exact 8-bucket even/odd K-superblock reduction -> 0 ULP diff vs k_dory2_gemv_fitq2_t5p5!
// Grid: (tg_prefix[n_mats], ceil(batch / 8), 1), Block: (128, 1, 1).
kernel void k_dory2_gemm_fitq2_t5p5_m8_amx_quad(
    constant Dory2Fitq2T5p5MultiOutArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  uint mi_mat = 0u;
  const uint gx = tgid.x;
  if (a.n_mats > 1u && gx >= a.tg_prefix[1]) mi_mat = 1u;
  if (a.n_mats > 2u && gx >= a.tg_prefix[2]) mi_mat = 2u;
  if (a.n_mats > 3u && gx >= a.tg_prefix[3]) mi_mat = 3u;
  const uint local_tgx = gx - a.tg_prefix[mi_mat];

  const uint rows = a.rows[mi_mat];
  const uint tiles_r = rows >> 4u;
  const uint tr0 = local_tgx << 1u;
  const uint m_base = tgid.y * 8u;
  if (tr0 >= tiles_r || m_base >= a.batch) return;
  const uint m_cnt = min(8u, a.batch - m_base);
  const uint tr1 = tr0 + 1u;
  const bool has_t1 = (tr1 < tiles_r);
  const uint lane = tid & 31u;

  const uint n_ksup = a.K_pad >> 7u;
  const ulong row_stride = ulong(a.K_pad >> 4u) * 44ul;
  device const uint* mat_tiles = a.tiles[mi_mat];
  device const uint* rt0 = mat_tiles + ulong(tr0) * row_stride;
  device const uint* rt1 = has_t1 ? (mat_tiles + ulong(tr1) * row_stride) : rt0;

  threadgroup uint  s_raw[4][2][44];
  threadgroup half  sW[4][32][16];
  threadgroup half  sX[4][8][16];
  threadgroup float sC[4][8][32];

  const uint xr = lane >> 2u;
  const uint xc = (lane & 3u) << 2u;
  const bool x_ok = (xr < m_cnt);
  const uint w_half = lane >> 4u;
  const uint w_row = lane & 15u;
  const bool w_ok = (w_half == 0u) || has_t1;

  float ev0 = 0.0f, ev1 = 0.0f, ev2 = 0.0f, ev3 = 0.0f;
  float ev4 = 0.0f, ev5 = 0.0f, ev6 = 0.0f, ev7 = 0.0f;
  float od0 = 0.0f, od1 = 0.0f, od2 = 0.0f, od3 = 0.0f;
  float od4 = 0.0f, od5 = 0.0f, od6 = 0.0f, od7 = 0.0f;

  for (uint ks = sg; ks < n_ksup; ks += 4u) {
    simdgroup_float8x8 ks_acc[4];
#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      ks_acc[in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const ulong ks_tile_base = ulong(ks) * 352ul;
    const ulong ks_col_base = ulong(ks) << 7u;
#pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
      const ulong t_off = ks_tile_base + ulong(t) * 44ul;
      s_raw[sg][0][lane] = rt0[t_off + ulong(lane)];
      if (lane < 12u) s_raw[sg][0][lane + 32u] = rt0[t_off + ulong(lane + 32u)];
      if (has_t1) {
        s_raw[sg][1][lane] = rt1[t_off + ulong(lane)];
        if (lane < 12u) s_raw[sg][1][lane + 32u] = rt1[t_off + ulong(lane + 32u)];
      }

      const uint pk = x_ok ? *((device const uint*)(
          a.x_q8 + ulong(m_base + xr) * ulong(a.K_pad) + ks_col_base + (ulong(t) << 4u) + ulong(xc)))
                           : 0u;
      *((threadgroup half4*)(&sX[sg][xr][xc])) = dory2_unpack_i8x4_h4(pk);
      simdgroup_barrier(mem_flags::mem_threadgroup);

      threadgroup half4* dw = (threadgroup half4*)(&sW[sg][lane][0]);
      if (w_ok) {
        const uint4 wq = dory2_fitq2_dec16_t5p5_tg(s_raw[sg][w_half], w_row);
        dw[0] = dory2_unpack_i8x4_h4(wq.x);
        dw[1] = dory2_unpack_i8x4_h4(wq.y);
        dw[2] = dory2_unpack_i8x4_h4(wq.z);
        dw[3] = dory2_unpack_i8x4_h4(wq.w);
      } else {
        dw[0] = half4(0.0h); dw[1] = half4(0.0h);
        dw[2] = half4(0.0h); dw[3] = half4(0.0h);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (uint sub = 0u; sub < 16u; sub += 8u) {
        simdgroup_half8x8 fa;
        simdgroup_load(fa, &sX[sg][0][sub], 16, ulong2(0, 0), false);
#pragma unroll
        for (uint in = 0u; in < 4u; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, &sW[sg][in * 8u][sub], 16, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(ks_acc[in], fa, fb, ks_acc[in]);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (uint in = 0u; in < 4u; ++in) {
      simdgroup_store(ks_acc[in], &sC[sg][0][in * 8u], 32, ulong2(0, 0), false);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float sc0 = a.x_ds[ulong(m_base + 0u) * ulong(n_ksup) + ulong(ks)].x;
    const float sc1 = (1u < m_cnt) ? a.x_ds[ulong(m_base + 1u) * ulong(n_ksup) + ulong(ks)].x : 0.0f;
    const float sc2 = (2u < m_cnt) ? a.x_ds[ulong(m_base + 2u) * ulong(n_ksup) + ulong(ks)].x : 0.0f;
    const float sc3 = (3u < m_cnt) ? a.x_ds[ulong(m_base + 3u) * ulong(n_ksup) + ulong(ks)].x : 0.0f;
    const float sc4 = (4u < m_cnt) ? a.x_ds[ulong(m_base + 4u) * ulong(n_ksup) + ulong(ks)].x : 0.0f;
    const float sc5 = (5u < m_cnt) ? a.x_ds[ulong(m_base + 5u) * ulong(n_ksup) + ulong(ks)].x : 0.0f;
    const float sc6 = (6u < m_cnt) ? a.x_ds[ulong(m_base + 6u) * ulong(n_ksup) + ulong(ks)].x : 0.0f;
    const float sc7 = (7u < m_cnt) ? a.x_ds[ulong(m_base + 7u) * ulong(n_ksup) + ulong(ks)].x : 0.0f;
    if ((ks & 4u) == 0u) {
      ev0 = fma(sc0, sC[sg][0][lane], ev0);
      ev1 = fma(sc1, sC[sg][1][lane], ev1);
      ev2 = fma(sc2, sC[sg][2][lane], ev2);
      ev3 = fma(sc3, sC[sg][3][lane], ev3);
      ev4 = fma(sc4, sC[sg][4][lane], ev4);
      ev5 = fma(sc5, sC[sg][5][lane], ev5);
      ev6 = fma(sc6, sC[sg][6][lane], ev6);
      ev7 = fma(sc7, sC[sg][7][lane], ev7);
    } else {
      od0 = fma(sc0, sC[sg][0][lane], od0);
      od1 = fma(sc1, sC[sg][1][lane], od1);
      od2 = fma(sc2, sC[sg][2][lane], od2);
      od3 = fma(sc3, sC[sg][3][lane], od3);
      od4 = fma(sc4, sC[sg][4][lane], od4);
      od5 = fma(sc5, sC[sg][5][lane], od5);
      od6 = fma(sc6, sC[sg][6][lane], od6);
      od7 = fma(sc7, sC[sg][7][lane], od7);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* sC_od = (threadgroup float*)(&sW[0][0][0]);
  sC[sg][0][lane] = ev0; sC[sg][1][lane] = ev1; sC[sg][2][lane] = ev2; sC[sg][3][lane] = ev3;
  sC[sg][4][lane] = ev4; sC[sg][5][lane] = ev5; sC[sg][6][lane] = ev6; sC[sg][7][lane] = ev7;
  sC_od[(sg * 8u + 0u) * 32u + lane] = od0;
  sC_od[(sg * 8u + 1u) * 32u + lane] = od1;
  sC_od[(sg * 8u + 2u) * 32u + lane] = od2;
  sC_od[(sg * 8u + 3u) * 32u + lane] = od3;
  sC_od[(sg * 8u + 4u) * 32u + lane] = od4;
  sC_od[(sg * 8u + 5u) * 32u + lane] = od5;
  sC_od[(sg * 8u + 6u) * 32u + lane] = od6;
  sC_od[(sg * 8u + 7u) * 32u + lane] = od7;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint gn = (tr0 << 4u) + lane;
  if (gn < rows) {
    device const float* se_ptr = a.s_eff[mi_mat];
    device const float* b_ptr = a.bias[mi_mat];
    device float* y_ptr = a.y[mi_mat];
    const uint out_st = a.out_stride[mi_mat];
    const uint col_off = a.col_offset[mi_mat];
    const float se = se_ptr[gn];
    const float bv = (b_ptr != nullptr) ? b_ptr[gn] : 0.0f;
    const uint stride = (out_st > 0u) ? out_st : rows;
    for (uint mi = sg; mi < m_cnt; mi += 4u) {
      float sum = 0.0f;
      sum += sC[0][mi][lane];
      sum += sC[1][mi][lane];
      sum += sC[2][mi][lane];
      sum += sC[3][mi][lane];
      sum += sC_od[(0u * 8u + mi) * 32u + lane];
      sum += sC_od[(1u * 8u + mi) * 32u + lane];
      sum += sC_od[(2u * 8u + mi) * 32u + lane];
      sum += sC_od[(3u * 8u + mi) * 32u + lane];
      const float v = sum * se + bv;
      const ulong oi = ulong(m_base + mi) * ulong(stride) + ulong(col_off + gn);
      y_ptr[oi] = (a.add_mode != 0u) ? (y_ptr[oi] + v) : v;
    }
  }
}

// Non-AMX SIMD multi-row fallback for ANNUL_DORY2_M8_AMX=0 (4 batch rows, tile_r = 32, 0 ULP diff).
// Grid: (tg_prefix[n_mats], ceil(batch / 4), 1), Block: (128, 1, 1).
kernel void k_dory2_gemv_fitq2_t5p5_multi_quad(
    constant Dory2Fitq2T5p5MultiOutArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  uint mi_mat = 0u;
  const uint gx = tgid.x;
  if (a.n_mats > 1u && gx >= a.tg_prefix[1]) mi_mat = 1u;
  if (a.n_mats > 2u && gx >= a.tg_prefix[2]) mi_mat = 2u;
  if (a.n_mats > 3u && gx >= a.tg_prefix[3]) mi_mat = 3u;
  const uint local_tgx = gx - a.tg_prefix[mi_mat];

  const uint rows = a.rows[mi_mat];
  const uint tiles_r = rows >> 4u;
  const uint tr0 = local_tgx << 1u;
  const uint m_base = tgid.y * 4u;
  if (tr0 >= tiles_r || m_base >= a.batch) return;
  const uint m_cnt = min(4u, a.batch - m_base);
  const uint tr1 = tr0 + 1u;
  const bool has_t1 = (tr1 < tiles_r);

  const uint wg_k = tid >> 4u;
  const uint r = tid & 15u;
  const uint n_ksup = a.K_pad >> 7u;
  const ulong row_stride = ulong(a.K_pad >> 4u) * 44ul;
  device const uint* mat_tiles = a.tiles[mi_mat];
  device const uint* rt0 = mat_tiles + ulong(tr0) * row_stride;
  device const uint* rt1 = has_t1 ? (mat_tiles + ulong(tr1) * row_stride) : rt0;

  threadgroup uint s_w[2][8][352];
  threadgroup uint* sw0 = s_w[0][wg_k];
  threadgroup uint* sw1 = s_w[1][wg_k];

  float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
  float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

  for (uint ks = wg_k; ks < n_ksup; ks += 8u) {
    dory2_fitq2_copy_ksup_t5p5_16(sw0, rt0 + ulong(ks) * 352ul, r);
    if (has_t1) dory2_fitq2_copy_ksup_t5p5_16(sw1, rt1 + ulong(ks) * 352ul, r);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    int s00 = 0, s01 = 0, s02 = 0, s03 = 0;
    int s10 = 0, s11 = 0, s12 = 0, s13 = 0;
    const ulong x_base = ulong(ks) << 3u;
#pragma unroll
    for (uint t = 0u; t < 8u; ++t) {
      const uint4 w0 = dory2_fitq2_dec16_t5p5_tg(sw0 + t * 44u, r);
      const uint4 w1 = has_t1 ? dory2_fitq2_dec16_t5p5_tg(sw1 + t * 44u, r) : uint4(0u);
      const uint4 x0 = ((device const uint4*)(a.x_q8 + ulong(m_base + 0u) * ulong(a.K_pad)))[x_base + t];
      s00 += dory2_sdot16(w0, x0);
      if (has_t1) s10 += dory2_sdot16(w1, x0);
      if (m_cnt > 1u) {
        const uint4 x1 = ((device const uint4*)(a.x_q8 + ulong(m_base + 1u) * ulong(a.K_pad)))[x_base + t];
        s01 += dory2_sdot16(w0, x1);
        if (has_t1) s11 += dory2_sdot16(w1, x1);
      }
      if (m_cnt > 2u) {
        const uint4 x2 = ((device const uint4*)(a.x_q8 + ulong(m_base + 2u) * ulong(a.K_pad)))[x_base + t];
        s02 += dory2_sdot16(w0, x2);
        if (has_t1) s12 += dory2_sdot16(w1, x2);
      }
      if (m_cnt > 3u) {
        const uint4 x3 = ((device const uint4*)(a.x_q8 + ulong(m_base + 3u) * ulong(a.K_pad)))[x_base + t];
        s03 += dory2_sdot16(w0, x3);
        if (has_t1) s13 += dory2_sdot16(w1, x3);
      }
    }
    const float sc0 = a.x_ds[ulong(m_base + 0u) * ulong(n_ksup) + ulong(ks)].x;
    a00 = fma(sc0, float(s00), a00);
    if (has_t1) a10 = fma(sc0, float(s10), a10);
    if (m_cnt > 1u) {
      const float sc1 = a.x_ds[ulong(m_base + 1u) * ulong(n_ksup) + ulong(ks)].x;
      a01 = fma(sc1, float(s01), a01);
      if (has_t1) a11 = fma(sc1, float(s11), a11);
    }
    if (m_cnt > 2u) {
      const float sc2 = a.x_ds[ulong(m_base + 2u) * ulong(n_ksup) + ulong(ks)].x;
      a02 = fma(sc2, float(s02), a02);
      if (has_t1) a12 = fma(sc2, float(s12), a12);
    }
    if (m_cnt > 3u) {
      const float sc3 = a.x_ds[ulong(m_base + 3u) * ulong(n_ksup) + ulong(ks)].x;
      a03 = fma(sc3, float(s03), a03);
      if (has_t1) a13 = fma(sc3, float(s13), a13);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* s_red = (threadgroup float*)s_w;  // [4][2][8][16] = 1024 floats
  const float accs0[4] = {a00, a01, a02, a03};
  const float accs1[4] = {a10, a11, a12, a13};
  for (uint mi = 0u; mi < m_cnt; ++mi) {
    s_red[(mi * 256u) + wg_k * 16u + r] = accs0[mi];
    s_red[(mi * 256u) + 128u + wg_k * 16u + r] = accs1[mi];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float* se_ptr = a.s_eff[mi_mat];
  device const float* b_ptr = a.bias[mi_mat];
  device float* y_ptr = a.y[mi_mat];
  const uint out_st = a.out_stride[mi_mat];
  const uint col_off = a.col_offset[mi_mat];
  const uint stride = (out_st > 0u) ? out_st : rows;
  if (wg_k < m_cnt) {
    const uint mi = wg_k;
    float sum0 = 0.0f;
    for (uint k = 0u; k < 8u; ++k) sum0 += s_red[(mi * 256u) + k * 16u + r];
    const uint n0 = (tr0 << 4u) + r;
    if (n0 < rows) {
      const float v0 = sum0 * se_ptr[n0] + ((b_ptr != nullptr) ? b_ptr[n0] : 0.0f);
      const ulong oi = ulong(m_base + mi) * ulong(stride) + ulong(col_off + n0);
      y_ptr[oi] = (a.add_mode != 0u) ? (y_ptr[oi] + v0) : v0;
    }
  } else if (wg_k >= 4u && (wg_k - 4u) < m_cnt && has_t1) {
    const uint mi = wg_k - 4u;
    float sum1 = 0.0f;
    for (uint k = 0u; k < 8u; ++k) sum1 += s_red[(mi * 256u) + 128u + k * 16u + r];
    const uint n1 = (tr1 << 4u) + r;
    if (n1 < rows) {
      const float v1 = sum1 * se_ptr[n1] + ((b_ptr != nullptr) ? b_ptr[n1] : 0.0f);
      const ulong oi = ulong(m_base + mi) * ulong(stride) + ulong(col_off + n1);
      y_ptr[oi] = (a.add_mode != 0u) ? (y_ptr[oi] + v1) : v1;
    }
  }
}
