// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Metal 3.1 Muse Glimmer 1.5 Kernels.
//
// Note: metal_common.metal is automatically prepended by MetalModule.
// All kernels take a single `constant <Name>Args& a [[buffer(0)]]` matching
// Catalyst-Metal's natural arm64/MSL struct packing (`MetalArgPacker`).
//
// Implements all 18 k_muse_* kernels plus the 7 reused k_hearth_* kernels:
//   - Weightless RMSNorm token embeddings (Q8_0 SOA / BF16 / F32, optional raw copy)
//   - Centered sandwich RMSNorms (1 + w) and fused post_norm + residual + next pre_norm
//     with optional DFlash-2 tap capture and Q8_1 block-32 activation quantization
//   - Zero-LUT OCP MXFP4 E2M1 + E8M0 block-32 GEMV (M=1, M=2..4) and simdgroup_half8x8
//     -> float8x8 GEMM (M=5..16, M>16) with exact FP32 per-block scale multiplication
//   - SOA Q8_0 x Q8_1 GEMV (M=1, M=2..16), simdgroup_half8x8 Q8_0 GEMM (M<=16 lm_head),
//     and simdgroup_float8x8 Q8_0 x BF16 GEMM (M>16 lm_head)
//   - BF16 GEMV (M=1, M=2..16) and simdgroup_float8x8 BF16 GEMM (M>16)
//   - QK weightless RMSNorm (* qk_scale_factor on Q) + NeoX RoPE / NoPE + FP16 KV write
//     supporting SWA ring caches, elastic paged full KV tables, and flat full KV
//   - Single-slot and batched multi-slot 16:1 GQA FlashAttention + fused * sigmoid(gate)
//   - Generic GQA fallback attention, fused SwiGLU, logit multiplier + tanh softcap
//   - DFlash-2 dynamic causal conv, weighted QK-norm + RoPE, bidirectional block attn,
//     GPU top-K selector, and NaN-safe argmax.

// ---------------------------------------------------------------------------
// 0. Helpers (zero-LUT MXFP4 E2M1 decode, KV addressing, Q8_1 quant, dot)
// ---------------------------------------------------------------------------

inline float muse_silu(float x) {
  return x / (1.0f + exp(-x));
}

inline float muse_sigmoid(float x) {
  return 1.0f / (1.0f + exp(-x));
}

inline bool muse_is_finite_f32(float v) {
  return (as_type<uint>(v) & 0x7fffffffu) < 0x7f800000u;
}

// Exact OCP UE8M0 half-scale matching host quantizer: 0 for e==0, 2^(e-128) for e>=1.
inline float muse_mxfp4_half_scale(uchar e) {
  if (e == 0u) return 0.0f;
  if (e == 1u) return as_type<float>(0x00400000u);  // 2^-127
  return as_type<float>(uint(e - 1u) << 23u);
}

// Exact 1-cycle constant-register LUT for OCP MXFP4 E2M1 nibbles (2x magnitude).
constant half kMuseMxfp4Lut[16] = {
    0.0h,  1.0h,  2.0h,  3.0h,  4.0h,  6.0h,  8.0h,  12.0h,
    0.0h, -1.0h, -2.0h, -3.0h, -4.0h, -6.0h, -8.0h, -12.0h,
};

inline void muse_unpack_mxfp4_u32_h4(uint b4, thread half4& w0, thread half4& w1) {
  w0 = half4(kMuseMxfp4Lut[b4 & 0xfu],
             kMuseMxfp4Lut[(b4 >> 4u) & 0xfu],
             kMuseMxfp4Lut[(b4 >> 8u) & 0xfu],
             kMuseMxfp4Lut[(b4 >> 12u) & 0xfu]);
  w1 = half4(kMuseMxfp4Lut[(b4 >> 16u) & 0xfu],
             kMuseMxfp4Lut[(b4 >> 20u) & 0xfu],
             kMuseMxfp4Lut[(b4 >> 24u) & 0xfu],
             kMuseMxfp4Lut[(b4 >> 28u) & 0xfu]);
}

inline float muse_dot_mxfp4_u32_f16x8(uint b4, half4 x0, half4 x1) {
  half4 w0, w1;
  muse_unpack_mxfp4_u32_h4(b4, w0, w1);
  const float4 p = fma(float4(w1), float4(x1), float4(w0) * float4(x0));
  return (p.x + p.y) + (p.z + p.w);
}

inline void muse_unpack_mxfp4_u32_to_half(uint b4, threadgroup half* dst) {
  half4 w0, w1;
  muse_unpack_mxfp4_u32_h4(b4, w0, w1);
  dst[0] = w0.x; dst[1] = w0.y; dst[2] = w0.z; dst[3] = w0.w;
  dst[4] = w1.x; dst[5] = w1.y; dst[6] = w1.z; dst[7] = w1.w;
}

inline int muse_dot_i8x16(uint4 a, uint4 b) {
  const char4 a0 = as_type<char4>(a.x), b0 = as_type<char4>(b.x);
  const char4 a1 = as_type<char4>(a.y), b1 = as_type<char4>(b.y);
  const char4 a2 = as_type<char4>(a.z), b2 = as_type<char4>(b.z);
  const char4 a3 = as_type<char4>(a.w), b3 = as_type<char4>(b.w);
  int s = int(a0.x) * int(b0.x) + int(a0.y) * int(b0.y) +
          int(a0.z) * int(b0.z) + int(a0.w) * int(b0.w);
  s += int(a1.x) * int(b1.x) + int(a1.y) * int(b1.y) +
       int(a1.z) * int(b1.z) + int(a1.w) * int(b1.w);
  s += int(a2.x) * int(b2.x) + int(a2.y) * int(b2.y) +
       int(a2.z) * int(b2.z) + int(a2.w) * int(b2.w);
  s += int(a3.x) * int(b3.x) + int(a3.y) * int(b3.y) +
       int(a3.z) * int(b3.z) + int(a3.w) * int(b3.w);
  return s;
}

inline float muse_dot_bf16x4_f4(uint2 p2, float4 xv) {
  const float f0 = bf16_to_f32(ushort(p2.x & 0xffffu));
  const float f1 = bf16_to_f32(ushort(p2.x >> 16u));
  const float f2 = bf16_to_f32(ushort(p2.y & 0xffffu));
  const float f3 = bf16_to_f32(ushort(p2.y >> 16u));
  return fma(f0, xv.x, fma(f1, xv.y, fma(f2, xv.z, f3 * xv.w)));
}

inline void muse_quant_q8_block32(
    float val, uint lane, device char* dst_qs, device float* dst_d) {
  const float amax = simd_max(fabs(val));
  const float d = amax * (1.0f / 127.0f);
  const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const int q = clamp(int(rint(val * id)), -127, 127);
  dst_qs[lane] = char(q);
  if (lane == 0u) *dst_d = d;
}

// Unified KV row addressing across:
//   - SWA ring cache (swa_cap > 0)
//   - Elastic paged full KV table (swa_cap == 0 && full_page_toks > 0; base points to uint64_t[max_pages])
//   - Flat contiguous full KV buffer (swa_cap == 0 && full_page_toks == 0)
// Power-of-2 fast modulo/div for KV ring and elastic page lookup.
constant float kMuseAttnLog2E = 1.4426950408889634074f;
constant float kMuseAttnLn2   = 0.6931471805599453094f;

inline int muse_fast_mod(int t, int d) {
  return ((d & (d - 1)) == 0) ? (t & (d - 1)) : (t % d);
}

inline int muse_fast_div(int t, int d) {
  return ((d & (d - 1)) == 0) ? (t >> ctz(uint(d))) : (t / d);
}

inline device ushort* muse_kv_row_rw(
    device ushort* base, int t, int kvdim, int swa_cap, int full_page_toks) {
  if (swa_cap > 0) {
    return base + ulong(muse_fast_mod(t, swa_cap)) * ulong(kvdim);
  }
  if (full_page_toks > 0) {
    device const ulong* ptbl = (device const ulong*)base;
    const int pg = muse_fast_div(t, full_page_toks);
    const int off = muse_fast_mod(t, full_page_toks);
    return (device ushort*)ptbl[pg] + ulong(off) * ulong(kvdim);
  }
  return base + ulong(t) * ulong(kvdim);
}

inline device const ushort* muse_kv_row_ro(
    device const ushort* base, int t, int kvdim, int swa_cap, int full_page_toks) {
  if (swa_cap > 0) {
    return base + ulong(muse_fast_mod(t, swa_cap)) * ulong(kvdim);
  }
  if (full_page_toks > 0) {
    device const ulong* ptbl = (device const ulong*)base;
    const int pg = muse_fast_div(t, full_page_toks);
    const int off = muse_fast_mod(t, full_page_toks);
    return (device const ushort*)ptbl[pg] + ulong(off) * ulong(kvdim);
  }
  return base + ulong(t) * ulong(kvdim);
}

inline device uchar* muse_kv_row_rw_bytes(
    device uchar* base, int t, int row_bytes, int swa_cap, int full_page_toks) {
  if (swa_cap > 0) {
    return base + ulong(muse_fast_mod(t, swa_cap)) * ulong(row_bytes);
  }
  if (full_page_toks > 0) {
    device const ulong* ptbl = (device const ulong*)base;
    const int pg = muse_fast_div(t, full_page_toks);
    const int off = muse_fast_mod(t, full_page_toks);
    return (device uchar*)ptbl[pg] + ulong(off) * ulong(row_bytes);
  }
  return base + ulong(t) * ulong(row_bytes);
}

inline device const uchar* muse_kv_row_ro_bytes(
    device const uchar* base, int t, int row_bytes, int swa_cap, int full_page_toks) {
  if (swa_cap > 0) {
    return base + ulong(muse_fast_mod(t, swa_cap)) * ulong(row_bytes);
  }
  if (full_page_toks > 0) {
    device const ulong* ptbl = (device const ulong*)base;
    const int pg = muse_fast_div(t, full_page_toks);
    const int off = muse_fast_mod(t, full_page_toks);
    return (device const uchar*)ptbl[pg] + ulong(off) * ulong(row_bytes);
  }
  return base + ulong(t) * ulong(row_bytes);
}

// ---------------------------------------------------------------------------
// 1. Token Embedding Lookup + Weightless RMSNorm (MuseGlimmerTextNormedEmbedding)
// fmt: 0 = Q8_0 SOA (qs + f16 scales), 1 = BF16, 2 = F32.
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------

struct MuseEmbedNormArgs {
  device const uchar*  emb_w;
  device const ushort* emb_sc;
  int                  emb_sc_stride;
  device const int*    token_ids;
  device float*        out_h;
  device float*        out_raw;
  int                  M;
  int                  D;
  int                  fmt;
  float                eps;
};

kernel void k_muse_embed_norm(
    constant MuseEmbedNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  const int tok = a.token_ids[m];

  threadgroup float s_wave[8];
  float ss = 0.0f;
  device float* dst_h = a.out_h + ulong(m) * ulong(a.D);
  device float* dst_r = (a.out_raw != nullptr) ? (a.out_raw + ulong(m) * ulong(a.D)) : nullptr;

  for (int c = int(tid); c < a.D; c += 256) {
    float val = 0.0f;
    if (a.fmt == 0) {
      const int b = c >> 5;
      const char q = ((device const char*)a.emb_w)[ulong(tok) * ulong(a.D) + ulong(c)];
      const float d = f16_to_f32(a.emb_sc[ulong(tok) * ulong(a.emb_sc_stride) + ulong(b)]);
      val = d * float(q);
    } else if (a.fmt == 1) {
      device const ushort* row = (device const ushort*)a.emb_w + ulong(tok) * ulong(a.D);
      val = bf16_to_f32(row[c]);
    } else {
      device const float* row = (device const float*)a.emb_w + ulong(tok) * ulong(a.D);
      val = row[c];
    }
    dst_h[c] = val;
    if (dst_r != nullptr) dst_r[c] = val;
    ss = fma(val, val, ss);
  }
  const float tot = metal_tg_sum256(ss, s_wave, lane, sg);
  const float inv = rsqrt(tot / float(a.D) + a.eps);
  for (int c = int(tid); c < a.D; c += 256) {
    dst_h[c] *= inv;
  }
}

// ---------------------------------------------------------------------------
// 2. Centered RMSNorm: y = rms_norm(x, eps) * (1.0f + w) -> f32 + f16 + bf16.
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------

struct MuseCenteredRmsNormArgs {
  device const float* x;
  device const float* w;
  device float*       out_f32;
  device ushort*      out_f16;
  device ushort*      out_bf16;
  int                 M;
  int                 D;
  float               eps;
};

struct MuseCenteredRmsNormQ8Args {
  device const float* x;
  device const float* w;
  device float*       out_f32;
  device ushort*      out_f16;
  device ushort*      out_bf16;
  device char*        out_qs;
  device float*       out_qd;
  int                 M;
  int                 D;
  float               eps;
};

inline void muse_centered_rmsnorm_body(
    device const float* x,
    device const float* w,
    device float*       out_f32,
    device ushort*      out_f16,
    device ushort*      out_bf16,
    device char*        out_qs,
    device float*       out_qd,
    int                 M,
    int                 D,
    float               eps,
    uint3               tgid,
    uint                tid,
    uint                lane,
    uint                sg,
    threadgroup float*  s_wave) {
  const int m = int(tgid.x);
  if (m >= M) return;

  device const float* xm = x + ulong(m) * ulong(D);
  float ss = 0.0f;
  for (int c = int(tid); c < D; c += 256) {
    const float v = xm[c];
    ss = fma(v, v, ss);
  }
  const float tot = metal_tg_sum256(ss, s_wave, lane, sg);
  const float inv = rsqrt(tot / float(D) + eps);

  device float* ym = (out_f32 != nullptr) ? (out_f32 + ulong(m) * ulong(D)) : nullptr;
  device ushort* yf = (out_f16 != nullptr) ? (out_f16 + ulong(m) * ulong(D)) : nullptr;
  device ushort* yb = (out_bf16 != nullptr) ? (out_bf16 + ulong(m) * ulong(D)) : nullptr;
  if (out_qs != nullptr && out_qd != nullptr) {
    const int nblk = D >> 5;
    device char* qsm = out_qs + ulong(m) * ulong(D);
    device float* qdm = out_qd + ulong(m) * ulong(nblk);
    for (int b = int(sg); b < nblk; b += 8) {
      const int c = (b << 5) + int(lane);
      const float y = xm[c] * inv * (1.0f + w[c]);
      if (ym != nullptr) ym[c] = y;
      if (yf != nullptr) yf[c] = f32_to_f16(y);
      if (yb != nullptr) yb[c] = f32_to_bf16(y);
      muse_quant_q8_block32(y, lane, qsm + (b << 5), qdm + b);
    }
    return;
  }
  for (int c = int(tid); c < D; c += 256) {
    const float y = xm[c] * inv * (1.0f + w[c]);
    if (ym != nullptr) ym[c] = y;
    if (yf != nullptr) yf[c] = f32_to_f16(y);
    if (yb != nullptr) yb[c] = f32_to_bf16(y);
  }
}

kernel void k_muse_centered_rmsnorm(
    constant MuseCenteredRmsNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_wave[8];
  muse_centered_rmsnorm_body(
      a.x, a.w, a.out_f32, a.out_f16, a.out_bf16, nullptr, nullptr,
      a.M, a.D, a.eps, tgid, tid, lane, sg, s_wave);
}

kernel void k_muse_centered_rmsnorm_q8(
    constant MuseCenteredRmsNormQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_wave[8];
  muse_centered_rmsnorm_body(
      a.x, a.w, a.out_f32, a.out_f16, a.out_bf16, a.out_qs, a.out_qd,
      a.M, a.D, a.eps, tgid, tid, lane, sg, s_wave);
}

// ---------------------------------------------------------------------------
// 3. Fused Post-Centered-RMSNorm + Residual Add + Optional Next Pre-RMSNorm.
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------

struct MusePostResPreNormArgs {
  device float*       res;
  device const float* delta;
  device const float* post_w;
  device const float* pre_w;
  device float*       out_f32;
  device ushort*      out_f16;
  device ushort*      out_bf16;
  device char*        out_qs;
  device float*       out_qd;
  device float*       tap_dst;
  device ushort*      tap_f16_dst;
  int                 tap_stride;
  int                 M;
  int                 D;
  float               post_eps;
  float               pre_eps;
  int                 pre_centered;
};

kernel void k_muse_post_res_pre_norm(
    constant MusePostResPreNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;

  threadgroup float s_wave[8];
  device float* rm = a.res + ulong(m) * ulong(a.D);
  device const float* dm = a.delta + ulong(m) * ulong(a.D);

  float ss1 = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    const float d = dm[c];
    ss1 = fma(d, d, ss1);
  }
  const float t1 = metal_tg_sum256(ss1, s_wave, lane, sg);
  const float inv1 = rsqrt(t1 / float(a.D) + a.post_eps);

  device float* tapm =
      (a.tap_dst != nullptr) ? (a.tap_dst + ulong(m) * ulong(a.tap_stride)) : nullptr;
  device ushort* tap16m =
      (a.tap_f16_dst != nullptr) ? (a.tap_f16_dst + ulong(m) * ulong(a.tap_stride)) : nullptr;
  float ss2 = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    const float h = rm[c] + dm[c] * inv1 * (1.0f + a.post_w[c]);
    rm[c] = h;
    if (tapm != nullptr) tapm[c] = h;
    if (tap16m != nullptr) tap16m[c] = f32_to_f16(h);
    ss2 = fma(h, h, ss2);
  }
  if (a.pre_w == nullptr) return;

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float t2 = metal_tg_sum256(ss2, s_wave, lane, sg);
  const float inv2 = rsqrt(t2 / float(a.D) + a.pre_eps);

  device float* ym = (a.out_f32 != nullptr) ? (a.out_f32 + ulong(m) * ulong(a.D)) : nullptr;
  device ushort* yf = (a.out_f16 != nullptr) ? (a.out_f16 + ulong(m) * ulong(a.D)) : nullptr;
  device ushort* yb = (a.out_bf16 != nullptr) ? (a.out_bf16 + ulong(m) * ulong(a.D)) : nullptr;
  const int nblk = a.D >> 5;
  device char* qsm = (a.out_qs != nullptr) ? (a.out_qs + ulong(m) * ulong(a.D)) : nullptr;
  device float* qdm = (a.out_qd != nullptr) ? (a.out_qd + ulong(m) * ulong(nblk)) : nullptr;

  // Iterate by 32-element blocks so every active simdgroup runs simd_max uniformly.
  for (int b = int(sg); b < nblk; b += 8) {
    const int c = (b << 5) + int(lane);
    const float wv = (a.pre_centered != 0) ? (1.0f + a.pre_w[c]) : a.pre_w[c];
    const float y = rm[c] * inv2 * wv;
    if (ym != nullptr) ym[c] = y;
    if (yf != nullptr) yf[c] = f32_to_f16(y);
    if (yb != nullptr) yb[c] = f32_to_bf16(y);
    if (qsm != nullptr && qdm != nullptr) {
      muse_quant_q8_block32(y, lane, qsm + (b << 5), qdm + b);
    }
  }
}

// ---------------------------------------------------------------------------
// 4. OCP MXFP4 GEMV (M = 1, 2 rows/simdgroup = 8 rows/tg, 1x K-unroll).
// Keeps kMuseMxfp4Lut[16] and drops 8x uint4 prefetch to avoid register spills
// on Apple9/M3 and sustain 92-93% DRAM peak bandwidth on Apple Silicon.
// Grid: ((N + 7) / 8, 1, 1), Block: 128.
// ---------------------------------------------------------------------------

inline void muse_load_x_blk32(device const uint4* x4, int b, thread half4 (&xh)[8]) {
  const int xb = b << 2;
  const uint4 q0 = x4[xb + 0];
  const uint4 q1 = x4[xb + 1];
  const uint4 q2 = x4[xb + 2];
  const uint4 q3 = x4[xb + 3];
  xh[0] = as_type<half4>(uint2(q0.x, q0.y));
  xh[1] = as_type<half4>(uint2(q0.z, q0.w));
  xh[2] = as_type<half4>(uint2(q1.x, q1.y));
  xh[3] = as_type<half4>(uint2(q1.z, q1.w));
  xh[4] = as_type<half4>(uint2(q2.x, q2.y));
  xh[5] = as_type<half4>(uint2(q2.z, q2.w));
  xh[6] = as_type<half4>(uint2(q3.x, q3.y));
  xh[7] = as_type<half4>(uint2(q3.z, q3.w));
}

inline float muse_dot_mxfp4_blk32(uint4 wq, const thread half4 (&xh)[8]) {
  float bs = muse_dot_mxfp4_u32_f16x8(wq.x, xh[0], xh[1]);
  bs += muse_dot_mxfp4_u32_f16x8(wq.y, xh[2], xh[3]);
  bs += muse_dot_mxfp4_u32_f16x8(wq.z, xh[4], xh[5]);
  bs += muse_dot_mxfp4_u32_f16x8(wq.w, xh[6], xh[7]);
  return bs;
}

struct MuseMxfp4GemvM1Args {
  device const uchar*  w_qs;
  device const uchar*  w_sc;
  int                  sc_stride;
  device const ushort* x_f16;
  device float*        y;
  int                  N;
  int                  K;
  int                  add_res;
};

kernel void k_muse_mxfp4_gemv_m1(
    constant MuseMxfp4GemvM1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int row0 = (int(tgid.x) * 4 + int(sg)) * 2;
  if (row0 >= a.N) return;

  const int nblk = a.K >> 5;
  device const uint4* wrow0 = (device const uint4*)(a.w_qs + ulong(row0) * ulong(nblk) * 16ul);
  device const uchar* srow0 = a.w_sc + ulong(row0) * ulong(a.sc_stride);
  device const uint4* x4 = (device const uint4*)a.x_f16;

  if (row0 + 1 < a.N) {
    device const uint4* wrow1 = wrow0 + ulong(nblk);
    device const uchar* srow1 = srow0 + ulong(a.sc_stride);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = int(lane); b < nblk; b += 32) {
      half4 xh[8];
      muse_load_x_blk32(x4, b, xh);
      acc0 = fma(muse_mxfp4_half_scale(srow0[b]), muse_dot_mxfp4_blk32(wrow0[b], xh), acc0);
      acc1 = fma(muse_mxfp4_half_scale(srow1[b]), muse_dot_mxfp4_blk32(wrow1[b], xh), acc1);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
      a.y[row0 + 0] = (a.add_res != 0) ? (a.y[row0 + 0] + acc0) : acc0;
      a.y[row0 + 1] = (a.add_res != 0) ? (a.y[row0 + 1] + acc1) : acc1;
    }
  } else {
    float acc0 = 0.0f;
    for (int b = int(lane); b < nblk; b += 32) {
      half4 xh[8];
      muse_load_x_blk32(x4, b, xh);
      acc0 = fma(muse_mxfp4_half_scale(srow0[b]), muse_dot_mxfp4_blk32(wrow0[b], xh), acc0);
    }
    acc0 = simd_sum(acc0);
    if (lane == 0u) {
      a.y[row0] = (a.add_res != 0) ? (a.y[row0] + acc0) : acc0;
    }
  }
}

// ---------------------------------------------------------------------------
// 4A. Fused OCP MXFP4 MLP Gate+Up + SwiGLU (M = 1, 16 H-rows/tg, 2 pairs/sg, 1x K-unroll).
// Processes paired gate rows r in [0, H) and up rows r + H simultaneously against shared x_f16,
// computes SiLU(gate) * up, and writes out_f32 (+ optional out_f16, out_bf16).
// Zero TG memory and lower register pressure than 4 pairs/sg (279.5 GB/s on M5 Pro).
// Grid: ((H + 15) / 16, 1, 1), Block: 256.
// ---------------------------------------------------------------------------

struct MuseMxfp4MlpGuSwigluM1Args {
  device const uchar*  w_qs;       // [2*H, K/2] packed MXFP4
  device const uchar*  w_sc;       // [2*H, sc_stride] E8M0 scales
  int                  sc_stride;
  device const ushort* x_f16;      // [K] FP16 activations
  device float*        out_f32;    // [H] F32 output (nullable)
  device ushort*       out_f16;    // [H] F16 output (nullable)
  device ushort*       out_bf16;   // [H] BF16 output (nullable)
  device char*         out_qs;     // [H] Q8_1 qs output (unused on Metal; kept for ABI)
  device float*        out_qd;     // [H/32] Q8_1 scales output (unused on Metal; kept for ABI)
  int                  H;
  int                  K;
};

kernel void k_muse_mxfp4_mlp_gu_swiglu_m1(
    constant MuseMxfp4MlpGuSwigluM1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r0 = (int(tgid.x) * 8 + int(sg)) * 2;
  if (r0 >= a.H) return;

  const int nblk = a.K >> 5;
  const ulong row_w_stride = ulong(nblk);
  const ulong h_w_off = ulong(a.H) * row_w_stride;
  const ulong h_s_off = ulong(a.H) * ulong(a.sc_stride);
  device const uint4* x4 = (device const uint4*)a.x_f16;
  device const uint4* wg0 = (device const uint4*)(a.w_qs + ulong(r0) * row_w_stride * 16ul);
  device const uint4* wu0 = wg0 + h_w_off;
  device const uchar* sg0 = a.w_sc + ulong(r0) * ulong(a.sc_stride);
  device const uchar* su0 = sg0 + h_s_off;

  const bool has1 = (r0 + 1 < a.H);
  float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
  for (int b = int(lane); b < nblk; b += 32) {
    half4 xh[8];
    muse_load_x_blk32(x4, b, xh);
    g0 = fma(muse_mxfp4_half_scale(sg0[b]), muse_dot_mxfp4_blk32(wg0[b], xh), g0);
    u0 = fma(muse_mxfp4_half_scale(su0[b]), muse_dot_mxfp4_blk32(wu0[b], xh), u0);
    if (has1) {
      g1 = fma(muse_mxfp4_half_scale(sg0[a.sc_stride + b]), muse_dot_mxfp4_blk32(wg0[row_w_stride + b], xh), g1);
      u1 = fma(muse_mxfp4_half_scale(su0[a.sc_stride + b]), muse_dot_mxfp4_blk32(wu0[row_w_stride + b], xh), u1);
    }
  }
  g0 = simd_sum(g0); u0 = simd_sum(u0);
  if (has1) { g1 = simd_sum(g1); u1 = simd_sum(u1); }
  if (lane == 0u) {
    const float v0 = muse_silu(g0) * u0;
    if (a.out_f32 != nullptr)  a.out_f32[r0]  = v0;
    if (a.out_f16 != nullptr)  a.out_f16[r0]  = f32_to_f16(v0);
    if (a.out_bf16 != nullptr) a.out_bf16[r0] = f32_to_bf16(v0);
    if (has1) {
      const float v1 = muse_silu(g1) * u1;
      if (a.out_f32 != nullptr)  a.out_f32[r0 + 1]  = v1;
      if (a.out_f16 != nullptr)  a.out_f16[r0 + 1]  = f32_to_f16(v1);
      if (a.out_bf16 != nullptr) a.out_bf16[r0 + 1] = f32_to_bf16(v1);
    }
  }
}

// ---------------------------------------------------------------------------
// 4B. Compile-time templated 2-row/simdgroup OCP MXFP4 Multi-Row GEMV (M = 2..6).
// Reads each weight row ONCE, keeps kMuseMxfp4Lut[16], applies exact FP32 E8M0
// scale per block (preventing unscaled half4 precision loss), and hoists tail
// checks outside the K-loop. Grid: ((N + 7) / 8, 1, 1), Block: 128.
// ---------------------------------------------------------------------------

struct MuseMxfp4GemmArgs {
  device const uchar*  w_qs;
  device const uchar*  w_sc;
  int                  sc_stride;
  device const ushort* x_f16;
  device float*        y;
  int                  M;
  int                  N;
  int                  K;
  int                  add_res;
};

template <int kM>
inline void muse_mxfp4_gemv_2r_m_impl(
    constant MuseMxfp4GemmArgs& a, uint3 tgid, uint lane, uint sg) {
  const int row0 = (int(tgid.x) * 4 + int(sg)) * 2;
  if (row0 >= a.N || a.M <= 0) return;

  const int nblk = a.K >> 5;
  const ulong x_stride_u4 = ulong(a.K) >> 3;
  device const uint4* w0 = (device const uint4*)(a.w_qs + ulong(row0) * ulong(nblk) * 16ul);
  device const uchar* s0 = a.w_sc + ulong(row0) * ulong(a.sc_stride);
  device const uint4* x_base = (device const uint4*)a.x_f16;

  if (row0 + 1 < a.N && a.M >= kM) {
    device const uint4* w1 = w0 + ulong(nblk);
    device const uchar* s1 = s0 + ulong(a.sc_stride);
    float r0[kM], r1[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) { r0[m] = 0.0f; r1[m] = 0.0f; }
    for (int b = int(lane); b < nblk; b += 32) {
      const uint4 q0 = w0[b], q1 = w1[b];
      const float h0 = muse_mxfp4_half_scale(s0[b]);
      const float h1 = muse_mxfp4_half_scale(s1[b]);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        half4 xh[8];
        muse_load_x_blk32(x_base + ulong(m) * x_stride_u4, b, xh);
        r0[m] = fma(h0, muse_dot_mxfp4_blk32(q0, xh), r0[m]);
        r1[m] = fma(h1, muse_dot_mxfp4_blk32(q1, xh), r1[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const float v0 = simd_sum(r0[m]);
      const float v1 = simd_sum(r1[m]);
      if (lane == 0u) {
        device float& d0 = a.y[ulong(m) * ulong(a.N) + ulong(row0)];
        device float& d1 = a.y[ulong(m) * ulong(a.N) + ulong(row0 + 1)];
        d0 = (a.add_res != 0) ? (d0 + v0) : v0;
        d1 = (a.add_res != 0) ? (d1 + v1) : v1;
      }
    }
  } else {
    const int mc = min(kM, a.M);
    const bool has1 = (row0 + 1 < a.N);
    device const uint4* w1 = has1 ? (w0 + ulong(nblk)) : w0;
    device const uchar* s1 = has1 ? (s0 + ulong(a.sc_stride)) : s0;
    float r0[kM], r1[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) { r0[m] = 0.0f; r1[m] = 0.0f; }
    for (int b = int(lane); b < nblk; b += 32) {
      const uint4 q0 = w0[b];
      const uint4 q1 = has1 ? w1[b] : uint4(0u);
      const float h0 = muse_mxfp4_half_scale(s0[b]);
      const float h1 = has1 ? muse_mxfp4_half_scale(s1[b]) : 0.0f;
      for (int m = 0; m < mc; ++m) {
        half4 xh[8];
        muse_load_x_blk32(x_base + ulong(m) * x_stride_u4, b, xh);
        r0[m] = fma(h0, muse_dot_mxfp4_blk32(q0, xh), r0[m]);
        if (has1) r1[m] = fma(h1, muse_dot_mxfp4_blk32(q1, xh), r1[m]);
      }
    }
    for (int m = 0; m < mc; ++m) {
      const float v0 = simd_sum(r0[m]);
      const float v1 = has1 ? simd_sum(r1[m]) : 0.0f;
      if (lane == 0u) {
        device float& d0 = a.y[ulong(m) * ulong(a.N) + ulong(row0)];
        d0 = (a.add_res != 0) ? (d0 + v0) : v0;
        if (has1) {
          device float& d1 = a.y[ulong(m) * ulong(a.N) + ulong(row0 + 1)];
          d1 = (a.add_res != 0) ? (d1 + v1) : v1;
        }
      }
    }
  }
}

kernel void k_muse_mxfp4_gemv_m2(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  muse_mxfp4_gemv_2r_m_impl<2>(a, tgid, lane, sg);
}

kernel void k_muse_mxfp4_gemv_m3(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  muse_mxfp4_gemv_2r_m_impl<3>(a, tgid, lane, sg);
}

kernel void k_muse_mxfp4_gemv_m4(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  muse_mxfp4_gemv_2r_m_impl<4>(a, tgid, lane, sg);
}

kernel void k_muse_mxfp4_gemv_m5(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  muse_mxfp4_gemv_2r_m_impl<5>(a, tgid, lane, sg);
}

kernel void k_muse_mxfp4_gemv_m6(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  muse_mxfp4_gemv_2r_m_impl<6>(a, tgid, lane, sg);
}

// Backwards-compatible fallback entry point (16-row scalar multi-row GEMV w/ exact FP32 block scale).
kernel void k_muse_mxfp4_wmma16(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int row = int(tgid.x) * 4 + int(sg);
  const int m_cnt = min(16, a.M);
  if (row >= a.N || m_cnt <= 0) return;

  const int nblk = a.K >> 5;
  device const uint4* wrow = (device const uint4*)(a.w_qs + ulong(row) * ulong(nblk) * 16ul);
  device const uchar* srow = a.w_sc + ulong(row) * ulong(a.sc_stride);
  device const uint4* x_base = (device const uint4*)a.x_f16;
  const ulong x_stride_u4 = ulong(a.K) >> 3;

  float acc[16];
  for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

  for (int b = int(lane); b < nblk; b += 32) {
    const uint4 wq = wrow[b];
    const float hs = muse_mxfp4_half_scale(srow[b]);
    for (int m = 0; m < m_cnt; ++m) {
      half4 xh[8];
      muse_load_x_blk32(x_base + ulong(m) * x_stride_u4, b, xh);
      acc[m] = fma(hs, muse_dot_mxfp4_blk32(wq, xh), acc[m]);
    }
  }
  for (int m = 0; m < m_cnt; ++m) {
    const float sum = simd_sum(acc[m]);
    if (lane == 0u) {
      device float& dst = a.y[ulong(m) * ulong(a.N) + ulong(row)];
      dst = (a.add_res != 0) ? (dst + sum) : sum;
    }
  }
}

inline void muse_unpack_mxfp4_u2_h4(uint2 pw, half hs, threadgroup half* dst) {
  half4 v0, v1;
  muse_unpack_mxfp4_u32_h4(pw.x, v0, v1);
  *((threadgroup half4*)(dst + 0))  = v0 * hs;
  *((threadgroup half4*)(dst + 4))  = v1 * hs;
  muse_unpack_mxfp4_u32_h4(pw.y, v0, v1);
  *((threadgroup half4*)(dst + 8))  = v0 * hs;
  *((threadgroup half4*)(dst + 12)) = v1 * hs;
}

inline void muse_unpack_mxfp4_u4_h4(uint4 pw, half hs, threadgroup half* dst) {
  muse_unpack_mxfp4_u2_h4(pw.xy, hs, dst);
  muse_unpack_mxfp4_u2_h4(pw.zw, hs, dst + 16);
}

// Single-simdgroup N=16 x M=8 OCP MXFP4 GEMM (M = 5..8, BK=64, 3,264 B TG).
// Uses only simdgroup_barrier (zero cross-simdgroup barriers), software-prefetches
// the next BK=64 tile into registers, and launches 4x more TGs than wmma16_hw.
// Grid: ((N + 15) / 16, 1, 1), Block: 32.
kernel void k_muse_mxfp4_wmma_1sg_n16_m8(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int wg_n = int(tgid.x) * 16;
  if (wg_n >= a.N || a.M <= 0) return;
  threadgroup uint s_tg[816]; // sX[8][68] + sW[16][68], aliased w/ sC[8][16]
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);
  threadgroup half*  sW = (threadgroup half*)(s_tg + 272);
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);

  const int nblk = a.K >> 5;
  const int wr = int(lane >> 1u), wb = int(lane & 1u);
  const int xr = int(lane >> 2u), xc = int((lane & 3u) << 4);
  const bool wok = (wg_n + wr < a.N);
  device const uint4* wrow = wok
      ? (device const uint4*)(a.w_qs + ulong(wg_n + wr) * ulong(nblk) * 16ul) : nullptr;
  device const uchar* srow = wok
      ? (a.w_sc + ulong(wg_n + wr) * ulong(a.sc_stride)) : nullptr;
  device const uint4* xrow = (xr < a.M)
      ? (device const uint4*)(a.x_f16 + ulong(xr) * ulong(a.K)) : nullptr;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint4 px0 = uint4(0u), px1 = uint4(0u), pw = uint4(0u);
  uchar ps = 0u;
  if (nblk > 0) {
    if (xrow != nullptr) {
      px0 = (xc < a.K) ? xrow[xc >> 3] : uint4(0u);
      px1 = (xc + 8 < a.K) ? xrow[(xc + 8) >> 3] : uint4(0u);
    }
    if (wok && wb < nblk) { pw = wrow[wb]; ps = srow[wb]; }
  }

  for (int b0 = 0; b0 < nblk; b0 += 2) {
    *((threadgroup uint4*)(sX + xr * 68 + xc + 0)) = px0;
    *((threadgroup uint4*)(sX + xr * 68 + xc + 8)) = px1;
    threadgroup half* sw_dst = sW + wr * 68 + (wb << 5);
    if (wok && b0 + wb < nblk) {
      muse_unpack_mxfp4_u4_h4(pw, half(muse_mxfp4_half_scale(ps) * 256.0f), sw_dst);
    } else {
      for (int j = 0; j < 32; j += 4) *((threadgroup half4*)(sw_dst + j)) = half4(0.0h);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int bn = b0 + 2;
    if (bn < nblk) {
      const int kn = bn << 5;
      if (xrow != nullptr) {
        px0 = (kn + xc < a.K) ? xrow[(kn + xc) >> 3] : uint4(0u);
        px1 = (kn + xc + 8 < a.K) ? xrow[(kn + xc + 8) >> 3] : uint4(0u);
      }
      if (wok && bn + wb < nblk) { pw = wrow[bn + wb]; ps = srow[bn + wb]; }
      else { pw = uint4(0u); ps = 0u; }
    }

#pragma unroll
    for (int ks = 0; ks < 64; ks += 8) {
      simdgroup_half8x8 fa, fb0, fb1;
      simdgroup_load(fa, sX + ks, 68, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 68 + ks, 68, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 68 + ks, 68, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, fa, fb0, acc0);
      simdgroup_multiply_accumulate(acc1, fa, fb1, acc1);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, sC, 16, ulong2(0, 0), false);
  simdgroup_store(acc1, sC + 8, 16, ulong2(0, 0), false);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(lane); idx < 8 * 16; idx += 32) {
    const int gm = idx >> 4, gn = wg_n + (idx & 15);
    if (gm < a.M && gn < a.N) {
      const ulong oi = ulong(gm) * ulong(a.N) + ulong(gn);
      const float v = sC[idx] * (1.0f / 256.0f);
      a.y[oi] = (a.add_res != 0) ? (a.y[oi] + v) : v;
    }
  }
}

// Single-simdgroup N=16 x M=16 OCP MXFP4 GEMM (M = 9..16, BK=32, 2,304 B TG).
// Keeps TG footprint tiny for higher residency while halving prefetch registers
// vs BK=64, with zero cross-simdgroup barriers and 4x more TGs than wmma16_hw.
// Grid: ((N + 15) / 16, 1, 1), Block: 32.
kernel void k_muse_mxfp4_wmma_1sg_n16_m16(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int wg_n = int(tgid.x) * 16;
  if (wg_n >= a.N || a.M <= 0) return;
  threadgroup uint s_tg[576]; // sX[16][36] + sW[16][36], aliased w/ sC[16][16]
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);
  threadgroup half*  sW = (threadgroup half*)(s_tg + 288);
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);

  const int nblk = a.K >> 5;
  const int wr = int(lane >> 1u), wh = int(lane & 1u);
  const int xr0 = int(lane >> 2u), xc = int((lane & 3u) << 3);
  const bool wok = (wg_n + wr < a.N);
  device const uint2* wrow = wok
      ? (device const uint2*)(a.w_qs + ulong(wg_n + wr) * ulong(nblk) * 16ul) : nullptr;
  device const uchar* srow = wok
      ? (a.w_sc + ulong(wg_n + wr) * ulong(a.sc_stride)) : nullptr;
  device const uint4* xp0 = (xr0 < a.M)
      ? (device const uint4*)(a.x_f16 + ulong(xr0) * ulong(a.K)) : nullptr;
  device const uint4* xp1 = (xr0 + 8 < a.M)
      ? (device const uint4*)(a.x_f16 + ulong(xr0 + 8) * ulong(a.K)) : nullptr;

  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint4 px0 = uint4(0u), px1 = uint4(0u);
  uint2 pw = uint2(0u);
  uchar ps = 0u;
  if (nblk > 0) {
    if (xp0 != nullptr) px0 = xp0[xc >> 3];
    if (xp1 != nullptr) px1 = xp1[xc >> 3];
    if (wok) { pw = wrow[wh]; ps = srow[0]; }
  }

  for (int b = 0; b < nblk; ++b) {
    *((threadgroup uint4*)(sX + xr0 * 36 + xc)) = px0;
    *((threadgroup uint4*)(sX + (xr0 + 8) * 36 + xc)) = px1;
    threadgroup half* sw = sW + wr * 36 + (wh << 4);
    if (wok) {
      muse_unpack_mxfp4_u2_h4(pw, half(muse_mxfp4_half_scale(ps) * 256.0f), sw);
    } else {
      for (int j = 0; j < 16; j += 4) *((threadgroup half4*)(sw + j)) = half4(0.0h);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (b + 1 < nblk) {
      const int kn = (b + 1) << 5;
      if (xp0 != nullptr) px0 = xp0[(kn + xc) >> 3];
      if (xp1 != nullptr) px1 = xp1[(kn + xc) >> 3];
      if (wok) { pw = wrow[(b + 1) * 2 + wh]; ps = srow[b + 1]; }
    }

#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa0, fa1, fb0, fb1;
      simdgroup_load(fa0, sX + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + 8 * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc00, fa0, fb0, acc00);
      simdgroup_multiply_accumulate(acc01, fa0, fb1, acc01);
      simdgroup_multiply_accumulate(acc10, fa1, fb0, acc10);
      simdgroup_multiply_accumulate(acc11, fa1, fb1, acc11);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc00, sC, 16, ulong2(0, 0), false);
  simdgroup_store(acc01, sC + 8, 16, ulong2(0, 0), false);
  simdgroup_store(acc10, sC + 8 * 16, 16, ulong2(0, 0), false);
  simdgroup_store(acc11, sC + 8 * 16 + 8, 16, ulong2(0, 0), false);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(lane); idx < 16 * 16; idx += 32) {
    const int gm = idx >> 4, gn = wg_n + (idx & 15);
    if (gm < a.M && gn < a.N) {
      const ulong oi = ulong(gm) * ulong(a.N) + ulong(gn);
      const float v = sC[idx] * (1.0f / 256.0f);
      a.y[oi] = (a.add_res != 0) ? (a.y[oi] + v) : v;
    }
  }
}

// ---------------------------------------------------------------------------
// 4C. House metal_dense.metal-style Bank-Conflict-Free Persistent-Accumulator
//     simdgroup_half8x8 -> float8x8 OCP MXFP4 GEMM (M = 5..16, 64 N-rows/tg, BK=64).
// Uses stride=68 (+4 half padding = ZERO TG bank conflicts) and 10.88 KiB TG
// memory (<= 16 KiB -> 2+ WGs/core on Apple M3 Ultra!), pre-scaling MXFP4 E2M1
// weights by exact power-of-2 E8M0 half scale so simdgroup_float8x8 accumulators
// stay in hardware matrix registers across the ENTIRE K loop (0 TG stores in loop!).
// Grid: ((N + 63) / 64, 1, 1), Block: 128.
// ---------------------------------------------------------------------------

kernel void k_muse_mxfp4_wmma16_hw(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 64;
  if (wg_n >= a.N || a.M <= 0) return;

  // Aliased 10,880 B (10.625 KiB <= 16 KiB -> 2+ WGs/core):
  //   sX[16][68] (2,176 B) + sW[64][68] (8,704 B), aliased with sC[16][64] (4,096 B).
  threadgroup uint s_tg[2720];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);
  threadgroup half*  sW = (threadgroup half*)(s_tg + 544);
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);

  const int nblk = a.K >> 5;
  const int wr = int(tid >> 1u);          // 0..63 (all 64 weight rows in 1 parallel pass!)
  const int wb = int(tid & 1u);           // 0..1  (2 consecutive blocks = 32B coalesced/row)
  const int xr = int(tid >> 3u);          // 0..15 (all 16 activation rows in 1 pass!)
  const int xc = int((tid & 7u) << 3u);   // 0, 8, ..., 56 (8 halfs = 16B coalesced/thread)

  device const uint4* wrow = (wg_n + wr < a.N)
      ? (device const uint4*)(a.w_qs + ulong(wg_n + wr) * ulong(nblk) * 16ul) : nullptr;
  device const uchar* srow = (wg_n + wr < a.N)
      ? (a.w_sc + ulong(wg_n + wr) * ulong(a.sc_stride)) : nullptr;
  device const half4* xrow = (xr < a.M)
      ? (device const half4*)(a.x_f16 + ulong(xr) * ulong(a.K)) : nullptr;

  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const bool has_hi_m = (a.M > 8);
  const int wn = int(sg) * 16;

  for (int b0 = 0; b0 < nblk; b0 += 2) {
    const int k0 = b0 << 5;
    const int bi = b0 + wb;
    const int w_col = wb << 5;

    // 1. Coalesced sX[16][68] load (16B/thread)
    if (xrow != nullptr && k0 + xc < a.K) {
      const int x4 = (k0 + xc) >> 2;
      *((threadgroup half4*)(sX + xr * 68 + xc + 0)) = xrow[x4 + 0];
      *((threadgroup half4*)(sX + xr * 68 + xc + 4)) = xrow[x4 + 1];
    } else {
      *((threadgroup half4*)(sX + xr * 68 + xc + 0)) = half4(0.0h);
      *((threadgroup half4*)(sX + xr * 68 + xc + 4)) = half4(0.0h);
    }

    // 2. Coalesced 2-block MXFP4 load + exact power-of-2 scale unpack into sW[64][68]
    // Multiply by 256.0f (exact +8 exponent shift) so tiny E8M0 scales never hit FP16 subnormals!
    threadgroup half* sw_dst = sW + wr * 68 + w_col;
    if (bi < nblk && wrow != nullptr) {
      const half hs = half(muse_mxfp4_half_scale(srow[bi]) * 256.0f);
      const uint4 wq = wrow[bi];
      half4 v0, v1;
      muse_unpack_mxfp4_u32_h4(wq.x, v0, v1);
      *((threadgroup half4*)(sw_dst + 0))  = v0 * hs;
      *((threadgroup half4*)(sw_dst + 4))  = v1 * hs;
      muse_unpack_mxfp4_u32_h4(wq.y, v0, v1);
      *((threadgroup half4*)(sw_dst + 8))  = v0 * hs;
      *((threadgroup half4*)(sw_dst + 12)) = v1 * hs;
      muse_unpack_mxfp4_u32_h4(wq.z, v0, v1);
      *((threadgroup half4*)(sw_dst + 16)) = v0 * hs;
      *((threadgroup half4*)(sw_dst + 20)) = v1 * hs;
      muse_unpack_mxfp4_u32_h4(wq.w, v0, v1);
      *((threadgroup half4*)(sw_dst + 24)) = v0 * hs;
      *((threadgroup half4*)(sw_dst + 28)) = v1 * hs;
    } else {
      for (int j = 0; j < 32; j += 4) *((threadgroup half4*)(sw_dst + j)) = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Hardware simdgroup_half8x8 -> float8x8 MMA across 64 K-elements (stride=68, 0 bank conflicts!)
    const int k_lim = min(64, a.K - k0);
#pragma unroll
    for (int ks = 0; ks < 64; ks += 8) {
      if (ks >= k_lim) break;
      simdgroup_half8x8 fa0, fb0, fb1;
      simdgroup_load(fa0, sX + ks, 68, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + (wn + 0) * 68 + ks, 68, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + (wn + 8) * 68 + ks, 68, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc00, fa0, fb0, acc00);
      simdgroup_multiply_accumulate(acc01, fa0, fb1, acc01);
      if (has_hi_m) {
        simdgroup_half8x8 fa1;
        simdgroup_load(fa1, sX + 8 * 68 + ks, 68, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc10, fa1, fb0, acc10);
        simdgroup_multiply_accumulate(acc11, fa1, fb1, acc11);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 4. Single final store via aliased sC[16][64] (0 extra TG memory!)
  simdgroup_store(acc00, sC + wn, 64, ulong2(0, 0), false);
  simdgroup_store(acc01, sC + wn + 8, 64, ulong2(0, 0), false);
  if (has_hi_m) {
    simdgroup_store(acc10, sC + 8 * 64 + wn, 64, ulong2(0, 0), false);
    simdgroup_store(acc11, sC + 8 * 64 + wn + 8, 64, ulong2(0, 0), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 16 * 64; idx += 128) {
    const int gm = idx >> 6;
    const int lc = idx & 63;
    const int gn = wg_n + lc;
    if (gm < a.M && gn < a.N) {
      const ulong out_i = ulong(gm) * ulong(a.N) + ulong(gn);
      const float val = sC[idx] * (1.0f / 256.0f);
      a.y[out_i] = (a.add_res != 0) ? (a.y[out_i] + val) : val;
    }
  }
}

// ---------------------------------------------------------------------------
// 4D. Bank-Conflict-Free Persistent-Accumulator simdgroup_half8x8 -> float8x8
//     Q8_0 SOA GEMM (M = 2..16, 64 N-rows/tg, BK=64, stride=68).
// Uses 10,880 B (10.625 KiB <= 16 KiB) aliased TG pool + 256x exponent pre-scale
// to prevent FP16 subnormal precision loss while keeping accumulators in AMX regs.
// Grid: ((N + 63) / 64, 1, 1), Block: 128.
// ---------------------------------------------------------------------------

struct MuseQ8Wmma16Args {
  device const uchar*  w_qs;
  device const ushort* w_d;
  int                  d_stride;
  device const ushort* x_f16;
  device float*        y;
  int                  M;
  int                  N;
  int                  K;
  int                  add_res;
};

inline void muse_unpack_q8_u32_to_half4(
    uint q4, half hs, thread half4& out) {
  const char4 c4 = as_type<char4>(q4);
  out = half4(half(c4.x), half(c4.y), half(c4.z), half(c4.w)) * hs;
}

kernel void k_muse_q8_0_wmma16(
    constant MuseQ8Wmma16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 64;
  if (wg_n >= a.N || a.M <= 0) return;

  // Aliased 10,880 B (10.625 KiB <= 16 KiB -> 2+ WGs/core):
  //   sX[16][68] (2,176 B) + sW[64][68] (8,704 B), aliased with sC[16][64] (4,096 B).
  threadgroup uint s_tg[2720];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);
  threadgroup half*  sW = (threadgroup half*)(s_tg + 544);
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);

  const int nblk = a.K >> 5;
  const int wr = int(tid >> 1u);          // 0..63 (all 64 weight rows in 1 parallel pass)
  const int wb = int(tid & 1u);           // 0..1  (2 blocks of 32 = 64 K per iter)
  const int xr = int(tid >> 3u);          // 0..15 (all 16 activation rows in 1 pass)
  const int xc = int((tid & 7u) << 3u);   // 0, 8, ..., 56 (8 halfs = 16B coalesced/thread)

  device const uint4* wrow = (wg_n + wr < a.N)
      ? (device const uint4*)(a.w_qs + ulong(wg_n + wr) * ulong(a.K)) : nullptr;
  device const ushort* drow = (wg_n + wr < a.N)
      ? (a.w_d + ulong(wg_n + wr) * ulong(a.d_stride)) : nullptr;
  device const uint4* xrow = (xr < a.M)
      ? (device const uint4*)(a.x_f16 + ulong(xr) * ulong(a.K)) : nullptr;

  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const bool has_hi_m = (a.M > 8);
  const int wn = int(sg) * 16;

  uint4 pf_x = uint4(0u);
  uint4 pf_wq0 = uint4(0u), pf_wq1 = uint4(0u);
  ushort pf_wd = 0u;
  if (nblk > 0) {
    pf_x = (xrow != nullptr && xc < a.K) ? xrow[xc >> 3] : uint4(0u);
    if (wb < nblk && wrow != nullptr) {
      pf_wd = drow[wb];
      pf_wq0 = wrow[ulong(wb) * 2ul + 0ul];
      pf_wq1 = wrow[ulong(wb) * 2ul + 1ul];
    }
  }

  for (int b0 = 0; b0 < nblk; b0 += 2) {
    const int k0 = b0 << 5;
    const int bi = b0 + wb;
    const int w_col = wb << 5;

    // 1. Commit prefetched sX[16][68] (16B/thread)
    *((threadgroup uint4*)(sX + xr * 68 + xc)) = pf_x;

    // 2. Unpack prefetched Q8_0 SOA + 256x exponent pre-scale into sW[64][68]
    threadgroup half* sw_dst = sW + wr * 68 + w_col;
    if (bi < nblk && wrow != nullptr) {
      const half hs = half(f16_to_f32(pf_wd) * 256.0f);
      half4 v;
      muse_unpack_q8_u32_to_half4(pf_wq0.x, hs, v); *((threadgroup half4*)(sw_dst + 0))  = v;
      muse_unpack_q8_u32_to_half4(pf_wq0.y, hs, v); *((threadgroup half4*)(sw_dst + 4))  = v;
      muse_unpack_q8_u32_to_half4(pf_wq0.z, hs, v); *((threadgroup half4*)(sw_dst + 8))  = v;
      muse_unpack_q8_u32_to_half4(pf_wq0.w, hs, v); *((threadgroup half4*)(sw_dst + 12)) = v;
      muse_unpack_q8_u32_to_half4(pf_wq1.x, hs, v); *((threadgroup half4*)(sw_dst + 16)) = v;
      muse_unpack_q8_u32_to_half4(pf_wq1.y, hs, v); *((threadgroup half4*)(sw_dst + 20)) = v;
      muse_unpack_q8_u32_to_half4(pf_wq1.z, hs, v); *((threadgroup half4*)(sw_dst + 24)) = v;
      muse_unpack_q8_u32_to_half4(pf_wq1.w, hs, v); *((threadgroup half4*)(sw_dst + 28)) = v;
    } else {
      *((threadgroup uint4*)(sw_dst + 0))  = uint4(0u);
      *((threadgroup uint4*)(sw_dst + 8))  = uint4(0u);
      *((threadgroup uint4*)(sw_dst + 16)) = uint4(0u);
      *((threadgroup uint4*)(sw_dst + 24)) = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Issue global prefetch for b0 + 2 BEFORE AMX loop so DRAM loads overlap compute
    const int b_next = b0 + 2;
    if (b_next < nblk) {
      const int k_next = b_next << 5;
      const int bi_next = b_next + wb;
      pf_x = (xrow != nullptr && k_next + xc < a.K) ? xrow[(k_next + xc) >> 3] : uint4(0u);
      if (bi_next < nblk && wrow != nullptr) {
        pf_wd = drow[bi_next];
        pf_wq0 = wrow[ulong(bi_next) * 2ul + 0ul];
        pf_wq1 = wrow[ulong(bi_next) * 2ul + 1ul];
      } else {
        pf_wd = 0u;
        pf_wq0 = uint4(0u);
        pf_wq1 = uint4(0u);
      }
    }

    // 4. Hardware simdgroup_half8x8 -> float8x8 AMX across 64 K-elements (stride=68)
    const int k_lim = min(64, a.K - k0);
#pragma unroll
    for (int ks = 0; ks < 64; ks += 8) {
      if (ks >= k_lim) break;
      simdgroup_half8x8 fa0, fb0, fb1;
      simdgroup_load(fa0, sX + ks, 68, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + (wn + 0) * 68 + ks, 68, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + (wn + 8) * 68 + ks, 68, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc00, fa0, fb0, acc00);
      simdgroup_multiply_accumulate(acc01, fa0, fb1, acc01);
      if (has_hi_m) {
        simdgroup_half8x8 fa1;
        simdgroup_load(fa1, sX + 8 * 68 + ks, 68, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc10, fa1, fb0, acc10);
        simdgroup_multiply_accumulate(acc11, fa1, fb1, acc11);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 4. Single final store via aliased sC[16][64]
  simdgroup_store(acc00, sC + wn, 64, ulong2(0, 0), false);
  simdgroup_store(acc01, sC + wn + 8, 64, ulong2(0, 0), false);
  if (has_hi_m) {
    simdgroup_store(acc10, sC + 8 * 64 + wn, 64, ulong2(0, 0), false);
    simdgroup_store(acc11, sC + 8 * 64 + wn + 8, 64, ulong2(0, 0), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 16 * 64; idx += 128) {
    const int gm = idx >> 6;
    const int lc = idx & 63;
    const int gn = wg_n + lc;
    if (gm < a.M && gn < a.N) {
      const ulong out_i = ulong(gm) * ulong(a.N) + ulong(gn);
      const float val = sC[idx] * (1.0f / 256.0f);
      a.y[out_i] = (a.add_res != 0) ? (a.y[out_i] + val) : val;
    }
  }
}

// Single-simdgroup N=16 x M=16 Q8_0 SoA GEMM (M = 2..16, BK=32, 2,304 B TG).
// Eliminates cross-simdgroup barriers and prefetches the next Q8_0 block into regs.
// Grid: ((N + 15) / 16, 1, 1), Block: 32.
kernel void k_muse_q8_0_wmma_1sg_n16_m16(
    constant MuseQ8Wmma16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int wg_n = int(tgid.x) * 16;
  if (wg_n >= a.N || a.M <= 0) return;
  threadgroup uint s_tg[576]; // sX[16][36] + sW[16][36], aliased w/ sC[16][16]
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);
  threadgroup half*  sW = (threadgroup half*)(s_tg + 288);
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);

  const int nblk = a.K >> 5;
  const int wr = int(lane >> 1u), wh = int(lane & 1u);
  const int xr0 = int(lane >> 2u), xc = int((lane & 3u) << 3);
  const bool wok = (wg_n + wr < a.N);
  device const uint4* wrow = wok
      ? (device const uint4*)(a.w_qs + ulong(wg_n + wr) * ulong(a.K)) : nullptr;
  device const ushort* drow = wok
      ? (a.w_d + ulong(wg_n + wr) * ulong(a.d_stride)) : nullptr;
  device const uint4* xp0 = (xr0 < a.M)
      ? (device const uint4*)(a.x_f16 + ulong(xr0) * ulong(a.K)) : nullptr;
  device const uint4* xp1 = (xr0 + 8 < a.M)
      ? (device const uint4*)(a.x_f16 + ulong(xr0 + 8) * ulong(a.K)) : nullptr;

  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint4 px0 = uint4(0u), px1 = uint4(0u), pw = uint4(0u);
  ushort pd = 0u;
  if (nblk > 0) {
    if (xp0 != nullptr) px0 = xp0[xc >> 3];
    if (xp1 != nullptr) px1 = xp1[xc >> 3];
    if (wok) { pw = wrow[wh]; pd = drow[0]; }
  }

  for (int b = 0; b < nblk; ++b) {
    *((threadgroup uint4*)(sX + xr0 * 36 + xc)) = px0;
    *((threadgroup uint4*)(sX + (xr0 + 8) * 36 + xc)) = px1;
    threadgroup half* sw = sW + wr * 36 + (wh << 4);
    if (wok) {
      const half hs = half(f16_to_f32(pd) * 256.0f);
      half4 v0, v1, v2, v3;
      muse_unpack_q8_u32_to_half4(pw.x, hs, v0);
      muse_unpack_q8_u32_to_half4(pw.y, hs, v1);
      muse_unpack_q8_u32_to_half4(pw.z, hs, v2);
      muse_unpack_q8_u32_to_half4(pw.w, hs, v3);
      *((threadgroup half4*)(sw +  0)) = v0;
      *((threadgroup half4*)(sw +  4)) = v1;
      *((threadgroup half4*)(sw +  8)) = v2;
      *((threadgroup half4*)(sw + 12)) = v3;
    } else {
      for (int j = 0; j < 16; j += 4) *((threadgroup half4*)(sw + j)) = half4(0.0h);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (b + 1 < nblk) {
      const int kn = (b + 1) << 5;
      if (xp0 != nullptr) px0 = xp0[(kn + xc) >> 3];
      if (xp1 != nullptr) px1 = xp1[(kn + xc) >> 3];
      if (wok) { pw = wrow[(b + 1) * 2 + wh]; pd = drow[b + 1]; }
    }

#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa0, fa1, fb0, fb1;
      simdgroup_load(fa0, sX + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + 8 * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc00, fa0, fb0, acc00);
      simdgroup_multiply_accumulate(acc01, fa0, fb1, acc01);
      simdgroup_multiply_accumulate(acc10, fa1, fb0, acc10);
      simdgroup_multiply_accumulate(acc11, fa1, fb1, acc11);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc00, sC, 16, ulong2(0, 0), false);
  simdgroup_store(acc01, sC + 8, 16, ulong2(0, 0), false);
  simdgroup_store(acc10, sC + 8 * 16, 16, ulong2(0, 0), false);
  simdgroup_store(acc11, sC + 8 * 16 + 8, 16, ulong2(0, 0), false);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(lane); idx < 16 * 16; idx += 32) {
    const int gm = idx >> 4, gn = wg_n + (idx & 15);
    if (gm < a.M && gn < a.N) {
      const ulong oi = ulong(gm) * ulong(a.N) + ulong(gn);
      const float v = sC[idx] * (1.0f / 256.0f);
      a.y[oi] = (a.add_res != 0) ? (a.y[oi] + v) : v;
    }
  }
}

// ---------------------------------------------------------------------------
// 4E. Pipelined 32x64 OCP MXFP4 GEMM (M = 17..32, BK=64, 128 threads, 12.75 KiB TG).
// Keeps TG memory <= 16 KiB (2x higher occupancy than wmma64's 17 KiB) and eliminates
// the 50-73% M-tile waste of 64x64 tiles for M=17..32 (2.08x faster on M5 Pro).
// Grid: ((N + 63) / 64, (M + 31) / 32, 1), Block: 128.
// ---------------------------------------------------------------------------

kernel void k_muse_mxfp4_wmma32(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 64;
  const int wg_m = int(tgid.y) * 32;
  if (wg_n >= a.N || wg_m >= a.M) return;

  // sX[32][68] (4,352 B) + sW[64][68] (8,704 B) = 13,056 B (12.75 KiB <= 16 KiB), aliased w/ sC[32][64] (8,192 B).
  threadgroup uint s_tg[3264];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);
  threadgroup half*  sW = (threadgroup half*)(s_tg + 1088);
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);

  const int nblk = a.K >> 5;
  const int wm = int(sg >> 1u) * 16;    // 0 or 16
  const int wn = int(sg & 1u) * 32;     // 0 or 32
  const int wr = int(tid >> 1u);        // 0..63
  const int wb = int(tid & 1u);         // 0..1
  const int xr0 = int(tid >> 3u);       // 0..15 (x2 passes = 32 M-rows)
  const int xc = int((tid & 7u) << 3);  // 0, 8, ..., 56 (16B/thread)

  device const uint4* wrow = (wg_n + wr < a.N)
      ? (device const uint4*)(a.w_qs + ulong(wg_n + wr) * ulong(nblk) * 16ul) : nullptr;
  device const uchar* srow = (wg_n + wr < a.N)
      ? (a.w_sc + ulong(wg_n + wr) * ulong(a.sc_stride)) : nullptr;
  device const uint4* xp0 = (wg_m + xr0 < a.M)
      ? (device const uint4*)(a.x_f16 + ulong(wg_m + xr0) * ulong(a.K)) : nullptr;
  device const uint4* xp1 = (wg_m + xr0 + 16 < a.M)
      ? (device const uint4*)(a.x_f16 + ulong(wg_m + xr0 + 16) * ulong(a.K)) : nullptr;

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  uint4 pf_x0 = uint4(0u), pf_x1 = uint4(0u), pf_wq = uint4(0u);
  uchar pf_sc = 0u;
  if (nblk > 0) {
    const bool kok = (xc < a.K);
    pf_x0 = (xp0 != nullptr && kok) ? xp0[xc >> 3] : uint4(0u);
    pf_x1 = (xp1 != nullptr && kok) ? xp1[xc >> 3] : uint4(0u);
    if (wb < nblk && wrow != nullptr) {
      pf_wq = wrow[wb];
      pf_sc = srow[wb];
    }
  }

  for (int b0 = 0; b0 < nblk; b0 += 2) {
    const int k0 = b0 << 5;
    const int bi = b0 + wb;
    *((threadgroup uint4*)(sX + xr0 * 68 + xc)) = pf_x0;
    *((threadgroup uint4*)(sX + (xr0 + 16) * 68 + xc)) = pf_x1;

    threadgroup half* sw_dst = sW + wr * 68 + (wb << 5);
    if (bi < nblk && wrow != nullptr) {
      const half hs = half(muse_mxfp4_half_scale(pf_sc) * 256.0f);
      half4 v0, v1;
      muse_unpack_mxfp4_u32_h4(pf_wq.x, v0, v1);
      *((threadgroup half4*)(sw_dst + 0))  = v0 * hs;
      *((threadgroup half4*)(sw_dst + 4))  = v1 * hs;
      muse_unpack_mxfp4_u32_h4(pf_wq.y, v0, v1);
      *((threadgroup half4*)(sw_dst + 8))  = v0 * hs;
      *((threadgroup half4*)(sw_dst + 12)) = v1 * hs;
      muse_unpack_mxfp4_u32_h4(pf_wq.z, v0, v1);
      *((threadgroup half4*)(sw_dst + 16)) = v0 * hs;
      *((threadgroup half4*)(sw_dst + 20)) = v1 * hs;
      muse_unpack_mxfp4_u32_h4(pf_wq.w, v0, v1);
      *((threadgroup half4*)(sw_dst + 24)) = v0 * hs;
      *((threadgroup half4*)(sw_dst + 28)) = v1 * hs;
    } else {
      for (int j = 0; j < 32; j += 4) *((threadgroup half4*)(sw_dst + j)) = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int b_next = b0 + 2;
    if (b_next < nblk) {
      const int k_next = b_next << 5;
      const int bi_next = b_next + wb;
      const int x8 = (k_next + xc) >> 3;
      const bool kok = (k_next + xc < a.K);
      pf_x0 = (xp0 != nullptr && kok) ? xp0[x8] : uint4(0u);
      pf_x1 = (xp1 != nullptr && kok) ? xp1[x8] : uint4(0u);
      if (bi_next < nblk && wrow != nullptr) {
        pf_wq = wrow[bi_next];
        pf_sc = srow[bi_next];
      } else {
        pf_wq = uint4(0u);
        pf_sc = 0u;
      }
    }

    const int k_lim = min(64, a.K - k0);
#pragma unroll
    for (int ks = 0; ks < 64; ks += 8) {
      if (ks >= k_lim) break;
      simdgroup_half8x8 fa0, fa1;
      simdgroup_load(fa0, sX + (wm + 0) * 68 + ks, 68, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + (wm + 8) * 68 + ks, 68, ulong2(0, 0), false);
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_half8x8 fb;
        simdgroup_load(fb, sW + (wn + in * 8) * 68 + ks, 68, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
        simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      simdgroup_store(acc[im][in], sC + (wm + im * 8) * 64 + wn + in * 8, 64, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 32 * 64; idx += 128) {
    const int gm = wg_m + (idx >> 6);
    const int gn = wg_n + (idx & 63);
    if (gm < a.M && gn < a.N) {
      const ulong out_i = ulong(gm) * ulong(a.N) + ulong(gn);
      const float val = sC[idx] * (1.0f / 256.0f);
      a.y[out_i] = (a.add_res != 0) ? (a.y[out_i] + val) : val;
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Pipelined Double-Prefetched Bank-Conflict-Free Persistent-Accumulator
//    simdgroup_half8x8 -> float8x8 64x64 OCP MXFP4 GEMM (M > 32 prefill, BK=64).
// Exact 17,408 B (17.0 KiB <= 32 KiB) aliased TG pool with stride=68:
//   sX[64][68] (8,704 B) + sW[64][68] (8,704 B), aliased with 2-half sC[32][64] (8,192 B).
// Overlaps global tile prefetch for b0 + 2 into registers with simdgroup_multiply_accumulate
// on tile b0! 256 threads (8 simdgroups): 4 threads/weight-row.
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Block: 256.
// ---------------------------------------------------------------------------

kernel void k_muse_mxfp4_wmma64(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 64;
  const int wg_m = int(tgid.y) * 64;
  if (wg_n >= a.N || wg_m >= a.M) return;

  threadgroup uint s_tg[4352];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);     // [64][68] = 8,704 B
  threadgroup half*  sW = (threadgroup half*)(s_tg + 2176);  // [64][68] = 8,704 B
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);    // [32][64] = 8,192 B (2-half epilogue)

  const int nblk = a.K >> 5;
  const int wm = int(sg >> 1u) * 16;    // 0, 16, 32, 48
  const int wn = int(sg & 1u) * 32;     // 0, 32
  const int xr0 = int(tid >> 3u);       // 0..31 (x 2 passes = 64 M-rows)
  const int xc  = int((tid & 7u) << 3u);// 0, 8, ..., 56 (8 halfs = 16B/thread)
  const int wr  = int(tid >> 2u);       // 0..63 (all 64 weight rows in 1 pass)
  const int w_sub = int(tid & 3u);      // 0..3  (4 threads per row = 16 weights/thread)
  const int w_bo = w_sub >> 1;          // 0 or 1 (which 32-elem block of 64)
  const int w_hi = w_sub & 1;           // 0 or 1 (which 16-elem half of 32)
  const int w_col = w_sub << 4;         // 0, 16, 32, 48

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const int gn = wg_n + wr;
  device const uint2* wrow = (gn < a.N)
      ? (device const uint2*)(a.w_qs + ulong(gn) * ulong(nblk) * 16ul) : nullptr;
  device const uchar* srow = (gn < a.N)
      ? (a.w_sc + ulong(gn) * ulong(a.sc_stride)) : nullptr;
  const int gm0 = wg_m + xr0;
  const int gm1 = wg_m + xr0 + 32;
  device const uint4* xp0 = (gm0 < a.M) ? (device const uint4*)(a.x_f16 + ulong(gm0) * ulong(a.K)) : nullptr;
  device const uint4* xp1 = (gm1 < a.M) ? (device const uint4*)(a.x_f16 + ulong(gm1) * ulong(a.K)) : nullptr;

  // Software-pipelined prefetch state for next BK=64 tile
  uint4 pf_x0 = uint4(0u);
  uint4 pf_x1 = uint4(0u);
  uint2 pf_wq = uint2(0u);
  uchar pf_sc = 0u;

  if (nblk > 0) {
    const bool k_ok = (xc < a.K);
    const int x8 = xc >> 3;
    pf_x0 = (xp0 != nullptr && k_ok) ? xp0[x8] : uint4(0u);
    pf_x1 = (xp1 != nullptr && k_ok) ? xp1[x8] : uint4(0u);
    if (w_bo < nblk && wrow != nullptr) {
      pf_wq = wrow[w_bo * 2 + w_hi];
      pf_sc = srow[w_bo];
    }
  }

  for (int b0 = 0; b0 < nblk; b0 += 2) {
    const int k0 = b0 << 5;

    // 1. Commit prefetched X and W into bank-conflict-free stride=68 TG SRAM
    *((threadgroup uint4*)(sX + xr0 * 68 + xc))        = pf_x0;
    *((threadgroup uint4*)(sX + (xr0 + 32) * 68 + xc)) = pf_x1;

    threadgroup half* sw_dst = sW + wr * 68 + w_col;
    if (b0 + w_bo < nblk && wrow != nullptr) {
      const half hs = half(muse_mxfp4_half_scale(pf_sc) * 256.0f);
      half4 v0, v1;
      muse_unpack_mxfp4_u32_h4(pf_wq.x, v0, v1);
      *((threadgroup half4*)(sw_dst + 0))  = v0 * hs;
      *((threadgroup half4*)(sw_dst + 4))  = v1 * hs;
      muse_unpack_mxfp4_u32_h4(pf_wq.y, v0, v1);
      *((threadgroup half4*)(sw_dst + 8))  = v0 * hs;
      *((threadgroup half4*)(sw_dst + 12)) = v1 * hs;
    } else {
      *((threadgroup uint4*)(sw_dst + 0)) = uint4(0u);
      *((threadgroup uint4*)(sw_dst + 8)) = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Issue global prefetch for tile b0 + 2 BEFORE AMX loop so DRAM fetches overlap compute
    const int b_next = b0 + 2;
    if (b_next < nblk) {
      const int k_next = b_next << 5;
      const int bi_next = b_next + w_bo;
      const bool k_ok_next = (k_next + xc < a.K);
      const int x8_next = (k_next + xc) >> 3;
      pf_x0 = (xp0 != nullptr && k_ok_next) ? xp0[x8_next] : uint4(0u);
      pf_x1 = (xp1 != nullptr && k_ok_next) ? xp1[x8_next] : uint4(0u);
      if (bi_next < nblk && wrow != nullptr) {
        pf_wq = wrow[bi_next * 2 + w_hi];
        pf_sc = srow[bi_next];
      } else {
        pf_wq = uint2(0u);
        pf_sc = 0u;
      }
    }

    // 3. Peak-throughput 8-simdgroup 64x64 hardware AMX across 64 K-elements (stride=68)
    const int k_lim = min(64, a.K - k0);
#pragma unroll
    for (int ks = 0; ks < 64; ks += 8) {
      if (ks >= k_lim) break;
      simdgroup_half8x8 fa0, fa1;
      simdgroup_load(fa0, sX + (wm + 0) * 68 + ks, 68, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + (wm + 8) * 68 + ks, 68, ulong2(0, 0), false);
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_half8x8 fb;
        simdgroup_load(fb, sW + (wn + in * 8) * 68 + ks, 68, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
        simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 4. 2-half aliased sC[32][64] epilogue
  for (int half_idx = 0; half_idx < 2; ++half_idx) {
    const int m_off = half_idx * 32;
    if (wg_m + m_off >= a.M) break;
    if (int(sg >> 2u) == half_idx) {
      const int local_m = wm - m_off;
#pragma unroll
      for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          simdgroup_store(acc[im][in], sC + (local_m + im * 8) * 64 + wn + in * 8, 64, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < 32 * 64; idx += 256) {
      const int lr_o = idx >> 6;
      const int lc_o = idx & 63;
      const int gm = wg_m + m_off + lr_o;
      const int gn_o = wg_n + lc_o;
      if (gm < a.M && gn_o < a.N) {
        const ulong out_i = ulong(gm) * ulong(a.N) + ulong(gn_o);
        const float val = sC[idx] * (1.0f / 256.0f);
        a.y[out_i] = (a.add_res != 0) ? (a.y[out_i] + val) : val;
      }
    }
    if (half_idx == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---------------------------------------------------------------------------
// 5a. MSL 3.1 BK=128 32x64 4-simdgroup OCP MXFP4 GEMM (Apple9 / M3 Ultra &
//     MSL 3.1 fallback for M >= 17). Halves threadgroup barriers vs BK=64
//     wmma64/wmma32 (104 vs 208 on K=6656), doubles TG count for 80-core GPUs,
//     and keeps 25.5 KiB TG SRAM (stride=136, 16B aligned) with 2x4 float8x8
//     accumulators and clean sC epilogue (no .thread_elements() spill).
// Grid: ((N + 63) / 64, (M + 31) / 32, 1), Block: 128.
// ---------------------------------------------------------------------------
kernel void k_muse_mxfp4_wmma32x64_bk128(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 64;
  const int wg_m = int(tgid.y) * 32;
  if (wg_n >= a.N || wg_m >= a.M) return;

  threadgroup uint s_tg[6528];
  threadgroup half*  sX = reinterpret_cast<threadgroup half*>(s_tg + 0);     // [32][136] = 8,704 B
  threadgroup half*  sW = reinterpret_cast<threadgroup half*>(s_tg + 2176);  // [64][136] = 17,408 B
  threadgroup float* sC = reinterpret_cast<threadgroup float*>(s_tg + 2176); // [32][64]  = 8,192 B

  const int nblk = a.K >> 5;
  const int wm = int(sg >> 1u) * 16;  // 0, 16
  const int wn = int(sg & 1u) * 32;   // 0, 32

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const int xr = int(tid >> 2u);  // 0..31 (all 32 M-rows in 1 pass)
  const int xc = int(tid & 3u);   // 0..3  (32 halfs/thread)
  const int wr = int(tid >> 1u);  // 0..63 (all 64 N-rows in 1 pass)
  const int wc = int(tid & 1u);   // 0..1  (64 weights/thread)
  const int gm = wg_m + xr;
  const int gn = wg_n + wr;
  device const uint4* xp = (gm < a.M)
      ? reinterpret_cast<device const uint4*>(a.x_f16 + ulong(gm) * ulong(a.K)) : nullptr;
  device const uint4* wp = (gn < a.N)
      ? reinterpret_cast<device const uint4*>(a.w_qs + ulong(gn) * ulong(nblk) * 16ul) : nullptr;
  device const uchar* sp = (gn < a.N)
      ? (a.w_sc + ulong(gn) * ulong(a.sc_stride)) : nullptr;

  const bool x_fast = (xp != nullptr);
  const bool w_fast = (wp != nullptr);
  const bool full_k_tile = ((nblk & 3) == 0);

  uint4 pf_w0 = uint4(0u), pf_w1 = uint4(0u);
  uchar pf_s0 = 0u, pf_s1 = 0u;
  if (nblk > 0 && w_fast) {
    const int bi0 = wc * 2;
    const int bi1 = bi0 + 1;
    if (full_k_tile || bi0 < nblk) { pf_w0 = wp[bi0]; pf_s0 = sp[bi0]; }
    if (full_k_tile || bi1 < nblk) { pf_w1 = wp[bi1]; pf_s1 = sp[bi1]; }
  }

  for (int b0 = 0; b0 < nblk; b0 += 4) {
    const int bi_x = b0 + xc;
    threadgroup uint4* dx = reinterpret_cast<threadgroup uint4*>(sX + xr * 136 + xc * 32);
    if (x_fast && (full_k_tile || bi_x < nblk)) {
      const int x0 = bi_x << 2;
      dx[0] = xp[x0 + 0];
      dx[1] = xp[x0 + 1];
      dx[2] = xp[x0 + 2];
      dx[3] = xp[x0 + 3];
    } else {
      dx[0] = uint4(0u);
      dx[1] = uint4(0u);
      dx[2] = uint4(0u);
      dx[3] = uint4(0u);
    }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int bi = b0 + wc * 2 + j;
      threadgroup half4* dw =
          reinterpret_cast<threadgroup half4*>(sW + wr * 136 + (wc * 2 + j) * 32);
      if (w_fast && (full_k_tile || bi < nblk)) {
        const uint4 q = (j == 0) ? pf_w0 : pf_w1;
        const uchar s = (j == 0) ? pf_s0 : pf_s1;
        const half hs = half(muse_mxfp4_half_scale(s) * 256.0f);
        half4 v0, v1;
        muse_unpack_mxfp4_u32_h4(q.x, v0, v1); dw[0] = v0 * hs; dw[1] = v1 * hs;
        muse_unpack_mxfp4_u32_h4(q.y, v0, v1); dw[2] = v0 * hs; dw[3] = v1 * hs;
        muse_unpack_mxfp4_u32_h4(q.z, v0, v1); dw[4] = v0 * hs; dw[5] = v1 * hs;
        muse_unpack_mxfp4_u32_h4(q.w, v0, v1); dw[6] = v0 * hs; dw[7] = v1 * hs;
      } else {
#pragma unroll
        for (int z = 0; z < 8; ++z) dw[z] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Overlap next K=128 tile's weight DRAM fetch with current tile's AMX loop.
    const int bn = b0 + 4;
    if (bn < nblk && w_fast) {
      const int bi0 = bn + wc * 2;
      const int bi1 = bi0 + 1;
      if (full_k_tile || bi0 < nblk) { pf_w0 = wp[bi0]; pf_s0 = sp[bi0]; }
      else { pf_w0 = uint4(0u); pf_s0 = 0u; }
      if (full_k_tile || bi1 < nblk) { pf_w1 = wp[bi1]; pf_s1 = sp[bi1]; }
      else { pf_w1 = uint4(0u); pf_s1 = 0u; }
    }

#pragma unroll
    for (int ks = 0; ks < 128; ks += 8) {
      simdgroup_half8x8 fa0, fa1;
      simdgroup_load(fa0, sX + (wm + 0) * 136 + ks, 136, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + (wm + 8) * 136 + ks, 136, ulong2(0, 0), false);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 fb;
        simdgroup_load(fb, sW + (wn + j * 8) * 136 + ks, 136, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][j], fa0, fb, acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], fa1, fb, acc[1][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      simdgroup_store(acc[i][j], sC + (wm + i * 8) * 64 + wn + j * 8, 64, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 32 * 64; idx += 128) {
    const int gm_o = wg_m + (idx >> 6);
    const int gn_o = wg_n + (idx & 63);
    if (gm_o < a.M && gn_o < a.N) {
      const ulong out_i = ulong(gm_o) * ulong(a.N) + ulong(gn_o);
      const float val = sC[idx] * (1.0f / 256.0f);
      a.y[out_i] = (a.add_res != 0) ? (a.y[out_i] + val) : val;
    }
  }
}

// ---------------------------------------------------------------------------
// 5b. Metal 4.1 Native Hardware MXFP4 Neural Accelerator GEMM (Apple10 / M5+).
// Zero nibble unpack, zero threadgroup staging, exact E2M1 + UE8M0 block-32.
// Tensor layouts: A=[M,K] half, B=[N,K] packed E2M1 + UE8M0 scales[N,K/32], C=[M,N] float.
// ---------------------------------------------------------------------------
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 410
#include <metal_packed_numeric>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if defined(__HAVE_TENSOR_MULTIPLANE__) && defined(__HAVE_METAL_FP4_E2M1_FORMAT_TYPE__)
template <int kTileM, int kTileN, int kSgs>
inline void muse_mxfp4_mpp_run(constant MuseMxfp4GemmArgs& a, uint3 tgid) {
  using namespace mpp::tensor_ops;
  using mxfp4_scales_t = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>;
  using mxfp4_dev_t = tensor<device metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_inline, mxfp4_scales_t>;
  auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device half*>(reinterpret_cast<device const half*>(a.x_f16)),
      dextents<int32_t, 2>(a.K, a.M));
  auto tB = mxfp4_dev_t(
      const_cast<device uchar*>(a.w_qs),
      dextents<int32_t, 2>(a.K, a.N),
      mxfp4_scales_t(const_cast<device uchar*>(a.w_sc)));
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      a.y, dextents<int32_t, 2>(a.N, a.M));
  auto mA = tA.slice(0, int32_t(tgid.y) * kTileM);
  auto mB = tB.slice(0, int32_t(tgid.x) * kTileN);
  auto mC = tC.slice(int32_t(tgid.x) * kTileN, int32_t(tgid.y) * kTileM);
  if (a.add_res != 0) {
    constexpr auto desc = matmul2d_descriptor(
        kTileM, kTileN, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<kSgs>> op;
    op.run(mA, mB, mC);
  } else {
    constexpr auto desc = matmul2d_descriptor(
        kTileM, kTileN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<kSgs>> op;
    op.run(mA, mB, mC);
  }
}

// Grid: ((N + 63) / 64, (M + 15) / 16, 1), Block: 64 (2 simdgroups).
kernel void k_muse_mxfp4_mpp_m16(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  muse_mxfp4_mpp_run<16, 64, 2>(a, tgid);
}

// Grid: ((N + 63) / 64, (M + 31) / 32, 1), Block: 64 (2 simdgroups).
kernel void k_muse_mxfp4_mpp_m32(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  muse_mxfp4_mpp_run<32, 64, 2>(a, tgid);
}

// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Block: 128 (4 simdgroups).
kernel void k_muse_mxfp4_mpp64(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  muse_mxfp4_mpp_run<64, 64, 4>(a, tgid);
}
#endif
#endif

// ---------------------------------------------------------------------------
// 6. QK Weightless RMSNorm (* qk_scale_factor on Q) + NeoX RoPE/NoPE + FP16 KV Write.
// Supports SWA ring (swa_cap > 0), elastic paged full KV (full_page_toks > 0), and flat full KV.
// Grid: (n_heads + n_kv, M, 1), Block: 64.
// ---------------------------------------------------------------------------

struct MuseQkNormRopeKvArgs {
  device float*        qkvg;
  device ushort*       k_cache_single;
  device ushort*       v_cache_single;
  device const ulong*  slot_k_ptrs;
  device const ulong*  slot_v_ptrs;
  device const int*    slot_pos;
  int                  pos0;
  int                  M;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  swa_window;
  float                rope_theta;
  float                qk_eps;
  float                qk_scale_factor;
  int                  full_page_toks;
};

kernel void k_muse_qk_norm_rope_kv_write(
    constant MuseQkNormRopeKvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int h_idx = int(tgid.x);
  const int m = int(tgid.y);
  if (m >= a.M || h_idx >= a.n_heads + a.n_kv) return;

  const int half_hd = a.head_dim >> 1;
  const int qdim = a.n_heads * a.head_dim;
  const int kvdim = a.n_kv * a.head_dim;
  const int stride = 2 * qdim + 2 * kvdim;
  device float* row = a.qkvg + ulong(m) * ulong(stride);

  const int pos = (a.slot_pos != nullptr) ? a.slot_pos[m] : (a.pos0 + m);
  const bool is_q = (h_idx < a.n_heads);
  const int kh = is_q ? h_idx : (h_idx - a.n_heads);
  device float* vec = is_q ? (row + ulong(kh) * ulong(a.head_dim))
                           : (row + ulong(2 * qdim) + ulong(kh) * ulong(a.head_dim));

  threadgroup float s_sum[2];
  float ss = 0.0f;
  for (int d = int(tid); d < half_hd; d += 64) {
    const float x0 = vec[d];
    const float x1 = vec[d + half_hd];
    ss = fma(x0, x0, fma(x1, x1, ss));
  }
  ss = simd_sum(ss);
  if (lane == 0u) s_sum[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = rsqrt((s_sum[0] + s_sum[1]) / float(a.head_dim) + a.qk_eps);
  const float mult = is_q ? (inv * a.qk_scale_factor) : inv;

  device ushort* kdst = nullptr;
  device ushort* vdst = nullptr;
  device const float* vsrc = nullptr;
  if (!is_q) {
    device ushort* kc = (a.slot_k_ptrs != nullptr)
                            ? (device ushort*)a.slot_k_ptrs[m]
                            : a.k_cache_single;
    device ushort* vc = (a.slot_v_ptrs != nullptr)
                            ? (device ushort*)a.slot_v_ptrs[m]
                            : a.v_cache_single;
    kdst = muse_kv_row_rw(kc, pos, kvdim, a.swa_window, a.full_page_toks) + ulong(kh) * ulong(a.head_dim);
    vdst = muse_kv_row_rw(vc, pos, kvdim, a.swa_window, a.full_page_toks) + ulong(kh) * ulong(a.head_dim);
    vsrc = row + ulong(2 * qdim + kvdim) + ulong(kh) * ulong(a.head_dim);
  }

  for (int d = int(tid); d < half_hd; d += 64) {
    float y0 = vec[d] * mult;
    float y1 = vec[d + half_hd] * mult;
    if (a.rope_theta > 0.0f) {
      const float exp_val = float(2 * d) / float(a.head_dim);
      const float freq = float(pos) * powr(a.rope_theta, -exp_val);
      float c_val = 0.0f;
      const float s_val = sincos(freq, c_val);
      const float r0 = y0 * c_val - y1 * s_val;
      const float r1 = y1 * c_val + y0 * s_val;
      y0 = r0;
      y1 = r1;
    }
    if (is_q) {
      vec[d] = y0;
      vec[d + half_hd] = y1;
    } else {
      kdst[d] = f32_to_f16(y0);
      kdst[d + half_hd] = f32_to_f16(y1);
      vdst[d] = f32_to_f16(vsrc[d]);
      vdst[d + half_hd] = f32_to_f16(vsrc[d + half_hd]);
    }
  }
}

// ---------------------------------------------------------------------------
// 6b. House TurboQuant FWHT-128 TQ4 QK Weightless RMSNorm + NeoX RoPE/NoPE
//     + Zero-Upcode Q Forward-FWHT + TQ4 KV Write (head_dim == 128).
// Composes metal_common.metal's tq_fwht128_simd32, tq_tq4_quantize, tq_tq4_centroid!
// Grid: (n_heads + n_kv, M, 1), Block: 32 (1 simdgroup per head, 4 dims/lane!).
// ---------------------------------------------------------------------------

struct MuseQkNormRopeKvTq4Args {
  device float*        qkvg;
  device uchar*        k_cache_single;
  device uchar*        v_cache_single;
  device const ulong*  slot_k_ptrs;
  device const ulong*  slot_v_ptrs;
  device const int*    slot_pos;
  int                  pos0;
  int                  M;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  swa_ring_cap;
  int                  tq4_row_bytes;
  float                rope_theta;
  float                qk_eps;
  float                qk_scale_factor;
  int                  full_page_toks;
  int                  salt_layer;
};

inline int muse_tq8_row_bytes(int n_kv) {
  return ((n_kv * 130 + 15) & ~15);
}

inline void muse_quant_tq8_simd32(
    float4 u, thread uint& out_pk4, thread ushort& out_sc) {
  float amax = max(max(abs(u.x), abs(u.y)), max(abs(u.z), abs(u.w)));
  amax = simd_max(amax);
  if (!(amax > 1e-12f)) {
    out_pk4 = 0u;
    out_sc = 0u;
    return;
  }
  const float sc = amax * (1.0f / 127.0f);
  const float inv_sc = 127.0f / amax;
  const uint q0 = uint(uchar(char(clamp(int(rint(u.x * inv_sc)), -127, 127))));
  const uint q1 = uint(uchar(char(clamp(int(rint(u.y * inv_sc)), -127, 127))));
  const uint q2 = uint(uchar(char(clamp(int(rint(u.z * inv_sc)), -127, 127))));
  const uint q3 = uint(uchar(char(clamp(int(rint(u.w * inv_sc)), -127, 127))));
  out_pk4 = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
  out_sc = f32_to_f16(sc);
}

inline void muse_quant_tq4_simd32(
    float4 u, bool is_key, thread ushort& out_pk, thread ushort& out_sc) {
  const float uu = simd_sum(dot(u, u));
  const float rms = sqrt(uu * (1.0f / 128.0f));
  if (!(rms > 1e-12f)) {
    out_pk = 0u;
    out_sc = 0u;
    return;
  }
  const float inv_rms = 1.0f / rms;
  const uint q0 = tq_tq4_quantize(u.x * inv_rms);
  const uint q1 = tq_tq4_quantize(u.y * inv_rms);
  const uint q2 = tq_tq4_quantize(u.z * inv_rms);
  const uint q3 = tq_tq4_quantize(u.w * inv_rms);
  const float4 c = float4(tq_tq4_centroid(q0), tq_tq4_centroid(q1),
                          tq_tq4_centroid(q2), tq_tq4_centroid(q3));
  const float uz = simd_sum(dot(u, c));
  const float zz = simd_sum(dot(c, c));
  const float alpha = is_key ? ((uz > 1e-12f) ? (uu / uz) : rms)
                             : ((zz > 1e-12f) ? (uz / zz) : rms);
  out_pk = ushort(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
  out_sc = f32_to_f16(alpha);
}

template <bool kIsKTq8>
inline void muse_qk_norm_rope_kv_write_tq_core(
    constant MuseQkNormRopeKvTq4Args& a,
    uint3 tgid,
    uint  lane) {
  const int h_idx = int(tgid.x);
  const int m = int(tgid.y);
  if (m >= a.M || h_idx >= a.n_heads + a.n_kv || a.head_dim != 128) return;

  const int d4 = int(lane) << 2;
  const int qdim = a.n_heads * 128;
  const int kvdim = a.n_kv * 128;
  const int stride = 2 * qdim + 2 * kvdim;
  device float* row = a.qkvg + ulong(m) * ulong(stride);

  const int pos = (a.slot_pos != nullptr) ? a.slot_pos[m] : (a.pos0 + m);
  const bool is_q = (h_idx < a.n_heads);
  const int kh = is_q ? h_idx : (h_idx - a.n_heads);
  const int G = a.n_heads / a.n_kv;
  const uint salt = tq_fwht_kv_salt(a.salt_layer, is_q ? (kh / G) : kh);
  device float* vec = is_q ? (row + ulong(kh) * 128ul)
                           : (row + ulong(2 * qdim) + ulong(kh) * 128ul);

  float4 v = float4(vec[d4 + 0], vec[d4 + 1], vec[d4 + 2], vec[d4 + 3]);
  const float ss = simd_sum(dot(v, v));
  const float inv = rsqrt(ss * (1.0f / 128.0f) + a.qk_eps) * (is_q ? a.qk_scale_factor : 1.0f);
  v *= inv;

  // NeoX RoPE pairing (d, d + 64) across 32 lanes via 1-cycle simd_shuffle_xor(..., 16).
  if (a.rope_theta > 0.0f) {
    const float px = simd_shuffle_xor(v.x, ushort(16));
    const float py = simd_shuffle_xor(v.y, ushort(16));
    const float pz = simd_shuffle_xor(v.z, ushort(16));
    const float pw = simd_shuffle_xor(v.w, ushort(16));
    const bool is_hi = (lane >= 16u);
    const int d_pair0 = int(lane & 15u) << 2;
    float r[4];
    float sv[4] = {v.x, v.y, v.z, v.w};
    float pv[4] = {px, py, pz, pw};
    for (int j = 0; j < 4; ++j) {
      const float freq = float(pos) * powr(a.rope_theta, -float(2 * (d_pair0 + j)) * (1.0f / 128.0f));
      float c_val = 0.0f;
      const float s_val = sincos(freq, c_val);
      r[j] = is_hi ? (sv[j] * c_val + pv[j] * s_val) : (sv[j] * c_val - pv[j] * s_val);
    }
    v = float4(r[0], r[1], r[2], r[3]);
  }

  // Forward FWHT-128: Q stays rotated in qkvg for zero-upcode attention invariance!
  tq_fwht128_simd32(v, lane, false, salt);
  if (is_q) {
    vec[d4 + 0] = v.x; vec[d4 + 1] = v.y; vec[d4 + 2] = v.z; vec[d4 + 3] = v.w;
    return;
  }

  device const float* vsrc = row + ulong(2 * qdim + kvdim) + ulong(kh) * 128ul;
  float4 vv = float4(vsrc[d4 + 0], vsrc[d4 + 1], vsrc[d4 + 2], vsrc[d4 + 3]);
  tq_fwht128_simd32(vv, lane, false, salt);

  device uchar* kc = (a.slot_k_ptrs != nullptr)
                         ? (device uchar*)a.slot_k_ptrs[m]
                         : a.k_cache_single;
  device uchar* vc = (a.slot_v_ptrs != nullptr)
                         ? (device uchar*)a.slot_v_ptrs[m]
                         : a.v_cache_single;
  const int k_rb = kIsKTq8 ? muse_tq8_row_bytes(a.n_kv) : a.tq4_row_bytes;
  device uchar* krow = muse_kv_row_rw_bytes(kc, pos, k_rb, a.swa_ring_cap, a.full_page_toks);
  device uchar* vrow = muse_kv_row_rw_bytes(vc, pos, a.tq4_row_bytes, a.swa_ring_cap, a.full_page_toks);
  if (kIsKTq8) {
    uint k_pk4 = 0u;
    ushort k_sc = 0u;
    muse_quant_tq8_simd32(v, k_pk4, k_sc);
    ((device uint*)(krow + ulong(kh) * 128ul))[lane] = k_pk4;
    if (lane == 0u) {
      *((device ushort*)(krow + ulong(a.n_kv) * 128ul + ulong(kh) * 2ul)) = k_sc;
    }
  } else {
    ushort k_pk = 0u, k_sc = 0u;
    muse_quant_tq4_simd32(v, true, k_pk, k_sc);
    ((device ushort*)(krow + ulong(kh) * 64ul))[lane] = k_pk;
    if (lane == 0u) {
      *((device ushort*)(krow + ulong(a.n_kv) * 64ul + ulong(kh) * 2ul)) = k_sc;
    }
  }
  ushort v_pk = 0u, v_sc = 0u;
  muse_quant_tq4_simd32(vv, false, v_pk, v_sc);
  ((device ushort*)(vrow + ulong(kh) * 64ul))[lane] = v_pk;
  if (lane == 0u) {
    *((device ushort*)(vrow + ulong(a.n_kv) * 64ul + ulong(kh) * 2ul)) = v_sc;
  }
}

kernel void k_muse_qk_norm_rope_kv_write_tq4(
    constant MuseQkNormRopeKvTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  muse_qk_norm_rope_kv_write_tq_core<false>(a, tgid, lane);
}

kernel void k_muse_qk_norm_rope_kv_write_tq8k(
    constant MuseQkNormRopeKvTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  muse_qk_norm_rope_kv_write_tq_core<true>(a, tgid, lane);
}

// ---------------------------------------------------------------------------
// 7. 16:1 GQA Tiled FlashAttention (head_dim == 128, G <= 16) + Fused * sigmoid(gate).
// 4 simdgroups share 16-token sK/sV tiles (8 KiB TG mem); each simdgroup owns up to
// 4 Q-heads across 32 lanes (4 head_dim elems/lane), FP32 online softmax + Q*K^T.
// Grid: (n_kv, M, 1), Block: 128.
// ---------------------------------------------------------------------------

struct MuseGqaAttnArgs {
  device const float*  qkvg;
  device const ushort* k_cache_single;
  device const ushort* v_cache_single;
  device const ulong*  slot_k_ptrs;
  device const ulong*  slot_v_ptrs;
  device const int*    slot_pos;
  device float*        out_f32;
  device ushort*       out_f16;
  device ushort*       out_bf16;
  int                  pos0;
  int                  M;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  swa_window;
  int                  swa_ring_cap;
  int                  full_page_toks;
};

kernel void k_muse_gqa16_wmma_attn_gate(
    constant MuseGqaAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int kvh = int(tgid.x);
  const int m = int(tgid.y);
  if (kvh >= a.n_kv || m >= a.M) return;

  const int G = a.n_heads / a.n_kv;
  const int q_base = kvh * G;
  const int qdim = a.n_heads * a.head_dim;
  const int kvdim = a.n_kv * a.head_dim;
  const int stride = 2 * qdim + 2 * kvdim;
  device const float* row = a.qkvg + ulong(m) * ulong(stride);
  device const float* q_ptr = row + ulong(q_base) * ulong(a.head_dim);
  device const float* g_ptr = row + ulong(qdim) + ulong(q_base) * ulong(a.head_dim);

  const int pos = (a.slot_pos != nullptr) ? a.slot_pos[m] : (a.pos0 + m);
  const int t_end = pos + 1;
  const int t_start = (a.swa_window > 0 && t_end > a.swa_window) ? (t_end - a.swa_window) : 0;
  const int seq_len = t_end - t_start;
  device const ushort* kc = (a.slot_k_ptrs != nullptr)
                                ? (device const ushort*)a.slot_k_ptrs[m]
                                : a.k_cache_single;
  device const ushort* vc = (a.slot_v_ptrs != nullptr)
                                ? (device const ushort*)a.slot_v_ptrs[m]
                                : a.v_cache_single;

  threadgroup half sK[16][128];
  threadgroup half sV[16][128];

  const float scale = rsqrt(float(a.head_dim));
  const int d4 = int(lane) << 2;
  const int gh0 = int(sg) * 4;

  float4 qv[4];
  float4 ov[4];
  float run_max[4];
  float run_sum[4];
  for (int h = 0; h < 4; ++h) {
    const int gh = gh0 + h;
    if (gh < G) {
      device const float* qp = q_ptr + ulong(gh) * 128ul + ulong(d4);
      qv[h] = float4(qp[0], qp[1], qp[2], qp[3]) * scale;
    } else {
      qv[h] = float4(0.0f);
    }
    ov[h] = float4(0.0f);
    run_max[h] = -1e30f;
    run_sum[h] = 0.0f;
  }

  for (int tb = 0; tb < seq_len; tb += 16) {
    const int t_cnt = min(16, seq_len - tb);
    // 128 threads load 16 * 128 = 2048 K and V half elements (4 elems/iter x 4 iters).
    for (int idx = int(tid); idx < t_cnt * 32; idx += 128) {
      const int ti = idx >> 5;
      const int col4 = (idx & 31) << 2;
      const int t_abs = t_start + tb + ti;
      device const ushort* kr =
          muse_kv_row_ro(kc, t_abs, kvdim, a.swa_ring_cap, a.full_page_toks) + ulong(kvh) * 128ul + ulong(col4);
      device const ushort* vr =
          muse_kv_row_ro(vc, t_abs, kvdim, a.swa_ring_cap, a.full_page_toks) + ulong(kvh) * 128ul + ulong(col4);
      for (int j = 0; j < 4; ++j) {
        sK[ti][col4 + j] = as_type<half>(kr[j]);
        sV[ti][col4 + j] = as_type<half>(vr[j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ti = 0; ti < t_cnt; ++ti) {
      const float4 kv = float4(float(sK[ti][d4 + 0]), float(sK[ti][d4 + 1]),
                               float(sK[ti][d4 + 2]), float(sK[ti][d4 + 3]));
      const float4 vv = float4(float(sV[ti][d4 + 0]), float(sV[ti][d4 + 1]),
                               float(sV[ti][d4 + 2]), float(sV[ti][d4 + 3]));
      for (int h = 0; h < 4; ++h) {
        if (gh0 + h < G) {
          const float score = simd_sum(dot(qv[h], kv));
          const float new_max = max(run_max[h], score);
          const float alpha = exp2((run_max[h] - new_max) * kMuseAttnLog2E);
          const float p = exp2((score - new_max) * kMuseAttnLog2E);
          run_sum[h] = run_sum[h] * alpha + p;
          run_max[h] = new_max;
          ov[h] = ov[h] * alpha + p * vv;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device float* om = a.out_f32 + ulong(m) * ulong(qdim) + ulong(q_base) * 128ul;
  device ushort* of = (a.out_f16 != nullptr)
                          ? (a.out_f16 + ulong(m) * ulong(qdim) + ulong(q_base) * 128ul)
                          : nullptr;
  device ushort* ob = (a.out_bf16 != nullptr)
                          ? (a.out_bf16 + ulong(m) * ulong(qdim) + ulong(q_base) * 128ul)
                          : nullptr;
  for (int h = 0; h < 4; ++h) {
    const int gh = gh0 + h;
    if (gh < G) {
      const float inv_l = (run_sum[h] > 0.0f) ? (1.0f / run_sum[h]) : 0.0f;
      const ulong base_i = ulong(gh) * 128ul + ulong(d4);
      const float4 res = ov[h] * inv_l;
      const float r0 = res.x * muse_sigmoid(g_ptr[base_i + 0]);
      const float r1 = res.y * muse_sigmoid(g_ptr[base_i + 1]);
      const float r2 = res.z * muse_sigmoid(g_ptr[base_i + 2]);
      const float r3 = res.w * muse_sigmoid(g_ptr[base_i + 3]);
      om[base_i + 0] = r0; om[base_i + 1] = r1; om[base_i + 2] = r2; om[base_i + 3] = r3;
      if (of != nullptr) {
        of[base_i + 0] = f32_to_f16(r0); of[base_i + 1] = f32_to_f16(r1);
        of[base_i + 2] = f32_to_f16(r2); of[base_i + 3] = f32_to_f16(r3);
      }
      if (ob != nullptr) {
        ob[base_i + 0] = f32_to_bf16(r0); ob[base_i + 1] = f32_to_bf16(r1);
        ob[base_i + 2] = f32_to_bf16(r2); ob[base_i + 3] = f32_to_bf16(r3);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 7b. FlashDecoding Split-K Phase 1 (Metal): partitions seq_len across tgid.z
// so single-request and small-batch decode saturates all GPU cores at 2K..1M context.
// Grid: (n_kv, M, n_splits), Block: 128.
// ---------------------------------------------------------------------------

struct MuseGqaFlashSplitArgs {
  device const float*   qkvg;
  device const ushort*  k_cache_single;
  device const ushort*  v_cache_single;
  device const ulong*   slot_k_ptrs;
  device const ulong*   slot_v_ptrs;
  device const int*     slot_pos;
  device float*         o_part;
  device float*         m_part;
  device float*         l_part;
  int                   pos0;
  int                   M;
  int                   n_heads;
  int                   n_kv;
  int                   head_dim;
  int                   swa_window;
  int                   swa_ring_cap;
  int                   n_splits;
  int                   full_page_toks;
};

kernel void k_muse_gqa16_flash_split(
    constant MuseGqaFlashSplitArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int kvh = int(tgid.x);
  const int m = int(tgid.y);
  const int split_id = int(tgid.z);
  if (kvh >= a.n_kv || m >= a.M || split_id >= a.n_splits) return;

  const int G = a.n_heads / a.n_kv;
  const int q_base = kvh * G;

  const int pos = (a.slot_pos != nullptr) ? a.slot_pos[m] : (a.pos0 + m);
  const int t_end = pos + 1;
  const int t_start = (a.swa_window > 0 && t_end > a.swa_window) ? (t_end - a.swa_window) : 0;
  const int seq_len = t_end - t_start;
  const int chunk = (seq_len + a.n_splits - 1) / a.n_splits;
  const int s_lo = split_id * chunk;
  const int s_hi = min(seq_len, s_lo + chunk);
  const int range_len = s_hi - s_lo;

  if (range_len <= 0) {
    if (int(tid) < G) {
      const ulong ml_idx = (ulong(m) * ulong(a.n_heads) + ulong(q_base + int(tid))) * ulong(a.n_splits) + ulong(split_id);
      a.m_part[ml_idx] = -1e30f;
      a.l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const int qdim = a.n_heads * a.head_dim;
  const int kvdim = a.n_kv * a.head_dim;
  const int stride = 2 * qdim + 2 * kvdim;
  device const float* q_ptr = a.qkvg + ulong(m) * ulong(stride) + ulong(q_base) * ulong(a.head_dim);
  device const ushort* kc = (a.slot_k_ptrs != nullptr)
                                ? (device const ushort*)a.slot_k_ptrs[m]
                                : a.k_cache_single;
  device const ushort* vc = (a.slot_v_ptrs != nullptr)
                                ? (device const ushort*)a.slot_v_ptrs[m]
                                : a.v_cache_single;

  threadgroup half sK[16][128];
  threadgroup half sV[16][128];

  const float scale = rsqrt(float(a.head_dim));
  const int d4 = int(lane) << 2;
  const int gh0 = int(sg) * 4;

  float4 qv[4];
  float4 ov[4];
  float run_max[4];
  float run_sum[4];
  for (int h = 0; h < 4; ++h) {
    const int gh = gh0 + h;
    if (gh < G) {
      device const float* qp = q_ptr + ulong(gh) * 128ul + ulong(d4);
      qv[h] = float4(qp[0], qp[1], qp[2], qp[3]) * scale;
    } else {
      qv[h] = float4(0.0f);
    }
    ov[h] = float4(0.0f);
    run_max[h] = -1e30f;
    run_sum[h] = 0.0f;
  }

  const int t_base = t_start + s_lo;
  for (int tb = 0; tb < range_len; tb += 16) {
    const int t_cnt = min(16, range_len - tb);
    for (int idx = int(tid); idx < t_cnt * 32; idx += 128) {
      const int ti = idx >> 5;
      const int col4 = (idx & 31) << 2;
      const int t_abs = t_base + tb + ti;
      device const ushort* kr =
          muse_kv_row_ro(kc, t_abs, kvdim, a.swa_ring_cap, a.full_page_toks) + ulong(kvh) * 128ul + ulong(col4);
      device const ushort* vr =
          muse_kv_row_ro(vc, t_abs, kvdim, a.swa_ring_cap, a.full_page_toks) + ulong(kvh) * 128ul + ulong(col4);
      for (int j = 0; j < 4; ++j) {
        sK[ti][col4 + j] = as_type<half>(kr[j]);
        sV[ti][col4 + j] = as_type<half>(vr[j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ti = 0; ti < t_cnt; ++ti) {
      const float4 kv = float4(float(sK[ti][d4 + 0]), float(sK[ti][d4 + 1]),
                               float(sK[ti][d4 + 2]), float(sK[ti][d4 + 3]));
      const float4 vv = float4(float(sV[ti][d4 + 0]), float(sV[ti][d4 + 1]),
                               float(sV[ti][d4 + 2]), float(sV[ti][d4 + 3]));
      for (int h = 0; h < 4; ++h) {
        if (gh0 + h < G) {
          const float score = simd_sum(dot(qv[h], kv));
          const float new_max = max(run_max[h], score);
          const float alpha = exp2((run_max[h] - new_max) * kMuseAttnLog2E);
          const float p = exp2((score - new_max) * kMuseAttnLog2E);
          run_sum[h] = run_sum[h] * alpha + p;
          run_max[h] = new_max;
          ov[h] = ov[h] * alpha + p * vv;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int h = 0; h < 4; ++h) {
    const int gh = gh0 + h;
    if (gh < G) {
      const ulong ml_idx = (ulong(m) * ulong(a.n_heads) + ulong(q_base + gh)) * ulong(a.n_splits) + ulong(split_id);
      const ulong o_base = ml_idx * 128ul + ulong(d4);
      a.o_part[o_base + 0] = ov[h].x;
      a.o_part[o_base + 1] = ov[h].y;
      a.o_part[o_base + 2] = ov[h].z;
      a.o_part[o_base + 3] = ov[h].w;
      if (lane == 0u) {
        a.m_part[ml_idx] = run_max[h];
        a.l_part[ml_idx] = run_sum[h];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 7c. FlashDecoding Split-K Phase 2 (Metal): Exact LSE reduction + * sigmoid(gate).
// Grid: (n_heads, M, 1), Block: 128.
// ---------------------------------------------------------------------------

struct MuseGqaFlashReduceArgs {
  device const float*  qkvg;
  device const float*  o_part;
  device const float*  m_part;
  device const float*  l_part;
  device float*        out_f32;
  device ushort*       out_f16;
  device ushort*       out_bf16;
  int                  M;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  n_splits;
  int                  is_tq4;
  int                  salt_layer;
};

kernel void k_muse_gqa16_flash_reduce_gate(
    constant MuseGqaFlashReduceArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int qh = int(tgid.x);
  const int m = int(tgid.y);
  const int d = int(tid);
  if (qh >= a.n_heads || m >= a.M || d >= a.head_dim) return;

  threadgroup float s_m[64];
  threadgroup float s_l[64];
  threadgroup float s_w[64];
  threadgroup float s_o[128];
  threadgroup float s_inv_l;

  const ulong ml_base = (ulong(m) * ulong(a.n_heads) + ulong(qh)) * ulong(a.n_splits);
  if (d < a.n_splits) {
    s_m[d] = a.m_part[ml_base + ulong(d)];
    s_l[d] = a.l_part[ml_base + ulong(d)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (d == 0) {
    float m_tot = -1e30f;
    for (int s = 0; s < a.n_splits; ++s) {
      if (s_l[s] > 0.0f) m_tot = max(m_tot, s_m[s]);
    }
    float l_tot = 0.0f;
    for (int s = 0; s < a.n_splits; ++s) {
      if (s_l[s] > 0.0f) {
        const float w = exp(s_m[s] - m_tot);
        s_w[s] = w;
        l_tot = fma(w, s_l[s], l_tot);
      } else {
        s_w[s] = 0.0f;
      }
    }
    s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float o_acc = 0.0f;
  const ulong o_base = ml_base * ulong(a.head_dim) + ulong(d);
  for (int s = 0; s < a.n_splits; ++s) {
    const float w = s_w[s];
    if (w > 0.0f) {
      o_acc = fma(w, a.o_part[o_base + ulong(s) * ulong(a.head_dim)], o_acc);
    }
  }

  float o_val = o_acc * s_inv_l;
  if (a.is_tq4 != 0 && a.head_dim == 128) {
    s_o[d] = o_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 32) {
      const int d4 = d << 2;
      float4 ov = float4(s_o[d4 + 0], s_o[d4 + 1], s_o[d4 + 2], s_o[d4 + 3]);
      tq_fwht128_simd32(ov, uint(d), true, tq_fwht_kv_salt(a.salt_layer, qh / (a.n_heads / a.n_kv)));
      s_o[d4 + 0] = ov.x; s_o[d4 + 1] = ov.y; s_o[d4 + 2] = ov.z; s_o[d4 + 3] = ov.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o_val = s_o[d];
  }

  const int qdim = a.n_heads * a.head_dim;
  const int kvdim = a.n_kv * a.head_dim;
  const int stride = 2 * qdim + 2 * kvdim;
  const float g = a.qkvg[ulong(m) * ulong(stride) + ulong(qdim) + ulong(qh) * ulong(a.head_dim) + ulong(d)];
  const float v = o_val * muse_sigmoid(g);
  const ulong out_idx = ulong(m) * ulong(qdim) + ulong(qh) * ulong(a.head_dim) + ulong(d);
  a.out_f32[out_idx] = v;
  if (a.out_f16 != nullptr) a.out_f16[out_idx] = f32_to_f16(v);
  if (a.out_bf16 != nullptr) a.out_bf16[out_idx] = f32_to_bf16(v);
}

// ---------------------------------------------------------------------------
// 7d. House TurboQuant TQ4 Single-Pass 16:1 GQA FlashAttention + In-Register
//     Inverse FWHT-128 + Fused * sigmoid(gate). (3.56x less KV DRAM BW!)
// Grid: (n_kv, M, 1), Block: 128.
// ---------------------------------------------------------------------------

struct MuseGqaAttnTq4Args {
  device const float*  qkvg;
  device const uchar*  k_cache_single;
  device const uchar*  v_cache_single;
  device const ulong*  slot_k_ptrs;
  device const ulong*  slot_v_ptrs;
  device const int*    slot_pos;
  device float*        out_f32;
  device ushort*       out_f16;
  device ushort*       out_bf16;
  int                  pos0;
  int                  M;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  swa_window;
  int                  swa_ring_cap;
  int                  tq4_row_bytes;
  int                  full_page_toks;
  int                  salt_layer;
};

template <bool kIsKTq8>
inline void muse_gqa16_wmma_attn_gate_tq_core(
    constant MuseGqaAttnTq4Args& a,
    threadgroup half (&sK)[16][128],
    threadgroup half (&sV)[16][128],
    uint3 tgid,
    uint  tid,
    uint  lane,
    uint  sg) {
  const int kvh = int(tgid.x);
  const int m = int(tgid.y);
  if (kvh >= a.n_kv || m >= a.M || a.head_dim != 128) return;

  const int G = a.n_heads / a.n_kv;
  const int q_base = kvh * G;
  const int qdim = a.n_heads * 128;
  const int kvdim = a.n_kv * 128;
  const int stride = 2 * qdim + 2 * kvdim;
  device const float* row = a.qkvg + ulong(m) * ulong(stride);
  device const float* q_ptr = row + ulong(q_base) * 128ul;
  device const float* g_ptr = row + ulong(qdim) + ulong(q_base) * 128ul;

  const int pos = (a.slot_pos != nullptr) ? a.slot_pos[m] : (a.pos0 + m);
  const int t_end = pos + 1;
  const int t_start = (a.swa_window > 0 && t_end > a.swa_window) ? (t_end - a.swa_window) : 0;
  const int seq_len = t_end - t_start;
  device const uchar* kc = (a.slot_k_ptrs != nullptr)
                               ? (device const uchar*)a.slot_k_ptrs[m]
                               : a.k_cache_single;
  device const uchar* vc = (a.slot_v_ptrs != nullptr)
                               ? (device const uchar*)a.slot_v_ptrs[m]
                               : a.v_cache_single;

  const float scale = rsqrt(128.0f);
  const int d4 = int(lane) << 2;
  const int gh0 = int(sg) * 4;
  const ulong sc_off = ulong(a.n_kv) * 64ul + ulong(kvh) * 2ul;
  const int k_rb = kIsKTq8 ? muse_tq8_row_bytes(a.n_kv) : a.tq4_row_bytes;
  const ulong k_sc_off = ulong(a.n_kv) * 128ul + ulong(kvh) * 2ul;
  const uint salt = tq_fwht_kv_salt(a.salt_layer, kvh);

  float4 qv[4];
  float4 ov[4];
  float run_max[4];
  float run_sum[4];
  for (int h = 0; h < 4; ++h) {
    const int gh = gh0 + h;
    if (gh < G) {
      device const float* qp = q_ptr + ulong(gh) * 128ul + ulong(d4);
      qv[h] = float4(qp[0], qp[1], qp[2], qp[3]) * scale;
    } else {
      qv[h] = float4(0.0f);
    }
    ov[h] = float4(0.0f);
    run_max[h] = -1e30f;
    run_sum[h] = 0.0f;
  }

  for (int tb = 0; tb < seq_len; tb += 16) {
    const int t_cnt = min(16, seq_len - tb);
    for (int idx = int(tid); idx < t_cnt * 16; idx += 128) {
      const int ti = idx >> 4;
      const int w8 = idx & 15;
      const int d8 = w8 << 3;
      const int t_abs = t_start + tb + ti;
      device const uchar* kr = muse_kv_row_ro_bytes(kc, t_abs, k_rb, a.swa_ring_cap, a.full_page_toks);
      device const uchar* vr = muse_kv_row_ro_bytes(vc, t_abs, a.tq4_row_bytes, a.swa_ring_cap, a.full_page_toks);
      if (kIsKTq8) {
        const uint2 kpk = *reinterpret_cast<device const uint2*>(kr + ulong(kvh) * 128ul + ulong(w8) * 8ul);
        const half ksc = as_type<half>(*reinterpret_cast<device const ushort*>(kr + k_sc_off));
        const half4 kh0 = tq_tq8_unpack_h4(kpk.x, ksc);
        const half4 kh1 = tq_tq8_unpack_h4(kpk.y, ksc);
        *reinterpret_cast<threadgroup half4*>(&sK[ti][d8 + 0]) = kh0;
        *reinterpret_cast<threadgroup half4*>(&sK[ti][d8 + 4]) = kh1;
      } else {
        const uint kpk = *((device const uint*)(kr + ulong(kvh) * 64ul + ulong(w8) * 4ul));
        const float ksc = f16_to_f32(*((device const ushort*)(kr + sc_off)));
        for (int j = 0; j < 8; ++j) {
          sK[ti][d8 + j] = half(tq_tq4_centroid((kpk >> uint(j * 4)) & 15u) * ksc);
        }
      }
      const uint vpk = *((device const uint*)(vr + ulong(kvh) * 64ul + ulong(w8) * 4ul));
      const float vsc = f16_to_f32(*((device const ushort*)(vr + sc_off)));
      for (int j = 0; j < 8; ++j) {
        sV[ti][d8 + j] = half(tq_tq4_centroid((vpk >> uint(j * 4)) & 15u) * vsc);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ti = 0; ti < t_cnt; ++ti) {
      const float4 kv = float4(float(sK[ti][d4 + 0]), float(sK[ti][d4 + 1]),
                               float(sK[ti][d4 + 2]), float(sK[ti][d4 + 3]));
      const float4 vv = float4(float(sV[ti][d4 + 0]), float(sV[ti][d4 + 1]),
                               float(sV[ti][d4 + 2]), float(sV[ti][d4 + 3]));
      for (int h = 0; h < 4; ++h) {
        if (gh0 + h < G) {
          const float score = simd_sum(dot(qv[h], kv));
          const float new_max = max(run_max[h], score);
          const float alpha = exp2((run_max[h] - new_max) * kMuseAttnLog2E);
          const float p = exp2((score - new_max) * kMuseAttnLog2E);
          run_sum[h] = run_sum[h] * alpha + p;
          run_max[h] = new_max;
          ov[h] = ov[h] * alpha + p * vv;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device float* om = a.out_f32 + ulong(m) * ulong(qdim) + ulong(q_base) * 128ul;
  device ushort* of = (a.out_f16 != nullptr)
                          ? (a.out_f16 + ulong(m) * ulong(qdim) + ulong(q_base) * 128ul)
                          : nullptr;
  device ushort* ob = (a.out_bf16 != nullptr)
                          ? (a.out_bf16 + ulong(m) * ulong(qdim) + ulong(q_base) * 128ul)
                          : nullptr;
  for (int h = 0; h < 4; ++h) {
    const int gh = gh0 + h;
    if (gh < G) {
      const float inv_l = (run_sum[h] > 0.0f) ? (1.0f / run_sum[h]) : 0.0f;
      float4 res = ov[h] * inv_l;
      // In-register inverse FWHT-128 (0 TG memory!) before * sigmoid(gate)!
      tq_fwht128_simd32(res, lane, true, salt);
      const ulong base_i = ulong(gh) * 128ul + ulong(d4);
      const float r0 = res.x * muse_sigmoid(g_ptr[base_i + 0]);
      const float r1 = res.y * muse_sigmoid(g_ptr[base_i + 1]);
      const float r2 = res.z * muse_sigmoid(g_ptr[base_i + 2]);
      const float r3 = res.w * muse_sigmoid(g_ptr[base_i + 3]);
      om[base_i + 0] = r0; om[base_i + 1] = r1; om[base_i + 2] = r2; om[base_i + 3] = r3;
      if (of != nullptr) {
        of[base_i + 0] = f32_to_f16(r0); of[base_i + 1] = f32_to_f16(r1);
        of[base_i + 2] = f32_to_f16(r2); of[base_i + 3] = f32_to_f16(r3);
      }
      if (ob != nullptr) {
        ob[base_i + 0] = f32_to_bf16(r0); ob[base_i + 1] = f32_to_bf16(r1);
        ob[base_i + 2] = f32_to_bf16(r2); ob[base_i + 3] = f32_to_bf16(r3);
      }
    }
  }
}

kernel void k_muse_gqa16_wmma_attn_gate_tq4(
    constant MuseGqaAttnTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half sK[16][128];
  threadgroup half sV[16][128];
  muse_gqa16_wmma_attn_gate_tq_core<false>(a, sK, sV, tgid, tid, lane, sg);
}

kernel void k_muse_gqa16_wmma_attn_gate_tq8k(
    constant MuseGqaAttnTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half sK[16][128];
  threadgroup half sV[16][128];
  muse_gqa16_wmma_attn_gate_tq_core<true>(a, sK, sV, tgid, tid, lane, sg);
}

// ---------------------------------------------------------------------------
// 7e. House TurboQuant TQ4 FlashDecoding Split-K Phase 1 (Metal).
// Grid: (n_kv, M, n_splits), Block: 128.
// ---------------------------------------------------------------------------

struct MuseGqaFlashSplitTq4Args {
  device const float*  qkvg;
  device const uchar*  k_cache_single;
  device const uchar*  v_cache_single;
  device const ulong*  slot_k_ptrs;
  device const ulong*  slot_v_ptrs;
  device const int*    slot_pos;
  device float*        o_part;
  device float*        m_part;
  device float*        l_part;
  int                  pos0;
  int                  M;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  swa_window;
  int                  swa_ring_cap;
  int                  tq4_row_bytes;
  int                  n_splits;
  int                  full_page_toks;
};

template <bool kIsKTq8>
inline void muse_gqa16_flash_split_tq_core(
    constant MuseGqaFlashSplitTq4Args& a,
    threadgroup half (&sK)[16][128],
    threadgroup half (&sV)[16][128],
    uint3 tgid,
    uint  tid,
    uint  lane,
    uint  sg) {
  const int kvh = int(tgid.x);
  const int m = int(tgid.y);
  const int split_id = int(tgid.z);
  if (kvh >= a.n_kv || m >= a.M || split_id >= a.n_splits || a.head_dim != 128) return;

  const int G = a.n_heads / a.n_kv;
  const int q_base = kvh * G;

  const int pos = (a.slot_pos != nullptr) ? a.slot_pos[m] : (a.pos0 + m);
  const int t_end = pos + 1;
  const int t_start = (a.swa_window > 0 && t_end > a.swa_window) ? (t_end - a.swa_window) : 0;
  const int seq_len = t_end - t_start;
  const int chunk = (seq_len + a.n_splits - 1) / a.n_splits;
  const int s_lo = split_id * chunk;
  const int s_hi = min(seq_len, s_lo + chunk);
  const int range_len = s_hi - s_lo;

  if (range_len <= 0) {
    if (int(tid) < G) {
      const ulong ml_idx = (ulong(m) * ulong(a.n_heads) + ulong(q_base + int(tid))) * ulong(a.n_splits) + ulong(split_id);
      a.m_part[ml_idx] = -1e30f;
      a.l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const int qdim = a.n_heads * 128;
  const int kvdim = a.n_kv * 128;
  const int stride = 2 * qdim + 2 * kvdim;
  device const float* q_ptr = a.qkvg + ulong(m) * ulong(stride) + ulong(q_base) * 128ul;
  device const uchar* kc = (a.slot_k_ptrs != nullptr)
                               ? (device const uchar*)a.slot_k_ptrs[m]
                               : a.k_cache_single;
  device const uchar* vc = (a.slot_v_ptrs != nullptr)
                               ? (device const uchar*)a.slot_v_ptrs[m]
                               : a.v_cache_single;

  const float scale = rsqrt(128.0f);
  const int d4 = int(lane) << 2;
  const int gh0 = int(sg) * 4;
  const ulong sc_off = ulong(a.n_kv) * 64ul + ulong(kvh) * 2ul;
  const int k_rb = kIsKTq8 ? muse_tq8_row_bytes(a.n_kv) : a.tq4_row_bytes;
  const ulong k_sc_off = ulong(a.n_kv) * 128ul + ulong(kvh) * 2ul;

  float4 qv[4];
  float4 ov[4];
  float run_max[4];
  float run_sum[4];
  for (int h = 0; h < 4; ++h) {
    const int gh = gh0 + h;
    if (gh < G) {
      device const float* qp = q_ptr + ulong(gh) * 128ul + ulong(d4);
      qv[h] = float4(qp[0], qp[1], qp[2], qp[3]) * scale;
    } else {
      qv[h] = float4(0.0f);
    }
    ov[h] = float4(0.0f);
    run_max[h] = -1e30f;
    run_sum[h] = 0.0f;
  }

  const int t_base = t_start + s_lo;
  for (int tb = 0; tb < range_len; tb += 16) {
    const int t_cnt = min(16, range_len - tb);
    for (int idx = int(tid); idx < t_cnt * 16; idx += 128) {
      const int ti = idx >> 4;
      const int w8 = idx & 15;
      const int d8 = w8 << 3;
      const int t_abs = t_base + tb + ti;
      device const uchar* kr = muse_kv_row_ro_bytes(kc, t_abs, k_rb, a.swa_ring_cap, a.full_page_toks);
      device const uchar* vr = muse_kv_row_ro_bytes(vc, t_abs, a.tq4_row_bytes, a.swa_ring_cap, a.full_page_toks);
      if (kIsKTq8) {
        const uint2 kpk = *reinterpret_cast<device const uint2*>(kr + ulong(kvh) * 128ul + ulong(w8) * 8ul);
        const half ksc = as_type<half>(*reinterpret_cast<device const ushort*>(kr + k_sc_off));
        *reinterpret_cast<threadgroup half4*>(&sK[ti][d8 + 0]) = tq_tq8_unpack_h4(kpk.x, ksc);
        *reinterpret_cast<threadgroup half4*>(&sK[ti][d8 + 4]) = tq_tq8_unpack_h4(kpk.y, ksc);
      } else {
        const uint kpk = *((device const uint*)(kr + ulong(kvh) * 64ul + ulong(w8) * 4ul));
        const float ksc = f16_to_f32(*((device const ushort*)(kr + sc_off)));
        for (int j = 0; j < 8; ++j) {
          sK[ti][d8 + j] = half(tq_tq4_centroid((kpk >> uint(j * 4)) & 15u) * ksc);
        }
      }
      const uint vpk = *((device const uint*)(vr + ulong(kvh) * 64ul + ulong(w8) * 4ul));
      const float vsc = f16_to_f32(*((device const ushort*)(vr + sc_off)));
      for (int j = 0; j < 8; ++j) {
        sV[ti][d8 + j] = half(tq_tq4_centroid((vpk >> uint(j * 4)) & 15u) * vsc);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ti = 0; ti < t_cnt; ++ti) {
      const float4 kv = float4(float(sK[ti][d4 + 0]), float(sK[ti][d4 + 1]),
                               float(sK[ti][d4 + 2]), float(sK[ti][d4 + 3]));
      const float4 vv = float4(float(sV[ti][d4 + 0]), float(sV[ti][d4 + 1]),
                               float(sV[ti][d4 + 2]), float(sV[ti][d4 + 3]));
      for (int h = 0; h < 4; ++h) {
        if (gh0 + h < G) {
          const float score = simd_sum(dot(qv[h], kv));
          const float new_max = max(run_max[h], score);
          const float alpha = exp2((run_max[h] - new_max) * kMuseAttnLog2E);
          const float p = exp2((score - new_max) * kMuseAttnLog2E);
          run_sum[h] = run_sum[h] * alpha + p;
          run_max[h] = new_max;
          ov[h] = ov[h] * alpha + p * vv;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int h = 0; h < 4; ++h) {
    const int gh = gh0 + h;
    if (gh < G) {
      const ulong ml_idx = (ulong(m) * ulong(a.n_heads) + ulong(q_base + gh)) * ulong(a.n_splits) + ulong(split_id);
      const ulong o_base = ml_idx * 128ul + ulong(d4);
      a.o_part[o_base + 0] = ov[h].x;
      a.o_part[o_base + 1] = ov[h].y;
      a.o_part[o_base + 2] = ov[h].z;
      a.o_part[o_base + 3] = ov[h].w;
      if (lane == 0u) {
        a.m_part[ml_idx] = run_max[h];
        a.l_part[ml_idx] = run_sum[h];
      }
    }
  }
}

kernel void k_muse_gqa16_flash_split_tq4(
    constant MuseGqaFlashSplitTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half sK[16][128];
  threadgroup half sV[16][128];
  muse_gqa16_flash_split_tq_core<false>(a, sK, sV, tgid, tid, lane, sg);
}

kernel void k_muse_gqa16_flash_split_tq8k(
    constant MuseGqaFlashSplitTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half sK[16][128];
  threadgroup half sV[16][128];
  muse_gqa16_flash_split_tq_core<true>(a, sK, sV, tgid, tid, lane, sg);
}

// ---------------------------------------------------------------------------
// 7f. FlashAttention-2 Q-Block Prefill (k_muse_gqa16_prefill_fa2 & _tq4).
// Tiles Q_block=16 x BH=2 heads (32 Q-rows/TG, 8 head-pairs per kvh) using
// simdgroup_half8x8 -> float8x8 AMX against 32-token K/V tiles (<= 21 KiB TG SRAM).
// Supports causal mask, SWA window, online FP32 softmax, * sigmoid(attn_gate),
// SWA ring (t % swa_ring_cap), and elastic paged Full-KV (ptbl[t / full_page_toks]).
// Grid: (n_kv * ((n_heads / n_kv + 1) / 2), (M + 15) / 16, 1), Block: 256.
// ---------------------------------------------------------------------------

constant float kMuseAttnNegInf = -1e30f;

struct MusePrefillFa2Smem {
  half  sQ[32][132];
  uint  sKV_O[2112];
  uint  sSP[1024];
  float s_exp_old[32];
  uint  s_sg_rescale[8];
};

inline half4 muse_tq4_unpack_h4(ushort pk, half sc) {
  const float fsc = float(sc);
  return half4(tq_tq4_centroid(pk & 15u) * fsc,
               tq_tq4_centroid((pk >> 4u) & 15u) * fsc,
               tq_tq4_centroid((pk >> 8u) & 15u) * fsc,
               tq_tq4_centroid((pk >> 12u) & 15u) * fsc);
}

template <bool kIsTq4, bool kIsKTq8 = false>
inline void muse_gqa16_prefill_fa2_core(
    device const float*  qkvg,
    device const uchar*  kc_raw,
    device const uchar*  vc_raw,
    device const int*    slot_pos,
    device float*        out_f32,
    device ushort*       out_f16,
    device ushort*       out_bf16,
    int                  pos0,
    int                  M,
    int                  n_heads,
    int                  n_kv,
    int                  head_dim,
    int                  swa_window,
    int                  swa_ring_cap,
    int                  tq4_row_bytes,
    int                  full_page_toks,
    int                  salt_layer,
    threadgroup MusePrefillFa2Smem& smem,
    uint3                tgid,
    uint                 tid,
    uint                 sg,
    uint                 lane) {
  if (n_kv <= 0 || head_dim != 128) return;
  const int G = n_heads / n_kv;
  const int n_h_pairs = (G + 1) >> 1;
  const int kvh = int(tgid.x) / n_h_pairs;
  const int h_pair = int(tgid.x) % n_h_pairs;
  const int wg_q = int(tgid.y) * 16;
  if (kvh >= n_kv || wg_q >= M) return;

  const int gh0 = h_pair * 2;
  const int wg_q_cnt = min(16, M - wg_q);
  const int qdim = n_heads * 128;
  const int kvdim = n_kv * 128;
  const int stride = 2 * qdim + 2 * kvdim;

  threadgroup half*  sKV = reinterpret_cast<threadgroup half*>(smem.sKV_O);
  threadgroup float* sO  = reinterpret_cast<threadgroup float*>(smem.sKV_O);
  threadgroup float* sS  = reinterpret_cast<threadgroup float*>(smem.sSP);
  threadgroup half*  sP  = reinterpret_cast<threadgroup half*>(smem.sSP);

  const int q_band = int(sg >> 2u);   // 0..1 (head 0 vs head 1 of the pair)
  const int d_qtr  = int(sg & 3u);    // 0..3 (32 D-cols each)
  const int sg_q   = q_band * 16;
  const int sg_d   = d_qtr * 32;
  const int sm_r0  = int(sg) * 4;     // 4 Q-rows per SG for softmax
  const int d4     = int(lane << 2u);
  const float scale_l2 = rsqrt(128.0f) * kMuseAttnLog2E;

  int pos_min = pos0 + wg_q;
  int pos_max = pos0 + wg_q + wg_q_cnt - 1;
  if (slot_pos != nullptr) {
    pos_min = slot_pos[wg_q];
    pos_max = pos_min;
    for (int i = 1; i < wg_q_cnt; ++i) {
      const int p = slot_pos[wg_q + i];
      pos_min = min(pos_min, p);
      pos_max = max(pos_max, p);
    }
  }
  const int k_begin = (swa_window > 0 && pos_min + 1 > swa_window) ? (pos_min + 1 - swa_window) : 0;
  const int k_limit = pos_max + 1;

  // Stage 32x128 Q into sQ[32][132] (rows 0..15 = head gh0, rows 16..31 = head gh0 + 1).
#pragma unroll
  for (int sr = 0; sr < 4; ++sr) {
    const int qi = sm_r0 + sr;
    const int h_loc = qi >> 4;
    const int m_loc = qi & 15;
    const int gh = gh0 + h_loc;
    half4 qh = half4(0.0h);
    if (m_loc < wg_q_cnt && gh < G) {
      const int m = wg_q + m_loc;
      const int qh_abs = kvh * G + gh;
      const ulong q_off = ulong(m) * ulong(stride) + ulong(qh_abs) * 128ul + ulong(d4);
      qh = half4(*reinterpret_cast<device const float4*>(qkvg + q_off));
    }
    *reinterpret_cast<threadgroup half4*>(&smem.sQ[qi][d4]) = qh;
  }

  float m_cur[4];
  float l_cur[4];
  int q_pos_row[4];
  int q_kstart_row[4];
  bool row_valid[4];
#pragma unroll
  for (int sr = 0; sr < 4; ++sr) {
    const int qi = sm_r0 + sr;
    const int h_loc = qi >> 4;
    const int m_loc = qi & 15;
    const int gh = gh0 + h_loc;
    row_valid[sr] = (m_loc < wg_q_cnt && gh < G);
    if (row_valid[sr]) {
      const int m = wg_q + m_loc;
      const int qp = (slot_pos != nullptr) ? slot_pos[m] : (pos0 + m);
      q_pos_row[sr] = qp;
      q_kstart_row[sr] = (swa_window > 0 && qp + 1 > swa_window) ? (qp + 1 - swa_window) : 0;
    } else {
      q_pos_row[sr] = -1;
      q_kstart_row[sr] = 0;
    }
    m_cur[sr] = kMuseAttnNegInf;
    l_cur[sr] = 0.0f;
  }

  simdgroup_float8x8 o_acc[2][4];
#pragma unroll
  for (int qm = 0; qm < 2; ++qm) {
#pragma unroll
    for (int db = 0; db < 4; ++db) {
      o_acc[qm][db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }
  bool has_o_accum = false;
  const ulong tq4_sc_off = ulong(n_kv) * 64ul + ulong(kvh) * 2ul;
  const int k_rb = kIsKTq8 ? muse_tq8_row_bytes(n_kv) : tq4_row_bytes;
  const ulong k_sc_off = ulong(n_kv) * 128ul + ulong(kvh) * 2ul;
  const uint salt = tq_fwht_kv_salt(salt_layer, kvh);

  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int kb = k_begin; kb < k_limit; kb += 32) {
    const int kn = min(32, k_limit - kb);

    // 1. Stage 32x128 K into sKV[32][132] (4 rows/SG)
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int ki = int(sg) + step * 8;
      half4 kh = half4(0.0h);
      if (ki < kn) {
        const int kp = kb + ki;
        if (!kIsTq4) {
          device const ushort* kr =
              muse_kv_row_ro((device const ushort*)kc_raw, kp, kvdim, swa_ring_cap, full_page_toks) +
              ulong(kvh) * 128ul + ulong(d4);
          kh = *reinterpret_cast<device const half4*>(kr);
        } else if (kIsKTq8) {
          device const uchar* kr =
              muse_kv_row_ro_bytes(kc_raw, kp, k_rb, swa_ring_cap, full_page_toks);
          const uint kpk = *reinterpret_cast<device const uint*>(kr + ulong(kvh) * 128ul + ulong(d4));
          const half ksc = as_type<half>(*reinterpret_cast<device const ushort*>(kr + k_sc_off));
          kh = tq_tq8_unpack_h4(kpk, ksc);
        } else {
          device const uchar* kr =
              muse_kv_row_ro_bytes(kc_raw, kp, tq4_row_bytes, swa_ring_cap, full_page_toks);
          const ushort kpk = *reinterpret_cast<device const ushort*>(kr + ulong(kvh) * 64ul + ulong(lane * 2u));
          const half ksc = *reinterpret_cast<device const half*>(kr + tq4_sc_off);
          kh = muse_tq4_unpack_h4(kpk, ksc);
        }
      }
      *reinterpret_cast<threadgroup half4*>(sKV + ki * 132 + d4) = kh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. QK^T using simdgroup_half8x8 -> float8x8 (2x K reuse per SG!)
    {
      const int k_col = d_qtr * 8;
      simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (int d = 0; d < 128; d += 8) {
        simdgroup_half8x8 q0, q1, k_mat;
        simdgroup_load(q0, &smem.sQ[sg_q + 0][d], 132);
        simdgroup_load(q1, &smem.sQ[sg_q + 8][d], 132);
        simdgroup_load(k_mat, sKV + k_col * 132 + d, 132, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, q0, k_mat, s0);
        simdgroup_multiply_accumulate(s1, q1, k_mat, s1);
      }
      simdgroup_store(s0, sS + (sg_q + 0) * 32 + k_col, 32);
      simdgroup_store(s1, sS + (sg_q + 8) * 32 + k_col, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Online FP32 Softmax (4 rows/SG) -> sP[32][64] (1 simdgroup_barrier instead of 4!)
    bool sg_rescale = false;
    const int kp_lane = kb + int(lane);
    float raw_s_reg[4];
#pragma unroll
    for (int sr = 0; sr < 4; ++sr) {
      raw_s_reg[sr] = sS[(sm_r0 + sr) * 32 + int(lane)];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int sr = 0; sr < 4; ++sr) {
      const int qi = sm_r0 + sr;
      const bool valid =
          row_valid[sr] && (int(lane) < kn) && (kp_lane >= q_kstart_row[sr]) && (kp_lane <= q_pos_row[sr]);
      const float score = valid ? (raw_s_reg[sr] * scale_l2) : kMuseAttnNegInf;
      if (simd_any(valid)) {
        const float row_max = simd_max(score);
        const float m_new = (l_cur[sr] > 0.0f) ? max(m_cur[sr], row_max) : row_max;
        const float exp_old = (l_cur[sr] > 0.0f) ? exp2(m_cur[sr] - m_new) : 0.0f;
        const float p = valid ? exp2(score - m_new) : 0.0f;
        const float l_tile = simd_sum(p);
        l_cur[sr] = fma(l_cur[sr], exp_old, l_tile);
        m_cur[sr] = m_new;
        if (lane == 0u) smem.s_exp_old[qi] = exp_old;
        if (exp_old != 1.0f) sg_rescale = true;
        sP[qi * 64 + int(lane)] = half(p);
      } else {
        if (lane == 0u) smem.s_exp_old[qi] = 1.0f;
        sP[qi * 64 + int(lane)] = half(0.0h);
      }
    }
    if (lane == 0u) smem.s_sg_rescale[sg] = sg_rescale ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Rescale running O accumulators via SG-private 8x32 slices of sO
    const uint any_rescale_mask =
        smem.s_sg_rescale[0] | smem.s_sg_rescale[1] | smem.s_sg_rescale[2] | smem.s_sg_rescale[3] |
        smem.s_sg_rescale[4] | smem.s_sg_rescale[5] | smem.s_sg_rescale[6] | smem.s_sg_rescale[7];
    if (has_o_accum && any_rescale_mask != 0u) {
      const bool band_rescale = (q_band == 0)
          ? ((smem.s_sg_rescale[0] | smem.s_sg_rescale[1] | smem.s_sg_rescale[2] | smem.s_sg_rescale[3]) != 0u)
          : ((smem.s_sg_rescale[4] | smem.s_sg_rescale[5] | smem.s_sg_rescale[6] | smem.s_sg_rescale[7]) != 0u);
      if (band_rescale) {
        threadgroup float* my_o = sO + int(sg) * 256;
#pragma unroll
        for (int qm = 0; qm < 2; ++qm) {
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            simdgroup_store(o_acc[qm][b], my_o + b * 8, 32);
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
          for (int qr = 0; qr < 8; ++qr) {
            my_o[qr * 32 + int(lane)] *= smem.s_exp_old[sg_q + qm * 8 + qr];
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            simdgroup_load(o_acc[qm][b], my_o + b * 8, 32);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Stage 32x128 V into sKV[32][132]
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int ki = int(sg) + step * 8;
      half4 vh = half4(0.0h);
      if (ki < kn) {
        const int kp = kb + ki;
        if (!kIsTq4) {
          device const ushort* vr =
              muse_kv_row_ro((device const ushort*)vc_raw, kp, kvdim, swa_ring_cap, full_page_toks) +
              ulong(kvh) * 128ul + ulong(d4);
          vh = *reinterpret_cast<device const half4*>(vr);
        } else {
          device const uchar* vr =
              muse_kv_row_ro_bytes(vc_raw, kp, tq4_row_bytes, swa_ring_cap, full_page_toks);
          const ushort vpk = *reinterpret_cast<device const ushort*>(vr + ulong(kvh) * 64ul + ulong(lane * 2u));
          const half vsc = *reinterpret_cast<device const half*>(vr + tq4_sc_off);
          vh = muse_tq4_unpack_h4(vpk, vsc);
        }
      }
      *reinterpret_cast<threadgroup half4*>(sKV + ki * 132 + d4) = vh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. O += P @ V via simdgroup_half8x8 AMX
#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 p0, p1;
      simdgroup_load(p0, sP + (sg_q + 0) * 64 + ks, 64);
      simdgroup_load(p1, sP + (sg_q + 8) * 64 + ks, 64);
#pragma unroll
      for (int db = 0; db < 4; ++db) {
        simdgroup_half8x8 v_mat;
        simdgroup_load(v_mat, sKV + ks * 132 + sg_d + db * 8, 132);
        simdgroup_multiply_accumulate(o_acc[0][db], p0, v_mat, o_acc[0][db]);
        simdgroup_multiply_accumulate(o_acc[1][db], p1, v_mat, o_acc[1][db]);
      }
    }
    has_o_accum = true;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 7. Epilogue in 2 halves (head gh0, then head gh0 + 1) via sO[16][128]
  for (int qh_half = 0; qh_half < 2; ++qh_half) {
    const int gh = gh0 + qh_half;
    if (gh >= G) break;
    if (q_band == qh_half) {
#pragma unroll
      for (int qm = 0; qm < 2; ++qm) {
#pragma unroll
        for (int db = 0; db < 4; ++db) {
          simdgroup_store(o_acc[qm][db], sO + (qm * 8) * 128 + sg_d + db * 8, 128);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (q_band == qh_half) {
      const int qh_abs = kvh * G + gh;
#pragma unroll
      for (int sr = 0; sr < 4; ++sr) {
        const int qi = sm_r0 + sr;
        const int m_loc = qi & 15;
        if (m_loc >= wg_q_cnt) break;
        const int m = wg_q + m_loc;
        const float inv_l = (l_cur[sr] > 0.0f) ? (1.0f / l_cur[sr]) : 0.0f;
        float row_o[4] = {
            sO[m_loc * 128 + int(lane) + 0] * inv_l,
            sO[m_loc * 128 + int(lane) + 32] * inv_l,
            sO[m_loc * 128 + int(lane) + 64] * inv_l,
            sO[m_loc * 128 + int(lane) + 96] * inv_l,
        };
        if (kIsTq4) {
          tq_fwht128_simd32_strided(row_o, lane, true, salt);
        }
        const ulong g_base = ulong(m) * ulong(stride) + ulong(qdim) + ulong(qh_abs) * 128ul;
        const ulong o_base = ulong(m) * ulong(qdim) + ulong(qh_abs) * 128ul;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const ulong d = ulong(int(lane) + i * 32);
          const float v = row_o[i] * muse_sigmoid(qkvg[g_base + d]);
          if (out_f32 != nullptr) out_f32[o_base + d] = v;
          if (out_f16 != nullptr) out_f16[o_base + d] = f32_to_f16(v);
          if (out_bf16 != nullptr) out_bf16[o_base + d] = f32_to_bf16(v);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void k_muse_gqa16_prefill_fa2(
    constant MuseGqaAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup MusePrefillFa2Smem smem;
  muse_gqa16_prefill_fa2_core<false>(
      a.qkvg, (device const uchar*)a.k_cache_single, (device const uchar*)a.v_cache_single,
      a.slot_pos, a.out_f32, a.out_f16, a.out_bf16,
      a.pos0, a.M, a.n_heads, a.n_kv, a.head_dim,
      a.swa_window, a.swa_ring_cap, 0, a.full_page_toks, -1,
      smem, tgid, tid, sg, lane);
}

kernel void k_muse_gqa16_prefill_fa2_tq4(
    constant MuseGqaAttnTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup MusePrefillFa2Smem smem;
  muse_gqa16_prefill_fa2_core<true, false>(
      a.qkvg, a.k_cache_single, a.v_cache_single,
      a.slot_pos, a.out_f32, a.out_f16, a.out_bf16,
      a.pos0, a.M, a.n_heads, a.n_kv, a.head_dim,
      a.swa_window, a.swa_ring_cap, a.tq4_row_bytes, a.full_page_toks, a.salt_layer,
      smem, tgid, tid, sg, lane);
}

kernel void k_muse_gqa16_prefill_fa2_tq8k(
    constant MuseGqaAttnTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup MusePrefillFa2Smem smem;
  muse_gqa16_prefill_fa2_core<true, true>(
      a.qkvg, a.k_cache_single, a.v_cache_single,
      a.slot_pos, a.out_f32, a.out_f16, a.out_bf16,
      a.pos0, a.M, a.n_heads, a.n_kv, a.head_dim,
      a.swa_window, a.swa_ring_cap, a.tq4_row_bytes, a.full_page_toks, a.salt_layer,
      smem, tgid, tid, sg, lane);
}

// ---------------------------------------------------------------------------
// 7g. Metal 4.1 MPP FlashAttention-2 Prefill (Apple10 / M5+, 64x64 tiles, G=16).
// Packs Q into [n_kv, M_pad * G, 128] half (reusing idle delta scratch), then
// runs matmul2d<64,64,128> Q@K^T and matmul2d<64,128,64> P@V with register-only
// 2-xor online softmax across all 16 query heads of a KV head (<= 25.5 KiB TG).
// ---------------------------------------------------------------------------
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 410 && \
    defined(__HAVE_TENSOR_MULTIPLANE__) && defined(__HAVE_METAL_FP4_E2M1_FORMAT_TYPE__)
struct MusePackQF16Args {
  device const float* qkvg;
  device half*        q_f16;
  int                 M;
  int                 M_pad;
  int                 n_heads;
  int                 n_kv;
};

// Grid: (n_kv * (M_pad / 4), 1, 1), Block: 128.
kernel void k_muse_pack_q_f16(
    constant MusePackQF16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  if (a.n_kv <= 0 || a.M <= 0) return;
  const int G = a.n_heads / a.n_kv;
  if (G != 16) return;
  const int q_blocks = a.M_pad >> 2;
  const int kvh = int(tgid.x) / q_blocks;
  const int qblk = int(tgid.x) % q_blocks;
  if (kvh >= a.n_kv) return;
  const int m0 = qblk * 4;
  const int qdim = a.n_heads * 128;
  const int stride = 2 * qdim + 2 * a.n_kv * 128;
  device half* dst_base = a.q_f16 + ulong(kvh) * ulong(a.M_pad * G) * 128ul + ulong(qblk * 64) * 128ul;
  // 64 rows x 32 float4s = 2048 float4s -> 16 float4s/thread across 128 threads.
  for (int idx = int(tid); idx < 2048; idx += 128) {
    const int qr = idx >> 5;
    const int d4 = (idx & 31) << 2;
    const int h = qr >> 2;
    const int ml = qr & 3;
    const int m = m0 + ml;
    half4 qh = half4(0.0h);
    if (m < a.M) {
      const ulong off = ulong(m) * ulong(stride) + ulong(kvh * G + h) * 128ul + ulong(d4);
      qh = half4(*reinterpret_cast<device const float4*>(a.qkvg + off));
    }
    *reinterpret_cast<device half4*>(dst_base + ulong(qr) * 128ul + ulong(d4)) = qh;
  }
}

struct MuseGqaPrefillFa2MppArgs {
  device const float* qkvg;
  device const half*  q_f16;
  device const uchar* k_cache_single;
  device const uchar* v_cache_single;
  device float*       out_f32;
  device ushort*      out_f16;
  device ushort*      out_bf16;
  int                 pos0;
  int                 M;
  int                 M_pad;
  int                 n_heads;
  int                 n_kv;
  int                 head_dim;
  int                 swa_window;
  int                 swa_ring_cap;
  int                 tq4_row_bytes;
  int                 full_page_toks;
  int                 salt_layer;
};

struct MusePrefillFa2MppSmem {
  half  sKV[64 * 128];
  half  sP[64 * 64];
  float s_m_half[2][64];
  float s_l_half[2][64];
  float s_exp[64];
};

// Shared MPP KV-tile staging helper: kSubRow=2 (64 rows, 2 thr/row) or kSubRow=4 (32 rows, 4 thr/row).
template <bool kIsTq4, bool kIsKTq8, int kSubRow>
inline void muse_stage_kv_row_mpp(
    threadgroup half*    sKV,
    device const uchar*  raw,
    int                  ki,
    int                  kn,
    int                  kp,
    int                  sub_l,
    int                  kvh,
    int                  kvdim,
    int                  swa_ring_cap,
    int                  full_page_toks,
    int                  tq4_row_bytes,
    int                  k_rb,
    ulong                tq4_sc_off,
    ulong                tq8_sc_off,
    bool                 is_k) {
  constexpr int kHalfsPerThr = 128 / kSubRow;
  constexpr int kHalf4PerThr = kHalfsPerThr / 4;
  constexpr int kU4PerThr = kHalfsPerThr / 8;
  threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sKV + ki * 128 + sub_l * kHalfsPerThr);
  if (ki < kn) {
    if (!kIsTq4) {
      device const ushort* rp =
          muse_kv_row_ro((device const ushort*)raw, kp, kvdim, swa_ring_cap, full_page_toks) +
          ulong(kvh) * 128ul + ulong(sub_l * kHalfsPerThr);
      device const uint4* src = reinterpret_cast<device const uint4*>(rp);
      threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst);
#pragma unroll
      for (int j = 0; j < kU4PerThr; ++j) d4[j] = src[j];
    } else if (kIsKTq8 && is_k) {
      device const uchar* rp =
          muse_kv_row_ro_bytes(raw, kp, k_rb, swa_ring_cap, full_page_toks);
      const half sc = as_type<half>(*reinterpret_cast<device const ushort*>(rp + tq8_sc_off));
      device const uchar* kp_base = rp + ulong(kvh) * 128ul + ulong(sub_l) * ulong(kHalfsPerThr);
#pragma unroll
      for (int j = 0; j < kU4PerThr / 2; ++j) {
        const uint4 pk = *reinterpret_cast<device const uint4*>(kp_base + ulong(j * 16));
        dst[j * 4 + 0] = tq_tq8_unpack_h4(pk.x, sc);
        dst[j * 4 + 1] = tq_tq8_unpack_h4(pk.y, sc);
        dst[j * 4 + 2] = tq_tq8_unpack_h4(pk.z, sc);
        dst[j * 4 + 3] = tq_tq8_unpack_h4(pk.w, sc);
      }
    } else {
      device const uchar* rp =
          muse_kv_row_ro_bytes(raw, kp, tq4_row_bytes, swa_ring_cap, full_page_toks);
      const half sc = *reinterpret_cast<device const half*>(rp + tq4_sc_off);
      device const uchar* kp_base = rp + ulong(kvh) * 64ul + ulong(sub_l) * ulong(kHalfsPerThr / 2);
#pragma unroll
      for (int j = 0; j < kHalf4PerThr / 8; ++j) {
        const uint4 pk = *reinterpret_cast<device const uint4*>(kp_base + ulong(j * 16));
        dst[j * 8 + 0] = muse_tq4_unpack_h4(ushort(pk.x), sc);
        dst[j * 8 + 1] = muse_tq4_unpack_h4(ushort(pk.x >> 16u), sc);
        dst[j * 8 + 2] = muse_tq4_unpack_h4(ushort(pk.y), sc);
        dst[j * 8 + 3] = muse_tq4_unpack_h4(ushort(pk.y >> 16u), sc);
        dst[j * 8 + 4] = muse_tq4_unpack_h4(ushort(pk.z), sc);
        dst[j * 8 + 5] = muse_tq4_unpack_h4(ushort(pk.z >> 16u), sc);
        dst[j * 8 + 6] = muse_tq4_unpack_h4(ushort(pk.w), sc);
        dst[j * 8 + 7] = muse_tq4_unpack_h4(ushort(pk.w >> 16u), sc);
      }
    }
  } else {
    threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst);
#pragma unroll
    for (int j = 0; j < kU4PerThr; ++j) d4[j] = uint4(0u);
  }
}

template <bool kIsTq4, bool kIsKTq8 = false>
inline void muse_gqa16_prefill_fa2_mpp_core(
    constant MuseGqaPrefillFa2MppArgs& a,
    threadgroup MusePrefillFa2MppSmem& smem,
    uint3 tgid,
    uint  tid,
    uint  sg,
    uint  lane) {
  using namespace mpp::tensor_ops;
  if (a.n_kv <= 0 || a.head_dim != 128) return;
  const int G = a.n_heads / a.n_kv;
  if (G != 16) return;
  const int kvh = int(tgid.x);
  const int qblk = int(tgid.y);
  const int m0 = qblk * 4;
  if (kvh >= a.n_kv || m0 >= a.M) return;

  const int qdim = a.n_heads * 128;
  const int kvdim = a.n_kv * 128;
  const int stride = 2 * qdim + 2 * kvdim;
  const int k_rb = kIsKTq8 ? muse_tq8_row_bytes(a.n_kv) : a.tq4_row_bytes;
  const ulong tq4_sc_off = ulong(a.n_kv) * 64ul + ulong(kvh) * 2ul;
  const ulong tq8_sc_off = ulong(a.n_kv) * 128ul + ulong(kvh) * 2ul;

  // sKV[64*128] half (16 KiB) reused for K, V, and 2-half sO[32*128] float epilogue.
  threadgroup half*  sKV = smem.sKV;
  threadgroup half*  sP  = smem.sP;
  threadgroup float (*s_m_half)[64] = smem.s_m_half;
  threadgroup float (*s_l_half)[64] = smem.s_l_half;
  threadgroup float* s_exp = smem.s_exp;

  constexpr auto dQK = matmul2d_descriptor(
      64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto dPV = matmul2d_descriptor(
      64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dQK, execution_simdgroups<4>> opQK;
  matmul2d<dPV, execution_simdgroups<4>> opPV;

  auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device half*>(a.q_f16) + ulong(kvh) * ulong(a.M_pad * G) * 128ul,
      dextents<int32_t, 2>(128, a.M_pad * G));
  auto tKV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
      sKV, dextents<int32_t, 2>(128, 64));
  auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
      sP, dextents<int32_t, 2>(64, 64));
  auto mQ = tQ.slice<128, 64>(0, qblk * 64);
  auto mKV = tKV.slice<128, 64>(0, 0);
  auto mP = tP.slice<64, 64>(0, 0);
  auto s_ct = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mKV), float>();
  auto o_ct = opPV.get_destination_cooperative_tensor<decltype(mP), decltype(mKV), float>();
#pragma unroll
  for (unsigned short i = 0; i < o_ct.get_capacity(); ++i) {
    if (o_ct.is_valid_element(i)) o_ct[i] = 0.0f;
  }

  // Exact Apple10 matmul2d<64,64,128,4sg> destination fragment mapping:
  // each lane holds 4 rows (r_base + {0,8,32,40}) x 8 cols (c_base + {0..3,32..35});
  // xor=1 and xor=8 cover 32 cols within a simdgroup, and sg&1 splits the two 32-col halves.
  const auto co0 = s_ct.get_multidimensional_index(static_cast<unsigned short>(0));
  const int c_base = int(co0[0]);
  const int r_base = int(co0[1]);
  const int rows[4] = {r_base, r_base + 8, r_base + 32, r_base + 40};
  const int sg_half = int(sg & 1u);
  const bool is_col_leader = ((lane & 9u) == 0u);
  const float scale_l2 = rsqrt(128.0f) * kMuseAttnLog2E;

  const int wg_q_cnt = min(4, a.M - m0);
  const int pos_min = a.pos0 + m0;
  const int pos_max = a.pos0 + m0 + wg_q_cnt - 1;
  int q_pos_r[4];
  int q_kstart_r[4];
  bool r_ok[4];
#pragma unroll
  for (int ri = 0; ri < 4; ++ri) {
    const int ml = rows[ri] & 3;
    r_ok[ri] = (ml < wg_q_cnt);
    const int qp = a.pos0 + m0 + ml;
    q_pos_r[ri] = qp;
    q_kstart_r[ri] = (a.swa_window > 0 && qp + 1 > a.swa_window) ? (qp + 1 - a.swa_window) : 0;
  }
  const int k_begin =
      (a.swa_window > 0 && pos_min + 1 > a.swa_window) ? ((pos_min + 1 - a.swa_window) & ~63) : 0;
  const int k_limit = pos_max + 1;
  const int full_ks = (a.swa_window > 0 && pos_max + 1 > a.swa_window) ? (pos_max + 1 - a.swa_window) : 0;

  float m_loc[4] = {kMuseAttnNegInf, kMuseAttnNegInf, kMuseAttnNegInf, kMuseAttnNegInf};
  float l_loc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int ki_l = int(tid >> 1u);
  const int kh_l = int(tid & 1u);

  auto stage_kv_row = [&](device const uchar* raw, int ki, int kn, int kb, bool is_k) {
    muse_stage_kv_row_mpp<kIsTq4, kIsKTq8, 2>(
        sKV, raw, ki, kn, kb + ki, kh_l, kvh, kvdim,
        a.swa_ring_cap, a.full_page_toks, a.tq4_row_bytes, k_rb,
        tq4_sc_off, tq8_sc_off, is_k);
  };

  for (int kb = k_begin; kb < k_limit; kb += 64) {
    const int kn = min(64, k_limit - kb);
    const bool full_unmasked = (wg_q_cnt == 4) && (kn == 64) && (kb >= full_ks) && (kb + 63 <= pos_min);
    stage_kv_row(a.k_cache_single, ki_l, kn, kb, true);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    opQK.run(mQ, mKV, s_ct);

    float sc_reg[4][8];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      float mx = kMuseAttnNegInf;
      const int qp = q_pos_r[ri];
      const int ks = q_kstart_r[ri];
#pragma unroll
      for (int ci = 0; ci < 8; ++ci) {
        const int kl = c_base + (ci & 3) + ((ci >> 2) << 5);
        const int idx = (ri >> 1) * 16 + (ri & 1) * 4 + (ci >> 2) * 8 + (ci & 3);
        const bool ok = full_unmasked ? true : (r_ok[ri] && kl < kn && (kb + kl) >= ks && (kb + kl) <= qp);
        const float v = ok ? (s_ct[idx] * scale_l2) : kMuseAttnNegInf;
        sc_reg[ri][ci] = v;
        mx = max(mx, v);
      }
      mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
      mx = max(mx, simd_shuffle_xor(mx, ushort(8)));
      if (is_col_leader) s_m_half[sg_half][rows[ri]] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Overlap V staging with softmax exp2/sum (sKV is dead once opQK completes!).
    stage_kv_row(a.v_cache_single, ki_l, kn, kb, false);

#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int qr = rows[ri];
      const float tile_max = max(s_m_half[0][qr], s_m_half[1][qr]);
      const float m_new = (l_loc[ri] > 0.0f) ? max(m_loc[ri], tile_max) : tile_max;
      const float exp_old = (l_loc[ri] > 0.0f) ? exp2(m_loc[ri] - m_new) : 0.0f;
      float ls = 0.0f;
      half4 p0 = half4(0.0h), p1 = half4(0.0h);
      if (tile_max > kMuseAttnNegInf * 0.5f) {
        const float e0 = (sc_reg[ri][0] > kMuseAttnNegInf * 0.5f) ? exp2(sc_reg[ri][0] - m_new) : 0.0f;
        const float e1 = (sc_reg[ri][1] > kMuseAttnNegInf * 0.5f) ? exp2(sc_reg[ri][1] - m_new) : 0.0f;
        const float e2 = (sc_reg[ri][2] > kMuseAttnNegInf * 0.5f) ? exp2(sc_reg[ri][2] - m_new) : 0.0f;
        const float e3 = (sc_reg[ri][3] > kMuseAttnNegInf * 0.5f) ? exp2(sc_reg[ri][3] - m_new) : 0.0f;
        const float e4 = (sc_reg[ri][4] > kMuseAttnNegInf * 0.5f) ? exp2(sc_reg[ri][4] - m_new) : 0.0f;
        const float e5 = (sc_reg[ri][5] > kMuseAttnNegInf * 0.5f) ? exp2(sc_reg[ri][5] - m_new) : 0.0f;
        const float e6 = (sc_reg[ri][6] > kMuseAttnNegInf * 0.5f) ? exp2(sc_reg[ri][6] - m_new) : 0.0f;
        const float e7 = (sc_reg[ri][7] > kMuseAttnNegInf * 0.5f) ? exp2(sc_reg[ri][7] - m_new) : 0.0f;
        ls = (e0 + e1 + e2 + e3) + (e4 + e5 + e6 + e7);
        p0 = half4(e0, e1, e2, e3);
        p1 = half4(e4, e5, e6, e7);
      }
      *reinterpret_cast<threadgroup half4*>(sP + qr * 64 + c_base) = p0;
      *reinterpret_cast<threadgroup half4*>(sP + qr * 64 + c_base + 32) = p1;
      ls += simd_shuffle_xor(ls, ushort(1));
      ls += simd_shuffle_xor(ls, ushort(8));
      if (is_col_leader) {
        s_l_half[sg_half][qr] = ls;
        if (sg_half == 0) s_exp[qr] = exp_old;
      }
      if (l_loc[ri] > 0.0f && exp_old != 1.0f) {
        const int bh = (ri >> 1) * 32 + (ri & 1) * 4;
        o_ct[bh +  0] *= exp_old; o_ct[bh +  1] *= exp_old; o_ct[bh +  2] *= exp_old; o_ct[bh +  3] *= exp_old;
        o_ct[bh +  8] *= exp_old; o_ct[bh +  9] *= exp_old; o_ct[bh + 10] *= exp_old; o_ct[bh + 11] *= exp_old;
        o_ct[bh + 16] *= exp_old; o_ct[bh + 17] *= exp_old; o_ct[bh + 18] *= exp_old; o_ct[bh + 19] *= exp_old;
        o_ct[bh + 24] *= exp_old; o_ct[bh + 25] *= exp_old; o_ct[bh + 26] *= exp_old; o_ct[bh + 27] *= exp_old;
      }
      m_loc[ri] = m_new;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int qr = rows[ri];
      l_loc[ri] = fma(l_loc[ri], s_exp[qr], s_l_half[0][qr] + s_l_half[1][qr]);
    }
    opPV.run(mP, mKV, o_ct);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Publish final l_sum and run 2-half sO[32][128] epilogue (reusing sKV) for coalesced
  // inverse FWHT-128 (TQ4) + * sigmoid(gate) + f32/f16/bf16 output stores.
  if (is_col_leader && sg_half == 0) {
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) s_l_half[0][rows[ri]] = l_loc[ri];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float* sO = reinterpret_cast<threadgroup float*>(sKV);
  for (int half_idx = 0; half_idx < 2; ++half_idx) {
    const int r_lo = half_idx * 32;
    const int r_hi = r_lo + 32;
#pragma unroll
    for (unsigned short i = 0; i < o_ct.get_capacity(); ++i) {
      if (o_ct.is_valid_element(i)) {
        const auto co = o_ct.get_multidimensional_index(i);
        const int qr = int(co[1]);
        if (qr >= r_lo && qr < r_hi) {
          sO[(qr - r_lo) * 128 + int(co[0])] = o_ct[i];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int step = 0; step < 8; ++step) {
      const int qr_loc = int(sg) + step * 4;
      const int qr = r_lo + qr_loc;
      const int ml = qr & 3;
      if (ml < wg_q_cnt) {
        const int gh = qr >> 2;
        const int m = m0 + ml;
        const int qh_abs = kvh * G + gh;
        const float inv_l = (s_l_half[0][qr] > 0.0f) ? (1.0f / s_l_half[0][qr]) : 0.0f;
        float row_o[4] = {
            sO[qr_loc * 128 + int(lane) +  0] * inv_l,
            sO[qr_loc * 128 + int(lane) + 32] * inv_l,
            sO[qr_loc * 128 + int(lane) + 64] * inv_l,
            sO[qr_loc * 128 + int(lane) + 96] * inv_l,
        };
        if (kIsTq4) {
          tq_fwht128_simd32_strided(row_o, lane, true, tq_fwht_kv_salt(a.salt_layer, kvh));
        }
        const ulong g_base = ulong(m) * ulong(stride) + ulong(qdim) + ulong(qh_abs) * 128ul;
        const ulong o_base = ulong(m) * ulong(qdim) + ulong(qh_abs) * 128ul;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const ulong d = ulong(int(lane) + i * 32);
          const float v = row_o[i] * muse_sigmoid(a.qkvg[g_base + d]);
          if (a.out_f32 != nullptr) a.out_f32[o_base + d] = v;
          if (a.out_f16 != nullptr) a.out_f16[o_base + d] = f32_to_f16(v);
          if (a.out_bf16 != nullptr) a.out_bf16[o_base + d] = f32_to_bf16(v);
        }
      }
    }
    if (half_idx == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Grid: (n_kv, M_pad / 4, 1), Block: 128 (4 simdgroups).
kernel void k_muse_gqa16_prefill_fa2_mpp(
    constant MuseGqaPrefillFa2MppArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup MusePrefillFa2MppSmem smem;
  muse_gqa16_prefill_fa2_mpp_core<false>(a, smem, tgid, tid, sg, lane);
}

kernel void k_muse_gqa16_prefill_fa2_mpp_tq4(
    constant MuseGqaPrefillFa2MppArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup MusePrefillFa2MppSmem smem;
  muse_gqa16_prefill_fa2_mpp_core<true, false>(a, smem, tgid, tid, sg, lane);
}

kernel void k_muse_gqa16_prefill_fa2_mpp_tq8k(
    constant MuseGqaPrefillFa2MppArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup MusePrefillFa2MppSmem smem;
  muse_gqa16_prefill_fa2_mpp_core<true, true>(a, smem, tgid, tid, sg, lane);
}
#endif

// ---------------------------------------------------------------------------
// 8. Fused SwiGLU on concatenated [M, 2*H] -> f32 + f16 + bf16.
// Grid: ((H + 255) / 256, M, 1), Block: 256.
// ---------------------------------------------------------------------------

struct MuseSwigluArgs {
  device const float* gu;
  device float*       out_f32;
  device ushort*      out_f16;
  device ushort*      out_bf16;
  int                 M;
  int                 H;
};

kernel void k_muse_swiglu(
    constant MuseSwigluArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int c = int(tgid.x) * 256 + int(tid);
  const int m = int(tgid.y);
  if (c >= a.H || m >= a.M) return;
  device const float* row = a.gu + ulong(m) * ulong(2 * a.H);
  const float v = muse_silu(row[c]) * row[a.H + c];
  const ulong idx = ulong(m) * ulong(a.H) + ulong(c);
  if (a.out_f32 != nullptr) a.out_f32[idx] = v;
  if (a.out_f16 != nullptr) a.out_f16[idx] = f32_to_f16(v);
  if (a.out_bf16 != nullptr) a.out_bf16[idx] = f32_to_bf16(v);
}

// ---------------------------------------------------------------------------
// 9. Logit Multiplier + Tanh Softcap.
// Grid: ((V + 255) / 256, M, 1), Block: 256.
// ---------------------------------------------------------------------------

struct MuseLogitSoftcapArgs {
  device float* logits;
  int           M;
  int           V;
  float         output_multiplier;
  float         softcap;
};

kernel void k_muse_logit_softcap(
    constant MuseLogitSoftcapArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int c = int(tgid.x) * 256 + int(tid);
  const int m = int(tgid.y);
  if (c >= a.V || m >= a.M) return;
  const ulong idx = ulong(m) * ulong(a.V) + ulong(c);
  float x = a.logits[idx] * a.output_multiplier;
  if (a.softcap > 0.0f) {
    x = a.softcap * tanh(x / a.softcap);
  }
  a.logits[idx] = x;
}

// ---------------------------------------------------------------------------
// 10. Generic Small/Fallback GQA Attention (any head_dim <= 128).
// Grid: (n_heads, M, 1), Block: 128.
// ---------------------------------------------------------------------------

kernel void k_muse_gqa_generic_attn_gate(
    constant MuseGqaAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int qh = int(tgid.x);
  const int m = int(tgid.y);
  if (qh >= a.n_heads || m >= a.M) return;
  const int kvh = qh / (a.n_heads / a.n_kv);
  const int qdim = a.n_heads * a.head_dim;
  const int kvdim = a.n_kv * a.head_dim;
  const int stride = 2 * qdim + 2 * kvdim;
  device const float* row = a.qkvg + ulong(m) * ulong(stride);
  device const float* q_ptr = row + ulong(qh) * ulong(a.head_dim);
  device const float* g_ptr = row + ulong(qdim) + ulong(qh) * ulong(a.head_dim);

  const int pos = (a.slot_pos != nullptr) ? a.slot_pos[m] : (a.pos0 + m);
  const int t_end = pos + 1;
  const int t_start = (a.swa_window > 0 && t_end > a.swa_window) ? (t_end - a.swa_window) : 0;
  device const ushort* kc = (a.slot_k_ptrs != nullptr)
                                ? (device const ushort*)a.slot_k_ptrs[m]
                                : a.k_cache_single;
  device const ushort* vc = (a.slot_v_ptrs != nullptr)
                                ? (device const ushort*)a.slot_v_ptrs[m]
                                : a.v_cache_single;

  threadgroup float s_w[4];
  const float scale = rsqrt(float(a.head_dim));
  const float qv = (int(tid) < a.head_dim) ? (q_ptr[tid] * scale) : 0.0f;
  float run_max = -1e30f;
  float run_sum = 0.0f;
  float acc = 0.0f;

  for (int t = t_start; t < t_end; ++t) {
    device const ushort* kr =
        muse_kv_row_ro(kc, t, kvdim, a.swa_ring_cap, a.full_page_toks) + ulong(kvh) * ulong(a.head_dim);
    device const ushort* vr =
        muse_kv_row_ro(vc, t, kvdim, a.swa_ring_cap, a.full_page_toks) + ulong(kvh) * ulong(a.head_dim);
    float dot = (int(tid) < a.head_dim) ? (qv * f16_to_f32(kr[tid])) : 0.0f;
    dot = simd_sum(dot);
    if (lane == 0u) s_w[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float score = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    const float new_max = max(run_max, score);
    const float alpha = exp(run_max - new_max);
    const float p = exp(score - new_max);
    run_sum = run_sum * alpha + p;
    run_max = new_max;
    const float vv = (int(tid) < a.head_dim) ? f16_to_f32(vr[tid]) : 0.0f;
    acc = fma(p, vv, acc * alpha);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (int(tid) < a.head_dim) {
    const float inv_l = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
    const float v = (acc * inv_l) * muse_sigmoid(g_ptr[tid]);
    const ulong idx = ulong(m) * ulong(qdim) + ulong(qh) * ulong(a.head_dim) + ulong(tid);
    a.out_f32[idx] = v;
    if (a.out_f16 != nullptr) a.out_f16[idx] = f32_to_f16(v);
    if (a.out_bf16 != nullptr) a.out_bf16[idx] = f32_to_bf16(v);
  }
}

// ---------------------------------------------------------------------------
// 11. Standard RMSNorm (NOT 1 + w) -> f32 + f16 + bf16 + optional Q8_1.
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------

struct MuseRmsNormArgs {
  device const float* x;
  device const float* w;
  device float*       out_f32;
  device ushort*      out_f16;
  device ushort*      out_bf16;
  device char*        out_qs;
  device float*       out_qd;
  int                 M;
  int                 D;
  float               eps;
};

kernel void k_muse_rmsnorm(
    constant MuseRmsNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;

  threadgroup float s_wave[8];
  device const float* xm = a.x + ulong(m) * ulong(a.D);
  float ss = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    const float v = xm[c];
    ss = fma(v, v, ss);
  }
  const float tot = metal_tg_sum256(ss, s_wave, lane, sg);
  const float inv = rsqrt(tot / float(a.D) + a.eps);

  device float* ym = (a.out_f32 != nullptr) ? (a.out_f32 + ulong(m) * ulong(a.D)) : nullptr;
  device ushort* yf = (a.out_f16 != nullptr) ? (a.out_f16 + ulong(m) * ulong(a.D)) : nullptr;
  device ushort* yb = (a.out_bf16 != nullptr) ? (a.out_bf16 + ulong(m) * ulong(a.D)) : nullptr;
  const int nblk = a.D >> 5;
  device char* qsm = (a.out_qs != nullptr) ? (a.out_qs + ulong(m) * ulong(a.D)) : nullptr;
  device float* qdm = (a.out_qd != nullptr) ? (a.out_qd + ulong(m) * ulong(nblk)) : nullptr;

  for (int b = int(sg); b < nblk; b += 8) {
    const int c = (b << 5) + int(lane);
    const float y = xm[c] * inv * a.w[c];
    if (ym != nullptr) ym[c] = y;
    if (yf != nullptr) yf[c] = f32_to_f16(y);
    if (yb != nullptr) yb[c] = f32_to_bf16(y);
    if (qsm != nullptr && qdm != nullptr) {
      muse_quant_q8_block32(y, lane, qsm + (b << 5), qdm + b);
    }
  }
}

// ---------------------------------------------------------------------------
// 12. DFlash-2 Two-Tap Grouped Dynamic Causal Convolution.
// Grid: ((D + 255) / 256, M, 1), Block: 256.
// ---------------------------------------------------------------------------

struct MuseDFlashConvArgs {
  device const float* x;
  device const float* base_kernel;
  device const float* dyn_proj;
  device float*       res;
  device float*       out_f32;
  device ushort*      out_f16;
  device ushort*      out_bf16;
  int                 M;
  int                 D;
  int                 group_size;
  int                 side;
  int                 add_res;
};

kernel void k_muse_dflash_conv(
    constant MuseDFlashConvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int c = int(tgid.x) * 256 + int(tid);
  const int t = int(tgid.y);
  if (c >= a.D || t >= a.M) return;

  const int n_groups = a.D / a.group_size;
  const int grp = c / a.group_size;
  device const float* bk0 = a.base_kernel + ulong(a.side * 2 + 0) * ulong(a.D);
  device const float* bk1 = a.base_kernel + ulong(a.side * 2 + 1) * ulong(a.D);
  device const float* dt = a.dyn_proj + ulong(t) * ulong(4 * n_groups);
  const float w0 = bk0[c] + dt[(a.side * 2 + 0) * n_groups + grp];
  const float w1 = bk1[c] + dt[(a.side * 2 + 1) * n_groups + grp];

  const float x_cur = a.x[ulong(t) * ulong(a.D) + ulong(c)];
  const float x_prev = (t > 0) ? a.x[ulong(t - 1) * ulong(a.D) + ulong(c)] : 0.0f;
  const float y = fma(w0, x_cur, w1 * x_prev);
  const ulong idx = ulong(t) * ulong(a.D) + ulong(c);
  if (a.add_res != 0 && a.res != nullptr) a.res[idx] += y;
  if (a.out_f32 != nullptr) a.out_f32[idx] = y;
  if (a.out_f16 != nullptr) a.out_f16[idx] = f32_to_f16(y);
  if (a.out_bf16 != nullptr) a.out_bf16[idx] = f32_to_bf16(y);
}

// ---------------------------------------------------------------------------
// 13. DFlash-2 Weighted QK-Norm + NeoX RoPE + FP16 KV Write.
// Grid: (n_h, M, 1), Block: 64.
// ---------------------------------------------------------------------------

struct MuseDFlashQkNormRopeArgs {
  device float*       qk_in;
  device const float* v_in;
  device const float* norm_w;
  device ushort*      k_dst;
  device ushort*      v_dst;
  int                 pos0;
  int                 M;
  int                 n_h;
  int                 head_dim;
  int                 swa_ring_cap;
  int                 is_q;
  float               rope_theta;
  float               eps;
};

kernel void k_muse_dflash_qk_norm_rope(
    constant MuseDFlashQkNormRopeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int h = int(tgid.x);
  const int m = int(tgid.y);
  if (h >= a.n_h || m >= a.M) return;

  const int half_hd = a.head_dim >> 1;
  const int row_dim = a.n_h * a.head_dim;
  device float* vec = a.qk_in + ulong(m) * ulong(row_dim) + ulong(h) * ulong(a.head_dim);

  threadgroup float s_sum[2];
  float ss = 0.0f;
  for (int d = int(tid); d < half_hd; d += 64) {
    const float x0 = vec[d];
    const float x1 = vec[d + half_hd];
    ss = fma(x0, x0, fma(x1, x1, ss));
  }
  ss = simd_sum(ss);
  if (lane == 0u) s_sum[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = rsqrt((s_sum[0] + s_sum[1]) / float(a.head_dim) + a.eps);

  for (int d = int(tid); d < half_hd; d += 64) {
    float y0 = vec[d] * inv * a.norm_w[d];
    float y1 = vec[d + half_hd] * inv * a.norm_w[d + half_hd];
    if (a.rope_theta > 0.0f) {
      const float freq = float(a.pos0 + m) * powr(a.rope_theta, -float(2 * d) / float(a.head_dim));
      float c_val = 0.0f;
      const float s_val = sincos(freq, c_val);
      const float r0 = y0 * c_val - y1 * s_val;
      const float r1 = y1 * c_val + y0 * s_val;
      y0 = r0;
      y1 = r1;
    }
    if (a.is_q != 0) {
      vec[d] = y0;
      vec[d + half_hd] = y1;
    } else {
      const int wpos = (a.swa_ring_cap > 0) ? ((a.pos0 + m) % a.swa_ring_cap) : m;
      const ulong off = ulong(wpos) * ulong(row_dim) + ulong(h) * ulong(a.head_dim);
      device const float* vr = a.v_in + ulong(m) * ulong(row_dim) + ulong(h) * ulong(a.head_dim);
      a.k_dst[off + ulong(d)] = f32_to_f16(y0);
      a.k_dst[off + ulong(d + half_hd)] = f32_to_f16(y1);
      a.v_dst[off + ulong(d)] = f32_to_f16(vr[d]);
      a.v_dst[off + ulong(d + half_hd)] = f32_to_f16(vr[d + half_hd]);
    }
  }
}

// ---------------------------------------------------------------------------
// 13b. DFlash-2 Weighted QK-Norm + NeoX RoPE + FWHT-128 (+ TQ4 ctx KV write).
// Unified single/batched kernel for head_dim == 128. Grid: (n_h, M, 1), Block: 32.
//   mode == 0: Q in-place (norm + RoPE + forward FWHT-128)
//   mode == 1: draft block K,V (norm + RoPE + forward FWHT-128 -> linear FP16)
//   mode == 2: context ring K,V (norm + RoPE + forward FWHT-128 -> TQ4 ring at tq4_row_bytes)
// ---------------------------------------------------------------------------

struct MuseDFlashQkNormRopeTq4Args {
  device float*       qk_in;
  device const float* v_in;
  device const float* norm_w;
  device uchar*       k_dst;
  device uchar*       v_dst;
  device const int*   pos_bases;
  int                 B_blk;
  int                 pos0;
  int                 M;
  int                 n_h;
  int                 swa_ring_cap;
  int                 tq4_row_bytes;
  int                 mode;
  float               rope_theta;
  float               eps;
};

kernel void k_muse_dflash_qk_norm_rope_tq4(
    constant MuseDFlashQkNormRopeTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int h = int(tgid.x);
  const int m = int(tgid.y);
  if (h >= a.n_h || m >= a.M) return;

  const int d4 = int(lane) << 2;
  const int row_dim = a.n_h * 128;
  const int pos = (a.pos_bases != nullptr && a.B_blk > 0)
                      ? (a.pos_bases[m / a.B_blk] + (m % a.B_blk))
                      : (a.pos0 + m);
  device float* vec = a.qk_in + ulong(m) * ulong(row_dim) + ulong(h) * 128ul;
  float4 v = float4(vec[d4 + 0], vec[d4 + 1], vec[d4 + 2], vec[d4 + 3]);
  const float ss = simd_sum(dot(v, v));
  const float inv = rsqrt(ss * (1.0f / 128.0f) + a.eps);
  v *= inv * float4(a.norm_w[d4 + 0], a.norm_w[d4 + 1], a.norm_w[d4 + 2], a.norm_w[d4 + 3]);

  if (a.rope_theta > 0.0f) {
    const float px = simd_shuffle_xor(v.x, ushort(16));
    const float py = simd_shuffle_xor(v.y, ushort(16));
    const float pz = simd_shuffle_xor(v.z, ushort(16));
    const float pw = simd_shuffle_xor(v.w, ushort(16));
    const bool is_hi = (lane >= 16u);
    const int d_pair0 = int(lane & 15u) << 2;
    float sv[4] = {v.x, v.y, v.z, v.w};
    float pv[4] = {px, py, pz, pw};
    float r[4];
    for (int j = 0; j < 4; ++j) {
      const float freq = float(pos) * powr(a.rope_theta, -float(2 * (d_pair0 + j)) * (1.0f / 128.0f));
      float c_val = 0.0f;
      const float s_val = sincos(freq, c_val);
      r[j] = is_hi ? (sv[j] * c_val + pv[j] * s_val) : (sv[j] * c_val - pv[j] * s_val);
    }
    v = float4(r[0], r[1], r[2], r[3]);
  }

  tq_fwht128_simd32(v, lane, false);
  if (a.mode == 0) {
    vec[d4 + 0] = v.x; vec[d4 + 1] = v.y; vec[d4 + 2] = v.z; vec[d4 + 3] = v.w;
    return;
  }

  device const float* vr = a.v_in + ulong(m) * ulong(row_dim) + ulong(h) * 128ul;
  float4 vv = float4(vr[d4 + 0], vr[d4 + 1], vr[d4 + 2], vr[d4 + 3]);
  tq_fwht128_simd32(vv, lane, false);

  if (a.mode == 1) {
    const ulong off = ulong(m) * ulong(row_dim) + ulong(h) * 128ul + ulong(d4);
    device ushort* kd = (device ushort*)a.k_dst;
    device ushort* vd = (device ushort*)a.v_dst;
    kd[off + 0] = f32_to_f16(v.x);  kd[off + 1] = f32_to_f16(v.y);
    kd[off + 2] = f32_to_f16(v.z);  kd[off + 3] = f32_to_f16(v.w);
    vd[off + 0] = f32_to_f16(vv.x); vd[off + 1] = f32_to_f16(vv.y);
    vd[off + 2] = f32_to_f16(vv.z); vd[off + 3] = f32_to_f16(vv.w);
    return;
  }

  ushort k_pk = 0u, k_sc = 0u, v_pk = 0u, v_sc = 0u;
  muse_quant_tq4_simd32(v, true, k_pk, k_sc);
  muse_quant_tq4_simd32(vv, false, v_pk, v_sc);
  const int wpos = (a.swa_ring_cap > 0) ? (pos % a.swa_ring_cap) : pos;
  device uchar* krow = a.k_dst + ulong(wpos) * ulong(a.tq4_row_bytes);
  device uchar* vrow = a.v_dst + ulong(wpos) * ulong(a.tq4_row_bytes);
  ((device ushort*)(krow + ulong(h) * 64ul))[lane] = k_pk;
  ((device ushort*)(vrow + ulong(h) * 64ul))[lane] = v_pk;
  if (lane == 0u) {
    const ulong sc_off = ulong(a.n_h) * 64ul + ulong(h) * 2ul;
    *((device ushort*)(krow + sc_off)) = k_sc;
    *((device ushort*)(vrow + sc_off)) = v_sc;
  }
}

// ---------------------------------------------------------------------------
// 14. DFlash-2 Bidirectional Cross-Context + Block-Diffusion Attention.
// Grid: (n_heads, B_blk, 1), Block: 128.
// ---------------------------------------------------------------------------

struct MuseDFlashBidirAttnArgs {
  device const float*  q;
  device const ushort* ctx_k;
  device const ushort* ctx_v;
  device const ushort* blk_k;
  device const ushort* blk_v;
  device float*        out_f32;
  device ushort*       out_f16;
  int                  ctx_len;
  int                  B_blk;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  swa_window;
  int                  swa_ring_cap;
};

kernel void k_muse_dflash_bidir_attn(
    constant MuseDFlashBidirAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const bool is_causal = (a.B_blk < 0);
  const int abs_B = is_causal ? -a.B_blk : a.B_blk;
  const int qh = int(tgid.x);
  const int m = int(tgid.y);
  if (qh >= a.n_heads || m >= abs_B || abs_B <= 0) return;

  const int kvh = qh / (a.n_heads / a.n_kv);
  const int qdim = a.n_heads * a.head_dim;
  const int kvdim = a.n_kv * a.head_dim;
  device const float* q_ptr = a.q + ulong(m) * ulong(qdim) + ulong(qh) * ulong(a.head_dim);

  const int q_pos = a.ctx_len + m;
  const int ctx_start =
      (a.swa_window > 0 && q_pos + 1 > a.swa_window) ? max(0, q_pos + 1 - a.swa_window) : 0;

  threadgroup float s_w[4];
  const float scale = rsqrt(float(a.head_dim));
  const float qv = (int(tid) < a.head_dim) ? (q_ptr[tid] * scale) : 0.0f;
  float run_max = -1e30f;
  float run_sum = 0.0f;
  float acc = 0.0f;

  for (int t = ctx_start; t < a.ctx_len; ++t) {
    const int st = (a.swa_ring_cap > 0) ? (t % a.swa_ring_cap) : t;
    const ulong koff = ulong(st) * ulong(kvdim) + ulong(kvh) * ulong(a.head_dim);
    float dot = (int(tid) < a.head_dim) ? (qv * f16_to_f32(a.ctx_k[koff + ulong(tid)])) : 0.0f;
    dot = simd_sum(dot);
    if (lane == 0u) s_w[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float score = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    const float new_max = max(run_max, score);
    const float alpha = exp(run_max - new_max);
    const float p = exp(score - new_max);
    run_sum = run_sum * alpha + p;
    run_max = new_max;
    const float vv = (int(tid) < a.head_dim) ? f16_to_f32(a.ctx_v[koff + ulong(tid)]) : 0.0f;
    acc = fma(p, vv, acc * alpha);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int j_end = is_causal ? (m + 1) : abs_B;
  for (int j = 0; j < j_end; ++j) {
    const ulong koff = ulong(j) * ulong(kvdim) + ulong(kvh) * ulong(a.head_dim);
    float dot = (int(tid) < a.head_dim) ? (qv * f16_to_f32(a.blk_k[koff + ulong(tid)])) : 0.0f;
    dot = simd_sum(dot);
    if (lane == 0u) s_w[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float score = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    const float new_max = max(run_max, score);
    const float alpha = exp(run_max - new_max);
    const float p = exp(score - new_max);
    run_sum = run_sum * alpha + p;
    run_max = new_max;
    const float vv = (int(tid) < a.head_dim) ? f16_to_f32(a.blk_v[koff + ulong(tid)]) : 0.0f;
    acc = fma(p, vv, acc * alpha);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (int(tid) < a.head_dim) {
    const float v = (run_sum > 0.0f) ? (acc / run_sum) : 0.0f;
    const ulong idx = ulong(m) * ulong(qdim) + ulong(qh) * ulong(a.head_dim) + ulong(tid);
    a.out_f32[idx] = v;
    if (a.out_f16 != nullptr) a.out_f16[idx] = f32_to_f16(v);
  }
}

// ---------------------------------------------------------------------------
// 14b. DFlash-2 TQ4 Bidirectional Cross-Context + Block-Diffusion Attention.
// Works for any n_heads/n_kv >= 1 (head_dim == 128). Grid: (n_heads, B_blk, 1), Block: 32.
// ---------------------------------------------------------------------------

struct MuseDFlashBidirAttnTq4Args {
  device const float*  q;
  device const uchar*  ctx_k;
  device const uchar*  ctx_v;
  device const ushort* blk_k;
  device const ushort* blk_v;
  device float*        out_f32;
  device ushort*       out_f16;
  int                  ctx_len;
  int                  B_blk;
  int                  n_heads;
  int                  n_kv;
  int                  swa_window;
  int                  swa_ring_cap;
  int                  tq4_row_bytes;
};

kernel void k_muse_dflash_bidir_attn_tq4(
    constant MuseDFlashBidirAttnTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int qh = int(tgid.x);
  const int m = int(tgid.y);
  if (qh >= a.n_heads || m >= a.B_blk || a.n_kv <= 0) return;

  const int kvh = qh / (a.n_heads / a.n_kv);
  const int d4 = int(lane) << 2;
  const int qdim = a.n_heads * 128;
  const int kvdim = a.n_kv * 128;
  const int q_pos = a.ctx_len + m;
  const int ctx_start =
      (a.swa_window > 0 && q_pos + 1 > a.swa_window) ? max(0, q_pos + 1 - a.swa_window) : 0;

  const float scale = rsqrt(128.0f);
  device const float* qp = a.q + ulong(m) * ulong(qdim) + ulong(qh) * 128ul + ulong(d4);
  const float4 qv = float4(qp[0], qp[1], qp[2], qp[3]) * scale;
  float4 acc = float4(0.0f);
  float run_max = -1e30f;
  float run_sum = 0.0f;
  const ulong sc_off = ulong(a.n_kv) * 64ul + ulong(kvh) * 2ul;

  for (int t = ctx_start; t < a.ctx_len; ++t) {
    const int st = (a.swa_ring_cap > 0) ? (t % a.swa_ring_cap) : t;
    device const uchar* krow = a.ctx_k + ulong(st) * ulong(a.tq4_row_bytes);
    device const uchar* vrow = a.ctx_v + ulong(st) * ulong(a.tq4_row_bytes);
    const ushort kpk = ((device const ushort*)(krow + ulong(kvh) * 64ul))[lane];
    const ushort vpk = ((device const ushort*)(vrow + ulong(kvh) * 64ul))[lane];
    const half ksc = *((device const half*)(krow + sc_off));
    const half vsc = *((device const half*)(vrow + sc_off));
    const float4 kv = float4(muse_tq4_unpack_h4(kpk, ksc));
    const float4 vv = float4(muse_tq4_unpack_h4(vpk, vsc));
    const float score = simd_sum(dot(qv, kv));
    const float new_max = max(run_max, score);
    const float alpha = (run_sum > 0.0f) ? exp(run_max - new_max) : 0.0f;
    const float p = exp(score - new_max);
    run_sum = run_sum * alpha + p;
    run_max = new_max;
    acc = acc * alpha + p * vv;
  }

  for (int j = 0; j < a.B_blk; ++j) {
    const ulong koff = ulong(j) * ulong(kvdim) + ulong(kvh) * 128ul + ulong(d4);
    const float4 kv = float4(f16_to_f32(a.blk_k[koff + 0]), f16_to_f32(a.blk_k[koff + 1]),
                             f16_to_f32(a.blk_k[koff + 2]), f16_to_f32(a.blk_k[koff + 3]));
    const float4 vv = float4(f16_to_f32(a.blk_v[koff + 0]), f16_to_f32(a.blk_v[koff + 1]),
                             f16_to_f32(a.blk_v[koff + 2]), f16_to_f32(a.blk_v[koff + 3]));
    const float score = simd_sum(dot(qv, kv));
    const float new_max = max(run_max, score);
    const float alpha = (run_sum > 0.0f) ? exp(run_max - new_max) : 0.0f;
    const float p = exp(score - new_max);
    run_sum = run_sum * alpha + p;
    run_max = new_max;
    acc = acc * alpha + p * vv;
  }

  const float inv = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
  float4 ov = acc * inv;
  tq_fwht128_simd32(ov, lane, true);
  const ulong oi = ulong(m) * ulong(qdim) + ulong(qh) * 128ul + ulong(d4);
  a.out_f32[oi + 0] = ov.x; a.out_f32[oi + 1] = ov.y; a.out_f32[oi + 2] = ov.z; a.out_f32[oi + 3] = ov.w;
  if (a.out_f16 != nullptr) {
    a.out_f16[oi + 0] = f32_to_f16(ov.x);
    a.out_f16[oi + 1] = f32_to_f16(ov.y);
    a.out_f16[oi + 2] = f32_to_f16(ov.z);
    a.out_f16[oi + 3] = f32_to_f16(ov.w);
  }
}

// ---------------------------------------------------------------------------
// 15. Single-Pass GPU Top-K (K <= 32) over [M, V] F32 logits for DFlash-2.
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------

struct MuseTopkF32Args {
  device const float* logits;
  device float*       out_vals;
  device int*         out_ids;
  int                 M;
  int                 V;
  int                 K;
};

kernel void k_muse_topk_f32(
    constant MuseTopkF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  device const float* row = a.logits + ulong(m) * ulong(a.V);

  float lv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  int li[4] = {-1, -1, -1, -1};
  for (int v = int(tid); v < a.V; v += 256) {
    const float x = row[v];
    if (muse_is_finite_f32(x) && (li[3] < 0 || x > lv[3])) {
      lv[3] = x; li[3] = v;
      if (li[2] < 0 || lv[3] > lv[2]) {
        float tv = lv[2]; int ti = li[2]; lv[2] = lv[3]; li[2] = li[3]; lv[3] = tv; li[3] = ti;
      }
      if (li[1] < 0 || lv[2] > lv[1]) {
        float tv = lv[1]; int ti = li[1]; lv[1] = lv[2]; li[1] = li[2]; lv[2] = tv; li[2] = ti;
      }
      if (li[0] < 0 || lv[1] > lv[0]) {
        float tv = lv[0]; int ti = li[0]; lv[0] = lv[1]; li[0] = li[1]; lv[1] = tv; li[1] = ti;
      }
    }
  }

  threadgroup float s_v[1024];
  threadgroup int   s_i[1024];
  threadgroup float s_wv[8];
  threadgroup int   s_wi[8];
  threadgroup int   s_wpos[8];
  for (int j = 0; j < 4; ++j) {
    s_v[int(tid) * 4 + j] = lv[j];
    s_i[int(tid) * 4 + j] = li[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0; k < a.K; ++k) {
    float bv = -1e30f;
    int bi = -1;
    int bpos = -1;
    for (int j = 0; j < 4; ++j) {
      const int pos = int(tid) * 4 + j;
      const float cv = s_v[pos];
      const int ci = s_i[pos];
      if (ci >= 0 && (bi < 0 || cv > bv || (cv == bv && ci < bi))) {
        bv = cv; bi = ci; bpos = pos;
      }
    }
    for (ushort off = 16u; off > 0u; off >>= 1u) {
      const float ov = simd_shuffle_xor(bv, off);
      const int oi = simd_shuffle_xor(bi, off);
      const int op = simd_shuffle_xor(bpos, off);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
        bv = ov; bi = oi; bpos = op;
      }
    }
    if (lane == 0u) {
      s_wv[sg] = bv;
      s_wi[sg] = bi;
      s_wpos[sg] = bpos;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float gv = s_wv[0];
      int gi = s_wi[0];
      int gp = s_wpos[0];
      for (int w = 1; w < 8; ++w) {
        const int wi = s_wi[w];
        if (wi >= 0 && (gi < 0 || s_wv[w] > gv || (s_wv[w] == gv && wi < gi))) {
          gv = s_wv[w]; gi = wi; gp = s_wpos[w];
        }
      }
      a.out_vals[ulong(m) * ulong(a.K) + ulong(k)] = gv;
      a.out_ids[ulong(m) * ulong(a.K) + ulong(k)] = gi;
      if (gp >= 0) {
        s_v[gp] = -1e30f;
        s_i[gp] = -1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---------------------------------------------------------------------------
// 15b. House SoloSpec Metal Kernels (LoRA, Soft-Embed, Tree RoPE/KV, Tree Attn,
//      and WAR-Safe Tree KV Compaction across Paged Full-KV & SWA Ring)
// ---------------------------------------------------------------------------

// (a) Fused LoRA Up/Down Add: y[M, y_stride] += ((x @ A^T) @ B^T) * lora_scale
//     A is [rank, in_dim], B is [out_dim, rank], w_fmt: 0=F16, 1=BF16, 2=F32.
//     If z_in != nullptr, skips x @ A^T and reads precomputed z_in[M, rank].
//     Grid: ((out_dim + 7) / 8, (M + 15) / 16, 1), Block: 256 (8 simdgroups, 1 output row/sg).
struct MuseLoraUpAddArgs {
  device const float* x;
  device const uchar* a_w;
  device const uchar* b_w;
  device const float* z_in;
  device float*       y;
  int                 M;
  int                 in_dim;
  int                 out_dim;
  int                 rank;
  int                 y_stride;
  float               lora_scale;
  int                 w_fmt;
};

inline float muse_lora_load_elem(device const uchar* base, ulong idx, int w_fmt) {
  if (w_fmt == 0) return f16_to_f32(((device const ushort*)base)[idx]);
  if (w_fmt == 1) return bf16_to_f32(((device const ushort*)base)[idx]);
  return ((device const float*)base)[idx];
}

template <int kFmt>
inline float4 muse_lora_load_f4(device const uchar* base, ulong off_elems, int k4) {
  if (kFmt == 2) {
    return ((device const float4*)((device const float*)base + off_elems))[k4];
  }
  const uint2 pk = ((device const uint2*)((device const ushort*)base + off_elems))[k4];
  if (kFmt == 0) {
    return float4(as_type<half4>(pk));
  }
  return float4(bf16_to_f32(ushort(pk.x & 0xffffu)),
                bf16_to_f32(ushort(pk.x >> 16u)),
                bf16_to_f32(ushort(pk.y & 0xffffu)),
                bf16_to_f32(ushort(pk.y >> 16u)));
}

struct MuseLoraDownArgs {
  device const float* x;
  device const uchar* a_w;
  device float*       z_out;
  int                 M;
  int                 in_dim;
  int                 rank;
  int                 w_fmt;
};

template <int kFmt>
inline void muse_lora_down_vec4(
    constant MuseLoraDownArgs& a,
    int r,
    int m0,
    int m_cnt,
    uint lane) {
  const int in4 = a.in_dim >> 2;
  const ulong a_off = ulong(r) * ulong(a.in_dim);
  device const float4* xp0 = (device const float4*)(a.x + ulong(m0) * ulong(a.in_dim));
  if (m_cnt == 1) {
    float acc = 0.0f;
    for (int k4 = int(lane); k4 < in4; k4 += 32) {
      acc += dot(xp0[k4], muse_lora_load_f4<kFmt>(a.a_w, a_off, k4));
    }
    const float v = simd_sum(acc);
    if (lane == 0u) a.z_out[ulong(m0) * ulong(a.rank) + ulong(r)] = v;
    return;
  }
  if (m_cnt == 16) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    float d8 = 0.0f, d9 = 0.0f, d10 = 0.0f, d11 = 0.0f;
    float d12 = 0.0f, d13 = 0.0f, d14 = 0.0f, d15 = 0.0f;
    const ulong s4 = ulong(in4);
    for (int k4 = int(lane); k4 < in4; k4 += 32) {
      const float4 av = muse_lora_load_f4<kFmt>(a.a_w, a_off, k4);
      const ulong ko = ulong(k4);
      d0  += dot(xp0[0ul  * s4 + ko], av);
      d1  += dot(xp0[1ul  * s4 + ko], av);
      d2  += dot(xp0[2ul  * s4 + ko], av);
      d3  += dot(xp0[3ul  * s4 + ko], av);
      d4  += dot(xp0[4ul  * s4 + ko], av);
      d5  += dot(xp0[5ul  * s4 + ko], av);
      d6  += dot(xp0[6ul  * s4 + ko], av);
      d7  += dot(xp0[7ul  * s4 + ko], av);
      d8  += dot(xp0[8ul  * s4 + ko], av);
      d9  += dot(xp0[9ul  * s4 + ko], av);
      d10 += dot(xp0[10ul * s4 + ko], av);
      d11 += dot(xp0[11ul * s4 + ko], av);
      d12 += dot(xp0[12ul * s4 + ko], av);
      d13 += dot(xp0[13ul * s4 + ko], av);
      d14 += dot(xp0[14ul * s4 + ko], av);
      d15 += dot(xp0[15ul * s4 + ko], av);
    }
    const float vals[16] = {
        d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15};
#pragma unroll
    for (int lm = 0; lm < 16; ++lm) {
      const float v = simd_sum(vals[lm]);
      if (lane == 0u) a.z_out[ulong(m0 + lm) * ulong(a.rank) + ulong(r)] = v;
    }
    return;
  }
  float dot_r[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                     0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int k4 = int(lane); k4 < in4; k4 += 32) {
    const float4 av = muse_lora_load_f4<kFmt>(a.a_w, a_off, k4);
    for (int lm = 0; lm < m_cnt; ++lm) {
      dot_r[lm] += dot(xp0[ulong(lm) * ulong(in4) + ulong(k4)], av);
    }
  }
  for (int lm = 0; lm < m_cnt; ++lm) {
    const float v = simd_sum(dot_r[lm]);
    if (lane == 0u) a.z_out[ulong(m0 + lm) * ulong(a.rank) + ulong(r)] = v;
  }
}

// Stage-1 LoRA down projection: z_out[M, rank] = x[M, in_dim] @ A[rank, in_dim]^T.
// Reads A once per 16 rows (avoiding 2x A reads on M=16 SoloSpec bursts).
// Grid: ((rank + 7) / 8, (M + 15) / 16, 1), Block: 256 (8 simdgroups, 1 rank row per simdgroup).
kernel void k_muse_lora_down(
    constant MuseLoraDownArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.x) * 8 + int(sg);
  const int m0 = int(tgid.y) * 16;
  if (r >= a.rank || m0 >= a.M || a.in_dim <= 0) return;
  const int m_cnt = min(16, a.M - m0);
  if ((a.in_dim & 3) == 0) {
    if (a.w_fmt == 2) muse_lora_down_vec4<2>(a, r, m0, m_cnt, lane);
    else if (a.w_fmt == 0) muse_lora_down_vec4<0>(a, r, m0, m_cnt, lane);
    else muse_lora_down_vec4<1>(a, r, m0, m_cnt, lane);
    return;
  }
  const ulong a_off = ulong(r) * ulong(a.in_dim);
  float dot_r[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                     0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int k = int(lane); k < a.in_dim; k += 32) {
    const float av = muse_lora_load_elem(a.a_w, a_off + ulong(k), a.w_fmt);
    for (int lm = 0; lm < m_cnt; ++lm) {
      dot_r[lm] = fma(a.x[ulong(m0 + lm) * ulong(a.in_dim) + ulong(k)], av, dot_r[lm]);
    }
  }
  for (int lm = 0; lm < m_cnt; ++lm) {
    const float v = simd_sum(dot_r[lm]);
    if (lane == 0u) a.z_out[ulong(m0 + lm) * ulong(a.rank) + ulong(r)] = v;
  }
}

template <int kFmt>
inline void muse_lora_up_b_vec4_step(
    device const uchar* b_w,
    ulong b_row_off,
    threadgroup const float* sZ,
    int m_cnt,
    int r_cnt,
    uint lane,
    thread float (&acc)[16]) {
  const int lr = int(lane) << 2;
  if (lr >= r_cnt) return;
  const float4 bv = muse_lora_load_f4<kFmt>(b_w, b_row_off, int(lane));
  if (m_cnt == 1) {
    acc[0] += dot(bv, *reinterpret_cast<threadgroup const float4*>(sZ + lr));
    return;
  }
  if (m_cnt == 16) {
#pragma unroll
    for (int lm = 0; lm < 16; ++lm) {
      acc[lm] += dot(bv, *reinterpret_cast<threadgroup const float4*>(sZ + lm * 128 + lr));
    }
    return;
  }
  for (int lm = 0; lm < m_cnt; ++lm) {
    acc[lm] += dot(bv, *reinterpret_cast<threadgroup const float4*>(sZ + lm * 128 + lr));
  }
}

// Stage-2 LoRA up-projection + residual add: 1 simdgroup per output row c so B[c, r] is
// loaded 100% coalesced across all 32 lanes (uint2/float4), reading sZ[16][128] (8 KiB TG).
// Grid: ((out_dim + 7) / 8, (M + 15) / 16, 1), Block: 256 (8 simdgroups).
kernel void k_muse_lora_up_add(
    constant MuseLoraUpAddArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  if (a.M <= 0 || a.out_dim <= 0 || a.rank <= 0) return;
  const int c = int(tgid.x) * 8 + int(sg);
  const int m0 = int(tgid.y) * 16;
  if (m0 >= a.M) return;
  const int m_cnt = min(16, a.M - m0);
  const int stride_y = (a.y_stride > 0) ? a.y_stride : a.out_dim;
  const bool vec4_r = ((a.rank & 3) == 0);
  threadgroup float sZ[16 * 128];

  float acc[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                   0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int r0 = 0; r0 < a.rank; r0 += 128) {
    const int r_cnt = min(128, a.rank - r0);
    if (a.z_in != nullptr) {
      if (vec4_r) {
        const int r_cnt4 = r_cnt >> 2;
        const int tot4 = m_cnt * r_cnt4;
        for (int i = int(tid); i < tot4; i += 256) {
          const int lm = i / r_cnt4;
          const int lr4 = i - lm * r_cnt4;
          *reinterpret_cast<threadgroup float4*>(&sZ[lm * 128 + (lr4 << 2)]) =
              *reinterpret_cast<device const float4*>(
                  a.z_in + ulong(m0 + lm) * ulong(a.rank) + ulong(r0 + (lr4 << 2)));
        }
      } else {
        const int tot = m_cnt * r_cnt;
        for (int i = int(tid); i < tot; i += 256) {
          const int lm = i / r_cnt;
          const int lr = i - lm * r_cnt;
          sZ[lm * 128 + lr] = a.z_in[ulong(m0 + lm) * ulong(a.rank) + ulong(r0 + lr)];
        }
      }
    } else if (a.x != nullptr && a.a_w != nullptr) {
      for (int lr = int(sg); lr < r_cnt; lr += 8) {
        const ulong a_row_off = ulong(r0 + lr) * ulong(a.in_dim);
        for (int lm = 0; lm < m_cnt; ++lm) {
          const ulong x_row_off = ulong(m0 + lm) * ulong(a.in_dim);
          float dot_r = 0.0f;
          if ((a.in_dim & 3) == 0) {
            const int in4 = a.in_dim >> 2;
            device const float4* xp4 = (device const float4*)(a.x + x_row_off);
            if (a.w_fmt == 2) {
              for (int k4 = int(lane); k4 < in4; k4 += 32) {
                dot_r += dot(xp4[k4], muse_lora_load_f4<2>(a.a_w, a_row_off, k4));
              }
            } else if (a.w_fmt == 0) {
              for (int k4 = int(lane); k4 < in4; k4 += 32) {
                dot_r += dot(xp4[k4], muse_lora_load_f4<0>(a.a_w, a_row_off, k4));
              }
            } else {
              for (int k4 = int(lane); k4 < in4; k4 += 32) {
                dot_r += dot(xp4[k4], muse_lora_load_f4<1>(a.a_w, a_row_off, k4));
              }
            }
          } else {
            for (int k = int(lane); k < a.in_dim; k += 32) {
              dot_r = fma(a.x[x_row_off + ulong(k)],
                          muse_lora_load_elem(a.a_w, a_row_off + ulong(k), a.w_fmt),
                          dot_r);
            }
          }
          const float z_val = simd_sum(dot_r);
          if (lane == 0u) sZ[lm * 128 + lr] = z_val;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c < a.out_dim && a.b_w != nullptr) {
      const ulong b_row_off = ulong(c) * ulong(a.rank) + ulong(r0);
      if (vec4_r) {
        if (a.w_fmt == 2) {
          muse_lora_up_b_vec4_step<2>(a.b_w, b_row_off, sZ, m_cnt, r_cnt, lane, acc);
        } else if (a.w_fmt == 0) {
          muse_lora_up_b_vec4_step<0>(a.b_w, b_row_off, sZ, m_cnt, r_cnt, lane, acc);
        } else {
          muse_lora_up_b_vec4_step<1>(a.b_w, b_row_off, sZ, m_cnt, r_cnt, lane, acc);
        }
      } else {
        for (int lr = int(lane); lr < r_cnt; lr += 32) {
          const float bv = muse_lora_load_elem(a.b_w, b_row_off + ulong(lr), a.w_fmt);
          for (int lm = 0; lm < m_cnt; ++lm) {
            acc[lm] = fma(bv, sZ[lm * 128 + lr], acc[lm]);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (c < a.out_dim) {
    for (int lm = 0; lm < m_cnt; ++lm) {
      const float v = simd_sum(acc[lm]);
      if (lane == 0u) {
        a.y[ulong(m0 + lm) * ulong(stride_y) + ulong(c)] += a.lora_scale * v;
      }
    }
  }
}

// (a2) Coalesced simdgroup_half8x8 -> float8x8 WMMA LoRA Down & Up-Add (M <= 64, FP16 A/B).
//      Reads A/B weights ONCE from DRAM across all M <= 64 rows with 100% coalesced
//      uint2/uint4 loads and zero-bank-conflict padded TG SRAM (11.25 / 13.5 KiB -> 2-3 TGs/core).
//      - k_muse_lora_down_wmma:   Grid: (rank / 16, 1, 1),          Block: 256 (BN=16, BK=64)
//      - k_muse_lora_up_add_wmma: Grid: ((out_dim + 31) / 32, 1, 1), Block: 256 (BN=32, BK=64)
struct MuseLoraDownWmmaArgs {
  device const float*  x_f32;
  device const ushort* x_f16;
  device const ushort* a_f16;
  device float*        z_f32;
  int                  M;
  int                  in_dim;
  int                  rank;
};

struct MuseLoraUpAddWmmaArgs {
  device const float*  z_f32;
  device const ushort* b_f16;
  device float*        y;
  int                  y_stride;
  int                  M;
  int                  out_dim;
  int                  rank;
  float                lora_scale;
};

template <int kNBlocks, bool kAddScaled, bool kAllowX16, int kMTiles>
inline void muse_lora_wmma_impl(
    device const float*  x_f32,
    device const ushort* x_f16,
    device const ushort* w_f16,
    device float*        y,
    int                  y_stride,
    int                  M,
    int                  N,
    int                  K,
    float                scale,
    threadgroup uint4*   s_xbuf,
    threadgroup uint4*   s_wbuf,
    uint3 tgid, uint tid, uint sg) {
  constexpr int kNTile  = kNBlocks * 16;   // 16 (down) or 32 (up)
  constexpr int kBk     = 64;
  constexpr int kStride = 72;              // 144 B/row: 16B-aligned, zero 32-bank conflict
  constexpr int kNCols8 = kNTile >> 3;     // 2 (down) or 4 (up)
  constexpr int kWaveK  = 8 / kNCols8;     // 4 (down) or 2 (up)
  constexpr int kStepK  = kBk / kWaveK;    // 16 (down) or 32 (up)

  threadgroup half*  sX   = (threadgroup half*)s_xbuf;
  threadgroup half*  sW   = (threadgroup half*)s_wbuf;
  threadgroup float* sRed = (threadgroup float*)s_xbuf;

  const int n0 = int(tgid.x) * kNTile;
  const int wn = int(sg & uint(kNCols8 - 1)) * 8;
  const int wk = int(sg) / kNCols8;
  const int k_sg_off = wk * kStepK;

  simdgroup_float8x8 acc0[kMTiles];
  simdgroup_float8x8 acc1[kMTiles];
#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
    acc0[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc1[mt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const int xr = int(tid >> 4u);    // 0..15
  const int xc = int(tid & 15u);    // 0..15 (x4 cols)
  const int wr = (kNBlocks == 1) ? int(tid >> 4u) : int(tid >> 3u);
  const int wc = (kNBlocks == 1) ? int(tid & 15u) : int(tid & 7u);
  const int w_row = n0 + wr;
  const bool w_row_ok = (w_row < N);
  device const ushort* w_ptr = w_row_ok ? (w_f16 + ulong(w_row) * ulong(K)) : nullptr;

  for (int k0 = 0; k0 < K; k0 += kBk) {
    if (kNBlocks == 1) {
      const int k_col = k0 + (wc << 2);
      *((threadgroup uint2*)(sW + wr * kStride + (wc << 2))) =
          (w_row_ok && k_col < K)
              ? *((device const uint2*)(w_ptr + k_col))
              : uint2(0u);
    } else {
      const int k_col = k0 + (wc << 3);
      *((threadgroup uint4*)(sW + wr * kStride + (wc << 3))) =
          (w_row_ok && k_col < K)
              ? *((device const uint4*)(w_ptr + k_col))
              : uint4(0u);
    }

    const int x_col = k0 + (xc << 2);
    const bool x_col_ok = (x_col < K);
    if (kAllowX16 && x_f16 != nullptr) {
#pragma unroll
      for (int mt = 0; mt < kMTiles; ++mt) {
        const int m_row = mt * 16 + xr;
        *((threadgroup uint2*)(sX + m_row * kStride + (xc << 2))) = (m_row < M && x_col_ok)
            ? *((device const uint2*)(x_f16 + ulong(m_row) * ulong(K) + ulong(x_col)))
            : uint2(0u);
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < kMTiles; ++mt) {
        const int m_row = mt * 16 + xr;
        const float4 fv = (m_row < M && x_col_ok)
            ? *((device const float4*)(x_f32 + ulong(m_row) * ulong(K) + ulong(x_col)))
            : float4(0.0f);
        *((threadgroup half4*)(sX + m_row * kStride + (xc << 2))) = half4(fv);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int kk = 0; kk < kStepK; kk += 8) {
      simdgroup_half8x8 fb;
      simdgroup_load(fb, sW + wn * kStride + k_sg_off + kk, kStride, ulong2(0, 0), true);
#pragma unroll
      for (int mt = 0; mt < kMTiles; ++mt) {
        simdgroup_half8x8 fa0, fa1;
        simdgroup_load(fa0, sX + (mt * 16 + 0) * kStride + k_sg_off + kk, kStride, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + (mt * 16 + 8) * kStride + k_sg_off + kk, kStride, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc0[mt], fa0, fb, acc0[mt]);
        simdgroup_multiply_accumulate(acc1[mt], fa1, fb, acc1[mt]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  constexpr int kTileElems = 16 * kNTile;
#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
    threadgroup float* dst_wk = sRed + wk * kTileElems;
    simdgroup_store(acc0[mt], dst_wk + 0 * kNTile + wn, kNTile, ulong2(0, 0), false);
    simdgroup_store(acc1[mt], dst_wk + 8 * kNTile + wn, kNTile, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < kTileElems; idx += 256) {
      const int rr = idx / kNTile;
      const int cc = idx - rr * kNTile;
      const int m_idx = mt * 16 + rr;
      const int n_idx = n0 + cc;
      if (m_idx < M && n_idx < N) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < kWaveK; ++s) {
          sum += sRed[s * kTileElems + idx];
        }
        const ulong y_off = ulong(m_idx) * ulong(y_stride) + ulong(n_idx);
        if (kAddScaled) y[y_off] += sum * scale;
        else y[y_off] = sum;
      }
    }
    if (mt + 1 < kMTiles) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <int kNBlocks, bool kAddScaled, bool kAllowX16>
inline void muse_lora_wmma_dispatch(
    device const float*  x_f32,
    device const ushort* x_f16,
    device const ushort* w_f16,
    device float*        y,
    int                  y_stride,
    int                  M,
    int                  N,
    int                  K,
    float                scale,
    threadgroup uint4*   s_xbuf,
    threadgroup uint4*   s_wbuf,
    uint3 tgid, uint tid, uint sg) {
  if (M <= 16) {
    muse_lora_wmma_impl<kNBlocks, kAddScaled, kAllowX16, 1>(
        x_f32, x_f16, w_f16, y, y_stride, M, N, K, scale, s_xbuf, s_wbuf, tgid, tid, sg);
  } else if (M <= 32) {
    muse_lora_wmma_impl<kNBlocks, kAddScaled, kAllowX16, 2>(
        x_f32, x_f16, w_f16, y, y_stride, M, N, K, scale, s_xbuf, s_wbuf, tgid, tid, sg);
  } else if (M <= 48) {
    muse_lora_wmma_impl<kNBlocks, kAddScaled, kAllowX16, 3>(
        x_f32, x_f16, w_f16, y, y_stride, M, N, K, scale, s_xbuf, s_wbuf, tgid, tid, sg);
  } else {
    muse_lora_wmma_impl<kNBlocks, kAddScaled, kAllowX16, 4>(
        x_f32, x_f16, w_f16, y, y_stride, M, N, K, scale, s_xbuf, s_wbuf, tgid, tid, sg);
  }
}

kernel void k_muse_lora_down_wmma(
    constant MuseLoraDownWmmaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  if (a.M <= 0 || a.M > 64 || a.in_dim <= 0 || a.rank <= 0 ||
      (a.in_dim & 15) != 0 || (a.rank & 15) != 0) return;
  if (a.x_f32 == nullptr && a.x_f16 == nullptr) return;
  threadgroup uint4 s_xbuf[576];  // 64 * 72 * 2 = 9,216 B (aliases sRed[4][16][16] = 4,096 B)
  threadgroup uint4 s_wbuf[144];  // 16 * 72 * 2 = 2,304 B -> 11.25 KiB total
  muse_lora_wmma_dispatch<1, false, true>(
      a.x_f32, a.x_f16, a.a_f16, a.z_f32, a.rank, a.M, a.rank, a.in_dim, 1.0f,
      s_xbuf, s_wbuf, tgid, tid, sg);
}

kernel void k_muse_lora_up_add_wmma(
    constant MuseLoraUpAddWmmaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  if (a.M <= 0 || a.M > 64 || a.rank <= 0 || a.out_dim <= 0 ||
      (a.rank & 15) != 0 || (a.out_dim & 15) != 0) return;
  const int stride_y = (a.y_stride > 0) ? a.y_stride : a.out_dim;
  threadgroup uint4 s_xbuf[576];  // 64 * 72 * 2 = 9,216 B (aliases sRed[2][16][32] = 4,096 B)
  threadgroup uint4 s_wbuf[288];  // 32 * 72 * 2 = 4,608 B -> 13.50 KiB total
  muse_lora_wmma_dispatch<2, true, false>(
      a.z_f32, nullptr, a.b_f16, a.y, stride_y, a.M, a.out_dim, a.rank, a.lora_scale,
      s_xbuf, s_wbuf, tgid, tid, sg);
}

// High-occupancy M <= 16 specialization for LoRA Down:
// BN=8, BK=128, Block=128 (4 k_sg), Grid=(rank/8, 1, 1) -> 32 TGs at rank=256,
// 6.38 KiB TG SRAM (4 TGs/core!), ONLY 2 simdgroup_float8x8 accumulators/SG (zero spills!).
kernel void k_muse_lora_down_wmma_m16(
    constant MuseLoraDownWmmaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  if (a.M <= 0 || a.M > 16 || a.in_dim <= 0 || a.rank <= 0 ||
      (a.in_dim & 15) != 0 || (a.rank & 7) != 0) return;
  if (a.x_f32 == nullptr && a.x_f16 == nullptr) return;
  constexpr int kStride = 136;  // 272 B/row: 16B-aligned, zero 32-bank conflict
  threadgroup uint4 s_xbuf[272];  // 16 * 136 * 2 = 4,352 B (aliases sRed[4][16][8] = 2,048 B)
  threadgroup uint4 s_wbuf[136];  //  8 * 136 * 2 = 2,176 B -> 6.38 KiB total
  threadgroup half*  sX   = (threadgroup half*)s_xbuf;
  threadgroup half*  sW   = (threadgroup half*)s_wbuf;
  threadgroup float* sRed = (threadgroup float*)s_xbuf;

  const int n0 = int(tgid.x) * 8;
  const int wr = int(tid >> 4u);    // 0..7
  const int wc = int(tid & 15u);    // 0..15 (x8 halfs = 128 cols)
  const int w_row = n0 + wr;
  const bool w_row_ok = (w_row < a.rank);
  device const ushort* w_ptr = w_row_ok ? (a.a_f16 + ulong(w_row) * ulong(a.in_dim)) : nullptr;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int k_sg_off = int(sg) * 32;
  const int xr0 = int(tid >> 4u);   // 0..7
  const int xc  = int(tid & 15u);   // 0..15 (x8 cols = 128)
  for (int k0 = 0; k0 < a.in_dim; k0 += 128) {
    const int k_col = k0 + (wc << 3);
    *((threadgroup uint4*)(sW + wr * kStride + (wc << 3))) =
        (w_row_ok && k_col < a.in_dim)
            ? *((device const uint4*)(w_ptr + k_col))
            : uint4(0u);

    const int x_col = k0 + (xc << 3);
    const bool x_ok = (x_col < a.in_dim);
    if (a.x_f16 != nullptr) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int mr = p * 8 + xr0;
        *((threadgroup uint4*)(sX + mr * kStride + (xc << 3))) = (mr < a.M && x_ok)
            ? *((device const uint4*)(a.x_f16 + ulong(mr) * ulong(a.in_dim) + ulong(x_col)))
            : uint4(0u);
      }
    } else {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int mr = p * 8 + xr0;
        const bool ok = (mr < a.M && x_ok);
        device const float4* xp = ok
            ? (device const float4*)(a.x_f32 + ulong(mr) * ulong(a.in_dim) + ulong(x_col))
            : nullptr;
        const float4 f0 = ok ? xp[0] : float4(0.0f);
        const float4 f1 = ok ? xp[1] : float4(0.0f);
        threadgroup half4* dx = (threadgroup half4*)(sX + mr * kStride + (xc << 3));
        dx[0] = half4(f0);
        dx[1] = half4(f1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 fa0, fa1, fb;
      simdgroup_load(fb, sW + k_sg_off + kk, kStride, ulong2(0, 0), true);
      simdgroup_load(fa0, sX + 0 * kStride + k_sg_off + kk, kStride, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + 8 * kStride + k_sg_off + kk, kStride, ulong2(0, 0), false);
      simdgroup_multiply_accumulate(acc0, fa0, fb, acc0);
      simdgroup_multiply_accumulate(acc1, fa1, fb, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* dst_sg = sRed + int(sg) * 128;
  simdgroup_store(acc0, dst_sg, 8, ulong2(0, 0), false);
  simdgroup_store(acc1, dst_sg + 64, 8, ulong2(0, 0), false);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int rr = int(tid >> 3u);  // 0..15
  const int cc = int(tid & 7u);   // 0..7
  const int n_idx = n0 + cc;
  if (rr < a.M && n_idx < a.rank) {
    const float sum = (sRed[0 * 128 + int(tid)] + sRed[1 * 128 + int(tid)]) +
                      (sRed[2 * 128 + int(tid)] + sRed[3 * 128 + int(tid)]);
    a.z_f32[ulong(rr) * ulong(a.rank) + ulong(n_idx)] = sum;
  }
}

// High-occupancy M <= 16 specialization for LoRA Up-Add:
// BN=32, BK=64, Block=256 (4 n_sg x 2 k_sg), 8.50 KiB TG SRAM (4 TGs/core!), ONLY 2 accs/SG.
kernel void k_muse_lora_up_add_wmma_m16(
    constant MuseLoraUpAddWmmaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  if (a.M <= 0 || a.M > 16 || a.rank <= 0 || a.out_dim <= 0 ||
      (a.rank & 15) != 0 || (a.out_dim & 15) != 0) return;
  const int stride_y = (a.y_stride > 0) ? a.y_stride : a.out_dim;
  threadgroup uint4 s_xbuf[256];  // 4,096 B (16*72*2 = 2,304 B for sX; aliases sRed[2][16][32] = 4,096 B)
  threadgroup uint4 s_wbuf[288];  // 32 * 72 * 2 = 4,608 B -> 8.50 KiB total
  muse_lora_wmma_impl<2, true, false, 1>(
      a.z_f32, nullptr, a.b_f16, a.y, stride_y, a.M, a.out_dim, a.rank, a.lora_scale,
      s_xbuf, s_wbuf, tgid, tid, sg);
}

// (b) House SoloSpec Soft-Embedding + Weightless RMSNorm.
//     Supports bonus token (carry_counts[m] <= 0), SoloSpecCarryState top-K weighted sum
//     (carry_counts[m] > 0), and mask_token_id fallback (tokens[m] < 0).
//     Grid: (M, 1, 1), Block: 256.
struct MuseSoloSpecSoftEmbedArgs {
  device const uchar*  emb_w;
  device const ushort* emb_sc;
  int                  emb_sc_stride;
  device const int*    tokens;
  device const int*    carry_counts;
  device const int*    carry_toks;
  device const float*  carry_probs;
  device float*        out_h;
  device float*        out_raw;
  int                  M;
  int                  D;
  int                  fmt;           // 0 = Q8_0 SOA, 1 = BF16, 2 = F32
  int                  carry_stride;
  int                  mask_token_id;
  float                eps;
};

inline float muse_load_embed_elem(
    device const uchar*  emb_w,
    device const ushort* emb_sc,
    int                  emb_sc_stride,
    int                  fmt,
    int                  D,
    int                  tok,
    int                  c) {
  if (fmt == 0) {
    const int b = c >> 5;
    const char q = ((device const char*)emb_w)[ulong(tok) * ulong(D) + ulong(c)];
    const float d = f16_to_f32(emb_sc[ulong(tok) * ulong(emb_sc_stride) + ulong(b)]);
    return d * float(q);
  }
  if (fmt == 1) {
    device const ushort* row = (device const ushort*)emb_w + ulong(tok) * ulong(D);
    return bf16_to_f32(row[c]);
  }
  device const float* row = (device const float*)emb_w + ulong(tok) * ulong(D);
  return row[c];
}

kernel void k_muse_solospec_soft_embed(
    constant MuseSoloSpecSoftEmbedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;

  const int ck = (a.carry_counts != nullptr) ? a.carry_counts[m] : 0;
  const int tok = (a.tokens != nullptr && a.tokens[m] >= 0) ? a.tokens[m] : a.mask_token_id;
  const int c_stride = (a.carry_stride > 0) ? a.carry_stride : kMetalMaxSoloSpecCarryK;

  threadgroup float s_wave[8];
  float ss = 0.0f;
  device float* dst_h = a.out_h + ulong(m) * ulong(a.D);
  device float* dst_r = (a.out_raw != nullptr) ? (a.out_raw + ulong(m) * ulong(a.D)) : nullptr;

  for (int c = int(tid); c < a.D; c += 256) {
    float val = 0.0f;
    if (ck > 0 && a.carry_toks != nullptr && a.carry_probs != nullptr) {
      const ulong base = ulong(m) * ulong(c_stride);
      for (int k = 0; k < ck; ++k) {
        const float p = a.carry_probs[base + ulong(k)];
        const int ctok = a.carry_toks[base + ulong(k)];
        if (p > 0.0f && ctok >= 0) {
          val = fma(p, muse_load_embed_elem(a.emb_w, a.emb_sc, a.emb_sc_stride, a.fmt, a.D, ctok, c), val);
        }
      }
    } else if (tok >= 0) {
      val = muse_load_embed_elem(a.emb_w, a.emb_sc, a.emb_sc_stride, a.fmt, a.D, tok, c);
    }
    dst_h[c] = val;
    if (dst_r != nullptr) dst_r[c] = val;
    ss = fma(val, val, ss);
  }
  const float tot = metal_tg_sum256(ss, s_wave, lane, sg);
  const float inv = rsqrt(tot / float(a.D) + a.eps);
  for (int c = int(tid); c < a.D; c += 256) {
    dst_h[c] *= inv;
  }
}

// (c) Tree-Mode QK-Norm + NeoX RoPE/NoPE + KV Write (FP16 & TQ4).
//     Decouples logical RoPE position (rope_pos[m]) from physical KV write slot
//     (kv_write_pos[m], or base_pos + m) while resolving SWA ring and Metal ptbl.
//     Grid: (n_heads + n_kv, M, 1), Block: 64 (FP16) / 32 (TQ4).
struct MuseQkNormRopeKvTreeArgs {
  device float*        qkvg;
  device ushort*       k_cache_single;
  device ushort*       v_cache_single;
  device const ulong*  slot_k_ptrs;
  device const ulong*  slot_v_ptrs;
  device const int*    rope_pos;
  device const int*    kv_write_pos;
  device const int*    dev_base_pos;
  int                  pos0;
  int                  M;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  swa_ring_cap;
  float                rope_theta;
  float                qk_eps;
  float                qk_scale_factor;
  int                  full_page_toks;
};

kernel void k_muse_qk_norm_rope_kv_write_tree(
    constant MuseQkNormRopeKvTreeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int h_idx = int(tgid.x);
  const int m = int(tgid.y);
  if (m >= a.M || h_idx >= a.n_heads + a.n_kv) return;

  const int base_pos = (a.dev_base_pos != nullptr) ? a.dev_base_pos[0] : a.pos0;
  const int rpos = (a.rope_pos != nullptr) ? a.rope_pos[m] : (base_pos + m);
  const int wpos = (a.kv_write_pos != nullptr) ? a.kv_write_pos[m] : (base_pos + m);

  const int half_hd = a.head_dim >> 1;
  const int qdim = a.n_heads * a.head_dim;
  const int kvdim = a.n_kv * a.head_dim;
  const int stride = 2 * qdim + 2 * kvdim;
  device float* row = a.qkvg + ulong(m) * ulong(stride);

  const bool is_q = (h_idx < a.n_heads);
  const int kh = is_q ? h_idx : (h_idx - a.n_heads);
  device float* vec = is_q ? (row + ulong(kh) * ulong(a.head_dim))
                           : (row + ulong(2 * qdim) + ulong(kh) * ulong(a.head_dim));

  threadgroup float s_sum[2];
  float ss = 0.0f;
  for (int d = int(tid); d < half_hd; d += 64) {
    const float x0 = vec[d];
    const float x1 = vec[d + half_hd];
    ss = fma(x0, x0, fma(x1, x1, ss));
  }
  ss = simd_sum(ss);
  if (lane == 0u) s_sum[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = rsqrt((s_sum[0] + s_sum[1]) / float(a.head_dim) + a.qk_eps);
  const float mult = is_q ? (inv * a.qk_scale_factor) : inv;

  device ushort* kdst = nullptr;
  device ushort* vdst = nullptr;
  device const float* vsrc = nullptr;
  if (!is_q) {
    device ushort* kc = (a.slot_k_ptrs != nullptr)
                            ? (device ushort*)a.slot_k_ptrs[m]
                            : a.k_cache_single;
    device ushort* vc = (a.slot_v_ptrs != nullptr)
                            ? (device ushort*)a.slot_v_ptrs[m]
                            : a.v_cache_single;
    kdst = muse_kv_row_rw(kc, wpos, kvdim, a.swa_ring_cap, a.full_page_toks) + ulong(kh) * ulong(a.head_dim);
    vdst = muse_kv_row_rw(vc, wpos, kvdim, a.swa_ring_cap, a.full_page_toks) + ulong(kh) * ulong(a.head_dim);
    vsrc = row + ulong(2 * qdim + kvdim) + ulong(kh) * ulong(a.head_dim);
  }

  for (int d = int(tid); d < half_hd; d += 64) {
    float y0 = vec[d] * mult;
    float y1 = vec[d + half_hd] * mult;
    if (a.rope_theta > 0.0f) {
      const float exp_val = float(2 * d) / float(a.head_dim);
      const float freq = float(rpos) * powr(a.rope_theta, -exp_val);
      float c_val = 0.0f;
      const float s_val = sincos(freq, c_val);
      const float r0 = y0 * c_val - y1 * s_val;
      const float r1 = y1 * c_val + y0 * s_val;
      y0 = r0;
      y1 = r1;
    }
    if (is_q) {
      vec[d] = y0;
      vec[d + half_hd] = y1;
    } else {
      kdst[d] = f32_to_f16(y0);
      kdst[d + half_hd] = f32_to_f16(y1);
      vdst[d] = f32_to_f16(vsrc[d]);
      vdst[d + half_hd] = f32_to_f16(vsrc[d + half_hd]);
    }
  }
}

struct MuseQkNormRopeKvTreeTq4Args {
  device float*        qkvg;
  device uchar*        k_cache_single;
  device uchar*        v_cache_single;
  device const ulong*  slot_k_ptrs;
  device const ulong*  slot_v_ptrs;
  device const int*    rope_pos;
  device const int*    kv_write_pos;
  device const int*    dev_base_pos;
  int                  pos0;
  int                  M;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  swa_ring_cap;
  int                  tq4_row_bytes;
  float                rope_theta;
  float                qk_eps;
  float                qk_scale_factor;
  int                  full_page_toks;
  int                  salt_layer;
};

template <bool kIsKTq8>
inline void muse_qk_norm_rope_kv_write_tree_tq_core(
    constant MuseQkNormRopeKvTreeTq4Args& a,
    uint3 tgid,
    uint  lane) {
  const int h_idx = int(tgid.x);
  const int m = int(tgid.y);
  if (m >= a.M || h_idx >= a.n_heads + a.n_kv || a.head_dim != 128) return;

  const int base_pos = (a.dev_base_pos != nullptr) ? a.dev_base_pos[0] : a.pos0;
  const int rpos = (a.rope_pos != nullptr) ? a.rope_pos[m] : (base_pos + m);
  const int wpos = (a.kv_write_pos != nullptr) ? a.kv_write_pos[m] : (base_pos + m);

  const int d4 = int(lane) << 2;
  const int qdim = a.n_heads * 128;
  const int kvdim = a.n_kv * 128;
  const int stride = 2 * qdim + 2 * kvdim;
  device float* row = a.qkvg + ulong(m) * ulong(stride);

  const bool is_q = (h_idx < a.n_heads);
  const int kh = is_q ? h_idx : (h_idx - a.n_heads);
  const int G = a.n_heads / a.n_kv;
  const uint salt = tq_fwht_kv_salt(a.salt_layer, is_q ? (kh / G) : kh);
  device float* vec = is_q ? (row + ulong(kh) * 128ul)
                           : (row + ulong(2 * qdim) + ulong(kh) * 128ul);

  float4 v = float4(vec[d4 + 0], vec[d4 + 1], vec[d4 + 2], vec[d4 + 3]);
  const float ss = simd_sum(dot(v, v));
  const float inv = rsqrt(ss * (1.0f / 128.0f) + a.qk_eps) * (is_q ? a.qk_scale_factor : 1.0f);
  v *= inv;

  if (a.rope_theta > 0.0f) {
    const float px = simd_shuffle_xor(v.x, ushort(16));
    const float py = simd_shuffle_xor(v.y, ushort(16));
    const float pz = simd_shuffle_xor(v.z, ushort(16));
    const float pw = simd_shuffle_xor(v.w, ushort(16));
    const bool is_hi = (lane >= 16u);
    const int d_pair0 = int(lane & 15u) << 2;
    float r[4];
    float sv[4] = {v.x, v.y, v.z, v.w};
    float pv[4] = {px, py, pz, pw};
    for (int j = 0; j < 4; ++j) {
      const float freq = float(rpos) * powr(a.rope_theta, -float(2 * (d_pair0 + j)) * (1.0f / 128.0f));
      float c_val = 0.0f;
      const float s_val = sincos(freq, c_val);
      r[j] = is_hi ? (sv[j] * c_val + pv[j] * s_val) : (sv[j] * c_val - pv[j] * s_val);
    }
    v = float4(r[0], r[1], r[2], r[3]);
  }

  tq_fwht128_simd32(v, lane, false, salt);
  if (is_q) {
    vec[d4 + 0] = v.x; vec[d4 + 1] = v.y; vec[d4 + 2] = v.z; vec[d4 + 3] = v.w;
    return;
  }

  device const float* vsrc = row + ulong(2 * qdim + kvdim) + ulong(kh) * 128ul;
  float4 vv = float4(vsrc[d4 + 0], vsrc[d4 + 1], vsrc[d4 + 2], vsrc[d4 + 3]);
  tq_fwht128_simd32(vv, lane, false, salt);

  device uchar* kc = (a.slot_k_ptrs != nullptr)
                         ? (device uchar*)a.slot_k_ptrs[m]
                         : a.k_cache_single;
  device uchar* vc = (a.slot_v_ptrs != nullptr)
                         ? (device uchar*)a.slot_v_ptrs[m]
                         : a.v_cache_single;
  const int k_rb = kIsKTq8 ? muse_tq8_row_bytes(a.n_kv) : a.tq4_row_bytes;
  device uchar* krow = muse_kv_row_rw_bytes(kc, wpos, k_rb, a.swa_ring_cap, a.full_page_toks);
  device uchar* vrow = muse_kv_row_rw_bytes(vc, wpos, a.tq4_row_bytes, a.swa_ring_cap, a.full_page_toks);
  if (kIsKTq8) {
    uint k_pk4 = 0u;
    ushort k_sc = 0u;
    muse_quant_tq8_simd32(v, k_pk4, k_sc);
    ((device uint*)(krow + ulong(kh) * 128ul))[lane] = k_pk4;
    if (lane == 0u) {
      *((device ushort*)(krow + ulong(a.n_kv) * 128ul + ulong(kh) * 2ul)) = k_sc;
    }
  } else {
    ushort k_pk = 0u, k_sc = 0u;
    muse_quant_tq4_simd32(v, true, k_pk, k_sc);
    ((device ushort*)(krow + ulong(kh) * 64ul))[lane] = k_pk;
    if (lane == 0u) {
      *((device ushort*)(krow + ulong(a.n_kv) * 64ul + ulong(kh) * 2ul)) = k_sc;
    }
  }
  ushort v_pk = 0u, v_sc = 0u;
  muse_quant_tq4_simd32(vv, false, v_pk, v_sc);
  ((device ushort*)(vrow + ulong(kh) * 64ul))[lane] = v_pk;
  if (lane == 0u) {
    *((device ushort*)(vrow + ulong(a.n_kv) * 64ul + ulong(kh) * 2ul)) = v_sc;
  }
}

kernel void k_muse_qk_norm_rope_kv_write_tree_tq4(
    constant MuseQkNormRopeKvTreeTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  muse_qk_norm_rope_kv_write_tree_tq_core<false>(a, tgid, lane);
}

kernel void k_muse_qk_norm_rope_kv_write_tree_tq8k(
    constant MuseQkNormRopeKvTreeTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  muse_qk_norm_rope_kv_write_tree_tq_core<true>(a, tgid, lane);
}

// (d) Tree-Masked & Bidirectional-Block 16:1 GQA Attention (Single-Pass & Split-K, FP16 & TQ4).
//     Attends causally over prefix [prefix_start .. base_pos - 1] and over [base_pos .. base_pos + M - 1]
//     testing either (ancestry_mask[m] & (1u << j)) != 0 (bidir_block == 0) or all j (bidir_block != 0).
//     Resolves SWA ring (t % swa_ring_cap) and Metal paged Full-KV (ptbl[t / full_page_toks]).
struct MuseGqaTreeAttnArgs {
  device const float*  qkvg;
  device const ushort* k_cache_single;
  device const ushort* v_cache_single;
  device const ulong*  slot_k_ptrs;
  device const ulong*  slot_v_ptrs;
  device const int*    rope_pos;
  device const uint*   ancestry_mask;
  device const int*    dev_base_pos;
  device float*        out_f32;
  device ushort*       out_f16;
  device ushort*       out_bf16;
  int                  base_pos;
  int                  M;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  swa_window;
  int                  swa_ring_cap;
  int                  full_page_toks;
  int                  bidir_block;
};

struct MuseGqaTreeAttnTq4Args {
  device const float*  qkvg;
  device const uchar*  k_cache_single;
  device const uchar*  v_cache_single;
  device const ulong*  slot_k_ptrs;
  device const ulong*  slot_v_ptrs;
  device const int*    rope_pos;
  device const uint*   ancestry_mask;
  device const int*    dev_base_pos;
  device float*        out_f32;
  device ushort*       out_f16;
  device ushort*       out_bf16;
  int                  base_pos;
  int                  M;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  swa_window;
  int                  swa_ring_cap;
  int                  tq4_row_bytes;
  int                  full_page_toks;
  int                  bidir_block;
  int                  salt_layer;
};

struct MuseGqaFlashSplitTreeArgs {
  device const float*  qkvg;
  device const ushort* k_cache_single;
  device const ushort* v_cache_single;
  device const ulong*  slot_k_ptrs;
  device const ulong*  slot_v_ptrs;
  device const int*    rope_pos;
  device const uint*   ancestry_mask;
  device const int*    dev_base_pos;
  device const int*    dev_n_splits;
  device float*        o_part;
  device float*        m_part;
  device float*        l_part;
  int                  base_pos;
  int                  M;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  swa_window;
  int                  swa_ring_cap;
  int                  n_splits;
  int                  full_page_toks;
  int                  bidir_block;
};

struct MuseGqaFlashSplitTreeTq4Args {
  device const float*  qkvg;
  device const uchar*  k_cache_single;
  device const uchar*  v_cache_single;
  device const ulong*  slot_k_ptrs;
  device const ulong*  slot_v_ptrs;
  device const int*    rope_pos;
  device const uint*   ancestry_mask;
  device const int*    dev_base_pos;
  device const int*    dev_n_splits;
  device float*        o_part;
  device float*        m_part;
  device float*        l_part;
  int                  base_pos;
  int                  M;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  swa_window;
  int                  swa_ring_cap;
  int                  tq4_row_bytes;
  int                  n_splits;
  int                  full_page_toks;
  int                  bidir_block;
  int                  salt_layer;
};

template <bool kIsTq4, bool kIsSplit, bool kIsKTq8 = false>
inline void muse_gqa16_tree_attn_core(
    device const float*  qkvg,
    device const uchar*  kc_raw,
    device const uchar*  vc_raw,
    device const int*    rope_pos,
    device const uint*   ancestry_mask,
    device const int*    dev_base_pos,
    device const int*    dev_n_splits,
    device float*        out_f32,
    device ushort*       out_f16,
    device ushort*       out_bf16,
    device float*        o_part,
    device float*        m_part,
    device float*        l_part,
    int                  base_pos_scalar,
    int                  M,
    int                  n_heads,
    int                  n_kv,
    int                  head_dim,
    int                  swa_window,
    int                  swa_ring_cap,
    int                  tq4_row_bytes,
    int                  n_splits,
    int                  full_page_toks,
    int                  bidir_block,
    bool                 is_batched,
    threadgroup half     (&sK)[16][128],
    threadgroup half     (&sV)[16][128],
    int                  kvh,
    int                  m,
    int                  split_id,
    uint                 tid,
    uint                 lane,
    uint                 sg,
    int                  salt_layer = -1) {
  const int G = n_heads / n_kv;
  const int q_base = kvh * G;
  const int base_pos = (dev_base_pos != nullptr) ? dev_base_pos[0] : base_pos_scalar;
  const int q_lpos = (rope_pos != nullptr) ? rope_pos[m] : (base_pos + m);
  const int prefix_start = (swa_window > 0 && q_lpos + 1 > swa_window) ? max(0, q_lpos + 1 - swa_window) : 0;
  const bool batched_bidir = (is_batched && bidir_block != 0 && ancestry_mask != nullptr);
  const int prefix_end = batched_bidir ? int(ancestry_mask[m]) : (is_batched ? (q_lpos + 1) : base_pos);
  const int n_prefix = max(0, prefix_end - prefix_start);
  const int total_k = is_batched ? n_prefix : (n_prefix + M);

  int s_lo = 0;
  int range_len = total_k;
  if (kIsSplit) {
    const int active_splits = clamp((dev_n_splits != nullptr) ? dev_n_splits[0] : n_splits, 1, n_splits);
    if (split_id >= active_splits) {
      if (int(tid) < G) {
        const ulong ml_idx =
            (ulong(m) * ulong(n_heads) + ulong(q_base + int(tid))) * ulong(n_splits) + ulong(split_id);
        m_part[ml_idx] = -1e30f;
        l_part[ml_idx] = 0.0f;
      }
      return;
    }
    const int chunk = (total_k + active_splits - 1) / active_splits;
    s_lo = split_id * chunk;
    const int s_hi = min(total_k, s_lo + chunk);
    range_len = s_hi - s_lo;
    if (range_len <= 0) {
      if (int(tid) < G) {
        const ulong ml_idx =
            (ulong(m) * ulong(n_heads) + ulong(q_base + int(tid))) * ulong(n_splits) + ulong(split_id);
        m_part[ml_idx] = -1e30f;
        l_part[ml_idx] = 0.0f;
      }
      return;
    }
  }

  const int qdim = n_heads * 128;
  const int kvdim = n_kv * 128;
  const int stride = 2 * qdim + 2 * kvdim;
  device const float* row = qkvg + ulong(m) * ulong(stride);
  device const float* q_ptr = row + ulong(q_base) * 128ul;
  device const float* g_ptr = row + ulong(qdim) + ulong(q_base) * 128ul;

  const float scale = rsqrt(128.0f);
  const int d4 = int(lane) << 2;
  const int gh0 = int(sg) * 4;
  const ulong sc_off = ulong(n_kv) * 64ul + ulong(kvh) * 2ul;
  const int k_rb = kIsKTq8 ? muse_tq8_row_bytes(n_kv) : tq4_row_bytes;
  const ulong k_sc_off = ulong(n_kv) * 128ul + ulong(kvh) * 2ul;
  const uint salt = tq_fwht_kv_salt(salt_layer, kvh);
  const uint mask = (ancestry_mask != nullptr) ? ancestry_mask[m] : 0u;

  float4 qv[4];
  float4 ov[4];
  float run_max[4];
  float run_sum[4];
  for (int h = 0; h < 4; ++h) {
    const int gh = gh0 + h;
    if (gh < G) {
      device const float* qp = q_ptr + ulong(gh) * 128ul + ulong(d4);
      qv[h] = float4(qp[0], qp[1], qp[2], qp[3]) * scale;
    } else {
      qv[h] = float4(0.0f);
    }
    ov[h] = float4(0.0f);
    run_max[h] = -1e30f;
    run_sum[h] = 0.0f;
  }

  for (int tb = 0; tb < range_len; tb += 16) {
    const int t_cnt = min(16, range_len - tb);
    if (!kIsTq4) {
      for (int idx = int(tid); idx < t_cnt * 32; idx += 128) {
        const int ti = idx >> 5;
        const int col4 = (idx & 31) << 2;
        const int t_idx = s_lo + tb + ti;
        const int t_abs = (t_idx < n_prefix) ? (prefix_start + t_idx) : (base_pos + (t_idx - n_prefix));
        device const ushort* kr =
            muse_kv_row_ro((device const ushort*)kc_raw, t_abs, kvdim, swa_ring_cap, full_page_toks) +
            ulong(kvh) * 128ul + ulong(col4);
        device const ushort* vr =
            muse_kv_row_ro((device const ushort*)vc_raw, t_abs, kvdim, swa_ring_cap, full_page_toks) +
            ulong(kvh) * 128ul + ulong(col4);
        for (int j = 0; j < 4; ++j) {
          sK[ti][col4 + j] = as_type<half>(kr[j]);
          sV[ti][col4 + j] = as_type<half>(vr[j]);
        }
      }
    } else {
      for (int idx = int(tid); idx < t_cnt * 16; idx += 128) {
        const int ti = idx >> 4;
        const int w8 = idx & 15;
        const int d8 = w8 << 3;
        const int t_idx = s_lo + tb + ti;
        const int t_abs = (t_idx < n_prefix) ? (prefix_start + t_idx) : (base_pos + (t_idx - n_prefix));
        device const uchar* kr =
            muse_kv_row_ro_bytes(kc_raw, t_abs, k_rb, swa_ring_cap, full_page_toks);
        device const uchar* vr =
            muse_kv_row_ro_bytes(vc_raw, t_abs, tq4_row_bytes, swa_ring_cap, full_page_toks);
        if (kIsKTq8) {
          const uint2 kpk = *reinterpret_cast<device const uint2*>(kr + ulong(kvh) * 128ul + ulong(w8) * 8ul);
          const half ksc = as_type<half>(*reinterpret_cast<device const ushort*>(kr + k_sc_off));
          *reinterpret_cast<threadgroup half4*>(&sK[ti][d8 + 0]) = tq_tq8_unpack_h4(kpk.x, ksc);
          *reinterpret_cast<threadgroup half4*>(&sK[ti][d8 + 4]) = tq_tq8_unpack_h4(kpk.y, ksc);
        } else {
          const uint kpk = *reinterpret_cast<device const uint*>(kr + ulong(kvh) * 64ul + ulong(w8) * 4ul);
          const float ksc = f16_to_f32(*reinterpret_cast<device const ushort*>(kr + sc_off));
          for (int j = 0; j < 8; ++j) {
            sK[ti][d8 + j] = half(tq_tq4_centroid((kpk >> uint(j * 4)) & 15u) * ksc);
          }
        }
        const uint vpk = *reinterpret_cast<device const uint*>(vr + ulong(kvh) * 64ul + ulong(w8) * 4ul);
        const float vsc = f16_to_f32(*reinterpret_cast<device const ushort*>(vr + sc_off));
        for (int j = 0; j < 8; ++j) {
          sV[ti][d8 + j] = half(tq_tq4_centroid((vpk >> uint(j * 4)) & 15u) * vsc);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ti = 0; ti < t_cnt; ++ti) {
      const int t_idx = s_lo + tb + ti;
      bool valid = true;
      if (t_idx >= n_prefix) {
        const int j = t_idx - n_prefix;
        if (bidir_block == 0) {
          const bool mask_ok = (ancestry_mask != nullptr)
                                   ? (j < 32 && ((mask >> uint(j)) & 1u) != 0u)
                                   : (j <= m);
          const int k_lpos = (rope_pos != nullptr) ? rope_pos[j] : (base_pos + j);
          const bool swa_ok = (swa_window <= 0) || ((q_lpos - k_lpos) < swa_window);
          valid = mask_ok && swa_ok;
        }
      }
      const float4 kv = float4(float(sK[ti][d4 + 0]), float(sK[ti][d4 + 1]),
                               float(sK[ti][d4 + 2]), float(sK[ti][d4 + 3]));
      const float4 vv = float4(float(sV[ti][d4 + 0]), float(sV[ti][d4 + 1]),
                               float(sV[ti][d4 + 2]), float(sV[ti][d4 + 3]));
      for (int h = 0; h < 4; ++h) {
        if (gh0 + h < G) {
          const float score = simd_sum(dot(qv[h], kv));
          if (valid) {
            const float new_max = max(run_max[h], score);
            const float alpha = (run_sum[h] > 0.0f) ? exp(run_max[h] - new_max) : 0.0f;
            const float p = exp(score - new_max);
            run_sum[h] = run_sum[h] * alpha + p;
            run_max[h] = new_max;
            ov[h] = ov[h] * alpha + p * vv;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (kIsSplit) {
    for (int h = 0; h < 4; ++h) {
      const int gh = gh0 + h;
      if (gh < G) {
        const ulong ml_idx =
            (ulong(m) * ulong(n_heads) + ulong(q_base + gh)) * ulong(n_splits) + ulong(split_id);
        const ulong o_base = ml_idx * 128ul + ulong(d4);
        o_part[o_base + 0] = ov[h].x;
        o_part[o_base + 1] = ov[h].y;
        o_part[o_base + 2] = ov[h].z;
        o_part[o_base + 3] = ov[h].w;
        if (lane == 0u) {
          m_part[ml_idx] = run_max[h];
          l_part[ml_idx] = run_sum[h];
        }
      }
    }
    return;
  }

  device float* om = out_f32 + ulong(m) * ulong(qdim) + ulong(q_base) * 128ul;
  device ushort* of = (out_f16 != nullptr) ? (out_f16 + ulong(m) * ulong(qdim) + ulong(q_base) * 128ul) : nullptr;
  device ushort* ob = (out_bf16 != nullptr) ? (out_bf16 + ulong(m) * ulong(qdim) + ulong(q_base) * 128ul) : nullptr;
  for (int h = 0; h < 4; ++h) {
    const int gh = gh0 + h;
    if (gh < G) {
      const float inv_l = (run_sum[h] > 0.0f) ? (1.0f / run_sum[h]) : 0.0f;
      float4 res = ov[h] * inv_l;
      if (kIsTq4) {
        tq_fwht128_simd32(res, lane, true, salt);
      }
      const ulong base_i = ulong(gh) * 128ul + ulong(d4);
      const float r0 = res.x * muse_sigmoid(g_ptr[base_i + 0]);
      const float r1 = res.y * muse_sigmoid(g_ptr[base_i + 1]);
      const float r2 = res.z * muse_sigmoid(g_ptr[base_i + 2]);
      const float r3 = res.w * muse_sigmoid(g_ptr[base_i + 3]);
      om[base_i + 0] = r0; om[base_i + 1] = r1; om[base_i + 2] = r2; om[base_i + 3] = r3;
      if (of != nullptr) {
        of[base_i + 0] = f32_to_f16(r0); of[base_i + 1] = f32_to_f16(r1);
        of[base_i + 2] = f32_to_f16(r2); of[base_i + 3] = f32_to_f16(r3);
      }
      if (ob != nullptr) {
        ob[base_i + 0] = f32_to_bf16(r0); ob[base_i + 1] = f32_to_bf16(r1);
        ob[base_i + 2] = f32_to_bf16(r2); ob[base_i + 3] = f32_to_bf16(r3);
      }
    }
  }
}

// Grid: (n_kv, M, 1), Block: 128.
kernel void k_muse_gqa16_tree_attn_gate(
    constant MuseGqaTreeAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int kvh = int(tgid.x);
  const int m = int(tgid.y);
  if (kvh >= a.n_kv || m >= a.M || a.head_dim != 128) return;
  device const uchar* kc = (a.slot_k_ptrs != nullptr)
                               ? (device const uchar*)a.slot_k_ptrs[m]
                               : (device const uchar*)a.k_cache_single;
  device const uchar* vc = (a.slot_v_ptrs != nullptr)
                               ? (device const uchar*)a.slot_v_ptrs[m]
                               : (device const uchar*)a.v_cache_single;
  threadgroup half sK[16][128];
  threadgroup half sV[16][128];
  muse_gqa16_tree_attn_core<false, false>(
      a.qkvg, kc, vc, a.rope_pos, a.ancestry_mask, a.dev_base_pos, nullptr,
      a.out_f32, a.out_f16, a.out_bf16, nullptr, nullptr, nullptr,
      a.base_pos, a.M, a.n_heads, a.n_kv, a.head_dim,
      a.swa_window, a.swa_ring_cap, 0, 1, a.full_page_toks, a.bidir_block,
      a.slot_k_ptrs != nullptr,
      sK, sV, kvh, m, 0, tid, lane, sg);
}

// Grid: (n_kv, M, 1), Block: 128.
kernel void k_muse_gqa16_tree_attn_gate_tq4(
    constant MuseGqaTreeAttnTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int kvh = int(tgid.x);
  const int m = int(tgid.y);
  if (kvh >= a.n_kv || m >= a.M || a.head_dim != 128) return;
  device const uchar* kc = (a.slot_k_ptrs != nullptr)
                               ? (device const uchar*)a.slot_k_ptrs[m]
                               : a.k_cache_single;
  device const uchar* vc = (a.slot_v_ptrs != nullptr)
                               ? (device const uchar*)a.slot_v_ptrs[m]
                               : a.v_cache_single;
  threadgroup half sK[16][128];
  threadgroup half sV[16][128];
  muse_gqa16_tree_attn_core<true, false, false>(
      a.qkvg, kc, vc, a.rope_pos, a.ancestry_mask, a.dev_base_pos, nullptr,
      a.out_f32, a.out_f16, a.out_bf16, nullptr, nullptr, nullptr,
      a.base_pos, a.M, a.n_heads, a.n_kv, a.head_dim,
      a.swa_window, a.swa_ring_cap, a.tq4_row_bytes, 1, a.full_page_toks, a.bidir_block,
      a.slot_k_ptrs != nullptr,
      sK, sV, kvh, m, 0, tid, lane, sg, a.salt_layer);
}

// Grid: (n_kv, M, 1), Block: 128.
kernel void k_muse_gqa16_tree_attn_gate_tq8k(
    constant MuseGqaTreeAttnTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int kvh = int(tgid.x);
  const int m = int(tgid.y);
  if (kvh >= a.n_kv || m >= a.M || a.head_dim != 128) return;
  device const uchar* kc = (a.slot_k_ptrs != nullptr)
                               ? (device const uchar*)a.slot_k_ptrs[m]
                               : a.k_cache_single;
  device const uchar* vc = (a.slot_v_ptrs != nullptr)
                               ? (device const uchar*)a.slot_v_ptrs[m]
                               : a.v_cache_single;
  threadgroup half sK[16][128];
  threadgroup half sV[16][128];
  muse_gqa16_tree_attn_core<true, false, true>(
      a.qkvg, kc, vc, a.rope_pos, a.ancestry_mask, a.dev_base_pos, nullptr,
      a.out_f32, a.out_f16, a.out_bf16, nullptr, nullptr, nullptr,
      a.base_pos, a.M, a.n_heads, a.n_kv, a.head_dim,
      a.swa_window, a.swa_ring_cap, a.tq4_row_bytes, 1, a.full_page_toks, a.bidir_block,
      a.slot_k_ptrs != nullptr,
      sK, sV, kvh, m, 0, tid, lane, sg, a.salt_layer);
}

// Grid: (n_kv, M, n_splits), Block: 128. Feeds into k_muse_gqa16_flash_reduce_gate[_meta]!
kernel void k_muse_gqa16_flash_split_tree(
    constant MuseGqaFlashSplitTreeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int kvh = int(tgid.x);
  const int m = int(tgid.y);
  const int split_id = int(tgid.z);
  if (kvh >= a.n_kv || m >= a.M || split_id >= a.n_splits || a.head_dim != 128) return;
  device const uchar* kc = (a.slot_k_ptrs != nullptr)
                               ? (device const uchar*)a.slot_k_ptrs[m]
                               : (device const uchar*)a.k_cache_single;
  device const uchar* vc = (a.slot_v_ptrs != nullptr)
                               ? (device const uchar*)a.slot_v_ptrs[m]
                               : (device const uchar*)a.v_cache_single;
  threadgroup half sK[16][128];
  threadgroup half sV[16][128];
  muse_gqa16_tree_attn_core<false, true>(
      a.qkvg, kc, vc, a.rope_pos, a.ancestry_mask, a.dev_base_pos, a.dev_n_splits,
      nullptr, nullptr, nullptr, a.o_part, a.m_part, a.l_part,
      a.base_pos, a.M, a.n_heads, a.n_kv, a.head_dim,
      a.swa_window, a.swa_ring_cap, 0, a.n_splits, a.full_page_toks, a.bidir_block,
      a.slot_k_ptrs != nullptr,
      sK, sV, kvh, m, split_id, tid, lane, sg);
}

// Grid: (n_kv, M, n_splits), Block: 128. Feeds into k_muse_gqa16_flash_reduce_gate[_meta]!
kernel void k_muse_gqa16_flash_split_tree_tq4(
    constant MuseGqaFlashSplitTreeTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int kvh = int(tgid.x);
  const int m = int(tgid.y);
  const int split_id = int(tgid.z);
  if (kvh >= a.n_kv || m >= a.M || split_id >= a.n_splits || a.head_dim != 128) return;
  device const uchar* kc = (a.slot_k_ptrs != nullptr)
                               ? (device const uchar*)a.slot_k_ptrs[m]
                               : a.k_cache_single;
  device const uchar* vc = (a.slot_v_ptrs != nullptr)
                               ? (device const uchar*)a.slot_v_ptrs[m]
                               : a.v_cache_single;
  threadgroup half sK[16][128];
  threadgroup half sV[16][128];
  muse_gqa16_tree_attn_core<true, true, false>(
      a.qkvg, kc, vc, a.rope_pos, a.ancestry_mask, a.dev_base_pos, a.dev_n_splits,
      nullptr, nullptr, nullptr, a.o_part, a.m_part, a.l_part,
      a.base_pos, a.M, a.n_heads, a.n_kv, a.head_dim,
      a.swa_window, a.swa_ring_cap, a.tq4_row_bytes, a.n_splits, a.full_page_toks, a.bidir_block,
      a.slot_k_ptrs != nullptr,
      sK, sV, kvh, m, split_id, tid, lane, sg, a.salt_layer);
}

// Grid: (n_kv, M, n_splits), Block: 128. Feeds into k_muse_gqa16_flash_reduce_gate[_meta]!
kernel void k_muse_gqa16_flash_split_tree_tq8k(
    constant MuseGqaFlashSplitTreeTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int kvh = int(tgid.x);
  const int m = int(tgid.y);
  const int split_id = int(tgid.z);
  if (kvh >= a.n_kv || m >= a.M || split_id >= a.n_splits || a.head_dim != 128) return;
  device const uchar* kc = (a.slot_k_ptrs != nullptr)
                               ? (device const uchar*)a.slot_k_ptrs[m]
                               : a.k_cache_single;
  device const uchar* vc = (a.slot_v_ptrs != nullptr)
                               ? (device const uchar*)a.slot_v_ptrs[m]
                               : a.v_cache_single;
  threadgroup half sK[16][128];
  threadgroup half sV[16][128];
  muse_gqa16_tree_attn_core<true, true, true>(
      a.qkvg, kc, vc, a.rope_pos, a.ancestry_mask, a.dev_base_pos, a.dev_n_splits,
      nullptr, nullptr, nullptr, a.o_part, a.m_part, a.l_part,
      a.base_pos, a.M, a.n_heads, a.n_kv, a.head_dim,
      a.swa_window, a.swa_ring_cap, a.tq4_row_bytes, a.n_splits, a.full_page_toks, a.bidir_block,
      a.slot_k_ptrs != nullptr,
      sK, sV, kvh, m, split_id, tid, lane, sg, a.salt_layer);
}

// (e) WAR-Safe GPU KV Tree Compaction (FP16 & TQ4).
//     Stages ALL `keep <= 32` accepted path vectors into TG SRAM, executes
//     threadgroup_barrier, and THEN writes [base_pos .. base_pos + keep - 1],
//     resolving Metal paged ptbl[pos / full_page_toks] across 4096-token page
//     boundaries and SWA ring (pos % swa_ring_cap).
//     Supports both single-layer (layer_k_ptrs == nullptr, n_layers == 1) and
//     all-layers 1-dispatch mode (layer_k_ptrs != nullptr, n_layers == 52).
struct MuseKvTreeCompactArgs {
  device ushort*       k_cache_single;
  device ushort*       v_cache_single;
  device const ulong*  layer_k_ptrs;
  device const ulong*  layer_v_ptrs;
  device const int*    layer_swa_caps;
  device const int*    path_nodes;
  device const int*    dev_base_pos;
  device const int*    dev_keep;
  int                  base_pos;
  int                  keep;
  int                  n_layers;
  int                  n_kv;
  int                  head_dim;
  int                  swa_ring_cap;
  int                  tq4_row_bytes;
  int                  full_page_toks;
};

// Grid: (n_kv, n_layers, 1), Block: 128.
kernel void k_muse_kv_tree_compact(
    constant MuseKvTreeCompactArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int kvh = int(tgid.x);
  const int layer = int(tgid.y);
  const int keep = (a.dev_keep != nullptr) ? a.dev_keep[0] : a.keep;
  if (kvh >= a.n_kv || layer >= a.n_layers || keep <= 0 || keep > 32 || a.head_dim > 128) return;

  const int base_pos = (a.dev_base_pos != nullptr) ? a.dev_base_pos[0] : a.base_pos;
  const int kvdim = a.n_kv * a.head_dim;
  const int swa_cap = (a.layer_swa_caps != nullptr) ? a.layer_swa_caps[layer] : a.swa_ring_cap;
  const int page_toks = (swa_cap > 0) ? 0 : a.full_page_toks;
  device ushort* kc = (a.layer_k_ptrs != nullptr) ? (device ushort*)a.layer_k_ptrs[layer] : a.k_cache_single;
  device ushort* vc = (a.layer_v_ptrs != nullptr) ? (device ushort*)a.layer_v_ptrs[layer] : a.v_cache_single;
  if (kc == nullptr || vc == nullptr) return;

  threadgroup ushort sK[32][128];
  threadgroup ushort sV[32][128];

  if (int(tid) < a.head_dim) {
    for (int i = 0; i < keep; ++i) {
      const int src_pos = base_pos + a.path_nodes[i];
      device const ushort* kr =
          muse_kv_row_ro(kc, src_pos, kvdim, swa_cap, page_toks) + ulong(kvh) * ulong(a.head_dim);
      device const ushort* vr =
          muse_kv_row_ro(vc, src_pos, kvdim, swa_cap, page_toks) + ulong(kvh) * ulong(a.head_dim);
      sK[i][tid] = kr[tid];
      sV[i][tid] = vr[tid];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (int(tid) < a.head_dim) {
    for (int i = 0; i < keep; ++i) {
      if (a.path_nodes[i] == i) continue;
      const int dst_pos = base_pos + i;
      device ushort* kr =
          muse_kv_row_rw(kc, dst_pos, kvdim, swa_cap, page_toks) + ulong(kvh) * ulong(a.head_dim);
      device ushort* vr =
          muse_kv_row_rw(vc, dst_pos, kvdim, swa_cap, page_toks) + ulong(kvh) * ulong(a.head_dim);
      kr[tid] = sK[i][tid];
      vr[tid] = sV[i][tid];
    }
  }
}

// Grid: (n_kv, n_layers, 1), Block: 32.
kernel void k_muse_kv_tree_compact_tq4(
    constant MuseKvTreeCompactArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int kvh = int(tgid.x);
  const int layer = int(tgid.y);
  const int keep = (a.dev_keep != nullptr) ? a.dev_keep[0] : a.keep;
  if (kvh >= a.n_kv || layer >= a.n_layers || keep <= 0 || keep > 32 || a.head_dim != 128) return;

  const int base_pos = (a.dev_base_pos != nullptr) ? a.dev_base_pos[0] : a.base_pos;
  const int swa_cap = (a.layer_swa_caps != nullptr) ? a.layer_swa_caps[layer] : a.swa_ring_cap;
  const int page_toks = (swa_cap > 0) ? 0 : a.full_page_toks;
  device uchar* kc = (a.layer_k_ptrs != nullptr) ? (device uchar*)a.layer_k_ptrs[layer] : (device uchar*)a.k_cache_single;
  device uchar* vc = (a.layer_v_ptrs != nullptr) ? (device uchar*)a.layer_v_ptrs[layer] : (device uchar*)a.v_cache_single;
  if (kc == nullptr || vc == nullptr) return;

  threadgroup ushort sK_pk[32][32];
  threadgroup ushort sV_pk[32][32];
  threadgroup ushort sK_sc[32];
  threadgroup ushort sV_sc[32];

  const ulong pk_off = ulong(kvh) * 64ul;
  const ulong sc_off = ulong(a.n_kv) * 64ul + ulong(kvh) * 2ul;

  for (int i = 0; i < keep; ++i) {
    const int src_pos = base_pos + a.path_nodes[i];
    device const uchar* kr = muse_kv_row_ro_bytes(kc, src_pos, a.tq4_row_bytes, swa_cap, page_toks);
    device const uchar* vr = muse_kv_row_ro_bytes(vc, src_pos, a.tq4_row_bytes, swa_cap, page_toks);
    sK_pk[i][lane] = *reinterpret_cast<device const ushort*>(kr + pk_off + ulong(lane) * 2ul);
    sV_pk[i][lane] = *reinterpret_cast<device const ushort*>(vr + pk_off + ulong(lane) * 2ul);
    if (lane == 0u) {
      sK_sc[i] = *reinterpret_cast<device const ushort*>(kr + sc_off);
      sV_sc[i] = *reinterpret_cast<device const ushort*>(vr + sc_off);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = 0; i < keep; ++i) {
    if (a.path_nodes[i] == i) continue;
    const int dst_pos = base_pos + i;
    device uchar* kr = muse_kv_row_rw_bytes(kc, dst_pos, a.tq4_row_bytes, swa_cap, page_toks);
    device uchar* vr = muse_kv_row_rw_bytes(vc, dst_pos, a.tq4_row_bytes, swa_cap, page_toks);
    *reinterpret_cast<device ushort*>(kr + pk_off + ulong(lane) * 2ul) = sK_pk[i][lane];
    *reinterpret_cast<device ushort*>(vr + pk_off + ulong(lane) * 2ul) = sV_pk[i][lane];
    if (lane == 0u) {
      *reinterpret_cast<device ushort*>(kr + sc_off) = sK_sc[i];
      *reinterpret_cast<device ushort*>(vr + sc_off) = sV_sc[i];
    }
  }
}

// Grid: (n_kv, n_layers, 1), Block: 32 (max keep=32).
kernel void k_muse_kv_tree_compact_tq8k(
    constant MuseKvTreeCompactArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int kvh = int(tgid.x);
  const int layer = int(tgid.y);
  const int keep = (a.dev_keep != nullptr) ? a.dev_keep[0] : a.keep;
  if (kvh >= a.n_kv || layer >= a.n_layers || keep <= 0 || keep > 32 || a.head_dim != 128) return;

  const int base_pos = (a.dev_base_pos != nullptr) ? a.dev_base_pos[0] : a.base_pos;
  const int swa_cap = (a.layer_swa_caps != nullptr) ? a.layer_swa_caps[layer] : a.swa_ring_cap;
  const int page_toks = (swa_cap > 0) ? 0 : a.full_page_toks;
  device uchar* kc = (a.layer_k_ptrs != nullptr) ? (device uchar*)a.layer_k_ptrs[layer] : (device uchar*)a.k_cache_single;
  device uchar* vc = (a.layer_v_ptrs != nullptr) ? (device uchar*)a.layer_v_ptrs[layer] : (device uchar*)a.v_cache_single;
  if (kc == nullptr || vc == nullptr) return;

  threadgroup ushort sK_pk[32][64];
  threadgroup ushort sV_pk[32][32];
  threadgroup ushort sK_sc[32];
  threadgroup ushort sV_sc[32];

  const int k_rb = muse_tq8_row_bytes(a.n_kv);
  const ulong k_pk_off = ulong(kvh) * 128ul;
  const ulong k_sc_off = ulong(a.n_kv) * 128ul + ulong(kvh) * 2ul;
  const ulong v_pk_off = ulong(kvh) * 64ul;
  const ulong v_sc_off = ulong(a.n_kv) * 64ul + ulong(kvh) * 2ul;

  for (int i = 0; i < keep; ++i) {
    const int src_pos = base_pos + a.path_nodes[i];
    device const uchar* kr = muse_kv_row_ro_bytes(kc, src_pos, k_rb, swa_cap, page_toks);
    device const uchar* vr = muse_kv_row_ro_bytes(vc, src_pos, a.tq4_row_bytes, swa_cap, page_toks);
    sK_pk[i][lane] = *reinterpret_cast<device const ushort*>(kr + k_pk_off + ulong(lane) * 2ul);
    sK_pk[i][lane + 32u] = *reinterpret_cast<device const ushort*>(kr + k_pk_off + ulong(lane + 32u) * 2ul);
    sV_pk[i][lane] = *reinterpret_cast<device const ushort*>(vr + v_pk_off + ulong(lane) * 2ul);
    if (lane == 0u) {
      sK_sc[i] = *reinterpret_cast<device const ushort*>(kr + k_sc_off);
      sV_sc[i] = *reinterpret_cast<device const ushort*>(vr + v_sc_off);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = 0; i < keep; ++i) {
    if (a.path_nodes[i] == i) continue;
    const int dst_pos = base_pos + i;
    device uchar* kr = muse_kv_row_rw_bytes(kc, dst_pos, k_rb, swa_cap, page_toks);
    device uchar* vr = muse_kv_row_rw_bytes(vc, dst_pos, a.tq4_row_bytes, swa_cap, page_toks);
    *reinterpret_cast<device ushort*>(kr + k_pk_off + ulong(lane) * 2ul) = sK_pk[i][lane];
    *reinterpret_cast<device ushort*>(kr + k_pk_off + ulong(lane + 32u) * 2ul) = sK_pk[i][lane + 32u];
    *reinterpret_cast<device ushort*>(vr + v_pk_off + ulong(lane) * 2ul) = sV_pk[i][lane];
    if (lane == 0u) {
      *reinterpret_cast<device ushort*>(kr + k_sc_off) = sK_sc[i];
      *reinterpret_cast<device ushort*>(vr + v_sc_off) = sV_sc[i];
    }
  }
}

// ===========================================================================
// Reused Hearth Primitives (Q8_0 SOA, BF16, and NaN-Safe Argmax)
// ===========================================================================

// ---------------------------------------------------------------------------
// 16. Q8_0 SOA x Q8_1 GEMV (M = 1, 2 rows/simdgroup = 8 rows/tg).
// Grid: ((N + 7) / 8, 1, 1), Block: 128.
// ---------------------------------------------------------------------------

struct HearthQ8GemvM1Args {
  device const uchar*  W_qs;
  device const ushort* W_d;
  int                  d_row_stride;
  device const float*  bias;
  device const char*   X_qs;
  device const float*  X_d;
  device float*        Y;
  int                  N;
  int                  K;
  int                  add_residual;
};

// Upgraded Muse M=1 Q8_0 SOA x Q8_1 GEMV (4 rows/simdgroup = 16 rows/tg, 2x K-unrolling, uint4 loads).
// Grid: ((N + 15) / 16, 1, 1), Block: 128.
kernel void k_muse_q8_0_gemv_m1(
    constant HearthQ8GemvM1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n0 = (int(tgid.x) * 4 + int(sg)) * 4;
  if (n0 >= a.N) return;
  const bool has1 = (n0 + 1 < a.N);
  const bool has2 = (n0 + 2 < a.N);
  const bool has3 = (n0 + 3 < a.N);

  const int nblk = a.K >> 5;
  const ulong row_q_stride = ulong(a.K) >> 4;
  device const uint4* wq0 = (device const uint4*)(a.W_qs + ulong(n0) * ulong(a.K));
  device const uint4* wq1 = has1 ? (wq0 + row_q_stride) : wq0;
  device const uint4* wq2 = has2 ? (wq0 + row_q_stride * 2ul) : wq0;
  device const uint4* wq3 = has3 ? (wq0 + row_q_stride * 3ul) : wq0;
  device const ushort* wd0 = a.W_d + ulong(n0) * ulong(a.d_row_stride);
  device const ushort* wd1 = has1 ? (wd0 + ulong(a.d_row_stride)) : wd0;
  device const ushort* wd2 = has2 ? (wd0 + ulong(a.d_row_stride) * 2ul) : wd0;
  device const ushort* wd3 = has3 ? (wd0 + ulong(a.d_row_stride) * 3ul) : wd0;
  device const uint4* xq = (device const uint4*)a.X_qs;

  const int blk_off = int(lane >> 1u);
  const int half_i = int(lane & 1u);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if (has3) {
    int b = blk_off;
    for (; b + 16 < nblk; b += 32) {
      const int idx0 = (b << 1) + half_i;
      const int idx1 = ((b + 16) << 1) + half_i;
      const uint4 xv0 = xq[idx0];
      const uint4 xv1 = xq[idx1];
      const float xs0 = a.X_d[b];
      const float xs1 = a.X_d[b + 16];

      const uint4 w0a = wq0[idx0], w0b = wq0[idx1];
      const uint4 w1a = wq1[idx0], w1b = wq1[idx1];
      const uint4 w2a = wq2[idx0], w2b = wq2[idx1];
      const uint4 w3a = wq3[idx0], w3b = wq3[idx1];

      a0 = fma(f16_to_f32(wd0[b]) * xs0, float(muse_dot_i8x16(w0a, xv0)), a0);
      a1 = fma(f16_to_f32(wd1[b]) * xs0, float(muse_dot_i8x16(w1a, xv0)), a1);
      a2 = fma(f16_to_f32(wd2[b]) * xs0, float(muse_dot_i8x16(w2a, xv0)), a2);
      a3 = fma(f16_to_f32(wd3[b]) * xs0, float(muse_dot_i8x16(w3a, xv0)), a3);

      a0 = fma(f16_to_f32(wd0[b + 16]) * xs1, float(muse_dot_i8x16(w0b, xv1)), a0);
      a1 = fma(f16_to_f32(wd1[b + 16]) * xs1, float(muse_dot_i8x16(w1b, xv1)), a1);
      a2 = fma(f16_to_f32(wd2[b + 16]) * xs1, float(muse_dot_i8x16(w2b, xv1)), a2);
      a3 = fma(f16_to_f32(wd3[b + 16]) * xs1, float(muse_dot_i8x16(w3b, xv1)), a3);
    }
    if (b < nblk) {
      const int idx0 = (b << 1) + half_i;
      const uint4 xv0 = xq[idx0];
      const float xs0 = a.X_d[b];
      a0 = fma(f16_to_f32(wd0[b]) * xs0, float(muse_dot_i8x16(wq0[idx0], xv0)), a0);
      a1 = fma(f16_to_f32(wd1[b]) * xs0, float(muse_dot_i8x16(wq1[idx0], xv0)), a1);
      a2 = fma(f16_to_f32(wd2[b]) * xs0, float(muse_dot_i8x16(wq2[idx0], xv0)), a2);
      a3 = fma(f16_to_f32(wd3[b]) * xs0, float(muse_dot_i8x16(wq3[idx0], xv0)), a3);
    }
  } else {
    for (int b = blk_off; b < nblk; b += 16) {
      const int idx0 = (b << 1) + half_i;
      const uint4 xv0 = xq[idx0];
      const float xs0 = a.X_d[b];
      a0 = fma(f16_to_f32(wd0[b]) * xs0, float(muse_dot_i8x16(wq0[idx0], xv0)), a0);
      if (has1) a1 = fma(f16_to_f32(wd1[b]) * xs0, float(muse_dot_i8x16(wq1[idx0], xv0)), a1);
      if (has2) a2 = fma(f16_to_f32(wd2[b]) * xs0, float(muse_dot_i8x16(wq2[idx0], xv0)), a2);
    }
  }

  a0 = simd_sum(a0);
  if (has1) a1 = simd_sum(a1);
  if (has2) a2 = simd_sum(a2);
  if (has3) a3 = simd_sum(a3);
  if (lane == 0u) {
    const float b0 = (a.bias != nullptr) ? a.bias[n0 + 0] : 0.0f;
    a.Y[n0 + 0] = (a.add_residual != 0) ? (a.Y[n0 + 0] + a0 + b0) : (a0 + b0);
    if (has1) {
      const float b1 = (a.bias != nullptr) ? a.bias[n0 + 1] : 0.0f;
      a.Y[n0 + 1] = (a.add_residual != 0) ? (a.Y[n0 + 1] + a1 + b1) : (a1 + b1);
    }
    if (has2) {
      const float b2 = (a.bias != nullptr) ? a.bias[n0 + 2] : 0.0f;
      a.Y[n0 + 2] = (a.add_residual != 0) ? (a.Y[n0 + 2] + a2 + b2) : (a2 + b2);
    }
    if (has3) {
      const float b3 = (a.bias != nullptr) ? a.bias[n0 + 3] : 0.0f;
      a.Y[n0 + 3] = (a.add_residual != 0) ? (a.Y[n0 + 3] + a3 + b3) : (a3 + b3);
    }
  }
}

kernel void k_hearth_q8_0_gemv_m1(
    constant HearthQ8GemvM1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n0 = (int(tgid.x) * 4 + int(sg)) * 2;
  if (n0 >= a.N) return;
  const bool has1 = (n0 + 1 < a.N);
  const int nblk = a.K >> 5;
  device const uint4* wq0 = (device const uint4*)(a.W_qs + ulong(n0) * ulong(a.K));
  device const uint4* wq1 = has1 ? (wq0 + (ulong(a.K) >> 4)) : wq0;
  device const ushort* wd0 = a.W_d + ulong(n0) * ulong(a.d_row_stride);
  device const ushort* wd1 = has1 ? (wd0 + ulong(a.d_row_stride)) : wd0;
  device const uint4* xq = (device const uint4*)a.X_qs;

  const int blk_off = int(lane >> 1u);
  const int half_i = int(lane & 1u);
  float a0 = 0.0f, a1 = 0.0f;
  for (int b = blk_off; b < nblk; b += 16) {
    const int idx16 = (b << 1) + half_i;
    const uint4 xv = xq[idx16];
    const float xs = a.X_d[b];
    const float d0 = f16_to_f32(wd0[b]) * xs;
    const float d1 = f16_to_f32(wd1[b]) * xs;
    a0 = fma(d0, float(muse_dot_i8x16(wq0[idx16], xv)), a0);
    a1 = fma(d1, float(muse_dot_i8x16(wq1[idx16], xv)), a1);
  }
  a0 = simd_sum(a0);
  a1 = simd_sum(a1);
  if (lane == 0u) {
    const float b0 = (a.bias != nullptr) ? a.bias[n0] : 0.0f;
    a.Y[n0] = (a.add_residual != 0) ? (a.Y[n0] + a0 + b0) : (a0 + b0);
    if (has1) {
      const float b1 = (a.bias != nullptr) ? a.bias[n0 + 1] : 0.0f;
      a.Y[n0 + 1] = (a.add_residual != 0) ? (a.Y[n0 + 1] + a1 + b1) : (a1 + b1);
    }
  }
}

// ---------------------------------------------------------------------------
// 17. Q8_0 SOA x Q8_1 Multi-Row GEMV (M = 2..16).
// Grid: ((N + 3) / 4, 1, 1), Block: 128.
// ---------------------------------------------------------------------------

struct HearthQ8GemvMultiArgs {
  device const uchar*  W_qs;
  device const ushort* W_d;
  int                  d_row_stride;
  device const float*  bias;
  device const char*   X_qs;
  device const float*  X_d;
  device float*        Y;
  int                  M;
  int                  N;
  int                  K;
  int                  add_residual;
};

kernel void k_hearth_q8_0_gemv_multi(
    constant HearthQ8GemvMultiArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x) * 4 + int(sg);
  if (n >= a.N) return;

  const int nblk = a.K >> 5;
  device const uint4* wq = (device const uint4*)(a.W_qs + ulong(n) * ulong(a.K));
  device const ushort* wd = a.W_d + ulong(n) * ulong(a.d_row_stride);
  const int blk_off = int(lane >> 1u);
  const int half_i = int(lane & 1u);
  const float b0 = (a.bias != nullptr) ? a.bias[n] : 0.0f;

  float acc[16] = {0.f};
  for (int b = blk_off; b < nblk; b += 16) {
    const int idx16 = (b << 1) + half_i;
    const uint4 q16 = wq[idx16];
    const float d = f16_to_f32(wd[b]);
    for (int m = 0; m < a.M && m < 16; ++m) {
      const uint4 xv = ((device const uint4*)(a.X_qs + ulong(m) * ulong(a.K)))[idx16];
      const float xs = a.X_d[ulong(m) * ulong(nblk) + ulong(b)];
      acc[m] = fma(d * xs, float(muse_dot_i8x16(q16, xv)), acc[m]);
    }
  }
  for (int m = 0; m < a.M && m < 16; ++m) {
    const float s = simd_sum(acc[m]);
    if (lane == 0u) {
      const ulong i0 = ulong(m) * ulong(a.N) + ulong(n);
      a.Y[i0] = (a.add_residual != 0) ? (a.Y[i0] + s + b0) : (s + b0);
    }
  }
}

// ---------------------------------------------------------------------------
// 18. Q8_0 SOA x BF16 simdgroup_float8x8 64x64 GEMM (M > 16, lm_head).
// Uses FP32 tiles so BF16 extreme values never overflow FP16.
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Block: 128.
// ---------------------------------------------------------------------------

struct HearthQ8Wmma64Args {
  device const uchar*  W_qs;
  device const ushort* W_d;
  int                  d_row_stride;
  device const float*  bias;
  device const ushort* X_bf16;
  device float*        Y;
  int                  M;
  int                  N;
  int                  K;
  int                  add_residual;
};

template <int kTileM>
inline void muse_q8_0_wmma_bf16_body(
    constant HearthQ8Wmma64Args& a,
    uint3 tgid, uint tid, uint sg,
    threadgroup half* sA, threadgroup half* sB, threadgroup float* sC) {
  const int tile_n = int(tgid.x) * 64;
  const int tile_m = int(tgid.y) * kTileM;
  if (tile_n >= a.N || tile_m >= a.M) return;

  constexpr int kStride = 36;
  constexpr int kSgM = kTileM / 2;   // 16 (kTileM=32) or 32 (kTileM=64)
  constexpr int kAccM = kSgM >> 3;   // 2 or 4
  constexpr float kWScale = 64.0f;
  constexpr float kWInvScale = 1.0f / 64.0f;
  const int nblk = a.K >> 5;
  const int wm = int(sg >> 1u) * kSgM;
  const int wn = int(sg & 1u) * 32;

  simdgroup_float8x8 acc[kAccM][4];
#pragma unroll
  for (int i = 0; i < kAccM; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const int wr = int(tid >> 1u);   // 0..63
  const int wh = int(tid & 1u);    // 0..1 (16 weights/thread)
  const int gn_w = tile_n + wr;
  const bool w_ok = (gn_w < a.N);
  device const uint4* wrow = w_ok
      ? (device const uint4*)(a.W_qs + ulong(gn_w) * ulong(a.K)) : nullptr;
  device const ushort* drow = w_ok
      ? (a.W_d + ulong(gn_w) * ulong(a.d_row_stride)) : nullptr;

  constexpr int kXChunks = kTileM * 4;  // 8 bf16s (16B) per chunk
  for (int blk = 0; blk < nblk; ++blk) {
    const int k0 = blk << 5;
    for (int idx = int(tid); idx < kXChunks; idx += 128) {
      const int lr = idx >> 2;
      const int lc = (idx & 3) << 3;
      const int gm = tile_m + lr;
      threadgroup half4* da = (threadgroup half4*)(sA + lr * kStride + lc);
      if (gm < a.M) {
        const uint4 raw = *((device const uint4*)(a.X_bf16 + ulong(gm) * ulong(a.K) + ulong(k0 + lc)));
        const uint4 lo = uint4(raw.x << 16u, raw.x & 0xFFFF0000u, raw.y << 16u, raw.y & 0xFFFF0000u);
        const uint4 hi = uint4(raw.z << 16u, raw.z & 0xFFFF0000u, raw.w << 16u, raw.w & 0xFFFF0000u);
        da[0] = half4(as_type<float4>(lo));
        da[1] = half4(as_type<float4>(hi));
      } else {
        da[0] = half4(0.0h);
        da[1] = half4(0.0h);
      }
    }

    threadgroup half4* db = (threadgroup half4*)(sB + wr * kStride + (wh << 4));
    if (w_ok) {
      const half hs = half(f16_to_f32(drow[blk]) * kWScale);
      const uint4 qw = wrow[ulong(blk) * 2ul + ulong(wh)];
      half4 v;
      muse_unpack_q8_u32_to_half4(qw.x, hs, v); db[0] = v;
      muse_unpack_q8_u32_to_half4(qw.y, hs, v); db[1] = v;
      muse_unpack_q8_u32_to_half4(qw.z, hs, v); db[2] = v;
      muse_unpack_q8_u32_to_half4(qw.w, hs, v); db[3] = v;
    } else {
      db[0] = half4(0.0h);
      db[1] = half4(0.0h);
      db[2] = half4(0.0h);
      db[3] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa[kAccM];
#pragma unroll
      for (int i = 0; i < kAccM; ++i) {
        simdgroup_load(fa[i], sA + (wm + i * 8) * kStride + ks, kStride, ulong2(0, 0), false);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 fb;
        simdgroup_load(fb, sB + (wn + j * 8) * kStride + ks, kStride, ulong2(0, 0), true);
#pragma unroll
        for (int i = 0; i < kAccM; ++i) {
          simdgroup_multiply_accumulate(acc[i][j], fa[i], fb, acc[i][j]);
        }
      }
    }
    if (blk + 1 < nblk) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int pass_m = 0; pass_m < 2; ++pass_m) {
    if (int(sg >> 1u) == pass_m) {
#pragma unroll
      for (int i = 0; i < kAccM; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          simdgroup_store(acc[i][j], sC + (i * 8) * 64 + wn + j * 8, 64, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int m_off = pass_m * kSgM;
    for (int idx = int(tid); idx < kSgM * 64; idx += 128) {
      const int out_m = tile_m + m_off + (idx >> 6);
      const int out_n = tile_n + (idx & 63);
      if (out_m < a.M && out_n < a.N) {
        const float bv = (a.bias != nullptr) ? a.bias[out_n] : 0.0f;
        const float v = sC[idx] * kWInvScale + bv;
        const ulong out_i = ulong(out_m) * ulong(a.N) + ulong(out_n);
        a.Y[out_i] = (a.add_residual != 0) ? (a.Y[out_i] + v) : v;
      }
    }
    if (pass_m == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void k_muse_q8_0_wmma32(
    constant HearthQ8Wmma64Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  // sA[32][36] (2304B) + sB[64][36] (4608B) = 6,912 B, aliased w/ sC[16][64] (4096B).
  threadgroup uint s_buf[1728];
  threadgroup half* sA = (threadgroup half*)s_buf;
  threadgroup half* sB = sA + 32 * 36;
  muse_q8_0_wmma_bf16_body<32>(a, tgid, tid, sg, sA, sB, (threadgroup float*)s_buf);
}

kernel void k_hearth_q8_0_wmma64(
    constant HearthQ8Wmma64Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  // sA[64][36] (4608B) + sB[64][36] (4608B) = 9,216 B, aliased w/ sC[32][64] (8192B).
  threadgroup uint s_buf[2304];
  threadgroup half* sA = (threadgroup half*)s_buf;
  threadgroup half* sB = sA + 64 * 36;
  muse_q8_0_wmma_bf16_body<64>(a, tgid, tid, sg, sA, sB, (threadgroup float*)s_buf);
}

// ---------------------------------------------------------------------------
// 19. BF16 GEMV (M = 1, 2 rows/simdgroup = 8 rows/tg).
// Grid: ((N + 7) / 8, 1, 1), Block: 128.
// ---------------------------------------------------------------------------

struct HearthBf16GemvM1Args {
  device const ushort* W;
  device const float*  bias;
  device const float*  X;
  device float*        Y;
  int                  N;
  int                  K;
  int                  add_residual;
};

kernel void k_hearth_bf16_gemv_m1(
    constant HearthBf16GemvM1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n0 = (int(tgid.x) * 4 + int(sg)) * 2;
  if (n0 >= a.N) return;
  const bool has1 = (n0 + 1 < a.N);
  device const ushort* w0 = a.W + ulong(n0) * ulong(a.K);
  device const ushort* w1 = has1 ? (w0 + ulong(a.K)) : w0;

  float a0 = 0.0f, a1 = 0.0f;
  for (int col = int(lane) * 4; col < a.K; col += 128) {
    const float4 xv = *((device const float4*)(a.X + ulong(col)));
    const uint2 p0 = *((device const uint2*)(w0 + ulong(col)));
    const uint2 p1 = *((device const uint2*)(w1 + ulong(col)));
    a0 += muse_dot_bf16x4_f4(p0, xv);
    a1 += muse_dot_bf16x4_f4(p1, xv);
  }
  a0 = simd_sum(a0);
  a1 = simd_sum(a1);
  if (lane == 0u) {
    const float b0 = (a.bias != nullptr) ? a.bias[n0] : 0.0f;
    a.Y[n0] = (a.add_residual != 0) ? (a.Y[n0] + a0 + b0) : (a0 + b0);
    if (has1) {
      const float b1 = (a.bias != nullptr) ? a.bias[n0 + 1] : 0.0f;
      a.Y[n0 + 1] = (a.add_residual != 0) ? (a.Y[n0 + 1] + a1 + b1) : (a1 + b1);
    }
  }
}

// ---------------------------------------------------------------------------
// 20. BF16 Multi-Row GEMV (M = 2..16, 8 rows/y-tile).
// Grid: ((N + 7) / 8, (M + 7) / 8, 1), Block: 128.
// ---------------------------------------------------------------------------

struct HearthBf16GemvMultiArgs {
  device const ushort* W;
  device const float*  bias;
  device const float*  X;
  device float*        Y;
  int                  M;
  int                  N;
  int                  K;
  int                  add_residual;
};

kernel void k_hearth_bf16_gemv_multi(
    constant HearthBf16GemvMultiArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n0 = (int(tgid.x) * 4 + int(sg)) * 2;
  const int m_base = int(tgid.y) * 8;
  const int m_cnt = min(8, a.M - m_base);
  if (n0 >= a.N || m_cnt <= 0) return;
  const bool has1 = (n0 + 1 < a.N);
  device const ushort* w0 = a.W + ulong(n0) * ulong(a.K);
  device const ushort* w1 = has1 ? (w0 + ulong(a.K)) : w0;
  const float b0 = (a.bias != nullptr) ? a.bias[n0] : 0.0f;
  const float b1 = (a.bias != nullptr && has1) ? a.bias[n0 + 1] : 0.0f;

  float a0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float a1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int col = int(lane) * 4; col < a.K; col += 128) {
    const uint2 p0 = *((device const uint2*)(w0 + ulong(col)));
    const uint2 p1 = *((device const uint2*)(w1 + ulong(col)));
    for (int m = 0; m < m_cnt; ++m) {
      const float4 xv =
          *((device const float4*)(a.X + ulong(m_base + m) * ulong(a.K) + ulong(col)));
      a0[m] += muse_dot_bf16x4_f4(p0, xv);
      a1[m] += muse_dot_bf16x4_f4(p1, xv);
    }
  }
  for (int m = 0; m < m_cnt; ++m) {
    const float s0 = simd_sum(a0[m]);
    const float s1 = simd_sum(a1[m]);
    if (lane == 0u) {
      const ulong i0 = ulong(m_base + m) * ulong(a.N) + ulong(n0);
      a.Y[i0] = (a.add_residual != 0) ? (a.Y[i0] + s0 + b0) : (s0 + b0);
      if (has1) a.Y[i0 + 1] = (a.add_residual != 0) ? (a.Y[i0 + 1] + s1 + b1) : (s1 + b1);
    }
  }
}

// ---------------------------------------------------------------------------
// 21. BF16 simdgroup_float8x8 64x64 GEMM (M > 16).
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Block: 128.
// ---------------------------------------------------------------------------

struct HearthBf16Wmma64Args {
  device const ushort* W;
  device const float*  bias;
  device const ushort* X_bf16;
  device float*        Y;
  int                  M;
  int                  N;
  int                  K;
  int                  add_residual;
};

kernel void k_hearth_bf16_wmma64(
    constant HearthBf16Wmma64Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_n = int(tgid.x) * 64;
  const int tile_m = int(tgid.y) * 64;
  if (tile_n >= a.N || tile_m >= a.M) return;

  threadgroup float sA[64][32];
  threadgroup float sB[64][32];
  threadgroup float sC[32][32];

  const int wm = int(sg >> 1u) * 32;
  const int wn = int(sg & 1u) * 32;
  const int lr = int(tid >> 1u);
  const int lh = int(tid & 1u);

  simdgroup_float8x8 acc[4][4];
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  for (int k0 = 0; k0 < a.K; k0 += 32) {
    const int gm = tile_m + lr;
    if (gm < a.M) {
      device const ushort* xp = a.X_bf16 + ulong(gm) * ulong(a.K) + ulong(k0 + lh * 16);
      for (int j = 0; j < 16; ++j) {
        sA[lr][lh * 16 + j] = (k0 + lh * 16 + j < a.K) ? bf16_to_f32(xp[j]) : 0.0f;
      }
    } else {
      for (int j = 0; j < 16; ++j) sA[lr][lh * 16 + j] = 0.0f;
    }

    const int gn = tile_n + lr;
    if (gn < a.N) {
      device const ushort* wp = a.W + ulong(gn) * ulong(a.K) + ulong(k0 + lh * 16);
      for (int j = 0; j < 16; ++j) {
        sB[lr][lh * 16 + j] = (k0 + lh * 16 + j < a.K) ? bf16_to_f32(wp[j]) : 0.0f;
      }
    } else {
      for (int j = 0; j < 16; ++j) sB[lr][lh * 16 + j] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_float8x8 fa[4];
      for (int i = 0; i < 4; ++i) {
        simdgroup_load(fa[i], &sA[wm + i * 8][ks], 32, ulong2(0, 0), false);
      }
      for (int j = 0; j < 4; ++j) {
        simdgroup_float8x8 fb;
        simdgroup_load(fb, &sB[wn + j * 8][ks], 32, ulong2(0, 0), true);
        for (int i = 0; i < 4; ++i) {
          simdgroup_multiply_accumulate(acc[i][j], fa[i], fb, acc[i][j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint owner = 0u; owner < 4u; ++owner) {
    if (sg == owner) {
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
          simdgroup_store(acc[i][j], &sC[i * 8][j * 8], 32, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int om_base = tile_m + int(owner >> 1u) * 32;
    const int on_base = tile_n + int(owner & 1u) * 32;
    for (int idx = int(tid); idx < 1024; idx += 128) {
      const int lm = idx >> 5;
      const int ln = idx & 31;
      const int out_m = om_base + lm;
      const int out_n = on_base + ln;
      if (out_m < a.M && out_n < a.N) {
        const float bv = (a.bias != nullptr) ? a.bias[out_n] : 0.0f;
        const float v = sC[lm][ln] + bv;
        const ulong out_i = ulong(out_m) * ulong(a.N) + ulong(out_n);
        a.Y[out_i] = (a.add_residual != 0) ? (a.Y[out_i] + v) : v;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---------------------------------------------------------------------------
// 22. NaN/Inf-Safe Argmax over [M_logit, V] F32 logits.
// Grid: (M_logit, 1, 1), Block: 256.
// ---------------------------------------------------------------------------

struct HearthArgmaxF32Args {
  device const float* logits;
  device int*         out_ids;
  int                 M_logit;
  int                 V;
};

kernel void k_hearth_argmax_f32(
    constant HearthArgmaxF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M_logit) return;
  device const float* row = a.logits + ulong(m) * ulong(a.V);

  float bv = 0.0f;
  int bi = a.V;
  for (int c = int(tid); c < a.V; c += 256) {
    const float val = row[c];
    if (muse_is_finite_f32(val) && (bi == a.V || val > bv || (val == bv && c < bi))) {
      bv = val;
      bi = c;
    }
  }
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_xor(bv, off);
    const int oi = simd_shuffle_xor(bi, off);
    if (oi < a.V && (bi == a.V || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
  }
  threadgroup float s_v[8];
  threadgroup int   s_i[8];
  if (lane == 0u) {
    s_v[sg] = bv;
    s_i[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float gv = s_v[0];
    int gi = s_i[0];
    for (int w = 1; w < 8; ++w) {
      const int wi = s_i[w];
      if (wi < a.V && (gi == a.V || s_v[w] > gv || (s_v[w] == gv && wi < gi))) {
        gv = s_v[w];
        gi = wi;
      }
    }
    a.out_ids[m] = (gi < a.V) ? gi : 0;
  }
}

// ---------------------------------------------------------------------------
// 20. Zero-Scale Split Bit-Plane 2-Bit lm_head Shortlist Kernels.
// ---------------------------------------------------------------------------

constant float kMuseLm1bOptScale = 0.7978845608f;

// Exact Gaussian Lloyd-Max 2-bit pairs indexed by (s0 | s1<<1 | m0<<2 | m1<<3).
constant half2 kMuseLm2bHalf2Lut[16] = {
    half2(-0.4528h, -0.4528h), half2( 0.4528h, -0.4528h),
    half2(-0.4528h,  0.4528h), half2( 0.4528h,  0.4528h),
    half2(-1.5104h, -0.4528h), half2( 1.5104h, -0.4528h),
    half2(-1.5104h,  0.4528h), half2( 1.5104h,  0.4528h),
    half2(-0.4528h, -1.5104h), half2( 0.4528h, -1.5104h),
    half2(-0.4528h,  1.5104h), half2( 0.4528h,  1.5104h),
    half2(-1.5104h, -1.5104h), half2( 1.5104h, -1.5104h),
    half2(-1.5104h,  1.5104h), half2( 1.5104h,  1.5104h),
};

struct MuseFillF32Args {
  device float* dst;
  int           count;
  float         value;
};

kernel void k_muse_fill_f32(
    constant MuseFillF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int idx4 = (int(tgid.x) * 256 + int(tid)) * 4;
  if (idx4 >= a.count) return;
  if (idx4 + 3 < a.count) {
    device float4* dst4 = (device float4*)(a.dst + idx4);
    *dst4 = float4(a.value, a.value, a.value, a.value);
  } else {
    for (int i = idx4; i < a.count; ++i) a.dst[i] = a.value;
  }
}

struct MuseLmHead1bScoreArgs {
  device const uint*   plane0;
  device const ushort* row_scale;
  int                  words_per_row;
  device const ushort* x_f16;
  device float*        out_scores;
  int                  V;
};

// Direct zero-TG, zero-barrier 1-bit sign scorer (4 rows/sg, 16 rows/tg, per-word FP32 accum).
// Eliminates the 16 KiB s_lut and acc[32] register pressure on Apple9/M3 (156.8 GB/s vs 145.9 GB/s).
// Grid: ((V + 15) / 16, 1, 1), Block: 128.
constant half2 kMuseLm1bHalf2Lut[4] = {
    half2(-1.0h, -1.0h), half2( 1.0h, -1.0h),
    half2(-1.0h,  1.0h), half2( 1.0h,  1.0h),
};

kernel void k_muse_lm_head_1b_score(
    constant MuseLmHead1bScoreArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int row0 = (int(tgid.x) * 4 + int(sg)) * 4;
  if (row0 >= a.V) return;
  const int nblk = a.words_per_row;
  const ulong wpr = ulong(nblk);
  device const half2* x2 = (device const half2*)a.x_f16;

  if (row0 + 3 < a.V) {
    device const uint* p0 = a.plane0 + ulong(row0) * wpr;
    device const uint* p1 = p0 + wpr;
    device const uint* p2 = p0 + wpr * 2ul;
    device const uint* p3 = p0 + wpr * 3ul;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int b = int(lane); b < nblk; b += 32) {
      const uint w0 = p0[b], w1 = p1[b], w2 = p2[b], w3 = p3[b];
      const int xb = b << 4;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float2 xv = float2(x2[xb + j]);
        const uint sh = uint(j * 2);
        const float2 s0 = float2(kMuseLm1bHalf2Lut[(w0 >> sh) & 3u]) * xv;
        const float2 s1 = float2(kMuseLm1bHalf2Lut[(w1 >> sh) & 3u]) * xv;
        const float2 s2 = float2(kMuseLm1bHalf2Lut[(w2 >> sh) & 3u]) * xv;
        const float2 s3 = float2(kMuseLm1bHalf2Lut[(w3 >> sh) & 3u]) * xv;
        a0 += s0.x + s0.y;
        a1 += s1.x + s1.y;
        a2 += s2.x + s2.y;
        a3 += s3.x + s3.y;
      }
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    a3 = simd_sum(a3);
    if (lane == 0u) {
      a.out_scores[row0 + 0] = a0 * f16_to_f32(a.row_scale[row0 + 0]) * kMuseLm1bOptScale;
      a.out_scores[row0 + 1] = a1 * f16_to_f32(a.row_scale[row0 + 1]) * kMuseLm1bOptScale;
      a.out_scores[row0 + 2] = a2 * f16_to_f32(a.row_scale[row0 + 2]) * kMuseLm1bOptScale;
      a.out_scores[row0 + 3] = a3 * f16_to_f32(a.row_scale[row0 + 3]) * kMuseLm1bOptScale;
    }
  } else {
    const int n_valid = min(4, a.V - row0);
    for (int r = 0; r < n_valid; ++r) {
      const int gr = row0 + r;
      device const uint* pr = a.plane0 + ulong(gr) * wpr;
      float acc = 0.0f;
      for (int b = int(lane); b < nblk; b += 32) {
        const uint w = pr[b];
        const int xb = b << 4;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float2 s = float2(kMuseLm1bHalf2Lut[(w >> uint(j * 2)) & 3u]) * float2(x2[xb + j]);
          acc += s.x + s.y;
        }
      }
      acc = simd_sum(acc);
      if (lane == 0u) {
        a.out_scores[gr] = acc * f16_to_f32(a.row_scale[gr]) * kMuseLm1bOptScale;
      }
    }
  }
}

struct MuseLmHead2bScoreGatherArgs {
  device const uint*   plane0;
  device const uint*   plane1;
  device const ushort* row_scale;
  int                  words_per_row;
  device const int*    in_ids;
  device const ushort* x_f16;
  device float*        out_scores;
  int                  count;
};

// Grid: ((count + 3) / 4, 1, 1), Block: 128 (4 simdgroups x 1 row/sg).
kernel void k_muse_lm_head_2b_score_gather(
    constant MuseLmHead2bScoreGatherArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int idx = int(tgid.x) * 4 + int(sg);
  if (idx >= a.count) return;
  const int r = a.in_ids[idx];
  const int nblk = a.words_per_row;
  const ulong row_off = ulong(r) * ulong(nblk);
  device const uint* p0 = a.plane0 + row_off;
  device const uint* p1 = a.plane1 + row_off;
  device const half2* x2 = (device const half2*)a.x_f16;

  float acc = 0.0f;
  for (int b = int(lane); b < nblk; b += 32) {
    const uint sw = p0[b];
    const uint mw = p1[b];
    const int xb = b << 4;
    half2 bs = half2(0.0h, 0.0h);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const uint li = ((sw >> uint(j * 2)) & 3u) | (((mw >> uint(j * 2)) & 3u) << 2u);
      bs = fma(kMuseLm2bHalf2Lut[li], x2[xb + j], bs);
    }
    acc += float(bs.x) + float(bs.y);
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    a.out_scores[idx] = acc * f16_to_f32(a.row_scale[r]);
  }
}

struct MuseLmHead2bScoreBatchArgs {
  device const uint*   plane0;
  device const uint*   plane1;
  device const ushort* row_scale;
  int                  words_per_row;
  device const ushort* x_f16;
  device float*        out_scores;
  int                  M;
  int                  V;
};

inline uint muse_lm2b_pair_fp16x2(uint s0, uint s1, uint m0, uint m1) {
  const uint mag0 = select(0x373eu, 0x3e0au, m0 != 0u);
  const uint mag1 = select(0x373eu, 0x3e0au, m1 != 0u);
  // Bit plane stores 1 for non-negative; IEEE-754 FP16 sign bit is 1 for negative.
  return (mag0 | ((s0 ^ 1u) << 15u)) | ((mag1 | ((s1 ^ 1u) << 15u)) << 16u);
}

inline uint4 muse_lm2b_unpack8_fp16(uint sw, uint mw, uint shift) {
  const uint s = sw >> shift;
  const uint m = mw >> shift;
  return uint4(
      muse_lm2b_pair_fp16x2( s       & 1u, (s >> 1u) & 1u,  m       & 1u, (m >> 1u) & 1u),
      muse_lm2b_pair_fp16x2((s >> 2u) & 1u, (s >> 3u) & 1u, (m >> 2u) & 1u, (m >> 3u) & 1u),
      muse_lm2b_pair_fp16x2((s >> 4u) & 1u, (s >> 5u) & 1u, (m >> 4u) & 1u, (m >> 5u) & 1u),
      muse_lm2b_pair_fp16x2((s >> 6u) & 1u, (s >> 7u) & 1u, (m >> 6u) & 1u, (m >> 7u) & 1u));
}

// 64B-coalesced K_TILE=512 (16 words/row) hardware simdgroup_half8x8 -> float8x8 2-bit Lloyd-Max GEMM.
// Zero per-block scales inside K-loop; row_scale applied once at store time!
// Grid: ((V + 63) / 64, 1, 1), Block: 128. Threadgroup memory: 18.6 KiB.
kernel void k_muse_lm_head_2b_score_batch(
    constant MuseLmHead2bScoreBatchArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 64;
  if (wg_n >= a.V || a.M <= 0) return;

  threadgroup uint sP0[64][16];
  threadgroup uint sP1[64][16];
  // Aliased 10,880 B: sX[16][68] + sW[64][68], reused as sC[16][64].
  threadgroup uint s_tg[2720];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);
  threadgroup half*  sW = (threadgroup half*)(s_tg + 544);
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);

  const int nblk = a.words_per_row;
  const int K = nblk << 5;
  const int lr8 = int(tid >> 4u);        // 0..7  (8 rows/pass x 8 passes = 64 rows)
  const int lc16 = int(tid & 15u);       // 0..15 (16 uint32 = exact 64B cache line/row!)
  const int wr = int(tid >> 1u);         // 0..63
  const int wb = int(tid & 1u);          // 0..1  (2 blocks = 64 K/sub-iter)
  const int xr = int(tid >> 3u);         // 0..15
  const int xc = int((tid & 7u) << 3u);  // 0, 8, ..., 56

  device const uint4* xrow = (xr < a.M) ? (device const uint4*)(a.x_f16 + ulong(xr) * ulong(K)) : nullptr;

  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const bool has_hi_m = (a.M > 8);
  const int wn = int(sg) * 16;

  // Outer tile: 16 words = 512 K-elements (exact 64B coalesced load on BOTH Plane 0 & Plane 1).
  for (int b_tile = 0; b_tile < nblk; b_tile += 16) {
    const int bc = b_tile + lc16;
    if (bc < nblk) {
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const int r_loc = p * 8 + lr8;
        const int gn = wg_n + r_loc;
        if (gn < a.V) {
          const ulong off = ulong(gn) * ulong(nblk) + ulong(bc);
          sP0[r_loc][lc16] = a.plane0[off];
          sP1[r_loc][lc16] = a.plane1[off];
        } else {
          sP0[r_loc][lc16] = 0u;
          sP1[r_loc][lc16] = 0u;
        }
      }
    } else {
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        sP0[p * 8 + lr8][lc16] = 0u;
        sP1[p * 8 + lr8][lc16] = 0u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sub_lim = min(16, nblk - b_tile);
    for (int sub = 0; sub < sub_lim; sub += 2) {
      const int k0 = (b_tile + sub) << 5;
      const int w_col = wb << 5;
      const int bi = sub + wb;
      *((threadgroup uint4*)(sX + xr * 68 + xc)) =
          (xrow != nullptr && k0 + xc < K) ? xrow[(k0 + xc) >> 3] : uint4(0u);

      threadgroup uint4* sw4 = (threadgroup uint4*)(sW + wr * 68 + w_col);
      if (bi < sub_lim) {
        const uint sw = sP0[wr][bi];
        const uint mw = sP1[wr][bi];
        sw4[0] = muse_lm2b_unpack8_fp16(sw, mw, 0u);
        sw4[1] = muse_lm2b_unpack8_fp16(sw, mw, 8u);
        sw4[2] = muse_lm2b_unpack8_fp16(sw, mw, 16u);
        sw4[3] = muse_lm2b_unpack8_fp16(sw, mw, 24u);
      } else {
        sw4[0] = uint4(0u);
        sw4[1] = uint4(0u);
        sw4[2] = uint4(0u);
        sw4[3] = uint4(0u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int k_lim = min(64, K - k0);
#pragma unroll
      for (int ks = 0; ks < 64; ks += 8) {
        if (ks >= k_lim) break;
        simdgroup_half8x8 fa0, fb0, fb1;
        simdgroup_load(fa0, sX + ks, 68, ulong2(0, 0), false);
        simdgroup_load(fb0, sW + (wn + 0) * 68 + ks, 68, ulong2(0, 0), true);
        simdgroup_load(fb1, sW + (wn + 8) * 68 + ks, 68, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc00, fa0, fb0, acc00);
        simdgroup_multiply_accumulate(acc01, fa0, fb1, acc01);
        if (has_hi_m) {
          simdgroup_half8x8 fa1;
          simdgroup_load(fa1, sX + 8 * 68 + ks, 68, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(acc10, fa1, fb0, acc10);
          simdgroup_multiply_accumulate(acc11, fa1, fb1, acc11);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  simdgroup_store(acc00, sC + wn, 64, ulong2(0, 0), false);
  simdgroup_store(acc01, sC + wn + 8, 64, ulong2(0, 0), false);
  if (has_hi_m) {
    simdgroup_store(acc10, sC + 8 * 64 + wn, 64, ulong2(0, 0), false);
    simdgroup_store(acc11, sC + 8 * 64 + wn + 8, 64, ulong2(0, 0), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 16 * 64; idx += 128) {
    const int gm = idx >> 6;
    const int lc = idx & 63;
    const int gn = wg_n + lc;
    if (gm < a.M && gn < a.V) {
      a.out_scores[ulong(gm) * ulong(a.V) + ulong(gn)] = sC[idx] * f16_to_f32(a.row_scale[gn]);
    }
  }
}

// Single-pass 32x64 2-bit Lloyd-Max GEMM for M = 9..32 (128 threads, 12.0 KiB TG <= 16 KiB).
// Avoids 2 full passes over plane0+plane1 at M=17..32 (15.06 ms vs 19.63 ms 2-pass on M5 Pro).
// Grid: ((V + 63) / 64, 1, 1), Block: 128.
kernel void k_muse_lm_head_2b_score_batch_m32(
    constant MuseLmHead2bScoreBatchArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 64;
  if (wg_n >= a.V || a.M <= 0) return;
  threadgroup uint sP0[64][8];   // 2,048 B
  threadgroup uint sP1[64][8];   // 2,048 B
  threadgroup uint s_tg[2048];   // 8,192 B: sX[32][40] + sW[64][40], aliased w/ sC[32][64]
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);
  threadgroup half*  sW = (threadgroup half*)(s_tg + 640);
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);

  const int nblk = a.words_per_row;
  const int K = nblk << 5;
  const int wm = int(sg >> 1u) * 16;    // 0 or 16
  const int wn = int(sg & 1u) * 32;     // 0 or 32
  const int lr16 = int(tid >> 3u);      // 0..15 (x4 passes = 64 rows)
  const int lc8 = int(tid & 7u);        // 0..7  (8 uint32 = 32B coalesced/row)
  const int wr = int(tid >> 1u);        // 0..63
  const int wh = int(tid & 1u);         // 0..1
  const int xr = int(tid >> 2u);        // 0..31
  const int xc = int((tid & 3u) << 3);  // 0, 8, 16, 24 (16B/thread)

  device const uint4* xrow = (xr < a.M)
      ? (device const uint4*)(a.x_f16 + ulong(xr) * ulong(K)) : nullptr;
  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const bool has_hi_m = (a.M > 16);
  for (int b_tile = 0; b_tile < nblk; b_tile += 8) {
    const int bc = b_tile + lc8;
    if (bc < nblk) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int r_loc = p * 16 + lr16;
        const int gn = wg_n + r_loc;
        if (gn < a.V) {
          const ulong off = ulong(gn) * ulong(nblk) + ulong(bc);
          sP0[r_loc][lc8] = a.plane0[off];
          sP1[r_loc][lc8] = a.plane1[off];
        } else {
          sP0[r_loc][lc8] = 0u;
          sP1[r_loc][lc8] = 0u;
        }
      }
    } else {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        sP0[p * 16 + lr16][lc8] = 0u;
        sP1[p * 16 + lr16][lc8] = 0u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sub_lim = min(8, nblk - b_tile);
    for (int sub = 0; sub < sub_lim; ++sub) {
      const int k0 = (b_tile + sub) << 5;
      *((threadgroup uint4*)(sX + xr * 40 + xc)) =
          (xrow != nullptr && k0 + xc < K) ? xrow[(k0 + xc) >> 3] : uint4(0u);
      threadgroup uint4* sw4 = (threadgroup uint4*)(sW + wr * 40 + (wh << 4));
      const uint sw = sP0[wr][sub], mw = sP1[wr][sub];
      const uint sh = wh * 16u;
      sw4[0] = muse_lm2b_unpack8_fp16(sw, mw, sh);
      sw4[1] = muse_lm2b_unpack8_fp16(sw, mw, sh + 8u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (int ks = 0; ks < 32; ks += 8) {
        simdgroup_half8x8 fa0, fa1;
        simdgroup_load(fa0, sX + (wm + 0) * 40 + ks, 40, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + (wm + 8) * 40 + ks, 40, ulong2(0, 0), false);
        if (wm == 0 || has_hi_m) {
#pragma unroll
          for (int in = 0; in < 4; ++in) {
            simdgroup_half8x8 fb;
            simdgroup_load(fb, sW + (wn + in * 8) * 40 + ks, 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
            simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      simdgroup_store(acc[im][in], sC + (wm + im * 8) * 64 + wn + in * 8, 64, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(tid); idx < 32 * 64; idx += 128) {
    const int gm = idx >> 6;
    const int gn = wg_n + (idx & 63);
    if (gm < a.M && gn < a.V) {
      a.out_scores[ulong(gm) * ulong(a.V) + ulong(gn)] = sC[idx] * f16_to_f32(a.row_scale[gn]);
    }
  }
}

// Single-simdgroup N=16 x M=8 2-bit Lloyd-Max GEMM (M = 2..8, BK=64, 3,264 B TG).
// Replaces 18.6 KiB multi-simdgroup barrier staging with register prefetch and
// simdgroup_barrier-only sync (1.74-1.76x faster on Apple M5 Pro).
// Grid: ((V + 15) / 16, 1, 1), Block: 32.
kernel void k_muse_lm_head_2b_score_batch_1sg_m8(
    constant MuseLmHead2bScoreBatchArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int wg_n = int(tgid.x) * 16;
  if (wg_n >= a.V || a.M <= 0) return;
  threadgroup uint s_tg[816];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);
  threadgroup half*  sW = (threadgroup half*)(s_tg + 272);
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);

  const int nblk = a.words_per_row;
  const int K = nblk << 5;
  const int wr = int(lane >> 1u), wb = int(lane & 1u);
  const int xr = int(lane >> 2u), xc = int((lane & 3u) << 4);
  const bool wok = (wg_n + wr < a.V);
  device const uint* p0 = wok ? (a.plane0 + ulong(wg_n + wr) * ulong(nblk)) : nullptr;
  device const uint* p1 = wok ? (a.plane1 + ulong(wg_n + wr) * ulong(nblk)) : nullptr;
  device const uint4* xp = (xr < a.M) ? (device const uint4*)(a.x_f16 + ulong(xr) * ulong(K)) : nullptr;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint4 px0 = uint4(0u), px1 = uint4(0u);
  uint ps0 = 0u, ps1 = 0u;
  if (nblk > 0) {
    if (xp != nullptr) {
      px0 = (xc < K) ? xp[xc >> 3] : uint4(0u);
      px1 = (xc + 8 < K) ? xp[(xc + 8) >> 3] : uint4(0u);
    }
    if (wok && wb < nblk) { ps0 = p0[wb]; ps1 = p1[wb]; }
  }

  for (int b0 = 0; b0 < nblk; b0 += 2) {
    *((threadgroup uint4*)(sX + xr * 68 + xc + 0)) = px0;
    *((threadgroup uint4*)(sX + xr * 68 + xc + 8)) = px1;
    threadgroup uint4* sw4 = (threadgroup uint4*)(sW + wr * 68 + (wb << 5));
    if (wok && b0 + wb < nblk) {
      sw4[0] = muse_lm2b_unpack8_fp16(ps0, ps1, 0u);
      sw4[1] = muse_lm2b_unpack8_fp16(ps0, ps1, 8u);
      sw4[2] = muse_lm2b_unpack8_fp16(ps0, ps1, 16u);
      sw4[3] = muse_lm2b_unpack8_fp16(ps0, ps1, 24u);
    } else {
      sw4[0] = uint4(0u); sw4[1] = uint4(0u); sw4[2] = uint4(0u); sw4[3] = uint4(0u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int bn = b0 + 2;
    if (bn < nblk) {
      const int kn = bn << 5;
      if (xp != nullptr) {
        px0 = (kn + xc < K) ? xp[(kn + xc) >> 3] : uint4(0u);
        px1 = (kn + xc + 8 < K) ? xp[(kn + xc + 8) >> 3] : uint4(0u);
      }
      if (wok && bn + wb < nblk) { ps0 = p0[bn + wb]; ps1 = p1[bn + wb]; }
      else { ps0 = 0u; ps1 = 0u; }
    }

#pragma unroll
    for (int ks = 0; ks < 64; ks += 8) {
      simdgroup_half8x8 fa, fb0, fb1;
      simdgroup_load(fa, sX + ks, 68, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 68 + ks, 68, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 68 + ks, 68, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, fa, fb0, acc0);
      simdgroup_multiply_accumulate(acc1, fa, fb1, acc1);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, sC, 16, ulong2(0, 0), false);
  simdgroup_store(acc1, sC + 8, 16, ulong2(0, 0), false);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(lane); idx < 8 * 16; idx += 32) {
    const int gm = idx >> 4, gn = wg_n + (idx & 15);
    if (gm < a.M && gn < a.V) {
      a.out_scores[ulong(gm) * ulong(a.V) + ulong(gn)] = sC[idx] * f16_to_f32(a.row_scale[gn]);
    }
  }
}

// Single-simdgroup N=16 x M=16 2-bit Lloyd-Max GEMM (M = 9..16, BK=32, 2,304 B TG).
// Grid: ((V + 15) / 16, 1, 1), Block: 32.
kernel void k_muse_lm_head_2b_score_batch_1sg_m16(
    constant MuseLmHead2bScoreBatchArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int wg_n = int(tgid.x) * 16;
  if (wg_n >= a.V || a.M <= 0) return;
  threadgroup uint s_tg[576];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);
  threadgroup half*  sW = (threadgroup half*)(s_tg + 288);
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);

  const int nblk = a.words_per_row;
  const int K = nblk << 5;
  const int wr = int(lane >> 1u), wh = int(lane & 1u);
  const int xr0 = int(lane >> 2u), xc = int((lane & 3u) << 3);
  const bool wok = (wg_n + wr < a.V);
  device const uint* p0 = wok ? (a.plane0 + ulong(wg_n + wr) * ulong(nblk)) : nullptr;
  device const uint* p1 = wok ? (a.plane1 + ulong(wg_n + wr) * ulong(nblk)) : nullptr;
  device const uint4* xp0 = (xr0 < a.M) ? (device const uint4*)(a.x_f16 + ulong(xr0) * ulong(K)) : nullptr;
  device const uint4* xp1 = (xr0 + 8 < a.M) ? (device const uint4*)(a.x_f16 + ulong(xr0 + 8) * ulong(K)) : nullptr;

  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint4 px0 = uint4(0u), px1 = uint4(0u);
  uint ps0 = 0u, ps1 = 0u;
  if (nblk > 0) {
    if (xp0 != nullptr) px0 = xp0[xc >> 3];
    if (xp1 != nullptr) px1 = xp1[xc >> 3];
    if (wok) { ps0 = p0[0]; ps1 = p1[0]; }
  }

  for (int b = 0; b < nblk; ++b) {
    *((threadgroup uint4*)(sX + xr0 * 36 + xc)) = px0;
    *((threadgroup uint4*)(sX + (xr0 + 8) * 36 + xc)) = px1;
    threadgroup uint4* sw4 = (threadgroup uint4*)(sW + wr * 36 + (wh << 4));
    if (wok) {
      const uint sh = uint(wh) * 16u;
      sw4[0] = muse_lm2b_unpack8_fp16(ps0, ps1, sh);
      sw4[1] = muse_lm2b_unpack8_fp16(ps0, ps1, sh + 8u);
    } else {
      sw4[0] = uint4(0u); sw4[1] = uint4(0u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (b + 1 < nblk) {
      const int kn = (b + 1) << 5;
      if (xp0 != nullptr) px0 = xp0[(kn + xc) >> 3];
      if (xp1 != nullptr) px1 = xp1[(kn + xc) >> 3];
      if (wok) { ps0 = p0[b + 1]; ps1 = p1[b + 1]; }
    }

#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa0, fa1, fb0, fb1;
      simdgroup_load(fa0, sX + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + 8 * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc00, fa0, fb0, acc00);
      simdgroup_multiply_accumulate(acc01, fa0, fb1, acc01);
      simdgroup_multiply_accumulate(acc10, fa1, fb0, acc10);
      simdgroup_multiply_accumulate(acc11, fa1, fb1, acc11);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc00, sC, 16, ulong2(0, 0), false);
  simdgroup_store(acc01, sC + 8, 16, ulong2(0, 0), false);
  simdgroup_store(acc10, sC + 8 * 16, 16, ulong2(0, 0), false);
  simdgroup_store(acc11, sC + 8 * 16 + 8, 16, ulong2(0, 0), false);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(lane); idx < 16 * 16; idx += 32) {
    const int gm = idx >> 4, gn = wg_n + (idx & 15);
    if (gm < a.M && gn < a.V) {
      a.out_scores[ulong(gm) * ulong(a.V) + ulong(gn)] = sC[idx] * f16_to_f32(a.row_scale[gn]);
    }
  }
}

struct MuseLmHeadTopkRadixArgs {
  device const float* scores;
  device const int*   in_ids;
  device const int*   force_ids;
  device const int*   dev_n_force;
  int                 n_force_scalar;
  device int*         out_ids;
  device int*         out_counts;
  device float*       out_margins;
  int                 M;
  int                 N_in;
  int                 K;
  int                 id_stride;
  int                 vocab_size;
};

// Uniform linear-range 1024-bin histogram select (zero float-exponent atomic collisions!).
// Grid: (M, 1, 1), Block: 256. Shared memory: ~4.4 KiB.
kernel void k_muse_lm_head_topk_radix(
    constant MuseLmHeadTopkRadixArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;

  threadgroup atomic_uint s_hist[1024];
  threadgroup float       s_min[8];
  threadgroup float       s_max[8];
  threadgroup int         s_force[256];
  threadgroup uint        s_seen_force[256];
  threadgroup float       s_lo;
  threadgroup float       s_hi;
  threadgroup float       s_gmax;
  threadgroup uint        s_rem;
  threadgroup atomic_uint s_gt;
  threadgroup atomic_uint s_eq;
  threadgroup int         s_done;
  threadgroup int         s_n_force;

  device const float* row = a.scores + ulong(m) * ulong(a.N_in);
  device int* out_row = a.out_ids + ulong(m) * ulong(a.id_stride);

  if (tid == 0u) {
    int nf = (a.force_ids != nullptr) ? ((a.dev_n_force != nullptr) ? (*a.dev_n_force) : a.n_force_scalar) : 0;
    s_n_force = clamp(nf, 0, 256);
    s_rem = uint(max(0, min(a.K, a.N_in)));
    atomic_store_explicit(&s_gt, 0u, memory_order_relaxed);
    atomic_store_explicit(&s_eq, 0u, memory_order_relaxed);
    s_done = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int nf = s_n_force;
  s_force[tid] = (int(tid) < nf) ? a.force_ids[tid] : -1;
  s_seen_force[tid] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (a.N_in <= a.K) {
    const int n_emit = min(a.N_in, a.id_stride);
    for (int i = int(tid); i < n_emit; i += 256) {
      const int tok = (a.in_ids != nullptr) ? a.in_ids[i] : i;
      out_row[i] = tok;
      for (int j = 0; j < nf; ++j) {
        if (s_force[j] == tok) s_seen_force[j] = 1u;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      int wr = n_emit;
      for (int j = 0; j < nf && wr < a.id_stride; ++j) {
        const int fid = s_force[j];
        if (fid >= 0 && fid < a.vocab_size && s_seen_force[j] == 0u) out_row[wr++] = fid;
      }
      if (a.out_counts != nullptr) a.out_counts[m] = wr;
      if (a.out_margins != nullptr) a.out_margins[m] = 1e30f;
    }
    return;
  }

  // Pass 0: min/max (zero atomics, float4 vectorized).
  float lmin = 3.402823466e+38f;
  float lmax = -3.402823466e+38f;
  bool lhas = false;
  const int n4 = a.N_in >> 2;
  device const float4* row4 = (device const float4*)row;
  for (int i = int(tid); i < n4; i += 256) {
    const float4 v = row4[i];
    if (muse_is_finite_f32(v.x)) { lmin = lhas ? min(lmin, v.x) : v.x; lmax = lhas ? max(lmax, v.x) : v.x; lhas = true; }
    if (muse_is_finite_f32(v.y)) { lmin = lhas ? min(lmin, v.y) : v.y; lmax = lhas ? max(lmax, v.y) : v.y; lhas = true; }
    if (muse_is_finite_f32(v.z)) { lmin = lhas ? min(lmin, v.z) : v.z; lmax = lhas ? max(lmax, v.z) : v.z; lhas = true; }
    if (muse_is_finite_f32(v.w)) { lmin = lhas ? min(lmin, v.w) : v.w; lmax = lhas ? max(lmax, v.w) : v.w; lhas = true; }
  }
  for (int i = (n4 << 2) + int(tid); i < a.N_in; i += 256) {
    const float val = row[i];
    if (muse_is_finite_f32(val)) { lmin = lhas ? min(lmin, val) : val; lmax = lhas ? max(lmax, val) : val; lhas = true; }
  }
  const float wmin = simd_min(lhas ? lmin : 3.402823466e+38f);
  const float wmax = simd_max(lhas ? lmax : -3.402823466e+38f);
  if (lane == 0u) { s_min[sg] = wmin; s_max[sg] = wmax; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float gmn = s_min[0], gmx = s_max[0];
    for (int w = 1; w < 8; ++w) { gmn = min(gmn, s_min[w]); gmx = max(gmx, s_max[w]); }
    s_lo = gmn;
    s_hi = gmx;
    s_gmax = gmx;
    if (!(gmx > gmn)) s_done = 1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int pass = 0; pass < 3 && s_done == 0; ++pass) {
    for (int h = int(tid); h < 1024; h += 256) {
      atomic_store_explicit(&s_hist[h], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float lo = s_lo;
    const float hi = s_hi;
    const float span = hi - lo;
    const float inv = (span > 0.0f) ? (1023.0f / span) : 0.0f;
    for (int i = int(tid); i < n4; i += 256) {
      const float4 v = row4[i];
      if (muse_is_finite_f32(v.x) && v.x >= lo && v.x <= hi) {
        const int b = clamp(int((v.x - lo) * inv), 0, 1023);
        atomic_fetch_add_explicit(&s_hist[b], 1u, memory_order_relaxed);
      }
      if (muse_is_finite_f32(v.y) && v.y >= lo && v.y <= hi) {
        const int b = clamp(int((v.y - lo) * inv), 0, 1023);
        atomic_fetch_add_explicit(&s_hist[b], 1u, memory_order_relaxed);
      }
      if (muse_is_finite_f32(v.z) && v.z >= lo && v.z <= hi) {
        const int b = clamp(int((v.z - lo) * inv), 0, 1023);
        atomic_fetch_add_explicit(&s_hist[b], 1u, memory_order_relaxed);
      }
      if (muse_is_finite_f32(v.w) && v.w >= lo && v.w <= hi) {
        const int b = clamp(int((v.w - lo) * inv), 0, 1023);
        atomic_fetch_add_explicit(&s_hist[b], 1u, memory_order_relaxed);
      }
    }
    for (int i = (n4 << 2) + int(tid); i < a.N_in; i += 256) {
      const float val = row[i];
      if (muse_is_finite_f32(val) && val >= lo && val <= hi) {
        const int b = clamp(int((val - lo) * inv), 0, 1023);
        atomic_fetch_add_explicit(&s_hist[b], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint rem = s_rem;
      uint cum = 0u;
      int pick = 0;
      uint pcnt = 0u;
      for (int b = 1023; b >= 0; --b) {
        const uint cnt = atomic_load_explicit(&s_hist[b], memory_order_relaxed);
        if (cum + cnt >= rem) { pick = b; pcnt = cnt; break; }
        cum += cnt;
      }
      const float step = span / 1023.0f;
      const float eps = 1e-6f * max(1.0f, max(fabs(lo), fabs(hi)));
      const float nlo = max(lo, lo + float(pick) * step - eps);
      const float nhi = min(hi, lo + float(pick + 1) * step + eps);
      s_rem = rem - cum;
      s_lo = nlo;
      s_hi = nhi;
      if (pcnt <= 64u || (nhi - nlo) <= eps * 2.0f) s_done = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float thr_lo = s_lo;
  const float thr_hi = s_hi;
  const uint target_k = uint(min(a.K, a.id_stride));

  for (int i = int(tid); i < a.N_in; i += 256) {
    const float val = row[i];
    if (muse_is_finite_f32(val) && val > thr_hi) {
      const uint pos = atomic_fetch_add_explicit(&s_gt, 1u, memory_order_relaxed);
      if (pos < target_k) {
        const int tok = (a.in_ids != nullptr) ? a.in_ids[i] : i;
        out_row[pos] = tok;
        for (int j = 0; j < nf; ++j) {
          if (s_force[j] == tok) s_seen_force[j] = 1u;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n_gt = min(atomic_load_explicit(&s_gt, memory_order_relaxed), target_k);
  if (n_gt < target_k) {
    for (int i = int(tid); i < a.N_in; i += 256) {
      const float val = row[i];
      if (!muse_is_finite_f32(val) || (val >= thr_lo && val <= thr_hi)) {
        const uint p = atomic_fetch_add_explicit(&s_eq, 1u, memory_order_relaxed);
        const uint pos = n_gt + p;
        if (pos < target_k) {
          const int tok = (a.in_ids != nullptr) ? a.in_ids[i] : i;
          out_row[pos] = tok;
          for (int j = 0; j < nf; ++j) {
            if (s_force[j] == tok) s_seen_force[j] = 1u;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    const uint n_eq = atomic_load_explicit(&s_eq, memory_order_relaxed);
    int wr = int(min(n_gt + n_eq, target_k));
    for (int j = 0; j < nf && wr < a.id_stride; ++j) {
      const int fid = s_force[j];
      if (fid >= 0 && fid < a.vocab_size && s_seen_force[j] == 0u) out_row[wr++] = fid;
    }
    if (a.out_counts != nullptr) a.out_counts[m] = wr;
    if (a.out_margins != nullptr) a.out_margins[m] = s_gmax - thr_lo;
  }
}

struct MuseQ8GemvGatherArgs {
  device const uchar*  w_qs;
  device const ushort* w_d;
  int                  d_stride;
  device const int*    cand_ids;
  device const int*    cand_counts;
  int                  id_stride;
  device const char*   x_qs;
  device const float*  x_qd;
  device float*        logits;
  device float*        out_compact_logits;
  int                  M;
  int                  V;
  int                  K;
  int                  apply_softcap;
  float                output_multiplier;
  float                softcap;
};

// Exact Q8_0 SOA x Q8_1 gather on shortlisted rows only + fused softcap scatter and/or compact output.
// Grid: ((id_stride + 3) / 4, M, 1), Block: 128 (4 simdgroups x 1 candidate/sg).
kernel void k_muse_q8_0_gemv_gather(
    constant MuseQ8GemvGatherArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.y);
  const int ci = int(tgid.x) * 4 + int(sg);
  if (m >= a.M) return;
  const int cnt = a.cand_counts[m];
  if (ci >= cnt) return;
  const int tok = a.cand_ids[ulong(m) * ulong(a.id_stride) + ulong(ci)];
  if (tok < 0 || tok >= a.V) return;

  const int nblk = a.K >> 5;
  device const uint4* wq = (device const uint4*)(a.w_qs + ulong(tok) * ulong(a.K));
  device const ushort* wd = a.w_d + ulong(tok) * ulong(a.d_stride);
  device const uint4* xq = (device const uint4*)(a.x_qs + ulong(m) * ulong(a.K));
  device const float* xd = a.x_qd + ulong(m) * ulong(nblk);

  const int blk_off = int(lane >> 1u);
  const int half_i = int(lane & 1u);
  float acc = 0.0f;
  int b = blk_off;
  for (; b + 16 < nblk; b += 32) {
    const int i0 = (b << 1) + half_i;
    const int i1 = ((b + 16) << 1) + half_i;
    const uint4 q0 = wq[i0], q1 = wq[i1];
    const uint4 x0 = xq[i0], x1 = xq[i1];
    acc = fma(f16_to_f32(wd[b]) * xd[b], float(muse_dot_i8x16(q0, x0)), acc);
    acc = fma(f16_to_f32(wd[b + 16]) * xd[b + 16], float(muse_dot_i8x16(q1, x1)), acc);
  }
  for (; b < nblk; b += 16) {
    const int i0 = (b << 1) + half_i;
    acc = fma(f16_to_f32(wd[b]) * xd[b], float(muse_dot_i8x16(wq[i0], xq[i0])), acc);
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    float v = acc;
    if (a.apply_softcap != 0) {
      v *= a.output_multiplier;
      if (a.softcap > 0.0f) v = a.softcap * tanh(v / a.softcap);
    }
    if (a.logits != nullptr) {
      a.logits[ulong(m) * ulong(a.V) + ulong(tok)] = v;
    }
    if (a.out_compact_logits != nullptr) {
      a.out_compact_logits[ulong(m) * ulong(a.id_stride) + ulong(ci)] = v;
    }
  }
}

// ---------------------------------------------------------------------------
// 21. Zero-Overhead Exact-Gate Sparse MLP (M = 1, MXFP4, opt-in via --mlp-sparse-keep).
//     1) k_muse_mxfp4_mlp_gate_m1: exact MXFP4 gate_proj -> silu(g) + 256-bin log histogram
//     2) k_muse_mlp_sparse_select: 1-TG threshold pick -> exact K_keep active neuron indices + self-zero hist
//     3) k_muse_mxfp4_mlp_up_sparse_m1: reads ONLY K_keep rows of up_proj -> act_val[0..K_keep-1]
//     4) k_muse_mxfp4_mlp_down_sparse_m1: reads ONLY K_keep coalesced rows of transposed [H, D] mlp_down_t
//     5) k_muse_mlp_down_sparse_reduce: deterministic P-way partial reduction -> delta[0..D-1]
// ---------------------------------------------------------------------------

inline int muse_sparse_bin(float a) {
  if (!(a > 1e-6f)) return 0;
  return clamp(int((log2(a) + 12.0f) * 32.0f), 1, 511);
}

inline float muse_sparse_bin_lo(int b) {
  return (b <= 0) ? 0.0f : exp2(float(b) * (1.0f / 32.0f) - 12.0f);
}

struct MuseMxfp4MlpGateM1Args {
  device const uchar*  w_qs;       // [2*H, K/2] packed MXFP4 (gate occupies rows [0, H))
  device const uchar*  w_sc;       // [2*H, sc_stride] E8M0 scales
  int                  sc_stride;
  device const ushort* x_f16;      // [K] FP16 activations
  device float*        gate_silu;  // [H] SiLU(gate)
  device atomic_uint*  hist;       // [512] log-scale |silu(g)| histogram (nullable when K_keep >= H)
  int                  H;
  int                  K;
};

// Grid: ((H + 15) / 16, 1, 1), Block: 256.
kernel void k_muse_mxfp4_mlp_gate_m1(
    constant MuseMxfp4MlpGateM1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r0 = (int(tgid.x) * 8 + int(sg)) * 2;
  if (r0 >= a.H) return;

  const int nblk = a.K >> 5;
  const ulong row_w_stride = ulong(nblk);
  device const uint4* x4 = (device const uint4*)a.x_f16;
  device const uint4* wg0 = (device const uint4*)(a.w_qs + ulong(r0) * row_w_stride * 16ul);
  device const uchar* sg0 = a.w_sc + ulong(r0) * ulong(a.sc_stride);

  const bool has1 = (r0 + 1 < a.H);
  float g0 = 0.0f, g1 = 0.0f;
  for (int b = int(lane); b < nblk; b += 32) {
    half4 xh[8];
    muse_load_x_blk32(x4, b, xh);
    g0 = fma(muse_mxfp4_half_scale(sg0[b]), muse_dot_mxfp4_blk32(wg0[b], xh), g0);
    if (has1) {
      g1 = fma(muse_mxfp4_half_scale(sg0[a.sc_stride + b]),
               muse_dot_mxfp4_blk32(wg0[row_w_stride + b], xh), g1);
    }
  }
  g0 = simd_sum(g0);
  if (has1) g1 = simd_sum(g1);
  if (lane == 0u) {
    const float v0 = muse_silu(g0);
    a.gate_silu[r0] = v0;
    if (a.hist != nullptr) {
      atomic_fetch_add_explicit(&a.hist[muse_sparse_bin(fabs(v0))], 1u, memory_order_relaxed);
    }
    if (has1) {
      const float v1 = muse_silu(g1);
      a.gate_silu[r0 + 1] = v1;
      if (a.hist != nullptr) {
        atomic_fetch_add_explicit(&a.hist[muse_sparse_bin(fabs(v1))], 1u, memory_order_relaxed);
      }
    }
  }
}

struct MuseMlpSparseSelectArgs {
  device const float* gate_silu;   // [H] (unused; kept clean for ABI)
  device atomic_uint* hist;        // [512] cleared to 0 by this kernel for next layer
  device float*       tau_out;     // [1] scalar |silu(g)| threshold (bit-exact deterministic)
  int                 H;
  int                 K_keep;
};

// Reads only the 512-bin histogram (2 KB, ZERO scan over H!) -> 1 scalar threshold tau_out[0],
// and self-zeroes hist for the next layer. 100% deterministic (graph_diff = 0.00e+00).
// Grid: (1, 1, 1), Block: 256.
kernel void k_muse_mlp_sparse_select(
    constant MuseMlpSparseSelectArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (a.K_keep >= a.H) {
    atomic_store_explicit(&a.hist[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&a.hist[tid + 256u], 0u, memory_order_relaxed);
    if (tid == 0u) a.tau_out[0] = 0.0f;
    return;
  }
  threadgroup uint s_hist[512];
  s_hist[tid] = atomic_load_explicit(&a.hist[tid], memory_order_relaxed);
  s_hist[tid + 256u] = atomic_load_explicit(&a.hist[tid + 256u], memory_order_relaxed);
  atomic_store_explicit(&a.hist[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&a.hist[tid + 256u], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint cum = 0u;
    int tau_bin = 0;
    for (int b = 511; b >= 0; --b) {
      cum += s_hist[b];
      if (cum >= uint(a.K_keep)) { tau_bin = b; break; }
    }
    a.tau_out[0] = muse_sparse_bin_lo(tau_bin);
  }
}

struct MuseMxfp4MlpUpSparseM1Args {
  device const uchar*  w_qs;       // [2*H, K/2] packed MXFP4 (up occupies rows [H, 2*H))
  device const uchar*  w_sc;       // [2*H, sc_stride] E8M0 scales
  int                  sc_stride;
  device const ushort* x_f16;      // [K] FP16 activations
  device const float*  gate_silu;  // [H] SiLU(gate)
  device const float*  tau_in;     // [1] scalar |silu(g)| threshold
  device float*        act_val;    // [H] SiLU(gate[j]) * dot(up[j], x) or 0.0f when skipped
  int                  H;
  int                  K;
  int                  K_keep;
};

// Direct threshold-gated up_proj (zero index indirection, full GPU parallelism).
// Grid: ((H + 15) / 16, 1, 1), Block: 256 (8 simdgroups, 2 rows/sg).
kernel void k_muse_mxfp4_mlp_up_sparse_m1(
    constant MuseMxfp4MlpUpSparseM1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r0 = (int(tgid.x) * 8 + int(sg)) * 2;
  if (r0 >= a.H) return;

  const float tau = a.tau_in[0];
  const float g0 = a.gate_silu[r0];
  const bool keep0 = (fabs(g0) >= tau);
  const bool has1 = (r0 + 1 < a.H);
  const float g1 = has1 ? a.gate_silu[r0 + 1] : 0.0f;
  const bool keep1 = has1 && (fabs(g1) >= tau);
  if (!keep0 && !keep1) {
    if (lane == 0u) {
      a.act_val[r0] = 0.0f;
      if (has1) a.act_val[r0 + 1] = 0.0f;
    }
    return;
  }

  const int nblk = a.K >> 5;
  const ulong row_w_stride = ulong(nblk);
  const ulong h_w_off = ulong(a.H) * row_w_stride;
  const ulong h_s_off = ulong(a.H) * ulong(a.sc_stride);
  device const uint4* x4 = (device const uint4*)a.x_f16;
  device const uint4* wu0 = (device const uint4*)a.w_qs + h_w_off + ulong(r0) * row_w_stride;
  device const uchar* su0 = a.w_sc + h_s_off + ulong(r0) * ulong(a.sc_stride);

  float u0 = 0.0f, u1 = 0.0f;
  if (keep0 && keep1) {
    for (int b = int(lane); b < nblk; b += 32) {
      half4 xh[8];
      muse_load_x_blk32(x4, b, xh);
      u0 = fma(muse_mxfp4_half_scale(su0[b]), muse_dot_mxfp4_blk32(wu0[b], xh), u0);
      u1 = fma(muse_mxfp4_half_scale(su0[a.sc_stride + b]),
               muse_dot_mxfp4_blk32(wu0[row_w_stride + b], xh), u1);
    }
  } else if (keep0) {
    for (int b = int(lane); b < nblk; b += 32) {
      half4 xh[8];
      muse_load_x_blk32(x4, b, xh);
      u0 = fma(muse_mxfp4_half_scale(su0[b]), muse_dot_mxfp4_blk32(wu0[b], xh), u0);
    }
  } else {
    for (int b = int(lane); b < nblk; b += 32) {
      half4 xh[8];
      muse_load_x_blk32(x4, b, xh);
      u1 = fma(muse_mxfp4_half_scale(su0[a.sc_stride + b]),
               muse_dot_mxfp4_blk32(wu0[row_w_stride + b], xh), u1);
    }
  }
  if (keep0) u0 = simd_sum(u0);
  if (keep1) u1 = simd_sum(u1);
  if (lane == 0u) {
    a.act_val[r0] = keep0 ? (g0 * u0) : 0.0f;
    if (has1) a.act_val[r0 + 1] = keep1 ? (g1 * u1) : 0.0f;
  }
}

struct MuseMxfp4MlpDownSparseM1Args {
  device const uchar* w_qs;        // [H, D/2] transposed MXFP4 mlp_down_t
  device const uchar* w_sc;        // [H, sc_stride] E8M0 scales along D
  int                 sc_stride;
  device const float* act_val;     // [H] 0.0f when skipped (direct indexing, zero indirection)
  device float*       partials;    // [P, D]
  int                 H;
  int                 D;
  int                 P;
};

// Coalesced row-streaming over transposed [H, D] mlp_down_t with zero atomics:
// skips act_val[j] == 0.0f directly; reuses one half4 pair to keep register pressure low.
// Grid: (P, 1, 1), Block: 256.
kernel void k_muse_mxfp4_mlp_down_sparse_m1(
    constant MuseMxfp4MlpDownSparseM1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int p = int(tgid.x);
  if (p >= a.P) return;
  const int nblk = a.D >> 5;
  device const uint4* w_base = (device const uint4*)a.w_qs;
  device float* p_out = a.partials + ulong(p) * ulong(a.D);

  for (int b = int(tid); b < nblk; b += 256) {
    float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float4 acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    for (int j = p; j < a.H; j += a.P) {
      const float av = a.act_val[j];
      if (av == 0.0f) continue;
      const float s = av * muse_mxfp4_half_scale(a.w_sc[ulong(j) * ulong(a.sc_stride) + ulong(b)]);
      const uint4 wq = w_base[ulong(j) * ulong(nblk) + ulong(b)];
      half4 w0, w1;
      muse_unpack_mxfp4_u32_h4(wq.x, w0, w1);
      acc0 = fma(float4(w0), s, acc0); acc1 = fma(float4(w1), s, acc1);
      muse_unpack_mxfp4_u32_h4(wq.y, w0, w1);
      acc2 = fma(float4(w0), s, acc2); acc3 = fma(float4(w1), s, acc3);
      muse_unpack_mxfp4_u32_h4(wq.z, w0, w1);
      acc4 = fma(float4(w0), s, acc4); acc5 = fma(float4(w1), s, acc5);
      muse_unpack_mxfp4_u32_h4(wq.w, w0, w1);
      acc6 = fma(float4(w0), s, acc6); acc7 = fma(float4(w1), s, acc7);
    }
    device float4* dst4 = (device float4*)(p_out + ulong(b << 5));
    dst4[0] = acc0; dst4[1] = acc1; dst4[2] = acc2; dst4[3] = acc3;
    dst4[4] = acc4; dst4[5] = acc5; dst4[6] = acc6; dst4[7] = acc7;
  }
}

struct MuseMlpDownSparseReduceArgs {
  device const float* partials;  // [P, D]
  device float*       out_f32;   // [D]
  int                 D;
  int                 P;
};

// Grid: ((D + 255) / 256, 1, 1), Block: 256.
kernel void k_muse_mlp_down_sparse_reduce(
    constant MuseMlpDownSparseReduceArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int c = int(tgid.x) * 256 + int(tid);
  if (c >= a.D) return;
  float sum = 0.0f;
  for (int p = 0; p < a.P; ++p) {
    sum += a.partials[ulong(p) * ulong(a.D) + ulong(c)];
  }
  a.out_f32[c] = sum;
}

// ===========================================================================
// 20. GPU-Resident Sparse SoloSpec Tree Verify + Sampling + KV Compact Prep.
//     Reads sl_out_ids / sl_out_logits / sl_out_counts straight from GPU memory,
//     walks up to 32 tree nodes matching sample_shortlist_span() semantics:
//       - greedy (temperature <= 1e-6): exact argmax with smallest-id tie-break
//       - stochastic (top_k <= 256): exact descending top-K selection + exp +
//         min_p + top_p + pre-drawn canonical u[depth] CDF pick
//     Writes gm.keep and gm.accepted_path directly into graph_meta_buf_ so
//     k_muse_kv_tree_compact[_tq4] executes immediately in the same command queue
//     with zero intermediate host sync, plus a compact <= 416 B summary struct.
//     Grid: (1, 1, 1), Block: 256. TG SRAM: ~19 KiB (<= 32 KiB).
// ===========================================================================

struct MuseSparseVerifyPlanArgs {
  device const int*   ids;          // [M, id_stride]
  device const float* logits;       // [M, id_stride]
  device const int*   counts;       // [M]
  device int*         out_keep;     // -> GraphMetaHost::keep
  device int*         out_path;     // -> GraphMetaHost::accepted_path[32]
  device int*         out_summary;  // MuseSparseVerifySummary layout (104 ints = 416 B)
  int                 id_stride;
  int                 n_nodes;
  int                 eos_id;
  int                 eot_id;
  int                 max_accept;
  int                 carry_top_k;  // 0..16
  float               temperature;
  float               top_p;
  float               min_p;
  int                 top_k;        // 1..256 (stochastic)
  int                 greedy;       // 1 = argmax, 0 = stochastic
  int                 _pad0;
  int                 parent[32];
  int                 token_ids[32];
  float               pre_u[32];    // canonical u in [0, 1) per depth
};

inline bool muse_sv_better(float av, int aid, float bv, int bid) {
  return (av != bv) ? (av > bv) : (aid < bid);
}

inline void muse_sv_pick_best(
    thread float& bv, thread int& bi, thread int& bidx, thread int& bhave,
    threadgroup float* s_rv, threadgroup int* s_ri,
    threadgroup int* s_rx, threadgroup int* s_rh,
    uint tid, uint lane, uint sg) {
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_down(bv, off);
    const int   oi = simd_shuffle_down(bi, off);
    const int   ox = simd_shuffle_down(bidx, off);
    const int   oh = simd_shuffle_down(bhave, off);
    if (oh != 0 && (bhave == 0 || muse_sv_better(ov, oi, bv, bi))) {
      bv = ov; bi = oi; bidx = ox; bhave = 1;
    }
  }
  if (lane == 0u) {
    s_rv[sg] = bv; s_ri[sg] = bi; s_rx[sg] = bidx; s_rh[sg] = bhave;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    bv = -INFINITY; bi = 0; bidx = 0; bhave = 0;
    for (uint s = 0u; s < 8u; ++s) {
      if (s_rh[s] != 0 && (bhave == 0 || muse_sv_better(s_rv[s], s_ri[s], bv, bi))) {
        bv = s_rv[s]; bi = s_ri[s]; bidx = s_rx[s]; bhave = 1;
      }
    }
  }
}

kernel void k_muse_solospec_sparse_verify(
    constant MuseSparseVerifyPlanArgs& a [[buffer(0)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_v[2048];      // 8 KiB
  threadgroup int   s_id[2048];     // 8 KiB
  threadgroup float s_top_v[256];   // 1 KiB
  threadgroup int   s_top_id[256];  // 1 KiB
  threadgroup float s_rv[8];
  threadgroup int   s_ri[8];
  threadgroup int   s_rx[8];
  threadgroup int   s_rh[8];
  threadgroup int   s_cur_node;
  threadgroup int   s_keep;
  threadgroup int   s_n_acc;
  threadgroup int   s_last_node;
  threadgroup int   s_n_samp;
  threadgroup int   s_fin_eos;
  threadgroup int   s_done;
  threadgroup int   s_stop_sel;
  threadgroup int   s_n_top;
  threadgroup float s_max_l;
  threadgroup int   s_path[32];
  threadgroup int   s_emit[32];

  if (tid == 0u) {
    s_cur_node = 0;
    s_keep = 1;
    s_n_acc = 0;
    s_last_node = 0;
    s_n_samp = 0;
    s_fin_eos = 0;
    s_done = (a.n_nodes <= 0 || a.max_accept <= 0 || a.id_stride <= 0 || a.id_stride > 2048) ? 1 : 0;
    s_path[0] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool is_greedy = (a.greedy != 0 || a.temperature <= 1e-6f);
  const float inv_t = is_greedy ? 0.0f : (1.0f / a.temperature);

  while (s_done == 0) {
    const int cur = s_cur_node;
    const int raw_cnt = a.counts[cur];
    const int cnt = clamp(raw_cnt, 0, a.id_stride);
    device const int* r_ids = a.ids + ulong(cur) * ulong(a.id_stride);
    device const float* r_lg = a.logits + ulong(cur) * ulong(a.id_stride);

    int sampled_tok = 0;
    if (is_greedy || cnt <= 0) {
      float bv = -INFINITY; int bi = 0; int bidx = 0; int bhave = 0;
      for (int i = int(tid); i < cnt; i += 256) {
        const float v = r_lg[i];
        const int id = r_ids[i];
        if (isfinite(v) && (bhave == 0 || muse_sv_better(v, id, bv, bi))) {
          bv = v; bi = id; bidx = i; bhave = 1;
        }
      }
      muse_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
      if (tid == 0u) sampled_tok = (bhave != 0) ? bi : 0;
    } else {
      for (int i = int(tid); i < cnt; i += 256) {
        s_v[i] = r_lg[i];
        s_id[i] = r_ids[i];
      }
      if (tid == 0u) {
        s_stop_sel = 0;
        s_n_top = 0;
        s_max_l = -INFINITY;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int k_lim = clamp(a.top_k, 1, min(256, cnt));
      for (int rank = 0; rank < k_lim; ++rank) {
        float bv = -INFINITY; int bi = 0; int bidx = 0; int bhave = 0;
        for (int i = int(tid); i < cnt; i += 256) {
          const float v = s_v[i];
          const int id = s_id[i];
          if (isfinite(v) && (bhave == 0 || muse_sv_better(v, id, bv, bi))) {
            bv = v; bi = id; bidx = i; bhave = 1;
          }
        }
        muse_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
        if (tid == 0u) {
          if (bhave == 0) {
            s_stop_sel = 1;
          } else if (rank == 0) {
            s_max_l = bv;
            s_top_v[0] = bv;
            s_top_id[0] = bi;
            s_v[bidx] = NAN;
            s_n_top = 1;
          } else if (((bv - s_max_l) * inv_t) <= -20.0f) {
            s_stop_sel = 1;
          } else {
            s_top_v[rank] = bv;
            s_top_id[rank] = bi;
            s_v[bidx] = NAN;
            s_n_top = rank + 1;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_stop_sel != 0) break;
      }

      if (tid == 0u) {
        const int n_top = s_n_top;
        if (n_top <= 0) {
          sampled_tok = 0;
        } else {
          const int best_id = s_top_id[0];
          const float max_l = s_max_l;
          float sum = 0.0f;
          for (int i = 0; i < n_top; ++i) {
            const float p = exp((s_top_v[i] - max_l) * inv_t);
            s_top_v[i] = p;
            sum += p;
          }
          if (!(sum > 0.0f) || !isfinite(sum)) {
            sampled_tok = best_id;
          } else {
            int keep_k = n_top;
            if (a.min_p > 0.0f && keep_k > 1) {
              const float thresh = a.min_p * s_top_v[0];
              int mp = 1;
              while (mp < keep_k && s_top_v[mp] >= thresh) ++mp;
              keep_k = mp;
            }
            if (a.top_p > 0.0f && a.top_p < 1.0f && keep_k > 1) {
              float ktot = 0.0f;
              for (int i = 0; i < keep_k; ++i) ktot += s_top_v[i];
              const float inv_ktot = 1.0f / max(1e-30f, ktot);
              float cum = 0.0f;
              for (int i = 0; i < keep_k; ++i) {
                cum += s_top_v[i] * inv_ktot;
                if (cum >= a.top_p) {
                  keep_k = i + 1;
                  break;
                }
              }
            }
            float ksum = 0.0f;
            for (int i = 0; i < keep_k; ++i) ksum += s_top_v[i];
            float r = a.pre_u[s_n_samp] * ksum;
            sampled_tok = s_top_id[keep_k - 1];
            for (int i = 0; i < keep_k; ++i) {
              r -= s_top_v[i];
              if (r <= 0.0f) {
                sampled_tok = s_top_id[i];
                break;
              }
            }
          }
        }
      }
    }

    if (tid == 0u) {
      const int ns = s_n_samp;
      s_emit[ns] = sampled_tok;
      s_n_samp = ns + 1;
      if (sampled_tok == a.eos_id || sampled_tok == a.eot_id) {
        s_fin_eos = 1;
        s_done = 1;
      } else if (ns + 1 >= a.max_accept) {
        s_done = 1;
      } else {
        int child = -1;
        for (int c = 1; c < a.n_nodes; ++c) {
          if (a.parent[c] == cur && a.token_ids[c] == sampled_tok) {
            child = c;
            break;
          }
        }
        if (child >= 0 && s_keep < 32) {
          s_path[s_keep] = child;
          s_keep = s_keep + 1;
          s_n_acc = s_n_acc + 1;
          s_cur_node = child;
          s_last_node = child;
        } else {
          s_done = 1;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Optional top-K carry extraction from accepted last_node (avoids 128 KB D2H for carry!).
  int carry_cnt = 0;
  if (a.carry_top_k > 0 && s_fin_eos == 0 && a.n_nodes > 0 && a.id_stride <= 2048) {
    const int ln = s_last_node;
    const int cnt = clamp(a.counts[ln], 0, a.id_stride);
    device const int* r_ids = a.ids + ulong(ln) * ulong(a.id_stride);
    device const float* r_lg = a.logits + ulong(ln) * ulong(a.id_stride);
    for (int i = int(tid); i < cnt; i += 256) {
      s_v[i] = r_lg[i];
      s_id[i] = r_ids[i];
    }
    if (tid == 0u) s_stop_sel = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int ck = min(min(a.carry_top_k, 16), cnt);
    for (int rank = 0; rank < ck; ++rank) {
      float bv = -INFINITY; int bi = 0; int bidx = 0; int bhave = 0;
      for (int i = int(tid); i < cnt; i += 256) {
        const float v = s_v[i];
        const int id = s_id[i];
        if (isfinite(v) && (bhave == 0 || muse_sv_better(v, id, bv, bi))) {
          bv = v; bi = id; bidx = i; bhave = 1;
        }
      }
      muse_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
      if (tid == 0u) {
        if (bhave == 0) {
          s_stop_sel = 1;
        } else {
          s_top_v[rank] = bv;
          s_top_id[rank] = bi;
          s_v[bidx] = NAN;
          carry_cnt = rank + 1;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (s_stop_sel != 0) break;
    }
  }

  if (tid == 0u) {
    const int keep = s_keep;
    const int ns = s_n_samp;
    if (a.out_keep != nullptr) a.out_keep[0] = keep;
    if (a.out_path != nullptr) {
      for (int i = 0; i < keep; ++i) a.out_path[i] = s_path[i];
    }
    // Layout matches MuseSparseVerifySummary:
    //   [0]=keep_count [1]=n_accepted [2]=last_node [3]=n_sampled [4]=finished_eos [5]=carry_count
    //   [6..37]=accepted_path[32] [38..69]=emitted_tokens[32]
    //   [70..85]=carry_ids[16] [86..101]=carry_logits[16] (as float bits)
    if (a.out_summary != nullptr) {
      a.out_summary[0] = keep;
      a.out_summary[1] = s_n_acc;
      a.out_summary[2] = s_last_node;
      a.out_summary[3] = ns;
      a.out_summary[4] = s_fin_eos;
      a.out_summary[5] = carry_cnt;
      for (int i = 0; i < 32; ++i) a.out_summary[6 + i] = (i < keep) ? s_path[i] : 0;
      for (int i = 0; i < 32; ++i) a.out_summary[38 + i] = (i < ns) ? s_emit[i] : 0;
      for (int i = 0; i < 16; ++i) {
        a.out_summary[70 + i] = (i < carry_cnt) ? s_top_id[i] : 0;
        a.out_summary[86 + i] = (i < carry_cnt) ? as_type<int>(s_top_v[i]) : 0;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 22. Block-Shared Exact-Gate Sparse MLP for SoloSpec Draft (M <= 16, MXFP4).
//     Scores each neuron by mean |silu(g[m, r])| across the M draft rows (sum_m
//     avoids outlier hijack vs max_m), compacts exact K_keep sorted active IDs
//     deterministically (zero atomics, graph_diff = 0.00e+00), and runs WMMA
//     up_sparse + coalesced transposed [H, D] mlp_down_t down_sparse.
// ---------------------------------------------------------------------------

struct MuseMxfp4MlpGateMnArgs {
  device const uchar*  w_qs;       // [2*H, K/2] packed MXFP4 (gate occupies [0, H))
  device const uchar*  w_sc;       // [2*H, sc_stride] E8M0 scales
  int                  sc_stride;
  device const ushort* x_f16;      // [M, K]
  device float*        gate_silu;  // [M, H]
  device float*        score;      // [H] mean |silu(g)|
  device atomic_uint*  hist;       // [512] nullable when K_keep >= H
  int                  M;
  int                  H;
  int                  K;
};

struct MuseMlpGateScoreArgs {
  device const float* gate_raw;    // [M, H] output of dense mpp_m16 gate_proj
  device float*       gate_silu;   // [M, H]
  device float*       score;       // [H] mean |silu(g)|
  device atomic_uint* hist;        // [512] nullable when K_keep >= H
  int                 M;
  int                 H;
};

// Fuses SiLU + block-mean |SiLU| score + 512-bin histogram after dense mpp_m16 gate_proj.
// Grid: ((H + 255) / 256, 1, 1), Block: 256.
kernel void k_muse_mlp_gate_score(
    constant MuseMlpGateScoreArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int r = int(tgid.x) * 256 + int(tid);
  if (r >= a.H || a.M <= 0) return;
  float ssum = 0.0f;
  for (int m = 0; m < a.M; ++m) {
    const ulong idx = ulong(m) * ulong(a.H) + ulong(r);
    const float v = muse_silu(a.gate_raw[idx]);
    a.gate_silu[idx] = v;
    ssum += fabs(v);
  }
  const float sm = ssum * (1.0f / float(a.M));
  a.score[r] = sm;
  if (a.hist != nullptr) {
    atomic_fetch_add_explicit(&a.hist[muse_sparse_bin(sm)], 1u, memory_order_relaxed);
  }
}

// Grid: ((H + 15) / 16, 1, 1), Block: (M<=8 ? 32 : 64).
template <int NSG>
kernel void k_muse_mxfp4_mlp_gate_wmma_impl(
    constant MuseMxfp4MlpGateMnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 16;
  if (wg_n >= a.H || a.M <= 0) return;

  threadgroup half  sX[NSG * 8 * 68];
  threadgroup half  sW[16 * 68];
  threadgroup float sC[NSG * 8 * 16];

  const int nblk = a.K >> 5;
  const int tid = int(sg) * 32 + int(lane);
  const int wr = int(lane >> 1u), wb = int(lane & 1u);
  const bool wok = (wg_n + wr < a.H);
  device const uint4* wrow = wok
      ? (device const uint4*)(a.w_qs + ulong(wg_n + wr) * ulong(nblk) * 16ul) : nullptr;
  device const uchar* srow = wok
      ? (a.w_sc + ulong(wg_n + wr) * ulong(a.sc_stride)) : nullptr;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const int m_base = int(sg) * 8;
  const int xr = int(lane >> 2u), xc = int((lane & 3u) << 4);
  const int gxr = m_base + xr;
  device const uint4* xrow = (gxr < a.M)
      ? (device const uint4*)(a.x_f16 + ulong(gxr) * ulong(a.K)) : nullptr;

  uint4 px0 = uint4(0u), px1 = uint4(0u), pw = uint4(0u);
  uchar ps = 0u;
  if (nblk > 0) {
    if (xrow != nullptr) {
      px0 = (xc < a.K) ? xrow[xc >> 3] : uint4(0u);
      px1 = (xc + 8 < a.K) ? xrow[(xc + 8) >> 3] : uint4(0u);
    }
    if (sg == 0u && wok && wb < nblk) { pw = wrow[wb]; ps = srow[wb]; }
  }

  for (int b0 = 0; b0 < nblk; b0 += 2) {
    *((threadgroup uint4*)(sX + (m_base + xr) * 68 + xc + 0)) = px0;
    *((threadgroup uint4*)(sX + (m_base + xr) * 68 + xc + 8)) = px1;
    if (sg == 0u) {
      threadgroup half* sw_dst = sW + wr * 68 + (wb << 5);
      if (wok && b0 + wb < nblk) {
        muse_unpack_mxfp4_u4_h4(pw, half(muse_mxfp4_half_scale(ps) * 256.0f), sw_dst);
      } else {
        for (int j = 0; j < 32; j += 4) *((threadgroup half4*)(sw_dst + j)) = half4(0.0h);
      }
    }
    if (NSG > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    else simdgroup_barrier(mem_flags::mem_threadgroup);

    const int bn = b0 + 2;
    if (bn < nblk) {
      const int kn = bn << 5;
      if (xrow != nullptr) {
        px0 = (kn + xc < a.K) ? xrow[(kn + xc) >> 3] : uint4(0u);
        px1 = (kn + xc + 8 < a.K) ? xrow[(kn + xc + 8) >> 3] : uint4(0u);
      }
      if (sg == 0u) {
        if (wok && bn + wb < nblk) { pw = wrow[bn + wb]; ps = srow[bn + wb]; }
        else { pw = uint4(0u); ps = 0u; }
      }
    }

#pragma unroll
    for (int ks = 0; ks < 64; ks += 8) {
      simdgroup_half8x8 fa, fb0, fb1;
      simdgroup_load(fa, sX + m_base * 68 + ks, 68, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 68 + ks, 68, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 68 + ks, 68, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, fa, fb0, acc0);
      simdgroup_multiply_accumulate(acc1, fa, fb1, acc1);
    }
    if (NSG > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    else simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, sC + m_base * 16, 16, ulong2(0, 0), false);
  simdgroup_store(acc1, sC + m_base * 16 + 8, 16, ulong2(0, 0), false);
  if (NSG > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
  else simdgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 16 && wg_n + tid < a.H) {
    const int r = wg_n + tid;
    float ssum = 0.0f;
    for (int m = 0; m < a.M; ++m) {
      const float v = muse_silu(sC[m * 16 + tid] * (1.0f / 256.0f));
      a.gate_silu[ulong(m) * ulong(a.H) + ulong(r)] = v;
      ssum += fabs(v);
    }
    const float sm = ssum * (1.0f / float(a.M));
    a.score[r] = sm;
    if (a.hist != nullptr) {
      atomic_fetch_add_explicit(&a.hist[muse_sparse_bin(sm)], 1u, memory_order_relaxed);
    }
  }
}

template [[host_name("k_muse_mxfp4_mlp_gate_wmma_m8")]]
kernel void k_muse_mxfp4_mlp_gate_wmma_impl<1>(constant MuseMxfp4MlpGateMnArgs&, uint3, uint, uint);
template [[host_name("k_muse_mxfp4_mlp_gate_wmma_m16")]]
kernel void k_muse_mxfp4_mlp_gate_wmma_impl<2>(constant MuseMxfp4MlpGateMnArgs&, uint3, uint, uint);

struct MuseMlpSparseCompactArgs {
  device const float* score;       // [H]
  device atomic_uint* hist;        // [512] self-zeroed for next layer
  device int*         active_ids;  // [K_keep] strictly sorted, deterministic
  int                 H;
  int                 K_keep;
};

// Grid: (1, 1, 1), Block: 256. Zero atomics in emission -> graph_diff = 0.00e+00.
kernel void k_muse_mlp_sparse_compact(
    constant MuseMlpSparseCompactArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint s_hist[512];
  s_hist[tid] = atomic_load_explicit(&a.hist[tid], memory_order_relaxed);
  s_hist[tid + 256u] = atomic_load_explicit(&a.hist[tid + 256u], memory_order_relaxed);
  atomic_store_explicit(&a.hist[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&a.hist[tid + 256u], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup int s_tau_bin;
  threadgroup uint s_gt_total;
  if (tid == 0u) {
    uint cum = 0u, prev = 0u;
    int tb = 0;
    if (a.K_keep < a.H) {
      for (int b = 511; b >= 0; --b) {
        if (cum + s_hist[b] >= uint(a.K_keep)) { tb = b; break; }
        cum += s_hist[b];
      }
      prev = cum;
    }
    s_tau_bin = tb;
    s_gt_total = prev;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (a.K_keep >= a.H) {
    for (int r = int(tid); r < a.H; r += 256) a.active_ids[r] = r;
    return;
  }
  const int tb = s_tau_bin;
  const uint gt_total = s_gt_total;
  const int per = (a.H + 255) >> 8;
  const int r0 = int(tid) * per;
  const int r1 = min(a.H, r0 + per);
  uint c_gt = 0u, c_eq = 0u;
  for (int r = r0; r < r1; ++r) {
    const int b = muse_sparse_bin(a.score[r]);
    if (b > tb) ++c_gt;
    else if (b == tb) ++c_eq;
  }
  threadgroup uint s_pgt[256], s_peq[256];
  s_pgt[tid] = c_gt;
  s_peq[tid] = c_eq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 1u; s < 256u; s <<= 1u) {
    const uint ag = (tid >= s) ? s_pgt[tid - s] : 0u;
    const uint ae = (tid >= s) ? s_peq[tid - s] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_pgt[tid] += ag;
    s_peq[tid] += ae;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint og = s_pgt[tid] - c_gt;
  uint oe = gt_total + (s_peq[tid] - c_eq);
  for (int r = r0; r < r1; ++r) {
    const int b = muse_sparse_bin(a.score[r]);
    if (b > tb) {
      a.active_ids[og++] = r;
    } else if (b == tb && oe < uint(a.K_keep)) {
      a.active_ids[oe++] = r;
    }
  }
}

struct MuseMxfp4MlpUpSparseWmmaArgs {
  device const uchar*  w_qs;       // [2*H, K/2]
  device const uchar*  w_sc;       // [2*H, sc_stride]
  int                  sc_stride;
  device const ushort* x_f16;      // [M, K]
  device const float*  gate_silu;  // [M, H]
  device const int*    active_ids; // [K_keep]
  device ushort*       act_f16;    // [M, K_keep] compact
  int                  M;
  int                  H;
  int                  K;
  int                  K_keep;
};

// Grid: ((K_keep + 15) / 16, 1, 1), Block: (M<=8 ? 32 : 64).
template <int NSG>
kernel void k_muse_mxfp4_mlp_up_sparse_wmma_impl(
    constant MuseMxfp4MlpUpSparseWmmaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_k = int(tgid.x) * 16;
  if (wg_k >= a.K_keep || a.M <= 0) return;

  threadgroup half  sX[NSG * 8 * 68];
  threadgroup half  sW[16 * 68];
  threadgroup float sC[NSG * 8 * 16];
  threadgroup int   sId[16];
  if (sg == 0u && lane < 16u) {
    sId[lane] = (wg_k + int(lane) < a.K_keep) ? a.active_ids[wg_k + int(lane)] : -1;
  }
  if (NSG > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
  else simdgroup_barrier(mem_flags::mem_threadgroup);

  const int nblk = a.K >> 5;
  const int wr = int(lane >> 1u), wb = int(lane & 1u);
  const int row_r = sId[wr];
  const bool wok = (row_r >= 0);
  const ulong up_row = wok ? (ulong(a.H) + ulong(row_r)) : 0ul;
  device const uint4* wrow = wok
      ? (device const uint4*)(a.w_qs + up_row * ulong(nblk) * 16ul) : nullptr;
  device const uchar* srow = wok
      ? (a.w_sc + up_row * ulong(a.sc_stride)) : nullptr;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const int m_base = int(sg) * 8;
  const int xr = int(lane >> 2u), xc = int((lane & 3u) << 4);
  const int gxr = m_base + xr;
  device const uint4* xrow = (gxr < a.M)
      ? (device const uint4*)(a.x_f16 + ulong(gxr) * ulong(a.K)) : nullptr;

  uint4 px0 = uint4(0u), px1 = uint4(0u), pw = uint4(0u);
  uchar ps = 0u;
  if (nblk > 0) {
    if (xrow != nullptr) {
      px0 = (xc < a.K) ? xrow[xc >> 3] : uint4(0u);
      px1 = (xc + 8 < a.K) ? xrow[(xc + 8) >> 3] : uint4(0u);
    }
    if (sg == 0u && wok && wb < nblk) { pw = wrow[wb]; ps = srow[wb]; }
  }

  for (int b0 = 0; b0 < nblk; b0 += 2) {
    *((threadgroup uint4*)(sX + (m_base + xr) * 68 + xc + 0)) = px0;
    *((threadgroup uint4*)(sX + (m_base + xr) * 68 + xc + 8)) = px1;
    if (sg == 0u) {
      threadgroup half* sw_dst = sW + wr * 68 + (wb << 5);
      if (wok && b0 + wb < nblk) {
        muse_unpack_mxfp4_u4_h4(pw, half(muse_mxfp4_half_scale(ps) * 256.0f), sw_dst);
      } else {
        for (int j = 0; j < 32; j += 4) *((threadgroup half4*)(sw_dst + j)) = half4(0.0h);
      }
    }
    if (NSG > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    else simdgroup_barrier(mem_flags::mem_threadgroup);

    const int bn = b0 + 2;
    if (bn < nblk) {
      const int kn = bn << 5;
      if (xrow != nullptr) {
        px0 = (kn + xc < a.K) ? xrow[(kn + xc) >> 3] : uint4(0u);
        px1 = (kn + xc + 8 < a.K) ? xrow[(kn + xc + 8) >> 3] : uint4(0u);
      }
      if (sg == 0u) {
        if (wok && bn + wb < nblk) { pw = wrow[bn + wb]; ps = srow[bn + wb]; }
        else { pw = uint4(0u); ps = 0u; }
      }
    }

#pragma unroll
    for (int ks = 0; ks < 64; ks += 8) {
      simdgroup_half8x8 fa, fb0, fb1;
      simdgroup_load(fa, sX + m_base * 68 + ks, 68, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 68 + ks, 68, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 68 + ks, 68, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, fa, fb0, acc0);
      simdgroup_multiply_accumulate(acc1, fa, fb1, acc1);
    }
    if (NSG > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    else simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, sC + m_base * 16, 16, ulong2(0, 0), false);
  simdgroup_store(acc1, sC + m_base * 16 + 8, 16, ulong2(0, 0), false);
  if (NSG > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
  else simdgroup_barrier(mem_flags::mem_threadgroup);

  const int tid = int(sg) * 32 + int(lane);
  const int nthr = NSG * 32;
  for (int idx = tid; idx < NSG * 8 * 16; idx += nthr) {
    const int gm = idx >> 4;
    const int lc = idx & 15;
    const int row = sId[lc];
    if (gm < a.M && row >= 0) {
      const float u = sC[idx] * (1.0f / 256.0f);
      const float g = a.gate_silu[ulong(gm) * ulong(a.H) + ulong(row)];
      a.act_f16[ulong(gm) * ulong(a.K_keep) + ulong(wg_k + lc)] = f32_to_f16(g * u);
    }
  }
}

template [[host_name("k_muse_mxfp4_mlp_up_sparse_wmma_m8")]]
kernel void k_muse_mxfp4_mlp_up_sparse_wmma_impl<1>(constant MuseMxfp4MlpUpSparseWmmaArgs&, uint3, uint, uint);
template [[host_name("k_muse_mxfp4_mlp_up_sparse_wmma_m16")]]
kernel void k_muse_mxfp4_mlp_up_sparse_wmma_impl<2>(constant MuseMxfp4MlpUpSparseWmmaArgs&, uint3, uint, uint);

struct MuseMxfp4MlpDownSparseWmmaArgs {
  device const uchar*  w_qs;       // [H, D/2] transposed mlp_down_t
  device const uchar*  w_sc;       // [H, sc_stride]
  int                  sc_stride;
  device const ushort* act_f16;    // [M, K_keep] compact
  device const int*    active_ids; // [K_keep]
  device float*        out_f32;    // [P, M, D]
  int                  M;
  int                  D;
  int                  K_keep;
  int                  P;
};

// M<=8: 4 sgs x N=32 = 128 cols (Block=128).
// M<=16: 8 sgs = 2 m-halves x 4 n-quarters of 32 cols = 128 cols (Block=256), acc0..3 only.
// Grid: ((D + 127) / 128, P, 1).
template <int NSG_M>
kernel void k_muse_mxfp4_mlp_down_sparse_k32_impl(
    constant MuseMxfp4MlpDownSparseWmmaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_d = int(tgid.x) * 128;
  const int p = int(tgid.y);
  if (wg_d >= a.D || p >= a.P || a.M <= 0) return;

  constexpr int MTILE = NSG_M * 8;
  constexpr int NTHR = NSG_M * 128;
  threadgroup half  sA[MTILE * 36];
  threadgroup half  sW[32 * 132];
  threadgroup float sC[MTILE * 128];
  threadgroup int   sId[32];

  const int nblk = a.D >> 5;
  const ulong row_w_u4 = ulong(nblk);
  const int tid = int(sg) * 32 + int(lane);
  const int sg_m = (NSG_M == 2) ? int(sg >> 2u) : 0;
  const int sg_n = int(sg & 3u);
  const int col0 = sg_n * 32;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int k_start = p * 32;
  const int k_step = a.P * 32;
  for (int k0 = k_start; k0 < a.K_keep; k0 += k_step) {
    const int klen = min(32, a.K_keep - k0);
    if (tid < 32) sId[tid] = (tid < klen) ? a.active_ids[k0 + tid] : -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = tid; idx < MTILE * 32; idx += NTHR) {
      const int gm = idx >> 5;
      const int kt = idx & 31;
      sA[gm * 36 + kt] = (gm < a.M && kt < klen)
          ? as_type<half>(a.act_f16[ulong(gm) * ulong(a.K_keep) + ulong(k0 + kt)])
          : 0.0h;
    }
    if (tid < 128) {
      const int kt = tid >> 2;
      const int lb = tid & 3;
      const int r = sId[kt];
      const int gb = (wg_d >> 5) + lb;
      threadgroup half* dst = sW + kt * 132 + (lb << 5);
      if (r >= 0 && gb < nblk) {
        device const uint4* wp = (device const uint4*)a.w_qs + ulong(r) * row_w_u4 + ulong(gb);
        const uchar sc = a.w_sc[ulong(r) * ulong(a.sc_stride) + ulong(gb)];
        muse_unpack_mxfp4_u4_h4(*wp, half(muse_mxfp4_half_scale(sc) * 256.0f), dst);
      } else {
        for (int j = 0; j < 32; j += 4) *((threadgroup half4*)(dst + j)) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa, fb0, fb1, fb2, fb3;
      simdgroup_load(fa, sA + (sg_m * 8) * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + ks * 132 + col0 + 0,  132, ulong2(0, 0), false);
      simdgroup_load(fb1, sW + ks * 132 + col0 + 8,  132, ulong2(0, 0), false);
      simdgroup_load(fb2, sW + ks * 132 + col0 + 16, 132, ulong2(0, 0), false);
      simdgroup_load(fb3, sW + ks * 132 + col0 + 24, 132, ulong2(0, 0), false);
      simdgroup_multiply_accumulate(acc0, fa, fb0, acc0);
      simdgroup_multiply_accumulate(acc1, fa, fb1, acc1);
      simdgroup_multiply_accumulate(acc2, fa, fb2, acc2);
      simdgroup_multiply_accumulate(acc3, fa, fb3, acc3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, sC + (sg_m * 8) * 128 + col0 + 0,  128, ulong2(0, 0), false);
  simdgroup_store(acc1, sC + (sg_m * 8) * 128 + col0 + 8,  128, ulong2(0, 0), false);
  simdgroup_store(acc2, sC + (sg_m * 8) * 128 + col0 + 16, 128, ulong2(0, 0), false);
  simdgroup_store(acc3, sC + (sg_m * 8) * 128 + col0 + 24, 128, ulong2(0, 0), false);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float* out_p = a.out_f32 + ulong(p) * ulong(a.M) * ulong(a.D);
  for (int idx = tid; idx < MTILE * 128; idx += NTHR) {
    const int gm = idx >> 7;
    const int gd = wg_d + (idx & 127);
    if (gm < a.M && gd < a.D) out_p[ulong(gm) * ulong(a.D) + ulong(gd)] = sC[idx] * (1.0f / 256.0f);
  }
}

template [[host_name("k_muse_mxfp4_mlp_down_sparse_k32_m8")]]
kernel void k_muse_mxfp4_mlp_down_sparse_k32_impl<1>(constant MuseMxfp4MlpDownSparseWmmaArgs&, uint3, uint, uint);
template [[host_name("k_muse_mxfp4_mlp_down_sparse_k32_m16")]]
kernel void k_muse_mxfp4_mlp_down_sparse_k32_impl<2>(constant MuseMxfp4MlpDownSparseWmmaArgs&, uint3, uint, uint);

struct MuseMlpDownSparseReduceMnArgs {
  device const float* partials;  // [P, M, D]
  device float*       out_f32;   // [M, D]
  int                 M;
  int                 D;
  int                 P;
};

// Grid: ((D + 255) / 256, M, 1), Block: 256.
kernel void k_muse_mlp_down_sparse_reduce_mn(
    constant MuseMlpDownSparseReduceMnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int c = int(tgid.x) * 256 + int(tid);
  const int m = int(tgid.y);
  if (c >= a.D || m >= a.M) return;
  const ulong stride = ulong(a.M) * ulong(a.D);
  const ulong base = ulong(m) * ulong(a.D) + ulong(c);
  float sum = 0.0f;
  for (int p = 0; p < a.P; ++p) sum += a.partials[ulong(p) * stride + base];
  a.out_f32[base] = sum;
}


// ---------------------------------------------------------------------------
// House Tail Hidden-Fusion SoloSpec kernels (exact FP32, zero-spill).
// ---------------------------------------------------------------------------

struct MuseTailFusionNormArgs {
  device const float* x;
  device const float* w;
  device float*       out;
  int                 K;
  int                 D;
  float               eps;
};

// Per-tap non-centered RMSNorm: out[k, c] = x[k, c] * rsqrt(mean(x_k^2) + eps) * w[k, c].
// Grid: (K, 1, 1), Block: 256.
kernel void k_muse_tail_fusion_norm(
    constant MuseTailFusionNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int k = int(tgid.x);
  if (k >= a.K || a.D <= 0) return;
  const ulong off = ulong(k) * ulong(a.D);
  device const float* xk = a.x + off;
  device const float* wk = a.w + off;
  device float* ok = a.out + off;

  float ss = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    const float v = xk[c];
    ss = fma(v, v, ss);
  }
  threadgroup float s_wave[8];
  const float tot = metal_tg_sum256(ss, s_wave, lane, sg);
  const float inv = rsqrt(tot / float(a.D) + a.eps);
  for (int c = int(tid); c < a.D; c += 256) {
    ok[c] = xk[c] * inv * wk[c];
  }
}

struct MuseTailFusionGemvArgs {
  device const float* w;
  device const float* x;
  device float*       y;
  int                 N;
  int                 K;
  int                 apply_silu;
};

// Exact FP32 M=1 GEMV with optional SiLU: y[n] = (apply_silu ? silu(dot) : dot).
// Grid: ((N + 3) / 4, 1, 1), Block: 128 (4 simdgroups, 1 row/sg).
kernel void k_muse_tail_fusion_gemv(
    constant MuseTailFusionGemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x) * 4 + int(sg);
  if (n >= a.N || a.K <= 0) return;
  const ulong row_off = ulong(n) * ulong(a.K);
  float acc = 0.0f;
  if ((a.K & 3) == 0) {
    const int k4 = a.K >> 2;
    device const float4* w4 = (device const float4*)(a.w + row_off);
    device const float4* x4 = (device const float4*)a.x;
    for (int i = int(lane); i < k4; i += 32) {
      acc += dot(w4[i], x4[i]);
    }
  } else {
    device const float* wr = a.w + row_off;
    for (int i = int(lane); i < a.K; i += 32) {
      acc = fma(wr[i], a.x[i], acc);
    }
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    a.y[n] = (a.apply_silu != 0) ? muse_silu(acc) : acc;
  }
}

struct MuseTailFusionGemvBf16Args {
  device const ushort* w_bf16;
  device const float*  x;
  device float*        y;
  int                  N;
  int                  K;
  int                  apply_silu;
};

// BF16-weight M=1 GEMV with optional SiLU for TailFusion fc_down/fc_up (2x less VRAM & BW).
// Grid: ((N + 3) / 4, 1, 1), Block: 128 (4 simdgroups, 1 row/sg).
kernel void k_muse_tail_fusion_gemv_bf16(
    constant MuseTailFusionGemvBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x) * 4 + int(sg);
  if (n >= a.N || a.K <= 0) return;
  const ulong row_off = ulong(n) * ulong(a.K);
  float acc = 0.0f;
  if ((a.K & 3) == 0) {
    const int k4 = a.K >> 2;
    device const uint2* w2 = (device const uint2*)(a.w_bf16 + row_off);
    device const float4* x4 = (device const float4*)a.x;
    for (int i = int(lane); i < k4; i += 32) {
      const uint2 wp = w2[i];
      const float4 wv = float4(bf16_to_f32(ushort(wp.x & 0xFFFFu)),
                               bf16_to_f32(ushort(wp.x >> 16u)),
                               bf16_to_f32(ushort(wp.y & 0xFFFFu)),
                               bf16_to_f32(ushort(wp.y >> 16u)));
      acc += dot(wv, x4[i]);
    }
  } else {
    device const ushort* wr = a.w_bf16 + row_off;
    for (int i = int(lane); i < a.K; i += 32) {
      acc = fma(bf16_to_f32(wr[i]), a.x[i], acc);
    }
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    a.y[n] = (a.apply_silu != 0) ? muse_silu(acc) : acc;
  }
}

struct MuseTailFusionNormInjectArgs {
  device const float* ctx_raw;
  device const float* out_norm_w;
  device const float* pos_emb;
  device const float* slot_gate;
  device const float* slot_conv_w;
  device float*       fused_ctx_out;
  device float*       h_inout;
  int                 B;
  int                 D;
  float               eps;
};

// Non-centered RMSNorm(ctx_raw) * out_norm_w + in-place inject + optional depthwise slot_conv_w [3, D]:
//   pre[j, c] = h[j, c] + pos_emb[j, c] + slot_gate[j, c] * fused_ctx[c]
//   out[j, c] = pre[j, c] + w0[c]*pre[j-1, c] + w1[c]*pre[j, c] + w2[c]*pre[j+1, c]
// Grid: (1, 1, 1), Block: 256.
kernel void k_muse_tail_fusion_norm_inject(
    constant MuseTailFusionNormInjectArgs& a [[buffer(0)]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  if (a.B <= 0 || a.D <= 0) return;
  float ss = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    const float v = a.ctx_raw[c];
    ss = fma(v, v, ss);
  }
  threadgroup float s_wave[8];
  const float tot = metal_tg_sum256(ss, s_wave, lane, sg);
  const float inv = rsqrt(tot / float(a.D) + a.eps);
  for (int c = int(tid); c < a.D; c += 256) {
    const float fc = a.ctx_raw[c] * inv * a.out_norm_w[c];
    if (a.fused_ctx_out != nullptr) a.fused_ctx_out[c] = fc;
    if (a.slot_conv_w == nullptr) {
      for (int j = 0; j < a.B; ++j) {
        const ulong idx = ulong(j) * ulong(a.D) + ulong(c);
        a.h_inout[idx] += a.pos_emb[idx] + a.slot_gate[idx] * fc;
      }
    } else {
      const float w0 = a.slot_conv_w[ulong(c)];
      const float w1 = a.slot_conv_w[ulong(a.D) + ulong(c)];
      const float w2 = a.slot_conv_w[ulong(2) * ulong(a.D) + ulong(c)];
      float prev = 0.0f;
      ulong idx0 = ulong(c);
      float cur = a.h_inout[idx0] + a.pos_emb[idx0] + a.slot_gate[idx0] * fc;
      for (int j = 0; j < a.B; ++j) {
        float next = 0.0f;
        if (j + 1 < a.B) {
          const ulong nidx = ulong(j + 1) * ulong(a.D) + ulong(c);
          next = a.h_inout[nidx] + a.pos_emb[nidx] + a.slot_gate[nidx] * fc;
        }
        const ulong idx = ulong(j) * ulong(a.D) + ulong(c);
        a.h_inout[idx] = fma(w0, prev, fma(w1, cur, fma(w2, next, cur)));
        prev = cur;
        cur = next;
      }
    }
  }
}

struct MuseTailFusionLayerMixArgs {
  device const float* fused_ctx;
  device const float* layer_slot_conv_w;
  device const float* layer_ctx_gate;
  device float*       h_inout;
  int                 B;
  int                 D;
};

// Per-layer residual bidirectional slot conv + fused verifier context re-injection (li >= 1).
// Grid: (1, 1, 1) or ((D + 255) / 256, 1, 1), Block: 256.
kernel void k_muse_tail_fusion_layer_mix(
    constant MuseTailFusionLayerMixArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  if (a.B <= 0 || a.D <= 0) return;
  const int c0 = int(tgid.x) * 256 + int(tid);
  const int c_step = int(grid.x) * 256;
  for (int c = c0; c < a.D; c += c_step) {
    const float fc = a.fused_ctx[c];
    const float w0 = a.layer_slot_conv_w[ulong(c)];
    const float w1 = a.layer_slot_conv_w[ulong(a.D) + ulong(c)];
    const float w2 = a.layer_slot_conv_w[ulong(2) * ulong(a.D) + ulong(c)];
    float prev = 0.0f;
    float cur = a.h_inout[ulong(c)];
    for (int j = 0; j < a.B; ++j) {
      float next = 0.0f;
      if (j + 1 < a.B) {
        next = a.h_inout[ulong(j + 1) * ulong(a.D) + ulong(c)];
      }
      const ulong idx = ulong(j) * ulong(a.D) + ulong(c);
      const float g = a.layer_ctx_gate[idx];
      a.h_inout[idx] = fma(g, fc, fma(w0, prev, fma(w1, cur, fma(w2, next, cur))));
      prev = cur;
      cur = next;
    }
  }
}

struct MuseTailFusionDynConvArgs {
  device const float* x_in;
  device const float* bk_base;
  device const float* dyn_proj;
  device float*       x_out;
  int                 M;
  int                 B_blk;
  int                 D;
  int                 group_size;
};

// Per-layer DFlash-2-style grouped dynamic causal conv for SoloSpec TailFusion.
// Grid: ((D + 255) / 256, M, 1), Block: 256.
kernel void k_muse_tail_fusion_dyn_conv(
    constant MuseTailFusionDynConvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int c = int(tgid.x) * 256 + int(tid);
  const int m = int(tgid.y);
  if (c >= a.D || m >= a.M || a.B_blk <= 0 || a.group_size <= 0) return;

  const int t = m % a.B_blk;
  const int n_groups = a.D / a.group_size;
  const int grp = c / a.group_size;
  device const float* bk0 = a.bk_base;
  device const float* bk1 = a.bk_base + ulong(a.D);
  device const float* dt = a.dyn_proj + ulong(m) * ulong(2 * n_groups);
  const float w0 = bk0[c] + dt[grp];
  const float w1 = bk1[c] + dt[n_groups + grp];

  const ulong idx = ulong(m) * ulong(a.D) + ulong(c);
  const float x_cur = a.x_in[idx];
  const float x_prev = (t > 0) ? a.x_in[idx - ulong(a.D)] : 0.0f;
  a.x_out[idx] = fma(w0, x_cur, w1 * x_prev);
}

struct MuseTailFusionBridgeRmsNormArgs {
  device const float* x;
  device const float* w;
  device float*       out;
  int                 M;
  int                 D;
  float               eps;
};

// Batched non-centered RMSNorm with shared 1D weight w[D] for Core->Readout bridge.
// Grid: (M, 1, 1), Block: 256.
kernel void k_muse_tail_fusion_bridge_rmsnorm(
    constant MuseTailFusionBridgeRmsNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M || a.D <= 0) return;
  const ulong off = ulong(m) * ulong(a.D);
  device const float* xm = a.x + off;
  device float* om = a.out + off;
  float ss = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    const float v = xm[c];
    ss = fma(v, v, ss);
  }
  threadgroup float s_wave[8];
  const float tot = metal_tg_sum256(ss, s_wave, lane, sg);
  const float inv = rsqrt(tot / float(a.D) + a.eps);
  for (int c = int(tid); c < a.D; c += 256) {
    om[c] = xm[c] * inv * a.w[c];
  }
}

struct MuseTailFusionGemmMArgs {
  device const float* w;
  device const float* x;
  device float*       y;
  int                 M;
  int                 N;
  int                 K;
  int                 apply_silu;
  int                 add_residual;
};

// Batched FP32 GEMM for small M (Core->Readout bridge).
// Grid: ((N + 3) / 4, M, 1), Block: 128 (4 simdgroups, 1 output row/sg).
kernel void k_muse_tail_fusion_gemm_m(
    constant MuseTailFusionGemmMArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x) * 4 + int(sg);
  const int m = int(tgid.y);
  if (m >= a.M || n >= a.N || a.K <= 0) return;
  const ulong w_off = ulong(n) * ulong(a.K);
  const ulong x_off = ulong(m) * ulong(a.K);
  float acc = 0.0f;
  if ((a.K & 3) == 0) {
    const int k4 = a.K >> 2;
    device const float4* w4 = (device const float4*)(a.w + w_off);
    device const float4* x4 = (device const float4*)(a.x + x_off);
    for (int i = int(lane); i < k4; i += 32) {
      acc += dot(w4[i], x4[i]);
    }
  } else {
    device const float* wr = a.w + w_off;
    device const float* xr = a.x + x_off;
    for (int i = int(lane); i < a.K; i += 32) {
      acc = fma(wr[i], xr[i], acc);
    }
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    const float v = (a.apply_silu != 0) ? muse_silu(acc) : acc;
    const ulong y_idx = ulong(m) * ulong(a.N) + ulong(n);
    a.y[y_idx] = (a.add_residual != 0) ? (a.y[y_idx] + v) : v;
  }
}

inline void muse_tf_tiled_store_row(
    device float* y,
    int m_row,
    int N,
    int n,
    float acc,
    int apply_silu,
    int add_residual,
    uint lane) {
  acc = simd_sum(acc);
  if (lane == 0u) {
    const float v = (apply_silu != 0) ? muse_silu(acc) : acc;
    const ulong y_idx = ulong(m_row) * ulong(N) + ulong(n);
    y[y_idx] = (add_residual != 0) ? (y[y_idx] + v) : v;
  }
}

// Register-tiled multi-row FP32 GEMM (TM=8): reads each FP32 weight row ONCE per 8 input rows.
// Grid: ((N + 3) / 4, (M + 7) / 8, 1), Block: 128 (4 simdgroups, 1 output row/sg).
kernel void k_muse_tail_fusion_gemm_m_tiled(
    constant MuseTailFusionGemmMArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x) * 4 + int(sg);
  const int m0 = int(tgid.y) * 8;
  if (m0 >= a.M || n >= a.N || a.K <= 0) return;
  const int m_tile = min(8, a.M - m0);
  const ulong w_off = ulong(n) * ulong(a.K);
  const ulong k_sz = ulong(a.K);
  const int mt1 = m_tile - 1;
  device const float* x0 = a.x + ulong(m0) * k_sz;
  device const float* x1 = a.x + ulong(m0 + min(1, mt1)) * k_sz;
  device const float* x2 = a.x + ulong(m0 + min(2, mt1)) * k_sz;
  device const float* x3 = a.x + ulong(m0 + min(3, mt1)) * k_sz;
  if (m_tile <= 4) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if ((a.K & 3) == 0) {
      const int k4 = a.K >> 2;
      device const float4* w4 = (device const float4*)(a.w + w_off);
      device const float4* x4_0 = (device const float4*)x0;
      device const float4* x4_1 = (device const float4*)x1;
      device const float4* x4_2 = (device const float4*)x2;
      device const float4* x4_3 = (device const float4*)x3;
      for (int i = int(lane); i < k4; i += 32) {
        const float4 wv = w4[i];
        a0 += dot(wv, x4_0[i]);
        a1 += dot(wv, x4_1[i]);
        a2 += dot(wv, x4_2[i]);
        a3 += dot(wv, x4_3[i]);
      }
    } else {
      device const float* wr = a.w + w_off;
      for (int i = int(lane); i < a.K; i += 32) {
        const float wf = wr[i];
        a0 = fma(wf, x0[i], a0);
        a1 = fma(wf, x1[i], a1);
        a2 = fma(wf, x2[i], a2);
        a3 = fma(wf, x3[i], a3);
      }
    }
    muse_tf_tiled_store_row(a.y, m0 + 0, a.N, n, a0, a.apply_silu, a.add_residual, lane);
    if (m_tile > 1) muse_tf_tiled_store_row(a.y, m0 + 1, a.N, n, a1, a.apply_silu, a.add_residual, lane);
    if (m_tile > 2) muse_tf_tiled_store_row(a.y, m0 + 2, a.N, n, a2, a.apply_silu, a.add_residual, lane);
    if (m_tile > 3) muse_tf_tiled_store_row(a.y, m0 + 3, a.N, n, a3, a.apply_silu, a.add_residual, lane);
  } else {
    device const float* x4 = a.x + ulong(m0 + min(4, mt1)) * k_sz;
    device const float* x5 = a.x + ulong(m0 + min(5, mt1)) * k_sz;
    device const float* x6 = a.x + ulong(m0 + min(6, mt1)) * k_sz;
    device const float* x7 = a.x + ulong(m0 + min(7, mt1)) * k_sz;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    if ((a.K & 3) == 0) {
      const int k4 = a.K >> 2;
      device const float4* w4 = (device const float4*)(a.w + w_off);
      device const float4* x4_0 = (device const float4*)x0;
      device const float4* x4_1 = (device const float4*)x1;
      device const float4* x4_2 = (device const float4*)x2;
      device const float4* x4_3 = (device const float4*)x3;
      device const float4* x4_4 = (device const float4*)x4;
      device const float4* x4_5 = (device const float4*)x5;
      device const float4* x4_6 = (device const float4*)x6;
      device const float4* x4_7 = (device const float4*)x7;
      for (int i = int(lane); i < k4; i += 32) {
        const float4 wv = w4[i];
        a0 += dot(wv, x4_0[i]);
        a1 += dot(wv, x4_1[i]);
        a2 += dot(wv, x4_2[i]);
        a3 += dot(wv, x4_3[i]);
        a4 += dot(wv, x4_4[i]);
        a5 += dot(wv, x4_5[i]);
        a6 += dot(wv, x4_6[i]);
        a7 += dot(wv, x4_7[i]);
      }
    } else {
      device const float* wr = a.w + w_off;
      for (int i = int(lane); i < a.K; i += 32) {
        const float wf = wr[i];
        a0 = fma(wf, x0[i], a0);
        a1 = fma(wf, x1[i], a1);
        a2 = fma(wf, x2[i], a2);
        a3 = fma(wf, x3[i], a3);
        a4 = fma(wf, x4[i], a4);
        a5 = fma(wf, x5[i], a5);
        a6 = fma(wf, x6[i], a6);
        a7 = fma(wf, x7[i], a7);
      }
    }
    muse_tf_tiled_store_row(a.y, m0 + 0, a.N, n, a0, a.apply_silu, a.add_residual, lane);
    muse_tf_tiled_store_row(a.y, m0 + 1, a.N, n, a1, a.apply_silu, a.add_residual, lane);
    muse_tf_tiled_store_row(a.y, m0 + 2, a.N, n, a2, a.apply_silu, a.add_residual, lane);
    muse_tf_tiled_store_row(a.y, m0 + 3, a.N, n, a3, a.apply_silu, a.add_residual, lane);
    muse_tf_tiled_store_row(a.y, m0 + 4, a.N, n, a4, a.apply_silu, a.add_residual, lane);
    if (m_tile > 5) muse_tf_tiled_store_row(a.y, m0 + 5, a.N, n, a5, a.apply_silu, a.add_residual, lane);
    if (m_tile > 6) muse_tf_tiled_store_row(a.y, m0 + 6, a.N, n, a6, a.apply_silu, a.add_residual, lane);
    if (m_tile > 7) muse_tf_tiled_store_row(a.y, m0 + 7, a.N, n, a7, a.apply_silu, a.add_residual, lane);
  }
}

struct MuseTailFusionGemmMBf16Args {
  device const ushort* w_bf16;
  device const float*  x;
  device float*        y;
  int                  M;
  int                  N;
  int                  K;
  int                  apply_silu;
  int                  add_residual;
};

// Batched BF16-weight GEMM for TailFusion ring commit (fc_down/fc_up stored as BF16).
// Grid: ((N + 3) / 4, M, 1), Block: 128 (4 simdgroups, 1 output row/sg).
kernel void k_muse_tail_fusion_gemm_m_bf16(
    constant MuseTailFusionGemmMBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x) * 4 + int(sg);
  const int m = int(tgid.y);
  if (m >= a.M || n >= a.N || a.K <= 0) return;
  const ulong w_off = ulong(n) * ulong(a.K);
  const ulong x_off = ulong(m) * ulong(a.K);
  float acc = 0.0f;
  if ((a.K & 3) == 0) {
    const int k4 = a.K >> 2;
    device const uint2* w2 = (device const uint2*)(a.w_bf16 + w_off);
    device const float4* x4 = (device const float4*)(a.x + x_off);
    for (int i = int(lane); i < k4; i += 32) {
      const uint2 wp = w2[i];
      const float4 wv = float4(bf16_to_f32(ushort(wp.x & 0xFFFFu)),
                               bf16_to_f32(ushort(wp.x >> 16u)),
                               bf16_to_f32(ushort(wp.y & 0xFFFFu)),
                               bf16_to_f32(ushort(wp.y >> 16u)));
      acc += dot(wv, x4[i]);
    }
  } else {
    device const ushort* wr = a.w_bf16 + w_off;
    device const float* xr = a.x + x_off;
    for (int i = int(lane); i < a.K; i += 32) {
      acc = fma(bf16_to_f32(wr[i]), xr[i], acc);
    }
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    const float v = (a.apply_silu != 0) ? muse_silu(acc) : acc;
    const ulong y_idx = ulong(m) * ulong(a.N) + ulong(n);
    a.y[y_idx] = (a.add_residual != 0) ? (a.y[y_idx] + v) : v;
  }
}

struct MuseTailFusionGemmMBf16TiledArgs {
  device const ushort* w_bf16;
  device const float*  x;
  device float*        y;
  device const int*    dev_kp;
  int                  M;
  int                  V_b;
  int                  N;
  int                  K;
  int                  apply_silu;
  int                  add_residual;
};

// Register-tiled multi-row BF16-weight GEMM with optional device-driven active-row cap.
// Reads each BF16 weight row once per TM=8 tile across up to 8 FP32 input rows using explicit
// scalar accumulators (zero dynamic local array indexing).
// Grid: ((N + 3) / 4, (M + 7) / 8, 1), Block: 128 (4 simdgroups, 1 output row/sg).
kernel void k_muse_tail_fusion_gemm_m_bf16_tiled(
    constant MuseTailFusionGemmMBf16TiledArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x) * 4 + int(sg);
  const int m_eff = (a.dev_kp != nullptr) ? min(max(1, min(a.V_b, *a.dev_kp)), a.M) : a.M;
  const int m0 = int(tgid.y) * 8;
  if (m0 >= m_eff || n >= a.N || a.K <= 0) return;

  const int m_tile = min(8, m_eff - m0);
  const ulong w_off = ulong(n) * ulong(a.K);
  const ulong k_sz = ulong(a.K);
  if (m_tile == 1) {
    float a0 = 0.0f;
    device const float* x0 = a.x + ulong(m0) * k_sz;
    if ((a.K & 3) == 0) {
      const int k4 = a.K >> 2;
      device const uint2* w2 = (device const uint2*)(a.w_bf16 + w_off);
      device const float4* x4_0 = (device const float4*)x0;
      for (int i = int(lane); i < k4; i += 32) {
        const uint2 wp = w2[i];
        const float4 wv = float4(bf16_to_f32(ushort(wp.x & 0xFFFFu)),
                                 bf16_to_f32(ushort(wp.x >> 16u)),
                                 bf16_to_f32(ushort(wp.y & 0xFFFFu)),
                                 bf16_to_f32(ushort(wp.y >> 16u)));
        a0 += dot(wv, x4_0[i]);
      }
    } else {
      device const ushort* wr = a.w_bf16 + w_off;
      for (int i = int(lane); i < a.K; i += 32) {
        a0 = fma(bf16_to_f32(wr[i]), x0[i], a0);
      }
    }
    muse_tf_tiled_store_row(a.y, m0, a.N, n, a0, a.apply_silu, a.add_residual, lane);
  } else if (m_tile <= 4) {
    const int mt1 = m_tile - 1;
    device const float* x0 = a.x + ulong(m0) * k_sz;
    device const float* x1 = a.x + ulong(m0 + min(1, mt1)) * k_sz;
    device const float* x2 = a.x + ulong(m0 + min(2, mt1)) * k_sz;
    device const float* x3 = a.x + ulong(m0 + min(3, mt1)) * k_sz;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if ((a.K & 3) == 0) {
      const int k4 = a.K >> 2;
      device const uint2* w2 = (device const uint2*)(a.w_bf16 + w_off);
      device const float4* x4_0 = (device const float4*)x0;
      device const float4* x4_1 = (device const float4*)x1;
      device const float4* x4_2 = (device const float4*)x2;
      device const float4* x4_3 = (device const float4*)x3;
      for (int i = int(lane); i < k4; i += 32) {
        const uint2 wp = w2[i];
        const float4 wv = float4(bf16_to_f32(ushort(wp.x & 0xFFFFu)),
                                 bf16_to_f32(ushort(wp.x >> 16u)),
                                 bf16_to_f32(ushort(wp.y & 0xFFFFu)),
                                 bf16_to_f32(ushort(wp.y >> 16u)));
        a0 += dot(wv, x4_0[i]);
        a1 += dot(wv, x4_1[i]);
        a2 += dot(wv, x4_2[i]);
        a3 += dot(wv, x4_3[i]);
      }
    } else {
      device const ushort* wr = a.w_bf16 + w_off;
      for (int i = int(lane); i < a.K; i += 32) {
        const float wf = bf16_to_f32(wr[i]);
        a0 = fma(wf, x0[i], a0);
        a1 = fma(wf, x1[i], a1);
        a2 = fma(wf, x2[i], a2);
        a3 = fma(wf, x3[i], a3);
      }
    }
    muse_tf_tiled_store_row(a.y, m0 + 0, a.N, n, a0, a.apply_silu, a.add_residual, lane);
    if (m_tile > 1) muse_tf_tiled_store_row(a.y, m0 + 1, a.N, n, a1, a.apply_silu, a.add_residual, lane);
    if (m_tile > 2) muse_tf_tiled_store_row(a.y, m0 + 2, a.N, n, a2, a.apply_silu, a.add_residual, lane);
    if (m_tile > 3) muse_tf_tiled_store_row(a.y, m0 + 3, a.N, n, a3, a.apply_silu, a.add_residual, lane);
  } else {
    const int mt1 = m_tile - 1;
    device const float* x0 = a.x + ulong(m0) * k_sz;
    device const float* x1 = a.x + ulong(m0 + min(1, mt1)) * k_sz;
    device const float* x2 = a.x + ulong(m0 + min(2, mt1)) * k_sz;
    device const float* x3 = a.x + ulong(m0 + min(3, mt1)) * k_sz;
    device const float* x4 = a.x + ulong(m0 + min(4, mt1)) * k_sz;
    device const float* x5 = a.x + ulong(m0 + min(5, mt1)) * k_sz;
    device const float* x6 = a.x + ulong(m0 + min(6, mt1)) * k_sz;
    device const float* x7 = a.x + ulong(m0 + min(7, mt1)) * k_sz;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    if ((a.K & 3) == 0) {
      const int k4 = a.K >> 2;
      device const uint2* w2 = (device const uint2*)(a.w_bf16 + w_off);
      device const float4* x4_0 = (device const float4*)x0;
      device const float4* x4_1 = (device const float4*)x1;
      device const float4* x4_2 = (device const float4*)x2;
      device const float4* x4_3 = (device const float4*)x3;
      device const float4* x4_4 = (device const float4*)x4;
      device const float4* x4_5 = (device const float4*)x5;
      device const float4* x4_6 = (device const float4*)x6;
      device const float4* x4_7 = (device const float4*)x7;
      for (int i = int(lane); i < k4; i += 32) {
        const uint2 wp = w2[i];
        const float4 wv = float4(bf16_to_f32(ushort(wp.x & 0xFFFFu)),
                                 bf16_to_f32(ushort(wp.x >> 16u)),
                                 bf16_to_f32(ushort(wp.y & 0xFFFFu)),
                                 bf16_to_f32(ushort(wp.y >> 16u)));
        a0 += dot(wv, x4_0[i]);
        a1 += dot(wv, x4_1[i]);
        a2 += dot(wv, x4_2[i]);
        a3 += dot(wv, x4_3[i]);
        a4 += dot(wv, x4_4[i]);
        a5 += dot(wv, x4_5[i]);
        a6 += dot(wv, x4_6[i]);
        a7 += dot(wv, x4_7[i]);
      }
    } else {
      device const ushort* wr = a.w_bf16 + w_off;
      for (int i = int(lane); i < a.K; i += 32) {
        const float wf = bf16_to_f32(wr[i]);
        a0 = fma(wf, x0[i], a0);
        a1 = fma(wf, x1[i], a1);
        a2 = fma(wf, x2[i], a2);
        a3 = fma(wf, x3[i], a3);
        a4 = fma(wf, x4[i], a4);
        a5 = fma(wf, x5[i], a5);
        a6 = fma(wf, x6[i], a6);
        a7 = fma(wf, x7[i], a7);
      }
    }
    muse_tf_tiled_store_row(a.y, m0 + 0, a.N, n, a0, a.apply_silu, a.add_residual, lane);
    muse_tf_tiled_store_row(a.y, m0 + 1, a.N, n, a1, a.apply_silu, a.add_residual, lane);
    muse_tf_tiled_store_row(a.y, m0 + 2, a.N, n, a2, a.apply_silu, a.add_residual, lane);
    muse_tf_tiled_store_row(a.y, m0 + 3, a.N, n, a3, a.apply_silu, a.add_residual, lane);
    muse_tf_tiled_store_row(a.y, m0 + 4, a.N, n, a4, a.apply_silu, a.add_residual, lane);
    if (m_tile > 5) muse_tf_tiled_store_row(a.y, m0 + 5, a.N, n, a5, a.apply_silu, a.add_residual, lane);
    if (m_tile > 6) muse_tf_tiled_store_row(a.y, m0 + 6, a.N, n, a6, a.apply_silu, a.add_residual, lane);
    if (m_tile > 7) muse_tf_tiled_store_row(a.y, m0 + 7, a.N, n, a7, a.apply_silu, a.add_residual, lane);
  }
}

struct MuseTailFusionCopyArgs {
  device const float* src;
  device float*       dst;
  int                 src_off_elems;
  int                 n_elems;
};

// Copies n_elems floats on GPU: dst[i] = src[src_off_elems + i].
// Grid: ((n_elems + 255) / 256, 1, 1), Block: 256.
kernel void k_muse_tail_fusion_copy(
    constant MuseTailFusionCopyArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int i = int(tgid.x) * 256 + int(tid);
  if (i >= a.n_elems) return;
  a.dst[i] = a.src[a.src_off_elems + i];
}

struct MuseTailFusionCopyFromPathArgs {
  device const float* src;
  device float*       dst;
  device const int*   dev_path;
  device const int*   dev_keep;
  int                 row_base;
  int                 V_b;
  int                 n_elems;
};

// Fused TailFusion accepted-tap copy driven directly from TreeVerify's device path & keep:
//   last_node = clamp(dev_path[clamp(*dev_keep, 1, V_b) - 1], 0, V_b - 1)
//   dst[i] = src[(row_base + last_node) * n_elems + i]
// Grid: ((n_elems + 255) / 256, 1, 1), Block: 256.
kernel void k_muse_tail_fusion_copy_from_path(
    constant MuseTailFusionCopyFromPathArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int i = int(tgid.x) * 256 + int(tid);
  if (i >= a.n_elems || a.V_b <= 0) return;
  const int kp = max(1, min(a.V_b, *a.dev_keep));
  const int last_node = max(0, min(a.V_b - 1, a.dev_path[kp - 1]));
  const ulong src_off = ulong(a.row_base + last_node) * ulong(a.n_elems);
  a.dst[i] = a.src[src_off + ulong(i)];
}

struct MuseTailFusionNormBatchArgs {
  device const float* x;
  device const float* w;
  device float*       out;
  int                 M;
  int                 K;
  int                 D;
  float               eps;
};

// Batched per-tap non-centered RMSNorm for TapCrossAttn ring commit.
// Grid: (K, M, 1), Block: 256.
kernel void k_muse_tail_fusion_norm_batch(
    constant MuseTailFusionNormBatchArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int k = int(tgid.x);
  const int m = int(tgid.y);
  if (m >= a.M || k >= a.K || a.D <= 0) return;
  const ulong w_off = ulong(k) * ulong(a.D);
  const ulong x_off = (ulong(m) * ulong(a.K) + ulong(k)) * ulong(a.D);
  device const float* xk = a.x + x_off;
  device const float* wk = a.w + w_off;
  device float* ok = a.out + x_off;

  float ss = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    const float v = xk[c];
    ss = fma(v, v, ss);
  }
  threadgroup float s_wave[8];
  const float tot = metal_tg_sum256(ss, s_wave, lane, sg);
  const float inv = rsqrt(tot / float(a.D) + a.eps);
  for (int c = int(tid); c < a.D; c += 256) {
    ok[c] = xk[c] * inv * wk[c];
  }
}

struct MuseTailFusionGatherPathTapsArgs {
  device const float* src;
  device float*       dst;
  device const int*   dev_path;
  device const int*   dev_kp;
  int                 row_base;
  int                 V_b;
  int                 in_d;
  int                 max_cap;
};

// Gathers the last n_eff = min(clamp(*dev_kp, 1, V_b), max_cap) accepted-path raw tap rows.
// Grid: ((in_d + 255) / 256, max_cap, 1), Block: 256.
kernel void k_muse_tail_fusion_gather_path_taps(
    constant MuseTailFusionGatherPathTapsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int i = int(tgid.x) * 256 + int(tid);
  const int k = int(tgid.y);
  if (i >= a.in_d || k >= a.max_cap || a.V_b <= 0 || a.max_cap <= 0) return;
  const int kp = max(1, min(a.V_b, *a.dev_kp));
  const int n_eff = min(kp, a.max_cap);
  if (k >= n_eff) return;
  const int nid = max(0, min(a.V_b - 1, a.dev_path[kp - n_eff + k]));
  const ulong src_off = ulong(a.row_base + nid) * ulong(a.in_d);
  a.dst[ulong(k) * ulong(a.in_d) + ulong(i)] = a.src[src_off + ulong(i)];
}

struct MuseTailFusionRingStoreBf16Args {
  device const float* k_f32;
  device const float* v_f32;
  device ushort*      ring_bf16;
  device const int*   dev_kp;
  int                 layer_idx;
  int                 W;
  int                 d_tap;
  int                 max_cap;
  int                 V_b;
  int                 base_pos;
};

// Writes projected K_tap/V_tap F32 rows into a slot's BF16 rolling ring [L, W, 2, d_tap].
// Grid: ((d_tap + 255) / 256, max_cap, 1), Block: 256.
kernel void k_muse_tail_fusion_ring_store_bf16(
    constant MuseTailFusionRingStoreBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int c = int(tgid.x) * 256 + int(tid);
  const int k = int(tgid.y);
  if (c >= a.d_tap || k >= a.max_cap || a.W <= 0 || a.layer_idx < 0 || a.max_cap <= 0) return;
  int pos_k = a.base_pos + k;
  if (a.dev_kp != nullptr) {
    const int kp = max(1, min(a.V_b, *a.dev_kp));
    const int n_eff = min(kp, a.max_cap);
    if (k >= n_eff) return;
    pos_k = a.base_pos + (kp - n_eff) + k;
  }
  const int ridx = pos_k % a.W;
  const ulong src_idx = ulong(k) * ulong(a.d_tap) + ulong(c);
  const ulong dst_off =
      ((ulong(a.layer_idx) * ulong(a.W) + ulong(ridx)) * 2ul) * ulong(a.d_tap) + ulong(c);
  a.ring_bf16[dst_off] = f32_to_bf16(a.k_f32[src_idx]);
  a.ring_bf16[dst_off + ulong(a.d_tap)] = f32_to_bf16(a.v_f32[src_idx]);
}

struct MuseTailFusionTapAttnArgs {
  device const float*  q;
  device const ulong*  row_ring_ptrs;
  device const int*    row_ring_pos;
  device const int*    row_j;
  device const float*  rel_bias_l;
  device float*        out;
  int                  M;
  int                  H;
  int                  hd;
  int                  W;
  int                  layer_idx;
  float                scale;
};

// Rolling multi-position fused-tap cross-attention (TapCrossAttn), online softmax.
// Grid: (H, M, 1), Block: 32 (1 simdgroup per (head, draft row)).
kernel void k_muse_tail_fusion_tap_attn(
    constant MuseTailFusionTapAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int h = int(tgid.x);
  const int m = int(tgid.y);
  if (h >= a.H || m >= a.M || a.hd <= 0 || a.W <= 0 || a.layer_idx < 0) return;
  const int li = int(lane);
  const int d_tap = a.H * a.hd;
  const ulong q_off = ulong(m) * ulong(d_tap) + ulong(h) * ulong(a.hd);
  device const float* q_row = a.q + q_off;
  device float* o_row = a.out + q_off;

  const ulong ring_va = a.row_ring_ptrs[m];
  const int win_pos = a.row_ring_pos[m];
  if (ring_va == 0ul || win_pos <= 0) {
    for (int i = li; i < a.hd; i += 32) o_row[i] = 0.0f;
    return;
  }

  const int W_eff = min(win_pos, a.W);
  const int start_p = win_pos - W_eff;
  const int j = a.row_j[m];
  const int rb_max = a.W + 15;
  device const ushort* ring_l =
      (device const ushort*)ring_va + ulong(a.layer_idx) * ulong(a.W) * 2ul * ulong(d_tap);
  device const float* rb_row = a.rel_bias_l + ulong(h) * ulong(a.W + 16);

  if (a.hd <= 128) {
    const int i0 = li;
    const int i1 = li + 32;
    const int i2 = li + 64;
    const int i3 = li + 96;
    const float q0 = (i0 < a.hd) ? q_row[i0] : 0.0f;
    const float q1 = (i1 < a.hd) ? q_row[i1] : 0.0f;
    const float q2 = (i2 < a.hd) ? q_row[i2] : 0.0f;
    const float q3 = (i3 < a.hd) ? q_row[i3] : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    for (int w = 0; w < W_eff; ++w) {
      const int ridx = (start_p + w) % a.W;
      device const ushort* k_row =
          ring_l + (ulong(ridx) * 2ul) * ulong(d_tap) + ulong(h) * ulong(a.hd);
      device const ushort* v_row = k_row + ulong(d_tap);
      float dot = 0.0f;
      if (i0 < a.hd) dot = fma(q0, as_type<float>(uint(k_row[i0]) << 16), dot);
      if (i1 < a.hd) dot = fma(q1, as_type<float>(uint(k_row[i1]) << 16), dot);
      if (i2 < a.hd) dot = fma(q2, as_type<float>(uint(k_row[i2]) << 16), dot);
      if (i3 < a.hd) dot = fma(q3, as_type<float>(uint(k_row[i3]) << 16), dot);
      dot = simd_sum(dot);
      int dist = min((W_eff - w) + j, rb_max);
      const float sc = fma(dot, a.scale, rb_row[dist]);
      const float n_max = (w == 0) ? sc : max(m_max, sc);
      const float alpha = (w == 0) ? 0.0f : exp(m_max - n_max);
      const float p = exp(sc - n_max);
      m_max = n_max;
      l_sum = fma(l_sum, alpha, p);
      if (i0 < a.hd) o0 = fma(o0, alpha, p * as_type<float>(uint(v_row[i0]) << 16));
      if (i1 < a.hd) o1 = fma(o1, alpha, p * as_type<float>(uint(v_row[i1]) << 16));
      if (i2 < a.hd) o2 = fma(o2, alpha, p * as_type<float>(uint(v_row[i2]) << 16));
      if (i3 < a.hd) o3 = fma(o3, alpha, p * as_type<float>(uint(v_row[i3]) << 16));
    }
    const float inv_l = 1.0f / l_sum;
    if (i0 < a.hd) o_row[i0] = o0 * inv_l;
    if (i1 < a.hd) o_row[i1] = o1 * inv_l;
    if (i2 < a.hd) o_row[i2] = o2 * inv_l;
    if (i3 < a.hd) o_row[i3] = o3 * inv_l;
    return;
  }

  float m_max = -3.402823466e+38f;
  float l_sum = 0.0f;
  for (int w = 0; w < W_eff; ++w) {
    const int ridx = (start_p + w) % a.W;
    device const ushort* k_row =
        ring_l + (ulong(ridx) * 2ul) * ulong(d_tap) + ulong(h) * ulong(a.hd);
    float dot = 0.0f;
    for (int i = li; i < a.hd; i += 32) {
      dot = fma(q_row[i], as_type<float>(uint(k_row[i]) << 16), dot);
    }
    dot = simd_sum(dot);
    int dist = min((W_eff - w) + j, rb_max);
    const float sc = fma(dot, a.scale, rb_row[dist]);
    const float n_max = (w == 0) ? sc : max(m_max, sc);
    const float alpha = (w == 0) ? 0.0f : exp(m_max - n_max);
    m_max = n_max;
    l_sum = fma(l_sum, alpha, exp(sc - n_max));
  }
  const float inv_l = 1.0f / l_sum;
  for (int c0 = 0; c0 < a.hd; c0 += 128) {
    const int i0 = c0 + li;
    const int i1 = c0 + li + 32;
    const int i2 = c0 + li + 64;
    const int i3 = c0 + li + 96;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int w = 0; w < W_eff; ++w) {
      const int ridx = (start_p + w) % a.W;
      device const ushort* k_row =
          ring_l + (ulong(ridx) * 2ul) * ulong(d_tap) + ulong(h) * ulong(a.hd);
      device const ushort* v_row = k_row + ulong(d_tap);
      float dot = 0.0f;
      for (int i = li; i < a.hd; i += 32) {
        dot = fma(q_row[i], as_type<float>(uint(k_row[i]) << 16), dot);
      }
      dot = simd_sum(dot);
      int dist = min((W_eff - w) + j, rb_max);
      const float p = exp(fma(dot, a.scale, rb_row[dist]) - m_max) * inv_l;
      if (i0 < a.hd) o0 = fma(p, as_type<float>(uint(v_row[i0]) << 16), o0);
      if (i1 < a.hd) o1 = fma(p, as_type<float>(uint(v_row[i1]) << 16), o1);
      if (i2 < a.hd) o2 = fma(p, as_type<float>(uint(v_row[i2]) << 16), o2);
      if (i3 < a.hd) o3 = fma(p, as_type<float>(uint(v_row[i3]) << 16), o3);
    }
    if (i0 < a.hd) o_row[i0] = o0;
    if (i1 < a.hd) o_row[i1] = o1;
    if (i2 < a.hd) o_row[i2] = o2;
    if (i3 < a.hd) o_row[i3] = o3;
  }
}

struct MuseSoloSpecRefineSoftCarryArgs {
  device const float* topk_vals;
  device const int*   topk_ids;
  device int*         soft_toks;
  device float*       soft_probs;
  device int*         soft_cnts;
  int                 B;
  int                 Ktop;
  int                 Kcarry;
  int                 Kmax;
};

// In-block soft-embedding refine: Grid: (C * (B - 1), 1, 1), Block: 32.
kernel void k_muse_solospec_refine_soft_carry(
    constant MuseSoloSpecRefineSoftCarryArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  if (a.B <= 1 || a.Ktop <= 0 || a.Kcarry <= 0 || a.Kmax <= 0) return;
  const int idx = int(tgid.x);
  const int b = idx / (a.B - 1);
  const int j = 1 + (idx % (a.B - 1));
  const int src_row = b * a.B + (j - 1);
  const int dst_row = b * a.B + j;
  const int K = min(32, min(a.Kcarry, min(a.Ktop, a.Kmax)));
  const int li = int(lane);

  int tok = -1;
  float val = -1e30f;
  bool valid = false;
  if (li < K) {
    tok = a.topk_ids[ulong(src_row) * ulong(a.Ktop) + ulong(li)];
    val = a.topk_vals[ulong(src_row) * ulong(a.Ktop) + ulong(li)];
    valid = (tok >= 0 && isfinite(val));
    if (!valid) val = -1e30f;
  }
  const float mx = simd_max(val);
  const float e = valid ? exp(val - mx) : 0.0f;
  const float sum = simd_sum(e);
  if (sum > 0.0f) {
    if (li < K) {
      const ulong dst_off = ulong(dst_row) * ulong(a.Kmax) + ulong(li);
      a.soft_toks[dst_off] = valid ? tok : 0;
      a.soft_probs[dst_off] = valid ? (e / sum) : 0.0f;
    }
    if (li == 0) a.soft_cnts[dst_row] = K;
  }
}

struct MuseLiteTreeEmbedCbArgs {
  device const uchar*  emb_w;
  device const ushort* emb_sc;
  int                  emb_sc_stride;
  int                  fmt;
  device const float*  w_mat;
  device const float*  bias;
  device ushort*       out_bf16;
  int                  V;
  int                  R;
  int                  D;
  float                scale;
};

kernel void k_muse_litetree_embed_cb(
    constant MuseLiteTreeEmbedCbArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int v = int(tgid.x);
  if (v >= a.V || a.R <= 0 || a.D <= 0) return;
  for (int r = int(sg); r < a.R; r += 4) {
    device const float* wr = a.w_mat + ulong(r) * ulong(a.D);
    float acc = 0.0f;
    for (int c = int(lane); c < a.D; c += 32) {
      const float e = muse_load_embed_elem(a.emb_w, a.emb_sc, a.emb_sc_stride, a.fmt, a.D, v, c);
      acc = fma(e, wr[c], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
      const float b = (a.bias != nullptr) ? a.bias[r] : 0.0f;
      a.out_bf16[ulong(v) * ulong(a.R) + ulong(r)] = f32_to_bf16((acc + b) * a.scale);
    }
  }
}

struct MuseLiteTreeCtxProjArgs {
  device const float* h_in;
  device const float* w_ctx;
  device const float* b_ctx;
  device float*       out_f32;
  int                 M;
  int                 R;
  int                 D;
  float               scale;
};

kernel void k_muse_litetree_ctx_proj(
    constant MuseLiteTreeCtxProjArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.x) * 4 + int(sg);
  const int m = int(tgid.y);
  if (r >= a.R || m >= a.M || a.D <= 0) return;
  device const float* hm = a.h_in + ulong(m) * ulong(a.D);
  device const float* wr = a.w_ctx + ulong(r) * ulong(a.D);
  float acc = 0.0f;
  for (int c = int(lane); c < a.D; c += 32) acc = fma(hm[c], wr[c], acc);
  acc = simd_sum(acc);
  if (lane == 0u) {
    const float b = (a.b_ctx != nullptr) ? a.b_ctx[r] : 0.0f;
    a.out_f32[ulong(m) * ulong(a.R) + ulong(r)] = (acc + b) * a.scale;
  }
}

// ===========================================================================
// 22. Native AMUSE001 v2 Had128+g128 h75 MSE (s4 + FP16 scale) Kernels.
//     Zero MXFP4 LUT table, zero prefill shadow VRAM, exact FWHT-128 via
//     metal_common.metal's tq_fwht128_simd32 (bit-exact with fwht128_host).
//     Weight encoding per 128-elem group:
//       q_w = clamp(floor(w / d_w), -8, 7) (two's complement, low=even, high=odd)
//       w_hat = (q_w + 0.5) * d_w = (float(nibble ^ 8) - 7.5) * d_w
//     Every value in [-7.5..+7.5] step 0.5 is exact in FP16 with zero rounding.
// ===========================================================================

inline void muse_unpack_hads4_u32_h4(uint w, thread half4& v0, thread half4& v1) {
  const uint x = w ^ 0x88888888u;
  v0 = half4(half(x & 0xFu), half((x >> 4u) & 0xFu),
             half((x >> 8u) & 0xFu), half((x >> 12u) & 0xFu)) - 7.5h;
  v1 = half4(half((x >> 16u) & 0xFu), half((x >> 20u) & 0xFu),
             half((x >> 24u) & 0xFu), half((x >> 28u) & 0xFu)) - 7.5h;
}

inline void muse_unpack_hads4_u2_h4(uint2 pw, half hs, threadgroup half* dst) {
  half4 v0, v1;
  muse_unpack_hads4_u32_h4(pw.x, v0, v1);
  *((threadgroup half4*)(dst + 0))  = v0 * hs;
  *((threadgroup half4*)(dst + 4))  = v1 * hs;
  muse_unpack_hads4_u32_h4(pw.y, v0, v1);
  *((threadgroup half4*)(dst + 8))  = v0 * hs;
  *((threadgroup half4*)(dst + 12)) = v1 * hs;
}

inline void muse_unpack_hads4_u4_h4(uint4 pw, half hs, threadgroup half* dst) {
  muse_unpack_hads4_u2_h4(pw.xy, hs, dst);
  muse_unpack_hads4_u2_h4(pw.zw, hs, dst + 16);
}

inline float muse_dot_hads4_u32_f16x8(uint w, half4 x0, half4 x1) {
  half4 v0, v1;
  muse_unpack_hads4_u32_h4(w, v0, v1);
  return float(dot(v0, x0) + dot(v1, x1));
}

inline float muse_dot_hads4_blk32(uint4 wq, const thread half4 (&xh)[8]) {
  float bs = muse_dot_hads4_u32_f16x8(wq.x, xh[0], xh[1]);
  bs += muse_dot_hads4_u32_f16x8(wq.y, xh[2], xh[3]);
  bs += muse_dot_hads4_u32_f16x8(wq.z, xh[4], xh[5]);
  bs += muse_dot_hads4_u32_f16x8(wq.w, xh[6], xh[7]);
  return bs;
}

inline float muse_hads4_scale(ushort s_bits) {
  return float(as_type<half>(s_bits));
}

struct MuseFwht128F16Args {
  device const float* x_f32;
  device ushort*      out_f16;
  int                 M;
  int                 K;
};

// Grid: (((K / 128) + 7) / 8, M, 1), Block: 256 (1 FWHT-128 group per simdgroup).
kernel void k_muse_fwht128_f16(
    constant MuseFwht128F16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n_grp = a.K >> 7;
  const int g = int(tgid.x) * 8 + int(sg);
  const int m = int(tgid.y);
  if (m >= a.M || g >= n_grp) return;
  const ulong off = ulong(m) * ulong(a.K) + ulong(g << 7) + ulong(lane << 2);
  float4 v = *((device const float4*)(a.x_f32 + off));
  tq_fwht128_simd32(v, lane, false);
  *((device half4*)(a.out_f16 + off)) = half4(v);
}

struct MuseSwigluFwht128F16Args {
  device const float* gu;
  device float*       out_f32;      // nullable (for LoRA)
  device ushort*      out_rot_f16;  // [M, H] FWHT-128 rotated FP16
  int                 M;
  int                 H;
};

// Grid: (((H / 128) + 7) / 8, M, 1), Block: 256.
kernel void k_muse_swiglu_fwht128_f16(
    constant MuseSwigluFwht128F16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n_grp = a.H >> 7;
  const int g = int(tgid.x) * 8 + int(sg);
  const int m = int(tgid.y);
  if (m >= a.M || g >= n_grp) return;
  const ulong col = ulong(g << 7) + ulong(lane << 2);
  device const float* row = a.gu + ulong(m) * ulong(a.H << 1);
  const float4 gt = *((device const float4*)(row + col));
  const float4 up = *((device const float4*)(row + ulong(a.H) + col));
  float4 v = float4(muse_silu(gt.x) * up.x, muse_silu(gt.y) * up.y,
                    muse_silu(gt.z) * up.z, muse_silu(gt.w) * up.w);
  const ulong out_off = ulong(m) * ulong(a.H) + col;
  if (a.out_f32 != nullptr) *((device float4*)(a.out_f32 + out_off)) = v;
  tq_fwht128_simd32(v, lane, false);
  *((device half4*)(a.out_rot_f16 + out_off)) = half4(v);
}

struct MuseHad128S4GemvM1Args {
  device const uchar*  w_q4;
  device const ushort* w_sc;
  int                  sc_stride;
  device const ushort* x_rot_f16;
  device float*        y;
  int                  N;
  int                  K;
  int                  add_res;
};

// M=1 GEMV (2 rows/simdgroup = 8 rows/tg, zero LUT, zero TG SRAM).
// Grid: ((N + 7) / 8, 1, 1), Block: 128.
kernel void k_muse_had128s4_gemv_m1(
    constant MuseHad128S4GemvM1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int row0 = (int(tgid.x) * 4 + int(sg)) * 2;
  if (row0 >= a.N) return;

  const int nblk = a.K >> 5;
  device const uint4* wrow0 = (device const uint4*)(a.w_q4 + ulong(row0) * ulong(nblk) * 16ul);
  device const ushort* srow0 = a.w_sc + ulong(row0) * ulong(a.sc_stride);
  device const uint4* x4 = (device const uint4*)a.x_rot_f16;

  if (row0 + 1 < a.N) {
    device const uint4* wrow1 = wrow0 + ulong(nblk);
    device const ushort* srow1 = srow0 + ulong(a.sc_stride);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = int(lane); b < nblk; b += 32) {
      half4 xh[8];
      muse_load_x_blk32(x4, b, xh);
      const int g = b >> 2;
      acc0 = fma(muse_hads4_scale(srow0[g]), muse_dot_hads4_blk32(wrow0[b], xh), acc0);
      acc1 = fma(muse_hads4_scale(srow1[g]), muse_dot_hads4_blk32(wrow1[b], xh), acc1);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
      a.y[row0 + 0] = (a.add_res != 0) ? (a.y[row0 + 0] + acc0) : acc0;
      a.y[row0 + 1] = (a.add_res != 0) ? (a.y[row0 + 1] + acc1) : acc1;
    }
  } else {
    float acc0 = 0.0f;
    for (int b = int(lane); b < nblk; b += 32) {
      half4 xh[8];
      muse_load_x_blk32(x4, b, xh);
      acc0 = fma(muse_hads4_scale(srow0[b >> 2]), muse_dot_hads4_blk32(wrow0[b], xh), acc0);
    }
    acc0 = simd_sum(acc0);
    if (lane == 0u) {
      a.y[row0] = (a.add_res != 0) ? (a.y[row0] + acc0) : acc0;
    }
  }
}

struct MuseHad128S4MlpGuSwigluM1Args {
  device const uchar*  w_q4;        // [2*H, K/2]
  device const ushort* w_sc;        // [2*H, sc_stride]
  int                  sc_stride;
  device const ushort* x_rot_f16;   // [K]
  device float*        out_f32;     // [H] nullable (for LoRA)
  device ushort*       out_rot_f16; // [H] FWHT-128 rotated FP16
  int                  H;
  int                  K;
};

// Fused M=1 MLP gate+up+SwiGLU+FWHT128 (128 contiguous H-rows/TG, 512 B TG SRAM).
// 8 simdgroups x 8 passes x 2 pairs/sg = 128 H-rows, then sg 0 rotates & stores out_rot_f16.
// Grid: (H / 128, 1, 1), Block: 256.
kernel void k_muse_had128s4_mlp_gu_swiglu_m1(
    constant MuseHad128S4MlpGuSwigluM1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r_base = int(tgid.x) * 128;
  if (r_base >= a.H) return;

  threadgroup float s_v[128];
  const int nblk = a.K >> 5;
  const ulong row_w_stride = ulong(nblk);
  const ulong h_w_off = ulong(a.H) * row_w_stride;
  const ulong h_s_off = ulong(a.H) * ulong(a.sc_stride);
  device const uint4* x4 = (device const uint4*)a.x_rot_f16;

  for (int p = 0; p < 8; ++p) {
    const int local_r0 = p * 16 + int(sg) * 2;
    const int r0 = r_base + local_r0;
    device const uint4* wg0 = (device const uint4*)(a.w_q4 + ulong(r0) * row_w_stride * 16ul);
    device const uint4* wu0 = wg0 + h_w_off;
    device const ushort* sg0 = a.w_sc + ulong(r0) * ulong(a.sc_stride);
    device const ushort* su0 = sg0 + h_s_off;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (int b = int(lane); b < nblk; b += 32) {
      half4 xh[8];
      muse_load_x_blk32(x4, b, xh);
      const int grp = b >> 2;
      g0 = fma(muse_hads4_scale(sg0[grp]), muse_dot_hads4_blk32(wg0[b], xh), g0);
      u0 = fma(muse_hads4_scale(su0[grp]), muse_dot_hads4_blk32(wu0[b], xh), u0);
      g1 = fma(muse_hads4_scale(sg0[a.sc_stride + grp]),
               muse_dot_hads4_blk32(wg0[row_w_stride + b], xh), g1);
      u1 = fma(muse_hads4_scale(su0[a.sc_stride + grp]),
               muse_dot_hads4_blk32(wu0[row_w_stride + b], xh), u1);
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0u) {
      const float v0 = muse_silu(g0) * u0;
      const float v1 = muse_silu(g1) * u1;
      s_v[local_r0 + 0] = v0;
      s_v[local_r0 + 1] = v1;
      if (a.out_f32 != nullptr) {
        a.out_f32[r0 + 0] = v0;
        a.out_f32[r0 + 1] = v1;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const int d4 = int(lane << 2u);
    float4 v = float4(s_v[d4 + 0], s_v[d4 + 1], s_v[d4 + 2], s_v[d4 + 3]);
    tq_fwht128_simd32(v, lane, false);
    *((device half4*)(a.out_rot_f16 + ulong(r_base + d4))) = half4(v);
  }
}

struct MuseHad128S4GemmArgs {
  device const uchar*  w_q4;
  device const ushort* w_sc;
  int                  sc_stride;
  device const ushort* x_rot_f16;
  device float*        y;
  int                  M;
  int                  N;
  int                  K;
  int                  add_res;
};

template <int kM>
inline void muse_had128s4_gemv_2r_m_impl(
    constant MuseHad128S4GemmArgs& a, uint3 tgid, uint lane, uint sg) {
  const int row0 = (int(tgid.x) * 4 + int(sg)) * 2;
  if (row0 >= a.N || a.M <= 0) return;

  const int nblk = a.K >> 5;
  const ulong x_stride_u4 = ulong(a.K) >> 3;
  device const uint4* w0 = (device const uint4*)(a.w_q4 + ulong(row0) * ulong(nblk) * 16ul);
  device const ushort* s0 = a.w_sc + ulong(row0) * ulong(a.sc_stride);
  device const uint4* x_base = (device const uint4*)a.x_rot_f16;

  if (row0 + 1 < a.N && a.M >= kM) {
    device const uint4* w1 = w0 + ulong(nblk);
    device const ushort* s1 = s0 + ulong(a.sc_stride);
    float r0[kM], r1[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) { r0[m] = 0.0f; r1[m] = 0.0f; }
    for (int b = int(lane); b < nblk; b += 32) {
      const uint4 q0 = w0[b], q1 = w1[b];
      const int g = b >> 2;
      const float h0 = muse_hads4_scale(s0[g]);
      const float h1 = muse_hads4_scale(s1[g]);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        half4 xh[8];
        muse_load_x_blk32(x_base + ulong(m) * x_stride_u4, b, xh);
        r0[m] = fma(h0, muse_dot_hads4_blk32(q0, xh), r0[m]);
        r1[m] = fma(h1, muse_dot_hads4_blk32(q1, xh), r1[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      const float v0 = simd_sum(r0[m]);
      const float v1 = simd_sum(r1[m]);
      if (lane == 0u) {
        device float& d0 = a.y[ulong(m) * ulong(a.N) + ulong(row0)];
        device float& d1 = a.y[ulong(m) * ulong(a.N) + ulong(row0 + 1)];
        d0 = (a.add_res != 0) ? (d0 + v0) : v0;
        d1 = (a.add_res != 0) ? (d1 + v1) : v1;
      }
    }
  } else {
    const int mc = min(kM, a.M);
    const bool has1 = (row0 + 1 < a.N);
    device const uint4* w1 = has1 ? (w0 + ulong(nblk)) : w0;
    device const ushort* s1 = has1 ? (s0 + ulong(a.sc_stride)) : s0;
    float r0[kM], r1[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) { r0[m] = 0.0f; r1[m] = 0.0f; }
    for (int b = int(lane); b < nblk; b += 32) {
      const uint4 q0 = w0[b];
      const uint4 q1 = has1 ? w1[b] : uint4(0u);
      const int g = b >> 2;
      const float h0 = muse_hads4_scale(s0[g]);
      const float h1 = has1 ? muse_hads4_scale(s1[g]) : 0.0f;
      for (int m = 0; m < mc; ++m) {
        half4 xh[8];
        muse_load_x_blk32(x_base + ulong(m) * x_stride_u4, b, xh);
        r0[m] = fma(h0, muse_dot_hads4_blk32(q0, xh), r0[m]);
        if (has1) r1[m] = fma(h1, muse_dot_hads4_blk32(q1, xh), r1[m]);
      }
    }
    for (int m = 0; m < mc; ++m) {
      const float v0 = simd_sum(r0[m]);
      const float v1 = has1 ? simd_sum(r1[m]) : 0.0f;
      if (lane == 0u) {
        device float& d0 = a.y[ulong(m) * ulong(a.N) + ulong(row0)];
        d0 = (a.add_res != 0) ? (d0 + v0) : v0;
        if (has1) {
          device float& d1 = a.y[ulong(m) * ulong(a.N) + ulong(row0 + 1)];
          d1 = (a.add_res != 0) ? (d1 + v1) : v1;
        }
      }
    }
  }
}

kernel void k_muse_had128s4_gemv_m2(constant MuseHad128S4GemmArgs& a [[buffer(0)]], uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { muse_had128s4_gemv_2r_m_impl<2>(a, tgid, lane, sg); }
kernel void k_muse_had128s4_gemv_m3(constant MuseHad128S4GemmArgs& a [[buffer(0)]], uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { muse_had128s4_gemv_2r_m_impl<3>(a, tgid, lane, sg); }
kernel void k_muse_had128s4_gemv_m4(constant MuseHad128S4GemmArgs& a [[buffer(0)]], uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { muse_had128s4_gemv_2r_m_impl<4>(a, tgid, lane, sg); }
kernel void k_muse_had128s4_gemv_m5(constant MuseHad128S4GemmArgs& a [[buffer(0)]], uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { muse_had128s4_gemv_2r_m_impl<5>(a, tgid, lane, sg); }
kernel void k_muse_had128s4_gemv_m6(constant MuseHad128S4GemmArgs& a [[buffer(0)]], uint3 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) { muse_had128s4_gemv_2r_m_impl<6>(a, tgid, lane, sg); }

// Single-simdgroup N=16 x M=8 Had128S4 GEMM (M = 7..8, BK=64, 3,264 B TG).
// Grid: ((N + 15) / 16, 1, 1), Block: 32.
kernel void k_muse_had128s4_wmma_1sg_n16_m8(
    constant MuseHad128S4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int wg_n = int(tgid.x) * 16;
  if (wg_n >= a.N || a.M <= 0) return;
  threadgroup uint s_tg[816];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);
  threadgroup half*  sW = (threadgroup half*)(s_tg + 272);
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);

  const int nblk = a.K >> 5;
  const int wr = int(lane >> 1u), wb = int(lane & 1u);
  const int xr = int(lane >> 2u), xc = int((lane & 3u) << 4);
  const bool wok = (wg_n + wr < a.N);
  device const uint4* wrow = wok
      ? (device const uint4*)(a.w_q4 + ulong(wg_n + wr) * ulong(nblk) * 16ul) : nullptr;
  device const ushort* srow = wok
      ? (a.w_sc + ulong(wg_n + wr) * ulong(a.sc_stride)) : nullptr;
  device const uint4* xrow = (xr < a.M)
      ? (device const uint4*)(a.x_rot_f16 + ulong(xr) * ulong(a.K)) : nullptr;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint4 px0 = uint4(0u), px1 = uint4(0u), pw = uint4(0u);
  ushort ps = 0u;
  if (nblk > 0) {
    if (xrow != nullptr) {
      px0 = (xc < a.K) ? xrow[xc >> 3] : uint4(0u);
      px1 = (xc + 8 < a.K) ? xrow[(xc + 8) >> 3] : uint4(0u);
    }
    if (wok && wb < nblk) { pw = wrow[wb]; ps = srow[0]; }
  }

  for (int b0 = 0; b0 < nblk; b0 += 2) {
    *((threadgroup uint4*)(sX + xr * 68 + xc + 0)) = px0;
    *((threadgroup uint4*)(sX + xr * 68 + xc + 8)) = px1;
    threadgroup half* sw_dst = sW + wr * 68 + (wb << 5);
    if (wok && b0 + wb < nblk) {
      muse_unpack_hads4_u4_h4(pw, half(muse_hads4_scale(ps) * 256.0f), sw_dst);
    } else {
      for (int j = 0; j < 32; j += 4) *((threadgroup half4*)(sw_dst + j)) = half4(0.0h);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int bn = b0 + 2;
    if (bn < nblk) {
      const int kn = bn << 5;
      if (xrow != nullptr) {
        px0 = (kn + xc < a.K) ? xrow[(kn + xc) >> 3] : uint4(0u);
        px1 = (kn + xc + 8 < a.K) ? xrow[(kn + xc + 8) >> 3] : uint4(0u);
      }
      if (wok && bn + wb < nblk) { pw = wrow[bn + wb]; ps = srow[bn >> 2]; }
      else { pw = uint4(0u); ps = 0u; }
    }

#pragma unroll
    for (int ks = 0; ks < 64; ks += 8) {
      simdgroup_half8x8 fa, fb0, fb1;
      simdgroup_load(fa, sX + ks, 68, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 68 + ks, 68, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 68 + ks, 68, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, fa, fb0, acc0);
      simdgroup_multiply_accumulate(acc1, fa, fb1, acc1);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, sC, 16, ulong2(0, 0), false);
  simdgroup_store(acc1, sC + 8, 16, ulong2(0, 0), false);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(lane); idx < 8 * 16; idx += 32) {
    const int gm = idx >> 4, gn = wg_n + (idx & 15);
    if (gm < a.M && gn < a.N) {
      const ulong oi = ulong(gm) * ulong(a.N) + ulong(gn);
      const float v = sC[idx] * (1.0f / 256.0f);
      a.y[oi] = (a.add_res != 0) ? (a.y[oi] + v) : v;
    }
  }
}

// Single-simdgroup N=16 x M=16 Had128S4 GEMM (M = 9..16, BK=32, 2,304 B TG).
// Grid: ((N + 15) / 16, 1, 1), Block: 32.
kernel void k_muse_had128s4_wmma_1sg_n16_m16(
    constant MuseHad128S4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int wg_n = int(tgid.x) * 16;
  if (wg_n >= a.N || a.M <= 0) return;
  threadgroup uint s_tg[576];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);
  threadgroup half*  sW = (threadgroup half*)(s_tg + 288);
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);

  const int nblk = a.K >> 5;
  const int wr = int(lane >> 1u), wh = int(lane & 1u);
  const int xr0 = int(lane >> 2u), xc = int((lane & 3u) << 3);
  const bool wok = (wg_n + wr < a.N);
  device const uint2* wrow = wok
      ? (device const uint2*)(a.w_q4 + ulong(wg_n + wr) * ulong(nblk) * 16ul) : nullptr;
  device const ushort* srow = wok
      ? (a.w_sc + ulong(wg_n + wr) * ulong(a.sc_stride)) : nullptr;
  device const uint4* xp0 = (xr0 < a.M)
      ? (device const uint4*)(a.x_rot_f16 + ulong(xr0) * ulong(a.K)) : nullptr;
  device const uint4* xp1 = (xr0 + 8 < a.M)
      ? (device const uint4*)(a.x_rot_f16 + ulong(xr0 + 8) * ulong(a.K)) : nullptr;

  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint4 px0 = uint4(0u), px1 = uint4(0u);
  uint2 pw = uint2(0u);
  ushort ps = 0u;
  if (nblk > 0) {
    if (xp0 != nullptr) px0 = xp0[xc >> 3];
    if (xp1 != nullptr) px1 = xp1[xc >> 3];
    if (wok) { pw = wrow[wh]; ps = srow[0]; }
  }

  for (int b = 0; b < nblk; ++b) {
    *((threadgroup uint4*)(sX + xr0 * 36 + xc)) = px0;
    *((threadgroup uint4*)(sX + (xr0 + 8) * 36 + xc)) = px1;
    threadgroup half* sw = sW + wr * 36 + (wh << 4);
    if (wok) {
      muse_unpack_hads4_u2_h4(pw, half(muse_hads4_scale(ps) * 256.0f), sw);
    } else {
      for (int j = 0; j < 16; j += 4) *((threadgroup half4*)(sw + j)) = half4(0.0h);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (b + 1 < nblk) {
      const int kn = (b + 1) << 5;
      if (xp0 != nullptr) px0 = xp0[(kn + xc) >> 3];
      if (xp1 != nullptr) px1 = xp1[(kn + xc) >> 3];
      if (wok) { pw = wrow[(b + 1) * 2 + wh]; ps = srow[(b + 1) >> 2]; }
    }

#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa0, fa1, fb0, fb1;
      simdgroup_load(fa0, sX + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + 8 * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc00, fa0, fb0, acc00);
      simdgroup_multiply_accumulate(acc01, fa0, fb1, acc01);
      simdgroup_multiply_accumulate(acc10, fa1, fb0, acc10);
      simdgroup_multiply_accumulate(acc11, fa1, fb1, acc11);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc00, sC, 16, ulong2(0, 0), false);
  simdgroup_store(acc01, sC + 8, 16, ulong2(0, 0), false);
  simdgroup_store(acc10, sC + 8 * 16, 16, ulong2(0, 0), false);
  simdgroup_store(acc11, sC + 8 * 16 + 8, 16, ulong2(0, 0), false);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(lane); idx < 16 * 16; idx += 32) {
    const int gm = idx >> 4, gn = wg_n + (idx & 15);
    if (gm < a.M && gn < a.N) {
      const ulong oi = ulong(gm) * ulong(a.N) + ulong(gn);
      const float v = sC[idx] * (1.0f / 256.0f);
      a.y[oi] = (a.add_res != 0) ? (a.y[oi] + v) : v;
    }
  }
}

// BK=64 32x64 4-simdgroup Had128S4 GEMM (12.75 KiB TG SRAM -> 2x core occupancy on Apple M3/M5!).
// Grid: ((N + 63) / 64, (M + 31) / 32, 1), Block: 128. TG SRAM: 12.75 KiB.
kernel void k_muse_had128s4_wmma32x64_bk64(
    constant MuseHad128S4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 64;
  const int wg_m = int(tgid.y) * 32;
  if (wg_n >= a.N || wg_m >= a.M) return;

  threadgroup uint s_tg[3264];
  threadgroup half*  sX = reinterpret_cast<threadgroup half*>(s_tg + 0);     // [32][68]
  threadgroup half*  sW = reinterpret_cast<threadgroup half*>(s_tg + 1088);  // [64][68]
  threadgroup float* sC = reinterpret_cast<threadgroup float*>(s_tg + 1088); // [32][64]

  const int nblk = a.K >> 5;
  const int wm = int(sg >> 1u) * 16;
  const int wn = int(sg & 1u) * 32;

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const int xr = int(tid >> 2u);
  const int xc = int(tid & 3u);
  const int wr = int(tid >> 1u);
  const int wc = int(tid & 1u);
  const int gm = wg_m + xr;
  const int gn = wg_n + wr;
  device const uint4* xp = (gm < a.M)
      ? reinterpret_cast<device const uint4*>(a.x_rot_f16 + ulong(gm) * ulong(a.K)) : nullptr;
  device const uint4* wp = (gn < a.N)
      ? reinterpret_cast<device const uint4*>(a.w_q4 + ulong(gn) * ulong(nblk) * 16ul) : nullptr;
  device const ushort* sp = (gn < a.N)
      ? (a.w_sc + ulong(gn) * ulong(a.sc_stride)) : nullptr;

  const bool x_fast = (xp != nullptr);
  const bool w_fast = (wp != nullptr);
  uint4 pf_w = uint4(0u);
  ushort pf_s = 0u;
  if (nblk > 0 && w_fast && wc < nblk) {
    pf_w = wp[wc];
    pf_s = sp[0];
  }

  for (int b0 = 0; b0 < nblk; b0 += 2) {
    const int x0 = (b0 << 2) + (xc << 1);
    threadgroup uint4* dx = reinterpret_cast<threadgroup uint4*>(sX + xr * 68 + xc * 16);
    if (x_fast) {
      dx[0] = xp[x0 + 0];
      dx[1] = xp[x0 + 1];
    } else {
      dx[0] = uint4(0u); dx[1] = uint4(0u);
    }

    threadgroup half4* dw = reinterpret_cast<threadgroup half4*>(sW + wr * 68 + wc * 32);
    if (w_fast && (b0 + wc) < nblk) {
      const half hs = half(muse_hads4_scale(pf_s) * 256.0f);
      half4 v0, v1;
      muse_unpack_hads4_u32_h4(pf_w.x, v0, v1); dw[0] = v0 * hs; dw[1] = v1 * hs;
      muse_unpack_hads4_u32_h4(pf_w.y, v0, v1); dw[2] = v0 * hs; dw[3] = v1 * hs;
      muse_unpack_hads4_u32_h4(pf_w.z, v0, v1); dw[4] = v0 * hs; dw[5] = v1 * hs;
      muse_unpack_hads4_u32_h4(pf_w.w, v0, v1); dw[6] = v0 * hs; dw[7] = v1 * hs;
    } else {
#pragma unroll
      for (int z = 0; z < 8; ++z) dw[z] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int bn = b0 + 2;
    if (bn < nblk && w_fast && (bn + wc) < nblk) {
      pf_w = wp[bn + wc];
      pf_s = sp[bn >> 2];
    }

#pragma unroll
    for (int ks = 0; ks < 64; ks += 8) {
      simdgroup_half8x8 fa0, fa1;
      simdgroup_load(fa0, sX + (wm + 0) * 68 + ks, 68, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + (wm + 8) * 68 + ks, 68, ulong2(0, 0), false);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 fb;
        simdgroup_load(fb, sW + (wn + j * 8) * 68 + ks, 68, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][j], fa0, fb, acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], fa1, fb, acc[1][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      simdgroup_store(acc[i][j], sC + (wm + i * 8) * 64 + wn + j * 8, 64, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 32 * 64; idx += 128) {
    const int gm_o = wg_m + (idx >> 6);
    const int gn_o = wg_n + (idx & 63);
    if (gm_o < a.M && gn_o < a.N) {
      const ulong out_i = ulong(gm_o) * ulong(a.N) + ulong(gn_o);
      const float val = sC[idx] * (1.0f / 256.0f);
      a.y[out_i] = (a.add_res != 0) ? (a.y[out_i] + val) : val;
    }
  }
}

// BK=128 32x64 4-simdgroup Had128S4 GEMM (1 K-tile == exactly 1 group-128 scale!).
// Grid: ((N + 63) / 64, (M + 31) / 32, 1), Block: 128. TG SRAM: 25.5 KiB.
kernel void k_muse_had128s4_wmma32x64_bk128(
    constant MuseHad128S4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 64;
  const int wg_m = int(tgid.y) * 32;
  if (wg_n >= a.N || wg_m >= a.M) return;

  threadgroup uint s_tg[6528];
  threadgroup half*  sX = reinterpret_cast<threadgroup half*>(s_tg + 0);     // [32][136]
  threadgroup half*  sW = reinterpret_cast<threadgroup half*>(s_tg + 2176);  // [64][136]
  threadgroup float* sC = reinterpret_cast<threadgroup float*>(s_tg + 2176); // [32][64]

  const int nblk = a.K >> 5;
  const int wm = int(sg >> 1u) * 16;
  const int wn = int(sg & 1u) * 32;

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const int xr = int(tid >> 2u);
  const int xc = int(tid & 3u);
  const int wr = int(tid >> 1u);
  const int wc = int(tid & 1u);
  const int gm = wg_m + xr;
  const int gn = wg_n + wr;
  device const uint4* xp = (gm < a.M)
      ? reinterpret_cast<device const uint4*>(a.x_rot_f16 + ulong(gm) * ulong(a.K)) : nullptr;
  device const uint4* wp = (gn < a.N)
      ? reinterpret_cast<device const uint4*>(a.w_q4 + ulong(gn) * ulong(nblk) * 16ul) : nullptr;
  device const ushort* sp = (gn < a.N)
      ? (a.w_sc + ulong(gn) * ulong(a.sc_stride)) : nullptr;

  const bool x_fast = (xp != nullptr);
  const bool w_fast = (wp != nullptr);
  uint4 pf_w0 = uint4(0u), pf_w1 = uint4(0u);
  ushort pf_s = 0u;
  if (nblk > 0 && w_fast) {
    pf_w0 = wp[wc * 2 + 0];
    pf_w1 = wp[wc * 2 + 1];
    pf_s = sp[0];
  }

  for (int b0 = 0; b0 < nblk; b0 += 4) {
    const int x0 = (b0 + xc) << 2;
    threadgroup uint4* dx = reinterpret_cast<threadgroup uint4*>(sX + xr * 136 + xc * 32);
    if (x_fast) {
      dx[0] = xp[x0 + 0];
      dx[1] = xp[x0 + 1];
      dx[2] = xp[x0 + 2];
      dx[3] = xp[x0 + 3];
    } else {
      dx[0] = uint4(0u); dx[1] = uint4(0u); dx[2] = uint4(0u); dx[3] = uint4(0u);
    }

    const half hs = half(muse_hads4_scale(pf_s) * 256.0f);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      threadgroup half4* dw =
          reinterpret_cast<threadgroup half4*>(sW + wr * 136 + (wc * 2 + j) * 32);
      if (w_fast) {
        const uint4 q = (j == 0) ? pf_w0 : pf_w1;
        half4 v0, v1;
        muse_unpack_hads4_u32_h4(q.x, v0, v1); dw[0] = v0 * hs; dw[1] = v1 * hs;
        muse_unpack_hads4_u32_h4(q.y, v0, v1); dw[2] = v0 * hs; dw[3] = v1 * hs;
        muse_unpack_hads4_u32_h4(q.z, v0, v1); dw[4] = v0 * hs; dw[5] = v1 * hs;
        muse_unpack_hads4_u32_h4(q.w, v0, v1); dw[6] = v0 * hs; dw[7] = v1 * hs;
      } else {
#pragma unroll
        for (int z = 0; z < 8; ++z) dw[z] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int bn = b0 + 4;
    if (bn < nblk && w_fast) {
      pf_w0 = wp[bn + wc * 2 + 0];
      pf_w1 = wp[bn + wc * 2 + 1];
      pf_s = sp[bn >> 2];
    }

#pragma unroll
    for (int ks = 0; ks < 128; ks += 8) {
      simdgroup_half8x8 fa0, fa1;
      simdgroup_load(fa0, sX + (wm + 0) * 136 + ks, 136, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + (wm + 8) * 136 + ks, 136, ulong2(0, 0), false);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 fb;
        simdgroup_load(fb, sW + (wn + j * 8) * 136 + ks, 136, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][j], fa0, fb, acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], fa1, fb, acc[1][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      simdgroup_store(acc[i][j], sC + (wm + i * 8) * 64 + wn + j * 8, 64, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < 32 * 64; idx += 128) {
    const int gm_o = wg_m + (idx >> 6);
    const int gn_o = wg_n + (idx & 63);
    if (gm_o < a.M && gn_o < a.N) {
      const ulong out_i = ulong(gm_o) * ulong(a.N) + ulong(gn_o);
      const float val = sC[idx] * (1.0f / 256.0f);
      a.y[out_i] = (a.add_res != 0) ? (a.y[out_i] + val) : val;
    }
  }
}


// ===========================================================================
// 26. PR #91 Port to Catalyst-Metal:
//     64-Node Coupled Gumbel-Max Tree Verify, GPU DFlash-2 Tree Builder,
//     Shared-KV TQ4 Tree Attention (8 rows x 16 Q heads/TG), 64-Node KV
//     Compaction (Paged Metal KV), Batched DFlash-2 Conv/RoPE/Tiled-Bidir,
//     Sparse Top-K, Pack LM Rows, and Flash Reduce Meta.
// ===========================================================================

inline ulong muse_metal_splitmix64(ulong x) {
  x += 0x9e3779b97f4a7c15ul;
  x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ul;
  x = (x ^ (x >> 27u)) * 0x94d049bb133111ebul;
  return x ^ (x >> 31u);
}

inline float muse_metal_keyed_gumbel_f32(ulong seed, int pos, int token_id) {
  ulong h = seed ^ 0x517cc1b727220a95ul;
  h = muse_metal_splitmix64(h ^ (ulong(uint(pos)) * 0x9e3779b97f4a7c15ul));
  h = muse_metal_splitmix64(h ^ ulong(uint(token_id)));
  const float u = (float(uint(h >> 40u)) + 0.5f) * (1.0f / 16777216.0f);
  return -log(-log(u));
}

inline bool muse_metal_sv_better(float av, int aid, float bv, int bid) {
  return (av != bv) ? (av > bv) : (aid < bid);
}

inline void muse_metal_sv_pick_best(
    thread float& bv,
    thread int& bi,
    thread int& bidx,
    thread int& bhave,
    threadgroup float* s_rv,
    threadgroup int* s_ri,
    threadgroup int* s_rx,
    threadgroup int* s_rh,
    uint tid,
    uint lane,
    uint sg) {
#pragma unroll
  for (ushort off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(bv, off);
    const int oi = simd_shuffle_down(bi, off);
    const int ox = simd_shuffle_down(bidx, off);
    const int oh = simd_shuffle_down(bhave, off);
    if (oh != 0 && (bhave == 0 || muse_metal_sv_better(ov, oi, bv, bi))) {
      bv = ov; bi = oi; bidx = ox; bhave = 1;
    }
  }
  if (lane == 0u) {
    s_rv[sg] = bv; s_ri[sg] = bi; s_rx[sg] = bidx; s_rh[sg] = bhave;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    bv = s_rv[0]; bi = s_ri[0]; bidx = s_rx[0]; bhave = s_rh[0];
    for (int w = 1; w < 8; ++w) {
      if (s_rh[w] != 0 && (bhave == 0 || muse_metal_sv_better(s_rv[w], s_ri[w], bv, bi))) {
        bv = s_rv[w]; bi = s_ri[w]; bidx = s_rx[w]; bhave = 1;
      }
    }
  }
}

struct MuseTreeVerifyPlanDevMetal {
  device const int*   ids;
  device const float* logits;
  device const int*   counts;
  device int*         out_keep;
  device int*         out_path;
  device int*         out_summary;
  ulong               gumbel_seed;
  int                 id_stride;
  int                 n_nodes;
  int                 eos_id;
  int                 eot_id;
  int                 max_accept;
  int                 carry_top_k;
  float               temperature;
  float               top_p;
  float               min_p;
  int                 top_k;
  int                 greedy;
  int                 coupled_gumbel;
  int                 row_offset;
  int                 _pad0;
  int                 parent[64];
  int                 token_ids[64];
  int                 logical_pos[64];
  float               pre_u[64];
};
static_assert(sizeof(MuseTreeVerifyPlanDevMetal) == 1136u, "MuseTreeVerifyPlanDevMetal ABI mismatch");

struct MuseTreeCoupledVerifyPtrArgs {
  device const MuseTreeVerifyPlanDevMetal* plan;
};

kernel void k_muse_tree_coupled_verify(
    constant MuseTreeCoupledVerifyPtrArgs& ptr_a [[buffer(0)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_v[2048];
  threadgroup int   s_id[2048];
  threadgroup float s_top_v[256];
  threadgroup float s_raw_diff[256];
  threadgroup int   s_top_id[256];
  threadgroup float s_rv[8];
  threadgroup int   s_ri[8];
  threadgroup int   s_rx[8];
  threadgroup int   s_rh[8];
  threadgroup int   s_cur_node;
  threadgroup int   s_keep;
  threadgroup int   s_n_acc;
  threadgroup int   s_last_node;
  threadgroup int   s_n_samp;
  threadgroup int   s_fin_eos;
  threadgroup int   s_done;
  threadgroup int   s_stop_sel;
  threadgroup int   s_n_top;
  threadgroup float s_max_l;
  threadgroup int   s_path[64];
  threadgroup int   s_emit[64];

  device const MuseTreeVerifyPlanDevMetal& a = *(ptr_a.plan);
  const float neg_inf = as_type<float>(0xff800000u);
  const float qnan = as_type<float>(0x7fc00000u);
  const int n_nodes = clamp(a.n_nodes, 0, 64);
  const int max_acc = clamp(a.max_accept, 0, 64);

  if (tid == 0u) {
    s_cur_node = 0;
    s_keep = 1;
    s_n_acc = 0;
    s_last_node = 0;
    s_n_samp = 0;
    s_fin_eos = 0;
    s_done = (n_nodes <= 0 || max_acc <= 0 || a.id_stride <= 0 || a.id_stride > 2048 ||
              a.ids == nullptr || a.counts == nullptr) ? 1 : 0;
    s_path[0] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool is_greedy = (a.greedy != 0 || a.temperature <= 1e-6f);
  const float inv_t = is_greedy ? 0.0f : (1.0f / a.temperature);

  while (s_done == 0) {
    const int cur = s_cur_node;
    const int abs_row = a.row_offset + cur;
    const int cnt = clamp(a.counts[abs_row], 0, a.id_stride);
    const ulong row_off = ulong(abs_row) * ulong(a.id_stride);
    device const int* r_ids = a.ids + row_off;
    device const float* r_lg = a.logits + row_off;

    int sampled_tok = 0;
    if (is_greedy || cnt <= 0) {
      float bv = neg_inf;
      int bi = 0, bidx = 0, bhave = 0;
      for (int i = int(tid); i < cnt; i += 256) {
        const float v = r_lg[i];
        const int id = r_ids[i];
        if (isfinite(v) && (bhave == 0 || muse_metal_sv_better(v, id, bv, bi))) {
          bv = v; bi = id; bidx = i; bhave = 1;
        }
      }
      muse_metal_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
      if (tid == 0u) sampled_tok = (bhave != 0) ? bi : 0;
    } else {
      for (int i = int(tid); i < cnt; i += 256) {
        s_v[i] = r_lg[i];
        s_id[i] = r_ids[i];
      }
      if (tid == 0u) {
        s_stop_sel = 0;
        s_n_top = 0;
        s_max_l = neg_inf;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int tk_raw = (a.top_k > 0) ? a.top_k : 256;
      const int k_lim = clamp(tk_raw, 1, min(cnt, 256));
      for (int rank = 0; rank < k_lim; ++rank) {
        float bv = neg_inf;
        int bi = 0, bidx = 0, bhave = 0;
        for (int i = int(tid); i < cnt; i += 256) {
          const float v = s_v[i];
          const int id = s_id[i];
          if (isfinite(v) && (bhave == 0 || muse_metal_sv_better(v, id, bv, bi))) {
            bv = v; bi = id; bidx = i; bhave = 1;
          }
        }
        muse_metal_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
        if (tid == 0u) {
          if (bhave == 0) {
            s_stop_sel = 1;
          } else if (rank == 0) {
            s_max_l = bv;
            s_top_v[0] = bv;
            s_top_id[0] = bi;
            s_v[bidx] = qnan;
            s_n_top = 1;
          } else if (((bv - s_max_l) * inv_t) <= -20.0f) {
            s_stop_sel = 1;
          } else {
            s_top_v[rank] = bv;
            s_top_id[rank] = bi;
            s_v[bidx] = qnan;
            s_n_top = rank + 1;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_stop_sel != 0) break;
      }

      if (tid == 0u) {
        const int n_top = s_n_top;
        if (n_top <= 0) {
          sampled_tok = 0;
        } else {
          const int best_id = s_top_id[0];
          const float max_l = s_max_l;
          float sum = 0.0f;
          for (int i = 0; i < n_top; ++i) {
            const float diff = (s_top_v[i] - max_l) * inv_t;
            s_raw_diff[i] = diff;
            const float p = exp(diff);
            s_top_v[i] = p;
            sum += p;
          }
          if (!(sum > 0.0f) || !isfinite(sum)) {
            sampled_tok = best_id;
          } else {
            int keep_k = n_top;
            if (a.min_p > 0.0f && keep_k > 1) {
              const float thresh = a.min_p * s_top_v[0];
              int mp = 1;
              while (mp < keep_k && s_top_v[mp] >= thresh) ++mp;
              keep_k = mp;
            }
            if (a.top_p > 0.0f && a.top_p < 1.0f && keep_k > 1) {
              float ktot = 0.0f;
              for (int i = 0; i < keep_k; ++i) ktot += s_top_v[i];
              const float inv_ktot = 1.0f / max(ktot, 1e-30f);
              float cum = 0.0f;
              for (int i = 0; i < keep_k; ++i) {
                cum += s_top_v[i] * inv_ktot;
                if (cum >= a.top_p) {
                  keep_k = i + 1;
                  break;
                }
              }
            }
            if (a.coupled_gumbel != 0) {
              const int next_pos = a.logical_pos[cur] + 1;
              float best_z = neg_inf;
              int win_id = s_top_id[0];
              for (int i = 0; i < keep_k; ++i) {
                const int id = s_top_id[i];
                const float z = s_raw_diff[i] + muse_metal_keyed_gumbel_f32(a.gumbel_seed, next_pos, id);
                if (i == 0 || muse_metal_sv_better(z, id, best_z, win_id)) {
                  best_z = z; win_id = id;
                }
              }
              sampled_tok = win_id;
            } else {
              float ksum = 0.0f;
              for (int i = 0; i < keep_k; ++i) ksum += s_top_v[i];
              float r = a.pre_u[s_n_samp] * ksum;
              sampled_tok = s_top_id[keep_k - 1];
              for (int i = 0; i < keep_k; ++i) {
                r -= s_top_v[i];
                if (r <= 0.0f) {
                  sampled_tok = s_top_id[i];
                  break;
                }
              }
            }
          }
        }
      }
    }

    if (tid == 0u) {
      const int ns = s_n_samp;
      s_emit[ns] = sampled_tok;
      s_n_samp = ns + 1;
      if (sampled_tok == a.eos_id || sampled_tok == a.eot_id) {
        s_fin_eos = 1;
        s_done = 1;
      } else if (ns + 1 >= max_acc) {
        s_done = 1;
      } else {
        int child = -1;
        for (int c = 1; c < n_nodes; ++c) {
          if (a.parent[c] == cur && a.token_ids[c] == sampled_tok) {
            child = c;
            break;
          }
        }
        if (child >= 0 && s_keep < 64) {
          s_path[s_keep] = child;
          s_keep = s_keep + 1;
          s_n_acc = s_n_acc + 1;
          s_cur_node = child;
          s_last_node = child;
        } else {
          s_done = 1;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  int carry_cnt = 0;
  if (a.carry_top_k > 0 && s_fin_eos == 0 && n_nodes > 0 && a.id_stride <= 2048) {
    const int abs_ln = a.row_offset + s_last_node;
    const int cnt = clamp(a.counts[abs_ln], 0, a.id_stride);
    const ulong row_off = ulong(abs_ln) * ulong(a.id_stride);
    for (int i = int(tid); i < cnt; i += 256) {
      s_v[i] = a.logits[row_off + ulong(i)];
      s_id[i] = a.ids[row_off + ulong(i)];
    }
    if (tid == 0u) s_stop_sel = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int ck = min(min(a.carry_top_k, 16), cnt);
    for (int rank = 0; rank < ck; ++rank) {
      float bv = neg_inf;
      int bi = 0, bidx = 0, bhave = 0;
      for (int i = int(tid); i < cnt; i += 256) {
        const float v = s_v[i];
        const int id = s_id[i];
        if (isfinite(v) && (bhave == 0 || muse_metal_sv_better(v, id, bv, bi))) {
          bv = v; bi = id; bidx = i; bhave = 1;
        }
      }
      muse_metal_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
      if (tid == 0u) {
        if (bhave == 0) {
          s_stop_sel = 1;
        } else {
          s_top_v[rank] = bv;
          s_top_id[rank] = bi;
          s_v[bidx] = qnan;
          carry_cnt = rank + 1;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (s_stop_sel != 0) break;
    }
  }

  if (tid == 0u) {
    const int keep = s_keep;
    const int ns = s_n_samp;
    if (a.out_keep != nullptr) a.out_keep[0] = keep;
    if (a.out_path != nullptr) {
      for (int i = 0; i < keep; ++i) a.out_path[i] = s_path[i];
    }
    if (a.out_summary != nullptr) {
      a.out_summary[0] = keep;
      a.out_summary[1] = s_n_acc;
      a.out_summary[2] = s_last_node;
      a.out_summary[3] = ns;
      a.out_summary[4] = s_fin_eos;
      a.out_summary[5] = carry_cnt;
      for (int i = 0; i < 64; ++i) {
        a.out_summary[6 + i] = (i < keep) ? s_path[i] : 0;
        a.out_summary[70 + i] = (i < ns) ? s_emit[i] : 0;
      }
      for (int i = 0; i < 16; ++i) {
        a.out_summary[134 + i] = (i < carry_cnt) ? s_top_id[i] : 0;
        a.out_summary[150 + i] = (i < carry_cnt) ? as_type<int>(s_top_v[i]) : 0;
      }
    }
  }
}

struct MuseDFlash2TreeBuildArgsMetal {
  device const float*  topk_vals;
  device const int*    topk_ids;
  device const float*  hproj;
  device const ushort* pred_cb_bf16;
  device const ushort* succ_cb_bf16;
  device int*          out_tok_ids;
  device int*          out_rope_pos;
  device int*          out_kv_write_pos;
  device ulong*        out_ancestry;
  device int*          out_row_base_pos;
  device int*          out_row_tail_off;
  device int*          out_row_tail_len;
  device int*          out_gm_base_pos;
  device int*          out_gm_seq_len;
  device MuseTreeVerifyPlanDevMetal* out_verify_plan;
  device int*          out_force_ids;
  device int*          out_n_force;
  device int*          out_gm_n_splits;
  ulong                gumbel_seed;
  int                  anchor_tok;
  int                  base_pos;
  int                  n_draft;
  int                  draft_row_offset;
  int                  k_top;
  int                  sel_rank;
  int                  vocab_size;
  int                  max_nodes;
  int                  slot_rows;
  int                  row_offset;
  int                  greedy;
  int                  coupled_gumbel;
  float                temperature;
  float                edge_sigma;
  int                  max_depth;
  int                  write_scalars;
  float                top_p;
  float                min_p;
  int                  verify_n_splits;
  float                lt_tau;
  int                  spine_max_depth;
  float                spine_min_cum_logp;
  int                  seed_spine_len;
  int                  seed_spine_toks[15];
};
static_assert(sizeof(MuseDFlash2TreeBuildArgsMetal) == 304u, "MuseDFlash2TreeBuildArgsMetal ABI mismatch");
static_assert(__builtin_offsetof(MuseDFlash2TreeBuildArgsMetal, seed_spine_len) == 240u, "seed_spine_len offset mismatch");
static_assert(__builtin_offsetof(MuseDFlash2TreeBuildArgsMetal, seed_spine_toks) == 244u, "seed_spine_toks offset mismatch");

struct MuseDFlash2BuildTreePtrArgs {
  device const MuseDFlash2TreeBuildArgsMetal* args;
};

kernel void k_muse_dflash2_build_tree(
    constant MuseDFlash2BuildTreePtrArgs& ptr_a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  constexpr int kPoolCap = 1024;
  threadgroup float  s_cand_sc[kPoolCap];
  threadgroup int    s_cand_tok[kPoolCap];
  threadgroup short  s_cand_parent[kPoolCap];
  threadgroup short  s_cand_depth[kPoolCap];
  threadgroup int    s_node_tok[64];
  threadgroup int    s_node_parent[64];
  threadgroup int    s_node_depth[64];
  threadgroup float  s_node_cum[64];
  threadgroup ulong  s_node_mask[64];
  threadgroup float  s_gated[256];
  threadgroup float  s_wsum[8];
  threadgroup float  s_edge_sc[32];
  threadgroup float  s_edge_lp[32];
  threadgroup float  s_exp[32];
  threadgroup float  s_z[32];
  threadgroup int    s_edge_tok[32];
  threadgroup int    s_ord[32];
  threadgroup float  s_rv[8];
  threadgroup int    s_ri[8];
  threadgroup int    s_rd[8];
  threadgroup int    s_rp[8];
  threadgroup int    s_rx[8];
  threadgroup int    s_n_nodes;
  threadgroup int    s_pool_cnt;
  threadgroup int    s_exp_u;
  threadgroup int    s_done;
  threadgroup int    s_spine_rem;
  threadgroup int    s_spine_idx;
  threadgroup int    s_seed_len;

  device const MuseDFlash2TreeBuildArgsMetal& a = ptr_a.args[tgid.x];
  const int max_nodes = clamp(a.max_nodes, 1, 64);
  const int k_top = clamp(a.k_top, 1, 32);
  const int n_draft = clamp(a.n_draft, 0, 15);
  const int max_depth = (a.max_depth > 0 && a.max_depth < n_draft) ? a.max_depth : n_draft;
  const int sel_rank = clamp(a.sel_rank, 0, 256);
  const bool lt_additive = ((a.write_scalars & 4) != 0);
  const bool lt_skip_d0 = ((a.write_scalars & 8) != 0);
  const bool has_sel = (sel_rank > 0 && a.pred_cb_bf16 != nullptr && a.succ_cb_bf16 != nullptr &&
                        (a.hproj != nullptr || lt_additive));
  const bool use_coupled = (a.greedy == 0 && a.coupled_gumbel != 0 && a.temperature > 1e-6f);
  const bool do_nuc = use_coupled && ((a.top_p > 0.0f && a.top_p < 0.9999f) || (a.min_p > 0.0f));
  const float inv_t = use_coupled ? (1.0f / a.temperature) : 1.0f;
  const float inv_sig = (a.edge_sigma > 1e-4f) ? (1.0f / a.edge_sigma) : 1.0f;
  const float lt_tau = (a.lt_tau > 0.0f && isfinite(a.lt_tau)) ? a.lt_tau : 1.0f;
  const float neg_inf = as_type<float>(0xff800000u);

  if (tid == 0u) {
    s_node_tok[0] = a.anchor_tok;
    s_node_parent[0] = -1;
    s_node_depth[0] = 0;
    s_node_cum[0] = 0.0f;
    s_node_mask[0] = 1ul;
    const int half_cap = (max_nodes >= 16) ? 10 : (max_nodes / 2);
    const int max_seed_cap = min(15, min(max_depth, max(0, min(max_nodes - 1, half_cap))));
    const int req_seed = clamp(a.seed_spine_len, 0, max_seed_cap);
    int seed_len = 0;
    for (int u = 1; u <= req_seed; ++u) {
      const int tok = a.seed_spine_toks[u - 1];
      if (tok < 0 || tok >= a.vocab_size) break;
      s_node_tok[u] = tok;
      s_node_parent[u] = u - 1;
      s_node_depth[u] = u;
      s_node_cum[u] = -0.05f * float(u);
      s_node_mask[u] = s_node_mask[u - 1] | (1ul << ulong(u));
      seed_len = u;
    }
    s_seed_len = seed_len;
    s_n_nodes = 1 + seed_len;
    s_pool_cnt = 0;
    s_exp_u = 0;
    const bool use_spine = (seed_len == 0) && ((a.write_scalars & 2) != 0) && (a.spine_max_depth >= 0);
    int sp_want = (max_nodes >= 32) ? max_depth : (max_nodes / 2);
    if (a.spine_max_depth > 0 && a.spine_max_depth < sp_want) sp_want = a.spine_max_depth;
    s_spine_rem = use_spine ? min(sp_want, max_nodes - 1) : 0;
    s_spine_idx = -1;
    s_done = (s_n_nodes >= max_nodes || max_depth <= 0) ? 1 : 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  while (s_done == 0) {
    const int parent_u = s_exp_u;
    const int d = s_node_depth[parent_u];
    const int parent_tok = s_node_tok[parent_u];

    if (d < max_depth) {
      const int d_row = a.draft_row_offset + d;
      device const float* tv = a.topk_vals + ulong(d_row) * ulong(k_top);
      device const int* ti = a.topk_ids + ulong(d_row) * ulong(k_top);

      if (has_sel && ((!lt_additive && !lt_skip_d0) || d >= 1)) {
        if (int(tid) < sel_rank && parent_tok >= 0 && parent_tok < a.vocab_size) {
          const float hp = (a.hproj != nullptr) ? a.hproj[ulong(d_row) * ulong(sel_rank) + ulong(tid)] : 0.0f;
          const float prf = bf16_to_f32(a.pred_cb_bf16[ulong(parent_tok) * ulong(sel_rank) + ulong(tid)]);
          s_gated[tid] = lt_additive ? (hp + prf) : (hp * prf);
        } else {
          s_gated[tid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int k = 0; k < k_top; ++k) {
          const int cand = ti[k];
          float part = 0.0f;
          if (int(tid) < sel_rank && cand >= 0 && cand < a.vocab_size) {
            const ushort sc_b = a.succ_cb_bf16[ulong(cand) * ulong(sel_rank) + ulong(tid)];
            part = s_gated[tid] * bf16_to_f32(sc_b);
          }
          part = simd_sum(part);
          if (lane == 0u) s_wsum[sg] = part;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (tid == 0u) {
            float trans = 0.0f;
            for (int w = 0; w < 8; ++w) trans += s_wsum[w];
            s_edge_tok[k] = cand;
            s_edge_sc[k] = lt_tau * tv[k] + trans;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      } else {
        if (int(tid) < k_top) {
          s_edge_tok[tid] = ti[tid];
          s_edge_sc[tid] = tv[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      if (tid == 0u) {
        int u_cnt = 0;
        for (int k = 0; k < k_top; ++k) {
          const int tok = s_edge_tok[k];
          const float sc = s_edge_sc[k];
          if (tok < 0 || tok >= a.vocab_size || !isfinite(sc)) continue;
          bool dup = false;
          for (int j = 0; j < u_cnt; ++j) {
            if (s_edge_tok[j] == tok) {
              if (sc > s_edge_sc[j]) s_edge_sc[j] = sc;
              dup = true;
              break;
            }
          }
          if (!dup) {
            s_edge_tok[u_cnt] = tok;
            s_edge_sc[u_cnt] = sc;
            ++u_cnt;
          }
        }
        if (u_cnt > 0) {
          float max_s = s_edge_sc[0];
          for (int i = 1; i < u_cnt; ++i) max_s = max(max_s, s_edge_sc[i]);
          float sum_e = 0.0f;
          for (int i = 0; i < u_cnt; ++i) {
            const float ev = exp((s_edge_sc[i] - max_s) * inv_t);
            s_exp[i] = ev;
            sum_e += ev;
          }
          uint keep_mask = (u_cnt >= 32) ? 0xFFFFFFFFu : ((1u << uint(u_cnt)) - 1u);
          if (do_nuc && u_cnt > 1 && sum_e > 0.0f) {
            for (int i = 0; i < u_cnt; ++i) {
              int pos = i;
              while (pos > 0) {
                const int prev = s_ord[pos - 1];
                const bool better = (s_edge_sc[i] > s_edge_sc[prev]) ||
                                    (s_edge_sc[i] == s_edge_sc[prev] && s_edge_tok[i] < s_edge_tok[prev]);
                if (!better) break;
                s_ord[pos] = prev;
                --pos;
              }
              s_ord[pos] = i;
            }
            int keep_k = u_cnt;
            const float inv_sum_e = 1.0f / sum_e;
            const float p_max = s_exp[s_ord[0]] * inv_sum_e;
            if (a.min_p > 0.0f && keep_k > 1) {
              const float thresh = a.min_p * p_max;
              int mp = 1;
              while (mp < keep_k && (s_exp[s_ord[mp]] * inv_sum_e) >= thresh) ++mp;
              keep_k = mp;
            }
            if (a.top_p > 0.0f && a.top_p < 0.9999f && keep_k > 1) {
              float ktot = 0.0f;
              for (int i = 0; i < keep_k; ++i) ktot += s_exp[s_ord[i]] * inv_sum_e;
              const float inv_ktot = 1.0f / max(ktot, 1e-30f);
              float cum = 0.0f;
              for (int i = 0; i < keep_k; ++i) {
                cum += (s_exp[s_ord[i]] * inv_sum_e) * inv_ktot;
                if (cum >= a.top_p) {
                  keep_k = i + 1;
                  break;
                }
              }
            }
            keep_mask = 0u;
            sum_e = 0.0f;
            for (int i = 0; i < keep_k; ++i) {
              const int idx = s_ord[i];
              keep_mask |= (1u << uint(idx));
              sum_e += s_exp[idx];
            }
          }
          const float lse = max_s * inv_t + log(max(sum_e, 1e-30f));
          if (use_coupled) {
            const int next_pos = a.base_pos + d + 1;
            float max_z = neg_inf;
            bool have_z = false;
            for (int i = 0; i < u_cnt; ++i) {
              if ((keep_mask & (1u << uint(i))) == 0u) continue;
              const float lq = s_edge_sc[i] * inv_t - lse;
              const float z = lq + muse_metal_keyed_gumbel_f32(a.gumbel_seed, next_pos, s_edge_tok[i]);
              s_z[i] = z;
              if (!have_z || z > max_z) {
                max_z = z;
                have_z = true;
              }
            }
            float sum_z = 0.0f;
            for (int i = 0; i < u_cnt; ++i) {
              if ((keep_mask & (1u << uint(i))) != 0u) sum_z += exp((s_z[i] - max_z) * inv_sig);
            }
            const float lse_z = max_z * inv_sig + log(max(sum_z, 1e-30f));
            for (int i = 0; i < u_cnt; ++i) {
              if ((keep_mask & (1u << uint(i))) != 0u) s_edge_lp[i] = s_z[i] * inv_sig - lse_z;
            }
          } else {
            for (int i = 0; i < u_cnt; ++i) s_edge_lp[i] = s_edge_sc[i] * inv_t - lse;
          }

          const float base_cum = s_node_cum[parent_u];
          int best_edge_pool = -1;
          float best_edge_lp = neg_inf;
          int best_edge_tok = 0;
          const int skip_tok = (parent_u < s_seed_len) ? s_node_tok[parent_u + 1] : -1;
          for (int i = 0; i < u_cnt; ++i) {
            if ((keep_mask & (1u << uint(i))) == 0u) continue;
            const float lp = s_edge_lp[i];
            const int tok = s_edge_tok[i];
            if (parent_u < s_seed_len && tok == skip_tok) continue;
            const float cum = base_cum + lp;
            int placed = -1;
            if (s_pool_cnt < kPoolCap) {
              placed = s_pool_cnt++;
              s_cand_sc[placed] = cum;
              s_cand_tok[placed] = tok;
              s_cand_parent[placed] = short(parent_u);
              s_cand_depth[placed] = short(d + 1);
            } else {
              int worst_i = 0;
              float worst_v = s_cand_sc[0];
              for (int j = 1; j < kPoolCap; ++j) {
                if (s_cand_sc[j] < worst_v) {
                  worst_v = s_cand_sc[j];
                  worst_i = j;
                }
              }
              if (cum > worst_v) {
                placed = worst_i;
                s_cand_sc[worst_i] = cum;
                s_cand_tok[worst_i] = tok;
                s_cand_parent[worst_i] = short(parent_u);
                s_cand_depth[worst_i] = short(d + 1);
              }
            }
            if (s_spine_rem > 0 && placed >= 0 &&
                (best_edge_pool < 0 || lp > best_edge_lp || (lp == best_edge_lp && tok < best_edge_tok))) {
              best_edge_pool = placed;
              best_edge_lp = lp;
              best_edge_tok = tok;
            }
          }
          if (s_spine_rem > 0) {
            if (a.spine_min_cum_logp > -1e20f &&
                (best_edge_pool < 0 || (base_cum + best_edge_lp) < a.spine_min_cum_logp)) {
              s_spine_rem = 0;
              s_spine_idx = -1;
            } else {
              s_spine_idx = best_edge_pool;
            }
          }
        } else if (s_spine_rem > 0) {
          s_spine_idx = -1;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (tid == 0u) {
      s_spine_idx = -1;
    }

    if (parent_u < s_seed_len) {
      if (tid == 0u) {
        s_exp_u = parent_u + 1;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      continue;
    }

    const int pc = s_pool_cnt;
    float bv = neg_inf;
    int bi = 0, bd = 0, bp = 0, bidx = -1;
    for (int i = int(tid); i < pc; i += 256) {
      const float cv = s_cand_sc[i];
      if (!isfinite(cv)) continue;
      const int ci = s_cand_tok[i];
      const int cd = int(s_cand_depth[i]);
      const int cp = int(s_cand_parent[i]);
      const bool take = (bidx < 0) ||
                        (cv > bv) ||
                        (cv == bv && cd < bd) ||
                        (cv == bv && cd == bd && cp < bp) ||
                        (cv == bv && cd == bd && cp == bp && ci < bi);
      if (take) { bv = cv; bi = ci; bd = cd; bp = cp; bidx = i; }
    }
#pragma unroll
    for (ushort off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_down(bv, off);
      const int oi = simd_shuffle_down(bi, off);
      const int od = simd_shuffle_down(bd, off);
      const int op = simd_shuffle_down(bp, off);
      const int ox = simd_shuffle_down(bidx, off);
      const bool take = (ox >= 0) && (
          (bidx < 0) ||
          (ov > bv) ||
          (ov == bv && od < bd) ||
          (ov == bv && od == bd && op < bp) ||
          (ov == bv && od == bd && op == bp && oi < bi));
      if (take) { bv = ov; bi = oi; bd = od; bp = op; bidx = ox; }
    }
    if (lane == 0u) {
      s_rv[sg] = bv; s_ri[sg] = bi; s_rd[sg] = bd; s_rp[sg] = bp; s_rx[sg] = bidx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      int best_x = -1;
      float best_v = neg_inf;
      int best_i = 0, best_d = 0, best_p = 0;
      for (int w = 0; w < 8; ++w) {
        const int ox = s_rx[w];
        if (ox < 0) continue;
        const float ov = s_rv[w];
        const int oi = s_ri[w], od = s_rd[w], op = s_rp[w];
        const bool take = (best_x < 0) ||
                          (ov > best_v) ||
                          (ov == best_v && od < best_d) ||
                          (ov == best_v && od == best_d && op < best_p) ||
                          (ov == best_v && od == best_d && op == best_p && oi < best_i);
        if (take) { best_v = ov; best_i = oi; best_d = od; best_p = op; best_x = ox; }
      }
      if (s_spine_rem > 0 && s_spine_idx >= 0 && s_spine_idx < s_pool_cnt) {
        best_x = s_spine_idx;
        best_v = s_cand_sc[best_x];
        best_i = s_cand_tok[best_x];
        best_d = int(s_cand_depth[best_x]);
        best_p = int(s_cand_parent[best_x]);
        s_spine_rem = s_spine_rem - 1;
        s_spine_idx = -1;
      } else if (s_spine_rem > 0) {
        s_spine_rem = 0;
        s_spine_idx = -1;
      }
      if (best_x < 0) {
        s_done = 1;
      } else {
        const int u = s_n_nodes;
        s_node_tok[u] = best_i;
        s_node_parent[u] = best_p;
        s_node_depth[u] = best_d;
        s_node_cum[u] = best_v;
        s_node_mask[u] = s_node_mask[best_p] | (1ul << ulong(u));
        s_n_nodes = u + 1;
        s_exp_u = u;
        const int last = s_pool_cnt - 1;
        if (best_x < last) {
          s_cand_sc[best_x] = s_cand_sc[last];
          s_cand_tok[best_x] = s_cand_tok[last];
          s_cand_parent[best_x] = s_cand_parent[last];
          s_cand_depth[best_x] = s_cand_depth[last];
        }
        s_pool_cnt = last;
        if (u + 1 >= max_nodes) s_done = 1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int n_nodes = s_n_nodes;
  const int slot_rows = max(a.slot_rows, n_nodes);
  for (int r = int(tid); r < slot_rows; r += 256) {
    const int dst = a.row_offset + r;
    const bool live = (r < n_nodes);
    const int tok = live ? s_node_tok[r] : a.anchor_tok;
    const int lp = live ? (a.base_pos + s_node_depth[r]) : a.base_pos;
    if (a.out_tok_ids != nullptr) a.out_tok_ids[dst] = tok;
    if (a.out_rope_pos != nullptr) a.out_rope_pos[dst] = lp;
    if (a.out_kv_write_pos != nullptr) a.out_kv_write_pos[dst] = a.base_pos + r;
    if (a.out_ancestry != nullptr) a.out_ancestry[dst] = live ? s_node_mask[r] : 1ul;
    if (a.out_row_base_pos != nullptr) a.out_row_base_pos[dst] = a.base_pos;
    if (a.out_row_tail_off != nullptr) a.out_row_tail_off[dst] = a.row_offset;
    if (a.out_row_tail_len != nullptr) a.out_row_tail_len[dst] = n_nodes;
    if (a.out_verify_plan != nullptr && live) {
      a.out_verify_plan->parent[r] = s_node_parent[r];
      a.out_verify_plan->token_ids[r] = tok;
      a.out_verify_plan->logical_pos[r] = lp;
    }
  }
  if (tid == 0u) {
    int max_d = 0;
    for (int r = 0; r < n_nodes; ++r) max_d = max(max_d, s_node_depth[r]);
    if (a.out_verify_plan != nullptr) a.out_verify_plan->n_nodes = n_nodes;
    if (a.out_gm_n_splits != nullptr) a.out_gm_n_splits[0] = a.verify_n_splits;
    if ((a.write_scalars & 1) != 0) {
      if (a.out_gm_base_pos != nullptr) a.out_gm_base_pos[0] = a.base_pos;
      if (a.out_gm_seq_len != nullptr) a.out_gm_seq_len[0] = a.base_pos + max_d + 1;
    }
    if (a.out_force_ids != nullptr && a.out_n_force != nullptr) {
      int nf = 0;
      for (int r = 0; r < n_nodes; ++r) {
        const int tok = s_node_tok[r];
        if (tok < 0 || tok >= a.vocab_size) continue;
        bool seen = false;
        for (int j = 0; j < nf; ++j) {
          if (a.out_force_ids[j] == tok) { seen = true; break; }
        }
        if (!seen) a.out_force_ids[nf++] = tok;
      }
      a.out_n_force[0] = nf;
    }
  }
}

struct MuseDedupForceIdsArgs {
  device const int* in_ids;
  int               n_in;
  int               vocab_size;
  int               max_out;
  int               _pad0;
  device int*       out_ids;
  device int*       out_n;
};

kernel void k_muse_dedup_force_ids(
    constant MuseDedupForceIdsArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tid != 0u) return;
  int nf = 0;
  for (int i = 0; i < a.n_in && nf < a.max_out; ++i) {
    const int tok = a.in_ids[i];
    if (tok < 0 || tok >= a.vocab_size) continue;
    bool seen = false;
    for (int j = 0; j < nf; ++j) {
      if (a.out_ids[j] == tok) { seen = true; break; }
    }
    if (!seen) a.out_ids[nf++] = tok;
  }
  a.out_n[0] = nf;
}

struct MuseTopkSparseArgs {
  device const int*   in_ids;
  device const float* in_logits;
  device const int*   in_counts;
  int                 id_stride;
  int                 _pad0;
  device float*       out_vals;
  device int*         out_ids;
  int                 M;
  int                 dst_row_off;
  int                 K;
};

kernel void k_muse_topk_sparse_f32(
    constant MuseTopkSparseArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M || a.id_stride <= 0 || a.id_stride > 2048 || a.K <= 0) return;

  threadgroup float s_v[2048];
  threadgroup int   s_id[2048];
  threadgroup float s_rv[8];
  threadgroup int   s_ri[8];
  threadgroup int   s_rx[8];
  threadgroup int   s_rh[8];

  const float neg_inf = as_type<float>(0xff800000u);
  const float qnan = as_type<float>(0x7fc00000u);
  const int cnt = clamp(a.in_counts[m], 0, a.id_stride);
  const ulong src_off = ulong(m) * ulong(a.id_stride);
  for (int i = int(tid); i < cnt; i += 256) {
    s_v[i] = a.in_logits[src_off + ulong(i)];
    s_id[i] = a.in_ids[src_off + ulong(i)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float* ov = a.out_vals + ulong(a.dst_row_off + m) * ulong(a.K);
  device int* oi = a.out_ids + ulong(a.dst_row_off + m) * ulong(a.K);
  const int k_lim = min(a.K, cnt);
  for (int r = 0; r < k_lim; ++r) {
    float bv = neg_inf;
    int bi = 0, bidx = 0, bhave = 0;
    for (int i = int(tid); i < cnt; i += 256) {
      const float v = s_v[i];
      const int id = s_id[i];
      if (isfinite(v) && (bhave == 0 || muse_metal_sv_better(v, id, bv, bi))) {
        bv = v; bi = id; bidx = i; bhave = 1;
      }
    }
    muse_metal_sv_pick_best(bv, bi, bidx, bhave, s_rv, s_ri, s_rx, s_rh, tid, lane, sg);
    if (tid == 0u) {
      if (bhave != 0) {
        ov[r] = bv;
        oi[r] = bi;
        s_v[bidx] = qnan;
      } else {
        ov[r] = neg_inf;
        oi[r] = 0;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    for (int r = k_lim; r < a.K; ++r) {
      ov[r] = neg_inf;
      oi[r] = 0;
    }
  }
}

struct MuseDFlash2PackLmRowsArgs {
  device const float*  src_f32;
  device const ushort* src_f16;
  device const ushort* src_bf16;
  device const char*   src_qs;
  device const float*  src_qd;
  device float*        dst_f32;
  device ushort*       dst_f16;
  device ushort*       dst_bf16;
  device char*         dst_qs;
  device float*        dst_qd;
  int                  B_blk;
  int                  eff_draft;
  int                  D;
};

kernel void k_muse_dflash2_pack_lm_rows(
    constant MuseDFlash2PackLmRowsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int row_out = int(tgid.y);
  const int c = int(tgid.x) * 256 + int(tid);
  const int b = row_out / a.eff_draft;
  const int d = row_out - b * a.eff_draft;
  const int row_in = b * a.B_blk + 1 + d;
  if (c < a.D) {
    const ulong si = ulong(row_in) * ulong(a.D) + ulong(c);
    const ulong di = ulong(row_out) * ulong(a.D) + ulong(c);
    a.dst_f32[di] = a.src_f32[si];
    a.dst_f16[di] = a.src_f16[si];
    a.dst_bf16[di] = a.src_bf16[si];
    a.dst_qs[di] = a.src_qs[si];
  }
  const int nb = a.D >> 5;
  if (c < nb) {
    a.dst_qd[ulong(row_out) * ulong(nb) + ulong(c)] = a.src_qd[ulong(row_in) * ulong(nb) + ulong(c)];
  }
}

struct MuseDFlash2CompactTapsArgs {
  device const ushort* src_f16;
  device const float*  src_f32;
  device ushort*       dst_f16;
  device float*        dst_f32;
  device const int*    accepted_path;
  device const int*    dev_keep;
  int                  src_row_base;
  int                  dst_row_off;
  int                  tap_dim;
  int                  max_keep;
};

kernel void k_muse_dflash2_compact_taps(
    constant MuseDFlash2CompactTapsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int i = int(tgid.y);
  const int kp = (a.dev_keep != nullptr) ? min(a.max_keep, a.dev_keep[0]) : a.max_keep;
  if (i >= kp) return;
  const int c = int(tgid.x) * 256 + int(tid);
  if (c >= a.tap_dim) return;
  const int src_row = a.src_row_base + a.accepted_path[i];
  const int dst_row = a.dst_row_off + i;
  const ulong si = ulong(src_row) * ulong(a.tap_dim) + ulong(c);
  const ulong di = ulong(dst_row) * ulong(a.tap_dim) + ulong(c);
  if (a.src_f16 != nullptr && a.dst_f16 != nullptr) a.dst_f16[di] = a.src_f16[si];
  if (a.src_f32 != nullptr && a.dst_f32 != nullptr) a.dst_f32[di] = a.src_f32[si];
}

// 64-node KV compaction (Paged Metal KV + SWA ring, uses MuseKvTreeCompactArgs!)
kernel void k_muse_kv_tree_compact64(
    constant MuseKvTreeCompactArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int kvh = int(tgid.x);
  const int layer = int(tgid.y);
  const int d = int(tid);
  const int keep = min(64, (a.dev_keep != nullptr) ? a.dev_keep[0] : a.keep);
  if (kvh >= a.n_kv || layer >= a.n_layers || d >= a.head_dim || a.head_dim > 128 || keep <= 0) return;

  const int base_pos = (a.dev_base_pos != nullptr) ? a.dev_base_pos[0] : a.base_pos;
  const int swa_cap = (a.layer_swa_caps != nullptr) ? a.layer_swa_caps[layer] : a.swa_ring_cap;
  const int page_toks = (swa_cap > 0) ? 0 : a.full_page_toks;
  device ushort* kc = (a.layer_k_ptrs != nullptr) ? (device ushort*)a.layer_k_ptrs[layer] : a.k_cache_single;
  device ushort* vc = (a.layer_v_ptrs != nullptr) ? (device ushort*)a.layer_v_ptrs[layer] : a.v_cache_single;
  if (kc == nullptr || vc == nullptr) return;

  threadgroup ushort sK[64][128];
  threadgroup ushort sV[64][128];
  const int kvdim = a.n_kv * a.head_dim;
  const ulong h_off = ulong(kvh) * ulong(a.head_dim) + ulong(d);

  for (int i = 0; i < keep; ++i) {
    const int src_pos = base_pos + a.path_nodes[i];
    device const ushort* kr = muse_kv_row_ro(kc, src_pos, kvdim, swa_cap, page_toks);
    device const ushort* vr = muse_kv_row_ro(vc, src_pos, kvdim, swa_cap, page_toks);
    sK[i][d] = kr[h_off];
    sV[i][d] = vr[h_off];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = 0; i < keep; ++i) {
    if (a.path_nodes[i] == i) continue;
    const int dst_pos = base_pos + i;
    device ushort* kr = muse_kv_row_rw(kc, dst_pos, kvdim, swa_cap, page_toks);
    device ushort* vr = muse_kv_row_rw(vc, dst_pos, kvdim, swa_cap, page_toks);
    kr[h_off] = sK[i][d];
    vr[h_off] = sV[i][d];
  }
}

kernel void k_muse_kv_tree_compact64_tq4(
    constant MuseKvTreeCompactArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int kvh = int(tgid.x);
  const int layer = int(tgid.y);
  const int keep = min(64, (a.dev_keep != nullptr) ? a.dev_keep[0] : a.keep);
  if (kvh >= a.n_kv || layer >= a.n_layers || keep <= 0 || a.head_dim != 128) return;

  const int base_pos = (a.dev_base_pos != nullptr) ? a.dev_base_pos[0] : a.base_pos;
  const int swa_cap = (a.layer_swa_caps != nullptr) ? a.layer_swa_caps[layer] : a.swa_ring_cap;
  const int page_toks = (swa_cap > 0) ? 0 : a.full_page_toks;
  device uchar* kc = (a.layer_k_ptrs != nullptr) ? (device uchar*)a.layer_k_ptrs[layer] : (device uchar*)a.k_cache_single;
  device uchar* vc = (a.layer_v_ptrs != nullptr) ? (device uchar*)a.layer_v_ptrs[layer] : (device uchar*)a.v_cache_single;
  if (kc == nullptr || vc == nullptr) return;

  threadgroup ushort sK_pk[64][32];
  threadgroup ushort sV_pk[64][32];
  threadgroup ushort sK_sc[64];
  threadgroup ushort sV_sc[64];

  const ulong pk_off = ulong(kvh) * 64ul;
  const ulong sc_off = ulong(a.n_kv) * 64ul + ulong(kvh) * 2ul;

  for (int i = 0; i < keep; ++i) {
    const int src_pos = base_pos + a.path_nodes[i];
    device const uchar* kr = muse_kv_row_ro_bytes(kc, src_pos, a.tq4_row_bytes, swa_cap, page_toks);
    device const uchar* vr = muse_kv_row_ro_bytes(vc, src_pos, a.tq4_row_bytes, swa_cap, page_toks);
    if (tid < 32u) {
      sK_pk[i][tid] = *reinterpret_cast<device const ushort*>(kr + pk_off + ulong(tid) * 2ul);
      sV_pk[i][tid] = *reinterpret_cast<device const ushort*>(vr + pk_off + ulong(tid) * 2ul);
    } else if (tid == 32u) {
      sK_sc[i] = *reinterpret_cast<device const ushort*>(kr + sc_off);
      sV_sc[i] = *reinterpret_cast<device const ushort*>(vr + sc_off);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = 0; i < keep; ++i) {
    if (a.path_nodes[i] == i) continue;
    const int dst_pos = base_pos + i;
    device uchar* kr = muse_kv_row_rw_bytes(kc, dst_pos, a.tq4_row_bytes, swa_cap, page_toks);
    device uchar* vr = muse_kv_row_rw_bytes(vc, dst_pos, a.tq4_row_bytes, swa_cap, page_toks);
    if (tid < 32u) {
      *reinterpret_cast<device ushort*>(kr + pk_off + ulong(tid) * 2ul) = sK_pk[i][tid];
      *reinterpret_cast<device ushort*>(vr + pk_off + ulong(tid) * 2ul) = sV_pk[i][tid];
    } else if (tid == 32u) {
      *reinterpret_cast<device ushort*>(kr + sc_off) = sK_sc[i];
      *reinterpret_cast<device ushort*>(vr + sc_off) = sV_sc[i];
    }
  }
}

kernel void k_muse_kv_tree_compact64_tq8k(
    constant MuseKvTreeCompactArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int kvh = int(tgid.x);
  const int layer = int(tgid.y);
  const int keep = min(64, (a.dev_keep != nullptr) ? a.dev_keep[0] : a.keep);
  if (kvh >= a.n_kv || layer >= a.n_layers || keep <= 0 || a.head_dim != 128) return;

  const int base_pos = (a.dev_base_pos != nullptr) ? a.dev_base_pos[0] : a.base_pos;
  const int swa_cap = (a.layer_swa_caps != nullptr) ? a.layer_swa_caps[layer] : a.swa_ring_cap;
  const int page_toks = (swa_cap > 0) ? 0 : a.full_page_toks;
  device uchar* kc = (a.layer_k_ptrs != nullptr) ? (device uchar*)a.layer_k_ptrs[layer] : (device uchar*)a.k_cache_single;
  device uchar* vc = (a.layer_v_ptrs != nullptr) ? (device uchar*)a.layer_v_ptrs[layer] : (device uchar*)a.v_cache_single;
  if (kc == nullptr || vc == nullptr) return;

  threadgroup ushort sK_pk[64][64];
  threadgroup ushort sV_pk[64][32];
  threadgroup ushort sK_sc[64];
  threadgroup ushort sV_sc[64];

  const int k_rb = muse_tq8_row_bytes(a.n_kv);
  const ulong k_pk_off = ulong(kvh) * 128ul;
  const ulong k_sc_off = ulong(a.n_kv) * 128ul + ulong(kvh) * 2ul;
  const ulong v_pk_off = ulong(kvh) * 64ul;
  const ulong v_sc_off = ulong(a.n_kv) * 64ul + ulong(kvh) * 2ul;

  for (int i = 0; i < keep; ++i) {
    const int src_pos = base_pos + a.path_nodes[i];
    device const uchar* kr = muse_kv_row_ro_bytes(kc, src_pos, k_rb, swa_cap, page_toks);
    device const uchar* vr = muse_kv_row_ro_bytes(vc, src_pos, a.tq4_row_bytes, swa_cap, page_toks);
    if (tid < 64u) {
      sK_pk[i][tid] = *reinterpret_cast<device const ushort*>(kr + k_pk_off + ulong(tid) * 2ul);
    }
    if (tid < 32u) {
      sV_pk[i][tid] = *reinterpret_cast<device const ushort*>(vr + v_pk_off + ulong(tid) * 2ul);
    } else if (tid == 32u) {
      sK_sc[i] = *reinterpret_cast<device const ushort*>(kr + k_sc_off);
      sV_sc[i] = *reinterpret_cast<device const ushort*>(vr + v_sc_off);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = 0; i < keep; ++i) {
    if (a.path_nodes[i] == i) continue;
    const int dst_pos = base_pos + i;
    device uchar* kr = muse_kv_row_rw_bytes(kc, dst_pos, k_rb, swa_cap, page_toks);
    device uchar* vr = muse_kv_row_rw_bytes(vc, dst_pos, a.tq4_row_bytes, swa_cap, page_toks);
    if (tid < 64u) {
      *reinterpret_cast<device ushort*>(kr + k_pk_off + ulong(tid) * 2ul) = sK_pk[i][tid];
    }
    if (tid < 32u) {
      *reinterpret_cast<device ushort*>(vr + v_pk_off + ulong(tid) * 2ul) = sV_pk[i][tid];
    } else if (tid == 32u) {
      *reinterpret_cast<device ushort*>(kr + k_sc_off) = sK_sc[i];
      *reinterpret_cast<device ushort*>(vr + v_sc_off) = sV_sc[i];
    }
  }
}

struct MuseDFlashConvBatchArgs {
  device const float* x;
  device const float* base_kernel;
  device const float* dyn_proj;
  device float*       res;
  device float*       out_f32;
  device ushort*      out_f16;
  device ushort*      out_bf16;
  int                 M;
  int                 B_blk;
  int                 D;
  int                 group_size;
  int                 side;
  int                 add_res;
};

kernel void k_muse_dflash_conv_batch(
    constant MuseDFlashConvBatchArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int c = int(tgid.x) * 256 + int(tid);
  const int t = int(tgid.y);
  if (c >= a.D || t >= a.M || a.B_blk <= 0) return;
  const int t_loc = t % a.B_blk;
  const int n_groups = a.D / a.group_size;
  const int grp = c / a.group_size;
  device const float* bk0 = a.base_kernel + ulong(a.side * 2 + 0) * ulong(a.D);
  device const float* bk1 = a.base_kernel + ulong(a.side * 2 + 1) * ulong(a.D);
  device const float* dt = a.dyn_proj + ulong(t) * ulong(4 * n_groups);
  const float w0 = bk0[c] + dt[(a.side * 2 + 0) * n_groups + grp];
  const float w1 = bk1[c] + dt[(a.side * 2 + 1) * n_groups + grp];
  const float x_cur = a.x[ulong(t) * ulong(a.D) + ulong(c)];
  const float x_prev = (t_loc > 0) ? a.x[ulong(t - 1) * ulong(a.D) + ulong(c)] : 0.0f;
  const float y = fma(w0, x_cur, w1 * x_prev);
  const ulong idx = ulong(t) * ulong(a.D) + ulong(c);
  if (a.add_res != 0 && a.res != nullptr) a.res[idx] += y;
  if (a.out_f32 != nullptr) a.out_f32[idx] = y;
  if (a.out_f16 != nullptr) a.out_f16[idx] = f32_to_f16(y);
  if (a.out_bf16 != nullptr) a.out_bf16[idx] = f32_to_bf16(y);
}

struct MuseDFlashQkNormRopeBatchArgs {
  device float*       qk_in;
  device const float* v_in;
  device const float* norm_w;
  device ushort*      blk_k_dst;
  device ushort*      blk_v_dst;
  device const int*   pos_bases;
  int                 B_blk;
  int                 M;
  int                 n_h;
  int                 head_dim;
  int                 is_q;
  float               rope_theta;
  float               eps;
};

kernel void k_muse_dflash_qk_norm_rope_batch(
    constant MuseDFlashQkNormRopeBatchArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int h = int(tgid.x);
  const int m = int(tgid.y);
  if (h >= a.n_h || m >= a.M || a.B_blk <= 0) return;
  const int b_idx = m / a.B_blk;
  const int m_loc = m - b_idx * a.B_blk;
  const int pos = a.pos_bases[b_idx] + m_loc;
  const int half_hd = a.head_dim >> 1;
  const int row_dim = a.n_h * a.head_dim;
  device float* vec = a.qk_in + ulong(m) * ulong(row_dim) + ulong(h) * ulong(a.head_dim);
  threadgroup float s_sum[2];
  float x0 = 0.0f, x1 = 0.0f, ss = 0.0f;
  if (int(tid) < half_hd) {
    x0 = vec[tid];
    x1 = vec[int(tid) + half_hd];
    ss = fma(x0, x0, x1 * x1);
  }
  ss = simd_sum(ss);
  if (lane == 0u) s_sum[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = rsqrt((s_sum[0] + s_sum[1]) / float(a.head_dim) + a.eps);
  if (int(tid) < half_hd) {
    float y0 = x0 * inv * a.norm_w[tid];
    float y1 = x1 * inv * a.norm_w[int(tid) + half_hd];
    if (a.rope_theta > 0.0f) {
      const float freq = float(pos) * pow(a.rope_theta, -float(2 * int(tid)) / float(a.head_dim));
      const float s_val = sin(freq);
      const float c_val = cos(freq);
      const float r0 = fma(y0, c_val, -y1 * s_val);
      const float r1 = fma(y0, s_val, y1 * c_val);
      y0 = r0; y1 = r1;
    }
    if (a.is_q != 0) {
      vec[tid] = y0;
      vec[int(tid) + half_hd] = y1;
    } else if (a.blk_k_dst != nullptr && a.blk_v_dst != nullptr && a.v_in != nullptr) {
      const ulong dst_off = ulong(m) * ulong(row_dim) + ulong(h) * ulong(a.head_dim);
      a.blk_k_dst[dst_off + ulong(tid)] = f32_to_f16(y0);
      a.blk_k_dst[dst_off + ulong(int(tid) + half_hd)] = f32_to_f16(y1);
      device const float* vvec = a.v_in + dst_off;
      a.blk_v_dst[dst_off + ulong(tid)] = f32_to_f16(vvec[tid]);
      a.blk_v_dst[dst_off + ulong(int(tid) + half_hd)] = f32_to_f16(vvec[int(tid) + half_hd]);
    }
  }
}

struct MuseDFlashBidirAttnTiledArgs {
  device const float*  q;
  device const ulong*  ctx_k_ptrs;
  device const ulong*  ctx_v_ptrs;
  device const int*    ctx_lens;
  device const ushort* blk_k;
  device const ushort* blk_v;
  device float*        out_f32;
  device ushort*       out_f16;
  int                  B_blk;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  swa_window;
  int                  swa_ring_cap;
};

template <bool TQ4_KV>
inline void muse_dflash_bidir_attn_tiled_impl(
    device const float*  q,
    device const ulong*  ctx_k_ptrs,
    device const ulong*  ctx_v_ptrs,
    device const int*    ctx_lens,
    device const ushort* blk_k,
    device const ushort* blk_v,
    device float*        out_f32,
    device ushort*       out_f16,
    int                  B_blk,
    int                  n_heads,
    int                  n_kv,
    int                  head_dim,
    int                  swa_window,
    int                  swa_ring_cap,
    int                  tq4_row_bytes,
    threadgroup half     (*sK)[128],
    threadgroup half     (*sV)[128],
    uint3                tgid,
    uint                 tid,
    uint                 lane,
    uint                 sg) {
  const int kvh = int(tgid.x);
  const int bm = int(tgid.y);
  if (kvh >= n_kv || head_dim != 128) return;
  const int G = n_heads / n_kv;
  if (G != 4) return;
  const int b_idx = bm / B_blk;
  const int m = bm - b_idx * B_blk;
  const int qh = kvh * 4 + int(sg);
  const int qdim = n_heads * 128;
  const int kvdim = n_kv * 128;

  device const uchar* ctx_k = (device const uchar*)ctx_k_ptrs[b_idx];
  device const uchar* ctx_v = (device const uchar*)ctx_v_ptrs[b_idx];
  const int ctx_len = ctx_lens[b_idx];
  const int q_pos = ctx_len + m;
  const int ctx_start = (swa_window > 0 && q_pos + 1 > swa_window)
                            ? max(0, q_pos + 1 - swa_window) : 0;

  const float scale = rsqrt(128.0f);
  const int d4 = int(lane) * 4;
  device const float* qp = q + ulong(bm) * ulong(qdim) + ulong(qh) * 128ul + ulong(d4);
  const float4 qv = float4(qp[0], qp[1], qp[2], qp[3]) * scale;
  float4 acc = float4(0.0f);
  float run_max = -1e30f;
  float run_sum = 0.0f;

  const int lr = int(tid) >> 4;
  const int lc = (int(tid) & 15) * 8;
  const ulong sc_off = ulong(n_kv) * 64ul + ulong(kvh) * 2ul;

  for (int phase = 0; phase < 2; ++phase) {
    const bool from_blk = (phase == 1);
    const int lo = from_blk ? 0 : ctx_start;
    const int hi = from_blk ? B_blk : ctx_len;
    for (int tb = lo; tb < hi; tb += 16) {
      const int t_cnt = min(16, hi - tb);
      for (int pass = 0; pass < 2; ++pass) {
        const int r = lr + pass * 8;
        if (r < t_cnt) {
          if (TQ4_KV && !from_blk) {
            const int st = (swa_ring_cap > 0) ? ((tb + r) % swa_ring_cap) : (tb + r);
            device const uchar* krow = ctx_k + ulong(st) * ulong(tq4_row_bytes);
            device const uchar* vrow = ctx_v + ulong(st) * ulong(tq4_row_bytes);
            const ulong pk_off = ulong(kvh) * 64ul + ulong(lc >> 1);
            const ushort kpk0 = *((device const ushort*)(krow + pk_off));
            const ushort kpk1 = *((device const ushort*)(krow + pk_off + 2ul));
            const ushort vpk0 = *((device const ushort*)(vrow + pk_off));
            const ushort vpk1 = *((device const ushort*)(vrow + pk_off + 2ul));
            const half ksc = *((device const half*)(krow + sc_off));
            const half vsc = *((device const half*)(vrow + sc_off));
            const half4 kh0 = muse_tq4_unpack_h4(kpk0, ksc);
            const half4 kh1 = muse_tq4_unpack_h4(kpk1, ksc);
            const half4 vh0 = muse_tq4_unpack_h4(vpk0, vsc);
            const half4 vh1 = muse_tq4_unpack_h4(vpk1, vsc);
            sK[r][lc + 0] = kh0.x; sK[r][lc + 1] = kh0.y; sK[r][lc + 2] = kh0.z; sK[r][lc + 3] = kh0.w;
            sK[r][lc + 4] = kh1.x; sK[r][lc + 5] = kh1.y; sK[r][lc + 6] = kh1.z; sK[r][lc + 7] = kh1.w;
            sV[r][lc + 0] = vh0.x; sV[r][lc + 1] = vh0.y; sV[r][lc + 2] = vh0.z; sV[r][lc + 3] = vh0.w;
            sV[r][lc + 4] = vh1.x; sV[r][lc + 5] = vh1.y; sV[r][lc + 6] = vh1.z; sV[r][lc + 7] = vh1.w;
          } else {
            device const ushort* kp;
            device const ushort* vp;
            if (from_blk) {
              const ulong off = ulong(b_idx * B_blk + tb + r) * ulong(kvdim) + ulong(kvh) * 128ul + ulong(lc);
              kp = blk_k + off; vp = blk_v + off;
            } else {
              const int st = (swa_ring_cap > 0) ? ((tb + r) % swa_ring_cap) : (tb + r);
              const ulong off = ulong(st) * ulong(kvdim) + ulong(kvh) * 128ul + ulong(lc);
              kp = (device const ushort*)ctx_k + off;
              vp = (device const ushort*)ctx_v + off;
            }
            for (int i = 0; i < 8; ++i) {
              sK[r][lc + i] = as_type<half>(kp[i]);
              sV[r][lc + i] = as_type<half>(vp[i]);
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int r = 0; r < t_cnt; ++r) {
        const float4 kv = float4(float(sK[r][d4 + 0]), float(sK[r][d4 + 1]),
                                 float(sK[r][d4 + 2]), float(sK[r][d4 + 3]));
        const float score = simd_sum(dot(qv, kv));
        const float new_max = max(run_max, score);
        const float alpha = (run_sum > 0.0f) ? exp(run_max - new_max) : 0.0f;
        const float p = exp(score - new_max);
        run_sum = run_sum * alpha + p;
        run_max = new_max;
        const float4 vv = float4(float(sV[r][d4 + 0]), float(sV[r][d4 + 1]),
                                 float(sV[r][d4 + 2]), float(sV[r][d4 + 3]));
        acc = acc * alpha + p * vv;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const float inv = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
  float4 ov = acc * inv;
  if (TQ4_KV) {
    tq_fwht128_simd32(ov, lane, true);
  }
  const ulong oi = ulong(bm) * ulong(qdim) + ulong(qh) * 128ul + ulong(d4);
  out_f32[oi + 0] = ov.x; out_f32[oi + 1] = ov.y; out_f32[oi + 2] = ov.z; out_f32[oi + 3] = ov.w;
  if (out_f16 != nullptr) {
    out_f16[oi + 0] = f32_to_f16(ov.x);
    out_f16[oi + 1] = f32_to_f16(ov.y);
    out_f16[oi + 2] = f32_to_f16(ov.z);
    out_f16[oi + 3] = f32_to_f16(ov.w);
  }
}

kernel void k_muse_dflash_bidir_attn_tiled(
    constant MuseDFlashBidirAttnTiledArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half sK[16][128];
  threadgroup half sV[16][128];
  muse_dflash_bidir_attn_tiled_impl<false>(
      a.q, a.ctx_k_ptrs, a.ctx_v_ptrs, a.ctx_lens, a.blk_k, a.blk_v,
      a.out_f32, a.out_f16, a.B_blk, a.n_heads, a.n_kv, a.head_dim,
      a.swa_window, a.swa_ring_cap, 0, sK, sV, tgid, tid, lane, sg);
}

struct MuseDFlashBidirAttnTiledTq4Args {
  device const float*  q;
  device const ulong*  ctx_k_ptrs;
  device const ulong*  ctx_v_ptrs;
  device const int*    ctx_lens;
  device const ushort* blk_k;
  device const ushort* blk_v;
  device float*        out_f32;
  device ushort*       out_f16;
  int                  B_blk;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  swa_window;
  int                  swa_ring_cap;
  int                  tq4_row_bytes;
};

kernel void k_muse_dflash_bidir_attn_tiled_tq4(
    constant MuseDFlashBidirAttnTiledTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half sK[16][128];
  threadgroup half sV[16][128];
  muse_dflash_bidir_attn_tiled_impl<true>(
      a.q, a.ctx_k_ptrs, a.ctx_v_ptrs, a.ctx_lens, a.blk_k, a.blk_v,
      a.out_f32, a.out_f16, a.B_blk, a.n_heads, a.n_kv, a.head_dim,
      a.swa_window, a.swa_ring_cap, a.tq4_row_bytes, sK, sV, tgid, tid, lane, sg);
}

struct MuseGqaFlashReduceMetaArgs {
  device const float*  qkvg;
  device const float*  o_part;
  device const float*  m_part;
  device const float*  l_part;
  device const int*    dev_n_splits;
  device float*        out_f32;
  device ushort*       out_f16;
  device ushort*       out_bf16;
  int                  M;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  n_splits_stride;
  int                  is_tq4;
  int                  salt_layer;
};

kernel void k_muse_gqa16_flash_reduce_gate_meta(
    constant MuseGqaFlashReduceMetaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int qh = int(tgid.x);
  const int m = int(tgid.y);
  const int d = int(tid);
  if (qh >= a.n_heads || m >= a.M || d >= a.head_dim) return;
  const int ns = clamp((a.dev_n_splits != nullptr) ? a.dev_n_splits[0] : a.n_splits_stride, 1, a.n_splits_stride);

  threadgroup float s_m[64];
  threadgroup float s_l[64];
  threadgroup float s_w[64];
  threadgroup float s_o[128];
  threadgroup float s_inv_l;

  const ulong ml_base = (ulong(m) * ulong(a.n_heads) + ulong(qh)) * ulong(a.n_splits_stride);
  if (d < ns) {
    s_m[d] = a.m_part[ml_base + ulong(d)];
    s_l[d] = a.l_part[ml_base + ulong(d)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (d == 0) {
    float m_tot = -1e30f;
    for (int s = 0; s < ns; ++s) {
      if (s_l[s] > 0.0f) m_tot = max(m_tot, s_m[s]);
    }
    float l_tot = 0.0f;
    for (int s = 0; s < ns; ++s) {
      if (s_l[s] > 0.0f) {
        const float w = exp(s_m[s] - m_tot);
        s_w[s] = w;
        l_tot = fma(w, s_l[s], l_tot);
      } else {
        s_w[s] = 0.0f;
      }
    }
    s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float o_acc = 0.0f;
  const ulong o_base = ml_base * ulong(a.head_dim) + ulong(d);
  for (int s = 0; s < ns; ++s) {
    const float w = s_w[s];
    if (w > 0.0f) o_acc = fma(w, a.o_part[o_base + ulong(s) * ulong(a.head_dim)], o_acc);
  }
  float o_val = o_acc * s_inv_l;
  if (a.is_tq4 != 0 && a.head_dim == 128) {
    s_o[d] = o_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 32) {
      const int d4 = d << 2;
      float4 ov = float4(s_o[d4 + 0], s_o[d4 + 1], s_o[d4 + 2], s_o[d4 + 3]);
      tq_fwht128_simd32(ov, uint(d), true, tq_fwht_kv_salt(a.salt_layer, qh / (a.n_heads / a.n_kv)));
      s_o[d4 + 0] = ov.x; s_o[d4 + 1] = ov.y; s_o[d4 + 2] = ov.z; s_o[d4 + 3] = ov.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o_val = s_o[d];
  }
  const int qdim = a.n_heads * a.head_dim;
  const int kvdim = a.n_kv * a.head_dim;
  const int qkvg_stride = 2 * qdim + 2 * kvdim;
  const float gate = a.qkvg[ulong(m) * ulong(qkvg_stride) + ulong(qdim) + ulong(qh) * ulong(a.head_dim) + ulong(d)];
  const float res = o_val * muse_sigmoid(gate);
  const ulong out_i = ulong(m) * ulong(qdim) + ulong(qh) * ulong(a.head_dim) + ulong(d);
  a.out_f32[out_i] = res;
  if (a.out_f16 != nullptr) a.out_f16[out_i] = f32_to_f16(res);
  if (a.out_bf16 != nullptr) a.out_bf16[out_i] = f32_to_bf16(res);
}

struct MuseGqaTreeSharedTq4Args {
  device const float* qkvg;
  device const uchar* k_cache_single;
  device const uchar* v_cache_single;
  device const ulong* slot_k_ptrs;
  device const ulong* slot_v_ptrs;
  device const int*   dev_rope_pos;
  device const int*   dev_base_pos;
  device const ulong* dev_ancestry_mask;
  device const int*   dev_row_base_pos;
  device const int*   dev_row_tail_off;
  device const int*   dev_row_tail_len;
  device const int*   dev_n_splits_ptr;
  device float*       out_f32;
  device ushort*      out_f16;
  device ushort*      out_bf16;
  device float*       o_part;
  device float*       m_part;
  device float*       l_part;
  int                 pos0;
  int                 M;
  int                 n_heads;
  int                 n_kv;
  int                 head_dim;
  int                 swa_window;
  int                 swa_ring_cap;
  int                 tq4_row_bytes;
  int                 n_splits;
  int                 is_bidir;
  int                 full_page_toks;
  int                 salt_layer;
};

// Shared-KV Tree Attention (8 rows x 16 Q heads per TG = 128x KV reuse!).
// Grid: (n_kv, (M + 7) / 8, n_splits), Block: 256 (8 simdgroups).
template <bool kIsTq4, bool kIsKTq8 = false>
inline void muse_gqa16_tree_shared_core(
    device const float* qkvg,
    device const uchar* k_cache_single,
    device const uchar* v_cache_single,
    device const ulong* slot_k_ptrs,
    device const ulong* slot_v_ptrs,
    device const int*   dev_rope_pos,
    device const int*   dev_base_pos,
    device const ulong* dev_ancestry_mask,
    device const int*   dev_row_base_pos,
    device const int*   dev_row_tail_off,
    device const int*   dev_row_tail_len,
    device const int*   dev_n_splits_ptr,
    device float*       out_f32,
    device ushort*      out_f16,
    device ushort*      out_bf16,
    device float*       o_part,
    device float*       m_part,
    device float*       l_part,
    int                 pos0,
    int                 M,
    int                 n_heads,
    int                 n_kv,
    int                 head_dim,
    int                 swa_window,
    int                 swa_ring_cap,
    int                 tq4_row_bytes,
    int                 n_splits,
    int                 is_bidir,
    int                 full_page_toks,
    threadgroup half    (&sK)[16][128],
    threadgroup half    (&sV)[16][128],
    uint3 tgid, uint3 ntg, uint tid, uint lane, uint sg,
    int                 salt_layer = -1) {
  if (head_dim != 128 || M <= 0) return;
  const int G = n_heads / n_kv;
  if (G > 16) return;
  const int kvh = int(tgid.x);
  const int gy_tot = int(ntg.y);
  const int wg_stride =
      (slot_k_ptrs != nullptr && gy_tot > 0 && (M % gy_tot) == 0 && (M / gy_tot) > 0 && (M / gy_tot) < 8)
          ? (M / gy_tot)
          : 8;
  const int wg_m = int(tgid.y) * wg_stride;
  const int split_id = int(tgid.z);
  const int active_splits = (dev_n_splits_ptr != nullptr) ? dev_n_splits_ptr[0] : n_splits;
  if (kvh >= n_kv || wg_m >= M || split_id >= n_splits) return;

  const int m_row = wg_m + int(sg);
  const int q_cnt = min(wg_stride, M - wg_m);
  const int q_base = kvh * G;
  const bool active_wave = (int(sg) < q_cnt);
  const bool use_split_out = (o_part != nullptr && m_part != nullptr && l_part != nullptr && n_splits > 1);

  if (split_id >= active_splits) {
    if (use_split_out && active_wave && int(lane) < G) {
      const ulong ml_idx = (ulong(m_row) * ulong(n_heads) + ulong(q_base + int(lane))) * ulong(n_splits) + ulong(split_id);
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const bool is_batched = (slot_k_ptrs != nullptr);
  device const uchar* kc = is_batched ? (device const uchar*)slot_k_ptrs[wg_m] : k_cache_single;
  device const uchar* vc = is_batched ? (device const uchar*)slot_v_ptrs[wg_m] : v_cache_single;
  const int base_p = (dev_row_base_pos != nullptr) ? dev_row_base_pos[wg_m]
                     : ((dev_base_pos != nullptr) ? dev_base_pos[0] : pos0);
  const int tail_off = (dev_row_tail_off != nullptr) ? dev_row_tail_off[wg_m] : 0;
  const int tail_len = (dev_row_tail_len != nullptr) ? dev_row_tail_len[wg_m] : M;

  int wg_t_start = base_p;
  for (int r = 0; r < q_cnt; ++r) {
    const int qp = (dev_rope_pos != nullptr) ? dev_rope_pos[wg_m + r] : (base_p + wg_m + r);
    const int ts = (swa_window > 0 && (qp + 1) > swa_window) ? min(base_p, max(0, qp + 1 - swa_window)) : 0;
    if (ts < wg_t_start) wg_t_start = ts;
  }
  const int prefix_len = max(0, base_p - wg_t_start);
  const int chunk = (prefix_len + max(1, active_splits) - 1) / max(1, active_splits);
  const int s_lo = split_id * chunk;
  const int s_hi = min(prefix_len, s_lo + chunk);
  const int range_len = max(0, s_hi - s_lo);
  const bool do_tail = (split_id == 0 && tail_len > 0);
  const int total_toks = range_len + (do_tail ? tail_len : 0);

  if (total_toks <= 0) {
    if (use_split_out && active_wave && int(lane) < G) {
      const ulong ml_idx = (ulong(m_row) * ulong(n_heads) + ulong(q_base + int(lane))) * ulong(n_splits) + ulong(split_id);
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
    return;
  }

  const int qdim = n_heads * 128;
  const int kvdim = n_kv * 128;
  const int qkvg_stride = 2 * qdim + 2 * kvdim;
  const int d4 = int(lane) << 2;
  const float scale = rsqrt(128.0f);
  const int page_toks = (swa_ring_cap > 0) ? 0 : full_page_toks;
  const ulong sc_off = ulong(n_kv) * 64ul + ulong(kvh) * 2ul;
  const int k_rb = kIsKTq8 ? muse_tq8_row_bytes(n_kv) : tq4_row_bytes;
  const ulong k_sc_off = ulong(n_kv) * 128ul + ulong(kvh) * 2ul;
  const uint salt = tq_fwht_kv_salt(salt_layer, kvh);

  const int q_lpos = active_wave
                         ? ((dev_rope_pos != nullptr) ? dev_rope_pos[m_row] : (base_p + m_row))
                         : base_p;
  const int t_start_w = (swa_window > 0 && (q_lpos + 1) > swa_window)
                            ? min(base_p, max(0, q_lpos + 1 - swa_window)) : 0;
  const ulong mask64 = (active_wave && dev_ancestry_mask != nullptr) ? dev_ancestry_mask[m_row] : ~0ul;

  // 4-head tiled online softmax keeps register footprint ~40 floats/thread (zero spill on Apple7-9).
  float4 qv[4];
  float4 ov[4];
  float run_max[4];
  float run_sum[4];
  device const float* q_row = qkvg + ulong(min(m_row, M - 1)) * ulong(qkvg_stride) + ulong(q_base) * 128ul;
  device const float* g_ptr = qkvg + ulong(min(m_row, M - 1)) * ulong(qkvg_stride) + ulong(qdim) + ulong(q_base) * 128ul;
  device float* om = (out_f32 != nullptr) ? (out_f32 + ulong(min(m_row, M - 1)) * ulong(qdim) + ulong(q_base) * 128ul) : nullptr;
  device ushort* of = (out_f16 != nullptr) ? (out_f16 + ulong(min(m_row, M - 1)) * ulong(qdim) + ulong(q_base) * 128ul) : nullptr;
  device ushort* ob = (out_bf16 != nullptr) ? (out_bf16 + ulong(min(m_row, M - 1)) * ulong(qdim) + ulong(q_base) * 128ul) : nullptr;

  for (int h0 = 0; h0 < G; h0 += 4) {
    const int h_cnt = min(4, G - h0);
    for (int hi = 0; hi < 4; ++hi) {
      const bool h_ok = active_wave && (hi < h_cnt);
      const int h = h0 + hi;
      qv[hi] = h_ok
                   ? float4(q_row[h * 128 + d4 + 0], q_row[h * 128 + d4 + 1],
                            q_row[h * 128 + d4 + 2], q_row[h * 128 + d4 + 3]) * scale
                   : float4(0.0f);
      ov[hi] = float4(0.0f);
      run_max[hi] = -1e30f;
      run_sum[hi] = 0.0f;
    }

    for (int tb = 0; tb < total_toks; tb += 16) {
      const int t_cnt = min(16, total_toks - tb);
      const int idx = int(tid);
      const int ti = idx >> 4;
      const int w8 = idx & 15;
      if (ti < t_cnt) {
        const int d8 = w8 << 3;
        const int t_idx = tb + ti;
        const int t_abs = (t_idx < range_len) ? (wg_t_start + s_lo + t_idx) : (base_p + (t_idx - range_len));
        if (kIsTq4) {
          device const uchar* kr = muse_kv_row_ro_bytes(kc, t_abs, k_rb, swa_ring_cap, page_toks);
          device const uchar* vr = muse_kv_row_ro_bytes(vc, t_abs, tq4_row_bytes, swa_ring_cap, page_toks);
          if (kIsKTq8) {
            const uint2 kpk = *reinterpret_cast<device const uint2*>(kr + ulong(kvh) * 128ul + ulong(w8) * 8ul);
            const half ksc = as_type<half>(*reinterpret_cast<device const ushort*>(kr + k_sc_off));
            *reinterpret_cast<threadgroup half4*>(&sK[ti][d8 + 0]) = tq_tq8_unpack_h4(kpk.x, ksc);
            *reinterpret_cast<threadgroup half4*>(&sK[ti][d8 + 4]) = tq_tq8_unpack_h4(kpk.y, ksc);
          } else {
            const uint kpk = *reinterpret_cast<device const uint*>(kr + ulong(kvh) * 64ul + ulong(w8) * 4ul);
            const half ksc = *reinterpret_cast<device const half*>(kr + sc_off);
            *reinterpret_cast<threadgroup half4*>(&sK[ti][d8 + 0]) = muse_tq4_unpack_h4(ushort(kpk), ksc);
            *reinterpret_cast<threadgroup half4*>(&sK[ti][d8 + 4]) = muse_tq4_unpack_h4(ushort(kpk >> 16u), ksc);
          }
          const uint vpk = *reinterpret_cast<device const uint*>(vr + ulong(kvh) * 64ul + ulong(w8) * 4ul);
          const half vsc = *reinterpret_cast<device const half*>(vr + sc_off);
          *reinterpret_cast<threadgroup half4*>(&sV[ti][d8 + 0]) = muse_tq4_unpack_h4(ushort(vpk), vsc);
          *reinterpret_cast<threadgroup half4*>(&sV[ti][d8 + 4]) = muse_tq4_unpack_h4(ushort(vpk >> 16u), vsc);
        } else {
          device const ushort* kr = muse_kv_row_ro((device const ushort*)kc, t_abs, kvdim, swa_ring_cap, page_toks) +
                                    ulong(kvh) * 128ul + ulong(d8);
          device const ushort* vr = muse_kv_row_ro((device const ushort*)vc, t_abs, kvdim, swa_ring_cap, page_toks) +
                                    ulong(kvh) * 128ul + ulong(d8);
          *reinterpret_cast<threadgroup uint4*>(&sK[ti][d8]) = *reinterpret_cast<device const uint4*>(kr);
          *reinterpret_cast<threadgroup uint4*>(&sV[ti][d8]) = *reinterpret_cast<device const uint4*>(vr);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (active_wave) {
        for (int ti_r = 0; ti_r < t_cnt; ++ti_r) {
          const int t_idx = tb + ti_r;
          bool valid = true;
          if (t_idx < range_len) {
            const int t_abs = wg_t_start + s_lo + t_idx;
            valid = (t_abs >= t_start_w);
          } else {
            const int j = t_idx - range_len;
            if (is_bidir == 0) {
              const bool mask_ok = (dev_ancestry_mask != nullptr)
                                       ? (j < 64 && ((mask64 >> ulong(j)) & 1ul) != 0ul)
                                       : (j <= (m_row - tail_off));
              const int k_lpos = (dev_rope_pos != nullptr) ? dev_rope_pos[tail_off + j] : (base_p + j);
              const bool swa_ok = (swa_window <= 0) || ((q_lpos - k_lpos) < swa_window);
              valid = mask_ok && swa_ok;
            }
          }
          if (!valid) continue;
          const float4 kv = float4(float(sK[ti_r][d4 + 0]), float(sK[ti_r][d4 + 1]),
                                   float(sK[ti_r][d4 + 2]), float(sK[ti_r][d4 + 3]));
          const float4 vv = float4(float(sV[ti_r][d4 + 0]), float(sV[ti_r][d4 + 1]),
                                   float(sV[ti_r][d4 + 2]), float(sV[ti_r][d4 + 3]));
          for (int hi = 0; hi < h_cnt; ++hi) {
            const float score = simd_sum(dot(qv[hi], kv));
            const float new_max = max(run_max[hi], score);
            const float alpha = (run_sum[hi] > 0.0f) ? exp(run_max[hi] - new_max) : 0.0f;
            const float p = exp(score - new_max);
            run_sum[hi] = run_sum[hi] * alpha + p;
            run_max[hi] = new_max;
            ov[hi] = ov[hi] * alpha + p * vv;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_wave) {
      if (use_split_out) {
        for (int hi = 0; hi < h_cnt; ++hi) {
          const int h = h0 + hi;
          const ulong ml_idx = (ulong(m_row) * ulong(n_heads) + ulong(q_base + h)) * ulong(n_splits) + ulong(split_id);
          const ulong o_base = ml_idx * 128ul + ulong(d4);
          o_part[o_base + 0] = ov[hi].x;
          o_part[o_base + 1] = ov[hi].y;
          o_part[o_base + 2] = ov[hi].z;
          o_part[o_base + 3] = ov[hi].w;
          if (lane == 0u) {
            m_part[ml_idx] = run_max[hi];
            l_part[ml_idx] = run_sum[hi];
          }
        }
      } else {
        for (int hi = 0; hi < h_cnt; ++hi) {
          const int h = h0 + hi;
          const float inv_l = (run_sum[hi] > 0.0f) ? (1.0f / run_sum[hi]) : 0.0f;
          float4 res = ov[hi] * inv_l;
          if (kIsTq4) {
            tq_fwht128_simd32(res, lane, true, salt);
          }
          const ulong base_i = ulong(h) * 128ul + ulong(d4);
          const float r0 = res.x * muse_sigmoid(g_ptr[base_i + 0]);
          const float r1 = res.y * muse_sigmoid(g_ptr[base_i + 1]);
          const float r2 = res.z * muse_sigmoid(g_ptr[base_i + 2]);
          const float r3 = res.w * muse_sigmoid(g_ptr[base_i + 3]);
          om[base_i + 0] = r0; om[base_i + 1] = r1; om[base_i + 2] = r2; om[base_i + 3] = r3;
          if (of != nullptr) {
            of[base_i + 0] = f32_to_f16(r0); of[base_i + 1] = f32_to_f16(r1);
            of[base_i + 2] = f32_to_f16(r2); of[base_i + 3] = f32_to_f16(r3);
          }
          if (ob != nullptr) {
            ob[base_i + 0] = f32_to_bf16(r0); ob[base_i + 1] = f32_to_bf16(r1);
            ob[base_i + 2] = f32_to_bf16(r2); ob[base_i + 3] = f32_to_bf16(r3);
          }
        }
      }
    }
  }
}

struct MuseGqaTreeSharedArgs {
  device const float* qkvg;
  device const uchar* k_cache_single;
  device const uchar* v_cache_single;
  device const ulong* slot_k_ptrs;
  device const ulong* slot_v_ptrs;
  device const int*   dev_rope_pos;
  device const int*   dev_base_pos;
  device const ulong* dev_ancestry_mask;
  device const int*   dev_row_base_pos;
  device const int*   dev_row_tail_off;
  device const int*   dev_row_tail_len;
  device const int*   dev_n_splits_ptr;
  device float*       out_f32;
  device ushort*      out_f16;
  device ushort*      out_bf16;
  device float*       o_part;
  device float*       m_part;
  device float*       l_part;
  int                 pos0;
  int                 M;
  int                 n_heads;
  int                 n_kv;
  int                 head_dim;
  int                 swa_window;
  int                 swa_ring_cap;
  int                 n_splits;
  int                 is_bidir;
  int                 full_page_toks;
};

kernel void k_muse_gqa16_tree_shared(
    constant MuseGqaTreeSharedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half sK[16][128];
  threadgroup half sV[16][128];
  muse_gqa16_tree_shared_core<false>(
      a.qkvg, a.k_cache_single, a.v_cache_single, a.slot_k_ptrs, a.slot_v_ptrs,
      a.dev_rope_pos, a.dev_base_pos, a.dev_ancestry_mask,
      a.dev_row_base_pos, a.dev_row_tail_off, a.dev_row_tail_len, a.dev_n_splits_ptr,
      a.out_f32, a.out_f16, a.out_bf16, a.o_part, a.m_part, a.l_part,
      a.pos0, a.M, a.n_heads, a.n_kv, a.head_dim, a.swa_window, a.swa_ring_cap,
      0, a.n_splits, a.is_bidir, a.full_page_toks, sK, sV, tgid, ntg, tid, lane, sg);
}

kernel void k_muse_gqa16_tree_shared_tq4(
    constant MuseGqaTreeSharedTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half sK[16][128];
  threadgroup half sV[16][128];
  muse_gqa16_tree_shared_core<true, false>(
      a.qkvg, a.k_cache_single, a.v_cache_single, a.slot_k_ptrs, a.slot_v_ptrs,
      a.dev_rope_pos, a.dev_base_pos, a.dev_ancestry_mask,
      a.dev_row_base_pos, a.dev_row_tail_off, a.dev_row_tail_len, a.dev_n_splits_ptr,
      a.out_f32, a.out_f16, a.out_bf16, a.o_part, a.m_part, a.l_part,
      a.pos0, a.M, a.n_heads, a.n_kv, a.head_dim, a.swa_window, a.swa_ring_cap,
      a.tq4_row_bytes, a.n_splits, a.is_bidir, a.full_page_toks, sK, sV, tgid, ntg, tid, lane, sg,
      a.salt_layer);
}

kernel void k_muse_gqa16_tree_shared_tq8k(
    constant MuseGqaTreeSharedTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half sK[16][128];
  threadgroup half sV[16][128];
  muse_gqa16_tree_shared_core<true, true>(
      a.qkvg, a.k_cache_single, a.v_cache_single, a.slot_k_ptrs, a.slot_v_ptrs,
      a.dev_rope_pos, a.dev_base_pos, a.dev_ancestry_mask,
      a.dev_row_base_pos, a.dev_row_tail_off, a.dev_row_tail_len, a.dev_n_splits_ptr,
      a.out_f32, a.out_f16, a.out_bf16, a.o_part, a.m_part, a.l_part,
      a.pos0, a.M, a.n_heads, a.n_kv, a.head_dim, a.swa_window, a.swa_ring_cap,
      a.tq4_row_bytes, a.n_splits, a.is_bidir, a.full_page_toks, sK, sV, tgid, ntg, tid, lane, sg,
      a.salt_layer);
}

// Apple10 (M5) Metal 4.1 MPP Shared-KV Tree Attention: 4 query rows x 16 Q heads = 64x32x128 tiles.
// Grid: (n_kv, (M + mpp_stride - 1) / mpp_stride, n_splits), Block: 128 (4 simdgroups).
// TG SRAM: sQ[64*128] (16 KiB) + sKV[32*128] (8 KiB) + sP[64*32] (4 KiB) + stats (1.25 KiB) = 29.25 KiB.
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 410 && defined(__HAVE_TENSOR_MULTIPLANE__)
struct MuseTreeSharedMppSmem {
  half  sQ[64 * 128];
  half  sKV[32 * 128];
  half  sP[64 * 32];
  float s_m_half[2][64];
  float s_l_half[2][64];
  float s_exp[64];
};

template <bool kIsTq4, bool kIsKTq8 = false>
inline void muse_gqa16_tree_shared_mpp_core(
    device const float* qkvg,
    device const uchar* k_cache_single,
    device const uchar* v_cache_single,
    device const ulong* slot_k_ptrs,
    device const ulong* slot_v_ptrs,
    device const int*   dev_rope_pos,
    device const int*   dev_base_pos,
    device const ulong* dev_ancestry_mask,
    device const int*   dev_row_base_pos,
    device const int*   dev_row_tail_off,
    device const int*   dev_row_tail_len,
    device const int*   dev_n_splits_ptr,
    device float*       out_f32,
    device ushort*      out_f16,
    device ushort*      out_bf16,
    device float*       o_part,
    device float*       m_part,
    device float*       l_part,
    int                 pos0,
    int                 M,
    int                 n_heads,
    int                 n_kv,
    int                 head_dim,
    int                 swa_window,
    int                 swa_ring_cap,
    int                 tq4_row_bytes,
    int                 n_splits,
    int                 is_bidir,
    int                 full_page_toks,
    threadgroup MuseTreeSharedMppSmem& smem,
    uint3 tgid, uint3 ntg, uint tid, uint lane, uint sg,
    int                 salt_layer = -1) {
  using namespace mpp::tensor_ops;
  if (head_dim != 128 || M <= 0 || n_kv <= 0) return;
  const int G = n_heads / n_kv;
  if (G != 16) return;
  const int kvh = int(tgid.x);
  const int gy_tot = int(ntg.y);
  const bool is_batched = (slot_k_ptrs != nullptr);
  const int wg_stride =
      (is_batched && gy_tot > 0 && (M % gy_tot) == 0 && (M / gy_tot) > 0 && (M / gy_tot) < 4)
          ? (M / gy_tot)
          : 4;
  const int wg_m = int(tgid.y) * wg_stride;
  const int split_id = int(tgid.z);
  const int active_splits = (dev_n_splits_ptr != nullptr) ? dev_n_splits_ptr[0] : n_splits;
  if (kvh >= n_kv || wg_m >= M || split_id >= n_splits) return;

  const int q_cnt = min(wg_stride, M - wg_m);
  const int q_base = kvh * G;
  const bool use_split_out = (o_part != nullptr && m_part != nullptr && l_part != nullptr && n_splits > 1);
  auto write_empty_split = [&]() {
    if (!use_split_out) return;
    for (int i = int(tid); i < q_cnt * G; i += 128) {
      const int m_r = wg_m + (i / G);
      const int gh = i % G;
      const ulong ml_idx = (ulong(m_r) * ulong(n_heads) + ulong(q_base + gh)) * ulong(n_splits) + ulong(split_id);
      m_part[ml_idx] = -1e30f;
      l_part[ml_idx] = 0.0f;
    }
  };
  if (split_id >= active_splits) {
    write_empty_split();
    return;
  }

  device const uchar* kc = is_batched ? (device const uchar*)slot_k_ptrs[wg_m] : k_cache_single;
  device const uchar* vc = is_batched ? (device const uchar*)slot_v_ptrs[wg_m] : v_cache_single;
  const int base_p = (dev_row_base_pos != nullptr) ? dev_row_base_pos[wg_m]
                     : ((dev_base_pos != nullptr) ? dev_base_pos[0] : pos0);
  const int tail_off = (dev_row_tail_off != nullptr) ? dev_row_tail_off[wg_m] : 0;
  const int tail_len = (dev_row_tail_len != nullptr) ? dev_row_tail_len[wg_m] : M;

  int wg_t_start = base_p;
  int max_q_t_start = 0;
  int q_lpos_4[4];
  int q_t_start_4[4];
  ulong q_mask64_4[4];
  for (int r = 0; r < 4; ++r) {
    const bool ok = (r < q_cnt);
    const int mr = wg_m + min(r, q_cnt - 1);
    const int qp = (dev_rope_pos != nullptr) ? dev_rope_pos[mr] : (base_p + mr);
    const int ts = (swa_window > 0 && (qp + 1) > swa_window) ? min(base_p, max(0, qp + 1 - swa_window)) : 0;
    q_lpos_4[r] = qp;
    q_t_start_4[r] = ts;
    q_mask64_4[r] = (ok && dev_ancestry_mask != nullptr) ? dev_ancestry_mask[mr] : ~0ul;
    if (ok) {
      if (ts < wg_t_start) wg_t_start = ts;
      if (ts > max_q_t_start) max_q_t_start = ts;
    }
  }
  const int prefix_len = max(0, base_p - wg_t_start);
  const int chunk = (prefix_len + max(1, active_splits) - 1) / max(1, active_splits);
  const int s_lo = split_id * chunk;
  const int s_hi = min(prefix_len, s_lo + chunk);
  const int range_len = max(0, s_hi - s_lo);
  const bool do_tail = (split_id == 0 && tail_len > 0);
  const int total_toks = range_len + (do_tail ? tail_len : 0);
  if (total_toks <= 0) {
    write_empty_split();
    return;
  }

  const int qdim = n_heads * 128;
  const int kvdim = n_kv * 128;
  const int qkvg_stride = 2 * qdim + 2 * kvdim;
  const int page_toks = (swa_ring_cap > 0) ? 0 : full_page_toks;
  const ulong tq4_sc_off = ulong(n_kv) * 64ul + ulong(kvh) * 2ul;
  const int k_rb = kIsKTq8 ? muse_tq8_row_bytes(n_kv) : tq4_row_bytes;
  const ulong tq8_sc_off = ulong(n_kv) * 128ul + ulong(kvh) * 2ul;
  const uint salt = tq_fwht_kv_salt(salt_layer, kvh);

  threadgroup half* sQ = smem.sQ;
  threadgroup half* sKV = smem.sKV;
  threadgroup half* sP = smem.sP;
  threadgroup float (*s_m_half)[64] = smem.s_m_half;
  threadgroup float (*s_l_half)[64] = smem.s_l_half;
  threadgroup float* s_exp = smem.s_exp;

  // Stage Q once: row qr = gh * 4 + ml (gh in 0..15, ml in 0..3). 128 threads x 64 halfs.
  for (int idx = int(tid); idx < 64 * 32; idx += 128) {
    const int qr = idx >> 5;
    const int d4 = (idx & 31) << 2;
    const int ml = qr & 3;
    half4 qh = half4(0.0h);
    if (ml < q_cnt) {
      const int gh = qr >> 2;
      const ulong off = ulong(wg_m + ml) * ulong(qkvg_stride) + ulong(q_base + gh) * 128ul + ulong(d4);
      const float4 qf = *reinterpret_cast<device const float4*>(qkvg + off);
      qh = half4(qf);
    }
    *reinterpret_cast<threadgroup half4*>(sQ + qr * 128 + d4) = qh;
  }

  constexpr auto dQK = matmul2d_descriptor(
      64, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto dPV = matmul2d_descriptor(
      64, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dQK, execution_simdgroups<4>> opQK;
  matmul2d<dPV, execution_simdgroups<4>> opPV;

  auto mQ = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
      sQ, dextents<int32_t, 2>(128, 64));
  auto mKV = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
      sKV, dextents<int32_t, 2>(128, 32));
  auto mP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
      sP, dextents<int32_t, 2>(32, 64));
  auto s_ct = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mKV), float>();
  auto o_ct = opPV.get_destination_cooperative_tensor<decltype(mP), decltype(mKV), float>();
#pragma unroll
  for (unsigned short i = 0; i < o_ct.get_capacity(); ++i) {
    if (o_ct.is_valid_element(i)) o_ct[i] = 0.0f;
  }

  // Exact Apple10 matmul2d<64,32,128,4sg> layout: cap=16, 4 rows x 4 contiguous cols/lane,
  // sg&1 splits cols 0..15 / 16..31; xor=1 and xor=8 reduce all 16 cols inside each simdgroup.
  const auto co0 = s_ct.get_multidimensional_index(static_cast<unsigned short>(0));
  const int c_base = int(co0[0]);
  const int r_base = int(co0[1]);
  const int rows[4] = {r_base, r_base + 8, r_base + 32, r_base + 40};
  const int sg_half = int(sg & 1u);
  const bool is_col_leader = ((lane & 9u) == 0u);
  const float scale_l2 = rsqrt(128.0f) * kMuseAttnLog2E;
  bool r_ok[4];
  int q_ml_r[4];
  int q_pos_r[4];
  int q_ts_r[4];
  ulong q_m64_r[4];
#pragma unroll
  for (int ri = 0; ri < 4; ++ri) {
    const int ml = rows[ri] & 3;
    q_ml_r[ri] = ml;
    r_ok[ri] = (ml < q_cnt);
    q_pos_r[ri] = q_lpos_4[ml];
    q_ts_r[ri] = q_t_start_4[ml];
    q_m64_r[ri] = q_mask64_4[ml];
  }

  float m_loc[4] = {kMuseAttnNegInf, kMuseAttnNegInf, kMuseAttnNegInf, kMuseAttnNegInf};
  float l_loc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int ki_l = int(tid >> 2u);
  const int kq_l = int(tid & 3u);

  auto stage_tile = [&](device const uchar* raw, int tb, int tn, bool is_k) {
    const int t_idx = tb + ki_l;
    const int kp = (t_idx < range_len) ? (wg_t_start + s_lo + t_idx) : (base_p + (t_idx - range_len));
    muse_stage_kv_row_mpp<kIsTq4, kIsKTq8, 4>(
        sKV, raw, ki_l, tn, kp, kq_l, kvh, kvdim,
        swa_ring_cap, page_toks, tq4_row_bytes, k_rb,
        tq4_sc_off, tq8_sc_off, is_k);
  };

  for (int tb = 0; tb < total_toks; tb += 32) {
    const int tn = min(32, total_toks - tb);
    const bool full_prefix = (tb + 32 <= range_len);
    const bool full_unmasked = full_prefix && (q_cnt == 4) &&
                               (swa_window <= 0 || (wg_t_start + s_lo + tb) >= max_q_t_start);
    stage_tile(kc, tb, tn, true);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    opQK.run(mQ, mKV, s_ct);

    float sc_reg[4][4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      float mx = kMuseAttnNegInf;
#pragma unroll
      for (int ci = 0; ci < 4; ++ci) {
        const int kl = c_base + ci;
        const int s_idx = ri * 4 + ci;
        bool ok = full_unmasked;
        if (!ok && r_ok[ri] && kl < tn) {
          const int t_idx = tb + kl;
          if (t_idx < range_len) {
            ok = (wg_t_start + s_lo + t_idx) >= q_ts_r[ri];
          } else if (is_bidir != 0) {
            ok = true;
          } else {
            const int j = t_idx - range_len;
            const bool mask_ok = (dev_ancestry_mask != nullptr)
                                     ? (j < 64 && ((q_m64_r[ri] >> ulong(j)) & 1ul) != 0ul)
                                     : (j <= (wg_m + q_ml_r[ri] - tail_off));
            const int k_lpos = (dev_rope_pos != nullptr) ? dev_rope_pos[tail_off + j] : (base_p + j);
            const bool swa_ok = (swa_window <= 0) || ((q_pos_r[ri] - k_lpos) < swa_window);
            ok = mask_ok && swa_ok;
          }
        }
        const float v = ok ? (s_ct[s_idx] * scale_l2) : kMuseAttnNegInf;
        sc_reg[ri][ci] = v;
        mx = max(mx, v);
      }
      mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
      mx = max(mx, simd_shuffle_xor(mx, ushort(8)));
      if (is_col_leader) s_m_half[sg_half][rows[ri]] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Overlap V staging with softmax exp2/sum (sKV dead once opQK completes).
    stage_tile(vc, tb, tn, false);

#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int qr = rows[ri];
      const float tile_max = max(s_m_half[0][qr], s_m_half[1][qr]);
      const float m_new = (l_loc[ri] > 0.0f) ? max(m_loc[ri], tile_max) : tile_max;
      const float exp_old = (l_loc[ri] > 0.0f) ? exp2(m_loc[ri] - m_new) : 0.0f;
      float ls = 0.0f;
      half4 p0 = half4(0.0h);
      if (tile_max > kMuseAttnNegInf * 0.5f) {
        const float e0 = (sc_reg[ri][0] > kMuseAttnNegInf * 0.5f) ? exp2(sc_reg[ri][0] - m_new) : 0.0f;
        const float e1 = (sc_reg[ri][1] > kMuseAttnNegInf * 0.5f) ? exp2(sc_reg[ri][1] - m_new) : 0.0f;
        const float e2 = (sc_reg[ri][2] > kMuseAttnNegInf * 0.5f) ? exp2(sc_reg[ri][2] - m_new) : 0.0f;
        const float e3 = (sc_reg[ri][3] > kMuseAttnNegInf * 0.5f) ? exp2(sc_reg[ri][3] - m_new) : 0.0f;
        ls = (e0 + e1) + (e2 + e3);
        p0 = half4(e0, e1, e2, e3);
      }
      *reinterpret_cast<threadgroup half4*>(sP + qr * 32 + c_base) = p0;
      ls += simd_shuffle_xor(ls, ushort(1));
      ls += simd_shuffle_xor(ls, ushort(8));
      if (is_col_leader) {
        s_l_half[sg_half][qr] = ls;
        if (sg_half == 0) s_exp[qr] = exp_old;
      }
      if (l_loc[ri] > 0.0f && exp_old != 1.0f) {
        const int bh = (ri >> 1) * 32 + (ri & 1) * 4;
        o_ct[bh +  0] *= exp_old; o_ct[bh +  1] *= exp_old; o_ct[bh +  2] *= exp_old; o_ct[bh +  3] *= exp_old;
        o_ct[bh +  8] *= exp_old; o_ct[bh +  9] *= exp_old; o_ct[bh + 10] *= exp_old; o_ct[bh + 11] *= exp_old;
        o_ct[bh + 16] *= exp_old; o_ct[bh + 17] *= exp_old; o_ct[bh + 18] *= exp_old; o_ct[bh + 19] *= exp_old;
        o_ct[bh + 24] *= exp_old; o_ct[bh + 25] *= exp_old; o_ct[bh + 26] *= exp_old; o_ct[bh + 27] *= exp_old;
      }
      m_loc[ri] = m_new;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int qr = rows[ri];
      l_loc[ri] = fma(l_loc[ri], s_exp[qr], s_l_half[0][qr] + s_l_half[1][qr]);
    }
    opPV.run(mP, mKV, o_ct);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Publish final (m_loc in natural log, l_loc) and run 4-quarter sO[16][128] epilogue (reusing 8 KiB sKV).
  if (is_col_leader && sg_half == 0) {
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      s_m_half[0][rows[ri]] = (l_loc[ri] > 0.0f) ? (m_loc[ri] * kMuseAttnLn2) : -1e30f;
      s_l_half[0][rows[ri]] = l_loc[ri];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float* sO = reinterpret_cast<threadgroup float*>(sKV);
  for (int qtr = 0; qtr < 4; ++qtr) {
    const int r_lo = qtr * 16;
    const int r_hi = r_lo + 16;
#pragma unroll
    for (unsigned short i = 0; i < o_ct.get_capacity(); ++i) {
      if (o_ct.is_valid_element(i)) {
        const auto co = o_ct.get_multidimensional_index(i);
        const int qr = int(co[1]);
        if (qr >= r_lo && qr < r_hi) {
          sO[(qr - r_lo) * 128 + int(co[0])] = o_ct[i];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int step = 0; step < 4; ++step) {
      const int qr_loc = int(sg) + step * 4;
      const int qr = r_lo + qr_loc;
      const int ml = qr & 3;
      if (ml < q_cnt) {
        const int gh = qr >> 2;
        const int m_r = wg_m + ml;
        const int qh_abs = q_base + gh;
        if (use_split_out) {
          const ulong ml_idx = (ulong(m_r) * ulong(n_heads) + ulong(qh_abs)) * ulong(n_splits) + ulong(split_id);
          const ulong o_base = ml_idx * 128ul;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const ulong d = ulong(int(lane) + i * 32);
            o_part[o_base + d] = sO[qr_loc * 128 + int(d)];
          }
          if (lane == 0u) {
            m_part[ml_idx] = s_m_half[0][qr];
            l_part[ml_idx] = s_l_half[0][qr];
          }
        } else {
          const float inv_l = (s_l_half[0][qr] > 0.0f) ? (1.0f / s_l_half[0][qr]) : 0.0f;
          float row_o[4] = {
              sO[qr_loc * 128 + int(lane) +  0] * inv_l,
              sO[qr_loc * 128 + int(lane) + 32] * inv_l,
              sO[qr_loc * 128 + int(lane) + 64] * inv_l,
              sO[qr_loc * 128 + int(lane) + 96] * inv_l,
          };
          if (kIsTq4) {
            tq_fwht128_simd32_strided(row_o, lane, true, salt);
          }
          const ulong g_base = ulong(m_r) * ulong(qkvg_stride) + ulong(qdim) + ulong(qh_abs) * 128ul;
          const ulong o_base = ulong(m_r) * ulong(qdim) + ulong(qh_abs) * 128ul;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const ulong d = ulong(int(lane) + i * 32);
            const float v = row_o[i] * muse_sigmoid(qkvg[g_base + d]);
            if (out_f32 != nullptr) out_f32[o_base + d] = v;
            if (out_f16 != nullptr) out_f16[o_base + d] = f32_to_f16(v);
            if (out_bf16 != nullptr) out_bf16[o_base + d] = f32_to_bf16(v);
          }
        }
      }
    }
    if (qtr < 3) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void k_muse_gqa16_tree_shared_mpp(
    constant MuseGqaTreeSharedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup MuseTreeSharedMppSmem smem;
  muse_gqa16_tree_shared_mpp_core<false, false>(
      a.qkvg, a.k_cache_single, a.v_cache_single, a.slot_k_ptrs, a.slot_v_ptrs,
      a.dev_rope_pos, a.dev_base_pos, a.dev_ancestry_mask,
      a.dev_row_base_pos, a.dev_row_tail_off, a.dev_row_tail_len, a.dev_n_splits_ptr,
      a.out_f32, a.out_f16, a.out_bf16, a.o_part, a.m_part, a.l_part,
      a.pos0, a.M, a.n_heads, a.n_kv, a.head_dim, a.swa_window, a.swa_ring_cap,
      0, a.n_splits, a.is_bidir, a.full_page_toks, smem, tgid, ntg, tid, lane, sg);
}

kernel void k_muse_gqa16_tree_shared_mpp_tq4(
    constant MuseGqaTreeSharedTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup MuseTreeSharedMppSmem smem;
  muse_gqa16_tree_shared_mpp_core<true, false>(
      a.qkvg, a.k_cache_single, a.v_cache_single, a.slot_k_ptrs, a.slot_v_ptrs,
      a.dev_rope_pos, a.dev_base_pos, a.dev_ancestry_mask,
      a.dev_row_base_pos, a.dev_row_tail_off, a.dev_row_tail_len, a.dev_n_splits_ptr,
      a.out_f32, a.out_f16, a.out_bf16, a.o_part, a.m_part, a.l_part,
      a.pos0, a.M, a.n_heads, a.n_kv, a.head_dim, a.swa_window, a.swa_ring_cap,
      a.tq4_row_bytes, a.n_splits, a.is_bidir, a.full_page_toks, smem, tgid, ntg, tid, lane, sg,
      a.salt_layer);
}

kernel void k_muse_gqa16_tree_shared_mpp_tq8k(
    constant MuseGqaTreeSharedTq4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup MuseTreeSharedMppSmem smem;
  muse_gqa16_tree_shared_mpp_core<true, true>(
      a.qkvg, a.k_cache_single, a.v_cache_single, a.slot_k_ptrs, a.slot_v_ptrs,
      a.dev_rope_pos, a.dev_base_pos, a.dev_ancestry_mask,
      a.dev_row_base_pos, a.dev_row_tail_off, a.dev_row_tail_len, a.dev_n_splits_ptr,
      a.out_f32, a.out_f16, a.out_bf16, a.o_part, a.m_part, a.l_part,
      a.pos0, a.M, a.n_heads, a.n_kv, a.head_dim, a.swa_window, a.swa_ring_cap,
      a.tq4_row_bytes, a.n_splits, a.is_bidir, a.full_page_toks, smem, tgid, ntg, tid, lane, sg,
      a.salt_layer);
}
#endif

// ===========================================================================
// Mix-A-I8 (`EXL3I8\0\0`, Zero-LUT 6-Field Weighted Irwin-Hall INT8 Trellis)
// ===========================================================================

inline void muse_exl3_fwht128_simd32(thread float4& v, uint lane) {
  {
    const float a0 = v.x, a1 = v.y, a2 = v.z, a3 = v.w;
    v.x = a0 + a1; v.y = a0 - a1; v.z = a2 + a3; v.w = a2 - a3;
  }
  {
    const float b0 = v.x, b1 = v.y, b2 = v.z, b3 = v.w;
    v.x = b0 + b2; v.y = b1 + b3; v.z = b0 - b2; v.w = b1 - b3;
  }
  for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
    const float px = simd_shuffle_xor(v.x, mask);
    const float py = simd_shuffle_xor(v.y, mask);
    const float pz = simd_shuffle_xor(v.z, mask);
    const float pw = simd_shuffle_xor(v.w, mask);
    if ((lane & uint(mask)) != 0u) {
      v.x = px - v.x; v.y = py - v.y; v.z = pz - v.z; v.w = pw - v.w;
    } else {
      v.x = v.x + px; v.y = v.y + py; v.z = v.z + pz; v.w = v.w + pw;
    }
  }
  v *= 0.08838834764831844f;
}

inline float muse_exl3_sign_at(device const uchar* bits, int idx) {
  return ((bits[idx >> 3] >> (idx & 7)) & 1u) ? -1.0f : 1.0f;
}

inline void muse_exl3i8_quant_store_simd32(
    float4 v, device char* x_q8, device float* x_d,
    int m, int blk, int K_pad, int n_ksup, uint lane) {
  float amax = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
  amax = simd_max(amax);
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  if (lane == 0u) x_d[ulong(m) * ulong(n_ksup) + ulong(blk)] = d;
  const int q0 = clamp(int(rint(v.x * inv_d)), -127, 127);
  const int q1 = clamp(int(rint(v.y * inv_d)), -127, 127);
  const int q2 = clamp(int(rint(v.z * inv_d)), -127, 127);
  const int q3 = clamp(int(rint(v.w * inv_d)), -127, 127);
  device char* dst = x_q8 + ulong(m) * ulong(K_pad) + ulong(blk << 7) + ulong(lane << 2);
  dst[0] = char(q0); dst[1] = char(q1); dst[2] = char(q2); dst[3] = char(q3);
}

inline uint2 muse_exl3i8_decode_pair_i8(uint idx12) {
  uint h0 = ((idx12 & 0xFFFu) ^ 0xA53u) * 0x9E3779B1u;
  h0 ^= h0 >> 15u;
  h0 *= 0x85EBCA77u;
  const int q0 =
      7 * int((h0 & 7u) + ((h0 >> 3u) & 7u)) +
      6 * int(((h0 >> 6u) & 7u) + ((h0 >> 9u) & 7u)) +
      4 * int(((h0 >> 12u) & 7u) + ((h0 >> 15u) & 7u)) - 119;
  uint h1 = ((idx12 & 0xFFFu) ^ 0x5CAu) * 0xC2B2AE3Du;
  h1 ^= h1 >> 15u;
  h1 *= 0x27D4EB2Fu;
  const int q1 =
      7 * int((h1 & 7u) + ((h1 >> 3u) & 7u)) +
      6 * int(((h1 >> 6u) & 7u) + ((h1 >> 9u) & 7u)) +
      4 * int(((h1 >> 12u) & 7u) + ((h1 >> 15u) & 7u)) - 119;
  return uint2(uint(q0) & 0xFFu, uint(q1) & 0xFFu);
}

inline void muse_exl3i8_unpack_tile_i8(
    device const uint* planes, int b_bits, int s, uint lane, uint lhi, uint prev_hw_lane,
    thread char (&wq)[8]) {
  const uint chunk_bits = uint(4 * b_bits);
  const uint chunk_mask = (chunk_bits >= 32u) ? 0xFFFFFFFFu : ((1u << (chunk_bits & 31u)) - 1u);
  const uint bit0 = uint(s) * chunk_bits;
  const uint wi = bit0 >> 5u;
  const uint sh = bit0 & 31u;
  uint curr_msb = 0u;
  if (sh == 0u) {
    curr_msb = planes[wi * 32u + lane] & chunk_mask;
  } else if (sh + chunk_bits <= 32u) {
    curr_msb = (planes[wi * 32u + lane] >> sh) & chunk_mask;
  } else {
    const uint lo = planes[wi * 32u + lane];
    const uint hi = planes[(wi + 1u) * 32u + lane];
    curr_msb = uint(((ulong(hi) << 32ul) | ulong(lo)) >> ulong(sh)) & chunk_mask;
  }
  const uint prev_msb = simd_shuffle(curr_msb, prev_hw_lane);
  const uint s_mask = (12u > uint(b_bits)) ? ((1u << (12u - uint(b_bits))) - 1u) : 0u;
  const uint ps = prev_msb & s_mask;
  const uint t0 = ((ps << uint(b_bits)) | (curr_msb >> uint(3 * b_bits))) & 0xFFFu;
  const uint t1 = (2 * b_bits >= 12) ? ((curr_msb >> uint(2 * b_bits)) & 0xFFFu)
                                     : (((ps << uint(2 * b_bits)) | (curr_msb >> uint(2 * b_bits))) & 0xFFFu);
  const uint t2 = (3 * b_bits >= 12) ? ((curr_msb >> uint(b_bits)) & 0xFFFu)
                                     : (((ps << uint(3 * b_bits)) | (curr_msb >> uint(b_bits))) & 0xFFFu);
  const uint t3 = curr_msb & 0xFFFu;
  (void)lhi;
  const uint2 p0 = muse_exl3i8_decode_pair_i8(t0);
  const uint2 p1 = muse_exl3i8_decode_pair_i8(t1);
  const uint2 p2 = muse_exl3i8_decode_pair_i8(t2);
  const uint2 p3 = muse_exl3i8_decode_pair_i8(t3);
  wq[0] = char(p0.x); wq[1] = char(p0.y);
  wq[2] = char(p1.x); wq[3] = char(p1.y);
  wq[4] = char(p2.x); wq[5] = char(p2.y);
  wq[6] = char(p3.x); wq[7] = char(p3.y);
}

struct MuseExl3I8PrepXArgs {
  device const float* x_f32;
  device const uchar* suh_bits;
  device char*        x_q8;
  device float*       x_d;
  int                 M;
  int                 logical_K;
  int                 K_pad;
};

kernel void k_muse_exl3i8_prep_x(
    constant MuseExl3I8PrepXArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int blk = int(tgid.x) * 8 + int(sg);
  const int m = int(tgid.y);
  if (m >= a.M || (blk << 7) >= a.K_pad) return;
  const int c0 = (blk << 7) + int(lane << 2u);
  device const float* xm = a.x_f32 + ulong(m) * ulong(a.logical_K);
  float4 v = float4(
      (c0 + 0 < a.logical_K) ? (xm[c0 + 0] * muse_exl3_sign_at(a.suh_bits, c0 + 0)) : 0.0f,
      (c0 + 1 < a.logical_K) ? (xm[c0 + 1] * muse_exl3_sign_at(a.suh_bits, c0 + 1)) : 0.0f,
      (c0 + 2 < a.logical_K) ? (xm[c0 + 2] * muse_exl3_sign_at(a.suh_bits, c0 + 2)) : 0.0f,
      (c0 + 3 < a.logical_K) ? (xm[c0 + 3] * muse_exl3_sign_at(a.suh_bits, c0 + 3)) : 0.0f);
  muse_exl3_fwht128_simd32(v, lane);
  muse_exl3i8_quant_store_simd32(v, a.x_q8, a.x_d, m, blk, a.K_pad, a.K_pad >> 7, lane);
}

struct MuseExl3I8PrepXPairArgs {
  device const float* x_f32;
  device const uchar* suh0_bits;
  device const uchar* suh1_bits;
  device char*        x_q8_0;
  device float*       x_d_0;
  device char*        x_q8_1;
  device float*       x_d_1;
  int                 M;
  int                 logical_K;
  int                 K_pad;
};

kernel void k_muse_exl3i8_prep_x_pair(
    constant MuseExl3I8PrepXPairArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int blk = int(tgid.x) * 8 + int(sg);
  const int m = int(tgid.y);
  if (m >= a.M || (blk << 7) >= a.K_pad) return;
  const int n_ksup = a.K_pad >> 7;
  const int c0 = (blk << 7) + int(lane << 2u);
  device const float* xm = a.x_f32 + ulong(m) * ulong(a.logical_K);
  float4 raw = float4(
      (c0 + 0 < a.logical_K) ? xm[c0 + 0] : 0.0f,
      (c0 + 1 < a.logical_K) ? xm[c0 + 1] : 0.0f,
      (c0 + 2 < a.logical_K) ? xm[c0 + 2] : 0.0f,
      (c0 + 3 < a.logical_K) ? xm[c0 + 3] : 0.0f);
  float4 v0 = float4(
      (c0 + 0 < a.logical_K) ? (raw.x * muse_exl3_sign_at(a.suh0_bits, c0 + 0)) : 0.0f,
      (c0 + 1 < a.logical_K) ? (raw.y * muse_exl3_sign_at(a.suh0_bits, c0 + 1)) : 0.0f,
      (c0 + 2 < a.logical_K) ? (raw.z * muse_exl3_sign_at(a.suh0_bits, c0 + 2)) : 0.0f,
      (c0 + 3 < a.logical_K) ? (raw.w * muse_exl3_sign_at(a.suh0_bits, c0 + 3)) : 0.0f);
  muse_exl3_fwht128_simd32(v0, lane);
  muse_exl3i8_quant_store_simd32(v0, a.x_q8_0, a.x_d_0, m, blk, a.K_pad, n_ksup, lane);
  if (a.x_q8_1 == nullptr || a.x_d_1 == nullptr) return;
  const uint4 s0 = *((device const uint4*)(a.suh0_bits + (blk << 4)));
  const uint4 s1 = *((device const uint4*)(a.suh1_bits + (blk << 4)));
  if (all(s0 == s1)) {
    muse_exl3i8_quant_store_simd32(v0, a.x_q8_1, a.x_d_1, m, blk, a.K_pad, n_ksup, lane);
    return;
  }
  float4 v1 = float4(
      (c0 + 0 < a.logical_K) ? (raw.x * muse_exl3_sign_at(a.suh1_bits, c0 + 0)) : 0.0f,
      (c0 + 1 < a.logical_K) ? (raw.y * muse_exl3_sign_at(a.suh1_bits, c0 + 1)) : 0.0f,
      (c0 + 2 < a.logical_K) ? (raw.z * muse_exl3_sign_at(a.suh1_bits, c0 + 2)) : 0.0f,
      (c0 + 3 < a.logical_K) ? (raw.w * muse_exl3_sign_at(a.suh1_bits, c0 + 3)) : 0.0f);
  muse_exl3_fwht128_simd32(v1, lane);
  muse_exl3i8_quant_store_simd32(v1, a.x_q8_1, a.x_d_1, m, blk, a.K_pad, n_ksup, lane);
}

struct MuseExl3I8SwigluPrepXArgs {
  device const float* gu;
  device const uchar* suh_bits;
  device float*       out_sw_f32;
  device char*        x_q8;
  device float*       x_d;
  int                 M;
  int                 logical_H;
  int                 H_pad;
};

kernel void k_muse_exl3i8_swiglu_prep_x(
    constant MuseExl3I8SwigluPrepXArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int blk = int(tgid.x) * 8 + int(sg);
  const int m = int(tgid.y);
  if (m >= a.M || (blk << 7) >= a.H_pad) return;
  const int c0 = (blk << 7) + int(lane << 2u);
  device const float* row = a.gu + ulong(m) * ulong(2 * a.logical_H);
  float4 sw = float4(0.0f);
  if (c0 + 3 < a.logical_H) {
    const float4 g = *((device const float4*)(row + c0));
    const float4 u = *((device const float4*)(row + a.logical_H + c0));
    sw = float4(muse_silu(g.x) * u.x, muse_silu(g.y) * u.y,
                muse_silu(g.z) * u.z, muse_silu(g.w) * u.w);
    if (a.out_sw_f32 != nullptr) {
      *((device float4*)(a.out_sw_f32 + ulong(m) * ulong(a.logical_H) + ulong(c0))) = sw;
    }
  } else {
    device float* sw_row = (a.out_sw_f32 != nullptr) ? (a.out_sw_f32 + ulong(m) * ulong(a.logical_H)) : nullptr;
    if (c0 + 0 < a.logical_H) { sw.x = muse_silu(row[c0 + 0]) * row[a.logical_H + c0 + 0]; if (sw_row) sw_row[c0 + 0] = sw.x; }
    if (c0 + 1 < a.logical_H) { sw.y = muse_silu(row[c0 + 1]) * row[a.logical_H + c0 + 1]; if (sw_row) sw_row[c0 + 1] = sw.y; }
    if (c0 + 2 < a.logical_H) { sw.z = muse_silu(row[c0 + 2]) * row[a.logical_H + c0 + 2]; if (sw_row) sw_row[c0 + 2] = sw.z; }
    if (c0 + 3 < a.logical_H) { sw.w = muse_silu(row[c0 + 3]) * row[a.logical_H + c0 + 3]; if (sw_row) sw_row[c0 + 3] = sw.w; }
  }
  float4 v = float4(
      (c0 + 0 < a.logical_H) ? (sw.x * muse_exl3_sign_at(a.suh_bits, c0 + 0)) : 0.0f,
      (c0 + 1 < a.logical_H) ? (sw.y * muse_exl3_sign_at(a.suh_bits, c0 + 1)) : 0.0f,
      (c0 + 2 < a.logical_H) ? (sw.z * muse_exl3_sign_at(a.suh_bits, c0 + 2)) : 0.0f,
      (c0 + 3 < a.logical_H) ? (sw.w * muse_exl3_sign_at(a.suh_bits, c0 + 3)) : 0.0f);
  muse_exl3_fwht128_simd32(v, lane);
  muse_exl3i8_quant_store_simd32(v, a.x_q8, a.x_d, m, blk, a.H_pad, a.H_pad >> 7, lane);
}

inline void muse_exl3i8_metal_gemv_2row(
    device const uchar* row_ks0,
    device const uchar* row_ks1,
    device const char*  x_q8,
    device const float* x_d,
    int n_ksup, int b_bits, uint sg, uint lane,
    thread float& acc0, thread float& acc1) {
  acc0 = 0.0f; acc1 = 0.0f;
  const uint l16 = lane & 15u;
  const uint lhi = lane >> 4u;
  const uint chunk_k = (l16 << 1u) | lhi;
  const uint prev_ck = (chunk_k + 31u) & 31u;
  const uint prev_hw_lane = ((prev_ck & 1u) << 4u) | (prev_ck >> 1u);
  const ulong ksup_bytes = ulong(16 + 128 * b_bits);
  const int half_col = int(lhi << 3u);

  for (int ks = int(sg); ks < n_ksup; ks += 8) {
    const float xd_ks = x_d[ks];
    device const uchar* ks0 = row_ks0 + ulong(ks) * ksup_bytes;
    const float d0 = *((device const float*)ks0);
    const float d1 = (row_ks1 != nullptr) ? *((device const float*)(row_ks1 + ulong(ks) * ksup_bytes)) : 0.0f;
    if (d0 == 0.0f && d1 == 0.0f) continue;
    int iz0 = 0, iz1 = 0;
    for (int s = 0; s < 8; ++s) {
      device const char* xb = x_q8 + (ks << 7) + (s << 4) + half_col;
      char xq[8];
      for (int i = 0; i < 8; ++i) xq[i] = xb[i];
      if (d0 != 0.0f) {
        char wq[8];
        muse_exl3i8_unpack_tile_i8((device const uint*)(ks0 + 16ul), b_bits, s, lane, lhi, prev_hw_lane, wq);
        for (int i = 0; i < 8; ++i) iz0 += int(wq[i]) * int(xq[i]);
      }
      if (d1 != 0.0f) {
        char wq[8];
        muse_exl3i8_unpack_tile_i8(
            (device const uint*)(row_ks1 + ulong(ks) * ksup_bytes + 16ul), b_bits, s, lane, lhi, prev_hw_lane, wq);
        for (int i = 0; i < 8; ++i) iz1 += int(wq[i]) * int(xq[i]);
      }
    }
    acc0 = fma(d0 * xd_ks, float(iz0), acc0);
    acc1 = fma(d1 * xd_ks, float(iz1), acc1);
  }
}

struct MuseExl3I8GemvM1Args {
  device const uchar* tiles;
  device const char*  x_q8;
  device const float* x_d;
  device float*       y_rot_f32;
  int                 N_pad;
  int                 K_pad;
  int                 b_bits;
};

kernel void k_muse_exl3i8_gemv_m1(
    constant MuseExl3I8GemvM1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tiles_r = a.N_pad >> 4;
  const int tr0 = int(tgid.x) << 1;
  if (tr0 >= tiles_r) return;
  threadgroup float s_part[8][32];
  const int n_ksup = a.K_pad >> 7;
  const ulong row_stride = ulong(n_ksup) * ulong(16 + 128 * a.b_bits);
  device const uchar* row_ks0 = a.tiles + ulong(tr0) * row_stride;
  device const uchar* row_ks1 = (tr0 + 1 < tiles_r) ? (row_ks0 + row_stride) : nullptr;
  float acc0 = 0.0f, acc1 = 0.0f;
  muse_exl3i8_metal_gemv_2row(row_ks0, row_ks1, a.x_q8, a.x_d, n_ksup, a.b_bits, sg, lane, acc0, acc1);
  acc0 += simd_shuffle_xor(acc0, 16u);
  acc1 += simd_shuffle_xor(acc1, 16u);
  if (lane < 16u) { s_part[sg][lane] = acc0; s_part[sg][16u + lane] = acc1; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u && ((tr0 << 4) + int(tid)) < a.N_pad) {
    a.y_rot_f32[(tr0 << 4) + int(tid)] =
        s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] +
        s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid];
  }
}

struct MuseExl3I8WmmaArgs {
  device const uchar* tiles;
  device const char*  x_q8;
  device const float* x_d;
  device float*       y_rot_f32;
  int                 M;
  int                 N_pad;
  int                 K_pad;
  int                 b_bits;
};

// Exact FP16-MMA execution for INT8 [-119..119] x [-127..127] (0 rounding error per 16-elem tile).
inline void muse_exl3i8_metal_wmma_impl(
    device const uchar* tiles, device const char* x_q8, device const float* x_d,
    device float* y_rot_f32, int M, int N_pad, int K_pad, int b_bits,
    int m_base, int local_wg, int tile_m, uint tid, uint lane, uint sg,
    threadgroup half* sX, threadgroup half* sW, threadgroup float* sXd, threadgroup float* sC) {
  const int tiles_r = N_pad >> 4;
  const int tr = (local_wg << 2) + int(sg);
  const int m_rem = min(tile_m, M - m_base);
  const int n_ksup = K_pad >> 7;
  const ulong row_stride = ulong(n_ksup) * ulong(16 + 128 * b_bits);
  const bool has_row = (tr < tiles_r);
  device const uchar* row_ks = has_row ? (tiles + ulong(tr) * row_stride) : nullptr;
  const uint l16 = lane & 15u;
  const uint lhi = lane >> 4u;
  const uint chunk_k = (l16 << 1u) | lhi;
  const uint prev_ck = (chunk_k + 31u) & 31u;
  const uint prev_hw_lane = ((prev_ck & 1u) << 4u) | (prev_ck >> 1u);
  threadgroup half* sW_sg = sW + ulong(sg) * 256ul;
  threadgroup float* sC_sg = sC + ulong(sg) * 256ul;

  for (int m_sub = 0; m_sub < tile_m; m_sub += 16) {
    if (m_sub >= m_rem) break;
    const int sub_rem = min(16, m_rem - m_sub);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int ks = 0; ks < n_ksup; ++ks) {
      if (tid < 16u) {
        sXd[tid] = (int(tid) < sub_rem) ? x_d[ulong(m_base + m_sub + int(tid)) * ulong(n_ksup) + ulong(ks)] : 0.0f;
      }
      const float d_ksup = has_row ? *((device const float*)(row_ks + ulong(ks) * ulong(16 + 128 * b_bits))) : 0.0f;
      simdgroup_float8x8 k00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 k01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 k10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 k11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (int s = 0; s < 8; ++s) {
        for (uint i = tid; i < 256u; i += 128u) {
          const int mr = int(i >> 4u);
          const int kc = int(i & 15u);
          sX[i] = (mr < sub_rem)
              ? half(x_q8[ulong(m_base + m_sub + mr) * ulong(K_pad) + ulong((ks << 7) + (s << 4) + kc)])
              : half(0.0f);
        }
        if (has_row && d_ksup != 0.0f) {
          char wq[8];
          muse_exl3i8_unpack_tile_i8(
              (device const uint*)(row_ks + ulong(ks) * ulong(16 + 128 * b_bits) + 16ul),
              b_bits, s, lane, lhi, prev_hw_lane, wq);
          for (int j = 0; j < 8; ++j) {
            sW_sg[l16 * 16u + lhi * 8u + uint(j)] = half(wq[j]);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has_row && d_ksup != 0.0f) {
          simdgroup_half8x8 fa0, fa1, fb0, fb1;
          for (int kk = 0; kk < 16; kk += 8) {
            simdgroup_load(fa0, sX + kk, 16, ulong2(0, 0), false);
            simdgroup_load(fa1, sX + 8 * 16 + kk, 16, ulong2(0, 0), false);
            simdgroup_load(fb0, sW_sg + kk, 16, ulong2(0, 0), true);
            simdgroup_load(fb1, sW_sg + 8 * 16 + kk, 16, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(k00, fa0, fb0, k00);
            simdgroup_multiply_accumulate(k01, fa0, fb1, k01);
            simdgroup_multiply_accumulate(k10, fa1, fb0, k10);
            simdgroup_multiply_accumulate(k11, fa1, fb1, k11);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (has_row && d_ksup != 0.0f) {
        simdgroup_store(k00, sC_sg, 16, ulong2(0, 0), false);
        simdgroup_store(k01, sC_sg + 8, 16, ulong2(0, 0), false);
        simdgroup_store(k10, sC_sg + 8 * 16, 16, ulong2(0, 0), false);
        simdgroup_store(k11, sC_sg + 8 * 16 + 8, 16, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 8u; ++j) {
          const uint idx = j * 32u + lane;
          const int mr = int(idx >> 4u);
          acc[j] = fma(d_ksup * sXd[mr], sC_sg[idx], acc[j]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (has_row) {
      for (uint j = 0; j < 8u; ++j) {
        const uint idx = j * 32u + lane;
        const int mr = int(idx >> 4u);
        const int nc = int(idx & 15u);
        if (mr < sub_rem && ((tr << 4) + nc) < N_pad) {
          y_rot_f32[ulong(m_base + m_sub + mr) * ulong(N_pad) + ulong((tr << 4) + nc)] = acc[j];
        }
      }
    }
  }
}

kernel void k_muse_exl3i8_wmma16(
    constant MuseExl3I8WmmaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half sX[256];
  threadgroup half sW[4 * 256];
  threadgroup float sXd[16];
  threadgroup float sC[4 * 256];
  const int m_base = int(tgid.y) * 16;
  if (m_base >= a.M) return;
  muse_exl3i8_metal_wmma_impl(
      a.tiles, a.x_q8, a.x_d, a.y_rot_f32, a.M, a.N_pad, a.K_pad, a.b_bits,
      m_base, int(tgid.x), 16, tid, lane, sg, sX, sW, sXd, sC);
}

kernel void k_muse_exl3i8_wmma32_regb(
    constant MuseExl3I8WmmaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half sX[256];
  threadgroup half sW[4 * 256];
  threadgroup float sXd[16];
  threadgroup float sC[4 * 256];
  const int m_base = int(tgid.y) * 32;
  if (m_base >= a.M) return;
  muse_exl3i8_metal_wmma_impl(
      a.tiles, a.x_q8, a.x_d, a.y_rot_f32, a.M, a.N_pad, a.K_pad, a.b_bits,
      m_base, int(tgid.x), 32, tid, lane, sg, sX, sW, sXd, sC);
}

kernel void k_muse_exl3i8_wmma64_regb(
    constant MuseExl3I8WmmaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup half sX[256];
  threadgroup half sW[4 * 256];
  threadgroup float sXd[16];
  threadgroup float sC[4 * 256];
  const int m_base = int(tgid.y) * 64;
  if (m_base >= a.M) return;
  muse_exl3i8_metal_wmma_impl(
      a.tiles, a.x_q8, a.x_d, a.y_rot_f32, a.M, a.N_pad, a.K_pad, a.b_bits,
      m_base, int(tgid.x), 64, tid, lane, sg, sX, sW, sXd, sC);
}

struct MuseExl3I8UnrotYArgs {
  device const float* y_rot_f32;
  device const float* svh_scale_f32;
  device float*       y_dst;
  int                 M;
  int                 logical_N;
  int                 N_pad;
  int                 dst_col_off;
  int                 dst_stride;
  int                 add_res;
};

kernel void k_muse_exl3i8_unrot_y(
    constant MuseExl3I8UnrotYArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int blk = int(tgid.x) * 8 + int(sg);
  const int m = int(tgid.y);
  if (m >= a.M || (blk << 7) >= a.N_pad) return;
  const int n0 = (blk << 7) + int(lane << 2u);
  float4 v = *((device const float4*)(a.y_rot_f32 + ulong(m) * ulong(a.N_pad) + ulong(n0)));
  muse_exl3_fwht128_simd32(v, lane);
  const float4 sc = *((device const float4*)(a.svh_scale_f32 + ulong(n0)));
  v *= sc;
  device float* dst_row = a.y_dst + ulong(m) * ulong(a.dst_stride) + ulong(a.dst_col_off);
  if (n0 + 0 < a.logical_N) dst_row[n0 + 0] = (a.add_res != 0) ? (dst_row[n0 + 0] + v.x) : v.x;
  if (n0 + 1 < a.logical_N) dst_row[n0 + 1] = (a.add_res != 0) ? (dst_row[n0 + 1] + v.y) : v.y;
  if (n0 + 2 < a.logical_N) dst_row[n0 + 2] = (a.add_res != 0) ? (dst_row[n0 + 2] + v.z) : v.z;
  if (n0 + 3 < a.logical_N) dst_row[n0 + 3] = (a.add_res != 0) ? (dst_row[n0 + 3] + v.w) : v.w;
}

struct MuseCopyColsF32Args {
  device const float* src;
  device float*       dst;
  int                 M;
  int                 cols;
  int                 dst_col_off;
  int                 dst_stride;
};

kernel void k_muse_copy_cols_f32(
    constant MuseCopyColsF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int c = int(tgid.x) * 256 + int(tid);
  const int m = int(tgid.y);
  if (m >= a.M || c >= a.cols) return;
  a.dst[ulong(m) * ulong(a.dst_stride) + ulong(a.dst_col_off + c)] =
      a.src[ulong(m) * ulong(a.cols) + ulong(c)];
}

// ===========================================================================
// Zero-Recut EXL3T16 -> cb12_i8 Metal Kernels (`L=12`, `8 KiB` `s_cb12_i8`)
// ===========================================================================

inline void muse_exl3_cb12i8_unpack_tile_i8(
    device const uint* planes,
    threadgroup const ushort* s_cb12_i8,
    int b_bits, int s, uint lane, uint prev_hw_lane,
    thread char (&wq)[8]) {
  const uint chunk_bits = uint(4 * b_bits);
  const uint chunk_mask = (chunk_bits >= 32u) ? 0xFFFFFFFFu : ((1u << (chunk_bits & 31u)) - 1u);
  const uint bit0 = uint(s) * chunk_bits;
  const uint wi = bit0 >> 5u;
  const uint sh = bit0 & 31u;
  uint curr_msb = 0u;
  if (sh == 0u) {
    curr_msb = planes[wi * 32u + lane] & chunk_mask;
  } else if (sh + chunk_bits <= 32u) {
    curr_msb = (planes[wi * 32u + lane] >> sh) & chunk_mask;
  } else {
    const uint lo = planes[wi * 32u + lane];
    const uint hi = planes[(wi + 1u) * 32u + lane];
    curr_msb = uint(((ulong(hi) << 32ul) | ulong(lo)) >> ulong(sh)) & chunk_mask;
  }
  const uint prev_msb = simd_shuffle(curr_msb, prev_hw_lane);
  const uint s_mask = (12u > uint(b_bits)) ? ((1u << (12u - uint(b_bits))) - 1u) : 0u;
  const uint ps = prev_msb & s_mask;
  const uint t0 = ((ps << uint(b_bits)) | (curr_msb >> uint(3 * b_bits))) & 0xFFFu;
  const uint t1 = (2 * b_bits >= 12) ? ((curr_msb >> uint(2 * b_bits)) & 0xFFFu)
                                     : (((ps << uint(2 * b_bits)) | (curr_msb >> uint(2 * b_bits))) & 0xFFFu);
  const uint t2 = (3 * b_bits >= 12) ? ((curr_msb >> uint(b_bits)) & 0xFFFu)
                                     : (((ps << uint(3 * b_bits)) | (curr_msb >> uint(b_bits))) & 0xFFFu);
  const uint t3 = curr_msb & 0xFFFu;
  const ushort p0 = s_cb12_i8[t0];
  const ushort p1 = s_cb12_i8[t1];
  const ushort p2 = s_cb12_i8[t2];
  const ushort p3 = s_cb12_i8[t3];
  wq[0] = char(p0 & 0xFFu); wq[1] = char((p0 >> 8u) & 0xFFu);
  wq[2] = char(p1 & 0xFFu); wq[3] = char((p1 >> 8u) & 0xFFu);
  wq[4] = char(p2 & 0xFFu); wq[5] = char((p2 >> 8u) & 0xFFu);
  wq[6] = char(p3 & 0xFFu); wq[7] = char((p3 >> 8u) & 0xFFu);
}

struct MuseExl3Cb12I8GemvM1Args {
  device const uchar*  tiles;
  device const float2* cb_f32x2;
  device const char*   x_q8;
  device const float*  x_d;
  device float*        y_rot_f32;
  int                  N_pad;
  int                  K_pad;
  int                  b_bits;
};

kernel void k_muse_exl3_gemv_m1_cb12i8(
    constant MuseExl3Cb12I8GemvM1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tiles_r = a.N_pad >> 4;
  const int tr0 = int(tgid.x) << 1;
  if (tr0 >= tiles_r) return;

  threadgroup ushort s_cb12_i8[4096];
  threadgroup float s_part[8][32];
  device const uint4* src4 = (device const uint4*)(a.cb_f32x2 + 69184ul);
  threadgroup uint4* dst4 = (threadgroup uint4*)s_cb12_i8;
  for (uint i = tid; i < 512u; i += 256u) dst4[i] = src4[i];
  const float cb_scale = a.cb_f32x2[70208ul].x;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint l16 = lane & 15u;
  const uint lhi = lane >> 4u;
  const uint chunk_k = (l16 << 1u) | lhi;
  const uint prev_ck = (chunk_k + 31u) & 31u;
  const uint prev_hw_lane = ((prev_ck & 1u) << 4u) | (prev_ck >> 1u);
  const int half_col = int(lhi << 3u);
  const int n_ksup = a.K_pad >> 7;
  const ulong ksup_bytes = ulong(16 + 128 * a.b_bits);
  const ulong row_stride = ulong(n_ksup) * ksup_bytes;
  device const uchar* row_ks0 = a.tiles + ulong(tr0) * row_stride;
  device const uchar* row_ks1 = (tr0 + 1 < tiles_r) ? (row_ks0 + row_stride) : nullptr;

  float acc0 = 0.0f, acc1 = 0.0f;
  for (int ks = int(sg); ks < n_ksup; ks += 8) {
    const float xd_ks = a.x_d[ks] * cb_scale;
    if (xd_ks == 0.0f) continue;
    device const uchar* ks0 = row_ks0 + ulong(ks) * ksup_bytes;
    device const ushort* sc0 = (device const ushort*)ks0;
    device const ushort* sc1 = (row_ks1 != nullptr)
        ? (device const ushort*)(row_ks1 + ulong(ks) * ksup_bytes) : nullptr;
    float ks_acc0 = 0.0f, ks_acc1 = 0.0f;
    for (int s = 0; s < 8; ++s) {
      device const char* xb = a.x_q8 + (ks << 7) + (s << 4) + half_col;
      char xq[8];
      for (int i = 0; i < 8; ++i) xq[i] = xb[i];
      if ((sc0[s] & 0x7FFFu) != 0u) {
        char wq[8];
        muse_exl3_cb12i8_unpack_tile_i8((device const uint*)(ks0 + 16ul), s_cb12_i8, a.b_bits, s, lane, prev_hw_lane, wq);
        int iz = 0;
        for (int i = 0; i < 8; ++i) iz += int(wq[i]) * int(xq[i]);
        ks_acc0 = fma(f16_to_f32(sc0[s]), float(iz), ks_acc0);
      }
      if (sc1 != nullptr && (sc1[s] & 0x7FFFu) != 0u) {
        char wq[8];
        muse_exl3_cb12i8_unpack_tile_i8(
            (device const uint*)(row_ks1 + ulong(ks) * ksup_bytes + 16ul), s_cb12_i8, a.b_bits, s, lane, prev_hw_lane, wq);
        int iz = 0;
        for (int i = 0; i < 8; ++i) iz += int(wq[i]) * int(xq[i]);
        ks_acc1 = fma(f16_to_f32(sc1[s]), float(iz), ks_acc1);
      }
    }
    acc0 = fma(xd_ks, ks_acc0, acc0);
    acc1 = fma(xd_ks, ks_acc1, acc1);
  }
  acc0 += simd_shuffle_xor(acc0, 16u);
  acc1 += simd_shuffle_xor(acc1, 16u);
  if (lane < 16u) { s_part[sg][lane] = acc0; s_part[sg][16u + lane] = acc1; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u && ((tr0 << 4) + int(tid)) < a.N_pad) {
    a.y_rot_f32[(tr0 << 4) + int(tid)] =
        s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] +
        s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid];
  }
}

struct MuseExl3Cb12I8WmmaArgs {
  device const uchar*  tiles;
  device const float2* cb_f32x2;
  device const char*   x_q8;
  device const float*  x_d;
  device float*        y_rot_f32;
  int                  M;
  int                  N_pad;
  int                  K_pad;
  int                  b_bits;
};

inline void muse_exl3_cb12i8_metal_wmma_impl(
    device const uchar* tiles, device const float2* cb_f32x2,
    device const char* x_q8, device const float* x_d,
    device float* y_rot_f32, int M, int N_pad, int K_pad, int b_bits,
    int m_base, int local_wg, int tile_m, uint tid, uint lane, uint sg,
    threadgroup ushort* s_cb12_i8, threadgroup half* sX, threadgroup half* sW,
    threadgroup float* sXd, threadgroup float* sC) {
  device const uint4* src4 = (device const uint4*)(cb_f32x2 + 69184ul);
  threadgroup uint4* dst4 = (threadgroup uint4*)s_cb12_i8;
  for (uint i = tid; i < 512u; i += 128u) dst4[i] = src4[i];
  const float cb_scale = cb_f32x2[70208ul].x;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int tiles_r = N_pad >> 4;
  const int tr = (local_wg << 2) + int(sg);
  const int m_rem = min(tile_m, M - m_base);
  const int n_ksup = K_pad >> 7;
  const ulong ksup_bytes = ulong(16 + 128 * b_bits);
  const ulong row_stride = ulong(n_ksup) * ksup_bytes;
  const bool has_row = (tr < tiles_r);
  device const uchar* row_ks = has_row ? (tiles + ulong(tr) * row_stride) : nullptr;
  const uint l16 = lane & 15u;
  const uint lhi = lane >> 4u;
  const uint chunk_k = (l16 << 1u) | lhi;
  const uint prev_ck = (chunk_k + 31u) & 31u;
  const uint prev_hw_lane = ((prev_ck & 1u) << 4u) | (prev_ck >> 1u);
  threadgroup half* sW_sg = sW + ulong(sg) * 256ul;
  threadgroup float* sC_sg = sC + ulong(sg) * 256ul;

  for (int m_sub = 0; m_sub < tile_m; m_sub += 16) {
    if (m_sub >= m_rem) break;
    const int sub_rem = min(16, m_rem - m_sub);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int ks = 0; ks < n_ksup; ++ks) {
      if (tid < 16u) {
        sXd[tid] = (int(tid) < sub_rem)
            ? (x_d[ulong(m_base + m_sub + int(tid)) * ulong(n_ksup) + ulong(ks)] * cb_scale)
            : 0.0f;
      }
      device const uchar* ks_ptr = has_row ? (row_ks + ulong(ks) * ksup_bytes) : nullptr;
      device const ushort* sc_arr = has_row ? (device const ushort*)ks_ptr : nullptr;
      float kacc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int s = 0; s < 8; ++s) {
        for (uint i = tid; i < 256u; i += 128u) {
          const int mr = int(i >> 4u);
          const int kc = int(i & 15u);
          sX[i] = (mr < sub_rem)
              ? half(x_q8[ulong(m_base + m_sub + mr) * ulong(K_pad) + ulong((ks << 7) + (s << 4) + kc)])
              : half(0.0f);
        }
        const ushort sc_h = has_row ? sc_arr[s] : 0u;
        const bool tile_ok = has_row && ((sc_h & 0x7FFFu) != 0u);
        if (tile_ok) {
          char wq[8];
          muse_exl3_cb12i8_unpack_tile_i8(
              (device const uint*)(ks_ptr + 16ul), s_cb12_i8, b_bits, s, lane, prev_hw_lane, wq);
          for (int j = 0; j < 8; ++j) {
            sW_sg[l16 * 16u + lhi * 8u + uint(j)] = half(wq[j]);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tile_ok) {
          simdgroup_float8x8 k00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 k01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 k10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_float8x8 k11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_half8x8 fa0, fa1, fb0, fb1;
          for (int kk = 0; kk < 16; kk += 8) {
            simdgroup_load(fa0, sX + kk, 16, ulong2(0, 0), false);
            simdgroup_load(fa1, sX + 8 * 16 + kk, 16, ulong2(0, 0), false);
            simdgroup_load(fb0, sW_sg + kk, 16, ulong2(0, 0), true);
            simdgroup_load(fb1, sW_sg + 8 * 16 + kk, 16, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(k00, fa0, fb0, k00);
            simdgroup_multiply_accumulate(k01, fa0, fb1, k01);
            simdgroup_multiply_accumulate(k10, fa1, fb0, k10);
            simdgroup_multiply_accumulate(k11, fa1, fb1, k11);
          }
          simdgroup_store(k00, sC_sg, 16, ulong2(0, 0), false);
          simdgroup_store(k01, sC_sg + 8, 16, ulong2(0, 0), false);
          simdgroup_store(k10, sC_sg + 8 * 16, 16, ulong2(0, 0), false);
          simdgroup_store(k11, sC_sg + 8 * 16 + 8, 16, ulong2(0, 0), false);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          const float sc_s = f16_to_f32(sc_h);
          for (uint j = 0; j < 8u; ++j) {
            kacc[j] = fma(sc_s, sC_sg[j * 32u + lane], kacc[j]);
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (has_row) {
        for (uint j = 0; j < 8u; ++j) {
          const int mr = int((j * 32u + lane) >> 4u);
          acc[j] = fma(sXd[mr], kacc[j], acc[j]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (has_row) {
      for (uint j = 0; j < 8u; ++j) {
        const uint idx = j * 32u + lane;
        const int mr = int(idx >> 4u);
        const int nc = int(idx & 15u);
        if (mr < sub_rem && ((tr << 4) + nc) < N_pad) {
          y_rot_f32[ulong(m_base + m_sub + mr) * ulong(N_pad) + ulong((tr << 4) + nc)] = acc[j];
        }
      }
    }
  }
}

kernel void k_muse_exl3_wmma16_cb12i8(
    constant MuseExl3Cb12I8WmmaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup ushort s_cb12_i8[4096];
  threadgroup half sX[256];
  threadgroup half sW[4 * 256];
  threadgroup float sXd[16];
  threadgroup float sC[4 * 256];
  const int m_base = int(tgid.y) * 16;
  if (m_base >= a.M) return;
  muse_exl3_cb12i8_metal_wmma_impl(
      a.tiles, a.cb_f32x2, a.x_q8, a.x_d, a.y_rot_f32, a.M, a.N_pad, a.K_pad, a.b_bits,
      m_base, int(tgid.x), 16, tid, lane, sg, s_cb12_i8, sX, sW, sXd, sC);
}

kernel void k_muse_exl3_wmma32_regb_cb12i8(
    constant MuseExl3Cb12I8WmmaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup ushort s_cb12_i8[4096];
  threadgroup half sX[256];
  threadgroup half sW[4 * 256];
  threadgroup float sXd[16];
  threadgroup float sC[4 * 256];
  const int m_base = int(tgid.y) * 32;
  if (m_base >= a.M) return;
  muse_exl3_cb12i8_metal_wmma_impl(
      a.tiles, a.cb_f32x2, a.x_q8, a.x_d, a.y_rot_f32, a.M, a.N_pad, a.K_pad, a.b_bits,
      m_base, int(tgid.x), 32, tid, lane, sg, s_cb12_i8, sX, sW, sXd, sC);
}

kernel void k_muse_exl3_wmma64_regb_cb12i8(
    constant MuseExl3Cb12I8WmmaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup ushort s_cb12_i8[4096];
  threadgroup half sX[256];
  threadgroup half sW[4 * 256];
  threadgroup float sXd[16];
  threadgroup float sC[4 * 256];
  const int m_base = int(tgid.y) * 64;
  if (m_base >= a.M) return;
  muse_exl3_cb12i8_metal_wmma_impl(
      a.tiles, a.cb_f32x2, a.x_q8, a.x_d, a.y_rot_f32, a.M, a.N_pad, a.K_pad, a.b_bits,
      m_base, int(tgid.x), 64, tid, lane, sg, s_cb12_i8, sX, sW, sXd, sC);
}

struct MuseExl3UnrotYArgs {
  device const float* y_rot_f32;
  device const uchar* svh_bits;
  device float*       y_dst;
  int                 M;
  int                 logical_N;
  int                 N_pad;
  int                 dst_col_off;
  int                 dst_stride;
  int                 add_res;
  int                 k_splits;
};

kernel void k_muse_exl3_unrot_y(
    constant MuseExl3UnrotYArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int blk = int(tgid.x) * 8 + int(sg);
  const int m = int(tgid.y);
  if (m >= a.M || (blk << 7) >= a.N_pad) return;
  const int n0 = (blk << 7) + int(lane << 2u);
  const ulong slice_stride = ulong(a.M) * ulong(a.N_pad);
  device const float* base_ptr = a.y_rot_f32 + ulong(m) * ulong(a.N_pad) + ulong(n0);
  float4 v = *((device const float4*)base_ptr);
  for (int s = 1; s < a.k_splits; ++s) {
    v += *((device const float4*)(base_ptr + ulong(s) * slice_stride));
  }
  muse_exl3_fwht128_simd32(v, lane);
  v.x *= muse_exl3_sign_at(a.svh_bits, n0 + 0);
  v.y *= muse_exl3_sign_at(a.svh_bits, n0 + 1);
  v.z *= muse_exl3_sign_at(a.svh_bits, n0 + 2);
  v.w *= muse_exl3_sign_at(a.svh_bits, n0 + 3);
  device float* dst_row = a.y_dst + ulong(m) * ulong(a.dst_stride) + ulong(a.dst_col_off);
  if (n0 + 0 < a.logical_N) dst_row[n0 + 0] = (a.add_res != 0) ? (dst_row[n0 + 0] + v.x) : v.x;
  if (n0 + 1 < a.logical_N) dst_row[n0 + 1] = (a.add_res != 0) ? (dst_row[n0 + 1] + v.y) : v.y;
  if (n0 + 2 < a.logical_N) dst_row[n0 + 2] = (a.add_res != 0) ? (dst_row[n0 + 2] + v.z) : v.z;
  if (n0 + 3 < a.logical_N) dst_row[n0 + 3] = (a.add_res != 0) ? (dst_row[n0 + 3] + v.w) : v.w;
}


// ===========================================================================
// Native FITQ2 (t2 / t2p5 / t3 / t3p5) High-Throughput Direct-L1 Metal Kernels
// ===========================================================================
// Shared inline helpers defined once at the top and composed across:
//   - k_muse_fitq2_prep_x / k_muse_fitq2_swiglu_prep_x (vectorized float4)
//   - k_muse_fitq2[_t3|_t3p5]_gemv_m1, k_muse_fitq2_gemv_m1_pair, and
//     k_muse_fitq2_t3_mlp_gu_swiglu_m1 (direct-L1, 0 B weight TG SRAM,
//     0 barriers in K-loop, half4 FMA dot4)
//   - k_muse_fitq2[_t3|_t3p5]_wmma16[_pair] (4-SG 16x64, hoisted 4 acc/SG,
//     direct-L1 weight decode, 8.69 KiB TG SRAM, Split-K via tgid.z)
//   - k_muse_fitq2[_t3|_t3p5]_wmma32_regb[_pair] (8-SG 2m x 4n 32x64,
//     hoisted 4 acc/SG zero-spill, shared sW/sX, 6.875 KiB TG SRAM)
//   - k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m16 (8-SG 16x128, hoisted 8 acc/SG,
//     direct-L1 decode, 13.19 KiB TG SRAM, 2 barriers/K_SUPER)
//   - k_muse_fitq2_reduce_splitk

inline uint muse_fitq2_expected_tw(int code_id) {
  return (code_id == 0) ? 16u : (code_id == 1) ? 20u : (code_id == 2) ? 24u : (code_id == 3) ? 28u : 12u;
}

inline uint muse_fitq2_align_u32(uint hi, uint lo, uint bo) {
  return (bo == 0u) ? hi : ((hi << bo) | (lo >> (32u - bo)));
}

inline uint muse_fitq2_extract_3w(uint w0, uint w1, uint w2, uint off) {
  const uint hi = (off >= 32u) ? ((off >= 64u) ? w2 : w1) : w0;
  const uint lo = (off >= 32u) ? w2 : w1;
  const uint bo = off & 31u;
  return muse_fitq2_align_u32(hi, lo, bo);
}

// Shift-add SyAv SWAR decode: ((r1 & 0x87878787) * 0x11 + r1) ^ 0x80808080.
inline uint muse_fitq2_syav_i8x4(uint st, uint kt) {
  const uint r1 = st * kt;
  const uint t = r1 & 0x87878787u;
  const uint u = ((t << 4u) + t) + r1;
  return u ^ 0x80808080u;
}

inline uint muse_fitq2_t3p5_i8x4(uint x_c, uint wf, uint k0, uint fsh) {
  const uint A = x_c * k0;
  const uint c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
  const uint f = (wf >> fsh) & 0x03030303u;
  const uint u = c + (f << 2u);
  return (u + 0x6B6B6B6Bu) ^ 0x80808080u;
}

inline uint muse_fitq2_t1p5_i8x4(uint x_c, uint k0) {
  const uint A = x_c * k0;
  const uint c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
  return (c + 0x71717171u) ^ 0x80808080u;
}

// 2x-throughput half4 FMA dot4 (scaled by 1/16 so max |sum| <= 16,256 < 65,504).
inline half4 muse_fitq2_dot4_h4(uint xpk, uint wpk, half4 acc) {
  const half4 xh = half4(as_type<char4>(xpk)) * half(0.0625h);
  const half4 wh = half4(as_type<char4>(wpk));
  return fma(xh, wh, acc);
}

struct MuseFitq2HalfParams {
  uint w0_0;
  uint w1_0;
  uint bo_0;
  uint w1_1;
  uint bo_1;
  uint kt0;
  uint kt1;
  uint fsh0;
  uint fsh1;
  bool sel_a;
};

template <int CODE_ID>
inline MuseFitq2HalfParams muse_fitq2_precomp_half_params(uint l16, uint lhi) {
  MuseFitq2HalfParams hp;
  const uint p0 = lhi << 1u;
  const uint p1 = p0 + 1u;
  const uint t0 = (l16 << 2u) | p0;
  const uint t1 = t0 + 1u;
  constexpr uint kS = (CODE_ID == 0) ? 8u : ((CODE_ID == 1) ? 10u : ((CODE_ID == 2) ? 12u : 6u));
  constexpr uint kW = (CODE_ID == 0) ? 16u : ((CODE_ID == 1) ? 20u : ((CODE_ID == 2) ? 24u : 12u));
  constexpr uint kWin = (CODE_ID == 3 || CODE_ID == 4) ? 24u : 32u;
  constexpr uint kTotalBits = 64u * kS;
  const uint eb0 = (t0 + 1u) * kS;
  const uint sb0 = (eb0 >= kWin) ? (eb0 - kWin) : (eb0 + (kTotalBits - kWin));
  hp.w0_0 = sb0 >> 5u;
  hp.bo_0 = sb0 & 31u;
  hp.w1_0 = (hp.bo_0 == 0u) ? hp.w0_0 : ((hp.w0_0 + 1u == kW) ? 0u : (hp.w0_0 + 1u));
  const uint eb1 = (t1 + 1u) * kS;
  const uint sb1 = (eb1 >= kWin) ? (eb1 - kWin) : (eb1 + (kTotalBits - kWin));
  const uint w0_1 = sb1 >> 5u;
  hp.bo_1 = sb1 & 31u;
  hp.w1_1 = (hp.bo_1 == 0u) ? w0_1 : ((w0_1 + 1u == kW) ? 0u : (w0_1 + 1u));
  hp.sel_a = (w0_1 == hp.w0_0);
  hp.kt0 = (CODE_ID == 3 || CODE_ID == 4)
      ? ((p0 == 0u) ? 0xA4B0A0D3u : 0x67BC822Du)
      : ((p0 == 0u) ? 0x229C08B7u : 0x1CBE79B1u);
  hp.kt1 = (CODE_ID == 3 || CODE_ID == 4)
      ? ((p0 == 0u) ? 0x56A38BFBu : 0xED744423u)
      : ((p0 == 0u) ? 0x1721C301u : 0xEF93FDEDu);
  hp.fsh0 = p0 << 1u;
  hp.fsh1 = p1 << 1u;
  return hp;
}

template <int CODE_ID>
inline void muse_fitq2_decode_half8_dev_u32(
    device const uint* tw, uint l16, MuseFitq2HalfParams hp,
    thread uint& w0, thread uint& w1) {
  const uint a = tw[hp.w0_0];
  const uint b = tw[hp.w1_0];
  const uint c = tw[hp.w1_1];
  const uint st0 = muse_fitq2_align_u32(a, b, hp.bo_0);
  const uint st1 = muse_fitq2_align_u32(hp.sel_a ? a : b, c, hp.bo_1);
  if (CODE_ID == 3) {
    const uint fw = tw[12u + l16];
    w0 = muse_fitq2_t3p5_i8x4(st0 >> 8u, fw, hp.kt0, hp.fsh0);
    w1 = muse_fitq2_t3p5_i8x4(st1 >> 8u, fw, hp.kt1, hp.fsh1);
  } else if (CODE_ID == 4) {
    w0 = muse_fitq2_t1p5_i8x4(st0 >> 8u, hp.kt0);
    w1 = muse_fitq2_t1p5_i8x4(st1 >> 8u, hp.kt1);
  } else {
    w0 = muse_fitq2_syav_i8x4(st0, hp.kt0);
    w1 = muse_fitq2_syav_i8x4(st1, hp.kt1);
  }
}

template <int CODE_ID>
inline void muse_fitq2_row_window_params(
    uint r, thread uint& i0, thread uint& i1, thread uint& i2, thread uint& bo0) {
  if (CODE_ID == 3 || CODE_ID == 4) {
    const uint sb0 = (24u * r + 366u) % 384u;
    i0 = sb0 >> 5u;
    i1 = (i0 + 1u == 12u) ? 0u : (i0 + 1u);
    i2 = (i1 + 1u == 12u) ? 0u : (i1 + 1u);
    bo0 = sb0 & 31u;
  } else {
    constexpr uint kS = (CODE_ID == 0) ? 8u : ((CODE_ID == 1) ? 10u : 12u);
    constexpr uint kW = (CODE_ID == 0) ? 16u : ((CODE_ID == 1) ? 20u : 24u);
    constexpr uint kTotalBits = 64u * kS;
    const uint sb0 = (4u * r * kS + kS + kTotalBits - 32u) % kTotalBits;
    i0 = sb0 >> 5u;
    i1 = (i0 + 1u == kW) ? 0u : (i0 + 1u);
    i2 = (i1 + 1u == kW) ? 0u : (i1 + 1u);
    bo0 = sb0 & 31u;
  }
}

// Direct-L1 full-row (16 weights) decoder into 4 packed uint (int8x4) words.
template <int CODE_ID>
inline void muse_fitq2_decode_row16_dev_u32(
    device const uint* tw,
    uint r, uint i0, uint i1, uint i2, uint bo0,
    thread uint& b0, thread uint& b1, thread uint& b2, thread uint& b3) {
  const uint w0 = tw[i0];
  const uint w1 = tw[i1];
  if (CODE_ID == 0) {
    b0 = muse_fitq2_syav_i8x4((w0 << 8u) | (w1 >> 24u), 0x229C08B7u);
    b1 = muse_fitq2_syav_i8x4((w0 << 16u) | (w1 >> 16u), 0x1721C301u);
    b2 = muse_fitq2_syav_i8x4((w0 << 24u) | (w1 >> 8u), 0x1CBE79B1u);
    b3 = muse_fitq2_syav_i8x4(w1, 0xEF93FDEDu);
  } else if (CODE_ID == 1) {
    const uint w2 = tw[i2];
    b0 = muse_fitq2_syav_i8x4(muse_fitq2_extract_3w(w0, w1, w2, bo0), 0x229C08B7u);
    b1 = muse_fitq2_syav_i8x4(muse_fitq2_extract_3w(w0, w1, w2, bo0 + 10u), 0x1721C301u);
    b2 = muse_fitq2_syav_i8x4(muse_fitq2_extract_3w(w0, w1, w2, bo0 + 20u), 0x1CBE79B1u);
    b3 = muse_fitq2_syav_i8x4(muse_fitq2_extract_3w(w0, w1, w2, bo0 + 30u), 0xEF93FDEDu);
  } else if (CODE_ID == 2) {
    const uint w2 = tw[i2];
    const bool odd = (r & 1u) != 0u;
    const uint st0 = odd ? ((w0 << 28u) | (w1 >> 4u))  : ((w0 << 12u) | (w1 >> 20u));
    const uint st1 = odd ? ((w1 << 8u)  | (w2 >> 24u)) : ((w0 << 24u) | (w1 >> 8u));
    const uint st2 = odd ? ((w1 << 20u) | (w2 >> 12u)) : ((w1 << 4u)  | (w2 >> 28u));
    const uint st3 = odd ? w2                          : ((w1 << 16u) | (w2 >> 16u));
    b0 = muse_fitq2_syav_i8x4(st0, 0x229C08B7u);
    b1 = muse_fitq2_syav_i8x4(st1, 0x1721C301u);
    b2 = muse_fitq2_syav_i8x4(st2, 0x1CBE79B1u);
    b3 = muse_fitq2_syav_i8x4(st3, 0xEF93FDEDu);
  } else if (CODE_ID == 3) {
    const uint w2 = tw[i2];
    const uint wf = tw[12u + r];
    b0 = muse_fitq2_t3p5_i8x4(muse_fitq2_extract_3w(w0, w1, w2, bo0) >> 8u, wf, 0xA4B0A0D3u, 0u);
    b1 = muse_fitq2_t3p5_i8x4(muse_fitq2_extract_3w(w0, w1, w2, bo0 + 6u) >> 8u, wf, 0x56A38BFBu, 2u);
    b2 = muse_fitq2_t3p5_i8x4(muse_fitq2_extract_3w(w0, w1, w2, bo0 + 12u) >> 8u, wf, 0x67BC822Du, 4u);
    b3 = muse_fitq2_t3p5_i8x4(muse_fitq2_extract_3w(w0, w1, w2, bo0 + 18u) >> 8u, wf, 0xED744423u, 6u);
  } else {
    const uint w2 = tw[i2];
    b0 = muse_fitq2_t1p5_i8x4(muse_fitq2_extract_3w(w0, w1, w2, bo0) >> 8u, 0xA4B0A0D3u);
    b1 = muse_fitq2_t1p5_i8x4(muse_fitq2_extract_3w(w0, w1, w2, bo0 + 6u) >> 8u, 0x56A38BFBu);
    b2 = muse_fitq2_t1p5_i8x4(muse_fitq2_extract_3w(w0, w1, w2, bo0 + 12u) >> 8u, 0x67BC822Du);
    b3 = muse_fitq2_t1p5_i8x4(muse_fitq2_extract_3w(w0, w1, w2, bo0 + 18u) >> 8u, 0xED744423u);
  }
}

// Direct-L1 full-row (16 weights) decoder into 4 contiguous half4s at dst[0..3].
template <int CODE_ID>
inline void muse_fitq2_decode_row16_dev_h4(
    device const uint* tw,
    uint r, uint i0, uint i1, uint i2, uint bo0,
    threadgroup half4* dst) {
  uint b0, b1, b2, b3;
  muse_fitq2_decode_row16_dev_u32<CODE_ID>(tw, r, i0, i1, i2, bo0, b0, b1, b2, b3);
  dst[0] = half4(as_type<char4>(b0));
  dst[1] = half4(as_type<char4>(b1));
  dst[2] = half4(as_type<char4>(b2));
  dst[3] = half4(as_type<char4>(b3));
}

inline void muse_fitq2_quant_store_simd32(
    float4 v, device char* x_q8, device float2* x_ds,
    int m, int blk, int K_pad, int n_ksup, uint lane) {
  float amax = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
  amax = simd_max(amax);
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const int q0 = clamp(int(rint(v.x * inv_d)), -127, 127);
  const int q1 = clamp(int(rint(v.y * inv_d)), -127, 127);
  const int q2 = clamp(int(rint(v.z * inv_d)), -127, 127);
  const int q3 = clamp(int(rint(v.w * inv_d)), -127, 127);
  const int qsum = simd_sum((q0 + q1) + (q2 + q3));
  if (lane == 0u) {
    x_ds[ulong(m) * ulong(n_ksup) + ulong(blk)] = float2(d, d * float(qsum));
  }
  const uint pk =
      (uint(q0) & 0xFFu) | ((uint(q1) & 0xFFu) << 8u) |
      ((uint(q2) & 0xFFu) << 16u) | ((uint(q3) & 0xFFu) << 24u);
  *((device uint*)(x_q8 + ulong(m) * ulong(K_pad) + ulong((blk << 7) + int(lane << 2u)))) = pk;
}

// ---------------------------------------------------------------------------
// 1. Input Quantization & SwiGLU Prep Kernels (vectorized float4 loads)
// ---------------------------------------------------------------------------
struct MuseFitq2PrepXArgs {
  device const float* x_f32;
  device const uchar* suh_bits;
  device char*        x_q8;
  device float2*      x_ds;
  int                 M;
  int                 logical_K;
  int                 K_pad;
};

kernel void k_muse_fitq2_prep_x(
    constant MuseFitq2PrepXArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int blk = int(tgid.x) * 8 + int(sg);
  const int m = int(tgid.y);
  if (m >= a.M || (blk << 7) >= a.K_pad) return;
  const int c0 = (blk << 7) + int(lane << 2u);
  device const float* xm = a.x_f32 + ulong(m) * ulong(a.logical_K);
  float4 v;
  if (c0 + 4 <= a.logical_K) {
    v = *((device const float4*)(xm + c0));
  } else {
    v.x = (c0 + 0 < a.logical_K) ? xm[c0 + 0] : 0.0f;
    v.y = (c0 + 1 < a.logical_K) ? xm[c0 + 1] : 0.0f;
    v.z = (c0 + 2 < a.logical_K) ? xm[c0 + 2] : 0.0f;
    v.w = (c0 + 3 < a.logical_K) ? xm[c0 + 3] : 0.0f;
  }
  if (a.suh_bits != nullptr) {
    v.x *= muse_exl3_sign_at(a.suh_bits, c0 + 0);
    v.y *= muse_exl3_sign_at(a.suh_bits, c0 + 1);
    v.z *= muse_exl3_sign_at(a.suh_bits, c0 + 2);
    v.w *= muse_exl3_sign_at(a.suh_bits, c0 + 3);
    muse_exl3_fwht128_simd32(v, lane);
  }
  muse_fitq2_quant_store_simd32(v, a.x_q8, a.x_ds, m, blk, a.K_pad, a.K_pad >> 7, lane);
}

struct MuseFitq2SwigluPrepXArgs {
  device const float* gu_f32;
  device const uchar* suh_bits;
  device float*       sw_f32;
  device char*        x_q8;
  device float2*      x_ds;
  int                 M;
  int                 H;
  int                 H_pad;
};

kernel void k_muse_fitq2_swiglu_prep_x(
    constant MuseFitq2SwigluPrepXArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int blk = int(tgid.x) * 8 + int(sg);
  const int m = int(tgid.y);
  if (m >= a.M || (blk << 7) >= a.H_pad) return;
  const int c0 = (blk << 7) + int(lane << 2u);
  device const float* gate = a.gu_f32 + ulong(m) * ulong(2 * a.H);
  device const float* up = gate + a.H;
  device float* sw_row = (a.sw_f32 != nullptr) ? (a.sw_f32 + ulong(m) * ulong(a.H)) : nullptr;
  float4 v;
  if (c0 + 4 <= a.H) {
    const float4 gt = *((device const float4*)(gate + c0));
    const float4 upv = *((device const float4*)(up + c0));
    v = float4(muse_silu(gt.x) * upv.x, muse_silu(gt.y) * upv.y,
               muse_silu(gt.z) * upv.z, muse_silu(gt.w) * upv.w);
    if (sw_row != nullptr) *((device float4*)(sw_row + c0)) = v;
  } else {
    float vals[4];
    for (int i = 0; i < 4; ++i) {
      const int c = c0 + i;
      if (c < a.H) {
        const float val = muse_silu(gate[c]) * up[c];
        if (sw_row != nullptr) sw_row[c] = val;
        vals[i] = val;
      } else {
        vals[i] = 0.0f;
      }
    }
    v = float4(vals[0], vals[1], vals[2], vals[3]);
  }
  if (a.suh_bits != nullptr) {
    v.x *= muse_exl3_sign_at(a.suh_bits, c0 + 0);
    v.y *= muse_exl3_sign_at(a.suh_bits, c0 + 1);
    v.z *= muse_exl3_sign_at(a.suh_bits, c0 + 2);
    v.w *= muse_exl3_sign_at(a.suh_bits, c0 + 3);
    muse_exl3_fwht128_simd32(v, lane);
  }
  muse_fitq2_quant_store_simd32(v, a.x_q8, a.x_ds, m, blk, a.H_pad, a.H_pad >> 7, lane);
}

// ---------------------------------------------------------------------------
// 2. M == 1 Pre-Converted-sX Direct-L1 Row16 GEMV (Block=128 = 4 SGs)
//    1,280 B TG SRAM (s_x[4][32] half4 + s_part[64]), row16 constant-shift
//    decode with lhi-split even/odd tiles (2x fewer loads, 16x x_q8 reuse).
// ---------------------------------------------------------------------------
template <int CODE_ID>
inline float muse_fitq2_gemv_m1_body(
    device const uint* row_tiles,
    device const char* x_q8,
    device const float2* x_ds,
    threadgroup half4* my_x,
    int n_ksup, uint sg, uint lane, uint l16, uint lhi) {
  if (int(sg) >= n_ksup) return 0.0f;
  constexpr uint kTW = (CODE_ID == 0) ? 16u : ((CODE_ID == 1) ? 20u : ((CODE_ID == 2) ? 24u : ((CODE_ID == 3) ? 28u : 12u)));
  constexpr ulong kSupU32 = ulong(kTW) * 8ul;
  constexpr float kBias = (CODE_ID == 3 || CODE_ID == 4) ? 0.0f : (128.0f - (32347.0f / 256.0f));
  uint i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
  muse_fitq2_row_window_params<CODE_ID>(l16, i0, i1, i2, bo0);

  float acc0 = 0.0f;
  for (int ks = int(sg); ks < n_ksup; ks += 4) {
    const float2 ds = x_ds[ks];
    const uint xpk = *((device const uint*)(x_q8 + ulong(ks << 7) + ulong(lane << 2u)));
    my_x[lane] = half4(as_type<char4>(xpk)) * half(0.0625h);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const uint* tbase = row_tiles + ulong(ks) * kSupU32;
    half4 hsum = half4(0.0h);
#pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
      const uint S = uint(sp << 1) + lhi;
      const uint xb = S << 2u;
      uint b0, b1, b2, b3;
      muse_fitq2_decode_row16_dev_u32<CODE_ID>(
          tbase + ulong(S) * ulong(kTW), l16, i0, i1, i2, bo0, b0, b1, b2, b3);
      hsum = fma(my_x[xb + 0u], half4(as_type<char4>(b0)), hsum);
      hsum = fma(my_x[xb + 1u], half4(as_type<char4>(b1)), hsum);
      hsum = fma(my_x[xb + 2u], half4(as_type<char4>(b2)), hsum);
      hsum = fma(my_x[xb + 3u], half4(as_type<char4>(b3)), hsum);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float fsum = (float(hsum.x) + float(hsum.y)) + (float(hsum.z) + float(hsum.w));
    acc0 = fma(ds.x * 16.0f, fsum, acc0);
    if (CODE_ID != 3 && CODE_ID != 4 && lhi == 0u) acc0 = fma(kBias, ds.y, acc0);
  }
  return acc0;
}

inline float muse_fitq2_gemv_m1_dispatch(
    int code_id,
    device const uint* r0,
    device const char* x_q8, device const float2* x_ds,
    threadgroup half4* my_x,
    int n_ksup, uint sg, uint lane, uint l16, uint lhi) {
  switch (code_id) {
    case 0: return muse_fitq2_gemv_m1_body<0>(r0, x_q8, x_ds, my_x, n_ksup, sg, lane, l16, lhi);
    case 1: return muse_fitq2_gemv_m1_body<1>(r0, x_q8, x_ds, my_x, n_ksup, sg, lane, l16, lhi);
    case 2: return muse_fitq2_gemv_m1_body<2>(r0, x_q8, x_ds, my_x, n_ksup, sg, lane, l16, lhi);
    case 3: return muse_fitq2_gemv_m1_body<3>(r0, x_q8, x_ds, my_x, n_ksup, sg, lane, l16, lhi);
    default: return muse_fitq2_gemv_m1_body<4>(r0, x_q8, x_ds, my_x, n_ksup, sg, lane, l16, lhi);
  }
}

template <int FIXED_CODE>
inline void muse_fitq2_gemv_m1_entry(
    device const uint* tiles, device const float* s_eff,
    device const char* x_q8, device const float2* x_ds,
    device float* y_out,
    int N, int K_pad, int dst_col_off, int code_id, int add_mode,
    uint3 tgid, uint3 grid, uint tid, uint lane, uint sg,
    threadgroup float* s_part, threadgroup half4* s_x) {
  const int tiles_r = (N + 15) >> 4;
  if (int(tgid.x) >= tiles_r) return;

  const uint l16 = lane & 15u;
  const uint lhi = lane >> 4u;
  const int n_ksup = K_pad >> 7;
  const int cid = (FIXED_CODE >= 0) ? FIXED_CODE : code_id;
  const uint tw = muse_fitq2_expected_tw(cid);
  const ulong row_stride_u32 = ulong(K_pad >> 4) * ulong(tw);
  threadgroup half4* my_x = s_x + sg * 32u;

  for (int tr = int(tgid.x); tr < tiles_r; tr += int(grid.x)) {
    device const uint* r0 = tiles + ulong(tr) * row_stride_u32;
    float acc0 = 0.0f;
    if (FIXED_CODE == 2) {
      acc0 = muse_fitq2_gemv_m1_body<2>(r0, x_q8, x_ds, my_x, n_ksup, sg, lane, l16, lhi);
    } else if (FIXED_CODE == 3) {
      acc0 = muse_fitq2_gemv_m1_body<3>(r0, x_q8, x_ds, my_x, n_ksup, sg, lane, l16, lhi);
    } else {
      acc0 = muse_fitq2_gemv_m1_dispatch(cid, r0, x_q8, x_ds, my_x, n_ksup, sg, lane, l16, lhi);
    }
    acc0 += simd_shuffle_xor(acc0, 16u);
    if (lane < 16u) s_part[(sg << 4u) + lane] = acc0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
      const int out_n = (tr << 4) + int(tid);
      if (out_n < N) {
        const float val = s_eff[out_n] *
            ((s_part[0u * 16u + tid] + s_part[1u * 16u + tid]) +
             (s_part[2u * 16u + tid] + s_part[3u * 16u + tid]));
        if (add_mode != 0) y_out[dst_col_off + out_n] += val;
        else y_out[dst_col_off + out_n] = val;
      }
    }
    if (tr + int(grid.x) < tiles_r) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct MuseFitq2GemvM1SpecArgs {
  device const uint*   tiles;
  device const float*  s_eff;
  device const char*   x_q8;
  device const float2* x_ds;
  device float*        y_out;
  int                  N;
  int                  K_pad;
  int                  dst_col_off;
  int                  add_mode;
};

struct MuseFitq2GemvM1Args {
  device const uint*   tiles;
  device const float*  s_eff;
  device const char*   x_q8;
  device const float2* x_ds;
  device float*        y_out;
  int                  N;
  int                  K_pad;
  int                  dst_col_off;
  int                  code_id;
  int                  add_mode;
};

struct MuseFitq2GemvM1PairArgs {
  device const uint*   tiles0;
  device const float*  s_eff0;
  device const uint*   tiles1;
  device const float*  s_eff1;
  device const char*   x_q8;
  device const float2* x_ds;
  device float*        y_out;
  int                  N0;
  int                  N1;
  int                  K_pad;
  int                  dst_col_off0;
  int                  dst_col_off1;
  int                  code_id0;
  int                  code_id1;
};

kernel void k_muse_fitq2_t3_gemv_m1(
    constant MuseFitq2GemvM1SpecArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_part[4 * 16];
  threadgroup half4 s_x[4 * 32];
  muse_fitq2_gemv_m1_entry<2>(
      a.tiles, a.s_eff, a.x_q8, a.x_ds, a.y_out,
      a.N, a.K_pad, a.dst_col_off, 2, a.add_mode, tgid, grid, tid, lane, sg, s_part, s_x);
}

kernel void k_muse_fitq2_t3p5_gemv_m1(
    constant MuseFitq2GemvM1SpecArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_part[4 * 16];
  threadgroup half4 s_x[4 * 32];
  muse_fitq2_gemv_m1_entry<3>(
      a.tiles, a.s_eff, a.x_q8, a.x_ds, a.y_out,
      a.N, a.K_pad, a.dst_col_off, 3, a.add_mode, tgid, grid, tid, lane, sg, s_part, s_x);
}

kernel void k_muse_fitq2_gemv_m1(
    constant MuseFitq2GemvM1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_part[4 * 16];
  threadgroup half4 s_x[4 * 32];
  muse_fitq2_gemv_m1_entry<-1>(
      a.tiles, a.s_eff, a.x_q8, a.x_ds, a.y_out,
      a.N, a.K_pad, a.dst_col_off, a.code_id, a.add_mode, tgid, grid, tid, lane, sg, s_part, s_x);
}

template <int FIXED_C0, int FIXED_C1>
inline void muse_fitq2_gemv_m1_pair_entry(
    constant MuseFitq2GemvM1PairArgs& a,
    uint3 tgid, uint tid, uint lane, uint sg,
    threadgroup float* s_part, threadgroup half4* s_x) {
  const int tiles_r0 = (a.N0 + 15) >> 4;
  const int tiles_r1 = (a.N1 + 15) >> 4;
  const int wg_x = int(tgid.x);
  if (wg_x >= tiles_r0 + tiles_r1) return;

  const uint l16 = lane & 15u;
  const uint lhi = lane >> 4u;
  const int n_ksup = a.K_pad >> 7;
  const bool is_m0 = (wg_x < tiles_r0);
  const int tr = is_m0 ? wg_x : (wg_x - tiles_r0);
  const int N = is_m0 ? a.N0 : a.N1;
  const int dst_off = is_m0 ? a.dst_col_off0 : a.dst_col_off1;
  const int cid = (FIXED_C0 >= 0) ? (is_m0 ? FIXED_C0 : FIXED_C1) : (is_m0 ? a.code_id0 : a.code_id1);
  const uint tw = muse_fitq2_expected_tw(cid);
  const ulong row_stride_u32 = ulong(a.K_pad >> 4) * ulong(tw);
  device const uint* r0 = (is_m0 ? a.tiles0 : a.tiles1) + ulong(tr) * row_stride_u32;
  device const float* se = is_m0 ? a.s_eff0 : a.s_eff1;

  float acc0 = 0.0f;
  if (FIXED_C0 >= 0 && FIXED_C1 >= 0) {
    if (is_m0) {
      acc0 = muse_fitq2_gemv_m1_body<FIXED_C0>(r0, a.x_q8, a.x_ds, s_x + sg * 32u, n_ksup, sg, lane, l16, lhi);
    } else {
      acc0 = muse_fitq2_gemv_m1_body<FIXED_C1>(r0, a.x_q8, a.x_ds, s_x + sg * 32u, n_ksup, sg, lane, l16, lhi);
    }
  } else {
    acc0 = muse_fitq2_gemv_m1_dispatch(cid, r0, a.x_q8, a.x_ds, s_x + sg * 32u, n_ksup, sg, lane, l16, lhi);
  }
  acc0 += simd_shuffle_xor(acc0, 16u);
  if (lane < 16u) s_part[(sg << 4u) + lane] = acc0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 16u) {
    const int out_n = (tr << 4) + int(tid);
    if (out_n < N) {
      const float val = se[out_n] *
          ((s_part[0u * 16u + tid] + s_part[1u * 16u + tid]) +
           (s_part[2u * 16u + tid] + s_part[3u * 16u + tid]));
      a.y_out[dst_off + out_n] = val;
    }
  }
}

#define ANNUL_METAL_FITQ2_GEMV_M1_PAIR(NAME, C0, C1) \
  kernel void NAME( \
      constant MuseFitq2GemvM1PairArgs& a [[buffer(0)]], \
      uint3 tgid [[threadgroup_position_in_grid]], \
      uint  tid  [[thread_index_in_threadgroup]], \
      uint  lane [[thread_index_in_simdgroup]], \
      uint  sg   [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float s_part[4 * 16]; \
    threadgroup half4 s_x[4 * 32]; \
    muse_fitq2_gemv_m1_pair_entry<C0, C1>(a, tgid, tid, lane, sg, s_part, s_x); \
  }

ANNUL_METAL_FITQ2_GEMV_M1_PAIR(k_muse_fitq2_gemv_m1_pair, -1, -1)
ANNUL_METAL_FITQ2_GEMV_M1_PAIR(k_muse_fitq2_t3p5_gemv_m1_pair, 3, 3)
ANNUL_METAL_FITQ2_GEMV_M1_PAIR(k_muse_fitq2_t3p5_t2_gemv_m1_pair, 3, 0)
#undef ANNUL_METAL_FITQ2_GEMV_M1_PAIR

// ---------------------------------------------------------------------------
// 3. Zero-Spill Direct-L1 Hoisted-Accumulator simdgroup_half8x8 WMMA Kernels
//    - NEVER more than 4 simdgroup_float8x8 accumulators per simdgroup (0 spills)
//    - Direct-L1 weight decode (no s_wraw staging -> minimal TG SRAM & barriers)
//    - M <= 16:  4-SG (Block=128) 16x64, 8.69 KiB TG SRAM, 2 barriers/K_SUPER
//    - M >= 17:  8-SG (Block=256) 2m x 4n 32x64, shared sW/sX, 6.875 KiB TG SRAM
// ---------------------------------------------------------------------------
struct MuseFitq2WmmaArgs {
  device const uint*   tiles;
  device const float*  s_eff;
  device const char*   x_q8;
  device const float2* x_ds;
  device float*        y_out;
  int                  M;
  int                  N;
  int                  K_pad;
  int                  dst_col_off;
  int                  dst_stride;
  int                  code_id;
  int                  add_mode;
};

struct MuseFitq2WmmaPairArgs {
  device const uint*   tiles0;
  device const float*  s_eff0;
  device const uint*   tiles1;
  device const float*  s_eff1;
  device const char*   x_q8;
  device const float2* x_ds;
  device float*        y_out;
  int                  M;
  int                  N0;
  int                  N1;
  int                  K_pad;
  int                  dst_col_off0;
  int                  dst_col_off1;
  int                  dst_stride;
  int                  code_id0;
  int                  code_id1;
};

// 3a. 4-SG (Block=128) 16x64 WMMA for M <= 16 (4 acc/SG, 8.69 KiB TG SRAM)
template <int CODE_ID>
inline void muse_fitq2_wmma16_4sg_body(
    device const uint* row_tiles,
    bool has_row,
    device const float* s_eff,
    device const char* x_q8,
    device const float2* x_ds,
    device float* y_out,
    threadgroup half* sX,
    threadgroup half* sW_sg,
    threadgroup float* sRowYsum,
    int M, int N, int K_pad, int dst_col_off, int dst_stride, int add_mode,
    int tr, int m_base, int m_rem, int n_ksup,
    int ks_beg, int ks_end, int split_id, int k_splits,
    uint tid, uint lane, uint l16, uint lhi) {
  constexpr uint kTW = (CODE_ID == 0) ? 16u : ((CODE_ID == 1) ? 20u : ((CODE_ID == 2) ? 24u : ((CODE_ID == 3) ? 28u : 12u)));
  constexpr ulong kSupU32 = ulong(kTW) * 8ul;
  constexpr float kBias = (CODE_ID == 3 || CODE_ID == 4) ? 0.0f : (128.0f - (32347.0f / 256.0f));
  constexpr float kXScale = 8.0f;
  constexpr float kXInvScale = 0.125f;

  const int xr = int(tid >> 3u);           // 0..15
  const int xc = int((tid & 7u) << 4u);    // 0, 16, ..., 112
  if (CODE_ID != 3 && CODE_ID != 4 && xc == 0) sRowYsum[xr] = 0.0f;

  uint i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
  muse_fitq2_row_window_params<CODE_ID>(l16, i0, i1, i2, bo0);

  simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (int ks = ks_beg; ks < ks_end; ++ks) {
    const int gk = ks << 7;
    const float2 ds = (xr < m_rem)
        ? x_ds[ulong(m_base + xr) * ulong(n_ksup) + ulong(ks)]
        : float2(0.0f, 0.0f);
    if (CODE_ID != 3 && CODE_ID != 4 && xc == 0 && xr < m_rem) sRowYsum[xr] += ds.y;
    const half sc_x = half(ds.x * kXScale);
    const uint4 xv = (xr < m_rem)
        ? *((device const uint4*)(x_q8 + ulong(m_base + xr) * ulong(K_pad) + ulong(gk + xc)))
        : uint4(0u);
    threadgroup half4* dx = (threadgroup half4*)(sX + xr * 132 + xc);
    dx[0] = half4(as_type<char4>(xv.x)) * sc_x;
    dx[1] = half4(as_type<char4>(xv.y)) * sc_x;
    dx[2] = half4(as_type<char4>(xv.z)) * sc_x;
    dx[3] = half4(as_type<char4>(xv.w)) * sc_x;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_row) {
      device const uint* ksup_ptr = row_tiles + ulong(ks) * kSupU32;
#pragma unroll
      for (int sp = 0; sp < 4; ++sp) {
        const uint tile_idx = uint(sp << 1) + lhi;
        muse_fitq2_decode_row16_dev_h4<CODE_ID>(
            ksup_ptr + ulong(tile_idx) * ulong(kTW), l16, i0, i1, i2, bo0,
            (threadgroup half4*)(sW_sg + int(l16) * 36 + int(lhi << 4u)));
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const int k_off = sp << 5;
#pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 8) {
          simdgroup_half8x8 fa0, fa1, fb0, fb1;
          simdgroup_load(fa0, sX + 0 * 132 + k_off + k0, 132, ulong2(0, 0), false);
          simdgroup_load(fa1, sX + 8 * 132 + k_off + k0, 132, ulong2(0, 0), false);
          simdgroup_load(fb0, sW_sg + 0 * 36 + k0, 36, ulong2(0, 0), true);
          simdgroup_load(fb1, sW_sg + 8 * 36 + k0, 36, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(c00, fa0, fb0, c00);
          simdgroup_multiply_accumulate(c01, fa0, fb1, c01);
          simdgroup_multiply_accumulate(c10, fa1, fb0, c10);
          simdgroup_multiply_accumulate(c11, fa1, fb1, c11);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (ks + 1 < ks_end) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (CODE_ID != 3 && CODE_ID != 4) threadgroup_barrier(mem_flags::mem_threadgroup);
  if (has_row) {
    threadgroup float* sc = (threadgroup float*)sW_sg;
    simdgroup_store(c00, sc, 16, ulong2(0, 0), false);
    simdgroup_store(c01, sc + 8, 16, ulong2(0, 0), false);
    simdgroup_store(c10, sc + 8 * 16, 16, ulong2(0, 0), false);
    simdgroup_store(c11, sc + 8 * 16 + 8, 16, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_splitk = (k_splits > 1);
    const ulong split_base = is_splitk ? (ulong(split_id) * ulong(M) * ulong(N)) : 0ul;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int e = int(lane) + j * 32;
      const int mr = e >> 4;
      const int nc = e & 15;
      const int out_n = (tr << 4) + nc;
      if (mr < m_rem && out_n < N) {
        const float v_raw = (CODE_ID == 3 || CODE_ID == 4)
            ? (sc[e] * kXInvScale)
            : fma(kBias, sRowYsum[mr], sc[e] * kXInvScale);
        if (is_splitk) {
          y_out[split_base + ulong(m_base + mr) * ulong(N) + ulong(out_n)] = v_raw;
        } else {
          const float val = s_eff[out_n] * v_raw;
          const ulong idx = ulong(m_base + mr) * ulong(dst_stride) + ulong(dst_col_off + out_n);
          if (add_mode != 0) y_out[idx] += val;
          else y_out[idx] = val;
        }
      }
    }
  }
}

inline void muse_fitq2_wmma16_4sg_dispatch(
    int code_id,
    device const uint* row_tiles, bool has_row, device const float* s_eff,
    device const char* x_q8, device const float2* x_ds, device float* y_out,
    threadgroup half* sX, threadgroup half* sW_sg, threadgroup float* sRowYsum,
    int M, int N, int K_pad, int dst_col_off, int dst_stride, int add_mode,
    int tr, int m_base, int m_rem, int n_ksup,
    int ks_beg, int ks_end, int split_id, int k_splits,
    uint tid, uint lane, uint l16, uint lhi) {
  switch (code_id) {
    case 0:
      muse_fitq2_wmma16_4sg_body<0>(row_tiles, has_row, s_eff, x_q8, x_ds, y_out, sX, sW_sg, sRowYsum,
          M, N, K_pad, dst_col_off, dst_stride, add_mode, tr, m_base, m_rem, n_ksup, ks_beg, ks_end, split_id, k_splits, tid, lane, l16, lhi);
      break;
    case 1:
      muse_fitq2_wmma16_4sg_body<1>(row_tiles, has_row, s_eff, x_q8, x_ds, y_out, sX, sW_sg, sRowYsum,
          M, N, K_pad, dst_col_off, dst_stride, add_mode, tr, m_base, m_rem, n_ksup, ks_beg, ks_end, split_id, k_splits, tid, lane, l16, lhi);
      break;
    case 2:
      muse_fitq2_wmma16_4sg_body<2>(row_tiles, has_row, s_eff, x_q8, x_ds, y_out, sX, sW_sg, sRowYsum,
          M, N, K_pad, dst_col_off, dst_stride, add_mode, tr, m_base, m_rem, n_ksup, ks_beg, ks_end, split_id, k_splits, tid, lane, l16, lhi);
      break;
    case 3:
      muse_fitq2_wmma16_4sg_body<3>(row_tiles, has_row, s_eff, x_q8, x_ds, y_out, sX, sW_sg, sRowYsum,
          M, N, K_pad, dst_col_off, dst_stride, add_mode, tr, m_base, m_rem, n_ksup, ks_beg, ks_end, split_id, k_splits, tid, lane, l16, lhi);
      break;
    default:
      muse_fitq2_wmma16_4sg_body<4>(row_tiles, has_row, s_eff, x_q8, x_ds, y_out, sX, sW_sg, sRowYsum,
          M, N, K_pad, dst_col_off, dst_stride, add_mode, tr, m_base, m_rem, n_ksup, ks_beg, ks_end, split_id, k_splits, tid, lane, l16, lhi);
      break;
  }
}

template <int FIXED_CODE>
inline void muse_fitq2_wmma16_4sg_entry(
    constant MuseFitq2WmmaArgs& a,
    uint3 tgid, uint3 grid, uint tid, uint lane, uint sg,
    threadgroup uint4* s_tg) {
  const int m_base = int(tgid.y) * 16;
  if (m_base >= a.M) return;

  // sX[16][132] (264 u4) + sW[4][16][36] (288 u4) + sRowYsum[16] (4 u4) = 556 u4 = 8,896 B
  threadgroup half*  sX = (threadgroup half*)(s_tg);
  threadgroup half*  sW_sg = (threadgroup half*)(s_tg + 264u + sg * 72u);
  threadgroup float* sRowYsum = (threadgroup float*)(s_tg + 552u);

  const int tiles_r = a.N >> 4;
  const int tr = (int(tgid.x) << 2) + int(sg);
  const bool has_row = (tr < tiles_r);
  const int cid = (FIXED_CODE >= 0) ? FIXED_CODE : a.code_id;
  const uint tw = muse_fitq2_expected_tw(cid);
  const ulong row_stride_u32 = ulong(a.K_pad >> 4) * ulong(tw);
  device const uint* row_tiles = has_row ? (a.tiles + ulong(tr) * row_stride_u32) : nullptr;
  const int m_rem = min(16, a.M - m_base);
  const int n_ksup = a.K_pad >> 7;
  const int k_splits = int(grid.z);
  const int split_id = int(tgid.z);
  const int ks_beg = (k_splits > 1) ? ((n_ksup * split_id) / k_splits) : 0;
  const int ks_end = (k_splits > 1) ? ((n_ksup * (split_id + 1)) / k_splits) : n_ksup;
  const uint l16 = lane & 15u;
  const uint lhi = lane >> 4u;

  if (FIXED_CODE == 2) {
    muse_fitq2_wmma16_4sg_body<2>(row_tiles, has_row, a.s_eff, a.x_q8, a.x_ds, a.y_out, sX, sW_sg, sRowYsum,
        a.M, a.N, a.K_pad, a.dst_col_off, a.dst_stride, a.add_mode, tr, m_base, m_rem, n_ksup, ks_beg, ks_end, split_id, k_splits, tid, lane, l16, lhi);
  } else if (FIXED_CODE == 3) {
    muse_fitq2_wmma16_4sg_body<3>(row_tiles, has_row, a.s_eff, a.x_q8, a.x_ds, a.y_out, sX, sW_sg, sRowYsum,
        a.M, a.N, a.K_pad, a.dst_col_off, a.dst_stride, a.add_mode, tr, m_base, m_rem, n_ksup, ks_beg, ks_end, split_id, k_splits, tid, lane, l16, lhi);
  } else {
    muse_fitq2_wmma16_4sg_dispatch(cid, row_tiles, has_row, a.s_eff, a.x_q8, a.x_ds, a.y_out, sX, sW_sg, sRowYsum,
        a.M, a.N, a.K_pad, a.dst_col_off, a.dst_stride, a.add_mode, tr, m_base, m_rem, n_ksup, ks_beg, ks_end, split_id, k_splits, tid, lane, l16, lhi);
  }
}

template <int FIXED_C0, int FIXED_C1 = FIXED_C0>
inline void muse_fitq2_wmma16_4sg_pair_entry(
    constant MuseFitq2WmmaPairArgs& a,
    uint3 tgid, uint tid, uint lane, uint sg,
    threadgroup uint4* s_tg) {
  const int m_base = int(tgid.y) * 16;
  const int tiles_r0 = a.N0 >> 4;
  const int tiles_r1 = a.N1 >> 4;
  const int n_wg0 = (tiles_r0 + 3) >> 2;
  const int n_wg1 = (tiles_r1 + 3) >> 2;
  const int wg_x = int(tgid.x);
  if (m_base >= a.M || wg_x >= n_wg0 + n_wg1) return;

  threadgroup half*  sX = (threadgroup half*)(s_tg);
  threadgroup half*  sW_sg = (threadgroup half*)(s_tg + 264u + sg * 72u);
  threadgroup float* sRowYsum = (threadgroup float*)(s_tg + 552u);

  const bool is_m0 = (wg_x < n_wg0);
  const int local_wg = is_m0 ? wg_x : (wg_x - n_wg0);
  const int tiles_r = is_m0 ? tiles_r0 : tiles_r1;
  const int N = is_m0 ? a.N0 : a.N1;
  const int dst_off = is_m0 ? a.dst_col_off0 : a.dst_col_off1;
  const int cid = (FIXED_C0 >= 0) ? (is_m0 ? FIXED_C0 : FIXED_C1) : (is_m0 ? a.code_id0 : a.code_id1);
  const uint tw = muse_fitq2_expected_tw(cid);
  const ulong row_stride_u32 = ulong(a.K_pad >> 4) * ulong(tw);
  const int tr = (local_wg << 2) + int(sg);
  const bool has_row = (tr < tiles_r);
  device const uint* row_tiles = has_row ? ((is_m0 ? a.tiles0 : a.tiles1) + ulong(tr) * row_stride_u32) : nullptr;
  device const float* se = is_m0 ? a.s_eff0 : a.s_eff1;
  const int m_rem = min(16, a.M - m_base);
  const int n_ksup = a.K_pad >> 7;
  const uint l16 = lane & 15u;
  const uint lhi = lane >> 4u;

  if (FIXED_C0 >= 0 && FIXED_C1 >= 0) {
    if (is_m0) {
      muse_fitq2_wmma16_4sg_body<FIXED_C0>(row_tiles, has_row, se, a.x_q8, a.x_ds, a.y_out, sX, sW_sg, sRowYsum,
          a.M, N, a.K_pad, dst_off, a.dst_stride, 0, tr, m_base, m_rem, n_ksup, 0, n_ksup, 0, 1, tid, lane, l16, lhi);
    } else {
      muse_fitq2_wmma16_4sg_body<FIXED_C1>(row_tiles, has_row, se, a.x_q8, a.x_ds, a.y_out, sX, sW_sg, sRowYsum,
          a.M, N, a.K_pad, dst_off, a.dst_stride, 0, tr, m_base, m_rem, n_ksup, 0, n_ksup, 0, 1, tid, lane, l16, lhi);
    }
  } else {
    muse_fitq2_wmma16_4sg_dispatch(cid, row_tiles, has_row, se, a.x_q8, a.x_ds, a.y_out, sX, sW_sg, sRowYsum,
        a.M, N, a.K_pad, dst_off, a.dst_stride, 0, tr, m_base, m_rem, n_ksup, 0, n_ksup, 0, 1, tid, lane, l16, lhi);
  }
}

// 3b. 8-SG (Block=256 = 2 m_sg x 4 n_sg) Zero-Spill 32x64 WMMA for M >= 17 & Prefill
//     ONLY 4 simdgroup_float8x8 accumulators per SG -> 0 register spills!
//     m_sg=0 & m_sg=1 cooperatively decode even/odd FITQ2 tiles into shared sW[4][16][36]
//     (weights read & decoded ONCE for all 32 M-rows). 6.875 KiB TG SRAM -> 4 TGs/core!
template <int CODE_ID>
inline void muse_fitq2_wmma32_8sg_body(
    device const uint* row_tiles,
    bool has_row,
    device const float* s_eff,
    device const char* x_q8,
    device const float2* x_ds,
    device float* y_out,
    threadgroup half* sX,
    threadgroup half* sW_base,
    threadgroup float* sRowYsum,
    int M, int N, int K_pad, int dst_col_off, int dst_stride, int add_mode,
    int tr, int m_base, int m_rem, int n_ksup,
    int ks_beg, int ks_end, int split_id, int k_splits,
    uint tid, uint lane, uint sg) {
  constexpr uint kTW = (CODE_ID == 0) ? 16u : ((CODE_ID == 1) ? 20u : ((CODE_ID == 2) ? 24u : ((CODE_ID == 3) ? 28u : 12u)));
  constexpr ulong kSupU32 = ulong(kTW) * 8ul;
  constexpr float kBias = (CODE_ID == 3 || CODE_ID == 4) ? 0.0f : (128.0f - (32347.0f / 256.0f));
  constexpr float kXScale = 8.0f;
  constexpr float kXInvScale = 0.125f;

  const uint m_sg = sg >> 2u;   // 0 (M=0..15) or 1 (M=16..31)
  const uint n_sg = sg & 3u;    // 0..3 (16 N-cols each)
  const uint l16 = lane & 15u;
  const uint lhi = lane >> 4u;
  const int xr = int(tid >> 3u);          // 0..31
  const int xc = int((tid & 7u) << 2u);   // 0, 4, 8, ..., 28

  if (CODE_ID != 3 && CODE_ID != 4 && xc == 0) sRowYsum[xr] = 0.0f;
  const MuseFitq2HalfParams hp = muse_fitq2_precomp_half_params<CODE_ID>(l16, lhi);
  threadgroup half* sW_n = sW_base + n_sg * (16u * 36u);

  simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (int ks = ks_beg; ks < ks_end; ++ks) {
    const float2 ds = (xr < m_rem)
        ? x_ds[ulong(m_base + xr) * ulong(n_ksup) + ulong(ks)]
        : float2(0.0f, 0.0f);
    if (CODE_ID != 3 && CODE_ID != 4 && xc == 0 && xr < m_rem) sRowYsum[xr] += ds.y;
    const half sc_x = half(ds.x * kXScale);
    device const uint* ksup_ptr = has_row ? (row_tiles + ulong(ks) * kSupU32) : nullptr;

#pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
      const int gk_sp = (ks << 7) + (sp << 5);
      const uint xpk = (xr < m_rem)
          ? *((device const uint*)(x_q8 + ulong(m_base + xr) * ulong(K_pad) + ulong(gk_sp + xc)))
          : 0u;
      *((threadgroup half4*)(sX + xr * 36 + xc)) = half4(as_type<char4>(xpk)) * sc_x;

      if (has_row) {
        // m_sg=0 decodes even tile S0 (cols 0..15), m_sg=1 decodes odd tile S0+1 (cols 16..31).
        const uint tile_idx = uint(sp << 1) + m_sg;
        uint w0, w1;
        muse_fitq2_decode_half8_dev_u32<CODE_ID>(
            ksup_ptr + ulong(tile_idx) * ulong(kTW), l16, hp, w0, w1);
        threadgroup half4* dw = (threadgroup half4*)(sW_n + int(l16) * 36 + int((m_sg << 4u) | (lhi << 3u)));
        dw[0] = half4(as_type<char4>(w0));
        dw[1] = half4(as_type<char4>(w1));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (has_row) {
        const int xm_off = int(m_sg << 4u) * 36;
#pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 8) {
          simdgroup_half8x8 fa0, fa1, fb0, fb1;
          simdgroup_load(fa0, sX + xm_off + 0 * 36 + k0, 36, ulong2(0, 0), false);
          simdgroup_load(fa1, sX + xm_off + 8 * 36 + k0, 36, ulong2(0, 0), false);
          simdgroup_load(fb0, sW_n + 0 * 36 + k0, 36, ulong2(0, 0), true);
          simdgroup_load(fb1, sW_n + 8 * 36 + k0, 36, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(c00, fa0, fb0, c00);
          simdgroup_multiply_accumulate(c01, fa0, fb1, c01);
          simdgroup_multiply_accumulate(c10, fa1, fb0, c10);
          simdgroup_multiply_accumulate(c11, fa1, fb1, c11);
        }
      }
      if (sp + 1 < 4 || ks + 1 < ks_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // 2-pass epilogue (m_sg=0 then m_sg=1) reusing sW_base (4608B) as sC[4][256] (4096B).
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* sc = ((threadgroup float*)sW_base) + n_sg * 256u;
  const bool is_splitk = (k_splits > 1);
  const ulong split_base = is_splitk ? (ulong(split_id) * ulong(M) * ulong(N)) : 0ul;
  for (uint pass_m = 0u; pass_m < 2u; ++pass_m) {
    if (m_sg == pass_m && has_row) {
      simdgroup_store(c00, sc, 16, ulong2(0, 0), false);
      simdgroup_store(c01, sc + 8, 16, ulong2(0, 0), false);
      simdgroup_store(c10, sc + 8 * 16, 16, ulong2(0, 0), false);
      simdgroup_store(c11, sc + 8 * 16 + 8, 16, ulong2(0, 0), false);
      simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int e = int(lane) + j * 32;
        const int mr = int(pass_m << 4u) + (e >> 4);
        const int nc = e & 15;
        const int out_n = (tr << 4) + nc;
        if (mr < m_rem && out_n < N) {
          const float v_raw = (CODE_ID == 3 || CODE_ID == 4)
              ? (sc[e] * kXInvScale)
              : fma(kBias, sRowYsum[mr], sc[e] * kXInvScale);
          if (is_splitk) {
            y_out[split_base + ulong(m_base + mr) * ulong(N) + ulong(out_n)] = v_raw;
          } else {
            const float val = s_eff[out_n] * v_raw;
            const ulong idx = ulong(m_base + mr) * ulong(dst_stride) + ulong(dst_col_off + out_n);
            if (add_mode != 0) y_out[idx] += val;
            else y_out[idx] = val;
          }
        }
      }
    }
    if (pass_m == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

inline void muse_fitq2_wmma32_8sg_dispatch(
    int code_id,
    device const uint* row_tiles, bool has_row, device const float* s_eff,
    device const char* x_q8, device const float2* x_ds, device float* y_out,
    threadgroup half* sX, threadgroup half* sW_base, threadgroup float* sRowYsum,
    int M, int N, int K_pad, int dst_col_off, int dst_stride, int add_mode,
    int tr, int m_base, int m_rem, int n_ksup,
    int ks_beg, int ks_end, int split_id, int k_splits,
    uint tid, uint lane, uint sg) {
  switch (code_id) {
    case 0:
      muse_fitq2_wmma32_8sg_body<0>(row_tiles, has_row, s_eff, x_q8, x_ds, y_out, sX, sW_base, sRowYsum,
          M, N, K_pad, dst_col_off, dst_stride, add_mode, tr, m_base, m_rem, n_ksup, ks_beg, ks_end, split_id, k_splits, tid, lane, sg);
      break;
    case 1:
      muse_fitq2_wmma32_8sg_body<1>(row_tiles, has_row, s_eff, x_q8, x_ds, y_out, sX, sW_base, sRowYsum,
          M, N, K_pad, dst_col_off, dst_stride, add_mode, tr, m_base, m_rem, n_ksup, ks_beg, ks_end, split_id, k_splits, tid, lane, sg);
      break;
    case 2:
      muse_fitq2_wmma32_8sg_body<2>(row_tiles, has_row, s_eff, x_q8, x_ds, y_out, sX, sW_base, sRowYsum,
          M, N, K_pad, dst_col_off, dst_stride, add_mode, tr, m_base, m_rem, n_ksup, ks_beg, ks_end, split_id, k_splits, tid, lane, sg);
      break;
    case 3:
      muse_fitq2_wmma32_8sg_body<3>(row_tiles, has_row, s_eff, x_q8, x_ds, y_out, sX, sW_base, sRowYsum,
          M, N, K_pad, dst_col_off, dst_stride, add_mode, tr, m_base, m_rem, n_ksup, ks_beg, ks_end, split_id, k_splits, tid, lane, sg);
      break;
    default:
      muse_fitq2_wmma32_8sg_body<4>(row_tiles, has_row, s_eff, x_q8, x_ds, y_out, sX, sW_base, sRowYsum,
          M, N, K_pad, dst_col_off, dst_stride, add_mode, tr, m_base, m_rem, n_ksup, ks_beg, ks_end, split_id, k_splits, tid, lane, sg);
      break;
  }
}

template <int FIXED_CODE>
inline void muse_fitq2_wmma32_8sg_entry(
    constant MuseFitq2WmmaArgs& a,
    uint3 tgid, uint3 grid, uint tid, uint lane, uint sg,
    threadgroup uint4* s_tg) {
  const int m_base = int(tgid.y) * 32;
  if (m_base >= a.M) return;

  // sX[32][36] (144 u4) + sW[4][16][36] (288 u4) + sRowYsum[32] (8 u4) = 440 u4 = 7,040 B
  threadgroup half*  sX = (threadgroup half*)(s_tg);
  threadgroup half*  sW_base = (threadgroup half*)(s_tg + 144u);
  threadgroup float* sRowYsum = (threadgroup float*)(s_tg + 432u);

  const int tiles_r = a.N >> 4;
  const int tr = (int(tgid.x) << 2) + int(sg & 3u);
  const bool has_row = (tr < tiles_r);
  const int cid = (FIXED_CODE >= 0) ? FIXED_CODE : a.code_id;
  const uint tw = muse_fitq2_expected_tw(cid);
  const ulong row_stride_u32 = ulong(a.K_pad >> 4) * ulong(tw);
  device const uint* row_tiles = has_row ? (a.tiles + ulong(tr) * row_stride_u32) : nullptr;
  const int m_rem = min(32, a.M - m_base);
  const int n_ksup = a.K_pad >> 7;
  const int k_splits = int(grid.z);
  const int split_id = int(tgid.z);
  const int ks_beg = (k_splits > 1) ? ((n_ksup * split_id) / k_splits) : 0;
  const int ks_end = (k_splits > 1) ? ((n_ksup * (split_id + 1)) / k_splits) : n_ksup;

  if (FIXED_CODE == 2) {
    muse_fitq2_wmma32_8sg_body<2>(row_tiles, has_row, a.s_eff, a.x_q8, a.x_ds, a.y_out, sX, sW_base, sRowYsum,
        a.M, a.N, a.K_pad, a.dst_col_off, a.dst_stride, a.add_mode, tr, m_base, m_rem, n_ksup, ks_beg, ks_end, split_id, k_splits, tid, lane, sg);
  } else if (FIXED_CODE == 3) {
    muse_fitq2_wmma32_8sg_body<3>(row_tiles, has_row, a.s_eff, a.x_q8, a.x_ds, a.y_out, sX, sW_base, sRowYsum,
        a.M, a.N, a.K_pad, a.dst_col_off, a.dst_stride, a.add_mode, tr, m_base, m_rem, n_ksup, ks_beg, ks_end, split_id, k_splits, tid, lane, sg);
  } else {
    muse_fitq2_wmma32_8sg_dispatch(cid, row_tiles, has_row, a.s_eff, a.x_q8, a.x_ds, a.y_out, sX, sW_base, sRowYsum,
        a.M, a.N, a.K_pad, a.dst_col_off, a.dst_stride, a.add_mode, tr, m_base, m_rem, n_ksup, ks_beg, ks_end, split_id, k_splits, tid, lane, sg);
  }
}

template <int FIXED_CODE>
inline void muse_fitq2_wmma32_8sg_pair_entry(
    constant MuseFitq2WmmaPairArgs& a,
    uint3 tgid, uint tid, uint lane, uint sg,
    threadgroup uint4* s_tg) {
  const int m_base = int(tgid.y) * 32;
  const int tiles_r0 = a.N0 >> 4;
  const int tiles_r1 = a.N1 >> 4;
  const int n_wg0 = (tiles_r0 + 3) >> 2;
  const int n_wg1 = (tiles_r1 + 3) >> 2;
  const int wg_x = int(tgid.x);
  if (m_base >= a.M || wg_x >= n_wg0 + n_wg1) return;

  threadgroup half*  sX = (threadgroup half*)(s_tg);
  threadgroup half*  sW_base = (threadgroup half*)(s_tg + 144u);
  threadgroup float* sRowYsum = (threadgroup float*)(s_tg + 432u);

  const bool is_m0 = (wg_x < n_wg0);
  const int local_wg = is_m0 ? wg_x : (wg_x - n_wg0);
  const int tiles_r = is_m0 ? tiles_r0 : tiles_r1;
  const int N = is_m0 ? a.N0 : a.N1;
  const int dst_off = is_m0 ? a.dst_col_off0 : a.dst_col_off1;
  const int cid = (FIXED_CODE >= 0) ? FIXED_CODE : (is_m0 ? a.code_id0 : a.code_id1);
  const uint tw = muse_fitq2_expected_tw(cid);
  const ulong row_stride_u32 = ulong(a.K_pad >> 4) * ulong(tw);
  const int tr = (local_wg << 2) + int(sg & 3u);
  const bool has_row = (tr < tiles_r);
  device const uint* row_tiles = has_row ? ((is_m0 ? a.tiles0 : a.tiles1) + ulong(tr) * row_stride_u32) : nullptr;
  device const float* se = is_m0 ? a.s_eff0 : a.s_eff1;
  const int m_rem = min(32, a.M - m_base);
  const int n_ksup = a.K_pad >> 7;

  if (FIXED_CODE == 2) {
    muse_fitq2_wmma32_8sg_body<2>(row_tiles, has_row, se, a.x_q8, a.x_ds, a.y_out, sX, sW_base, sRowYsum,
        a.M, N, a.K_pad, dst_off, a.dst_stride, 0, tr, m_base, m_rem, n_ksup, 0, n_ksup, 0, 1, tid, lane, sg);
  } else {
    muse_fitq2_wmma32_8sg_dispatch(cid, row_tiles, has_row, se, a.x_q8, a.x_ds, a.y_out, sX, sW_base, sRowYsum,
        a.M, N, a.K_pad, dst_off, a.dst_stride, 0, tr, m_base, m_rem, n_ksup, 0, n_ksup, 0, 1, tid, lane, sg);
  }
}

#define ANNUL_METAL_FITQ2_WMMA16(NAME, CODE_VAL) \
  kernel void NAME( \
      constant MuseFitq2WmmaArgs& a [[buffer(0)]], \
      uint3 tgid [[threadgroup_position_in_grid]], \
      uint3 grid [[threadgroups_per_grid]], \
      uint tid [[thread_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint4 s_tg[556]; \
    muse_fitq2_wmma16_4sg_entry<CODE_VAL>(a, tgid, grid, tid, lane, sg, s_tg); \
  }

ANNUL_METAL_FITQ2_WMMA16(k_muse_fitq2_wmma16, -1)
ANNUL_METAL_FITQ2_WMMA16(k_muse_fitq2_t3_wmma16, 2)
ANNUL_METAL_FITQ2_WMMA16(k_muse_fitq2_t3p5_wmma16, 3)
#undef ANNUL_METAL_FITQ2_WMMA16

#define ANNUL_METAL_FITQ2_WMMA16_PAIR(NAME, C0, C1) \
  kernel void NAME( \
      constant MuseFitq2WmmaPairArgs& a [[buffer(0)]], \
      uint3 tgid [[threadgroup_position_in_grid]], \
      uint tid [[thread_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint4 s_tg[556]; \
    muse_fitq2_wmma16_4sg_pair_entry<C0, C1>(a, tgid, tid, lane, sg, s_tg); \
  }

ANNUL_METAL_FITQ2_WMMA16_PAIR(k_muse_fitq2_wmma16_pair, -1, -1)
ANNUL_METAL_FITQ2_WMMA16_PAIR(k_muse_fitq2_t3_wmma16_pair, 2, 2)
ANNUL_METAL_FITQ2_WMMA16_PAIR(k_muse_fitq2_t3p5_wmma16_pair, 3, 3)
ANNUL_METAL_FITQ2_WMMA16_PAIR(k_muse_fitq2_t3p5_t2_wmma16_pair, 3, 0)
#undef ANNUL_METAL_FITQ2_WMMA16_PAIR

#define ANNUL_METAL_FITQ2_WMMA32(NAME, CODE_VAL) \
  kernel void NAME( \
      constant MuseFitq2WmmaArgs& a [[buffer(0)]], \
      uint3 tgid [[threadgroup_position_in_grid]], \
      uint3 grid [[threadgroups_per_grid]], \
      uint tid [[thread_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint4 s_tg[440]; \
    muse_fitq2_wmma32_8sg_entry<CODE_VAL>(a, tgid, grid, tid, lane, sg, s_tg); \
  }

ANNUL_METAL_FITQ2_WMMA32(k_muse_fitq2_wmma32_regb, -1)
ANNUL_METAL_FITQ2_WMMA32(k_muse_fitq2_t3_wmma32_regb, 2)
ANNUL_METAL_FITQ2_WMMA32(k_muse_fitq2_t3p5_wmma32_regb, 3)
ANNUL_METAL_FITQ2_WMMA32(k_muse_fitq2_wmma64_regb, -1)
ANNUL_METAL_FITQ2_WMMA32(k_muse_fitq2_t3_wmma64_regb, 2)
ANNUL_METAL_FITQ2_WMMA32(k_muse_fitq2_t3p5_wmma64_regb, 3)
#undef ANNUL_METAL_FITQ2_WMMA32

#define ANNUL_METAL_FITQ2_WMMA32_PAIR(NAME, CODE_VAL) \
  kernel void NAME( \
      constant MuseFitq2WmmaPairArgs& a [[buffer(0)]], \
      uint3 tgid [[threadgroup_position_in_grid]], \
      uint tid [[thread_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint4 s_tg[440]; \
    muse_fitq2_wmma32_8sg_pair_entry<CODE_VAL>(a, tgid, tid, lane, sg, s_tg); \
  }

ANNUL_METAL_FITQ2_WMMA32_PAIR(k_muse_fitq2_wmma32_regb_pair, -1)
ANNUL_METAL_FITQ2_WMMA32_PAIR(k_muse_fitq2_t3_wmma32_regb_pair, 2)
ANNUL_METAL_FITQ2_WMMA32_PAIR(k_muse_fitq2_wmma64_regb_pair, -1)
ANNUL_METAL_FITQ2_WMMA32_PAIR(k_muse_fitq2_t3_wmma64_regb_pair, 2)
#undef ANNUL_METAL_FITQ2_WMMA32_PAIR

// ---------------------------------------------------------------------------
// 4. Fused t3 MLP gate+up + SwiGLU + had128 + Q8 Quant (M == 1 & M = 2..32)
// ---------------------------------------------------------------------------
struct MuseFitq2T3MlpSwigluArgs {
  device const uint*   tiles_g;
  device const float*  s_eff_g;
  device const uint*   tiles_u;
  device const float*  s_eff_u;
  device const char*   x_q8;
  device const float2* x_ds;
  device const uchar*  suh_bits_dn;
  device char*         x_q8_dn;
  device float2*       x_ds_dn;
  int                  M;
  int                  H;
  int                  K_pad;
};

// 4a. M == 1 Shared-sX Direct-L1 Fused t3 / t3p5 MLP (Grid = (H/128, 1, 1), Block = 256, 768 B TG SRAM)
//     s_x[32] half4 pre-converted ONCE per K_SUPER for all 256 gate+up rows, row16 constant-shift decode.
template <int CODE_ID>
inline void muse_fitq2_mlp_gu_swiglu_m1_impl(
    constant MuseFitq2T3MlpSwigluArgs& a,
    uint3 tgid, uint tid, uint lane, uint sg,
    threadgroup float* s_v, threadgroup half4* s_x) {
  const int blk = int(tgid.x);
  if ((blk << 7) >= a.H) return;

  constexpr uint kTW = (CODE_ID == 3) ? 28u : 24u;
  constexpr ulong kSupU32 = ulong(kTW) * 8ul;
  constexpr float kBias = (CODE_ID == 3) ? 0.0f : (128.0f - (32347.0f / 256.0f));

  const uint l16 = lane & 15u;
  const uint lhi = lane >> 4u;
  uint i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
  muse_fitq2_row_window_params<CODE_ID>(l16, i0, i1, i2, bo0);
  const int n_ksup = a.K_pad >> 7;
  const int tr = (blk << 3) + int(sg);
  const ulong row_stride_u32 = ulong(a.K_pad >> 4) * ulong(kTW);
  device const uint* r_g = a.tiles_g + ulong(tr) * row_stride_u32;
  device const uint* r_u = a.tiles_u + ulong(tr) * row_stride_u32;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  for (int ks = 0; ks < n_ksup; ++ks) {
    const float2 ds = a.x_ds[ks];
    if (tid < 32u) {
      const uint xpk = *((device const uint*)(a.x_q8 + ulong(ks << 7) + ulong(tid << 2u)));
      s_x[tid] = half4(as_type<char4>(xpk)) * half(0.0625h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint* tg_base = r_g + ulong(ks) * kSupU32;
    device const uint* tu_base = r_u + ulong(ks) * kSupU32;
    half4 hg = half4(0.0h);
    half4 hu = half4(0.0h);
#pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
      const uint S = uint(sp << 1) + lhi;
      const uint xb = S << 2u;
      const half4 x0 = s_x[xb + 0u];
      const half4 x1 = s_x[xb + 1u];
      const half4 x2 = s_x[xb + 2u];
      const half4 x3 = s_x[xb + 3u];
      uint b0, b1, b2, b3;
      muse_fitq2_decode_row16_dev_u32<CODE_ID>(tg_base + ulong(S) * ulong(kTW), l16, i0, i1, i2, bo0, b0, b1, b2, b3);
      hg = fma(x0, half4(as_type<char4>(b0)), hg);
      hg = fma(x1, half4(as_type<char4>(b1)), hg);
      hg = fma(x2, half4(as_type<char4>(b2)), hg);
      hg = fma(x3, half4(as_type<char4>(b3)), hg);
      muse_fitq2_decode_row16_dev_u32<CODE_ID>(tu_base + ulong(S) * ulong(kTW), l16, i0, i1, i2, bo0, b0, b1, b2, b3);
      hu = fma(x0, half4(as_type<char4>(b0)), hu);
      hu = fma(x1, half4(as_type<char4>(b1)), hu);
      hu = fma(x2, half4(as_type<char4>(b2)), hu);
      hu = fma(x3, half4(as_type<char4>(b3)), hu);
    }
    const float fg = (float(hg.x) + float(hg.y)) + (float(hg.z) + float(hg.w));
    const float fu = (float(hu.x) + float(hu.y)) + (float(hu.z) + float(hu.w));
    acc_g = fma(ds.x * 16.0f, fg, acc_g);
    acc_u = fma(ds.x * 16.0f, fu, acc_u);
    if (CODE_ID != 3 && lhi == 0u) {
      acc_g = fma(kBias, ds.y, acc_g);
      acc_u = fma(kBias, ds.y, acc_u);
    }
    if (ks + 1 < n_ksup) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  acc_g += simd_shuffle_xor(acc_g, 16u);
  acc_u += simd_shuffle_xor(acc_u, 16u);
  if (lane < 16u) {
    const int col = (blk << 7) + int(sg << 4u) + int(lane);
    const float val = muse_silu(a.s_eff_g[col] * acc_g) * (a.s_eff_u[col] * acc_u);
    const float sgn = (a.suh_bits_dn != nullptr) ? muse_exl3_sign_at(a.suh_bits_dn, col) : 1.0f;
    s_v[(sg << 4u) + lane] = val * sgn;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float4 v = *((threadgroup const float4*)(s_v + int(lane << 2u)));
    if (a.suh_bits_dn != nullptr) muse_exl3_fwht128_simd32(v, lane);
    muse_fitq2_quant_store_simd32(v, a.x_q8_dn, a.x_ds_dn, 0, blk, a.H, a.H >> 7, lane);
  }
}

kernel void k_muse_fitq2_t3_mlp_gu_swiglu_m1(
    constant MuseFitq2T3MlpSwigluArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_v[128];
  threadgroup half4 s_x[32];
  muse_fitq2_mlp_gu_swiglu_m1_impl<2>(a, tgid, tid, lane, sg, s_v, s_x);
}

kernel void k_muse_fitq2_t3p5_mlp_gu_swiglu_m1(
    constant MuseFitq2T3MlpSwigluArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_v[128];
  threadgroup half4 s_x[32];
  muse_fitq2_mlp_gu_swiglu_m1_impl<3>(a, tgid, tid, lane, sg, s_v, s_x);
}

// 4b. M = 2..32 Direct-L1 Fused t3 / t3p5 MLP (Grid = (H/128, ceil(M/16), 1), Block = 256)
//     Hoisted 8 acc/SG (0 spills), NO s_wraw staging -> 13.19 KiB TG SRAM (2 TGs/core!),
//     only 2 threadgroup_barriers per K_SUPER=128.
template <int CODE_ID>
inline void muse_fitq2_mlp_gu_swiglu_prep_x_m16_impl(
    constant MuseFitq2T3MlpSwigluArgs& a,
    uint3 tgid, uint tid, uint lane, uint sg,
    threadgroup uint4* s_tg) {
  constexpr uint kTW = (CODE_ID == 3) ? 28u : 24u;
  constexpr ulong kSupU32 = ulong(kTW) * 8ul;
  constexpr float kBias = (CODE_ID == 3) ? 0.0f : (128.0f - (32347.0f / 256.0f));
  constexpr float kXScale = 8.0f;
  constexpr float kXInvScale = 0.125f;
  const int blk = int(tgid.x);
  const int m_base = int(tgid.y) * 16;
  if ((blk << 7) >= a.H || m_base >= a.M) return;

  // sX[16][132] (264 u4 = 4224B) + sW[8][16][36] (576 u4 = 9216B) + sRowYsum[16] (4 u4 = 64B)
  // Total = 844 u4 = 13,504 B (13.19 KiB -> 2 TGs/core!).
  threadgroup half*  sX = (threadgroup half*)(s_tg);
  threadgroup half*  sW_base = (threadgroup half*)(s_tg + 264u);
  threadgroup half*  sW_sg = (threadgroup half*)(s_tg + 264u + sg * 72u);
  threadgroup float* sRowYsum = (threadgroup float*)(s_tg + 840u);

  const int m_rem = min(16, a.M - m_base);
  const int n_ksup = a.K_pad >> 7;
  const int tr = (blk << 3) + int(sg);
  const ulong row_stride_u32 = ulong(a.K_pad >> 4) * ulong(kTW);
  device const uint* tp_g = a.tiles_g + ulong(tr) * row_stride_u32;
  device const uint* tp_u = a.tiles_u + ulong(tr) * row_stride_u32;

  if (CODE_ID != 3 && tid < 128u && (tid & 7u) == 0u) sRowYsum[tid >> 3u] = 0.0f;
  const uint l16 = lane & 15u;
  const uint lhi = lane >> 4u;
  uint i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
  muse_fitq2_row_window_params<CODE_ID>(l16, i0, i1, i2, bo0);

  simdgroup_float8x8 cg00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 cg01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 cg10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 cg11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 cu00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 cu01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 cu10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 cu11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (int ks = 0; ks < n_ksup; ++ks) {
    const int gk = ks << 7;
    if (tid < 128u) {
      const int xr = int(tid >> 3u);
      const int xc = int((tid & 7u) << 4u);
      const float2 ds = (xr < m_rem)
          ? a.x_ds[ulong(m_base + xr) * ulong(n_ksup) + ulong(ks)]
          : float2(0.0f, 0.0f);
      if (CODE_ID != 3 && CODE_ID != 4 && xc == 0 && xr < m_rem) sRowYsum[xr] += ds.y;
      const half sc_x = half(ds.x * kXScale);
      const uint4 xv = (xr < m_rem)
          ? *((device const uint4*)(a.x_q8 + ulong(m_base + xr) * ulong(a.K_pad) + ulong(gk + xc)))
          : uint4(0u);
      threadgroup half4* dx = (threadgroup half4*)(sX + xr * 132 + xc);
      dx[0] = half4(as_type<char4>(xv.x)) * sc_x;
      dx[1] = half4(as_type<char4>(xv.y)) * sc_x;
      dx[2] = half4(as_type<char4>(xv.z)) * sc_x;
      dx[3] = half4(as_type<char4>(xv.w)) * sc_x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint* kg_ptr = tp_g + ulong(ks) * kSupU32;
    device const uint* ku_ptr = tp_u + ulong(ks) * kSupU32;
#pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
      const uint tile_idx = uint(sp << 1) + lhi;
      const int k_off = sp << 5;

      // Gate tile pair
      muse_fitq2_decode_row16_dev_h4<CODE_ID>(
          kg_ptr + ulong(tile_idx) * ulong(kTW), l16, i0, i1, i2, bo0,
          (threadgroup half4*)(sW_sg + int(l16) * 36 + int(lhi << 4u)));
      simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (int k0 = 0; k0 < 32; k0 += 8) {
        simdgroup_half8x8 fa0, fa1, fb0, fb1;
        simdgroup_load(fa0, sX + 0 * 132 + k_off + k0, 132, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + 8 * 132 + k_off + k0, 132, ulong2(0, 0), false);
        simdgroup_load(fb0, sW_sg + 0 * 36 + k0, 36, ulong2(0, 0), true);
        simdgroup_load(fb1, sW_sg + 8 * 36 + k0, 36, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(cg00, fa0, fb0, cg00);
        simdgroup_multiply_accumulate(cg01, fa0, fb1, cg01);
        simdgroup_multiply_accumulate(cg10, fa1, fb0, cg10);
        simdgroup_multiply_accumulate(cg11, fa1, fb1, cg11);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      // Up tile pair (reuses sX already hot in TG SRAM)
      muse_fitq2_decode_row16_dev_h4<CODE_ID>(
          ku_ptr + ulong(tile_idx) * ulong(kTW), l16, i0, i1, i2, bo0,
          (threadgroup half4*)(sW_sg + int(l16) * 36 + int(lhi << 4u)));
      simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (int k0 = 0; k0 < 32; k0 += 8) {
        simdgroup_half8x8 fa0, fa1, fb0, fb1;
        simdgroup_load(fa0, sX + 0 * 132 + k_off + k0, 132, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + 8 * 132 + k_off + k0, 132, ulong2(0, 0), false);
        simdgroup_load(fb0, sW_sg + 0 * 36 + k0, 36, ulong2(0, 0), true);
        simdgroup_load(fb1, sW_sg + 8 * 36 + k0, 36, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(cu00, fa0, fb0, cu00);
        simdgroup_multiply_accumulate(cu01, fa0, fb1, cu01);
        simdgroup_multiply_accumulate(cu10, fa1, fb0, cu10);
        simdgroup_multiply_accumulate(cu11, fa1, fb1, cu11);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ks + 1 < n_ksup) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Single end-of-K-loop epilogue: compute SwiGLU*sgn in registers, then reuse sW_base as sH[16][128].
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* sc = (threadgroup float*)sW_sg;
  simdgroup_store(cg00, sc, 16, ulong2(0, 0), false);
  simdgroup_store(cg01, sc + 8, 16, ulong2(0, 0), false);
  simdgroup_store(cg10, sc + 8 * 16, 16, ulong2(0, 0), false);
  simdgroup_store(cg11, sc + 8 * 16 + 8, 16, ulong2(0, 0), false);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  float gv[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int e = int(lane) + j * 32;
    gv[j] = (CODE_ID == 3)
        ? (sc[e] * kXInvScale)
        : fma(kBias, sRowYsum[e >> 4], sc[e] * kXInvScale);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_store(cu00, sc, 16, ulong2(0, 0), false);
  simdgroup_store(cu01, sc + 8, 16, ulong2(0, 0), false);
  simdgroup_store(cu10, sc + 8 * 16, 16, ulong2(0, 0), false);
  simdgroup_store(cu11, sc + 8 * 16 + 8, 16, ulong2(0, 0), false);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  float out_v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int e = int(lane) + j * 32;
    const int col = (blk << 7) + int(sg << 4u) + (e & 15);
    const float uv = (CODE_ID == 3)
        ? (sc[e] * kXInvScale)
        : fma(kBias, sRowYsum[e >> 4], sc[e] * kXInvScale);
    const float val = muse_silu(a.s_eff_g[col] * gv[j]) * (a.s_eff_u[col] * uv);
    const float sgn = (a.suh_bits_dn != nullptr) ? muse_exl3_sign_at(a.suh_bits_dn, col) : 1.0f;
    out_v[j] = val * sgn;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float* sH = (threadgroup float*)sW_base;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int e = int(lane) + j * 32;
    sH[((e >> 4) << 7) + int(sg << 4u) + (e & 15)] = out_v[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int n_hblk = a.H >> 7;
  for (int pass = 0; pass < 2; ++pass) {
    const int r = int(sg) + (pass << 3);
    const int gm = m_base + r;
    if (gm < a.M) {
      float4 v = *((threadgroup const float4*)(sH + (r << 7) + int(lane << 2u)));
      if (a.suh_bits_dn != nullptr) muse_exl3_fwht128_simd32(v, lane);
      muse_fitq2_quant_store_simd32(v, a.x_q8_dn, a.x_ds_dn, gm, blk, a.H, n_hblk, lane);
    }
  }
}

kernel void k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m16(
    constant MuseFitq2T3MlpSwigluArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint4 s_tg[844];
  muse_fitq2_mlp_gu_swiglu_prep_x_m16_impl<2>(a, tgid, tid, lane, sg, s_tg);
}

kernel void k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x_m16(
    constant MuseFitq2T3MlpSwigluArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint4 s_tg[844];
  muse_fitq2_mlp_gu_swiglu_prep_x_m16_impl<3>(a, tgid, tid, lane, sg, s_tg);
}

// ---------------------------------------------------------------------------
// 5. Split-K Partial Reduction + s_eff Row Scaling
//    Grid: (ceil(N / 256), M, 1), Block: 256
// ---------------------------------------------------------------------------
struct MuseFitq2ReduceSplitKArgs {
  device const float* partials;
  device const float* s_eff;
  device float*       y_out;
  int                 M;
  int                 N;
  int                 dst_col_off;
  int                 dst_stride;
  int                 k_splits;
  int                 add_mode;
};

kernel void k_muse_fitq2_reduce_splitk(
    constant MuseFitq2ReduceSplitKArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int n = int(tgid.x) * 256 + int(tid);
  const int m = int(tgid.y);
  if (m >= a.M || n >= a.N) return;
  const ulong mn = ulong(a.M) * ulong(a.N);
  const ulong src_idx = ulong(m) * ulong(a.N) + ulong(n);
  float sum = 0.0f;
  for (int s = 0; s < a.k_splits; ++s) {
    sum += a.partials[ulong(s) * mn + src_idx];
  }
  const float val = sum * a.s_eff[n];
  const ulong dst_idx = ulong(m) * ulong(a.dst_stride) + ulong(a.dst_col_off + n);
  if (a.add_mode != 0) a.y_out[dst_idx] += val;
  else a.y_out[dst_idx] = val;
}

// ---------------------------------------------------------------------------
// 5b. Apple7-9 (M1-M4, Metal 3.1+) simdgroup_half8x8 -> float8x8 Tiled FITQ2 GEMM
//     Zero-DRAM-roundtrip threadgroup sX + sW, exact FP32 accumulation across all
//     K_SUPER=128 blocks, full code_id 0/1/2/3 + Split-K (tgid.z) support.
//     - m8 / m16:   4-SG (Block=128) private sW_sg[16][36] (simdgroup_barrier only
//                   inside K_SUPER=128; 6.7 / 8.9 KiB TG SRAM -> 3-4 TGs/core).
//     - m32 / m64:  4-SG (Block=128, 2m x 2n) shared BK=32 (6.9 / 9.2 KiB TG SRAM
//                   -> 3-4 TGs/core; 2x4 / 4x4 float8x8 accs/SG).
//     - m128x64:    8-SG (Block=256, 4m x 2n) shared BK=32 (14.0 KiB TG SRAM
//                   -> 2 TGs/core; 4x4 float8x8 accs/SG).
// ---------------------------------------------------------------------------
template <int kTileM, int CODE_ID>
inline void muse_fitq2_sg_privw_body(
    constant MuseFitq2WmmaArgs& a,
    uint3 tgid, uint3 grid, uint tid, uint lane, uint sg,
    threadgroup half* sX,
    threadgroup half* sW_sg,
    threadgroup float* sRowYsum) {
  constexpr uint kTW = (CODE_ID == 0) ? 16u : ((CODE_ID == 1) ? 20u : ((CODE_ID == 2) ? 24u : ((CODE_ID == 3) ? 28u : 12u)));
  constexpr ulong kSupU32 = ulong(kTW) * 8ul;
  constexpr float kBias = (CODE_ID == 3 || CODE_ID == 4) ? 0.0f : (128.0f - (32347.0f / 256.0f));
  constexpr float kXScale = 8.0f;
  constexpr float kXInvScale = 0.125f;
  constexpr int kAccM = kTileM >> 3;  // 1 (m8) or 2 (m16)
  constexpr int kSXStride = 132;
  constexpr int kSWStride = 36;

  const int m_base = int(tgid.y) * kTileM;
  if (m_base >= a.M) return;

  const int tiles_r = (a.N + 15) >> 4;
  const int tr = (int(tgid.x) << 2) + int(sg);
  const bool has_row = (tr < tiles_r);
  const ulong row_stride_u32 = ulong(a.K_pad >> 4) * ulong(kTW);
  device const uint* row_tiles = has_row ? (a.tiles + ulong(tr) * row_stride_u32) : nullptr;
  const int m_rem = min(kTileM, a.M - m_base);
  const int n_ksup = a.K_pad >> 7;
  const int k_splits = int(grid.z);
  const int split_id = int(tgid.z);
  const int ks_beg = (k_splits > 1) ? ((n_ksup * split_id) / k_splits) : 0;
  const int ks_end = (k_splits > 1) ? ((n_ksup * (split_id + 1)) / k_splits) : n_ksup;
  const uint l16 = lane & 15u;
  const uint lhi = lane >> 4u;

  if (CODE_ID != 3 && CODE_ID != 4 && int(tid) < kTileM) sRowYsum[tid] = 0.0f;
  uint i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
  muse_fitq2_row_window_params<CODE_ID>(l16, i0, i1, i2, bo0);

  simdgroup_float8x8 c[kAccM][2];
#pragma unroll
  for (int i = 0; i < kAccM; ++i) {
    c[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    c[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  constexpr int kXChunks = kTileM * 8;
  for (int ks = ks_beg; ks < ks_end; ++ks) {
    const int gk = ks << 7;
    if (CODE_ID != 3 && CODE_ID != 4 && int(tid) < kTileM && int(tid) < m_rem) {
      sRowYsum[tid] += a.x_ds[ulong(m_base + int(tid)) * ulong(n_ksup) + ulong(ks)].y;
    }
    for (int idx = int(tid); idx < kXChunks; idx += 128) {
      const int xr = idx >> 3;
      const int xc = (idx & 7) << 4;
      threadgroup half4* dx = (threadgroup half4*)(sX + xr * kSXStride + xc);
      if (xr < m_rem) {
        const half sc_x = half(a.x_ds[ulong(m_base + xr) * ulong(n_ksup) + ulong(ks)].x * kXScale);
        const uint4 xv = *((device const uint4*)(a.x_q8 + ulong(m_base + xr) * ulong(a.K_pad) + ulong(gk + xc)));
        dx[0] = half4(as_type<char4>(xv.x)) * sc_x;
        dx[1] = half4(as_type<char4>(xv.y)) * sc_x;
        dx[2] = half4(as_type<char4>(xv.z)) * sc_x;
        dx[3] = half4(as_type<char4>(xv.w)) * sc_x;
      } else {
        dx[0] = half4(0.0h); dx[1] = half4(0.0h); dx[2] = half4(0.0h); dx[3] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_row) {
      device const uint* ksup_ptr = row_tiles + ulong(ks) * kSupU32;
#pragma unroll
      for (int sp = 0; sp < 4; ++sp) {
        const uint tile_idx = uint(sp << 1) + lhi;
        muse_fitq2_decode_row16_dev_h4<CODE_ID>(
            ksup_ptr + ulong(tile_idx) * ulong(kTW), l16, i0, i1, i2, bo0,
            (threadgroup half4*)(sW_sg + int(l16) * kSWStride + int(lhi << 4u)));
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const int k_off = sp << 5;
#pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 8) {
          simdgroup_half8x8 fb0, fb1;
          simdgroup_load(fb0, sW_sg + 0 * kSWStride + k0, kSWStride, ulong2(0, 0), true);
          simdgroup_load(fb1, sW_sg + 8 * kSWStride + k0, kSWStride, ulong2(0, 0), true);
#pragma unroll
          for (int i = 0; i < kAccM; ++i) {
            simdgroup_half8x8 fa;
            simdgroup_load(fa, sX + (i * 8) * kSXStride + k_off + k0, kSXStride, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(c[i][0], fa, fb0, c[i][0]);
            simdgroup_multiply_accumulate(c[i][1], fa, fb1, c[i][1]);
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (ks + 1 < ks_end) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (CODE_ID != 3 && CODE_ID != 4) threadgroup_barrier(mem_flags::mem_threadgroup);
  if (has_row) {
    threadgroup float* sc = (threadgroup float*)sW_sg;
    simdgroup_store(c[0][0], sc, 16, ulong2(0, 0), false);
    simdgroup_store(c[0][1], sc + 8, 16, ulong2(0, 0), false);
    if (kAccM > 1) {
      simdgroup_store(c[1][0], sc + 8 * 16, 16, ulong2(0, 0), false);
      simdgroup_store(c[1][1], sc + 8 * 16 + 8, 16, ulong2(0, 0), false);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_splitk = (k_splits > 1);
    const ulong split_base = is_splitk ? (ulong(split_id) * ulong(a.M) * ulong(a.N)) : 0ul;
    constexpr int kElems = kTileM * 16;
    for (int e = int(lane); e < kElems; e += 32) {
      const int mr = e >> 4;
      const int nc = e & 15;
      const int out_n = (tr << 4) + nc;
      if (mr < m_rem && out_n < a.N) {
        const float v_raw = (CODE_ID == 3 || CODE_ID == 4)
            ? (sc[e] * kXInvScale)
            : fma(kBias, sRowYsum[mr], sc[e] * kXInvScale);
        if (is_splitk) {
          a.y_out[split_base + ulong(m_base + mr) * ulong(a.N) + ulong(out_n)] = v_raw;
        } else {
          const float val = a.s_eff[out_n] * v_raw;
          const ulong idx = ulong(m_base + mr) * ulong(a.dst_stride) + ulong(a.dst_col_off + out_n);
          if (a.add_mode != 0) a.y_out[idx] += val;
          else a.y_out[idx] = val;
        }
      }
    }
  }
}

template <int kTileM, int kSgsM, int kSgsN, int CODE_ID>
inline void muse_fitq2_sg_bk32_body(
    constant MuseFitq2WmmaArgs& a,
    uint3 tgid, uint3 grid, uint tid, uint sg,
    threadgroup half* sX,
    threadgroup half* sW,
    threadgroup half* sScX,
    threadgroup float* sRowYsum,
    threadgroup float* sC) {
  constexpr int kTileN = 64;
  constexpr int kSgs = kSgsM * kSgsN;
  constexpr int kThreads = kSgs * 32;
  constexpr int kStride = 36;
  constexpr int kSgM = kTileM / kSgsM;
  constexpr int kSgN = kTileN / kSgsN;
  constexpr int kAccM = kSgM >> 3;
  constexpr int kAccN = kSgN >> 3;
  constexpr uint kTW = (CODE_ID == 0) ? 16u : ((CODE_ID == 1) ? 20u : ((CODE_ID == 2) ? 24u : ((CODE_ID == 3) ? 28u : 12u)));
  constexpr ulong kSupU32 = ulong(kTW) * 8ul;
  constexpr float kBias = (CODE_ID == 3 || CODE_ID == 4) ? 0.0f : (128.0f - (32347.0f / 256.0f));
  constexpr float kXScale = 8.0f;
  constexpr float kXInvScale = 0.125f;

  const int m_base = int(tgid.y) * kTileM;
  const int n_base = int(tgid.x) * kTileN;
  if (m_base >= a.M || n_base >= a.N) return;

  const int m_rem = min(kTileM, a.M - m_base);
  const int n_rem = min(kTileN, a.N - n_base);
  const bool full_m = (m_rem == kTileM);
  const bool full_n = (n_rem == kTileN);
  const int n_ksup = a.K_pad >> 7;
  const int k_splits = int(grid.z);
  const int split_id = int(tgid.z);
  const int ks_beg = (k_splits > 1) ? ((n_ksup * split_id) / k_splits) : 0;
  const int ks_end = (k_splits > 1) ? ((n_ksup * (split_id + 1)) / k_splits) : n_ksup;
  const ulong row_stride_u32 = ulong(a.K_pad >> 4) * ulong(kTW);
  const int n_tr_base = n_base >> 4;

  if (CODE_ID != 3 && CODE_ID != 4 && int(tid) < kTileM) sRowYsum[tid] = 0.0f;
  const uint r = tid & 15u;
  uint i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
  muse_fitq2_row_window_params<CODE_ID>(r, i0, i1, i2, bo0);

  const int sg_m = int(sg) / kSgsN;
  const int sg_n = int(sg) % kSgsN;
  const int wm = sg_m * kSgM;
  const int wn = sg_n * kSgN;

  simdgroup_float8x8 acc[kAccM][kAccN];
#pragma unroll
  for (int i = 0; i < kAccM; ++i) {
#pragma unroll
    for (int j = 0; j < kAccN; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  constexpr int kTotalXChunks = kTileM * 2;
  constexpr int kTotalWTileRows = 4 * 2 * 16;  // 128

  for (int ks = ks_beg; ks < ks_end; ++ks) {
    if (int(tid) < kTileM) {
      const float2 ds = (full_m || int(tid) < m_rem)
          ? a.x_ds[ulong(m_base + int(tid)) * ulong(n_ksup) + ulong(ks)]
          : float2(0.0f);
      sScX[tid] = half(ds.x * kXScale);
      if (CODE_ID != 3 && CODE_ID != 4) sRowYsum[tid] += ds.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int gk_sup = ks << 7;
#pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
      const int k_sp = sp << 5;
      for (int idx = int(tid); idx < kTotalXChunks; idx += kThreads) {
        const int mr = idx >> 1;
        const int mc = (idx & 1) << 4;
        threadgroup half4* dx = (threadgroup half4*)(sX + mr * kStride + mc);
        if (full_m || mr < m_rem) {
          const half sc_x = sScX[mr];
          const uint4 xv = *((device const uint4*)(a.x_q8 + ulong(m_base + mr) * ulong(a.K_pad) + ulong(gk_sup + k_sp + mc)));
          dx[0] = half4(as_type<char4>(xv.x)) * sc_x;
          dx[1] = half4(as_type<char4>(xv.y)) * sc_x;
          dx[2] = half4(as_type<char4>(xv.z)) * sc_x;
          dx[3] = half4(as_type<char4>(xv.w)) * sc_x;
        } else {
          dx[0] = half4(0.0h); dx[1] = half4(0.0h); dx[2] = half4(0.0h); dx[3] = half4(0.0h);
        }
      }
      const int tk_base = sp << 1;
      for (int idx = int(tid); idx < kTotalWTileRows; idx += kThreads) {
        const int tl = idx >> 4;
        const int tr_l = tl >> 1;
        const int tk_l = tl & 1;
        const int local_row = (tr_l << 4) + int(r);
        threadgroup half4* dw = (threadgroup half4*)(sW + local_row * kStride + (tk_l << 4));
        if (full_n || local_row < n_rem) {
          device const uint* tw = a.tiles + ulong(n_tr_base + tr_l) * row_stride_u32 +
                                  ulong(ks) * kSupU32 + ulong(tk_base + tk_l) * ulong(kTW);
          muse_fitq2_decode_row16_dev_h4<CODE_ID>(tw, r, i0, i1, i2, bo0, dw);
        } else {
          dw[0] = half4(0.0h); dw[1] = half4(0.0h); dw[2] = half4(0.0h); dw[3] = half4(0.0h);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (int k0 = 0; k0 < 32; k0 += 8) {
        simdgroup_half8x8 fa[kAccM];
#pragma unroll
        for (int i = 0; i < kAccM; ++i) {
          simdgroup_load(fa[i], sX + (wm + i * 8) * kStride + k0, kStride, ulong2(0, 0), false);
        }
#pragma unroll
        for (int j = 0; j < kAccN; ++j) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, sW + (wn + j * 8) * kStride + k0, kStride, ulong2(0, 0), true);
#pragma unroll
          for (int i = 0; i < kAccM; ++i) {
            simdgroup_multiply_accumulate(acc[i][j], fa[i], fb, acc[i][j]);
          }
        }
      }
      if (sp + 1 < 4 || ks + 1 < ks_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool is_splitk = (k_splits > 1);
  const ulong split_base = is_splitk ? (ulong(split_id) * ulong(a.M) * ulong(a.N)) : 0ul;
  for (int pass_m = 0; pass_m < kSgsM; ++pass_m) {
    if (sg_m == pass_m) {
#pragma unroll
      for (int i = 0; i < kAccM; ++i) {
#pragma unroll
        for (int j = 0; j < kAccN; ++j) {
          simdgroup_store(acc[i][j], sC + (i * 8) * kTileN + wn + j * 8, kTileN, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int m_off = pass_m * kSgM;
    for (int idx = int(tid); idx < kSgM * kTileN; idx += kThreads) {
      const int lm = m_off + (idx / kTileN);
      const int ln = idx % kTileN;
      const int gm = m_base + lm;
      const int gn = n_base + ln;
      if (gm < a.M && gn < a.N) {
        const float v_raw = (CODE_ID == 3 || CODE_ID == 4)
            ? (sC[idx] * kXInvScale)
            : fma(kBias, sRowYsum[lm], sC[idx] * kXInvScale);
        if (is_splitk) {
          a.y_out[split_base + ulong(gm) * ulong(a.N) + ulong(gn)] = v_raw;
        } else {
          const float val = a.s_eff[gn] * v_raw;
          const ulong dst_idx = ulong(gm) * ulong(a.dst_stride) + ulong(a.dst_col_off + gn);
          if (a.add_mode != 0) a.y_out[dst_idx] += val;
          else a.y_out[dst_idx] = val;
        }
      }
    }
    if (pass_m + 1 < kSgsM) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define ANNUL_METAL_FITQ2_SG_PRIVW(NAME, KM) \
  kernel void NAME( \
      constant MuseFitq2WmmaArgs& a [[buffer(0)]], \
      uint3 tgid [[threadgroup_position_in_grid]], \
      uint3 grid [[threadgroups_per_grid]], \
      uint  tid  [[thread_index_in_threadgroup]], \
      uint  lane [[thread_index_in_simdgroup]], \
      uint  sg   [[simdgroup_index_in_threadgroup]]) { \
    threadgroup half sX[KM * 132]; \
    threadgroup half sW[4 * 16 * 36]; \
    threadgroup float sRowYsum[KM]; \
    threadgroup half* sW_sg = sW + sg * (16u * 36u); \
    if (a.code_id == 2) { \
      muse_fitq2_sg_privw_body<KM, 2>(a, tgid, grid, tid, lane, sg, sX, sW_sg, sRowYsum); \
    } else if (a.code_id == 0) { \
      muse_fitq2_sg_privw_body<KM, 0>(a, tgid, grid, tid, lane, sg, sX, sW_sg, sRowYsum); \
    } else if (a.code_id == 1) { \
      muse_fitq2_sg_privw_body<KM, 1>(a, tgid, grid, tid, lane, sg, sX, sW_sg, sRowYsum); \
    } else if (a.code_id == 3) { \
      muse_fitq2_sg_privw_body<KM, 3>(a, tgid, grid, tid, lane, sg, sX, sW_sg, sRowYsum); \
    } else { \
      muse_fitq2_sg_privw_body<KM, 4>(a, tgid, grid, tid, lane, sg, sX, sW_sg, sRowYsum); \
    } \
  }

#define ANNUL_METAL_FITQ2_SG_BK32(NAME, KM, SM, SN, BUF_U32) \
  kernel void NAME( \
      constant MuseFitq2WmmaArgs& a [[buffer(0)]], \
      uint3 tgid [[threadgroup_position_in_grid]], \
      uint3 grid [[threadgroups_per_grid]], \
      uint  tid  [[thread_index_in_threadgroup]], \
      uint  sg   [[simdgroup_index_in_threadgroup]]) { \
    threadgroup uint s_buf[BUF_U32]; \
    threadgroup half sScX[KM]; \
    threadgroup float sRowYsum[KM]; \
    threadgroup half* sX = (threadgroup half*)s_buf; \
    threadgroup half* sW = sX + KM * 36; \
    threadgroup float* sC = (threadgroup float*)s_buf; \
    if (a.code_id == 2) { \
      muse_fitq2_sg_bk32_body<KM, SM, SN, 2>(a, tgid, grid, tid, sg, sX, sW, sScX, sRowYsum, sC); \
    } else if (a.code_id == 0) { \
      muse_fitq2_sg_bk32_body<KM, SM, SN, 0>(a, tgid, grid, tid, sg, sX, sW, sScX, sRowYsum, sC); \
    } else if (a.code_id == 1) { \
      muse_fitq2_sg_bk32_body<KM, SM, SN, 1>(a, tgid, grid, tid, sg, sX, sW, sScX, sRowYsum, sC); \
    } else if (a.code_id == 3) { \
      muse_fitq2_sg_bk32_body<KM, SM, SN, 3>(a, tgid, grid, tid, sg, sX, sW, sScX, sRowYsum, sC); \
    } else { \
      muse_fitq2_sg_bk32_body<KM, SM, SN, 4>(a, tgid, grid, tid, sg, sX, sW, sScX, sRowYsum, sC); \
    } \
  }

ANNUL_METAL_FITQ2_SG_PRIVW(k_muse_fitq2_sg_tg_m8, 8)
ANNUL_METAL_FITQ2_SG_PRIVW(k_muse_fitq2_sg_tg_m16, 16)
ANNUL_METAL_FITQ2_SG_BK32(k_muse_fitq2_sg_tg_m32, 32, 2, 2, 1728)
ANNUL_METAL_FITQ2_SG_BK32(k_muse_fitq2_sg_tg_m64, 64, 2, 2, 2304)
ANNUL_METAL_FITQ2_SG_BK32(k_muse_fitq2_sg_tg_m128x64, 128, 4, 2, 3456)
#undef ANNUL_METAL_FITQ2_SG_PRIVW
#undef ANNUL_METAL_FITQ2_SG_BK32

// ---------------------------------------------------------------------------
// 6. Apple10 (M5) Metal 4.1 MPP Hardware INT8 Neural Accelerator GEMM
//    Zero-DRAM-roundtrip threadgroup sW[kTileN][128] + sX[kTileM][128],
//    exact int8_t x int8_t -> int32_t per K_SUPER=128 with FP32 scale accum.
// ---------------------------------------------------------------------------
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 410 && defined(__HAVE_TENSOR_MULTIPLANE__)
template <int kTileM, int kTileN, int kSgs, int CODE_ID>
inline void muse_fitq2_mpp_i8_tg_body(
    constant MuseFitq2WmmaArgs& a, uint3 tgid, uint tid,
    threadgroup int8_t* sX, threadgroup int8_t* sW, threadgroup float* sDx, threadgroup float* sYsum) {
  using namespace mpp::tensor_ops;
  constexpr int kThreads = kSgs * 32;
  constexpr int kWTiles = kTileN >> 4;
  const int m_base = int(tgid.y) * kTileM;
  const int n_base = int(tgid.x) * kTileN;
  if (m_base >= a.M || n_base >= a.N) return;

  constexpr uint kTW = (CODE_ID == 0) ? 16u : ((CODE_ID == 1) ? 20u : ((CODE_ID == 2) ? 24u : ((CODE_ID == 3) ? 28u : 12u)));
  constexpr ulong kSupU32 = ulong(kTW) * 8ul;
  constexpr float kBias = (CODE_ID == 3 || CODE_ID == 4) ? 0.0f : (128.0f - (32347.0f / 256.0f));
  const int n_ksup = a.K_pad >> 7;
  const ulong row_stride_u32 = ulong(a.K_pad >> 4) * ulong(kTW);
  const int m_rem = min(kTileM, a.M - m_base);
  const int n_rem = min(kTileN, a.N - n_base);
  const bool full_m = (m_rem == kTileM);
  const bool full_n = (n_rem == kTileN);
  const uint r = tid & 15u;
  const uint S = (tid >> 4u) & 7u;  // 0..7
  const uint sg_pair = tid >> 7u;   // 0 (kSgs=4) or 0..1 (kSgs=8)
  uint i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
  muse_fitq2_row_window_params<CODE_ID>(r, i0, i1, i2, bo0);

  if (int(tid) < kTileM) sYsum[tid] = 0.0f;

  auto tA = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
      sX, dextents<int32_t, 2>(128, kTileM));
  auto tB = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
      sW, dextents<int32_t, 2>(128, kTileN));
  constexpr auto desc = matmul2d_descriptor(
      kTileM, kTileN, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<kSgs>> op;
  auto c_probe = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
  constexpr uint16_t kRawCap = uint16_t((kTileM * kTileN) / kThreads);
  constexpr uint16_t kCap = (kRawCap < 8u) ? 8u : kRawCap;
  const uint16_t cap = c_probe.get_capacity();
  float acc[kCap];
  int16_t m_idx[kCap];
#pragma unroll
  for (uint16_t i = 0u; i < kCap; ++i) {
    acc[i] = 0.0f;
    m_idx[i] = (i < cap && c_probe.is_valid_element(i))
                   ? int16_t(c_probe.get_multidimensional_index(i)[1])
                   : int16_t(-1);
  }

  const int n_tr_base = n_base >> 4;
  constexpr int kWStep = kThreads / 128;  // 1 (4sg) or 2 (8sg)
  for (int ks = 0; ks < n_ksup; ++ks) {
    if (int(tid) < kTileM) {
      const float2 ds = (full_m || int(tid) < m_rem)
          ? a.x_ds[ulong(m_base + int(tid)) * ulong(n_ksup) + ulong(ks)]
          : float2(0.0f);
      sDx[tid] = ds.x;
      if (CODE_ID != 3 && CODE_ID != 4) sYsum[tid] += ds.y;
    }
    const int gk = ks << 7;
    if (full_m) {
      for (int idx = int(tid); idx < kTileM * 8; idx += kThreads) {
        const int mr = idx >> 3;
        const int col = (idx & 7) << 4;
        *((threadgroup uint4*)(sX + mr * 128 + col)) =
            *((device const uint4*)(a.x_q8 + ulong(m_base + mr) * ulong(a.K_pad) + ulong(gk + col)));
      }
    } else {
      for (int idx = int(tid); idx < kTileM * 8; idx += kThreads) {
        const int mr = idx >> 3;
        const int col = (idx & 7) << 4;
        const uint4 xv = (mr < m_rem)
            ? *((device const uint4*)(a.x_q8 + ulong(m_base + mr) * ulong(a.K_pad) + ulong(gk + col)))
            : uint4(0u);
        *((threadgroup uint4*)(sX + mr * 128 + col)) = xv;
      }
    }
#pragma unroll
    for (int tr_l = int(sg_pair); tr_l < kWTiles; tr_l += kWStep) {
      const int local_row = (tr_l << 4) + int(r);
      const int tr = n_tr_base + tr_l;
      uint4 wv = uint4(0u);
      if (full_n || local_row < n_rem) {
        device const uint* tw = a.tiles + ulong(tr) * row_stride_u32 + ulong(ks) * kSupU32 + ulong(S) * ulong(kTW);
        uint b0, b1, b2, b3;
        muse_fitq2_decode_row16_dev_u32<CODE_ID>(tw, r, i0, i1, i2, bo0, b0, b1, b2, b3);
        wv = uint4(b0, b1, b2, b3);
      }
      *((threadgroup uint4*)(sW + local_row * 128 + int(S << 4u))) = wv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tA, tB, c_probe);
#pragma unroll
    for (uint16_t i = 0u; i < kCap; ++i) {
      if (m_idx[i] >= 0) acc[i] = fma(float(c_probe[i]), sDx[m_idx[i]], acc[i]);
    }
    if (ks + 1 < n_ksup) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint16_t cap_out = c_probe.get_capacity();
#pragma unroll
  for (uint16_t i = 0u; i < kCap; ++i) {
    if (i < cap_out && c_probe.is_valid_element(i)) {
      const auto ids = c_probe.get_multidimensional_index(i);
      const int gm = m_base + int(ids[1]);
      const int gn = n_base + int(ids[0]);
      if (gm < a.M && gn < a.N) {
        const float v_raw = (CODE_ID == 3 || CODE_ID == 4) ? acc[i] : fma(kBias, sYsum[ids[1]], acc[i]);
        const float val = a.s_eff[gn] * v_raw;
        const ulong dst_idx = ulong(gm) * ulong(a.dst_stride) + ulong(a.dst_col_off + gn);
        if (a.add_mode != 0) a.y_out[dst_idx] += val;
        else a.y_out[dst_idx] = val;
      }
    }
  }
}

#define ANNUL_METAL_FITQ2_MPP_TG(NAME, KM, KN, KSGS) \
  kernel void NAME( \
      constant MuseFitq2WmmaArgs& a [[buffer(0)]], \
      uint3 tgid [[threadgroup_position_in_grid]], \
      uint  tid  [[thread_index_in_threadgroup]]) { \
    threadgroup int8_t sX[(KM) * 128]; \
    threadgroup int8_t sW[(KN) * 128]; \
    threadgroup float sDx[KM]; \
    threadgroup float sYsum[KM]; \
    if (a.code_id == 2) { \
      muse_fitq2_mpp_i8_tg_body<KM, KN, KSGS, 2>(a, tgid, tid, sX, sW, sDx, sYsum); \
    } else if (a.code_id == 0) { \
      muse_fitq2_mpp_i8_tg_body<KM, KN, KSGS, 0>(a, tgid, tid, sX, sW, sDx, sYsum); \
    } else if (a.code_id == 1) { \
      muse_fitq2_mpp_i8_tg_body<KM, KN, KSGS, 1>(a, tgid, tid, sX, sW, sDx, sYsum); \
    } else if (a.code_id == 3) { \
      muse_fitq2_mpp_i8_tg_body<KM, KN, KSGS, 3>(a, tgid, tid, sX, sW, sDx, sYsum); \
    } else { \
      muse_fitq2_mpp_i8_tg_body<KM, KN, KSGS, 4>(a, tgid, tid, sX, sW, sDx, sYsum); \
    } \
  }

ANNUL_METAL_FITQ2_MPP_TG(k_muse_fitq2_mpp_i8_tg_m8, 8, 64, 4)
ANNUL_METAL_FITQ2_MPP_TG(k_muse_fitq2_mpp_i8_tg_m16, 16, 64, 4)
ANNUL_METAL_FITQ2_MPP_TG(k_muse_fitq2_mpp_i8_tg_m32, 32, 64, 4)
ANNUL_METAL_FITQ2_MPP_TG(k_muse_fitq2_mpp_i8_tg_m64, 64, 64, 8)
ANNUL_METAL_FITQ2_MPP_TG(k_muse_fitq2_mpp_i8_tg_m128x64, 128, 64, 8)
#undef ANNUL_METAL_FITQ2_MPP_TG
#endif

// ---------------------------------------------------------------------------
// 6. Muse Glimmer 1.5 Vision Tower Kernels
//    (ViT-G/14 + 2D Axial RoPE + 2x2 Pixel Shuffle + Adapter + Scatter)
//    Clean-room Apache-2.0 Metal port matching muse_vision_kernels.hpp ABI.
// ---------------------------------------------------------------------------

// Abramowitz & Stegun 7.1.26 erf approximation (max abs err ~1.4e-7 across [-10, 10]).
// Uses precise::exp so fast-math builds preserve exact GELU tail fidelity.
inline float muse_vis_erf_f32(float x) {
  const float ax = fabs(x);
  const float t = 1.0f / (1.0f + 0.3275911f * ax);
  const float poly =
      (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t -
         0.284496736f) * t + 0.254829592f) * t);
  const float r = 1.0f - poly * precise::exp(-ax * ax);
  return (x < 0.0f) ? -r : r;
}

inline float muse_vis_gelu_exact(float x) {
  if (x > 10.0f) return x;
  if (x < -10.0f) return 0.0f;
  return 0.5f * x * (1.0f + muse_vis_erf_f32(x * 0.70710678118654752440f));
}

inline float muse_vis_gelu_tanh(float x) {
  if (x > 10.0f) return x;
  if (x < -10.0f) return 0.0f;
  const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + precise::tanh(inner));
}

// Shared 256-thread LayerNorm reduction helper (8 simdgroups x 32 lanes).
inline void muse_vis_ln_stats256(
    float local_sum,
    float local_sq,
    int D,
    float eps,
    threadgroup float* s_sum,
    threadgroup float* s_sq,
    uint lane,
    uint sg,
    thread float& out_mean,
    thread float& out_inv_std) {
  local_sum = simd_sum(local_sum);
  local_sq = simd_sum(local_sq);
  if (lane == 0u) {
    s_sum[sg] = local_sum;
    s_sq[sg] = local_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float total_sum = simd_sum((lane < 8u) ? s_sum[lane] : 0.0f);
    const float total_sq = simd_sum((lane < 8u) ? s_sq[lane] : 0.0f);
    if (lane == 0u) {
      const float mean = total_sum / float(D);
      const float var = max(0.0f, total_sq / float(D) - mean * mean);
      s_sum[0] = mean;
      s_sq[0] = rsqrt(var + eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  out_mean = s_sum[0];
  out_inv_std = s_sq[0];
}

struct MuseVisBf16Wmma64Args {
  device const ushort* X_bf16;
  device const ushort* W_bf16;
  device const ushort* bias_bf16;
  device float*        out_f32;
  device ushort*       out_bf16;
  int                  M;
  int                  N;
  int                  K;
  int                  add_residual;
  int                  act_gelu;
};

// Shared 64x64 tile epilogue: stores each simdgroup's 32x32 FP32 accumulator
// tile through sC[32][32], applying optional bias, exact GELU, residual add,
// and direct BF16 output.
inline void muse_vis_gemm_epilogue64(
    constant MuseVisBf16Wmma64Args& a,
    thread simdgroup_float8x8 (&acc)[4][4],
    threadgroup float (&sC)[32][32],
    int tile_m,
    int tile_n,
    uint tid,
    uint sg) {
  for (uint owner = 0u; owner < 4u; ++owner) {
    if (sg == owner) {
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
          simdgroup_store(acc[i][j], &sC[i * 8][j * 8], 32, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int om_base = tile_m + int(owner >> 1u) * 32;
    const int on_base = tile_n + int(owner & 1u) * 32;
    for (int idx = int(tid); idx < 1024; idx += 128) {
      const int lm = idx >> 5;
      const int ln = idx & 31;
      const int out_m = om_base + lm;
      const int out_n = on_base + ln;
      if (out_m < a.M && out_n < a.N) {
        const float bv = (a.bias_bf16 != nullptr) ? bf16_to_f32(a.bias_bf16[out_n]) : 0.0f;
        float v = sC[lm][ln] + bv;
        if (a.act_gelu == 1) v = muse_vis_gelu_exact(v);
        else if (a.act_gelu == 2) v = muse_vis_gelu_tanh(v);
        const ulong out_i = ulong(out_m) * ulong(a.N) + ulong(out_n);
        if (a.out_f32 != nullptr) {
          const float res = (a.add_residual != 0) ? (a.out_f32[out_i] + v) : v;
          a.out_f32[out_i] = res;
          if (a.out_bf16 != nullptr) a.out_bf16[out_i] = f32_to_bf16(res);
        } else if (a.out_bf16 != nullptr) {
          a.out_bf16[out_i] = f32_to_bf16(v);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 1. BF16xBF16 -> FP32 simdgroup_matrix 64x64 GEMM (arbitrary K, tail-safe M/N/K).
//    Uses simdgroup_bfloat8x8 when __HAVE_BFLOAT__ is available (MSL 3.1+, Apple7-10)
//    so full 8-bit BF16 exponent range is preserved with zero FP16 overflow/underflow
//    and half the threadgroup SRAM of FP32 (14.3 KiB total). Falls back to exact
//    simdgroup_float8x8 if __HAVE_BFLOAT__ is unavailable.
//    Grid: (ceil(N / 64), ceil(M / 64), 1), Block: (128, 1, 1).
kernel void k_muse_vis_bf16_wmma64(
    constant MuseVisBf16Wmma64Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_n = int(tgid.x) * 64;
  const int tile_m = int(tgid.y) * 64;
  if (tile_n >= a.N || tile_m >= a.M) return;

  const int wm = int(sg >> 1u) * 32;
  const int wn = int(sg & 1u) * 32;
  const int lr = int(tid >> 1u);
  const int lh = int(tid & 1u);
  const int gm = tile_m + lr;
  const int gn = tile_n + lr;

  simdgroup_float8x8 acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  threadgroup float sC[32][32];

#if defined(__HAVE_BFLOAT__)
  // Stride 40 bfloats (80 bytes) is 16B-aligned and avoids bank conflicts.
  alignas(16) threadgroup bfloat sA[64][40];
  alignas(16) threadgroup bfloat sB[64][40];
  const bfloat bf_zero = as_type<bfloat>(ushort(0u));
  const bool vec_x = ((a.K & 7) == 0) && ((ulong(a.X_bf16) & 15ul) == 0ul);
  const bool vec_w = ((a.K & 7) == 0) && ((ulong(a.W_bf16) & 15ul) == 0ul);

  for (int k0 = 0; k0 < a.K; k0 += 32) {
    const int kc = k0 + lh * 16;
    threadgroup uint4* da = (threadgroup uint4*)(&sA[lr][lh * 16]);
    threadgroup uint4* db = (threadgroup uint4*)(&sB[lr][lh * 16]);

    if (gm < a.M) {
      if (vec_x && (kc + 16 <= a.K)) {
        device const uint4* xp =
            (device const uint4*)(a.X_bf16 + ulong(gm) * ulong(a.K) + ulong(kc));
        da[0] = xp[0];
        da[1] = xp[1];
      } else {
        device const ushort* xrow = a.X_bf16 + ulong(gm) * ulong(a.K);
#pragma unroll
        for (int c = 0; c < 16; ++c) {
          const int k = kc + c;
          sA[lr][lh * 16 + c] = (k < a.K) ? as_type<bfloat>(xrow[k]) : bf_zero;
        }
      }
    } else {
      da[0] = uint4(0u);
      da[1] = uint4(0u);
    }

    if (gn < a.N) {
      if (vec_w && (kc + 16 <= a.K)) {
        device const uint4* wp =
            (device const uint4*)(a.W_bf16 + ulong(gn) * ulong(a.K) + ulong(kc));
        db[0] = wp[0];
        db[1] = wp[1];
      } else {
        device const ushort* wrow = a.W_bf16 + ulong(gn) * ulong(a.K);
#pragma unroll
        for (int c = 0; c < 16; ++c) {
          const int k = kc + c;
          sB[lr][lh * 16 + c] = (k < a.K) ? as_type<bfloat>(wrow[k]) : bf_zero;
        }
      }
    } else {
      db[0] = uint4(0u);
      db[1] = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_bfloat8x8 fa[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        simdgroup_load(fa[i], &sA[wm + i * 8][ks], 40, ulong2(0, 0), false);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        simdgroup_bfloat8x8 fb;
        simdgroup_load(fb, &sB[wn + j * 8][ks], 40, ulong2(0, 0), true);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          simdgroup_multiply_accumulate(acc[i][j], fa[i], fb, acc[i][j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#else
  threadgroup float sA[64][32];
  threadgroup float sB[64][32];

  for (int k0 = 0; k0 < a.K; k0 += 32) {
    const int kc = k0 + lh * 16;
    if (gm < a.M) {
      device const ushort* xrow = a.X_bf16 + ulong(gm) * ulong(a.K);
      for (int c = 0; c < 16; ++c) {
        const int k = kc + c;
        sA[lr][lh * 16 + c] = (k < a.K) ? bf16_to_f32(xrow[k]) : 0.0f;
      }
    } else {
      for (int c = 0; c < 16; ++c) sA[lr][lh * 16 + c] = 0.0f;
    }

    if (gn < a.N) {
      device const ushort* wrow = a.W_bf16 + ulong(gn) * ulong(a.K);
      for (int c = 0; c < 16; ++c) {
        const int k = kc + c;
        sB[lr][lh * 16 + c] = (k < a.K) ? bf16_to_f32(wrow[k]) : 0.0f;
      }
    } else {
      for (int c = 0; c < 16; ++c) sB[lr][lh * 16 + c] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_float8x8 fa[4];
      for (int i = 0; i < 4; ++i) {
        simdgroup_load(fa[i], &sA[wm + i * 8][ks], 32, ulong2(0, 0), false);
      }
      for (int j = 0; j < 4; ++j) {
        simdgroup_float8x8 fb;
        simdgroup_load(fb, &sB[wn + j * 8][ks], 32, ulong2(0, 0), true);
        for (int i = 0; i < 4; ++i) {
          simdgroup_multiply_accumulate(acc[i][j], fa[i], fb, acc[i][j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#endif

  muse_vis_gemm_epilogue64(a, acc, sC, tile_m, tile_n, tid, sg);
}

struct MuseVisPosLnGatherBf16Args {
  device const float*  patch_f32;
  device const ushort* pos_table;
  device const int*    pos_idx;
  device const float*  pos_w;
  device const int*    win_idx;
  device const ushort* ln_w;
  device const ushort* ln_b;
  device float*        out_h_f32;
  device ushort*       out_norm_bf16;
  int                  S;
  int                  D;
  float                eps;
};

// 2. Patch Embed + Bilinear Pos Table + ln_pre + Window-Index Gather.
//    Grid: (S, 1, 1), Block: (256, 1, 1).
kernel void k_muse_vis_pos_ln_gather_bf16(
    constant MuseVisPosLnGatherBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int dst = int(tgid.x);
  if (dst >= a.S) return;
  const int orig = a.win_idx[dst];

  device const float* prow = a.patch_f32 + ulong(orig) * ulong(a.D);
  device float* hrow = a.out_h_f32 + ulong(dst) * ulong(a.D);
  device ushort* nrow = a.out_norm_bf16 + ulong(dst) * ulong(a.D);
  const int base4 = orig * 4;
  device const ushort* p0 = a.pos_table + ulong(a.pos_idx[base4 + 0]) * ulong(a.D);
  device const ushort* p1 = a.pos_table + ulong(a.pos_idx[base4 + 1]) * ulong(a.D);
  device const ushort* p2 = a.pos_table + ulong(a.pos_idx[base4 + 2]) * ulong(a.D);
  device const ushort* p3 = a.pos_table + ulong(a.pos_idx[base4 + 3]) * ulong(a.D);
  const float w0 = a.pos_w[base4 + 0];
  const float w1 = a.pos_w[base4 + 1];
  const float w2 = a.pos_w[base4 + 2];
  const float w3 = a.pos_w[base4 + 3];

  threadgroup float s_sum[8];
  threadgroup float s_sq[8];

  float local_sum = 0.0f;
  float local_sq = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    const float pe = w0 * bf16_to_f32(p0[c]) + w1 * bf16_to_f32(p1[c]) +
                     w2 * bf16_to_f32(p2[c]) + w3 * bf16_to_f32(p3[c]);
    const float x = prow[c] + pe;
    hrow[c] = x;
    local_sum += x;
    local_sq = fma(x, x, local_sq);
  }
  float mean = 0.0f, inv_std = 0.0f;
  muse_vis_ln_stats256(local_sum, local_sq, a.D, a.eps, s_sum, s_sq, lane, sg, mean, inv_std);
  for (int c = int(tid); c < a.D; c += 256) {
    const float xn = (hrow[c] - mean) * inv_std;
    nrow[c] = f32_to_bf16(xn * bf16_to_f32(a.ln_w[c]) + bf16_to_f32(a.ln_b[c]));
  }
}

struct MuseVisLayernormBf16Args {
  device const float*  in_f32;
  device const ushort* ln_w;
  device const ushort* ln_b;
  device ushort*       out_bf16;
  int                  S;
  int                  D;
  float                eps;
};

// 3. Row-wise LayerNorm (with weight + bias) outputting BF16 directly.
//    Grid: (S, 1, 1), Block: (256, 1, 1).
kernel void k_muse_vis_layernorm_bf16(
    constant MuseVisLayernormBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.x);
  if (r >= a.S) return;
  device const float* xrow = a.in_f32 + ulong(r) * ulong(a.D);
  device ushort* yrow = a.out_bf16 + ulong(r) * ulong(a.D);

  threadgroup float s_sum[8];
  threadgroup float s_sq[8];

  float local_sum = 0.0f;
  float local_sq = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    const float x = xrow[c];
    local_sum += x;
    local_sq = fma(x, x, local_sq);
  }
  float mean = 0.0f, inv_std = 0.0f;
  muse_vis_ln_stats256(local_sum, local_sq, a.D, a.eps, s_sum, s_sq, lane, sg, mean, inv_std);
  for (int c = int(tid); c < a.D; c += 256) {
    const float xn = (xrow[c] - mean) * inv_std;
    yrow[c] = f32_to_bf16(xn * bf16_to_f32(a.ln_w[c]) + bf16_to_f32(a.ln_b[c]));
  }
}

struct MuseVisRope2dF32Args {
  device float*       q_f32;
  device float*       k_f32;
  device const float* cos_tbl;
  device const float* sin_tbl;
  int                 S;
  int                 H;
  int                 head_dim;
};

// 4. In-place 2D Axial RoPE on Vision Q and K ([S, H * head_dim]).
//    Grid: (S, H, 1), Block: (64, 1, 1).
kernel void k_muse_vis_rope2d_f32(
    constant MuseVisRope2dF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int s = int(tgid.x);
  const int h = int(tgid.y);
  const int d = int(tid);
  const int half_hd = a.head_dim >> 1;
  if (s >= a.S || h >= a.H || d >= half_hd) return;

  const ulong base = (ulong(s) * ulong(a.H) + ulong(h)) * ulong(a.head_dim);
  const ulong cb = ulong(s) * ulong(a.head_dim);
  const float c0 = a.cos_tbl[cb + ulong(d)];
  const float s0 = a.sin_tbl[cb + ulong(d)];
  const float c1 = a.cos_tbl[cb + ulong(d + half_hd)];
  const float s1 = a.sin_tbl[cb + ulong(d + half_hd)];

  const float q0 = a.q_f32[base + ulong(d)];
  const float q1 = a.q_f32[base + ulong(d + half_hd)];
  a.q_f32[base + ulong(d)] = q0 * c0 - q1 * s0;
  a.q_f32[base + ulong(d + half_hd)] = q1 * c1 + q0 * s1;

  const float k0 = a.k_f32[base + ulong(d)];
  const float k1 = a.k_f32[base + ulong(d + half_hd)];
  a.k_f32[base + ulong(d)] = k0 * c0 - k1 * s0;
  a.k_f32[base + ulong(d + half_hd)] = k1 * c1 + k0 * s1;
}

struct MuseVisAttnF32Args {
  device const float* q_f32;
  device const float* k_f32;
  device const float* v_f32;
  device const int*   cu_lens;
  device ushort*      out_bf16;
  int                 H;
  int                 head_dim;
  int                 n_segs;
  float               scale;
};

// 5. Bidirectional Multi-Segment FlashAttention (BR=32, BC=32, head_dim <= 96).
//    On Metal with __HAVE_BFLOAT__ (MSL 3.1+, Apple7-10), uses simdgroup_bfloat8x8
//    -> simdgroup_float8x8 tensor ops for both Q@K^T and P@V with exact FP32
//    online-softmax accumulation in sO[32][96] (30 KiB TG SRAM <= 32 KiB).
//    Grid: (ceil(max_seg_len / 32), n_heads, n_segs), Block: (128, 1, 1).
kernel void k_muse_vis_attn_f32(
    constant MuseVisAttnF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int seg = int(tgid.z);
  const int h = int(tgid.y);
  if (seg >= a.n_segs || h >= a.H) return;

  const int seg_start = a.cu_lens[seg];
  const int seg_end = a.cu_lens[seg + 1];
  const int seg_len = seg_end - seg_start;
  const int q_base_rel = int(tgid.x) * 32;
  if (q_base_rel >= seg_len) return;

  const int row_stride = a.H * a.head_dim;
  const int h_off = h * a.head_dim;
  const int q_cnt = min(32, seg_len - q_base_rel);

#if defined(__HAVE_BFLOAT__)
  // Total TG SRAM: 6144 + 6144 + 4096 + 2048 + 12288 = 30,720 bytes.
  alignas(16) threadgroup bfloat sQ[32][96];
  alignas(16) threadgroup bfloat sKV[32][96];
  alignas(16) threadgroup float  sP[32][32];
  alignas(16) threadgroup bfloat sPb[32][32];
  alignas(16) threadgroup float  sO[32][96];

  const bfloat bf_zero = as_type<bfloat>(ushort(0u));
  const int sg_q_off = int(sg) * 8;
  const int n_hd_tiles = (a.head_dim + 7) >> 3;  // <= 12
  const int tile_elems = 32 * 96;

  // Load Q tile [32, 96] pre-scaled by a.scale and zero-init sO[32, 96].
  for (int idx = int(tid); idx < tile_elems; idx += 128) {
    const int r = idx / 96;
    const int d = idx - r * 96;
    sO[r][d] = 0.0f;
    if (r < q_cnt && d < a.head_dim) {
      const ulong goff = ulong(seg_start + q_base_rel + r) * ulong(row_stride) + ulong(h_off + d);
      sQ[r][d] = bfloat(a.q_f32[goff] * a.scale);
    } else {
      sQ[r][d] = bf_zero;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float m_run[8];
  float l_run[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    m_run[r] = -1e30f;
    l_run[r] = 0.0f;
  }

  for (int k0 = 0; k0 < seg_len; k0 += 32) {
    const int k_cnt = min(32, seg_len - k0);
    // 1. Cooperative load of K tile [32, 96] into sKV.
    for (int idx = int(tid); idx < tile_elems; idx += 128) {
      const int r = idx / 96;
      const int d = idx - r * 96;
      if (r < k_cnt && d < a.head_dim) {
        const ulong goff = ulong(seg_start + k0 + r) * ulong(row_stride) + ulong(h_off + d);
        sKV[r][d] = bfloat(a.k_f32[goff]);
      } else {
        sKV[r][d] = bf_zero;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. S[8, 32] = Q[sg_q_off..+7, :] @ K^T via simdgroup_bfloat8x8 -> float8x8.
    simdgroup_float8x8 sc_acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) sc_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int hb = 0; hb < n_hd_tiles; ++hb) {
      simdgroup_bfloat8x8 fq;
      simdgroup_load(fq, &sQ[sg_q_off][hb * 8], 96, ulong2(0, 0), false);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        simdgroup_bfloat8x8 fk;
        simdgroup_load(fk, &sKV[j * 8][hb * 8], 96, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(sc_acc[j], fq, fk, sc_acc[j]);
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      simdgroup_store(sc_acc[j], &sP[sg_q_off][j * 8], 32, ulong2(0, 0), false);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Per-row online softmax (8 rows per simdgroup, 32 cols mapped 1:1 to lanes).
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const float sc_val = (int(lane) < k_cnt) ? sP[sg_q_off + r][lane] : -1e30f;
      const float m_tile = simd_max(sc_val);
      const float m_new = max(m_run[r], m_tile);
      const float alpha = exp2((m_run[r] - m_new) * kMuseAttnLog2E);
      const float p = (int(lane) < k_cnt) ? exp2((sc_val - m_new) * kMuseAttnLog2E) : 0.0f;
      const float p_sum = simd_sum(p);
      l_run[r] = l_run[r] * alpha + p_sum;
      m_run[r] = m_new;
      sPb[sg_q_off + r][lane] = bfloat(p);
      if (alpha != 1.0f) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const int d = int(lane) + j * 32;
          sO[sg_q_off + r][d] *= alpha;
        }
      }
    }
    // Wait for all SGs to finish reading sKV (K) before overwriting with V.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Cooperative load of V tile [32, 96] into sKV.
    for (int idx = int(tid); idx < tile_elems; idx += 128) {
      const int r = idx / 96;
      const int d = idx - r * 96;
      if (r < k_cnt && d < a.head_dim) {
        const ulong goff = ulong(seg_start + k0 + r) * ulong(row_stride) + ulong(h_off + d);
        sKV[r][d] = bfloat(a.v_f32[goff]);
      } else {
        sKV[r][d] = bf_zero;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. O[sg_q_off..+7, :] += P[sg_q_off..+7, 0..31] @ V[0..31, :].
    simdgroup_bfloat8x8 fp[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      simdgroup_load(fp[j], &sPb[sg_q_off][j * 8], 32, ulong2(0, 0), false);
    }
    for (int hb = 0; hb < n_hd_tiles; ++hb) {
      simdgroup_float8x8 o_tile;
      simdgroup_load(o_tile, &sO[sg_q_off][hb * 8], 96, ulong2(0, 0), false);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        simdgroup_bfloat8x8 fv;
        simdgroup_load(fv, &sKV[j * 8][hb * 8], 96, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(o_tile, fp[j], fv, o_tile);
      }
      simdgroup_store(o_tile, &sO[sg_q_off][hb * 8], 96, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 6. Normalize sO by l_run and emit BF16 output.
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int q_rel = q_base_rel + sg_q_off + r;
    if (q_rel >= seg_len) break;
    const float inv_l = (l_run[r] > 0.0f) ? (1.0f / l_run[r]) : 0.0f;
    device ushort* op = a.out_bf16 + ulong(seg_start + q_rel) * ulong(row_stride) + ulong(h_off);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int d = int(lane) + j * 32;
      if (d < a.head_dim) op[d] = f32_to_bf16(sO[sg_q_off + r][d] * inv_l);
    }
  }
#else
  // Fallback when __HAVE_BFLOAT__ is unavailable: process 32 Q rows in 8x4 passes.
  threadgroup float sK[32][100];
  threadgroup float sV[32][100];

  for (int grp = 0; grp < 32; grp += 4) {
    const int q_rel = q_base_rel + grp + int(sg);
    if (q_base_rel + grp >= seg_len) break;
    const bool q_valid = (q_rel < seg_len);
    const int q_idx = seg_start + q_rel;

    float q_reg[3] = {0.0f, 0.0f, 0.0f};
    float o_acc[3] = {0.0f, 0.0f, 0.0f};
    if (q_valid) {
      device const float* qp = a.q_f32 + ulong(q_idx) * ulong(row_stride) + ulong(h_off);
      for (int j = 0; j < 3; ++j) {
        const int d = int(lane) + j * 32;
        if (d < a.head_dim) q_reg[j] = qp[d] * a.scale;
      }
    }
    float m_run = -1e30f;
    float l_run = 0.0f;

    for (int k0 = 0; k0 < seg_len; k0 += 32) {
      const int k_cnt = min(32, seg_len - k0);
      const int tile_elems = 32 * a.head_dim;
      for (int idx = int(tid); idx < tile_elems; idx += 128) {
        const int r = idx / a.head_dim;
        const int d = idx - r * a.head_dim;
        if (r < k_cnt) {
          const ulong goff = ulong(seg_start + k0 + r) * ulong(row_stride) + ulong(h_off + d);
          sK[r][d] = a.k_f32[goff];
          sV[r][d] = a.v_f32[goff];
        } else {
          sK[r][d] = 0.0f;
          sV[r][d] = 0.0f;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (q_valid) {
        float scores[32];
        float m_tile = -1e30f;
        for (int r = 0; r < k_cnt; ++r) {
          float dot = 0.0f;
          for (int j = 0; j < 3; ++j) {
            const int d = int(lane) + j * 32;
            if (d < a.head_dim) dot = fma(q_reg[j], sK[r][d], dot);
          }
          const float sc = simd_sum(dot);
          scores[r] = sc;
          m_tile = max(m_tile, sc);
        }
        const float m_new = max(m_run, m_tile);
        const float alpha = exp2((m_run - m_new) * kMuseAttnLog2E);
        l_run *= alpha;
        for (int j = 0; j < 3; ++j) o_acc[j] *= alpha;
        m_run = m_new;
        float p_sum = 0.0f;
        for (int rr = 0; rr < k_cnt; ++rr) {
          const float p = exp2((scores[rr] - m_new) * kMuseAttnLog2E);
          p_sum += p;
          for (int j = 0; j < 3; ++j) {
            const int d = int(lane) + j * 32;
            if (d < a.head_dim) o_acc[j] = fma(p, sV[rr][d], o_acc[j]);
          }
        }
        l_run += p_sum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
      const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
      device ushort* op = a.out_bf16 + ulong(q_idx) * ulong(row_stride) + ulong(h_off);
      for (int j = 0; j < 3; ++j) {
        const int d = int(lane) + j * 32;
        if (d < a.head_dim) op[d] = f32_to_bf16(o_acc[j] * inv_l);
      }
    }
  }
#endif
}

struct MuseVisUnpermLnShuffleBf16Args {
  device const float*  hidden_win_f32;
  device const int*    merged_src_idx;
  device const ushort* ln_w;
  device const ushort* ln_b;
  device ushort*       out_merged_bf16;
  int                  N_merged;
  int                  D;
  float                eps;
};

// 6. Fused Reverse-Window-Permute + ln_post + 2x2 Pixel Shuffle ([dim, 4]).
//    Grid: (N_merged, 4, 1), Block: (256, 1, 1).
kernel void k_muse_vis_unperm_ln_shuffle_bf16(
    constant MuseVisUnpermLnShuffleBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  const int k = int(tgid.y);
  if (m >= a.N_merged || k >= 4) return;
  const int src_row = a.merged_src_idx[m * 4 + k];

  device const float* xrow = a.hidden_win_f32 + ulong(src_row) * ulong(a.D);
  device ushort* yrow = a.out_merged_bf16 + ulong(m) * ulong(a.D * 4);

  threadgroup float s_sum[8];
  threadgroup float s_sq[8];

  float local_sum = 0.0f;
  float local_sq = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    const float x = xrow[c];
    local_sum += x;
    local_sq = fma(x, x, local_sq);
  }
  float mean = 0.0f, inv_std = 0.0f;
  muse_vis_ln_stats256(local_sum, local_sq, a.D, a.eps, s_sum, s_sq, lane, sg, mean, inv_std);
  for (int c = int(tid); c < a.D; c += 256) {
    const float xn = (xrow[c] - mean) * inv_std;
    const float y = xn * bf16_to_f32(a.ln_w[c]) + bf16_to_f32(a.ln_b[c]);
    yrow[c * 4 + k] = f32_to_bf16(y);
  }
}

struct MuseVisRmsnormF32Args {
  device float* x_f32;
  int           rows;
  int           D;
  float         eps;
};

// 7. In-place Weightless RMSNorm (perception_emb_norm).
//    Grid: (rows, 1, 1), Block: (256, 1, 1).
kernel void k_muse_vis_rmsnorm_f32(
    constant MuseVisRmsnormF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.x);
  if (r >= a.rows) return;
  device float* row = a.x_f32 + ulong(r) * ulong(a.D);

  threadgroup float s_sq[8];
  float ss = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    const float v = row[c];
    ss = fma(v, v, ss);
  }
  const float total = metal_tg_sum256(ss, s_sq, lane, sg);
  const float inv = rsqrt(total / float(a.D) + a.eps);
  for (int c = int(tid); c < a.D; c += 256) row[c] *= inv;
}

struct MuseVisRmsnormGammaF32Args {
  device float*       x_f32;
  device const float* gamma_f32;
  int                 rows;
  int                 D;
  float               eps;
};

// 7b. In-place Learned-Gamma RMSNorm (Biweave vision_proj / audio_proj norm.gamma).
//     Grid: (rows, 1, 1), Block: (256, 1, 1).
kernel void k_muse_vis_rmsnorm_gamma_f32(
    constant MuseVisRmsnormGammaF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.x);
  if (r >= a.rows) return;
  device float* row = a.x_f32 + ulong(r) * ulong(a.D);

  threadgroup float s_sq[8];
  float ss = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    const float v = row[c];
    ss = fma(v, v, ss);
  }
  const float total = metal_tg_sum256(ss, s_sq, lane, sg);
  const float inv = rsqrt(total / float(a.D) + a.eps);
  for (int c = int(tid); c < a.D; c += 256) {
    row[c] = (row[c] * inv) * a.gamma_f32[c];
  }
}

struct MuseScatterRowsF32Args {
  device const float* src_embeds;
  device const int*   dst_rows;
  device float*       out_h_f32;
  int                 n_rows;
  int                 D;
};

// 8. Scatter precomputed vision embeddings into LLM residual h_off rows.
//    Grid: (n_rows, 1, 1), Block: (256, 1, 1).
kernel void k_muse_scatter_rows_f32(
    constant MuseScatterRowsF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int i = int(tgid.x);
  if (i >= a.n_rows) return;
  const int dst = a.dst_rows[i];
  device const float* sp = a.src_embeds + ulong(i) * ulong(a.D);
  device float* dp = a.out_h_f32 + ulong(dst) * ulong(a.D);
  for (int c = int(tid); c < a.D; c += 256) dp[c] = sp[c];
}

struct BiweaveVisPosAddF32Args {
  device float*        hidden_f32;
  device const ushort* pos_table;
  device const int*    pos_idx;
  device const float*  pos_w;
  int                  S;
  int                  D;
};

// 9. Biweave Qwen4 ViT: In-place bilinear 4-corner pos_embed add (no ln_pre, no window permute).
//    Grid: (S, 1, 1), Block: (256, 1, 1).
kernel void k_biweave_vis_pos_add_f32(
    constant BiweaveVisPosAddF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int s = int(tgid.x);
  if (s >= a.S) return;
  device float* hrow = a.hidden_f32 + ulong(s) * ulong(a.D);
  const int base4 = s * 4;
  device const ushort* p0 = a.pos_table + ulong(a.pos_idx[base4 + 0]) * ulong(a.D);
  device const ushort* p1 = a.pos_table + ulong(a.pos_idx[base4 + 1]) * ulong(a.D);
  device const ushort* p2 = a.pos_table + ulong(a.pos_idx[base4 + 2]) * ulong(a.D);
  device const ushort* p3 = a.pos_table + ulong(a.pos_idx[base4 + 3]) * ulong(a.D);
  const float w0 = a.pos_w[base4 + 0];
  const float w1 = a.pos_w[base4 + 1];
  const float w2 = a.pos_w[base4 + 2];
  const float w3 = a.pos_w[base4 + 3];
  for (int c = int(tid); c < a.D; c += 256) {
    const float pe = w0 * bf16_to_f32(p0[c]) + w1 * bf16_to_f32(p1[c]) +
                     w2 * bf16_to_f32(p2[c]) + w3 * bf16_to_f32(p3[c]);
    hrow[c] += pe;
  }
}

struct BiweaveVisMergeNormBf16Args {
  device const float*  hidden_f32;
  device const ushort* ln_w;
  device const ushort* ln_b;
  device ushort*       out_merged_bf16;
  int                  S;
  int                  D;
  float                eps;
};

// 10. Biweave Qwen4 ViT: Pre-merge `merger.norm` (LayerNorm eps=1e-6) emitting contiguous
//     subpatch-major BF16 `[S, D] == [N_merged, 4*D]` (patches already in (t, bh, bw, mh, mw) order).
//     Grid: (S, 1, 1), Block: (256, 1, 1).
kernel void k_biweave_vis_merge_norm_bf16(
    constant BiweaveVisMergeNormBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int s = int(tgid.x);
  if (s >= a.S) return;
  device const float* xrow = a.hidden_f32 + ulong(s) * ulong(a.D);
  device ushort* yrow = a.out_merged_bf16 + ulong(s) * ulong(a.D);

  threadgroup float s_sum[8];
  threadgroup float s_sq[8];

  float local_sum = 0.0f;
  float local_sq = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    const float x = xrow[c];
    local_sum += x;
    local_sq = fma(x, x, local_sq);
  }
  float mean = 0.0f, inv_std = 0.0f;
  muse_vis_ln_stats256(local_sum, local_sq, a.D, a.eps, s_sum, s_sq, lane, sg, mean, inv_std);
  for (int c = int(tid); c < a.D; c += 256) {
    const float xn = (xrow[c] - mean) * inv_std;
    yrow[c] = f32_to_bf16(xn * bf16_to_f32(a.ln_w[c]) + bf16_to_f32(a.ln_b[c]));
  }
}

// ---------------------------------------------------------------------------
// 7. Apple10 (M5) Metal 4.1 MPP Hardware INT8 Q8_0 SoA GEMM (o_proj & LM head)
//    On-chip per-block-32 int8 activation quantization + matmul2d<M,64,32>
//    exact int8 x int8 -> int32 with FP32 per-block (d_x * d_w) accumulation.
// ---------------------------------------------------------------------------
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 410 && defined(__HAVE_TENSOR_MULTIPLANE__)
template <int kTileM, int kTileN, int kSgs, bool kIsBf16>
inline void muse_q8_0_mpp_i8_body(
    device const uchar*  w_qs,
    device const ushort* w_d,
    int                  d_stride,
    device const float*  bias,
    device const ushort* x_raw,
    device float*        y,
    int                  M,
    int                  N,
    int                  K,
    int                  add_res,
    uint3                tgid,
    uint                 tid,
    uint                 lane,
    uint                 sg,
    threadgroup int8_t*  sX,
    threadgroup int8_t*  sW,
    threadgroup float*   sDx,
    threadgroup float*   sDw) {
  using namespace mpp::tensor_ops;
  constexpr int kThreads = kSgs * 32;
  const int n_base = int(tgid.x) * kTileN;
  const int m_base = int(tgid.y) * kTileM;
  if (n_base >= N || m_base >= M || K <= 0) return;

  const int nblk = K >> 5;
  const int m_rem = min(kTileM, M - m_base);
  const int n_rem = min(kTileN, N - n_base);

  auto tA = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
      sX, dextents<int32_t, 2>(32, kTileM));
  auto tB = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
      sW, dextents<int32_t, 2>(32, kTileN));
  constexpr auto desc = matmul2d_descriptor(
      kTileM, kTileN, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<kSgs>> op;
  auto c_probe = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
  constexpr uint16_t kRawCap = uint16_t((kTileM * kTileN) / kThreads);
  constexpr uint16_t kCap = (kRawCap < 8u) ? 8u : kRawCap;
  const uint16_t cap = c_probe.get_capacity();
  float acc[kCap];
  int16_t m_idx[kCap];
  int16_t n_idx[kCap];
#pragma unroll
  for (uint16_t i = 0u; i < kCap; ++i) {
    acc[i] = 0.0f;
    if (i < cap && c_probe.is_valid_element(i)) {
      const auto ids = c_probe.get_multidimensional_index(i);
      m_idx[i] = int16_t(ids[1]);
      n_idx[i] = int16_t(ids[0]);
    } else {
      m_idx[i] = int16_t(-1);
      n_idx[i] = int16_t(-1);
    }
  }

  // 2 threads per weight row (16 B uint4 each = 32 B Q8_0 block).
  const int wr = int(tid >> 1u);
  const int wh = int(tid & 1u);
  const bool w_ok = (wr < n_rem);
  device const uint4* wrow = w_ok
      ? (device const uint4*)(w_qs + ulong(n_base + wr) * ulong(K)) : nullptr;
  device const ushort* drow = w_ok
      ? (w_d + ulong(n_base + wr) * ulong(d_stride)) : nullptr;

  auto stage_blk = [&](int blk, threadgroup int8_t* dstX, threadgroup int8_t* dstW,
                       threadgroup float* dstDx, threadgroup float* dstDw) {
    const int k0 = blk << 5;
    for (int mr = int(sg); mr < kTileM; mr += kSgs) {
      int8_t qv = int8_t(0);
      float dx = 0.0f;
      if (mr < m_rem) {
        const ushort raw_u = x_raw[ulong(m_base + mr) * ulong(K) + ulong(k0 + int(lane))];
        const float xf = kIsBf16 ? bf16_to_f32(raw_u) : float(as_type<half>(raw_u));
        const float amax = simd_max(fabs(xf));
        if (amax > 0.0f) {
          dx = amax * (1.0f / 127.0f);
          const float qf = clamp(rint(xf * (127.0f / amax)), -127.0f, 127.0f);
          qv = int8_t(int(qf));
        }
      }
      dstX[mr * 32 + int(lane)] = qv;
      if (lane == 0u) dstDx[mr] = dx;
    }
    if (int(tid) < kTileN * 2) {
      uint4 qv = uint4(0u);
      if (w_ok) {
        qv = wrow[ulong(blk) * 2ul + ulong(wh)];
        if (wh == 0) dstDw[wr] = f16_to_f32(drow[blk]);
      } else if (wh == 0) {
        dstDw[wr] = 0.0f;
      }
      *((threadgroup uint4*)(dstW + wr * 32 + (wh << 4))) = qv;
    }
  };

  constexpr bool kDblBuf = (kTileM <= 32);
  if (kDblBuf && nblk > 0) {
    // 1 barrier per K=32 block: 2x disjoint scratch (<= 6.75 KiB for kTileM <= 32, kTileN <= 64).
    threadgroup int8_t* sX1 = sX + kTileM * 32;
    threadgroup int8_t* sW1 = sW + kTileN * 32;
    threadgroup float*  sDx1 = sDx + kTileM;
    threadgroup float*  sDw1 = sDw + kTileN;
    auto tA1 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        sX1, dextents<int32_t, 2>(32, kTileM));
    auto tB1 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        sW1, dextents<int32_t, 2>(32, kTileN));
    stage_blk(0, sX, sW, sDx, sDw);
    for (int blk = 0; blk < nblk; ++blk) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const bool cur0 = ((blk & 1) == 0);
      if (cur0) op.run(tA, tB, c_probe);
      else      op.run(tA1, tB1, c_probe);
      threadgroup float* curDx = cur0 ? sDx : sDx1;
      threadgroup float* curDw = cur0 ? sDw : sDw1;
#pragma unroll
      for (uint16_t i = 0u; i < kCap; ++i) {
        if (m_idx[i] >= 0) acc[i] = fma(float(c_probe[i]), curDx[m_idx[i]] * curDw[n_idx[i]], acc[i]);
      }
      if (blk + 1 < nblk) {
        if (cur0) stage_blk(blk + 1, sX1, sW1, sDx1, sDw1);
        else      stage_blk(blk + 1, sX, sW, sDx, sDw);
      }
    }
  } else {
    for (int blk = 0; blk < nblk; ++blk) {
      stage_blk(blk, sX, sW, sDx, sDw);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(tA, tB, c_probe);
#pragma unroll
      for (uint16_t i = 0u; i < kCap; ++i) {
        if (m_idx[i] >= 0) acc[i] = fma(float(c_probe[i]), sDx[m_idx[i]] * sDw[n_idx[i]], acc[i]);
      }
      if (blk + 1 < nblk) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint16_t cap_out = c_probe.get_capacity();
#pragma unroll
  for (uint16_t i = 0u; i < kCap; ++i) {
    if (i < cap_out && c_probe.is_valid_element(i)) {
      const auto ids = c_probe.get_multidimensional_index(i);
      const int gm = m_base + int(ids[1]);
      const int gn = n_base + int(ids[0]);
      if (gm < M && gn < N) {
        const float bv = (bias != nullptr) ? bias[gn] : 0.0f;
        const float v = acc[i] + bv;
        const ulong out_i = ulong(gm) * ulong(N) + ulong(gn);
        y[out_i] = (add_res != 0) ? (y[out_i] + v) : v;
      }
    }
  }
}

kernel void k_muse_q8_0_mpp_i8_m16(
    constant MuseQ8Wmma16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup int8_t sX[2 * 16 * 32];
  threadgroup int8_t sW[2 * 64 * 32];
  threadgroup float  sDx[2 * 16];
  threadgroup float  sDw[2 * 64];
  muse_q8_0_mpp_i8_body<16, 64, 4, false>(
      a.w_qs, a.w_d, a.d_stride, nullptr, a.x_f16, a.y,
      a.M, a.N, a.K, a.add_res, tgid, tid, lane, sg, sX, sW, sDx, sDw);
}

#define ANNUL_METAL_Q8_MPP_I8_BF16(NAME, KM, KN, KSGS) \
  kernel void NAME( \
      constant HearthQ8Wmma64Args& a [[buffer(0)]], \
      uint3 tgid [[threadgroup_position_in_grid]], \
      uint  tid  [[thread_index_in_threadgroup]], \
      uint  lane [[thread_index_in_simdgroup]], \
      uint  sg   [[simdgroup_index_in_threadgroup]]) { \
    constexpr int kBufs = ((KM) <= 32) ? 2 : 1; \
    threadgroup int8_t sX[kBufs * (KM) * 32]; \
    threadgroup int8_t sW[kBufs * (KN) * 32]; \
    threadgroup float  sDx[kBufs * (KM)]; \
    threadgroup float  sDw[kBufs * (KN)]; \
    muse_q8_0_mpp_i8_body<KM, KN, KSGS, true>( \
        a.W_qs, a.W_d, a.d_row_stride, a.bias, a.X_bf16, a.Y, \
        a.M, a.N, a.K, a.add_residual, tgid, tid, lane, sg, sX, sW, sDx, sDw); \
  }

ANNUL_METAL_Q8_MPP_I8_BF16(k_muse_q8_0_mpp_i8_m32, 32, 64, 4)
ANNUL_METAL_Q8_MPP_I8_BF16(k_muse_q8_0_mpp_i8_m64, 64, 64, 4)
ANNUL_METAL_Q8_MPP_I8_BF16(k_muse_q8_0_mpp_i8_m128x64, 128, 64, 8)
#undef ANNUL_METAL_Q8_MPP_I8_BF16

// Pre-quantized Q8_0 MPP INT8 (4sg, zero redundant per-TG sX quantization).
struct MuseQ8PqArgs {
  device const uchar*  W_qs;
  device const ushort* W_d;
  int                  d_stride;
  device const uchar*  X_qs;
  device const float*  X_d;
  device float*        Y;
  int                  M;
  int                  N;
  int                  K;
  int                  add_res;
};

template <int kTileM, int kTileN, int kSgs>
inline void muse_q8_0_mpp_i8_pq_body(
    constant MuseQ8PqArgs& a, uint3 tgid, uint tid,
    threadgroup int8_t* sX, threadgroup int8_t* sW,
    threadgroup float* sDx, threadgroup float* sDw) {
  using namespace mpp::tensor_ops;
  constexpr int kThreads = kSgs * 32;
  const int n_base = int(tgid.x) * kTileN;
  const int m_base = int(tgid.y) * kTileM;
  if (n_base >= a.N || m_base >= a.M || a.K <= 0) return;

  const int nblk = a.K >> 5;
  const int m_rem = min(kTileM, a.M - m_base);
  const int n_rem = min(kTileN, a.N - n_base);
  auto tA = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
      sX, dextents<int32_t, 2>(32, kTileM));
  auto tB = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
      sW, dextents<int32_t, 2>(32, kTileN));
  constexpr auto desc = matmul2d_descriptor(
      kTileM, kTileN, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<kSgs>> op;
  auto c = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
  constexpr uint16_t kRawCap = uint16_t((kTileM * kTileN) / kThreads);
  constexpr uint16_t kCap = (kRawCap < 8u) ? 8u : kRawCap;
  const uint16_t cap = c.get_capacity();
  float acc[kCap];
#pragma unroll
  for (uint16_t i = 0u; i < kCap; ++i) acc[i] = 0.0f;

  for (int blk = 0; blk < nblk; ++blk) {
    const int k0 = blk << 5;
    for (int idx = int(tid); idx < kTileM * 2; idx += kThreads) {
      const int r = idx >> 1, h = idx & 1;
      *((threadgroup uint4*)(sX + r * 32 + (h << 4))) =
          (r < m_rem) ? *((device const uint4*)(a.X_qs + ulong(m_base + r) * ulong(a.K) + ulong(k0 + (h << 4))))
                      : uint4(0u);
    }
    for (int idx = int(tid); idx < kTileN * 2; idx += kThreads) {
      const int r = idx >> 1, h = idx & 1;
      *((threadgroup uint4*)(sW + r * 32 + (h << 4))) =
          (r < n_rem) ? *((device const uint4*)(a.W_qs + ulong(n_base + r) * ulong(a.K) + ulong(k0 + (h << 4))))
                      : uint4(0u);
    }
    if (int(tid) < kTileM) {
      sDx[tid] = (int(tid) < m_rem) ? a.X_d[ulong(m_base + int(tid)) * ulong(nblk) + ulong(blk)] : 0.0f;
    }
    if (int(tid) < kTileN) {
      sDw[tid] = (int(tid) < n_rem) ? f16_to_f32(a.W_d[ulong(n_base + int(tid)) * ulong(a.d_stride) + ulong(blk)]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tA, tB, c);
#pragma unroll
    for (uint16_t i = 0u; i < kCap; ++i) {
      if (i < cap && c.is_valid_element(i)) {
        const auto ids = c.get_multidimensional_index(i);
        acc[i] = fma(float(c[i]), sDx[ids[1]] * sDw[ids[0]], acc[i]);
      }
    }
    if (blk + 1 < nblk) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (uint16_t i = 0u; i < kCap; ++i) {
    if (i < cap && c.is_valid_element(i)) {
      const auto ids = c.get_multidimensional_index(i);
      const int gm = m_base + int(ids[1]);
      const int gn = n_base + int(ids[0]);
      if (gm < a.M && gn < a.N) {
        const ulong oi = ulong(gm) * ulong(a.N) + ulong(gn);
        a.Y[oi] = (a.add_res != 0) ? (a.Y[oi] + acc[i]) : acc[i];
      }
    }
  }
}

#define ANNUL_METAL_Q8_MPP_PQ(NAME, KM, KN, KSGS) \
  kernel void NAME( \
      constant MuseQ8PqArgs& a [[buffer(0)]], \
      uint3 tgid [[threadgroup_position_in_grid]], \
      uint  tid  [[thread_index_in_threadgroup]]) { \
    threadgroup int8_t sX[(KM) * 32]; \
    threadgroup int8_t sW[(KN) * 32]; \
    threadgroup float  sDx[KM]; \
    threadgroup float  sDw[KN]; \
    muse_q8_0_mpp_i8_pq_body<KM, KN, KSGS>(a, tgid, tid, sX, sW, sDx, sDw); \
  }
ANNUL_METAL_Q8_MPP_PQ(k_muse_q8_0_mpp_i8_pq_m16, 16, 64, 4)
ANNUL_METAL_Q8_MPP_PQ(k_muse_q8_0_mpp_i8_pq_m32, 32, 64, 4)
ANNUL_METAL_Q8_MPP_PQ(k_muse_q8_0_mpp_i8_pq_m64, 64, 64, 4)
#undef ANNUL_METAL_Q8_MPP_PQ
#endif

// Portable Apple7-10 Q8_0 activation quantizers (1 simdgroup = 32 elements = 1 block).
struct MuseQ8QuantActArgs {
  device const ushort* x_raw;
  device char*         x_qs;
  device float*        x_d;
  int                  M;
  int                  K;
};

template <bool kIsBf16>
inline void muse_q8_0_quant_act_body(
    constant MuseQ8QuantActArgs& a, uint3 tgid, uint lane, uint sg) {
  const int nblk = a.K >> 5;
  const int blk = int(tgid.x) * 4 + int(sg);
  const int m = int(tgid.y);
  if (blk >= nblk || m >= a.M) return;
  const ulong idx = ulong(m) * ulong(a.K) + ulong((blk << 5) + int(lane));
  const ushort u = a.x_raw[idx];
  const float xf = kIsBf16 ? bf16_to_f32(u) : float(as_type<half>(u));
  const float amax = simd_max(fabs(xf));
  float dx = 0.0f;
  int q = 0;
  if (amax > 0.0f) {
    dx = amax * (1.0f / 127.0f);
    q = clamp(int(rint(xf * (127.0f / amax))), -127, 127);
  }
  a.x_qs[idx] = char(q);
  if (lane == 0u) a.x_d[ulong(m) * ulong(nblk) + ulong(blk)] = dx;
}

kernel void k_muse_q8_0_quant_f16(
    constant MuseQ8QuantActArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  muse_q8_0_quant_act_body<false>(a, tgid, lane, sg);
}

kernel void k_muse_q8_0_quant_bf16(
    constant MuseQ8QuantActArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  muse_q8_0_quant_act_body<true>(a, tgid, lane, sg);
}

// Fast barrier-free Q8_0 multi-row GEMV (M=2..4, 4 output rows/sg) beating MPP M=16 by 2.6x at M=2.
struct MuseQ8Dot4Args {
  device const uchar*  W_qs;
  device const ushort* W_d;
  int                  d_stride;
  device const uchar*  X_qs;
  device const float*  X_d;
  device float*        Y;
  int                  M;
  int                  N;
  int                  K;
  int                  add_res;
};

kernel void k_muse_q8_0_dot4_m4_n4(
    constant MuseQ8Dot4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n0 = (int(tgid.x) * 4 + int(sg)) * 4;
  const int m0 = int(tgid.y) * 4;
  if (n0 >= a.N || m0 >= a.M) return;
  const int nblk = a.K >> 5;
  const ulong rq = ulong(a.K) >> 4;
  const int blk_off = int(lane >> 1u);
  const int half_i = int(lane & 1u);
  const int m_cnt = min(4, a.M - m0);
  float acc[4][4] = {{0.0f}};
  device const uint4* xq_base = (device const uint4*)a.X_qs;
  for (int b = blk_off; b < nblk; b += 16) {
    const int idx = (b << 1) + half_i;
    uint4 wv[4];
    float wd[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int nr = min(n0 + r, a.N - 1);
      wv[r] = ((device const uint4*)(a.W_qs + ulong(nr) * ulong(a.K)))[idx];
      wd[r] = f16_to_f32(a.W_d[ulong(nr) * ulong(a.d_stride) + ulong(b)]);
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      if (m < m_cnt) {
        const uint4 xv = xq_base[ulong(m0 + m) * rq + ulong(idx)];
        const float xd = a.X_d[ulong(m0 + m) * ulong(nblk) + ulong(b)];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          acc[r][m] = fma(wd[r] * xd, float(muse_dot_i8x16(wv[r], xv)), acc[r][m]);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int nr = n0 + r;
    if (nr < a.N) {
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (m < m_cnt) {
          const float s = simd_sum(acc[r][m]);
          if (lane == 0u) {
            const ulong oi = ulong(m0 + m) * ulong(a.N) + ulong(nr);
            a.Y[oi] = (a.add_res != 0) ? (a.Y[oi] + s) : s;
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 8. Muse Glimmer 1.5 Gated Loop-Sidecar Kernels (4-Site GlimmerLoopCtrls)
//    Clean-room Apache-2.0 Metal ports matching muse_aql_kernels.hpp ABIs:
//    - 5-arg k_muse_loop_ctrl_down_reduce (partials, out_z, M, R, k_splits)
//    - 14-arg k_muse_loop_copy_kv_rows (TQ4 / TQ8K / FP16 raw row copy)
//    - Single-pass k_muse_loop_messages reading states[s] once for all 4 sites
// ---------------------------------------------------------------------------

struct MuseLoopCopyRmsArgs {
  device const float* src;
  device float*       dst_copy;
  device float*       dst_state;
  int                 state_idx;
  int                 M;
  int                 D;
  float               eps;
};

// Grid: (M, 1, 1), Block: 256.
kernel void k_muse_loop_copy_rms(
    constant MuseLoopCopyRmsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M || a.D <= 0) return;

  const bool vec4_ok = ((a.D & 3) == 0);
  const ulong row_off = ulong(m) * ulong(a.D);
  device const float* x = a.src + row_off;
  const int d4 = a.D >> 2;

  float ss = 0.0f;
  if (a.dst_copy != nullptr) {
    device float* cp = a.dst_copy + row_off;
    if (vec4_ok) {
      device const float4* x4 = reinterpret_cast<device const float4*>(x);
      device float4* c4 = reinterpret_cast<device float4*>(cp);
      for (int c = int(tid); c < d4; c += 256) {
        const float4 v = x4[c];
        c4[c] = v;
        ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));
      }
    } else {
      for (int c = int(tid); c < a.D; c += 256) {
        const float v = x[c];
        cp[c] = v;
        ss = fma(v, v, ss);
      }
    }
  } else if (a.dst_state != nullptr) {
    if (vec4_ok) {
      device const float4* x4 = reinterpret_cast<device const float4*>(x);
      for (int c = int(tid); c < d4; c += 256) {
        const float4 v = x4[c];
        ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));
      }
    } else {
      for (int c = int(tid); c < a.D; c += 256) {
        const float v = x[c];
        ss = fma(v, v, ss);
      }
    }
  }
  if (a.dst_state == nullptr) return;

  threadgroup float s_sum[8];
  const float tot = metal_tg_sum256(ss, s_sum, lane, sg);
  const float inv = rsqrt(tot / float(a.D) + a.eps);
  device float* st = a.dst_state + (ulong(a.state_idx) * ulong(a.M) + ulong(m)) * ulong(a.D);
  if (vec4_ok) {
    device const float4* x4 = reinterpret_cast<device const float4*>(x);
    device float4* st4 = reinterpret_cast<device float4*>(st);
    for (int c = int(tid); c < d4; c += 256) {
      st4[c] = x4[c] * inv;
    }
  } else {
    for (int c = int(tid); c < a.D; c += 256) {
      st[c] = x[c] * inv;
    }
  }
}

struct MuseLoopMessagesArgs {
  device const float* states;
  device const float* query;
  device float*       out_msgs;
  int                 M;
  int                 S;
  int                 D;
};

// Single-pass message mixing: reads states[s, m, :] once across all 4 queries.
// Grid: (M, 1, 1), Block: 256.
kernel void k_muse_loop_messages(
    constant MuseLoopMessagesArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M || a.S <= 0 || a.S > 64 || a.D <= 0) return;

  const bool vec4_ok = ((a.D & 3) == 0);
  const int d4 = a.D >> 2;
  const float scale = rsqrt(float(a.D));
  threadgroup float sRed[4][8];
  threadgroup float sW[4][64];

  device const float* q0_s = a.query + 0ul * ulong(a.D);
  device const float* q1_s = a.query + 1ul * ulong(a.D);
  device const float* q2_s = a.query + 2ul * ulong(a.D);
  device const float* q3_s = a.query + 3ul * ulong(a.D);

  for (int s = 0; s < a.S; ++s) {
    device const float* st = a.states + (ulong(s) * ulong(a.M) + ulong(m)) * ulong(a.D);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (vec4_ok) {
      device const float4* st4 = reinterpret_cast<device const float4*>(st);
      device const float4* q4_0 = reinterpret_cast<device const float4*>(q0_s);
      device const float4* q4_1 = reinterpret_cast<device const float4*>(q1_s);
      device const float4* q4_2 = reinterpret_cast<device const float4*>(q2_s);
      device const float4* q4_3 = reinterpret_cast<device const float4*>(q3_s);
      for (int i = int(tid); i < d4; i += 256) {
        const float4 sv = st4[i];
        const float4 q0 = q4_0[i];
        const float4 q1 = q4_1[i];
        const float4 q2 = q4_2[i];
        const float4 q3 = q4_3[i];
        d0 = fma(sv.x, q0.x, fma(sv.y, q0.y, fma(sv.z, q0.z, fma(sv.w, q0.w, d0))));
        d1 = fma(sv.x, q1.x, fma(sv.y, q1.y, fma(sv.z, q1.z, fma(sv.w, q1.w, d1))));
        d2 = fma(sv.x, q2.x, fma(sv.y, q2.y, fma(sv.z, q2.z, fma(sv.w, q2.w, d2))));
        d3 = fma(sv.x, q3.x, fma(sv.y, q3.y, fma(sv.z, q3.z, fma(sv.w, q3.w, d3))));
      }
    } else {
      for (int i = int(tid); i < a.D; i += 256) {
        const float sv = st[i];
        d0 = fma(sv, q0_s[i], d0);
        d1 = fma(sv, q1_s[i], d1);
        d2 = fma(sv, q2_s[i], d2);
        d3 = fma(sv, q3_s[i], d3);
      }
    }
    d0 = simd_sum(d0);
    d1 = simd_sum(d1);
    d2 = simd_sum(d2);
    d3 = simd_sum(d3);
    if (lane == 0u) {
      sRed[0][sg] = d0;
      sRed[1][sg] = d1;
      sRed[2][sg] = d2;
      sRed[3][sg] = d3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) {
      float tot = 0.0f;
      for (int w = 0; w < 8; ++w) tot += sRed[tid][w];
      sW[tid][s] = tot * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid < 4u) {
    const uint c = tid;
    float mx = sW[c][0];
    for (int s = 1; s < a.S; ++s) mx = max(mx, sW[c][s]);
    float sum = 0.0f;
    for (int s = 0; s < a.S; ++s) {
      const float e = exp(sW[c][s] - mx);
      sW[c][s] = e;
      sum += e;
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : (1.0f / float(a.S));
    for (int s = 0; s < a.S; ++s) sW[c][s] *= inv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (vec4_ok) {
    for (int i = int(tid); i < d4; i += 256) {
      float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
      for (int s = 0; s < a.S; ++s) {
        device const float4* st4 = reinterpret_cast<device const float4*>(
            a.states + (ulong(s) * ulong(a.M) + ulong(m)) * ulong(a.D));
        const float4 v = st4[i];
        acc0 = fma(float4(sW[0][s]), v, acc0);
        acc1 = fma(float4(sW[1][s]), v, acc1);
        acc2 = fma(float4(sW[2][s]), v, acc2);
        acc3 = fma(float4(sW[3][s]), v, acc3);
      }
      reinterpret_cast<device float4*>(a.out_msgs + (0ul * ulong(a.M) + ulong(m)) * ulong(a.D))[i] = acc0;
      reinterpret_cast<device float4*>(a.out_msgs + (1ul * ulong(a.M) + ulong(m)) * ulong(a.D))[i] = acc1;
      reinterpret_cast<device float4*>(a.out_msgs + (2ul * ulong(a.M) + ulong(m)) * ulong(a.D))[i] = acc2;
      reinterpret_cast<device float4*>(a.out_msgs + (3ul * ulong(a.M) + ulong(m)) * ulong(a.D))[i] = acc3;
    }
  } else {
    for (int i = int(tid); i < a.D; i += 256) {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (int s = 0; s < a.S; ++s) {
        const float v = a.states[(ulong(s) * ulong(a.M) + ulong(m)) * ulong(a.D) + ulong(i)];
        a0 = fma(sW[0][s], v, a0);
        a1 = fma(sW[1][s], v, a1);
        a2 = fma(sW[2][s], v, a2);
        a3 = fma(sW[3][s], v, a3);
      }
      a.out_msgs[(0ul * ulong(a.M) + ulong(m)) * ulong(a.D) + ulong(i)] = a0;
      a.out_msgs[(1ul * ulong(a.M) + ulong(m)) * ulong(a.D) + ulong(i)] = a1;
      a.out_msgs[(2ul * ulong(a.M) + ulong(m)) * ulong(a.D) + ulong(i)] = a2;
      a.out_msgs[(3ul * ulong(a.M) + ulong(m)) * ulong(a.D) + ulong(i)] = a3;
    }
  }
}

struct MuseLoopCtrlPrepArgs {
  device const float* x;
  device const float* msg;
  device float*       out_cat;
  int                 M;
  int                 D;
  float               eps;
};

// Grid: (M, 1, 1), Block: 256.
kernel void k_muse_loop_ctrl_prep(
    constant MuseLoopCtrlPrepArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M || a.D <= 0) return;

  const bool vec4_ok = ((a.D & 3) == 0);
  const int d4 = a.D >> 2;
  device const float* xs = a.x + ulong(m) * ulong(a.D);
  device const float* ms = a.msg + ulong(m) * ulong(a.D);

  float ssx = 0.0f, ssm = 0.0f;
  if (vec4_ok) {
    device const float4* x4 = reinterpret_cast<device const float4*>(xs);
    device const float4* m4 = reinterpret_cast<device const float4*>(ms);
    for (int i = int(tid); i < d4; i += 256) {
      const float4 xv = x4[i];
      const float4 mv = m4[i];
      ssx = fma(xv.x, xv.x, fma(xv.y, xv.y, fma(xv.z, xv.z, fma(xv.w, xv.w, ssx))));
      ssm = fma(mv.x, mv.x, fma(mv.y, mv.y, fma(mv.z, mv.z, fma(mv.w, mv.w, ssm))));
    }
  } else {
    for (int i = int(tid); i < a.D; i += 256) {
      ssx = fma(xs[i], xs[i], ssx);
      ssm = fma(ms[i], ms[i], ssm);
    }
  }
  ssx = simd_sum(ssx);
  ssm = simd_sum(ssm);
  threadgroup float sX[8], sM[8];
  if (lane == 0u) {
    sX[sg] = ssx;
    sM[sg] = ssm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tx = simd_sum((lane < 8u) ? sX[lane] : 0.0f);
  const float tm = simd_sum((lane < 8u) ? sM[lane] : 0.0f);
  const float ix = rsqrt(tx / float(a.D) + a.eps);
  const float im = rsqrt(tm / float(a.D) + a.eps);

  device float* c0_s = a.out_cat + ulong(m) * (2ul * ulong(a.D));
  device float* c1_s = c0_s + ulong(a.D);
  if (vec4_ok) {
    device const float4* x4 = reinterpret_cast<device const float4*>(xs);
    device const float4* m4 = reinterpret_cast<device const float4*>(ms);
    device float4* c0 = reinterpret_cast<device float4*>(c0_s);
    device float4* c1 = reinterpret_cast<device float4*>(c1_s);
    for (int i = int(tid); i < d4; i += 256) {
      c0[i] = x4[i] * ix;
      c1[i] = m4[i] * im;
    }
  } else {
    for (int i = int(tid); i < a.D; i += 256) {
      c0_s[i] = xs[i] * ix;
      c1_s[i] = ms[i] * im;
    }
  }
}

struct MuseLoopCtrlDownArgs {
  device const float* cat;
  device const float* down_w;
  device float*       out_z;
  int                 M;
  int                 R;
  int                 two_D;
};

// Grid: (R, M, 1), Block: 128.
kernel void k_muse_loop_ctrl_down(
    constant MuseLoopCtrlDownArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.x);
  const int m = int(tgid.y);
  if (r >= a.R || m >= a.M || a.two_D <= 0) return;

  const bool vec4_ok = ((a.two_D & 3) == 0);
  const int k4 = a.two_D >> 2;
  device const float* cs = a.cat + ulong(m) * ulong(a.two_D);
  device const float* ws = a.down_w + ulong(r) * ulong(a.two_D);

  float acc = 0.0f;
  if (vec4_ok) {
    device const float4* c4 = reinterpret_cast<device const float4*>(cs);
    device const float4* w4 = reinterpret_cast<device const float4*>(ws);
    for (int i = int(tid); i < k4; i += 128) {
      const float4 cv = c4[i];
      const float4 wv = w4[i];
      acc = fma(cv.x, wv.x, fma(cv.y, wv.y, fma(cv.z, wv.z, fma(cv.w, wv.w, acc))));
    }
  } else {
    for (int i = int(tid); i < a.two_D; i += 128) {
      acc = fma(cs[i], ws[i], acc);
    }
  }
  acc = simd_sum(acc);
  threadgroup float sRed[4];
  if (lane == 0u) sRed[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    a.out_z[ulong(m) * ulong(a.R) + ulong(r)] = sRed[0] + sRed[1] + sRed[2] + sRed[3];
  }
}

template <bool kSplitK>
inline void muse_loop_ctrl_down_m32_impl(
    constant MuseLoopCtrlDownArgs& a,
    uint3 tgid, uint3 grid, uint tid,
    threadgroup float (*sCat)[33],
    threadgroup float (*sW)[33]) {
  const int r_base = int(tgid.x) * 8;
  const int m_base = int(tgid.y) * 32;
  if (r_base >= a.R || m_base >= a.M) return;

  const int out_mr = int(tid >> 3u);
  const int out_rr = int(tid & 7u);
  const int w_rr = int(tid >> 5u);
  const int w_kk = int(tid & 31u);
  const int c_mr = int(tid >> 3u);
  const int c_k4 = int(tid & 7u);

  const int c_gm = m_base + c_mr;
  const int w_gr = r_base + w_rr;
  const bool c_valid_m = (c_gm < a.M);
  const bool w_valid_r = (w_gr < a.R);
  device const float* cat_row = c_valid_m ? (a.cat + ulong(c_gm) * ulong(a.two_D)) : nullptr;
  device const float* w_row = w_valid_r ? (a.down_w + ulong(w_gr) * ulong(a.two_D)) : nullptr;

  int k_beg = 0;
  int k_end = a.two_D;
  if (kSplitK) {
    const int k_splits = int(grid.z);
    const int k_sid = int(tgid.z);
    const int n_k32 = (a.two_D + 31) >> 5;
    const int chunk_k32 = (n_k32 + k_splits - 1) / k_splits;
    k_beg = min(a.two_D, (k_sid * chunk_k32) << 5);
    k_end = min(a.two_D, ((k_sid + 1) * chunk_k32) << 5);
  }

  float acc = 0.0f;
  const bool cat_vec4_ok = ((a.two_D & 3) == 0);
  for (int k0 = k_beg; k0 < k_end; k0 += 32) {
    const int kc = k0 + (c_k4 << 2);
    if (cat_vec4_ok && c_valid_m && (kc + 3 < k_end)) {
      const float4 v = *reinterpret_cast<device const float4*>(cat_row + kc);
      sCat[c_mr][(c_k4 << 2) + 0] = v.x;
      sCat[c_mr][(c_k4 << 2) + 1] = v.y;
      sCat[c_mr][(c_k4 << 2) + 2] = v.z;
      sCat[c_mr][(c_k4 << 2) + 3] = v.w;
    } else {
      for (int j = 0; j < 4; ++j) {
        sCat[c_mr][(c_k4 << 2) + j] = (c_valid_m && (kc + j < k_end)) ? cat_row[kc + j] : 0.0f;
      }
    }
    const int kw = k0 + w_kk;
    sW[w_rr][w_kk] = (w_valid_r && (kw < k_end)) ? w_row[kw] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll 4
    for (int k = 0; k < 32; ++k) {
      acc = fma(sCat[out_mr][k], sW[out_rr][k], acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int gm = m_base + out_mr;
  const int gr = r_base + out_rr;
  if (gm < a.M && gr < a.R) {
    const ulong base_off = kSplitK ? (ulong(tgid.z) * ulong(a.M) * ulong(a.R)) : 0ul;
    a.out_z[base_off + ulong(gm) * ulong(a.R) + ulong(gr)] = acc;
  }
}

// Grid: ((R + 7) / 8, (M + 31) / 32, 1), Block: 256.
kernel void k_muse_loop_ctrl_down_m32(
    constant MuseLoopCtrlDownArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  threadgroup float sCat[32][33];
  threadgroup float sW[8][33];
  muse_loop_ctrl_down_m32_impl<false>(a, tgid, grid, tid, sCat, sW);
}

// Grid: ((R + 7) / 8, (M + 31) / 32, k_splits), Block: 256.
kernel void k_muse_loop_ctrl_down_m32_splitk(
    constant MuseLoopCtrlDownArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  threadgroup float sCat[32][33];
  threadgroup float sW[8][33];
  muse_loop_ctrl_down_m32_impl<true>(a, tgid, grid, tid, sCat, sW);
}

struct MuseLoopCtrlDownReduceArgs {
  device const float* partials;
  device float*       out_z;
  int                 M;
  int                 R;
  int                 k_splits;
};

// 5-arg AQL ABI: Grid: ((M * R + 255) / 256, 1, 1), Block: 256.
kernel void k_muse_loop_ctrl_down_reduce(
    constant MuseLoopCtrlDownReduceArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int total = a.M * a.R;
  const int idx = int(tgid.x) * 256 + int(tid);
  if (idx >= total) return;
  float sum = 0.0f;
  for (int s = 0; s < a.k_splits; ++s) {
    sum += a.partials[ulong(s) * ulong(total) + ulong(idx)];
  }
  a.out_z[idx] = sum;
}

struct MuseLoopCtrlApplyArgs {
  device const float* x;
  device const float* msg;
  device const float* z;
  device const float* gain_w;
  device const float* forget_w;
  device float*       out;
  int                 M;
  int                 D;
  int                 R;
};

// Grid: ((D + 3) / 4, M, 1), Block: 128.
kernel void k_muse_loop_ctrl_apply(
    constant MuseLoopCtrlApplyArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int d = int(tgid.x) * 4 + int(sg);
  const int m = int(tgid.y);
  if (d >= a.D || m >= a.M) return;

  device const float* zm = a.z + ulong(m) * ulong(a.R);
  device const float* gw = a.gain_w + ulong(d) * ulong(a.R);
  device const float* fw = a.forget_w + ulong(d) * ulong(a.R);
  float g_lin = 0.0f, f_lin = 0.0f;
  for (int r = int(lane); r < a.R; r += 32) {
    const float zv = zm[r];
    g_lin = fma(zv, gw[r], g_lin);
    f_lin = fma(zv, fw[r], f_lin);
  }
  g_lin = simd_sum(g_lin);
  f_lin = simd_sum(f_lin);
  if (lane == 0u) {
    const ulong idx = ulong(m) * ulong(a.D) + ulong(d);
    const float xv = a.x[idx];
    const float mv = a.msg[idx];
    const float g = precise::tanh(g_lin);
    const float f = precise::tanh(f_lin);
    a.out[idx] = xv - f * xv + g * mv;
  }
}

// Grid: ((D + 31) / 32, (M + 31) / 32, 1), Block: 256.
kernel void k_muse_loop_ctrl_apply_m32(
    constant MuseLoopCtrlApplyArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int d_base = int(tgid.x) * 32;
  const int m_base = int(tgid.y) * 32;
  if (d_base >= a.D || m_base >= a.M) return;

  const int mr0 = int(tid >> 5u);
  const int dc = int(tid & 31u);
  const int gd = d_base + dc;

  threadgroup float sZ[32][33];
  threadgroup float sG[32][33];
  threadgroup float sF[32][33];

  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

  for (int r0 = 0; r0 < a.R; r0 += 32) {
    const int rc = r0 + dc;
    const bool r_ok = (rc < a.R);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int loc = mr0 + j * 8;
      const int gm = m_base + loc;
      const int d_ld = d_base + loc;
      sZ[loc][dc] = (gm < a.M && r_ok) ? a.z[ulong(gm) * ulong(a.R) + ulong(rc)] : 0.0f;
      sG[loc][dc] = (d_ld < a.D && r_ok) ? a.gain_w[ulong(d_ld) * ulong(a.R) + ulong(rc)] : 0.0f;
      sF[loc][dc] = (d_ld < a.D && r_ok) ? a.forget_w[ulong(d_ld) * ulong(a.R) + ulong(rc)] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int r_lim = min(32, a.R - r0);
    for (int r = 0; r < r_lim; ++r) {
      const float gw = sG[dc][r];
      const float fw = sF[dc][r];
      const float z0 = sZ[mr0 +  0][r];
      const float z1 = sZ[mr0 +  8][r];
      const float z2 = sZ[mr0 + 16][r];
      const float z3 = sZ[mr0 + 24][r];
      g0 = fma(z0, gw, g0); f0 = fma(z0, fw, f0);
      g1 = fma(z1, gw, g1); f1 = fma(z1, fw, f1);
      g2 = fma(z2, gw, g2); f2 = fma(z2, fw, f2);
      g3 = fma(z3, gw, g3); f3 = fma(z3, fw, f3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (gd < a.D) {
    const float gv[4] = {g0, g1, g2, g3};
    const float fv[4] = {f0, f1, f2, f3};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int gm = m_base + mr0 + j * 8;
      if (gm < a.M) {
        const ulong idx = ulong(gm) * ulong(a.D) + ulong(gd);
        const float xv = a.x[idx];
        const float mv = a.msg[idx];
        const float g = precise::tanh(gv[j]);
        const float f = precise::tanh(fv[j]);
        a.out[idx] = xv - f * xv + g * mv;
      }
    }
  }
}

struct MuseLoopRelDeltaArgs {
  device const float* cur_states;
  device const float* prev_states;
  device float*       out_deltas;
  int                 M;
  int                 D;
};

// Grid: (M, 1, 1), Block: 256.
kernel void k_muse_loop_rel_delta(
    constant MuseLoopRelDeltaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M || a.D <= 0) return;

  const bool vec4_ok = ((a.D & 3) == 0);
  const int d4 = a.D >> 2;
  const ulong row_off = ulong(m) * ulong(a.D);
  device const float* cs = a.cur_states + row_off;
  device const float* ps = a.prev_states + row_off;

  float diff_sq = 0.0f;
  float cur_sq = 0.0f;
  if (vec4_ok) {
    device const float4* c4 = reinterpret_cast<device const float4*>(cs);
    device const float4* p4 = reinterpret_cast<device const float4*>(ps);
    for (int i = int(tid); i < d4; i += 256) {
      const float4 cv = c4[i];
      const float4 pv = p4[i];
      const float4 dv = cv - pv;
      diff_sq = fma(dv.x, dv.x, fma(dv.y, dv.y, fma(dv.z, dv.z, fma(dv.w, dv.w, diff_sq))));
      cur_sq = fma(cv.x, cv.x, fma(cv.y, cv.y, fma(cv.z, cv.z, fma(cv.w, cv.w, cur_sq))));
    }
  } else {
    for (int i = int(tid); i < a.D; i += 256) {
      const float cv = cs[i];
      const float dv = cv - ps[i];
      diff_sq = fma(dv, dv, diff_sq);
      cur_sq = fma(cv, cv, cur_sq);
    }
  }
  diff_sq = simd_sum(diff_sq);
  cur_sq = simd_sum(cur_sq);
  threadgroup float sDiff[8], sCur[8];
  if (lane == 0u) {
    sDiff[sg] = diff_sq;
    sCur[sg] = cur_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float td = 0.0f, tc = 0.0f;
    for (int w = 0; w < 8; ++w) {
      td += sDiff[w];
      tc += sCur[w];
    }
    a.out_deltas[m] = sqrt(td) / (sqrt(tc) + 1e-6f);
  }
}

struct MuseLoopCopyKvRowsArgs {
  device const uchar* src_k_single;
  device const uchar* src_v_single;
  device uchar*       dst_k_single;
  device uchar*       dst_v_single;
  device const ulong* src_k_ptrs;
  device const ulong* src_v_ptrs;
  device const ulong* dst_k_ptrs;
  device const ulong* dst_v_ptrs;
  device const int*   dev_kv_pos;
  device const int*   dev_base_pos;
  int                 pos0;
  int                 M;
  int                 row_bytes;
  int                 swa_ring_cap;
  int                 full_page_toks;
};

// 15-arg Metal ABI (adds full_page_toks for indirect elastic full-KV page tables):
// Grid: (M, 1, 1), Block: 128.
kernel void k_muse_loop_copy_kv_rows(
    constant MuseLoopCopyKvRowsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M || a.row_bytes <= 0) return;

  const int base_p = (a.dev_base_pos != nullptr) ? (*a.dev_base_pos) : a.pos0;
  const int kv_pos = (a.dev_kv_pos != nullptr) ? a.dev_kv_pos[m] : (base_p + m);
  const int page_toks = (a.swa_ring_cap > 0) ? 0 : a.full_page_toks;
  device const uchar* sk_base = (a.src_k_ptrs != nullptr) ? (device const uchar*)(a.src_k_ptrs[m]) : a.src_k_single;
  device const uchar* sv_base = (a.src_v_ptrs != nullptr) ? (device const uchar*)(a.src_v_ptrs[m]) : a.src_v_single;
  device uchar* dk_base = (a.dst_k_ptrs != nullptr) ? (device uchar*)(a.dst_k_ptrs[m]) : a.dst_k_single;
  device uchar* dv_base = (a.dst_v_ptrs != nullptr) ? (device uchar*)(a.dst_v_ptrs[m]) : a.dst_v_single;
  if (sk_base == nullptr || dk_base == nullptr) return;
  device const uchar* sk = muse_kv_row_ro_bytes(sk_base, kv_pos, a.row_bytes, a.swa_ring_cap, page_toks);
  device uchar* dk = muse_kv_row_rw_bytes(dk_base, kv_pos, a.row_bytes, a.swa_ring_cap, page_toks);
  const bool have_v = (sv_base != nullptr && dv_base != nullptr);
  device const uchar* sv = have_v ? muse_kv_row_ro_bytes(sv_base, kv_pos, a.row_bytes, a.swa_ring_cap, page_toks) : sk;
  device uchar* dv = have_v ? muse_kv_row_rw_bytes(dv_base, kv_pos, a.row_bytes, a.swa_ring_cap, page_toks) : dk;
  const bool copy_v = have_v && (dv != dk);

  const bool aligned16 =
      (((ulong(sk) | ulong(sv) | ulong(dk) | ulong(dv) | ulong(a.row_bytes)) & 15ul) == 0ul);
  if (aligned16) {
    const int n16 = a.row_bytes >> 4;
    device const uint4* sk4 = reinterpret_cast<device const uint4*>(sk);
    device const uint4* sv4 = reinterpret_cast<device const uint4*>(sv);
    device uint4* dk4 = reinterpret_cast<device uint4*>(dk);
    device uint4* dv4 = reinterpret_cast<device uint4*>(dv);
    for (int i = int(tid); i < n16; i += 128) {
      dk4[i] = sk4[i];
      if (copy_v) dv4[i] = sv4[i];
    }
  } else {
    for (int i = int(tid); i < a.row_bytes; i += 128) {
      dk[i] = sk[i];
      if (copy_v) dv[i] = sv[i];
    }
  }
}

struct MuseLoopGatherRowsArgs {
  device const float* src;
  device float*       dst;
  device const int*   idx;
  int                 M_act;
  int                 D;
};

// Grid: (M_act, 1, 1), Block: 256.
kernel void k_muse_loop_gather_rows_f32(
    constant MuseLoopGatherRowsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int i = int(tgid.x);
  if (i >= a.M_act || a.D <= 0) return;
  const int src_row = a.idx[i];
  device const float* s = a.src + ulong(src_row) * ulong(a.D);
  device float* d = a.dst + ulong(i) * ulong(a.D);
  if ((a.D & 3) == 0) {
    const int d4 = a.D >> 2;
    device const float4* s4 = reinterpret_cast<device const float4*>(s);
    device float4* d4p = reinterpret_cast<device float4*>(d);
    for (int c = int(tid); c < d4; c += 256) d4p[c] = s4[c];
  } else {
    for (int c = int(tid); c < a.D; c += 256) d[c] = s[c];
  }
}

struct MuseLoopScatterRowsArgs {
  device const float* src;
  device float*       dst_f32;
  device half*        dst_f16;
  device const int*   idx;
  int                 M_act;
  int                 D;
  int                 dst_stride;
};

// Grid: (M_act, 1, 1), Block: 256.
kernel void k_muse_loop_scatter_rows(
    constant MuseLoopScatterRowsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int i = int(tgid.x);
  if (i >= a.M_act || a.D <= 0) return;
  const int dst_row = a.idx[i];
  device const float* s = a.src + ulong(i) * ulong(a.D);
  const ulong dst_off = ulong(dst_row) * ulong(a.dst_stride);
  if (a.dst_f32 != nullptr && a.dst_f16 == nullptr && ((a.D & 3) == 0) && ((a.dst_stride & 3) == 0)) {
    const int d4 = a.D >> 2;
    device const float4* s4 = reinterpret_cast<device const float4*>(s);
    device float4* d4p = reinterpret_cast<device float4*>(a.dst_f32 + dst_off);
    for (int c = int(tid); c < d4; c += 256) d4p[c] = s4[c];
    return;
  }
  device float* df = (a.dst_f32 != nullptr) ? (a.dst_f32 + dst_off) : nullptr;
  device half* dh = (a.dst_f16 != nullptr) ? (a.dst_f16 + dst_off) : nullptr;
  for (int c = int(tid); c < a.D; c += 256) {
    const float v = s[c];
    if (df != nullptr) df[c] = v;
    if (dh != nullptr) dh[c] = half(v);
  }
}
