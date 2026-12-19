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

// Zero-LUT exact ALU decode of OCP MXFP4 E2M1 nibble (2x magnitude) -> IEEE-754 half.
// Magnitudes {0,1,2,3,4,6,8,12} have FP16 high bytes {0x00,0x3C,0x40,0x42,0x44,0x46,0x48,0x4A}.
inline half muse_mxfp4_nib_to_half2x(uint n) {
  const uint m = n & 7u;
  const uint hi_byte = (m >= 4u)
      ? ((0x4a484644u >> ((m - 4u) * 8u)) & 0xffu)
      : ((0x42403c00u >> (m * 8u)) & 0xffu);
  const ushort bits = ushort((hi_byte << 8u) | ((n & 8u) << 12u));
  return as_type<half>(bits);
}

inline half2 muse_mxfp4_byte_to_half2x(uint byte_val) {
  return half2(muse_mxfp4_nib_to_half2x(byte_val & 0xfu),
               muse_mxfp4_nib_to_half2x((byte_val >> 4u) & 0xfu));
}

inline float muse_dot_mxfp4_u32_f16x8(uint b4, half4 x0, half4 x1) {
  const half2 w0 = muse_mxfp4_byte_to_half2x(b4 & 0xffu);
  const half2 w1 = muse_mxfp4_byte_to_half2x((b4 >> 8u) & 0xffu);
  const half2 w2 = muse_mxfp4_byte_to_half2x((b4 >> 16u) & 0xffu);
  const half2 w3 = muse_mxfp4_byte_to_half2x((b4 >> 24u) & 0xffu);
  float s = float(w0.x) * float(x0.x) + float(w0.y) * float(x0.y);
  s = fma(float(w1.x), float(x0.z), fma(float(w1.y), float(x0.w), s));
  s = fma(float(w2.x), float(x1.x), fma(float(w2.y), float(x1.y), s));
  s = fma(float(w3.x), float(x1.z), fma(float(w3.y), float(x1.w), s));
  return s;
}

inline void muse_unpack_mxfp4_u32_to_half(uint b4, threadgroup half* dst) {
  const half2 w0 = muse_mxfp4_byte_to_half2x(b4 & 0xffu);
  const half2 w1 = muse_mxfp4_byte_to_half2x((b4 >> 8u) & 0xffu);
  const half2 w2 = muse_mxfp4_byte_to_half2x((b4 >> 16u) & 0xffu);
  const half2 w3 = muse_mxfp4_byte_to_half2x((b4 >> 24u) & 0xffu);
  dst[0] = w0.x; dst[1] = w0.y;
  dst[2] = w1.x; dst[3] = w1.y;
  dst[4] = w2.x; dst[5] = w2.y;
  dst[6] = w3.x; dst[7] = w3.y;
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
inline device ushort* muse_kv_row_rw(
    device ushort* base, int t, int kvdim, int swa_cap, int full_page_toks) {
  if (swa_cap > 0) {
    return base + ulong(t % swa_cap) * ulong(kvdim);
  }
  if (full_page_toks > 0) {
    device const ulong* ptbl = (device const ulong*)base;
    const int pg = t / full_page_toks;
    const int off = t % full_page_toks;
    return (device ushort*)ptbl[pg] + ulong(off) * ulong(kvdim);
  }
  return base + ulong(t) * ulong(kvdim);
}

inline device const ushort* muse_kv_row_ro(
    device const ushort* base, int t, int kvdim, int swa_cap, int full_page_toks) {
  if (swa_cap > 0) {
    return base + ulong(t % swa_cap) * ulong(kvdim);
  }
  if (full_page_toks > 0) {
    device const ulong* ptbl = (device const ulong*)base;
    const int pg = t / full_page_toks;
    const int off = t % full_page_toks;
    return (device const ushort*)ptbl[pg] + ulong(off) * ulong(kvdim);
  }
  return base + ulong(t) * ulong(kvdim);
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

kernel void k_muse_centered_rmsnorm(
    constant MuseCenteredRmsNormArgs& a [[buffer(0)]],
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
  for (int c = int(tid); c < a.D; c += 256) {
    const float y = xm[c] * inv * (1.0f + a.w[c]);
    if (ym != nullptr) ym[c] = y;
    if (yf != nullptr) yf[c] = f32_to_f16(y);
    if (yb != nullptr) yb[c] = f32_to_bf16(y);
  }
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
// 4. OCP MXFP4 GEMV (M = 1, 1 row/simdgroup = 4 rows/tg, 512B coalesced bursts).
// Grid: ((N + 3) / 4, 1, 1), Block: 128.
// ---------------------------------------------------------------------------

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
  const int row = int(tgid.x) * 4 + int(sg);
  if (row >= a.N) return;

  const int nblk = a.K >> 5;
  device const uint4* wrow = (device const uint4*)(a.w_qs + ulong(row) * ulong(nblk) * 16ul);
  device const uchar* srow = a.w_sc + ulong(row) * ulong(a.sc_stride);
  device const half4* xh4 = (device const half4*)a.x_f16;

  float acc = 0.0f;
  for (int b = int(lane); b < nblk; b += 32) {
    const uint4 wq = wrow[b];
    const float hs = muse_mxfp4_half_scale(srow[b]);
    const int xb = b << 3;
    float bs = muse_dot_mxfp4_u32_f16x8(wq.x, xh4[xb + 0], xh4[xb + 1]);
    bs += muse_dot_mxfp4_u32_f16x8(wq.y, xh4[xb + 2], xh4[xb + 3]);
    bs += muse_dot_mxfp4_u32_f16x8(wq.z, xh4[xb + 4], xh4[xb + 5]);
    bs += muse_dot_mxfp4_u32_f16x8(wq.w, xh4[xb + 6], xh4[xb + 7]);
    acc = fma(hs, bs, acc);
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    a.y[row] = (a.add_res != 0) ? (a.y[row] + acc) : acc;
  }
}

// ---------------------------------------------------------------------------
// 4B. Coalesced OCP MXFP4 Multi-Row GEMV (M = 2..4, up to 8 rows/tile).
// Grid: ((N + 3) / 4, (M + 7) / 8, 1), Block: 128.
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

kernel void k_muse_mxfp4_wmma16(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int row = int(tgid.x) * 4 + int(sg);
  const int m_base = int(tgid.y) * 8;
  const int m_cnt = min(8, a.M - m_base);
  if (row >= a.N || m_cnt <= 0) return;

  const int nblk = a.K >> 5;
  device const uint4* wrow = (device const uint4*)(a.w_qs + ulong(row) * ulong(nblk) * 16ul);
  device const uchar* srow = a.w_sc + ulong(row) * ulong(a.sc_stride);
  device const half4* x_base = (device const half4*)(a.x_f16 + ulong(m_base) * ulong(a.K));
  const ulong x_stride_h4 = ulong(a.K) >> 2;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int b = int(lane); b < nblk; b += 32) {
    const uint4 wq = wrow[b];
    const float hs = muse_mxfp4_half_scale(srow[b]);
    const int xb = b << 3;
    for (int m = 0; m < m_cnt; ++m) {
      device const half4* xm = x_base + ulong(m) * x_stride_h4 + ulong(xb);
      float bs = muse_dot_mxfp4_u32_f16x8(wq.x, xm[0], xm[1]);
      bs += muse_dot_mxfp4_u32_f16x8(wq.y, xm[2], xm[3]);
      bs += muse_dot_mxfp4_u32_f16x8(wq.z, xm[4], xm[5]);
      bs += muse_dot_mxfp4_u32_f16x8(wq.w, xm[6], xm[7]);
      acc[m] = fma(hs, bs, acc[m]);
    }
  }
  for (int m = 0; m < m_cnt; ++m) {
    const float sum = simd_sum(acc[m]);
    if (lane == 0u) {
      device float& dst = a.y[ulong(m_base + m) * ulong(a.N) + ulong(row)];
      dst = (a.add_res != 0) ? (dst + sum) : sum;
    }
  }
}

// ---------------------------------------------------------------------------
// 4C. Hardware simdgroup_half8x8 -> float8x8 MXFP4 & Q8_0 GEMM (M = 5..16, 128 N/tg).
// Each simdgroup owns 32 independent N-rows (0 cross-simdgroup barriers for B or C!)
// and double-buffered sX[2][16][32] drops threadgroup_barrier from 6 -> 1 per K-block!
// Total threadgroup memory: 14.0 KiB (sX 2 KiB + sW 8 KiB + sC 4 KiB).
// Grid: ((N + 127) / 128, 1, 1), Block: 128.
// ---------------------------------------------------------------------------

inline void muse_metal_wmma16_sg_accum(
    threadgroup const half  (&sX)[16][32],
    threadgroup const half  (&sW_sg)[32][32],
    threadgroup float       (&sC_sg)[8][32],
    float                   wd,
    uint                    lane,
    thread float            (&acc_r)[2][8]) {
  for (int im = 0; im < 2; ++im) {
    simdgroup_float8x8 bacc[4];
    for (int in = 0; in < 4; ++in) {
      bacc[in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    const int wm = im * 8;
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa;
      simdgroup_load(fa, &sX[wm][ks], 32, ulong2(0, 0), false);
      for (int in = 0; in < 4; ++in) {
        simdgroup_half8x8 fb;
        simdgroup_load(fb, &sW_sg[in * 8][ks], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(bacc[in], fa, fb, bacc[in]);
      }
    }
    for (int in = 0; in < 4; ++in) {
      simdgroup_store(bacc[in], &sC_sg[0][in * 8], 32, ulong2(0, 0), false);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < 8; ++r) {
      acc_r[im][r] = fma(wd, sC_sg[r][lane], acc_r[im][r]);
    }
    if (im == 0) simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

inline void muse_metal_wmma16_store_sg(
    device float* y, int M, int N, int sg_n, int add_res,
    uint lane, const thread float (&acc_r)[2][8]) {
  const int gn = sg_n + int(lane);
  if (gn < N) {
    for (int im = 0; im < 2; ++im) {
      for (int r = 0; r < 8; ++r) {
        const int gm = im * 8 + r;
        if (gm < M) {
          const ulong idx = ulong(gm) * ulong(N) + ulong(gn);
          y[idx] = (add_res != 0) ? (y[idx] + acc_r[im][r]) : acc_r[im][r];
        }
      }
    }
  }
}

kernel void k_muse_mxfp4_wmma16_hw(
    constant MuseMxfp4GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 128;
  if (wg_n >= a.N || a.M <= 0) return;

  threadgroup half  sX[2][16][32];
  threadgroup half  sW[4][32][32];
  threadgroup float sC[4][8][32];

  const int nblk = a.K >> 5;
  const int sg_n = wg_n + int(sg) * 32;
  const int gn = sg_n + int(lane);
  float acc_r[2][8];
  for (int im = 0; im < 2; ++im) {
    for (int r = 0; r < 8; ++r) acc_r[im][r] = 0.0f;
  }

  const int xr = int(tid >> 3u);        // 0..15
  const int xc = int(tid & 7u) * 4;     // 0..28 (4 elems/thread)
  device const uint4* wrow = (gn < a.N)
      ? (device const uint4*)(a.w_qs + ulong(gn) * ulong(nblk) * 16ul) : nullptr;
  device const uchar* srow = (gn < a.N)
      ? (a.w_sc + ulong(gn) * ulong(a.sc_stride)) : nullptr;

  for (int b = 0; b < nblk; ++b) {
    const int buf = b & 1;
    const int k0 = b << 5;
    if (xr < a.M) {
      device const half4* xp = (device const half4*)(a.x_f16 + ulong(xr) * ulong(a.K) + ulong(k0 + xc));
      const half4 v = xp[0];
      sX[buf][xr][xc + 0] = v.x; sX[buf][xr][xc + 1] = v.y;
      sX[buf][xr][xc + 2] = v.z; sX[buf][xr][xc + 3] = v.w;
    } else {
      sX[buf][xr][xc + 0] = half(0.0f); sX[buf][xr][xc + 1] = half(0.0f);
      sX[buf][xr][xc + 2] = half(0.0f); sX[buf][xr][xc + 3] = half(0.0f);
    }

    float wd = 0.0f;
    if (wrow != nullptr) {
      wd = muse_mxfp4_half_scale(srow[b]);
      const uint4 wq = wrow[b];
      muse_unpack_mxfp4_u32_to_half(wq.x, &sW[sg][lane][0]);
      muse_unpack_mxfp4_u32_to_half(wq.y, &sW[sg][lane][8]);
      muse_unpack_mxfp4_u32_to_half(wq.z, &sW[sg][lane][16]);
      muse_unpack_mxfp4_u32_to_half(wq.w, &sW[sg][lane][24]);
    } else {
      for (int j = 0; j < 32; ++j) sW[sg][lane][j] = half(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    muse_metal_wmma16_sg_accum(sX[buf], sW[sg], sC[sg], wd, lane, acc_r);
  }

  muse_metal_wmma16_store_sg(a.y, a.M, a.N, sg_n, a.add_res, lane, acc_r);
}

// ---------------------------------------------------------------------------
// 4D. Hardware simdgroup_half8x8 -> float8x8 Q8_0 SOA GEMM (M = 2..16, lm_head).
// Reuses the 1-barrier per-simdgroup tile accumulator (14.0 KiB TG memory).
// Grid: ((N + 127) / 128, 1, 1), Block: 128.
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

kernel void k_muse_q8_0_wmma16(
    constant MuseQ8Wmma16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 128;
  if (wg_n >= a.N || a.M <= 0) return;

  threadgroup half  sX[2][16][32];
  threadgroup half  sW[4][32][32];
  threadgroup float sC[4][8][32];

  const int nblk = a.K >> 5;
  const int sg_n = wg_n + int(sg) * 32;
  const int gn = sg_n + int(lane);
  float acc_r[2][8];
  for (int im = 0; im < 2; ++im) {
    for (int r = 0; r < 8; ++r) acc_r[im][r] = 0.0f;
  }

  const int xr = int(tid >> 3u);
  const int xc = int(tid & 7u) * 4;
  device const char4* wrow = (gn < a.N)
      ? (device const char4*)(a.w_qs + ulong(gn) * ulong(a.K)) : nullptr;
  device const ushort* drow = (gn < a.N)
      ? (a.w_d + ulong(gn) * ulong(a.d_stride)) : nullptr;

  for (int b = 0; b < nblk; ++b) {
    const int buf = b & 1;
    const int k0 = b << 5;
    if (xr < a.M) {
      device const half4* xp = (device const half4*)(a.x_f16 + ulong(xr) * ulong(a.K) + ulong(k0 + xc));
      const half4 v = xp[0];
      sX[buf][xr][xc + 0] = v.x; sX[buf][xr][xc + 1] = v.y;
      sX[buf][xr][xc + 2] = v.z; sX[buf][xr][xc + 3] = v.w;
    } else {
      sX[buf][xr][xc + 0] = half(0.0f); sX[buf][xr][xc + 1] = half(0.0f);
      sX[buf][xr][xc + 2] = half(0.0f); sX[buf][xr][xc + 3] = half(0.0f);
    }

    float wd = 0.0f;
    if (wrow != nullptr) {
      wd = f16_to_f32(drow[b]);
      device const char4* wp = wrow + ulong(b << 3);
      for (int g = 0; g < 8; ++g) {
        const char4 q4 = wp[g];
        sW[sg][lane][g * 4 + 0] = half(q4.x);
        sW[sg][lane][g * 4 + 1] = half(q4.y);
        sW[sg][lane][g * 4 + 2] = half(q4.z);
        sW[sg][lane][g * 4 + 3] = half(q4.w);
      }
    } else {
      for (int j = 0; j < 32; ++j) sW[sg][lane][j] = half(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    muse_metal_wmma16_sg_accum(sX[buf], sW[sg], sC[sg], wd, lane, acc_r);
  }

  muse_metal_wmma16_store_sg(a.y, a.M, a.N, sg_n, a.add_res, lane, acc_r);
}

// ---------------------------------------------------------------------------
// 5. Hardware simdgroup_half8x8 -> float8x8 64x64 OCP MXFP4 GEMM (M > 16 prefill).
// Per-simdgroup sC[4][16][32] removes all 4 hm cross-simdgroup barriers (5 -> 2/K-block!)
// while sharing fb across two 8-row M-tiles at the same 16.25 KiB TG memory.
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Block: 128.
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

  threadgroup half  sX[64][32];
  threadgroup half  sW[64][32];
  threadgroup float sWd[64];
  threadgroup float sC[4][16][32];

  const int nblk = a.K >> 5;
  const int wm = int(sg >> 1u) * 32;  // 0 or 32 within 64-row M tile
  const int wn = int(sg & 1u) * 32;   // 0 or 32 within 64-col N tile
  const int lr = int(tid >> 1u);      // 0..63
  const int lh = int(tid & 1u);       // 0 or 1 (16 elems)

  float acc_r[2][16];
  for (int hm = 0; hm < 2; ++hm) {
    for (int k = 0; k < 16; ++k) acc_r[hm][k] = 0.0f;
  }

  for (int b = 0; b < nblk; ++b) {
    const int k0 = b << 5;
    const int gm = wg_m + lr;
    if (gm < a.M) {
      device const half4* xp =
          (device const half4*)(a.x_f16 + ulong(gm) * ulong(a.K) + ulong(k0 + lh * 16));
      for (int g = 0; g < 4; ++g) {
        const half4 v = xp[g];
        sX[lr][lh * 16 + g * 4 + 0] = v.x;
        sX[lr][lh * 16 + g * 4 + 1] = v.y;
        sX[lr][lh * 16 + g * 4 + 2] = v.z;
        sX[lr][lh * 16 + g * 4 + 3] = v.w;
      }
    } else {
      for (int j = 0; j < 16; ++j) sX[lr][lh * 16 + j] = half(0.0f);
    }

    const int gn = wg_n + lr;
    if (gn < a.N) {
      if (lh == 0) sWd[lr] = muse_mxfp4_half_scale(a.w_sc[ulong(gn) * ulong(a.sc_stride) + ulong(b)]);
      device const uint2* wp =
          (device const uint2*)(a.w_qs + ulong(gn) * ulong(nblk) * 16ul + ulong(b) * 16ul);
      const uint2 q8 = wp[lh];
      muse_unpack_mxfp4_u32_to_half(q8.x, &sW[lr][lh * 16 + 0]);
      muse_unpack_mxfp4_u32_to_half(q8.y, &sW[lr][lh * 16 + 8]);
    } else {
      if (lh == 0) sWd[lr] = 0.0f;
      for (int j = 0; j < 16; ++j) sW[lr][lh * 16 + j] = half(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float wd = sWd[wn + int(lane)];
    for (int hm = 0; hm < 2; ++hm) {
      simdgroup_float8x8 bacc[2][4];
      for (int im = 0; im < 2; ++im) {
        for (int in = 0; in < 4; ++in) {
          bacc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
      }
      for (int ks = 0; ks < 32; ks += 8) {
        simdgroup_half8x8 fa0, fa1;
        simdgroup_load(fa0, &sX[wm + hm * 16 + 0][ks], 32, ulong2(0, 0), false);
        simdgroup_load(fa1, &sX[wm + hm * 16 + 8][ks], 32, ulong2(0, 0), false);
        for (int in = 0; in < 4; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, &sW[wn + in * 8][ks], 32, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(bacc[0][in], fa0, fb, bacc[0][in]);
          simdgroup_multiply_accumulate(bacc[1][in], fa1, fb, bacc[1][in]);
        }
      }
      for (int im = 0; im < 2; ++im) {
        for (int in = 0; in < 4; ++in) {
          simdgroup_store(bacc[im][in], &sC[sg][im * 8][in * 8], 32, ulong2(0, 0), false);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (int k = 0; k < 16; ++k) {
        acc_r[hm][k] = fma(wd, sC[sg][k][lane], acc_r[hm][k]);
      }
      if (hm == 0) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int gn = wg_n + wn + int(lane);
  if (gn < a.N) {
    for (int hm = 0; hm < 2; ++hm) {
      for (int k = 0; k < 16; ++k) {
        const int gm = wg_m + wm + hm * 16 + k;
        if (gm < a.M) {
          const ulong idx = ulong(gm) * ulong(a.N) + ulong(gn);
          a.y[idx] = (a.add_res != 0) ? (a.y[idx] + acc_r[hm][k]) : acc_r[hm][k];
        }
      }
    }
  }
}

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
          const float alpha = exp(run_max[h] - new_max);
          const float p = exp(score - new_max);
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
          const float alpha = exp(run_max[h] - new_max);
          const float p = exp(score - new_max);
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

  const int qdim = a.n_heads * a.head_dim;
  const int kvdim = a.n_kv * a.head_dim;
  const int stride = 2 * qdim + 2 * kvdim;
  const float g = a.qkvg[ulong(m) * ulong(stride) + ulong(qdim) + ulong(qh) * ulong(a.head_dim) + ulong(d)];
  const float v = (o_acc * s_inv_l) * muse_sigmoid(g);
  const ulong out_idx = ulong(m) * ulong(qdim) + ulong(qh) * ulong(a.head_dim) + ulong(d);
  a.out_f32[out_idx] = v;
  if (a.out_f16 != nullptr) a.out_f16[out_idx] = f32_to_f16(v);
  if (a.out_bf16 != nullptr) a.out_bf16[out_idx] = f32_to_bf16(v);
}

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
  const int qh = int(tgid.x);
  const int m = int(tgid.y);
  if (qh >= a.n_heads || m >= a.B_blk) return;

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

  for (int j = 0; j < a.B_blk; ++j) {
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

kernel void k_hearth_q8_0_wmma64(
    constant HearthQ8Wmma64Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_n = int(tgid.x) * 64;
  const int tile_m = int(tgid.y) * 64;
  if (tile_n >= a.N || tile_m >= a.M) return;

  threadgroup float sA[64][32];
  threadgroup float sB[64][32];
  threadgroup float sC[32][32];

  const int nblk = a.K >> 5;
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

  for (int blk = 0; blk < nblk; ++blk) {
    const int k0 = blk << 5;
    const int gm = tile_m + lr;
    if (gm < a.M) {
      device const ushort* xp = a.X_bf16 + ulong(gm) * ulong(a.K) + ulong(k0 + lh * 16);
      for (int j = 0; j < 16; ++j) sA[lr][lh * 16 + j] = bf16_to_f32(xp[j]);
    } else {
      for (int j = 0; j < 16; ++j) sA[lr][lh * 16 + j] = 0.0f;
    }

    const int gn = tile_n + lr;
    if (gn < a.N) {
      const float d = f16_to_f32(a.W_d[ulong(gn) * ulong(a.d_row_stride) + ulong(blk)]);
      device const char4* wp =
          (device const char4*)(a.W_qs + ulong(gn) * ulong(a.K) + ulong(k0 + lh * 16));
      for (int g = 0; g < 4; ++g) {
        const char4 q4 = wp[g];
        sB[lr][lh * 16 + g * 4 + 0] = d * float(q4.x);
        sB[lr][lh * 16 + g * 4 + 1] = d * float(q4.y);
        sB[lr][lh * 16 + g * 4 + 2] = d * float(q4.z);
        sB[lr][lh * 16 + g * 4 + 3] = d * float(q4.w);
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

  // Write out each simdgroup's 32x32 tile sequentially via shared 32x32 staging buffer.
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
