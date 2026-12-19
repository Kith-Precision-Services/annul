// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Metal 3.1 NemoChonk (Mistral 5 Nano / Flash) Kernels.
//
// Note: metal_common.metal is automatically prepended by MetalModule.
// All kernels take a single `constant <Name>Args& a [[buffer(0)]]` matching
// Catalyst-Metal's natural arm64/MSL struct packing (`MetalArgPacker`).
//
// Implements the full hybrid NemoChonk trunk + built-in MTP architecture:
//   - Wide-residual hyper-connections (3 streams, fused write+read+RMSNorm)
//   - 3-Householder Gated Delta Product (GDP) mixer (single, parallel prefill, multi-slot)
//   - Paged elastic DSA 4-head Lightning Indexer + exact GPU 3-pass radix top-2048
//   - Paged elastic 16-head NoPE Sparse MQA-256 attention (simdgroup_half8x8 -> float8x8)
//   - Zero-LUT OCP MXFP4 Latent Shortcut MoE (decode & grouped simdgroup_float8x8 prefill)
//   - SOA Q8_0 x Q8_1 GEMV (M=1, M<=4, M<=16, fused 6-way) & simdgroup_float8x8 GEMM
//   - Exact BF16/F16/F32 GEMV & simdgroup_float8x8 GEMM + built-in MTP concat+norm.

// ---------------------------------------------------------------------------
// 0. Helpers (zero-LUT MXFP4 E2M1 decode, paged KV indexing, Q8_1 quant)
// ---------------------------------------------------------------------------

constant int kNcmMaxStreams = 4;
constant int kNcmGdpMaxHouseholder = 4;

inline float ncm_silu(float x) {
  return x / (1.0f + exp(-x));
}

inline float ncm_sigmoid(float x) {
  return 1.0f / (1.0f + exp(-x));
}

inline float ncm_softplus(float x) {
  return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline float ncm_clamped_relu2(float x, float clamp_scale, float inv_clamp) {
  const float c = clamp_scale * tanh(x * inv_clamp);
  const float r = max(0.0f, c);
  return r * r;
}

// Match host reference UE8M0 half-scale: 0 for e==0, 2^(e-128) for e>=1.
inline float ncm_mxfp4_half_scale(uchar e) {
  if (e == 0u) return 0.0f;
  if (e == 1u) return as_type<float>(0x00400000u);  // 2^-127
  return as_type<float>(uint(e - 1u) << 23u);
}

// Zero-LUT exact ALU decode of OCP MXFP4 E2M1 nibble (2x magnitude) -> IEEE-754 half.
// Magnitudes {0,1,2,3,4,6,8,12} have FP16 high bytes {0x00,0x3C,0x40,0x42,0x44,0x46,0x48,0x4A}.
inline half ncm_mxfp4_nib_to_half2x(uint n) {
  const uint m = n & 7u;
  const uint hi_byte = (m >= 4u)
      ? ((0x4a484644u >> ((m - 4u) * 8u)) & 0xffu)
      : ((0x42403c00u >> (m * 8u)) & 0xffu);
  const ushort bits = ushort((hi_byte << 8u) | ((n & 8u) << 12u));
  return as_type<half>(bits);
}

inline float ncm_mxfp4_nib_to_f32_2x(uint n) {
  return float(ncm_mxfp4_nib_to_half2x(n));
}

// Exact integer NaN check immune to -ffast-math / MTLMathModeFast.
inline uint ncm_f32_to_ordered(float f) {
  uint u = as_type<uint>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) u = as_type<uint>(-1e30f);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

inline device half* ncm_paged_k_ptr(
    device const ulong* chunk_ptrs, int dsa_idx, ulong layer_stride,
    int chunk_shift, int chunk_mask, int t) {
  const ulong base = chunk_ptrs[t >> chunk_shift] + ulong(dsa_idx) * layer_stride;
  return (device half*)base + ulong(t & chunk_mask) * 256ul;
}

inline device half* ncm_paged_v_ptr(
    device const ulong* chunk_ptrs, int dsa_idx, ulong layer_stride, ulong kv_half_bytes,
    int chunk_shift, int chunk_mask, int t) {
  const ulong base = chunk_ptrs[t >> chunk_shift] + ulong(dsa_idx) * layer_stride + kv_half_bytes;
  return (device half*)base + ulong(t & chunk_mask) * 256ul;
}

inline device half* ncm_paged_idx_k_ptr(
    device const ulong* chunk_ptrs, int dsa_idx, ulong layer_stride, ulong kv_half_bytes,
    int chunk_shift, int chunk_mask, int t) {
  const ulong base =
      chunk_ptrs[t >> chunk_shift] + ulong(dsa_idx) * layer_stride + 2ul * kv_half_bytes;
  return (device half*)base + ulong(t & chunk_mask) * 128ul;
}

inline void ncm_quant_block32(
    float val, uint lane, device char* dst_qs, device float* dst_d) {
  if (dst_qs == nullptr || dst_d == nullptr) return;
  const float amax = simd_max(fabs(val));
  const float d = amax * (1.0f / 127.0f);
  const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const int q = clamp(int(rint(val * id)), -127, 127);
  dst_qs[lane] = char(q);
  if (lane == 0u) *dst_d = d;
}

inline int ncm_dot_i8x16(char4 w0, char4 w1, char4 w2, char4 w3,
                         char4 x0, char4 x1, char4 x2, char4 x3) {
  int s = int(w0.x) * int(x0.x) + int(w0.y) * int(x0.y) +
          int(w0.z) * int(x0.z) + int(w0.w) * int(x0.w);
  s += int(w1.x) * int(x1.x) + int(w1.y) * int(x1.y) +
       int(w1.z) * int(x1.z) + int(w1.w) * int(x1.w);
  s += int(w2.x) * int(x2.x) + int(w2.y) * int(x2.y) +
       int(w2.z) * int(x2.z) + int(w2.w) * int(x2.w);
  s += int(w3.x) * int(x3.x) + int(w3.y) * int(x3.y) +
       int(w3.z) * int(x3.z) + int(w3.w) * int(x3.w);
  return s;
}

// ---------------------------------------------------------------------------
// 1. Quantize F32 [M, K] -> Q8_1 (X_qs, X_d). Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------

struct NcmQuantXArgs {
  device const float* X;
  device char*        X_qs;
  device float*       X_d;
  int                 M;
  int                 K;
};

kernel void k_ncm_quant_x_q8_1(
    constant NcmQuantXArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  const int nblk = a.K >> 5;
  device const float* xm = a.X + ulong(m) * ulong(a.K);
  device char* qm = a.X_qs + ulong(m) * ulong(a.K);
  device float* dm = a.X_d + ulong(m) * ulong(nblk);
  for (int b = int(sg); b < nblk; b += 8) {
    const int col = (b << 5) + int(lane);
    ncm_quant_block32(xm[col], lane, qm + (b << 5), dm + b);
  }
}

// ---------------------------------------------------------------------------
// 2. Embed token IDs (0=Q8_0 raw, 1=BF16, 2=F16, 3=F32) -> [M, S, D].
// ---------------------------------------------------------------------------

struct NcmEmbedArgs {
  device const uchar* emb_w;
  device const int*   tok_ids;
  device float*       streams;
  int                 M;
  int                 D;
  int                 num_streams;
  int                 fmt;
};

kernel void k_ncm_embed_init_streams(
    constant NcmEmbedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  const int tok = a.tok_ids[m];
  const int nblk = a.D >> 5;
  for (int c = int(tid); c < a.D; c += 256) {
    float val = 0.0f;
    if (a.fmt == 0) {
      const int b = c >> 5;
      const int r = c & 31;
      device const uchar* bp = a.emb_w + (ulong(tok) * ulong(nblk) + ulong(b)) * 34ul;
      const ushort dbits = ushort(bp[0]) | (ushort(bp[1]) << 8u);
      val = f16_to_f32(dbits) * float(char(bp[2 + r]));
    } else if (a.fmt == 1) {
      device const ushort* row = (device const ushort*)a.emb_w + ulong(tok) * ulong(a.D);
      val = bf16_to_f32(row[c]);
    } else if (a.fmt == 2) {
      device const ushort* row = (device const ushort*)a.emb_w + ulong(tok) * ulong(a.D);
      val = f16_to_f32(row[c]);
    } else {
      device const float* row = (device const float*)a.emb_w + ulong(tok) * ulong(a.D);
      val = row[c];
    }
    for (int s = 0; s < a.num_streams; ++s) {
      a.streams[(ulong(m) * ulong(a.num_streams) + ulong(s)) * ulong(a.D) + ulong(c)] = val;
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Fused Wide-Residual Read + RMSNorm (optional dual read for shortcut MoE).
// ---------------------------------------------------------------------------

struct NcmWideReadRmsArgs {
  device const float* streams;
  device const float* read_w1;
  device const float* rms_w1;
  device float*       out1_f32;
  device char*        out1_qs;
  device float*       out1_qd;
  device const float* read_w2;
  device const float* rms_w2;
  device float*       out2_f32;
  device char*        out2_qs;
  device float*       out2_qd;
  int                 M;
  int                 D;
  int                 num_streams;
  float               eps;
};

kernel void k_ncm_wide_read_rms(
    constant NcmWideReadRmsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  const int nblk = a.D >> 5;
  const bool has2 = (a.read_w2 != nullptr && a.rms_w2 != nullptr);

  float r1[kNcmMaxStreams];
  float r2[kNcmMaxStreams];
  for (int s = 0; s < a.num_streams; ++s) {
    r1[s] = a.read_w1[s];
    r2[s] = has2 ? a.read_w2[s] : 0.0f;
  }

  device const float* base = a.streams + ulong(m) * ulong(a.num_streams) * ulong(a.D);
  float ss1 = 0.0f, ss2 = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    float v1 = 0.0f, v2 = 0.0f;
    for (int s = 0; s < a.num_streams; ++s) {
      const float xs = base[ulong(s) * ulong(a.D) + ulong(c)];
      v1 = fma(r1[s], xs, v1);
      if (has2) v2 = fma(r2[s], xs, v2);
    }
    ss1 = fma(v1, v1, ss1);
    if (has2) ss2 = fma(v2, v2, ss2);
  }
  ss1 = simd_sum(ss1);
  if (has2) ss2 = simd_sum(ss2);

  threadgroup float s_ss1[8];
  threadgroup float s_ss2[8];
  if (lane == 0u) {
    s_ss1[sg] = ss1;
    s_ss2[sg] = ss2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot1 = 0.0f, tot2 = 0.0f;
  for (int w = 0; w < 8; ++w) {
    tot1 += s_ss1[w];
    if (has2) tot2 += s_ss2[w];
  }
  const float inv1 = rsqrt(tot1 / float(a.D) + a.eps);
  const float inv2 = has2 ? rsqrt(tot2 / float(a.D) + a.eps) : 0.0f;

  for (int b = int(sg); b < nblk; b += 8) {
    const int c = (b << 5) + int(lane);
    float v1 = 0.0f, v2 = 0.0f;
    for (int s = 0; s < a.num_streams; ++s) {
      const float xs = base[ulong(s) * ulong(a.D) + ulong(c)];
      v1 = fma(r1[s], xs, v1);
      if (has2) v2 = fma(r2[s], xs, v2);
    }
    const float y1 = v1 * inv1 * a.rms_w1[c];
    if (a.out1_f32) a.out1_f32[ulong(m) * ulong(a.D) + ulong(c)] = y1;
    ncm_quant_block32(y1, lane,
        a.out1_qs ? (a.out1_qs + ulong(m) * ulong(a.D) + ulong(b << 5)) : nullptr,
        a.out1_qd ? (a.out1_qd + ulong(m) * ulong(nblk) + ulong(b)) : nullptr);
    if (has2) {
      const float y2 = v2 * inv2 * a.rms_w2[c];
      if (a.out2_f32) a.out2_f32[ulong(m) * ulong(a.D) + ulong(c)] = y2;
      ncm_quant_block32(y2, lane,
          a.out2_qs ? (a.out2_qs + ulong(m) * ulong(a.D) + ulong(b << 5)) : nullptr,
          a.out2_qd ? (a.out2_qd + ulong(m) * ulong(nblk) + ulong(b)) : nullptr);
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Wide-Residual Write & Fused Write + Next Read + RMSNorm.
// ---------------------------------------------------------------------------

struct NcmWideWriteArgs {
  device float*       streams;
  device const float* upd1;
  device const float* upd2;
  device const float* write_w;
  device const float* mix_mat;
  int                 M;
  int                 D;
  int                 num_streams;
};

kernel void k_ncm_wide_write(
    constant NcmWideWriteArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int c = int(tgid.x) * 256 + int(tid);
  const int m = int(tgid.y);
  if (c >= a.D || m >= a.M) return;
  float u = a.upd1[ulong(m) * ulong(a.D) + ulong(c)];
  if (a.upd2) u += a.upd2[ulong(m) * ulong(a.D) + ulong(c)];
  device float* base = a.streams + ulong(m) * ulong(a.num_streams) * ulong(a.D);
  for (int s = 0; s < a.num_streams; ++s) {
    const float ret = a.mix_mat[s * a.num_streams + s];
    const float ww = a.write_w[s];
    const ulong idx = ulong(s) * ulong(a.D) + ulong(c);
    base[idx] = fma(ww, u, base[idx] * ret);
  }
}

struct NcmWideWriteReadRmsArgs {
  device float*       streams;
  device const float* upd1;
  device const float* upd2;
  device const float* write_w;
  device const float* mix_mat;
  device const float* read_w1;
  device const float* rms_w1;
  device float*       out1_f32;
  device char*        out1_qs;
  device float*       out1_qd;
  device const float* read_w2;
  device const float* rms_w2;
  device float*       out2_f32;
  device char*        out2_qs;
  device float*       out2_qd;
  int                 M;
  int                 D;
  int                 num_streams;
  float               eps;
};

kernel void k_ncm_wide_write_read_rms(
    constant NcmWideWriteReadRmsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  const int nblk = a.D >> 5;
  const bool has2 = (a.read_w2 != nullptr && a.rms_w2 != nullptr);

  float ret[kNcmMaxStreams], ww[kNcmMaxStreams], r1[kNcmMaxStreams], r2[kNcmMaxStreams];
  for (int s = 0; s < a.num_streams; ++s) {
    ret[s] = a.mix_mat[s * a.num_streams + s];
    ww[s] = a.write_w[s];
    r1[s] = a.read_w1[s];
    r2[s] = has2 ? a.read_w2[s] : 0.0f;
  }

  device float* base = a.streams + ulong(m) * ulong(a.num_streams) * ulong(a.D);
  device const float* u1p = a.upd1 + ulong(m) * ulong(a.D);
  device const float* u2p = a.upd2 ? (a.upd2 + ulong(m) * ulong(a.D)) : nullptr;

  float ss1 = 0.0f, ss2 = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    float u = u1p[c];
    if (u2p) u += u2p[c];
    float v1 = 0.0f, v2 = 0.0f;
    for (int s = 0; s < a.num_streams; ++s) {
      const ulong idx = ulong(s) * ulong(a.D) + ulong(c);
      const float xs = fma(ww[s], u, base[idx] * ret[s]);
      base[idx] = xs;
      v1 = fma(r1[s], xs, v1);
      if (has2) v2 = fma(r2[s], xs, v2);
    }
    ss1 = fma(v1, v1, ss1);
    if (has2) ss2 = fma(v2, v2, ss2);
  }
  ss1 = simd_sum(ss1);
  if (has2) ss2 = simd_sum(ss2);

  threadgroup float s_ss1[8];
  threadgroup float s_ss2[8];
  if (lane == 0u) {
    s_ss1[sg] = ss1;
    s_ss2[sg] = ss2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot1 = 0.0f, tot2 = 0.0f;
  for (int w = 0; w < 8; ++w) {
    tot1 += s_ss1[w];
    if (has2) tot2 += s_ss2[w];
  }
  const float inv1 = rsqrt(tot1 / float(a.D) + a.eps);
  const float inv2 = has2 ? rsqrt(tot2 / float(a.D) + a.eps) : 0.0f;

  for (int b = int(sg); b < nblk; b += 8) {
    const int c = (b << 5) + int(lane);
    float v1 = 0.0f, v2 = 0.0f;
    for (int s = 0; s < a.num_streams; ++s) {
      const float xs = base[ulong(s) * ulong(a.D) + ulong(c)];
      v1 = fma(r1[s], xs, v1);
      if (has2) v2 = fma(r2[s], xs, v2);
    }
    const float y1 = v1 * inv1 * a.rms_w1[c];
    if (a.out1_f32) a.out1_f32[ulong(m) * ulong(a.D) + ulong(c)] = y1;
    ncm_quant_block32(y1, lane,
        a.out1_qs ? (a.out1_qs + ulong(m) * ulong(a.D) + ulong(b << 5)) : nullptr,
        a.out1_qd ? (a.out1_qd + ulong(m) * ulong(nblk) + ulong(b)) : nullptr);
    if (has2) {
      const float y2 = v2 * inv2 * a.rms_w2[c];
      if (a.out2_f32) a.out2_f32[ulong(m) * ulong(a.D) + ulong(c)] = y2;
      ncm_quant_block32(y2, lane,
          a.out2_qs ? (a.out2_qs + ulong(m) * ulong(a.D) + ulong(b << 5)) : nullptr,
          a.out2_qd ? (a.out2_qd + ulong(m) * ulong(nblk) + ulong(b)) : nullptr);
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Standalone RMSNorm (optional residual add) -> F32 + Q8_1.
// ---------------------------------------------------------------------------

struct NcmRmsNormArgs {
  device const float* X;
  device const float* residual_add;
  device float*       residual_out;
  device const float* rms_w;
  device float*       out_f32;
  device char*        out_qs;
  device float*       out_qd;
  int                 M;
  int                 K;
  float               eps;
};

kernel void k_ncm_rms_norm_q8(
    constant NcmRmsNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  const int nblk = a.K >> 5;
  device const float* xm = a.X + ulong(m) * ulong(a.K);
  device const float* rm = a.residual_add ? (a.residual_add + ulong(m) * ulong(a.K)) : nullptr;
  device float* ro = a.residual_out ? (a.residual_out + ulong(m) * ulong(a.K)) : nullptr;

  float ss = 0.0f;
  for (int c = int(tid); c < a.K; c += 256) {
    const float v = rm ? (xm[c] + rm[c]) : xm[c];
    if (ro) ro[c] = v;
    ss = fma(v, v, ss);
  }
  ss = simd_sum(ss);
  threadgroup float s_ss[8];
  if (lane == 0u) s_ss[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int w = 0; w < 8; ++w) tot += s_ss[w];
  const float inv = rsqrt(tot / float(a.K) + a.eps);

  for (int b = int(sg); b < nblk; b += 8) {
    const int c = (b << 5) + int(lane);
    const float v = ro ? ro[c] : (rm ? (xm[c] + rm[c]) : xm[c]);
    const float y = v * inv * a.rms_w[c];
    if (a.out_f32) a.out_f32[ulong(m) * ulong(a.K) + ulong(c)] = y;
    ncm_quant_block32(y, lane,
        a.out_qs ? (a.out_qs + ulong(m) * ulong(a.K) + ulong(b << 5)) : nullptr,
        a.out_qd ? (a.out_qd + ulong(m) * ulong(nblk) + ulong(b)) : nullptr);
  }
}

// ---------------------------------------------------------------------------
// 6. Clamped ReLU^2 + Q8_1 quant.
// ---------------------------------------------------------------------------

struct NcmClampedRelu2Args {
  device const float* X;
  device float*       out_f32;
  device char*        out_qs;
  device float*       out_qd;
  int                 M;
  int                 K;
  float               clamp_scale;
};

kernel void k_ncm_clamped_relu2_q8(
    constant NcmClampedRelu2Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  const int nblk = a.K >> 5;
  const float inv_c = 1.0f / a.clamp_scale;
  device const float* xm = a.X + ulong(m) * ulong(a.K);
  for (int b = int(sg); b < nblk; b += 8) {
    const int c = (b << 5) + int(lane);
    const float y = ncm_clamped_relu2(xm[c], a.clamp_scale, inv_c);
    if (a.out_f32) a.out_f32[ulong(m) * ulong(a.K) + ulong(c)] = y;
    ncm_quant_block32(y, lane,
        a.out_qs ? (a.out_qs + ulong(m) * ulong(a.K) + ulong(b << 5)) : nullptr,
        a.out_qd ? (a.out_qd + ulong(m) * ulong(nblk) + ulong(b)) : nullptr);
  }
}

// ---------------------------------------------------------------------------
// 7. SOA Q8_0 x Q8_1 GEMV (M=1, M<=4, M<=16, and fused up to 6-way).
//    Grid: (ceil(N / 8), ceil(M / tile_m), 1), Block: 128 (4 simdgroups x 2 rows).
// ---------------------------------------------------------------------------

struct NcmQ8GemvArgs {
  device const uchar*  W_qs;
  device const ushort* W_d;
  int                  d_row_stride;
  device const char*   X_qs;
  device const float*  X_d;
  device float*        Y;
  int                  M;
  int                  N;
  int                  K;
  int                  add_residual;
};

kernel void k_ncm_q8_gemv_m1(
    constant NcmQ8GemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n0 = (int(tgid.x) * 4 + int(sg)) * 2;
  if (n0 >= a.N) return;
  const bool has1 = (n0 + 1 < a.N);
  const int nblk = a.K >> 5;
  const int blk_off = int(lane >> 1u);
  const int half_i = int(lane & 1u);

  device const char4* wq0 = (device const char4*)(a.W_qs + ulong(n0) * ulong(a.K));
  device const char4* wq1 = has1 ? (wq0 + (ulong(a.K) >> 2ul)) : wq0;
  device const ushort* wd0 = a.W_d + ulong(n0) * ulong(a.d_row_stride);
  device const ushort* wd1 = has1 ? (wd0 + a.d_row_stride) : wd0;
  device const char4* xq = (device const char4*)a.X_qs;

  float a0 = 0.0f, a1 = 0.0f;
  for (int b = blk_off; b < nblk; b += 16) {
    const int i4 = (b << 3) + (half_i << 2);
    const float xs = a.X_d[b];
    const float d0 = f16_to_f32(wd0[b]) * xs;
    const float d1 = has1 ? (f16_to_f32(wd1[b]) * xs) : 0.0f;
    const char4 x0 = xq[i4 + 0], x1 = xq[i4 + 1], x2 = xq[i4 + 2], x3 = xq[i4 + 3];
    a0 = fma(d0, float(ncm_dot_i8x16(wq0[i4 + 0], wq0[i4 + 1], wq0[i4 + 2], wq0[i4 + 3],
                                     x0, x1, x2, x3)), a0);
    if (has1) {
      a1 = fma(d1, float(ncm_dot_i8x16(wq1[i4 + 0], wq1[i4 + 1], wq1[i4 + 2], wq1[i4 + 3],
                                       x0, x1, x2, x3)), a1);
    }
  }
  a0 = simd_sum(a0);
  if (has1) a1 = simd_sum(a1);
  if (lane == 0u) {
    a.Y[n0] = a.add_residual ? (a.Y[n0] + a0) : a0;
    if (has1) a.Y[n0 + 1] = a.add_residual ? (a.Y[n0 + 1] + a1) : a1;
  }
}

kernel void k_ncm_q8_gemv_m4(
    constant NcmQ8GemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n0 = (int(tgid.x) * 4 + int(sg)) * 2;
  const int m0 = int(tgid.y) * 4;
  if (n0 >= a.N || m0 >= a.M) return;
  const bool has1 = (n0 + 1 < a.N);
  const int cnt = min(4, a.M - m0);
  const int nblk = a.K >> 5;
  const int blk_off = int(lane >> 1u);
  const int half_i = int(lane & 1u);

  device const char4* wq0 = (device const char4*)(a.W_qs + ulong(n0) * ulong(a.K));
  device const char4* wq1 = has1 ? (wq0 + (ulong(a.K) >> 2ul)) : wq0;
  device const ushort* wd0 = a.W_d + ulong(n0) * ulong(a.d_row_stride);
  device const ushort* wd1 = has1 ? (wd0 + a.d_row_stride) : wd0;

  device const char4* xq_base = (device const char4*)(a.X_qs + ulong(m0) * ulong(a.K));
  device const float* xd_base = a.X_d + ulong(m0) * ulong(nblk);
  const ulong k4 = ulong(a.K) >> 2ul;

  float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int b = blk_off; b < nblk; b += 16) {
    const int i4 = (b << 3) + (half_i << 2);
    const char4 v00 = wq0[i4 + 0], v01 = wq0[i4 + 1], v02 = wq0[i4 + 2], v03 = wq0[i4 + 3];
    const char4 v10 = has1 ? wq1[i4 + 0] : v00;
    const char4 v11 = has1 ? wq1[i4 + 1] : v01;
    const char4 v12 = has1 ? wq1[i4 + 2] : v02;
    const char4 v13 = has1 ? wq1[i4 + 3] : v03;
    const float d0 = f16_to_f32(wd0[b]);
    const float d1 = has1 ? f16_to_f32(wd1[b]) : 0.0f;
    for (int m = 0; m < cnt; ++m) {
      device const char4* xm = xq_base + ulong(m) * k4 + ulong(i4);
      const float xs = xd_base[ulong(m) * ulong(nblk) + ulong(b)];
      const char4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
      a0[m] = fma(d0 * xs, float(ncm_dot_i8x16(v00, v01, v02, v03, x0, x1, x2, x3)), a0[m]);
      if (has1) {
        a1[m] = fma(d1 * xs, float(ncm_dot_i8x16(v10, v11, v12, v13, x0, x1, x2, x3)), a1[m]);
      }
    }
  }
  for (int m = 0; m < cnt; ++m) {
    const float s0 = simd_sum(a0[m]);
    const float s1 = has1 ? simd_sum(a1[m]) : 0.0f;
    if (lane == 0u) {
      const ulong idx = ulong(m0 + m) * ulong(a.N) + ulong(n0);
      a.Y[idx] = a.add_residual ? (a.Y[idx] + s0) : s0;
      if (has1) a.Y[idx + 1ul] = a.add_residual ? (a.Y[idx + 1ul] + s1) : s1;
    }
  }
}

struct NcmQ8MultiProjArgs {
  device const uchar*  W0_qs; device const ushort* W0_d; device float* Y0; int N0;
  device const uchar*  W1_qs; device const ushort* W1_d; device float* Y1; int N1;
  device const uchar*  W2_qs; device const ushort* W2_d; device float* Y2; int N2;
  device const uchar*  W3_qs; device const ushort* W3_d; device float* Y3; int N3;
  device const uchar*  W4_qs; device const ushort* W4_d; device float* Y4; int N4;
  device const uchar*  W5_qs; device const ushort* W5_d; device float* Y5; int N5;
  int                  d_row_stride;
  device const char*   X_qs;
  device const float*  X_d;
  int                  M;
  int                  K;
};

kernel void k_ncm_q8_multi_proj(
    constant NcmQ8MultiProjArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int g_row = (int(tgid.x) * 4 + int(sg)) * 2;
  device const uchar* Wq = nullptr;
  device const ushort* Wd = nullptr;
  device float* Y = nullptr;
  int n0 = 0, N_out = 0, off = 0;

  if (g_row < off + a.N0) { Wq = a.W0_qs; Wd = a.W0_d; Y = a.Y0; n0 = g_row - off; N_out = a.N0; }
  else if (off += a.N0, g_row < off + a.N1) { Wq = a.W1_qs; Wd = a.W1_d; Y = a.Y1; n0 = g_row - off; N_out = a.N1; }
  else if (off += a.N1, g_row < off + a.N2) { Wq = a.W2_qs; Wd = a.W2_d; Y = a.Y2; n0 = g_row - off; N_out = a.N2; }
  else if (off += a.N2, g_row < off + a.N3) { Wq = a.W3_qs; Wd = a.W3_d; Y = a.Y3; n0 = g_row - off; N_out = a.N3; }
  else if (off += a.N3, g_row < off + a.N4) { Wq = a.W4_qs; Wd = a.W4_d; Y = a.Y4; n0 = g_row - off; N_out = a.N4; }
  else if (off += a.N4, g_row < off + a.N5) { Wq = a.W5_qs; Wd = a.W5_d; Y = a.Y5; n0 = g_row - off; N_out = a.N5; }
  else { return; }

  const bool has1 = (n0 + 1 < N_out);
  const int nblk = a.K >> 5;
  const int blk_off = int(lane >> 1u);
  const int half_i = int(lane & 1u);
  device const char4* wq0 = (device const char4*)(Wq + ulong(n0) * ulong(a.K));
  device const char4* wq1 = has1 ? (wq0 + (ulong(a.K) >> 2ul)) : wq0;
  device const ushort* wd0 = Wd + ulong(n0) * ulong(a.d_row_stride);
  device const ushort* wd1 = has1 ? (wd0 + a.d_row_stride) : wd0;
  const ulong k4 = ulong(a.K) >> 2ul;

  float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int b = blk_off; b < nblk; b += 16) {
    const int i4 = (b << 3) + (half_i << 2);
    const char4 v00 = wq0[i4 + 0], v01 = wq0[i4 + 1], v02 = wq0[i4 + 2], v03 = wq0[i4 + 3];
    const char4 v10 = has1 ? wq1[i4 + 0] : v00;
    const char4 v11 = has1 ? wq1[i4 + 1] : v01;
    const char4 v12 = has1 ? wq1[i4 + 2] : v02;
    const char4 v13 = has1 ? wq1[i4 + 3] : v03;
    const float d0 = f16_to_f32(wd0[b]);
    const float d1 = has1 ? f16_to_f32(wd1[b]) : 0.0f;
    for (int m = 0; m < a.M; ++m) {
      device const char4* xm = (device const char4*)a.X_qs + ulong(m) * k4 + ulong(i4);
      const float xs = a.X_d[ulong(m) * ulong(nblk) + ulong(b)];
      const char4 x0 = xm[0], x1 = xm[1], x2 = xm[2], x3 = xm[3];
      a0[m] = fma(d0 * xs, float(ncm_dot_i8x16(v00, v01, v02, v03, x0, x1, x2, x3)), a0[m]);
      if (has1) {
        a1[m] = fma(d1 * xs, float(ncm_dot_i8x16(v10, v11, v12, v13, x0, x1, x2, x3)), a1[m]);
      }
    }
  }
  for (int m = 0; m < a.M; ++m) {
    const float s0 = simd_sum(a0[m]);
    const float s1 = has1 ? simd_sum(a1[m]) : 0.0f;
    if (lane == 0u) {
      Y[ulong(m) * ulong(N_out) + ulong(n0)] = s0;
      if (has1) Y[ulong(m) * ulong(N_out) + ulong(n0 + 1)] = s1;
    }
  }
}

// ---------------------------------------------------------------------------
// 8. Hardware simdgroup_half8x8 -> float8x8 SOA Q8_0 x Q8_1 GEMM (M > 16 prefill).
//    Exact per-block integer dot in TG SRAM: every int8 in [-127, 127] is exact
//    in half, and the 32-element sum (<= 516,128) is exact in float before
//    scaling by (xs * wd), eliminating within-block pre-scaling drift.
//    Tile: 64x64, BK=32, ~24.5 KiB TG SRAM (sX=4KiB, sW=4KiB, sC=16KiB, scales=512B).
//    Grid: (ceil(N / 64), ceil(M / 64), 1), Block: 256 (8 simdgroups).
// ---------------------------------------------------------------------------

kernel void k_ncm_q8_gemm_sg(
    constant NcmQ8GemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_n = int(tgid.x) * 64;
  const int tile_m = int(tgid.y) * 64;
  if (tile_n >= a.N || tile_m >= a.M) return;

  threadgroup half  sX[64][32];  // 4 KiB
  threadgroup half  sW[64][32];  // 4 KiB
  threadgroup float sC[64][64];  // 16 KiB
  threadgroup float sXs[64];
  threadgroup float sWd[64];

  float acc_r[16] = {0.0f};
  const int wm = int(sg >> 1u) * 16;
  const int wn = int(sg & 1u) * 32;
  const int nblk = a.K >> 5;
  const int r_ld = int(tid >> 2u);        // 0..63
  const int c_ld = int((tid & 3u) << 3u); // 0, 8, 16, 24
  const int c_acc = int(tid & 63u);
  const int r0 = int(tid >> 6u);

  for (int b = 0; b < nblk; ++b) {
    const int gm = tile_m + r_ld;
    const int gn = tile_n + r_ld;
    if (gm < a.M) {
      if (c_ld == 0) sXs[r_ld] = a.X_d[ulong(gm) * ulong(nblk) + ulong(b)];
      device const char4* xp4 = (device const char4*)(a.X_qs + ulong(gm) * ulong(a.K) + ulong(b << 5) + ulong(c_ld));
      const char4 v0 = xp4[0], v1 = xp4[1];
      sX[r_ld][c_ld + 0] = half(v0.x); sX[r_ld][c_ld + 1] = half(v0.y);
      sX[r_ld][c_ld + 2] = half(v0.z); sX[r_ld][c_ld + 3] = half(v0.w);
      sX[r_ld][c_ld + 4] = half(v1.x); sX[r_ld][c_ld + 5] = half(v1.y);
      sX[r_ld][c_ld + 6] = half(v1.z); sX[r_ld][c_ld + 7] = half(v1.w);
    } else {
      if (c_ld == 0) sXs[r_ld] = 0.0f;
      for (int j = 0; j < 8; ++j) sX[r_ld][c_ld + j] = half(0.0f);
    }
    if (gn < a.N) {
      if (c_ld == 0) sWd[r_ld] = f16_to_f32(a.W_d[ulong(gn) * ulong(a.d_row_stride) + ulong(b)]);
      device const char4* wp4 = (device const char4*)(a.W_qs + ulong(gn) * ulong(a.K) + ulong(b << 5) + ulong(c_ld));
      const char4 v0 = wp4[0], v1 = wp4[1];
      sW[r_ld][c_ld + 0] = half(v0.x); sW[r_ld][c_ld + 1] = half(v0.y);
      sW[r_ld][c_ld + 2] = half(v0.z); sW[r_ld][c_ld + 3] = half(v0.w);
      sW[r_ld][c_ld + 4] = half(v1.x); sW[r_ld][c_ld + 5] = half(v1.y);
      sW[r_ld][c_ld + 6] = half(v1.z); sW[r_ld][c_ld + 7] = half(v1.w);
    } else {
      if (c_ld == 0) sWd[r_ld] = 0.0f;
      for (int j = 0; j < 8; ++j) sW[r_ld][c_ld + j] = half(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 bacc[2][4];
    for (int im = 0; im < 2; ++im) {
      for (int in = 0; in < 4; ++in) {
        bacc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
    }
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa0, fa1;
      simdgroup_load(fa0, &sX[wm + 0][ks], 32, ulong2(0, 0), false);
      simdgroup_load(fa1, &sX[wm + 8][ks], 32, ulong2(0, 0), false);
      for (int in = 0; in < 4; ++in) {
        simdgroup_half8x8 fb;
        simdgroup_load(fb, &sW[wn + in * 8][ks], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(bacc[0][in], fa0, fb, bacc[0][in]);
        simdgroup_multiply_accumulate(bacc[1][in], fa1, fb, bacc[1][in]);
      }
    }
    for (int im = 0; im < 2; ++im) {
      for (int in = 0; in < 4; ++in) {
        simdgroup_store(bacc[im][in], &sC[wm + im * 8][wn + in * 8], 64, ulong2(0, 0), false);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float wd = sWd[c_acc];
    for (int k = 0; k < 16; ++k) {
      const int r = r0 + k * 4;
      acc_r[k] = fma(sXs[r] * wd, sC[r][c_acc], acc_r[k]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int gn = tile_n + c_acc;
  if (gn < a.N) {
    for (int k = 0; k < 16; ++k) {
      const int gm = tile_m + r0 + k * 4;
      if (gm < a.M) {
        const ulong out_i = ulong(gm) * ulong(a.N) + ulong(gn);
        a.Y[out_i] = a.add_residual ? (a.Y[out_i] + acc_r[k]) : acc_r[k];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 9. Generic F32/F16/BF16 GEMV (single-pass M<=4 reuse) & simdgroup_float8x8 GEMM.
//    w_fmt: 0 = F32, 1 = F16, 2 = BF16.
// ---------------------------------------------------------------------------

struct NcmDenseGemvArgs {
  device const uchar* W;
  device const float* X;
  device float*       Y;
  int                 M;
  int                 N;
  int                 K;
  int                 w_fmt;
  int                 add_residual;
};

kernel void k_ncm_dense_gemv_any(
    constant NcmDenseGemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n0 = (int(tgid.x) * 4 + int(sg)) * 2;
  const int m0 = int(tgid.y) * 4;
  if (n0 >= a.N || m0 >= a.M) return;
  const bool has1 = (n0 + 1 < a.N);
  const int cnt = min(4, a.M - m0);

  if (a.w_fmt == 0 && (a.K & 3) == 0) {
    const int k4 = a.K >> 2;
    device const float4* w0 = (device const float4*)((device const float*)a.W + ulong(n0) * ulong(a.K));
    device const float4* w1 = has1 ? (w0 + ulong(k4)) : w0;
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = int(lane); c < k4; c += 32) {
      const float4 v0 = w0[c];
      const float4 v1 = has1 ? w1[c] : float4(0.0f);
      for (int j = 0; j < cnt; ++j) {
        device const float4* xj = (device const float4*)(a.X + ulong(m0 + j) * ulong(a.K));
        const float4 xv = xj[c];
        a0[j] = fma(v0.x, xv.x, fma(v0.y, xv.y, fma(v0.z, xv.z, fma(v0.w, xv.w, a0[j]))));
        if (has1) a1[j] = fma(v1.x, xv.x, fma(v1.y, xv.y, fma(v1.z, xv.z, fma(v1.w, xv.w, a1[j]))));
      }
    }
    for (int j = 0; j < cnt; ++j) {
      const float s0 = simd_sum(a0[j]);
      const float s1 = has1 ? simd_sum(a1[j]) : 0.0f;
      if (lane == 0u) {
        const ulong idx = ulong(m0 + j) * ulong(a.N) + ulong(n0);
        a.Y[idx] = a.add_residual ? (a.Y[idx] + s0) : s0;
        if (has1) a.Y[idx + 1ul] = a.add_residual ? (a.Y[idx + 1ul] + s1) : s1;
      }
    }
    return;
  }

  for (int j = 0; j < cnt; ++j) {
    device const float* xm = a.X + ulong(m0 + j) * ulong(a.K);
    for (int r = 0; r < (has1 ? 2 : 1); ++r) {
      const int n = n0 + r;
      float acc = 0.0f;
      if (a.w_fmt == 0) {
        device const float* wr = (device const float*)a.W + ulong(n) * ulong(a.K);
        for (int c = int(lane); c < a.K; c += 32) acc = fma(wr[c], xm[c], acc);
      } else if (a.w_fmt == 1) {
        device const ushort* wr = (device const ushort*)a.W + ulong(n) * ulong(a.K);
        for (int c = int(lane); c < a.K; c += 32) acc = fma(f16_to_f32(wr[c]), xm[c], acc);
      } else {
        device const ushort* wr = (device const ushort*)a.W + ulong(n) * ulong(a.K);
        for (int c = int(lane); c < a.K; c += 32) acc = fma(bf16_to_f32(wr[c]), xm[c], acc);
      }
      acc = simd_sum(acc);
      if (lane == 0u) {
        const ulong idx = ulong(m0 + j) * ulong(a.N) + ulong(n);
        a.Y[idx] = a.add_residual ? (a.Y[idx] + acc) : acc;
      }
    }
  }
}

kernel void k_ncm_dense_gemm_sg(
    constant NcmDenseGemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_n = int(tgid.x) * 64;
  const int tile_m = int(tgid.y) * 64;
  if (tile_n >= a.N || tile_m >= a.M) return;

  threadgroup float sX[64][16];  // 4 KiB
  threadgroup float sW[64][16];  // 4 KiB
  threadgroup float sC[32][64];  // 8 KiB

  simdgroup_float8x8 acc[2][4];
  for (int im = 0; im < 2; ++im) {
    for (int in = 0; in < 4; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const int wm = int(sg >> 1u) * 16;
  const int wn = int(sg & 1u) * 32;
  const int lr = int(tid >> 2u);
  const int lc = int((tid & 3u) << 2u);
  const int gm_ld = tile_m + lr;
  const int gn_ld = tile_n + lr;

  for (int k0 = 0; k0 < a.K; k0 += 16) {
    for (int j = 0; j < 4; ++j) {
      const int gk = k0 + lc + j;
      sX[lr][lc + j] = (gm_ld < a.M && gk < a.K) ? a.X[ulong(gm_ld) * ulong(a.K) + ulong(gk)] : 0.0f;
      float wv = 0.0f;
      if (gn_ld < a.N && gk < a.K) {
        const ulong wi = ulong(gn_ld) * ulong(a.K) + ulong(gk);
        if (a.w_fmt == 0) wv = ((device const float*)a.W)[wi];
        else if (a.w_fmt == 1) wv = f16_to_f32(((device const ushort*)a.W)[wi]);
        else wv = bf16_to_f32(((device const ushort*)a.W)[wi]);
      }
      sW[lr][lc + j] = wv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ks = 0; ks < 16; ks += 8) {
      simdgroup_float8x8 fa0, fa1;
      simdgroup_load(fa0, &sX[wm + 0][ks], 16, ulong2(0, 0), false);
      simdgroup_load(fa1, &sX[wm + 8][ks], 16, ulong2(0, 0), false);
      for (int in = 0; in < 4; ++in) {
        simdgroup_float8x8 fb;
        simdgroup_load(fb, &sW[wn + in * 8][ks], 16, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
        simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int my_half = int(sg >> 2u);
  for (int half_idx = 0; half_idx < 2; ++half_idx) {
    if (my_half == half_idx) {
      const int local_wm = wm - half_idx * 32;
      for (int im = 0; im < 2; ++im) {
        for (int in = 0; in < 4; ++in) {
          simdgroup_store(acc[im][in], &sC[local_wm + im * 8][wn + in * 8], 64, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < 32 * 64; idx += 256) {
      const int r = idx >> 6;
      const int c = idx & 63;
      const int gm = tile_m + half_idx * 32 + r;
      const int gn = tile_n + c;
      if (gm < a.M && gn < a.N) {
        const ulong out_i = ulong(gm) * ulong(a.N) + ulong(gn);
        const float v = sC[r][c];
        a.Y[out_i] = a.add_residual ? (a.Y[out_i] + v) : v;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---------------------------------------------------------------------------
// 10. Fused 24-TG 3-Householder Gated Delta Product (GDP) Kernel!
//     Grid: (n_heads=24, 1, 1), Block: 256 (8 simdgroups).
// ---------------------------------------------------------------------------

struct NcmGdpStepArgs {
  device const float* Q_in;
  device const float* K_in;
  device const float* V_in;
  device const float* decay_in;
  device const float* beta_in;
  device const float* gate_in;
  device const float* conv_w;
  device const float* ssm_a;
  device const float* dt_bias;
  device const float* o_norm_w;
  device float*       conv_state;
  device float*       ssm_state;
  device float*       out;
  device char*        out_qs;
  device float*       out_qd;
  device float*       ssm_trace;
  device float*       conv_trace;
  int                 M;
  int                 n_heads;
  int                 num_householder;
  int                 has_decay_min;
  float               decay_min;
  float               rms_eps;
};

kernel void k_ncm_gdp_conv_delta3_norm_gate(
    constant NcmGdpStepArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int h = int(tgid.x);
  if (h >= a.n_heads) return;

  constexpr int kDk = 128;
  constexpr int kDv = 64;
  const int q_dim = a.n_heads * kDk;
  const int k_dim = a.num_householder * a.n_heads * kDk;
  const int v_dim = a.num_householder * a.n_heads * kDv;
  const int total_conv = q_dim + k_dim + v_dim;

  float S[8][4];
  device float* sh_base = a.ssm_state + ulong(h) * ulong(kDv * kDk);
  for (int r = 0; r < 8; ++r) {
    const int v_idx = int(sg) * 8 + r;
    const float4 v4 = *((device const float4*)(sh_base + v_idx * kDk + int(lane) * 4));
    S[r][0] = v4.x; S[r][1] = v4.y; S[r][2] = v4.z; S[r][3] = v4.w;
  }

  threadgroup float s_ch[3][896];  // 10.5 KiB
  threadgroup float s_q[kDk];
  threadgroup float s_k[kNcmGdpMaxHouseholder][kDk];
  threadgroup float s_v[kNcmGdpMaxHouseholder][kDv];
  threadgroup float s_og[kDv];
  threadgroup float s_norm_ss[8];

  const int q_ch = h * kDk + int(tid);
  const int v_base_tg = kDk + a.num_householder * kDk;
  if (int(tid) < kDk) {
    s_ch[0][tid] = a.conv_state[0 * total_conv + q_ch];
    s_ch[1][tid] = a.conv_state[1 * total_conv + q_ch];
    s_ch[2][tid] = a.conv_state[2 * total_conv + q_ch];
    for (int u = 0; u < a.num_householder; ++u) {
      const int c_ch = q_dim + (u * a.n_heads + h) * kDk + int(tid);
      const int lc = kDk + u * kDk + int(tid);
      s_ch[0][lc] = a.conv_state[0 * total_conv + c_ch];
      s_ch[1][lc] = a.conv_state[1 * total_conv + c_ch];
      s_ch[2][lc] = a.conv_state[2 * total_conv + c_ch];
    }
  } else if (int(tid) < 128 + kDv) {
    const int vi = int(tid) - 128;
    for (int u = 0; u < a.num_householder; ++u) {
      const int c_ch = q_dim + k_dim + (u * a.n_heads + h) * kDv + vi;
      const int lc = v_base_tg + u * kDv + vi;
      s_ch[0][lc] = a.conv_state[0 * total_conv + c_ch];
      s_ch[1][lc] = a.conv_state[1 * total_conv + c_ch];
      s_ch[2][lc] = a.conv_state[2 * total_conv + c_ch];
    }
  }

  const float a_h = a.ssm_a[h];
  const float bias_h = a.dt_bias ? a.dt_bias[h] : 0.0f;
  const float q_scale = rsqrt(float(kDk));
  const float o_nw = (int(tid) < kDv) ? a.o_norm_w[h * kDv + int(tid)] : 0.0f;

  for (int m = 0; m < a.M; ++m) {
    if (int(tid) < kDk) {
      const float xq = a.Q_in[ulong(m) * ulong(q_dim) + ulong(q_ch)];
      const float4 qw4 = *((device const float4*)(a.conv_w + ulong(q_ch) * 4ul));
      const float h0 = s_ch[0][tid], h1 = s_ch[1][tid], h2 = s_ch[2][tid];
      const float yq = fma(h0, qw4.x, fma(h1, qw4.y, fma(h2, qw4.z, xq * qw4.w)));
      s_ch[0][tid] = h1; s_ch[1][tid] = h2; s_ch[2][tid] = xq;
      s_q[tid] = ncm_silu(yq);
      for (int u = 0; u < a.num_householder; ++u) {
        const int k_off = (u * a.n_heads + h) * kDk + int(tid);
        const int c_ch = q_dim + k_off;
        const int lc = kDk + u * kDk + int(tid);
        const float xk = a.K_in[ulong(m) * ulong(k_dim) + ulong(k_off)];
        const float4 kw4 = *((device const float4*)(a.conv_w + ulong(c_ch) * 4ul));
        const float kh0 = s_ch[0][lc], kh1 = s_ch[1][lc], kh2 = s_ch[2][lc];
        const float yk = fma(kh0, kw4.x, fma(kh1, kw4.y, fma(kh2, kw4.z, xk * kw4.w)));
        s_ch[0][lc] = kh1; s_ch[1][lc] = kh2; s_ch[2][lc] = xk;
        s_k[u][tid] = ncm_silu(yk);
      }
    } else if (int(tid) < 128 + kDv) {
      const int vi = int(tid) - 128;
      for (int u = 0; u < a.num_householder; ++u) {
        const int v_off = (u * a.n_heads + h) * kDv + vi;
        const int c_ch = q_dim + k_dim + v_off;
        const int lc = v_base_tg + u * kDv + vi;
        const float xv = a.V_in[ulong(m) * ulong(v_dim) + ulong(v_off)];
        const float4 vw4 = *((device const float4*)(a.conv_w + ulong(c_ch) * 4ul));
        const float vh0 = s_ch[0][lc], vh1 = s_ch[1][lc], vh2 = s_ch[2][lc];
        const float yv = fma(vh0, vw4.x, fma(vh1, vw4.y, fma(vh2, vw4.z, xv * vw4.w)));
        s_ch[0][lc] = vh1; s_ch[1][lc] = vh2; s_ch[2][lc] = xv;
        s_v[u][vi] = ncm_silu(yv);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      float sq = 0.0f;
      float qv[4];
      for (int j = 0; j < 4; ++j) {
        qv[j] = s_q[lane * 4u + uint(j)];
        sq = fma(qv[j], qv[j], sq);
      }
      const float inv = rsqrt(simd_sum(sq) + 1e-6f) * q_scale;
      for (int j = 0; j < 4; ++j) s_q[lane * 4u + uint(j)] = qv[j] * inv;
    } else if (int(sg) <= a.num_householder) {
      const int u = int(sg) - 1;
      float sk = 0.0f;
      float kv[4];
      for (int j = 0; j < 4; ++j) {
        kv[j] = s_k[u][lane * 4u + uint(j)];
        sk = fma(kv[j], kv[j], sk);
      }
      const float inv = rsqrt(simd_sum(sk) + 1e-6f);
      for (int j = 0; j < 4; ++j) s_k[u][lane * 4u + uint(j)] = kv[j] * inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float log_g = a_h * ncm_softplus(a.decay_in[ulong(m) * ulong(a.n_heads) + ulong(h)] + bias_h);
    if (a.has_decay_min && log_g < a.decay_min) log_g = a.decay_min;
    const float g_decay = exp(log_g);
    for (int r = 0; r < 8; ++r) {
      for (int j = 0; j < 4; ++j) S[r][j] *= g_decay;
    }

    for (int u = 0; u < a.num_householder; ++u) {
      const float beta_u = ncm_sigmoid(
          a.beta_in[ulong(m) * ulong(a.num_householder * a.n_heads) + ulong(u * a.n_heads + h)]);
      const float k0 = s_k[u][lane * 4u + 0u];
      const float k1 = s_k[u][lane * 4u + 1u];
      const float k2 = s_k[u][lane * 4u + 2u];
      const float k3 = s_k[u][lane * 4u + 3u];
      for (int r = 0; r < 8; ++r) {
        float sk = fma(S[r][0], k0, fma(S[r][1], k1, fma(S[r][2], k2, S[r][3] * k3)));
        sk = simd_sum(sk);
        const float dr = beta_u * (s_v[u][int(sg) * 8 + r] - sk);
        S[r][0] = fma(dr, k0, S[r][0]);
        S[r][1] = fma(dr, k1, S[r][1]);
        S[r][2] = fma(dr, k2, S[r][2]);
        S[r][3] = fma(dr, k3, S[r][3]);
      }
    }

    if (a.ssm_trace) {
      device float* st_dst = a.ssm_trace + (ulong(m) * ulong(a.n_heads) + ulong(h)) * ulong(kDv * kDk);
      for (int r = 0; r < 8; ++r) {
        const int v_idx = int(sg) * 8 + r;
        *((device float4*)(st_dst + v_idx * kDk + int(lane) * 4)) =
            float4(S[r][0], S[r][1], S[r][2], S[r][3]);
      }
    }
    if (a.conv_trace) {
      device float* ct_dst = a.conv_trace + ulong(m) * ulong(3 * total_conv);
      if (int(tid) < kDk) {
        ct_dst[0 * total_conv + q_ch] = s_ch[0][tid];
        ct_dst[1 * total_conv + q_ch] = s_ch[1][tid];
        ct_dst[2 * total_conv + q_ch] = s_ch[2][tid];
        for (int u = 0; u < a.num_householder; ++u) {
          const int c_ch = q_dim + (u * a.n_heads + h) * kDk + int(tid);
          const int lc = kDk + u * kDk + int(tid);
          ct_dst[0 * total_conv + c_ch] = s_ch[0][lc];
          ct_dst[1 * total_conv + c_ch] = s_ch[1][lc];
          ct_dst[2 * total_conv + c_ch] = s_ch[2][lc];
        }
      } else if (int(tid) < 128 + kDv) {
        const int vi = int(tid) - 128;
        for (int u = 0; u < a.num_householder; ++u) {
          const int c_ch = q_dim + k_dim + (u * a.n_heads + h) * kDv + vi;
          const int lc = v_base_tg + u * kDv + vi;
          ct_dst[0 * total_conv + c_ch] = s_ch[0][lc];
          ct_dst[1 * total_conv + c_ch] = s_ch[1][lc];
          ct_dst[2 * total_conv + c_ch] = s_ch[2][lc];
        }
      }
    }

    const float q0 = s_q[lane * 4u + 0u];
    const float q1 = s_q[lane * 4u + 1u];
    const float q2 = s_q[lane * 4u + 2u];
    const float q3 = s_q[lane * 4u + 3u];
    float wave_ss = 0.0f;
    for (int r = 0; r < 8; ++r) {
      float ov = fma(S[r][0], q0, fma(S[r][1], q1, fma(S[r][2], q2, S[r][3] * q3)));
      ov = simd_sum(ov);
      if (lane == 0u) {
        const int vi = int(sg) * 8 + r;
        const float gv = a.gate_in[ulong(m) * ulong(a.n_heads * kDv) + ulong(h * kDv + vi)];
        const float og = ov * ncm_silu(gv);
        s_og[vi] = og;
        wave_ss = fma(og, og, wave_ss);
      }
    }
    if (lane == 0u) s_norm_ss[sg] = wave_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(tid) < kDv) {
      float tot = 0.0f;
      for (int w = 0; w < 8; ++w) tot += s_norm_ss[w];
      const float inv_rms = rsqrt(tot / float(kDv) + a.rms_eps);
      const int ch = h * kDv + int(tid);
      const float val = s_og[tid] * inv_rms * o_nw;
      a.out[ulong(m) * ulong(a.n_heads * kDv) + ulong(ch)] = val;
      if (a.out_qs) {
        const int blk = h * 2 + int(sg);
        const int nblk_out = a.n_heads * 2;
        ncm_quant_block32(val, lane,
            a.out_qs + ulong(m) * ulong(a.n_heads * kDv) + ulong(blk << 5),
            a.out_qd + ulong(m) * ulong(nblk_out) + ulong(blk));
      }
    }
    if (m + 1 < a.M) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (int(tid) < kDk) {
    a.conv_state[0 * total_conv + q_ch] = s_ch[0][tid];
    a.conv_state[1 * total_conv + q_ch] = s_ch[1][tid];
    a.conv_state[2 * total_conv + q_ch] = s_ch[2][tid];
    for (int u = 0; u < a.num_householder; ++u) {
      const int c_ch = q_dim + (u * a.n_heads + h) * kDk + int(tid);
      const int lc = kDk + u * kDk + int(tid);
      a.conv_state[0 * total_conv + c_ch] = s_ch[0][lc];
      a.conv_state[1 * total_conv + c_ch] = s_ch[1][lc];
      a.conv_state[2 * total_conv + c_ch] = s_ch[2][lc];
    }
  } else if (int(tid) < 128 + kDv) {
    const int vi = int(tid) - 128;
    for (int u = 0; u < a.num_householder; ++u) {
      const int c_ch = q_dim + k_dim + (u * a.n_heads + h) * kDv + vi;
      const int lc = v_base_tg + u * kDv + vi;
      a.conv_state[0 * total_conv + c_ch] = s_ch[0][lc];
      a.conv_state[1 * total_conv + c_ch] = s_ch[1][lc];
      a.conv_state[2 * total_conv + c_ch] = s_ch[2][lc];
    }
  }
  for (int r = 0; r < 8; ++r) {
    const int v_idx = int(sg) * 8 + r;
    *((device float4*)(sh_base + v_idx * kDk + int(lane) * 4)) =
        float4(S[r][0], S[r][1], S[r][2], S[r][3]);
  }
}

// Batched multi-slot 1-token GDP step. Grid: (n_heads=24, B, 1), Block: 256.
struct NcmGdpStepSlotsArgs {
  device const float* Q_in;
  device const float* K_in;
  device const float* V_in;
  device const float* decay_in;
  device const float* beta_in;
  device const float* gate_in;
  device const float* conv_w;
  device const float* ssm_a;
  device const float* dt_bias;
  device const float* o_norm_w;
  device const ulong* conv_ptrs;
  device const ulong* ssm_ptrs;
  device float*       out;
  device char*        out_qs;
  device float*       out_qd;
  int                 B;
  int                 n_heads;
  int                 num_householder;
  int                 has_decay_min;
  float               decay_min;
  float               rms_eps;
};

kernel void k_ncm_gdp_step_slots(
    constant NcmGdpStepSlotsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int h = int(tgid.x);
  const int b = int(tgid.y);
  if (h >= a.n_heads || b >= a.B) return;

  constexpr int kDk = 128;
  constexpr int kDv = 64;
  const int q_dim = a.n_heads * kDk;
  const int k_dim = a.num_householder * a.n_heads * kDk;
  const int v_dim = a.num_householder * a.n_heads * kDv;
  const int total_conv = q_dim + k_dim + v_dim;

  device float* conv_state = (device float*)a.conv_ptrs[b];
  device float* ssm_state = (device float*)a.ssm_ptrs[b];
  device float* sh_base = ssm_state + ulong(h) * ulong(kDv * kDk);

  float S[8][4];
  for (int r = 0; r < 8; ++r) {
    const int v_idx = int(sg) * 8 + r;
    const float4 v4 = *((device const float4*)(sh_base + v_idx * kDk + int(lane) * 4));
    S[r][0] = v4.x; S[r][1] = v4.y; S[r][2] = v4.z; S[r][3] = v4.w;
  }

  threadgroup float s_q[kDk];
  threadgroup float s_k[kNcmGdpMaxHouseholder][kDk];
  threadgroup float s_v[kNcmGdpMaxHouseholder][kDv];
  threadgroup float s_og[kDv];
  threadgroup float s_norm_ss[8];

  const int q_ch = h * kDk + int(tid);
  if (int(tid) < kDk) {
    const float xq = a.Q_in[ulong(b) * ulong(q_dim) + ulong(q_ch)];
    const float4 qw4 = *((device const float4*)(a.conv_w + ulong(q_ch) * 4ul));
    const float h0 = conv_state[0 * total_conv + q_ch];
    const float h1 = conv_state[1 * total_conv + q_ch];
    const float h2 = conv_state[2 * total_conv + q_ch];
    s_q[tid] = ncm_silu(fma(h0, qw4.x, fma(h1, qw4.y, fma(h2, qw4.z, xq * qw4.w))));
    conv_state[0 * total_conv + q_ch] = h1;
    conv_state[1 * total_conv + q_ch] = h2;
    conv_state[2 * total_conv + q_ch] = xq;
    for (int u = 0; u < a.num_householder; ++u) {
      const int k_off = (u * a.n_heads + h) * kDk + int(tid);
      const int c_ch = q_dim + k_off;
      const float xk = a.K_in[ulong(b) * ulong(k_dim) + ulong(k_off)];
      const float4 kw4 = *((device const float4*)(a.conv_w + ulong(c_ch) * 4ul));
      const float kh0 = conv_state[0 * total_conv + c_ch];
      const float kh1 = conv_state[1 * total_conv + c_ch];
      const float kh2 = conv_state[2 * total_conv + c_ch];
      s_k[u][tid] = ncm_silu(fma(kh0, kw4.x, fma(kh1, kw4.y, fma(kh2, kw4.z, xk * kw4.w))));
      conv_state[0 * total_conv + c_ch] = kh1;
      conv_state[1 * total_conv + c_ch] = kh2;
      conv_state[2 * total_conv + c_ch] = xk;
    }
  } else if (int(tid) < 128 + kDv) {
    const int vi = int(tid) - 128;
    for (int u = 0; u < a.num_householder; ++u) {
      const int v_off = (u * a.n_heads + h) * kDv + vi;
      const int c_ch = q_dim + k_dim + v_off;
      const float xv = a.V_in[ulong(b) * ulong(v_dim) + ulong(v_off)];
      const float4 vw4 = *((device const float4*)(a.conv_w + ulong(c_ch) * 4ul));
      const float vh0 = conv_state[0 * total_conv + c_ch];
      const float vh1 = conv_state[1 * total_conv + c_ch];
      const float vh2 = conv_state[2 * total_conv + c_ch];
      s_v[u][vi] = ncm_silu(fma(vh0, vw4.x, fma(vh1, vw4.y, fma(vh2, vw4.z, xv * vw4.w))));
      conv_state[0 * total_conv + c_ch] = vh1;
      conv_state[1 * total_conv + c_ch] = vh2;
      conv_state[2 * total_conv + c_ch] = xv;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float q_scale = rsqrt(float(kDk));
  if (sg == 0u) {
    float sq = 0.0f, qv[4];
    for (int j = 0; j < 4; ++j) { qv[j] = s_q[lane * 4u + uint(j)]; sq = fma(qv[j], qv[j], sq); }
    const float inv = rsqrt(simd_sum(sq) + 1e-6f) * q_scale;
    for (int j = 0; j < 4; ++j) s_q[lane * 4u + uint(j)] = qv[j] * inv;
  } else if (int(sg) <= a.num_householder) {
    const int u = int(sg) - 1;
    float sk = 0.0f, kv[4];
    for (int j = 0; j < 4; ++j) { kv[j] = s_k[u][lane * 4u + uint(j)]; sk = fma(kv[j], kv[j], sk); }
    const float inv = rsqrt(simd_sum(sk) + 1e-6f);
    for (int j = 0; j < 4; ++j) s_k[u][lane * 4u + uint(j)] = kv[j] * inv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float bias_h = a.dt_bias ? a.dt_bias[h] : 0.0f;
  float log_g = a.ssm_a[h] * ncm_softplus(a.decay_in[ulong(b) * ulong(a.n_heads) + ulong(h)] + bias_h);
  if (a.has_decay_min && log_g < a.decay_min) log_g = a.decay_min;
  const float g_decay = exp(log_g);
  for (int r = 0; r < 8; ++r) {
    for (int j = 0; j < 4; ++j) S[r][j] *= g_decay;
  }

  for (int u = 0; u < a.num_householder; ++u) {
    const float beta_u = ncm_sigmoid(
        a.beta_in[ulong(b) * ulong(a.num_householder * a.n_heads) + ulong(u * a.n_heads + h)]);
    const float k0 = s_k[u][lane * 4u + 0u];
    const float k1 = s_k[u][lane * 4u + 1u];
    const float k2 = s_k[u][lane * 4u + 2u];
    const float k3 = s_k[u][lane * 4u + 3u];
    for (int r = 0; r < 8; ++r) {
      float sk = simd_sum(fma(S[r][0], k0, fma(S[r][1], k1, fma(S[r][2], k2, S[r][3] * k3))));
      const float dr = beta_u * (s_v[u][int(sg) * 8 + r] - sk);
      S[r][0] = fma(dr, k0, S[r][0]); S[r][1] = fma(dr, k1, S[r][1]);
      S[r][2] = fma(dr, k2, S[r][2]); S[r][3] = fma(dr, k3, S[r][3]);
    }
  }

  const float q0 = s_q[lane * 4u + 0u];
  const float q1 = s_q[lane * 4u + 1u];
  const float q2 = s_q[lane * 4u + 2u];
  const float q3 = s_q[lane * 4u + 3u];
  float wave_ss = 0.0f;
  for (int r = 0; r < 8; ++r) {
    float ov = simd_sum(fma(S[r][0], q0, fma(S[r][1], q1, fma(S[r][2], q2, S[r][3] * q3))));
    if (lane == 0u) {
      const int vi = int(sg) * 8 + r;
      const float gv = a.gate_in[ulong(b) * ulong(a.n_heads * kDv) + ulong(h * kDv + vi)];
      const float og = ov * ncm_silu(gv);
      s_og[vi] = og;
      wave_ss = fma(og, og, wave_ss);
    }
  }
  if (lane == 0u) s_norm_ss[sg] = wave_ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (int(tid) < kDv) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += s_norm_ss[w];
    const float inv_rms = rsqrt(tot / float(kDv) + a.rms_eps);
    const int ch = h * kDv + int(tid);
    const float val = s_og[tid] * inv_rms * a.o_norm_w[ch];
    a.out[ulong(b) * ulong(a.n_heads * kDv) + ulong(ch)] = val;
    if (a.out_qs) {
      const int blk = h * 2 + int(sg);
      const int nblk_out = a.n_heads * 2;
      ncm_quant_block32(val, lane,
          a.out_qs + ulong(b) * ulong(a.n_heads * kDv) + ulong(blk << 5),
          a.out_qd + ulong(b) * ulong(nblk_out) + ulong(blk));
    }
  }
  for (int r = 0; r < 8; ++r) {
    const int v_idx = int(sg) * 8 + r;
    *((device float4*)(sh_base + v_idx * kDk + int(lane) * 4)) =
        float4(S[r][0], S[r][1], S[r][2], S[r][3]);
  }
}

// Parallel GDP Prefill Pass 1/2/3 (used for M >= 16!).
struct NcmGdpPrefillConvArgs {
  device const float* Q_in;
  device const float* K_in;
  device const float* V_in;
  device const float* conv_w;
  device const float* conv_state;
  device half*        Q_conv;
  device half*        K_conv;
  device half*        V_conv;
  int                 M;
  int                 n_heads;
  int                 num_householder;
};

kernel void k_ncm_gdp_prefill_conv_norm(
    constant NcmGdpPrefillConvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int h = int(tgid.x);
  const int m0 = int(tgid.y) * 16;
  if (h >= a.n_heads || m0 >= a.M) return;
  const int m_end = min(a.M, m0 + 16);
  constexpr int kDk = 128;
  constexpr int kDv = 64;
  const int q_dim = a.n_heads * kDk;
  const int k_dim = a.num_householder * a.n_heads * kDk;
  const int v_dim = a.num_householder * a.n_heads * kDv;
  const int total_conv = q_dim + k_dim + v_dim;

  if (sg == 0u) {
    const int q_ch0 = h * kDk + int(lane) * 4;
    float4 w[4];
    float h0[4], h1[4], h2[4];
    for (int j = 0; j < 4; ++j) {
      const int c = q_ch0 + j;
      w[j] = *((device const float4*)(a.conv_w + ulong(c) * 4ul));
      h0[j] = (m0 >= 3) ? a.Q_in[ulong(m0 - 3) * ulong(q_dim) + ulong(c)]
                        : a.conv_state[ulong(m0) * ulong(total_conv) + ulong(c)];
      h1[j] = (m0 >= 2) ? a.Q_in[ulong(m0 - 2) * ulong(q_dim) + ulong(c)]
                        : a.conv_state[ulong(m0 + 1) * ulong(total_conv) + ulong(c)];
      h2[j] = (m0 >= 1) ? a.Q_in[ulong(m0 - 1) * ulong(q_dim) + ulong(c)]
                        : a.conv_state[ulong(m0 + 2) * ulong(total_conv) + ulong(c)];
    }
    const float q_scale = rsqrt(float(kDk));
    for (int m = m0; m < m_end; ++m) {
      const float4 x4 = *((device const float4*)(a.Q_in + ulong(m) * ulong(q_dim) + ulong(q_ch0)));
      const float xv[4] = {x4.x, x4.y, x4.z, x4.w};
      float qv[4], sq = 0.0f;
      for (int j = 0; j < 4; ++j) {
        const float y = ncm_silu(fma(h0[j], w[j].x, fma(h1[j], w[j].y, fma(h2[j], w[j].z, xv[j] * w[j].w))));
        h0[j] = h1[j]; h1[j] = h2[j]; h2[j] = xv[j];
        qv[j] = y;
        sq = fma(y, y, sq);
      }
      const float inv = rsqrt(simd_sum(sq) + 1e-6f) * q_scale;
      device half* dst = a.Q_conv + ulong(m) * ulong(q_dim) + ulong(q_ch0);
      for (int j = 0; j < 4; ++j) dst[j] = half(qv[j] * inv);
    }
  } else if (int(sg) <= a.num_householder) {
    const int u = int(sg) - 1;
    const int k_off0 = (u * a.n_heads + h) * kDk + int(lane) * 4;
    const int v_off0 = (u * a.n_heads + h) * kDv + int(lane) * 2;
    float4 kw[4], vw[2];
    float kh0[4], kh1[4], kh2[4], vh0[2], vh1[2], vh2[2];
    for (int j = 0; j < 4; ++j) {
      const int ko = k_off0 + j;
      const int cc = q_dim + ko;
      kw[j] = *((device const float4*)(a.conv_w + ulong(cc) * 4ul));
      kh0[j] = (m0 >= 3) ? a.K_in[ulong(m0 - 3) * ulong(k_dim) + ulong(ko)]
                         : a.conv_state[ulong(m0) * ulong(total_conv) + ulong(cc)];
      kh1[j] = (m0 >= 2) ? a.K_in[ulong(m0 - 2) * ulong(k_dim) + ulong(ko)]
                         : a.conv_state[ulong(m0 + 1) * ulong(total_conv) + ulong(cc)];
      kh2[j] = (m0 >= 1) ? a.K_in[ulong(m0 - 1) * ulong(k_dim) + ulong(ko)]
                         : a.conv_state[ulong(m0 + 2) * ulong(total_conv) + ulong(cc)];
    }
    for (int j = 0; j < 2; ++j) {
      const int vo = v_off0 + j;
      const int cc = q_dim + k_dim + vo;
      vw[j] = *((device const float4*)(a.conv_w + ulong(cc) * 4ul));
      vh0[j] = (m0 >= 3) ? a.V_in[ulong(m0 - 3) * ulong(v_dim) + ulong(vo)]
                         : a.conv_state[ulong(m0) * ulong(total_conv) + ulong(cc)];
      vh1[j] = (m0 >= 2) ? a.V_in[ulong(m0 - 2) * ulong(v_dim) + ulong(vo)]
                         : a.conv_state[ulong(m0 + 1) * ulong(total_conv) + ulong(cc)];
      vh2[j] = (m0 >= 1) ? a.V_in[ulong(m0 - 1) * ulong(v_dim) + ulong(vo)]
                         : a.conv_state[ulong(m0 + 2) * ulong(total_conv) + ulong(cc)];
    }
    for (int m = m0; m < m_end; ++m) {
      const float4 xk4 = *((device const float4*)(a.K_in + ulong(m) * ulong(k_dim) + ulong(k_off0)));
      const float xkv[4] = {xk4.x, xk4.y, xk4.z, xk4.w};
      float kv[4], sk = 0.0f;
      for (int j = 0; j < 4; ++j) {
        const float y = ncm_silu(fma(kh0[j], kw[j].x, fma(kh1[j], kw[j].y, fma(kh2[j], kw[j].z, xkv[j] * kw[j].w))));
        kh0[j] = kh1[j]; kh1[j] = kh2[j]; kh2[j] = xkv[j];
        kv[j] = y;
        sk = fma(y, y, sk);
      }
      const float inv = rsqrt(simd_sum(sk) + 1e-6f);
      device half* dk = a.K_conv + ulong(m) * ulong(k_dim) + ulong(k_off0);
      for (int j = 0; j < 4; ++j) dk[j] = half(kv[j] * inv);

      const float2 xv2 = *((device const float2*)(a.V_in + ulong(m) * ulong(v_dim) + ulong(v_off0)));
      const float yv0 = ncm_silu(fma(vh0[0], vw[0].x, fma(vh1[0], vw[0].y, fma(vh2[0], vw[0].z, xv2.x * vw[0].w))));
      const float yv1 = ncm_silu(fma(vh0[1], vw[1].x, fma(vh1[1], vw[1].y, fma(vh2[1], vw[1].z, xv2.y * vw[1].w))));
      vh0[0] = vh1[0]; vh1[0] = vh2[0]; vh2[0] = xv2.x;
      vh0[1] = vh1[1]; vh1[1] = vh2[1]; vh2[1] = xv2.y;
      device half* dv = a.V_conv + ulong(m) * ulong(v_dim) + ulong(v_off0);
      dv[0] = half(yv0); dv[1] = half(yv1);
    }
  }
}

struct NcmGdpPrefillRecurArgs {
  device const float* Q_in;
  device const float* K_in;
  device const float* V_in;
  device const half*  Q_conv;
  device const half*  K_conv;
  device const half*  V_conv;
  device const float* decay_in;
  device const float* beta_in;
  device const float* ssm_a;
  device const float* dt_bias;
  device float*       conv_state;
  device float*       ssm_state;
  device float*       raw_out;
  int                 M;
  int                 n_heads;
  int                 num_householder;
  int                 has_decay_min;
  float               decay_min;
};

kernel void k_ncm_gdp_prefill_recur(
    constant NcmGdpPrefillRecurArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int h = int(tgid.x);
  const int row_tile = int(tgid.y);
  if (h >= a.n_heads || row_tile >= 4) return;
  constexpr int kDk = 128;
  constexpr int kDv = 64;
  const int q_dim = a.n_heads * kDk;
  const int k_dim = a.num_householder * a.n_heads * kDk;
  const int v_dim = a.num_householder * a.n_heads * kDv;
  const int total_conv = q_dim + k_dim + v_dim;

  if (row_tile == 0 && a.M >= 3) {
    for (int tap = 0; tap < 3; ++tap) {
      const ulong ms = ulong(a.M - 3 + tap);
      const ulong cs = ulong(tap) * ulong(total_conv);
      const int q_ch = h * kDk + int(tid);
      a.conv_state[cs + ulong(q_ch)] = a.Q_in[ms * ulong(q_dim) + ulong(q_ch)];
      for (int u = 0; u < a.num_householder; ++u) {
        const int k_off = (u * a.n_heads + h) * kDk + int(tid);
        a.conv_state[cs + ulong(q_dim + k_off)] = a.K_in[ms * ulong(k_dim) + ulong(k_off)];
      }
      if (int(tid) < kDv) {
        for (int u = 0; u < a.num_householder; ++u) {
          const int v_off = (u * a.n_heads + h) * kDv + int(tid);
          a.conv_state[cs + ulong(q_dim + k_dim + v_off)] = a.V_in[ms * ulong(v_dim) + ulong(v_off)];
        }
      }
    }
  }

  const int v_base = row_tile * 16 + int(sg) * 4;
  float S[4][4];
  device float* sh_base = a.ssm_state + ulong(h) * ulong(kDv * kDk);
  for (int r = 0; r < 4; ++r) {
    const float4 v4 = *((device const float4*)(sh_base + (v_base + r) * kDk + int(lane) * 4));
    S[r][0] = v4.x; S[r][1] = v4.y; S[r][2] = v4.z; S[r][3] = v4.w;
  }

  const float a_h = a.ssm_a[h];
  const float bias_h = a.dt_bias ? a.dt_bias[h] : 0.0f;

  for (int m = 0; m < a.M; ++m) {
    float log_g = a_h * ncm_softplus(a.decay_in[ulong(m) * ulong(a.n_heads) + ulong(h)] + bias_h);
    if (a.has_decay_min && log_g < a.decay_min) log_g = a.decay_min;
    const float g_decay = exp(log_g);
    for (int r = 0; r < 4; ++r) {
      S[r][0] *= g_decay; S[r][1] *= g_decay; S[r][2] *= g_decay; S[r][3] *= g_decay;
    }

    for (int u = 0; u < a.num_householder; ++u) {
      const float beta_u = ncm_sigmoid(
          a.beta_in[ulong(m) * ulong(a.num_householder * a.n_heads) + ulong(u * a.n_heads + h)]);
      device const half* kp = a.K_conv + ulong(m) * ulong(k_dim) + ulong((u * a.n_heads + h) * kDk + int(lane) * 4);
      device const half* vp = a.V_conv + ulong(m) * ulong(v_dim) + ulong((u * a.n_heads + h) * kDv + v_base);
      const float4 kv = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));
      for (int r = 0; r < 4; ++r) {
        const float sk = simd_sum(fma(S[r][0], kv.x, fma(S[r][1], kv.y, fma(S[r][2], kv.z, S[r][3] * kv.w))));
        const float dr = beta_u * (float(vp[r]) - sk);
        S[r][0] = fma(dr, kv.x, S[r][0]); S[r][1] = fma(dr, kv.y, S[r][1]);
        S[r][2] = fma(dr, kv.z, S[r][2]); S[r][3] = fma(dr, kv.w, S[r][3]);
      }
    }

    device const half* qp = a.Q_conv + ulong(m) * ulong(q_dim) + ulong(h * kDk + int(lane) * 4);
    const float4 qv = float4(float(qp[0]), float(qp[1]), float(qp[2]), float(qp[3]));
    float ov[4];
    for (int r = 0; r < 4; ++r) {
      ov[r] = simd_sum(fma(S[r][0], qv.x, fma(S[r][1], qv.y, fma(S[r][2], qv.z, S[r][3] * qv.w))));
    }
    if (lane == 0u) {
      *((device float4*)(a.raw_out + ulong(m) * ulong(a.n_heads * kDv) + ulong(h * kDv + v_base))) =
          float4(ov[0], ov[1], ov[2], ov[3]);
    }
  }

  for (int r = 0; r < 4; ++r) {
    *((device float4*)(sh_base + (v_base + r) * kDk + int(lane) * 4)) =
        float4(S[r][0], S[r][1], S[r][2], S[r][3]);
  }
}

struct NcmGdpNormGateQuantArgs {
  device const float* raw_out;
  device const float* gate_in;
  device const float* o_norm_w;
  device float*       out_f32;
  device char*        out_qs;
  device float*       out_qd;
  int                 M;
  int                 n_heads;
  float               rms_eps;
};

kernel void k_ncm_gdp_norm_gate_quant(
    constant NcmGdpNormGateQuantArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int h = int(tgid.x);
  const int m = int(tgid.y);
  if (h >= a.n_heads || m >= a.M) return;
  const int inner = a.n_heads * 64;
  const int ch = h * 64 + int(tid);
  const ulong idx = ulong(m) * ulong(inner) + ulong(ch);

  const float og = a.raw_out[idx] * ncm_silu(a.gate_in[idx]);
  const float ss = simd_sum(og * og);
  threadgroup float s_w[2];
  if (lane == 0u) s_w[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_rms = rsqrt((s_w[0] + s_w[1]) * (1.0f / 64.0f) + a.rms_eps);
  const float val = og * inv_rms * a.o_norm_w[ch];
  a.out_f32[idx] = val;

  const int blk = h * 2 + int(sg);
  const int nblk = a.n_heads * 2;
  ncm_quant_block32(val, lane,
      a.out_qs ? (a.out_qs + ulong(m) * ulong(inner) + ulong(blk << 5)) : nullptr,
      a.out_qd ? (a.out_qd + ulong(m) * ulong(nblk) + ulong(blk)) : nullptr);
}

// ---------------------------------------------------------------------------
// 11. LayerNorm (F32 -> F32 or paged FP16 indexer K cache) & Paged MQA-256 KV Write.
// ---------------------------------------------------------------------------

struct NcmLayerNormArgs {
  device const float* X;
  device const float* w;
  device const float* b;
  device float*       out_f32;
  device const ulong* chunk_ptrs;
  int                 dsa_idx;
  ulong               layer_stride;
  ulong               kv_half_bytes;
  int                 chunk_shift;
  int                 chunk_mask;
  int                 pos_start;
  int                 M;
  int                 K;
  float               eps;
};

kernel void k_ncm_layernorm_f32(
    constant NcmLayerNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  device const float* xm = a.X + ulong(m) * ulong(a.K);

  float s1 = 0.0f, s2 = 0.0f;
  for (int c = int(tid); c < a.K; c += 256) {
    const float v = xm[c];
    s1 += v;
    s2 = fma(v, v, s2);
  }
  s1 = simd_sum(s1);
  s2 = simd_sum(s2);
  threadgroup float sh1[8], sh2[8];
  if (lane == 0u) { sh1[sg] = s1; sh2[sg] = s2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t1 = 0.0f, t2 = 0.0f;
  for (int i = 0; i < 8; ++i) { t1 += sh1[i]; t2 += sh2[i]; }
  const float invK = 1.0f / float(a.K);
  const float mean = t1 * invK;
  const float var = max(0.0f, t2 * invK - mean * mean);
  const float inv = rsqrt(var + a.eps);

  device half* dst_k = a.chunk_ptrs
      ? ncm_paged_idx_k_ptr(a.chunk_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes,
                            a.chunk_shift, a.chunk_mask, a.pos_start + m)
      : nullptr;
  for (int c = int(tid); c < a.K; c += 256) {
    float y = (xm[c] - mean) * inv * a.w[c];
    if (a.b) y += a.b[c];
    if (a.out_f32) a.out_f32[ulong(m) * ulong(a.K) + ulong(c)] = y;
    if (dst_k) dst_k[c] = half(y);
  }
}

struct NcmMqaKvWriteArgs {
  device const float* K_in;
  device const float* V_in;
  device const ulong* chunk_ptrs;
  int                 dsa_idx;
  ulong               layer_stride;
  ulong               kv_half_bytes;
  int                 chunk_shift;
  int                 chunk_mask;
  int                 pos_start;
  int                 M;
};

kernel void k_ncm_mqa256_kv_write(
    constant NcmMqaKvWriteArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  const int d = int(tid);
  if (m >= a.M || d >= 256) return;
  const int t = a.pos_start + m;
  device half* kp = ncm_paged_k_ptr(a.chunk_ptrs, a.dsa_idx, a.layer_stride,
                                    a.chunk_shift, a.chunk_mask, t);
  device half* vp = ncm_paged_v_ptr(a.chunk_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes,
                                    a.chunk_shift, a.chunk_mask, t);
  kp[d] = half(a.K_in[ulong(m) * 256ul + ulong(d)]);
  vp[d] = half(a.V_in[ulong(m) * 256ul + ulong(d)]);
}

struct NcmMqaKvWriteSlotsArgs {
  device const float* K_in;
  device const float* V_in;
  device const ulong* slot_chunk_ptrs;  // [B] -> device const ulong*
  device const int*   pos_arr;
  int                 dsa_idx;
  ulong               layer_stride;
  ulong               kv_half_bytes;
  int                 chunk_shift;
  int                 chunk_mask;
  int                 B;
};

kernel void k_ncm_mqa256_kv_write_slots(
    constant NcmMqaKvWriteSlotsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int b = int(tgid.x);
  const int d = int(tid);
  if (b >= a.B || d >= 256) return;
  device const ulong* c_ptrs = (device const ulong*)a.slot_chunk_ptrs[b];
  const int t = a.pos_arr[b];
  device half* kp = ncm_paged_k_ptr(c_ptrs, a.dsa_idx, a.layer_stride, a.chunk_shift, a.chunk_mask, t);
  device half* vp = ncm_paged_v_ptr(c_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes,
                                    a.chunk_shift, a.chunk_mask, t);
  kp[d] = half(a.K_in[ulong(b) * 256ul + ulong(d)]);
  vp[d] = half(a.V_in[ulong(b) * 256ul + ulong(d)]);
}

struct NcmIdxKWriteSlotsArgs {
  device const float* X;
  device const float* w;
  device const float* b_vec;
  device const ulong* slot_chunk_ptrs;
  device const int*   pos_arr;
  int                 dsa_idx;
  ulong               layer_stride;
  ulong               kv_half_bytes;
  int                 chunk_shift;
  int                 chunk_mask;
  int                 B;
  int                 K;
  float               eps;
};

kernel void k_ncm_idx_k_write_slots(
    constant NcmIdxKWriteSlotsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int row = int(tgid.x);
  if (row >= a.B) return;
  device const float* xr = a.X + ulong(row) * ulong(a.K);
  threadgroup float sw[8];
  float sum = 0.0f;
  for (int i = int(tid); i < a.K; i += 256) sum += xr[i];
  sum = simd_sum(sum);
  if (lane == 0u) sw[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int ww = 0; ww < 8; ++ww) tot += sw[ww];
  const float mean = tot / float(a.K);
  float var = 0.0f;
  for (int i = int(tid); i < a.K; i += 256) {
    const float d = xr[i] - mean;
    var = fma(d, d, var);
  }
  var = simd_sum(var);
  if (lane == 0u) sw[sg] = var;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tot = 0.0f;
  for (int ww = 0; ww < 8; ++ww) tot += sw[ww];
  const float inv = rsqrt(tot / float(a.K) + a.eps);

  device const ulong* c_ptrs = (device const ulong*)a.slot_chunk_ptrs[row];
  device half* dst = ncm_paged_idx_k_ptr(c_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes,
                                         a.chunk_shift, a.chunk_mask, a.pos_arr[row]);
  for (int i = int(tid); i < a.K; i += 256) {
    const float bv = a.b_vec ? a.b_vec[i] : 0.0f;
    dst[i] = half((xr[i] - mean) * inv * a.w[i] + bv);
  }
}

// ---------------------------------------------------------------------------
// 12. Paged DSA 4-Head Lightning Indexer Scoring & Exact 3-Pass Radix Top-K!
// ---------------------------------------------------------------------------

struct NcmDsaScoresTileArgs {
  device const float* Q_idx;
  device const float* W_idx;
  device const ulong* chunk_ptrs;
  device float*       scores_out;
  int                 dsa_idx;
  ulong               layer_stride;
  ulong               kv_half_bytes;
  int                 chunk_shift;
  int                 chunk_mask;
  int                 M;
  int                 pos_start;
  int                 kv_stride;
  float               w_scale;
  int                 n_groups;
};

kernel void k_ncm_dsa_indexer_scores_tile(
    constant NcmDsaScoresTileArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m0 = int(tgid.y) * 8;
  const int bm = min(8, a.M - m0);
  if (bm <= 0) return;

  threadgroup float sq[8][4][128];  // 16 KiB
  threadgroup float sw[8][4];
  if (int(tid) < bm * 4) {
    const int lr = int(tid) >> 2;
    const int h = int(tid) & 3;
    sw[lr][h] = a.W_idx[(m0 + lr) * 4 + h] * a.w_scale;
  }
  const int total_q = bm * 512;
  for (int i = int(tid); i < total_q; i += 256) {
    const int lr = i >> 9;
    const int rem = i & 511;
    sq[lr][rem >> 7][rem & 127] = a.Q_idx[ulong(m0 + lr) * 512ul + ulong(rem)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int max_kv = min(a.kv_stride, a.pos_start + m0 + bm);
  const int stride_t = a.n_groups * 8;
  for (int t = int(tgid.x) * 8 + int(sg); t < max_kv; t += stride_t) {
    device const half* kp = ncm_paged_idx_k_ptr(a.chunk_ptrs, a.dsa_idx, a.layer_stride,
                                                a.kv_half_bytes, a.chunk_shift, a.chunk_mask, t) +
                            lane * 4u;
    const float k0 = float(kp[0]), k1 = float(kp[1]), k2 = float(kp[2]), k3 = float(kp[3]);
    for (int lr = 0; lr < bm; ++lr) {
      const int max_t = a.pos_start + m0 + lr + 1;
      if (t >= max_t) {
        if (lane == 0u) a.scores_out[ulong(m0 + lr) * ulong(a.kv_stride) + ulong(t)] = -1e30f;
        continue;
      }
      float total = 0.0f;
      for (int h = 0; h < 4; ++h) {
        float d = fma(sq[lr][h][lane * 4u + 0u], k0,
                  fma(sq[lr][h][lane * 4u + 1u], k1,
                  fma(sq[lr][h][lane * 4u + 2u], k2, sq[lr][h][lane * 4u + 3u] * k3)));
        d = simd_sum(d);
        total = fma(sw[lr][h], max(0.0f, d), total);
      }
      if (lane == 0u) a.scores_out[ulong(m0 + lr) * ulong(a.kv_stride) + ulong(t)] = total;
    }
  }
}

struct NcmDsaScoresSlotsArgs {
  device const float* Q_idx;
  device const float* W_idx;
  device const ulong* slot_chunk_ptrs;
  device const int*   pos_arr;
  device const int*   sparse_slots;
  device float*       scores_out;
  int                 dsa_idx;
  ulong               layer_stride;
  ulong               kv_half_bytes;
  int                 chunk_shift;
  int                 chunk_mask;
  int                 n_sparse;
  int                 kv_stride;
  float               w_scale;
  int                 n_groups;
};

kernel void k_ncm_dsa_indexer_scores_slots(
    constant NcmDsaScoresSlotsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int sr = int(tgid.y);
  if (sr >= a.n_sparse) return;
  const int b = a.sparse_slots[sr];
  const int seq_len = a.pos_arr[b] + 1;
  device const ulong* c_ptrs = (device const ulong*)a.slot_chunk_ptrs[b];

  threadgroup float sq[4][128];
  threadgroup float sw[4];
  if (int(tid) < 4) sw[tid] = a.W_idx[b * 4 + int(tid)] * a.w_scale;
  for (int i = int(tid); i < 512; i += 256) {
    sq[i >> 7][i & 127] = a.Q_idx[ulong(b) * 512ul + ulong(i)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int stride_t = a.n_groups * 8;
  device float* out_row = a.scores_out + ulong(sr) * ulong(a.kv_stride);
  for (int t = int(tgid.x) * 8 + int(sg); t < seq_len; t += stride_t) {
    device const half* kp = ncm_paged_idx_k_ptr(c_ptrs, a.dsa_idx, a.layer_stride,
                                                a.kv_half_bytes, a.chunk_shift, a.chunk_mask, t) +
                            lane * 4u;
    const float k0 = float(kp[0]), k1 = float(kp[1]), k2 = float(kp[2]), k3 = float(kp[3]);
    float total = 0.0f;
    for (int h = 0; h < 4; ++h) {
      float d = fma(sq[h][lane * 4u + 0u], k0,
                fma(sq[h][lane * 4u + 1u], k1,
                fma(sq[h][lane * 4u + 2u], k2, sq[h][lane * 4u + 3u] * k3)));
      d = simd_sum(d);
      total = fma(sw[h], max(0.0f, d), total);
    }
    if (lane == 0u) out_row[t] = total;
  }
}

struct NcmTopkClearArgs {
  device uint* hist;
  device uint* state;
  int          n_rows;
  int          topk;
};

kernel void k_ncm_dsa_topk_clear(
    constant NcmTopkClearArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int r = int(tgid.x);
  if (r >= a.n_rows) return;
  device uint* hr = a.hist + ulong(r) * 2048ul;
  for (int i = int(tid); i < 2048; i += 256) hr[i] = 0u;
  if (tid == 0u) {
    device uint* st = a.state + ulong(r) * 8ul;
    st[0] = 0u; st[1] = 0u; st[2] = uint(a.topk); st[3] = 0u;
    st[4] = 0u; st[5] = 0u; st[6] = 0u; st[7] = 0u;
  }
}

struct NcmTopkHistArgs {
  device const float*       scores;
  device const int*         seq_lens;
  device atomic_uint*       hist;
  device const uint*        state;
  int                       kv_stride;
  int                       topk;
  int                       pass_idx;
  int                       n_splits;
};

kernel void k_ncm_dsa_topk_hist(
    constant NcmTopkHistArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int r = int(tgid.y);
  const int seq_len = a.seq_lens[r];
  if (seq_len <= a.topk) return;
  const int n_bins = (a.pass_idx == 2) ? 1024 : 2048;
  const uint shift = (a.pass_idx == 0) ? 21u : ((a.pass_idx == 1) ? 10u : 0u);
  const uint mask = uint(n_bins - 1);
  const uint prev_shift = (a.pass_idx == 1) ? 21u : 10u;
  const uint prefix = a.state[ulong(r) * 8ul];

  threadgroup atomic_uint s_hist[2048];
  for (int i = int(tid); i < n_bins; i += 256) {
    atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float* row = a.scores + ulong(r) * ulong(a.kv_stride);
  const int stride = a.n_splits * 256;
  for (int t = int(tgid.x) * 256 + int(tid); t < seq_len; t += stride) {
    const uint u = ncm_f32_to_ordered(row[t]);
    if (a.pass_idx == 0 || (u >> prev_shift) == prefix) {
      atomic_fetch_add_explicit(&s_hist[(u >> shift) & mask], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device atomic_uint* hr = a.hist + ulong(r) * 2048ul;
  for (int i = int(tid); i < n_bins; i += 256) {
    const uint c = atomic_load_explicit(&s_hist[i], memory_order_relaxed);
    if (c > 0u) atomic_fetch_add_explicit(&hr[i], c, memory_order_relaxed);
  }
}

struct NcmTopkPickArgs {
  device uint*       hist;
  device const int*  seq_lens;
  device uint*       state;
  int                topk;
  int                pass_idx;
};

kernel void k_ncm_dsa_topk_pick(
    constant NcmTopkPickArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.x);
  if (a.seq_lens[r] <= a.topk) return;
  const int n_bins = (a.pass_idx == 2) ? 1024 : 2048;
  const int bits = (a.pass_idx == 2) ? 10 : 11;
  const int n_active = n_bins >> 3;

  threadgroup uint s_h[2048];
  threadgroup uint s_w[8];
  threadgroup uint s_found;
  threadgroup uint s_bstar;
  threadgroup uint s_gt_add;
  threadgroup uint s_total;

  device uint* hr = a.hist + ulong(r) * 2048ul;
  for (int i = int(tid); i < n_bins; i += 256) {
    s_h[i] = hr[i];
    hr[i] = 0u;
  }
  if (tid == 0u) { s_found = 0u; s_bstar = 0u; s_gt_add = 0u; s_total = 0u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint ts = 0u;
  if (int(tid) < n_active) {
    const int base_desc = (n_bins - 1) - int(tid) * 8;
    for (int j = 0; j < 8; ++j) ts += s_h[base_desc - j];
  }
  const uint excl = simd_prefix_exclusive_sum(ts);
  const uint sg_tot = simd_sum(ts);
  if (lane == 0u) s_w[sg] = sg_tot;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint wave_excl = 0u;
  for (int w = 0; w < int(sg); ++w) wave_excl += s_w[w];
  if (tid == 0u) {
    uint tot = 0u;
    for (int w = 0; w < 8; ++w) tot += s_w[w];
    s_total = tot;
  }
  const uint rem = a.state[ulong(r) * 8ul + 2ul];
  if (int(tid) < n_active) {
    uint cur = wave_excl + excl;
    if (cur < rem && cur + ts >= rem) {
      const int base_desc = (n_bins - 1) - int(tid) * 8;
      for (int j = 0; j < 8; ++j) {
        const uint bin = uint(base_desc - j);
        const uint c = s_h[bin];
        if (cur < rem && cur + c >= rem) {
          s_found = 1u;
          s_bstar = bin;
          s_gt_add = cur;
          break;
        }
        cur += c;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    device uint* st = a.state + ulong(r) * 8ul;
    if (s_found != 0u) {
      const uint new_prefix = (a.pass_idx == 0) ? s_bstar : ((st[0] << bits) | s_bstar);
      st[0] = new_prefix;
      st[1] += s_gt_add;
      st[2] -= s_gt_add;
      if (a.pass_idx == 2) st[5] = new_prefix;
    } else {
      st[1] += s_total;
      st[2] = 0u;
      if (a.pass_idx == 2) st[5] = 0u;
    }
  }
}

struct NcmTopkEmitArgs {
  device const float* scores;
  device const int*   seq_lens;
  device const uint*  state;
  device int*         topk_out;
  int                 kv_stride;
  int                 topk;
};

kernel void k_ncm_dsa_topk_emit(
    constant NcmTopkEmitArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.y);
  const int seq_len = a.seq_lens[r];
  if (seq_len <= a.topk) return;
  device const uint* st = a.state + ulong(r) * 8ul;
  const uint thresh = st[5];
  const uint cnt_gt = st[1];
  device const float* row = a.scores + ulong(r) * ulong(a.kv_stride);
  device int* out_row = a.topk_out + ulong(r) * ulong(a.topk);

  threadgroup uint s_gt[8];
  threadgroup uint s_eq[8];
  uint out_gt = 0u, out_eq = 0u;

  for (int base = 0; base < seq_len; base += 256) {
    const int t = base + int(tid);
    const bool valid = (t < seq_len);
    const uint u = valid ? ncm_f32_to_ordered(row[t]) : 0u;
    const uint is_gt = (valid && (u > thresh)) ? 1u : 0u;
    const uint is_eq = (valid && (u == thresh)) ? 1u : 0u;
    const uint ex_gt = simd_prefix_exclusive_sum(is_gt);
    const uint tot_gt_sg = simd_sum(is_gt);
    const uint ex_eq = simd_prefix_exclusive_sum(is_eq);
    const uint tot_eq_sg = simd_sum(is_eq);
    if (lane == 0u) {
      s_gt[sg] = tot_gt_sg;
      s_eq[sg] = tot_eq_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gt_excl = 0u, gt_tot = 0u, eq_excl = 0u, eq_tot = 0u;
    for (int w = 0; w < 8; ++w) {
      if (w < int(sg)) { gt_excl += s_gt[w]; eq_excl += s_eq[w]; }
      gt_tot += s_gt[w];
      eq_tot += s_eq[w];
    }
    if (is_gt != 0u) {
      const uint p = out_gt + gt_excl + ex_gt;
      if (p < uint(a.topk)) out_row[p] = t;
    } else if (is_eq != 0u) {
      const uint ep = out_eq + eq_excl + ex_eq;
      if (cnt_gt + ep < uint(a.topk)) out_row[cnt_gt + ep] = t;
    }
    out_gt += gt_tot;
    out_eq += eq_tot;
    if (out_gt >= cnt_gt && (cnt_gt + out_eq) >= uint(a.topk)) break;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---------------------------------------------------------------------------
// 13. Paged 16-Head NoPE Sparse/Full MQA-256 FlashAttention (simdgroup_half8x8 -> float8x8).
//     16x KV reuse across all query heads! Total TG SRAM = 29,696 B (<= 32 KiB!).
//     Supports arbitrary mixed context lengths, MTP sliding window (win_start), and sparse top-K.
// ---------------------------------------------------------------------------

struct NcmMqaAttnArgs {
  device const float* Q_in;
  device const ulong* chunk_ptrs;
  device const int*   topk_idx;      // optional [M, topk]
  device float*       out;
  int                 dsa_idx;
  ulong               layer_stride;
  ulong               kv_half_bytes;
  int                 chunk_shift;
  int                 chunk_mask;
  int                 M;
  int                 n_heads;
  int                 pos_start;
  int                 win_start;     // 0 for trunk; sliding-window base for MTP
  int                 topk;
};

inline void ncm_mqa256_attn_body(
    device const float* Q_row,
    device const ulong* chunk_ptrs,
    int dsa_idx, ulong layer_stride, ulong kv_half_bytes,
    int chunk_shift, int chunk_mask,
    device const int* idx_row,
    int seq_len, int win_start, int n_attend, int n_heads, bool use_sparse,
    device float* out_row,
    uint tid, uint sg,
    threadgroup half* sKV_raw,    // [16][264] = 8448 B
    threadgroup float* sO_raw,    // [16][256] = 16384 B
    threadgroup float* sS_raw,    // [4][16][16] = 4096 B
    threadgroup half* sP_raw,     // [16][16] = 512 B
    threadgroup float* sMax,      // [16]
    threadgroup float* sSum,      // [16]
    threadgroup float* sAlpha,    // [16]
    threadgroup int* sT) {        // [16]
  const int sg_d = int(sg) * 64;

  // Stage Q[16, 256] * 0.0625f into sKV temporarily, then load 2x8 simdgroup_half8x8 tiles!
  for (int i = int(tid); i < 16 * 256; i += 128) {
    const int h = i >> 8;
    const int d = i & 255;
    sKV_raw[h * 264 + d] = (h < n_heads) ? half(Q_row[ulong(h) * 256ul + ulong(d)] * 0.0625f) : half(0.0f);
  }
  if (tid < 16u) { sMax[tid] = -1e30f; sSum[tid] = 0.0f; }
  for (int i = int(tid); i < 16 * 256; i += 128) sO_raw[i] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_half8x8 qf[2][8];
  for (int hi = 0; hi < 2; ++hi) {
    for (int db = 0; db < 8; ++db) {
      simdgroup_load(qf[hi][db], sKV_raw + (hi * 8) * 264 + sg_d + db * 8, 264, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int kv_r = int(tid >> 3u);       // 0..15
  const int kv_d = int((tid & 7u) << 5); // 0,32..224

  for (int t0 = 0; t0 < n_attend; t0 += 16) {
    const int kv_cnt = min(16, n_attend - t0);
    if (tid < 16u) {
      int t = -1;
      if (int(tid) < kv_cnt) {
        t = use_sparse ? idx_row[t0 + int(tid)] : (win_start + t0 + int(tid));
        if (t < win_start || t >= seq_len) t = -1;
      }
      sT[tid] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Load K[16, 256] FP16 from paged chunks into sKV
    const int tk = sT[kv_r];
    if (tk >= 0) {
      device const half* src_k = ncm_paged_k_ptr(chunk_ptrs, dsa_idx, layer_stride,
                                                 chunk_shift, chunk_mask, tk) + kv_d;
      threadgroup half* dst_k = sKV_raw + kv_r * 264 + kv_d;
      for (int j = 0; j < 32; ++j) dst_k[j] = src_k[j];
    } else {
      threadgroup half* dst_k = sKV_raw + kv_r * 264 + kv_d;
      for (int j = 0; j < 32; ++j) dst_k[j] = half(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Partial Q @ K^T across simdgroup's 64 D-cols
    simdgroup_float8x8 s_acc[2][2];
    for (int hi = 0; hi < 2; ++hi) {
      for (int tj = 0; tj < 2; ++tj) {
        s_acc[hi][tj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
    }
    for (int db = 0; db < 8; ++db) {
      simdgroup_half8x8 kf0, kf1;
      simdgroup_load(kf0, sKV_raw + 0 * 264 + sg_d + db * 8, 264, ulong2(0, 0), true);
      simdgroup_load(kf1, sKV_raw + 8 * 264 + sg_d + db * 8, 264, ulong2(0, 0), true);
      for (int hi = 0; hi < 2; ++hi) {
        simdgroup_multiply_accumulate(s_acc[hi][0], qf[hi][db], kf0, s_acc[hi][0]);
        simdgroup_multiply_accumulate(s_acc[hi][1], qf[hi][db], kf1, s_acc[hi][1]);
      }
    }
    for (int hi = 0; hi < 2; ++hi) {
      for (int tj = 0; tj < 2; ++tj) {
        simdgroup_store(s_acc[hi][tj], sS_raw + int(sg) * 256 + (hi * 8) * 16 + tj * 8,
                        16, ulong2(0, 0), false);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Reduce across 4 simdgroups + online softmax per head
    if (tid < 16u) {
      const int h = int(tid);
      float sc[16];
      float tmax = -1e30f;
      for (int j = 0; j < 16; ++j) {
        if (sT[j] >= 0) {
          const float v = sS_raw[0 * 256 + h * 16 + j] + sS_raw[1 * 256 + h * 16 + j] +
                          sS_raw[2 * 256 + h * 16 + j] + sS_raw[3 * 256 + h * 16 + j];
          sc[j] = v;
          tmax = max(tmax, v);
        } else {
          sc[j] = -1e30f;
        }
      }
      const float old_m = sMax[h];
      const float new_m = max(old_m, tmax);
      const float al = exp(old_m - new_m);
      float psum = 0.0f;
      for (int j = 0; j < 16; ++j) {
        const float p = (sT[j] >= 0) ? exp(sc[j] - new_m) : 0.0f;
        sP_raw[h * 16 + j] = half(p);
        psum += p;
      }
      sMax[h] = new_m;
      sSum[h] = fma(sSum[h], al, psum);
      sAlpha[h] = al;
    }

    // 4. Load V[16, 256] FP16 into sKV (wait for step 2 reads? Yes, barrier above finished K reads!)
    if (tk >= 0) {
      device const half* src_v = ncm_paged_v_ptr(chunk_ptrs, dsa_idx, layer_stride, kv_half_bytes,
                                                 chunk_shift, chunk_mask, tk) + kv_d;
      threadgroup half* dst_v = sKV_raw + kv_r * 264 + kv_d;
      for (int j = 0; j < 32; ++j) dst_v[j] = src_v[j];
    } else {
      threadgroup half* dst_v = sKV_raw + kv_r * 264 + kv_d;
      for (int j = 0; j < 32; ++j) dst_v[j] = half(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. P @ V via simdgroup_half8x8 -> float8x8, staging 16x16 slices in sS_raw to rescale sO!
    simdgroup_half8x8 pf[2][2];
    for (int hi = 0; hi < 2; ++hi) {
      for (int tj = 0; tj < 2; ++tj) {
        simdgroup_load(pf[hi][tj], sP_raw + (hi * 8) * 16 + tj * 8, 16, ulong2(0, 0), false);
      }
    }
    for (int db16 = 0; db16 < 4; ++db16) {
      const int d_base = sg_d + db16 * 16;
      simdgroup_float8x8 pv[2][2];
      for (int hi = 0; hi < 2; ++hi) {
        for (int dj = 0; dj < 2; ++dj) {
          pv[hi][dj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
      }
      for (int tj = 0; tj < 2; ++tj) {
        simdgroup_half8x8 vf0, vf1;
        simdgroup_load(vf0, sKV_raw + (tj * 8) * 264 + d_base + 0, 264, ulong2(0, 0), false);
        simdgroup_load(vf1, sKV_raw + (tj * 8) * 264 + d_base + 8, 264, ulong2(0, 0), false);
        for (int hi = 0; hi < 2; ++hi) {
          simdgroup_multiply_accumulate(pv[hi][0], pf[hi][tj], vf0, pv[hi][0]);
          simdgroup_multiply_accumulate(pv[hi][1], pf[hi][tj], vf1, pv[hi][1]);
        }
      }
      for (int hi = 0; hi < 2; ++hi) {
        for (int dj = 0; dj < 2; ++dj) {
          simdgroup_store(pv[hi][dj], sS_raw + int(sg) * 256 + (hi * 8) * 16 + dj * 8,
                          16, ulong2(0, 0), false);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // Rescale & accumulate this 16x16 slice into sO (only 16*16=256 floats/sg -> 8 elems/lane!)
      for (int idx = int(tid & 31u); idx < 256; idx += 32) {
        const int h = idx >> 4;
        const int c = idx & 15;
        const ulong oi = ulong(h) * 256ul + ulong(d_base + c);
        sO_raw[oi] = fma(sO_raw[oi], sAlpha[h], sS_raw[int(sg) * 256 + idx]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  for (int i = int(tid); i < n_heads * 256; i += 128) {
    const int h = i >> 8;
    const int d = i & 255;
    const float sm = sSum[h];
    const float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
    out_row[ulong(h) * 256ul + ulong(d)] = sO_raw[i] * inv;
  }
}

kernel void k_ncm_mqa256_attn(
    constant NcmMqaAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  const int seq_len = a.pos_start + m + 1;
  const int avail = max(0, seq_len - a.win_start);
  const bool use_sparse = (a.topk_idx != nullptr && avail > a.topk);
  const int n_attend = use_sparse ? a.topk : avail;
  device const int* idx_row = use_sparse ? (a.topk_idx + ulong(m) * ulong(a.topk)) : nullptr;

  threadgroup half  sKV_raw[16 * 264];
  threadgroup float sO_raw[16 * 256];
  threadgroup float sS_raw[4 * 256];
  threadgroup half  sP_raw[16 * 16];
  threadgroup float sMax[16];
  threadgroup float sSum[16];
  threadgroup float sAlpha[16];
  threadgroup int   sT[16];

  ncm_mqa256_attn_body(
      a.Q_in + ulong(m) * ulong(a.n_heads) * 256ul,
      a.chunk_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes,
      a.chunk_shift, a.chunk_mask,
      idx_row, seq_len, a.win_start, n_attend, a.n_heads, use_sparse,
      a.out + ulong(m) * ulong(a.n_heads) * 256ul,
      tid, sg, sKV_raw, sO_raw, sS_raw, sP_raw, sMax, sSum, sAlpha, sT);
}

struct NcmMqaSlotsAttnArgs {
  device const float* Q_in;
  device const ulong* slot_chunk_ptrs;
  device const int*   pos_arr;
  device const int*   topk_idx;
  device const int*   topk_row_arr;
  device float*       out;
  int                 dsa_idx;
  ulong               layer_stride;
  ulong               kv_half_bytes;
  int                 chunk_shift;
  int                 chunk_mask;
  int                 B;
  int                 n_heads;
  int                 topk;
};

kernel void k_ncm_mqa256_slots_attn(
    constant NcmMqaSlotsAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.B) return;
  device const ulong* c_ptrs = (device const ulong*)a.slot_chunk_ptrs[m];
  const int seq_len = a.pos_arr[m] + 1;
  const int trow = (a.topk_idx && a.topk_row_arr) ? a.topk_row_arr[m] : -1;
  const bool use_sparse = (trow >= 0 && seq_len > a.topk);
  const int n_attend = use_sparse ? a.topk : seq_len;
  device const int* idx_row = use_sparse ? (a.topk_idx + ulong(trow) * ulong(a.topk)) : nullptr;

  threadgroup half  sKV_raw[16 * 264];
  threadgroup float sO_raw[16 * 256];
  threadgroup float sS_raw[4 * 256];
  threadgroup half  sP_raw[16 * 16];
  threadgroup float sMax[16];
  threadgroup float sSum[16];
  threadgroup float sAlpha[16];
  threadgroup int   sT[16];

  ncm_mqa256_attn_body(
      a.Q_in + ulong(m) * ulong(a.n_heads) * 256ul,
      c_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes,
      a.chunk_shift, a.chunk_mask,
      idx_row, seq_len, 0, n_attend, a.n_heads, use_sparse,
      a.out + ulong(m) * ulong(a.n_heads) * 256ul,
      tid, sg, sKV_raw, sO_raw, sS_raw, sP_raw, sMax, sSum, sAlpha, sT);
}

// ---------------------------------------------------------------------------
// 14. 512-Expert Score-Bias Top-10 Normalized-Sigmoid Router.
// ---------------------------------------------------------------------------

struct NcmRouterTopkArgs {
  device const float* logits;
  device const float* bias;
  device int*         topk_ids;
  device float*       topk_weights;
  int                 M;
  int                 E;
  int                 top_k;
  float               routed_scale;
  int                 bias_in_score_space;
};

kernel void k_ncm_router_sigmoid_bias_topk(
    constant NcmRouterTopkArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;

  threadgroup float s_key[512];
  threadgroup float s_score[512];
  threadgroup float s_wmax[8];
  threadgroup int   s_widx[8];
  threadgroup int   s_ids[16];
  threadgroup float s_ws[16];

  device const float* lm = a.logits + ulong(m) * ulong(a.E);
  for (int e = int(tid); e < a.E; e += 256) {
    const float lg = lm[e];
    const float sc = ncm_sigmoid(lg);
    const float b = a.bias ? a.bias[e] : 0.0f;
    s_score[e] = sc;
    s_key[e] = a.bias_in_score_space ? (sc + b) : (lg + b);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0; k < a.top_k; ++k) {
    float best_v = -1e30f;
    int best_e = -1;
    for (int e = int(tid); e < a.E; e += 256) {
      const float v = s_key[e];
      if (v > best_v || (v == best_v && (best_e < 0 || e < best_e))) {
        best_v = v;
        best_e = e;
      }
    }
    for (ushort off = 16u; off > 0u; off >>= 1u) {
      const float ov = simd_shuffle_xor(best_v, off);
      const int oe = simd_shuffle_xor(best_e, off);
      if (ov > best_v || (ov == best_v && oe >= 0 && (best_e < 0 || oe < best_e))) {
        best_v = ov;
        best_e = oe;
      }
    }
    if (lane == 0u) { s_wmax[sg] = best_v; s_widx[sg] = best_e; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float bv = -1e30f;
      int be = 0;
      for (int w = 0; w < 8; ++w) {
        if (s_wmax[w] > bv || (s_wmax[w] == bv && s_widx[w] < be)) {
          bv = s_wmax[w];
          be = s_widx[w];
        }
      }
      s_ids[k] = be;
      s_ws[k] = s_score[be];
      s_key[be] = -1e30f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (int(tid) < a.top_k) {
    float sum = 0.0f;
    for (int k = 0; k < a.top_k; ++k) sum += s_ws[k];
    const float inv = (sum > 0.0f) ? (a.routed_scale / sum) : 0.0f;
    a.topk_ids[ulong(m) * ulong(a.top_k) + ulong(tid)] = s_ids[tid];
    a.topk_weights[ulong(m) * ulong(a.top_k) + ulong(tid)] = s_ws[tid] * inv;
  }
}

// ---------------------------------------------------------------------------
// 15. Zero-LUT SOA MXFP4 Latent Shortcut MoE (Decode + Expert-Grouped Prefill!).
//     Uses standard linear activation layout (no AMD-only pair swizzle needed).
// ---------------------------------------------------------------------------

struct NcmMoeW1Args {
  device const uchar* W_qs;
  device const uchar* W_sc;
  ulong               qs_exp_stride;
  ulong               sc_exp_stride;
  int                 sc_row_stride;
  device const float* X_lat;
  device const int*   topk_ids;
  device half*        act_out;       // [M, top_k, N]
  int                 M;
  int                 top_k;
  int                 N;
  int                 K;
  float               clamp_scale;
};

// Grid: (ceil(N / 32), top_k, M), Block: 128 (4 simdgroups).
kernel void k_ncm_mxfp4_moe_w1_crelu2(
    constant NcmMoeW1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 32;
  const int slot_k = int(tgid.y);
  const int m = int(tgid.z);
  if (m >= a.M || slot_k >= a.top_k) return;

  threadgroup float sX[1024];  // supports K <= 1024 (latent=768 -> 3 KiB)
  device const float* xm = a.X_lat + ulong(m) * ulong(a.K);
  for (int i = int(tid); i < a.K; i += 128) sX[i] = xm[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int eid = a.topk_ids[ulong(m) * ulong(a.top_k) + ulong(slot_k)];
  const int nblk = a.K >> 5;
  device const uchar* eqs = a.W_qs + ulong(eid) * a.qs_exp_stride;
  device const uchar* esc = a.W_sc + ulong(eid) * a.sc_exp_stride;
  device half* dst = a.act_out + (ulong(m) * ulong(a.top_k) + ulong(slot_k)) * ulong(a.N);

  const int sub = int(lane & 3u);
  const int blk_l = int(lane >> 2u);
  const float inv_c = 1.0f / a.clamp_scale;

  for (int pass = 0; pass < 4; ++pass) {
    const int n0 = wg_n + (pass * 4 + int(sg)) * 2;
    if (n0 >= a.N) break;
    const bool has1 = (n0 + 1 < a.N);
    device const uint* q0 = (device const uint*)(eqs + ulong(n0) * ulong(nblk) * 16ul);
    device const uint* q1 = has1 ? (q0 + ulong(nblk) * 4ul) : q0;
    device const uchar* s0 = esc + ulong(n0) * ulong(a.sc_row_stride);
    device const uchar* s1 = has1 ? (s0 + a.sc_row_stride) : s0;

    float a0 = 0.0f, a1 = 0.0f;
    for (int b = blk_l; b < nblk; b += 8) {
      const int xbase = (b << 5) + (sub << 2);
      const uint w0 = q0[(b << 2) + sub];
      const uint w1 = q1[(b << 2) + sub];
      float d0 = 0.0f, d1 = 0.0f;
      for (int i = 0; i < 4; ++i) {
        const float xlo = sX[xbase + i];
        const float xhi = sX[xbase + 16 + i];
        const uint b0 = (w0 >> uint(i * 8)) & 0xffu;
        d0 = fma(ncm_mxfp4_nib_to_f32_2x(b0 & 0xfu), xlo,
                 fma(ncm_mxfp4_nib_to_f32_2x(b0 >> 4u), xhi, d0));
        if (has1) {
          const uint b1 = (w1 >> uint(i * 8)) & 0xffu;
          d1 = fma(ncm_mxfp4_nib_to_f32_2x(b1 & 0xfu), xlo,
                   fma(ncm_mxfp4_nib_to_f32_2x(b1 >> 4u), xhi, d1));
        }
      }
      a0 = fma(ncm_mxfp4_half_scale(s0[b]), d0, a0);
      if (has1) a1 = fma(ncm_mxfp4_half_scale(s1[b]), d1, a1);
    }
    a0 = simd_sum(a0);
    if (has1) a1 = simd_sum(a1);
    if (lane == 0u) {
      dst[n0] = half(ncm_clamped_relu2(a0, a.clamp_scale, inv_c));
      if (has1) dst[n0 + 1] = half(ncm_clamped_relu2(a1, a.clamp_scale, inv_c));
    }
  }
}

struct NcmMoeW2Args {
  device const uchar* W_qs;
  device const uchar* W_sc;
  ulong               qs_exp_stride;
  ulong               sc_exp_stride;
  int                 sc_row_stride;
  device const half*  act_in;
  device const int*   topk_ids;
  device const float* topk_weights;
  device float*       lat_partial;   // [M, top_k, N]
  int                 M;
  int                 top_k;
  int                 N;
  int                 K;
};

// Grid: (ceil(N / 8), top_k, M), Block: 128 (4 simdgroups x 2 rows = 8 rows/TG).
kernel void k_ncm_mxfp4_moe_w2_accum(
    constant NcmMoeW2Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n0 = (int(tgid.x) * 4 + int(sg)) * 2;
  const int slot_k = int(tgid.y);
  const int m = int(tgid.z);
  if (m >= a.M || slot_k >= a.top_k || n0 >= a.N) return;
  const bool has1 = (n0 + 1 < a.N);

  const int eid = a.topk_ids[ulong(m) * ulong(a.top_k) + ulong(slot_k)];
  const float wk = a.topk_weights[ulong(m) * ulong(a.top_k) + ulong(slot_k)];
  const int nblk = a.K >> 5;
  device const uchar* eqs = a.W_qs + ulong(eid) * a.qs_exp_stride;
  device const uchar* esc = a.W_sc + ulong(eid) * a.sc_exp_stride;
  device const uint2* q0 = (device const uint2*)(eqs + ulong(n0) * ulong(nblk) * 16ul);
  device const uint2* q1 = has1 ? (q0 + ulong(nblk) * 2ul) : q0;
  device const uchar* s0 = esc + ulong(n0) * ulong(a.sc_row_stride);
  device const uchar* s1 = has1 ? (s0 + a.sc_row_stride) : s0;
  device const half* xk = a.act_in + (ulong(m) * ulong(a.top_k) + ulong(slot_k)) * ulong(a.K);

  const int half_i = int(lane & 1u);
  const int blk_l = int(lane >> 1u);
  float a0 = 0.0f, a1 = 0.0f;

  for (int b = blk_l; b < nblk; b += 16) {
    const int qidx = (b << 1) + half_i;
    const uint2 w0 = q0[qidx];
    const uint2 w1 = q1[qidx];
    const uint ws0[2] = {w0.x, w0.y};
    const uint ws1[2] = {w1.x, w1.y};
    const int xb = (b << 5) + (half_i << 3);
    float d0 = 0.0f, d1 = 0.0f;
    for (int u = 0; u < 2; ++u) {
      for (int i = 0; i < 4; ++i) {
        const int col = xb + u * 4 + i;
        const float xlo = float(xk[col]);
        const float xhi = float(xk[col + 16]);
        const uint b0 = (ws0[u] >> uint(i * 8)) & 0xffu;
        d0 = fma(ncm_mxfp4_nib_to_f32_2x(b0 & 0xfu), xlo,
                 fma(ncm_mxfp4_nib_to_f32_2x(b0 >> 4u), xhi, d0));
        if (has1) {
          const uint b1 = (ws1[u] >> uint(i * 8)) & 0xffu;
          d1 = fma(ncm_mxfp4_nib_to_f32_2x(b1 & 0xfu), xlo,
                   fma(ncm_mxfp4_nib_to_f32_2x(b1 >> 4u), xhi, d1));
        }
      }
    }
    a0 = fma(ncm_mxfp4_half_scale(s0[b]), d0, a0);
    if (has1) a1 = fma(ncm_mxfp4_half_scale(s1[b]), d1, a1);
  }
  a0 = simd_sum(a0) * wk;
  if (has1) a1 = simd_sum(a1) * wk;
  if (lane == 0u) {
    device float* dst = a.lat_partial + (ulong(m) * ulong(a.top_k) + ulong(slot_k)) * ulong(a.N);
    dst[n0] = a0;
    if (has1) dst[n0 + 1] = a1;
  }
}

struct NcmMoeGroupSortArgs {
  device const int*   topk_ids;
  device const float* topk_w;
  device int*         g_off;
  device int*         g_m;
  device int*         g_slot;
  device float*       g_w;
  int                 M;
  int                 E;
  int                 top_k;
};

kernel void k_ncm_moe_group_sort(
    constant NcmMoeGroupSortArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int total = a.M * a.top_k;
  threadgroup atomic_int s_cnt[512];
  threadgroup atomic_int s_pos[512];

  for (int e = int(tid); e < a.E; e += 256) {
    atomic_store_explicit(&s_cnt[e], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(tid); idx < total; idx += 256) {
    const int eid = a.topk_ids[idx];
    if (eid >= 0 && eid < a.E) atomic_fetch_add_explicit(&s_cnt[eid], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    int acc = 0;
    for (int e = 0; e < a.E; ++e) {
      a.g_off[e] = acc;
      atomic_store_explicit(&s_pos[e], acc, memory_order_relaxed);
      acc += atomic_load_explicit(&s_cnt[e], memory_order_relaxed);
    }
    a.g_off[a.E] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(tid); idx < total; idx += 256) {
    const int eid = a.topk_ids[idx];
    if (eid >= 0 && eid < a.E) {
      const int pos = atomic_fetch_add_explicit(&s_pos[eid], 1, memory_order_relaxed);
      a.g_m[pos] = idx / a.top_k;
      a.g_slot[pos] = idx % a.top_k;
      a.g_w[pos] = a.topk_w[idx];
    }
  }
}

struct NcmMoeW1GroupedArgs {
  device const uchar* W_qs;
  device const uchar* W_sc;
  ulong               qs_exp_stride;
  ulong               sc_exp_stride;
  int                 sc_row_stride;
  device const float* X_lat;
  device const int*   g_off;
  device const int*   g_m;
  device const int*   g_slot;
  device half*        act_out;
  int                 top_k;
  int                 N;
  int                 K;
  float               clamp_scale;
};

// Tile: 32 tokens x 64 rows, BK=32 (1 MXFP4 block), simdgroup_float8x8 -> 20.6 KiB TG SRAM!
// Grid: (ceil(N / 64), E, 1), Block: 256 (8 simdgroups, 2x4 grid of 16x16 tiles).
kernel void k_ncm_mxfp4_moe_w1_grouped(
    constant NcmMoeW1GroupedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int eid = int(tgid.y);
  const int t0 = a.g_off[eid];
  const int t1 = a.g_off[eid + 1];
  if (t0 >= t1) return;

  const int wg_n = int(tgid.x) * 64;
  const int nblk = a.K >> 5;
  const float inv_c = 1.0f / a.clamp_scale;
  device const uchar* eqs = a.W_qs + ulong(eid) * a.qs_exp_stride;
  device const uchar* esc = a.W_sc + ulong(eid) * a.sc_exp_stride;

  threadgroup float sX[32][32];  // 4 KiB
  threadgroup float sW[64][32];  // 8 KiB
  threadgroup float sC[32][64];  // 8 KiB
  threadgroup int   s_m[32];
  threadgroup int   s_sl[32];

  const int wm = int(sg >> 2u) * 16;   // 0 or 16
  const int wn = int(sg & 3u) * 16;    // 0, 16, 32, 48

  for (int t = t0; t < t1; t += 32) {
    const int cnt = min(32, t1 - t);
    if (tid < 32u) {
      s_m[tid] = (int(tid) < cnt) ? a.g_m[t + int(tid)] : -1;
      s_sl[tid] = (int(tid) < cnt) ? a.g_slot[t + int(tid)] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[2][2];
    for (int im = 0; im < 2; ++im) {
      for (int in = 0; in < 2; ++in) {
        acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
    }

    for (int b = 0; b < nblk; ++b) {
      // Load sX[32][32] (256 threads x 4 floats)
      for (int idx = int(tid); idx < 32 * 32; idx += 256) {
        const int r = idx >> 5;
        const int c = idx & 31;
        const int mi = s_m[r];
        sX[r][c] = (mi >= 0) ? a.X_lat[ulong(mi) * ulong(a.K) + ulong((b << 5) + c)] : 0.0f;
      }
      // Unpack sW[64][32] (256 threads x 4 pairs = 8 weights/thread)
      for (int idx = int(tid); idx < 64 * 16; idx += 256) {
        const int r = idx >> 4;
        const int j = idx & 15;
        const int gn = wg_n + r;
        if (gn < a.N) {
          const float hs = ncm_mxfp4_half_scale(esc[ulong(gn) * ulong(a.sc_row_stride) + ulong(b)]);
          const uint byte = eqs[ulong(gn) * ulong(nblk) * 16ul + ulong(b) * 16ul + ulong(j)];
          sW[r][j] = ncm_mxfp4_nib_to_f32_2x(byte & 0xfu) * hs;
          sW[r][j + 16] = ncm_mxfp4_nib_to_f32_2x(byte >> 4u) * hs;
        } else {
          sW[r][j] = 0.0f;
          sW[r][j + 16] = 0.0f;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int ks = 0; ks < 32; ks += 8) {
        simdgroup_float8x8 fa0, fa1, fb0, fb1;
        simdgroup_load(fa0, &sX[wm + 0][ks], 32, ulong2(0, 0), false);
        simdgroup_load(fa1, &sX[wm + 8][ks], 32, ulong2(0, 0), false);
        simdgroup_load(fb0, &sW[wn + 0][ks], 32, ulong2(0, 0), true);
        simdgroup_load(fb1, &sW[wn + 8][ks], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][0], fa0, fb0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], fa0, fb1, acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], fa1, fb0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], fa1, fb1, acc[1][1]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int im = 0; im < 2; ++im) {
      for (int in = 0; in < 2; ++in) {
        simdgroup_store(acc[im][in], &sC[wm + im * 8][wn + in * 8], 64, ulong2(0, 0), false);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < cnt * 64; idx += 256) {
      const int r = idx >> 6;
      const int c = idx & 63;
      const int gn = wg_n + c;
      if (gn < a.N) {
        device half* dst = a.act_out + (ulong(s_m[r]) * ulong(a.top_k) + ulong(s_sl[r])) * ulong(a.N);
        dst[gn] = half(ncm_clamped_relu2(sC[r][c], a.clamp_scale, inv_c));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct NcmMoeW2GroupedArgs {
  device const uchar* W_qs;
  device const uchar* W_sc;
  ulong               qs_exp_stride;
  ulong               sc_exp_stride;
  int                 sc_row_stride;
  device const half*  act_in;
  device const int*   g_off;
  device const int*   g_m;
  device const int*   g_slot;
  device const float* g_w;
  device float*       lat_partial;
  int                 top_k;
  int                 N;
  int                 K;
};

kernel void k_ncm_mxfp4_moe_w2_grouped(
    constant NcmMoeW2GroupedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int eid = int(tgid.y);
  const int t0 = a.g_off[eid];
  const int t1 = a.g_off[eid + 1];
  if (t0 >= t1) return;

  const int wg_n = int(tgid.x) * 64;
  const int nblk = a.K >> 5;
  device const uchar* eqs = a.W_qs + ulong(eid) * a.qs_exp_stride;
  device const uchar* esc = a.W_sc + ulong(eid) * a.sc_exp_stride;

  threadgroup float sX[32][32];  // 4 KiB
  threadgroup float sW[64][32];  // 8 KiB
  threadgroup float sC[32][64];  // 8 KiB
  threadgroup int   s_m[32];
  threadgroup int   s_sl[32];
  threadgroup float s_w[32];

  const int wm = int(sg >> 2u) * 16;
  const int wn = int(sg & 3u) * 16;

  for (int t = t0; t < t1; t += 32) {
    const int cnt = min(32, t1 - t);
    if (tid < 32u) {
      s_m[tid] = (int(tid) < cnt) ? a.g_m[t + int(tid)] : -1;
      s_sl[tid] = (int(tid) < cnt) ? a.g_slot[t + int(tid)] : 0;
      s_w[tid] = (int(tid) < cnt) ? a.g_w[t + int(tid)] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[2][2];
    for (int im = 0; im < 2; ++im) {
      for (int in = 0; in < 2; ++in) {
        acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
    }

    for (int b = 0; b < nblk; ++b) {
      for (int idx = int(tid); idx < 32 * 32; idx += 256) {
        const int r = idx >> 5;
        const int c = idx & 31;
        const int mi = s_m[r];
        sX[r][c] = (mi >= 0)
            ? float(a.act_in[(ulong(mi) * ulong(a.top_k) + ulong(s_sl[r])) * ulong(a.K) +
                             ulong((b << 5) + c)])
            : 0.0f;
      }
      for (int idx = int(tid); idx < 64 * 16; idx += 256) {
        const int r = idx >> 4;
        const int j = idx & 15;
        const int gn = wg_n + r;
        if (gn < a.N) {
          const float hs = ncm_mxfp4_half_scale(esc[ulong(gn) * ulong(a.sc_row_stride) + ulong(b)]);
          const uint byte = eqs[ulong(gn) * ulong(nblk) * 16ul + ulong(b) * 16ul + ulong(j)];
          sW[r][j] = ncm_mxfp4_nib_to_f32_2x(byte & 0xfu) * hs;
          sW[r][j + 16] = ncm_mxfp4_nib_to_f32_2x(byte >> 4u) * hs;
        } else {
          sW[r][j] = 0.0f;
          sW[r][j + 16] = 0.0f;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int ks = 0; ks < 32; ks += 8) {
        simdgroup_float8x8 fa0, fa1, fb0, fb1;
        simdgroup_load(fa0, &sX[wm + 0][ks], 32, ulong2(0, 0), false);
        simdgroup_load(fa1, &sX[wm + 8][ks], 32, ulong2(0, 0), false);
        simdgroup_load(fb0, &sW[wn + 0][ks], 32, ulong2(0, 0), true);
        simdgroup_load(fb1, &sW[wn + 8][ks], 32, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][0], fa0, fb0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], fa0, fb1, acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], fa1, fb0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], fa1, fb1, acc[1][1]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int im = 0; im < 2; ++im) {
      for (int in = 0; in < 2; ++in) {
        simdgroup_store(acc[im][in], &sC[wm + im * 8][wn + in * 8], 64, ulong2(0, 0), false);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < cnt * 64; idx += 256) {
      const int r = idx >> 6;
      const int c = idx & 63;
      const int gn = wg_n + c;
      if (gn < a.N) {
        device float* dst =
            a.lat_partial + (ulong(s_m[r]) * ulong(a.top_k) + ulong(s_sl[r])) * ulong(a.N);
        dst[gn] = sC[r][c] * s_w[r];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct NcmMoeReduceRmsNormArgs {
  device const float* lat_partial;
  device const float* norm_w;
  device float*       out_f32;
  device char*        out_qs;
  device float*       out_qd;
  int                 M;
  int                 top_k;
  int                 L;
  float               eps;
};

kernel void k_ncm_moe_reduce_rmsnorm(
    constant NcmMoeReduceRmsNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  device const float* base = a.lat_partial + ulong(m) * ulong(a.top_k) * ulong(a.L);
  float ss = 0.0f;
  for (int c = int(tid); c < a.L; c += 256) {
    float s = 0.0f;
    for (int k = 0; k < a.top_k; ++k) s += base[ulong(k) * ulong(a.L) + ulong(c)];
    a.out_f32[ulong(m) * ulong(a.L) + ulong(c)] = s;
    ss = fma(s, s, ss);
  }
  ss = simd_sum(ss);
  threadgroup float s_w[8];
  if (lane == 0u) s_w[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int w = 0; w < 8; ++w) tot += s_w[w];
  const float inv_rms = rsqrt(tot / float(a.L) + a.eps);

  const int nblk = a.L >> 5;
  for (int b = int(sg); b < nblk; b += 8) {
    const int c = (b << 5) + int(lane);
    const float y = a.out_f32[ulong(m) * ulong(a.L) + ulong(c)] * inv_rms * a.norm_w[c];
    a.out_f32[ulong(m) * ulong(a.L) + ulong(c)] = y;
    ncm_quant_block32(y, lane,
        a.out_qs ? (a.out_qs + ulong(m) * ulong(a.L) + ulong(b << 5)) : nullptr,
        a.out_qd ? (a.out_qd + ulong(m) * ulong(nblk) + ulong(b)) : nullptr);
  }
}

// ---------------------------------------------------------------------------
// 16. Built-in MTP Concat+Norm, Add, Copy, Deterministic Argmax.
// ---------------------------------------------------------------------------

struct NcmMtpConcatNormArgs {
  device const float* emb;
  device const float* h_prev;
  device const float* enorm_w;
  device const float* hnorm_w;
  device float*       out_f32;
  device char*        out_qs;
  device float*       out_qd;
  int                 M;
  int                 D;
  float               eps;
};

kernel void k_ncm_mtp_concat_norm(
    constant NcmMtpConcatNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  const int nblk_d = a.D >> 5;
  const int nblk_2d = (2 * a.D) >> 5;
  device const float* em = a.emb + ulong(m) * ulong(a.D);
  device const float* hm = a.h_prev + ulong(m) * ulong(a.D);

  float sse = 0.0f, ssh = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    sse = fma(em[c], em[c], sse);
    ssh = fma(hm[c], hm[c], ssh);
  }
  sse = simd_sum(sse);
  ssh = simd_sum(ssh);
  threadgroup float s_e[8], s_h[8];
  if (lane == 0u) { s_e[sg] = sse; s_h[sg] = ssh; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float te = 0.0f, th = 0.0f;
  for (int w = 0; w < 8; ++w) { te += s_e[w]; th += s_h[w]; }
  const float inve = rsqrt(te / float(a.D) + a.eps);
  const float invh = rsqrt(th / float(a.D) + a.eps);

  for (int b = int(sg); b < nblk_d; b += 8) {
    const int c = (b << 5) + int(lane);
    const float ye = em[c] * inve * a.enorm_w[c];
    const float yh = hm[c] * invh * a.hnorm_w[c];
    if (a.out_f32) {
      a.out_f32[ulong(m) * ulong(2 * a.D) + ulong(c)] = ye;
      a.out_f32[ulong(m) * ulong(2 * a.D) + ulong(a.D + c)] = yh;
    }
    ncm_quant_block32(ye, lane,
        a.out_qs ? (a.out_qs + ulong(m) * ulong(2 * a.D) + ulong(b << 5)) : nullptr,
        a.out_qd ? (a.out_qd + ulong(m) * ulong(nblk_2d) + ulong(b)) : nullptr);
    ncm_quant_block32(yh, lane,
        a.out_qs ? (a.out_qs + ulong(m) * ulong(2 * a.D) + ulong(a.D + (b << 5))) : nullptr,
        a.out_qd ? (a.out_qd + ulong(m) * ulong(nblk_2d) + ulong(nblk_d + b)) : nullptr);
  }
}

struct NcmAddF32Args {
  device const float* a;
  device const float* b;
  device float*       out;
  int                 N;
};

kernel void k_ncm_add_f32(
    constant NcmAddF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int i = int(tgid.x) * 256 + int(tid);
  if (i < a.N) a.out[i] = a.a[i] + a.b[i];
}

struct NcmCopyF32Args {
  device const float* src;
  device float*       dst;
  int                 N;
};

kernel void k_ncm_copy_f32(
    constant NcmCopyF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int idx4 = int(tgid.x) * 256 + int(tid);
  const int n4 = a.N >> 2;
  if (idx4 < n4) {
    ((device float4*)a.dst)[idx4] = ((device const float4*)a.src)[idx4];
  } else if (idx4 == n4) {
    for (int i = n4 << 2; i < a.N; ++i) a.dst[i] = a.src[i];
  }
}

struct NcmArgmaxArgs {
  device const float* logits;
  device int*         argmax_out;
  int                 n_rows;
  int                 vocab;
};

kernel void k_ncm_argmax_f32(
    constant NcmArgmaxArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.x);
  if (r >= a.n_rows) return;
  device const float* row = a.logits + ulong(r) * ulong(a.vocab);
  float bv = -INFINITY;
  int bi = 0;
  for (int i = int(tid); i < a.vocab; i += 256) {
    const float v = row[i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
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
  threadgroup int   si[8];
  if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float rv = sv[0];
    int ri = si[0];
    for (int w = 1; w < 8; ++w) {
      if (sv[w] > rv || (sv[w] == rv && si[w] < ri)) {
        rv = sv[w];
        ri = si[w];
      }
    }
    a.argmax_out[r] = ri;
  }
}
