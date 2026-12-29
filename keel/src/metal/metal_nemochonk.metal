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
//   - 3-Householder Gated Delta Product (GDP) mixer (single, parallel prefill, multi-slot, tree, draft)
//   - Paged elastic DSA 4-head Lightning Indexer + exact GPU 3-pass radix top-2048 (FP16 & TQ4)
//   - Paged elastic 16-head NoPE Sparse MQA-256 attention (FP16 & FWHT-128 TQ4, FA2 Q-block, Split-K)
//   - 1-cycle LUT OCP MXFP4 Latent Shortcut MoE (4 rows/sg decode & stride=68 AMX grouped prefill)
//   - SOA Q8_0 x Q8_1 GEMV (M=1, M<=4, specialized M=1 fused 6-way) & stride=68 AMX GEMM (16x64, 64x64)
//   - SoloSpec LoRA delta add, block-shared router, bidirectional draft attention, KV row compaction
//   - Exact BF16/F16/F32 GEMV & simdgroup_float8x8 GEMM + built-in MTP concat+norm.

// ---------------------------------------------------------------------------
// 0. Helpers (1-cycle MXFP4 LUT, TQ4 quant, paged KV addressing, Q8_1 quant)
// ---------------------------------------------------------------------------

constant int kNcmMaxStreams = 4;
constant int kNcmGdpMaxHouseholder = 4;
constant ulong kNcmTq4KvRowBytes = 144ul;
constant ulong kNcmTq4IdxKRowBytes = 80ul;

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

// Exact IEEE-754 full scale 2^(e-127) matching fp4_val in [-6..+6] for ALL e in [0..254].
inline float ncm_mxfp4_full_scale(uchar e) {
  if (e == 0u) return 0.0f;
  if (e == 255u) return as_type<float>(0x7f000000u) * 2.0f;
  return as_type<float>(uint(e) << 23u);
}

// Exact 1-cycle constant-register LUT for OCP MXFP4 E2M1 nibbles (2x magnitude).
constant half kNcmMxfp4Lut[16] = {
    0.0h,  1.0h,  2.0h,  3.0h,  4.0h,  6.0h,  8.0h,  12.0h,
    0.0h, -1.0h, -2.0h, -3.0h, -4.0h, -6.0h, -8.0h, -12.0h,
};

// Exact 1-cycle constant-register LUT for unscaled OCP MXFP4 E2M1 values [-6..+6] (lossless in FP16).
constant half kNcmMxfp4LutExact[16] = {
    0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h,
};

// Unpack 4 GGUF MXFP4 bytes (8 nibbles) into:
//   lo = elements [0..3] (low nibbles of bytes 0..3)
//   hi = elements [16..19] (high nibbles of bytes 0..3)
inline void ncm_unpack_mxfp4_u32_h4(uint b4, thread half4& lo, thread half4& hi) {
  lo = half4(kNcmMxfp4Lut[b4 & 0xfu],
             kNcmMxfp4Lut[(b4 >> 8u) & 0xfu],
             kNcmMxfp4Lut[(b4 >> 16u) & 0xfu],
             kNcmMxfp4Lut[(b4 >> 24u) & 0xfu]);
  hi = half4(kNcmMxfp4Lut[(b4 >> 4u) & 0xfu],
             kNcmMxfp4Lut[(b4 >> 12u) & 0xfu],
             kNcmMxfp4Lut[(b4 >> 20u) & 0xfu],
             kNcmMxfp4Lut[(b4 >> 28u) & 0xfu]);
}

inline void ncm_unpack_mxfp4_u32_exact_h4(uint b4, thread half4& lo, thread half4& hi) {
  lo = half4(kNcmMxfp4LutExact[b4 & 0xfu],
             kNcmMxfp4LutExact[(b4 >> 8u) & 0xfu],
             kNcmMxfp4LutExact[(b4 >> 16u) & 0xfu],
             kNcmMxfp4LutExact[(b4 >> 24u) & 0xfu]);
  hi = half4(kNcmMxfp4LutExact[(b4 >> 4u) & 0xfu],
             kNcmMxfp4LutExact[(b4 >> 12u) & 0xfu],
             kNcmMxfp4LutExact[(b4 >> 20u) & 0xfu],
             kNcmMxfp4LutExact[(b4 >> 28u) & 0xfu]);
}

// Exact integer NaN check immune to -ffast-math / MTLMathModeFast.
inline uint ncm_f32_to_ordered(float f) {
  uint u = as_type<uint>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) u = as_type<uint>(-1e30f);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

inline bool ncm_tree_allowed(
    int t, int max_t, int row_m,
    device const uint* ancestry_mask, int tree_base_pos) {
  if (t < 0 || t >= max_t) return false;
  if (ancestry_mask == nullptr || t < tree_base_pos) return true;
  const int bit = t - tree_base_pos;
  if (bit >= 32) return false;
  return ((ancestry_mask[row_m] >> uint(bit)) & 1u) != 0u;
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

inline device uchar* ncm_paged_k_ptr_tq4(
    device const ulong* chunk_ptrs, int dsa_idx, ulong layer_stride,
    int chunk_shift, int chunk_mask, int t) {
  const ulong base = chunk_ptrs[t >> chunk_shift] + ulong(dsa_idx) * layer_stride;
  return (device uchar*)base + ulong(t & chunk_mask) * kNcmTq4KvRowBytes;
}

inline device uchar* ncm_paged_v_ptr_tq4(
    device const ulong* chunk_ptrs, int dsa_idx, ulong layer_stride, ulong kv_half_bytes,
    int chunk_shift, int chunk_mask, int t) {
  const ulong base = chunk_ptrs[t >> chunk_shift] + ulong(dsa_idx) * layer_stride + kv_half_bytes;
  return (device uchar*)base + ulong(t & chunk_mask) * kNcmTq4KvRowBytes;
}

inline device half* ncm_paged_idx_k_ptr_ex(
    device const ulong* chunk_ptrs, int dsa_idx_k_idx, ulong idx_base_off, ulong idx_half_bytes,
    int chunk_shift, int chunk_mask, int t) {
  const ulong base =
      chunk_ptrs[t >> chunk_shift] + idx_base_off + ulong(dsa_idx_k_idx) * idx_half_bytes;
  return (device half*)base + ulong(t & chunk_mask) * 128ul;
}

inline device uchar* ncm_paged_idx_k_ptr_tq4(
    device const ulong* chunk_ptrs, int dsa_idx_k_idx, ulong idx_base_off, ulong idx_half_bytes,
    int chunk_shift, int chunk_mask, int t) {
  const ulong base =
      chunk_ptrs[t >> chunk_shift] + idx_base_off + ulong(dsa_idx_k_idx) * idx_half_bytes;
  return (device uchar*)base + ulong(t & chunk_mask) * kNcmTq4IdxKRowBytes;
}

inline void ncm_quant_tq4_simd32(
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

inline float ncm_dot_i8x16_u4(uint4 a, uint4 b) {
  float4 acc = float4(as_type<char4>(a.x)) * float4(as_type<char4>(b.x));
  acc = fma(float4(as_type<char4>(a.y)), float4(as_type<char4>(b.y)), acc);
  acc = fma(float4(as_type<char4>(a.z)), float4(as_type<char4>(b.z)), acc);
  acc = fma(float4(as_type<char4>(a.w)), float4(as_type<char4>(b.w)), acc);
  return (acc.x + acc.y) + (acc.z + acc.w);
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

  // Register-cache v1/v2 across the RMS barrier for D <= 4096 (nblk <= 128, <= 16 blocks/SG)
  // so the second pass never re-reads the num_streams residual buffers from DRAM.
  const bool reg_cached = (nblk <= 128);
  float v1_buf[16];
  float v2_buf[16];
  float ss1 = 0.0f, ss2 = 0.0f;
  int bi = 0;
  for (int b = int(sg); b < nblk; b += 8, ++bi) {
    const int c = (b << 5) + int(lane);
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
    if (reg_cached) {
      v1_buf[bi] = v1;
      if (has2) v2_buf[bi] = v2;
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

  bi = 0;
  for (int b = int(sg); b < nblk; b += 8, ++bi) {
    const int c = (b << 5) + int(lane);
    float v1 = 0.0f, v2 = 0.0f;
    if (reg_cached) {
      v1 = v1_buf[bi];
      if (has2) v2 = v2_buf[bi];
    } else {
      for (int s = 0; s < a.num_streams; ++s) {
        const float xs = base[ulong(s) * ulong(a.D) + ulong(c)];
        v1 = fma(r1[s], xs, v1);
        if (has2) v2 = fma(r2[s], xs, v2);
      }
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
// 7. SOA Q8_0 x Q8_1 GEMV (M=1 4 rows/sg, M<=4, and fused up to 6-way M=1 & M<=4).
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

// Grid: (ceil(N / 8), 1, 1), Block: 128 (4 simdgroups x 2 rows = 8 rows/TG, float4 FMA = 773 GB/s on M3 Ultra!).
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

  const ulong k16 = ulong(a.K) >> 4ul;
  device const uint4* wq0 = (device const uint4*)(a.W_qs + ulong(n0) * ulong(a.K));
  device const uint4* wq1 = has1 ? (wq0 + k16) : wq0;
  device const ushort* wd0 = a.W_d + ulong(n0) * ulong(a.d_row_stride);
  device const ushort* wd1 = has1 ? (wd0 + a.d_row_stride) : wd0;
  device const uint4* xq = (device const uint4*)a.X_qs;

  float a0 = 0.0f, a1 = 0.0f;
  int b = blk_off;
  for (; b + 16 < nblk; b += 32) {
    const int i0 = (b << 1) + half_i;
    const int i1 = ((b + 16) << 1) + half_i;
    const uint4 xv0 = xq[i0], xv1 = xq[i1];
    const float xs0 = a.X_d[b], xs1 = a.X_d[b + 16];
    a0 = fma(f16_to_f32(wd0[b]) * xs0, ncm_dot_i8x16_u4(wq0[i0], xv0), a0);
    if (has1) a1 = fma(f16_to_f32(wd1[b]) * xs0, ncm_dot_i8x16_u4(wq1[i0], xv0), a1);
    a0 = fma(f16_to_f32(wd0[b + 16]) * xs1, ncm_dot_i8x16_u4(wq0[i1], xv1), a0);
    if (has1) a1 = fma(f16_to_f32(wd1[b + 16]) * xs1, ncm_dot_i8x16_u4(wq1[i1], xv1), a1);
  }
  for (; b < nblk; b += 16) {
    const int idx16 = (b << 1) + half_i;
    const uint4 xv = xq[idx16];
    const float xs = a.X_d[b];
    a0 = fma(f16_to_f32(wd0[b]) * xs, ncm_dot_i8x16_u4(wq0[idx16], xv), a0);
    if (has1) a1 = fma(f16_to_f32(wd1[b]) * xs, ncm_dot_i8x16_u4(wq1[idx16], xv), a1);
  }
  a0 = simd_sum(a0);
  if (has1) a1 = simd_sum(a1);
  if (lane == 0u) {
    a.Y[n0 + 0] = a.add_residual ? (a.Y[n0 + 0] + a0) : a0;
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

  const ulong k16 = ulong(a.K) >> 4ul;
  device const uint4* wq0 = (device const uint4*)(a.W_qs + ulong(n0) * ulong(a.K));
  device const uint4* wq1 = has1 ? (wq0 + k16) : wq0;
  device const ushort* wd0 = a.W_d + ulong(n0) * ulong(a.d_row_stride);
  device const ushort* wd1 = has1 ? (wd0 + a.d_row_stride) : wd0;

  device const uint4* xq_base = (device const uint4*)(a.X_qs + ulong(m0) * ulong(a.K));
  device const float* xd_base = a.X_d + ulong(m0) * ulong(nblk);

  float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int b = blk_off; b < nblk; b += 16) {
    const int idx16 = (b << 1) + half_i;
    const uint4 v0 = wq0[idx16];
    const uint4 v1 = has1 ? wq1[idx16] : v0;
    const float d0 = f16_to_f32(wd0[b]);
    const float d1 = has1 ? f16_to_f32(wd1[b]) : 0.0f;
    for (int m = 0; m < cnt; ++m) {
      const uint4 xv = xq_base[ulong(m) * k16 + ulong(idx16)];
      const float xs = xd_base[ulong(m) * ulong(nblk) + ulong(b)];
      a0[m] = fma(d0 * xs, float(ncm_dot_i8x16_u4(v0, xv)), a0[m]);
      if (has1) {
        a1[m] = fma(d1 * xs, float(ncm_dot_i8x16_u4(v1, xv)), a1[m]);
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

kernel void k_ncm_q8_multi_proj_m1(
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
  const ulong k16 = ulong(a.K) >> 4ul;
  device const uint4* wq0 = (device const uint4*)(Wq + ulong(n0) * ulong(a.K));
  device const uint4* wq1 = has1 ? (wq0 + k16) : wq0;
  device const ushort* wd0 = Wd + ulong(n0) * ulong(a.d_row_stride);
  device const ushort* wd1 = has1 ? (wd0 + a.d_row_stride) : wd0;
  device const uint4* xq = (device const uint4*)a.X_qs;

  float a0 = 0.0f, a1 = 0.0f;
  int b = blk_off;
  for (; b + 16 < nblk; b += 32) {
    const int i0 = (b << 1) + half_i;
    const int i1 = ((b + 16) << 1) + half_i;
    const uint4 xv0 = xq[i0], xv1 = xq[i1];
    const float xs0 = a.X_d[b], xs1 = a.X_d[b + 16];
    a0 = fma(f16_to_f32(wd0[b]) * xs0, ncm_dot_i8x16_u4(wq0[i0], xv0), a0);
    if (has1) a1 = fma(f16_to_f32(wd1[b]) * xs0, ncm_dot_i8x16_u4(wq1[i0], xv0), a1);
    a0 = fma(f16_to_f32(wd0[b + 16]) * xs1, ncm_dot_i8x16_u4(wq0[i1], xv1), a0);
    if (has1) a1 = fma(f16_to_f32(wd1[b + 16]) * xs1, ncm_dot_i8x16_u4(wq1[i1], xv1), a1);
  }
  for (; b < nblk; b += 16) {
    const int idx16 = (b << 1) + half_i;
    const uint4 xv = xq[idx16];
    const float xs = a.X_d[b];
    a0 = fma(f16_to_f32(wd0[b]) * xs, ncm_dot_i8x16_u4(wq0[idx16], xv), a0);
    if (has1) a1 = fma(f16_to_f32(wd1[b]) * xs, ncm_dot_i8x16_u4(wq1[idx16], xv), a1);
  }
  a0 = simd_sum(a0);
  if (has1) a1 = simd_sum(a1);
  if (lane == 0u) {
    Y[n0] = a0;
    if (has1) Y[n0 + 1] = a1;
  }
}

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
  const ulong k16 = ulong(a.K) >> 4ul;
  device const uint4* wq0 = (device const uint4*)(Wq + ulong(n0) * ulong(a.K));
  device const uint4* wq1 = has1 ? (wq0 + k16) : wq0;
  device const ushort* wd0 = Wd + ulong(n0) * ulong(a.d_row_stride);
  device const ushort* wd1 = has1 ? (wd0 + a.d_row_stride) : wd0;

  float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int b = blk_off; b < nblk; b += 16) {
    const int idx16 = (b << 1) + half_i;
    const uint4 v0 = wq0[idx16];
    const uint4 v1 = has1 ? wq1[idx16] : v0;
    const float d0 = f16_to_f32(wd0[b]);
    const float d1 = has1 ? f16_to_f32(wd1[b]) : 0.0f;
    for (int m = 0; m < a.M; ++m) {
      const uint4 xv = ((device const uint4*)(a.X_qs + ulong(m) * ulong(a.K)))[idx16];
      const float xs = a.X_d[ulong(m) * ulong(nblk) + ulong(b)];
      a0[m] = fma(d0 * xs, float(ncm_dot_i8x16_u4(v0, xv)), a0[m]);
      if (has1) {
        a1[m] = fma(d1 * xs, float(ncm_dot_i8x16_u4(v1, xv)), a1[m]);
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
// 8. Bank-Conflict-Free stride=68 Persistent-Accumulator AMX Q8_0 GEMMs.
//    - k_ncm_q8_wmma16_amx (M = 5..16): 16x64, BK=64, 10,880 B TG, 128 threads.
//    - k_ncm_q8_wmma64_amx (M > 16):    64x64, BK=64, 17,408 B TG, 256 threads.
// ---------------------------------------------------------------------------

struct NcmQ8AmxGemmArgs {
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

inline void ncm_q8_load8_h16(
    device const uchar* row, int bi, int col8,
    threadgroup half* dst) {
  const uint2 q8 = *((device const uint2*)(row + ulong(bi) * 32ul + ulong(col8)));
  const char4 c0 = as_type<char4>(q8.x);
  const char4 c1 = as_type<char4>(q8.y);
  *((threadgroup half4*)(dst + 0)) = half4(half(c0.x), half(c0.y), half(c0.z), half(c0.w));
  *((threadgroup half4*)(dst + 4)) = half4(half(c1.x), half(c1.y), half(c1.z), half(c1.w));
}

// 16x64 AMX Q8_0 x Q8_1 GEMM for Tree-Verify / SoloSpec / Small-Batch (M = 5..16).
// Exact int8-in-half (lossless [-127..127]) simdgroup_half8x8 AMX dot + FP32 block scale.
// Grid: ((N + 63) / 64, 1, 1), Block: 128 (4 simdgroups x 16x16).
kernel void k_ncm_q8_wmma16_amx(
    constant NcmQ8AmxGemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 64;
  if (wg_n >= a.N || a.M <= 0) return;

  threadgroup half  sX[16 * 36];   // 1,152 B
  threadgroup half  sW[64 * 36];   // 4,608 B
  threadgroup float sXd[16];       //    64 B
  threadgroup float sWd[64];       //   256 B
  threadgroup float sC[4 * 256];   // 4,096 B (4 SGs x 16x16, stride=16 -> 0 bank conflicts!)

  const int nblk = a.K >> 5;
  const int wn = int(sg) * 16;
  const int wr0 = int(tid >> 2u);        // 0..31 (2 passes -> 64 rows)
  const int wu = int(tid & 3u);          // 0..3
  const int w_col = wu << 3;             // 0, 8, 16, 24

  device const char*  xq_row = (wr0 < a.M) ? (a.X_qs + ulong(wr0) * ulong(a.K)) : nullptr;
  device const float* xd_row = (wr0 < a.M) ? (a.X_d + ulong(wr0) * ulong(nblk)) : nullptr;
  const int gn0 = wg_n + wr0;
  const int gn1 = wg_n + wr0 + 32;
  device const uchar*  wq0 = (gn0 < a.N) ? (a.W_qs + ulong(gn0) * ulong(a.K)) : nullptr;
  device const ushort* wd0 = (gn0 < a.N) ? (a.W_d + ulong(gn0) * ulong(a.d_row_stride)) : nullptr;
  device const uchar*  wq1 = (gn1 < a.N) ? (a.W_qs + ulong(gn1) * ulong(a.K)) : nullptr;
  device const ushort* wd1 = (gn1 < a.N) ? (a.W_d + ulong(gn1) * ulong(a.d_row_stride)) : nullptr;

  float reg_acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) reg_acc[i] = 0.0f;

  threadgroup float* sC_sg = sC + int(sg) * 256;
  const int lr0 = int(lane >> 4u);  // 0 or 1
  const int lc  = int(lane & 15u);  // 0..15

  for (int bi = 0; bi < nblk; ++bi) {
    if (wr0 < 16) {
      if (xq_row != nullptr) {
        ncm_q8_load8_h16((device const uchar*)xq_row, bi, w_col, sX + wr0 * 36 + w_col);
        if (wu == 0) sXd[wr0] = xd_row[bi];
      } else {
        *((threadgroup half4*)(sX + wr0 * 36 + w_col + 0)) = half4(0.0h);
        *((threadgroup half4*)(sX + wr0 * 36 + w_col + 4)) = half4(0.0h);
        if (wu == 0) sXd[wr0] = 0.0f;
      }
    }

    if (wq0 != nullptr) {
      ncm_q8_load8_h16(wq0, bi, w_col, sW + wr0 * 36 + w_col);
      if (wu == 0) sWd[wr0] = f16_to_f32(wd0[bi]);
    } else {
      *((threadgroup half4*)(sW + wr0 * 36 + w_col + 0)) = half4(0.0h);
      *((threadgroup half4*)(sW + wr0 * 36 + w_col + 4)) = half4(0.0h);
      if (wu == 0) sWd[wr0] = 0.0f;
    }
    if (wq1 != nullptr) {
      ncm_q8_load8_h16(wq1, bi, w_col, sW + (wr0 + 32) * 36 + w_col);
      if (wu == 0) sWd[wr0 + 32] = f16_to_f32(wd1[bi]);
    } else {
      *((threadgroup half4*)(sW + (wr0 + 32) * 36 + w_col + 0)) = half4(0.0h);
      *((threadgroup half4*)(sW + (wr0 + 32) * 36 + w_col + 4)) = half4(0.0h);
      if (wu == 0) sWd[wr0 + 32] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 blk_acc[2][2];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 2; ++in) blk_acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa0, fa1, fb0, fb1;
      simdgroup_load(fa0, sX + 0 * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + 8 * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + (wn + 0) * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + (wn + 8) * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(blk_acc[0][0], fa0, fb0, blk_acc[0][0]);
      simdgroup_multiply_accumulate(blk_acc[0][1], fa0, fb1, blk_acc[0][1]);
      simdgroup_multiply_accumulate(blk_acc[1][0], fa1, fb0, blk_acc[1][0]);
      simdgroup_multiply_accumulate(blk_acc[1][1], fa1, fb1, blk_acc[1][1]);
    }
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 2; ++in) {
        simdgroup_store(blk_acc[im][in], sC_sg + (im * 8) * 16 + in * 8, 16, ulong2(0, 0), false);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float wd = sWd[wn + lc];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = lr0 + i * 2;
      reg_acc[i] = fma(sC_sg[lr * 16 + lc], sXd[lr] * wd, reg_acc[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int gn = wg_n + wn + lc;
  if (gn < a.N) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int gm = lr0 + i * 2;
      if (gm < a.M) {
        const ulong out_i = ulong(gm) * ulong(a.N) + ulong(gn);
        a.Y[out_i] = (a.add_residual != 0) ? (a.Y[out_i] + reg_acc[i]) : reg_acc[i];
      }
    }
  }
}

// 64x64 AMX Q8_0 x Q8_1 GEMM for Prefill (M > 16).
// Exact int8-in-half (lossless [-127..127]) simdgroup_half8x8 2x AMX dot + FP32 block scale.
// Bank-conflict-free 26,112 B TG pool (sX[64][36] + sW[64][36] + sXd + sWd + sC[8][16][32]).
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Block: 256 (8 simdgroups).
kernel void k_ncm_q8_wmma64_amx(
    constant NcmQ8AmxGemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 64;
  const int wg_m = int(tgid.y) * 64;
  if (wg_n >= a.N || wg_m >= a.M) return;

  threadgroup half  sX[64 * 36];   //  4,608 B
  threadgroup half  sW[64 * 36];   //  4,608 B
  threadgroup float sXd[64];       //    256 B
  threadgroup float sWd[64];       //    256 B
  threadgroup float sC[8 * 512];   // 16,384 B (8 SGs x 16x32, stride=32 -> 0 bank conflicts!)

  const int nblk = a.K >> 5;
  const int wm = int(sg >> 1u) * 16;     // 0, 16, 32, 48
  const int wn = int(sg & 1u) * 32;      // 0, 32
  const int wr  = int(tid >> 2u);        // 0..63
  const int wu  = int(tid & 3u);         // 0..3
  const int w_col = wu << 3;             // 0, 8, 16, 24

  const int gm = wg_m + wr;
  device const char*  xq_row = (gm < a.M) ? (a.X_qs + ulong(gm) * ulong(a.K)) : nullptr;
  device const float* xd_row = (gm < a.M) ? (a.X_d + ulong(gm) * ulong(nblk)) : nullptr;
  const int gn = wg_n + wr;
  device const uchar*  wq_row = (gn < a.N) ? (a.W_qs + ulong(gn) * ulong(a.K)) : nullptr;
  device const ushort* wd_row = (gn < a.N) ? (a.W_d + ulong(gn) * ulong(a.d_row_stride)) : nullptr;

  float reg_acc[16];
#pragma unroll
  for (int lr = 0; lr < 16; ++lr) reg_acc[lr] = 0.0f;

  threadgroup float* sC_sg = sC + int(sg) * 512;

  for (int bi = 0; bi < nblk; ++bi) {
    if (xq_row != nullptr) {
      ncm_q8_load8_h16((device const uchar*)xq_row, bi, w_col, sX + wr * 36 + w_col);
      if (wu == 0) sXd[wr] = xd_row[bi];
    } else {
      *((threadgroup half4*)(sX + wr * 36 + w_col + 0)) = half4(0.0h);
      *((threadgroup half4*)(sX + wr * 36 + w_col + 4)) = half4(0.0h);
      if (wu == 0) sXd[wr] = 0.0f;
    }

    if (wq_row != nullptr) {
      ncm_q8_load8_h16(wq_row, bi, w_col, sW + wr * 36 + w_col);
      if (wu == 0) sWd[wr] = f16_to_f32(wd_row[bi]);
    } else {
      *((threadgroup half4*)(sW + wr * 36 + w_col + 0)) = half4(0.0h);
      *((threadgroup half4*)(sW + wr * 36 + w_col + 4)) = half4(0.0h);
      if (wu == 0) sWd[wr] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 blk_acc[2][4];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 4; ++in) blk_acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa0, fa1;
      simdgroup_load(fa0, sX + (wm + 0) * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + (wm + 8) * 36 + ks, 36, ulong2(0, 0), false);
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_half8x8 fb;
        simdgroup_load(fb, sW + (wn + in * 8) * 36 + ks, 36, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(blk_acc[0][in], fa0, fb, blk_acc[0][in]);
        simdgroup_multiply_accumulate(blk_acc[1][in], fa1, fb, blk_acc[1][in]);
      }
    }
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_store(blk_acc[im][in], sC_sg + (im * 8) * 32 + in * 8, 32, ulong2(0, 0), false);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float wd = sWd[wn + int(lane)];
#pragma unroll
    for (int lr = 0; lr < 16; ++lr) {
      reg_acc[lr] = fma(sC_sg[lr * 32 + int(lane)], sXd[wm + lr] * wd, reg_acc[lr]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int gn_o = wg_n + wn + int(lane);
  if (gn_o < a.N) {
#pragma unroll
    for (int lr = 0; lr < 16; ++lr) {
      const int gm_o = wg_m + wm + lr;
      if (gm_o < a.M) {
        const ulong out_i = ulong(gm_o) * ulong(a.N) + ulong(gn_o);
        a.Y[out_i] = (a.add_residual != 0) ? (a.Y[out_i] + reg_acc[lr]) : reg_acc[lr];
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

// Zero-spill vectorized weight-reusing GEMV for M <= 4 (2 rows/sg = 8 rows/TG; weights read ONCE!).
// Uses uint4 (16-byte = 8 BF16) coalesced loads matching q8_gemv_m4's bandwidth.
// Grid: (ceil(N / 8), 1, 1), Block: 128 (4 simdgroups).
kernel void k_ncm_dense_gemv_any(
    constant NcmDenseGemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n0 = (int(tgid.x) * 4 + int(sg)) * 2;
  if (n0 >= a.N || a.M <= 0) return;
  const bool has1 = (n0 + 1 < a.N);
  const int cnt = min(4, a.M);

  // Fast vectorized BF16 path (w_fmt == 2, K multiple of 8): uint4 = 8 BF16s (16B) per load, 0 spills!
  if (a.w_fmt == 2 && (a.K & 7) == 0) {
    const int k8 = a.K >> 3;
    device const uint4* w0 = (device const uint4*)((device const ushort*)a.W + ulong(n0) * ulong(a.K));
    device const uint4* w1 = has1 ? (w0 + ulong(k8)) : w0;
    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = int(lane); c < k8; c += 32) {
      const uint4 u0 = w0[c];
      const uint4 u1 = has1 ? w1[c] : uint4(0u);
      const float4 w0a = as_type<float4>(uint4(u0.x << 16u, u0.x & 0xFFFF0000u, u0.y << 16u, u0.y & 0xFFFF0000u));
      const float4 w0b = as_type<float4>(uint4(u0.z << 16u, u0.z & 0xFFFF0000u, u0.w << 16u, u0.w & 0xFFFF0000u));
      const float4 w1a = has1 ? as_type<float4>(uint4(u1.x << 16u, u1.x & 0xFFFF0000u, u1.y << 16u, u1.y & 0xFFFF0000u)) : float4(0.0f);
      const float4 w1b = has1 ? as_type<float4>(uint4(u1.z << 16u, u1.z & 0xFFFF0000u, u1.w << 16u, u1.w & 0xFFFF0000u)) : float4(0.0f);
      for (int j = 0; j < cnt; ++j) {
        device const float4* xj = (device const float4*)(a.X + ulong(j) * ulong(a.K));
        const float4 xa = xj[c * 2 + 0];
        const float4 xb = xj[c * 2 + 1];
        a0[j] += dot(w0a, xa) + dot(w0b, xb);
        if (has1) a1[j] += dot(w1a, xa) + dot(w1b, xb);
      }
    }
    for (int j = 0; j < cnt; ++j) {
      const float s0 = simd_sum(a0[j]);
      const float s1 = has1 ? simd_sum(a1[j]) : 0.0f;
      if (lane == 0u) {
        const ulong idx = ulong(j) * ulong(a.N) + ulong(n0);
        a.Y[idx] = a.add_residual ? (a.Y[idx] + s0) : s0;
        if (has1) a.Y[idx + 1ul] = a.add_residual ? (a.Y[idx + 1ul] + s1) : s1;
      }
    }
    return;
  }

  // Fast vectorized F32 path (w_fmt == 0, K multiple of 4).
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
        device const float4* xj = (device const float4*)(a.X + ulong(j) * ulong(a.K));
        const float4 xv = xj[c];
        a0[j] += dot(v0, xv);
        if (has1) a1[j] += dot(v1, xv);
      }
    }
    for (int j = 0; j < cnt; ++j) {
      const float s0 = simd_sum(a0[j]);
      const float s1 = has1 ? simd_sum(a1[j]) : 0.0f;
      if (lane == 0u) {
        const ulong idx = ulong(j) * ulong(a.N) + ulong(n0);
        a.Y[idx] = a.add_residual ? (a.Y[idx] + s0) : s0;
        if (has1) a.Y[idx + 1ul] = a.add_residual ? (a.Y[idx + 1ul] + s1) : s1;
      }
    }
    return;
  }

  // Generic fallback (F16 or non-multiple-of-4/8 K).
  for (int j = 0; j < cnt; ++j) {
    device const float* xm = a.X + ulong(j) * ulong(a.K);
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
        const ulong idx = ulong(j) * ulong(a.N) + ulong(n);
        a.Y[idx] = a.add_residual ? (a.Y[idx] + acc) : acc;
      }
    }
  }
}

// Persistent-register 16x64 AMX BF16/F16 GEMM for M in 5..16 (SoloSpec verify + small batches!).
// Only 5.8 KiB SRAM (aliases epilogue buffer), ZERO per-block store, uint4 coalesced loads!
// Grid: (ceil(N / 64), 1, 1), Block: 128 (4 simdgroups x 16 cols = 64 cols).
kernel void k_ncm_bf16_wmma16_amx(
    constant NcmDenseGemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 64;
  if (wg_n >= a.N || a.M <= 0) return;

  threadgroup uint smem16[1440]; // 5,760 B: sX[16*36] (1,152B) + sW[64*36] (4,608B) | epilogue sC[4*256] (4,096B)
  threadgroup half*  sX = (threadgroup half*)smem16;
  threadgroup half*  sW = (threadgroup half*)(smem16 + 288);
  threadgroup float* sC_sg = ((threadgroup float*)smem16) + int(sg) * 256;

  simdgroup_float8x8 acc[2][2];
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 2; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const int wn = int(sg) * 16;
  const int wr0 = int(tid >> 2u);    // 0..31
  const int wu  = int(tid & 3u);     // 0..3 -> 8 elements (col = wu * 8)
  const int w_col = wu << 3;
  const int gn0 = wg_n + wr0;
  const int gn1 = wg_n + wr0 + 32;

  for (int k0 = 0; k0 < a.K; k0 += 32) {
    if (wr0 < 16) {
      if (wr0 < a.M && k0 + w_col < a.K) {
        device const float4* xp = (device const float4*)(a.X + ulong(wr0) * ulong(a.K) + ulong(k0 + w_col));
        *((threadgroup half4*)(sX + wr0 * 36 + w_col + 0)) = half4(xp[0]);
        *((threadgroup half4*)(sX + wr0 * 36 + w_col + 4)) = half4(xp[1]);
      } else {
        *((threadgroup half4*)(sX + wr0 * 36 + w_col + 0)) = half4(0.0h);
        *((threadgroup half4*)(sX + wr0 * 36 + w_col + 4)) = half4(0.0h);
      }
    }
    // Load 64 rows x 32 cols of BF16/F16 weights via uint4 (8 weights = 16B per load, 2 rows/thread).
    for (int pass = 0; pass < 2; ++pass) {
      const int r_loc = wr0 + pass * 32;
      const int gn = (pass == 0) ? gn0 : gn1;
      if (gn < a.N && k0 + w_col < a.K) {
        const uint4 u = *((device const uint4*)((device const ushort*)a.W + ulong(gn) * ulong(a.K) + ulong(k0 + w_col)));
        if (a.w_fmt == 2) {
          *((threadgroup half4*)(sW + r_loc * 36 + w_col + 0)) =
              half4(as_type<float4>(uint4(u.x << 16u, u.x & 0xFFFF0000u, u.y << 16u, u.y & 0xFFFF0000u)));
          *((threadgroup half4*)(sW + r_loc * 36 + w_col + 4)) =
              half4(as_type<float4>(uint4(u.z << 16u, u.z & 0xFFFF0000u, u.w << 16u, u.w & 0xFFFF0000u)));
        } else {
          *((threadgroup half4*)(sW + r_loc * 36 + w_col + 0)) = as_type<half4>(ushort4(u.x & 0xFFFFu, u.x >> 16u, u.y & 0xFFFFu, u.y >> 16u));
          *((threadgroup half4*)(sW + r_loc * 36 + w_col + 4)) = as_type<half4>(ushort4(u.z & 0xFFFFu, u.z >> 16u, u.w & 0xFFFFu, u.w >> 16u));
        }
      } else {
        *((threadgroup half4*)(sW + r_loc * 36 + w_col + 0)) = half4(0.0h);
        *((threadgroup half4*)(sW + r_loc * 36 + w_col + 4)) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa0, fa1, fb0, fb1;
      simdgroup_load(fa0, sX + 0 * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + 8 * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + (wn + 0) * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + (wn + 8) * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc[0][0], fa0, fb0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], fa0, fb1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], fa1, fb0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], fa1, fb1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Epilogue: store 4x(16x16) into aliased sC_sg and write directly to Y.
  simdgroup_store(acc[0][0], sC_sg + 0 * 16 + 0, 16, ulong2(0, 0), false);
  simdgroup_store(acc[0][1], sC_sg + 0 * 16 + 8, 16, ulong2(0, 0), false);
  simdgroup_store(acc[1][0], sC_sg + 8 * 16 + 0, 16, ulong2(0, 0), false);
  simdgroup_store(acc[1][1], sC_sg + 8 * 16 + 8, 16, ulong2(0, 0), false);
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const int lr0 = int(lane >> 4u);  // 0 or 1
  const int lc  = int(lane & 15u);  // 0..15
  const int gn = wg_n + wn + lc;
  if (gn < a.N) {
    for (int i = 0; i < 8; ++i) {
      const int gm = lr0 + i * 2;
      if (gm < a.M) {
        const ulong idx = ulong(gm) * ulong(a.N) + ulong(gn);
        const float v = sC_sg[gm * 16 + lc];
        a.Y[idx] = a.add_residual ? (a.Y[idx] + v) : v;
      }
    }
  }
}

// Fast 64x64 AMX GEMM for dense BF16/F16/F32 matrices:
//   - BF16/F16 (w_fmt != 0): vectorized ushort4 -> half4 + K=32 simdgroup_half8x8 AMX (2x faster!)
//   - F32 (w_fmt == 0): exact simdgroup_float8x8 AMX.
kernel void k_ncm_dense_gemm_sg(
    constant NcmDenseGemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_n = int(tgid.x) * 64;
  const int tile_m = int(tgid.y) * 64;
  if (tile_n >= a.N || tile_m >= a.M) return;

  threadgroup uint smem_d[2304];  // 9,216 B: sXh[64*36] + sWh[64*36] (BF16/F16) or sXf[64*16]+sWf[64*16] (F32)
  threadgroup float sC[32][64];   // 8,192 B

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (int im = 0; im < 2; ++im) {
#pragma unroll
    for (int in = 0; in < 4; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const int wm = int(sg >> 1u) * 16;
  const int wn = int(sg & 1u) * 32;

  if (a.w_fmt != 0 && (a.K & 3) == 0) {
    threadgroup half* sX = (threadgroup half*)smem_d;
    threadgroup half* sW = (threadgroup half*)(smem_d + 1152);
    for (int k0 = 0; k0 < a.K; k0 += 32) {
      for (int idx4 = int(tid); idx4 < 64 * 8; idx4 += 256) {
        const int r = idx4 >> 3;
        const int c4 = (idx4 & 7) << 2;
        const int gm = tile_m + r;
        const int gn = tile_n + r;
        const int gk = k0 + c4;
        half4 xv = half4(0.0h);
        if (gm < a.M && gk < a.K) {
          xv = half4(*((device const float4*)(a.X + ulong(gm) * ulong(a.K) + ulong(gk))));
        }
        *((threadgroup half4*)(sX + r * 36 + c4)) = xv;

        half4 wv = half4(0.0h);
        if (gn < a.N && gk < a.K) {
          const ushort4 u4 = *((device const ushort4*)((device const ushort*)a.W + ulong(gn) * ulong(a.K) + ulong(gk)));
          if (a.w_fmt == 2) {
            wv = half4(as_type<float4>(uint4(u4) << 16u));
          } else {
            wv = as_type<half4>(u4);
          }
        }
        *((threadgroup half4*)(sW + r * 36 + c4)) = wv;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (int ks = 0; ks < 32; ks += 8) {
        simdgroup_half8x8 fa0, fa1;
        simdgroup_load(fa0, sX + (wm + 0) * 36 + ks, 36, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + (wm + 8) * 36 + ks, 36, ulong2(0, 0), false);
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, sW + (wn + in * 8) * 36 + ks, 36, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
          simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    threadgroup float* sX = (threadgroup float*)smem_d;
    threadgroup float* sW = (threadgroup float*)(smem_d + 1024);
    const int lr = int(tid >> 2u);
    const int lc = int((tid & 3u) << 2u);
    const int gm_ld = tile_m + lr;
    const int gn_ld = tile_n + lr;

    for (int k0 = 0; k0 < a.K; k0 += 16) {
      for (int j = 0; j < 4; ++j) {
        const int gk = k0 + lc + j;
        sX[lr * 16 + lc + j] = (gm_ld < a.M && gk < a.K) ? a.X[ulong(gm_ld) * ulong(a.K) + ulong(gk)] : 0.0f;
        float wv = 0.0f;
        if (gn_ld < a.N && gk < a.K) {
          const ulong wi = ulong(gn_ld) * ulong(a.K) + ulong(gk);
          if (a.w_fmt == 0) wv = ((device const float*)a.W)[wi];
          else if (a.w_fmt == 1) wv = f16_to_f32(((device const ushort*)a.W)[wi]);
          else wv = bf16_to_f32(((device const ushort*)a.W)[wi]);
        }
        sW[lr * 16 + lc + j] = wv;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int ks = 0; ks < 16; ks += 8) {
        simdgroup_float8x8 fa0, fa1;
        simdgroup_load(fa0, sX + (wm + 0) * 16 + ks, 16, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + (wm + 8) * 16 + ks, 16, ulong2(0, 0), false);
        for (int in = 0; in < 4; ++in) {
          simdgroup_float8x8 fb;
          simdgroup_load(fb, sW + (wn + in * 8) * 16 + ks, 16, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][in], fa0, fb, acc[0][in]);
          simdgroup_multiply_accumulate(acc[1][in], fa1, fb, acc[1][in]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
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

// Batched multi-slot W-token speculative verify GDP step.
// Keeps S[8][4] in registers across w=0..W-1, writes FP32 snapshots w=0..W-2 to
// trace_conv/trace_ssm, and commits w=W-1 to live conv_state/ssm_state.
// Grid: (n_heads=24, B, 1), Block: 256.
struct NcmGdpStepSlotsVerifyArgs {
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
  device float*       trace_conv;
  device float*       trace_ssm;
  device float*       out;
  device char*        out_qs;
  device float*       out_qd;
  int                 B;
  int                 W;
  int                 n_heads;
  int                 num_householder;
  int                 has_decay_min;
  float               decay_min;
  float               rms_eps;
};

kernel void k_ncm_gdp_step_slots_verify(
    constant NcmGdpStepSlotsVerifyArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int h = int(tgid.x);
  const int b = int(tgid.y);
  if (h >= a.n_heads || b >= a.B || a.W < 1) return;

  constexpr int kDk = 128;
  constexpr int kDv = 64;
  const int q_dim = a.n_heads * kDk;
  const int k_dim = a.num_householder * a.n_heads * kDk;
  const int v_dim = a.num_householder * a.n_heads * kDv;
  const int total_conv = q_dim + k_dim + v_dim;
  const ulong ssm_layer_elems = ulong(a.n_heads) * ulong(kDv * kDk);
  const ulong conv_layer_elems = 3ul * ulong(total_conv);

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

  const float q_scale = rsqrt(float(kDk));
  const float bias_h = a.dt_bias ? a.dt_bias[h] : 0.0f;
  const float o_nw = (int(tid) < kDv) ? a.o_norm_w[h * kDv + int(tid)] : 0.0f;
  const int q_ch = h * kDk + int(tid);
  const int wm1 = a.W - 1;

  for (int w = 0; w < a.W; ++w) {
    const int row = b * a.W + w;
    if (int(tid) < kDk) {
      const float xq = a.Q_in[ulong(row) * ulong(q_dim) + ulong(q_ch)];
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
        const float xk = a.K_in[ulong(row) * ulong(k_dim) + ulong(k_off)];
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
        const float xv = a.V_in[ulong(row) * ulong(v_dim) + ulong(v_off)];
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

    float log_g = a.ssm_a[h] * ncm_softplus(a.decay_in[ulong(row) * ulong(a.n_heads) + ulong(h)] + bias_h);
    if (a.has_decay_min && log_g < a.decay_min) log_g = a.decay_min;
    const float g_decay = exp(log_g);
    for (int r = 0; r < 8; ++r) {
      for (int j = 0; j < 4; ++j) S[r][j] *= g_decay;
    }

    for (int u = 0; u < a.num_householder; ++u) {
      const float beta_u = ncm_sigmoid(
          a.beta_in[ulong(row) * ulong(a.num_householder * a.n_heads) + ulong(u * a.n_heads + h)]);
      const float k0 = s_k[u][lane * 4u + 0u];
      const float k1 = s_k[u][lane * 4u + 1u];
      const float k2 = s_k[u][lane * 4u + 2u];
      const float k3 = s_k[u][lane * 4u + 3u];
      for (int r = 0; r < 8; ++r) {
        const float sk = simd_sum(fma(S[r][0], k0, fma(S[r][1], k1, fma(S[r][2], k2, S[r][3] * k3))));
        const float dr = beta_u * (s_v[u][int(sg) * 8 + r] - sk);
        S[r][0] = fma(dr, k0, S[r][0]); S[r][1] = fma(dr, k1, S[r][1]);
        S[r][2] = fma(dr, k2, S[r][2]); S[r][3] = fma(dr, k3, S[r][3]);
      }
    }

    if (w < wm1) {
      const ulong snap_idx = ulong(b) * ulong(wm1) + ulong(w);
      if (a.trace_ssm) {
        device ushort4* ts_base =
            (device ushort4*)((device ushort*)a.trace_ssm + snap_idx * ssm_layer_elems + ulong(h) * ulong(kDv * kDk));
        for (int r = 0; r < 8; ++r) {
          const int v_idx = int(sg) * 8 + r;
          const uint4 u = as_type<uint4>(float4(S[r][0], S[r][1], S[r][2], S[r][3]));
          const uint4 rne = (u + uint4(0x7FFFu) + ((u >> 16u) & uint4(1u))) >> 16u;
          ts_base[(v_idx * kDk + int(lane) * 4) >> 2] = ushort4(rne);
        }
      }
      if (a.trace_conv) {
        device float* tc = a.trace_conv + snap_idx * conv_layer_elems;
        if (int(tid) < kDk) {
          tc[0 * total_conv + q_ch] = conv_state[0 * total_conv + q_ch];
          tc[1 * total_conv + q_ch] = conv_state[1 * total_conv + q_ch];
          tc[2 * total_conv + q_ch] = conv_state[2 * total_conv + q_ch];
          for (int u = 0; u < a.num_householder; ++u) {
            const int c_ch = q_dim + (u * a.n_heads + h) * kDk + int(tid);
            tc[0 * total_conv + c_ch] = conv_state[0 * total_conv + c_ch];
            tc[1 * total_conv + c_ch] = conv_state[1 * total_conv + c_ch];
            tc[2 * total_conv + c_ch] = conv_state[2 * total_conv + c_ch];
          }
        } else if (int(tid) < 128 + kDv) {
          const int vi = int(tid) - 128;
          for (int u = 0; u < a.num_householder; ++u) {
            const int c_ch = q_dim + k_dim + (u * a.n_heads + h) * kDv + vi;
            tc[0 * total_conv + c_ch] = conv_state[0 * total_conv + c_ch];
            tc[1 * total_conv + c_ch] = conv_state[1 * total_conv + c_ch];
            tc[2 * total_conv + c_ch] = conv_state[2 * total_conv + c_ch];
          }
        }
      }
    }

    const float q0 = s_q[lane * 4u + 0u];
    const float q1 = s_q[lane * 4u + 1u];
    const float q2 = s_q[lane * 4u + 2u];
    const float q3 = s_q[lane * 4u + 3u];
    float wave_ss = 0.0f;
    for (int r = 0; r < 8; ++r) {
      const float ov = simd_sum(fma(S[r][0], q0, fma(S[r][1], q1, fma(S[r][2], q2, S[r][3] * q3))));
      if (lane == 0u) {
        const int vi = int(sg) * 8 + r;
        const float gv = a.gate_in[ulong(row) * ulong(a.n_heads * kDv) + ulong(h * kDv + vi)];
        const float og = ov * ncm_silu(gv);
        s_og[vi] = og;
        wave_ss = fma(og, og, wave_ss);
      }
    }
    if (lane == 0u) s_norm_ss[sg] = wave_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(tid) < kDv) {
      float tot = 0.0f;
      for (int sgi = 0; sgi < 8; ++sgi) tot += s_norm_ss[sgi];
      const float inv_rms = rsqrt(tot / float(kDv) + a.rms_eps);
      const int ch = h * kDv + int(tid);
      const float val = s_og[tid] * inv_rms * o_nw;
      a.out[ulong(row) * ulong(a.n_heads * kDv) + ulong(ch)] = val;
      if (a.out_qs) {
        const int blk = h * 2 + int(sg);
        const int nblk_out = a.n_heads * 2;
        ncm_quant_block32(val, lane,
            a.out_qs + ulong(row) * ulong(a.n_heads * kDv) + ulong(blk << 5),
            a.out_qd + ulong(row) * ulong(nblk_out) + ulong(blk));
      }
    }
    if (w + 1 < a.W) threadgroup_barrier(mem_flags::mem_threadgroup);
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
// 10b. Tree-Verify & Read-Only Draft Block GDP (SoloSpec / Tree Decode).
// ---------------------------------------------------------------------------

struct NcmGdpTreeOrDraftArgs {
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
  device const float* conv_state;
  device const float* ssm_state;
  device const int*   parent_idx;  // nullptr for draft_block
  device float*       out_f32;
  device char*        out_qs;
  device float*       out_qd;
  device float*       ssm_trace;   // nullptr for draft_block
  device float*       conv_trace;  // nullptr for draft_block
  int                 M;
  int                 n_heads;
  int                 num_householder;
  int                 has_decay_min;
  float               decay_min;
  float               rms_eps;
};

inline void ncm_gdp_load_state_from(
    int trace_idx, int h, int tid, uint lane, uint sg,
    int n_heads, int num_householder, int total_conv, int q_dim, int k_dim, int v_base_tg,
    device const float* ssm_state, device const float* conv_state,
    device const float* ssm_trace, device const float* conv_trace,
    thread float S[8][4], threadgroup float s_ch[3][896]) {
  const int kDk = 128;
  const int kDv = 64;
  const int q_ch = h * kDk + tid;
  device const float* s_src = (trace_idx < 0)
      ? (ssm_state + ulong(h) * ulong(kDv * kDk))
      : (ssm_trace + (ulong(trace_idx) * ulong(n_heads) + ulong(h)) * ulong(kDv * kDk));
  device const float* c_src = (trace_idx < 0)
      ? conv_state
      : (conv_trace + ulong(trace_idx) * ulong(3 * total_conv));

  for (int r = 0; r < 8; ++r) {
    const int v_idx = int(sg) * 8 + r;
    const float4 v4 = *((device const float4*)(s_src + v_idx * kDk + int(lane) * 4));
    S[r][0] = v4.x; S[r][1] = v4.y; S[r][2] = v4.z; S[r][3] = v4.w;
  }
  if (tid < kDk) {
    s_ch[0][tid] = c_src[0 * total_conv + q_ch];
    s_ch[1][tid] = c_src[1 * total_conv + q_ch];
    s_ch[2][tid] = c_src[2 * total_conv + q_ch];
    for (int u = 0; u < num_householder; ++u) {
      const int c_ch = q_dim + (u * n_heads + h) * kDk + tid;
      const int lc = kDk + u * kDk + tid;
      s_ch[0][lc] = c_src[0 * total_conv + c_ch];
      s_ch[1][lc] = c_src[1 * total_conv + c_ch];
      s_ch[2][lc] = c_src[2 * total_conv + c_ch];
    }
  } else if (tid < 128 + kDv) {
    const int vi = tid - 128;
    for (int u = 0; u < num_householder; ++u) {
      const int c_ch = q_dim + k_dim + (u * n_heads + h) * kDv + vi;
      const int lc = v_base_tg + u * kDv + vi;
      s_ch[0][lc] = c_src[0 * total_conv + c_ch];
      s_ch[1][lc] = c_src[1 * total_conv + c_ch];
      s_ch[2][lc] = c_src[2 * total_conv + c_ch];
    }
  }
}

struct NcmGdpTreeSmem {
  float ch[3][896];
  float q[128];
  float k[kNcmGdpMaxHouseholder][128];
  float v[kNcmGdpMaxHouseholder][64];
  float og[64];
  float norm_ss[8];
};

inline void ncm_gdp_ro_or_tree_impl(
    constant NcmGdpTreeOrDraftArgs& a, threadgroup NcmGdpTreeSmem& smem,
    uint3 tgid, uint tid, uint lane, uint sg) {
  const int h = int(tgid.x);
  if (h >= a.n_heads) return;

  const int kDk = 128;
  const int kDv = 64;
  const int q_dim = a.n_heads * kDk;
  const int k_dim = a.num_householder * a.n_heads * kDk;
  const int v_dim = a.num_householder * a.n_heads * kDv;
  const int total_conv = q_dim + k_dim + v_dim;
  const int v_base_tg = kDk + a.num_householder * kDk;
  const int q_ch = h * kDk + int(tid);

  float S[8][4];
  threadgroup float (&s_ch)[3][896] = smem.ch;
  threadgroup float (&s_q)[128] = smem.q;
  threadgroup float (&s_k)[kNcmGdpMaxHouseholder][128] = smem.k;
  threadgroup float (&s_v)[kNcmGdpMaxHouseholder][64] = smem.v;
  threadgroup float (&s_og)[64] = smem.og;
  threadgroup float (&s_norm_ss)[8] = smem.norm_ss;

  ncm_gdp_load_state_from(
      -1, h, int(tid), lane, sg, a.n_heads, a.num_householder, total_conv,
      q_dim, k_dim, v_base_tg, a.ssm_state, a.conv_state, a.ssm_trace, a.conv_trace,
      S, s_ch);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float a_h = a.ssm_a[h];
  const float bias_h = a.dt_bias ? a.dt_bias[h] : 0.0f;
  const float q_scale = rsqrt(float(kDk));
  const float o_nw = (int(tid) < kDv) ? a.o_norm_w[h * kDv + int(tid)] : 0.0f;

  for (int m = 0; m < a.M; ++m) {
    if (a.parent_idx != nullptr && m > 0) {
      const int p = a.parent_idx[m];
      if (p != m - 1) {
        ncm_gdp_load_state_from(
            p, h, int(tid), lane, sg, a.n_heads, a.num_householder, total_conv,
            q_dim, k_dim, v_base_tg, a.ssm_state, a.conv_state, a.ssm_trace, a.conv_trace,
            S, s_ch);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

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
        const float sk = simd_sum(fma(S[r][0], k0, fma(S[r][1], k1, fma(S[r][2], k2, S[r][3] * k3))));
        const float dr = beta_u * (s_v[u][int(sg) * 8 + r] - sk);
        S[r][0] = fma(dr, k0, S[r][0]);
        S[r][1] = fma(dr, k1, S[r][1]);
        S[r][2] = fma(dr, k2, S[r][2]);
        S[r][3] = fma(dr, k3, S[r][3]);
      }
    }

    if (a.ssm_trace != nullptr) {
      device float* st_dst = a.ssm_trace + (ulong(m) * ulong(a.n_heads) + ulong(h)) * ulong(kDv * kDk);
      for (int r = 0; r < 8; ++r) {
        const int v_idx = int(sg) * 8 + r;
        *((device float4*)(st_dst + v_idx * kDk + int(lane) * 4)) =
            float4(S[r][0], S[r][1], S[r][2], S[r][3]);
      }
    }
    if (a.conv_trace != nullptr) {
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
      const float ov = simd_sum(fma(S[r][0], q0, fma(S[r][1], q1, fma(S[r][2], q2, S[r][3] * q3))));
      if (lane == 0u) {
        const ulong gb = ulong(m) * ulong(a.n_heads * kDv) + ulong(h * kDv + int(sg) * 8 + r);
        const float og = ov * ncm_silu(a.gate_in[gb]);
        s_og[int(sg) * 8 + r] = og;
        wave_ss = fma(og, og, wave_ss);
      }
    }
    if (lane == 0u) s_norm_ss[sg] = wave_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(tid) < kDv) {
      float tot = 0.0f;
      for (int w = 0; w < 8; ++w) tot += s_norm_ss[w];
      const float inv_rms = rsqrt(tot * (1.0f / float(kDv)) + a.rms_eps);
      const int ch = h * kDv + int(tid);
      const float val = s_og[tid] * inv_rms * o_nw;
      const int inner = a.n_heads * kDv;
      a.out_f32[ulong(m) * ulong(inner) + ulong(ch)] = val;
      if (a.out_qs != nullptr) {
        const int blk = h * 2 + int(sg);
        const int nblk = a.n_heads * 2;
        ncm_quant_block32(val, lane,
            a.out_qs + ulong(m) * ulong(inner) + ulong(blk << 5),
            a.out_qd ? (a.out_qd + ulong(m) * ulong(nblk) + ulong(blk)) : nullptr);
      }
    }
    if (m + 1 < a.M) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void k_ncm_gdp_tree_step(
    constant NcmGdpTreeOrDraftArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcmGdpTreeSmem smem;
  ncm_gdp_ro_or_tree_impl(a, smem, tgid, tid, lane, sg);
}

kernel void k_ncm_gdp_draft_block(
    constant NcmGdpTreeOrDraftArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcmGdpTreeSmem smem;
  ncm_gdp_ro_or_tree_impl(a, smem, tgid, tid, lane, sg);
}

// ---------------------------------------------------------------------------
// 11. LayerNorm, TurboQuant FWHT-128 Rotations & Paged MQA-256 KV Write (FP16 & TQ4).
// ---------------------------------------------------------------------------

struct NcmQFtwh256Args {
  device const float* Q_in;
  device float*       Q_out;
  int                 M;
  int                 n_heads;
  int                 inverse;
};

// Grid: (n_heads, M, 1), Block: 64 (2 simdgroups = 2x128 sub-blocks).
kernel void k_ncm_q_fwht256(
    constant NcmQFtwh256Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int h = int(tgid.x);
  const int m = int(tgid.y);
  if (h >= a.n_heads || m >= a.M) return;
  const ulong off = (ulong(m) * ulong(a.n_heads) + ulong(h)) * 256ul + ulong(sg) * 128ul + ulong(lane) * 4ul;
  float4 v = *((device const float4*)(a.Q_in + off));
  tq_fwht128_simd32(v, lane, a.inverse != 0, sg ? kTqFwhtSb1Salt : 0u);
  *((device float4*)(a.Q_out + off)) = v;
}

struct NcmQIdxFwht128Args {
  device const float* Q_idx_in;
  device float*       Q_idx_out;
  int                 M;
  int                 n_idx_heads;
};

// Grid: (M, 1, 1), Block: 128 (4 simdgroups).
kernel void k_ncm_q_idx_fwht128(
    constant NcmQIdxFwht128Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  for (int h = int(sg); h < a.n_idx_heads; h += 4) {
    const ulong off = (ulong(m) * ulong(a.n_idx_heads) + ulong(h)) * 128ul + ulong(lane) * 4ul;
    float4 v = *((device const float4*)(a.Q_idx_in + off));
    tq_fwht128_simd32(v, lane, false);
    *((device float4*)(a.Q_idx_out + off)) = v;
  }
}

struct NcmLayerNormArgs {
  device const float* X;
  device const float* w;
  device const float* b;
  device float*       out_f32;
  device const ulong* chunk_ptrs;
  int                 dsa_idx_k_idx;
  ulong               idx_base_off;
  ulong               idx_half_bytes;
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

  device half* dst_k = (a.chunk_ptrs != nullptr && a.dsa_idx_k_idx >= 0)
      ? ncm_paged_idx_k_ptr_ex(a.chunk_ptrs, a.dsa_idx_k_idx, a.idx_base_off, a.idx_half_bytes,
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
  device const int*   stop_flag;
};

kernel void k_ncm_mqa256_kv_write(
    constant NcmMqaKvWriteArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  if (a.stop_flag != nullptr && a.stop_flag[0] != 0) return;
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

// TQ4 K & V write (144 B/row). Grid: (M, 1, 1), Block: 128 (4 simdgroups).
kernel void k_ncm_mqa256_kv_write_tq4(
    constant NcmMqaKvWriteArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  if (a.stop_flag != nullptr && a.stop_flag[0] != 0) return;
  const int m = int(tgid.x);
  if (m >= a.M) return;
  const bool is_k = (sg < 2u);
  const int sb = int(sg & 1u);
  const int t = a.pos_start + m;
  device const float* src = (is_k ? a.K_in : a.V_in) + ulong(m) * 256ul + ulong(sb) * 128ul + ulong(lane) * 4ul;
  float4 u = *((device const float4*)src);
  tq_fwht128_simd32(u, lane, false, sb ? kTqFwhtSb1Salt : 0u);
  ushort pk = 0u, sc = 0u;
  ncm_quant_tq4_simd32(u, is_k, pk, sc);
  device uchar* dst = is_k
      ? ncm_paged_k_ptr_tq4(a.chunk_ptrs, a.dsa_idx, a.layer_stride, a.chunk_shift, a.chunk_mask, t)
      : ncm_paged_v_ptr_tq4(a.chunk_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes, a.chunk_shift, a.chunk_mask, t);
  ((device ushort*)dst)[sb * 32 + int(lane)] = pk;
  if (lane == 0u) ((device ushort*)(dst + 128))[sb] = sc;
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

// Multi-slot TQ4 K & V write (144 B/row). Grid: (B, 1, 1), Block: 128 (4 simdgroups).
kernel void k_ncm_mqa256_kv_write_slots_tq4(
    constant NcmMqaKvWriteSlotsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int b = int(tgid.x);
  if (b >= a.B) return;
  const bool is_k = (sg < 2u);
  const int sb = int(sg & 1u);
  device const ulong* c_ptrs = (device const ulong*)a.slot_chunk_ptrs[b];
  const int t = a.pos_arr[b];
  device const float* src = (is_k ? a.K_in : a.V_in) + ulong(b) * 256ul + ulong(sb) * 128ul + ulong(lane) * 4ul;
  float4 u = *((device const float4*)src);
  tq_fwht128_simd32(u, lane, false, sb ? kTqFwhtSb1Salt : 0u);
  ushort pk = 0u, sc = 0u;
  ncm_quant_tq4_simd32(u, is_k, pk, sc);
  device uchar* dst = is_k
      ? ncm_paged_k_ptr_tq4(c_ptrs, a.dsa_idx, a.layer_stride, a.chunk_shift, a.chunk_mask, t)
      : ncm_paged_v_ptr_tq4(c_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes, a.chunk_shift, a.chunk_mask, t);
  ((device ushort*)dst)[sb * 32 + int(lane)] = pk;
  if (lane == 0u) ((device ushort*)(dst + 128))[sb] = sc;
}

// Fused LayerNorm (dim=128) + FWHT-128 TQ4 idx_k write (80 B/row). Grid: (M, 1, 1), Block: 32.
kernel void k_ncm_idx_k_write_tq4(
    constant NcmLayerNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  const int d4 = int(lane) * 4;
  const float4 xv = (d4 < a.K)
      ? *((device const float4*)(a.X + ulong(m) * ulong(a.K) + ulong(d4)))
      : float4(0.0f);
  const float mean = simd_sum(xv.x + xv.y + xv.z + xv.w) / float(a.K);
  const float4 d = xv - mean;
  const float var = simd_sum(dot(d, d)) / float(a.K);
  const float inv = rsqrt(var + a.eps);
  const float4 wv = *((device const float4*)(a.w + d4));
  const float4 bv = a.b ? *((device const float4*)(a.b + d4)) : float4(0.0f);
  float4 y4 = fma(d * inv, wv, bv);
  if (a.out_f32 != nullptr && d4 < a.K) {
    *((device float4*)(a.out_f32 + ulong(m) * ulong(a.K) + ulong(d4))) = y4;
  }
  if (a.chunk_ptrs != nullptr && a.dsa_idx_k_idx >= 0) {
    tq_fwht128_simd32(y4, lane, false);
    ushort pk = 0u, sc = 0u;
    ncm_quant_tq4_simd32(y4, true, pk, sc);
    device uchar* dst = ncm_paged_idx_k_ptr_tq4(
        a.chunk_ptrs, a.dsa_idx_k_idx, a.idx_base_off, a.idx_half_bytes,
        a.chunk_shift, a.chunk_mask, a.pos_start + m);
    ((device ushort*)dst)[lane] = pk;
    if (lane == 0u) *(device ushort*)(dst + 64) = sc;
  }
}

struct NcmIdxKWriteSlotsArgs {
  device const float* X;
  device const float* w;
  device const float* b_vec;
  device const ulong* slot_chunk_ptrs;
  device const int*   pos_arr;
  int                 dsa_idx_k_idx;
  ulong               idx_base_off;
  ulong               idx_half_bytes;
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
  // Separate mean and variance simdgroup scratch avoids an intra-TG WAR race
  // when simdgroups with tid >= K skip the variance loop and overwrite sw[sg]
  // before active simdgroups finish summing mean.
  threadgroup float sw_mean[8];
  threadgroup float sw_var[8];
  float sum = 0.0f;
  for (int i = int(tid); i < a.K; i += 256) sum += xr[i];
  sum = simd_sum(sum);
  if (lane == 0u) sw_mean[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int ww = 0; ww < 8; ++ww) tot += sw_mean[ww];
  const float mean = tot / float(a.K);
  float var = 0.0f;
  for (int i = int(tid); i < a.K; i += 256) {
    const float d = xr[i] - mean;
    var = fma(d, d, var);
  }
  var = simd_sum(var);
  if (lane == 0u) sw_var[sg] = var;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tot = 0.0f;
  for (int ww = 0; ww < 8; ++ww) tot += sw_var[ww];
  const float inv = rsqrt(tot / float(a.K) + a.eps);

  device const ulong* c_ptrs = (device const ulong*)a.slot_chunk_ptrs[row];
  device half* dst = ncm_paged_idx_k_ptr_ex(
      c_ptrs, a.dsa_idx_k_idx, a.idx_base_off, a.idx_half_bytes,
      a.chunk_shift, a.chunk_mask, a.pos_arr[row]);
  for (int i = int(tid); i < a.K; i += 256) {
    const float bv = a.b_vec ? a.b_vec[i] : 0.0f;
    dst[i] = half((xr[i] - mean) * inv * a.w[i] + bv);
  }
}

// Multi-slot LayerNorm + FWHT-128 TQ4 idx_k write (80 B/row). Grid: (B, 1, 1), Block: 32.
kernel void k_ncm_idx_k_write_slots_tq4(
    constant NcmIdxKWriteSlotsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int row = int(tgid.x);
  if (row >= a.B) return;
  const int d4 = int(lane) * 4;
  const float4 xv = (d4 < a.K)
      ? *((device const float4*)(a.X + ulong(row) * ulong(a.K) + ulong(d4)))
      : float4(0.0f);
  const float mean = simd_sum(xv.x + xv.y + xv.z + xv.w) / float(a.K);
  const float4 d = xv - mean;
  const float var = simd_sum(dot(d, d)) / float(a.K);
  const float inv = rsqrt(var + a.eps);
  const float4 wv = *((device const float4*)(a.w + d4));
  const float4 bv = a.b_vec ? *((device const float4*)(a.b_vec + d4)) : float4(0.0f);
  float4 y4 = fma(d * inv, wv, bv);
  tq_fwht128_simd32(y4, lane, false);
  ushort pk = 0u, sc = 0u;
  ncm_quant_tq4_simd32(y4, true, pk, sc);
  device const ulong* c_ptrs = (device const ulong*)a.slot_chunk_ptrs[row];
  device uchar* dst = ncm_paged_idx_k_ptr_tq4(
      c_ptrs, a.dsa_idx_k_idx, a.idx_base_off, a.idx_half_bytes,
      a.chunk_shift, a.chunk_mask, a.pos_arr[row]);
  ((device ushort*)dst)[lane] = pk;
  if (lane == 0u) *(device ushort*)(dst + 64) = sc;
}

// ---------------------------------------------------------------------------
// 12. Paged DSA 4-Head Lightning Indexer Scoring (FP16 & TQ4, tree-aware) & Radix Top-K
// ---------------------------------------------------------------------------

struct NcmDsaScoresTileArgs {
  device const float* Q_idx;
  device const float* W_idx;
  device const ulong* chunk_ptrs;
  device float*       scores_out;
  device const uint*  ancestry_mask;
  int                 dsa_idx_k_idx;
  ulong               idx_base_off;
  ulong               idx_half_bytes;
  int                 chunk_shift;
  int                 chunk_mask;
  int                 M;
  int                 pos_start;
  int                 tree_base_pos;
  int                 kv_stride;
  float               w_scale;
  int                 n_groups;
};

struct NcmDsaTileSmem {
  float sq[8][4][128];
  float sw[8][4];
};

template <bool kTq4>
inline void ncm_dsa_scores_tile_body(
    constant NcmDsaScoresTileArgs& a, threadgroup NcmDsaTileSmem& smem,
    uint3 tgid, uint tid, uint lane, uint sg) {
  const int m0 = int(tgid.y) * 8;
  const int bm = min(8, a.M - m0);
  if (bm <= 0) return;

  threadgroup float (&sq)[8][4][128] = smem.sq;  // 16 KiB
  threadgroup float (&sw)[8][4] = smem.sw;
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
    float k0, k1, k2, k3;
    float alpha = 1.0f;
    if (kTq4) {
      device const uchar* kp = ncm_paged_idx_k_ptr_tq4(
          a.chunk_ptrs, a.dsa_idx_k_idx, a.idx_base_off, a.idx_half_bytes,
          a.chunk_shift, a.chunk_mask, t);
      const ushort pk = ((device const ushort*)kp)[lane];
      alpha = f16_to_f32(*(device const ushort*)(kp + 64));
      k0 = tq_tq4_centroid(pk & 15u);
      k1 = tq_tq4_centroid((pk >> 4u) & 15u);
      k2 = tq_tq4_centroid((pk >> 8u) & 15u);
      k3 = tq_tq4_centroid((pk >> 12u) & 15u);
    } else {
      device const half* kp = ncm_paged_idx_k_ptr_ex(
          a.chunk_ptrs, a.dsa_idx_k_idx, a.idx_base_off, a.idx_half_bytes,
          a.chunk_shift, a.chunk_mask, t) + lane * 4u;
      k0 = float(kp[0]); k1 = float(kp[1]); k2 = float(kp[2]); k3 = float(kp[3]);
    }
    for (int lr = 0; lr < bm; ++lr) {
      const int max_t = a.pos_start + m0 + lr + 1;
      if (!ncm_tree_allowed(t, max_t, m0 + lr, a.ancestry_mask, a.tree_base_pos)) {
        if (lane == 0u) a.scores_out[ulong(m0 + lr) * ulong(a.kv_stride) + ulong(t)] = -1e30f;
        continue;
      }
      float total = 0.0f;
      for (int h = 0; h < 4; ++h) {
        float d = fma(sq[lr][h][lane * 4u + 0u], k0,
                  fma(sq[lr][h][lane * 4u + 1u], k1,
                  fma(sq[lr][h][lane * 4u + 2u], k2, sq[lr][h][lane * 4u + 3u] * k3)));
        d = simd_sum(d) * alpha;
        total = fma(sw[lr][h], max(0.0f, d), total);
      }
      if (lane == 0u) a.scores_out[ulong(m0 + lr) * ulong(a.kv_stride) + ulong(t)] = total;
    }
  }
}

kernel void k_ncm_dsa_indexer_scores_tile(
    constant NcmDsaScoresTileArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcmDsaTileSmem smem;
  ncm_dsa_scores_tile_body<false>(a, smem, tgid, tid, lane, sg);
}

kernel void k_ncm_dsa_indexer_scores_tile_tq4(
    constant NcmDsaScoresTileArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcmDsaTileSmem smem;
  ncm_dsa_scores_tile_body<true>(a, smem, tgid, tid, lane, sg);
}

struct NcmDsaScoresSlotsArgs {
  device const float* Q_idx;
  device const float* W_idx;
  device const ulong* slot_chunk_ptrs;
  device const int*   pos_arr;
  device const int*   sparse_slots;
  device float*       scores_out;
  int                 dsa_idx_k_idx;
  ulong               idx_base_off;
  ulong               idx_half_bytes;
  int                 chunk_shift;
  int                 chunk_mask;
  int                 n_sparse;
  int                 kv_stride;
  float               w_scale;
  int                 n_groups;
};

struct NcmDsaSlotsSmem {
  float sq[4][128];
  float sw[4];
};

template <bool kTq4>
inline void ncm_dsa_scores_slots_body(
    constant NcmDsaScoresSlotsArgs& a, threadgroup NcmDsaSlotsSmem& smem,
    uint3 tgid, uint tid, uint lane, uint sg) {
  const int sr = int(tgid.y);
  if (sr >= a.n_sparse) return;
  const int b = a.sparse_slots[sr];
  const int seq_len = a.pos_arr[b] + 1;
  device const ulong* c_ptrs = (device const ulong*)a.slot_chunk_ptrs[b];

  threadgroup float (&sq)[4][128] = smem.sq;
  threadgroup float (&sw)[4] = smem.sw;
  if (int(tid) < 4) sw[tid] = a.W_idx[b * 4 + int(tid)] * a.w_scale;
  for (int i = int(tid); i < 512; i += 256) {
    sq[i >> 7][i & 127] = a.Q_idx[ulong(b) * 512ul + ulong(i)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int stride_t = a.n_groups * 8;
  device float* out_row = a.scores_out + ulong(sr) * ulong(a.kv_stride);
  for (int t = int(tgid.x) * 8 + int(sg); t < seq_len; t += stride_t) {
    float k0, k1, k2, k3;
    float alpha = 1.0f;
    if (kTq4) {
      device const uchar* kp = ncm_paged_idx_k_ptr_tq4(
          c_ptrs, a.dsa_idx_k_idx, a.idx_base_off, a.idx_half_bytes,
          a.chunk_shift, a.chunk_mask, t);
      const ushort pk = ((device const ushort*)kp)[lane];
      alpha = f16_to_f32(*(device const ushort*)(kp + 64));
      k0 = tq_tq4_centroid(pk & 15u);
      k1 = tq_tq4_centroid((pk >> 4u) & 15u);
      k2 = tq_tq4_centroid((pk >> 8u) & 15u);
      k3 = tq_tq4_centroid((pk >> 12u) & 15u);
    } else {
      device const half* kp = ncm_paged_idx_k_ptr_ex(
          c_ptrs, a.dsa_idx_k_idx, a.idx_base_off, a.idx_half_bytes,
          a.chunk_shift, a.chunk_mask, t) + lane * 4u;
      k0 = float(kp[0]); k1 = float(kp[1]); k2 = float(kp[2]); k3 = float(kp[3]);
    }
    float total = 0.0f;
    for (int h = 0; h < 4; ++h) {
      float d = fma(sq[h][lane * 4u + 0u], k0,
                fma(sq[h][lane * 4u + 1u], k1,
                fma(sq[h][lane * 4u + 2u], k2, sq[h][lane * 4u + 3u] * k3)));
      d = simd_sum(d) * alpha;
      total = fma(sw[h], max(0.0f, d), total);
    }
    if (lane == 0u) out_row[t] = total;
  }
}

kernel void k_ncm_dsa_indexer_scores_slots(
    constant NcmDsaScoresSlotsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcmDsaSlotsSmem smem;
  ncm_dsa_scores_slots_body<false>(a, smem, tgid, tid, lane, sg);
}

kernel void k_ncm_dsa_indexer_scores_slots_tq4(
    constant NcmDsaScoresSlotsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcmDsaSlotsSmem smem;
  ncm_dsa_scores_slots_body<true>(a, smem, tgid, tid, lane, sg);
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
// 13. Paged 16-Head NoPE Sparse/Full MQA-256 Attention (FP16 & TQ4, FlashDecoding Split-K, FA2).
//     16x KV reuse across all query heads! Total TG SRAM = 29,696 B (<= 32 KiB!).
//     Supports arbitrary mixed context lengths, MTP sliding window, sparse top-K, and tree masks.
// ---------------------------------------------------------------------------

struct NcmMqaAttnArgs {
  device const float* Q_in;
  device const ulong* chunk_ptrs;
  device const int*   topk_idx;      // optional [M, topk]
  device float*       out;
  device const uint*  ancestry_mask; // optional [M] tree ancestry mask
  device float*       part_m;        // Split-K partials [n_rows, n_splits, n_heads]
  device float*       part_l;        // Split-K partials [n_rows, n_splits, n_heads]
  device float*       part_o;        // Split-K partials [n_rows, n_splits, n_heads, 256]
  int                 dsa_idx;
  ulong               layer_stride;
  ulong               kv_half_bytes;
  int                 chunk_shift;
  int                 chunk_mask;
  int                 M;
  int                 n_heads;
  int                 pos_start;
  int                 win_start;     // 0 for trunk; sliding-window base for MTP
  int                 tree_base_pos;
  int                 topk;
  int                 n_splits;
};

struct NcmMqaSlotsAttnArgs {
  device const float* Q_in;
  device const ulong* slot_chunk_ptrs;
  device const int*   pos_arr;
  device const int*   win_start_arr; // optional per-slot sliding-window base (nullptr -> 0)
  device const int*   topk_idx;
  device const int*   topk_row_arr;
  device float*       out;
  device float*       part_m;
  device float*       part_l;
  device float*       part_o;
  int                 dsa_idx;
  ulong               layer_stride;
  ulong               kv_half_bytes;
  int                 chunk_shift;
  int                 chunk_mask;
  int                 B;
  int                 n_heads;
  int                 topk;
  int                 n_splits;
};

inline void ncm_load_kv_tile_256_fp16(
    device const ulong* chunk_ptrs, int dsa_idx, ulong layer_stride, ulong kv_half_bytes,
    int chunk_shift, int chunk_mask, bool is_v,
    uint tid, threadgroup int* sT, threadgroup half* sKV_raw) {
  const int kv_r = int(tid >> 3u);       // 0..15
  const int kv_d = int((tid & 7u) << 5); // 0,32..224
  const int tk = sT[kv_r];
  threadgroup half* dst = sKV_raw + kv_r * 264 + kv_d;
  if (tk >= 0) {
    device const half* src = is_v
        ? (ncm_paged_v_ptr(chunk_ptrs, dsa_idx, layer_stride, kv_half_bytes, chunk_shift, chunk_mask, tk) + kv_d)
        : (ncm_paged_k_ptr(chunk_ptrs, dsa_idx, layer_stride, chunk_shift, chunk_mask, tk) + kv_d);
    for (int j = 0; j < 32; ++j) dst[j] = src[j];
  } else {
    for (int j = 0; j < 32; ++j) dst[j] = half(0.0f);
  }
}

inline void ncm_load_kv_tile_256_tq4(
    device const ulong* chunk_ptrs, int dsa_idx, ulong layer_stride, ulong kv_half_bytes,
    int chunk_shift, int chunk_mask, bool is_v,
    uint tid, threadgroup int* sT, threadgroup half* sKV_raw) {
  const int kv_r = int(tid >> 3u);     // 0..15
  const int chunk8 = int(tid & 7u);    // 0..7 -> 32 elems each (16 bytes TQ4)
  const int kv_d = chunk8 << 5;
  const int tk = sT[kv_r];
  threadgroup half* dst = sKV_raw + kv_r * 264 + kv_d;
  if (tk >= 0) {
    device const uchar* row = is_v
        ? ncm_paged_v_ptr_tq4(chunk_ptrs, dsa_idx, layer_stride, kv_half_bytes, chunk_shift, chunk_mask, tk)
        : ncm_paged_k_ptr_tq4(chunk_ptrs, dsa_idx, layer_stride, chunk_shift, chunk_mask, tk);
    const int sb = chunk8 >> 2;
    const int off16 = (chunk8 & 3) * 16;
    const uint4 pk4 = *((device const uint4*)(row + sb * 64 + off16));
    const float alpha = f16_to_f32(*(device const ushort*)(row + 128 + sb * 2));
    const uint words[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
    for (int u = 0; u < 4; ++u) {
      const uint w = words[u];
      for (int i = 0; i < 8; ++i) {
        dst[u * 8 + i] = half(tq_tq4_centroid((w >> uint(i * 4)) & 15u) * alpha);
      }
    }
  } else {
    for (int j = 0; j < 32; ++j) dst[j] = half(0.0f);
  }
}

template <bool kTq4, bool kFinalize>
inline void ncm_mqa256_attn_body(
    device const float* Q_row,
    device const ulong* chunk_ptrs,
    int dsa_idx, ulong layer_stride, ulong kv_half_bytes,
    int chunk_shift, int chunk_mask,
    device const int* idx_row,
    int seq_len, int win_start, int t_begin, int t_end, int n_heads,
    bool use_sparse, int row_m, device const uint* ancestry_mask, int tree_base_pos,
    device float* out_row,
    device float* part_m_row, device float* part_l_row, device float* part_o_row,
    uint tid, uint lane, uint sg,
    threadgroup half* sKV_raw,    // [16][264] = 8448 B
    threadgroup float* sO_raw,    // [16][256] = 16384 B
    threadgroup float* sS_raw,    // [4][16][16] = 4096 B
    threadgroup half* sP_raw,     // [16][16] = 512 B
    threadgroup float* sMax,      // [16]
    threadgroup float* sSum,      // [16]
    threadgroup float* sAlpha,    // [16]
    threadgroup int* sT) {        // [16]
  const int sg_d = int(sg) * 64;

  // Stage Q[16, 256] * 0.0625f into sKV temporarily, then load 2x8 simdgroup_half8x8 tiles.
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

  for (int t0 = t_begin; t0 < t_end; t0 += 16) {
    const int kv_cnt = min(16, t_end - t0);
    if (tid < 16u) {
      int t = -1;
      if (int(tid) < kv_cnt) {
        t = use_sparse ? idx_row[t0 + int(tid)] : (win_start + t0 + int(tid));
        if (t < win_start || !ncm_tree_allowed(t, seq_len, row_m, ancestry_mask, tree_base_pos)) {
          t = -1;
        }
      }
      sT[tid] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (kTq4) {
      ncm_load_kv_tile_256_tq4(chunk_ptrs, dsa_idx, layer_stride, kv_half_bytes,
                               chunk_shift, chunk_mask, false, tid, sT, sKV_raw);
    } else {
      ncm_load_kv_tile_256_fp16(chunk_ptrs, dsa_idx, layer_stride, kv_half_bytes,
                                chunk_shift, chunk_mask, false, tid, sT, sKV_raw);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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

    if (tid < 16u) {
      const int h = int(tid);
      float sc[16];
      float tmax = -1e30f;
      uint vmask = 0u;
      for (int j = 0; j < 16; ++j) {
        if (sT[j] >= 0) {
          const float v = sS_raw[0 * 256 + h * 16 + j] + sS_raw[1 * 256 + h * 16 + j] +
                          sS_raw[2 * 256 + h * 16 + j] + sS_raw[3 * 256 + h * 16 + j];
          sc[j] = v;
          tmax = max(tmax, v);
          vmask |= (1u << uint(j));
        } else {
          sc[j] = -1e30f;
        }
      }
      if (vmask != 0u) {
        const float old_m = sMax[h];
        const float new_m = max(old_m, tmax);
        const float al = exp(old_m - new_m);
        float psum = 0.0f;
        for (int j = 0; j < 16; ++j) {
          const float p = ((vmask >> uint(j)) & 1u) ? exp(sc[j] - new_m) : 0.0f;
          sP_raw[h * 16 + j] = half(p);
          psum += p;
        }
        sMax[h] = new_m;
        sSum[h] = fma(sSum[h], al, psum);
        sAlpha[h] = al;
      } else {
        for (int j = 0; j < 16; ++j) sP_raw[h * 16 + j] = half(0.0f);
        sAlpha[h] = 1.0f;
      }
    }

    if (kTq4) {
      ncm_load_kv_tile_256_tq4(chunk_ptrs, dsa_idx, layer_stride, kv_half_bytes,
                               chunk_shift, chunk_mask, true, tid, sT, sKV_raw);
    } else {
      ncm_load_kv_tile_256_fp16(chunk_ptrs, dsa_idx, layer_stride, kv_half_bytes,
                                chunk_shift, chunk_mask, true, tid, sT, sKV_raw);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
      for (int idx = int(lane); idx < 256; idx += 32) {
        const int h = idx >> 4;
        const int c = idx & 15;
        const ulong oi = ulong(h) * 256ul + ulong(d_base + c);
        sO_raw[oi] = fma(sO_raw[oi], sAlpha[h], sS_raw[int(sg) * 256 + idx]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (kFinalize) {
    if (kTq4) {
      for (int h = int(sg); h < n_heads; h += 4) {
        const float sm = sSum[h];
        const float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
        for (int sb = 0; sb < 2; ++sb) {
          const int off = h * 256 + sb * 128 + int(lane) * 4;
          float4 o4 = float4(sO_raw[off + 0], sO_raw[off + 1],
                             sO_raw[off + 2], sO_raw[off + 3]) * inv;
          tq_fwht128_simd32(o4, lane, true, sb ? kTqFwhtSb1Salt : 0u);
          *((device float4*)(out_row + off)) = o4;
        }
      }
    } else {
      for (int i = int(tid); i < n_heads * 256; i += 128) {
        const int h = i >> 8;
        const int d = i & 255;
        const float sm = sSum[h];
        const float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
        out_row[ulong(h) * 256ul + ulong(d)] = sO_raw[i] * inv;
      }
    }
  } else {
    if (int(tid) < n_heads) {
      part_m_row[tid] = sMax[tid];
      part_l_row[tid] = sSum[tid];
    }
    for (int i = int(tid); i < n_heads * 256; i += 128) {
      part_o_row[i] = sO_raw[i];
    }
  }
}

struct NcmMqaAttnSmem {
  half  sKV_raw[16 * 264];
  float sO_raw[16 * 256];
  float sS_raw[4 * 256];
  half  sP_raw[16 * 16];
  float sMax[16];
  float sSum[16];
  float sAlpha[16];
  int   sT[16];
};

template <bool kTq4>
inline void ncm_mqa256_attn_single_entry(
    constant NcmMqaAttnArgs& a, threadgroup NcmMqaAttnSmem& smem,
    uint3 tgid, uint tid, uint lane, uint sg) {
  const int m = int(tgid.x);
  if (m >= a.M) return;
  const int seq_len = a.pos_start + m + 1;
  const int avail = max(0, seq_len - a.win_start);
  const bool use_sparse = (a.topk_idx != nullptr && avail > a.topk);
  const int n_attend = use_sparse ? a.topk : avail;
  device const int* idx_row = use_sparse ? (a.topk_idx + ulong(m) * ulong(a.topk)) : nullptr;

  ncm_mqa256_attn_body<kTq4, true>(
      a.Q_in + ulong(m) * ulong(a.n_heads) * 256ul,
      a.chunk_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes,
      a.chunk_shift, a.chunk_mask,
      idx_row, seq_len, a.win_start, 0, n_attend, a.n_heads,
      use_sparse, m, a.ancestry_mask, a.tree_base_pos,
      a.out + ulong(m) * ulong(a.n_heads) * 256ul,
      nullptr, nullptr, nullptr,
      tid, lane, sg, smem.sKV_raw, smem.sO_raw, smem.sS_raw, smem.sP_raw,
      smem.sMax, smem.sSum, smem.sAlpha, smem.sT);
}

kernel void k_ncm_mqa256_attn(
    constant NcmMqaAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcmMqaAttnSmem smem;
  ncm_mqa256_attn_single_entry<false>(a, smem, tgid, tid, lane, sg);
}

kernel void k_ncm_mqa256_attn_tq4(
    constant NcmMqaAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcmMqaAttnSmem smem;
  ncm_mqa256_attn_single_entry<true>(a, smem, tgid, tid, lane, sg);
}

template <bool kTq4>
inline void ncm_mqa256_slots_attn_entry(
    constant NcmMqaSlotsAttnArgs& a, threadgroup NcmMqaAttnSmem& smem,
    uint3 tgid, uint tid, uint lane, uint sg) {
  const int m = int(tgid.x);
  if (m >= a.B) return;
  device const ulong* c_ptrs = (device const ulong*)a.slot_chunk_ptrs[m];
  const int seq_len = a.pos_arr[m] + 1;
  const int win_start = (a.win_start_arr != nullptr) ? a.win_start_arr[m] : 0;
  const int avail = max(0, seq_len - win_start);
  const int trow = (a.topk_idx && a.topk_row_arr) ? a.topk_row_arr[m] : -1;
  const bool use_sparse = (trow >= 0 && avail > a.topk);
  const int n_attend = use_sparse ? a.topk : avail;
  device const int* idx_row = use_sparse ? (a.topk_idx + ulong(trow) * ulong(a.topk)) : nullptr;

  ncm_mqa256_attn_body<kTq4, true>(
      a.Q_in + ulong(m) * ulong(a.n_heads) * 256ul,
      c_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes,
      a.chunk_shift, a.chunk_mask,
      idx_row, seq_len, win_start, 0, n_attend, a.n_heads,
      use_sparse, m, nullptr, 0,
      a.out + ulong(m) * ulong(a.n_heads) * 256ul,
      nullptr, nullptr, nullptr,
      tid, lane, sg, smem.sKV_raw, smem.sO_raw, smem.sS_raw, smem.sP_raw,
      smem.sMax, smem.sSum, smem.sAlpha, smem.sT);
}

kernel void k_ncm_mqa256_slots_attn(
    constant NcmMqaSlotsAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcmMqaAttnSmem smem;
  ncm_mqa256_slots_attn_entry<false>(a, smem, tgid, tid, lane, sg);
}

kernel void k_ncm_mqa256_slots_attn_tq4(
    constant NcmMqaSlotsAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcmMqaAttnSmem smem;
  ncm_mqa256_slots_attn_entry<true>(a, smem, tgid, tid, lane, sg);
}

// FlashDecoding Split-K partials. Grid: (n_splits, M, 1), Block: 128.
template <bool kTq4>
inline void ncm_mqa256_flash_split_entry(
    constant NcmMqaAttnArgs& a, threadgroup NcmMqaAttnSmem& smem,
    uint3 tgid, uint tid, uint lane, uint sg) {
  const int sp = int(tgid.x);
  const int m = int(tgid.y);
  if (sp >= a.n_splits || m >= a.M) return;

  const int seq_len = a.pos_start + m + 1;
  const int avail = max(0, seq_len - a.win_start);
  const bool use_sparse = (a.topk_idx != nullptr && avail > a.topk);
  const int n_attend = use_sparse ? a.topk : avail;
  device const int* idx_row = use_sparse ? (a.topk_idx + ulong(m) * ulong(a.topk)) : nullptr;

  const int chunk = max(16, ((n_attend + a.n_splits - 1) / a.n_splits + 15) & ~15);
  const int t_begin = min(n_attend, sp * chunk);
  const int t_end = min(n_attend, t_begin + chunk);
  const ulong split_base = ulong(m) * ulong(a.n_splits) + ulong(sp);

  ncm_mqa256_attn_body<kTq4, false>(
      a.Q_in + ulong(m) * ulong(a.n_heads) * 256ul,
      a.chunk_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes,
      a.chunk_shift, a.chunk_mask,
      idx_row, seq_len, a.win_start, t_begin, t_end, a.n_heads,
      use_sparse, m, a.ancestry_mask, a.tree_base_pos,
      nullptr,
      a.part_m + split_base * ulong(a.n_heads),
      a.part_l + split_base * ulong(a.n_heads),
      a.part_o + split_base * ulong(a.n_heads) * 256ul,
      tid, lane, sg, smem.sKV_raw, smem.sO_raw, smem.sS_raw, smem.sP_raw,
      smem.sMax, smem.sSum, smem.sAlpha, smem.sT);
}

kernel void k_ncm_mqa256_flash_split(
    constant NcmMqaAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcmMqaAttnSmem smem;
  ncm_mqa256_flash_split_entry<false>(a, smem, tgid, tid, lane, sg);
}

kernel void k_ncm_mqa256_flash_split_tq4(
    constant NcmMqaAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcmMqaAttnSmem smem;
  ncm_mqa256_flash_split_entry<true>(a, smem, tgid, tid, lane, sg);
}

template <bool kTq4>
inline void ncm_mqa256_flash_split_slots_entry(
    constant NcmMqaSlotsAttnArgs& a, threadgroup NcmMqaAttnSmem& smem,
    uint3 tgid, uint tid, uint lane, uint sg) {
  const int sp = int(tgid.x);
  const int m = int(tgid.y);
  if (sp >= a.n_splits || m >= a.B) return;

  device const ulong* c_ptrs = (device const ulong*)a.slot_chunk_ptrs[m];
  const int seq_len = a.pos_arr[m] + 1;
  const int win_start = (a.win_start_arr != nullptr) ? a.win_start_arr[m] : 0;
  const int avail = max(0, seq_len - win_start);
  const int trow = (a.topk_idx && a.topk_row_arr) ? a.topk_row_arr[m] : -1;
  const bool use_sparse = (trow >= 0 && avail > a.topk);
  const int n_attend = use_sparse ? a.topk : avail;
  device const int* idx_row = use_sparse ? (a.topk_idx + ulong(trow) * ulong(a.topk)) : nullptr;

  const int chunk = max(16, ((n_attend + a.n_splits - 1) / a.n_splits + 15) & ~15);
  const int t_begin = min(n_attend, sp * chunk);
  const int t_end = min(n_attend, t_begin + chunk);
  const ulong split_base = ulong(m) * ulong(a.n_splits) + ulong(sp);

  ncm_mqa256_attn_body<kTq4, false>(
      a.Q_in + ulong(m) * ulong(a.n_heads) * 256ul,
      c_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes,
      a.chunk_shift, a.chunk_mask,
      idx_row, seq_len, win_start, t_begin, t_end, a.n_heads,
      use_sparse, m, nullptr, 0,
      nullptr,
      a.part_m + split_base * ulong(a.n_heads),
      a.part_l + split_base * ulong(a.n_heads),
      a.part_o + split_base * ulong(a.n_heads) * 256ul,
      tid, lane, sg, smem.sKV_raw, smem.sO_raw, smem.sS_raw, smem.sP_raw,
      smem.sMax, smem.sSum, smem.sAlpha, smem.sT);
}

kernel void k_ncm_mqa256_flash_split_slots(
    constant NcmMqaSlotsAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcmMqaAttnSmem smem;
  ncm_mqa256_flash_split_slots_entry<false>(a, smem, tgid, tid, lane, sg);
}

kernel void k_ncm_mqa256_flash_split_slots_tq4(
    constant NcmMqaSlotsAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcmMqaAttnSmem smem;
  ncm_mqa256_flash_split_slots_entry<true>(a, smem, tgid, tid, lane, sg);
}

struct NcmMqaFlashCombineArgs {
  device const float* part_m;
  device const float* part_l;
  device const float* part_o;
  device float*       out;
  int                 n_rows;
  int                 n_splits;
  int                 n_heads;
  int                 is_tq4;
};

// Grid: (n_heads, n_rows, 1), Block: 64 (2 simdgroups = 2x128 sub-blocks; fuses TQ4 inverse FWHT).
kernel void k_ncm_mqa256_flash_combine(
    constant NcmMqaFlashCombineArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int h = int(tgid.x);
  const int m = int(tgid.y);
  if (h >= a.n_heads || m >= a.n_rows) return;

  float m_glob = -1e30f;
  for (int sp = 0; sp < a.n_splits; ++sp) {
    const ulong idx = (ulong(m) * ulong(a.n_splits) + ulong(sp)) * ulong(a.n_heads) + ulong(h);
    if (a.part_l[idx] > 0.0f) m_glob = max(m_glob, a.part_m[idx]);
  }

  float l_glob = 0.0f;
  float4 o4 = float4(0.0f);
  const int sb = int(sg);
  const ulong d_off = ulong(sb) * 128ul + ulong(lane) * 4ul;

  for (int sp = 0; sp < a.n_splits; ++sp) {
    const ulong idx = (ulong(m) * ulong(a.n_splits) + ulong(sp)) * ulong(a.n_heads) + ulong(h);
    const float ls = a.part_l[idx];
    if (ls > 0.0f) {
      const float w = exp(a.part_m[idx] - m_glob);
      l_glob = fma(ls, w, l_glob);
      o4 = fma(*((device const float4*)(a.part_o + idx * 256ul + d_off)), float4(w), o4);
    }
  }

  const float inv = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
  o4 *= inv;
  if (a.is_tq4 != 0) tq_fwht128_simd32(o4, lane, true, sb ? kTqFwhtSb1Salt : 0u);
  *((device float4*)(a.out + (ulong(m) * ulong(a.n_heads) + ulong(h)) * 256ul + d_off)) = o4;
}

// FA2 Q-block AMX prefill (Bq=2 tokens x Bh=8 heads = 16 Q rows, 100% AMX for QK^T & PV).
// Grid: (ceil(M / 2), ceil(n_heads / 8), 1), Block: 128.
template <bool kTq4>
inline void ncm_mqa256_prefill_fa2_body(
    constant NcmMqaAttnArgs& a, threadgroup NcmMqaAttnSmem& smem,
    uint3 tgid, uint tid, uint lane, uint sg) {
  const int q0 = int(tgid.x) * 2;
  const int h0 = int(tgid.y) * 8;
  if (q0 >= a.M || h0 >= a.n_heads) return;
  const int sg_d = int(sg) * 64;

  threadgroup half  (&sKV_raw)[16 * 264] = smem.sKV_raw;
  threadgroup float (&sO_raw)[16 * 256]  = smem.sO_raw;
  threadgroup float (&sS_raw)[4 * 256]   = smem.sS_raw;
  threadgroup half  (&sP_raw)[16 * 16]   = smem.sP_raw;
  threadgroup float (&sMax)[16]          = smem.sMax;
  threadgroup float (&sSum)[16]          = smem.sSum;
  threadgroup float (&sAlpha)[16]        = smem.sAlpha;
  threadgroup int   (&sT)[16]            = smem.sT;

  for (int i = int(tid); i < 16 * 256; i += 128) {
    const int r = i >> 8;
    const int d = i & 255;
    const int bq = r >> 3;
    const int bh = r & 7;
    const int gm = q0 + bq;
    const int gh = h0 + bh;
    sKV_raw[r * 264 + d] = (gm < a.M && gh < a.n_heads)
        ? half(a.Q_in[(ulong(gm) * ulong(a.n_heads) + ulong(gh)) * 256ul + ulong(d)] * 0.0625f)
        : half(0.0f);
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

  const int n_q_valid = min(2, a.M - q0);
  const int max_t_all = a.pos_start + q0 + n_q_valid;
  for (int t0 = a.win_start; t0 < max_t_all; t0 += 16) {
    const int kv_cnt = min(16, max_t_all - t0);
    if (tid < 16u) sT[tid] = (int(tid) < kv_cnt) ? (t0 + int(tid)) : -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (kTq4) {
      ncm_load_kv_tile_256_tq4(a.chunk_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes,
                               a.chunk_shift, a.chunk_mask, false, tid, sT, sKV_raw);
    } else {
      ncm_load_kv_tile_256_fp16(a.chunk_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes,
                                a.chunk_shift, a.chunk_mask, false, tid, sT, sKV_raw);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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

    if (tid < 16u) {
      const int r = int(tid);
      const int bq = r >> 3;
      const int bh = r & 7;
      const int gm = q0 + bq;
      const int gh = h0 + bh;
      const int seq_len_q = a.pos_start + gm + 1;
      float sc[16];
      float tmax = -1e30f;
      uint vmask = 0u;
      if (gm < a.M && gh < a.n_heads) {
        for (int j = 0; j < 16; ++j) {
          const int tj = sT[j];
          if (ncm_tree_allowed(tj, seq_len_q, gm, a.ancestry_mask, a.tree_base_pos)) {
            const float v = sS_raw[0 * 256 + r * 16 + j] + sS_raw[1 * 256 + r * 16 + j] +
                            sS_raw[2 * 256 + r * 16 + j] + sS_raw[3 * 256 + r * 16 + j];
            sc[j] = v;
            tmax = max(tmax, v);
            vmask |= (1u << uint(j));
          } else {
            sc[j] = -1e30f;
          }
        }
      }
      if (vmask != 0u) {
        const float old_m = sMax[r];
        const float new_m = max(old_m, tmax);
        const float al = exp(old_m - new_m);
        float psum = 0.0f;
        for (int j = 0; j < 16; ++j) {
          const float p = ((vmask >> uint(j)) & 1u) ? exp(sc[j] - new_m) : 0.0f;
          sP_raw[r * 16 + j] = half(p);
          psum += p;
        }
        sMax[r] = new_m;
        sSum[r] = fma(sSum[r], al, psum);
        sAlpha[r] = al;
      } else {
        for (int j = 0; j < 16; ++j) sP_raw[r * 16 + j] = half(0.0f);
        sAlpha[r] = 1.0f;
      }
    }

    if (kTq4) {
      ncm_load_kv_tile_256_tq4(a.chunk_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes,
                               a.chunk_shift, a.chunk_mask, true, tid, sT, sKV_raw);
    } else {
      ncm_load_kv_tile_256_fp16(a.chunk_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes,
                                a.chunk_shift, a.chunk_mask, true, tid, sT, sKV_raw);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
      for (int idx = int(lane); idx < 256; idx += 32) {
        const int r = idx >> 4;
        const int c = idx & 15;
        const ulong oi = ulong(r) * 256ul + ulong(d_base + c);
        sO_raw[oi] = fma(sO_raw[oi], sAlpha[r], sS_raw[int(sg) * 256 + idx]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  for (int r = int(sg); r < 16; r += 4) {
    const int bq = r >> 3;
    const int bh = r & 7;
    const int gm = q0 + bq;
    const int gh = h0 + bh;
    if (gm < a.M && gh < a.n_heads) {
      const float sm = sSum[r];
      const float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
      device float* dst = a.out + (ulong(gm) * ulong(a.n_heads) + ulong(gh)) * 256ul;
      for (int sb = 0; sb < 2; ++sb) {
        const int off = r * 256 + sb * 128 + int(lane) * 4;
        float4 o4 = float4(sO_raw[off + 0], sO_raw[off + 1],
                           sO_raw[off + 2], sO_raw[off + 3]) * inv;
        if (kTq4) tq_fwht128_simd32(o4, lane, true, sb ? kTqFwhtSb1Salt : 0u);
        *((device float4*)(dst + sb * 128 + int(lane) * 4)) = o4;
      }
    }
  }
}

kernel void k_ncm_mqa256_prefill_fa2(
    constant NcmMqaAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcmMqaAttnSmem smem;
  ncm_mqa256_prefill_fa2_body<false>(a, smem, tgid, tid, lane, sg);
}

kernel void k_ncm_mqa256_prefill_fa2_tq4(
    constant NcmMqaAttnArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup NcmMqaAttnSmem smem;
  ncm_mqa256_prefill_fa2_body<true>(a, smem, tgid, tid, lane, sg);
}

// ---------------------------------------------------------------------------
// 13b. SoloSpec Helpers: LoRA Add, Draft Bidir Attention (FP16 & TQ4), KV Compaction.
// ---------------------------------------------------------------------------

struct NcmLoraAddArgs {
  device const float* X;     // [M, K]
  device const float* A;     // [rank, K]
  device const float* B;     // [N, rank]
  device float*       Y;     // [M, N]
  int                 M;
  int                 N;
  int                 K;
  int                 rank;
  float               scale;
};

// Grid: (ceil(N / 256), M, 1), Block: 256.
kernel void k_ncm_lora_add(
    constant NcmLoraAddArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x) * 256 + int(tid);
  const int m = int(tgid.y);
  if (m >= a.M) return;

  device const float* xm = a.X + ulong(m) * ulong(a.K);
  threadgroup float s_tmp[32];
  float add_acc = 0.0f;

  for (int r0 = 0; r0 < a.rank; r0 += 32) {
    const int r_cnt = min(32, a.rank - r0);
    const int rb = r0 + int(sg) * 4;
    if (rb < a.rank) {
      device const float* A0 = a.A + ulong(rb + 0) * ulong(a.K);
      device const float* A1 = (rb + 1 < a.rank) ? (A0 + a.K) : nullptr;
      device const float* A2 = (rb + 2 < a.rank) ? (A0 + 2ul * ulong(a.K)) : nullptr;
      device const float* A3 = (rb + 3 < a.rank) ? (A0 + 3ul * ulong(a.K)) : nullptr;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (int k = int(lane); k < a.K; k += 32) {
        const float xv = xm[k];
        a0 = fma(xv, A0[k], a0);
        if (A1) a1 = fma(xv, A1[k], a1);
        if (A2) a2 = fma(xv, A2[k], a2);
        if (A3) a3 = fma(xv, A3[k], a3);
      }
      a0 = simd_sum(a0); a1 = simd_sum(a1);
      a2 = simd_sum(a2); a3 = simd_sum(a3);
      if (lane == 0u) {
        const int lr = int(sg) * 4;
        if (lr + 0 < r_cnt) s_tmp[lr + 0] = a0 * a.scale;
        if (lr + 1 < r_cnt) s_tmp[lr + 1] = a1 * a.scale;
        if (lr + 2 < r_cnt) s_tmp[lr + 2] = a2 * a.scale;
        if (lr + 3 < r_cnt) s_tmp[lr + 3] = a3 * a.scale;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n < a.N) {
      device const float* bn = a.B + ulong(n) * ulong(a.rank) + ulong(r0);
      for (int j = 0; j < r_cnt; ++j) add_acc = fma(s_tmp[j], bn[j], add_acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (n < a.N) a.Y[ulong(m) * ulong(a.N) + ulong(n)] += add_acc;
}

struct NcmMqaDraftBidirArgs {
  device const float* Q_in;       // [B, n_heads, 256] (pre-rotated for TQ4)
  device const ulong* chunk_ptrs;
  device const float* K_draft;    // [B, 256]
  device const float* V_draft;    // [B, 256]
  device const int*   topk_idx;   // [B, topk] nullable
  device float*       out;
  int                 dsa_idx;
  ulong               layer_stride;
  ulong               kv_half_bytes;
  int                 chunk_shift;
  int                 chunk_mask;
  int                 B;
  int                 n_heads;
  int                 base_pos;
  int                 topk;
};

// Grid: (n_heads, B, 1), Block: 256 (FP16 prefix + live bidirectional draft block).
kernel void k_ncm_mqa256_draft_bidir(
    constant NcmMqaDraftBidirArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int h = int(tgid.x);
  const int m = int(tgid.y);
  if (h >= a.n_heads || m >= a.B) return;
  const int d = int(tid);

  const bool use_sparse = (a.topk_idx != nullptr && a.base_pos > a.topk);
  const int n_pref = use_sparse ? a.topk : a.base_pos;
  device const int* idx_row = use_sparse ? (a.topk_idx + ulong(m) * ulong(a.topk)) : nullptr;
  const float q_val = a.Q_in[(ulong(m) * ulong(a.n_heads) + ulong(h)) * 256ul + ulong(d)] * 0.0625f;

  float run_max = -1e30f;
  float run_sum = 0.0f;
  float acc_o = 0.0f;
  threadgroup float s_dot[8];
  threadgroup float s_score;

  for (int i = 0; i < n_pref; ++i) {
    const int t = use_sparse ? idx_row[i] : i;
    if (t < 0 || t >= a.base_pos) continue;
    const float kv = float(ncm_paged_k_ptr(a.chunk_ptrs, a.dsa_idx, a.layer_stride,
                                           a.chunk_shift, a.chunk_mask, t)[d]);
    const float wd = simd_sum(q_val * kv);
    if (lane == 0u) s_dot[sg] = wd;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0) {
      float tot = 0.0f;
      for (int w = 0; w < 8; ++w) tot += s_dot[w];
      s_score = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = s_score;
    const float nm = max(run_max, sc);
    const float al = exp(run_max - nm);
    const float p = exp(sc - nm);
    const float vv = float(ncm_paged_v_ptr(a.chunk_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes,
                                           a.chunk_shift, a.chunk_mask, t)[d]);
    acc_o = fma(p, vv, acc_o * al);
    run_sum = fma(run_sum, al, p);
    run_max = nm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int b = 0; b < a.B; ++b) {
    const float kv = a.K_draft[ulong(b) * 256ul + ulong(d)];
    const float wd = simd_sum(q_val * kv);
    if (lane == 0u) s_dot[sg] = wd;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0) {
      float tot = 0.0f;
      for (int w = 0; w < 8; ++w) tot += s_dot[w];
      s_score = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = s_score;
    const float nm = max(run_max, sc);
    const float al = exp(run_max - nm);
    const float p = exp(sc - nm);
    const float vv = a.V_draft[ulong(b) * 256ul + ulong(d)];
    acc_o = fma(p, vv, acc_o * al);
    run_sum = fma(run_sum, al, p);
    run_max = nm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float inv_sum = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
  a.out[(ulong(m) * ulong(a.n_heads) + ulong(h)) * 256ul + ulong(d)] = acc_o * inv_sum;
}

// Grid: (n_heads, B, 1), Block: 64 (TQ4 prefix + live bidirectional draft block).
kernel void k_ncm_mqa256_draft_bidir_tq4(
    constant NcmMqaDraftBidirArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int h = int(tgid.x);
  const int m = int(tgid.y);
  if (h >= a.n_heads || m >= a.B) return;
  const int sb = int(sg);

  const bool use_sparse = (a.topk_idx != nullptr && a.base_pos > a.topk);
  const int n_pref = use_sparse ? a.topk : a.base_pos;
  device const int* idx_row = use_sparse ? (a.topk_idx + ulong(m) * ulong(a.topk)) : nullptr;
  const ulong q_off = (ulong(m) * ulong(a.n_heads) + ulong(h)) * 256ul + ulong(sb) * 128ul + ulong(lane) * 4ul;
  const float4 qv = *((device const float4*)(a.Q_in + q_off)) * 0.0625f;

  float run_max = -1e30f;
  float run_sum = 0.0f;
  float4 acc_o = float4(0.0f);
  threadgroup float s_dot[2];

  for (int i = 0; i < n_pref; ++i) {
    const int t = use_sparse ? idx_row[i] : i;
    if (t < 0 || t >= a.base_pos) continue;
    device const uchar* krow = ncm_paged_k_ptr_tq4(
        a.chunk_ptrs, a.dsa_idx, a.layer_stride, a.chunk_shift, a.chunk_mask, t);
    const ushort knib = ((device const ushort*)(krow + sb * 64))[lane];
    const float ka = f16_to_f32(*(device const ushort*)(krow + 128 + sb * 2));
    const float4 kv = float4(tq_tq4_centroid(knib & 15u), tq_tq4_centroid((knib >> 4u) & 15u),
                             tq_tq4_centroid((knib >> 8u) & 15u), tq_tq4_centroid((knib >> 12u) & 15u)) * ka;
    const float wd = simd_sum(dot(qv, kv));
    if (lane == 0u) s_dot[sb] = wd;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = s_dot[0] + s_dot[1];
    const float nm = max(run_max, sc);
    const float al = exp(run_max - nm);
    const float p = exp(sc - nm);

    device const uchar* vrow = ncm_paged_v_ptr_tq4(
        a.chunk_ptrs, a.dsa_idx, a.layer_stride, a.kv_half_bytes, a.chunk_shift, a.chunk_mask, t);
    const ushort vnib = ((device const ushort*)(vrow + sb * 64))[lane];
    const float va = f16_to_f32(*(device const ushort*)(vrow + 128 + sb * 2));
    const float4 vv = float4(tq_tq4_centroid(vnib & 15u), tq_tq4_centroid((vnib >> 4u) & 15u),
                             tq_tq4_centroid((vnib >> 8u) & 15u), tq_tq4_centroid((vnib >> 12u) & 15u)) * va;
    acc_o = fma(float4(p), vv, acc_o * al);
    run_sum = fma(run_sum, al, p);
    run_max = nm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int b = 0; b < a.B; ++b) {
    const ulong d_off = ulong(b) * 256ul + ulong(sb) * 128ul + ulong(lane) * 4ul;
    float4 kv = *((device const float4*)(a.K_draft + d_off));
    tq_fwht128_simd32(kv, lane, false, sb ? kTqFwhtSb1Salt : 0u);
    const float wd = simd_sum(dot(qv, kv));
    if (lane == 0u) s_dot[sb] = wd;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = s_dot[0] + s_dot[1];
    const float nm = max(run_max, sc);
    const float al = exp(run_max - nm);
    const float p = exp(sc - nm);
    float4 vv = *((device const float4*)(a.V_draft + d_off));
    tq_fwht128_simd32(vv, lane, false, sb ? kTqFwhtSb1Salt : 0u);
    acc_o = fma(float4(p), vv, acc_o * al);
    run_sum = fma(run_sum, al, p);
    run_max = nm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float inv_sum = (run_sum > 0.0f) ? (1.0f / run_sum) : 0.0f;
  acc_o *= inv_sum;
  tq_fwht128_simd32(acc_o, lane, true, sb ? kTqFwhtSb1Salt : 0u);
  *((device float4*)(a.out + q_off)) = acc_o;
}

struct NcmCompactKvRowsArgs {
  device const ulong* chunk_ptrs;
  device const int*   accept_nodes;  // strictly ascending [n_accept]
  device const int*   dsa_to_idxk;   // [n_dsa_layers] -> idx_k index or -1
  ulong               layer_stride;
  ulong               kv_half_bytes;
  ulong               idx_base_off;
  ulong               idx_half_bytes;
  int                 chunk_shift;
  int                 chunk_mask;
  int                 n_dsa_layers;
  int                 base_pos;
  int                 n_accept;
  ulong               kv_row_bytes;
  ulong               idx_row_bytes;
};

// Compact accepted tree KV / idx_k rows into contiguous slots [base_pos .. base_pos + n_accept - 1].
// Grid: (n_dsa_layers, 1, 1), Block: 128.
kernel void k_ncm_compact_kv_rows(
    constant NcmCompactKvRowsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int l = int(tgid.x);
  if (l >= a.n_dsa_layers) return;
  const int idxk_l = a.dsa_to_idxk[l];
  for (int j = 0; j < a.n_accept; ++j) {
    const int src_node = a.accept_nodes[j];
    if (src_node != j) {
      const int ts = a.base_pos + src_node;
      const int td = a.base_pos + j;
      const ulong cs = a.chunk_ptrs[ts >> a.chunk_shift];
      const ulong cd = a.chunk_ptrs[td >> a.chunk_shift];
      const int ls = ts & a.chunk_mask;
      const int ld = td & a.chunk_mask;

      device const uchar* ks = (device const uchar*)(cs + ulong(l) * a.layer_stride) + ulong(ls) * a.kv_row_bytes;
      device uchar* kd       = (device uchar*)(cd + ulong(l) * a.layer_stride) + ulong(ld) * a.kv_row_bytes;
      device const uchar* vs = (device const uchar*)(cs + ulong(l) * a.layer_stride + a.kv_half_bytes) +
                               ulong(ls) * a.kv_row_bytes;
      device uchar* vd       = (device uchar*)(cd + ulong(l) * a.layer_stride + a.kv_half_bytes) +
                               ulong(ld) * a.kv_row_bytes;
      for (ulong b = ulong(tid); b < a.kv_row_bytes; b += 128ul) {
        kd[b] = ks[b];
        vd[b] = vs[b];
      }
      if (idxk_l >= 0) {
        device const uchar* isrc = (device const uchar*)(cs + a.idx_base_off + ulong(idxk_l) * a.idx_half_bytes) +
                                   ulong(ls) * a.idx_row_bytes;
        device uchar* idst       = (device uchar*)(cd + a.idx_base_off + ulong(idxk_l) * a.idx_half_bytes) +
                                   ulong(ld) * a.idx_row_bytes;
        for (ulong b = ulong(tid); b < a.idx_row_bytes; b += 128ul) idst[b] = isrc[b];
      }
    }
    threadgroup_barrier(mem_flags::mem_device);
  }
}

// ---------------------------------------------------------------------------
// 14. 512-Expert Score-Bias Top-10 Normalized-Sigmoid Router & SoloSpec Block-Shared Router.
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

struct NcmRouterBlockSharedArgs {
  device const float* logits;       // [B, E]
  device const float* bias;         // [E] nullable
  device const float* depth_w;      // [B] nullable
  device int*         topk_ids;     // [B, Ke]
  device float*       topk_weights; // [B, Ke]
  int                 B;
  int                 E;
  int                 Ke;
  float               eta;
  float               routed_scale;
};

inline void ncm_pick_best_expert(
    threadgroup const float* score_arr,
    threadgroup uchar* s_chosen,
    threadgroup int* s_sel,
    threadgroup float* s_wmax,
    threadgroup int* s_widx,
    threadgroup int& s_picked,
    int E, int Ke, uint tid, uint lane, uint sg) {
  float best_v = -1e30f;
  int best_e = -1;
  for (int e = int(tid); e < E; e += 256) {
    if (s_chosen[e] == 0u) {
      const float v = score_arr[e];
      if (v > best_v || (v == best_v && (best_e < 0 || e < best_e))) {
        best_v = v;
        best_e = e;
      }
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
  if (tid == 0u && s_picked < Ke) {
    float bv = -1e30f;
    int be = -1;
    for (int w = 0; w < 8; ++w) {
      if (s_widx[w] >= 0 &&
          (s_wmax[w] > bv || (s_wmax[w] == bv && (be < 0 || s_widx[w] < be)))) {
        bv = s_wmax[w];
        be = s_widx[w];
      }
    }
    if (be >= 0) {
      s_chosen[be] = 1u;
      s_sel[s_picked++] = be;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Grid: (1, 1, 1), Block: 256.
kernel void k_ncm_router_block_shared(
    constant NcmRouterBlockSharedArgs& a [[buffer(0)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
  if (a.B <= 0 || a.E <= 0 || a.Ke <= 0 || a.Ke > a.E) return;

  threadgroup float s_nu[32];
  threadgroup float s_pooled[512];
  threadgroup float s_row[512];
  threadgroup uchar s_chosen[512];
  threadgroup uchar s_row_seen[512];
  threadgroup int   s_sel[64];
  threadgroup float s_wmax[8];
  threadgroup int   s_widx[8];
  threadgroup int   s_picked;

  if (int(tid) < a.B) {
    s_nu[tid] = a.depth_w ? a.depth_w[tid] : ((tid == 0u) ? 1.0f : exp2(-float(tid)));
  }
  if (tid == 0u) s_picked = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float nu_sum = 0.0f;
  for (int i = 0; i < a.B; ++i) nu_sum += s_nu[i];
  if (nu_sum <= 0.0f) {
    if (tid == 0u) s_nu[0] = 1.0f;
    nu_sum = 1.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int e = int(tid); e < a.E; e += 256) {
    float acc = 0.0f;
    for (int i = 0; i < a.B; ++i) {
      acc = fma(s_nu[i], ncm_sigmoid(a.logits[ulong(i) * ulong(a.E) + ulong(e)]), acc);
    }
    const float b = a.bias ? a.bias[e] : 0.0f;
    s_pooled[e] = acc / nu_sum + b;
    s_chosen[e] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int res_rows[4] = {1, 0, 2, 3};
  const int res_cnts[4] = {2, 2, 1, 1};
  for (int p = 0; p < 4; ++p) {
    const int row = res_rows[p];
    if (row < a.B && s_picked < a.Ke) {
      for (int e = int(tid); e < a.E; e += 256) {
        s_row[e] = ncm_sigmoid(a.logits[ulong(row) * ulong(a.E) + ulong(e)]) + (a.bias ? a.bias[e] : 0.0f);
        s_row_seen[e] = 0u;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const int lim = min(res_cnts[p], a.E);
      for (int k = 0; k < lim; ++k) {
        if (s_picked >= a.Ke) break;
        float best_v = -1e30f;
        int best_e = -1;
        for (int e = int(tid); e < a.E; e += 256) {
          if (s_row_seen[e] == 0u) {
            const float v = s_row[e];
            if (v > best_v || (v == best_v && (best_e < 0 || e < best_e))) {
              best_v = v;
              best_e = e;
            }
          }
        }
        for (ushort off = 16u; off > 0u; off >>= 1u) {
          const float ov = simd_shuffle_down(best_v, off);
          const int   oe = simd_shuffle_down(best_e, off);
          if (oe >= 0 && (best_e < 0 || ov > best_v || (ov == best_v && oe < best_e))) {
            best_v = ov;
            best_e = oe;
          }
        }
        if (lane == 0u) {
          s_wmax[sg] = best_v;
          s_widx[sg] = best_e;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
          float bv = -1e30f;
          int be = -1;
          for (int w = 0; w < 8; ++w) {
            const int oe = s_widx[w];
            if (oe >= 0 && (be < 0 || s_wmax[w] > bv || (s_wmax[w] == bv && oe < be))) {
              bv = s_wmax[w];
              be = oe;
            }
          }
          if (be >= 0) {
            s_row_seen[be] = 1u;
            if (s_chosen[be] == 0u && s_picked < a.Ke) {
              s_chosen[be] = 1u;
              s_sel[s_picked++] = be;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  while (s_picked < a.Ke) {
    ncm_pick_best_expert(s_pooled, s_chosen, s_sel, s_wmax, s_widx, s_picked,
                         a.E, a.Ke, tid, lane, sg);
  }

  for (int i = 0; i < a.B; ++i) {
    float pval = 0.0f;
    if (int(tid) < a.Ke) {
      const int e = s_sel[tid];
      const float r = max(0.0f, ncm_sigmoid(a.logits[ulong(i) * ulong(a.E) + ulong(e)]));
      pval = (r > 0.0f) ? powr(r, a.eta) : 0.0f;
      s_row[tid] = pval;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < a.Ke) {
      float denom = 0.0f;
      for (int s = 0; s < a.Ke; ++s) denom += s_row[s];
      const float w = (denom > 0.0f) ? (pval / denom) : (1.0f / float(a.Ke));
      a.topk_ids[ulong(i) * ulong(a.Ke) + ulong(tid)] = s_sel[tid];
      a.topk_weights[ulong(i) * ulong(a.Ke) + ulong(tid)] = w * a.routed_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---------------------------------------------------------------------------
// 15. 1-Cycle LUT SOA MXFP4 Latent Shortcut MoE (4 rows/sg Decode + stride=68 AMX Grouped!).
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

// 1-cycle LUT + 4 rows/sg. Grid: (ceil(N / 16), top_k, M), Block: 128 (4 simdgroups).
kernel void k_ncm_mxfp4_moe_w1_crelu2(
    constant NcmMoeW1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n_base = (int(tgid.x) * 4 + int(sg)) * 4;
  const int slot_k = int(tgid.y);
  const int m = int(tgid.z);
  if (m >= a.M || slot_k >= a.top_k) return;

  threadgroup half sX[1024];  // 2 KiB
  device const float* xm = a.X_lat + ulong(m) * ulong(a.K);
  for (int i = int(tid); i < a.K; i += 128) sX[i] = half(xm[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (n_base >= a.N) return;

  const int eid = a.topk_ids[ulong(m) * ulong(a.top_k) + ulong(slot_k)];
  const int nblk = a.K >> 5;
  device const uchar* eqs = a.W_qs + ulong(eid) * a.qs_exp_stride;
  device const uchar* esc = a.W_sc + ulong(eid) * a.sc_exp_stride;
  device half* dst = a.act_out + (ulong(m) * ulong(a.top_k) + ulong(slot_k)) * ulong(a.N);

  const int sub = int(lane & 3u);
  const int blk_l = int(lane >> 2u);
  const float inv_c = 1.0f / a.clamp_scale;

  device const uint* q_ptr[4];
  device const uchar* s_ptr[4];
  float acc[4];
  for (int r = 0; r < 4; ++r) {
    const int rn = min(n_base + r, a.N - 1);
    q_ptr[r] = (device const uint*)(eqs + ulong(rn) * ulong(nblk) * 16ul);
    s_ptr[r] = esc + ulong(rn) * ulong(a.sc_row_stride);
    acc[r] = 0.0f;
  }

  int b = blk_l;
  for (; b + 24 < nblk; b += 32) {
    const int xb0 = (b << 5) + (sub << 2), xb1 = ((b + 8) << 5) + (sub << 2);
    const int xb2 = ((b + 16) << 5) + (sub << 2), xb3 = ((b + 24) << 5) + (sub << 2);
    const half4 xlo0 = *((threadgroup const half4*)(sX + xb0)), xhi0 = *((threadgroup const half4*)(sX + xb0 + 16));
    const half4 xlo1 = *((threadgroup const half4*)(sX + xb1)), xhi1 = *((threadgroup const half4*)(sX + xb1 + 16));
    const half4 xlo2 = *((threadgroup const half4*)(sX + xb2)), xhi2 = *((threadgroup const half4*)(sX + xb2 + 16));
    const half4 xlo3 = *((threadgroup const half4*)(sX + xb3)), xhi3 = *((threadgroup const half4*)(sX + xb3 + 16));
    const int q0 = (b << 2) + sub, q1 = ((b + 8) << 2) + sub;
    const int q2 = ((b + 16) << 2) + sub, q3 = ((b + 24) << 2) + sub;
    for (int r = 0; r < 4; ++r) {
      if (n_base + r < a.N) {
        half4 wlo, whi;
        ncm_unpack_mxfp4_u32_h4(q_ptr[r][q0], wlo, whi);
        acc[r] = fma(ncm_mxfp4_half_scale(s_ptr[r][b + 0]),  dot(float4(wlo), float4(xlo0)) + dot(float4(whi), float4(xhi0)), acc[r]);
        ncm_unpack_mxfp4_u32_h4(q_ptr[r][q1], wlo, whi);
        acc[r] = fma(ncm_mxfp4_half_scale(s_ptr[r][b + 8]),  dot(float4(wlo), float4(xlo1)) + dot(float4(whi), float4(xhi1)), acc[r]);
        ncm_unpack_mxfp4_u32_h4(q_ptr[r][q2], wlo, whi);
        acc[r] = fma(ncm_mxfp4_half_scale(s_ptr[r][b + 16]), dot(float4(wlo), float4(xlo2)) + dot(float4(whi), float4(xhi2)), acc[r]);
        ncm_unpack_mxfp4_u32_h4(q_ptr[r][q3], wlo, whi);
        acc[r] = fma(ncm_mxfp4_half_scale(s_ptr[r][b + 24]), dot(float4(wlo), float4(xlo3)) + dot(float4(whi), float4(xhi3)), acc[r]);
      }
    }
  }
  for (; b < nblk; b += 8) {
    const int xbase = (b << 5) + (sub << 2);
    const half4 xlo = *((threadgroup const half4*)(sX + xbase));
    const half4 xhi = *((threadgroup const half4*)(sX + xbase + 16));
    const int qidx = (b << 2) + sub;
    for (int r = 0; r < 4; ++r) {
      if (n_base + r < a.N) {
        half4 wlo, whi;
        ncm_unpack_mxfp4_u32_h4(q_ptr[r][qidx], wlo, whi);
        const float d = dot(float4(wlo), float4(xlo)) + dot(float4(whi), float4(xhi));
        acc[r] = fma(ncm_mxfp4_half_scale(s_ptr[r][b]), d, acc[r]);
      }
    }
  }
  for (int r = 0; r < 4; ++r) {
    if (n_base + r < a.N) {
      const float s = simd_sum(acc[r]);
      if (lane == 0u) dst[n_base + r] = half(ncm_clamped_relu2(s, a.clamp_scale, inv_c));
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

// 1-cycle LUT + 4 rows/sg. Grid: (ceil(N / 16), top_k, M), Block: 128 (4 simdgroups x 4 rows).
kernel void k_ncm_mxfp4_moe_w2_accum(
    constant NcmMoeW2Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n_base = (int(tgid.x) * 4 + int(sg)) * 4;
  const int slot_k = int(tgid.y);
  const int m = int(tgid.z);
  if (m >= a.M || slot_k >= a.top_k || n_base >= a.N) return;

  const int eid = a.topk_ids[ulong(m) * ulong(a.top_k) + ulong(slot_k)];
  const float wk = a.topk_weights[ulong(m) * ulong(a.top_k) + ulong(slot_k)];
  const int nblk = a.K >> 5;
  device const uchar* eqs = a.W_qs + ulong(eid) * a.qs_exp_stride;
  device const uchar* esc = a.W_sc + ulong(eid) * a.sc_exp_stride;
  device const half* xk = a.act_in + (ulong(m) * ulong(a.top_k) + ulong(slot_k)) * ulong(a.K);

  device const uint* q_ptr[4];
  device const uchar* s_ptr[4];
  float acc[4];
  for (int r = 0; r < 4; ++r) {
    const int rn = min(n_base + r, a.N - 1);
    q_ptr[r] = (device const uint*)(eqs + ulong(rn) * ulong(nblk) * 16ul);
    s_ptr[r] = esc + ulong(rn) * ulong(a.sc_row_stride);
    acc[r] = 0.0f;
  }

  const int sub = int(lane & 3u);
  const int blk_l = int(lane >> 2u);
  int b = blk_l;
  for (; b + 24 < nblk; b += 32) {
    const int xb0 = (b << 5) + (sub << 2), xb1 = ((b + 8) << 5) + (sub << 2);
    const int xb2 = ((b + 16) << 5) + (sub << 2), xb3 = ((b + 24) << 5) + (sub << 2);
    const half4 xlo0 = *((device const half4*)(xk + xb0)), xhi0 = *((device const half4*)(xk + xb0 + 16));
    const half4 xlo1 = *((device const half4*)(xk + xb1)), xhi1 = *((device const half4*)(xk + xb1 + 16));
    const half4 xlo2 = *((device const half4*)(xk + xb2)), xhi2 = *((device const half4*)(xk + xb2 + 16));
    const half4 xlo3 = *((device const half4*)(xk + xb3)), xhi3 = *((device const half4*)(xk + xb3 + 16));
    const int q0 = (b << 2) + sub, q1 = ((b + 8) << 2) + sub;
    const int q2 = ((b + 16) << 2) + sub, q3 = ((b + 24) << 2) + sub;
    for (int r = 0; r < 4; ++r) {
      if (n_base + r < a.N) {
        half4 wlo, whi;
        ncm_unpack_mxfp4_u32_h4(q_ptr[r][q0], wlo, whi);
        acc[r] = fma(ncm_mxfp4_half_scale(s_ptr[r][b + 0]),  dot(float4(wlo), float4(xlo0)) + dot(float4(whi), float4(xhi0)), acc[r]);
        ncm_unpack_mxfp4_u32_h4(q_ptr[r][q1], wlo, whi);
        acc[r] = fma(ncm_mxfp4_half_scale(s_ptr[r][b + 8]),  dot(float4(wlo), float4(xlo1)) + dot(float4(whi), float4(xhi1)), acc[r]);
        ncm_unpack_mxfp4_u32_h4(q_ptr[r][q2], wlo, whi);
        acc[r] = fma(ncm_mxfp4_half_scale(s_ptr[r][b + 16]), dot(float4(wlo), float4(xlo2)) + dot(float4(whi), float4(xhi2)), acc[r]);
        ncm_unpack_mxfp4_u32_h4(q_ptr[r][q3], wlo, whi);
        acc[r] = fma(ncm_mxfp4_half_scale(s_ptr[r][b + 24]), dot(float4(wlo), float4(xlo3)) + dot(float4(whi), float4(xhi3)), acc[r]);
      }
    }
  }
  for (; b < nblk; b += 8) {
    const int xb = (b << 5) + (sub << 2);
    const half4 xlo = *((device const half4*)(xk + xb));
    const half4 xhi = *((device const half4*)(xk + xb + 16));
    const int qidx = (b << 2) + sub;
    for (int r = 0; r < 4; ++r) {
      if (n_base + r < a.N) {
        half4 wlo, whi;
        ncm_unpack_mxfp4_u32_h4(q_ptr[r][qidx], wlo, whi);
        const float d = dot(float4(wlo), float4(xlo)) + dot(float4(whi), float4(xhi));
        acc[r] = fma(ncm_mxfp4_half_scale(s_ptr[r][b]), d, acc[r]);
      }
    }
  }
  device float* dst = a.lat_partial + (ulong(m) * ulong(a.top_k) + ulong(slot_k)) * ulong(a.N);
  for (int r = 0; r < 4; ++r) {
    if (n_base + r < a.N) {
      const float s = simd_sum(acc[r]) * wk;
      if (lane == 0u) dst[n_base + r] = s;
    }
  }
}

struct NcmMxfp4Wmma64Args {
  device const uchar* W_qs;
  device const uchar* W_sc;
  device const float* X_f32;
  device float*       Y;
  int                 sc_row_stride;
  int                 M;
  int                 N;
  int                 K;
};

// Unscaled-LUT MXFP4 64x64 AMX GEMM: sW holds lossless FP16 [-6..+6], E8M0 scale applied in FP32.
// Safe for ALL E8M0 exponents e in [0..254] (0 FP16 overflow/underflow).
// Grid: (ceil(N / 64), ceil(M / 64), 1), Block: 256 (8 simdgroups).
kernel void k_ncm_mxfp4_wmma64_amx(
    constant NcmMxfp4Wmma64Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n0 = int(tgid.x) * 64;
  const int m0 = int(tgid.y) * 64;
  if (n0 >= a.N || m0 >= a.M) return;

  const int nblk = a.K >> 5;
  threadgroup half  sX[64 * 36];   //  4,608 B
  threadgroup half  sW[64 * 36];   //  4,608 B
  threadgroup float sSc[64];       //    256 B
  threadgroup float sC[8 * 512];   // 16,384 B (8 SGs x 16x32, stride=32 -> 0 bank conflicts!)

  const int wm = int(sg >> 1u) * 16;  // 0, 16, 32, 48
  const int wn = int(sg & 1u) * 32;   // 0, 32
  const int wr = int(tid >> 2u);      // 0..63
  const int wu = int(tid & 3u);       // 0..3

  float reg_acc[16];
#pragma unroll
  for (int lr = 0; lr < 16; ++lr) reg_acc[lr] = 0.0f;

  threadgroup float* sC_sg = sC + int(sg) * 512;

  for (int b = 0; b < nblk; ++b) {
    const int k0 = b << 5;
    for (int idx4 = int(tid); idx4 < 64 * 8; idx4 += 256) {
      const int r = idx4 >> 3;
      const int c4 = (idx4 & 7) << 2;
      const int gm = m0 + r;
      const int gk = k0 + c4;
      half4 v4 = half4(0.0h);
      if (gm < a.M && gk + 3 < a.K) {
        v4 = half4(*((device const float4*)(a.X_f32 + ulong(gm) * ulong(a.K) + ulong(gk))));
      } else if (gm < a.M && gk < a.K) {
        device const float* xp = a.X_f32 + ulong(gm) * ulong(a.K);
        v4 = half4(half(xp[gk]),
                   (gk + 1 < a.K) ? half(xp[gk + 1]) : 0.0h,
                   (gk + 2 < a.K) ? half(xp[gk + 2]) : 0.0h,
                   (gk + 3 < a.K) ? half(xp[gk + 3]) : 0.0h);
      }
      *((threadgroup half4*)(sX + r * 36 + c4)) = v4;
    }

    const int gn = n0 + wr;
    if (gn < a.N) {
      const uint q1 = ((device const uint*)(a.W_qs + ulong(gn) * ulong(nblk) * 16ul + ulong(b) * 16ul))[wu];
      half4 lo, hi;
      ncm_unpack_mxfp4_u32_exact_h4(q1, lo, hi);
      *((threadgroup half4*)(sW + wr * 36 + wu * 4))      = lo;
      *((threadgroup half4*)(sW + wr * 36 + wu * 4 + 16)) = hi;
      if (wu == 0) sSc[wr] = ncm_mxfp4_full_scale(a.W_sc[ulong(gn) * ulong(a.sc_row_stride) + ulong(b)]);
    } else {
      *((threadgroup half4*)(sW + wr * 36 + wu * 4))      = half4(0.0h);
      *((threadgroup half4*)(sW + wr * 36 + wu * 4 + 16)) = half4(0.0h);
      if (wu == 0) sSc[wr] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 blk_acc[2][4];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 4; ++in) blk_acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa0, fa1;
      simdgroup_load(fa0, sX + (wm + 0) * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + (wm + 8) * 36 + ks, 36, ulong2(0, 0), false);
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_half8x8 fb;
        simdgroup_load(fb, sW + (wn + in * 8) * 36 + ks, 36, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(blk_acc[0][in], fa0, fb, blk_acc[0][in]);
        simdgroup_multiply_accumulate(blk_acc[1][in], fa1, fb, blk_acc[1][in]);
      }
    }
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_store(blk_acc[im][in], sC_sg + (im * 8) * 32 + in * 8, 32, ulong2(0, 0), false);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float ws = sSc[wn + int(lane)];
#pragma unroll
    for (int lr = 0; lr < 16; ++lr) {
      reg_acc[lr] = fma(sC_sg[lr * 32 + int(lane)], ws, reg_acc[lr]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int gn_o = n0 + wn + int(lane);
  if (gn_o < a.N) {
#pragma unroll
    for (int lr = 0; lr < 16; ++lr) {
      const int gm_o = m0 + wm + lr;
      if (gm_o < a.M) {
        a.Y[ulong(gm_o) * ulong(a.N) + ulong(gn_o)] = reg_acc[lr];
      }
    }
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

// Unscaled-LUT MXFP4 64x64 AMX Grouped MoE W1 + CReLU2 (safe for ALL E8M0 e in [0..254]).
// Grid: (ceil(N / 64), E, 1), Block: 256 (8 simdgroups).
kernel void k_ncm_mxfp4_moe_w1_grouped(
    constant NcmMoeW1GroupedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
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

  threadgroup half  sX[64 * 36];   //  4,608 B
  threadgroup half  sW[64 * 36];   //  4,608 B
  threadgroup float sSc[64];       //    256 B
  threadgroup float sC[8 * 512];   // 16,384 B
  threadgroup int   s_m[64];       //    256 B
  threadgroup int   s_sl[64];      //    256 B

  const int wm = int(sg >> 1u) * 16;
  const int wn = int(sg & 1u) * 32;
  const int wr = int(tid >> 2u);
  const int wu = int(tid & 3u);
  threadgroup float* sC_sg = sC + int(sg) * 512;

  for (int t = t0; t < t1; t += 64) {
    const int cnt = min(64, t1 - t);
    if (tid < 64u) {
      s_m[tid] = (int(tid) < cnt) ? a.g_m[t + int(tid)] : -1;
      s_sl[tid] = (int(tid) < cnt) ? a.g_slot[t + int(tid)] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float reg_acc[16];
#pragma unroll
    for (int lr = 0; lr < 16; ++lr) reg_acc[lr] = 0.0f;

    for (int b = 0; b < nblk; ++b) {
      const int k0 = b << 5;
      for (int idx4 = int(tid); idx4 < 64 * 8; idx4 += 256) {
        const int r = idx4 >> 3;
        const int c4 = (idx4 & 7) << 2;
        const int mi = s_m[r];
        const int gk = k0 + c4;
        half4 v4 = half4(0.0h);
        if (mi >= 0 && gk + 3 < a.K) {
          v4 = half4(*((device const float4*)(a.X_lat + ulong(mi) * ulong(a.K) + ulong(gk))));
        } else if (mi >= 0 && gk < a.K) {
          device const float* xp = a.X_lat + ulong(mi) * ulong(a.K);
          v4 = half4(half(xp[gk]),
                     (gk + 1 < a.K) ? half(xp[gk + 1]) : 0.0h,
                     (gk + 2 < a.K) ? half(xp[gk + 2]) : 0.0h,
                     (gk + 3 < a.K) ? half(xp[gk + 3]) : 0.0h);
        }
        *((threadgroup half4*)(sX + r * 36 + c4)) = v4;
      }

      const int gn = wg_n + wr;
      if (gn < a.N) {
        const uint q1 = ((device const uint*)(eqs + ulong(gn) * ulong(nblk) * 16ul + ulong(b) * 16ul))[wu];
        half4 lo, hi;
        ncm_unpack_mxfp4_u32_exact_h4(q1, lo, hi);
        *((threadgroup half4*)(sW + wr * 36 + wu * 4))      = lo;
        *((threadgroup half4*)(sW + wr * 36 + wu * 4 + 16)) = hi;
        if (wu == 0) sSc[wr] = ncm_mxfp4_full_scale(esc[ulong(gn) * ulong(a.sc_row_stride) + ulong(b)]);
      } else {
        *((threadgroup half4*)(sW + wr * 36 + wu * 4))      = half4(0.0h);
        *((threadgroup half4*)(sW + wr * 36 + wu * 4 + 16)) = half4(0.0h);
        if (wu == 0) sSc[wr] = 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      simdgroup_float8x8 blk_acc[2][4];
#pragma unroll
      for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int in = 0; in < 4; ++in) blk_acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
#pragma unroll
      for (int ks = 0; ks < 32; ks += 8) {
        simdgroup_half8x8 fa0, fa1;
        simdgroup_load(fa0, sX + (wm + 0) * 36 + ks, 36, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + (wm + 8) * 36 + ks, 36, ulong2(0, 0), false);
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, sW + (wn + in * 8) * 36 + ks, 36, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(blk_acc[0][in], fa0, fb, blk_acc[0][in]);
          simdgroup_multiply_accumulate(blk_acc[1][in], fa1, fb, blk_acc[1][in]);
        }
      }
#pragma unroll
      for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          simdgroup_store(blk_acc[im][in], sC_sg + (im * 8) * 32 + in * 8, 32, ulong2(0, 0), false);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      const float ws = sSc[wn + int(lane)];
#pragma unroll
      for (int lr = 0; lr < 16; ++lr) {
        reg_acc[lr] = fma(sC_sg[lr * 32 + int(lane)], ws, reg_acc[lr]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int gn_o = wg_n + wn + int(lane);
    if (gn_o < a.N) {
#pragma unroll
      for (int lr = 0; lr < 16; ++lr) {
        const int r = wm + lr;
        if (r < cnt) {
          device half* dst = a.act_out + (ulong(s_m[r]) * ulong(a.top_k) +
                                          ulong(s_sl[r])) * ulong(a.N);
          dst[gn_o] = half(ncm_clamped_relu2(reg_acc[lr], a.clamp_scale, inv_c));
        }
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
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int eid = int(tgid.y);
  const int t0 = a.g_off[eid];
  const int t1 = a.g_off[eid + 1];
  if (t0 >= t1) return;

  const int wg_n = int(tgid.x) * 64;
  const int nblk = a.K >> 5;
  device const uchar* eqs = a.W_qs + ulong(eid) * a.qs_exp_stride;
  device const uchar* esc = a.W_sc + ulong(eid) * a.sc_exp_stride;

  threadgroup half  sX[64 * 36];   //  4,608 B
  threadgroup half  sW[64 * 36];   //  4,608 B
  threadgroup float sSc[64];       //    256 B
  threadgroup float sC[8 * 512];   // 16,384 B
  threadgroup int   s_m[64];       //    256 B
  threadgroup int   s_sl[64];      //    256 B
  threadgroup float s_w[64];       //    256 B

  const int wm = int(sg >> 1u) * 16;
  const int wn = int(sg & 1u) * 32;
  const int wr = int(tid >> 2u);
  const int wu = int(tid & 3u);
  threadgroup float* sC_sg = sC + int(sg) * 512;

  for (int t = t0; t < t1; t += 64) {
    const int cnt = min(64, t1 - t);
    if (tid < 64u) {
      s_m[tid] = (int(tid) < cnt) ? a.g_m[t + int(tid)] : -1;
      s_sl[tid] = (int(tid) < cnt) ? a.g_slot[t + int(tid)] : 0;
      s_w[tid] = (int(tid) < cnt) ? a.g_w[t + int(tid)] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float reg_acc[16];
#pragma unroll
    for (int lr = 0; lr < 16; ++lr) reg_acc[lr] = 0.0f;

    for (int b = 0; b < nblk; ++b) {
      const int k0 = b << 5;
      for (int idx4 = int(tid); idx4 < 64 * 8; idx4 += 256) {
        const int r = idx4 >> 3;
        const int c4 = (idx4 & 7) << 2;
        const int mi = s_m[r];
        const int gk = k0 + c4;
        half4 v4 = half4(0.0h);
        if (mi >= 0 && gk + 3 < a.K) {
          v4 = *((device const half4*)(a.act_in +
              (ulong(mi) * ulong(a.top_k) + ulong(s_sl[r])) * ulong(a.K) + ulong(gk)));
        } else if (mi >= 0 && gk < a.K) {
          device const half* xp = a.act_in + (ulong(mi) * ulong(a.top_k) + ulong(s_sl[r])) * ulong(a.K);
          v4 = half4(xp[gk],
                     (gk + 1 < a.K) ? xp[gk + 1] : 0.0h,
                     (gk + 2 < a.K) ? xp[gk + 2] : 0.0h,
                     (gk + 3 < a.K) ? xp[gk + 3] : 0.0h);
        }
        *((threadgroup half4*)(sX + r * 36 + c4)) = v4;
      }

      const int gn = wg_n + wr;
      if (gn < a.N) {
        const uint q1 = ((device const uint*)(eqs + ulong(gn) * ulong(nblk) * 16ul + ulong(b) * 16ul))[wu];
        half4 lo, hi;
        ncm_unpack_mxfp4_u32_exact_h4(q1, lo, hi);
        *((threadgroup half4*)(sW + wr * 36 + wu * 4))      = lo;
        *((threadgroup half4*)(sW + wr * 36 + wu * 4 + 16)) = hi;
        if (wu == 0) sSc[wr] = ncm_mxfp4_full_scale(esc[ulong(gn) * ulong(a.sc_row_stride) + ulong(b)]);
      } else {
        *((threadgroup half4*)(sW + wr * 36 + wu * 4))      = half4(0.0h);
        *((threadgroup half4*)(sW + wr * 36 + wu * 4 + 16)) = half4(0.0h);
        if (wu == 0) sSc[wr] = 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      simdgroup_float8x8 blk_acc[2][4];
#pragma unroll
      for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int in = 0; in < 4; ++in) blk_acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
#pragma unroll
      for (int ks = 0; ks < 32; ks += 8) {
        simdgroup_half8x8 fa0, fa1;
        simdgroup_load(fa0, sX + (wm + 0) * 36 + ks, 36, ulong2(0, 0), false);
        simdgroup_load(fa1, sX + (wm + 8) * 36 + ks, 36, ulong2(0, 0), false);
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, sW + (wn + in * 8) * 36 + ks, 36, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(blk_acc[0][in], fa0, fb, blk_acc[0][in]);
          simdgroup_multiply_accumulate(blk_acc[1][in], fa1, fb, blk_acc[1][in]);
        }
      }
#pragma unroll
      for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int in = 0; in < 4; ++in) {
          simdgroup_store(blk_acc[im][in], sC_sg + (im * 8) * 32 + in * 8, 32, ulong2(0, 0), false);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      const float ws = sSc[wn + int(lane)];
#pragma unroll
      for (int lr = 0; lr < 16; ++lr) {
        reg_acc[lr] = fma(sC_sg[lr * 32 + int(lane)], ws, reg_acc[lr]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int gn_o = wg_n + wn + int(lane);
    if (gn_o < a.N) {
#pragma unroll
      for (int lr = 0; lr < 16; ++lr) {
        const int r = wm + lr;
        if (r < cnt) {
          device float* dst = a.lat_partial + (ulong(s_m[r]) * ulong(a.top_k) +
                                               ulong(s_sl[r])) * ulong(a.N);
          dst[gn_o] = reg_acc[lr] * s_w[r];
        }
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

// ============================================================================
// Native Zero-LDS FITQ2 ("FM2E" / "FTQ2") Routed MoE Kernels (t2p5 / t3 / t3p5)
//   - Zero-barrier in-register H_128 = H_32 x H_4 pre-rotation (`k_ncm_fitq2_prep_act`)
//   - Zero-modulo specialized t3p5 & t3 1-row decoders (2-3 u32 loads/row)
//   - 100% lane-utilized FP16-dot decode (`k_ncm_fitq2_moe_w1_crelu2`, `w2_accum`)
//   - Persistent-register AMX `simdgroup_half8x8` grouped MoE (`w1_grouped`, `w2_grouped`)
// ============================================================================

struct NcmFm2eEntry {
  ulong byte_offset;
  uint  byte_len;
  uint  rows;
  uint  cols;
  uint  live_dim;
  uchar code_id;
  uchar pad[7];
};

inline uint ncm_fitq2_expected_tw(uint code_id) {
  return (code_id == 0u) ? 16u : ((code_id == 1u) ? 20u : ((code_id == 2u) ? 24u : 28u));
}

inline uint ncm_fitq2_ring_u32(device const uint* words, uint W, uint start_bit) {
  const uint w0 = start_bit >> 5u;
  const uint bo = start_bit & 31u;
  if (bo == 0u) return words[w0];
  const uint w1 = (w0 + 1u == W) ? 0u : (w0 + 1u);
  return (words[w0] << bo) | (words[w1] >> (32u - bo));
}

constant uint kNcmFitq2K0[4]   = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint kNcmFitq2SyAv[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};

inline char4 ncm_fitq2_t3p5_step_i8x4(uint x_c, uint fw, uint p) {
  const uint A = x_c * kNcmFitq2K0[p];
  const uint c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
  const uint f = (fw >> (2u * p)) & 0x03030303u;
  const uint u = c + (f << 2u);
  return as_type<char4>((u + 0x6B6B6B6Bu) ^ 0x80808080u);
}

inline char4 ncm_fitq2_syav_step_i8x4(uint st, uint p) {
  const uint r1 = st * kNcmFitq2SyAv[p];
  const uint u = (r1 & 0x87878787u) * 0x11u + r1;
  return as_type<char4>(u ^ 0x80808080u);
}

// Generic Zero-LDS SWAR decode of 4 weights at (row r in 0..15, phase p in 0..3) into signed char4.
inline char4 ncm_fitq2_decode_step_i8x4(device const uint* tile_w, uint r, uint p, uint code_id) {
  const uint t = (r << 2u) | p;
  if (code_id == 3u) {
    uint start_bit = t * 6u + 366u;
    if (start_bit >= 384u) start_bit -= 384u;
    const uint x_c = ncm_fitq2_ring_u32(tile_w, 12u, start_bit) >> 8u;
    return ncm_fitq2_t3p5_step_i8x4(x_c, tile_w[12u + r], p);
  }
  const uint kS = (code_id == 0u) ? 8u : ((code_id == 1u) ? 10u : 12u);
  const uint W  = (code_id == 0u) ? 16u : ((code_id == 1u) ? 20u : 24u);
  const uint total_bits = 64u * kS;
  uint start_bit = (t + 1u) * kS + total_bits - 32u;
  if (start_bit >= total_bits) start_bit -= total_bits;
  return ncm_fitq2_syav_step_i8x4(ncm_fitq2_ring_u32(tile_w, W, start_bit), p);
}

// Zero-modulo, minimal-DRAM 1-row (16 weights = 4 x char4) decoder for t3p5 (code_id == 3).
// Reads ONLY 2-3 coarse u32 words + 1 fine u32 word per row (ZERO modulo, ZERO redundant loads).
inline void ncm_fitq2_decode_row_t3p5(
    device const uint* twp,
    uint r,
    thread char4& w0,
    thread char4& w1,
    thread char4& w2,
    thread char4& w3) {
  const uint sg = r >> 2u;
  const uint rr = r & 3u;
  const uint fw = twp[12u + r];
  uint xc0, xc1, xc2, xc3;
  if (rr == 0u) {
    const uint cw0 = twp[(sg == 0u) ? 11u : (3u * sg - 1u)];
    const uint cw1 = twp[3u * sg];
    const ulong p64 = (ulong(cw0) << 32u) | ulong(cw1);
    xc0 = uint(p64 >> 26u) & 0xFFFFFFu;
    xc1 = uint(p64 >> 20u) & 0xFFFFFFu;
    xc2 = uint(p64 >> 14u) & 0xFFFFFFu;
    xc3 = uint(p64 >> 8u)  & 0xFFFFFFu;
  } else if (rr == 1u) {
    const uint cw1 = twp[3u * sg];
    const uint cw2 = twp[3u * sg + 1u];
    const ulong p64 = (ulong(cw1) << 32u) | ulong(cw2);
    xc0 = uint(p64 >> 34u) & 0xFFFFFFu;
    xc1 = uint(p64 >> 28u) & 0xFFFFFFu;
    xc2 = uint(p64 >> 22u) & 0xFFFFFFu;
    xc3 = uint(p64 >> 16u) & 0xFFFFFFu;
  } else if (rr == 2u) {
    const uint cw1 = twp[3u * sg];
    const uint cw2 = twp[3u * sg + 1u];
    const uint cw3 = twp[3u * sg + 2u];
    const ulong m64 = (ulong(cw1) << 32u) | ulong(cw2);
    const ulong l64 = (ulong(cw2) << 32u) | ulong(cw3);
    xc0 = uint(m64 >> 10u) & 0xFFFFFFu;
    xc1 = uint(l64 >> 36u) & 0xFFFFFFu;
    xc2 = uint(l64 >> 30u) & 0xFFFFFFu;
    xc3 = uint(l64 >> 24u) & 0xFFFFFFu;
  } else {
    const uint cw2 = twp[3u * sg + 1u];
    const uint cw3 = twp[3u * sg + 2u];
    const ulong l64 = (ulong(cw2) << 32u) | ulong(cw3);
    xc0 = uint(l64 >> 18u) & 0xFFFFFFu;
    xc1 = uint(l64 >> 12u) & 0xFFFFFFu;
    xc2 = uint(l64 >> 6u)  & 0xFFFFFFu;
    xc3 = uint(l64)        & 0xFFFFFFu;
  }
  w0 = ncm_fitq2_t3p5_step_i8x4(xc0, fw, 0u);
  w1 = ncm_fitq2_t3p5_step_i8x4(xc1, fw, 1u);
  w2 = ncm_fitq2_t3p5_step_i8x4(xc2, fw, 2u);
  w3 = ncm_fitq2_t3p5_step_i8x4(xc3, fw, 3u);
}

// Zero-modulo, minimal-DRAM 1-row (16 weights = 4 x char4) decoder for t3 (code_id == 2).
// Reads ONLY 3 u32 words per row (ZERO modulo, ZERO redundant loads).
inline void ncm_fitq2_decode_row_t3(
    device const uint* twp,
    uint r,
    thread char4& w0,
    thread char4& w1,
    thread char4& w2,
    thread char4& w3) {
  const uint sg = r >> 2u;
  const uint rr = r & 3u;
  const uint base = 6u * sg;
  uint st0, st1, st2, st3;
  if (rr == 0u) {
    const uint c0 = twp[(sg == 0u) ? 23u : (base - 1u)];
    const uint c1 = twp[base];
    const uint c2 = twp[base + 1u];
    const ulong p0 = (ulong(c0) << 32u) | ulong(c1);
    const ulong p1 = (ulong(c1) << 32u) | ulong(c2);
    st0 = uint(p0 >> 20u);
    st1 = uint(p0 >> 8u);
    st2 = uint(p1 >> 28u);
    st3 = uint(p1 >> 16u);
  } else if (rr == 1u) {
    const uint c1 = twp[base];
    const uint c2 = twp[base + 1u];
    const uint c3 = twp[base + 2u];
    const ulong p1 = (ulong(c1) << 32u) | ulong(c2);
    const ulong p2 = (ulong(c2) << 32u) | ulong(c3);
    st0 = uint(p1 >> 4u);
    st1 = uint(p2 >> 24u);
    st2 = uint(p2 >> 12u);
    st3 = c3;
  } else if (rr == 2u) {
    const uint c3 = twp[base + 2u];
    const uint c4 = twp[base + 3u];
    const uint c5 = twp[base + 4u];
    const ulong p3 = (ulong(c3) << 32u) | ulong(c4);
    const ulong p4 = (ulong(c4) << 32u) | ulong(c5);
    st0 = uint(p3 >> 20u);
    st1 = uint(p3 >> 8u);
    st2 = uint(p4 >> 28u);
    st3 = uint(p4 >> 16u);
  } else {
    const uint c4 = twp[base + 3u];
    const uint c5 = twp[base + 4u];
    const uint c6 = twp[base + 5u];
    const ulong p4 = (ulong(c4) << 32u) | ulong(c5);
    const ulong p5 = (ulong(c5) << 32u) | ulong(c6);
    st0 = uint(p4 >> 4u);
    st1 = uint(p5 >> 24u);
    st2 = uint(p5 >> 12u);
    st3 = c6;
  }
  w0 = ncm_fitq2_syav_step_i8x4(st0, 0u);
  w1 = ncm_fitq2_syav_step_i8x4(st1, 1u);
  w2 = ncm_fitq2_syav_step_i8x4(st2, 2u);
  w3 = ncm_fitq2_syav_step_i8x4(st3, 3u);
}

inline float ncm_fitq2_dot16_h4(
    char4 w0, char4 w1, char4 w2, char4 w3,
    half4 x0, half4 x1, half4 x2, half4 x3) {
  float4 acc = float4(w0) * float4(x0);
  acc = fma(float4(w1), float4(x1), acc);
  acc = fma(float4(w2), float4(x2), acc);
  acc = fma(float4(w3), float4(x3), acc);
  return (acc.x + acc.y) + (acc.z + acc.w);
}

// Zero-barrier, zero-SRAM exact normalized 128-wide FWHT (H_128 = H_32 x H_4) in 1 simdgroup.
// Lane `lane` (0..31) holds contiguous elements [4*lane + 0..3].
inline void ncm_fitq2_had128_sg(thread float4& v, uint lane) {
  const float a0 = v.x + v.y, a1 = v.x - v.y;
  const float a2 = v.z + v.w, a3 = v.z - v.w;
  v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
#pragma unroll
  for (ushort mask = 1u; mask < 32u; mask <<= 1u) {
    const float o0 = simd_shuffle_xor(v.x, mask);
    const float o1 = simd_shuffle_xor(v.y, mask);
    const float o2 = simd_shuffle_xor(v.z, mask);
    const float o3 = simd_shuffle_xor(v.w, mask);
    const bool hi = (lane & mask) != 0u;
    v.x = hi ? (o0 - v.x) : (v.x + o0);
    v.y = hi ? (o1 - v.y) : (v.y + o1);
    v.z = hi ? (o2 - v.z) : (v.z + o2);
    v.w = hi ? (o3 - v.w) : (v.w + o3);
  }
  v *= 0.08838834764831845f; // 1 / sqrt(128)
}

struct NcmFitq2PrepActArgs {
  device const uchar* fm2e_blob;
  device const float* X_f32;        // [M, K_stride] when is_f32_in != 0
  device const half*  X_h16;        // [M, top_k, K_stride] when is_f32_in == 0
  device const int*   topk_ids;     // [M, top_k]
  device half*        X_rot_out;    // [M, top_k, K_stride]
  device float*       X_sum_out;    // [M, top_k]
  int                 M;
  int                 top_k;
  int                 K_stride;
  int                 is_f32_in;    // 1 = W1 (X_lat f32), 0 = W2 (act_in half + live_dim mask)
};

// Shared zero-barrier FWHT pre-rotation for BOTH W1 and W2 (and BOTH decode and grouped AMX).
// Grid: (top_k, M, 1), Block: 256 (8 simdgroups).
kernel void k_ncm_fitq2_prep_act(
    constant NcmFitq2PrepActArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int slot_k = int(tgid.x);
  const int m = int(tgid.y);
  if (m >= a.M || slot_k >= a.top_k) return;

  const ulong pair_idx = ulong(m) * ulong(a.top_k) + ulong(slot_k);
  const int eid = a.topk_ids[pair_idx];
  device const NcmFm2eEntry* dir = (device const NcmFm2eEntry*)(a.fm2e_blob + 16u);
  const NcmFm2eEntry ent = dir[eid];
  device const uchar* ftq = a.fm2e_blob + ent.byte_offset;
  const uint tw = ncm_fitq2_expected_tw(uint(ent.code_id));
  const uint tr = ent.rows >> 4u;
  const uint tc = ent.cols >> 4u;
  const uint n_sb = ent.cols >> 7u;
  const ulong tiles_bytes = ulong(tr) * ulong(tc) * ulong(tw) * 4ul;
  const ulong scales_off  = (32ul + tiles_bytes + 31ul) & ~31ul;
  device const uchar* suh = ftq + scales_off + ulong(ent.rows) * 4ul;
  const bool has_suh = (ftq[7] & 1u) != 0u;

  device half* dst = a.X_rot_out + pair_idx * ulong(a.K_stride);
  device const float* xf = (a.is_f32_in != 0) ? (a.X_f32 + ulong(m) * ulong(a.K_stride)) : nullptr;
  device const half*  xh = (a.is_f32_in == 0) ? (a.X_h16 + pair_idx * ulong(a.K_stride)) : nullptr;

  float sg_sum = 0.0f;
  for (uint sb = sg; sb < n_sb; sb += 8u) {
    const uint c0 = sb * 128u + lane * 4u;
    float4 v;
    if (a.is_f32_in != 0) {
      v = *((device const float4*)(xf + c0));
    } else {
      const half4 h4 = *((device const half4*)(xh + c0));
      v = float4(
          (c0 + 0u < ent.live_dim) ? float(h4.x) : 0.0f,
          (c0 + 1u < ent.live_dim) ? float(h4.y) : 0.0f,
          (c0 + 2u < ent.live_dim) ? float(h4.z) : 0.0f,
          (c0 + 3u < ent.live_dim) ? float(h4.w) : 0.0f);
    }
    if (has_suh) {
      const uint bits = (uint(suh[c0 >> 3u]) >> (c0 & 7u)) & 0xFu;
      if (bits & 1u) v.x = -v.x;
      if (bits & 2u) v.y = -v.y;
      if (bits & 4u) v.z = -v.z;
      if (bits & 8u) v.w = -v.w;
      ncm_fitq2_had128_sg(v, lane);
    }
    *((device half4*)(dst + c0)) = half4(v);
    sg_sum += simd_sum((v.x + v.y) + (v.z + v.w));
  }

  threadgroup float s_sums[8];
  if (lane == 0u) s_sums[sg] = sg_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    a.X_sum_out[pair_idx] =
        ((s_sums[0] + s_sums[1]) + (s_sums[2] + s_sums[3])) +
        ((s_sums[4] + s_sums[5]) + (s_sums[6] + s_sums[7]));
  }
}

struct NcmFitq2MoeW1Args {
  device const uchar* fm2e_blob;
  device const half*  X_rot;       // [M, top_k, K] pre-rotated by k_ncm_fitq2_prep_act
  device const float* X_sum;       // [M, top_k]
  device const int*   topk_ids;    // [M, top_k]
  device half*        act_out;     // [M, top_k, max_N]
  int                 M;
  int                 top_k;
  int                 max_N;
  int                 K;           // 768 (multiple of 128)
  float               clamp_scale;
};

// Decode Zero-LDS FITQ2 MoE W1 + CReLU2 + dead-neuron skip (2 row-tiles = 32 rows/TG, 100% lane util).
// Grid: (ceil(max_N / 32), top_k, M), Block: 128 (4 simdgroups).
kernel void k_ncm_fitq2_moe_w1_crelu2(
    constant NcmFitq2MoeW1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r_tile0 = int(tgid.x) * 2;
  const int r0 = r_tile0 * 16;
  const int slot_k = int(tgid.y);
  const int m = int(tgid.z);
  if (m >= a.M || slot_k >= a.top_k || r0 >= a.max_N) return;

  const ulong pair_idx = ulong(m) * ulong(a.top_k) + ulong(slot_k);
  const int eid = a.topk_ids[pair_idx];
  device const NcmFm2eEntry* dir = (device const NcmFm2eEntry*)(a.fm2e_blob + 16u);
  const NcmFm2eEntry ent = dir[eid];
  device half* dst = a.act_out + pair_idx * ulong(a.max_N);

  if (uint(r0) >= ent.rows) {
    if (tid < 32u && r0 + int(tid) < a.max_N) dst[r0 + int(tid)] = 0.0h;
    return;
  }

  device const uchar* ftq = a.fm2e_blob + ent.byte_offset;
  const uint code_id = uint(ent.code_id);
  const uint tw = ncm_fitq2_expected_tw(code_id);
  const uint tr = ent.rows >> 4u;
  const uint tc = ent.cols >> 4u;
  const ulong tiles_bytes = ulong(tr) * ulong(tc) * ulong(tw) * 4ul;
  const ulong scales_off  = (32ul + tiles_bytes + 31ul) & ~31ul;
  device const uint*  tiles = (device const uint*)(ftq + 32u);
  device const float* s_eff = (device const float*)(ftq + scales_off);
  const float bias_i8 = (code_id == 3u) ? 0.0f : (128.0f - 32347.0f / 256.0f);

  // Zero-LDS, zero-barrier, ZERO-DIVERGENCE lane mapping:
  // lr = (lane & 3u) * 4u + sg makes rr = lr & 3u == sg UNIFORM across all 32 lanes
  // of every simdgroup, eliminating 4-way branch divergence in t3p5 and t3 decoders!
  device const half* xr = a.X_rot + pair_idx * ulong(a.K);
  const uint local_t = lane >> 2u;
  const uint lr = (lane & 3u) * 4u + sg;
  const bool has_rt1 = (uint(r0 + 16) < ent.rows);
  float acc0 = 0.0f;
  float acc1 = 0.0f;

  device const uint* row_base0 = tiles + ulong(r_tile0) * ulong(tc) * ulong(tw);
  device const uint* row_base1 = row_base0 + ulong(tc) * ulong(tw);

  if (code_id == 3u) {
    for (uint c_tile = local_t; c_tile < tc; c_tile += 8u) {
      const uint x_off = c_tile * 16u;
      const half4 x0 = *((device const half4*)(xr + x_off + 0u));
      const half4 x1 = *((device const half4*)(xr + x_off + 4u));
      const half4 x2 = *((device const half4*)(xr + x_off + 8u));
      const half4 x3 = *((device const half4*)(xr + x_off + 12u));
      char4 w0, w1, w2, w3;
      ncm_fitq2_decode_row_t3p5(row_base0 + ulong(c_tile) * 28ul, lr, w0, w1, w2, w3);
      acc0 += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
      if (has_rt1) {
        ncm_fitq2_decode_row_t3p5(row_base1 + ulong(c_tile) * 28ul, lr, w0, w1, w2, w3);
        acc1 += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
      }
    }
  } else if (code_id == 2u) {
    for (uint c_tile = local_t; c_tile < tc; c_tile += 8u) {
      const uint x_off = c_tile * 16u;
      const half4 x0 = *((device const half4*)(xr + x_off + 0u));
      const half4 x1 = *((device const half4*)(xr + x_off + 4u));
      const half4 x2 = *((device const half4*)(xr + x_off + 8u));
      const half4 x3 = *((device const half4*)(xr + x_off + 12u));
      char4 w0, w1, w2, w3;
      ncm_fitq2_decode_row_t3(row_base0 + ulong(c_tile) * 24ul, lr, w0, w1, w2, w3);
      acc0 += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
      if (has_rt1) {
        ncm_fitq2_decode_row_t3(row_base1 + ulong(c_tile) * 24ul, lr, w0, w1, w2, w3);
        acc1 += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
      }
    }
  } else {
    for (uint c_tile = local_t; c_tile < tc; c_tile += 8u) {
      const uint x_off = c_tile * 16u;
      const half4 x0 = *((device const half4*)(xr + x_off + 0u));
      const half4 x1 = *((device const half4*)(xr + x_off + 4u));
      const half4 x2 = *((device const half4*)(xr + x_off + 8u));
      const half4 x3 = *((device const half4*)(xr + x_off + 12u));
      device const uint* twp0 = row_base0 + ulong(c_tile) * ulong(tw);
      acc0 += ncm_fitq2_dot16_h4(
          ncm_fitq2_decode_step_i8x4(twp0, lr, 0u, code_id),
          ncm_fitq2_decode_step_i8x4(twp0, lr, 1u, code_id),
          ncm_fitq2_decode_step_i8x4(twp0, lr, 2u, code_id),
          ncm_fitq2_decode_step_i8x4(twp0, lr, 3u, code_id), x0, x1, x2, x3);
      if (has_rt1) {
        device const uint* twp1 = row_base1 + ulong(c_tile) * ulong(tw);
        acc1 += ncm_fitq2_dot16_h4(
            ncm_fitq2_decode_step_i8x4(twp1, lr, 0u, code_id),
            ncm_fitq2_decode_step_i8x4(twp1, lr, 1u, code_id),
            ncm_fitq2_decode_step_i8x4(twp1, lr, 2u, code_id),
            ncm_fitq2_decode_step_i8x4(twp1, lr, 3u, code_id), x0, x1, x2, x3);
      }
    }
  }

  // Reduce across the 8 tile lanes (stride 4, 8, 16) for each rr in 0..3.
  acc0 += simd_shuffle_xor(acc0, 4u);
  acc0 += simd_shuffle_xor(acc0, 8u);
  acc0 += simd_shuffle_xor(acc0, 16u);
  acc1 += simd_shuffle_xor(acc1, 4u);
  acc1 += simd_shuffle_xor(acc1, 8u);
  acc1 += simd_shuffle_xor(acc1, 16u);

  if (local_t == 0u) {
    const float xsum_b = (bias_i8 != 0.0f) ? (bias_i8 * a.X_sum[pair_idx]) : 0.0f;
    const float inv_c = 1.0f / a.clamp_scale;
    const uint row0 = uint(r0) + lr;
    if (row0 < uint(a.max_N)) {
      if (row0 < ent.live_dim) {
        dst[row0] = half(ncm_clamped_relu2((acc0 + xsum_b) * s_eff[row0], a.clamp_scale, inv_c));
      } else {
        dst[row0] = 0.0h;
      }
    }
    const uint row1 = uint(r0 + 16) + lr;
    if (row1 < uint(a.max_N)) {
      if (has_rt1 && row1 < ent.live_dim) {
        dst[row1] = half(ncm_clamped_relu2((acc1 + xsum_b) * s_eff[row1], a.clamp_scale, inv_c));
      } else {
        dst[row1] = 0.0h;
      }
    }
  }
}

struct NcmFitq2MoeW2Args {
  device const uchar* fm2e_blob;
  device const half*  X_rot;        // [M, top_k, max_K] pre-rotated by k_ncm_fitq2_prep_act
  device const float* X_sum;        // [M, top_k]
  device const int*   topk_ids;     // [M, top_k]
  device const float* topk_weights; // [M, top_k]
  device float*       lat_partial;  // [M, top_k, N]
  int                 M;
  int                 top_k;
  int                 N;            // 768
  int                 max_K;        // 4096
};

// Decode Zero-LDS, ZERO-BARRIER, ZERO-SRAM FITQ2 MoE W2 (100% lane util on every pruned ent.cols).
// Grid: (ceil(N / 16), top_k, M), Block: 128 (4 simdgroups x 4 rows = 16 rows/TG).
kernel void k_ncm_fitq2_moe_w2_accum(
    constant NcmFitq2MoeW2Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r_tile = int(tgid.x);
  const int r0 = r_tile * 16;
  const int slot_k = int(tgid.y);
  const int m = int(tgid.z);
  if (m >= a.M || slot_k >= a.top_k || r0 >= a.N) return;

  const ulong pair_idx = ulong(m) * ulong(a.top_k) + ulong(slot_k);
  const int eid = a.topk_ids[pair_idx];
  const float wk = a.topk_weights[pair_idx];
  device const NcmFm2eEntry* dir = (device const NcmFm2eEntry*)(a.fm2e_blob + 16u);
  const NcmFm2eEntry ent = dir[eid];
  device const uchar* ftq = a.fm2e_blob + ent.byte_offset;
  const uint code_id = uint(ent.code_id);
  const uint tw = ncm_fitq2_expected_tw(code_id);
  const uint tr = ent.rows >> 4u;
  const uint tc = ent.cols >> 4u;
  const ulong tiles_bytes = ulong(tr) * ulong(tc) * ulong(tw) * 4ul;
  const ulong scales_off  = (32ul + tiles_bytes + 31ul) & ~31ul;
  device const uint*  tiles = (device const uint*)(ftq + 32u);
  device const float* s_eff = (device const float*)(ftq + scales_off);
  const float bias_i8 = (code_id == 3u) ? 0.0f : (128.0f - 32347.0f / 256.0f);

  device const half* xk = a.X_rot + pair_idx * ulong(a.max_K);
  device const uint* row_base = tiles + ulong(r_tile) * ulong(tc) * ulong(tw);

  // Zero-divergence lane mapping: rr = lr & 3u == sg is UNIFORM across every simdgroup!
  const uint local_t = lane >> 2u;
  const uint lr = (lane & 3u) * 4u + sg;
  float acc = 0.0f;

  if (code_id == 3u) {
    for (uint c_tile = local_t; c_tile < tc; c_tile += 8u) {
      const uint x_off = c_tile * 16u;
      const half4 x0 = *((device const half4*)(xk + x_off + 0u));
      const half4 x1 = *((device const half4*)(xk + x_off + 4u));
      const half4 x2 = *((device const half4*)(xk + x_off + 8u));
      const half4 x3 = *((device const half4*)(xk + x_off + 12u));
      char4 w0, w1, w2, w3;
      ncm_fitq2_decode_row_t3p5(row_base + ulong(c_tile) * 28ul, lr, w0, w1, w2, w3);
      acc += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
    }
  } else if (code_id == 2u) {
    for (uint c_tile = local_t; c_tile < tc; c_tile += 8u) {
      const uint x_off = c_tile * 16u;
      const half4 x0 = *((device const half4*)(xk + x_off + 0u));
      const half4 x1 = *((device const half4*)(xk + x_off + 4u));
      const half4 x2 = *((device const half4*)(xk + x_off + 8u));
      const half4 x3 = *((device const half4*)(xk + x_off + 12u));
      char4 w0, w1, w2, w3;
      ncm_fitq2_decode_row_t3(row_base + ulong(c_tile) * 24ul, lr, w0, w1, w2, w3);
      acc += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
    }
  } else {
    for (uint c_tile = local_t; c_tile < tc; c_tile += 8u) {
      const uint x_off = c_tile * 16u;
      const half4 x0 = *((device const half4*)(xk + x_off + 0u));
      const half4 x1 = *((device const half4*)(xk + x_off + 4u));
      const half4 x2 = *((device const half4*)(xk + x_off + 8u));
      const half4 x3 = *((device const half4*)(xk + x_off + 12u));
      device const uint* twp = row_base + ulong(c_tile) * ulong(tw);
      acc += ncm_fitq2_dot16_h4(
          ncm_fitq2_decode_step_i8x4(twp, lr, 0u, code_id),
          ncm_fitq2_decode_step_i8x4(twp, lr, 1u, code_id),
          ncm_fitq2_decode_step_i8x4(twp, lr, 2u, code_id),
          ncm_fitq2_decode_step_i8x4(twp, lr, 3u, code_id), x0, x1, x2, x3);
    }
  }

  acc += simd_shuffle_xor(acc, 4u);
  acc += simd_shuffle_xor(acc, 8u);
  acc += simd_shuffle_xor(acc, 16u);

  if (local_t == 0u) {
    const uint row = uint(r0) + lr;
    if (row < uint(a.N)) {
      const float xsum_b = (bias_i8 != 0.0f) ? (bias_i8 * a.X_sum[pair_idx]) : 0.0f;
      device float* dst = a.lat_partial + pair_idx * ulong(a.N);
      dst[row] = (acc + xsum_b) * s_eff[row] * wk;
    }
  }
}

struct NcmFitq2MoeGroupedArgs {
  device const uchar* fm2e_blob;
  device const half*  X_rot;       // [M, top_k, K_stride]
  device const float* X_sum;       // [M, top_k]
  device const int*   g_off;       // [E + 1]
  device const int*   g_m;         // [M * top_k]
  device const int*   g_slot;      // [M * top_k]
  device const float* g_w;         // [M * top_k] (used by W2)
  device half*        act_out;     // W1 output [M, top_k, max_N]
  device float*       lat_partial; // W2 output [M, top_k, N]
  int                 top_k;
  int                 N_stride;
  int                 K_stride;
  float               clamp_scale; // > 0 => W1 + CReLU2 + live_dim mask; <= 0 => W2 * g_w
};

// Persistent-register AMX `simdgroup_half8x8` Grouped MoE for BOTH W1 and W2!
// Only ~10 KiB SRAM (aliases sX+sW with 8-KiB epilogue buffer), ZERO per-block sC store/scale!
// Grid: (ceil(N_stride / 64), E, 1), Block: 256 (8 simdgroups).
kernel void k_ncm_fitq2_moe_grouped(
    constant NcmFitq2MoeGroupedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int eid = int(tgid.y);
  const int t0 = a.g_off[eid];
  const int t1 = a.g_off[eid + 1];
  if (t0 >= t1) return;

  const int wg_n = int(tgid.x) * 64;
  if (wg_n >= a.N_stride) return;

  device const NcmFm2eEntry* dir = (device const NcmFm2eEntry*)(a.fm2e_blob + 16u);
  const NcmFm2eEntry ent = dir[eid];
  const bool is_w1 = (a.clamp_scale > 0.0f);

  // Dead-neuron early exit on W1: zero tail rows for all routed tokens without touching weight DRAM.
  if (is_w1 && uint(wg_n) >= ent.rows) {
    for (int t = t0; t < t1; ++t) {
      if (tid < 64u && wg_n + int(tid) < a.N_stride) {
        const ulong pidx = ulong(a.g_m[t]) * ulong(a.top_k) + ulong(a.g_slot[t]);
        a.act_out[pidx * ulong(a.N_stride) + ulong(wg_n + int(tid))] = 0.0h;
      }
    }
    return;
  }

  device const uchar* ftq = a.fm2e_blob + ent.byte_offset;
  const uint code_id = uint(ent.code_id);
  const uint tw = ncm_fitq2_expected_tw(code_id);
  const uint tr = ent.rows >> 4u;
  const uint tc = ent.cols >> 4u;
  const uint n_cpair = tc >> 1u; // K/32 (multiple of 4 since cols % 128 == 0)
  const ulong tiles_bytes = ulong(tr) * ulong(tc) * ulong(tw) * 4ul;
  const ulong scales_off  = (32ul + tiles_bytes + 31ul) & ~31ul;
  device const uint*  tiles = (device const uint*)(ftq + 32u);
  device const float* s_eff = (device const float*)(ftq + scales_off);
  const float bias_i8 = (code_id == 3u) ? 0.0f : (128.0f - 32347.0f / 256.0f);
  const float inv_c = is_w1 ? (1.0f / a.clamp_scale) : 0.0f;

  // 9,216 B aliased SRAM: during K-loop holds sX[64*36] + sW[64*36]; in epilogue holds sC[8*256].
  threadgroup uint  smem[2304];
  threadgroup half*  sX = (threadgroup half*)smem;
  threadgroup half*  sW = (threadgroup half*)(smem + 1152);
  threadgroup float* sC_sg = ((threadgroup float*)smem) + int(sg) * 256;
  threadgroup int   s_m[64];
  threadgroup int   s_sl[64];
  threadgroup float s_w[64];
  threadgroup float s_xs[64];

  const int wm = int(sg >> 1u) * 16;
  const int wn = int(sg & 1u) * 32;

  for (int t = t0; t < t1; t += 64) {
    const int cnt = min(64, t1 - t);
    if (tid < 64u) {
      if (int(tid) < cnt) {
        const int mi = a.g_m[t + int(tid)];
        const int sl = a.g_slot[t + int(tid)];
        s_m[tid] = mi;
        s_sl[tid] = sl;
        s_w[tid] = is_w1 ? 1.0f : a.g_w[t + int(tid)];
        s_xs[tid] = (bias_i8 != 0.0f) ? (bias_i8 * a.X_sum[ulong(mi) * ulong(a.top_k) + ulong(sl)]) : 0.0f;
      } else {
        s_m[tid] = -1;
        s_sl[tid] = 0;
        s_w[tid] = 0.0f;
        s_xs[tid] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 blk_acc[2][4];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        blk_acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
    }

    // Pre-zero unused sX rows once per 64-token tile, then load only cnt active rows inside K-loop!
    for (uint idx4 = tid; idx4 < 64u * 8u; idx4 += 256u) {
      const uint r = idx4 >> 3u;
      if (int(r) >= cnt) {
        *((threadgroup half4*)(sX + r * 36u + ((idx4 & 7u) << 2u))) = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Overlapped zero-duplicate sW + sX load: tid < 128 decodes sW (64 rows x 2 col-tiles ONCE!),
    // tid >= 128 loads only cnt active rows of sX simultaneously before ONE barrier!
    const uint x_active_n4 = uint(cnt) * 8u;
    for (uint cp = 0u; cp < n_cpair; ++cp) {
      if (tid < 128u) {
        const uint wr = tid >> 1u;      // 0..63
        const uint ct_loc = tid & 1u;   // 0..1
        const uint gn = uint(wg_n) + wr;
        if (gn < ent.rows) {
          const uint rt = gn >> 4u;
          const uint lr = gn & 15u;
          const uint ct = (cp << 1u) + ct_loc;
          device const uint* twp = tiles + (ulong(rt) * ulong(tc) + ulong(ct)) * ulong(tw);
          char4 w0, w1, w2, w3;
          if (code_id == 3u) {
            ncm_fitq2_decode_row_t3p5(twp, lr, w0, w1, w2, w3);
          } else if (code_id == 2u) {
            ncm_fitq2_decode_row_t3(twp, lr, w0, w1, w2, w3);
          } else {
            w0 = ncm_fitq2_decode_step_i8x4(twp, lr, 0u, code_id);
            w1 = ncm_fitq2_decode_step_i8x4(twp, lr, 1u, code_id);
            w2 = ncm_fitq2_decode_step_i8x4(twp, lr, 2u, code_id);
            w3 = ncm_fitq2_decode_step_i8x4(twp, lr, 3u, code_id);
          }
          threadgroup half* dstw = sW + wr * 36u + ct_loc * 16u;
          *((threadgroup half4*)(dstw + 0u))  = half4(w0);
          *((threadgroup half4*)(dstw + 4u))  = half4(w1);
          *((threadgroup half4*)(dstw + 8u))  = half4(w2);
          *((threadgroup half4*)(dstw + 12u)) = half4(w3);
        } else {
          threadgroup half* dstw = sW + wr * 36u + ct_loc * 16u;
          *((threadgroup half4*)(dstw + 0u))  = half4(0.0h);
          *((threadgroup half4*)(dstw + 4u))  = half4(0.0h);
          *((threadgroup half4*)(dstw + 8u))  = half4(0.0h);
          *((threadgroup half4*)(dstw + 12u)) = half4(0.0h);
        }
      } else {
        const uint k0 = cp << 5u;
        const uint xtid = tid - 128u;
        for (uint idx4 = xtid; idx4 < x_active_n4; idx4 += 128u) {
          const uint r = idx4 >> 3u;
          const uint c4 = (idx4 & 7u) << 2u;
          const ulong pidx = ulong(s_m[r]) * ulong(a.top_k) + ulong(s_sl[r]);
          *((threadgroup half4*)(sX + r * 36u + c4)) =
              *((device const half4*)(a.X_rot + pidx * ulong(a.K_stride) + ulong(k0 + c4)));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (wm < cnt) {
#pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
          simdgroup_half8x8 fa0, fa1;
          simdgroup_load(fa0, sX + (wm + 0) * 36 + ks, 36, ulong2(0, 0), false);
          if (wm + 8 < cnt) {
            simdgroup_load(fa1, sX + (wm + 8) * 36 + ks, 36, ulong2(0, 0), false);
          }
#pragma unroll
          for (int in = 0; in < 4; ++in) {
            simdgroup_half8x8 fb;
            simdgroup_load(fb, sW + (wn + in * 8) * 36 + ks, 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(blk_acc[0][in], fa0, fb, blk_acc[0][in]);
            if (wm + 8 < cnt) {
              simdgroup_multiply_accumulate(blk_acc[1][in], fa1, fb, blk_acc[1][in]);
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: reuse smem as sC[8*256], applying s_eff[gn_o] ONCE!
    const uint gn_o = uint(wg_n + wn + int(lane));
    const float se = (gn_o < ent.rows) ? s_eff[gn_o] : 0.0f;
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_store(blk_acc[im][in], sC_sg + in * 8, 32, ulong2(0, 0), false);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (gn_o < uint(a.N_stride)) {
#pragma unroll
        for (int lr = 0; lr < 8; ++lr) {
          const int r = wm + im * 8 + lr;
          if (r < cnt) {
            const ulong pidx = ulong(s_m[r]) * ulong(a.top_k) + ulong(s_sl[r]);
            const float y = (sC_sg[lr * 32 + int(lane)] + s_xs[r]) * se;
            if (is_w1) {
              a.act_out[pidx * ulong(a.N_stride) + ulong(gn_o)] =
                  (gn_o < ent.live_dim) ? half(ncm_clamped_relu2(y, a.clamp_scale, inv_c)) : 0.0h;
            } else {
              a.lat_partial[pidx * ulong(a.N_stride) + ulong(gn_o)] = y * s_w[r];
            }
          }
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---------------------------------------------------------------------------
// 13. Pixtral BF16 Vision Tower Kernels (NemoChonk-Nano 30L ViT + 2x2 Merge)
//     Clean-room Apache-2.0 Metal port matching pixtral_vision_kernels.hpp ABI.
//     Reuses k_muse_vis_bf16_wmma64 from metal_muse.metal for all linear ops.
// ---------------------------------------------------------------------------

constant float kPixAttnLog2E = 1.4426950408889634074f;

inline float pix_gelu_tanh(float x) {
  if (x > 10.0f) return x;
  if (x < -10.0f) return 0.0f;
  const float x3 = x * x * x;
  return 0.5f * x * (1.0f + precise::tanh(0.79788456080286535588f * (x + 0.044715f * x3)));
}

inline float pix_rmsnorm_inv256(
    float local_sq,
    int D,
    float eps,
    threadgroup float* s_sq,
    uint lane,
    uint sg) {
  const float total_sq = metal_tg_sum256(local_sq, s_sq, lane, sg);
  return rsqrt(total_sq / float(D) + eps);
}

inline float pix_half_simd_max(float v) {
  v = max(v, simd_shuffle_xor(v, 8u));
  v = max(v, simd_shuffle_xor(v, 4u));
  v = max(v, simd_shuffle_xor(v, 2u));
  v = max(v, simd_shuffle_xor(v, 1u));
  return v;
}

inline float pix_half_simd_sum(float v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

struct PixtralRmsnormBf16Args {
  device float*        in_f32;
  device const float*  add_f32;
  device const ushort* norm_w;
  device ushort*       out_bf16;
  int                  S;
  int                  D;
  float                eps;
  int                  write_in_f32;
};

// 1. Row-wise RMSNorm (BF16 weight, no bias) with optional residual add and
//    optional in-place FP32 scaled writeback. Grid: (S, 1, 1), Block: (256, 1, 1).
kernel void k_pixtral_rmsnorm_bf16(
    constant PixtralRmsnormBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.x);
  if (r >= a.S) return;

  device float* xrow = a.in_f32 + ulong(r) * ulong(a.D);
  device const float* arow =
      (a.add_f32 != nullptr) ? (a.add_f32 + ulong(r) * ulong(a.D)) : nullptr;
  device ushort* yrow =
      (a.out_bf16 != nullptr) ? (a.out_bf16 + ulong(r) * ulong(a.D)) : nullptr;

  threadgroup float s_sq[8];
  float local_sq = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    float x = xrow[c];
    if (arow != nullptr) {
      x += arow[c];
      xrow[c] = x;
    }
    local_sq = fma(x, x, local_sq);
  }
  const float inv_rms = pix_rmsnorm_inv256(local_sq, a.D, a.eps, s_sq, lane, sg);
  for (int c = int(tid); c < a.D; c += 256) {
    const float y = xrow[c] * inv_rms * bf16_to_f32(a.norm_w[c]);
    if (a.write_in_f32 != 0) xrow[c] = y;
    if (yrow != nullptr) yrow[c] = f32_to_bf16(y);
  }
}

struct PixtralAttnHd128Args {
  device const float* q_f32;
  device const float* k_f32;
  device const float* v_f32;
  device ushort*      out_bf16;
  int                 S;
  int                 H;
  float               scale;
};

// 2. Bidirectional Full FlashAttention for head_dim = 128 (BR=32, BC=16).
//    Under __HAVE_BFLOAT__ (MSL 3.1+, Apple7-10), uses simdgroup_bfloat8x8 ->
//    simdgroup_float8x8 with exact FP32 online-softmax accumulation in sO[32][128]
//    (31,744 bytes TG SRAM <= 32 KiB). Falls back to blocked FP32 scalar attention
//    when __HAVE_BFLOAT__ is unavailable.
//    Grid: (ceil(S / 32), H, 1), Block: (128, 1, 1).
kernel void k_pixtral_attn_hd128_f32(
    constant PixtralAttnHd128Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  constexpr int kHd = 128;
  constexpr int kBr = 32;
  constexpr int kBc = 16;

  const int h = int(tgid.y);
  const int q_base = int(tgid.x) * kBr;
  if (h >= a.H || q_base >= a.S) return;

  const int row_stride = a.H * kHd;
  const int h_off = h * kHd;
  const int q_cnt = min(kBr, a.S - q_base);

#if defined(__HAVE_BFLOAT__)
  // Total TG SRAM: 8192 + 4096 + 2048 + 1024 + 16384 = 31,744 bytes.
  alignas(16) threadgroup bfloat sQ[kBr][kHd];
  alignas(16) threadgroup bfloat sKV[kBc][kHd];
  alignas(16) threadgroup float  sP[kBr][kBc];
  alignas(16) threadgroup bfloat sPb[kBr][kBc];
  alignas(16) threadgroup float  sO[kBr][kHd];

  const bfloat bf_zero = as_type<bfloat>(ushort(0u));
  const int sg_q_off = int(sg) * 8;
  const int q_elems = kBr * kHd;    // 4096 -> 32 elems/thread
  const int kv_elems = kBc * kHd;   // 2048 -> 16 elems/thread

  for (int idx = int(tid); idx < q_elems; idx += 128) {
    const int r = idx >> 7;
    const int d = idx & 127;
    sO[r][d] = 0.0f;
    if (r < q_cnt) {
      const ulong goff = ulong(q_base + r) * ulong(row_stride) + ulong(h_off + d);
      sQ[r][d] = bfloat(a.q_f32[goff] * a.scale);
    } else {
      sQ[r][d] = bf_zero;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Half-simd row pairing: lane>>4 picks even/odd row, lane&15 covers all 16 K cols.
  const int row_hi = int(lane >> 4u);
  const int c_loc = int(lane & 15u);
  float m_run[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
  float l_run[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int k0 = 0; k0 < a.S; k0 += kBc) {
    const int k_cnt = min(kBc, a.S - k0);
    // 1. Load K tile [16, 128] into sKV.
    for (int idx = int(tid); idx < kv_elems; idx += 128) {
      const int r = idx >> 7;
      const int d = idx & 127;
      if (r < k_cnt) {
        const ulong goff = ulong(k0 + r) * ulong(row_stride) + ulong(h_off + d);
        sKV[r][d] = bfloat(a.k_f32[goff]);
      } else {
        sKV[r][d] = bf_zero;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. S[8, 16] = Q[sg_q_off..+7, :] @ K^T via simdgroup_bfloat8x8 -> float8x8.
    simdgroup_float8x8 sc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 sc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int hb = 0; hb < 16; ++hb) {
      simdgroup_bfloat8x8 fq, fk0, fk1;
      simdgroup_load(fq, &sQ[sg_q_off][hb * 8], kHd, ulong2(0, 0), false);
      simdgroup_load(fk0, &sKV[0][hb * 8], kHd, ulong2(0, 0), true);
      simdgroup_load(fk1, &sKV[8][hb * 8], kHd, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(sc0, fq, fk0, sc0);
      simdgroup_multiply_accumulate(sc1, fq, fk1, sc1);
    }
    simdgroup_store(sc0, &sP[sg_q_off][0], kBc, ulong2(0, 0), false);
    simdgroup_store(sc1, &sP[sg_q_off][8], kBc, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Per-row online softmax (4 pairs x 2 rows per simdgroup).
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
      const int r_loc = rp * 2 + row_hi;
      const float sc_val = (c_loc < k_cnt) ? sP[sg_q_off + r_loc][c_loc] : -1e30f;
      const float m_tile = pix_half_simd_max(sc_val);
      const float m_new = max(m_run[rp], m_tile);
      const float alpha = exp2((m_run[rp] - m_new) * kPixAttnLog2E);
      const float p = (c_loc < k_cnt) ? exp2((sc_val - m_new) * kPixAttnLog2E) : 0.0f;
      l_run[rp] = l_run[rp] * alpha + pix_half_simd_sum(p);
      m_run[rp] = m_new;
      sPb[sg_q_off + r_loc][c_loc] = bfloat(p);
      if (alpha != 1.0f) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          sO[sg_q_off + r_loc][c_loc + j * 16] *= alpha;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Load V tile [16, 128] into sKV.
    for (int idx = int(tid); idx < kv_elems; idx += 128) {
      const int r = idx >> 7;
      const int d = idx & 127;
      if (r < k_cnt) {
        const ulong goff = ulong(k0 + r) * ulong(row_stride) + ulong(h_off + d);
        sKV[r][d] = bfloat(a.v_f32[goff]);
      } else {
        sKV[r][d] = bf_zero;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. O[sg_q_off..+7, :] += P[sg_q_off..+7, 0..15] @ V[0..15, :].
    simdgroup_bfloat8x8 fp0, fp1;
    simdgroup_load(fp0, &sPb[sg_q_off][0], kBc, ulong2(0, 0), false);
    simdgroup_load(fp1, &sPb[sg_q_off][8], kBc, ulong2(0, 0), false);
    for (int hb = 0; hb < 16; ++hb) {
      simdgroup_float8x8 o_tile;
      simdgroup_bfloat8x8 fv0, fv1;
      simdgroup_load(o_tile, &sO[sg_q_off][hb * 8], kHd, ulong2(0, 0), false);
      simdgroup_load(fv0, &sKV[0][hb * 8], kHd, ulong2(0, 0), false);
      simdgroup_load(fv1, &sKV[8][hb * 8], kHd, ulong2(0, 0), false);
      simdgroup_multiply_accumulate(o_tile, fp0, fv0, o_tile);
      simdgroup_multiply_accumulate(o_tile, fp1, fv1, o_tile);
      simdgroup_store(o_tile, &sO[sg_q_off][hb * 8], kHd, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 6. Normalize sO by l_run and write BF16 output.
#pragma unroll
  for (int rp = 0; rp < 4; ++rp) {
    const int r_loc = rp * 2 + row_hi;
    const int q_idx = q_base + sg_q_off + r_loc;
    if (q_idx >= a.S) continue;
    const float inv_l = (l_run[rp] > 0.0f) ? (1.0f / l_run[rp]) : 0.0f;
    device ushort* op = a.out_bf16 + ulong(q_idx) * ulong(row_stride) + ulong(h_off);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d = c_loc + j * 16;
      op[d] = f32_to_bf16(sO[sg_q_off + r_loc][d] * inv_l);
    }
  }
#else
  // Fallback when __HAVE_BFLOAT__ is unavailable: process 32 Q rows in 8x4 passes.
  threadgroup float sK[kBc][kHd + 4];
  threadgroup float sV[kBc][kHd + 4];

  for (int grp = 0; grp < kBr; grp += 4) {
    if (q_base + grp >= a.S) break;
    const int q_idx = q_base + grp + int(sg);
    const bool q_valid = (q_idx < a.S);

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (q_valid) {
      device const float* qp = a.q_f32 + ulong(q_idx) * ulong(row_stride) + ulong(h_off);
      for (int j = 0; j < 4; ++j) q_reg[j] = qp[int(lane) + j * 32] * a.scale;
    }
    float m_run = -1e30f;
    float l_run = 0.0f;

    for (int k0 = 0; k0 < a.S; k0 += kBc) {
      const int k_cnt = min(kBc, a.S - k0);
      for (int idx = int(tid); idx < kBc * kHd; idx += 128) {
        const int r = idx >> 7;
        const int d = idx & 127;
        if (r < k_cnt) {
          const ulong goff = ulong(k0 + r) * ulong(row_stride) + ulong(h_off + d);
          sK[r][d] = a.k_f32[goff];
          sV[r][d] = a.v_f32[goff];
        } else {
          sK[r][d] = 0.0f;
          sV[r][d] = 0.0f;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (q_valid) {
        float scores[kBc];
        float m_tile = -1e30f;
        for (int r = 0; r < k_cnt; ++r) {
          float dot = 0.0f;
          for (int j = 0; j < 4; ++j) dot = fma(q_reg[j], sK[r][int(lane) + j * 32], dot);
          const float sc = simd_sum(dot);
          scores[r] = sc;
          m_tile = max(m_tile, sc);
        }
        const float m_new = max(m_run, m_tile);
        const float alpha = exp2((m_run - m_new) * kPixAttnLog2E);
        l_run *= alpha;
        for (int j = 0; j < 4; ++j) o_acc[j] *= alpha;
        m_run = m_new;
        float p_sum = 0.0f;
        for (int rr = 0; rr < k_cnt; ++rr) {
          const float p = exp2((scores[rr] - m_new) * kPixAttnLog2E);
          p_sum += p;
          for (int j = 0; j < 4; ++j) o_acc[j] = fma(p, sV[rr][int(lane) + j * 32], o_acc[j]);
        }
        l_run += p_sum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
      const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
      device ushort* op = a.out_bf16 + ulong(q_idx) * ulong(row_stride) + ulong(h_off);
      for (int j = 0; j < 4; ++j) op[int(lane) + j * 32] = f32_to_bf16(o_acc[j] * inv_l);
    }
  }
#endif
}

struct PixtralSwigluBf16Args {
  device const float* gate_f32;
  device const float* up_f32;
  device ushort*      out_bf16;
  int                 n_elems;
};

// 3. Fused SwiGLU -> BF16. Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1).
kernel void k_pixtral_swiglu_bf16(
    constant PixtralSwigluBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int i = int(tgid.x) * 256 + int(tid);
  if (i >= a.n_elems) return;
  a.out_bf16[i] = f32_to_bf16(ncm_silu(a.gate_f32[i]) * a.up_f32[i]);
}

struct PixtralGeluTanhBf16Args {
  device const float* in_f32;
  device ushort*      out_bf16;
  int                 n_elems;
};

// 4. GELU(tanh) -> BF16 for Pixtral projector MLP.
//    Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1).
kernel void k_pixtral_gelu_tanh_bf16(
    constant PixtralGeluTanhBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int i = int(tgid.x) * 256 + int(tid);
  if (i >= a.n_elems) return;
  a.out_bf16[i] = f32_to_bf16(pix_gelu_tanh(a.in_f32[i]));
}

struct PixtralPatchMergeBf16Args {
  device const float*  hidden_f32;
  device const int*    src_idx;
  device const ushort* norm_w;
  device ushort*       out_merged_bf16;
  int                  N_merged;
  int                  D;
  float                eps;
};

// 5. Fused pre_mm_projector_norm (RMSNorm) + 2x2 Spatial Patch Merge (F.unfold).
//    Grid: (N_merged, 4, 1), Block: (256, 1, 1).
kernel void k_pixtral_patch_merge_bf16(
    constant PixtralPatchMergeBf16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  const int k = int(tgid.y);
  if (m >= a.N_merged || k >= 4) return;
  const int src_row = a.src_idx[m * 4 + k];

  device const float* xrow = a.hidden_f32 + ulong(src_row) * ulong(a.D);
  device ushort* yrow = a.out_merged_bf16 + ulong(m) * ulong(a.D * 4);

  threadgroup float s_sq[8];
  float local_sq = 0.0f;
  for (int c = int(tid); c < a.D; c += 256) {
    const float x = xrow[c];
    local_sq = fma(x, x, local_sq);
  }
  const float inv_rms = pix_rmsnorm_inv256(local_sq, a.D, a.eps, s_sq, lane, sg);
  for (int c = int(tid); c < a.D; c += 256) {
    yrow[c * 4 + k] = f32_to_bf16(xrow[c] * inv_rms * bf16_to_f32(a.norm_w[c]));
  }
}

struct NcScatterEmbedsStreamsF32Args {
  device const float* src_embeds;
  device const int*   dst_rows;
  device float*       streams;
  int                 n_rows;
  int                 D;
  int                 num_streams;
};

// 6. Scatter projected vision embeddings into all wide-residual streams [M, S, D].
//    Grid: (n_rows, 1, 1), Block: (256, 1, 1).
kernel void k_nc_scatter_embeds_streams_f32(
    constant NcScatterEmbedsStreamsF32Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int i = int(tgid.x);
  if (i >= a.n_rows) return;
  const int dst = a.dst_rows[i];
  device const float* sp = a.src_embeds + ulong(i) * ulong(a.D);
  for (int c = int(tid); c < a.D; c += 256) {
    const float val = sp[c];
    for (int s = 0; s < a.num_streams; ++s) {
      a.streams[(ulong(dst) * ulong(a.num_streams) + ulong(s)) * ulong(a.D) + ulong(c)] = val;
    }
  }
}

struct PixtralRope2dInterleavedArgs {
  device float*       q_f32;
  device float*       k_f32;
  device const float* cos_tbl;
  device const float* sin_tbl;
  int                 S;
  int                 H;
  int                 head_dim;
};

// 7. In-place interleaved 2D axial RoPE matching native Mistral Pixtral.
//    Grid: (S, H, 1), Block: (64, 1, 1).
kernel void k_pixtral_rope2d_interleaved_f32(
    constant PixtralRope2dInterleavedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int s = int(tgid.x);
  const int h = int(tgid.y);
  const int i = int(tid);
  const int half_hd = a.head_dim >> 1;
  if (s >= a.S || h >= a.H || i >= half_hd) return;

  const ulong base =
      (ulong(s) * ulong(a.H) + ulong(h)) * ulong(a.head_dim) + ulong(i << 1);
  const ulong cb = ulong(s) * ulong(half_hd) + ulong(i);
  const float c = a.cos_tbl[cb];
  const float sn = a.sin_tbl[cb];

  const float q0 = a.q_f32[base];
  const float q1 = a.q_f32[base + 1];
  a.q_f32[base] = q0 * c - q1 * sn;
  a.q_f32[base + 1] = q0 * sn + q1 * c;

  const float k0 = a.k_f32[base];
  const float k1 = a.k_f32[base + 1];
  a.k_f32[base] = k0 * c - k1 * sn;
  a.k_f32[base + 1] = k0 * sn + k1 * c;
}

// ---------------------------------------------------------------------------
// 14. Dense-Trunk Q4Soa & Single-Matrix FITQ2 ("FTQ2") Metal Kernels (Wave 7)
//     Composes existing ncm_fitq2_had128_sg and ncm_fitq2_decode_* helpers!
// ---------------------------------------------------------------------------

struct NcmQ4GemvArgs {
  device const uchar*  W_q4;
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

// Grid: (ceil(N / 4), M, 1), Block: 128 (4 simdgroups = 4 rows/TG).
kernel void k_ncm_q4_gemv_any(
    constant NcmQ4GemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x) * 4 + int(sg);
  const int m = int(tgid.y);
  if (n >= a.N || m >= a.M) return;

  const int nblk = a.K >> 5;
  device const uchar* wq = a.W_q4 + ulong(n) * ulong(nblk) * 16ul;
  device const ushort* wd = a.W_d + ulong(n) * ulong(a.d_row_stride);
  device const char* xq = a.X_qs + ulong(m) * ulong(a.K);
  device const float* xd = a.X_d + ulong(m) * ulong(nblk);

  float acc = 0.0f;
  for (int b = int(lane); b < nblk; b += 32) {
    const float sc = f16_to_f32(wd[b]) * xd[b];
    device const uchar* bp = wq + ulong(b) * 16ul;
    device const char* xp = xq + ulong(b) * 32ul;
    int isum = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const uchar pk = bp[j];
      const int q0 = int(pk & 0xFu) - 8;
      const int q1 = int(pk >> 4u) - 8;
      isum += q0 * int(xp[j]) + q1 * int(xp[j + 16]);
    }
    acc = fma(sc, float(isum), acc);
  }
  const float sum = simd_sum(acc);
  if (lane == 0u) {
    const ulong idx = ulong(m) * ulong(a.N) + ulong(n);
    a.Y[idx] = (a.add_residual != 0) ? (a.Y[idx] + sum) : sum;
  }
}

struct NcmFitq2DensePrepArgs {
  device const float* X_f32;
  device const uchar* suh_bits;  // optional
  device half*        X_rot_out; // [M, K]
  device float*       X_sum_out; // [M]
  int                 M;
  int                 K;
};

// Grid: (M, 1, 1), Block: 256 (8 simdgroups).
kernel void k_ncm_fitq2_dense_prep_x(
    constant NcmFitq2DensePrepArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;

  const uint n_sb = uint(a.K >> 7);
  device const float* xf = a.X_f32 + ulong(m) * ulong(a.K);
  device half* dst = a.X_rot_out + ulong(m) * ulong(a.K);
  const bool has_suh = (a.suh_bits != nullptr);

  float sg_sum = 0.0f;
  for (uint sb = sg; sb < n_sb; sb += 8u) {
    const uint c0 = sb * 128u + lane * 4u;
    float4 v = *((device const float4*)(xf + c0));
    if (has_suh) {
      const uint bits = (uint(a.suh_bits[c0 >> 3u]) >> (c0 & 7u)) & 0xFu;
      if (bits & 1u) v.x = -v.x;
      if (bits & 2u) v.y = -v.y;
      if (bits & 4u) v.z = -v.z;
      if (bits & 8u) v.w = -v.w;
      ncm_fitq2_had128_sg(v, lane);
    }
    *((device half4*)(dst + c0)) = half4(v);
    sg_sum += simd_sum((v.x + v.y) + (v.z + v.w));
  }

  threadgroup float s_sums[8];
  if (lane == 0u) s_sums[sg] = sg_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    a.X_sum_out[m] =
        ((s_sums[0] + s_sums[1]) + (s_sums[2] + s_sums[3])) +
        ((s_sums[4] + s_sums[5]) + (s_sums[6] + s_sums[7]));
  }
}

struct NcmFitq2DenseGemmArgs {
  device const uint*  tiles;
  device const float* s_eff;
  device const half*  X_rot;
  device const float* X_sum;
  device float*       Y;
  int                 M;
  int                 N;
  int                 K;
  int                 code_id;
  int                 add_residual;
};

// Grid: (ceil(N / 4), M, 1), Block: 128 (4 simdgroups = 4 output rows/TG).
kernel void k_ncm_fitq2_dense_gemm(
    constant NcmFitq2DenseGemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x) * 4 + int(sg);
  const int m = int(tgid.y);
  if (n >= a.N || m >= a.M) return;

  const uint cid = uint(a.code_id);
  const uint tw = ncm_fitq2_expected_tw(cid);
  const uint tc = uint(a.K >> 4);
  const uint rt = uint(n >> 4);
  const uint lr = uint(n & 15);
  device const uint* row_tiles = a.tiles + ulong(rt) * ulong(tc) * ulong(tw);
  device const half* xr = a.X_rot + ulong(m) * ulong(a.K);

  float acc = 0.0f;
  for (uint ct = lane; ct < tc; ct += 32u) {
    device const uint* twp = row_tiles + ulong(ct) * ulong(tw);
    char4 w0, w1, w2, w3;
    if (cid == 3u) {
      ncm_fitq2_decode_row_t3p5(twp, lr, w0, w1, w2, w3);
    } else if (cid == 2u) {
      ncm_fitq2_decode_row_t3(twp, lr, w0, w1, w2, w3);
    } else {
      w0 = ncm_fitq2_decode_step_i8x4(twp, lr, 0u, cid);
      w1 = ncm_fitq2_decode_step_i8x4(twp, lr, 1u, cid);
      w2 = ncm_fitq2_decode_step_i8x4(twp, lr, 2u, cid);
      w3 = ncm_fitq2_decode_step_i8x4(twp, lr, 3u, cid);
    }
    device const half4* xp = (device const half4*)(xr + ulong(ct) * 16ul);
    acc += ncm_fitq2_dot16_h4(w0, w1, w2, w3, xp[0], xp[1], xp[2], xp[3]);
  }
  float sum = simd_sum(acc);
  if (lane == 0u) {
    if (cid != 3u) {
      sum = fma(128.0f - (32347.0f / 256.0f), a.X_sum[m], sum);
    }
    const float v = sum * a.s_eff[n];
    const ulong idx = ulong(m) * ulong(a.N) + ulong(n);
    a.Y[idx] = (a.add_residual != 0) ? (a.Y[idx] + v) : v;
  }
}

// ---------------------------------------------------------------------------
// 15. DFlash-2 On-GPU Trunk Tap Scatter: [M, D] F32 -> [M, K_taps * D] F32 + BF16.
// Grid: (ceil(D / 256), M, 1), Block: 256.
// ---------------------------------------------------------------------------

struct NcmDFlash2ScatterTapArgs {
  device const float* src_f32;
  device float*       dst_f32;
  device ushort*      dst_bf16;
  int                 M;
  int                 D;
  int                 K_taps;
  int                 tap_idx;
};

kernel void k_dflash2_scatter_tap(
    constant NcmDFlash2ScatterTapArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int c = int(tgid.x) * 256 + int(tid);
  const int m = int(tgid.y);
  if (c >= a.D || m >= a.M) return;
  const float v = a.src_f32[ulong(m) * ulong(a.D) + ulong(c)];
  const ulong out_idx = (ulong(m) * ulong(a.K_taps) + ulong(a.tap_idx)) * ulong(a.D) + ulong(c);
  if (a.dst_f32 != nullptr) a.dst_f32[out_idx] = v;
  if (a.dst_bf16 != nullptr) a.dst_bf16[out_idx] = f32_to_bf16(v);
}

// ---------------------------------------------------------------------------
// 16. Exact int8-in-half Single-Simdgroup (N=16, 4x more TGs on M3 Ultra) &
//     Low-TG (<=16 KiB) 32x64 Prefill AMX Q8_0 x Q8_1 GEMMs.
//     100% lossless int8xint8 dot + FP32 block scale (<1e-6 parity vs M=1!).
// ---------------------------------------------------------------------------

inline void ncm_unpack_q8_u32_to_half4_exact(uint u, threadgroup half4* dst) {
  const char4 c = as_type<char4>(u);
  *dst = half4(half(c.x), half(c.y), half(c.z), half(c.w));
}

inline bool ncm_is_finite_f32(float v) {
  return (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
}

// Single-simdgroup N=16 x M=8 Exact int8-in-half Q8_0 SoA x Q8_1 GEMM (M = 2..8).
// 2,336 B TG, ZERO cross-simdgroup barriers (simdgroup_barrier only), register-prefetched!
// Grid: ((N + 15) / 16, 1, 1), Block: 32.
kernel void k_ncm_q8_wmma_1sg_n16_m8(
    constant NcmQ8AmxGemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int wg_n = int(tgid.x) * 16;
  if (wg_n >= a.N || a.M <= 0) return;

  threadgroup half  sX[8 * 36];   //   576 B
  threadgroup half  sW[16 * 36];  // 1,152 B
  threadgroup float sXd[8];       //    32 B
  threadgroup float sWd[16];      //    64 B
  threadgroup float sC[8 * 16];   //   512 B (total 2,336 B!)

  const int nblk = a.K >> 5;
  const int row = int(lane >> 1u);  // 0..15
  const int wh  = int(lane & 1u);   // 0..1 (16 bytes = half a Q8 block)

  const bool wok = (wg_n + row < a.N);
  device const uint4*  wrow = wok ? (device const uint4*)(a.W_qs + ulong(wg_n + row) * ulong(a.K)) : nullptr;
  device const ushort* drow = wok ? (a.W_d + ulong(wg_n + row) * ulong(a.d_row_stride)) : nullptr;
  const bool xok = (row < 8 && row < a.M);
  device const uint4* xrow = xok ? (device const uint4*)(a.X_qs + ulong(row) * ulong(a.K)) : nullptr;
  device const float* xdrow = xok ? (a.X_d + ulong(row) * ulong(nblk)) : nullptr;

  float reg_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int lr0 = int(lane >> 4u);  // 0 or 1
  const int lc  = int(lane & 15u);  // 0..15

  uint4 px = uint4(0u), pw = uint4(0u);
  float pxd = 0.0f;
  ushort pwd = 0u;
  if (nblk > 0) {
    if (xok) { px = xrow[wh]; pxd = xdrow[0]; }
    if (wok) { pw = wrow[wh]; pwd = drow[0]; }
  }

  for (int b = 0; b < nblk; ++b) {
    if (row < 8) {
      threadgroup half4* sx4 = (threadgroup half4*)(sX + row * 36 + (wh << 4));
      if (xok) {
        ncm_unpack_q8_u32_to_half4_exact(px.x, sx4 + 0);
        ncm_unpack_q8_u32_to_half4_exact(px.y, sx4 + 1);
        ncm_unpack_q8_u32_to_half4_exact(px.z, sx4 + 2);
        ncm_unpack_q8_u32_to_half4_exact(px.w, sx4 + 3);
        if (wh == 0) sXd[row] = pxd;
      } else {
        sx4[0] = half4(0.0h); sx4[1] = half4(0.0h); sx4[2] = half4(0.0h); sx4[3] = half4(0.0h);
        if (wh == 0) sXd[row] = 0.0f;
      }
    }
    threadgroup half4* sw4 = (threadgroup half4*)(sW + row * 36 + (wh << 4));
    if (wok) {
      ncm_unpack_q8_u32_to_half4_exact(pw.x, sw4 + 0);
      ncm_unpack_q8_u32_to_half4_exact(pw.y, sw4 + 1);
      ncm_unpack_q8_u32_to_half4_exact(pw.z, sw4 + 2);
      ncm_unpack_q8_u32_to_half4_exact(pw.w, sw4 + 3);
      if (wh == 0) sWd[row] = f16_to_f32(pwd);
    } else {
      sw4[0] = half4(0.0h); sw4[1] = half4(0.0h); sw4[2] = half4(0.0h); sw4[3] = half4(0.0h);
      if (wh == 0) sWd[row] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (b + 1 < nblk) {
      if (xok) { px = xrow[(b + 1) * 2 + wh]; pxd = xdrow[b + 1]; }
      if (wok) { pw = wrow[(b + 1) * 2 + wh]; pwd = drow[b + 1]; }
    }

    simdgroup_float8x8 blk0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 blk1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa, fb0, fb1;
      simdgroup_load(fa, sX + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(blk0, fa, fb0, blk0);
      simdgroup_multiply_accumulate(blk1, fa, fb1, blk1);
    }
    simdgroup_store(blk0, sC, 16, ulong2(0, 0), false);
    simdgroup_store(blk1, sC + 8, 16, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float wd = sWd[lc];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int lr = lr0 + i * 2;
      reg_acc[i] = fma(sC[lr * 16 + lc], sXd[lr] * wd, reg_acc[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int gn = wg_n + lc;
  if (gn < a.N) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int gm = lr0 + i * 2;
      if (gm < a.M) {
        const ulong oi = ulong(gm) * ulong(a.N) + ulong(gn);
        a.Y[oi] = (a.add_residual != 0) ? (a.Y[oi] + reg_acc[i]) : reg_acc[i];
      }
    }
  }
}

// Single-simdgroup N=16 x M=16 Exact int8-in-half Q8_0 SoA x Q8_1 GEMM (M = 9..16).
// 3,456 B TG, ZERO cross-simdgroup barriers, register-prefetched, <1e-6 parity!
// Grid: ((N + 15) / 16, 1, 1), Block: 32.
kernel void k_ncm_q8_wmma_1sg_n16_m16(
    constant NcmQ8AmxGemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int wg_n = int(tgid.x) * 16;
  const int wg_m = int(tgid.y) * 16;
  if (wg_n >= a.N || wg_m >= a.M) return;

  threadgroup half  sX[16 * 36];  // 1,152 B
  threadgroup half  sW[16 * 36];  // 1,152 B
  threadgroup float sXd[16];      //    64 B
  threadgroup float sWd[16];      //    64 B
  threadgroup float sC[16 * 16];  // 1,024 B (total 3,456 B!)

  const int nblk = a.K >> 5;
  const int row = int(lane >> 1u);
  const int wh  = int(lane & 1u);

  const bool wok = (wg_n + row < a.N);
  device const uint4*  wrow = wok ? (device const uint4*)(a.W_qs + ulong(wg_n + row) * ulong(a.K)) : nullptr;
  device const ushort* drow = wok ? (a.W_d + ulong(wg_n + row) * ulong(a.d_row_stride)) : nullptr;
  const int xm = wg_m + row;
  const bool xok = (xm < a.M);
  const int xr_safe = min(xm, a.M - 1);
  device const uint4* xrow = (device const uint4*)(a.X_qs + ulong(xr_safe) * ulong(a.K));
  device const float* xdrow = a.X_d + ulong(xr_safe) * ulong(nblk);

  float reg_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const int lr0 = int(lane >> 4u);
  const int lc  = int(lane & 15u);

  uint4 px = uint4(0u), pw = uint4(0u);
  float pxd = 0.0f;
  ushort pwd = 0u;
  if (nblk > 0) {
    px = xrow[wh];
    pxd = xok ? xdrow[0] : 0.0f;
    if (wok) { pw = wrow[wh]; pwd = drow[0]; }
  }

  for (int b = 0; b < nblk; ++b) {
    threadgroup half4* sx4 = (threadgroup half4*)(sX + row * 36 + (wh << 4));
    ncm_unpack_q8_u32_to_half4_exact(px.x, sx4 + 0);
    ncm_unpack_q8_u32_to_half4_exact(px.y, sx4 + 1);
    ncm_unpack_q8_u32_to_half4_exact(px.z, sx4 + 2);
    ncm_unpack_q8_u32_to_half4_exact(px.w, sx4 + 3);
    if (wh == 0) sXd[row] = pxd;

    threadgroup half4* sw4 = (threadgroup half4*)(sW + row * 36 + (wh << 4));
    if (wok) {
      ncm_unpack_q8_u32_to_half4_exact(pw.x, sw4 + 0);
      ncm_unpack_q8_u32_to_half4_exact(pw.y, sw4 + 1);
      ncm_unpack_q8_u32_to_half4_exact(pw.z, sw4 + 2);
      ncm_unpack_q8_u32_to_half4_exact(pw.w, sw4 + 3);
      if (wh == 0) sWd[row] = f16_to_f32(pwd);
    } else {
      sw4[0] = half4(0.0h); sw4[1] = half4(0.0h); sw4[2] = half4(0.0h); sw4[3] = half4(0.0h);
      if (wh == 0) sWd[row] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (b + 1 < nblk) {
      px = xrow[(b + 1) * 2 + wh];
      pxd = xok ? xdrow[b + 1] : 0.0f;
      if (wok) { pw = wrow[(b + 1) * 2 + wh]; pwd = drow[b + 1]; }
    }

    simdgroup_float8x8 blk00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 blk01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 blk10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 blk11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa0, fa1, fb0, fb1;
      simdgroup_load(fa0, sX + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + 8 * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(blk00, fa0, fb0, blk00);
      simdgroup_multiply_accumulate(blk01, fa0, fb1, blk01);
      simdgroup_multiply_accumulate(blk10, fa1, fb0, blk10);
      simdgroup_multiply_accumulate(blk11, fa1, fb1, blk11);
    }
    simdgroup_store(blk00, sC, 16, ulong2(0, 0), false);
    simdgroup_store(blk01, sC + 8, 16, ulong2(0, 0), false);
    simdgroup_store(blk10, sC + 8 * 16, 16, ulong2(0, 0), false);
    simdgroup_store(blk11, sC + 8 * 16 + 8, 16, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float wd = sWd[lc];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = lr0 + i * 2;
      reg_acc[i] = fma(sC[lr * 16 + lc], sXd[lr] * wd, reg_acc[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int gn = wg_n + lc;
  if (gn < a.N) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int gm = wg_m + lr0 + i * 2;
      if (gm < a.M) {
        const ulong oi = ulong(gm) * ulong(a.N) + ulong(gn);
        a.Y[oi] = (a.add_residual != 0) ? (a.Y[oi] + reg_acc[i]) : reg_acc[i];
      }
    }
  }
}

// Low-TG (15,488 B <= 16 KiB -> 2x occupancy!) 32x64 Exact int8-in-half Prefill Q8_0 GEMM (M > 16).
// 100% lossless int8xint8 dot + FP32 block scale (<1e-6 parity vs M=1!).
// Grid: ((N + 63) / 64, (M + 31) / 32, 1), Block: 128 (4 simdgroups x 16x32).
kernel void k_ncm_q8_wmma64_persist(
    constant NcmQ8AmxGemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 64;
  const int wg_m = int(tgid.y) * 32;
  if (wg_n >= a.N || wg_m >= a.M) return;

  threadgroup half  sX[32 * 36];   // 2,304 B
  threadgroup half  sW[64 * 36];   // 4,608 B
  threadgroup float sXd[32];       //   128 B
  threadgroup float sWd[64];       //   256 B
  threadgroup float sC[4 * 512];   // 8,192 B (total 15,488 B <= 16 KiB!)

  const int nblk = a.K >> 5;
  const int wm = int(sg >> 1u) * 16;  // 0 or 16
  const int wn = int(sg & 1u) * 32;   // 0 or 32
  const int row = int(tid >> 1u);     // 0..63
  const int wh  = int(tid & 1u);      // 0..1 (16 bytes/thread)

  const int gm = wg_m + row;
  const bool x_ok = (row < 32 && gm < a.M);
  device const uint4* xrow = x_ok ? (device const uint4*)(a.X_qs + ulong(gm) * ulong(a.K)) : nullptr;
  device const float* xdrow = x_ok ? (a.X_d + ulong(gm) * ulong(nblk)) : nullptr;
  const int gn = wg_n + row;
  const bool w_ok = (gn < a.N);
  device const uint4*  wrow = w_ok ? (device const uint4*)(a.W_qs + ulong(gn) * ulong(a.K)) : nullptr;
  device const ushort* drow = w_ok ? (a.W_d + ulong(gn) * ulong(a.d_row_stride)) : nullptr;

  float reg_acc[16];
#pragma unroll
  for (int lr = 0; lr < 16; ++lr) reg_acc[lr] = 0.0f;

  threadgroup float* sC_sg = sC + int(sg) * 512;

  for (int bi = 0; bi < nblk; ++bi) {
    if (row < 32) {
      threadgroup half4* sx4 = (threadgroup half4*)(sX + row * 36 + (wh << 4));
      if (x_ok) {
        const uint4 qx = xrow[ulong(bi) * 2ul + ulong(wh)];
        ncm_unpack_q8_u32_to_half4_exact(qx.x, sx4 + 0);
        ncm_unpack_q8_u32_to_half4_exact(qx.y, sx4 + 1);
        ncm_unpack_q8_u32_to_half4_exact(qx.z, sx4 + 2);
        ncm_unpack_q8_u32_to_half4_exact(qx.w, sx4 + 3);
        if (wh == 0) sXd[row] = xdrow[bi];
      } else {
        sx4[0] = half4(0.0h); sx4[1] = half4(0.0h); sx4[2] = half4(0.0h); sx4[3] = half4(0.0h);
        if (wh == 0) sXd[row] = 0.0f;
      }
    }
    threadgroup half4* sw4 = (threadgroup half4*)(sW + row * 36 + (wh << 4));
    if (w_ok) {
      const uint4 qw = wrow[ulong(bi) * 2ul + ulong(wh)];
      ncm_unpack_q8_u32_to_half4_exact(qw.x, sw4 + 0);
      ncm_unpack_q8_u32_to_half4_exact(qw.y, sw4 + 1);
      ncm_unpack_q8_u32_to_half4_exact(qw.z, sw4 + 2);
      ncm_unpack_q8_u32_to_half4_exact(qw.w, sw4 + 3);
      if (wh == 0) sWd[row] = f16_to_f32(drow[bi]);
    } else {
      sw4[0] = half4(0.0h); sw4[1] = half4(0.0h); sw4[2] = half4(0.0h); sw4[3] = half4(0.0h);
      if (wh == 0) sWd[row] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 blk_acc[2][4];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 4; ++in) blk_acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa0, fa1;
      simdgroup_load(fa0, sX + (wm + 0) * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + (wm + 8) * 36 + ks, 36, ulong2(0, 0), false);
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_half8x8 fb;
        simdgroup_load(fb, sW + (wn + in * 8) * 36 + ks, 36, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(blk_acc[0][in], fa0, fb, blk_acc[0][in]);
        simdgroup_multiply_accumulate(blk_acc[1][in], fa1, fb, blk_acc[1][in]);
      }
    }
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
      for (int in = 0; in < 4; ++in) {
        simdgroup_store(blk_acc[im][in], sC_sg + (im * 8) * 32 + in * 8, 32, ulong2(0, 0), false);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float wd = sWd[wn + int(lane)];
#pragma unroll
    for (int lr = 0; lr < 16; ++lr) {
      reg_acc[lr] = fma(sC_sg[lr * 32 + int(lane)], sXd[wm + lr] * wd, reg_acc[lr]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int gn_o = wg_n + wn + int(lane);
  if (gn_o < a.N) {
#pragma unroll
    for (int lr = 0; lr < 16; ++lr) {
      const int gm_o = wg_m + wm + lr;
      if (gm_o < a.M) {
        const ulong out_i = ulong(gm_o) * ulong(a.N) + ulong(gn_o);
        a.Y[out_i] = (a.add_residual != 0) ? (a.Y[out_i] + reg_acc[lr]) : reg_acc[lr];
      }
    }
  }
}

// Fused 6-matrix single-simdgroup N=16 x M=8 Exact int8-in-half Q8_0 SoA x Q8_1 AMX GEMM (M = 2..8).
// Requires each fused matrix's rows to be a multiple of 16.
// Grid: ((total_n + 15) / 16, 1, 1), Block: 32.
kernel void k_ncm_q8_multi_proj_1sg_m8(
    constant NcmQ8MultiProjArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int g_row = int(tgid.x) * 16;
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

  threadgroup half  sX[8 * 36];
  threadgroup half  sW[16 * 36];
  threadgroup float sXd[8];
  threadgroup float sWd[16];
  threadgroup float sC[8 * 16];

  const int nblk = a.K >> 5;
  const int row = int(lane >> 1u);
  const int wh  = int(lane & 1u);

  const bool wok = (n0 + row < N_out);
  device const uint4*  wrow = wok ? (device const uint4*)(Wq + ulong(n0 + row) * ulong(a.K)) : nullptr;
  device const ushort* drow = wok ? (Wd + ulong(n0 + row) * ulong(a.d_row_stride)) : nullptr;
  const bool xok = (row < 8 && row < a.M);
  device const uint4* xrow = xok ? (device const uint4*)(a.X_qs + ulong(row) * ulong(a.K)) : nullptr;
  device const float* xdrow = xok ? (a.X_d + ulong(row) * ulong(nblk)) : nullptr;

  float reg_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int lr0 = int(lane >> 4u);
  const int lc  = int(lane & 15u);

  uint4 px = uint4(0u), pw = uint4(0u);
  float pxd = 0.0f;
  ushort pwd = 0u;
  if (nblk > 0) {
    if (xok) { px = xrow[wh]; pxd = xdrow[0]; }
    if (wok) { pw = wrow[wh]; pwd = drow[0]; }
  }

  for (int b = 0; b < nblk; ++b) {
    if (row < 8) {
      threadgroup half4* sx4 = (threadgroup half4*)(sX + row * 36 + (wh << 4));
      if (xok) {
        ncm_unpack_q8_u32_to_half4_exact(px.x, sx4 + 0);
        ncm_unpack_q8_u32_to_half4_exact(px.y, sx4 + 1);
        ncm_unpack_q8_u32_to_half4_exact(px.z, sx4 + 2);
        ncm_unpack_q8_u32_to_half4_exact(px.w, sx4 + 3);
        if (wh == 0) sXd[row] = pxd;
      } else {
        sx4[0] = half4(0.0h); sx4[1] = half4(0.0h); sx4[2] = half4(0.0h); sx4[3] = half4(0.0h);
        if (wh == 0) sXd[row] = 0.0f;
      }
    }
    threadgroup half4* sw4 = (threadgroup half4*)(sW + row * 36 + (wh << 4));
    if (wok) {
      ncm_unpack_q8_u32_to_half4_exact(pw.x, sw4 + 0);
      ncm_unpack_q8_u32_to_half4_exact(pw.y, sw4 + 1);
      ncm_unpack_q8_u32_to_half4_exact(pw.z, sw4 + 2);
      ncm_unpack_q8_u32_to_half4_exact(pw.w, sw4 + 3);
      if (wh == 0) sWd[row] = f16_to_f32(pwd);
    } else {
      sw4[0] = half4(0.0h); sw4[1] = half4(0.0h); sw4[2] = half4(0.0h); sw4[3] = half4(0.0h);
      if (wh == 0) sWd[row] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (b + 1 < nblk) {
      if (xok) { px = xrow[(b + 1) * 2 + wh]; pxd = xdrow[b + 1]; }
      if (wok) { pw = wrow[(b + 1) * 2 + wh]; pwd = drow[b + 1]; }
    }

    simdgroup_float8x8 blk0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 blk1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa, fb0, fb1;
      simdgroup_load(fa, sX + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(blk0, fa, fb0, blk0);
      simdgroup_multiply_accumulate(blk1, fa, fb1, blk1);
    }
    simdgroup_store(blk0, sC, 16, ulong2(0, 0), false);
    simdgroup_store(blk1, sC + 8, 16, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float wd = sWd[lc];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int lr = lr0 + i * 2;
      reg_acc[i] = fma(sC[lr * 16 + lc], sXd[lr] * wd, reg_acc[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int gn = n0 + lc;
  if (gn < N_out) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int gm = lr0 + i * 2;
      if (gm < a.M) {
        Y[ulong(gm) * ulong(N_out) + ulong(gn)] = reg_acc[i];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 17. F32 -> F16 Helper, GPU min_p Extract, Shortlist min_p Extract,
//     1-Burst MTP Step Advance, and 1-Dispatch All-Layer GDP Trace Restore.
// ---------------------------------------------------------------------------

struct NcmF32ToF16Args {
  device const float* src;
  device ushort*      dst;
  int                 count;
};

kernel void k_ncm_f32_to_f16(
    constant NcmF32ToF16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int i4 = (int(tgid.x) * 256 + int(tid)) * 4;
  if (i4 >= a.count) return;
  if (i4 + 3 < a.count) {
    const float4 v = *((device const float4*)(a.src + i4));
    *((device half4*)(a.dst + i4)) = half4(v);
  } else {
    for (int i = i4; i < a.count; ++i) a.dst[i] = f32_to_f16(a.src[i]);
  }
}

struct NcmLogitsMinpExtractArgs {
  device const float* logits;
  device const float* row_deltas;
  device int*         out_cnt;
  device int*         out_ovf;
  device int*         out_best;
  device float*       out_max;
  device int*         out_ids;
  device float*       out_logits;
  int                 n_rows;
  int                 V;
  int                 max_cands;
};

// Exact GPU min_p extraction from full FP32 logits. Grid: (n_rows, 1, 1), Block: 256.
kernel void k_ncm_logits_minp_extract(
    constant NcmLogitsMinpExtractArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.x);
  if (r >= a.n_rows || a.V <= 0) return;
  device const float* row = a.logits + ulong(r) * ulong(a.V);

  float best_v = -3.402823466e+38f;
  int best_i = 0;
  const int v4 = a.V & ~3;
  device const float4* row4 = (device const float4*)row;
  for (int i = int(tid); i < (v4 >> 2); i += 256) {
    const int c = i << 2;
    const float4 x = row4[i];
    if (x.x > best_v || (x.x == best_v && c < best_i)) { best_v = x.x; best_i = c; }
    if (x.y > best_v || (x.y == best_v && c + 1 < best_i)) { best_v = x.y; best_i = c + 1; }
    if (x.z > best_v || (x.z == best_v && c + 2 < best_i)) { best_v = x.z; best_i = c + 2; }
    if (x.w > best_v || (x.w == best_v && c + 3 < best_i)) { best_v = x.w; best_i = c + 3; }
  }
  for (int c = v4 + int(tid); c < a.V; c += 256) {
    const float x = row[c];
    if (x > best_v || (x == best_v && c < best_i)) { best_v = x; best_i = c; }
  }
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_xor(best_v, off);
    const int oi = simd_shuffle_xor(best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
  }

  threadgroup float s_max[8];
  threadgroup int   s_idx[8];
  threadgroup atomic_int s_cnt;
  threadgroup atomic_int s_ovf;
  if (lane == 0u) {
    s_max[sg] = best_v;
    s_idx[sg] = best_i;
    if (sg == 0u) {
      atomic_store_explicit(&s_cnt, 0, memory_order_relaxed);
      atomic_store_explicit(&s_ovf, 0, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float g_max = s_max[0];
  int g_idx = s_idx[0];
  for (int w = 1; w < 8; ++w) {
    if (s_max[w] > g_max || (s_max[w] == g_max && s_idx[w] < g_idx)) {
      g_max = s_max[w];
      g_idx = s_idx[w];
    }
  }
  const float delta = (a.row_deltas != nullptr) ? a.row_deltas[r] : 0.0f;
  if (tid == 0u) {
    a.out_best[r] = g_idx;
    a.out_max[r] = g_max;
  }
  if (delta >= 0.0f || a.max_cands <= 0 || !ncm_is_finite_f32(g_max)) {
    if (tid == 0u) { a.out_cnt[r] = 0; a.out_ovf[r] = 0; }
    return;
  }

  const float floor_l = g_max + delta;
  device int* dst_i = a.out_ids + ulong(r) * ulong(a.max_cands);
  device float* dst_v = a.out_logits + ulong(r) * ulong(a.max_cands);
  for (int i = int(tid); i < (v4 >> 2); i += 256) {
    const int c = i << 2;
    const float4 x = row4[i];
    if (x.x >= floor_l || x.y >= floor_l || x.z >= floor_l || x.w >= floor_l) {
      const float vs[4] = {x.x, x.y, x.z, x.w};
      for (int k = 0; k < 4; ++k) {
        if (vs[k] >= floor_l && ncm_is_finite_f32(vs[k])) {
          const int pos = atomic_fetch_add_explicit(&s_cnt, 1, memory_order_relaxed);
          if (pos < a.max_cands) { dst_i[pos] = c + k; dst_v[pos] = vs[k]; }
          else { atomic_store_explicit(&s_ovf, 1, memory_order_relaxed); }
        }
      }
    }
  }
  for (int c = v4 + int(tid); c < a.V; c += 256) {
    const float x = row[c];
    if (x >= floor_l && ncm_is_finite_f32(x)) {
      const int pos = atomic_fetch_add_explicit(&s_cnt, 1, memory_order_relaxed);
      if (pos < a.max_cands) { dst_i[pos] = c; dst_v[pos] = x; }
      else { atomic_store_explicit(&s_ovf, 1, memory_order_relaxed); }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const int c = atomic_load_explicit(&s_cnt, memory_order_relaxed);
    const int ov = atomic_load_explicit(&s_ovf, memory_order_relaxed);
    a.out_cnt[r] = (c < a.max_cands) ? c : a.max_cands;
    a.out_ovf[r] = (ov != 0 || c > a.max_cands) ? 1 : 0;
  }
}

struct NcmShortlistMinpExtractArgs {
  device const int*   cand_ids;
  device const float* cand_logits;
  device const int*   cand_counts;
  device const float* sl_margins;
  device const float* row_deltas;
  device int*         out_cnt;
  device int*         out_ovf;
  device int*         out_best;
  device float*       out_max;
  device int*         out_ids;
  device float*       out_logits;
  int                 n_rows;
  int                 id_stride;
  int                 k2;
  int                 max_cands;
  float               margin_min;
};

// Exact GPU min_p + overflow/margin check over shortlisted lm_head candidates.
// Grid: (n_rows, 1, 1), Block: 256.
kernel void k_ncm_shortlist_minp_extract(
    constant NcmShortlistMinpExtractArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.x);
  if (r >= a.n_rows) return;

  const int cnt = min(a.cand_counts[r], a.id_stride);
  device const int* c_ids = a.cand_ids + ulong(r) * ulong(a.id_stride);
  device const float* c_vals = a.cand_logits + ulong(r) * ulong(a.id_stride);

  float best_v = -3.402823466e+38f;
  int best_i = 0;
  float min_k2 = 3.402823466e+38f;
  const int k2_lim = min(cnt, a.k2);
  for (int ci = int(tid); ci < cnt; ci += 256) {
    const float x = c_vals[ci];
    const int tok = c_ids[ci];
    if (x > best_v || (x == best_v && tok < best_i)) { best_v = x; best_i = tok; }
    if (ci < k2_lim && ncm_is_finite_f32(x) && x < min_k2) { min_k2 = x; }
  }
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_xor(best_v, off);
    const int oi = simd_shuffle_xor(best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    min_k2 = min(min_k2, simd_shuffle_xor(min_k2, off));
  }

  threadgroup float s_max[8];
  threadgroup int   s_idx[8];
  threadgroup float s_mink2[8];
  threadgroup atomic_int s_cnt;
  threadgroup atomic_int s_ovf;
  if (lane == 0u) {
    s_max[sg] = best_v;
    s_idx[sg] = best_i;
    s_mink2[sg] = min_k2;
    if (sg == 0u) {
      atomic_store_explicit(&s_cnt, 0, memory_order_relaxed);
      atomic_store_explicit(&s_ovf, 0, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float g_max = s_max[0];
  int g_idx = s_idx[0];
  float g_min_k2 = s_mink2[0];
  for (int w = 1; w < 8; ++w) {
    if (s_max[w] > g_max || (s_max[w] == g_max && s_idx[w] < g_idx)) {
      g_max = s_max[w];
      g_idx = s_idx[w];
    }
    g_min_k2 = min(g_min_k2, s_mink2[w]);
  }
  const float delta = (a.row_deltas != nullptr) ? a.row_deltas[r] : 0.0f;
  const bool margin_low = (a.margin_min > 0.0f && a.sl_margins != nullptr && a.sl_margins[r] < a.margin_min);
  if (tid == 0u) {
    a.out_best[r] = g_idx;
    a.out_max[r] = g_max;
  }
  if (delta >= 0.0f || a.max_cands <= 0 || !ncm_is_finite_f32(g_max) || cnt <= 0) {
    if (tid == 0u) {
      a.out_cnt[r] = 0;
      a.out_ovf[r] = (margin_low || cnt <= 0 || !ncm_is_finite_f32(g_max)) ? 1 : 0;
    }
    return;
  }

  const float floor_l = g_max + delta;
  device int* dst_i = a.out_ids + ulong(r) * ulong(a.max_cands);
  device float* dst_v = a.out_logits + ulong(r) * ulong(a.max_cands);
  for (int ci = int(tid); ci < cnt; ci += 256) {
    const float val = c_vals[ci];
    if (val >= floor_l && ncm_is_finite_f32(val)) {
      const int pos = atomic_fetch_add_explicit(&s_cnt, 1, memory_order_relaxed);
      if (pos < a.max_cands) { dst_i[pos] = c_ids[ci]; dst_v[pos] = val; }
      else { atomic_store_explicit(&s_ovf, 1, memory_order_relaxed); }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const int c = atomic_load_explicit(&s_cnt, memory_order_relaxed);
    const int ov = atomic_load_explicit(&s_ovf, memory_order_relaxed);
    const bool tail_hit_edge = (k2_lim > 0 && g_min_k2 >= floor_l);
    const bool flat_tail = (k2_lim >= 32 && c >= (k2_lim >> 3));
    a.out_cnt[r] = (c < a.max_cands) ? c : a.max_cands;
    a.out_ovf[r] = (ov != 0 || c > a.max_cands || margin_low || tail_hit_edge || flat_tail) ? 1 : 0;
  }
}

struct NcmMtpStepAdvanceArgs {
  device const int*   argmax_in;
  device const int*   d2t_lut;
  device int*         tok_out;
  device int*         draft_chain_out;
  device const float* logits_in;
  device const float* conf_stop_ptr;
  device int*         stop_flag_dev;
  device int*         valid_count_dev;
  device const float* mtp_last_h_in;
  device float*       mtp_saved_h_out;
  int                 d2t_size;
  int                 step_idx;
  int                 D_draft;
  int                 head_v;
  int                 min_drafts;
  int                 D_dim;
};

// 1-burst on-GPU MTP draft step advance + d2t remap + conf_stop early-halt.
// Grid: (1, 1, 1), Block: 256.
kernel void k_ncm_mtp_step_advance(
    constant NcmMtpStepAdvanceArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  if (tgid.x != 0u) return;
  if (a.stop_flag_dev != nullptr && a.stop_flag_dev[0] != 0) return;

  const float conf_stop = (a.conf_stop_ptr != nullptr) ? a.conf_stop_ptr[0] : 0.0f;
  const bool check_before_emit = (a.min_drafts <= 0);
  const bool need_prob =
      (conf_stop > 0.0f && a.logits_in != nullptr && a.head_v > 0 &&
       (check_before_emit || (a.step_idx + 1 >= a.min_drafts && a.step_idx + 1 < a.D_draft)));

  threadgroup float s_max[8];
  threadgroup float s_sum[8];
  threadgroup float s_p_top1;

  if (need_prob) {
    float lmax = -3.402823466e+38f;
    for (int i = int(tid); i < a.head_v; i += 256) {
      lmax = max(lmax, a.logits_in[i]);
    }
    lmax = simd_max(lmax);
    if (lane == 0u) s_max[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = s_max[0];
    for (int w = 1; w < 8; ++w) gmax = max(gmax, s_max[w]);

    float lsum = 0.0f;
    for (int i = int(tid); i < a.head_v; i += 256) {
      lsum += exp(a.logits_in[i] - gmax);
    }
    lsum = simd_sum(lsum);
    if (lane == 0u) s_sum[sg] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float tot = 0.0f;
      for (int w = 0; w < 8; ++w) tot += s_sum[w];
      s_p_top1 = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const bool low_conf = need_prob && (s_p_top1 < conf_stop);
  const bool emit_this = !(check_before_emit && low_conf);
  const bool set_stop = low_conf;

  if (emit_this && a.mtp_last_h_in != nullptr && a.mtp_saved_h_out != nullptr && a.D_dim > 0) {
    for (int i = int(tid); i < a.D_dim; i += 256) {
      a.mtp_saved_h_out[i] = a.mtp_last_h_in[i];
    }
  }
  if (tid == 0u) {
    if (emit_this) {
      int tok = a.argmax_in[0];
      if (a.d2t_lut != nullptr && a.d2t_size > 0) {
        tok = (tok >= 0 && tok < a.d2t_size) ? a.d2t_lut[tok] : a.d2t_lut[0];
      }
      if (a.tok_out != nullptr) a.tok_out[0] = tok;
      if (a.draft_chain_out != nullptr) a.draft_chain_out[a.step_idx] = tok;
      if (a.valid_count_dev != nullptr) a.valid_count_dev[0] = a.step_idx + 1;
    }
    if (set_stop && a.stop_flag_dev != nullptr) {
      a.stop_flag_dev[0] = 1;
    }
  }
}

struct NcmRestoreGdpTraceArgs {
  device const float* ssm_trace;
  device float*       ssm_dst;
  device const float* conv_trace;
  device float*       conv_dst;
  ulong               ssm_layer_f32;
  ulong               conv_layer_f32;
  int                 n_gdp_layers;
  int                 trace_slots;
  int                 keep_idx;
  int                 chunks_per_layer;
};

// Single-dispatch parallel restore of all GDP SSM + Conv layers from trace slot keep_idx.
// Grid: (chunks_per_layer, n_gdp_layers, 1), Block: 256.
kernel void k_ncm_restore_gdp_trace(
    constant NcmRestoreGdpTraceArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int g = int(tgid.y);
  if (g >= a.n_gdp_layers) return;
  const ulong src_slot = ulong(g) * ulong(a.trace_slots) + ulong(a.keep_idx);
  device const float4* ss = (device const float4*)(a.ssm_trace + src_slot * a.ssm_layer_f32);
  device float4*       sd = (device float4*)(a.ssm_dst + ulong(g) * a.ssm_layer_f32);
  const ulong ssm_n4 = a.ssm_layer_f32 >> 2;
  const ulong stride4 = ulong(a.chunks_per_layer) * 256ul;
  for (ulong i = ulong(tgid.x) * 256ul + ulong(tid); i < ssm_n4; i += stride4) {
    sd[i] = ss[i];
  }
  if (tgid.x == 0u) {
    device const float* cs = a.conv_trace + src_slot * a.conv_layer_f32;
    device float*       cd = a.conv_dst + ulong(g) * a.conv_layer_f32;
    for (ulong i = ulong(tid); i < a.conv_layer_f32; i += 256ul) {
      cd[i] = cs[i];
    }
  }
}

struct NcmGdpRestoreSlotsTraceArgs {
  device const ulong* conv_ptrs;
  device const ulong* ssm_ptrs;
  device const float* trace_conv;
  device const float* trace_ssm;
  device const int*   keep_arr;
  int                 B;
  int                 ns_stride;
  int                 W;
  int                 n_heads;
  int                 total_conv;
};

// One-launch GDP trace rollback for all layers & rejected slots.
// Grid: (n_heads, B, n_gdp_layers), Block: 256.
kernel void k_ncm_gdp_restore_slots_trace(
    constant NcmGdpRestoreSlotsTraceArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int h = int(tgid.x);
  const int b = int(tgid.y);
  const int g = int(tgid.z);
  if (h >= a.n_heads || b >= a.B || a.W < 2) return;
  const int keep = a.keep_arr[b];
  if (keep < 1 || keep >= a.W) return;

  const int wm1 = a.W - 1;
  const ulong snap_global = (ulong(g) * ulong(a.B) + ulong(b)) * ulong(wm1) + ulong(keep - 1);
  constexpr ulong kHeadElems = 64ul * 128ul;
  const ulong ssm_layer_elems = ulong(a.n_heads) * kHeadElems;
  device const ushort4* src_s = (device const ushort4*)(
      (device const ushort*)a.trace_ssm + snap_global * ssm_layer_elems + ulong(h) * kHeadElems);
  device float4* dst_s = (device float4*)(
      (device float*)a.ssm_ptrs[ulong(g) * ulong(a.ns_stride) + ulong(b)] + ulong(h) * kHeadElems);
  for (ulong i = ulong(tid); i < kHeadElems / 4ul; i += 256ul) {
    const ushort4 h4 = src_s[i];
    dst_s[i] = as_type<float4>(uint4(h4) << 16u);
  }
  if (h == 0) {
    const ulong conv_elems = 3ul * ulong(a.total_conv);
    device const float* src_c = a.trace_conv + snap_global * conv_elems;
    device float* dst_c = (device float*)a.conv_ptrs[ulong(g) * ulong(a.ns_stride) + ulong(b)];
    for (ulong i = ulong(tid); i < conv_elems; i += 256ul) {
      dst_c[i] = src_c[i];
    }
  }
}

// ---------------------------------------------------------------------------
// 18. High-Parallelism Zero-Barrier 1-Row/Simdgroup BF16 & F32 GEMVs (M-tiled by 8)
//     Eliminates the 1..8-TG cliff on small-N BF16 & F32 projections
//     (ffn_gate_inp F32 N=512, ssm_alpha BF16 N=24, ssm_beta BF16 N=72, idx_k BF16 N=128).
// ---------------------------------------------------------------------------

// Grid: (N, ceil(M / 8), 1), Block: 128 (4-SG Split-K = 1 row x up to 8 M-tokens, exact FP32).
kernel void k_ncm_f32_gemv_1row_m8(
    constant NcmDenseGemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x);
  const int m0 = int(tgid.y) * 8;
  if (n >= a.N || m0 >= a.M) return;
  const int cnt = min(8, a.M - m0);
  const int k4 = a.K >> 2;
  device const float4* w = (device const float4*)((device const float*)a.W + ulong(n) * ulong(a.K));
  device const float4* xp[8];
  for (int m = 0; m < cnt; ++m) {
    xp[m] = (device const float4*)(a.X + ulong(m0 + m) * ulong(a.K));
  }

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int c = int(sg) * 32 + int(lane); c < k4; c += 128) {
    const float4 wv = w[c];
    for (int m = 0; m < cnt; ++m) {
      acc[m] += dot(wv, xp[m][c]);
    }
  }
  threadgroup float s_red[4][8];
  for (int m = 0; m < cnt; ++m) {
    const float s = simd_sum(acc[m]);
    if (lane == 0u) s_red[sg][m] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && int(lane) < cnt) {
    const int m = int(lane);
    const float s = (s_red[0][m] + s_red[1][m]) + (s_red[2][m] + s_red[3][m]);
    const ulong idx = ulong(m0 + m) * ulong(a.N) + ulong(n);
    a.Y[idx] = a.add_residual ? (a.Y[idx] + s) : s;
  }
}

// Grid: (N, ceil(M / 8), 1), Block: 128 (4-SG Split-K = 1 row x up to 8 M-tokens, exact FP32).
kernel void k_ncm_bf16_gemv_1row_m16(
    constant NcmDenseGemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x);
  const int m0 = int(tgid.y) * 8;
  if (n >= a.N || m0 >= a.M) return;
  const int cnt = min(8, a.M - m0);
  const int k8 = a.K >> 3;
  device const uint4* w = (device const uint4*)((device const ushort*)a.W + ulong(n) * ulong(a.K));
  device const float4* xp[8];
  for (int m = 0; m < cnt; ++m) {
    xp[m] = (device const float4*)(a.X + ulong(m0 + m) * ulong(a.K));
  }

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int c = int(sg) * 32 + int(lane); c < k8; c += 128) {
    const uint4 u = w[c];
    const float4 wa = as_type<float4>(uint4(u.x << 16u, u.x & 0xFFFF0000u, u.y << 16u, u.y & 0xFFFF0000u));
    const float4 wb = as_type<float4>(uint4(u.z << 16u, u.z & 0xFFFF0000u, u.w << 16u, u.w & 0xFFFF0000u));
    for (int m = 0; m < cnt; ++m) {
      acc[m] += dot(wa, xp[m][c * 2 + 0]) + dot(wb, xp[m][c * 2 + 1]);
    }
  }
  threadgroup float s_red[4][8];
  for (int m = 0; m < cnt; ++m) {
    const float s = simd_sum(acc[m]);
    if (lane == 0u) s_red[sg][m] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && int(lane) < cnt) {
    const int m = int(lane);
    const float s = (s_red[0][m] + s_red[1][m]) + (s_red[2][m] + s_red[3][m]);
    const ulong idx = ulong(m0 + m) * ulong(a.N) + ulong(n);
    a.Y[idx] = a.add_residual ? (a.Y[idx] + s) : s;
  }
}

struct NcmBf16Multi2Args {
  device const ushort* W0;
  device float*        Y0;
  int                  N0;
  device const ushort* W1;
  device float*        Y1;
  int                  N1;
  device const float*  X;
  int                  M;
  int                  K;
};

// Fused 2-matrix BF16 4-SG Split-K 1-row/TG GEMV (ssm_alpha + ssm_beta = 96 TGs x 4 SGs = 384 SGs!).
// Grid: (N0 + N1, ceil(M / 8), 1), Block: 128.
kernel void k_ncm_bf16_multi2_m16(
    constant NcmBf16Multi2Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int g = int(tgid.x);
  const int m0 = int(tgid.y) * 8;
  if (m0 >= a.M) return;
  device const ushort* W = nullptr;
  device float* Y = nullptr;
  int n = 0, N_out = 0;
  if (g < a.N0) { W = a.W0; Y = a.Y0; n = g; N_out = a.N0; }
  else if (g < a.N0 + a.N1) { W = a.W1; Y = a.Y1; n = g - a.N0; N_out = a.N1; }
  else { return; }

  const int cnt = min(8, a.M - m0);
  const int k8 = a.K >> 3;
  device const uint4* w = (device const uint4*)(W + ulong(n) * ulong(a.K));
  device const float4* xp[8];
  for (int m = 0; m < cnt; ++m) {
    xp[m] = (device const float4*)(a.X + ulong(m0 + m) * ulong(a.K));
  }

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int c = int(sg) * 32 + int(lane); c < k8; c += 128) {
    const uint4 u = w[c];
    const float4 wa = as_type<float4>(uint4(u.x << 16u, u.x & 0xFFFF0000u, u.y << 16u, u.y & 0xFFFF0000u));
    const float4 wb = as_type<float4>(uint4(u.z << 16u, u.z & 0xFFFF0000u, u.w << 16u, u.w & 0xFFFF0000u));
    for (int m = 0; m < cnt; ++m) {
      acc[m] += dot(wa, xp[m][c * 2 + 0]) + dot(wb, xp[m][c * 2 + 1]);
    }
  }
  threadgroup float s_red[4][8];
  for (int m = 0; m < cnt; ++m) {
    const float s = simd_sum(acc[m]);
    if (lane == 0u) s_red[sg][m] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && int(lane) < cnt) {
    const int m = int(lane);
    Y[ulong(m0 + m) * ulong(N_out) + ulong(n)] =
        (s_red[0][m] + s_red[1][m]) + (s_red[2][m] + s_red[3][m]);
  }
}

// ---------------------------------------------------------------------------
// 19. Fused 6-Way M=9..16 Q8 AMX, 4-SG Split-K Q8 AMX (M=2..16), and
//     Compact Active-Expert Weight-Reusing FITQ2 MoE (M = 2..63).
// ---------------------------------------------------------------------------

// Fused 6-matrix single-simdgroup N=16 x M=16 Exact int8-in-half Q8_0 SoA x Q8_1 AMX GEMM.
// Requires each fused matrix's rows to be a multiple of 16.
// Grid: ((total_n + 15) / 16, 1, 1), Block: 32.
kernel void k_ncm_q8_multi_proj_1sg_m16(
    constant NcmQ8MultiProjArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int g_row = int(tgid.x) * 16;
  const int wg_m = int(tgid.y) * 16;
  if (wg_m >= a.M) return;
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

  threadgroup half  sX[16 * 36];
  threadgroup half  sW[16 * 36];
  threadgroup float sXd[16];
  threadgroup float sWd[16];
  threadgroup float sC[16 * 16];

  const int nblk = a.K >> 5;
  const int row = int(lane >> 1u);
  const int wh  = int(lane & 1u);

  const bool wok = (n0 + row < N_out);
  device const uint4*  wrow = wok ? (device const uint4*)(Wq + ulong(n0 + row) * ulong(a.K)) : nullptr;
  device const ushort* drow = wok ? (Wd + ulong(n0 + row) * ulong(a.d_row_stride)) : nullptr;
  const int xm = wg_m + row;
  const bool xok = (xm < a.M);
  const int xr_safe = min(xm, a.M - 1);
  device const uint4* xrow = (device const uint4*)(a.X_qs + ulong(xr_safe) * ulong(a.K));
  device const float* xdrow = a.X_d + ulong(xr_safe) * ulong(nblk);

  float reg_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const int lr0 = int(lane >> 4u);
  const int lc  = int(lane & 15u);

  uint4 px = uint4(0u), pw = uint4(0u);
  float pxd = 0.0f;
  ushort pwd = 0u;
  if (nblk > 0) {
    px = xrow[wh];
    pxd = xok ? xdrow[0] : 0.0f;
    if (wok) { pw = wrow[wh]; pwd = drow[0]; }
  }

  for (int b = 0; b < nblk; ++b) {
    threadgroup half4* sx4 = (threadgroup half4*)(sX + row * 36 + (wh << 4));
    ncm_unpack_q8_u32_to_half4_exact(px.x, sx4 + 0);
    ncm_unpack_q8_u32_to_half4_exact(px.y, sx4 + 1);
    ncm_unpack_q8_u32_to_half4_exact(px.z, sx4 + 2);
    ncm_unpack_q8_u32_to_half4_exact(px.w, sx4 + 3);
    if (wh == 0) sXd[row] = pxd;

    threadgroup half4* sw4 = (threadgroup half4*)(sW + row * 36 + (wh << 4));
    if (wok) {
      ncm_unpack_q8_u32_to_half4_exact(pw.x, sw4 + 0);
      ncm_unpack_q8_u32_to_half4_exact(pw.y, sw4 + 1);
      ncm_unpack_q8_u32_to_half4_exact(pw.z, sw4 + 2);
      ncm_unpack_q8_u32_to_half4_exact(pw.w, sw4 + 3);
      if (wh == 0) sWd[row] = f16_to_f32(pwd);
    } else {
      sw4[0] = half4(0.0h); sw4[1] = half4(0.0h); sw4[2] = half4(0.0h); sw4[3] = half4(0.0h);
      if (wh == 0) sWd[row] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (b + 1 < nblk) {
      px = xrow[(b + 1) * 2 + wh];
      pxd = xok ? xdrow[b + 1] : 0.0f;
      if (wok) { pw = wrow[(b + 1) * 2 + wh]; pwd = drow[b + 1]; }
    }

    simdgroup_float8x8 blk00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 blk01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 blk10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 blk11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa0, fa1, fb0, fb1;
      simdgroup_load(fa0, sX + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + 8 * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(blk00, fa0, fb0, blk00);
      simdgroup_multiply_accumulate(blk01, fa0, fb1, blk01);
      simdgroup_multiply_accumulate(blk10, fa1, fb0, blk10);
      simdgroup_multiply_accumulate(blk11, fa1, fb1, blk11);
    }
    simdgroup_store(blk00, sC, 16, ulong2(0, 0), false);
    simdgroup_store(blk01, sC + 8, 16, ulong2(0, 0), false);
    simdgroup_store(blk10, sC + 8 * 16, 16, ulong2(0, 0), false);
    simdgroup_store(blk11, sC + 8 * 16 + 8, 16, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float wd = sWd[lc];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = lr0 + i * 2;
      reg_acc[i] = fma(sC[lr * 16 + lc], sXd[lr] * wd, reg_acc[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int gn = n0 + lc;
  if (gn < N_out) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int gm = wg_m + lr0 + i * 2;
      if (gm < a.M) {
        Y[ulong(gm) * ulong(N_out) + ulong(gn)] = reg_acc[i];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 20. 4-SG Split-K Exact int8-in-half Q8 AMX N=16 x {M=8, M=16} + Fused Multi-Proj
//     4x more resident simdgroups/core on 60-core M3 Ultra for N <= 16384
//     (2.0x-5.3x faster on Nano's real 768..15360 shapes, <1e-6 exact parity!).
//     ZERO threadgroup_barrier inside K-loop; 1 single barrier at epilogue!
// ---------------------------------------------------------------------------

// Grid: ((N + 15) / 16, 1, 1), Block: 128 (4 simdgroups splitting K). TG: 9,344 B.
kernel void k_ncm_q8_wmma_4sg_n16_m8(
    constant NcmQ8AmxGemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 16;
  if (wg_n >= a.N || a.M <= 0) return;

  threadgroup half  sX_all[4][8 * 36];
  threadgroup half  sW_all[4][16 * 36];
  threadgroup float sXd_all[4][8];
  threadgroup float sWd_all[4][16];
  threadgroup float sC_all[4][8 * 16];

  threadgroup half*  sX  = sX_all[sg];
  threadgroup half*  sW  = sW_all[sg];
  threadgroup float* sXd = sXd_all[sg];
  threadgroup float* sWd = sWd_all[sg];
  threadgroup float* sC  = sC_all[sg];

  const int nblk = a.K >> 5;
  const int row = int(lane >> 1u);
  const int wh  = int(lane & 1u);

  const bool wok = (wg_n + row < a.N);
  device const uint4*  wrow = wok ? (device const uint4*)(a.W_qs + ulong(wg_n + row) * ulong(a.K)) : nullptr;
  device const ushort* drow = wok ? (a.W_d + ulong(wg_n + row) * ulong(a.d_row_stride)) : nullptr;
  const bool xok = (row < 8 && row < a.M);
  const int xr_safe = min(row, a.M - 1);
  device const uint4* xrow = (row < 8) ? (device const uint4*)(a.X_qs + ulong(xr_safe) * ulong(a.K)) : nullptr;
  device const float* xdrow = (row < 8) ? (a.X_d + ulong(xr_safe) * ulong(nblk)) : nullptr;

  float reg_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int lr0 = int(lane >> 4u);
  const int lc  = int(lane & 15u);

  const int b_start = int(sg);
  uint4 px = uint4(0u), pw = uint4(0u);
  float pxd = 0.0f;
  ushort pwd = 0u;
  if (b_start < nblk) {
    if (row < 8) { px = xrow[b_start * 2 + wh]; pxd = xok ? xdrow[b_start] : 0.0f; }
    if (wok) { pw = wrow[b_start * 2 + wh]; pwd = drow[b_start]; }
  }

  for (int b = b_start; b < nblk; b += 4) {
    if (row < 8) {
      threadgroup half4* sx4 = (threadgroup half4*)(sX + row * 36 + (wh << 4));
      ncm_unpack_q8_u32_to_half4_exact(px.x, sx4 + 0);
      ncm_unpack_q8_u32_to_half4_exact(px.y, sx4 + 1);
      ncm_unpack_q8_u32_to_half4_exact(px.z, sx4 + 2);
      ncm_unpack_q8_u32_to_half4_exact(px.w, sx4 + 3);
      if (wh == 0) sXd[row] = pxd;
    }
    threadgroup half4* sw4 = (threadgroup half4*)(sW + row * 36 + (wh << 4));
    if (wok) {
      ncm_unpack_q8_u32_to_half4_exact(pw.x, sw4 + 0);
      ncm_unpack_q8_u32_to_half4_exact(pw.y, sw4 + 1);
      ncm_unpack_q8_u32_to_half4_exact(pw.z, sw4 + 2);
      ncm_unpack_q8_u32_to_half4_exact(pw.w, sw4 + 3);
      if (wh == 0) sWd[row] = f16_to_f32(pwd);
    } else {
      sw4[0] = half4(0.0h); sw4[1] = half4(0.0h); sw4[2] = half4(0.0h); sw4[3] = half4(0.0h);
      if (wh == 0) sWd[row] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (b + 4 < nblk) {
      if (row < 8) { px = xrow[(b + 4) * 2 + wh]; pxd = xok ? xdrow[b + 4] : 0.0f; }
      if (wok) { pw = wrow[(b + 4) * 2 + wh]; pwd = drow[b + 4]; }
    }

    simdgroup_float8x8 blk0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 blk1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa, fb0, fb1;
      simdgroup_load(fa, sX + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(blk0, fa, fb0, blk0);
      simdgroup_multiply_accumulate(blk1, fa, fb1, blk1);
    }
    simdgroup_store(blk0, sC, 16, ulong2(0, 0), false);
    simdgroup_store(blk1, sC + 8, 16, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float wd = sWd[lc];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int lr = lr0 + i * 2;
      reg_acc[i] = fma(sC[lr * 16 + lc], sXd[lr] * wd, reg_acc[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int lr = lr0 + i * 2;
    sC[lr * 16 + lc] = reg_acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const int gn = wg_n + lc;
    if (gn < a.N) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int gm = lr0 + i * 2;
        if (gm < a.M) {
          const int idx = gm * 16 + lc;
          const float tot = (sC_all[0][idx] + sC_all[1][idx]) + (sC_all[2][idx] + sC_all[3][idx]);
          const ulong oi = ulong(gm) * ulong(a.N) + ulong(gn);
          a.Y[oi] = (a.add_residual != 0) ? (a.Y[oi] + tot) : tot;
        }
      }
    }
  }
}

// Grid: ((N + 15) / 16, 1, 1), Block: 128 (4 simdgroups splitting K). TG: 13,824 B.
kernel void k_ncm_q8_wmma_4sg_n16_m16(
    constant NcmQ8AmxGemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 16;
  const int wg_m = int(tgid.y) * 16;
  if (wg_n >= a.N || wg_m >= a.M) return;

  threadgroup half  sX_all[4][16 * 36];
  threadgroup half  sW_all[4][16 * 36];
  threadgroup float sXd_all[4][16];
  threadgroup float sWd_all[4][16];
  threadgroup float sC_all[4][16 * 16];

  threadgroup half*  sX  = sX_all[sg];
  threadgroup half*  sW  = sW_all[sg];
  threadgroup float* sXd = sXd_all[sg];
  threadgroup float* sWd = sWd_all[sg];
  threadgroup float* sC  = sC_all[sg];

  const int nblk = a.K >> 5;
  const int row = int(lane >> 1u);
  const int wh  = int(lane & 1u);

  const bool wok = (wg_n + row < a.N);
  device const uint4*  wrow = wok ? (device const uint4*)(a.W_qs + ulong(wg_n + row) * ulong(a.K)) : nullptr;
  device const ushort* drow = wok ? (a.W_d + ulong(wg_n + row) * ulong(a.d_row_stride)) : nullptr;
  const int xm = wg_m + row;
  const bool xok = (xm < a.M);
  const int xr_safe = min(xm, a.M - 1);
  device const uint4* xrow = (device const uint4*)(a.X_qs + ulong(xr_safe) * ulong(a.K));
  device const float* xdrow = a.X_d + ulong(xr_safe) * ulong(nblk);

  float reg_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const int lr0 = int(lane >> 4u);
  const int lc  = int(lane & 15u);

  const int b_start = int(sg);
  uint4 px = uint4(0u), pw = uint4(0u);
  float pxd = 0.0f;
  ushort pwd = 0u;
  if (b_start < nblk) {
    px = xrow[b_start * 2 + wh];
    pxd = xok ? xdrow[b_start] : 0.0f;
    if (wok) { pw = wrow[b_start * 2 + wh]; pwd = drow[b_start]; }
  }

  for (int b = b_start; b < nblk; b += 4) {
    threadgroup half4* sx4 = (threadgroup half4*)(sX + row * 36 + (wh << 4));
    ncm_unpack_q8_u32_to_half4_exact(px.x, sx4 + 0);
    ncm_unpack_q8_u32_to_half4_exact(px.y, sx4 + 1);
    ncm_unpack_q8_u32_to_half4_exact(px.z, sx4 + 2);
    ncm_unpack_q8_u32_to_half4_exact(px.w, sx4 + 3);
    if (wh == 0) sXd[row] = pxd;

    threadgroup half4* sw4 = (threadgroup half4*)(sW + row * 36 + (wh << 4));
    if (wok) {
      ncm_unpack_q8_u32_to_half4_exact(pw.x, sw4 + 0);
      ncm_unpack_q8_u32_to_half4_exact(pw.y, sw4 + 1);
      ncm_unpack_q8_u32_to_half4_exact(pw.z, sw4 + 2);
      ncm_unpack_q8_u32_to_half4_exact(pw.w, sw4 + 3);
      if (wh == 0) sWd[row] = f16_to_f32(pwd);
    } else {
      sw4[0] = half4(0.0h); sw4[1] = half4(0.0h); sw4[2] = half4(0.0h); sw4[3] = half4(0.0h);
      if (wh == 0) sWd[row] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (b + 4 < nblk) {
      px = xrow[(b + 4) * 2 + wh];
      pxd = xok ? xdrow[b + 4] : 0.0f;
      if (wok) { pw = wrow[(b + 4) * 2 + wh]; pwd = drow[b + 4]; }
    }

    simdgroup_float8x8 blk00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 blk01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 blk10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 blk11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa0, fa1, fb0, fb1;
      simdgroup_load(fa0, sX + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + 8 * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(blk00, fa0, fb0, blk00);
      simdgroup_multiply_accumulate(blk01, fa0, fb1, blk01);
      simdgroup_multiply_accumulate(blk10, fa1, fb0, blk10);
      simdgroup_multiply_accumulate(blk11, fa1, fb1, blk11);
    }
    simdgroup_store(blk00, sC, 16, ulong2(0, 0), false);
    simdgroup_store(blk01, sC + 8, 16, ulong2(0, 0), false);
    simdgroup_store(blk10, sC + 8 * 16, 16, ulong2(0, 0), false);
    simdgroup_store(blk11, sC + 8 * 16 + 8, 16, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float wd = sWd[lc];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = lr0 + i * 2;
      reg_acc[i] = fma(sC[lr * 16 + lc], sXd[lr] * wd, reg_acc[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int lr = lr0 + i * 2;
    sC[lr * 16 + lc] = reg_acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const int gn = wg_n + lc;
    if (gn < a.N) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int lr = lr0 + i * 2;
        const int gm = wg_m + lr;
        if (gm < a.M) {
          const int idx = lr * 16 + lc;
          const float tot = (sC_all[0][idx] + sC_all[1][idx]) + (sC_all[2][idx] + sC_all[3][idx]);
          const ulong oi = ulong(gm) * ulong(a.N) + ulong(gn);
          a.Y[oi] = (a.add_residual != 0) ? (a.Y[oi] + tot) : tot;
        }
      }
    }
  }
}

// Fused 6-matrix 4-SG Split-K Exact int8-in-half Q8 AMX N=16 x M=8.
// Grid: ((total_n + 15) / 16, 1, 1), Block: 128.
kernel void k_ncm_q8_multi_proj_4sg_m8(
    constant NcmQ8MultiProjArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int g_row = int(tgid.x) * 16;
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

  threadgroup half  sX_all[4][8 * 36];
  threadgroup half  sW_all[4][16 * 36];
  threadgroup float sXd_all[4][8];
  threadgroup float sWd_all[4][16];
  threadgroup float sC_all[4][8 * 16];

  threadgroup half*  sX  = sX_all[sg];
  threadgroup half*  sW  = sW_all[sg];
  threadgroup float* sXd = sXd_all[sg];
  threadgroup float* sWd = sWd_all[sg];
  threadgroup float* sC  = sC_all[sg];

  const int nblk = a.K >> 5;
  const int row = int(lane >> 1u);
  const int wh  = int(lane & 1u);

  const bool wok = (n0 + row < N_out);
  device const uint4*  wrow = wok ? (device const uint4*)(Wq + ulong(n0 + row) * ulong(a.K)) : nullptr;
  device const ushort* drow = wok ? (Wd + ulong(n0 + row) * ulong(a.d_row_stride)) : nullptr;
  const bool xok = (row < 8 && row < a.M);
  const int xr_safe = min(row, a.M - 1);
  device const uint4* xrow = (row < 8) ? (device const uint4*)(a.X_qs + ulong(xr_safe) * ulong(a.K)) : nullptr;
  device const float* xdrow = (row < 8) ? (a.X_d + ulong(xr_safe) * ulong(nblk)) : nullptr;

  float reg_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int lr0 = int(lane >> 4u);
  const int lc  = int(lane & 15u);

  const int b_start = int(sg);
  uint4 px = uint4(0u), pw = uint4(0u);
  float pxd = 0.0f;
  ushort pwd = 0u;
  if (b_start < nblk) {
    if (row < 8) { px = xrow[b_start * 2 + wh]; pxd = xok ? xdrow[b_start] : 0.0f; }
    if (wok) { pw = wrow[b_start * 2 + wh]; pwd = drow[b_start]; }
  }

  for (int b = b_start; b < nblk; b += 4) {
    if (row < 8) {
      threadgroup half4* sx4 = (threadgroup half4*)(sX + row * 36 + (wh << 4));
      ncm_unpack_q8_u32_to_half4_exact(px.x, sx4 + 0);
      ncm_unpack_q8_u32_to_half4_exact(px.y, sx4 + 1);
      ncm_unpack_q8_u32_to_half4_exact(px.z, sx4 + 2);
      ncm_unpack_q8_u32_to_half4_exact(px.w, sx4 + 3);
      if (wh == 0) sXd[row] = pxd;
    }
    threadgroup half4* sw4 = (threadgroup half4*)(sW + row * 36 + (wh << 4));
    if (wok) {
      ncm_unpack_q8_u32_to_half4_exact(pw.x, sw4 + 0);
      ncm_unpack_q8_u32_to_half4_exact(pw.y, sw4 + 1);
      ncm_unpack_q8_u32_to_half4_exact(pw.z, sw4 + 2);
      ncm_unpack_q8_u32_to_half4_exact(pw.w, sw4 + 3);
      if (wh == 0) sWd[row] = f16_to_f32(pwd);
    } else {
      sw4[0] = half4(0.0h); sw4[1] = half4(0.0h); sw4[2] = half4(0.0h); sw4[3] = half4(0.0h);
      if (wh == 0) sWd[row] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (b + 4 < nblk) {
      if (row < 8) { px = xrow[(b + 4) * 2 + wh]; pxd = xok ? xdrow[b + 4] : 0.0f; }
      if (wok) { pw = wrow[(b + 4) * 2 + wh]; pwd = drow[b + 4]; }
    }

    simdgroup_float8x8 blk0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 blk1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa, fb0, fb1;
      simdgroup_load(fa, sX + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(blk0, fa, fb0, blk0);
      simdgroup_multiply_accumulate(blk1, fa, fb1, blk1);
    }
    simdgroup_store(blk0, sC, 16, ulong2(0, 0), false);
    simdgroup_store(blk1, sC + 8, 16, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float wd = sWd[lc];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int lr = lr0 + i * 2;
      reg_acc[i] = fma(sC[lr * 16 + lc], sXd[lr] * wd, reg_acc[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int lr = lr0 + i * 2;
    sC[lr * 16 + lc] = reg_acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const int gn = n0 + lc;
    if (gn < N_out) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int gm = lr0 + i * 2;
        if (gm < a.M) {
          const int idx = gm * 16 + lc;
          Y[ulong(gm) * ulong(N_out) + ulong(gn)] =
              (sC_all[0][idx] + sC_all[1][idx]) + (sC_all[2][idx] + sC_all[3][idx]);
        }
      }
    }
  }
}

// Fused 6-matrix 4-SG Split-K Exact int8-in-half Q8 AMX N=16 x M=16.
// Grid: ((total_n + 15) / 16, 1, 1), Block: 128.
kernel void k_ncm_q8_multi_proj_4sg_m16(
    constant NcmQ8MultiProjArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int g_row = int(tgid.x) * 16;
  const int wg_m = int(tgid.y) * 16;
  if (wg_m >= a.M) return;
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

  threadgroup half  sX_all[4][16 * 36];
  threadgroup half  sW_all[4][16 * 36];
  threadgroup float sXd_all[4][16];
  threadgroup float sWd_all[4][16];
  threadgroup float sC_all[4][16 * 16];

  threadgroup half*  sX  = sX_all[sg];
  threadgroup half*  sW  = sW_all[sg];
  threadgroup float* sXd = sXd_all[sg];
  threadgroup float* sWd = sWd_all[sg];
  threadgroup float* sC  = sC_all[sg];

  const int nblk = a.K >> 5;
  const int row = int(lane >> 1u);
  const int wh  = int(lane & 1u);

  const bool wok = (n0 + row < N_out);
  device const uint4*  wrow = wok ? (device const uint4*)(Wq + ulong(n0 + row) * ulong(a.K)) : nullptr;
  device const ushort* drow = wok ? (Wd + ulong(n0 + row) * ulong(a.d_row_stride)) : nullptr;
  const int xm = wg_m + row;
  const bool xok = (xm < a.M);
  const int xr_safe = min(xm, a.M - 1);
  device const uint4* xrow = (device const uint4*)(a.X_qs + ulong(xr_safe) * ulong(a.K));
  device const float* xdrow = a.X_d + ulong(xr_safe) * ulong(nblk);

  float reg_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const int lr0 = int(lane >> 4u);
  const int lc  = int(lane & 15u);

  const int b_start = int(sg);
  uint4 px = uint4(0u), pw = uint4(0u);
  float pxd = 0.0f;
  ushort pwd = 0u;
  if (b_start < nblk) {
    px = xrow[b_start * 2 + wh];
    pxd = xok ? xdrow[b_start] : 0.0f;
    if (wok) { pw = wrow[b_start * 2 + wh]; pwd = drow[b_start]; }
  }

  for (int b = b_start; b < nblk; b += 4) {
    threadgroup half4* sx4 = (threadgroup half4*)(sX + row * 36 + (wh << 4));
    ncm_unpack_q8_u32_to_half4_exact(px.x, sx4 + 0);
    ncm_unpack_q8_u32_to_half4_exact(px.y, sx4 + 1);
    ncm_unpack_q8_u32_to_half4_exact(px.z, sx4 + 2);
    ncm_unpack_q8_u32_to_half4_exact(px.w, sx4 + 3);
    if (wh == 0) sXd[row] = pxd;

    threadgroup half4* sw4 = (threadgroup half4*)(sW + row * 36 + (wh << 4));
    if (wok) {
      ncm_unpack_q8_u32_to_half4_exact(pw.x, sw4 + 0);
      ncm_unpack_q8_u32_to_half4_exact(pw.y, sw4 + 1);
      ncm_unpack_q8_u32_to_half4_exact(pw.z, sw4 + 2);
      ncm_unpack_q8_u32_to_half4_exact(pw.w, sw4 + 3);
      if (wh == 0) sWd[row] = f16_to_f32(pwd);
    } else {
      sw4[0] = half4(0.0h); sw4[1] = half4(0.0h); sw4[2] = half4(0.0h); sw4[3] = half4(0.0h);
      if (wh == 0) sWd[row] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (b + 4 < nblk) {
      px = xrow[(b + 4) * 2 + wh];
      pxd = xok ? xdrow[b + 4] : 0.0f;
      if (wok) { pw = wrow[(b + 4) * 2 + wh]; pwd = drow[b + 4]; }
    }

    simdgroup_float8x8 blk00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 blk01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 blk10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 blk11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 fa0, fa1, fb0, fb1;
      simdgroup_load(fa0, sX + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fa1, sX + 8 * 36 + ks, 36, ulong2(0, 0), false);
      simdgroup_load(fb0, sW + 0 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_load(fb1, sW + 8 * 36 + ks, 36, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(blk00, fa0, fb0, blk00);
      simdgroup_multiply_accumulate(blk01, fa0, fb1, blk01);
      simdgroup_multiply_accumulate(blk10, fa1, fb0, blk10);
      simdgroup_multiply_accumulate(blk11, fa1, fb1, blk11);
    }
    simdgroup_store(blk00, sC, 16, ulong2(0, 0), false);
    simdgroup_store(blk01, sC + 8, 16, ulong2(0, 0), false);
    simdgroup_store(blk10, sC + 8 * 16, 16, ulong2(0, 0), false);
    simdgroup_store(blk11, sC + 8 * 16 + 8, 16, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const float wd = sWd[lc];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = lr0 + i * 2;
      reg_acc[i] = fma(sC[lr * 16 + lc], sXd[lr] * wd, reg_acc[i]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int lr = lr0 + i * 2;
    sC[lr * 16 + lc] = reg_acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const int gn = n0 + lc;
    if (gn < N_out) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int lr = lr0 + i * 2;
        const int gm = wg_m + lr;
        if (gm < a.M) {
          const int idx = lr * 16 + lc;
          Y[ulong(gm) * ulong(N_out) + ulong(gn)] =
              (sC_all[0][idx] + sC_all[1][idx]) + (sC_all[2][idx] + sC_all[3][idx]);
        }
      }
    }
  }
}

struct NcmMoeGroupSortActiveArgs {
  device const int*   topk_ids;
  device const float* topk_w;
  device int*         g_off;
  device int*         g_active;  // [E + 1]: g_active[0] = n_active, g_active[1..n_active] = eid
  device int*         g_m;
  device int*         g_slot;
  device float*       g_w;
  int                 M;
  int                 E;
  int                 top_k;
};

// Groups (m, slot) pairs by expert AND emits compact active expert list via parallel SIMD scan.
// Grid: (1, 1, 1), Block: 256.
kernel void k_ncm_moe_group_sort_active(
    constant NcmMoeGroupSortActiveArgs& a [[buffer(0)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_int s_cnt[1024];
  threadgroup atomic_int s_pos[1024];
  threadgroup int s_sg_c[8];
  threadgroup int s_sg_nz[8];
  threadgroup int s_chunk_c;
  threadgroup int s_chunk_nz;
  const int total = a.M * a.top_k;
  for (int e = int(tid); e < a.E; e += 256) {
    atomic_store_explicit(&s_cnt[e], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(tid); idx < total; idx += 256) {
    const int eid = a.topk_ids[idx];
    if (eid >= 0 && eid < a.E) atomic_fetch_add_explicit(&s_cnt[eid], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int running_c = 0;
  int running_nz = 0;
  for (int base = 0; base < a.E; base += 256) {
    const int e = base + int(tid);
    const int c = (e < a.E) ? atomic_load_explicit(&s_cnt[e], memory_order_relaxed) : 0;
    const int nz = (c > 0) ? 1 : 0;
    const int p_c = simd_prefix_exclusive_sum(c);
    const int p_nz = simd_prefix_exclusive_sum(nz);
    if (lane == 31u) {
      s_sg_c[sg] = p_c + c;
      s_sg_nz[sg] = p_nz + nz;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const int v_c = (lane < 8u) ? s_sg_c[lane] : 0;
      const int ex_c = simd_prefix_exclusive_sum(v_c);
      const int v_nz = (lane < 8u) ? s_sg_nz[lane] : 0;
      const int ex_nz = simd_prefix_exclusive_sum(v_nz);
      if (lane < 8u) {
        s_sg_c[lane] = ex_c;
        s_sg_nz[lane] = ex_nz;
      }
      if (lane == 7u) {
        s_chunk_c = ex_c + v_c;
        s_chunk_nz = ex_nz + v_nz;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e < a.E) {
      const int off = running_c + s_sg_c[sg] + p_c;
      a.g_off[e] = off;
      atomic_store_explicit(&s_pos[e], off, memory_order_relaxed);
      if (nz != 0) a.g_active[1 + running_nz + s_sg_nz[sg] + p_nz] = e;
    }
    running_c += s_chunk_c;
    running_nz += s_chunk_nz;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    a.g_off[a.E] = running_c;
    a.g_active[0] = running_nz;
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

struct NcmFitq2MoeReuseArgs {
  device const uchar* fm2e_blob;
  device const half*  X_rot;
  device const float* X_sum;
  device const int*   g_off;
  device const int*   g_active;
  device const int*   g_m;
  device const int*   g_slot;
  device const float* g_w;
  device half*        act_out;
  device float*       lat_partial;
  int                 top_k;
  int                 N_stride;
  int                 K_stride;
  float               clamp_scale;
};

// Compact active-expert weight-reusing FITQ2 W1 (zero empty TGs, zero 4-way divergence,
// reuses decoded char4 weights across up to 4 tokens per colliding expert!).
// Grid: (ceil(max_N / 32), M * top_k, 1), Block: 128.
kernel void k_ncm_fitq2_moe_w1_reuse(
    constant NcmFitq2MoeReuseArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int act_i = int(tgid.y);
  const int n_act = a.g_active[0];
  if (act_i >= n_act) return;

  const int r_tile0 = int(tgid.x) * 2;
  const int r0 = r_tile0 * 16;
  if (r0 >= a.N_stride) return;

  const int eid = a.g_active[1 + act_i];
  const int t0 = a.g_off[eid];
  const int t1 = a.g_off[eid + 1];
  if (t0 >= t1) return;

  device const NcmFm2eEntry* dir = (device const NcmFm2eEntry*)(a.fm2e_blob + 16u);
  const NcmFm2eEntry ent = dir[eid];
  if (uint(r0) >= ent.rows) {
    if (tid < 32u && r0 + int(tid) < a.N_stride) {
      for (int t = t0; t < t1; ++t) {
        const ulong pidx = ulong(a.g_m[t]) * ulong(a.top_k) + ulong(a.g_slot[t]);
        a.act_out[pidx * ulong(a.N_stride) + ulong(r0 + int(tid))] = 0.0h;
      }
    }
    return;
  }

  device const uchar* ftq = a.fm2e_blob + ent.byte_offset;
  const uint code_id = uint(ent.code_id);
  const uint tw = ncm_fitq2_expected_tw(code_id);
  const uint tr = ent.rows >> 4u;
  const uint tc = ent.cols >> 4u;
  const ulong tiles_bytes = ulong(tr) * ulong(tc) * ulong(tw) * 4ul;
  const ulong scales_off  = (32ul + tiles_bytes + 31ul) & ~31ul;
  device const uint*  tiles = (device const uint*)(ftq + 32u);
  device const float* s_eff = (device const float*)(ftq + scales_off);
  const float bias_i8 = (code_id == 3u) ? 0.0f : (128.0f - 32347.0f / 256.0f);
  const float inv_c = 1.0f / a.clamp_scale;

  const uint local_t = lane >> 2u;
  const uint lr = (lane & 3u) * 4u + sg;
  const bool has_rt1 = (uint(r0 + 16) < ent.rows);
  device const uint* row_base0 = tiles + ulong(r_tile0) * ulong(tc) * ulong(tw);
  device const uint* row_base1 = row_base0 + ulong(tc) * ulong(tw);

  for (int t = t0; t < t1; t += 4) {
    const int cnt = min(4, t1 - t);
    if (cnt == 1) {
      const ulong pidx = ulong(a.g_m[t]) * ulong(a.top_k) + ulong(a.g_slot[t]);
      device const half* xr = a.X_rot + pidx * ulong(a.K_stride);
      float acc0 = 0.0f, acc1 = 0.0f;
      if (code_id == 3u) {
        for (uint c_tile = local_t; c_tile < tc; c_tile += 8u) {
          const uint xo = c_tile * 16u;
          const half4 x0 = *((device const half4*)(xr + xo + 0u));
          const half4 x1 = *((device const half4*)(xr + xo + 4u));
          const half4 x2 = *((device const half4*)(xr + xo + 8u));
          const half4 x3 = *((device const half4*)(xr + xo + 12u));
          char4 w0, w1, w2, w3;
          ncm_fitq2_decode_row_t3p5(row_base0 + ulong(c_tile) * 28ul, lr, w0, w1, w2, w3);
          acc0 += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
          if (has_rt1) {
            ncm_fitq2_decode_row_t3p5(row_base1 + ulong(c_tile) * 28ul, lr, w0, w1, w2, w3);
            acc1 += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
          }
        }
      } else if (code_id == 2u) {
        for (uint c_tile = local_t; c_tile < tc; c_tile += 8u) {
          const uint xo = c_tile * 16u;
          const half4 x0 = *((device const half4*)(xr + xo + 0u));
          const half4 x1 = *((device const half4*)(xr + xo + 4u));
          const half4 x2 = *((device const half4*)(xr + xo + 8u));
          const half4 x3 = *((device const half4*)(xr + xo + 12u));
          char4 w0, w1, w2, w3;
          ncm_fitq2_decode_row_t3(row_base0 + ulong(c_tile) * 24ul, lr, w0, w1, w2, w3);
          acc0 += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
          if (has_rt1) {
            ncm_fitq2_decode_row_t3(row_base1 + ulong(c_tile) * 24ul, lr, w0, w1, w2, w3);
            acc1 += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
          }
        }
      } else {
        for (uint c_tile = local_t; c_tile < tc; c_tile += 8u) {
          const uint xo = c_tile * 16u;
          const half4 x0 = *((device const half4*)(xr + xo + 0u));
          const half4 x1 = *((device const half4*)(xr + xo + 4u));
          const half4 x2 = *((device const half4*)(xr + xo + 8u));
          const half4 x3 = *((device const half4*)(xr + xo + 12u));
          device const uint* twp0 = row_base0 + ulong(c_tile) * ulong(tw);
          acc0 += ncm_fitq2_dot16_h4(
              ncm_fitq2_decode_step_i8x4(twp0, lr, 0u, code_id),
              ncm_fitq2_decode_step_i8x4(twp0, lr, 1u, code_id),
              ncm_fitq2_decode_step_i8x4(twp0, lr, 2u, code_id),
              ncm_fitq2_decode_step_i8x4(twp0, lr, 3u, code_id), x0, x1, x2, x3);
          if (has_rt1) {
            device const uint* twp1 = row_base1 + ulong(c_tile) * ulong(tw);
            acc1 += ncm_fitq2_dot16_h4(
                ncm_fitq2_decode_step_i8x4(twp1, lr, 0u, code_id),
                ncm_fitq2_decode_step_i8x4(twp1, lr, 1u, code_id),
                ncm_fitq2_decode_step_i8x4(twp1, lr, 2u, code_id),
                ncm_fitq2_decode_step_i8x4(twp1, lr, 3u, code_id), x0, x1, x2, x3);
          }
        }
      }
      acc0 += simd_shuffle_xor(acc0, 4u); acc0 += simd_shuffle_xor(acc0, 8u); acc0 += simd_shuffle_xor(acc0, 16u);
      acc1 += simd_shuffle_xor(acc1, 4u); acc1 += simd_shuffle_xor(acc1, 8u); acc1 += simd_shuffle_xor(acc1, 16u);
      if (local_t == 0u) {
        const float xb = (bias_i8 != 0.0f) ? (bias_i8 * a.X_sum[pidx]) : 0.0f;
        device half* dst = a.act_out + pidx * ulong(a.N_stride);
        const uint row0 = uint(r0) + lr;
        if (row0 < uint(a.N_stride)) {
          dst[row0] = (row0 < ent.live_dim) ? half(ncm_clamped_relu2((acc0 + xb) * s_eff[row0], a.clamp_scale, inv_c)) : 0.0h;
        }
        const uint row1 = uint(r0 + 16) + lr;
        if (row1 < uint(a.N_stride)) {
          dst[row1] = (has_rt1 && row1 < ent.live_dim) ? half(ncm_clamped_relu2((acc1 + xb) * s_eff[row1], a.clamp_scale, inv_c)) : 0.0h;
        }
      }
    } else {
      ulong pidx[4];
      device const half* xr[4];
      for (int j = 0; j < cnt; ++j) {
        pidx[j] = ulong(a.g_m[t + j]) * ulong(a.top_k) + ulong(a.g_slot[t + j]);
        xr[j] = a.X_rot + pidx[j] * ulong(a.K_stride);
      }
      float acc0[4] = {0.f, 0.f, 0.f, 0.f};
      float acc1[4] = {0.f, 0.f, 0.f, 0.f};
      for (uint c_tile = local_t; c_tile < tc; c_tile += 8u) {
        const uint xo = c_tile * 16u;
        char4 w0, w1, w2, w3;
        if (code_id == 3u) ncm_fitq2_decode_row_t3p5(row_base0 + ulong(c_tile) * 28ul, lr, w0, w1, w2, w3);
        else if (code_id == 2u) ncm_fitq2_decode_row_t3(row_base0 + ulong(c_tile) * 24ul, lr, w0, w1, w2, w3);
        else {
          device const uint* twp0 = row_base0 + ulong(c_tile) * ulong(tw);
          w0 = ncm_fitq2_decode_step_i8x4(twp0, lr, 0u, code_id);
          w1 = ncm_fitq2_decode_step_i8x4(twp0, lr, 1u, code_id);
          w2 = ncm_fitq2_decode_step_i8x4(twp0, lr, 2u, code_id);
          w3 = ncm_fitq2_decode_step_i8x4(twp0, lr, 3u, code_id);
        }
        char4 u0, u1, u2, u3;
        if (has_rt1) {
          if (code_id == 3u) ncm_fitq2_decode_row_t3p5(row_base1 + ulong(c_tile) * 28ul, lr, u0, u1, u2, u3);
          else if (code_id == 2u) ncm_fitq2_decode_row_t3(row_base1 + ulong(c_tile) * 24ul, lr, u0, u1, u2, u3);
          else {
            device const uint* twp1 = row_base1 + ulong(c_tile) * ulong(tw);
            u0 = ncm_fitq2_decode_step_i8x4(twp1, lr, 0u, code_id);
            u1 = ncm_fitq2_decode_step_i8x4(twp1, lr, 1u, code_id);
            u2 = ncm_fitq2_decode_step_i8x4(twp1, lr, 2u, code_id);
            u3 = ncm_fitq2_decode_step_i8x4(twp1, lr, 3u, code_id);
          }
        }
        for (int j = 0; j < cnt; ++j) {
          const half4 x0 = *((device const half4*)(xr[j] + xo + 0u));
          const half4 x1 = *((device const half4*)(xr[j] + xo + 4u));
          const half4 x2 = *((device const half4*)(xr[j] + xo + 8u));
          const half4 x3 = *((device const half4*)(xr[j] + xo + 12u));
          acc0[j] += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
          if (has_rt1) acc1[j] += ncm_fitq2_dot16_h4(u0, u1, u2, u3, x0, x1, x2, x3);
        }
      }
      const uint row0 = uint(r0) + lr;
      const uint row1 = uint(r0 + 16) + lr;
      const float se0 = (row0 < ent.live_dim) ? s_eff[row0] : 0.0f;
      const float se1 = (has_rt1 && row1 < ent.live_dim) ? s_eff[row1] : 0.0f;
      for (int j = 0; j < cnt; ++j) {
        float s0 = acc0[j]; s0 += simd_shuffle_xor(s0, 4u); s0 += simd_shuffle_xor(s0, 8u); s0 += simd_shuffle_xor(s0, 16u);
        float s1 = acc1[j]; s1 += simd_shuffle_xor(s1, 4u); s1 += simd_shuffle_xor(s1, 8u); s1 += simd_shuffle_xor(s1, 16u);
        if (local_t == 0u) {
          const float xb = (bias_i8 != 0.0f) ? (bias_i8 * a.X_sum[pidx[j]]) : 0.0f;
          device half* dst = a.act_out + pidx[j] * ulong(a.N_stride);
          if (row0 < uint(a.N_stride)) {
            dst[row0] = (row0 < ent.live_dim) ? half(ncm_clamped_relu2((s0 + xb) * se0, a.clamp_scale, inv_c)) : 0.0h;
          }
          if (row1 < uint(a.N_stride)) {
            dst[row1] = (has_rt1 && row1 < ent.live_dim) ? half(ncm_clamped_relu2((s1 + xb) * se1, a.clamp_scale, inv_c)) : 0.0h;
          }
        }
      }
    }
  }
}

// Compact active-expert weight-reusing FITQ2 W2 (32 rows/TG matching W1, zero empty TGs,
// zero 4-way divergence, reuses decoded char4 weights across up to 4 tokens per colliding expert!).
// Grid: (ceil(N / 32), M * top_k, 1), Block: 128.
kernel void k_ncm_fitq2_moe_w2_reuse(
    constant NcmFitq2MoeReuseArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int act_i = int(tgid.y);
  const int n_act = a.g_active[0];
  if (act_i >= n_act) return;

  const int r_tile0 = int(tgid.x) * 2;
  const int r0 = r_tile0 * 16;
  if (r0 >= a.N_stride) return;

  const int eid = a.g_active[1 + act_i];
  const int t0 = a.g_off[eid];
  const int t1 = a.g_off[eid + 1];
  if (t0 >= t1) return;

  device const NcmFm2eEntry* dir = (device const NcmFm2eEntry*)(a.fm2e_blob + 16u);
  const NcmFm2eEntry ent = dir[eid];
  device const uchar* ftq = a.fm2e_blob + ent.byte_offset;
  const uint code_id = uint(ent.code_id);
  const uint tw = ncm_fitq2_expected_tw(code_id);
  const uint tr = ent.rows >> 4u;
  const uint tc = ent.cols >> 4u;
  const ulong tiles_bytes = ulong(tr) * ulong(tc) * ulong(tw) * 4ul;
  const ulong scales_off  = (32ul + tiles_bytes + 31ul) & ~31ul;
  device const uint*  tiles = (device const uint*)(ftq + 32u);
  device const float* s_eff = (device const float*)(ftq + scales_off);
  const float bias_i8 = (code_id == 3u) ? 0.0f : (128.0f - 32347.0f / 256.0f);

  const uint local_t = lane >> 2u;
  const uint lr = (lane & 3u) * 4u + sg;
  const bool has_rt1 = (uint(r0 + 16) < ent.rows);
  device const uint* row_base0 = tiles + ulong(r_tile0) * ulong(tc) * ulong(tw);
  device const uint* row_base1 = row_base0 + ulong(tc) * ulong(tw);
  const uint row0 = uint(r0) + lr;
  const uint row1 = uint(r0 + 16) + lr;
  const float se0 = (row0 < uint(a.N_stride)) ? s_eff[row0] : 0.0f;
  const float se1 = (has_rt1 && row1 < uint(a.N_stride)) ? s_eff[row1] : 0.0f;

  for (int t = t0; t < t1; t += 4) {
    const int cnt = min(4, t1 - t);
    if (cnt == 1) {
      const ulong pidx = ulong(a.g_m[t]) * ulong(a.top_k) + ulong(a.g_slot[t]);
      const float wk = a.g_w[t];
      device const half* xk = a.X_rot + pidx * ulong(a.K_stride);
      float acc0 = 0.0f, acc1 = 0.0f;
      if (code_id == 3u) {
        for (uint c_tile = local_t; c_tile < tc; c_tile += 8u) {
          const uint xo = c_tile * 16u;
          const half4 x0 = *((device const half4*)(xk + xo + 0u));
          const half4 x1 = *((device const half4*)(xk + xo + 4u));
          const half4 x2 = *((device const half4*)(xk + xo + 8u));
          const half4 x3 = *((device const half4*)(xk + xo + 12u));
          char4 w0, w1, w2, w3;
          ncm_fitq2_decode_row_t3p5(row_base0 + ulong(c_tile) * 28ul, lr, w0, w1, w2, w3);
          acc0 += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
          if (has_rt1) {
            ncm_fitq2_decode_row_t3p5(row_base1 + ulong(c_tile) * 28ul, lr, w0, w1, w2, w3);
            acc1 += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
          }
        }
      } else if (code_id == 2u) {
        for (uint c_tile = local_t; c_tile < tc; c_tile += 8u) {
          const uint xo = c_tile * 16u;
          const half4 x0 = *((device const half4*)(xk + xo + 0u));
          const half4 x1 = *((device const half4*)(xk + xo + 4u));
          const half4 x2 = *((device const half4*)(xk + xo + 8u));
          const half4 x3 = *((device const half4*)(xk + xo + 12u));
          char4 w0, w1, w2, w3;
          ncm_fitq2_decode_row_t3(row_base0 + ulong(c_tile) * 24ul, lr, w0, w1, w2, w3);
          acc0 += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
          if (has_rt1) {
            ncm_fitq2_decode_row_t3(row_base1 + ulong(c_tile) * 24ul, lr, w0, w1, w2, w3);
            acc1 += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
          }
        }
      } else {
        for (uint c_tile = local_t; c_tile < tc; c_tile += 8u) {
          const uint xo = c_tile * 16u;
          const half4 x0 = *((device const half4*)(xk + xo + 0u));
          const half4 x1 = *((device const half4*)(xk + xo + 4u));
          const half4 x2 = *((device const half4*)(xk + xo + 8u));
          const half4 x3 = *((device const half4*)(xk + xo + 12u));
          device const uint* twp0 = row_base0 + ulong(c_tile) * ulong(tw);
          acc0 += ncm_fitq2_dot16_h4(
              ncm_fitq2_decode_step_i8x4(twp0, lr, 0u, code_id),
              ncm_fitq2_decode_step_i8x4(twp0, lr, 1u, code_id),
              ncm_fitq2_decode_step_i8x4(twp0, lr, 2u, code_id),
              ncm_fitq2_decode_step_i8x4(twp0, lr, 3u, code_id), x0, x1, x2, x3);
          if (has_rt1) {
            device const uint* twp1 = row_base1 + ulong(c_tile) * ulong(tw);
            acc1 += ncm_fitq2_dot16_h4(
                ncm_fitq2_decode_step_i8x4(twp1, lr, 0u, code_id),
                ncm_fitq2_decode_step_i8x4(twp1, lr, 1u, code_id),
                ncm_fitq2_decode_step_i8x4(twp1, lr, 2u, code_id),
                ncm_fitq2_decode_step_i8x4(twp1, lr, 3u, code_id), x0, x1, x2, x3);
          }
        }
      }
      acc0 += simd_shuffle_xor(acc0, 4u); acc0 += simd_shuffle_xor(acc0, 8u); acc0 += simd_shuffle_xor(acc0, 16u);
      acc1 += simd_shuffle_xor(acc1, 4u); acc1 += simd_shuffle_xor(acc1, 8u); acc1 += simd_shuffle_xor(acc1, 16u);
      if (local_t == 0u) {
        const float xb = (bias_i8 != 0.0f) ? (bias_i8 * a.X_sum[pidx]) : 0.0f;
        if (row0 < uint(a.N_stride)) {
          a.lat_partial[pidx * ulong(a.N_stride) + ulong(row0)] = (acc0 + xb) * se0 * wk;
        }
        if (has_rt1 && row1 < uint(a.N_stride)) {
          a.lat_partial[pidx * ulong(a.N_stride) + ulong(row1)] = (acc1 + xb) * se1 * wk;
        }
      }
    } else {
      ulong pidx[4];
      float wk[4];
      device const half* xk[4];
      for (int j = 0; j < cnt; ++j) {
        pidx[j] = ulong(a.g_m[t + j]) * ulong(a.top_k) + ulong(a.g_slot[t + j]);
        wk[j] = a.g_w[t + j];
        xk[j] = a.X_rot + pidx[j] * ulong(a.K_stride);
      }
      float acc0[4] = {0.f, 0.f, 0.f, 0.f};
      float acc1[4] = {0.f, 0.f, 0.f, 0.f};
      for (uint c_tile = local_t; c_tile < tc; c_tile += 8u) {
        const uint xo = c_tile * 16u;
        char4 w0, w1, w2, w3;
        if (code_id == 3u) ncm_fitq2_decode_row_t3p5(row_base0 + ulong(c_tile) * 28ul, lr, w0, w1, w2, w3);
        else if (code_id == 2u) ncm_fitq2_decode_row_t3(row_base0 + ulong(c_tile) * 24ul, lr, w0, w1, w2, w3);
        else {
          device const uint* twp0 = row_base0 + ulong(c_tile) * ulong(tw);
          w0 = ncm_fitq2_decode_step_i8x4(twp0, lr, 0u, code_id);
          w1 = ncm_fitq2_decode_step_i8x4(twp0, lr, 1u, code_id);
          w2 = ncm_fitq2_decode_step_i8x4(twp0, lr, 2u, code_id);
          w3 = ncm_fitq2_decode_step_i8x4(twp0, lr, 3u, code_id);
        }
        char4 u0, u1, u2, u3;
        if (has_rt1) {
          if (code_id == 3u) ncm_fitq2_decode_row_t3p5(row_base1 + ulong(c_tile) * 28ul, lr, u0, u1, u2, u3);
          else if (code_id == 2u) ncm_fitq2_decode_row_t3(row_base1 + ulong(c_tile) * 24ul, lr, u0, u1, u2, u3);
          else {
            device const uint* twp1 = row_base1 + ulong(c_tile) * ulong(tw);
            u0 = ncm_fitq2_decode_step_i8x4(twp1, lr, 0u, code_id);
            u1 = ncm_fitq2_decode_step_i8x4(twp1, lr, 1u, code_id);
            u2 = ncm_fitq2_decode_step_i8x4(twp1, lr, 2u, code_id);
            u3 = ncm_fitq2_decode_step_i8x4(twp1, lr, 3u, code_id);
          }
        }
        for (int j = 0; j < cnt; ++j) {
          const half4 x0 = *((device const half4*)(xk[j] + xo + 0u));
          const half4 x1 = *((device const half4*)(xk[j] + xo + 4u));
          const half4 x2 = *((device const half4*)(xk[j] + xo + 8u));
          const half4 x3 = *((device const half4*)(xk[j] + xo + 12u));
          acc0[j] += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
          if (has_rt1) acc1[j] += ncm_fitq2_dot16_h4(u0, u1, u2, u3, x0, x1, x2, x3);
        }
      }
      for (int j = 0; j < cnt; ++j) {
        float s0 = acc0[j]; s0 += simd_shuffle_xor(s0, 4u); s0 += simd_shuffle_xor(s0, 8u); s0 += simd_shuffle_xor(s0, 16u);
        float s1 = acc1[j]; s1 += simd_shuffle_xor(s1, 4u); s1 += simd_shuffle_xor(s1, 8u); s1 += simd_shuffle_xor(s1, 16u);
        if (local_t == 0u) {
          const float xb = (bias_i8 != 0.0f) ? (bias_i8 * a.X_sum[pidx[j]]) : 0.0f;
          if (row0 < uint(a.N_stride)) {
            a.lat_partial[pidx[j] * ulong(a.N_stride) + ulong(row0)] = (s0 + xb) * se0 * wk[j];
          }
          if (has_rt1 && row1 < uint(a.N_stride)) {
            a.lat_partial[pidx[j] * ulong(a.N_stride) + ulong(row1)] = (s1 + xb) * se1 * wk[j];
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Batched Multi-Slot DFlash-2 Kernels (Catalyst-Metal)
// ---------------------------------------------------------------------------

struct NcmDFlashConvBatchArgs {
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

kernel void k_ncm_dflash_conv_batch(
    constant NcmDFlashConvBatchArgs& a [[buffer(0)]],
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
  if (a.out_f16 != nullptr) a.out_f16[idx] = as_type<ushort>(half(y));
  if (a.out_bf16 != nullptr) a.out_bf16[idx] = ushort((as_type<uint>(y) + 0x7FFFu + ((as_type<uint>(y) >> 16u) & 1u)) >> 16u);
}

struct NcmDFlashQkNormRopeBatchArgs {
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

kernel void k_ncm_dflash_qk_norm_rope_batch(
    constant NcmDFlashQkNormRopeBatchArgs& a [[buffer(0)]],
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
      const float s_val = sin(freq), c_val = cos(freq);
      const float r0 = fma(y0, c_val, -y1 * s_val);
      const float r1 = fma(y0, s_val, y1 * c_val);
      y0 = r0; y1 = r1;
    }
    if (a.is_q != 0) {
      vec[tid] = y0;
      vec[int(tid) + half_hd] = y1;
    } else if (a.blk_k_dst != nullptr && a.blk_v_dst != nullptr && a.v_in != nullptr) {
      const ulong off = ulong(m) * ulong(row_dim) + ulong(h) * ulong(a.head_dim);
      a.blk_k_dst[off + ulong(tid)] = as_type<ushort>(half(y0));
      a.blk_k_dst[off + ulong(int(tid) + half_hd)] = as_type<ushort>(half(y1));
      a.blk_v_dst[off + ulong(tid)] = as_type<ushort>(half(a.v_in[off + ulong(tid)]));
      a.blk_v_dst[off + ulong(int(tid) + half_hd)] = as_type<ushort>(half(a.v_in[off + ulong(int(tid) + half_hd)]));
    }
  }
}

struct NcmDFlashBidirAttnBatchArgs {
  device const float*  q;
  device const ulong*  ctx_k_ptrs;
  device const ulong*  ctx_v_ptrs;
  device const int*    ctx_lens;
  device const ushort* blk_k;
  device const ushort* blk_v;
  device float*        out_f32;
  device ushort*       out_f16;
  int                  B_blk_arg;
  int                  M_total;
  int                  n_heads;
  int                  n_kv;
  int                  head_dim;
  int                  swa_window;
  int                  swa_ring_cap;
};

kernel void k_ncm_dflash_bidir_attn_batch(
    constant NcmDFlashBidirAttnBatchArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int qh = int(tgid.x);
  const int bm = int(tgid.y);
  const bool is_causal = (a.B_blk_arg < 0);
  const int B_blk = is_causal ? -a.B_blk_arg : a.B_blk_arg;
  if (qh >= a.n_heads || bm >= a.M_total || B_blk <= 0 || a.head_dim <= 0 || a.head_dim > 128) return;

  const int b_idx = bm / B_blk;
  const int m_loc = bm - b_idx * B_blk;
  const int gqa = (a.n_kv > 0) ? (a.n_heads / a.n_kv) : 1;
  const int kvh = (gqa > 1) ? (qh / gqa) : qh;
  const int qdim = a.n_heads * a.head_dim;
  const int kvdim = a.n_kv * a.head_dim;

  device const half* ctx_k = (device const half*)a.ctx_k_ptrs[b_idx];
  device const half* ctx_v = (device const half*)a.ctx_v_ptrs[b_idx];
  device const half* blk_kh = (device const half*)a.blk_k;
  device const half* blk_vh = (device const half*)a.blk_v;
  const int ctx_len = a.ctx_lens[b_idx];
  const int q_pos = ctx_len + m_loc;
  const int ctx_start =
      (a.swa_window > 0 && q_pos + 1 > a.swa_window) ? max(0, q_pos + 1 - a.swa_window) : 0;
  const int n_ctx = max(0, ctx_len - ctx_start);
  const int blk_vis = is_causal ? (m_loc + 1) : B_blk;
  const int total_kv = n_ctx + blk_vis;

  const float scale = rsqrt(float(a.head_dim));
  device const float* qp = a.q + ulong(bm) * ulong(qdim) + ulong(qh) * ulong(a.head_dim);
  float q_reg[4] = {0.f, 0.f, 0.f, 0.f};
  for (int j = 0; j < 4; ++j) {
    const int d = int(lane) * 4 + j;
    if (d < a.head_dim) q_reg[j] = qp[d] * scale;
  }
  float run_max = -1e30f, run_sum = 0.0f;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int t = int(sg); t < total_kv; t += 4) {
    device const half* kp = nullptr;
    device const half* vp = nullptr;
    if (t < n_ctx) {
      const int abs_p = ctx_start + t;
      const int st = (a.swa_ring_cap > 0) ? (abs_p % a.swa_ring_cap) : abs_p;
      const ulong off = ulong(st) * ulong(kvdim) + ulong(kvh) * ulong(a.head_dim);
      kp = ctx_k + off; vp = ctx_v + off;
    } else {
      const int bt = b_idx * B_blk + (t - n_ctx);
      const ulong off = ulong(bt) * ulong(kvdim) + ulong(kvh) * ulong(a.head_dim);
      kp = blk_kh + off; vp = blk_vh + off;
    }
    float dot_qk = 0.0f;
    for (int j = 0; j < 4; ++j) {
      const int d = int(lane) * 4 + j;
      if (d < a.head_dim) dot_qk = fma(q_reg[j], float(kp[d]), dot_qk);
    }
    dot_qk = simd_sum(dot_qk);
    const float m_new = max(run_max, dot_qk);
    const float alpha = exp(run_max - m_new);
    const float p = exp(dot_qk - m_new);
    run_sum = fma(run_sum, alpha, p);
    run_max = m_new;
    for (int j = 0; j < 4; ++j) {
      const int d = int(lane) * 4 + j;
      if (d < a.head_dim) acc[j] = fma(p, float(vp[d]), acc[j] * alpha);
    }
  }
  threadgroup float s_max[4], s_sum[4], s_out[4][128];
  if (lane == 0u) { s_max[sg] = run_max; s_sum[sg] = run_sum; }
  for (int j = 0; j < 4; ++j) {
    const int d = int(lane) * 4 + j;
    if (d < a.head_dim) s_out[sg][d] = acc[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float m_all = max(max(s_max[0], s_max[1]), max(s_max[2], s_max[3]));
  float w[4], denom = 0.0f;
  for (int wv = 0; wv < 4; ++wv) {
    w[wv] = (s_sum[wv] > 0.0f) ? exp(s_max[wv] - m_all) : 0.0f;
    denom += s_sum[wv] * w[wv];
  }
  const float inv = 1.0f / max(denom, 1e-30f);
  if (int(tid) < a.head_dim) {
    const float v = (s_out[0][tid] * w[0] + s_out[1][tid] * w[1] + s_out[2][tid] * w[2] + s_out[3][tid] * w[3]) * inv;
    const ulong oi = ulong(bm) * ulong(qdim) + ulong(qh) * ulong(a.head_dim) + ulong(tid);
    a.out_f32[oi] = v;
    if (a.out_f16 != nullptr) a.out_f16[oi] = as_type<ushort>(half(v));
  }
}

// Compact Active-Expert 16-Row AMX + 1-Row Zero-Barrier Hybrid FITQ2 MoE (W1 & W2)
// Grid: (ceil(N_stride / 64), max_act, 1), Block: 128 (4 simdgroups).
// - Indexes eid = a.g_active[1 + tgid.y] (zero empty expert TGs).
// - When cnt >= 2: all 4 simdgroups run 16x64 hardware AMX simdgroup_half8x8 (2x2 tiles/SG,
//   wn = sg * 16, zero wasted wm >= 16 simdgroups, 5,760 B SRAM, 1 weight read up to 16 tokens!).
// - When cnt == 1: falls straight into 4-SG zero-barrier register dot-product (64 rows/TG).
kernel void k_ncm_fitq2_moe_grouped_active_m16(
    constant NcmFitq2MoeReuseArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int act_i = int(tgid.y);
  if (act_i >= a.g_active[0]) return;
  const int wg_n = int(tgid.x) * 64;
  if (wg_n >= a.N_stride) return;

  const int eid = a.g_active[1 + act_i];
  const int t0 = a.g_off[eid];
  const int t1 = a.g_off[eid + 1];
  if (t0 >= t1) return;

  device const NcmFm2eEntry* dir = (device const NcmFm2eEntry*)(a.fm2e_blob + 16u);
  const NcmFm2eEntry ent = dir[eid];
  const bool is_w1 = (a.clamp_scale > 0.0f);
  if (is_w1 && uint(wg_n) >= ent.rows) {
    if (tid < 64u && wg_n + int(tid) < a.N_stride) {
      for (int t = t0; t < t1; ++t) {
        const ulong pidx = ulong(a.g_m[t]) * ulong(a.top_k) + ulong(a.g_slot[t]);
        a.act_out[pidx * ulong(a.N_stride) + ulong(wg_n + int(tid))] = 0.0h;
      }
    }
    return;
  }

  device const uchar* ftq = a.fm2e_blob + ent.byte_offset;
  const uint code_id = uint(ent.code_id);
  const uint tw = ncm_fitq2_expected_tw(code_id);
  const uint tr = ent.rows >> 4u;
  const uint tc = ent.cols >> 4u;
  const uint n_cpair = tc >> 1u;
  const ulong tiles_bytes = ulong(tr) * ulong(tc) * ulong(tw) * 4ul;
  const ulong scales_off  = (32ul + tiles_bytes + 31ul) & ~31ul;
  device const uint*  tiles = (device const uint*)(ftq + 32u);
  device const float* s_eff = (device const float*)(ftq + scales_off);
  const float bias_i8 = (code_id == 3u) ? 0.0f : (128.0f - 32347.0f / 256.0f);
  const float inv_c = is_w1 ? (1.0f / a.clamp_scale) : 0.0f;

  // Zero-barrier 1-token fast path (4 row-tiles = 64 rows across 128 threads, 8 K-lanes/row)
  if (t1 - t0 == 1) {
    const ulong pidx = ulong(a.g_m[t0]) * ulong(a.top_k) + ulong(a.g_slot[t0]);
    device const half* xr = a.X_rot + pidx * ulong(a.K_stride);
    const uint local_t = lane >> 2u;              // 0..7 along K
    const uint lr = (lane & 3u) * 4u + sg;        // 0..15 within 16-row tile
    const int rt0 = wg_n >> 4;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint c_tile = local_t; c_tile < tc; c_tile += 8u) {
      const uint xo = c_tile * 16u;
      const half4 x0 = *((device const half4*)(xr + xo + 0u));
      const half4 x1 = *((device const half4*)(xr + xo + 4u));
      const half4 x2 = *((device const half4*)(xr + xo + 8u));
      const half4 x3 = *((device const half4*)(xr + xo + 12u));
      for (int q = 0; q < 4; ++q) {
        if (uint(wg_n + q * 16) >= ent.rows) break;
        device const uint* twp = tiles + (ulong(rt0 + q) * ulong(tc) + ulong(c_tile)) * ulong(tw);
        char4 w0, w1, w2, w3;
        if (code_id == 3u) ncm_fitq2_decode_row_t3p5(twp, lr, w0, w1, w2, w3);
        else if (code_id == 2u) ncm_fitq2_decode_row_t3(twp, lr, w0, w1, w2, w3);
        else {
          w0 = ncm_fitq2_decode_step_i8x4(twp, lr, 0u, code_id);
          w1 = ncm_fitq2_decode_step_i8x4(twp, lr, 1u, code_id);
          w2 = ncm_fitq2_decode_step_i8x4(twp, lr, 2u, code_id);
          w3 = ncm_fitq2_decode_step_i8x4(twp, lr, 3u, code_id);
        }
        acc[q] += ncm_fitq2_dot16_h4(w0, w1, w2, w3, x0, x1, x2, x3);
      }
    }
    for (int q = 0; q < 4; ++q) {
      acc[q] += simd_shuffle_xor(acc[q], 4u);
      acc[q] += simd_shuffle_xor(acc[q], 8u);
      acc[q] += simd_shuffle_xor(acc[q], 16u);
    }
    if (local_t == 0u) {
      const float xb = (bias_i8 != 0.0f) ? (bias_i8 * a.X_sum[pidx]) : 0.0f;
      const float gw = is_w1 ? 1.0f : a.g_w[t0];
      for (int q = 0; q < 4; ++q) {
        const uint row = uint(wg_n + q * 16) + lr;
        if (row >= uint(a.N_stride)) break;
        if (is_w1) {
          a.act_out[pidx * ulong(a.N_stride) + ulong(row)] =
              (row < ent.live_dim) ? half(ncm_clamped_relu2((acc[q] + xb) * s_eff[row], a.clamp_scale, inv_c)) : 0.0h;
        } else if (row < ent.rows) {
          a.lat_partial[pidx * ulong(a.N_stride) + ulong(row)] = (acc[q] + xb) * s_eff[row] * gw;
        }
      }
    }
    return;
  }

  // 16-M x 64-N Hardware AMX Path (5,760 B SRAM = sX[16*36] + sW[64*36], aliased with sC[4*256 floats])
  threadgroup uint  smem[1440];
  threadgroup half*  sX = (threadgroup half*)smem;
  threadgroup half*  sW = (threadgroup half*)(smem + 288);
  threadgroup float* sC_sg = ((threadgroup float*)smem) + int(sg) * 256;
  threadgroup int   s_m[16], s_sl[16];
  threadgroup float s_w[16], s_xs[16];
  const int wn = int(sg) * 16;

  for (int t = t0; t < t1; t += 16) {
    const int cnt = min(16, t1 - t);
    const bool hi_m = (cnt > 8);
    if (tid < 16u) {
      if (int(tid) < cnt) {
        const int mi = a.g_m[t + int(tid)], sl = a.g_slot[t + int(tid)];
        s_m[tid] = mi; s_sl[tid] = sl;
        s_w[tid] = is_w1 ? 1.0f : a.g_w[t + int(tid)];
        s_xs[tid] = (bias_i8 != 0.0f) ? (bias_i8 * a.X_sum[ulong(mi) * ulong(a.top_k) + ulong(sl)]) : 0.0f;
      } else {
        s_m[tid] = -1; s_sl[tid] = 0; s_w[tid] = 0.0f; s_xs[tid] = 0.0f;
      }
    }
    for (uint idx4 = tid; idx4 < 16u * 8u; idx4 += 128u) {
      const uint r = idx4 >> 3u;
      if (int(r) >= cnt) *((threadgroup half4*)(sX + r * 36u + ((idx4 & 7u) << 2u))) = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 blk_acc[2][2];
    for (int im = 0; im < 2; ++im)
      for (int in = 0; in < 2; ++in)
        blk_acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint x_active_n4 = uint(cnt) * 8u;
    for (uint cp = 0u; cp < n_cpair; ++cp) {
      // All 128 threads decode 64 rows x 2 col-tiles of sW (100% lane utilization)
      const uint wr = tid >> 1u;
      const uint ct_loc = tid & 1u;
      const uint gn = uint(wg_n) + wr;
      if (gn < ent.rows) {
        device const uint* twp = tiles + (ulong(gn >> 4u) * ulong(tc) + ulong((cp << 1u) + ct_loc)) * ulong(tw);
        char4 w0, w1, w2, w3;
        if (code_id == 3u) ncm_fitq2_decode_row_t3p5(twp, gn & 15u, w0, w1, w2, w3);
        else if (code_id == 2u) ncm_fitq2_decode_row_t3(twp, gn & 15u, w0, w1, w2, w3);
        else {
          w0 = ncm_fitq2_decode_step_i8x4(twp, gn & 15u, 0u, code_id);
          w1 = ncm_fitq2_decode_step_i8x4(twp, gn & 15u, 1u, code_id);
          w2 = ncm_fitq2_decode_step_i8x4(twp, gn & 15u, 2u, code_id);
          w3 = ncm_fitq2_decode_step_i8x4(twp, gn & 15u, 3u, code_id);
        }
        threadgroup half* wp = sW + wr * 36u + ct_loc * 16u;
        *((threadgroup half4*)(wp + 0u))  = half4(w0);
        *((threadgroup half4*)(wp + 4u))  = half4(w1);
        *((threadgroup half4*)(wp + 8u))  = half4(w2);
        *((threadgroup half4*)(wp + 12u)) = half4(w3);
      } else {
        threadgroup half* wp = sW + wr * 36u + ct_loc * 16u;
        *((threadgroup half4*)(wp + 0u)) = half4(0.0h); *((threadgroup half4*)(wp + 4u)) = half4(0.0h);
        *((threadgroup half4*)(wp + 8u)) = half4(0.0h); *((threadgroup half4*)(wp + 12u)) = half4(0.0h);
      }
      if (tid < x_active_n4) {
        const uint r = tid >> 3u, c4 = (tid & 7u) << 2u;
        const ulong pidx = ulong(s_m[r]) * ulong(a.top_k) + ulong(s_sl[r]);
        *((threadgroup half4*)(sX + r * 36u + c4)) =
            *((device const half4*)(a.X_rot + pidx * ulong(a.K_stride) + ulong(cp * 32u + c4)));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint ks = 0u; ks < 32u; ks += 8u) {
        simdgroup_half8x8 ma0, mb0, mb1;
        simdgroup_load(ma0, sX + ks, 36, ulong2(0, 0), false);
        simdgroup_load(mb0, sW + (wn + 0) * 36 + ks, 36, ulong2(0, 0), true);
        simdgroup_load(mb1, sW + (wn + 8) * 36 + ks, 36, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(blk_acc[0][0], ma0, mb0, blk_acc[0][0]);
        simdgroup_multiply_accumulate(blk_acc[0][1], ma0, mb1, blk_acc[0][1]);
        if (hi_m) {
          simdgroup_half8x8 ma1;
          simdgroup_load(ma1, sX + 8 * 36 + ks, 36, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(blk_acc[1][0], ma1, mb0, blk_acc[1][0]);
          simdgroup_multiply_accumulate(blk_acc[1][1], ma1, mb1, blk_acc[1][1]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(blk_acc[0][0], sC_sg + 0, 16, ulong2(0, 0), false);
    simdgroup_store(blk_acc[0][1], sC_sg + 8, 16, ulong2(0, 0), false);
    if (hi_m) {
      simdgroup_store(blk_acc[1][0], sC_sg + 8 * 16 + 0, 16, ulong2(0, 0), false);
      simdgroup_store(blk_acc[1][1], sC_sg + 8 * 16 + 8, 16, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lane; idx < uint(cnt) * 16u; idx += 32u) {
      const int m_loc = int(idx >> 4u), n_loc = int(idx & 15u);
      const int gn = wg_n + wn + n_loc;
      if (gn >= a.N_stride) continue;
      const ulong pidx = ulong(s_m[m_loc]) * ulong(a.top_k) + ulong(s_sl[m_loc]);
      const float raw = sC_sg[m_loc * 16 + n_loc];
      if (is_w1) {
        a.act_out[pidx * ulong(a.N_stride) + ulong(gn)] =
            (uint(gn) < ent.live_dim) ? half(ncm_clamped_relu2((raw + s_xs[m_loc]) * s_eff[gn], a.clamp_scale, inv_c)) : 0.0h;
      } else if (uint(gn) < ent.rows) {
        a.lat_partial[pidx * ulong(a.N_stride) + ulong(gn)] = (raw + s_xs[m_loc]) * s_eff[gn] * s_w[m_loc];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
