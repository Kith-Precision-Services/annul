// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Metal 3.1 Kernels for Hearth (gpt-oss-120b).
//
// Paired with the 7 reused k_hearth_* Q8_0/BF16/Argmax kernels in metal_muse.metal,
// implements the complete Hearth v9 stack on Catalyst-Metal:
//   - Q8_0 embedding, fused RMSNorm (F32/BF16/FP16/Q8_1/FP16-paired)
//   - Fused QKV SOA Q8_0 x Q8_1 GEMV (M=1, M=2..16)
//   - NeoX YaRN RoPE (hd=64) + Q-FWHT + SWA-128 / Page-Outer Elastic Global KV (FP16/TQ8/TQ4)
//   - GQA 8:1 Decode Single/Split-KV + Reduce with per-head attention sinks & fused inv-FWHT64
//   - GQA 8:1 Prefill FlashAttn-2 (simdgroup_float8x8, attention sinks, fused inv-FWHT64)
//   - F32 Router + Top-4 Softmax + GPU Bucket Builder
//   - Grouped SOA MXFP4 MoE W13 (clamped SwiGLU) + W2 (M=1, GEMV, simdgroup_half8x8 WMMA32/64)
//   - Fused MoE residual reduce + next-layer RMSNorm
//   - Hearth v9 Gated 3-Pass Loop Sidecar + Per-Request Dynamic LoRA (mixed-batch safe)

// ---------------------------------------------------------------------------
// Local Helpers & ABI Structs (matching hearth_aql_kernels.hpp)
// ---------------------------------------------------------------------------

struct HearthRowMeta {
  int slot;
  int pos;
  int is_prefill;
  int pad;
};

struct HearthPrefillTile {
  int row_start;
  int row_count;
  int slot;
  int first_pos;
};

struct HearthMoeTicket {
  int expert_id;
  int offset;
  int count;
  int pad;
};

inline float hearth_swiglu(float g, float u, float alpha, float limit) {
  g = min(g, limit);
  u = clamp(u, -limit, limit);
  const float sig = 1.0f / (1.0f + exp(-alpha * g));
  return (g * sig) * (u + 1.0f);
}

inline int hearth_dot_i8x16(uint4 a, uint4 b) {
  const char4 a0 = as_type<char4>(a.x), b0 = as_type<char4>(b.x);
  const char4 a1 = as_type<char4>(a.y), b1 = as_type<char4>(b.y);
  const char4 a2 = as_type<char4>(a.z), b2 = as_type<char4>(b.z);
  const char4 a3 = as_type<char4>(a.w), b3 = as_type<char4>(b.w);
  int acc = 0;
  acc += int(a0.x) * int(b0.x) + int(a0.y) * int(b0.y) + int(a0.z) * int(b0.z) + int(a0.w) * int(b0.w);
  acc += int(a1.x) * int(b1.x) + int(a1.y) * int(b1.y) + int(a1.z) * int(b1.z) + int(a1.w) * int(b1.w);
  acc += int(a2.x) * int(b2.x) + int(a2.y) * int(b2.y) + int(a2.z) * int(b2.z) + int(a2.w) * int(b2.w);
  acc += int(a3.x) * int(b3.x) + int(a3.y) * int(b3.y) + int(a3.z) * int(b3.z) + int(a3.w) * int(b3.w);
  return acc;
}

inline void hearth_fwht64_simd32_strided(thread float o[2], uint lane, bool inverse) {
  const int il = int(lane);
  if (!inverse) {
    o[0] *= tq_fwht_sign(il);
    o[1] *= tq_fwht_sign(il + 32);
  }
  for (ushort mask = 1u; mask < 32u; mask <<= 1u) {
    const float sgn = ((lane & uint(mask)) != 0u) ? -1.0f : 1.0f;
    o[0] = simd_shuffle_xor(o[0], mask) + sgn * o[0];
    o[1] = simd_shuffle_xor(o[1], mask) + sgn * o[1];
  }
  {
    const float a = (o[0] + o[1]) * kTqInvSqrt64;
    const float b = (o[0] - o[1]) * kTqInvSqrt64;
    o[0] = a;
    o[1] = b;
  }
  if (inverse) {
    o[0] *= tq_fwht_sign(il);
    o[1] *= tq_fwht_sign(il + 32);
  }
}

// Zero-TG constant MXFP4 E2M1 pair decode (Wave 3B 1e5c9d6: 0 B TG, 0 init loop, 0 barrier!).
inline half2 hearth_mxfp4_pair_const(uint byte_val) {
  return half2(half(kMetalMxfp4E2M1Doubled[byte_val & 15u]),
               half(kMetalMxfp4E2M1Doubled[(byte_val >> 4u) & 15u]));
}

inline float hearth_dot_mxfp4x8_const(uint b4, uint4 raw_xp) {
  const half2 x0 = as_type<half2>(raw_xp.x);
  const half2 x1 = as_type<half2>(raw_xp.y);
  const half2 x2 = as_type<half2>(raw_xp.z);
  const half2 x3 = as_type<half2>(raw_xp.w);
  const half2 s01 = fma(hearth_mxfp4_pair_const(b4 & 0xffu), x0,
                        hearth_mxfp4_pair_const((b4 >> 8u) & 0xffu) * x1);
  const half2 s23 = fma(hearth_mxfp4_pair_const((b4 >> 16u) & 0xffu), x2,
                        hearth_mxfp4_pair_const((b4 >> 24u) & 0xffu) * x3);
  const half2 s = s01 + s23;
  return float(s.x) + float(s.y);
}

inline void hearth_init_mxfp4_pair_lut(threadgroup half2* sPair, uint tid, uint block_size) {
  for (uint i = tid; i < 256u; i += block_size) {
    sPair[i] = half2(half(kMetalMxfp4E2M1Doubled[i & 15u]),
                     half(kMetalMxfp4E2M1Doubled[(i >> 4u) & 15u]));
  }
}

inline float hearth_dot_mxfp4x8(uint b4, threadgroup const half2* sPair, uint4 raw_xp) {
  const half2 x0 = as_type<half2>(raw_xp.x);
  const half2 x1 = as_type<half2>(raw_xp.y);
  const half2 x2 = as_type<half2>(raw_xp.z);
  const half2 x3 = as_type<half2>(raw_xp.w);
  const half2 p0 = sPair[b4 & 0xffu];
  const half2 p1 = sPair[(b4 >> 8u) & 0xffu];
  const half2 p2 = sPair[(b4 >> 16u) & 0xffu];
  const half2 p3 = sPair[(b4 >> 24u) & 0xffu];
  const half2 s01 = fma(p0, x0, p1 * x1);
  const half2 s23 = fma(p2, x2, p3 * x3);
  const half2 s = s01 + s23;
  return float(s.x) + float(s.y);
}

inline float hearth_dot_mxfp4x8_h2(
    half2 p0, half2 p1, half2 p2, half2 p3,
    half2 x0, half2 x1, half2 x2, half2 x3) {
  const half2 s01 = fma(p0, x0, p1 * x1);
  const half2 s23 = fma(p2, x2, p3 * x3);
  const half2 s = s01 + s23;
  return float(s.x) + float(s.y);
}

inline ulong hearth_glob_kv_slot(
    int phys_page, int n_glob_layers, int layer_pool_idx,
    int n_kv_heads, int kvh, int page_tokens, int in_page) {
  return (((ulong(phys_page) * ulong(n_glob_layers) + ulong(layer_pool_idx)) *
               ulong(n_kv_heads) +
           ulong(kvh)) *
          ulong(page_tokens)) +
         ulong(in_page);
}

// ---------------------------------------------------------------------------
// 1. Q8_0 Token Embedding Lookup
// Grid: (ceil(D / 128), M, 1), Block: 128.
// ---------------------------------------------------------------------------

struct HearthEmbedQ8Args {
  device const uchar* token_embd;
  device const int*   tokens;
  device float*       h_out;
  int                 M;
  int                 D;
  int                 vocab_size;
};

kernel void k_hearth_embed_q8_0(
    constant HearthEmbedQ8Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int m = int(tgid.y);
  if (m >= a.M) return;
  const int col = int(tgid.x) * 128 + int(tid);
  if (col >= a.D) return;

  int tok = a.tokens[m];
  if (tok < 0 || tok >= a.vocab_size) tok = 0;

  const int nblk = a.D >> 5;
  const ulong row_bytes = ulong(nblk) * 34ul;
  const int blk_idx = col >> 5;
  const int in_blk = col & 31;
  device const uchar* blk = a.token_embd + ulong(tok) * row_bytes + ulong(blk_idx) * 34ul;
  const ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
  const float d = f16_to_f32(d_bits);
  const char q = as_type<char>(blk[2 + in_blk]);
  a.h_out[ulong(m) * ulong(a.D) + ulong(col)] = d * float(q);
}

// ---------------------------------------------------------------------------
// 1b. Biweave Multimodal Vision Row Scatter: h_out[vis_rows[i], 0..D-1] = vis_embeds[i, 0..D-1]
// Grid: (vn, 1, 1), Block: 256.
// ---------------------------------------------------------------------------
struct HearthScatterRowsArgs {
  device const float* vis_embeds;
  device const int*   vis_rows;
  device float*       h_out;
  int                 vn;
  int                 D;
  int                 M;
};

kernel void k_hearth_scatter_rows_f32(
    constant HearthScatterRowsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int i = int(tgid.x);
  if (i >= a.vn) return;
  const int row = a.vis_rows[i];
  if (row < 0 || row >= a.M) return;
  device const float* src = a.vis_embeds + ulong(i) * ulong(a.D);
  device float* dst = a.h_out + ulong(row) * ulong(a.D);
  for (int col = int(tid); col < a.D; col += 256) {
    dst[col] = src[col];
  }
}

// ---------------------------------------------------------------------------
// 2. Fused RMSNorm -> F32 + optional BF16 + optional FP16 + optional Q8_1 + optional FP16-paired.
// Grid: (M, 1, 1), Block: 256.
// ---------------------------------------------------------------------------

struct HearthRmsNormArgs {
  device const float* x_in;
  device const float* weight;
  device float*       out_f32;
  device ushort*      out_bf16;
  device ushort*      out_fp16;
  device char*        out_q8_qs;
  device float*       out_q8_d;
  device uint*        out_fp16_paired;
  int                 M;
  int                 D;
  float               eps;
};

kernel void k_hearth_rmsnorm_f32_bf16(
    constant HearthRmsNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;

  device const float* x = a.x_in + ulong(m) * ulong(a.D);
  const int d4 = a.D >> 2;
  device const float4* x4 = (device const float4*)x;
  float ss = 0.0f;
  for (int c = int(tid); c < d4; c += 256) {
    const float4 v = x4[c];
    ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));
  }
  threadgroup float s_wave[8];
  const float total = metal_tg_sum256(ss, s_wave, lane, sg);
  const float inv_rms = rsqrt(total / float(a.D) + a.eps);

  const int nblk = a.D >> 5;
  device float* yf = a.out_f32 + ulong(m) * ulong(a.D);
  device ushort* yb = (a.out_bf16 != nullptr) ? (a.out_bf16 + ulong(m) * ulong(a.D)) : nullptr;
  device ushort* yh = (a.out_fp16 != nullptr) ? (a.out_fp16 + ulong(m) * ulong(a.D)) : nullptr;
  device char* yq = (a.out_q8_qs != nullptr) ? (a.out_q8_qs + ulong(m) * ulong(a.D)) : nullptr;
  device float* yd = (a.out_q8_d != nullptr) ? (a.out_q8_d + ulong(m) * ulong(nblk)) : nullptr;
  device uint* yfp = (a.out_fp16_paired != nullptr)
                         ? (a.out_fp16_paired + ulong(m) * ulong(a.D >> 1))
                         : nullptr;

  for (int b = int(sg); b < nblk; b += 8) {
    const int col = (b << 5) + int(lane);
    const float o = x[col] * inv_rms * a.weight[col];
    yf[col] = o;
    if (yb != nullptr) yb[col] = f32_to_bf16(o);
    if (yh != nullptr) yh[col] = f32_to_f16(o);
    if (yq != nullptr) {
      const float amax = simd_max(fabs(o));
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      yq[col] = char(clamp(int(rint(o * inv)), -127, 127));
      if (lane == 0u) yd[b] = sc;
    }
    if (yfp != nullptr) {
      const float o_hi = simd_shuffle_xor(o, 16u);
      if (lane < 16u) {
        const uint lo16 = uint(f32_to_f16(o));
        const uint hi16 = uint(f32_to_f16(o_hi));
        yfp[(b << 4) + int(lane)] = lo16 | (hi16 << 16u);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3A. Fused Q+K+V SOA Q8_0 x Q8_1 GEMV (M = 1, 2 rows/sg = 8 rows/tg).
// Grid: (ceil((Nq + Nk + Nv) / 8), 1, 1), Block: 128.
// ---------------------------------------------------------------------------

struct HearthQkvGemvM1Args {
  device const uchar*  Wq_qs;
  device const ushort* Wq_d;
  device const float*  bq;
  device const uchar*  Wk_qs;
  device const ushort* Wk_d;
  device const float*  bk;
  device const uchar*  Wv_qs;
  device const ushort* Wv_d;
  device const float*  bv;
  int                  d_row_stride;
  device const char*   X_qs;
  device const float*  X_d;
  device float*        Yq;
  device float*        Yk;
  device float*        Yv;
  int                  Nq;
  int                  Nk;
  int                  Nv;
  int                  K;
};

// 3A. Fused Q+K+V SOA Q8_0 x Q8_1 GEMV (M = 1, 2 rows/sg = 8 rows/tg, 2x K-unrolled).
// Grid: (ceil((Nq + Nk + Nv) / 8), 1, 1), Block: 128.
kernel void k_hearth_q8_0_qkv_gemv_m1(
    constant HearthQkvGemvM1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int g0 = (int(tgid.x) * 4 + int(sg)) * 2;
  const int total_N = a.Nq + a.Nk + a.Nv;
  if (g0 >= total_N) return;

  device const uchar* Wq = nullptr;
  device const ushort* Wd = nullptr;
  device const float* B = nullptr;
  device float* Y = nullptr;
  int n0 = 0;
  int N_out = 0;
  if (g0 < a.Nq) {
    Wq = a.Wq_qs; Wd = a.Wq_d; B = a.bq; Y = a.Yq; n0 = g0; N_out = a.Nq;
  } else if (g0 < a.Nq + a.Nk) {
    Wq = a.Wk_qs; Wd = a.Wk_d; B = a.bk; Y = a.Yk; n0 = g0 - a.Nq; N_out = a.Nk;
  } else {
    Wq = a.Wv_qs; Wd = a.Wv_d; B = a.bv; Y = a.Yv; n0 = g0 - a.Nq - a.Nk; N_out = a.Nv;
  }
  const bool has1 = (n0 + 1 < N_out);
  const int nblk = a.K >> 5;
  device const uint4* wq0 = (device const uint4*)(Wq + ulong(n0) * ulong(a.K));
  device const uint4* wq1 = has1 ? (wq0 + (ulong(a.K) >> 4)) : wq0;
  device const ushort* wd0 = Wd + ulong(n0) * ulong(a.d_row_stride);
  device const ushort* wd1 = has1 ? (wd0 + ulong(a.d_row_stride)) : wd0;
  device const uint4* xq = (device const uint4*)a.X_qs;

  const int blk_off = int(lane >> 1u);
  const int half_i = int(lane & 1u);
  float a0 = 0.0f, a1 = 0.0f;
  int b = blk_off;
  for (; b + 16 < nblk; b += 32) {
    const int i0 = (b << 1) + half_i;
    const int i1 = ((b + 16) << 1) + half_i;
    const uint4 xv0 = xq[i0], xv1 = xq[i1];
    const float xs0 = a.X_d[b], xs1 = a.X_d[b + 16];
    a0 = fma(f16_to_f32(wd0[b]) * xs0, float(hearth_dot_i8x16(wq0[i0], xv0)), a0);
    a1 = fma(f16_to_f32(wd1[b]) * xs0, float(hearth_dot_i8x16(wq1[i0], xv0)), a1);
    a0 = fma(f16_to_f32(wd0[b + 16]) * xs1, float(hearth_dot_i8x16(wq0[i1], xv1)), a0);
    a1 = fma(f16_to_f32(wd1[b + 16]) * xs1, float(hearth_dot_i8x16(wq1[i1], xv1)), a1);
  }
  if (b < nblk) {
    const int i0 = (b << 1) + half_i;
    const uint4 xv0 = xq[i0];
    const float xs0 = a.X_d[b];
    a0 = fma(f16_to_f32(wd0[b]) * xs0, float(hearth_dot_i8x16(wq0[i0], xv0)), a0);
    a1 = fma(f16_to_f32(wd1[b]) * xs0, float(hearth_dot_i8x16(wq1[i0], xv0)), a1);
  }
  a0 = simd_sum(a0);
  a1 = simd_sum(a1);
  if (lane == 0u) {
    Y[n0] = a0 + ((B != nullptr) ? B[n0] : 0.0f);
    if (has1) Y[n0 + 1] = a1 + ((B != nullptr) ? B[n0 + 1] : 0.0f);
  }
}

// ---------------------------------------------------------------------------
// 3B. Fused Q+K+V Multi-Row SOA Q8_0 x Q8_1 GEMV (M = 2..16).
// Grid: (ceil((Nq + Nk + Nv) / 4), 1, 1), Block: 128.
// ---------------------------------------------------------------------------

struct HearthQkvGemvMultiArgs {
  device const uchar*  Wq_qs;
  device const ushort* Wq_d;
  device const float*  bq;
  device const uchar*  Wk_qs;
  device const ushort* Wk_d;
  device const float*  bk;
  device const uchar*  Wv_qs;
  device const ushort* Wv_d;
  device const float*  bv;
  int                  d_row_stride;
  device const char*   X_qs;
  device const float*  X_d;
  device float*        Yq;
  device float*        Yk;
  device float*        Yv;
  int                  M;
  int                  Nq;
  int                  Nk;
  int                  Nv;
  int                  K;
};

kernel void k_hearth_q8_0_qkv_gemv_multi(
    constant HearthQkvGemvMultiArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int g_row = int(tgid.x) * 4 + int(sg);
  const int total_N = a.Nq + a.Nk + a.Nv;
  if (g_row >= total_N) return;

  device const uchar* Wq = nullptr;
  device const ushort* Wd = nullptr;
  device const float* B = nullptr;
  device float* Y = nullptr;
  int n = 0;
  int N_out = 0;
  if (g_row < a.Nq) {
    Wq = a.Wq_qs; Wd = a.Wq_d; B = a.bq; Y = a.Yq; n = g_row; N_out = a.Nq;
  } else if (g_row < a.Nq + a.Nk) {
    Wq = a.Wk_qs; Wd = a.Wk_d; B = a.bk; Y = a.Yk; n = g_row - a.Nq; N_out = a.Nk;
  } else {
    Wq = a.Wv_qs; Wd = a.Wv_d; B = a.bv; Y = a.Yv; n = g_row - a.Nq - a.Nk; N_out = a.Nv;
  }

  const int nblk = a.K >> 5;
  device const uint4* wq = (device const uint4*)(Wq + ulong(n) * ulong(a.K));
  device const ushort* wd = Wd + ulong(n) * ulong(a.d_row_stride);
  const int blk_off = int(lane >> 1u);
  const int half_i = int(lane & 1u);
  const float bv_val = (B != nullptr) ? B[n] : 0.0f;

  float acc[16] = {0.f};
  for (int b = blk_off; b < nblk; b += 16) {
    const int idx16 = (b << 1) + half_i;
    const uint4 q16 = wq[idx16];
    const float d = f16_to_f32(wd[b]);
    for (int m = 0; m < a.M && m < 16; ++m) {
      const uint4 xv = ((device const uint4*)(a.X_qs + ulong(m) * ulong(a.K)))[idx16];
      const float xs = a.X_d[ulong(m) * ulong(nblk) + ulong(b)];
      acc[m] = fma(d * xs, float(hearth_dot_i8x16(q16, xv)), acc[m]);
    }
  }
  for (int m = 0; m < a.M && m < 16; ++m) {
    const float s = simd_sum(acc[m]);
    if (lane == 0u) {
      Y[ulong(m) * ulong(N_out) + ulong(n)] = s + bv_val;
    }
  }
}

// ---------------------------------------------------------------------------
// 3C. Pipelined 16x64 SOA Q8_0 x BF16 simdgroup_half8x8 -> float8x8 GEMM (M = 2..16).
// Eliminates scalar INT32 q8_0_gemv_multi on Apple Silicon (6x faster at M=4..16!).
// Uses 10.625 KiB TG memory (<= 16 KiB -> 2+ WGs/core), global prefetch overlapping
// AMX, and has_hi_m guard for M <= 8.
// Grid: ((N + 63) / 64, 1, 1), Block: 128.
// ---------------------------------------------------------------------------

struct HearthQ8Wmma16Args {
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

inline void hearth_unpack_q8_u32_h4(uint qw, half hs, thread half4& out) {
  const char4 c4 = as_type<char4>(qw);
  out = half4(half(c4.x), half(c4.y), half(c4.z), half(c4.w)) * hs;
}

kernel void k_hearth_q8_0_wmma16(
    constant HearthQ8Wmma16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int wg_n = int(tgid.x) * 64;
  if (wg_n >= a.N || a.M <= 0) return;

  // sX[16][68] (2,176 B) + sW[64][68] (8,704 B) = 10,880 B (<= 16 KiB), aliased with sC[16][64] (4,096 B).
  threadgroup uint s_tg[2720];
  threadgroup half*  sX = (threadgroup half*)(s_tg + 0);
  threadgroup half*  sW = (threadgroup half*)(s_tg + 544);
  threadgroup float* sC = (threadgroup float*)(s_tg + 0);

  const int nblk = a.K >> 5;
  const int wr = int(tid >> 1u);          // 0..63
  const int wb = int(tid & 1u);           // 0..1 (2 blocks = 64 K per iter)
  const int xr = int(tid >> 3u);          // 0..15
  const int xc = int((tid & 7u) << 3u);   // 0, 8, ..., 56 (8 bf16s = 16B)

  device const uint4* wrow = (wg_n + wr < a.N)
      ? (device const uint4*)(a.W_qs + ulong(wg_n + wr) * ulong(a.K)) : nullptr;
  device const ushort* drow = (wg_n + wr < a.N)
      ? (a.W_d + ulong(wg_n + wr) * ulong(a.d_row_stride)) : nullptr;
  device const uint4* xrow = (xr < a.M)
      ? (device const uint4*)(a.X_bf16 + ulong(xr) * ulong(a.K)) : nullptr;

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

    // 1. Unpack prefetched BF16 X -> half4 into sX[16][68].
    threadgroup half4* dx = (threadgroup half4*)(sX + xr * 68 + xc);
    const uint4 lo = uint4(pf_x.x << 16u, pf_x.x & 0xFFFF0000u, pf_x.y << 16u, pf_x.y & 0xFFFF0000u);
    const uint4 hi = uint4(pf_x.z << 16u, pf_x.z & 0xFFFF0000u, pf_x.w << 16u, pf_x.w & 0xFFFF0000u);
    dx[0] = half4(as_type<float4>(lo));
    dx[1] = half4(as_type<float4>(hi));

    // 2. Unpack prefetched Q8_0 SOA + 64x scale into sW[64][68] (matches muse_q8_0_wmma_bf16_body).
    threadgroup half* sw_dst = sW + wr * 68 + w_col;
    if (bi < nblk && wrow != nullptr) {
      const half hs = half(f16_to_f32(pf_wd) * 64.0f);
      half4 v;
      hearth_unpack_q8_u32_h4(pf_wq0.x, hs, v); *((threadgroup half4*)(sw_dst + 0))  = v;
      hearth_unpack_q8_u32_h4(pf_wq0.y, hs, v); *((threadgroup half4*)(sw_dst + 4))  = v;
      hearth_unpack_q8_u32_h4(pf_wq0.z, hs, v); *((threadgroup half4*)(sw_dst + 8))  = v;
      hearth_unpack_q8_u32_h4(pf_wq0.w, hs, v); *((threadgroup half4*)(sw_dst + 12)) = v;
      hearth_unpack_q8_u32_h4(pf_wq1.x, hs, v); *((threadgroup half4*)(sw_dst + 16)) = v;
      hearth_unpack_q8_u32_h4(pf_wq1.y, hs, v); *((threadgroup half4*)(sw_dst + 20)) = v;
      hearth_unpack_q8_u32_h4(pf_wq1.z, hs, v); *((threadgroup half4*)(sw_dst + 24)) = v;
      hearth_unpack_q8_u32_h4(pf_wq1.w, hs, v); *((threadgroup half4*)(sw_dst + 28)) = v;
    } else {
      *((threadgroup uint4*)(sw_dst + 0))  = uint4(0u);
      *((threadgroup uint4*)(sw_dst + 8))  = uint4(0u);
      *((threadgroup uint4*)(sw_dst + 16)) = uint4(0u);
      *((threadgroup uint4*)(sw_dst + 24)) = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Global prefetch for b0 + 2 overlapping AMX compute!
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

    // 4. Hardware simdgroup_half8x8 -> float8x8 AMX across 64 K-elements.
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
    if (b_next < nblk) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_store(acc00, sC + wn, 64, ulong2(0, 0), false);
  simdgroup_store(acc01, sC + wn + 8, 64, ulong2(0, 0), false);
  if (has_hi_m) {
    simdgroup_store(acc10, sC + 8 * 64 + wn, 64, ulong2(0, 0), false);
    simdgroup_store(acc11, sC + 8 * 64 + wn + 8, 64, ulong2(0, 0), false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int out_elems = has_hi_m ? (16 * 64) : (8 * 64);
  for (int idx = int(tid); idx < out_elems; idx += 128) {
    const int gm = idx >> 6;
    const int lc = idx & 63;
    const int gn = wg_n + lc;
    if (gm < a.M && gn < a.N) {
      const float bv = (a.bias != nullptr) ? a.bias[gn] : 0.0f;
      const float val = sC[idx] * (1.0f / 64.0f) + bv;
      const ulong out_i = ulong(gm) * ulong(a.N) + ulong(gn);
      a.Y[out_i] = (a.add_residual != 0) ? (a.Y[out_i] + val) : val;
    }
  }
}

// ---------------------------------------------------------------------------
// 4. NeoX YaRN RoPE (hd=64) + Q-FWHT + SWA-128 / Page-Outer Global KV Scatter.
// Grid: (M, n_q_heads + n_kv_heads, 1), Block: 32.
// ---------------------------------------------------------------------------

struct HearthRopeScatterArgs {
  device float*               Q;
  device const float*         K_in;
  device const float*         V_in;
  device const float*         yarn_inv_freq;
  device const HearthRowMeta* row_meta;
  device const int*           page_table;
  device ushort*              swa_k_pool;
  device ushort*              swa_v_pool;
  device uchar*               glob_k_pool;
  device uchar*               glob_v_pool;
  device ushort*              glob_k_scales;
  device ushort*              glob_v_scales;
  int                         M;
  int                         n_q_heads;
  int                         n_kv_heads;
  int                         is_swa;
  int                         layer_pool_idx;
  int                         max_slots;
  int                         swa_ring;
  int                         max_pages_per_slot;
  int                         total_pages;
  int                         page_tokens;
  int                         kv_quant_mode;
  float                       yarn_mscale;
  int                         n_glob_layers;
};

kernel void k_hearth_rope_yarn_kv_scatter(
    constant HearthRopeScatterArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int m = int(tgid.x);
  const int h_idx = int(tgid.y);
  if (m >= a.M) return;

  const HearthRowMeta rm = a.row_meta[m];
  const float ang = float(rm.pos) * a.yarn_inv_freq[lane];
  const float cs = cos(ang) * a.yarn_mscale;
  const float sn = sin(ang) * a.yarn_mscale;

  if (h_idx < a.n_q_heads) {
    device float* qh = a.Q + (ulong(m) * ulong(a.n_q_heads) + ulong(h_idx)) * 64ul;
    const float x0 = qh[lane];
    const float x1 = qh[lane + 32u];
    float o[2] = {x0 * cs - x1 * sn, x0 * sn + x1 * cs};
    if (a.is_swa == 0 && a.kv_quant_mode != 0) {
      hearth_fwht64_simd32_strided(o, lane, false);
    }
    qh[lane] = o[0];
    qh[lane + 32u] = o[1];
    return;
  }

  const int kvh = h_idx - a.n_q_heads;
  if (kvh >= a.n_kv_heads) return;

  device const float* kh = a.K_in + (ulong(m) * ulong(a.n_kv_heads) + ulong(kvh)) * 64ul;
  device const float* vh = a.V_in + (ulong(m) * ulong(a.n_kv_heads) + ulong(kvh)) * 64ul;
  const float kx0 = kh[lane];
  const float kx1 = kh[lane + 32u];
  float ko[2] = {kx0 * cs - kx1 * sn, kx0 * sn + kx1 * cs};
  float vo[2] = {vh[lane], vh[lane + 32u]};

  if (a.is_swa != 0) {
    const int rp = rm.pos % a.swa_ring;
    const ulong base =
        (((ulong(a.layer_pool_idx) * ulong(a.max_slots) + ulong(rm.slot)) *
              ulong(a.n_kv_heads) +
          ulong(kvh)) *
             ulong(a.swa_ring) +
         ulong(rp)) *
        64ul;
    a.swa_k_pool[base + lane] = f32_to_f16(ko[0]);
    a.swa_k_pool[base + lane + 32u] = f32_to_f16(ko[1]);
    a.swa_v_pool[base + lane] = f32_to_f16(vo[0]);
    a.swa_v_pool[base + lane + 32u] = f32_to_f16(vo[1]);
    return;
  }

  const int page_logical = rm.pos / a.page_tokens;
  const int in_page = rm.pos - page_logical * a.page_tokens;
  const int phys_page =
      a.page_table[ulong(rm.slot) * ulong(a.max_pages_per_slot) + ulong(page_logical)];
  if (phys_page < 0 || phys_page >= a.total_pages) return;

  const ulong hs = hearth_glob_kv_slot(
      phys_page, a.n_glob_layers, a.layer_pool_idx, a.n_kv_heads, kvh, a.page_tokens, in_page);

  if (a.kv_quant_mode == 0) {
    device ushort* kd = (device ushort*)(a.glob_k_pool + hs * 128ul);
    device ushort* vd = (device ushort*)(a.glob_v_pool + hs * 128ul);
    kd[lane] = f32_to_f16(ko[0]);
    kd[lane + 32u] = f32_to_f16(ko[1]);
    vd[lane] = f32_to_f16(vo[0]);
    vd[lane + 32u] = f32_to_f16(vo[1]);
    return;
  }

  hearth_fwht64_simd32_strided(ko, lane, false);
  hearth_fwht64_simd32_strided(vo, lane, false);

  if (a.kv_quant_mode == 1) {
    {
      const float amax = simd_max(max(fabs(ko[0]), fabs(ko[1])));
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      device uchar* dst = a.glob_k_pool + hs * 64ul;
      dst[lane] = as_type<uchar>(char(clamp(int(rint(ko[0] * inv_sc)), -127, 127)));
      dst[lane + 32u] = as_type<uchar>(char(clamp(int(rint(ko[1] * inv_sc)), -127, 127)));
      if (lane == 0u) a.glob_k_scales[hs] = f32_to_f16(sc);
    }
    {
      const float amax = simd_max(max(fabs(vo[0]), fabs(vo[1])));
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      device uchar* dst = a.glob_v_pool + hs * 64ul;
      dst[lane] = as_type<uchar>(char(clamp(int(rint(vo[0] * inv_sc)), -127, 127)));
      dst[lane + 32u] = as_type<uchar>(char(clamp(int(rint(vo[1] * inv_sc)), -127, 127)));
      if (lane == 0u) a.glob_v_scales[hs] = f32_to_f16(sc);
    }
    return;
  }

  // TQ4: 32 bytes/head + FP16 scale
  threadgroup uchar s_q[64];
  for (int kv_pass = 0; kv_pass < 2; ++kv_pass) {
    const bool is_key = (kv_pass == 0);
    const float u0 = is_key ? ko[0] : vo[0];
    const float u1 = is_key ? ko[1] : vo[1];
    device uchar* dst = (is_key ? a.glob_k_pool : a.glob_v_pool) + hs * 32ul;
    device ushort* sc_dst = (is_key ? a.glob_k_scales : a.glob_v_scales) + hs;

    const float uu = simd_sum(fma(u0, u0, u1 * u1));
    const float rms = sqrt(uu * (1.0f / 64.0f));
    if (!(rms > 1e-12f)) {
      dst[lane] = 0u;
      if (lane == 0u) *sc_dst = 0u;
      continue;
    }
    const float inv_rms = 1.0f / rms;
    const uint q0 = tq_tq4_quantize(u0 * inv_rms);
    const uint q1 = tq_tq4_quantize(u1 * inv_rms);
    const float c0 = tq_tq4_centroid(q0);
    const float c1 = tq_tq4_centroid(q1);
    const float uz = simd_sum(fma(u0, c0, u1 * c1));
    const float zz = simd_sum(fma(c0, c0, c1 * c1));
    const float alpha = is_key ? ((uz > 1e-12f) ? (uu / uz) : rms)
                               : ((zz > 1e-12f) ? (uz / zz) : rms);
    s_q[lane] = uchar(q0);
    s_q[lane + 32u] = uchar(q1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dst[lane] = uchar((s_q[2u * lane] & 0x0fu) | ((s_q[2u * lane + 1u] & 0x0fu) << 4u));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) *sc_dst = f32_to_f16(alpha);
  }
}

// ---------------------------------------------------------------------------
// 5A. Decode Split-KV Attention (hd=64, GQA 8:1, FP16/TQ8/TQ4, page-outer Global KV).
// Grid: (n_q_heads, M_decode, n_splits), Block: 32.
// ---------------------------------------------------------------------------

struct HearthAttnDecodeSplitArgs {
  device const float*         Q;
  device const HearthRowMeta* row_meta;
  device const int*           page_table;
  device const ushort*        swa_k_pool;
  device const ushort*        swa_v_pool;
  device const uchar*         glob_k_pool;
  device const uchar*         glob_v_pool;
  device const ushort*        glob_k_scales;
  device const ushort*        glob_v_scales;
  device float*               split_o;
  device float*               split_ml;
  device const float*         attn_sinks;
  device float*               O_out;
  device ushort*              O_bf16;
  int                         M_decode;
  int                         n_q_heads;
  int                         n_kv_heads;
  int                         is_swa;
  int                         layer_pool_idx;
  int                         max_slots;
  int                         sliding_window;
  int                         swa_ring;
  int                         max_pages_per_slot;
  int                         total_pages;
  int                         page_tokens;
  int                         kv_quant_mode;
  int                         n_splits;
  int                         n_glob_layers;
};

kernel void k_hearth_attn_decode_splitkv(
    constant HearthAttnDecodeSplitArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int qh = int(tgid.x);
  const int m = int(tgid.y);
  const int sp = int(tgid.z);
  if (qh >= a.n_q_heads || m >= a.M_decode || sp >= a.n_splits) return;

  const HearthRowMeta rm = a.row_meta[m];
  const int t_end = rm.pos + 1;
  const int t_win_start = (a.is_swa != 0) ? max(0, t_end - a.sliding_window) : 0;
  const int span = t_end - t_win_start;
  const int chunk = (span + a.n_splits - 1) / a.n_splits;
  const int t0 = t_win_start + sp * chunk;
  const int t1 = min(t_end, t0 + chunk);

  const ulong sp_idx =
      (ulong(m) * ulong(a.n_q_heads) + ulong(qh)) * ulong(a.n_splits) + ulong(sp);

  if (t0 >= t1) {
    if (a.n_splits == 1) {
      const ulong out_off = (ulong(m) * ulong(a.n_q_heads) + ulong(qh)) * 64ul + 2ul * lane;
      a.O_out[out_off] = 0.0f;
      a.O_out[out_off + 1ul] = 0.0f;
      if (a.O_bf16 != nullptr) {
        a.O_bf16[out_off] = 0u;
        a.O_bf16[out_off + 1ul] = 0u;
      }
      return;
    }
    a.split_o[sp_idx * 64ul + 2ul * lane] = 0.0f;
    a.split_o[sp_idx * 64ul + 2ul * lane + 1ul] = 0.0f;
    if (lane == 0u) {
      a.split_ml[sp_idx * 2ul] = -1e30f;
      a.split_ml[sp_idx * 2ul + 1ul] = 0.0f;
    }
    return;
  }

  const int kvh = qh / (a.n_q_heads / a.n_kv_heads);
  device const float* q_ptr = a.Q + (ulong(m) * ulong(a.n_q_heads) + ulong(qh)) * 64ul;
  const float q0 = q_ptr[2u * lane] * 0.125f;
  const float q1 = q_ptr[2u * lane + 1u] * 0.125f;

  float mx = (a.n_splits == 1) ? a.attn_sinks[qh] : -1e30f;
  float den = (a.n_splits == 1) ? 1.0f : 0.0f;
  float o0 = 0.0f;
  float o1 = 0.0f;

  if (a.is_swa != 0) {
    const ulong slot_base =
        ((ulong(a.layer_pool_idx) * ulong(a.max_slots) + ulong(rm.slot)) *
             ulong(a.n_kv_heads) +
         ulong(kvh)) *
        ulong(a.swa_ring);
    for (int t = t0; t < t1; ++t) {
      const int rp = t % a.swa_ring;
      const ulong off = (slot_base + ulong(rp)) * 64ul + 2ul * lane;
      const half2 kv = *((device const half2*)(a.swa_k_pool + off));
      const float dot = simd_sum(fma(q0, float(kv.x), q1 * float(kv.y)));
      const float new_mx = max(mx, dot);
      const float alpha = exp(mx - new_mx);
      const float p = exp(dot - new_mx);
      const half2 vv = *((device const half2*)(a.swa_v_pool + off));
      o0 = fma(o0, alpha, p * float(vv.x));
      o1 = fma(o1, alpha, p * float(vv.y));
      den = fma(den, alpha, p);
      mx = new_mx;
    }
  } else {
    device const int* pt = a.page_table + ulong(rm.slot) * ulong(a.max_pages_per_slot);
    int cur_lp = -1;
    ulong cur_page_head_base = 0ul;
    for (int t = t0; t < t1; ++t) {
      const int lp = t / a.page_tokens;
      const int ip = t - lp * a.page_tokens;
      if (lp != cur_lp) {
        cur_lp = lp;
        const int pp = pt[lp];
        cur_page_head_base =
            ((ulong(pp) * ulong(a.n_glob_layers) + ulong(a.layer_pool_idx)) *
                 ulong(a.n_kv_heads) +
             ulong(kvh)) *
            ulong(a.page_tokens);
      }
      const ulong hs = cur_page_head_base + ulong(ip);
      float k0, k1, v0, v1;
      if (a.kv_quant_mode == 0) {
        const half2 kv = *((device const half2*)(a.glob_k_pool + hs * 128ul + 4ul * lane));
        const half2 vv = *((device const half2*)(a.glob_v_pool + hs * 128ul + 4ul * lane));
        k0 = float(kv.x); k1 = float(kv.y);
        v0 = float(vv.x); v1 = float(vv.y);
      } else if (a.kv_quant_mode == 1) {
        const float ksc = f16_to_f32(a.glob_k_scales[hs]);
        const float vsc = f16_to_f32(a.glob_v_scales[hs]);
        const char2 kc = *((device const char2*)(a.glob_k_pool + hs * 64ul + 2ul * lane));
        const char2 vc = *((device const char2*)(a.glob_v_pool + hs * 64ul + 2ul * lane));
        k0 = float(kc.x) * ksc; k1 = float(kc.y) * ksc;
        v0 = float(vc.x) * vsc; v1 = float(vc.y) * vsc;
      } else {
        const float ksc = f16_to_f32(a.glob_k_scales[hs]);
        const float vsc = f16_to_f32(a.glob_v_scales[hs]);
        const uchar kb = a.glob_k_pool[hs * 32ul + lane];
        const uchar vb = a.glob_v_pool[hs * 32ul + lane];
        k0 = kTq4Centroids[kb & 15u] * ksc;
        k1 = kTq4Centroids[(kb >> 4u) & 15u] * ksc;
        v0 = kTq4Centroids[vb & 15u] * vsc;
        v1 = kTq4Centroids[(vb >> 4u) & 15u] * vsc;
      }
      const float dot = simd_sum(fma(q0, k0, q1 * k1));
      const float new_mx = max(mx, dot);
      const float alpha = exp(mx - new_mx);
      const float p = exp(dot - new_mx);
      o0 = fma(o0, alpha, p * v0);
      o1 = fma(o1, alpha, p * v1);
      den = fma(den, alpha, p);
      mx = new_mx;
    }
  }

  if (a.n_splits == 1) {
    const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
    float2 ov = float2(o0 * inv_den, o1 * inv_den);
    if (a.is_swa == 0 && a.kv_quant_mode != 0) {
      tq_fwht64_simd32(ov, lane, true);
    }
    const ulong out_off = (ulong(m) * ulong(a.n_q_heads) + ulong(qh)) * 64ul + 2ul * lane;
    a.O_out[out_off] = ov.x;
    a.O_out[out_off + 1ul] = ov.y;
    if (a.O_bf16 != nullptr) {
      a.O_bf16[out_off] = f32_to_bf16(ov.x);
      a.O_bf16[out_off + 1ul] = f32_to_bf16(ov.y);
    }
    return;
  }

  a.split_o[sp_idx * 64ul + 2ul * lane] = o0;
  a.split_o[sp_idx * 64ul + 2ul * lane + 1ul] = o1;
  if (lane == 0u) {
    a.split_ml[sp_idx * 2ul] = mx;
    a.split_ml[sp_idx * 2ul + 1ul] = den;
  }
}

// ---------------------------------------------------------------------------
// 5B. Decode Split-KV Reduce + Attention Sinks + Fused inv-FWHT64 + Q8_1.
// Grid: (n_q_heads, M_decode, 1), Block: 32.
// ---------------------------------------------------------------------------

struct HearthAttnDecodeReduceArgs {
  device const float* split_o;
  device const float* split_ml;
  device const float* attn_sinks;
  device float*       O_out;
  device ushort*      O_bf16;
  device char*        O_q8_qs;
  device float*       O_q8_d;
  int                 M_decode;
  int                 n_q_heads;
  int                 n_splits;
  int                 apply_inv_fwht;
};

kernel void k_hearth_attn_decode_reduce(
    constant HearthAttnDecodeReduceArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int qh = int(tgid.x);
  const int m = int(tgid.y);
  if (qh >= a.n_q_heads || m >= a.M_decode) return;

  float mx = a.attn_sinks[qh];
  float den = 1.0f;
  float o0 = 0.0f;
  float o1 = 0.0f;

  const ulong base_sp = (ulong(m) * ulong(a.n_q_heads) + ulong(qh)) * ulong(a.n_splits);
  for (int sp = 0; sp < a.n_splits; ++sp) {
    const ulong si = base_sp + ulong(sp);
    const float sm = a.split_ml[si * 2ul];
    const float sl = a.split_ml[si * 2ul + 1ul];
    if (sl <= 0.0f) continue;
    const float new_mx = max(mx, sm);
    const float alpha = exp(mx - new_mx);
    const float beta = exp(sm - new_mx);
    o0 = fma(o0, alpha, beta * a.split_o[si * 64ul + 2ul * lane]);
    o1 = fma(o1, alpha, beta * a.split_o[si * 64ul + 2ul * lane + 1ul]);
    den = fma(den, alpha, beta * sl);
    mx = new_mx;
  }

  const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
  float2 ov = float2(o0 * inv_den, o1 * inv_den);
  if (a.apply_inv_fwht != 0) {
    tq_fwht64_simd32(ov, lane, true);
  }

  const ulong out_off = (ulong(m) * ulong(a.n_q_heads) + ulong(qh)) * 64ul + 2ul * lane;
  a.O_out[out_off] = ov.x;
  a.O_out[out_off + 1ul] = ov.y;
  if (a.O_bf16 != nullptr) {
    a.O_bf16[out_off] = f32_to_bf16(ov.x);
    a.O_bf16[out_off + 1ul] = f32_to_bf16(ov.y);
  }
  if (a.O_q8_qs != nullptr) {
    float amax = max(fabs(ov.x), fabs(ov.y));
    for (ushort off = 8u; off > 0u; off >>= 1u) {
      amax = max(amax, simd_shuffle_xor(amax, off));
    }
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    a.O_q8_qs[out_off] = char(clamp(int(rint(ov.x * inv)), -127, 127));
    a.O_q8_qs[out_off + 1ul] = char(clamp(int(rint(ov.y * inv)), -127, 127));
    if ((lane & 15u) == 0u) {
      a.O_q8_d[(ulong(m) * ulong(a.n_q_heads) + ulong(qh)) * 2ul + ulong(lane >> 4u)] = sc;
    }
  }
}

// ---------------------------------------------------------------------------
// 5C. Cooperative 4-Simdgroup Single-Dispatch Decode Attention (n_splits == 1).
// Grid: (n_q_heads, M_decode, 1), Block: 128.
// ---------------------------------------------------------------------------

struct HearthAttnDecodeSingleArgs {
  device const float*         Q;
  device const HearthRowMeta* row_meta;
  device const int*           page_table;
  device const ushort*        swa_k_pool;
  device const ushort*        swa_v_pool;
  device const uchar*         glob_k_pool;
  device const uchar*         glob_v_pool;
  device const ushort*        glob_k_scales;
  device const ushort*        glob_v_scales;
  device const float*         attn_sinks;
  device float*               O_out;
  device ushort*              O_bf16;
  device char*                O_q8_qs;
  device float*               O_q8_d;
  int                         M_decode;
  int                         n_q_heads;
  int                         n_kv_heads;
  int                         is_swa;
  int                         layer_pool_idx;
  int                         max_slots;
  int                         sliding_window;
  int                         swa_ring;
  int                         max_pages_per_slot;
  int                         total_pages;
  int                         page_tokens;
  int                         kv_quant_mode;
  int                         n_glob_layers;
};

kernel void k_hearth_attn_decode_single(
    constant HearthAttnDecodeSingleArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int qh = int(tgid.x);
  const int m = int(tgid.y);
  if (qh >= a.n_q_heads || m >= a.M_decode) return;

  const HearthRowMeta rm = a.row_meta[m];
  const int t_end = rm.pos + 1;
  const int t_win_start = (a.is_swa != 0) ? max(0, t_end - a.sliding_window) : 0;
  const int span = t_end - t_win_start;
  const int chunk = (span + 3) >> 2;
  const int t0 = t_win_start + int(sg) * chunk;
  const int t1 = min(t_end, t0 + chunk);

  threadgroup float sO[4][64];
  threadgroup float sM[4];
  threadgroup float sL[4];

  float mx = -1e30f;
  float den = 0.0f;
  float o0 = 0.0f;
  float o1 = 0.0f;

  if (t0 < t1) {
    const int kvh = qh / (a.n_q_heads / a.n_kv_heads);
    device const float* q_ptr = a.Q + (ulong(m) * ulong(a.n_q_heads) + ulong(qh)) * 64ul;
    constexpr float kLog2E = 1.4426950408889634f;
    const float q0 = q_ptr[2u * lane] * (0.125f * kLog2E);
    const float q1 = q_ptr[2u * lane + 1u] * (0.125f * kLog2E);

    if (a.is_swa != 0) {
      const ulong slot_base =
          ((ulong(a.layer_pool_idx) * ulong(a.max_slots) + ulong(rm.slot)) *
               ulong(a.n_kv_heads) +
           ulong(kvh)) *
          ulong(a.swa_ring);
      int t = t0;
      for (; t + 3 < t1; t += 4) {
        const ulong off0 = (slot_base + ulong((t + 0) % a.swa_ring)) * 64ul + 2ul * lane;
        const ulong off1 = (slot_base + ulong((t + 1) % a.swa_ring)) * 64ul + 2ul * lane;
        const ulong off2 = (slot_base + ulong((t + 2) % a.swa_ring)) * 64ul + 2ul * lane;
        const ulong off3 = (slot_base + ulong((t + 3) % a.swa_ring)) * 64ul + 2ul * lane;
        const half2 k0 = *((device const half2*)(a.swa_k_pool + off0));
        const half2 k1 = *((device const half2*)(a.swa_k_pool + off1));
        const half2 k2 = *((device const half2*)(a.swa_k_pool + off2));
        const half2 k3 = *((device const half2*)(a.swa_k_pool + off3));
        const float s0 = simd_sum(fma(q0, float(k0.x), q1 * float(k0.y)));
        const float s1 = simd_sum(fma(q0, float(k1.x), q1 * float(k1.y)));
        const float s2 = simd_sum(fma(q0, float(k2.x), q1 * float(k2.y)));
        const float s3 = simd_sum(fma(q0, float(k3.x), q1 * float(k3.y)));
        const float bmax = max(max(s0, s1), max(s2, s3));
        const float new_mx = max(mx, bmax);
        const float alpha = (den > 0.0f) ? exp2(mx - new_mx) : 0.0f;
        const float p0 = exp2(s0 - new_mx);
        const float p1 = exp2(s1 - new_mx);
        const float p2 = exp2(s2 - new_mx);
        const float p3 = exp2(s3 - new_mx);
        const half2 v0 = *((device const half2*)(a.swa_v_pool + off0));
        const half2 v1 = *((device const half2*)(a.swa_v_pool + off1));
        const half2 v2 = *((device const half2*)(a.swa_v_pool + off2));
        const half2 v3 = *((device const half2*)(a.swa_v_pool + off3));
        o0 = fma(o0, alpha, fma(p0, float(v0.x), fma(p1, float(v1.x), fma(p2, float(v2.x), p3 * float(v3.x)))));
        o1 = fma(o1, alpha, fma(p0, float(v0.y), fma(p1, float(v1.y), fma(p2, float(v2.y), p3 * float(v3.y)))));
        den = fma(den, alpha, (p0 + p1) + (p2 + p3));
        mx = new_mx;
      }
      for (; t < t1; ++t) {
        const ulong off = (slot_base + ulong(t % a.swa_ring)) * 64ul + 2ul * lane;
        const half2 kv = *((device const half2*)(a.swa_k_pool + off));
        const float dot = simd_sum(fma(q0, float(kv.x), q1 * float(kv.y)));
        const float new_mx = max(mx, dot);
        const float alpha = (den > 0.0f) ? exp2(mx - new_mx) : 0.0f;
        const float p = exp2(dot - new_mx);
        const half2 vv = *((device const half2*)(a.swa_v_pool + off));
        o0 = fma(o0, alpha, p * float(vv.x));
        o1 = fma(o1, alpha, p * float(vv.y));
        den = fma(den, alpha, p);
        mx = new_mx;
      }
    } else {
      device const int* pt = a.page_table + ulong(rm.slot) * ulong(a.max_pages_per_slot);
      int t = t0;
      while (t < t1) {
        const int lp = t / a.page_tokens;
        const int ip0 = t - lp * a.page_tokens;
        const int pp = pt[lp];
        const ulong page_head_base =
            ((ulong(pp) * ulong(a.n_glob_layers) + ulong(a.layer_pool_idx)) *
                 ulong(a.n_kv_heads) +
             ulong(kvh)) *
            ulong(a.page_tokens);
        const int page_end = min(t1, (lp + 1) * a.page_tokens);
        int cur = t;
        if (a.kv_quant_mode == 1) {
          for (; cur + 3 < page_end; cur += 4) {
            const ulong hs0 = page_head_base + ulong(cur - lp * a.page_tokens);
            const char2 kc0 = *((device const char2*)(a.glob_k_pool + (hs0 + 0ul) * 64ul + 2ul * lane));
            const char2 kc1 = *((device const char2*)(a.glob_k_pool + (hs0 + 1ul) * 64ul + 2ul * lane));
            const char2 kc2 = *((device const char2*)(a.glob_k_pool + (hs0 + 2ul) * 64ul + 2ul * lane));
            const char2 kc3 = *((device const char2*)(a.glob_k_pool + (hs0 + 3ul) * 64ul + 2ul * lane));
            const float s0 = simd_sum(fma(q0, float(kc0.x), q1 * float(kc0.y))) * f16_to_f32(a.glob_k_scales[hs0 + 0ul]);
            const float s1 = simd_sum(fma(q0, float(kc1.x), q1 * float(kc1.y))) * f16_to_f32(a.glob_k_scales[hs0 + 1ul]);
            const float s2 = simd_sum(fma(q0, float(kc2.x), q1 * float(kc2.y))) * f16_to_f32(a.glob_k_scales[hs0 + 2ul]);
            const float s3 = simd_sum(fma(q0, float(kc3.x), q1 * float(kc3.y))) * f16_to_f32(a.glob_k_scales[hs0 + 3ul]);
            const float bmax = max(max(s0, s1), max(s2, s3));
            const float new_mx = max(mx, bmax);
            const float alpha = (den > 0.0f) ? exp2(mx - new_mx) : 0.0f;
            const float p0 = exp2(s0 - new_mx);
            const float p1 = exp2(s1 - new_mx);
            const float p2 = exp2(s2 - new_mx);
            const float p3 = exp2(s3 - new_mx);
            const float pv0 = p0 * f16_to_f32(a.glob_v_scales[hs0 + 0ul]);
            const float pv1 = p1 * f16_to_f32(a.glob_v_scales[hs0 + 1ul]);
            const float pv2 = p2 * f16_to_f32(a.glob_v_scales[hs0 + 2ul]);
            const float pv3 = p3 * f16_to_f32(a.glob_v_scales[hs0 + 3ul]);
            const char2 vc0 = *((device const char2*)(a.glob_v_pool + (hs0 + 0ul) * 64ul + 2ul * lane));
            const char2 vc1 = *((device const char2*)(a.glob_v_pool + (hs0 + 1ul) * 64ul + 2ul * lane));
            const char2 vc2 = *((device const char2*)(a.glob_v_pool + (hs0 + 2ul) * 64ul + 2ul * lane));
            const char2 vc3 = *((device const char2*)(a.glob_v_pool + (hs0 + 3ul) * 64ul + 2ul * lane));
            o0 = fma(o0, alpha, fma(pv0, float(vc0.x), fma(pv1, float(vc1.x), fma(pv2, float(vc2.x), pv3 * float(vc3.x)))));
            o1 = fma(o1, alpha, fma(pv0, float(vc0.y), fma(pv1, float(vc1.y), fma(pv2, float(vc2.y), pv3 * float(vc3.y)))));
            den = fma(den, alpha, (p0 + p1) + (p2 + p3));
            mx = new_mx;
          }
        }
        for (; cur < page_end; ++cur) {
          const ulong hs = page_head_base + ulong(cur - lp * a.page_tokens);
          float k0, k1, v0, v1;
          if (a.kv_quant_mode == 0) {
            const half2 kv = *((device const half2*)(a.glob_k_pool + hs * 128ul + 4ul * lane));
            const half2 vv = *((device const half2*)(a.glob_v_pool + hs * 128ul + 4ul * lane));
            k0 = float(kv.x); k1 = float(kv.y);
            v0 = float(vv.x); v1 = float(vv.y);
          } else if (a.kv_quant_mode == 1) {
            const float ksc = f16_to_f32(a.glob_k_scales[hs]);
            const float vsc = f16_to_f32(a.glob_v_scales[hs]);
            const char2 kc = *((device const char2*)(a.glob_k_pool + hs * 64ul + 2ul * lane));
            const char2 vc = *((device const char2*)(a.glob_v_pool + hs * 64ul + 2ul * lane));
            k0 = float(kc.x) * ksc; k1 = float(kc.y) * ksc;
            v0 = float(vc.x) * vsc; v1 = float(vc.y) * vsc;
          } else {
            const float ksc = f16_to_f32(a.glob_k_scales[hs]);
            const float vsc = f16_to_f32(a.glob_v_scales[hs]);
            const uchar kb = a.glob_k_pool[hs * 32ul + lane];
            const uchar vb = a.glob_v_pool[hs * 32ul + lane];
            k0 = kTq4Centroids[kb & 15u] * ksc;
            k1 = kTq4Centroids[(kb >> 4u) & 15u] * ksc;
            v0 = kTq4Centroids[vb & 15u] * vsc;
            v1 = kTq4Centroids[(vb >> 4u) & 15u] * vsc;
          }
          const float dot = simd_sum(fma(q0, k0, q1 * k1));
          const float new_mx = max(mx, dot);
          const float alpha = (den > 0.0f) ? exp2(mx - new_mx) : 0.0f;
          const float p = exp2(dot - new_mx);
          o0 = fma(o0, alpha, p * v0);
          o1 = fma(o1, alpha, p * v1);
          den = fma(den, alpha, p);
          mx = new_mx;
        }
        t = page_end;
      }
    }
    if (den > 0.0f) mx *= 0.6931471805599453f;  // convert log2 max back to natural log for cross-sg reduce!
  }

  sO[sg][2u * lane] = o0;
  sO[sg][2u * lane + 1u] = o1;
  if (lane == 0u) {
    sM[sg] = mx;
    sL[sg] = den;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float gmx = a.attn_sinks[qh];
    float gden = 1.0f;
    float go0 = 0.0f;
    float go1 = 0.0f;
    for (int w = 0; w < 4; ++w) {
      const float sm = sM[w];
      const float sl = sL[w];
      if (sl <= 0.0f) continue;
      const float new_mx = max(gmx, sm);
      const float alpha = exp(gmx - new_mx);
      const float beta = exp(sm - new_mx);
      go0 = fma(go0, alpha, beta * sO[w][2u * lane]);
      go1 = fma(go1, alpha, beta * sO[w][2u * lane + 1u]);
      gden = fma(gden, alpha, beta * sl);
      gmx = new_mx;
    }
    const float inv_den = (gden > 0.0f) ? (1.0f / gden) : 0.0f;
    float2 ov = float2(go0 * inv_den, go1 * inv_den);
    if (a.is_swa == 0 && a.kv_quant_mode != 0) {
      tq_fwht64_simd32(ov, lane, true);
    }
    const ulong out_off = (ulong(m) * ulong(a.n_q_heads) + ulong(qh)) * 64ul + 2ul * lane;
    a.O_out[out_off] = ov.x;
    a.O_out[out_off + 1ul] = ov.y;
    if (a.O_bf16 != nullptr) {
      a.O_bf16[out_off] = f32_to_bf16(ov.x);
      a.O_bf16[out_off + 1ul] = f32_to_bf16(ov.y);
    }
    if (a.O_q8_qs != nullptr) {
      float amax = max(fabs(ov.x), fabs(ov.y));
      for (ushort off = 8u; off > 0u; off >>= 1u) {
        amax = max(amax, simd_shuffle_xor(amax, off));
      }
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      a.O_q8_qs[out_off] = char(clamp(int(rint(ov.x * inv)), -127, 127));
      a.O_q8_qs[out_off + 1ul] = char(clamp(int(rint(ov.y * inv)), -127, 127));
      if ((lane & 15u) == 0u) {
        a.O_q8_d[(ulong(m) * ulong(a.n_q_heads) + ulong(qh)) * 2ul + ulong(lane >> 4u)] = sc;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 6. Prefill FlashAttn-2 (simdgroup_float8x8, 64 Q rows/tg, 32 KV tok/tile,
//    per-head attention sinks, SWA-128 + causal mask, fused inv-FWHT64).
// Grid: (num_prefill_tiles, n_q_heads, 1), Block: 128.
// ---------------------------------------------------------------------------

struct HearthAttnPrefillArgs {
  device const float*             Q;
  device const HearthPrefillTile* tiles;
  device const int*               page_table;
  device const ushort*            swa_k_pool;
  device const ushort*            swa_v_pool;
  device const uchar*             glob_k_pool;
  device const uchar*             glob_v_pool;
  device const ushort*            glob_k_scales;
  device const ushort*            glob_v_scales;
  device const float*             attn_sinks;
  device float*                   O_out;
  device ushort*                  O_bf16;
  int                             num_tiles;
  int                             n_q_heads;
  int                             n_kv_heads;
  int                             is_swa;
  int                             layer_pool_idx;
  int                             max_slots;
  int                             sliding_window;
  int                             swa_ring;
  int                             max_pages_per_slot;
  int                             total_pages;
  int                             page_tokens;
  int                             kv_quant_mode;
  int                             n_glob_layers;
};

kernel void k_hearth_attn_prefill_flash(
    constant HearthAttnPrefillArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int tile_idx = int(tgid.x);
  const int qh = int(tgid.y);
  if (tile_idx >= a.num_tiles || qh >= a.n_q_heads) return;

  const int gqa = a.n_q_heads / a.n_kv_heads;
  const int kvh = qh / gqa;
  const HearthPrefillTile tile = a.tiles[tile_idx];
  const int rcnt = tile.row_count;  // 1..64
  const int sg_r0 = int(sg) * 16;
  const int max_pos = tile.first_pos + rcnt - 1;
  const int t_start = (a.is_swa != 0) ? max(0, tile.first_pos - a.sliding_window + 1) : 0;
  const int t_end = max_pos + 1;

  // 16,384 B threadgroup memory (<= 16 KiB -> 2+ WGs/core on M3 Ultra):
  //   sK[32][64]   (4,096 B half)  + sV[32][64]   (4,096 B half)
  //   sP[4][16][32](4,096 B half)  + sTmp[4][8][32](4,096 B float, reused for S and dO!)
  //   Init reuses sK+sV (8,192 B) to stage Q[64][64] (8,192 B half) for simdgroup_half8x8 load.
  threadgroup half  sK[32 * 64];
  threadgroup half  sV[32 * 64];
  threadgroup half  sP[4 * 16 * 32];
  threadgroup float sTmp[4 * 8 * 32];

  // Stage scaled Q[64][64] into sK+sV (contiguous 4096 halfs), load into simdgroup_half8x8 q_frag[2][8].
  for (int r = int(sg); r < 64; r += 4) {
    half q0 = 0.0h, q1 = 0.0h;
    if (r < rcnt) {
      device const float* qp =
          a.Q + (ulong(tile.row_start + r) * ulong(a.n_q_heads) + ulong(qh)) * 64ul;
      q0 = half(qp[2u * lane] * 0.125f);
      q1 = half(qp[2u * lane + 1u] * 0.125f);
    }
    if (r < 32) {
      sK[r * 64 + int(2u * lane)] = q0;
      sK[r * 64 + int(2u * lane + 1u)] = q1;
    } else {
      sV[(r - 32) * 64 + int(2u * lane)] = q0;
      sV[(r - 32) * 64 + int(2u * lane + 1u)] = q1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_half8x8 q_frag[2][8];
  threadgroup const half* q_sg_base = (sg < 2u) ? (sK + int(sg) * 16 * 64)
                                                : (sV + int(sg - 2u) * 16 * 64);
  for (int ri = 0; ri < 2; ++ri) {
    for (int d = 0; d < 8; ++d) {
      simdgroup_load(q_frag[ri][d], q_sg_base + (ri * 8) * 64 + d * 8, 64, ulong2(0, 0), false);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float sink_val = a.attn_sinks[qh];
  float mx[16];
  float den[16];
  float2 o_reg[16];
  for (int r = 0; r < 16; ++r) {
    mx[r] = sink_val;
    den[r] = 1.0f;
    o_reg[r] = float2(0.0f, 0.0f);
  }

  device const int* pt = a.page_table + ulong(tile.slot) * ulong(a.max_pages_per_slot);
  const ulong swa_slot_base =
      ((ulong(a.layer_pool_idx) * ulong(a.max_slots) + ulong(tile.slot)) *
           ulong(a.n_kv_heads) +
       ulong(kvh)) *
      ulong(a.swa_ring);

  threadgroup half*  sP_sg = sP + int(sg) * (16 * 32);
  threadgroup float* sT_sg = sTmp + int(sg) * (8 * 32);

  for (int kb = t_start; kb < t_end; kb += 32) {
    const int klen = min(32, t_end - kb);

    // 1. Load 32 KV tokens x 64 dims into sK[32][64] and sV[32][64] (half).
    for (int kt = int(sg); kt < 32; kt += 4) {
      half2 kv(0.0h), vv(0.0h);
      if (kt < klen) {
        const int t = kb + kt;
        if (a.is_swa != 0) {
          const int rp = t % a.swa_ring;
          const ulong off = (swa_slot_base + ulong(rp)) * 64ul + 2ul * lane;
          kv = *((device const half2*)(a.swa_k_pool + off));
          vv = *((device const half2*)(a.swa_v_pool + off));
        } else {
          const int lp = t / a.page_tokens;
          const int ip = t - lp * a.page_tokens;
          const int pp = pt[lp];
          const ulong hs = hearth_glob_kv_slot(
              pp, a.n_glob_layers, a.layer_pool_idx, a.n_kv_heads, kvh, a.page_tokens, ip);
          if (a.kv_quant_mode == 0) {
            kv = *((device const half2*)(a.glob_k_pool + hs * 128ul + 4ul * lane));
            vv = *((device const half2*)(a.glob_v_pool + hs * 128ul + 4ul * lane));
          } else if (a.kv_quant_mode == 1) {
            const float ksc = f16_to_f32(a.glob_k_scales[hs]);
            const float vsc = f16_to_f32(a.glob_v_scales[hs]);
            const char2 kc = *((device const char2*)(a.glob_k_pool + hs * 64ul + 2ul * lane));
            const char2 vc = *((device const char2*)(a.glob_v_pool + hs * 64ul + 2ul * lane));
            kv = half2(half(float(kc.x) * ksc), half(float(kc.y) * ksc));
            vv = half2(half(float(vc.x) * vsc), half(float(vc.y) * vsc));
          } else {
            const float ksc = f16_to_f32(a.glob_k_scales[hs]);
            const float vsc = f16_to_f32(a.glob_v_scales[hs]);
            const uchar kb_u = a.glob_k_pool[hs * 32ul + lane];
            const uchar vb_u = a.glob_v_pool[hs * 32ul + lane];
            kv = half2(half(kTq4Centroids[kb_u & 15u] * ksc), half(kTq4Centroids[(kb_u >> 4u) & 15u] * ksc));
            vv = half2(half(kTq4Centroids[vb_u & 15u] * vsc), half(kTq4Centroids[(vb_u >> 4u) & 15u] * vsc));
          }
        }
      }
      *((threadgroup half2*)(sK + kt * 64 + int(2u * lane))) = kv;
      *((threadgroup half2*)(sV + kt * 64 + int(2u * lane))) = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2+3. S[16, 32] = Q[16, 64] @ K[32, 64]^T (simdgroup_half8x8 -> float8x8) + FP32 online softmax -> sP_sg (half).
    float alpha_row[16];
    for (int ri = 0; ri < 2; ++ri) {
      simdgroup_float8x8 s_tile[4];
      for (int c = 0; c < 4; ++c) s_tile[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (int d = 0; d < 8; ++d) {
        for (int c = 0; c < 4; ++c) {
          simdgroup_half8x8 kf;
          simdgroup_load(kf, sK + (c * 8) * 64 + d * 8, 64, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(s_tile[c], q_frag[ri][d], kf, s_tile[c]);
        }
      }
      for (int c = 0; c < 4; ++c) {
        simdgroup_store(s_tile[c], sT_sg + c * 8, 32, ulong2(0, 0), false);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      for (int rr = 0; rr < 8; ++rr) {
        const int r = ri * 8 + rr;
        const int qr = sg_r0 + r;
        const int qpos = tile.first_pos + qr;
        const int t = kb + int(lane);
        const bool valid = (qr < rcnt) && (int(lane) < klen) && (t <= qpos) &&
                           (a.is_swa == 0 || t >= qpos - a.sliding_window + 1);
        const float sv = valid ? sT_sg[rr * 32 + int(lane)] : -1e30f;
        const float rmax = simd_max(sv);
        const float new_mx = max(mx[r], rmax);
        const float alpha = exp(mx[r] - new_mx);
        const float p = valid ? exp(sv - new_mx) : 0.0f;
        const float rsum = simd_sum(p);
        den[r] = fma(den[r], alpha, rsum);
        mx[r] = new_mx;
        alpha_row[r] = alpha;
        sP_sg[r * 32 + int(lane)] = half(p);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. dO[16, 64] = P[16, 32] @ V[32, 64] (simdgroup_half8x8 -> float8x8), updating FP32 o_reg[16].
    for (int ri = 0; ri < 2; ++ri) {
      for (int half_d = 0; half_d < 2; ++half_d) {
        simdgroup_float8x8 do_tile[4];
        for (int c = 0; c < 4; ++c) do_tile[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int ks = 0; ks < 4; ++ks) {
          simdgroup_half8x8 pf;
          simdgroup_load(pf, sP_sg + (ri * 8) * 32 + ks * 8, 32, ulong2(0, 0), false);
          for (int c = 0; c < 4; ++c) {
            simdgroup_half8x8 vf;
            simdgroup_load(vf, sV + (ks * 8) * 64 + (half_d * 32 + c * 8), 64, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(do_tile[c], pf, vf, do_tile[c]);
          }
        }
        for (int c = 0; c < 4; ++c) {
          simdgroup_store(do_tile[c], sT_sg + c * 8, 32, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if ((half_d == 0 && lane < 16u) || (half_d == 1 && lane >= 16u)) {
          const int d_loc = int(2u * (lane & 15u));
          for (int rr = 0; rr < 8; ++rr) {
            const int r = ri * 8 + rr;
            const float al = alpha_row[r];
            o_reg[r].x = fma(o_reg[r].x, al, sT_sg[rr * 32 + d_loc]);
            o_reg[r].y = fma(o_reg[r].y, al, sT_sg[rr * 32 + d_loc + 1]);
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 5. Normalize + optional fused inv-FWHT64 directly on o_reg[r] + write out!
  const bool apply_inv_fwht = (a.is_swa == 0 && a.kv_quant_mode != 0);
  for (int r = 0; r < 16; ++r) {
    const int qr = sg_r0 + r;
    if (qr >= rcnt) break;
    const float inv_d = (den[r] > 0.0f) ? (1.0f / den[r]) : 0.0f;
    float2 ov = o_reg[r] * inv_d;
    if (apply_inv_fwht) {
      tq_fwht64_simd32(ov, lane, true);
    }
    const ulong base =
        (ulong(tile.row_start + qr) * ulong(a.n_q_heads) + ulong(qh)) * 64ul;
    a.O_out[base + 2ul * lane] = ov.x;
    a.O_out[base + 2ul * lane + 1ul] = ov.y;
    if (a.O_bf16 != nullptr) {
      a.O_bf16[base + 2ul * lane] = f32_to_bf16(ov.x);
      a.O_bf16[base + 2ul * lane + 1ul] = f32_to_bf16(ov.y);
    }
  }
}

// ---------------------------------------------------------------------------
// 7. F32 Router GEMV + Top-4 Softmax + Fused Top-4 (M >= 16).
// ---------------------------------------------------------------------------

struct HearthRouterGemvArgs {
  device const float* X;
  device const float* W_router;
  device const float* b_router;
  device float*       router_logits;
  int                 M;
  int                 D;
  int                 E;
};

// Grid: (E, M, 1), Block: 128 (4 simdgroups split D -> 128 TGs saturate all 60 M3 Ultra cores at M=1).
kernel void k_hearth_router_f32_gemv(
    constant HearthRouterGemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int e = int(tgid.x);
  const int m = int(tgid.y);
  if (e >= a.E || m >= a.M) return;

  device const float4* x4 = (device const float4*)(a.X + ulong(m) * ulong(a.D));
  device const float4* w4 = (device const float4*)(a.W_router + ulong(e) * ulong(a.D));
  const int d4 = a.D >> 2;
  float acc = 0.0f;
  for (int c = int(tid); c < d4; c += 128) {
    const float4 xv = x4[c];
    const float4 wv = w4[c];
    acc = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc))));
  }
  acc = simd_sum(acc);
  threadgroup float sRed[4];
  if (lane == 0u) sRed[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float v = (sRed[0] + sRed[1] + sRed[2] + sRed[3]) +
              ((a.b_router != nullptr) ? a.b_router[e] : 0.0f);
    if (isnan(v)) v = -1e29f;
    a.router_logits[ulong(m) * ulong(a.E) + ulong(e)] = v;
  }
}

struct HearthRouterSoftArgs {
  device const float* router_logits;
  device int*         topk_ids;
  device float*       topk_weights;
  int                 M;
  int                 E;
};

kernel void k_hearth_router_top4_softmax(
    constant HearthRouterSoftArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;

  device const float* lg = a.router_logits + ulong(m) * ulong(a.E);
  const int e0 = int(lane) * 4;
  float sc[4] = {
      (e0 + 0 < a.E) ? lg[e0 + 0] : -1e30f,
      (e0 + 1 < a.E) ? lg[e0 + 1] : -1e30f,
      (e0 + 2 < a.E) ? lg[e0 + 2] : -1e30f,
      (e0 + 3 < a.E) ? lg[e0 + 3] : -1e30f};
  int win_ids[4];
  float win_vals[4];
  for (int k = 0; k < 4; ++k) {
    float bv = sc[0];
    int bi = e0;
    if (sc[1] > bv) { bv = sc[1]; bi = e0 + 1; }
    if (sc[2] > bv) { bv = sc[2]; bi = e0 + 2; }
    if (sc[3] > bv) { bv = sc[3]; bi = e0 + 3; }
    for (ushort off = 16u; off > 0u; off >>= 1u) {
      const float ov = simd_shuffle_xor(bv, off);
      const int oi = simd_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    win_ids[k] = bi;
    win_vals[k] = bv;
    if ((bi >> 2) == int(lane)) sc[bi & 3] = -1e30f;
  }
  if (lane == 0u) {
    const float max_v = max(max(win_vals[0], win_vals[1]), max(win_vals[2], win_vals[3]));
    float ex[4];
    float sum = 0.0f;
    for (int k = 0; k < 4; ++k) {
      ex[k] = exp(win_vals[k] - max_v);
      sum += ex[k];
    }
    const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.25f;
    device int* id_out = a.topk_ids + ulong(m) * 4ul;
    device float* w_out = a.topk_weights + ulong(m) * 4ul;
    for (int k = 0; k < 4; ++k) {
      id_out[k] = win_ids[k];
      w_out[k] = ex[k] * inv_s;
    }
  }
}

struct HearthRouterTop4Args {
  device const float* X;
  device const float* W_router;
  device const float* b_router;
  device int*         topk_ids;
  device float*       topk_weights;
  int                 M;
  int                 D;
  int                 E;
};

kernel void k_hearth_router_f32_top4(
    constant HearthRouterTop4Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;

  threadgroup float sX[2880];
  threadgroup float sLogits[128];

  const int d4 = a.D >> 2;
  device const float4* x4 = (device const float4*)(a.X + ulong(m) * ulong(a.D));
  threadgroup float4* sx4 = (threadgroup float4*)sX;
  for (int c = int(tid); c < d4; c += 256) sx4[c] = x4[c];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int e = int(tid >> 1u);
  const int half_i = int(tid & 1u);
  float acc = 0.0f;
  if (e < a.E) {
    device const float4* w4 = (device const float4*)(a.W_router + ulong(e) * ulong(a.D));
    for (int c = half_i; c < d4; c += 2) {
      const float4 wv = w4[c];
      const float4 xv = sx4[c];
      acc = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, acc))));
    }
  }
  acc += simd_shuffle_xor(acc, 1u);
  if (half_i == 0) {
    float lg = -1e30f;
    if (e < a.E) {
      lg = acc + ((a.b_router != nullptr) ? a.b_router[e] : 0.0f);
      if (isnan(lg)) lg = -1e29f;
    }
    sLogits[e] = lg;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 32u) {
    const int e0 = int(lane) * 4;
    float sc[4] = {sLogits[e0 + 0], sLogits[e0 + 1], sLogits[e0 + 2], sLogits[e0 + 3]};
    int win_ids[4];
    float win_vals[4];
    for (int k = 0; k < 4; ++k) {
      float bv = sc[0];
      int bi = e0;
      if (sc[1] > bv) { bv = sc[1]; bi = e0 + 1; }
      if (sc[2] > bv) { bv = sc[2]; bi = e0 + 2; }
      if (sc[3] > bv) { bv = sc[3]; bi = e0 + 3; }
      for (ushort off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_xor(bv, off);
        const int oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      win_ids[k] = bi;
      win_vals[k] = bv;
      if ((bi >> 2) == int(lane)) sc[bi & 3] = -1e30f;
    }
    if (lane == 0u) {
      const float max_v = max(max(win_vals[0], win_vals[1]), max(win_vals[2], win_vals[3]));
      float ex[4];
      float sum = 0.0f;
      for (int k = 0; k < 4; ++k) {
        ex[k] = exp(win_vals[k] - max_v);
        sum += ex[k];
      }
      const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.25f;
      device int* id_out = a.topk_ids + ulong(m) * 4ul;
      device float* w_out = a.topk_weights + ulong(m) * 4ul;
      for (int k = 0; k < 4; ++k) {
        id_out[k] = win_ids[k];
        w_out[k] = ex[k] * inv_s;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 8. GPU MoE Bucket & Tile Ticket Builder (Grid: (1,1,1), Block: 128).
// ---------------------------------------------------------------------------

struct HearthBucketBuildArgs {
  device const int*       topk_ids;
  device HearthMoeTicket* tickets;
  device int*             bucket_token;
  device int*             bucket_slot;
  device int*             d_num_tickets;
  int                     M;
  int                     E;
  int                     tile_max;
};

kernel void k_hearth_moe_bucket_build(
    constant HearthBucketBuildArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_int sCount[128];
  threadgroup int sOff[128];
  threadgroup atomic_int sCursor[128];
  threadgroup int sTileCount[128];
  threadgroup int sTileOff[128];

  atomic_store_explicit(&sCount[tid], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int total = a.M * 4;
  for (int s = int(tid); s < total; s += 128) {
    const int ex = a.topk_ids[s];
    if (ex >= 0 && ex < a.E) {
      atomic_fetch_add_explicit(&sCount[ex], 1, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int c = (int(tid) < a.E) ? atomic_load_explicit(&sCount[tid], memory_order_relaxed) : 0;
  sTileCount[tid] = (c > 0) ? ((c + a.tile_max - 1) / a.tile_max) : 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    int off = 0;
    int toff = 0;
    for (int e = 0; e < 128; ++e) {
      const int cnt = atomic_load_explicit(&sCount[e], memory_order_relaxed);
      sOff[e] = off;
      atomic_store_explicit(&sCursor[e], off, memory_order_relaxed);
      off += cnt;
      sTileOff[e] = toff;
      toff += sTileCount[e];
    }
    *a.d_num_tickets = toff;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int s = int(tid); s < total; s += 128) {
    const int ex = a.topk_ids[s];
    if (ex >= 0 && ex < a.E) {
      const int pos = atomic_fetch_add_explicit(&sCursor[ex], 1, memory_order_relaxed);
      a.bucket_token[pos] = s >> 2;
      a.bucket_slot[pos] = s;
    }
  }

  if (int(tid) < a.E && c > 0) {
    const int nt = sTileCount[tid];
    const int base_t = sTileOff[tid];
    const int base_o = sOff[tid];
    for (int t = 0; t < nt; ++t) {
      const int start = t * a.tile_max;
      const int cnt = min(a.tile_max, c - start);
      a.tickets[base_t + t] = HearthMoeTicket{int(tid), base_o + start, cnt, 0};
    }
  }
}

// ---------------------------------------------------------------------------
// 9A. Lean M==1 SOA MXFP4 MoE W13 & W2.
// ---------------------------------------------------------------------------

struct HearthMoeW13M1Args {
  device const uchar* Wg_qs;
  device const uchar* Wg_sc;
  device const float* b_gate;
  device const uchar* Wu_qs;
  device const uchar* Wu_sc;
  device const float* b_up;
  ulong               qs_expert_stride;
  ulong               sc_expert_stride;
  int                 sc_row_stride;
  device const uint*  X_fp16_paired;
  device const int*   topk_ids;
  device ushort*      mid_fp16;
  int                 D;
  int                 inter;
  float               swiglu_alpha;
  float               swiglu_limit;
};

// 1-row/sg (4 rows/tg) MXFP4 MoE W13 M=1: 0 B TG constant LUT -> zero init/barrier, max occupancy!
// Grid: ((inter + 3) / 4, 4, 1), Block: 128.
kernel void k_hearth_moe_w13_mxfp4_soa_m1(
    constant HearthMoeW13M1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int k_slot = int(tgid.y);
  const int row_i = int(tgid.x) * 4 + int(sg);
  if (row_i >= a.inter) return;

  const int e = a.topk_ids[k_slot];
  const int nblk = a.D >> 5;
  const ulong qs_row_bytes = ulong(nblk) * 16ul;
  device const uint* gq = (device const uint*)(a.Wg_qs + ulong(e) * a.qs_expert_stride + ulong(row_i) * qs_row_bytes);
  device const uint* uq = (device const uint*)(a.Wu_qs + ulong(e) * a.qs_expert_stride + ulong(row_i) * qs_row_bytes);
  device const uchar* gs = a.Wg_sc + ulong(e) * a.sc_expert_stride + ulong(row_i) * ulong(a.sc_row_stride);
  device const uchar* us = a.Wu_sc + ulong(e) * a.sc_expert_stride + ulong(row_i) * ulong(a.sc_row_stride);
  device const uint4* xp4 = (device const uint4*)a.X_fp16_paired;

  const int grp = int(lane >> 2u);
  const int q = int(lane & 3u);
  float ag = 0.0f, au = 0.0f;
  for (int b = grp; b < nblk; b += 8) {
    const int idx = b * 4 + q;
    const uint4 raw = xp4[idx];
    ag = fma(metal_mxfp4_e8m0_half_scale(gs[b]), hearth_dot_mxfp4x8_const(gq[idx], raw), ag);
    au = fma(metal_mxfp4_e8m0_half_scale(us[b]), hearth_dot_mxfp4x8_const(uq[idx], raw), au);
  }
  ag = simd_sum(ag);
  au = simd_sum(au);
  if (lane == 0u) {
    const ulong base_e = ulong(e) * ulong(a.inter) + ulong(row_i);
    const float bg = (a.b_gate != nullptr) ? a.b_gate[base_e] : 0.0f;
    const float bu = (a.b_up != nullptr) ? a.b_up[base_e] : 0.0f;
    a.mid_fp16[ulong(k_slot) * ulong(a.inter) + ulong(row_i)] =
        f32_to_f16(hearth_swiglu(ag + bg, au + bu, a.swiglu_alpha, a.swiglu_limit));
  }
}

struct HearthMoeW2M1Args {
  device const uchar*  Wd_qs;
  device const uchar*  Wd_sc;
  device const float*  b_down;
  ulong                qs_expert_stride;
  ulong                sc_expert_stride;
  int                  sc_row_stride;
  device const ushort* mid_fp16;
  device const int*    topk_ids;
  device float*        down_out;
  int                  inter;
  int                  D;
};

// 1-row/sg (4 rows/tg) MXFP4 MoE W2 M=1: 0 B TG constant LUT -> zero init/barrier, max occupancy!
// Grid: ((D + 3) / 4, 4, 1), Block: 128.
kernel void k_hearth_moe_w2_mxfp4_soa_m1(
    constant HearthMoeW2M1Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int k_slot = int(tgid.y);
  const int row_i = int(tgid.x) * 4 + int(sg);
  if (row_i >= a.D) return;

  const int e = a.topk_ids[k_slot];
  const int nblk = a.inter >> 5;
  const ulong qs_row_bytes = ulong(nblk) * 16ul;
  device const uint* dq = (device const uint*)(a.Wd_qs + ulong(e) * a.qs_expert_stride + ulong(row_i) * qs_row_bytes);
  device const uchar* ds = a.Wd_sc + ulong(e) * a.sc_expert_stride + ulong(row_i) * ulong(a.sc_row_stride);
  device const ushort* m0 = a.mid_fp16 + ulong(k_slot) * ulong(a.inter);

  const int grp = int(lane >> 2u);
  const int q = int(lane & 3u);
  float a0 = 0.0f;
  for (int b = grp; b < nblk; b += 8) {
    const uint v0 = dq[b * 4 + q];
    const float sc0 = metal_mxfp4_e8m0_half_scale(ds[b]);
    const int col = (b << 5) + q * 4;
    const half4 xlo = *((device const half4*)(m0 + col));
    const half4 xhi = *((device const half4*)(m0 + col + 16));
    const half2 xp0 = half2(xlo.x, xhi.x);
    const half2 xp1 = half2(xlo.y, xhi.y);
    const half2 xp2 = half2(xlo.z, xhi.z);
    const half2 xp3 = half2(xlo.w, xhi.w);
    a0 = fma(sc0, hearth_dot_mxfp4x8_h2(
        hearth_mxfp4_pair_const(v0 & 0xffu), hearth_mxfp4_pair_const((v0 >> 8u) & 0xffu),
        hearth_mxfp4_pair_const((v0 >> 16u) & 0xffu), hearth_mxfp4_pair_const((v0 >> 24u) & 0xffu),
        xp0, xp1, xp2, xp3), a0);
  }
  a0 = simd_sum(a0);
  if (lane == 0u) {
    const float bd = (a.b_down != nullptr) ? a.b_down[ulong(e) * ulong(a.D) + ulong(row_i)] : 0.0f;
    a.down_out[ulong(k_slot) * ulong(a.D) + ulong(row_i)] = a0 + bd;
  }
}

// ---------------------------------------------------------------------------
// 9B. Grouped SOA MXFP4 MoE W13 & W2 Weight-Shared GEMV (tile_max = 8).
// ---------------------------------------------------------------------------

struct HearthMoeW13GemvArgs {
  device const uchar*           Wg_qs;
  device const uchar*           Wg_sc;
  device const float*           b_gate;
  device const uchar*           Wu_qs;
  device const uchar*           Wu_sc;
  device const float*           b_up;
  ulong                         qs_expert_stride;
  ulong                         sc_expert_stride;
  int                           sc_row_stride;
  device const uint*            X_fp16_paired;
  device const HearthMoeTicket* tickets;
  device const int*             d_num_tickets;
  device const int*             bucket_token;
  device const int*             bucket_slot;
  device ushort*                mid_fp16;
  int                           D;
  int                           inter;
  float                         swiglu_alpha;
  float                         swiglu_limit;
};

kernel void k_hearth_moe_w13_mxfp4_soa_gemv(
    constant HearthMoeW13GemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int t_idx = int(tgid.y);
  if (t_idx >= *a.d_num_tickets) return;

  threadgroup half2 sPair[256];
  threadgroup int sTok[8];
  threadgroup int sSlot[8];

  const HearthMoeTicket tk = a.tickets[t_idx];
  const int e = tk.expert_id;
  const int cnt = tk.count;

  hearth_init_mxfp4_pair_lut(sPair, tid, 128u);
  if (tid < 8u) {
    sTok[tid] = (int(tid) < cnt) ? a.bucket_token[tk.offset + int(tid)] : 0;
    sSlot[tid] = (int(tid) < cnt) ? a.bucket_slot[tk.offset + int(tid)] : 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int row_i = int(tgid.x) * 4 + int(sg);
  if (row_i >= a.inter) return;

  const int nblk = a.D >> 5;
  const ulong qs_row_bytes = ulong(nblk) * 16ul;
  device const uint* gq = (device const uint*)(a.Wg_qs + ulong(e) * a.qs_expert_stride + ulong(row_i) * qs_row_bytes);
  device const uint* uq = (device const uint*)(a.Wu_qs + ulong(e) * a.qs_expert_stride + ulong(row_i) * qs_row_bytes);
  device const uchar* gs = a.Wg_sc + ulong(e) * a.sc_expert_stride + ulong(row_i) * ulong(a.sc_row_stride);
  device const uchar* us = a.Wu_sc + ulong(e) * a.sc_expert_stride + ulong(row_i) * ulong(a.sc_row_stride);
  const float bg = (a.b_gate != nullptr) ? a.b_gate[ulong(e) * ulong(a.inter) + ulong(row_i)] : 0.0f;
  const float bu = (a.b_up != nullptr) ? a.b_up[ulong(e) * ulong(a.inter) + ulong(row_i)] : 0.0f;
  const ulong x_row_u4 = ulong(nblk) * 4ul;
  const int grp = int(lane >> 2u);
  const int q = int(lane & 3u);

  if (cnt == 1) {
    device const uint4* xp4 = (device const uint4*)a.X_fp16_paired + ulong(sTok[0]) * x_row_u4;
    float ag = 0.0f, au = 0.0f;
    for (int b = grp; b < nblk; b += 8) {
      const int idx = b * 4 + q;
      const uint4 raw = xp4[idx];
      ag = fma(metal_mxfp4_e8m0_half_scale(gs[b]), hearth_dot_mxfp4x8(gq[idx], sPair, raw), ag);
      au = fma(metal_mxfp4_e8m0_half_scale(us[b]), hearth_dot_mxfp4x8(uq[idx], sPair, raw), au);
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0u) {
      a.mid_fp16[ulong(sSlot[0]) * ulong(a.inter) + ulong(row_i)] =
          f32_to_f16(hearth_swiglu(ag + bg, au + bu, a.swiglu_alpha, a.swiglu_limit));
    }
    return;
  }

  float acc_g[8] = {0.f};
  float acc_u[8] = {0.f};
  device const uint4* xp_base = (device const uint4*)a.X_fp16_paired;
  for (int b = grp; b < nblk; b += 8) {
    const int idx = b * 4 + q;
    const uint g4 = gq[idx];
    const uint u4 = uq[idx];
    const float scg = metal_mxfp4_e8m0_half_scale(gs[b]);
    const float scu = metal_mxfp4_e8m0_half_scale(us[b]);
    const half2 gp0 = sPair[g4 & 0xffu], gp1 = sPair[(g4 >> 8u) & 0xffu];
    const half2 gp2 = sPair[(g4 >> 16u) & 0xffu], gp3 = sPair[(g4 >> 24u) & 0xffu];
    const half2 up0 = sPair[u4 & 0xffu], up1 = sPair[(u4 >> 8u) & 0xffu];
    const half2 up2 = sPair[(u4 >> 16u) & 0xffu], up3 = sPair[(u4 >> 24u) & 0xffu];
    for (int k = 0; k < cnt && k < 8; ++k) {
      const uint4 raw = xp_base[ulong(sTok[k]) * x_row_u4 + ulong(idx)];
      const half2 x0 = as_type<half2>(raw.x), x1 = as_type<half2>(raw.y);
      const half2 x2 = as_type<half2>(raw.z), x3 = as_type<half2>(raw.w);
      acc_g[k] = fma(scg, hearth_dot_mxfp4x8_h2(gp0, gp1, gp2, gp3, x0, x1, x2, x3), acc_g[k]);
      acc_u[k] = fma(scu, hearth_dot_mxfp4x8_h2(up0, up1, up2, up3, x0, x1, x2, x3), acc_u[k]);
    }
  }
  for (int k = 0; k < cnt && k < 8; ++k) {
    const float sg_v = simd_sum(acc_g[k]);
    const float su_v = simd_sum(acc_u[k]);
    if (lane == 0u) {
      a.mid_fp16[ulong(sSlot[k]) * ulong(a.inter) + ulong(row_i)] =
          f32_to_f16(hearth_swiglu(sg_v + bg, su_v + bu, a.swiglu_alpha, a.swiglu_limit));
    }
  }
}

struct HearthMoeW2GemvArgs {
  device const uchar*           Wd_qs;
  device const uchar*           Wd_sc;
  device const float*           b_down;
  ulong                         qs_expert_stride;
  ulong                         sc_expert_stride;
  int                           sc_row_stride;
  device const ushort*          mid_fp16;
  device const HearthMoeTicket* tickets;
  device const int*             d_num_tickets;
  device const int*             bucket_slot;
  device float*                 down_out;
  int                           inter;
  int                           D;
};

kernel void k_hearth_moe_w2_mxfp4_soa_gemv(
    constant HearthMoeW2GemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int t_idx = int(tgid.y);
  if (t_idx >= *a.d_num_tickets) return;

  threadgroup half2 sPair[256];
  threadgroup int sSlot[8];

  const HearthMoeTicket tk = a.tickets[t_idx];
  const int e = tk.expert_id;
  const int cnt = tk.count;

  hearth_init_mxfp4_pair_lut(sPair, tid, 128u);
  if (tid < 8u) sSlot[tid] = (int(tid) < cnt) ? a.bucket_slot[tk.offset + int(tid)] : 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int r0 = (int(tgid.x) * 4 + int(sg)) * 2;
  if (r0 >= a.D) return;
  const bool has1 = (r0 + 1 < a.D);

  const int nblk = a.inter >> 5;
  const ulong qs_row_bytes = ulong(nblk) * 16ul;
  device const uint* dq0 = (device const uint*)(a.Wd_qs + ulong(e) * a.qs_expert_stride + ulong(r0) * qs_row_bytes);
  device const uint* dq1 = has1 ? (dq0 + ulong(nblk) * 4ul) : dq0;
  device const uchar* ds0 = a.Wd_sc + ulong(e) * a.sc_expert_stride + ulong(r0) * ulong(a.sc_row_stride);
  device const uchar* ds1 = has1 ? (ds0 + ulong(a.sc_row_stride)) : ds0;
  const float bd0 = (a.b_down != nullptr) ? a.b_down[ulong(e) * ulong(a.D) + ulong(r0)] : 0.0f;
  const float bd1 = (a.b_down != nullptr && has1) ? a.b_down[ulong(e) * ulong(a.D) + ulong(r0 + 1)] : 0.0f;
  const int grp = int(lane >> 2u);
  const int q = int(lane & 3u);

  if (cnt == 1) {
    device const ushort* m0 = a.mid_fp16 + ulong(sSlot[0]) * ulong(a.inter);
    float s0 = 0.0f, s1 = 0.0f;
    for (int b = grp; b < nblk; b += 8) {
      const uint v0 = dq0[b * 4 + q];
      const uint v1 = dq1[b * 4 + q];
      const float sc0 = metal_mxfp4_e8m0_half_scale(ds0[b]);
      const float sc1 = metal_mxfp4_e8m0_half_scale(ds1[b]);
      const int col = (b << 5) + q * 4;
      const half4 xlo = *((device const half4*)(m0 + col));
      const half4 xhi = *((device const half4*)(m0 + col + 16));
      const half2 xp0 = half2(xlo.x, xhi.x), xp1 = half2(xlo.y, xhi.y);
      const half2 xp2 = half2(xlo.z, xhi.z), xp3 = half2(xlo.w, xhi.w);
      s0 = fma(sc0, hearth_dot_mxfp4x8_h2(sPair[v0 & 0xffu], sPair[(v0 >> 8u) & 0xffu],
                                          sPair[(v0 >> 16u) & 0xffu], sPair[(v0 >> 24u) & 0xffu],
                                          xp0, xp1, xp2, xp3), s0);
      s1 = fma(sc1, hearth_dot_mxfp4x8_h2(sPair[v1 & 0xffu], sPair[(v1 >> 8u) & 0xffu],
                                          sPair[(v1 >> 16u) & 0xffu], sPair[(v1 >> 24u) & 0xffu],
                                          xp0, xp1, xp2, xp3), s1);
    }
    s0 = simd_sum(s0);
    s1 = simd_sum(s1);
    if (lane == 0u) {
      const ulong base = ulong(sSlot[0]) * ulong(a.D) + ulong(r0);
      a.down_out[base] = s0 + bd0;
      if (has1) a.down_out[base + 1ul] = s1 + bd1;
    }
    return;
  }

  float a0[8] = {0.f};
  float a1[8] = {0.f};
  for (int b = grp; b < nblk; b += 8) {
    const uint v0 = dq0[b * 4 + q];
    const uint v1 = dq1[b * 4 + q];
    const float sc0 = metal_mxfp4_e8m0_half_scale(ds0[b]);
    const float sc1 = metal_mxfp4_e8m0_half_scale(ds1[b]);
    const half2 p00 = sPair[v0 & 0xffu], p01 = sPair[(v0 >> 8u) & 0xffu];
    const half2 p02 = sPair[(v0 >> 16u) & 0xffu], p03 = sPair[(v0 >> 24u) & 0xffu];
    const half2 p10 = sPair[v1 & 0xffu], p11 = sPair[(v1 >> 8u) & 0xffu];
    const half2 p12 = sPair[(v1 >> 16u) & 0xffu], p13 = sPair[(v1 >> 24u) & 0xffu];
    const int col = (b << 5) + q * 4;
    for (int k = 0; k < cnt && k < 8; ++k) {
      device const ushort* mk = a.mid_fp16 + ulong(sSlot[k]) * ulong(a.inter);
      const half4 xlo = *((device const half4*)(mk + col));
      const half4 xhi = *((device const half4*)(mk + col + 16));
      const half2 xp0 = half2(xlo.x, xhi.x), xp1 = half2(xlo.y, xhi.y);
      const half2 xp2 = half2(xlo.z, xhi.z), xp3 = half2(xlo.w, xhi.w);
      a0[k] = fma(sc0, hearth_dot_mxfp4x8_h2(p00, p01, p02, p03, xp0, xp1, xp2, xp3), a0[k]);
      a1[k] = fma(sc1, hearth_dot_mxfp4x8_h2(p10, p11, p12, p13, xp0, xp1, xp2, xp3), a1[k]);
    }
  }
  for (int k = 0; k < cnt && k < 8; ++k) {
    const float s0 = simd_sum(a0[k]);
    const float s1 = simd_sum(a1[k]);
    if (lane == 0u) {
      const ulong base = ulong(sSlot[k]) * ulong(a.D) + ulong(r0);
      a.down_out[base] = s0 + bd0;
      if (has1) a.down_out[base + 1ul] = s1 + bd1;
    }
  }
}

// ---------------------------------------------------------------------------
// 9C. Grouped SOA MXFP4 MoE W13 & W2 Hardware simdgroup_half8x8 -> float8x8 GEMM
//     (WMMA32 for M >= 96 and WMMA64 for M >= 1024; 256.0f E8M0 prescale).
// ---------------------------------------------------------------------------

struct HearthMoeW13WmmaArgs {
  device const uchar*           Wg_qs;
  device const uchar*           Wg_sc;
  device const float*           b_gate;
  device const uchar*           Wu_qs;
  device const uchar*           Wu_sc;
  device const float*           b_up;
  ulong                         qs_expert_stride;
  ulong                         sc_expert_stride;
  int                           sc_row_stride;
  device const ushort*          X_fp16;
  device const HearthMoeTicket* tickets;
  device const int*             d_num_tickets;
  device const int*             bucket_token;
  device const int*             bucket_slot;
  device ushort*                mid_fp16;
  int                           D;
  int                           inter;
  float                         swiglu_alpha;
  float                         swiglu_limit;
};

struct HearthMoeW2WmmaArgs {
  device const uchar*           Wd_qs;
  device const uchar*           Wd_sc;
  device const float*           b_down;
  ulong                         qs_expert_stride;
  ulong                         sc_expert_stride;
  int                           sc_row_stride;
  device const ushort*          mid_fp16;
  device const HearthMoeTicket* tickets;
  device const int*             d_num_tickets;
  device const int*             bucket_slot;
  device float*                 down_out;
  int                           inter;
  int                           D;
};

inline void hearth_unpack_mxfp4_blk32_scaled(
    uint4 wq, half hs, threadgroup half* dst32) {
  // Low nibbles of bytes 0..15 -> cols 0..15; high nibbles -> cols 16..31.
  const uint words[4] = {wq.x, wq.y, wq.z, wq.w};
  for (int i = 0; i < 4; ++i) {
    const uint u = words[i];
    const half4 lo = half4(
        half(kMetalMxfp4E2M1Doubled[(u >> 0u) & 15u]),
        half(kMetalMxfp4E2M1Doubled[(u >> 8u) & 15u]),
        half(kMetalMxfp4E2M1Doubled[(u >> 16u) & 15u]),
        half(kMetalMxfp4E2M1Doubled[(u >> 24u) & 15u]));
    const half4 hi = half4(
        half(kMetalMxfp4E2M1Doubled[(u >> 4u) & 15u]),
        half(kMetalMxfp4E2M1Doubled[(u >> 12u) & 15u]),
        half(kMetalMxfp4E2M1Doubled[(u >> 20u) & 15u]),
        half(kMetalMxfp4E2M1Doubled[(u >> 28u) & 15u]));
    *((threadgroup half4*)(dst32 + i * 4)) = lo * hs;
    *((threadgroup half4*)(dst32 + 16 + i * 4)) = hi * hs;
  }
}

// Zero-spill N_TILE = 32, M_TILE = 32, K_TILE = 64 pipelined MXFP4 MoE W13:
//   - Only 8 simdgroup_float8x8 accumulators/sg (acc_g[2][2] + acc_u[2][2]) -> ZERO REGISTER SPILL!
//   - All 128 threads unpack Gate (tid 0..63) AND Up (tid 64..127) in ONE barrier (2x fewer barriers)!
//   - 13,056 B TG memory (<= 16 KiB -> 2+ WGs/core on M3 Ultra)!
//   - Global prefetch overlaps AMX compute!
// Grid: ((inter + 31) / 32, max_tickets, 1), Block: 128.
kernel void k_hearth_moe_w13_mxfp4_soa_wmma32(
    constant HearthMoeW13WmmaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int t_idx = int(tgid.y);
  if (t_idx >= *a.d_num_tickets) return;

  const HearthMoeTicket tk = a.tickets[t_idx];
  const int e = tk.expert_id;
  const int cnt = tk.count;  // 1..32
  const int tile_n = int(tgid.x) * 32;
  if (tile_n >= a.inter) return;

  // sA[32][68] (4352B) + sBg[32][68] (4352B) + sBu[32][68] (4352B) = 13,056 B (<= 16 KiB!),
  // aliased with sCg[16][32] (2048B) + sCu[16][32] (2048B) on epilogue!
  threadgroup uint s_buf[3264];
  threadgroup int  sTok[32];
  threadgroup int  sSlot[32];
  threadgroup half*  sA  = (threadgroup half*)s_buf;
  threadgroup half*  sBg = sA + 32 * 68;
  threadgroup half*  sBu = sBg + 32 * 68;
  threadgroup float* sCg = (threadgroup float*)s_buf;
  threadgroup float* sCu = sCg + 512;

  if (tid < 32u) {
    sTok[tid]  = (int(tid) < cnt) ? a.bucket_token[tk.offset + int(tid)] : 0;
    sSlot[tid] = (int(tid) < cnt) ? a.bucket_slot[tk.offset + int(tid)] : 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr int kStride = 68;
  const int nblk = a.D >> 5;
  const int wm = int(sg >> 1u) * 16;  // 0 or 16
  const int wn = int(sg & 1u) * 16;   // 0 or 16
  const bool sg_has_m = (wm < cnt);
  const bool sg_has_hi = (wm + 8 < cnt);

  simdgroup_float8x8 acc_g[2][2];
  simdgroup_float8x8 acc_u[2][2];
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  device const uint4* wg_q_e = (device const uint4*)(a.Wg_qs + ulong(e) * a.qs_expert_stride);
  device const uchar* wg_s_e = a.Wg_sc + ulong(e) * a.sc_expert_stride;
  device const uint4* wu_q_e = (device const uint4*)(a.Wu_qs + ulong(e) * a.qs_expert_stride);
  device const uchar* wu_s_e = a.Wu_sc + ulong(e) * a.sc_expert_stride;

  // tid 0..63 -> Gate (32 rows x 2 blocks); tid 64..127 -> Up (32 rows x 2 blocks)!
  const bool is_up = (tid >= 64u);
  const int local_tid = int(tid & 63u);
  const int wr = local_tid >> 1;  // 0..31
  const int wb = local_tid & 1;   // 0..1
  const int gn = tile_n + wr;
  const bool w_ok = (gn < a.inter);
  device const uint4* w_q_row = w_ok ? ((is_up ? wu_q_e : wg_q_e) + ulong(gn) * ulong(nblk)) : nullptr;
  device const uchar* w_s_row = w_ok ? ((is_up ? wu_s_e : wg_s_e) + ulong(gn) * ulong(a.sc_row_stride)) : nullptr;
  threadgroup half* sB_dst = (is_up ? sBu : sBg) + wr * kStride + (wb << 5);

  // X loads: 32 rows x 64 halfs = 256 half8 chunks -> 2 chunks/thread (idx0 = tid, idx1 = tid + 128).
  const int xr0 = int(tid) >> 3, xc0 = (int(tid) & 7) << 3;
  const int xr1 = (int(tid) + 128) >> 3, xc1 = ((int(tid) + 128) & 7) << 3;
  device const uint4* xrow0 = (xr0 < cnt) ? (device const uint4*)(a.X_fp16 + ulong(sTok[xr0]) * ulong(a.D)) : nullptr;
  device const uint4* xrow1 = (xr1 < cnt) ? (device const uint4*)(a.X_fp16 + ulong(sTok[xr1]) * ulong(a.D)) : nullptr;

  uint4 pf_x0 = uint4(0u), pf_x1 = uint4(0u), pf_wq = uint4(0u);
  uchar pf_ws = 0u;
  if (nblk > 0) {
    if (xrow0 != nullptr && xc0 < a.D) pf_x0 = xrow0[xc0 >> 3];
    if (xrow1 != nullptr && xc1 < a.D) pf_x1 = xrow1[xc1 >> 3];
    if (w_ok && wb < nblk) { pf_wq = w_q_row[wb]; pf_ws = w_s_row[wb]; }
  }

  for (int blk0 = 0; blk0 < nblk; blk0 += 2) {
    const int k0 = blk0 << 5;
    const int bi = blk0 + wb;
    const int k_lim = min(64, a.D - k0);

    *((threadgroup uint4*)(sA + xr0 * kStride + xc0)) = pf_x0;
    *((threadgroup uint4*)(sA + xr1 * kStride + xc1)) = pf_x1;

    if (w_ok && bi < nblk) {
      const half hs = half(metal_mxfp4_e8m0_half_scale(pf_ws));
      hearth_unpack_mxfp4_blk32_scaled(pf_wq, hs, sB_dst);
    } else {
      for (int j = 0; j < 32; j += 4) *((threadgroup half4*)(sB_dst + j)) = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Issue global prefetch for blk0 + 2 BEFORE AMX loop!
    const int bn = blk0 + 2;
    if (bn < nblk) {
      const int kn = bn << 5;
      const int bin = bn + wb;
      pf_x0 = (xrow0 != nullptr && kn + xc0 < a.D) ? xrow0[(kn + xc0) >> 3] : uint4(0u);
      pf_x1 = (xrow1 != nullptr && kn + xc1 < a.D) ? xrow1[(kn + xc1) >> 3] : uint4(0u);
      if (w_ok && bin < nblk) { pf_wq = w_q_row[bin]; pf_ws = w_s_row[bin]; }
      else { pf_wq = uint4(0u); pf_ws = 0u; }
    }

    if (sg_has_m) {
#pragma unroll
      for (int ks = 0; ks < 64; ks += 8) {
        if (ks >= k_lim) break;
        simdgroup_half8x8 fa0, fg0, fg1, fu0, fu1;
        simdgroup_load(fa0, sA + wm * kStride + ks, kStride, ulong2(0, 0), false);
        simdgroup_load(fg0, sBg + (wn + 0) * kStride + ks, kStride, ulong2(0, 0), true);
        simdgroup_load(fg1, sBg + (wn + 8) * kStride + ks, kStride, ulong2(0, 0), true);
        simdgroup_load(fu0, sBu + (wn + 0) * kStride + ks, kStride, ulong2(0, 0), true);
        simdgroup_load(fu1, sBu + (wn + 8) * kStride + ks, kStride, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc_g[0][0], fa0, fg0, acc_g[0][0]);
        simdgroup_multiply_accumulate(acc_g[0][1], fa0, fg1, acc_g[0][1]);
        simdgroup_multiply_accumulate(acc_u[0][0], fa0, fu0, acc_u[0][0]);
        simdgroup_multiply_accumulate(acc_u[0][1], fa0, fu1, acc_u[0][1]);
        if (sg_has_hi) {
          simdgroup_half8x8 fa1;
          simdgroup_load(fa1, sA + (wm + 8) * kStride + ks, kStride, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(acc_g[1][0], fa1, fg0, acc_g[1][0]);
          simdgroup_multiply_accumulate(acc_g[1][1], fa1, fg1, acc_g[1][1]);
          simdgroup_multiply_accumulate(acc_u[1][0], fa1, fu0, acc_u[1][0]);
          simdgroup_multiply_accumulate(acc_u[1][1], fa1, fu1, acc_u[1][1]);
        }
      }
    }
    if (bn < nblk) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int pass_m = 0; pass_m < 2; ++pass_m) {
    const int m_base = pass_m * 16;
    if (m_base >= cnt) break;
    if (int(sg >> 1u) == pass_m) {
      for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
          simdgroup_store(acc_g[i][j], sCg + (i * 8) * 32 + wn + j * 8, 32, ulong2(0, 0), false);
          simdgroup_store(acc_u[i][j], sCu + (i * 8) * 32 + wn + j * 8, 32, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < 16 * 32; idx += 128) {
      const int out_m = m_base + (idx >> 5);
      const int out_n = tile_n + (idx & 31);
      if (out_m < cnt && out_n < a.inter) {
        const float bg = (a.b_gate != nullptr) ? a.b_gate[ulong(e) * ulong(a.inter) + ulong(out_n)] : 0.0f;
        const float bu = (a.b_up != nullptr) ? a.b_up[ulong(e) * ulong(a.inter) + ulong(out_n)] : 0.0f;
        const float v = hearth_swiglu(sCg[idx] + bg, sCu[idx] + bu, a.swiglu_alpha, a.swiglu_limit);
        a.mid_fp16[ulong(sSlot[out_m]) * ulong(a.inter) + ulong(out_n)] = f32_to_f16(v);
      }
    }
    if (pass_m == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Pipelined M_TILE = 32, N_TILE = 64, K_TILE = 64 MXFP4 MoE W2 (12.75 KiB TG, zero spill, global prefetch).
// Grid: ((D + 63) / 64, max_tickets, 1), Block: 128.
kernel void k_hearth_moe_w2_mxfp4_soa_wmma32(
    constant HearthMoeW2WmmaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int t_idx = int(tgid.y);
  if (t_idx >= *a.d_num_tickets) return;

  const HearthMoeTicket tk = a.tickets[t_idx];
  const int e = tk.expert_id;
  const int cnt = tk.count;
  const int tile_n = int(tgid.x) * 64;
  if (tile_n >= a.D) return;

  threadgroup uint s_buf[3264];
  threadgroup int  sSlot[32];
  threadgroup half*  sA = (threadgroup half*)s_buf;
  threadgroup half*  sB = sA + 32 * 68;
  threadgroup float* sC = (threadgroup float*)s_buf;

  if (tid < 32u) sSlot[tid] = (int(tid) < cnt) ? a.bucket_slot[tk.offset + int(tid)] : 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr int kStride = 68;
  const int nblk = a.inter >> 5;
  const int wm = int(sg >> 1u) * 16;
  const int wn = int(sg & 1u) * 32;
  const bool sg_has_m = (wm < cnt);
  const bool sg_has_hi = (wm + 8 < cnt);

  simdgroup_float8x8 acc[2][4];
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  device const uint4* wd_q_e = (device const uint4*)(a.Wd_qs + ulong(e) * a.qs_expert_stride);
  device const uchar* wd_s_e = a.Wd_sc + ulong(e) * a.sc_expert_stride;

  const int wr = int(tid >> 1u);  // 0..63
  const int wb = int(tid & 1u);   // 0..1
  const int gn = tile_n + wr;
  const bool w_ok = (gn < a.D);
  device const uint4* w_q_row = w_ok ? (wd_q_e + ulong(gn) * ulong(nblk)) : nullptr;
  device const uchar* w_s_row = w_ok ? (wd_s_e + ulong(gn) * ulong(a.sc_row_stride)) : nullptr;
  threadgroup half* sB_dst = sB + wr * kStride + (wb << 5);

  const int xr0 = int(tid) >> 3, xc0 = (int(tid) & 7) << 3;
  const int xr1 = (int(tid) + 128) >> 3, xc1 = ((int(tid) + 128) & 7) << 3;
  device const uint4* mrow0 = (xr0 < cnt) ? (device const uint4*)(a.mid_fp16 + ulong(sSlot[xr0]) * ulong(a.inter)) : nullptr;
  device const uint4* mrow1 = (xr1 < cnt) ? (device const uint4*)(a.mid_fp16 + ulong(sSlot[xr1]) * ulong(a.inter)) : nullptr;

  uint4 pf_x0 = uint4(0u), pf_x1 = uint4(0u), pf_wq = uint4(0u);
  uchar pf_ws = 0u;
  if (nblk > 0) {
    if (mrow0 != nullptr && xc0 < a.inter) pf_x0 = mrow0[xc0 >> 3];
    if (mrow1 != nullptr && xc1 < a.inter) pf_x1 = mrow1[xc1 >> 3];
    if (w_ok && wb < nblk) { pf_wq = w_q_row[wb]; pf_ws = w_s_row[wb]; }
  }

  for (int blk0 = 0; blk0 < nblk; blk0 += 2) {
    const int k0 = blk0 << 5;
    const int bi = blk0 + wb;
    const int k_lim = min(64, a.inter - k0);

    *((threadgroup uint4*)(sA + xr0 * kStride + xc0)) = pf_x0;
    *((threadgroup uint4*)(sA + xr1 * kStride + xc1)) = pf_x1;

    if (w_ok && bi < nblk) {
      const half hs = half(metal_mxfp4_e8m0_half_scale(pf_ws));
      hearth_unpack_mxfp4_blk32_scaled(pf_wq, hs, sB_dst);
    } else {
      for (int j = 0; j < 32; j += 4) *((threadgroup half4*)(sB_dst + j)) = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int bn = blk0 + 2;
    if (bn < nblk) {
      const int kn = bn << 5;
      const int bin = bn + wb;
      pf_x0 = (mrow0 != nullptr && kn + xc0 < a.inter) ? mrow0[(kn + xc0) >> 3] : uint4(0u);
      pf_x1 = (mrow1 != nullptr && kn + xc1 < a.inter) ? mrow1[(kn + xc1) >> 3] : uint4(0u);
      if (w_ok && bin < nblk) { pf_wq = w_q_row[bin]; pf_ws = w_s_row[bin]; }
      else { pf_wq = uint4(0u); pf_ws = 0u; }
    }

    if (sg_has_m) {
#pragma unroll
      for (int ks = 0; ks < 64; ks += 8) {
        if (ks >= k_lim) break;
        simdgroup_half8x8 fa0;
        simdgroup_load(fa0, sA + wm * kStride + ks, kStride, ulong2(0, 0), false);
        simdgroup_half8x8 fa1;
        if (sg_has_hi) simdgroup_load(fa1, sA + (wm + 8) * kStride + ks, kStride, ulong2(0, 0), false);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          simdgroup_half8x8 fb;
          simdgroup_load(fb, sB + (wn + j * 8) * kStride + ks, kStride, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][j], fa0, fb, acc[0][j]);
          if (sg_has_hi) simdgroup_multiply_accumulate(acc[1][j], fa1, fb, acc[1][j]);
        }
      }
    }
    if (bn < nblk) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int pass_m = 0; pass_m < 2; ++pass_m) {
    const int m_base = pass_m * 16;
    if (m_base >= cnt) break;
    if (int(sg >> 1u) == pass_m) {
      for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
          simdgroup_store(acc[i][j], sC + (i * 8) * 64 + wn + j * 8, 64, ulong2(0, 0), false);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < 16 * 64; idx += 128) {
      const int out_m = m_base + (idx >> 6);
      const int out_n = tile_n + (idx & 63);
      if (out_m < cnt && out_n < a.D) {
        const float bd = (a.b_down != nullptr) ? a.b_down[ulong(e) * ulong(a.D) + ulong(out_n)] : 0.0f;
        a.down_out[ulong(sSlot[out_m]) * ulong(a.D) + ulong(out_n)] = sC[idx] + bd;
      }
    }
    if (pass_m == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void k_hearth_moe_w13_mxfp4_soa_wmma64(
    constant HearthMoeW13WmmaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  // Unused on Metal (wmma64_moe_thresh=4096); kept for kernel symbol resolution parity.
  (void)a; (void)tgid; (void)tid; (void)sg;
}

kernel void k_hearth_moe_w2_mxfp4_soa_wmma64(
    constant HearthMoeW2WmmaArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  (void)a; (void)tgid; (void)tid; (void)sg;
}

// ---------------------------------------------------------------------------
// 10. MoE Reduce-Add, Fused MoE Reduce + RMSNorm, and Gather Rows.
// ---------------------------------------------------------------------------

struct HearthMoeReduceAddArgs {
  device const float* down_out;
  device const float* topk_weights;
  device float*       h_inout;
  int                 M;
  int                 D;
};

kernel void k_hearth_moe_reduce_add(
    constant HearthMoeReduceAddArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int m = int(tgid.y);
  const int c = int(tgid.x) * 128 + int(tid);
  if (m >= a.M || c >= a.D) return;

  device const float* w = a.topk_weights + ulong(m) * 4ul;
  const ulong ds = ulong(a.D);
  const ulong base = ulong(m) * 4ul * ds + ulong(c);
  float sum = 0.0f;
  sum = fma(w[0], a.down_out[base + 0ul * ds], sum);
  sum = fma(w[1], a.down_out[base + 1ul * ds], sum);
  sum = fma(w[2], a.down_out[base + 2ul * ds], sum);
  sum = fma(w[3], a.down_out[base + 3ul * ds], sum);
  a.h_inout[ulong(m) * ds + ulong(c)] += sum;
}

struct HearthMoeReduceRmsNormArgs {
  device const float* down_out;
  device const float* topk_weights;
  device float*       h_inout;
  device const float* norm_weight;
  device float*       out_f32;
  device ushort*      out_bf16;
  device char*        out_q8_qs;
  device float*       out_q8_d;
  int                 M;
  int                 D;
  float               eps;
};

kernel void k_hearth_moe_reduce_rmsnorm(
    constant HearthMoeReduceRmsNormArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;

  device const float* w = a.topk_weights + ulong(m) * 4ul;
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  const ulong ds = ulong(a.D);
  device const float* d0 = a.down_out + ulong(m) * 4ul * ds;
  device const float* d1 = d0 + ds;
  device const float* d2 = d1 + ds;
  device const float* d3 = d2 + ds;
  device float* h = a.h_inout + ulong(m) * ds;

  const int nblk = a.D >> 5;
  float ss = 0.0f;
  for (int b = int(sg); b < nblk; b += 8) {
    const int col = (b << 5) + int(lane);
    float hv = h[col];
    hv = fma(w0, d0[col], hv);
    hv = fma(w1, d1[col], hv);
    hv = fma(w2, d2[col], hv);
    hv = fma(w3, d3[col], hv);
    h[col] = hv;
    ss = fma(hv, hv, ss);
  }
  threadgroup float s_wave[8];
  const float total = metal_tg_sum256(ss, s_wave, lane, sg);
  const float inv_rms = rsqrt(total / float(a.D) + a.eps);

  device float* yf = a.out_f32 + ulong(m) * ds;
  device ushort* yb = (a.out_bf16 != nullptr) ? (a.out_bf16 + ulong(m) * ds) : nullptr;
  device char* yq = (a.out_q8_qs != nullptr) ? (a.out_q8_qs + ulong(m) * ds) : nullptr;
  device float* yd = (a.out_q8_d != nullptr) ? (a.out_q8_d + ulong(m) * ulong(nblk)) : nullptr;

  for (int b = int(sg); b < nblk; b += 8) {
    const int col = (b << 5) + int(lane);
    const float o = h[col] * inv_rms * a.norm_weight[col];
    yf[col] = o;
    if (yb != nullptr) yb[col] = f32_to_bf16(o);
    if (yq != nullptr) {
      const float amax = simd_max(fabs(o));
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      yq[col] = char(clamp(int(rint(o * inv)), -127, 127));
      if (lane == 0u) yd[b] = sc;
    }
  }
}

struct HearthGatherRowsArgs {
  device const float* h_in;
  device const int*   row_indices;
  device float*       h_out;
  int                 M_logit;
  int                 D;
};

kernel void k_hearth_gather_rows(
    constant HearthGatherRowsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]) {
  const int o = int(tgid.y);
  const int c = int(tgid.x) * 128 + int(tid);
  if (o >= a.M_logit || c >= a.D) return;
  const int src = a.row_indices[o];
  a.h_out[ulong(o) * ulong(a.D) + ulong(c)] = a.h_in[ulong(src) * ulong(a.D) + ulong(c)];
}

// ---------------------------------------------------------------------------
// 11. Hearth v9 Gated Loop-Sidecar Kernels.
// ---------------------------------------------------------------------------

struct HearthLoopCopyRmsArgs {
  device const float* src;
  device float*       dst_copy;
  device float*       dst_state;
  int                 state_idx;
  int                 M;
  int                 D;
  float               eps;
};

kernel void k_hearth_loop_copy_rms(
    constant HearthLoopCopyRmsArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;

  const ulong row_off = ulong(m) * ulong(a.D);
  const int d4 = a.D >> 2;
  device const float4* x4 = (device const float4*)(a.src + row_off);

  float ss = 0.0f;
  if (a.dst_copy != nullptr) {
    device float4* c4 = (device float4*)(a.dst_copy + row_off);
    for (int c = int(tid); c < d4; c += 256) {
      const float4 v = x4[c];
      c4[c] = v;
      ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));
    }
  } else if (a.dst_state != nullptr) {
    for (int c = int(tid); c < d4; c += 256) {
      const float4 v = x4[c];
      ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));
    }
  }
  if (a.dst_state == nullptr) return;

  threadgroup float sSum[8];
  const float tot = metal_tg_sum256(ss, sSum, lane, sg);
  const float inv = rsqrt(tot / float(a.D) + a.eps);

  device float4* st4 = (device float4*)(
      a.dst_state + (ulong(a.state_idx) * ulong(a.M) + ulong(m)) * ulong(a.D));
  for (int c = int(tid); c < d4; c += 256) {
    st4[c] = x4[c] * inv;
  }
}

struct HearthLoopMessagesArgs {
  device const float* states;
  device const float* query;
  device float*       out_msgs;
  int                 M;
  int                 S;
  int                 D;
};

kernel void k_hearth_loop_messages(
    constant HearthLoopMessagesArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;

  const int d4 = a.D >> 2;
  const float scale = rsqrt(float(a.D));
  threadgroup float sRed[8];
  threadgroup float sW[4][16];

  for (int s = 0; s < a.S; ++s) {
    device const float4* st4 = (device const float4*)(
        a.states + (ulong(s) * ulong(a.M) + ulong(m)) * ulong(a.D));
    for (int c = 0; c < 4; ++c) {
      device const float4* q4 = (device const float4*)(a.query + ulong(c) * ulong(a.D));
      float dot = 0.0f;
      for (int i = int(tid); i < d4; i += 256) {
        const float4 sv = st4[i];
        const float4 qv = q4[i];
        dot = fma(sv.x, qv.x, fma(sv.y, qv.y, fma(sv.z, qv.z, fma(sv.w, qv.w, dot))));
      }
      dot = simd_sum(dot);
      if (lane == 0u) sRed[sg] = dot;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sRed[w];
        sW[c][s] = tot * scale;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (tid < 4u) {
    const int c = int(tid);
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

  for (int i = int(tid); i < d4; i += 256) {
    float4 acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
    for (int s = 0; s < a.S; ++s) {
      device const float4* st4 = (device const float4*)(
          a.states + (ulong(s) * ulong(a.M) + ulong(m)) * ulong(a.D));
      const float4 v = st4[i];
      acc0 = fma(float4(sW[0][s]), v, acc0);
      acc1 = fma(float4(sW[1][s]), v, acc1);
      acc2 = fma(float4(sW[2][s]), v, acc2);
      acc3 = fma(float4(sW[3][s]), v, acc3);
    }
    ((device float4*)(a.out_msgs + (0ul * ulong(a.M) + ulong(m)) * ulong(a.D)))[i] = acc0;
    ((device float4*)(a.out_msgs + (1ul * ulong(a.M) + ulong(m)) * ulong(a.D)))[i] = acc1;
    ((device float4*)(a.out_msgs + (2ul * ulong(a.M) + ulong(m)) * ulong(a.D)))[i] = acc2;
    ((device float4*)(a.out_msgs + (3ul * ulong(a.M) + ulong(m)) * ulong(a.D)))[i] = acc3;
  }
}

struct HearthLoopCtrlPrepArgs {
  device const float* x;
  device const float* msg;
  device float*       out_cat;
  int                 M;
  int                 D;
  float               eps;
};

kernel void k_hearth_loop_ctrl_prep(
    constant HearthLoopCtrlPrepArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M) return;

  const int d4 = a.D >> 2;
  device const float4* x4 = (device const float4*)(a.x + ulong(m) * ulong(a.D));
  device const float4* m4 = (device const float4*)(a.msg + ulong(m) * ulong(a.D));
  float ssx = 0.0f, ssm = 0.0f;
  for (int i = int(tid); i < d4; i += 256) {
    const float4 xv = x4[i];
    const float4 mv = m4[i];
    ssx = fma(xv.x, xv.x, fma(xv.y, xv.y, fma(xv.z, xv.z, fma(xv.w, xv.w, ssx))));
    ssm = fma(mv.x, mv.x, fma(mv.y, mv.y, fma(mv.z, mv.z, fma(mv.w, mv.w, ssm))));
  }
  ssx = simd_sum(ssx);
  ssm = simd_sum(ssm);
  threadgroup float sX[8], sM[8], sInvX, sInvM;
  if (lane == 0u) { sX[sg] = ssx; sM[sg] = ssm; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tx = 0.0f, tm = 0.0f;
    for (int w = 0; w < 8; ++w) { tx += sX[w]; tm += sM[w]; }
    sInvX = rsqrt(tx / float(a.D) + a.eps);
    sInvM = rsqrt(tm / float(a.D) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float ix = sInvX, im = sInvM;
  device float4* c0 = (device float4*)(a.out_cat + ulong(m) * (2ul * ulong(a.D)));
  device float4* c1 = (device float4*)(a.out_cat + ulong(m) * (2ul * ulong(a.D)) + ulong(a.D));
  for (int i = int(tid); i < d4; i += 256) {
    c0[i] = x4[i] * ix;
    c1[i] = m4[i] * im;
  }
}

struct HearthLoopCtrlDownArgs {
  device const float* cat;
  device const float* down_w;
  device float*       out_z;
  int                 M;
  int                 R;
  int                 two_D;
};

kernel void k_hearth_loop_ctrl_down(
    constant HearthLoopCtrlDownArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.x);
  const int m = int(tgid.y);
  if (r >= a.R || m >= a.M) return;

  const int k4 = a.two_D >> 2;
  device const float4* c4 = (device const float4*)(a.cat + ulong(m) * ulong(a.two_D));
  device const float4* w4 = (device const float4*)(a.down_w + ulong(r) * ulong(a.two_D));
  float acc = 0.0f;
  for (int i = int(tid); i < k4; i += 128) {
    const float4 cv = c4[i];
    const float4 wv = w4[i];
    acc = fma(cv.x, wv.x, fma(cv.y, wv.y, fma(cv.z, wv.z, fma(cv.w, wv.w, acc))));
  }
  acc = simd_sum(acc);
  threadgroup float sRed[4];
  if (lane == 0u) sRed[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    a.out_z[ulong(m) * ulong(a.R) + ulong(r)] = sRed[0] + sRed[1] + sRed[2] + sRed[3];
  }
}

struct HearthLoopCtrlDownFusedArgs {
  device const float* x;
  device const float* msg;
  device const float* down_w;
  device float*       out_z;
  int                 M;
  int                 R;
  int                 D;
  float               eps;
};

// Fused loop_ctrl_prep + loop_ctrl_down via dot-product linearity:
//   dot(x * inv_x, w0) + dot(msg * inv_m, w1) == inv_x * dot(x, w0) + inv_m * dot(msg, w1).
// Eliminates 32 loop_ctrl_prep dispatches and cat[M, 2D] global traffic per step!
// Grid: (R, M, 1), Block: 128.
kernel void k_hearth_loop_ctrl_down_fused(
    constant HearthLoopCtrlDownFusedArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.x);
  const int m = int(tgid.y);
  if (r >= a.R || m >= a.M) return;

  const int d4 = a.D >> 2;
  const ulong two_d = 2ul * ulong(a.D);
  device const float4* x4 = (device const float4*)(a.x + ulong(m) * ulong(a.D));
  device const float4* m4 = (device const float4*)(a.msg + ulong(m) * ulong(a.D));
  device const float4* w0 = (device const float4*)(a.down_w + ulong(r) * two_d);
  device const float4* w1 = (device const float4*)(a.down_w + ulong(r) * two_d + ulong(a.D));
  float ssx = 0.0f, ssm = 0.0f, dx = 0.0f, dm = 0.0f;
  for (int i = int(tid); i < d4; i += 128) {
    const float4 xv = x4[i];
    const float4 mv = m4[i];
    const float4 u0 = w0[i];
    const float4 u1 = w1[i];
    ssx = fma(xv.x, xv.x, fma(xv.y, xv.y, fma(xv.z, xv.z, fma(xv.w, xv.w, ssx))));
    ssm = fma(mv.x, mv.x, fma(mv.y, mv.y, fma(mv.z, mv.z, fma(mv.w, mv.w, ssm))));
    dx  = fma(xv.x, u0.x, fma(xv.y, u0.y, fma(xv.z, u0.z, fma(xv.w, u0.w, dx))));
    dm  = fma(mv.x, u1.x, fma(mv.y, u1.y, fma(mv.z, u1.z, fma(mv.w, u1.w, dm))));
  }
  ssx = simd_sum(ssx);
  ssm = simd_sum(ssm);
  dx = simd_sum(dx);
  dm = simd_sum(dm);
  threadgroup float sRed[4][4];
  if (lane == 0u) {
    sRed[0][sg] = ssx;
    sRed[1][sg] = ssm;
    sRed[2][sg] = dx;
    sRed[3][sg] = dm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const float tx = sRed[0][0] + sRed[0][1] + sRed[0][2] + sRed[0][3];
    const float tm = sRed[1][0] + sRed[1][1] + sRed[1][2] + sRed[1][3];
    const float rx = sRed[2][0] + sRed[2][1] + sRed[2][2] + sRed[2][3];
    const float rm = sRed[3][0] + sRed[3][1] + sRed[3][2] + sRed[3][3];
    const float ix = rsqrt(tx / float(a.D) + a.eps);
    const float im = rsqrt(tm / float(a.D) + a.eps);
    a.out_z[ulong(m) * ulong(a.R) + ulong(r)] = ix * rx + im * rm;
  }
}

struct HearthLoopCtrlApplyArgs {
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

kernel void k_hearth_loop_ctrl_apply(
    constant HearthLoopCtrlApplyArgs& a [[buffer(0)]],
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
    const float g = tanh(g_lin);
    const float f = tanh(f_lin);
    a.out[idx] = xv - f * xv + g * mv;
  }
}

// ---------------------------------------------------------------------------
// 12. Per-Request Dynamic LoRA Kernels (Mixed-Batch Safe).
// ---------------------------------------------------------------------------

struct HearthDynLoraDownArgs {
  device const float* x;
  device const float* A;
  device const int*   row_aid;
  device float*       out_z;
  int                 M;
  int                 R;
  int                 K;
  int                 num_adapters;
};

kernel void k_hearth_dyn_lora_down(
    constant HearthDynLoraDownArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int r = int(tgid.x);
  const int m = int(tgid.y);
  if (r >= a.R || m >= a.M) return;

  const int aid = a.row_aid[m];
  if (aid <= 0 || aid > a.num_adapters) {
    if (tid == 0u) a.out_z[ulong(m) * ulong(a.R) + ulong(r)] = 0.0f;
    return;
  }

  const int k4 = a.K >> 2;
  device const float4* x4 = (device const float4*)(a.x + ulong(m) * ulong(a.K));
  const ulong a_row_off = (ulong(aid - 1) * ulong(a.R) + ulong(r)) * ulong(a.K);
  device const float4* a4 = (device const float4*)(a.A + a_row_off);
  float acc = 0.0f;
  for (int i = int(tid); i < k4; i += 128) {
    const float4 xv = x4[i];
    const float4 av = a4[i];
    acc = fma(xv.x, av.x, fma(xv.y, av.y, fma(xv.z, av.z, fma(xv.w, av.w, acc))));
  }
  acc = simd_sum(acc);
  threadgroup float sRed[4];
  if (lane == 0u) sRed[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    a.out_z[ulong(m) * ulong(a.R) + ulong(r)] = sRed[0] + sRed[1] + sRed[2] + sRed[3];
  }
}

struct HearthDynLoraUpAddArgs {
  device const float* z;
  device const float* B_scaled;
  device const int*   row_aid;
  device float*       y;
  int                 M;
  int                 N;
  int                 R;
  int                 num_adapters;
};

kernel void k_hearth_dyn_lora_up_add(
    constant HearthDynLoraUpAddArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int n = int(tgid.x) * 4 + int(sg);
  const int m = int(tgid.y);
  if (n >= a.N || m >= a.M) return;

  const int aid = a.row_aid[m];
  if (aid <= 0 || aid > a.num_adapters) return;

  device const float* zm = a.z + ulong(m) * ulong(a.R);
  const ulong b_row_off = (ulong(aid - 1) * ulong(a.N) + ulong(n)) * ulong(a.R);
  device const float* bn = a.B_scaled + b_row_off;
  float acc = 0.0f;
  for (int r = int(lane); r < a.R; r += 32) {
    acc = fma(zm[r], bn[r], acc);
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    a.y[ulong(m) * ulong(a.N) + ulong(n)] += acc;
  }
}

// ---------------------------------------------------------------------------
// 13. Vectorized float4 1024-thread Greedy Argmax (exact tie-breaking).
// Grid: (M_logit, 1, 1), Block: 1024.
// ---------------------------------------------------------------------------

struct HearthArgmaxFastArgs {
  device const float* logits;
  device int*         out_ids;
  int                 M_logit;
  int                 V;
};

kernel void k_hearth_argmax_f32_fast(
    constant HearthArgmaxFastArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]) {
  const int m = int(tgid.x);
  if (m >= a.M_logit) return;
  device const float* row = a.logits + ulong(m) * ulong(a.V);

  float bv = 0.0f;
  int bi = a.V;
  const int v4 = a.V >> 2;
  device const float4* row4 = (device const float4*)row;
  for (int c4 = int(tid); c4 < v4; c4 += 1024) {
    const float4 v = row4[c4];
    const int base = c4 << 2;
    if (isfinite(v.x) && (bi == a.V || v.x > bv || (v.x == bv && base < bi))) {
      bv = v.x; bi = base;
    }
    if (isfinite(v.y) && (bi == a.V || v.y > bv || (v.y == bv && base + 1 < bi))) {
      bv = v.y; bi = base + 1;
    }
    if (isfinite(v.z) && (bi == a.V || v.z > bv || (v.z == bv && base + 2 < bi))) {
      bv = v.z; bi = base + 2;
    }
    if (isfinite(v.w) && (bi == a.V || v.w > bv || (v.w == bv && base + 3 < bi))) {
      bv = v.w; bi = base + 3;
    }
  }
  const int tail = (v4 << 2) + int(tid);
  if (tail < a.V) {
    const float val = row[tail];
    if (isfinite(val) && (bi == a.V || val > bv || (val == bv && tail < bi))) {
      bv = val; bi = tail;
    }
  }
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_xor(bv, off);
    const int oi = simd_shuffle_xor(bi, off);
    if (oi < a.V && (bi == a.V || ov > bv || (ov == bv && oi < bi))) {
      bv = ov; bi = oi;
    }
  }
  threadgroup float s_v[32];
  threadgroup int   s_i[32];
  if (lane == 0u) {
    s_v[sg] = bv;
    s_i[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float gv = s_v[lane];
    int gi = s_i[lane];
    for (ushort off = 16u; off > 0u; off >>= 1u) {
      const float ov = simd_shuffle_xor(gv, off);
      const int oi = simd_shuffle_xor(gi, off);
      if (oi < a.V && (gi == a.V || ov > gv || (ov == gv && oi < gi))) {
        gv = ov; gi = oi;
      }
    }
    if (lane == 0u) a.out_ids[m] = (gi < a.V) ? gi : 0;
  }
}
