// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Apple Silicon Metal 3.1 FlashAttention Kernels.
//
// Automatically concatenated after keel/src/metal/metal_common.metal by MetalModule.
// Implements:
//   - SWA-1024 FP16 & Global 1M Unified FP16 / TQ4 / TQ8 Split-KV Decode FlashAttention
//     supporting both Inkwell GQA-6 (H=48, KV=8) and Vellum GQA-3 (H=24, KV=8) via
//     gqa_ratio = n_q_heads / n_kv_heads.
//     Zero AGX thread-stack spills: pure scalar-register 1-row and 4-row specializations
//     with vectorized 64-bit half4 KV loads and factored TQ4/TQ8 scales.
//   - Single-pass Direct Decode variants (num_splits == 1) fusing sink + inv_fwht + gate.
//   - Split-KV Online Log-Sum-Exp Reduce (FP16 & FWHT-TQ) with sink, 128-dim 32-lane
//     simd_shuffle_xor inverse FWHT, sigmoid post-attention gate, and optional BF16 output.
//   - Tiled Causal Prefill FlashAttention (SWA FP16, Global FP16, Global TQ4, Global TQ8)
//     using hardware simdgroup_half8x8 / simdgroup_float8x8 within <= 25 KiB threadgroup
//     memory (<= 32 KiB Apple Silicon limit), supporting pre-projected or inline d_rel=16
//     relative positional bias, query sink, sigmoid gate, fused inv_fwht, and optional BF16.
//
// All online softmax logic uses finite sentinel -1e30f + l_cur > 0.0f guards so Metal
// fast-math (-ffinite-math-only) can never introduce NaN from -INFINITY arithmetic.

// ---------------------------------------------------------------------------
// 1. Attention Constants & Helpers
// ---------------------------------------------------------------------------

constant float kAttnLog2E  = 1.4426950408889634074f;
constant float kAttnLn2    = 0.6931471805599453094f;
constant float kAttnNegInf = -1e30f;

constant half kAttnTq4CentroidsH[16] = {
    half(-2.7325896f), half(-2.0690172f), half(-1.6180464f), half(-1.2562312f),
    half(-0.9423405f), half(-0.6567591f), half(-0.3880483f), half(-0.1283950f),
    half( 0.1283950f), half( 0.3880483f), half( 0.6567591f), half( 0.9423405f),
    half( 1.2562312f), half( 1.6180464f), half( 2.0690172f), half( 2.7325896f),
};

inline float attn_sigmoid_f32(float x) {
  return 1.0f / (1.0f + exp(-x));
}

inline float attn_eval_rel_bias(
    int row,
    int h,
    int n_q_heads,
    int dist,
    int d_rel,
    int rel_extent,
    bool clamp_far,
    device const float* rel_bias_preproj,
    device const float* r_clipped,
    device const float* rel_bias_w) {
  if (dist < 0 || rel_extent <= 0) return 0.0f;
  int eff = dist;
  if (eff >= rel_extent) {
    if (!clamp_far) return 0.0f;
    eff = rel_extent - 1;
  }
  if (rel_bias_preproj != nullptr) {
    return rel_bias_preproj[(ulong(row) * ulong(n_q_heads) + ulong(h)) * ulong(rel_extent) +
                            ulong(eff)];
  }
  if (r_clipped != nullptr && rel_bias_w != nullptr && d_rel > 0) {
    device const float* rv =
        r_clipped + (ulong(row) * ulong(n_q_heads) + ulong(h)) * ulong(d_rel);
    device const float* wd = rel_bias_w + ulong(eff) * ulong(d_rel);
    float acc = 0.0f;
    for (int k = 0; k < d_rel; ++k) {
      acc = fma(rv[k], wd[k], acc);
    }
    return acc;
  }
  return 0.0f;
}

// Vectorized 64-bit half4 load (head_idx * 128 + d4 is always 8-byte aligned).
inline half4 attn_load_f16_4(device const ushort* pool, ulong head_idx, int d4) {
  return *reinterpret_cast<device const half4*>(pool + head_idx * 128ul + ulong(d4));
}

inline half4 attn_unpack_tq4_4(
    device const uchar* pool,
    ulong head_idx,
    int lane) {
  const ushort pk =
      *reinterpret_cast<device const ushort*>(pool + head_idx * 64ul + ulong(lane * 2));
  return half4(
      kAttnTq4CentroidsH[pk & 15u],
      kAttnTq4CentroidsH[(pk >> 4u) & 15u],
      kAttnTq4CentroidsH[(pk >> 8u) & 15u],
      kAttnTq4CentroidsH[(pk >> 12u) & 15u]);
}

inline half4 attn_unpack_tq8_4(device const uchar* pool, ulong head_idx, int lane) {
  const uint pk =
      *reinterpret_cast<device const uint*>(pool + head_idx * 128ul + ulong(lane * 4));
  return half4(
      half(char(pk & 0xffu)),
      half(char((pk >> 8u) & 0xffu)),
      half(char((pk >> 16u) & 0xffu)),
      half(char((pk >> 24u) & 0xffu)));
}

template <int kKvBits>
inline half4 attn_load_kv_half4(
    device const ushort* pool_u16,
    device const uchar*  pool_u8,
    ulong                head_idx,
    int                  d4,
    int                  lane) {
  if (kKvBits == 16) return attn_load_f16_4(pool_u16, head_idx, d4);
  if (kKvBits == 8) return attn_unpack_tq8_4(pool_u8, head_idx, lane);
  return attn_unpack_tq4_4(pool_u8, head_idx, lane);
}

inline float attn_dot4_f32_h4(float4 q, half4 k) {
  return fma(q.x, float(k.x), fma(q.y, float(k.y), fma(q.z, float(k.z), q.w * float(k.w))));
}

template <int kKvBits>
inline void attn_online_step4_kv(
    float s0,
    float s1,
    float s2,
    float s3,
    half4 v0,
    half4 v1,
    half4 v2,
    half4 v3,
    float sv0,
    float sv1,
    float sv2,
    float sv3,
    thread float&  m_cur,
    thread float&  l_cur,
    thread float4& o_reg) {
  const float bmax = max(max(s0, s1), max(s2, s3));
  const float m_new = (l_cur > 0.0f) ? max(m_cur, bmax) : bmax;
  const float eo = (l_cur > 0.0f) ? exp2(m_cur - m_new) : 0.0f;
  const float w0 = exp2(s0 - m_new);
  const float w1 = exp2(s1 - m_new);
  const float w2 = exp2(s2 - m_new);
  const float w3 = exp2(s3 - m_new);
  l_cur = fma(l_cur, eo, (w0 + w1) + (w2 + w3));
  m_cur = m_new;
  if (kKvBits == 16) {
    o_reg = fma(o_reg, float4(eo),
                fma(float4(w0), float4(v0),
                    fma(float4(w1), float4(v1),
                        fma(float4(w2), float4(v2), float4(w3) * float4(v3)))));
  } else {
    o_reg = fma(o_reg, float4(eo),
                fma(float4(w0 * sv0), float4(v0),
                    fma(float4(w1 * sv1), float4(v1),
                        fma(float4(w2 * sv2), float4(v2), float4(w3 * sv3) * float4(v3)))));
  }
}

template <int kKvBits>
inline void attn_load_kv_token(
    device const ushort* pool_k_u16,
    device const ushort* pool_v_u16,
    device const uchar*  pool_k_u8,
    device const uchar*  pool_v_u8,
    device const ushort* scale_k,
    device const ushort* scale_v,
    ulong                head_idx,
    int                  d4,
    int                  lane,
    thread float4&       kf,
    thread half4&        vh,
    thread float&        sc_k,
    thread float&        sc_v) {
  if (kKvBits == 16) {
    kf = float4(attn_load_f16_4(pool_k_u16, head_idx, d4));
    vh = attn_load_f16_4(pool_v_u16, head_idx, d4);
    sc_k = 1.0f;
    sc_v = 1.0f;
  } else if (kKvBits == 8) {
    kf = float4(attn_unpack_tq8_4(pool_k_u8, head_idx, lane));
    vh = attn_unpack_tq8_4(pool_v_u8, head_idx, lane);
    sc_k = f16_to_f32(scale_k[head_idx]);
    sc_v = f16_to_f32(scale_v[head_idx]);
  } else {
    kf = float4(attn_unpack_tq4_4(pool_k_u8, head_idx, lane));
    vh = attn_unpack_tq4_4(pool_v_u8, head_idx, lane);
    sc_k = f16_to_f32(scale_k[head_idx]);
    sc_v = f16_to_f32(scale_v[head_idx]);
  }
}

template <int kKvBits>
inline void attn_online_step_kv(
    float score,
    half4 vh,
    float sc_v,
    thread float& m_cur,
    thread float& l_cur,
    thread float4& o_reg) {
  const float4 vf = float4(vh);
  if (l_cur == 0.0f) {
    m_cur = score;
    l_cur = 1.0f;
    o_reg = (kKvBits == 16) ? vf : (vf * sc_v);
  } else if (score > m_cur) {
    const float exp_old = exp2(m_cur - score);
    l_cur = fma(l_cur, exp_old, 1.0f);
    o_reg = fma(o_reg, float4(exp_old), (kKvBits == 16) ? vf : (vf * sc_v));
    m_cur = score;
  } else {
    const float w = exp2(score - m_cur);
    l_cur += w;
    o_reg = fma(float4((kKvBits == 16) ? w : (w * sc_v)), vf, o_reg);
  }
}

inline void attn_write_f32_bf16_4(
    device float* out_f32,
    device ushort* out_bf16,
    ulong off,
    float4 v) {
  if (out_f32 != nullptr) {
    *reinterpret_cast<device float4*>(out_f32 + off) = v;
  }
  if (out_bf16 != nullptr) {
    ushort4 b4 = ushort4(f32_to_bf16(v.x), f32_to_bf16(v.y), f32_to_bf16(v.z), f32_to_bf16(v.w));
    *reinterpret_cast<device ushort4*>(out_bf16 + off) = b4;
  }
}

template <int kKvBits, bool kDirectOut>
inline void attn_decode_finish_row(
    int                 row_abs,
    int                 h,
    int                 n_q_heads,
    int                 num_splits,
    int                 sp,
    int                 d4,
    uint                lane,
    float               m_cur,
    float               l_cur,
    float4              o_reg,
    device float*       part_m,
    device float*       part_l,
    device float*       part_o,
    device const float* sink_logits,
    device const float* gate_in,
    device float*       direct_out,
    device ushort*      direct_out_bf16) {
  const ulong rh = ulong(row_abs) * ulong(n_q_heads) + ulong(h);
  if (kDirectOut) {
    const bool has_kv = (l_cur > 0.0f);
    const float pm = has_kv ? (m_cur * kAttnLn2) : kAttnNegInf;
    bool has_m = (sink_logits != nullptr);
    float m_glob = has_m ? sink_logits[rh] : kAttnNegInf;
    if (has_kv) {
      m_glob = has_m ? max(m_glob, pm) : pm;
      has_m = true;
    }
    float l_glob = (sink_logits != nullptr && has_m) ? exp(sink_logits[rh] - m_glob) : 0.0f;
    const float sc = has_kv ? exp(pm - m_glob) : 0.0f;
    l_glob += l_cur * sc;
    const float o_scale = (l_glob > 0.0f) ? (sc / l_glob) : 0.0f;
    float4 ov = o_reg * o_scale;
    if (kKvBits != 16) {
      tq_fwht128_simd32(ov, lane, /*inverse=*/true);
    }
    const ulong qh_off = rh * 128ul + ulong(d4);
    if (gate_in != nullptr) {
      const float4 gv = *reinterpret_cast<device const float4*>(gate_in + qh_off);
      ov.x *= attn_sigmoid_f32(gv.x);
      ov.y *= attn_sigmoid_f32(gv.y);
      ov.z *= attn_sigmoid_f32(gv.z);
      ov.w *= attn_sigmoid_f32(gv.w);
    }
    attn_write_f32_bf16_4(direct_out, direct_out_bf16, qh_off, ov);
  } else {
    const ulong p_idx = rh * ulong(num_splits) + ulong(sp);
    if (lane == 0u) {
      part_m[p_idx] = (l_cur > 0.0f) ? (m_cur * kAttnLn2) : kAttnNegInf;
      part_l[p_idx] = l_cur;
    }
    *reinterpret_cast<device float4*>(part_o + p_idx * 128ul + ulong(d4)) = o_reg;
  }
}

// ---------------------------------------------------------------------------
// 2. Decode Split-KV Part & Direct Kernels (FP16 / TQ4 / TQ8, GQA-3 & GQA-6)
// ---------------------------------------------------------------------------

// Args for k_metal_flash_attn_decode_split_part_f16 (matches C++ natural ABI).
// Grid: (n_kv_heads, n_spans, num_splits), Block: ((n_q_heads / n_kv_heads) * 32, 1, 1).
struct MetalFlashAttnDecodeSplitPartF16Args {
  device const MetalQrkvRowMeta*       rows;
  device const MetalShortConvSpanDesc* spans;
  int                                  n_spans;
  device const float*                  q_in;
  device const int*                    page_table;
  int                                  max_pages_per_slot;
  device const ushort*                 pool_k;
  device const ushort*                 pool_v;
  device const float*                  rel_bias_preproj;
  device const float*                  r_clipped;
  device const float*                  rel_bias_w;
  device float*                        part_m;
  device float*                        part_l;
  device float*                        part_o;
  int                                  n_q_heads;
  int                                  n_kv_heads;
  int                                  page_tokens;
  int                                  swa_window;
  int                                  swa_ring_tokens;
  int                                  num_splits;
  int                                  d_rel;
  int                                  rel_extent;
  bool                                 clamp_far_rel_bias;
};

// Args for k_metal_flash_attn_decode_split_part_tq4 / _tq8 (matches C++ natural ABI).
// Grid: (n_kv_heads, n_spans, num_splits), Block: ((n_q_heads / n_kv_heads) * 32, 1, 1).
struct MetalFlashAttnDecodeSplitPartTqArgs {
  device const MetalQrkvRowMeta*       rows;
  device const MetalShortConvSpanDesc* spans;
  int                                  n_spans;
  device const float*                  q_in;
  device const int*                    page_table;
  int                                  max_pages_per_slot;
  device const uchar*                  pool_k;
  device const uchar*                  pool_v;
  device const ushort*                 scale_k;
  device const ushort*                 scale_v;
  device const float*                  rel_bias_preproj;
  device const float*                  r_clipped;
  device const float*                  rel_bias_w;
  device float*                        part_m;
  device float*                        part_l;
  device float*                        part_o;
  int                                  n_q_heads;
  int                                  n_kv_heads;
  int                                  page_tokens;
  int                                  swa_window;
  int                                  swa_ring_tokens;
  int                                  num_splits;
  int                                  d_rel;
  int                                  rel_extent;
  bool                                 clamp_far_rel_bias;
};

// Args for k_metal_flash_attn_decode_direct_f16 / _tq4 / _tq8 (num_splits == 1).
// Grid: (n_kv_heads, n_spans, 1), Block: ((n_q_heads / n_kv_heads) * 32, 1, 1).
struct MetalFlashAttnDecodeDirectF16Args {
  device const MetalQrkvRowMeta*       rows;
  device const MetalShortConvSpanDesc* spans;
  int                                  n_spans;
  device const float*                  q_in;
  device const int*                    page_table;
  int                                  max_pages_per_slot;
  device const ushort*                 pool_k;
  device const ushort*                 pool_v;
  device const float*                  rel_bias_preproj;
  device const float*                  r_clipped;
  device const float*                  rel_bias_w;
  device const float*                  sink_logits;
  device const float*                  gate_in;
  device float*                        out;
  device ushort*                       out_bf16;
  int                                  n_q_heads;
  int                                  n_kv_heads;
  int                                  page_tokens;
  int                                  swa_window;
  int                                  swa_ring_tokens;
  int                                  d_rel;
  int                                  rel_extent;
  bool                                 clamp_far_rel_bias;
};

struct MetalFlashAttnDecodeDirectTqArgs {
  device const MetalQrkvRowMeta*       rows;
  device const MetalShortConvSpanDesc* spans;
  int                                  n_spans;
  device const float*                  q_in;
  device const int*                    page_table;
  int                                  max_pages_per_slot;
  device const uchar*                  pool_k;
  device const uchar*                  pool_v;
  device const ushort*                 scale_k;
  device const ushort*                 scale_v;
  device const float*                  rel_bias_preproj;
  device const float*                  r_clipped;
  device const float*                  rel_bias_w;
  device const float*                  sink_logits;
  device const float*                  gate_in;
  device float*                        out;
  device ushort*                       out_bf16;
  int                                  n_q_heads;
  int                                  n_kv_heads;
  int                                  page_tokens;
  int                                  swa_window;
  int                                  swa_ring_tokens;
  int                                  d_rel;
  int                                  rel_extent;
  bool                                 clamp_far_rel_bias;
};

// Zero-stack-spill 1-row scalar-register specialization (M=1 / dl=0 decode fast path).
template <int kKvBits, bool kDirectOut>
inline void attn_decode_gqa_1row(
    int                  row0,
    int                  pos0,
    int                  slot,
    int                  kv_h,
    int                  h,
    int                  sp,
    device const float*  q_in,
    device const int*    page_table,
    int                  max_pages_per_slot,
    device const ushort* pool_k_u16,
    device const ushort* pool_v_u16,
    device const uchar*  pool_k_u8,
    device const uchar*  pool_v_u8,
    device const ushort* scale_k,
    device const ushort* scale_v,
    device const float*  rel_bias_preproj,
    device const float*  r_clipped,
    device const float*  rel_bias_w,
    device float*        part_m,
    device float*        part_l,
    device float*        part_o,
    device const float*  sink_logits,
    device const float*  gate_in,
    device float*        direct_out,
    device ushort*       direct_out_bf16,
    int                  n_q_heads,
    int                  n_kv_heads,
    int                  page_tokens,
    int                  swa_window,
    int                  swa_ring_tokens,
    int                  num_splits,
    int                  d_rel,
    int                  rel_extent,
    bool                 clamp_far_rel_bias,
    uint                 lane) {
  const bool is_global = (swa_ring_tokens <= 0);
  const int d4 = int(lane << 2u);
  const int k_start = is_global ? 0 : max(0, pos0 - swa_window + 1);
  const int k_end = pos0 + 1;
  const int k_span = max(0, k_end - k_start);

  int chunk_start = k_start + int((long(k_span) * long(sp)) / long(num_splits));
  int chunk_end = k_start + int((long(k_span) * long(sp + 1)) / long(num_splits));
  if (!kDirectOut && page_tokens == 64 && k_span >= num_splits * 64) {
    if (sp > 0) chunk_start = (chunk_start + 63) & ~63;
    if (sp + 1 < num_splits) chunk_end = (chunk_end + 63) & ~63;
    if (chunk_start > k_end) chunk_start = k_end;
    if (chunk_end > k_end) chunk_end = k_end;
  }

  if (chunk_start >= chunk_end) {
    attn_decode_finish_row<kKvBits, kDirectOut>(
        row0, h, n_q_heads, num_splits, sp, d4, lane,
        kAttnNegInf, 0.0f, float4(0.0f),
        part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16);
    return;
  }

  const ulong rh0 = ulong(row0) * ulong(n_q_heads) + ulong(h);
  const float4 q0 = *reinterpret_cast<device const float4*>(q_in + rh0 * 128ul + ulong(d4));
  float4 o0 = float4(0.0f);
  float m0 = kAttnNegInf;
  float l0 = 0.0f;
  const float scale_log2e = rsqrt(128.0f) * kAttnLog2E;
  const float rb_far0 = (clamp_far_rel_bias && rel_extent > 0)
                            ? (attn_eval_rel_bias(
                                   row0, h, n_q_heads, rel_extent, d_rel, rel_extent, true,
                                   rel_bias_preproj, r_clipped, rel_bias_w) *
                               kAttnLog2E)
                            : 0.0f;
  const ulong rb_base0 = (rel_bias_preproj != nullptr && rel_extent > 0) ? (rh0 * ulong(rel_extent)) : 0ul;
  const ulong pt_base = ulong(slot) * ulong(max_pages_per_slot);
  const bool fast_pow2 =
      (page_tokens == 64 && (is_global || (swa_ring_tokens > 0 && (swa_ring_tokens & (swa_ring_tokens - 1)) == 0)));
  const int swa_mask = swa_ring_tokens - 1;
  const ulong head_stride = ulong(n_kv_heads);

  const int first_pg = chunk_start / page_tokens;
  const int last_pg = (chunk_end - 1) / page_tokens;

  for (int pg = first_pg; pg <= last_pg; ++pg) {
    const int page_k0 = pg * page_tokens;
    const int w_lo = max(0, chunk_start - page_k0);
    const int w_hi = min(page_tokens, chunk_end - page_k0);
    int phys;
    if (is_global) {
      phys = page_table[pt_base + ulong(pg)];
    } else if (fast_pow2) {
      phys = page_table[pt_base + ulong((page_k0 & swa_mask) >> 6)];
    } else {
      phys = page_table[pt_base + ulong((page_k0 % swa_ring_tokens) / page_tokens)];
    }
    if (phys < 0) continue;

    const bool far_page = ((page_k0 + w_hi - 1) <= (pos0 - rel_extent));
    const bool preproj_page = !far_page && (rel_bias_preproj != nullptr) && (rel_extent > 0);
    ulong head_idx =
        (ulong(phys) * ulong(page_tokens) + ulong(w_lo)) * ulong(n_kv_heads) + ulong(kv_h);

    if (far_page) {
      int within = w_lo;
      for (; within + 3 < w_hi; within += 4, head_idx += 4ul * head_stride) {
        const ulong i0 = head_idx;
        const ulong i1 = head_idx + head_stride;
        const ulong i2 = head_idx + 2ul * head_stride;
        const ulong i3 = head_idx + 3ul * head_stride;
        const half4 k0 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i0, d4, int(lane));
        const half4 k1 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i1, d4, int(lane));
        const half4 k2 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i2, d4, int(lane));
        const half4 k3 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i3, d4, int(lane));
        const float d0 = attn_dot4_f32_h4(q0, k0);
        const float d1 = attn_dot4_f32_h4(q0, k1);
        const float d2 = attn_dot4_f32_h4(q0, k2);
        const float d3 = attn_dot4_f32_h4(q0, k3);
        const half4 v0 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i0, d4, int(lane));
        const half4 v1 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i1, d4, int(lane));
        const half4 v2 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i2, d4, int(lane));
        const half4 v3 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i3, d4, int(lane));
        const float sk0 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i0]) * scale_log2e);
        const float sk1 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i1]) * scale_log2e);
        const float sk2 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i2]) * scale_log2e);
        const float sk3 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i3]) * scale_log2e);
        const float s0 = fma(simd_sum(d0), sk0, rb_far0);
        const float s1 = fma(simd_sum(d1), sk1, rb_far0);
        const float s2 = fma(simd_sum(d2), sk2, rb_far0);
        const float s3 = fma(simd_sum(d3), sk3, rb_far0);
        const float sv0 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i0]);
        const float sv1 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i1]);
        const float sv2 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i2]);
        const float sv3 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i3]);
        attn_online_step4_kv<kKvBits>(s0, s1, s2, s3, v0, v1, v2, v3, sv0, sv1, sv2, sv3, m0, l0, o0);
      }
      for (; within < w_hi; ++within, head_idx += head_stride) {
        float4 kf; half4 vh; float sc_k, sc_v;
        attn_load_kv_token<kKvBits>(
            pool_k_u16, pool_v_u16, pool_k_u8, pool_v_u8, scale_k, scale_v,
            head_idx, d4, int(lane), kf, vh, sc_k, sc_v);
        const float d = fma(q0.x, kf.x, fma(q0.y, kf.y, fma(q0.z, kf.z, q0.w * kf.w)));
        const float score = fma(simd_sum(d) * sc_k, scale_log2e, rb_far0);
        attn_online_step_kv<kKvBits>(score, vh, sc_v, m0, l0, o0);
      }
    } else if (preproj_page) {
      for (int t0 = w_lo; t0 < w_hi; t0 += 32) {
        const int nt = min(32, w_hi - t0);
        const int kp_lane = page_k0 + t0 + int(lane);
        float rb_lane = 0.0f;
        if (int(lane) < nt) {
          const int dist = pos0 - kp_lane;
          if (dist >= 0 && (dist < rel_extent || clamp_far_rel_bias)) {
            rb_lane = rel_bias_preproj[rb_base0 + ulong(min(dist, rel_extent - 1))] * kAttnLog2E;
          }
        }
        int t = 0;
        for (; t + 3 < nt; t += 4, head_idx += 4ul * head_stride) {
          const ulong i0 = head_idx;
          const ulong i1 = head_idx + head_stride;
          const ulong i2 = head_idx + 2ul * head_stride;
          const ulong i3 = head_idx + 3ul * head_stride;
          const half4 k0 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i0, d4, int(lane));
          const half4 k1 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i1, d4, int(lane));
          const half4 k2 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i2, d4, int(lane));
          const half4 k3 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i3, d4, int(lane));
          const float d0 = attn_dot4_f32_h4(q0, k0);
          const float d1 = attn_dot4_f32_h4(q0, k1);
          const float d2 = attn_dot4_f32_h4(q0, k2);
          const float d3 = attn_dot4_f32_h4(q0, k3);
          const half4 v0 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i0, d4, int(lane));
          const half4 v1 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i1, d4, int(lane));
          const half4 v2 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i2, d4, int(lane));
          const half4 v3 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i3, d4, int(lane));
          const float sk0 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i0]) * scale_log2e);
          const float sk1 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i1]) * scale_log2e);
          const float sk2 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i2]) * scale_log2e);
          const float sk3 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i3]) * scale_log2e);
          const float s0 = fma(simd_sum(d0), sk0, simd_shuffle(rb_lane, ushort(t + 0)));
          const float s1 = fma(simd_sum(d1), sk1, simd_shuffle(rb_lane, ushort(t + 1)));
          const float s2 = fma(simd_sum(d2), sk2, simd_shuffle(rb_lane, ushort(t + 2)));
          const float s3 = fma(simd_sum(d3), sk3, simd_shuffle(rb_lane, ushort(t + 3)));
          const float sv0 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i0]);
          const float sv1 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i1]);
          const float sv2 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i2]);
          const float sv3 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i3]);
          attn_online_step4_kv<kKvBits>(s0, s1, s2, s3, v0, v1, v2, v3, sv0, sv1, sv2, sv3, m0, l0, o0);
        }
        for (; t < nt; ++t, head_idx += head_stride) {
          float4 kf; half4 vh; float sc_k, sc_v;
          attn_load_kv_token<kKvBits>(
              pool_k_u16, pool_v_u16, pool_k_u8, pool_v_u8, scale_k, scale_v,
              head_idx, d4, int(lane), kf, vh, sc_k, sc_v);
          const float d = fma(q0.x, kf.x, fma(q0.y, kf.y, fma(q0.z, kf.z, q0.w * kf.w)));
          const float rb_l2 = simd_shuffle(rb_lane, ushort(t));
          const float score = fma(simd_sum(d) * sc_k, scale_log2e, rb_l2);
          attn_online_step_kv<kKvBits>(score, vh, sc_v, m0, l0, o0);
        }
      }
    } else {
      for (int within = w_lo; within < w_hi; ++within, head_idx += head_stride) {
        const int kp = page_k0 + within;
        float4 kf; half4 vh; float sc_k, sc_v;
        attn_load_kv_token<kKvBits>(
            pool_k_u16, pool_v_u16, pool_k_u8, pool_v_u8, scale_k, scale_v,
            head_idx, d4, int(lane), kf, vh, sc_k, sc_v);
        const float d = fma(q0.x, kf.x, fma(q0.y, kf.y, fma(q0.z, kf.z, q0.w * kf.w)));
        const float rb = attn_eval_rel_bias(
            row0, h, n_q_heads, pos0 - kp, d_rel, rel_extent, clamp_far_rel_bias,
            rel_bias_preproj, r_clipped, rel_bias_w);
        const float score = fma(simd_sum(d) * sc_k, scale_log2e, rb * kAttnLog2E);
        attn_online_step_kv<kKvBits>(score, vh, sc_v, m0, l0, o0);
      }
    }
  }

  attn_decode_finish_row<kKvBits, kDirectOut>(
      row0, h, n_q_heads, num_splits, sp, d4, lane,
      m0, l0, o0, part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16);
}

// Zero-stack-spill multi-row scalar-register decode (processes chunks of 2..4 verify/draft rows
// sharing each KV load across all GQA warps and rows with zero local arrays in scope).
template <int kKvBits, bool kDirectOut>
inline void attn_decode_gqa_multi(
    device const MetalQrkvRowMeta* rows,
    int                  span_row0,
    int                  span_n_rows,
    int                  slot,
    int                  kv_h,
    int                  h,
    int                  sp,
    device const float*  q_in,
    device const int*    page_table,
    int                  max_pages_per_slot,
    device const ushort* pool_k_u16,
    device const ushort* pool_v_u16,
    device const uchar*  pool_k_u8,
    device const uchar*  pool_v_u8,
    device const ushort* scale_k,
    device const ushort* scale_v,
    device const float*  rel_bias_preproj,
    device const float*  r_clipped,
    device const float*  rel_bias_w,
    device float*        part_m,
    device float*        part_l,
    device float*        part_o,
    device const float*  sink_logits,
    device const float*  gate_in,
    device float*        direct_out,
    device ushort*       direct_out_bf16,
    int                  n_q_heads,
    int                  n_kv_heads,
    int                  page_tokens,
    int                  swa_window,
    int                  swa_ring_tokens,
    int                  num_splits,
    int                  d_rel,
    int                  rel_extent,
    bool                 clamp_far_rel_bias,
    uint                 lane) {
  const bool is_global = (swa_ring_tokens <= 0);
  const int d4 = int(lane << 2u);
  const float scale_log2e = rsqrt(128.0f) * kAttnLog2E;
  const ulong pt_base = ulong(slot) * ulong(max_pages_per_slot);
  const bool fast_pow2 =
      (page_tokens == 64 && (is_global || (swa_ring_tokens > 0 && (swa_ring_tokens & (swa_ring_tokens - 1)) == 0)));
  const int swa_mask = swa_ring_tokens - 1;
  const ulong head_stride = ulong(n_kv_heads);

  for (int r_chunk = 0; r_chunk < span_n_rows; r_chunk += 4) {
    const int row0 = span_row0 + r_chunk;
    const int n_r = min(4, span_n_rows - r_chunk);
    if (n_r == 1) {
      attn_decode_gqa_1row<kKvBits, kDirectOut>(
          row0, rows[row0].pos, slot, kv_h, h, sp, q_in, page_table, max_pages_per_slot,
          pool_k_u16, pool_v_u16, pool_k_u8, pool_v_u8, scale_k, scale_v,
          rel_bias_preproj, r_clipped, rel_bias_w, part_m, part_l, part_o,
          sink_logits, gate_in, direct_out, direct_out_bf16,
          n_q_heads, n_kv_heads, page_tokens, swa_window, swa_ring_tokens,
          num_splits, d_rel, rel_extent, clamp_far_rel_bias, lane);
      continue;
    }

    const int qpos0 = rows[row0 + 0].pos;
    const int qpos1 = rows[row0 + 1].pos;
    const int qpos2 = (n_r >= 3) ? rows[row0 + 2].pos : qpos1;
    const int qpos3 = (n_r >= 4) ? rows[row0 + 3].pos : qpos2;
    const int pos_last = qpos3;

    const int k_start = is_global ? 0 : max(0, qpos0 - swa_window + 1);
    const int k_end = pos_last + 1;
    const int k_span = max(0, k_end - k_start);

    int chunk_start = k_start + int((long(k_span) * long(sp)) / long(num_splits));
    int chunk_end = k_start + int((long(k_span) * long(sp + 1)) / long(num_splits));
    if (!kDirectOut && page_tokens == 64 && k_span >= num_splits * 64) {
      if (sp > 0) chunk_start = (chunk_start + 63) & ~63;
      if (sp + 1 < num_splits) chunk_end = (chunk_end + 63) & ~63;
      if (chunk_start > k_end) chunk_start = k_end;
      if (chunk_end > k_end) chunk_end = k_end;
    }

    if (chunk_start >= chunk_end) {
      attn_decode_finish_row<kKvBits, kDirectOut>(
          row0 + 0, h, n_q_heads, num_splits, sp, d4, lane, kAttnNegInf, 0.0f, float4(0.0f),
          part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16);
      attn_decode_finish_row<kKvBits, kDirectOut>(
          row0 + 1, h, n_q_heads, num_splits, sp, d4, lane, kAttnNegInf, 0.0f, float4(0.0f),
          part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16);
      if (n_r >= 3) {
        attn_decode_finish_row<kKvBits, kDirectOut>(
            row0 + 2, h, n_q_heads, num_splits, sp, d4, lane, kAttnNegInf, 0.0f, float4(0.0f),
            part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16);
      }
      if (n_r >= 4) {
        attn_decode_finish_row<kKvBits, kDirectOut>(
            row0 + 3, h, n_q_heads, num_splits, sp, d4, lane, kAttnNegInf, 0.0f, float4(0.0f),
            part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16);
      }
      continue;
    }

    const ulong rh0 = ulong(row0 + 0) * ulong(n_q_heads) + ulong(h);
    const ulong rh1 = ulong(row0 + 1) * ulong(n_q_heads) + ulong(h);
    const ulong rh2 = ulong(row0 + 2) * ulong(n_q_heads) + ulong(h);
    const ulong rh3 = ulong(row0 + 3) * ulong(n_q_heads) + ulong(h);

    const float4 q0 = *reinterpret_cast<device const float4*>(q_in + rh0 * 128ul + ulong(d4));
    const float4 q1 = *reinterpret_cast<device const float4*>(q_in + rh1 * 128ul + ulong(d4));
    const float4 q2 = (n_r >= 3) ? *reinterpret_cast<device const float4*>(q_in + rh2 * 128ul + ulong(d4)) : float4(0.0f);
    const float4 q3 = (n_r >= 4) ? *reinterpret_cast<device const float4*>(q_in + rh3 * 128ul + ulong(d4)) : float4(0.0f);

    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    float m0 = kAttnNegInf, m1 = kAttnNegInf, m2 = kAttnNegInf, m3 = kAttnNegInf;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

    float rb_far0 = 0.0f, rb_far1 = 0.0f, rb_far2 = 0.0f, rb_far3 = 0.0f;
    if (clamp_far_rel_bias && rel_extent > 0) {
      rb_far0 = attn_eval_rel_bias(row0 + 0, h, n_q_heads, rel_extent, d_rel, rel_extent, true,
                                   rel_bias_preproj, r_clipped, rel_bias_w) * kAttnLog2E;
      rb_far1 = attn_eval_rel_bias(row0 + 1, h, n_q_heads, rel_extent, d_rel, rel_extent, true,
                                   rel_bias_preproj, r_clipped, rel_bias_w) * kAttnLog2E;
      if (n_r >= 3) {
        rb_far2 = attn_eval_rel_bias(row0 + 2, h, n_q_heads, rel_extent, d_rel, rel_extent, true,
                                     rel_bias_preproj, r_clipped, rel_bias_w) * kAttnLog2E;
      }
      if (n_r >= 4) {
        rb_far3 = attn_eval_rel_bias(row0 + 3, h, n_q_heads, rel_extent, d_rel, rel_extent, true,
                                     rel_bias_preproj, r_clipped, rel_bias_w) * kAttnLog2E;
      }
    }

    const ulong rb_base0 = (rel_bias_preproj != nullptr && rel_extent > 0) ? (rh0 * ulong(rel_extent)) : 0ul;
    const ulong rb_base1 = (rel_bias_preproj != nullptr && rel_extent > 0) ? (rh1 * ulong(rel_extent)) : 0ul;
    const ulong rb_base2 = (rel_bias_preproj != nullptr && rel_extent > 0 && n_r >= 3) ? (rh2 * ulong(rel_extent)) : 0ul;
    const ulong rb_base3 = (rel_bias_preproj != nullptr && rel_extent > 0 && n_r >= 4) ? (rh3 * ulong(rel_extent)) : 0ul;

    const int qks0 = is_global ? 0 : max(0, qpos0 - swa_window + 1);
    const int qks1 = is_global ? 0 : max(0, qpos1 - swa_window + 1);
    const int qks2 = is_global ? 0 : max(0, qpos2 - swa_window + 1);
    const int qks3 = is_global ? 0 : max(0, qpos3 - swa_window + 1);
    const int swa_last_kstart = qks3;

    const int first_pg = chunk_start / page_tokens;
    const int last_pg = (chunk_end - 1) / page_tokens;

    for (int pg = first_pg; pg <= last_pg; ++pg) {
      const int page_k0 = pg * page_tokens;
      const int w_lo = max(0, chunk_start - page_k0);
      const int w_hi = min(page_tokens, chunk_end - page_k0);
      int phys;
      if (is_global) {
        phys = page_table[pt_base + ulong(pg)];
      } else if (fast_pow2) {
        phys = page_table[pt_base + ulong((page_k0 & swa_mask) >> 6)];
      } else {
        phys = page_table[pt_base + ulong((page_k0 % swa_ring_tokens) / page_tokens)];
      }
      if (phys < 0) continue;

      const bool far_unmasked_page =
          ((page_k0 + w_lo) >= swa_last_kstart) &&
          ((page_k0 + w_hi - 1) <= (qpos0 - rel_extent));
      const bool interior_unmasked_page =
          !far_unmasked_page && (rel_bias_preproj != nullptr) && (rel_extent > 0) &&
          ((page_k0 + w_lo) >= swa_last_kstart) && ((page_k0 + w_hi - 1) <= qpos0);

      ulong head_idx =
          (ulong(phys) * ulong(page_tokens) + ulong(w_lo)) * ulong(n_kv_heads) + ulong(kv_h);

      if (far_unmasked_page) {
        int within = w_lo;
        for (; within + 3 < w_hi; within += 4, head_idx += 4ul * head_stride) {
          const ulong i0 = head_idx;
          const ulong i1 = head_idx + head_stride;
          const ulong i2 = head_idx + 2ul * head_stride;
          const ulong i3 = head_idx + 3ul * head_stride;
          const half4 k0 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i0, d4, int(lane));
          const half4 k1 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i1, d4, int(lane));
          const half4 k2 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i2, d4, int(lane));
          const half4 k3 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i3, d4, int(lane));
          const float sk0 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i0]) * scale_log2e);
          const float sk1 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i1]) * scale_log2e);
          const float sk2 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i2]) * scale_log2e);
          const float sk3 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i3]) * scale_log2e);
          const half4 v0 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i0, d4, int(lane));
          const half4 v1 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i1, d4, int(lane));
          const half4 v2 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i2, d4, int(lane));
          const half4 v3 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i3, d4, int(lane));
          const float sv0 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i0]);
          const float sv1 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i1]);
          const float sv2 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i2]);
          const float sv3 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i3]);
          attn_online_step4_kv<kKvBits>(
              fma(simd_sum(attn_dot4_f32_h4(q0, k0)), sk0, rb_far0),
              fma(simd_sum(attn_dot4_f32_h4(q0, k1)), sk1, rb_far0),
              fma(simd_sum(attn_dot4_f32_h4(q0, k2)), sk2, rb_far0),
              fma(simd_sum(attn_dot4_f32_h4(q0, k3)), sk3, rb_far0),
              v0, v1, v2, v3, sv0, sv1, sv2, sv3, m0, l0, o0);
          attn_online_step4_kv<kKvBits>(
              fma(simd_sum(attn_dot4_f32_h4(q1, k0)), sk0, rb_far1),
              fma(simd_sum(attn_dot4_f32_h4(q1, k1)), sk1, rb_far1),
              fma(simd_sum(attn_dot4_f32_h4(q1, k2)), sk2, rb_far1),
              fma(simd_sum(attn_dot4_f32_h4(q1, k3)), sk3, rb_far1),
              v0, v1, v2, v3, sv0, sv1, sv2, sv3, m1, l1, o1);
          if (n_r >= 3) {
            attn_online_step4_kv<kKvBits>(
                fma(simd_sum(attn_dot4_f32_h4(q2, k0)), sk0, rb_far2),
                fma(simd_sum(attn_dot4_f32_h4(q2, k1)), sk1, rb_far2),
                fma(simd_sum(attn_dot4_f32_h4(q2, k2)), sk2, rb_far2),
                fma(simd_sum(attn_dot4_f32_h4(q2, k3)), sk3, rb_far2),
                v0, v1, v2, v3, sv0, sv1, sv2, sv3, m2, l2, o2);
          }
          if (n_r >= 4) {
            attn_online_step4_kv<kKvBits>(
                fma(simd_sum(attn_dot4_f32_h4(q3, k0)), sk0, rb_far3),
                fma(simd_sum(attn_dot4_f32_h4(q3, k1)), sk1, rb_far3),
                fma(simd_sum(attn_dot4_f32_h4(q3, k2)), sk2, rb_far3),
                fma(simd_sum(attn_dot4_f32_h4(q3, k3)), sk3, rb_far3),
                v0, v1, v2, v3, sv0, sv1, sv2, sv3, m3, l3, o3);
          }
        }
        for (; within < w_hi; ++within, head_idx += head_stride) {
          float4 kf; half4 vh; float sc_k, sc_v;
          attn_load_kv_token<kKvBits>(
              pool_k_u16, pool_v_u16, pool_k_u8, pool_v_u8, scale_k, scale_v,
              head_idx, d4, int(lane), kf, vh, sc_k, sc_v);
          const float ks = sc_k * scale_log2e;
          {
            const float d = fma(q0.x, kf.x, fma(q0.y, kf.y, fma(q0.z, kf.z, q0.w * kf.w)));
            attn_online_step_kv<kKvBits>(fma(simd_sum(d), ks, rb_far0), vh, sc_v, m0, l0, o0);
          }
          {
            const float d = fma(q1.x, kf.x, fma(q1.y, kf.y, fma(q1.z, kf.z, q1.w * kf.w)));
            attn_online_step_kv<kKvBits>(fma(simd_sum(d), ks, rb_far1), vh, sc_v, m1, l1, o1);
          }
          if (n_r >= 3) {
            const float d = fma(q2.x, kf.x, fma(q2.y, kf.y, fma(q2.z, kf.z, q2.w * kf.w)));
            attn_online_step_kv<kKvBits>(fma(simd_sum(d), ks, rb_far2), vh, sc_v, m2, l2, o2);
          }
          if (n_r >= 4) {
            const float d = fma(q3.x, kf.x, fma(q3.y, kf.y, fma(q3.z, kf.z, q3.w * kf.w)));
            attn_online_step_kv<kKvBits>(fma(simd_sum(d), ks, rb_far3), vh, sc_v, m3, l3, o3);
          }
        }
      } else if (interior_unmasked_page) {
        for (int t0 = w_lo; t0 < w_hi; t0 += 32) {
          const int nt = min(32, w_hi - t0);
          const int kp_lane = page_k0 + t0 + int(lane);
          float rbl0 = 0.0f, rbl1 = 0.0f, rbl2 = 0.0f, rbl3 = 0.0f;
          if (int(lane) < nt) {
            const int d0 = qpos0 - kp_lane;
            if (d0 >= 0 && (d0 < rel_extent || clamp_far_rel_bias)) {
              rbl0 = rel_bias_preproj[rb_base0 + ulong(min(d0, rel_extent - 1))] * kAttnLog2E;
            }
            const int d1 = qpos1 - kp_lane;
            if (d1 >= 0 && (d1 < rel_extent || clamp_far_rel_bias)) {
              rbl1 = rel_bias_preproj[rb_base1 + ulong(min(d1, rel_extent - 1))] * kAttnLog2E;
            }
            if (n_r >= 3) {
              const int d2 = qpos2 - kp_lane;
              if (d2 >= 0 && (d2 < rel_extent || clamp_far_rel_bias)) {
                rbl2 = rel_bias_preproj[rb_base2 + ulong(min(d2, rel_extent - 1))] * kAttnLog2E;
              }
            }
            if (n_r >= 4) {
              const int d3 = qpos3 - kp_lane;
              if (d3 >= 0 && (d3 < rel_extent || clamp_far_rel_bias)) {
                rbl3 = rel_bias_preproj[rb_base3 + ulong(min(d3, rel_extent - 1))] * kAttnLog2E;
              }
            }
          }
          int t = 0;
          for (; t + 3 < nt; t += 4, head_idx += 4ul * head_stride) {
            const ulong i0 = head_idx;
            const ulong i1 = head_idx + head_stride;
            const ulong i2 = head_idx + 2ul * head_stride;
            const ulong i3 = head_idx + 3ul * head_stride;
            const half4 k0 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i0, d4, int(lane));
            const half4 k1 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i1, d4, int(lane));
            const half4 k2 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i2, d4, int(lane));
            const half4 k3 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i3, d4, int(lane));
            const float sk0 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i0]) * scale_log2e);
            const float sk1 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i1]) * scale_log2e);
            const float sk2 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i2]) * scale_log2e);
            const float sk3 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i3]) * scale_log2e);
            const half4 v0 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i0, d4, int(lane));
            const half4 v1 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i1, d4, int(lane));
            const half4 v2 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i2, d4, int(lane));
            const half4 v3 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i3, d4, int(lane));
            const float sv0 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i0]);
            const float sv1 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i1]);
            const float sv2 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i2]);
            const float sv3 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i3]);
            attn_online_step4_kv<kKvBits>(
                fma(simd_sum(attn_dot4_f32_h4(q0, k0)), sk0, simd_shuffle(rbl0, ushort(t + 0))),
                fma(simd_sum(attn_dot4_f32_h4(q0, k1)), sk1, simd_shuffle(rbl0, ushort(t + 1))),
                fma(simd_sum(attn_dot4_f32_h4(q0, k2)), sk2, simd_shuffle(rbl0, ushort(t + 2))),
                fma(simd_sum(attn_dot4_f32_h4(q0, k3)), sk3, simd_shuffle(rbl0, ushort(t + 3))),
                v0, v1, v2, v3, sv0, sv1, sv2, sv3, m0, l0, o0);
            attn_online_step4_kv<kKvBits>(
                fma(simd_sum(attn_dot4_f32_h4(q1, k0)), sk0, simd_shuffle(rbl1, ushort(t + 0))),
                fma(simd_sum(attn_dot4_f32_h4(q1, k1)), sk1, simd_shuffle(rbl1, ushort(t + 1))),
                fma(simd_sum(attn_dot4_f32_h4(q1, k2)), sk2, simd_shuffle(rbl1, ushort(t + 2))),
                fma(simd_sum(attn_dot4_f32_h4(q1, k3)), sk3, simd_shuffle(rbl1, ushort(t + 3))),
                v0, v1, v2, v3, sv0, sv1, sv2, sv3, m1, l1, o1);
            if (n_r >= 3) {
              attn_online_step4_kv<kKvBits>(
                  fma(simd_sum(attn_dot4_f32_h4(q2, k0)), sk0, simd_shuffle(rbl2, ushort(t + 0))),
                  fma(simd_sum(attn_dot4_f32_h4(q2, k1)), sk1, simd_shuffle(rbl2, ushort(t + 1))),
                  fma(simd_sum(attn_dot4_f32_h4(q2, k2)), sk2, simd_shuffle(rbl2, ushort(t + 2))),
                  fma(simd_sum(attn_dot4_f32_h4(q2, k3)), sk3, simd_shuffle(rbl2, ushort(t + 3))),
                  v0, v1, v2, v3, sv0, sv1, sv2, sv3, m2, l2, o2);
            }
            if (n_r >= 4) {
              attn_online_step4_kv<kKvBits>(
                  fma(simd_sum(attn_dot4_f32_h4(q3, k0)), sk0, simd_shuffle(rbl3, ushort(t + 0))),
                  fma(simd_sum(attn_dot4_f32_h4(q3, k1)), sk1, simd_shuffle(rbl3, ushort(t + 1))),
                  fma(simd_sum(attn_dot4_f32_h4(q3, k2)), sk2, simd_shuffle(rbl3, ushort(t + 2))),
                  fma(simd_sum(attn_dot4_f32_h4(q3, k3)), sk3, simd_shuffle(rbl3, ushort(t + 3))),
                  v0, v1, v2, v3, sv0, sv1, sv2, sv3, m3, l3, o3);
            }
          }
          for (; t < nt; ++t, head_idx += head_stride) {
            float4 kf; half4 vh; float sc_k, sc_v;
            attn_load_kv_token<kKvBits>(
                pool_k_u16, pool_v_u16, pool_k_u8, pool_v_u8, scale_k, scale_v,
                head_idx, d4, int(lane), kf, vh, sc_k, sc_v);
            const float ks = sc_k * scale_log2e;
            {
              const float d = fma(q0.x, kf.x, fma(q0.y, kf.y, fma(q0.z, kf.z, q0.w * kf.w)));
              attn_online_step_kv<kKvBits>(fma(simd_sum(d), ks, simd_shuffle(rbl0, ushort(t))), vh, sc_v, m0, l0, o0);
            }
            {
              const float d = fma(q1.x, kf.x, fma(q1.y, kf.y, fma(q1.z, kf.z, q1.w * kf.w)));
              attn_online_step_kv<kKvBits>(fma(simd_sum(d), ks, simd_shuffle(rbl1, ushort(t))), vh, sc_v, m1, l1, o1);
            }
            if (n_r >= 3) {
              const float d = fma(q2.x, kf.x, fma(q2.y, kf.y, fma(q2.z, kf.z, q2.w * kf.w)));
              attn_online_step_kv<kKvBits>(fma(simd_sum(d), ks, simd_shuffle(rbl2, ushort(t))), vh, sc_v, m2, l2, o2);
            }
            if (n_r >= 4) {
              const float d = fma(q3.x, kf.x, fma(q3.y, kf.y, fma(q3.z, kf.z, q3.w * kf.w)));
              attn_online_step_kv<kKvBits>(fma(simd_sum(d), ks, simd_shuffle(rbl3, ushort(t))), vh, sc_v, m3, l3, o3);
            }
          }
        }
      } else {
        for (int within = w_lo; within < w_hi; ++within, head_idx += head_stride) {
          const int kp = page_k0 + within;
          float4 kf; half4 vh; float sc_k, sc_v;
          attn_load_kv_token<kKvBits>(
              pool_k_u16, pool_v_u16, pool_k_u8, pool_v_u8, scale_k, scale_v,
              head_idx, d4, int(lane), kf, vh, sc_k, sc_v);
          const float ks = sc_k * scale_log2e;
          if (kp >= qks0 && kp <= qpos0) {
            const float d = fma(q0.x, kf.x, fma(q0.y, kf.y, fma(q0.z, kf.z, q0.w * kf.w)));
            const float rb = attn_eval_rel_bias(
                row0 + 0, h, n_q_heads, qpos0 - kp, d_rel, rel_extent, clamp_far_rel_bias,
                rel_bias_preproj, r_clipped, rel_bias_w);
            attn_online_step_kv<kKvBits>(fma(simd_sum(d), ks, rb * kAttnLog2E), vh, sc_v, m0, l0, o0);
          }
          if (kp >= qks1 && kp <= qpos1) {
            const float d = fma(q1.x, kf.x, fma(q1.y, kf.y, fma(q1.z, kf.z, q1.w * kf.w)));
            const float rb = attn_eval_rel_bias(
                row0 + 1, h, n_q_heads, qpos1 - kp, d_rel, rel_extent, clamp_far_rel_bias,
                rel_bias_preproj, r_clipped, rel_bias_w);
            attn_online_step_kv<kKvBits>(fma(simd_sum(d), ks, rb * kAttnLog2E), vh, sc_v, m1, l1, o1);
          }
          if (n_r >= 3 && kp >= qks2 && kp <= qpos2) {
            const float d = fma(q2.x, kf.x, fma(q2.y, kf.y, fma(q2.z, kf.z, q2.w * kf.w)));
            const float rb = attn_eval_rel_bias(
                row0 + 2, h, n_q_heads, qpos2 - kp, d_rel, rel_extent, clamp_far_rel_bias,
                rel_bias_preproj, r_clipped, rel_bias_w);
            attn_online_step_kv<kKvBits>(fma(simd_sum(d), ks, rb * kAttnLog2E), vh, sc_v, m2, l2, o2);
          }
          if (n_r >= 4 && kp >= qks3 && kp <= qpos3) {
            const float d = fma(q3.x, kf.x, fma(q3.y, kf.y, fma(q3.z, kf.z, q3.w * kf.w)));
            const float rb = attn_eval_rel_bias(
                row0 + 3, h, n_q_heads, qpos3 - kp, d_rel, rel_extent, clamp_far_rel_bias,
                rel_bias_preproj, r_clipped, rel_bias_w);
            attn_online_step_kv<kKvBits>(fma(simd_sum(d), ks, rb * kAttnLog2E), vh, sc_v, m3, l3, o3);
          }
        }
      }
    }

    attn_decode_finish_row<kKvBits, kDirectOut>(
        row0 + 0, h, n_q_heads, num_splits, sp, d4, lane, m0, l0, o0,
        part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16);
    attn_decode_finish_row<kKvBits, kDirectOut>(
        row0 + 1, h, n_q_heads, num_splits, sp, d4, lane, m1, l1, o1,
        part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16);
    if (n_r >= 3) {
      attn_decode_finish_row<kKvBits, kDirectOut>(
          row0 + 2, h, n_q_heads, num_splits, sp, d4, lane, m2, l2, o2,
          part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16);
    }
    if (n_r >= 4) {
      attn_decode_finish_row<kKvBits, kDirectOut>(
          row0 + 3, h, n_q_heads, num_splits, sp, d4, lane, m3, l3, o3,
          part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16);
    }
  }
}

// Pure 2-row scalar-register specialization (dl=1 / n_rows==2 fast path: half the registers
// of 4-row and zero n_r>=3/4 branches inside the KV loop!).
template <int kKvBits, bool kDirectOut>
inline void attn_decode_gqa_2row(
    int                  row0,
    int                  qpos0,
    int                  qpos1,
    int                  slot,
    int                  kv_h,
    int                  h,
    int                  sp,
    device const float*  q_in,
    device const int*    page_table,
    int                  max_pages_per_slot,
    device const ushort* pool_k_u16,
    device const ushort* pool_v_u16,
    device const uchar*  pool_k_u8,
    device const uchar*  pool_v_u8,
    device const ushort* scale_k,
    device const ushort* scale_v,
    device const float*  rel_bias_preproj,
    device const float*  r_clipped,
    device const float*  rel_bias_w,
    device float*        part_m,
    device float*        part_l,
    device float*        part_o,
    device const float*  sink_logits,
    device const float*  gate_in,
    device float*        direct_out,
    device ushort*       direct_out_bf16,
    int                  n_q_heads,
    int                  n_kv_heads,
    int                  page_tokens,
    int                  swa_window,
    int                  swa_ring_tokens,
    int                  num_splits,
    int                  d_rel,
    int                  rel_extent,
    bool                 clamp_far_rel_bias,
    uint                 lane) {
  const bool is_global = (swa_ring_tokens <= 0);
  const int d4 = int(lane << 2u);
  const int k_start = is_global ? 0 : max(0, qpos0 - swa_window + 1);
  const int k_end = qpos1 + 1;
  const int k_span = max(0, k_end - k_start);

  int chunk_start = k_start + int((long(k_span) * long(sp)) / long(num_splits));
  int chunk_end = k_start + int((long(k_span) * long(sp + 1)) / long(num_splits));
  if (!kDirectOut && page_tokens == 64 && k_span >= num_splits * 64) {
    if (sp > 0) chunk_start = (chunk_start + 63) & ~63;
    if (sp + 1 < num_splits) chunk_end = (chunk_end + 63) & ~63;
    if (chunk_start > k_end) chunk_start = k_end;
    if (chunk_end > k_end) chunk_end = k_end;
  }

  if (chunk_start >= chunk_end) {
    attn_decode_finish_row<kKvBits, kDirectOut>(
        row0 + 0, h, n_q_heads, num_splits, sp, d4, lane, kAttnNegInf, 0.0f, float4(0.0f),
        part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16);
    attn_decode_finish_row<kKvBits, kDirectOut>(
        row0 + 1, h, n_q_heads, num_splits, sp, d4, lane, kAttnNegInf, 0.0f, float4(0.0f),
        part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16);
    return;
  }

  const ulong rh0 = ulong(row0 + 0) * ulong(n_q_heads) + ulong(h);
  const ulong rh1 = ulong(row0 + 1) * ulong(n_q_heads) + ulong(h);
  const float4 q0 = *reinterpret_cast<device const float4*>(q_in + rh0 * 128ul + ulong(d4));
  const float4 q1 = *reinterpret_cast<device const float4*>(q_in + rh1 * 128ul + ulong(d4));
  float4 o0 = float4(0.0f), o1 = float4(0.0f);
  float m0 = kAttnNegInf, m1 = kAttnNegInf;
  float l0 = 0.0f, l1 = 0.0f;
  const float scale_log2e = rsqrt(128.0f) * kAttnLog2E;

  float rb_far0 = 0.0f, rb_far1 = 0.0f;
  if (clamp_far_rel_bias && rel_extent > 0) {
    rb_far0 = attn_eval_rel_bias(row0 + 0, h, n_q_heads, rel_extent, d_rel, rel_extent, true,
                                 rel_bias_preproj, r_clipped, rel_bias_w) * kAttnLog2E;
    rb_far1 = attn_eval_rel_bias(row0 + 1, h, n_q_heads, rel_extent, d_rel, rel_extent, true,
                                 rel_bias_preproj, r_clipped, rel_bias_w) * kAttnLog2E;
  }
  const ulong rb_base0 = (rel_bias_preproj != nullptr && rel_extent > 0) ? (rh0 * ulong(rel_extent)) : 0ul;
  const ulong rb_base1 = (rel_bias_preproj != nullptr && rel_extent > 0) ? (rh1 * ulong(rel_extent)) : 0ul;
  const int qks0 = is_global ? 0 : max(0, qpos0 - swa_window + 1);
  const int qks1 = is_global ? 0 : max(0, qpos1 - swa_window + 1);
  const ulong pt_base = ulong(slot) * ulong(max_pages_per_slot);
  const bool fast_pow2 =
      (page_tokens == 64 && (is_global || (swa_ring_tokens > 0 && (swa_ring_tokens & (swa_ring_tokens - 1)) == 0)));
  const int swa_mask = swa_ring_tokens - 1;
  const ulong head_stride = ulong(n_kv_heads);

  const int first_pg = chunk_start / page_tokens;
  const int last_pg = (chunk_end - 1) / page_tokens;

  for (int pg = first_pg; pg <= last_pg; ++pg) {
    const int page_k0 = pg * page_tokens;
    const int w_lo = max(0, chunk_start - page_k0);
    const int w_hi = min(page_tokens, chunk_end - page_k0);
    int phys;
    if (is_global) {
      phys = page_table[pt_base + ulong(pg)];
    } else if (fast_pow2) {
      phys = page_table[pt_base + ulong((page_k0 & swa_mask) >> 6)];
    } else {
      phys = page_table[pt_base + ulong((page_k0 % swa_ring_tokens) / page_tokens)];
    }
    if (phys < 0) continue;

    const bool far_page =
        ((page_k0 + w_lo) >= qks1) && ((page_k0 + w_hi - 1) <= (qpos0 - rel_extent));
    const bool int_page =
        !far_page && (rel_bias_preproj != nullptr) && (rel_extent > 0) &&
        ((page_k0 + w_lo) >= qks1) && ((page_k0 + w_hi - 1) <= qpos0);
    ulong head_idx =
        (ulong(phys) * ulong(page_tokens) + ulong(w_lo)) * ulong(n_kv_heads) + ulong(kv_h);

    if (far_page) {
      int within = w_lo;
      for (; within + 3 < w_hi; within += 4, head_idx += 4ul * head_stride) {
        const ulong i0 = head_idx;
        const ulong i1 = head_idx + head_stride;
        const ulong i2 = head_idx + 2ul * head_stride;
        const ulong i3 = head_idx + 3ul * head_stride;
        const half4 k0 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i0, d4, int(lane));
        const half4 k1 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i1, d4, int(lane));
        const half4 k2 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i2, d4, int(lane));
        const half4 k3 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i3, d4, int(lane));
        const float sk0 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i0]) * scale_log2e);
        const float sk1 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i1]) * scale_log2e);
        const float sk2 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i2]) * scale_log2e);
        const float sk3 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i3]) * scale_log2e);
        const float s00 = fma(simd_sum(attn_dot4_f32_h4(q0, k0)), sk0, rb_far0);
        const float s01 = fma(simd_sum(attn_dot4_f32_h4(q0, k1)), sk1, rb_far0);
        const float s02 = fma(simd_sum(attn_dot4_f32_h4(q0, k2)), sk2, rb_far0);
        const float s03 = fma(simd_sum(attn_dot4_f32_h4(q0, k3)), sk3, rb_far0);
        const float s10 = fma(simd_sum(attn_dot4_f32_h4(q1, k0)), sk0, rb_far1);
        const float s11 = fma(simd_sum(attn_dot4_f32_h4(q1, k1)), sk1, rb_far1);
        const float s12 = fma(simd_sum(attn_dot4_f32_h4(q1, k2)), sk2, rb_far1);
        const float s13 = fma(simd_sum(attn_dot4_f32_h4(q1, k3)), sk3, rb_far1);
        const half4 v0 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i0, d4, int(lane));
        const half4 v1 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i1, d4, int(lane));
        const half4 v2 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i2, d4, int(lane));
        const half4 v3 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i3, d4, int(lane));
        const float sv0 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i0]);
        const float sv1 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i1]);
        const float sv2 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i2]);
        const float sv3 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i3]);
        attn_online_step4_kv<kKvBits>(s00, s01, s02, s03, v0, v1, v2, v3, sv0, sv1, sv2, sv3, m0, l0, o0);
        attn_online_step4_kv<kKvBits>(s10, s11, s12, s13, v0, v1, v2, v3, sv0, sv1, sv2, sv3, m1, l1, o1);
      }
      for (; within < w_hi; ++within, head_idx += head_stride) {
        float4 kf; half4 vh; float sc_k, sc_v;
        attn_load_kv_token<kKvBits>(
            pool_k_u16, pool_v_u16, pool_k_u8, pool_v_u8, scale_k, scale_v,
            head_idx, d4, int(lane), kf, vh, sc_k, sc_v);
        const float ks = sc_k * scale_log2e;
        const float d0 = fma(q0.x, kf.x, fma(q0.y, kf.y, fma(q0.z, kf.z, q0.w * kf.w)));
        const float d1 = fma(q1.x, kf.x, fma(q1.y, kf.y, fma(q1.z, kf.z, q1.w * kf.w)));
        attn_online_step_kv<kKvBits>(fma(simd_sum(d0), ks, rb_far0), vh, sc_v, m0, l0, o0);
        attn_online_step_kv<kKvBits>(fma(simd_sum(d1), ks, rb_far1), vh, sc_v, m1, l1, o1);
      }
    } else if (int_page) {
      for (int t0 = w_lo; t0 < w_hi; t0 += 32) {
        const int nt = min(32, w_hi - t0);
        const int kp_lane = page_k0 + t0 + int(lane);
        float rbl0 = 0.0f, rbl1 = 0.0f;
        if (int(lane) < nt) {
          const int dist0 = qpos0 - kp_lane;
          if (dist0 >= 0 && (dist0 < rel_extent || clamp_far_rel_bias)) {
            rbl0 = rel_bias_preproj[rb_base0 + ulong(min(dist0, rel_extent - 1))] * kAttnLog2E;
          }
          const int dist1 = qpos1 - kp_lane;
          if (dist1 >= 0 && (dist1 < rel_extent || clamp_far_rel_bias)) {
            rbl1 = rel_bias_preproj[rb_base1 + ulong(min(dist1, rel_extent - 1))] * kAttnLog2E;
          }
        }
        int t = 0;
        for (; t + 3 < nt; t += 4, head_idx += 4ul * head_stride) {
          const ulong i0 = head_idx;
          const ulong i1 = head_idx + head_stride;
          const ulong i2 = head_idx + 2ul * head_stride;
          const ulong i3 = head_idx + 3ul * head_stride;
          const half4 k0 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i0, d4, int(lane));
          const half4 k1 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i1, d4, int(lane));
          const half4 k2 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i2, d4, int(lane));
          const half4 k3 = attn_load_kv_half4<kKvBits>(pool_k_u16, pool_k_u8, i3, d4, int(lane));
          const float sk0 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i0]) * scale_log2e);
          const float sk1 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i1]) * scale_log2e);
          const float sk2 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i2]) * scale_log2e);
          const float sk3 = (kKvBits == 16) ? scale_log2e : (f16_to_f32(scale_k[i3]) * scale_log2e);
          const float s00 = fma(simd_sum(attn_dot4_f32_h4(q0, k0)), sk0, simd_shuffle(rbl0, ushort(t + 0)));
          const float s01 = fma(simd_sum(attn_dot4_f32_h4(q0, k1)), sk1, simd_shuffle(rbl0, ushort(t + 1)));
          const float s02 = fma(simd_sum(attn_dot4_f32_h4(q0, k2)), sk2, simd_shuffle(rbl0, ushort(t + 2)));
          const float s03 = fma(simd_sum(attn_dot4_f32_h4(q0, k3)), sk3, simd_shuffle(rbl0, ushort(t + 3)));
          const float s10 = fma(simd_sum(attn_dot4_f32_h4(q1, k0)), sk0, simd_shuffle(rbl1, ushort(t + 0)));
          const float s11 = fma(simd_sum(attn_dot4_f32_h4(q1, k1)), sk1, simd_shuffle(rbl1, ushort(t + 1)));
          const float s12 = fma(simd_sum(attn_dot4_f32_h4(q1, k2)), sk2, simd_shuffle(rbl1, ushort(t + 2)));
          const float s13 = fma(simd_sum(attn_dot4_f32_h4(q1, k3)), sk3, simd_shuffle(rbl1, ushort(t + 3)));
          const half4 v0 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i0, d4, int(lane));
          const half4 v1 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i1, d4, int(lane));
          const half4 v2 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i2, d4, int(lane));
          const half4 v3 = attn_load_kv_half4<kKvBits>(pool_v_u16, pool_v_u8, i3, d4, int(lane));
          const float sv0 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i0]);
          const float sv1 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i1]);
          const float sv2 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i2]);
          const float sv3 = (kKvBits == 16) ? 1.0f : f16_to_f32(scale_v[i3]);
          attn_online_step4_kv<kKvBits>(s00, s01, s02, s03, v0, v1, v2, v3, sv0, sv1, sv2, sv3, m0, l0, o0);
          attn_online_step4_kv<kKvBits>(s10, s11, s12, s13, v0, v1, v2, v3, sv0, sv1, sv2, sv3, m1, l1, o1);
        }
        for (; t < nt; ++t, head_idx += head_stride) {
          float4 kf; half4 vh; float sc_k, sc_v;
          attn_load_kv_token<kKvBits>(
              pool_k_u16, pool_v_u16, pool_k_u8, pool_v_u8, scale_k, scale_v,
              head_idx, d4, int(lane), kf, vh, sc_k, sc_v);
          const float ks = sc_k * scale_log2e;
          const float d0 = fma(q0.x, kf.x, fma(q0.y, kf.y, fma(q0.z, kf.z, q0.w * kf.w)));
          const float d1 = fma(q1.x, kf.x, fma(q1.y, kf.y, fma(q1.z, kf.z, q1.w * kf.w)));
          attn_online_step_kv<kKvBits>(fma(simd_sum(d0), ks, simd_shuffle(rbl0, ushort(t))), vh, sc_v, m0, l0, o0);
          attn_online_step_kv<kKvBits>(fma(simd_sum(d1), ks, simd_shuffle(rbl1, ushort(t))), vh, sc_v, m1, l1, o1);
        }
      }
    } else {
      for (int within = w_lo; within < w_hi; ++within, head_idx += head_stride) {
        const int kp = page_k0 + within;
        float4 kf; half4 vh; float sc_k, sc_v;
        attn_load_kv_token<kKvBits>(
            pool_k_u16, pool_v_u16, pool_k_u8, pool_v_u8, scale_k, scale_v,
            head_idx, d4, int(lane), kf, vh, sc_k, sc_v);
        const float ks = sc_k * scale_log2e;
        if (kp >= qks0 && kp <= qpos0) {
          const float d0 = fma(q0.x, kf.x, fma(q0.y, kf.y, fma(q0.z, kf.z, q0.w * kf.w)));
          const float rb = attn_eval_rel_bias(
              row0 + 0, h, n_q_heads, qpos0 - kp, d_rel, rel_extent, clamp_far_rel_bias,
              rel_bias_preproj, r_clipped, rel_bias_w);
          attn_online_step_kv<kKvBits>(fma(simd_sum(d0), ks, rb * kAttnLog2E), vh, sc_v, m0, l0, o0);
        }
        if (kp >= qks1 && kp <= qpos1) {
          const float d1 = fma(q1.x, kf.x, fma(q1.y, kf.y, fma(q1.z, kf.z, q1.w * kf.w)));
          const float rb = attn_eval_rel_bias(
              row0 + 1, h, n_q_heads, qpos1 - kp, d_rel, rel_extent, clamp_far_rel_bias,
              rel_bias_preproj, r_clipped, rel_bias_w);
          attn_online_step_kv<kKvBits>(fma(simd_sum(d1), ks, rb * kAttnLog2E), vh, sc_v, m1, l1, o1);
        }
      }
    }
  }

  attn_decode_finish_row<kKvBits, kDirectOut>(
      row0 + 0, h, n_q_heads, num_splits, sp, d4, lane, m0, l0, o0,
      part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16);
  attn_decode_finish_row<kKvBits, kDirectOut>(
      row0 + 1, h, n_q_heads, num_splits, sp, d4, lane, m1, l1, o1,
      part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16);
}

template <int kKvBits, bool kDirectOut>
inline void attn_decode_gqa_core(
    device const MetalQrkvRowMeta*       rows,
    device const MetalShortConvSpanDesc* spans,
    int                                  n_spans,
    device const float*                  q_in,
    device const int*                    page_table,
    int                                  max_pages_per_slot,
    device const ushort*                 pool_k_u16,
    device const ushort*                 pool_v_u16,
    device const uchar*                  pool_k_u8,
    device const uchar*                  pool_v_u8,
    device const ushort*                 scale_k,
    device const ushort*                 scale_v,
    device const float*                  rel_bias_preproj,
    device const float*                  r_clipped,
    device const float*                  rel_bias_w,
    device float*                        part_m,
    device float*                        part_l,
    device float*                        part_o,
    device const float*                  sink_logits,
    device const float*                  gate_in,
    device float*                        direct_out,
    device ushort*                       direct_out_bf16,
    int                                  n_q_heads,
    int                                  n_kv_heads,
    int                                  page_tokens,
    int                                  swa_window,
    int                                  swa_ring_tokens,
    int                                  num_splits,
    int                                  d_rel,
    int                                  rel_extent,
    bool                                 clamp_far_rel_bias,
    uint3                                tgid,
    uint                                 sg,
    uint                                 lane) {
  const int kv_h = int(tgid.x);
  const int sp_idx = int(tgid.y);
  const int sp = kDirectOut ? 0 : int(tgid.z);
  if (kv_h >= n_kv_heads || sp_idx >= n_spans || sp >= num_splits || n_kv_heads <= 0) return;

  const int gqa_ratio = n_q_heads / n_kv_heads;
  const int g = int(sg);
  const int h = kv_h * gqa_ratio + g;
  if (g >= gqa_ratio || h >= n_q_heads) return;

  const MetalShortConvSpanDesc span = spans[sp_idx];
  if (span.n_rows <= 0) return;

  if (span.n_rows == 1) {
    attn_decode_gqa_1row<kKvBits, kDirectOut>(
        span.row_offset, rows[span.row_offset].pos, span.slot, kv_h, h, sp,
        q_in, page_table, max_pages_per_slot,
        pool_k_u16, pool_v_u16, pool_k_u8, pool_v_u8, scale_k, scale_v,
        rel_bias_preproj, r_clipped, rel_bias_w,
        part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16,
        n_q_heads, n_kv_heads, page_tokens, swa_window, swa_ring_tokens,
        num_splits, d_rel, rel_extent, clamp_far_rel_bias, lane);
  } else if (span.n_rows == 2) {
    attn_decode_gqa_2row<kKvBits, kDirectOut>(
        span.row_offset, rows[span.row_offset].pos, rows[span.row_offset + 1].pos,
        span.slot, kv_h, h, sp, q_in, page_table, max_pages_per_slot,
        pool_k_u16, pool_v_u16, pool_k_u8, pool_v_u8, scale_k, scale_v,
        rel_bias_preproj, r_clipped, rel_bias_w,
        part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16,
        n_q_heads, n_kv_heads, page_tokens, swa_window, swa_ring_tokens,
        num_splits, d_rel, rel_extent, clamp_far_rel_bias, lane);
  } else {
    attn_decode_gqa_multi<kKvBits, kDirectOut>(
        rows, span.row_offset, span.n_rows, span.slot, kv_h, h, sp,
        q_in, page_table, max_pages_per_slot,
        pool_k_u16, pool_v_u16, pool_k_u8, pool_v_u8, scale_k, scale_v,
        rel_bias_preproj, r_clipped, rel_bias_w,
        part_m, part_l, part_o, sink_logits, gate_in, direct_out, direct_out_bf16,
        n_q_heads, n_kv_heads, page_tokens, swa_window, swa_ring_tokens,
        num_splits, d_rel, rel_extent, clamp_far_rel_bias, lane);
  }
}

kernel void k_metal_flash_attn_decode_split_part_f16(
    constant MetalFlashAttnDecodeSplitPartF16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  attn_decode_gqa_core<16, false>(
      a.rows, a.spans, a.n_spans, a.q_in, a.page_table, a.max_pages_per_slot,
      a.pool_k, a.pool_v, nullptr, nullptr, nullptr, nullptr,
      a.rel_bias_preproj, a.r_clipped, a.rel_bias_w,
      a.part_m, a.part_l, a.part_o,
      nullptr, nullptr, nullptr, nullptr,
      a.n_q_heads, a.n_kv_heads, a.page_tokens, a.swa_window, a.swa_ring_tokens,
      a.num_splits, a.d_rel, a.rel_extent, a.clamp_far_rel_bias,
      tgid, sg, lane);
}

kernel void k_metal_flash_attn_decode_split_part_tq4(
    constant MetalFlashAttnDecodeSplitPartTqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  attn_decode_gqa_core<4, false>(
      a.rows, a.spans, a.n_spans, a.q_in, a.page_table, a.max_pages_per_slot,
      nullptr, nullptr, a.pool_k, a.pool_v, a.scale_k, a.scale_v,
      a.rel_bias_preproj, a.r_clipped, a.rel_bias_w,
      a.part_m, a.part_l, a.part_o,
      nullptr, nullptr, nullptr, nullptr,
      a.n_q_heads, a.n_kv_heads, a.page_tokens, a.swa_window, a.swa_ring_tokens,
      a.num_splits, a.d_rel, a.rel_extent, a.clamp_far_rel_bias,
      tgid, sg, lane);
}

kernel void k_metal_flash_attn_decode_split_part_tq8(
    constant MetalFlashAttnDecodeSplitPartTqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  attn_decode_gqa_core<8, false>(
      a.rows, a.spans, a.n_spans, a.q_in, a.page_table, a.max_pages_per_slot,
      nullptr, nullptr, a.pool_k, a.pool_v, a.scale_k, a.scale_v,
      a.rel_bias_preproj, a.r_clipped, a.rel_bias_w,
      a.part_m, a.part_l, a.part_o,
      nullptr, nullptr, nullptr, nullptr,
      a.n_q_heads, a.n_kv_heads, a.page_tokens, a.swa_window, a.swa_ring_tokens,
      a.num_splits, a.d_rel, a.rel_extent, a.clamp_far_rel_bias,
      tgid, sg, lane);
}

kernel void k_metal_flash_attn_decode_direct_f16(
    constant MetalFlashAttnDecodeDirectF16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  attn_decode_gqa_core<16, true>(
      a.rows, a.spans, a.n_spans, a.q_in, a.page_table, a.max_pages_per_slot,
      a.pool_k, a.pool_v, nullptr, nullptr, nullptr, nullptr,
      a.rel_bias_preproj, a.r_clipped, a.rel_bias_w,
      nullptr, nullptr, nullptr,
      a.sink_logits, a.gate_in, a.out, a.out_bf16,
      a.n_q_heads, a.n_kv_heads, a.page_tokens, a.swa_window, a.swa_ring_tokens,
      1, a.d_rel, a.rel_extent, a.clamp_far_rel_bias,
      tgid, sg, lane);
}

kernel void k_metal_flash_attn_decode_direct_tq4(
    constant MetalFlashAttnDecodeDirectTqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  attn_decode_gqa_core<4, true>(
      a.rows, a.spans, a.n_spans, a.q_in, a.page_table, a.max_pages_per_slot,
      nullptr, nullptr, a.pool_k, a.pool_v, a.scale_k, a.scale_v,
      a.rel_bias_preproj, a.r_clipped, a.rel_bias_w,
      nullptr, nullptr, nullptr,
      a.sink_logits, a.gate_in, a.out, a.out_bf16,
      a.n_q_heads, a.n_kv_heads, a.page_tokens, a.swa_window, a.swa_ring_tokens,
      1, a.d_rel, a.rel_extent, a.clamp_far_rel_bias,
      tgid, sg, lane);
}

kernel void k_metal_flash_attn_decode_direct_tq8(
    constant MetalFlashAttnDecodeDirectTqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  attn_decode_gqa_core<8, true>(
      a.rows, a.spans, a.n_spans, a.q_in, a.page_table, a.max_pages_per_slot,
      nullptr, nullptr, a.pool_k, a.pool_v, a.scale_k, a.scale_v,
      a.rel_bias_preproj, a.r_clipped, a.rel_bias_w,
      nullptr, nullptr, nullptr,
      a.sink_logits, a.gate_in, a.out, a.out_bf16,
      a.n_q_heads, a.n_kv_heads, a.page_tokens, a.swa_window, a.swa_ring_tokens,
      1, a.d_rel, a.rel_extent, a.clamp_far_rel_bias,
      tgid, sg, lane);
}

// ---------------------------------------------------------------------------
// 3. Split-KV Online Log-Sum-Exp Reduce (FP16 & FWHT-TQ)
// ---------------------------------------------------------------------------

// Args for k_metal_flash_attn_decode_split_reduce_f16 / _tq.
// Grid: (n_q_heads, n_rows, 1), Block: (32, 1, 1).
struct MetalFlashAttnDecodeSplitReduceArgs {
  device const float* part_m;       // [n_rows, n_q_heads, num_splits]
  device const float* part_l;       // [n_rows, n_q_heads, num_splits]
  device const float* part_o;       // [n_rows, n_q_heads, num_splits, head_dim]
  device const float* sink_logits;  // [n_rows, n_q_heads] (optional)
  device const float* gate_in;      // [n_rows, n_q_heads, head_dim] (optional)
  device float*       out;          // [n_rows, n_q_heads, head_dim] (optional)
  device ushort*      out_bf16;     // [n_rows, n_q_heads, head_dim] (optional)
  int                 n_rows;
  int                 n_q_heads;
  int                 head_dim;
  int                 num_splits;
};

template <bool kIsTq>
inline void attn_decode_split_reduce_core(
    constant MetalFlashAttnDecodeSplitReduceArgs& a,
    uint3 tgid,
    uint  lane) {
  const int h = int(tgid.x);
  const int row = int(tgid.y);
  if (row >= a.n_rows || h >= a.n_q_heads || lane >= 32u || a.head_dim > 128) return;
  if (kIsTq && a.head_dim != 128) return;

  const ulong rh = ulong(row) * ulong(a.n_q_heads) + ulong(h);
  bool has_m = (a.sink_logits != nullptr);
  float m_glob = has_m ? a.sink_logits[rh] : kAttnNegInf;
  for (int sp = 0; sp < a.num_splits; ++sp) {
    const ulong p_idx = rh * ulong(a.num_splits) + ulong(sp);
    if (a.part_l[p_idx] > 0.0f) {
      const float pm = a.part_m[p_idx];
      m_glob = has_m ? max(m_glob, pm) : pm;
      has_m = true;
    }
  }

  float l_glob = (a.sink_logits != nullptr && has_m) ? exp(a.sink_logits[rh] - m_glob) : 0.0f;

  if (a.head_dim == 128) {
    const int d4 = int(lane << 2u);
    float4 o_val = float4(0.0f);
    for (int sp = 0; sp < a.num_splits; ++sp) {
      const ulong p_idx = rh * ulong(a.num_splits) + ulong(sp);
      const float pl = a.part_l[p_idx];
      if (pl <= 0.0f) continue;
      const float sc = exp(a.part_m[p_idx] - m_glob);
      l_glob += pl * sc;
      const float4 po = *reinterpret_cast<device const float4*>(a.part_o + p_idx * 128ul + ulong(d4));
      o_val = fma(po, float4(sc), o_val);
    }
    const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    o_val *= inv_l;
    if (kIsTq) {
      tq_fwht128_simd32(o_val, lane, /*inverse=*/true);
    }
    const ulong qh_off = rh * 128ul + ulong(d4);
    if (a.gate_in != nullptr) {
      const float4 gv = *reinterpret_cast<device const float4*>(a.gate_in + qh_off);
      o_val.x *= attn_sigmoid_f32(gv.x);
      o_val.y *= attn_sigmoid_f32(gv.y);
      o_val.z *= attn_sigmoid_f32(gv.z);
      o_val.w *= attn_sigmoid_f32(gv.w);
    }
    attn_write_f32_bf16_4(a.out, a.out_bf16, qh_off, o_val);
  } else {
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int sp = 0; sp < a.num_splits; ++sp) {
      const ulong p_idx = rh * ulong(a.num_splits) + ulong(sp);
      const float pl = a.part_l[p_idx];
      if (pl <= 0.0f) continue;
      const float sc = exp(a.part_m[p_idx] - m_glob);
      l_glob += pl * sc;
      const ulong po_base = p_idx * ulong(a.head_dim);
      if (int(lane) + 0  < a.head_dim) o0 = fma(a.part_o[po_base + ulong(lane) + 0ul],  sc, o0);
      if (int(lane) + 32 < a.head_dim) o1 = fma(a.part_o[po_base + ulong(lane) + 32ul], sc, o1);
      if (int(lane) + 64 < a.head_dim) o2 = fma(a.part_o[po_base + ulong(lane) + 64ul], sc, o2);
      if (int(lane) + 96 < a.head_dim) o3 = fma(a.part_o[po_base + ulong(lane) + 96ul], sc, o3);
    }
    const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    const ulong qh_off = rh * ulong(a.head_dim);
    float ov[4] = {o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = int(lane) + i * 32;
      if (d < a.head_dim) {
        float val = ov[i];
        if (a.gate_in != nullptr) val *= attn_sigmoid_f32(a.gate_in[qh_off + ulong(d)]);
        if (a.out != nullptr) a.out[qh_off + ulong(d)] = val;
        if (a.out_bf16 != nullptr) a.out_bf16[qh_off + ulong(d)] = f32_to_bf16(val);
      }
    }
  }
}

kernel void k_metal_flash_attn_decode_split_reduce_f16(
    constant MetalFlashAttnDecodeSplitReduceArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  attn_decode_split_reduce_core<false>(a, tgid, lane);
}

kernel void k_metal_flash_attn_decode_split_reduce_tq(
    constant MetalFlashAttnDecodeSplitReduceArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  attn_decode_split_reduce_core<true>(a, tgid, lane);
}

// ---------------------------------------------------------------------------
// 4. Tiled Causal Prefill FlashAttention (simdgroup_half8x8, <= 25 KiB TG Mem)
// ---------------------------------------------------------------------------

// Args for k_metal_flash_attn_prefill_swa_f16 / k_metal_flash_attn_prefill_global_f16.
// Grid: (n_q_heads, (span_rows + 31) / 32, 1), Block: (128, 1, 1).
// Supports any gqa_ratio = n_q_heads / n_kv_heads (Inkwell GQA-6, Vellum GQA-3, etc.).
struct MetalFlashAttnPrefillF16Args {
  device const MetalQrkvRowMeta* rows;
  int                            row_base;
  int                            span_rows;
  device const float*            q_in;
  device const int*              page_table;
  int                            max_pages_per_slot;
  device const ushort*           pool_k;
  device const ushort*           pool_v;
  device const float*            rel_bias_preproj;
  device const float*            sink_logits;
  device const float*            gate_in;
  device float*                  out;
  int                            n_q_heads;
  int                            n_kv_heads;
  int                            head_dim;
  int                            page_tokens;
  int                            swa_window;
  int                            swa_ring_tokens;
  int                            rel_extent;
  bool                           clamp_far_rel_bias;
  device const float*            r_clipped;
  device const float*            rel_bias_w;
  device ushort*                 out_bf16;
};

// Args for k_metal_flash_attn_prefill_global_tq4 / k_metal_flash_attn_prefill_global_tq8.
// Grid: (n_q_heads, (span_rows + 31) / 32, 1), Block: (128, 1, 1).
struct MetalFlashAttnPrefillTqArgs {
  device const MetalQrkvRowMeta* rows;
  int                            row_base;
  int                            span_rows;
  device const float*            q_in;
  device const int*              page_table;
  int                            max_pages_per_slot;
  device const uchar*            pool_k;
  device const uchar*            pool_v;
  device const ushort*           scale_k;
  device const ushort*           scale_v;
  device const float*            rel_bias_preproj;
  device const float*            sink_logits;
  device const float*            gate_in;
  device float*                  out;
  int                            n_q_heads;
  int                            n_kv_heads;
  int                            head_dim;
  int                            page_tokens;
  int                            swa_window;
  int                            swa_ring_tokens;
  int                            rel_extent;
  bool                           clamp_far_rel_bias;
  device const float*            r_clipped;
  device const float*            rel_bias_w;
  device ushort*                 out_bf16;
};

// Threadgroup layout for BQ=32, BK=32, D=128 (4 simdgroups x 8 Q rows each):
//   sQ[32][128]  half  =  8,192 B
//   sKV[32][128] half  =  8,192 B (K staged, then overwritten with V)
//   sS[32][32]   float =  4,096 B (QK^T scores + O rescale/epilogue staging)
//   sP[32][32]   half  =  2,048 B (softmax weights for P@V)
//   sR[32][16]   float =  2,048 B (optional inline d_rel=16 r_clipped cache)
// Total = 24,576 B (24.0 KiB <= 32 KiB Apple Silicon limit).
struct AttnPrefillSmem {
  half  sQ[32][128];
  half  sKV[32][128];
  float sS[32][32];
  half  sP[32][32];
  float sR[32][16];
};

template <bool kIsGlobal, int kKvBits>
inline void attn_prefill_wmma_core(
    device const MetalQrkvRowMeta* rows,
    int                            row_base,
    int                            span_rows,
    device const float*            q_in,
    device const int*              page_table,
    int                            max_pages_per_slot,
    device const ushort*           pool_k_u16,
    device const ushort*           pool_v_u16,
    device const uchar*            pool_k_u8,
    device const uchar*            pool_v_u8,
    device const ushort*           scale_k,
    device const ushort*           scale_v,
    device const float*            rel_bias_preproj,
    device const float*            sink_logits,
    device const float*            gate_in,
    device float*                  out,
    int                            n_q_heads,
    int                            n_kv_heads,
    int                            head_dim,
    int                            page_tokens,
    int                            swa_window,
    int                            swa_ring_tokens,
    int                            rel_extent,
    bool                           clamp_far_rel_bias,
    device const float*            r_clipped,
    device const float*            rel_bias_w,
    device ushort*                 out_bf16,
    threadgroup AttnPrefillSmem&   smem,
    uint3                          tgid,
    uint                           tid,
    uint                           sg,
    uint                           lane) {
  const int h = int(tgid.x);
  const int wg_q = int(tgid.y) * 32;
  if (h >= n_q_heads || wg_q >= span_rows || head_dim != 128 || n_kv_heads <= 0) return;

  const int gqa_ratio = n_q_heads / n_kv_heads;
  const int kv_h = h / gqa_ratio;
  const int wg_rows = min(32, span_rows - wg_q);
  const int sg_q = int(sg) * 8;
  const int sg_rows = max(0, min(8, wg_rows - sg_q));
  const float scale = rsqrt(128.0f);

  const MetalQrkvRowMeta first_meta = rows[row_base + wg_q];
  const MetalQrkvRowMeta last_meta = rows[row_base + wg_q + wg_rows - 1];
  const int k_begin = kIsGlobal ? 0 : max(0, first_meta.pos - swa_window + 1);
  const int k_limit = last_meta.pos + 1;
  const ulong pt_base = ulong(first_meta.slot) * ulong(max_pages_per_slot);
  const bool use_inline_rb =
      (rel_bias_preproj == nullptr && r_clipped != nullptr && rel_bias_w != nullptr && rel_extent > 0);
  const bool fast_pow2 =
      (page_tokens == 64 && (kIsGlobal || (swa_ring_tokens > 0 && (swa_ring_tokens & (swa_ring_tokens - 1)) == 0)));
  const int swa_mask = swa_ring_tokens - 1;

  // Stage 32x128 Q into sQ as FP16 (vectorized half4 TG writes).
  const int d4 = int(lane << 2u);
  #pragma unroll
  for (int qr = 0; qr < 8; ++qr) {
    const int qi = sg_q + qr;
    half4 qh = half4(0.0h);
    if (qi < wg_rows) {
      const int r_abs = row_base + wg_q + qi;
      const ulong qh_off = (ulong(r_abs) * ulong(n_q_heads) + ulong(h)) * 128ul + ulong(d4);
      qh = half4(*reinterpret_cast<device const float4*>(q_in + qh_off));
    }
    *reinterpret_cast<threadgroup half4*>(&smem.sQ[qi][d4]) = qh;
  }

  // Stage inline d_rel=16 r_clipped into sR[32][16] when pre-projected rel_bias is absent.
  if (use_inline_rb) {
    for (int idx = int(tid); idx < 32 * 16; idx += 128) {
      const int qi = idx >> 4;
      const int rk = idx & 15;
      if (qi < wg_rows) {
        const int r_abs = row_base + wg_q + qi;
        const ulong r_off = (ulong(r_abs) * ulong(n_q_heads) + ulong(h)) * 16ul + ulong(rk);
        smem.sR[qi][rk] = r_clipped[r_off];
      } else {
        smem.sR[qi][rk] = 0.0f;
      }
    }
  }

  // Initialize per-row online softmax state & 16 hardware simdgroup_float8x8 O accumulators.
  float m_cur[8];
  float l_cur[8];
  int q_pos_row[8];
  int q_kstart_row[8];
  #pragma unroll
  for (int qr = 0; qr < 8; ++qr) {
    if (qr < sg_rows) {
      const int r_abs = row_base + wg_q + sg_q + qr;
      const int qp = rows[r_abs].pos;
      q_pos_row[qr] = qp;
      q_kstart_row[qr] = kIsGlobal ? 0 : max(0, qp - swa_window + 1);
      if (sink_logits != nullptr) {
        m_cur[qr] = sink_logits[ulong(r_abs) * ulong(n_q_heads) + ulong(h)];
        l_cur[qr] = 1.0f;
      } else {
        m_cur[qr] = kAttnNegInf;
        l_cur[qr] = 0.0f;
      }
    } else {
      q_pos_row[qr] = -1;
      q_kstart_row[qr] = 0;
      m_cur[qr] = kAttnNegInf;
      l_cur[qr] = 0.0f;
    }
  }

  simdgroup_float8x8 o_acc[16];
  #pragma unroll
  for (int db = 0; db < 16; ++db) {
    o_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  bool has_o_accum = false;

  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int kb = k_begin; kb < k_limit; kb += 32) {
    const int kn = min(32, k_limit - kb);

    // 1. Stage 32x128 K tile into sKV as FP16 (vectorized half4 loads & TG stores).
    for (int ki = int(sg); ki < 32; ki += 4) {
      half4 kh = half4(0.0h);
      if (ki < kn) {
        const int kp = kb + ki;
        const int eff = kIsGlobal ? kp : (fast_pow2 ? (kp & swa_mask) : (kp % swa_ring_tokens));
        const int p_idx = fast_pow2 ? (eff >> 6) : (eff / page_tokens);
        const int within = fast_pow2 ? (eff & 63) : (eff % page_tokens);
        const int phys = page_table[pt_base + ulong(p_idx)];
        if (phys >= 0) {
          const ulong head_idx =
              (ulong(phys) * ulong(page_tokens) + ulong(within)) * ulong(n_kv_heads) + ulong(kv_h);
          if (kKvBits == 16) {
            kh = attn_load_f16_4(pool_k_u16, head_idx, d4);
          } else if (kKvBits == 8) {
            const half sc = as_type<half>(scale_k[head_idx]);
            kh = attn_unpack_tq8_4(pool_k_u8, head_idx, int(lane)) * sc;
          } else {
            const half sc = as_type<half>(scale_k[head_idx]);
            kh = attn_unpack_tq4_4(pool_k_u8, head_idx, int(lane)) * sc;
          }
        }
      }
      *reinterpret_cast<threadgroup half4*>(&smem.sKV[ki][d4]) = kh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Compute 8x32 QK^T score tile via hardware simdgroup_half8x8 -> smem.sS[sg*8..][0..31].
    simdgroup_float8x8 s_acc[4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      s_acc[ks] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (int d = 0; d < 128; d += 8) {
      simdgroup_half8x8 q_mat;
      simdgroup_load(q_mat, &smem.sQ[sg_q][d], 128);
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        simdgroup_half8x8 k_mat;
        simdgroup_load(k_mat, &smem.sKV[ks * 8][d], 128, ulong2(0, 0), /*transpose_matrix=*/true);
        simdgroup_multiply_accumulate(s_acc[ks], q_mat, k_mat, s_acc[ks]);
      }
    }
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      simdgroup_store(s_acc[ks], &smem.sS[sg_q][ks * 8], 32);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Causal/SWA mask + RelPos bias + Online Softmax -> smem.sP[sg*8..][0..31].
    float exp_old_row[8];
    bool need_rescale = false;
    const int kp_lane = kb + int(lane);
    #pragma unroll
    for (int qr = 0; qr < 8; ++qr) {
      const int qi = sg_q + qr;
      const bool valid =
          (qr < sg_rows) && (int(lane) < kn) && (kp_lane >= q_kstart_row[qr]) && (kp_lane <= q_pos_row[qr]);
      float score = kAttnNegInf;
      if (valid) {
        float rb = 0.0f;
        const int dist = q_pos_row[qr] - kp_lane;
        if (rel_extent > 0 && dist >= 0 && (dist < rel_extent || clamp_far_rel_bias)) {
          const int eff = min(dist, rel_extent - 1);
          if (rel_bias_preproj != nullptr) {
            const int r_abs = row_base + wg_q + qi;
            rb = rel_bias_preproj[(ulong(r_abs) * ulong(n_q_heads) + ulong(h)) * ulong(rel_extent) +
                                  ulong(eff)];
          } else if (use_inline_rb) {
            device const float* wd = rel_bias_w + ulong(eff) * 16ul;
            const float4 w0 = *reinterpret_cast<device const float4*>(wd + 0);
            const float4 w1 = *reinterpret_cast<device const float4*>(wd + 4);
            const float4 w2 = *reinterpret_cast<device const float4*>(wd + 8);
            const float4 w3 = *reinterpret_cast<device const float4*>(wd + 12);
            const float4 r0 = *reinterpret_cast<threadgroup const float4*>(&smem.sR[qi][0]);
            const float4 r1 = *reinterpret_cast<threadgroup const float4*>(&smem.sR[qi][4]);
            const float4 r2 = *reinterpret_cast<threadgroup const float4*>(&smem.sR[qi][8]);
            const float4 r3 = *reinterpret_cast<threadgroup const float4*>(&smem.sR[qi][12]);
            rb = dot(r0, w0) + dot(r1, w1) + dot(r2, w2) + dot(r3, w3);
          }
        }
        score = fma(smem.sS[qi][lane], scale, rb);
      }

      if (simd_any(valid)) {
        const float row_max = simd_max(score);
        const float m_new = (l_cur[qr] > 0.0f) ? max(m_cur[qr], row_max) : row_max;
        const float exp_old = (l_cur[qr] > 0.0f) ? exp(m_cur[qr] - m_new) : 0.0f;
        const float p = valid ? exp(score - m_new) : 0.0f;
        const float l_tile = simd_sum(p);
        l_cur[qr] = fma(l_cur[qr], exp_old, l_tile);
        m_cur[qr] = m_new;
        exp_old_row[qr] = exp_old;
        if (exp_old != 1.0f) need_rescale = true;
        smem.sP[qi][lane] = half(p);
      } else {
        exp_old_row[qr] = 1.0f;
        smem.sP[qi][lane] = half(0.0h);
      }
    }

    // 4. Rescale existing O accumulators in FP32 via smem.sS[sg*8..][0..31] (100% portable).
    if (has_o_accum && need_rescale) {
      #pragma unroll
      for (int dc = 0; dc < 4; ++dc) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          simdgroup_store(o_acc[dc * 4 + b], &smem.sS[sg_q][b * 8], 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int qr = 0; qr < 8; ++qr) {
          smem.sS[sg_q + qr][lane] *= exp_old_row[qr];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          simdgroup_load(o_acc[dc * 4 + b], &smem.sS[sg_q][b * 8], 32);
        }
      }
    }

    // 5. Stage 32x128 V tile into sKV (overwriting K) after all simdgroups finish QK^T.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ki = int(sg); ki < 32; ki += 4) {
      half4 vh = half4(0.0h);
      if (ki < kn) {
        const int kp = kb + ki;
        const int eff = kIsGlobal ? kp : (fast_pow2 ? (kp & swa_mask) : (kp % swa_ring_tokens));
        const int p_idx = fast_pow2 ? (eff >> 6) : (eff / page_tokens);
        const int within = fast_pow2 ? (eff & 63) : (eff % page_tokens);
        const int phys = page_table[pt_base + ulong(p_idx)];
        if (phys >= 0) {
          const ulong head_idx =
              (ulong(phys) * ulong(page_tokens) + ulong(within)) * ulong(n_kv_heads) + ulong(kv_h);
          if (kKvBits == 16) {
            vh = attn_load_f16_4(pool_v_u16, head_idx, d4);
          } else if (kKvBits == 8) {
            const half sc = as_type<half>(scale_v[head_idx]);
            vh = attn_unpack_tq8_4(pool_v_u8, head_idx, int(lane)) * sc;
          } else {
            const half sc = as_type<half>(scale_v[head_idx]);
            vh = attn_unpack_tq4_4(pool_v_u8, head_idx, int(lane)) * sc;
          }
        }
      }
      *reinterpret_cast<threadgroup half4*>(&smem.sKV[ki][d4]) = vh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. Accumulate O += P @ V via hardware simdgroup_half8x8 -> o_acc[0..15].
    #pragma unroll
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 p_mat;
      simdgroup_load(p_mat, &smem.sP[sg_q][ks], 32);
      #pragma unroll
      for (int db = 0; db < 16; ++db) {
        simdgroup_half8x8 v_mat;
        simdgroup_load(v_mat, &smem.sKV[ks][db * 8], 128);
        simdgroup_multiply_accumulate(o_acc[db], p_mat, v_mat, o_acc[db]);
      }
    }
    has_o_accum = true;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 7. Epilogue: extract O into strided registers o_strided[8][4] (d = lane + dc * 32),
  //    normalize by 1/l, apply 128-dim inverse FWHT (for TQ4/TQ8), sigmoid gate, and write.
  float o_strided[8][4];
  #pragma unroll
  for (int dc = 0; dc < 4; ++dc) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      simdgroup_store(o_acc[dc * 4 + b], &smem.sS[sg_q][b * 8], 32);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int qr = 0; qr < 8; ++qr) {
      o_strided[qr][dc] = smem.sS[sg_q + qr][lane];
    }
  }

  #pragma unroll
  for (int qr = 0; qr < 8; ++qr) {
    if (qr >= sg_rows) break;
    const int r_abs = row_base + wg_q + sg_q + qr;
    const ulong qh_off = (ulong(r_abs) * ulong(n_q_heads) + ulong(h)) * 128ul;
    const float inv_l = (l_cur[qr] > 0.0f) ? (1.0f / l_cur[qr]) : 0.0f;
    float row_o[4] = {
        o_strided[qr][0] * inv_l,
        o_strided[qr][1] * inv_l,
        o_strided[qr][2] * inv_l,
        o_strided[qr][3] * inv_l,
    };
    if (kKvBits != 16) {
      tq_fwht128_simd32_strided(row_o, lane, /*inverse=*/true);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int d = int(lane) + i * 32;
      float val = row_o[i];
      if (gate_in != nullptr) {
        val *= attn_sigmoid_f32(gate_in[qh_off + ulong(d)]);
      }
      if (out_bf16 != nullptr) {
        out_bf16[qh_off + ulong(d)] = f32_to_bf16(val);
      } else if (out != nullptr) {
        out[qh_off + ulong(d)] = val;
      }
    }
  }
}

kernel void k_metal_flash_attn_prefill_swa_f16(
    constant MetalFlashAttnPrefillF16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  threadgroup AttnPrefillSmem smem;
  attn_prefill_wmma_core<false, 16>(
      a.rows, a.row_base, a.span_rows, a.q_in, a.page_table, a.max_pages_per_slot,
      a.pool_k, a.pool_v, nullptr, nullptr, nullptr, nullptr,
      a.rel_bias_preproj, a.sink_logits, a.gate_in, a.out,
      a.n_q_heads, a.n_kv_heads, a.head_dim, a.page_tokens,
      a.swa_window, a.swa_ring_tokens, a.rel_extent, a.clamp_far_rel_bias,
      a.r_clipped, a.rel_bias_w, a.out_bf16,
      smem, tgid, tid, sg, lane);
}

kernel void k_metal_flash_attn_prefill_global_f16(
    constant MetalFlashAttnPrefillF16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  threadgroup AttnPrefillSmem smem;
  attn_prefill_wmma_core<true, 16>(
      a.rows, a.row_base, a.span_rows, a.q_in, a.page_table, a.max_pages_per_slot,
      a.pool_k, a.pool_v, nullptr, nullptr, nullptr, nullptr,
      a.rel_bias_preproj, a.sink_logits, a.gate_in, a.out,
      a.n_q_heads, a.n_kv_heads, a.head_dim, a.page_tokens,
      a.swa_window, a.swa_ring_tokens, a.rel_extent, a.clamp_far_rel_bias,
      a.r_clipped, a.rel_bias_w, a.out_bf16,
      smem, tgid, tid, sg, lane);
}

kernel void k_metal_flash_attn_prefill_global_tq4(
    constant MetalFlashAttnPrefillTqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  threadgroup AttnPrefillSmem smem;
  attn_prefill_wmma_core<true, 4>(
      a.rows, a.row_base, a.span_rows, a.q_in, a.page_table, a.max_pages_per_slot,
      nullptr, nullptr, a.pool_k, a.pool_v, a.scale_k, a.scale_v,
      a.rel_bias_preproj, a.sink_logits, a.gate_in, a.out,
      a.n_q_heads, a.n_kv_heads, a.head_dim, a.page_tokens,
      a.swa_window, a.swa_ring_tokens, a.rel_extent, a.clamp_far_rel_bias,
      a.r_clipped, a.rel_bias_w, a.out_bf16,
      smem, tgid, tid, sg, lane);
}

kernel void k_metal_flash_attn_prefill_global_tq8(
    constant MetalFlashAttnPrefillTqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  threadgroup AttnPrefillSmem smem;
  attn_prefill_wmma_core<true, 8>(
      a.rows, a.row_base, a.span_rows, a.q_in, a.page_table, a.max_pages_per_slot,
      nullptr, nullptr, a.pool_k, a.pool_v, a.scale_k, a.scale_v,
      a.rel_bias_preproj, a.sink_logits, a.gate_in, a.out,
      a.n_q_heads, a.n_kv_heads, a.head_dim, a.page_tokens,
      a.swa_window, a.swa_ring_tokens, a.rel_extent, a.clamp_far_rel_bias,
      a.r_clipped, a.rel_bias_w, a.out_bf16,
      smem, tgid, tid, sg, lane);
}

// ---------------------------------------------------------------------------
// 5. SoloSpec Bidirectional-Block Draft & Tree-Ancestry Verify Attention
//    Zero-spill 32-lane SIMD (head_dim=128 -> 4 float regs/lane), supports
//    FP16 SWA, FP16 Global, TQ4 Global, and TQ8 Global via kKvBits in {16, 4, 8}.
//    Grid: (n_q_heads, n_rows, num_splits), Block: (32, 1, 1).
//    Feeds directly into k_metal_flash_attn_decode_split_reduce_{f16,tq}!
// ---------------------------------------------------------------------------

struct MetalFlashAttnSoloSpecSplitPartF16Args {
  device const MetalSoloSpecAttnRowDesc* rows;
  int                                    n_rows;
  device const float*                    q_in;
  device const int*                      page_table;
  int                                    max_pages_per_slot;
  device const ushort*                   pool_k;
  device const ushort*                   pool_v;
  device const ushort*                   scale_k;
  device const ushort*                   scale_v;
  device const float*                    rel_bias_preproj;
  device const float*                    r_clipped;
  device const float*                    rel_bias_w;
  device float*                          part_m;
  device float*                          part_l;
  device float*                          part_o;
  int                                    n_q_heads;
  int                                    n_kv_heads;
  int                                    page_tokens;
  int                                    swa_window;
  int                                    swa_ring_tokens;
  int                                    num_splits;
  int                                    d_rel;
  int                                    rel_extent;
  bool                                   clamp_far_rel_bias;
};

struct MetalFlashAttnSoloSpecSplitPartTqArgs {
  device const MetalSoloSpecAttnRowDesc* rows;
  int                                    n_rows;
  device const float*                    q_in;
  device const int*                      page_table;
  int                                    max_pages_per_slot;
  device const uchar*                    pool_k;
  device const uchar*                    pool_v;
  device const ushort*                   scale_k;
  device const ushort*                   scale_v;
  device const float*                    rel_bias_preproj;
  device const float*                    r_clipped;
  device const float*                    rel_bias_w;
  device float*                          part_m;
  device float*                          part_l;
  device float*                          part_o;
  int                                    n_q_heads;
  int                                    n_kv_heads;
  int                                    page_tokens;
  int                                    swa_window;
  int                                    swa_ring_tokens;
  int                                    num_splits;
  int                                    d_rel;
  int                                    rel_extent;
  bool                                   clamp_far_rel_bias;
};

template <int kKvBits>
inline void attn_solospec_split_part_core(
    device const MetalSoloSpecAttnRowDesc* rows,
    int                                    n_rows,
    device const float*                    q_in,
    device const int*                      page_table,
    int                                    max_pages_per_slot,
    device const ushort*                   pool_k_u16,
    device const ushort*                   pool_v_u16,
    device const uchar*                    pool_k_u8,
    device const uchar*                    pool_v_u8,
    device const ushort*                   scale_k,
    device const ushort*                   scale_v,
    device const float*                    rel_bias_preproj,
    device const float*                    r_clipped,
    device const float*                    rel_bias_w,
    device float*                          part_m,
    device float*                          part_l,
    device float*                          part_o,
    int                                    n_q_heads,
    int                                    n_kv_heads,
    int                                    page_tokens,
    int                                    swa_window,
    int                                    swa_ring_tokens,
    int                                    num_splits,
    int                                    d_rel,
    int                                    rel_extent,
    bool                                   clamp_far_rel_bias,
    uint3                                  tgid,
    uint                                   lane) {
  const int row = int(tgid.y);
  const int h = int(tgid.x);
  const int sp = int(tgid.z);
  if (row >= n_rows || h >= n_q_heads || sp >= num_splits || lane >= 32u || n_kv_heads <= 0) return;

  const MetalSoloSpecAttnRowDesc meta = rows[row];
  const int gqa_group = n_q_heads / n_kv_heads;
  const int kv_h = h / gqa_group;
  const bool is_global = (swa_ring_tokens <= 0);
  const int k_start = is_global ? 0 : max(0, meta.logical_pos - swa_window + 1);
  const int k_end = meta.block_base_pos + meta.block_len;
  const int k_span = k_end - k_start;

  int chunk_start =
      (k_span > 0) ? (k_start + int((long(k_span) * long(sp)) / long(num_splits))) : 0;
  int chunk_end =
      (k_span > 0) ? (k_start + int((long(k_span) * long(sp + 1)) / long(num_splits))) : 0;
  if (page_tokens == 64 && k_span >= num_splits * 64) {
    if (sp > 0) chunk_start = (chunk_start + 63) & ~63;
    if (sp + 1 < num_splits) chunk_end = (chunk_end + 63) & ~63;
    if (chunk_start > k_end) chunk_start = k_end;
    if (chunk_end > k_end) chunk_end = k_end;
  }

  const ulong rh = ulong(row) * ulong(n_q_heads) + ulong(h);
  const ulong p_idx = rh * ulong(num_splits) + ulong(sp);
  const int d4 = int(lane << 2u);

  if (chunk_start >= chunk_end) {
    if (lane == 0u) {
      part_m[p_idx] = kAttnNegInf;
      part_l[p_idx] = 0.0f;
    }
    *reinterpret_cast<device float4*>(part_o + p_idx * 128ul + ulong(d4)) = float4(0.0f);
    return;
  }

  const float4 q_reg = *reinterpret_cast<device const float4*>(q_in + rh * 128ul + ulong(d4));
  float4 o_reg = float4(0.0f);
  float m_cur = kAttnNegInf;
  float l_cur = 0.0f;
  const float scale = rsqrt(128.0f);
  const ulong pt_base = ulong(meta.slot) * ulong(max_pages_per_slot);
  const bool abs_rel = (meta.flags & 1u) != 0u;

  for (int kp = chunk_start; kp < chunk_end; ++kp) {
    int dist = 0;
    if (kp < meta.block_base_pos) {
      dist = meta.logical_pos - kp;
      if (!is_global && dist >= swa_window) continue;
    } else {
      const int u = kp - meta.block_base_pos;
      if (meta.ancestry_mask != 0u && ((meta.ancestry_mask >> uint(u)) & 1u) == 0u) continue;
      const int k_lpos = rows[meta.row_block_base + u].logical_pos;
      dist = meta.logical_pos - k_lpos;
      if (!is_global && dist >= swa_window) continue;
    }

    const int phys_pos = is_global ? kp : (kp % swa_ring_tokens);
    const int p_idx_tbl = phys_pos / page_tokens;
    const int within = phys_pos % page_tokens;
    const int phys = page_table[pt_base + ulong(p_idx_tbl)];
    if (phys < 0) continue;

    const ulong head_idx =
        (ulong(phys) * ulong(page_tokens) + ulong(within)) * ulong(n_kv_heads) + ulong(kv_h);
    float4 kf;
    half4 vh;
    float sc_k, sc_v;
    attn_load_kv_token<kKvBits>(
        pool_k_u16, pool_v_u16, pool_k_u8, pool_v_u8, scale_k, scale_v,
        head_idx, d4, int(lane), kf, vh, sc_k, sc_v);

    float dot = fma(q_reg.x, kf.x, fma(q_reg.y, kf.y, fma(q_reg.z, kf.z, q_reg.w * kf.w)));
    dot = simd_sum(dot) * sc_k;

    float rb = 0.0f;
    if (dist >= 0) {
      rb = attn_eval_rel_bias(
          row, h, n_q_heads, dist, d_rel, rel_extent, clamp_far_rel_bias,
          rel_bias_preproj, r_clipped, rel_bias_w);
    } else if (abs_rel) {
      rb = attn_eval_rel_bias(
          row, h, n_q_heads, -dist, d_rel, rel_extent, clamp_far_rel_bias,
          rel_bias_preproj, r_clipped, rel_bias_w);
    }
    const float score = fma(dot, scale, rb);
    const float4 vv = (kKvBits == 16) ? float4(vh) : (float4(vh) * sc_v);
    if (l_cur == 0.0f) {
      m_cur = score;
      l_cur = 1.0f;
      o_reg = vv;
    } else if (score > m_cur) {
      const float exp_old = exp(m_cur - score);
      l_cur = fma(l_cur, exp_old, 1.0f);
      o_reg = fma(o_reg, float4(exp_old), vv);
      m_cur = score;
    } else {
      const float exp_cur = exp(score - m_cur);
      l_cur += exp_cur;
      o_reg = fma(float4(exp_cur), vv, o_reg);
    }
  }

  if (lane == 0u) {
    part_m[p_idx] = (l_cur > 0.0f) ? m_cur : kAttnNegInf;
    part_l[p_idx] = l_cur;
  }
  *reinterpret_cast<device float4*>(part_o + p_idx * 128ul + ulong(d4)) = o_reg;
}

kernel void k_metal_flash_attn_solospec_split_part_f16(
    constant MetalFlashAttnSoloSpecSplitPartF16Args& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  attn_solospec_split_part_core<16>(
      a.rows, a.n_rows, a.q_in, a.page_table, a.max_pages_per_slot,
      a.pool_k, a.pool_v, nullptr, nullptr, nullptr, nullptr,
      a.rel_bias_preproj, a.r_clipped, a.rel_bias_w,
      a.part_m, a.part_l, a.part_o,
      a.n_q_heads, a.n_kv_heads, a.page_tokens, a.swa_window, a.swa_ring_tokens,
      a.num_splits, a.d_rel, a.rel_extent, a.clamp_far_rel_bias,
      tgid, lane);
}

kernel void k_metal_flash_attn_solospec_split_part_tq4(
    constant MetalFlashAttnSoloSpecSplitPartTqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  attn_solospec_split_part_core<4>(
      a.rows, a.n_rows, a.q_in, a.page_table, a.max_pages_per_slot,
      nullptr, nullptr, a.pool_k, a.pool_v, a.scale_k, a.scale_v,
      a.rel_bias_preproj, a.r_clipped, a.rel_bias_w,
      a.part_m, a.part_l, a.part_o,
      a.n_q_heads, a.n_kv_heads, a.page_tokens, a.swa_window, a.swa_ring_tokens,
      a.num_splits, a.d_rel, a.rel_extent, a.clamp_far_rel_bias,
      tgid, lane);
}

kernel void k_metal_flash_attn_solospec_split_part_tq8(
    constant MetalFlashAttnSoloSpecSplitPartTqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]) {
  attn_solospec_split_part_core<8>(
      a.rows, a.n_rows, a.q_in, a.page_table, a.max_pages_per_slot,
      nullptr, nullptr, a.pool_k, a.pool_v, a.scale_k, a.scale_v,
      a.rel_bias_preproj, a.r_clipped, a.rel_bias_w,
      a.part_m, a.part_l, a.part_o,
      a.n_q_heads, a.n_kv_heads, a.page_tokens, a.swa_window, a.swa_ring_tokens,
      a.num_splits, a.d_rel, a.rel_extent, a.clamp_far_rel_bias,
      tgid, lane);
}
