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

constant float kAttnLog2E     = 1.4426950408889634074f;
constant float kAttnLn2       = 0.6931471805599453094f;
constant float kAttnNegInf    = -1e30f;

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

inline half4 attn_load_f16_4(device const ushort* pool, ulong head_idx, int d4) {
  device const half* hp = reinterpret_cast<device const half*>(pool + head_idx * 128ul + ulong(d4));
  return half4(hp[0], hp[1], hp[2], hp[3]);
}

inline half4 attn_unpack_tq4_4(
    device const uchar* pool,
    ulong head_idx,
    int lane,
    const threadgroup half* s_tq4) {
  const ushort pk =
      *reinterpret_cast<device const ushort*>(pool + head_idx * 64ul + ulong(lane * 2));
  return half4(
      s_tq4[pk & 15u],
      s_tq4[(pk >> 4u) & 15u],
      s_tq4[(pk >> 8u) & 15u],
      s_tq4[(pk >> 12u) & 15u]);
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

inline void attn_online_step(
    float score,
    float4 vv_scaled,
    thread float& m_cur,
    thread float& l_cur,
    thread float4& o_reg) {
  if (l_cur == 0.0f) {
    m_cur = score;
    l_cur = 1.0f;
    o_reg = vv_scaled;
  } else if (score > m_cur) {
    const float exp_old = exp2(m_cur - score);
    l_cur = fma(l_cur, exp_old, 1.0f);
    o_reg = fma(o_reg, float4(exp_old), vv_scaled);
    m_cur = score;
  } else {
    const float w = exp2(score - m_cur);
    l_cur += w;
    o_reg = fma(float4(w), vv_scaled, o_reg);
  }
}

inline void attn_online_step_scaled_v(
    float score,
    half4 v_raw,
    float sc_v,
    thread float& m_cur,
    thread float& l_cur,
    thread float4& o_reg) {
  const float4 vf = float4(v_raw);
  if (l_cur == 0.0f) {
    m_cur = score;
    l_cur = 1.0f;
    o_reg = vf * sc_v;
  } else if (score > m_cur) {
    const float exp_old = exp2(m_cur - score);
    l_cur = fma(l_cur, exp_old, 1.0f);
    o_reg = fma(o_reg, float4(exp_old), vf * sc_v);
    m_cur = score;
  } else {
    const float w = exp2(score - m_cur);
    l_cur += w;
    o_reg = fma(float4(w * sc_v), vf, o_reg);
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
    const threadgroup half*              s_tq4,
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
  const int slot = span.slot;
  if (span.n_rows <= 0) return;

  const bool is_global = (swa_ring_tokens <= 0);
  const int d4 = int(lane << 2u);
  const float scale_log2e = rsqrt(128.0f) * kAttnLog2E;
  const ulong pt_base = ulong(slot) * ulong(max_pages_per_slot);
  const bool fast_pow2 = (page_tokens == 64 && (is_global || swa_ring_tokens == 2048));
  const ulong head_stride = ulong(n_kv_heads);

  // Process span rows in chunks of up to 4 (fast 1-row specialization when span.n_rows == 1).
  for (int r_chunk = 0; r_chunk < span.n_rows; r_chunk += 4) {
    const int row0 = span.row_offset + r_chunk;
    const int n_r = min(4, span.n_rows - r_chunk);
    const int pos0 = rows[row0].pos;
    const int pos_last = rows[row0 + n_r - 1].pos;
    const int k_start = is_global ? 0 : max(0, pos0 - swa_window + 1);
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
      for (int r = 0; r < n_r; ++r) {
        const ulong rh = ulong(row0 + r) * ulong(n_q_heads) + ulong(h);
        if (kDirectOut) {
          attn_write_f32_bf16_4(direct_out, direct_out_bf16, rh * 128ul + ulong(d4), float4(0.0f));
        } else {
          const ulong p_idx = rh * ulong(num_splits) + ulong(sp);
          if (lane == 0u) {
            part_m[p_idx] = kAttnNegInf;
            part_l[p_idx] = 0.0f;
          }
          *reinterpret_cast<device float4*>(part_o + p_idx * 128ul + ulong(d4)) = float4(0.0f);
        }
      }
      continue;
    }

    float4 q_reg[4];
    float4 o_reg[4];
    float m_cur[4];
    float l_cur[4];
    float rb_far_log2[4];
    ulong rb_base[4];
    for (int r = 0; r < 4; ++r) {
      q_reg[r] = float4(0.0f);
      o_reg[r] = float4(0.0f);
      m_cur[r] = kAttnNegInf;
      l_cur[r] = 0.0f;
      rb_far_log2[r] = 0.0f;
      rb_base[r] = 0ul;
      if (r < n_r) {
        const ulong rh = ulong(row0 + r) * ulong(n_q_heads) + ulong(h);
        q_reg[r] = *reinterpret_cast<device const float4*>(q_in + rh * 128ul + ulong(d4));
        if (clamp_far_rel_bias && rel_extent > 0) {
          rb_far_log2[r] = attn_eval_rel_bias(
                               row0 + r, h, n_q_heads, rel_extent, d_rel, rel_extent, true,
                               rel_bias_preproj, r_clipped, rel_bias_w) *
                           kAttnLog2E;
        }
        if (rel_bias_preproj != nullptr && rel_extent > 0) {
          rb_base[r] = rh * ulong(rel_extent);
        }
      }
    }

    const int swa_last_kstart = is_global ? 0 : max(0, pos_last - swa_window + 1);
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
        phys = page_table[pt_base + ulong((page_k0 & 2047) >> 6)];
      } else {
        phys = page_table[pt_base + ulong((page_k0 % swa_ring_tokens) / page_tokens)];
      }
      if (phys < 0) continue;

      const bool far_unmasked_page =
          ((page_k0 + w_lo) >= swa_last_kstart) &&
          ((page_k0 + w_hi - 1) <= (pos0 - rel_extent));
      const bool interior_unmasked_page =
          !far_unmasked_page && (rel_bias_preproj != nullptr) && (rel_extent > 0) &&
          ((page_k0 + w_lo) >= swa_last_kstart) && ((page_k0 + w_hi - 1) <= pos0);

      ulong head_idx =
          (ulong(phys) * ulong(page_tokens) + ulong(w_lo)) * ulong(n_kv_heads) + ulong(kv_h);

      if (far_unmasked_page) {
        for (int within = w_lo; within < w_hi; ++within, head_idx += head_stride) {
          half4 kh, vh;
          float sc_k = 1.0f;
          float sc_v = 1.0f;
          if (kKvBits == 16) {
            kh = attn_load_f16_4(pool_k_u16, head_idx, d4);
            vh = attn_load_f16_4(pool_v_u16, head_idx, d4);
          } else if (kKvBits == 8) {
            kh = attn_unpack_tq8_4(pool_k_u8, head_idx, int(lane));
            vh = attn_unpack_tq8_4(pool_v_u8, head_idx, int(lane));
            sc_k = f16_to_f32(scale_k[head_idx]);
            sc_v = f16_to_f32(scale_v[head_idx]);
          } else {
            kh = attn_unpack_tq4_4(pool_k_u8, head_idx, int(lane), s_tq4);
            vh = attn_unpack_tq4_4(pool_v_u8, head_idx, int(lane), s_tq4);
            sc_k = f16_to_f32(scale_k[head_idx]);
            sc_v = f16_to_f32(scale_v[head_idx]);
          }
          const float4 kf = float4(kh);
          if (n_r == 1) {
            float d = fma(q_reg[0].x, kf.x, fma(q_reg[0].y, kf.y, fma(q_reg[0].z, kf.z, q_reg[0].w * kf.w)));
            const float score = fma(simd_sum(d) * sc_k, scale_log2e, rb_far_log2[0]);
            if (kKvBits == 16) {
              attn_online_step(score, float4(vh), m_cur[0], l_cur[0], o_reg[0]);
            } else {
              attn_online_step_scaled_v(score, vh, sc_v, m_cur[0], l_cur[0], o_reg[0]);
            }
          } else {
            for (int r = 0; r < n_r; ++r) {
              float d = fma(q_reg[r].x, kf.x, fma(q_reg[r].y, kf.y, fma(q_reg[r].z, kf.z, q_reg[r].w * kf.w)));
              const float score = fma(simd_sum(d) * sc_k, scale_log2e, rb_far_log2[r]);
              if (kKvBits == 16) {
                attn_online_step(score, float4(vh), m_cur[r], l_cur[r], o_reg[r]);
              } else {
                attn_online_step_scaled_v(score, vh, sc_v, m_cur[r], l_cur[r], o_reg[r]);
              }
            }
          }
        }
      } else if (interior_unmasked_page) {
        for (int t0 = w_lo; t0 < w_hi; t0 += 32) {
          const int nt = min(32, w_hi - t0);
          const int kp_lane = page_k0 + t0 + int(lane);
          float rb_lane_log2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          if (int(lane) < nt) {
            for (int r = 0; r < n_r; ++r) {
              const int dist = rows[row0 + r].pos - kp_lane;
              if (dist >= 0 && (dist < rel_extent || clamp_far_rel_bias)) {
                const int eff = min(dist, rel_extent - 1);
                rb_lane_log2[r] = rel_bias_preproj[rb_base[r] + ulong(eff)] * kAttnLog2E;
              }
            }
          }
          for (int t = 0; t < nt; ++t, head_idx += head_stride) {
            half4 kh, vh;
            float sc_k = 1.0f;
            float sc_v = 1.0f;
            if (kKvBits == 16) {
              kh = attn_load_f16_4(pool_k_u16, head_idx, d4);
              vh = attn_load_f16_4(pool_v_u16, head_idx, d4);
            } else if (kKvBits == 8) {
              kh = attn_unpack_tq8_4(pool_k_u8, head_idx, int(lane));
              vh = attn_unpack_tq8_4(pool_v_u8, head_idx, int(lane));
              sc_k = f16_to_f32(scale_k[head_idx]);
              sc_v = f16_to_f32(scale_v[head_idx]);
            } else {
              kh = attn_unpack_tq4_4(pool_k_u8, head_idx, int(lane), s_tq4);
              vh = attn_unpack_tq4_4(pool_v_u8, head_idx, int(lane), s_tq4);
              sc_k = f16_to_f32(scale_k[head_idx]);
              sc_v = f16_to_f32(scale_v[head_idx]);
            }
            const float4 kf = float4(kh);
            if (n_r == 1) {
              float d = fma(q_reg[0].x, kf.x, fma(q_reg[0].y, kf.y, fma(q_reg[0].z, kf.z, q_reg[0].w * kf.w)));
              const float rb_l2 = simd_shuffle(rb_lane_log2[0], ushort(t));
              const float score = fma(simd_sum(d) * sc_k, scale_log2e, rb_l2);
              if (kKvBits == 16) {
                attn_online_step(score, float4(vh), m_cur[0], l_cur[0], o_reg[0]);
              } else {
                attn_online_step_scaled_v(score, vh, sc_v, m_cur[0], l_cur[0], o_reg[0]);
              }
            } else {
              for (int r = 0; r < n_r; ++r) {
                float d = fma(q_reg[r].x, kf.x, fma(q_reg[r].y, kf.y, fma(q_reg[r].z, kf.z, q_reg[r].w * kf.w)));
                const float rb_l2 = simd_shuffle(rb_lane_log2[r], ushort(t));
                const float score = fma(simd_sum(d) * sc_k, scale_log2e, rb_l2);
                if (kKvBits == 16) {
                  attn_online_step(score, float4(vh), m_cur[r], l_cur[r], o_reg[r]);
                } else {
                  attn_online_step_scaled_v(score, vh, sc_v, m_cur[r], l_cur[r], o_reg[r]);
                }
              }
            }
          }
        }
      } else {
        for (int within = w_lo; within < w_hi; ++within, head_idx += head_stride) {
          const int kp = page_k0 + within;
          half4 kh, vh;
          float sc_k = 1.0f;
          float sc_v = 1.0f;
          if (kKvBits == 16) {
            kh = attn_load_f16_4(pool_k_u16, head_idx, d4);
            vh = attn_load_f16_4(pool_v_u16, head_idx, d4);
          } else if (kKvBits == 8) {
            kh = attn_unpack_tq8_4(pool_k_u8, head_idx, int(lane));
            vh = attn_unpack_tq8_4(pool_v_u8, head_idx, int(lane));
            sc_k = f16_to_f32(scale_k[head_idx]);
            sc_v = f16_to_f32(scale_v[head_idx]);
          } else {
            kh = attn_unpack_tq4_4(pool_k_u8, head_idx, int(lane), s_tq4);
            vh = attn_unpack_tq4_4(pool_v_u8, head_idx, int(lane), s_tq4);
            sc_k = f16_to_f32(scale_k[head_idx]);
            sc_v = f16_to_f32(scale_v[head_idx]);
          }
          const float4 kf = float4(kh);
          for (int r = 0; r < n_r; ++r) {
            const int qpos = rows[row0 + r].pos;
            const int qkstart = is_global ? 0 : max(0, qpos - swa_window + 1);
            if (kp >= qkstart && kp <= qpos) {
              float d = fma(q_reg[r].x, kf.x, fma(q_reg[r].y, kf.y, fma(q_reg[r].z, kf.z, q_reg[r].w * kf.w)));
              const float rb = attn_eval_rel_bias(
                  row0 + r, h, n_q_heads, qpos - kp, d_rel, rel_extent, clamp_far_rel_bias,
                  rel_bias_preproj, r_clipped, rel_bias_w);
              const float score = fma(simd_sum(d) * sc_k, scale_log2e, rb * kAttnLog2E);
              if (kKvBits == 16) {
                attn_online_step(score, float4(vh), m_cur[r], l_cur[r], o_reg[r]);
              } else {
                attn_online_step_scaled_v(score, vh, sc_v, m_cur[r], l_cur[r], o_reg[r]);
              }
            }
          }
        }
      }
    }

    for (int r = 0; r < n_r; ++r) {
      const ulong rh = ulong(row0 + r) * ulong(n_q_heads) + ulong(h);
      if (kDirectOut) {
        const bool has_kv = (l_cur[r] > 0.0f);
        const float pm = has_kv ? (m_cur[r] * kAttnLn2) : kAttnNegInf;
        bool has_m = (sink_logits != nullptr);
        float m_glob = has_m ? sink_logits[rh] : kAttnNegInf;
        if (has_kv) {
          m_glob = has_m ? max(m_glob, pm) : pm;
          has_m = true;
        }
        float l_glob = (sink_logits != nullptr && has_m) ? exp(sink_logits[rh] - m_glob) : 0.0f;
        const float sc = has_kv ? exp(pm - m_glob) : 0.0f;
        l_glob += l_cur[r] * sc;
        const float o_scale = (l_glob > 0.0f) ? (sc / l_glob) : 0.0f;
        float4 ov = o_reg[r] * o_scale;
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
          part_m[p_idx] = (l_cur[r] > 0.0f) ? (m_cur[r] * kAttnLn2) : kAttnNegInf;
          part_l[p_idx] = l_cur[r];
        }
        *reinterpret_cast<device float4*>(part_o + p_idx * 128ul + ulong(d4)) = o_reg[r];
      }
    }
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
      nullptr, tgid, sg, lane);
}

kernel void k_metal_flash_attn_decode_split_part_tq4(
    constant MetalFlashAttnDecodeSplitPartTqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  threadgroup half s_tq4[16];
  if (tid < 16u) s_tq4[tid] = kAttnTq4CentroidsH[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  attn_decode_gqa_core<4, false>(
      a.rows, a.spans, a.n_spans, a.q_in, a.page_table, a.max_pages_per_slot,
      nullptr, nullptr, a.pool_k, a.pool_v, a.scale_k, a.scale_v,
      a.rel_bias_preproj, a.r_clipped, a.rel_bias_w,
      a.part_m, a.part_l, a.part_o,
      nullptr, nullptr, nullptr, nullptr,
      a.n_q_heads, a.n_kv_heads, a.page_tokens, a.swa_window, a.swa_ring_tokens,
      a.num_splits, a.d_rel, a.rel_extent, a.clamp_far_rel_bias,
      s_tq4, tgid, sg, lane);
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
      nullptr, tgid, sg, lane);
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
      nullptr, tgid, sg, lane);
}

kernel void k_metal_flash_attn_decode_direct_tq4(
    constant MetalFlashAttnDecodeDirectTqArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
  threadgroup half s_tq4[16];
  if (tid < 16u) s_tq4[tid] = kAttnTq4CentroidsH[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  attn_decode_gqa_core<4, true>(
      a.rows, a.spans, a.n_spans, a.q_in, a.page_table, a.max_pages_per_slot,
      nullptr, nullptr, a.pool_k, a.pool_v, a.scale_k, a.scale_v,
      a.rel_bias_preproj, a.r_clipped, a.rel_bias_w,
      nullptr, nullptr, nullptr,
      a.sink_logits, a.gate_in, a.out, a.out_bf16,
      a.n_q_heads, a.n_kv_heads, a.page_tokens, a.swa_window, a.swa_ring_tokens,
      1, a.d_rel, a.rel_extent, a.clamp_far_rel_bias,
      s_tq4, tgid, sg, lane);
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
      nullptr, tgid, sg, lane);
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
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sp = 0; sp < a.num_splits; ++sp) {
      const ulong p_idx = rh * ulong(a.num_splits) + ulong(sp);
      const float pl = a.part_l[p_idx];
      if (pl <= 0.0f) continue;
      const float sc = exp(a.part_m[p_idx] - m_glob);
      l_glob += pl * sc;
      for (int i = 0; i < 4; ++i) {
        const int d = int(lane) + i * 32;
        if (d < a.head_dim) {
          o_reg[i] = fma(a.part_o[p_idx * ulong(a.head_dim) + ulong(d)], sc, o_reg[i]);
        }
      }
    }
    const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    const ulong qh_off = rh * ulong(a.head_dim);
    for (int i = 0; i < 4; ++i) {
      const int d = int(lane) + i * 32;
      if (d < a.head_dim) {
        float val = o_reg[i] * inv_l;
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
//   sTq4[16]     half  =     32 B
// Total = 24,608 B (~24.0 KiB <= 32 KiB Apple Silicon limit).
struct AttnPrefillSmem {
  half  sQ[32][128];
  half  sKV[32][128];
  float sS[32][32];
  half  sP[32][32];
  float sR[32][16];
  half  sTq4[16];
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
  const bool fast_pow2 = (page_tokens == 64 && (kIsGlobal || swa_ring_tokens == 2048));

  if (kKvBits == 4 && tid < 16u) {
    smem.sTq4[tid] = kAttnTq4CentroidsH[tid];
  }

  // Stage 32x128 Q into sQ as FP16 (4 simdgroups x 8 rows each, 32 lanes x 4 elems/lane).
  const int d4 = int(lane << 2u);
  for (int qr = 0; qr < 8; ++qr) {
    const int qi = sg_q + qr;
    if (qi < wg_rows) {
      const int r_abs = row_base + wg_q + qi;
      const ulong qh_off = (ulong(r_abs) * ulong(n_q_heads) + ulong(h)) * 128ul + ulong(d4);
      const float4 qf = *reinterpret_cast<device const float4*>(q_in + qh_off);
      smem.sQ[qi][d4 + 0] = half(qf.x);
      smem.sQ[qi][d4 + 1] = half(qf.y);
      smem.sQ[qi][d4 + 2] = half(qf.z);
      smem.sQ[qi][d4 + 3] = half(qf.w);
    } else {
      smem.sQ[qi][d4 + 0] = half(0.0h);
      smem.sQ[qi][d4 + 1] = half(0.0h);
      smem.sQ[qi][d4 + 2] = half(0.0h);
      smem.sQ[qi][d4 + 3] = half(0.0h);
    }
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
  for (int db = 0; db < 16; ++db) {
    o_acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  bool has_o_accum = false;

  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int kb = k_begin; kb < k_limit; kb += 32) {
    const int kn = min(32, k_limit - kb);

    // 1. Stage 32x128 K tile into sKV as FP16 (4 simdgroups x 8 rows each).
    for (int ki = int(sg); ki < 32; ki += 4) {
      half4 kh = half4(0.0h);
      if (ki < kn) {
        const int kp = kb + ki;
        const int eff = kIsGlobal ? kp : (fast_pow2 ? (kp & 2047) : (kp % swa_ring_tokens));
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
            kh = attn_unpack_tq4_4(pool_k_u8, head_idx, int(lane), smem.sTq4) * sc;
          }
        }
      }
      smem.sKV[ki][d4 + 0] = kh.x;
      smem.sKV[ki][d4 + 1] = kh.y;
      smem.sKV[ki][d4 + 2] = kh.z;
      smem.sKV[ki][d4 + 3] = kh.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Compute 8x32 QK^T score tile via hardware simdgroup_half8x8 -> smem.sS[sg*8..][0..31].
    simdgroup_float8x8 s_acc[4];
    for (int ks = 0; ks < 4; ++ks) {
      s_acc[ks] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (int d = 0; d < 128; d += 8) {
      simdgroup_half8x8 q_mat;
      simdgroup_load(q_mat, &smem.sQ[sg_q][d], 128);
      for (int ks = 0; ks < 4; ++ks) {
        simdgroup_half8x8 k_mat;
        simdgroup_load(k_mat, &smem.sKV[ks * 8][d], 128, ulong2(0, 0), /*transpose_matrix=*/true);
        simdgroup_multiply_accumulate(s_acc[ks], q_mat, k_mat, s_acc[ks]);
      }
    }
    for (int ks = 0; ks < 4; ++ks) {
      simdgroup_store(s_acc[ks], &smem.sS[sg_q][ks * 8], 32);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Causal/SWA mask + RelPos bias + Online Softmax -> smem.sP[sg*8..][0..31].
    float exp_old_row[8];
    bool need_rescale = false;
    const int kp_lane = kb + int(lane);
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
            rb = fma(smem.sR[qi][0],  w0.x, fma(smem.sR[qi][1],  w0.y,
                 fma(smem.sR[qi][2],  w0.z, fma(smem.sR[qi][3],  w0.w,
                 fma(smem.sR[qi][4],  w1.x, fma(smem.sR[qi][5],  w1.y,
                 fma(smem.sR[qi][6],  w1.z, fma(smem.sR[qi][7],  w1.w,
                 fma(smem.sR[qi][8],  w2.x, fma(smem.sR[qi][9],  w2.y,
                 fma(smem.sR[qi][10], w2.z, fma(smem.sR[qi][11], w2.w,
                 fma(smem.sR[qi][12], w3.x, fma(smem.sR[qi][13], w3.y,
                 fma(smem.sR[qi][14], w3.z, smem.sR[qi][15] * w3.w)))))))))))))));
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
      for (int dc = 0; dc < 4; ++dc) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int b = 0; b < 4; ++b) {
          simdgroup_store(o_acc[dc * 4 + b], &smem.sS[sg_q][b * 8], 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int qr = 0; qr < 8; ++qr) {
          smem.sS[sg_q + qr][lane] *= exp_old_row[qr];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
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
        const int eff = kIsGlobal ? kp : (fast_pow2 ? (kp & 2047) : (kp % swa_ring_tokens));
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
            vh = attn_unpack_tq4_4(pool_v_u8, head_idx, int(lane), smem.sTq4) * sc;
          }
        }
      }
      smem.sKV[ki][d4 + 0] = vh.x;
      smem.sKV[ki][d4 + 1] = vh.y;
      smem.sKV[ki][d4 + 2] = vh.z;
      smem.sKV[ki][d4 + 3] = vh.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. Accumulate O += P @ V via hardware simdgroup_half8x8 -> o_acc[0..15].
    for (int ks = 0; ks < 32; ks += 8) {
      simdgroup_half8x8 p_mat;
      simdgroup_load(p_mat, &smem.sP[sg_q][ks], 32);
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
  for (int dc = 0; dc < 4; ++dc) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int b = 0; b < 4; ++b) {
      simdgroup_store(o_acc[dc * 4 + b], &smem.sS[sg_q][b * 8], 32);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int qr = 0; qr < 8; ++qr) {
      o_strided[qr][dc] = smem.sS[sg_q + qr][lane];
    }
  }

  for (int qr = 0; qr < sg_rows; ++qr) {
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
