// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Milestone 2 Prefill Attention Optimizations for AMD RDNA3.5 (gfx1151):
//   1. SWA FP16 WMMA Prefill (`<= 32 KiB` LDS, `<= 128` VGPRs, 2-3 WGs/CU):
//      - `k_flash_attn_prefill_gqa3_q16_k32_swa_f16_opt` (192t, 17,664 B LDS -> 3 WGs/CU)
//      - `k_flash_attn_prefill_gqa3_q16_k64_swa_f16_opt` (192t, 32,000 B LDS -> 2 WGs/CU)
//      - `k_flash_attn_prefill_gqa3_q32_k32_swa_f16_opt` (384t, 26,112 B LDS -> 2 WGs/CU)
//      Reuses `sK` LDS storage for `sVt` (`sKV`), uses compact `sSP` LDS staging
//      for cross-half QK^T -> PV WMMA transpose, caches `rel_bias_w_f16` (`rel_extent <= 32`)
//      in 0-conflict `sRW`, and preserves exact FP32 online softmax + sink + gate parity.
//   2. Global `tq4_i4` Prefill Optimization:
//      - `k_stage_tq4_heads_i4_opt`: single-pass `vals` register cache (eliminates Pass 2
//        global `vals`/`sv` loads & LUT shuffles), warp-broadcast `sk`/`sv`, coalesced `uint4`
//        `dst_k_i4` stores.
//      - `k_flash_attn_prefill_gqa3_q32_k64_tq4_i4_opt` (192t, 20,736 B LDS, MALL-blocked
//        32-tile KV-head swizzle, pipelined QK^T/PV, compact `eval_near`).
//      - `k_flash_attn_prefill_gqa3_q64_k64_tq4_i4_opt` (384t, 29,952 B LDS <= 32 KiB,
//        2x fewer KV reads, 1-uint4/thread balanced prefetch, MALL-blocked swizzle).
//      - `k_flash_attn_prefill_gqa6_q32_k64_tq4_i4_opt` (192t, GQA=6 sibling).

#pragma once

#include "kps/keel/vellum_hip_attention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

namespace kps::keel::hip_attn {

// ---------------------------------------------------------------------------
// 1. Launch Geometry & LDS Footprint Helpers (Host + Device)
// ---------------------------------------------------------------------------

[[nodiscard]] constexpr uint32_t swa_fp16_q16_grid_y(int32_t span_rows) noexcept {
  return (span_rows > 0) ? static_cast<uint32_t>((span_rows + 15) / 16) : 0u;
}

[[nodiscard]] constexpr uint32_t swa_fp16_q32_grid_y(int32_t span_rows) noexcept {
  return (span_rows > 0) ? static_cast<uint32_t>((span_rows + 31) / 32) : 0u;
}

[[nodiscard]] constexpr uint32_t global_tq4_i4_q32_grid_y(int32_t span_rows) noexcept {
  return (span_rows > 0) ? static_cast<uint32_t>((span_rows + 31) / 32) : 0u;
}

[[nodiscard]] constexpr uint32_t global_tq4_i4_q64_grid_y(int32_t span_rows) noexcept {
  return (span_rows > 0) ? static_cast<uint32_t>((span_rows + 63) / 64) : 0u;
}

[[nodiscard]] constexpr size_t swa_fp16_opt_lds_bytes(
    int32_t q_tile, int32_t k_tile, bool share_kv) noexcept {
  const size_t n_qt_g = (q_tile == 32) ? 6u : 3u;
  const size_t kv_buf = static_cast<size_t>(k_tile) * 128u * sizeof(uint16_t);
  const size_t s_kv = share_kv ? kv_buf : (2u * kv_buf);
  const size_t row_sp = static_cast<size_t>(k_tile) * sizeof(float) + 16u;
  const size_t s_sp = n_qt_g * 16u * row_sp;
  const size_t s_r = 3u * static_cast<size_t>(q_tile) * 16u * sizeof(uint16_t);
  const size_t s_rw = 4u * 32u * sizeof(uint64_t);
  return s_kv + s_sp + s_r + s_rw;
}

[[nodiscard]] constexpr size_t global_tq4_i4_opt_lds_bytes(int32_t q_tile) noexcept {
  const size_t n_warps = (q_tile == 64) ? 12u : 6u;
  const size_t s_p_stride = (q_tile == 64) ? 32u : 48u;
  const size_t s_q = n_warps * 16u * 4u * 16u;
  const size_t s_k = 64u * 4u * 16u + 64u * sizeof(float);
  const size_t s_vt = 128u * 4u * 8u;
  const size_t s_p = n_warps * 16u * s_p_stride;
  const size_t s_scalars = n_warps * 16u * 4u * sizeof(float);
  return s_q + s_k + s_vt + s_p + s_scalars;
}

// ---------------------------------------------------------------------------
// 2. Host Reference Simulators for Numerical Parity Unit Tests (<= 5e-3)
// ---------------------------------------------------------------------------

namespace detail {

[[nodiscard]] inline float host_f16_round(float x) noexcept {
  return quant::f16_to_f32(quant::f32_to_f16(x));
}

[[nodiscard]] inline float host_bf16_round(float x) noexcept {
  return quant::bf16_to_f32(quant::f32_to_bf16(x));
}

inline void host_i4_blk128_quant(const float* x128, uint8_t* out64_nib, float& out_scale) noexcept {
  float mx = 0.0f;
  for (int32_t d = 0; d < 128; ++d) mx = std::max(mx, std::fabs(x128[d]));
  const float inv = (mx > 1e-30f) ? (7.0f / mx) : 0.0f;
  int32_t q[128];
  double xq = 0.0;
  double qq = 0.0;
  for (int32_t d = 0; d < 128; ++d) {
    const float clamped = std::max(-7.0f, std::min(7.0f, x128[d] * inv));
    q[d] = static_cast<int32_t>(std::lrintf(clamped));
    xq += static_cast<double>(x128[d]) * static_cast<double>(q[d]);
    qq += static_cast<double>(q[d]) * static_cast<double>(q[d]);
  }
  out_scale = (qq > 0.0) ? static_cast<float>(xq / qq) : 0.0f;
  for (int32_t i = 0; i < 64; ++i) {
    out64_nib[i] = static_cast<uint8_t>((q[2 * i] & 0xf) | ((q[2 * i + 1] & 0xf) << 4));
  }
}

[[nodiscard]] inline int32_t host_unpack_i4(const uint8_t* nib64, int32_t d) noexcept {
  const uint8_t b = nib64[d >> 1];
  const int32_t u = (d & 1) ? ((b >> 4) & 0xf) : (b & 0xf);
  return (u >= 8) ? (u - 16) : u;
}

}  // namespace detail

// Host simulator matching `flash_attn_prefill_gqa3_swa_f16_opt_impl<kQTile, kKTile, true>`:
// FP16 Q/K/P/V WMMA dots, FP16 fdot2 rel_bias, FP32 online softmax (exp2f), sink & gate.
inline bool host_swa_fp16_wmma_prefill_opt_sim(
    const VellumAttentionConfig& cfg,
    std::span<const AttentionRowDesc> rows,
    const float* q_in,
    hip_arena::VellumPagedKvManager& kv_mgr,
    const float* rel_bias_preproj,
    const float* r_clipped,
    const float* rel_bias_w,
    const float* sink_logits,
    const float* gate_in,
    float* out_f32,
    uint16_t* out_bf16,
    int32_t k_tile = 32,
    bool use_f16_rb_mode = true) noexcept {
  if (!cfg.valid() || cfg.is_global || cfg.head_dim != 128 || !q_in ||
      (!out_f32 && !out_bf16) || (k_tile != 32 && k_tile != 64)) {
    return false;
  }
  const int32_t gqa = cfg.n_q_heads / cfg.n_kv_heads;
  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2E;
  const size_t n_rows = rows.size();
  const bool use_f16_rb =
      use_f16_rb_mode && (rel_bias_preproj == nullptr && r_clipped != nullptr && rel_bias_w != nullptr);
  const bool use_f32_rb =
      !use_f16_rb_mode && (rel_bias_preproj == nullptr && r_clipped != nullptr && rel_bias_w != nullptr);

  std::vector<float> o_acc(128, 0.0f);
  std::vector<float> scores(static_cast<size_t>(k_tile));
  std::vector<float> p_f16(static_cast<size_t>(k_tile));

  for (size_t r = 0; r < n_rows; ++r) {
    const auto& meta = rows[r];
    if (meta.pos < 0) return false;
    const int32_t k_begin = std::max(0, meta.pos - cfg.swa_window + 1);
    const int32_t kb_start = k_begin & ~(k_tile - 1);
    const int32_t k_limit = meta.pos + 1;

    for (int32_t h = 0; h < cfg.n_q_heads; ++h) {
      const int32_t kv_h = h / gqa;
      const size_t qh_off = (r * static_cast<size_t>(cfg.n_q_heads) +
                             static_cast<size_t>(h)) * 128u;
      float m_cur = sink_logits
                        ? (sink_logits[r * static_cast<size_t>(cfg.n_q_heads) +
                                       static_cast<size_t>(h)] * kLog2E)
                        : -std::numeric_limits<float>::infinity();
      float l_cur = sink_logits ? 1.0f : 0.0f;
      std::fill(o_acc.begin(), o_acc.end(), 0.0f);

      for (int32_t kb = kb_start; kb < k_limit; kb += k_tile) {
        const int32_t kn = std::min(k_tile, k_limit - kb);
        float tmax = -std::numeric_limits<float>::infinity();
        for (int32_t kl = 0; kl < k_tile; ++kl) {
          const int32_t kp = kb + kl;
          if (kl >= kn || kp < k_begin || kp > meta.pos) {
            scores[static_cast<size_t>(kl)] = -std::numeric_limits<float>::infinity();
            continue;
          }
          const uint16_t* k_tok = kv_mgr.swa_token_ptr(meta.slot, cfg.visit_pool_idx, kp, false);
          if (!k_tok) return false;
          const uint16_t* kh = k_tok + static_cast<size_t>(kv_h) * 128u;
          float dot0 = 0.0f;
          float dot1 = 0.0f;
          for (int32_t d = 0; d < 64; ++d) {
            const float qf = detail::host_f16_round(q_in[qh_off + static_cast<size_t>(d)]);
            const float kf = quant::f16_to_f32(kh[d]);
            dot0 += qf * kf;
          }
          for (int32_t d = 64; d < 128; ++d) {
            const float qf = detail::host_f16_round(q_in[qh_off + static_cast<size_t>(d)]);
            const float kf = quant::f16_to_f32(kh[d]);
            dot1 += qf * kf;
          }
          const float dot = dot0 + dot1;
          float rb_log2 = 0.0f;
          if (use_f16_rb) {
            const int32_t dist = meta.pos - kp;
            if (dist >= 0 && (cfg.clamp_far_rel_bias || dist < cfg.rel_extent)) {
              const int32_t d_idx = (dist < cfg.rel_extent) ? dist : (cfg.rel_extent - 1);
              const float* sr = r_clipped + (r * static_cast<size_t>(cfg.n_q_heads) +
                                             static_cast<size_t>(h)) * static_cast<size_t>(cfg.d_rel);
              const float* wd = rel_bias_w + static_cast<size_t>(d_idx) * static_cast<size_t>(cfg.d_rel);
              for (int32_t c = 0; c < cfg.d_rel; ++c) {
                rb_log2 += detail::host_f16_round(sr[c] * kLog2E) * detail::host_f16_round(wd[c]);
              }
            }
          } else if (use_f32_rb) {
            rb_log2 = detail::eval_rel_bias(
                          cfg, r, h, meta.pos - kp, nullptr, r_clipped, rel_bias_w) * kLog2E;
          } else if (rel_bias_preproj) {
            rb_log2 = detail::eval_rel_bias(
                          cfg, r, h, meta.pos - kp, rel_bias_preproj, nullptr, nullptr) * kLog2E;
          }
          const float sc = dot * scale_log2e + rb_log2;
          scores[static_cast<size_t>(kl)] = sc;
          tmax = std::max(tmax, sc);
        }

        if (tmax > m_cur) {
          const float exp_old = std::isfinite(m_cur) ? std::exp2(m_cur - tmax) : 0.0f;
          l_cur *= exp_old;
          for (int32_t d = 0; d < 128; ++d) o_acc[static_cast<size_t>(d)] *= exp_old;
          m_cur = tmax;
        }
        float tsum = 0.0f;
        for (int32_t kl = 0; kl < k_tile; ++kl) {
          const float sc = scores[static_cast<size_t>(kl)];
          const float p = (std::isfinite(sc) && std::isfinite(m_cur)) ? std::exp2(sc - m_cur) : 0.0f;
          tsum += p;
          p_f16[static_cast<size_t>(kl)] = detail::host_f16_round(p);
        }
        l_cur += tsum;

        for (int32_t kl = 0; kl < kn; ++kl) {
          const int32_t kp = kb + kl;
          const float p = p_f16[static_cast<size_t>(kl)];
          if (p == 0.0f) continue;
          const uint16_t* v_tok = kv_mgr.swa_token_ptr(meta.slot, cfg.visit_pool_idx, kp, true);
          if (!v_tok) return false;
          const uint16_t* vh = v_tok + static_cast<size_t>(kv_h) * 128u;
          for (int32_t d = 0; d < 128; ++d) {
            o_acc[static_cast<size_t>(d)] += p * quant::f16_to_f32(vh[d]);
          }
        }
      }

      const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
      for (int32_t d = 0; d < 128; ++d) {
        float val = o_acc[static_cast<size_t>(d)] * inv_l;
        if (gate_in) val *= detail::sigmoid_f32(gate_in[qh_off + static_cast<size_t>(d)]);
        if (out_f32) out_f32[qh_off + static_cast<size_t>(d)] = val;
        if (out_bf16) {
          out_bf16[qh_off + static_cast<size_t>(d)] = quant::f32_to_bf16(val);
        }
      }
    }
  }
  return true;
}

// Host simulator matching `k_stage_tq4_heads_i4_opt` + `flash_attn_prefill_gqa_q_k64_tq4_i4_opt_impl`.
inline bool host_global_tq4_i4_prefill_opt_sim(
    const VellumAttentionConfig& cfg,
    std::span<const AttentionRowDesc> rows,
    const float* q_in,
    const uint8_t* tq4_k_payload,  // [n_kv_heads, tokens, 64]
    const uint16_t* tq4_k_scales,  // [n_kv_heads, tokens]
    const uint8_t* tq4_v_payload,  // [n_kv_heads, tokens, 64]
    const uint16_t* tq4_v_scales,  // [n_kv_heads, tokens]
    int32_t tokens,
    const float* rel_bias_preproj,
    const float* r_clipped,
    const float* rel_bias_w,
    const float* sink_logits,
    const float* gate_in,
    float* out_f32,
    uint16_t* out_bf16) noexcept {
  if (!cfg.valid() || !cfg.is_global || cfg.head_dim != 128 || !q_in ||
      !tq4_k_payload || !tq4_k_scales || !tq4_v_payload || !tq4_v_scales ||
      tokens <= 0 || (!out_f32 && !out_bf16)) {
    return false;
  }
  const int32_t gqa = cfg.n_q_heads / cfg.n_kv_heads;
  const int32_t n_blk64 = (tokens + 63) / 64;
  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2e = (1.0f / std::sqrt(128.0f)) * kLog2E;

  // Stage K_i4 + K_sc and block64 Vt_i4 + v_blk_sc (matching k_stage_tq4_heads_i4_opt).
  std::vector<uint8_t> k_i4(static_cast<size_t>(cfg.n_kv_heads) * static_cast<size_t>(tokens) * 64u, 0u);
  std::vector<float> k_sc(static_cast<size_t>(cfg.n_kv_heads) * static_cast<size_t>(tokens), 0.0f);
  std::vector<uint8_t> v_i4(static_cast<size_t>(cfg.n_kv_heads) * static_cast<size_t>(tokens) * 64u, 0u);
  std::vector<float> v_blk_sc(static_cast<size_t>(cfg.n_kv_heads) * static_cast<size_t>(n_blk64), 0.0f);

  std::array<float, 128> tmp{};
  for (int32_t h = 0; h < cfg.n_kv_heads; ++h) {
    for (int32_t blk = 0; blk < n_blk64; ++blk) {
      const int32_t t0 = blk * 64;
      const int32_t tn = std::min(64, tokens - t0);
      float v_max = 0.0f;
      std::vector<float> v_blk_vals(static_cast<size_t>(tn) * 128u, 0.0f);

      for (int32_t tl = 0; tl < tn; ++tl) {
        const int32_t t = t0 + tl;
        const size_t tok_idx = static_cast<size_t>(h) * static_cast<size_t>(tokens) + static_cast<size_t>(t);
        // K: dequant unit-scale TQ4, quantize blk128 i4, fold k_sc_raw.
        tq_kv::tq4_dequantize_128_host(
            tq4_k_payload + tok_idx * 64u, quant::f32_to_f16(1.0f), tmp.data());
        float k_u = 0.0f;
        detail::host_i4_blk128_quant(tmp.data(), k_i4.data() + tok_idx * 64u, k_u);
        k_sc[tok_idx] = k_u * quant::f16_to_f32(tq4_k_scales[tok_idx]);

        // V: dequant with sv, track block64 absmax.
        tq_kv::tq4_dequantize_128_host(
            tq4_v_payload + tok_idx * 64u, tq4_v_scales[tok_idx],
            v_blk_vals.data() + static_cast<size_t>(tl) * 128u);
        for (int32_t d = 0; d < 128; ++d) {
          v_max = std::max(v_max, std::fabs(v_blk_vals[static_cast<size_t>(tl) * 128u + static_cast<size_t>(d)]));
        }
      }

      const float inv_v = (v_max > 1e-30f) ? (7.0f / v_max) : 0.0f;
      v_blk_sc[static_cast<size_t>(h) * static_cast<size_t>(n_blk64) + static_cast<size_t>(blk)] =
          v_max * (1.0f / 7.0f);
      for (int32_t tl = 0; tl < tn; ++tl) {
        const size_t tok_idx = static_cast<size_t>(h) * static_cast<size_t>(tokens) +
                               static_cast<size_t>(t0 + tl);
        for (int32_t i = 0; i < 64; ++i) {
          const float v0 = v_blk_vals[static_cast<size_t>(tl) * 128u + static_cast<size_t>(2 * i)];
          const float v1 = v_blk_vals[static_cast<size_t>(tl) * 128u + static_cast<size_t>(2 * i + 1)];
          const uint32_t q0 = static_cast<uint32_t>(std::lrintf(std::max(-7.0f, std::min(7.0f, v0 * inv_v)))) & 0xfu;
          const uint32_t q1 = static_cast<uint32_t>(std::lrintf(std::max(-7.0f, std::min(7.0f, v1 * inv_v)))) & 0xfu;
          v_i4[tok_idx * 64u + static_cast<size_t>(i)] = static_cast<uint8_t>(q0 | (q1 << 4u));
        }
      }
    }
  }

  std::array<uint8_t, 64> q_nib{};
  std::array<float, 64> scores{};
  std::array<uint32_t, 64> p_u4{};
  std::array<float, 128> o_acc{};

  for (size_t r = 0; r < rows.size(); ++r) {
    const auto& meta = rows[r];
    if (meta.pos < 0 || meta.pos >= tokens) return false;
    const int32_t k_limit = meta.pos + 1;
    for (int32_t h = 0; h < cfg.n_q_heads; ++h) {
      const int32_t kv_h = h / gqa;
      const size_t qh_off = (r * static_cast<size_t>(cfg.n_q_heads) + static_cast<size_t>(h)) * 128u;
      float q_sc_raw = 0.0f;
      detail::host_i4_blk128_quant(q_in + qh_off, q_nib.data(), q_sc_raw);
      const float q_sc = q_sc_raw * scale_log2e;

      float m_cur = sink_logits
                        ? (sink_logits[r * static_cast<size_t>(cfg.n_q_heads) +
                                       static_cast<size_t>(h)] * kLog2E)
                        : -std::numeric_limits<float>::infinity();
      float l_cur = sink_logits ? 1.0f : 0.0f;
      o_acc.fill(0.0f);

      for (int32_t kb = 0; kb < k_limit; kb += 64) {
        const int32_t blk64 = kb >> 6;
        const int32_t kn = std::min(64, k_limit - kb);
        const float v_sc_div15 =
            v_blk_sc[static_cast<size_t>(kv_h) * static_cast<size_t>(n_blk64) +
                     static_cast<size_t>(blk64)] * (1.0f / 15.0f);

        float tmax = -std::numeric_limits<float>::infinity();
        for (int32_t kl = 0; kl < 64; ++kl) {
          const int32_t kp = kb + kl;
          if (kl >= kn || kp > meta.pos) {
            scores[static_cast<size_t>(kl)] = -std::numeric_limits<float>::infinity();
            continue;
          }
          const size_t tok_idx = static_cast<size_t>(kv_h) * static_cast<size_t>(tokens) +
                                 static_cast<size_t>(kp);
          const uint8_t* kp_nib = k_i4.data() + tok_idx * 64u;
          int32_t idot = 0;
          for (int32_t d = 0; d < 128; ++d) {
            idot += detail::host_unpack_i4(q_nib.data(), d) * detail::host_unpack_i4(kp_nib, d);
          }
          const float rb = detail::eval_rel_bias(
              cfg, r, h, meta.pos - kp, rel_bias_preproj, r_clipped, rel_bias_w);
          const float sc = static_cast<float>(idot) * (q_sc * k_sc[tok_idx]) + rb * kLog2E;
          scores[static_cast<size_t>(kl)] = sc;
          tmax = std::max(tmax, sc);
        }

        const bool has_valid = std::isfinite(tmax);
        float exp_tile = 0.0f;
        if (has_valid) {
          if (tmax > m_cur) {
            const float exp_old = std::isfinite(m_cur) ? std::exp2(m_cur - tmax) : 0.0f;
            l_cur *= exp_old;
            for (int32_t d = 0; d < 128; ++d) o_acc[static_cast<size_t>(d)] *= exp_old;
            m_cur = tmax;
            exp_tile = 1.0f;
          } else {
            exp_tile = std::exp2(tmax - m_cur);
          }
        }

        float tsum = 0.0f;
        for (int32_t kl = 0; kl < 64; ++kl) {
          const float sc = scores[static_cast<size_t>(kl)];
          const float p = (has_valid && std::isfinite(sc)) ? std::exp2(sc - tmax) : 0.0f;
          tsum += p;
          p_u4[static_cast<size_t>(kl)] = static_cast<uint32_t>(std::lrintf(15.0f * p));
        }
        l_cur = std::fma(tsum, exp_tile, l_cur);
        const float p_sc = exp_tile * v_sc_div15;

        for (int32_t d = 0; d < 128; ++d) {
          int32_t ipv = 0;
          for (int32_t kl = 0; kl < kn; ++kl) {
            const size_t tok_idx = static_cast<size_t>(kv_h) * static_cast<size_t>(tokens) +
                                   static_cast<size_t>(kb + kl);
            ipv += static_cast<int32_t>(p_u4[static_cast<size_t>(kl)]) *
                   detail::host_unpack_i4(v_i4.data() + tok_idx * 64u, d);
          }
          o_acc[static_cast<size_t>(d)] = std::fma(
              p_sc, static_cast<float>(ipv), o_acc[static_cast<size_t>(d)]);
        }
      }

      const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
      std::array<float, 128> o_out{};
      for (int32_t d = 0; d < 128; ++d) o_out[static_cast<size_t>(d)] = o_acc[static_cast<size_t>(d)] * inv_l;
      tq_kv::fwht128_host(o_out.data(), /*inverse=*/true);
      for (int32_t d = 0; d < 128; ++d) {
        float val = o_out[static_cast<size_t>(d)];
        if (gate_in) val *= detail::sigmoid_f32(gate_in[qh_off + static_cast<size_t>(d)]);
        if (out_f32) out_f32[qh_off + static_cast<size_t>(d)] = val;
        if (out_bf16) out_bf16[qh_off + static_cast<size_t>(d)] = quant::f32_to_bf16(val);
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// 3. AMD RDNA3.5 (gfx1151) Device Kernels
// ---------------------------------------------------------------------------
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

namespace detail_dev {

__device__ __forceinline__ float fast_exp2f(float x) noexcept {
#if defined(__CUDACC__)
  return exp2f(x);
#else
  return __builtin_amdgcn_exp2f(x);
#endif
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) noexcept {
  const uint32_t u = __float_as_uint(x);
  const uint32_t r = ((u & 0x7fffffffu) > 0x7f800000u)
                         ? ((u >> 16u) | 0x0040u)
                         : ((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
  return static_cast<uint16_t>(r);
}

__device__ __forceinline__ float fdot2_u32(uint32_t a, uint32_t b, float acc) noexcept {
#if defined(__CUDACC__)
  const __half2 ha = *reinterpret_cast<const __half2*>(&a);
  const __half2 hb = *reinterpret_cast<const __half2*>(&b);
  const float2 fa = __half22float2(ha);
  const float2 fb = __half22float2(hb);
  return fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
#else
  kps::keel::gpu_compat::fp16_vec2_t ha, hb;
  __builtin_memcpy(&ha, &a, 4);
  __builtin_memcpy(&hb, &b, 4);
  return __builtin_amdgcn_fdot2(ha, hb, acc, false);
#endif
}

__device__ __forceinline__ float tq4_opt_fallback_rel_bias(
    int32_t row_abs,
    int32_t h,
    int32_t n_q_heads,
    int32_t dist,
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    const float* __restrict__ rel_bias_preproj) {
  constexpr float kLog2E = 1.4426950408889634074f;
  return dev_eval_rel_bias(
             row_abs, h, n_q_heads, dist, 0, rel_extent, clamp_far_rel_bias,
             rel_bias_preproj, nullptr, nullptr) * kLog2E;
}

}  // namespace detail_dev

// ---------------------------------------------------------------------------
// 3A. SWA FP16 WMMA Prefill (<= 32 KiB LDS, <= 128 VGPRs, 2-3 WGs/CU)
//
// Parameterized by:
//   - kQTile in {16, 32} -> 192 threads (6 warps) or 384 threads (12 warps)
//   - kKTile in {32, 64} -> K tile size
//   - kShareKV           -> reuse sK LDS buffer for sVt
// ---------------------------------------------------------------------------
template <int32_t kQTile, int32_t kKTile, bool kShareKV>
__device__ __forceinline__ void flash_attn_prefill_gqa3_swa_f16_opt_impl(
    const AttentionRowDesc* __restrict__ rows,
    int32_t row_base,
    int32_t span_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ sink_logits,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ rel_bias_w_f16) {
  static_assert(kQTile == 16 || kQTile == 32, "kQTile must be 16 or 32");
  static_assert(kKTile == 32 || kKTile == 64, "kKTile must be 32 or 64");
  constexpr int32_t kThreads = (kQTile == 32) ? 384 : 192;
  constexpr int32_t kQtG = (kQTile == 32) ? 6 : 3;
  constexpr int32_t kNumK16 = kKTile / 16;
  constexpr int32_t kPairs = (kKTile / 2) * 16;  // 256 for K=32, 512 for K=64

  const int32_t q_grp = static_cast<int32_t>(blockIdx.x);
  const int32_t q_tile = static_cast<int32_t>(blockIdx.y);
  const int32_t gqa_sub = (n_q_heads > n_kv_heads * 3) ? (n_q_heads / (n_kv_heads * 3)) : 1;
  const int32_t kv_h = (gqa_sub == 1) ? q_grp : (q_grp / gqa_sub);
  const int32_t q_head_base = q_grp * 3;
  const int32_t wg_q = q_tile * kQTile;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t qt_g = wave >> 1;  // 0..kQtG-1
  const int32_t dh = wave & 1;     // 0 or 1
  const int32_t g = (kQTile == 32) ? (qt_g >> 1) : qt_g;
  const int32_t qt = (kQTile == 32) ? (qt_g & 1) : 0;
  const int32_t h = q_head_base + g;
  if (wg_q >= span_rows || kv_h >= n_kv_heads || h >= n_q_heads || head_dim != 128) return;

  using half16 = kps::keel::gpu_compat::fp16_vec16_t;
  using float8 = kps::keel::gpu_compat::f32_vec8_t;
  using fp16_t = kps::keel::gpu_compat::fp16_t;

  struct alignas(16) RowSP {
    union {
      float s[kKTile];
      fp16_t p[kKTile];
    };
    float m;
    float l;
    float exp_old;
    uint32_t pad_;
  };

  __shared__ alignas(16) fp16_t sKV_a[kKTile][128];
  __shared__ alignas(16) fp16_t sKV_b[kShareKV ? 1 : 128][kShareKV ? 1 : kKTile];
  __shared__ RowSP sSP[kQtG][16];
  __shared__ alignas(16) fp16_t sR[3][kQTile][16];

  auto sK_ptr = [&](int32_t ki, int32_t col_u4) __attribute__((always_inline)) -> uint4* {
    return reinterpret_cast<uint4*>(&sKV_a[ki][gqa3_sk_u4_swiz(ki, col_u4) << 3]);
  };
  auto svt_swiz = [&](int32_t d, int32_t ku4) __attribute__((always_inline)) -> int32_t {
    if constexpr (kKTile == 32) {
      return gqa3_svt_u4_swiz(d, ku4);
    } else {
      return gqa3_svt64_u4_swiz(d, ku4);
    }
  };
  auto sVt_base = [&]() __attribute__((always_inline)) -> fp16_t* {
    if constexpr (kShareKV) {
      return &sKV_a[0][0];
    } else {
      return &sKV_b[0][0];
    }
  };
  auto sVt_elem = [&](int32_t d, int32_t col_idx) __attribute__((always_inline)) -> fp16_t* {
    return sVt_base() + static_cast<size_t>(d) * static_cast<size_t>(kKTile) +
           static_cast<size_t>(col_idx);
  };

  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2e = rsqrtf(128.0f) * kLog2E;

  const int32_t wg_rows = (span_rows - wg_q < kQTile) ? (span_rows - wg_q) : kQTile;
  const int32_t w_q = wg_q + qt * 16;
  const int32_t w_rows = (w_q < span_rows) ? (((span_rows - w_q) < 16) ? (span_rows - w_q) : 16) : 0;

  const AttentionRowDesc first_meta = rows[row_base + wg_q];
  const AttentionRowDesc last_meta = rows[row_base + wg_q + wg_rows - 1];
  const int32_t k_begin =
      (first_meta.pos - swa_window + 1 > 0) ? (first_meta.pos - swa_window + 1) : 0;
  const int32_t kb_start = k_begin & ~(kKTile - 1);
  const int32_t k_limit = last_meta.pos + 1;
  const size_t pt_base =
      static_cast<size_t>(first_meta.slot) * static_cast<size_t>(max_pages_per_slot);

  const int32_t col = lane & 15;
  const int32_t half_wave = lane >> 4;
  const int32_t d_base = dh * 64;

  // Keep this warp's 16x64 Q half in registers (32 VGPRs).
  half16 q_reg[4];
  if (col < w_rows) {
    const int32_t r_abs = row_base + w_q + col;
    const float* q_ptr =
        q_in + (static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                static_cast<size_t>(h)) * 128u + static_cast<size_t>(d_base);
#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const float4 q0 = *reinterpret_cast<const float4*>(q_ptr + ks * 16 + 0);
      const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + ks * 16 + 4);
      const float4 q2 = *reinterpret_cast<const float4*>(q_ptr + ks * 16 + 8);
      const float4 q3 = *reinterpret_cast<const float4*>(q_ptr + ks * 16 + 12);
      q_reg[ks] = {static_cast<fp16_t>(q0.x), static_cast<fp16_t>(q0.y),
                   static_cast<fp16_t>(q0.z), static_cast<fp16_t>(q0.w),
                   static_cast<fp16_t>(q1.x), static_cast<fp16_t>(q1.y),
                   static_cast<fp16_t>(q1.z), static_cast<fp16_t>(q1.w),
                   static_cast<fp16_t>(q2.x), static_cast<fp16_t>(q2.y),
                   static_cast<fp16_t>(q2.z), static_cast<fp16_t>(q2.w),
                   static_cast<fp16_t>(q3.x), static_cast<fp16_t>(q3.y),
                   static_cast<fp16_t>(q3.z), static_cast<fp16_t>(q3.w)};
      __builtin_amdgcn_sched_barrier(0);
    }
  } else {
#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      q_reg[ks] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    }
  }

  if (dh == 1 && lane < 16) {
    if (lane < w_rows && sink_logits) {
      const int32_t r_abs = row_base + w_q + lane;
      sSP[qt_g][lane].m = sink_logits[static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                                      static_cast<size_t>(h)] * kLog2E;
      sSP[qt_g][lane].l = 1.0f;
    } else {
      sSP[qt_g][lane].m = -INFINITY;
      sSP[qt_g][lane].l = 0.0f;
    }
    sSP[qt_g][lane].exp_old = 1.0f;
  }

  const bool use_f16_rb = (r_clipped != nullptr) && (rel_bias_w_f16 != nullptr);

  if (use_f16_rb) {
    // Stage 3 * kQTile * 16 floats (192 float4s for kQTile=16, 384 float4s for kQTile=32) in 1 pass.
    const int32_t g_r = tid / (kQTile * 4);
    const int32_t rem = tid - g_r * (kQTile * 4);
    const int32_t rr = rem >> 2;
    const int32_t rc = (rem & 3) << 2;
    float4 rv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int32_t h_r = q_head_base + g_r;
    if (g_r < 3 && rr < wg_rows && h_r < n_q_heads) {
      const int32_t r_abs = row_base + wg_q + rr;
      const size_t r_off = (static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                            static_cast<size_t>(h_r)) * 16u + static_cast<size_t>(rc);
      rv = *reinterpret_cast<const float4*>(r_clipped + r_off);
      rv.x *= kLog2E;
      rv.y *= kLog2E;
      rv.z *= kLog2E;
      rv.w *= kLog2E;
    }
    if (g_r < 3) {
      sR[g_r][rr][rc + 0] = static_cast<fp16_t>(rv.x);
      sR[g_r][rr][rc + 1] = static_cast<fp16_t>(rv.y);
      sR[g_r][rr][rc + 2] = static_cast<fp16_t>(rv.z);
      sR[g_r][rr][rc + 3] = static_cast<fp16_t>(rv.w);
    }
  }

  float8 o_acc[4];
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) o_acc[db] = {0, 0, 0, 0, 0, 0, 0, 0};
  __syncthreads();

  const int32_t w_first_qpos = (w_rows > 0) ? rows[row_base + w_q].pos : -1;
  const int32_t w_last_qpos = (w_rows > 0) ? (w_first_qpos + w_rows - 1) : -1;
  const int32_t w_first_kstart =
      (w_rows > 0) ? ((w_first_qpos - swa_window + 1 > 0) ? (w_first_qpos - swa_window + 1) : 0)
                   : 0;

  const bool fast_page_64 = (page_tokens == 64 && (swa_ring_tokens % 64) == 0);
  const bool fast_swa_pow2 =
      (page_tokens == 64 && swa_ring_tokens > 0 && (swa_ring_tokens & (swa_ring_tokens - 1)) == 0);
  const int32_t swa_mask = swa_ring_tokens - 1;

  auto resolve_page_off = [&](int32_t kb_cur, int32_t ki, int32_t c_u4)
      __attribute__((always_inline)) -> uint32_t {
    const int32_t kp = kb_cur + ki;
    if (kp < k_begin || kp >= k_limit) return 0xffffffffu;
    int32_t phys, within;
    if (fast_swa_pow2) {
      const int32_t eff = kp & swa_mask;
      phys = page_table[pt_base + static_cast<size_t>(eff >> 6)];
      within = eff & 63;
    } else {
      const int32_t eff = kp % swa_ring_tokens;
      phys = page_table[pt_base + static_cast<size_t>(eff / page_tokens)];
      within = eff % page_tokens;
    }
    if (phys < 0) return 0xffffffffu;
    return static_cast<uint32_t>(((static_cast<uint32_t>(phys) * static_cast<uint32_t>(page_tokens) +
             static_cast<uint32_t>(within)) * static_cast<uint32_t>(n_kv_heads) +
            static_cast<uint32_t>(kv_h)) * 128u + static_cast<uint32_t>(c_u4 << 3));
  };

  auto resolve_pair_offsets = [&](int32_t kb_cur, int32_t pair,
                                  uint32_t& off0, uint32_t& off1) __attribute__((always_inline)) {
    const int32_t ki0 = (pair >> 4) << 1;
    const int32_t ki1 = ki0 + 1;
    const int32_t c_u4 = pair & 15;
    if (fast_page_64) {
      const int32_t eff_kb = fast_swa_pow2 ? (kb_cur & swa_mask) : (kb_cur % swa_ring_tokens);
      const int32_t phys = page_table[pt_base + static_cast<size_t>(eff_kb >> 6)];
      if (phys < 0) {
        off0 = 0xffffffffu;
        off1 = 0xffffffffu;
        return;
      }
      const int32_t within_base = eff_kb & 63;
      const uint32_t base_off = static_cast<uint32_t>(
          ((static_cast<uint32_t>(phys) * 64u + static_cast<uint32_t>(within_base)) *
               static_cast<uint32_t>(n_kv_heads) + static_cast<uint32_t>(kv_h)) * 128u +
          static_cast<uint32_t>(c_u4 << 3));
      const uint32_t row_stride = static_cast<uint32_t>(n_kv_heads) * 128u;
      const int32_t kp0 = kb_cur + ki0;
      const int32_t kp1 = kb_cur + ki1;
      off0 = (kp0 >= k_begin && kp0 < k_limit) ? (base_off + static_cast<uint32_t>(ki0) * row_stride) : 0xffffffffu;
      off1 = (kp1 >= k_begin && kp1 < k_limit) ? (base_off + static_cast<uint32_t>(ki1) * row_stride) : 0xffffffffu;
    } else {
      off0 = resolve_page_off(kb_cur, ki0, c_u4);
      off1 = resolve_page_off(kb_cur, ki1, c_u4);
    }
  };

  constexpr int32_t kPasses = (kPairs + kThreads - 1) / kThreads;  // 1 (384t/K32), 2 (192t/K32), 3 (192t/K64)
  uint32_t kv_off0[kPasses];
  uint32_t kv_off1[kPasses];

  for (int32_t kb = kb_start; kb < k_limit; kb += kKTile) {
    const int32_t kn = (k_limit - kb < kKTile) ? (k_limit - kb) : kKTile;

    // Resolve K/V page offsets and load K tile directly into sKV_a (zero extra k_pf VGPRs).
#pragma unroll
    for (int32_t p = 0; p < kPasses; ++p) {
      const int32_t pair = tid + p * kThreads;
      kv_off0[p] = 0xffffffffu;
      kv_off1[p] = 0xffffffffu;
      if (pair < kPairs) {
        resolve_pair_offsets(kb, pair, kv_off0[p], kv_off1[p]);
        const int32_t ki0 = (pair >> 4) << 1;
        const int32_t c_u4 = pair & 15;
        *sK_ptr(ki0, c_u4) = (kv_off0[p] != 0xffffffffu)
                                 ? *reinterpret_cast<const uint4*>(pool_k + kv_off0[p])
                                 : make_uint4(0u, 0u, 0u, 0u);
        *sK_ptr(ki0 + 1, c_u4) = (kv_off1[p] != 0xffffffffu)
                                     ? *reinterpret_cast<const uint4*>(pool_k + kv_off1[p])
                                     : make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();  // Barrier 1: sK ready (and previous sVt/sP dead when !kShareKV)

    float8 c_frag[kNumK16];
#pragma unroll
    for (int32_t k = 0; k < kNumK16; ++k) c_frag[k] = {0, 0, 0, 0, 0, 0, 0, 0};

    const bool warp_active = (w_rows > 0 && kb <= w_last_qpos && (kb + kn) > w_first_kstart);
    if (warp_active) {
#pragma unroll
      for (int32_t ks = 0; ks < 4; ++ks) {
        const int32_t cu_lo = (dh * 4 + ks) << 1;
        const int32_t cu_hi = cu_lo + 1;
#pragma unroll
        for (int32_t k = 0; k < kNumK16; ++k) {
          half16 b_frag;
          const int32_t rk = k * 16 + col;
          const uint4 blo = *sK_ptr(rk, cu_lo);
          const uint4 bhi = *sK_ptr(rk, cu_hi);
          __builtin_memcpy(&b_frag, &blo, 16);
          __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &bhi, 16);
          c_frag[k] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ks], b_frag, c_frag[k]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }

      if (dh == 0) {
#pragma unroll
        for (int32_t i = 4; i < 8; ++i) {
          const int32_t r_local = i * 2 + half_wave;
#pragma unroll
          for (int32_t k = 0; k < kNumK16; ++k) {
            sSP[qt_g][r_local].s[k * 16 + col] = c_frag[k][i];
          }
        }
      } else {
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
          const int32_t r_local = i * 2 + half_wave;
#pragma unroll
          for (int32_t k = 0; k < kNumK16; ++k) {
            sSP[qt_g][r_local].s[k * 16 + col] = c_frag[k][i];
          }
        }
      }
    }
    __syncthreads();  // Barrier 2: sSP.s ready AND sK dead!

    if (warp_active) {
      int32_t hw_sm = half_wave;
      int32_t col_sm = col;
#if defined(__HIPCC__)
      __asm__ volatile("" : "+v"(hw_sm), "+v"(col_sm));
#endif
      auto run_softmax_row = [&](auto idx_tag) __attribute__((always_inline)) {
        constexpr int32_t i = decltype(idx_tag)::value;
        const int32_t r_local = i * 2 + hw_sm;
        const int32_t qpos = w_first_qpos + r_local;
        const int32_t qkstart = (qpos - swa_window + 1 > 0) ? (qpos - swa_window + 1) : 0;
        const fp16_t* sr_row = &sR[g][qt * 16 + r_local][0];
        const uint4 sr0_h = *reinterpret_cast<const uint4*>(sr_row + 0);
        const uint4 sr1_h = *reinterpret_cast<const uint4*>(sr_row + 8);

        auto eval_rb_log2 = [&](int32_t dist) __attribute__((always_inline)) -> float {
          if (!use_f16_rb || dist < 0 || (!clamp_far_rel_bias && dist >= rel_extent)) return 0.0f;
          const int32_t d_idx = (dist < rel_extent) ? dist : (rel_extent - 1);
          const uint16_t* wf = rel_bias_w_f16 + static_cast<size_t>(d_idx) * 16u;
          const uint4 rw0 = *reinterpret_cast<const uint4*>(wf + 0);
          const uint4 rw1 = *reinterpret_cast<const uint4*>(wf + 8);
          float rb = 0.0f;
          rb = detail_dev::fdot2_u32(sr0_h.x, rw0.x, rb);
          rb = detail_dev::fdot2_u32(sr0_h.y, rw0.y, rb);
          rb = detail_dev::fdot2_u32(sr0_h.z, rw0.z, rb);
          rb = detail_dev::fdot2_u32(sr0_h.w, rw0.w, rb);
          rb = detail_dev::fdot2_u32(sr1_h.x, rw1.x, rb);
          rb = detail_dev::fdot2_u32(sr1_h.y, rw1.y, rb);
          rb = detail_dev::fdot2_u32(sr1_h.z, rw1.z, rb);
          rb = detail_dev::fdot2_u32(sr1_h.w, rw1.w, rb);
          return rb;
        };

        float s_arr[kNumK16];
        bool v_arr[kNumK16];
        float tmax = -INFINITY;
#pragma unroll
        for (int32_t k = 0; k < kNumK16; ++k) {
          const int32_t k_local = k * 16 + col_sm;
          const int32_t kp = kb + k_local;
          const bool valid = (r_local < w_rows) && (k_local < kn) && (kp >= qkstart) && (kp <= qpos);
          float sc = -INFINITY;
          if (valid) {
            const float dot = c_frag[k][i] + sSP[qt_g][r_local].s[k_local];
            sc = fmaf(dot, scale_log2e, eval_rb_log2(qpos - kp));
          }
          s_arr[k] = sc;
          v_arr[k] = valid;
          tmax = fmaxf(tmax, sc);
        }

        tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));

        float m_old = sSP[qt_g][r_local].m;
        float l_old = sSP[qt_g][r_local].l;
        float exp_old = 1.0f;
        if (tmax > m_old) {
          exp_old = isfinite(m_old) ? detail_dev::fast_exp2f(m_old - tmax) : 0.0f;
          l_old *= exp_old;
#pragma unroll
          for (int32_t db = 0; db < 4; ++db) o_acc[db][i] *= exp_old;
          m_old = tmax;
        }
        float tsum = 0.0f;
        const bool m_valid = isfinite(m_old);
#pragma unroll
        for (int32_t k = 0; k < kNumK16; ++k) {
          const float p = (v_arr[k] && m_valid) ? detail_dev::fast_exp2f(s_arr[k] - m_old) : 0.0f;
          tsum += p;
          sSP[qt_g][r_local].p[k * 16 + col_sm] = static_cast<fp16_t>(p);
        }
        tsum += __shfl_xor(tsum, 8, 16);
        tsum += __shfl_xor(tsum, 4, 16);
        tsum += __shfl_xor(tsum, 2, 16);
        tsum += __shfl_xor(tsum, 1, 16);
        if (col_sm == 0) {
          sSP[qt_g][r_local].m = m_old;
          sSP[qt_g][r_local].l = l_old + tsum;
          sSP[qt_g][r_local].exp_old = exp_old;
        }
        __builtin_amdgcn_sched_barrier(0);
      };

      if (dh == 0) {
        run_softmax_row(std::integral_constant<int32_t, 0>{});
        run_softmax_row(std::integral_constant<int32_t, 1>{});
        run_softmax_row(std::integral_constant<int32_t, 2>{});
        run_softmax_row(std::integral_constant<int32_t, 3>{});
      } else {
        run_softmax_row(std::integral_constant<int32_t, 4>{});
        run_softmax_row(std::integral_constant<int32_t, 5>{});
        run_softmax_row(std::integral_constant<int32_t, 6>{});
        run_softmax_row(std::integral_constant<int32_t, 7>{});
      }
    }

    // Transpose V into XOR-swizzled sVt (reusing dead sK when kShareKV == true!).
    {
      auto pack_lo = [](uint32_t a, uint32_t b) __attribute__((always_inline)) -> uint32_t {
        return (a & 0xFFFFu) | ((b & 0xFFFFu) << 16);
      };
      auto pack_hi = [](uint32_t a, uint32_t b) __attribute__((always_inline)) -> uint32_t {
        return (a >> 16) | (b & 0xFFFF0000u);
      };
#pragma unroll
      for (int32_t p = 0; p < kPasses; ++p) {
        const int32_t pair = tid + p * kThreads;
        if (pair < kPairs) {
          const int32_t ki0 = (pair >> 4) << 1;
          const int32_t kv_c = (pair & 15) << 3;
          const int32_t ku4 = ki0 >> 3;
          const int32_t k_sub = ki0 & 6;
          const uint4 vl = (kv_off0[p] != 0xffffffffu)
                               ? *reinterpret_cast<const uint4*>(pool_v + kv_off0[p])
                               : make_uint4(0u, 0u, 0u, 0u);
          const uint4 vh = (kv_off1[p] != 0xffffffffu)
                               ? *reinterpret_cast<const uint4*>(pool_v + kv_off1[p])
                               : make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint32_t*>(sVt_elem(kv_c + 0, (svt_swiz(kv_c + 0, ku4) << 3) + k_sub)) = pack_lo(vl.x, vh.x);
          *reinterpret_cast<uint32_t*>(sVt_elem(kv_c + 1, (svt_swiz(kv_c + 1, ku4) << 3) + k_sub)) = pack_hi(vl.x, vh.x);
          *reinterpret_cast<uint32_t*>(sVt_elem(kv_c + 2, (svt_swiz(kv_c + 2, ku4) << 3) + k_sub)) = pack_lo(vl.y, vh.y);
          *reinterpret_cast<uint32_t*>(sVt_elem(kv_c + 3, (svt_swiz(kv_c + 3, ku4) << 3) + k_sub)) = pack_hi(vl.y, vh.y);
          *reinterpret_cast<uint32_t*>(sVt_elem(kv_c + 4, (svt_swiz(kv_c + 4, ku4) << 3) + k_sub)) = pack_lo(vl.z, vh.z);
          *reinterpret_cast<uint32_t*>(sVt_elem(kv_c + 5, (svt_swiz(kv_c + 5, ku4) << 3) + k_sub)) = pack_hi(vl.z, vh.z);
          *reinterpret_cast<uint32_t*>(sVt_elem(kv_c + 6, (svt_swiz(kv_c + 6, ku4) << 3) + k_sub)) = pack_lo(vl.w, vh.w);
          *reinterpret_cast<uint32_t*>(sVt_elem(kv_c + 7, (svt_swiz(kv_c + 7, ku4) << 3) + k_sub)) = pack_hi(vl.w, vh.w);
        }
      }
    }
    __syncthreads();  // Barrier 3: sSP.p, sSP.exp_old, and sVt ready!

    const int32_t kb_next = kb + kKTile;
    if (warp_active) {
      if (dh == 0) {
#pragma unroll
        for (int32_t i = 4; i < 8; ++i) {
          const float eo = sSP[qt_g][i * 2 + half_wave].exp_old;
          if (eo != 1.0f) {
#pragma unroll
            for (int32_t db = 0; db < 4; ++db) o_acc[db][i] *= eo;
          }
        }
      } else {
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
          const float eo = sSP[qt_g][i * 2 + half_wave].exp_old;
          if (eo != 1.0f) {
#pragma unroll
            for (int32_t db = 0; db < 4; ++db) o_acc[db][i] *= eo;
          }
        }
      }

      auto run_pv_sub = [&](int32_t k_sub) __attribute__((always_inline)) {
        const int32_t p_base = k_sub * 16;
        const int32_t ku_base = k_sub * 2;
        half16 p_frag;
        const uint4 plo = *reinterpret_cast<const uint4*>(&sSP[qt_g][col].p[p_base]);
        const uint4 phi = *reinterpret_cast<const uint4*>(&sSP[qt_g][col].p[p_base + 8]);
        __builtin_memcpy(&p_frag, &plo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&p_frag) + 16, &phi, 16);
#pragma unroll
        for (int32_t db = 0; db < 4; ++db) {
          half16 v_frag;
          const int32_t d_col = d_base + db * 16 + col;
          const uint4 vlo = *reinterpret_cast<const uint4*>(sVt_elem(d_col, svt_swiz(d_col, ku_base) << 3));
          const uint4 vhi = *reinterpret_cast<const uint4*>(sVt_elem(d_col, svt_swiz(d_col, ku_base + 1) << 3));
          __builtin_memcpy(&v_frag, &vlo, 16);
          __builtin_memcpy(reinterpret_cast<char*>(&v_frag) + 16, &vhi, 16);
          o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[db]);
          __builtin_amdgcn_sched_barrier(0);
        }
      };

      run_pv_sub(0);
      if (kn > 16) run_pv_sub(1);
      if constexpr (kNumK16 > 2) {
        if (kn > 32) run_pv_sub(2);
        if (kn > 48) run_pv_sub(3);
      }
    }

    if constexpr (kShareKV) {
      if (kb_next < k_limit) {
        __syncthreads();  // Barrier 4: ensure all warps finished reading sVt before next sK overwrite.
      }
    }
  }

  // Final normalize + post-attention sigmoid gate store (both D-halves in parallel).
  if (w_rows > 0) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t r_local = i * 2 + half_wave;
      if (r_local < w_rows) {
        const int32_t r_abs = row_base + w_q + r_local;
        const size_t qh_off = (static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                               static_cast<size_t>(h)) * 128u;
        const float lv = sSP[qt_g][r_local].l;
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
#pragma unroll
        for (int32_t db = 0; db < 4; ++db) {
          const int32_t d = d_base + db * 16 + col;
          float val = o_acc[db][i] * inv_l;
          if (gate_in) val *= attn_sigmoid_f32(gate_in[qh_off + static_cast<size_t>(d)]);
          if (out_bf16) {
            out_bf16[qh_off + static_cast<size_t>(d)] = detail_dev::f32_to_bf16_rne(val);
          } else {
            out[qh_off + static_cast<size_t>(d)] = val;
          }
        }
      }
    }
  }
}

__global__ void __launch_bounds__(192, 3)
k_flash_attn_prefill_gqa3_q16_k32_swa_f16_opt(
    const AttentionRowDesc* __restrict__ rows,
    int32_t row_base,
    int32_t span_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ sink_logits,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ rel_bias_w_f16) {
  flash_attn_prefill_gqa3_swa_f16_opt_impl<16, 32, true>(
      rows, row_base, span_rows, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, sink_logits, gate_in, out, n_q_heads, n_kv_heads, head_dim,
      page_tokens, swa_window, swa_ring_tokens, rel_extent, clamp_far_rel_bias,
      r_clipped, rel_bias_w, out_bf16, rel_bias_w_f16);
}

__global__ void __launch_bounds__(192, 2)
k_flash_attn_prefill_gqa3_q16_k64_swa_f16_opt(
    const AttentionRowDesc* __restrict__ rows,
    int32_t row_base,
    int32_t span_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ sink_logits,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ rel_bias_w_f16) {
  flash_attn_prefill_gqa3_swa_f16_opt_impl<16, 64, true>(
      rows, row_base, span_rows, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, sink_logits, gate_in, out, n_q_heads, n_kv_heads, head_dim,
      page_tokens, swa_window, swa_ring_tokens, rel_extent, clamp_far_rel_bias,
      r_clipped, rel_bias_w, out_bf16, rel_bias_w_f16);
}

__global__ void __launch_bounds__(384, 2)
k_flash_attn_prefill_gqa3_q32_k32_swa_f16_opt(
    const AttentionRowDesc* __restrict__ rows,
    int32_t row_base,
    int32_t span_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ sink_logits,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ rel_bias_w_f16) {
  flash_attn_prefill_gqa3_swa_f16_opt_impl<32, 32, true>(
      rows, row_base, span_rows, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, sink_logits, gate_in, out, n_q_heads, n_kv_heads, head_dim,
      page_tokens, swa_window, swa_ring_tokens, rel_extent, clamp_far_rel_bias,
      r_clipped, rel_bias_w, out_bf16, rel_bias_w_f16);
}

// ---------------------------------------------------------------------------
// 3B. Global `tq4_i4` Staging & Prefill Attention Optimization
// ---------------------------------------------------------------------------

// Lane-0 scalar-broadcast TQ4 -> INT4 staging kernel:
//   - Keeps baseline 2-pass low-VGPR (<= 44) & compact-ISA (< 5 KiB) structure (vals hot in L1)
//   - Eliminates 31x redundant per-lane sk/sv global loads via lane-0 load + __shfl broadcast
// Grid: (ceil(tokens / 64), KV, 1), Block: 256 (8 Wave32 warps).
__global__ void __launch_bounds__(256) k_stage_tq4_heads_i4_opt(
    const int32_t* __restrict__ pt,
    const uint16_t* __restrict__ keys,
    const uint16_t* __restrict__ vals,
    const uint16_t* __restrict__ sk,
    const uint16_t* __restrict__ sv,
    uint16_t* __restrict__ dst_k_i4,
    float* __restrict__ dst_k_sc,
    uint4* __restrict__ dst_vt_i4,
    float* __restrict__ dst_v_blk_sc,
    int32_t tokens) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const float tq4_lut = tq_kv::dev_tq4_lut_init(lane);
  const int32_t blk64 = static_cast<int32_t>(blockIdx.x);
  const int32_t n_blk64 = static_cast<int32_t>(gridDim.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t n_kv_heads = static_cast<int32_t>(gridDim.y);
  const int32_t t_base = blk64 * 64;
  const int32_t d4 = lane << 2;

  alignas(16) __shared__ uint16_t sV_tmp[64][33];  // 4,224 B (0-conflict transpose)
  alignas(16) __shared__ float sV_max[8];

  const int32_t phys = (t_base < tokens) ? pt[blk64] : -1;
  float v_wave_max = 0.0f;

  // Pass 1: stage K_i4 + K_sc, and compute exact block64 absmax of V (non-unrolled for compact ISA).
  for (int32_t sub = 0; sub < 8; ++sub) {
    const int32_t tl = wave * 8 + sub;
    const int32_t t = t_base + tl;
    if (t >= tokens || phys < 0) {
      if (t < tokens) {
        const size_t tok_idx = static_cast<size_t>(h) * static_cast<size_t>(tokens) + static_cast<size_t>(t);
        dst_k_i4[tok_idx * 32u + static_cast<size_t>(lane)] = 0u;
        if (lane == 0) dst_k_sc[tok_idx] = 0.0f;
      }
      continue;
    }
    const size_t tok_idx = static_cast<size_t>(h) * static_cast<size_t>(tokens) + static_cast<size_t>(t);
    const size_t src =
        (static_cast<size_t>(phys) * 64u + static_cast<size_t>(tl)) * static_cast<size_t>(n_kv_heads) +
        static_cast<size_t>(h);
    float k_sc_raw = 0.0f;
    float v_sc_raw = 0.0f;
    if (lane == 0) {
      k_sc_raw = __half2float(*reinterpret_cast<const __half*>(sk + src));
      v_sc_raw = __half2float(*reinterpret_cast<const __half*>(sv + src));
    }
    v_sc_raw = __shfl(v_sc_raw, 0, 32);

    const uint16_t k_pack4 = *reinterpret_cast<const uint16_t*>(
        reinterpret_cast<const uint8_t*>(keys) + src * 64u + static_cast<size_t>(d4 >> 1));
    const float4 kf = tq_kv::dev_tq4_unpack4_lut_f32(k_pack4, tq4_lut, 1.0f);
    uint16_t kq16 = 0u;
    float ksc_u = 0.0f;
    tq_kv::dev_i4_blk128_quant_wave32(kf, lane, kq16, ksc_u);
    dst_k_i4[tok_idx * 32u + static_cast<size_t>(lane)] = kq16;
    if (lane == 0) dst_k_sc[tok_idx] = ksc_u * k_sc_raw;

    const uint16_t v_pack4 = *reinterpret_cast<const uint16_t*>(
        reinterpret_cast<const uint8_t*>(vals) + src * 64u + static_cast<size_t>(d4 >> 1));
    const float4 vf = tq_kv::dev_tq4_unpack4_lut_f32(v_pack4, tq4_lut, v_sc_raw);
    v_wave_max = fmaxf(v_wave_max, fmaxf(fmaxf(fabsf(vf.x), fabsf(vf.y)), fmaxf(fabsf(vf.z), fabsf(vf.w))));
  }
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    v_wave_max = fmaxf(v_wave_max, __shfl_xor(v_wave_max, off, 32));
  }
  if (lane == 0) sV_max[wave] = v_wave_max;
  __syncthreads();

  float v_blk_max = 0.0f;
#pragma unroll
  for (int32_t w = 0; w < 8; ++w) v_blk_max = fmaxf(v_blk_max, sV_max[w]);
  const float inv_v = (v_blk_max > 1e-30f) ? (7.0f / v_blk_max) : 0.0f;
  if (tid == 0) {
    dst_v_blk_sc[static_cast<size_t>(h) * static_cast<size_t>(n_blk64) + static_cast<size_t>(blk64)] =
        v_blk_max * (1.0f / 7.0f);
  }

  // Pass 2: quantize all 64 V tokens to shared block64 INT4 [-7..+7] into sV_tmp (vals hot in L1).
  for (int32_t sub = 0; sub < 8; ++sub) {
    const int32_t tl = wave * 8 + sub;
    const int32_t t = t_base + tl;
    uint16_t vq16 = 0u;
    if (t < tokens && phys >= 0) {
      const size_t src =
          (static_cast<size_t>(phys) * 64u + static_cast<size_t>(tl)) * static_cast<size_t>(n_kv_heads) +
          static_cast<size_t>(h);
      float v_sc_raw = 0.0f;
      if (lane == 0) v_sc_raw = __half2float(*reinterpret_cast<const __half*>(sv + src));
      v_sc_raw = __shfl(v_sc_raw, 0, 32);
      const uint16_t v_pack4 = *reinterpret_cast<const uint16_t*>(
          reinterpret_cast<const uint8_t*>(vals) + src * 64u + static_cast<size_t>(d4 >> 1));
      const float4 vf = tq_kv::dev_tq4_unpack4_lut_f32(v_pack4, tq4_lut, v_sc_raw);
      const uint32_t q0 = static_cast<uint32_t>(__float2int_rn(fmaxf(-7.0f, fminf(7.0f, vf.x * inv_v)))) & 0xfu;
      const uint32_t q1 = static_cast<uint32_t>(__float2int_rn(fmaxf(-7.0f, fminf(7.0f, vf.y * inv_v)))) & 0xfu;
      const uint32_t q2 = static_cast<uint32_t>(__float2int_rn(fmaxf(-7.0f, fminf(7.0f, vf.z * inv_v)))) & 0xfu;
      const uint32_t q3 = static_cast<uint32_t>(__float2int_rn(fmaxf(-7.0f, fminf(7.0f, vf.w * inv_v)))) & 0xfu;
      vq16 = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
    }
    sV_tmp[tl][lane] = vq16;
  }
  __syncthreads();

  // Transpose sV_tmp[64][128 nibbles] -> dst_vt_i4[h][blk64][128][2 uint4s].
  const int32_t d = tid >> 1;          // 0..127
  const int32_t half32 = tid & 1;      // 0..1
  const int32_t d_word = d >> 2;       // 0..31
  const uint32_t d_sh = static_cast<uint32_t>((d & 3) * 4);
  const int32_t k0 = half32 * 32;
  uint32_t w[4] = {0u, 0u, 0u, 0u};
#pragma unroll
  for (int32_t iw = 0; iw < 4; ++iw) {
    uint32_t acc = 0u;
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      const uint32_t nib = (static_cast<uint32_t>(sV_tmp[k0 + iw * 8 + j][d_word]) >> d_sh) & 0xfu;
      acc |= (nib << (j * 4));
    }
    w[iw] = acc;
  }
  const size_t dst_idx =
      ((static_cast<size_t>(h) * static_cast<size_t>(n_blk64) + static_cast<size_t>(blk64)) * 128u +
       static_cast<size_t>(d)) * 2u + static_cast<size_t>(half32);
  dst_vt_i4[dst_idx] = make_uint4(w[0], w[1], w[2], w[3]);
}

// Optimized Full-INT4 Global Prefill Attention supporting both:
//   - kGqa=3, kQTile=32 (192t, 20,736 B LDS)
//   - kGqa=3, kQTile=64 (384t, 29,952 B LDS <= 32 KiB, 2x fewer KV reads, balanced 1-uint4 prefetch)
//   - kGqa=6, kQTile=16 (192t, 20,736 B LDS)
template <int32_t kGqa, int32_t kQTile>
__device__ __forceinline__ void flash_attn_prefill_gqa_k64_tq4_i4_opt_impl(
    const AttentionRowDesc* __restrict__ rows,
    int32_t row_base,
    int32_t span_rows,
    const float* __restrict__ q_in,
    const uint4* __restrict__ k_i4,
    const float* __restrict__ k_sc,
    const uint4* __restrict__ vt_i4,
    const float* __restrict__ v_blk_sc,
    int32_t kv_tokens_stride,
    int32_t kv_blk64_stride,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ sink_logits,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    uint16_t* __restrict__ out_bf16) {
  static_assert(kGqa == 3 || kGqa == 6, "kGqa must be 3 or 6");
  static_assert((kGqa == 3 && (kQTile == 32 || kQTile == 64)) || (kGqa == 6 && kQTile == 16),
                "Unsupported (kGqa, kQTile)");
  constexpr int32_t kWarps = (kQTile == 64) ? 12 : 6;
  constexpr int32_t kThreads = kWarps * 32;
  constexpr int32_t kSpStride = (kQTile == 64) ? 32 : 48;  // 29,952 B LDS (<= 32 KiB) for Q=64, 20,736 B for Q=32

  int32_t kv_h = static_cast<int32_t>(blockIdx.x);
  int32_t q_tile = static_cast<int32_t>(blockIdx.y);
  // Proven 8-tile KV-head swizzle + longest-tile-first dispatch.
  if (n_q_heads == kGqa * 8 && n_kv_heads == 8 && gridDim.x == 8) {
    const int32_t tiles = static_cast<int32_t>(gridDim.y);
    if (tiles >= 8) {
      if (q_tile < (tiles & ~7)) {
        const int32_t group = q_tile & 7;
        q_tile = (q_tile & ~7) + kv_h;
        kv_h = group;
      }
      q_tile = tiles - 1 - q_tile;
    }
  }

  const int32_t wg_q = q_tile * kQTile;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t q_sub = (kGqa == 3) ? (wave / 3) : 0;
  const int32_t g_head = (kGqa == 3) ? (wave - q_sub * 3) : wave;
  const int32_t w_q = wg_q + q_sub * 16;
  const int32_t h = kv_h * kGqa + g_head;
  if (wg_q >= span_rows || kv_h >= n_kv_heads) return;

  using float8 = kps::keel::gpu_compat::f32_vec8_t;
  using i32_vec2_t = kps::keel::gpu_compat::i32_vec2_t;
  using i32_vec8_t = kps::keel::gpu_compat::i32_vec8_t;

  struct alignas(16) GqaI4Smem {
    uint4 sQ[kWarps][16][4];
    uint4 sK[64][4];
    float sK_sc[64];
    uint2 sVt[128][4];
    uint8_t sP[kWarps][16][kSpStride];
    float sQ_sc[kWarps][16];
    float sM[kWarps][16];
    float sL[kWarps][16];
    float sP_sc[kWarps][16];
#if defined(__CUDACC__)
    float sExpOld[kWarps][16];
#endif
  };
  alignas(16) __shared__ GqaI4Smem sm;

  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2e = rsqrtf(128.0f) * kLog2E;

  const int32_t wg_rows = ((span_rows - wg_q) < kQTile) ? (span_rows - wg_q) : kQTile;
  const int32_t w_rows =
      (h < n_q_heads && w_q < span_rows) ? (((span_rows - w_q) < 16) ? (span_rows - w_q) : 16) : 0;
  const int32_t w_first_qpos = (w_rows > 0) ? rows[row_base + w_q].pos : 0;
  const int32_t wg_last_qpos = rows[row_base + wg_q + wg_rows - 1].pos;
  const int32_t k_limit = wg_last_qpos + 1;
  const int32_t col = lane & 15;
  const int32_t half_wave = lane >> 4;

  // Quantize wave's 16 Q-rows directly into swizzled sm.sQ[wave][r][q ^ (r & 3)].
  {
    const int32_t d4 = lane << 2;
    const int32_t q_lane = lane >> 3;
    const int32_t sub_lane = lane & 7;
    for (int32_t r = 0; r < 16; ++r) {
      uint16_t q16 = 0u;
      float qsc = 0.0f;
      if (r < w_rows) {
        const int32_t r_abs = row_base + w_q + r;
        const float* q_ptr =
            q_in + (static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                    static_cast<size_t>(h)) * 128u;
        const float4 qv = *reinterpret_cast<const float4*>(q_ptr + d4);
        tq_kv::dev_i4_blk128_quant_wave32(qv, lane, q16, qsc);
      }
      reinterpret_cast<uint16_t*>(&sm.sQ[wave][r][q_lane ^ (r & 3)])[sub_lane] = q16;
      if (lane == 0) {
        sm.sQ_sc[wave][r] = qsc * scale_log2e;
        if (r < w_rows && sink_logits) {
          const int32_t r_abs = row_base + w_q + r;
          sm.sM[wave][r] = sink_logits[static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                                       static_cast<size_t>(h)] * kLog2E;
          sm.sL[wave][r] = 1.0f;
        } else {
          sm.sM[wave][r] = -INFINITY;
          sm.sL[wave][r] = 0.0f;
        }
      }
    }
  }
  __syncthreads();

  float8 o_acc[8];
#pragma unroll
  for (int32_t db = 0; db < 8; ++db) o_acc[db] = float8{0, 0, 0, 0, 0, 0, 0, 0};

  const bool inline_rel_bias = (rel_bias_preproj == nullptr && r_clipped != nullptr && rel_bias_w != nullptr);

  const size_t head_tok_base = static_cast<size_t>(kv_h) * static_cast<size_t>(kv_tokens_stride);
  const size_t head_blk_base = static_cast<size_t>(kv_h) * static_cast<size_t>(kv_blk64_stride);
  const uint4* k_i4_head = k_i4 + head_tok_base * 4u;
  const float* k_sc_head = k_sc + head_tok_base;
  const uint4* vt_i4_head = vt_i4 + head_blk_base * 256u;
  const float* v_blk_sc_head = v_blk_sc + head_blk_base;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  // Prefetch blk 0 K_i4 + K_sc (balanced 1-uint4/thread for kThreads=384, 2-pass for kThreads=192).
  uint4 k_pf_a = z4, k_pf_b = z4;
  float ksc_pf = 0.0f;
  {
    if constexpr (kThreads == 384) {
      if (tid < 256) {
        const int32_t ki = tid >> 2;
        if (ki < k_limit) k_pf_a = k_i4_head[static_cast<size_t>(ki) * 4u + static_cast<size_t>(tid & 3)];
      } else if (tid < 320) {
        const int32_t ki = tid - 256;
        if (ki < k_limit) ksc_pf = k_sc_head[ki];
      }
    } else {
      const int32_t ki_a = tid >> 2;
      if (ki_a < k_limit) k_pf_a = k_i4_head[static_cast<size_t>(ki_a) * 4u + static_cast<size_t>(tid & 3)];
      if (tid < 64) {
        const int32_t idx_b = tid + 192;
        const int32_t ki_b = idx_b >> 2;
        if (ki_b < k_limit) k_pf_b = k_i4_head[static_cast<size_t>(ki_b) * 4u + static_cast<size_t>(idx_b & 3)];
      } else if (tid < 128) {
        const int32_t ki = tid - 64;
        if (ki < k_limit) ksc_pf = k_sc_head[ki];
      }
    }
  }

  auto pack8_lo = [](uint32_t lo4, uint32_t hi4) __attribute__((always_inline)) -> int32_t {
    const uint32_t p0 = (lo4 & 0x000f000fu) | ((lo4 & 0x0f000f00u) >> 4u);
    const uint32_t p1 = (hi4 & 0x000f000fu) | ((hi4 & 0x0f000f00u) >> 4u);
    return static_cast<int32_t>((p0 & 0xffu) | ((p0 >> 8u) & 0xff00u) |
                                ((p1 & 0xffu) << 16u) | ((p1 & 0xff0000u) << 8u));
  };
  auto pack8_hi = [](uint32_t lo4, uint32_t hi4) __attribute__((always_inline)) -> int32_t {
    const uint32_t p0 = ((lo4 >> 4u) & 0x000f000fu) | ((lo4 & 0xf000f000u) >> 8u);
    const uint32_t p1 = ((hi4 >> 4u) & 0x000f000fu) | ((hi4 & 0xf000f000u) >> 8u);
    return static_cast<int32_t>((p0 & 0xffu) | ((p0 >> 8u) & 0xff00u) |
                                ((p1 & 0xffu) << 16u) | ((p1 & 0xff0000u) << 8u));
  };

  for (int32_t kb = 0; kb < k_limit; kb += 64) {
    const int32_t blk64 = kb >> 6;
    const int32_t kn = (k_limit - kb < 64) ? (k_limit - kb) : 64;

    if constexpr (kThreads == 384) {
      if (tid < 256) {
        const int32_t ki = tid >> 2;
        sm.sK[ki][(tid & 3) ^ (ki & 3)] = k_pf_a;
      } else if (tid < 320) {
        sm.sK_sc[tid - 256] = ksc_pf;
      }
    } else {
      const int32_t ki_a = tid >> 2;
      sm.sK[ki_a][(tid & 3) ^ (ki_a & 3)] = k_pf_a;
      if (tid < 64) {
        const int32_t idx_b = tid + 192;
        const int32_t ki_b = idx_b >> 2;
        sm.sK[ki_b][(idx_b & 3) ^ (ki_b & 3)] = k_pf_b;
      } else if (tid < 128) {
        sm.sK_sc[tid - 64] = ksc_pf;
      }
    }
    __syncthreads();  // Barrier 1: sK + sK_sc ready AND previous sVt dead.

    // Overlap Vt_i4 loads with QK^T WMMA!
    uint4 vt_pf_a = z4, vt_pf_b = z4;
    if constexpr (kThreads == 384) {
      if (tid < 256) vt_pf_a = vt_i4_head[static_cast<size_t>(blk64) * 256u + static_cast<size_t>(tid)];
    } else {
      vt_pf_a = vt_i4_head[static_cast<size_t>(blk64) * 256u + static_cast<size_t>(tid)];
      if (tid < 64) {
        vt_pf_b = vt_i4_head[static_cast<size_t>(blk64) * 256u + static_cast<size_t>(tid + 192)];
      }
    }
    const float v_sc_blk_div15 = v_blk_sc_head[blk64] * (1.0f / 15.0f);

    // 1) QK^T (signed i4 x i4 on INT4 Tensor Core: gfx1151 110.8 TOPS / sm_86 284 TOPS).
    i32_vec8_t c0 = {}, c1 = {}, c2 = {}, c3 = {};
    const int32_t sw_c = col & 3;
#pragma unroll 1
    for (int32_t q = 0; q < 4; ++q) {
      const int32_t sq = q ^ sw_c;
      const uint4 aq = sm.sQ[wave][col][sq];
      kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, aq, true, sm.sK[0 + col][sq], c0);
      kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, aq, true, sm.sK[16 + col][sq], c1);
      kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, aq, true, sm.sK[32 + col][sq], c2);
      kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(true, aq, true, sm.sK[48 + col][sq], c3);
    }
    c0 = kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_finish(c0);
    c1 = kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_finish(c1);
    c2 = kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_finish(c2);
    c3 = kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_finish(c3);

    // Store Vt_i4 into sm.sVt now (already dead at Barrier 1).
    if constexpr (kThreads == 384) {
      if (tid < 256) {
        const int32_t d_a = tid >> 1;
        const int32_t sw_d_a = (d_a >> 2) & 3;
        const int32_t ks0_a = (tid & 1) * 2;
        sm.sVt[d_a][ks0_a ^ sw_d_a] = make_uint2(vt_pf_a.x, vt_pf_a.y);
        sm.sVt[d_a][(ks0_a + 1) ^ sw_d_a] = make_uint2(vt_pf_a.z, vt_pf_a.w);
      }
    } else {
      const int32_t d_a = tid >> 1;
      const int32_t sw_d_a = (d_a >> 2) & 3;
      const int32_t ks0_a = (tid & 1) * 2;
      sm.sVt[d_a][ks0_a ^ sw_d_a] = make_uint2(vt_pf_a.x, vt_pf_a.y);
      sm.sVt[d_a][(ks0_a + 1) ^ sw_d_a] = make_uint2(vt_pf_a.z, vt_pf_a.w);
      if (tid < 64) {
        const int32_t idx_b = tid + 192;
        const int32_t d_b = idx_b >> 1;
        const int32_t sw_d_b = (d_b >> 2) & 3;
        const int32_t ks0_b = (idx_b & 1) * 2;
        sm.sVt[d_b][ks0_b ^ sw_d_b] = make_uint2(vt_pf_b.x, vt_pf_b.y);
        sm.sVt[d_b][(ks0_b + 1) ^ sw_d_b] = make_uint2(vt_pf_b.z, vt_pf_b.w);
      }
    }
    __builtin_amdgcn_sched_barrier(0);

    // 2) Online softmax with tile-local u4 [0..15] quantization.
    const bool far_unmasked =
        (w_rows > 0) && (kn == 64) && !clamp_far_rel_bias &&
        (kb + 63 <= w_first_qpos) && ((w_first_qpos - (kb + 63)) >= rel_extent);

    int32_t hw_sm = half_wave;
    int32_t col_sm = col;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(hw_sm), "+v"(col_sm));
#endif

    auto finish_softmax_row = [&](auto idx_tag, float s0, bool v0, float s1, bool v1,
                                  float s2, bool v2, float s3, bool v3)
        __attribute__((always_inline)) {
      constexpr int32_t i = decltype(idx_tag)::value;
      const int32_t r_local = i * 2 + hw_sm;
      float tmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));

      const bool has_valid = isfinite(tmax);
      float m_old = sm.sM[wave][r_local];
      float l_old = sm.sL[wave][r_local];
      float exp_tile = 0.0f;
#if defined(__CUDACC__)
      float exp_old_save = 1.0f;
      if (has_valid) {
        if (tmax > m_old) {
          exp_old_save = isfinite(m_old) ? detail_dev::fast_exp2f(m_old - tmax) : 0.0f;
          l_old *= exp_old_save;
          m_old = tmax;
          exp_tile = 1.0f;
        } else {
          exp_tile = detail_dev::fast_exp2f(tmax - m_old);
        }
      }
#else
      if (has_valid) {
        if (tmax > m_old) {
          const float exp_old = isfinite(m_old) ? detail_dev::fast_exp2f(m_old - tmax) : 0.0f;
          l_old *= exp_old;
#pragma unroll
          for (int32_t db = 0; db < 8; ++db) o_acc[db][i] *= exp_old;
          m_old = tmax;
          exp_tile = 1.0f;
        } else {
          exp_tile = detail_dev::fast_exp2f(tmax - m_old);
        }
      }
#endif
      const float p0 = (v0 && has_valid) ? detail_dev::fast_exp2f(s0 - tmax) : 0.0f;
      const float p1 = (v1 && has_valid) ? detail_dev::fast_exp2f(s1 - tmax) : 0.0f;
      const float p2 = (v2 && has_valid) ? detail_dev::fast_exp2f(s2 - tmax) : 0.0f;
      const float p3 = (v3 && has_valid) ? detail_dev::fast_exp2f(s3 - tmax) : 0.0f;
      float tsum = (p0 + p1) + (p2 + p3);
      tsum += __shfl_xor(tsum, 8, 16);
      tsum += __shfl_xor(tsum, 4, 16);
      tsum += __shfl_xor(tsum, 2, 16);
      tsum += __shfl_xor(tsum, 1, 16);
      const uint32_t q0 = static_cast<uint32_t>(__float2int_rn(15.0f * p0));
      const uint32_t q1 = static_cast<uint32_t>(__float2int_rn(15.0f * p1));
      const uint32_t q2 = static_cast<uint32_t>(__float2int_rn(15.0f * p2));
      const uint32_t q3 = static_cast<uint32_t>(__float2int_rn(15.0f * p3));
      sm.sP[wave][r_local][0 + col_sm] = static_cast<uint8_t>(q0 | (q1 << 4u));
      sm.sP[wave][r_local][16 + col_sm] = static_cast<uint8_t>(q2 | (q3 << 4u));
      if (col_sm == 0) {
        sm.sM[wave][r_local] = m_old;
        sm.sL[wave][r_local] = fmaf(tsum, exp_tile, l_old);
        sm.sP_sc[wave][r_local] = exp_tile * v_sc_blk_div15;
#if defined(__CUDACC__)
        sm.sExpOld[wave][r_local] = exp_old_save;
#endif
      }
      __builtin_amdgcn_sched_barrier(0);
    };

    if (far_unmasked) {
      auto do_far = [&](auto idx_tag) __attribute__((always_inline)) {
        constexpr int32_t i = decltype(idx_tag)::value;
        const int32_t r_local = i * 2 + hw_sm;
        float s0 = -INFINITY, s1 = -INFINITY, s2 = -INFINITY, s3 = -INFINITY;
        bool v0 = false, v1 = false, v2 = false, v3 = false;
        if (r_local < w_rows) {
          const float qsc = sm.sQ_sc[wave][r_local];
          v0 = v1 = v2 = v3 = true;
          s0 = static_cast<float>(c0[i]) * (qsc * sm.sK_sc[0 + col_sm]);
          s1 = static_cast<float>(c1[i]) * (qsc * sm.sK_sc[16 + col_sm]);
          s2 = static_cast<float>(c2[i]) * (qsc * sm.sK_sc[32 + col_sm]);
          s3 = static_cast<float>(c3[i]) * (qsc * sm.sK_sc[48 + col_sm]);
        }
        finish_softmax_row(idx_tag, s0, v0, s1, v1, s2, v2, s3, v3);
      };
      do_far(std::integral_constant<int32_t, 0>{});
      do_far(std::integral_constant<int32_t, 1>{});
      do_far(std::integral_constant<int32_t, 2>{});
      do_far(std::integral_constant<int32_t, 3>{});
      do_far(std::integral_constant<int32_t, 4>{});
      do_far(std::integral_constant<int32_t, 5>{});
      do_far(std::integral_constant<int32_t, 6>{});
      do_far(std::integral_constant<int32_t, 7>{});
    } else {
      auto eval_near = [&](int32_t r_local, int32_t qpos, float qsc, const float* sr_row,
                           int32_t k_off, int32_t ci)
          __attribute__((always_inline)) -> float {
        const int32_t k_local = k_off + col_sm;
        const int32_t kp = kb + k_local;
        if (r_local >= w_rows || k_local >= kn || kp > qpos) return -INFINITY;
        float s = static_cast<float>(ci) * (qsc * sm.sK_sc[k_local]);
        const int32_t dist = qpos - kp;
        if (inline_rel_bias) {
          if (dist >= 0 && (clamp_far_rel_bias || dist < rel_extent)) {
            const int32_t d_idx = (dist < rel_extent) ? dist : (rel_extent - 1);
            const float* wd = rel_bias_w + static_cast<size_t>(d_idx) * 16u;
            float rb = 0.0f;
#pragma unroll 1
            for (int32_t c4 = 0; c4 < 16; c4 += 4) {
              const float4 rv = *reinterpret_cast<const float4*>(sr_row + c4);
              const float4 wv = *reinterpret_cast<const float4*>(wd + c4);
              rb = fmaf(rv.x, wv.x, fmaf(rv.y, wv.y, fmaf(rv.z, wv.z, fmaf(rv.w, wv.w, rb))));
            }
            s = fmaf(rb, kLog2E, s);
          }
        } else if (rel_bias_preproj != nullptr) {
          s += detail_dev::tq4_opt_fallback_rel_bias(
              row_base + w_q + r_local, h, n_q_heads, dist, rel_extent, clamp_far_rel_bias,
              rel_bias_preproj);
        }
        return s;
      };
      auto do_near = [&](auto idx_tag) __attribute__((always_inline)) {
        constexpr int32_t i = decltype(idx_tag)::value;
        const int32_t r_local = i * 2 + hw_sm;
        const int32_t qpos = w_first_qpos + r_local;
        const float qsc = sm.sQ_sc[wave][r_local];
        const float* sr_row =
            (inline_rel_bias && r_local < w_rows)
                ? (r_clipped + (static_cast<size_t>(row_base + w_q + r_local) *
                                    static_cast<size_t>(n_q_heads) +
                                static_cast<size_t>(h)) * 16u)
                : nullptr;
        const float s0 = eval_near(r_local, qpos, qsc, sr_row, 0, c0[i]);
        const float s1 = eval_near(r_local, qpos, qsc, sr_row, 16, c1[i]);
        const float s2 = eval_near(r_local, qpos, qsc, sr_row, 32, c2[i]);
        const float s3 = eval_near(r_local, qpos, qsc, sr_row, 48, c3[i]);
        finish_softmax_row(idx_tag, s0, isfinite(s0), s1, isfinite(s1), s2, isfinite(s2), s3, isfinite(s3));
      };
      do_near(std::integral_constant<int32_t, 0>{});
      do_near(std::integral_constant<int32_t, 1>{});
      do_near(std::integral_constant<int32_t, 2>{});
      do_near(std::integral_constant<int32_t, 3>{});
      do_near(std::integral_constant<int32_t, 4>{});
      do_near(std::integral_constant<int32_t, 5>{});
      do_near(std::integral_constant<int32_t, 6>{});
      do_near(std::integral_constant<int32_t, 7>{});
    }

    __syncthreads();  // Barrier 2: sVt and sP ready AND sK/sK_sc dead.

    // Overlap next tile's K_i4 + K_sc prefetch with INT4 PV WMMA!
    k_pf_a = z4;
    k_pf_b = z4;
    ksc_pf = 0.0f;
    const int32_t kb_next = kb + 64;
    if (kb_next < k_limit) {
      if constexpr (kThreads == 384) {
        if (tid < 256) {
          const int32_t ki = tid >> 2;
          if (kb_next + ki < k_limit) {
            k_pf_a = k_i4_head[static_cast<size_t>(kb_next + ki) * 4u + static_cast<size_t>(tid & 3)];
          }
        } else if (tid < 320) {
          const int32_t ki = tid - 256;
          if (kb_next + ki < k_limit) ksc_pf = k_sc_head[kb_next + ki];
        }
      } else {
        const int32_t ki_a = tid >> 2;
        if (kb_next + ki_a < k_limit) {
          k_pf_a = k_i4_head[static_cast<size_t>(kb_next + ki_a) * 4u + static_cast<size_t>(tid & 3)];
        }
        if (tid < 64) {
          const int32_t idx_b = tid + 192;
          const int32_t ki_b = idx_b >> 2;
          if (kb_next + ki_b < k_limit) {
            k_pf_b = k_i4_head[static_cast<size_t>(kb_next + ki_b) * 4u + static_cast<size_t>(idx_b & 3)];
          }
        } else if (tid < 128) {
          const int32_t ki = tid - 64;
          if (kb_next + ki < k_limit) ksc_pf = k_sc_head[kb_next + ki];
        }
      }
    }

    // 3) PV (unsigned u4 x signed i4 on INT4 Tensor Core, 0-conflict 8B LDS reads).
    {
#if defined(__CUDACC__)
      const int32_t gid = lane >> 2;
      const int32_t tid4 = lane & 3;
      const float eo_lo = sm.sExpOld[wave][gid];
      const float eo_hi = sm.sExpOld[wave][gid + 8];
      const float psc_lo = sm.sP_sc[wave][gid];
      const float psc_hi = sm.sP_sc[wave][gid + 8];
      const int32_t pair_off = (tid4 & 1) << 3;
      const uint2 p01_0 = *reinterpret_cast<const uint2*>(&sm.sP[wave][gid][pair_off]);
      const uint2 p01_1 = *reinterpret_cast<const uint2*>(&sm.sP[wave][gid + 8][pair_off]);
      const uint2 p23_0 = *reinterpret_cast<const uint2*>(&sm.sP[wave][gid][16 + pair_off]);
      const uint2 p23_1 = *reinterpret_cast<const uint2*>(&sm.sP[wave][gid + 8][16 + pair_off]);
      const uint32_t a0_01 = static_cast<uint32_t>(
          (tid4 < 2) ? pack8_lo(p01_0.x, p01_0.y) : pack8_hi(p01_0.x, p01_0.y));
      const uint32_t a1_01 = static_cast<uint32_t>(
          (tid4 < 2) ? pack8_lo(p01_1.x, p01_1.y) : pack8_hi(p01_1.x, p01_1.y));
      const uint32_t a0_23 = static_cast<uint32_t>(
          (tid4 < 2) ? pack8_lo(p23_0.x, p23_0.y) : pack8_hi(p23_0.x, p23_0.y));
      const uint32_t a1_23 = static_cast<uint32_t>(
          (tid4 < 2) ? pack8_lo(p23_1.x, p23_1.y) : pack8_hi(p23_1.x, p23_1.y));
      const int32_t q_slot0 = tid4 >> 1;
      const int32_t q_slot1 = 2 + q_slot0;
      const bool take_y = ((tid4 & 1) != 0);
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        const int32_t d0 = db * 16 + gid;
        const int32_t d1 = d0 + 8;
        const int32_t sw0 = (d0 >> 2) & 3;
        const int32_t sw1 = (d1 >> 2) & 3;
        i32_vec8_t tpv = {};
        const uint2 v0_lo = sm.sVt[d0][q_slot0 ^ sw0];
        const uint2 v0_hi = sm.sVt[d1][q_slot0 ^ sw1];
        ampere_mma_u4_s4_16x16x32_acc(
            a0_01, a1_01, take_y ? v0_lo.y : v0_lo.x, take_y ? v0_hi.y : v0_hi.x, tpv);
        const uint2 v1_lo = sm.sVt[d0][q_slot1 ^ sw0];
        const uint2 v1_hi = sm.sVt[d1][q_slot1 ^ sw1];
        ampere_mma_u4_s4_16x16x32_acc(
            a0_23, a1_23, take_y ? v1_lo.y : v1_lo.x, take_y ? v1_hi.y : v1_hi.x, tpv);
        o_acc[db].v[0] = fmaf(psc_lo, static_cast<float>(tpv.v[0]), o_acc[db].v[0] * eo_lo);
        o_acc[db].v[1] = fmaf(psc_lo, static_cast<float>(tpv.v[1]), o_acc[db].v[1] * eo_lo);
        o_acc[db].v[2] = fmaf(psc_hi, static_cast<float>(tpv.v[2]), o_acc[db].v[2] * eo_hi);
        o_acc[db].v[3] = fmaf(psc_hi, static_cast<float>(tpv.v[3]), o_acc[db].v[3] * eo_hi);
        o_acc[db].v[4] = fmaf(psc_lo, static_cast<float>(tpv.v[4]), o_acc[db].v[4] * eo_lo);
        o_acc[db].v[5] = fmaf(psc_lo, static_cast<float>(tpv.v[5]), o_acc[db].v[5] * eo_lo);
        o_acc[db].v[6] = fmaf(psc_hi, static_cast<float>(tpv.v[6]), o_acc[db].v[6] * eo_hi);
        o_acc[db].v[7] = fmaf(psc_hi, static_cast<float>(tpv.v[7]), o_acc[db].v[7] * eo_hi);
      }
#else
      const uint4 pb01 = *reinterpret_cast<const uint4*>(&sm.sP[wave][col][0]);
      const uint4 pb23 = *reinterpret_cast<const uint4*>(&sm.sP[wave][col][16]);
      const uint4 pf01 = make_uint4(
          static_cast<uint32_t>(pack8_lo(pb01.x, pb01.y)),
          static_cast<uint32_t>(pack8_lo(pb01.z, pb01.w)),
          static_cast<uint32_t>(pack8_hi(pb01.x, pb01.y)),
          static_cast<uint32_t>(pack8_hi(pb01.z, pb01.w)));
      const uint4 pf23 = make_uint4(
          static_cast<uint32_t>(pack8_lo(pb23.x, pb23.y)),
          static_cast<uint32_t>(pack8_lo(pb23.z, pb23.w)),
          static_cast<uint32_t>(pack8_hi(pb23.x, pb23.y)),
          static_cast<uint32_t>(pack8_hi(pb23.z, pb23.w)));
      float p_sc[8];
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) p_sc[i] = sm.sP_sc[wave][i * 2 + half_wave];
      const int32_t sw_d = (col >> 2) & 3;
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        const int32_t d_col = db * 16 + col;
        i32_vec8_t tpv = {};
        const uint2 v0 = sm.sVt[d_col][0 ^ sw_d];
        const uint2 v1 = sm.sVt[d_col][1 ^ sw_d];
        kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(
            false, pf01, true, make_uint4(v0.x, v0.y, v1.x, v1.y), tpv);
        const uint2 v2 = sm.sVt[d_col][2 ^ sw_d];
        const uint2 v3 = sm.sVt[d_col][3 ^ sw_d];
        kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_acc(
            false, pf23, true, make_uint4(v2.x, v2.y, v3.x, v3.y), tpv);
        tpv = kps::keel::gpu_compat::wmma_i32_16x16x32_iu4_finish(tpv);
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          o_acc[db][i] = fmaf(p_sc[i], static_cast<float>(tpv[i]), o_acc[db][i]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
#endif
    }
  }

  // Epilogue: wave-private inverse FWHT-128 + sigmoid(gate) + BF16/FP32 output reusing dead sm.sQ.
  __syncthreads();
  {
    int32_t lane_ep = lane;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(lane_ep));
#endif
    float* sO = reinterpret_cast<float*>(&sm.sQ[0][0][0]) + static_cast<size_t>(wave * 2) * 128u;
    const int32_t d4 = lane_ep << 2;
#if defined(__CUDACC__)
    const int32_t ep_gid = lane >> 2;
    const int32_t ep_t4 = (lane & 3) << 1;
#pragma unroll
    for (int32_t rg = 0; rg < 8; ++rg) {
      if (ep_gid == rg) {
        if (rg < w_rows) {
          const float lv0 = sm.sL[wave][rg];
          const float inv_l0 = (lv0 > 0.0f) ? (1.0f / lv0) : 0.0f;
#pragma unroll
          for (int32_t db = 0; db < 8; ++db) {
            sO[0 * 128 + db * 16 + ep_t4 + 0] = o_acc[db].v[0] * inv_l0;
            sO[0 * 128 + db * 16 + ep_t4 + 1] = o_acc[db].v[1] * inv_l0;
            sO[0 * 128 + db * 16 + ep_t4 + 8] = o_acc[db].v[4] * inv_l0;
            sO[0 * 128 + db * 16 + ep_t4 + 9] = o_acc[db].v[5] * inv_l0;
          }
        }
        if (rg + 8 < w_rows) {
          const float lv1 = sm.sL[wave][rg + 8];
          const float inv_l1 = (lv1 > 0.0f) ? (1.0f / lv1) : 0.0f;
#pragma unroll
          for (int32_t db = 0; db < 8; ++db) {
            sO[1 * 128 + db * 16 + ep_t4 + 0] = o_acc[db].v[2] * inv_l1;
            sO[1 * 128 + db * 16 + ep_t4 + 1] = o_acc[db].v[3] * inv_l1;
            sO[1 * 128 + db * 16 + ep_t4 + 8] = o_acc[db].v[6] * inv_l1;
            sO[1 * 128 + db * 16 + ep_t4 + 9] = o_acc[db].v[7] * inv_l1;
          }
        }
      }
      __syncwarp();
#pragma unroll
      for (int32_t s = 0; s < 2; ++s) {
        const int32_t rr = rg + s * 8;
        if (rr < w_rows) {
          float4 v = *reinterpret_cast<const float4*>(sO + s * 128 + d4);
          tq_kv::dev_fwht128_wave32_contig(v, lane_ep, /*inverse=*/true);
          const size_t qh_off = (static_cast<size_t>(row_base + w_q + rr) *
                                     static_cast<size_t>(n_q_heads) +
                                 static_cast<size_t>(h)) * 128u;
          if (gate_in) {
            const float4 g4 = *reinterpret_cast<const float4*>(
                gate_in + qh_off + static_cast<size_t>(d4));
            v.x *= attn_sigmoid_f32(g4.x);
            v.y *= attn_sigmoid_f32(g4.y);
            v.z *= attn_sigmoid_f32(g4.z);
            v.w *= attn_sigmoid_f32(g4.w);
          }
          if (out_bf16) {
            uint16_t b4[4] = {
                detail_dev::f32_to_bf16_rne(v.x),
                detail_dev::f32_to_bf16_rne(v.y),
                detail_dev::f32_to_bf16_rne(v.z),
                detail_dev::f32_to_bf16_rne(v.w)};
            uint2 bu;
            __builtin_memcpy(&bu, b4, 8);
            *reinterpret_cast<uint2*>(out_bf16 + qh_off + static_cast<size_t>(d4)) = bu;
          } else {
            *reinterpret_cast<float4*>(out + qh_off + static_cast<size_t>(d4)) = v;
          }
        }
      }
      __syncwarp();
    }
#else
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t r_local = i * 2 + half_wave;
      if (r_local < w_rows) {
        const float lv = sm.sL[wave][r_local];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
#pragma unroll
        for (int32_t db = 0; db < 8; ++db) {
          sO[half_wave * 128 + db * 16 + col] = o_acc[db][i] * inv_l;
        }
      }
#if defined(__HIP_DEVICE_COMPILE__)
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
      __syncwarp();
#endif
#pragma unroll
      for (int32_t s = 0; s < 2; ++s) {
        const int32_t rr = i * 2 + s;
        if (rr < w_rows) {
          float4 v = *reinterpret_cast<const float4*>(sO + s * 128 + d4);
          tq_kv::dev_fwht128_wave32_contig(v, lane_ep, /*inverse=*/true);
          const size_t qh_off = (static_cast<size_t>(row_base + w_q + rr) *
                                     static_cast<size_t>(n_q_heads) +
                                 static_cast<size_t>(h)) * 128u;
          if (gate_in) {
            const float4 g4 = *reinterpret_cast<const float4*>(
                gate_in + qh_off + static_cast<size_t>(d4));
            v.x *= attn_sigmoid_f32(g4.x);
            v.y *= attn_sigmoid_f32(g4.y);
            v.z *= attn_sigmoid_f32(g4.z);
            v.w *= attn_sigmoid_f32(g4.w);
          }
          if (out_bf16) {
            uint16_t b4[4] = {
                detail_dev::f32_to_bf16_rne(v.x),
                detail_dev::f32_to_bf16_rne(v.y),
                detail_dev::f32_to_bf16_rne(v.z),
                detail_dev::f32_to_bf16_rne(v.w)};
            uint2 bu;
            __builtin_memcpy(&bu, b4, 8);
            *reinterpret_cast<uint2*>(out_bf16 + qh_off + static_cast<size_t>(d4)) = bu;
          } else {
            *reinterpret_cast<float4*>(out + qh_off + static_cast<size_t>(d4)) = v;
          }
        }
      }
      __builtin_amdgcn_sched_barrier(0);
    }
#endif
  }
}

__global__ void ANNUL_LAUNCH_BOUNDS(192, 2, 1)
k_flash_attn_prefill_gqa3_q32_k64_tq4_i4_opt(
    const AttentionRowDesc* __restrict__ rows,
    int32_t row_base,
    int32_t span_rows,
    const float* __restrict__ q_in,
    const uint4* __restrict__ k_i4,
    const float* __restrict__ k_sc,
    const uint4* __restrict__ vt_i4,
    const float* __restrict__ v_blk_sc,
    int32_t kv_tokens_stride,
    int32_t kv_blk64_stride,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ sink_logits,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    uint16_t* __restrict__ out_bf16) {
  flash_attn_prefill_gqa_k64_tq4_i4_opt_impl<3, 32>(
      rows, row_base, span_rows, q_in, k_i4, k_sc, vt_i4, v_blk_sc,
      kv_tokens_stride, kv_blk64_stride, rel_bias_preproj, sink_logits, gate_in, out,
      n_q_heads, n_kv_heads, rel_extent, clamp_far_rel_bias, r_clipped, rel_bias_w, out_bf16);
}

__global__ void __launch_bounds__(384, 1)
k_flash_attn_prefill_gqa3_q64_k64_tq4_i4_opt(
    const AttentionRowDesc* __restrict__ rows,
    int32_t row_base,
    int32_t span_rows,
    const float* __restrict__ q_in,
    const uint4* __restrict__ k_i4,
    const float* __restrict__ k_sc,
    const uint4* __restrict__ vt_i4,
    const float* __restrict__ v_blk_sc,
    int32_t kv_tokens_stride,
    int32_t kv_blk64_stride,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ sink_logits,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    uint16_t* __restrict__ out_bf16) {
  flash_attn_prefill_gqa_k64_tq4_i4_opt_impl<3, 64>(
      rows, row_base, span_rows, q_in, k_i4, k_sc, vt_i4, v_blk_sc,
      kv_tokens_stride, kv_blk64_stride, rel_bias_preproj, sink_logits, gate_in, out,
      n_q_heads, n_kv_heads, rel_extent, clamp_far_rel_bias, r_clipped, rel_bias_w, out_bf16);
}

__global__ void __launch_bounds__(192, 2)
k_flash_attn_prefill_gqa6_q32_k64_tq4_i4_opt(
    const AttentionRowDesc* __restrict__ rows,
    int32_t row_base,
    int32_t span_rows,
    const float* __restrict__ q_in,
    const uint4* __restrict__ k_i4,
    const float* __restrict__ k_sc,
    const uint4* __restrict__ vt_i4,
    const float* __restrict__ v_blk_sc,
    int32_t kv_tokens_stride,
    int32_t kv_blk64_stride,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ sink_logits,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    uint16_t* __restrict__ out_bf16) {
  flash_attn_prefill_gqa_k64_tq4_i4_opt_impl<6, 16>(
      rows, row_base, span_rows, q_in, k_i4, k_sc, vt_i4, v_blk_sc,
      kv_tokens_stride, kv_blk64_stride, rel_bias_preproj, sink_logits, gate_in, out,
      n_q_heads, n_kv_heads, rel_extent, clamp_far_rel_bias, r_clipped, rel_bias_w, out_bf16);
}

#endif  // __HIP_PLATFORM_AMD__ || __HIPCC__ || __CUDACC__

}  // namespace kps::keel::hip_attn
