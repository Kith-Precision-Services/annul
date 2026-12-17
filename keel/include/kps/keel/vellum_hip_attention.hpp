// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Clean-Room Self-Contained Wave32 WMMA SWA + Global Split-KV
// RelPos FlashAttention-2 for Vellum (Inkling-2-Mini).
//
// Implements Inkling-2-Mini's full attention contract with zero external
// Loom/Strata/llama/ggml dependencies:
//   - H=24 Q heads, KV=8 GQA heads (3:1), head_dim=128
//   - FP16 64-token paged KV via VellumPagedKvManager
//   - SWA (window=1024, 1088-pos ring wraparound) & Global (1M paged, 2-stage
//     Split-KV part + log-sum-exp reduce for Splits=1,4,8,16)
//   - d_rel=16 relative positional bias (pre-projected or on-the-fly)
//   - Per-query learnable attention sink logit (virtual zero-value sink)
//   - Post-attention sigmoid gate (attn_gate) & global log-scale tau(pos)
//   - Multi-owner prefill (K_p=1..8) and multi-owner decode/verify (K_d=1..8xL)
//
// Host-testable with zero ROCm SDK required; AMD RDNA3.5 (gfx1151) Wave32
// FlashAttn-2 + WMMA HIP kernels enabled under __HIP_PLATFORM_AMD__ / __HIPCC__.

#pragma once

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/turboquant_kv.hpp"
#include "kps/keel/vellum_hip_arena.hpp"
#include "kps/keel/vellum_hip_backend.hpp"
#include "kps/keel/vellum_hip_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
#include "kps/keel/gpu_compat.hpp"
#endif

namespace kps::keel::hip_attn {

inline constexpr int32_t kDefaultQHeads = 24;
inline constexpr int32_t kDefaultKvHeads = 8;
inline constexpr int32_t kDefaultHeadDim = 128;
inline constexpr int32_t kDefaultSwaWindow = 1024;
inline constexpr int32_t kDefaultSwaRing = 1088;
inline constexpr int32_t kDefaultRelDim = 16;
inline constexpr int32_t kDefaultRelExtent = 1024;
inline constexpr int32_t kMaxSplitKv = 32;

struct AttentionRowDesc {
  int32_t slot = 0;
  int32_t pos = 0;
};

struct AttentionSpanDesc {
  int32_t slot = 0;
  int32_t row_offset = 0;
  int32_t n_rows = 0;
};

// Per-row SoloSpec attention descriptor supporting BOTH bidirectional draft blocks
// (ancestry_mask == 0) AND exact tree-ancestry verification (ancestry_mask != 0).
struct SoloSpecAttnRowDesc {
  int32_t slot = 0;
  int32_t logical_pos = 0;     // query logical position (draft: first_pos+r; tree: first_pos+depth)
  int32_t block_base_pos = 0;  // physical KV start of current block/tree (= first_pos)
  int32_t block_len = 0;       // B (draft) or N (tree verify), <= 16
  int32_t row_block_base = 0;  // global row index of node 0 in this owner's block
  uint32_t ancestry_mask = 0;  // 0 => bidirectional over [0..block_len-1]; else bit u => ancestor/self
  uint32_t flags = 0;          // bit 0: bidir_abs_rel_bias; bit 1: split by visible history
};
static_assert(std::is_trivially_copyable_v<SoloSpecAttnRowDesc>);
inline constexpr uint32_t kVisibleHistorySplits = 2u;

// Align in logical space exactly as a single decode row, then translate
// the boundary past any physical siblings skipped by the accepted path.
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline int32_t visible_split_edge(const SoloSpecAttnRowDesc& row, int32_t start,
                                  int32_t part, int32_t parts, int32_t page_tokens) {
  const int32_t end = row.logical_pos + 1;
  const int32_t span = end - start;
  int32_t edge = start + static_cast<int32_t>((static_cast<int64_t>(span) * part) / parts);
  if (part > 0 && part < parts && page_tokens == 64 && span >= parts * 64) {
    edge = (edge + 63) & ~63;
    if (edge > end) edge = end;
  }
  if (edge <= row.block_base_pos) return edge;
  int32_t remaining = edge - row.block_base_pos;
  for (int32_t i = 0; i < row.block_len; ++i) {
    if ((row.ancestry_mask & (1u << i)) && --remaining == 0)
      return row.block_base_pos + i + 1;
  }
  return row.block_base_pos + row.block_len;
}

struct VellumAttentionConfig {
  int32_t n_q_heads = kDefaultQHeads;
  int32_t n_kv_heads = kDefaultKvHeads;
  int32_t head_dim = kDefaultHeadDim;
  int32_t swa_window = kDefaultSwaWindow;
  int32_t swa_ring_tokens = kDefaultSwaRing;
  int32_t page_tokens = hip_arena::kDefaultKvPageTokens;
  int32_t d_rel = kDefaultRelDim;
  int32_t rel_extent = kDefaultRelExtent;
  int32_t log_scale_floor = hip_ops::kInklingLogScaleFloor;
  float log_scale_alpha = hip_ops::kInklingLogScaleAlpha;
  bool is_global = false;
  int32_t visit_pool_idx = 0;      // swa_visit_idx (0..39) or global_visit_idx (0..7)
  bool apply_tau_in_attn = false;  // set true if Q was NOT pre-scaled by tau in QRKV
  bool clamp_far_rel_bias = true;  // clamp dist >= rel_extent to rel_extent - 1 (else 0)

  [[nodiscard]] constexpr bool valid() const noexcept {
    if (n_q_heads <= 0 || n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0) return false;
    if (head_dim <= 0 || page_tokens <= 0) return false;
    if (!is_global && (swa_window <= 0 || swa_ring_tokens < swa_window)) return false;
    if (d_rel < 0 || rel_extent < 0) return false;
    return true;
  }

  [[nodiscard]] inline float qk_scale() const noexcept {
    return 1.0f / std::sqrt(static_cast<float>(head_dim));
  }
};

// Build exact per-row {slot, pos} descriptors for every decode/verify and
// prefill row in a VellumMixedFrame (preserving frame row order).
[[nodiscard]] inline std::vector<AttentionRowDesc> build_attention_rows(
    const VellumMixedFrame& frame) {
  const int32_t total = frame.total_decode_rows() + frame.total_prefill_rows();
  std::vector<AttentionRowDesc> rows;
  rows.reserve(static_cast<size_t>(std::max(0, total)));
  for (int32_t i = 0; i < frame.decode_owners; ++i) {
    const auto& d = frame.decode[static_cast<size_t>(i)];
    for (int32_t r = 0; r < d.n_rows; ++r) {
      rows.push_back(AttentionRowDesc{d.slot, d.first_pos + r});
    }
  }
  for (int32_t i = 0; i < frame.prefill_owners; ++i) {
    const auto& p = frame.prefill[static_cast<size_t>(i)];
    for (int32_t r = 0; r < p.n_rows; ++r) {
      rows.push_back(AttentionRowDesc{p.slot, p.first_pos + r});
    }
  }
  return rows;
}

// ---------------------------------------------------------------------------
// 1. Host Reference: SWA & 2-Stage Split-KV Global RelPos FlashAttention-2
// ---------------------------------------------------------------------------

struct SplitKvPartials {
  int32_t n_rows = 0;
  int32_t n_q_heads = 0;
  int32_t head_dim = 0;
  int32_t num_splits = 1;
  // Shapes:
  //   part_m: [n_rows, n_q_heads, num_splits]
  //   part_l: [n_rows, n_q_heads, num_splits]
  //   part_o: [n_rows, n_q_heads, num_splits, head_dim] (unnormalized sum exp(s-m)*V)
  std::vector<float> part_m{};
  std::vector<float> part_l{};
  std::vector<float> part_o{};
};

namespace detail {

[[nodiscard]] inline float eval_rel_bias(
    const VellumAttentionConfig& cfg,
    size_t row_idx,
    int32_t q_head,
    int32_t dist,
    const float* rel_bias_preproj,  // [N, n_q_heads, rel_extent] optional
    const float* r_clipped,         // [N, n_q_heads, d_rel] optional
    const float* rel_bias_w) noexcept {
  if (dist < 0 || cfg.rel_extent <= 0) return 0.0f;
  int32_t eff_dist = dist;
  if (eff_dist >= cfg.rel_extent) {
    if (!cfg.clamp_far_rel_bias) return 0.0f;
    eff_dist = cfg.rel_extent - 1;
  }
  if (rel_bias_preproj) {
    const size_t off = (row_idx * static_cast<size_t>(cfg.n_q_heads) +
                        static_cast<size_t>(q_head)) *
                           static_cast<size_t>(cfg.rel_extent) +
                       static_cast<size_t>(eff_dist);
    return rel_bias_preproj[off];
  }
  if (r_clipped && rel_bias_w && cfg.d_rel > 0) {
    const float* rv = r_clipped + (row_idx * static_cast<size_t>(cfg.n_q_heads) +
                                   static_cast<size_t>(q_head)) *
                                      static_cast<size_t>(cfg.d_rel);
    const float* wd =
        rel_bias_w + static_cast<size_t>(eff_dist) * static_cast<size_t>(cfg.d_rel);
    double acc = 0.0;
    for (int32_t k = 0; k < cfg.d_rel; ++k) {
      acc += static_cast<double>(rv[k]) * static_cast<double>(wd[k]);
    }
    return static_cast<float>(acc);
  }
  return 0.0f;
}

[[nodiscard]] inline float sigmoid_f32(float x) noexcept {
  return static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(x))));
}

}  // namespace detail

// Single-pass online FlashAttention-2 over FP16 paged SWA KV ring (win=1024,
// 1088-pos ring wraparound), supporting multi-owner prefill and decode/verify.
inline void flash_attn_swa_host(
    const VellumAttentionConfig& cfg,
    std::span<const AttentionRowDesc> rows,
    const float* q_in,              // [N, n_q_heads, head_dim]
    hip_arena::VellumPagedKvManager& kv_mgr,
    const float* rel_bias_preproj,  // [N, n_q_heads, rel_extent] (optional)
    const float* r_clipped,         // [N, n_q_heads, d_rel] (optional if rel_bias_preproj null)
    const float* rel_bias_w,        // [rel_extent, d_rel] (optional)
    const float* sink_logits,       // [N, n_q_heads] (optional)
    const float* gate_in,           // [N, n_q_heads, head_dim] (optional)
    float* out) {                   // [N, n_q_heads, head_dim]
  if (!cfg.valid() || cfg.is_global || !q_in || !out) {
    throw std::invalid_argument("flash_attn_swa_host: invalid arguments");
  }
  const int32_t gqa_group = cfg.n_q_heads / cfg.n_kv_heads;
  const float base_scale = cfg.qk_scale();
  const size_t hd = static_cast<size_t>(cfg.head_dim);
  std::vector<double> acc_o(hd);

  for (size_t r = 0; r < rows.size(); ++r) {
    const auto& meta = rows[r];
    if (meta.pos < 0) {
      throw std::invalid_argument("flash_attn_swa_host: negative position");
    }
    const int32_t k_start = std::max(0, meta.pos - cfg.swa_window + 1);
    const int32_t k_end = meta.pos + 1;

    for (int32_t h = 0; h < cfg.n_q_heads; ++h) {
      const int32_t kv_h = h / gqa_group;
      const size_t qh_off = (r * static_cast<size_t>(cfg.n_q_heads) +
                             static_cast<size_t>(h)) * hd;
      const float* qv = q_in + qh_off;

      // Initialize online FlashAttention-2 accumulator with optional virtual sink.
      double m_cur = -std::numeric_limits<double>::infinity();
      double l_cur = 0.0;
      if (sink_logits) {
        m_cur = static_cast<double>(
            sink_logits[r * static_cast<size_t>(cfg.n_q_heads) + static_cast<size_t>(h)]);
        l_cur = 1.0;
      }
      std::fill(acc_o.begin(), acc_o.end(), 0.0);

      for (int32_t kp = k_start; kp < k_end; ++kp) {
        const uint16_t* k_tok = kv_mgr.swa_token_ptr(meta.slot, cfg.visit_pool_idx, kp, false);
        const uint16_t* v_tok = kv_mgr.swa_token_ptr(meta.slot, cfg.visit_pool_idx, kp, true);
        if (!k_tok || !v_tok) {
          throw std::runtime_error("flash_attn_swa_host: unmapped SWA KV entry");
        }
        const uint16_t* kh = k_tok + static_cast<size_t>(kv_h) * hd;
        const uint16_t* vh = v_tok + static_cast<size_t>(kv_h) * hd;

        double dot = 0.0;
        for (size_t d = 0; d < hd; ++d) {
          dot += static_cast<double>(qv[d]) * static_cast<double>(quant::f16_to_f32(kh[d]));
        }
        const double rb = static_cast<double>(detail::eval_rel_bias(
            cfg, r, h, meta.pos - kp, rel_bias_preproj, r_clipped, rel_bias_w));
        const double score = dot * static_cast<double>(base_scale) + rb;

        const double m_new = std::max(m_cur, score);
        const double exp_old =
            std::isfinite(m_cur) ? std::exp(m_cur - m_new) : 0.0;
        const double exp_cur = std::exp(score - m_new);
        l_cur = l_cur * exp_old + exp_cur;
        for (size_t d = 0; d < hd; ++d) {
          acc_o[d] = acc_o[d] * exp_old +
                     exp_cur * static_cast<double>(quant::f16_to_f32(vh[d]));
        }
        m_cur = m_new;
      }

      const double inv_l = (l_cur > 0.0) ? (1.0 / l_cur) : 0.0;
      float* ov = out + qh_off;
      const float* gv = gate_in ? (gate_in + qh_off) : nullptr;
      for (size_t d = 0; d < hd; ++d) {
        float val = static_cast<float>(acc_o[d] * inv_l);
        if (gv) val *= detail::sigmoid_f32(gv[d]);
        ov[d] = val;
      }
    }
  }
}

// Stage 1 of 2-stage Split-KV Global FlashAttention-2 (Splits in [1, kMaxSplitKv]).
// Computes per-(row, head, split) online log-sum-exp state (m, l, unnorm_o).
inline void flash_attn_global_split_part_host(
    const VellumAttentionConfig& cfg,
    std::span<const AttentionRowDesc> rows,
    const float* q_in,
    hip_arena::VellumPagedKvManager& kv_mgr,
    const float* rel_bias_preproj,
    const float* r_clipped,
    const float* rel_bias_w,
    int32_t num_splits,
    SplitKvPartials& partials) {
  if (!cfg.valid() || !cfg.is_global || !q_in ||
      num_splits < 1 || num_splits > kMaxSplitKv) {
    throw std::invalid_argument("flash_attn_global_split_part_host: invalid arguments");
  }
  const int32_t gqa_group = cfg.n_q_heads / cfg.n_kv_heads;
  const float base_scale = cfg.qk_scale();
  const size_t hd = static_cast<size_t>(cfg.head_dim);
  const size_t n_rows = rows.size();
  const size_t n_qh = static_cast<size_t>(cfg.n_q_heads);
  const size_t n_sp = static_cast<size_t>(num_splits);

  partials.n_rows = static_cast<int32_t>(n_rows);
  partials.n_q_heads = cfg.n_q_heads;
  partials.head_dim = cfg.head_dim;
  partials.num_splits = num_splits;
  partials.part_m.assign(n_rows * n_qh * n_sp, -std::numeric_limits<float>::infinity());
  partials.part_l.assign(n_rows * n_qh * n_sp, 0.0f);
  partials.part_o.assign(n_rows * n_qh * n_sp * hd, 0.0f);

  std::vector<double> acc_o(hd);

  for (size_t r = 0; r < n_rows; ++r) {
    const auto& meta = rows[r];
    if (meta.pos < 0) {
      throw std::invalid_argument("flash_attn_global_split_part_host: negative position");
    }
    const int32_t k_end = meta.pos + 1;
    const float tau = cfg.apply_tau_in_attn
                          ? hip_ops::compute_attention_tau(
                                meta.pos, true, cfg.log_scale_floor, cfg.log_scale_alpha)
                          : 1.0f;
    const double eff_scale = static_cast<double>(base_scale) * static_cast<double>(tau);

    for (int32_t h = 0; h < cfg.n_q_heads; ++h) {
      const int32_t kv_h = h / gqa_group;
      const float* qv = q_in + (r * n_qh + static_cast<size_t>(h)) * hd;

      for (int32_t sp = 0; sp < num_splits; ++sp) {
        const int32_t chunk_start =
            static_cast<int32_t>((static_cast<int64_t>(k_end) * sp) / num_splits);
        const int32_t chunk_end =
            static_cast<int32_t>((static_cast<int64_t>(k_end) * (sp + 1)) / num_splits);
        const size_t p_idx = (r * n_qh + static_cast<size_t>(h)) * n_sp +
                             static_cast<size_t>(sp);
        if (chunk_start >= chunk_end) continue;

        double m_cur = -std::numeric_limits<double>::infinity();
        double l_cur = 0.0;
        std::fill(acc_o.begin(), acc_o.end(), 0.0);

        for (int32_t kp = chunk_start; kp < chunk_end; ++kp) {
          const uint16_t* k_tok =
              kv_mgr.global_token_ptr(meta.slot, cfg.visit_pool_idx, kp, false);
          const uint16_t* v_tok =
              kv_mgr.global_token_ptr(meta.slot, cfg.visit_pool_idx, kp, true);
          if (!k_tok || !v_tok) {
            throw std::runtime_error("flash_attn_global_split_part_host: unmapped Global KV page");
          }
          const uint16_t* kh = k_tok + static_cast<size_t>(kv_h) * hd;
          const uint16_t* vh = v_tok + static_cast<size_t>(kv_h) * hd;

          double dot = 0.0;
          for (size_t d = 0; d < hd; ++d) {
            dot += static_cast<double>(qv[d]) * static_cast<double>(quant::f16_to_f32(kh[d]));
          }
          const double rb = static_cast<double>(detail::eval_rel_bias(
              cfg, r, h, meta.pos - kp, rel_bias_preproj, r_clipped, rel_bias_w));
          const double score = dot * eff_scale + rb;

          const double m_new = std::max(m_cur, score);
          const double exp_old =
              std::isfinite(m_cur) ? std::exp(m_cur - m_new) : 0.0;
          const double exp_cur = std::exp(score - m_new);
          l_cur = l_cur * exp_old + exp_cur;
          for (size_t d = 0; d < hd; ++d) {
            acc_o[d] = acc_o[d] * exp_old +
                       exp_cur * static_cast<double>(quant::f16_to_f32(vh[d]));
          }
          m_cur = m_new;
        }

        partials.part_m[p_idx] = static_cast<float>(m_cur);
        partials.part_l[p_idx] = static_cast<float>(l_cur);
        float* po = partials.part_o.data() + p_idx * hd;
        for (size_t d = 0; d < hd; ++d) po[d] = static_cast<float>(acc_o[d]);
      }
    }
  }
}

// Stage 2 of 2-stage Split-KV Global FlashAttention-2: merges all Splits via
// exact log-sum-exp, folds per-query attention sink once, and applies optional
// post-attention sigmoid gate.
inline void flash_attn_global_split_reduce_host(
    const SplitKvPartials& partials,
    const float* sink_logits,  // [n_rows, n_q_heads] (optional)
    const float* gate_in,      // [n_rows, n_q_heads, head_dim] (optional)
    float* out) {              // [n_rows, n_q_heads, head_dim]
  if (!out || partials.n_rows < 0 || partials.n_q_heads <= 0 ||
      partials.head_dim <= 0 || partials.num_splits < 1) {
    throw std::invalid_argument("flash_attn_global_split_reduce_host: invalid arguments");
  }
  const size_t n_rows = static_cast<size_t>(partials.n_rows);
  const size_t n_qh = static_cast<size_t>(partials.n_q_heads);
  const size_t n_sp = static_cast<size_t>(partials.num_splits);
  const size_t hd = static_cast<size_t>(partials.head_dim);
  std::vector<double> acc_o(hd);

  for (size_t r = 0; r < n_rows; ++r) {
    for (size_t h = 0; h < n_qh; ++h) {
      const size_t rh = r * n_qh + h;
      double m_global = sink_logits ? static_cast<double>(sink_logits[rh])
                                    : -std::numeric_limits<double>::infinity();
      for (size_t sp = 0; sp < n_sp; ++sp) {
        const float pm = partials.part_m[rh * n_sp + sp];
        if (std::isfinite(pm) && static_cast<double>(pm) > m_global) {
          m_global = static_cast<double>(pm);
        }
      }

      double l_global = sink_logits ? std::exp(static_cast<double>(sink_logits[rh]) - m_global)
                                    : 0.0;
      std::fill(acc_o.begin(), acc_o.end(), 0.0);
      for (size_t sp = 0; sp < n_sp; ++sp) {
        const size_t p_idx = rh * n_sp + sp;
        const float pl = partials.part_l[p_idx];
        const float pm = partials.part_m[p_idx];
        if (pl <= 0.0f || !std::isfinite(pm)) continue;
        const double scale = std::exp(static_cast<double>(pm) - m_global);
        l_global += static_cast<double>(pl) * scale;
        const float* po = partials.part_o.data() + p_idx * hd;
        for (size_t d = 0; d < hd; ++d) {
          acc_o[d] += static_cast<double>(po[d]) * scale;
        }
      }

      const double inv_l = (l_global > 0.0) ? (1.0 / l_global) : 0.0;
      float* ov = out + rh * hd;
      const float* gv = gate_in ? (gate_in + rh * hd) : nullptr;
      for (size_t d = 0; d < hd; ++d) {
        float val = static_cast<float>(acc_o[d] * inv_l);
        if (gv) val *= detail::sigmoid_f32(gv[d]);
        ov[d] = val;
      }
    }
  }
}

// Convenience wrapper: Global 2-stage Split-KV FlashAttention-2 in one call.
inline void flash_attn_global_split_kv_host(
    const VellumAttentionConfig& cfg,
    std::span<const AttentionRowDesc> rows,
    const float* q_in,
    hip_arena::VellumPagedKvManager& kv_mgr,
    const float* rel_bias_preproj,
    const float* r_clipped,
    const float* rel_bias_w,
    const float* sink_logits,
    const float* gate_in,
    int32_t num_splits,
    float* out) {
  SplitKvPartials partials{};
  flash_attn_global_split_part_host(
      cfg, rows, q_in, kv_mgr, rel_bias_preproj, r_clipped, rel_bias_w,
      num_splits, partials);
  flash_attn_global_split_reduce_host(partials, sink_logits, gate_in, out);
}

// Unified host dispatcher for a validated VellumMixedFrame (K_d=0..8 decode/verify
// + K_p=0..8 prefill owners), routing SWA vs Global Split-KV cleanly.
inline void flash_attn_mixed_frame_host(
    const VellumAttentionConfig& cfg,
    const VellumMixedFrame& frame,
    const float* q_in,
    hip_arena::VellumPagedKvManager& kv_mgr,
    const float* rel_bias_preproj,
    const float* r_clipped,
    const float* rel_bias_w,
    const float* sink_logits,
    const float* gate_in,
    int32_t global_splits,
    float* out) {
  const auto rows = build_attention_rows(frame);
  if (cfg.is_global) {
    flash_attn_global_split_kv_host(
        cfg, rows, q_in, kv_mgr, rel_bias_preproj, r_clipped, rel_bias_w,
        sink_logits, gate_in, global_splits, out);
  } else {
    flash_attn_swa_host(
        cfg, rows, q_in, kv_mgr, rel_bias_preproj, r_clipped, rel_bias_w,
        sink_logits, gate_in, out);
  }
}

// ---------------------------------------------------------------------------
// 2. Clean-Room AMD RDNA3.5 (gfx1151) Wave32 FlashAttn-2 + WMMA HIP Kernels
// ---------------------------------------------------------------------------

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

__device__ __forceinline__ float attn_warp_sum32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset, 32);
  }
  return v;
}

__device__ __forceinline__ float attn_half_load(uint16_t raw) {
  const __half h = *reinterpret_cast<const __half*>(&raw);
  return __half2float(h);
}

__device__ __forceinline__ float attn_sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_eval_rel_bias(
    int32_t row,
    int32_t h,
    int32_t n_q_heads,
    int32_t dist,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w) {
  if (dist < 0 || rel_extent <= 0) return 0.0f;
  int32_t eff = dist;
  if (eff >= rel_extent) {
    if (!clamp_far) return 0.0f;
    eff = rel_extent - 1;
  }
  if (rel_bias_preproj) {
    return rel_bias_preproj[(static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                             static_cast<size_t>(h)) * static_cast<size_t>(rel_extent) +
                            static_cast<size_t>(eff)];
  }
  if (r_clipped && rel_bias_w && d_rel > 0) {
    const float* rv = r_clipped + (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                                   static_cast<size_t>(h)) * static_cast<size_t>(d_rel);
    const float* wd = rel_bias_w + static_cast<size_t>(eff) * static_cast<size_t>(d_rel);
    float acc = 0.0f;
    for (int32_t k = 0; k < d_rel; ++k) acc += rv[k] * wd[k];
    return acc;
  }
  return 0.0f;
}

// Kernel A: Self-contained Wave32 SWA FlashAttn-2 (head_dim=128 -> 4 regs/lane).
// Grid: blockIdx.x = q_head (0..23), blockIdx.y = row (0..N-1), blockDim.x = 32.
// Handles both multi-owner decode/verify (K_d=1..8 x L=1..4) and multi-owner prefill.
__global__ void k_flash_attn_swa_wave32_f32(
    const AttentionRowDesc* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ swa_page_table,  // [max_slots, swa_pages_per_slot]
    int32_t swa_pages_per_slot,
    const uint16_t* __restrict__ swa_pool_k,
    const uint16_t* __restrict__ swa_pool_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    const float* __restrict__ sink_logits,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t page_tokens,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (row >= n_rows || h >= n_q_heads || lane >= 32 || head_dim > 128) return;

  const AttentionRowDesc meta = rows[row];
  const int32_t gqa_group = n_q_heads / n_kv_heads;
  const int32_t kv_h = h / gqa_group;
  const float scale = rsqrtf(static_cast<float>(head_dim));

  const size_t qh_off = (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                         static_cast<size_t>(h)) * static_cast<size_t>(head_dim);
  float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int32_t d = lane + i * 32;
    if (d < head_dim) q_reg[i] = q_in[qh_off + static_cast<size_t>(d)];
  }

  float m_cur = -INFINITY;
  float l_cur = 0.0f;
  if (sink_logits) {
    m_cur = sink_logits[static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                        static_cast<size_t>(h)];
    l_cur = 1.0f;
  }

  const int32_t k_start = (meta.pos - swa_window + 1 > 0) ? (meta.pos - swa_window + 1) : 0;
  const int32_t k_end = meta.pos + 1;

  for (int32_t kp = k_start; kp < k_end; ++kp) {
    const int32_t ring_pos = kp % swa_ring_tokens;
    const int32_t p_idx = ring_pos / page_tokens;
    const int32_t within = ring_pos % page_tokens;
    const int32_t phys = swa_page_table[static_cast<size_t>(meta.slot) *
                                            static_cast<size_t>(swa_pages_per_slot) +
                                        static_cast<size_t>(p_idx)];
    if (phys < 0) continue;

    const size_t kv_off = ((static_cast<size_t>(phys) * static_cast<size_t>(page_tokens) +
                            static_cast<size_t>(within)) * static_cast<size_t>(n_kv_heads) +
                           static_cast<size_t>(kv_h)) * static_cast<size_t>(head_dim);

    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t d = lane + i * 32;
      if (d < head_dim) {
        dot += q_reg[i] * attn_half_load(swa_pool_k[kv_off + static_cast<size_t>(d)]);
      }
    }
    dot = attn_warp_sum32(dot);

    const float rb = dev_eval_rel_bias(
        row, h, n_q_heads, meta.pos - kp, d_rel, rel_extent, clamp_far_rel_bias,
        rel_bias_preproj, r_clipped, rel_bias_w);
    const float score = dot * scale + rb;
    const float m_new = fmaxf(m_cur, score);
    const float exp_old = isfinite(m_cur) ? expf(m_cur - m_new) : 0.0f;
    const float exp_cur = expf(score - m_new);
    l_cur = l_cur * exp_old + exp_cur;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t d = lane + i * 32;
      if (d < head_dim) {
        const float vv = attn_half_load(swa_pool_v[kv_off + static_cast<size_t>(d)]);
        o_reg[i] = o_reg[i] * exp_old + exp_cur * vv;
      }
    }
    m_cur = m_new;
  }

  const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int32_t d = lane + i * 32;
    if (d < head_dim) {
      float val = o_reg[i] * inv_l;
      if (gate_in) val *= attn_sigmoid_f32(gate_in[qh_off + static_cast<size_t>(d)]);
      out[qh_off + static_cast<size_t>(d)] = val;
    }
  }
}

// Kernel B1: Stage 1 of 2-stage Global Split-KV Wave32 FlashAttn-2.
// Grid: blockIdx.x = q_head, blockIdx.y = row, blockIdx.z = split (0..num_splits-1).
__global__ void k_flash_attn_global_split_part_wave32_f32(
    const AttentionRowDesc* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ global_page_table,  // [max_slots, max_pages_per_slot]
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ global_pool_k,
    const uint16_t* __restrict__ global_pool_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,   // [n_rows, n_q_heads, num_splits]
    float* __restrict__ part_l,   // [n_rows, n_q_heads, num_splits]
    float* __restrict__ part_o,   // [n_rows, n_q_heads, num_splits, head_dim]
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t page_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    bool apply_tau_in_attn,
    int32_t log_scale_floor,
    float log_scale_alpha) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (row >= n_rows || h >= n_q_heads || sp >= num_splits || lane >= 32 || head_dim > 128) {
    return;
  }

  const AttentionRowDesc meta = rows[row];
  const int32_t k_end = meta.pos + 1;
  const int32_t chunk_start =
      static_cast<int32_t>((static_cast<int64_t>(k_end) * sp) / num_splits);
  const int32_t chunk_end =
      static_cast<int32_t>((static_cast<int64_t>(k_end) * (sp + 1)) / num_splits);
  const size_t p_idx = (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                        static_cast<size_t>(h)) * static_cast<size_t>(num_splits) +
                       static_cast<size_t>(sp);

  if (chunk_start >= chunk_end) {
    if (lane == 0) {
      part_m[p_idx] = -INFINITY;
      part_l[p_idx] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t d = lane + i * 32;
      if (d < head_dim) {
        part_o[p_idx * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] = 0.0f;
      }
    }
    return;
  }

  const int32_t gqa_group = n_q_heads / n_kv_heads;
  const int32_t kv_h = h / gqa_group;
  float tau = 1.0f;
  if (apply_tau_in_attn && log_scale_floor > 0 && meta.pos >= log_scale_floor) {
    tau = 1.0f + log_scale_alpha *
                     logf(static_cast<float>(meta.pos + 1) /
                          static_cast<float>(log_scale_floor));
  }
  const float scale = rsqrtf(static_cast<float>(head_dim)) * tau;

  const size_t qh_off = (static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                         static_cast<size_t>(h)) * static_cast<size_t>(head_dim);
  float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int32_t d = lane + i * 32;
    if (d < head_dim) q_reg[i] = q_in[qh_off + static_cast<size_t>(d)];
  }

  float m_cur = -INFINITY;
  float l_cur = 0.0f;
  for (int32_t kp = chunk_start; kp < chunk_end; ++kp) {
    const int32_t p_page = kp / page_tokens;
    const int32_t within = kp % page_tokens;
    const int32_t phys = global_page_table[static_cast<size_t>(meta.slot) *
                                               static_cast<size_t>(max_pages_per_slot) +
                                           static_cast<size_t>(p_page)];
    if (phys < 0) continue;

    const size_t kv_off = ((static_cast<size_t>(phys) * static_cast<size_t>(page_tokens) +
                            static_cast<size_t>(within)) * static_cast<size_t>(n_kv_heads) +
                           static_cast<size_t>(kv_h)) * static_cast<size_t>(head_dim);

    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t d = lane + i * 32;
      if (d < head_dim) {
        dot += q_reg[i] * attn_half_load(global_pool_k[kv_off + static_cast<size_t>(d)]);
      }
    }
    dot = attn_warp_sum32(dot);

    const float rb = dev_eval_rel_bias(
        row, h, n_q_heads, meta.pos - kp, d_rel, rel_extent, clamp_far_rel_bias,
        rel_bias_preproj, r_clipped, rel_bias_w);
    const float score = dot * scale + rb;
    const float m_new = fmaxf(m_cur, score);
    const float exp_old = isfinite(m_cur) ? expf(m_cur - m_new) : 0.0f;
    const float exp_cur = expf(score - m_new);
    l_cur = l_cur * exp_old + exp_cur;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t d = lane + i * 32;
      if (d < head_dim) {
        const float vv = attn_half_load(global_pool_v[kv_off + static_cast<size_t>(d)]);
        o_reg[i] = o_reg[i] * exp_old + exp_cur * vv;
      }
    }
    m_cur = m_new;
  }

  if (lane == 0) {
    part_m[p_idx] = m_cur;
    part_l[p_idx] = l_cur;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int32_t d = lane + i * 32;
    if (d < head_dim) {
      part_o[p_idx * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] = o_reg[i];
    }
  }
}

template <bool Quantized>
__device__ __forceinline__ void finish_direct_attention(
    size_t rh, int32_t lane, float pm, float mass, float4 sum,
    const float* sink_logits, const float* gate_in, float* direct_out) {
  const int32_t d4 = lane << 2;
  float m_glob = sink_logits ? sink_logits[rh] : -INFINITY;
  if (isfinite(pm) && pm > m_glob) m_glob = pm;
  float l_glob = sink_logits ? expf(sink_logits[rh] - m_glob) : 0.0f;
  const float sc = (mass > 0.0f && isfinite(pm)) ? expf(pm - m_glob) : 0.0f;
  l_glob += mass * sc;
  const float o_scale = (l_glob > 0.0f) ? (sc / l_glob) : 0.0f;
  float4 ov = make_float4(
      sum.x * o_scale, sum.y * o_scale,
      sum.z * o_scale, sum.w * o_scale);
  if constexpr (Quantized) {
    tq_kv::dev_fwht128_wave32_contig(ov, lane, /*inverse=*/true);
  }
  const size_t qh_off = rh * 128u + static_cast<size_t>(d4);
  if (gate_in) {
    const float4 gv = *reinterpret_cast<const float4*>(gate_in + qh_off);
    ov.x *= attn_sigmoid_f32(gv.x);
    ov.y *= attn_sigmoid_f32(gv.y);
    ov.z *= attn_sigmoid_f32(gv.z);
    ov.w *= attn_sigmoid_f32(gv.w);
  }
  *reinterpret_cast<float4*>(direct_out + qh_off) = ov;
}

// A single verified partition must normalize before multiplying the
// numerator, with the same contiguous FWHT order as direct decode.
__global__ void __launch_bounds__(32) k_inkwell_verify_direct_finish(
    const float* part_m, const float* part_l, const float* part_o,
    const float* sink, const float* gate, float* out, int32_t quantized) {
  const size_t rh = static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  const int32_t lane = threadIdx.x;
  const float4 sum = reinterpret_cast<const float4*>(part_o)[rh * 32 + lane];
  if (quantized)
    finish_direct_attention<true>(rh, lane, part_m[rh], part_l[rh], sum, sink, gate, out);
  else
    finish_direct_attention<false>(rh, lane, part_m[rh], part_l[rh], sum, sink, gate, out);
}

// Kernel B2: Stage 2 Global Split-KV log-sum-exp reduction + sink + sigmoid gate.
// Grid: blockIdx.x = q_head, blockIdx.y = row, blockDim.x = 32.
__global__ void k_flash_attn_global_split_reduce_wave32_f32(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const float* __restrict__ sink_logits,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    int32_t n_rows,
    int32_t n_q_heads,
    int32_t head_dim,
    int32_t num_splits) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (row >= n_rows || h >= n_q_heads || lane >= 32 || head_dim > 128) return;

  const size_t rh = static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                    static_cast<size_t>(h);
  float m_glob = sink_logits ? sink_logits[rh] : -INFINITY;
  for (int32_t sp = 0; sp < num_splits; ++sp) {
    const float pm = part_m[rh * static_cast<size_t>(num_splits) + static_cast<size_t>(sp)];
    if (isfinite(pm) && pm > m_glob) m_glob = pm;
  }

  float l_glob = sink_logits ? expf(sink_logits[rh] - m_glob) : 0.0f;
  float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t sp = 0; sp < num_splits; ++sp) {
    const size_t p_idx = rh * static_cast<size_t>(num_splits) + static_cast<size_t>(sp);
    const float pl = part_l[p_idx];
    const float pm = part_m[p_idx];
    if (pl <= 0.0f || !isfinite(pm)) continue;
    const float sc = expf(pm - m_glob);
    l_glob += pl * sc;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t d = lane + i * 32;
      if (d < head_dim) {
        o_reg[i] += part_o[p_idx * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] * sc;
      }
    }
  }

  const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
  const size_t qh_off = rh * static_cast<size_t>(head_dim);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int32_t d = lane + i * 32;
    if (d < head_dim) {
      float val = o_reg[i] * inv_l;
      if (gate_in) val *= attn_sigmoid_f32(gate_in[qh_off + static_cast<size_t>(d)]);
      out[qh_off + static_cast<size_t>(d)] = val;
    }
  }
}

// Zero-upcode FWHT-TurboQuant Split-KV reduce: applies 7-stage inverse FWHT R^T directly on
// strided Wave32 accumulators (d = lane + i*32) BEFORE post-attention sigmoid gate!
__global__ void __launch_bounds__(32) k_flash_attn_global_split_reduce_tq_wave32_f32(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const float* __restrict__ sink_logits,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    int32_t n_rows,
    int32_t n_q_heads,
    int32_t head_dim,
    int32_t num_splits) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (row >= n_rows || h >= n_q_heads || lane >= 32 || head_dim != 128) return;

  const size_t rh = static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                    static_cast<size_t>(h);
  float m_glob = sink_logits ? sink_logits[rh] : -INFINITY;
  for (int32_t sp = 0; sp < num_splits; ++sp) {
    const float pm = part_m[rh * static_cast<size_t>(num_splits) + static_cast<size_t>(sp)];
    if (isfinite(pm) && pm > m_glob) m_glob = pm;
  }

  float l_glob = sink_logits ? expf(sink_logits[rh] - m_glob) : 0.0f;
  float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t sp = 0; sp < num_splits; ++sp) {
    const size_t p_idx = rh * static_cast<size_t>(num_splits) + static_cast<size_t>(sp);
    const float pl = part_l[p_idx];
    const float pm = part_m[p_idx];
    if (pl <= 0.0f || !isfinite(pm)) continue;
    const float sc = expf(pm - m_glob);
    l_glob += pl * sc;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t d = lane + i * 32;
      o_reg[i] += part_o[p_idx * 128u + static_cast<size_t>(d)] * sc;
    }
  }

  const float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) o_reg[i] *= inv_l;

  tq_kv::dev_fwht128_wave32_strided(o_reg, lane, /*inverse=*/true);

  const size_t qh_off = rh * 128u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int32_t d = lane + i * 32;
    float val = o_reg[i];
    if (gate_in) val *= attn_sigmoid_f32(gate_in[qh_off + static_cast<size_t>(d)]);
    out[qh_off + static_cast<size_t>(d)] = val;
  }
}

// Shared Wave32 inverse-FWHT + sigmoid-gate + optional BF16-pack epilogue for Global prefill.
// Grid: (n_q_heads, span_rows, 1), Block: 32. Zero extra VGPRs in the hot WMMA prefill loop!
__global__ void __launch_bounds__(32) k_flash_attn_inv_fwht_gate_f32(
    float* __restrict__ out,
    const float* __restrict__ gate_in,
    uint16_t* __restrict__ out_bf16,
    int32_t row_base,
    int32_t span_rows,
    int32_t n_q_heads) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (h >= n_q_heads || r >= span_rows || lane >= 32) return;

  const size_t qh_off = (static_cast<size_t>(row_base + r) * static_cast<size_t>(n_q_heads) +
                         static_cast<size_t>(h)) * 128u;
  const int32_t d4 = lane << 2;
  float4 v = *reinterpret_cast<const float4*>(out + qh_off + static_cast<size_t>(d4));
  tq_kv::dev_fwht128_wave32_contig(v, lane, /*inverse=*/true);
  if (gate_in) {
    const float4 g = *reinterpret_cast<const float4*>(gate_in + qh_off + static_cast<size_t>(d4));
    v.x *= attn_sigmoid_f32(g.x);
    v.y *= attn_sigmoid_f32(g.y);
    v.z *= attn_sigmoid_f32(g.z);
    v.w *= attn_sigmoid_f32(g.w);
  }
  if (out_bf16) {
    auto f32_to_bf16 = [](float f) __attribute__((always_inline)) -> uint16_t {
      const uint32_t u = __float_as_uint(f);
      const uint32_t rr = ((u & 0x7fffffffu) > 0x7f800000u)
                              ? ((u >> 16u) | 0x0040u)
                              : ((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
      return static_cast<uint16_t>(rr);
    };
    uint16_t b4[4] = {f32_to_bf16(v.x), f32_to_bf16(v.y), f32_to_bf16(v.z), f32_to_bf16(v.w)};
    uint2 bu;
    __builtin_memcpy(&bu, b4, 8);
    *reinterpret_cast<uint2*>(out_bf16 + qh_off + static_cast<size_t>(d4)) = bu;
  } else {
    *reinterpret_cast<float4*>(out + qh_off + static_cast<size_t>(d4)) = v;
  }
}

template <int32_t kKvBits>
__device__ __forceinline__ float4 attn_load_kv4_f32(
    const uint16_t* __restrict__ pool,
    const uint16_t* __restrict__ scales,
    size_t head_idx,
    int32_t d4) noexcept {
  if constexpr (kKvBits == 16) {
    const uint2 r = *reinterpret_cast<const uint2*>(
        pool + head_idx * 128u + static_cast<size_t>(d4));
    const __half2 h01 = *reinterpret_cast<const __half2*>(&r.x);
    const __half2 h23 = *reinterpret_cast<const __half2*>(&r.y);
    const float2 f01 = __half22float2(h01);
    const float2 f23 = __half22float2(h23);
    return make_float4(f01.x, f01.y, f23.x, f23.y);
  } else if constexpr (kKvBits == 8) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(pool) +
                       head_idx * 128u + static_cast<size_t>(d4);
    const uint32_t packed4 = *reinterpret_cast<const uint32_t*>(p);
    const float sc = __half2float(*reinterpret_cast<const __half*>(scales + head_idx));
    return tq_kv::dev_tq8_unpack4_f32(packed4, sc);
  } else {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(pool) +
                       head_idx * 64u + static_cast<size_t>(d4 >> 1);
    const uint16_t packed4 = *reinterpret_cast<const uint16_t*>(p);
    const float sc = __half2float(*reinterpret_cast<const __half*>(scales + head_idx));
    return tq_kv::dev_tq4_unpack4_f32(packed4, sc);
  }
}

template <int32_t kKvBits>
__device__ __forceinline__ uint4 attn_load_kv8_f16(
    const uint16_t* __restrict__ pool,
    const uint16_t* __restrict__ scales,
    uint32_t head_idx,
    int32_t elem_c) noexcept {
  if constexpr (kKvBits == 16) {
    return *reinterpret_cast<const uint4*>(
        pool + static_cast<size_t>(head_idx) * 128u + static_cast<size_t>(elem_c));
  } else if constexpr (kKvBits == 8) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(pool) +
                       static_cast<size_t>(head_idx) * 128u + static_cast<size_t>(elem_c);
    const uint2 packed8 = *reinterpret_cast<const uint2*>(p);
    const float sc = __half2float(*reinterpret_cast<const __half*>(scales + head_idx));
    return tq_kv::dev_tq8_unpack8_f16(packed8, sc);
  } else {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(pool) +
                       static_cast<size_t>(head_idx) * 64u + static_cast<size_t>(elem_c >> 1);
    const uint32_t packed8 = *reinterpret_cast<const uint32_t*>(p);
    const float sc = __half2float(*reinterpret_cast<const __half*>(scales + head_idx));
    return tq_kv::dev_tq4_unpack8_f16(packed8, sc);
  }
}

template <int32_t kKvBits>
__device__ __forceinline__ float4 attn_load_kv4_f32_lut(
    const uint16_t* __restrict__ pool,
    const uint16_t* __restrict__ scales,
    size_t head_idx,
    int32_t d4,
    float tq4_lut) noexcept {
  if constexpr (kKvBits == 4) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(pool) +
                       head_idx * 64u + static_cast<size_t>(d4 >> 1);
    const uint16_t packed4 = *reinterpret_cast<const uint16_t*>(p);
    const float sc = __half2float(*reinterpret_cast<const __half*>(scales + head_idx));
    return tq_kv::dev_tq4_unpack4_lut_f32(packed4, tq4_lut, sc);
  } else {
    return attn_load_kv4_f32<kKvBits>(pool, scales, head_idx, d4);
  }
}

template <int32_t kKvBits>
__device__ __forceinline__ uint4 attn_load_kv8_f16_lut(
    const uint16_t* __restrict__ pool,
    const uint16_t* __restrict__ scales,
    uint32_t head_idx,
    int32_t elem_c,
    float tq4_lut) noexcept {
  if constexpr (kKvBits == 4) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(pool) +
                       static_cast<size_t>(head_idx) * 64u + static_cast<size_t>(elem_c >> 1);
    const uint32_t packed8 = *reinterpret_cast<const uint32_t*>(p);
    const float sc = __half2float(*reinterpret_cast<const __half*>(scales + head_idx));
    return tq_kv::dev_tq4_unpack8_lut_f16(packed8, tq4_lut, sc);
  } else {
    return attn_load_kv8_f16<kKvBits>(pool, scales, head_idx, elem_c);
  }
}

__device__ __forceinline__ float4 attn_half4_load(const uint16_t* p) noexcept {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const kps::keel::gpu_compat::fp16_t* h = reinterpret_cast<const kps::keel::gpu_compat::fp16_t*>(&u);
  return make_float4(static_cast<float>(h[0]), static_cast<float>(h[1]),
                     static_cast<float>(h[2]), static_cast<float>(h[3]));
}

// Shared double-buffered 6-wave cooperative far-page KV loop:
// Overlaps DRAM load + TQ4 LUT unpack of tile t0+6 with compute on tile t0,
// halving __syncthreads() barriers (1 per 6 tokens) with bit-exact FMA order.
template <int32_t kKvBits, typename AccumFn>
__device__ __forceinline__ void attn_far_page_6w_db(
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    size_t page_head_base,
    size_t head_stride,
    int32_t w_lo,
    int32_t w_hi,
    int32_t g,
    int32_t lane,
    int32_t d4,
    float tq4_lut,
    bool active_head,
    float4 (&s_k)[2][6][32],
    float4 (&s_v)[2][6][32],
    AccumFn&& accum_fn) noexcept {
  if (w_lo >= w_hi) return;
  int32_t cur = 0;
  const int32_t nt0 = ((w_hi - w_lo) < 6) ? (w_hi - w_lo) : 6;
  if (g < nt0) {
    const size_t h_idx = page_head_base + static_cast<size_t>(w_lo + g) * head_stride;
    s_k[0][g][lane] = attn_load_kv4_f32_lut<kKvBits>(pool_k, scale_k, h_idx, d4, tq4_lut);
    s_v[0][g][lane] = attn_load_kv4_f32_lut<kKvBits>(pool_v, scale_v, h_idx, d4, tq4_lut);
  }
  __syncthreads();
  for (int32_t t0 = w_lo; t0 < w_hi; t0 += 6) {
    const int32_t nt = ((w_hi - t0) < 6) ? (w_hi - t0) : 6;
    const int32_t t_next = t0 + 6;
    const int32_t nt_next = (t_next < w_hi) ? (((w_hi - t_next) < 6) ? (w_hi - t_next) : 6) : 0;
    const int32_t nxt = cur ^ 1;
    float4 nk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 nv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (g < nt_next) {
      const size_t h_idx = page_head_base + static_cast<size_t>(t_next + g) * head_stride;
      nk = attn_load_kv4_f32_lut<kKvBits>(pool_k, scale_k, h_idx, d4, tq4_lut);
      nv = attn_load_kv4_f32_lut<kKvBits>(pool_v, scale_v, h_idx, d4, tq4_lut);
    }
    if (active_head) {
      for (int32_t j = 0; j < nt; ++j) {
        accum_fn(s_k[cur][j][lane], s_v[cur][j][lane]);
      }
    }
    if (nt_next > 0) {
      if (g < nt_next) {
        s_k[nxt][g][lane] = nk;
        s_v[nxt][g][lane] = nv;
      }
      __syncthreads();
      cur = nxt;
    }
  }
  __syncthreads();
}

// Kernel B3: GQA-3 + Multi-Row-Span Vectorized Split-KV Decode/Verify FlashAttn-2 (head_dim=128).
// Handles BOTH Global (swa_ring_tokens=0, num_splits=32) and SWA (swa_ring_tokens=2048, num_splits=8)!
// Grid: (n_kv_heads, n_dec_spans, num_splits), Block: 96 (3 Wave32 warps = 3 GQA Q heads sharing kv_h).
// All 3 GQA warps + up to 4 verify rows per owner share each 32 KB physical KV page in CU L1 cache
// (up to 12x fewer UMA reads!), with uint2 coalesced 256B loads, 0 divisions, and fast exp2f online softmax.
template <int32_t kMaxRows, int32_t kKvBits = 16, int32_t kGqaGroup = 3, bool kDirectOut = false>
__device__ __forceinline__ void decode_split_part_gqa_impl(
    const AttentionRowDesc* __restrict__ rows,
    const AttentionSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    const uint16_t* __restrict__ scale_k = nullptr,
    const uint16_t* __restrict__ scale_v = nullptr,
    const float* __restrict__ sink_logits = nullptr,
    const float* __restrict__ gate_in = nullptr,
    float* __restrict__ direct_out = nullptr) {
  const int32_t kv_h = static_cast<int32_t>(blockIdx.x);
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  const int32_t g = static_cast<int32_t>(threadIdx.x) >> 5;     // 0..(kGqaGroup-1)
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;   // 0..31
  const float tq4_lut = (kKvBits == 4) ? tq_kv::dev_tq4_lut_init(lane) : 0.0f;
  const int32_t h = kv_h * kGqaGroup + g;
  if (kv_h >= n_kv_heads || sp_idx >= n_spans || sp >= num_splits || g >= kGqaGroup || h >= n_q_heads) {
    return;
  }

  const AttentionSpanDesc span = spans[sp_idx];
  const int32_t slot = span.slot;
  const int32_t row0 = span.row_offset;
  const int32_t n_r = (span.n_rows < kMaxRows) ? span.n_rows : kMaxRows;
  if (n_r <= 0) return;

  const bool is_global = (swa_ring_tokens <= 0);
  const int32_t pos0 = rows[row0].pos;
  const int32_t pos_last = pos0 + n_r - 1;
  const int32_t k_start =
      is_global ? 0 : ((pos0 - swa_window + 1 > 0) ? (pos0 - swa_window + 1) : 0);
  const int32_t k_end = pos_last + 1;
  const int32_t k_span = k_end - k_start;

  // Align split boundaries to page_tokens when k_span is large so adjacent splits never double-read pages.
  int32_t chunk_start = k_start + static_cast<int32_t>((static_cast<int64_t>(k_span) * sp) / num_splits);
  int32_t chunk_end = k_start + static_cast<int32_t>((static_cast<int64_t>(k_span) * (sp + 1)) / num_splits);
  if (page_tokens == 64 && k_span >= num_splits * 64) {
    if (sp > 0) chunk_start = (chunk_start + 63) & ~63;
    if (sp + 1 < num_splits) chunk_end = (chunk_end + 63) & ~63;
    if (chunk_start > k_end) chunk_start = k_end;
    if (chunk_end > k_end) chunk_end = k_end;
  }

  const int32_t d4 = lane << 2;  // 0, 4, ..., 124
  if (chunk_start >= chunk_end) {
#pragma unroll
    for (int32_t r = 0; r < kMaxRows; ++r) {
      if (r < n_r) {
        if constexpr (kDirectOut) {
          const size_t rh = static_cast<size_t>(row0 + r) * static_cast<size_t>(n_q_heads) +
                            static_cast<size_t>(h);
          *reinterpret_cast<float4*>(direct_out + rh * 128u + static_cast<size_t>(d4)) =
              make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
          const size_t p_idx =
              (static_cast<size_t>(row0 + r) * static_cast<size_t>(n_q_heads) +
               static_cast<size_t>(h)) * static_cast<size_t>(num_splits) +
              static_cast<size_t>(sp);
          if (lane == 0) {
            part_m[p_idx] = -INFINITY;
            part_l[p_idx] = 0.0f;
          }
          *reinterpret_cast<float4*>(part_o + p_idx * 128u + static_cast<size_t>(d4)) =
              make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
    }
    return;
  }

  constexpr float kLog2E = 1.4426950408889634074f;
  constexpr float kLn2 = 0.6931471805599453094f;
  const float scale_log2e = rsqrtf(128.0f) * kLog2E;

  float4 q_reg[kMaxRows];
  float4 o_reg[kMaxRows];
  float m_cur[kMaxRows];
  float l_cur[kMaxRows];
  float rb_far_log2[kMaxRows];
#pragma unroll
  for (int32_t r = 0; r < kMaxRows; ++r) {
    q_reg[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    o_reg[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    m_cur[r] = -INFINITY;
    l_cur[r] = 0.0f;
    rb_far_log2[r] = 0.0f;
    if (r < n_r) {
      const size_t qh_off =
          (static_cast<size_t>(row0 + r) * static_cast<size_t>(n_q_heads) +
           static_cast<size_t>(h)) * 128u + static_cast<size_t>(d4);
      q_reg[r] = *reinterpret_cast<const float4*>(q_in + qh_off);
      if (clamp_far_rel_bias && rel_extent > 0) {
        rb_far_log2[r] = dev_eval_rel_bias(
                             row0 + r, h, n_q_heads, rel_extent, d_rel, rel_extent, true,
                             rel_bias_preproj, r_clipped, rel_bias_w) * kLog2E;
      }
    }
  }

  const size_t pt_base = static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot);
  const int32_t swa_last_kstart =
      is_global ? 0 : ((pos_last - swa_window + 1 > 0) ? (pos_last - swa_window + 1) : 0);
  const bool fast_pow2 =
      (page_tokens == 64 && (is_global || (swa_ring_tokens > 0 && (swa_ring_tokens & (swa_ring_tokens - 1)) == 0)));
  const int32_t swa_mask = swa_ring_tokens - 1;
  size_t rb_base[kMaxRows]{};
  if (rel_bias_preproj && rel_extent > 0) {
#pragma unroll
    for (int32_t r = 0; r < kMaxRows; ++r) {
      if (r < n_r) {
        rb_base[r] = (static_cast<size_t>(row0 + r) * static_cast<size_t>(n_q_heads) +
                      static_cast<size_t>(h)) * static_cast<size_t>(rel_extent);
      }
    }
  }

  const int32_t first_pg = chunk_start / page_tokens;
  const int32_t last_pg = (chunk_end - 1) / page_tokens;

  for (int32_t pg = first_pg; pg <= last_pg; ++pg) {
    const int32_t page_k0 = pg * page_tokens;
    const int32_t w_lo = (chunk_start > page_k0) ? (chunk_start - page_k0) : 0;
    const int32_t w_hi = (chunk_end < page_k0 + page_tokens) ? (chunk_end - page_k0) : page_tokens;
    int32_t phys;
    if (is_global) {
      phys = page_table[pt_base + static_cast<size_t>(pg)];
    } else if (fast_pow2) {
      phys = page_table[pt_base + static_cast<size_t>(((page_k0 & swa_mask) >> 6))];
    } else {
      phys = page_table[pt_base + static_cast<size_t>((page_k0 % swa_ring_tokens) / page_tokens)];
    }
    if (phys >= 0) {
      const bool far_unmasked_page =
          ((page_k0 + w_lo) >= swa_last_kstart) &&
          ((page_k0 + w_hi - 1) <= (pos0 - rel_extent));
      const bool interior_unmasked_page =
          !far_unmasked_page && (rel_bias_preproj != nullptr) && (rel_extent > 0) &&
          ((page_k0 + w_lo) >= swa_last_kstart) && ((page_k0 + w_hi - 1) <= pos0);
      size_t head_idx =
          (static_cast<size_t>(phys) * static_cast<size_t>(page_tokens) +
           static_cast<size_t>(w_lo)) * static_cast<size_t>(n_kv_heads) +
          static_cast<size_t>(kv_h);
      const size_t head_stride = static_cast<size_t>(n_kv_heads);

      if (far_unmasked_page) {
        auto accum_far = [&](const float4& kv, const float4& vv) __attribute__((always_inline)) {
#pragma unroll
          for (int32_t r = 0; r < kMaxRows; ++r) {
            if (r < n_r) {
              float dot = fmaf(q_reg[r].x, kv.x,
                               fmaf(q_reg[r].y, kv.y,
                                    fmaf(q_reg[r].z, kv.z, q_reg[r].w * kv.w)));
              dot = attn_warp_sum32(dot);
              const float score = fmaf(dot, scale_log2e, rb_far_log2[r]);
              if (score > m_cur[r]) {
                const float exp_old = isfinite(m_cur[r]) ? exp2f(m_cur[r] - score) : 0.0f;
                l_cur[r] = fmaf(l_cur[r], exp_old, 1.0f);
                o_reg[r].x = fmaf(o_reg[r].x, exp_old, vv.x);
                o_reg[r].y = fmaf(o_reg[r].y, exp_old, vv.y);
                o_reg[r].z = fmaf(o_reg[r].z, exp_old, vv.z);
                o_reg[r].w = fmaf(o_reg[r].w, exp_old, vv.w);
                m_cur[r] = score;
              } else {
                const float w = exp2f(score - m_cur[r]);
                l_cur[r] += w;
                o_reg[r].x = fmaf(w, vv.x, o_reg[r].x);
                o_reg[r].y = fmaf(w, vv.y, o_reg[r].y);
                o_reg[r].z = fmaf(w, vv.z, o_reg[r].z);
                o_reg[r].w = fmaf(w, vv.w, o_reg[r].w);
              }
            }
          }
        };
        if constexpr (kGqaGroup == 6 && kKvBits != 16) {
          if ((kv_h + 1) * 6 <= n_q_heads) {
            alignas(16) __shared__ float4 s_k[2][6][32];
            alignas(16) __shared__ float4 s_v[2][6][32];
            const size_t page_head_base =
                static_cast<size_t>(phys) * static_cast<size_t>(page_tokens) * head_stride +
                static_cast<size_t>(kv_h);
            attn_far_page_6w_db<kKvBits>(
                pool_k, pool_v, scale_k, scale_v, page_head_base, head_stride,
                w_lo, w_hi, g, lane, d4, tq4_lut, true, s_k, s_v, accum_far);
          } else {
            for (int32_t within = w_lo; within < w_hi; ++within, head_idx += head_stride) {
              const float4 kv = attn_load_kv4_f32_lut<kKvBits>(pool_k, scale_k, head_idx, d4, tq4_lut);
              const float4 vv = attn_load_kv4_f32_lut<kKvBits>(pool_v, scale_v, head_idx, d4, tq4_lut);
              accum_far(kv, vv);
            }
          }
        } else {
          for (int32_t within = w_lo; within < w_hi; ++within, head_idx += head_stride) {
            const float4 kv = attn_load_kv4_f32_lut<kKvBits>(pool_k, scale_k, head_idx, d4, tq4_lut);
            const float4 vv = attn_load_kv4_f32_lut<kKvBits>(pool_v, scale_v, head_idx, d4, tq4_lut);
            accum_far(kv, vv);
          }
        }
      } else if (interior_unmasked_page) {
        for (int32_t t0 = w_lo; t0 < w_hi; t0 += 32) {
          const int32_t nt = ((w_hi - t0) < 32) ? (w_hi - t0) : 32;
          const int32_t kp_lane = page_k0 + t0 + lane;
          float rb_lane_log2[kMaxRows]{};
          if (lane < nt) {
#pragma unroll
            for (int32_t r = 0; r < kMaxRows; ++r) {
              if (r < n_r) {
                const int32_t dist = (pos0 + r) - kp_lane;
                if (dist >= 0 && (dist < rel_extent || clamp_far_rel_bias)) {
                  const int32_t eff = (dist < rel_extent) ? dist : (rel_extent - 1);
                  rb_lane_log2[r] = rel_bias_preproj[rb_base[r] + static_cast<size_t>(eff)] * kLog2E;
                }
              }
            }
          }
          for (int32_t t = 0; t < nt; ++t, head_idx += head_stride) {
            const float4 kv = attn_load_kv4_f32_lut<kKvBits>(pool_k, scale_k, head_idx, d4, tq4_lut);
            const float4 vv = attn_load_kv4_f32_lut<kKvBits>(pool_v, scale_v, head_idx, d4, tq4_lut);
#pragma unroll
            for (int32_t r = 0; r < kMaxRows; ++r) {
              if (r < n_r) {
                float dot = fmaf(q_reg[r].x, kv.x,
                                 fmaf(q_reg[r].y, kv.y,
                                      fmaf(q_reg[r].z, kv.z, q_reg[r].w * kv.w)));
                dot = attn_warp_sum32(dot);
                const float rb_log2 = __shfl(rb_lane_log2[r], t, 32);
                const float score = fmaf(dot, scale_log2e, rb_log2);
                if (score > m_cur[r]) {
                  const float exp_old = isfinite(m_cur[r]) ? exp2f(m_cur[r] - score) : 0.0f;
                  l_cur[r] = fmaf(l_cur[r], exp_old, 1.0f);
                  o_reg[r].x = fmaf(o_reg[r].x, exp_old, vv.x);
                  o_reg[r].y = fmaf(o_reg[r].y, exp_old, vv.y);
                  o_reg[r].z = fmaf(o_reg[r].z, exp_old, vv.z);
                  o_reg[r].w = fmaf(o_reg[r].w, exp_old, vv.w);
                  m_cur[r] = score;
                } else {
                  const float w = exp2f(score - m_cur[r]);
                  l_cur[r] += w;
                  o_reg[r].x = fmaf(w, vv.x, o_reg[r].x);
                  o_reg[r].y = fmaf(w, vv.y, o_reg[r].y);
                  o_reg[r].z = fmaf(w, vv.z, o_reg[r].z);
                  o_reg[r].w = fmaf(w, vv.w, o_reg[r].w);
                }
              }
            }
          }
        }
      } else {
        for (int32_t within = w_lo; within < w_hi; ++within, head_idx += head_stride) {
          const int32_t kp = page_k0 + within;
          const float4 kv = attn_load_kv4_f32_lut<kKvBits>(pool_k, scale_k, head_idx, d4, tq4_lut);
          const float4 vv = attn_load_kv4_f32_lut<kKvBits>(pool_v, scale_v, head_idx, d4, tq4_lut);
#pragma unroll
          for (int32_t r = 0; r < kMaxRows; ++r) {
            if (r < n_r) {
              const int32_t qpos = pos0 + r;
              const int32_t qkstart =
                  is_global ? 0 : ((qpos - swa_window + 1 > 0) ? (qpos - swa_window + 1) : 0);
              if (kp >= qkstart && kp <= qpos) {
                float dot = fmaf(q_reg[r].x, kv.x,
                                 fmaf(q_reg[r].y, kv.y,
                                      fmaf(q_reg[r].z, kv.z, q_reg[r].w * kv.w)));
                dot = attn_warp_sum32(dot);
                const float rb = dev_eval_rel_bias(
                    row0 + r, h, n_q_heads, qpos - kp, d_rel, rel_extent, clamp_far_rel_bias,
                    rel_bias_preproj, r_clipped, rel_bias_w);
                const float score = fmaf(dot, scale_log2e, rb * kLog2E);
                if (score > m_cur[r]) {
                  const float exp_old = isfinite(m_cur[r]) ? exp2f(m_cur[r] - score) : 0.0f;
                  l_cur[r] = fmaf(l_cur[r], exp_old, 1.0f);
                  o_reg[r].x = fmaf(o_reg[r].x, exp_old, vv.x);
                  o_reg[r].y = fmaf(o_reg[r].y, exp_old, vv.y);
                  o_reg[r].z = fmaf(o_reg[r].z, exp_old, vv.z);
                  o_reg[r].w = fmaf(o_reg[r].w, exp_old, vv.w);
                  m_cur[r] = score;
                } else {
                  const float w = exp2f(score - m_cur[r]);
                  l_cur[r] += w;
                  o_reg[r].x = fmaf(w, vv.x, o_reg[r].x);
                  o_reg[r].y = fmaf(w, vv.y, o_reg[r].y);
                  o_reg[r].z = fmaf(w, vv.z, o_reg[r].z);
                  o_reg[r].w = fmaf(w, vv.w, o_reg[r].w);
                }
              }
            }
          }
        }
      }
    }
    // Keep all 3 GQA warps locked on the same 32 KB physical page in CU L1 cache!
    __syncthreads();
  }

#pragma unroll
  for (int32_t r = 0; r < kMaxRows; ++r) {
    if (r < n_r) {
      if constexpr (kDirectOut) {
        const size_t rh = static_cast<size_t>(row0 + r) * static_cast<size_t>(n_q_heads) +
                          static_cast<size_t>(h);
        const float pm = isfinite(m_cur[r]) ? (m_cur[r] * kLn2) : -INFINITY;
        finish_direct_attention<(kKvBits != 16)>(
            rh, lane, pm, l_cur[r], o_reg[r], sink_logits, gate_in, direct_out);
      } else {
        const size_t p_idx =
            (static_cast<size_t>(row0 + r) * static_cast<size_t>(n_q_heads) +
             static_cast<size_t>(h)) * static_cast<size_t>(num_splits) +
            static_cast<size_t>(sp);
        if (lane == 0) {
          part_m[p_idx] = isfinite(m_cur[r]) ? (m_cur[r] * kLn2) : -INFINITY;
          part_l[p_idx] = l_cur[r];
        }
        *reinterpret_cast<float4*>(part_o + p_idx * 128u + static_cast<size_t>(d4)) = o_reg[r];
      }
    }
  }
}

template <int32_t kMaxRows>
__global__ void __launch_bounds__(96) k_flash_attn_decode_split_part_gqa_f16(
    const AttentionRowDesc* __restrict__ rows,
    const AttentionSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  decode_split_part_gqa_impl<kMaxRows, 16>(
      rows, spans, n_spans, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, r_clipped, rel_bias_w, part_m, part_l, part_o, n_q_heads, n_kv_heads,
      page_tokens, swa_window, swa_ring_tokens, num_splits, d_rel, rel_extent, clamp_far_rel_bias);
}

template <int32_t kMaxRows, int32_t kKvBits>
__global__ void __launch_bounds__(96) k_flash_attn_decode_split_part_gqa_tq(
    const AttentionRowDesc* __restrict__ rows,
    const AttentionSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  decode_split_part_gqa_impl<kMaxRows, kKvBits, 3>(
      rows, spans, n_spans, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, r_clipped, rel_bias_w, part_m, part_l, part_o, n_q_heads, n_kv_heads,
      page_tokens, swa_window, swa_ring_tokens, num_splits, d_rel, rel_extent, clamp_far_rel_bias,
      scale_k, scale_v);
}

// GQA-6 decode split-KV (Inkwell: 6 Wave32 warps = 192 threads sharing 1 KV page in L1!).
template <int32_t kMaxRows>
__global__ void __launch_bounds__(192) k_flash_attn_decode_split_part_gqa6_f16(
    const AttentionRowDesc* __restrict__ rows,
    const AttentionSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  decode_split_part_gqa_impl<kMaxRows, 16, 6>(
      rows, spans, n_spans, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, r_clipped, rel_bias_w, part_m, part_l, part_o, n_q_heads, n_kv_heads,
      page_tokens, swa_window, swa_ring_tokens, num_splits, d_rel, rel_extent, clamp_far_rel_bias);
}

template <int32_t kMaxRows, int32_t kKvBits>
__global__ void __launch_bounds__(192) k_flash_attn_decode_split_part_gqa6_tq(
    const AttentionRowDesc* __restrict__ rows,
    const AttentionSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  decode_split_part_gqa_impl<kMaxRows, kKvBits, 6>(
      rows, spans, n_spans, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, r_clipped, rel_bias_w, part_m, part_l, part_o, n_q_heads, n_kv_heads,
      page_tokens, swa_window, swa_ring_tokens, num_splits, d_rel, rel_extent, clamp_far_rel_bias,
      scale_k, scale_v);
}

// Single-pass GQA-6 decode (num_splits == 1): fuses sink softmax + optional inverse FWHT +
// sigmoid gate + direct float4 write to d_attn_out, eliminating split_o DRAM traffic and 48 reduce barriers.
template <int32_t kMaxRows>
__global__ void __launch_bounds__(192) k_flash_attn_decode_direct_gqa6_f16(
    const AttentionRowDesc* __restrict__ rows,
    const AttentionSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    const float* __restrict__ sink_logits,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  decode_split_part_gqa_impl<kMaxRows, 16, 6, true>(
      rows, spans, n_spans, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, r_clipped, rel_bias_w, nullptr, nullptr, nullptr, n_q_heads, n_kv_heads,
      page_tokens, swa_window, swa_ring_tokens, /*num_splits=*/1, d_rel, rel_extent,
      clamp_far_rel_bias, nullptr, nullptr, sink_logits, gate_in, out);
}

template <int32_t kMaxRows, int32_t kKvBits>
__global__ void __launch_bounds__(192) k_flash_attn_decode_direct_gqa6_tq(
    const AttentionRowDesc* __restrict__ rows,
    const AttentionSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    const float* __restrict__ sink_logits,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  decode_split_part_gqa_impl<kMaxRows, kKvBits, 6, true>(
      rows, spans, n_spans, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, r_clipped, rel_bias_w, nullptr, nullptr, nullptr, n_q_heads, n_kv_heads,
      page_tokens, swa_window, swa_ring_tokens, /*num_splits=*/1, d_rel, rel_extent,
      clamp_far_rel_bias, scale_k, scale_v, sink_logits, gate_in, out);
}

// Kernel B2: RDNA3.5 (gfx1151) GQA-3 FP16 WMMA Decode/Verify Split-KV Kernel
// (64 threads = 2 Wave32 warps split along D: dh=0 handles d=0..63, dh=1 handles d=64..127).
// Groups n_r * 3 (<= 12) Q vectors per (kv_h, span, split) into 1 16x128 tile so K & V are loaded
// ONCE via coalesced uint4 instead of 3x redundantly, eliminating all per-token dot-product shuffles!
// Grid: (n_kv_heads, n_spans, num_splits), Block: 64. Requires head_dim == 128 && (H / KV) == 3.
template <int32_t kKvBits = 16, bool kBidirBlock = false>
__device__ __forceinline__ void decode_wmma_gqa3_impl(
    const AttentionRowDesc* __restrict__ rows,
    const AttentionSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    const uint16_t* __restrict__ scale_k = nullptr,
    const uint16_t* __restrict__ scale_v = nullptr,
    bool bidir_abs_rel = false,
    bool prime_far_attn = false) {
  const int32_t q_grp = static_cast<int32_t>(blockIdx.x);
  const int32_t gqa_sub = (n_q_heads > n_kv_heads * 3) ? (n_q_heads / (n_kv_heads * 3)) : 1;
  const int32_t kv_h = (gqa_sub == 1) ? q_grp : (q_grp / gqa_sub);
  const int32_t q_head_base = q_grp * 3;
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t dh = tid >> 5;
  const int32_t lane = tid & 31;
  const float tq4_lut = (kKvBits == 4) ? tq_kv::dev_tq4_lut_init(lane) : 0.0f;
  if (kv_h >= n_kv_heads || q_head_base >= n_q_heads || sp_idx >= n_spans || sp >= num_splits || tid >= 64) return;

  const AttentionSpanDesc span = spans[sp_idx];
  const int32_t slot = span.slot;
  const int32_t row0 = span.row_offset;
  const int32_t n_r = (span.n_rows < 4) ? span.n_rows : 4;
  if (n_r <= 0) return;
  const int32_t n_q = n_r * 3;  // <= 12

  const bool is_global = (swa_ring_tokens <= 0);
  const int32_t pos0 = rows[row0].pos;
  const int32_t pos_last = pos0 + n_r - 1;
  const int32_t k_start =
      is_global ? 0 : ((pos0 - swa_window + 1 > 0) ? (pos0 - swa_window + 1) : 0);
  const int32_t k_end = pos_last + 1;
  const int32_t k_span = k_end - k_start;

  int32_t chunk_start = k_start + static_cast<int32_t>((static_cast<int64_t>(k_span) * sp) / num_splits);
  int32_t chunk_end = k_start + static_cast<int32_t>((static_cast<int64_t>(k_span) * (sp + 1)) / num_splits);
  if (page_tokens == 64 && k_span >= num_splits * 64) {
    if (sp > 0) chunk_start = (chunk_start + 63) & ~63;
    if (sp + 1 < num_splits) chunk_end = (chunk_end + 63) & ~63;
    if (chunk_start > k_end) chunk_start = k_end;
    if (chunk_end > k_end) chunk_end = k_end;
  }

  const int32_t col = lane & 15;
  const int32_t half_wave = lane >> 4;
  const int32_t d_base = dh * 64;

  if (chunk_start >= chunk_end) {
    for (int32_t q_idx = dh; q_idx < n_q; q_idx += 2) {
      const int32_t r = q_idx / 3;
      const int32_t g = q_idx - r * 3;
      const int32_t h = q_head_base + g;
      const size_t p_idx =
          (static_cast<size_t>(row0 + r) * static_cast<size_t>(n_q_heads) +
           static_cast<size_t>(h)) * static_cast<size_t>(num_splits) +
          static_cast<size_t>(sp);
      if (lane == 0) {
        part_m[p_idx] = -INFINITY;
        part_l[p_idx] = 0.0f;
      }
      *reinterpret_cast<float4*>(part_o + p_idx * 128u + static_cast<size_t>(lane << 2)) =
          make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    return;
  }

  using half16 = kps::keel::gpu_compat::fp16_vec16_t;
  using float8 = kps::keel::gpu_compat::f32_vec8_t;

  struct alignas(16) DecodeWmmaSoftmaxRow {
    float s[16];
    kps::keel::gpu_compat::fp16_t p[16];
    float m;
    float l;
    float exp_old;
    float rb_far_log2;
  };
  alignas(16) __shared__ kps::keel::gpu_compat::fp16_t sK[16][128 + 8];
  alignas(16) __shared__ kps::keel::gpu_compat::fp16_t sVt[128][16 + 8];
  __shared__ DecodeWmmaSoftmaxRow sSP[16];

  // Stage Q[n_q <= 12, 128] into sK temporarily as FP16 and init sSP.
  for (int32_t q_idx = dh; q_idx < 16; q_idx += 2) {
    if (q_idx < n_q) {
      const int32_t r = q_idx / 3;
      const int32_t g = q_idx - r * 3;
      const int32_t h = q_head_base + g;
      const size_t qh_off =
          (static_cast<size_t>(row0 + r) * static_cast<size_t>(n_q_heads) +
           static_cast<size_t>(h)) * 128u + static_cast<size_t>(lane << 2);
      const float4 qv = *reinterpret_cast<const float4*>(q_in + qh_off);
      sK[q_idx][(lane << 2) + 0] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.x);
      sK[q_idx][(lane << 2) + 1] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.y);
      sK[q_idx][(lane << 2) + 2] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.z);
      sK[q_idx][(lane << 2) + 3] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.w);
    } else {
      sK[q_idx][(lane << 2) + 0] = static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
      sK[q_idx][(lane << 2) + 1] = static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
      sK[q_idx][(lane << 2) + 2] = static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
      sK[q_idx][(lane << 2) + 3] = static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
    }
    if (lane < 16) sSP[q_idx].p[lane] = static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
    if (lane == 0) {
      sSP[q_idx].m = -INFINITY;
      sSP[q_idx].l = 0.0f;
      sSP[q_idx].exp_old = 1.0f;
      float rbf = 0.0f;
      if (q_idx < n_q && clamp_far_rel_bias && rel_extent > 0) {
        const int32_t r = q_idx / 3;
        const int32_t g = q_idx - r * 3;
        const int32_t h = q_head_base + g;
        rbf = dev_eval_rel_bias(
                  row0 + r, h, n_q_heads, rel_extent, d_rel, rel_extent, true,
                  rel_bias_preproj, r_clipped, rel_bias_w) *
              1.4426950408889634074f;
      }
      sSP[q_idx].rb_far_log2 = rbf;
    }
  }
  __syncthreads();

  half16 q_reg[4];
#pragma unroll
  for (int32_t ks = 0; ks < 4; ++ks) {
    const uint4 qlo = *reinterpret_cast<const uint4*>(&sK[col][d_base + ks * 16]);
    const uint4 qhi = *reinterpret_cast<const uint4*>(&sK[col][d_base + ks * 16 + 8]);
    __builtin_memcpy(&q_reg[ks], &qlo, 16);
    __builtin_memcpy(reinterpret_cast<char*>(&q_reg[ks]) + 16, &qhi, 16);
  }
  __syncthreads();

  float8 o_acc[4];
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) {
    o_acc[db] = float8{0, 0, 0, 0, 0, 0, 0, 0};
  }

  constexpr float kLog2E = 1.4426950408889634074f;
  constexpr float kLn2 = 0.6931471805599453094f;
  const float scale_log2e = rsqrtf(128.0f) * kLog2E;
  const size_t pt_base = static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot);
  const bool fast_pow2 =
      (page_tokens == 64 && (is_global || (swa_ring_tokens > 0 && (swa_ring_tokens & (swa_ring_tokens - 1)) == 0)));
  const int32_t swa_mask = swa_ring_tokens - 1;

  const int32_t t_d = tid & 15;
  const int32_t t_g = tid >> 4;  // 0..3
  const int32_t kv_c = t_d << 3;
  const int32_t ki0 = t_g * 2;
  const int32_t ki1 = ki0 + 1;
  const int32_t ki2 = ki0 + 8;
  const int32_t ki3 = ki2 + 1;

  auto resolve_off = [&](int32_t kp) __attribute__((always_inline)) -> uint32_t {
    int32_t phys;
    int32_t within;
    if (fast_pow2) {
      const int32_t eff = is_global ? kp : (kp & swa_mask);
      phys = page_table[pt_base + static_cast<size_t>(eff >> 6)];
      within = eff & 63;
    } else {
      const int32_t eff = is_global ? kp : (kp % swa_ring_tokens);
      phys = page_table[pt_base + static_cast<size_t>(eff / page_tokens)];
      within = eff % page_tokens;
    }
    if (phys < 0) return 0xffffffffu;
    if constexpr (kKvBits == 16) {
      return static_cast<uint32_t>(
          ((static_cast<size_t>(phys) * static_cast<size_t>(page_tokens) +
            static_cast<size_t>(within)) * static_cast<size_t>(n_kv_heads) +
           static_cast<size_t>(kv_h)) * 128u + static_cast<size_t>(kv_c));
    } else {
      return static_cast<uint32_t>(
          (static_cast<size_t>(phys) * static_cast<size_t>(page_tokens) +
           static_cast<size_t>(within)) * static_cast<size_t>(n_kv_heads) +
          static_cast<size_t>(kv_h));
    }
  };

  auto resolve_quad = [&](int32_t kb_cur, int32_t kn_cur,
                          uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3)
      __attribute__((always_inline)) {
    if (page_tokens == 64 && (is_global || (swa_ring_tokens & 63) == 0)) {
      const int32_t eff0 = fast_pow2
          ? (is_global ? kb_cur : (kb_cur & swa_mask))
          : (is_global ? kb_cur : (kb_cur % swa_ring_tokens));
      const int32_t within0 = eff0 & 63;
      if (within0 + kn_cur <= 64) {
        const int32_t phys = page_table[pt_base + static_cast<size_t>(eff0 >> 6)];
        if (phys < 0) {
          o0 = o1 = o2 = o3 = 0xffffffffu;
          return;
        }
        if constexpr (kKvBits == 16) {
          const uint32_t kv_stride = static_cast<uint32_t>(n_kv_heads) * 128u;
          const uint32_t base_off = static_cast<uint32_t>(
              ((static_cast<size_t>(phys) * 64u + static_cast<size_t>(within0)) *
                   static_cast<size_t>(n_kv_heads) +
               static_cast<size_t>(kv_h)) * 128u +
              static_cast<size_t>(kv_c));
          o0 = (ki0 < kn_cur) ? (base_off + static_cast<uint32_t>(ki0) * kv_stride) : 0xffffffffu;
          o1 = (ki1 < kn_cur) ? (base_off + static_cast<uint32_t>(ki1) * kv_stride) : 0xffffffffu;
          o2 = (ki2 < kn_cur) ? (base_off + static_cast<uint32_t>(ki2) * kv_stride) : 0xffffffffu;
          o3 = (ki3 < kn_cur) ? (base_off + static_cast<uint32_t>(ki3) * kv_stride) : 0xffffffffu;
        } else {
          const uint32_t head_stride = static_cast<uint32_t>(n_kv_heads);
          const uint32_t base_h = static_cast<uint32_t>(
              (static_cast<size_t>(phys) * 64u + static_cast<size_t>(within0)) *
                  static_cast<size_t>(n_kv_heads) +
              static_cast<size_t>(kv_h));
          o0 = (ki0 < kn_cur) ? (base_h + static_cast<uint32_t>(ki0) * head_stride) : 0xffffffffu;
          o1 = (ki1 < kn_cur) ? (base_h + static_cast<uint32_t>(ki1) * head_stride) : 0xffffffffu;
          o2 = (ki2 < kn_cur) ? (base_h + static_cast<uint32_t>(ki2) * head_stride) : 0xffffffffu;
          o3 = (ki3 < kn_cur) ? (base_h + static_cast<uint32_t>(ki3) * head_stride) : 0xffffffffu;
        }
        return;
      }
    }
    o0 = (ki0 < kn_cur) ? resolve_off(kb_cur + ki0) : 0xffffffffu;
    o1 = (ki1 < kn_cur) ? resolve_off(kb_cur + ki1) : 0xffffffffu;
    o2 = (ki2 < kn_cur) ? resolve_off(kb_cur + ki2) : 0xffffffffu;
    o3 = (ki3 < kn_cur) ? resolve_off(kb_cur + ki3) : 0xffffffffu;
  };

  auto load_dec_kv = [&](const uint16_t* pool, const uint16_t* scales, uint32_t o)
      __attribute__((always_inline)) -> uint4 {
    if (o == 0xffffffffu) return make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kKvBits == 16) {
      return *reinterpret_cast<const uint4*>(pool + o);
    } else {
      return attn_load_kv8_f16_lut<kKvBits>(pool, scales, o, kv_c, tq4_lut);
    }
  };

  const bool use_prime_far = (kBidirBlock && prime_far_attn && is_global && pos0 >= 4096);
  const int32_t prime_stride = (kv_h & 1) ? 7 : 5;
  const int32_t prime_phase = (kv_h & 1) ? ((kv_h >> 1) * 2) : (kv_h >> 1);
  const float prime_log2_w = (kv_h & 1) ? 2.807354924889012f : 2.321928094887362f;

  for (int32_t kb = chunk_start; kb < chunk_end; kb += 16) {
    const int32_t kn = (chunk_end - kb < 16) ? (chunk_end - kb) : 16;
    float far_log2_w = 0.0f;
    if constexpr (kBidirBlock) {
      if (use_prime_far && kb >= 256 && (kb + 16) <= (pos0 - 2048)) {
        if ((((kb >> 4) + prime_phase) % prime_stride) != 0) continue;
        far_log2_w = prime_log2_w;
      }
    }
    uint32_t off0 = 0xffffffffu, off1 = 0xffffffffu, off2 = 0xffffffffu, off3 = 0xffffffffu;
    resolve_quad(kb, kn, off0, off1, off2, off3);
    {
      const uint4 k0 = load_dec_kv(pool_k, scale_k, off0);
      const uint4 k1 = load_dec_kv(pool_k, scale_k, off1);
      const uint4 k2 = load_dec_kv(pool_k, scale_k, off2);
      const uint4 k3 = load_dec_kv(pool_k, scale_k, off3);
      *reinterpret_cast<uint4*>(&sK[ki0][kv_c]) = k0;
      *reinterpret_cast<uint4*>(&sK[ki1][kv_c]) = k1;
      *reinterpret_cast<uint4*>(&sK[ki2][kv_c]) = k2;
      *reinterpret_cast<uint4*>(&sK[ki3][kv_c]) = k3;
    }
    __syncthreads();  // Barrier 1: sK ready AND previous sVt/sSP.p dead.

    float8 c_frag = float8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const int32_t k_off = d_base + ks * 16;
      half16 b_frag;
      const uint4 blo = *reinterpret_cast<const uint4*>(&sK[col][k_off]);
      const uint4 bhi = *reinterpret_cast<const uint4*>(&sK[col][k_off + 8]);
      __builtin_memcpy(&b_frag, &blo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &bhi, 16);
      c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ks], b_frag, c_frag);
      __builtin_amdgcn_sched_barrier(0);
    }

    if (dh == 0) {
#pragma unroll
      for (int32_t i = 3; i < 6; ++i) {
        sSP[i * 2 + half_wave].s[col] = c_frag[i];
      }
    } else {
#pragma unroll
      for (int32_t i = 0; i < 3; ++i) {
        sSP[i * 2 + half_wave].s[col] = c_frag[i];
      }
    }
    __syncthreads();  // Barrier 2: sSP.s ready AND sK dead.

    // Issue V global loads BEFORE softmax so pool_v latency hides behind softmax ALU!
    const uint4 v_pf0 = load_dec_kv(pool_v, scale_v, off0);
    const uint4 v_pf1 = load_dec_kv(pool_v, scale_v, off1);
    const uint4 v_pf2 = load_dec_kv(pool_v, scale_v, off2);
    const uint4 v_pf3 = load_dec_kv(pool_v, scale_v, off3);

    const bool far_unmasked_global =
        is_global && !clamp_far_rel_bias && (kn == 16) &&
        (kb + 15 <= pos0) && ((pos0 - (kb + 15)) >= rel_extent);

    auto run_softmax_row = [&](auto i_tag) __attribute__((always_inline)) {
      constexpr int32_t i = decltype(i_tag)::value;
      const int32_t r_local = i * 2 + half_wave;
      if (r_local >= n_q) return;
      bool valid;
      float s_val = -INFINITY;
      if (far_unmasked_global) {
        valid = true;
        s_val = fmaf(c_frag[i] + sSP[r_local].s[col], scale_log2e, far_log2_w);
      } else {
        const int32_t r = r_local / 3;
        const int32_t g = r_local - r * 3;
        const int32_t h = q_head_base + g;
        const int32_t qpos = pos0 + r;
        const int32_t qkstart =
            is_global ? 0 : ((qpos - swa_window + 1 > 0) ? (qpos - swa_window + 1) : 0);
        const int32_t kp = kb + col;
        valid = (col < kn && kp >= qkstart && kp <= (kBidirBlock ? pos_last : qpos));
        if (valid) {
          const float dot = c_frag[i] + sSP[r_local].s[col];
          const int32_t dist = qpos - kp;
          const int32_t eff_dist = (dist >= 0) ? dist : (bidir_abs_rel ? -dist : -1);
          float rb_log2 = 0.0f;
          if (eff_dist >= rel_extent) {
            rb_log2 = clamp_far_rel_bias ? sSP[r_local].rb_far_log2 : 0.0f;
          } else if (eff_dist >= 0) {
            rb_log2 = dev_eval_rel_bias(
                          row0 + r, h, n_q_heads, eff_dist, d_rel, rel_extent, clamp_far_rel_bias,
                          rel_bias_preproj, r_clipped, rel_bias_w) *
                      kLog2E;
          }
          s_val = fmaf(dot, scale_log2e, rb_log2);
        }
      }
      float tmax = s_val;
      tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16));
      tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));
      float m_old = sSP[r_local].m;
      float l_old = sSP[r_local].l;
      float exp_old = 1.0f;
      if (tmax > m_old) {
        exp_old = isfinite(m_old) ? exp2f(m_old - tmax) : 0.0f;
        l_old *= exp_old;
#pragma unroll
        for (int32_t db = 0; db < 4; ++db) o_acc[db][i] *= exp_old;
        m_old = tmax;
      }
      const float p_val = (valid && isfinite(m_old)) ? exp2f(s_val - m_old) : 0.0f;
      float tsum = p_val;
      tsum += __shfl_xor(tsum, 8, 16);
      tsum += __shfl_xor(tsum, 4, 16);
      tsum += __shfl_xor(tsum, 2, 16);
      tsum += __shfl_xor(tsum, 1, 16);
      if (col == 0) {
        sSP[r_local].m = m_old;
        sSP[r_local].l = l_old + tsum;
        sSP[r_local].exp_old = exp_old;
      }
      sSP[r_local].p[col] = static_cast<kps::keel::gpu_compat::fp16_t>(p_val);
      __builtin_amdgcn_sched_barrier(0);
    };

    if (dh == 0) {
      run_softmax_row(std::integral_constant<int32_t, 0>{});
      run_softmax_row(std::integral_constant<int32_t, 1>{});
      run_softmax_row(std::integral_constant<int32_t, 2>{});
    } else {
      run_softmax_row(std::integral_constant<int32_t, 3>{});
      run_softmax_row(std::integral_constant<int32_t, 4>{});
      run_softmax_row(std::integral_constant<int32_t, 5>{});
    }

    // Transpose-store V into sVt[128][24] via packed half2 stores.
    {
      auto pack_lo = [](uint32_t a, uint32_t b) __attribute__((always_inline)) -> uint32_t {
        return (a & 0xFFFFu) | ((b & 0xFFFFu) << 16);
      };
      auto pack_hi = [](uint32_t a, uint32_t b) __attribute__((always_inline)) -> uint32_t {
        return (a >> 16) | (b & 0xFFFF0000u);
      };
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 0][ki0]) = pack_lo(v_pf0.x, v_pf1.x);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 1][ki0]) = pack_hi(v_pf0.x, v_pf1.x);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 2][ki0]) = pack_lo(v_pf0.y, v_pf1.y);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 3][ki0]) = pack_hi(v_pf0.y, v_pf1.y);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 4][ki0]) = pack_lo(v_pf0.z, v_pf1.z);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 5][ki0]) = pack_hi(v_pf0.z, v_pf1.z);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 6][ki0]) = pack_lo(v_pf0.w, v_pf1.w);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 7][ki0]) = pack_hi(v_pf0.w, v_pf1.w);

      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 0][ki2]) = pack_lo(v_pf2.x, v_pf3.x);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 1][ki2]) = pack_hi(v_pf2.x, v_pf3.x);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 2][ki2]) = pack_lo(v_pf2.y, v_pf3.y);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 3][ki2]) = pack_hi(v_pf2.y, v_pf3.y);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 4][ki2]) = pack_lo(v_pf2.z, v_pf3.z);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 5][ki2]) = pack_hi(v_pf2.z, v_pf3.z);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 6][ki2]) = pack_lo(v_pf2.w, v_pf3.w);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 7][ki2]) = pack_hi(v_pf2.w, v_pf3.w);
    }
    __syncthreads();  // Barrier 3: sSP.p, sExpOld, and sVt ready.

    if (dh == 0) {
#pragma unroll
      for (int32_t i = 3; i < 6; ++i) {
        const float eo = sSP[i * 2 + half_wave].exp_old;
        if (eo != 1.0f) {
#pragma unroll
          for (int32_t db = 0; db < 4; ++db) o_acc[db][i] *= eo;
        }
      }
    } else {
#pragma unroll
      for (int32_t i = 0; i < 3; ++i) {
        const float eo = sSP[i * 2 + half_wave].exp_old;
        if (eo != 1.0f) {
#pragma unroll
          for (int32_t db = 0; db < 4; ++db) o_acc[db][i] *= eo;
        }
      }
    }
    {
      half16 p_frag;
      const uint4 plo = *reinterpret_cast<const uint4*>(&sSP[col].p[0]);
      const uint4 phi = *reinterpret_cast<const uint4*>(&sSP[col].p[8]);
      __builtin_memcpy(&p_frag, &plo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&p_frag) + 16, &phi, 16);
#pragma unroll
      for (int32_t db = 0; db < 4; ++db) {
        half16 v_frag;
        const int32_t d_col = d_base + db * 16 + col;
        const uint4 vlo = *reinterpret_cast<const uint4*>(&sVt[d_col][0]);
        const uint4 vhi = *reinterpret_cast<const uint4*>(&sVt[d_col][8]);
        __builtin_memcpy(&v_frag, &vlo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&v_frag) + 16, &vhi, 16);
        o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[db]);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
  }

#pragma unroll
  for (int32_t i = 0; i < 6; ++i) {
    const int32_t r_local = i * 2 + half_wave;
    if (r_local < n_q) {
      const int32_t r = r_local / 3;
      const int32_t g = r_local - r * 3;
      const int32_t h = q_head_base + g;
      const size_t p_idx =
          (static_cast<size_t>(row0 + r) * static_cast<size_t>(n_q_heads) +
           static_cast<size_t>(h)) * static_cast<size_t>(num_splits) +
          static_cast<size_t>(sp);
      if (dh == 0 && col == 0) {
        const float mv = sSP[r_local].m;
        part_m[p_idx] = isfinite(mv) ? (mv * kLn2) : -INFINITY;
        part_l[p_idx] = sSP[r_local].l;
      }
#pragma unroll
      for (int32_t db = 0; db < 4; ++db) {
        part_o[p_idx * 128u + static_cast<size_t>(d_base + db * 16 + col)] = o_acc[db][i];
      }
    }
  }
}

__global__ void __launch_bounds__(64, 5) k_flash_attn_decode_wmma_gqa3_f16(
    const AttentionRowDesc* __restrict__ rows,
    const AttentionSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  decode_wmma_gqa3_impl<16>(
      rows, spans, n_spans, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, r_clipped, rel_bias_w, part_m, part_l, part_o, n_q_heads, n_kv_heads,
      page_tokens, swa_window, swa_ring_tokens, num_splits, d_rel, rel_extent, clamp_far_rel_bias);
}

template <int32_t kKvBits>
__global__ void __launch_bounds__(64, 5) k_flash_attn_decode_wmma_gqa3_tq(
    const AttentionRowDesc* __restrict__ rows,
    const AttentionSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  decode_wmma_gqa3_impl<kKvBits, false>(
      rows, spans, n_spans, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, r_clipped, rel_bias_w, part_m, part_l, part_o, n_q_heads, n_kv_heads,
      page_tokens, swa_window, swa_ring_tokens, num_splits, d_rel, rel_extent, clamp_far_rel_bias,
      scale_k, scale_v, false);
}

// Bidirectional-block SoloSpec draft variant of GQA-3 FP16 WMMA Split-KV attention.
// Uses hardware 16x16x16 WMMA across (3 Q-heads x 4 draft rows = 12 queries) x 16 K/V tokens.
template <int32_t kKvBits>
__global__ void __launch_bounds__(64, 5) k_flash_attn_solospec_draft_wmma_gqa3_tq(
    const AttentionRowDesc* __restrict__ rows,
    const AttentionSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    bool bidir_abs_rel,
    bool prime_far_attn = false) {
  decode_wmma_gqa3_impl<kKvBits, true>(
      rows, spans, n_spans, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, r_clipped, rel_bias_w, part_m, part_l, part_o, n_q_heads, n_kv_heads,
      page_tokens, swa_window, swa_ring_tokens, num_splits, d_rel, rel_extent, clamp_far_rel_bias,
      scale_k, scale_v, bidir_abs_rel, prime_far_attn);
}

// 6-wave (192-thread) GQA-6 FP16 WMMA Split-KV kernel for linear causal prompt-reuse chains
// (M = 5..16). All 6 Q-heads of a KV group x up to 16 query rows (96 queries) share one single
// Shared GQA-{3,6} FP16 WMMA Split-KV kernel implementation for linear causal prompt-reuse chains
// (M = 5..16). All kGqa Q-heads of a KV group x up to 16 query rows share one single cooperative
// K/V load per 16-key tile with in-wave online softmax (zero cross-wave reduction).
template <int32_t kKvBits, int32_t kGqa>
__device__ __forceinline__ void prompt_chain_wmma_gqa_tq_impl(
    const AttentionRowDesc* __restrict__ rows,
    const AttentionSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  static_assert(kGqa == 3 || kGqa == 6, "prompt_chain_wmma_gqa_tq_impl supports kGqa 3 or 6");
  constexpr int32_t kThreads = kGqa * 32;
  const int32_t kv_h = static_cast<int32_t>(blockIdx.x);
  const int32_t sp_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t g = tid >> 5;           // 0..kGqa-1 (Q-head within GQA group)
  const int32_t lane = tid & 31;        // 0..31
  const int32_t col = lane & 15;        // 0..15
  const int32_t half_wave = lane >> 4;  // 0 or 1
  if (kv_h >= n_kv_heads || sp_idx >= n_spans || sp >= num_splits || tid >= kThreads) return;

  const int32_t h = kv_h * kGqa + g;
  const bool active_head = (h < n_q_heads);
  const float tq4_lut = (kKvBits == 4) ? tq_kv::dev_tq4_lut_init(lane) : 0.0f;

  const AttentionSpanDesc span = spans[sp_idx];
  const int32_t slot = span.slot;
  const int32_t row0 = span.row_offset;
  const int32_t n_r = (span.n_rows < 16) ? span.n_rows : 16;
  if (n_r <= 0) return;

  const bool is_global = (swa_ring_tokens <= 0);
  const int32_t pos0 = rows[row0].pos;
  const int32_t pos_last = pos0 + n_r - 1;
  const int32_t k_start =
      is_global ? 0 : ((pos0 - swa_window + 1 > 0) ? (pos0 - swa_window + 1) : 0);
  const int32_t k_end = pos_last + 1;
  const int32_t k_span = k_end - k_start;

  int32_t chunk_start =
      k_start + static_cast<int32_t>((static_cast<int64_t>(k_span) * sp) / num_splits);
  int32_t chunk_end =
      k_start + static_cast<int32_t>((static_cast<int64_t>(k_span) * (sp + 1)) / num_splits);
  if (page_tokens == 64 && k_span >= num_splits * 64) {
    if (sp > 0) chunk_start = (chunk_start + 63) & ~63;
    if (sp + 1 < num_splits) chunk_end = (chunk_end + 63) & ~63;
    if (chunk_start > k_end) chunk_start = k_end;
    if (chunk_end > k_end) chunk_end = k_end;
  }

  if (chunk_start >= chunk_end) {
    if (active_head) {
      for (int32_t r = 0; r < n_r; ++r) {
        const size_t p_idx =
            (static_cast<size_t>(row0 + r) * static_cast<size_t>(n_q_heads) +
             static_cast<size_t>(h)) * static_cast<size_t>(num_splits) +
            static_cast<size_t>(sp);
        if (lane == 0) {
          part_m[p_idx] = -INFINITY;
          part_l[p_idx] = 0.0f;
        }
        *reinterpret_cast<float4*>(part_o + p_idx * 128u + static_cast<size_t>(lane << 2)) =
            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
    return;
  }

  using half16 = kps::keel::gpu_compat::fp16_vec16_t;
  using float8 = kps::keel::gpu_compat::f32_vec8_t;

  alignas(16) __shared__ kps::keel::gpu_compat::fp16_t sK[16][128 + 8];
  alignas(16) __shared__ kps::keel::gpu_compat::fp16_t sVt[128][16 + 8];
  alignas(16) __shared__ kps::keel::gpu_compat::fp16_t sP[kGqa][16][16 + 8];
  alignas(16) __shared__ kps::keel::gpu_compat::fp16_t sQ_hi[kGqa][16][64 + 8];
  alignas(16) __shared__ float s_rb_far[kGqa][16];

  constexpr float kLog2E = 1.4426950408889634074f;
  constexpr float kLn2 = 0.6931471805599453094f;
  const float scale_log2e = rsqrtf(128.0f) * kLog2E;

  if (lane < 16) {
    float rbf = 0.0f;
    if (active_head && lane < n_r && clamp_far_rel_bias && rel_extent > 0) {
      rbf = dev_eval_rel_bias(
                row0 + lane, h, n_q_heads, rel_extent, d_rel, rel_extent, true,
                rel_bias_preproj, r_clipped, rel_bias_w) *
            kLog2E;
    }
    s_rb_far[g][lane] = rbf;
  }

  // Keep Q[0..63] in registers (32 VGPRs) and stage Q[64..127] in per-wave LDS (13.8 KiB)
  // so total LDS stays 29.3 KiB <= 32 KiB (4 WGs/WGP) and VGPRs stay spill-free!
  half16 q_reg[4];
  if (active_head && col < n_r) {
    const size_t qh_base =
        (static_cast<size_t>(row0 + col) * static_cast<size_t>(n_q_heads) +
         static_cast<size_t>(h)) * 128u;
#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const size_t q_off = qh_base + static_cast<size_t>(ks * 16);
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        const float4 qv =
            *reinterpret_cast<const float4*>(q_in + q_off + static_cast<size_t>(j * 4));
        q_reg[ks][j * 4 + 0] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.x);
        q_reg[ks][j * 4 + 1] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.y);
        q_reg[ks][j * 4 + 2] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.z);
        q_reg[ks][j * 4 + 3] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.w);
      }
    }
    if (half_wave == 0) {
#pragma unroll
      for (int32_t ks = 0; ks < 4; ++ks) {
        const size_t q_off = qh_base + static_cast<size_t>((ks + 4) * 16);
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          const float4 qv =
              *reinterpret_cast<const float4*>(q_in + q_off + static_cast<size_t>(j * 4));
          sQ_hi[g][col][ks * 16 + j * 4 + 0] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.x);
          sQ_hi[g][col][ks * 16 + j * 4 + 1] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.y);
          sQ_hi[g][col][ks * 16 + j * 4 + 2] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.z);
          sQ_hi[g][col][ks * 16 + j * 4 + 3] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.w);
        }
      }
    }
  } else {
#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        q_reg[ks][j] = static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
      }
    }
    if (half_wave == 0) {
#pragma unroll
      for (int32_t j = 0; j < 64; ++j) {
        sQ_hi[g][col][j] = static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
      }
    }
  }

  float m_cur[8];
  float l_cur[8];
  float8 o_acc[8];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    m_cur[i] = -INFINITY;
    l_cur[i] = 0.0f;
    o_acc[i] = float8{0, 0, 0, 0, 0, 0, 0, 0};
  }

  const size_t pt_base = static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot);
  const bool fast_pow2 =
      (page_tokens == 64 &&
       (is_global || (swa_ring_tokens > 0 && (swa_ring_tokens & (swa_ring_tokens - 1)) == 0)));
  const int32_t swa_mask = swa_ring_tokens - 1;

  auto resolve_tok_head = [&](int32_t kp) __attribute__((always_inline)) -> uint32_t {
    int32_t phys;
    int32_t within;
    if (fast_pow2) {
      const int32_t eff = is_global ? kp : (kp & swa_mask);
      phys = page_table[pt_base + static_cast<size_t>(eff >> 6)];
      within = eff & 63;
    } else {
      const int32_t eff = is_global ? kp : (kp % swa_ring_tokens);
      phys = page_table[pt_base + static_cast<size_t>(eff / page_tokens)];
      within = eff % page_tokens;
    }
    if (phys < 0) return 0xffffffffu;
    return static_cast<uint32_t>(
        (static_cast<size_t>(phys) * static_cast<size_t>(page_tokens) +
         static_cast<size_t>(within)) * static_cast<size_t>(n_kv_heads) +
        static_cast<size_t>(kv_h));
  };

  auto load_chunk8 = [&](const uint16_t* pool, const uint16_t* scales,
                         int32_t kb, int32_t kn, int32_t ki, int32_t kv_c,
                         bool single_pg, uint32_t base_h) __attribute__((always_inline)) -> uint4 {
    if (ki >= kn) return make_uint4(0u, 0u, 0u, 0u);
    const uint32_t h_idx =
        single_pg ? ((base_h == 0xffffffffu)
                         ? 0xffffffffu
                         : (base_h + static_cast<uint32_t>(ki) * static_cast<uint32_t>(n_kv_heads)))
                  : resolve_tok_head(kb + ki);
    if (h_idx == 0xffffffffu) return make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kKvBits == 16) {
      return *reinterpret_cast<const uint4*>(
          pool + static_cast<size_t>(h_idx) * 128u + static_cast<size_t>(kv_c));
    } else {
      return attn_load_kv8_f16_lut<kKvBits>(pool, scales, h_idx, kv_c, tq4_lut);
    }
  };

  auto store_v_chunk8 = [&](int32_t ki, int32_t kv_c, const uint4& vv) __attribute__((always_inline)) {
    kps::keel::gpu_compat::fp16_t tmp[8];
    __builtin_memcpy(tmp, &vv, 16);
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      sVt[kv_c + j][ki] = tmp[j];
    }
  };

  // Precompute fixed cooperative load indices for kThreads across 512 chunks (256 K + 256 V).
  // Zero intra-wave divergence for both kGqa=6 (192 threads) and kGqa=3 (96 threads).
  const int32_t c0_ki = tid >> 4;
  const int32_t c0_kv_c = (tid & 15) << 3;
  const int32_t c1_idx = tid + kThreads;
  const bool c1_is_k = (c1_idx < 256);
  const int32_t c1_loc = c1_is_k ? c1_idx : (c1_idx - 256);
  const int32_t c1_ki = c1_loc >> 4;
  const int32_t c1_kv_c = (c1_loc & 15) << 3;
  const bool has_c2 = (kGqa == 6) ? (tid < 128) : (tid < 64);
  const int32_t c2_loc = (kGqa == 6) ? (tid + 128) : (tid + 192);
  const int32_t c2_ki = c2_loc >> 4;
  const int32_t c2_kv_c = (c2_loc & 15) << 3;

  for (int32_t kb = chunk_start; kb < chunk_end; kb += 16) {
    const int32_t kn = (chunk_end - kb < 16) ? (chunk_end - kb) : 16;

    bool single_pg = false;
    uint32_t base_h = 0xffffffffu;
    if (page_tokens == 64 && (is_global || (swa_ring_tokens & 63) == 0)) {
      const int32_t eff0 = fast_pow2
          ? (is_global ? kb : (kb & swa_mask))
          : (is_global ? kb : (kb % swa_ring_tokens));
      const int32_t within0 = eff0 & 63;
      if (within0 + kn <= 64) {
        single_pg = true;
        const int32_t phys = page_table[pt_base + static_cast<size_t>(eff0 >> 6)];
        if (phys >= 0) {
          base_h = static_cast<uint32_t>(
              (static_cast<size_t>(phys) * 64u + static_cast<size_t>(within0)) *
                  static_cast<size_t>(n_kv_heads) +
              static_cast<size_t>(kv_h));
        }
      }
    }

    if constexpr (kGqa == 6) {
      // Issue all 2-3 global K/V loads per thread before LDS stores to maximize memory MLP.
      const uint4 ld0 = load_chunk8(pool_k, scale_k, kb, kn, c0_ki, c0_kv_c, single_pg, base_h);
      const uint4 ld1 = c1_is_k
          ? load_chunk8(pool_k, scale_k, kb, kn, c1_ki, c1_kv_c, single_pg, base_h)
          : load_chunk8(pool_v, scale_v, kb, kn, c1_ki, c1_kv_c, single_pg, base_h);
      const uint4 ld2 = has_c2
          ? load_chunk8(pool_v, scale_v, kb, kn, c2_ki, c2_kv_c, single_pg, base_h)
          : make_uint4(0u, 0u, 0u, 0u);

      *reinterpret_cast<uint4*>(&sK[c0_ki][c0_kv_c]) = ld0;
      if (c1_is_k) {
        *reinterpret_cast<uint4*>(&sK[c1_ki][c1_kv_c]) = ld1;
      } else {
        store_v_chunk8(c1_ki, c1_kv_c, ld1);
      }
      if (has_c2) {
        store_v_chunk8(c2_ki, c2_kv_c, ld2);
      }
    } else {
      // kGqa == 3 (96 threads = 3 waves): waves 0..2 load 0..95 and 96..191; waves 0..1 load 192..255.
      const uint4 lk0 = load_chunk8(pool_k, scale_k, kb, kn, c0_ki, c0_kv_c, single_pg, base_h);
      const uint4 lk1 = load_chunk8(pool_k, scale_k, kb, kn, c1_ki, c1_kv_c, single_pg, base_h);
      const uint4 lk2 = has_c2
          ? load_chunk8(pool_k, scale_k, kb, kn, c2_ki, c2_kv_c, single_pg, base_h)
          : make_uint4(0u, 0u, 0u, 0u);
      const uint4 lv0 = load_chunk8(pool_v, scale_v, kb, kn, c0_ki, c0_kv_c, single_pg, base_h);
      const uint4 lv1 = load_chunk8(pool_v, scale_v, kb, kn, c1_ki, c1_kv_c, single_pg, base_h);
      const uint4 lv2 = has_c2
          ? load_chunk8(pool_v, scale_v, kb, kn, c2_ki, c2_kv_c, single_pg, base_h)
          : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sK[c0_ki][c0_kv_c]) = lk0;
      *reinterpret_cast<uint4*>(&sK[c1_ki][c1_kv_c]) = lk1;
      if (has_c2) *reinterpret_cast<uint4*>(&sK[c2_ki][c2_kv_c]) = lk2;
      store_v_chunk8(c0_ki, c0_kv_c, lv0);
      store_v_chunk8(c1_ki, c1_kv_c, lv1);
      if (has_c2) store_v_chunk8(c2_ki, c2_kv_c, lv2);
    }
    __syncthreads();  // Barrier 1: sK and sVt ready for all kGqa waves.

    if (active_head) {
      // 1) QK^T [16 rows x 16 keys] via 8 hardware FP16 WMMAs (complete dot product in wave!).
      float8 c_frag = float8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int32_t ks = 0; ks < 4; ++ks) {
        half16 b_frag;
        const uint4 blo = *reinterpret_cast<const uint4*>(&sK[col][ks * 16]);
        const uint4 bhi = *reinterpret_cast<const uint4*>(&sK[col][ks * 16 + 8]);
        __builtin_memcpy(&b_frag, &blo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &bhi, 16);
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ks], b_frag, c_frag);
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll 1
      for (int32_t ks = 0; ks < 4; ++ks) {
        half16 a_frag;
        half16 b_frag;
        const uint4 alo = *reinterpret_cast<const uint4*>(&sQ_hi[g][col][ks * 16]);
        const uint4 ahi = *reinterpret_cast<const uint4*>(&sQ_hi[g][col][ks * 16 + 8]);
        const uint4 blo = *reinterpret_cast<const uint4*>(&sK[col][(ks + 4) * 16]);
        const uint4 bhi = *reinterpret_cast<const uint4*>(&sK[col][(ks + 4) * 16 + 8]);
        __builtin_memcpy(&a_frag, &alo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&a_frag) + 16, &ahi, 16);
        __builtin_memcpy(&b_frag, &blo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &bhi, 16);
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        __builtin_amdgcn_sched_barrier(0);
      }

      // 2) In-register online softmax across all 16 rows (half-wave 0: even rows, half-wave 1: odd).
      const bool far_unmasked_global =
          is_global && !clamp_far_rel_bias && (kn == 16) &&
          (kb + 15 <= pos0) && ((pos0 - (kb + 15)) >= rel_extent);

#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t r = i * 2 + half_wave;
        if (r < n_r) {
          bool valid;
          float s_val = -INFINITY;
          if (far_unmasked_global) {
            valid = true;
            s_val = c_frag[i] * scale_log2e;
          } else {
            const int32_t qpos = pos0 + r;
            const int32_t qkstart =
                is_global ? 0 : ((qpos - swa_window + 1 > 0) ? (qpos - swa_window + 1) : 0);
            const int32_t kp = kb + col;
            valid = (col < kn && kp >= qkstart && kp <= qpos);
            if (valid) {
              const int32_t dist = qpos - kp;
              float rb_log2 = 0.0f;
              if (dist >= rel_extent) {
                rb_log2 = clamp_far_rel_bias ? s_rb_far[g][r] : 0.0f;
              } else if (dist >= 0) {
                rb_log2 = dev_eval_rel_bias(
                              row0 + r, h, n_q_heads, dist, d_rel, rel_extent, clamp_far_rel_bias,
                              rel_bias_preproj, r_clipped, rel_bias_w) *
                          kLog2E;
              }
              s_val = fmaf(c_frag[i], scale_log2e, rb_log2);
            }
          }
          float tmax = s_val;
          tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16));
          tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
          tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16));
          tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));
          if (tmax > m_cur[i]) {
            const float exp_old = isfinite(m_cur[i]) ? exp2f(m_cur[i] - tmax) : 0.0f;
            l_cur[i] *= exp_old;
#pragma unroll
            for (int32_t db = 0; db < 8; ++db) o_acc[db][i] *= exp_old;
            m_cur[i] = tmax;
          }
          const float p_val = (valid && isfinite(m_cur[i])) ? exp2f(s_val - m_cur[i]) : 0.0f;
          float tsum = p_val;
          tsum += __shfl_xor(tsum, 8, 16);
          tsum += __shfl_xor(tsum, 4, 16);
          tsum += __shfl_xor(tsum, 2, 16);
          tsum += __shfl_xor(tsum, 1, 16);
          l_cur[i] += tsum;
          sP[g][r][col] = static_cast<kps::keel::gpu_compat::fp16_t>(p_val);
        } else {
          sP[g][r][col] = static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
        }
        __builtin_amdgcn_sched_barrier(0);
      }

#if defined(__HIP_DEVICE_COMPILE__)
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif

      // 3) P @ V [16 rows x 128 dims] via 8 hardware FP16 WMMAs (per-wave sP[g], zero WG barrier).
      half16 p_frag;
      {
        const uint4 plo = *reinterpret_cast<const uint4*>(&sP[g][col][0]);
        const uint4 phi = *reinterpret_cast<const uint4*>(&sP[g][col][8]);
        __builtin_memcpy(&p_frag, &plo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&p_frag) + 16, &phi, 16);
      }
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        half16 v_frag;
        const uint4 vlo = *reinterpret_cast<const uint4*>(&sVt[db * 16 + col][0]);
        const uint4 vhi = *reinterpret_cast<const uint4*>(&sVt[db * 16 + col][8]);
        __builtin_memcpy(&v_frag, &vlo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&v_frag) + 16, &vhi, 16);
        o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[db]);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    __syncthreads();  // Barrier 2: all 6 waves done reading sK/sVt before next tile.
  }

  if (!active_head) return;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t r = i * 2 + half_wave;
    if (r < n_r) {
      const size_t p_idx =
          (static_cast<size_t>(row0 + r) * static_cast<size_t>(n_q_heads) +
           static_cast<size_t>(h)) * static_cast<size_t>(num_splits) +
          static_cast<size_t>(sp);
      if (col == 0) {
        part_m[p_idx] = isfinite(m_cur[i]) ? (m_cur[i] * kLn2) : -INFINITY;
        part_l[p_idx] = l_cur[i];
      }
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        part_o[p_idx * 128u + static_cast<size_t>(db * 16 + col)] = o_acc[db][i];
      }
    }
  }
}

template <int32_t kKvBits>
__global__ void __launch_bounds__(192) k_flash_attn_prompt_chain_wmma_gqa6_tq(
    const AttentionRowDesc* __restrict__ rows,
    const AttentionSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  prompt_chain_wmma_gqa_tq_impl<kKvBits, 6>(
      rows, spans, n_spans, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      scale_k, scale_v, rel_bias_preproj, r_clipped, rel_bias_w, part_m, part_l, part_o,
      n_q_heads, n_kv_heads, page_tokens, swa_window, swa_ring_tokens, num_splits,
      d_rel, rel_extent, clamp_far_rel_bias);
}

template <int32_t kKvBits>
__global__ void __launch_bounds__(96) k_flash_attn_prompt_chain_wmma_gqa3_tq(
    const AttentionRowDesc* __restrict__ rows,
    const AttentionSpanDesc* __restrict__ spans,
    int32_t n_spans,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  prompt_chain_wmma_gqa_tq_impl<kKvBits, 3>(
      rows, spans, n_spans, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      scale_k, scale_v, rel_bias_preproj, r_clipped, rel_bias_w, part_m, part_l, part_o,
      n_q_heads, n_kv_heads, page_tokens, swa_window, swa_ring_tokens, num_splits,
      d_rel, rel_extent, clamp_far_rel_bias);
}

// 4-wave (128-thread) GQA-{3,6} FP16 WMMA Split-KV kernel implementation for SoloSpec verification
// trees, chains, and M<=8 bidirectional draft blocks:
//   - kGqa == 6 (M=2..4): half_id splits Q-heads 0..2 vs 3..5 (up to 4 rows x 3 heads = 12 q/half)
//   - kGqa == 3 (M=2..8): half_id splits rows 0..3 vs 4..7 (up to 4 rows x 3 heads = 12 q/half)
//   - kPrimeDraft == true: optional {5, 7} coprime reciprocal-prime far-history sampling for draft.
// All 4 waves share ONE cooperative 16-key K/V load per KV head (1x DRAM read across 24 queries!),
// software-pipelined K & V prefetch overlapped with 8 hardware FP16 WMMAs, 14.4 KiB LDS (4 WGs/WGP).
template <int32_t kKvBits, int32_t kGqa, bool kPrimeDraft = false>
__device__ __forceinline__ void solospec_wmma_gqa_tq_impl(
    const SoloSpecAttnRowDesc* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    bool prime_far_attn = false) {
  static_assert(kGqa == 3 || kGqa == 6, "solospec_wmma_gqa_tq_impl supports kGqa 3 or 6");
  constexpr int32_t kMaxRows = (kGqa == 6) ? 4 : 8;
  const int32_t kv_h = static_cast<int32_t>(blockIdx.x);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;         // 0..3
  const int32_t g_half = wave >> 1;      // GQA-6: Q-heads 0..2 / 3..5; GQA-3: rows 0..3 / 4..7
  const int32_t dh = wave & 1;           // 0: d[0..63], 1: d[64..127]
  const int32_t lane = tid & 31;
  const int32_t col = lane & 15;
  const int32_t half_wave = lane >> 4;
  if (kv_h >= n_kv_heads || n_rows <= 0 || sp >= num_splits || tid >= 128) return;

  const int32_t n_r = (n_rows < kMaxRows) ? n_rows : kMaxRows;
  const int32_t row_base = (kGqa == 6) ? 0 : (g_half * 4);
  const int32_t n_r_half = (kGqa == 6)
      ? n_r
      : ((n_r > row_base) ? ((n_r - row_base < 4) ? (n_r - row_base) : 4) : 0);
  const int32_t n_q = n_r_half * 3;  // <= 12 queries per g_half
  const int32_t q_head_base = (kGqa == 6) ? (kv_h * 6 + g_half * 3) : (kv_h * 3);
  const int32_t d_base = dh * 64;
  const bool is_global = (swa_ring_tokens <= 0);
  const float tq4_lut = (kKvBits == 4) ? tq_kv::dev_tq4_lut_init(lane) : 0.0f;

  struct SharedMetaPod {
    int32_t slot;
    int32_t logical_pos;
    int32_t block_base_pos;
    int32_t block_len;
    int32_t row_block_base;
    uint32_t ancestry_mask;
    uint32_t flags;
  };
  struct alignas(16) SharedSP {
    kps::keel::gpu_compat::fp16_t p[16];  // offset 0 (16-byte aligned for uint4 loads)
    float s[16];
    float m;
    float l;
    float exp_old;
    float rb_far_log2;
  };

  alignas(16) __shared__ kps::keel::gpu_compat::fp16_t sK[16][128 + 8];
  alignas(16) __shared__ kps::keel::gpu_compat::fp16_t sVt[128][16 + 8];
  alignas(16) __shared__ SharedSP sSP[2][16];
  __shared__ SharedMetaPod s_meta[kMaxRows];
  __shared__ int32_t s_swa_kstart[kMaxRows];
  __shared__ int32_t s_start[kMaxRows];
  __shared__ int32_t s_end[kMaxRows];
  __shared__ int32_t s_union_start;
  __shared__ int32_t s_union_end;
  __shared__ int32_t s_max_start;
  __shared__ int32_t s_min_end;
  __shared__ int32_t s_min_lpos;
  __shared__ int32_t s_max_swa_ks;

  if (tid == 0) {
    int32_t u_start = 0x7fffffff;
    int32_t u_end = -1;
    int32_t max_st = -1;
    int32_t min_en = 0x7fffffff;
    int32_t min_lp = 0x7fffffff;
    int32_t max_sk = 0;
    for (int32_t r = 0; r < kMaxRows; ++r) {
      if (r < n_r) {
        const SoloSpecAttnRowDesc md = rows[r];
        s_meta[r] = {md.slot, md.logical_pos, md.block_base_pos, md.block_len,
                     md.row_block_base, md.ancestry_mask, md.flags};
        const int32_t ks =
            is_global ? 0 : ((md.logical_pos - swa_window + 1 > 0) ? (md.logical_pos - swa_window + 1) : 0);
        s_swa_kstart[r] = ks;
        const int32_t k_end = md.block_base_pos + md.block_len;
        const int32_t k_span = k_end - ks;
        int32_t ms = (k_span > 0) ? (ks + static_cast<int32_t>((static_cast<int64_t>(k_span) * sp) / num_splits)) : 0;
        int32_t me = (k_span > 0) ? (ks + static_cast<int32_t>((static_cast<int64_t>(k_span) * (sp + 1)) / num_splits)) : 0;
        if (page_tokens == 64 && k_span >= num_splits * 64) {
          if (sp > 0) ms = (ms + 63) & ~63;
          if (sp + 1 < num_splits) me = (me + 63) & ~63;
          if (ms > k_end) ms = k_end;
          if (me > k_end) me = k_end;
        }
        if ((md.flags & kVisibleHistorySplits) && md.ancestry_mask) {
          ms = visible_split_edge(md, ks, sp, num_splits, page_tokens);
          me = visible_split_edge(md, ks, sp + 1, num_splits, page_tokens);
        }
        s_start[r] = ms;
        s_end[r] = me;
        if (ms < me) {
          if (ms < u_start) u_start = ms;
          if (me > u_end) u_end = me;
        }
        if (ms > max_st) max_st = ms;
        if (me < min_en) min_en = me;
        if (md.logical_pos < min_lp) min_lp = md.logical_pos;
        if (ks > max_sk) max_sk = ks;
      } else {
        const SoloSpecAttnRowDesc md0 = rows[0];
        s_meta[r] = {md0.slot, md0.logical_pos, md0.block_base_pos, md0.block_len,
                     md0.row_block_base, md0.ancestry_mask, md0.flags};
        s_swa_kstart[r] = 0;
        s_start[r] = 0;
        s_end[r] = 0;
      }
    }
    s_union_start = u_start;
    s_union_end = u_end;
    s_max_start = max_st;
    s_min_end = min_en;
    s_min_lpos = min_lp;
    s_max_swa_ks = max_sk;
  }
  __syncthreads();

  const int32_t union_start = s_union_start;
  const int32_t union_end = s_union_end;
  const int32_t min_lpos = s_min_lpos;

  const bool use_prime_far = (kPrimeDraft && prime_far_attn && is_global && min_lpos >= 4096);
  const int32_t prime_stride = (kv_h & 1) ? 7 : 5;
  const int32_t prime_phase = (kv_h & 1) ? ((kv_h >> 1) * 2) : (kv_h >> 1);
  const float prime_log2_w = (kv_h & 1) ? 2.807354924889012f : 2.321928094887362f;

  auto advance_kb = [&](int32_t kb) __attribute__((always_inline)) -> int32_t {
    if constexpr (kPrimeDraft) {
      if (use_prime_far) {
        while (kb < union_end && kb >= 256 && (kb + 16) <= (min_lpos - 2048)) {
          if ((((kb >> 4) + prime_phase) % prime_stride) == 0) break;
          kb += 16;
        }
      }
    }
    return kb;
  };

  const int32_t kb_first = (union_start < union_end) ? advance_kb(union_start) : union_end;
  if (kb_first >= union_end) {
    if (dh == 0) {
      for (int32_t r_local = 0; r_local < n_q; ++r_local) {
        const int32_t r_off = r_local / 3;
        const int32_t r = row_base + r_off;
        const int32_t h = q_head_base + (r_local - r_off * 3);
        if (h < n_q_heads) {
          const size_t p_idx =
              (static_cast<size_t>(r) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(h)) *
                  static_cast<size_t>(num_splits) +
              static_cast<size_t>(sp);
          if (lane == 0) {
            part_m[p_idx] = -INFINITY;
            part_l[p_idx] = 0.0f;
          }
          *reinterpret_cast<float4*>(part_o + p_idx * 128u + static_cast<size_t>(lane << 2)) =
              make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
    }
    return;
  }

  using half16 = kps::keel::gpu_compat::fp16_vec16_t;
  using float8 = kps::keel::gpu_compat::f32_vec8_t;

  constexpr float kLog2E = 1.4426950408889634074f;
  constexpr float kLn2 = 0.6931471805599453094f;
  const float scale_log2e = rsqrtf(128.0f) * kLog2E;

  // Initialize sSP[g_half][0..15] (including zero padding for unused rows n_q..15).
  if (dh == 0 && lane < 16) {
    sSP[g_half][lane].m = -INFINITY;
    sSP[g_half][lane].l = 0.0f;
    sSP[g_half][lane].exp_old = 1.0f;
    float rbf = 0.0f;
    if (lane < n_q && clamp_far_rel_bias && rel_extent > 0) {
      const int32_t r_off = lane / 3;
      const int32_t r = row_base + r_off;
      const int32_t h = q_head_base + (lane - r_off * 3);
      if (h < n_q_heads) {
        rbf = dev_eval_rel_bias(
                  r, h, n_q_heads, rel_extent, d_rel, rel_extent, true,
                  rel_bias_preproj, r_clipped, rel_bias_w) *
              kLog2E;
      }
    }
    sSP[g_half][lane].rb_far_log2 = rbf;
    if (lane >= n_q) {
      *reinterpret_cast<uint4*>(&sSP[g_half][lane].p[0]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sSP[g_half][lane].p[8]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  // Load 64 dims of Q for col = r_local (0..n_q-1) into registers (32 VGPRs, zero LDS).
  half16 q_reg[4];
  if (col < n_q) {
    const int32_t r_off = col / 3;
    const int32_t r = row_base + r_off;
    const int32_t h = q_head_base + (col - r_off * 3);
    if (h < n_q_heads) {
      const size_t qh_base =
          (static_cast<size_t>(r) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(h)) * 128u +
          static_cast<size_t>(d_base);
#pragma unroll
      for (int32_t ks = 0; ks < 4; ++ks) {
        const size_t q_off = qh_base + static_cast<size_t>(ks * 16);
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          const float4 qv = *reinterpret_cast<const float4*>(q_in + q_off + static_cast<size_t>(j * 4));
          q_reg[ks][j * 4 + 0] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.x);
          q_reg[ks][j * 4 + 1] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.y);
          q_reg[ks][j * 4 + 2] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.z);
          q_reg[ks][j * 4 + 3] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.w);
        }
      }
    } else {
#pragma unroll
      for (int32_t ks = 0; ks < 4; ++ks) {
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) q_reg[ks][j] = static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
      }
    }
  } else {
#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) q_reg[ks][j] = static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
    }
  }

  float8 o_acc[4];
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) o_acc[db] = float8{0, 0, 0, 0, 0, 0, 0, 0};

  const int32_t slot = s_meta[0].slot;
  const int32_t block_base_pos = s_meta[0].block_base_pos;
  const int32_t max_start = s_max_start;
  const int32_t min_end = s_min_end;

  const size_t pt_base = static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot);
  const bool fast_pow2 =
      (page_tokens == 64 &&
       (is_global || (swa_ring_tokens > 0 && (swa_ring_tokens & (swa_ring_tokens - 1)) == 0)));
  const int32_t swa_mask = swa_ring_tokens - 1;

  auto resolve_tok_head = [&](int32_t kp) __attribute__((always_inline)) -> uint32_t {
    int32_t phys;
    int32_t within;
    if (fast_pow2) {
      const int32_t eff = is_global ? kp : (kp & swa_mask);
      phys = page_table[pt_base + static_cast<size_t>(eff >> 6)];
      within = eff & 63;
    } else {
      const int32_t eff = is_global ? kp : (kp % swa_ring_tokens);
      phys = page_table[pt_base + static_cast<size_t>(eff / page_tokens)];
      within = eff % page_tokens;
    }
    if (phys < 0) return 0xffffffffu;
    return static_cast<uint32_t>(
        (static_cast<size_t>(phys) * static_cast<size_t>(page_tokens) +
         static_cast<size_t>(within)) * static_cast<size_t>(n_kv_heads) +
        static_cast<size_t>(kv_h));
  };

  auto check_single_pg = [&](int32_t kb, int32_t kn, uint32_t& base_h) __attribute__((always_inline)) -> bool {
    base_h = 0xffffffffu;
    if (page_tokens == 64 && (is_global || (swa_ring_tokens & 63) == 0)) {
      const int32_t eff0 = fast_pow2
          ? (is_global ? kb : (kb & swa_mask))
          : (is_global ? kb : (kb % swa_ring_tokens));
      const int32_t within0 = eff0 & 63;
      if (within0 + kn <= 64) {
        const int32_t phys = page_table[pt_base + static_cast<size_t>(eff0 >> 6)];
        if (phys >= 0) {
          base_h = static_cast<uint32_t>(
              (static_cast<size_t>(phys) * 64u + static_cast<size_t>(within0)) *
                  static_cast<size_t>(n_kv_heads) +
              static_cast<size_t>(kv_h));
        }
        return true;
      }
    }
    return false;
  };

  auto load_chunk8 = [&](const uint16_t* pool, const uint16_t* scales,
                         int32_t kb, int32_t kn, int32_t ki, int32_t kv_c,
                         bool single_pg, uint32_t base_h) __attribute__((always_inline)) -> uint4 {
    if (ki >= kn) return make_uint4(0u, 0u, 0u, 0u);
    const uint32_t h_idx =
        single_pg ? ((base_h == 0xffffffffu)
                         ? 0xffffffffu
                         : (base_h + static_cast<uint32_t>(ki) * static_cast<uint32_t>(n_kv_heads)))
                  : resolve_tok_head(kb + ki);
    if (h_idx == 0xffffffffu) return make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kKvBits == 16) {
      return *reinterpret_cast<const uint4*>(
          pool + static_cast<size_t>(h_idx) * 128u + static_cast<size_t>(kv_c));
    } else {
      return attn_load_kv8_f16_lut<kKvBits>(pool, scales, h_idx, kv_c, tq4_lut);
    }
  };

  // Cooperative 128-thread K/V tile mapping: each thread owns 2 adjacent tokens (ki0, ki0+1) x 8 dims.
  const int32_t ki0 = (tid >> 4) * 2;
  const int32_t ki1 = ki0 + 1;
  const int32_t kv_c = (tid & 15) << 3;

  // Preload first active tile's K before entering main loop.
  uint32_t cur_base_h = 0xffffffffu;
  const int32_t kn0 = (union_end - kb_first < 16) ? (union_end - kb_first) : 16;
  bool cur_single_pg = check_single_pg(kb_first, kn0, cur_base_h);
  uint4 k_pf0 = load_chunk8(pool_k, scale_k, kb_first, kn0, ki0, kv_c, cur_single_pg, cur_base_h);
  uint4 k_pf1 = load_chunk8(pool_k, scale_k, kb_first, kn0, ki1, kv_c, cur_single_pg, cur_base_h);

  for (int32_t kb = kb_first; kb < union_end; ) {
    const int32_t kn = (union_end - kb < 16) ? (union_end - kb) : 16;
    float far_log2_w = 0.0f;
    if constexpr (kPrimeDraft) {
      if (use_prime_far && kb >= 256 && (kb + 16) <= (min_lpos - 2048)) {
        far_log2_w = prime_log2_w;
      }
    }

    // 1) Publish prefetched K into sK (already dead since Barrier 2 of previous tile).
    *reinterpret_cast<uint4*>(&sK[ki0][kv_c]) = k_pf0;
    *reinterpret_cast<uint4*>(&sK[ki1][kv_c]) = k_pf1;
    __syncthreads();  // Barrier 1: sK ready for QK^T AND previous P*V finished reading sVt.

    // Overlap current tile's V load with QK^T WMMA!
    const uint4 v_pf0 = load_chunk8(pool_v, scale_v, kb, kn, ki0, kv_c, cur_single_pg, cur_base_h);
    const uint4 v_pf1 = load_chunk8(pool_v, scale_v, kb, kn, ki1, kv_c, cur_single_pg, cur_base_h);

    // 2) QK^T [12 queries x 16 keys] via 4 hardware FP16 WMMAs (64 dims per dh wave).
    float8 c_frag = float8{0, 0, 0, 0, 0, 0, 0, 0};
    if (n_q > 0) {
#pragma unroll
      for (int32_t ks = 0; ks < 4; ++ks) {
        half16 b_frag;
        const uint4 blo = *reinterpret_cast<const uint4*>(&sK[col][d_base + ks * 16]);
        const uint4 bhi = *reinterpret_cast<const uint4*>(&sK[col][d_base + ks * 16 + 8]);
        __builtin_memcpy(&b_frag, &blo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &bhi, 16);
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ks], b_frag, c_frag);
        __builtin_amdgcn_sched_barrier(0);
      }

      if (dh == 0) {
        sSP[g_half][6 + half_wave].s[col] = c_frag[3];
        sSP[g_half][8 + half_wave].s[col] = c_frag[4];
        sSP[g_half][10 + half_wave].s[col] = c_frag[5];
      } else {
        sSP[g_half][0 + half_wave].s[col] = c_frag[0];
        sSP[g_half][2 + half_wave].s[col] = c_frag[1];
        sSP[g_half][4 + half_wave].s[col] = c_frag[2];
      }
    }
    __syncthreads();  // Barrier 2: partial QK^T scores ready AND all waves done reading sK.

    // Prefetch next active tile's K overlapped with softmax + Barrier 3 + P*V WMMA!
    const int32_t kb_next = advance_kb(kb + 16);
    if (kb_next < union_end) {
      const int32_t kn_next = (union_end - kb_next < 16) ? (union_end - kb_next) : 16;
      cur_single_pg = check_single_pg(kb_next, kn_next, cur_base_h);
      k_pf0 = load_chunk8(pool_k, scale_k, kb_next, kn_next, ki0, kv_c, cur_single_pg, cur_base_h);
      k_pf1 = load_chunk8(pool_k, scale_k, kb_next, kn_next, ki1, kv_c, cur_single_pg, cur_base_h);
    }

    // 3) Split-wave online softmax (dh=0 owns r_local 0..5, dh=1 owns r_local 6..11).
    if (n_q > 0) {
      const bool all_prefix_far =
          is_global && !clamp_far_rel_bias && (kn == 16) &&
          (kb >= max_start) && (kb + 16 <= min_end) &&
          (kb + 16 <= block_base_pos) && (min_lpos - (kb + 15) >= rel_extent);

      auto run_softmax_row = [&](auto idx_tag) __attribute__((always_inline)) {
        constexpr int32_t i = decltype(idx_tag)::value;
        const int32_t r_local = i * 2 + half_wave;
        if (r_local >= n_q) return;
        const int32_t r_off = r_local / 3;
        const int32_t r = row_base + r_off;
        const int32_t h = q_head_base + (r_local - r_off * 3);
        if (h >= n_q_heads) {
          sSP[g_half][r_local].p[col] = static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
          return;
        }

        const float dot = c_frag[i] + sSP[g_half][r_local].s[col];
        bool valid = false;
        float s_val = -INFINITY;
        if (all_prefix_far) {
          valid = true;
          s_val = kPrimeDraft ? fmaf(dot, scale_log2e, far_log2_w) : (dot * scale_log2e);
        } else {
          const int32_t kp = kb + col;
          if (col < kn && kp >= s_start[r] && kp < s_end[r]) {
            const SharedMetaPod md = s_meta[r];
            int32_t dist = 0;
            bool vis = true;
            if (kp < md.block_base_pos) {
              dist = md.logical_pos - kp;
              if (!is_global && dist >= swa_window) vis = false;
            } else {
              const int32_t u = kp - md.block_base_pos;
              if (md.ancestry_mask != 0u && ((md.ancestry_mask >> u) & 1u) == 0u) {
                vis = false;
              } else {
                const int32_t k_lpos = rows[md.row_block_base + u].logical_pos;
                dist = md.logical_pos - k_lpos;
                if (!is_global && dist >= swa_window) vis = false;
              }
            }
            if (vis) {
              valid = true;
              const bool abs_rel = (md.flags & 1u) != 0u;
              const int32_t eff_dist = (dist >= 0) ? dist : (abs_rel ? -dist : -1);
              float rb_log2 = 0.0f;
              if (eff_dist >= rel_extent) {
                rb_log2 = clamp_far_rel_bias ? sSP[g_half][r_local].rb_far_log2 : 0.0f;
              } else if (eff_dist >= 0) {
                rb_log2 = dev_eval_rel_bias(
                              r, h, n_q_heads, eff_dist, d_rel, rel_extent, clamp_far_rel_bias,
                              rel_bias_preproj, r_clipped, rel_bias_w) *
                          kLog2E;
              }
              s_val = fmaf(dot, scale_log2e, kPrimeDraft ? (rb_log2 + far_log2_w) : rb_log2);
            }
          }
        }

        float tmax = s_val;
        tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));
        float m_old = sSP[g_half][r_local].m;
        float l_old = sSP[g_half][r_local].l;
        float exp_old = 1.0f;
        if (tmax > m_old) {
          exp_old = isfinite(m_old) ? exp2f(m_old - tmax) : 0.0f;
          l_old *= exp_old;
#pragma unroll
          for (int32_t db = 0; db < 4; ++db) o_acc[db][i] *= exp_old;
          m_old = tmax;
        }
        const float p_val = (valid && isfinite(m_old)) ? exp2f(s_val - m_old) : 0.0f;
        float tsum = p_val;
        tsum += __shfl_xor(tsum, 8, 16);
        tsum += __shfl_xor(tsum, 4, 16);
        tsum += __shfl_xor(tsum, 2, 16);
        tsum += __shfl_xor(tsum, 1, 16);
        if (col == 0) {
          sSP[g_half][r_local].m = m_old;
          sSP[g_half][r_local].l = l_old + tsum;
          sSP[g_half][r_local].exp_old = exp_old;
        }
        sSP[g_half][r_local].p[col] = static_cast<kps::keel::gpu_compat::fp16_t>(p_val);
        __builtin_amdgcn_sched_barrier(0);
      };

      if (dh == 0) {
        run_softmax_row(std::integral_constant<int32_t, 0>{});
        run_softmax_row(std::integral_constant<int32_t, 1>{});
        run_softmax_row(std::integral_constant<int32_t, 2>{});
      } else {
        run_softmax_row(std::integral_constant<int32_t, 3>{});
        run_softmax_row(std::integral_constant<int32_t, 4>{});
        run_softmax_row(std::integral_constant<int32_t, 5>{});
      }
    }

    // Transpose-store V into sVt[128][24] via packed half2 stores (sVt dead since Barrier 1!).
    {
      auto pack_lo = [](uint32_t a, uint32_t b) __attribute__((always_inline)) -> uint32_t {
        return (a & 0xFFFFu) | ((b & 0xFFFFu) << 16);
      };
      auto pack_hi = [](uint32_t a, uint32_t b) __attribute__((always_inline)) -> uint32_t {
        return (a >> 16) | (b & 0xFFFF0000u);
      };
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 0][ki0]) = pack_lo(v_pf0.x, v_pf1.x);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 1][ki0]) = pack_hi(v_pf0.x, v_pf1.x);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 2][ki0]) = pack_lo(v_pf0.y, v_pf1.y);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 3][ki0]) = pack_hi(v_pf0.y, v_pf1.y);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 4][ki0]) = pack_lo(v_pf0.z, v_pf1.z);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 5][ki0]) = pack_hi(v_pf0.z, v_pf1.z);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 6][ki0]) = pack_lo(v_pf0.w, v_pf1.w);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 7][ki0]) = pack_hi(v_pf0.w, v_pf1.w);
    }
    __syncthreads();  // Barrier 3: sSP.p, sSP.exp_old, and sVt ready.

    // 4) Rescale the other half's 3 rows and accumulate P @ V via 4 hardware FP16 WMMAs.
    if (n_q > 0) {
      if (dh == 0) {
#pragma unroll
        for (int32_t i = 3; i < 6; ++i) {
          const float eo = sSP[g_half][i * 2 + half_wave].exp_old;
          if (eo != 1.0f) {
#pragma unroll
            for (int32_t db = 0; db < 4; ++db) o_acc[db][i] *= eo;
          }
        }
      } else {
#pragma unroll
        for (int32_t i = 0; i < 3; ++i) {
          const float eo = sSP[g_half][i * 2 + half_wave].exp_old;
          if (eo != 1.0f) {
#pragma unroll
            for (int32_t db = 0; db < 4; ++db) o_acc[db][i] *= eo;
          }
        }
      }
      {
        half16 p_frag;
        const uint4 plo = *reinterpret_cast<const uint4*>(&sSP[g_half][col].p[0]);
        const uint4 phi = *reinterpret_cast<const uint4*>(&sSP[g_half][col].p[8]);
        __builtin_memcpy(&p_frag, &plo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&p_frag) + 16, &phi, 16);
#pragma unroll
        for (int32_t db = 0; db < 4; ++db) {
          half16 v_frag;
          const int32_t d_col = d_base + db * 16 + col;
          const uint4 vlo = *reinterpret_cast<const uint4*>(&sVt[d_col][0]);
          const uint4 vhi = *reinterpret_cast<const uint4*>(&sVt[d_col][8]);
          __builtin_memcpy(&v_frag, &vlo, 16);
          __builtin_memcpy(reinterpret_cast<char*>(&v_frag) + 16, &vhi, 16);
          o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[db]);
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    }
    kb = kb_next;
  }

  if (n_q <= 0) return;
#pragma unroll
  for (int32_t i = 0; i < 6; ++i) {
    const int32_t r_local = i * 2 + half_wave;
    if (r_local < n_q) {
      const int32_t r_off = r_local / 3;
      const int32_t r = row_base + r_off;
      const int32_t h = q_head_base + (r_local - r_off * 3);
      if (h < n_q_heads) {
        const size_t p_idx =
            (static_cast<size_t>(r) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(h)) *
                static_cast<size_t>(num_splits) +
            static_cast<size_t>(sp);
        if (dh == 0 && col == 0) {
          const float mv = sSP[g_half][r_local].m;
          part_m[p_idx] = isfinite(mv) ? (mv * kLn2) : -INFINITY;
          part_l[p_idx] = sSP[g_half][r_local].l;
        }
#pragma unroll
        for (int32_t db = 0; db < 4; ++db) {
          part_o[p_idx * 128u + static_cast<size_t>(d_base + db * 16 + col)] = o_acc[db][i];
        }
      }
    }
  }
}

template <int32_t kKvBits>
__global__ void __launch_bounds__(128, 4) k_flash_attn_solospec_verify_wmma_gqa6_tq(
    const SoloSpecAttnRowDesc* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  solospec_wmma_gqa_tq_impl<kKvBits, 6, false>(
      rows, n_rows, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      scale_k, scale_v, rel_bias_preproj, r_clipped, rel_bias_w, part_m, part_l, part_o,
      n_q_heads, n_kv_heads, page_tokens, swa_window, swa_ring_tokens, num_splits,
      d_rel, rel_extent, clamp_far_rel_bias, false);
}

template <int32_t kKvBits>
__global__ void __launch_bounds__(128, 4) k_flash_attn_solospec_verify_wmma_gqa3_tq(
    const SoloSpecAttnRowDesc* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  solospec_wmma_gqa_tq_impl<kKvBits, 3, false>(
      rows, n_rows, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      scale_k, scale_v, rel_bias_preproj, r_clipped, rel_bias_w, part_m, part_l, part_o,
      n_q_heads, n_kv_heads, page_tokens, swa_window, swa_ring_tokens, num_splits,
      d_rel, rel_extent, clamp_far_rel_bias, false);
}

template <int32_t kKvBits>
__global__ void __launch_bounds__(128, 4) k_flash_attn_solospec_draft_wmma_gqa3_m8_tq(
    const SoloSpecAttnRowDesc* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    bool prime_far_attn) {
  solospec_wmma_gqa_tq_impl<kKvBits, 3, true>(
      rows, n_rows, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      scale_k, scale_v, rel_bias_preproj, r_clipped, rel_bias_w, part_m, part_l, part_o,
      n_q_heads, n_kv_heads, page_tokens, swa_window, swa_ring_tokens, num_splits,
      d_rel, rel_extent, clamp_far_rel_bias, prime_far_attn);
}

// Kernel C: RDNA3.5 (gfx1151) Wave32 WMMA 16x16x16 FP16 tiled FlashAttn-2
// prefill kernel (16 Q rows x 16 K rows per tile, causal + SWA/Global +
// RelPos + sink + sigmoid gate). Uses hardware __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
// on Wave32 RDNA3/3.5 targets.
__global__ void k_flash_attn_prefill_wmma_tile16_f16(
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
    int32_t swa_ring_tokens,  // >0 for SWA, 0 for Global
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  const int32_t tile_q = static_cast<int32_t>(blockIdx.y) * 16;
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (tile_q >= span_rows || h >= n_q_heads || lane >= 32 || head_dim != 128) return;

  using half16 = kps::keel::gpu_compat::fp16_vec16_t;
  using float8 = kps::keel::gpu_compat::f32_vec8_t;

  __shared__ kps::keel::gpu_compat::fp16_t sQ[16][128];
  __shared__ kps::keel::gpu_compat::fp16_t sK[16][128];
  __shared__ float sS[16][16];
  __shared__ float sM[16];
  __shared__ float sL[16];
  __shared__ float sO[16][128];

  const int32_t gqa_group = n_q_heads / n_kv_heads;
  const int32_t kv_h = h / gqa_group;
  const bool is_global = (swa_ring_tokens <= 0);
  const float scale = rsqrtf(128.0f);

  const int32_t tile_n = (span_rows - tile_q < 16) ? (span_rows - tile_q) : 16;
  const AttentionRowDesc first_meta = rows[row_base + tile_q];
  const AttentionRowDesc last_meta = rows[row_base + tile_q + tile_n - 1];
  const int32_t k_begin =
      is_global ? 0 : ((first_meta.pos - swa_window + 1 > 0) ? (first_meta.pos - swa_window + 1) : 0);
  const int32_t k_limit = last_meta.pos + 1;

  // Stage Q tile [16, 128] into LDS as FP16 and initialize online softmax state.
  for (int32_t qi = 0; qi < 16; ++qi) {
    const int32_t r_abs = row_base + tile_q + qi;
    const size_t qh_off = (static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                           static_cast<size_t>(h)) * 128u;
    for (int32_t d = lane; d < 128; d += 32) {
      sQ[qi][d] = (qi < tile_n) ? static_cast<kps::keel::gpu_compat::fp16_t>(q_in[qh_off + static_cast<size_t>(d)])
                                : static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
      sO[qi][d] = 0.0f;
    }
    if (lane == qi) {
      if (qi < tile_n && sink_logits) {
        sM[qi] = sink_logits[static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                             static_cast<size_t>(h)];
        sL[qi] = 1.0f;
      } else {
        sM[qi] = -INFINITY;
        sL[qi] = 0.0f;
      }
    }
  }
  __syncthreads();

  for (int32_t kb = k_begin; kb < k_limit; kb += 16) {
    const int32_t kn = (k_limit - kb < 16) ? (k_limit - kb) : 16;
    // Stage K tile [16, 128] from FP16 paged KV pool into LDS.
    for (int32_t ki = 0; ki < 16; ++ki) {
      if (ki < kn) {
        const int32_t kp = kb + ki;
        const int32_t eff = is_global ? kp : (kp % swa_ring_tokens);
        const int32_t p_idx = eff / page_tokens;
        const int32_t within = eff % page_tokens;
        const int32_t phys =
            page_table[static_cast<size_t>(first_meta.slot) *
                           static_cast<size_t>(max_pages_per_slot) +
                       static_cast<size_t>(p_idx)];
        const size_t kv_off = ((static_cast<size_t>(phys) * static_cast<size_t>(page_tokens) +
                                static_cast<size_t>(within)) * static_cast<size_t>(n_kv_heads) +
                               static_cast<size_t>(kv_h)) * 128u;
        for (int32_t d = lane; d < 128; d += 32) {
          sK[ki][d] = (phys >= 0) ? static_cast<kps::keel::gpu_compat::fp16_t>(attn_half_load(pool_k[kv_off + static_cast<size_t>(d)]))
                                  : static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
        }
      } else {
        for (int32_t d = lane; d < 128; d += 32) sK[ki][d] = static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
      }
    }
    __syncthreads();

    // Compute 16x16 QK^T score tile via RDNA3.5 Wave32 WMMA over 8 k-slices of 16.
    float8 c_frag = {0, 0, 0, 0, 0, 0, 0, 0};
    const int col = lane & 15;
    const int half_wave = lane >> 4;
    for (int32_t ks = 0; ks < 128; ks += 16) {
      half16 a_frag{};
      half16 b_frag{};
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        a_frag[i] = sQ[col][ks + i];
        b_frag[i] = sK[col][ks + i];
      }
      c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r_local = i * 2 + half_wave;
      sS[r_local][col] = c_frag[i] * scale;
    }
    __syncthreads();

    // Apply causal/SWA mask + RelPos bias + online softmax rescale + PV accumulate.
    for (int32_t qi = 0; qi < tile_n; ++qi) {
      const int32_t r_abs = row_base + tile_q + qi;
      const int32_t qpos = rows[r_abs].pos;
      const int32_t q_kstart = is_global ? 0 : ((qpos - swa_window + 1 > 0) ? (qpos - swa_window + 1) : 0);

      float m_cur = sM[qi];
      float l_cur = sL[qi];
      for (int32_t ki = 0; ki < kn; ++ki) {
        const int32_t kp = kb + ki;
        if (kp < q_kstart || kp > qpos) continue;
        const float rb = dev_eval_rel_bias(
            r_abs, h, n_q_heads, qpos - kp, 0, rel_extent, clamp_far_rel_bias,
            rel_bias_preproj, nullptr, nullptr);
        const float score = sS[qi][ki] + rb;
        const float m_new = fmaxf(m_cur, score);
        const float exp_old = isfinite(m_cur) ? expf(m_cur - m_new) : 0.0f;
        const float exp_cur = expf(score - m_new);
        l_cur = l_cur * exp_old + exp_cur;

        const int32_t eff = is_global ? kp : (kp % swa_ring_tokens);
        const int32_t phys =
            page_table[static_cast<size_t>(first_meta.slot) *
                           static_cast<size_t>(max_pages_per_slot) +
                       static_cast<size_t>(eff / page_tokens)];
        const size_t kv_off = ((static_cast<size_t>(phys) * static_cast<size_t>(page_tokens) +
                                static_cast<size_t>(eff % page_tokens)) *
                                   static_cast<size_t>(n_kv_heads) +
                               static_cast<size_t>(kv_h)) * 128u;
        for (int32_t d = lane; d < 128; d += 32) {
          const float vv = (phys >= 0) ? attn_half_load(pool_v[kv_off + static_cast<size_t>(d)]) : 0.0f;
          sO[qi][d] = sO[qi][d] * exp_old + exp_cur * vv;
        }
        m_cur = m_new;
      }
      if (lane == 0) {
        sM[qi] = m_cur;
        sL[qi] = l_cur;
      }
      __syncthreads();
    }
  }

  // Final normalize + post-attention sigmoid gate writeout.
  for (int32_t qi = 0; qi < tile_n; ++qi) {
    const int32_t r_abs = row_base + tile_q + qi;
    const size_t qh_off = (static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                           static_cast<size_t>(h)) * 128u;
    const float inv_l = (sL[qi] > 0.0f) ? (1.0f / sL[qi]) : 0.0f;
    for (int32_t d = lane; d < 128; d += 32) {
      float val = sO[qi][d] * inv_l;
      if (gate_in) val *= attn_sigmoid_f32(gate_in[qh_off + static_cast<size_t>(d)]);
      out[qh_off + static_cast<size_t>(d)] = val;
    }
  }
}

// Kernel D: High-Throughput 64-Query-Row (4-Wave) Register-Resident RDNA3.5 WMMA FlashAttn-2.
// Grid: (n_q_heads, ceil(span_rows / 64), 1), Block: 128 (4 Wave32 warps, 16 Q rows/wave).
// All 64 Q rows share one uint4-staged 16x128 FP16 K tile and 16x128 FP16 V tile in LDS,
// executing hardware Wave32 WMMA for BOTH QK^T and P@V with online softmax purely in registers.
__global__ void __launch_bounds__(128) k_flash_attn_prefill_wmma_q64_f16(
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
    int32_t swa_ring_tokens,  // >0 for SWA, 0 for Global
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  const int32_t wg_q = static_cast<int32_t>(blockIdx.y) * 64;
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  if (wg_q >= span_rows || h >= n_q_heads || head_dim != 128) return;

  using half16 = kps::keel::gpu_compat::fp16_vec16_t;
  using float8 = kps::keel::gpu_compat::f32_vec8_t;

  __shared__ kps::keel::gpu_compat::fp16_t sQ[64][136];
  __shared__ kps::keel::gpu_compat::fp16_t sKV[32][136];
  __shared__ kps::keel::gpu_compat::fp16_t sP[4][16][24];

  const int32_t gqa_group = n_q_heads / n_kv_heads;
  const int32_t kv_h = h / gqa_group;
  const bool is_global = (swa_ring_tokens <= 0);
  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2e = rsqrtf(128.0f) * kLog2E;

  const int32_t wg_rows = (span_rows - wg_q < 64) ? (span_rows - wg_q) : 64;
  const int32_t w_q = wg_q + wave * 16;
  const int32_t w_rows = (w_q < span_rows) ? (((span_rows - w_q) < 16) ? (span_rows - w_q) : 16) : 0;

  const AttentionRowDesc first_meta = rows[row_base + wg_q];
  const AttentionRowDesc last_meta = rows[row_base + wg_q + wg_rows - 1];
  const int32_t k_begin =
      is_global ? 0 : ((first_meta.pos - swa_window + 1 > 0) ? (first_meta.pos - swa_window + 1) : 0);
  const int32_t k_limit = last_meta.pos + 1;
  const size_t pt_base =
      static_cast<size_t>(first_meta.slot) * static_cast<size_t>(max_pages_per_slot);

  // Stage 64x128 Q into LDS as FP16 (64 rows x 32 float4 = 2048 float4 -> 16 float4/thread).
  for (int32_t idx = tid; idx < 64 * 32; idx += 128) {
    const int32_t qi = idx >> 5;
    const int32_t d4 = (idx & 31) << 2;
    if (qi < wg_rows) {
      const int32_t r_abs = row_base + wg_q + qi;
      const size_t qh_off = (static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                             static_cast<size_t>(h)) * 128u;
      const float4 qv = *reinterpret_cast<const float4*>(q_in + qh_off + static_cast<size_t>(d4));
      sQ[qi][d4 + 0] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.x);
      sQ[qi][d4 + 1] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.y);
      sQ[qi][d4 + 2] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.z);
      sQ[qi][d4 + 3] = static_cast<kps::keel::gpu_compat::fp16_t>(qv.w);
    } else {
      sQ[qi][d4 + 0] = static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
      sQ[qi][d4 + 1] = static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
      sQ[qi][d4 + 2] = static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
      sQ[qi][d4 + 3] = static_cast<kps::keel::gpu_compat::fp16_t>(0.0f);
    }
  }

  const int32_t col = lane & 15;
  const int32_t half_wave = lane >> 4;
  float m_cur[8];
  float l_cur[8];
  int32_t row_qpos[8];
  int32_t row_qkstart[8];
  float8 o_acc[8];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t r_local = i * 2 + half_wave;
    if (r_local < w_rows) {
      const int32_t r_abs = row_base + w_q + r_local;
      const int32_t qp = rows[r_abs].pos;
      row_qpos[i] = qp;
      row_qkstart[i] = is_global ? 0 : ((qp - swa_window + 1 > 0) ? (qp - swa_window + 1) : 0);
      if (sink_logits) {
        m_cur[i] = sink_logits[static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                               static_cast<size_t>(h)] * kLog2E;
        l_cur[i] = 1.0f;
      } else {
        m_cur[i] = -INFINITY;
        l_cur[i] = 0.0f;
      }
    } else {
      row_qpos[i] = -1;
      row_qkstart[i] = 0;
      m_cur[i] = -INFINITY;
      l_cur[i] = 0.0f;
    }
    o_acc[i] = {0, 0, 0, 0, 0, 0, 0, 0};
  }
  __syncthreads();

  const int32_t w_first_qpos = (w_rows > 0) ? rows[row_base + w_q].pos : -1;
  const int32_t w_first_kstart =
      (w_rows > 0) ? (is_global ? 0 : ((w_first_qpos - swa_window + 1 > 0)
                                           ? (w_first_qpos - swa_window + 1)
                                           : 0))
                   : 0;
  const int32_t w_last_qpos = (w_rows > 0) ? rows[row_base + w_q + w_rows - 1].pos : -1;

  // KV loader geometry: 32 rows x 16 uint4 (128 half) = 512 uint4 -> 4 uint4/thread.
  const int32_t kv_r0 = tid >> 4;       // 0..7
  const int32_t kv_c = (tid & 15) << 3; // 0, 8, ..., 120
  const int32_t q_off = wave * 16 + col;

  for (int32_t kb = k_begin; kb < k_limit; kb += 32) {
    const int32_t kn = (k_limit - kb < 32) ? (k_limit - kb) : 32;
    const int32_t phys_glob =
        (is_global && page_tokens == 64) ? page_table[pt_base + static_cast<size_t>(kb >> 6)] : -1;
    const int32_t within_glob0 = kb & 63;

    // Phase 1: Stage 32x128 K into shared sKV[32][136] (single page lookup for Global!).
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      const int32_t ki = kv_r0 + p * 8;
      if (ki < kn) {
        int32_t phys;
        int32_t within;
        if (is_global && page_tokens == 64) {
          phys = phys_glob;
          within = within_glob0 + ki;
        } else {
          const int32_t kp = kb + ki;
          const int32_t eff = is_global ? kp : (kp % swa_ring_tokens);
          phys = page_table[pt_base + static_cast<size_t>(eff / page_tokens)];
          within = eff % page_tokens;
        }
        if (phys >= 0) {
          const size_t kv_off =
              ((static_cast<size_t>(phys) * static_cast<size_t>(page_tokens) +
                static_cast<size_t>(within)) * static_cast<size_t>(n_kv_heads) +
               static_cast<size_t>(kv_h)) * 128u + static_cast<size_t>(kv_c);
          *reinterpret_cast<uint4*>(&sKV[ki][kv_c]) =
              *reinterpret_cast<const uint4*>(pool_k + kv_off);
        } else {
          *reinterpret_cast<uint4*>(&sKV[ki][kv_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
        *reinterpret_cast<uint4*>(&sKV[ki][kv_c]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    float8 c_frag0 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c_frag1 = {0, 0, 0, 0, 0, 0, 0, 0};
    const bool warp_active = (w_rows > 0 && kb <= w_last_qpos && (kb + kn) > w_first_kstart);
    if (warp_active) {
      // 1. Two 16x16 QK^T tiles (keys 0..15 and 16..31) via Wave32 FP16 WMMA.
#pragma unroll
      for (int32_t ks = 0; ks < 128; ks += 16) {
        half16 a_frag{};
        half16 b_frag0{};
        half16 b_frag1{};
#pragma unroll
        for (int32_t k = 0; k < 16; ++k) {
          a_frag[k] = sQ[q_off][ks + k];
          b_frag0[k] = sKV[col][ks + k];
          b_frag1[k] = sKV[16 + col][ks + k];
        }
        c_frag0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag0, c_frag0);
        c_frag1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag1, c_frag1);
      }
    }
    __syncthreads();

    // Phase 2: Reuse sKV[32][136] to stage 32x128 V!
#pragma unroll
    for (int32_t p = 0; p < 4; ++p) {
      const int32_t ki = kv_r0 + p * 8;
      if (ki < kn) {
        int32_t phys;
        int32_t within;
        if (is_global && page_tokens == 64) {
          phys = phys_glob;
          within = within_glob0 + ki;
        } else {
          const int32_t kp = kb + ki;
          const int32_t eff = is_global ? kp : (kp % swa_ring_tokens);
          phys = page_table[pt_base + static_cast<size_t>(eff / page_tokens)];
          within = eff % page_tokens;
        }
        if (phys >= 0) {
          const size_t kv_off =
              ((static_cast<size_t>(phys) * static_cast<size_t>(page_tokens) +
                static_cast<size_t>(within)) * static_cast<size_t>(n_kv_heads) +
               static_cast<size_t>(kv_h)) * 128u + static_cast<size_t>(kv_c);
          *reinterpret_cast<uint4*>(&sKV[ki][kv_c]) =
              *reinterpret_cast<const uint4*>(pool_v + kv_off);
        } else {
          *reinterpret_cast<uint4*>(&sKV[ki][kv_c]) = make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
        *reinterpret_cast<uint4*>(&sKV[ki][kv_c]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    if (warp_active) {
      // 2. Fused 32-key online softmax in log2 space + skip O-rescale when tmax <= m_cur!
      const bool far_unmasked_global =
          is_global && (kn == 32) && !clamp_far_rel_bias &&
          (kb + 31 <= w_first_qpos) && ((w_first_qpos - (kb + 31)) >= rel_extent);
      const int32_t kp0 = kb + col;
      const int32_t kp1 = kb + 16 + col;
      float p_hi[8];
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t r_local = i * 2 + half_wave;
        float s0 = -INFINITY;
        float s1 = -INFINITY;
        bool v0 = false;
        bool v1 = false;
        if (far_unmasked_global) {
          if (r_local < w_rows) {
            v0 = true;
            v1 = true;
            s0 = c_frag0[i] * scale_log2e;
            s1 = c_frag1[i] * scale_log2e;
          }
        } else {
          v0 = (r_local < w_rows) && (col < kn) && (kp0 >= row_qkstart[i]) && (kp0 <= row_qpos[i]);
          v1 = (r_local < w_rows) && ((16 + col) < kn) && (kp1 >= row_qkstart[i]) && (kp1 <= row_qpos[i]);
          const int32_t r_abs = row_base + w_q + r_local;
          if (v0) {
            const float rb0 = dev_eval_rel_bias(
                r_abs, h, n_q_heads, row_qpos[i] - kp0, 0, rel_extent, clamp_far_rel_bias,
                rel_bias_preproj, nullptr, nullptr);
            s0 = c_frag0[i] * scale_log2e + rb0 * kLog2E;
          }
          if (v1) {
            const float rb1 = dev_eval_rel_bias(
                r_abs, h, n_q_heads, row_qpos[i] - kp1, 0, rel_extent, clamp_far_rel_bias,
                rel_bias_preproj, nullptr, nullptr);
            s1 = c_frag1[i] * scale_log2e + rb1 * kLog2E;
          }
        }

        float tmax = fmaxf(s0, s1);
        tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));

        if (tmax > m_cur[i]) {
          const float exp_old = isfinite(m_cur[i]) ? exp2f(m_cur[i] - tmax) : 0.0f;
          l_cur[i] *= exp_old;
#pragma unroll
          for (int32_t db = 0; db < 8; ++db) o_acc[db][i] *= exp_old;
          m_cur[i] = tmax;
        }
        const float p0 = (v0 && isfinite(m_cur[i])) ? exp2f(s0 - m_cur[i]) : 0.0f;
        const float p1 = (v1 && isfinite(m_cur[i])) ? exp2f(s1 - m_cur[i]) : 0.0f;
        float tsum = p0 + p1;
        tsum += __shfl_xor(tsum, 8, 16);
        tsum += __shfl_xor(tsum, 4, 16);
        tsum += __shfl_xor(tsum, 2, 16);
        tsum += __shfl_xor(tsum, 1, 16);
        l_cur[i] += tsum;
        sP[wave][r_local][col] = static_cast<kps::keel::gpu_compat::fp16_t>(p0);
        p_hi[i] = p1;
      }

      // 3a. P0 @ V[0..15]
      {
        half16 p_frag{};
#pragma unroll
        for (int32_t k = 0; k < 16; ++k) p_frag[k] = sP[wave][col][k];
#pragma unroll
        for (int32_t db = 0; db < 8; ++db) {
          half16 v_frag{};
          const int32_t d_col = db * 16 + col;
#pragma unroll
          for (int32_t k = 0; k < 16; ++k) v_frag[k] = sKV[k][d_col];
          o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[db]);
        }
      }

      // 3b. P1 @ V[16..31]
      if (kn > 16) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t r_local = i * 2 + half_wave;
          sP[wave][r_local][col] = static_cast<kps::keel::gpu_compat::fp16_t>(p_hi[i]);
        }
        half16 p_frag{};
#pragma unroll
        for (int32_t k = 0; k < 16; ++k) p_frag[k] = sP[wave][col][k];
#pragma unroll
        for (int32_t db = 0; db < 8; ++db) {
          half16 v_frag{};
          const int32_t d_col = db * 16 + col;
#pragma unroll
          for (int32_t k = 0; k < 16; ++k) v_frag[k] = sKV[16 + k][d_col];
          o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[db]);
        }
      }
    }
    __syncthreads();
  }

  // Final normalize + post-attention sigmoid gate store straight from registers!
  if (w_rows > 0) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t r_local = i * 2 + half_wave;
      if (r_local < w_rows) {
        const int32_t r_abs = row_base + w_q + r_local;
        const size_t qh_off = (static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                               static_cast<size_t>(h)) * 128u;
        const float inv_l = (l_cur[i] > 0.0f) ? (1.0f / l_cur[i]) : 0.0f;
#pragma unroll
        for (int32_t db = 0; db < 8; ++db) {
          const int32_t d = db * 16 + col;
          float val = o_acc[db][i] * inv_l;
          if (gate_in) val *= attn_sigmoid_f32(gate_in[qh_off + static_cast<size_t>(d)]);
          out[qh_off + static_cast<size_t>(d)] = val;
        }
      }
    }
  }
}

// Kernel E: High-Occupancy 256-Thread (8-Wave, 2-Way D-Split) Register-Q BK=32 WMMA FlashAttn-2.
// Grid: (n_q_heads, ceil(span_rows / 64), 1), Block: 256 (4 Q-tiles x 2 D-halves: d=0..63 & 64..127).
// Each warp keeps ONLY 64 dims of Q (q_reg[4] = 32 VGPRs) and O (o_acc[4] = 32 VGPRs) in registers:
// - ZERO sQ LDS loads across 35K-55K keys
// - 18.75 KB LDS (sK union sVt[128][36] + row-unioned sSP) -> 3 blocks/CU (up to 12 waves/SIMD!)
// - 4 barriers/tile, parallel 4-row softmax on BOTH D-halves, V global load overlapped with softmax
// - Bank-conflict-free ds_load_b64 (uint2) from transposed sVt[128][36] in P@V
__global__ void __launch_bounds__(256, 2) k_flash_attn_prefill_wmma_q64_dsplit_f16(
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
    int32_t swa_ring_tokens,  // >0 for SWA, 0 for Global
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    const float* __restrict__ r_clipped = nullptr,
    const float* __restrict__ rel_bias_w = nullptr,
    uint16_t* __restrict__ out_bf16 = nullptr) {
  const int32_t wg_q = static_cast<int32_t>(blockIdx.y) * 64;
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;   // 0..7
  const int32_t lane = tid & 31;   // 0..31
  const int32_t qw = wave >> 1;    // 0..3 (which 16-row Q tile)
  const int32_t dh = wave & 1;     // 0 (d=0..63, softmax i=0..3) or 1 (d=64..127, softmax i=4..7)
  if (wg_q >= span_rows || h >= n_q_heads || head_dim != 128) return;

  using half16 = kps::keel::gpu_compat::fp16_vec16_t;
  using float8 = kps::keel::gpu_compat::f32_vec8_t;

  struct alignas(16) RowSP {
    union {
      float s[32];
      kps::keel::gpu_compat::fp16_t p[32];
    };
    float m;
    float l;
    float exp_old;
    uint32_t pad_;  // 144 B = 36 banks -> 0-conflict ds_read_b128 + holds m/l/exp_old at ZERO extra LDS!
  };

  // Total LDS = 8,704 + 10,240 + 9,216 + 4,096 = 32,256 B (31.5 KB <= 32 KB -> 2 WG/CU!).
  // Separate sK + sVt[128][40] eliminates Barrier 4 (only 3 barriers/tile!) AND enables
  // zero-bank-conflict 16-byte ds_read_b128 loads of V (halving LDS load instructions!).
  __shared__ alignas(16) kps::keel::gpu_compat::fp16_t sK[32][136];    //  8,704 B (K tile for QK^T)
  __shared__ alignas(16) kps::keel::gpu_compat::fp16_t sVt[128][40];   // 10,240 B (transposed V tile, 20 banks/row -> 0-conflict uint4!)
  __shared__ RowSP sSP[4][16];                    //  9,216 B (QK^T -> P + m/l/exp_old in padding!)
  __shared__ alignas(16) float sR[4][16][16];     //  4,096 B (inline kLog2E-scaled r_clipped)

  const int32_t gqa_group = n_q_heads / n_kv_heads;
  const int32_t kv_h = h / gqa_group;
  const bool is_global = (swa_ring_tokens <= 0);
  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2e = rsqrtf(128.0f) * kLog2E;

  const int32_t wg_rows = (span_rows - wg_q < 64) ? (span_rows - wg_q) : 64;
  const int32_t w_q = wg_q + qw * 16;
  const int32_t w_rows = (w_q < span_rows) ? (((span_rows - w_q) < 16) ? (span_rows - w_q) : 16) : 0;

  const AttentionRowDesc first_meta = rows[row_base + wg_q];
  const AttentionRowDesc last_meta = rows[row_base + wg_q + wg_rows - 1];
  const int32_t k_begin =
      is_global ? 0 : ((first_meta.pos - swa_window + 1 > 0) ? (first_meta.pos - swa_window + 1) : 0);
  const int32_t k_limit = last_meta.pos + 1;
  const size_t pt_base =
      static_cast<size_t>(first_meta.slot) * static_cast<size_t>(max_pages_per_slot);

  const int32_t col = lane & 15;
  const int32_t half_wave = lane >> 4;
  const int32_t d_base = dh * 64;

  // Permanently keep this warp's 16x64 Q half in registers (32 VGPRs -> ZERO sQ LDS loads!).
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
      q_reg[ks] = {static_cast<kps::keel::gpu_compat::fp16_t>(q0.x), static_cast<kps::keel::gpu_compat::fp16_t>(q0.y),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q0.z), static_cast<kps::keel::gpu_compat::fp16_t>(q0.w),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q1.x), static_cast<kps::keel::gpu_compat::fp16_t>(q1.y),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q1.z), static_cast<kps::keel::gpu_compat::fp16_t>(q1.w),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q2.x), static_cast<kps::keel::gpu_compat::fp16_t>(q2.y),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q2.z), static_cast<kps::keel::gpu_compat::fp16_t>(q2.w),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q3.x), static_cast<kps::keel::gpu_compat::fp16_t>(q3.y),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q3.z), static_cast<kps::keel::gpu_compat::fp16_t>(q3.w)};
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
      sSP[qw][lane].m = sink_logits[static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                                    static_cast<size_t>(h)] * kLog2E;
      sSP[qw][lane].l = 1.0f;
    } else {
      sSP[qw][lane].m = -INFINITY;
      sSP[qw][lane].l = 0.0f;
    }
    sSP[qw][lane].exp_old = 1.0f;
  }

  const bool inline_rel_bias = (rel_bias_preproj == nullptr && r_clipped != nullptr && rel_bias_w != nullptr);
  if (inline_rel_bias) {
    // 256 threads stage 64 rows x 16 floats = 256 float4 (pre-scaled by kLog2E -> 0 extra mul in inner loop!).
    const int32_t rr = tid >> 2;         // 0..63
    const int32_t rc = (tid & 3) << 2;   // 0, 4, 8, 12
    float4 rv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (rr < wg_rows) {
      const int32_t r_abs = row_base + wg_q + rr;
      const size_t r_off = (static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                            static_cast<size_t>(h)) * 16u + static_cast<size_t>(rc);
      rv = *reinterpret_cast<const float4*>(r_clipped + r_off);
      rv.x *= kLog2E;
      rv.y *= kLog2E;
      rv.z *= kLog2E;
      rv.w *= kLog2E;
    }
    *reinterpret_cast<float4*>(&sR[rr >> 4][rr & 15][rc]) = rv;
  }

  float8 o_acc[4];
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) {
    o_acc[db] = {0, 0, 0, 0, 0, 0, 0, 0};
  }
  __syncthreads();

  const int32_t w_first_qpos = (w_rows > 0) ? rows[row_base + w_q].pos : -1;
  const int32_t w_last_qpos = (w_rows > 0) ? (w_first_qpos + w_rows - 1) : -1;
  const int32_t w_first_kstart =
      (w_rows > 0) ? (is_global ? 0 : ((w_first_qpos - swa_window + 1 > 0)
                                           ? (w_first_qpos - swa_window + 1)
                                           : 0))
                   : 0;

  // 256 threads load 32x128 K (then V) as 16 pairs of consecutive rows (ki0, ki1 = ki0+1)
  // so V packs directly into half2 (uint32_t) transposed stores into sKV.vt[128][36]!
  const int32_t ki0 = (tid >> 4) << 1;  // 0, 2, ..., 30
  const int32_t ki1 = ki0 + 1;          // 1, 3, ..., 31
  const int32_t kv_c = (tid & 15) << 3; // 0, 8, ..., 120
  const bool fast_swa_pow2 =
      (!is_global && page_tokens == 64 && swa_ring_tokens > 0 && (swa_ring_tokens & (swa_ring_tokens - 1)) == 0);
  const int32_t swa_mask = swa_ring_tokens - 1;

  auto resolve_kv_pair = [&](int32_t kb_cur, int32_t kn_cur,
                             uint32_t& off0, uint32_t& off1) __attribute__((always_inline)) {
    off0 = 0xffffffffu;
    off1 = 0xffffffffu;
    const int32_t phys_glob =
        (is_global && page_tokens == 64) ? page_table[pt_base + static_cast<size_t>(kb_cur >> 6)] : -1;
    const int32_t within_glob0 = kb_cur & 63;
    if (ki0 < kn_cur) {
      int32_t phys0, within0;
      if (is_global && page_tokens == 64) {
        phys0 = phys_glob;
        within0 = within_glob0 + ki0;
      } else if (fast_swa_pow2) {
        const int32_t eff = (kb_cur + ki0) & swa_mask;
        phys0 = page_table[pt_base + static_cast<size_t>(eff >> 6)];
        within0 = eff & 63;
      } else {
        const int32_t eff = is_global ? (kb_cur + ki0) : ((kb_cur + ki0) % swa_ring_tokens);
        phys0 = page_table[pt_base + static_cast<size_t>(eff / page_tokens)];
        within0 = eff % page_tokens;
      }
      if (phys0 >= 0) {
        off0 = static_cast<uint32_t>(((static_cast<uint32_t>(phys0) * static_cast<uint32_t>(page_tokens) +
                 static_cast<uint32_t>(within0)) * static_cast<uint32_t>(n_kv_heads) +
                static_cast<uint32_t>(kv_h)) * 128u + static_cast<uint32_t>(kv_c));
      }
    }
    if (ki1 < kn_cur) {
      int32_t phys1, within1;
      if (is_global && page_tokens == 64) {
        phys1 = phys_glob;
        within1 = within_glob0 + ki1;
      } else if (fast_swa_pow2) {
        const int32_t eff = (kb_cur + ki1) & swa_mask;
        phys1 = page_table[pt_base + static_cast<size_t>(eff >> 6)];
        within1 = eff & 63;
      } else {
        const int32_t eff = is_global ? (kb_cur + ki1) : ((kb_cur + ki1) % swa_ring_tokens);
        phys1 = page_table[pt_base + static_cast<size_t>(eff / page_tokens)];
        within1 = eff % page_tokens;
      }
      if (phys1 >= 0) {
        off1 = static_cast<uint32_t>(((static_cast<uint32_t>(phys1) * static_cast<uint32_t>(page_tokens) +
                 static_cast<uint32_t>(within1)) * static_cast<uint32_t>(n_kv_heads) +
                static_cast<uint32_t>(kv_h)) * 128u + static_cast<uint32_t>(kv_c));
      }
    }
  };

  uint32_t kv_off0 = 0xffffffffu;
  uint32_t kv_off1 = 0xffffffffu;
  uint4 k_pf0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 k_pf1 = make_uint4(0u, 0u, 0u, 0u);
  if (k_begin < k_limit) {
    const int32_t kn0 = (k_limit - k_begin < 32) ? (k_limit - k_begin) : 32;
    resolve_kv_pair(k_begin, kn0, kv_off0, kv_off1);
    if (kv_off0 != 0xffffffffu) k_pf0 = *reinterpret_cast<const uint4*>(pool_k + kv_off0);
    if (kv_off1 != 0xffffffffu) k_pf1 = *reinterpret_cast<const uint4*>(pool_k + kv_off1);
  }

  for (int32_t kb = k_begin; kb < k_limit; kb += 32) {
    const int32_t kn = (k_limit - kb < 32) ? (k_limit - kb) : 32;

    *reinterpret_cast<uint4*>(&sK[ki0][kv_c]) = k_pf0;
    *reinterpret_cast<uint4*>(&sK[ki1][kv_c]) = k_pf1;
    __syncthreads();  // Barrier 1: sK ready AND previous sVt & sSP.p dead!

    float8 c_frag0 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c_frag1 = {0, 0, 0, 0, 0, 0, 0, 0};
    const bool warp_active = (w_rows > 0 && kb <= w_last_qpos && (kb + kn) > w_first_kstart);
    if (warp_active) {
      // 1. Both D-halves compute their 64-dim QK^T partial sums in parallel (zero sQ LDS loads!).
#pragma unroll
      for (int32_t ks = 0; ks < 4; ++ks) {
        const int32_t k_off = d_base + ks * 16;
        half16 b_frag;
        const uint4 b0lo = *reinterpret_cast<const uint4*>(&sK[col][k_off]);
        const uint4 b0hi = *reinterpret_cast<const uint4*>(&sK[col][k_off + 8]);
        __builtin_memcpy(&b_frag, &b0lo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &b0hi, 16);
        c_frag0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ks], b_frag, c_frag0);
        const uint4 b1lo = *reinterpret_cast<const uint4*>(&sK[16 + col][k_off]);
        const uint4 b1hi = *reinterpret_cast<const uint4*>(&sK[16 + col][k_off + 8]);
        __builtin_memcpy(&b_frag, &b1lo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &b1hi, 16);
        c_frag1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ks], b_frag, c_frag1);
        __builtin_amdgcn_sched_barrier(0);
      }

      // 2. Publish ONLY the 4 rows needed by the partner D-half into separate sSP (NO barrier before!).
      // Explicit compile-time indices keep c_frag0/c_frag1 100% in VGPRs (0 scratch spill!).
      if (dh == 0) {
#pragma unroll
        for (int32_t i = 4; i < 8; ++i) {
          const int32_t r_local = i * 2 + half_wave;
          sSP[qw][r_local].s[col] = c_frag0[i];
          sSP[qw][r_local].s[16 + col] = c_frag1[i];
        }
      } else {
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
          const int32_t r_local = i * 2 + half_wave;
          sSP[qw][r_local].s[col] = c_frag0[i];
          sSP[qw][r_local].s[16 + col] = c_frag1[i];
        }
      }
    }
    __syncthreads();  // Barrier 2: sSP cross-half scores ready AND sK dead (free for next kb!)

    // Issue V global loads right BEFORE softmax so global memory latency overlaps with softmax ALU!
    const uint4 v_lo =
        (kv_off0 != 0xffffffffu) ? *reinterpret_cast<const uint4*>(pool_v + kv_off0) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 v_hi =
        (kv_off1 != 0xffffffffu) ? *reinterpret_cast<const uint4*>(pool_v + kv_off1) : make_uint4(0u, 0u, 0u, 0u);

    // 3. BOTH D-halves run online softmax in PARALLEL (4 rows each -> 2x faster softmax!).
    // Compile-time i bounds + sched_barrier keep VGPRs low (0 scratch spill, >=8 waves/SIMD!).
    if (warp_active) {
      const bool far_unmasked_global =
          is_global && (kn == 32) && !clamp_far_rel_bias &&
          (kb + 31 <= w_first_qpos) && ((w_first_qpos - (kb + 31)) >= rel_extent);
      const int32_t kp0 = kb + col;
      const int32_t kp1 = kb + 16 + col;
      auto run_softmax_row = [&](auto idx_tag) __attribute__((always_inline)) {
        constexpr int32_t i = decltype(idx_tag)::value;
        const int32_t r_local = i * 2 + half_wave;
        const float dot0 = c_frag0[i] + sSP[qw][r_local].s[col];
        const float dot1 = c_frag1[i] + sSP[qw][r_local].s[16 + col];
        float s0 = -INFINITY;
        float s1 = -INFINITY;
        bool v0 = false;
        bool v1 = false;
        if (far_unmasked_global) {
          if (r_local < w_rows) {
            v0 = true;
            v1 = true;
            s0 = dot0 * scale_log2e;
            s1 = dot1 * scale_log2e;
          }
        } else {
          const int32_t qpos = w_first_qpos + r_local;
          const int32_t qkstart = is_global ? 0 : ((qpos - swa_window + 1 > 0) ? (qpos - swa_window + 1) : 0);
          v0 = (r_local < w_rows) && (col < kn) && (kp0 >= qkstart) && (kp0 <= qpos);
          v1 = (r_local < w_rows) && ((16 + col) < kn) && (kp1 >= qkstart) && (kp1 <= qpos);
          const int32_t r_abs = row_base + w_q + r_local;
          if (inline_rel_bias) {
            const float* sr_row = &sR[qw][r_local][0];
            auto eval_inline_rb_log2e = [&](int32_t dist) __attribute__((always_inline)) -> float {
              if (dist < 0 || (!clamp_far_rel_bias && dist >= rel_extent)) return 0.0f;
              const int32_t d_idx = (dist < rel_extent) ? dist : (rel_extent - 1);
              const float* wd = rel_bias_w + static_cast<size_t>(d_idx) * 16u;
              float acc = 0.0f;
#pragma unroll
              for (int32_t c4 = 0; c4 < 16; c4 += 4) {
                const float4 sr = *reinterpret_cast<const float4*>(sr_row + c4);
                const float4 wv = *reinterpret_cast<const float4*>(wd + c4);
                acc = fmaf(sr.x, wv.x, fmaf(sr.y, wv.y, fmaf(sr.z, wv.z, fmaf(sr.w, wv.w, acc))));
              }
              return acc;
            };
            if (v0) s0 = fmaf(dot0, scale_log2e, eval_inline_rb_log2e(qpos - kp0));
            if (v1) s1 = fmaf(dot1, scale_log2e, eval_inline_rb_log2e(qpos - kp1));
          } else {
            if (v0) {
              const float rb0 = dev_eval_rel_bias(
                  r_abs, h, n_q_heads, qpos - kp0, 0, rel_extent, clamp_far_rel_bias,
                  rel_bias_preproj, nullptr, nullptr);
              s0 = fmaf(dot0, scale_log2e, rb0 * kLog2E);
            }
            if (v1) {
              const float rb1 = dev_eval_rel_bias(
                  r_abs, h, n_q_heads, qpos - kp1, 0, rel_extent, clamp_far_rel_bias,
                  rel_bias_preproj, nullptr, nullptr);
              s1 = fmaf(dot1, scale_log2e, rb1 * kLog2E);
            }
          }
        }

        float tmax = fmaxf(s0, s1);
        tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));

        float m_old = sSP[qw][r_local].m;
        float l_old = sSP[qw][r_local].l;
        float exp_old = 1.0f;
        if (tmax > m_old) {
          exp_old = isfinite(m_old) ? exp2f(m_old - tmax) : 0.0f;
          l_old *= exp_old;
#pragma unroll
          for (int32_t db = 0; db < 4; ++db) o_acc[db][i] *= exp_old;
          m_old = tmax;
        }
        const float p0 = (v0 && isfinite(m_old)) ? exp2f(s0 - m_old) : 0.0f;
        const float p1 = (v1 && isfinite(m_old)) ? exp2f(s1 - m_old) : 0.0f;
        float tsum = p0 + p1;
        tsum += __shfl_xor(tsum, 8, 16);
        tsum += __shfl_xor(tsum, 4, 16);
        tsum += __shfl_xor(tsum, 2, 16);
        tsum += __shfl_xor(tsum, 1, 16);
        if (col == 0) {
          sSP[qw][r_local].m = m_old;
          sSP[qw][r_local].l = l_old + tsum;
          sSP[qw][r_local].exp_old = exp_old;
        }
        // Overwrite this warp's own row in-place (.s was fully consumed before shfl_xor above).
        sSP[qw][r_local].p[col] = static_cast<kps::keel::gpu_compat::fp16_t>(p0);
        sSP[qw][r_local].p[16 + col] = static_cast<kps::keel::gpu_compat::fp16_t>(p1);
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

    // Store V transposed into sVt[128][40] as 8 packed uint32_t (half2) writes (0 scratch!).
    {
      auto pack_lo = [](uint32_t a, uint32_t b) __attribute__((always_inline)) -> uint32_t {
        return (a & 0xFFFFu) | ((b & 0xFFFFu) << 16);
      };
      auto pack_hi = [](uint32_t a, uint32_t b) __attribute__((always_inline)) -> uint32_t {
        return (a >> 16) | (b & 0xFFFF0000u);
      };
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 0][ki0]) = pack_lo(v_lo.x, v_hi.x);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 1][ki0]) = pack_hi(v_lo.x, v_hi.x);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 2][ki0]) = pack_lo(v_lo.y, v_hi.y);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 3][ki0]) = pack_hi(v_lo.y, v_hi.y);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 4][ki0]) = pack_lo(v_lo.z, v_hi.z);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 5][ki0]) = pack_hi(v_lo.z, v_hi.z);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 6][ki0]) = pack_lo(v_lo.w, v_hi.w);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 7][ki0]) = pack_hi(v_lo.w, v_hi.w);
    }
    __syncthreads();  // Barrier 3: sSP.p, sExp, and sVt ready (sK already dead since Barrier 2!)

    // Issue NEXT K global loads right BEFORE P@V WMMAs so pool_k latency overlaps with P@V!
    __builtin_amdgcn_sched_barrier(0);
    k_pf0 = make_uint4(0u, 0u, 0u, 0u);
    k_pf1 = make_uint4(0u, 0u, 0u, 0u);
    const int32_t kb_next = kb + 32;
    if (kb_next < k_limit) {
      const int32_t kn_next = (k_limit - kb_next < 32) ? (k_limit - kb_next) : 32;
      resolve_kv_pair(kb_next, kn_next, kv_off0, kv_off1);
      if (kv_off0 != 0xffffffffu) k_pf0 = *reinterpret_cast<const uint4*>(pool_k + kv_off0);
      if (kv_off1 != 0xffffffffu) k_pf1 = *reinterpret_cast<const uint4*>(pool_k + kv_off1);
    }

    // 4. Both D-halves rescale partner's 4 rows and run P0@V0 & P1@V1 via 0-conflict uint4 (ds_read_b128)!
    if (warp_active) {
      if (dh == 0) {
#pragma unroll
        for (int32_t i = 4; i < 8; ++i) {
          const float eo = sSP[qw][i * 2 + half_wave].exp_old;
          if (eo != 1.0f) {
#pragma unroll
            for (int32_t db = 0; db < 4; ++db) o_acc[db][i] *= eo;
          }
        }
      } else {
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
          const float eo = sSP[qw][i * 2 + half_wave].exp_old;
          if (eo != 1.0f) {
#pragma unroll
            for (int32_t db = 0; db < 4; ++db) o_acc[db][i] *= eo;
          }
        }
      }
      {
        half16 p_frag;
        const uint4 plo = *reinterpret_cast<const uint4*>(&sSP[qw][col].p[0]);
        const uint4 phi = *reinterpret_cast<const uint4*>(&sSP[qw][col].p[8]);
        __builtin_memcpy(&p_frag, &plo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&p_frag) + 16, &phi, 16);
#pragma unroll
        for (int32_t db = 0; db < 4; ++db) {
          half16 v_frag;
          const int32_t d_col = d_base + db * 16 + col;
          const uint4 vlo = *reinterpret_cast<const uint4*>(&sVt[d_col][0]);
          const uint4 vhi = *reinterpret_cast<const uint4*>(&sVt[d_col][8]);
          __builtin_memcpy(&v_frag, &vlo, 16);
          __builtin_memcpy(reinterpret_cast<char*>(&v_frag) + 16, &vhi, 16);
          o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[db]);
          __builtin_amdgcn_sched_barrier(0);
        }
      }
      if (kn > 16) {
        half16 p_frag;
        const uint4 plo = *reinterpret_cast<const uint4*>(&sSP[qw][col].p[16]);
        const uint4 phi = *reinterpret_cast<const uint4*>(&sSP[qw][col].p[24]);
        __builtin_memcpy(&p_frag, &plo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&p_frag) + 16, &phi, 16);
#pragma unroll
        for (int32_t db = 0; db < 4; ++db) {
          half16 v_frag;
          const int32_t d_col = d_base + db * 16 + col;
          const uint4 vlo = *reinterpret_cast<const uint4*>(&sVt[d_col][16]);
          const uint4 vhi = *reinterpret_cast<const uint4*>(&sVt[d_col][24]);
          __builtin_memcpy(&v_frag, &vlo, 16);
          __builtin_memcpy(reinterpret_cast<char*>(&v_frag) + 16, &vhi, 16);
          o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[db]);
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    }
    // NO Barrier 4 needed! sK was dead at Barrier 2, and sVt/sSP.p are protected by Barrier 1 of next kb!
  }

  // Final normalize + post-attention sigmoid gate store (both D-halves in parallel!).
  if (w_rows > 0) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t r_local = i * 2 + half_wave;
      if (r_local < w_rows) {
        const int32_t r_abs = row_base + w_q + r_local;
        const size_t qh_off = (static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                               static_cast<size_t>(h)) * 128u;
        const float lv = sSP[qw][r_local].l;
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
#pragma unroll
        for (int32_t db = 0; db < 4; ++db) {
          const int32_t d = d_base + db * 16 + col;
          float val = o_acc[db][i] * inv_l;
          if (gate_in) val *= attn_sigmoid_f32(gate_in[qh_off + static_cast<size_t>(d)]);
          if (out_bf16) {
            const uint32_t u = __float_as_uint(val);
            const uint32_t r = ((u & 0x7fffffffu) > 0x7f800000u)
                                   ? ((u >> 16u) | 0x0040u)
                                   : ((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
            out_bf16[qh_off + static_cast<size_t>(d)] = static_cast<uint16_t>(r);
          } else {
            out[qh_off + static_cast<size_t>(d)] = val;
          }
        }
      }
    }
  }
}

__device__ __forceinline__ int32_t gqa3_sk_u4_swiz(int32_t ki, int32_t c_u4) noexcept {
  return c_u4 ^ (ki & 7);
}

__device__ __forceinline__ int32_t gqa3_svt_u4_swiz(int32_t d, int32_t k_u4) noexcept {
  return k_u4 ^ ((d >> 1) & 3) ^ ((d >> 3) & 3);
}

// Kernel F: GQA-3 Shared-KV D-Split Prefill WMMA FlashAttn-2 (3 Q heads share 1 KV head,
// Q_TILE=32, K_TILE=32, 12 Warps = 384 threads, XOR-swizzled bank-conflict-free LDS).
// Grid: (n_kv_heads=8, ceil(span_rows / 32), 1), Block: 384 (3 heads x 2 Q-tiles x 2 D-halves).
__global__ void __launch_bounds__(384, 1) k_flash_attn_prefill_gqa3_q32_dsplit_f16(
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
    int32_t swa_ring_tokens,  // >0 for SWA, 0 for Global
    int32_t rel_extent,
    bool clamp_far_rel_bias,
    const float* __restrict__ r_clipped = nullptr,
    const float* __restrict__ rel_bias_w = nullptr,
    uint16_t* __restrict__ out_bf16 = nullptr) {
  const int32_t q_grp = static_cast<int32_t>(blockIdx.x);
  const int32_t gqa_sub = (n_q_heads > n_kv_heads * 3) ? (n_q_heads / (n_kv_heads * 3)) : 1;
  const int32_t kv_h = (gqa_sub == 1) ? q_grp : (q_grp / gqa_sub);
  const int32_t q_head_base = q_grp * 3;
  const int32_t wg_q = static_cast<int32_t>(blockIdx.y) * 32;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;   // 0..11
  const int32_t lane = tid & 31;   // 0..31
  const int32_t qt_g = wave >> 1;  // 0..5 (which (g, qt) 16-row Q tile)
  const int32_t dh = wave & 1;     // 0 (d=0..63) or 1 (d=64..127)
  const int32_t g = qt_g >> 1;     // 0..2 (GQA head within group)
  const int32_t qt = qt_g & 1;     // 0..1 (16-row tile within 32-row WG tile)
  const int32_t h = q_head_base + g;
  if (wg_q >= span_rows || kv_h >= n_kv_heads || h >= n_q_heads || head_dim != 128) return;

  using half16 = kps::keel::gpu_compat::fp16_vec16_t;
  using float8 = kps::keel::gpu_compat::f32_vec8_t;

  struct alignas(16) RowSP {
    union {
      float s[32];
      kps::keel::gpu_compat::fp16_t p[32];
    };
    float m;
    float l;
    float exp_old;
    uint32_t pad_;
  };

  // Total LDS = 8,192 + 8,192 + 13,824 + 6,144 = 36,352 B (1 WG/CU -> 64 KB available, 0 cross-WG contention).
  __shared__ alignas(16) kps::keel::gpu_compat::fp16_t sK[32][128];    //  8,192 B (XOR-swizzled)
  __shared__ alignas(16) kps::keel::gpu_compat::fp16_t sVt[128][32];   //  8,192 B (transposed V, XOR-swizzled)
  __shared__ RowSP sSP[6][16];                    // 13,824 B (QK^T -> P + m/l/exp_old)
  __shared__ alignas(16) float sR[3][32][16];     //  6,144 B (kLog2E-scaled r_clipped)

  const bool is_global = (swa_ring_tokens <= 0);
  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2e = rsqrtf(128.0f) * kLog2E;

  const int32_t wg_rows = (span_rows - wg_q < 32) ? (span_rows - wg_q) : 32;
  const int32_t w_q = wg_q + qt * 16;
  const int32_t w_rows = (w_q < span_rows) ? (((span_rows - w_q) < 16) ? (span_rows - w_q) : 16) : 0;

  const AttentionRowDesc first_meta = rows[row_base + wg_q];
  const AttentionRowDesc last_meta = rows[row_base + wg_q + wg_rows - 1];
  const int32_t k_begin =
      is_global ? 0 : ((first_meta.pos - swa_window + 1 > 0) ? (first_meta.pos - swa_window + 1) : 0);
  const int32_t kb_start = k_begin & ~31;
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
      q_reg[ks] = {static_cast<kps::keel::gpu_compat::fp16_t>(q0.x), static_cast<kps::keel::gpu_compat::fp16_t>(q0.y),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q0.z), static_cast<kps::keel::gpu_compat::fp16_t>(q0.w),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q1.x), static_cast<kps::keel::gpu_compat::fp16_t>(q1.y),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q1.z), static_cast<kps::keel::gpu_compat::fp16_t>(q1.w),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q2.x), static_cast<kps::keel::gpu_compat::fp16_t>(q2.y),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q2.z), static_cast<kps::keel::gpu_compat::fp16_t>(q2.w),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q3.x), static_cast<kps::keel::gpu_compat::fp16_t>(q3.y),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q3.z), static_cast<kps::keel::gpu_compat::fp16_t>(q3.w)};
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

  const bool inline_rel_bias = (rel_bias_preproj == nullptr && r_clipped != nullptr && rel_bias_w != nullptr);
  if (inline_rel_bias) {
    // 384 threads stage 3 heads x 32 rows x 16 floats = 384 float4s in 1 single pass!
    const int32_t g_r = tid >> 7;        // 0..2
    const int32_t rr = (tid >> 2) & 31;  // 0..31
    const int32_t rc = (tid & 3) << 2;   // 0, 4, 8, 12
    float4 rv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (rr < wg_rows) {
      const int32_t r_abs = row_base + wg_q + rr;
      const int32_t h_r = q_head_base + g_r;
      const size_t r_off = (static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                            static_cast<size_t>(h_r)) * 16u + static_cast<size_t>(rc);
      rv = *reinterpret_cast<const float4*>(r_clipped + r_off);
      rv.x *= kLog2E;
      rv.y *= kLog2E;
      rv.z *= kLog2E;
      rv.w *= kLog2E;
    }
    *reinterpret_cast<float4*>(&sR[g_r][rr][rc]) = rv;
  }

  float8 o_acc[4];
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) {
    o_acc[db] = {0, 0, 0, 0, 0, 0, 0, 0};
  }
  __syncthreads();

  const int32_t w_first_qpos = (w_rows > 0) ? rows[row_base + w_q].pos : -1;
  const int32_t w_last_qpos = (w_rows > 0) ? (w_first_qpos + w_rows - 1) : -1;
  const int32_t w_first_kstart =
      (w_rows > 0) ? (is_global ? 0 : ((w_first_qpos - swa_window + 1 > 0)
                                           ? (w_first_qpos - swa_window + 1)
                                           : 0))
                   : 0;

  // 256 key-pairs (16 row-pairs x 16 uint4 cols) loaded in 1 single pass by tid < 256!
  const bool fast_page_64 = (page_tokens == 64 && (is_global || (swa_ring_tokens % 64) == 0));
  const bool fast_swa_pow2 =
      (!is_global && page_tokens == 64 && swa_ring_tokens > 0 && (swa_ring_tokens & (swa_ring_tokens - 1)) == 0);
  const int32_t swa_mask = swa_ring_tokens - 1;
  const int32_t ki0 = (tid >> 4) << 1;
  const int32_t ki1 = ki0 + 1;
  const int32_t c_u4 = tid & 15;

  auto resolve_page_off = [&](int32_t kb_cur, int32_t ki) __attribute__((always_inline)) -> uint32_t {
    const int32_t kp = kb_cur + ki;
    if (kp < k_begin || kp >= k_limit) return 0xffffffffu;
    int32_t phys, within;
    if (is_global) {
      phys = page_table[pt_base + static_cast<size_t>(kp / page_tokens)];
      within = kp % page_tokens;
    } else if (fast_swa_pow2) {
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

  auto resolve_pair_offsets = [&](int32_t kb_cur, uint32_t& off0, uint32_t& off1) __attribute__((always_inline)) {
    if (tid >= 256) {
      off0 = 0xffffffffu;
      off1 = 0xffffffffu;
      return;
    }
    if (fast_page_64) {
      const int32_t eff_kb = is_global ? kb_cur : (fast_swa_pow2 ? (kb_cur & swa_mask) : (kb_cur % swa_ring_tokens));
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
      off0 = resolve_page_off(kb_cur, ki0);
      off1 = resolve_page_off(kb_cur, ki1);
    }
  };

  uint32_t kv_off0 = 0xffffffffu;
  uint32_t kv_off1 = 0xffffffffu;
  uint4 k_pf0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 k_pf1 = make_uint4(0u, 0u, 0u, 0u);
  if (kb_start < k_limit) {
    resolve_pair_offsets(kb_start, kv_off0, kv_off1);
    if (kv_off0 != 0xffffffffu) k_pf0 = *reinterpret_cast<const uint4*>(pool_k + kv_off0);
    if (kv_off1 != 0xffffffffu) k_pf1 = *reinterpret_cast<const uint4*>(pool_k + kv_off1);
  }

  for (int32_t kb = kb_start; kb < k_limit; kb += 32) {
    const int32_t kn = (k_limit - kb < 32) ? (k_limit - kb) : 32;

    if (tid < 256) {
      *reinterpret_cast<uint4*>(&sK[ki0][gqa3_sk_u4_swiz(ki0, c_u4) << 3]) = k_pf0;
      *reinterpret_cast<uint4*>(&sK[ki1][gqa3_sk_u4_swiz(ki1, c_u4) << 3]) = k_pf1;
    }
    __syncthreads();  // Barrier 1: sK ready AND previous sVt & sSP.p dead!

    float8 c_frag0 = {0, 0, 0, 0, 0, 0, 0, 0};
    float8 c_frag1 = {0, 0, 0, 0, 0, 0, 0, 0};
    const bool warp_active = (w_rows > 0 && kb <= w_last_qpos && (kb + kn) > w_first_kstart);
    if (warp_active) {
#pragma unroll
      for (int32_t ks = 0; ks < 4; ++ks) {
        const int32_t cu_lo = (dh * 4 + ks) << 1;
        const int32_t cu_hi = cu_lo + 1;
        half16 b_frag;
        const uint4 b0lo = *reinterpret_cast<const uint4*>(&sK[col][gqa3_sk_u4_swiz(col, cu_lo) << 3]);
        const uint4 b0hi = *reinterpret_cast<const uint4*>(&sK[col][gqa3_sk_u4_swiz(col, cu_hi) << 3]);
        __builtin_memcpy(&b_frag, &b0lo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &b0hi, 16);
        c_frag0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ks], b_frag, c_frag0);

        const uint4 b1lo = *reinterpret_cast<const uint4*>(&sK[16 + col][gqa3_sk_u4_swiz(16 + col, cu_lo) << 3]);
        const uint4 b1hi = *reinterpret_cast<const uint4*>(&sK[16 + col][gqa3_sk_u4_swiz(16 + col, cu_hi) << 3]);
        __builtin_memcpy(&b_frag, &b1lo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &b1hi, 16);
        c_frag1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ks], b_frag, c_frag1);
        __builtin_amdgcn_sched_barrier(0);
      }

      if (dh == 0) {
#pragma unroll
        for (int32_t i = 4; i < 8; ++i) {
          const int32_t r_local = i * 2 + half_wave;
          sSP[qt_g][r_local].s[col] = c_frag0[i];
          sSP[qt_g][r_local].s[16 + col] = c_frag1[i];
        }
      } else {
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
          const int32_t r_local = i * 2 + half_wave;
          sSP[qt_g][r_local].s[col] = c_frag0[i];
          sSP[qt_g][r_local].s[16 + col] = c_frag1[i];
        }
      }
    }
    __syncthreads();  // Barrier 2: sSP cross-half scores ready AND sK dead!

    // Issue V global loads right BEFORE softmax so global memory latency overlaps with softmax ALU!
    const uint4 v_lo =
        (kv_off0 != 0xffffffffu) ? *reinterpret_cast<const uint4*>(pool_v + kv_off0) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 v_hi =
        (kv_off1 != 0xffffffffu) ? *reinterpret_cast<const uint4*>(pool_v + kv_off1) : make_uint4(0u, 0u, 0u, 0u);

    if (warp_active) {
      const bool far_unmasked_global =
          is_global && (kn == 32) && !clamp_far_rel_bias &&
          (kb + 31 <= w_first_qpos) && ((w_first_qpos - (kb + 31)) >= rel_extent);
      const int32_t kp0 = kb + col;
      const int32_t kp1 = kb + 16 + col;
      auto run_softmax_row = [&](auto idx_tag) __attribute__((always_inline)) {
        constexpr int32_t i = decltype(idx_tag)::value;
        const int32_t r_local = i * 2 + half_wave;
        const float dot0 = c_frag0[i] + sSP[qt_g][r_local].s[col];
        const float dot1 = c_frag1[i] + sSP[qt_g][r_local].s[16 + col];
        float s0 = -INFINITY;
        float s1 = -INFINITY;
        bool v0 = false;
        bool v1 = false;
        if (far_unmasked_global) {
          if (r_local < w_rows) {
            v0 = true;
            v1 = true;
            s0 = dot0 * scale_log2e;
            s1 = dot1 * scale_log2e;
          }
        } else {
          const int32_t qpos = w_first_qpos + r_local;
          const int32_t qkstart = is_global ? 0 : ((qpos - swa_window + 1 > 0) ? (qpos - swa_window + 1) : 0);
          v0 = (r_local < w_rows) && (col < kn) && (kp0 >= qkstart) && (kp0 <= qpos);
          v1 = (r_local < w_rows) && ((16 + col) < kn) && (kp1 >= qkstart) && (kp1 <= qpos);
          if (inline_rel_bias) {
            const float* sr_row = &sR[g][qt * 16 + r_local][0];
            auto eval_inline_rb_log2e = [&](int32_t dist) __attribute__((always_inline)) -> float {
              if (dist < 0 || (!clamp_far_rel_bias && dist >= rel_extent)) return 0.0f;
              const int32_t d_idx = (dist < rel_extent) ? dist : (rel_extent - 1);
              const float* wd = rel_bias_w + static_cast<size_t>(d_idx) * 16u;
              float acc = 0.0f;
#pragma unroll
              for (int32_t c4 = 0; c4 < 16; c4 += 4) {
                const float4 sr = *reinterpret_cast<const float4*>(sr_row + c4);
                const float4 wv = *reinterpret_cast<const float4*>(wd + c4);
                acc = fmaf(sr.x, wv.x, fmaf(sr.y, wv.y, fmaf(sr.z, wv.z, fmaf(sr.w, wv.w, acc))));
              }
              return acc;
            };
            if (v0) s0 = fmaf(dot0, scale_log2e, eval_inline_rb_log2e(qpos - kp0));
            if (v1) s1 = fmaf(dot1, scale_log2e, eval_inline_rb_log2e(qpos - kp1));
          } else {
            const int32_t r_abs = row_base + w_q + r_local;
            if (v0) {
              const float rb0 = dev_eval_rel_bias(
                  r_abs, h, n_q_heads, qpos - kp0, 0, rel_extent, clamp_far_rel_bias,
                  rel_bias_preproj, nullptr, nullptr);
              s0 = fmaf(dot0, scale_log2e, rb0 * kLog2E);
            }
            if (v1) {
              const float rb1 = dev_eval_rel_bias(
                  r_abs, h, n_q_heads, qpos - kp1, 0, rel_extent, clamp_far_rel_bias,
                  rel_bias_preproj, nullptr, nullptr);
              s1 = fmaf(dot1, scale_log2e, rb1 * kLog2E);
            }
          }
        }

        float tmax = fmaxf(s0, s1);
        tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16));
        tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));

        float m_old = sSP[qt_g][r_local].m;
        float l_old = sSP[qt_g][r_local].l;
        float exp_old = 1.0f;
        if (tmax > m_old) {
          exp_old = isfinite(m_old) ? exp2f(m_old - tmax) : 0.0f;
          l_old *= exp_old;
#pragma unroll
          for (int32_t db = 0; db < 4; ++db) o_acc[db][i] *= exp_old;
          m_old = tmax;
        }
        const float p0 = (v0 && isfinite(m_old)) ? exp2f(s0 - m_old) : 0.0f;
        const float p1 = (v1 && isfinite(m_old)) ? exp2f(s1 - m_old) : 0.0f;
        float tsum = p0 + p1;
        tsum += __shfl_xor(tsum, 8, 16);
        tsum += __shfl_xor(tsum, 4, 16);
        tsum += __shfl_xor(tsum, 2, 16);
        tsum += __shfl_xor(tsum, 1, 16);
        if (col == 0) {
          sSP[qt_g][r_local].m = m_old;
          sSP[qt_g][r_local].l = l_old + tsum;
          sSP[qt_g][r_local].exp_old = exp_old;
        }
        sSP[qt_g][r_local].p[col] = static_cast<kps::keel::gpu_compat::fp16_t>(p0);
        sSP[qt_g][r_local].p[16 + col] = static_cast<kps::keel::gpu_compat::fp16_t>(p1);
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

    if (tid < 256) {
      auto pack_lo = [](uint32_t a, uint32_t b) __attribute__((always_inline)) -> uint32_t {
        return (a & 0xFFFFu) | ((b & 0xFFFFu) << 16);
      };
      auto pack_hi = [](uint32_t a, uint32_t b) __attribute__((always_inline)) -> uint32_t {
        return (a >> 16) | (b & 0xFFFF0000u);
      };
      const int32_t kv_c = c_u4 << 3;
      const int32_t ku4 = ki0 >> 3;
      const int32_t k_sub = ki0 & 6;
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 0][(gqa3_svt_u4_swiz(kv_c + 0, ku4) << 3) + k_sub]) = pack_lo(v_lo.x, v_hi.x);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 1][(gqa3_svt_u4_swiz(kv_c + 1, ku4) << 3) + k_sub]) = pack_hi(v_lo.x, v_hi.x);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 2][(gqa3_svt_u4_swiz(kv_c + 2, ku4) << 3) + k_sub]) = pack_lo(v_lo.y, v_hi.y);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 3][(gqa3_svt_u4_swiz(kv_c + 3, ku4) << 3) + k_sub]) = pack_hi(v_lo.y, v_hi.y);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 4][(gqa3_svt_u4_swiz(kv_c + 4, ku4) << 3) + k_sub]) = pack_lo(v_lo.z, v_hi.z);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 5][(gqa3_svt_u4_swiz(kv_c + 5, ku4) << 3) + k_sub]) = pack_hi(v_lo.z, v_hi.z);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 6][(gqa3_svt_u4_swiz(kv_c + 6, ku4) << 3) + k_sub]) = pack_lo(v_lo.w, v_hi.w);
      *reinterpret_cast<uint32_t*>(&sVt[kv_c + 7][(gqa3_svt_u4_swiz(kv_c + 7, ku4) << 3) + k_sub]) = pack_hi(v_lo.w, v_hi.w);
    }
    __syncthreads();  // Barrier 3: sSP.p, sSP.exp_old, and sVt ready!

    // Issue NEXT K global loads right BEFORE P@V WMMAs!
    __builtin_amdgcn_sched_barrier(0);
    k_pf0 = make_uint4(0u, 0u, 0u, 0u);
    k_pf1 = make_uint4(0u, 0u, 0u, 0u);
    const int32_t kb_next = kb + 32;
    if (kb_next < k_limit) {
      resolve_pair_offsets(kb_next, kv_off0, kv_off1);
      if (kv_off0 != 0xffffffffu) k_pf0 = *reinterpret_cast<const uint4*>(pool_k + kv_off0);
      if (kv_off1 != 0xffffffffu) k_pf1 = *reinterpret_cast<const uint4*>(pool_k + kv_off1);
    }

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
      {
        half16 p_frag;
        const uint4 plo = *reinterpret_cast<const uint4*>(&sSP[qt_g][col].p[0]);
        const uint4 phi = *reinterpret_cast<const uint4*>(&sSP[qt_g][col].p[8]);
        __builtin_memcpy(&p_frag, &plo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&p_frag) + 16, &phi, 16);
#pragma unroll
        for (int32_t db = 0; db < 4; ++db) {
          half16 v_frag;
          const int32_t d_col = d_base + db * 16 + col;
          const uint4 vlo = *reinterpret_cast<const uint4*>(&sVt[d_col][gqa3_svt_u4_swiz(d_col, 0) << 3]);
          const uint4 vhi = *reinterpret_cast<const uint4*>(&sVt[d_col][gqa3_svt_u4_swiz(d_col, 1) << 3]);
          __builtin_memcpy(&v_frag, &vlo, 16);
          __builtin_memcpy(reinterpret_cast<char*>(&v_frag) + 16, &vhi, 16);
          o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[db]);
          __builtin_amdgcn_sched_barrier(0);
        }
      }
      if (kn > 16) {
        half16 p_frag;
        const uint4 plo = *reinterpret_cast<const uint4*>(&sSP[qt_g][col].p[16]);
        const uint4 phi = *reinterpret_cast<const uint4*>(&sSP[qt_g][col].p[24]);
        __builtin_memcpy(&p_frag, &plo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&p_frag) + 16, &phi, 16);
#pragma unroll
        for (int32_t db = 0; db < 4; ++db) {
          half16 v_frag;
          const int32_t d_col = d_base + db * 16 + col;
          const uint4 vlo = *reinterpret_cast<const uint4*>(&sVt[d_col][gqa3_svt_u4_swiz(d_col, 2) << 3]);
          const uint4 vhi = *reinterpret_cast<const uint4*>(&sVt[d_col][gqa3_svt_u4_swiz(d_col, 3) << 3]);
          __builtin_memcpy(&v_frag, &vlo, 16);
          __builtin_memcpy(reinterpret_cast<char*>(&v_frag) + 16, &vhi, 16);
          o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[db]);
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    }
  }

  // Final normalize + post-attention sigmoid gate store (both D-halves in parallel!).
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
            const uint32_t u = __float_as_uint(val);
            const uint32_t r = ((u & 0x7fffffffu) > 0x7f800000u)
                                   ? ((u >> 16u) | 0x0040u)
                                   : ((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
            out_bf16[qh_off + static_cast<size_t>(d)] = static_cast<uint16_t>(r);
          } else {
            out[qh_off + static_cast<size_t>(d)] = val;
          }
        }
      }
    }
  }
}


__device__ __forceinline__ int32_t gqa3_svt64_u4_swiz(int32_t d, int32_t k_u4) noexcept {
  return k_u4 ^ (d & 7) ^ ((d >> 3) & 7);
}

// Shared implementation for GQA-3 K64 D-Split Prefill WMMA FlashAttn-2 (3 Q heads x 32 Q rows, K_TILE=64).
// Parameterized by kGlobal (double-prefetch for DRAM-bound Global) and kF16Inline (pure L1-cached FP16 fdot2 rel_bias).
// A staged head is already dequantized but still in the TQ basis.
// Retain the inverse transform in the attention epilogue.
inline constexpr int32_t kStagedTq4 = 0;
#if defined(__gfx1151__)
__global__ void __launch_bounds__(128) k_stage_tq4_heads(
    const int32_t* pt, const uint16_t* keys, const uint16_t* vals,
    const uint16_t* sk, const uint16_t* sv, uint4* dst_k, uint4* dst_v, int32_t tokens) {
  const int lane = threadIdx.x & 15;
  const float tq4_lut = tq_kv::dev_tq4_lut_init(lane);
  const int t = blockIdx.x * 8 + (threadIdx.x >> 4);
  if (t >= tokens) return;
  const int h = blockIdx.y;
  const int phys = pt[t >> 6];
  const size_t dst = (static_cast<size_t>(h) * tokens + t) * 16 + lane;
  if (phys < 0) {
    dst_k[dst] = dst_v[dst] = make_uint4(0, 0, 0, 0);
    return;
  }
  const auto src = (static_cast<uint32_t>(phys) * 64u + (t & 63)) * gridDim.y + h;
  dst_k[dst] = attn_load_kv8_f16_lut<4>(keys, sk, src, lane * 8, tq4_lut);
  dst_v[dst] = attn_load_kv8_f16_lut<4>(vals, sv, src, lane * 8, tq4_lut);
}

// Stage TQ4 paged global KV into contiguous head-major K_i4 (64 B/tok) + K_sc (4 B/tok) +
// pre-transposed 64-token-blocked Vt_i4 (64 B/tok) with ONE shared V scale per 64-token block (132 B/tok)!
// Grid: (ceil(tokens / 64), KV, 1), Block: 256 (8 Wave32 warps).
__global__ void __launch_bounds__(256) k_stage_tq4_heads_i4(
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
  // Pass 1: stage K_i4 + K_sc, and compute exact block64 absmax of V.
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
    {
      const uint8_t* kp = reinterpret_cast<const uint8_t*>(keys) + src * 64u + static_cast<size_t>(d4 >> 1);
      const uint16_t k_pack4 = *reinterpret_cast<const uint16_t*>(kp);
      const float k_sc_raw = __half2float(*reinterpret_cast<const __half*>(sk + src));
      const float4 kf = tq_kv::dev_tq4_unpack4_lut_f32(k_pack4, tq4_lut, 1.0f);
      uint16_t kq16 = 0u;
      float ksc_u = 0.0f;
      tq_kv::dev_i4_blk128_quant_wave32(kf, lane, kq16, ksc_u);
      dst_k_i4[tok_idx * 32u + static_cast<size_t>(lane)] = kq16;
      if (lane == 0) dst_k_sc[tok_idx] = ksc_u * k_sc_raw;
    }
    {
      const float4 vf = attn_load_kv4_f32_lut<4>(vals, sv, src, d4, tq4_lut);
      v_wave_max = fmaxf(v_wave_max, fmaxf(fmaxf(fabsf(vf.x), fabsf(vf.y)), fmaxf(fabsf(vf.z), fabsf(vf.w))));
    }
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

  // Pass 2: quantize all 64 V tokens to shared block64 INT4 [-7..+7] into sV_tmp (vals hot in L1!).
  for (int32_t sub = 0; sub < 8; ++sub) {
    const int32_t tl = wave * 8 + sub;
    const int32_t t = t_base + tl;
    uint16_t vq16 = 0u;
    if (t < tokens && phys >= 0) {
      const size_t src =
          (static_cast<size_t>(phys) * 64u + static_cast<size_t>(tl)) * static_cast<size_t>(n_kv_heads) +
          static_cast<size_t>(h);
      const float4 vf = attn_load_kv4_f32_lut<4>(vals, sv, src, d4, tq4_lut);
      const uint32_t q0 = static_cast<uint32_t>(__float2int_rn(fmaxf(-7.0f, fminf(7.0f, vf.x * inv_v)))) & 0xfu;
      const uint32_t q1 = static_cast<uint32_t>(__float2int_rn(fmaxf(-7.0f, fminf(7.0f, vf.y * inv_v)))) & 0xfu;
      const uint32_t q2 = static_cast<uint32_t>(__float2int_rn(fmaxf(-7.0f, fminf(7.0f, vf.z * inv_v)))) & 0xfu;
      const uint32_t q3 = static_cast<uint32_t>(__float2int_rn(fmaxf(-7.0f, fminf(7.0f, vf.w * inv_v)))) & 0xfu;
      vq16 = static_cast<uint16_t>(q0 | (q1 << 4u) | (q2 << 8u) | (q3 << 12u));
    }
    sV_tmp[tl][lane] = vq16;
  }
  __syncthreads();

  // Transpose sV_tmp[64 tokens][128 nibbles] -> dst_vt_i4[h][blk64][128 dims][2 uint4s (64 nibbles)].
  const int32_t d = tid >> 1;          // 0..127
  const int32_t half32 = tid & 1;      // 0..1 (keys 0..31 or 32..63)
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

// Full-INT4 GQA-6 (6 Q-heads x 16 Q-rows = 6 Wave32 warps = 192 threads, K-tile = 64) Global Prefill Attention.
// Shared 6-wave (192-thread) Full-INT4 Global Prefill Attention implementation for both
// GQA-6 (6 Q-heads x 16 Q-rows/WG) and GQA-3 (3 Q-heads x 32 Q-rows/WG).
// Zero pmax/pack8 shuffles, 0 in-loop V transpose, 0-conflict 8B sVt reads,
// 20,736 B LDS (3 full WGs/WGP!), and BOTH QK^T (i4 x i4) + PV (u4 x i4) on 110.8 TOPS INT4 WMMA!
template <int32_t kGqa>
__device__ __forceinline__ void flash_attn_prefill_gqa_q32_k64_tq4_i4_impl(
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
  constexpr int32_t kWgQRows = (kGqa == 3) ? 32 : 16;
  int32_t kv_h = static_cast<int32_t>(blockIdx.x);
  int32_t q_tile = static_cast<int32_t>(blockIdx.y);
  if (n_q_heads == kGqa * 8 && n_kv_heads == 8 && gridDim.x == 8 && gridDim.y >= 8) {
    const int32_t tiles = static_cast<int32_t>(gridDim.y);
    if (q_tile < (tiles & ~7)) {
      const int32_t group = q_tile & 7;
      q_tile = (q_tile & ~7) + kv_h;
      kv_h = group;
    }
    q_tile = tiles - 1 - q_tile;
  }
  const int32_t wg_q = q_tile * kWgQRows;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;   // 0..5
  const int32_t lane = tid & 31;   // 0..31
  const int32_t q_sub = (kGqa == 3) ? (wave / 3) : 0;
  const int32_t g_head = (kGqa == 3) ? (wave - q_sub * 3) : wave;
  const int32_t w_q = wg_q + q_sub * 16;
  const int32_t h = kv_h * kGqa + g_head;
  if (wg_q >= span_rows || kv_h >= n_kv_heads) return;

  using float8 = kps::keel::gpu_compat::f32_vec8_t;
  using i32_vec2_t = int32_t __attribute__((ext_vector_type(2)));
  using i32_vec8_t = int32_t __attribute__((ext_vector_type(8)));

  // Total LDS = 6,144 + 4,096 + 256 + 4,096 + 4,608 + 1,536 = 20,736 B (<= 21,845 B -> 3 FULL WGs/WGP!).
  struct alignas(16) Gqa6I4Smem6W {
    uint4 sQ[6][16][4];         // 6,144 B (swizzled q ^ (r & 3) -> 0 bank conflicts; epilogue sO = 6,144 B exact!)
    uint4 sK[64][4];            // 4,096 B (swizzled q ^ (ki & 3))
    float sK_sc[64];            //   256 B
    uint2 sVt[128][4];          // 4,096 B (swizzled ks ^ ((d >> 2) & 3) -> 0-conflict 8B ds_read_b64!)
    uint8_t sP[6][16][48];      // 4,608 B (packed 2 nibbles/byte: [0..15]=k0|k1<<4, [16..31]=k2|k3<<4; 48B=12 banks -> 16B aligned & 0 extra bank conflicts!)
    float sQ_sc[6][16];         //   384 B
    float sM[6][16];            //   384 B
    float sL[6][16];            //   384 B
    float sP_sc[6][16];         //   384 B
  };
  alignas(16) __shared__ Gqa6I4Smem6W sm;

  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2e = rsqrtf(128.0f) * kLog2E;

  const int32_t wg_rows = ((span_rows - wg_q) < kWgQRows) ? (span_rows - wg_q) : kWgQRows;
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

  // Prefetch blk 0 K_i4 + K_sc.
  uint4 k_pf_a = z4, k_pf_b = z4;
  float ksc_pf = 0.0f;
  {
    const int32_t ki_a = tid >> 2;
    const int32_t q_a = tid & 3;
    if (ki_a < k_limit) k_pf_a = k_i4_head[static_cast<size_t>(ki_a) * 4u + static_cast<size_t>(q_a)];
    if (tid < 64) {
      const int32_t idx_b = tid + 192;
      const int32_t ki_b = idx_b >> 2;
      if (ki_b < k_limit) k_pf_b = k_i4_head[static_cast<size_t>(ki_b) * 4u + static_cast<size_t>(idx_b & 3)];
    } else if (tid < 128) {
      const int32_t ki = tid - 64;
      if (ki < k_limit) ksc_pf = k_sc_head[ki];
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

    {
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

    // Issue pre-transposed Vt_i4 global loads overlapped with QK^T!
    const uint4 vt_pf_a = vt_i4_head[static_cast<size_t>(blk64) * 256u + static_cast<size_t>(tid)];
    uint4 vt_pf_b = z4;
    if (tid < 64) {
      vt_pf_b = vt_i4_head[static_cast<size_t>(blk64) * 256u + static_cast<size_t>(tid + 192)];
    }
    const float v_sc_blk_div15 = v_blk_sc_head[blk64] * (1.0f / 15.0f);

    // 1) QK^T (signed i4 x i4 on 110.8 TOPS INT4 WMMA; unroll 1 keeps sQ/sK loads at 20 VGPRs instead of 80!).
    i32_vec8_t c0 = {}, c1 = {}, c2 = {}, c3 = {};
    const int32_t sw_c = col & 3;
#pragma unroll 1
    for (int32_t q = 0; q < 4; ++q) {
      const int32_t sq = q ^ sw_c;
      const uint4 aq = sm.sQ[wave][col][sq];
      const i32_vec2_t fa0 = {static_cast<int32_t>(aq.x), static_cast<int32_t>(aq.y)};
      const i32_vec2_t fa1 = {static_cast<int32_t>(aq.z), static_cast<int32_t>(aq.w)};
      {
        const uint4 b = sm.sK[0 + col][sq];
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, i32_vec2_t{static_cast<int32_t>(b.x), static_cast<int32_t>(b.y)}, c0, false);
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, i32_vec2_t{static_cast<int32_t>(b.z), static_cast<int32_t>(b.w)}, c0, false);
      }
      {
        const uint4 b = sm.sK[16 + col][sq];
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, i32_vec2_t{static_cast<int32_t>(b.x), static_cast<int32_t>(b.y)}, c1, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, i32_vec2_t{static_cast<int32_t>(b.z), static_cast<int32_t>(b.w)}, c1, false);
      }
      {
        const uint4 b = sm.sK[32 + col][sq];
        c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, i32_vec2_t{static_cast<int32_t>(b.x), static_cast<int32_t>(b.y)}, c2, false);
        c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, i32_vec2_t{static_cast<int32_t>(b.z), static_cast<int32_t>(b.w)}, c2, false);
      }
      {
        const uint4 b = sm.sK[48 + col][sq];
        c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, i32_vec2_t{static_cast<int32_t>(b.x), static_cast<int32_t>(b.y)}, c3, false);
        c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, i32_vec2_t{static_cast<int32_t>(b.z), static_cast<int32_t>(b.w)}, c3, false);
      }
    }

    // Store pre-transposed Vt_i4 into sm.sVt now (already dead at Barrier 1!), freeing 8 VGPRs before softmax!
    {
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

    // 2) Online softmax with tile-local u4 [0..15] quantization — ZERO pmax shuffles, ZERO pack8 shuffles!
    const bool far_unmasked =
        (w_rows > 0) && (kn == 64) && !clamp_far_rel_bias &&
        (kb + 63 <= w_first_qpos) && ((w_first_qpos - (kb + 63)) >= rel_extent);

    int32_t hw_sm = half_wave;
    int32_t col_sm = col;
    asm volatile("" : "+v"(hw_sm), "+v"(col_sm));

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
      if (has_valid) {
        if (tmax > m_old) {
          const float exp_old = isfinite(m_old) ? __builtin_amdgcn_exp2f(m_old - tmax) : 0.0f;
          l_old *= exp_old;
#pragma unroll
          for (int32_t db = 0; db < 8; ++db) o_acc[db][i] *= exp_old;
          m_old = tmax;
          exp_tile = 1.0f;
        } else {
          exp_tile = __builtin_amdgcn_exp2f(tmax - m_old);
        }
      }
      // Tile-local probabilities p_loc in [0, 1] with exact max == 1.0!
      const float p0 = (v0 && has_valid) ? __builtin_amdgcn_exp2f(s0 - tmax) : 0.0f;
      const float p1 = (v1 && has_valid) ? __builtin_amdgcn_exp2f(s1 - tmax) : 0.0f;
      const float p2 = (v2 && has_valid) ? __builtin_amdgcn_exp2f(s2 - tmax) : 0.0f;
      const float p3 = (v3 && has_valid) ? __builtin_amdgcn_exp2f(s3 - tmax) : 0.0f;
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
      auto eval_near = [&](int32_t r_local, float qsc, int32_t k_off, int32_t ci)
          __attribute__((always_inline)) -> float {
        const int32_t k_local = k_off + col_sm;
        const int32_t kp = kb + k_local;
        const int32_t qpos = w_first_qpos + r_local;
        if (r_local >= w_rows || k_local >= kn || kp > qpos) return -INFINITY;
        float s = static_cast<float>(ci) * (qsc * sm.sK_sc[k_local]);
        const int32_t dist = qpos - kp;
        if (inline_rel_bias) {
          if (dist >= 0 && (clamp_far_rel_bias || dist < rel_extent)) {
            const int32_t d_idx = (dist < rel_extent) ? dist : (rel_extent - 1);
            const float* sr_row =
                r_clipped + (static_cast<size_t>(row_base + w_q + r_local) * static_cast<size_t>(n_q_heads) +
                             static_cast<size_t>(h)) * 16u;
            const float* wd = rel_bias_w + static_cast<size_t>(d_idx) * 16u;
            float rb = 0.0f;
#pragma unroll
            for (int32_t c4 = 0; c4 < 16; c4 += 4) {
              const float4 rv = *reinterpret_cast<const float4*>(sr_row + c4);
              const float4 wv = *reinterpret_cast<const float4*>(wd + c4);
              rb = fmaf(rv.x, wv.x, fmaf(rv.y, wv.y, fmaf(rv.z, wv.z, fmaf(rv.w, wv.w, rb))));
            }
            s = fmaf(rb, kLog2E, s);
          }
        } else if (rel_bias_preproj != nullptr) {
          const float rb = dev_eval_rel_bias(
              row_base + w_q + r_local, h, n_q_heads, dist, 0, rel_extent, clamp_far_rel_bias,
              rel_bias_preproj, nullptr, nullptr);
          s = fmaf(rb, kLog2E, s);
        }
        return s;
      };
      auto do_near = [&](auto idx_tag) __attribute__((always_inline)) {
        constexpr int32_t i = decltype(idx_tag)::value;
        const int32_t r_local = i * 2 + hw_sm;
        const float qsc = sm.sQ_sc[wave][r_local];
        const float s0 = eval_near(r_local, qsc, 0, c0[i]);
        const float s1 = eval_near(r_local, qsc, 16, c1[i]);
        const float s2 = eval_near(r_local, qsc, 32, c2[i]);
        const float s3 = eval_near(r_local, qsc, 48, c3[i]);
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

    // Prefetch next tile's K_i4 + K_sc overlapped with INT4 PV WMMA!
    k_pf_a = z4;
    k_pf_b = z4;
    ksc_pf = 0.0f;
    const int32_t kb_next = kb + 64;
    if (kb_next < k_limit) {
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

    // 3) PV (unsigned u4 x signed i4 on 110.8 TOPS INT4 WMMA, 0-conflict 8B ds_read_b64!).
    // Masked keys k >= kn already have p == 0 (u4 nibble 0 * i4 == 0), so one uniform loop handles all tiles!
    {
      const uint4 pb01 = *reinterpret_cast<const uint4*>(&sm.sP[wave][col][0]);
      const uint4 pb23 = *reinterpret_cast<const uint4*>(&sm.sP[wave][col][16]);
      const i32_vec2_t pf0 = {pack8_lo(pb01.x, pb01.y), pack8_lo(pb01.z, pb01.w)};
      const i32_vec2_t pf1 = {pack8_hi(pb01.x, pb01.y), pack8_hi(pb01.z, pb01.w)};
      const i32_vec2_t pf2 = {pack8_lo(pb23.x, pb23.y), pack8_lo(pb23.z, pb23.w)};
      const i32_vec2_t pf3 = {pack8_hi(pb23.x, pb23.y), pack8_hi(pb23.z, pb23.w)};
      float p_sc[8];
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) p_sc[i] = sm.sP_sc[wave][i * 2 + half_wave];
      const int32_t sw_d = (col >> 2) & 3;
#pragma unroll
      for (int32_t db = 0; db < 8; ++db) {
        const int32_t d_col = db * 16 + col;
        i32_vec8_t tpv = {};
        const uint2 v0 = sm.sVt[d_col][0 ^ sw_d];
        tpv = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(
            false, pf0, true, i32_vec2_t{static_cast<int32_t>(v0.x), static_cast<int32_t>(v0.y)}, tpv, false);
        const uint2 v1 = sm.sVt[d_col][1 ^ sw_d];
        tpv = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(
            false, pf1, true, i32_vec2_t{static_cast<int32_t>(v1.x), static_cast<int32_t>(v1.y)}, tpv, false);
        const uint2 v2 = sm.sVt[d_col][2 ^ sw_d];
        tpv = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(
            false, pf2, true, i32_vec2_t{static_cast<int32_t>(v2.x), static_cast<int32_t>(v2.y)}, tpv, false);
        const uint2 v3 = sm.sVt[d_col][3 ^ sw_d];
        tpv = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(
            false, pf3, true, i32_vec2_t{static_cast<int32_t>(v3.x), static_cast<int32_t>(v3.y)}, tpv, false);
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          o_acc[db][i] = fmaf(p_sc[i], static_cast<float>(tpv[i]), o_acc[db][i]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
  }

  // Epilogue: wave-private inverse FWHT-128 + sigmoid(gate) + BF16/FP32 output reusing dead sm.sQ (6,144 B exact!).
  __syncthreads();
  {
    int32_t lane_ep = lane;
    asm volatile("" : "+v"(lane_ep));
    float* sO = reinterpret_cast<float*>(&sm.sQ[0][0][0]) + static_cast<size_t>(wave * 2) * 128u;
    const int32_t d4 = lane_ep << 2;
    auto f2b = [](float x) __attribute__((always_inline)) -> uint16_t {
      const uint32_t u = __float_as_uint(x);
      const uint32_t r = ((u & 0x7fffffffu) > 0x7f800000u)
                             ? ((u >> 16u) | 0x0040u)
                             : ((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
      return static_cast<uint16_t>(r);
    };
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
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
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
            uint16_t b4[4] = {f2b(v.x), f2b(v.y), f2b(v.z), f2b(v.w)};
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
  }
}

__global__ void __launch_bounds__(192, 2)
k_flash_attn_prefill_gqa6_q32_k64_tq4_i4(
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
  flash_attn_prefill_gqa_q32_k64_tq4_i4_impl<6>(
      rows, row_base, span_rows, q_in, k_i4, k_sc, vt_i4, v_blk_sc,
      kv_tokens_stride, kv_blk64_stride, rel_bias_preproj, sink_logits, gate_in, out,
      n_q_heads, n_kv_heads, rel_extent, clamp_far_rel_bias, r_clipped, rel_bias_w, out_bf16);
}

__global__ void __launch_bounds__(192, 2)
k_flash_attn_prefill_gqa3_q32_k64_tq4_i4(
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
  flash_attn_prefill_gqa_q32_k64_tq4_i4_impl<3>(
      rows, row_base, span_rows, q_in, k_i4, k_sc, vt_i4, v_blk_sc,
      kv_tokens_stride, kv_blk64_stride, rel_bias_preproj, sink_logits, gate_in, out,
      n_q_heads, n_kv_heads, rel_extent, clamp_far_rel_bias, r_clipped, rel_bias_w, out_bf16);
}
#endif

template <bool kGlobal, bool kF16Inline = false, int32_t kKvBits = 16>
__device__ __forceinline__ void gqa3_q32_k64_dsplit_impl(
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
    const uint16_t* __restrict__ rel_bias_w_f16 = nullptr,
    const uint16_t* __restrict__ scale_k = nullptr,
    const uint16_t* __restrict__ scale_v = nullptr) {
  int32_t q_grp = static_cast<int32_t>(blockIdx.x);
  int32_t q_tile = static_cast<int32_t>(blockIdx.y);
#if defined(__gfx1151__)
  if constexpr (kGlobal && kKvBits == kStagedTq4) {
    // Group adjacent queries on the same KV head. Schedule long causal
    // spans first; leave a partial group in head-major order.
    if (n_q_heads == 48 && n_kv_heads == 8 && gridDim.x == 16 && gridDim.y >= 16) {
      const int32_t tiles = static_cast<int32_t>(gridDim.y);
      if (q_tile < (tiles & ~15)) {
        const int32_t group = q_tile & 15;
        q_tile = (q_tile & ~15) + q_grp;
        q_grp = group;
      }
      q_tile = tiles - 1 - q_tile;
    }
  }
#endif
  const int32_t gqa_sub = (n_q_heads > n_kv_heads * 3) ? (n_q_heads / (n_kv_heads * 3)) : 1;
  const int32_t kv_h = (gqa_sub == 1) ? q_grp : (q_grp / gqa_sub);
  const int32_t q_head_base = q_grp * 3;
  const int32_t wg_q = q_tile * 32;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;   // 0..11
  const int32_t lane = tid & 31;   // 0..31
  const float tq4_lut = (kKvBits == 4) ? tq_kv::dev_tq4_lut_init(lane) : 0.0f;
  const int32_t qt_g = wave >> 1;  // 0..5
  const int32_t dh = wave & 1;     // 0..1
  const int32_t g = qt_g >> 1;     // 0..2
  const int32_t qt = qt_g & 1;     // 0..1
  const int32_t h = q_head_base + g;
  if (wg_q >= span_rows || kv_h >= n_kv_heads || h >= n_q_heads || head_dim != 128) return;

  using half2 = kps::keel::gpu_compat::fp16_vec2_t;
  using half16 = kps::keel::gpu_compat::fp16_vec16_t;
  using float8 = kps::keel::gpu_compat::f32_vec8_t;

  struct alignas(16) RowSP64 {
    union {
      float s[64];
      kps::keel::gpu_compat::fp16_t p[64];
    };
    float m;
    float l;
    float exp_old;
    uint32_t pad_;  // 272 B -> 68 banks (0-conflict for 8-lane ds_read_b128)
  };

  using SRType = std::conditional_t<kF16Inline, kps::keel::gpu_compat::fp16_t, float>;
  constexpr bool kSwaSrw = (!kGlobal && kF16Inline);
  using SRWType = std::conditional_t<kSwaSrw, uint2, uint8_t>;
  // Total LDS = 16,384 + 16,384 + 26,112 + (3,072 or 6,144) (+ 3,104 sRW for SWA f16rb) <= 65,056 B.
#if defined(__CUDACC__)
  struct alignas(16) Gqa3K64DynSmem {
    kps::keel::gpu_compat::fp16_t sK[64][128];
    kps::keel::gpu_compat::fp16_t sVt[128][64];
    RowSP64 sSP[6][16];
    SRType sR[3][32][16];
    SRWType sRW[kSwaSrw ? 4 : 1][kSwaSrw ? 97 : 1];
  };
  extern __shared__ uint8_t gqa3_dyn_smem_raw[];
  auto& smem_blk = *reinterpret_cast<Gqa3K64DynSmem*>(gqa3_dyn_smem_raw);
  auto& sK = smem_blk.sK;
  auto& sVt = smem_blk.sVt;
  auto& sSP = smem_blk.sSP;
  auto& sR = smem_blk.sR;
  auto& sRW = smem_blk.sRW;
#else
  __shared__ alignas(16) kps::keel::gpu_compat::fp16_t sK[64][128];     // 16,384 B (XOR-swizzled)
  __shared__ alignas(16) kps::keel::gpu_compat::fp16_t sVt[128][64];    // 16,384 B (XOR-swizzled, 0-conflict)
  __shared__ RowSP64 sSP[6][16];                   // 26,112 B
  __shared__ alignas(16) SRType sR[3][32][16];     //  3,072 B (FP16) or 6,144 B (FP32)
  __shared__ SRWType sRW[kSwaSrw ? 4 : 1][kSwaSrw ? 97 : 1];  // 3,104 B (0-conflict half-warp reads)
#endif

  constexpr bool is_global = kGlobal;
  constexpr float kLog2E = 1.4426950408889634074f;
  const float scale_log2e = rsqrtf(128.0f) * kLog2E;

  const int32_t wg_rows = (span_rows - wg_q < 32) ? (span_rows - wg_q) : 32;
  const int32_t w_q = wg_q + qt * 16;
  const int32_t w_rows = (w_q < span_rows) ? (((span_rows - w_q) < 16) ? (span_rows - w_q) : 16) : 0;

  const AttentionRowDesc first_meta = rows[row_base + wg_q];
  const AttentionRowDesc last_meta = rows[row_base + wg_q + wg_rows - 1];
  const int32_t k_begin =
      is_global ? 0 : ((first_meta.pos - swa_window + 1 > 0) ? (first_meta.pos - swa_window + 1) : 0);
  const int32_t kb_start = k_begin & ~63;
  const int32_t k_limit = last_meta.pos + 1;
  const size_t pt_base =
      static_cast<size_t>(first_meta.slot) * static_cast<size_t>(max_pages_per_slot);

  const int32_t col = lane & 15;
  const int32_t half_wave = lane >> 4;
  const int32_t d_base = dh * 64;

#if defined(__CUDACC__)
  kps::keel::gpu_compat::AmpereFragA q_reg_amp[4]{};
  {
    const int32_t gid = lane >> 2;
    const int32_t t4 = (lane & 3) << 1;
    auto pack2_f16 = [](float a, float b) __attribute__((always_inline)) -> uint32_t {
      __half2 h2 = __halves2half2(__float2half(a), __float2half(b));
      uint32_t u;
      __builtin_memcpy(&u, &h2, 4);
      return u;
    };
    const float* qp0 = (gid < w_rows)
        ? (q_in + (static_cast<size_t>(row_base + w_q + gid) * static_cast<size_t>(n_q_heads) +
                   static_cast<size_t>(h)) * 128u + static_cast<size_t>(d_base))
        : nullptr;
    const float* qp1 = (gid + 8 < w_rows)
        ? (q_in + (static_cast<size_t>(row_base + w_q + gid + 8) * static_cast<size_t>(n_q_heads) +
                   static_cast<size_t>(h)) * 128u + static_cast<size_t>(d_base))
        : nullptr;
#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      const int32_t k0 = ks * 16 + t4;
      const int32_t k1 = k0 + 8;
      if (qp0) {
        const float2 a0 = *reinterpret_cast<const float2*>(qp0 + k0);
        const float2 a2 = *reinterpret_cast<const float2*>(qp0 + k1);
        q_reg_amp[ks].r0 = pack2_f16(a0.x, a0.y);
        q_reg_amp[ks].r2 = pack2_f16(a2.x, a2.y);
      }
      if (qp1) {
        const float2 a1 = *reinterpret_cast<const float2*>(qp1 + k0);
        const float2 a3 = *reinterpret_cast<const float2*>(qp1 + k1);
        q_reg_amp[ks].r1 = pack2_f16(a1.x, a1.y);
        q_reg_amp[ks].r3 = pack2_f16(a3.x, a3.y);
      }
    }
  }
#else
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
      q_reg[ks] = {static_cast<kps::keel::gpu_compat::fp16_t>(q0.x), static_cast<kps::keel::gpu_compat::fp16_t>(q0.y),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q0.z), static_cast<kps::keel::gpu_compat::fp16_t>(q0.w),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q1.x), static_cast<kps::keel::gpu_compat::fp16_t>(q1.y),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q1.z), static_cast<kps::keel::gpu_compat::fp16_t>(q1.w),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q2.x), static_cast<kps::keel::gpu_compat::fp16_t>(q2.y),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q2.z), static_cast<kps::keel::gpu_compat::fp16_t>(q2.w),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q3.x), static_cast<kps::keel::gpu_compat::fp16_t>(q3.y),
                   static_cast<kps::keel::gpu_compat::fp16_t>(q3.z), static_cast<kps::keel::gpu_compat::fp16_t>(q3.w)};
      __builtin_amdgcn_sched_barrier(0);
    }
  } else {
#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) q_reg[ks] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
  }
#endif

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

  const bool use_f16_rb = kF16Inline && (r_clipped != nullptr) && (rel_bias_w_f16 != nullptr);
  const bool inline_rel_bias =
      use_f16_rb || (rel_bias_preproj == nullptr && r_clipped != nullptr && rel_bias_w != nullptr);
  if (inline_rel_bias) {
    const int32_t g_r = tid >> 7;
    const int32_t rr = (tid >> 2) & 31;
    const int32_t rc = (tid & 3) << 2;
    float4 rv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int32_t h_r = q_head_base + g_r;
    if (rr < wg_rows && h_r < n_q_heads) {
      const int32_t r_abs = row_base + wg_q + rr;
      const size_t r_off = (static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                            static_cast<size_t>(h_r)) * 16u + static_cast<size_t>(rc);
      rv = *reinterpret_cast<const float4*>(r_clipped + r_off);
      rv.x *= kLog2E;
      rv.y *= kLog2E;
      rv.z *= kLog2E;
      rv.w *= kLog2E;
    }
    sR[g_r][rr][rc + 0] = static_cast<SRType>(rv.x);
    sR[g_r][rr][rc + 1] = static_cast<SRType>(rv.y);
    sR[g_r][rr][rc + 2] = static_cast<SRType>(rv.z);
    sR[g_r][rr][rc + 3] = static_cast<SRType>(rv.w);
  }

  float8 o_acc[4];
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) o_acc[db] = {0,0,0,0,0,0,0,0};
  __syncthreads();

  const int32_t w_first_qpos = (w_rows > 0) ? rows[row_base + w_q].pos : -1;
  const int32_t w_last_qpos = (w_rows > 0) ? (w_first_qpos + w_rows - 1) : -1;
  const bool contig_q = (last_meta.pos - first_meta.pos) == (wg_rows - 1);
  const bool swa_use_srw = kSwaSrw && use_f16_rb && (swa_window <= rel_extent) && contig_q;
  const int32_t w_first_kstart =
      (w_rows > 0) ? (is_global ? 0 : ((w_first_qpos - swa_window + 1 > 0)
                                           ? (w_first_qpos - swa_window + 1)
                                           : 0))
                   : 0;

  const bool fast_page_64 = (page_tokens == 64 && (is_global || (swa_ring_tokens % 64) == 0));
  const bool fast_swa_pow2 =
      (!is_global && page_tokens == 64 && swa_ring_tokens > 0 && (swa_ring_tokens & (swa_ring_tokens - 1)) == 0);
  const int32_t swa_mask = swa_ring_tokens - 1;

  auto resolve_page_off = [&](int32_t kb_cur, int32_t ki, int32_t c_u4) __attribute__((always_inline)) -> uint32_t {
    const int32_t kp = kb_cur + ki;
    if (kp < k_begin || kp >= k_limit) return 0xffffffffu;
    int32_t phys, within;
    if (is_global) {
      phys = page_table[pt_base + static_cast<size_t>(kp / page_tokens)];
      within = kp % page_tokens;
    } else if (fast_swa_pow2) {
      const int32_t eff = kp & swa_mask;
      phys = page_table[pt_base + static_cast<size_t>(eff >> 6)];
      within = eff & 63;
    } else {
      const int32_t eff = kp % swa_ring_tokens;
      phys = page_table[pt_base + static_cast<size_t>(eff / page_tokens)];
      within = eff % page_tokens;
    }
    if (phys < 0) return 0xffffffffu;
    if constexpr (kKvBits == 16) {
      return static_cast<uint32_t>(((static_cast<uint32_t>(phys) * static_cast<uint32_t>(page_tokens) +
               static_cast<uint32_t>(within)) * static_cast<uint32_t>(n_kv_heads) +
              static_cast<uint32_t>(kv_h)) * 128u + static_cast<uint32_t>(c_u4 << 3));
    } else {
      return static_cast<uint32_t>((static_cast<uint32_t>(phys) * static_cast<uint32_t>(page_tokens) +
               static_cast<uint32_t>(within)) * static_cast<uint32_t>(n_kv_heads) +
              static_cast<uint32_t>(kv_h));
    }
  };

  auto resolve_pair_offsets = [&](int32_t kb_cur, int32_t pair,
                                  uint32_t& off0, uint32_t& off1) __attribute__((always_inline)) {
    const int32_t ki0 = (pair >> 4) << 1;
    const int32_t ki1 = ki0 + 1;
    const int32_t c_u4 = pair & 15;
    if constexpr (kKvBits == kStagedTq4) {
      const uint32_t base = (kv_h * max_pages_per_slot + kb_cur + ki0) * 128u + c_u4 * 8u;
      off0 = kb_cur + ki0 < k_limit ? base : 0xffffffffu;
      off1 = kb_cur + ki1 < k_limit ? base + 128u : 0xffffffffu;
      return;
    }
    if (fast_page_64) {
      const int32_t eff_kb = is_global ? kb_cur : (fast_swa_pow2 ? (kb_cur & swa_mask) : (kb_cur % swa_ring_tokens));
      const int32_t phys = page_table[pt_base + static_cast<size_t>(eff_kb >> 6)];
      if (phys < 0) {
        off0 = 0xffffffffu;
        off1 = 0xffffffffu;
        return;
      }
      const int32_t kp0 = kb_cur + ki0;
      const int32_t kp1 = kb_cur + ki1;
      if constexpr (kKvBits == 16) {
        const uint32_t base_off = static_cast<uint32_t>(
            (static_cast<uint32_t>(phys) * 64u * static_cast<uint32_t>(n_kv_heads) +
             static_cast<uint32_t>(kv_h)) * 128u + static_cast<uint32_t>(c_u4 << 3));
        const uint32_t row_stride = static_cast<uint32_t>(n_kv_heads) * 128u;
        off0 = (kp0 >= k_begin && kp0 < k_limit) ? (base_off + static_cast<uint32_t>(ki0) * row_stride) : 0xffffffffu;
        off1 = (kp1 >= k_begin && kp1 < k_limit) ? (base_off + static_cast<uint32_t>(ki1) * row_stride) : 0xffffffffu;
      } else {
        const uint32_t base_h = static_cast<uint32_t>(
            static_cast<uint32_t>(phys) * 64u * static_cast<uint32_t>(n_kv_heads) +
            static_cast<uint32_t>(kv_h));
        const uint32_t head_stride = static_cast<uint32_t>(n_kv_heads);
        off0 = (kp0 >= k_begin && kp0 < k_limit) ? (base_h + static_cast<uint32_t>(ki0) * head_stride) : 0xffffffffu;
        off1 = (kp1 >= k_begin && kp1 < k_limit) ? (base_h + static_cast<uint32_t>(ki1) * head_stride) : 0xffffffffu;
      }
    } else {
      off0 = resolve_page_off(kb_cur, ki0, c_u4);
      off1 = resolve_page_off(kb_cur, ki1, c_u4);
    }
  };

  const int32_t elem_c_tid = (tid & 15) << 3;
  const int32_t elem_c_tid_b = ((tid + 384) & 15) << 3;
  auto load_pf_kv = [&](const uint16_t* pool, const uint16_t* scales, uint32_t o, int32_t elem_c)
      __attribute__((always_inline)) -> uint4 {
    if (o == 0xffffffffu) return make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kKvBits == 16 || kKvBits == kStagedTq4) {
      return *reinterpret_cast<const uint4*>(pool + o);
    } else {
      return attn_load_kv8_f16_lut<kKvBits>(pool, scales, o, elem_c, tq4_lut);
    }
  };

  uint4 k_pf0 = make_uint4(0u, 0u, 0u, 0u), k_pf1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 k_pf_b0 = make_uint4(0u, 0u, 0u, 0u), k_pf_b1 = make_uint4(0u, 0u, 0u, 0u);
  uint32_t g_o0 = 0xffffffffu, g_o1 = 0xffffffffu;
  uint32_t g_ob0 = 0xffffffffu, g_ob1 = 0xffffffffu;
  if (kb_start < k_limit) {
    resolve_pair_offsets(kb_start, tid, g_o0, g_o1);
    if constexpr (kGlobal) {
      k_pf0 = load_pf_kv(pool_k, scale_k, g_o0, elem_c_tid);
      k_pf1 = load_pf_kv(pool_k, scale_k, g_o1, elem_c_tid);
      if (tid < 128) {
        resolve_pair_offsets(kb_start, tid + 384, g_ob0, g_ob1);
        k_pf_b0 = load_pf_kv(pool_k, scale_k, g_ob0, elem_c_tid_b);
        k_pf_b1 = load_pf_kv(pool_k, scale_k, g_ob1, elem_c_tid_b);
      }
    } else {
      const uint4 k0 = load_pf_kv(pool_k, scale_k, g_o0, elem_c_tid);
      const uint4 k1 = load_pf_kv(pool_k, scale_k, g_o1, elem_c_tid);
      const int32_t ki0 = (tid >> 4) << 1;
      const int32_t c_u4 = tid & 15;
      *reinterpret_cast<uint4*>(&sK[ki0][gqa3_sk_u4_swiz(ki0, c_u4) << 3]) = k0;
      *reinterpret_cast<uint4*>(&sK[ki0 + 1][gqa3_sk_u4_swiz(ki0 + 1, c_u4) << 3]) = k1;
      if (tid < 128) {
        const int32_t p2 = tid + 384;
        resolve_pair_offsets(kb_start, p2, g_ob0, g_ob1);
        const uint4 kb0 = load_pf_kv(pool_k, scale_k, g_ob0, elem_c_tid_b);
        const uint4 kb1 = load_pf_kv(pool_k, scale_k, g_ob1, elem_c_tid_b);
        const int32_t ki0_b = (p2 >> 4) << 1;
        const int32_t c_u4_b = p2 & 15;
        *reinterpret_cast<uint4*>(&sK[ki0_b][gqa3_sk_u4_swiz(ki0_b, c_u4_b) << 3]) = kb0;
        *reinterpret_cast<uint4*>(&sK[ki0_b + 1][gqa3_sk_u4_swiz(ki0_b + 1, c_u4_b) << 3]) = kb1;
      }
    }
  }

  for (int32_t kb = kb_start; kb < k_limit; kb += 64) {
      const int32_t kn = (k_limit - kb < 64) ? (k_limit - kb) : 64;

      // Stage 64x128 K (pass 0: 384 threads; pass 1: tid < 128)
      if constexpr (kGlobal) {
        const int32_t ki0 = (tid >> 4) << 1;
        const int32_t c_u4 = tid & 15;
        *reinterpret_cast<uint4*>(&sK[ki0][gqa3_sk_u4_swiz(ki0, c_u4) << 3]) = k_pf0;
        *reinterpret_cast<uint4*>(&sK[ki0 + 1][gqa3_sk_u4_swiz(ki0 + 1, c_u4) << 3]) = k_pf1;
        if (tid < 128) {
          const int32_t p2 = tid + 384;
          const int32_t ki0_b = (p2 >> 4) << 1;
          const int32_t c_u4_b = p2 & 15;
          *reinterpret_cast<uint4*>(&sK[ki0_b][gqa3_sk_u4_swiz(ki0_b, c_u4_b) << 3]) = k_pf_b0;
          *reinterpret_cast<uint4*>(&sK[ki0_b + 1][gqa3_sk_u4_swiz(ki0_b + 1, c_u4_b) << 3]) = k_pf_b1;
        }
      }
      __syncthreads();  // Barrier 1: sK ready AND previous sVt & sSP.p dead!

      uint4 vlo_a = load_pf_kv(pool_v, scale_v, g_o0, elem_c_tid);
      uint4 vhi_a = load_pf_kv(pool_v, scale_v, g_o1, elem_c_tid);
      uint4 vlo_b = make_uint4(0u, 0u, 0u, 0u), vhi_b = make_uint4(0u, 0u, 0u, 0u);
      if (tid < 128) {
        vlo_b = load_pf_kv(pool_v, scale_v, g_ob0, elem_c_tid_b);
        vhi_b = load_pf_kv(pool_v, scale_v, g_ob1, elem_c_tid_b);
      }

      if constexpr (kSwaSrw) {
        if (swa_use_srw && tid < 96) {
          const int32_t d = (first_meta.pos - (kb + 63)) + tid;
          uint4 rw0 = make_uint4(0u, 0u, 0u, 0u), rw1 = make_uint4(0u, 0u, 0u, 0u);
          if (d >= 0 && d < rel_extent) {
            const uint16_t* wf = rel_bias_w_f16 + static_cast<size_t>(d) * 16u;
            rw0 = *reinterpret_cast<const uint4*>(wf + 0);
            rw1 = *reinterpret_cast<const uint4*>(wf + 8);
          }
          sRW[0][tid] = make_uint2(rw0.x, rw0.y);
          sRW[1][tid] = make_uint2(rw0.z, rw0.w);
          sRW[2][tid] = make_uint2(rw1.x, rw1.y);
          sRW[3][tid] = make_uint2(rw1.z, rw1.w);
        }
      }

      float8 c_frag0 = {0,0,0,0,0,0,0,0}, c_frag1 = {0,0,0,0,0,0,0,0};
      float8 c_frag2 = {0,0,0,0,0,0,0,0}, c_frag3 = {0,0,0,0,0,0,0,0};
      const bool warp_active = (w_rows > 0 && kb <= w_last_qpos && (kb + kn) > w_first_kstart);
      if (warp_active) {
#if defined(__CUDACC__)
        const int32_t gid = lane >> 2;
        const int32_t t4 = (lane & 3) << 1;
#pragma unroll
        for (int32_t ks = 0; ks < 4; ++ks) {
          const int32_t cu_lo = (dh * 4 + ks) << 1;
          const int32_t cu_hi = cu_lo + 1;
          auto load_bk = [&](int32_t k_base) __attribute__((always_inline))
              -> kps::keel::gpu_compat::AmpereFragB {
            const int32_t r0 = k_base + gid;
            const int32_t r1 = r0 + 8;
            return {
                *reinterpret_cast<const uint32_t*>(&sK[r0][(gqa3_sk_u4_swiz(r0, cu_lo) << 3) + t4]),
                *reinterpret_cast<const uint32_t*>(&sK[r0][(gqa3_sk_u4_swiz(r0, cu_hi) << 3) + t4]),
                *reinterpret_cast<const uint32_t*>(&sK[r1][(gqa3_sk_u4_swiz(r1, cu_lo) << 3) + t4]),
                *reinterpret_cast<const uint32_t*>(&sK[r1][(gqa3_sk_u4_swiz(r1, cu_hi) << 3) + t4]),
            };
          };
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<false>(q_reg_amp[ks], load_bk(0), c_frag0);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<false>(q_reg_amp[ks], load_bk(16), c_frag1);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<false>(q_reg_amp[ks], load_bk(32), c_frag2);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<false>(q_reg_amp[ks], load_bk(48), c_frag3);
        }
        c_frag0 = kps::keel::gpu_compat::ampere_c_to_rdna35(c_frag0, lane);
        c_frag1 = kps::keel::gpu_compat::ampere_c_to_rdna35(c_frag1, lane);
        c_frag2 = kps::keel::gpu_compat::ampere_c_to_rdna35(c_frag2, lane);
        c_frag3 = kps::keel::gpu_compat::ampere_c_to_rdna35(c_frag3, lane);
#else
#pragma unroll
        for (int32_t ks = 0; ks < 4; ++ks) {
          const int32_t cu_lo = (dh * 4 + ks) << 1;
          const int32_t cu_hi = cu_lo + 1;
          half16 b_frag;
          auto load_b = [&](int32_t row_k) __attribute__((always_inline)) {
            const uint4 blo = *reinterpret_cast<const uint4*>(&sK[row_k][gqa3_sk_u4_swiz(row_k, cu_lo) << 3]);
            const uint4 bhi = *reinterpret_cast<const uint4*>(&sK[row_k][gqa3_sk_u4_swiz(row_k, cu_hi) << 3]);
            __builtin_memcpy(&b_frag, &blo, 16);
            __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &bhi, 16);
          };
          load_b(col);
          c_frag0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ks], b_frag, c_frag0);
          load_b(16 + col);
          c_frag1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ks], b_frag, c_frag1);
          load_b(32 + col);
          c_frag2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ks], b_frag, c_frag2);
          load_b(48 + col);
          c_frag3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[ks], b_frag, c_frag3);
          __builtin_amdgcn_sched_barrier(0);
        }
#endif

        if (dh == 0) {
#pragma unroll
          for (int32_t i = 4; i < 8; ++i) {
            const int32_t r_local = i * 2 + half_wave;
            sSP[qt_g][r_local].s[0 + col] = c_frag0[i];
            sSP[qt_g][r_local].s[16 + col] = c_frag1[i];
            sSP[qt_g][r_local].s[32 + col] = c_frag2[i];
            sSP[qt_g][r_local].s[48 + col] = c_frag3[i];
          }
        } else {
#pragma unroll
          for (int32_t i = 0; i < 4; ++i) {
            const int32_t r_local = i * 2 + half_wave;
            sSP[qt_g][r_local].s[0 + col] = c_frag0[i];
            sSP[qt_g][r_local].s[16 + col] = c_frag1[i];
            sSP[qt_g][r_local].s[32 + col] = c_frag2[i];
            sSP[qt_g][r_local].s[48 + col] = c_frag3[i];
          }
        }
      }
      __syncthreads();  // Barrier 2: sSP cross-half scores ready AND sK dead!

      if (warp_active) {
        int32_t hw_sm = half_wave;
        int32_t col_sm = col;
#if defined(__HIPCC__)
        __asm__ volatile("" : "+v"(hw_sm), "+v"(col_sm));
#endif
        const bool far_unmasked_global =
            kGlobal && (kn == 64) && !clamp_far_rel_bias &&
            (kb + 63 <= w_first_qpos) && ((w_first_qpos - (kb + 63)) >= rel_extent);
        const bool mid_unmasked_swa =
            swa_use_srw && (kn == 64) && (w_rows == 16) &&
            (kb + 63 <= w_first_qpos) && (kb >= (w_last_qpos - swa_window + 1));
        auto run_softmax_row = [&](auto idx_tag) __attribute__((always_inline)) {
          constexpr int32_t i = decltype(idx_tag)::value;
          const int32_t r_local = i * 2 + hw_sm;
          float s0 = -INFINITY, s1 = -INFINITY, s2 = -INFINITY, s3 = -INFINITY;
          bool v0 = false, v1 = false, v2 = false, v3 = false;
          if (far_unmasked_global) {
            if (r_local < w_rows) {
              v0 = v1 = v2 = v3 = true;
              s0 = (c_frag0[i] + sSP[qt_g][r_local].s[0 + col_sm]) * scale_log2e;
              s1 = (c_frag1[i] + sSP[qt_g][r_local].s[16 + col_sm]) * scale_log2e;
              s2 = (c_frag2[i] + sSP[qt_g][r_local].s[32 + col_sm]) * scale_log2e;
              s3 = (c_frag3[i] + sSP[qt_g][r_local].s[48 + col_sm]) * scale_log2e;
            }
          } else if (mid_unmasked_swa) {
            v0 = v1 = v2 = v3 = true;
            const SRType* sr_row = &sR[g][qt * 16 + r_local][0];
            const uint4 sr0_h = *reinterpret_cast<const uint4*>(sr_row + 0);
            const uint4 sr1_h = *reinterpret_cast<const uint4*>(sr_row + 8);
            auto eval_unmasked_swa = [&](int32_t k_off, float cf_val) __attribute__((always_inline)) -> float {
              const int32_t k_local = k_off + col_sm;
              const float dot = cf_val + sSP[qt_g][r_local].s[k_local];
              auto fdot = [](uint32_t a, uint32_t b, float acc) __attribute__((always_inline)) -> float {
                half2 ha, hb;
                __builtin_memcpy(&ha, &a, 4);
                __builtin_memcpy(&hb, &b, 4);
                return __builtin_amdgcn_fdot2(ha, hb, acc, false);
              };
              float rb = 0.0f;
              if constexpr (kSwaSrw) {
                const int32_t s_idx = (qt * 16 + r_local + 63 - k_off) - col_sm;
                const uint2 p0 = sRW[0][s_idx];
                rb = fdot(sr0_h.x, p0.x, rb);
                rb = fdot(sr0_h.y, p0.y, rb);
                const uint2 p1 = sRW[1][s_idx];
                rb = fdot(sr0_h.z, p1.x, rb);
                rb = fdot(sr0_h.w, p1.y, rb);
                const uint2 p2 = sRW[2][s_idx];
                rb = fdot(sr1_h.x, p2.x, rb);
                rb = fdot(sr1_h.y, p2.y, rb);
                const uint2 p3 = sRW[3][s_idx];
                rb = fdot(sr1_h.z, p3.x, rb);
                rb = fdot(sr1_h.w, p3.y, rb);
              }
              return fmaf(dot, scale_log2e, rb);
            };
            s0 = eval_unmasked_swa(0, c_frag0[i]);
            __builtin_amdgcn_sched_barrier(0);
            s1 = eval_unmasked_swa(16, c_frag1[i]);
            __builtin_amdgcn_sched_barrier(0);
            s2 = eval_unmasked_swa(32, c_frag2[i]);
            __builtin_amdgcn_sched_barrier(0);
            s3 = eval_unmasked_swa(48, c_frag3[i]);
          } else {
            const int32_t qpos = w_first_qpos + r_local;
            const int32_t qkstart = kGlobal ? 0 : ((qpos - swa_window + 1 > 0) ? (qpos - swa_window + 1) : 0);
            const int32_t row_abs = row_base + w_q + r_local;
            const SRType* sr_row = &sR[g][qt * 16 + r_local][0];
            uint4 sr0_h = make_uint4(0u, 0u, 0u, 0u), sr1_h = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (kF16Inline) {
              sr0_h = *reinterpret_cast<const uint4*>(sr_row + 0);
              sr1_h = *reinterpret_cast<const uint4*>(sr_row + 8);
            }
            auto eval_key = [&](int32_t k_off, float cf_val) __attribute__((always_inline)) -> float {
              const int32_t k_local = k_off + col_sm;
              const int32_t kp = kb + k_local;
              if (!(r_local < w_rows && k_local < kn && kp >= qkstart && kp <= qpos)) return -INFINITY;
              const float dot = cf_val + sSP[qt_g][r_local].s[k_local];
              float rb = 0.0f;
              if constexpr (kF16Inline) {
                if (use_f16_rb) {
                  const int32_t dist = qpos - kp;
                  if (dist >= 0 && (clamp_far_rel_bias || dist < rel_extent)) {
                    const int32_t d_idx = (dist < rel_extent) ? dist : (rel_extent - 1);
                    const uint16_t* wf = rel_bias_w_f16 + static_cast<size_t>(d_idx) * 16u;
                    const uint4 rw0 = *reinterpret_cast<const uint4*>(wf + 0);
                    const uint4 rw1 = *reinterpret_cast<const uint4*>(wf + 8);
                    auto fdot = [](uint32_t a, uint32_t b, float acc) __attribute__((always_inline)) -> float {
                      half2 ha, hb;
                      __builtin_memcpy(&ha, &a, 4);
                      __builtin_memcpy(&hb, &b, 4);
                      return __builtin_amdgcn_fdot2(ha, hb, acc, false);
                    };
                    rb = fdot(sr0_h.x, rw0.x, rb);
                    rb = fdot(sr0_h.y, rw0.y, rb);
                    rb = fdot(sr0_h.z, rw0.z, rb);
                    rb = fdot(sr0_h.w, rw0.w, rb);
                    rb = fdot(sr1_h.x, rw1.x, rb);
                    rb = fdot(sr1_h.y, rw1.y, rb);
                    rb = fdot(sr1_h.z, rw1.z, rb);
                    rb = fdot(sr1_h.w, rw1.w, rb);
                  }
                }
              } else if (inline_rel_bias) {
                const int32_t dist = qpos - kp;
                if (dist >= 0 && (clamp_far_rel_bias || dist < rel_extent)) {
                  const int32_t d_idx = (dist < rel_extent) ? dist : (rel_extent - 1);
                  const float* wd = rel_bias_w + static_cast<size_t>(d_idx) * 16u;
#pragma unroll
                  for (int32_t c4 = 0; c4 < 16; c4 += 4) {
                    const float4 sr = *reinterpret_cast<const float4*>(sr_row + c4);
                    const float4 wv = *reinterpret_cast<const float4*>(wd + c4);
                    rb = fmaf(sr.x, wv.x, fmaf(sr.y, wv.y, fmaf(sr.z, wv.z, fmaf(sr.w, wv.w, rb))));
                  }
                }
              } else {
                rb = dev_eval_rel_bias(row_abs, h, n_q_heads, qpos - kp, 0, rel_extent, clamp_far_rel_bias, rel_bias_preproj, nullptr, nullptr) * kLog2E;
              }
              return fmaf(dot, scale_log2e, rb);
            };
            s0 = eval_key(0, c_frag0[i]);
            v0 = isfinite(s0);
            __builtin_amdgcn_sched_barrier(0);
            s1 = eval_key(16, c_frag1[i]);
            v1 = isfinite(s1);
            __builtin_amdgcn_sched_barrier(0);
            s2 = eval_key(32, c_frag2[i]);
            v2 = isfinite(s2);
            __builtin_amdgcn_sched_barrier(0);
            s3 = eval_key(48, c_frag3[i]);
            v3 = isfinite(s3);
          }
          float tmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
          tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16));
          tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
          tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16));
          tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));

          float m_old = sSP[qt_g][r_local].m;
          float l_old = sSP[qt_g][r_local].l;
          float exp_old = 1.0f;
          if (tmax > m_old) {
            exp_old = isfinite(m_old) ? __builtin_amdgcn_exp2f(m_old - tmax) : 0.0f;
            l_old *= exp_old;
#if !defined(__CUDACC__)
#pragma unroll
            for (int32_t db = 0; db < 4; ++db) o_acc[db][i] *= exp_old;
#endif
            m_old = tmax;
          }
          const float p0 = (v0 && isfinite(m_old)) ? __builtin_amdgcn_exp2f(s0 - m_old) : 0.0f;
          const float p1 = (v1 && isfinite(m_old)) ? __builtin_amdgcn_exp2f(s1 - m_old) : 0.0f;
          const float p2 = (v2 && isfinite(m_old)) ? __builtin_amdgcn_exp2f(s2 - m_old) : 0.0f;
          const float p3 = (v3 && isfinite(m_old)) ? __builtin_amdgcn_exp2f(s3 - m_old) : 0.0f;
          float tsum = (p0 + p1) + (p2 + p3);
          tsum += __shfl_xor(tsum, 8, 16);
          tsum += __shfl_xor(tsum, 4, 16);
          tsum += __shfl_xor(tsum, 2, 16);
          tsum += __shfl_xor(tsum, 1, 16);
          if (col_sm == 0) {
            sSP[qt_g][r_local].m = m_old;
            sSP[qt_g][r_local].l = l_old + tsum;
            sSP[qt_g][r_local].exp_old = exp_old;
          }
          sSP[qt_g][r_local].p[0 + col_sm] = static_cast<kps::keel::gpu_compat::fp16_t>(p0);
          sSP[qt_g][r_local].p[16 + col_sm] = static_cast<kps::keel::gpu_compat::fp16_t>(p1);
          sSP[qt_g][r_local].p[32 + col_sm] = static_cast<kps::keel::gpu_compat::fp16_t>(p2);
          sSP[qt_g][r_local].p[48 + col_sm] = static_cast<kps::keel::gpu_compat::fp16_t>(p3);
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

      // Store 64x128 V transposed into 0-conflict XOR-swizzled sVt[128][64]
      {
        auto pack_lo = [](uint32_t a, uint32_t b) __attribute__((always_inline)) -> uint32_t {
          return (a & 0xFFFFu) | ((b & 0xFFFFu) << 16);
        };
        auto pack_hi = [](uint32_t a, uint32_t b) __attribute__((always_inline)) -> uint32_t {
          return (a >> 16) | (b & 0xFFFF0000u);
        };
        auto write_v_pair = [&](int32_t pair, const uint4& vlo, const uint4& vhi) __attribute__((always_inline)) {
          const int32_t ki0 = (pair >> 4) << 1;
          const int32_t kv_c = (pair & 15) << 3;
          const int32_t ku4 = ki0 >> 3;
          const int32_t k_sub = ki0 & 6;
          *reinterpret_cast<uint32_t*>(&sVt[kv_c + 0][(gqa3_svt64_u4_swiz(kv_c + 0, ku4) << 3) + k_sub]) = pack_lo(vlo.x, vhi.x);
          *reinterpret_cast<uint32_t*>(&sVt[kv_c + 1][(gqa3_svt64_u4_swiz(kv_c + 1, ku4) << 3) + k_sub]) = pack_hi(vlo.x, vhi.x);
          *reinterpret_cast<uint32_t*>(&sVt[kv_c + 2][(gqa3_svt64_u4_swiz(kv_c + 2, ku4) << 3) + k_sub]) = pack_lo(vlo.y, vhi.y);
          *reinterpret_cast<uint32_t*>(&sVt[kv_c + 3][(gqa3_svt64_u4_swiz(kv_c + 3, ku4) << 3) + k_sub]) = pack_hi(vlo.y, vhi.y);
          *reinterpret_cast<uint32_t*>(&sVt[kv_c + 4][(gqa3_svt64_u4_swiz(kv_c + 4, ku4) << 3) + k_sub]) = pack_lo(vlo.z, vhi.z);
          *reinterpret_cast<uint32_t*>(&sVt[kv_c + 5][(gqa3_svt64_u4_swiz(kv_c + 5, ku4) << 3) + k_sub]) = pack_hi(vlo.z, vhi.z);
          *reinterpret_cast<uint32_t*>(&sVt[kv_c + 6][(gqa3_svt64_u4_swiz(kv_c + 6, ku4) << 3) + k_sub]) = pack_lo(vlo.w, vhi.w);
          *reinterpret_cast<uint32_t*>(&sVt[kv_c + 7][(gqa3_svt64_u4_swiz(kv_c + 7, ku4) << 3) + k_sub]) = pack_hi(vlo.w, vhi.w);
        };
        write_v_pair(tid, vlo_a, vhi_a);
        if (tid < 128) {
          write_v_pair(tid + 384, vlo_b, vhi_b);
        }
      }
      __syncthreads();  // Barrier 3: sSP.p, sSP.exp_old, and sVt ready!

      uint4 swa_kn0 = make_uint4(0u, 0u, 0u, 0u), swa_kn1 = make_uint4(0u, 0u, 0u, 0u);
      uint4 swa_kn_b0 = make_uint4(0u, 0u, 0u, 0u), swa_kn_b1 = make_uint4(0u, 0u, 0u, 0u);
      {
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (kGlobal) {
          k_pf0 = make_uint4(0u, 0u, 0u, 0u);
          k_pf1 = make_uint4(0u, 0u, 0u, 0u);
          k_pf_b0 = make_uint4(0u, 0u, 0u, 0u);
          k_pf_b1 = make_uint4(0u, 0u, 0u, 0u);
        }
        g_o0 = 0xffffffffu; g_o1 = 0xffffffffu;
        g_ob0 = 0xffffffffu; g_ob1 = 0xffffffffu;
        const int32_t kb_next = kb + 64;
        if (kb_next < k_limit) {
          resolve_pair_offsets(kb_next, tid, g_o0, g_o1);
          if constexpr (kGlobal) {
            k_pf0 = load_pf_kv(pool_k, scale_k, g_o0, elem_c_tid);
            k_pf1 = load_pf_kv(pool_k, scale_k, g_o1, elem_c_tid);
            if (tid < 128) {
              resolve_pair_offsets(kb_next, tid + 384, g_ob0, g_ob1);
              k_pf_b0 = load_pf_kv(pool_k, scale_k, g_ob0, elem_c_tid_b);
              k_pf_b1 = load_pf_kv(pool_k, scale_k, g_ob1, elem_c_tid_b);
            }
          } else {
            swa_kn0 = load_pf_kv(pool_k, scale_k, g_o0, elem_c_tid);
            swa_kn1 = load_pf_kv(pool_k, scale_k, g_o1, elem_c_tid);
            if (tid < 128) {
              resolve_pair_offsets(kb_next, tid + 384, g_ob0, g_ob1);
              swa_kn_b0 = load_pf_kv(pool_k, scale_k, g_ob0, elem_c_tid_b);
              swa_kn_b1 = load_pf_kv(pool_k, scale_k, g_ob1, elem_c_tid_b);
            }
          }
        }
      }

      if (warp_active) {
#if defined(__CUDACC__)
        const int32_t gid = lane >> 2;
        const int32_t t4 = (lane & 3) << 1;
        const float eo0 = sSP[qt_g][gid].exp_old;
        const float eo1 = sSP[qt_g][gid + 8].exp_old;
        if (eo0 != 1.0f) {
#pragma unroll
          for (int32_t db = 0; db < 4; ++db) {
            o_acc[db].v[0] *= eo0;
            o_acc[db].v[1] *= eo0;
            o_acc[db].v[4] *= eo0;
            o_acc[db].v[5] *= eo0;
          }
        }
        if (eo1 != 1.0f) {
#pragma unroll
          for (int32_t db = 0; db < 4; ++db) {
            o_acc[db].v[2] *= eo1;
            o_acc[db].v[3] *= eo1;
            o_acc[db].v[6] *= eo1;
            o_acc[db].v[7] *= eo1;
          }
        }
        auto run_pv_sub = [&](int32_t k_sub) __attribute__((always_inline)) {
          const int32_t p_base = k_sub * 16 + t4;
          const int32_t ku_base = k_sub * 2;
          const kps::keel::gpu_compat::AmpereFragA p_amp{
              *reinterpret_cast<const uint32_t*>(&sSP[qt_g][gid].p[p_base]),
              *reinterpret_cast<const uint32_t*>(&sSP[qt_g][gid + 8].p[p_base]),
              *reinterpret_cast<const uint32_t*>(&sSP[qt_g][gid].p[p_base + 8]),
              *reinterpret_cast<const uint32_t*>(&sSP[qt_g][gid + 8].p[p_base + 8]),
          };
#pragma unroll
          for (int32_t db = 0; db < 4; ++db) {
            const int32_t d0 = d_base + db * 16 + gid;
            const int32_t d1 = d0 + 8;
            const kps::keel::gpu_compat::AmpereFragB v_amp{
                *reinterpret_cast<const uint32_t*>(&sVt[d0][(gqa3_svt64_u4_swiz(d0, ku_base) << 3) + t4]),
                *reinterpret_cast<const uint32_t*>(&sVt[d0][(gqa3_svt64_u4_swiz(d0, ku_base + 1) << 3) + t4]),
                *reinterpret_cast<const uint32_t*>(&sVt[d1][(gqa3_svt64_u4_swiz(d1, ku_base) << 3) + t4]),
                *reinterpret_cast<const uint32_t*>(&sVt[d1][(gqa3_svt64_u4_swiz(d1, ku_base + 1) << 3) + t4]),
            };
            kps::keel::gpu_compat::ampere_mma_16x16x16_acc<false>(p_amp, v_amp, o_acc[db]);
          }
        };
#else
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
            const uint4 vlo = *reinterpret_cast<const uint4*>(&sVt[d_col][gqa3_svt64_u4_swiz(d_col, ku_base) << 3]);
            const uint4 vhi = *reinterpret_cast<const uint4*>(&sVt[d_col][gqa3_svt64_u4_swiz(d_col, ku_base + 1) << 3]);
            __builtin_memcpy(&v_frag, &vlo, 16);
            __builtin_memcpy(reinterpret_cast<char*>(&v_frag) + 16, &vhi, 16);
            o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[db]);
          }
          __builtin_amdgcn_sched_barrier(0);
        };
#endif
        run_pv_sub(0);
        if (kn > 16) run_pv_sub(1);
        if (kn > 32) run_pv_sub(2);
        if (kn > 48) run_pv_sub(3);
      }
      if constexpr (!kGlobal) {
        if (kb + 64 < k_limit) {
          const int32_t ki0 = (tid >> 4) << 1;
          const int32_t c_u4 = tid & 15;
          *reinterpret_cast<uint4*>(&sK[ki0][gqa3_sk_u4_swiz(ki0, c_u4) << 3]) = swa_kn0;
          *reinterpret_cast<uint4*>(&sK[ki0 + 1][gqa3_sk_u4_swiz(ki0 + 1, c_u4) << 3]) = swa_kn1;
          if (tid < 128) {
            const int32_t p2 = tid + 384;
            const int32_t ki0_b = (p2 >> 4) << 1;
            const int32_t c_u4_b = p2 & 15;
            *reinterpret_cast<uint4*>(&sK[ki0_b][gqa3_sk_u4_swiz(ki0_b, c_u4_b) << 3]) = swa_kn_b0;
            *reinterpret_cast<uint4*>(&sK[ki0_b + 1][gqa3_sk_u4_swiz(ki0_b + 1, c_u4_b) << 3]) = swa_kn_b1;
          }
        }
      }
  }

  if constexpr (kKvBits != 16) {
    // Fused Wave32 inverse FWHT + sigmoid(gate) + vectorized BF16/FP32 store
    // reusing dead sK (16,384 B = 32 x 128 floats; 4 passes x 24 rows = 12,288 B).
    float* sO = reinterpret_cast<float*>(&sK[0][0]);
    const int32_t d4 = lane << 2;
    for (int32_t pass = 0; pass < 4; ++pass) {
      __syncthreads();
      if (w_rows > 0) {
#if defined(__CUDACC__)
        const int32_t gid = lane >> 2;
        const int32_t t4 = (lane & 3) << 1;
        const bool hi_rows = (pass >= 2);
        const int32_t target_half = pass & 1;
        if ((gid >> 2) == target_half) {
          const int32_t r_in_4 = gid & 3;
          const int32_t r_local = (hi_rows ? 8 : 0) + gid;
          if (r_local < w_rows) {
            const float lv = sSP[qt_g][r_local].l;
            const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
            const int32_t slot = (qt_g << 2) + r_in_4;
            const int32_t i0 = hi_rows ? 2 : 0;
#pragma unroll
            for (int32_t db = 0; db < 4; ++db) {
              const int32_t d0 = d_base + (db << 4) + t4;
              sO[slot * 128 + d0 + 0] = o_acc[db].v[i0 + 0] * inv_l;
              sO[slot * 128 + d0 + 1] = o_acc[db].v[i0 + 1] * inv_l;
              sO[slot * 128 + d0 + 8] = o_acc[db].v[i0 + 4] * inv_l;
              sO[slot * 128 + d0 + 9] = o_acc[db].v[i0 + 5] * inv_l;
            }
          }
        }
#else
#pragma unroll
        for (int32_t sub = 0; sub < 2; ++sub) {
          const int32_t i = (pass << 1) + sub;
          const int32_t r_in_4 = (sub << 1) + half_wave;
          const int32_t r_local = (pass << 2) + r_in_4;
          if (r_local < w_rows) {
            const float lv = sSP[qt_g][r_local].l;
            const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
            const int32_t slot = (qt_g << 2) + r_in_4;
#pragma unroll
            for (int32_t db = 0; db < 4; ++db) {
              const int32_t d = d_base + (db << 4) + col;
              sO[slot * 128 + d] = o_acc[db][i] * inv_l;
            }
          }
        }
#endif
      }
      __syncthreads();
#pragma unroll
      for (int32_t s = 0; s < 2; ++s) {
        const int32_t slot = (wave << 1) + s;
        const int32_t r_qt_g = slot >> 2;
        const int32_t r_g = r_qt_g >> 1;
        const int32_t r_qt = r_qt_g & 1;
        const int32_t r_local = (pass << 2) + (slot & 3);
        const int32_t r_row = wg_q + (r_qt << 4) + r_local;
        const int32_t r_h = q_head_base + r_g;
        if (r_row < span_rows && r_h < n_q_heads) {
          float4 v = *reinterpret_cast<const float4*>(sO + slot * 128 + d4);
          tq_kv::dev_fwht128_wave32_contig(v, lane, /*inverse=*/true);
          const size_t qh_off = (static_cast<size_t>(row_base + r_row) *
                                     static_cast<size_t>(n_q_heads) +
                                 static_cast<size_t>(r_h)) * 128u;
          if (gate_in) {
            const float4 g4 = *reinterpret_cast<const float4*>(
                gate_in + qh_off + static_cast<size_t>(d4));
            v.x *= attn_sigmoid_f32(g4.x);
            v.y *= attn_sigmoid_f32(g4.y);
            v.z *= attn_sigmoid_f32(g4.z);
            v.w *= attn_sigmoid_f32(g4.w);
          }
          if (out_bf16) {
            auto f2b = [](float x) __attribute__((always_inline)) -> uint16_t {
              const uint32_t u = __float_as_uint(x);
              const uint32_t r = ((u & 0x7fffffffu) > 0x7f800000u)
                                     ? ((u >> 16u) | 0x0040u)
                                     : ((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
              return static_cast<uint16_t>(r);
            };
            uint16_t b4[4] = {f2b(v.x), f2b(v.y), f2b(v.z), f2b(v.w)};
            uint2 bu;
            __builtin_memcpy(&bu, b4, 8);
            *reinterpret_cast<uint2*>(out_bf16 + qh_off + static_cast<size_t>(d4)) = bu;
          } else {
            *reinterpret_cast<float4*>(out + qh_off + static_cast<size_t>(d4)) = v;
          }
        }
      }
    }
  } else if (w_rows > 0) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
#if defined(__CUDACC__)
      const int32_t r_local = kps::keel::gpu_compat::ampere_d_row_off(lane, i);
      const int32_t col_o = kps::keel::gpu_compat::ampere_d_col_off(lane, i);
#else
      const int32_t r_local = i * 2 + half_wave;
      const int32_t col_o = col;
#endif
      if (r_local < w_rows) {
        const int32_t r_abs = row_base + w_q + r_local;
        const size_t qh_off = (static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) +
                               static_cast<size_t>(h)) * 128u;
        const float lv = sSP[qt_g][r_local].l;
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
#pragma unroll
        for (int32_t db = 0; db < 4; ++db) {
          const int32_t d = d_base + db * 16 + col_o;
          float val = o_acc[db][i] * inv_l;
          if (gate_in) val *= attn_sigmoid_f32(gate_in[qh_off + static_cast<size_t>(d)]);
          if (out_bf16) {
            const uint32_t u = __float_as_uint(val);
            const uint32_t r = ((u & 0x7fffffffu) > 0x7f800000u)
                                   ? ((u >> 16u) | 0x0040u)
                                   : ((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
            out_bf16[qh_off + static_cast<size_t>(d)] = static_cast<uint16_t>(r);
          } else {
            out[qh_off + static_cast<size_t>(d)] = val;
          }
        }
      }
    }
  }
}

__global__ void __launch_bounds__(384) __attribute__((amdgpu_waves_per_eu(6, 6)))
k_flash_attn_prefill_gqa3_q32_k64_global_f16(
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
    const float* __restrict__ r_clipped = nullptr,
    const float* __restrict__ rel_bias_w = nullptr,
    uint16_t* __restrict__ out_bf16 = nullptr) {
  gqa3_q32_k64_dsplit_impl<true>(
      rows, row_base, span_rows, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, sink_logits, gate_in, out, n_q_heads, n_kv_heads, head_dim,
      page_tokens, swa_window, swa_ring_tokens, rel_extent, clamp_far_rel_bias,
      r_clipped, rel_bias_w, out_bf16);
}

template <int32_t kKvBits>
__global__ void __launch_bounds__(384) __attribute__((amdgpu_waves_per_eu(6, 6)))
k_flash_attn_prefill_gqa3_q32_k64_global_tq(
    const AttentionRowDesc* __restrict__ rows,
    int32_t row_base,
    int32_t span_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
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
    const float* __restrict__ r_clipped = nullptr,
    const float* __restrict__ rel_bias_w = nullptr,
    uint16_t* __restrict__ out_bf16 = nullptr) {
  gqa3_q32_k64_dsplit_impl<true, false, kKvBits>(
      rows, row_base, span_rows, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, sink_logits, gate_in, out, n_q_heads, n_kv_heads, head_dim,
      page_tokens, swa_window, swa_ring_tokens, rel_extent, clamp_far_rel_bias,
      r_clipped, rel_bias_w, out_bf16, nullptr, scale_k, scale_v);
}

__global__ void __launch_bounds__(384) __attribute__((amdgpu_waves_per_eu(6, 6)))
k_flash_attn_prefill_gqa3_q32_k64_swa_f16(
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
    const float* __restrict__ r_clipped = nullptr,
    const float* __restrict__ rel_bias_w = nullptr,
    uint16_t* __restrict__ out_bf16 = nullptr) {
  gqa3_q32_k64_dsplit_impl<false, false>(
      rows, row_base, span_rows, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, sink_logits, gate_in, out, n_q_heads, n_kv_heads, head_dim,
      page_tokens, swa_window, swa_ring_tokens, rel_extent, clamp_far_rel_bias,
      r_clipped, rel_bias_w, out_bf16);
}

__global__ void __launch_bounds__(384) __attribute__((amdgpu_waves_per_eu(6, 6)))
k_flash_attn_prefill_gqa3_q32_k64_swa_f16rb_f16(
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
  gqa3_q32_k64_dsplit_impl<false, true>(
      rows, row_base, span_rows, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, sink_logits, gate_in, out, n_q_heads, n_kv_heads, head_dim,
      page_tokens, swa_window, swa_ring_tokens, rel_extent, clamp_far_rel_bias,
      r_clipped, rel_bias_w, out_bf16, rel_bias_w_f16);
}

__global__ void __launch_bounds__(384) __attribute__((amdgpu_waves_per_eu(6, 6)))
k_flash_attn_prefill_gqa3_q32_k64_global_f16rb_f16(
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
  gqa3_q32_k64_dsplit_impl<true, true>(
      rows, row_base, span_rows, q_in, page_table, max_pages_per_slot, pool_k, pool_v,
      rel_bias_preproj, sink_logits, gate_in, out, n_q_heads, n_kv_heads, head_dim,
      page_tokens, swa_window, swa_ring_tokens, rel_extent, clamp_far_rel_bias,
      r_clipped, rel_bias_w, out_bf16, rel_bias_w_f16);
}

// ---------------------------------------------------------------------------
// SoloSpec Bidirectional-Block Draft & Tree-Ancestry Verify Attention Kernel
// Zero-spill Wave32 (0 B LDS, 0 barriers), supports FP16 SWA, FP16 Global,
// TQ4 Global, and TQ8 Global via kKvBits in {16, 4, 8}.
//
// Shared implementation parameterized by kGqaGroup in {1, 3, 6}:
//   - kGqaGroup == 1: Grid (n_q_heads, n_rows, num_splits), Block 32
//     (`k_flash_attn_solospec_split_part_wave32<kKvBits>`)
//   - kGqaGroup in {3, 6}: Grid (n_kv_heads, n_rows, num_splits), Block 32
//     (`k_flash_attn_solospec_gqa_split_part_wave32<kKvBits, kGqaGroup>`)
//     Loads and dequantizes each K/V token (FP16 or TQ4/TQ8) ONCE into registers
//     and reuses it across all kGqaGroup Q heads sharing that KV head (3x-6x less
//     KV DRAM traffic & dequant work on every SoloSpec draft & verify pass!).
// Both feed directly into k_flash_attn_global_split_reduce[_tq]_wave32_f32!
// ---------------------------------------------------------------------------
template <int32_t kKvBits, int32_t kGqaGroup>
__device__ __forceinline__ void solospec_split_part_wave32_impl(
    const SoloSpecAttnRowDesc* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) noexcept {
  static_assert(kGqaGroup == 1 || kGqaGroup == 3 || kGqaGroup == 6,
                "kGqaGroup must be 1, 3, or 6");
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const float tq4_lut = (kKvBits == 4) ? tq_kv::dev_tq4_lut_init(lane) : 0.0f;
  if (row >= n_rows || sp >= num_splits || lane >= 32) return;

  int32_t kv_h = 0;
  int32_t h0 = 0;
  if constexpr (kGqaGroup == 1) {
    h0 = static_cast<int32_t>(blockIdx.x);
    if (h0 >= n_q_heads) return;
    const int32_t gqa_group = n_q_heads / n_kv_heads;
    kv_h = h0 / gqa_group;
  } else {
    kv_h = static_cast<int32_t>(blockIdx.x);
    if (kv_h >= n_kv_heads) return;
    h0 = kv_h * kGqaGroup;
    if (h0 >= n_q_heads) return;
  }

  const SoloSpecAttnRowDesc meta = rows[row];
  const bool is_global = (swa_ring_tokens <= 0);
  const int32_t swa_kstart =
      is_global ? 0 : ((meta.logical_pos - swa_window + 1 > 0) ? (meta.logical_pos - swa_window + 1) : 0);
  const int32_t k_start = swa_kstart;
  const int32_t k_end = meta.block_base_pos + meta.block_len;
  const int32_t k_span = k_end - k_start;

  int32_t chunk_start =
      (k_span > 0) ? (k_start + static_cast<int32_t>((static_cast<int64_t>(k_span) * sp) / num_splits)) : 0;
  int32_t chunk_end =
      (k_span > 0) ? (k_start + static_cast<int32_t>((static_cast<int64_t>(k_span) * (sp + 1)) / num_splits)) : 0;
  if (page_tokens == 64 && k_span >= num_splits * 64) {
    if (sp > 0) chunk_start = (chunk_start + 63) & ~63;
    if (sp + 1 < num_splits) chunk_end = (chunk_end + 63) & ~63;
    if (chunk_start > k_end) chunk_start = k_end;
    if (chunk_end > k_end) chunk_end = k_end;
  }

  if ((meta.flags & kVisibleHistorySplits) && meta.ancestry_mask) {
    chunk_start = visible_split_edge(meta, k_start, sp, num_splits, page_tokens);
    chunk_end = visible_split_edge(meta, k_start, sp + 1, num_splits, page_tokens);
  }
  const int32_t d4 = lane << 2;
  const size_t row_h_base = static_cast<size_t>(row) * static_cast<size_t>(n_q_heads) +
                            static_cast<size_t>(h0);

  if (chunk_start >= chunk_end) {
#pragma unroll
    for (int32_t g = 0; g < kGqaGroup; ++g) {
      if (kGqaGroup == 1 || (h0 + g) < n_q_heads) {
        const size_t p_idx = (row_h_base + static_cast<size_t>(g)) * static_cast<size_t>(num_splits) +
                             static_cast<size_t>(sp);
        if (lane == 0) {
          part_m[p_idx] = -INFINITY;
          part_l[p_idx] = 0.0f;
        }
        *reinterpret_cast<float4*>(part_o + p_idx * 128u + static_cast<size_t>(d4)) =
            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
    return;
  }

  constexpr float kLog2E = 1.4426950408889634074f;
  constexpr float kLn2 = 0.6931471805599453094f;
  const float scale_log2e = rsqrtf(128.0f) * kLog2E;

  float4 q_reg[kGqaGroup];
  float4 o_reg[kGqaGroup];
  float m_cur[kGqaGroup];
  float l_cur[kGqaGroup];
  float rb_far_log2[kGqaGroup];
#pragma unroll
  for (int32_t g = 0; g < kGqaGroup; ++g) {
    q_reg[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    o_reg[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    m_cur[g] = -INFINITY;
    l_cur[g] = 0.0f;
    rb_far_log2[g] = 0.0f;
    if (kGqaGroup == 1 || (h0 + g) < n_q_heads) {
      q_reg[g] = *reinterpret_cast<const float4*>(
          q_in + (row_h_base + static_cast<size_t>(g)) * 128u + static_cast<size_t>(d4));
      if (clamp_far_rel_bias && rel_extent > 0) {
        rb_far_log2[g] = dev_eval_rel_bias(
                             row, h0 + g, n_q_heads, rel_extent, d_rel, rel_extent, true,
                             rel_bias_preproj, r_clipped, rel_bias_w) * kLog2E;
      }
    }
  }

  const size_t pt_base = static_cast<size_t>(meta.slot) * static_cast<size_t>(max_pages_per_slot);
  const bool abs_rel = (meta.flags & 1u) != 0u;
  const bool page_aligned_ring = is_global || ((swa_ring_tokens % page_tokens) == 0);
  const bool fast_pow2 =
      (page_tokens == 64 &&
       (is_global || (swa_ring_tokens > 0 && (swa_ring_tokens & (swa_ring_tokens - 1)) == 0)));
  const int32_t swa_mask = swa_ring_tokens - 1;
  const size_t rb_base0 = row_h_base * static_cast<size_t>(rel_extent);

  auto accum_head = [&](int32_t g, const float4& kv, const float4& vv, float rb_log2)
      __attribute__((always_inline)) {
    float dot = fmaf(q_reg[g].x, kv.x,
                     fmaf(q_reg[g].y, kv.y,
                          fmaf(q_reg[g].z, kv.z, q_reg[g].w * kv.w)));
    dot = attn_warp_sum32(dot);
    const float score = fmaf(dot, scale_log2e, rb_log2);
    if (score > m_cur[g]) {
      const float exp_old = isfinite(m_cur[g]) ? exp2f(m_cur[g] - score) : 0.0f;
      l_cur[g] = fmaf(l_cur[g], exp_old, 1.0f);
      o_reg[g].x = fmaf(o_reg[g].x, exp_old, vv.x);
      o_reg[g].y = fmaf(o_reg[g].y, exp_old, vv.y);
      o_reg[g].z = fmaf(o_reg[g].z, exp_old, vv.z);
      o_reg[g].w = fmaf(o_reg[g].w, exp_old, vv.w);
      m_cur[g] = score;
    } else {
      const float w = exp2f(score - m_cur[g]);
      l_cur[g] += w;
      o_reg[g].x = fmaf(w, vv.x, o_reg[g].x);
      o_reg[g].y = fmaf(w, vv.y, o_reg[g].y);
      o_reg[g].z = fmaf(w, vv.z, o_reg[g].z);
      o_reg[g].w = fmaf(w, vv.w, o_reg[g].w);
    }
  };

  if (page_aligned_ring) {
    const int32_t first_pg = chunk_start / page_tokens;
    const int32_t last_pg = (chunk_end - 1) / page_tokens;
    const size_t head_stride = static_cast<size_t>(n_kv_heads);

    for (int32_t pg = first_pg; pg <= last_pg; ++pg) {
      const int32_t page_k0 = pg * page_tokens;
      const int32_t w_lo = (chunk_start > page_k0) ? (chunk_start - page_k0) : 0;
      const int32_t w_hi = (chunk_end < page_k0 + page_tokens) ? (chunk_end - page_k0) : page_tokens;
      int32_t phys;
      if (is_global) {
        phys = page_table[pt_base + static_cast<size_t>(pg)];
      } else if (fast_pow2) {
        phys = page_table[pt_base + static_cast<size_t>((page_k0 & swa_mask) >> 6)];
      } else {
        phys = page_table[pt_base + static_cast<size_t>((page_k0 % swa_ring_tokens) / page_tokens)];
      }
      if (phys < 0) continue;

      size_t head_idx =
          (static_cast<size_t>(phys) * static_cast<size_t>(page_tokens) +
           static_cast<size_t>(w_lo)) * static_cast<size_t>(n_kv_heads) +
          static_cast<size_t>(kv_h);

      const bool prefix_page = (page_k0 + w_hi <= meta.block_base_pos) &&
                               (page_k0 + w_lo >= swa_kstart);
      const bool prefix_far_unmasked =
          prefix_page && (page_k0 + w_hi - 1 <= meta.logical_pos - rel_extent);
      const bool prefix_interior_unmasked =
          prefix_page && !prefix_far_unmasked && (rel_bias_preproj != nullptr) &&
          (rel_extent > 0) && (page_k0 + w_hi - 1 <= meta.logical_pos);

      if (prefix_far_unmasked) {
        for (int32_t within = w_lo; within < w_hi; ++within, head_idx += head_stride) {
          const float4 kv = attn_load_kv4_f32<kKvBits>(pool_k, scale_k, head_idx, d4);
          const float4 vv = attn_load_kv4_f32<kKvBits>(pool_v, scale_v, head_idx, d4);
#pragma unroll
          for (int32_t g = 0; g < kGqaGroup; ++g) {
            if (kGqaGroup == 1 || (h0 + g) < n_q_heads) {
              accum_head(g, kv, vv, rb_far_log2[g]);
            }
          }
        }
      } else if (prefix_interior_unmasked) {
        for (int32_t t0 = w_lo; t0 < w_hi; t0 += 32) {
          const int32_t nt = ((w_hi - t0) < 32) ? (w_hi - t0) : 32;
          const int32_t kp_lane = page_k0 + t0 + lane;
          float rb_lane_log2[kGqaGroup]{};
          if (lane < nt) {
            const int32_t dist = meta.logical_pos - kp_lane;
            if (dist >= 0 && (dist < rel_extent || clamp_far_rel_bias)) {
              const int32_t eff = (dist < rel_extent) ? dist : (rel_extent - 1);
#pragma unroll
              for (int32_t g = 0; g < kGqaGroup; ++g) {
                if (kGqaGroup == 1 || (h0 + g) < n_q_heads) {
                  rb_lane_log2[g] =
                      rel_bias_preproj[rb_base0 +
                                       static_cast<size_t>(g) * static_cast<size_t>(rel_extent) +
                                       static_cast<size_t>(eff)] * kLog2E;
                }
              }
            }
          }
          for (int32_t t = 0; t < nt; ++t, head_idx += head_stride) {
            const float4 kv = attn_load_kv4_f32_lut<kKvBits>(pool_k, scale_k, head_idx, d4, tq4_lut);
            const float4 vv = attn_load_kv4_f32_lut<kKvBits>(pool_v, scale_v, head_idx, d4, tq4_lut);
#pragma unroll
            for (int32_t g = 0; g < kGqaGroup; ++g) {
              if (kGqaGroup == 1 || (h0 + g) < n_q_heads) {
                accum_head(g, kv, vv, __shfl(rb_lane_log2[g], t, 32));
              }
            }
          }
        }
      } else {
        for (int32_t within = w_lo; within < w_hi; ++within, head_idx += head_stride) {
          const int32_t kp = page_k0 + within;
          int32_t dist = 0;
          if (kp < meta.block_base_pos) {
            dist = meta.logical_pos - kp;
            if (!is_global && dist >= swa_window) continue;
          } else {
            const int32_t u = kp - meta.block_base_pos;
            if (meta.ancestry_mask != 0u && ((meta.ancestry_mask >> u) & 1u) == 0u) continue;
            const int32_t k_lpos = rows[meta.row_block_base + u].logical_pos;
            dist = meta.logical_pos - k_lpos;
            if (!is_global && dist >= swa_window) continue;
          }
          const float4 kv = attn_load_kv4_f32<kKvBits>(pool_k, scale_k, head_idx, d4);
          const float4 vv = attn_load_kv4_f32<kKvBits>(pool_v, scale_v, head_idx, d4);
          const int32_t eff_dist = (dist >= 0) ? dist : (abs_rel ? -dist : -1);
#pragma unroll
          for (int32_t g = 0; g < kGqaGroup; ++g) {
            if (kGqaGroup == 1 || (h0 + g) < n_q_heads) {
              const float rb = (eff_dist >= 0)
                                   ? dev_eval_rel_bias(
                                         row, h0 + g, n_q_heads, eff_dist, d_rel, rel_extent,
                                         clamp_far_rel_bias, rel_bias_preproj, r_clipped, rel_bias_w)
                                   : 0.0f;
              accum_head(g, kv, vv, rb * kLog2E);
            }
          }
        }
      }
    }
  } else {
    for (int32_t kp = chunk_start; kp < chunk_end; ++kp) {
      int32_t dist = 0;
      if (kp < meta.block_base_pos) {
        dist = meta.logical_pos - kp;
        if (!is_global && dist >= swa_window) continue;
      } else {
        const int32_t u = kp - meta.block_base_pos;
        if (meta.ancestry_mask != 0u && ((meta.ancestry_mask >> u) & 1u) == 0u) continue;
        const int32_t k_lpos = rows[meta.row_block_base + u].logical_pos;
        dist = meta.logical_pos - k_lpos;
        if (!is_global && dist >= swa_window) continue;
      }
      const int32_t phys_pos = kp % swa_ring_tokens;
      const int32_t phys = page_table[pt_base + static_cast<size_t>(phys_pos / page_tokens)];
      if (phys < 0) continue;
      const size_t head_idx =
          (static_cast<size_t>(phys) * static_cast<size_t>(page_tokens) +
           static_cast<size_t>(phys_pos % page_tokens)) * static_cast<size_t>(n_kv_heads) +
          static_cast<size_t>(kv_h);
      const float4 kv = attn_load_kv4_f32<kKvBits>(pool_k, scale_k, head_idx, d4);
      const float4 vv = attn_load_kv4_f32<kKvBits>(pool_v, scale_v, head_idx, d4);
      const int32_t eff_dist = (dist >= 0) ? dist : (abs_rel ? -dist : -1);
#pragma unroll
      for (int32_t g = 0; g < kGqaGroup; ++g) {
        if (kGqaGroup == 1 || (h0 + g) < n_q_heads) {
          const float rb = (eff_dist >= 0)
                               ? dev_eval_rel_bias(
                                     row, h0 + g, n_q_heads, eff_dist, d_rel, rel_extent,
                                     clamp_far_rel_bias, rel_bias_preproj, r_clipped, rel_bias_w)
                               : 0.0f;
          accum_head(g, kv, vv, rb * kLog2E);
        }
      }
    }
  }

#pragma unroll
  for (int32_t g = 0; g < kGqaGroup; ++g) {
    if (kGqaGroup == 1 || (h0 + g) < n_q_heads) {
      const size_t p_idx = (row_h_base + static_cast<size_t>(g)) * static_cast<size_t>(num_splits) +
                           static_cast<size_t>(sp);
      if (lane == 0) {
        part_m[p_idx] = isfinite(m_cur[g]) ? (m_cur[g] * kLn2) : -INFINITY;
        part_l[p_idx] = l_cur[g];
      }
      *reinterpret_cast<float4*>(part_o + p_idx * 128u + static_cast<size_t>(d4)) = o_reg[g];
    }
  }
}

template <int32_t kKvBits>
__global__ void __launch_bounds__(32) k_flash_attn_solospec_split_part_wave32(
    const SoloSpecAttnRowDesc* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  solospec_split_part_wave32_impl<kKvBits, 1>(
      rows, n_rows, q_in, page_table, max_pages_per_slot, pool_k, pool_v, scale_k, scale_v,
      rel_bias_preproj, r_clipped, rel_bias_w, part_m, part_l, part_o,
      n_q_heads, n_kv_heads, page_tokens, swa_window, swa_ring_tokens, num_splits,
      d_rel, rel_extent, clamp_far_rel_bias);
}

// GQA-grouped SoloSpec Split-KV kernel: Grid (n_kv_heads, n_rows, num_splits), Block 32.
// Instantiate with kGqaGroup in {3, 6} and kKvBits in {16, 4, 8}.
template <int32_t kKvBits, int32_t kGqaGroup>
__global__ void __launch_bounds__(32) k_flash_attn_solospec_gqa_split_part_wave32(
    const SoloSpecAttnRowDesc* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  solospec_split_part_wave32_impl<kKvBits, kGqaGroup>(
      rows, n_rows, q_in, page_table, max_pages_per_slot, pool_k, pool_v, scale_k, scale_v,
      rel_bias_preproj, r_clipped, rel_bias_w, part_m, part_l, part_o,
      n_q_heads, n_kv_heads, page_tokens, swa_window, swa_ring_tokens, num_splits,
      d_rel, rel_extent, clamp_far_rel_bias);
}

// ---------------------------------------------------------------------------
// Cooperative 6-Wave Q-Head-Parallel Shared-KV SoloSpec Attention (Block 192).
//
// Grid:  (n_kv_heads, ceil(n_rows / kMaxRows), num_splits)  [direct: num_splits == 1]
// Block: 192 (6 Wave32 warps; wave g in 0..5 owns Q head kv_h * 6 + g, holding
//        kMaxRows in {2, 3, 4} query rows in registers).
//
// All active rows in each kMaxRows-row group MUST share the same slot (checked on
// host) and have page-aligned rings (global or swa_ring_tokens % page_tokens == 0).
// The 6 waves cooperatively load and dequantize 6 K/V tokens per tile into 6 KiB
// LDS (s_k[6][32], s_v[6][32]), giving up to 24x Q*K reuse per KV load/dequant
// (6 Q heads x 4 rows) with half the VGPR pressure of 4-wave row-parallel and zero
// idle waves at M=2,3. Preserves the EXACT per-(row,head) [my_start, my_end) FMA
// order of solospec_split_part_wave32_impl (0.0 logit delta vs ordinary decode).
// When kDirect == true, calls finish_direct_attention directly in registers.
// ---------------------------------------------------------------------------
template <int32_t kKvBits, int32_t kMaxRows, bool kDirect>
__device__ __forceinline__ void solospec_gqa6_6w_wave32_impl(
    const SoloSpecAttnRowDesc* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    const float* __restrict__ sink_logits,
    const float* __restrict__ gate_in,
    float* __restrict__ direct_out,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) noexcept {
  static_assert(kMaxRows >= 2 && kMaxRows <= 4, "kMaxRows must be 2..4");
  const int32_t kv_h = static_cast<int32_t>(blockIdx.x);
  const int32_t row_base = static_cast<int32_t>(blockIdx.y) * kMaxRows;
  const int32_t sp = kDirect ? 0 : static_cast<int32_t>(blockIdx.z);
  const int32_t g = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const float tq4_lut = (kKvBits == 4) ? tq_kv::dev_tq4_lut_init(lane) : 0.0f;
  if (kv_h >= n_kv_heads || row_base >= n_rows || sp >= num_splits) return;

  const int32_t h = kv_h * 6 + g;
  const bool active_head = (h < n_q_heads);
  const int32_t n_r = ((n_rows - row_base) < kMaxRows) ? (n_rows - row_base) : kMaxRows;
  const bool is_global = (swa_ring_tokens <= 0);

  // Keep uniform per-row metadata in LDS so kMaxRows=4 stays well below RDNA3.5's 128-VGPR cliff.
  struct SharedMetaPod {
    int32_t slot;
    int32_t logical_pos;
    int32_t block_base_pos;
    int32_t block_len;
    int32_t row_block_base;
    uint32_t ancestry_mask;
    uint32_t flags;
  };
  __shared__ SharedMetaPod s_meta[kMaxRows];
  __shared__ int32_t s_swa_kstart[kMaxRows];
  __shared__ int32_t s_start[kMaxRows];
  __shared__ int32_t s_end[kMaxRows];
  __shared__ int32_t s_union_start;
  __shared__ int32_t s_union_end;

  if (threadIdx.x == 0) {
    int32_t u_start = 0x7fffffff;
    int32_t u_end = -1;
    for (int32_t r = 0; r < kMaxRows; ++r) {
      if (r < n_r) {
        const SoloSpecAttnRowDesc md = rows[row_base + r];
        s_meta[r] = {md.slot, md.logical_pos, md.block_base_pos, md.block_len,
                     md.row_block_base, md.ancestry_mask, md.flags};
        const int32_t ks =
            is_global ? 0 : ((md.logical_pos - swa_window + 1 > 0) ? (md.logical_pos - swa_window + 1) : 0);
        s_swa_kstart[r] = ks;
        const int32_t k_end = md.block_base_pos + md.block_len;
        const int32_t k_span = k_end - ks;
        int32_t ms = 0;
        int32_t me = 0;
        if constexpr (kDirect) {
          ms = (k_span > 0) ? ks : 0;
          me = (k_span > 0) ? k_end : 0;
        } else {
          ms = (k_span > 0) ? (ks + static_cast<int32_t>((static_cast<int64_t>(k_span) * sp) / num_splits)) : 0;
          me = (k_span > 0) ? (ks + static_cast<int32_t>((static_cast<int64_t>(k_span) * (sp + 1)) / num_splits)) : 0;
          if (page_tokens == 64 && k_span >= num_splits * 64) {
            if (sp > 0) ms = (ms + 63) & ~63;
            if (sp + 1 < num_splits) me = (me + 63) & ~63;
            if (ms > k_end) ms = k_end;
            if (me > k_end) me = k_end;
          }
        }
        if ((md.flags & kVisibleHistorySplits) && md.ancestry_mask) {
          ms = visible_split_edge(md, ks, sp, num_splits, page_tokens);
          me = visible_split_edge(md, ks, sp + 1, num_splits, page_tokens);
        }
        s_start[r] = ms;
        s_end[r] = me;
        if (ms < me) {
          if (ms < u_start) u_start = ms;
          if (me > u_end) u_end = me;
        }
      } else {
        const SoloSpecAttnRowDesc md0 = rows[row_base];
        s_meta[r] = {md0.slot, md0.logical_pos, md0.block_base_pos, md0.block_len,
                     md0.row_block_base, md0.ancestry_mask, md0.flags};
        s_swa_kstart[r] = 0;
        s_start[r] = 0;
        s_end[r] = 0;
      }
    }
    s_union_start = u_start;
    s_union_end = u_end;
  }
  __syncthreads();

  const int32_t union_start = s_union_start;
  const int32_t union_end = s_union_end;

  const int32_t d4 = lane << 2;
  constexpr float kLog2E = 1.4426950408889634074f;
  constexpr float kLn2 = 0.6931471805599453094f;
  const float scale_log2e = rsqrtf(128.0f) * kLog2E;

  float4 q_reg[kMaxRows];
  float4 o_reg[kMaxRows];
  float m_cur[kMaxRows];
  float l_cur[kMaxRows];
  float rb_far_log2[kMaxRows];
#pragma unroll
  for (int32_t r = 0; r < kMaxRows; ++r) {
    q_reg[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    o_reg[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    m_cur[r] = -INFINITY;
    l_cur[r] = 0.0f;
    rb_far_log2[r] = 0.0f;
    if (active_head && r < n_r) {
      const size_t rh = static_cast<size_t>(row_base + r) * static_cast<size_t>(n_q_heads) +
                        static_cast<size_t>(h);
      q_reg[r] = *reinterpret_cast<const float4*>(q_in + rh * 128u + static_cast<size_t>(d4));
      if (clamp_far_rel_bias && rel_extent > 0) {
        rb_far_log2[r] = dev_eval_rel_bias(
                             row_base + r, h, n_q_heads, rel_extent, d_rel, rel_extent, true,
                             rel_bias_preproj, r_clipped, rel_bias_w) * kLog2E;
      }
    }
  }

  if (union_start < union_end) {
    const size_t pt_base = static_cast<size_t>(s_meta[0].slot) * static_cast<size_t>(max_pages_per_slot);
    const bool fast_pow2 =
        (page_tokens == 64 &&
         (is_global || (swa_ring_tokens > 0 && (swa_ring_tokens & (swa_ring_tokens - 1)) == 0)));
    const int32_t swa_mask = swa_ring_tokens - 1;
    const size_t head_stride = static_cast<size_t>(n_kv_heads);

    auto accum_row = [&](int32_t r, const float4& kv, const float4& vv, float rb_log2)
        __attribute__((always_inline)) {
      float dot = fmaf(q_reg[r].x, kv.x,
                       fmaf(q_reg[r].y, kv.y,
                            fmaf(q_reg[r].z, kv.z, q_reg[r].w * kv.w)));
      dot = attn_warp_sum32(dot);
      const float score = fmaf(dot, scale_log2e, rb_log2);
      if (score > m_cur[r]) {
        const float exp_old = isfinite(m_cur[r]) ? exp2f(m_cur[r] - score) : 0.0f;
        l_cur[r] = fmaf(l_cur[r], exp_old, 1.0f);
        o_reg[r].x = fmaf(o_reg[r].x, exp_old, vv.x);
        o_reg[r].y = fmaf(o_reg[r].y, exp_old, vv.y);
        o_reg[r].z = fmaf(o_reg[r].z, exp_old, vv.z);
        o_reg[r].w = fmaf(o_reg[r].w, exp_old, vv.w);
        m_cur[r] = score;
      } else {
        const float w = exp2f(score - m_cur[r]);
        l_cur[r] += w;
        o_reg[r].x = fmaf(w, vv.x, o_reg[r].x);
        o_reg[r].y = fmaf(w, vv.y, o_reg[r].y);
        o_reg[r].z = fmaf(w, vv.z, o_reg[r].z);
        o_reg[r].w = fmaf(w, vv.w, o_reg[r].w);
      }
    };

    alignas(16) __shared__ float4 s_k[2][6][32];
    alignas(16) __shared__ float4 s_v[2][6][32];

    const int32_t first_pg = union_start / page_tokens;
    const int32_t last_pg = (union_end - 1) / page_tokens;
    for (int32_t pg = first_pg; pg <= last_pg; ++pg) {
      const int32_t page_k0 = pg * page_tokens;
      const int32_t w_lo = (union_start > page_k0) ? (union_start - page_k0) : 0;
      const int32_t w_hi = (union_end < page_k0 + page_tokens) ? (union_end - page_k0) : page_tokens;
      int32_t phys;
      if (is_global) {
        phys = page_table[pt_base + static_cast<size_t>(pg)];
      } else if (fast_pow2) {
        phys = page_table[pt_base + static_cast<size_t>((page_k0 & swa_mask) >> 6)];
      } else {
        phys = page_table[pt_base + static_cast<size_t>((page_k0 % swa_ring_tokens) / page_tokens)];
      }
      if (phys < 0) continue;

      const size_t page_head_base =
          static_cast<size_t>(phys) * static_cast<size_t>(page_tokens) * head_stride +
          static_cast<size_t>(kv_h);

      bool all_prefix_far = true;
      bool all_prefix_interior = (rel_bias_preproj != nullptr && rel_extent > 0);
#pragma unroll
      for (int32_t r = 0; r < kMaxRows; ++r) {
        if (r < n_r) {
          const bool full = (s_start[r] <= page_k0 + w_lo) && (s_end[r] >= page_k0 + w_hi) &&
                            (page_k0 + w_lo >= s_swa_kstart[r]) &&
                            (page_k0 + w_hi <= s_meta[r].block_base_pos);
          if (!full || (page_k0 + w_hi - 1 > s_meta[r].logical_pos - rel_extent)) {
            all_prefix_far = false;
          }
          if (!full || (page_k0 + w_hi - 1 > s_meta[r].logical_pos)) {
            all_prefix_interior = false;
          }
        }
      }
      if (all_prefix_far) {
        attn_far_page_6w_db<kKvBits>(
            pool_k, pool_v, scale_k, scale_v, page_head_base, head_stride,
            w_lo, w_hi, g, lane, d4, tq4_lut, active_head, s_k, s_v,
            [&](const float4& kv, const float4& vv) __attribute__((always_inline)) {
#pragma unroll
              for (int32_t r = 0; r < kMaxRows; ++r) {
                if (r < n_r) accum_row(r, kv, vv, rb_far_log2[r]);
              }
            });
        continue;
      }

      for (int32_t t0 = w_lo; t0 < w_hi; t0 += 6) {
        const int32_t nt = ((w_hi - t0) < 6) ? (w_hi - t0) : 6;
        if (g < nt) {
          const size_t h_idx = page_head_base + static_cast<size_t>(t0 + g) * head_stride;
          s_k[0][g][lane] = attn_load_kv4_f32_lut<kKvBits>(pool_k, scale_k, h_idx, d4, tq4_lut);
          s_v[0][g][lane] = attn_load_kv4_f32_lut<kKvBits>(pool_v, scale_v, h_idx, d4, tq4_lut);
        }
        __syncthreads();

        if (active_head) {
          const int32_t tile_k0 = page_k0 + t0;
          const int32_t tile_k1 = tile_k0 + nt;
          if (all_prefix_interior) {
            for (int32_t j = 0; j < nt; ++j) {
              const float4 kv = s_k[0][j][lane];
              const float4 vv = s_v[0][j][lane];
              const int32_t kp = tile_k0 + j;
#pragma unroll
              for (int32_t r = 0; r < kMaxRows; ++r) {
                if (r < n_r) {
                  const int32_t dist = s_meta[r].logical_pos - kp;
                  const bool has_rb = (dist < rel_extent || clamp_far_rel_bias);
                  const int32_t eff = (dist < rel_extent) ? dist : (rel_extent - 1);
                  const size_t rbb = (static_cast<size_t>(row_base + r) * static_cast<size_t>(n_q_heads) +
                                      static_cast<size_t>(h)) * static_cast<size_t>(rel_extent);
                  const float rb_log2 =
                      has_rb ? (rel_bias_preproj[rbb + static_cast<size_t>(eff)] * kLog2E)
                             : 0.0f;
                  accum_row(r, kv, vv, rb_log2);
                }
              }
            }
          } else {
            bool tile_prefix_interior = (rel_bias_preproj != nullptr && rel_extent > 0);
#pragma unroll
            for (int32_t r = 0; r < kMaxRows; ++r) {
              if (r < n_r) {
                if (tile_k0 < s_start[r] || tile_k1 > s_end[r] ||
                    tile_k0 < s_swa_kstart[r] || tile_k1 > s_meta[r].block_base_pos ||
                    tile_k1 - 1 > s_meta[r].logical_pos) {
                  tile_prefix_interior = false;
                }
              }
            }
            if (tile_prefix_interior) {
              for (int32_t j = 0; j < nt; ++j) {
                const float4 kv = s_k[0][j][lane];
                const float4 vv = s_v[0][j][lane];
                const int32_t kp = tile_k0 + j;
#pragma unroll
                for (int32_t r = 0; r < kMaxRows; ++r) {
                  if (r < n_r) {
                    const int32_t dist = s_meta[r].logical_pos - kp;
                    const bool has_rb = (dist < rel_extent || clamp_far_rel_bias);
                    const int32_t eff = (dist < rel_extent) ? dist : (rel_extent - 1);
                    const size_t rbb = (static_cast<size_t>(row_base + r) * static_cast<size_t>(n_q_heads) +
                                        static_cast<size_t>(h)) * static_cast<size_t>(rel_extent);
                    const float rb_log2 =
                        has_rb ? (rel_bias_preproj[rbb + static_cast<size_t>(eff)] * kLog2E)
                               : 0.0f;
                    accum_row(r, kv, vv, rb_log2);
                  }
                }
              }
            } else {
              for (int32_t j = 0; j < nt; ++j) {
                const int32_t kp = tile_k0 + j;
                const float4 kv = s_k[0][j][lane];
                const float4 vv = s_v[0][j][lane];
#pragma unroll
                for (int32_t r = 0; r < kMaxRows; ++r) {
                  if (r < n_r && kp >= s_start[r] && kp < s_end[r]) {
                    const SharedMetaPod md = s_meta[r];
                    int32_t dist = 0;
                    bool vis = true;
                    if (kp < md.block_base_pos) {
                      dist = md.logical_pos - kp;
                      if (!is_global && dist >= swa_window) vis = false;
                    } else {
                      const int32_t u = kp - md.block_base_pos;
                      if (md.ancestry_mask != 0u && ((md.ancestry_mask >> u) & 1u) == 0u) {
                        vis = false;
                      } else {
                        const int32_t k_lpos = rows[md.row_block_base + u].logical_pos;
                        dist = md.logical_pos - k_lpos;
                        if (!is_global && dist >= swa_window) vis = false;
                      }
                    }
                    if (vis) {
                      const bool abs_rel = (md.flags & 1u) != 0u;
                      const int32_t eff_dist = (dist >= 0) ? dist : (abs_rel ? -dist : -1);
                      const float rb =
                          (eff_dist >= 0)
                              ? dev_eval_rel_bias(
                                    row_base + r, h, n_q_heads, eff_dist, d_rel, rel_extent,
                                    clamp_far_rel_bias, rel_bias_preproj, r_clipped, rel_bias_w)
                              : 0.0f;
                      accum_row(r, kv, vv, rb * kLog2E);
                    }
                  }
                }
              }
            }
          }
        }
        __syncthreads();
      }
    }
  }

  if (!active_head) return;
#pragma unroll
  for (int32_t r = 0; r < kMaxRows; ++r) {
    if (r < n_r) {
      const size_t rh = static_cast<size_t>(row_base + r) * static_cast<size_t>(n_q_heads) +
                        static_cast<size_t>(h);
      if constexpr (kDirect) {
        const float pm = isfinite(m_cur[r]) ? (m_cur[r] * kLn2) : -INFINITY;
        finish_direct_attention<(kKvBits != 16)>(
            rh, lane, pm, l_cur[r], o_reg[r], sink_logits, gate_in, direct_out);
      } else {
        const size_t p_idx = rh * static_cast<size_t>(num_splits) + static_cast<size_t>(sp);
        if (lane == 0) {
          part_m[p_idx] = isfinite(m_cur[r]) ? (m_cur[r] * kLn2) : -INFINITY;
          part_l[p_idx] = l_cur[r];
        }
        *reinterpret_cast<float4*>(part_o + p_idx * 128u + static_cast<size_t>(d4)) = o_reg[r];
      }
    }
  }
}

template <int32_t kKvBits, int32_t kMaxRows>
__global__ void __launch_bounds__(192) k_flash_attn_solospec_gqa6_6w_split_part_wave32(
    const SoloSpecAttnRowDesc* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t num_splits,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  solospec_gqa6_6w_wave32_impl<kKvBits, kMaxRows, false>(
      rows, n_rows, q_in, page_table, max_pages_per_slot, pool_k, pool_v, scale_k, scale_v,
      rel_bias_preproj, r_clipped, rel_bias_w, part_m, part_l, part_o,
      nullptr, nullptr, nullptr,
      n_q_heads, n_kv_heads, page_tokens, swa_window, swa_ring_tokens, num_splits,
      d_rel, rel_extent, clamp_far_rel_bias);
}

template <int32_t kKvBits, int32_t kMaxRows>
__global__ void __launch_bounds__(192) k_flash_attn_solospec_gqa6_6w_direct_wave32(
    const SoloSpecAttnRowDesc* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ q_in,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    const uint16_t* __restrict__ pool_k,
    const uint16_t* __restrict__ pool_v,
    const uint16_t* __restrict__ scale_k,
    const uint16_t* __restrict__ scale_v,
    const float* __restrict__ rel_bias_preproj,
    const float* __restrict__ r_clipped,
    const float* __restrict__ rel_bias_w,
    const float* __restrict__ sink_logits,
    const float* __restrict__ gate_in,
    float* __restrict__ direct_out,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_window,
    int32_t swa_ring_tokens,
    int32_t d_rel,
    int32_t rel_extent,
    bool clamp_far_rel_bias) {
  solospec_gqa6_6w_wave32_impl<kKvBits, kMaxRows, true>(
      rows, n_rows, q_in, page_table, max_pages_per_slot, pool_k, pool_v, scale_k, scale_v,
      rel_bias_preproj, r_clipped, rel_bias_w, nullptr, nullptr, nullptr,
      sink_logits, gate_in, direct_out,
      n_q_heads, n_kv_heads, page_tokens, swa_window, swa_ring_tokens, 1,
      d_rel, rel_extent, clamp_far_rel_bias);
}


#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

}  // namespace kps::keel::hip_attn
