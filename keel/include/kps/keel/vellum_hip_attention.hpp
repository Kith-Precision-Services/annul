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

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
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

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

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

  using half16 = _Float16 __attribute__((ext_vector_type(16)));
  using float8 = float __attribute__((ext_vector_type(8)));

  __shared__ _Float16 sQ[16][128];
  __shared__ _Float16 sK[16][128];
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
      sQ[qi][d] = (qi < tile_n) ? static_cast<_Float16>(q_in[qh_off + static_cast<size_t>(d)])
                                : static_cast<_Float16>(0.0f);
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
          sK[ki][d] = (phys >= 0) ? static_cast<_Float16>(attn_half_load(pool_k[kv_off + static_cast<size_t>(d)]))
                                  : static_cast<_Float16>(0.0f);
        }
      } else {
        for (int32_t d = lane; d < 128; d += 32) sK[ki][d] = static_cast<_Float16>(0.0f);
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

  using half16 = _Float16 __attribute__((ext_vector_type(16)));
  using float8 = float __attribute__((ext_vector_type(8)));

  __shared__ _Float16 sQ[64][136];
  __shared__ _Float16 sKV[32][136];
  __shared__ _Float16 sP[4][16][24];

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
      sQ[qi][d4 + 0] = static_cast<_Float16>(qv.x);
      sQ[qi][d4 + 1] = static_cast<_Float16>(qv.y);
      sQ[qi][d4 + 2] = static_cast<_Float16>(qv.z);
      sQ[qi][d4 + 3] = static_cast<_Float16>(qv.w);
    } else {
      sQ[qi][d4 + 0] = static_cast<_Float16>(0.0f);
      sQ[qi][d4 + 1] = static_cast<_Float16>(0.0f);
      sQ[qi][d4 + 2] = static_cast<_Float16>(0.0f);
      sQ[qi][d4 + 3] = static_cast<_Float16>(0.0f);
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
        sP[wave][r_local][col] = static_cast<_Float16>(p0);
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
          sP[wave][r_local][col] = static_cast<_Float16>(p_hi[i]);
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

#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

}  // namespace kps::keel::hip_attn
