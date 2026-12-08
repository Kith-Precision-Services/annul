// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Clean-Room Batched Multi-Owner DSpark Block-8 Recurrent Markov Drafter.
//
// Dual host-reference (C++20, ASan+UBSan verifiable) + AMD ROCm/HIP RDNA3.5 (gfx1151)
// kernels designed natively for batched `dspark_draft_many(K = 1..8 slots)`:
//   1. 4-tap context scatter to per-slot BF16 KV ring + batched anchor/mask interleave
//      (`B_owner = 8`, `B_tot = K * 8`).
//   2. 3-layer non-causal DSpark transformer (L0 SWA-1024, L1 Full Split-KV with NO
//      returned-prefix gate, L2 SWA-1024), Half-RoPE, shared BF16 GEMMs at M = K * 8,
//      and owner-local split-KV pair attention (`Splits = 1, 4, 8, 16`) + reduce.
//   3. Single-pass shared BF16 top-512 unembed screen (`M_scr = K * n_draft`),
//      rank-256 Markov RNN hidden update, 512-candidate rescore, and per-owner
//      greedy / stochastic screened draw (`VellumDSparkDrawControl`, `sum(q) == 1`).
//   4. Slot-permutation-invariant `VellumGraphCache` keying `(K, n_draft, mode)`.

#pragma once

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/vellum_hip_arena.hpp"
#include "kps/keel/vellum_hip_backend.hpp"
#include "kps/keel/vellum_hip_gemm_moe.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace kps::keel::hip_dspark {

inline constexpr int32_t kDSparkLayers = 3;
inline constexpr int32_t kDSparkBlockSize = kVellumDSparkBlockSize;  // 8 (anchor + 7 masks)
inline constexpr int32_t kDSparkMaxScreenCand = 512;
inline constexpr uint8_t kDSparkGraphTag = 0xD5u;
inline constexpr int32_t kDSparkDefaultSplitThreshold = 16384;

// Choose Layer-1 Full-Attention split count purely from (K, max_pos) — NO
// returned-prefix gate so cold Turn-1 contexts also get split-KV acceleration!
[[nodiscard]] constexpr int32_t select_dspark_full_splits(
    int32_t k_owners,
    int32_t max_anchor_pos,
    int32_t split_threshold = kDSparkDefaultSplitThreshold) noexcept {
  if (max_anchor_pos < split_threshold) return 1;
  if (k_owners <= 2) return 16;
  if (k_owners <= 4) return 8;
  return 4;
}

// Slot-permutation-invariant graph cache key for batched DSpark proposals.
[[nodiscard]] constexpr hip_arena::VellumGraphKey make_dspark_graph_key(
    int32_t k_owners,
    int32_t n_draft,
    bool any_stochastic,
    int32_t full_splits) noexcept {
  hip_arena::VellumGraphMode mode = hip_arena::VellumGraphMode::Greedy;
  if (full_splits >= 16) {
    mode = hip_arena::VellumGraphMode::SplitKv16;
  } else if (full_splits >= 8) {
    mode = hip_arena::VellumGraphMode::SplitKv8;
  } else if (full_splits >= 4) {
    mode = hip_arena::VellumGraphMode::SplitKv4;
  } else if (any_stochastic) {
    mode = hip_arena::VellumGraphMode::Sampled;
  }
  return hip_arena::VellumGraphKey{
      static_cast<uint8_t>(k_owners),
      static_cast<uint8_t>(n_draft),
      mode,
      kDSparkGraphTag,
  };
}

// ---------------------------------------------------------------------------
// 1. DSpark Weight & Per-Slot Context Data Structures
// ---------------------------------------------------------------------------

struct DSparkLayerWeights {
  // All BF16 dense matrices are row-major [N_out, K_in].
  const uint16_t* w_qkv = nullptr;   // [(H + 2*KV)*hd, D]
  const uint16_t* w_o = nullptr;     // [D, H*hd]
  const uint16_t* w_gate = nullptr;  // [inter, D]
  const uint16_t* w_up = nullptr;    // [inter, D]
  const uint16_t* w_down = nullptr;  // [D, inter]
  const float* attn_norm = nullptr;  // [D]
  const float* ffn_norm = nullptr;   // [D]
  const float* q_norm = nullptr;     // [hd]
  const float* k_norm = nullptr;     // [hd]
};

struct DSparkWeightsView {
  VellumDSparkConfig cfg{};
  int32_t vocab_size = 0;
  float rms_eps = 1e-6f;
  int32_t split_kv_threshold = kDSparkDefaultSplitThreshold;

  // Target embedding & unembedding (BF16 [vocab_size, D]) + mask token row [D].
  const uint16_t* embed_bf16 = nullptr;
  const uint16_t* unembed_bf16 = nullptr;
  const float* mask_embed = nullptr;      // [D]
  const float* final_norm = nullptr;      // [D]

  // 4-tap context projection weights (BF16 [D, 4*D] -> RMSNorm [D] -> per-layer K/V).
  const uint16_t* ctx_fc_bf16 = nullptr;  // [D, 4*D]
  const float* ctx_norm = nullptr;        // [D]

  std::array<DSparkLayerWeights, kDSparkLayers> layers{};

  // Rank-R (default 256) Markov RNN head weights (BF16).
  const uint16_t* markov_in_bf16 = nullptr;   // [R, D]
  const uint16_t* markov_h_bf16 = nullptr;    // [R, R]
  const float* markov_bias = nullptr;         // [R] (optional)
  const uint16_t* markov_out_bf16 = nullptr;  // [D, R]
};

struct DSparkSlotContext {
  int32_t max_ctx = 0;
  int32_t ctx_len = 0;
  int32_t kv_dim = 0;  // n_kv_heads * head_dim
  // Per-layer BF16 KV context rings: [max_ctx, kv_dim].
  std::array<std::vector<uint16_t>, kDSparkLayers> ctx_k_bf16{};
  std::array<std::vector<uint16_t>, kDSparkLayers> ctx_v_bf16{};
  // Initial rank-R Markov RNN hidden state for this slot.
  std::vector<float> frnn_init{};

  void allocate(int32_t max_ctx_tokens, int32_t kv_width, int32_t markov_rank) {
    max_ctx = max_ctx_tokens;
    ctx_len = 0;
    kv_dim = kv_width;
    const size_t elems = static_cast<size_t>(max_ctx) * static_cast<size_t>(kv_dim);
    for (int32_t l = 0; l < kDSparkLayers; ++l) {
      ctx_k_bf16[static_cast<size_t>(l)].assign(elems, 0u);
      ctx_v_bf16[static_cast<size_t>(l)].assign(elems, 0u);
    }
    frnn_init.assign(static_cast<size_t>(markov_rank), 0.0f);
  }

  void reset() noexcept {
    ctx_len = 0;
    for (int32_t l = 0; l < kDSparkLayers; ++l) {
      auto& k = ctx_k_bf16[static_cast<size_t>(l)];
      auto& v = ctx_v_bf16[static_cast<size_t>(l)];
      if (!k.empty()) std::memset(k.data(), 0, k.size() * sizeof(uint16_t));
      if (!v.empty()) std::memset(v.data(), 0, v.size() * sizeof(uint16_t));
    }
    if (!frnn_init.empty()) std::memset(frnn_init.data(), 0, frnn_init.size() * sizeof(float));
  }
};

struct DSparkCandidateDist {
  int32_t n_cand = 0;
  std::vector<int32_t> cand_ids{};
  std::vector<float> probs{};  // Normalized q over cand_ids (sum(probs) == 1.0)
};

// ---------------------------------------------------------------------------
// 2. Host Reference Primitives (Exact Non-Causal Block-8 & Split-KV Math)
// ---------------------------------------------------------------------------

inline void host_rmsnorm_row(
    const float* x, const float* w, float* y, int32_t dim, float eps) noexcept {
  float ss = 0.0f;
  for (int32_t i = 0; i < dim; ++i) ss += x[i] * x[i];
  const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
  for (int32_t i = 0; i < dim; ++i) {
    y[i] = x[i] * inv * (w ? w[i] : 1.0f);
  }
}

// Half-RoPE on first head_dim/2 coordinates (split-half pairs (i, i + rot_dim/2)).
inline void host_half_rope_head(
    float* head, int32_t head_dim, int32_t pos, float theta) noexcept {
  const int32_t rot_dim = head_dim / 2;
  const int32_t half_rot = rot_dim / 2;
  for (int32_t i = 0; i < half_rot; ++i) {
    const float exponent = -2.0f * static_cast<float>(i) / static_cast<float>(rot_dim);
    const float freq = std::pow(theta, exponent);
    const float angle = static_cast<float>(pos) * freq;
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    const float x0 = head[i];
    const float x1 = head[i + half_rot];
    head[i] = x0 * c - x1 * s;
    head[i + half_rot] = x0 * s + x1 * c;
  }
}

// Scatter 4 target taps [4, D] -> fused context -> per-layer BF16 K/V ring at `pos`.
inline bool host_scatter_dspark_context(
    const DSparkWeightsView& w,
    DSparkSlotContext& slot_ctx,
    int32_t pos,
    std::array<const float*, kVellumDSparkTapCount> taps) noexcept {
  const int32_t D = w.cfg.hidden;
  const int32_t H = w.cfg.n_q_heads;
  const int32_t KV = w.cfg.n_kv_heads;
  const int32_t hd = w.cfg.head_dim;
  if (pos < 0 || pos >= slot_ctx.max_ctx || !w.ctx_fc_bf16) return false;

  std::vector<float> cat(static_cast<size_t>(4 * D));
  for (int32_t t = 0; t < kVellumDSparkTapCount; ++t) {
    if (!taps[static_cast<size_t>(t)]) return false;
    std::memcpy(cat.data() + static_cast<size_t>(t * D),
                taps[static_cast<size_t>(t)], static_cast<size_t>(D) * sizeof(float));
  }
  std::vector<float> fused(static_cast<size_t>(D), 0.0f);
  hip_gemm_moe::host_bf16_linear(w.ctx_fc_bf16, cat.data(), nullptr, fused.data(), 1, D, 4 * D);
  host_rmsnorm_row(fused.data(), w.ctx_norm, fused.data(), D, w.rms_eps);

  const int32_t qkv_dim = (H + 2 * KV) * hd;
  const int32_t q_dim = H * hd;
  const int32_t kv_dim = KV * hd;
  std::vector<float> qkv(static_cast<size_t>(qkv_dim), 0.0f);

  for (int32_t l = 0; l < kDSparkLayers; ++l) {
    const auto& lw = w.layers[static_cast<size_t>(l)];
    hip_gemm_moe::host_bf16_linear(lw.w_qkv, fused.data(), nullptr, qkv.data(), 1, qkv_dim, D);
    float* k_ptr = qkv.data() + q_dim;
    const float* v_ptr = qkv.data() + q_dim + kv_dim;
    for (int32_t h = 0; h < KV; ++h) {
      float* kh = k_ptr + static_cast<size_t>(h * hd);
      host_rmsnorm_row(kh, lw.k_norm, kh, hd, w.rms_eps);
      host_half_rope_head(kh, hd, pos, w.cfg.rope_theta);
    }
    uint16_t* dst_k = slot_ctx.ctx_k_bf16[static_cast<size_t>(l)].data() +
                      static_cast<size_t>(pos) * static_cast<size_t>(kv_dim);
    uint16_t* dst_v = slot_ctx.ctx_v_bf16[static_cast<size_t>(l)].data() +
                      static_cast<size_t>(pos) * static_cast<size_t>(kv_dim);
    for (int32_t i = 0; i < kv_dim; ++i) {
      dst_k[i] = quant::f32_to_bf16(k_ptr[i]);
      dst_v[i] = quant::f32_to_bf16(v_ptr[i]);
    }
  }
  if (pos + 1 > slot_ctx.ctx_len) slot_ctx.ctx_len = pos + 1;
  return true;
}

// Build [K * 8, D] input matrix: row si*8+0 = anchor embed, rows si*8+1..7 = mask embed.
inline void host_interleave_anchor_masks(
    const DSparkWeightsView& w,
    const VellumDSparkBatchRequest& req,
    float* x_out) noexcept {
  const int32_t D = w.cfg.hidden;
  for (int32_t si = 0; si < req.count; ++si) {
    const int32_t tok = req.owners[static_cast<size_t>(si)].anchor_token;
    const uint16_t* emb_row =
        w.embed_bf16 + static_cast<size_t>(tok) * static_cast<size_t>(D);
    float* dst0 = x_out + static_cast<size_t>(si * kDSparkBlockSize) * static_cast<size_t>(D);
    for (int32_t d = 0; d < D; ++d) dst0[d] = quant::bf16_to_f32(emb_row[d]);
    for (int32_t r = 1; r < kDSparkBlockSize; ++r) {
      float* dst = x_out + static_cast<size_t>(si * kDSparkBlockSize + r) * static_cast<size_t>(D);
      std::memcpy(dst, w.mask_embed, static_cast<size_t>(D) * sizeof(float));
    }
  }
}

// Owner-local non-causal Block-8 split-KV attention for one layer across K owners.
// Each owner si attends over its own ctx_k/ctx_v [k_start .. anchor_pos - 1] PLUS
// its own 8 current draft block rows [0..7], completely isolated from other owners.
inline void host_dspark_pair_attn_multi(
    const DSparkWeightsView& w,
    int32_t layer_idx,
    const VellumDSparkBatchRequest& req,
    std::span<const DSparkSlotContext> slot_ctxs,
    const float* Q,        // [K*8, H*hd]
    const float* drf_K,    // [K*8, KV*hd]
    const float* drf_V,    // [K*8, KV*hd]
    float* out,            // [K*8, H*hd]
    int32_t splits) noexcept {
  const int32_t H = w.cfg.n_q_heads;
  const int32_t KV = w.cfg.n_kv_heads;
  const int32_t hd = w.cfg.head_dim;
  const int32_t gqa = H / KV;
  const bool is_swa = w.cfg.layer_is_swa[static_cast<size_t>(layer_idx)];
  const int32_t swa_win = is_swa ? w.cfg.swa_window : 0;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const int32_t eff_splits = std::max(1, splits);

  std::vector<float> part_m(static_cast<size_t>(eff_splits));
  std::vector<float> part_l(static_cast<size_t>(eff_splits));
  std::vector<float> part_o(static_cast<size_t>(eff_splits) * static_cast<size_t>(hd));

  for (int32_t si = 0; si < req.count; ++si) {
    const int32_t slot = req.owners[static_cast<size_t>(si)].slot;
    const int32_t anchor_pos = req.owners[static_cast<size_t>(si)].anchor_pos;
    const auto& sctx = slot_ctxs[static_cast<size_t>(slot)];
    const uint16_t* ctx_k = sctx.ctx_k_bf16[static_cast<size_t>(layer_idx)].data();
    const uint16_t* ctx_v = sctx.ctx_v_bf16[static_cast<size_t>(layer_idx)].data();

    const int32_t k_avail = std::min(anchor_pos, sctx.ctx_len);
    const int32_t k_start = (swa_win > 0 && k_avail > swa_win) ? (k_avail - swa_win) : 0;
    const int32_t ctx_span = k_avail - k_start;

    for (int32_t r = 0; r < kDSparkBlockSize; ++r) {
      const int32_t row_idx = si * kDSparkBlockSize + r;
      for (int32_t h = 0; h < H; ++h) {
        const int32_t kvh = h / gqa;
        const float* qh = Q + (static_cast<size_t>(row_idx) * H + h) * hd;

        // Stage 1: Independent split-KV online softmax partitions.
        for (int32_t sp = 0; sp < eff_splits; ++sp) {
          float m_val = -std::numeric_limits<float>::infinity();
          float l_val = 0.0f;
          float* o_sp = part_o.data() + static_cast<size_t>(sp * hd);
          std::memset(o_sp, 0, static_cast<size_t>(hd) * sizeof(float));

          const int32_t beg = k_start + (ctx_span * sp) / eff_splits;
          const int32_t end = k_start + (ctx_span * (sp + 1)) / eff_splits;
          for (int32_t p = beg; p < end; ++p) {
            const uint16_t* kh = ctx_k + (static_cast<size_t>(p) * KV + kvh) * hd;
            const uint16_t* vh = ctx_v + (static_cast<size_t>(p) * KV + kvh) * hd;
            float dot = 0.0f;
            for (int32_t d = 0; d < hd; ++d) dot += qh[d] * quant::bf16_to_f32(kh[d]);
            const float s = dot * scale;
            const float m_new = std::max(m_val, s);
            const float alpha = std::isfinite(m_val) ? std::exp(m_val - m_new) : 0.0f;
            const float beta = std::exp(s - m_new);
            l_val = l_val * alpha + beta;
            for (int32_t d = 0; d < hd; ++d) {
              o_sp[d] = o_sp[d] * alpha + beta * quant::bf16_to_f32(vh[d]);
            }
            m_val = m_new;
          }

          // Last split appends all 8 non-causal draft block keys/values of owner si.
          if (sp == eff_splits - 1) {
            for (int32_t dr = 0; dr < kDSparkBlockSize; ++dr) {
              const int32_t drow = si * kDSparkBlockSize + dr;
              const float* kh = drf_K + (static_cast<size_t>(drow) * KV + kvh) * hd;
              const float* vh = drf_V + (static_cast<size_t>(drow) * KV + kvh) * hd;
              float dot = 0.0f;
              for (int32_t d = 0; d < hd; ++d) dot += qh[d] * kh[d];
              const float s = dot * scale;
              const float m_new = std::max(m_val, s);
              const float alpha = std::isfinite(m_val) ? std::exp(m_val - m_new) : 0.0f;
              const float beta = std::exp(s - m_new);
              l_val = l_val * alpha + beta;
              for (int32_t d = 0; d < hd; ++d) o_sp[d] = o_sp[d] * alpha + beta * vh[d];
              m_val = m_new;
            }
          }
          part_m[static_cast<size_t>(sp)] = m_val;
          part_l[static_cast<size_t>(sp)] = l_val;
        }

        // Stage 2: Exact log-sum-exp combine across all splits.
        float g_max = -std::numeric_limits<float>::infinity();
        for (int32_t sp = 0; sp < eff_splits; ++sp) {
          if (part_l[static_cast<size_t>(sp)] > 0.0f && part_m[static_cast<size_t>(sp)] > g_max) {
            g_max = part_m[static_cast<size_t>(sp)];
          }
        }
        float* dst_o = out + (static_cast<size_t>(row_idx) * H + h) * hd;
        std::memset(dst_o, 0, static_cast<size_t>(hd) * sizeof(float));
        float g_l = 0.0f;
        for (int32_t sp = 0; sp < eff_splits; ++sp) {
          if (part_l[static_cast<size_t>(sp)] <= 0.0f) continue;
          const float fac = std::exp(part_m[static_cast<size_t>(sp)] - g_max);
          g_l += part_l[static_cast<size_t>(sp)] * fac;
          const float* o_sp = part_o.data() + static_cast<size_t>(sp * hd);
          for (int32_t d = 0; d < hd; ++d) dst_o[d] += o_sp[d] * fac;
        }
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        for (int32_t d = 0; d < hd; ++d) dst_o[d] *= inv_l;
      }
    }
  }
}

// Single-pass shared BF16 unembed screen over M_scr = K * n_draft rows, returning
// top-C (C <= 512) candidate token IDs & base logits per (owner, draft_step).
inline void host_dspark_unembed_screen_multi(
    const DSparkWeightsView& w,
    const float* hidden_normed,  // [K * n_draft, D]
    int32_t m_scr,
    int32_t n_cand,
    std::vector<int32_t>& cand_ids,    // [m_scr * n_cand]
    std::vector<float>& cand_logits) {  // [m_scr * n_cand]
  const int32_t D = w.cfg.hidden;
  const int32_t V = w.vocab_size;
  const int32_t C = std::min(n_cand, V);
  cand_ids.assign(static_cast<size_t>(m_scr * C), 0);
  cand_logits.assign(static_cast<size_t>(m_scr * C), -std::numeric_limits<float>::infinity());

  std::vector<std::vector<std::pair<float, int32_t>>> all_scores(static_cast<size_t>(m_scr));
  for (int32_t r = 0; r < m_scr; ++r) all_scores[static_cast<size_t>(r)].resize(static_cast<size_t>(V));

  // Single weight pass over unembed_bf16[V, D] shared across all M_scr rows!
  std::vector<float> u_row(static_cast<size_t>(D));
  for (int32_t v = 0; v < V; ++v) {
    const uint16_t* u_bf16 = w.unembed_bf16 + static_cast<size_t>(v) * static_cast<size_t>(D);
    for (int32_t d = 0; d < D; ++d) u_row[static_cast<size_t>(d)] = quant::bf16_to_f32(u_bf16[d]);
    for (int32_t r = 0; r < m_scr; ++r) {
      const float* hr = hidden_normed + static_cast<size_t>(r * D);
      float dot = 0.0f;
      for (int32_t d = 0; d < D; ++d) dot += u_row[static_cast<size_t>(d)] * hr[d];
      all_scores[static_cast<size_t>(r)][static_cast<size_t>(v)] = {dot, v};
    }
  }

  auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;  // Deterministic smallest-ID tie-break
  };
  for (int32_t r = 0; r < m_scr; ++r) {
    auto& vec = all_scores[static_cast<size_t>(r)];
    std::partial_sort(vec.begin(), vec.begin() + C, vec.end(), cmp);
    for (int32_t c = 0; c < C; ++c) {
      cand_logits[static_cast<size_t>(r * C + c)] = vec[static_cast<size_t>(c)].first;
      cand_ids[static_cast<size_t>(r * C + c)] = vec[static_cast<size_t>(c)].second;
    }
  }
}

// Per-owner screened draw over top-C rescored logits (greedy or temperature softmax).
inline int32_t host_draw_screened_candidates(
    std::span<const int32_t> ids,
    std::span<const float> logits,
    const VellumDSparkDrawControl& draw,
    int32_t step_idx,
    DSparkCandidateDist* dist_out = nullptr) noexcept {
  const size_t C = ids.size();
  if (C == 0 || logits.size() != C) return 0;

  if (draw.greedy || draw.temperature <= 0.0f) {
    size_t best = 0;
    for (size_t i = 1; i < C; ++i) {
      if (logits[i] > logits[best] || (logits[i] == logits[best] && ids[i] < ids[best])) {
        best = i;
      }
    }
    if (dist_out) {
      dist_out->n_cand = static_cast<int32_t>(C);
      dist_out->cand_ids.assign(ids.begin(), ids.end());
      dist_out->probs.assign(C, 0.0f);
      dist_out->probs[best] = 1.0f;
    }
    return ids[best];
  }

  float max_l = logits[0];
  for (size_t i = 1; i < C; ++i) {
    if (logits[i] > max_l) max_l = logits[i];
  }
  const float inv_t = 1.0f / draw.temperature;
  std::vector<float> q(C, 0.0f);
  double z = 0.0;
  for (size_t i = 0; i < C; ++i) {
    const double e = std::exp(static_cast<double>(logits[i] - max_l) * static_cast<double>(inv_t));
    q[i] = static_cast<float>(e);
    z += e;
  }
  const double inv_z = (z > 0.0) ? (1.0 / z) : 0.0;
  for (size_t i = 0; i < C; ++i) {
    q[i] = static_cast<float>(static_cast<double>(q[i]) * inv_z);
  }

  double u = draw.uniforms[static_cast<size_t>(step_idx)];
  if (!(u >= 0.0)) u = 0.0;
  if (u >= 1.0) u = std::nextafter(1.0, 0.0);
  double cdf = 0.0;
  size_t picked = C - 1u;
  for (size_t i = 0; i < C; ++i) {
    cdf += static_cast<double>(q[i]);
    if (u < cdf) {
      picked = i;
      break;
    }
  }
  if (dist_out) {
    dist_out->n_cand = static_cast<int32_t>(C);
    dist_out->cand_ids.assign(ids.begin(), ids.end());
    dist_out->probs = std::move(q);
  }
  return ids[picked];
}

// ---------------------------------------------------------------------------
// 3. Complete Batched Multi-Owner DSpark Runner with Slot-Invariant Graph Cache
// ---------------------------------------------------------------------------

class DSparkBatchRunner {
 public:
  explicit DSparkBatchRunner(size_t max_graph_entries = 64)
      : graph_cache_(max_graph_entries) {}

  void set_ptr_gen(uint64_t ptr_gen) noexcept { ptr_gen_ = ptr_gen; }
  [[nodiscard]] uint64_t ptr_gen() const noexcept { return ptr_gen_; }
  [[nodiscard]] const hip_arena::VellumGraphCacheStats& graph_stats() const noexcept {
    return graph_cache_.stats();
  }

  // Batched multi-owner DSpark proposal (K = 1..8 slots, heterogeneous anchor_pos).
  // Produces bitwise-identical results to K independent solo `dspark_draft_one` calls
  // when `exact_split_override == 1` (single-split exact reference) or matching Splits.
  [[nodiscard]] bool dspark_draft_many(
      const DSparkWeightsView& w,
      std::span<const DSparkSlotContext> slot_ctxs,
      const VellumDSparkBatchRequest& req,
      VellumDSparkBatchResult& out,
      std::string& err,
      std::vector<std::vector<DSparkCandidateDist>>* dists_out = nullptr,
      int32_t exact_split_override = 0) {
    const int32_t max_slots = static_cast<int32_t>(slot_ctxs.size());
    if (!req.validate(max_slots)) {
      err = "dspark_draft_many: invalid batch request";
      return false;
    }
    const int32_t K = req.count;
    const int32_t D = w.cfg.hidden;
    const int32_t H = w.cfg.n_q_heads;
    const int32_t KV = w.cfg.n_kv_heads;
    const int32_t hd = w.cfg.head_dim;
    const int32_t inter = w.cfg.inter;
    const int32_t R = w.cfg.markov_rank;

    int32_t max_draft = 0;
    int32_t max_pos = 0;
    bool any_stochastic = false;
    int32_t max_screen = 1;
    for (int32_t si = 0; si < K; ++si) {
      const auto& o = req.owners[static_cast<size_t>(si)];
      if (o.max_draft > max_draft) max_draft = o.max_draft;
      if (o.anchor_pos > max_pos) max_pos = o.anchor_pos;
      if (!o.draw.greedy && o.draw.temperature > 0.0f) any_stochastic = true;
      if (o.draw.screen_candidates > max_screen) max_screen = o.draw.screen_candidates;
    }
    const int32_t full_splits =
        (exact_split_override > 0)
            ? exact_split_override
            : select_dspark_full_splits(K, max_pos, w.split_kv_threshold);

    // Slot-permutation-invariant graph cache lookup / capture accounting.
    const auto gkey = make_dspark_graph_key(K, max_draft, any_stochastic, full_splits);
    auto ghit = graph_cache_.lookup(gkey, ptr_gen_);
    out.graph_replayed = ghit.has_value();
    if (!ghit.has_value()) {
      graph_cache_.insert(gkey, reinterpret_cast<void*>(++next_graph_id_), ptr_gen_);
    }

    const int32_t B_tot = K * kDSparkBlockSize;
    std::vector<float> x(static_cast<size_t>(B_tot * D), 0.0f);
    std::vector<float> x_norm(static_cast<size_t>(B_tot * D), 0.0f);
    host_interleave_anchor_masks(w, req, x.data());

    const int32_t q_dim = H * hd;
    const int32_t kv_dim = KV * hd;
    const int32_t qkv_dim = q_dim + 2 * kv_dim;
    std::vector<float> qkv(static_cast<size_t>(B_tot * qkv_dim), 0.0f);
    std::vector<float> Q(static_cast<size_t>(B_tot * q_dim), 0.0f);
    std::vector<float> drf_K(static_cast<size_t>(B_tot * kv_dim), 0.0f);
    std::vector<float> drf_V(static_cast<size_t>(B_tot * kv_dim), 0.0f);
    std::vector<float> attn_out(static_cast<size_t>(B_tot * q_dim), 0.0f);
    std::vector<float> proj_out(static_cast<size_t>(B_tot * D), 0.0f);
    std::vector<float> gate(static_cast<size_t>(B_tot * inter), 0.0f);
    std::vector<float> up(static_cast<size_t>(B_tot * inter), 0.0f);
    std::vector<float> ffn_mid(static_cast<size_t>(B_tot * inter), 0.0f);

    // 3-layer non-causal DSpark transformer sharing weights across all K * 8 rows!
    for (int32_t l = 0; l < kDSparkLayers; ++l) {
      const auto& lw = w.layers[static_cast<size_t>(l)];
      for (int32_t b = 0; b < B_tot; ++b) {
        host_rmsnorm_row(x.data() + static_cast<size_t>(b * D), lw.attn_norm,
                         x_norm.data() + static_cast<size_t>(b * D), D, w.rms_eps);
      }
      hip_gemm_moe::host_bf16_linear(
          lw.w_qkv, x_norm.data(), nullptr, qkv.data(), B_tot, qkv_dim, D);

      for (int32_t si = 0; si < K; ++si) {
        const int32_t base_pos = req.owners[static_cast<size_t>(si)].anchor_pos;
        for (int32_t r = 0; r < kDSparkBlockSize; ++r) {
          const int32_t b = si * kDSparkBlockSize + r;
          const float* src = qkv.data() + static_cast<size_t>(b * qkv_dim);
          float* qb = Q.data() + static_cast<size_t>(b * q_dim);
          float* kb = drf_K.data() + static_cast<size_t>(b * kv_dim);
          float* vb = drf_V.data() + static_cast<size_t>(b * kv_dim);
          std::memcpy(qb, src, static_cast<size_t>(q_dim) * sizeof(float));
          std::memcpy(kb, src + q_dim, static_cast<size_t>(kv_dim) * sizeof(float));
          std::memcpy(vb, src + q_dim + kv_dim, static_cast<size_t>(kv_dim) * sizeof(float));
          for (int32_t h = 0; h < H; ++h) {
            float* qh = qb + static_cast<size_t>(h * hd);
            host_rmsnorm_row(qh, lw.q_norm, qh, hd, w.rms_eps);
            host_half_rope_head(qh, hd, base_pos + r, w.cfg.rope_theta);
          }
          for (int32_t h = 0; h < KV; ++h) {
            float* kh = kb + static_cast<size_t>(h * hd);
            host_rmsnorm_row(kh, lw.k_norm, kh, hd, w.rms_eps);
            host_half_rope_head(kh, hd, base_pos + r, w.cfg.rope_theta);
          }
        }
      }

      const int32_t layer_splits = w.cfg.layer_is_swa[static_cast<size_t>(l)] ? 1 : full_splits;
      host_dspark_pair_attn_multi(
          w, l, req, slot_ctxs, Q.data(), drf_K.data(), drf_V.data(),
          attn_out.data(), layer_splits);

      hip_gemm_moe::host_bf16_linear(
          lw.w_o, attn_out.data(), nullptr, proj_out.data(), B_tot, D, q_dim);
      for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];

      // FFN: RMSNorm -> SwiGLU -> Down -> Residual.
      for (int32_t b = 0; b < B_tot; ++b) {
        host_rmsnorm_row(x.data() + static_cast<size_t>(b * D), lw.ffn_norm,
                         x_norm.data() + static_cast<size_t>(b * D), D, w.rms_eps);
      }
      hip_gemm_moe::host_bf16_linear(
          lw.w_gate, x_norm.data(), nullptr, gate.data(), B_tot, inter, D);
      hip_gemm_moe::host_bf16_linear(
          lw.w_up, x_norm.data(), nullptr, up.data(), B_tot, inter, D);
      for (size_t i = 0; i < ffn_mid.size(); ++i) {
        const float g = gate[i];
        const float silu_g = g / (1.0f + std::exp(-g));
        ffn_mid[i] = silu_g * up[i];
      }
      hip_gemm_moe::host_bf16_linear(
          lw.w_down, ffn_mid.data(), nullptr, proj_out.data(), B_tot, D, inter);
      for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];
    }

    // Gather & final-norm draft rows [si*8 + 1 .. si*8 + max_draft] -> shared top-C screen!
    const int32_t m_scr = K * max_draft;
    std::vector<float> scr_hid(static_cast<size_t>(m_scr * D), 0.0f);
    for (int32_t si = 0; si < K; ++si) {
      for (int32_t t = 0; t < max_draft; ++t) {
        const float* src = x.data() + static_cast<size_t>((si * kDSparkBlockSize + 1 + t) * D);
        float* dst = scr_hid.data() + static_cast<size_t>((si * max_draft + t) * D);
        host_rmsnorm_row(src, w.final_norm, dst, D, w.rms_eps);
      }
    }

    const int32_t C = std::min({max_screen, kDSparkMaxScreenCand, w.vocab_size});
    std::vector<int32_t> cand_ids;
    std::vector<float> cand_base;
    host_dspark_unembed_screen_multi(w, scr_hid.data(), m_scr, C, cand_ids, cand_base);

    // Rank-R Markov RNN update + C-candidate rescore + per-owner screened draw.
    out.count = K;
    if (dists_out) dists_out->assign(static_cast<size_t>(K), {});
    std::vector<float> h_rnn(static_cast<size_t>(R));
    std::vector<float> emb_f32(static_cast<size_t>(D));
    std::vector<float> rnn_in(static_cast<size_t>(R));
    std::vector<float> rnn_rec(static_cast<size_t>(R));
    std::vector<float> corr(static_cast<size_t>(D));
    std::vector<float> rescored(static_cast<size_t>(C));

    for (int32_t si = 0; si < K; ++si) {
      const auto& o = req.owners[static_cast<size_t>(si)];
      auto& res = out.owners[static_cast<size_t>(si)];
      res = {};
      res.slot = o.slot;
      res.n_drafted = o.max_draft;
      res.valid = true;

      const auto& sctx = slot_ctxs[static_cast<size_t>(o.slot)];
      std::memcpy(h_rnn.data(), sctx.frnn_init.data(), static_cast<size_t>(R) * sizeof(float));
      if (dists_out) (*dists_out)[static_cast<size_t>(si)].resize(static_cast<size_t>(o.max_draft));

      int32_t prev_tok = o.anchor_token;
      for (int32_t t = 0; t < o.max_draft; ++t) {
        const uint16_t* erow =
            w.embed_bf16 + static_cast<size_t>(prev_tok) * static_cast<size_t>(D);
        for (int32_t d = 0; d < D; ++d) emb_f32[static_cast<size_t>(d)] = quant::bf16_to_f32(erow[d]);

        hip_gemm_moe::host_bf16_linear(
            w.markov_in_bf16, emb_f32.data(), w.markov_bias, rnn_in.data(), 1, R, D);
        hip_gemm_moe::host_bf16_linear(
            w.markov_h_bf16, h_rnn.data(), nullptr, rnn_rec.data(), 1, R, R);
        for (int32_t r = 0; r < R; ++r) {
          h_rnn[static_cast<size_t>(r)] =
              std::tanh(rnn_in[static_cast<size_t>(r)] + rnn_rec[static_cast<size_t>(r)]);
        }
        hip_gemm_moe::host_bf16_linear(
            w.markov_out_bf16, h_rnn.data(), nullptr, corr.data(), 1, D, R);

        const size_t base_off = static_cast<size_t>((si * max_draft + t) * C);
        for (int32_t c = 0; c < C; ++c) {
          const int32_t tid = cand_ids[base_off + static_cast<size_t>(c)];
          const uint16_t* urow = w.unembed_bf16 + static_cast<size_t>(tid) * static_cast<size_t>(D);
          float delta = 0.0f;
          for (int32_t d = 0; d < D; ++d) {
            delta += quant::bf16_to_f32(urow[d]) * corr[static_cast<size_t>(d)];
          }
          rescored[static_cast<size_t>(c)] = cand_base[base_off + static_cast<size_t>(c)] + delta;
        }

        const int32_t owner_c = std::min(o.draw.screen_candidates, C);
        DSparkCandidateDist* dptr =
            dists_out ? &(*dists_out)[static_cast<size_t>(si)][static_cast<size_t>(t)] : nullptr;
        const int32_t picked = host_draw_screened_candidates(
            std::span<const int32_t>(cand_ids.data() + base_off, static_cast<size_t>(owner_c)),
            std::span<const float>(rescored.data(), static_cast<size_t>(owner_c)),
            o.draw, t, dptr);
        res.tokens[static_cast<size_t>(t)] = picked;
        prev_tok = picked;
      }
    }
    return true;
  }

 private:
  hip_arena::VellumGraphCache<void*> graph_cache_;
  uint64_t ptr_gen_ = 1;
  uintptr_t next_graph_id_ = 1;
};

// ---------------------------------------------------------------------------
// 4. AMD ROCm/HIP RDNA3.5 (gfx1151) Batched DSpark Kernels
// ---------------------------------------------------------------------------

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

namespace hip_kernels {

__device__ __forceinline__ float ds_bf16_to_f32(uint16_t b) noexcept {
  return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t ds_f32_to_bf16(float f) noexcept {
  const uint32_t bits = __float_as_uint(f);
  const uint32_t bias = 0x7fffu + ((bits >> 16u) & 1u);
  return static_cast<uint16_t>((bits + bias) >> 16u);
}

// 4A. Batched context scatter: packs [B, kv_dim] FP32 -> per-slot BF16 ring at pos[b].
__global__ void __launch_bounds__(256) k_dspark_scatter_ctx_bf16(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    uint16_t* const* __restrict__ slot_ctx_k,
    uint16_t* const* __restrict__ slot_ctx_v,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ positions,
    int32_t B,
    int32_t kv_dim) {
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (b >= B || d >= kv_dim) return;
  const int32_t sl = slots[b];
  const int32_t pos = positions[b];
  const size_t src_off = static_cast<size_t>(b) * static_cast<size_t>(kv_dim) + d;
  const size_t dst_off = static_cast<size_t>(pos) * static_cast<size_t>(kv_dim) + d;
  slot_ctx_k[sl][dst_off] = ds_f32_to_bf16(k_src[src_off]);
  slot_ctx_v[sl][dst_off] = ds_f32_to_bf16(v_src[src_off]);
}

// 4B. Interleave K anchor token embeddings + 7 mask rows each into [K*8, D].
__global__ void __launch_bounds__(256) k_embed_interleave_masks_multi(
    const uint16_t* __restrict__ embed_bf16,
    const float* __restrict__ mask_embed,
    const int32_t* __restrict__ anchor_tokens,
    float* __restrict__ x_out,
    int32_t K,
    int32_t D) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (row >= K * kDSparkBlockSize || d >= D) return;
  const int32_t si = row / kDSparkBlockSize;
  const int32_t r = row % kDSparkBlockSize;
  float val = 0.0f;
  if (r == 0) {
    const int32_t tok = anchor_tokens[si];
    val = ds_bf16_to_f32(embed_bf16[static_cast<size_t>(tok) * static_cast<size_t>(D) + d]);
  } else {
    val = mask_embed[d];
  }
  x_out[static_cast<size_t>(row) * static_cast<size_t>(D) + d] = val;
}

// 4C. Fused QKV split + Q/K RMSNorm + Half-RoPE for K*8 rows.
// Grid: (H + 2*KV, K*8), Block: 128 (head_dim <= 128).
__global__ void __launch_bounds__(128) k_dspark_split_qkv_norm_rope_multi(
    const float* __restrict__ qkv,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const int32_t* __restrict__ anchor_pos,
    float* __restrict__ Q,
    float* __restrict__ drf_K,
    float* __restrict__ drf_V,
    int32_t H,
    int32_t KV,
    int32_t hd,
    float rms_eps,
    float rope_theta) {
  const int32_t head_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid >= hd) return;

  const int32_t si = row / kDSparkBlockSize;
  const int32_t r = row % kDSparkBlockSize;
  const int32_t pos = anchor_pos[si] + r;
  const int32_t qkv_dim = (H + 2 * KV) * hd;
  const float x = qkv[static_cast<size_t>(row) * static_cast<size_t>(qkv_dim) +
                      static_cast<size_t>(head_idx * hd + tid)];

  if (head_idx >= H + KV) {
    const int32_t vh = head_idx - (H + KV);
    drf_V[(static_cast<size_t>(row) * KV + vh) * hd + tid] = x;
    return;
  }

  __shared__ float s_buf[128];
  __shared__ float s_sum[4];
  const float sq = x * x;
  float wsum = sq;
  for (int32_t off = 16; off > 0; off >>= 1) wsum += __shfl_xor(wsum, off, 32);
  if ((tid & 31) == 0) s_sum[tid >> 5] = wsum;
  __syncthreads();
  const float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
  const float inv = rsqrtf(tot / static_cast<float>(hd) + rms_eps);
  const float* nw = (head_idx < H) ? q_norm : k_norm;
  s_buf[tid] = x * inv * (nw ? nw[tid] : 1.0f);
  __syncthreads();

  const int32_t rot_dim = hd >> 1;
  const int32_t half_rot = rot_dim >> 1;
  float out_v = s_buf[tid];
  if (tid < rot_dim) {
    const int32_t pair_i = (tid < half_rot) ? tid : (tid - half_rot);
    const float freq = __powf(rope_theta, -2.0f * static_cast<float>(pair_i) / static_cast<float>(rot_dim));
    float s_a = 0.0f;
    float c_a = 1.0f;
    __sincosf(static_cast<float>(pos) * freq, &s_a, &c_a);
    const float a0 = s_buf[pair_i];
    const float a1 = s_buf[pair_i + half_rot];
    out_v = (tid < half_rot) ? (a0 * c_a - a1 * s_a) : (a0 * s_a + a1 * c_a);
  }

  if (head_idx < H) {
    Q[(static_cast<size_t>(row) * H + head_idx) * hd + tid] = out_v;
  } else {
    const int32_t kh = head_idx - H;
    drf_K[(static_cast<size_t>(row) * KV + kh) * hd + tid] = out_v;
  }
}

// 4D. Owner-Local Split-KV Pair Attention (2 query rows per WG, pointer-table indirection).
// Grid: (H * Splits, K * 4), Block: 128 (hd == 128).
template <int Splits>
__global__ void __launch_bounds__(128) k_dspark_pair_attn_multi(
    const float* __restrict__ Q,
    uint16_t* const* __restrict__ ctx_k_ptrs,
    uint16_t* const* __restrict__ ctx_v_ptrs,
    const float* __restrict__ drf_K,
    const float* __restrict__ drf_V,
    const int32_t* __restrict__ slot_arr,
    const int32_t* __restrict__ anchor_pos,
    float* __restrict__ part_m,  // [K*8, H, Splits]
    float* __restrict__ part_l,  // [K*8, H, Splits]
    float* __restrict__ part_o,  // [K*8, H, Splits, hd]
    int32_t H,
    int32_t KV,
    int32_t swa_win) {
  constexpr int32_t kHd = 128;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.x) / Splits;
  const int32_t sp = static_cast<int32_t>(blockIdx.x) % Splits;
  const int32_t si = static_cast<int32_t>(blockIdx.y) >> 2;
  const int32_t pair = static_cast<int32_t>(blockIdx.y) & 3;
  const int32_t r0 = si * kDSparkBlockSize + pair * 2;
  const int32_t r1 = r0 + 1;
  const int32_t sl = slot_arr[si];
  const int32_t apos = anchor_pos[si];
  const int32_t kvh = h / (H / KV);
  const float scale = rsqrtf(static_cast<float>(kHd));

  const float q0 = Q[(static_cast<size_t>(r0) * H + h) * kHd + tid];
  const float q1 = Q[(static_cast<size_t>(r1) * H + h) * kHd + tid];

  const int32_t k_start = (swa_win > 0 && apos > swa_win) ? (apos - swa_win) : 0;
  const int32_t span = apos - k_start;
  const int32_t beg = k_start + (span * sp) / Splits;
  const int32_t end = k_start + (span * (sp + 1)) / Splits;

  const uint16_t* ck = ctx_k_ptrs[sl];
  const uint16_t* cv = ctx_v_ptrs[sl];

  float m0 = -1e30f, l0 = 0.0f, o0 = 0.0f;
  float m1 = -1e30f, l1 = 0.0f, o1 = 0.0f;
  __shared__ float s_red[4][2];

  auto step_kv = [&](float kv_k, float kv_v) {
    float d0 = q0 * kv_k;
    float d1 = q1 * kv_k;
    for (int32_t off = 16; off > 0; off >>= 1) {
      d0 += __shfl_xor(d0, off, 32);
      d1 += __shfl_xor(d1, off, 32);
    }
    if ((tid & 31) == 0) {
      s_red[tid >> 5][0] = d0;
      s_red[tid >> 5][1] = d1;
    }
    __syncthreads();
    const float sc0 = (s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0]) * scale;
    const float sc1 = (s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1]) * scale;
    __syncthreads();

    const float nm0 = fmaxf(m0, sc0);
    const float a0 = (l0 > 0.0f) ? __expf(m0 - nm0) : 0.0f;
    const float b0 = __expf(sc0 - nm0);
    l0 = l0 * a0 + b0;
    o0 = o0 * a0 + b0 * kv_v;
    m0 = nm0;

    const float nm1 = fmaxf(m1, sc1);
    const float a1 = (l1 > 0.0f) ? __expf(m1 - nm1) : 0.0f;
    const float b1 = __expf(sc1 - nm1);
    l1 = l1 * a1 + b1;
    o1 = o1 * a1 + b1 * kv_v;
    m1 = nm1;
  };

  for (int32_t p = beg; p < end; ++p) {
    const size_t off = (static_cast<size_t>(p) * KV + kvh) * kHd + tid;
    step_kv(ds_bf16_to_f32(ck[off]), ds_bf16_to_f32(cv[off]));
  }
  if (sp == Splits - 1) {
    for (int32_t dr = 0; dr < kDSparkBlockSize; ++dr) {
      const size_t off = (static_cast<size_t>(si * kDSparkBlockSize + dr) * KV + kvh) * kHd + tid;
      step_kv(drf_K[off], drf_V[off]);
    }
  }

  const size_t idx0 = (static_cast<size_t>(r0) * H + h) * Splits + sp;
  const size_t idx1 = (static_cast<size_t>(r1) * H + h) * Splits + sp;
  if (tid == 0) {
    part_m[idx0] = m0;
    part_l[idx0] = l0;
    part_m[idx1] = m1;
    part_l[idx1] = l1;
  }
  part_o[idx0 * kHd + tid] = o0;
  part_o[idx1 * kHd + tid] = o1;
}

template <int Splits>
__global__ void __launch_bounds__(128) k_dspark_pair_attn_reduce(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    float* __restrict__ out,
    int32_t H) {
  constexpr int32_t kHd = 128;
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const size_t base = (static_cast<size_t>(row) * H + h) * Splits;

  float gm = -1e30f;
  for (int32_t sp = 0; sp < Splits; ++sp) {
    if (part_l[base + sp] > 0.0f) gm = fmaxf(gm, part_m[base + sp]);
  }
  float gl = 0.0f;
  float go = 0.0f;
  for (int32_t sp = 0; sp < Splits; ++sp) {
    const float pl = part_l[base + sp];
    if (pl <= 0.0f) continue;
    const float fac = __expf(part_m[base + sp] - gm);
    gl += pl * fac;
    go += part_o[(base + sp) * kHd + tid] * fac;
  }
  out[(static_cast<size_t>(row) * H + h) * kHd + tid] = (gl > 0.0f) ? (go / gl) : 0.0f;
}

// 4E. Shared BF16 Unembed Screen Tile Kernel (reads each unembed row once for T_TILE draft rows).
template <int TTile>
__global__ void __launch_bounds__(256) k_dspark_unembed_screen_multi(
    const uint16_t* __restrict__ unembed_bf16,
    const float* __restrict__ hidden_tile,  // [TTile, D]
    float* __restrict__ logits_out,         // [TTile, V]
    int32_t V,
    int32_t D) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t v = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  if (v >= V) return;

  const uint16_t* u_row = unembed_bf16 + static_cast<size_t>(v) * static_cast<size_t>(D);
  float acc[TTile];
  for (int32_t t = 0; t < TTile; ++t) acc[t] = 0.0f;
  for (int32_t d = lane; d < D; d += 32) {
    const float uv = ds_bf16_to_f32(u_row[d]);
    for (int32_t t = 0; t < TTile; ++t) {
      acc[t] += uv * hidden_tile[static_cast<size_t>(t * D + d)];
    }
  }
  for (int32_t t = 0; t < TTile; ++t) {
    for (int32_t off = 16; off > 0; off >>= 1) acc[t] += __shfl_xor(acc[t], off, 32);
    if (lane == 0) logits_out[static_cast<size_t>(t) * static_cast<size_t>(V) + v] = acc[t];
  }
}

// 4F. Batched Candidate Rescore & Screened Draw Kernel (one WG per owner, up to 512 candidates).
__global__ void __launch_bounds__(256) k_dspark_cand_rescore_multi(
    const uint16_t* __restrict__ unembed_bf16,
    const int32_t* __restrict__ cand_ids,    // [K, C]
    const float* __restrict__ cand_base,     // [K, C]
    const float* __restrict__ corr,          // [K, D]
    float* __restrict__ cand_out,            // [K, C]
    int32_t K,
    int32_t C,
    int32_t D) {
  const int32_t si = static_cast<int32_t>(blockIdx.y);
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  if (si >= K || c >= C) return;

  const size_t ci = static_cast<size_t>(si * C + c);
  const int32_t tok = cand_ids[ci];
  const uint16_t* u_row = unembed_bf16 + static_cast<size_t>(tok) * static_cast<size_t>(D);
  const float* cr = corr + static_cast<size_t>(si * D);
  float dot = 0.0f;
  for (int32_t d = lane; d < D; d += 32) dot += ds_bf16_to_f32(u_row[d]) * cr[d];
  for (int32_t off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
  if (lane == 0) cand_out[ci] = cand_base[ci] + dot;
}

}  // namespace hip_kernels
#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

}  // namespace kps::keel::hip_dspark
