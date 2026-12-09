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

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
#include "kps/keel/gpu_compat.hpp"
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

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

namespace hip_kernels {

__device__ __forceinline__ float ds_bf16_to_f32(uint16_t b) noexcept {
  return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t ds_f32_to_bf16(float f) noexcept {
  const uint32_t bits = __float_as_uint(f);
  const uint32_t bias = 0x7fffu + ((bits >> 16u) & 1u);
  return static_cast<uint16_t>((bits + bias) >> 16u);
}

__device__ __forceinline__ float ds_f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
  const uint32_t exp = (h >> 10u) & 0x1fu;
  const uint32_t mant = h & 0x03ffu;
  if (exp == 0u) {
    if (mant == 0u) return __uint_as_float(sign);
    return __uint_as_float(sign) +
           static_cast<float>(mant) * (sign ? -5.9604644775390625e-8f : 5.9604644775390625e-8f);
  }
  if (exp == 31u) return __uint_as_float(sign | 0x7f800000u | (mant << 13u));
  return __uint_as_float(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

__device__ __forceinline__ float ds_warp_sum32(float v) noexcept {
  for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
  return v;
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

// 4A2. Fuse 4 target tap hidden tensors [M, D] with softmax weights (w0..w3) + RMSNorm -> [M, D].
// Grid: (M,), Block: 256
__global__ void __launch_bounds__(256) k_dspark_fuse_taps_rmsnorm_f32(
    const float* __restrict__ tap0,
    const float* __restrict__ tap1,
    const float* __restrict__ tap2,
    const float* __restrict__ tap3,
    float w0, float w1, float w2, float w3,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    int32_t M,
    int32_t D,
    float rms_eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (m >= M) return;
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float* t0 = tap0 + row_off;
  const float* t1 = tap1 + row_off;
  const float* t2 = tap2 + row_off;
  const float* t3 = tap3 + row_off;
  float* dst = out + row_off;

  float ss = 0.0f;
  for (int32_t d = tid; d < D; d += 256) {
    const float v = fmaf(w0, t0[d], fmaf(w1, t1[d], fmaf(w2, t2[d], w3 * t3[d])));
    dst[d] = v;
    ss = fmaf(v, v, ss);
  }
  ss = ds_warp_sum32(ss);
  __shared__ float s_w[8];
  if ((tid & 31) == 0) s_w[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.0f;
  for (int32_t i = 0; i < 8; ++i) tot += s_w[i];
  const float inv = rsqrtf(tot / static_cast<float>(D) + rms_eps);
  for (int32_t d = tid; d < D; d += 256) {
    dst[d] = dst[d] * inv * (norm_w ? norm_w[d] : 1.0f);
  }
}

// 4A3. Fuse 4 target taps + dspark_norm -> scatter BF16 f_rnn[slot][pos % ring_cap, D].
// Grid: (M,), Block: 256
__global__ void __launch_bounds__(256) k_dspark_fuse_taps_scatter_frnn_bf16(
    const float* __restrict__ tap0,
    const float* __restrict__ tap1,
    const float* __restrict__ tap2,
    const float* __restrict__ tap3,
    float w0, float w1, float w2, float w3,
    const float* __restrict__ norm_w,
    uint16_t* const* __restrict__ frnn_ptrs,
    const int32_t* __restrict__ row_slot_pos_pairs,  // packed [slot, pos] pairs (QrkvRowMeta layout)
    int32_t M,
    int32_t D,
    int32_t ring_cap,
    float rms_eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (m >= M) return;
  const int32_t sl = row_slot_pos_pairs[m * 2 + 0];
  const int32_t pos = row_slot_pos_pairs[m * 2 + 1];
  if (sl < 0 || pos < 0 || ring_cap <= 0) return;

  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float* t0 = tap0 + row_off;
  const float* t1 = tap1 + row_off;
  const float* t2 = tap2 + row_off;
  const float* t3 = tap3 + row_off;

  // Compute fused values once into LDS (D <= 4096 -> <= 16 KB LDS).
  __shared__ float s_x[4096];
  float ss = 0.0f;
  for (int32_t d = tid; d < D; d += 256) {
    const float v = fmaf(w0, t0[d], fmaf(w1, t1[d], fmaf(w2, t2[d], w3 * t3[d])));
    s_x[d] = v;
    ss = fmaf(v, v, ss);
  }
  ss = ds_warp_sum32(ss);
  __shared__ float s_w[8];
  if ((tid & 31) == 0) s_w[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.0f;
  for (int32_t i = 0; i < 8; ++i) tot += s_w[i];
  const float inv = rsqrtf(tot / static_cast<float>(D) + rms_eps);
  const int32_t rpos = pos % ring_cap;
  uint16_t* dst = frnn_ptrs[sl] + static_cast<size_t>(rpos) * static_cast<size_t>(D);
  for (int32_t d = tid; d < D; d += 256) {
    dst[d] = ds_f32_to_bf16(s_x[d] * inv * (norm_w ? norm_w[d] : 1.0f));
  }
}

// 4A4. Split fused [K_ctx, V_ctx] ([M, 2*KV*hd]) -> K_ctx RMSNorm + RoPE -> scatter BF16 into per-slot KV ring.
// Grid: (2 * KV, M), Block: 128 (hd <= 128)
__global__ void __launch_bounds__(128) k_dspark_ctx_kv_norm_rope_scatter_bf16(
    const float* __restrict__ kv_src,
    const float* __restrict__ k_ctx_norm,
    uint16_t* const* __restrict__ slot_ctx_k,
    uint16_t* const* __restrict__ slot_ctx_v,
    const int32_t* __restrict__ row_slot_pos_pairs,
    int32_t M,
    int32_t KV,
    int32_t hd,
    int32_t ring_cap,
    int32_t rope_dim,
    float rms_eps,
    float rope_theta) {
  const int32_t h_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (m >= M || tid >= hd || ring_cap <= 0) return;

  const int32_t sl = row_slot_pos_pairs[m * 2 + 0];
  const int32_t pos = row_slot_pos_pairs[m * 2 + 1];
  if (sl < 0 || pos < 0) return;
  const int32_t rpos = (ring_cap > 0) ? (pos % ring_cap) : pos;
  const int32_t kv_dim = KV * hd;
  const float x = kv_src[static_cast<size_t>(m) * static_cast<size_t>(2 * kv_dim) +
                         static_cast<size_t>(h_idx * hd + tid)];

  if (h_idx >= KV) {
    const int32_t vh = h_idx - KV;
    slot_ctx_v[sl][(static_cast<size_t>(rpos) * KV + vh) * hd + tid] = ds_f32_to_bf16(x);
    return;
  }

  __shared__ float s_buf[128];
  __shared__ float s_sum[4];
  float wsum = ds_warp_sum32(x * x);
  if ((tid & 31) == 0) s_sum[tid >> 5] = wsum;
  __syncthreads();
  const float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
  const float inv = rsqrtf(tot / static_cast<float>(hd) + rms_eps);
  s_buf[tid] = x * inv * (k_ctx_norm ? k_ctx_norm[tid] : 1.0f);
  __syncthreads();

  const int32_t rot_dim = (rope_dim > 0 && rope_dim <= hd) ? rope_dim : hd;
  const int32_t half_rot = rot_dim >> 1;
  float out_v = s_buf[tid];
  if (tid < rot_dim) {
    const int32_t pair_i = (tid < half_rot) ? tid : (tid - half_rot);
    const float freq =
        __powf(rope_theta, -2.0f * static_cast<float>(pair_i) / static_cast<float>(rot_dim));
    float s_a = 0.0f;
    float c_a = 1.0f;
    __sincosf(static_cast<float>(pos) * freq, &s_a, &c_a);
    const float a0 = s_buf[pair_i];
    const float a1 = s_buf[pair_i + half_rot];
    out_v = (tid < half_rot) ? (a0 * c_a - a1 * s_a) : (a0 * s_a + a1 * c_a);
  }
  slot_ctx_k[sl][(static_cast<size_t>(rpos) * KV + h_idx) * hd + tid] = ds_f32_to_bf16(out_v);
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

// 4B2. Real Q8_0 / BF16 / F32 anchor embedding + target token_embd_norm + 7 mask rows -> [K*8, D].
// Grid: (K * 8,), Block: 256
__global__ void __launch_bounds__(256) k_dspark_embed_interleave_norm_multi(
    const uint8_t* __restrict__ embed_raw,
    uint32_t embd_fmt,  // 8=Q8_0, 30=BF16, 0=F32
    const float* __restrict__ embed_norm_w,
    const float* __restrict__ mask_embed,
    const int32_t* __restrict__ anchor_tokens,
    float* __restrict__ x_out,
    int32_t K,
    int32_t D,
    float rms_eps) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (row >= K * kDSparkBlockSize) return;
  const int32_t si = row / kDSparkBlockSize;
  const int32_t r = row % kDSparkBlockSize;
  float* dst = x_out + static_cast<size_t>(row) * static_cast<size_t>(D);

  if (r > 0) {
    for (int32_t d = tid; d < D; d += 256) dst[d] = mask_embed[d];
    return;
  }

  const int32_t tok = anchor_tokens[si];
  const size_t n_blocks = static_cast<size_t>(D / 32);
  float ss = 0.0f;
  for (int32_t d = tid; d < D; d += 256) {
    float v = 0.0f;
    if (embd_fmt == 8u) {
      const size_t blk = static_cast<size_t>(d >> 5);
      const int32_t q_i = d & 31;
      const uint8_t* bp = embed_raw + (static_cast<size_t>(tok) * n_blocks + blk) * 34u;
      const uint16_t d16 = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
      v = ds_f16_to_f32(d16) * static_cast<float>(static_cast<int8_t>(bp[2 + q_i]));
    } else if (embd_fmt == 0u) {
      v = reinterpret_cast<const float*>(embed_raw)[static_cast<size_t>(tok) * static_cast<size_t>(D) + d];
    } else {
      v = ds_bf16_to_f32(
          reinterpret_cast<const uint16_t*>(embed_raw)[static_cast<size_t>(tok) * static_cast<size_t>(D) + d]);
    }
    dst[d] = v;
    ss = fmaf(v, v, ss);
  }
  if (!embed_norm_w) return;
  ss = ds_warp_sum32(ss);
  __shared__ float s_w[8];
  if ((tid & 31) == 0) s_w[tid >> 5] = ss;
  __syncthreads();
  float tot = 0.0f;
  for (int32_t i = 0; i < 8; ++i) tot += s_w[i];
  const float inv = rsqrtf(tot / static_cast<float>(D) + rms_eps);
  for (int32_t d = tid; d < D; d += 256) {
    dst[d] = dst[d] * inv * embed_norm_w[d];
  }
}

// 4C. Fused QKV split + Q/K RMSNorm + RoPE (half or full rope_dim) for K*8 rows.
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
    int32_t rope_dim,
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

  const int32_t rot_dim = (rope_dim > 0 && rope_dim <= hd) ? rope_dim : hd;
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
    int32_t swa_win,
    int32_t ring_cap) {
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
  const int32_t span = (apos > k_start) ? (apos - k_start) : 0;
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
    const int32_t rp = (ring_cap > 0) ? (p % ring_cap) : p;
    const size_t off = (static_cast<size_t>(rp) * KV + kvh) * kHd + tid;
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

// 4E0. Gather draft hidden rows cur[si*8 + 1 + t, D] -> scr_cur[si*n_draft + t, D].
__global__ void __launch_bounds__(256) k_dspark_gather_draft_rows(
    const float* __restrict__ cur,
    float* __restrict__ dst,
    int32_t K,
    int32_t n_draft,
    int32_t D) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t tot = K * n_draft * D;
  if (idx >= tot) return;
  const int32_t row = idx / D;
  const int32_t d = idx - row * D;
  const int32_t si = row / n_draft;
  const int32_t t = row - si * n_draft;
  dst[idx] = cur[static_cast<size_t>(si * kDSparkBlockSize + 1 + t) * static_cast<size_t>(D) + d];
}

// 4E1. Load f_rnn[slot][(anchor_pos - 1) % ring_cap] + zero Markov state + init prev_tok = anchor.
// Grid: (ceil(max(D, rank)/256), K), Block: 256
__global__ void __launch_bounds__(256) k_dspark_init_markov_state(
    uint16_t* const* __restrict__ frnn_ptrs,
    const int32_t* __restrict__ slot_arr,
    const int32_t* __restrict__ anchor_pos,
    const int32_t* __restrict__ anchor_toks,
    float* __restrict__ dst_frnn,
    float* __restrict__ dst_state,
    int32_t* __restrict__ dst_prev_tok,
    int32_t K,
    int32_t D,
    int32_t rank,
    int32_t ring_cap) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t si = static_cast<int32_t>(blockIdx.y);
  if (si >= K) return;
  if (i == 0) dst_prev_tok[si] = anchor_toks[si];
  if (i < rank) dst_state[static_cast<size_t>(si) * static_cast<size_t>(rank) + i] = 0.0f;
  if (i < D) {
    const int32_t sl = slot_arr[si];
    const int32_t p = anchor_pos[si] - 1;
    if (p >= 0 && ring_cap > 0) {
      const int32_t rp = p % ring_cap;
      dst_frnn[static_cast<size_t>(si) * static_cast<size_t>(D) + i] =
          ds_bf16_to_f32(frnn_ptrs[sl][static_cast<size_t>(rp) * static_cast<size_t>(D) + i]);
    } else {
      dst_frnn[static_cast<size_t>(si) * static_cast<size_t>(D) + i] = 0.0f;
    }
  }
}

// 4E2. Single-pass Q8_0 Top-2-per-WG Base Unembed Screen (256 WGs -> 512 exact candidates/row!).
// Reads 491 MB Q8_0 output_weight ONCE across up to TMax (<= 8) draft rows simultaneously!
// Grid: (256,), Block: 256 (8 Wave32 warps).
template <int TMax>
__global__ void __launch_bounds__(256) k_dspark_unembed_screen_q8_0_multi(
    const uint8_t* __restrict__ unembed_q8,
    const float* __restrict__ cur_rows,   // [n_rows, D]
    float* __restrict__ cand_base,        // [n_rows, gridDim.x * 2]
    int32_t* __restrict__ cand_ids,       // [n_rows, gridDim.x * 2]
    int32_t n_rows,
    int32_t D,
    int32_t V) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  union ScreenLds {
    uint16_t cur_bf16[TMax * 2304];
    struct {
      float v[TMax * 16];
      int32_t id[TMax * 16];
    } red;
  };
  __shared__ alignas(16) ScreenLds smem;

  const int32_t tot_act = n_rows * D;
  for (int32_t idx = tid; idx < tot_act; idx += 256) {
    smem.cur_bf16[idx] = ds_f32_to_bf16(cur_rows[idx]);
  }
  __syncthreads();

  float b1_v[TMax], b2_v[TMax];
  int32_t b1_i[TMax], b2_i[TMax];
#pragma unroll
  for (int32_t t = 0; t < TMax; ++t) {
    b1_v[t] = -1e30f;
    b2_v[t] = -1e30f;
    b1_i[t] = V;
    b2_i[t] = V;
  }

  const int32_t n_blocks = D >> 5;
  const size_t row_bytes = static_cast<size_t>(n_blocks) * 34u;
  const int32_t v_stride = static_cast<int32_t>(gridDim.x) * 8;
  // 4 blocks in parallel per Wave32 (8 lanes/block x 4 elems/lane = 32 elems/block, 2x wider coalesced loads!).
  const int32_t blk_sub = lane >> 3;   // 0..3 -> 4 Q8_0 blocks in parallel
  const int32_t q4 = lane & 7;         // 0..7 -> 4 int8 weights per thread

  for (int32_t v = static_cast<int32_t>(blockIdx.x) * 8 + wave; v < V; v += v_stride) {
    const uint8_t* w_row = unembed_q8 + static_cast<size_t>(v) * row_bytes;
    float acc[TMax];
#pragma unroll
    for (int32_t t = 0; t < TMax; ++t) acc[t] = 0.0f;

    for (int32_t b0 = 0; b0 < n_blocks; b0 += 4) {
      const int32_t b = b0 + blk_sub;
      if (b < n_blocks) {
        const uint8_t* bp = w_row + static_cast<size_t>(b) * 34u;
        const uint16_t d16 = *reinterpret_cast<const uint16_t*>(bp);
        const float scale = ds_f16_to_f32(d16);
        const uint16_t q01 = *reinterpret_cast<const uint16_t*>(bp + 2 + q4 * 4);
        const uint16_t q23 = *reinterpret_cast<const uint16_t*>(bp + 4 + q4 * 4);
        const float w0 = scale * static_cast<float>(static_cast<int8_t>(q01 & 0xffu));
        const float w1 = scale * static_cast<float>(static_cast<int8_t>(q01 >> 8u));
        const float w2 = scale * static_cast<float>(static_cast<int8_t>(q23 & 0xffu));
        const float w3 = scale * static_cast<float>(static_cast<int8_t>(q23 >> 8u));
        const int32_t col = (b << 5) + q4 * 4;
#pragma unroll
        for (int32_t t = 0; t < TMax; ++t) {
          if (t < n_rows) {
            const uint2 x4 = *reinterpret_cast<const uint2*>(smem.cur_bf16 + t * D + col);
            float a = acc[t];
            a = fmaf(w0, ds_bf16_to_f32(static_cast<uint16_t>(x4.x & 0xffffu)), a);
            a = fmaf(w1, ds_bf16_to_f32(static_cast<uint16_t>(x4.x >> 16u)), a);
            a = fmaf(w2, ds_bf16_to_f32(static_cast<uint16_t>(x4.y & 0xffffu)), a);
            a = fmaf(w3, ds_bf16_to_f32(static_cast<uint16_t>(x4.y >> 16u)), a);
            acc[t] = a;
          }
        }
      }
    }
#pragma unroll
    for (int32_t t = 0; t < TMax; ++t) {
      if (t < n_rows) {
        const float z = ds_warp_sum32(acc[t]);
        if (lane == 0) {
          if (z > b1_v[t] || (z == b1_v[t] && v < b1_i[t])) {
            b2_v[t] = b1_v[t];
            b2_i[t] = b1_i[t];
            b1_v[t] = z;
            b1_i[t] = v;
          } else if (z > b2_v[t] || (z == b2_v[t] && v < b2_i[t])) {
            b2_v[t] = z;
            b2_i[t] = v;
          }
        }
      }
    }
  }

  __syncthreads();
  if (lane == 0) {
    for (int32_t t = 0; t < n_rows; ++t) {
      smem.red.v[t * 16 + wave * 2 + 0] = b1_v[t];
      smem.red.id[t * 16 + wave * 2 + 0] = b1_i[t];
      smem.red.v[t * 16 + wave * 2 + 1] = b2_v[t];
      smem.red.id[t * 16 + wave * 2 + 1] = b2_i[t];
    }
  }
  __syncthreads();
  if (tid < n_rows) {
    const int32_t t = tid;
    float best1 = -1e30f, best2 = -1e30f;
    int32_t id1 = V, id2 = V;
    for (int32_t k = 0; k < 16; ++k) {
      const float val = smem.red.v[t * 16 + k];
      const int32_t id = smem.red.id[t * 16 + k];
      if (val > best1 || (val == best1 && id < id1)) {
        best2 = best1;
        id2 = id1;
        best1 = val;
        id1 = id;
      } else if (val > best2 || (val == best2 && id < id2)) {
        best2 = val;
        id2 = id;
      }
    }
    const int32_t out_stride = static_cast<int32_t>(gridDim.x) * 2;
    cand_base[static_cast<size_t>(t) * out_stride + static_cast<size_t>(blockIdx.x) * 2u + 0u] = best1;
    cand_ids[static_cast<size_t>(t) * out_stride + static_cast<size_t>(blockIdx.x) * 2u + 0u] = id1;
    cand_base[static_cast<size_t>(t) * out_stride + static_cast<size_t>(blockIdx.x) * 2u + 1u] = best2;
    cand_ids[static_cast<size_t>(t) * out_stride + static_cast<size_t>(blockIdx.x) * 2u + 1u] = id2;
  }
}

// 4E3. Batched Rank-R Markov GRU step (reads joint_proj.weight [3*R, 2*R+2*D] BF16 ONCE across K owners!).
// Grid: (ceil(rank / 8),), Block: 256 (8 Wave32 warps).
__global__ void __launch_bounds__(256) k_dspark_markov_gru_step_bf16(
    const int32_t* __restrict__ prev_toks,    // [K]
    const float* __restrict__ state_in,       // [K, rank]
    float* __restrict__ state_out,            // [K, rank]
    float* __restrict__ latent_out,           // [K, rank]
    const float* __restrict__ cur_batch,      // [K * 8, D] (final-normed draft hidden)
    const float* __restrict__ frnn_batch,     // [K, D]
    const uint16_t* __restrict__ markov_w1_bf16,  // [V, rank] BF16
    const uint16_t* __restrict__ rnn_proj_w,      // [3 * rank, 2 * rank + 2 * D] BF16
    const float* __restrict__ rnn_proj_b,         // [3 * rank] F32
    int32_t K,
    int32_t step,  // 1..max_draft
    int32_t D,
    int32_t rank) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t r = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  if (r >= rank) return;

  const int32_t in_dim = 2 * rank + 2 * D;
  const uint16_t* w0 = rnn_proj_w + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
  const uint16_t* w1 = rnn_proj_w + static_cast<size_t>(rank + r) * static_cast<size_t>(in_dim);
  const uint16_t* w2 = rnn_proj_w + static_cast<size_t>(2 * rank + r) * static_cast<size_t>(in_dim);

  const uint16_t* mw_rows[8];
  for (int32_t si = 0; si < K; ++si) {
    const int32_t ptok = prev_toks[si];
    mw_rows[si] = markov_w1_bf16 + static_cast<size_t>(ptok) * static_cast<size_t>(rank);
  }

  float d0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float d1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float d2[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  auto dot4_f32 = [](uint2 w4, float4 xv, float acc) -> float {
    acc = fmaf(ds_bf16_to_f32(static_cast<uint16_t>(w4.x & 0xffffu)), xv.x, acc);
    acc = fmaf(ds_bf16_to_f32(static_cast<uint16_t>(w4.x >> 16u)),    xv.y, acc);
    acc = fmaf(ds_bf16_to_f32(static_cast<uint16_t>(w4.y & 0xffffu)), xv.z, acc);
    acc = fmaf(ds_bf16_to_f32(static_cast<uint16_t>(w4.y >> 16u)),    xv.w, acc);
    return acc;
  };
  auto dot4_bf16 = [](uint2 w4, uint2 x4, float acc) -> float {
    acc = fmaf(ds_bf16_to_f32(static_cast<uint16_t>(w4.x & 0xffffu)),
               ds_bf16_to_f32(static_cast<uint16_t>(x4.x & 0xffffu)), acc);
    acc = fmaf(ds_bf16_to_f32(static_cast<uint16_t>(w4.x >> 16u)),
               ds_bf16_to_f32(static_cast<uint16_t>(x4.x >> 16u)), acc);
    acc = fmaf(ds_bf16_to_f32(static_cast<uint16_t>(w4.y & 0xffffu)),
               ds_bf16_to_f32(static_cast<uint16_t>(x4.y & 0xffffu)), acc);
    acc = fmaf(ds_bf16_to_f32(static_cast<uint16_t>(w4.y >> 16u)),
               ds_bf16_to_f32(static_cast<uint16_t>(x4.y >> 16u)), acc);
    return acc;
  };

  for (int32_t i = lane * 4; i < rank; i += 128) {
    const uint2 a0 = *reinterpret_cast<const uint2*>(w0 + i);
    const uint2 b0 = *reinterpret_cast<const uint2*>(w0 + rank + i);
    const uint2 a1 = *reinterpret_cast<const uint2*>(w1 + i);
    const uint2 b1 = *reinterpret_cast<const uint2*>(w1 + rank + i);
    const uint2 a2 = *reinterpret_cast<const uint2*>(w2 + i);
    const uint2 b2 = *reinterpret_cast<const uint2*>(w2 + rank + i);
    for (int32_t si = 0; si < K; ++si) {
      const float4 sv = *reinterpret_cast<const float4*>(state_in + static_cast<size_t>(si) * rank + i);
      const uint2 mv = *reinterpret_cast<const uint2*>(mw_rows[si] + i);
      d0[si] = dot4_f32(a0, sv, dot4_bf16(b0, mv, d0[si]));
      d1[si] = dot4_f32(a1, sv, dot4_bf16(b1, mv, d1[si]));
      d2[si] = dot4_f32(a2, sv, dot4_bf16(b2, mv, d2[si]));
    }
  }
  const int32_t off_h = 2 * rank;
  const int32_t off_c = 2 * rank + D;
  for (int32_t i = lane * 4; i < D; i += 128) {
    const uint2 a0 = *reinterpret_cast<const uint2*>(w0 + off_h + i);
    const uint2 b0 = *reinterpret_cast<const uint2*>(w0 + off_c + i);
    const uint2 a1 = *reinterpret_cast<const uint2*>(w1 + off_h + i);
    const uint2 b1 = *reinterpret_cast<const uint2*>(w1 + off_c + i);
    const uint2 a2 = *reinterpret_cast<const uint2*>(w2 + off_h + i);
    const uint2 b2 = *reinterpret_cast<const uint2*>(w2 + off_c + i);
    for (int32_t si = 0; si < K; ++si) {
      const float4 hv =
          *reinterpret_cast<const float4*>(cur_batch + static_cast<size_t>(si * kDSparkBlockSize + step) * D + i);
      const float4 cv =
          *reinterpret_cast<const float4*>(frnn_batch + static_cast<size_t>(si) * D + i);
      d0[si] = dot4_f32(a0, hv, dot4_f32(b0, cv, d0[si]));
      d1[si] = dot4_f32(a1, hv, dot4_f32(b1, cv, d1[si]));
      d2[si] = dot4_f32(a2, hv, dot4_f32(b2, cv, d2[si]));
    }
  }

  const float rb0 = rnn_proj_b ? rnn_proj_b[r] : 0.0f;
  const float rb1 = rnn_proj_b ? rnn_proj_b[rank + r] : 0.0f;
  const float rb2 = rnn_proj_b ? rnn_proj_b[2 * rank + r] : 0.0f;
  for (int32_t si = 0; si < K; ++si) {
    const float s0 = ds_warp_sum32(d0[si]) + rb0;
    const float s1 = ds_warp_sum32(d1[si]) + rb1;
    const float s2 = ds_warp_sum32(d2[si]) + rb2;
    if (lane == 0) {
      const float gate = 1.0f / (1.0f + __expf(-s0));
      const float cand = tanhf(s1);
      const size_t idx = static_cast<size_t>(si) * static_cast<size_t>(rank) + r;
      state_out[idx] = fmaf(gate, state_in[idx] - cand, cand);
      latent_out[idx] = tanhf(s2);
    }
  }
}

// 4E4. Batched Markov hidden_out projection: corr[K, D] = hidden_out_w @ latent[K, R] + bias.
// Grid: (ceil(D / 8),), Block: 256 (8 Wave32 warps).
__global__ void __launch_bounds__(256) k_dspark_markov_hidden_out_bf16(
    const float* __restrict__ latent_batch,  // [K, rank]
    const uint16_t* __restrict__ hidden_out_w,  // [D, rank] BF16
    const float* __restrict__ hidden_out_b,     // [D] F32
    float* __restrict__ corr_batch,             // [K, D]
    int32_t K,
    int32_t D,
    int32_t rank) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  if (d >= D) return;
  const uint16_t* wh = hidden_out_w + static_cast<size_t>(d) * static_cast<size_t>(rank);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int32_t r = lane * 8; r < rank; r += 256) {
    const uint4 w8 = *reinterpret_cast<const uint4*>(wh + r);
    const float w0 = ds_bf16_to_f32(static_cast<uint16_t>(w8.x & 0xffffu));
    const float w1 = ds_bf16_to_f32(static_cast<uint16_t>(w8.x >> 16u));
    const float w2 = ds_bf16_to_f32(static_cast<uint16_t>(w8.y & 0xffffu));
    const float w3 = ds_bf16_to_f32(static_cast<uint16_t>(w8.y >> 16u));
    const float w4 = ds_bf16_to_f32(static_cast<uint16_t>(w8.z & 0xffffu));
    const float w5 = ds_bf16_to_f32(static_cast<uint16_t>(w8.z >> 16u));
    const float w6 = ds_bf16_to_f32(static_cast<uint16_t>(w8.w & 0xffffu));
    const float w7 = ds_bf16_to_f32(static_cast<uint16_t>(w8.w >> 16u));
    for (int32_t si = 0; si < K; ++si) {
      const float* lat = latent_batch + static_cast<size_t>(si) * static_cast<size_t>(rank);
      const float4 l0 = *reinterpret_cast<const float4*>(lat + r);
      const float4 l1 = *reinterpret_cast<const float4*>(lat + r + 4);
      float a = acc[si];
      a = fmaf(w0, l0.x, fmaf(w1, l0.y, fmaf(w2, l0.z, fmaf(w3, l0.w, a))));
      a = fmaf(w4, l1.x, fmaf(w5, l1.y, fmaf(w6, l1.z, fmaf(w7, l1.w, a))));
      acc[si] = a;
    }
  }
  const float hb = hidden_out_b ? hidden_out_b[d] : 0.0f;
  for (int32_t si = 0; si < K; ++si) {
    const float v = ds_warp_sum32(acc[si]) + hb;
    if (lane == 0) corr_batch[static_cast<size_t>(si) * static_cast<size_t>(D) + d] = v;
  }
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

// 4F. Batched Candidate Rescore & Screened Draw Kernel (one WG per 8 candidates, BF16 or Q8_0).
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

// 4F2. Batched Q8_0 Candidate Rescore for step_idx in [0..n_draft-1].
// Grid: (ceil(C / 8), K), Block: 256.
__global__ void __launch_bounds__(256) k_dspark_cand_rescore_q8_0_multi(
    const uint8_t* __restrict__ unembed_q8,
    const int32_t* __restrict__ cand_ids,    // [K * n_draft, C]
    const float* __restrict__ cand_base,     // [K * n_draft, C]
    const float* __restrict__ corr,          // [K, D]
    float* __restrict__ cand_out,            // [K, C]
    int32_t K,
    int32_t n_draft,
    int32_t step_idx,
    int32_t C,
    int32_t D,
    int32_t V) {
  const int32_t si = static_cast<int32_t>(blockIdx.y);
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  if (si >= K || c >= C) return;

  const size_t row_off = static_cast<size_t>(si * n_draft + step_idx) * static_cast<size_t>(C);
  const int32_t tok = cand_ids[row_off + c];
  if (tok < 0 || tok >= V) {
    if (lane == 0) cand_out[static_cast<size_t>(si) * static_cast<size_t>(C) + c] = -1e30f;
    return;
  }

  const int32_t n_blocks = D >> 5;
  const uint8_t* w_row = unembed_q8 + static_cast<size_t>(tok) * static_cast<size_t>(n_blocks) * 34u;
  const float* cr = corr + static_cast<size_t>(si) * static_cast<size_t>(D);
  const int32_t blk_pair = lane >> 4;
  const int32_t sub = lane & 15;
  float dot = 0.0f;
  for (int32_t b0 = 0; b0 < n_blocks; b0 += 2) {
    const int32_t b = b0 + blk_pair;
    if (b < n_blocks) {
      const uint8_t* bp = w_row + static_cast<size_t>(b) * 34u;
      const uint16_t d16 = *reinterpret_cast<const uint16_t*>(bp);
      const float scale = ds_f16_to_f32(d16);
      const uint16_t q2 = *reinterpret_cast<const uint16_t*>(bp + 2 + sub * 2);
      const int32_t col = (b << 5) + sub * 2;
      dot = fmaf(scale * static_cast<float>(static_cast<int8_t>(q2 & 0xffu)), cr[col], dot);
      dot = fmaf(scale * static_cast<float>(static_cast<int8_t>(q2 >> 8u)), cr[col + 1], dot);
    }
  }
  dot = ds_warp_sum32(dot);
  if (lane == 0) {
    cand_out[static_cast<size_t>(si) * static_cast<size_t>(C) + c] = cand_base[row_off + c] + dot;
  }
}

// 4G. Parallel Greedy / Screened Softmax Pick over C <= 512 candidates; updates prev_tok[si] & out_tokens!
// Grid: (K,), Block: 256.
__global__ void __launch_bounds__(256) k_dspark_pick_step_multi(
    const int32_t* __restrict__ cand_ids,    // [K * n_draft, C]
    const float* __restrict__ cand_logits,   // [K, C]
    const float* __restrict__ temps,         // [K]
    const double* __restrict__ uniforms,     // [K * 7]
    int32_t* __restrict__ prev_toks,         // [K]
    int32_t* __restrict__ out_tokens,        // [K * n_draft]
    int32_t K,
    int32_t n_draft,
    int32_t step_idx,
    int32_t C,
    float softcap) {
  const int32_t si = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (si >= K) return;

  const size_t id_off = static_cast<size_t>(si * n_draft + step_idx) * static_cast<size_t>(C);
  const int32_t* ids = cand_ids + id_off;
  const float* lgs = cand_logits + static_cast<size_t>(si) * static_cast<size_t>(C);
  const float temp = temps[si];

  if (temp <= 0.0f) {
    float bv = -1e30f;
    int32_t bi = 0x7fffffff;
    for (int32_t c = tid; c < C; c += 256) {
      const float v = lgs[c];
      const int32_t id = ids[c];
      if (v > bv || (v == bv && id < bi)) {
        bv = v;
        bi = id;
      }
    }
    __shared__ float sv[256];
    __shared__ int32_t si_buf[256];
    sv[tid] = bv;
    si_buf[tid] = bi;
    __syncthreads();
    for (int32_t s = 128; s > 0; s >>= 1) {
      if (tid < s) {
        if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si_buf[tid + s] < si_buf[tid])) {
          sv[tid] = sv[tid + s];
          si_buf[tid] = si_buf[tid + s];
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int32_t picked = si_buf[0];
      out_tokens[static_cast<size_t>(si * n_draft + step_idx)] = picked;
      prev_toks[si] = picked;
    }
    return;
  }

  // Stochastic draw (thread 0 over C <= 512 with optional softcap + double accumulation).
  if (tid != 0) return;
  float mx = -1e30f;
  for (int32_t c = 0; c < C; ++c) {
    float v = lgs[c];
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    if (v > mx) mx = v;
  }
  const double inv_t = 1.0 / static_cast<double>(temp);
  double z = 0.0;
  for (int32_t c = 0; c < C; ++c) {
    float v = lgs[c];
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    z += exp(static_cast<double>(v - mx) * inv_t);
  }
  const double u = uniforms[static_cast<size_t>(si * kVellumMaxDSparkDraft + step_idx)];
  double cdf = 0.0;
  int32_t picked = ids[C - 1];
  for (int32_t c = 0; c < C; ++c) {
    float v = lgs[c];
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    cdf += exp(static_cast<double>(v - mx) * inv_t) / z;
    if (u < cdf) {
      picked = ids[c];
      break;
    }
  }
  out_tokens[static_cast<size_t>(si * n_draft + step_idx)] = picked;
  prev_toks[si] = picked;
}

}  // namespace hip_kernels
#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

}  // namespace kps::keel::hip_dspark
