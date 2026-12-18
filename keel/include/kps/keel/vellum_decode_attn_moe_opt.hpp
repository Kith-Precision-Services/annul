// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Milestone 5 Decode/Verify Optimization Header:
//   1. Exact unaliased VellumGraphKey::fwd_graph_tag packing helpers
//   2. SWA FP16 Q-head-parallel WMMA decode/verify/draft kernel (>= 48 WGs @ splits=2..8)
//      and Low-VGPR (<= 128 VGPRs) Global TQ4/TQ8/FP16 SoloSpec GQA-3 WMMA kernel
//   3. Consolidated Decode/Verify MoE fdot2 kernels (64/128 rows/WG, zero-barrier
//      all-in-LDS verify staging for cnt <= 3..4) for IQ3_S and IQ2_S (W13 + W2)
//   4. Single-kernel Fused Router GEMV + Top-8 Sigmoid/Bias + Parallel Ticket Prep
//      (supports is_looped=true/false and SoloSpec block-shared routing)
//   5. Shortlist coverage diagnostics + zero-per-node-alloc build_verify_tree_fast
//
// 100% Apache-2.0 clean-room C++20 / AMD gfx1151 Wave32 HIP. Host-testable with zero ROCm SDK.

#pragma once

#include "kps/keel/vellum_hip_attention.hpp"
#include "kps/keel/vellum_moe_soa.hpp"
#include "kps/keel/vellum_solospec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
#include "kps/keel/gpu_compat.hpp"
#endif

namespace kps::keel::decode_opt {

// ============================================================================
// 1. Unaliased VellumGraphKey::fwd_graph_tag Packing & Split-KV Policy Helpers
// ============================================================================
// Fixes the tag aliasing bugs in vellum_hip_engine.hpp:
//   - `(p2_log2(dec_swa_splits) & 3u) << 1u` wrapped dec_swa_splits=16 (4 & 3 == 0)
//     to alias dec_swa_splits=1 (0), and rounded non-pow2 splits (6 -> 8).
//   - `dec_swa_wmma` / `dec_glob_wmma` previously checked only `max_dec_rows <= 4`,
//     ignoring ss_verify_wmma_gqa3_tq (up to 8 rows), ss_draft_wmma_gqa3_m8_tq (5..8),
//     ss_prompt_chain_wmma (5..16), use_prime_far, and relpos active_extent.

struct FwdGraphTagInputs {
  bool capture_taps = false;
  int32_t dec_swa_splits = 1;
  int32_t dec_glob_splits = 1;
  int32_t rel_active_extent = 1;
  bool dec_swa_wmma = false;
  bool dec_glob_wmma = false;
  bool ss_verify_wmma_gqa3_tq = false;
  bool ss_verify_wmma_gqa3_f16 = false;
  bool ss_draft_wmma_tq = false;
  bool ss_draft_wmma_gqa3_m8_tq = false;
  bool ss_prompt_chain_wmma = false;
  bool use_prime_far = false;
  bool use_swa_qhead_opt = false;
  bool use_fused_router = false;
};

struct FwdGraphTagPack {
  uint8_t tag = 0;       // Legacy compact 8-bit field (kept distinct where possible)
  uint32_t ext_tag = 0;  // Unaliased 32-bit dispatch signature
  uint64_t key64 = 0;    // Full 64-bit packed state
};

constexpr uint32_t encode_active_extent_bucket(int32_t active_extent) noexcept {
  if (active_extent <= 0) return 0u;
  if (active_extent <= 47) return static_cast<uint32_t>(active_extent);
  uint32_t b = 48u;
  uint32_t v = static_cast<uint32_t>(active_extent) >> 6u;
  while (v > 0u && b < 63u) {
    v >>= 1u;
    ++b;
  }
  return b;
}

constexpr FwdGraphTagPack pack_fwd_graph_tag(const FwdGraphTagInputs& in) noexcept {
  const uint32_t swa_sp = static_cast<uint32_t>(std::clamp(in.dec_swa_splits, 0, 255));
  const uint32_t glob_sp = static_cast<uint32_t>(std::clamp(in.dec_glob_splits, 0, 255));
  const uint32_t ext_b = encode_active_extent_bucket(in.rel_active_extent) & 0x3Fu;
  const uint32_t flags =
      (in.capture_taps ? (1u << 0u) : 0u) |
      (in.dec_swa_wmma ? (1u << 1u) : 0u) |
      (in.dec_glob_wmma ? (1u << 2u) : 0u) |
      (in.ss_verify_wmma_gqa3_tq ? (1u << 3u) : 0u) |
      (in.ss_verify_wmma_gqa3_f16 ? (1u << 4u) : 0u) |
      (in.ss_draft_wmma_tq ? (1u << 5u) : 0u) |
      (in.ss_draft_wmma_gqa3_m8_tq ? (1u << 6u) : 0u) |
      (in.ss_prompt_chain_wmma ? (1u << 7u) : 0u) |
      (in.use_prime_far ? (1u << 8u) : 0u) |
      (in.use_swa_qhead_opt ? (1u << 9u) : 0u) |
      (in.use_fused_router ? (1u << 10u) : 0u);

  const uint32_t swa_sp_u = static_cast<uint32_t>(std::clamp(in.dec_swa_splits, 0, 63));
  const uint32_t ext_tag =
      (swa_sp_u & 0x3Fu) |
      ((glob_sp & 0xFFu) << 6u) |
      (ext_b << 14u) |
      ((flags & 0xFFFu) << 20u);

  const uint64_t key64 =
      static_cast<uint64_t>(swa_sp) |
      (static_cast<uint64_t>(glob_sp) << 8u) |
      (static_cast<uint64_t>(ext_b) << 16u) |
      (static_cast<uint64_t>(flags) << 22u);

  // Compact 8-bit legacy hash preserving common modes without 16->1 wrap.
  const uint8_t legacy_tag = static_cast<uint8_t>(
      (in.capture_taps ? 1u : 0u) |
      (((swa_sp ^ (swa_sp >> 3u)) & 7u) << 1u) |
      ((in.dec_swa_wmma || in.ss_verify_wmma_gqa3_f16) ? 0x10u : 0u) |
      ((in.dec_glob_wmma || in.ss_verify_wmma_gqa3_tq || in.ss_draft_wmma_tq ||
        in.ss_draft_wmma_gqa3_m8_tq)
           ? 0x20u
           : 0u) |
      (in.use_swa_qhead_opt ? 0x40u : 0u) |
      (in.use_prime_far ? 0x80u : 0u));

  return FwdGraphTagPack{legacy_tag, ext_tag, key64};
}

constexpr int32_t recommend_swa_decode_splits(int32_t swa_kspan,
                                              size_t capacity,
                                              int32_t m_dec,
                                              int32_t n_kv_heads,
                                              int32_t n_q_heads,
                                              bool use_qhead_opt,
                                              int32_t cu_count = 40) noexcept {
  if (swa_kspan <= 0 || m_dec <= 0 || n_kv_heads <= 0 || n_q_heads <= 0) return 1;
  auto fits = [&](int32_t sp) noexcept -> bool {
    return sp >= 1 &&
           swa_kspan >= sp * 48 &&
           capacity >= static_cast<size_t>(m_dec) * static_cast<size_t>(sp);
  };
  if (use_qhead_opt) {
    // Grid = (n_q_heads=24, 1, n_splits): 4 splits -> 96 WGs, 2 splits -> 48 WGs (>= 40 CUs!).
    if (n_q_heads * 4 >= cu_count && fits(4)) return 4;
    if (n_q_heads * 2 >= cu_count && fits(2)) return 2;
    const int32_t need = (cu_count + n_q_heads - 1) / n_q_heads;
    for (int32_t sp = std::max(1, need); sp <= 16; ++sp) {
      if (fits(sp)) return sp;
    }
    return 1;
  }
  // Shared GQA-3 grid = (n_kv_heads=8, 1, n_splits): prefer 6..8 splits (48..64 WGs, 128..170 tok/split)
  // rather than 16 tiny 64-token slivers.
  if (n_kv_heads * 6 >= cu_count && fits(6)) return 6;
  if (n_kv_heads * 8 >= cu_count && fits(8)) return 8;
  for (int32_t sp = 4; sp >= 2; --sp) {
    if (n_kv_heads * sp >= cu_count && fits(sp)) return sp;
  }
  return fits(16) ? 16 : 1;
}

// ============================================================================
// 2. Shortlist Coverage Audit & Zero-Per-Node-Alloc SoloSpec Tree Builder
// ============================================================================

struct ShortlistCoverageReport {
  size_t shortlist_count = 0;
  int32_t vocab_unpadded = 0;
  int32_t upper_bpe_lo = 149876;
  int32_t upper_bpe_hi = 199997;
  size_t valid_unique_count = 0;
  size_t duplicate_or_oob_count = 0;
  size_t byte_ascii_count = 0;   // [0, 255]
  size_t byte_ascii_total = 0;
  size_t mid_bpe_count = 0;      // [256, upper_bpe_lo - 1]
  size_t mid_bpe_total = 0;
  size_t upper_bpe_count = 0;    // [upper_bpe_lo, min(upper_bpe_hi, vocab_unpadded - 1)]
  size_t upper_bpe_total = 0;
  double total_coverage_ratio = 0.0;
  double upper_bpe_coverage_ratio = 0.0;
};

inline ShortlistCoverageReport analyze_shortlist_coverage(
    std::span<const int32_t> shortlist_ids,
    int32_t vocab_unpadded,
    int32_t upper_bpe_lo = 149876,
    int32_t upper_bpe_hi = 199997) {
  ShortlistCoverageReport rep{};
  rep.shortlist_count = shortlist_ids.size();
  rep.vocab_unpadded = vocab_unpadded;
  rep.upper_bpe_lo = upper_bpe_lo;
  rep.upper_bpe_hi = upper_bpe_hi;
  if (vocab_unpadded <= 0) return rep;

  const int32_t eff_byte_end = std::min(256, vocab_unpadded);
  const int32_t eff_upper_lo = std::clamp(upper_bpe_lo, 0, vocab_unpadded);
  const int32_t eff_upper_hi = std::min(upper_bpe_hi, vocab_unpadded - 1);
  rep.byte_ascii_total = static_cast<size_t>(eff_byte_end);
  rep.mid_bpe_total = (eff_upper_lo > eff_byte_end) ? static_cast<size_t>(eff_upper_lo - eff_byte_end) : 0u;
  rep.upper_bpe_total = (eff_upper_hi >= eff_upper_lo) ? static_cast<size_t>(eff_upper_hi - eff_upper_lo + 1) : 0u;

  std::vector<uint8_t> seen(static_cast<size_t>(vocab_unpadded), 0u);
  for (int32_t id : shortlist_ids) {
    if (id < 0 || id >= vocab_unpadded || seen[static_cast<size_t>(id)] != 0u) {
      ++rep.duplicate_or_oob_count;
      continue;
    }
    seen[static_cast<size_t>(id)] = 1u;
    ++rep.valid_unique_count;
    if (id < eff_byte_end) {
      ++rep.byte_ascii_count;
    } else if (id < eff_upper_lo) {
      ++rep.mid_bpe_count;
    } else if (id <= eff_upper_hi) {
      ++rep.upper_bpe_count;
    }
  }
  rep.total_coverage_ratio =
      static_cast<double>(rep.valid_unique_count) / static_cast<double>(vocab_unpadded);
  if (rep.upper_bpe_total > 0u) {
    rep.upper_bpe_coverage_ratio =
        static_cast<double>(rep.upper_bpe_count) / static_cast<double>(rep.upper_bpe_total);
  }
  return rep;
}

// Quantifies reach[u] = exp(node_cum_logp[u]) inflation when shortlist log_softmax
// omits unmodeled tail probability mass (tail_mass_prob in [0, 1)).
// Adding log(1 - tail_mass_prob) per drafted step restores calibrated reach probabilities
// for B4VerifyCosts::width without changing relative intra-step rankings.
inline float apply_shortlist_tail_logmass(float raw_shortlist_logp, float tail_mass_prob) noexcept {
  const float clamped = std::clamp(tail_mass_prob, 0.0f, 0.9999f);
  return raw_shortlist_logp + std::log(1.0f - clamped);
}

inline double estimate_shortlist_reach_inflation(double tail_mass_prob, int32_t depth) noexcept {
  if (depth <= 0 || tail_mass_prob <= 0.0) return 1.0;
  const double kept = std::clamp(1.0 - tail_mass_prob, 1e-6, 1.0);
  return std::pow(1.0 / kept, static_cast<double>(depth));
}

struct SoloSpecTreeScratch {
  struct ExpansionCand {
    double cum_log_prob;
    int32_t parent_node;
    int32_t depth;
    int32_t token_id;
  };
  struct CandCmp {
    bool operator()(const ExpansionCand& a, const ExpansionCand& b) const noexcept {
      if (a.cum_log_prob != b.cum_log_prob) return a.cum_log_prob < b.cum_log_prob;
      if (a.depth != b.depth) return a.depth > b.depth;
      if (a.parent_node != b.parent_node) return a.parent_node > b.parent_node;
      return a.token_id > b.token_id;
    }
  };

  std::vector<int32_t> uniq_toks;
  std::vector<float> uniq_logq;
  std::vector<float> cond_logp;
  std::vector<float> pi;
  std::vector<float> hedged;
  std::vector<ExpansionCand> heap;

  void reserve_for(int32_t max_nodes, int32_t max_cand) {
    const size_t mn = static_cast<size_t>(std::max(1, max_nodes));
    const size_t mc = static_cast<size_t>(std::max(1, max_cand));
    if (uniq_toks.capacity() < mc) uniq_toks.reserve(mc);
    if (uniq_logq.capacity() < mc) uniq_logq.reserve(mc);
    if (cond_logp.capacity() < mc) cond_logp.reserve(mc);
    if (pi.capacity() < mc) pi.reserve(mc);
    if (hedged.capacity() < mc) hedged.reserve(mc);
    if (heap.capacity() < mn * mc) heap.reserve(mn * mc);
  }
};

// Zero-per-node-allocation drop-in counterpart to solospec::build_verify_tree().
[[nodiscard]] inline bool build_verify_tree_fast(
    int32_t pending_token_id,
    int32_t base_pos,
    int32_t max_nodes,
    std::span<const solospec::DraftDepthCandidates> depth_candidates,
    solospec::VellumTreePlan& out_plan,
    SoloSpecTreeScratch& scratch,
    const solospec::SoloSpecLiteTreeHead* litetree_head = nullptr,
    const float* token_embeddings = nullptr,
    int32_t vocab_size = 0,
    const float* depth_hidden_states = nullptr,
    int32_t hidden_dim = 0,
    const solospec::GumbelHedgeParams& hedge = {},
    solospec::TokenEmbedLookup embed_lookup = {},
    const solospec::B4VerifyCosts* b4_costs = nullptr) {
  if (max_nodes < 1 || max_nodes > solospec::kMaxTreeNodes || base_pos < 0) return false;

  out_plan = solospec::VellumTreePlan{};
  out_plan.base_pos = base_pos;
  out_plan.n_nodes = 1;
  out_plan.token_ids[0] = pending_token_id;
  out_plan.parent_idx[0] = -1;
  out_plan.depth[0] = 0;
  out_plan.logical_pos[0] = base_pos;
  out_plan.ancestry_mask[0] = 1u;

  const int32_t max_depth = static_cast<int32_t>(depth_candidates.size());
  int32_t max_cand = 8;
  for (int32_t d = 0; d < max_depth; ++d) {
    max_cand = std::max<int32_t>(
        max_cand, static_cast<int32_t>(depth_candidates[static_cast<size_t>(d)].token_ids.size()));
  }
  scratch.reserve_for(max_nodes, max_cand);
  scratch.heap.clear();

  std::array<double, solospec::kMaxTreeNodes> node_cum_logp{};
  node_cum_logp[0] = 0.0;

  const auto expand_node = [&](int32_t parent_u) {
    const int32_t d = out_plan.depth[static_cast<size_t>(parent_u)];
    if (d >= max_depth) return;
    const auto& dc = depth_candidates[static_cast<size_t>(d)];
    const size_t K = std::min(dc.token_ids.size(), dc.log_probs.size());
    if (K == 0) return;

    scratch.uniq_toks.clear();
    scratch.uniq_logq.clear();
    for (size_t i = 0; i < K; ++i) {
      const int32_t tid = dc.token_ids[i];
      const float lp = dc.log_probs[i];
      bool dup = false;
      for (size_t j = 0; j < scratch.uniq_toks.size(); ++j) {
        if (scratch.uniq_toks[j] == tid) {
          if (lp > scratch.uniq_logq[j]) scratch.uniq_logq[j] = lp;
          dup = true;
          break;
        }
      }
      if (!dup) {
        scratch.uniq_toks.push_back(tid);
        scratch.uniq_logq.push_back(lp);
      }
    }

    const size_t U = scratch.uniq_toks.size();
    scratch.cond_logp.assign(U, 0.0f);
    if (litetree_head != nullptr && litetree_head->loaded) {
      const float* h_j = (depth_hidden_states != nullptr && hidden_dim > 0)
                             ? (depth_hidden_states + static_cast<size_t>(d) * static_cast<size_t>(hidden_dim))
                             : nullptr;
      if (!litetree_head->score_candidates(
              out_plan.token_ids[static_cast<size_t>(parent_u)],
              d + 1,
              scratch.uniq_toks,
              scratch.uniq_logq,
              token_embeddings,
              vocab_size,
              h_j,
              scratch.cond_logp,
              embed_lookup)) {
        scratch.cond_logp = scratch.uniq_logq;
      }
    } else {
      scratch.cond_logp = scratch.uniq_logq;
    }

    if (hedge.enabled && hedge.temperature > 0.0f && hedge.hedge_weight > 0.0f) {
      double max_lp = -std::numeric_limits<double>::infinity();
      for (float lp : scratch.cond_logp) max_lp = std::max(max_lp, static_cast<double>(lp));
      double log_mass = 0.0;
      double scale = 1.0;
      if (hedge.preserve_draft_mass) {
        if (!std::isfinite(max_lp)) return;
        double mass = 0.0;
        for (float lp : scratch.cond_logp) mass += std::exp(static_cast<double>(lp) - max_lp);
        log_mass = std::min(0.0, max_lp + std::log(mass));
        scale = 1.0 / std::max(0.05, static_cast<double>(hedge.temperature));
      }
      scratch.pi.resize(U);
      double sum = 0.0;
      for (size_t i = 0; i < U; ++i) {
        const double p = std::exp((static_cast<double>(scratch.cond_logp[i]) - max_lp) * scale);
        scratch.pi[i] = static_cast<float>(p);
        sum += p;
      }
      if (sum > 0.0) {
        for (size_t i = 0; i < U; ++i) {
          scratch.pi[i] = static_cast<float>(static_cast<double>(scratch.pi[i]) / sum);
        }
      }
      scratch.hedged.assign(U, 0.0f);
      if (solospec::apply_gumbel_hedge(
              scratch.uniq_toks, scratch.pi, hedge.seed, base_pos + d + 1,
              hedge.temperature, hedge.hedge_weight, scratch.hedged)) {
        for (size_t i = 0; i < U; ++i) {
          scratch.cond_logp[i] =
              static_cast<float>(log_mass + std::log(std::max(static_cast<double>(scratch.hedged[i]), 1e-30)));
        }
      }
    }

    const double base_lp = node_cum_logp[static_cast<size_t>(parent_u)];
    for (size_t i = 0; i < U; ++i) {
      scratch.heap.push_back(SoloSpecTreeScratch::ExpansionCand{
          base_lp + static_cast<double>(scratch.cond_logp[i]),
          parent_u,
          d + 1,
          scratch.uniq_toks[i],
      });
      std::push_heap(scratch.heap.begin(), scratch.heap.end(), SoloSpecTreeScratch::CandCmp{});
    }
  };

  expand_node(0);

  while (out_plan.n_nodes < max_nodes && !scratch.heap.empty()) {
    std::pop_heap(scratch.heap.begin(), scratch.heap.end(), SoloSpecTreeScratch::CandCmp{});
    const auto top = scratch.heap.back();
    scratch.heap.pop_back();
    const int32_t u = out_plan.n_nodes++;
    out_plan.token_ids[static_cast<size_t>(u)] = top.token_id;
    out_plan.parent_idx[static_cast<size_t>(u)] = top.parent_node;
    out_plan.depth[static_cast<size_t>(u)] = top.depth;
    out_plan.logical_pos[static_cast<size_t>(u)] = base_pos + top.depth;
    node_cum_logp[static_cast<size_t>(u)] = top.cum_log_prob;
    if (out_plan.n_nodes < max_nodes) expand_node(u);
  }

  if (b4_costs && max_nodes >= 2 && max_nodes <= solospec::B4VerifyCosts::kMaxAdaptiveN &&
      out_plan.n_nodes == max_nodes) {
    std::array<double, solospec::B4VerifyCosts::kMaxAdaptiveN> reach{};
    reach[0] = 1.0;
    for (int32_t u = 1; u < out_plan.n_nodes; ++u) {
      reach[static_cast<size_t>(u)] = std::exp(node_cum_logp[static_cast<size_t>(u)]);
    }
    out_plan.n_nodes = b4_costs->width(
        std::span<const double>(reach.data(), static_cast<size_t>(out_plan.n_nodes)));
  }
  return out_plan.rebuild_metadata() && out_plan.validate();
}

// ============================================================================
// 3. Host Reference Evaluators (Router GEMV+Top8+Tickets & IQ2/IQ3 Parity)
// ============================================================================

enum class RouterWeightFmt : int32_t {
  F32 = 0,
  BF16 = 1,
  Q8_0 = 2,
};

inline float host_bf16_to_f32(uint16_t b) noexcept {
  const uint32_t u = static_cast<uint32_t>(b) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

inline uint16_t host_f32_to_bf16(float f) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(uint32_t));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

inline float host_fp16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16u;
  const uint32_t exp = (h >> 10u) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t u = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      u = sign;
    } else {
      int32_t e = -14;
      uint32_t m = mant;
      while ((m & 0x0400u) == 0u) {
        m <<= 1u;
        --e;
      }
      m &= 0x03FFu;
      u = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
    }
  } else if (exp == 31u) {
    u = sign | 0x7F800000u | (mant << 13u);
  } else {
    u = sign | ((exp + 112u) << 23u) | (mant << 13u);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

// Bit-exact CPU parity counterpart to k_engine_fused_router_gemv_top8_tickets.
// Matches k_engine_router_top8_tickets_multi tie-breaking (lowest expert index on tie)
// and bucket/ticket emission order across all n_experts <= 256.
inline void fused_router_top8_tickets_host(
    RouterWeightFmt fmt,
    const void* w_router,
    const float* X,
    const float* bias,
    int32_t M,
    int32_t K,
    int32_t n_experts,
    int32_t tile_rows,
    int32_t max_tickets,
    float route_scale,
    int32_t* topk_ids,
    float* topk_weights,
    int32_t* expert_offsets,
    int32_t* bucket_token,
    int32_t* bucket_slot,
    hip_gemm_moe::ExpertTileTicket* tickets,
    int32_t* num_tickets,
    int32_t* slot_to_bucket = nullptr,
    float* out_logits = nullptr) {
  std::vector<int32_t> cnt(static_cast<size_t>(n_experts), 0);
  std::vector<float> logits(static_cast<size_t>(n_experts), 0.0f);

  for (int32_t m = 0; m < M; ++m) {
    const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K);
    for (int32_t e = 0; e < n_experts; ++e) {
      double acc = 0.0;
      if (fmt == RouterWeightFmt::F32) {
        const float* we = static_cast<const float*>(w_router) + static_cast<size_t>(e) * static_cast<size_t>(K);
        for (int32_t k = 0; k < K; ++k) acc += static_cast<double>(we[k]) * static_cast<double>(xm[k]);
      } else if (fmt == RouterWeightFmt::BF16) {
        const uint16_t* we =
            static_cast<const uint16_t*>(w_router) + static_cast<size_t>(e) * static_cast<size_t>(K);
        for (int32_t k = 0; k < K; ++k) {
          const float xf = host_bf16_to_f32(host_f32_to_bf16(xm[k]));
          acc += static_cast<double>(host_bf16_to_f32(we[k])) * static_cast<double>(xf);
        }
      } else {
        const size_t blk_per_row = static_cast<size_t>(K / 32);
        const uint8_t* we = static_cast<const uint8_t*>(w_router) +
                            static_cast<size_t>(e) * blk_per_row * 34u;
        for (size_t b = 0; b < blk_per_row; ++b) {
          uint16_t d16 = 0u;
          std::memcpy(&d16, we + b * 34u, 2u);
          const float d = host_fp16_to_f32(d16);
          const int8_t* q = reinterpret_cast<const int8_t*>(we + b * 34u + 2u);
          double bacc = 0.0;
          for (int32_t j = 0; j < 32; ++j) {
            bacc += static_cast<double>(q[j]) * static_cast<double>(xm[b * 32u + static_cast<size_t>(j)]);
          }
          acc += static_cast<double>(d) * bacc;
        }
      }
      const float lg = static_cast<float>(acc);
      logits[static_cast<size_t>(e)] = lg;
      if (out_logits) out_logits[static_cast<size_t>(m) * static_cast<size_t>(n_experts) + static_cast<size_t>(e)] = lg;
    }

    std::vector<float> p(static_cast<size_t>(n_experts), 0.0f);
    std::vector<float> sc(static_cast<size_t>(n_experts), -1e30f);
    for (int32_t e = 0; e < n_experts; ++e) {
      float pv = 1.0f / (1.0f + std::exp(-logits[static_cast<size_t>(e)]));
      if (!(pv == pv)) pv = 0.0f;
      p[static_cast<size_t>(e)] = pv;
      float s = pv + (bias ? bias[e] : 0.0f);
      if (!(s == s)) s = -1e29f;
      sc[static_cast<size_t>(e)] = s;
    }

    float sum_p = 0.0f;
    std::array<int32_t, 8> pick_id{};
    std::array<float, 8> pick_p{};
    for (int32_t k = 0; k < 8; ++k) {
      float bv = -1e31f;
      int32_t bi = 0;
      for (int32_t e = 0; e < n_experts; ++e) {
        if (sc[static_cast<size_t>(e)] > bv) {
          bv = sc[static_cast<size_t>(e)];
          bi = e;
        }
      }
      pick_id[static_cast<size_t>(k)] = bi;
      pick_p[static_cast<size_t>(k)] = p[static_cast<size_t>(bi)];
      sum_p += pick_p[static_cast<size_t>(k)];
      sc[static_cast<size_t>(bi)] = -1e30f;
    }
    const float inv = (sum_p > 0.0f) ? (route_scale / sum_p) : 0.0f;
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t slot = m * 8 + k;
      topk_ids[slot] = pick_id[static_cast<size_t>(k)];
      topk_weights[slot] = pick_p[static_cast<size_t>(k)] * inv;
      if (pick_id[static_cast<size_t>(k)] >= 0 && pick_id[static_cast<size_t>(k)] < n_experts) {
        ++cnt[static_cast<size_t>(pick_id[static_cast<size_t>(k)])];
      }
    }
  }

  std::vector<int32_t> cur(static_cast<size_t>(n_experts), 0);
  int32_t acc = 0;
  int32_t nt = 0;
  for (int32_t e = 0; e < n_experts; ++e) {
    const int32_t c = cnt[static_cast<size_t>(e)];
    if (expert_offsets) expert_offsets[e] = acc;
    cur[static_cast<size_t>(e)] = acc;
    const int32_t end = acc + c;
    for (int32_t pos = acc; pos < end; pos += tile_rows) {
      if (nt < max_tickets) {
        tickets[nt++] = hip_gemm_moe::ExpertTileTicket{e, pos, std::min(tile_rows, end - pos)};
      }
    }
    acc = end;
  }
  if (expert_offsets) expert_offsets[n_experts] = acc;
  if (num_tickets) *num_tickets = nt;

  const int32_t total = M * 8;
  for (int32_t slot = 0; slot < total; ++slot) {
    const int32_t e = topk_ids[slot];
    const int32_t pos = cur[static_cast<size_t>(e)]++;
    bucket_token[pos] = slot / 8;
    bucket_slot[pos] = slot;
    if (slot_to_bucket) slot_to_bucket[slot] = pos;
  }
}

// ============================================================================
// 4. Wave32 AMD RDNA3.5 (gfx1151) Attention, MoE fdot2 & Fused Router Kernels
// ============================================================================

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

namespace hip_kernels {

using fp16_t = kps::keel::gpu_compat::fp16_t;
using fp16_vec2_t = kps::keel::gpu_compat::fp16_vec2_t;
using half16 = __fp16 __attribute__((ext_vector_type(16)));
using float8 = float __attribute__((ext_vector_type(8)));

// ----------------------------------------------------------------------------
// 4A. Shared Device Helpers (Clean Coding: Defined Once, Composed Below)
// ----------------------------------------------------------------------------

__device__ __forceinline__ float opt_attn_sigmoid_f32(float x) noexcept {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint16_t opt_f32_to_bf16(float val) noexcept {
  const uint32_t u = __float_as_uint(val);
  return ((u & 0x7fffffffu) > 0x7f800000u)
             ? static_cast<uint16_t>((u >> 16u) | 0x0040u)
             : static_cast<uint16_t>((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}

__device__ __forceinline__ uint32_t opt_pack_lo_h2(uint32_t a, uint32_t b) noexcept {
  return (a & 0xFFFFu) | ((b & 0xFFFFu) << 16u);
}

__device__ __forceinline__ uint32_t opt_pack_hi_h2(uint32_t a, uint32_t b) noexcept {
  return (a >> 16u) | (b & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t opt_resolve_kv_row_offset(
    int32_t slot,
    int32_t kv_h,
    int32_t kp,
    int32_t n_kv_heads,
    int32_t page_tokens,
    int32_t swa_ring_tokens,
    const int32_t* __restrict__ page_table,
    int32_t max_pages_per_slot,
    int32_t k_stride_elems) noexcept {
  if (kp < 0) return 0xFFFFFFFFu;
  const int32_t eff = (swa_ring_tokens > 0) ? (kp % swa_ring_tokens) : kp;
  const int32_t phys = page_table[static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot) +
                                  static_cast<size_t>(eff / page_tokens)];
  if (phys < 0) return 0xFFFFFFFFu;
  return static_cast<uint32_t>(
      ((static_cast<uint32_t>(phys) * static_cast<uint32_t>(page_tokens) +
        static_cast<uint32_t>(eff % page_tokens)) *
           static_cast<uint32_t>(n_kv_heads) +
       static_cast<uint32_t>(kv_h)) *
      static_cast<uint32_t>(k_stride_elems));
}

__device__ __forceinline__ void opt_wave32_reduce_sum4(
    float& a0, float& a1, float& a2, float& a3) noexcept {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    a0 += __shfl_xor(a0, off, 32);
    a1 += __shfl_xor(a1, off, 32);
    a2 += __shfl_xor(a2, off, 32);
    a3 += __shfl_xor(a3, off, 32);
  }
}

__device__ __forceinline__ void opt_wave32_reduce_sum8(
    float& a0, float& a1, float& a2, float& a3,
    float& b0, float& b1, float& b2, float& b3) noexcept {
  opt_wave32_reduce_sum4(a0, a1, a2, a3);
  opt_wave32_reduce_sum4(b0, b1, b2, b3);
}

__device__ __forceinline__ float opt_iq3s_decode_sr_lds(
    const uint2* __restrict__ s_cb3_f16,
    bool odd_ib,
    uint32_t qh_sh1,
    uint32_t qh_sh2,
    uint32_t q12,
    uint32_t sg,
    uint32_t qh,
    uint32_t sb,
    uint32_t d16,
    fp16_vec2_t wd_out[4]) noexcept {
  const uint32_t nib = odd_ib ? (sb >> 4u) : (sb & 0x0Fu);
  const float db = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16)) *
                   static_cast<float>(1u + 2u * nib);
  const uint32_t idx1 = (q12 & 0xFFu) | ((qh << qh_sh1) & 0x100u);
  const uint32_t idx2 = (q12 >> 8u) | ((qh << qh_sh2) & 0x100u);
  const uint2 a = s_cb3_f16[idx1];
  const uint2 b = s_cb3_f16[idx2];
  inkwell_moe_soa::hip_kernels::dev_apply_sign8_fp16x8(make_uint4(a.x, a.y, b.x, b.y), sg, wd_out);
  return db;
}

__device__ __forceinline__ float opt_iq2s_decode_sr_lds(
    const uint4* __restrict__ s_cb_f16,
    uint32_t qh_shift,
    bool hi_sc,
    uint32_t qsg,
    uint32_t meta16,
    uint32_t d16,
    fp16_vec2_t wd_out[4]) noexcept {
  const uint32_t sc_byte = meta16 >> 8u;
  const uint32_t nib = hi_sc ? (sc_byte >> 4u) : (sc_byte & 0x0Fu);
  const float db = hip_gemm_moe::hip_kernels::dev_f16_to_f32(static_cast<uint16_t>(d16)) *
                   0.25f * (0.5f + static_cast<float>(nib));
  const uint32_t grid_idx = (qsg & 0xFFu) | (((meta16 & 0xFFu) << qh_shift) & 0x300u);
  const uint4 wv = s_cb_f16[grid_idx];
  inkwell_moe_soa::hip_kernels::dev_apply_sign8_fp16x8(wv, qsg >> 8u, wd_out);
  return db;
}

// Exact Wave32 Top-8 Sigmoid+Bias selector across up to 256 experts (8 elements/lane).
__device__ __forceinline__ void opt_wave32_top8_select(
    int32_t lane,
    int32_t n_experts,
    const float p[8],
    float sc[8],
    float route_scale,
    int32_t& out_my_cid,
    float& out_my_w) noexcept {
  float sum_p = 0.0f;
  int32_t my_cid = 0;
  float my_cp = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    float bv = sc[0];
    int32_t bi = lane;
#pragma unroll
    for (int32_t r = 1; r < 8; ++r) {
      if (sc[r] > bv) {
        bv = sc[r];
        bi = lane + r * 32;
      }
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 32);
      const int32_t oi = __shfl_xor(bi, off, 32);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    const int32_t win_lane = bi & 31;
    const int32_t win_r = bi >> 5;
    float local_win_p = 0.0f;
    if (lane == win_lane) {
#pragma unroll
      for (int32_t r = 0; r < 8; ++r) {
        if (r == win_r) {
          local_win_p = p[r];
          sc[r] = -1e30f;
        }
      }
    }
    const float win_p = __shfl(local_win_p, win_lane, 32);
    sum_p += win_p;
    if (lane == k) {
      my_cid = bi;
      my_cp = win_p;
    }
  }
  const float inv = (sum_p > 0.0f) ? (route_scale / sum_p) : 0.0f;
  out_my_cid = my_cid;
  out_my_w = my_cp * inv;
}

// Parallel 256-thread LDS scan + ExpertTileTicket + bucket_token/bucket_slot scatter.
__device__ __forceinline__ void opt_lds_parallel_ticket_scatter(
    int32_t tid,
    int32_t wave,
    int32_t lane,
    int32_t total_slots,
    int32_t n_experts,
    int32_t tile_rows,
    int32_t max_tickets,
    int32_t* s_cnt,
    int32_t* s_off,
    int32_t* s_cur,
    const int32_t* s_topk,
    int32_t* s_wsum,
    int32_t* s_twsum,
    int32_t& s_nt,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ bucket_token,
    int32_t* __restrict__ bucket_slot,
    hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    int32_t* __restrict__ num_tickets,
    int32_t* __restrict__ slot_to_bucket) noexcept {
  const int32_t c = (tid < n_experts) ? s_cnt[tid] : 0;
  int32_t v = c;
#pragma unroll
  for (int32_t off = 1; off < 32; off <<= 1) {
    const int32_t up = __shfl_up(v, off, 32);
    if (lane >= off) v += up;
  }
  if (lane == 31) s_wsum[wave] = v;
  __syncthreads();

  if (tid == 0) {
    int32_t acc = 0;
#pragma unroll
    for (int32_t w = 0; w < 8; ++w) {
      const int32_t cur = s_wsum[w];
      s_wsum[w] = acc;
      acc += cur;
    }
  }
  __syncthreads();

  const int32_t end = v + s_wsum[wave];
  const int32_t beg = end - c;
  s_cur[tid] = beg;
  s_off[tid] = beg;
  if (tid == 255) s_off[256] = end;

  const int32_t t_cnt = (tid < n_experts && c > 0) ? ((c + tile_rows - 1) / tile_rows) : 0;
  int32_t tv = t_cnt;
#pragma unroll
  for (int32_t off = 1; off < 32; off <<= 1) {
    const int32_t up = __shfl_up(tv, off, 32);
    if (lane >= off) tv += up;
  }
  if (lane == 31) s_twsum[wave] = tv;
  __syncthreads();

  if (tid == 0) {
    int32_t acc = 0;
#pragma unroll
    for (int32_t w = 0; w < 8; ++w) {
      const int32_t cur = s_twsum[w];
      s_twsum[w] = acc;
      acc += cur;
    }
  }
  __syncthreads();

  const int32_t t_end = tv + s_twsum[wave];
  const int32_t t_beg = t_end - t_cnt;
  if (tid == 255) {
    const int32_t nt = (t_end < max_tickets) ? t_end : max_tickets;
    s_nt = nt;
    *num_tickets = nt;
  }
  for (int32_t k = 0; k < t_cnt; ++k) {
    if (t_beg + k < max_tickets) {
      const int32_t pos = beg + k * tile_rows;
      const int32_t cnt = ((end - pos) < tile_rows) ? (end - pos) : tile_rows;
      tickets[t_beg + k] = hip_gemm_moe::ExpertTileTicket{tid, pos, cnt};
    }
  }
  if (expert_offsets && tid <= n_experts) {
    expert_offsets[tid] = s_off[tid];
  }
  if (expert_offsets && n_experts == 256 && tid == 255) {
    expert_offsets[256] = s_off[256];
  }
  __syncthreads();

  if (tid == 0) {
    for (int32_t slot = 0; slot < total_slots; ++slot) {
      const int32_t e = s_topk[slot];
      const int32_t pos = s_cur[e]++;
      bucket_token[pos] = slot >> 3;
      bucket_slot[pos] = slot;
      if (slot_to_bucket) slot_to_bucket[slot] = pos;
    }
    const int32_t nt_fill = s_nt;
    for (int32_t ti = nt_fill; ti < max_tickets; ++ti) {
      tickets[ti] = hip_gemm_moe::ExpertTileTicket{0, 0, 0};
    }
  }
}

// ----------------------------------------------------------------------------
// 4B. SWA FP16 Q-Head-Parallel WMMA Decode/Verify/Draft Split-KV Kernel
// ----------------------------------------------------------------------------
// Solves CU starvation when dec_swa_splits = 2..8:
//   - Grid: (n_q_heads=24, 1, num_splits), Block: 64 (2 Wave32 waves, D/2 = 64 each)
//   - n_splits=2 -> 48 WGs (>= 40 CUs!), n_splits=4 -> 96 WGs, n_splits=8 -> 192 WGs.
//   - Supports 1 <= n_rows <= 8 SoloSpecAttnRowDesc (draft & tree-ancestry verify).
//   - Target footprint: 10.9 KiB LDS (5 WGs/WGP), <= 96 VGPRs, priv=0, spill=0.
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(64, 7) k_flash_attn_swa_decode_wmma_gqa3_qhead_f16(
    const hip_attn::SoloSpecAttnRowDesc* __restrict__ rows,
    int32_t n_rows,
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
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t dh = tid >> 5;  // 0: d[0..63], 1: d[64..127]
  const int32_t lane = tid & 31;
  const int32_t col = lane & 15;
  const int32_t half_wave = lane >> 4;
  if (h >= n_q_heads || n_rows <= 0 || sp >= num_splits || tid >= 64) return;

  const int32_t gqa_ratio = n_q_heads / n_kv_heads;
  const int32_t kv_h = h / gqa_ratio;
  const int32_t n_r = (n_rows < 8) ? n_rows : 8;
  const int32_t d_base = dh * 64;
  const bool is_global = (swa_ring_tokens <= 0);

  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2 = 0.6931471805599453f;
  const float scale_log2e = (1.0f / 11.313708498984761f) * kLog2E;

  struct alignas(16) SharedSP {
    fp16_t p[16];
    float s[16];
    float m;
    float l;
    float exp_old;
    float pad;
  };
  struct SharedMetaPod {
    int32_t slot;
    int32_t logical_pos;
    int32_t block_base_pos;
    int32_t block_len;
    int32_t row_block_base;
    uint32_t ancestry_mask;
    uint32_t flags;
  };

  alignas(16) __shared__ fp16_t sQ[8][128 + 8];
  __shared__ union {
    alignas(16) fp16_t k[16][128 + 8];
    alignas(16) fp16_t vt[128][16 + 8];
  } sKV;
  alignas(16) __shared__ SharedSP sSP[8];
  __shared__ SharedMetaPod s_meta[8];
  __shared__ int32_t s_start[8];
  __shared__ int32_t s_end[8];
  __shared__ int32_t s_union_start;
  __shared__ int32_t s_union_end;

  if (tid == 0) {
    int32_t u_start = 0x7fffffff;
    int32_t u_end = -1;
    for (int32_t r = 0; r < 8; ++r) {
      if (r < n_r) {
        const hip_attn::SoloSpecAttnRowDesc md = rows[r];
        s_meta[r] = {md.slot, md.logical_pos, md.block_base_pos, md.block_len,
                     md.row_block_base, md.ancestry_mask, md.flags};
        const int32_t ks =
            is_global ? 0 : ((md.logical_pos - swa_window + 1 > 0) ? (md.logical_pos - swa_window + 1) : 0);
        const int32_t k_end = md.block_base_pos + md.block_len;
        const int32_t k_span = k_end - ks;
        int32_t ms = 0;
        int32_t me = 0;
        if ((md.flags & hip_attn::kVisibleHistorySplits) != 0u) {
          ms = (sp == 0) ? ks : hip_attn::visible_split_edge(md, ks, sp, num_splits, page_tokens);
          me = (sp + 1 == num_splits) ? k_end : hip_attn::visible_split_edge(md, ks, sp + 1, num_splits, page_tokens);
        } else {
          ms = (k_span > 0) ? (ks + static_cast<int32_t>((static_cast<int64_t>(k_span) * sp) / num_splits)) : 0;
          me = (k_span > 0) ? (ks + static_cast<int32_t>((static_cast<int64_t>(k_span) * (sp + 1)) / num_splits)) : 0;
          if (sp > 0 && page_tokens == 64 && k_span >= num_splits * 64) {
            ms = (ms + 63) & ~63;
            if (ms > k_end) ms = k_end;
          }
          if (sp + 1 < num_splits && page_tokens == 64 && k_span >= num_splits * 64) {
            me = (me + 63) & ~63;
            if (me > k_end) me = k_end;
          }
        }
        s_start[r] = ms;
        s_end[r] = me;
        if (ms < me) {
          if (ms < u_start) u_start = ms;
          if (me > u_end) u_end = me;
        }
      } else {
        s_start[r] = 0;
        s_end[r] = 0;
      }
      sSP[r].m = -INFINITY;
      sSP[r].l = 0.0f;
      sSP[r].exp_old = 1.0f;
    }
    s_union_start = u_start;
    s_union_end = u_end;
  }

  // Load Q[n_r][128] -> sQ[8][136] (64 threads load 8x32 float4s = 4 passes).
  for (int32_t r = 0; r < n_r; ++r) {
    const int32_t d4 = lane * 4;
    if (dh == 0 && d4 < 128) {
      const float4 qv = *reinterpret_cast<const float4*>(
          q_in + (static_cast<size_t>(r) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(h)) * 128u +
          static_cast<size_t>(d4));
      sQ[r][d4 + 0] = static_cast<fp16_t>(qv.x);
      sQ[r][d4 + 1] = static_cast<fp16_t>(qv.y);
      sQ[r][d4 + 2] = static_cast<fp16_t>(qv.z);
      sQ[r][d4 + 3] = static_cast<fp16_t>(qv.w);
    }
  }
  if (n_r < 8 && dh == 1) {
    for (int32_t r = n_r; r < 8; ++r) {
      const int32_t d4 = lane * 4;
      *reinterpret_cast<uint2*>(&sQ[r][d4]) = make_uint2(0u, 0u);
    }
  }
  __syncthreads();

  if (s_union_start >= s_union_end) {
    if (dh == 0 && lane < n_r) {
      const size_t rh = static_cast<size_t>(lane) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(h);
      const size_t p_idx = rh * static_cast<size_t>(num_splits) + static_cast<size_t>(sp);
      part_m[p_idx] = -INFINITY;
      part_l[p_idx] = 0.0f;
      float* po = part_o + p_idx * 128u;
      for (int32_t d = 0; d < 128; ++d) po[d] = 0.0f;
    }
    return;
  }

  float8 o_acc[4];
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) {
    o_acc[db] = {0, 0, 0, 0, 0, 0, 0, 0};
  }

  const int32_t slot0 = s_meta[0].slot;
  const int32_t union_start = s_union_start;
  const int32_t union_end = s_union_end;

  for (int32_t kb = union_start; kb < union_end; kb += 16) {
    const int32_t kn = (union_end - kb < 16) ? (union_end - kb) : 16;

    // Cooperatively load 16x128 K into sK[16][136] using 64 threads (4 uint4/thread).
#pragma unroll
    for (int32_t iter = 0; iter < 4; ++iter) {
      const int32_t idx = iter * 64 + tid;  // 0..255 (16 keys x 16 uint4s)
      const int32_t ki = idx >> 4;
      const int32_t cu = idx & 15;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      if (ki < kn) {
        const uint32_t off = opt_resolve_kv_row_offset(
            slot0, kv_h, kb + ki, n_kv_heads, page_tokens, swa_ring_tokens, page_table, max_pages_per_slot, 128);
        if (off != 0xFFFFFFFFu) {
          kv = *reinterpret_cast<const uint4*>(pool_k + off + static_cast<size_t>(cu * 8));
        }
      }
      *reinterpret_cast<uint4*>(&sKV.k[ki][cu * 8]) = kv;
    }
    __syncthreads();

    float8 c_frag = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int32_t ks = 0; ks < 4; ++ks) {
      half16 a_frag, b_frag;
      const int32_t dc = d_base + ks * 16;
      const uint4 a_lo = (col < n_r) ? *reinterpret_cast<const uint4*>(&sQ[col][dc]) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 a_hi = (col < n_r) ? *reinterpret_cast<const uint4*>(&sQ[col][dc + 8]) : make_uint4(0u, 0u, 0u, 0u);
      __builtin_memcpy(&a_frag, &a_lo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&a_frag) + 16, &a_hi, 16);

      const uint4 b_lo = *reinterpret_cast<const uint4*>(&sKV.k[col][dc]);
      const uint4 b_hi = *reinterpret_cast<const uint4*>(&sKV.k[col][dc + 8]);
      __builtin_memcpy(&b_frag, &b_lo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &b_hi, 16);

      c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
    }

    // Store partial D-half scores into sSP[r].s[col], reduce across dh=0,1.
    if (dh == 0) {
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const int32_t r = i * 2 + half_wave;
        if (r < n_r) sSP[r].s[col] = c_frag[i];
      }
    }
    __syncthreads();
    if (dh == 1) {
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const int32_t r = i * 2 + half_wave;
        if (r < n_r) sSP[r].s[col] += c_frag[i];
      }
    }
    __syncthreads();

    // Load & transpose 16x128 V -> sVt[128][24] while dh=0 computes row-wise online softmax.
#pragma unroll
    for (int32_t iter = 0; iter < 4; ++iter) {
      const int32_t idx = iter * 64 + tid;
      const int32_t ki = idx >> 4;
      const int32_t cu = idx & 15;
      uint4 vv = make_uint4(0u, 0u, 0u, 0u);
      if (ki < kn) {
        const uint32_t off = opt_resolve_kv_row_offset(
            slot0, kv_h, kb + ki, n_kv_heads, page_tokens, swa_ring_tokens, page_table, max_pages_per_slot, 128);
        if (off != 0xFFFFFFFFu) {
          vv = *reinterpret_cast<const uint4*>(pool_v + off + static_cast<size_t>(cu * 8));
        }
      }
      const fp16_t* vh = reinterpret_cast<const fp16_t*>(&vv);
      const int32_t d0 = cu * 8;
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) sKV.vt[d0 + j][ki] = vh[j];
    }

    if (dh == 0) {
      const int32_t r = lane >> 4;  // wave0 lanes 0..15 / 16..31 handle 2 rows per step
      const int32_t c16 = lane & 15;
#pragma unroll 1
      for (int32_t rb = 0; rb < n_r; rb += 2) {
        const int32_t rr = rb + r;
        if (rr < n_r) {
          const SharedMetaPod md = s_meta[rr];
          const int32_t kp = kb + c16;
          bool vis = (c16 < kn && kp >= s_start[rr] && kp < s_end[rr]);
          int32_t dist = 0;
          if (vis) {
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
          }
          float sc = -INFINITY;
          if (vis) {
            const bool abs_rel = (md.flags & 1u) != 0u;
            const int32_t eff_dist = (dist >= 0) ? dist : (abs_rel ? -dist : -1);
            const float rb_v =
                (eff_dist >= 0)
                    ? hip_attn::dev_eval_rel_bias(
                          rr, h, n_q_heads, eff_dist, d_rel, rel_extent, clamp_far_rel_bias,
                          rel_bias_preproj, r_clipped, rel_bias_w)
                    : 0.0f;
            if (eff_dist >= 0 || abs_rel || md.ancestry_mask == 0u) {
              sc = fmaf(sSP[rr].s[c16], scale_log2e, rb_v * kLog2E);
            }
          }
          float tmax = sc;
          tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16));
          tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
          tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16));
          tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));

          float m_old = sSP[rr].m;
          float l_old = sSP[rr].l;
          float eo = 1.0f;
          if (tmax > m_old) {
            eo = isfinite(m_old) ? exp2f(m_old - tmax) : 0.0f;
            l_old *= eo;
            m_old = tmax;
          }
          const float pv = (vis && isfinite(m_old)) ? exp2f(sc - m_old) : 0.0f;
          float tsum = pv;
          tsum += __shfl_xor(tsum, 8, 16);
          tsum += __shfl_xor(tsum, 4, 16);
          tsum += __shfl_xor(tsum, 2, 16);
          tsum += __shfl_xor(tsum, 1, 16);
          if (c16 == 0) {
            sSP[rr].m = m_old;
            sSP[rr].l = l_old + tsum;
            sSP[rr].exp_old = eo;
          }
          sSP[rr].p[c16] = static_cast<fp16_t>(pv);
        }
      }
    }
    __syncthreads();

    // Rescale o_acc and execute 4 hardware FP16 WMMAs for P @ V.
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      const int32_t r = i * 2 + half_wave;
      if (r < n_r) {
        const float eo = sSP[r].exp_old;
        if (eo != 1.0f) {
#pragma unroll
          for (int32_t db = 0; db < 4; ++db) o_acc[db][i] *= eo;
        }
      }
    }
    half16 p_frag;
    const uint4 plo = (col < n_r) ? *reinterpret_cast<const uint4*>(&sSP[col].p[0]) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 phi = (col < n_r) ? *reinterpret_cast<const uint4*>(&sSP[col].p[8]) : make_uint4(0u, 0u, 0u, 0u);
    __builtin_memcpy(&p_frag, &plo, 16);
    __builtin_memcpy(reinterpret_cast<char*>(&p_frag) + 16, &phi, 16);
#pragma unroll
    for (int32_t db = 0; db < 4; ++db) {
      half16 v_frag;
      const int32_t d_col = d_base + db * 16 + col;
      const uint4 vlo = *reinterpret_cast<const uint4*>(&sKV.vt[d_col][0]);
      const uint4 vhi = *reinterpret_cast<const uint4*>(&sKV.vt[d_col][8]);
      __builtin_memcpy(&v_frag, &vlo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&v_frag) + 16, &vhi, 16);
      o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[db]);
    }
    __syncthreads();
  }

  for (int32_t r = 0; r < n_r; ++r) {
    const size_t rh = static_cast<size_t>(r) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(h);
    const size_t p_idx = rh * static_cast<size_t>(num_splits) + static_cast<size_t>(sp);
    if (dh == 0 && lane == 0) {
      part_m[p_idx] = isfinite(sSP[r].m) ? (sSP[r].m * kLn2) : -INFINITY;
      part_l[p_idx] = sSP[r].l;
    }
    float* po = part_o + p_idx * 128u;
    const int32_t r_slot = r >> 1;
    if ((r & 1) == half_wave) {
#pragma unroll
      for (int32_t db = 0; db < 4; ++db) {
        po[d_base + db * 16 + col] = o_acc[db][r_slot];
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 4C. Low-VGPR (<= 128 VGPRs) Global TQ4/TQ8/FP16 SoloSpec GQA-3 WMMA Kernel
// ----------------------------------------------------------------------------
// Cuts register pressure vs solospec_wmma_gqa_tq_impl (175 -> <= 116 VGPRs) and
// decode_wmma_gqa3_impl (177 -> <= 116 VGPRs) by keeping Q in bank-padded LDS
// sQ[2][12][136] (6.5 KiB) instead of 4x half16 q_reg (32 live VGPRs/thread)
// and using a K_TILE=16 phased load->dequant->LDS path without simultaneous
// k_pf + v_pf + q_reg + c_frag live ranges across softmax.
// Grid: (n_kv_heads, 1, num_splits), Block: 128 (4 Wave32 warps).
// ----------------------------------------------------------------------------
template <int32_t kKvBits, bool kPrimeDraft = false>
__global__ void __launch_bounds__(128, 12) k_flash_attn_solospec_wmma_gqa3_tq_opt(
    const hip_attn::SoloSpecAttnRowDesc* __restrict__ rows,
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
  const int32_t kv_h = static_cast<int32_t>(blockIdx.x);
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t g_half = wave >> 1;  // 0: rows 0..3; 1: rows 4..7 (3 GQA heads each => <= 12 queries)
  const int32_t dh = wave & 1;
  const int32_t lane = tid & 31;
  const int32_t col = lane & 15;
  const int32_t half_wave = lane >> 4;
  if (kv_h >= n_kv_heads || n_rows <= 0 || sp >= num_splits || tid >= 128) return;

  const int32_t n_r = (n_rows < 8) ? n_rows : 8;
  const int32_t row_base = g_half * 4;
  const int32_t n_r_half = (n_r > row_base) ? ((n_r - row_base < 4) ? (n_r - row_base) : 4) : 0;
  const int32_t n_q = n_r_half * 3;
  const int32_t q_head_base = kv_h * 3;
  const int32_t d_base = dh * 64;
  const bool is_global = (swa_ring_tokens <= 0);
  const float tq4_lut = (kKvBits == 4) ? tq_kv::dev_tq4_lut_init(lane) : 0.0f;

  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2 = 0.6931471805599453f;
  const float scale_log2e = (1.0f / 11.313708498984761f) * kLog2E;

  struct alignas(16) SharedSP {
    fp16_t p[16];
    float s[16];
    float m;
    float l;
    float exp_old;
    float rb_far_log2;
  };
  struct SharedMetaPod {
    int32_t slot;
    int32_t logical_pos;
    int32_t block_base_pos;
    int32_t block_len;
    int32_t row_block_base;
    uint32_t ancestry_mask;
    uint32_t flags;
  };

  alignas(16) __shared__ fp16_t sQ[2][12][128 + 8];
  __shared__ union {
    alignas(16) fp16_t k[16][128 + 8];
    alignas(16) fp16_t vt[128][16 + 8];
  } sKV;
  alignas(16) __shared__ SharedSP sSP[2][12];
  __shared__ SharedMetaPod s_meta[8];
  __shared__ int32_t s_start[8];
  __shared__ int32_t s_end[8];
  __shared__ int32_t s_union_start;
  __shared__ int32_t s_union_end;
  __shared__ int32_t s_min_lpos;

  if (tid == 0) {
    int32_t u_start = 0x7fffffff;
    int32_t u_end = -1;
    int32_t min_lp = 0x7fffffff;
    for (int32_t r = 0; r < 8; ++r) {
      if (r < n_r) {
        const hip_attn::SoloSpecAttnRowDesc md = rows[r];
        s_meta[r] = {md.slot, md.logical_pos, md.block_base_pos, md.block_len,
                     md.row_block_base, md.ancestry_mask, md.flags};
        if (md.logical_pos < min_lp) min_lp = md.logical_pos;
        const int32_t ks =
            is_global ? 0 : ((md.logical_pos - swa_window + 1 > 0) ? (md.logical_pos - swa_window + 1) : 0);
        const int32_t k_end = md.block_base_pos + md.block_len;
        const int32_t k_span = k_end - ks;
        int32_t ms = 0;
        int32_t me = 0;
        if ((md.flags & hip_attn::kVisibleHistorySplits) != 0u) {
          ms = (sp == 0) ? ks : hip_attn::visible_split_edge(md, ks, sp, num_splits, page_tokens);
          me = (sp + 1 == num_splits) ? k_end : hip_attn::visible_split_edge(md, ks, sp + 1, num_splits, page_tokens);
        } else {
          ms = (k_span > 0) ? (ks + static_cast<int32_t>((static_cast<int64_t>(k_span) * sp) / num_splits)) : 0;
          me = (k_span > 0) ? (ks + static_cast<int32_t>((static_cast<int64_t>(k_span) * (sp + 1)) / num_splits)) : 0;
          if (sp > 0 && page_tokens == 64 && k_span >= num_splits * 64) {
            ms = (ms + 63) & ~63;
            if (ms > k_end) ms = k_end;
          }
          if (sp + 1 < num_splits && page_tokens == 64 && k_span >= num_splits * 64) {
            me = (me + 63) & ~63;
            if (me > k_end) me = k_end;
          }
        }
        s_start[r] = ms;
        s_end[r] = me;
        if (ms < me) {
          if (ms < u_start) u_start = ms;
          if (me > u_end) u_end = me;
        }
      } else {
        s_start[r] = 0;
        s_end[r] = 0;
      }
    }
    s_union_start = u_start;
    s_union_end = u_end;
    s_min_lpos = min_lp;
  }

  // Stage Q into sQ[g_half][12][136] (frees 32 VGPRs/thread across the entire K-loop!).
  for (int32_t q = 0; q < 12; ++q) {
    const int32_t d4 = lane * 4;
    if (q < n_q && dh == 0) {
      const int32_t r_abs = row_base + (q / 3);
      const int32_t h = q_head_base + (q % 3);
      const float4 qv = *reinterpret_cast<const float4*>(
          q_in + (static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(h)) * 128u +
          static_cast<size_t>(d4));
      sQ[g_half][q][d4 + 0] = static_cast<fp16_t>(qv.x);
      sQ[g_half][q][d4 + 1] = static_cast<fp16_t>(qv.y);
      sQ[g_half][q][d4 + 2] = static_cast<fp16_t>(qv.z);
      sQ[g_half][q][d4 + 3] = static_cast<fp16_t>(qv.w);
    } else if (q >= n_q && dh == 1) {
      *reinterpret_cast<uint2*>(&sQ[g_half][q][d4]) = make_uint2(0u, 0u);
    }
  }
  if (dh == 0 && lane < 12) {
    sSP[g_half][lane].m = -INFINITY;
    sSP[g_half][lane].l = 0.0f;
    sSP[g_half][lane].exp_old = 1.0f;
    float rb_far = 0.0f;
    if (lane < n_q && clamp_far_rel_bias && rel_extent > 0) {
      const int32_t r_abs = row_base + (lane / 3);
      const int32_t h = q_head_base + (lane % 3);
      rb_far = hip_attn::dev_eval_rel_bias(
                   r_abs, h, n_q_heads, rel_extent - 1, d_rel, rel_extent, true,
                   rel_bias_preproj, r_clipped, rel_bias_w) *
               kLog2E;
    }
    sSP[g_half][lane].rb_far_log2 = rb_far;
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

  if (union_start >= union_end || advance_kb(union_start) >= union_end) {
    if (dh == 0 && lane < n_q) {
      const int32_t r_abs = row_base + (lane / 3);
      const int32_t h = q_head_base + (lane % 3);
      const size_t p_idx =
          (static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(h)) *
              static_cast<size_t>(num_splits) +
          static_cast<size_t>(sp);
      part_m[p_idx] = -INFINITY;
      part_l[p_idx] = 0.0f;
      float* po = part_o + p_idx * 128u;
      for (int32_t d = 0; d < 128; ++d) po[d] = 0.0f;
    }
    return;
  }

  float8 o_acc[4];
#pragma unroll
  for (int32_t db = 0; db < 4; ++db) {
    o_acc[db] = {0, 0, 0, 0, 0, 0, 0, 0};
  }

  const int32_t slot0 = s_meta[0].slot;
  const int32_t k_stride_elems = (kKvBits == 4) ? 32 : ((kKvBits == 8) ? 64 : 128);
  const int32_t ki_load = tid >> 3;         // 0..15 (16 keys)
  const int32_t kv_d8 = (tid & 7) * 16;     // 0, 16, .., 112 (16 dims/thread -> 8 threads/key)

  for (int32_t kb = advance_kb(union_start); kb < union_end; kb = advance_kb(kb + 16)) {
    const int32_t kn = (union_end - kb < 16) ? (union_end - kb) : 16;
    const float w_log2 =
        (kPrimeDraft && use_prime_far && kb >= 256 && (kb + 16) <= (min_lpos - 2048))
            ? prime_log2_w
            : 0.0f;

    // Step 1: Dequantize K[16][128] -> sK[16][136] directly in 1 pass (0 persistent k_pf registers!).
    {
      uint4 lo = make_uint4(0u, 0u, 0u, 0u);
      uint4 hi = make_uint4(0u, 0u, 0u, 0u);
      if (ki_load < kn) {
        const uint32_t off = opt_resolve_kv_row_offset(
            slot0, kv_h, kb + ki_load, n_kv_heads, page_tokens, swa_ring_tokens,
            page_table, max_pages_per_slot, k_stride_elems);
        if (off != 0xFFFFFFFFu) {
          if constexpr (kKvBits == 16) {
            lo = *reinterpret_cast<const uint4*>(pool_k + off + static_cast<size_t>(kv_d8));
            hi = *reinterpret_cast<const uint4*>(pool_k + off + static_cast<size_t>(kv_d8 + 8));
          } else {
            const size_t tok_idx = static_cast<size_t>(off) / static_cast<size_t>(k_stride_elems);
            lo = hip_attn::attn_load_kv8_f16_lut<kKvBits>(pool_k, scale_k, tok_idx, kv_d8, tq4_lut);
            hi = hip_attn::attn_load_kv8_f16_lut<kKvBits>(pool_k, scale_k, tok_idx, kv_d8 + 8, tq4_lut);
          }
        }
      }
      *reinterpret_cast<uint4*>(&sKV.k[ki_load][kv_d8]) = lo;
      *reinterpret_cast<uint4*>(&sKV.k[ki_load][kv_d8 + 8]) = hi;
    }
    __syncthreads();

    // Step 2: QK^T via 4x FP16 WMMA loading Q fragments from sQ (saves 32 VGPRs/thread!).
    float8 c_frag = {0, 0, 0, 0, 0, 0, 0, 0};
    if (n_q > 0) {
#pragma unroll
      for (int32_t ks = 0; ks < 4; ++ks) {
        half16 a_frag, b_frag;
        const int32_t dc = d_base + ks * 16;
        const uint4 alo = (col < n_q) ? *reinterpret_cast<const uint4*>(&sQ[g_half][col][dc]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 ahi = (col < n_q) ? *reinterpret_cast<const uint4*>(&sQ[g_half][col][dc + 8]) : make_uint4(0u, 0u, 0u, 0u);
        __builtin_memcpy(&a_frag, &alo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&a_frag) + 16, &ahi, 16);

        const uint4 blo = *reinterpret_cast<const uint4*>(&sKV.k[col][dc]);
        const uint4 bhi = *reinterpret_cast<const uint4*>(&sKV.k[col][dc + 8]);
        __builtin_memcpy(&b_frag, &blo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&b_frag) + 16, &bhi, 16);

        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
      }
      if (dh == 0) {
#pragma unroll
        for (int32_t i = 0; i < 6; ++i) {
          const int32_t q = i * 2 + half_wave;
          if (q < n_q) sSP[g_half][q].s[col] = c_frag[i];
        }
      }
    }
    __syncthreads();
    if (n_q > 0 && dh == 1) {
#pragma unroll
      for (int32_t i = 0; i < 6; ++i) {
        const int32_t q = i * 2 + half_wave;
        if (q < n_q) sSP[g_half][q].s[col] += c_frag[i];
      }
    }
    __syncthreads();

    // Step 3: Load & dequantize V[16][128] -> sVt[128][24] + row-wise online softmax.
    {
      uint4 lo = make_uint4(0u, 0u, 0u, 0u);
      uint4 hi = make_uint4(0u, 0u, 0u, 0u);
      if (ki_load < kn) {
        const uint32_t off = opt_resolve_kv_row_offset(
            slot0, kv_h, kb + ki_load, n_kv_heads, page_tokens, swa_ring_tokens,
            page_table, max_pages_per_slot, k_stride_elems);
        if (off != 0xFFFFFFFFu) {
          if constexpr (kKvBits == 16) {
            lo = *reinterpret_cast<const uint4*>(pool_v + off + static_cast<size_t>(kv_d8));
            hi = *reinterpret_cast<const uint4*>(pool_v + off + static_cast<size_t>(kv_d8 + 8));
          } else {
            const size_t tok_idx = static_cast<size_t>(off) / static_cast<size_t>(k_stride_elems);
            lo = hip_attn::attn_load_kv8_f16_lut<kKvBits>(pool_v, scale_v, tok_idx, kv_d8, tq4_lut);
            hi = hip_attn::attn_load_kv8_f16_lut<kKvBits>(pool_v, scale_v, tok_idx, kv_d8 + 8, tq4_lut);
          }
        }
      }
      const fp16_t* vlo_h = reinterpret_cast<const fp16_t*>(&lo);
      const fp16_t* vhi_h = reinterpret_cast<const fp16_t*>(&hi);
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) {
        sKV.vt[kv_d8 + j][ki_load] = vlo_h[j];
        sKV.vt[kv_d8 + 8 + j][ki_load] = vhi_h[j];
      }
    }

    if (n_q > 0 && dh == 0) {
      const int32_t q_sub = lane >> 4;
      const int32_t c16 = lane & 15;
#pragma unroll 1
      for (int32_t qb = 0; qb < n_q; qb += 2) {
        const int32_t q = qb + q_sub;
        if (q < n_q) {
          const int32_t rr = row_base + (q / 3);
          const int32_t h = q_head_base + (q % 3);
          const SharedMetaPod md = s_meta[rr];
          const int32_t kp = kb + c16;
          bool vis = (c16 < kn && kp >= s_start[rr] && kp < s_end[rr]);
          int32_t dist = 0;
          if (vis) {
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
          }
          float sc = -INFINITY;
          if (vis) {
            const bool abs_rel = (md.flags & 1u) != 0u;
            const int32_t eff_dist = (dist >= 0) ? dist : (abs_rel ? -dist : -1);
            float rb_log2 = 0.0f;
            if (eff_dist >= 0) {
              rb_log2 = (clamp_far_rel_bias && rel_extent > 0 && eff_dist >= rel_extent)
                            ? sSP[g_half][q].rb_far_log2
                            : (hip_attn::dev_eval_rel_bias(
                                   rr, h, n_q_heads, eff_dist, d_rel, rel_extent, clamp_far_rel_bias,
                                   rel_bias_preproj, r_clipped, rel_bias_w) *
                               kLog2E);
            }
            if (eff_dist >= 0 || abs_rel || md.ancestry_mask == 0u) {
              sc = fmaf(sSP[g_half][q].s[c16], scale_log2e, rb_log2 + w_log2);
            }
          }
          float tmax = sc;
          tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16));
          tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
          tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16));
          tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));

          float m_old = sSP[g_half][q].m;
          float l_old = sSP[g_half][q].l;
          float eo = 1.0f;
          if (tmax > m_old) {
            eo = isfinite(m_old) ? exp2f(m_old - tmax) : 0.0f;
            l_old *= eo;
            m_old = tmax;
          }
          const float pv = (vis && isfinite(m_old)) ? exp2f(sc - m_old) : 0.0f;
          float tsum = pv;
          tsum += __shfl_xor(tsum, 8, 16);
          tsum += __shfl_xor(tsum, 4, 16);
          tsum += __shfl_xor(tsum, 2, 16);
          tsum += __shfl_xor(tsum, 1, 16);
          if (c16 == 0) {
            sSP[g_half][q].m = m_old;
            sSP[g_half][q].l = l_old + tsum;
            sSP[g_half][q].exp_old = eo;
          }
          sSP[g_half][q].p[c16] = static_cast<fp16_t>(pv);
        }
      }
    }
    __syncthreads();

    // Step 4: Rescale o_acc and accumulate P @ V via 4 hardware FP16 WMMAs.
    if (n_q > 0) {
#pragma unroll
      for (int32_t i = 0; i < 6; ++i) {
        const int32_t q = i * 2 + half_wave;
        if (q < n_q) {
          const float eo = sSP[g_half][q].exp_old;
          if (eo != 1.0f) {
#pragma unroll
            for (int32_t db = 0; db < 4; ++db) o_acc[db][i] *= eo;
          }
        }
      }
      half16 p_frag;
      const uint4 plo = (col < n_q) ? *reinterpret_cast<const uint4*>(&sSP[g_half][col].p[0]) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 phi = (col < n_q) ? *reinterpret_cast<const uint4*>(&sSP[g_half][col].p[8]) : make_uint4(0u, 0u, 0u, 0u);
      __builtin_memcpy(&p_frag, &plo, 16);
      __builtin_memcpy(reinterpret_cast<char*>(&p_frag) + 16, &phi, 16);
#pragma unroll
      for (int32_t db = 0; db < 4; ++db) {
        half16 v_frag;
        const int32_t d_col = d_base + db * 16 + col;
        const uint4 vlo = *reinterpret_cast<const uint4*>(&sKV.vt[d_col][0]);
        const uint4 vhi = *reinterpret_cast<const uint4*>(&sKV.vt[d_col][8]);
        __builtin_memcpy(&v_frag, &vlo, 16);
        __builtin_memcpy(reinterpret_cast<char*>(&v_frag) + 16, &vhi, 16);
        o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_frag, v_frag, o_acc[db]);
      }
    }
    __syncthreads();
  }

  for (int32_t q = 0; q < n_q; ++q) {
    const int32_t r_abs = row_base + (q / 3);
    const int32_t h = q_head_base + (q % 3);
    const size_t p_idx =
        (static_cast<size_t>(r_abs) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(h)) *
            static_cast<size_t>(num_splits) +
        static_cast<size_t>(sp);
    if (dh == 0 && lane == 0) {
      part_m[p_idx] = isfinite(sSP[g_half][q].m) ? (sSP[g_half][q].m * kLn2) : -INFINITY;
      part_l[p_idx] = sSP[g_half][q].l;
    }
    float* po = part_o + p_idx * 128u;
    const int32_t q_slot = q >> 1;
    if ((q & 1) == half_wave) {
#pragma unroll
      for (int32_t db = 0; db < 4; ++db) {
        po[d_base + db * 16 + col] = o_acc[db][q_slot];
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 4D. Consolidated Decode/Verify MoE fdot2 Kernels (64/128 rows/WG, 0-barrier LDS)
// ----------------------------------------------------------------------------
// Cuts redundant s_cb3_f16 (4 KiB) / s_cb (16 KiB) reloads by 2x across the ~35
// verify tickets/layer (cnt=1..3) and pre-stages all blocks in LDS for zero inner
// __syncthreads() barriers on cnt <= 3 (W13) and cnt <= 4 (W2).
// ----------------------------------------------------------------------------

template <int32_t kMaxCnt>
__global__ void __launch_bounds__(256, 3) k_vellum_moe_w13_iq3s_soa_fdot2_opt(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const float* __restrict__ X,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_token,
    const int32_t* __restrict__ bucket_slot,
    const uint32_t* __restrict__ iq3s_cb,
    float* __restrict__ mid_out,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
  static_assert(kMaxCnt == 1 || kMaxCnt == 4 || kMaxCnt == 8, "kMaxCnt must be 1, 4, or 8");
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = tk.count;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t lim = (cnt < kMaxCnt) ? cnt : kMaxCnt;
  const int32_t nb = D >> 8;
  const int32_t ib = lane >> 2;
  const int32_t l = lane & 3;
  const uint32_t qh_sh1 = static_cast<uint32_t>(8 - 2 * l);
  const uint32_t qh_sh2 = static_cast<uint32_t>(7 - 2 * l);
  const bool odd_ib = ((ib & 1) != 0);
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint2* d_base = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) *
                    vellum_moe_soa::kIq3SSoaBlk108Bytes);

  // 4 KiB codebook + up to 27*512B = 13.5 KiB all-in-LDS X staging (<= 17.5 KiB -> 3 WGs/WGP!).
  alignas(16) __shared__ uint2 s_cb3_f16[512];
  __shared__ union {
    alignas(16) uint4 all[27][32];
    alignas(16) uint4 buf[2][kMaxCnt][32];
  } s_x;
  __shared__ int32_t s_slot[kMaxCnt];

#pragma unroll
  for (int32_t i = tid; i < 512; i += 256) {
    s_cb3_f16[i] = vellum_moe_soa::hip_kernels::dev_u32_bytes_to_fp16x4(iq3s_cb[i]);
  }
  if (tid < lim) {
    s_slot[tid] = bucket_slot[tk.bucket_start + tid];
  }

  const bool all_in_lds = (lim * nb <= 27);
  if (all_in_lds) {
    for (int32_t tb = wave; tb < lim * nb; tb += 8) {
      const int32_t t = tb / nb;
      const int32_t b = tb - t * nb;
      const int32_t mt = bucket_token[tk.bucket_start + t];
      const float* xb = X + static_cast<size_t>(mt) * static_cast<size_t>(D) +
                        static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);
      s_x.all[tb][lane] = inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(
          *reinterpret_cast<const float4*>(xb), *reinterpret_cast<const float4*>(xb + 4));
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    // 64 logical rows/WG (kRowSteps = 4 => 8 waves * 4 steps * 2 rows = 64 rows), ZERO inner barriers!
#pragma unroll 1
    for (int32_t step = 0; step < 4; ++step) {
      const int32_t rg = static_cast<int32_t>(blockIdx.x) * 32 + step * 8 + wave;
      const int32_t r0 = rg * 2;
      if (r0 >= logical_inter) continue;
      const uint8_t* grp_ptr =
          exp_ptr + static_cast<size_t>(rg) * static_cast<size_t>(nb) * vellum_moe_soa::kIq3SSoaGrp432Bytes;
      const uint2* d_ptr = d_base + static_cast<size_t>(rg) * static_cast<size_t>(nb);

      auto run_all = [&](auto cap_tag) __attribute__((always_inline)) {
        constexpr int32_t kCap = decltype(cap_tag)::value;
        float ag0[kCap]{}, au0[kCap]{}, ag1[kCap]{}, au1[kCap]{};
        for (int32_t b = 0; b < nb; ++b) {
          const uint8_t* blk = grp_ptr + static_cast<size_t>(b) * vellum_moe_soa::kIq3SSoaGrp432Bytes;
          const uint2 qs4 = reinterpret_cast<const uint2*>(blk)[lane];
          const uint32_t sg4 = reinterpret_cast<const uint32_t*>(blk + 256u)[lane];
          const uint32_t qh4 = reinterpret_cast<const uint32_t*>(blk + 384u)[ib];
          const uint32_t sc4 = reinterpret_cast<const uint32_t*>(blk + 416u)[ib >> 1];
          const uint2 d4 = d_ptr[b];

          fp16_vec2_t wg0[4], wu0[4], wg1[4], wu1[4];
          const float dbg0 = opt_iq3s_decode_sr_lds(s_cb3_f16, odd_ib, qh_sh1, qh_sh2, qs4.x & 0xFFFFu, sg4 & 0xFFu, qh4 & 0xFFu, sc4 & 0xFFu, d4.x & 0xFFFFu, wg0);
          const float dbu0 = opt_iq3s_decode_sr_lds(s_cb3_f16, odd_ib, qh_sh1, qh_sh2, qs4.x >> 16u, (sg4 >> 8u) & 0xFFu, (qh4 >> 8u) & 0xFFu, (sc4 >> 8u) & 0xFFu, d4.x >> 16u, wu0);
          const float dbg1 = opt_iq3s_decode_sr_lds(s_cb3_f16, odd_ib, qh_sh1, qh_sh2, qs4.y & 0xFFFFu, (sg4 >> 16u) & 0xFFu, (qh4 >> 16u) & 0xFFu, (sc4 >> 16u) & 0xFFu, d4.y & 0xFFFFu, wg1);
          const float dbu1 = opt_iq3s_decode_sr_lds(s_cb3_f16, odd_ib, qh_sh1, qh_sh2, qs4.y >> 16u, sg4 >> 24u, qh4 >> 24u, sc4 >> 24u, d4.y >> 16u, wu1);

#pragma unroll
          for (int32_t t = 0; t < kCap; ++t) {
            if (t < lim) {
              const uint4 xp4 = s_x.all[t * nb + b][lane];
              ag0[t] = fmaf(dbg0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg0, xp4), ag0[t]);
              au0[t] = fmaf(dbu0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu0, xp4), au0[t]);
              ag1[t] = fmaf(dbg1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg1, xp4), ag1[t]);
              au1[t] = fmaf(dbu1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu1, xp4), au1[t]);
            }
          }
        }
#pragma unroll
        for (int32_t t = 0; t < kCap; ++t) {
          if (t < lim) {
            opt_wave32_reduce_sum4(ag0[t], au0[t], ag1[t], au1[t]);
            if (lane == 0) {
              const size_t base = static_cast<size_t>(s_slot[t]) * static_cast<size_t>(logical_inter) +
                                  static_cast<size_t>(r0);
              mid_out[base] = hip_gemm_moe::situ_f32(ag0[t], au0[t], situ_beta, situ_lb);
              mid_out[base + 1u] = hip_gemm_moe::situ_f32(ag1[t], au1[t], situ_beta, situ_lb);
            }
          }
        }
      };

      if (lim == 1) {
        run_all(std::integral_constant<int32_t, 1>{});
      } else if (lim <= 4) {
        run_all(std::integral_constant<int32_t, 4>{});
      } else {
        run_all(std::integral_constant<int32_t, kMaxCnt>{});
      }
    }
    return;
  }

  // Fallback double-buffered staging when lim * nb > 27 (still widened to 64 rows/WG!).
  auto stage_x = [&](int32_t buf, int32_t b) __attribute__((always_inline)) {
    for (int32_t t = wave; t < lim; t += 8) {
      const int32_t mt = bucket_token[tk.bucket_start + t];
      const float* xb = X + static_cast<size_t>(mt) * static_cast<size_t>(D) +
                        static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);
      s_x.buf[buf][t][lane] = inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(
          *reinterpret_cast<const float4*>(xb), *reinterpret_cast<const float4*>(xb + 4));
    }
  };

  constexpr int32_t kFbChunk = (kMaxCnt > 4) ? 1 : 4;
  for (int32_t sb = 0; sb < 4; sb += kFbChunk) {
    if (nb > 0) stage_x(0, 0);
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    float ag0_s[kFbChunk][kMaxCnt]{}, au0_s[kFbChunk][kMaxCnt]{}, ag1_s[kFbChunk][kMaxCnt]{}, au1_s[kFbChunk][kMaxCnt]{};
    for (int32_t b = 0; b < nb; ++b) {
      const int32_t cur = b & 1;
      if (b + 1 < nb) stage_x(cur ^ 1, b + 1);
#pragma unroll
      for (int32_t cs = 0; cs < kFbChunk; ++cs) {
        const int32_t step = sb + cs;
        const int32_t rg = static_cast<int32_t>(blockIdx.x) * 32 + step * 8 + wave;
        if (rg * 2 >= logical_inter) continue;
        const uint8_t* blk = exp_ptr +
                             (static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(b)) *
                                 vellum_moe_soa::kIq3SSoaGrp432Bytes;
        const uint2 qs4 = reinterpret_cast<const uint2*>(blk)[lane];
        const uint32_t sg4 = reinterpret_cast<const uint32_t*>(blk + 256u)[lane];
        const uint32_t qh4 = reinterpret_cast<const uint32_t*>(blk + 384u)[ib];
        const uint32_t sc4 = reinterpret_cast<const uint32_t*>(blk + 416u)[ib >> 1];
        const uint2 d4 = d_base[static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(b)];

        fp16_vec2_t wg0[4], wu0[4], wg1[4], wu1[4];
        const float dbg0 = opt_iq3s_decode_sr_lds(s_cb3_f16, odd_ib, qh_sh1, qh_sh2, qs4.x & 0xFFFFu, sg4 & 0xFFu, qh4 & 0xFFu, sc4 & 0xFFu, d4.x & 0xFFFFu, wg0);
        const float dbu0 = opt_iq3s_decode_sr_lds(s_cb3_f16, odd_ib, qh_sh1, qh_sh2, qs4.x >> 16u, (sg4 >> 8u) & 0xFFu, (qh4 >> 8u) & 0xFFu, (sc4 >> 8u) & 0xFFu, d4.x >> 16u, wu0);
        const float dbg1 = opt_iq3s_decode_sr_lds(s_cb3_f16, odd_ib, qh_sh1, qh_sh2, qs4.y & 0xFFFFu, (sg4 >> 16u) & 0xFFu, (qh4 >> 16u) & 0xFFu, (sc4 >> 16u) & 0xFFu, d4.y & 0xFFFFu, wg1);
        const float dbu1 = opt_iq3s_decode_sr_lds(s_cb3_f16, odd_ib, qh_sh1, qh_sh2, qs4.y >> 16u, sg4 >> 24u, qh4 >> 24u, sc4 >> 24u, d4.y >> 16u, wu1);

      if constexpr (kMaxCnt > 4) {
#pragma unroll
        for (int32_t t = 0; t < kMaxCnt; ++t) {
          if (t < lim) {
            const uint4 xp4 = s_x.buf[cur][t][lane];
            ag0_s[cs][t] = fmaf(dbg0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg0, xp4), ag0_s[cs][t]);
            au0_s[cs][t] = fmaf(dbu0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu0, xp4), au0_s[cs][t]);
            ag1_s[cs][t] = fmaf(dbg1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg1, xp4), ag1_s[cs][t]);
            au1_s[cs][t] = fmaf(dbu1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu1, xp4), au1_s[cs][t]);
          }
        }
      } else {
        for (int32_t t = 0; t < lim; ++t) {
          const uint4 xp4 = s_x.buf[cur][t][lane];
          ag0_s[cs][t] = fmaf(dbg0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg0, xp4), ag0_s[cs][t]);
          au0_s[cs][t] = fmaf(dbu0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu0, xp4), au0_s[cs][t]);
          ag1_s[cs][t] = fmaf(dbg1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg1, xp4), ag1_s[cs][t]);
          au1_s[cs][t] = fmaf(dbu1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu1, xp4), au1_s[cs][t]);
        }
      }
      }
      if (b + 1 < nb) hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }

    for (int32_t cs = 0; cs < kFbChunk; ++cs) {
      const int32_t step = sb + cs;
      const int32_t rg = static_cast<int32_t>(blockIdx.x) * 32 + step * 8 + wave;
      const int32_t r0 = rg * 2;
      if (r0 >= logical_inter) continue;
      for (int32_t t = 0; t < lim; ++t) {
        opt_wave32_reduce_sum4(ag0_s[cs][t], au0_s[cs][t], ag1_s[cs][t], au1_s[cs][t]);
        if (lane == 0) {
          const size_t base = static_cast<size_t>(s_slot[t]) * static_cast<size_t>(logical_inter) +
                              static_cast<size_t>(r0);
          mid_out[base] = hip_gemm_moe::situ_f32(ag0_s[cs][t], au0_s[cs][t], situ_beta, situ_lb);
          mid_out[base + 1u] = hip_gemm_moe::situ_f32(ag1_s[cs][t], au1_s[cs][t], situ_beta, situ_lb);
        }
      }
    }
    if (sb + kFbChunk < 4) hip_gemm_moe::hip_kernels::lds_wg_barrier();
  }
}

template <int32_t kMaxCnt>
__global__ void __launch_bounds__(256) k_vellum_moe_w13_iq2s_soa_fdot2_opt(
    const uint8_t* __restrict__ gu_soa_base,
    size_t gu_expert_stride,
    const float* __restrict__ X,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_token,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    float* __restrict__ mid_out,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb) {
  static_assert(kMaxCnt == 1 || kMaxCnt == 4 || kMaxCnt == 8, "kMaxCnt must be 1, 4, or 8");
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = tk.count;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t lim = (cnt < kMaxCnt) ? cnt : kMaxCnt;
  const int32_t nb = D >> 8;
  const int32_t ib = lane >> 2;
  const int32_t l = lane & 3;
  const uint32_t qh_shift = static_cast<uint32_t>(8 - 2 * l);
  const bool hi_sc = (l >= 2);
  const uint8_t* exp_ptr = gu_soa_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const uint2* d_base = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(2 * logical_inter) * static_cast<size_t>(nb) *
                    vellum_moe_soa::kIq2SW13SoaBlk80Bytes);

  // 16 KiB codebook + up to 27*512B = 13.5 KiB all-in-LDS staging (<= 32 KiB -> 2 WGs/WGP!).
  alignas(16) __shared__ uint4 s_cb[1024];
  __shared__ union {
    alignas(16) uint4 all[27][32];
    alignas(16) uint4 buf[2][kMaxCnt][32];
  } s_x;

#pragma unroll
  for (int32_t i = tid; i < 1024; i += 256) {
    s_cb[i] = inkwell_moe_soa::hip_kernels::dev_u64_bytes_to_fp16x8(iq2s_cb[i]);
  }

  const bool all_in_lds = (lim <= 4) && (lim * nb <= 27);
  if (all_in_lds) {
    for (int32_t tb = wave; tb < lim * nb; tb += 8) {
      const int32_t t = tb / nb;
      const int32_t b = tb - t * nb;
      const int32_t mt = bucket_token[tk.bucket_start + t];
      const float* xb = X + static_cast<size_t>(mt) * static_cast<size_t>(D) +
                        static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);
      s_x.all[tb][lane] = inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(
          *reinterpret_cast<const float4*>(xb), *reinterpret_cast<const float4*>(xb + 4));
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

#pragma unroll 1
    for (int32_t step = 0; step < 4; ++step) {
      const int32_t rg = static_cast<int32_t>(blockIdx.x) * 32 + step * 8 + wave;
      const int32_t r0 = rg * 2;
      if (r0 >= logical_inter) continue;
      const uint8_t* grp_ptr =
          exp_ptr + static_cast<size_t>(rg) * static_cast<size_t>(nb) * vellum_moe_soa::kIq2SW13SoaGrp320Bytes;
      const uint2* d_ptr = d_base + static_cast<size_t>(rg) * static_cast<size_t>(nb);

      auto run_all = [&](auto cap_tag) __attribute__((always_inline)) {
        constexpr int32_t kCap = decltype(cap_tag)::value;
        float ag0[kCap]{}, au0[kCap]{}, ag1[kCap]{}, au1[kCap]{};
        if (nb > 0) {
          uint2 qsg4 = reinterpret_cast<const uint2*>(grp_ptr)[lane];
          uint2 meta4 = reinterpret_cast<const uint2*>(grp_ptr + 256u)[ib];
          uint2 d4 = d_ptr[0];
#pragma unroll 1
          for (int32_t b = 0; b < nb; ++b) {
            uint2 qsg4_n = make_uint2(0u, 0u), meta4_n = make_uint2(0u, 0u), d4_n = make_uint2(0u, 0u);
            if (b + 1 < nb) {
              const uint8_t* blk_n =
                  grp_ptr + static_cast<size_t>(b + 1) * vellum_moe_soa::kIq2SW13SoaGrp320Bytes;
              qsg4_n = reinterpret_cast<const uint2*>(blk_n)[lane];
              meta4_n = reinterpret_cast<const uint2*>(blk_n + 256u)[ib];
              d4_n = d_ptr[b + 1];
            }

            fp16_vec2_t wg0[4], wu0[4], wg1[4], wu1[4];
            const float dbg0 = opt_iq2s_decode_sr_lds(s_cb, qh_shift, hi_sc, qsg4.x & 0xFFFFu, meta4.x & 0xFFFFu, d4.x & 0xFFFFu, wg0);
            const float dbu0 = opt_iq2s_decode_sr_lds(s_cb, qh_shift, hi_sc, qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, wu0);
            const float dbg1 = opt_iq2s_decode_sr_lds(s_cb, qh_shift, hi_sc, qsg4.y & 0xFFFFu, meta4.y & 0xFFFFu, d4.y & 0xFFFFu, wg1);
            const float dbu1 = opt_iq2s_decode_sr_lds(s_cb, qh_shift, hi_sc, qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, wu1);

#pragma unroll
            for (int32_t t = 0; t < kCap; ++t) {
              if (t < lim) {
                const uint4 xp4 = s_x.all[t * nb + b][lane];
                ag0[t] = fmaf(dbg0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg0, xp4), ag0[t]);
                au0[t] = fmaf(dbu0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu0, xp4), au0[t]);
                ag1[t] = fmaf(dbg1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg1, xp4), ag1[t]);
                au1[t] = fmaf(dbu1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu1, xp4), au1[t]);
              }
            }
            qsg4 = qsg4_n; meta4 = meta4_n; d4 = d4_n;
          }
        }
#pragma unroll
        for (int32_t t = 0; t < kCap; ++t) {
          if (t < lim) {
            opt_wave32_reduce_sum4(ag0[t], au0[t], ag1[t], au1[t]);
            if (lane == 0) {
              const size_t base = static_cast<size_t>(bucket_slot[tk.bucket_start + t]) *
                                      static_cast<size_t>(logical_inter) +
                                  static_cast<size_t>(r0);
              mid_out[base] = hip_gemm_moe::situ_f32(ag0[t], au0[t], situ_beta, situ_lb);
              mid_out[base + 1u] = hip_gemm_moe::situ_f32(ag1[t], au1[t], situ_beta, situ_lb);
            }
          }
        }
      };

      if (lim == 1) {
        run_all(std::integral_constant<int32_t, 1>{});
      } else {
        run_all(std::integral_constant<int32_t, 4>{});
      }
    }
    return;
  }

  auto stage_x = [&](int32_t buf, int32_t b) __attribute__((always_inline)) {
    for (int32_t t = wave; t < lim; t += 8) {
      const int32_t mt = bucket_token[tk.bucket_start + t];
      const float* xb = X + static_cast<size_t>(mt) * static_cast<size_t>(D) +
                        static_cast<size_t>(b) * 256u + static_cast<size_t>(lane * 8);
      s_x.buf[buf][t][lane] = inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(
          *reinterpret_cast<const float4*>(xb), *reinterpret_cast<const float4*>(xb + 4));
    }
  };
  constexpr int32_t kFbChunk = (kMaxCnt > 4) ? 1 : 4;
  for (int32_t sb = 0; sb < 4; sb += kFbChunk) {
    if (nb > 0) stage_x(0, 0);
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    float ag0_s[kFbChunk][kMaxCnt]{}, au0_s[kFbChunk][kMaxCnt]{}, ag1_s[kFbChunk][kMaxCnt]{}, au1_s[kFbChunk][kMaxCnt]{};
    for (int32_t b = 0; b < nb; ++b) {
      const int32_t cur = b & 1;
      if (b + 1 < nb) stage_x(cur ^ 1, b + 1);
#pragma unroll
      for (int32_t cs = 0; cs < kFbChunk; ++cs) {
        const int32_t step = sb + cs;
        const int32_t rg = static_cast<int32_t>(blockIdx.x) * 32 + step * 8 + wave;
        if (rg * 2 >= logical_inter) continue;
        const uint8_t* blk = exp_ptr +
                             (static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(b)) *
                                 vellum_moe_soa::kIq2SW13SoaGrp320Bytes;
        const uint2 qsg4 = reinterpret_cast<const uint2*>(blk)[lane];
        const uint2 meta4 = reinterpret_cast<const uint2*>(blk + 256u)[ib];
        const uint2 d4 = d_base[static_cast<size_t>(rg) * static_cast<size_t>(nb) + static_cast<size_t>(b)];

        fp16_vec2_t wg0[4], wu0[4], wg1[4], wu1[4];
        const float dbg0 = opt_iq2s_decode_sr_lds(s_cb, qh_shift, hi_sc, qsg4.x & 0xFFFFu, meta4.x & 0xFFFFu, d4.x & 0xFFFFu, wg0);
        const float dbu0 = opt_iq2s_decode_sr_lds(s_cb, qh_shift, hi_sc, qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, wu0);
        const float dbg1 = opt_iq2s_decode_sr_lds(s_cb, qh_shift, hi_sc, qsg4.y & 0xFFFFu, meta4.y & 0xFFFFu, d4.y & 0xFFFFu, wg1);
        const float dbu1 = opt_iq2s_decode_sr_lds(s_cb, qh_shift, hi_sc, qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, wu1);

#pragma unroll
        for (int32_t t = 0; t < kMaxCnt; ++t) {
          if (t < lim) {
            const uint4 xp4 = s_x.buf[cur][t][lane];
            ag0_s[cs][t] = fmaf(dbg0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg0, xp4), ag0_s[cs][t]);
            au0_s[cs][t] = fmaf(dbu0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu0, xp4), au0_s[cs][t]);
            ag1_s[cs][t] = fmaf(dbg1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wg1, xp4), ag1_s[cs][t]);
            au1_s[cs][t] = fmaf(dbu1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wu1, xp4), au1_s[cs][t]);
          }
        }
      }
      if (b + 1 < nb) hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }

    for (int32_t cs = 0; cs < kFbChunk; ++cs) {
      const int32_t step = sb + cs;
      const int32_t rg = static_cast<int32_t>(blockIdx.x) * 32 + step * 8 + wave;
      const int32_t r0 = rg * 2;
      if (r0 >= logical_inter) continue;
      for (int32_t t = 0; t < lim; ++t) {
        opt_wave32_reduce_sum4(ag0_s[cs][t], au0_s[cs][t], ag1_s[cs][t], au1_s[cs][t]);
        if (lane == 0) {
          const size_t base = static_cast<size_t>(bucket_slot[tk.bucket_start + t]) *
                                  static_cast<size_t>(logical_inter) +
                              static_cast<size_t>(r0);
          mid_out[base] = hip_gemm_moe::situ_f32(ag0_s[cs][t], au0_s[cs][t], situ_beta, situ_lb);
          mid_out[base + 1u] = hip_gemm_moe::situ_f32(ag1_s[cs][t], au1_s[cs][t], situ_beta, situ_lb);
        }
      }
    }
    if (sb + kFbChunk < 4) hip_gemm_moe::hip_kernels::lds_wg_barrier();
  }
}

template <int32_t kMaxCnt>
__global__ void __launch_bounds__(256, 3) k_vellum_moe_w2_iq3s_soa_fdot2_opt(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const float* __restrict__ mid_in,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint32_t* __restrict__ iq3s_cb,
    float* __restrict__ slot_out,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  static_assert(kMaxCnt == 1 || kMaxCnt == 4 || kMaxCnt == 8, "kMaxCnt must be 1, 4, or 8");
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = tk.count;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t lim = (cnt < kMaxCnt) ? cnt : kMaxCnt;
  const int32_t nb_stored = stored_dn_inter >> 8;
  const int32_t nb_logic = (logical_inter + 255) >> 8;
  const int32_t ib = lane >> 2;
  const int32_t l = lane & 3;
  const uint32_t qh_sh1 = static_cast<uint32_t>(8 - 2 * l);
  const uint32_t qh_sh2 = static_cast<uint32_t>(7 - 2 * l);
  const bool odd_ib = ((ib & 1) != 0);
  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const uint2* d_base = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) *
                    vellum_moe_soa::kIq3SSoaBlk108Bytes);

  auto load_mid_u4 = [&](const float* mt, int32_t blk) __attribute__((always_inline)) -> uint4 {
    const int32_t col = (blk << 8) + (lane << 3);
    float4 x0, x1;
    if (col + 8 <= logical_inter) {
      x0 = *reinterpret_cast<const float4*>(mt + col);
      x1 = *reinterpret_cast<const float4*>(mt + col + 4);
    } else {
      float tmp[8];
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) tmp[j] = (col + j < logical_inter) ? mt[col + j] : 0.0f;
      x0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
      x1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
    }
    return inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(x0, x1);
  };

  // 4 KiB codebook + up to 32*512B = 16 KiB mid_in staging (20 KiB total <= 21.8 KiB -> 3 WGs/WGP!).
  alignas(16) __shared__ uint2 s_cb3_f16[512];
  __shared__ union {
    alignas(16) uint4 all[32][32];
    alignas(16) uint4 buf[2][kMaxCnt][32];
  } s_mid;
  __shared__ int32_t s_slot[kMaxCnt];

#pragma unroll
  for (int32_t i = tid; i < 512; i += 256) {
    s_cb3_f16[i] = vellum_moe_soa::hip_kernels::dev_u32_bytes_to_fp16x4(iq3s_cb[i]);
  }
  if (tid < lim) {
    s_slot[tid] = bucket_slot[tk.bucket_start + tid];
  }

  const bool all_in_lds = (lim * nb_logic <= 32);
  if (all_in_lds) {
    for (int32_t tb = wave; tb < lim * nb_logic; tb += 8) {
      const int32_t t = tb / nb_logic;
      const int32_t b = tb - t * nb_logic;
      const float* mt = mid_in + static_cast<size_t>(bucket_slot[tk.bucket_start + t]) *
                                     static_cast<size_t>(logical_inter);
      s_mid.all[tb][lane] = load_mid_u4(mt, b);
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    // 128 output rows/WG (8 waves * 4 steps * 4 rows = 128 rows), ZERO inner barriers!
#pragma unroll 1
    for (int32_t step = 0; step < 4; ++step) {
      const int32_t rg = static_cast<int32_t>(blockIdx.x) * 32 + step * 8 + wave;
      const int32_t r0 = rg * 4;
      if (r0 >= D) continue;
      const uint8_t* grp_ptr =
          exp_ptr + static_cast<size_t>(rg) * static_cast<size_t>(nb_stored) * vellum_moe_soa::kIq3SSoaGrp432Bytes;
      const uint2* d_ptr = d_base + static_cast<size_t>(rg) * static_cast<size_t>(nb_stored);

      auto run_all = [&](auto cap_tag) __attribute__((always_inline)) {
        constexpr int32_t kCap = decltype(cap_tag)::value;
        float a0[kCap]{}, a1[kCap]{}, a2[kCap]{}, a3[kCap]{};
        for (int32_t b = 0; b < nb_logic; ++b) {
          const uint8_t* blk = grp_ptr + static_cast<size_t>(b) * vellum_moe_soa::kIq3SSoaGrp432Bytes;
          const uint2 qs4 = reinterpret_cast<const uint2*>(blk)[lane];
          const uint32_t sg4 = reinterpret_cast<const uint32_t*>(blk + 256u)[lane];
          const uint32_t qh4 = reinterpret_cast<const uint32_t*>(blk + 384u)[ib];
          const uint32_t sc4 = reinterpret_cast<const uint32_t*>(blk + 416u)[ib >> 1];
          const uint2 d4 = d_ptr[b];

          fp16_vec2_t wd0[4], wd1[4], wd2[4], wd3[4];
          const float db0 = opt_iq3s_decode_sr_lds(s_cb3_f16, odd_ib, qh_sh1, qh_sh2, qs4.x & 0xFFFFu, sg4 & 0xFFu, qh4 & 0xFFu, sc4 & 0xFFu, d4.x & 0xFFFFu, wd0);
          const float db1 = opt_iq3s_decode_sr_lds(s_cb3_f16, odd_ib, qh_sh1, qh_sh2, qs4.x >> 16u, (sg4 >> 8u) & 0xFFu, (qh4 >> 8u) & 0xFFu, (sc4 >> 8u) & 0xFFu, d4.x >> 16u, wd1);
          const float db2 = opt_iq3s_decode_sr_lds(s_cb3_f16, odd_ib, qh_sh1, qh_sh2, qs4.y & 0xFFFFu, (sg4 >> 16u) & 0xFFu, (qh4 >> 16u) & 0xFFu, (sc4 >> 16u) & 0xFFu, d4.y & 0xFFFFu, wd2);
          const float db3 = opt_iq3s_decode_sr_lds(s_cb3_f16, odd_ib, qh_sh1, qh_sh2, qs4.y >> 16u, sg4 >> 24u, qh4 >> 24u, sc4 >> 24u, d4.y >> 16u, wd3);

#pragma unroll
          for (int32_t t = 0; t < kCap; ++t) {
            if (t < lim) {
              const uint4 xp4 = s_mid.all[t * nb_logic + b][lane];
              a0[t] = fmaf(db0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd0, xp4), a0[t]);
              a1[t] = fmaf(db1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd1, xp4), a1[t]);
              a2[t] = fmaf(db2, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd2, xp4), a2[t]);
              a3[t] = fmaf(db3, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd3, xp4), a3[t]);
            }
          }
        }
#pragma unroll
        for (int32_t t = 0; t < kCap; ++t) {
          if (t < lim) {
            opt_wave32_reduce_sum4(a0[t], a1[t], a2[t], a3[t]);
            if (lane == 0) {
              const size_t dst = static_cast<size_t>(s_slot[t]) * static_cast<size_t>(D) + static_cast<size_t>(r0);
              slot_out[dst + 0u] = a0[t];
              slot_out[dst + 1u] = a1[t];
              slot_out[dst + 2u] = a2[t];
              slot_out[dst + 3u] = a3[t];
            }
          }
        }
      };

      if (lim == 1) {
        run_all(std::integral_constant<int32_t, 1>{});
      } else if (lim <= 4) {
        run_all(std::integral_constant<int32_t, 4>{});
      } else {
        run_all(std::integral_constant<int32_t, kMaxCnt>{});
      }
    }
    return;
  }

  auto stage_mid = [&](int32_t buf, int32_t b) __attribute__((always_inline)) {
    for (int32_t t = wave; t < lim; t += 8) {
      const float* mt = mid_in + static_cast<size_t>(bucket_slot[tk.bucket_start + t]) *
                                     static_cast<size_t>(logical_inter);
      s_mid.buf[buf][t][lane] = load_mid_u4(mt, b);
    }
  };
  constexpr int32_t kFbChunk = (kMaxCnt > 4) ? 1 : 4;
  for (int32_t sb = 0; sb < 4; sb += kFbChunk) {
    if (nb_logic > 0) stage_mid(0, 0);
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    float a0_s[kFbChunk][kMaxCnt]{}, a1_s[kFbChunk][kMaxCnt]{}, a2_s[kFbChunk][kMaxCnt]{}, a3_s[kFbChunk][kMaxCnt]{};
    for (int32_t b = 0; b < nb_logic; ++b) {
      const int32_t cur = b & 1;
      if (b + 1 < nb_logic) stage_mid(cur ^ 1, b + 1);
#pragma unroll
      for (int32_t cs = 0; cs < kFbChunk; ++cs) {
        const int32_t step = sb + cs;
        const int32_t rg = static_cast<int32_t>(blockIdx.x) * 32 + step * 8 + wave;
        if (rg * 4 >= D) continue;
        const uint8_t* blk = exp_ptr +
                             (static_cast<size_t>(rg) * static_cast<size_t>(nb_stored) + static_cast<size_t>(b)) *
                                 vellum_moe_soa::kIq3SSoaGrp432Bytes;
        const uint2 qs4 = reinterpret_cast<const uint2*>(blk)[lane];
        const uint32_t sg4 = reinterpret_cast<const uint32_t*>(blk + 256u)[lane];
        const uint32_t qh4 = reinterpret_cast<const uint32_t*>(blk + 384u)[ib];
        const uint32_t sc4 = reinterpret_cast<const uint32_t*>(blk + 416u)[ib >> 1];
        const uint2 d4 = d_base[static_cast<size_t>(rg) * static_cast<size_t>(nb_stored) + static_cast<size_t>(b)];

        fp16_vec2_t wd0[4], wd1[4], wd2[4], wd3[4];
        const float db0 = opt_iq3s_decode_sr_lds(s_cb3_f16, odd_ib, qh_sh1, qh_sh2, qs4.x & 0xFFFFu, sg4 & 0xFFu, qh4 & 0xFFu, sc4 & 0xFFu, d4.x & 0xFFFFu, wd0);
        const float db1 = opt_iq3s_decode_sr_lds(s_cb3_f16, odd_ib, qh_sh1, qh_sh2, qs4.x >> 16u, (sg4 >> 8u) & 0xFFu, (qh4 >> 8u) & 0xFFu, (sc4 >> 8u) & 0xFFu, d4.x >> 16u, wd1);
        const float db2 = opt_iq3s_decode_sr_lds(s_cb3_f16, odd_ib, qh_sh1, qh_sh2, qs4.y & 0xFFFFu, (sg4 >> 16u) & 0xFFu, (qh4 >> 16u) & 0xFFu, (sc4 >> 16u) & 0xFFu, d4.y & 0xFFFFu, wd2);
        const float db3 = opt_iq3s_decode_sr_lds(s_cb3_f16, odd_ib, qh_sh1, qh_sh2, qs4.y >> 16u, sg4 >> 24u, qh4 >> 24u, sc4 >> 24u, d4.y >> 16u, wd3);

      if constexpr (kMaxCnt > 4) {
#pragma unroll
        for (int32_t t = 0; t < kMaxCnt; ++t) {
          if (t < lim) {
            const uint4 xp4 = s_mid.buf[cur][t][lane];
            a0_s[cs][t] = fmaf(db0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd0, xp4), a0_s[cs][t]);
            a1_s[cs][t] = fmaf(db1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd1, xp4), a1_s[cs][t]);
            a2_s[cs][t] = fmaf(db2, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd2, xp4), a2_s[cs][t]);
            a3_s[cs][t] = fmaf(db3, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd3, xp4), a3_s[cs][t]);
          }
        }
      } else {
        for (int32_t t = 0; t < lim; ++t) {
          const uint4 xp4 = s_mid.buf[cur][t][lane];
          a0_s[cs][t] = fmaf(db0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd0, xp4), a0_s[cs][t]);
          a1_s[cs][t] = fmaf(db1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd1, xp4), a1_s[cs][t]);
          a2_s[cs][t] = fmaf(db2, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd2, xp4), a2_s[cs][t]);
          a3_s[cs][t] = fmaf(db3, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd3, xp4), a3_s[cs][t]);
        }
      }
      }
      if (b + 1 < nb_logic) hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }

    for (int32_t cs = 0; cs < kFbChunk; ++cs) {
      const int32_t step = sb + cs;
      const int32_t rg = static_cast<int32_t>(blockIdx.x) * 32 + step * 8 + wave;
      const int32_t r0 = rg * 4;
      if (r0 >= D) continue;
      for (int32_t t = 0; t < lim; ++t) {
        opt_wave32_reduce_sum4(a0_s[cs][t], a1_s[cs][t], a2_s[cs][t], a3_s[cs][t]);
        if (lane == 0) {
          const size_t dst = static_cast<size_t>(s_slot[t]) * static_cast<size_t>(D) + static_cast<size_t>(r0);
          slot_out[dst + 0u] = a0_s[cs][t];
          slot_out[dst + 1u] = a1_s[cs][t];
          slot_out[dst + 2u] = a2_s[cs][t];
          slot_out[dst + 3u] = a3_s[cs][t];
        }
      }
    }
    if (sb + kFbChunk < 4) hip_gemm_moe::hip_kernels::lds_wg_barrier();
  }
}

template <int32_t kMaxCnt>
__global__ void __launch_bounds__(256) k_vellum_moe_w2_iq2s_soa_fdot2_opt(
    const uint8_t* __restrict__ dn_soa_base,
    size_t dn_expert_stride,
    const float* __restrict__ mid_in,
    const hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    float* __restrict__ slot_out,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  static_assert(kMaxCnt == 1 || kMaxCnt == 4 || kMaxCnt == 8, "kMaxCnt must be 1, 4, or 8");
  const hip_gemm_moe::ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = tk.count;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t lim = (cnt < kMaxCnt) ? cnt : kMaxCnt;
  const int32_t nb_stored = stored_dn_inter >> 8;
  const int32_t nb_logic = (logical_inter + 255) >> 8;
  const int32_t ib = lane >> 2;
  const int32_t l = lane & 3;
  const uint32_t qh_shift = static_cast<uint32_t>(8 - 2 * l);
  const bool hi_sc = (l >= 2);
  const uint8_t* exp_ptr = dn_soa_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const uint2* d_base = reinterpret_cast<const uint2*>(
      exp_ptr + static_cast<size_t>(D) * static_cast<size_t>(nb_stored) *
                    vellum_moe_soa::kIq2SW13SoaBlk80Bytes);

  auto load_mid_u4 = [&](const float* mt, int32_t blk) __attribute__((always_inline)) -> uint4 {
    const int32_t col = (blk << 8) + (lane << 3);
    float4 x0, x1;
    if (col + 8 <= logical_inter) {
      x0 = *reinterpret_cast<const float4*>(mt + col);
      x1 = *reinterpret_cast<const float4*>(mt + col + 4);
    } else {
      float tmp[8];
#pragma unroll
      for (int32_t j = 0; j < 8; ++j) tmp[j] = (col + j < logical_inter) ? mt[col + j] : 0.0f;
      x0 = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
      x1 = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
    }
    return inkwell_moe_soa::hip_kernels::dev_pack_f4x2_seq_to_u4(x0, x1);
  };

  // 16 KiB codebook + 32*512B = 16 KiB mid_in staging = 32,768 B exact (2 full WGs/WGP!).
  // Covers ALL lim <= 8 @ inter=1024 (nb_logic=4) with zero inner barriers & 2-deep weight prefetch.
  alignas(16) __shared__ uint4 s_cb[1024];
  __shared__ union {
    alignas(16) uint4 all[32][32];
    alignas(16) uint4 buf[2][kMaxCnt][32];
  } s_mid;

#pragma unroll
  for (int32_t i = tid; i < 1024; i += 256) {
    s_cb[i] = inkwell_moe_soa::hip_kernels::dev_u64_bytes_to_fp16x8(iq2s_cb[i]);
  }

  const bool all_in_lds = (lim * nb_logic <= 32);
  if (all_in_lds) {
    for (int32_t tb = wave; tb < lim * nb_logic; tb += 8) {
      const int32_t t = tb / nb_logic;
      const int32_t b = tb - t * nb_logic;
      const float* mt = mid_in + static_cast<size_t>(bucket_slot[tk.bucket_start + t]) *
                                     static_cast<size_t>(logical_inter);
      s_mid.all[tb][lane] = load_mid_u4(mt, b);
    }
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    // 128 rows/WG, ZERO inner barriers for ALL lim <= 8 @ inter=1024 + 2-deep weight prefetch!
#pragma unroll 1
    for (int32_t step = 0; step < 4; ++step) {
      const int32_t rg = static_cast<int32_t>(blockIdx.x) * 32 + step * 8 + wave;
      const int32_t r0 = rg * 4;
      if (r0 >= D) continue;
      const uint8_t* grp_ptr =
          exp_ptr + static_cast<size_t>(rg) * static_cast<size_t>(nb_stored) * vellum_moe_soa::kIq2SW13SoaGrp320Bytes;
      const uint2* d_ptr = d_base + static_cast<size_t>(rg) * static_cast<size_t>(nb_stored);

      auto run_all = [&](auto cap_tag) __attribute__((always_inline)) {
        constexpr int32_t kCap = decltype(cap_tag)::value;
        float a0[kCap]{}, a1[kCap]{}, a2[kCap]{}, a3[kCap]{};
        if (nb_logic > 0) {
          uint2 qsg4 = reinterpret_cast<const uint2*>(grp_ptr)[lane];
          uint2 meta4 = reinterpret_cast<const uint2*>(grp_ptr + 256u)[ib];
          uint2 d4 = d_ptr[0];
#pragma unroll 1
          for (int32_t b = 0; b < nb_logic; ++b) {
            uint2 qsg4_n = make_uint2(0u, 0u), meta4_n = make_uint2(0u, 0u), d4_n = make_uint2(0u, 0u);
            if (b + 1 < nb_logic) {
              const uint8_t* blk_n =
                  grp_ptr + static_cast<size_t>(b + 1) * vellum_moe_soa::kIq2SW13SoaGrp320Bytes;
              qsg4_n = reinterpret_cast<const uint2*>(blk_n)[lane];
              meta4_n = reinterpret_cast<const uint2*>(blk_n + 256u)[ib];
              d4_n = d_ptr[b + 1];
            }

            fp16_vec2_t wd0[4], wd1[4], wd2[4], wd3[4];
            const float db0 = opt_iq2s_decode_sr_lds(s_cb, qh_shift, hi_sc, qsg4.x & 0xFFFFu, meta4.x & 0xFFFFu, d4.x & 0xFFFFu, wd0);
            const float db1 = opt_iq2s_decode_sr_lds(s_cb, qh_shift, hi_sc, qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, wd1);
            const float db2 = opt_iq2s_decode_sr_lds(s_cb, qh_shift, hi_sc, qsg4.y & 0xFFFFu, meta4.y & 0xFFFFu, d4.y & 0xFFFFu, wd2);
            const float db3 = opt_iq2s_decode_sr_lds(s_cb, qh_shift, hi_sc, qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, wd3);

#pragma unroll
            for (int32_t t = 0; t < kCap; ++t) {
              if (t < lim) {
                const uint4 xp4 = s_mid.all[t * nb_logic + b][lane];
                a0[t] = fmaf(db0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd0, xp4), a0[t]);
                a1[t] = fmaf(db1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd1, xp4), a1[t]);
                a2[t] = fmaf(db2, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd2, xp4), a2[t]);
                a3[t] = fmaf(db3, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd3, xp4), a3[t]);
              }
            }
            qsg4 = qsg4_n; meta4 = meta4_n; d4 = d4_n;
          }
        }
#pragma unroll
        for (int32_t t = 0; t < kCap; ++t) {
          if (t < lim) {
            opt_wave32_reduce_sum4(a0[t], a1[t], a2[t], a3[t]);
            if (lane == 0) {
              const size_t dst = static_cast<size_t>(bucket_slot[tk.bucket_start + t]) *
                                     static_cast<size_t>(D) +
                                 static_cast<size_t>(r0);
              slot_out[dst + 0u] = a0[t];
              slot_out[dst + 1u] = a1[t];
              slot_out[dst + 2u] = a2[t];
              slot_out[dst + 3u] = a3[t];
            }
          }
        }
      };

      if (lim == 1) {
        run_all(std::integral_constant<int32_t, 1>{});
      } else if (lim <= 4) {
        run_all(std::integral_constant<int32_t, 4>{});
      } else {
        run_all(std::integral_constant<int32_t, kMaxCnt>{});
      }
    }
    return;
  }

  auto stage_mid = [&](int32_t buf, int32_t b) __attribute__((always_inline)) {
    for (int32_t t = wave; t < lim; t += 8) {
      const float* mt = mid_in + static_cast<size_t>(bucket_slot[tk.bucket_start + t]) *
                                     static_cast<size_t>(logical_inter);
      s_mid.buf[buf][t][lane] = load_mid_u4(mt, b);
    }
  };
  constexpr int32_t kFbChunk = (kMaxCnt > 4) ? 1 : 4;
  for (int32_t sb = 0; sb < 4; sb += kFbChunk) {
    if (nb_logic > 0) stage_mid(0, 0);
    hip_gemm_moe::hip_kernels::lds_wg_barrier();

    float a0_s[kFbChunk][kMaxCnt]{}, a1_s[kFbChunk][kMaxCnt]{}, a2_s[kFbChunk][kMaxCnt]{}, a3_s[kFbChunk][kMaxCnt]{};
    for (int32_t b = 0; b < nb_logic; ++b) {
      const int32_t cur = b & 1;
      if (b + 1 < nb_logic) stage_mid(cur ^ 1, b + 1);
#pragma unroll
      for (int32_t cs = 0; cs < kFbChunk; ++cs) {
        const int32_t step = sb + cs;
        const int32_t rg = static_cast<int32_t>(blockIdx.x) * 32 + step * 8 + wave;
        if (rg * 4 >= D) continue;
        const uint8_t* blk = exp_ptr +
                             (static_cast<size_t>(rg) * static_cast<size_t>(nb_stored) + static_cast<size_t>(b)) *
                                 vellum_moe_soa::kIq2SW13SoaGrp320Bytes;
        const uint2 qsg4 = reinterpret_cast<const uint2*>(blk)[lane];
        const uint2 meta4 = reinterpret_cast<const uint2*>(blk + 256u)[ib];
        const uint2 d4 = d_base[static_cast<size_t>(rg) * static_cast<size_t>(nb_stored) + static_cast<size_t>(b)];

        fp16_vec2_t wd0[4], wd1[4], wd2[4], wd3[4];
        const float db0 = opt_iq2s_decode_sr_lds(s_cb, qh_shift, hi_sc, qsg4.x & 0xFFFFu, meta4.x & 0xFFFFu, d4.x & 0xFFFFu, wd0);
        const float db1 = opt_iq2s_decode_sr_lds(s_cb, qh_shift, hi_sc, qsg4.x >> 16u, meta4.x >> 16u, d4.x >> 16u, wd1);
        const float db2 = opt_iq2s_decode_sr_lds(s_cb, qh_shift, hi_sc, qsg4.y & 0xFFFFu, meta4.y & 0xFFFFu, d4.y & 0xFFFFu, wd2);
        const float db3 = opt_iq2s_decode_sr_lds(s_cb, qh_shift, hi_sc, qsg4.y >> 16u, meta4.y >> 16u, d4.y >> 16u, wd3);

#pragma unroll
        for (int32_t t = 0; t < kMaxCnt; ++t) {
          if (t < lim) {
            const uint4 xp4 = s_mid.buf[cur][t][lane];
            a0_s[cs][t] = fmaf(db0, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd0, xp4), a0_s[cs][t]);
            a1_s[cs][t] = fmaf(db1, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd1, xp4), a1_s[cs][t]);
            a2_s[cs][t] = fmaf(db2, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd2, xp4), a2_s[cs][t]);
            a3_s[cs][t] = fmaf(db3, inkwell_moe_soa::hip_kernels::dev_dot_fp16x8_u4_fdot2(wd3, xp4), a3_s[cs][t]);
          }
        }
      }
      if (b + 1 < nb_logic) hip_gemm_moe::hip_kernels::lds_wg_barrier();
    }

    for (int32_t cs = 0; cs < kFbChunk; ++cs) {
      const int32_t step = sb + cs;
      const int32_t rg = static_cast<int32_t>(blockIdx.x) * 32 + step * 8 + wave;
      const int32_t r0 = rg * 4;
      if (r0 >= D) continue;
      for (int32_t t = 0; t < lim; ++t) {
        opt_wave32_reduce_sum4(a0_s[cs][t], a1_s[cs][t], a2_s[cs][t], a3_s[cs][t]);
        if (lane == 0) {
          const size_t dst = static_cast<size_t>(bucket_slot[tk.bucket_start + t]) *
                                 static_cast<size_t>(D) +
                             static_cast<size_t>(r0);
          slot_out[dst + 0u] = a0_s[cs][t];
          slot_out[dst + 1u] = a1_s[cs][t];
          slot_out[dst + 2u] = a2_s[cs][t];
          slot_out[dst + 3u] = a3_s[cs][t];
        }
      }
    }
    if (sb + kFbChunk < 4) hip_gemm_moe::hip_kernels::lds_wg_barrier();
  }
}

// Cooperative 256-thread GEMV stage for router weights (F32/BF16/Q8_0) into LDS s_logits[32][256].
template <int32_t kWeightFmt>
__device__ __forceinline__ void opt_lds_router_gemv_stage(
    int32_t tid,
    int32_t wave,
    int32_t lane,
    const void* __restrict__ w_router,
    const float* __restrict__ X,
    int32_t M,
    int32_t K,
    int32_t n_experts,
    float s_x[32][68],
    float s_logits[32][256]) noexcept {
  for (int32_t m = wave; m < M; m += 8) {
    for (int32_t e = lane; e < n_experts; e += 32) {
      s_logits[m][e] = 0.0f;
    }
  }
  __syncthreads();

  for (int32_t k0 = 0; k0 < K; k0 += 64) {
    for (int32_t mk = tid; mk < M * 16; mk += 256) {
      const int32_t m = mk >> 4;
      const int32_t c4 = (mk & 15) << 2;
      float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (k0 + c4 + 4 <= K) {
        xv = *reinterpret_cast<const float4*>(
            X + static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k0 + c4));
      } else {
        float tmp[4]{};
        for (int32_t j = 0; j < 4; ++j) {
          if (k0 + c4 + j < K) {
            tmp[j] = X[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k0 + c4 + j)];
          }
        }
        xv = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
      }
      if constexpr (kWeightFmt == static_cast<int32_t>(RouterWeightFmt::BF16)) {
        xv.x = hip_gemm_moe::hip_kernels::dev_bf16_to_f32(opt_f32_to_bf16(xv.x));
        xv.y = hip_gemm_moe::hip_kernels::dev_bf16_to_f32(opt_f32_to_bf16(xv.y));
        xv.z = hip_gemm_moe::hip_kernels::dev_bf16_to_f32(opt_f32_to_bf16(xv.z));
        xv.w = hip_gemm_moe::hip_kernels::dev_bf16_to_f32(opt_f32_to_bf16(xv.w));
      }
      *reinterpret_cast<float4*>(&s_x[m][c4]) = xv;
    }
    __syncthreads();

    for (int32_t e = wave; e < n_experts; e += 8) {
      float w0 = 0.0f;
      float w1 = 0.0f;
      const int32_t kl = lane * 2;
      if constexpr (kWeightFmt == static_cast<int32_t>(RouterWeightFmt::F32)) {
        if (k0 + kl + 1 < K) {
          const float2 wv = *reinterpret_cast<const float2*>(
              static_cast<const float*>(w_router) + static_cast<size_t>(e) * static_cast<size_t>(K) +
              static_cast<size_t>(k0 + kl));
          w0 = wv.x;
          w1 = wv.y;
        }
      } else if constexpr (kWeightFmt == static_cast<int32_t>(RouterWeightFmt::BF16)) {
        if (k0 + kl + 1 < K) {
          const uint32_t packed = *reinterpret_cast<const uint32_t*>(
              static_cast<const uint16_t*>(w_router) + static_cast<size_t>(e) * static_cast<size_t>(K) +
              static_cast<size_t>(k0 + kl));
          w0 = hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(packed & 0xFFFFu));
          w1 = hip_gemm_moe::hip_kernels::dev_bf16_to_f32(static_cast<uint16_t>(packed >> 16u));
        }
      } else {
        const int32_t blk_sub = lane >> 4;
        const int32_t q_off = lane & 15;
        const int32_t blk_idx = (k0 >> 5) + blk_sub;
        if ((blk_idx << 5) < K) {
          const size_t blk_per_row = static_cast<size_t>(K >> 5);
          const uint8_t* bp = static_cast<const uint8_t*>(w_router) +
                              (static_cast<size_t>(e) * blk_per_row + static_cast<size_t>(blk_idx)) * 34u;
          const float d = hip_gemm_moe::hip_kernels::dev_f16_to_f32(*reinterpret_cast<const uint16_t*>(bp));
          const int8_t* qp = reinterpret_cast<const int8_t*>(bp + 2u);
          w0 = d * static_cast<float>(qp[q_off * 2]);
          w1 = d * static_cast<float>(qp[q_off * 2 + 1]);
        }
      }
      for (int32_t m = 0; m < M; ++m) {
        float acc = w0 * s_x[m][kl] + w1 * s_x[m][kl + 1];
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
          acc += __shfl_xor(acc, off, 32);
        }
        if (lane == 0) s_logits[m][e] += acc;
      }
    }
    __syncthreads();
  }
}

// ----------------------------------------------------------------------------
// 4E. Single-Kernel Fused Router GEMV + Top-8 Sigmoid/Bias + Ticket Builder
// ----------------------------------------------------------------------------
// Replaces (f32_to_bf16 + wmma_gemm/gemv + router_top8_sigmoid_bias + moe_build_tickets)
// = 3..4 launches/layer (144..192 launches/round) with ONE single launch!
// Works identically for BOTH is_looped=true (Vellum-v3) and is_looped=false.
// Grid: (1, 1, 1), Block: 256 (8 Wave32 warps). Requires 1 <= M <= 32, 8 <= n_experts <= 256.
// ----------------------------------------------------------------------------
template <int32_t kWeightFmt>
__global__ void __launch_bounds__(256) k_engine_fused_router_gemv_top8_tickets(
    const void* __restrict__ w_router,
    const float* __restrict__ X,
    const float* __restrict__ bias,
    int32_t M,
    int32_t K,
    int32_t n_experts,
    int32_t tile_rows,
    int32_t max_tickets,
    float route_scale,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ bucket_token,
    int32_t* __restrict__ bucket_slot,
    hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    int32_t* __restrict__ num_tickets,
    int32_t* __restrict__ slot_to_bucket) {
  if (blockIdx.x != 0 || M <= 0 || M > 32 || n_experts <= 0 || n_experts > 256) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  // 32 * 66 * 4B = 8.4 KiB K-slab X + 32 * 256 * 4B = 32 KiB logits + 4 KiB meta = 44.4 KiB LDS.
  alignas(16) __shared__ float s_x[32][64 + 4];
  __shared__ float s_logits[32][256];
  __shared__ int32_t s_cnt[256];
  __shared__ int32_t s_off[257];
  __shared__ int32_t s_cur[256];
  __shared__ int32_t s_topk[256];
  __shared__ int32_t s_wsum[8];
  __shared__ int32_t s_twsum[8];
  __shared__ int32_t s_nt;

  s_cnt[tid] = 0;
  opt_lds_router_gemv_stage<kWeightFmt>(tid, wave, lane, w_router, X, M, K, n_experts, s_x, s_logits);

  // Stage 2: Exact Wave32 Top-8 Sigmoid+Bias + LDS Histogram.
  float b_reg[8];
#pragma unroll
  for (int32_t r = 0; r < 8; ++r) {
    const int32_t e = lane + r * 32;
    b_reg[r] = (bias && e < n_experts) ? bias[e] : 0.0f;
  }

  for (int32_t m = wave; m < M; m += 8) {
    float p[8];
    float sc[8];
#pragma unroll
    for (int32_t r = 0; r < 8; ++r) {
      const int32_t e = lane + r * 32;
      if (e < n_experts) {
        float pv = 1.0f / (1.0f + __expf(-s_logits[m][e]));
        if (!(pv == pv)) pv = 0.0f;
        p[r] = pv;
        float s = pv + b_reg[r];
        if (!(s == s)) s = -1e29f;
        sc[r] = s;
      } else {
        p[r] = 0.0f;
        sc[r] = -1e30f;
      }
    }
    int32_t my_cid = 0;
    float my_w = 0.0f;
    opt_wave32_top8_select(lane, n_experts, p, sc, route_scale, my_cid, my_w);
    if (lane < 8) {
      const int32_t slot = m * 8 + lane;
      topk_ids[slot] = my_cid;
      topk_weights[slot] = my_w;
      s_topk[slot] = my_cid;
      if (my_cid >= 0 && my_cid < n_experts) {
        atomicAdd(&s_cnt[my_cid], 1);
      }
    }
  }
  __syncthreads();

  // Stage 3: Parallel LDS Prefix Scan + Ticket & Bucket Scatter.
  opt_lds_parallel_ticket_scatter(
      tid, wave, lane, M * 8, n_experts, tile_rows, max_tickets,
      s_cnt, s_off, s_cur, s_topk, s_wsum, s_twsum, s_nt,
      expert_offsets, bucket_token, bucket_slot, tickets, num_tickets, slot_to_bucket);
}

// Single-kernel Fused Router GEMV + SoloSpec Block-Shared Routing + Ticket Builder.
// Replaces (f32_to_bf16 + linear_gemv + solospec_shared_route_f32 + moe_build_tickets).
template <int32_t kWeightFmt>
__global__ void __launch_bounds__(256) k_engine_fused_router_gemv_solospec_shared(
    const void* __restrict__ w_router,
    const float* __restrict__ X,
    const float* __restrict__ bias,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    int32_t n_spans,
    int32_t M,
    int32_t K,
    int32_t n_experts,
    int32_t shared_k,
    float eta,
    float route_scale,
    int32_t tile_rows,
    int32_t max_tickets,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ bucket_token,
    int32_t* __restrict__ bucket_slot,
    hip_gemm_moe::ExpertTileTicket* __restrict__ tickets,
    int32_t* __restrict__ num_tickets,
    int32_t* __restrict__ slot_to_bucket) {
  if (blockIdx.x != 0 || M <= 0 || M > 32 || n_experts <= 0 || n_experts > 256 || n_spans <= 0 ||
      n_spans > 8) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  alignas(16) __shared__ float s_x[32][64 + 4];
  __shared__ float s_logits[32][256];
  __shared__ int32_t s_shared_ids[8][8];
  __shared__ int32_t s_cnt[256];
  __shared__ int32_t s_off[257];
  __shared__ int32_t s_cur[256];
  __shared__ int32_t s_topk[256];
  __shared__ int32_t s_wsum[8];
  __shared__ int32_t s_twsum[8];
  __shared__ int32_t s_nt;

  s_cnt[tid] = 0;
  opt_lds_router_gemv_stage<kWeightFmt>(tid, wave, lane, w_router, X, M, K, n_experts, s_x, s_logits);

  // Span-level shared expert selection across up to 8 spans (one span per wave).
  const int32_t k_eff = (shared_k < 8) ? ((shared_k > 0) ? shared_k : 1) : 8;
  if (wave < n_spans && wave < 8) {
    const hip_ops::ShortConvSpanDesc sp = spans[wave];
    const int32_t r0 = sp.row_offset;
    const int32_t nr = sp.n_rows;
    float p_span[8]{};
    float sc_span[8]{};
#pragma unroll
    for (int32_t r = 0; r < 8; ++r) {
      const int32_t e = lane + r * 32;
      if (e < n_experts && nr > 0) {
        float sum_p = 0.0f;
        for (int32_t t = 0; t < nr; ++t) {
          const float pv = 1.0f / (1.0f + __expf(-s_logits[r0 + t][e]));
          sum_p += (pv == pv) ? pv : 0.0f;
        }
        const float mean_p = sum_p / static_cast<float>(nr);
        p_span[r] = mean_p;
        sc_span[r] = mean_p + (bias ? bias[e] : 0.0f);
      } else {
        p_span[r] = 0.0f;
        sc_span[r] = -1e30f;
      }
    }
    int32_t my_cid = 0;
    float dummy_w = 0.0f;
    opt_wave32_top8_select(lane, n_experts, p_span, sc_span, route_scale, my_cid, dummy_w);
    if (lane < k_eff) s_shared_ids[wave][lane] = my_cid;
  }
  __syncthreads();

  // Per-row weighting restricted to the span's shared_k experts.
  for (int32_t sp_i = 0; sp_i < n_spans && sp_i < 8; ++sp_i) {
    const hip_ops::ShortConvSpanDesc sp = spans[sp_i];
    for (int32_t t = wave; t < sp.n_rows; t += 8) {
      const int32_t m = sp.row_offset + t;
      if (lane < k_eff) {
        const int32_t eid = s_shared_ids[sp_i][lane];
        const float pv = 1.0f / (1.0f + __expf(-s_logits[m][eid]));
        const float p_clean = (pv == pv) ? pv : 0.0f;
        const float sc = powf(fmaxf(p_clean, 1e-8f), eta);
        float sum_sc = sc;
#pragma unroll
        for (int32_t off = 4; off > 0; off >>= 1) {
          const float ov = __shfl_xor(sum_sc, off, 32);
          if ((lane ^ off) < k_eff) sum_sc += ov;
        }
        const float w = (sum_sc > 0.0f) ? (route_scale * (sc / sum_sc)) : (route_scale / static_cast<float>(k_eff));
        const int32_t slot = m * 8 + lane;
        topk_ids[slot] = eid;
        topk_weights[slot] = w;
        s_topk[slot] = eid;
        atomicAdd(&s_cnt[eid], 1);
      } else if (lane < 8) {
        const int32_t eid = s_shared_ids[sp_i][0];
        const int32_t slot = m * 8 + lane;
        topk_ids[slot] = eid;
        topk_weights[slot] = 0.0f;
        s_topk[slot] = eid;
        atomicAdd(&s_cnt[eid], 1);
      }
    }
  }
  __syncthreads();

  opt_lds_parallel_ticket_scatter(
      tid, wave, lane, M * 8, n_experts, tile_rows, max_tickets,
      s_cnt, s_off, s_cur, s_topk, s_wsum, s_twsum, s_nt,
      expert_offsets, bucket_token, bucket_slot, tickets, num_tickets, slot_to_bucket);
}

}  // namespace hip_kernels

#endif  // __HIP_PLATFORM_AMD__ || __HIPCC__ || __CUDACC__

}  // namespace kps::keel::decode_opt
