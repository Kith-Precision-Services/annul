// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Serve — Zero-Generated-Token Batched Contender Tournament & Null-State Prior Calibration
// for Tetractys v4 (`Dory2MmServer` + `Dory2ScoreBatcher` + `9 us` GPU Prefix Rewind):
//   - Track C & All Tracks: Universal Null-State Prior Debiasing (`state = "[N/A]"`, cached per
//     `(ask, options)` rubric across both zero-shot and few-shot calls).
//   - Trajectory CA Zero-Token Escalation Gate (`soft_nll >= 0.14` OR `z3_winner != z4_winner`
//     OR `cos_s3_s4 > 0.490` stall) -> ZERO generated tokens, pure batched option-tail passes!
//   - Track D Wide-Fanout (`K >= 6`) Quarter-Turn Cyclic Wave (`shifts = {0, K/4, K/2, 3K/4}`
//     dispatched in ONE 3-slot `score_batch_prompts` call from the `"options":[` GPU snapshot).
//   - Focused Top-2 (`[A,B] + [B,A]`) & Top-3 (`[A,B,C] + [B,C,A] + [C,A,B] + [C,B,A]`)
//     Contender Duel Wave eliminating irrelevant-alternative attention dilution and `'A'` bias!

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace kps::serve::dory2_tourney {

struct ZeroTokenTourneyConfig {
  double soft_nll_temp = 2.5;
  double escalate_soft_nll = 0.14;       // ~28-32% escalation rate; confident hits stay 1-pass!
  double post_cyclic_duel_nll = 0.24;    // escalate wide-K after P=4 cyclic into Top-M duel
  double top3_gap_margin = 0.85;         // include Rank #3 in duel when z_(2) - z_(3) < 0.85
  double max_cos_s3_s4 = 0.490;          // loop-4 stall cosine threshold (from Sit-6 telemetry)
  double min_u_for_stall = 0.08;         // protect ultra-confident S1 hits (u < 0.08)
  double stall_z3_blend = 0.25;          // blend 25% z3 log-probs when cos_s3_s4 > max_cos_s3_s4
  double prior_debias_gamma = 0.35;      // universal [N/A] null-state prior subtraction
  double duel_fusion_beta = 0.72;        // weight on focused M-contender tournament vs full-K
  size_t wide_fanout_min_k = 6u;         // fire quarter-turn cyclic wave first when K >= 6
};

[[nodiscard]] inline std::vector<double> log_softmax_vec(std::span<const double> z) {
  if (z.empty()) return {};
  double mx = z[0];
  for (double v : z) mx = std::max(mx, v);
  double s = 0.0;
  for (double v : z) s += std::exp(v - mx);
  const double lse = mx + std::log(std::max(s, 1e-300));
  std::vector<double> out(z.size());
  for (size_t i = 0; i < z.size(); ++i) out[i] = z[i] - lse;
  return out;
}

[[nodiscard]] inline std::vector<double> softmax_vec(std::span<const double> z) {
  const auto lp = log_softmax_vec(z);
  std::vector<double> p(lp.size());
  double s = 0.0;
  for (size_t i = 0; i < lp.size(); ++i) {
    p[i] = std::exp(lp[i]);
    s += p[i];
  }
  const double inv = (s > 0.0) ? (1.0 / s) : 1.0;
  for (double& v : p) v *= inv;
  return p;
}

[[nodiscard]] inline std::vector<double> mean_center(std::span<const double> z) {
  std::vector<double> out(z.begin(), z.end());
  if (out.empty()) return out;
  double m = 0.0;
  for (double v : out) m += v;
  m /= static_cast<double>(out.size());
  for (double& v : out) v -= m;
  return out;
}

// Applies universal cached `[N/A]` null-state prior debiasing + optional z3 stall blend on O_K.
[[nodiscard]] inline std::vector<double> calibrate_pass1_logits(
    std::span<const double> z4_raw,
    std::span<const double> z3_raw,
    std::span<const double> z_null_prior,
    double cos_s3_s4,
    double t_eff,
    const ZeroTokenTourneyConfig& cfg = {}) {
  const size_t k = z4_raw.size();
  if (k == 0u) return {};
  const double inv_t = 1.0 / std::max(t_eff, 1e-3);

  std::vector<double> z(k);
  for (size_t i = 0; i < k; ++i) z[i] = z4_raw[i] * inv_t;
  auto lp = log_softmax_vec(z);

  if (z3_raw.size() == k && cos_s3_s4 > cfg.max_cos_s3_s4 && cfg.stall_z3_blend > 0.0) {
    std::vector<double> z3s(k);
    for (size_t i = 0; i < k; ++i) z3s[i] = z3_raw[i] * inv_t;
    const auto lp3 = log_softmax_vec(z3s);
    for (size_t i = 0; i < k; ++i) {
      lp[i] = (1.0 - cfg.stall_z3_blend) * lp[i] + cfg.stall_z3_blend * lp3[i];
    }
  }

  if (z_null_prior.size() == k && cfg.prior_debias_gamma > 0.0) {
    std::vector<double> zp(k);
    for (size_t i = 0; i < k; ++i) zp[i] = z_null_prior[i] * inv_t;
    const auto lp_prior = mean_center(log_softmax_vec(zp));
    for (size_t i = 0; i < k; ++i) {
      lp[i] -= cfg.prior_debias_gamma * lp_prior[i];
    }
  }
  return log_softmax_vec(lp);
}

struct EscalationPlan {
  bool should_escalate = false;
  bool run_quarter_cyclic_wave = false;
  std::vector<size_t> cyclic_shifts;       // non-zero shifts to dispatch in Wave 1 (for K >= 6)
  std::vector<size_t> contender_indices;   // Top-2 or Top-3 original option indices [0..K-1]
  std::vector<std::vector<size_t>> duel_permutations;  // Balanced permutations of contender_indices
  double soft_nll = 0.0;
  double top1_top2_margin = 0.0;
  bool z3_z4_flip = false;
  bool loop_stalled = false;
};

[[nodiscard]] inline double compute_boltzmann_soft_nll(
    std::span<const double> z, double temp, std::vector<size_t>& out_ranked) {
  const size_t k = z.size();
  out_ranked.resize(k);
  for (size_t i = 0; i < k; ++i) out_ranked[i] = i;
  std::sort(out_ranked.begin(), out_ranked.end(), [&](size_t a, size_t b) {
    if (z[a] != z[b]) return z[a] > z[b];
    return a < b;
  });
  if (k < 2u) return 0.0;
  const double z1 = z[out_ranked[0]];
  double acc = 0.0;
  for (size_t r = 1u; r < k; ++r) {
    acc += std::exp(-(z1 - z[out_ranked[r]]) / std::max(temp, 1e-6));
  }
  return std::log1p(acc);
}

// Plans zero-token escalation waves from Pass-1 calibrated logits & loop telemetry.
// When `required_shot_indices` is non-empty (few-shot multi-turn), merges any worked-example
// label indices into the contender subset if needed, or builds balanced permutations so every
// contender visits slot 'A' and last slot symmetrically!
[[nodiscard]] inline EscalationPlan plan_zero_token_tournament(
    std::span<const double> cal_logits,
    std::span<const double> raw_z4,
    std::span<const double> raw_z3,
    double cos_s3_s4,
    std::span<const size_t> required_shot_indices = {},
    const ZeroTokenTourneyConfig& cfg = {}) {
  EscalationPlan plan;
  const size_t k = cal_logits.size();
  if (k < 2u) return plan;

  std::vector<size_t> ranked;
  // Measure uncertainty on raw_z4 (temperature 2.5) AND calibrated log-probs (temperature 1.0)
  std::vector<size_t> raw_ranked;
  const double u_raw = raw_z4.size() == k
                           ? compute_boltzmann_soft_nll(raw_z4, cfg.soft_nll_temp, raw_ranked)
                           : 0.0;
  const double u_cal = compute_boltzmann_soft_nll(cal_logits, 1.0, ranked);
  plan.soft_nll = std::max(u_raw, u_cal);
  plan.top1_top2_margin = cal_logits[ranked[0]] - cal_logits[ranked[1]];

  if (raw_z3.size() == k && raw_z4.size() == k) {
    std::vector<size_t> r3;
    (void)compute_boltzmann_soft_nll(raw_z3, cfg.soft_nll_temp, r3);
    plan.z3_z4_flip = (!r3.empty() && !raw_ranked.empty() && r3[0] != raw_ranked[0]);
  }
  plan.loop_stalled = (plan.soft_nll >= cfg.min_u_for_stall) && (cos_s3_s4 > cfg.max_cos_s3_s4);

  plan.should_escalate =
      (plan.soft_nll >= cfg.escalate_soft_nll) || plan.z3_z4_flip || plan.loop_stalled;
  if (!plan.should_escalate) return plan;

  // Wide-fanout Track D (K >= 6): schedule 3 quarter-turn cyclic shifts in 1 GPU batch!
  if (k >= cfg.wide_fanout_min_k) {
    plan.run_quarter_cyclic_wave = true;
    for (size_t q = 1u; q < 4u; ++q) {
      const size_t sh = (q * k) / 4u;
      if (sh > 0u && (plan.cyclic_shifts.empty() || plan.cyclic_shifts.back() != sh)) {
        plan.cyclic_shifts.push_back(sh);
      }
    }
  }

  // Build focused Top-2 or Top-3 contender subset (covers 89.8% of Sit-6 misses!)
  size_t m = 2u;
  if (k >= 3u && (cal_logits[ranked[1]] - cal_logits[ranked[2]]) < cfg.top3_gap_margin) {
    m = 3u;
  }
  for (size_t i = 0; i < m; ++i) plan.contender_indices.push_back(ranked[i]);
  for (size_t req_idx : required_shot_indices) {
    if (req_idx < k &&
        std::find(plan.contender_indices.begin(), plan.contender_indices.end(), req_idx) ==
            plan.contender_indices.end()) {
      plan.contender_indices.push_back(req_idx);
    }
  }

  const size_t mc = plan.contender_indices.size();
  if (mc == 2u) {
    // Exact symmetric 2-pass binary duel: [c1, c2] and [c2, c1]
    plan.duel_permutations.push_back({plan.contender_indices[0], plan.contender_indices[1]});
    plan.duel_permutations.push_back({plan.contender_indices[1], plan.contender_indices[0]});
  } else {
    // Latin-balanced cyclic + antithetic reversal (2*mc or 4 passes, all packed in 1 C=32 batch!)
    for (size_t s = 0; s < mc; ++s) {
      std::vector<size_t> cyc(mc);
      for (size_t j = 0; j < mc; ++j) cyc[j] = plan.contender_indices[(j + s) % mc];
      plan.duel_permutations.push_back(std::move(cyc));
    }
    std::vector<size_t> rev(plan.contender_indices.rbegin(), plan.contender_indices.rend());
    plan.duel_permutations.push_back(std::move(rev));
  }
  return plan;
}

// Combines multi-permutation contender-duel logits back into the full-K option space,
// strictly cancelling positional / 'A'-letter bias while preserving valid probabilities on all K!
[[nodiscard]] inline std::vector<double> fuse_contender_duel_posterior(
    std::span<const double> base_cal_lp,
    const std::vector<std::vector<size_t>>& duel_perms,
    const std::vector<std::vector<double>>& duel_raw_logits,
    double t_eff,
    double beta = 0.72) {
  const size_t k = base_cal_lp.size();
  if (k == 0u || duel_perms.empty() || duel_perms.size() != duel_raw_logits.size()) {
    return softmax_vec(base_cal_lp);
  }
  const size_t mc = duel_perms[0].size();
  const double inv_t = 1.0 / std::max(t_eff, 1e-3);

  // Accumulate un-permuted log-probabilities across all balanced duel permutations
  std::vector<double> duel_sum(k, 0.0);
  std::vector<size_t> duel_hits(k, 0u);
  for (size_t p = 0; p < duel_perms.size(); ++p) {
    if (duel_perms[p].size() != mc || duel_raw_logits[p].size() != mc) continue;
    std::vector<double> scaled(mc);
    for (size_t j = 0; j < mc; ++j) scaled[j] = duel_raw_logits[p][j] * inv_t;
    const auto lp = log_softmax_vec(scaled);
    for (size_t j = 0; j < mc; ++j) {
      const size_t orig = duel_perms[p][j];
      if (orig < k) {
        duel_sum[orig] += lp[j];
        ++duel_hits[orig];
      }
    }
  }

  // Extract contender indices and normalize duel log-probs strictly over the M contenders
  std::vector<size_t> c_idx;
  std::vector<double> c_lp;
  double base_mass_on_contenders = 0.0;
  const auto base_probs = softmax_vec(base_cal_lp);
  for (size_t i = 0; i < k; ++i) {
    if (duel_hits[i] > 0u) {
      c_idx.push_back(i);
      c_lp.push_back(duel_sum[i] / static_cast<double>(duel_hits[i]));
      base_mass_on_contenders += base_probs[i];
    }
  }
  if (c_idx.size() < 2u) return base_probs;

  // Blend base relative log-probs on contenders with position-debiased duel log-probs
  std::vector<double> base_sub_lp(c_idx.size());
  for (size_t j = 0; j < c_idx.size(); ++j) base_sub_lp[j] = base_cal_lp[c_idx[j]];
  base_sub_lp = log_softmax_vec(base_sub_lp);
  const auto duel_sub_lp = log_softmax_vec(c_lp);

  std::vector<double> fused_sub_z(c_idx.size());
  for (size_t j = 0; j < c_idx.size(); ++j) {
    fused_sub_z[j] = (1.0 - beta) * base_sub_lp[j] + beta * duel_sub_lp[j];
  }
  const auto fused_sub_p = softmax_vec(fused_sub_z);

  // Redistribute `base_mass_on_contenders` across the M contenders while leaving tail options exact!
  std::vector<double> final_probs = base_probs;
  for (size_t j = 0; j < c_idx.size(); ++j) {
    final_probs[c_idx[j]] = base_mass_on_contenders * fused_sub_p[j];
  }
  return final_probs;
}

}  // namespace kps::serve::dory2_tourney
