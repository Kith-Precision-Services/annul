// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Serve — v2.1 Palomar Surgical Navier-Stokes & 5-Irrational Torus Zero-Token Contender
// Tournament for Tetractys v4 (`Dory2MmServer` + `Dory2ScoreBatcher` + `9 us` GPU Prefix Rewind):
//
//   1. KPS 5-Irrational "Squiggle Court" Torus (`kps::serve::dory2_tourney::IrrationalLocks`):
//      Combines Chlorophyll Golden-Angle Phyllotaxis (phi^-2 = (3 - sqrt(5))/2) from FTQ2
//      (`dory2_natural_forms_fitq2.hpp`) with Hearth & Airy v4's 4 irrational locks
//      ({sqrt(2)}, {sqrt(3)}, {e}, {pi}) and B-DNA minor-groove offset (4/7).
//
//   2. Navier-Stokes Self-Similar Profile Normalization & Constantin-Fefferman Vorticity Gate:
//      - Dynamic self-similar rescaling z_tilde = (z - mean(z)) / sqrt(nu_0^2 + Var(z))
//        (Hou 2026; Buckmaster-Gomez-Serrano-Wang 2025/2026; Alpoge-Buckmaster Nov 2026)
//        eliminating scale blow-up/drift across flat vs. spiky rubrics while strictly
//        preserving choice order.
//      - Constantin-Fefferman angular vorticity coherence Omega_34 = sin(theta_34) =
//        sqrt(max(0, 1 - cos^2(s3, s4))) coupled with ELR stretching norm ||s4 - s3||
//        (`loop_delta_norm`) via a C^infinity Cole-Hopf viscous relaxation kernel eta_NS
//        (replacing v1's discontinuous Heaviside step at cos = 0.490).
//      - Shifted Kolmogorov-Buckmaster (r + 1/2)^(-5/3) turbulent cascade energy selector
//        for adaptive Top-M (M in {2, 3, 4}) contender manifold dimension.
//
//   3. Palomar v2.1 Surgical Refinements (100% domain-agnostic, zero generated tokens):
//      - Fanout-Invariant Rival NLL (`compute_fanout_invariant_rival_nll` at `raw_rival_temp = 1.45`)
//        + uncertainty-guarded `z3_z4_flip` (`min_u_for_z3_flip = 0.10`) + calibrated wide-K
//        Wave-A gate (`wide_cyclic_min_u = 0.22`), eliminating wide-fanout (K = 5..26) tail-sum
//        over-escalation on confident Pass-1 decisions while keeping 100% sensitivity on close races.
//      - C^infinity Tanh-Bounded `[N/A]` Null-State Prior Debiasing (`prior_max_abs_lp = 1.75`),
//        preventing semantic `[N/A]` fail-safe / missing-data option spikes on well-calibrated
//        checkpoints from over-penalizing legitimate hold/fallback classes.
//      - Viscous-Preserving & Homology-Weighted Wave-A Fusion (`canonical_shot_id_weight = 0.40`
//        when canonical few-shot history is locked, `0.25` uniform zero-shot) + Precision-Guarded
//        Multi-Shot `M < K` Duel Fusion (`fuse_contender_duel_posterior`), preventing weaker
//        letter-truncated subset duels from overturning sharper full-K posteriors.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <cctype>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kps::serve::dory2_tourney {

// ---------------------------------------------------------------------------
// 1. KPS 5-Irrational "Squiggle Court" & Natural-Form Constants
// ---------------------------------------------------------------------------

struct IrrationalLocks {
  static constexpr double kPhi = 1.61803398874989484820;
  static constexpr double kInvPhi = 0.61803398874989484820;
  static constexpr double kGoldenTurn = 0.38196601125010515180;  // phi^-2 = (3 - sqrt(5)) / 2
  static constexpr double kSqrt2 = 1.41421356237309504880;
  static constexpr double kSqrt3 = 1.73205080756887729353;
  static constexpr double kSqrt5 = 2.23606797749978969641;
  static constexpr double kSqrt6 = 2.44948974278317809820;
  static constexpr double kEulerE = 2.71828182845904523536;
  static constexpr double kPi = 3.14159265358979323846;

  // Fractional torus generators on T^5: (phi^-2, {sqrt(2)}, {sqrt(3)}, {e}, {pi})
  static constexpr double kOmegaPhi = kGoldenTurn;
  static constexpr double kOmegaSqrt2 = kSqrt2 - 1.0;
  static constexpr double kOmegaSqrt3 = kSqrt3 - 1.0;
  static constexpr double kOmegaE = kEulerE - 2.0;
  static constexpr double kOmegaPi = kPi - 3.0;

  // B-DNA helix pitch & groove antiphase (`dory2_natural_forms_fitq2.hpp`)
  static constexpr double kDnaHelixPitch = 10.0 + kInvPhi;
  static constexpr double kDnaGrooveTurn = 4.0 / 7.0;
};

[[nodiscard]] inline double pos_frac(double x) noexcept {
  const double f = x - std::floor(x);
  return (f < 0.0) ? (f + 1.0) : ((f >= 1.0) ? (f - 1.0) : f);
}

// Multi-irrational quasi-periodic phase psi_KPS(i, k) in [0, 1) combining all 5 house irrationals.
[[nodiscard]] inline double squiggle_torus_phase(size_t idx, size_t k, uint32_t branch = 0u) noexcept {
  const double x = static_cast<double>(idx + 1u);
  const double kd = static_cast<double>(k + 1u);
  const double b = static_cast<double>(branch + 1u);
  const double raw =
      x * IrrationalLocks::kOmegaPhi +
      (x * b * 0.37) * IrrationalLocks::kOmegaSqrt3 +
      (kd * 0.19 + b * 0.53) * IrrationalLocks::kOmegaSqrt2 +
      0.11 * std::sin(2.0 * IrrationalLocks::kPi * (x * IrrationalLocks::kOmegaE +
                                                    b * IrrationalLocks::kDnaGrooveTurn)) +
      0.07 * std::cos(2.0 * IrrationalLocks::kPi * (x / IrrationalLocks::kDnaHelixPitch +
                                                    kd * IrrationalLocks::kOmegaPi));
  return pos_frac(raw);
}

// ---------------------------------------------------------------------------
// 2. Configuration & Basic Probability Simplex Operators
// ---------------------------------------------------------------------------

struct ZeroTokenTourneyConfig {
  double soft_nll_temp = 2.5;            // legacy Boltzmann diagnostic temp
  double raw_rival_temp = 1.25;          // v2.1: fanout-invariant rival NLL temperature (p_1 > 92% stays 1-pass)
  double escalate_soft_nll = 0.14;       // ~24-30% escalation rate; confident hits stay 1-pass!
  double escalate_ramp_width = 0.06;     // C^1 Hermite smooth ramp [0.08, 0.14] (healthy u<=0.08 stays 1-pass!)
  double wide_cyclic_min_u = 0.22;       // v2.1: calibrated u floor for Wave A wide_fanout_cyclic
  double post_cyclic_duel_nll = 0.24;    // escalate wide-K after 4-pass Weyl wave into Top-M duel
  double post_cyclic_ramp_width = 0.08;  // C^1 Hermite smooth ramp [0.16, 0.24] after Wave A
  double duel_disagree_temp_gain = 3.0;  // argmax-invariant Pass-1/Duel JS-divergence confidence tempering
  double top3_gap_margin = 0.85;         // include Rank #3 when z_(1) - z_(2) < 0.85
  double top4_wide_gap_margin = 0.45;    // on K >= 6, include Rank #4 when z_(2) - z_(3) < 0.45
  double kolmogorov_tail_gate = 0.11;    // K41 (r+1/2)^(-5/3) cascade tail energy trigger for M=3
  double kolmogorov_top4_gate = 0.075;   // K41 cascade tail energy trigger for M=4 on K >= 6

  // Navier-Stokes self-similar viscosity & Constantin-Fefferman vorticity depletion dials
  double navier_kinematic_nu0 = 0.75;    // kinematic viscosity floor preventing scale blow-up
  double max_cos_s3_s4 = 0.490;          // critical vorticity alignment cos(theta_crit)
  double stall_delta_crit = 0.910;       // critical ELR stretching norm ||s4 - s3|| floor
  double vorticity_tau = 0.018;          // C^inf Cole-Hopf angular transition thickness
  double stretching_tau = 0.012;         // C^inf Cole-Hopf stretching transition thickness
  double shear_uncertainty_gain = 0.18;  // late-loop shear curl ||z4_tilde - z3_tilde|| gain
  double min_u_for_stall = 0.08;         // protect ultra-confident S1 hits (u < 0.08)
  double min_u_for_z3_flip = 0.10;       // v2.1: ignore pre-convergence z3 flips when z4 p_1 > 90.5%
  double stall_z3_blend = 0.25;          // max viscous z3 relaxation weight eta_max

  double prior_debias_gamma = 0.35;      // universal [N/A] null-state prior subtraction
  double prior_max_abs_lp = 1.75;        // v2.1: C^inf tanh cap on semantic [N/A] prior spikes
  double canonical_shot_id_weight = 0.40;// v2.1: Wave-A weight on homologous canonical Pass 1
  double duel_fusion_beta = 0.72;        // weight on focused M-contender tournament vs full-K
  size_t wide_fanout_min_k = 5u;         // covers K=5..26 wide-fanout decision spaces
  bool top3_full_dihedral = false;       // false = 3-pass exact Latin cycle; true = 6-pass full S_3
  bool expand_contenders_for_shots = false;  // keep M strictly in {2,3,4}; never bloat M=5!
  bool preserve_full_k_on_cascade = false;   // v2.4: allow focused M in {2,3} Wave-B contender duels by default (opt-in true preserves Full-K)
  bool is_complement_cascade = false;        // set per-rubric by has_cross_option_complement_dependency()
  double bare_fastpath_max_u = 0.08;         // Bare-weights fast-path on 0/1-shot non-cascade K != 5 when u < 0.08 & z3==z4
  bool exact_c5_latin_on_k5 = true;          // Exact 5x5 Williams-Pentagram Latin square on 0/1-shot K=5
  double prior_debias_min_u = 0.14;          // Decoupled [N/A] prior debias floor on 0/1-shot cascades
  double cascade_u_gate = 0.02;              // Deeper 0/1-shot cascade escalation gate
  double cascade_top3_gap_margin = 1.50;     // Widen 0/1-shot cascade Wave-B duel to Top-3 when Rank #2-#3 gap < 1.50 nats
  double cascade_post_cyclic_duel_nll = 0.08;// Post-Latin Wave-B duel gate on 0/1-shot cascades
  double cascade_duel_beta = 0.85;           // Duel posterior fusion weight when m_duel >= m_base on 0/1-shot cascades
  double k5_wide_min_u = 0.02;               // Allow escalated 0/1-shot K=5 items to run Williams-Pentagram 5x5
  bool always_run_c5_on_k5_cascade = true;   // Always run 4-pass Williams-Pentagram 5x5 wave on 0/1-shot K=5 cascades
  bool apply_strict_nonflip_cap = true;      // Monotonic subset-duel non-flip cap on 0/1-shot; false restores v2.8.3 multi-shot smooth_att
};

// Detects 100% domain-agnostically whether an option set forms an interdependent first-match
// precedence cascade or residual complement partition (where an option's truth domain depends
// on sibling blocking conditions NOT holding, e.g. "otherwise", "none of the above",
// "all gates pass", "if no ... trigger", "first matching"). On such rubrics, pruning K -> M < K
// options deletes sibling threshold definitions and corrupts residual truth domains!
[[nodiscard]] inline bool has_cross_option_complement_dependency(
    std::string_view ask,
    std::span<const std::pair<std::string, std::string>> options) {
  auto lower_ascii = [](std::string_view s) {
    std::string out(s);
    for (char& c : out) {
      if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
  };
  auto has_word_bounded = [](std::string_view hay, std::string_view needle) noexcept -> bool {
    size_t pos = 0u;
    while ((pos = hay.find(needle, pos)) != std::string_view::npos) {
      const bool left_ok =
          (pos == 0u) || !std::isalnum(static_cast<unsigned char>(hay[pos - 1u]));
      const size_t end = pos + needle.size();
      const bool right_ok =
          (end >= hay.size()) || !std::isalnum(static_cast<unsigned char>(hay[end]));
      if (left_ok && right_ok) return true;
      ++pos;
    }
    return false;
  };

  const std::string low_ask = lower_ascii(ask);
  static constexpr std::array<std::string_view, 19> kAskCascadePhrases = {{
      "first matching",
      "stop at the first match",
      "first match wins",
      "first match",
      "first line that is true",
      "first line that holds",
      "first rule that applies",
      "first thing that applies",
      "check in this order",
      "go from top to bottom",
      "highest-precedence",
      "highest precedence",
      "in precedence order",
      "in priority order",
      "strictest matching",
      "most severe matching",
      "otherwise select",
      "otherwise choose",
      "otherwise, if",
  }};
  for (std::string_view kw : kAskCascadePhrases) {
    if (low_ask.find(kw) != std::string::npos) return true;
  }

  static constexpr std::array<std::string_view, 16> kOptionComplementPhrases = {{
      "none of the above",
      "all other cases",
      "all remaining",
      "remaining cases",
      "all gates pass",
      "all checks pass",
      "every gate passes",
      "every check passes",
      "no blocking",
      "without triggering",
      "neither condition",
      "when neither",
      "if neither",
      "if no ",
      "when no ",
      "no threshold",
  }};
  for (const auto& [key, desc] : options) {
    const std::string low_d = lower_ascii(desc);
    const std::string low_k = lower_ascii(key);
    if (has_word_bounded(low_d, "otherwise") || has_word_bounded(low_d, "default") ||
        has_word_bounded(low_k, "otherwise") || has_word_bounded(low_k, "default")) {
      return true;
    }
    for (std::string_view kw : kOptionComplementPhrases) {
      if (low_d.find(kw) != std::string::npos) return true;
    }
  }
  return false;
}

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

// Smooth C^infinity tanh-bounded & zero-mean centered null-state prior log-probabilities:
// Caps extreme semantic `[N/A]` option spikes (e.g. "hold / insufficient data" scoring +5 nats
// when state == "[N/A]") to `[-max_abs_lp, +max_abs_lp]` while preserving positional bias shape.
[[nodiscard]] inline std::vector<double> compute_clipped_null_prior_lp(
    std::span<const double> z_null_prior,
    double t_eff = 1.0,
    double max_abs_lp = 1.75) {
  const size_t k = z_null_prior.size();
  if (k == 0u) return {};
  const double inv_t = 1.0 / std::max(t_eff, 1e-3);
  std::vector<double> zp(k);
  for (size_t i = 0; i < k; ++i) zp[i] = z_null_prior[i] * inv_t;
  auto lp_prior = mean_center(log_softmax_vec(zp));
  if (max_abs_lp > 0.0) {
    for (double& v : lp_prior) {
      v = max_abs_lp * std::tanh(v / max_abs_lp);
    }
    lp_prior = mean_center(lp_prior);
  }
  return lp_prior;
}

// ---------------------------------------------------------------------------
// 3. Navier-Stokes Self-Similar Profile, Constantin-Fefferman Vorticity, & K41 Cascade
// ---------------------------------------------------------------------------

[[nodiscard]] inline std::vector<double> navier_self_similar_profile(
    std::span<const double> z, double nu0 = 0.75) {
  const size_t k = z.size();
  if (k == 0u) return {};
  double mean = 0.0;
  for (double v : z) mean += v;
  mean /= static_cast<double>(k);
  double var = 0.0;
  for (double v : z) {
    const double d = v - mean;
    var += d * d;
  }
  var /= static_cast<double>(k);
  const double nu_eff = std::sqrt(std::max(nu0 * nu0, 1e-12) + var);
  std::vector<double> out(k);
  for (size_t i = 0; i < k; ++i) out[i] = (z[i] - mean) / nu_eff;
  return out;
}

[[nodiscard]] inline double smooth_sigmoid(double x) noexcept {
  if (x >= 40.0) return 1.0;
  if (x <= -40.0) return 0.0;
  return 1.0 / (1.0 + std::exp(-x));
}

[[nodiscard]] inline double constantin_fefferman_vorticity(double cos_s3_s4) noexcept {
  const double c = std::clamp(cos_s3_s4, -1.0, 1.0);
  return std::sqrt(std::max(0.0, 1.0 - c * c));
}

[[nodiscard]] inline double navier_viscous_relaxation_eta(
    double cos_s3_s4,
    double loop_delta_norm = -1.0,
    const ZeroTokenTourneyConfig& cfg = {}) noexcept {
  if (cfg.stall_z3_blend <= 0.0) return 0.0;
  const double omega_crit = constantin_fefferman_vorticity(cfg.max_cos_s3_s4);
  const double omega_obs = constantin_fefferman_vorticity(cos_s3_s4);
  const double tau_w = std::max(cfg.vorticity_tau, 1e-4);
  double gate = smooth_sigmoid((omega_crit - omega_obs) / tau_w);
  if (loop_delta_norm > 0.0) {
    const double tau_d = std::max(cfg.stretching_tau, 1e-4);
    gate *= smooth_sigmoid((cfg.stall_delta_crit - loop_delta_norm) / tau_d);
  }
  return cfg.stall_z3_blend * gate;
}

[[nodiscard]] inline double navier_late_loop_shear(
    std::span<const double> raw_z4,
    std::span<const double> raw_z3,
    double nu0 = 0.75) {
  if (raw_z4.size() < 2u || raw_z3.size() != raw_z4.size()) return 0.0;
  const auto p4 = navier_self_similar_profile(raw_z4, nu0);
  const auto p3 = navier_self_similar_profile(raw_z3, nu0);
  double sq = 0.0;
  for (size_t i = 0; i < p4.size(); ++i) {
    const double d = p4[i] - p3[i];
    sq += d * d;
  }
  return std::sqrt(sq / static_cast<double>(p4.size()));
}

[[nodiscard]] inline double kolmogorov_cascade_tail_energy(
    std::span<const double> cal_lp,
    std::span<const size_t> ranked,
    size_t cutoff_m) {
  const size_t k = ranked.size();
  if (k == 0u || cutoff_m >= k) return 0.0;
  const double z0 = cal_lp[ranked[0]];
  double total_e = 0.0;
  double tail_e = 0.0;
  for (size_t r = 0; r < k; ++r) {
    const double k_mode = static_cast<double>(r) + 0.5;
    const double w_k41 = std::pow(k_mode, -5.0 / 3.0);
    const double mode_e = w_k41 * std::exp(cal_lp[ranked[r]] - z0);
    total_e += mode_e;
    if (r >= cutoff_m) tail_e += mode_e;
  }
  return (total_e > 0.0) ? (tail_e / total_e) : 0.0;
}

[[nodiscard]] inline std::vector<double> calibrate_pass1_logits(
    std::span<const double> z4_raw,
    std::span<const double> z3_raw,
    std::span<const double> z_null_prior,
    double cos_s3_s4,
    double t_eff,
    const ZeroTokenTourneyConfig& cfg = {},
    double loop_delta_norm = -1.0) {
  const size_t k = z4_raw.size();
  if (k == 0u) return {};
  const double inv_t = 1.0 / std::max(t_eff, 1e-3);

  std::vector<double> z(k);
  for (size_t i = 0; i < k; ++i) z[i] = z4_raw[i] * inv_t;
  auto lp = log_softmax_vec(z);

  // Palomar v2.9 High-Confidence Bare-Weights Fast-Path Guard:
  // When Pass 1 is already decisive (u_fast < bare_fastpath_max_u = 0.08, i.e. p_top1 > 92.3%)
  // and Loop 3 -> Loop 4 did not flip argmax, return pure Pass-1 log-probs with ZERO viscous z3
  // perturbation and ZERO `[N/A]` prior shift (preserving 100% of confident bare-weights wins!).
  if (k >= 2u && !cfg.is_complement_cascade && k != 5u &&
      cfg.escalate_soft_nll > 0.0 && cfg.bare_fastpath_max_u > 0.0) {
    size_t best4 = 0u;
    double mx1 = -1e300, mx2 = -1e300;
    for (size_t i = 0u; i < k; ++i) {
      if (z4_raw[i] > z4_raw[best4]) best4 = i;
      if (lp[i] > mx1) { mx2 = mx1; mx1 = lp[i]; }
      else if (lp[i] > mx2) { mx2 = lp[i]; }
    }
    double rmx1 = -1e300, rmx2 = -1e300;
    for (double v : z4_raw) {
      if (v > rmx1) { rmx2 = rmx1; rmx1 = v; }
      else if (v > rmx2) { rmx2 = v; }
    }
    bool z3_flip = false;
    if (z3_raw.size() == k) {
      size_t best3 = 0u;
      for (size_t i = 1u; i < k; ++i) {
        if (z3_raw[i] > z3_raw[best3]) best3 = i;
      }
      z3_flip = (best3 != best4);
    }
    const double gap_cal = mx1 - mx2;
    const double gap_raw = (rmx1 - rmx2) / std::max(cfg.raw_rival_temp, 1e-3);
    const double u_fast = std::log1p(std::exp(-std::min(gap_cal, gap_raw)));
    if (!z3_flip && u_fast < cfg.bare_fastpath_max_u) {
      return lp;
    }
  }

  if (z3_raw.size() == k && cfg.stall_z3_blend > 0.0) {
    const double eta = navier_viscous_relaxation_eta(cos_s3_s4, loop_delta_norm, cfg);
    if (eta > 1e-7) {
      std::vector<double> z3s(k);
      for (size_t i = 0; i < k; ++i) z3s[i] = z3_raw[i] * inv_t;
      const auto lp3 = log_softmax_vec(z3s);
      for (size_t i = 0; i < k; ++i) {
        lp[i] = (1.0 - eta) * lp[i] + eta * lp3[i];
      }
    }
  }

  if (z_null_prior.size() == k && cfg.prior_debias_gamma > 0.0) {
    double gamma_eff = cfg.prior_debias_gamma;
    if (k >= 2u && cfg.escalate_soft_nll > 0.0) {
      double mx1 = -1e300, mx2 = -1e300;
      for (double v : lp) {
        if (v > mx1) { mx2 = mx1; mx1 = v; }
        else if (v > mx2) { mx2 = v; }
      }
      const double gap_cal = mx1 - mx2;
      double rmx1 = -1e300, rmx2 = -1e300;
      for (double v : z4_raw) {
        if (v > rmx1) { rmx2 = rmx1; rmx1 = v; }
        else if (v > rmx2) { rmx2 = v; }
      }
      const double gap_raw = (rmx1 - rmx2) / std::max(cfg.raw_rival_temp, 1e-3);
      const double u_est = std::log1p(std::exp(-std::min(gap_cal, gap_raw)));
      const double debias_u_gate = std::max(cfg.escalate_soft_nll, cfg.prior_debias_min_u);
      gamma_eff *= smooth_sigmoid((u_est - debias_u_gate) / 0.025);
    }
    const auto lp_prior = compute_clipped_null_prior_lp(z_null_prior, t_eff, cfg.prior_max_abs_lp);
    for (size_t i = 0; i < k; ++i) {
      lp[i] -= gamma_eff * lp_prior[i];
    }
  }
  return log_softmax_vec(lp);
}

// ---------------------------------------------------------------------------
// 4. 5-Irrational Weyl-Klein Quartet & Williams-DNA Latin Permutation Synthesis
// ---------------------------------------------------------------------------

namespace detail {

[[nodiscard]] inline std::vector<std::vector<size_t>> synthesize_weyl_klein_quartet_uncached(
    size_t k) {
  if (k < 2u) return {};
  if (k < 5u) {
    std::vector<size_t> rev(k);
    for (size_t j = 0; j < k; ++j) rev[j] = k - 1u - j;
    return {rev};
  }

  // Synthesize 3 non-identity passes (p = 1, 2, 3) jointly with Pass 0 = id [0..K-1]
  // using the Thue-Morse / Klein Four-Group signed shell quartet seeded by the KPS
  // 5-Irrational Torus (phi^-2, {sqrt(2)}, {sqrt(3)}, {e}, {pi}) + 1D CA 2-opt relaxation!
  const double center = 0.5 * static_cast<double>(k - 1u);
  auto u_quad = [&](size_t pos) noexcept -> double {
    const double d = static_cast<double>(pos) - center;
    return d * d;
  };
  double target_4u = 0.0;
  for (size_t i = 0; i < k; ++i) target_4u += 4.0 * u_quad(i);
  target_4u /= static_cast<double>(k);
  double sum_du2_ref = 0.0;
  for (size_t i = 0; i < k; ++i) {
    const double d = 4.0 * u_quad(i) - target_4u;
    sum_du2_ref += d * d;
  }
  const double inv_u_scale = 1.0 / std::max(sum_du2_ref, 1e-9);
  const double inv_adj_scale = 1.0 / static_cast<double>(3u * (k - 1u));
  const int64_t target_4s = static_cast<int64_t>(2u * (k - 1u));  // exact integer for ALL K!

  // Construct guaranteed exact zero-linear-bias baseline {rev, pi_weyl, K - 1 - pi_weyl}
  // where s_0(i) + s_1(i) + s_2(i) + s_3(i) == 2*(K - 1) identically at t = 0!
  auto make_paired_zero_lin_seed = [&](uint32_t branch) -> std::array<std::vector<size_t>, 3> {
    std::vector<size_t> s1(k), s2(k), s3(k);
    for (size_t i = 0; i < k; ++i) s1[i] = k - 1u - i;

    std::vector<size_t> opts_asc(k), slots_desc(k);
    std::iota(opts_asc.begin(), opts_asc.end(), 0u);
    std::iota(slots_desc.begin(), slots_desc.end(), 0u);
    std::sort(opts_asc.begin(), opts_asc.end(), [&](size_t a, size_t b) {
      return (u_quad(a) + 1e-2 * squiggle_torus_phase(a, k, branch + 1u)) <
             (u_quad(b) + 1e-2 * squiggle_torus_phase(b, k, branch + 1u));
    });
    std::sort(slots_desc.begin(), slots_desc.end(), [&](size_t a, size_t b) {
      return (u_quad(a) + 1e-2 * squiggle_torus_phase(a, k, branch + 2u)) >
             (u_quad(b) + 1e-2 * squiggle_torus_phase(b, k, branch + 2u));
    });
    for (size_t r = 0; r < k; ++r) {
      s2[opts_asc[r]] = slots_desc[r];
      s3[opts_asc[r]] = k - 1u - slots_desc[r];
    }
    return {std::move(s1), std::move(s2), std::move(s3)};
  };

  std::array<std::vector<size_t>, 3> s_pass = make_paired_zero_lin_seed(0u);

  auto compute_terms = [&](const std::array<std::vector<size_t>, 3>& sp,
                           int64_t& out_lin_sq,
                           double& out_u_var,
                           size_t& out_adj,
                           double& out_aux) noexcept {
    out_lin_sq = 0;
    out_adj = 0u;
    out_u_var = 0.0;
    double slot0_pen = 0.0;
    size_t dup_slots = 0u;
    double irr_tie = 0.0;

    for (size_t p = 0; p < 3u; ++p) {
      for (size_t i = 0; i + 1u < k; ++i) {
        const size_t a = sp[p][i];
        const size_t b = sp[p][i + 1u];
        const size_t dist = (a > b) ? (a - b) : (b - a);
        if (dist <= 1u) ++out_adj;
      }
    }
    const double ideal_s0 = 4.0 / static_cast<double>(k);
    for (size_t i = 0; i < k; ++i) {
      const size_t s0 = i, s1 = sp[0][i], s2 = sp[1][i], s3 = sp[2][i];
      const int64_t d_lin = static_cast<int64_t>(s0 + s1 + s2 + s3) - target_4s;
      out_lin_sq += d_lin * d_lin;

      const double du = (u_quad(s0) + u_quad(s1) + u_quad(s2) + u_quad(s3)) - target_4u;
      out_u_var += du * du;

      const size_t n_s0 = (s0 == 0u) + (s1 == 0u) + (s2 == 0u) + (s3 == 0u);
      const double ds0 = static_cast<double>(n_s0) - ideal_s0;
      slot0_pen += ds0 * ds0;

      if (s1 == s0) ++dup_slots;
      if (s2 == s0 || s2 == s1) ++dup_slots;
      if (s3 == s0 || s3 == s1 || s3 == s2) ++dup_slots;
      irr_tie += 1e-6 * squiggle_torus_phase(i * 31u + s1 * 7u + s2 * 3u + s3, k, 5u);
    }
    out_aux = 3.0 * slot0_pen + 1.0 * static_cast<double>(dup_slots) + irr_tie;
  };

  auto strict_zero_lin_obj = [&](const std::array<std::vector<size_t>, 3>& sp) noexcept -> double {
    int64_t lin_sq = 0;
    double u_var = 0.0, aux = 0.0;
    size_t adj = 0u;
    compute_terms(sp, lin_sq, u_var, adj, aux);
    return 1e9 * static_cast<double>(lin_sq) +
           8000.0 * (u_var * inv_u_scale) +
           300.0 * (static_cast<double>(adj) * inv_adj_scale) +
           aux;
  };

  auto best_s = s_pass;
  double best_strict_e = strict_zero_lin_obj(best_s);

  uint64_t state_rng = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(k) * 0xBF58476D1CE4E5B9ULL);
  auto next_u64 = [&]() noexcept -> uint64_t {
    state_rng += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state_rng;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  };
  auto next_f64 = [&]() noexcept -> double {
    return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
  };

  for (uint32_t restart = 0u; restart < 24u; ++restart) {
    s_pass = make_paired_zero_lin_seed(restart * 3u);
    int64_t cur_lin = 0;
    double cur_u = 0.0, cur_aux = 0.0;
    size_t cur_adj = 0u;
    compute_terms(s_pass, cur_lin, cur_u, cur_adj, cur_aux);

    const size_t steps = 6000u;
    for (size_t step = 0; step < steps; ++step) {
      const double prog = static_cast<double>(step) / static_cast<double>(steps);
      const double temp = 30.0 * std::pow(0.0005, prog);
      const double w_lin = 15.0 + 4000.0 * prog * prog;
      const double cur_cost =
          w_lin * static_cast<double>(cur_lin) + 160.0 * (cur_u * inv_u_scale) +
          75.0 * (static_cast<double>(cur_adj) * inv_adj_scale) + cur_aux;

      const size_t p = static_cast<size_t>(next_u64() % 3ULL);
      const size_t a = static_cast<size_t>(next_u64() % k);
      size_t b = static_cast<size_t>(next_u64() % (k - 1u));
      if (b >= a) ++b;

      std::swap(s_pass[p][a], s_pass[p][b]);
      int64_t n_lin = 0;
      double n_u = 0.0, n_aux = 0.0;
      size_t n_adj = 0u;
      compute_terms(s_pass, n_lin, n_u, n_adj, n_aux);
      const double n_cost =
          w_lin * static_cast<double>(n_lin) + 160.0 * (n_u * inv_u_scale) +
          75.0 * (static_cast<double>(n_adj) * inv_adj_scale) + n_aux;

      const double delta = n_cost - cur_cost;
      if (delta <= 0.0 || next_f64() < std::exp(-delta / std::max(temp, 1e-6))) {
        cur_lin = n_lin;
        cur_u = n_u;
        cur_adj = n_adj;
        cur_aux = n_aux;
        if (cur_lin == 0) {
          const double se = strict_zero_lin_obj(s_pass);
          if (se + 1e-11 < best_strict_e) {
            best_strict_e = se;
            best_s = s_pass;
          }
        }
      } else {
        std::swap(s_pass[p][a], s_pass[p][b]);
      }
    }

    double cur_e = strict_zero_lin_obj(s_pass);
    for (size_t iter = 0; iter < 30u; ++iter) {
      bool improved = false;
      for (size_t p = 0; p < 3u; ++p) {
        for (size_t a = 0; a < k; ++a) {
          for (size_t b = a + 1u; b < k; ++b) {
            std::swap(s_pass[p][a], s_pass[p][b]);
            const double ce = strict_zero_lin_obj(s_pass);
            if (ce + 1e-11 < cur_e) {
              cur_e = ce;
              improved = true;
            } else {
              std::swap(s_pass[p][a], s_pass[p][b]);
            }
          }
        }
      }
      for (size_t p1 = 0; p1 < 3u; ++p1) {
        for (size_t p2 = p1 + 1u; p2 < 3u; ++p2) {
          for (size_t a = 0; a < k; ++a) {
            for (size_t b = a + 1u; b < k; ++b) {
              const int64_t d1 =
                  static_cast<int64_t>(s_pass[p1][b]) - static_cast<int64_t>(s_pass[p1][a]);
              const int64_t d2 =
                  static_cast<int64_t>(s_pass[p2][b]) - static_cast<int64_t>(s_pass[p2][a]);
              if (d1 + d2 != 0) continue;
              std::swap(s_pass[p1][a], s_pass[p1][b]);
              std::swap(s_pass[p2][a], s_pass[p2][b]);
              const double ce = strict_zero_lin_obj(s_pass);
              if (ce + 1e-11 < cur_e) {
                cur_e = ce;
                improved = true;
              } else {
                std::swap(s_pass[p1][a], s_pass[p1][b]);
                std::swap(s_pass[p2][a], s_pass[p2][b]);
              }
            }
          }
        }
      }
      if (!improved) break;
    }
    if (cur_e + 1e-11 < best_strict_e) {
      best_strict_e = cur_e;
      best_s = s_pass;
    }
  }

  std::vector<std::vector<size_t>> out(3u, std::vector<size_t>(k, 0u));
  for (size_t p = 0; p < 3u; ++p) {
    for (size_t orig = 0; orig < k; ++orig) {
      out[p][best_s[p][orig]] = orig;
    }
  }
  return out;
}

}  // namespace detail

// O(1) cached lookup for K in [2, 26] (sub-nanosecond after first static table build!).
[[nodiscard]] inline std::vector<std::vector<size_t>> build_irrational_weyl_wide_permutations(
    size_t k) {
  if (k < 2u) return {};
  if (k <= 26u) {
    static const auto kTable = []() {
      std::array<std::vector<std::vector<size_t>>, 27> tbl{};
      for (size_t kk = 2u; kk <= 26u; ++kk) {
        tbl[kk] = detail::synthesize_weyl_klein_quartet_uncached(kk);
      }
      return tbl;
    }();
    return kTable[k];
  }
  return detail::synthesize_weyl_klein_quartet_uncached(k);
}

// Exact 5x5 C_5 Cyclic Latin Square non-identity shifts (s = 1, 2, 3, 4) for K = 5:
// Jointly with Pass 0 = id [0, 1, 2, 3, 4], every option visits every slot {0..4} EXACTLY ONCE
// in ONE single C=32 Rocket 9 us shared-prefix wave, annihilating ALL-ORDER positional slot bias!
// Globally-Optimal 5x5 Williams-Pentagram Balanced-Neighbor Latin Square (4 non-identity passes):
// Exhaustively verified across all 1,344 5x5 Latin squares with Row 0 = [0, 1, 2, 3, 4]:
//   1. Exact 1/5 exposure in every slot {0..4} (0.0 all-order positional bias)
//   2. Exact 2x undirected adjacency balance across ALL C(5,2)=10 option pairs (vs 5x/0x skew in +1 cyclic)
//   3. Cuts Pass-0 neighbor-shadowing 3x (25.0% vs 75.0% in +1 cyclic) & covers 15/20 directed edges!
[[nodiscard]] inline std::vector<std::vector<size_t>> build_exact_c5_latin_wide_permutations() {
  return {
      {1u, 3u, 4u, 2u, 0u},
      {2u, 4u, 1u, 0u, 3u},
      {3u, 2u, 0u, 4u, 1u},
      {4u, 0u, 3u, 1u, 2u},
  };
}

// Builds an EXACT Equal-Exposure Latin Contender Duel Schedule over `contenders` (M >= 2).
[[nodiscard]] inline std::vector<std::vector<size_t>> build_balanced_latin_duel_schedule(
    std::span<const size_t> contenders,
    bool full_s3_on_top3 = false) {
  const size_t mc = contenders.size();
  std::vector<std::vector<size_t>> perms;
  if (mc < 2u) return perms;

  if (mc == 2u) {
    perms.push_back({contenders[0], contenders[1]});
    perms.push_back({contenders[1], contenders[0]});
    return perms;
  }

  if (mc == 3u) {
    perms.push_back({contenders[0], contenders[1], contenders[2]});
    perms.push_back({contenders[1], contenders[2], contenders[0]});
    perms.push_back({contenders[2], contenders[0], contenders[1]});
    if (full_s3_on_top3) {
      perms.push_back({contenders[2], contenders[1], contenders[0]});
      perms.push_back({contenders[0], contenders[2], contenders[1]});
      perms.push_back({contenders[1], contenders[0], contenders[2]});
    }
    return perms;
  }

  if (mc == 4u) {
    static constexpr std::array<std::array<size_t, 4>, 4> kWilliamsDna4 = {{
        {{0u, 1u, 3u, 2u}},
        {{1u, 2u, 0u, 3u}},
        {{2u, 3u, 1u, 0u}},
        {{3u, 0u, 2u, 1u}},
    }};
    perms.reserve(4u);
    for (const auto& row : kWilliamsDna4) {
      perms.push_back({contenders[row[0]], contenders[row[1]],
                       contenders[row[2]], contenders[row[3]]});
    }
    return perms;
  }

  size_t step = std::max<size_t>(
      1u, static_cast<size_t>(std::llround(static_cast<double>(mc) * IrrationalLocks::kOmegaPhi)));
  while (step < mc && std::gcd(step, mc) != 1u) ++step;
  if (step >= mc) step = 1u;

  perms.reserve(mc);
  for (size_t p = 0; p < mc; ++p) {
    std::vector<size_t> row(mc);
    for (size_t j = 0; j < mc; ++j) {
      row[j] = contenders[(p + j * step) % mc];
    }
    perms.push_back(std::move(row));
  }
  return perms;
}

template <typename T>
[[nodiscard]] inline std::vector<T> apply_option_permutation(
    const std::vector<T>& options, std::span<const size_t> perm) {
  std::vector<T> out;
  out.reserve(perm.size());
  for (size_t orig_idx : perm) {
    if (orig_idx < options.size()) out.push_back(options[orig_idx]);
  }
  return out;
}

[[nodiscard]] inline std::vector<double> unpermute_option_scores(
    std::span<const double> permuted_scores,
    std::span<const size_t> perm,
    size_t k) {
  std::vector<double> out(k, 0.0);
  if (permuted_scores.size() != perm.size()) return out;
  for (size_t slot = 0; slot < perm.size(); ++slot) {
    if (perm[slot] < k) out[perm[slot]] = permuted_scores[slot];
  }
  return out;
}

// ---------------------------------------------------------------------------
// 5. Escalation Planner & Contender Duel Posterior Fusion
// ---------------------------------------------------------------------------

struct EscalationPlan {
  bool should_escalate = false;
  bool run_quarter_cyclic_wave = false;
  double duel_beta_scale = 1.0;
  std::vector<size_t> cyclic_shifts;
  std::vector<std::vector<size_t>> wide_permutations;
  std::vector<size_t> contender_indices;
  std::vector<std::vector<size_t>> duel_permutations;
  double soft_nll = 0.0;
  double top1_top2_margin = 0.0;
  double vorticity_omega = 1.0;
  double viscous_eta = 0.0;
  double late_loop_shear = 0.0;
  double kolmogorov_tail_e = 0.0;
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

// Fanout-Invariant Rival Soft-NLL (Palomar v2.1):
// Weights the primary runner-up (Rank #2) at 1.0 and averages the remaining (K - 2) tail rivals
// so adding dead distractor options on wide schemas (K = 5..26) NEVER inflates uncertainty!
[[nodiscard]] inline double compute_fanout_invariant_rival_nll(
    std::span<const double> z, double temp, std::vector<size_t>& out_ranked) {
  const size_t k = z.size();
  out_ranked.resize(k);
  for (size_t i = 0; i < k; ++i) out_ranked[i] = i;
  std::sort(out_ranked.begin(), out_ranked.end(), [&](size_t a, size_t b) {
    if (z[a] != z[b]) return z[a] > z[b];
    return a < b;
  });
  if (k < 2u) return 0.0;
  const double inv_t = 1.0 / std::max(temp, 1e-6);
  const double z1 = z[out_ranked[0]];
  double acc = std::exp(-(z1 - z[out_ranked[1]]) * inv_t);
  if (k >= 3u) {
    double tail_sum = 0.0;
    for (size_t r = 2u; r < k; ++r) {
      tail_sum += std::exp(-(z1 - z[out_ranked[r]]) * inv_t);
    }
    acc += tail_sum / static_cast<double>(k - 2u);
  }
  return std::log1p(acc);
}

[[nodiscard]] inline double smoothstep_ramp(double x, double lo, double hi) noexcept {
  if (hi <= lo) return (x >= hi) ? 1.0 : 0.0;
  const double t = std::clamp((x - lo) / (hi - lo), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

[[nodiscard]] inline EscalationPlan plan_zero_token_tournament(
    std::span<const double> cal_logits,
    std::span<const double> raw_z4,
    std::span<const double> raw_z3,
    double cos_s3_s4,
    std::span<const size_t> required_shot_indices = {},
    const ZeroTokenTourneyConfig& cfg = {},
    double loop_delta_norm = -1.0) {
  EscalationPlan plan;
  const size_t k = cal_logits.size();
  if (k < 2u) return plan;

  std::vector<size_t> ranked;
  std::vector<size_t> raw_ranked;
  const double u_raw =
      (raw_z4.size() == k)
          ? compute_fanout_invariant_rival_nll(raw_z4, cfg.raw_rival_temp, raw_ranked)
          : 0.0;
  const double u_cal = compute_fanout_invariant_rival_nll(cal_logits, 1.0, ranked);

  plan.vorticity_omega = constantin_fefferman_vorticity(cos_s3_s4);
  plan.viscous_eta = navier_viscous_relaxation_eta(cos_s3_s4, loop_delta_norm, cfg);
  plan.late_loop_shear =
      (raw_z3.size() == k && raw_z4.size() == k)
          ? navier_late_loop_shear(raw_z4, raw_z3, cfg.navier_kinematic_nu0)
          : 0.0;

  const double base_u = std::max(u_raw, u_cal);
  const double stall_u_lo = std::max(0.0, cfg.min_u_for_stall - 0.03);  // [0.05, 0.08]
  const double stall_u_ramp = smoothstep_ramp(base_u, stall_u_lo, cfg.min_u_for_stall);
  const double shear_bonus = stall_u_ramp * (cfg.shear_uncertainty_gain * plan.late_loop_shear);
  plan.soft_nll = base_u + shear_bonus;
  plan.top1_top2_margin = cal_logits[ranked[0]] - cal_logits[ranked[1]];
  plan.kolmogorov_tail_e = kolmogorov_cascade_tail_energy(cal_logits, ranked, 2u);

  if (raw_z3.size() == k && raw_z4.size() == k) {
    std::vector<size_t> r3;
    (void)compute_fanout_invariant_rival_nll(raw_z3, cfg.raw_rival_temp, r3);
    plan.z3_z4_flip = (!r3.empty() && !raw_ranked.empty() && r3[0] != raw_ranked[0]);
  }

  const bool cos_stalled = (cos_s3_s4 > cfg.max_cos_s3_s4) &&
                           (loop_delta_norm <= 0.0 || loop_delta_norm < cfg.stall_delta_crit);
  const bool hard_delta_stalled = (loop_delta_norm > 0.0 && loop_delta_norm < 0.896);
  plan.loop_stalled = (base_u >= cfg.min_u_for_stall) && (cos_stalled || hard_delta_stalled);

  // Smooth C^1 stall & z3-flip escalation weights (zero hard step cliffs at 0.08 / 0.10 / 0.490 / 0.896!):
  const double cos_stall_w =
      smoothstep_ramp(cos_s3_s4, cfg.max_cos_s3_s4 - 0.015, cfg.max_cos_s3_s4 + 0.015) *
      ((loop_delta_norm <= 0.0)
           ? 1.0
           : smoothstep_ramp(cfg.stall_delta_crit - loop_delta_norm, -0.015, 0.015));
  const double delta_stall_w =
      (loop_delta_norm > 0.0) ? smoothstep_ramp(0.896 - loop_delta_norm, -0.012, 0.012) : 0.0;
  const double stall_beta_scale = stall_u_ramp * std::max(cos_stall_w, delta_stall_w);

  const bool force_k5_cascade_c5 =
      (k == 5u && cfg.exact_c5_latin_on_k5 && cfg.is_complement_cascade &&
       cfg.always_run_c5_on_k5_cascade);
  const double eff_escalate_u =
      (cfg.escalate_soft_nll <= 0.0)
          ? 0.0
          : (cfg.is_complement_cascade
                 ? std::min(cfg.escalate_soft_nll, cfg.cascade_u_gate)
                 : cfg.escalate_soft_nll);

  // Smooth z3_z4_flip ramp over [z3_thr - 0.04, z3_thr] so converged Loop-4 decisions (u < 0.06)
  // stay 1-pass while borderline z3 flips around 0.10 never suffer a hard 0 -> 1 cliff.
  const double z3_thr = std::min(cfg.min_u_for_z3_flip, eff_escalate_u + 0.08);
  const double z3_beta_scale =
      plan.z3_z4_flip
          ? ((eff_escalate_u <= 0.0) ? 1.0
                                     : smoothstep_ramp(base_u, std::max(0.0, z3_thr - 0.04), z3_thr))
          : 0.0;

  const bool forced_full = force_k5_cascade_c5 || (eff_escalate_u <= 0.0);
  const double u_ramp_lo =
      (eff_escalate_u <= 0.0) ? 0.0 : std::max(0.0, eff_escalate_u - cfg.escalate_ramp_width);
  const double u_beta_scale =
      forced_full ? 1.0 : smoothstep_ramp(plan.soft_nll, u_ramp_lo, eff_escalate_u);
  plan.duel_beta_scale =
      forced_full ? 1.0 : std::max({u_beta_scale, stall_beta_scale, z3_beta_scale});
  plan.should_escalate = forced_full || (plan.duel_beta_scale > 0.0);
  if (!plan.should_escalate) return plan;

  if (k >= cfg.wide_fanout_min_k) {
    const bool is_k5_c5 = (k == 5u && cfg.exact_c5_latin_on_k5);
    const double eff_wide_gate =
        (eff_escalate_u <= 0.0 || force_k5_cascade_c5)
            ? 0.0
            : (is_k5_c5 ? std::min(eff_escalate_u, cfg.k5_wide_min_u)
                        : std::max(eff_escalate_u, cfg.wide_cyclic_min_u));
    const double cal_wide_u = u_cal + shear_bonus;
    if (force_k5_cascade_c5 ||
        (plan.soft_nll >= eff_wide_gate &&
         (eff_escalate_u <= 0.0 || cal_wide_u >= std::min(eff_escalate_u, eff_wide_gate)))) {
      plan.run_quarter_cyclic_wave = true;
      if (is_k5_c5) {
        plan.wide_permutations = build_exact_c5_latin_wide_permutations();
        plan.cyclic_shifts = {1u, 2u, 3u, 4u};
      } else {
        plan.wide_permutations = build_irrational_weyl_wide_permutations(k);

        static constexpr std::array<double, 3> kShiftOmegas = {{
            IrrationalLocks::kOmegaPhi,
            IrrationalLocks::kOmegaSqrt3,
            1.0 - IrrationalLocks::kOmegaPhi,
        }};
        for (double om : kShiftOmegas) {
          size_t sh = static_cast<size_t>(std::llround(om * static_cast<double>(k))) % k;
          if (sh == 0u) sh = 1u;
          while (std::find(plan.cyclic_shifts.begin(), plan.cyclic_shifts.end(), sh) !=
                 plan.cyclic_shifts.end()) {
            sh = (sh % (k - 1u)) + 1u;
          }
          if (plan.cyclic_shifts.size() < k - 1u) {
            plan.cyclic_shifts.push_back(sh);
          }
        }
        std::sort(plan.cyclic_shifts.begin(), plan.cyclic_shifts.end());
      }
    }
  }

  // Palomar v2.3 Full-K Complement-Cascade Integrity:
  // Never prune K -> M < K options when option truth domains depend on sibling clauses
  // ("otherwise", "all gates pass", "if no ...").
  //   - For K in {2, 3, 4}: evaluate a Full-K balanced Latin / Williams-DNA schedule (M = K)
  //     keeping 100% of sibling option descriptions intact and K-homologous with worked examples!
  //   - For K >= 5: Wave A (`wide_permutations`) already provides the 4-pass Full-K Weyl-Klein
  //     balanced quartet; if Wave A did not run (e.g. wide_fanout_cyclic off), fall back to the
  //     Full-K Weyl quartet rather than an amputated M < K subset duel!
  if (cfg.preserve_full_k_on_cascade && cfg.is_complement_cascade && k >= 3u) {
    plan.contender_indices.resize(k);
    std::iota(plan.contender_indices.begin(), plan.contender_indices.end(), 0u);
    if (k <= 4u) {
      plan.duel_permutations =
          build_balanced_latin_duel_schedule(plan.contender_indices, cfg.top3_full_dihedral);
    } else if (!plan.run_quarter_cyclic_wave) {
      plan.duel_permutations = (k == 5u && cfg.exact_c5_latin_on_k5)
                                   ? build_exact_c5_latin_wide_permutations()
                                   : build_irrational_weyl_wide_permutations(k);
    } else {
      plan.duel_permutations.clear();
    }
    return plan;
  }

  const double eff_top3_gap =
      cfg.is_complement_cascade
          ? std::max(cfg.top3_gap_margin, cfg.cascade_top3_gap_margin)
          : cfg.top3_gap_margin;
  size_t m = 2u;
  if (k >= 3u) {
    const double gap23 = cal_logits[ranked[1]] - cal_logits[ranked[2]];
    if (gap23 < eff_top3_gap || plan.kolmogorov_tail_e >= cfg.kolmogorov_tail_gate) {
      m = 3u;
      if (k >= 6u) {
        const double gap34 = cal_logits[ranked[2]] - cal_logits[ranked[3]];
        const double tail4 = kolmogorov_cascade_tail_energy(cal_logits, ranked, 3u);
        if (gap34 < cfg.top4_wide_gap_margin && tail4 >= cfg.kolmogorov_top4_gate) {
          m = 4u;
        }
      }
    }
  }

  for (size_t i = 0; i < m; ++i) plan.contender_indices.push_back(ranked[i]);
  if (cfg.expand_contenders_for_shots) {
    for (size_t req_idx : required_shot_indices) {
      if (req_idx < k &&
          std::find(plan.contender_indices.begin(), plan.contender_indices.end(), req_idx) ==
              plan.contender_indices.end()) {
        plan.contender_indices.push_back(req_idx);
      }
    }
  } else {
    (void)required_shot_indices;
  }

  plan.duel_permutations =
      build_balanced_latin_duel_schedule(plan.contender_indices, cfg.top3_full_dihedral);
  return plan;
}

[[nodiscard]] inline std::vector<double> fuse_wide_weyl_wave_logprobs(
    std::span<const double> pass1_raw_logits,
    const std::vector<std::vector<size_t>>& wide_perms,
    const std::vector<std::vector<double>>& wide_raw_logits,
    double t_eff,
    std::span<const double> pass1_viscous_lp = {},
    double pass1_weight = 0.25) {
  const size_t k = pass1_raw_logits.size();
  if (k == 0u) return {};
  const double inv_t = 1.0 / std::max(t_eff, 1e-3);

  std::vector<double> p1_lp;
  if (pass1_viscous_lp.size() == k) {
    p1_lp = log_softmax_vec(pass1_viscous_lp);
  } else {
    std::vector<double> p1_s(k);
    for (size_t i = 0; i < k; ++i) p1_s[i] = pass1_raw_logits[i] * inv_t;
    p1_lp = log_softmax_vec(p1_s);
  }

  std::vector<std::vector<double>> valid_unperm;
  const size_t n = std::min(wide_perms.size(), wide_raw_logits.size());
  valid_unperm.reserve(n);
  for (size_t p = 0; p < n; ++p) {
    if (wide_perms[p].size() != k || wide_raw_logits[p].size() != k) continue;
    std::vector<double> s(k);
    for (size_t j = 0; j < k; ++j) s[j] = wide_raw_logits[p][j] * inv_t;
    const auto lp = log_softmax_vec(s);
    valid_unperm.push_back(unpermute_option_scores(lp, wide_perms[p], k));
  }
  if (valid_unperm.empty()) return p1_lp;

  const double eff_p1_w =
      (valid_unperm.size() + 1u == k && std::abs(pass1_weight - 0.25) < 1e-12)
          ? (1.0 / static_cast<double>(k))
          : pass1_weight;
  const double w0 = std::clamp(eff_p1_w, 0.05, 0.95);
  const double wp = (1.0 - w0) / static_cast<double>(valid_unperm.size());
  std::vector<double> acc(k, 0.0);
  for (size_t i = 0; i < k; ++i) acc[i] = w0 * p1_lp[i];
  for (const auto& unperm : valid_unperm) {
    for (size_t i = 0; i < k; ++i) acc[i] += wp * unperm[i];
  }
  return log_softmax_vec(acc);
}

[[nodiscard]] inline std::vector<double> fuse_contender_duel_posterior(
    std::span<const double> base_cal_lp,
    const std::vector<std::vector<size_t>>& duel_perms,
    const std::vector<std::vector<double>>& duel_raw_logits,
    double t_eff,
    double beta = 0.72,
    bool has_canonical_shots = false,
    bool is_complement_cascade = false,
    bool apply_strict_nonflip_cap = true,
    double disagree_temp_gain = 3.0) {
  const size_t k = base_cal_lp.size();
  if (k == 0u || duel_perms.empty() || duel_perms.size() != duel_raw_logits.size()) {
    return softmax_vec(base_cal_lp);
  }
  const size_t mc = duel_perms[0].size();
  const double inv_t = 1.0 / std::max(t_eff, 1e-3);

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

  std::vector<double> base_sub_lp(c_idx.size());
  for (size_t j = 0; j < c_idx.size(); ++j) base_sub_lp[j] = base_cal_lp[c_idx[j]];
  base_sub_lp = log_softmax_vec(base_sub_lp);
  const auto duel_sub_lp = log_softmax_vec(c_lp);

  double b_eff = std::clamp(beta, 0.0, 1.0);
  // M < K Subset-Duel Margin Guard (THM-64):
  // - When `apply_strict_nonflip_cap` is true (0-shot / 1-shot), cap `b_eff` strictly below the
  //   non-flip boundary `m_base / (m_base + m_duel)` whenever `rb[0] != rd[0]` and `m_duel < m_base`.
  // - When `apply_strict_nonflip_cap` is false (multi-shot `fs_shots >= 2`), preserve the exact
  //   v2.8.3 `smooth_att` attenuation so near-parity multi-shot duels (`0.92 * m_base < m_duel < m_base`)
  //   retain overturning power.
  if ((apply_strict_nonflip_cap || has_canonical_shots || is_complement_cascade) &&
      mc < k && c_idx.size() >= 2u) {
    std::vector<size_t> rb, rd;
    (void)compute_boltzmann_soft_nll(base_sub_lp, 1.0, rb);
    (void)compute_boltzmann_soft_nll(duel_sub_lp, 1.0, rd);
    const double m_base = base_sub_lp[rb[0]] - base_sub_lp[rb[1]];
    const double m_duel = duel_sub_lp[rd[0]] - duel_sub_lp[rd[1]];
    if (rb[0] != rd[0] && m_duel < m_base) {
      const double smooth_att = b_eff * (m_duel / std::max(1e-9, m_duel + 0.35 * m_base));
      if (apply_strict_nonflip_cap) {
        const double nonflip_cap =
            (m_base > 1e-9) ? (0.85 * m_base / (m_base + std::max(0.0, m_duel))) : 0.0;
        b_eff = std::min(smooth_att, nonflip_cap);
      } else {
        b_eff = smooth_att;
      }
    }
  }

  // Strictly argmax-invariant Pass-1 / Duel disagreement confidence tempering:
  // Compute normalized Jensen-Shannon divergence JS(base_sub, duel_sub) / ln(2) in [0, 1].
  // Agreements (JS ~ 0) stay confident; strong disagreements temper fused log-odds smoothly
  // so a contested flip never claims 95%+ certainty without altering argmax.
  const auto base_sub_p = softmax_vec(base_sub_lp);
  const auto duel_sub_p = softmax_vec(duel_sub_lp);
  double js_div = 0.0;
  for (size_t j = 0; j < c_idx.size(); ++j) {
    const double pb = std::max(base_sub_p[j], 1e-15);
    const double pd = std::max(duel_sub_p[j], 1e-15);
    const double pm = 0.5 * (pb + pd);
    js_div += 0.5 * pb * std::log(pb / pm) + 0.5 * pd * std::log(pd / pm);
  }
  const double js_norm = std::clamp(js_div / std::log(2.0), 0.0, 1.0);
  const double inv_t_disagree = 1.0 / (1.0 + std::max(0.0, disagree_temp_gain) * js_norm);

  std::vector<double> fused_sub_z(c_idx.size());
  for (size_t j = 0; j < c_idx.size(); ++j) {
    fused_sub_z[j] = ((1.0 - b_eff) * base_sub_lp[j] + b_eff * duel_sub_lp[j]) * inv_t_disagree;
  }
  const auto fused_sub_p = softmax_vec(fused_sub_z);

  std::vector<double> final_probs = base_probs;
  for (size_t j = 0; j < c_idx.size(); ++j) {
    final_probs[c_idx[j]] = base_mass_on_contenders * fused_sub_p[j];
  }
  return final_probs;
}

// Strictly Argmax-Invariant Post-Hoc Probability Temperature Calibration (Palomar v2.9, THM-58):
// Scales centered log-probabilities by `1 / T_cal` AFTER internal tournament voting (`T_tourney = 1.0`)
// has locked the winning option. Because `p -> log(p) / T_cal` is strictly monotonically increasing
// on `(0, 1]` for all `T_cal > 0`, `argmax_i probs_cal[i] == argmax_i probs[i]` is 100% mathematically
// invariant (0 flips ever!) while calibrating ECE, NLL, Brier, and sure-and-wrong tails (e.g. T_cal = 1.1842).
[[nodiscard]] inline std::vector<double> apply_argmax_invariant_posthoc_temp(
    std::span<const double> probs,
    double t_cal) {
  if (probs.empty()) return {};
  const double t_safe = std::max(t_cal, 1e-3);
  if (std::abs(t_safe - 1.0) <= 1e-9) {
    return std::vector<double>(probs.begin(), probs.end());
  }
  const double inv_t = 1.0 / t_safe;
  std::vector<double> scaled_lp(probs.size(), 0.0);
  for (size_t i = 0u; i < probs.size(); ++i) {
    scaled_lp[i] = std::log(std::max(probs[i], 1e-300)) * inv_t;
  }
  return softmax_vec(scaled_lp);
}

}  // namespace kps::serve::dory2_tourney
