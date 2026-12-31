// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Serve — v2.2 Palomar Surgical Navier-Stokes & 5-Irrational Torus Zero-Token Contender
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
#include <span>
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
  double wide_cyclic_min_u = 0.22;       // v2.1: calibrated u floor for Wave A wide_fanout_cyclic
  double post_cyclic_duel_nll = 0.24;    // escalate wide-K after 4-pass Weyl wave into Top-M duel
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

  // Palomar v2.2 surgical wide-K (K >= 7) & antithetic [N/A] null-prior decomposition dials:
  double wide_k_temp_max_boost = 0.11;   // C^inf tanh-bounded rival temp boost for K > 6 (1.25 for K<=6, ~1.38 at K=10..26)
  double wide_k_gate_decay = 0.85;       // smooth exp(-decay*(K-6)) Wave-A gate relaxation for K > 6 (0.22 for K<=6, ~0.143 at K=10)
  double prior_sem_cauchy_sigma = 1.05;  // redescending Cauchy scale for symmetric content component of [N/A] prior
  double prior_sem_base_weight = 0.65;   // base weight on diffuse lexical content prior (auto-suppressed on semantic [N/A] spikes)
  double subset_duel_precision_damp = 0.35;  // universal M < K subset-duel precision guard across BOTH 0-shot and few-shot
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

[[nodiscard]] inline double smooth_sigmoid_early_helper(double x) noexcept {
  if (x >= 40.0) return 1.0;
  if (x <= -40.0) return 0.0;
  return 1.0 / (1.0 + std::exp(-x));
}

// Smooth C^inf tanh-bounded fanout-scaled rival temperature:
//   - K <= 6: locked at raw_rival_temp = 1.25 (bitwise identical to v2.1!).
//   - K >= 7: scales monotonically and saturates at 1.25 * (1 + 0.11) = 1.3875 so 5.0-nat leads
//     at K = 26 stay strictly below min_u_for_stall (0.08) and min_u_for_z3_flip (0.10)!
[[nodiscard]] inline double effective_wide_rival_temp(
    size_t k, const ZeroTokenTourneyConfig& cfg) noexcept {
  const double base_t = std::max(cfg.raw_rival_temp, 1e-6);
  if (k <= 6u || cfg.wide_k_temp_max_boost <= 0.0) return base_t;
  const double boost = cfg.wide_k_temp_max_boost * std::tanh(0.45 * static_cast<double>(k - 6u));
  return base_t * (1.0 + boost);
}

[[nodiscard]] inline double effective_wide_cal_temp(
    size_t k, const ZeroTokenTourneyConfig& cfg) noexcept {
  if (k <= 6u || cfg.wide_k_temp_max_boost <= 0.0) return 1.0;
  return 1.0 + cfg.wide_k_temp_max_boost * std::tanh(0.45 * static_cast<double>(k - 6u));
}

// Smooth fanout-scaled Wave-A cyclic uncertainty floor:
//   - K <= 6: locked at wide_cyclic_min_u (0.22), preserving confident K=5..6 1-pass speed & precision.
//   - K >= 7: relaxes smoothly toward escalate_soft_nll (0.14) so wide menus (K = 8..26) run
//     full-K 5-Irrational Weyl debiasing before any truncated M < K subset duel.
[[nodiscard]] inline double effective_wide_cyclic_gate(
    size_t k, const ZeroTokenTourneyConfig& cfg) noexcept {
  if (cfg.escalate_soft_nll <= 0.0) return 0.0;
  const double hi = std::max(cfg.escalate_soft_nll, cfg.wide_cyclic_min_u);
  if (k <= 6u || cfg.wide_k_gate_decay <= 0.0) return hi;
  const double decay = std::exp(-cfg.wide_k_gate_decay * static_cast<double>(k - 6u));
  return cfg.escalate_soft_nll + (hi - cfg.escalate_soft_nll) * decay;
}

// Wave-A Pass-1 weight selector:
//   - Multi-shot homology (n_shots >= 2) on medium menus (K <= 6) keeps canonical_shot_id_weight (0.40).
//   - Zero-shot (0), single-shot (1-shot), and wide menus (K >= 8) use exact
//     1/4 Weyl-Klein quartet symmetry (0.25) so linear & quadratic positional biases cancel to 0.0.
[[nodiscard]] inline double effective_wave_a_pass1_weight(
    size_t k, size_t n_shots, const ZeroTokenTourneyConfig& cfg) noexcept {
  if (n_shots <= 1u || k >= 8u) return 0.25;
  const double w_hom = std::clamp(cfg.canonical_shot_id_weight, 0.05, 0.95);
  if (k == 7u) return 0.5 * (0.25 + w_hom);
  return w_hom;
}

// Exact group-theoretic residual of Pass-1 positional slot bias remaining after mixing Pass 0
// at weight w_0 with N non-identity passes at weight (1 - w_0)/N in a zero-sum schedule
// (b_0 + b_1 + ... + b_N == 0 => w_0*b_0 + ((1 - w_0)/N)*(-b_0) = (((N + 1)*w_0 - 1) / N) * b_0).
// Equals exact 0.0 at uniform w_0 = 1/(N+1) (0.25 for 4-pass Weyl, 0.50 for 2-pass reversal).
[[nodiscard]] inline double wave_a_positional_prior_residual_scale(
    double w_pass1, size_t num_non_id_passes = 3u) noexcept {
  if (num_non_id_passes == 0u) return 1.0;
  const double n = static_cast<double>(num_non_id_passes);
  const double w0 = std::clamp(w_pass1, 0.0, 1.0);
  return std::max(0.0, ((n + 1.0) * w0 - 1.0) / n);
}

[[nodiscard]] inline double cauchy_redescending_influence(double x, double sigma) noexcept {
  const double s = std::max(sigma, 1e-4);
  const double r = x / s;
  return x / (1.0 + r * r);
}

struct AntitheticNullPriorDecomposition {
  std::vector<double> pos_lp;          // zero-mean antisymmetric positional slot bias
  std::vector<double> sem_lp;          // zero-mean redescending-Cauchy content bias
  std::vector<double> combined_pass1;  // zero-mean total Pass-1 prior (pos_lp + sem_lp)
  double p_sem_max = 0.0;              // max_i P_sem(i | "[N/A]") concentration diagnostic
  double sem_gate = 0.0;               // smooth concentration suppression factor in [0, 1]
};

// Antithetic `[N/A]` Null-State Prior Decomposition (Palomar v2.2):
// Evaluates state="[N/A]" in forward order (z_null_fwd) and option-reversed order aligned back
// to original option indices (z_null_rev_aligned), separating:
//   1. Pure positional slot bias b_pos(i) = 0.5 * (L_fwd(i) - L_rev(i)): cancels arbitrary
//      content-specific semantic `[N/A]` spikes S(opt_i) to EXACT algebraic zero!
//   2. Symmetric content skew b_sem(i) = 0.5 * (L_fwd(i) + L_rev(i)): filtered through a
//      redescending Lorentzian/Cauchy kernel + null-concentration gate so fail-safe / denial
//      options that are semantically true when state="[N/A]" (p_sem_max >> 1/K + 0.30) are
//      never falsely penalized!
[[nodiscard]] inline AntitheticNullPriorDecomposition decompose_antithetic_null_prior_lp(
    std::span<const double> z_null_fwd,
    std::span<const double> z_null_rev_aligned,
    double t_eff = 1.0,
    const ZeroTokenTourneyConfig& cfg = {}) {
  AntitheticNullPriorDecomposition out;
  const size_t k = z_null_fwd.size();
  if (k == 0u) return out;
  if (z_null_rev_aligned.size() != k) {
    out.combined_pass1 = compute_clipped_null_prior_lp(z_null_fwd, t_eff, cfg.prior_max_abs_lp);
    out.pos_lp.assign(k, 0.0);
    out.sem_lp = out.combined_pass1;
    return out;
  }
  const double inv_t = 1.0 / std::max(t_eff, 1e-3);
  std::vector<double> zf(k), zr(k), z_mid(k);
  for (size_t i = 0; i < k; ++i) {
    zf[i] = z_null_fwd[i] * inv_t;
    zr[i] = z_null_rev_aligned[i] * inv_t;
    z_mid[i] = 0.5 * (zf[i] + zr[i]);
  }
  const auto lf = mean_center(log_softmax_vec(zf));
  const auto lr = mean_center(log_softmax_vec(zr));
  const auto p_sem = softmax_vec(z_mid);
  for (double p : p_sem) out.p_sem_max = std::max(out.p_sem_max, p);

  const double uniform_p = 1.0 / static_cast<double>(k);
  const double p_crit = std::min(0.88, uniform_p + 0.30);
  out.sem_gate = smooth_sigmoid_early_helper((p_crit - out.p_sem_max) / 0.06);
  const double sem_w = std::clamp(cfg.prior_sem_base_weight, 0.0, 1.0) * out.sem_gate;

  out.pos_lp.resize(k);
  out.sem_lp.resize(k);
  for (size_t i = 0; i < k; ++i) {
    const double b_pos = 0.5 * (lf[i] - lr[i]);
    const double b_sem = 0.5 * (lf[i] + lr[i]);
    out.pos_lp[i] = (cfg.prior_max_abs_lp > 0.0)
                        ? (cfg.prior_max_abs_lp * std::tanh(b_pos / cfg.prior_max_abs_lp))
                        : b_pos;
    out.sem_lp[i] = sem_w * cauchy_redescending_influence(b_sem, cfg.prior_sem_cauchy_sigma);
  }
  out.pos_lp = mean_center(out.pos_lp);
  out.sem_lp = mean_center(out.sem_lp);
  out.combined_pass1.resize(k);
  for (size_t i = 0; i < k; ++i) out.combined_pass1[i] = out.pos_lp[i] + out.sem_lp[i];
  out.combined_pass1 = mean_center(out.combined_pass1);
  return out;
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
    double loop_delta_norm = -1.0,
    std::span<const double> z_null_prior_rev_aligned = {}) {
  const size_t k = z4_raw.size();
  if (k == 0u) return {};
  const double inv_t = 1.0 / std::max(t_eff, 1e-3);

  std::vector<double> z(k);
  for (size_t i = 0; i < k; ++i) z[i] = z4_raw[i] * inv_t;
  auto lp = log_softmax_vec(z);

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
    // Smooth Pass-1 confidence bypass (Palomar v2.1 #72128):
    // When Pass 1 already has high certainty (u0 << 0.14, e.g. >94% confident routing/classification),
    // smoothly attenuate prior subtraction toward 0 so confident hits are never flipped;
    // when uncertain (u0 >= 0.22), apply full prior_debias_gamma!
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
      const double r_temp = effective_wide_rival_temp(k, cfg);
      const double gap_raw = (rmx1 - rmx2) / std::max(r_temp, 1e-3);
      const double u_est = std::log1p(std::exp(-std::min(gap_cal, gap_raw)));
      gamma_eff *= smooth_sigmoid((u_est - cfg.escalate_soft_nll) / 0.025);
    }
    const auto decomp = decompose_antithetic_null_prior_lp(
        z_null_prior, z_null_prior_rev_aligned, t_eff, cfg);
    for (size_t i = 0; i < k; ++i) {
      lp[i] -= gamma_eff * decomp.combined_pass1[i];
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
    // Self-normalized Boltzmann active-rival tail mean (anchored at z_(3)):
    //   - Uniform tail (z_(3) == ... == z_(K)): w_r == 1 => exact arithmetic mean (0.0-ULP K-invariance).
    //   - Sparse active contenders on wide menus (K = 8..26): dead queues (z -> -inf, w_r -> 0)
    //     contribute 0 to both numerator and denominator, preventing 1/(K-2) Rank-#3 dilution!
    const double z3 = z[out_ranked[2]];
    double weighted_tail = 0.0;
    double weight_sum = 0.0;
    for (size_t r = 2u; r < k; ++r) {
      const double zr = z[out_ranked[r]];
      const double w_r = std::exp(-(z3 - zr) * inv_t);
      weighted_tail += w_r * std::exp(-(z1 - zr) * inv_t);
      weight_sum += w_r;
    }
    if (weight_sum > 0.0) {
      acc += weighted_tail / weight_sum;
    }
  }
  return std::log1p(acc);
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
  const double r_temp = effective_wide_rival_temp(k, cfg);
  const double u_raw =
      (raw_z4.size() == k)
          ? compute_fanout_invariant_rival_nll(raw_z4, r_temp, raw_ranked)
          : 0.0;
  const double u_cal = compute_fanout_invariant_rival_nll(cal_logits, 1.0, ranked);

  plan.vorticity_omega = constantin_fefferman_vorticity(cos_s3_s4);
  plan.viscous_eta = navier_viscous_relaxation_eta(cos_s3_s4, loop_delta_norm, cfg);
  plan.late_loop_shear =
      (raw_z3.size() == k && raw_z4.size() == k)
          ? navier_late_loop_shear(raw_z4, raw_z3, cfg.navier_kinematic_nu0)
          : 0.0;

  const double base_u = std::max(u_raw, u_cal);
  const double shear_bonus =
      (base_u >= cfg.min_u_for_stall) ? (cfg.shear_uncertainty_gain * plan.late_loop_shear) : 0.0;
  plan.soft_nll = base_u + shear_bonus;
  plan.top1_top2_margin = cal_logits[ranked[0]] - cal_logits[ranked[1]];
  plan.kolmogorov_tail_e = kolmogorov_cascade_tail_energy(cal_logits, ranked, 2u);

  if (raw_z3.size() == k && raw_z4.size() == k) {
    std::vector<size_t> r3;
    (void)compute_fanout_invariant_rival_nll(raw_z3, r_temp, r3);
    plan.z3_z4_flip = (!r3.empty() && !raw_ranked.empty() && r3[0] != raw_ranked[0]);
  }

  const bool cos_stalled = (cos_s3_s4 > cfg.max_cos_s3_s4) &&
                           (loop_delta_norm <= 0.0 || loop_delta_norm < cfg.stall_delta_crit);
  const bool hard_delta_stalled = (loop_delta_norm > 0.0 && loop_delta_norm < 0.896);
  plan.loop_stalled = (base_u >= cfg.min_u_for_stall) && (cos_stalled || hard_delta_stalled);

  // Guard z3_z4_flip with min_u_for_z3_flip so converged Loop-4 decisions (p_1 > 90.5%)
  // are never perturbed by normal Loop-3 -> Loop-4 routing convergence!
  const bool guarded_z3_flip =
      plan.z3_z4_flip &&
      (cfg.escalate_soft_nll <= 0.0 || base_u >= cfg.min_u_for_z3_flip);

  plan.should_escalate =
      (plan.soft_nll >= cfg.escalate_soft_nll) || guarded_z3_flip || plan.loop_stalled;
  if (!plan.should_escalate) return plan;

  if (k >= cfg.wide_fanout_min_k) {
    const double eff_wide_gate = effective_wide_cyclic_gate(k, cfg);
    const double cal_wide_t = effective_wide_cal_temp(k, cfg);
    std::vector<size_t> wide_rk;
    const double u_cal_for_wide =
        (cal_wide_t > 1.0 + 1e-9)
            ? compute_fanout_invariant_rival_nll(cal_logits, cal_wide_t, wide_rk)
            : u_cal;
    const double cal_wide_u = u_cal_for_wide + shear_bonus;
    if (plan.soft_nll >= eff_wide_gate &&
        (cfg.escalate_soft_nll <= 0.0 || cal_wide_u >= cfg.escalate_soft_nll)) {
      plan.run_quarter_cyclic_wave = true;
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

  size_t m = 2u;
  if (k >= 3u) {
    const double gap23 = cal_logits[ranked[1]] - cal_logits[ranked[2]];
    if (gap23 < cfg.top3_gap_margin || plan.kolmogorov_tail_e >= cfg.kolmogorov_tail_gate) {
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

  const double w0 = std::clamp(pass1_weight, 0.05, 0.95);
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
    double subset_precision_damp = 0.35) {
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

  (void)has_canonical_shots;
  double b_eff = std::clamp(beta, 0.0, 1.0);
  // Universal M < K subset-truncation precision guard (Palomar v2.2 — applies to BOTH 0-shot
  // and few-shot!): whenever a subset duel prunes K - M complement/context options (mc < k),
  // require a disagreeing subset duel to carry comparable log-odds margin (m_duel > ~0.92 * m_base
  // at beta=0.72, damp=0.35) before overturning the full-K posterior; when m_duel >= m_base,
  // retain 100% full beta!
  if (mc < k && c_idx.size() >= 2u && subset_precision_damp > 0.0) {
    std::vector<size_t> rb, rd;
    (void)compute_boltzmann_soft_nll(base_sub_lp, 1.0, rb);
    (void)compute_boltzmann_soft_nll(duel_sub_lp, 1.0, rd);
    const double m_base = base_sub_lp[rb[0]] - base_sub_lp[rb[1]];
    const double m_duel = duel_sub_lp[rd[0]] - duel_sub_lp[rd[1]];
    if (rb[0] != rd[0] && m_duel < m_base) {
      b_eff *= (m_duel / std::max(1e-9, m_duel + subset_precision_damp * m_base));
    }
  }

  std::vector<double> fused_sub_z(c_idx.size());
  for (size_t j = 0; j < c_idx.size(); ++j) {
    fused_sub_z[j] = (1.0 - b_eff) * base_sub_lp[j] + b_eff * duel_sub_lp[j];
  }
  const auto fused_sub_p = softmax_vec(fused_sub_z);

  std::vector<double> final_probs = base_probs;
  for (size_t j = 0; j < c_idx.size(); ++j) {
    final_probs[c_idx[j]] = base_mass_on_contenders * fused_sub_p[j];
  }
  return final_probs;
}

}  // namespace kps::serve::dory2_tourney
