// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Natural-Form Extensions for Dory 2.0 Sturmian FITQ2 & Annul Engines:
//   1. Chlorophyll Light-Harvesting Pigment Funnel + Golden-Angle Phyllotaxis (137.508 deg)
//      with B-DNA Major/Minor Groove GDP-vs-MLP Antiphase & 10.618-step Helical Ring Pitch.
//   2. 1D Deterministic Cellular Automaton (CA) Iso-Budget Bank Relaxation over Cut-1-Bank
//      (annihilates back-to-back low-bit valleys across L0..51 & circular L37<->L14 seam in <2 ms).
//   3. DNA Double-Helix Complementary Antiparallel Residual Strand:
//      Zero-LAPACK Block-128 H^(1/2)-Whitened Subspace SVD (~6-11 MiB rank-32 BF16 across top-15
//      outlier matrices vs ~150-253 MiB Q8_0, filling the 3.50 -> 8.50 bpw pigment gap at
//      3.60-3.83 bpw with ZERO new GPU kernels!).
//   4. Self-Calibrating (SC) Block-128 Student-Activation Ridge Drift Healing:
//      Closed-form Cholesky compensation `W_SC,b = W_b * C_{tx,b} * (H_hat,b + lambda I)^{-1}`
//      cancelling accumulated upstream quantization drift `X_hat - X` before primary/Helix fitting.
//
// Pure C++20, zero external dependencies, 100% Apache-2.0 clean-room.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kps::keel::dory2_natural_forms {

// ============================================================================
// 0. Fundamental Natural Constants (Golden Ratio, Golden Angle, B-DNA Pitch)
// ============================================================================

inline constexpr double kPhi = 1.6180339887498948482;          // (1 + sqrt(5)) / 2
inline constexpr double kInvPhi = 0.6180339887498948482;       // 1 / phi = phi - 1
inline constexpr double kGoldenAngleTurn = 0.38196601125010515; // 1 / phi^2 = 137.507764 deg / 360 deg
inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kTwoPi = 6.28318530717958647692;
inline constexpr double kDnaHelixPitch = 10.0 + kInvPhi;        // ~10.618 bp/turn
inline constexpr double kDnaGrooveOffsetTurn = 4.0 / 7.0;       // ~205.7 deg major/minor groove asymmetry

inline double positive_frac(double x) noexcept {
  return x - std::floor(x);
}

inline std::uint16_t f32_to_bf16_rne(float f) noexcept {
  std::uint32_t u = 0u;
  std::memcpy(&u, &f, 4u);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<std::uint16_t>((u >> 16u) | 0x0040u);
  }
  const std::uint32_t lsb = (u >> 16u) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<std::uint16_t>(u >> 16u);
}

inline float bf16_to_f32(std::uint16_t b) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, 4u);
  return f;
}

// ============================================================================
// 1. Chlorophyll Pigment Funnel + Golden-Angle Phyllotaxis + DNA Groove Phase
// ============================================================================

struct ChlorophyllFunnelParams {
  double loop_reaction_boost = 1.18;  // Calibrated from Wave A (1.60 starved L0..13; 1.15-1.20 optimal)
  double seam_gateway_boost = 1.10;   // L14 entry & L37 exit of recurrent ring
  double phyllotaxis_eps = 0.18;      // Golden-angle staggered amplitude
  double dna_helix_eps = 0.08;        // 10.618-bp helical ring twist amplitude
};

inline double chlorophyll_funnel_layer_modulation(
    std::int32_t layer,
    std::string_view layer_type,
    std::int32_t n_input = 14,
    std::int32_t n_recurrent = 24,
    std::int32_t n_total = 52,
    const ChlorophyllFunnelParams& p = {}) noexcept {
  if (layer < 0 || layer >= n_total) return 1.0;

  const double groove_shift = (layer_type == "mlp") ? kDnaGrooveOffsetTurn
                            : (layer_type == "full_attention") ? 0.25
                            : 0.0;
  const double golden_raw = positive_frac(static_cast<double>(layer + 1) * kGoldenAngleTurn + groove_shift);
  const double parity_centered = ((layer & 1) == 0)
                                     ? (0.5 + 0.5 * golden_raw)
                                     : (0.5 - 0.5 * (1.0 - golden_raw));
  const double phyllo = 1.0 + p.phyllotaxis_eps * (parity_centered - 0.5);

  double envelope = 1.0;
  if (layer < n_input) {
    if (layer == 0) {
      envelope = 1.14;
    } else {
      const double u = static_cast<double>(layer) / static_cast<double>(std::max(1, n_input - 1));
      envelope = 1.00 + 0.08 * (u * u);
    }
  } else if (layer < n_input + n_recurrent) {
    const std::int32_t ring_pos = layer - n_input;
    const bool is_seam = (ring_pos == 0 || ring_pos + 1 == n_recurrent);
    const double seam = is_seam ? p.seam_gateway_boost : 1.0;
    const double helix_angle = kTwoPi * static_cast<double>(ring_pos) / kDnaHelixPitch +
                               ((layer_type == "mlp") ? kPi : 0.0);
    const double helix_mod = 1.0 + p.dna_helix_eps * std::cos(helix_angle);
    envelope = p.loop_reaction_boost * seam * helix_mod;
  } else {
    const std::int32_t out_pos = layer - (n_input + n_recurrent);
    const std::int32_t n_out = std::max(1, n_total - (n_input + n_recurrent));
    const double u = static_cast<double>(out_pos + 1) / static_cast<double>(n_out);
    envelope = 1.03 + 0.13 * (u * u);
  }
  return envelope * phyllo;
}

// ============================================================================
// 2. 1D Deterministic Cellular Automaton (CA) Iso-Budget Bank Relaxation
// ============================================================================

struct CaMatrixSlot {
  std::string name;
  std::int32_t layer = -1;
  std::uint64_t param_count = 0u;
  double sensitivity = 1.0;
  std::size_t tier_idx = 0u;
  bool pinned = false;
  std::vector<double> tier_bpw;
  std::vector<double> tier_rel_err;
};

struct CaRelaxOptions {
  double target_trunk_bpw = 3.00;
  double valley_floor_bpw = 3.25;
  std::size_t max_sweeps = 64u;
  double min_net_gain_ratio = 0.0;  // 0.0 = accept any swap that reduces second-order compound error
  std::int32_t n_layers = 52;
  std::int32_t rec_start = 14;
  std::int32_t rec_end = 38;
};

struct CaRelaxReport {
  std::size_t sweeps_run = 0u;
  std::size_t swaps_applied = 0u;
  std::size_t valleys_before = 0u;
  std::size_t valleys_after = 0u;
  double trunk_bpw_before = 0.0;
  double trunk_bpw_after = 0.0;
  double compound_err_before = 0.0;
  double compound_err_after = 0.0;
};

inline CaRelaxReport ca_relax_plan_on_bank(std::vector<CaMatrixSlot>& slots,
                                           const CaRelaxOptions& opts = {}) {
  CaRelaxReport rep{};
  if (slots.empty() || opts.n_layers <= 1) return rep;

  const auto nL = static_cast<std::size_t>(opts.n_layers);
  std::uint64_t total_params = 0u;
  double total_bits = 0.0;
  std::vector<std::uint64_t> l_params(nL, 0u);
  for (const auto& s : slots) {
    total_params += s.param_count;
    total_bits += static_cast<double>(s.param_count) * s.tier_bpw[s.tier_idx];
    if (s.layer >= 0 && s.layer < opts.n_layers) {
      l_params[static_cast<std::size_t>(s.layer)] += s.param_count;
    }
  }
  if (total_params == 0u) return rep;
  rep.trunk_bpw_before = total_bits / static_cast<double>(total_params);

  auto build_layer_state = [&](std::vector<double>& l_bits,
                               std::vector<double>& l_bpw,
                               std::vector<double>& l_err) {
    l_bits.assign(nL, 0.0);
    l_bpw.assign(nL, 3.50);
    l_err.assign(nL, 0.0);
    for (const auto& s : slots) {
      if (s.layer < 0 || s.layer >= opts.n_layers) continue;
      const auto l = static_cast<std::size_t>(s.layer);
      l_bits[l] += static_cast<double>(s.param_count) * s.tier_bpw[s.tier_idx];
      l_err[l] += s.sensitivity * s.tier_rel_err[s.tier_idx];
    }
    for (std::size_t l = 0u; l < nL; ++l) {
      if (l_params[l] > 0u) l_bpw[l] = l_bits[l] / static_cast<double>(l_params[l]);
    }
  };

  std::vector<std::pair<std::int32_t, std::int32_t>> edges;
  edges.reserve(nL);
  for (std::int32_t l = 1; l < opts.n_layers; ++l) edges.emplace_back(l - 1, l);
  if (opts.rec_end > opts.rec_start + 1 && opts.rec_end <= opts.n_layers) {
    edges.emplace_back(opts.rec_end - 1, opts.rec_start);
  }

  auto edge_ring_mul = [&](std::int32_t a, std::int32_t b) noexcept -> double {
    return (a >= opts.rec_start && a < opts.rec_end && b >= opts.rec_start && b < opts.rec_end)
               ? 4.0
               : 1.0;
  };

  auto count_valleys_and_compound_err = [&](const std::vector<double>& l_bpw,
                                            const std::vector<double>& l_err,
                                            double& out_compound) -> std::size_t {
    std::size_t v = 0u;
    double sum_e = std::accumulate(l_err.begin(), l_err.end(), 0.0);
    for (const auto& [a, b] : edges) {
      const auto ua = static_cast<std::size_t>(a);
      const auto ub = static_cast<std::size_t>(b);
      if (l_bpw[ua] < opts.valley_floor_bpw && l_bpw[ub] < opts.valley_floor_bpw) {
        ++v;
      }
      sum_e += 12.0 * edge_ring_mul(a, b) * l_err[ua] * l_err[ub];
    }
    out_compound = sum_e;
    return v;
  };

  auto neighbors_of = [&](std::int32_t l) -> std::vector<std::int32_t> {
    std::vector<std::int32_t> nb;
    if (l > 0) nb.push_back(l - 1);
    if (l + 1 < opts.n_layers) nb.push_back(l + 1);
    if (l == opts.rec_start && opts.rec_end > opts.rec_start + 1) nb.push_back(opts.rec_end - 1);
    if (l == opts.rec_end - 1 && opts.rec_end > opts.rec_start + 1) nb.push_back(opts.rec_start);
    return nb;
  };

  std::vector<double> l_bits, l_bpw, l_err;
  build_layer_state(l_bits, l_bpw, l_err);
  rep.valleys_before = count_valleys_and_compound_err(l_bpw, l_err, rep.compound_err_before);

  const double max_bits = (opts.target_trunk_bpw + 1e-5) * static_cast<double>(total_params);

  auto layer_coupling_factor = [&](std::int32_t l, const std::vector<double>& cur_err) -> double {
    double c = 1.0;
    for (const std::int32_t nb : neighbors_of(l)) {
      c += 12.0 * edge_ring_mul(l, nb) * cur_err[static_cast<std::size_t>(nb)];
    }
    return c;
  };

  struct DonorCand {
    std::size_t slot_idx = 0u;
    double free_bits = 0.0;
    double add_compound_err = 0.0;
    double cost_per_bit = 0.0;
  };

  auto hash_slot_tiers = [&]() noexcept -> std::uint64_t {
    std::uint64_t h = 14695981039346656037ULL;
    for (const auto& s : slots) {
      h ^= static_cast<std::uint64_t>(s.tier_idx);
      h *= 1099511628211ULL;
    }
    return h;
  };
  std::unordered_set<std::uint64_t> seen_states;
  seen_states.reserve(opts.max_sweeps + 1u);

  for (std::size_t sweep = 0u; sweep < opts.max_sweeps; ++sweep) {
    if (!seen_states.insert(hash_slot_tiers()).second) break;
    build_layer_state(l_bits, l_bpw, l_err);

    struct ValleyEdge {
      std::int32_t a = -1;
      std::int32_t b = -1;
      double pair_err = 0.0;
    };
    std::vector<ValleyEdge> active_valleys;
    for (const auto& [a, b] : edges) {
      const auto ua = static_cast<std::size_t>(a);
      const auto ub = static_cast<std::size_t>(b);
      if (l_bpw[ua] < opts.valley_floor_bpw && l_bpw[ub] < opts.valley_floor_bpw) {
        active_valleys.push_back({a, b, (l_err[ua] + l_err[ub]) * edge_ring_mul(a, b)});
      }
    }
    if (active_valleys.empty()) break;
    std::sort(active_valleys.begin(), active_valleys.end(), [](const auto& x, const auto& y) {
      return x.pair_err > y.pair_err;
    });

    ++rep.sweeps_run;
    bool progress = false;

    for (const auto& ve : active_valleys) {
      // Lift ONE pillar of the valley (preferring the member already closer to escaping
      // `valley_floor_bpw`, or higher error on tie) so minimal donor budget achieves
      // peak-valley-peak staggering!
      const auto ua = static_cast<std::size_t>(ve.a);
      const auto ub = static_cast<std::size_t>(ve.b);
      const std::int32_t first_pillar =
          (std::fabs(l_bpw[ua] - l_bpw[ub]) > 1e-6)
              ? ((l_bpw[ua] > l_bpw[ub]) ? ve.a : ve.b)
              : ((l_err[ua] >= l_err[ub]) ? ve.a : ve.b);
      const std::int32_t second_pillar = (first_pillar == ve.a) ? ve.b : ve.a;

      std::size_t best_up = slots.size();
      double best_up_gpb = -1.0;
      double best_up_compound_gain = 0.0;
      for (const std::int32_t target_l : {first_pillar, second_pillar}) {
        const double coup = layer_coupling_factor(target_l, l_err);
        for (std::size_t i = 0u; i < slots.size(); ++i) {
          const auto& s = slots[i];
          if (s.pinned || s.layer != target_l) continue;
          if (s.tier_idx + 1u >= s.tier_bpw.size()) continue;
          if (s.tier_bpw[s.tier_idx + 1u] > 4.5 && s.tier_bpw[s.tier_idx] >= 3.5) continue;
          const double d_bits =
              static_cast<double>(s.param_count) * (s.tier_bpw[s.tier_idx + 1u] - s.tier_bpw[s.tier_idx]);
          const double d_err =
              s.sensitivity * std::max(0.0, s.tier_rel_err[s.tier_idx] - s.tier_rel_err[s.tier_idx + 1u]);
          const double c_gain = d_err * coup;
          const double gpb = c_gain / std::max(1.0, d_bits);
          if (gpb > best_up_gpb) {
            best_up_gpb = gpb;
            best_up_compound_gain = c_gain;
            best_up = i;
          }
        }
        if (best_up < slots.size()) break;
      }
      if (best_up >= slots.size()) continue;

      const double need_bits =
          static_cast<double>(slots[best_up].param_count) *
          (slots[best_up].tier_bpw[slots[best_up].tier_idx + 1u] -
           slots[best_up].tier_bpw[slots[best_up].tier_idx]);

      if (total_bits + need_bits <= max_bits) {
        slots[best_up].tier_idx += 1u;
        total_bits += need_bits;
        ++rep.swaps_applied;
        progress = true;
        break;
      }

      const double shortfall = (total_bits + need_bits) - max_bits;
      std::vector<DonorCand> cands;
      cands.reserve(slots.size());
      for (std::size_t j = 0u; j < slots.size(); ++j) {
        const auto& d = slots[j];
        if (j == best_up || d.pinned || d.tier_idx == 0u) continue;
        if (d.layer == ve.a || d.layer == ve.b || d.layer < 0 || d.layer >= opts.n_layers) continue;
        const double free_b =
            static_cast<double>(d.param_count) * (d.tier_bpw[d.tier_idx] - d.tier_bpw[d.tier_idx - 1u]);
        if (free_b <= 0.0) continue;
        const double add_e =
            d.sensitivity * std::max(1e-12, d.tier_rel_err[d.tier_idx - 1u] - d.tier_rel_err[d.tier_idx]);
        const double add_ce = add_e * layer_coupling_factor(d.layer, l_err);
        cands.push_back({j, free_b, add_ce, add_ce / free_b});
      }
      std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
        return a.cost_per_bit < b.cost_per_bit;
      });

      std::vector<double> sim_bits = l_bits;
      std::vector<double> sim_bpw = l_bpw;
      const auto up_l = static_cast<std::size_t>(slots[best_up].layer);
      sim_bits[up_l] += need_bits;
      if (l_params[up_l] > 0u) sim_bpw[up_l] = sim_bits[up_l] / static_cast<double>(l_params[up_l]);

      std::vector<std::size_t> chosen_donors;
      double freed_bits = 0.0;
      double added_compound_err = 0.0;
      for (const auto& dc : cands) {
        const auto dl = static_cast<std::size_t>(slots[dc.slot_idx].layer);
        if (l_params[dl] == 0u) continue;
        const double next_bpw = (sim_bits[dl] - dc.free_bits) / static_cast<double>(l_params[dl]);
        bool safe = (next_bpw >= opts.valley_floor_bpw);
        if (!safe) {
          safe = true;
          for (const std::int32_t nb : neighbors_of(static_cast<std::int32_t>(dl))) {
            if (sim_bpw[static_cast<std::size_t>(nb)] < opts.valley_floor_bpw) {
              safe = false;
              break;
            }
          }
        }
        if (!safe) continue;

        sim_bits[dl] -= dc.free_bits;
        sim_bpw[dl] = next_bpw;
        chosen_donors.push_back(dc.slot_idx);
        freed_bits += dc.free_bits;
        added_compound_err += dc.add_compound_err;
        if (freed_bits >= shortfall) break;
      }

      if (freed_bits >= shortfall) {
        const double mean_donor_cpb = added_compound_err / std::max(1.0, freed_bits);
        if (best_up_compound_gain > 0.0 &&
            best_up_gpb >= opts.min_net_gain_ratio * mean_donor_cpb) {
          slots[best_up].tier_idx += 1u;
          for (const std::size_t dj : chosen_donors) {
            slots[dj].tier_idx -= 1u;
          }
          total_bits += (need_bits - freed_bits);
          ++rep.swaps_applied;
          progress = true;
          break;
        }
      }
    }
    if (!progress) break;
  }

  build_layer_state(l_bits, l_bpw, l_err);
  rep.valleys_after = count_valleys_and_compound_err(l_bpw, l_err, rep.compound_err_after);
  rep.trunk_bpw_after = total_bits / static_cast<double>(total_params);
  return rep;
}

// ============================================================================
// 3. DNA Double-Helix Complementary Residual Strand (H^(1/2)-Whitened Rank-r SVD)
//    + 4. Self-Calibrating (SC) Block-128 Student-Activation Ridge Drift Healing
// ============================================================================

struct HelixStrandOptions {
  std::uint32_t rank = 32u;
  std::uint32_t oversample = 8u;
  std::uint32_t power_iters = 8u;
  double damp = 1e-2;
  std::uint64_t seed = 0xD0214E11ULL;
};

struct HelixStrandResult {
  std::uint32_t rows = 0u;
  std::uint32_t cols = 0u;
  std::uint32_t rank = 0u;
  std::vector<std::uint16_t> u_bf16;
  std::vector<std::uint16_t> v_bf16;
  double rel_err_before = 0.0;
  double rel_err_after = 0.0;
  double snr_before_db = 0.0;
  double snr_after_db = 0.0;
  double snr_gain_db = 0.0;
  std::size_t added_bytes = 0u;
  double added_bpw = 0.0;
};

namespace detail {

inline std::uint64_t splitmix64(std::uint64_t& st) noexcept {
  std::uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31u);
}

inline void cholesky_128_lower(const double* h128, double ridge, double floor_diag,
                               double out_L[128 * 128]) noexcept {
  std::memset(out_L, 0, 128u * 128u * sizeof(double));
  for (std::size_t i = 0u; i < 128u; ++i) {
    for (std::size_t j = 0u; j <= i; ++j) {
      double sum = (i == j) ? (h128[i * 128u + i] + ridge)
                            : (0.5 * (h128[i * 128u + j] + h128[j * 128u + i]));
      for (std::size_t k = 0u; k < j; ++k) {
        sum -= out_L[i * 128u + k] * out_L[j * 128u + k];
      }
      if (i == j) {
        out_L[i * 128u + i] = std::sqrt(std::max(floor_diag, sum));
      } else {
        out_L[i * 128u + j] = sum / out_L[j * 128u + j];
      }
    }
  }
}

inline void cholesky_128_solve_vec(const double L[128 * 128], const double rhs[128],
                                   double out_x[128]) noexcept {
  double y[128];
  for (int i = 0; i < 128; ++i) {
    double s = rhs[i];
    for (int k = 0; k < i; ++k) s -= L[i * 128 + k] * y[k];
    y[i] = s / L[i * 128 + i];
  }
  for (int i = 127; i >= 0; --i) {
    double s = y[i];
    for (int k = i + 1; k < 128; ++k) s -= L[k * 128 + i] * out_x[k];
    out_x[i] = s / L[i * 128 + i];
  }
}

inline void orthonormalize_columns(std::vector<double>& Q, std::size_t n, std::size_t q,
                                   std::uint64_t& rng_st) {
  for (std::size_t c = 0u; c < q; ++c) {
    for (int pass = 0; pass < 2; ++pass) {
      for (std::size_t p = 0u; p < c; ++p) {
        double dot = 0.0;
        for (std::size_t i = 0u; i < n; ++i) dot += Q[i * q + p] * Q[i * q + c];
        for (std::size_t i = 0u; i < n; ++i) Q[i * q + c] -= dot * Q[i * q + p];
      }
    }
    double nrm2 = 0.0;
    for (std::size_t i = 0u; i < n; ++i) nrm2 += Q[i * q + c] * Q[i * q + c];
    if (nrm2 < 1e-24) {
      for (std::size_t i = 0u; i < n; ++i) {
        const double u = static_cast<double>(splitmix64(rng_st) >> 11u) * (1.0 / 9007199254740992.0);
        Q[i * q + c] = 2.0 * u - 1.0;
      }
      for (std::size_t p = 0u; p < c; ++p) {
        double dot = 0.0;
        for (std::size_t i = 0u; i < n; ++i) dot += Q[i * q + p] * Q[i * q + c];
        for (std::size_t i = 0u; i < n; ++i) Q[i * q + c] -= dot * Q[i * q + p];
      }
      nrm2 = 0.0;
      for (std::size_t i = 0u; i < n; ++i) nrm2 += Q[i * q + c] * Q[i * q + c];
    }
    const double inv = (nrm2 > 0.0) ? (1.0 / std::sqrt(nrm2)) : 0.0;
    for (std::size_t i = 0u; i < n; ++i) Q[i * q + c] *= inv;
  }
}

inline void jacobi_eigen_psd(std::vector<double> G, std::size_t q, std::vector<double>& evals,
                             std::vector<double>& evecs) {
  evecs.assign(q * q, 0.0);
  for (std::size_t i = 0u; i < q; ++i) evecs[i * q + i] = 1.0;

  for (int sweep = 0; sweep < 32; ++sweep) {
    double max_off = 0.0;
    for (std::size_t p = 0u; p < q; ++p) {
      for (std::size_t r = p + 1u; r < q; ++r) {
        max_off = std::max(max_off, std::fabs(G[p * q + r]));
      }
    }
    if (max_off < 1e-14) break;

    for (std::size_t p = 0u; p < q; ++p) {
      for (std::size_t r = p + 1u; r < q; ++r) {
        const double g_pr = G[p * q + r];
        if (std::fabs(g_pr) < 1e-15) continue;
        const double g_pp = G[p * q + p];
        const double g_rr = G[r * q + r];
        const double tau = (g_rr - g_pp) / (2.0 * g_pr);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        G[p * q + p] = g_pp - t * g_pr;
        G[r * q + r] = g_rr + t * g_pr;
        G[p * q + r] = 0.0;
        G[r * q + p] = 0.0;
        for (std::size_t k = 0u; k < q; ++k) {
          if (k == p || k == r) continue;
          const double g_kp = G[k * q + p];
          const double g_kr = G[k * q + r];
          G[k * q + p] = c * g_kp - s * g_kr;
          G[p * q + k] = G[k * q + p];
          G[k * q + r] = s * g_kp + c * g_kr;
          G[r * q + k] = G[k * q + r];
        }
        for (std::size_t k = 0u; k < q; ++k) {
          const double v_kp = evecs[k * q + p];
          const double v_kr = evecs[k * q + r];
          evecs[k * q + p] = c * v_kp - s * v_kr;
          evecs[k * q + r] = s * v_kp + c * v_kr;
        }
      }
    }
  }

  std::vector<std::size_t> ord(q);
  std::iota(ord.begin(), ord.end(), 0u);
  std::sort(ord.begin(), ord.end(), [&](std::size_t a, std::size_t b) {
    return G[a * q + a] > G[b * q + b];
  });
  evals.resize(q);
  std::vector<double> sorted_vecs(q * q, 0.0);
  for (std::size_t col = 0u; col < q; ++col) {
    const std::size_t src = ord[col];
    evals[col] = std::max(0.0, G[src * q + src]);
    for (std::size_t row = 0u; row < q; ++row) {
      sorted_vecs[row * q + col] = evecs[row * q + src];
    }
  }
  evecs = std::move(sorted_vecs);
}

inline double eval_blk128_trace(const float* mat, std::size_t rows, std::size_t cols,
                                const double* h_blk128) {
  const std::size_t n_blk = cols / 128u;
  double total = 0.0;
  double mh[128];
  for (std::size_t b = 0u; b < n_blk; ++b) {
    const double* hb = h_blk128 + b * 128u * 128u;
    const std::size_t c0 = b * 128u;
    for (std::size_t r = 0u; r < rows; ++r) {
      const float* mr = mat + r * cols + c0;
      for (std::size_t j = 0u; j < 128u; ++j) mh[j] = 0.0;
      for (std::size_t i = 0u; i < 128u; ++i) {
        const double v = mr[i];
        const double* hrow = hb + i * 128u;
        for (std::size_t j = 0u; j < 128u; ++j) mh[j] += v * hrow[j];
      }
      for (std::size_t j = 0u; j < 128u; ++j) total += static_cast<double>(mr[j]) * mh[j];
    }
  }
  return std::max(0.0, total);
}

}  // namespace detail

inline bool apply_sc_student_drift_healing_blk128(
    const float* w_orig,
    std::uint32_t rows,
    std::uint32_t cols,
    const double* c_tx_blk128,
    const double* h_stu_blk128,
    double damp_rel,
    std::vector<float>& out_w_sc) {
  if (rows == 0u || cols == 0u || (cols % 128u) != 0u || !c_tx_blk128 || !h_stu_blk128) {
    return false;
  }
  const std::size_t R = rows;
  const std::size_t C = cols;
  const std::size_t n_blk = C / 128u;
  out_w_sc.assign(R * C, 0.0f);

  double diag_sum = 0.0;
  for (std::size_t b = 0u; b < n_blk; ++b) {
    const double* hb = h_stu_blk128 + b * 128u * 128u;
    for (std::size_t i = 0u; i < 128u; ++i) diag_sum += std::max(0.0, hb[i * 128u + i]);
  }
  const double mean_diag = std::max(1e-12, diag_sum / static_cast<double>(C));
  const double ridge = std::max(1e-8, damp_rel) * mean_diag;
  const double floor_d = 1e-10 * mean_diag;

  double L[128 * 128];
  double gain[128 * 128];
  double rhs[128];
  double sol[128];

  for (std::size_t b = 0u; b < n_blk; ++b) {
    const double* hb = h_stu_blk128 + b * 128u * 128u;
    const double* cb = c_tx_blk128 + b * 128u * 128u;
    detail::cholesky_128_lower(hb, ridge, floor_d, L);

    for (std::size_t i = 0u; i < 128u; ++i) {
      for (std::size_t j = 0u; j < 128u; ++j) {
        rhs[j] = cb[i * 128u + j] + ((i == j) ? ridge : 0.0);
      }
      detail::cholesky_128_solve_vec(L, rhs, sol);
      for (std::size_t j = 0u; j < 128u; ++j) {
        gain[i * 128u + j] = sol[j];
      }
    }

    const std::size_t c0 = b * 128u;
    for (std::size_t r = 0u; r < R; ++r) {
      const float* wr = w_orig + r * C + c0;
      float* dst = out_w_sc.data() + r * C + c0;
      for (std::size_t j = 0u; j < 128u; ++j) {
        double acc = 0.0;
        for (std::size_t i = 0u; i < 128u; ++i) {
          acc += static_cast<double>(wr[i]) * gain[i * 128u + j];
        }
        dst[j] = static_cast<float>(acc);
      }
    }
  }
  return true;
}

inline bool compute_helix_antiparallel_strand_blk128(
    const float* w_orig,
    const float* w_hat,
    std::uint32_t rows,
    std::uint32_t cols,
    const double* h_blk128,
    const HelixStrandOptions& opts,
    HelixStrandResult& out,
    std::string& err) {
  if (rows == 0u || cols == 0u || (cols % 128u) != 0u) {
    err = "Helix strand requires rows > 0 and cols % 128 == 0";
    return false;
  }
  const std::uint32_t max_rank = std::min(rows, cols);
  const std::uint32_t r = std::min(opts.rank, max_rank);
  if (r == 0u) {
    err = "Helix strand rank must be >= 1";
    return false;
  }

  const std::size_t R = rows;
  const std::size_t C = cols;
  const std::size_t n_blk = C / 128u;

  std::vector<float> res_f32(R * C);
  for (std::size_t i = 0u; i < R * C; ++i) res_f32[i] = w_orig[i] - w_hat[i];

  std::vector<double> L_blks;
  if (h_blk128 != nullptr) {
    double diag_sum = 0.0;
    for (std::size_t b = 0u; b < n_blk; ++b) {
      const double* hb = h_blk128 + b * 128u * 128u;
      for (std::size_t i = 0u; i < 128u; ++i) diag_sum += std::max(0.0, hb[i * 128u + i]);
    }
    const double mean_diag = std::max(1e-12, diag_sum / static_cast<double>(C));
    const double ridge = std::max(1e-2, opts.damp) * mean_diag;
    const double floor_d = std::max(1e-6 * mean_diag, 0.25 * ridge);
    L_blks.resize(n_blk * 128u * 128u);
    for (std::size_t b = 0u; b < n_blk; ++b) {
      detail::cholesky_128_lower(h_blk128 + b * 128u * 128u, ridge, floor_d,
                                 L_blks.data() + b * 128u * 128u);
    }
  }

  std::vector<double> M(R * C, 0.0);
  if (h_blk128 != nullptr) {
    for (std::size_t b = 0u; b < n_blk; ++b) {
      const double* Lb = L_blks.data() + b * 128u * 128u;
      const std::size_t c0 = b * 128u;
      for (std::size_t row = 0u; row < R; ++row) {
        const float* rr = res_f32.data() + row * C + c0;
        double* dst = M.data() + row * C + c0;
        for (std::size_t i = 0u; i < 128u; ++i) {
          const double rv = rr[i];
          const double* lrow = Lb + i * 128u;
          for (std::size_t k = 0u; k <= i; ++k) {
            dst[k] += rv * lrow[k];
          }
        }
      }
    }
  } else {
    for (std::size_t i = 0u; i < R * C; ++i) M[i] = static_cast<double>(res_f32[i]);
  }

  const std::size_t q = std::min<std::size_t>(max_rank, static_cast<std::size_t>(r + opts.oversample));
  std::uint64_t rng_st = opts.seed;
  std::vector<double> Omega(C * q);
  for (double& v : Omega) {
    const double u = static_cast<double>(detail::splitmix64(rng_st) >> 11u) * (1.0 / 9007199254740992.0);
    v = 2.0 * u - 1.0;
  }
  detail::orthonormalize_columns(Omega, C, q, rng_st);

  std::vector<double> Y(R * q, 0.0);
  for (std::uint32_t it = 0u; it < std::max(1u, opts.power_iters); ++it) {
    std::fill(Y.begin(), Y.end(), 0.0);
    for (std::size_t row = 0u; row < R; ++row) {
      const double* mrow = M.data() + row * C;
      double* yrow = Y.data() + row * q;
      for (std::size_t col = 0u; col < C; ++col) {
        const double mv = mrow[col];
        const double* orow = Omega.data() + col * q;
        for (std::size_t k = 0u; k < q; ++k) yrow[k] += mv * orow[k];
      }
    }
    detail::orthonormalize_columns(Y, R, q, rng_st);

    std::fill(Omega.begin(), Omega.end(), 0.0);
    for (std::size_t row = 0u; row < R; ++row) {
      const double* mrow = M.data() + row * C;
      const double* yrow = Y.data() + row * q;
      for (std::size_t col = 0u; col < C; ++col) {
        const double mv = mrow[col];
        double* orow = Omega.data() + col * q;
        for (std::size_t k = 0u; k < q; ++k) orow[k] += mv * yrow[k];
      }
    }
    if (it + 1u < std::max(1u, opts.power_iters)) {
      detail::orthonormalize_columns(Omega, C, q, rng_st);
    }
  }

  std::vector<double> G(q * q, 0.0);
  for (std::size_t col = 0u; col < C; ++col) {
    const double* brow = Omega.data() + col * q;
    for (std::size_t a = 0u; a < q; ++a) {
      for (std::size_t b = a; b < q; ++b) {
        G[a * q + b] += brow[a] * brow[b];
      }
    }
  }
  for (std::size_t a = 0u; a < q; ++a) {
    for (std::size_t b = 0u; b < a; ++b) G[a * q + b] = G[b * q + a];
  }

  std::vector<double> evals, evecs;
  detail::jacobi_eigen_psd(G, q, evals, evecs);

  std::vector<double> U_r(R * r, 0.0);
  for (std::size_t row = 0u; row < R; ++row) {
    const double* yrow = Y.data() + row * q;
    for (std::size_t k = 0u; k < r; ++k) {
      double acc = 0.0;
      for (std::size_t j = 0u; j < q; ++j) acc += yrow[j] * evecs[j * q + k];
      U_r[row * r + k] = acc;
    }
  }

  std::vector<double> SV_tilde(r * C, 0.0);
  for (std::size_t col = 0u; col < C; ++col) {
    const double* brow = Omega.data() + col * q;
    for (std::size_t k = 0u; k < r; ++k) {
      double acc = 0.0;
      for (std::size_t j = 0u; j < q; ++j) acc += brow[j] * evecs[j * q + k];
      SV_tilde[k * C + col] = acc;
    }
  }

  if (h_blk128 != nullptr) {
    for (std::size_t k = 0u; k < r; ++k) {
      double* vrow = SV_tilde.data() + k * C;
      for (std::size_t b = 0u; b < n_blk; ++b) {
        const double* Lb = L_blks.data() + b * 128u * 128u;
        double* vb = vrow + b * 128u;
        for (int i = 127; i >= 0; --i) {
          double s = vb[i];
          for (int j = i + 1; j < 128; ++j) {
            s -= Lb[j * 128 + i] * vb[j];
          }
          vb[i] = s / Lb[i * 128 + i];
        }
      }
    }
  }

  out = HelixStrandResult{};
  out.rows = rows;
  out.cols = cols;
  out.rank = r;
  out.u_bf16.resize(R * r);
  out.v_bf16.resize(r * C);

  for (std::size_t k = 0u; k < r; ++k) {
    double u_nrm = 0.0, v_nrm = 0.0;
    for (std::size_t row = 0u; row < R; ++row) u_nrm += U_r[row * r + k] * U_r[row * r + k];
    for (std::size_t col = 0u; col < C; ++col) v_nrm += SV_tilde[k * C + col] * SV_tilde[k * C + col];
    u_nrm = std::sqrt(u_nrm);
    v_nrm = std::sqrt(v_nrm);
    const double prod = u_nrm * v_nrm;
    if (prod <= 1e-30) {
      for (std::size_t row = 0u; row < R; ++row) out.u_bf16[row * r + k] = 0u;
      for (std::size_t col = 0u; col < C; ++col) out.v_bf16[k * C + col] = 0u;
      continue;
    }
    const double target = std::sqrt(prod);
    const double su = target / u_nrm;
    const double sv = target / v_nrm;
    for (std::size_t row = 0u; row < R; ++row) {
      out.u_bf16[row * r + k] = f32_to_bf16_rne(static_cast<float>(U_r[row * r + k] * su));
    }
    for (std::size_t col = 0u; col < C; ++col) {
      out.v_bf16[k * C + col] = f32_to_bf16_rne(static_cast<float>(SV_tilde[k * C + col] * sv));
    }
  }

  std::vector<float> res_after = res_f32;
  for (std::size_t row = 0u; row < R; ++row) {
    float* dst = res_after.data() + row * C;
    for (std::size_t k = 0u; k < r; ++k) {
      const float uk = bf16_to_f32(out.u_bf16[row * r + k]);
      const std::uint16_t* vk = out.v_bf16.data() + k * C;
      for (std::size_t col = 0u; col < C; ++col) {
        dst[col] -= uk * bf16_to_f32(vk[col]);
      }
    }
  }

  double denom = 0.0, e_before = 0.0, e_after = 0.0;
  if (h_blk128 != nullptr) {
    denom = detail::eval_blk128_trace(w_orig, R, C, h_blk128);
    e_before = detail::eval_blk128_trace(res_f32.data(), R, C, h_blk128);
    e_after = detail::eval_blk128_trace(res_after.data(), R, C, h_blk128);
  } else {
    for (std::size_t i = 0u; i < R * C; ++i) {
      denom += static_cast<double>(w_orig[i]) * w_orig[i];
      e_before += static_cast<double>(res_f32[i]) * res_f32[i];
      e_after += static_cast<double>(res_after[i]) * res_after[i];
    }
  }
  denom = std::max(1e-30, denom);
  out.rel_err_before = std::max(1e-16, e_before / denom);
  out.rel_err_after = std::max(1e-16, e_after / denom);
  out.snr_before_db = 10.0 * std::log10(1.0 / out.rel_err_before);
  out.snr_after_db = 10.0 * std::log10(1.0 / out.rel_err_after);
  out.snr_gain_db = out.snr_after_db - out.snr_before_db;
  out.added_bytes = (R * r + r * C) * 2u;
  out.added_bpw = static_cast<double>(out.added_bytes * 8u) / static_cast<double>(R * C);
  return true;
}

struct HelixOutlierCandidate {
  std::string name;
  std::uint32_t rows = 0u;
  std::uint32_t cols = 0u;
  double rel_err = 0.0;
  double sensitivity = 1.0;
  std::uint32_t rank = 32u;
  std::size_t helix_bytes = 0u;
  std::size_t q8_upgrade_bytes = 0u;
  double score_err_per_byte = 0.0;
};

inline std::vector<HelixOutlierCandidate> select_top_helix_outliers(
    const std::vector<HelixOutlierCandidate>& pool,
    std::size_t max_matrices = 15u,
    std::size_t max_total_bytes = 12ull * 1024ull * 1024ull,
    double min_rel_err = 0.0008) {
  std::vector<HelixOutlierCandidate> cands;
  for (auto c : pool) {
    if (c.rel_err < min_rel_err || c.rows == 0u || c.cols == 0u) continue;
    c.helix_bytes = (static_cast<std::size_t>(c.rows) * c.rank +
                     static_cast<std::size_t>(c.rank) * c.cols) *
                    2u;
    const std::size_t elems = static_cast<std::size_t>(c.rows) * c.cols;
    c.q8_upgrade_bytes = (elems * 5u) / 8u;
    c.score_err_per_byte =
        (c.sensitivity * c.rel_err * static_cast<double>(elems)) /
        static_cast<double>(std::max<std::size_t>(1u, c.helix_bytes));
    cands.push_back(std::move(c));
  }
  std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
    if (std::fabs(a.score_err_per_byte - b.score_err_per_byte) > 1e-18) {
      return a.score_err_per_byte > b.score_err_per_byte;
    }
    return a.name < b.name;
  });

  std::vector<HelixOutlierCandidate> picked;
  std::size_t used_bytes = 0u;
  for (const auto& c : cands) {
    if (picked.size() >= max_matrices) break;
    if (used_bytes + c.helix_bytes > max_total_bytes) continue;
    picked.push_back(c);
    used_bytes += c.helix_bytes;
  }
  return picked;
}

}  // namespace kps::keel::dory2_natural_forms
