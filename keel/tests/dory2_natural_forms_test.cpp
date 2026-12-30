// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Verification Suite for Dory 2.0 Natural-Form FITQ2 Extensions:
//   1. Chlorophyll Funnel + Golden-Angle Phyllotaxis + B-DNA Groove Antiphase
//   2. 1D Cellular Automaton Iso-Budget Bank Relaxation (multi-donor + circular L37<->L14 seam)
//   3. DNA Double-Helix Block-128 H^(1/2)-Whitened Rank-32 BF16 Residual Strand
//   4. Self-Calibrating (SC) Block-128 Student-Activation Ridge Drift Healing

#include "kps/keel/dory2_natural_forms_fitq2.hpp"

#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace kps::keel::dory2_natural_forms;

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

std::vector<std::string> dory2_layer_types() {
  return {
      "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention",
      "mlp", "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
      "full_attention", "mlp", "linear_attention", "mlp", "linear_attention", "mlp",
      "linear_attention", "full_attention", "mlp", "linear_attention", "mlp", "linear_attention",
      "mlp", "linear_attention", "full_attention", "mlp", "linear_attention", "mlp",
      "linear_attention", "mlp", "linear_attention", "full_attention", "mlp", "linear_attention",
      "mlp", "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
      "full_attention", "mlp", "linear_attention", "mlp", "linear_attention", "mlp",
      "linear_attention", "mlp", "linear_attention", "mlp"};
}

void test_chlorophyll_phyllotaxis_vs_sqrt3() {
  std::cout << "[TEST 1] Chlorophyll Golden-Angle + B-DNA Groove vs sqrt(3) valley clustering...\n";
  constexpr double kSqrt3 = 1.7320508075688772935;
  int sqrt3_adj_valleys = 0;
  for (int l = 1; l < 52; ++l) {
    const double f_prev = positive_frac(static_cast<double>(l) * kSqrt3);
    const double f_cur = positive_frac(static_cast<double>(l + 1) * kSqrt3);
    if (f_prev < 0.5 && f_cur < 0.5) ++sqrt3_adj_valleys;
  }

  const auto ltypes = dory2_layer_types();
  ChlorophyllFunnelParams p{};
  ChlorophyllFunnelParams flat_p{1.0, 1.0, 0.20, 0.0};
  int chloro_adj_valleys = 0;
  for (int l = 1; l < 52; ++l) {
    const double m_prev = (l - 1 == 0)
                              ? 1.05
                              : chlorophyll_funnel_layer_modulation(l - 1, ltypes[l - 1], 14, 24, 52, flat_p);
    const double m_cur = chlorophyll_funnel_layer_modulation(l, ltypes[l], 14, 24, 52, flat_p);
    if (m_prev < 1.0 && m_cur < 1.0) ++chloro_adj_valleys;
  }

  double in_sum = 0.0, rec_sum = 0.0, out_sum = 0.0;
  for (int l = 0; l < 52; ++l) {
    const double m = chlorophyll_funnel_layer_modulation(l, ltypes[l], 14, 24, 52, p);
    if (l < 14) in_sum += m;
    else if (l < 38) rec_sum += m;
    else out_sum += m;
  }
  const double in_mean = in_sum / 14.0;
  const double rec_mean = rec_sum / 24.0;
  const double out_mean = out_sum / 14.0;

  std::cout << "  sqrt(3) back-to-back (<0.5) valleys = " << sqrt3_adj_valleys
            << " | Chlorophyll+Groove back-to-back valleys = " << chloro_adj_valleys << "\n"
            << "  Forster funnel means: input=" << in_mean << " recurrent=" << rec_mean
            << " output=" << out_mean << " (ratio rec/in=" << (rec_mean / in_mean) << ")\n";
  check(sqrt3_adj_valleys == 13, "confirmed sqrt(3) creates 13 linear back-to-back (<0.5) valleys");
  check(chloro_adj_valleys == 0, "Chlorophyll + B-DNA groove eliminates 100% of back-to-back valleys");
  check(rec_mean > in_mean && rec_mean < 1.35 * in_mean,
        "Forster funnel focuses recurrent ring gently without starving L0..13");
  check(out_mean > 1.02, "Output acceptor ramp protects late verdict layers");
}

void test_ca_iso_budget_valley_relaxation() {
  std::cout << "[TEST 2] 1D Cellular Automaton iso-budget bank relaxation...\n";
  std::mt19937 rng(20261230u);
  std::uniform_real_distribution<double> ud(0.8, 2.2);

  std::vector<CaMatrixSlot> slots;
  for (int l = 0; l < 52; ++l) {
    for (int m = 0; m < 2; ++m) {
      CaMatrixSlot s;
      s.name = "model.layers." + std::to_string(l) + ".mat_" + std::to_string(m);
      s.layer = l;
      s.param_count = (m == 0) ? 9437184ull : 18874368ull;
      s.sensitivity = ud(rng);
      s.tier_bpw = {2.50, 3.00, 3.50, 8.50};
      const double base_e = 0.018 * (0.7 + 0.6 * ud(rng));
      s.tier_rel_err = {base_e * 2.10, base_e * 1.00, base_e * 0.48, base_e * 0.005};
      const bool in_valley = (l == 4 || l == 5 || l == 18 || l == 19 ||
                              l == 25 || l == 26 || l == 37 || l == 14);
      s.tier_idx = in_valley ? 0u : 2u;
      slots.push_back(std::move(s));
    }
  }

  double init_bits = 0.0;
  std::uint64_t tot_p = 0u;
  for (const auto& s : slots) {
    tot_p += s.param_count;
    init_bits += static_cast<double>(s.param_count) * s.tier_bpw[s.tier_idx];
  }
  CaRelaxOptions opts;
  opts.target_trunk_bpw = init_bits / static_cast<double>(tot_p);
  opts.valley_floor_bpw = 3.25;
  opts.max_sweeps = 64u;

  const CaRelaxReport rep = ca_relax_plan_on_bank(slots, opts);
  std::cout << "  valleys: " << rep.valleys_before << " -> " << rep.valleys_after
            << " | swaps=" << rep.swaps_applied
            << " | bpw: " << rep.trunk_bpw_before << " -> " << rep.trunk_bpw_after
            << " | compound_err: " << rep.compound_err_before << " -> " << rep.compound_err_after << "\n";
  check(rep.valleys_before == 4u, "detected all 4 initial valleys including circular (37, 14) seam");
  check(rep.valleys_after == 0u, "1D CA annihilated 100% of back-to-back valleys");
  check(rep.trunk_bpw_after <= opts.target_trunk_bpw + 1e-5, "strictly iso-budget preserved");
  check(rep.compound_err_after < rep.compound_err_before, "compound error strictly reduced");
}

void test_dna_helix_h_whitened_rank32_strand() {
  std::cout << "[TEST 3] DNA Double-Helix Block-128 H^(1/2)-Whitened Rank-32 BF16 Strand...\n";
  constexpr std::uint32_t R = 192u;
  constexpr std::uint32_t C = 256u;
  constexpr std::uint32_t kRank = 32u;

  std::mt19937 rng(777u);
  std::normal_distribution<float> nd(0.0f, 0.35f);

  std::vector<float> w_orig(R * C), w_hat(R * C);
  for (float& v : w_orig) v = nd(rng);

  std::vector<double> h_blk128(2u * 128u * 128u, 0.0);
  std::vector<double> chan_gain(C, 1.0);
  for (std::size_t b = 0u; b < 2u; ++b) {
    double* hb = h_blk128.data() + b * 128u * 128u;
    for (std::size_t i = 0u; i < 128u; ++i) {
      const double g = (i < 20u) ? (6.0 + 0.4 * static_cast<double>(20u - i)) : 0.15;
      chan_gain[b * 128u + i] = g;
      hb[i * 128u + i] = g * g;
    }
    for (std::size_t i = 0u; i < 128u; ++i) {
      for (std::size_t j = i + 1u; j < 128u; ++j) {
        const double corr =
            (j - i <= 4u) ? (0.35 * chan_gain[b * 128u + i] * chan_gain[b * 128u + j]) : 0.0;
        hb[i * 128u + j] = corr;
        hb[j * 128u + i] = corr;
      }
    }
  }

  std::vector<float> u_true(R * 24u), v_true(24u * C);
  for (float& v : u_true) v = nd(rng) * 0.18f;
  for (float& v : v_true) v = nd(rng) * 0.18f;
  for (std::size_t r = 0u; r < R; ++r) {
    for (std::size_t c = 0u; c < C; ++c) {
      const float dead_spike = (chan_gain[c] < 0.5) ? 0.14f : 0.025f;
      float err = nd(rng) * dead_spike;
      for (std::size_t k = 0u; k < 24u; ++k) {
        err += u_true[r * 24u + k] * v_true[k * C + c];
      }
      w_hat[r * C + c] = w_orig[r * C + c] - err;
    }
  }

  HelixStrandOptions opts;
  opts.rank = kRank;
  opts.power_iters = 8u;
  opts.damp = 1e-3;

  std::string err;
  HelixStrandResult res_h;
  check(compute_helix_antiparallel_strand_blk128(w_orig.data(), w_hat.data(), R, C,
                                                 h_blk128.data(), opts, res_h, err),
        "compute_helix_antiparallel_strand_blk128 succeeded");

  HelixStrandResult res_euc;
  check(compute_helix_antiparallel_strand_blk128(w_orig.data(), w_hat.data(), R, C,
                                                 nullptr, opts, res_euc, err),
        "unweighted Euclidean strand succeeded");
  std::vector<float> w_hat_euc = w_hat;
  for (std::size_t r = 0u; r < R; ++r) {
    for (std::size_t k = 0u; k < kRank; ++k) {
      const float uk = bf16_to_f32(res_euc.u_bf16[r * kRank + k]);
      for (std::size_t c = 0u; c < C; ++c) {
        w_hat_euc[r * C + c] += uk * bf16_to_f32(res_euc.v_bf16[k * C + c]);
      }
    }
  }
  HelixStrandOptions eval_only = opts;
  eval_only.rank = 1u;
  HelixStrandResult euc_on_h;
  compute_helix_antiparallel_strand_blk128(w_orig.data(), w_hat_euc.data(), R, C,
                                           h_blk128.data(), eval_only, euc_on_h, err);

  std::cout << "  H-SNR before Helix = " << res_h.snr_before_db << " dB\n"
            << "  H-SNR after Euclidean-SVD rank-32 = " << euc_on_h.snr_before_db << " dB\n"
            << "  H-SNR after H^(1/2)-Helix rank-32 = " << res_h.snr_after_db
            << " dB (+" << res_h.snr_gain_db << " dB!)\n";
  check(res_h.snr_gain_db > 7.5, "DNA Helix H^(1/2) strand gains > +7.5 dB H-SNR");
  check(res_h.snr_after_db > euc_on_h.snr_before_db + 3.5,
        "H^(1/2)-whitened strand beats plain Euclidean SVD by > +3.5 dB");

  std::vector<HelixOutlierCandidate> pool;
  for (int i = 0; i < 20; ++i) {
    const bool is_mlp = (i % 2 == 0);
    pool.push_back({"model.layers." + std::to_string(14 + i) +
                        (is_mlp ? ".mixer.down_proj.weight" : ".mixer.out_proj.weight"),
                    3072u, is_mlp ? 12288u : 3072u, 0.0025 - 0.00008 * i, 2.2, 32u, 0u, 0u, 0.0});
  }
  const auto picked = select_top_helix_outliers(pool, 15u, 12ull * 1024ull * 1024ull, 0.0008);
  std::size_t tot_helix = 0u, tot_q8 = 0u;
  for (const auto& c : picked) {
    tot_helix += c.helix_bytes;
    tot_q8 += c.q8_upgrade_bytes;
  }
  std::cout << "  Top-15 Dory2 outliers: Helix rank-32 = " << (tot_helix / (1024.0 * 1024.0))
            << " MiB vs Q8_0 upgrade = " << (tot_q8 / (1024.0 * 1024.0)) << " MiB ("
            << (static_cast<double>(tot_q8) / static_cast<double>(tot_helix)) << "x smaller!)\n";
  check(picked.size() == 15u, "selected 15 outlier matrices under 12 MiB ceiling");
  check(tot_q8 > 15u * tot_helix, "Helix rank-32 is > 15x smaller than Q8_0 promotion");
}

void test_sc_student_drift_healing() {
  std::cout << "[TEST 4] Self-Calibrating (SC) Block-128 Student-Activation Ridge Drift Healing...\n";
  constexpr std::uint32_t R = 64u;
  constexpr std::uint32_t C = 128u;
  constexpr std::size_t N = 512u;

  std::mt19937 rng(4242u);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  std::vector<float> w_orig(R * C);
  for (float& v : w_orig) v = nd(rng);

  // Teacher activations X [N, 128] and drifted student activations X_stu = X * Drift + noise
  std::vector<double> X_tea(N * C), X_stu(N * C);
  for (std::size_t n = 0u; n < N; ++n) {
    for (std::size_t i = 0u; i < C; ++i) {
      X_tea[n * C + i] = nd(rng);
    }
    for (std::size_t i = 0u; i < C; ++i) {
      const double scale_drift = 1.0 - 0.14 * std::cos(0.2 * static_cast<double>(i));
      const double cross_drift = (i > 0u) ? (0.11 * X_tea[n * C + (i - 1u)]) : 0.0;
      X_stu[n * C + i] = scale_drift * X_tea[n * C + i] + cross_drift + 0.03 * nd(rng);
    }
  }

  std::vector<double> c_tx(128u * 128u, 0.0), h_stu(128u * 128u, 0.0), h_tea(128u * 128u, 0.0);
  const double invN = 1.0 / static_cast<double>(N);
  for (std::size_t n = 0u; n < N; ++n) {
    const double* xt = X_tea.data() + n * C;
    const double* xs = X_stu.data() + n * C;
    for (std::size_t i = 0u; i < 128u; ++i) {
      for (std::size_t j = 0u; j < 128u; ++j) {
        c_tx[i * 128u + j] += xt[i] * xs[j] * invN;
        h_stu[i * 128u + j] += xs[i] * xs[j] * invN;
        h_tea[i * 128u + j] += xt[i] * xt[j] * invN;
      }
    }
  }

  // 1) Identity check: when student == teacher (C_tx == H_tea), W_SC == W_orig within 1e-6!
  std::vector<float> w_id;
  check(apply_sc_student_drift_healing_blk128(w_orig.data(), R, C, h_tea.data(), h_tea.data(), 1e-3, w_id),
        "SC identity pass succeeded");
  double max_id_diff = 0.0;
  for (std::size_t i = 0u; i < R * C; ++i) {
    max_id_diff = std::max(max_id_diff, static_cast<double>(std::fabs(w_id[i] - w_orig[i])));
  }
  check(max_id_diff < 1e-5, "SC drift healing is exact identity when student == teacher");

  // 2) Drifted check: compare ||W*X_tea^T - W*X_stu^T||_F^2 vs ||W*X_tea^T - W_SC*X_stu^T||_F^2
  std::vector<float> w_sc;
  check(apply_sc_student_drift_healing_blk128(w_orig.data(), R, C, c_tx.data(), h_stu.data(), 1e-3, w_sc),
        "SC drifted pass succeeded");

  double sig2 = 0.0, mse_raw = 0.0, mse_sc = 0.0;
  for (std::size_t n = 0u; n < N; ++n) {
    const double* xt = X_tea.data() + n * C;
    const double* xs = X_stu.data() + n * C;
    for (std::size_t r = 0u; r < R; ++r) {
      double y_tea = 0.0, y_raw = 0.0, y_sc = 0.0;
      for (std::size_t i = 0u; i < C; ++i) {
        y_tea += static_cast<double>(w_orig[r * C + i]) * xt[i];
        y_raw += static_cast<double>(w_orig[r * C + i]) * xs[i];
        y_sc += static_cast<double>(w_sc[r * C + i]) * xs[i];
      }
      sig2 += y_tea * y_tea;
      mse_raw += (y_tea - y_raw) * (y_tea - y_raw);
      mse_sc += (y_tea - y_sc) * (y_tea - y_sc);
    }
  }
  const double snr_raw = 10.0 * std::log10(sig2 / mse_raw);
  const double snr_sc = 10.0 * std::log10(sig2 / mse_sc);
  std::cout << "  End-to-end output SNR under upstream drift: unhealed = " << snr_raw
            << " dB -> SC-healed = " << snr_sc << " dB (+" << (snr_sc - snr_raw) << " dB!)\n";
  check(snr_sc > snr_raw + 8.0, "SC student-activation ridge healing gains > +8 dB under drift");
}

}  // namespace

int main() {
  test_chlorophyll_phyllotaxis_vs_sqrt3();
  test_ca_iso_budget_valley_relaxation();
  test_dna_helix_h_whitened_rank32_strand();
  test_sc_student_drift_healing();
  if (g_failures == 0) {
    std::cout << "\nALL ATLAS NATURAL-FORM FITQ2 TESTS PASSED!\n";
    return 0;
  }
  return 1;
}
