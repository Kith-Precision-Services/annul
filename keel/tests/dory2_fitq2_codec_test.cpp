// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Host C++20 unit tests for Dory 2.0 Sturmian FITQ2 codec, Block-LDLQ,
// Q8_0 / Q6_K, GGUF v3 round-trip, and ELR Sturmian planner.

#include "kps/keel/dory2_fitq2_codec.hpp"
#include "kps/keel/dory2_relu2_equalize_and_sensitivity.hpp"
#include "kps/keel/muse_fitq2_kernels.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace kps::keel::dory2_fitq2;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

double compute_snr_db(const std::vector<float>& ref, const std::vector<float>& test) {
  double sig = 0.0, err = 0.0;
  for (std::size_t i = 0u; i < ref.size(); ++i) {
    const double r = ref[i];
    const double d = r - static_cast<double>(test[i]);
    sig += r * r;
    err += d * d;
  }
  return 10.0 * std::log10(sig / std::max(1e-30, err));
}

double compute_h_weighted_err(const std::vector<float>& w, const std::vector<float>& q,
                              const std::vector<double>& h, std::size_t rows, std::size_t cols) {
  double total = 0.0;
  std::vector<double> diff(cols);
  for (std::size_t r = 0u; r < rows; ++r) {
    for (std::size_t c = 0u; c < cols; ++c) {
      diff[c] = static_cast<double>(w[r * cols + c]) - static_cast<double>(q[r * cols + c]);
    }
    for (std::size_t i = 0u; i < cols; ++i) {
      double acc = 0.0;
      const double* hrow = h.data() + i * cols;
      for (std::size_t j = 0u; j < cols; ++j) acc += hrow[j] * diff[j];
      total += diff[i] * acc;
    }
  }
  return total;
}

void test_wire_constants_and_kernel_parity() {
  std::cout << "[TEST] FTQ2 wire constants & Annul kernel decode parity...\n";
  check(std::bit_cast<std::uint32_t>(kFitq2UnitT2p5) == 0x3CA84241u, "kFitq2UnitT2p5 exact bits");
  check(std::bit_cast<std::uint32_t>(kFitq2UnitT3) == 0x3CAB35F1u, "kFitq2UnitT3 exact bits");
  check(std::bit_cast<std::uint32_t>(kFitq2UnitT3p5) == 0x3E14F4B8u, "kFitq2UnitT3p5 exact bits");
  check(kFitq2CentreSyAv == 32347.0f / 256.0f, "kFitq2CentreSyAv exact");
  check(kFitq2CentreT3p5 == 21.0f, "kFitq2CentreT3p5 exact");
  check(kFitq2CentreT1p5 == 15.0f, "kFitq2CentreT1p5 exact");
  check(kFitq2CentreT5p5 == 45.0f, "kFitq2CentreT5p5 exact");
  check(kFitq2UnitT5p5 == kps::keel::muse_fitq2::kUnitT5P5, "kFitq2UnitT5p5 matches muse_fitq2_kernels");
  check(kFitq2CentreT5p5 == kps::keel::muse_fitq2::kSplitT5P5Centre,
        "kFitq2CentreT5p5 matches muse_fitq2_kernels");
  for (int i = 0; i < 4; ++i) {
    check(kFitq2SyAvK[i] == kps::keel::muse_fitq2::kSyAvK[i], "kSyAvK matches muse_fitq2_kernels");
    check(kFitq2SplitK0[i] == kps::keel::muse_fitq2::kSplitK0[i], "kSplitK0 matches muse_fitq2_kernels");
  }

  // Verify bit-exact decode parity between dory2_fitq2_codec and muse_fitq2_kernels::decode_tile_f32_host
  // for all 6 codes (T1p5, T2, T2p5, T3, T3p5, T5p5)!
  std::mt19937 rng(20261229u);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  float x_tile[256];
  for (float& v : x_tile) v = norm(rng);

  const Fitq2Code codes[6] = {Fitq2Code::T1p5, Fitq2Code::T2, Fitq2Code::T2p5, Fitq2Code::T3,
                              Fitq2Code::T3p5, Fitq2Code::T5p5};
  for (const Fitq2Code code : codes) {
    std::uint32_t words[44] = {};
    float dec_codec[256] = {};
    encode_tile_tailbite_host(code, x_tile, 32u, words, dec_codec);

    // Verify ring wrap-around state extraction matches encoded tile via muse_fitq2::decode_tile_f32_host!
    kps::keel::muse_fitq2::Fitq2TensorHeader khdr{};
    std::memcpy(khdr.magic, "FTQ2", 4);
    khdr.code_id = static_cast<std::uint8_t>(code);
    khdr.kS = fitq2_k_s(code);
    khdr.L = fitq2_l_bits(code);
    khdr.flags = 0u;
    khdr.rows = 16u;
    khdr.cols = 128u;
    khdr.tile_words = fitq2_tile_words(code);
    khdr.reserved = 0u;
    khdr.unit_f32 = fitq2_unit(code);
    khdr.centre_f32 = fitq2_centre(code);

    float s_eff[16];
    for (float& s : s_eff) s = khdr.unit_f32;
    float dec_annul[256] = {};
    kps::keel::muse_fitq2::decode_tile_f32_host(khdr, words, s_eff, dec_annul);

    float max_diff = 0.0f;
    for (int i = 0; i < 256; ++i) {
      max_diff = std::max(max_diff, std::fabs(dec_codec[i] - dec_annul[i]));
    }
    check(max_diff < 1e-6f,
          std::string("kernel decode parity for ") + fitq2_code_name(code) +
              " max_diff=" + std::to_string(max_diff));
  }
}

void test_suh_had128_orthogonality() {
  std::cout << "[TEST] SUH Hadamard-128 orthogonality (H^T H = I < 1e-5)...\n";
  constexpr std::size_t kCols = 256u;
  constexpr std::size_t kRows = 16u;
  std::vector<float> signs;
  std::vector<std::uint8_t> bits;
  make_suh_signs(kCols, 0x123456789ABCDEF0ull, signs, bits);

  // Check H_128^T H_128 = I directly on 128 standard basis vectors.
  double max_orth_err = 0.0;
  std::vector<float> basis(128u * 128u, 0.0f);
  for (std::size_t i = 0u; i < 128u; ++i) {
    basis[i * 128u + i] = 1.0f;
    fwht128_in_place_f32(basis.data() + i * 128u);
  }
  for (std::size_t i = 0u; i < 128u; ++i) {
    for (std::size_t j = 0u; j < 128u; ++j) {
      double dot = 0.0;
      for (std::size_t k = 0u; k < 128u; ++k) {
        dot += static_cast<double>(basis[i * 128u + k]) * basis[j * 128u + k];
      }
      const double target = (i == j) ? 1.0 : 0.0;
      max_orth_err = std::max(max_orth_err, std::fabs(dot - target));
    }
  }
  std::cout << "  H_128^T H_128 max error = " << max_orth_err << "\n";
  check(max_orth_err < 1e-5, "H_128 orthogonality < 1e-5");

  // Check round-trip had128_inv(had128_fwd(W)) == W.
  std::mt19937 rng(42u);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::vector<float> w(kRows * kCols);
  for (float& v : w) v = norm(rng);
  const auto w_rot = had128_fwd_rows(w.data(), kRows, kCols, signs.data());
  const auto w_rec = had128_inv_rows(w_rot.data(), kRows, kCols, signs.data());
  double max_rt_err = 0.0;
  for (std::size_t i = 0u; i < w.size(); ++i) {
    max_rt_err = std::max(max_rt_err, std::fabs(static_cast<double>(w[i]) - w_rec[i]));
  }
  std::cout << "  had128 round-trip max error = " << max_rt_err << "\n";
  check(max_rt_err < 1e-5, "had128_inv(had128_fwd(W)) < 1e-5");
}

void test_fitq2_roundtrip_snr_all_codes() {
  std::cout << "[TEST] FTQ2 round-trip SNR across T1p5, T2, T2p5, T3, T3p5, T5p5...\n";
  constexpr std::uint32_t kRows = 32u;
  constexpr std::uint32_t kCols = 128u;
  std::mt19937 rng(1337u);
  std::normal_distribution<float> norm(0.0f, 0.05f);
  std::vector<float> w(kRows * kCols);
  for (float& v : w) v = norm(rng);

  const std::array<std::pair<Fitq2Code, double>, 6> cases = {{
      {Fitq2Code::T1p5, 7.5},
      {Fitq2Code::T2, 10.5},
      {Fitq2Code::T2p5, 13.5},
      {Fitq2Code::T3, 16.0},
      {Fitq2Code::T3p5, 19.0},
      {Fitq2Code::T5p5, 30.0},
  }};

  double prev_snr = 0.0;
  Fitq2QuantOptions opts;
  opts.beam_width = 128u;
  for (const auto& [code, min_db] : cases) {
    Fitq2QuantResult res;
    std::string err;
    const bool ok = quantize_matrix_fitq2_host(w.data(), kRows, kCols, code, 0xCAFEBABEull,
                                               nullptr, opts, res, err);
    check(ok, std::string("quantize_matrix_fitq2_host ") + fitq2_code_name(code) + ": " + err);

    std::uint32_t dr = 0u, dc = 0u;
    std::vector<float> dq;
    const bool dok = dequantize_matrix_fitq2(res.blob.data(), res.blob.size(), dr, dc, dq, err);
    check(dok && dr == kRows && dc == kCols,
          std::string("dequantize_matrix_fitq2 ") + fitq2_code_name(code) + ": " + err);

    const double snr = compute_snr_db(w, dq);
    std::cout << "  " << fitq2_code_name(code) << ": reported=" << res.snr_after_refit_db
              << " dB, round-trip=" << snr << " dB (min=" << min_db << " dB, bytes="
              << res.blob.size() << ")\n";
    check(std::fabs(snr - res.snr_after_refit_db) < 0.05,
          std::string("reported vs dequantized SNR parity for ") + fitq2_code_name(code));
    check(snr >= min_db, std::string("SNR floor for ") + fitq2_code_name(code));
    check(snr > prev_snr, std::string("strictly monotonic SNR progression at ") + fitq2_code_name(code));
    prev_snr = snr;
  }
}

void test_block_ldlq_beats_rtn() {
  std::cout << "[TEST] Block-LDLQ + multi-damping beats naive RTN under correlated Hessian...\n";
  constexpr std::uint32_t kRows = 32u;
  constexpr std::uint32_t kCols = 128u;
  std::mt19937 rng(777u);
  std::normal_distribution<float> norm(0.0f, 1.0f);

  std::vector<float> w(kRows * kCols);
  for (float& v : w) v = norm(rng) * 0.1f;

  // Build strongly correlated PSD Hessian H = X^T X / N + 1e-4 * I (rank-16 dominant subspace).
  constexpr std::size_t kSamples = 16u;
  std::vector<double> x(kSamples * kCols);
  for (double& v : x) v = static_cast<double>(norm(rng));
  std::vector<double> h(kCols * kCols, 0.0);
  for (std::size_t s = 0u; s < kSamples; ++s) {
    for (std::size_t i = 0u; i < kCols; ++i) {
      for (std::size_t j = 0u; j < kCols; ++j) {
        h[i * kCols + j] += x[s * kCols + i] * x[s * kCols + j] / static_cast<double>(kSamples);
      }
    }
  }
  for (std::size_t i = 0u; i < kCols; ++i) h[i * kCols + i] += 1e-3;

  Fitq2QuantOptions opts;
  opts.beam_width = 64u;
  opts.damp_candidates = {1e-3, 1e-2, 5e-2};

  Fitq2QuantResult rtn_res, ldlq_res;
  std::string err;
  check(quantize_matrix_fitq2_host(w.data(), kRows, kCols, Fitq2Code::T2p5, 0x9999ull, nullptr,
                                   opts, rtn_res, err),
        "RTN quantize ok");
  check(quantize_matrix_fitq2_host(w.data(), kRows, kCols, Fitq2Code::T2p5, 0x9999ull, h.data(),
                                   opts, ldlq_res, err),
        "Block-LDLQ quantize ok");

  std::uint32_t dr = 0u, dc = 0u;
  std::vector<float> q_rtn, q_ldlq;
  check(dequantize_matrix_fitq2(rtn_res.blob.data(), rtn_res.blob.size(), dr, dc, q_rtn, err),
        "dequant RTN ok");
  check(dequantize_matrix_fitq2(ldlq_res.blob.data(), ldlq_res.blob.size(), dr, dc, q_ldlq, err),
        "dequant LDLQ ok");

  const double err_rtn = compute_h_weighted_err(w, q_rtn, h, kRows, kCols);
  const double err_ldlq = compute_h_weighted_err(w, q_ldlq, h, kRows, kCols);
  const double gain_db = 10.0 * std::log10(err_rtn / std::max(1e-30, err_ldlq));
  std::cout << "  H-weighted error: RTN=" << err_rtn << ", Block-LDLQ=" << err_ldlq
            << " (gain=+" << gain_db << " dB, selected_damp=" << ldlq_res.selected_damp << ")\n";
  check(err_ldlq < err_rtn * 0.85, "Block-LDLQ strictly reduces Hessian-weighted error by >15%");
}

void test_q8_and_q6k_codecs() {
  std::cout << "[TEST] Q8_0 and Q6_K codec round-trip SNR...\n";
  std::mt19937 rng(9001u);
  std::normal_distribution<float> norm(0.0f, 0.25f);
  std::vector<float> v(4096u);
  for (float& x : v) x = norm(rng);

  std::vector<std::uint8_t> b8, b6;
  std::vector<float> d8, d6;
  std::string err;
  check(quant_q8_0(v.data(), v.size(), b8, err) && b8.size() == (v.size() / 32u) * 34u, "quant_q8_0");
  check(dequant_q8_0(b8.data(), v.size(), d8, err), "dequant_q8_0");
  const double snr8 = compute_snr_db(v, d8);
  std::cout << "  Q8_0 SNR = " << snr8 << " dB\n";
  check(snr8 > 38.0, "Q8_0 SNR > 38 dB");

  check(quant_q6_k(v.data(), v.size(), b6, err) && b6.size() == (v.size() / 256u) * 210u, "quant_q6_k");
  check(dequant_q6_k(b6.data(), v.size(), d6, err), "dequant_q6_k");
  const double snr6 = compute_snr_db(v, d6);
  std::cout << "  Q6_K SNR = " << snr6 << " dB\n";
  check(snr6 > 30.0, "Q6_K SNR > 30 dB");
}

void test_dory2_plans_and_schedules() {
  std::cout << "[TEST] Dory 2.0 Sturmian bit-allocation plans & determinism...\n";
  const auto cfg = default_dory2_config();
  std::string err;

  auto run_plan = [&](Dory2Schedule sched, double target_bpw) {
    Dory2PlanOptions opts;
    opts.schedule = sched;
    opts.target_bpw = target_bpw;
    opts.loop_boost = 1.60;
    opts.sturmian_eps = 0.20;
    opts.gqa_mode = "q8_0";
    opts.loop_adapter_mode = "q8_0";
    opts.mouth_mode = "q8_0";
    Dory2Fitq2Plan plan;
    check(build_dory2_fitq2_plan(cfg, opts, plan, err),
          std::string("build_dory2_fitq2_plan ") + dory2_schedule_name(sched) + ": " + err);
    return plan;
  };

  const auto p_elr_a = run_plan(Dory2Schedule::ElrLoopSturmian, 3.00);
  const auto p_elr_b = run_plan(Dory2Schedule::ElrLoopSturmian, 3.00);
  const auto p_kolmo = run_plan(Dory2Schedule::KolmoSqrt3, 3.00);
  const auto p_greedy = run_plan(Dory2Schedule::Greedy, 3.00);

  check(p_elr_a.entries.size() == 774u, "exact 774 Dory2 tensors planned");
  check(p_elr_a.actual_trunk_bpw <= 3.001, "ELR plan obeys 3.00 bpw target");
  check(p_kolmo.actual_trunk_bpw <= 3.001, "Kolmo plan obeys 3.00 bpw target");
  check(p_greedy.actual_trunk_bpw <= 3.001, "Greedy plan obeys 3.00 bpw target");

  // Determinism check: two identical calls produce bit-identical assignments.
  bool identical = true;
  std::size_t diff_elr_kolmo = 0u, diff_elr_greedy = 0u;
  for (std::size_t i = 0u; i < p_elr_a.entries.size(); ++i) {
    if (p_elr_a.entries[i].format != p_elr_b.entries[i].format) identical = false;
    if (p_elr_a.entries[i].format != p_kolmo.entries[i].format) ++diff_elr_kolmo;
    if (p_elr_a.entries[i].format != p_greedy.entries[i].format) ++diff_elr_greedy;
  }
  check(identical, "ELR plan is 100% deterministic");
  check(diff_elr_kolmo > 10u, "ELR plan differs meaningfully from Kolmo plan");
  check(diff_elr_greedy > 10u, "ELR plan differs meaningfully from Greedy plan");

  // Verify ELR protects recurrent ring (layers 14..37) with strictly higher average bpw than input/output.
  double rec_bits = 0.0, rec_params = 0.0, io_bits = 0.0, io_params = 0.0;
  for (const auto& e : p_elr_a.entries) {
    if (!e.in_trunk_budget) continue;
    const double bpw = fitq2_nominal_bpw(format_to_fitq2_code(e.format));
    if (e.layer >= 14 && e.layer < 38) {
      rec_bits += bpw * static_cast<double>(e.param_count);
      rec_params += static_cast<double>(e.param_count);
    } else {
      io_bits += bpw * static_cast<double>(e.param_count);
      io_params += static_cast<double>(e.param_count);
    }
  }
  const double rec_bpw = rec_bits / rec_params;
  const double io_bpw = io_bits / io_params;
  std::cout << "  ELR 3.00 plan: actual_trunk=" << p_elr_a.actual_trunk_bpw
            << " bpw, recurrent_ring=" << rec_bpw << " bpw, io_layers=" << io_bpw
            << " bpw, total_gib="
            << (static_cast<double>(p_elr_a.total_payload_bytes) / (1024.0 * 1024.0 * 1024.0))
            << " GiB (diff_vs_kolmo=" << diff_elr_kolmo
            << ", diff_vs_greedy=" << diff_elr_greedy << ")\n";
  check(rec_bpw > io_bpw + 0.15, "ELR loop_boost gives recurrent ring strictly higher bpw than I/O");

  // Verify control/norm tensors are ALWAYS kept in F32/BF16 regardless of target_bpw.
  const auto p_low = run_plan(Dory2Schedule::ElrLoopSturmian, 2.50);
  check(p_low.actual_trunk_bpw <= 2.501, "ELR 2.50 plan obeys target_bpw");
  for (const auto& e : p_low.entries) {
    if (e.component == Dory2Component::ControlNorm || e.component == Dory2Component::LoopHeadSeam) {
      check(e.format == Dory2MatFormat::F32 || e.format == Dory2MatFormat::BF16,
            "control/seam tensor protected: " + e.name);
    }
  }
}

void test_gguf_v3_roundtrip() {
  std::cout << "[TEST] GGUF v3 streaming write & read round-trip...\n";
  const std::string tmp_path =
      (std::filesystem::temp_directory_path() / "dory2_fitq2_codec_unit_test.gguf").string();

  std::mt19937 rng(2026u);
  std::normal_distribution<float> norm(0.0f, 0.1f);
  std::vector<float> w_ftq(16u * 128u), w_q8(64u), w_f32(32u);
  for (float& x : w_ftq) x = norm(rng);
  for (float& x : w_q8) x = norm(rng);
  for (float& x : w_f32) x = norm(rng);

  Fitq2QuantResult ftq_res;
  std::vector<std::uint8_t> q8_bytes;
  std::string err;
  Fitq2QuantOptions opts;
  opts.beam_width = 32u;
  check(quantize_matrix_fitq2_host(w_ftq.data(), 16u, 128u, Fitq2Code::T3p5, 77u, nullptr, opts,
                                   ftq_res, err),
        "GGUF FTQ2 encode");
  check(quant_q8_0(w_q8.data(), w_q8.size(), q8_bytes, err), "GGUF Q8_0 encode");
  const auto f32_bytes = encode_f32_bytes(w_f32.data(), w_f32.size());

  std::vector<GgufKv> kvs = {
      GgufKv::make_str("general.architecture", "dory2"),
      GgufKv::make_str("kps.mixa.format", "fitq2_dory2_v1"),
      GgufKv::make_u32("dory2.num_hidden_layers", 52u),
      GgufKv::make_f32("dory2.rms_norm_eps", 1e-5f),
      GgufKv::make_bool("dory2.loop_input_mixing", true),
      GgufKv::make_str_array("dory2.layer_types", {"linear_attention", "mlp"}),
  };
  std::vector<GgufTensorSpec> specs = {
      {"model.layers.0.mixer.q_proj.weight", {ftq_res.blob.size()}, kGgufTypeI8, ftq_res.blob.size(), 0u},
      {"model.layers.5.mixer.q_proj.weight", {64u}, kGgufTypeQ8_0, q8_bytes.size(), 0u},
      {"model.norm_f.weight", {32u}, kGgufTypeF32, f32_bytes.size(), 0u},
  };

  GgufStreamingWriter writer;
  check(writer.begin(tmp_path, kvs, specs, err), "GGUF begin: " + err);
  check(writer.write_next_tensor(specs[0].name, ftq_res.blob.data(), ftq_res.blob.size(), err),
        "GGUF write tensor 0: " + err);
  check(writer.write_next_tensor(specs[1].name, q8_bytes.data(), q8_bytes.size(), err),
        "GGUF write tensor 1: " + err);
  check(writer.write_next_tensor(specs[2].name, f32_bytes.data(), f32_bytes.size(), err),
        "GGUF write tensor 2: " + err);
  check(writer.finish(err), "GGUF finish: " + err);

  GgufParsedFile parsed;
  check(parse_gguf_header(tmp_path, parsed, err), "parse_gguf_header: " + err);
  check(parsed.version == 3u, "GGUF version == 3");
  check(parsed.kvs["general.architecture"].str_val == "dory2", "general.architecture == dory2");
  check(parsed.kvs["kps.mixa.format"].str_val == "fitq2_dory2_v1", "kps.mixa.format == fitq2_dory2_v1");
  check(parsed.kvs["dory2.num_hidden_layers"].u32_val == 52u, "dory2.num_hidden_layers == 52");
  check((parsed.data_start % 32u) == 0u, "GGUF data_start 32B aligned");
  check(parsed.tensors.size() == 3u, "GGUF tensor count == 3");

  // Read back the FTQ2 tensor bytes from the GGUF and verify bit-exact match.
  std::ifstream in(tmp_path, std::ios::binary);
  const auto& sp0 = parsed.tensors["model.layers.0.mixer.q_proj.weight"];
  in.seekg(static_cast<std::streamoff>(parsed.data_start + sp0.offset), std::ios::beg);
  std::vector<std::uint8_t> read_blob(sp0.ne[0]);
  in.read(reinterpret_cast<char*>(read_blob.data()), static_cast<std::streamsize>(read_blob.size()));
  check(read_blob == ftq_res.blob, "GGUF FTQ2 payload bit-exact round-trip");

  std::filesystem::remove(tmp_path);
}

void test_block128_hessian_ldlq_parity() {
  std::cout << "[TEST] Block-128 Hessian Hadamard + Reverse-LDLQ matches dense block-diag...\n";
  constexpr std::size_t cols = 256u;
  constexpr std::size_t n_blk = cols / 128u;
  std::mt19937 rng(777u);
  std::normal_distribution<double> nd(0.0, 1.0);

  std::vector<double> h_blk(n_blk * 128u * 128u, 0.0);
  std::vector<double> h_dense(cols * cols, 0.0);
  for (std::size_t b = 0u; b < n_blk; ++b) {
    // Form SPD 128x128 block: A^T A / 16 + 0.1 I
    std::vector<double> a(16u * 128u);
    for (double& v : a) v = nd(rng);
    for (std::size_t i = 0u; i < 128u; ++i) {
      for (std::size_t j = 0u; j < 128u; ++j) {
        double s = (i == j) ? 0.1 : 0.0;
        for (std::size_t k = 0u; k < 16u; ++k) s += a[k * 128u + i] * a[k * 128u + j] / 16.0;
        h_blk[b * 128u * 128u + i * 128u + j] = s;
        h_dense[(b * 128u + i) * cols + (b * 128u + j)] = s;
      }
    }
  }
  std::vector<float> suh;
  std::vector<std::uint8_t> bits;
  make_suh_signs(cols, 12345ull, suh, bits);

  const auto hr_blk = had128_fwd_hessian_blk128(h_blk.data(), cols, suh.data());
  const auto hr_dense = had128_fwd_hessian(h_dense.data(), cols, suh.data());
  double max_hr_diff = 0.0;
  for (std::size_t b = 0u; b < n_blk; ++b) {
    for (std::size_t i = 0u; i < 128u; ++i) {
      for (std::size_t j = 0u; j < 128u; ++j) {
        max_hr_diff = std::max(
            max_hr_diff,
            std::fabs(hr_blk[b * 128u * 128u + i * 128u + j] -
                      hr_dense[(b * 128u + i) * cols + (b * 128u + j)]));
      }
    }
  }
  check(max_hr_diff < 1e-11, "had128_fwd_hessian_blk128 matches dense exactly");

  std::vector<float> u_blk, u_dense;
  check(factor_reverse_ldlq_blk128_f64(hr_blk.data(), cols, 0.01, u_blk), "blk128 factor ok");
  check(factor_reverse_ldlq_f64(hr_dense.data(), cols, 0.01, u_dense), "dense factor ok");
  double max_u_diff = 0.0;
  for (std::size_t b = 0u; b < n_blk; ++b) {
    for (std::size_t i = 0u; i < 128u; ++i) {
      for (std::size_t j = 0u; j < 128u; ++j) {
        max_u_diff = std::max(
            max_u_diff,
            std::fabs(static_cast<double>(u_blk[b * 128u * 128u + i * 128u + j]) -
                      static_cast<double>(u_dense[(b * 128u + i) * cols + (b * 128u + j)])));
      }
    }
  }
  std::cout << "  max |H_rot_blk - H_rot_dense| = " << max_hr_diff
            << ", max |U_blk - U_dense| = " << max_u_diff << "\n";
  check(max_u_diff < 1e-6, "factor_reverse_ldlq_blk128_f64 matches dense Reverse-LDLQ");
}

std::uint32_t funnelshift_r_host(std::uint32_t lo, std::uint32_t hi, std::uint32_t shift) noexcept {
  const std::uint64_t comb = (static_cast<std::uint64_t>(hi) << 32u) | static_cast<std::uint64_t>(lo);
  return static_cast<std::uint32_t>(comb >> (shift & 31u));
}

std::int32_t dp4a_host(std::int32_t a, std::int32_t b, std::int32_t c) noexcept {
  std::int8_t av[4], bv[4];
  std::memcpy(av, &a, 4);
  std::memcpy(bv, &b, 4);
  return c + static_cast<std::int32_t>(av[0]) * bv[0] + static_cast<std::int32_t>(av[1]) * bv[1] +
         static_cast<std::int32_t>(av[2]) * bv[2] + static_cast<std::int32_t>(av[3]) * bv[3];
}

void test_relu2_equalization_and_hessian_congruence() {
  std::cout << "[TEST] ReLU^2 degree-2 equalization exact invariance & Hessian congruence...\n";
  using namespace kps::keel::dory2_fitq2_gems;
  constexpr std::size_t D = 64u;
  constexpr std::size_t H = 256u;  // 2 Hadamard-128 superblocks
  constexpr std::size_t N = 48u;

  std::mt19937 rng(20261229u);
  std::normal_distribution<float> nd(0.0f, 0.25f);

  std::vector<float> w_up(H * D), w_down(D * H), x_in(N * D);
  for (float& v : x_in) v = nd(rng);

  // Inject realistic heavy-tailed ReLU^2 channel skew + 8 dead neurons.
  for (std::size_t j = 0u; j < H; ++j) {
    const float spike = (j % 19u == 0u) ? 6.5f : ((j % 7u == 0u) ? 0.22f : 1.0f);
    const bool is_dead = (j % 32u == 31u);
    for (std::size_t c = 0u; c < D; ++c) {
      w_up[j * D + c] = is_dead ? 0.0f : (nd(rng) * spike);
      w_down[c * H + j] = nd(rng) * ((j % 13u == 0u) ? 4.0f : 1.0f);
    }
  }

  auto eval_mlp = [&](const std::vector<float>& up, const std::vector<float>& dn,
                      std::vector<float>& z_out) -> std::vector<float> {
    z_out.assign(N * H, 0.0f);
    std::vector<float> y(N * D, 0.0f);
    for (std::size_t m = 0u; m < N; ++m) {
      for (std::size_t j = 0u; j < H; ++j) {
        double acc = 0.0;
        for (std::size_t c = 0u; c < D; ++c) acc += static_cast<double>(up[j * D + c]) * x_in[m * D + c];
        const double r = std::max(0.0, acc);
        z_out[m * H + j] = static_cast<float>(r * r);
      }
      for (std::size_t r = 0u; r < D; ++r) {
        double acc = 0.0;
        for (std::size_t j = 0u; j < H; ++j) acc += static_cast<double>(dn[r * H + j]) * z_out[m * H + j];
        y[m * D + r] = static_cast<float>(acc);
      }
    }
    return y;
  };

  std::vector<float> z_orig;
  const auto y_orig = eval_mlp(w_up, w_down, z_orig);

  std::vector<double> h_diag(H, 0.0);
  std::vector<double> h_dense(H * H, 0.0);
  std::vector<double> h_blk128((H / 128u) * 128u * 128u, 0.0);
  for (std::size_t m = 0u; m < N; ++m) {
    for (std::size_t i = 0u; i < H; ++i) {
      const double zi = z_orig[m * H + i];
      h_diag[i] += (zi * zi) / static_cast<double>(N);
      for (std::size_t k = 0u; k < H; ++k) {
        h_dense[i * H + k] += (zi * z_orig[m * H + k]) / static_cast<double>(N);
      }
    }
    for (std::size_t b = 0u; b < H / 128u; ++b) {
      for (std::size_t i = 0u; i < 128u; ++i) {
        const double zi = z_orig[m * H + b * 128u + i];
        for (std::size_t k = 0u; k < 128u; ++k) {
          h_blk128[(b * 128u + i) * 128u + k] += (zi * z_orig[m * H + b * 128u + k]) / static_cast<double>(N);
        }
      }
    }
  }

  std::vector<double> a, a2;
  Relu2EqualizeStats st{};
  Relu2EqualizeOptions opts{};
  compute_relu2_equalization_scales(w_down.data(), D, H, h_diag.data(), opts, a, a2, &st);

  auto w_up_eq = w_up;
  auto w_dn_eq = w_down;
  auto h_blk_eq = h_blk128;
  auto h_den_eq = h_dense;
  apply_relu2_equalization_in_place(w_up_eq.data(), w_dn_eq.data(), D, H, a, a2, h_blk_eq.data(),
                                    h_den_eq.data());

  std::vector<float> z_eq;
  const auto y_eq = eval_mlp(w_up_eq, w_dn_eq, z_eq);

  double max_y_diff = 0.0, y_rms = 0.0;
  for (std::size_t i = 0u; i < y_orig.size(); ++i) {
    max_y_diff = std::max(max_y_diff, std::fabs(static_cast<double>(y_orig[i]) - y_eq[i]));
    y_rms += static_cast<double>(y_orig[i]) * y_orig[i];
  }
  y_rms = std::sqrt(y_rms / static_cast<double>(y_orig.size()));
  std::cout << "  active=" << st.active_neurons << " dead=" << st.dead_neurons
            << " a_range=[" << st.min_a << ", " << st.max_a << "]"
            << " col_crest=" << st.max_col_ratio_before << " -> " << st.max_col_ratio_after
            << " rel_forward_err=" << (max_y_diff / y_rms) << "\n";
  check(st.dead_neurons >= 8u, "dead neurons detected and guarded at a_j = 1.0");
  check((max_y_diff / y_rms) < 1e-6, "exact 0.0000 KLD forward invariance (< 1e-6 FP32)");

  auto calc_phi = [&](const std::vector<float>& dn, const std::vector<double>& h_blk) -> double {
    double phi_sum = 0.0;
    for (std::size_t b = 0u; b < H / 128u; ++b) {
      double w_sq = 0.0, h_tr = 0.0;
      for (std::size_t i = 0u; i < 128u; ++i) {
        const std::size_t j = b * 128u + i;
        for (std::size_t r = 0u; r < D; ++r) {
          const double v = dn[r * H + j];
          w_sq += v * v;
        }
        h_tr += h_blk[(b * 128u + i) * 128u + i];
      }
      phi_sum += w_sq * h_tr;
    }
    return phi_sum;
  };
  const double phi_before = calc_phi(w_down, h_blk128);
  const double phi_after = calc_phi(w_dn_eq, h_blk_eq);
  std::cout << "  Hadamard-128 joint energy bound Phi: " << phi_before << " -> " << phi_after
            << " (" << (100.0 * (1.0 - phi_after / phi_before)) << "% reduction)\n";
  check(phi_after < 0.25 * phi_before, "Hadamard-128 Cauchy-Schwarz quantization bound reduced > 4x");

  std::vector<float> dw(D * H);
  for (float& v : dw) v = nd(rng) * 0.02f;
  double emp_err = 0.0;
  for (std::size_t m = 0u; m < N; ++m) {
    for (std::size_t r = 0u; r < D; ++r) {
      double acc = 0.0;
      for (std::size_t j = 0u; j < H; ++j) acc += static_cast<double>(dw[r * H + j]) * z_eq[m * H + j];
      emp_err += (acc * acc) / static_cast<double>(N);
    }
  }
  double tr_err = 0.0;
  for (std::size_t r = 0u; r < D; ++r) {
    for (std::size_t i = 0u; i < H; ++i) {
      double acc = 0.0;
      for (std::size_t k = 0u; k < H; ++k) acc += h_den_eq[i * H + k] * dw[r * H + k];
      tr_err += dw[r * H + i] * acc;
    }
  }
  const double rel_cong = std::fabs(emp_err - tr_err) / std::max(1e-30, emp_err);
  std::cout << "  Hessian congruence check: empirical=" << emp_err << " tr(dW H_eq dW^T)=" << tr_err
            << " rel_diff=" << rel_cong << "\n";
  check(rel_cong < 1e-6, "in-memory Hessian congruence matches post-equalization activations (< 1e-6)");

  const double e_fast = compute_per_param_hessian_energy_blk128(w_dn_eq.data(), D, H, h_blk_eq.data());
  double e_ref = 0.0;
  for (std::size_t b = 0u; b < H / 128u; ++b) {
    for (std::size_t r = 0u; r < D; ++r) {
      for (std::size_t i = 0u; i < 128u; ++i) {
        double acc = 0.0;
        for (std::size_t k = 0u; k < 128u; ++k) {
          acc += h_blk_eq[(b * 128u + i) * 128u + k] * w_dn_eq[r * H + b * 128u + k];
        }
        e_ref += w_dn_eq[r * H + b * 128u + i] * acc;
      }
    }
  }
  e_ref /= static_cast<double>(D * H);
  check(std::fabs(e_fast - e_ref) / std::max(1e-30, e_ref) < 1e-9,
        "compute_per_param_hessian_energy_blk128 exact match");
}

void test_q8_0_funnelshift_dp4a_parity() {
  std::cout << "[TEST] Aligned funnel-shift + dp4a Q8_0 decode parity (odd & even 34B blocks)...\n";
  constexpr std::uint32_t kRows = 7u;
  constexpr std::uint32_t kCols = 256u;
  constexpr std::uint32_t kNBlks = kCols / 32u;

  std::mt19937 rng(42u);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> w(kRows * kCols), x(kCols);
  for (float& v : w) v = nd(rng);
  for (float& v : x) v = nd(rng);

  alignas(32) std::uint8_t w_q8[kRows * kNBlks * 34u] = {};
  for (std::uint32_t b = 0u; b < kRows * kNBlks; ++b) {
    const float* src = w.data() + b * 32u;
    std::uint8_t* dst = w_q8 + b * 34u;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
    const std::uint16_t d_bits = f32_to_f16_bits(amax / 127.0f);
    const float d = f16_bits_to_f32(d_bits);
    std::memcpy(dst, &d_bits, 2u);
    for (int i = 0; i < 32; ++i) {
      const int q = std::clamp(static_cast<int>(std::lround(src[i] / d)), -127, 127);
      dst[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
    }
  }

  std::vector<std::int32_t> x_q8_i32(kCols / 4u);
  std::vector<float> x_d(kNBlks);
  std::vector<float> x_q8_deq(kCols);
  for (std::uint32_t b = 0u; b < kNBlks; ++b) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32u + i]));
    const float d = amax / 127.0f;
    x_d[b] = d;
    for (int g = 0; g < 8; ++g) {
      std::uint32_t pk = 0u;
      for (int lane = 0; lane < 4; ++lane) {
        const int idx = b * 32 + g * 4 + lane;
        const int q = (d > 0.0f) ? std::clamp(static_cast<int>(std::lround(x[idx] / d)), -127, 127) : 0;
        x_q8_deq[idx] = static_cast<float>(q) * d;
        pk |= (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q))) << (8 * lane));
      }
      x_q8_i32[b * 8u + g] = static_cast<std::int32_t>(pk);
    }
  }

  for (std::uint32_t r = 0u; r < kRows; ++r) {
    double ref_acc = 0.0;
    for (std::uint32_t b = 0u; b < kNBlks; ++b) {
      const std::uint8_t* blk = w_q8 + (r * kNBlks + b) * 34u;
      std::uint16_t d_bits = 0u;
      std::memcpy(&d_bits, blk, 2u);
      const float dw = f16_bits_to_f32(d_bits);
      for (int i = 0; i < 32; ++i) {
        ref_acc += static_cast<double>(dw * static_cast<float>(static_cast<std::int8_t>(blk[2 + i]))) *
                   x_q8_deq[b * 32u + i];
      }
    }

    float dp4a_acc = 0.0f;
    for (std::uint32_t b = 0u; b < kNBlks; ++b) {
      const std::size_t byte_off = (r * kNBlks + b) * 34u;
      const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(w_q8 + byte_off);
      const auto* w32 = reinterpret_cast<const std::uint32_t*>(addr & ~std::uintptr_t{3u});
      const bool odd_half = (addr & 2u) != 0u;
      const std::uint16_t d_bits =
          odd_half ? static_cast<std::uint16_t>(w32[0] >> 16u) : static_cast<std::uint16_t>(w32[0] & 0xFFFFu);
      const float dw = f16_bits_to_f32(d_bits);
      std::int32_t isum = 0;
      for (int g = 0; g < 8; ++g) {
        const std::uint32_t qw = odd_half ? w32[1 + g] : funnelshift_r_host(w32[g], w32[g + 1], 16u);
        isum = dp4a_host(static_cast<std::int32_t>(qw), x_q8_i32[b * 8u + g], isum);
      }
      dp4a_acc += (dw * x_d[b]) * static_cast<float>(isum);
    }
    check(std::fabs(dp4a_acc - static_cast<float>(ref_acc)) < 1e-4f,
          "aligned funnel-shift dp4a Q8_0 matches scalar Q8_0 exactly");
  }
}

void test_q6_k_single_row_decode() {
  std::cout << "[TEST] Single-row Q6_K dequantizer parity against codec...\n";
  constexpr std::size_t kRows = 3u;
  constexpr std::size_t kCols = 512u;
  std::mt19937 rng(99u);
  std::normal_distribution<float> nd(0.0f, 0.4f);
  std::vector<float> orig(kRows * kCols);
  for (float& v : orig) v = nd(rng);

  std::vector<std::uint8_t> packed;
  std::vector<float> full_deq;
  std::string err;
  check(quant_q6_k(orig.data(), orig.size(), packed, err), "quant_q6_k for row decode test");
  check(dequant_q6_k(packed.data(), orig.size(), full_deq, err), "dequant_q6_k reference");

  double sig = 0.0, err2 = 0.0, max_row_diff = 0.0;
  for (std::size_t r = 0u; r < kRows; ++r) {
    std::vector<float> row_out(kCols, 0.0f);
    kps::keel::dory2_fitq2_gems::dequant_q6_k_row(packed.data() + r * (kCols / 256u) * 210u, kCols,
                                                  row_out.data());
    for (std::size_t c = 0u; c < kCols; ++c) {
      const double o = orig[r * kCols + c];
      const double d = o - row_out[c];
      sig += o * o;
      err2 += d * d;
      max_row_diff = std::max(max_row_diff, std::fabs(static_cast<double>(full_deq[r * kCols + c]) - row_out[c]));
    }
  }
  const double snr_db = 10.0 * std::log10(sig / err2);
  std::cout << "  dequant_q6_k_row SNR = " << snr_db << " dB, max_diff_vs_codec = " << max_row_diff << "\n";
  check(snr_db > 30.0, "dequant_q6_k_row SNR > 30 dB");
  check(max_row_diff < 1e-6, "dequant_q6_k_row matches full dequant_q6_k bit-for-bit");
}

void test_embed_mode_decoupling_and_elr_emp_gdp_protection() {
  std::cout << "[TEST] Decoupled --embed-mode & elr_loop_sturmian_emp GDP q/k protection...\n";
  const auto cfg = default_dory2_config();
  std::string err;

  auto find_fmt = [](const Dory2Fitq2Plan& p, const std::string& name) {
    for (const auto& e : p.entries) {
      if (e.name == name) return e.format;
    }
    return Dory2MatFormat::F32;
  };

  // 1. mouth_mode=q6_k with empty embed_mode automatically keeps embed_tokens at Q8_0 (0 GPU VRAM).
  {
    Dory2PlanOptions opts;
    opts.mouth_mode = "q6_k";
    opts.embed_mode = "";
    Dory2Fitq2Plan plan;
    check(build_dory2_fitq2_plan(cfg, opts, plan, err), "mouth q6_k default embed: " + err);
    check(plan.options.embed_mode == "q8_0", "mouth=q6_k resolves empty embed_mode to q8_0");
    check(find_fmt(plan, "lm_head.weight") == Dory2MatFormat::Q6_K, "lm_head uses Q6_K");
    check(find_fmt(plan, "model.embed_tokens.weight") == Dory2MatFormat::Q8_0, "embed_tokens stays Q8_0");
  }
  // 2. Explicit embed_mode=bf16 with mouth_mode=q6_k.
  {
    Dory2PlanOptions opts;
    opts.mouth_mode = "q6_k";
    opts.embed_mode = "bf16";
    Dory2Fitq2Plan plan;
    check(build_dory2_fitq2_plan(cfg, opts, plan, err), "mouth q6_k + embed bf16: " + err);
    check(find_fmt(plan, "lm_head.weight") == Dory2MatFormat::Q6_K, "lm_head Q6_K");
    check(find_fmt(plan, "model.embed_tokens.weight") == Dory2MatFormat::BF16, "embed_tokens BF16");
  }
  // 3. Explicit embed_mode=q6_k with mouth_mode=q6_k.
  {
    Dory2PlanOptions opts;
    opts.mouth_mode = "q6_k";
    opts.embed_mode = "q6_k";
    Dory2Fitq2Plan plan;
    check(build_dory2_fitq2_plan(cfg, opts, plan, err), "mouth q6_k + embed q6_k: " + err);
    check(find_fmt(plan, "model.embed_tokens.weight") == Dory2MatFormat::Q6_K, "explicit embed Q6_K");
  }
  // 4. Backward compatibility: mouth_mode=bf16 with empty embed_mode keeps embed_tokens BF16.
  {
    Dory2PlanOptions opts;
    opts.mouth_mode = "bf16";
    opts.embed_mode = "";
    Dory2Fitq2Plan plan;
    check(build_dory2_fitq2_plan(cfg, opts, plan, err), "mouth bf16 default embed: " + err);
    check(find_fmt(plan, "lm_head.weight") == Dory2MatFormat::BF16, "lm_head BF16");
    check(find_fmt(plan, "model.embed_tokens.weight") == Dory2MatFormat::BF16, "embed_tokens BF16");
  }

  // 5. elr_loop_sturmian_emp schedule parsing & GDP q_proj / k_proj protection vs untouched control.
  check(dory2_schedule_from_name("elr_loop_sturmian_emp") == Dory2Schedule::ElrLoopSturmianEmp,
        "schedule parse elr_loop_sturmian_emp");
  check(std::string(dory2_schedule_name(Dory2Schedule::ElrLoopSturmianEmp)) == "elr_loop_sturmian_emp",
        "schedule name elr_loop_sturmian_emp");

  Dory2PlanOptions o_ctrl;
  o_ctrl.schedule = Dory2Schedule::ElrLoopSturmian;
  o_ctrl.target_bpw = 2.75;
  Dory2Fitq2Plan p_ctrl;
  check(build_dory2_fitq2_plan(cfg, o_ctrl, p_ctrl, err), "control elr 2.75 plan");

  Dory2PlanOptions o_emp;
  o_emp.schedule = Dory2Schedule::ElrLoopSturmianEmp;
  o_emp.target_bpw = 2.75;
  Dory2Fitq2Plan p_emp;
  check(build_dory2_fitq2_plan(cfg, o_emp, p_emp, err), "emp elr 2.75 plan");

  Dory2PlanOptions o_flag = o_ctrl;
  o_flag.gdp_qk_protect = true;
  Dory2Fitq2Plan p_flag;
  check(build_dory2_fitq2_plan(cfg, o_flag, p_flag, err), "elr + gdp_qk_protect flag plan");

  check(p_emp.options.gdp_qk_protect, "elr_loop_sturmian_emp auto-enables gdp_qk_protect");
  check(!p_ctrl.options.gdp_qk_protect, "control elr keeps gdp_qk_protect disabled");
  for (std::size_t i = 0u; i < p_emp.entries.size(); ++i) {
    check(p_emp.entries[i].format == p_flag.entries[i].format,
          "elr_loop_sturmian_emp matches elr + gdp_qk_protect bit-for-bit");
  }

  auto avg_qk_bpw = [](const Dory2Fitq2Plan& p) {
    double bits = 0.0, params = 0.0;
    for (const auto& e : p.entries) {
      if (e.component == Dory2Component::GdpTrunk &&
          (e.name.ends_with(".mixer.q_proj.weight") || e.name.ends_with(".mixer.k_proj.weight"))) {
        bits += fitq2_nominal_bpw(format_to_fitq2_code(e.format)) * static_cast<double>(e.param_count);
        params += static_cast<double>(e.param_count);
      }
    }
    return bits / std::max(1.0, params);
  };
  const double qk_ctrl = avg_qk_bpw(p_ctrl);
  const double qk_emp = avg_qk_bpw(p_emp);
  std::cout << "  GDP q/k avg bpw @ 2.75 trunk: control=" << qk_ctrl
            << " -> elr_loop_sturmian_emp=" << qk_emp << "\n";
  check(qk_emp > qk_ctrl + 0.40, "elr_loop_sturmian_emp protects GDP q_proj & k_proj (> +0.40 bpw)");
  check(qk_emp >= 2.95, "elr_loop_sturmian_emp keeps GDP q/k avg >= 2.95 bpw at 2.75 trunk");

  // Blended-trunk FITQ2 v2 upward promotion (4.01 / 4.25 / 4.50 bpw) & bare_uniform control.
  for (const double target : {4.01, 4.25, 4.50}) {
    Dory2PlanOptions po;
    po.schedule = Dory2Schedule::OstrowskiSqrt3;
    po.gdp_qk_protect = true;
    po.target_bpw = target;
    Dory2Fitq2Plan pl;
    check(build_dory2_fitq2_plan(cfg, po, pl, err), "blended plan: " + err);
    std::size_t n_q8 = 0u;
    for (const auto& e : pl.entries) {
      if (e.in_trunk_budget && e.format == Dory2MatFormat::Q8_0) ++n_q8;
    }
    std::cout << "  Blended-trunk target=" << target << " -> actual_trunk=" << pl.actual_trunk_bpw
              << " bpw, total_bpw=" << pl.total_bpw << ", trunk_q8=" << n_q8
              << ", size=" << (double(pl.total_payload_bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";
    check(n_q8 >= 10u, "blended >3.50 promotes top-sensitivity trunk mats to Q8_0");
    check(std::fabs(pl.actual_trunk_bpw - target) <= 0.12, "blended trunk hits target band");
  }
  Dory2PlanOptions pb_o;
  pb_o.schedule = Dory2Schedule::BareUniform;
  pb_o.target_bpw = 3.00;
  Dory2Fitq2Plan pb;
  check(build_dory2_fitq2_plan(cfg, pb_o, pb, err), "bare_uniform 3.00 plan");
  check(std::fabs(pb.actual_trunk_bpw - 3.00) < 0.02, "bare_uniform 3.00 hits ~3.00 nominal (~3.03 stored)");
}

void test_measured_error_bank_planner_and_ceilings() {
  std::cout << "[TEST] Measured-error bank planner, max_err_bar auto-pin, and Q8_0/BF16 ceilings...\n";
  const auto cfg = default_dory2_config();
  std::string err;

  // Format short-name round-trip for all 10 Dory2MatFormat values.
  for (const Dory2MatFormat f :
       {Dory2MatFormat::F32, Dory2MatFormat::BF16, Dory2MatFormat::Q8_0, Dory2MatFormat::Q6_K,
        Dory2MatFormat::Fitq2T1p5, Dory2MatFormat::Fitq2T2, Dory2MatFormat::Fitq2T2p5,
        Dory2MatFormat::Fitq2T3, Dory2MatFormat::Fitq2T3p5, Dory2MatFormat::Fitq2T5p5}) {
    const auto parsed = dory2_format_from_name(dory2_format_short_name(f));
    check(parsed.has_value() && *parsed == f,
          std::string("dory2_format_from_name round-trip: ") + dory2_format_short_name(f));
  }

  // Build baseline plan to enumerate all trunk tensors.
  Dory2PlanOptions base_opts;
  base_opts.schedule = Dory2Schedule::Greedy;
  base_opts.target_bpw = 3.50;
  Dory2Fitq2Plan base_plan;
  check(build_dory2_fitq2_plan(cfg, base_opts, base_plan, err), "base plan for bank test: " + err);

  // Designate 6 "hot" outlier trunk matrices (rel_err @ T3p5 = 0.0025 > 0.001 bar)
  // and 6 "warm" matrices (rel_err @ T3p5 = 0.00075 <= 0.001 bar), rest "cool" (0.00020).
  const std::vector<std::string> hot_names = {
      "model.layers.0.mixer.q_proj.weight",
      "model.layers.1.mixer.down_proj.weight",
      "model.layers.14.mixer.out_proj.weight",
      "model.layers.24.mixer.up_proj.weight",
      "model.layers.37.mixer.k_proj.weight",
      "model.layers.50.mixer.v_proj.weight",
  };
  const std::vector<std::string> warm_names = {
      "model.layers.2.mixer.q_proj.weight",
      "model.layers.3.mixer.up_proj.weight",
      "model.layers.16.mixer.out_proj.weight",
      "model.layers.29.mixer.down_proj.weight",
      "model.layers.39.mixer.k_proj.weight",
      "model.layers.48.mixer.v_proj.weight",
  };
  auto is_in = [](const std::vector<std::string>& v, const std::string& s) {
    return std::find(v.begin(), v.end(), s) != v.end();
  };

  std::map<std::pair<std::string, Dory2MatFormat>, Dory2BankMetric> bank;
  for (const auto& e : base_plan.entries) {
    if (!e.in_trunk_budget) continue;
    const double base_t3p5 =
        is_in(hot_names, e.name) ? 0.0025 : (is_in(warm_names, e.name) ? 0.00075 : 0.00020);
    auto put = [&](Dory2MatFormat fmt, double rel) {
      Dory2BankMetric m;
      m.name = e.name;
      m.format = fmt;
      m.rel_err = rel;
      m.h_err_abs = rel * 100.0;
      m.snr_after_db = (rel > 0.0) ? (10.0 * std::log10(1.0 / rel)) : 99.0;
      m.snr_before_db = m.snr_after_db - 0.2;
      m.selected_damp = 0.01;
      m.payload_bytes = dory2_format_payload_bytes(fmt, e.shape);
      bank[{e.name, fmt}] = m;
    };
    put(Dory2MatFormat::Fitq2T1p5, base_t3p5 * 22.0);
    put(Dory2MatFormat::Fitq2T2, base_t3p5 * 10.0);
    put(Dory2MatFormat::Fitq2T2p5, base_t3p5 * 4.5);
    put(Dory2MatFormat::Fitq2T3, base_t3p5 * 2.1);
    put(Dory2MatFormat::Fitq2T3p5, base_t3p5);
    put(Dory2MatFormat::Q8_0, base_t3p5 * 0.004);
    put(Dory2MatFormat::BF16, 0.0);
  }

  auto find_fmt = [](const Dory2Fitq2Plan& p, const std::string& name) {
    for (const auto& e : p.entries) {
      if (e.name == name) return e.format;
    }
    return Dory2MatFormat::F32;
  };

  // 1. Pure measured-error greedy step-down @ 3.00 bpw keeps all hot & warm matrices at T3p5,
  //    stepping down low-rel_err cool matrices first.
  {
    Dory2PlanOptions po;
    po.schedule = Dory2Schedule::Greedy;
    po.target_bpw = 3.00;
    po.use_measured_errors = true;
    po.bank_metrics = bank;
    Dory2Fitq2Plan pl;
    check(build_dory2_fitq2_plan(cfg, po, pl, err), "measured greedy 3.00: " + err);
    check(pl.actual_trunk_bpw <= 3.001, "measured greedy 3.00 obeys budget");
    for (const auto& h : hot_names) {
      check(find_fmt(pl, h) == Dory2MatFormat::Fitq2T3p5, "hot matrix kept at T3p5: " + h);
    }
    for (const auto& w : warm_names) {
      check(find_fmt(pl, w) == Dory2MatFormat::Fitq2T3p5, "warm matrix kept at T3p5: " + w);
    }
    double cool_bits = 0.0, cool_params = 0.0;
    for (const auto& e : pl.entries) {
      if (e.in_trunk_budget && !is_in(hot_names, e.name) && !is_in(warm_names, e.name)) {
        cool_bits += dory2_format_nominal_bpw(e.format) * static_cast<double>(e.param_count);
        cool_params += static_cast<double>(e.param_count);
      }
    }
    check((cool_bits / cool_params) < 3.00, "cool matrices stepped down below 3.00 bpw");
  }

  // 2. max_err_bar = 0.001 auto-pins ALL 6 hot outliers to Q8_0 (with trunk_ceiling=q8_0)
  //    and holds them pinned even when stepping down to 3.00 bpw!
  {
    Dory2PlanOptions po;
    po.schedule = Dory2Schedule::Greedy;
    po.target_bpw = 3.00;
    po.use_measured_errors = true;
    po.max_err_bar = 0.001;
    po.trunk_ceiling = "q8_0";
    po.bank_metrics = bank;
    Dory2Fitq2Plan pl;
    check(build_dory2_fitq2_plan(cfg, po, pl, err), "max_err_bar q8_0 3.00: " + err);
    check(pl.auto_pinned_count == hot_names.size(),
          "max_err_bar=0.001 auto-pinned exactly 6 hot matrices");
    check(pl.actual_trunk_bpw <= 3.005, "max_err_bar 3.00 still obeys 3.00 bpw target");
    for (const auto& h : hot_names) {
      check(find_fmt(pl, h) == Dory2MatFormat::Q8_0, "hot outlier auto-pinned to Q8_0: " + h);
    }
    for (const auto& w : warm_names) {
      check(find_fmt(pl, w) != Dory2MatFormat::Q8_0, "warm matrix below bar not pinned: " + w);
    }
  }

  // 3. max_err_bar = 0.001 with trunk_ceiling = "bf16" auto-pins ALL 6 hot outliers to BF16!
  {
    Dory2PlanOptions po;
    po.schedule = Dory2Schedule::Greedy;
    po.target_bpw = 3.50;
    po.use_measured_errors = true;
    po.max_err_bar = 0.001;
    po.trunk_ceiling = "bf16";
    po.bank_metrics = bank;
    Dory2Fitq2Plan pl;
    check(build_dory2_fitq2_plan(cfg, po, pl, err), "max_err_bar bf16 3.50: " + err);
    check(pl.auto_pinned_count == hot_names.size(), "bf16 ceiling auto-pinned 6 hot matrices");
    for (const auto& h : hot_names) {
      check(find_fmt(pl, h) == Dory2MatFormat::BF16, "hot outlier auto-pinned to BF16: " + h);
    }
  }

  // 4. Blended-trunk upward promotion hits 4.01, 4.25, 4.50, 5.00 bpw cleanly with BOTH
  //    trunk_ceiling = "q8_0" AND trunk_ceiling = "bf16", prioritizing hot matrices first!
  for (const std::string ceiling : {"q8_0", "bf16"}) {
    const Dory2MatFormat expect_fmt =
        (ceiling == "bf16") ? Dory2MatFormat::BF16 : Dory2MatFormat::Q8_0;
    for (const double target : {4.01, 4.25, 4.50, 5.00}) {
      Dory2PlanOptions po;
      po.schedule = Dory2Schedule::Greedy;
      po.target_bpw = target;
      po.use_measured_errors = true;
      po.trunk_ceiling = ceiling;
      po.bank_metrics = bank;
      Dory2Fitq2Plan pl;
      check(build_dory2_fitq2_plan(cfg, po, pl, err),
            "measured upward " + ceiling + " @ " + std::to_string(target) + ": " + err);
      std::size_t n_promo = 0u;
      for (const auto& e : pl.entries) {
        if (e.in_trunk_budget && e.format == expect_fmt) ++n_promo;
      }
      std::cout << "  Measured blended ceiling=" << ceiling << " target=" << target
                << " -> actual_trunk=" << pl.actual_trunk_bpw << " bpw, promoted=" << n_promo
                << ", size=" << (double(pl.total_payload_bytes) / (1024.0 * 1024.0 * 1024.0))
                << " GiB\n";
      check(n_promo >= 6u, "promoted >= 6 matrices for " + ceiling + " @ " + std::to_string(target));
      check(std::fabs(pl.actual_trunk_bpw - target) <= 0.12,
            "blended trunk within 0.12 bpw for " + ceiling + " @ " + std::to_string(target));
      for (const auto& h : hot_names) {
        check(find_fmt(pl, h) == expect_fmt,
              "hot matrix prioritized for " + ceiling + " promotion: " + h);
      }
    }
  }

  // 5. trunk_ceiling = "t3p5" refuses upward promotion above 3.50 bpw.
  {
    Dory2PlanOptions po;
    po.schedule = Dory2Schedule::Greedy;
    po.target_bpw = 4.50;
    po.use_measured_errors = true;
    po.trunk_ceiling = "t3p5";
    po.bank_metrics = bank;
    Dory2Fitq2Plan pl;
    check(build_dory2_fitq2_plan(cfg, po, pl, err), "t3p5 ceiling plan: " + err);
    check(std::fabs(pl.actual_trunk_bpw - 3.50) < 1e-6, "t3p5 ceiling caps trunk at 3.50 bpw");
  }

  // 6. bare_uniform ignores bank_metrics and max_err_bar.
  {
    Dory2PlanOptions po;
    po.schedule = Dory2Schedule::BareUniform;
    po.target_bpw = 3.00;
    po.use_measured_errors = true;
    po.max_err_bar = 0.001;
    po.bank_metrics = bank;
    Dory2Fitq2Plan pl;
    check(build_dory2_fitq2_plan(cfg, po, pl, err), "bare_uniform ignores bank: " + err);
    check(!pl.options.use_measured_errors, "bare_uniform disables use_measured_errors");
    check(pl.auto_pinned_count == 0u, "bare_uniform does not auto-pin");
  }

  // 7. Measured-error + ELR Sturmian / GDP protection composition.
  {
    Dory2PlanOptions po;
    po.schedule = Dory2Schedule::ElrLoopSturmianEmp;
    po.target_bpw = 3.00;
    po.use_measured_errors = true;
    po.bank_metrics = bank;
    Dory2Fitq2Plan pl;
    check(build_dory2_fitq2_plan(cfg, po, pl, err), "measured elr_emp 3.00: " + err);
    check(pl.options.use_measured_errors, "measured elr_emp keeps use_measured_errors=true");
    check(pl.actual_trunk_bpw <= 3.001, "measured elr_emp obeys 3.00 bpw target");
    for (const auto& h : hot_names) {
      check(bank.count({h, Dory2MatFormat::Fitq2T3p5}) == 1u, "hot fixture exists: " + h);
      check(find_fmt(pl, h) == Dory2MatFormat::Fitq2T3p5, "measured elr_emp protects hot: " + h);
    }
    for (const auto& w : warm_names) {
      check(bank.count({w, Dory2MatFormat::Fitq2T3p5}) == 1u, "warm fixture exists: " + w);
    }
  }

  // 8. Invalid trunk_ceiling fails cleanly.
  {
    Dory2PlanOptions po;
    po.trunk_ceiling = "invalid_fmt";
    Dory2Fitq2Plan pl;
    check(!build_dory2_fitq2_plan(cfg, po, pl, err), "invalid trunk_ceiling rejected");
  }
}

void test_t5p5_bare_uniform_and_blended_tiers() {
  std::cout << "[TEST] T5p5 bare_uniform @ 5.50 (100% T5p5) & blended 4.50 (T3p5 + T5p5) plans...\n";
  const auto cfg = default_dory2_config();
  std::string err;

  // 1. bare_uniform @ 5.50 with allow_t5p5 -> 100% pure T5p5 (5.50 nominal / ~5.53 stored bpw).
  {
    Dory2PlanOptions po;
    po.schedule = Dory2Schedule::BareUniform;
    po.target_bpw = 5.50;
    po.allow_t5p5 = true;
    Dory2Fitq2Plan pl;
    check(build_dory2_fitq2_plan(cfg, po, pl, err), "bare_uniform 5.50 plan: " + err);
    std::size_t n_trunk = 0u, n_t5p5 = 0u;
    std::uint64_t gpu_bytes = 0u;
    for (const auto& e : pl.entries) {
      if (e.name != "model.embed_tokens.weight") gpu_bytes += e.payload_bytes;
      if (!e.in_trunk_budget) continue;
      ++n_trunk;
      if (e.format == Dory2MatFormat::Fitq2T5p5) ++n_t5p5;
    }
    const double gpu_gib = static_cast<double>(gpu_bytes) / (1024.0 * 1024.0 * 1024.0);
    std::cout << "  bare_uniform @ 5.50: actual_trunk=" << pl.actual_trunk_bpw
              << " bpw, t5p5=" << n_t5p5 << "/" << n_trunk
              << ", gpu_weights=" << gpu_gib << " GiB\n";
    check(n_trunk > 0u && n_t5p5 == n_trunk, "bare_uniform @ 5.50 assigns 100% trunk to T5p5");
    check(std::fabs(pl.actual_trunk_bpw - 5.50) < 1e-6, "bare_uniform @ 5.50 hits exact 5.50 bpw");
    check(gpu_gib > 2.2 && gpu_gib < 3.2, "bare_uniform @ 5.50 GPU weights in expected ~2.6 GiB range");
  }

  // 2. Blended 4.50 with allow_t5p5 uses smooth T3p5 + T5p5 mix (and trunk_ceiling=t5p5 caps at 5.50).
  {
    Dory2PlanOptions po;
    po.schedule = Dory2Schedule::ElrLoopSturmianEmp;
    po.target_bpw = 4.50;
    po.allow_t5p5 = true;
    po.trunk_ceiling = "q8_0";
    Dory2Fitq2Plan pl;
    check(build_dory2_fitq2_plan(cfg, po, pl, err), "blended 4.50 with T5p5: " + err);
    std::size_t n_t3p5 = 0u, n_t5p5 = 0u, n_q8 = 0u;
    for (const auto& e : pl.entries) {
      if (!e.in_trunk_budget) continue;
      if (e.format == Dory2MatFormat::Fitq2T3p5) ++n_t3p5;
      else if (e.format == Dory2MatFormat::Fitq2T5p5) ++n_t5p5;
      else if (e.format == Dory2MatFormat::Q8_0) ++n_q8;
    }
    std::cout << "  blended 4.50 (allow_t5p5): actual_trunk=" << pl.actual_trunk_bpw
              << " bpw, t3p5=" << n_t3p5 << ", t5p5=" << n_t5p5 << ", q8=" << n_q8 << "\n";
    check(n_t3p5 > 20u && n_t5p5 > 20u, "blended 4.50 smoothly mixes T3p5 and T5p5");
    check(std::fabs(pl.actual_trunk_bpw - 4.50) <= 0.12, "blended 4.50 hits target band");
  }

  // 3. trunk_ceiling=t5p5 caps upward promotion at 5.50 bpw cleanly.
  {
    Dory2PlanOptions po;
    po.schedule = Dory2Schedule::Greedy;
    po.target_bpw = 6.50;
    po.trunk_ceiling = "t5p5";
    Dory2Fitq2Plan pl;
    check(build_dory2_fitq2_plan(cfg, po, pl, err), "t5p5 ceiling 6.50: " + err);
    check(std::fabs(pl.actual_trunk_bpw - 5.50) < 1e-6, "trunk_ceiling=t5p5 caps trunk at 5.50 bpw");
  }

  // 4. Blended 6.00 with allow_t5p5 + q8_0 ceiling promotes T3p5 -> T5p5 -> Q8_0.
  {
    Dory2PlanOptions po;
    po.schedule = Dory2Schedule::ElrLoopSturmianEmp;
    po.target_bpw = 6.00;
    po.allow_t5p5 = true;
    po.trunk_ceiling = "q8_0";
    Dory2Fitq2Plan pl;
    check(build_dory2_fitq2_plan(cfg, po, pl, err), "blended 6.00 T5p5+Q8: " + err);
    std::size_t n_t5p5 = 0u, n_q8 = 0u;
    for (const auto& e : pl.entries) {
      if (!e.in_trunk_budget) continue;
      if (e.format == Dory2MatFormat::Fitq2T5p5) ++n_t5p5;
      else if (e.format == Dory2MatFormat::Q8_0) ++n_q8;
    }
    std::cout << "  blended 6.00 (allow_t5p5, q8_0 ceil): actual_trunk=" << pl.actual_trunk_bpw
              << " bpw, t5p5=" << n_t5p5 << ", q8=" << n_q8 << "\n";
    check(n_t5p5 > 50u && n_q8 >= 10u, "blended 6.00 steps cleanly from T5p5 to Q8_0");
    check(std::fabs(pl.actual_trunk_bpw - 6.00) <= 0.12, "blended 6.00 hits target band");
  }
}

}  // namespace

int main() {
  test_wire_constants_and_kernel_parity();
  test_suh_had128_orthogonality();
  test_fitq2_roundtrip_snr_all_codes();
  test_block_ldlq_beats_rtn();
  test_q8_and_q6k_codecs();
  test_dory2_plans_and_schedules();
  test_gguf_v3_roundtrip();
  test_block128_hessian_ldlq_parity();
  test_relu2_equalization_and_hessian_congruence();
  test_q8_0_funnelshift_dp4a_parity();
  test_q6_k_single_row_decode();
  test_embed_mode_decoupling_and_elr_emp_gdp_protection();
  test_measured_error_bank_planner_and_ceilings();
  test_t5p5_bare_uniform_and_blended_tiers();

  if (g_failures == 0) {
    std::cout << "\nALL DORY2 FITQ2 CODEC TESTS PASSED!\n";
    return 0;
  }
  std::cerr << "\nFAILED: " << g_failures << " assertion(s)\n";
  return 1;
}
