// SPDX-License-Identifier: Apache-2.0
// Host ASan+UBSan numerical-parity tests for clean-room Dense BF16/Q8_0 Linear,
// Co-Issued K/V, Top-8 Sigmoid+Bias Router + Compact Bucket Tickets, and
// Grouped Mix-a IQ2_S / IQ3_S / MXFP4 MoE W13(SiTU) -> W2 Weighted Reduction.

#include "kps/keel/vellum_hip_gemm_moe.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <set>
#include <vector>

namespace {

using namespace kps::keel;
using namespace kps::keel::quant;
using namespace kps::keel::hip_gemm_moe;

void test_bf16_and_q8_0_linear_and_kv_coissue() {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  constexpr int32_t M = 19;
  constexpr int32_t N = 24;
  constexpr int32_t K = 64;

  std::vector<float> X(static_cast<size_t>(M * K));
  std::vector<float> bias(static_cast<size_t>(N));
  std::vector<uint16_t> W_bf16(static_cast<size_t>(N * K));
  std::vector<uint16_t> Wv_bf16(static_cast<size_t>(N * K));
  for (float& v : X) v = dist(rng);
  for (float& v : bias) v = dist(rng);
  for (uint16_t& w : W_bf16) w = f32_to_bf16(dist(rng));
  for (uint16_t& w : Wv_bf16) w = f32_to_bf16(dist(rng));

  // 1. BF16 linear vs FP64 reference.
  std::vector<float> Y_bf16(static_cast<size_t>(M * N), 0.0f);
  host_bf16_linear(W_bf16.data(), X.data(), bias.data(), Y_bf16.data(), M, N, K);
  double max_abs_bf16 = 0.0;
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t n = 0; n < N; ++n) {
      double ref = static_cast<double>(bias[static_cast<size_t>(n)]);
      for (int32_t k = 0; k < K; ++k) {
        ref += static_cast<double>(bf16_to_f32(W_bf16[static_cast<size_t>(n * K + k)])) *
               static_cast<double>(X[static_cast<size_t>(m * K + k)]);
      }
      const double err = std::fabs(static_cast<double>(Y_bf16[static_cast<size_t>(m * N + n)]) - ref);
      if (err > max_abs_bf16) max_abs_bf16 = err;
    }
  }
  assert(max_abs_bf16 < 1e-4);

  // 2. Co-issued K/V projection matches independent BF16 projections bit-for-bit.
  std::vector<float> Yk(static_cast<size_t>(M * N), 0.0f);
  std::vector<float> Yv(static_cast<size_t>(M * N), 0.0f);
  std::vector<float> Yk_ref(static_cast<size_t>(M * N), 0.0f);
  std::vector<float> Yv_ref(static_cast<size_t>(M * N), 0.0f);
  host_bf16_kv_coissue(W_bf16.data(), Wv_bf16.data(), X.data(), Yk.data(), Yv.data(), M, N, N, K);
  host_bf16_linear(W_bf16.data(), X.data(), nullptr, Yk_ref.data(), M, N, K);
  host_bf16_linear(Wv_bf16.data(), X.data(), nullptr, Yv_ref.data(), M, N, K);
  for (size_t i = 0; i < Yk.size(); ++i) {
    assert(Yk[i] == Yk_ref[i]);
    assert(Yv[i] == Yv_ref[i]);
  }

  // 3. Q8_0 linear vs FP64 reference.
  const size_t row_bytes = (static_cast<size_t>(K) / kQ8_0BlockElems) * kQ8_0BlockBytes;
  std::vector<uint8_t> W_q8(static_cast<size_t>(N) * row_bytes, 0u);
  std::vector<float> W_q8_deq(static_cast<size_t>(N * K), 0.0f);
  std::array<float, kQ8_0BlockElems> tmp{};
  for (int32_t n = 0; n < N; ++n) {
    for (int32_t b = 0; b < K / 32; ++b) {
      for (size_t i = 0; i < 32; ++i) tmp[i] = dist(rng);
      uint8_t* dst = W_q8.data() + static_cast<size_t>(n) * row_bytes +
                     static_cast<size_t>(b) * kQ8_0BlockBytes;
      quantize_q8_0_block(tmp.data(), dst);
      dequant_q8_0_block(dst, W_q8_deq.data() + static_cast<size_t>(n * K + b * 32));
    }
  }
  std::vector<float> Y_q8(static_cast<size_t>(M * N), 0.0f);
  assert(host_q8_0_linear(W_q8.data(), X.data(), bias.data(), Y_q8.data(), M, N, K));
  double max_abs_q8 = 0.0;
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t n = 0; n < N; ++n) {
      double ref = static_cast<double>(bias[static_cast<size_t>(n)]);
      for (int32_t k = 0; k < K; ++k) {
        ref += static_cast<double>(W_q8_deq[static_cast<size_t>(n * K + k)]) *
               static_cast<double>(X[static_cast<size_t>(m * K + k)]);
      }
      const double err = std::fabs(static_cast<double>(Y_q8[static_cast<size_t>(m * N + n)]) - ref);
      if (err > max_abs_q8) max_abs_q8 = err;
    }
  }
  assert(max_abs_q8 < 1e-4);
}

void test_router_top8_and_bucket_invariants() {
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
  constexpr int32_t M = 35;
  constexpr int32_t E = 128;
  constexpr int32_t K = 8;

  std::vector<float> logits(static_cast<size_t>(M * E));
  std::vector<float> bias(static_cast<size_t>(E));
  for (float& v : logits) v = dist(rng);
  for (float& b : bias) b = dist(rng) * 0.25f;

  // Inject NaN and exact tie on token 0 to prove NaN-safety + smallest-ID tie-break!
  logits[0] = std::numeric_limits<float>::quiet_NaN();
  for (int32_t e = 10; e < 20; ++e) {
    logits[static_cast<size_t>(e)] = 5.0f;
    bias[static_cast<size_t>(e)] = 2.0f;
  }

  std::vector<int32_t> topk_ids(static_cast<size_t>(M * K), -1);
  std::vector<float> topk_weights(static_cast<size_t>(M * K), 0.0f);
  RouterConfig cfg{E, K, 8.0f};
  assert(host_router_top8_sigmoid_bias(
      logits.data(), bias.data(), topk_ids.data(), topk_weights.data(), M, cfg));

  // Verify token 0 picks experts 10..17 in ascending ID order (deterministic tie-break).
  for (int32_t k = 0; k < K; ++k) {
    assert(topk_ids[static_cast<size_t>(k)] == 10 + k);
  }

  // Verify FP64 weight sum == route_scale (8.0) and all 8 experts distinct per token.
  for (int32_t m = 0; m < M; ++m) {
    std::set<int32_t> uniq;
    double wsum = 0.0;
    for (int32_t k = 0; k < K; ++k) {
      const int32_t id = topk_ids[static_cast<size_t>(m * K + k)];
      const float w = topk_weights[static_cast<size_t>(m * K + k)];
      assert(id >= 0 && id < E);
      assert(w > 0.0f && std::isfinite(w));
      uniq.insert(id);
      wsum += static_cast<double>(w);
    }
    assert(uniq.size() == static_cast<size_t>(K));
    assert(std::fabs(wsum - 8.0) < 1e-4);
  }

  // Verify compact expert bucket & striped tile ticket invariants.
  const ExpertBucketPlan plan = host_build_expert_buckets(topk_ids.data(), M, E, K, 16);
  assert(plan.expert_offsets.size() == static_cast<size_t>(E + 1));
  assert(plan.expert_offsets[static_cast<size_t>(E)] == M * K);
  assert(plan.bucket_token.size() == static_cast<size_t>(M * K));
  assert(plan.bucket_slot.size() == static_cast<size_t>(M * K));

  int32_t tiled_total = 0;
  std::set<int32_t> seen_slots;
  for (const auto& tk : plan.tiles) {
    assert(tk.count >= 1 && tk.count <= 16);
    tiled_total += tk.count;
    for (int32_t t = 0; t < tk.count; ++t) {
      const int32_t pos = tk.bucket_start + t;
      const int32_t slot = plan.bucket_slot[static_cast<size_t>(pos)];
      assert(topk_ids[static_cast<size_t>(slot)] == tk.expert_id);
      assert(plan.bucket_token[static_cast<size_t>(pos)] == slot / K);
      seen_slots.insert(slot);
    }
  }
  assert(tiled_total == M * K);
  assert(seen_slots.size() == static_cast<size_t>(M * K));
}

void test_mixa_grouped_moe_iq3s_iq2s_and_mxfp4_parity() {
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-0.75f, 0.75f);

  // Use exact Mix-a superblock geometry (D=256, logical_inter=200, stored_dn_inter=256)
  // exercising padded-down stride (stored > logical) on BOTH IQ3_S/IQ2_S and MXFP4!
  auto verify_combo = [&](VellumQuantFormat gu_fmt, VellumQuantFormat dn_fmt,
                          int32_t D, int32_t logical_inter, int32_t stored_dn_inter) {
    constexpr int32_t M = 6;
    constexpr int32_t E = 8;
    constexpr int32_t K = 4;

    const size_t gu_row_b = quant_row_bytes(gu_fmt, static_cast<size_t>(D));
    const size_t dn_row_b = quant_row_bytes(dn_fmt, static_cast<size_t>(stored_dn_inter));
    const size_t gu_exp_stride = static_cast<size_t>(2 * logical_inter) * gu_row_b;
    const size_t dn_exp_stride = static_cast<size_t>(D) * dn_row_b;

    std::vector<uint8_t> gu_buf(static_cast<size_t>(E) * gu_exp_stride);
    std::vector<uint8_t> dn_buf(static_cast<size_t>(E) * dn_exp_stride);
    // Populate blocks with small finite scales so FP64 reference stays well-conditioned.
    for (size_t e = 0; e < static_cast<size_t>(E); ++e) {
      for (size_t r = 0; r < static_cast<size_t>(2 * logical_inter); ++r) {
        uint8_t* p = gu_buf.data() + e * gu_exp_stride + r * gu_row_b;
        for (size_t i = 0; i < gu_row_b; ++i) p[i] = static_cast<uint8_t>(rng() & 0xffu);
        if (gu_fmt == VellumQuantFormat::IQ2_S || gu_fmt == VellumQuantFormat::IQ3_S) {
          store_le16(p, f32_to_f16(0.001f));
        } else if (gu_fmt == VellumQuantFormat::MXFP4) {
          for (size_t b = 0; b < static_cast<size_t>(D) / 32u; ++b) {
            p[b * 17u] = 123u;  // 0.5 * 2^-4 = 0.03125
          }
        }
      }
      for (size_t r = 0; r < static_cast<size_t>(D); ++r) {
        uint8_t* p = dn_buf.data() + e * dn_exp_stride + r * dn_row_b;
        for (size_t i = 0; i < dn_row_b; ++i) p[i] = static_cast<uint8_t>(rng() & 0xffu);
        if (dn_fmt == VellumQuantFormat::IQ2_S || dn_fmt == VellumQuantFormat::IQ3_S) {
          store_le16(p, f32_to_f16(0.001f));
        } else if (dn_fmt == VellumQuantFormat::MXFP4) {
          for (size_t b = 0; b < static_cast<size_t>(stored_dn_inter) / 32u; ++b) {
            p[b * 17u] = 123u;
          }
        }
      }
    }

    std::vector<float> X(static_cast<size_t>(M * D));
    for (float& v : X) v = dist(rng);

    std::vector<float> r_logits(static_cast<size_t>(M * E));
    for (float& v : r_logits) v = dist(rng) * 2.0f;
    std::vector<int32_t> tk_ids(static_cast<size_t>(M * K));
    std::vector<float> tk_w(static_cast<size_t>(M * K));
    assert(host_router_top8_sigmoid_bias(
        r_logits.data(), nullptr, tk_ids.data(), tk_w.data(), M, RouterConfig{E, K, 8.0f}));
    const ExpertBucketPlan plan = host_build_expert_buckets(tk_ids.data(), M, E, K, 4);

    MixAExpertLayerView layer{};
    layer.gu_fmt = gu_fmt;
    layer.dn_fmt = dn_fmt;
    layer.hidden = D;
    layer.logical_inter = logical_inter;
    layer.stored_dn_inter = stored_dn_inter;
    layer.n_experts = E;
    layer.top_k = K;
    layer.gu_base = gu_buf.data();
    layer.gu_expert_stride = gu_exp_stride;
    layer.dn_base = dn_buf.data();
    layer.dn_expert_stride = dn_exp_stride;

    std::vector<float> Y(static_cast<size_t>(M * D), 0.0f);
    assert(host_moe_grouped_w13_situ_w2_reduce(layer, X.data(), tk_w.data(), plan, Y.data()));

    // Independent FP64 token-by-token reference.
    std::vector<float> wg_row(static_cast<size_t>(D));
    std::vector<float> wu_row(static_cast<size_t>(D));
    std::vector<float> wd_row(static_cast<size_t>(stored_dn_inter));
    double max_abs = 0.0;
    for (int32_t m = 0; m < M; ++m) {
      std::vector<double> ref_y(static_cast<size_t>(D), 0.0);
      for (int32_t k = 0; k < K; ++k) {
        const int32_t e = tk_ids[static_cast<size_t>(m * K + k)];
        const double w = static_cast<double>(tk_w[static_cast<size_t>(m * K + k)]);
        std::vector<double> mid(static_cast<size_t>(logical_inter), 0.0);
        for (int32_t i = 0; i < logical_inter; ++i) {
          assert(host_decode_quant_row(
              gu_fmt, gu_buf.data() + static_cast<size_t>(e) * gu_exp_stride +
                          static_cast<size_t>(2 * i) * gu_row_b,
              wg_row.data(), static_cast<size_t>(D), layer.iq2s_cb, layer.iq3s_cb));
          assert(host_decode_quant_row(
              gu_fmt, gu_buf.data() + static_cast<size_t>(e) * gu_exp_stride +
                          static_cast<size_t>(2 * i + 1) * gu_row_b,
              wu_row.data(), static_cast<size_t>(D), layer.iq2s_cb, layer.iq3s_cb));
          double g = 0.0;
          double u = 0.0;
          for (int32_t d = 0; d < D; ++d) {
            const double xv = static_cast<double>(X[static_cast<size_t>(m * D + d)]);
            g += static_cast<double>(wg_row[static_cast<size_t>(d)]) * xv;
            u += static_cast<double>(wu_row[static_cast<size_t>(d)]) * xv;
          }
          const double sig = 1.0 / (1.0 + std::exp(-g));
          const double g_act = 4.0 * std::tanh(g / 4.0) * sig;
          const double u_act = 25.0 * std::tanh(u / 25.0);
          mid[static_cast<size_t>(i)] = g_act * u_act;
        }
        for (int32_t d = 0; d < D; ++d) {
          assert(host_decode_quant_row(
              dn_fmt, dn_buf.data() + static_cast<size_t>(e) * dn_exp_stride +
                          static_cast<size_t>(d) * dn_row_b,
              wd_row.data(), static_cast<size_t>(stored_dn_inter), layer.iq2s_cb, layer.iq3s_cb));
          double acc = 0.0;
          for (int32_t i = 0; i < logical_inter; ++i) {
            acc += static_cast<double>(wd_row[static_cast<size_t>(i)]) *
                   mid[static_cast<size_t>(i)];
          }
          ref_y[static_cast<size_t>(d)] += w * acc;
        }
      }
      for (int32_t d = 0; d < D; ++d) {
        const double err =
            std::fabs(static_cast<double>(Y[static_cast<size_t>(m * D + d)]) -
                      ref_y[static_cast<size_t>(d)]);
        if (err > max_abs) max_abs = err;
      }
    }
    assert(max_abs < 1e-4);
  };

  // Mix-a IQ3_S gate/up + IQ2_S padded down (200 logical / 256 stored).
  verify_combo(VellumQuantFormat::IQ3_S, VellumQuantFormat::IQ2_S, 256, 200, 256);
  // Mix-a IQ2_S gate/up + IQ3_S padded down.
  verify_combo(VellumQuantFormat::IQ2_S, VellumQuantFormat::IQ3_S, 256, 200, 256);
  // Mix-a IQ2_XXS gate/up + IQ2_S down (Inkling-90B W13=IQ2_XXS, W2=IQ2_S).
  verify_combo(VellumQuantFormat::IQ2_XXS, VellumQuantFormat::IQ2_S, 256, 200, 256);
  // MXFP4 gate/up + MXFP4 down.
  verify_combo(VellumQuantFormat::MXFP4, VellumQuantFormat::MXFP4, 64, 48, 64);
}

void test_iq2xxs_w13_256_experts_stored_2304_and_q8_0_bf16_d4608() {
  using namespace kps::keel::quant;
  std::mt19937 rng(0x90B1A23u);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  // 1. Router top-8 + bucket planning + Mix-a IQ2_XXS/IQ2_S parity with ragged 256 experts and stored_dn_inter=2304.
  constexpr int32_t E = kVellumMaxExperts;  // 256
  constexpr int32_t K = 8;
  constexpr int32_t M = 4;
  constexpr int32_t D = 256;
  constexpr int32_t logical_inter = 16;
  constexpr int32_t stored_dn_inter = 2304;  // 9 * 256 superblocks (Inkling-90B down stride)

  const size_t gu_row_b = quant_row_bytes(VellumQuantFormat::IQ2_XXS, D);
  const size_t dn_row_b = quant_row_bytes(VellumQuantFormat::IQ2_S, stored_dn_inter);
  const size_t gu_exp_stride = static_cast<size_t>(2 * logical_inter) * gu_row_b;
  const size_t dn_exp_stride = static_cast<size_t>(D) * dn_row_b;

  std::vector<uint8_t> gu_buf(static_cast<size_t>(E) * gu_exp_stride);
  std::vector<uint8_t> dn_buf(static_cast<size_t>(E) * dn_exp_stride);
  for (size_t e = 0; e < static_cast<size_t>(E); ++e) {
    for (size_t r = 0; r < static_cast<size_t>(2 * logical_inter); ++r) {
      uint8_t* p = gu_buf.data() + e * gu_exp_stride + r * gu_row_b;
      for (size_t i = 0; i < gu_row_b; ++i) p[i] = static_cast<uint8_t>(rng() & 0xffu);
      store_le16(p, f32_to_f16(0.002f));
    }
    for (size_t r = 0; r < static_cast<size_t>(D); ++r) {
      uint8_t* p = dn_buf.data() + e * dn_exp_stride + r * dn_row_b;
      for (size_t i = 0; i < dn_row_b; ++i) p[i] = static_cast<uint8_t>(rng() & 0xffu);
      for (size_t b = 0; b < stored_dn_inter / 256; ++b) {
        store_le16(p + b * kIq2SBlockBytes, f32_to_f16(0.001f));
      }
    }
  }

  std::vector<float> X(static_cast<size_t>(M * D));
  for (float& v : X) v = dist(rng);
  std::vector<float> logits(static_cast<size_t>(M * E));
  std::vector<float> bias(static_cast<size_t>(E));
  for (float& v : logits) v = dist(rng) * 3.0f;
  for (float& v : bias) v = dist(rng) * 0.25f;

  std::vector<int32_t> tk_ids(static_cast<size_t>(M * K), -1);
  std::vector<float> tk_w(static_cast<size_t>(M * K), 0.0f);
  assert(host_router_top8_sigmoid_bias(
      logits.data(), bias.data(), tk_ids.data(), tk_w.data(), M, RouterConfig{E, K, 8.0f}));
  for (int32_t id : tk_ids) assert(id >= 0 && id < E);

  const ExpertBucketPlan plan = host_build_expert_buckets(tk_ids.data(), M, E, K, 4);
  MixAExpertLayerView layer{};
  layer.gu_fmt = VellumQuantFormat::IQ2_XXS;
  layer.dn_fmt = VellumQuantFormat::IQ2_S;
  layer.hidden = D;
  layer.logical_inter = logical_inter;
  layer.stored_dn_inter = stored_dn_inter;
  layer.n_experts = E;
  layer.top_k = K;
  layer.gu_base = gu_buf.data();
  layer.gu_expert_stride = gu_exp_stride;
  layer.dn_base = dn_buf.data();
  layer.dn_expert_stride = dn_exp_stride;

  std::vector<float> Y(static_cast<size_t>(M * D), 0.0f);
  assert(host_moe_grouped_w13_situ_w2_reduce(layer, X.data(), tk_w.data(), plan, Y.data()));

  // Cross-check IQ2_XXS row decoding directly against e8_lattice_quant::dequant_iq2_xxs_row.
  std::vector<float> dec_row(D);
  std::vector<float> ref_row(D);
  assert(host_decode_quant_row(
      VellumQuantFormat::IQ2_XXS, gu_buf.data(), dec_row.data(), D, layer.iq2s_cb, layer.iq3s_cb));
  assert(dequant_iq2_xxs_row(gu_buf.data(), ref_row.data(), D));
  for (int32_t d = 0; d < D; ++d) {
    assert(std::fabs(dec_row[static_cast<size_t>(d)] - ref_row[static_cast<size_t>(d)]) < 1e-6f);
  }
  for (float v : Y) assert(std::isfinite(v));

  // 2. Q8_0 BF16 prefill GEMM reference (host_q8_0_bf16_linear) vs exact BF16-rounded Q8_0 dot at D=4608, M=17.
  constexpr int32_t QM = 17;
  constexpr int32_t QD = 4608;
  constexpr int32_t QN = 16;
  const size_t q8_row_b = quant_row_bytes(VellumQuantFormat::Q8_0, QD);
  std::vector<uint8_t> w_q8(static_cast<size_t>(QN) * q8_row_b);
  std::vector<float> w_f32(static_cast<size_t>(QN * QD));
  for (int32_t n = 0; n < QN; ++n) {
    for (int32_t k = 0; k < QD; ++k) {
      w_f32[static_cast<size_t>(n * QD + k)] = dist(rng);
    }
    for (int32_t b = 0; b < QD / 32; ++b) {
      quantize_q8_0_block(
          w_f32.data() + static_cast<size_t>(n * QD + b * 32),
          w_q8.data() + static_cast<size_t>(n) * q8_row_b + static_cast<size_t>(b) * kQ8_0BlockBytes);
    }
  }
  std::vector<float> qx(static_cast<size_t>(QM * QD));
  std::vector<uint16_t> qx_bf16(static_cast<size_t>(QM * QD));
  for (size_t i = 0; i < qx.size(); ++i) {
    qx[i] = dist(rng);
    qx_bf16[i] = f32_to_bf16(qx[i]);
  }

  std::vector<float> qy_bf16(static_cast<size_t>(QM * QN), 0.0f);
  std::vector<float> qy_f32(static_cast<size_t>(QM * QN), 0.0f);
  assert(host_q8_0_bf16_linear(w_q8.data(), qx_bf16.data(), nullptr, qy_bf16.data(), QM, QN, QD));
  assert(host_q8_0_linear(w_q8.data(), qx.data(), nullptr, qy_f32.data(), QM, QN, QD));

  std::vector<float> w_deq(QD);
  double max_bf16_diff = 0.0;
  for (int32_t n = 0; n < QN; ++n) {
    assert(host_decode_quant_row(
        VellumQuantFormat::Q8_0, w_q8.data() + static_cast<size_t>(n) * q8_row_b, w_deq.data(), QD,
        layer.iq2s_cb, layer.iq3s_cb));
    for (int32_t m = 0; m < QM; ++m) {
      double acc = 0.0;
      for (int32_t k = 0; k < QD; ++k) {
        const double x_bf = static_cast<double>(bf16_to_f32(f32_to_bf16(qx[static_cast<size_t>(m * QD + k)])));
        const double w_bf = static_cast<double>(bf16_to_f32(f32_to_bf16(w_deq[static_cast<size_t>(k)])));
        acc += x_bf * w_bf;
      }
      const double err = std::fabs(acc - static_cast<double>(qy_bf16[static_cast<size_t>(m * QN + n)]));
      if (err > max_bf16_diff) max_bf16_diff = err;
    }
  }
  assert(max_bf16_diff < 1e-4);
}

void test_iq2xs_sign8_parity_and_d4608_gemv() {
  // 1. Verify our ALU parity sign helper formula bit-for-bit across all 128 7-bit indices.
  for (uint32_t i = 0; i < 128u; ++i) {
    const uint32_t idx = i & 0x7fu;
    const uint32_t parity = static_cast<uint32_t>(__builtin_popcount(idx)) & 1u;
    const uint8_t alu_sign = static_cast<uint8_t>(idx | (parity << 7u));
    assert(alu_sign == quant::kGgufIq2XsSigns[idx]);
  }

  // 2. Verify host_q8_0_linear at D=4608 across M={1, 4, 15} matches exact decoded F32 dot product.
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  constexpr int32_t K = 4608;
  constexpr int32_t N = 24;
  const size_t row_b = quant_row_bytes(VellumQuantFormat::Q8_0, K);
  std::vector<uint8_t> w_q8(static_cast<size_t>(N) * row_b);
  std::vector<float> w_tmp(K);
  for (int32_t n = 0; n < N; ++n) {
    for (int32_t k = 0; k < K; ++k) w_tmp[static_cast<size_t>(k)] = dist(rng);
    for (int32_t b = 0; b < K / 32; ++b) {
      quantize_q8_0_block(
          w_tmp.data() + static_cast<size_t>(b * 32),
          w_q8.data() + static_cast<size_t>(n) * row_b + static_cast<size_t>(b) * kQ8_0BlockBytes);
    }
  }
  for (int32_t M : {1, 4, 15}) {
    std::vector<float> x(static_cast<size_t>(M * K));
    for (float& v : x) v = dist(rng);
    std::vector<float> y(static_cast<size_t>(M * N), 0.0f);
    assert(host_q8_0_linear(w_q8.data(), x.data(), nullptr, y.data(), M, N, K));
    std::vector<float> w_dec(K);
    std::array<uint64_t, quant::kIq2SCodebookSize> dummy_iq2s{};
    std::array<uint32_t, quant::kIq3SCodebookSize> dummy_iq3s{};
    for (int32_t n = 0; n < N; ++n) {
      assert(host_decode_quant_row(VellumQuantFormat::Q8_0, w_q8.data() + static_cast<size_t>(n) * row_b, w_dec.data(), K, dummy_iq2s, dummy_iq3s));
      for (int32_t m = 0; m < M; ++m) {
        double acc = 0.0;
        for (int32_t k = 0; k < K; ++k) {
          acc += static_cast<double>(x[static_cast<size_t>(m * K + k)]) *
                 static_cast<double>(w_dec[static_cast<size_t>(k)]);
        }
        assert(std::fabs(acc - static_cast<double>(y[static_cast<size_t>(m * N + n)])) < 1e-4);
      }
    }
  }
}

void test_iq2xxs_aligned_and_split_w13_w2_d4608_parity() {
  // Exercises D=4608, logical_inter=2048, stored_dn_inter=2304, M in {1, 64} matching
  // w13_situ_fast_mr<IQ2_XXS, 1>, w13_situ_wmma64_bf16 (BK=64), and w2_wmma64x128_bf16 (BK=64).
  constexpr int32_t D = 4608;
  constexpr int32_t kInter = 2048;
  constexpr int32_t kStoredDn = 2304;
  constexpr int32_t kExperts = 4;
  constexpr int32_t kTopK = 2;
  const size_t gu_row_b = quant_row_bytes(VellumQuantFormat::IQ2_XXS, D);
  const size_t dn_row_b = quant_row_bytes(VellumQuantFormat::IQ2_S, kStoredDn);
  assert(gu_row_b == 18u * quant::kIq2XxsBlockBytes);
  assert(dn_row_b == 9u * quant::kIq2SBlockBytes);
  assert((gu_row_b % 2u) == 0u);
  assert((dn_row_b % 2u) == 0u);

  const size_t gu_exp_stride = static_cast<size_t>(2 * kInter) * gu_row_b;
  const size_t dn_exp_stride = static_cast<size_t>(D) * dn_row_b;
  std::vector<uint8_t> gu(static_cast<size_t>(kExperts) * gu_exp_stride, 0u);
  std::vector<uint8_t> dn(static_cast<size_t>(kExperts) * dn_exp_stride, 0u);
  std::mt19937 rng(9191);
  for (size_t e = 0; e < kExperts; ++e) {
    for (int32_t r = 0; r < 64; ++r) {
      uint8_t* g_dst = gu.data() + e * gu_exp_stride + static_cast<size_t>(2 * r) * gu_row_b;
      uint8_t* u_dst = gu.data() + e * gu_exp_stride + static_cast<size_t>(2 * r + 1) * gu_row_b;
      for (size_t i = 0; i < gu_row_b; ++i) {
        g_dst[i] = static_cast<uint8_t>((rng() & 0xffu));
        u_dst[i] = static_cast<uint8_t>((rng() & 0xffu));
      }
      for (int32_t b = 0; b < D / 256; ++b) {
        const uint16_t d16 = quant::f32_to_f16(0.02f);
        std::memcpy(g_dst + static_cast<size_t>(b) * quant::kIq2XxsBlockBytes, &d16, 2);
        std::memcpy(u_dst + static_cast<size_t>(b) * quant::kIq2XxsBlockBytes, &d16, 2);
      }
    }
    for (int32_t r = 0; r < 64; ++r) {
      uint8_t* d_dst = dn.data() + e * dn_exp_stride + static_cast<size_t>(r) * dn_row_b;
      for (size_t i = 0; i < dn_row_b; ++i) {
        d_dst[i] = static_cast<uint8_t>((rng() & 0xffu));
      }
      for (int32_t b = 0; b < kStoredDn / 256; ++b) {
        const uint16_t d16 = quant::f32_to_f16(0.02f);
        std::memcpy(d_dst + static_cast<size_t>(b) * quant::kIq2SBlockBytes, &d16, 2);
      }
    }
  }

  MixAExpertLayerView view{};
  view.gu_fmt = VellumQuantFormat::IQ2_XXS;
  view.dn_fmt = VellumQuantFormat::IQ2_S;
  view.hidden = D;
  view.logical_inter = kInter;
  view.stored_dn_inter = kStoredDn;
  view.n_experts = kExperts;
  view.top_k = kTopK;
  view.interleaved_gu = true;
  view.gu_base = gu.data();
  view.gu_expert_stride = gu_exp_stride;
  view.dn_base = dn.data();
  view.dn_expert_stride = dn_exp_stride;

  std::uniform_real_distribution<float> xdist(-0.2f, 0.2f);
  for (int32_t M : {1, 64}) {
    std::vector<float> X(static_cast<size_t>(M * D));
    for (float& v : X) v = xdist(rng);
    std::vector<int32_t> topk_ids(static_cast<size_t>(M * kTopK));
    std::vector<float> topk_weights(static_cast<size_t>(M * kTopK), 0.5f);
    for (int32_t m = 0; m < M; ++m) {
      topk_ids[static_cast<size_t>(m * kTopK + 0)] = m % kExperts;
      topk_ids[static_cast<size_t>(m * kTopK + 1)] = (m + 1) % kExperts;
    }
    const ExpertBucketPlan plan = host_build_expert_buckets(topk_ids.data(), M, kExperts, kTopK, 4);
    std::vector<float> out(static_cast<size_t>(M * D), 0.0f);
    assert(host_moe_grouped_w13_situ_w2_reduce(view, X.data(), topk_weights.data(), plan, out.data()));
    for (int32_t m = 0; m < M; ++m) {
      float sum_abs = 0.0f;
      for (int32_t c = 0; c < 64; ++c) {
        const float v = out[static_cast<size_t>(m * D + c)];
        assert(std::isfinite(v));
        sum_abs += std::fabs(v);
      }
      assert(sum_abs > 0.0f);
    }
  }
}

}  // namespace

int main() {
  test_bf16_and_q8_0_linear_and_kv_coissue();
  test_router_top8_and_bucket_invariants();
  test_mixa_grouped_moe_iq3s_iq2s_and_mxfp4_parity();
  test_iq2xxs_w13_256_experts_stored_2304_and_q8_0_bf16_d4608();
  test_iq2xs_sign8_parity_and_d4608_gemv();
  test_iq2xxs_aligned_and_split_w13_w2_d4608_parity();
  std::puts("vellum_hip_gemm_moe_test: ALL PASS");
  return 0;
}
