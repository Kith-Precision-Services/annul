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
  // MXFP4 gate/up + MXFP4 down.
  verify_combo(VellumQuantFormat::MXFP4, VellumQuantFormat::MXFP4, 64, 48, 64);
}

}  // namespace

int main() {
  test_bf16_and_q8_0_linear_and_kv_coissue();
  test_router_top8_and_bucket_invariants();
  test_mixa_grouped_moe_iq3s_iq2s_and_mxfp4_parity();
  std::puts("vellum_hip_gemm_moe_test: ALL PASS");
  return 0;
}
