// SPDX-License-Identifier: Apache-2.0
// Unit tests for clean-room zero-upcode FWHT-TurboQuant 4-bit & 8-bit KV compression.

#include "kps/keel/turboquant_kv.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace kps::keel::tq_kv;

static float dot128(const float* a, const float* b) {
  double s = 0.0;
  for (int i = 0; i < 128; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
  return static_cast<float>(s);
}

int main() {
  std::mt19937 rng(20261209);
  std::normal_distribution<float> gauss(0.0f, 1.0f);

  auto make_outlier_unit = [&]() {
    std::array<float, 128> v{};
    for (int i = 0; i < 128; ++i) v[i] = gauss(rng);
    // Inject strong realistic LLM outlier channels.
    v[3] *= 10.0f;
    v[19] *= 10.0f;
    v[67] *= 10.0f;
    v[111] *= 10.0f;
    const float inv_n = 1.0f / std::sqrt(dot128(v.data(), v.data()));
    for (float& x : v) x *= inv_n;
    return v;
  };

  // 1. Exact orthogonality of FWHT: R^T (R x) == x and <R q, R k> == <q, k>.
  for (int t = 0; t < 64; ++t) {
    auto q = make_outlier_unit();
    auto k = make_outlier_unit();
    auto rq = q;
    auto rk = k;
    fwht128_host(rq.data(), false);
    fwht128_host(rk.data(), false);
    assert(std::fabs(dot128(rq.data(), rk.data()) - dot128(q.data(), k.data())) < 1e-5f);
    auto k_back = rk;
    fwht128_host(k_back.data(), true);
    for (int i = 0; i < 128; ++i) {
      assert(std::fabs(k_back[i] - k[i]) < 1e-5f);
    }
  }

  // 2. TQ4 Key (unbiased inner product) & Value (MSE-optimal) + TQ8 accuracy across 500 pairs.
  double tq4_rand_sq = 0.0, tq4_needle_sq = 0.0, tq4_needle_bias = 0.0;
  double tq4_val_sq = 0.0, tq8_rand_sq = 0.0, tq8_needle_sq = 0.0;
  constexpr int N = 500;
  for (int t = 0; t < N; ++t) {
    auto k = make_outlier_unit();
    auto v = make_outlier_unit();
    auto qr = make_outlier_unit();
    std::array<float, 128> qn{};
    for (int i = 0; i < 128; ++i) qn[i] = 0.85f * k[i] + 0.5267827f * qr[i];

    auto uqr = qr, uqn = qn;
    fwht128_host(uqr.data(), false);
    fwht128_host(uqn.data(), false);

    uint8_t k_tq4[64], v_tq4[64];
    uint16_t k_sc4 = 0, v_sc4 = 0;
    tq4_quantize_128_host(k.data(), /*is_key=*/true, k_tq4, &k_sc4);
    tq4_quantize_128_host(v.data(), /*is_key=*/false, v_tq4, &v_sc4);

    float k_rot4[128], v_rot4[128];
    tq4_dequantize_128_host(k_tq4, k_sc4, k_rot4);
    tq4_dequantize_128_host(v_tq4, v_sc4, v_rot4);

    const double er4 = dot128(uqr.data(), k_rot4) - dot128(qr.data(), k.data());
    const double en4 = dot128(uqn.data(), k_rot4) - dot128(qn.data(), k.data());
    tq4_rand_sq += er4 * er4;
    tq4_needle_sq += en4 * en4;
    tq4_needle_bias += en4;

    fwht128_host(v_rot4, /*inverse=*/true);
    for (int i = 0; i < 128; ++i) {
      const double dv = v_rot4[i] - v[i];
      tq4_val_sq += dv * dv;
    }

    int8_t k_tq8[128];
    uint16_t k_sc8 = 0;
    tq8_quantize_128_host(k.data(), k_tq8, &k_sc8);
    float k_rot8[128];
    tq8_dequantize_128_host(k_tq8, k_sc8, k_rot8);
    const double er8 = dot128(uqr.data(), k_rot8) - dot128(qr.data(), k.data());
    const double en8 = dot128(uqn.data(), k_rot8) - dot128(qn.data(), k.data());
    tq8_rand_sq += er8 * er8;
    tq8_needle_sq += en8 * en8;
  }

  const double tq4_rand_rmse = std::sqrt(tq4_rand_sq / N);
  const double tq4_needle_rmse = std::sqrt(tq4_needle_sq / N);
  const double tq4_needle_mean_bias = tq4_needle_bias / N;
  const double tq4_val_rel_mse = tq4_val_sq / N;
  const double tq8_rand_rmse = std::sqrt(tq8_rand_sq / N);
  const double tq8_needle_rmse = std::sqrt(tq8_needle_sq / N);

  std::printf(
      "TURBOQUANT_TEST tq4_rand_rmse=%.5f tq4_needle_rmse=%.5f tq4_needle_bias=%+.6f "
      "tq4_val_mse=%.5f tq8_rand_rmse=%.5f tq8_needle_rmse=%.5f\n",
      tq4_rand_rmse, tq4_needle_rmse, tq4_needle_mean_bias,
      tq4_val_rel_mse, tq8_rand_rmse, tq8_needle_rmse);

  assert(tq4_rand_rmse < 0.010);
  assert(tq4_needle_rmse < 0.006);
  assert(std::fabs(tq4_needle_mean_bias) < 0.002);
  assert(tq4_val_rel_mse < 0.012);
  assert(tq8_rand_rmse < 0.001);
  assert(tq8_needle_rmse < 0.001);

  // 3. Zero-vector edge case (no NaN / Inf).
  float zeros[128] = {};
  uint8_t z4[64];
  int8_t z8[128];
  uint16_t zs4 = 1, zs8 = 1;
  tq4_quantize_128_host(zeros, true, z4, &zs4);
  tq8_quantize_128_host(zeros, z8, &zs8);
  assert(zs4 == 0 && zs8 == 0);
  float zout[128];
  tq4_dequantize_128_host(z4, zs4, zout);
  for (float x : zout) assert(x == 0.0f);
  tq8_dequantize_128_host(z8, zs8, zout);
  for (float x : zout) assert(x == 0.0f);

  std::printf("TURBOQUANT_KV_TEST_PASS\n");
  return 0;
}
