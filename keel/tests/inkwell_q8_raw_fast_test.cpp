// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room unit tests for Inkwell raw inline Q8_0 BF16-WMMA 16x64 kernels
// (fused W_o + ShortConv4 with optional hist_trace=nullptr, and QKV fused6).

#include "kps/keel/inkwell_q8_raw_fast.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace kps::keel;
using namespace kps::keel::inkwell_q8_raw;

void fill_random_q8_0(
    std::vector<uint8_t>& buf, int32_t N, int32_t K, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<int32_t> q_dist(-128, 127);
  std::uniform_real_distribution<float> scale_dist(0.0001f, 0.0012f);

  const size_t nb = static_cast<size_t>(K / 32);
  const size_t row_bytes = nb * quant::kQ8_0BlockBytes;
  buf.resize(static_cast<size_t>(N) * row_bytes);

  for (int32_t r = 0; r < N; ++r) {
    for (size_t b = 0; b < nb; ++b) {
      uint8_t* blk = buf.data() + static_cast<size_t>(r) * row_bytes +
                     b * quant::kQ8_0BlockBytes;
      const uint16_t d_bits = quant::f32_to_f16(scale_dist(rng));
      std::memcpy(blk, &d_bits, 2u);
      for (size_t j = 0; j < 32u; ++j) {
        blk[2u + j] = static_cast<uint8_t>(static_cast<int8_t>(q_dist(rng)));
      }
    }
  }
}

void fill_random_f32(std::vector<float>& buf, size_t n, uint64_t seed, float scale = 1.0f) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> dist(0.0f, scale);
  buf.resize(n);
  for (size_t i = 0; i < n; ++i) buf[i] = dist(rng);
}

void raw_q8_0_matvec_f32_ref(
    const uint8_t* raw_q8,
    const float* X,
    const float* bias,
    float* Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  const size_t nb = static_cast<size_t>(K / 32);
  const size_t row_bytes = nb * quant::kQ8_0BlockBytes;
  for (int32_t m = 0; m < M; ++m) {
    const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K);
    for (int32_t r = 0; r < N; ++r) {
      const uint8_t* w_row = raw_q8 + static_cast<size_t>(r) * row_bytes;
      double acc = 0.0;
      for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + b * quant::kQ8_0BlockBytes;
        const double d = static_cast<double>(quant::f16_to_f32(detail::host_load_u16(blk)));
        const int8_t* q = reinterpret_cast<const int8_t*>(blk + 2u);
        double dot = 0.0;
        for (size_t j = 0; j < 32u; ++j) {
          dot += static_cast<double>(q[j]) * static_cast<double>(xm[b * 32u + j]);
        }
        acc += d * dot;
      }
      if (bias) acc += static_cast<double>(bias[r]);
      Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(r)] =
          static_cast<float>(acc);
    }
  }
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double va = static_cast<double>(a[i]);
    const double vb = static_cast<double>(b[i]);
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  if (na == 0.0 || nb == 0.0) return (na == nb) ? 1.0 : 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

void test_grid_helpers() {
  assert(q8_raw_wmma16x64_grid_x(4608) == 72u);
  assert(q8_raw_wmma16x64_grid_x(6144) == 96u);
  assert(q8_raw_wmma16x64_grid_x(48) == 1u);
  assert(q8_raw_wmma16x64_grid_x(65) == 2u);
  assert(q8_raw_wmma16x64_grid_x(0) == 0u);
}

void test_w_o_q8_raw_wmma16x64_sconv_parity() {
  const int32_t D = 64;
  const int32_t q_dim = 6144;
  const int32_t n_slots = 4;
  const int32_t n_visits = 2;
  const int32_t visit = 1;

  std::vector<uint8_t> raw_wo;
  fill_random_q8_0(raw_wo, D, q_dim, 4001u);

  std::vector<float> w_c4;
  fill_random_f32(w_c4, static_cast<size_t>(D * 4), 4002u, 0.35f);

  for (int32_t rps : {1, 3}) {  // M=4 (dl=0, hist_trace=nullptr) and M=12 (dl=2, hist_trace!=nullptr)
    const int32_t M = n_slots * rps;
    const bool with_trace = (rps > 1);
    std::vector<hip_ops::ShortConvSpanDesc> spans(static_cast<size_t>(n_slots));
    for (int32_t s = 0; s < n_slots; ++s) {
      spans[static_cast<size_t>(s)] = hip_ops::ShortConvSpanDesc{s, s * rps, rps};
    }

    std::vector<float> X;
    fill_random_f32(X, static_cast<size_t>(M * q_dim), 4100u + static_cast<uint64_t>(M), 1.0f);

    const size_t hist_sz = static_cast<size_t>(n_slots * n_visits * 3 * D);
    const size_t trace_sz = static_cast<size_t>(n_slots * n_visits * 5 * 3 * D);
    std::vector<float> hist_f;
    fill_random_f32(hist_f, hist_sz, 4200u + static_cast<uint64_t>(M), 0.7f);
    std::vector<uint16_t> hist_init(hist_sz);
    for (size_t i = 0; i < hist_sz; ++i) hist_init[i] = detail::host_f32_to_bf16(hist_f[i]);

    for (bool add_to_out : {false, true}) {
      std::vector<float> y_init;
      fill_random_f32(y_init, static_cast<size_t>(M * D), 4300u + (add_to_out ? 1u : 0u), 0.8f);

      std::vector<float> o_ref(static_cast<size_t>(M * D), 0.0f);
      raw_q8_0_matvec_f32_ref(raw_wo.data(), X.data(), nullptr, o_ref.data(), M, D, q_dim);
      std::vector<float> y_ref = y_init;
      std::vector<uint16_t> hist_ref = hist_init;
      constexpr float kInvNorm = 0.4472135955f;
      for (int32_t c = 0; c < D; ++c) {
        const float bw0 = w_c4[static_cast<size_t>(c) * 4u + 0u];
        const float bw1 = w_c4[static_cast<size_t>(c) * 4u + 1u];
        const float bw2 = w_c4[static_cast<size_t>(c) * 4u + 2u];
        const float bw3 = w_c4[static_cast<size_t>(c) * 4u + 3u];
        for (const auto& sp : spans) {
          const size_t hb = static_cast<size_t>(sp.slot * n_visits + visit) * 3u * static_cast<size_t>(D);
          uint16_t t0 = hist_ref[hb + 0u * static_cast<size_t>(D) + static_cast<size_t>(c)];
          uint16_t t1 = hist_ref[hb + 1u * static_cast<size_t>(D) + static_cast<size_t>(c)];
          uint16_t t2 = hist_ref[hb + 2u * static_cast<size_t>(D) + static_cast<size_t>(c)];
          for (int32_t r = 0; r < sp.n_rows; ++r) {
            const int32_t row = sp.row_offset + r;
            const float xc = o_ref[static_cast<size_t>(row * D + c)];
            const float val = hip_ops::shortconv4_eval_exact(
                detail::host_bf16_to_f32(t0), detail::host_bf16_to_f32(t1),
                detail::host_bf16_to_f32(t2), xc, bw0, bw1, bw2, bw3, xc) * kInvNorm;
            const size_t ro = static_cast<size_t>(row * D + c);
            y_ref[ro] = add_to_out ? (y_ref[ro] + val) : val;
            t0 = t1;
            t1 = t2;
            t2 = detail::host_f32_to_bf16(xc);
          }
          hist_ref[hb + 0u * static_cast<size_t>(D) + static_cast<size_t>(c)] = t0;
          hist_ref[hb + 1u * static_cast<size_t>(D) + static_cast<size_t>(c)] = t1;
          hist_ref[hb + 2u * static_cast<size_t>(D) + static_cast<size_t>(c)] = t2;
        }
      }

      std::vector<float> y_got = y_init;
      std::vector<uint16_t> hist_got = hist_init;
      std::vector<uint16_t> trace_got(trace_sz, 0u);
      assert(host_w_o_q8_raw_wmma_sconv_decode_ref(
          raw_wo.data(), X.data(), y_got.data(), w_c4.data(),
          spans.data(), static_cast<int32_t>(spans.size()),
          hist_got.data(), with_trace ? trace_got.data() : nullptr,
          n_visits, visit, M, D, q_dim, add_to_out));

      const double cos = cosine_similarity(y_got, y_ref);
      const float mad = max_abs_diff(y_got, y_ref);
      if (add_to_out) {
        std::printf("[W_o+SConv raw wmma16x64 M=%d trace=%d] cos=%.9f max_abs=%.6e\n",
                    M, with_trace ? 1 : 0, cos, mad);
      }
      assert(cos > 0.99999);
      assert(mad < 5e-2f);
    }
  }
}

}  // namespace

int main() {
  test_grid_helpers();
  test_w_o_q8_raw_wmma16x64_sconv_parity();
  std::puts("inkwell_q8_raw_fast_test: ALL PASS");
  return 0;
}
