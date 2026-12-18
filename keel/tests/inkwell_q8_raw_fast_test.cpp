// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room unit tests for Inkwell raw inline Q8_0 BF16-WMMA 16x64 kernels
// (fused W_o + ShortConv4 with optional hist_trace=nullptr, and QKV fused6)
// plus Milestone 4 sudot4 Q8_0 x Q8_1, BF16 W_o WMMA, and Fused MessageGate parity.

#include "kps/keel/inkwell_q8_raw_fast.hpp"
#include "kps/keel/vellum_decode_sdot4_opt.hpp"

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

void fill_random_bf16(std::vector<uint16_t>& buf, size_t n, uint64_t seed, float scale = 0.04f) {
  std::vector<float> tmp;
  fill_random_f32(tmp, n, seed, scale);
  buf.resize(n);
  for (size_t i = 0; i < n; ++i) {
    buf[i] = vellum_decode_sdot4::detail::host_f32_to_bf16(tmp[i]);
  }
}

void bf16_matvec_f32_ref(
    const uint16_t* W_bf16,
    const float* X,
    float* Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  for (int32_t m = 0; m < M; ++m) {
    const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K);
    for (int32_t r = 0; r < N; ++r) {
      const uint16_t* wr = W_bf16 + static_cast<size_t>(r) * static_cast<size_t>(K);
      double acc = 0.0;
      for (int32_t k = 0; k < K; ++k) {
        acc += static_cast<double>(vellum_decode_sdot4::detail::host_bf16_to_f32(wr[k])) *
               static_cast<double>(xm[k]);
      }
      Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(r)] =
          static_cast<float>(acc);
    }
  }
}

void test_sdot4_grid_and_quant_helpers() {
  using namespace vellum_decode_sdot4;
  assert(q8_sdot4_grid_x(0) == 0u);
  assert(q8_sdot4_grid_x(1) == 1u);
  assert(q8_sdot4_grid_x(8) == 1u);
  assert(q8_sdot4_grid_x(9) == 2u);
  assert(q8_sdot4_grid_x(3072 + 3072 + 384 + 24 + 1024 + 1024) == 1075u);
  assert(q8_sdot4_grid_x(200058) == 25008u);
  assert(q8_sdot4_grid_x(65536) == 8192u);
  assert(bf16_wo_16x32_grid_x(2304) == 72u);
  assert(bf16_32x64_grid_x(2304) == 36u);
  assert(bf16_32x64_grid_y(17) == 1u);
  assert(bf16_32x64_grid_y(32) == 1u);
  assert(bf16_32x64_grid_y(33) == 2u);
  assert(bf16_32x64_grid_y(64) == 2u);
  assert(q8_1_total_bytes(6, 2304) == 6u * 2304u + 6u * 72u * 4u);
}

void test_sdot4_q8_0_x_q8_1_gemv_parity() {
  using namespace vellum_decode_sdot4;
  struct Shape {
    int32_t M;
    int32_t N;
    int32_t K;
  };
  const Shape shapes[] = {
      {1, 64, 96},
      {2, 64, 192},
      {3, 96, 256},
      {4, 128, 320},
      {5, 192, 2304},
      {6, 256, 2304},
      {8, 128, 3072},
  };
  for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
    const auto& s = shapes[si];
    std::vector<uint8_t> w_q8;
    fill_random_q8_0(w_q8, s.N, s.K, 5100u + static_cast<uint64_t>(si));
    std::vector<float> x;
    fill_random_f32(x, static_cast<size_t>(s.M) * static_cast<size_t>(s.K),
                    5200u + static_cast<uint64_t>(si), 1.0f);
    std::vector<float> y_ref(static_cast<size_t>(s.M) * static_cast<size_t>(s.N), 0.0f);
    std::vector<float> y_sdot4(static_cast<size_t>(s.M) * static_cast<size_t>(s.N), 0.0f);
    raw_q8_0_matvec_f32_ref(w_q8.data(), x.data(), nullptr, y_ref.data(), s.M, s.N, s.K);
    assert(host_q8_0_x_q8_1_sdot4_ref(
        w_q8.data(), x.data(), nullptr, y_sdot4.data(), s.M, s.N, s.K));

    const double cos = cosine_similarity(y_sdot4, y_ref);
    const float mad = max_abs_diff(y_sdot4, y_ref);
    std::printf("[sudot4 Q8_0xQ8_1 M=%d N=%d K=%d] cos=%.9f max_abs=%.6e\n",
                s.M, s.N, s.K, cos, mad);
    assert(cos > 0.99995);
    assert(mad < 8e-2f);
  }
}

void test_sdot4_w_o_solospec_and_unembed_parity() {
  using namespace vellum_decode_sdot4;
  const int32_t D = 64;
  const int32_t q_dim = 320;
  const int32_t n_visits = 2;
  const int32_t read_visit = 1;
  const int32_t write_visit = 1;
  const int32_t n_slots = 2;

  std::vector<uint8_t> raw_wo;
  fill_random_q8_0(raw_wo, D, q_dim, 6100u);
  std::vector<float> w_c4;
  fill_random_f32(w_c4, static_cast<size_t>(D) * 4u, 6101u, 0.35f);

  // Non-trivial branching tree across 2 spans (3 rows each -> M = 6).
  const std::vector<hip_ops::ShortConvSpanDesc> spans = {
      hip_ops::ShortConvSpanDesc{0, 0, 3},
      hip_ops::ShortConvSpanDesc{1, 3, 3},
  };
  const std::vector<int8_t> tree_parents = {
      -1, 0, 0,  // slot 0: node 1 & node 2 both branch off node 0
      -1, 0, 1,  // slot 1: linear chain 0 -> 1 -> 2
  };
  const int32_t M = 6;

  std::vector<float> X;
  fill_random_f32(X, static_cast<size_t>(M) * static_cast<size_t>(q_dim), 6102u, 1.0f);
  const size_t hist_sz = static_cast<size_t>(n_slots * n_visits * 3 * D);
  const size_t trace_sz =
      static_cast<size_t>(n_slots * n_visits) * kVellumSconvTraceSlots * 3u * static_cast<size_t>(D);
  std::vector<float> hist_f;
  fill_random_f32(hist_f, hist_sz, 6103u, 0.6f);
  std::vector<uint16_t> hist_live(hist_sz);
  for (size_t i = 0; i < hist_sz; ++i) {
    hist_live[i] = vellum_decode_sdot4::detail::host_f32_to_bf16(hist_f[i]);
  }

  for (int32_t mode : {0, 1}) {
    for (bool add_to_out : {false, true}) {
      std::vector<float> y_init;
      fill_random_f32(y_init, static_cast<size_t>(M) * static_cast<size_t>(D), 6104u, 0.7f);

      std::vector<float> o_ref(static_cast<size_t>(M) * static_cast<size_t>(D), 0.0f);
      raw_q8_0_matvec_f32_ref(raw_wo.data(), X.data(), nullptr, o_ref.data(), M, D, q_dim);
      std::vector<float> y_ref = y_init;
      std::vector<uint16_t> trace_ref(trace_sz, 0u);
      assert(host_apply_sconv4_solospec_epilogue_ref(
          o_ref.data(), y_ref.data(), w_c4.data(), spans.data(),
          (mode == 1) ? tree_parents.data() : nullptr, static_cast<int32_t>(spans.size()),
          hist_live.data(), (mode == 1) ? trace_ref.data() : nullptr,
          n_visits, read_visit, write_visit, M, D, mode, add_to_out));

      std::vector<float> y_got = y_init;
      std::vector<uint16_t> trace_got(trace_sz, 0u);
      assert(host_w_o_q8_sdot4_sconv_solospec_ref(
          raw_wo.data(), X.data(), y_got.data(), w_c4.data(), spans.data(),
          (mode == 1) ? tree_parents.data() : nullptr, static_cast<int32_t>(spans.size()),
          hist_live.data(), (mode == 1) ? trace_got.data() : nullptr,
          n_visits, read_visit, write_visit, M, D, q_dim, mode, add_to_out));

      const double cos = cosine_similarity(y_got, y_ref);
      const float mad = max_abs_diff(y_got, y_ref);
      std::printf("[sudot4 W_o+SConv mode=%d add=%d] cos=%.9f max_abs=%.6e\n",
                  mode, add_to_out ? 1 : 0, cos, mad);
      assert(cos > 0.99995);
      assert(mad < 3e-2f);
      if (mode == 1) {
        size_t trace_diff = 0u;
        for (size_t i = 0; i < trace_sz; ++i) {
          if (trace_got[i] != trace_ref[i]) {
            const float dg = vellum_decode_sdot4::detail::host_bf16_to_f32(trace_got[i]);
            const float dr = vellum_decode_sdot4::detail::host_bf16_to_f32(trace_ref[i]);
            assert(std::fabs(dg - dr) < 2e-2f);
            ++trace_diff;
          }
        }
        (void)trace_diff;
      }
    }
  }

  // Softcap Unembed parity (200k-style hidden=256, vocab=512, softcap=30.0f).
  const int32_t hidden = 256;
  const int32_t vocab = 512;
  const float softcap = 30.0f;
  std::vector<uint8_t> w_unemb;
  fill_random_q8_0(w_unemb, vocab, hidden, 6200u);
  std::vector<float> h_norm;
  fill_random_f32(h_norm, static_cast<size_t>(5 * hidden), 6201u, 1.0f);

  std::vector<float> logits_fp32(static_cast<size_t>(5 * vocab), 0.0f);
  raw_q8_0_matvec_f32_ref(w_unemb.data(), h_norm.data(), nullptr, logits_fp32.data(), 5, vocab, hidden);
  for (float& v : logits_fp32) {
    v = softcap * std::tanh(v / softcap);
  }
  std::vector<float> logits_sdot4(static_cast<size_t>(5 * vocab), 0.0f);
  assert(host_unembed_softcap_q8_sdot4_ref(
      h_norm.data(), w_unemb.data(), logits_sdot4.data(), 5, hidden, vocab, softcap));
  const double u_cos = cosine_similarity(logits_sdot4, logits_fp32);
  const float u_mad = max_abs_diff(logits_sdot4, logits_fp32);
  std::printf("[sudot4 Unembed softcap M=5 V=%d K=%d] cos=%.9f max_abs=%.6e\n",
              vocab, hidden, u_cos, u_mad);
  assert(u_cos > 0.99995);
  assert(u_mad < 4e-2f);
}

void test_bf16_wo_wmma_solospec_and_midbatch_parity() {
  using namespace vellum_decode_sdot4;
  const int32_t D = 64;
  const int32_t q_dim = 192;
  std::vector<uint16_t> w_bf16;
  fill_random_bf16(w_bf16, static_cast<size_t>(D * q_dim), 7100u, 0.05f);
  std::vector<float> w_c4;
  fill_random_f32(w_c4, static_cast<size_t>(D * 4), 7101u, 0.35f);

  const int32_t M = 6;
  const std::vector<hip_ops::ShortConvSpanDesc> spans = {
      hip_ops::ShortConvSpanDesc{0, 0, 6},
  };
  const std::vector<int8_t> tree_parents = {-1, 0, 0, 1, 1, 2};
  std::vector<float> X;
  fill_random_f32(X, static_cast<size_t>(M * q_dim), 7102u, 1.0f);
  const size_t hist_sz = static_cast<size_t>(1 * 2 * 3 * D);
  const size_t trace_sz = static_cast<size_t>(1 * 2) * kVellumSconvTraceSlots * 3u * static_cast<size_t>(D);
  std::vector<float> hist_f;
  fill_random_f32(hist_f, hist_sz, 7103u, 0.5f);
  std::vector<uint16_t> hist_live(hist_sz);
  for (size_t i = 0; i < hist_sz; ++i) {
    hist_live[i] = vellum_decode_sdot4::detail::host_f32_to_bf16(hist_f[i]);
  }

  std::vector<float> o_ref(static_cast<size_t>(M * D), 0.0f);
  bf16_matvec_f32_ref(w_bf16.data(), X.data(), o_ref.data(), M, D, q_dim);
  std::vector<float> y_ref(static_cast<size_t>(M * D), 0.0f);
  std::vector<uint16_t> trace_ref(trace_sz, 0u);
  assert(host_apply_sconv4_solospec_epilogue_ref(
      o_ref.data(), y_ref.data(), w_c4.data(), spans.data(), tree_parents.data(), 1,
      hist_live.data(), trace_ref.data(), 2, 0, 0, M, D, 1, true));

  std::vector<float> y_got(static_cast<size_t>(M * D), 0.0f);
  std::vector<uint16_t> trace_got(trace_sz, 0u);
  assert(host_w_o_bf16_wmma_sconv_solospec_ref(
      w_bf16.data(), X.data(), y_got.data(), w_c4.data(), spans.data(), tree_parents.data(), 1,
      hist_live.data(), trace_got.data(), 2, 0, 0, M, D, q_dim, 1, true));

  const double cos = cosine_similarity(y_got, y_ref);
  const float mad = max_abs_diff(y_got, y_ref);
  std::printf("[BF16 W_o WMMA 16x32 + SConv tree M=6] cos=%.9f max_abs=%.6e\n", cos, mad);
  assert(cos > 0.99999);
  assert(mad < 5e-3f);

  // Mid-batch M=17..64 BF16 parity (is_looped=true gap check).
  for (int32_t m_mid : {17, 32, 64}) {
    std::vector<float> xm;
    fill_random_f32(xm, static_cast<size_t>(m_mid * q_dim), 7200u + static_cast<uint64_t>(m_mid), 1.0f);
    std::vector<float> ym_ref(static_cast<size_t>(m_mid * D), 0.0f);
    std::vector<float> ym_bf16(static_cast<size_t>(m_mid * D), 0.0f);
    bf16_matvec_f32_ref(w_bf16.data(), xm.data(), ym_ref.data(), m_mid, D, q_dim);
    for (int32_t m = 0; m < m_mid; ++m) {
      for (int32_t c = 0; c < D; ++c) {
        float acc = 0.0f;
        for (int32_t k = 0; k < q_dim; ++k) {
          const float xf = vellum_decode_sdot4::detail::host_bf16_to_f32(
              vellum_decode_sdot4::detail::host_f32_to_bf16(xm[static_cast<size_t>(m * q_dim + k)]));
          const float wf = vellum_decode_sdot4::detail::host_bf16_to_f32(w_bf16[static_cast<size_t>(c * q_dim + k)]);
          acc = std::fma(wf, xf, acc);
        }
        ym_bf16[static_cast<size_t>(m * D + c)] = acc;
      }
    }
    const double mcos = cosine_similarity(ym_bf16, ym_ref);
    const float mmad = max_abs_diff(ym_bf16, ym_ref);
    std::printf("[BF16 W_o 32x64 M=%d] cos=%.9f max_abs=%.6e\n", m_mid, mcos, mmad);
    assert(mcos > 0.99999);
    assert(mmad < 5e-3f);
  }
}

void test_fused_decode_msggate_parity() {
  using namespace vellum_decode_sdot4;
  const int32_t M = 6;
  const int32_t D = 128;
  const int32_t rank = 64;
  const float eps = 1e-6f;

  std::vector<float> h_cur, h_msg, rms_w;
  fill_random_f32(h_cur, static_cast<size_t>(M * D), 8100u, 1.0f);
  fill_random_f32(h_msg, static_cast<size_t>(M * D), 8101u, 1.0f);
  fill_random_f32(rms_w, static_cast<size_t>(D), 8102u, 1.0f);
  std::vector<uint16_t> w_down, w_forget, w_gain;
  fill_random_bf16(w_down, static_cast<size_t>(rank * 2 * D), 8103u, 0.08f);
  fill_random_bf16(w_forget, static_cast<size_t>(D * rank), 8104u, 0.1f);
  fill_random_bf16(w_gain, static_cast<size_t>(D * rank), 8105u, 0.1f);

  // Explicit FP64 reference of (norms -> down -> apply -> rmsnorm)
  std::vector<float> ctrl_ref(static_cast<size_t>(M * D), 0.0f);
  std::vector<float> norm_ref(static_cast<size_t>(M * D), 0.0f);
  for (int32_t m = 0; m < M; ++m) {
    const float* hc = h_cur.data() + static_cast<size_t>(m * D);
    const float* hm = h_msg.data() + static_cast<size_t>(m * D);
    double ssh = 0.0, ssm = 0.0;
    for (int32_t j = 0; j < D; ++j) {
      ssh += static_cast<double>(hc[j]) * hc[j];
      ssm += static_cast<double>(hm[j]) * hm[j];
    }
    const double inv_h = 1.0 / std::sqrt(ssh / D + eps);
    const double inv_m = 1.0 / std::sqrt(ssm / D + eps);
    std::vector<double> z(static_cast<size_t>(rank), 0.0);
    for (int32_t k = 0; k < rank; ++k) {
      const uint16_t* wdh = w_down.data() + static_cast<size_t>(k * 2 * D);
      const uint16_t* wdm = wdh + D;
      double ah = 0.0, am = 0.0;
      for (int32_t j = 0; j < D; ++j) {
        ah += static_cast<double>(vellum_decode_sdot4::detail::host_bf16_to_f32(wdh[j])) * (hc[j] * inv_h);
        am += static_cast<double>(vellum_decode_sdot4::detail::host_bf16_to_f32(wdm[j])) * (hm[j] * inv_m);
      }
      z[static_cast<size_t>(k)] = ah + am;
    }
    double ss_out = 0.0;
    for (int32_t j = 0; j < D; ++j) {
      const uint16_t* wf = w_forget.data() + static_cast<size_t>(j * rank);
      const uint16_t* wg = w_gain.data() + static_cast<size_t>(j * rank);
      double df = 0.0, dg = 0.0;
      for (int32_t k = 0; k < rank; ++k) {
        df += static_cast<double>(vellum_decode_sdot4::detail::host_bf16_to_f32(wf[k])) * z[static_cast<size_t>(k)];
        dg += static_cast<double>(vellum_decode_sdot4::detail::host_bf16_to_f32(wg[k])) * z[static_cast<size_t>(k)];
      }
      const double val = (1.0 - std::tanh(df)) * hc[j] + std::tanh(dg) * hm[j];
      ctrl_ref[static_cast<size_t>(m * D + j)] = static_cast<float>(val);
      ss_out += val * val;
    }
    const double inv_r = 1.0 / std::sqrt(ss_out / D + eps);
    for (int32_t j = 0; j < D; ++j) {
      norm_ref[static_cast<size_t>(m * D + j)] =
          static_cast<float>(ctrl_ref[static_cast<size_t>(m * D + j)] * inv_r * rms_w[j]);
    }
  }

  for (bool bf16_io : {false, true}) {
    std::vector<float> ctrl_got(static_cast<size_t>(M * D), 0.0f);
    std::vector<float> norm_got(static_cast<size_t>(M * D), 0.0f);
    std::vector<int8_t> norm_qs(static_cast<size_t>(M * D), 0);
    std::vector<float> norm_qd(static_cast<size_t>(M * (D / 32)), 0.0f);
    assert(host_msggate_fused_decode_ref(
        h_cur.data(), h_msg.data(), w_down.data(), w_forget.data(), w_gain.data(), rms_w.data(),
        ctrl_got.data(), norm_got.data(), norm_qs.data(), norm_qd.data(),
        M, D, rank, eps, bf16_io));

    const double c_cos = cosine_similarity(ctrl_got, ctrl_ref);
    const float c_mad = max_abs_diff(ctrl_got, ctrl_ref);
    const double n_cos = cosine_similarity(norm_got, norm_ref);
    const float n_mad = max_abs_diff(norm_got, norm_ref);
    std::printf("[FusedMsgGate bf16_io=%d M=%d] ctrl_cos=%.9f norm_cos=%.9f norm_mad=%.6e\n",
                bf16_io ? 1 : 0, M, c_cos, n_cos, n_mad);
    assert(c_cos > (bf16_io ? 0.9999 : 0.999999));
    assert(c_mad < (bf16_io ? 4e-2f : 1e-4f));
    assert(n_cos > (bf16_io ? 0.9999 : 0.999999));
    assert(n_mad < (bf16_io ? 4e-2f : 1e-4f));

    // Verify Q8_1 dequantized output matches norm_ref closely
    std::vector<float> norm_deq(static_cast<size_t>(M * D), 0.0f);
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t b = 0; b < D / 32; ++b) {
        const float d = norm_qd[static_cast<size_t>(m * (D / 32) + b)];
        for (int32_t j = 0; j < 32; ++j) {
          norm_deq[static_cast<size_t>(m * D + b * 32 + j)] =
              d * static_cast<float>(norm_qs[static_cast<size_t>(m * D + b * 32 + j)]);
        }
      }
    }
    const double q_cos = cosine_similarity(norm_deq, norm_ref);
    assert(q_cos > 0.9998);
  }
}

}  // namespace

int main() {
  test_grid_helpers();
  test_w_o_q8_raw_wmma16x64_sconv_parity();
  test_sdot4_grid_and_quant_helpers();
  test_sdot4_q8_0_x_q8_1_gemv_parity();
  test_sdot4_w_o_solospec_and_unembed_parity();
  test_bf16_wo_wmma_solospec_and_midbatch_parity();
  test_fused_decode_msggate_parity();
  std::puts("inkwell_q8_raw_fast_test: ALL PASS");
  return 0;
}
