// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room unit tests for Inkwell 16B-aligned SOA MoE repacking and
// hardware fdot2 numerical parity (IQ2_XXS W13 + IQ2_S W2).

#include "kps/keel/inkwell_moe_soa_fdot2.hpp"
#include "kps/keel/vellum_moe_soa.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace kps::keel;
using namespace kps::keel::inkwell_moe_soa;

void fill_random_iq2xxs_expert(
    std::vector<uint8_t>& buf, int32_t D, int32_t inter, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<uint32_t> byte_dist(0u, 255u);
  // Realistic IQ2 superblock scales (weights ~N(0, 0.03), outputs ~O(1)).
  std::uniform_real_distribution<float> scale_dist(0.00005f, 0.0006f);

  const size_t nb = static_cast<size_t>(D / 256);
  const size_t n_rows = static_cast<size_t>(2 * inter);
  const size_t row_bytes = nb * quant::kIq2XxsBlockBytes;
  buf.resize(n_rows * row_bytes);

  for (size_t r = 0; r < n_rows; ++r) {
    for (size_t b = 0; b < nb; ++b) {
      uint8_t* blk = buf.data() + r * row_bytes + b * quant::kIq2XxsBlockBytes;
      const uint16_t d_bits = detail::host_f32_to_f16_bits(scale_dist(rng));
      detail::host_store_u16(blk, d_bits);
      for (size_t k = 2u; k < quant::kIq2XxsBlockBytes; ++k) {
        blk[k] = static_cast<uint8_t>(byte_dist(rng));
      }
    }
  }
}

void fill_random_iq2s_expert(
    std::vector<uint8_t>& buf, int32_t D, int32_t stored_dn_inter, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<uint32_t> byte_dist(0u, 255u);
  // Realistic IQ2_S superblock scales (unit-scale outputs ~O(1)).
  std::uniform_real_distribution<float> scale_dist(0.00001f, 0.00012f);

  const size_t nb = static_cast<size_t>(stored_dn_inter / 256);
  const size_t row_bytes = nb * quant::kIq2SBlockBytes;
  buf.resize(static_cast<size_t>(D) * row_bytes);

  for (int32_t r = 0; r < D; ++r) {
    for (size_t b = 0; b < nb; ++b) {
      uint8_t* blk = buf.data() + static_cast<size_t>(r) * row_bytes + b * quant::kIq2SBlockBytes;
      const uint16_t d_bits = detail::host_f32_to_f16_bits(scale_dist(rng));
      detail::host_store_u16(blk, d_bits);
      for (size_t k = 2u; k < quant::kIq2SBlockBytes; ++k) {
        blk[k] = static_cast<uint8_t>(byte_dist(rng));
      }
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

void test_eligibility_and_zero_overhead() {
  // Inkwell v2 exact geometry: D=4608, inter=2304
  const size_t w13_raw = static_cast<size_t>(2 * 2304) * static_cast<size_t>(4608 / 256) *
                         quant::kIq2XxsBlockBytes;
  const size_t w2_raw = static_cast<size_t>(4608) * static_cast<size_t>(2304 / 256) *
                        quant::kIq2SBlockBytes;
  assert(w13_raw == 5474304u);
  assert(w2_raw == 3400704u);
  assert(iq2xxs_w13_soa_expert_bytes(4608, 2304) == w13_raw);
  assert(iq2s_w2_soa_expert_bytes(4608, 2304) == w2_raw);
  assert(can_repack_iq2xxs_w13_soa(4608, 2304, w13_raw));
  assert(can_repack_iq2s_w2_soa(4608, 2304, w2_raw));
  assert((iq2xxs_w13_soa_sub_slab_bytes(4608, 2304) % 128u) == 0u);
  assert((iq2s_w2_soa_blk80_slab_bytes(4608, 2304) % 16u) == 0u);

  // Reject unaligned / mismatched shapes cleanly
  assert(!can_repack_iq2xxs_w13_soa(300, 64, 1000));
  assert(!can_repack_iq2xxs_w13_soa(256, 3, iq2xxs_w13_soa_expert_bytes(256, 3)));  // 396 % 16 != 0
  assert(!can_repack_iq2s_w2_soa(4608, 300, 1000));
  assert(!can_repack_iq2s_w2_soa(3, 256, iq2s_w2_soa_expert_bytes(3, 256)));        // 246 % 16 != 0
}

void test_fp16_codebook_exactness_and_sign_xor_mask() {
  // Verify every byte in IQ2_XXS (256) and IQ2_S (1024) codebooks converts bit-exact to FP16,
  // and verify the packed 32-bit half2 sign-XOR bitmask across all 256 sign masks.
  const auto& xxs_cb = quant::gguf_iq2xxs_format_codebook();
  for (size_t i = 0; i < xxs_cb.size(); ++i) {
    const uint64_t g = xxs_cb[i];
    for (uint32_t j = 0; j < 8u; ++j) {
      const float mag = static_cast<float>((g >> (8u * j)) & 0xffu);
      const float mag_f16 = detail::host_round_f32_to_f16(mag);
      assert(mag == mag_f16);
    }
  }

  const auto& iq2s_cb = quant::gguf_iq2s_format_codebook();
  for (size_t i = 0; i < iq2s_cb.size(); ++i) {
    const uint64_t g = iq2s_cb[i];
    for (uint32_t j = 0; j < 8u; ++j) {
      const float mag = static_cast<float>((g >> (8u * j)) & 0xffu);
      const float mag_f16 = detail::host_round_f32_to_f16(mag);
      assert(mag == mag_f16);
    }
  }

  // Verify packed half2 sign-XOR masks for every 8-bit sign mask 0..255
  const uint64_t sample_g = iq2s_cb[777];
  uint32_t w4[4];
  for (uint32_t p = 0; p < 4u; ++p) {
    const uint16_t h0 = detail::host_f32_to_f16_bits(
        static_cast<float>((sample_g >> (16u * p)) & 0xffu));
    const uint16_t h1 = detail::host_f32_to_f16_bits(
        static_cast<float>((sample_g >> (16u * p + 8u)) & 0xffu));
    w4[p] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16u);
  }

  for (uint32_t sg = 0; sg < 256u; ++sg) {
    const uint32_t u[4] = {
        w4[0] ^ (((sg << 15u) | (sg << 30u)) & 0x80008000u),
        w4[1] ^ (((sg << 13u) | (sg << 28u)) & 0x80008000u),
        w4[2] ^ (((sg << 11u) | (sg << 26u)) & 0x80008000u),
        w4[3] ^ (((sg << 9u)  | (sg << 24u)) & 0x80008000u),
    };
    for (uint32_t j = 0; j < 8u; ++j) {
      const uint16_t hbits = static_cast<uint16_t>((j & 1u) ? (u[j >> 1u] >> 16u)
                                                            : (u[j >> 1u] & 0xffffu));
      const float got = quant::f16_to_f32(hbits);
      const float mag = static_cast<float>((sample_g >> (8u * j)) & 0xffu);
      const float expected = (((sg >> j) & 1u) != 0u) ? -mag : mag;
      assert(got == expected);
    }
  }
}

void test_iq2xxs_w13_repack_decode_and_fdot2_parity(bool interleaved_gu) {
  const int32_t D = 1024;
  const int32_t inter = 64;
  const int32_t n_experts = 3;
  const size_t exp_bytes = iq2xxs_w13_soa_expert_bytes(D, inter);
  assert(can_repack_iq2xxs_w13_soa(D, inter, exp_bytes));

  std::vector<uint8_t> raw_tensor(static_cast<size_t>(n_experts) * exp_bytes);
  for (int32_t e = 0; e < n_experts; ++e) {
    std::vector<uint8_t> exp;
    fill_random_iq2xxs_expert(exp, D, inter, 1000u + static_cast<uint64_t>(e) + (interleaved_gu ? 99u : 0u));
    assert(exp.size() == exp_bytes);
    std::memcpy(raw_tensor.data() + static_cast<size_t>(e) * exp_bytes, exp.data(), exp_bytes);
  }

  // Test stream repack + lossless round-trip
  std::vector<uint8_t> soa_tensor(raw_tensor.size(), 0u);
  assert(repack_iq2xxs_w13_tensor_soa(
      raw_tensor.data(), soa_tensor.data(), n_experts, D, inter, exp_bytes, interleaved_gu));

  // Test in-place repack matches stream repack byte-for-byte
  std::vector<uint8_t> inplace_tensor = raw_tensor;
  assert(repack_iq2xxs_w13_tensor_soa_inplace(
      inplace_tensor.data(), n_experts, D, inter, exp_bytes, interleaved_gu));
  assert(std::memcmp(soa_tensor.data(), inplace_tensor.data(), soa_tensor.size()) == 0);

  // Test lossless unrepack back to raw bytes
  std::vector<uint8_t> restored(exp_bytes, 0u);
  for (int32_t e = 0; e < n_experts; ++e) {
    const uint8_t* raw_e = raw_tensor.data() + static_cast<size_t>(e) * exp_bytes;
    const uint8_t* soa_e = soa_tensor.data() + static_cast<size_t>(e) * exp_bytes;
    assert(unrepack_iq2xxs_w13_expert_soa(soa_e, restored.data(), D, inter, interleaved_gu));
    assert(std::memcmp(raw_e, restored.data(), exp_bytes) == 0);
  }

  // Test exact bit-for-bit weight decode parity vs quant::dequant_iq2_xxs_row
  const size_t raw_row_bytes = static_cast<size_t>(D / 256) * quant::kIq2XxsBlockBytes;
  std::vector<float> ref_g(static_cast<size_t>(D)), ref_u(static_cast<size_t>(D));
  std::vector<float> soa_g(static_cast<size_t>(D)), soa_u(static_cast<size_t>(D));

  for (int32_t e = 0; e < n_experts; ++e) {
    const uint8_t* raw_e = raw_tensor.data() + static_cast<size_t>(e) * exp_bytes;
    const uint8_t* soa_e = soa_tensor.data() + static_cast<size_t>(e) * exp_bytes;
    for (int32_t r = 0; r < inter; ++r) {
      const size_t g_idx = interleaved_gu ? static_cast<size_t>(2 * r) : static_cast<size_t>(r);
      const size_t u_idx = interleaved_gu ? static_cast<size_t>(2 * r + 1) : static_cast<size_t>(inter + r);
      assert(quant::dequant_iq2_xxs_row(raw_e + g_idx * raw_row_bytes, ref_g.data(), static_cast<size_t>(D)));
      assert(quant::dequant_iq2_xxs_row(raw_e + u_idx * raw_row_bytes, ref_u.data(), static_cast<size_t>(D)));
      assert(host_decode_iq2xxs_w13_soa_row_pair(soa_e, D, inter, r, soa_g.data(), soa_u.data()));
      assert(max_abs_diff(ref_g, soa_g) == 0.0f);
      assert(max_abs_diff(ref_u, soa_u) == 0.0f);
    }
  }

  // Test fdot2 GEMV + SiTU numerical parity vs FP32 reference
  std::mt19937 rng(42u);
  std::normal_distribution<float> x_dist(0.0f, 0.5f);
  std::vector<float> x(static_cast<size_t>(D));
  for (float& v : x) v = x_dist(rng);

  const uint8_t* raw_e = raw_tensor.data() + exp_bytes;
  const uint8_t* soa_e = soa_tensor.data() + exp_bytes;
  std::vector<float> ref_mid(static_cast<size_t>(inter), 0.0f);
  std::vector<float> fdot2_mid(static_cast<size_t>(inter), 0.0f);

  for (int32_t r = 0; r < inter; ++r) {
    const size_t g_idx = interleaved_gu ? static_cast<size_t>(2 * r) : static_cast<size_t>(r);
    const size_t u_idx = interleaved_gu ? static_cast<size_t>(2 * r + 1) : static_cast<size_t>(inter + r);
    assert(quant::dequant_iq2_xxs_row(raw_e + g_idx * raw_row_bytes, ref_g.data(), static_cast<size_t>(D)));
    assert(quant::dequant_iq2_xxs_row(raw_e + u_idx * raw_row_bytes, ref_u.data(), static_cast<size_t>(D)));
    double ga = 0.0, ua = 0.0;
    for (int32_t c = 0; c < D; ++c) {
      ga += static_cast<double>(ref_g[static_cast<size_t>(c)]) * static_cast<double>(x[static_cast<size_t>(c)]);
      ua += static_cast<double>(ref_u[static_cast<size_t>(c)]) * static_cast<double>(x[static_cast<size_t>(c)]);
    }
    ref_mid[static_cast<size_t>(r)] = hip_gemm_moe::situ_f32(
        static_cast<float>(ga), static_cast<float>(ua));
  }
  assert(host_w13_iq2xxs_soa_fdot2_ref(soa_e, x.data(), fdot2_mid.data(), D, inter));

  const float mad = max_abs_diff(ref_mid, fdot2_mid);
  const double cos = cosine_similarity(ref_mid, fdot2_mid);
  std::printf("[IQ2_XXS W13 interleaved=%d] max_abs=%.6e cos=%.9f\n",
              interleaved_gu ? 1 : 0, static_cast<double>(mad), cos);
  assert(mad < 1e-4f);
  assert(cos > 0.99999);

  // When inputs are exact FP16, weights+signs+scales match FP32 to FP32 rounding (~1e-6).
  std::vector<float> x_f16(static_cast<size_t>(D));
  for (size_t i = 0; i < x.size(); ++i) x_f16[i] = detail::host_round_f32_to_f16(x[i]);
  for (int32_t r = 0; r < inter; ++r) {
    const size_t g_idx = interleaved_gu ? static_cast<size_t>(2 * r) : static_cast<size_t>(r);
    const size_t u_idx = interleaved_gu ? static_cast<size_t>(2 * r + 1) : static_cast<size_t>(inter + r);
    assert(quant::dequant_iq2_xxs_row(raw_e + g_idx * raw_row_bytes, ref_g.data(), static_cast<size_t>(D)));
    assert(quant::dequant_iq2_xxs_row(raw_e + u_idx * raw_row_bytes, ref_u.data(), static_cast<size_t>(D)));
    double ga = 0.0, ua = 0.0;
    for (int32_t c = 0; c < D; ++c) {
      ga += static_cast<double>(ref_g[static_cast<size_t>(c)]) * static_cast<double>(x_f16[static_cast<size_t>(c)]);
      ua += static_cast<double>(ref_u[static_cast<size_t>(c)]) * static_cast<double>(x_f16[static_cast<size_t>(c)]);
    }
    ref_mid[static_cast<size_t>(r)] = hip_gemm_moe::situ_f32(
        static_cast<float>(ga), static_cast<float>(ua));
  }
  assert(host_w13_iq2xxs_soa_fdot2_ref(soa_e, x_f16.data(), fdot2_mid.data(), D, inter));
  assert(max_abs_diff(ref_mid, fdot2_mid) < 1e-5f);
}

void test_iq2s_w2_repack_decode_and_fdot2_parity(int32_t logical_inter, int32_t stored_dn_inter) {
  const int32_t D = 128;
  const int32_t n_experts = 3;
  const size_t exp_bytes = iq2s_w2_soa_expert_bytes(D, stored_dn_inter);
  assert(can_repack_iq2s_w2_soa(D, stored_dn_inter, exp_bytes));

  std::vector<uint8_t> raw_tensor(static_cast<size_t>(n_experts) * exp_bytes);
  for (int32_t e = 0; e < n_experts; ++e) {
    std::vector<uint8_t> exp;
    fill_random_iq2s_expert(exp, D, stored_dn_inter, 2000u + static_cast<uint64_t>(e) + static_cast<uint64_t>(logical_inter));
    assert(exp.size() == exp_bytes);
    std::memcpy(raw_tensor.data() + static_cast<size_t>(e) * exp_bytes, exp.data(), exp_bytes);
  }

  // Test stream repack + in-place repack equality
  std::vector<uint8_t> soa_tensor(raw_tensor.size(), 0u);
  assert(repack_iq2s_w2_tensor_soa(
      raw_tensor.data(), soa_tensor.data(), n_experts, D, stored_dn_inter, exp_bytes));

  std::vector<uint8_t> inplace_tensor = raw_tensor;
  assert(repack_iq2s_w2_tensor_soa_inplace(
      inplace_tensor.data(), n_experts, D, stored_dn_inter, exp_bytes));
  assert(std::memcmp(soa_tensor.data(), inplace_tensor.data(), soa_tensor.size()) == 0);

  // Test lossless unrepack
  std::vector<uint8_t> restored(exp_bytes, 0u);
  for (int32_t e = 0; e < n_experts; ++e) {
    const uint8_t* raw_e = raw_tensor.data() + static_cast<size_t>(e) * exp_bytes;
    const uint8_t* soa_e = soa_tensor.data() + static_cast<size_t>(e) * exp_bytes;
    assert(unrepack_iq2s_w2_expert_soa(soa_e, restored.data(), D, stored_dn_inter));
    assert(std::memcmp(raw_e, restored.data(), exp_bytes) == 0);
  }

  // Test exact bit-for-bit decode parity vs quant::dequant_iq2_s_row
  const auto& cb = quant::gguf_iq2s_format_codebook();
  const size_t raw_row_bytes = static_cast<size_t>(stored_dn_inter / 256) * quant::kIq2SBlockBytes;
  std::vector<float> ref_w(static_cast<size_t>(stored_dn_inter));
  std::vector<float> soa_w(static_cast<size_t>(stored_dn_inter));

  for (int32_t e = 0; e < n_experts; ++e) {
    const uint8_t* raw_e = raw_tensor.data() + static_cast<size_t>(e) * exp_bytes;
    const uint8_t* soa_e = soa_tensor.data() + static_cast<size_t>(e) * exp_bytes;
    for (int32_t r = 0; r < D; ++r) {
      assert(quant::dequant_iq2_s_row(
          raw_e + static_cast<size_t>(r) * raw_row_bytes,
          ref_w.data(), static_cast<size_t>(stored_dn_inter), cb));
      assert(host_decode_iq2s_w2_soa_row(soa_e, D, stored_dn_inter, r, soa_w.data(), cb));
      assert(max_abs_diff(ref_w, soa_w) == 0.0f);
    }
  }

  // Test fdot2 W2 GEMV numerical parity vs FP32 reference
  std::mt19937 rng(123u);
  std::normal_distribution<float> m_dist(0.0f, 0.25f);
  std::vector<float> mid(static_cast<size_t>(logical_inter));
  for (float& v : mid) v = m_dist(rng);

  const uint8_t* raw_e = raw_tensor.data() + 2u * exp_bytes;
  const uint8_t* soa_e = soa_tensor.data() + 2u * exp_bytes;
  std::vector<float> ref_out(static_cast<size_t>(D), 0.0f);
  std::vector<float> fdot2_out(static_cast<size_t>(D), 0.0f);

  for (int32_t r = 0; r < D; ++r) {
    assert(quant::dequant_iq2_s_row(
        raw_e + static_cast<size_t>(r) * raw_row_bytes,
        ref_w.data(), static_cast<size_t>(stored_dn_inter), cb));
    double acc = 0.0;
    for (int32_t c = 0; c < logical_inter; ++c) {
      acc += static_cast<double>(ref_w[static_cast<size_t>(c)]) *
             static_cast<double>(mid[static_cast<size_t>(c)]);
    }
    ref_out[static_cast<size_t>(r)] = static_cast<float>(acc);
  }
  assert(host_w2_iq2s_soa_fdot2_ref(
      soa_e, mid.data(), fdot2_out.data(), D, logical_inter, stored_dn_inter, cb));

  const float mad = max_abs_diff(ref_out, fdot2_out);
  const double cos = cosine_similarity(ref_out, fdot2_out);
  std::printf("[IQ2_S W2 logical=%d stored=%d] max_abs=%.6e cos=%.9f\n",
              logical_inter, stored_dn_inter, static_cast<double>(mad), cos);
  assert(mad < 1e-4f);
  assert(cos > 0.99999);

  // When inputs are exact FP16, weights+signs+scales match FP32 to FP32 rounding (~1e-6).
  std::vector<float> mid_f16(static_cast<size_t>(logical_inter));
  for (size_t i = 0; i < mid.size(); ++i) mid_f16[i] = detail::host_round_f32_to_f16(mid[i]);
  for (int32_t r = 0; r < D; ++r) {
    assert(quant::dequant_iq2_s_row(
        raw_e + static_cast<size_t>(r) * raw_row_bytes,
        ref_w.data(), static_cast<size_t>(stored_dn_inter), cb));
    double acc = 0.0;
    for (int32_t c = 0; c < logical_inter; ++c) {
      acc += static_cast<double>(ref_w[static_cast<size_t>(c)]) *
             static_cast<double>(mid_f16[static_cast<size_t>(c)]);
    }
    ref_out[static_cast<size_t>(r)] = static_cast<float>(acc);
  }
  assert(host_w2_iq2s_soa_fdot2_ref(
      soa_e, mid_f16.data(), fdot2_out.data(), D, logical_inter, stored_dn_inter, cb));
  assert(max_abs_diff(ref_out, fdot2_out) < 1e-5f);
}

void test_inkwell_v2_full_expert_dimensions() {
  // Exact Inkwell v2 single-expert geometry: D=4608, inter=2304
  const int32_t D = 4608;
  const int32_t inter = 2304;

  // W13 IQ2_XXS
  {
    std::vector<uint8_t> raw_w13;
    fill_random_iq2xxs_expert(raw_w13, D, inter, 7777u);
    std::vector<uint8_t> soa_w13(raw_w13.size(), 0u);
    std::vector<uint8_t> back_w13(raw_w13.size(), 0u);
    assert(repack_iq2xxs_w13_expert_soa(raw_w13.data(), soa_w13.data(), D, inter, false));
    assert(unrepack_iq2xxs_w13_expert_soa(soa_w13.data(), back_w13.data(), D, inter, false));
    assert(std::memcmp(raw_w13.data(), back_w13.data(), raw_w13.size()) == 0);

    std::mt19937 rng(888u);
    std::normal_distribution<float> dist(0.0f, 0.2f);
    std::vector<float> x(static_cast<size_t>(D));
    for (float& v : x) v = dist(rng);

    std::vector<float> fdot2_mid(static_cast<size_t>(inter));
    assert(host_w13_iq2xxs_soa_fdot2_ref(soa_w13.data(), x.data(), fdot2_mid.data(), D, inter));

    // Spot-check 32 rows across the full 2304 rows against FP32 reference
    const size_t raw_row_bytes = static_cast<size_t>(D / 256) * quant::kIq2XxsBlockBytes;
    std::vector<float> ref_g(static_cast<size_t>(D)), ref_u(static_cast<size_t>(D));
    std::vector<float> ref_spot, got_spot;
    for (int32_t r = 0; r < inter; r += 71) {
      assert(quant::dequant_iq2_xxs_row(
          raw_w13.data() + static_cast<size_t>(r) * raw_row_bytes, ref_g.data(), static_cast<size_t>(D)));
      assert(quant::dequant_iq2_xxs_row(
          raw_w13.data() + static_cast<size_t>(inter + r) * raw_row_bytes, ref_u.data(), static_cast<size_t>(D)));
      double ga = 0.0, ua = 0.0;
      for (int32_t c = 0; c < D; ++c) {
        ga += static_cast<double>(ref_g[static_cast<size_t>(c)]) * static_cast<double>(x[static_cast<size_t>(c)]);
        ua += static_cast<double>(ref_u[static_cast<size_t>(c)]) * static_cast<double>(x[static_cast<size_t>(c)]);
      }
      ref_spot.push_back(hip_gemm_moe::situ_f32(static_cast<float>(ga), static_cast<float>(ua)));
      got_spot.push_back(fdot2_mid[static_cast<size_t>(r)]);
    }
    const float mad = max_abs_diff(ref_spot, got_spot);
    const double cos = cosine_similarity(ref_spot, got_spot);
    std::printf("[Inkwell v2 W13 4608->2304] max_abs=%.6e cos=%.9f\n",
                static_cast<double>(mad), cos);
    assert(mad < 1e-4f);
    assert(cos > 0.99999);
  }

  // W2 IQ2_S
  {
    std::vector<uint8_t> raw_w2;
    fill_random_iq2s_expert(raw_w2, D, inter, 9999u);
    std::vector<uint8_t> soa_w2(raw_w2.size(), 0u);
    std::vector<uint8_t> back_w2(raw_w2.size(), 0u);
    assert(repack_iq2s_w2_expert_soa(raw_w2.data(), soa_w2.data(), D, inter));
    assert(unrepack_iq2s_w2_expert_soa(soa_w2.data(), back_w2.data(), D, inter));
    assert(std::memcmp(raw_w2.data(), back_w2.data(), raw_w2.size()) == 0);

    std::mt19937 rng(999u);
    std::normal_distribution<float> dist(0.0f, 0.2f);
    std::vector<float> mid(static_cast<size_t>(inter));
    for (float& v : mid) v = dist(rng);

    const auto& cb = quant::gguf_iq2s_format_codebook();
    std::vector<float> fdot2_out(static_cast<size_t>(D));
    assert(host_w2_iq2s_soa_fdot2_ref(soa_w2.data(), mid.data(), fdot2_out.data(), D, inter, inter, cb));

    const size_t raw_row_bytes = static_cast<size_t>(inter / 256) * quant::kIq2SBlockBytes;
    std::vector<float> ref_w(static_cast<size_t>(inter));
    std::vector<float> ref_spot, got_spot;
    for (int32_t r = 0; r < D; r += 137) {
      assert(quant::dequant_iq2_s_row(
          raw_w2.data() + static_cast<size_t>(r) * raw_row_bytes, ref_w.data(), static_cast<size_t>(inter), cb));
      double acc = 0.0;
      for (int32_t c = 0; c < inter; ++c) {
        acc += static_cast<double>(ref_w[static_cast<size_t>(c)]) * static_cast<double>(mid[static_cast<size_t>(c)]);
      }
      ref_spot.push_back(static_cast<float>(acc));
      got_spot.push_back(fdot2_out[static_cast<size_t>(r)]);
    }
    const float mad = max_abs_diff(ref_spot, got_spot);
    const double cos = cosine_similarity(ref_spot, got_spot);
    std::printf("[Inkwell v2 W2  2304->4608] max_abs=%.6e cos=%.9f\n",
                static_cast<double>(mad), cos);
    assert(mad < 1e-4f);
    assert(cos > 0.99999);
  }
}

void test_vellum_moe_soa_roundtrip_and_dimensions() {
  using namespace kps::keel::vellum_moe_soa;
  // Full Vellum Mix-a dimensions: D=2304, logical_inter=1152, stored_dn_inter=1280.
  constexpr int32_t D = 2304;
  constexpr int32_t inter = 1152;
  constexpr int32_t stored_inter = 1280;

  const size_t iq2s_w13_bytes =
      static_cast<size_t>(2 * inter) * static_cast<size_t>(D / 256) * quant::kIq2SBlockBytes;
  const size_t iq3s_w13_bytes =
      static_cast<size_t>(2 * inter) * static_cast<size_t>(D / 256) * quant::kIq3SBlockBytes;
  const size_t iq3s_w2_bytes =
      static_cast<size_t>(D) * static_cast<size_t>(stored_inter / 256) * quant::kIq3SBlockBytes;

  assert(can_repack_iq2s_w13_soa(D, inter, iq2s_w13_bytes));
  assert(can_repack_iq3s_w13_soa(D, inter, iq3s_w13_bytes));
  assert(can_repack_iq3s_w2_soa(D, stored_inter, iq3s_w2_bytes));
  assert(!can_repack_iq2s_w13_soa(250, inter, iq2s_w13_bytes));
  assert(!can_repack_iq3s_w2_soa(D, 1152, iq3s_w2_bytes));  // stored_inter must be multiple of 256

  auto fill_bytes = [](std::vector<uint8_t>& buf, size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<uint32_t> bd(0u, 255u);
    buf.resize(n);
    for (size_t i = 0; i < n; ++i) buf[i] = static_cast<uint8_t>(bd(rng));
  };

  // 1. IQ2_S W13 (interleaved_gu=false and true) — 0 extra VRAM bytes, lossless roundtrip.
  for (bool interleaved : {false, true}) {
    assert(iq2s_w13_soa_expert_bytes(D, inter) == iq2s_w13_bytes);
    std::vector<uint8_t> raw, soa(iq2s_w13_bytes, 0u), back(iq2s_w13_bytes, 0u);
    fill_bytes(raw, iq2s_w13_bytes, interleaved ? 1101u : 1102u);
    assert(repack_iq2s_w13_expert_soa(raw.data(), soa.data(), D, inter, interleaved));
    assert(unrepack_iq2s_w13_expert_soa(soa.data(), back.data(), D, inter, interleaved));
    assert(std::memcmp(raw.data(), back.data(), iq2s_w13_bytes) == 0);
  }

  // 2. IQ3_S W13 (interleaved_gu=false and true) — 0 extra VRAM bytes, lossless roundtrip.
  for (bool interleaved : {false, true}) {
    assert(iq3s_4row_soa_expert_bytes(2 * inter, D) == iq3s_w13_bytes);
    std::vector<uint8_t> raw, soa(iq3s_w13_bytes, 0u), back(iq3s_w13_bytes, 0u);
    fill_bytes(raw, iq3s_w13_bytes, interleaved ? 2201u : 2202u);
    assert(repack_iq3s_w13_expert_soa(raw.data(), soa.data(), D, inter, interleaved));
    assert(unrepack_iq3s_w13_expert_soa(soa.data(), back.data(), D, inter, interleaved));
    assert(std::memcmp(raw.data(), back.data(), iq3s_w13_bytes) == 0);
  }

  // 3. IQ3_S W2 (Vellum Mix-a padded stored_inter=1280, D=2304) — 0 extra VRAM bytes, lossless.
  {
    assert(iq3s_4row_soa_expert_bytes(D, stored_inter) == iq3s_w2_bytes);
    std::vector<uint8_t> raw, soa(iq3s_w2_bytes, 0u), back(iq3s_w2_bytes, 0u);
    fill_bytes(raw, iq3s_w2_bytes, 3301u);
    assert(repack_iq3s_w2_expert_soa(raw.data(), soa.data(), D, stored_inter));
    assert(unrepack_iq3s_w2_expert_soa(soa.data(), back.data(), D, stored_inter));
    assert(std::memcmp(raw.data(), back.data(), iq3s_w2_bytes) == 0);
  }
  std::puts("[Vellum Mix-a SOA IQ2_S/IQ3_S W13+W2] zero-overhead lossless roundtrip PASS");
}

}  // namespace

int main() {
  test_eligibility_and_zero_overhead();
  test_fp16_codebook_exactness_and_sign_xor_mask();
  test_iq2xxs_w13_repack_decode_and_fdot2_parity(/*interleaved_gu=*/false);
  test_iq2xxs_w13_repack_decode_and_fdot2_parity(/*interleaved_gu=*/true);
  test_iq2s_w2_repack_decode_and_fdot2_parity(/*logical_inter=*/1024, /*stored_dn_inter=*/1024);
  test_iq2s_w2_repack_decode_and_fdot2_parity(/*logical_inter=*/1152, /*stored_dn_inter=*/1280);
  test_inkwell_v2_full_expert_dimensions();
  test_vellum_moe_soa_roundtrip_and_dimensions();
  std::puts("inkwell_moe_soa_fdot2_test: ALL PASS");
  return 0;
}
