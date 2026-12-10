// SPDX-License-Identifier: Apache-2.0
// Unit & mathematical-invariant tests for VellumHipBackend ABI and
// clean-room algorithmic E8 / 4D-odd lattice quantization & block dequantizers.

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/vellum_hip_backend.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace kps::keel;
using namespace kps::keel::quant;

void assert_bit_exact(float actual, float expected, const char* label) {
  const uint32_t a = std::bit_cast<uint32_t>(actual);
  const uint32_t b = std::bit_cast<uint32_t>(expected);
  if (a != b) {
    std::fprintf(stderr, "BIT MISMATCH [%s]: actual=%.9g (0x%08x) expected=%.9g (0x%08x)\n",
                 label, actual, a, expected, b);
    assert(a == b);
  }
}

void test_f16_bf16_conversions() {
  // Exact zero, -zero, normals, subnormals, inf, NaN.
  assert_bit_exact(f16_to_f32(0x0000u), 0.0f, "f16 +0");
  assert_bit_exact(f16_to_f32(0x8000u), -0.0f, "f16 -0");
  assert_bit_exact(f16_to_f32(0x3c00u), 1.0f, "f16 +1");
  assert_bit_exact(f16_to_f32(0xbc00u), -1.0f, "f16 -1");
  assert_bit_exact(f16_to_f32(0x3800u), 0.5f, "f16 0.5");
  assert_bit_exact(f16_to_f32(0x7bffu), 65504.0f, "f16 max");
  // Smallest positive subnormal: 2^-24 = 5.960464477539063e-8
  assert_bit_exact(f16_to_f32(0x0001u), std::ldexp(1.0f, -24), "f16 min subnormal");
  // Largest subnormal: 1023 * 2^-24
  assert_bit_exact(f16_to_f32(0x03ffu), 1023.0f * std::ldexp(1.0f, -24), "f16 max subnormal");
  // Smallest normal: 2^-14
  assert_bit_exact(f16_to_f32(0x0400u), std::ldexp(1.0f, -14), "f16 min normal");
  assert(std::isinf(f16_to_f32(0x7c00u)) && f16_to_f32(0x7c00u) > 0.0f);
  assert(std::isinf(f16_to_f32(0xfc00u)) && f16_to_f32(0xfc00u) < 0.0f);
  assert(std::isnan(f16_to_f32(0x7e00u)));

  // Round-trip every finite F16 bit pattern (all 65536 values except NaN payload canonicalization).
  for (uint32_t h = 0; h < 65536u; ++h) {
    const uint16_t h16 = static_cast<uint16_t>(h);
    const float f = f16_to_f32(h16);
    const uint16_t rt = f32_to_f16(f);
    if ((h16 & 0x7fffu) > 0x7c00u) {
      assert((rt & 0x7fffu) > 0x7c00u);  // Still NaN
    } else {
      assert(rt == h16);
    }
  }

  // BF16 round-trip across normals, zero, inf, NaN.
  assert_bit_exact(bf16_to_f32(0x3f80u), 1.0f, "bf16 1.0");
  assert_bit_exact(bf16_to_f32(0xbf80u), -1.0f, "bf16 -1.0");
  assert_bit_exact(bf16_to_f32(0x0000u), 0.0f, "bf16 +0");
  assert(f32_to_bf16(1.5f) == 0x3fc0u);
  assert(f32_to_bf16(-2.25f) == 0xc010u);
  assert(std::isnan(bf16_to_f32(f32_to_bf16(std::bit_cast<float>(0x7fc00001u)))));
}

void test_e8_iq2s_lattice_invariants() {
  const auto& grid = e8_iq2s_codebook();
  assert(grid.size() == 1024u);
  assert(validate_e8_iq2s_codebook(grid));

  std::set<uint64_t> unique_vals(grid.begin(), grid.end());
  assert(unique_vals.size() == 1024u);

  // Count k-space L2 shell cardinalities: all 611 vectors with sum(k_i^2) <= 8 must be present!
  std::map<uint32_t, size_t> shell_counts;
  for (uint64_t entry : grid) {
    uint32_t l1 = 0;
    uint32_t norm2_k = 0;
    for (uint32_t d = 0; d < 8u; ++d) {
      const uint8_t c = static_cast<uint8_t>((entry >> (8u * d)) & 0xffu);
      uint32_t k = 0;
      if (c == 8u) k = 0;
      else if (c == 25u) k = 1;
      else if (c == 43u) k = 2;
      else assert(false && "invalid IQ2_S magnitude");
      l1 += k;
      norm2_k += k * k;
    }
    assert((l1 & 1u) == 0u);  // Even E8 parity
    shell_counts[norm2_k]++;
  }

  // Exact combinatorial E8 coset shell sizes in {0,1,2}^8 with even sum(k):
  //   norm2=0: (0^8)                                    -> 1
  //   norm2=2: 2 ones                                   -> C(8,2) = 28
  //   norm2=4: 1 two (8) + 4 ones (70)                  -> 78
  //   norm2=6: (2,1,1) (168) + 6 ones (28)              -> 196
  //   norm2=8: 2 twos (28) + (2,1^4) (280) + 8 ones (1) -> 309
  //   Total for norm2 <= 8: 1 + 28 + 78 + 196 + 309 = 612
  //   Remaining from norm2=10: 1024 - 612 = 412
  assert(shell_counts[0] == 1u);
  assert(shell_counts[2] == 28u);
  assert(shell_counts[4] == 78u);
  assert(shell_counts[6] == 196u);
  assert(shell_counts[8] == 309u);
  assert(shell_counts[10] == 412u);
  assert(shell_counts.size() == 6u);

  // First entry must be all-8s (minimum packed uint64_t).
  assert(grid[0] == 0x0808080808080808ull);

  // Negative validator check: breaking E8 parity must fail validation.
  auto bad = grid;
  bad[0] = 0x0808080808080819ull;  // Single 25 -> odd parity
  assert(!validate_e8_iq2s_codebook(bad));
}

void test_e8_iq2xxs_lattice_invariants() {
  const auto& grid = gguf_iq2xxs_format_codebook();
  assert(grid.size() == 256u);
  assert(validate_e8_iq2xxs_codebook(grid));
  assert(grid[0] == 0x0808080808080808ull);

  std::set<uint64_t> unique_vals(grid.begin(), grid.end());
  assert(unique_vals.size() == 256u);

  // Verify every entry in kGgufIq2XsSigns has even bit-parity and low 7 bits equal to its index.
  for (uint32_t i = 0; i < kIq2XsSignTableSize; ++i) {
    const uint8_t s = kGgufIq2XsSigns[i];
    assert((s & 0x7fu) == i);
    uint32_t pop = 0;
    for (uint32_t b = 0; b < 8u; ++b) pop += (s >> b) & 1u;
    assert((pop & 1u) == 0u);
  }

  auto bad = grid;
  bad[0] = 0x0808080808080819ull;
  assert(!validate_e8_iq2xxs_codebook(bad));
}

void test_d4_odd_iq3s_lattice_invariants() {
  const auto& grid = d4_odd_iq3s_codebook();
  assert(grid.size() == 512u);
  assert(validate_d4_odd_iq3s_codebook(grid));

  std::set<uint32_t> unique_vals(grid.begin(), grid.end());
  assert(unique_vals.size() == 512u);

  // First entry must be (1,1,1,1).
  assert(grid[0] == 0x01010101u);

  // Every low shell up to norm^2 = 100 must be complete!
  std::map<uint32_t, size_t> shell_counts;
  for (uint32_t entry : grid) {
    uint32_t norm2 = 0;
    for (uint32_t d = 0; d < 4u; ++d) {
      const uint32_t c = (entry >> (8u * d)) & 0xffu;
      assert((c & 1u) == 1u && c <= 15u);
      norm2 += c * c;
    }
    shell_counts[norm2]++;
  }
  assert(shell_counts[4] == 1u);   // (1,1,1,1)
  assert(shell_counts[12] == 4u);  // perm(3,1,1,1)
  assert(shell_counts[20] == 6u);  // perm(3,3,1,1)
  assert(shell_counts[28] == 8u);  // perm(5,1,1,1) + perm(3,3,3,1)

  // Negative validator check: even coordinate must fail.
  auto bad = grid;
  bad[0] = 0x01010102u;
  assert(!validate_d4_odd_iq3s_codebook(bad));
}

void test_q8_0_iq2_s_iq3_s_dequant_bit_exact() {
  // 1. Q8_0 bit-exact test.
  {
    std::array<uint8_t, kQ8_0BlockBytes> blk{};
    store_le16(blk.data(), f32_to_f16(0.125f));
    for (int i = 0; i < 32; ++i) {
      blk[2 + static_cast<size_t>(i)] = static_cast<uint8_t>(static_cast<int8_t>(i - 16));
    }
    std::array<float, kQ8_0BlockElems> out{};
    dequant_q8_0_block(blk.data(), out.data());
    for (int i = 0; i < 32; ++i) {
      assert_bit_exact(out[static_cast<size_t>(i)], 0.125f * static_cast<float>(i - 16), "q8_0");
    }

    // Round-trip quantize -> dequantize on exact multiples of 1/127.
    std::array<float, kQ8_0BlockElems> src{};
    for (int i = 0; i < 32; ++i) src[static_cast<size_t>(i)] = static_cast<float>(i - 15) * 0.5f;
    std::array<uint8_t, kQ8_0BlockBytes> qblk{};
    quantize_q8_0_block(src.data(), qblk.data());
    std::array<float, kQ8_0BlockElems> rt{};
    dequant_q8_0_block(qblk.data(), rt.data());
    for (size_t i = 0; i < 32; ++i) {
      assert(std::fabs(rt[i] - src[i]) < 0.08f);
    }
  }

  // 2. IQ2_S bit-exact test (verifying all 8 sub-blocks, 4 groups, qh high bits, signs, scales).
  {
    const auto& cb = e8_iq2s_codebook();
    std::array<uint8_t, kIq2SBlockBytes> blk{};
    const uint16_t d_bits = f32_to_f16(0.375f);
    store_le16(blk.data(), d_bits);
    for (size_t i = 0; i < 32; ++i) {
      blk[2 + i] = static_cast<uint8_t>((i * 37u + 11u) & 0xffu);
      blk[34 + i] = static_cast<uint8_t>((i * 53u + 7u) & 0xffu);
    }
    for (size_t ib = 0; ib < 8; ++ib) {
      blk[66 + ib] = static_cast<uint8_t>((ib * 29u + 3u) & 0xffu);
      blk[74 + ib] = static_cast<uint8_t>(((ib + 1u) & 0xfu) | (((15u - ib) & 0xfu) << 4u));
    }

    std::array<float, kIq2SBlockElems> out{};
    dequant_iq2_s_block(blk.data(), out.data(), cb);

    // Independent mathematical reference check (0-ULP).
    const float d = f16_to_f32(d_bits);
    for (uint32_t ib = 0; ib < 8u; ++ib) {
      const uint8_t sc = blk[74 + ib];
      const uint32_t qh_b = blk[66 + ib];
      for (uint32_t l = 0; l < 4u; ++l) {
        const float db = d * (0.5f + static_cast<float>((l < 2u) ? (sc & 0xfu) : (sc >> 4u))) * 0.25f;
        const uint32_t idx = blk[2 + ib * 4u + l] | ((qh_b << (8u - 2u * l)) & 0x300u);
        assert(idx < 1024u);
        const uint64_t g = cb[idx];
        const uint8_t sg = blk[34 + ib * 4u + l];
        for (uint32_t j = 0; j < 8u; ++j) {
          const float mag = static_cast<float>((g >> (8u * j)) & 0xffu);
          const float expected = (((sg >> j) & 1u) ? -db : db) * mag;
          assert_bit_exact(out[(ib * 4u + l) * 8u + j], expected, "iq2_s");
        }
      }
    }

    // Row helper rejects misaligned n.
    assert(!dequant_iq2_s_row(blk.data(), out.data(), 128));
    assert(dequant_iq2_s_row(blk.data(), out.data(), 256));
  }

  // 3. IQ3_S bit-exact test (verifying all 64 quads, 9-bit indices, signs, scales).
  {
    const auto& cb = d4_odd_iq3s_codebook();
    std::array<uint8_t, kIq3SBlockBytes> blk{};
    const uint16_t d_bits = f32_to_f16(0.25f);
    store_le16(blk.data(), d_bits);
    for (size_t i = 0; i < 64; ++i) {
      blk[2 + i] = static_cast<uint8_t>((i * 19u + 5u) & 0xffu);
    }
    for (size_t ib = 0; ib < 8; ++ib) {
      blk[66 + ib] = static_cast<uint8_t>((ib * 41u + 13u) & 0xffu);
    }
    for (size_t i = 0; i < 32; ++i) {
      blk[74 + i] = static_cast<uint8_t>((i * 71u + 17u) & 0xffu);
    }
    for (size_t i = 0; i < 4; ++i) {
      blk[106 + i] = static_cast<uint8_t>(((i * 3u) & 0xfu) | (((14u - i) & 0xfu) << 4u));
    }

    std::array<float, kIq3SBlockElems> out{};
    dequant_iq3_s_block(blk.data(), out.data(), cb);

    const float d = f16_to_f32(d_bits);
    for (uint32_t ib = 0; ib < 8u; ++ib) {
      const uint8_t sb = blk[106 + (ib >> 1u)];
      const uint32_t nib = (ib & 1u) ? (sb >> 4u) : (sb & 0xfu);
      const float db = d * static_cast<float>(1u + 2u * nib);
      const uint32_t qh_b = blk[66 + ib];
      for (uint32_t l = 0; l < 4u; ++l) {
        const uint32_t idx1 = blk[2 + ib * 8u + 2u * l] | ((qh_b << (8u - 2u * l)) & 0x100u);
        const uint32_t idx2 = blk[2 + ib * 8u + 2u * l + 1u] | ((qh_b << (7u - 2u * l)) & 0x100u);
        assert(idx1 < 512u && idx2 < 512u);
        const uint32_t g1 = cb[idx1];
        const uint32_t g2 = cb[idx2];
        const uint8_t sg = blk[74 + ib * 4u + l];
        for (uint32_t j = 0; j < 4u; ++j) {
          const float m1 = static_cast<float>((g1 >> (8u * j)) & 0xffu);
          const float m2 = static_cast<float>((g2 >> (8u * j)) & 0xffu);
          assert_bit_exact(out[(ib * 4u + l) * 8u + j],
                           (((sg >> j) & 1u) ? -db : db) * m1, "iq3_s lo");
          assert_bit_exact(out[(ib * 4u + l) * 8u + j + 4u],
                           (((sg >> (j + 4u)) & 1u) ? -db : db) * m2, "iq3_s hi");
        }
      }
    }

    assert(!dequant_iq3_s_row(blk.data(), out.data(), 128));
    assert(dequant_iq3_s_row(blk.data(), out.data(), 256));
  }

  // 4. IQ2_XXS bit-exact dequantization & dot-product test (vs ggml_vec_dot_iq2_xxs_q8_K_generic).
  {
    const auto& cb = gguf_iq2xxs_format_codebook();
    std::array<uint8_t, 2 * kIq2XxsBlockBytes> blocks{};
    std::array<Q8KBlock, 2> q8k{};
    std::array<float, 2 * kIq2XxsBlockElems> yf32{};

    for (size_t b = 0; b < 2; ++b) {
      uint8_t* blk = blocks.data() + b * kIq2XxsBlockBytes;
      const uint16_t d_bits = f32_to_f16(b == 0 ? 0.3125f : -0.1875f);
      store_le16(blk, d_bits);
      for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
        uint8_t* sub = blk + 2u + ib32 * 8u;
        for (uint32_t l = 0; l < 4u; ++l) {
          sub[l] = static_cast<uint8_t>((b * 97u + ib32 * 29u + l * 43u + 7u) & 0xffu);
        }
        const uint32_t s0 = (b * 13u + ib32 * 17u + 1u) & 127u;
        const uint32_t s1 = (b * 31u + ib32 * 23u + 3u) & 127u;
        const uint32_t s2 = (b * 47u + ib32 * 37u + 5u) & 127u;
        const uint32_t s3 = (b * 61u + ib32 * 41u + 9u) & 127u;
        const uint32_t sc = (b * 5u + ib32 * 3u + 2u) & 15u;
        const uint32_t aux32_1 = s0 | (s1 << 7u) | (s2 << 14u) | (s3 << 21u) | (sc << 28u);
        store_le32(sub + 4u, aux32_1);
      }

      q8k[b].d = (b == 0) ? 0.25f : 0.125f;
      for (size_t i = 0; i < kIq2XxsBlockElems; ++i) {
        const int8_t qv = static_cast<int8_t>(static_cast<int>((i * 19u + b * 41u) % 201u) - 100);
        q8k[b].qs[i] = qv;
        yf32[b * kIq2XxsBlockElems + i] = q8k[b].d * static_cast<float>(qv);
      }
    }

    std::array<float, 2 * kIq2XxsBlockElems> out{};
    assert(!dequant_iq2_xxs_row(blocks.data(), out.data(), 128));
    assert(dequant_iq2_xxs_row(blocks.data(), out.data(), 2 * kIq2XxsBlockElems));

    // Independent mathematical check matching ggml dequantize_row_iq2_xxs & ggml_vec_dot_iq2_xxs_q8_K_generic.
    float expected_q8k_sumf = 0.0f;
    double expected_f32_dot = 0.0;
    for (size_t b = 0; b < 2; ++b) {
      const uint8_t* blk = blocks.data() + b * kIq2XxsBlockBytes;
      const float dx = f16_to_f32(load_le16(blk));
      int32_t bsum = 0;
      for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
        const uint8_t* sub = blk + 2u + ib32 * 8u;
        const uint32_t aux1 = load_le32(sub + 4u);
        const uint32_t sc = aux1 >> 28u;
        const float db = dx * (0.5f + static_cast<float>(sc)) * 0.25f;
        const uint32_t ls = 2u * sc + 1u;
        int32_t sumi = 0;
        for (uint32_t l = 0; l < 4u; ++l) {
          const uint64_t g = cb[sub[l]];
          const uint8_t sg = kGgufIq2XsSigns[(aux1 >> (7u * l)) & 127u];
          for (uint32_t j = 0; j < 8u; ++j) {
            const uint8_t mag = static_cast<uint8_t>((g >> (8u * j)) & 0xffu);
            const int sign_i = (sg & kGgufIq2XsMask[j]) ? -1 : 1;
            const float expected_w = db * static_cast<float>(mag) * static_cast<float>(sign_i);
            const size_t elem_idx = b * kIq2XxsBlockElems + (ib32 * 4u + l) * 8u + j;
            assert_bit_exact(out[elem_idx], expected_w, "iq2_xxs");
            sumi += static_cast<int32_t>(mag) * static_cast<int32_t>(q8k[b].qs[(ib32 * 4u + l) * 8u + j]) * sign_i;
            expected_f32_dot += static_cast<double>(expected_w) * static_cast<double>(yf32[elem_idx]);
          }
        }
        bsum += sumi * static_cast<int32_t>(ls);
      }
      expected_q8k_sumf += (dx * q8k[b].d) * static_cast<float>(bsum);
    }
    const float expected_q8k_dot = 0.125f * expected_q8k_sumf;

    float actual_q8k_dot = 0.0f;
    assert(!vec_dot_iq2_xxs_q8_k(blocks.data(), q8k.data(), 128, actual_q8k_dot));
    assert(vec_dot_iq2_xxs_q8_k(blocks.data(), q8k.data(), 2 * kIq2XxsBlockElems, actual_q8k_dot));
    assert_bit_exact(actual_q8k_dot, expected_q8k_dot, "iq2_xxs_q8k_dot");

    float actual_f32_dot = 0.0f;
    assert(vec_dot_iq2_xxs_f32(blocks.data(), yf32.data(), 2 * kIq2XxsBlockElems, actual_f32_dot));
    assert_bit_exact(actual_f32_dot, static_cast<float>(expected_f32_dot), "iq2_xxs_f32_dot");
    // Q8_K integer path and FP32 dequant path must agree closely (within FP32 rounding).
    assert(std::fabs(actual_q8k_dot - actual_f32_dot) < 1e-3f);
  }
}

void test_vellum_hip_backend_abi_contracts() {
  // Architecture & Mix-a padded-down contract checks.
  VellumArchConfig arch{};
  assert(arch.valid());
  assert(quant_block_elements(VellumQuantFormat::IQ2_XXS) == 256u);
  assert(quant_block_bytes(VellumQuantFormat::IQ2_XXS) == 66u);
  assert(is_iq_expert_format(VellumQuantFormat::IQ2_XXS));

  // Non-looped ragged Inkwell (inkling2) config check.
  VellumArchConfig ink{};
  ink.is_looped = false;
  ink.n_phys_layers = 48;
  ink.n_visits = 48;
  ink.hidden = 4608;
  ink.inter = 2304;
  ink.stored_down_inter = 2304;
  ink.n_experts = 256;
  ink.has_ragged_experts = true;
  for (int32_t l = 0; l < 48; ++l) {
    ink.layer_n_experts[static_cast<size_t>(l)] = 183 + (l % 74);
  }
  ink.n_q_heads = 48;
  ink.n_kv_heads = 8;
  assert(ink.valid());
  assert(ink.experts_for_layer(0) == 183);
  assert(ink.experts_for_layer(47) == 183 + (47 % 74));

  VellumMixADownContract mixa{};
  assert(mixa.matches_down_tensor(
      VellumQuantFormat::IQ3_S, VellumQuantFormat::IQ2_S,
      1280u, 2304u, 128u, 2304u * 5u * 82u));
  assert(mixa.matches_down_tensor(
      VellumQuantFormat::IQ2_S, VellumQuantFormat::IQ3_S,
      1280u, 2304u, 128u, 2304u * 5u * 110u));
  assert(!mixa.matches_down_tensor(
      VellumQuantFormat::IQ2_S, VellumQuantFormat::IQ2_S,
      1152u, 2304u, 128u, 2304u * 5u * 82u));
  assert(!mixa.matches_down_tensor(
      VellumQuantFormat::Q8_0, VellumQuantFormat::IQ2_S,
      1280u, 2304u, 128u, 2304u * 5u * 82u));

  // Multi-owner mixed frame validation: 3 decode owners (L=3) + 2 prefill owners (2x1024).
  const std::array<int32_t, 3> dec_toks{11, 22, 33};
  const std::vector<int32_t> pf_toks(1024, 42);
  VellumMixedFrame mixed{};
  mixed.decode_owners = 3;
  mixed.prefill_owners = 2;
  mixed.decode[0] = VellumDecodeSpan{2, 44032, 3, dec_toks, true};
  mixed.decode[1] = VellumDecodeSpan{0, 55000, 3, dec_toks, true};
  mixed.decode[2] = VellumDecodeSpan{5, 33046, 3, dec_toks, true};
  mixed.prefill[0] = VellumPrefillSpan{1, 0, 1024, pf_toks, false};
  mixed.prefill[1] = VellumPrefillSpan{3, 2048, 1024, pf_toks, true};
  assert(mixed.validate(8));
  assert(mixed.total_decode_rows() == 9);
  assert(mixed.total_prefill_rows() == 2048);
  assert(mixed.total_logit_rows() == 10);

  // Duplicate slot across decode & prefill must fail.
  auto dup_slot = mixed;
  dup_slot.prefill[1].slot = 2;
  assert(!dup_slot.validate(8));

  // Mixed prefill exceeding 2048 rows when decode_owners > 0 must fail.
  const std::vector<int32_t> pf_big(2048, 7);
  auto over_mixed = mixed;
  over_mixed.prefill[0] = VellumPrefillSpan{1, 0, 2048, pf_big, false};
  assert(!over_mixed.validate(8));

  // Pure multi-prefill up to 4x2048 = 8192 rows must pass!
  VellumMixedFrame pure_pf{};
  pure_pf.decode_owners = 0;
  pure_pf.prefill_owners = 4;
  for (int32_t i = 0; i < 4; ++i) {
    pure_pf.prefill[static_cast<size_t>(i)] =
        VellumPrefillSpan{i, i * 1024, 2048, pf_big, i == 3};
  }
  assert(pure_pf.validate(8));
  assert(pure_pf.total_prefill_rows() == 8192);
  assert(pure_pf.total_logit_rows() == 1);

  // Batched DSpark request validation (K=4 unsorted slots, heterogeneous contexts).
  VellumDSparkBatchRequest ds{};
  ds.count = 4;
  ds.owners[0] = VellumDSparkOwnerRequest{3, 101, 55000, 2, {true, 0.0f, 512, {}}};
  ds.owners[1] = VellumDSparkOwnerRequest{1, 202, 44032, 2, {false, 0.85f, 512, {0.25, 0.75}}};
  ds.owners[2] = VellumDSparkOwnerRequest{0, 303, 33046, 3, {true, 0.0f, 512, {}}};
  ds.owners[3] = VellumDSparkOwnerRequest{2, 404, 27, 2, {true, 0.0f, 512, {}}};
  assert(ds.validate(4));
  // Duplicate slot in DSpark batch must fail.
  auto bad_ds = ds;
  bad_ds.owners[3].slot = 1;
  assert(!bad_ds.validate(4));
  // Non-greedy with temperature <= 0 must fail.
  auto bad_temp = ds;
  bad_temp.owners[1].draw.temperature = 0.0f;
  assert(!bad_temp.validate(4));
}

}  // namespace

int main() {
  test_f16_bf16_conversions();
  test_e8_iq2s_lattice_invariants();
  test_e8_iq2xxs_lattice_invariants();
  test_d4_odd_iq3s_lattice_invariants();
  test_q8_0_iq2_s_iq3_s_dequant_bit_exact();
  test_vellum_hip_backend_abi_contracts();
  std::puts("e8_lattice_quant_test: ALL PASS");
  return 0;
}
