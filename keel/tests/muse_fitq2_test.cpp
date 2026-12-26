// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Pure-CPU exhaustive verification of FITQ2 (t2 / t2p5 / t3 / t3p5) wire header,
// MSB-first tail-biting ring extraction, SWAR int8x4 decode, and exact quantized-x
// SyAv bias fixup identity.

#include "kps/keel/muse_fitq2_kernels.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace kps::keel::muse_fitq2;

// Independent bit-by-bit reference matching fitq/format/header.py:symbols_to_words
// and states_from_symbols (MSB-first circular ring).
std::vector<uint32_t> pack_ring_ref(const std::vector<uint32_t>& syms, uint32_t kS) {
  const uint32_t n = static_cast<uint32_t>(syms.size());
  const uint32_t W = (n * kS + 31u) / 32u;
  std::vector<uint32_t> words(W, 0u);
  for (uint32_t t = 0u; t < n; ++t) {
    const uint32_t sym = syms[t] & ((1u << kS) - 1u);
    for (uint32_t b = 0u; b < kS; ++b) {
      const uint32_t bit = (sym >> (kS - 1u - b)) & 1u;
      const uint32_t pos = t * kS + b;
      words[pos >> 5] |= (bit << (31u - (pos & 31u)));
    }
  }
  return words;
}

uint32_t state_from_ring_ref(const std::vector<uint32_t>& syms, uint32_t t, uint32_t kS, uint32_t L) {
  const uint32_t n = static_cast<uint32_t>(syms.size());
  const uint32_t total = n * kS;
  const uint32_t end_bit = (t + 1u) * kS;
  const uint32_t start_bit = (end_bit + total - L) % total;
  uint32_t acc = 0u;
  for (uint32_t i = 0u; i < L; ++i) {
    const uint32_t pos = (start_bit + i) % total;
    const uint32_t s_idx = pos / kS;
    const uint32_t s_off = pos % kS;
    const uint32_t bit = (syms[s_idx] >> (kS - 1u - s_off)) & 1u;
    acc = (acc << 1u) | bit;
  }
  return acc;
}

void test_header_parse_and_reject() {
  Fitq2TensorHeader h{};
  std::memcpy(h.magic, "FTQ2", 4u);
  h.code_id = 2u;  // t3
  h.kS = 12u;
  h.L = 32u;
  h.flags = kFitq2FlagHasSuhHad128;
  h.rows = 32u;
  h.cols = 128u;
  h.tile_words = 24u;
  h.reserved = 0u;
  h.unit_f32 = kUnitT3;
  h.centre_f32 = kSyAvCentre;

  const size_t tiles_b = 2u * 8u * 24u * 4u;  // 1536 (already 32B aligned)
  const size_t scales_b = 32u * 4u;
  const size_t suh_b = 128u / 8u;
  std::vector<uint8_t> blob(32u + tiles_b + scales_b + suh_b, 0u);
  std::memcpy(blob.data(), &h, sizeof(h));

  Fitq2TensorHeader out_h{};
  Fitq2BlobLayout lay{};
  assert(parse_fitq2_header(blob.data(), blob.size(), out_h, lay));
  assert(lay.tiles_off == 32u && lay.tiles_bytes == tiles_b);
  assert(lay.scales_off == 32u + tiles_b && (lay.scales_off & 31u) == 0u);
  assert(lay.suh_off == lay.scales_off + scales_b && lay.suh_bytes == suh_b);
  assert(lay.total_bytes == blob.size());

  // Reject truncated blob, bad magic, mismatched kS, bad cols alignment with had128.
  assert(!parse_fitq2_header(blob.data(), blob.size() - 1u, out_h, lay));
  blob[0] = 'X';
  assert(!parse_fitq2_header(blob.data(), blob.size(), out_h, lay));
  blob[0] = 'F';
  h.kS = 10u;
  std::memcpy(blob.data(), &h, sizeof(h));
  assert(!parse_fitq2_header(blob.data(), blob.size(), out_h, lay));
  h.kS = 12u;
  h.cols = 112u;
  std::memcpy(blob.data(), &h, sizeof(h));
  assert(!parse_fitq2_header(blob.data(), blob.size(), out_h, lay));
}

void test_ring_and_swar_bit_exact() {
  uint64_t rng = 0x20261223CAFEBABEull;
  auto next_u32 = [&]() -> uint32_t {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return static_cast<uint32_t>(rng);
  };

  // Test t2 (kS=8), t2p5 (kS=10), t3 (kS=12) across 16 random tiles each (64 steps/tile = wraparound t=0,1,2,63).
  for (uint8_t cid : {uint8_t{0}, uint8_t{1}, uint8_t{2}}) {
    const uint32_t kS = expected_ks(cid);
    const uint32_t W = expected_tile_words(cid);
    for (int trial = 0; trial < 16; ++trial) {
      std::vector<uint32_t> syms(64u);
      for (uint32_t t = 0u; t < 64u; ++t) syms[t] = next_u32() & ((1u << kS) - 1u);
      auto words = pack_ring_ref(syms, kS);
      assert(words.size() == W);

      int8_t dec_i8[256];
      decode_tile_i8_host(cid, words.data(), dec_i8);
      for (uint32_t t = 0u; t < 64u; ++t) {
        const uint32_t st_ref = state_from_ring_ref(syms, t, kS, 32u);
        const uint32_t r1 = st_ref * kSyAvK[t & 3u];
        const uint32_t u_ref = (r1 & 0x87878787u) * 0x11u + r1;
        const uint32_t r = t >> 2;
        const uint32_t c0 = (t & 3u) << 2;
        for (uint32_t v = 0u; v < 4u; ++v) {
          const int32_t q_u8 = static_cast<int32_t>((u_ref >> (8u * v)) & 0xFFu);
          const int32_t got_i8 = static_cast<int32_t>(dec_i8[r * 16u + c0 + v]);
          assert(got_i8 == q_u8 - 128);
        }
      }
    }
  }

  // Test t3p5 (L=24, kS_c=6, W_c=12 + planar f_bits=2 W_f=16) across 16 random tiles.
  for (int trial = 0; trial < 16; ++trial) {
    std::vector<uint32_t> c_syms(64u);
    for (uint32_t t = 0u; t < 64u; ++t) c_syms[t] = next_u32() & 0x3Fu;
    auto wc = pack_ring_ref(c_syms, 6u);
    assert(wc.size() == 12u);

    std::vector<uint32_t> tile(28u, 0u);
    std::memcpy(tile.data(), wc.data(), 12u * sizeof(uint32_t));
    uint8_t fine_raw[64][4];
    for (uint32_t r = 0u; r < 16u; ++r) {
      uint32_t fw = 0u;
      for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t t = (r << 2) | p;
        for (uint32_t v = 0u; v < 4u; ++v) {
          const uint8_t f = static_cast<uint8_t>(next_u32() & 3u);
          fine_raw[t][v] = f;
          fw |= static_cast<uint32_t>(f) << (8u * v + 2u * p);
        }
      }
      tile[12u + r] = fw;
    }

    int8_t dec_i8[256];
    decode_tile_i8_host(3u, tile.data(), dec_i8);
    for (uint32_t t = 0u; t < 64u; ++t) {
      const uint32_t xc_ref = state_from_ring_ref(c_syms, t, 6u, 24u);
      const uint32_t A = xc_ref * kSplitK0[t & 3u];
      const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
      const uint32_t r = t >> 2;
      const uint32_t c0 = (t & 3u) << 2;
      for (uint32_t v = 0u; v < 4u; ++v) {
        const int32_t cb = static_cast<int32_t>((c >> (8u * v)) & 0xFFu);
        const int32_t q_u8 = cb + 4 * static_cast<int32_t>(fine_raw[t][v]);
        assert(q_u8 >= 0 && q_u8 <= 42);
        const int32_t got_i8 = static_cast<int32_t>(dec_i8[r * 16u + c0 + v]);
        assert(got_i8 == q_u8 - 21);
      }
    }
  }
}

void test_quantized_x_bias_identity() {
  // Verify exact algebraic identity:
  //   sum_{k=0..127} (x_d * x_q8[k]) * s_eff * (q_u8[k] - centre)
  //   == s_eff * (x_d * sum_k (x_q8[k] * w_i8[k]) + (128 - centre) * (x_d * sum_k x_q8[k]))
  uint64_t rng = 0x13579BDF2468ACE0ull;
  auto next_i = [&]() -> int32_t {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<int32_t>((rng >> 33) % 255u) - 127;
  };
  for (int trial = 0; trial < 64; ++trial) {
    const float x_d = 0.0137f * static_cast<float>(1 + (trial % 7));
    const float s_eff = 0.0209f * static_cast<float>(1 + (trial % 5));
    int8_t x_q8[128];
    int32_t qsum = 0;
    for (int k = 0; k < 128; ++k) {
      x_q8[k] = static_cast<int8_t>(next_i());
      qsum += static_cast<int32_t>(x_q8[k]);
    }
    int32_t idot = 0;
    double ref = 0.0;
    for (int k = 0; k < 128; ++k) {
      const int32_t q_u8 = static_cast<int32_t>((rng = rng * 6364136223846793005ull + 1ull, (rng >> 56) & 0xFFu));
      const int32_t w_i8 = q_u8 - 128;
      idot += static_cast<int32_t>(x_q8[k]) * w_i8;
      ref += (static_cast<double>(x_d) * static_cast<double>(x_q8[k])) *
             static_cast<double>(s_eff) * (static_cast<double>(q_u8) - static_cast<double>(kSyAvCentre));
    }
    const float got = s_eff * (x_d * static_cast<float>(idot) + kSyAvBiasI8 * (x_d * static_cast<float>(qsum)));
    const double err = std::abs(static_cast<double>(got) - ref);
    assert(err < 1e-4);
  }
}

void test_wave32_3w_alignbit_exact() {
  uint64_t rng = 0x9E3779B97F4A7C15ull;
  auto next_u32 = [&]() -> uint32_t {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return static_cast<uint32_t>(rng);
  };

  for (uint8_t cid : {uint8_t{0}, uint8_t{1}, uint8_t{2}, uint8_t{3}}) {
    const uint32_t W = expected_tile_words(cid);
    for (int trial = 0; trial < 32; ++trial) {
      std::vector<uint32_t> tile(W);
      for (uint32_t w = 0u; w < W; ++w) tile[w] = next_u32();

      int8_t ref_i8[256];
      decode_tile_i8_host(cid, tile.data(), ref_i8);

      for (uint32_t r = 0u; r < 16u; ++r) {
        uint32_t i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
        fitq2_row_window_params(cid, r, i0, i1, i2, bo0);
        const uint32_t w0 = tile[i0];
        const uint32_t w1 = tile[i1];
        const uint32_t w2 = tile[i2];
        const uint32_t wf = (cid == 3u) ? tile[12u + r] : 0u;
        uint32_t got_i8x4[4] = {0u, 0u, 0u, 0u};
        decode_row16_from_3w_host(cid, r, w0, w1, w2, wf, bo0, got_i8x4);
        for (uint32_t p = 0u; p < 4u; ++p) {
          uint32_t ref_i8x4 = 0u;
          std::memcpy(&ref_i8x4, &ref_i8[r * 16u + p * 4u], 4u);
          assert(got_i8x4[p] == ref_i8x4);
        }
      }
    }
  }

  // Verify shift-or SyAv identity ((t << 4) | t) + r1 == (r1 & 0x87878787u) * 0x11u + r1
  // (0x87878787u << 4) & 0x87878787u == 0 -> exact v_lshl_or_b32 replacement for quarter-rate v_mad_u64_u32.
  static_assert(((0x87878787u << 4u) & 0x87878787u) == 0u);
  for (int i = 0; i < 4096; ++i) {
    const uint32_t r1 = next_u32();
    const uint32_t t = r1 & 0x87878787u;
    assert((((t << 4u) | t) + r1) == (t * 0x11u + r1));
  }

  // Verify RDNA4 (gfx12) half-wave decoder (lhi==0 -> p=0,1; lhi==1 -> p=2,3) matches decode_tile_i8_host.
  auto syav_kt_host = [](uint32_t st, uint32_t kt) -> uint32_t {
    const uint32_t r1 = st * kt;
    const uint32_t t = r1 & 0x87878787u;
    return (((t << 4u) | t) + r1) ^ 0x80808080u;
  };
  auto t3p5_k0_host = [](uint32_t x_c, uint32_t wf_sh, uint32_t k0) -> uint32_t {
    const uint32_t A = x_c * k0;
    const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
    const uint32_t f = wf_sh & 0x03030303u;
    return ((c + (f << 2u)) + 0x6B6B6B6Bu) ^ 0x80808080u;
  };
  for (uint8_t cid : {uint8_t{0}, uint8_t{1}, uint8_t{2}, uint8_t{3}}) {
    const uint32_t W = expected_tile_words(cid);
    for (int trial = 0; trial < 16; ++trial) {
      std::vector<uint32_t> tile(W);
      for (uint32_t w = 0u; w < W; ++w) tile[w] = next_u32();
      int8_t ref_i8[256];
      decode_tile_i8_host(cid, tile.data(), ref_i8);
      for (uint32_t r = 0u; r < 16u; ++r) {
        uint32_t i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
        fitq2_row_window_params(cid, r, i0, i1, i2, bo0);
        const uint32_t w0 = tile[i0], w1 = tile[i1], w2 = tile[i2];
        const uint32_t wf = (cid == 3u) ? tile[12u + r] : 0u;
        for (uint32_t lhi = 0u; lhi < 2u; ++lhi) {
          const bool hi = (lhi != 0u);
          uint32_t out0 = 0u, out1 = 0u;
          if (cid == 0u) {
            const uint32_t st_a = alignbit_u32_host(w0, w1, hi ? 8u : 24u);
            const uint32_t st_b = hi ? w1 : alignbit_u32_host(w0, w1, 16u);
            out0 = syav_kt_host(st_a, hi ? 0x1CBE79B1u : 0x229C08B7u);
            out1 = syav_kt_host(st_b, hi ? 0xEF93FDEDu : 0x1721C301u);
          } else if (cid == 1u) {
            const uint32_t p_off = hi ? 20u : 0u;
            out0 = syav_kt_host(extract_3w_host(w0, w1, w2, bo0 + p_off), hi ? 0x1CBE79B1u : 0x229C08B7u);
            out1 = syav_kt_host(extract_3w_host(w0, w1, w2, bo0 + p_off + 10u), hi ? 0xEF93FDEDu : 0x1721C301u);
          } else if (cid == 2u) {
            const bool odd = (r & 1u) != 0u;
            const uint32_t st_a = alignbit_u32_host(
                hi ? w1 : w0, hi ? w2 : w1,
                hi ? (odd ? 12u : 28u) : (odd ? 4u : 20u));
            const uint32_t sb_hi = (hi || odd) ? w1 : w0;
            const uint32_t sb_lo = (hi || odd) ? w2 : w1;
            const uint32_t sb_sh = hi ? 16u : (odd ? 24u : 8u);
            const uint32_t st_b = (hi && odd) ? w2 : alignbit_u32_host(sb_hi, sb_lo, sb_sh);
            out0 = syav_kt_host(st_a, hi ? 0x1CBE79B1u : 0x229C08B7u);
            out1 = syav_kt_host(st_b, hi ? 0xEF93FDEDu : 0x1721C301u);
          } else {
            const uint32_t p_off = hi ? 12u : 0u;
            const uint32_t wf_sh = hi ? 4u : 0u;
            out0 = t3p5_k0_host(extract_3w_host(w0, w1, w2, bo0 + p_off) >> 8u, wf >> wf_sh,
                                hi ? 0x67BC822Du : 0xA4B0A0D3u);
            out1 = t3p5_k0_host(extract_3w_host(w0, w1, w2, bo0 + p_off + 6u) >> 8u, wf >> (wf_sh + 2u),
                                hi ? 0xED744423u : 0x56A38BFBu);
          }
          uint32_t ref0 = 0u, ref1 = 0u;
          std::memcpy(&ref0, &ref_i8[r * 16u + (lhi * 2u + 0u) * 4u], 4u);
          std::memcpy(&ref1, &ref_i8[r * 16u + (lhi * 2u + 1u) * 4u], 4u);
          assert(out0 == ref0);
          assert(out1 == ref1);
        }
      }
    }
  }

  // Verify fast 2-word t3p5 bit-window unpack (bo0 in {6, 14, 22, 30}, never 0):
  //   - gfx11 full 4-pack unpack4_lds matches extract_3w across all r=0..15
  //   - gfx12 half-wave unpack2_half_lds skips w2 on !hi and matches extract_3w on both halves.
  for (int trial = 0; trial < 64; ++trial) {
    uint32_t tile[28];
    for (uint32_t w = 0u; w < 28u; ++w) tile[w] = next_u32();
    for (uint32_t r = 0u; r < 16u; ++r) {
      uint32_t i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
      fitq2_row_window_params(3u, r, i0, i1, i2, bo0);
      assert(bo0 == 6u || bo0 == 14u || bo0 == 22u || bo0 == 30u);
      const uint32_t w0 = tile[i0], w1 = tile[i1], w2 = tile[i2];
      const uint32_t sh = 32u - bo0;
      const uint32_t a = alignbit_u32_host(w0, w1, sh);
      const uint32_t b = alignbit_u32_host(w1, w2, sh);
      const uint32_t x[4] = {
          a >> 8u,
          (a >> 2u) & 0x00FFFFFFu,
          alignbit_u32_host(a, b, 20u) >> 8u,
          alignbit_u32_host(a, b, 14u) >> 8u,
      };
      for (uint32_t p = 0u; p < 4u; ++p) {
        assert(x[p] == (extract_3w_host(w0, w1, w2, bo0 + p * 6u) >> 8u));
      }
      // Half-wave !hi uses only (w0, w1) and must be invariant to w2.
      const uint32_t w2_poison = ~w2;
      assert(x[0] == (extract_3w_host(w0, w1, w2_poison, bo0) >> 8u));
      assert(x[1] == (extract_3w_host(w0, w1, w2_poison, bo0 + 6u) >> 8u));
    }
  }

  // Verify v_permlanex16_b32 selector masks (0x76543210, 0xFEDCBA98) implement exact lane ^ 16
  // swap for lhi-split pair decode across all 32 lanes.
  constexpr uint32_t kSel0 = 0x76543210u;
  constexpr uint32_t kSel1 = 0xFEDCBA98u;
  uint32_t wave_vals[32];
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const uint32_t l16 = lane & 15u;
    const uint32_t lhi = lane >> 4u;
    wave_vals[lane] = (lhi << 8u) | l16;  // half 0 holds S0[l16], half 1 holds S1[l16]
  }
  for (uint32_t lane = 0u; lane < 32u; ++lane) {
    const uint32_t l16 = lane & 15u;
    const uint32_t lhi = lane >> 4u;
    const uint32_t opp_half = (lhi ^ 1u) << 4u;
    const uint32_t sel = (l16 < 8u) ? ((kSel0 >> (4u * l16)) & 0xFu)
                                    : ((kSel1 >> (4u * (l16 - 8u))) & 0xFu);
    const uint32_t peer = wave_vals[opp_half | sel];
    const uint32_t b_even = (lhi != 0u) ? peer : wave_vals[lane];
    const uint32_t b_odd  = (lhi != 0u) ? wave_vals[lane] : peer;
    assert(b_even == l16);
    assert(b_odd == (0x100u | l16));
  }
}

void test_iu4_zero_upscale_s4_exact_and_sqnr() {
  uint64_t rng = 0xD1B54A32D192ED03ull;
  auto next_u32 = [&]() -> uint32_t {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return static_cast<uint32_t>(rng);
  };
  auto perm_host = [](uint32_t hi, uint32_t lo, uint32_t sel) -> uint32_t {
    uint8_t bytes[8];
    for (int i = 0; i < 4; ++i) bytes[i] = static_cast<uint8_t>((lo >> (i * 8)) & 0xFFu);
    for (int i = 0; i < 4; ++i) bytes[4 + i] = static_cast<uint8_t>((hi >> (i * 8)) & 0xFFu);
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
      const uint32_t idx = (sel >> (i * 8)) & 0x7u;
      out |= static_cast<uint32_t>(bytes[idx]) << (i * 8);
    }
    return out;
  };
  auto unpack_s4 = [](uint32_t w8, int k) -> int32_t {
    int32_t v = static_cast<int32_t>((w8 >> (k * 4)) & 0xFu);
    return (v >= 8) ? (v - 16) : v;
  };

  // 1. Exhaustively verify t3p5 SWAR div3_pair for all 43^2 pairs and 4-byte packing.
  auto div3_pair_host = [](uint32_t x) -> uint32_t {
    const uint32_t x5 = (x << 2u) + x;
    const uint32_t x21 = (x5 << 2u) + x;
    const uint32_t x86 = (x21 << 2u) + (x << 1u);
    return ((x86 >> 8u) + 0x00090009u) & 0x000F000Fu;
  };
  for (uint32_t a = 0u; a <= 42u; ++a) {
    for (uint32_t b = 0u; b <= 42u; ++b) {
      const uint32_t got = div3_pair_host(a | (b << 16u));
      const uint32_t exp_a = ((a / 3u) + 9u) & 0xFu;
      const uint32_t exp_b = ((b / 3u) + 9u) & 0xFu;
      assert((got & 0xFFFFu) == exp_a);
      assert((got >> 16u) == exp_b);
    }
  }

  // 2. Verify sequential nibble packing & exact algebraic affine identity + SQNR across all 4 code_ids.
  for (uint8_t cid : {uint8_t{0}, uint8_t{1}, uint8_t{2}, uint8_t{3}}) {
    const uint32_t W = expected_tile_words(cid);
    const float kScaleW = (cid == 3u) ? 3.0f : 16.0f;
    const float kBiasS4 = (cid == 3u) ? 1.0f : (135.5f - kSyAvCentre);
    const float kOrigCentre = (cid == 3u) ? 21.0f : kSyAvCentre;
    double sig_pow = 0.0, err_pow = 0.0;

    for (int trial = 0; trial < 32; ++trial) {
      // Build 8 tiles (128 K-cols) for 16 output rows.
      int8_t w_i8[16][128];
      uint32_t w_s4_packed[16][16];  // 16 uint32s = 128 nibbles per row
      for (int S = 0; S < 8; ++S) {
        std::vector<uint32_t> tile(W);
        for (uint32_t w = 0u; w < W; ++w) tile[w] = next_u32();
        int8_t ref_i8[256];
        decode_tile_i8_host(cid, tile.data(), ref_i8);
        for (int r = 0; r < 16; ++r) {
          for (int c = 0; c < 16; ++c) w_i8[r][S * 16 + c] = ref_i8[r * 16 + c];
          uint32_t u[4];
          std::memcpy(u, &ref_i8[r * 16], 16u);
          for (int half = 0; half < 2; ++half) {
            uint32_t pk = 0u;
            if (cid == 3u) {
              // Recover raw u in [0..42] from ref_i8 (q_u8 = (q_i8 ^ 0x80) - 0x6B).
              auto recover_u = [](uint32_t qi8_w) -> uint32_t {
                uint32_t out = 0u;
                for (int j = 0; j < 4; ++j) {
                  const uint32_t b = ((qi8_w >> (j * 8)) & 0xFFu) ^ 0x80u;
                  const uint32_t raw = (b - 0x6Bu) & 0xFFu;
                  assert(raw <= 42u);
                  out |= raw << (j * 8);
                }
                return out;
              };
              auto u4x4 = [&](uint32_t ru) -> uint32_t {
                return div3_pair_host(ru & 0x00FF00FFu) | (div3_pair_host((ru >> 8u) & 0x00FF00FFu) << 4u);
              };
              pk = perm_host(u4x4(recover_u(u[half * 2 + 1])), u4x4(recover_u(u[half * 2 + 0])), 0x06040200u);
            } else {
              uint32_t a = (u[half * 2 + 0] >> 4u) & 0x0F0F0F0Fu; a |= (a >> 4u);
              uint32_t b = (u[half * 2 + 1] >> 4u) & 0x0F0F0F0Fu; b |= (b >> 4u);
              pk = perm_host(b, a, 0x06040200u);
            }
            w_s4_packed[r][S * 2 + half] = pk;
          }
        }
      }

      // Quantize synthetic activation x[128] to sequential s4 [-7, +7] with clip=0.90.
      float x_f[128];
      float amax = 0.0f;
      for (int k = 0; k < 128; ++k) {
        x_f[k] = (static_cast<float>(static_cast<int32_t>(next_u32() % 2001u) - 1000)) * 0.001f;
        amax = std::fmax(amax, std::fabs(x_f[k]));
      }
      const float d_x = (amax * 0.90f) / 7.0f;
      const float inv_d = 7.0f / (amax * 0.90f);
      uint8_t x_q4[64];
      int32_t qsum = 0;
      for (int k = 0; k < 128; k += 2) {
        const int32_t q0 = std::min(7, std::max(-7, static_cast<int32_t>(std::nearbyint(x_f[k] * inv_d))));
        const int32_t q1 = std::min(7, std::max(-7, static_cast<int32_t>(std::nearbyint(x_f[k + 1] * inv_d))));
        qsum += q0 + q1;
        x_q4[k >> 1] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4u));
      }
      const float x_sum = d_x * static_cast<float>(qsum);

      // Verify exact algebraic identity & measure weight-projection SQNR per row.
      for (int r = 0; r < 16; ++r) {
        int32_t idot = 0;
        double ref_s4_dot = 0.0;
        double exact_w_dot = 0.0;
        for (int k = 0; k < 128; ++k) {
          const int32_t xs4_u = (x_q4[k >> 1] >> ((k & 1) * 4)) & 0xFu;
          const int32_t xs4 = (xs4_u >= 8) ? (xs4_u - 16) : xs4_u;
          const int32_t ws4 = unpack_s4(w_s4_packed[r][k >> 3], k & 7);
          idot += xs4 * ws4;
          const double w_approx = static_cast<double>(kScaleW) * static_cast<double>(ws4) + static_cast<double>(kBiasS4);
          ref_s4_dot += (static_cast<double>(d_x) * static_cast<double>(xs4)) * w_approx;
          const int32_t w_u8 = (cid == 3u)
              ? ((static_cast<int32_t>(static_cast<uint8_t>(w_i8[r][k])) ^ 0x80) - 0x6B)
              : (static_cast<int32_t>(w_i8[r][k]) + 128);
          exact_w_dot += (static_cast<double>(d_x) * static_cast<double>(xs4)) *
                         (static_cast<double>(w_u8) - static_cast<double>(kOrigCentre));
        }
        const float got = kScaleW * d_x * static_cast<float>(idot) + kBiasS4 * x_sum;
        assert(std::abs(static_cast<double>(got) - ref_s4_dot) < 1e-3);
        sig_pow += exact_w_dot * exact_w_dot;
        const double diff = static_cast<double>(got) - exact_w_dot;
        err_pow += diff * diff;
      }
    }
    const double sqnr_db = 10.0 * std::log10(sig_pow / std::max(1e-18, err_pow));
    assert(sqnr_db >= 19.5);
  }
}

uint32_t byte_perm_host(uint32_t x, uint32_t y, uint32_t sel) noexcept {
  uint8_t src[8];
  std::memcpy(&src[0], &x, 4u);
  std::memcpy(&src[4], &y, 4u);
  uint8_t dst[4];
  for (uint32_t i = 0u; i < 4u; ++i) {
    dst[i] = src[(sel >> (4u * i)) & 7u];
  }
  uint32_t out = 0u;
  std::memcpy(&out, dst, 4u);
  return out;
}

uint32_t pack_u4x8_syav_host(uint32_t u0, uint32_t u1) noexcept {
  uint32_t a = (u0 >> 4u) & 0x0F0F0F0Fu;
  a |= (a >> 4u);
  uint32_t b = (u1 >> 4u) & 0x0F0F0F0Fu;
  b |= (b >> 4u);
  return byte_perm_host(a, b, 0x6420u);
}

uint32_t pack_u4x8_t3p5_host(uint32_t u0, uint32_t u1) noexcept {
  const uint32_t lo0 = ((u0 & 0x00FF00FFu) * 86u) >> 8u;
  const uint32_t hi0 = (((u0 >> 8u) & 0x00FF00FFu) * 86u) >> 4u;
  const uint32_t a = (lo0 & 0x000F000Fu) | (hi0 & 0x00F000F0u);
  const uint32_t lo1 = ((u1 & 0x00FF00FFu) * 86u) >> 8u;
  const uint32_t hi1 = (((u1 >> 8u) & 0x00FF00FFu) * 86u) >> 4u;
  const uint32_t b = (lo1 & 0x000F000Fu) | (hi1 & 0x00F000F0u);
  return byte_perm_host(a, b, 0x6420u);
}

void test_iu4_zero_upscale_math_and_packing() {
  uint64_t rng = 0x517CC1B727220A95ull;
  auto next_u32 = [&]() -> uint32_t {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return static_cast<uint32_t>(rng);
  };
  auto next_f32 = [&]() -> float {
    // Symmetric [-1, +1] float from top 24 bits.
    const float u = static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f);
    return 2.0f * u - 1.0f;
  };

  // 1. Exhaustively verify t3p5 exact division-by-3 reciprocal ((q * 86) >> 8) == q / 3 for all q in [0..42].
  for (uint32_t q = 0u; q <= 42u; ++q) {
    assert(((q * 86u) >> 8u) == (q / 3u));
    assert(((q * 86u) >> 8u) <= 14u);
  }

  // 2. Verify shift-OR SyAv identity ((t << 4) | t) + r1 == (r1 & 0x87878787) * 0x11 + r1.
  for (int i = 0; i < 4096; ++i) {
    const uint32_t r1 = next_u32();
    const uint32_t t = r1 & 0x87878787u;
    assert((((t << 4u) | t) + r1) == (t * 0x11u + r1));
  }

  // 3. Verify 8-nibble SWAR packers (SyAv + t3p5) bit-exact against scalar nibble extraction.
  for (int i = 0; i < 1024; ++i) {
    const uint32_t u0 = next_u32();
    const uint32_t u1 = next_u32();
    const uint32_t pk_syav = pack_u4x8_syav_host(u0, u1);
    for (uint32_t k = 0u; k < 8u; ++k) {
      const uint32_t src_b = ((k < 4u ? u0 : u1) >> (8u * (k & 3u))) & 0xFFu;
      const uint32_t got_n = (pk_syav >> (4u * k)) & 0xFu;
      assert(got_n == (src_b >> 4u));
    }

    uint32_t t0 = 0u, t1 = 0u;
    for (uint32_t k = 0u; k < 4u; ++k) {
      t0 |= (next_u32() % 43u) << (8u * k);
      t1 |= (next_u32() % 43u) << (8u * k);
    }
    const uint32_t pk_t3p5 = pack_u4x8_t3p5_host(t0, t1);
    for (uint32_t k = 0u; k < 8u; ++k) {
      const uint32_t src_b = ((k < 4u ? t0 : t1) >> (8u * (k & 3u))) & 0xFFu;
      const uint32_t got_n = (pk_t3p5 >> (4u * k)) & 0xFu;
      assert(got_n == (src_b / 3u));
    }
  }

  // 4. Verify s4 activation quantization + sequential uint16_t nibble packing + exact IU4 affine
  //    rescale + m16n8k64 fragment/swizzle layout for all 4 FITQ2 code_ids (t2, t2p5, t3, t3p5)
  //    against both exact IU4 scalar reference and FP32 FITQ2 reference.
  constexpr float kBiasSyAvIu4 = 7.5f - kSyAvCentre;  // -118.85546875f
  constexpr int32_t kM = 16;
  constexpr int32_t kN = 16;
  constexpr int32_t kK = 1024;  // 8 K_SUPER blocks
  constexpr int32_t kNSup = kK / 128;

  std::vector<float> x_f32(static_cast<size_t>(kM) * kK);
  for (float& v : x_f32) {
    // Sum of 4 uniforms -> smooth Gaussian-like distribution matching Hadamard-rotated activations.
    v = 0.5f * (next_f32() + next_f32() + next_f32() + next_f32());
  }

  // Quantize x_f32 -> x_q4[M, K/2], x_ds[M, n_ksup] matching muse_fitq2_quant_store_s4_wave32.
  std::vector<uint8_t> x_q4(static_cast<size_t>(kM) * (kK / 2), 0u);
  std::vector<float> x_d(static_cast<size_t>(kM) * kNSup, 0.0f);
  std::vector<float> x_sum(static_cast<size_t>(kM) * kNSup, 0.0f);
  const float eff_clip = 0.90f;
  for (int32_t m = 0; m < kM; ++m) {
    for (int32_t ks = 0; ks < kNSup; ++ks) {
      float amax = 0.0f;
      for (int32_t k = 0; k < 128; ++k) {
        amax = std::fmax(amax, std::fabs(x_f32[m * kK + ks * 128 + k]));
      }
      const float clipped = amax * eff_clip;
      const float d = clipped * (1.0f / 7.0f);
      const float inv_d = (clipped > 0.0f) ? (7.0f / clipped) : 0.0f;
      int32_t qsum = 0;
      for (int32_t lane = 0; lane < 32; ++lane) {
        int32_t q[4];
        for (int32_t j = 0; j < 4; ++j) {
          const float xf = x_f32[m * kK + ks * 128 + lane * 4 + j];
          int32_t qi = static_cast<int32_t>(std::nearbyint(xf * inv_d));
          if (qi > 7) qi = 7;
          if (qi < -7) qi = -7;
          q[j] = qi;
          qsum += qi;
        }
        const uint16_t pk = static_cast<uint16_t>(
            (static_cast<uint32_t>(q[0]) & 0xFu) |
            ((static_cast<uint32_t>(q[1]) & 0xFu) << 4u) |
            ((static_cast<uint32_t>(q[2]) & 0xFu) << 8u) |
            ((static_cast<uint32_t>(q[3]) & 0xFu) << 12u));
        std::memcpy(
            x_q4.data() + static_cast<size_t>(m) * (kK / 2) + static_cast<size_t>(ks) * 64u +
                static_cast<size_t>(lane) * 2u,
            &pk, 2u);
      }
      x_d[m * kNSup + ks] = d;
      x_sum[m * kNSup + ks] = d * static_cast<float>(qsum);
    }
  }

  for (uint8_t cid : {uint8_t{0}, uint8_t{1}, uint8_t{2}, uint8_t{3}}) {
    const uint32_t tw = expected_tile_words(cid);
    const uint32_t n_tiles_k = kK / 16;
    std::vector<uint32_t> tiles(static_cast<size_t>(n_tiles_k) * tw);
    for (uint32_t& w : tiles) w = next_u32();

    float s_eff[kN];
    for (int32_t n = 0; n < kN; ++n) {
      s_eff[n] = (cid == 3u ? kUnitT3P5 : kUnitT3) * (0.75f + 0.05f * static_cast<float>(n));
    }

    // Build exact FP32 reference W_f32[16][K] and exact zero-upscale IU4 reference W_iu4[16][K].
    Fitq2TensorHeader hdr{};
    std::memcpy(hdr.magic, "FTQ2", 4u);
    hdr.code_id = cid;
    hdr.kS = expected_ks(cid);
    hdr.L = expected_L(cid);
    hdr.rows = kN;
    hdr.cols = kK;
    hdr.tile_words = tw;
    hdr.unit_f32 = (cid == 3u) ? kUnitT3P5 : kUnitT3;
    hdr.centre_f32 = (cid == 3u) ? kSplitT3P5Centre : kSyAvCentre;

    std::vector<float> w_f32(static_cast<size_t>(kN) * kK, 0.0f);
    std::vector<float> w_iu4_mid(static_cast<size_t>(kN) * kK, 0.0f);
    for (uint32_t tk = 0u; tk < n_tiles_k; ++tk) {
      float dec_f[256];
      int8_t dec_i8[256];
      decode_tile_f32_host(hdr, tiles.data() + static_cast<size_t>(tk) * tw, s_eff, dec_f);
      decode_tile_i8_host(cid, tiles.data() + static_cast<size_t>(tk) * tw, dec_i8);
      for (int32_t r = 0; r < 16; ++r) {
        for (int32_t c = 0; c < 16; ++c) {
          w_f32[r * kK + tk * 16 + c] = dec_f[r * 16 + c];
          if (cid == 3u) {
            const uint32_t q_u8 = static_cast<uint32_t>(static_cast<int32_t>(dec_i8[r * 16 + c]) + 21);
            const uint32_t q_u4 = (q_u8 * 86u) >> 8u;
            w_iu4_mid[r * kK + tk * 16 + c] = s_eff[r] * (3.0f * static_cast<float>(q_u4) - 20.0f);
          } else {
            const uint32_t q_u8 = static_cast<uint32_t>(static_cast<int32_t>(dec_i8[r * 16 + c]) + 128);
            const uint32_t q_u4 = q_u8 >> 4u;
            w_iu4_mid[r * kK + tk * 16 + c] = s_eff[r] * (16.0f * static_cast<float>(q_u4) + kBiasSyAvIu4);
          }
        }
      }
    }

    // Simulate exact CUDA m16n8k64.s4.u4 kernel layout (sXq[16][4] swizzled by (mr>>1)&3,
    // sW_dec[4][16][4] decoded by tid4 phase pairs (p0,p1), affine rescale per K_SUPER=128).
    std::vector<float> y_sim(static_cast<size_t>(kM) * kN, 0.0f);
    for (int32_t ks = 0; ks < kNSup; ++ks) {
      uint32_t sXq[16][4][4];
      for (int32_t mr = 0; mr < 16; ++mr) {
        for (int32_t c4 = 0; c4 < 4; ++c4) {
          const int32_t swz_col = c4 ^ ((mr >> 1) & 3);
          std::memcpy(
              sXq[mr][swz_col],
              x_q4.data() + static_cast<size_t>(mr) * (kK / 2) + static_cast<size_t>(ks) * 64u +
                  static_cast<size_t>(c4) * 16u,
              16u);
        }
      }

      uint32_t sW_dec[4][16][4];
      for (int32_t sp = 0; sp < 4; ++sp) {
        for (int32_t r = 0; r < 16; ++r) {
          for (int32_t tid4 = 0; tid4 < 4; ++tid4) {
            const int32_t sl = (sp << 1) | (tid4 >> 1);
            const uint32_t p0 = static_cast<uint32_t>((tid4 & 1) << 1);
            const uint32_t p1 = p0 | 1u;
            const uint32_t* tile_w = tiles.data() + static_cast<size_t>(ks * 8 + sl) * tw;
            uint32_t u[2] = {0u, 0u};
            for (int32_t pi = 0; pi < 2; ++pi) {
              const uint32_t p = (pi == 0) ? p0 : p1;
              const uint32_t t = (static_cast<uint32_t>(r) << 2) | p;
              if (cid == 3u) {
                const uint32_t end_bit = (t + 1u) * 6u;
                const uint32_t start_bit = (end_bit + 384u - 24u) % 384u;
                const uint32_t xc = read_ring_u32_window_host(tile_w, 12u, 384u, start_bit) >> 8u;
                u[pi] = decode_t3p5_word_host(xc, tile_w[12u + r], p);
              } else {
                const uint32_t kS = expected_ks(cid);
                const uint32_t total_bits = 64u * kS;
                const uint32_t end_bit = (t + 1u) * kS;
                const uint32_t start_bit = (end_bit + total_bits - 32u) % total_bits;
                const uint32_t st = read_ring_u32_window_host(tile_w, tw, total_bits, start_bit);
                u[pi] = decode_syav_word_host(st, p);
              }
            }
            sW_dec[sp][r][tid4] =
                (cid == 3u) ? pack_u4x8_t3p5_host(u[0], u[1]) : pack_u4x8_syav_host(u[0], u[1]);
          }
        }
      }

      // Compute exact m16n8k64 s4 x u4 dot product across c = 0, 1 for all 16x16 outputs.
      auto dot_s4_u4_8 = [](uint32_t a, uint32_t b) -> int32_t {
        int32_t sum = 0;
        for (uint32_t e = 0u; e < 8u; ++e) {
          int32_t sa = static_cast<int32_t>((a >> (4u * e)) & 0xFu);
          if (sa >= 8) sa -= 16;  // 4-bit two's complement sign extension
          const int32_t ub = static_cast<int32_t>((b >> (4u * e)) & 0xFu);
          sum += sa * ub;
        }
        return sum;
      };

      const float step = (cid == 3u) ? 3.0f : 16.0f;
      const float bias = (cid == 3u) ? -20.0f : kBiasSyAvIu4;
      for (int32_t m = 0; m < 16; ++m) {
        const int32_t swz = (m & 7) >> 1;
        for (int32_t n = 0; n < 16; ++n) {
          int32_t iacc = 0;
          for (int32_t c = 0; c < 2; ++c) {
            const int32_t cb0 = (2 * c) ^ swz;
            const int32_t cb1 = (2 * c + 1) ^ swz;
            for (int32_t tid4 = 0; tid4 < 4; ++tid4) {
              iacc += dot_s4_u4_8(sXq[m][cb0][tid4], sW_dec[2 * c][n][tid4]);
              iacc += dot_s4_u4_8(sXq[m][cb1][tid4], sW_dec[2 * c + 1][n][tid4]);
            }
          }
          y_sim[m * kN + n] = std::fma(
              step * x_d[m * kNSup + ks],
              static_cast<float>(iacc),
              std::fma(bias, x_sum[m * kNSup + ks], y_sim[m * kN + n]));
        }
      }
    }
    for (int32_t m = 0; m < kM; ++m) {
      for (int32_t n = 0; n < kN; ++n) {
        y_sim[m * kN + n] *= s_eff[n];
      }
    }

    // Verify 1) bit-exact algebraic match with scalar IU4 reference (err < 1e-4)
    // and    2) high cosine similarity (> 0.97) against unquantized FP32 reference!
    double dot_ref_sim = 0.0;
    double norm_ref = 0.0;
    double norm_sim = 0.0;
    for (int32_t m = 0; m < kM; ++m) {
      for (int32_t n = 0; n < kN; ++n) {
        double scalar_iu4 = 0.0;
        double ref_f32 = 0.0;
        for (int32_t k = 0; k < kK; ++k) {
          const int32_t ks = k >> 7;
          const uint8_t byte = x_q4[m * (kK / 2) + (k >> 1)];
          int32_t xq = static_cast<int32_t>((k & 1) ? (byte >> 4) : (byte & 0xFu));
          if (xq >= 8) xq -= 16;
          const double xd_val = static_cast<double>(x_d[m * kNSup + ks]) * static_cast<double>(xq);
          scalar_iu4 += xd_val * static_cast<double>(w_iu4_mid[n * kK + k]);
          ref_f32 += static_cast<double>(x_f32[m * kK + k]) * static_cast<double>(w_f32[n * kK + k]);
        }
        const double alg_err = std::abs(static_cast<double>(y_sim[m * kN + n]) - scalar_iu4);
        assert(alg_err < 1e-4);
        dot_ref_sim += ref_f32 * static_cast<double>(y_sim[m * kN + n]);
        norm_ref += ref_f32 * ref_f32;
        norm_sim += static_cast<double>(y_sim[m * kN + n]) * static_cast<double>(y_sim[m * kN + n]);
      }
    }
    const double cos_sim = dot_ref_sim / (std::sqrt(norm_ref) * std::sqrt(norm_sim));
    assert(cos_sim > 0.97);
  }
}

void test_swizzle_grid_bijective() {
  const uint32_t gxs[] = {1u, 3u, 52u, 96u, 156u};
  const uint32_t gys[] = {1u, 2u, 7u, 8u, 9u, 16u, 17u, 32u};
  for (uint32_t gx : gxs) {
    for (uint32_t gy : gys) {
      std::vector<uint8_t> seen(static_cast<size_t>(gx) * static_cast<size_t>(gy), 0u);
      for (uint32_t by_in = 0u; by_in < gy; ++by_in) {
        for (uint32_t bx_in = 0u; bx_in < gx; ++bx_in) {
          uint32_t bx = bx_in;
          uint32_t by = by_in;
          if (gy > 1u) {
            const uint32_t lin = by_in * gx + bx_in;
            constexpr uint32_t kGrp = 8u;
            const uint32_t stripe_w = gx * kGrp;
            const uint32_t stripe = lin / stripe_w;
            const uint32_t rem = lin - stripe * stripe_w;
            const uint32_t m_cnt = std::min(kGrp, gy - stripe * kGrp);
            bx = rem / m_cnt;
            by = stripe * kGrp + (rem % m_cnt);
          }
          assert(bx < gx && by < gy);
          const size_t idx = static_cast<size_t>(by) * static_cast<size_t>(gx) + static_cast<size_t>(bx);
          assert(seen[idx] == 0u);
          seen[idx] = 1u;
        }
      }
      for (uint8_t v : seen) assert(v == 1u);
    }
  }
}

void test_cuda_cp_async_wait_warp_barrier() {
  // Partial-warp cp.async (lane < kTW, where kTW < 32) only synchronizes issuing lanes
  // at cp.async.wait_group; sibling lanes reading sW_raw require __syncwarp() or __syncthreads().
  const auto header =
      std::filesystem::path(__FILE__).parent_path().parent_path() / "include/kps/keel/muse_fitq2_kernels.hpp";
  std::ifstream in(header);
  assert(in.is_open());
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(in, line)) lines.push_back(std::move(line));
  auto trim = [](const std::string& s) -> std::string {
    const size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return {};
    const size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1u);
  };
  size_t checked = 0u;
  for (size_t i = 0; i < lines.size(); ++i) {
    const std::string t = trim(lines[i]);
    if (t.find("muse_fitq2_cp_async_wait<") != 0u) continue;
    size_t j = i + 1u;
    while (j < lines.size()) {
      const std::string nxt = trim(lines[j]);
      if (nxt.empty() || nxt.rfind("//", 0u) == 0u) {
        ++j;
        continue;
      }
      assert(nxt == "__syncwarp();" || nxt == "__syncthreads();");
      ++checked;
      break;
    }
  }
  assert(checked == 17u);
}

}  // namespace

int main() {
  test_header_parse_and_reject();
  test_ring_and_swar_bit_exact();
  test_quantized_x_bias_identity();
  test_wave32_3w_alignbit_exact();
  test_iu4_zero_upscale_s4_exact_and_sqnr();
  test_iu4_zero_upscale_math_and_packing();
  test_swizzle_grid_bijective();
  test_cuda_cp_async_wait_warp_barrier();
  return 0;
}
