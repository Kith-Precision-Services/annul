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

}  // namespace

int main() {
  test_header_parse_and_reject();
  test_ring_and_swar_bit_exact();
  test_quantized_x_bias_identity();
  test_wave32_3w_alignbit_exact();
  return 0;
}
