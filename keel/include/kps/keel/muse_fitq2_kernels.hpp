// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Native FITQ2 (t2 / t2p5 / t3 / t3p5) Zero-LDS IU8 WMMA & dot4 Kernels.
//
// Implements FITQ 1.0/2.0 trellis decode directly into signed int8x4 registers for
// hardware IU8 WMMA (AMD RDNA3.5 gfx1151, RDNA4 gfx1201, NVIDIA sm_86+/sm_120) and
// dot4_i8 GEMV (M == 1), with:
//   - 0 bytes codebook LDS (pure 32-bit ALU decode: 3 ops/4w for t2/t2p5/t3, 5 ops/4w for t3p5)
//   - 0 unrot_y kernel & 0 y_rot_f32 scratch (1-sided had128 input rotation only)
//   - 0 extra quantization error (weights are exact integer bytes in [0..255] / [0..42])
//   - Direct row-major 16x16 tiles (step t = 4*row + col/4) -> zero LDS weight transpose
//   - Exact int32 accumulation over all 8 tiles (128 K-cols) per float rescale

#pragma once

#include "kps/keel/muse_exl3_kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace kps::keel::muse_fitq2 {

enum class Fitq2CodeId : uint8_t {
  T2 = 0,
  T2P5 = 1,
  T3 = 2,
  T3P5 = 3,
  T1P5 = 4,
  T5P5 = 5,
};

struct Fitq2TensorHeader {
  char magic[4];         // "FTQ2"
  uint8_t code_id;       // 0=t2, 1=t2p5, 2=t3, 3=t3p5, 4=t1p5, 5=t5p5
  uint8_t kS;            // 8, 10, 12, 14, 6, 22
  uint8_t L;             // 32, 32, 32, 24, 24, 24
  uint8_t flags;         // bit 0: has_suh_had128
  uint32_t rows;         // output dim N (multiple of 16)
  uint32_t cols;         // input dim K (multiple of 16; multiple of 128 when has_suh_had128)
  uint32_t tile_words;   // uint32 words per 16x16 tile: 16 (t2), 20 (t2p5), 24 (t3), 28 (t3p5), 12 (t1p5), 44 (t5p5)
  uint32_t reserved;     // 0
  float unit_f32;        // canonical FITQ unit
  float centre_f32;      // canonical FITQ centre (32347/256 for SyAv, 21.0 for t3p5, 15.0 for t1p5, 45.0 for t5p5)
};
static_assert(sizeof(Fitq2TensorHeader) == 32u, "Fitq2TensorHeader must be 32 bytes");

constexpr uint8_t kFitq2FlagHasSuhHad128 = 1u;

// Canonical FITQ 1.0 constants (SyAv K_T2 for t2/t2p5/t3; Q2 split-trellis K0 for t3p5/t1p5/t5p5).
constexpr uint32_t kSyAvK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constexpr uint32_t kSplitK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr float kSyAvCentre = 32347.0f / 256.0f;           // 126.35546875f
constexpr float kSyAvBiasI8 = 128.0f - kSyAvCentre;        // +1.64453125f
constexpr float kSplitT3P5Centre = 21.0f;
constexpr float kSplitT1P5Centre = 15.0f;
constexpr float kSplitT5P5Centre = 45.0f;
constexpr float kUnitT2P5 = 0.020539404824376106f;         // 0x3CA84241
constexpr float kUnitT3 = 0.02089974470436573f;            // 0x3CAB35F1
constexpr float kUnitT3P5 = 0.14546477794647217f;          // 0x3E14F4B8
constexpr float kUnitT1P5 = 0.147f;
constexpr float kUnitT5P5 = 0.074f;

inline constexpr uint32_t expected_tile_words(uint8_t code_id) noexcept {
  switch (code_id) {
    case 0: return 16u;  // t2:   64 * 8 / 32
    case 1: return 20u;  // t2p5: 64 * 10 / 32
    case 2: return 24u;  // t3:   64 * 12 / 32
    case 3: return 28u;  // t3p5: 12 coarse + 16 fine
    case 4: return 12u;  // t1p5: 12 coarse + 0 fine
    case 5: return 44u;  // t5p5: 12 coarse + 32 fine
    default: return 0u;
  }
}

inline constexpr uint8_t expected_ks(uint8_t code_id) noexcept {
  switch (code_id) {
    case 0: return 8u;
    case 1: return 10u;
    case 2: return 12u;
    case 3: return 14u;
    case 4: return 6u;
    case 5: return 22u;
    default: return 0u;
  }
}

inline constexpr uint8_t expected_L(uint8_t code_id) noexcept {
  return (code_id == 3u || code_id == 4u || code_id == 5u) ? 24u : 32u;
}

struct Fitq2BlobLayout {
  size_t tiles_off = 32u;
  size_t tiles_bytes = 0u;
  size_t scales_off = 0u;
  size_t scales_bytes = 0u;
  size_t suh_off = 0u;
  size_t suh_bytes = 0u;
  size_t total_bytes = 0u;
};

inline bool parse_fitq2_header(
    const uint8_t* data,
    size_t nbytes,
    Fitq2TensorHeader& hdr,
    Fitq2BlobLayout& lay) noexcept {
  if (data == nullptr || nbytes < sizeof(Fitq2TensorHeader)) return false;
  std::memcpy(&hdr, data, sizeof(Fitq2TensorHeader));
  if (hdr.magic[0] != 'F' || hdr.magic[1] != 'T' || hdr.magic[2] != 'Q' || hdr.magic[3] != '2') {
    return false;
  }
  if (hdr.code_id > 5u) return false;
  if (hdr.kS != expected_ks(hdr.code_id) || hdr.L != expected_L(hdr.code_id)) return false;
  if (hdr.tile_words != expected_tile_words(hdr.code_id)) return false;
  if (hdr.rows == 0u || hdr.cols == 0u || (hdr.rows & 15u) != 0u || (hdr.cols & 15u) != 0u) {
    return false;
  }
  if ((hdr.flags & kFitq2FlagHasSuhHad128) != 0u && (hdr.cols & 127u) != 0u) return false;

  const size_t tr = static_cast<size_t>(hdr.rows >> 4);
  const size_t tc = static_cast<size_t>(hdr.cols >> 4);
  lay.tiles_off = sizeof(Fitq2TensorHeader);
  lay.tiles_bytes = tr * tc * static_cast<size_t>(hdr.tile_words) * sizeof(uint32_t);
  lay.scales_off = (lay.tiles_off + lay.tiles_bytes + 31u) & ~size_t{31u};
  lay.scales_bytes = static_cast<size_t>(hdr.rows) * sizeof(float);
  lay.suh_off = lay.scales_off + lay.scales_bytes;
  lay.suh_bytes = ((hdr.flags & kFitq2FlagHasSuhHad128) != 0u) ? (static_cast<size_t>(hdr.cols) >> 3) : 0u;
  lay.total_bytes = lay.suh_off + lay.suh_bytes;
  return nbytes >= lay.total_bytes;
}

// Pure-CPU bit-exact reference decoders (exact mirror of fitq/format/header.py & pmvit.py).
inline uint32_t read_ring_u32_window_host(
    const uint32_t* words,
    uint32_t W,
    uint32_t total_bits,
    uint32_t start_bit) noexcept {
  const uint32_t w0 = start_bit >> 5;
  const uint32_t bo = start_bit & 31u;
  if (bo == 0u) return words[w0];
  const uint32_t w1 = (w0 + 1u == W) ? 0u : (w0 + 1u);
  (void)total_bits;
  return (words[w0] << bo) | (words[w1] >> (32u - bo));
}

inline uint32_t decode_syav_word_host(uint32_t state, uint32_t phase) noexcept {
  const uint32_t r1 = state * kSyAvK[phase & 3u];
  return (r1 & 0x87878787u) * 0x11u + r1;
}

inline uint32_t decode_t1p5_word_host(uint32_t x_c24, uint32_t phase) noexcept {
  const uint32_t A = x_c24 * kSplitK0[phase & 3u];
  return (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
}

inline uint32_t decode_t3p5_word_host(uint32_t x_c24, uint32_t fine_w, uint32_t phase) noexcept {
  const uint32_t c = decode_t1p5_word_host(x_c24, phase);
  const uint32_t f = (fine_w >> (2u * (phase & 3u))) & 0x03030303u;
  return c + (f << 2u);
}

inline uint32_t decode_t5p5_word_host(uint32_t x_c24, uint32_t fine_w, uint32_t phase) noexcept {
  const uint32_t c = decode_t1p5_word_host(x_c24, phase);
  const uint32_t f = (fine_w >> ((phase & 1u) << 2u)) & 0x0F0F0F0Fu;
  return c + (f << 2u);
}

// Decode a single 16x16 FITQ2 tile into row-major signed int8_t[16][16]
// (q_u8 - 128 for SyAv; q_u8 - 21 for t3p5; q_u8 - 15 for t1p5; q_u8 - 45 for t5p5).
inline void decode_tile_i8_host(
    uint8_t code_id,
    const uint32_t* tile_words,
    int8_t out_16x16[256]) noexcept {
  if (code_id == 3u || code_id == 4u || code_id == 5u) {
    const uint32_t* wc = tile_words;
    const uint32_t* wf = (code_id == 3u || code_id == 5u) ? (tile_words + 12u) : nullptr;
    for (uint32_t r = 0u; r < 16u; ++r) {
      const uint32_t fw3 = (code_id == 3u) ? wf[r] : 0u;
      for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t t = (r << 2) | p;
        const uint32_t end_bit = (t + 1u) * 6u;
        const uint32_t start_bit = (end_bit + 384u - 24u) % 384u;
        const uint32_t x_c = read_ring_u32_window_host(wc, 12u, 384u, start_bit) >> 8u;
        uint32_t i8x4 = 0u;
        if (code_id == 3u) {
          i8x4 = (decode_t3p5_word_host(x_c, fw3, p) + 0x6B6B6B6Bu) ^ 0x80808080u;
        } else if (code_id == 5u) {
          const uint32_t fw5 = wf[(r << 1u) + (p >> 1u)];
          i8x4 = (decode_t5p5_word_host(x_c, fw5, p) + 0x53535353u) ^ 0x80808080u;
        } else {
          i8x4 = (decode_t1p5_word_host(x_c, p) + 0x71717171u) ^ 0x80808080u;
        }
        std::memcpy(&out_16x16[r * 16u + p * 4u], &i8x4, 4u);
      }
    }
  } else {
    const uint32_t kS = expected_ks(code_id);
    const uint32_t W = expected_tile_words(code_id);
    const uint32_t total_bits = 64u * kS;
    for (uint32_t r = 0u; r < 16u; ++r) {
      for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t t = (r << 2) | p;
        const uint32_t end_bit = (t + 1u) * kS;
        const uint32_t start_bit = (end_bit + total_bits - 32u) % total_bits;
        const uint32_t s_t = read_ring_u32_window_host(tile_words, W, total_bits, start_bit);
        const uint32_t u = decode_syav_word_host(s_t, p);
        const uint32_t i8x4 = u ^ 0x80808080u;
        std::memcpy(&out_16x16[r * 16u + p * 4u], &i8x4, 4u);
      }
    }
  }
}

// Decode a single 16x16 FITQ2 tile into exact FP32 weights in rotated basis (before had128 inverse).
inline void decode_tile_f32_host(
    const Fitq2TensorHeader& hdr,
    const uint32_t* tile_words,
    const float* s_eff_row16,
    float out_16x16[256]) noexcept {
  int8_t qi8[256];
  decode_tile_i8_host(hdr.code_id, tile_words, qi8);
  const float bias =
      (hdr.code_id == 3u || hdr.code_id == 4u || hdr.code_id == 5u) ? 0.0f : (128.0f - hdr.centre_f32);
  for (uint32_t r = 0u; r < 16u; ++r) {
    const float sr = s_eff_row16[r];
    for (uint32_t c = 0u; c < 16u; ++c) {
      out_16x16[r * 16u + c] = sr * (static_cast<float>(qi8[r * 16u + c]) + bias);
    }
  }
}

// Precompute the <= 3 consecutive ring word indices (i0, i1, i2) and bit offset bo0
// covering all 4 FITQ steps (p = 0..3) of row r in a 16x16 tile.
inline constexpr void fitq2_row_window_params(
    uint8_t code_id,
    uint32_t r,
    uint32_t& i0,
    uint32_t& i1,
    uint32_t& i2,
    uint32_t& bo0) noexcept {
  if (code_id == 3u || code_id == 4u || code_id == 5u) {
    // t3p5 / t1p5 / t5p5 coarse ring: L=24, kS_c=6, W_c=12, total_bits=384.
    const uint32_t sb0 = (24u * r + 366u) % 384u;
    i0 = sb0 >> 5;
    i1 = (i0 + 1u == 12u) ? 0u : (i0 + 1u);
    i2 = (i1 + 1u == 12u) ? 0u : (i1 + 1u);
    bo0 = sb0 & 31u;
  } else {
    const uint32_t kS = expected_ks(code_id);
    const uint32_t W = expected_tile_words(code_id);
    const uint32_t total_bits = 64u * kS;
    const uint32_t sb0 = (4u * r * kS + kS + total_bits - 32u) % total_bits;
    i0 = sb0 >> 5;
    i1 = (i0 + 1u == W) ? 0u : (i0 + 1u);
    i2 = (i1 + 1u == W) ? 0u : (i1 + 1u);
    bo0 = sb0 & 31u;
  }
}

// Exact host mirror of AMDGPU v_alignbit_b32(hi, lo, shift).
inline constexpr uint32_t alignbit_u32_host(uint32_t hi, uint32_t lo, uint32_t shift) noexcept {
  const uint32_t s = shift & 31u;
  if (s == 0u) return lo;
  return (hi << (32u - s)) | (lo >> s);
}

inline constexpr uint32_t extract_3w_host(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t off) noexcept {
  const uint32_t hi = (off >= 32u) ? ((off >= 64u) ? w2 : w1) : w0;
  const uint32_t lo = (off >= 32u) ? w2 : w1;
  const uint32_t bo = off & 31u;
  return (bo == 0u) ? hi : alignbit_u32_host(hi, lo, 32u - bo);
}

// Exact host mirror of Wave32 register-shuffle + v_alignbit_b32 row decoder.
inline void decode_row16_from_3w_host(
    uint8_t code_id,
    uint32_t r,
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t wf,
    uint32_t bo0,
    uint32_t out_i8x4[4]) noexcept {
  if (code_id == 0u) {
    const uint32_t st[4] = {
        alignbit_u32_host(w0, w1, 24u),
        alignbit_u32_host(w0, w1, 16u),
        alignbit_u32_host(w0, w1, 8u),
        w1,
    };
    for (uint32_t p = 0u; p < 4u; ++p) {
      out_i8x4[p] = decode_syav_word_host(st[p], p) ^ 0x80808080u;
    }
  } else if (code_id == 1u) {
    for (uint32_t p = 0u; p < 4u; ++p) {
      const uint32_t st = extract_3w_host(w0, w1, w2, bo0 + 10u * p);
      out_i8x4[p] = decode_syav_word_host(st, p) ^ 0x80808080u;
    }
  } else if (code_id == 2u) {
    const bool odd = (r & 1u) != 0u;
    const uint32_t st[4] = {
        alignbit_u32_host(w0, w1, odd ? 4u : 20u),
        alignbit_u32_host(odd ? w1 : w0, odd ? w2 : w1, odd ? 24u : 8u),
        alignbit_u32_host(w1, w2, odd ? 12u : 28u),
        odd ? w2 : alignbit_u32_host(w1, w2, 16u),
    };
    for (uint32_t p = 0u; p < 4u; ++p) {
      out_i8x4[p] = decode_syav_word_host(st[p], p) ^ 0x80808080u;
    }
  } else if (code_id == 3u) {
    for (uint32_t p = 0u; p < 4u; ++p) {
      const uint32_t x_c = extract_3w_host(w0, w1, w2, bo0 + 6u * p) >> 8u;
      const uint32_t u = decode_t3p5_word_host(x_c, wf, p);
      out_i8x4[p] = (u + 0x6B6B6B6Bu) ^ 0x80808080u;
    }
  } else {
    for (uint32_t p = 0u; p < 4u; ++p) {
      const uint32_t x_c = extract_3w_host(w0, w1, w2, bo0 + 6u * p) >> 8u;
      const uint32_t u = decode_t1p5_word_host(x_c, p);
      out_i8x4[p] = (u + 0x71717171u) ^ 0x80808080u;
    }
  }
}

// A launch of equal groups, one to a processor, ends with a round for the few that are left over: 156 on 38 processors take
// five rounds where 4.1 would do. The last blocks are then cut by rows into four groups each, so that round is a short one.
// Engine and kernel read the cut out of the same grid width.
inline constexpr int32_t kLeftoverParts = 4;
constexpr uint32_t grid_with_leftovers(int32_t blocks, int32_t rows_y, int32_t processors) noexcept {
  if (blocks <= 0 || rows_y <= 0 || processors <= 0) return static_cast<uint32_t>(blocks);
  const int32_t over = (blocks * rows_y) % processors;
  const int32_t cut = (over + rows_y - 1) / rows_y;  // blocks of each tile row
  const bool pays = cut > 0 && cut < blocks && cut * rows_y * kLeftoverParts <= processors;
  return static_cast<uint32_t>(pays ? blocks + cut * (kLeftoverParts - 1) : blocks);
}
constexpr int32_t whole_blocks(int32_t blocks, int32_t grid_x) noexcept {
  return (grid_x > blocks) ? blocks - (grid_x - blocks) / (kLeftoverParts - 1) : blocks;
}

}  // namespace kps::keel::muse_fitq2

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

namespace kps::keel::muse_kernels {

__device__ __forceinline__ uint32_t muse_fitq2_tile_words(int32_t cid) noexcept {
  return (cid == 0) ? 16u : (cid == 1) ? 20u : (cid == 2) ? 24u : (cid == 3) ? 28u : (cid == 4) ? 12u : 44u;
}

__device__ __forceinline__ uint32_t muse_fitq2_ring_u32(
    const uint32_t* __restrict__ words,
    uint32_t W,
    uint32_t start_bit) noexcept {
  const uint32_t w0 = start_bit >> 5;
  const uint32_t bo = start_bit & 31u;
  if (bo == 0u) return words[w0];
  const uint32_t w1 = (w0 + 1u == W) ? 0u : (w0 + 1u);
#if defined(__CUDACC__)
  return __funnelshift_l(words[w1], words[w0], bo);
#else
  return (words[w0] << bo) | (words[w1] >> (32u - bo));
#endif
}

// Decode 4 contiguous K-columns (one FITQ step t = 4*r + p) into packed signed int8x4.
template <int CODE_ID>
__device__ __forceinline__ uint32_t muse_fitq2_decode_step_i8x4(
    const uint32_t* __restrict__ tile_w,
    uint32_t r,
    uint32_t p) noexcept {
  const uint32_t t = (r << 2) | p;
  if constexpr (CODE_ID == 3 || CODE_ID == 4 || CODE_ID == 5) {
    // t3p5/t1p5/t5p5: L=24, kS_c=6, W_c=12, total_coarse_bits=384;
    // t3p5 fine word is tile_w[12 + r]; t5p5 fine words are tile_w[12 + 2*r + (p >> 1)].
    const uint32_t end_bit = (t + 1u) * 6u;
    const uint32_t start_bit = (end_bit >= 24u) ? (end_bit - 24u) : (end_bit + 360u);
    const uint32_t x_c = muse_fitq2_ring_u32(tile_w, 12u, start_bit) >> 8u;
    const uint32_t k0 = (p == 0u) ? 0xA4B0A0D3u : (p == 1u) ? 0x56A38BFBu : (p == 2u) ? 0x67BC822Du : 0xED744423u;
    const uint32_t A = x_c * k0;
    const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
    if constexpr (CODE_ID == 3) {
      const uint32_t f = (tile_w[12u + r] >> (p << 1u)) & 0x03030303u;
      const uint32_t u = c + (f << 2u);
      return (u + 0x6B6B6B6Bu) ^ 0x80808080u;
    } else if constexpr (CODE_ID == 5) {
      const uint32_t fw = tile_w[12u + (r << 1u) + (p >> 1u)];
      const uint32_t f = (fw >> ((p & 1u) << 2u)) & 0x0F0F0F0Fu;
      const uint32_t u = c + (f << 2u);
      return (u + 0x53535353u) ^ 0x80808080u;
    } else {
      return (c + 0x71717171u) ^ 0x80808080u;
    }
  } else {
    constexpr uint32_t kS = (CODE_ID == 0) ? 8u : (CODE_ID == 1) ? 10u : 12u;
    constexpr uint32_t W = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : 24u;
    constexpr uint32_t kTotalBits = 64u * kS;
    const uint32_t end_bit = (t + 1u) * kS;
    const uint32_t start_bit = (end_bit >= 32u) ? (end_bit - 32u) : (end_bit + (kTotalBits - 32u));
    const uint32_t st = muse_fitq2_ring_u32(tile_w, W, start_bit);
    const uint32_t kt = (p == 0u) ? 0x229C08B7u : (p == 1u) ? 0x1721C301u : (p == 2u) ? 0x1CBE79B1u : 0xEF93FDEDu;
    const uint32_t r1 = st * kt;
    const uint32_t u = (r1 & 0x87878787u) * 0x11u + r1;
    return u ^ 0x80808080u;
  }
}

template <int CODE_ID>
__device__ __forceinline__ kps::keel::gpu_compat::i32_vec4_t muse_fitq2_decode_row16_i8(
    const uint32_t* __restrict__ tile_w,
    uint32_t r) noexcept {
  kps::keel::gpu_compat::i32_vec4_t b;
  b[0] = static_cast<int32_t>(muse_fitq2_decode_step_i8x4<CODE_ID>(tile_w, r, 0u));
  b[1] = static_cast<int32_t>(muse_fitq2_decode_step_i8x4<CODE_ID>(tile_w, r, 1u));
  b[2] = static_cast<int32_t>(muse_fitq2_decode_step_i8x4<CODE_ID>(tile_w, r, 2u));
  b[3] = static_cast<int32_t>(muse_fitq2_decode_step_i8x4<CODE_ID>(tile_w, r, 3u));
  return b;
}

__device__ __forceinline__ void muse_fitq2_quant_store_wave32(
    const float4& v,
    int8_t* __restrict__ x_q8,
    float2* __restrict__ x_ds,
    int32_t m,
    int32_t blk,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t lane) noexcept {
  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int32_t off = 16; off >= 1; off >>= 1) {
#if defined(__CUDACC__)
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, 32));
#else
    amax = fmaxf(amax, __shfl_xor(amax, off, 32));
#endif
  }
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const int32_t q0 = min(127, max(-127, __float2int_rn(v.x * inv_d)));
  const int32_t q1 = min(127, max(-127, __float2int_rn(v.y * inv_d)));
  const int32_t q2 = min(127, max(-127, __float2int_rn(v.z * inv_d)));
  const int32_t q3 = min(127, max(-127, __float2int_rn(v.w * inv_d)));
  // Exact sum of quantized x_q8 scaled by d so SyAv bias fixup matches IU8 WMMA algebraically.
  int32_t qsum = (q0 + q1) + (q2 + q3);
#pragma unroll
  for (int32_t off = 16; off >= 1; off >>= 1) {
#if defined(__CUDACC__)
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off, 32);
#else
    qsum += __shfl_xor(qsum, off, 32);
#endif
  }
  if (lane == 0) {
    x_ds[static_cast<size_t>(m) * static_cast<size_t>(n_ksup) + blk] =
        make_float2(d, d * static_cast<float>(qsum));
  }
  const uint32_t pk =
      (static_cast<uint32_t>(q0) & 0xFFu) |
      ((static_cast<uint32_t>(q1) & 0xFFu) << 8u) |
      ((static_cast<uint32_t>(q2) & 0xFFu) << 16u) |
      ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
  *reinterpret_cast<uint32_t*>(
      x_q8 + static_cast<size_t>(m) * static_cast<size_t>(K_pad) + (blk << 7) + (lane << 2)) = pk;
}

// 1. FITQ2 1-sided had128 input quantizer: produces x_q8[M, K_pad] + x_ds[M, K_pad/128] = {x_d, x_sum}.
extern "C" __global__ void __launch_bounds__(256) k_muse_fitq2_prep_x(
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ suh_bits,
    int8_t* __restrict__ x_q8,
    float2* __restrict__ x_ds,
    int32_t M,
    int32_t logical_K,
    int32_t K_pad) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t blk = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || (blk << 7) >= K_pad) return;

  const int32_t c0 = (blk << 7) + (lane << 2);
  const float* xm = x_f32 + static_cast<size_t>(m) * static_cast<size_t>(logical_K);
  float4 v;
  if (suh_bits != nullptr) {
    v.x = (c0 + 0 < logical_K) ? (xm[c0 + 0] * muse_exl3_sign_at(suh_bits, c0 + 0)) : 0.0f;
    v.y = (c0 + 1 < logical_K) ? (xm[c0 + 1] * muse_exl3_sign_at(suh_bits, c0 + 1)) : 0.0f;
    v.z = (c0 + 2 < logical_K) ? (xm[c0 + 2] * muse_exl3_sign_at(suh_bits, c0 + 2)) : 0.0f;
    v.w = (c0 + 3 < logical_K) ? (xm[c0 + 3] * muse_exl3_sign_at(suh_bits, c0 + 3)) : 0.0f;
    muse_exl3_fwht128_wave32(v, lane);
  } else {
    v.x = (c0 + 0 < logical_K) ? xm[c0 + 0] : 0.0f;
    v.y = (c0 + 1 < logical_K) ? xm[c0 + 1] : 0.0f;
    v.z = (c0 + 2 < logical_K) ? xm[c0 + 2] : 0.0f;
    v.w = (c0 + 3 < logical_K) ? xm[c0 + 3] : 0.0f;
  }
  muse_fitq2_quant_store_wave32(v, x_q8, x_ds, m, blk, K_pad, K_pad >> 7, lane);
}

// Shared wave32 sequential s4 activation quantizer (plain two's-complement nibbles, [-7..+7]).
// Composed by k_muse_fitq2_prep_x_s4 and both AMDGPU and CUDA fused IU4 epilogues.
__device__ __forceinline__ void muse_fitq2_quant_store_s4_wave32(
    const float4& v,
    uint8_t* __restrict__ x_q4,
    float2* __restrict__ x_ds,
    int32_t m,
    int32_t blk,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t lane,
    float clip) noexcept {
  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int32_t off = 16; off >= 1; off >>= 1) {
#if defined(__CUDACC__)
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off, 32));
#else
    amax = fmaxf(amax, __shfl_xor(amax, off, 32));
#endif
  }
  const float eff_clip = (clip > 0.0f) ? clip : 0.90f;
  const float amax_c = amax * eff_clip;
  const float d = amax_c * (1.0f / 7.0f);
  const float inv_d = (amax_c > 0.0f) ? (7.0f / amax_c) : 0.0f;
  const int32_t q0 = min(7, max(-7, __float2int_rn(v.x * inv_d)));
  const int32_t q1 = min(7, max(-7, __float2int_rn(v.y * inv_d)));
  const int32_t q2 = min(7, max(-7, __float2int_rn(v.z * inv_d)));
  const int32_t q3 = min(7, max(-7, __float2int_rn(v.w * inv_d)));
  int32_t qsum = (q0 + q1) + (q2 + q3);
#pragma unroll
  for (int32_t off = 16; off >= 1; off >>= 1) {
#if defined(__CUDACC__)
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off, 32);
#else
    qsum += __shfl_xor(qsum, off, 32);
#endif
  }
  if (lane == 0) {
    x_ds[static_cast<size_t>(m) * static_cast<size_t>(n_ksup) + blk] =
        make_float2(d, d * static_cast<float>(qsum));
  }
  const uint16_t pk = static_cast<uint16_t>(
      (static_cast<uint32_t>(q0) & 0xFu) |
      ((static_cast<uint32_t>(q1) & 0xFu) << 4u) |
      ((static_cast<uint32_t>(q2) & 0xFu) << 8u) |
      ((static_cast<uint32_t>(q3) & 0xFu) << 12u));
  *reinterpret_cast<uint16_t*>(
      x_q4 + static_cast<size_t>(m) * static_cast<size_t>(K_pad >> 1) + (blk << 6) + (lane << 1)) = pk;
}

// 1b. FITQ2 1-sided had128 s4 input quantizer: produces x_q4[M, K_pad/2] + x_ds[M, K_pad/128].
extern "C" __global__ void __launch_bounds__(256) k_muse_fitq2_prep_x_s4(
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ suh_bits,
    uint8_t* __restrict__ x_q4,
    float2* __restrict__ x_ds,
    int32_t M,
    int32_t logical_K,
    int32_t K_pad,
    float clip) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t blk = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || (blk << 7) >= K_pad) return;

  const int32_t c0 = (blk << 7) + (lane << 2);
  const float* xm = x_f32 + static_cast<size_t>(m) * static_cast<size_t>(logical_K);
  float4 v;
  if (suh_bits != nullptr) {
    v.x = (c0 + 0 < logical_K) ? (xm[c0 + 0] * muse_exl3_sign_at(suh_bits, c0 + 0)) : 0.0f;
    v.y = (c0 + 1 < logical_K) ? (xm[c0 + 1] * muse_exl3_sign_at(suh_bits, c0 + 1)) : 0.0f;
    v.z = (c0 + 2 < logical_K) ? (xm[c0 + 2] * muse_exl3_sign_at(suh_bits, c0 + 2)) : 0.0f;
    v.w = (c0 + 3 < logical_K) ? (xm[c0 + 3] * muse_exl3_sign_at(suh_bits, c0 + 3)) : 0.0f;
    muse_exl3_fwht128_wave32(v, lane);
  } else {
    v.x = (c0 + 0 < logical_K) ? xm[c0 + 0] : 0.0f;
    v.y = (c0 + 1 < logical_K) ? xm[c0 + 1] : 0.0f;
    v.z = (c0 + 2 < logical_K) ? xm[c0 + 2] : 0.0f;
    v.w = (c0 + 3 < logical_K) ? xm[c0 + 3] : 0.0f;
  }
  muse_fitq2_quant_store_s4_wave32(v, x_q4, x_ds, m, blk, K_pad, K_pad >> 7, lane, clip);
}

// 2. Fused SwiGLU + FITQ2 had128 prep_x for MLP down_proj (optionally emits unrotated sw_f32 for runtime LoRA).
extern "C" __global__ void __launch_bounds__(256) k_muse_fitq2_swiglu_prep_x(
    const float* __restrict__ gu_f32,
    const uint8_t* __restrict__ suh_bits,
    float* __restrict__ sw_f32,
    int8_t* __restrict__ x_q8,
    float2* __restrict__ x_ds,
    int32_t M,
    int32_t H,
    int32_t H_pad) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t blk = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || (blk << 7) >= H_pad) return;

  const int32_t c0 = (blk << 7) + (lane << 2);
  const float* row = gu_f32 + static_cast<size_t>(m) * static_cast<size_t>(2 * H);
  const float* gate = row;
  const float* up = row + H;
  float* sw_row = (sw_f32 != nullptr) ? (sw_f32 + static_cast<size_t>(m) * static_cast<size_t>(H)) : nullptr;
  auto eval_s = [&](int32_t c) noexcept -> float {
    if (c >= H) return 0.0f;
    const float g = gate[c];
    const float val = (g / (1.0f + expf(-g))) * up[c];
    if (sw_row != nullptr) sw_row[c] = val;
    return (suh_bits != nullptr) ? (val * muse_exl3_sign_at(suh_bits, c)) : val;
  };
  float4 v = make_float4(eval_s(c0 + 0), eval_s(c0 + 1), eval_s(c0 + 2), eval_s(c0 + 3));
  if (suh_bits != nullptr) muse_exl3_fwht128_wave32(v, lane);
  muse_fitq2_quant_store_wave32(v, x_q8, x_ds, m, blk, H_pad, H_pad >> 7, lane);
}

// 3. M == 1 Coalesced Double-Buffered dot4_i8 GEMV (256 threads = 8 waves, 2 tile-rows = 32 outputs/WG).
//    Loads an entire 8-tile K_SUPER block (512..896 B) per row in 1..3 coalesced 128B vector
//    loads (uint4/uint2/uint), double-buffered across ks -> wave-private LDS -> branchless
//    funnel-shift/alignbit decode (0 global loads & 0 branches in the inner 8-tile loop).
__device__ __forceinline__ uint32_t muse_fitq2_align_u32(
    uint32_t hi,
    uint32_t lo,
    uint32_t bo) noexcept {
#if defined(__CUDACC__)
  return __funnelshift_l(lo, hi, bo);
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  return __builtin_amdgcn_alignbit(hi, lo, 32u - bo);
#else
  return (bo == 0u) ? hi : ((hi << bo) | (lo >> (32u - bo)));
#endif
}

__device__ __forceinline__ uint32_t muse_fitq2_syav_kt_i8x4(uint32_t st, uint32_t kt) noexcept {
  const uint32_t r1 = st * kt;
  // (0x87878787u << 4) & 0x87878787u == 0 -> (t * 0x11u) === ((t << 4u) | t) bit-exact.
  // Emit 1-cycle v_lshl_or_b32 directly on gfx12 so LLVM cannot fold back into v_mad_u64_u32.
  const uint32_t t = r1 & 0x87878787u;
#if defined(__GFX12__)
  uint32_t t17;
  asm("v_lshl_or_b32 %0, %1, 4, %1" : "=v"(t17) : "v"(t));
  return (t17 + r1) ^ 0x80808080u;
#else
  return (((t << 4u) | t) + r1) ^ 0x80808080u;
#endif
}

__device__ __forceinline__ void muse_fitq2_wave_lds_sync() noexcept {
#if defined(__CUDACC__)
  __syncwarp();
#elif defined(__gfx1200__) || defined(__gfx1201__)
  // Wait for LDS (dscnt=0) only; leave in-flight global prefetches (loadcnt) running.
  asm volatile("s_wait_dscnt 0" ::: "memory");
  __builtin_amdgcn_wave_barrier();
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  // Wait for LDS (lgkmcnt=0) only; leave in-flight global prefetches (vmcnt) running.
  __builtin_amdgcn_s_waitcnt(0xFC07);
  __builtin_amdgcn_wave_barrier();
#endif
}

template <int CODE_ID>
struct Fitq2KSupWords;

template <>
struct Fitq2KSupWords<0> {
  uint4 a;
};

template <>
struct Fitq2KSupWords<1> {
  uint4 a;
  uint32_t b;
};

template <>
struct Fitq2KSupWords<2> {
  uint4 a;
  uint2 b;
};

template <>
struct Fitq2KSupWords<3> {
  uint4 a;
  uint2 b;
  uint32_t c;
};

template <>
struct Fitq2KSupWords<4> {
  uint4 a;
};

template <int CODE_ID>
__device__ __forceinline__ Fitq2KSupWords<CODE_ID> muse_fitq2_load_ksup_vec(
    const uint32_t* __restrict__ tbase,
    int32_t lane) noexcept {
  Fitq2KSupWords<CODE_ID> kw{};
  if constexpr (CODE_ID == 4) {
    if (lane < 24) kw.a = reinterpret_cast<const uint4*>(tbase)[lane];
    return kw;
  } else {
    kw.a = reinterpret_cast<const uint4*>(tbase)[lane];
    if constexpr (CODE_ID == 1) {
      kw.b = tbase[128 + lane];
    } else if constexpr (CODE_ID == 2) {
      kw.b = reinterpret_cast<const uint2*>(tbase + 128)[lane];
    } else if constexpr (CODE_ID == 3) {
      kw.b = reinterpret_cast<const uint2*>(tbase + 128)[lane];
      kw.c = tbase[192 + lane];
    }
    return kw;
  }
}

template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_store_ksup_lds(
    uint32_t* __restrict__ sw,
    const Fitq2KSupWords<CODE_ID>& kw,
    int32_t lane) noexcept {
  if constexpr (CODE_ID == 4) {
    if (lane < 24) *reinterpret_cast<uint4*>(sw + (lane << 2)) = kw.a;
  } else {
    *reinterpret_cast<uint4*>(sw + (lane << 2)) = kw.a;
    if constexpr (CODE_ID == 1) {
      sw[128 + lane] = kw.b;
    } else if constexpr (CODE_ID == 2) {
      *reinterpret_cast<uint2*>(sw + 128 + (lane << 1)) = kw.b;
    } else if constexpr (CODE_ID == 3) {
      *reinterpret_cast<uint2*>(sw + 128 + (lane << 1)) = kw.b;
      sw[192 + lane] = kw.c;
    }
  }
}

template <int CODE_ID>
__device__ __forceinline__ int32_t muse_fitq2_eval_ksup_lds(
    const uint32_t* __restrict__ sw,
    const uint32_t* __restrict__ sx,
    uint32_t l16,
    uint32_t lhi,
    uint32_t w0_0,
    uint32_t w1_0,
    uint32_t bo_0,
    uint32_t w1_1,
    uint32_t bo_1,
    bool sel_a,
    uint32_t kt0,
    uint32_t kt1,
    uint32_t fsh0,
    uint32_t fsh1) noexcept {
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u;
  int32_t isum_a = 0;
  int32_t isum_b = 0;
#if defined(__CUDACC__)
#pragma unroll 1
#else
#pragma unroll 4
#endif
  for (int32_t S = 0; S < 8; ++S) {
    const uint2 xq = *reinterpret_cast<const uint2*>(sx + (static_cast<uint32_t>(S) << 2) + (lhi << 1));
    const uint32_t* tw = sw + static_cast<uint32_t>(S) * kTW;
    const uint32_t a = tw[w0_0];
    const uint32_t b = tw[w1_0];
    const uint32_t c = tw[w1_1];
    const uint32_t st0 = muse_fitq2_align_u32(a, b, bo_0);
    const uint32_t st1 = muse_fitq2_align_u32(sel_a ? a : b, c, bo_1);
    uint32_t w0, w1;
    if constexpr (CODE_ID == 3) {
      const uint32_t fw = tw[12u + l16];
      const uint32_t A0 = (st0 >> 8u) * kt0;
      const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4u) & 0x0F0F0F0Fu);
      const uint32_t f0 = (fw >> fsh0) & 0x03030303u;
      w0 = ((c0 + (f0 << 2u)) + 0x6B6B6B6Bu) ^ 0x80808080u;
      const uint32_t A1 = (st1 >> 8u) * kt1;
      const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4u) & 0x0F0F0F0Fu);
      const uint32_t f1 = (fw >> fsh1) & 0x03030303u;
      w1 = ((c1 + (f1 << 2u)) + 0x6B6B6B6Bu) ^ 0x80808080u;
    } else if constexpr (CODE_ID == 4) {
      const uint32_t A0 = (st0 >> 8u) * kt0;
      const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4u) & 0x0F0F0F0Fu);
      w0 = (c0 + 0x71717171u) ^ 0x80808080u;
      const uint32_t A1 = (st1 >> 8u) * kt1;
      const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4u) & 0x0F0F0F0Fu);
      w1 = (c1 + 0x71717171u) ^ 0x80808080u;
    } else {
      w0 = muse_fitq2_syav_kt_i8x4(st0, kt0);
      w1 = muse_fitq2_syav_kt_i8x4(st1, kt1);
    }
    isum_a = kps::keel::gpu_compat::dot4_i8(xq.x, w0, isum_a);
    isum_b = kps::keel::gpu_compat::dot4_i8(xq.y, w1, isum_b);
  }
  return isum_a + isum_b;
}

template <int CODE_ID, int KS_STEP = 8>
__device__ __forceinline__ void muse_fitq2_gemv_m1_body(
    const uint32_t* __restrict__ row_tiles0,
    const uint32_t* __restrict__ row_tiles1,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    uint32_t* __restrict__ sw,
    int32_t n_ksup,
    int32_t wave,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    float& acc0,
    float& acc1) noexcept {
  const int32_t ks0 = (KS_STEP == 1) ? 0 : wave;
  if (ks0 >= n_ksup) return;
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u;
  constexpr size_t kSupU32 = static_cast<size_t>(kTW) * 8u;
  constexpr float kBias = (CODE_ID == 3 || CODE_ID == 4) ? 0.0f : kps::keel::muse_fitq2::kSyAvBiasI8;

  // Precompute all bit-window indices & trellis multipliers once per wave lane (0 loop overhead).
  const uint32_t p0 = static_cast<uint32_t>(lhi << 1);
  const uint32_t p1 = p0 + 1u;
  const uint32_t t0 = (static_cast<uint32_t>(l16) << 2) | p0;
  const uint32_t t1 = t0 + 1u;
  constexpr uint32_t kS = (CODE_ID == 0) ? 8u : (CODE_ID == 1) ? 10u : (CODE_ID == 2) ? 12u : 6u;
  constexpr uint32_t kW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : 12u;
  constexpr uint32_t kWin = (CODE_ID == 3 || CODE_ID == 4) ? 24u : 32u;
  constexpr uint32_t kTotalBits = 64u * kS;
  const uint32_t eb0 = (t0 + 1u) * kS;
  const uint32_t sb0 = (eb0 >= kWin) ? (eb0 - kWin) : (eb0 + (kTotalBits - kWin));
  const uint32_t w0_0 = sb0 >> 5;
  const uint32_t bo_0 = sb0 & 31u;
  const uint32_t w1_0 = (bo_0 == 0u) ? w0_0 : ((w0_0 + 1u == kW) ? 0u : (w0_0 + 1u));
  const uint32_t eb1 = (t1 + 1u) * kS;
  const uint32_t sb1 = (eb1 >= kWin) ? (eb1 - kWin) : (eb1 + (kTotalBits - kWin));
  const uint32_t w0_1 = sb1 >> 5;
  const uint32_t bo_1 = sb1 & 31u;
  const uint32_t w1_1 = (bo_1 == 0u) ? w0_1 : ((w0_1 + 1u == kW) ? 0u : (w0_1 + 1u));
  const bool sel_a = (w0_1 == w0_0);
  const uint32_t kt0 = (CODE_ID == 3 || CODE_ID == 4)
      ? ((p0 == 0u) ? 0xA4B0A0D3u : 0x67BC822Du)
      : ((p0 == 0u) ? 0x229C08B7u : 0x1CBE79B1u);
  const uint32_t kt1 = (CODE_ID == 3 || CODE_ID == 4)
      ? ((p0 == 0u) ? 0x56A38BFBu : 0xED744423u)
      : ((p0 == 0u) ? 0x1721C301u : 0xEF93FDEDu);
  const uint32_t fsh0 = p0 << 1u;
  const uint32_t fsh1 = p1 << 1u;
  const bool has1 = (row_tiles1 != nullptr);
  uint32_t* sx = sw + kSupU32;

  uint32_t x_cur = reinterpret_cast<const uint32_t*>(x_q8 + (ks0 << 7))[lane];
  float2 ds_cur = (lane == 0) ? x_ds[ks0] : make_float2(0.0f, 0.0f);
  Fitq2KSupWords<CODE_ID> next0 =
      muse_fitq2_load_ksup_vec<CODE_ID>(row_tiles0 + static_cast<size_t>(ks0) * kSupU32, lane);
  Fitq2KSupWords<CODE_ID> next1{};
  if (has1) {
    next1 = muse_fitq2_load_ksup_vec<CODE_ID>(row_tiles1 + static_cast<size_t>(ks0) * kSupU32, lane);
  }

#pragma unroll 1
  for (int32_t ks = ks0; ks < n_ksup; ks += KS_STEP) {
    const Fitq2KSupWords<CODE_ID> cur0 = next0;
    const Fitq2KSupWords<CODE_ID> cur1 = next1;
    // Stage already-issued L0/L2-cached x_cur/ds_cur and cur0 into wave-private LDS,
    // issuing the next x/ds prefetch BEFORE GDDR6 weight prefetches so loadcnt stays
    // overlapped across eval_ksup_lds instead of stalling at s_wait_loadcnt 0!
    sx[lane] = x_cur;
    if (lane == 0) {
      *reinterpret_cast<float2*>(sx + 32) = ds_cur;
    }
    muse_fitq2_store_ksup_lds<CODE_ID>(sw, cur0, lane);
    if (ks + KS_STEP < n_ksup) {
      x_cur = reinterpret_cast<const uint32_t*>(x_q8 + ((ks + KS_STEP) << 7))[lane];
      if (lane == 0) {
        ds_cur = x_ds[ks + KS_STEP];
      }
      next0 = muse_fitq2_load_ksup_vec<CODE_ID>(
          row_tiles0 + static_cast<size_t>(ks + KS_STEP) * kSupU32, lane);
#if defined(__CUDACC__)
      if constexpr (CODE_ID != 3) {
        if (has1) {
          next1 = muse_fitq2_load_ksup_vec<CODE_ID>(
              row_tiles1 + static_cast<size_t>(ks + KS_STEP) * kSupU32, lane);
        }
      }
#else
      if (has1) {
        next1 = muse_fitq2_load_ksup_vec<CODE_ID>(
            row_tiles1 + static_cast<size_t>(ks + KS_STEP) * kSupU32, lane);
      }
#endif
    }

    muse_fitq2_wave_lds_sync();
    const float2 ds = *reinterpret_cast<const float2*>(sx + 32);
    const int32_t isum0 = muse_fitq2_eval_ksup_lds<CODE_ID>(
        sw, sx, static_cast<uint32_t>(l16), static_cast<uint32_t>(lhi),
        w0_0, w1_0, bo_0, w1_1, bo_1, sel_a, kt0, kt1, fsh0, fsh1);
    acc0 = fmaf(ds.x, static_cast<float>(isum0), acc0);
    if constexpr (CODE_ID != 3 && CODE_ID != 4) {
      if (lhi == 0) acc0 = fmaf(kBias, ds.y, acc0);
    }

    if (has1) {
      muse_fitq2_wave_lds_sync();
      muse_fitq2_store_ksup_lds<CODE_ID>(sw, cur1, lane);
#if defined(__CUDACC__)
      if constexpr (CODE_ID == 3) {
        if (ks + KS_STEP < n_ksup) {
          next1 = muse_fitq2_load_ksup_vec<3>(
              row_tiles1 + static_cast<size_t>(ks + KS_STEP) * kSupU32, lane);
        }
      }
#endif
      muse_fitq2_wave_lds_sync();
      const int32_t isum1 = muse_fitq2_eval_ksup_lds<CODE_ID>(
          sw, sx, static_cast<uint32_t>(l16), static_cast<uint32_t>(lhi),
          w0_0, w1_0, bo_0, w1_1, bo_1, sel_a, kt0, kt1, fsh0, fsh1);
      acc1 = fmaf(ds.x, static_cast<float>(isum1), acc1);
      if constexpr (CODE_ID != 3 && CODE_ID != 4) {
        if (lhi == 0) acc1 = fmaf(kBias, ds.y, acc1);
      }
    }
    muse_fitq2_wave_lds_sync();
  }
}

__device__ __forceinline__ void muse_fitq2_gemv_m1_dispatch(
    int32_t code_id,
    const uint32_t* __restrict__ row_tiles0,
    const uint32_t* __restrict__ row_tiles1,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    uint32_t* __restrict__ sw,
    int32_t n_ksup,
    int32_t wave,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    float& acc0,
    float& acc1) noexcept {
  switch (code_id) {
    case 0: muse_fitq2_gemv_m1_body<0>(row_tiles0, row_tiles1, x_q8, x_ds, sw, n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
    case 1: muse_fitq2_gemv_m1_body<1>(row_tiles0, row_tiles1, x_q8, x_ds, sw, n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
    case 2: muse_fitq2_gemv_m1_body<2>(row_tiles0, row_tiles1, x_q8, x_ds, sw, n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
    case 3: muse_fitq2_gemv_m1_body<3>(row_tiles0, row_tiles1, x_q8, x_ds, sw, n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
    default: muse_fitq2_gemv_m1_body<4>(row_tiles0, row_tiles1, x_q8, x_ds, sw, n_ksup, wave, lane, l16, lhi, acc0, acc1); break;
  }
}

template <int FIXED_CODE>
__device__ __forceinline__ void muse_fitq2_gemv_m1_entry(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    float* __restrict__ y_out,
    int32_t N,
    int32_t K_pad,
    int32_t dst_col_off,
    int32_t code_id,
    int32_t add_mode) noexcept {
  const int32_t tiles_r = N >> 4;
  const int32_t num_wg_x = (tiles_r + 1) >> 1;
  if (static_cast<int32_t>(blockIdx.x) >= num_wg_x) return;

  constexpr int32_t kWaveWords =
      ((FIXED_CODE == 0) ? 128 : (FIXED_CODE == 1) ? 160 : (FIXED_CODE == 2) ? 192 : (FIXED_CODE == 4) ? 96 : 224) + 36;
  alignas(16) __shared__ uint32_t s_w[8][kWaveWords];
  __shared__ float s_part[8][32];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t n_ksup = K_pad >> 7;
  const int32_t cid = (FIXED_CODE >= 0) ? FIXED_CODE : code_id;
  const uint32_t tw = muse_fitq2_tile_words(cid);
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(tw);

  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr0 = wg_x << 1;
    const int32_t tr1 = tr0 + 1;
    const uint32_t* r0 = tiles + static_cast<size_t>(tr0) * row_stride_u32;
    const uint32_t* r1 = (tr1 < tiles_r) ? (r0 + row_stride_u32) : nullptr;
    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (FIXED_CODE >= 0) {
      muse_fitq2_gemv_m1_body<FIXED_CODE>(
          r0, r1, x_q8, x_ds, s_w[wave], n_ksup, wave, lane, l16, lhi, acc0, acc1);
    } else {
      muse_fitq2_gemv_m1_dispatch(
          cid, r0, r1, x_q8, x_ds, s_w[wave], n_ksup, wave, lane, l16, lhi, acc0, acc1);
    }
#if defined(__CUDACC__)
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 16, 32);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 16, 32);
#else
    acc0 += __shfl_xor(acc0, 16, 32);
    acc1 += __shfl_xor(acc1, 16, 32);
#endif
    if (lane < 16) {
      s_part[wave][lane] = acc0;
      s_part[wave][16 + lane] = acc1;
    }
    __syncthreads();
    if (tid < 32) {
      const int32_t out_n = (tr0 << 4) + tid;
      if (out_n < N) {
        const float val = s_eff[out_n] *
            (s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] +
             s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid]);
        if (add_mode) y_out[dst_col_off + out_n] += val;
        else y_out[dst_col_off + out_n] = val;
      }
    }
    if (wg_x + static_cast<int32_t>(gridDim.x) < num_wg_x) __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(256, 4) k_muse_fitq2_t3_gemv_m1(
    const uint32_t* __restrict__ tiles, const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    float* __restrict__ y_out, int32_t N, int32_t K_pad, int32_t dst_col_off, int32_t add_mode) {
  muse_fitq2_gemv_m1_entry<2>(tiles, s_eff, x_q8, x_ds, y_out, N, K_pad, dst_col_off, 2, add_mode);
}

extern "C" __global__ void __launch_bounds__(256, 4) k_muse_fitq2_t3p5_gemv_m1(
    const uint32_t* __restrict__ tiles, const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    float* __restrict__ y_out, int32_t N, int32_t K_pad, int32_t dst_col_off, int32_t add_mode) {
  muse_fitq2_gemv_m1_entry<3>(tiles, s_eff, x_q8, x_ds, y_out, N, K_pad, dst_col_off, 3, add_mode);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_muse_fitq2_gemv_m1(
    const uint32_t* __restrict__ tiles, const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    float* __restrict__ y_out, int32_t N, int32_t K_pad, int32_t dst_col_off, int32_t code_id, int32_t add_mode) {
  muse_fitq2_gemv_m1_entry<-1>(tiles, s_eff, x_q8, x_ds, y_out, N, K_pad, dst_col_off, code_id, add_mode);
}

template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_mlp_gu_swiglu_m1_entry(
    const uint32_t* __restrict__ tiles_g,
    const float* __restrict__ s_eff_g,
    const uint32_t* __restrict__ tiles_u,
    const float* __restrict__ s_eff_u,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    const uint8_t* __restrict__ suh_bits_dn,
    int8_t* __restrict__ x_q8_dn,
    float2* __restrict__ x_ds_dn,
    int32_t M,
    int32_t H,
    int32_t K_pad) noexcept {
  (void)M;
  const int32_t blk = static_cast<int32_t>(blockIdx.x);
  if ((blk << 7) >= H) return;

  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u;
  constexpr int32_t kWaveWords = static_cast<int32_t>(kTW) * 8 + 36;
  alignas(16) __shared__ uint32_t s_w[8][kWaveWords];
  alignas(16) __shared__ float sH[128];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t n_ksup = K_pad >> 7;
  const int32_t tr = (blk << 3) + wave;
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(kTW);
  const uint32_t* r_g = tiles_g + static_cast<size_t>(tr) * row_stride_u32;
  const uint32_t* r_u = tiles_u + static_cast<size_t>(tr) * row_stride_u32;

  float accG = 0.0f, accU = 0.0f;
  muse_fitq2_gemv_m1_body<CODE_ID, 1>(
      r_g, r_u, x_q8, x_ds, s_w[wave], n_ksup, wave, lane, l16, lhi, accG, accU);
#if defined(__CUDACC__)
  accG += __shfl_xor_sync(0xFFFFFFFFu, accG, 16, 32);
  accU += __shfl_xor_sync(0xFFFFFFFFu, accU, 16, 32);
#else
  accG += __shfl_xor(accG, 16, 32);
  accU += __shfl_xor(accU, 16, 32);
#endif
  if (lane < 16) {
    const int32_t out_c = (blk << 7) + (wave << 4) + lane;
    const float g = accG * s_eff_g[out_c];
    const float u = accU * s_eff_u[out_c];
    float val = (g / (1.0f + expf(-g))) * u;
    if (suh_bits_dn != nullptr) val *= muse_exl3_sign_at(suh_bits_dn, out_c);
    sH[(wave << 4) + lane] = val;
  }
  __syncthreads();
  if (wave == 0) {
    float4 v = *reinterpret_cast<const float4*>(&sH[lane << 2]);
    if (suh_bits_dn != nullptr) muse_exl3_fwht128_wave32(v, lane);
    muse_fitq2_quant_store_wave32(v, x_q8_dn, x_ds_dn, 0, blk, H, H >> 7, lane);
  }
}

extern "C" __global__ void __launch_bounds__(256, 4) k_muse_fitq2_t3_mlp_gu_swiglu_m1(
    const uint32_t* __restrict__ tiles_g, const float* __restrict__ s_eff_g,
    const uint32_t* __restrict__ tiles_u, const float* __restrict__ s_eff_u,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    const uint8_t* __restrict__ suh_bits_dn,
    int8_t* __restrict__ x_q8_dn, float2* __restrict__ x_ds_dn,
    int32_t M, int32_t H, int32_t K_pad) {
  muse_fitq2_mlp_gu_swiglu_m1_entry<2>(
      tiles_g, s_eff_g, tiles_u, s_eff_u, x_q8, x_ds, suh_bits_dn, x_q8_dn, x_ds_dn, M, H, K_pad);
}

extern "C" __global__ void __launch_bounds__(256, 4) k_muse_fitq2_t3p5_mlp_gu_swiglu_m1(
    const uint32_t* __restrict__ tiles_g, const float* __restrict__ s_eff_g,
    const uint32_t* __restrict__ tiles_u, const float* __restrict__ s_eff_u,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    const uint8_t* __restrict__ suh_bits_dn,
    int8_t* __restrict__ x_q8_dn, float2* __restrict__ x_ds_dn,
    int32_t M, int32_t H, int32_t K_pad) {
  muse_fitq2_mlp_gu_swiglu_m1_entry<3>(
      tiles_g, s_eff_g, tiles_u, s_eff_u, x_q8, x_ds, suh_bits_dn, x_q8_dn, x_ds_dn, M, H, K_pad);
}

template <int CODE0, int CODE1 = CODE0>
__device__ __forceinline__ void muse_fitq2_gemv_m1_pair_entry(
    const uint32_t* __restrict__ tiles0, const float* __restrict__ s_eff0,
    const uint32_t* __restrict__ tiles1, const float* __restrict__ s_eff1,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    float* __restrict__ y_out,
    int32_t N0, int32_t N1, int32_t K_pad,
    int32_t dst_col_off0, int32_t dst_col_off1,
    int32_t code_id0, int32_t code_id1) noexcept {
  const int32_t tiles_r0 = N0 >> 4;
  const int32_t tiles_r1 = N1 >> 4;
  const int32_t n_wg0 = (tiles_r0 + 1) >> 1;
  const int32_t n_wg1 = (tiles_r1 + 1) >> 1;
  const int32_t total_wg = n_wg0 + n_wg1;
  if (static_cast<int32_t>(blockIdx.x) >= total_wg) return;

  constexpr int32_t kMaxCode = (CODE0 < 0 || CODE1 < 0) ? 3 : ((CODE0 > CODE1) ? CODE0 : CODE1);
  constexpr int32_t kWaveWords =
      ((kMaxCode == 0) ? 128 : (kMaxCode == 1) ? 160 : (kMaxCode == 2) ? 192 : 224) + 36;
  alignas(16) __shared__ uint32_t s_w[8][kWaveWords];
  __shared__ float s_part[8][32];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t n_ksup = K_pad >> 7;

  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < total_wg;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const bool is_m0 = (wg_x < n_wg0);
    const int32_t tr0 = (is_m0 ? wg_x : (wg_x - n_wg0)) << 1;
    const int32_t tr1 = tr0 + 1;
    const int32_t tiles_r = is_m0 ? tiles_r0 : tiles_r1;
    const int32_t N = is_m0 ? N0 : N1;
    const int32_t dst_off = is_m0 ? dst_col_off0 : dst_col_off1;
    const int32_t cid = (CODE0 >= 0 && CODE1 >= 0) ? (is_m0 ? CODE0 : CODE1) : (is_m0 ? code_id0 : code_id1);
    const uint32_t tw = muse_fitq2_tile_words(cid);
    const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(tw);
    const uint32_t* r0 = (is_m0 ? tiles0 : tiles1) + static_cast<size_t>(tr0) * row_stride_u32;
    const uint32_t* r1 = (tr1 < tiles_r) ? (r0 + row_stride_u32) : nullptr;
    const float* se = is_m0 ? s_eff0 : s_eff1;

    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (CODE0 >= 0 && CODE1 >= 0) {
      if constexpr (CODE0 == CODE1) {
        muse_fitq2_gemv_m1_body<CODE0>(
            r0, r1, x_q8, x_ds, s_w[wave], n_ksup, wave, lane, l16, lhi, acc0, acc1);
      } else if (is_m0) {
        muse_fitq2_gemv_m1_body<CODE0>(
            r0, r1, x_q8, x_ds, s_w[wave], n_ksup, wave, lane, l16, lhi, acc0, acc1);
      } else {
        muse_fitq2_gemv_m1_body<CODE1>(
            r0, r1, x_q8, x_ds, s_w[wave], n_ksup, wave, lane, l16, lhi, acc0, acc1);
      }
    } else {
      muse_fitq2_gemv_m1_dispatch(
          cid, r0, r1, x_q8, x_ds, s_w[wave], n_ksup, wave, lane, l16, lhi, acc0, acc1);
    }
#if defined(__CUDACC__)
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 16, 32);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 16, 32);
#else
    acc0 += __shfl_xor(acc0, 16, 32);
    acc1 += __shfl_xor(acc1, 16, 32);
#endif
    if (lane < 16) {
      s_part[wave][lane] = acc0;
      s_part[wave][16 + lane] = acc1;
    }
    __syncthreads();
    if (tid < 32) {
      const int32_t out_n = (tr0 << 4) + tid;
      if (out_n < N) {
        y_out[dst_off + out_n] = se[out_n] *
            (s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] +
             s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid]);
      }
    }
    if (wg_x + static_cast<int32_t>(gridDim.x) < total_wg) __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(256, 4) k_muse_fitq2_t3_gemv_m1_pair(
    const uint32_t* __restrict__ tiles0, const float* __restrict__ s_eff0,
    const uint32_t* __restrict__ tiles1, const float* __restrict__ s_eff1,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    float* __restrict__ y_out,
    int32_t N0, int32_t N1, int32_t K_pad,
    int32_t dst_col_off0, int32_t dst_col_off1,
    int32_t code_id0, int32_t code_id1) {
  muse_fitq2_gemv_m1_pair_entry<2, 2>(
      tiles0, s_eff0, tiles1, s_eff1, x_q8, x_ds, y_out,
      N0, N1, K_pad, dst_col_off0, dst_col_off1, code_id0, code_id1);
}

extern "C" __global__ void __launch_bounds__(256, 4) k_muse_fitq2_t3p5_gemv_m1_pair(
    const uint32_t* __restrict__ tiles0, const float* __restrict__ s_eff0,
    const uint32_t* __restrict__ tiles1, const float* __restrict__ s_eff1,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    float* __restrict__ y_out,
    int32_t N0, int32_t N1, int32_t K_pad,
    int32_t dst_col_off0, int32_t dst_col_off1,
    int32_t code_id0, int32_t code_id1) {
  muse_fitq2_gemv_m1_pair_entry<3, 3>(
      tiles0, s_eff0, tiles1, s_eff1, x_q8, x_ds, y_out,
      N0, N1, K_pad, dst_col_off0, dst_col_off1, code_id0, code_id1);
}

extern "C" __global__ void __launch_bounds__(256, 4) k_muse_fitq2_t3p5_t2_gemv_m1_pair(
    const uint32_t* __restrict__ tiles0, const float* __restrict__ s_eff0,
    const uint32_t* __restrict__ tiles1, const float* __restrict__ s_eff1,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    float* __restrict__ y_out,
    int32_t N0, int32_t N1, int32_t K_pad,
    int32_t dst_col_off0, int32_t dst_col_off1,
    int32_t code_id0, int32_t code_id1) {
  muse_fitq2_gemv_m1_pair_entry<3, 0>(
      tiles0, s_eff0, tiles1, s_eff1, x_q8, x_ds, y_out,
      N0, N1, K_pad, dst_col_off0, dst_col_off1, code_id0, code_id1);
}

#if defined(__CUDACC__)
extern "C" __global__ void __launch_bounds__(256, 2) k_muse_fitq2_gemv_m1_pair(
#else
extern "C" __global__ void __launch_bounds__(256, 4) k_muse_fitq2_gemv_m1_pair(
#endif
    const uint32_t* __restrict__ tiles0, const float* __restrict__ s_eff0,
    const uint32_t* __restrict__ tiles1, const float* __restrict__ s_eff1,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    float* __restrict__ y_out,
    int32_t N0, int32_t N1, int32_t K_pad,
    int32_t dst_col_off0, int32_t dst_col_off1,
    int32_t code_id0, int32_t code_id1) {
  muse_fitq2_gemv_m1_pair_entry<-1, -1>(
      tiles0, s_eff0, tiles1, s_eff1, x_q8, x_ds, y_out,
      N0, N1, K_pad, dst_col_off0, dst_col_off1, code_id0, code_id1);
}

// 4. M > 1 Zero-LDS IU8 WMMA (M_TILES = 1 [M<=16], 2 [M<=32], 4 [M<=64]) + blockIdx.z Split-K.
//    Accumulates exact int32 across all 8 tiles (128 K-cols), rescales to FP32 ONCE per 128 cols!
template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_rescale_ksup_tile(
    const float2* __restrict__ sXds,
    int32_t m_off,
    int32_t lhi,
    const kps::keel::gpu_compat::i32_vec8_t& iacc,
    kps::keel::gpu_compat::f32_vec8_t& acc) noexcept {
  constexpr float kBias = (CODE_ID == 3 || CODE_ID == 4) ? 0.0f : kps::keel::muse_fitq2::kSyAvBiasI8;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const float2 ds = sXds[m_off + kps::keel::gpu_compat::wmma_row_off(lhi, k)];
    if constexpr (CODE_ID == 3 || CODE_ID == 4) {
      acc[k] = fmaf(ds.x, static_cast<float>(iacc[k]), acc[k]);
    } else {
      acc[k] = fmaf(ds.x, static_cast<float>(iacc[k]), fmaf(kBias, ds.y, acc[k]));
    }
  }
}

#if !defined(__CUDACC__)
// Pure LDS workgroup barrier: syncs wave LDS reads/writes without flushing global L1/SE caches
// or stalling in-flight overlapped global weight/activation prefetches.
__device__ __forceinline__ __attribute__((convergent)) void muse_fitq2_lds_barrier() noexcept {
  kps::keel::gpu_compat::lds_barrier();
}

// Bijective M-grouped grid swizzle (8 M-tiles per N-column) so concurrent workgroups share
// N-tile weights in L2 / Infinity Cache rather than streaming all N columns before M reuse.
__device__ __forceinline__ void muse_fitq2_swizzle_grid(int32_t& bx, int32_t& by) noexcept {
  const uint32_t gx = gridDim.x;
  const uint32_t gy = gridDim.y;
  if (gy <= 1u) {
    bx = static_cast<int32_t>(blockIdx.x);
    by = static_cast<int32_t>(blockIdx.y);
    return;
  }
  const uint32_t lin = blockIdx.y * gx + blockIdx.x;
  constexpr uint32_t kGrp = 8u;
  const uint32_t stripe_w = gx * kGrp;
  const uint32_t stripe = lin / stripe_w;
  const uint32_t rem = lin - stripe * stripe_w;
  const uint32_t m_cnt = min(kGrp, gy - stripe * kGrp);
  bx = static_cast<int32_t>(rem / m_cnt);
  by = static_cast<int32_t>(stripe * kGrp + (rem % m_cnt));
}

__device__ __forceinline__ uint32_t muse_fitq2_extract_3w(
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t off) noexcept {
  const uint32_t hi = (off >= 32u) ? ((off >= 64u) ? w2 : w1) : w0;
  const uint32_t lo = (off >= 32u) ? w2 : w1;
  const uint32_t bo = off & 31u;
  return (bo == 0u) ? hi : __builtin_amdgcn_alignbit(hi, lo, 32u - bo);
}

__device__ __forceinline__ uint32_t muse_fitq2_syav_i8x4(uint32_t st, uint32_t p) noexcept {
  const uint32_t kt = (p == 0u) ? 0x229C08B7u : (p == 1u) ? 0x1721C301u : (p == 2u) ? 0x1CBE79B1u : 0xEF93FDEDu;
  return muse_fitq2_syav_kt_i8x4(st, kt);
}

// Low 32 bits of x * k for a 24-bit x. On gfx11 v_mul_lo_u32 takes 4 cycles, and two 24-bit multiplies and a shift take 3; both
// ignore x's top byte. Written out because the compiler folds the halves back into v_mul_lo_u32. On gfx12 v_mul_lo_u32 is faster.
__device__ __forceinline__ uint32_t muse_fitq2_mul_x24(uint32_t x, uint32_t k) noexcept {
#if !ANNUL_AMD_GFX12
  uint32_t top, out;
  asm("v_mul_u32_u24_e64 %0, %1, %2" : "=v"(top) : "v"(x), "r"(k >> 24u));
  top <<= 24u;
  asm("v_mad_u32_u24 %0, %1, %2, %3" : "=v"(out) : "v"(x), "r"(k), "v"(top));
  return out;
#else
  return x * k;
#endif
}

__device__ __forceinline__ uint32_t muse_fitq2_t1p5_k0_u8x4(uint32_t x_c, uint32_t k0) noexcept {
  const uint32_t A = muse_fitq2_mul_x24(x_c, k0);
  return (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t muse_fitq2_t3p5_k0_u8x4(uint32_t x_c, uint32_t wf_shifted, uint32_t k0) noexcept {
  const uint32_t c = muse_fitq2_t1p5_k0_u8x4(x_c, k0);
  const uint32_t f = wf_shifted & 0x03030303u;
  return c + (f << 2u);
}

// Fast 2-word bit-window unpack for t3p5 (CODE_ID == 3):
// sb0 = (24*r + 366) % 384 => bo0 is always in {6, 14, 22, 30} (never 0).
// Pre-aligning the 42-bit window into (a, b) once eliminates 4x extract_3w branches/shifts.
__device__ __forceinline__ void muse_fitq2_t3p5_unpack4_lds(
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t bo0,
    uint32_t& x0,
    uint32_t& x1,
    uint32_t& x2,
    uint32_t& x3) noexcept {
  const uint32_t sh = 32u - bo0;
  const uint32_t a = __builtin_amdgcn_alignbit(w0, w1, sh);
  const uint32_t b = __builtin_amdgcn_alignbit(w1, w2, sh);
#if !ANNUL_AMD_GFX12
  // The 24-bit multiplies that follow ignore the top byte, so the windows need no mask.
  x0 = a >> 8u;
  x1 = a >> 2u;
  x2 = __builtin_amdgcn_alignbit(a, b, 28u);
  x3 = __builtin_amdgcn_alignbit(a, b, 22u);
#else
  x0 = a >> 8u;
  x1 = (a >> 2u) & 0x00FFFFFFu;
  x2 = __builtin_amdgcn_alignbit(a, b, 20u) >> 8u;
  x3 = __builtin_amdgcn_alignbit(a, b, 14u) >> 8u;
#endif
}

#if ANNUL_AMD_GFX12
__device__ __forceinline__ void muse_fitq2_t3p5_unpack2_half_lds(
    uint32_t w0,
    uint32_t w1,
    const uint32_t* __restrict__ tw,
    uint32_t i2,
    uint32_t bo0,
    bool hi,
    uint32_t& xc_a,
    uint32_t& xc_b) noexcept {
  const uint32_t sh = 32u - bo0;
  const uint32_t a = __builtin_amdgcn_alignbit(w0, w1, sh);
  if (!hi) {
    xc_a = a >> 8u;
    xc_b = (a >> 2u) & 0x00FFFFFFu;
  } else {
    const uint32_t b = __builtin_amdgcn_alignbit(w1, tw[i2], sh);
    xc_a = __builtin_amdgcn_alignbit(a, b, 20u) >> 8u;
    xc_b = __builtin_amdgcn_alignbit(a, b, 14u) >> 8u;
  }
}
#endif

__device__ __forceinline__ uint32_t muse_fitq2_t3p5_k0_i8x4(uint32_t x_c, uint32_t wf_shifted, uint32_t k0) noexcept {
  const uint32_t u = muse_fitq2_t3p5_k0_u8x4(x_c, wf_shifted, k0);
  return (u + 0x6B6B6B6Bu) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t muse_fitq2_t3p5_i8x4(uint32_t x_c, uint32_t wf, uint32_t p) noexcept {
  const uint32_t k0 = (p == 0u) ? 0xA4B0A0D3u : (p == 1u) ? 0x56A38BFBu : (p == 2u) ? 0x67BC822Du : 0xED744423u;
  return muse_fitq2_t3p5_k0_i8x4(x_c, wf >> (p << 1u), k0);
}

__device__ __forceinline__ uint32_t muse_fitq2_t1p5_k0_i8x4(uint32_t x_c, uint32_t k0) noexcept {
  return (muse_fitq2_t1p5_k0_u8x4(x_c, k0) + 0x71717171u) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t muse_fitq2_t1p5_i8x4(uint32_t x_c, uint32_t p) noexcept {
  const uint32_t k0 = (p == 0u) ? 0xA4B0A0D3u : (p == 1u) ? 0x56A38BFBu : (p == 2u) ? 0x67BC822Du : 0xED744423u;
  return muse_fitq2_t1p5_k0_i8x4(x_c, k0);
}

template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_row_window_params(
    uint32_t r,
    uint32_t& i0,
    uint32_t& i1,
    uint32_t& i2,
    uint32_t& bo0) noexcept {
  if constexpr (CODE_ID == 3 || CODE_ID == 4) {
    const uint32_t sb0 = (24u * r + 366u) % 384u;
    i0 = sb0 >> 5;
    i1 = (i0 + 1u == 12u) ? 0u : (i0 + 1u);
    i2 = (i1 + 1u == 12u) ? 0u : (i1 + 1u);
    bo0 = sb0 & 31u;
  } else {
    constexpr uint32_t kS = (CODE_ID == 0) ? 8u : (CODE_ID == 1) ? 10u : 12u;
    constexpr uint32_t W = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : 24u;
    constexpr uint32_t kTotalBits = 64u * kS;
    const uint32_t sb0 = (4u * r * kS + kS + kTotalBits - 32u) % kTotalBits;
    i0 = sb0 >> 5;
    i1 = (i0 + 1u == W) ? 0u : (i0 + 1u);
    i2 = (i1 + 1u == W) ? 0u : (i1 + 1u);
    bo0 = sb0 & 31u;
  }
}

// Zero-bpermute wave-private LDS tile decoder: reads <= 3 ring words (+ fine word for t3p5)
// from wave-private sW_raw loaded via coalesced global_load_b128 bursts, unpacks via v_alignbit_b32.
template <int CODE_ID>
__device__ __forceinline__ kps::keel::gpu_compat::i32_vec4_t muse_fitq2_decode_row16_i8_lds(
    const uint32_t* __restrict__ tw,
    uint32_t r,
    uint32_t i0,
    uint32_t i1,
    uint32_t i2,
    uint32_t bo0) noexcept {
  kps::keel::gpu_compat::i32_vec4_t b;
  const uint32_t w0 = tw[i0];
  const uint32_t w1 = tw[i1];
  if constexpr (CODE_ID == 0) {
    (void)r;
    (void)i2;
    (void)bo0;
    b[0] = static_cast<int32_t>(muse_fitq2_syav_i8x4(__builtin_amdgcn_alignbit(w0, w1, 24u), 0u));
    b[1] = static_cast<int32_t>(muse_fitq2_syav_i8x4(__builtin_amdgcn_alignbit(w0, w1, 16u), 1u));
    b[2] = static_cast<int32_t>(muse_fitq2_syav_i8x4(__builtin_amdgcn_alignbit(w0, w1, 8u), 2u));
    b[3] = static_cast<int32_t>(muse_fitq2_syav_i8x4(w1, 3u));
  } else if constexpr (CODE_ID == 1) {
    (void)r;
    const uint32_t w2 = tw[i2];
    b[0] = static_cast<int32_t>(muse_fitq2_syav_i8x4(muse_fitq2_extract_3w(w0, w1, w2, bo0), 0u));
    b[1] = static_cast<int32_t>(muse_fitq2_syav_i8x4(muse_fitq2_extract_3w(w0, w1, w2, bo0 + 10u), 1u));
    b[2] = static_cast<int32_t>(muse_fitq2_syav_i8x4(muse_fitq2_extract_3w(w0, w1, w2, bo0 + 20u), 2u));
    b[3] = static_cast<int32_t>(muse_fitq2_syav_i8x4(muse_fitq2_extract_3w(w0, w1, w2, bo0 + 30u), 3u));
  } else if constexpr (CODE_ID == 2) {
    (void)bo0;
    const uint32_t w2 = tw[i2];
    const bool odd = (r & 1u) != 0u;
    const uint32_t st0 = __builtin_amdgcn_alignbit(w0, w1, odd ? 4u : 20u);
    const uint32_t st1 = __builtin_amdgcn_alignbit(odd ? w1 : w0, odd ? w2 : w1, odd ? 24u : 8u);
    const uint32_t st2 = __builtin_amdgcn_alignbit(w1, w2, odd ? 12u : 28u);
    const uint32_t st3 = __builtin_amdgcn_alignbit(w1, w2, odd ? 0u : 16u);
    b[0] = static_cast<int32_t>(muse_fitq2_syav_i8x4(st0, 0u));
    b[1] = static_cast<int32_t>(muse_fitq2_syav_i8x4(st1, 1u));
    b[2] = static_cast<int32_t>(muse_fitq2_syav_i8x4(st2, 2u));
    b[3] = static_cast<int32_t>(muse_fitq2_syav_i8x4(st3, 3u));
  } else if constexpr (CODE_ID == 3) {
    const uint32_t w2 = tw[i2];
    const uint32_t wf = tw[12u + r];
    uint32_t x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
    muse_fitq2_t3p5_unpack4_lds(w0, w1, w2, bo0, x0, x1, x2, x3);
    b[0] = static_cast<int32_t>(muse_fitq2_t3p5_i8x4(x0, wf, 0u));
    b[1] = static_cast<int32_t>(muse_fitq2_t3p5_i8x4(x1, wf, 1u));
    b[2] = static_cast<int32_t>(muse_fitq2_t3p5_i8x4(x2, wf, 2u));
    b[3] = static_cast<int32_t>(muse_fitq2_t3p5_i8x4(x3, wf, 3u));
  } else {
    (void)r;
    const uint32_t w2 = tw[i2];
    uint32_t x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
    muse_fitq2_t3p5_unpack4_lds(w0, w1, w2, bo0, x0, x1, x2, x3);
    b[0] = static_cast<int32_t>(muse_fitq2_t1p5_i8x4(x0, 0u));
    b[1] = static_cast<int32_t>(muse_fitq2_t1p5_i8x4(x1, 1u));
    b[2] = static_cast<int32_t>(muse_fitq2_t1p5_i8x4(x2, 2u));
    b[3] = static_cast<int32_t>(muse_fitq2_t1p5_i8x4(x3, 3u));
  }
  return b;
}

#if ANNUL_AMD_GFX12
// RDNA4 (gfx12) half-wave decoder: lhi==0 decodes p=0,1 (low 8 int8s); lhi==1 decodes p=2,3 (high 8 int8s).
// Cuts v_mul_lo_u32, v_alignbit_b32, and decode VALU in half per S-tile to match gfx12 WMMA operand layout.
template <int CODE_ID>
__device__ __forceinline__ uint2 muse_fitq2_decode_row16_half_i8_lds(
    const uint32_t* __restrict__ tw,
    uint32_t r,
    int32_t lhi,
    uint32_t i0,
    uint32_t i1,
    uint32_t i2,
    uint32_t bo0) noexcept {
  const bool hi = (lhi != 0);
  const uint32_t w0 = tw[i0];
  const uint32_t w1 = tw[i1];
  if constexpr (CODE_ID == 0) {
    (void)r;
    (void)i2;
    (void)bo0;
    const uint32_t st_a = __builtin_amdgcn_alignbit(w0, w1, hi ? 8u : 24u);
    const uint32_t st_b = hi ? w1 : __builtin_amdgcn_alignbit(w0, w1, 16u);
    const uint32_t kt_a = hi ? 0x1CBE79B1u : 0x229C08B7u;
    const uint32_t kt_b = hi ? 0xEF93FDEDu : 0x1721C301u;
    return make_uint2(muse_fitq2_syav_kt_i8x4(st_a, kt_a), muse_fitq2_syav_kt_i8x4(st_b, kt_b));
  } else if constexpr (CODE_ID == 1) {
    (void)r;
    const uint32_t w2 = tw[i2];
    const uint32_t p_off = hi ? 20u : 0u;
    const uint32_t st_a = muse_fitq2_extract_3w(w0, w1, w2, bo0 + p_off);
    const uint32_t st_b = muse_fitq2_extract_3w(w0, w1, w2, bo0 + p_off + 10u);
    const uint32_t kt_a = hi ? 0x1CBE79B1u : 0x229C08B7u;
    const uint32_t kt_b = hi ? 0xEF93FDEDu : 0x1721C301u;
    return make_uint2(muse_fitq2_syav_kt_i8x4(st_a, kt_a), muse_fitq2_syav_kt_i8x4(st_b, kt_b));
  } else if constexpr (CODE_ID == 2) {
    (void)bo0;
    const uint32_t w2 = tw[i2];
    const bool odd = (r & 1u) != 0u;
    const uint32_t st_a = __builtin_amdgcn_alignbit(
        hi ? w1 : w0, hi ? w2 : w1,
        hi ? (odd ? 12u : 28u) : (odd ? 4u : 20u));
    const uint32_t sb_hi = (hi || odd) ? w1 : w0;
    const uint32_t sb_lo = (hi || odd) ? w2 : w1;
    const uint32_t sb_sh = hi ? (odd ? 0u : 16u) : (odd ? 24u : 8u);
    const uint32_t st_b = __builtin_amdgcn_alignbit(sb_hi, sb_lo, sb_sh);
    const uint32_t kt_a = hi ? 0x1CBE79B1u : 0x229C08B7u;
    const uint32_t kt_b = hi ? 0xEF93FDEDu : 0x1721C301u;
    return make_uint2(muse_fitq2_syav_kt_i8x4(st_a, kt_a), muse_fitq2_syav_kt_i8x4(st_b, kt_b));
  } else if constexpr (CODE_ID == 3) {
    const uint32_t wf = tw[12u + r];
    const uint32_t wf_sh = hi ? 4u : 0u;
    uint32_t xc_a = 0u, xc_b = 0u;
    muse_fitq2_t3p5_unpack2_half_lds(w0, w1, tw, i2, bo0, hi, xc_a, xc_b);
    const uint32_t k0_a = hi ? 0x67BC822Du : 0xA4B0A0D3u;
    const uint32_t k0_b = hi ? 0xED744423u : 0x56A38BFBu;
    return make_uint2(
        muse_fitq2_t3p5_k0_i8x4(xc_a, wf >> wf_sh, k0_a),
        muse_fitq2_t3p5_k0_i8x4(xc_b, wf >> (wf_sh + 2u), k0_b));
  } else {
    (void)r;
    uint32_t xc_a = 0u, xc_b = 0u;
    muse_fitq2_t3p5_unpack2_half_lds(w0, w1, tw, i2, bo0, hi, xc_a, xc_b);
    const uint32_t k0_a = hi ? 0x67BC822Du : 0xA4B0A0D3u;
    const uint32_t k0_b = hi ? 0xED744423u : 0x56A38BFBu;
    return make_uint2(
        muse_fitq2_t1p5_k0_i8x4(xc_a, k0_a),
        muse_fitq2_t1p5_k0_i8x4(xc_b, k0_b));
  }
}
#endif

// Decode TWO consecutive S-tiles (S0, S0+1) in ONE decode per lane:
// lhi==0 decodes S0, lhi==1 decodes S0+1, then swaps across half-waves via 1-cycle v_permlanex16_b32!
template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_decode_pair_i8_lds(
    const uint32_t* __restrict__ w_raw,
    int32_t S0,
    uint32_t l16,
    int32_t lhi,
    uint32_t i0,
    uint32_t i1,
    uint32_t i2,
    uint32_t bo0,
    kps::keel::gpu_compat::i32_vec4_t& b_even,
    kps::keel::gpu_compat::i32_vec4_t& b_odd) noexcept {
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u;
  const kps::keel::gpu_compat::i32_vec4_t my_b = muse_fitq2_decode_row16_i8_lds<CODE_ID>(
      w_raw + static_cast<size_t>(S0 + lhi) * kTW, l16, i0, i1, i2, bo0);
  kps::keel::gpu_compat::i32_vec4_t peer_b;
  peer_b[0] = __builtin_amdgcn_permlanex16(my_b[0], my_b[0], 0x76543210u, 0xFEDCBA98u, false, false);
  peer_b[1] = __builtin_amdgcn_permlanex16(my_b[1], my_b[1], 0x76543210u, 0xFEDCBA98u, false, false);
  peer_b[2] = __builtin_amdgcn_permlanex16(my_b[2], my_b[2], 0x76543210u, 0xFEDCBA98u, false, false);
  peer_b[3] = __builtin_amdgcn_permlanex16(my_b[3], my_b[3], 0x76543210u, 0xFEDCBA98u, false, false);
  const bool hi = (lhi != 0);
  b_even[0] = hi ? peer_b[0] : my_b[0];
  b_even[1] = hi ? peer_b[1] : my_b[1];
  b_even[2] = hi ? peer_b[2] : my_b[2];
  b_even[3] = hi ? peer_b[3] : my_b[3];
  b_odd[0]  = hi ? my_b[0] : peer_b[0];
  b_odd[1]  = hi ? my_b[1] : peer_b[1];
  b_odd[2]  = hi ? my_b[2] : peer_b[2];
  b_odd[3]  = hi ? my_b[3] : peer_b[3];
}

template <int M_TILES>
__device__ __forceinline__ void muse_fitq2_wmma_mstep(
    const uint4 (*sXq_cur)[8],
    int32_t r0,
    int32_t col_swz,
    const kps::keel::gpu_compat::i32_vec4_t& b_vec,
    kps::keel::gpu_compat::i32_vec8_t& ia0,
    kps::keel::gpu_compat::i32_vec8_t& ia1,
    kps::keel::gpu_compat::i32_vec8_t& ia2,
    kps::keel::gpu_compat::i32_vec8_t& ia3) noexcept {
  using kps::keel::gpu_compat::i32_vec4_t;
  {
    const uint4 u = sXq_cur[r0][col_swz];
    const i32_vec4_t a0 = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                           static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
    ia0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b_vec, ia0);
  }
  if constexpr (M_TILES >= 2) {
    const uint4 u = sXq_cur[r0 + 16][col_swz];
    const i32_vec4_t a1 = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                           static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
    ia1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b_vec, ia1);
  }
  if constexpr (M_TILES >= 4) {
    {
      const uint4 u = sXq_cur[r0 + 32][col_swz];
      const i32_vec4_t a2 = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                             static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
      ia2 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a2, b_vec, ia2);
    }
    {
      const uint4 u = sXq_cur[r0 + 48][col_swz];
      const i32_vec4_t a3 = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                             static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
      ia3 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a3, b_vec, ia3);
    }
  }
}

#if ANNUL_AMD_GFX12
// t3p5 unpack for one gfx12 lane, with everything that never changes taken out of the loop. The two 24-bit windows a lane
// needs span 30 bits, so from the lane's own start bit they always sit in two words: no branch on the half, no third word.
struct MuseFitq2T3p5Lane {
  uint32_t j0, j1, sh, fine, rot_a, shr_b, ka, kb;
  __device__ __forceinline__ MuseFitq2T3p5Lane(uint32_t r, int32_t lhi) noexcept {
    const bool hi = (lhi != 0);
    const uint32_t sb = (24u * r + (hi ? 378u : 366u)) % 384u;  // sb & 31 is never 0
    j0 = sb >> 5;
    j1 = (j0 + 1u == 12u) ? 0u : (j0 + 1u);
    sh = 32u - (sb & 31u);
    fine = 12u + r;
    rot_a = hi ? 2u : 30u;
    shr_b = hi ? 4u : 0u;
    ka = hi ? 0x67BC822Du : 0xA4B0A0D3u;
    kb = hi ? 0xED744423u : 0x56A38BFBu;
  }
  // Eight weights as codes in [0, 42]; signed 8-bit is the code minus 21.
  static __device__ __forceinline__ uint32_t codes(uint32_t a, uint32_t f) noexcept {
    return (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu) + (f & 0x0C0C0C0Cu);
  }
  __device__ __forceinline__ uint2 u8(const uint32_t* __restrict__ tw) const noexcept {
    const uint32_t a = __builtin_amdgcn_alignbit(tw[j0], tw[j1], sh);
    const uint32_t wf = tw[fine];
    return make_uint2(codes((a >> 8u) * ka, __builtin_amdgcn_alignbit(wf, wf, rot_a)),
                      codes(((a >> 2u) & 0x00FFFFFFu) * kb, wf >> shr_b));
  }
  __device__ __forceinline__ uint2 i8(const uint32_t* __restrict__ tw) const noexcept {
    const uint2 u = u8(tw);
    return make_uint2((u.x + 0x6B6B6B6Bu) ^ 0x80808080u, (u.y + 0x6B6B6B6Bu) ^ 0x80808080u);
  }
};
#endif

template <int CODE_ID, int M_TILES, int UNROLL_S = 8>
__device__ __forceinline__ void muse_fitq2_wmma_ksup_compute_amd(
    const uint4 (*sXq_cur)[8],
    const float2* __restrict__ sXds_cur,
    const uint32_t* __restrict__ w_raw,
    int32_t l16,
    int32_t lhi,
    uint32_t i0,
    uint32_t i1,
    uint32_t i2,
    uint32_t bo0,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3) noexcept {
  using kps::keel::gpu_compat::i32_vec2_t;
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  i32_vec8_t ia0 = {0, 0, 0, 0, 0, 0, 0, 0};
  i32_vec8_t ia1 = {0, 0, 0, 0, 0, 0, 0, 0};
  i32_vec8_t ia2 = {0, 0, 0, 0, 0, 0, 0, 0};
  i32_vec8_t ia3 = {0, 0, 0, 0, 0, 0, 0, 0};
#if ANNUL_AMD_GFX12
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u;
  const int32_t l7 = l16 & 7;
  const MuseFitq2T3p5Lane t3p5(static_cast<uint32_t>(l16), lhi);
  auto step_s = [&](int32_t S) __attribute__((always_inline)) {
    const uint32_t* __restrict__ tw = w_raw + static_cast<size_t>(S) * kTW;
    uint2 bh;
    if constexpr (CODE_ID == 3) {
      bh = t3p5.i8(tw);
    } else {
      bh = muse_fitq2_decode_row16_half_i8_lds<CODE_ID>(tw, static_cast<uint32_t>(l16), lhi, i0, i1, i2, bo0);
    }
    const i32_vec2_t bv = {static_cast<int32_t>(bh.x), static_cast<int32_t>(bh.y)};
    const int32_t col_swz = S ^ l7;
    {
      const uint2 ah = reinterpret_cast<const uint2*>(&sXq_cur[l16][col_swz])[lhi];
      const i32_vec2_t av = {static_cast<int32_t>(ah.x), static_cast<int32_t>(ah.y)};
      ia0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, ia0, false);
    }
    if constexpr (M_TILES >= 2) {
      const uint2 ah = reinterpret_cast<const uint2*>(&sXq_cur[l16 + 16][col_swz])[lhi];
      const i32_vec2_t av = {static_cast<int32_t>(ah.x), static_cast<int32_t>(ah.y)};
      ia1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, ia1, false);
    }
    if constexpr (M_TILES >= 4) {
      {
        const uint2 ah = reinterpret_cast<const uint2*>(&sXq_cur[l16 + 32][col_swz])[lhi];
        const i32_vec2_t av = {static_cast<int32_t>(ah.x), static_cast<int32_t>(ah.y)};
        ia2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, ia2, false);
      }
      {
        const uint2 ah = reinterpret_cast<const uint2*>(&sXq_cur[l16 + 48][col_swz])[lhi];
        const i32_vec2_t av = {static_cast<int32_t>(ah.x), static_cast<int32_t>(ah.y)};
        ia3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, ia3, false);
      }
    }
  };
  if constexpr (UNROLL_S >= 8) {
#pragma unroll
    for (int32_t S = 0; S < 8; ++S) step_s(S);
  } else if constexpr (UNROLL_S >= 4) {
#pragma unroll 4
    for (int32_t S = 0; S < 8; ++S) step_s(S);
  } else if constexpr (UNROLL_S >= 2) {
#pragma unroll 2
    for (int32_t S = 0; S < 8; ++S) step_s(S);
  } else {
#pragma unroll 1
    for (int32_t S = 0; S < 8; ++S) step_s(S);
  }
#else
#pragma unroll 1
  for (int32_t sp = 0; sp < 4; ++sp) {
    const int32_t S0 = sp << 1;
    i32_vec4_t b_even, b_odd;
    muse_fitq2_decode_pair_i8_lds<CODE_ID>(
        w_raw, S0, static_cast<uint32_t>(l16), lhi, i0, i1, i2, bo0, b_even, b_odd);
    muse_fitq2_wmma_mstep<M_TILES>(sXq_cur, l16, S0 ^ (l16 & 7), b_even, ia0, ia1, ia2, ia3);
    muse_fitq2_wmma_mstep<M_TILES>(sXq_cur, l16, (S0 + 1) ^ (l16 & 7), b_odd, ia0, ia1, ia2, ia3);
  }
#endif
  muse_fitq2_rescale_ksup_tile<CODE_ID>(sXds_cur, 0, lhi, ia0, acc0);
  if constexpr (M_TILES >= 2) {
    muse_fitq2_rescale_ksup_tile<CODE_ID>(sXds_cur, 16, lhi, ia1, acc1);
  }
  if constexpr (M_TILES >= 4) {
    muse_fitq2_rescale_ksup_tile<CODE_ID>(sXds_cur, 32, lhi, ia2, acc2);
    muse_fitq2_rescale_ksup_tile<CODE_ID>(sXds_cur, 48, lhi, ia3, acc3);
  }
}

template <int CODE_ID, int M_TILES, int STAGES>
__device__ __forceinline__ void muse_fitq2_wmma_ksup_body_amd(
    const uint32_t* __restrict__ row_tiles,
    bool has_row,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    uint4 (*sXq)[M_TILES * 16][8],
    float2 (*sXds)[M_TILES * 16],
    uint32_t* __restrict__ w_raw,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    int32_t tid,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3) noexcept {
  if (ks_beg >= ks_end) return;
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u;
  constexpr int32_t kExtraV4 = (CODE_ID == 0 || CODE_ID == 4) ? 0 : (CODE_ID == 1) ? 8 : (CODE_ID == 2) ? 16 : 24;
  constexpr int32_t kMRows = M_TILES * 16;
  constexpr int32_t kLoadIters = kMRows / 16;
  const int32_t c8 = tid & 7;
  const int32_t mr0 = tid >> 3;
  uint32_t i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
  muse_fitq2_row_window_params<CODE_ID>(static_cast<uint32_t>(l16), i0, i1, i2, bo0);

  const uint32_t* __restrict__ tptr = row_tiles + static_cast<size_t>(ks_beg * 8) * kTW;
  uint4* __restrict__ w_raw4 = reinterpret_cast<uint4*>(w_raw);

  auto load_w_burst = [&](const uint32_t* __restrict__ p, uint4& o0, uint4& o1) __attribute__((always_inline)) {
    const uint4* __restrict__ p4 = reinterpret_cast<const uint4*>(p);
    if constexpr (CODE_ID == 4) {
      if (lane < 24) o0 = p4[lane];
    } else {
      o0 = p4[lane];
      if constexpr (kExtraV4 > 0) {
        if (lane < kExtraV4) o1 = p4[32 + lane];
      }
    }
  };
  auto store_w_burst = [&](const uint4& v0, const uint4& v1) __attribute__((always_inline)) {
    if constexpr (CODE_ID == 4) {
      if (lane < 24) w_raw4[lane] = v0;
    } else {
      w_raw4[lane] = v0;
      if constexpr (kExtraV4 > 0) {
        if (lane < kExtraV4) w_raw4[32 + lane] = v1;
      }
    }
  };

  if constexpr (STAGES == 2) {
    {
      const int32_t gk0 = (ks_beg << 7) + (c8 << 4);
#pragma unroll
      for (int32_t mi = 0; mi < kLoadIters; ++mi) {
        const int32_t mr = mr0 + (mi << 4);
        sXq[0][mr][c8 ^ (mr & 7)] = (mr < m_rem)
            ? *reinterpret_cast<const uint4*>(
                  x_q8 + static_cast<size_t>(m_base + mr) * static_cast<size_t>(K_pad) + gk0)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      if (tid < kMRows) {
        sXds[0][tid] = (tid < m_rem)
            ? x_ds[static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_ksup) + ks_beg]
            : make_float2(0.0f, 0.0f);
      }
    }
    if (has_row) {
      uint4 pf0 = make_uint4(0u, 0u, 0u, 0u), pf1 = make_uint4(0u, 0u, 0u, 0u);
      load_w_burst(tptr, pf0, pf1);
      store_w_burst(pf0, pf1);
    }
    muse_fitq2_lds_barrier();

#pragma unroll 1
    for (int32_t ks = ks_beg; ks < ks_end; ++ks) {
      const int32_t cur = (ks - ks_beg) & 1;
      const int32_t nxt = cur ^ 1;
      const bool has_next = (ks + 1 < ks_end);

      uint4 x_pf[kLoadIters];
      float2 xds_pf = make_float2(0.0f, 0.0f);
      uint4 pf0 = make_uint4(0u, 0u, 0u, 0u), pf1 = make_uint4(0u, 0u, 0u, 0u);
      if (has_next) {
        const int32_t gk_n = ((ks + 1) << 7) + (c8 << 4);
#pragma unroll
        for (int32_t mi = 0; mi < kLoadIters; ++mi) {
          const int32_t mr = mr0 + (mi << 4);
          x_pf[mi] = (mr < m_rem)
              ? *reinterpret_cast<const uint4*>(
                    x_q8 + static_cast<size_t>(m_base + mr) * static_cast<size_t>(K_pad) + gk_n)
              : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < kMRows) {
          xds_pf = (tid < m_rem)
              ? x_ds[static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_ksup) + (ks + 1)]
              : make_float2(0.0f, 0.0f);
        }
        if (has_row) {
          tptr += static_cast<size_t>(8) * kTW;
          load_w_burst(tptr, pf0, pf1);
        }
      }

      if (has_row) {
        muse_fitq2_wmma_ksup_compute_amd<CODE_ID, M_TILES, (M_TILES >= 4 ? 1 : 8)>(
            sXq[cur], sXds[cur], w_raw, l16, lhi, i0, i1, i2, bo0, acc0, acc1, acc2, acc3);
      }

      if (has_next) {
#pragma unroll
        for (int32_t mi = 0; mi < kLoadIters; ++mi) {
          const int32_t mr = mr0 + (mi << 4);
          sXq[nxt][mr][c8 ^ (mr & 7)] = x_pf[mi];
        }
        if (tid < kMRows) sXds[nxt][tid] = xds_pf;
        if (has_row) store_w_burst(pf0, pf1);
        muse_fitq2_lds_barrier();
      }
    }
  } else {
    // STAGES == 1 (M_TILES=4 -> 12 KiB LDS -> 4 WGs/CU = 8 waves/SIMD): prefetch ks+1 weights into registers.
    uint4 pf0 = make_uint4(0u, 0u, 0u, 0u), pf1 = make_uint4(0u, 0u, 0u, 0u);
    if (has_row) load_w_burst(tptr, pf0, pf1);

#pragma unroll 1
    for (int32_t ks = ks_beg; ks < ks_end; ++ks) {
      const bool has_next = (ks + 1 < ks_end);
      const int32_t gk = (ks << 7) + (c8 << 4);
#pragma unroll
      for (int32_t mi = 0; mi < kLoadIters; ++mi) {
        const int32_t mr = mr0 + (mi << 4);
        sXq[0][mr][c8 ^ (mr & 7)] = (mr < m_rem)
            ? *reinterpret_cast<const uint4*>(
                  x_q8 + static_cast<size_t>(m_base + mr) * static_cast<size_t>(K_pad) + gk)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      if (tid < kMRows) {
        sXds[0][tid] = (tid < m_rem)
            ? x_ds[static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_ksup) + ks]
            : make_float2(0.0f, 0.0f);
      }
      if (has_row) store_w_burst(pf0, pf1);
      muse_fitq2_lds_barrier();

      if (has_row) {
        if (has_next) {
          tptr += static_cast<size_t>(8) * kTW;
          load_w_burst(tptr, pf0, pf1);
        }
        muse_fitq2_wmma_ksup_compute_amd<CODE_ID, M_TILES, (M_TILES >= 4 ? 1 : 8)>(
            sXq[0], sXds[0], w_raw, l16, lhi, i0, i1, i2, bo0, acc0, acc1, acc2, acc3);
      }
      if (has_next) muse_fitq2_lds_barrier();
    }
  }
}

template <int M_TILES, int STAGES>
__device__ __forceinline__ void muse_fitq2_wmma_dispatch_amd(
    int32_t code_id,
    const uint32_t* __restrict__ row_tiles,
    bool has_row,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    uint4 (*sXq)[M_TILES * 16][8],
    float2 (*sXds)[M_TILES * 16],
    uint32_t* __restrict__ w_raw,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    int32_t tid,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3) noexcept {
  switch (code_id) {
    case 0: muse_fitq2_wmma_ksup_body_amd<0, M_TILES, STAGES>(row_tiles, has_row, x_q8, x_ds, sXq, sXds, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, lane, l16, lhi, acc0, acc1, acc2, acc3); break;
    case 1: muse_fitq2_wmma_ksup_body_amd<1, M_TILES, STAGES>(row_tiles, has_row, x_q8, x_ds, sXq, sXds, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, lane, l16, lhi, acc0, acc1, acc2, acc3); break;
    case 2: muse_fitq2_wmma_ksup_body_amd<2, M_TILES, STAGES>(row_tiles, has_row, x_q8, x_ds, sXq, sXds, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, lane, l16, lhi, acc0, acc1, acc2, acc3); break;
    case 3: muse_fitq2_wmma_ksup_body_amd<3, M_TILES, STAGES>(row_tiles, has_row, x_q8, x_ds, sXq, sXds, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, lane, l16, lhi, acc0, acc1, acc2, acc3); break;
    default: muse_fitq2_wmma_ksup_body_amd<4, M_TILES, STAGES>(row_tiles, has_row, x_q8, x_ds, sXq, sXds, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, lane, l16, lhi, acc0, acc1, acc2, acc3); break;
  }
}
#endif  // !__CUDACC__

#if defined(__CUDACC__)
template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_rescale_ksup_cuda(
    const float2* __restrict__ sXds,
    int32_t m_off,
    int32_t gid,
    const int32_t ilo[4],
    const int32_t ihi[4],
    kps::keel::gpu_compat::f32_vec8_t& acc) noexcept {
  constexpr float kBias = kps::keel::muse_fitq2::kSyAvBiasI8;
  const float2 ds0 = sXds[m_off + gid];
  const float2 ds1 = sXds[m_off + gid + 8];
  if constexpr (CODE_ID == 3 || CODE_ID == 4) {
    acc[0] = fmaf(ds0.x, static_cast<float>(ilo[0]), acc[0]);
    acc[1] = fmaf(ds0.x, static_cast<float>(ilo[1]), acc[1]);
    acc[2] = fmaf(ds1.x, static_cast<float>(ilo[2]), acc[2]);
    acc[3] = fmaf(ds1.x, static_cast<float>(ilo[3]), acc[3]);
    acc[4] = fmaf(ds0.x, static_cast<float>(ihi[0]), acc[4]);
    acc[5] = fmaf(ds0.x, static_cast<float>(ihi[1]), acc[5]);
    acc[6] = fmaf(ds1.x, static_cast<float>(ihi[2]), acc[6]);
    acc[7] = fmaf(ds1.x, static_cast<float>(ihi[3]), acc[7]);
  } else {
    const float b0 = kBias * ds0.y;
    const float b1 = kBias * ds1.y;
    acc[0] = fmaf(ds0.x, static_cast<float>(ilo[0]), acc[0] + b0);
    acc[1] = fmaf(ds0.x, static_cast<float>(ilo[1]), acc[1] + b0);
    acc[2] = fmaf(ds1.x, static_cast<float>(ilo[2]), acc[2] + b1);
    acc[3] = fmaf(ds1.x, static_cast<float>(ilo[3]), acc[3] + b1);
    acc[4] = fmaf(ds0.x, static_cast<float>(ihi[0]), acc[4] + b0);
    acc[5] = fmaf(ds0.x, static_cast<float>(ihi[1]), acc[5] + b0);
    acc[6] = fmaf(ds1.x, static_cast<float>(ihi[2]), acc[6] + b1);
    acc[7] = fmaf(ds1.x, static_cast<float>(ihi[3]), acc[7] + b1);
  }
}

__device__ __forceinline__ void muse_fitq2_mma_m16n8k32_s8(
    int32_t d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) noexcept {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void muse_fitq2_cp_async_16(
    void* smem_dst, const void* gmem_src) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(smem_addr), "l"(gmem_src) : "memory");
#else
  *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void muse_fitq2_cp_async_16_z(
    void* smem_dst, const void* gmem_src, bool pred) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int32_t src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
  *reinterpret_cast<uint4*>(smem_dst) =
      pred ? *reinterpret_cast<const uint4*>(gmem_src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void muse_fitq2_cp_async_8_z(
    void* smem_dst, const void* gmem_src, bool pred) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int32_t src_bytes = pred ? 8 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
               :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
  *reinterpret_cast<uint2*>(smem_dst) = pred ? *reinterpret_cast<const uint2*>(gmem_src) : make_uint2(0u, 0u);
#endif
}

__device__ __forceinline__ void muse_fitq2_cp_async_commit() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void muse_fitq2_cp_async_wait() noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

struct Fitq2StepParamCuda {
  uint32_t w0;
  uint32_t w1;
  uint32_t bo;
};

template <int CODE_ID>
__device__ __forceinline__ Fitq2StepParamCuda muse_fitq2_step_params_cuda(
    uint32_t r, uint32_t p) noexcept {
  const uint32_t t = (r << 2) | p;
  if constexpr (CODE_ID == 3 || CODE_ID == 4) {
    const uint32_t end_bit = (t + 1u) * 6u;
    const uint32_t start_bit = (end_bit >= 24u) ? (end_bit - 24u) : (end_bit + 360u);
    const uint32_t w0 = start_bit >> 5;
    const uint32_t w1 = (w0 + 1u == 12u) ? 0u : (w0 + 1u);
    return {w0, w1, start_bit & 31u};
  } else {
    constexpr uint32_t kS = (CODE_ID == 0) ? 8u : (CODE_ID == 1) ? 10u : 12u;
    constexpr uint32_t W = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : 24u;
    constexpr uint32_t kTotalBits = 64u * kS;
    const uint32_t end_bit = (t + 1u) * kS;
    const uint32_t start_bit = (end_bit >= 32u) ? (end_bit - 32u) : (end_bit + (kTotalBits - 32u));
    const uint32_t w0 = start_bit >> 5;
    const uint32_t w1 = (w0 + 1u == W) ? 0u : (w0 + 1u);
    return {w0, w1, start_bit & 31u};
  }
}

template <int CODE_ID>
__device__ __forceinline__ uint32_t muse_fitq2_phase_k_cuda(uint32_t p) noexcept {
  if constexpr (CODE_ID == 3 || CODE_ID == 4) {
    return (p == 0u) ? 0xA4B0A0D3u : (p == 1u) ? 0x56A38BFBu : (p == 2u) ? 0x67BC822Du : 0xED744423u;
  } else {
    return (p == 0u) ? 0x229C08B7u : (p == 1u) ? 0x1721C301u : (p == 2u) ? 0x1CBE79B1u : 0xEF93FDEDu;
  }
}

// Branchless shared-memory FITQ2 step decoder with precomputed ring offsets & shift-add SyAv.
template <int CODE_ID>
__device__ __forceinline__ uint32_t muse_fitq2_decode_step_smem_cuda(
    const uint32_t* __restrict__ tw,
    uint32_t r,
    const Fitq2StepParamCuda& sp,
    uint32_t kt,
    uint32_t fsh) noexcept {
  const uint32_t a = tw[sp.w0];
  const uint32_t b = tw[sp.w1];
  const uint32_t st = __funnelshift_l(b, a, sp.bo);
  if constexpr (CODE_ID == 3) {
    const uint32_t A = (st >> 8u) * kt;
    const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
    const uint32_t f = (tw[12u + r] >> fsh) & 0x03030303u;
    return ((c + (f << 2u)) + 0x6B6B6B6Bu) ^ 0x80808080u;
  } else if constexpr (CODE_ID == 4) {
    (void)r;
    (void)fsh;
    const uint32_t A = (st >> 8u) * kt;
    const uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
    return (c + 0x71717171u) ^ 0x80808080u;
  } else {
    (void)r;
    (void)fsh;
    const uint32_t r1 = st * kt;
    const uint32_t m = r1 & 0x87878787u;
    const uint32_t u = ((m << 4u) + m) + r1;
    return u ^ 0x80808080u;
  }
}

// One slab of 128 columns through the tensor cores. What held this back was neither memory nor arithmetic but the number of
// loads from shared memory: a processor takes 16 addresses a clock, and a thread fetched three words for every four weights
// of its own, and one for every four activations.
//
// So the columns change places. A tensor core adds up products and does not mind which column sits in which of its places
// as long as both sides agree. A thread used to take the same four columns of eight tiles. Now it takes all sixteen columns
// of two tiles, one group of four a step: four neighbouring steps of the code lie in three words, their low bits in one
// word, and their activations in two 16-byte pieces. The sums are whole numbers, so the result has the same bits.
//
// The weights stay without a sign, before their zero is taken away: what the zero adds is taken off the sums once a slab.
template <int CODE_ID>
struct Fitq2CodeCuda {
  static constexpr int32_t kWords = (CODE_ID == 0) ? 16 : (CODE_ID == 1) ? 20 : (CODE_ID == 2) ? 24 : (CODE_ID == 3) ? 28 : 12;
  static constexpr int32_t kRing = (CODE_ID == 3 || CODE_ID == 4) ? 12 : kWords;  // the words the code runs round in
  static constexpr int32_t kStep = (CODE_ID == 0) ? 8 : (CODE_ID == 1) ? 10 : (CODE_ID == 2) ? 12 : 6;  // bits a step
  static constexpr int32_t kField = (CODE_ID == 3 || CODE_ID == 4) ? 24 : 32;     // bits a step looks at
  static constexpr int32_t kRead = (CODE_ID == 2) ? 4 : 3;                        // words that hold four neighbouring steps
  static constexpr uint32_t kZero = (CODE_ID == 3) ? 21u : (CODE_ID == 4) ? 15u : 128u;
  static constexpr uint32_t kMinusZero = (kZero == 128u) ? 0x80808080u : (256u - kZero) * 0x01010101u;  // as a signed byte
};

// The words tile row r (0..15) is written in, from shared memory or straight from the card's.
template <int CODE_ID>
struct Fitq2RowWordsCuda {
  using Code = Fitq2CodeCuda<CODE_ID>;
  uint32_t raw[Code::kRead];
  uint32_t low;  // t3p5: two low bits of each weight, step c's at 2c of every byte

  __device__ __forceinline__ static uint32_t begin(uint32_t r) noexcept {
    constexpr uint32_t kBits = static_cast<uint32_t>(Code::kRing) * 32u;
    return (static_cast<uint32_t>(4 * Code::kStep) * r + kBits + Code::kStep - Code::kField) % kBits;
  }
  __device__ __forceinline__ void load(const uint32_t* __restrict__ tile, uint32_t r) noexcept {
    const uint32_t w = begin(r) >> 5;
#pragma unroll
    for (uint32_t q = 0; q < static_cast<uint32_t>(Code::kRead); ++q) {
      const uint32_t at = w + q;
      raw[q] = tile[(at >= static_cast<uint32_t>(Code::kRing)) ? (at - Code::kRing) : at];
    }
    if constexpr (CODE_ID == 3) low = tile[12u + r];
  }
};

// The four steps of tile row r: sixteen weights as unsigned bytes.
template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_decode_words_cuda(
    const Fitq2RowWordsCuda<CODE_ID>& words, uint32_t r, uint32_t (&out)[4]) noexcept {
  using Code = Fitq2CodeCuda<CODE_ID>;
  const uint32_t o = Fitq2RowWordsCuda<CODE_ID>::begin(r) & 31u;
  const auto& raw = words.raw;
  // The row's bits from the first on, in whole words.
  const uint32_t l0 = __funnelshift_l(raw[1], raw[0], o), l1 = __funnelshift_l(raw[2], raw[1], o);
  uint32_t l2 = 0u;
  if constexpr (Code::kRead == 4) l2 = __funnelshift_l(raw[3], raw[2], o);
#pragma unroll
  for (int32_t c = 0; c < 4; ++c) {
    const int32_t at = c * Code::kStep;
    const uint32_t st = (at == 0) ? l0 : (at < 32) ? __funnelshift_l(l1, l0, at) : __funnelshift_l(l2, l1, at - 32);
    const uint32_t kt = muse_fitq2_phase_k_cuda<CODE_ID>(static_cast<uint32_t>(c));
    if constexpr (CODE_ID == 3 || CODE_ID == 4) {
      const uint32_t A = (st >> 8u) * kt;
      out[c] = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
    } else {
      const uint32_t r1 = st * kt;
      const uint32_t m = r1 & 0x87878787u;
      out[c] = ((m << 4u) + m) + r1;
    }
  }
  if constexpr (CODE_ID == 3) {
    const uint32_t low = words.low;
    out[0] += (low << 2) & 0x0C0C0C0Cu;
    out[1] += low & 0x0C0C0C0Cu;
    out[2] += (low >> 2) & 0x0C0C0C0Cu;
    out[3] += (low >> 4) & 0x0C0C0C0Cu;
  }
}

template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_decode_row_cuda(
    const uint32_t* __restrict__ tile, uint32_t r, uint32_t (&out)[4]) noexcept {
  Fitq2RowWordsCuda<CODE_ID> words;
  words.load(tile, r);
  muse_fitq2_decode_words_cuda<CODE_ID>(words, r, out);
}

// Signed rows times unsigned weights, added to d.
__device__ __forceinline__ void muse_fitq2_mma_m16n8k32_s8_u8(
    int32_t d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) noexcept {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_cp_async_w_ksup_cuda(
    uint32_t* __restrict__ dst_u32,
    const uint32_t* __restrict__ src_u32,
    int32_t lane) noexcept {
  if constexpr (CODE_ID == 4) {
    if (lane < 24) {
      muse_fitq2_cp_async_16(dst_u32 + (lane << 2), src_u32 + (lane << 2));
    }
  } else {
    constexpr int32_t kExtraV4 = (CODE_ID == 0) ? 0 : (CODE_ID == 1) ? 8 : (CODE_ID == 2) ? 16 : 24;
    muse_fitq2_cp_async_16(dst_u32 + (lane << 2), src_u32 + (lane << 2));
    if constexpr (kExtraV4 > 0) {
      if (lane < kExtraV4) {
        muse_fitq2_cp_async_16(dst_u32 + ((32 + lane) << 2), src_u32 + ((32 + lane) << 2));
      }
    }
  }
}

// Sixteen-byte pieces a row of activations takes in shared memory. Eight are used: with the ninth the rows that are read
// together lie in different banks.
inline constexpr int32_t kFitq2XRowCuda = 9;

template <int CODE_ID, int M_TILES>
__device__ __forceinline__ void muse_fitq2_wmma_ksup_compute_cuda(
    const uint4 (*sXq_cur)[kFitq2XRowCuda],
    const float2* __restrict__ sXds_cur,
    const uint32_t* __restrict__ w_raw,
    int32_t m_rem,
    int32_t gid,
    int32_t tid4,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3) noexcept {
  using Code = Fitq2CodeCuda<CODE_ID>;
  kps::keel::gpu_compat::f32_vec8_t* const acc[4] = {&acc0, &acc1, &acc2, &acc3};
  uint32_t b[2][2][4];  // rows gid and gid + 8 of this thread's two tiles
#pragma unroll
  for (int32_t h = 0; h < 2; ++h) {
    const uint32_t* tile = w_raw + (tid4 * 2 + h) * Code::kWords;
    muse_fitq2_decode_row_cuda<CODE_ID>(tile, static_cast<uint32_t>(gid), b[0][h]);
    muse_fitq2_decode_row_cuda<CODE_ID>(tile, static_cast<uint32_t>(gid + 8), b[1][h]);
  }
#pragma unroll
  for (int32_t t = 0; t < M_TILES; ++t) {
    if (t > 0 && m_rem <= t * 16) break;
    const uint4* x0 = &sXq_cur[t * 16 + gid][tid4 * 2];
    const uint4* x1 = &sXq_cur[t * 16 + gid + 8][tid4 * 2];
    const uint4 q0 = x0[0], q1 = x1[0], q2 = x0[1], q3 = x1[1];
    const uint32_t a[4][4] = {{q0.x, q1.x, q2.x, q3.x}, {q0.y, q1.y, q2.y, q3.y}, {q0.z, q1.z, q2.z, q3.z}, {q0.w, q1.w, q2.w, q3.w}};
    int32_t lo[4] = {0, 0, 0, 0}, hi[4] = {0, 0, 0, 0}, z[4] = {0, 0, 0, 0};
#pragma unroll
    for (int32_t c = 0; c < 4; ++c) {
      muse_fitq2_mma_m16n8k32_s8_u8(lo, a[c][0], a[c][1], a[c][2], a[c][3], b[0][0][c], b[0][1][c]);
      muse_fitq2_mma_m16n8k32_s8_u8(hi, a[c][0], a[c][1], a[c][2], a[c][3], b[1][0][c], b[1][1][c]);
      muse_fitq2_mma_m16n8k32_s8(z, a[c][0], a[c][1], a[c][2], a[c][3], Code::kMinusZero, Code::kMinusZero);
    }
#pragma unroll
    for (int32_t k = 0; k < 4; ++k) { lo[k] += z[k]; hi[k] += z[k]; }
    muse_fitq2_rescale_ksup_cuda<CODE_ID>(sXds_cur, t * 16, gid, lo, hi, *acc[t]);
  }
}

// Slabs of 128 columns in shared memory: the one that is multiplied and those on their way behind it. With 64 rows a third
// one would cost a group its place on the processor.
template <int M_TILES>
inline constexpr int32_t kFitq2CudaStages = (M_TILES == 1) ? 3 : 2;

template <int CODE_ID, int M_TILES, int WRAW_STRIDE>
__device__ __forceinline__ void muse_fitq2_wmma_ksup_body_cuda(
    const uint32_t* __restrict__ row_tiles,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    uint4 (*sXq)[M_TILES * 16][kFitq2XRowCuda],
    float2 (*sXds)[M_TILES * 16],
    uint32_t (*sW_raw)[4][WRAW_STRIDE],
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    int32_t tid,
    int32_t wave,
    int32_t lane,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3) noexcept {
  if (ks_beg >= ks_end) return;
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u;
  constexpr int32_t kMRows = M_TILES * 16;
  constexpr int32_t kLoadIters = kMRows / 16;
  const int32_t c8 = tid & 7;
  const int32_t mr0 = tid >> 3;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const bool has_row = (row_tiles != nullptr);
  constexpr int32_t kStages = kFitq2CudaStages<M_TILES>;

  // One commit a call also past the end, so a wait for all but the newest always means the slab at hand.
  auto issue_stage = [&](int32_t stg, int32_t ks_idx) __attribute__((always_inline)) {
    if (ks_idx >= ks_end) {
      muse_fitq2_cp_async_commit();
      return;
    }
    const int32_t gk = (ks_idx << 7) + (c8 << 4);
#pragma unroll
    for (int32_t mi = 0; mi < kLoadIters; ++mi) {
      const int32_t mr = mr0 + (mi << 4);
      const bool valid = (mr < m_rem);
      const void* gptr = valid
          ? static_cast<const void*>(x_q8 + static_cast<size_t>(m_base + mr) * static_cast<size_t>(K_pad) + gk)
          : static_cast<const void*>(x_q8);
      muse_fitq2_cp_async_16_z(&sXq[stg][mr][c8], gptr, valid);
    }
    if (has_row) {
      muse_fitq2_cp_async_w_ksup_cuda<CODE_ID>(sW_raw[stg][wave], row_tiles + static_cast<size_t>(ks_idx * 8) * kTW, lane);
    }
    if (tid < kMRows) {
      const bool valid = (tid < m_rem);
      const float2* sptr = valid ? (x_ds + static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_ksup) + ks_idx) : x_ds;
      muse_fitq2_cp_async_8_z(&sXds[stg][tid], sptr, valid);
    }
    muse_fitq2_cp_async_commit();
  };

#pragma unroll
  for (int32_t q = 0; q < kStages - 1; ++q) issue_stage(q, ks_beg + q);

  int32_t cur = 0;
#pragma unroll 1
  for (int32_t ks = ks_beg; ks < ks_end; ++ks) {
    muse_fitq2_cp_async_wait<kStages - 2>();
    __syncthreads();  // this slab is in for all, and nobody still reads the one before it
    issue_stage((cur == 0) ? (kStages - 1) : (cur - 1), ks + kStages - 1);
    if (has_row) {
      muse_fitq2_wmma_ksup_compute_cuda<CODE_ID, M_TILES>(
          sXq[cur], sXds[cur], sW_raw[cur][wave], m_rem, gid, tid4,
          acc0, acc1, acc2, acc3);
    }
    cur = (cur == kStages - 1) ? 0 : (cur + 1);
  }
}

template <int M_TILES, int WRAW_STRIDE>
__device__ __forceinline__ void muse_fitq2_wmma_dispatch_cuda(
    int32_t code_id,
    const uint32_t* __restrict__ row_tiles,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    uint4 (*sXq)[M_TILES * 16][kFitq2XRowCuda],
    float2 (*sXds)[M_TILES * 16],
    uint32_t (*sW_raw)[4][WRAW_STRIDE],
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    int32_t tid,
    int32_t wave,
    int32_t lane,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3) noexcept {
  switch (code_id) {
    case 0: muse_fitq2_wmma_ksup_body_cuda<0, M_TILES, WRAW_STRIDE>(row_tiles, x_q8, x_ds, sXq, sXds, sW_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wave, lane, acc0, acc1, acc2, acc3); break;
    case 1: muse_fitq2_wmma_ksup_body_cuda<1, M_TILES, WRAW_STRIDE>(row_tiles, x_q8, x_ds, sXq, sXds, sW_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wave, lane, acc0, acc1, acc2, acc3); break;
    case 2: muse_fitq2_wmma_ksup_body_cuda<2, M_TILES, WRAW_STRIDE>(row_tiles, x_q8, x_ds, sXq, sXds, sW_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wave, lane, acc0, acc1, acc2, acc3); break;
    case 3: muse_fitq2_wmma_ksup_body_cuda<3, M_TILES, WRAW_STRIDE>(row_tiles, x_q8, x_ds, sXq, sXds, sW_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wave, lane, acc0, acc1, acc2, acc3); break;
    default: muse_fitq2_wmma_ksup_body_cuda<4, M_TILES, WRAW_STRIDE>(row_tiles, x_q8, x_ds, sXq, sXds, sW_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wave, lane, acc0, acc1, acc2, acc3); break;
  }
}
#endif

template <int CODE_ID, int M_TILES>
__device__ __forceinline__ void muse_fitq2_wmma_ksup_body(
    const uint32_t* __restrict__ row_tiles,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    uint4 (*sXq)[8],
    float2* __restrict__ sXds,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    int32_t tid,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3) noexcept {
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u;
  constexpr int32_t kMRows = M_TILES * 16;
  constexpr int32_t kLoadIters = kMRows / 16;
  const int32_t c8 = tid & 7;
  const int32_t mr0 = tid >> 3;
  const bool has_row = (row_tiles != nullptr);
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;

#if defined(__CUDACC__)
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  (void)l16;
  (void)lhi;
#endif

#pragma unroll 1
  for (int32_t ks = ks_beg; ks < ks_end; ++ks) {
    const int32_t gk = (ks << 7) + (c8 << 4);
#pragma unroll
    for (int32_t mi = 0; mi < kLoadIters; ++mi) {
      const int32_t mr = mr0 + (mi << 4);
      sXq[mr][c8 ^ (mr & 7)] = (mr < m_rem)
          ? *reinterpret_cast<const uint4*>(
                x_q8 + static_cast<size_t>(m_base + mr) * static_cast<size_t>(K_pad) + gk)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < kMRows) {
      sXds[tid] = (tid < m_rem)
          ? x_ds[static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_ksup) + ks]
          : make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    if (has_row) {
      const uint32_t* tbase = row_tiles + static_cast<size_t>(ks * 8) * kTW;
#if defined(__CUDACC__)
      // Native zero-shuffle Ampere mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32:
      // 0 warp shuffles, 2x K/instruction, half the FITQ2 decode work per thread!
      int32_t ilo0[4] = {0, 0, 0, 0}, ihi0[4] = {0, 0, 0, 0};
      int32_t ilo1[4] = {0, 0, 0, 0}, ihi1[4] = {0, 0, 0, 0};
      int32_t ilo2[4] = {0, 0, 0, 0}, ihi2[4] = {0, 0, 0, 0};
      int32_t ilo3[4] = {0, 0, 0, 0}, ihi3[4] = {0, 0, 0, 0};
#pragma unroll 1
      for (int32_t c = 0; c < 4; ++c) {
        const uint32_t* ta = tbase + static_cast<size_t>(2 * c) * kTW;
        const uint32_t* tb = ta + kTW;
        const uint32_t b0_lo = muse_fitq2_decode_step_i8x4<CODE_ID>(ta, static_cast<uint32_t>(gid), static_cast<uint32_t>(tid4));
        const uint32_t b1_lo = muse_fitq2_decode_step_i8x4<CODE_ID>(tb, static_cast<uint32_t>(gid), static_cast<uint32_t>(tid4));
        const uint32_t b0_hi = muse_fitq2_decode_step_i8x4<CODE_ID>(ta, static_cast<uint32_t>(gid + 8), static_cast<uint32_t>(tid4));
        const uint32_t b1_hi = muse_fitq2_decode_step_i8x4<CODE_ID>(tb, static_cast<uint32_t>(gid + 8), static_cast<uint32_t>(tid4));
        const int32_t cb0 = (2 * c) ^ gid;
        const int32_t cb1 = (2 * c + 1) ^ gid;
        {
          const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sXq[gid][cb0])[tid4];
          const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sXq[gid + 8][cb0])[tid4];
          const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sXq[gid][cb1])[tid4];
          const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sXq[gid + 8][cb1])[tid4];
          muse_fitq2_mma_m16n8k32_s8(ilo0, a0, a1, a2, a3, b0_lo, b1_lo);
          muse_fitq2_mma_m16n8k32_s8(ihi0, a0, a1, a2, a3, b0_hi, b1_hi);
        }
        if constexpr (M_TILES >= 2) {
          if (m_rem > 16) {
            const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sXq[16 + gid][cb0])[tid4];
            const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sXq[24 + gid][cb0])[tid4];
            const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sXq[16 + gid][cb1])[tid4];
            const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sXq[24 + gid][cb1])[tid4];
            muse_fitq2_mma_m16n8k32_s8(ilo1, a0, a1, a2, a3, b0_lo, b1_lo);
            muse_fitq2_mma_m16n8k32_s8(ihi1, a0, a1, a2, a3, b0_hi, b1_hi);
          }
        }
        if constexpr (M_TILES >= 4) {
          if (m_rem > 32) {
            const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sXq[32 + gid][cb0])[tid4];
            const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sXq[40 + gid][cb0])[tid4];
            const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sXq[32 + gid][cb1])[tid4];
            const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sXq[40 + gid][cb1])[tid4];
            muse_fitq2_mma_m16n8k32_s8(ilo2, a0, a1, a2, a3, b0_lo, b1_lo);
            muse_fitq2_mma_m16n8k32_s8(ihi2, a0, a1, a2, a3, b0_hi, b1_hi);
          }
          if (m_rem > 48) {
            const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sXq[48 + gid][cb0])[tid4];
            const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sXq[56 + gid][cb0])[tid4];
            const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sXq[48 + gid][cb1])[tid4];
            const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sXq[56 + gid][cb1])[tid4];
            muse_fitq2_mma_m16n8k32_s8(ilo3, a0, a1, a2, a3, b0_lo, b1_lo);
            muse_fitq2_mma_m16n8k32_s8(ihi3, a0, a1, a2, a3, b0_hi, b1_hi);
          }
        }
      }
      muse_fitq2_rescale_ksup_cuda<CODE_ID>(sXds, 0, gid, ilo0, ihi0, acc0);
      if constexpr (M_TILES >= 2) {
        if (m_rem > 16) muse_fitq2_rescale_ksup_cuda<CODE_ID>(sXds, 16, gid, ilo1, ihi1, acc1);
      }
      if constexpr (M_TILES >= 4) {
        if (m_rem > 32) muse_fitq2_rescale_ksup_cuda<CODE_ID>(sXds, 32, gid, ilo2, ihi2, acc2);
        if (m_rem > 48) muse_fitq2_rescale_ksup_cuda<CODE_ID>(sXds, 48, gid, ilo3, ihi3, acc3);
      }
#else
      i32_vec8_t ia0 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t ia1 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t ia2 = {0, 0, 0, 0, 0, 0, 0, 0};
      i32_vec8_t ia3 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
      for (int32_t S = 0; S < 8; ++S) {
        const i32_vec4_t b_vec = muse_fitq2_decode_row16_i8<CODE_ID>(
            tbase + static_cast<size_t>(S) * kTW, static_cast<uint32_t>(l16));
        const int32_t col_swz = S ^ (l16 & 7);
        {
          const uint4 u = sXq[l16][col_swz];
          const i32_vec4_t a0 = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                                 static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
          ia0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b_vec, ia0);
        }
        if constexpr (M_TILES >= 2) {
          if (m_rem > 16) {
            const uint4 u = sXq[16 + l16][col_swz];
            const i32_vec4_t a1 = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                                   static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
            ia1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b_vec, ia1);
          }
        }
        if constexpr (M_TILES >= 4) {
          if (m_rem > 32) {
            const uint4 u = sXq[32 + l16][col_swz];
            const i32_vec4_t a2 = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                                   static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
            ia2 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a2, b_vec, ia2);
          }
          if (m_rem > 48) {
            const uint4 u = sXq[48 + l16][col_swz];
            const i32_vec4_t a3 = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                                   static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
            ia3 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a3, b_vec, ia3);
          }
        }
      }
      muse_fitq2_rescale_ksup_tile<CODE_ID>(sXds, 0, lhi, ia0, acc0);
      if constexpr (M_TILES >= 2) {
        if (m_rem > 16) muse_fitq2_rescale_ksup_tile<CODE_ID>(sXds, 16, lhi, ia1, acc1);
      }
      if constexpr (M_TILES >= 4) {
        if (m_rem > 32) muse_fitq2_rescale_ksup_tile<CODE_ID>(sXds, 32, lhi, ia2, acc2);
        if (m_rem > 48) muse_fitq2_rescale_ksup_tile<CODE_ID>(sXds, 48, lhi, ia3, acc3);
      }
#endif
    }
    __syncthreads();
  }
}

template <int M_TILES>
__device__ __forceinline__ void muse_fitq2_wmma_dispatch(
    int32_t code_id,
    const uint32_t* __restrict__ row_tiles,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    uint4 (*sXq)[8],
    float2* __restrict__ sXds,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    int32_t tid,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3) noexcept {
  switch (code_id) {
    case 0: muse_fitq2_wmma_ksup_body<0, M_TILES>(row_tiles, x_q8, x_ds, sXq, sXds, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, l16, lhi, acc0, acc1, acc2, acc3); break;
    case 1: muse_fitq2_wmma_ksup_body<1, M_TILES>(row_tiles, x_q8, x_ds, sXq, sXds, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, l16, lhi, acc0, acc1, acc2, acc3); break;
    case 2: muse_fitq2_wmma_ksup_body<2, M_TILES>(row_tiles, x_q8, x_ds, sXq, sXds, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, l16, lhi, acc0, acc1, acc2, acc3); break;
    case 3: muse_fitq2_wmma_ksup_body<3, M_TILES>(row_tiles, x_q8, x_ds, sXq, sXds, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, l16, lhi, acc0, acc1, acc2, acc3); break;
    default: muse_fitq2_wmma_ksup_body<4, M_TILES>(row_tiles, x_q8, x_ds, sXq, sXds, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, l16, lhi, acc0, acc1, acc2, acc3); break;
  }
}

#if defined(__CUDACC__)
__device__ __forceinline__ void muse_fitq2_store_tile_cuda(
    float* __restrict__ y_out,
    const float* __restrict__ s_eff,
    bool apply_scale,
    int32_t M,
    int32_t N,
    int32_t dst_stride,
    int32_t dst_col_off,
    int32_t m_base,
    int32_t m_off,
    int32_t n_base,
    int32_t lane,
    int32_t add_mode,
    const kps::keel::gpu_compat::f32_vec8_t& acc) noexcept {
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t r0 = m_base + m_off + gid;
  const int32_t r1 = r0 + 8;
  const int32_t c0 = n_base + tid4 * 2;
  const int32_t c1 = c0 + 1;
  const int32_t c2 = c0 + 8;
  const int32_t c3 = c2 + 1;
  const float sc0 = (apply_scale && c0 < N) ? s_eff[c0] : 1.0f;
  const float sc1 = (apply_scale && c1 < N) ? s_eff[c1] : 1.0f;
  const float sc2 = (apply_scale && c2 < N) ? s_eff[c2] : 1.0f;
  const float sc3 = (apply_scale && c3 < N) ? s_eff[c3] : 1.0f;
  auto wr = [&](int32_t r, int32_t c, float v) __attribute__((always_inline)) {
    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(dst_stride) +
                       static_cast<size_t>(dst_col_off + c);
    if (add_mode) y_out[idx] += v;
    else y_out[idx] = v;
  };
  if (r0 < M) {
    if (c0 < N) wr(r0, c0, sc0 * acc[0]);
    if (c1 < N) wr(r0, c1, sc1 * acc[1]);
    if (c2 < N) wr(r0, c2, sc2 * acc[4]);
    if (c3 < N) wr(r0, c3, sc3 * acc[5]);
  }
  if (r1 < M) {
    if (c0 < N) wr(r1, c0, sc0 * acc[2]);
    if (c1 < N) wr(r1, c1, sc1 * acc[3]);
    if (c2 < N) wr(r1, c2, sc2 * acc[6]);
    if (c3 < N) wr(r1, c3, sc3 * acc[7]);
  }
}
#endif

__device__ __forceinline__ void muse_fitq2_store_tile(
    float* __restrict__ y_out,
    int32_t M,
    int32_t dst_stride,
    int32_t dst_col_off,
    int32_t m_base,
    int32_t m_off,
    int32_t out_n,
    int32_t lhi,
    float scale,
    int32_t add_mode,
    const kps::keel::gpu_compat::f32_vec8_t& acc) noexcept {
  const int32_t row_step =
      kps::keel::gpu_compat::wmma_row_off(lhi, 1) - kps::keel::gpu_compat::wmma_row_off(lhi, 0);
  int32_t gm = m_base + m_off + kps::keel::gpu_compat::wmma_row_off(lhi, 0);
  size_t idx = static_cast<size_t>(gm) * static_cast<size_t>(dst_stride) +
               static_cast<size_t>(dst_col_off + out_n);
#if !defined(__CUDACC__)
  // Prevent LICM from hoisting 32 64-bit y_out+row pointers across the K-loop while preserving addrspace(1).
  asm volatile("" : "+v"(idx));
#endif
  const size_t step = static_cast<size_t>(row_step) * static_cast<size_t>(dst_stride);
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    if (gm < M) {
      const float val = scale * acc[k];
      if (add_mode) y_out[idx] += val;
      else y_out[idx] = val;
    }
    idx += step;
    gm += row_step;
  }
}

#if !defined(__CUDACC__) && !ANNUL_AMD_GFX12
// ---- gfx11 t3p5 at 17..64 rows: the checks a decode step spends most of its time in ----
// What gfx1151 charges (measured): 16x16x16 iu8 multiply 32 cycles, v_mul_lo_u32 4, v_permlanex16 2, other VALU 1; reading 58 MiB
// of weights is about as long as multiplying them. So the unpack is kept short and each wave has two weight reads in flight.

// All four 24-bit windows of one row, as signed 8-bit weights. The 24-bit multiplies ignore the top byte, so no mask is needed.
struct MuseFitq2T3p5Row {
  uint32_t i0, i1, i2, fine, sh;
  __device__ __forceinline__ explicit MuseFitq2T3p5Row(uint32_t r) noexcept : i0(0u), i1(0u), i2(0u), fine(12u + r), sh(0u) {
    uint32_t bo0 = 0u;
    muse_fitq2_row_window_params<3>(r, i0, i1, i2, bo0);
    sh = 32u - bo0;  // bo0 is 6, 14, 22 or 30
  }
  static __device__ __forceinline__ uint32_t weights(uint32_t a, uint32_t f) noexcept {
    return ((a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu) + ((f & 0x0C0C0C0Cu) + 0x6B6B6B6Bu)) ^ 0x80808080u;
  }
  __device__ __forceinline__ kps::keel::gpu_compat::i32_vec4_t operator()(const uint32_t* __restrict__ tw) const noexcept {
    const uint32_t w1 = tw[i1];
    const uint32_t a = __builtin_amdgcn_alignbit(tw[i0], w1, sh);
    const uint32_t b = __builtin_amdgcn_alignbit(w1, tw[i2], sh);
    const uint32_t wf = tw[fine];
    return {static_cast<int32_t>(weights(muse_fitq2_mul_x24(a >> 8u, 0xA4B0A0D3u), wf << 2u)),
            static_cast<int32_t>(weights(muse_fitq2_mul_x24(a >> 2u, 0x56A38BFBu), wf)),
            static_cast<int32_t>(weights(muse_fitq2_mul_x24(__builtin_amdgcn_alignbit(a, b, 28u), 0x67BC822Du), wf >> 2u)),
            static_cast<int32_t>(weights(muse_fitq2_mul_x24(__builtin_amdgcn_alignbit(a, b, 22u), 0xED744423u), wf >> 4u))};
  }
};

// 128 columns of K, MT x 16 rows, 16 columns of N. Lanes 0..15 unpack slice 2p, lanes 16..31 slice 2p + 1, then trade.
template <int MT>
__device__ __forceinline__ void muse_fitq2_t3p5_ksup_gfx11(
    const uint4 (*__restrict__ sX)[MT * 16],
    const float2* __restrict__ sXds,
    const uint32_t* __restrict__ w_lane,
    const MuseFitq2T3p5Row& row,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t (&acc)[MT]) noexcept {
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  i32_vec8_t ia[MT];
#pragma unroll
  for (int32_t t = 0; t < MT; ++t) ia[t] = {0, 0, 0, 0, 0, 0, 0, 0};
  const bool hi = (lhi != 0);
  const auto mul = [&](int32_t S, const i32_vec4_t& b) __attribute__((always_inline)) {
#pragma unroll
    for (int32_t t = 0; t < MT; ++t) {
      const uint4 u = sX[S][l16 + 16 * t];
      const i32_vec4_t a = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y), static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
      ia[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, ia[t], false);
    }
  };
#pragma unroll
  for (int32_t p = 0; p < 4; ++p) {
    const i32_vec4_t my = row(w_lane + p * 56);
    i32_vec4_t even, odd;
#pragma unroll
    for (int32_t c = 0; c < 4; ++c) {
      const int32_t peer = __builtin_amdgcn_permlanex16(my[c], my[c], 0x76543210u, 0xFEDCBA98u, false, false);
      even[c] = hi ? peer : my[c];
      odd[c] = hi ? my[c] : peer;
    }
    mul(p << 1, even);
    mul((p << 1) + 1, odd);
  }
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t r = kps::keel::gpu_compat::wmma_row_off(lhi, k);
#pragma unroll
    for (int32_t t = 0; t < MT; ++t) {
            acc[t][k] = fmaf(sXds[r + 16 * t].x, static_cast<float>(ia[t][k]), acc[t][k]);
    }
  }
}

// One 128-column slab of the activations. A wave covers 8 rows x 64 bytes at a time, so neither its writes nor the multiplies'
// reads (16 rows of one slice, side by side) collide on an LDS bank.
template <int MT, int WAVES>
struct MuseFitq2XSlab {
  static constexpr int32_t kRows = MT * 16;
  static constexpr int32_t kRowWaves = kRows / 8;         // waves that together cover every row once
  static constexpr int32_t N_LOADS = 2 * kRowWaves / WAVES;  // 64-byte halves of the slab's 128 columns a wave reads
  static_assert(WAVES == kRowWaves || WAVES == 2 * kRowWaves, "a wave reads one or both halves of its 8 rows");
  uint4 x[N_LOADS];
  float2 ds;
  __device__ __forceinline__ void load(const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds, int32_t m_base,
                                       int32_t m_rem, int32_t K_pad, int32_t n_ksup, int32_t ks, int32_t tid, int32_t xr,
                                       int32_t xc) noexcept {
    const uint4* const p = reinterpret_cast<const uint4*>(
        x_q8 + static_cast<size_t>(m_base + xr) * static_cast<size_t>(K_pad) + (static_cast<size_t>(ks) << 7)) + xc;
#pragma unroll
    for (int32_t i = 0; i < N_LOADS; ++i) x[i] = (xr < m_rem) ? p[i * 4] : make_uint4(0u, 0u, 0u, 0u);
    ds = make_float2(0.0f, 0.0f);
    if (tid < min(kRows, m_rem)) ds = x_ds[static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_ksup) + ks];
  }
  __device__ __forceinline__ void store(uint4 (*__restrict__ sX)[kRows], float2* __restrict__ sXds, int32_t tid, int32_t xr,
                                        int32_t xc) const noexcept {
#pragma unroll
    for (int32_t i = 0; i < N_LOADS; ++i) sX[xc + i * 4][xr] = x[i];
    if (tid < kRows) sXds[tid] = ds;
  }
};

// 8 slices of one 16-column tile row: 224 words, contiguous.
struct MuseFitq2T3p5Burst {
  uint4 v0, v1;
  __device__ __forceinline__ void load(const uint32_t* __restrict__ p, int32_t lane) noexcept {
    const uint4* const p4 = reinterpret_cast<const uint4*>(p);
    v0 = p4[lane];
    if (lane < 24) v1 = p4[32 + lane];
  }
  __device__ __forceinline__ void store(uint32_t* __restrict__ w_raw, int32_t lane) const noexcept {
    uint4* const w4 = reinterpret_cast<uint4*>(w_raw);
    w4[lane] = v0;
    if (lane < 24) w4[32 + lane] = v1;
  }
};

template <int MT, int WAVES>
__device__ __forceinline__ void muse_fitq2_t3p5_body_gfx11(
    const uint32_t* __restrict__ row_tiles,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    uint4 (*__restrict__ sX)[8][MT * 16],
    float2 (*__restrict__ sXds)[MT * 16],
    uint32_t* __restrict__ w_raw,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    int32_t tid,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t (*__restrict__ acc)[MT]) noexcept {
  if (ks_beg >= ks_end) return;
  constexpr size_t kSup = 224;
  using Slab = MuseFitq2XSlab<MT, WAVES>;
  const int32_t wave = tid >> 5;
  const int32_t xr = (lane & 7) | ((wave & (Slab::kRowWaves - 1)) << 3);
  const int32_t xc = (lane >> 3) + ((wave / Slab::kRowWaves) << 2);
  const MuseFitq2T3p5Row row(static_cast<uint32_t>(l16));
  const uint32_t* const w_lane = w_raw + lhi * 28;
  Slab xs;
  MuseFitq2T3p5Burst w0, w1;
  w0.v0 = w0.v1 = w1.v0 = w1.v1 = make_uint4(0u, 0u, 0u, 0u);
  xs.load(x_q8, x_ds, m_base, m_rem, K_pad, n_ksup, ks_beg, tid, xr, xc);
  w0.load(row_tiles + static_cast<size_t>(ks_beg) * kSup, lane);
  if (ks_beg + 1 < ks_end) w1.load(row_tiles + static_cast<size_t>(ks_beg + 1) * kSup, lane);
  xs.store(sX[0], sXds[0], tid, xr, xc);
  w0.store(w_raw, lane);
  muse_fitq2_lds_barrier();
  // Slab ks is in LDS; its successor's weights are already on their way in `nx`, and the one after goes out in `fr`.
  const auto step = [&](int32_t ks, int32_t cur, MuseFitq2T3p5Burst& fr, MuseFitq2T3p5Burst& nx) __attribute__((always_inline)) {
    const bool has_next = (ks + 1 < ks_end);
    if (has_next) xs.load(x_q8, x_ds, m_base, m_rem, K_pad, n_ksup, ks + 1, tid, xr, xc);
    if (ks + 2 < ks_end) fr.load(row_tiles + static_cast<size_t>(ks + 2) * kSup, lane);
    muse_fitq2_t3p5_ksup_gfx11<MT>(sX[cur], sXds[cur], w_lane, row, l16, lhi, acc[0]);
    if (has_next) {
      xs.store(sX[cur ^ 1], sXds[cur ^ 1], tid, xr, xc);
      nx.store(w_raw, lane);
      muse_fitq2_lds_barrier();
    }
  };
#pragma unroll 1
  for (int32_t ks = ks_beg; ks < ks_end; ks += 2) {
    step(ks, 0, w0, w1);
    if (ks + 1 < ks_end) step(ks + 1, 1, w1, w0);
  }
}
#endif

template <int FIXED_CODE, int M_TILES>
__device__ __forceinline__ void muse_fitq2_wmma_entry(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    float* __restrict__ y_out,
    int32_t M,
    int32_t N,
    int32_t K_pad,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t code_id,
    int32_t add_mode) noexcept {
  constexpr int32_t kMRows = M_TILES * 16;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kMRows;
  const int32_t tiles_r = N >> 4;
  const int32_t num_wg_x = (tiles_r + 3) >> 2;
  if (static_cast<int32_t>(blockIdx.x) >= num_wg_x || m_base >= M) return;

#if defined(__CUDACC__)
  constexpr int32_t kWRawStride = (FIXED_CODE == 2) ? 192 : 224;
  alignas(16) __shared__ uint4 sXq[kFitq2CudaStages<M_TILES>][kMRows][kFitq2XRowCuda];
  alignas(16) __shared__ float2 sXds[kFitq2CudaStages<M_TILES>][kMRows];
  alignas(16) __shared__ uint32_t sW_raw[kFitq2CudaStages<M_TILES>][4][kWRawStride];
#else
  constexpr int32_t kStages = (M_TILES <= 2) ? 2 : 1;
  constexpr int32_t kWRawStride = (FIXED_CODE == 2) ? 192 : 224;
  alignas(16) __shared__ uint4 sXq[kStages][kMRows][8];
  alignas(16) __shared__ float2 sXds[kStages][kMRows];
  alignas(16) __shared__ uint32_t sW_raw[4][kWRawStride];
#endif

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t m_rem = min(kMRows, M - m_base);
  const int32_t n_ksup = K_pad >> 7;
  const int32_t k_splits = static_cast<int32_t>(gridDim.z);
  const int32_t k_sid = static_cast<int32_t>(blockIdx.z);
  const int32_t ks_chunk = (n_ksup + k_splits - 1) / k_splits;
  const int32_t ks_beg = min(n_ksup, k_sid * ks_chunk);
  const int32_t ks_end = min(n_ksup, ks_beg + ks_chunk);
  const int32_t cid = (FIXED_CODE >= 0) ? FIXED_CODE : code_id;
  const uint32_t tw = muse_fitq2_tile_words(cid);
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(tw);
  const bool apply_scale_now = (k_splits == 1);
  float* __restrict__ y_slice = apply_scale_now
      ? y_out
      : (y_out + static_cast<size_t>(k_sid) * static_cast<size_t>(M) * static_cast<size_t>(N));
  const int32_t eff_stride = apply_scale_now ? dst_stride : N;
  const int32_t eff_col_off = apply_scale_now ? dst_col_off : 0;

  using kps::keel::gpu_compat::f32_vec8_t;
  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr = (wg_x << 2) + wave;
#if defined(__CUDACC__)
    const uint32_t* row_tiles = (tr < tiles_r) ? (tiles + static_cast<size_t>(tr) * row_stride_u32) : nullptr;
#else
    const bool has_row = (tr < tiles_r);
    const uint32_t* __restrict__ row_tiles =
        tiles + (has_row ? static_cast<size_t>(tr) * row_stride_u32 : size_t{0});
#endif
    f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if defined(__CUDACC__)
    (void)l16;
    (void)lhi;
    if constexpr (FIXED_CODE >= 0) {
      muse_fitq2_wmma_ksup_body_cuda<FIXED_CODE, M_TILES, kWRawStride>(
          row_tiles, x_q8, x_ds, sXq, sXds, sW_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end,
          tid, wave, lane, acc0, acc1, acc2, acc3);
    } else {
      muse_fitq2_wmma_dispatch_cuda<M_TILES, kWRawStride>(
          cid, row_tiles, x_q8, x_ds, sXq, sXds, sW_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end,
          tid, wave, lane, acc0, acc1, acc2, acc3);
    }
    if (row_tiles != nullptr) {
      const int32_t n_base = tr << 4;
      const int32_t am = apply_scale_now ? add_mode : 0;
      muse_fitq2_store_tile_cuda(y_slice, s_eff, apply_scale_now, M, N, eff_stride, eff_col_off, m_base, 0, n_base, lane, am, acc0);
      if constexpr (M_TILES >= 2) {
        if (m_rem > 16) muse_fitq2_store_tile_cuda(y_slice, s_eff, apply_scale_now, M, N, eff_stride, eff_col_off, m_base, 16, n_base, lane, am, acc1);
      }
      if constexpr (M_TILES >= 4) {
        if (m_rem > 32) muse_fitq2_store_tile_cuda(y_slice, s_eff, apply_scale_now, M, N, eff_stride, eff_col_off, m_base, 32, n_base, lane, am, acc2);
        if (m_rem > 48) muse_fitq2_store_tile_cuda(y_slice, s_eff, apply_scale_now, M, N, eff_stride, eff_col_off, m_base, 48, n_base, lane, am, acc3);
      }
    }
    if (wg_x + static_cast<int32_t>(gridDim.x) < num_wg_x) {
      __syncthreads();
    }
#else
#if !ANNUL_AMD_GFX12
    if constexpr (FIXED_CODE == 3 && M_TILES == 2) {
      // Every wave works, a wave past the last tile row on the last one, and only real rows are stored below.
      f32_vec8_t acc[1][2] = {{acc0, acc1}};
      muse_fitq2_t3p5_body_gfx11<2, 4>(
          tiles + static_cast<size_t>(min(tr, tiles_r - 1)) * row_stride_u32, x_q8, x_ds,
          reinterpret_cast<uint4 (*)[8][32]>(sXq), sXds, sW_raw[wave], m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end,
          tid, lane, l16, lhi, acc);
      acc0 = acc[0][0];
      acc1 = acc[0][1];
    } else
#endif
    if constexpr (FIXED_CODE >= 0) {
      muse_fitq2_wmma_ksup_body_amd<FIXED_CODE, M_TILES, kStages>(
          row_tiles, has_row, x_q8, x_ds, sXq, sXds, sW_raw[wave], m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end,
          tid, lane, l16, lhi, acc0, acc1, acc2, acc3);
    } else {
      muse_fitq2_wmma_dispatch_amd<M_TILES, kStages>(
          cid, row_tiles, has_row, x_q8, x_ds, sXq, sXds, sW_raw[wave], m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end,
          tid, lane, l16, lhi, acc0, acc1, acc2, acc3);
    }
    if (has_row) {
      const int32_t out_n = (tr << 4) + l16;
      if (out_n < N) {
        const float sc = apply_scale_now ? s_eff[out_n] : 1.0f;
        const int32_t am = apply_scale_now ? add_mode : 0;
        muse_fitq2_store_tile(y_slice, M, eff_stride, eff_col_off, m_base, 0, out_n, lhi, sc, am, acc0);
        if constexpr (M_TILES >= 2) {
          if (m_rem > 16) muse_fitq2_store_tile(y_slice, M, eff_stride, eff_col_off, m_base, 16, out_n, lhi, sc, am, acc1);
        }
        if constexpr (M_TILES >= 4) {
          if (m_rem > 32) muse_fitq2_store_tile(y_slice, M, eff_stride, eff_col_off, m_base, 32, out_n, lhi, sc, am, acc2);
          if (m_rem > 48) muse_fitq2_store_tile(y_slice, M, eff_stride, eff_col_off, m_base, 48, out_n, lhi, sc, am, acc3);
        }
      }
    }
    if (wg_x + static_cast<int32_t>(gridDim.x) < num_wg_x) {
      muse_fitq2_lds_barrier();
    }
#endif
  }
}

#if defined(__CUDACC__)
#define ANNUL_FITQ2_WMMA_MIN_WG(HIP_MIN_WG) 2
#else
#define ANNUL_FITQ2_WMMA_MIN_WG(HIP_MIN_WG) HIP_MIN_WG
#endif

#define ANNUL_DEFINE_FITQ2_WMMA(NAME, CODE_VAL, MT, MIN_WG) \
  extern "C" __global__ void __launch_bounds__(128, ANNUL_FITQ2_WMMA_MIN_WG(MIN_WG)) NAME( \
      const uint32_t* __restrict__ tiles, const float* __restrict__ s_eff, \
      const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds, \
      float* __restrict__ y_out, int32_t M, int32_t N, int32_t K_pad, \
      int32_t dst_col_off, int32_t dst_stride, int32_t code_id, int32_t add_mode) { \
    muse_fitq2_wmma_entry<CODE_VAL, MT>(tiles, s_eff, x_q8, x_ds, y_out, M, N, K_pad, dst_col_off, dst_stride, code_id, add_mode); \
  }

ANNUL_DEFINE_FITQ2_WMMA(k_muse_fitq2_t3_wmma16, 2, 1, 4)
ANNUL_DEFINE_FITQ2_WMMA(k_muse_fitq2_t3p5_wmma16, 3, 1, 4)
ANNUL_DEFINE_FITQ2_WMMA(k_muse_fitq2_wmma16, -1, 1, 4)

ANNUL_DEFINE_FITQ2_WMMA(k_muse_fitq2_t3_wmma32_regb, 2, 2, 4)
ANNUL_DEFINE_FITQ2_WMMA(k_muse_fitq2_t3p5_wmma32_regb, 3, 2, 4)
ANNUL_DEFINE_FITQ2_WMMA(k_muse_fitq2_wmma32_regb, -1, 2, 4)

ANNUL_DEFINE_FITQ2_WMMA(k_muse_fitq2_t3_wmma64_regb, 2, 4, 8)
ANNUL_DEFINE_FITQ2_WMMA(k_muse_fitq2_t3p5_wmma64_regb, 3, 4, 8)
ANNUL_DEFINE_FITQ2_WMMA(k_muse_fitq2_wmma64_regb, -1, 4, 8)

#undef ANNUL_DEFINE_FITQ2_WMMA

#if !defined(__CUDACC__)
// Shared 2x2 outer-product helpers for AMDGPU FITQ2 prefill:
//   - gfx11 (RDNA3.5): uint4 sXq[M][8] + uint4 sW[8][NT][16] (ds_load_b128, 0 bank conflicts).
//   - gfx12 (RDNA4):   uint2 sXq[M][16] + uint2 sW[8][NT][32] (ds_load_b64, 0 bank conflicts,
//                      half-wave decode directly feeding wmma_i32_16x16x16_iu8_w32_gfx12).
// Composed by wmma128_prefill (64x128), wmma128x64_prefill (128x64), mlp_m64 (64x128), and mlp_m128 (128x128).
#if ANNUL_AMD_GFX12
using muse_fitq2_sxq_elem_t = uint2;
constexpr int32_t kFitq2SXqCols = 16;
using muse_fitq2_sw_elem_t = uint2;
constexpr int32_t kFitq2SWLanes = 32;
#else
using muse_fitq2_sxq_elem_t = uint4;
constexpr int32_t kFitq2SXqCols = 8;
using muse_fitq2_sw_elem_t = uint4;
constexpr int32_t kFitq2SWLanes = 16;
#endif

template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_rescale_ksup_pair(
    const float2* __restrict__ sXds,
    int32_t m_off,
    int32_t lhi,
    const kps::keel::gpu_compat::i32_vec8_t& ia0,
    const kps::keel::gpu_compat::i32_vec8_t& ia1,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1) noexcept {
  constexpr float kBias = (CODE_ID == 3 || CODE_ID == 4) ? 0.0f : kps::keel::muse_fitq2::kSyAvBiasI8;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const float2 ds = sXds[m_off + kps::keel::gpu_compat::wmma_row_off(lhi, k)];
    if constexpr (CODE_ID == 3 || CODE_ID == 4) {
      acc0[k] = fmaf(ds.x, static_cast<float>(ia0[k]), acc0[k]);
      acc1[k] = fmaf(ds.x, static_cast<float>(ia1[k]), acc1[k]);
    } else {
      acc0[k] = fmaf(ds.x, static_cast<float>(ia0[k]), fmaf(kBias, ds.y, acc0[k]));
      acc1[k] = fmaf(ds.x, static_cast<float>(ia1[k]), fmaf(kBias, ds.y, acc1[k]));
    }
  }
}

__device__ __forceinline__ void muse_fitq2_store_sxq_u4(
    muse_fitq2_sxq_elem_t (*sXq)[kFitq2SXqCols],
    int32_t mr,
    int32_t c8,
    const uint4& v) noexcept {
#if ANNUL_AMD_GFX12
  const int32_t r15 = mr & 15;
  sXq[mr][((c8 << 1) | 0) ^ r15] = make_uint2(v.x, v.y);
  sXq[mr][((c8 << 1) | 1) ^ r15] = make_uint2(v.z, v.w);
#else
  sXq[mr][c8 ^ (mr & 7)] = v;
#endif
}

template <int K_ITERS, int ROW_STEP, int M_ROWS>
__device__ __forceinline__ void muse_fitq2_load_x_pf(
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks,
    int32_t tid,
    int32_t mr0,
    int32_t c8,
    uint4 x_pf[K_ITERS],
    float2& xds_pf) noexcept {
  const int32_t gk = (ks << 7) + (c8 << 4);
#pragma unroll
  for (int32_t mi = 0; mi < K_ITERS; ++mi) {
    const int32_t mr = mr0 + mi * ROW_STEP;
    x_pf[mi] = (mr < m_rem)
        ? *reinterpret_cast<const uint4*>(
              x_q8 + static_cast<size_t>(m_base + mr) * static_cast<size_t>(K_pad) + gk)
        : make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < M_ROWS) {
    xds_pf = (tid < m_rem)
        ? x_ds[static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_ksup) + ks]
        : make_float2(0.0f, 0.0f);
  }
}

template <int K_ITERS, int ROW_STEP, int M_ROWS>
__device__ __forceinline__ void muse_fitq2_store_x_pf(
    muse_fitq2_sxq_elem_t (*sXq)[kFitq2SXqCols],
    float2* __restrict__ sXds,
    int32_t tid,
    int32_t mr0,
    int32_t c8,
    const uint4 x_pf[K_ITERS],
    const float2& xds_pf) noexcept {
#pragma unroll
  for (int32_t mi = 0; mi < K_ITERS; ++mi) {
    muse_fitq2_store_sxq_u4(sXq, mr0 + mi * ROW_STEP, c8, x_pf[mi]);
  }
  if (tid < M_ROWS) sXds[tid] = xds_pf;
}

template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_load_1x_half_nt(
    const uint32_t* __restrict__ tptr,
    bool has_row,
    int32_t lane,
    uint4& pf) noexcept {
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u;
  if (has_row && static_cast<uint32_t>(lane) < kTW) {
    pf = muse_ld_nt_v4_u32_amd(reinterpret_cast<const uint4*>(tptr) + lane);
  }
}

template <int CODE_ID, int N_TILES>
__device__ __forceinline__ void muse_fitq2_decode_1x_half_to_sW(
    uint32_t* __restrict__ w_raw,
    const uint4& pf,
    bool has_row,
    muse_fitq2_sw_elem_t (*sW)[N_TILES][kFitq2SWLanes],
    int32_t s_base,
    int32_t n_tile,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    uint32_t i0,
    uint32_t i1,
    uint32_t i2,
    uint32_t bo0) noexcept {
  if (!has_row) return;
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u;
  if (static_cast<uint32_t>(lane) < kTW) {
    reinterpret_cast<uint4*>(w_raw)[lane] = pf;
  }
  kps::keel::gpu_compat::wait_lds();
#if ANNUL_AMD_GFX12
#pragma unroll
  for (int32_t sl = 0; sl < 4; ++sl) {
    const uint32_t* __restrict__ tw = w_raw + static_cast<size_t>(sl) * kTW;
    if constexpr (CODE_ID == 3) {
      sW[s_base + sl][n_tile][lane] = MuseFitq2T3p5Lane(static_cast<uint32_t>(l16), lhi).i8(tw);
    } else {
      sW[s_base + sl][n_tile][lane] =
          muse_fitq2_decode_row16_half_i8_lds<CODE_ID>(tw, static_cast<uint32_t>(l16), lhi, i0, i1, i2, bo0);
    }
  }
#else
  using kps::keel::gpu_compat::i32_vec4_t;
  const int32_t sl_base = lhi << 1;
#pragma unroll
  for (int32_t sl = 0; sl < 2; ++sl) {
    const int32_t s_loc = sl_base + sl;
    const i32_vec4_t dv = muse_fitq2_decode_row16_i8_lds<CODE_ID>(
        w_raw + static_cast<size_t>(s_loc) * kTW, static_cast<uint32_t>(l16), i0, i1, i2, bo0);
    sW[s_base + s_loc][n_tile][l16] = make_uint4(
        static_cast<uint32_t>(dv[0]), static_cast<uint32_t>(dv[1]),
        static_cast<uint32_t>(dv[2]), static_cast<uint32_t>(dv[3]));
  }
#endif
}

template <int CODE_ID, int N_TILES>
__device__ __forceinline__ void muse_fitq2_wmma_2x2_compute_amd(
    const muse_fitq2_sxq_elem_t (*sXq)[kFitq2SXqCols],
    const float2* __restrict__ sXds,
    const muse_fitq2_sw_elem_t (*sW)[N_TILES][kFitq2SWLanes],
    int32_t m_wbase,
    int32_t n_wbase,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t& c00,
    kps::keel::gpu_compat::f32_vec8_t& c01,
    kps::keel::gpu_compat::f32_vec8_t& c10,
    kps::keel::gpu_compat::f32_vec8_t& c11) noexcept {
  using kps::keel::gpu_compat::i32_vec2_t;
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  i32_vec8_t ia00 = {0, 0, 0, 0, 0, 0, 0, 0};
  i32_vec8_t ia01 = {0, 0, 0, 0, 0, 0, 0, 0};
  i32_vec8_t ia10 = {0, 0, 0, 0, 0, 0, 0, 0};
  i32_vec8_t ia11 = {0, 0, 0, 0, 0, 0, 0, 0};
  const int32_t r0 = m_wbase + l16;
  const int32_t r1 = r0 + 16;
#if ANNUL_AMD_GFX12
#pragma unroll 1
  for (int32_t S = 0; S < 8; ++S) {
    const int32_t c_swz = ((S << 1) | lhi) ^ l16;
    const uint2 ua0 = sXq[r0][c_swz];
    const uint2 ua1 = sXq[r1][c_swz];
    const uint2 ub0 = sW[S][n_wbase][lane];
    const uint2 ub1 = sW[S][n_wbase + 1][lane];
    const i32_vec2_t a0 = {static_cast<int32_t>(ua0.x), static_cast<int32_t>(ua0.y)};
    const i32_vec2_t a1 = {static_cast<int32_t>(ua1.x), static_cast<int32_t>(ua1.y)};
    const i32_vec2_t b0 = {static_cast<int32_t>(ub0.x), static_cast<int32_t>(ub0.y)};
    const i32_vec2_t b1 = {static_cast<int32_t>(ub1.x), static_cast<int32_t>(ub1.y)};
    ia00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, ia00, false);
    ia01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b1, ia01, false);
    ia10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b0, ia10, false);
    ia11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, ia11, false);
  }
#else
  (void)lane;
  const int32_t l7 = l16 & 7;
#pragma unroll 1
  for (int32_t S = 0; S < 8; ++S) {
    const int32_t c_swz = S ^ l7;
    const uint4 ua0 = sXq[r0][c_swz];
    const uint4 ua1 = sXq[r1][c_swz];
    const uint4 ub0 = sW[S][n_wbase][l16];
    const uint4 ub1 = sW[S][n_wbase + 1][l16];
    const i32_vec4_t a0 = {static_cast<int32_t>(ua0.x), static_cast<int32_t>(ua0.y),
                           static_cast<int32_t>(ua0.z), static_cast<int32_t>(ua0.w)};
    const i32_vec4_t a1 = {static_cast<int32_t>(ua1.x), static_cast<int32_t>(ua1.y),
                           static_cast<int32_t>(ua1.z), static_cast<int32_t>(ua1.w)};
    const i32_vec4_t b0 = {static_cast<int32_t>(ub0.x), static_cast<int32_t>(ub0.y),
                           static_cast<int32_t>(ub0.z), static_cast<int32_t>(ub0.w)};
    const i32_vec4_t b1 = {static_cast<int32_t>(ub1.x), static_cast<int32_t>(ub1.y),
                           static_cast<int32_t>(ub1.z), static_cast<int32_t>(ub1.w)};
    ia00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ia00, false);
    ia01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, ia01, false);
    ia10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, ia10, false);
    ia11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, ia11, false);
  }
#endif
  muse_fitq2_rescale_ksup_pair<CODE_ID>(sXds, m_wbase + 0, lhi, ia00, ia01, c00, c01);
  muse_fitq2_rescale_ksup_pair<CODE_ID>(sXds, m_wbase + 16, lhi, ia10, ia11, c10, c11);
}

// 4b. High-intensity AMDGPU 64x(32*N_WAVES) 2x2 outer-product prefill WMMA:
//     N_WAVES=4 (Block=256): 64x128 (LDS <= 28.7 KiB -> 2 WGs/CU)
//     N_WAVES=2 (Block=128): 64x64  (LDS <= 18.7 KiB -> 3 WGs/CU, 2x WG parallelism at M=33..64!)
template <int CODE_ID, int N_WAVES = 4>
__device__ __forceinline__ void muse_fitq2_wmma128_prefill_body(
    const uint32_t* __restrict__ row_tiles0,
    bool has_row0,
    const uint32_t* __restrict__ row_tiles1,
    bool has_row1,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    muse_fitq2_sxq_elem_t (*sXq)[kFitq2SXqCols],
    float2* __restrict__ sXds,
    muse_fitq2_sw_elem_t (*sW)[N_WAVES * 2][kFitq2SWLanes],
    uint32_t* __restrict__ w_raw,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    int32_t tid,
    int32_t wm,
    int32_t wn,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t& acc00,
    kps::keel::gpu_compat::f32_vec8_t& acc01,
    kps::keel::gpu_compat::f32_vec8_t& acc10,
    kps::keel::gpu_compat::f32_vec8_t& acc11) noexcept {
  if (ks_beg >= ks_end) return;
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u;
  constexpr int32_t kRowStep = N_WAVES * 8;      // 32 (bx=256) or 16 (bx=128)
  constexpr int32_t kXIters = 64 / kRowStep;     // 2 (bx=256) or 4 (bx=128)
  const int32_t c8 = tid & 7;
  const int32_t mr0 = tid >> 3;
  const int32_t m_wbase = wm << 5;     // 0 or 32
  const int32_t n_wbase = wn << 1;     // 0, 2, (4, 6)
  const int32_t s_base = wm << 2;      // 0 (S=0..3) or 4 (S=4..7)
  uint32_t i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
  muse_fitq2_row_window_params<CODE_ID>(static_cast<uint32_t>(l16), i0, i1, i2, bo0);

  const uint32_t* __restrict__ tptr0 =
      row_tiles0 + static_cast<size_t>(ks_beg * 8 + s_base) * kTW;
  const uint32_t* __restrict__ tptr1 =
      row_tiles1 + static_cast<size_t>(ks_beg * 8 + s_base) * kTW;

  uint4 x_pf[kXIters];
  float2 xds_pf = make_float2(0.0f, 0.0f);
  uint4 pf0 = make_uint4(0u, 0u, 0u, 0u), pf1 = make_uint4(0u, 0u, 0u, 0u);
  muse_fitq2_load_x_pf<kXIters, kRowStep, 64>(x_q8, x_ds, m_base, m_rem, K_pad, n_ksup, ks_beg, tid, mr0, c8, x_pf, xds_pf);
  muse_fitq2_load_1x_half_nt<CODE_ID>(tptr0, has_row0, lane, pf0);
  muse_fitq2_load_1x_half_nt<CODE_ID>(tptr1, has_row1, lane, pf1);

#pragma unroll 1
  for (int32_t ks = ks_beg; ks < ks_end; ++ks) {
    const bool has_next = (ks + 1 < ks_end);

    muse_fitq2_store_x_pf<kXIters, kRowStep, 64>(sXq, sXds, tid, mr0, c8, x_pf, xds_pf);
    muse_fitq2_decode_1x_half_to_sW<CODE_ID, N_WAVES * 2>(
        w_raw, pf0, has_row0, sW, s_base, n_wbase, lane, l16, lhi, i0, i1, i2, bo0);
    muse_fitq2_decode_1x_half_to_sW<CODE_ID, N_WAVES * 2>(
        w_raw, pf1, has_row1, sW, s_base, n_wbase + 1, lane, l16, lhi, i0, i1, i2, bo0);
    muse_fitq2_lds_barrier();

    if (has_next) {
      muse_fitq2_load_x_pf<kXIters, kRowStep, 64>(x_q8, x_ds, m_base, m_rem, K_pad, n_ksup, ks + 1, tid, mr0, c8, x_pf, xds_pf);
      tptr0 += static_cast<size_t>(8) * kTW;
      tptr1 += static_cast<size_t>(8) * kTW;
      muse_fitq2_load_1x_half_nt<CODE_ID>(tptr0, has_row0, lane, pf0);
      muse_fitq2_load_1x_half_nt<CODE_ID>(tptr1, has_row1, lane, pf1);
    }

    if (has_row0) {
      muse_fitq2_wmma_2x2_compute_amd<CODE_ID, N_WAVES * 2>(
          sXq, sXds, sW, m_wbase, n_wbase, lane, l16, lhi, acc00, acc01, acc10, acc11);
    }
    if (has_next) muse_fitq2_lds_barrier();
  }
}

template <int N_WAVES = 4>
__device__ __forceinline__ void muse_fitq2_wmma128_prefill_dispatch(
    int32_t code_id,
    const uint32_t* __restrict__ row_tiles0,
    bool has_row0,
    const uint32_t* __restrict__ row_tiles1,
    bool has_row1,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    muse_fitq2_sxq_elem_t (*sXq)[kFitq2SXqCols],
    float2* __restrict__ sXds,
    muse_fitq2_sw_elem_t (*sW)[N_WAVES * 2][kFitq2SWLanes],
    uint32_t* __restrict__ w_raw,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    int32_t tid,
    int32_t wm,
    int32_t wn,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t& acc00,
    kps::keel::gpu_compat::f32_vec8_t& acc01,
    kps::keel::gpu_compat::f32_vec8_t& acc10,
    kps::keel::gpu_compat::f32_vec8_t& acc11) noexcept {
  switch (code_id) {
    case 0: muse_fitq2_wmma128_prefill_body<0, N_WAVES>(row_tiles0, has_row0, row_tiles1, has_row1, x_q8, x_ds, sXq, sXds, sW, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, lane, l16, lhi, acc00, acc01, acc10, acc11); break;
    case 1: muse_fitq2_wmma128_prefill_body<1, N_WAVES>(row_tiles0, has_row0, row_tiles1, has_row1, x_q8, x_ds, sXq, sXds, sW, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, lane, l16, lhi, acc00, acc01, acc10, acc11); break;
    case 2: muse_fitq2_wmma128_prefill_body<2, N_WAVES>(row_tiles0, has_row0, row_tiles1, has_row1, x_q8, x_ds, sXq, sXds, sW, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, lane, l16, lhi, acc00, acc01, acc10, acc11); break;
    case 3: muse_fitq2_wmma128_prefill_body<3, N_WAVES>(row_tiles0, has_row0, row_tiles1, has_row1, x_q8, x_ds, sXq, sXds, sW, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, lane, l16, lhi, acc00, acc01, acc10, acc11); break;
    default: muse_fitq2_wmma128_prefill_body<4, N_WAVES>(row_tiles0, has_row0, row_tiles1, has_row1, x_q8, x_ds, sXq, sXds, sW, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, lane, l16, lhi, acc00, acc01, acc10, acc11); break;
  }
}

template <int FIXED_CODE, int N_WAVES = 4>
__device__ __forceinline__ void muse_fitq2_wmma128_prefill_entry(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    float* __restrict__ y_out,
    int32_t M,
    int32_t N,
    int32_t K_pad,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t code_id,
    int32_t add_mode) noexcept {
  static_assert(N_WAVES == 2 || N_WAVES == 4, "N_WAVES must be 2 or 4");
  constexpr int32_t kNTiles = N_WAVES * 2;        // 4 (64 N) or 8 (128 N)
  constexpr int32_t kNTileShift = (N_WAVES == 2) ? 2 : 3;
  constexpr int32_t kTotalWaves = N_WAVES * 2;    // 4 (bx=128) or 8 (bx=256)
  constexpr int32_t kWmShift = (N_WAVES == 2) ? 1 : 2;
  int32_t swz_bx = 0, swz_by = 0;
  muse_fitq2_swizzle_grid(swz_bx, swz_by);
  const int32_t m_base = swz_by * 64;
  const int32_t tiles_r = N >> 4;
  const int32_t num_wg_x = (tiles_r + kNTiles - 1) >> kNTileShift;
  if (swz_bx >= num_wg_x || m_base >= M) return;

  constexpr int32_t kWRawHalfStride =
      (FIXED_CODE == 0) ? 64 : (FIXED_CODE == 1) ? 80 : (FIXED_CODE == 2) ? 96 : 112;
  alignas(16) __shared__ muse_fitq2_sxq_elem_t sXq[64][kFitq2SXqCols];
  alignas(16) __shared__ float2 sXds[64];
  alignas(16) __shared__ muse_fitq2_sw_elem_t sW[8][kNTiles][kFitq2SWLanes];
  alignas(16) __shared__ uint32_t sW_raw[kTotalWaves][kWRawHalfStride];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = (FIXED_CODE >= 0) ? __builtin_amdgcn_readfirstlane(tid >> 5) : (tid >> 5);
  const int32_t wm = wave >> kWmShift;         // 0 or 1
  const int32_t wn = wave & (N_WAVES - 1);     // 0..1 or 0..3
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t m_rem = min(64, M - m_base);
  const int32_t m_wbase = wm << 5;
  const int32_t m_rem_w = max(0, min(32, m_rem - m_wbase));
  const int32_t n_ksup = K_pad >> 7;
  const int32_t k_splits = static_cast<int32_t>(gridDim.z);
  const int32_t k_sid = static_cast<int32_t>(blockIdx.z);
  const int32_t ks_chunk = (n_ksup + k_splits - 1) / k_splits;
  const int32_t ks_beg = min(n_ksup, k_sid * ks_chunk);
  const int32_t ks_end = min(n_ksup, ks_beg + ks_chunk);
  const int32_t cid = (FIXED_CODE >= 0) ? FIXED_CODE : code_id;
  const uint32_t tw = muse_fitq2_tile_words(cid);
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(tw);
  const bool apply_scale_now = (k_splits == 1);
  float* __restrict__ y_slice = apply_scale_now
      ? y_out
      : (y_out + static_cast<size_t>(k_sid) * static_cast<size_t>(M) * static_cast<size_t>(N));
  const int32_t eff_stride = apply_scale_now ? dst_stride : N;
  const int32_t eff_col_off = apply_scale_now ? dst_col_off : 0;

  using kps::keel::gpu_compat::f32_vec8_t;
  auto store_ntile = [&](int32_t tr,
                         const f32_vec8_t& c0,
                         const f32_vec8_t& c1) __attribute__((always_inline)) {
    const int32_t out_n = (tr << 4) + l16;
    if (out_n < N) {
      const float sc = apply_scale_now ? s_eff[out_n] : 1.0f;
      const int32_t am = apply_scale_now ? add_mode : 0;
      muse_fitq2_store_tile(y_slice, M, eff_stride, eff_col_off, m_base, m_wbase + 0, out_n, lhi, sc, am, c0);
      if (m_rem_w > 16) muse_fitq2_store_tile(y_slice, M, eff_stride, eff_col_off, m_base, m_wbase + 16, out_n, lhi, sc, am, c1);
    }
  };

  for (int32_t wg_x = swz_bx;
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr0 = (wg_x << kNTileShift) + (wn << 1);
    const int32_t tr1 = tr0 + 1;
    const bool has_row0 = (tr0 < tiles_r);
    const bool has_row1 = (tr1 < tiles_r);
    const uint32_t* __restrict__ row_tiles0 =
        tiles + (has_row0 ? static_cast<size_t>(tr0) * row_stride_u32 : size_t{0});
    const uint32_t* __restrict__ row_tiles1 =
        tiles + (has_row1 ? static_cast<size_t>(tr1) * row_stride_u32 : size_t{0});
    f32_vec8_t acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if constexpr (FIXED_CODE >= 0) {
      muse_fitq2_wmma128_prefill_body<FIXED_CODE, N_WAVES>(
          row_tiles0, has_row0, row_tiles1, has_row1, x_q8, x_ds, sXq, sXds, sW, sW_raw[wave],
          m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, lane, l16, lhi,
          acc00, acc01, acc10, acc11);
    } else {
      muse_fitq2_wmma128_prefill_dispatch<N_WAVES>(
          cid, row_tiles0, has_row0, row_tiles1, has_row1, x_q8, x_ds, sXq, sXds, sW, sW_raw[wave],
          m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, lane, l16, lhi,
          acc00, acc01, acc10, acc11);
    }
    if (m_rem_w > 0) {
      if (has_row0) store_ntile(tr0, acc00, acc10);
      if (has_row1) store_ntile(tr1, acc01, acc11);
    }
    if (wg_x + static_cast<int32_t>(gridDim.x) < num_wg_x) {
      muse_fitq2_lds_barrier();
    }
  }
}

#define ANNUL_DEFINE_FITQ2_WMMA128(NAME, CODE_VAL) \
  extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 16))) NAME( \
      const uint32_t* __restrict__ tiles, const float* __restrict__ s_eff, \
      const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds, \
      float* __restrict__ y_out, int32_t M, int32_t N, int32_t K_pad, \
      int32_t dst_col_off, int32_t dst_stride, int32_t code_id, int32_t add_mode) { \
    muse_fitq2_wmma128_prefill_entry<CODE_VAL, 4>(tiles, s_eff, x_q8, x_ds, y_out, M, N, K_pad, dst_col_off, dst_stride, code_id, add_mode); \
  }

ANNUL_DEFINE_FITQ2_WMMA128(k_muse_fitq2_t2_wmma128_prefill, 0)
ANNUL_DEFINE_FITQ2_WMMA128(k_muse_fitq2_t3_wmma128_prefill, 2)
ANNUL_DEFINE_FITQ2_WMMA128(k_muse_fitq2_t3p5_wmma128_prefill, 3)
ANNUL_DEFINE_FITQ2_WMMA128(k_muse_fitq2_wmma128_prefill, -1)

#undef ANNUL_DEFINE_FITQ2_WMMA128

#define ANNUL_DEFINE_FITQ2_WMMA64X64(NAME, CODE_VAL) \
  extern "C" __global__ void __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(6, 16))) NAME( \
      const uint32_t* __restrict__ tiles, const float* __restrict__ s_eff, \
      const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds, \
      float* __restrict__ y_out, int32_t M, int32_t N, int32_t K_pad, \
      int32_t dst_col_off, int32_t dst_stride, int32_t code_id, int32_t add_mode) { \
    muse_fitq2_wmma128_prefill_entry<CODE_VAL, 2>(tiles, s_eff, x_q8, x_ds, y_out, M, N, K_pad, dst_col_off, dst_stride, code_id, add_mode); \
  }

ANNUL_DEFINE_FITQ2_WMMA64X64(k_muse_fitq2_t2_wmma64x64_prefill, 0)
ANNUL_DEFINE_FITQ2_WMMA64X64(k_muse_fitq2_t3_wmma64x64_prefill, 2)
ANNUL_DEFINE_FITQ2_WMMA64X64(k_muse_fitq2_t3p5_wmma64x64_prefill, 3)
ANNUL_DEFINE_FITQ2_WMMA64X64(k_muse_fitq2_wmma64x64_prefill, -1)

#undef ANNUL_DEFINE_FITQ2_WMMA64X64

// 4b2. High-intensity AMDGPU 128x64 2x2 outer-product prefill WMMA for M >= 128
//      (Block=256 = 4 wm x 2 wn Wave32s, 32 M x 32 N per wave).
//      Each of the 8 waves loads & decodes ONLY 1 N-tile x 4 S-tiles (2.0x less decode ALU
//      and 2.0x less weight DRAM traffic per MAC than 64x128!), LDS <= 28.5 KiB -> 2 WGs/CU.
template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_wmma128x64_prefill_body(
    const uint32_t* __restrict__ load_row_tiles,
    bool has_load,
    bool has_compute,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    muse_fitq2_sxq_elem_t (*sXq)[kFitq2SXqCols],
    float2* __restrict__ sXds,
    muse_fitq2_sw_elem_t (*sW)[4][kFitq2SWLanes],
    uint32_t* __restrict__ w_raw,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    int32_t tid,
    int32_t wm,
    int32_t wn,
    int32_t load_nt,
    int32_t load_sh,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t& acc00,
    kps::keel::gpu_compat::f32_vec8_t& acc01,
    kps::keel::gpu_compat::f32_vec8_t& acc10,
    kps::keel::gpu_compat::f32_vec8_t& acc11) noexcept {
  if (ks_beg >= ks_end) return;
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u;
  const int32_t c8 = tid & 7;
  const int32_t mr0 = tid >> 3;        // 0..31 across 256 threads
  const int32_t m_wbase = wm << 5;     // 0, 32, 64, 96
  const int32_t n_wbase = wn << 1;     // 0 or 2
  const int32_t s_base = load_sh << 2; // 0 (S=0..3) or 4 (S=4..7)
  uint32_t i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
  muse_fitq2_row_window_params<CODE_ID>(static_cast<uint32_t>(l16), i0, i1, i2, bo0);

  const uint32_t* __restrict__ tptr =
      load_row_tiles + static_cast<size_t>(ks_beg * 8 + s_base) * kTW;

  uint4 x_pf[4];
  float2 xds_pf = make_float2(0.0f, 0.0f);
  uint4 pf = make_uint4(0u, 0u, 0u, 0u);
  muse_fitq2_load_x_pf<4, 32, 128>(x_q8, x_ds, m_base, m_rem, K_pad, n_ksup, ks_beg, tid, mr0, c8, x_pf, xds_pf);
  muse_fitq2_load_1x_half_nt<CODE_ID>(tptr, has_load, lane, pf);

#pragma unroll 1
  for (int32_t ks = ks_beg; ks < ks_end; ++ks) {
    const bool has_next = (ks + 1 < ks_end);

    muse_fitq2_store_x_pf<4, 32, 128>(sXq, sXds, tid, mr0, c8, x_pf, xds_pf);
    muse_fitq2_decode_1x_half_to_sW<CODE_ID, 4>(
        w_raw, pf, has_load, sW, s_base, load_nt, lane, l16, lhi, i0, i1, i2, bo0);
    muse_fitq2_lds_barrier();

    if (has_next) {
      muse_fitq2_load_x_pf<4, 32, 128>(x_q8, x_ds, m_base, m_rem, K_pad, n_ksup, ks + 1, tid, mr0, c8, x_pf, xds_pf);
      tptr += static_cast<size_t>(8) * kTW;
      muse_fitq2_load_1x_half_nt<CODE_ID>(tptr, has_load, lane, pf);
    }

    if (has_compute) {
      muse_fitq2_wmma_2x2_compute_amd<CODE_ID, 4>(
          sXq, sXds, sW, m_wbase, n_wbase, lane, l16, lhi, acc00, acc01, acc10, acc11);
    }
    if (has_next) muse_fitq2_lds_barrier();
  }
}

__device__ __forceinline__ void muse_fitq2_wmma128x64_prefill_dispatch(
    int32_t code_id,
    const uint32_t* __restrict__ load_row_tiles,
    bool has_load,
    bool has_compute,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    muse_fitq2_sxq_elem_t (*sXq)[kFitq2SXqCols],
    float2* __restrict__ sXds,
    muse_fitq2_sw_elem_t (*sW)[4][kFitq2SWLanes],
    uint32_t* __restrict__ w_raw,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    int32_t tid,
    int32_t wm,
    int32_t wn,
    int32_t load_nt,
    int32_t load_sh,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t& acc00,
    kps::keel::gpu_compat::f32_vec8_t& acc01,
    kps::keel::gpu_compat::f32_vec8_t& acc10,
    kps::keel::gpu_compat::f32_vec8_t& acc11) noexcept {
  switch (code_id) {
    case 0: muse_fitq2_wmma128x64_prefill_body<0>(load_row_tiles, has_load, has_compute, x_q8, x_ds, sXq, sXds, sW, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, load_nt, load_sh, lane, l16, lhi, acc00, acc01, acc10, acc11); break;
    case 1: muse_fitq2_wmma128x64_prefill_body<1>(load_row_tiles, has_load, has_compute, x_q8, x_ds, sXq, sXds, sW, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, load_nt, load_sh, lane, l16, lhi, acc00, acc01, acc10, acc11); break;
    case 2: muse_fitq2_wmma128x64_prefill_body<2>(load_row_tiles, has_load, has_compute, x_q8, x_ds, sXq, sXds, sW, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, load_nt, load_sh, lane, l16, lhi, acc00, acc01, acc10, acc11); break;
    case 3: muse_fitq2_wmma128x64_prefill_body<3>(load_row_tiles, has_load, has_compute, x_q8, x_ds, sXq, sXds, sW, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, load_nt, load_sh, lane, l16, lhi, acc00, acc01, acc10, acc11); break;
    default: muse_fitq2_wmma128x64_prefill_body<4>(load_row_tiles, has_load, has_compute, x_q8, x_ds, sXq, sXds, sW, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, load_nt, load_sh, lane, l16, lhi, acc00, acc01, acc10, acc11); break;
  }
}

template <int FIXED_CODE>
__device__ __forceinline__ void muse_fitq2_wmma128x64_prefill_entry(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    float* __restrict__ y_out,
    int32_t M,
    int32_t N,
    int32_t K_pad,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t code_id,
    int32_t add_mode) noexcept {
  int32_t swz_bx = 0, swz_by = 0;
  muse_fitq2_swizzle_grid(swz_bx, swz_by);
  const int32_t m_base = swz_by * 128;
  const int32_t tiles_r = N >> 4;
  const int32_t num_wg_x = (tiles_r + 3) >> 2;
  if (swz_bx >= num_wg_x || m_base >= M) return;

  constexpr int32_t kWRawHalfStride =
      (FIXED_CODE == 0) ? 64 : (FIXED_CODE == 1) ? 80 : (FIXED_CODE == 2) ? 96 : 112;
  alignas(16) __shared__ muse_fitq2_sxq_elem_t sXq[128][kFitq2SXqCols];
  alignas(16) __shared__ float2 sXds[128];
  alignas(16) __shared__ muse_fitq2_sw_elem_t sW[8][4][kFitq2SWLanes];
  alignas(16) __shared__ uint32_t sW_raw[8][kWRawHalfStride];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = (FIXED_CODE >= 0) ? __builtin_amdgcn_readfirstlane(tid >> 5) : (tid >> 5);
  const int32_t wm = wave >> 1;      // 0..3 (32 M-rows each -> 128 M-rows)
  const int32_t wn = wave & 1;       // 0..1 (32 N-cols each -> 64 N-cols)
  const int32_t load_nt = wave >> 1; // 0..3 (4 N-tiles)
  const int32_t load_sh = wave & 1;  // 0 (S=0..3) or 1 (S=4..7)
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t m_rem = min(128, M - m_base);
  const int32_t m_wbase = wm << 5;
  const int32_t m_rem_w = max(0, min(32, m_rem - m_wbase));
  const int32_t n_ksup = K_pad >> 7;
  const int32_t k_splits = static_cast<int32_t>(gridDim.z);
  const int32_t k_sid = static_cast<int32_t>(blockIdx.z);
  const int32_t ks_chunk = (n_ksup + k_splits - 1) / k_splits;
  const int32_t ks_beg = min(n_ksup, k_sid * ks_chunk);
  const int32_t ks_end = min(n_ksup, ks_beg + ks_chunk);
  const int32_t cid = (FIXED_CODE >= 0) ? FIXED_CODE : code_id;
  const uint32_t tw = muse_fitq2_tile_words(cid);
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(tw);
  const bool apply_scale_now = (k_splits == 1);
  float* __restrict__ y_slice = apply_scale_now
      ? y_out
      : (y_out + static_cast<size_t>(k_sid) * static_cast<size_t>(M) * static_cast<size_t>(N));
  const int32_t eff_stride = apply_scale_now ? dst_stride : N;
  const int32_t eff_col_off = apply_scale_now ? dst_col_off : 0;

  using kps::keel::gpu_compat::f32_vec8_t;
  auto store_ntile = [&](int32_t tr,
                         const f32_vec8_t& c0,
                         const f32_vec8_t& c1) __attribute__((always_inline)) {
    const int32_t out_n = (tr << 4) + l16;
    if (out_n < N) {
      const float sc = apply_scale_now ? s_eff[out_n] : 1.0f;
      const int32_t am = apply_scale_now ? add_mode : 0;
      muse_fitq2_store_tile(y_slice, M, eff_stride, eff_col_off, m_base, m_wbase + 0, out_n, lhi, sc, am, c0);
      if (m_rem_w > 16) muse_fitq2_store_tile(y_slice, M, eff_stride, eff_col_off, m_base, m_wbase + 16, out_n, lhi, sc, am, c1);
    }
  };

  for (int32_t wg_x = swz_bx;
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr_load = (wg_x << 2) + load_nt;
    const bool has_load = (tr_load < tiles_r);
    const int32_t tr0 = (wg_x << 2) + (wn << 1);
    const int32_t tr1 = tr0 + 1;
    const bool has_row0 = (tr0 < tiles_r);
    const bool has_row1 = (tr1 < tiles_r);
    const uint32_t* __restrict__ load_row_tiles =
        tiles + (has_load ? static_cast<size_t>(tr_load) * row_stride_u32 : size_t{0});
    f32_vec8_t acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if constexpr (FIXED_CODE >= 0) {
      muse_fitq2_wmma128x64_prefill_body<FIXED_CODE>(
          load_row_tiles, has_load, has_row0, x_q8, x_ds, sXq, sXds, sW, sW_raw[wave],
          m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, load_nt, load_sh,
          lane, l16, lhi, acc00, acc01, acc10, acc11);
    } else {
      muse_fitq2_wmma128x64_prefill_dispatch(
          cid, load_row_tiles, has_load, has_row0, x_q8, x_ds, sXq, sXds, sW, sW_raw[wave],
          m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, load_nt, load_sh,
          lane, l16, lhi, acc00, acc01, acc10, acc11);
    }
    if (m_rem_w > 0) {
      if (has_row0) store_ntile(tr0, acc00, acc10);
      if (has_row1) store_ntile(tr1, acc01, acc11);
    }
    if (wg_x + static_cast<int32_t>(gridDim.x) < num_wg_x) {
      muse_fitq2_lds_barrier();
    }
  }
}

#define ANNUL_DEFINE_FITQ2_WMMA128X64(NAME, CODE_VAL) \
  extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 16))) NAME( \
      const uint32_t* __restrict__ tiles, const float* __restrict__ s_eff, \
      const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds, \
      float* __restrict__ y_out, int32_t M, int32_t N, int32_t K_pad, \
      int32_t dst_col_off, int32_t dst_stride, int32_t code_id, int32_t add_mode) { \
    muse_fitq2_wmma128x64_prefill_entry<CODE_VAL>(tiles, s_eff, x_q8, x_ds, y_out, M, N, K_pad, dst_col_off, dst_stride, code_id, add_mode); \
  }

ANNUL_DEFINE_FITQ2_WMMA128X64(k_muse_fitq2_t2_wmma128x64_prefill, 0)
ANNUL_DEFINE_FITQ2_WMMA128X64(k_muse_fitq2_t3_wmma128x64_prefill, 2)
ANNUL_DEFINE_FITQ2_WMMA128X64(k_muse_fitq2_t3p5_wmma128x64_prefill, 3)
ANNUL_DEFINE_FITQ2_WMMA128X64(k_muse_fitq2_wmma128x64_prefill, -1)

#undef ANNUL_DEFINE_FITQ2_WMMA128X64

// 4c. Fused AMDGPU t3 / t3p5 MLP gate+up WMMA + SiLU + mlp_down suh + FWHT-128 + FITQ2 quantize.
//     m16/m32: Block=256 (1x8 wave layout for M<=32 decode/verify).
//     m64:     Block=256 (2x2 outer-product: 2 wm x 4 wn, 64x128 tile, shared sW[8][8][16],
//              non-temporal weight bursts, zero v_permlanex16_b32, 31.2 KiB LDS -> 2 WGs/CU).
template <int CODE_ID, int M_TILES>
__device__ __forceinline__ void muse_fitq2_mlp_gu_swiglu_prep_x_entry(
    const uint32_t* __restrict__ tiles_g,
    const float* __restrict__ s_eff_g,
    const uint32_t* __restrict__ tiles_u,
    const float* __restrict__ s_eff_u,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    const uint8_t* __restrict__ suh_bits_dn,
    int8_t* __restrict__ x_q8_dn,
    float2* __restrict__ x_ds_dn,
    int32_t M,
    int32_t H,
    int32_t K_pad) noexcept {
  constexpr int32_t kMRows = M_TILES * 16;
  constexpr uint32_t kTW = (CODE_ID == 3) ? 28u : 24u;  // t3: 192 u32 (48 u4), t3p5: 224 u32 (56 u4)
  constexpr int32_t kSupU32 = static_cast<int32_t>(kTW) * 8;
  constexpr int32_t kExtraU4 = (kSupU32 >> 2) - 32;  // 16 for t3, 24 for t3p5
  const int32_t blk = static_cast<int32_t>(blockIdx.x);
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kMRows;
  if (m_base >= M || (blk << 7) >= H) return;

  __shared__ union {
    struct {
      alignas(16) uint4 sXq[kMRows][8];
      alignas(16) float2 sXds[kMRows];
      alignas(16) uint32_t sW_raw[8][kSupU32];
    } gemm;
    alignas(16) float sH[16][128];
  } smem;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t c8 = tid & 7;
  const int32_t mr0 = tid >> 3;  // 0..31 across 256 threads
  const int32_t m_rem = min(kMRows, M - m_base);
  const int32_t n_ksup = K_pad >> 7;
  const int32_t tr = (blk << 3) + wave;
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(kTW);
  const uint32_t* __restrict__ tp_g = tiles_g + static_cast<size_t>(tr) * row_stride_u32;
  const uint32_t* __restrict__ tp_u = tiles_u + static_cast<size_t>(tr) * row_stride_u32;
  uint32_t* __restrict__ w_raw = smem.gemm.sW_raw[wave];
  uint4* __restrict__ w_raw4 = reinterpret_cast<uint4*>(w_raw);

  uint32_t i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
  muse_fitq2_row_window_params<CODE_ID>(static_cast<uint32_t>(l16), i0, i1, i2, bo0);

  auto load_burst = [&](const uint32_t* __restrict__ p, uint4& o0, uint4& o1) __attribute__((always_inline)) {
    const uint4* __restrict__ p4 = reinterpret_cast<const uint4*>(p);
    o0 = p4[lane];
    if (lane < kExtraU4) o1 = p4[32 + lane];
  };
  auto store_burst = [&](const uint4& v0, const uint4& v1) __attribute__((always_inline)) {
    w_raw4[lane] = v0;
    if (lane < kExtraU4) w_raw4[32 + lane] = v1;
  };

  using kps::keel::gpu_compat::f32_vec8_t;
  f32_vec8_t accG0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accG1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accG2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accG3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accU0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accU1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accU2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accU3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  uint4 pf0 = make_uint4(0u, 0u, 0u, 0u), pf1 = make_uint4(0u, 0u, 0u, 0u);
  if (n_ksup > 0) load_burst(tp_g, pf0, pf1);

#pragma unroll 1
  for (int32_t ks = 0; ks < n_ksup; ++ks) {
    const bool has_next = (ks + 1 < n_ksup);
    const int32_t gk = (ks << 7) + (c8 << 4);
    if constexpr (M_TILES == 1) {
      if (mr0 < 16) {
        smem.gemm.sXq[mr0][c8 ^ (mr0 & 7)] = (mr0 < m_rem)
            ? *reinterpret_cast<const uint4*>(
                  x_q8 + static_cast<size_t>(m_base + mr0) * static_cast<size_t>(K_pad) + gk)
            : make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      smem.gemm.sXq[mr0][c8 ^ (mr0 & 7)] = (mr0 < m_rem)
          ? *reinterpret_cast<const uint4*>(
                x_q8 + static_cast<size_t>(m_base + mr0) * static_cast<size_t>(K_pad) + gk)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < kMRows) {
      smem.gemm.sXds[tid] = (tid < m_rem)
          ? x_ds[static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_ksup) + ks]
          : make_float2(0.0f, 0.0f);
    }
    store_burst(pf0, pf1);
    muse_fitq2_lds_barrier();

    // Prefetch up weights into pf0/pf1 while computing gate WMMAs.
    load_burst(tp_u, pf0, pf1);
    muse_fitq2_wmma_ksup_compute_amd<CODE_ID, M_TILES, (M_TILES == 1 ? 4 : (M_TILES == 2 ? 2 : 1))>(
        smem.gemm.sXq, smem.gemm.sXds, w_raw, l16, lhi, i0, i1, i2, bo0,
        accG0, accG1, accG2, accG3);

    // Stage up weights into wave-private sW_raw (no barrier needed), prefetch ks+1 gate!
    store_burst(pf0, pf1);
    kps::keel::gpu_compat::wait_lds();
    if (has_next) {
      tp_g += static_cast<size_t>(8) * kTW;
      tp_u += static_cast<size_t>(8) * kTW;
      load_burst(tp_g, pf0, pf1);
    }
    muse_fitq2_wmma_ksup_compute_amd<CODE_ID, M_TILES, (M_TILES == 1 ? 4 : (M_TILES == 2 ? 2 : 1))>(
        smem.gemm.sXq, smem.gemm.sXds, w_raw, l16, lhi, i0, i1, i2, bo0,
        accU0, accU1, accU2, accU3);
    if (has_next) muse_fitq2_lds_barrier();
  }

  // Epilogue: wait for GEMM LDS use before reusing union smem.sH[16][128].
  muse_fitq2_lds_barrier();
  const int32_t out_col = (blk << 7) + (wave << 4) + l16;
  const float sg = s_eff_g[out_col];
  const float su = s_eff_u[out_col];
  const float sgn_col = (suh_bits_dn != nullptr) ? muse_exl3_sign_at(suh_bits_dn, out_col) : 1.0f;
  const int32_t n_hblk = H >> 7;

  auto emit_swiglu_tile = [&](int32_t mt, const f32_vec8_t& ag, const f32_vec8_t& au, bool need_post_sync)
      __attribute__((always_inline)) {
    const int32_t m_tile_base = m_base + (mt << 4);
    if (m_tile_base >= M) return;
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t r_loc = kps::keel::gpu_compat::wmma_row_off(lhi, k);
      const float g = sg * ag[k];
      const float val = (g / (1.0f + expf(-g))) * (su * au[k]);
      smem.sH[r_loc][(wave << 4) + l16] = val * sgn_col;
    }
    muse_fitq2_lds_barrier();
#pragma unroll 1
    for (int32_t pass = 0; pass < 2; ++pass) {
      const int32_t r = wave + (pass << 3);
      const int32_t gm = m_tile_base + r;
      if (gm < M) {
        float4 v = *reinterpret_cast<const float4*>(&smem.sH[r][lane << 2]);
        if (suh_bits_dn != nullptr) muse_exl3_fwht128_wave32(v, lane);
        muse_fitq2_quant_store_wave32(v, x_q8_dn, x_ds_dn, gm, blk, H, n_hblk, lane);
      }
    }
    if (need_post_sync) muse_fitq2_lds_barrier();
  };

  emit_swiglu_tile(0, accG0, accU0, M_TILES > 1);
  if constexpr (M_TILES >= 2) emit_swiglu_tile(1, accG1, accU1, false);
}

#define ANNUL_DEFINE_FITQ2_MLP_SWIGLU(NAME, CODE_VAL, MT) \
  extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 16))) NAME( \
      const uint32_t* __restrict__ tiles_g, const float* __restrict__ s_eff_g, \
      const uint32_t* __restrict__ tiles_u, const float* __restrict__ s_eff_u, \
      const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds, \
      const uint8_t* __restrict__ suh_bits_dn, \
      int8_t* __restrict__ x_q8_dn, float2* __restrict__ x_ds_dn, \
      int32_t M, int32_t H, int32_t K_pad) { \
    muse_fitq2_mlp_gu_swiglu_prep_x_entry<CODE_VAL, MT>( \
        tiles_g, s_eff_g, tiles_u, s_eff_u, x_q8, x_ds, suh_bits_dn, x_q8_dn, x_ds_dn, M, H, K_pad); \
  }

ANNUL_DEFINE_FITQ2_MLP_SWIGLU(k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m16, 2, 1)
ANNUL_DEFINE_FITQ2_MLP_SWIGLU(k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m32, 2, 2)
ANNUL_DEFINE_FITQ2_MLP_SWIGLU(k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x_m16, 3, 1)
ANNUL_DEFINE_FITQ2_MLP_SWIGLU(k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x_m32, 3, 2)

#undef ANNUL_DEFINE_FITQ2_MLP_SWIGLU

// Shared 32-row SwiGLU + suh + FWHT-128 + FITQ2 quantize (q8 or s4) epilogue pass over smem.sH[32][128].
// Composed by m64, m128, m64_iu4, and m128_iu4 (uses shared muse_fitq2_quant_store_s4_wave32 above).
template <int N_WAVES, int N_PASSES, bool IS_S4 = false>
__device__ __forceinline__ void muse_fitq2_mlp_2x2_epilogue_amd(
    float (*sH)[128],
    const float* __restrict__ s_eff_g,
    const float* __restrict__ s_eff_u,
    const uint8_t* __restrict__ suh_bits_dn,
    void* __restrict__ x_q_dn,
    float2* __restrict__ x_ds_dn,
    int32_t blk,
    int32_t m_base,
    int32_t M,
    int32_t H,
    int32_t wave,
    int32_t wm,
    int32_t wn,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    float clip,
    const kps::keel::gpu_compat::f32_vec8_t& ag00,
    const kps::keel::gpu_compat::f32_vec8_t& ag01,
    const kps::keel::gpu_compat::f32_vec8_t& ag10,
    const kps::keel::gpu_compat::f32_vec8_t& ag11,
    const kps::keel::gpu_compat::f32_vec8_t& au00,
    const kps::keel::gpu_compat::f32_vec8_t& au01,
    const kps::keel::gpu_compat::f32_vec8_t& au10,
    const kps::keel::gpu_compat::f32_vec8_t& au11) noexcept {
  const int32_t col0 = (wn << 5) + l16;
  const int32_t col1 = col0 + 16;
  const int32_t gcol0 = (blk << 7) + col0;
  const int32_t gcol1 = gcol0 + 16;
  const float sg0 = s_eff_g[gcol0], sg1 = s_eff_g[gcol1];
  const float su0 = s_eff_u[gcol0], su1 = s_eff_u[gcol1];
  const float sgn0 = (suh_bits_dn != nullptr) ? muse_exl3_sign_at(suh_bits_dn, gcol0) : 1.0f;
  const float sgn1 = (suh_bits_dn != nullptr) ? muse_exl3_sign_at(suh_bits_dn, gcol1) : 1.0f;
  const int32_t n_hblk = H >> 7;

#pragma unroll 1
  for (int32_t mh = 0; mh < N_PASSES; ++mh) {
    const int32_t m_half_base = m_base + (mh << 5);
    if (m_half_base >= M) break;
    muse_fitq2_lds_barrier();
    if (wm == mh) {
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t r0 = kps::keel::gpu_compat::wmma_row_off(lhi, k);
        const float g00 = sg0 * ag00[k];
        const float g01 = sg1 * ag01[k];
        const float g10 = sg0 * ag10[k];
        const float g11 = sg1 * ag11[k];
        sH[r0][col0] = (g00 / (1.0f + expf(-g00))) * (su0 * au00[k]) * sgn0;
        sH[r0][col1] = (g01 / (1.0f + expf(-g01))) * (su1 * au01[k]) * sgn1;
        sH[r0 + 16][col0] = (g10 / (1.0f + expf(-g10))) * (su0 * au10[k]) * sgn0;
        sH[r0 + 16][col1] = (g11 / (1.0f + expf(-g11))) * (su1 * au11[k]) * sgn1;
      }
    }
    muse_fitq2_lds_barrier();
#pragma unroll 1
    for (int32_t rr = wave; rr < 32; rr += N_WAVES) {
      const int32_t gm = m_half_base + rr;
      if (gm < M) {
        float4 v = *reinterpret_cast<const float4*>(&sH[rr][lane << 2]);
        if (suh_bits_dn != nullptr) muse_exl3_fwht128_wave32(v, lane);
        if constexpr (IS_S4) {
          muse_fitq2_quant_store_s4_wave32(
              v, reinterpret_cast<uint8_t*>(x_q_dn), x_ds_dn, gm, blk, H, n_hblk, lane, clip);
        } else {
          (void)clip;
          muse_fitq2_quant_store_wave32(
              v, reinterpret_cast<int8_t*>(x_q_dn), x_ds_dn, gm, blk, H, n_hblk, lane);
        }
      }
    }
  }
}

template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_mlp_gu_swiglu_prep_x_m64_entry(
    const uint32_t* __restrict__ tiles_g,
    const float* __restrict__ s_eff_g,
    const uint32_t* __restrict__ tiles_u,
    const float* __restrict__ s_eff_u,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    const uint8_t* __restrict__ suh_bits_dn,
    int8_t* __restrict__ x_q8_dn,
    float2* __restrict__ x_ds_dn,
    int32_t M,
    int32_t H,
    int32_t K_pad) noexcept {
  constexpr uint32_t kTW = (CODE_ID == 3) ? 28u : 24u;
  constexpr int32_t kWRawHalfStride = (CODE_ID == 3) ? 112 : 96;
  int32_t blk = 0, swz_by = 0;
  muse_fitq2_swizzle_grid(blk, swz_by);
  const int32_t m_base = swz_by * 64;
  if (m_base >= M || (blk << 7) >= H) return;

  __shared__ union {
    struct {
      alignas(16) muse_fitq2_sxq_elem_t sXq[64][kFitq2SXqCols];
      alignas(16) float2 sXds[64];
      alignas(16) muse_fitq2_sw_elem_t sW[8][8][kFitq2SWLanes];
      alignas(16) uint32_t sW_raw[8][kWRawHalfStride];
    } gemm;
    alignas(16) float sH[32][128];
  } smem;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t wm = wave >> 2;        // 0 (M 0..31) or 1 (M 32..63)
  const int32_t wn = wave & 3;         // 0..3 (32 N-cols each -> 128 cols)
  const int32_t m_wbase = wm << 5;     // 0 or 32
  const int32_t n_wbase = wn << 1;     // 0, 2, 4, 6
  const int32_t s_base = wm << 2;      // 0 (S=0..3) or 4 (S=4..7)
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t c8 = tid & 7;
  const int32_t mr0 = tid >> 3;        // 0..31 across 256 threads
  const int32_t m_rem = min(64, M - m_base);
  const int32_t n_ksup = K_pad >> 7;

  const int32_t tr0 = (blk << 3) + n_wbase;
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(kTW);
  const size_t tr0_off = static_cast<size_t>(tr0) * row_stride_u32 + static_cast<size_t>(s_base) * kTW;
  const uint32_t* __restrict__ tp_g0 = tiles_g + tr0_off;
  const uint32_t* __restrict__ tp_g1 = tp_g0 + row_stride_u32;
  const uint32_t* __restrict__ tp_u0 = tiles_u + tr0_off;
  const uint32_t* __restrict__ tp_u1 = tp_u0 + row_stride_u32;
  uint32_t* __restrict__ w_raw = smem.gemm.sW_raw[wave];

  uint32_t i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
  muse_fitq2_row_window_params<CODE_ID>(static_cast<uint32_t>(l16), i0, i1, i2, bo0);

  using kps::keel::gpu_compat::f32_vec8_t;
  f32_vec8_t ag00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t ag01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t ag10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t ag11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  uint4 x_pf[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  float2 xds_pf = make_float2(0.0f, 0.0f);
  uint4 pf0 = make_uint4(0u, 0u, 0u, 0u), pf1 = make_uint4(0u, 0u, 0u, 0u);
  if (n_ksup > 0) {
    muse_fitq2_load_x_pf<2, 32, 64>(x_q8, x_ds, m_base, m_rem, K_pad, n_ksup, 0, tid, mr0, c8, x_pf, xds_pf);
    muse_fitq2_load_1x_half_nt<CODE_ID>(tp_g0, true, lane, pf0);
    muse_fitq2_load_1x_half_nt<CODE_ID>(tp_g1, true, lane, pf1);
  }

#pragma unroll 1
  for (int32_t ks = 0; ks < n_ksup; ++ks) {
    const bool has_next = (ks + 1 < n_ksup);

    muse_fitq2_store_x_pf<2, 32, 64>(smem.gemm.sXq, smem.gemm.sXds, tid, mr0, c8, x_pf, xds_pf);
    muse_fitq2_decode_1x_half_to_sW<CODE_ID, 8>(
        w_raw, pf0, true, smem.gemm.sW, s_base, n_wbase, lane, l16, lhi, i0, i1, i2, bo0);
    muse_fitq2_decode_1x_half_to_sW<CODE_ID, 8>(
        w_raw, pf1, true, smem.gemm.sW, s_base, n_wbase + 1, lane, l16, lhi, i0, i1, i2, bo0);
    muse_fitq2_lds_barrier();

    muse_fitq2_load_1x_half_nt<CODE_ID>(tp_u0, true, lane, pf0);
    muse_fitq2_load_1x_half_nt<CODE_ID>(tp_u1, true, lane, pf1);
    muse_fitq2_wmma_2x2_compute_amd<CODE_ID, 8>(
        smem.gemm.sXq, smem.gemm.sXds, smem.gemm.sW, m_wbase, n_wbase, lane, l16, lhi, ag00, ag01, ag10, ag11);
    muse_fitq2_lds_barrier();

    muse_fitq2_decode_1x_half_to_sW<CODE_ID, 8>(
        w_raw, pf0, true, smem.gemm.sW, s_base, n_wbase, lane, l16, lhi, i0, i1, i2, bo0);
    muse_fitq2_decode_1x_half_to_sW<CODE_ID, 8>(
        w_raw, pf1, true, smem.gemm.sW, s_base, n_wbase + 1, lane, l16, lhi, i0, i1, i2, bo0);
    muse_fitq2_lds_barrier();

    if (has_next) {
      tp_g0 += static_cast<size_t>(8) * kTW;
      tp_g1 += static_cast<size_t>(8) * kTW;
      tp_u0 += static_cast<size_t>(8) * kTW;
      tp_u1 += static_cast<size_t>(8) * kTW;
      muse_fitq2_load_1x_half_nt<CODE_ID>(tp_g0, true, lane, pf0);
      muse_fitq2_load_1x_half_nt<CODE_ID>(tp_g1, true, lane, pf1);
      muse_fitq2_load_x_pf<2, 32, 64>(x_q8, x_ds, m_base, m_rem, K_pad, n_ksup, ks + 1, tid, mr0, c8, x_pf, xds_pf);
    }
    muse_fitq2_wmma_2x2_compute_amd<CODE_ID, 8>(
        smem.gemm.sXq, smem.gemm.sXds, smem.gemm.sW, m_wbase, n_wbase, lane, l16, lhi, au00, au01, au10, au11);
    if (has_next) muse_fitq2_lds_barrier();
  }

  muse_fitq2_mlp_2x2_epilogue_amd<8, 2, false>(
      smem.sH, s_eff_g, s_eff_u, suh_bits_dn, x_q8_dn, x_ds_dn,
      blk, m_base, M, H, wave, wm, wn, lane, l16, lhi, 0.0f,
      ag00, ag01, ag10, ag11, au00, au01, au10, au11);
}

extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 16)))
k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m64(
    const uint32_t* __restrict__ tiles_g, const float* __restrict__ s_eff_g,
    const uint32_t* __restrict__ tiles_u, const float* __restrict__ s_eff_u,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    const uint8_t* __restrict__ suh_bits_dn,
    int8_t* __restrict__ x_q8_dn, float2* __restrict__ x_ds_dn,
    int32_t M, int32_t H, int32_t K_pad) {
  muse_fitq2_mlp_gu_swiglu_prep_x_m64_entry<2>(
      tiles_g, s_eff_g, tiles_u, s_eff_u, x_q8, x_ds, suh_bits_dn, x_q8_dn, x_ds_dn, M, H, K_pad);
}

extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 16)))
k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x_m64(
    const uint32_t* __restrict__ tiles_g, const float* __restrict__ s_eff_g,
    const uint32_t* __restrict__ tiles_u, const float* __restrict__ s_eff_u,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    const uint8_t* __restrict__ suh_bits_dn,
    int8_t* __restrict__ x_q8_dn, float2* __restrict__ x_ds_dn,
    int32_t M, int32_t H, int32_t K_pad) {
  muse_fitq2_mlp_gu_swiglu_prep_x_m64_entry<3>(
      tiles_g, s_eff_g, tiles_u, s_eff_u, x_q8, x_ds, suh_bits_dn, x_q8_dn, x_ds_dn, M, H, K_pad);
}

// 512-thread 128x128 fused t3/t3p5 MLP gate+up+SwiGLU+FWHT128+quantize for M >= 128.
// 16 waves = 4 wm x 4 wn (32 M x 32 N per wave, 1 WG/CU = 16 waves/CU = 8 waves/SIMD32).
// Each wave loads & decodes ONLY 1 N-tile x 4 S-tiles per matrix -> 2.0x less weight DRAM
// and 2.0x less decode ALU per MAC than m64 at identical 16 waves/CU occupancy!
template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_mlp_gu_swiglu_prep_x_m128_entry(
    const uint32_t* __restrict__ tiles_g,
    const float* __restrict__ s_eff_g,
    const uint32_t* __restrict__ tiles_u,
    const float* __restrict__ s_eff_u,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    const uint8_t* __restrict__ suh_bits_dn,
    int8_t* __restrict__ x_q8_dn,
    float2* __restrict__ x_ds_dn,
    int32_t M,
    int32_t H,
    int32_t K_pad) {
  constexpr uint32_t kTW = (CODE_ID == 3) ? 28u : 24u;
  constexpr int32_t kWRawHalfStride = (CODE_ID == 3) ? 112 : 96;
  int32_t blk = 0, swz_by = 0;
  muse_fitq2_swizzle_grid(blk, swz_by);
  const int32_t m_base = swz_by * 128;
  if (m_base >= M || (blk << 7) >= H) return;

  __shared__ union {
    struct {
      alignas(16) muse_fitq2_sxq_elem_t sXq[128][kFitq2SXqCols];
      alignas(16) float2 sXds[128];
      alignas(16) muse_fitq2_sw_elem_t sW[8][8][kFitq2SWLanes];
      alignas(16) uint32_t sW_raw[16][kWRawHalfStride];
    } gemm;
    alignas(16) float sH[32][128];
  } smem;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t wm = wave >> 2;        // 0..3 (32 M-rows each -> 128 M-rows)
  const int32_t wn = wave & 3;         // 0..3 (32 N-cols each -> 128 N-cols)
  const int32_t load_nt = wave >> 1;   // 0..7 (8 N-tiles)
  const int32_t load_sh = wave & 1;    // 0 (S=0..3) or 1 (S=4..7)
  const int32_t m_wbase = wm << 5;     // 0, 32, 64, 96
  const int32_t n_wbase = wn << 1;     // 0, 2, 4, 6
  const int32_t s_base = load_sh << 2; // 0 or 4
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t c8 = tid & 7;
  const int32_t mr0 = tid >> 3;        // 0..63 across 512 threads
  const int32_t m_rem = min(128, M - m_base);
  const int32_t n_ksup = K_pad >> 7;

  const int32_t tr_load = (blk << 3) + load_nt;
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(kTW);
  const size_t tr_off = static_cast<size_t>(tr_load) * row_stride_u32 + static_cast<size_t>(s_base) * kTW;
  const uint32_t* __restrict__ tp_g = tiles_g + tr_off;
  const uint32_t* __restrict__ tp_u = tiles_u + tr_off;
  uint32_t* __restrict__ w_raw = smem.gemm.sW_raw[wave];

  uint32_t i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
  muse_fitq2_row_window_params<CODE_ID>(static_cast<uint32_t>(l16), i0, i1, i2, bo0);

  using kps::keel::gpu_compat::f32_vec8_t;
  f32_vec8_t ag00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t ag01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t ag10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t ag11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  uint4 x_pf[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  float2 xds_pf = make_float2(0.0f, 0.0f);
  uint4 pf = make_uint4(0u, 0u, 0u, 0u);
  if (n_ksup > 0) {
    muse_fitq2_load_x_pf<2, 64, 128>(x_q8, x_ds, m_base, m_rem, K_pad, n_ksup, 0, tid, mr0, c8, x_pf, xds_pf);
    muse_fitq2_load_1x_half_nt<CODE_ID>(tp_g, true, lane, pf);
  }

#pragma unroll 1
  for (int32_t ks = 0; ks < n_ksup; ++ks) {
    const bool has_next = (ks + 1 < n_ksup);

    muse_fitq2_store_x_pf<2, 64, 128>(smem.gemm.sXq, smem.gemm.sXds, tid, mr0, c8, x_pf, xds_pf);
    muse_fitq2_decode_1x_half_to_sW<CODE_ID, 8>(
        w_raw, pf, true, smem.gemm.sW, s_base, load_nt, lane, l16, lhi, i0, i1, i2, bo0);
    muse_fitq2_lds_barrier();

    muse_fitq2_load_1x_half_nt<CODE_ID>(tp_u, true, lane, pf);
    muse_fitq2_wmma_2x2_compute_amd<CODE_ID, 8>(
        smem.gemm.sXq, smem.gemm.sXds, smem.gemm.sW, m_wbase, n_wbase, lane, l16, lhi, ag00, ag01, ag10, ag11);
    muse_fitq2_lds_barrier();

    muse_fitq2_decode_1x_half_to_sW<CODE_ID, 8>(
        w_raw, pf, true, smem.gemm.sW, s_base, load_nt, lane, l16, lhi, i0, i1, i2, bo0);
    muse_fitq2_lds_barrier();

    if (has_next) {
      tp_g += static_cast<size_t>(8) * kTW;
      tp_u += static_cast<size_t>(8) * kTW;
      muse_fitq2_load_1x_half_nt<CODE_ID>(tp_g, true, lane, pf);
      muse_fitq2_load_x_pf<2, 64, 128>(x_q8, x_ds, m_base, m_rem, K_pad, n_ksup, ks + 1, tid, mr0, c8, x_pf, xds_pf);
    }
    muse_fitq2_wmma_2x2_compute_amd<CODE_ID, 8>(
        smem.gemm.sXq, smem.gemm.sXds, smem.gemm.sW, m_wbase, n_wbase, lane, l16, lhi, au00, au01, au10, au11);
    if (has_next) muse_fitq2_lds_barrier();
  }

  muse_fitq2_mlp_2x2_epilogue_amd<16, 4, false>(
      smem.sH, s_eff_g, s_eff_u, suh_bits_dn, x_q8_dn, x_ds_dn,
      blk, m_base, M, H, wave, wm, wn, lane, l16, lhi, 0.0f,
      ag00, ag01, ag10, ag11, au00, au01, au10, au11);
}

extern "C" __global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8, 16)))
k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m128(
    const uint32_t* __restrict__ tiles_g, const float* __restrict__ s_eff_g,
    const uint32_t* __restrict__ tiles_u, const float* __restrict__ s_eff_u,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    const uint8_t* __restrict__ suh_bits_dn,
    int8_t* __restrict__ x_q8_dn, float2* __restrict__ x_ds_dn,
    int32_t M, int32_t H, int32_t K_pad) {
  muse_fitq2_mlp_gu_swiglu_prep_x_m128_entry<2>(
      tiles_g, s_eff_g, tiles_u, s_eff_u, x_q8, x_ds, suh_bits_dn, x_q8_dn, x_ds_dn, M, H, K_pad);
}

extern "C" __global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8, 16)))
k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x_m128(
    const uint32_t* __restrict__ tiles_g, const float* __restrict__ s_eff_g,
    const uint32_t* __restrict__ tiles_u, const float* __restrict__ s_eff_u,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    const uint8_t* __restrict__ suh_bits_dn,
    int8_t* __restrict__ x_q8_dn, float2* __restrict__ x_ds_dn,
    int32_t M, int32_t H, int32_t K_pad) {
  muse_fitq2_mlp_gu_swiglu_prep_x_m128_entry<3>(
      tiles_g, s_eff_g, tiles_u, s_eff_u, x_q8, x_ds, suh_bits_dn, x_q8_dn, x_ds_dn, M, H, K_pad);
}
#endif  // !__CUDACC__

// 4c2. Fused TQ4 prefill FA2 (8 waves/WG) + FITQ2 suh + FWHT-128 + x_q8/x_ds epilogue.
//      Eliminates intermediate attn_out/act_f16/act_bf16 DRAM traffic and standalone fitq2_prep_x
//      on FITQ2 o_proj layers during prefill.
extern "C" __global__ void __launch_bounds__(256) k_muse_gqa16_prefill_fa2_tq4_w8_fitq2(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const uint8_t* __restrict__ suh_bits,
    int8_t* __restrict__ x_q8,
    float2* __restrict__ x_ds,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    int32_t salt_layer) {
  muse_gqa16_prefill_fa2_tq4_w8_impl(
      qkvg, k_cache, v_cache, pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes,
      salt_layer,
      [&](int32_t r_abs, int32_t qh, int32_t qdim, int32_t n_heads_v, int32_t lane, int32_t /*d4*/, float4 v) __attribute__((always_inline)) {
        if (suh_bits != nullptr) {
          const int32_t c0 = (qh << 7) + (lane << 2);
          v.x *= muse_exl3_sign_at(suh_bits, c0 + 0);
          v.y *= muse_exl3_sign_at(suh_bits, c0 + 1);
          v.z *= muse_exl3_sign_at(suh_bits, c0 + 2);
          v.w *= muse_exl3_sign_at(suh_bits, c0 + 3);
          muse_exl3_fwht128_wave32(v, lane);
        }
        muse_fitq2_quant_store_wave32(v, x_q8, x_ds, r_abs, qh, qdim, n_heads_v, lane);
      });
}

// 4d. Fused RMSNorm / Post-Res-Pre-Norm + FITQ2 had128 prep_x (+ optional Q8_1 block-32 for mixa_kv).
//     Shared Wave32 emitter composed by both q8 and s4 norm kernels.
// One block of 128 columns: `xv` and `wv` are this lane's four values and weights, signs(k) the sign of the k-th.
template <bool IS_S4, typename Signs>
__device__ __forceinline__ void muse_norm_emit_fitq2_block(
    const float4& xv,
    const float4& wv,
    int32_t g,
    bool rotate,
    Signs&& signs,
    float* __restrict__ out_f32,       // nullable base [M, D]
    int8_t* __restrict__ out_qs,       // nullable base [M, D]
    float* __restrict__ out_qd,        // nullable base [M, D/32]
    void* __restrict__ out_fq,         // [M, D] q8 or [M, D/2] s4
    float2* __restrict__ out_fds,      // [M, D/128] FITQ2 x_ds
    int32_t m,
    int32_t D,
    float inv,
    int32_t pre_centered,
    int32_t lane,
    float clip) noexcept {
  const int32_t n_grp = D >> 7;
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const size_t qd_row_off = static_cast<size_t>(m) * static_cast<size_t>(D >> 5);
  const float b = pre_centered ? 1.0f : 0.0f;
  {
    const int32_t col = (g << 7) + (lane << 2);
    const float4 y = make_float4(
        xv.x * inv * (b + wv.x),
        xv.y * inv * (b + wv.y),
        xv.z * inv * (b + wv.z),
        xv.w * inv * (b + wv.w));
    if (out_f32 != nullptr) {
      *reinterpret_cast<float4*>(out_f32 + row_off + col) = y;
    }
    if (out_qs != nullptr && out_qd != nullptr) {
      // Exact 8-lane sub-group reduction: 8 lanes x 4 floats = 32 floats = 1 Q8_1 block.
      float qmax = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
#if defined(__CUDACC__)
      qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 4, 32));
      qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 2, 32));
      qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 1, 32));
#else
      qmax = fmaxf(qmax, __shfl_xor(qmax, 4, 32));
      qmax = fmaxf(qmax, __shfl_xor(qmax, 2, 32));
      qmax = fmaxf(qmax, __shfl_xor(qmax, 1, 32));
#endif
      const float qd = qmax * (1.0f / 127.0f);
      const float qid = (qmax > 0.0f) ? (127.0f / qmax) : 0.0f;
      const int32_t q0 = max(-127, min(127, __float2int_rn(y.x * qid)));
      const int32_t q1 = max(-127, min(127, __float2int_rn(y.y * qid)));
      const int32_t q2 = max(-127, min(127, __float2int_rn(y.z * qid)));
      const int32_t q3 = max(-127, min(127, __float2int_rn(y.w * qid)));
      const uint32_t pk =
          (static_cast<uint32_t>(q0) & 0xFFu) |
          ((static_cast<uint32_t>(q1) & 0xFFu) << 8u) |
          ((static_cast<uint32_t>(q2) & 0xFFu) << 16u) |
          ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
      *reinterpret_cast<uint32_t*>(out_qs + row_off + col) = pk;
      if ((lane & 7) == 0) {
        out_qd[qd_row_off + (g << 2) + (lane >> 3)] = qd;
      }
    }
    float4 v = y;
    if (rotate) {
      v.x *= signs(0);
      v.y *= signs(1);
      v.z *= signs(2);
      v.w *= signs(3);
      muse_exl3_fwht128_wave32(v, lane);
    }
    if constexpr (IS_S4) {
      muse_fitq2_quant_store_s4_wave32(
          v, reinterpret_cast<uint8_t*>(out_fq), out_fds, m, g, D, n_grp, lane, clip);
    } else {
      (void)clip;
      muse_fitq2_quant_store_wave32(
          v, reinterpret_cast<int8_t*>(out_fq), out_fds, m, g, D, n_grp, lane);
    }
  }
}

template <bool IS_S4 = false>
__device__ __forceinline__ void muse_norm_emit_fitq2_wave32(
    const float* __restrict__ src_row,
    const float* __restrict__ pre_w,
    const uint8_t* __restrict__ suh_bits,
    float* __restrict__ out_f32,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    void* __restrict__ out_fq,
    float2* __restrict__ out_fds,
    int32_t m,
    int32_t D,
    float inv,
    int32_t pre_centered,
    int32_t wave,
    int32_t lane,
    float clip = 0.0f) noexcept {
  for (int32_t g = wave; g < (D >> 7); g += 8) {
    const int32_t col = (g << 7) + (lane << 2);
    muse_norm_emit_fitq2_block<IS_S4>(
        *reinterpret_cast<const float4*>(src_row + col), *reinterpret_cast<const float4*>(pre_w + col), g, suh_bits != nullptr,
        [&](int32_t k) __attribute__((always_inline)) { return muse_exl3_sign_at(suh_bits, col + k); },
        out_f32, out_qs, out_qd, out_fq, out_fds, m, D, inv, pre_centered, lane, clip);
  }
}

template <bool IS_S4>
__device__ __forceinline__ void muse_centered_rmsnorm_fitq2_entry(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const uint8_t* __restrict__ suh_bits,
    float* __restrict__ out_f32,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    void* __restrict__ out_fq,
    float2* __restrict__ out_fds,
    int32_t M,
    int32_t D,
    float eps,
    float clip) noexcept {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  __shared__ float s_wave[8];
  const float* xm = x + static_cast<size_t>(m) * D;
  const float4* x4 = reinterpret_cast<const float4*>(xm);
  const int32_t d4 = D >> 2;
  float ss = 0.0f;
  for (int32_t i = tid; i < d4; i += 256) {
    const float4 v = x4[i];
    ss = fmaf(v.x, v.x, ss);
    ss = fmaf(v.y, v.y, ss);
    ss = fmaf(v.z, v.z, ss);
    ss = fmaf(v.w, v.w, ss);
  }
  ss = muse_wave_sum(ss);
  if (lane == 0) s_wave[wave] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_wave[tid] : 0.0f;
  tot = muse_wave_sum(tot);
  if (tid == 0) s_wave[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = s_wave[0];

  muse_norm_emit_fitq2_wave32<IS_S4>(
      xm, w, suh_bits, out_f32, out_qs, out_qd,
      out_fq, out_fds, m, D, inv, /*pre_centered=*/1, wave, lane, clip);
}

template <bool IS_S4>
__device__ __forceinline__ void muse_post_res_pre_norm_fitq2_entry(
    float* __restrict__ res,
    const float* __restrict__ delta,
    const float* __restrict__ post_w,
    const float* __restrict__ pre_w,
    const uint8_t* __restrict__ suh_bits,
    float* __restrict__ out_f32,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    void* __restrict__ out_fq,
    float2* __restrict__ out_fds,
    float* __restrict__ tap_dst,
    uint16_t* __restrict__ tap_f16_dst,
    int32_t tap_stride,
    int32_t M,
    int32_t D,
    float post_eps,
    float pre_eps,
    int32_t pre_centered,
    float clip) noexcept {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  // Separate slots for post-norm and pre-norm avoid an intra-WG LDS WAR race
  // between reading inv1 and wave 0 writing ss2 with no barrier in between.
  __shared__ float s_wave1[8];
  __shared__ float s_inv1;
  __shared__ float s_wave2[8];
  __shared__ float s_inv2;
  float* rm = res + static_cast<size_t>(m) * D;
  const float* dm = delta + static_cast<size_t>(m) * D;
  float4* r4 = reinterpret_cast<float4*>(rm);
  const float4* d4p = reinterpret_cast<const float4*>(dm);
  const float4* pw4 = reinterpret_cast<const float4*>(post_w);
  const int32_t d4 = D >> 2;

#if defined(__CUDACC__)
  // A thread has the same seven places in every pass over the row, and one place after the other waited for memory three
  // times over. Here all of them are asked for at once and the row stays in registers until it is quantised.
  constexpr int32_t kPlaces = 7;
  if (pre_w != nullptr && d4 <= kPlaces * 256) {
    const float4 none = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d[kPlaces], h[kPlaces], pw[kPlaces], w[kPlaces];
    uint32_t bits[kPlaces];
#pragma unroll
    for (int32_t k = 0; k < kPlaces; ++k) {
      const int32_t i = tid + k * 256;
      const bool in = i < d4;
      d[k] = in ? d4p[i] : none;
      h[k] = in ? r4[i] : none;
      pw[k] = in ? pw4[i] : none;
    }
    float ss = 0.0f;
#pragma unroll
    for (int32_t k = 0; k < kPlaces; ++k) {
      if (tid + k * 256 >= d4) break;
      ss = fmaf(d[k].x, d[k].x, ss);
      ss = fmaf(d[k].y, d[k].y, ss);
      ss = fmaf(d[k].z, d[k].z, ss);
      ss = fmaf(d[k].w, d[k].w, ss);
    }
#pragma unroll
    for (int32_t k = 0; k < kPlaces; ++k) {
      const int32_t i = tid + k * 256;
      const bool in = i < d4;
      w[k] = in ? reinterpret_cast<const float4*>(pre_w)[i] : none;
      bits[k] = (in && suh_bits != nullptr) ? static_cast<uint32_t>(suh_bits[i >> 1]) >> ((i & 1) * 4) : 0u;
    }
    const float inv_post = muse_wg256_inv_rms(ss, s_wave1, &s_inv1, tid, wave, lane, D, post_eps);
    const size_t tap_at = static_cast<size_t>(m) * static_cast<size_t>(tap_stride);
    ss = 0.0f;
#pragma unroll
    for (int32_t k = 0; k < kPlaces; ++k) {
      const int32_t i = tid + k * 256;
      if (i >= d4) break;
      h[k].x = fmaf(d[k].x * inv_post, 1.0f + pw[k].x, h[k].x);
      h[k].y = fmaf(d[k].y * inv_post, 1.0f + pw[k].y, h[k].y);
      h[k].z = fmaf(d[k].z * inv_post, 1.0f + pw[k].z, h[k].z);
      h[k].w = fmaf(d[k].w * inv_post, 1.0f + pw[k].w, h[k].w);
      r4[i] = h[k];
      if (tap_dst != nullptr) *reinterpret_cast<float4*>(tap_dst + tap_at + (i << 2)) = h[k];
      if (tap_f16_dst != nullptr) {
        *reinterpret_cast<uint2*>(tap_f16_dst + tap_at + static_cast<size_t>(i << 2)) = make_uint2(
            static_cast<uint32_t>(dev_f32_to_f16(h[k].x)) | (static_cast<uint32_t>(dev_f32_to_f16(h[k].y)) << 16),
            static_cast<uint32_t>(dev_f32_to_f16(h[k].z)) | (static_cast<uint32_t>(dev_f32_to_f16(h[k].w)) << 16));
      }
      ss = fmaf(h[k].x, h[k].x, ss);
      ss = fmaf(h[k].y, h[k].y, ss);
      ss = fmaf(h[k].z, h[k].z, ss);
      ss = fmaf(h[k].w, h[k].w, ss);
    }
    const float inv_pre = muse_wg256_inv_rms(ss, s_wave2, &s_inv2, tid, wave, lane, D, pre_eps);
#pragma unroll
    for (int32_t k = 0; k < kPlaces; ++k) {
      const int32_t g = wave + k * 8;
      if (g >= (D >> 7)) break;
      muse_norm_emit_fitq2_block<IS_S4>(
          h[k], w[k], g, suh_bits != nullptr,
          [&](int32_t q) __attribute__((always_inline)) { return ((bits[k] >> q) & 1u) ? -1.0f : 1.0f; },
          out_f32, out_qs, out_qd, out_fq, out_fds, m, D, inv_pre, pre_centered, lane, clip);
    }
    return;
  }
#endif

  float ss1 = 0.0f;
  for (int32_t i = tid; i < d4; i += 256) {
    const float4 d = d4p[i];
    ss1 = fmaf(d.x, d.x, ss1);
    ss1 = fmaf(d.y, d.y, ss1);
    ss1 = fmaf(d.z, d.z, ss1);
    ss1 = fmaf(d.w, d.w, ss1);
  }
  const float inv1 = muse_wg256_inv_rms(ss1, s_wave1, &s_inv1, tid, wave, lane, D, post_eps);

  const size_t tap_off = static_cast<size_t>(m) * static_cast<size_t>(tap_stride);
  float ss2 = 0.0f;
  for (int32_t i = tid; i < d4; i += 256) {
    const float4 r = r4[i];
    const float4 d = d4p[i];
    const float4 pw = pw4[i];
    const float4 h = make_float4(
        fmaf(d.x * inv1, 1.0f + pw.x, r.x),
        fmaf(d.y * inv1, 1.0f + pw.y, r.y),
        fmaf(d.z * inv1, 1.0f + pw.z, r.z),
        fmaf(d.w * inv1, 1.0f + pw.w, r.w));
    r4[i] = h;
    if (tap_dst != nullptr) *reinterpret_cast<float4*>(tap_dst + tap_off + (i << 2)) = h;
    if (tap_f16_dst != nullptr) {
      const size_t c = tap_off + static_cast<size_t>(i << 2);
      tap_f16_dst[c + 0] = dev_f32_to_f16(h.x);
      tap_f16_dst[c + 1] = dev_f32_to_f16(h.y);
      tap_f16_dst[c + 2] = dev_f32_to_f16(h.z);
      tap_f16_dst[c + 3] = dev_f32_to_f16(h.w);
    }
    ss2 = fmaf(h.x, h.x, ss2);
    ss2 = fmaf(h.y, h.y, ss2);
    ss2 = fmaf(h.z, h.z, ss2);
    ss2 = fmaf(h.w, h.w, ss2);
  }
  if (!pre_w) return;

  const float inv2 = muse_wg256_inv_rms(ss2, s_wave2, &s_inv2, tid, wave, lane, D, pre_eps);

  muse_norm_emit_fitq2_wave32<IS_S4>(
      rm, pre_w, suh_bits, out_f32, out_qs, out_qd,
      out_fq, out_fds, m, D, inv2, pre_centered, wave, lane, clip);
}

extern "C" __global__ void __launch_bounds__(256) k_muse_centered_rmsnorm_fitq2_prep_x(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const uint8_t* __restrict__ suh_bits,
    float* __restrict__ out_f32,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    int8_t* __restrict__ out_fq8,
    float2* __restrict__ out_fds,
    int32_t M,
    int32_t D,
    float eps) {
  muse_centered_rmsnorm_fitq2_entry<false>(
      x, w, suh_bits, out_f32, out_qs, out_qd, out_fq8, out_fds, M, D, eps, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256) k_muse_post_res_pre_norm_fitq2_prep_x(
    float* __restrict__ res,
    const float* __restrict__ delta,
    const float* __restrict__ post_w,
    const float* __restrict__ pre_w,
    const uint8_t* __restrict__ suh_bits,
    float* __restrict__ out_f32,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    int8_t* __restrict__ out_fq8,
    float2* __restrict__ out_fds,
    float* __restrict__ tap_dst,
    uint16_t* __restrict__ tap_f16_dst,
    int32_t tap_stride,
    int32_t M,
    int32_t D,
    float post_eps,
    float pre_eps,
    int32_t pre_centered) {
  muse_post_res_pre_norm_fitq2_entry<false>(
      res, delta, post_w, pre_w, suh_bits, out_f32, out_qs, out_qd, out_fq8, out_fds,
      tap_dst, tap_f16_dst, tap_stride, M, D, post_eps, pre_eps, pre_centered, 0.0f);
}

// ---------------------------------------------------------------------------
// 4e. Native Zero-Upscale FITQ2 IU4 (s4 x s4) Prefill + BlendQ Fused Kernels
//     (gfx1151 RDNA3.5 + gfx1201 RDNA4, ZERO shadow/repack, ZERO upscaling!)
//     Composes shared k_muse_fitq2_prep_x_s4 and muse_fitq2_quant_store_s4_wave32 above.
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256) k_muse_centered_rmsnorm_fitq2_prep_x_s4(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const uint8_t* __restrict__ suh_bits,
    float* __restrict__ out_f32,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    uint8_t* __restrict__ out_fq4,
    float2* __restrict__ out_fds,
    int32_t M,
    int32_t D,
    float eps,
    float clip) {
  muse_centered_rmsnorm_fitq2_entry<true>(
      x, w, suh_bits, out_f32, out_qs, out_qd, out_fq4, out_fds, M, D, eps, clip);
}

extern "C" __global__ void __launch_bounds__(256) k_muse_post_res_pre_norm_fitq2_prep_x_s4(
    float* __restrict__ res,
    const float* __restrict__ delta,
    const float* __restrict__ post_w,
    const float* __restrict__ pre_w,
    const uint8_t* __restrict__ suh_bits,
    float* __restrict__ out_f32,
    int8_t* __restrict__ out_qs,
    float* __restrict__ out_qd,
    uint8_t* __restrict__ out_fq4,
    float2* __restrict__ out_fds,
    float* __restrict__ tap_dst,
    uint16_t* __restrict__ tap_f16_dst,
    int32_t tap_stride,
    int32_t M,
    int32_t D,
    float post_eps,
    float pre_eps,
    int32_t pre_centered,
    float clip) {
  muse_post_res_pre_norm_fitq2_entry<true>(
      res, delta, post_w, pre_w, suh_bits, out_f32, out_qs, out_qd, out_fq4, out_fds,
      tap_dst, tap_f16_dst, tap_stride, M, D, post_eps, pre_eps, pre_centered, clip);
}

// Fused TQ4/TQ8K prefill FA2 (8 waves/WG) + FITQ2 suh + FWHT-128 + s4 quantize epilogue.
template <bool kIsKTq8>
__device__ __forceinline__ void muse_gqa16_prefill_fa2_tq_w8_fitq2_s4_entry(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const uint8_t* __restrict__ suh_bits,
    uint8_t* __restrict__ x_q4,
    float2* __restrict__ x_ds,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    float clip,
    int32_t salt_layer) noexcept {
  muse_gqa16_prefill_fa2_tq4_w8_impl<kIsKTq8>(
      qkvg, k_cache, v_cache, pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes,
      salt_layer,
      [&](int32_t r_abs, int32_t qh, int32_t qdim, int32_t n_heads_v, int32_t lane, int32_t /*d4*/, float4 v) __attribute__((always_inline)) {
        if (suh_bits != nullptr) {
          const int32_t c0 = (qh << 7) + (lane << 2);
          v.x *= muse_exl3_sign_at(suh_bits, c0 + 0);
          v.y *= muse_exl3_sign_at(suh_bits, c0 + 1);
          v.z *= muse_exl3_sign_at(suh_bits, c0 + 2);
          v.w *= muse_exl3_sign_at(suh_bits, c0 + 3);
          muse_exl3_fwht128_wave32(v, lane);
        }
        muse_fitq2_quant_store_s4_wave32(v, x_q4, x_ds, r_abs, qh, qdim, n_heads_v, lane, clip);
      });
}

extern "C" __global__ void __launch_bounds__(256) k_muse_gqa16_prefill_fa2_tq4_w8_fitq2_s4(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const uint8_t* __restrict__ suh_bits,
    uint8_t* __restrict__ x_q4,
    float2* __restrict__ x_ds,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    float clip,
    int32_t salt_layer) {
  muse_gqa16_prefill_fa2_tq_w8_fitq2_s4_entry<false>(
      qkvg, k_cache, v_cache, suh_bits, x_q4, x_ds,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes, clip, salt_layer);
}

extern "C" __global__ void __launch_bounds__(256) k_muse_gqa16_prefill_fa2_tq8k_w8_fitq2_s4(
    const float* __restrict__ qkvg,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const uint8_t* __restrict__ suh_bits,
    uint8_t* __restrict__ x_q4,
    float2* __restrict__ x_ds,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    int32_t tq4_row_bytes,
    float clip,
    int32_t salt_layer) {
  muse_gqa16_prefill_fa2_tq_w8_fitq2_s4_entry<true>(
      qkvg, k_cache, v_cache, suh_bits, x_q4, x_ds,
      pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap, tq4_row_bytes, clip, salt_layer);
}

#if !defined(__CUDACC__)
// Fused FP16 KV prefill FA2 (BlendQ FP16 layers) + FITQ2 suh + FWHT-128 + s4 quantize epilogue.
// Reuses Fa2Shared union sOut[wave][2][128] (ZERO extra LDS, ZERO epilogue block barriers!).
extern "C" __global__ void __launch_bounds__(128) k_muse_gqa16_prefill_fa2_f16_fitq2_s4(
    const float* __restrict__ qkvg,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint8_t* __restrict__ suh_bits,
    uint8_t* __restrict__ x_q4,
    float2* __restrict__ x_ds,
    int32_t pos0,
    int32_t M,
    int32_t n_heads,
    int32_t n_kv,
    int32_t head_dim,
    int32_t swa_window,
    int32_t swa_ring_cap,
    float clip) {
  muse_gqa16_prefill_fa2_f16_amd_impl<true>(
      qkvg, k_cache, v_cache, pos0, M, n_heads, n_kv, head_dim, swa_window, swa_ring_cap,
      [&](const f32_vec8_t o_acc[8], const float l_cur[8], const float* qkvg_p,
          int32_t q_base, int32_t q_cnt, int32_t qh, int32_t qdim, int32_t n_heads_v,
          int32_t stride, int32_t lane, int32_t l16, int32_t lhi, float (*sOut)[128])
          __attribute__((always_inline)) {
#pragma unroll 1
        for (int32_t k = 0; k < 8; ++k) {
          const int32_t r_my = kps::keel::gpu_compat::wmma_row_off(lhi, k);
          if (r_my < q_cnt) {
            const int32_t r_abs = q_base + r_my;
            const float inv_l = (l_cur[k] > 0.0f) ? (1.0f / l_cur[k]) : 0.0f;
            const float* gp = qkvg_p + static_cast<size_t>(r_abs) * stride + qdim + static_cast<size_t>(qh) * 128u;
#pragma unroll
            for (int32_t db = 0; db < 8; ++db) {
              const int32_t d = db * 16 + l16;
              sOut[lhi][d] = (o_acc[db][k] * inv_l) * muse_sigmoid(gp[d]);
            }
          }
          kps::keel::gpu_compat::wait_lds();
#pragma unroll
          for (int32_t h = 0; h < 2; ++h) {
            const int32_t r_loc = kps::keel::gpu_compat::wmma_row_off(h, k);
            if (r_loc < q_cnt) {
              float4 v = *reinterpret_cast<const float4*>(&sOut[h][lane << 2]);
              if (suh_bits != nullptr) {
                const int32_t c0 = (qh << 7) + (lane << 2);
                v.x *= muse_exl3_sign_at(suh_bits, c0 + 0);
                v.y *= muse_exl3_sign_at(suh_bits, c0 + 1);
                v.z *= muse_exl3_sign_at(suh_bits, c0 + 2);
                v.w *= muse_exl3_sign_at(suh_bits, c0 + 3);
                muse_exl3_fwht128_wave32(v, lane);
              }
              muse_fitq2_quant_store_s4_wave32(v, x_q4, x_ds, q_base + r_loc, qh, qdim, n_heads_v, lane, clip);
            }
          }
        }
      });
}

// Zero-upscale s4 weight packers + shared IU4 2x2 outer-product helpers:
//   - gfx11 (RDNA3.5): uint2 sXq[M][8] (ds_load_b64, 0 bank conflicts) + uint2 sW[8][NT][16].
//   - gfx12 (RDNA4):   uint32_t sXq[M][16] (ds_load_b32, 0 bank conflicts) + uint32_t sW[8][NT][32].
#if ANNUL_AMD_GFX12
using muse_fitq2_sxq4_elem_t = uint32_t;
constexpr int32_t kFitq2SXq4Cols = 16;
using muse_fitq2_sw4_elem_t = uint32_t;
constexpr int32_t kFitq2SW4Lanes = 32;
#else
using muse_fitq2_sxq4_elem_t = uint2;
constexpr int32_t kFitq2SXq4Cols = 8;
using muse_fitq2_sw4_elem_t = uint2;
constexpr int32_t kFitq2SW4Lanes = 16;
#endif

__device__ __forceinline__ uint32_t muse_fitq2_pack_i8x8_to_s4(uint32_t u0, uint32_t u1) noexcept {
  uint32_t a = (u0 >> 4u) & 0x0F0F0F0Fu;
  a |= (a >> 4u);
  uint32_t b = (u1 >> 4u) & 0x0F0F0F0Fu;
  b |= (b >> 4u);
  return __builtin_amdgcn_perm(b, a, 0x06040200u);
}

__device__ __forceinline__ uint32_t muse_fitq2_t3p5_u8x4_to_s4x4(uint32_t u) noexcept {
  // Exact q_u4 = (q_u8 * 86) >> 8 == q_u8 / 3 in [0..14] for q_u8 in [0..42],
  // shifted to signed 4-bit two's complement q_s4 = q_u4 - 7 === (q_u4 + 9) & 0xF.
  // 86*x = ((5*x)*4 + x)*4 + 2*x (1-cycle VALU, zero quarter-rate v_mul_lo_u32 / v_mad_u64_u32).
  auto div3_pair = [](uint32_t x) __attribute__((always_inline)) -> uint32_t {
    const uint32_t x5 = (x << 2u) + x;
    const uint32_t x21 = (x5 << 2u) + x;
    const uint32_t x86 = (x21 << 2u) + (x << 1u);
    return ((x86 >> 8u) + 0x00090009u) & 0x000F000Fu;
  };
  const uint32_t lo_s4 = div3_pair(u & 0x00FF00FFu);
  const uint32_t hi_s4 = div3_pair((u >> 8u) & 0x00FF00FFu) << 4u;
  return lo_s4 | hi_s4;
}

__device__ __forceinline__ uint32_t muse_fitq2_pack_t3p5_u8x8_to_s4(uint32_t u0, uint32_t u1) noexcept {
  return __builtin_amdgcn_perm(
      muse_fitq2_t3p5_u8x4_to_s4x4(u1),
      muse_fitq2_t3p5_u8x4_to_s4x4(u0),
      0x06040200u);
}

__device__ __forceinline__ uint32_t muse_fitq2_pack_t1p5_u8x8_to_s4(uint32_t u0, uint32_t u1) noexcept {
  uint32_t a = ((u0 >> 1u) & 0x0F0F0F0Fu) ^ 0x08080808u;
  a |= (a >> 4u);
  uint32_t b = ((u1 >> 1u) & 0x0F0F0F0Fu) ^ 0x08080808u;
  b |= (b >> 4u);
  return __builtin_amdgcn_perm(b, a, 0x06040200u);
}

#if ANNUL_AMD_GFX12
template <int CODE_ID>
__device__ __forceinline__ uint32_t muse_fitq2_decode_row16_half_s4_lds(
    const uint32_t* __restrict__ tw,
    uint32_t r,
    int32_t lhi,
    uint32_t i0,
    uint32_t i1,
    uint32_t i2,
    uint32_t bo0) noexcept {
  if constexpr (CODE_ID == 3) {
    (void)i0;
    (void)i1;
    (void)i2;
    (void)bo0;
    const uint2 u = MuseFitq2T3p5Lane(r, lhi).u8(tw);
    return muse_fitq2_pack_t3p5_u8x8_to_s4(u.x, u.y);
  } else if constexpr (CODE_ID == 4) {
    (void)r;
    const bool hi = (lhi != 0);
    const uint32_t w0 = tw[i0];
    const uint32_t w1 = tw[i1];
    uint32_t xc_a = 0u, xc_b = 0u;
    muse_fitq2_t3p5_unpack2_half_lds(w0, w1, tw, i2, bo0, hi, xc_a, xc_b);
    const uint32_t k0_a = hi ? 0x67BC822Du : 0xA4B0A0D3u;
    const uint32_t k0_b = hi ? 0xED744423u : 0x56A38BFBu;
    return muse_fitq2_pack_t1p5_u8x8_to_s4(
        muse_fitq2_t1p5_k0_u8x4(xc_a, k0_a),
        muse_fitq2_t1p5_k0_u8x4(xc_b, k0_b));
  } else {
    const uint2 h = muse_fitq2_decode_row16_half_i8_lds<CODE_ID>(tw, r, lhi, i0, i1, i2, bo0);
    return muse_fitq2_pack_i8x8_to_s4(h.x, h.y);
  }
}
#else
template <int CODE_ID>
__device__ __forceinline__ uint2 muse_fitq2_decode_row16_s4_lds(
    const uint32_t* __restrict__ tw,
    uint32_t r,
    uint32_t i0,
    uint32_t i1,
    uint32_t i2,
    uint32_t bo0) noexcept {
  if constexpr (CODE_ID == 3) {
    const uint32_t w0 = tw[i0];
    const uint32_t w1 = tw[i1];
    const uint32_t w2 = tw[i2];
    const uint32_t wf = tw[12u + r];
    uint32_t x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
    muse_fitq2_t3p5_unpack4_lds(w0, w1, w2, bo0, x0, x1, x2, x3);
    const uint32_t u0 = muse_fitq2_t3p5_k0_u8x4(x0, wf, 0xA4B0A0D3u);
    const uint32_t u1 = muse_fitq2_t3p5_k0_u8x4(x1, wf >> 2u, 0x56A38BFBu);
    const uint32_t u2 = muse_fitq2_t3p5_k0_u8x4(x2, wf >> 4u, 0x67BC822Du);
    const uint32_t u3 = muse_fitq2_t3p5_k0_u8x4(x3, wf >> 6u, 0xED744423u);
    return make_uint2(muse_fitq2_pack_t3p5_u8x8_to_s4(u0, u1), muse_fitq2_pack_t3p5_u8x8_to_s4(u2, u3));
  } else if constexpr (CODE_ID == 4) {
    (void)r;
    const uint32_t w0 = tw[i0];
    const uint32_t w1 = tw[i1];
    const uint32_t w2 = tw[i2];
    uint32_t x0 = 0u, x1 = 0u, x2 = 0u, x3 = 0u;
    muse_fitq2_t3p5_unpack4_lds(w0, w1, w2, bo0, x0, x1, x2, x3);
    const uint32_t u0 = muse_fitq2_t1p5_k0_u8x4(x0, 0xA4B0A0D3u);
    const uint32_t u1 = muse_fitq2_t1p5_k0_u8x4(x1, 0x56A38BFBu);
    const uint32_t u2 = muse_fitq2_t1p5_k0_u8x4(x2, 0x67BC822Du);
    const uint32_t u3 = muse_fitq2_t1p5_k0_u8x4(x3, 0xED744423u);
    return make_uint2(muse_fitq2_pack_t1p5_u8x8_to_s4(u0, u1), muse_fitq2_pack_t1p5_u8x8_to_s4(u2, u3));
  } else {
    const auto dv = muse_fitq2_decode_row16_i8_lds<CODE_ID>(tw, r, i0, i1, i2, bo0);
    return make_uint2(
        muse_fitq2_pack_i8x8_to_s4(static_cast<uint32_t>(dv[0]), static_cast<uint32_t>(dv[1])),
        muse_fitq2_pack_i8x8_to_s4(static_cast<uint32_t>(dv[2]), static_cast<uint32_t>(dv[3])));
  }
}
#endif

template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_rescale_ksup_pair_s4(
    const float2* __restrict__ sXds,
    int32_t m_off,
    int32_t lhi,
    const kps::keel::gpu_compat::i32_vec8_t& ia0,
    const kps::keel::gpu_compat::i32_vec8_t& ia1,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1) noexcept {
  constexpr float kScaleW = (CODE_ID == 3) ? 3.0f : (CODE_ID == 4) ? 2.0f : 16.0f;
  constexpr float kBiasS4 = (CODE_ID == 3) ? 1.0f : (CODE_ID == 4) ? 1.5f : (135.5f - kps::keel::muse_fitq2::kSyAvCentre);
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const float2 ds = sXds[m_off + kps::keel::gpu_compat::wmma_row_off(lhi, k)];
    const float sx = kScaleW * ds.x;
    acc0[k] = fmaf(sx, static_cast<float>(ia0[k]), fmaf(kBiasS4, ds.y, acc0[k]));
    acc1[k] = fmaf(sx, static_cast<float>(ia1[k]), fmaf(kBiasS4, ds.y, acc1[k]));
  }
}

// The rescale above adds kBiasS4 * ds.y for every column of a row, yet that term never depends on the column. These two
// split it: scale inside the K loop, then add the row's whole constant once when the loop is done.
template <int CODE_ID>
inline constexpr float kFitq2BiasS4 =
    (CODE_ID == 3) ? 1.0f : (CODE_ID == 4) ? 1.5f : (135.5f - kps::keel::muse_fitq2::kSyAvCentre);

template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_scale_ksup_pair_s4(
    const float2* __restrict__ sXds,
    int32_t m_off,
    int32_t lhi,
    const kps::keel::gpu_compat::i32_vec8_t& ia0,
    const kps::keel::gpu_compat::i32_vec8_t& ia1,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1) noexcept {
  constexpr float kScaleW = (CODE_ID == 3) ? 3.0f : (CODE_ID == 4) ? 2.0f : 16.0f;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const float sx = kScaleW * sXds[m_off + kps::keel::gpu_compat::wmma_row_off(lhi, k)].x;
    acc0[k] = fmaf(sx, static_cast<float>(ia0[k]), acc0[k]);
    acc1[k] = fmaf(sx, static_cast<float>(ia1[k]), acc1[k]);
  }
}

// Ends a K loop: every wave leaves its 32 row sums in the scale slab, which no wave reads any more after the barrier.
__device__ __forceinline__ const float* muse_fitq2_finish_rows_amd(
    const float2* __restrict__ x_ds,
    float2* sXds,
    int32_t m_base,
    int32_t m_wbase,
    int32_t m_rem,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    int32_t lane) noexcept {
  float* const sRow = reinterpret_cast<float*>(sXds);
  float sum = 0.0f;
  const int32_t row = m_wbase + lane;
  if (row < m_rem) {
    const float2* __restrict__ p = x_ds + static_cast<size_t>(m_base + row) * static_cast<size_t>(n_ksup);
#pragma unroll 4
    for (int32_t ks = ks_beg; ks < ks_end; ++ks) sum += p[ks].y;
  }
  muse_fitq2_lds_barrier();
  sRow[row] = sum;
  kps::keel::gpu_compat::wait_lds();
  return sRow;
}

template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_add_row_bias_s4(
    const float* __restrict__ sRow,
    int32_t m_wbase,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t& c00,
    kps::keel::gpu_compat::f32_vec8_t& c01,
    kps::keel::gpu_compat::f32_vec8_t& c10,
    kps::keel::gpu_compat::f32_vec8_t& c11) noexcept {
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t r = m_wbase + kps::keel::gpu_compat::wmma_row_off(lhi, k);
    const float b0 = kFitq2BiasS4<CODE_ID> * sRow[r];
    const float b1 = kFitq2BiasS4<CODE_ID> * sRow[r + 16];
    c00[k] += b0; c01[k] += b0; c10[k] += b1; c11[k] += b1;
  }
}

template <int M_ROWS>
__device__ __forceinline__ void muse_fitq2_load_x4_pf(
    const uint8_t* __restrict__ x_q4,
    const float2* __restrict__ x_ds,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks,
    int32_t tid,
    int32_t mr,
    int32_t c4,
    uint4& x_pf,
    float2& xds_pf) noexcept {
  const int32_t gk_b = (ks << 6) + (c4 << 4);
  x_pf = (mr < m_rem)
      ? *reinterpret_cast<const uint4*>(
            x_q4 + static_cast<size_t>(m_base + mr) * static_cast<size_t>(K_pad >> 1) + gk_b)
      : make_uint4(0u, 0u, 0u, 0u);
  if (tid < M_ROWS) {
    xds_pf = (tid < m_rem)
        ? x_ds[static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_ksup) + ks]
        : make_float2(0.0f, 0.0f);
  }
}

template <int M_ROWS>
__device__ __forceinline__ void muse_fitq2_store_x4_pf(
    muse_fitq2_sxq4_elem_t (*sXq)[kFitq2SXq4Cols],
    float2* __restrict__ sXds,
    int32_t tid,
    int32_t mr,
    int32_t c4,
    const uint4& x_pf,
    const float2& xds_pf) noexcept {
#if ANNUL_AMD_GFX12
  const int32_t r15 = mr & 15;
  const int32_t b4 = c4 << 2;
  sXq[mr][(b4 | 0) ^ r15] = x_pf.x;
  sXq[mr][(b4 | 1) ^ r15] = x_pf.y;
  sXq[mr][(b4 | 2) ^ r15] = x_pf.z;
  sXq[mr][(b4 | 3) ^ r15] = x_pf.w;
#else
  const int32_t sw = (mr >> 1) & 7;
  sXq[mr][((c4 << 1) | 0) ^ sw] = make_uint2(x_pf.x, x_pf.y);
  sXq[mr][((c4 << 1) | 1) ^ sw] = make_uint2(x_pf.z, x_pf.w);
#endif
  if (tid < M_ROWS) sXds[tid] = xds_pf;
}

template <int CODE_ID, int N_TILES>
__device__ __forceinline__ void muse_fitq2_decode_1x_half_to_sW4(
    uint32_t* __restrict__ w_raw,
    const uint4& pf,
    bool has_row,
    muse_fitq2_sw4_elem_t (*sW)[N_TILES][kFitq2SW4Lanes],
    int32_t s_base,
    int32_t n_tile,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    uint32_t i0,
    uint32_t i1,
    uint32_t i2,
    uint32_t bo0) noexcept {
  if (!has_row) return;
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u;
  if (static_cast<uint32_t>(lane) < kTW) {
    reinterpret_cast<uint4*>(w_raw)[lane] = pf;
  }
  kps::keel::gpu_compat::wait_lds();
#if ANNUL_AMD_GFX12
#pragma unroll
  for (int32_t sl = 0; sl < 4; ++sl) {
    const uint32_t* __restrict__ tw = w_raw + static_cast<size_t>(sl) * kTW;
    if constexpr (CODE_ID == 3) {
      const uint2 u = MuseFitq2T3p5Lane(static_cast<uint32_t>(l16), lhi).u8(tw);
      sW[s_base + sl][n_tile][lane] = muse_fitq2_pack_t3p5_u8x8_to_s4(u.x, u.y);
    } else {
      sW[s_base + sl][n_tile][lane] =
          muse_fitq2_decode_row16_half_s4_lds<CODE_ID>(tw, static_cast<uint32_t>(l16), lhi, i0, i1, i2, bo0);
    }
  }
#else
  const int32_t sl_base = lhi << 1;
#pragma unroll
  for (int32_t sl = 0; sl < 2; ++sl) {
    const int32_t s_loc = sl_base + sl;
    sW[s_base + s_loc][n_tile][l16] = muse_fitq2_decode_row16_s4_lds<CODE_ID>(
        w_raw + static_cast<size_t>(s_loc) * kTW, static_cast<uint32_t>(l16), i0, i1, i2, bo0);
  }
#endif
}

template <int CODE_ID, int N_TILES>
__device__ __forceinline__ void muse_fitq2_wmma_2x2_iu4_compute_amd(
    const muse_fitq2_sxq4_elem_t (*sXq)[kFitq2SXq4Cols],
    const float2* __restrict__ sXds,
    const muse_fitq2_sw4_elem_t (*sW)[N_TILES][kFitq2SW4Lanes],
    int32_t m_wbase,
    int32_t n_wbase,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t& c00,
    kps::keel::gpu_compat::f32_vec8_t& c01,
    kps::keel::gpu_compat::f32_vec8_t& c10,
    kps::keel::gpu_compat::f32_vec8_t& c11) noexcept {
  using kps::keel::gpu_compat::i32_vec2_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  i32_vec8_t ia00 = {0, 0, 0, 0, 0, 0, 0, 0};
  i32_vec8_t ia01 = {0, 0, 0, 0, 0, 0, 0, 0};
  i32_vec8_t ia10 = {0, 0, 0, 0, 0, 0, 0, 0};
  i32_vec8_t ia11 = {0, 0, 0, 0, 0, 0, 0, 0};
  const int32_t r0 = m_wbase + l16;
  const int32_t r1 = r0 + 16;
#if ANNUL_AMD_GFX12
  int32_t na0 = static_cast<int32_t>(sXq[r0][lhi ^ l16]), na1 = static_cast<int32_t>(sXq[r1][lhi ^ l16]);
  int32_t nb0 = static_cast<int32_t>(sW[0][n_wbase][lane]), nb1 = static_cast<int32_t>(sW[0][n_wbase + 1][lane]);
#pragma unroll
  for (int32_t S = 0; S < 8; ++S) {
    const int32_t a0 = na0, a1 = na1, b0 = nb0, b1 = nb1;
    if (S < 7) {  // the next slice's operands arrive while this slice multiplies
      const int32_t c_swz = (((S + 1) << 1) | lhi) ^ l16;
      na0 = static_cast<int32_t>(sXq[r0][c_swz]);
      na1 = static_cast<int32_t>(sXq[r1][c_swz]);
      nb0 = static_cast<int32_t>(sW[S + 1][n_wbase][lane]);
      nb1 = static_cast<int32_t>(sW[S + 1][n_wbase + 1][lane]);
    }
    ia00 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32_gfx12(true, a0, true, b0, ia00, false);
    ia01 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32_gfx12(true, a0, true, b1, ia01, false);
    ia10 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32_gfx12(true, a1, true, b0, ia10, false);
    ia11 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32_gfx12(true, a1, true, b1, ia11, false);
  }
#else
  (void)lane;
  const int32_t sw = (l16 >> 1) & 7;
#pragma unroll 1
  for (int32_t S = 0; S < 8; ++S) {
    const int32_t c_swz = S ^ sw;
    const uint2 ua0 = sXq[r0][c_swz];
    const uint2 ua1 = sXq[r1][c_swz];
    const uint2 ub0 = sW[S][n_wbase][l16];
    const uint2 ub1 = sW[S][n_wbase + 1][l16];
    const i32_vec2_t a0 = {static_cast<int32_t>(ua0.x), static_cast<int32_t>(ua0.y)};
    const i32_vec2_t a1 = {static_cast<int32_t>(ua1.x), static_cast<int32_t>(ua1.y)};
    const i32_vec2_t b0 = {static_cast<int32_t>(ub0.x), static_cast<int32_t>(ub0.y)};
    const i32_vec2_t b1 = {static_cast<int32_t>(ub1.x), static_cast<int32_t>(ub1.y)};
    ia00 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, b0, ia00, false);
    ia01 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, b1, ia01, false);
    ia10 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, b0, ia10, false);
    ia11 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, b1, ia11, false);
  }
#endif
  muse_fitq2_scale_ksup_pair_s4<CODE_ID>(sXds, m_wbase + 0, lhi, ia00, ia01, c00, c01);
  muse_fitq2_scale_ksup_pair_s4<CODE_ID>(sXds, m_wbase + 16, lhi, ia10, ia11, c10, c11);
}

// 512-thread 128x128 native zero-upscale FITQ2 IU4 (s4 x s4) prefill WMMA
// (4 wm x 4 wn Wave32s, 32 M x 32 N per wave, 1 NT weight burst + 1 x_q4 burst per thread,
// 2 barriers/ks, LDS <= 24 KiB, VGPR <= 140, 0 spills).
template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_wmma128_iu4_body(
    const uint32_t* __restrict__ load_row_tiles,
    bool has_load,
    bool has_compute,
    const uint8_t* __restrict__ x_q4,
    const float2* __restrict__ x_ds,
    muse_fitq2_sxq4_elem_t (*sXq)[kFitq2SXq4Cols],
    float2* __restrict__ sXds,
    muse_fitq2_sw4_elem_t (*sW)[8][kFitq2SW4Lanes],
    uint32_t* __restrict__ w_raw,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    int32_t tid,
    int32_t wm,
    int32_t wn,
    int32_t load_nt,
    int32_t load_sh,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t& acc00,
    kps::keel::gpu_compat::f32_vec8_t& acc01,
    kps::keel::gpu_compat::f32_vec8_t& acc10,
    kps::keel::gpu_compat::f32_vec8_t& acc11) noexcept {
  if (ks_beg >= ks_end) return;
  constexpr uint32_t kTW = (CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u;
  const int32_t c4 = tid & 3;
  const int32_t mr = tid >> 2;         // 0..127 across 512 threads
  const int32_t m_wbase = wm << 5;     // 0, 32, 64, 96
  const int32_t n_wbase = wn << 1;     // 0, 2, 4, 6
  const int32_t s_base = load_sh << 2; // 0 or 4
  uint32_t i0 = 0u, i1 = 0u, i2 = 0u, bo0 = 0u;
  muse_fitq2_row_window_params<CODE_ID>(static_cast<uint32_t>(l16), i0, i1, i2, bo0);

  const uint32_t* __restrict__ tptr =
      load_row_tiles + static_cast<size_t>(ks_beg * 8 + s_base) * kTW;

  uint4 x_pf = make_uint4(0u, 0u, 0u, 0u);
  float2 xds_pf = make_float2(0.0f, 0.0f);
  uint4 pf = make_uint4(0u, 0u, 0u, 0u);
  muse_fitq2_load_x4_pf<128>(x_q4, x_ds, m_base, m_rem, K_pad, n_ksup, ks_beg, tid, mr, c4, x_pf, xds_pf);
  muse_fitq2_load_1x_half_nt<CODE_ID>(tptr, has_load, lane, pf);

#pragma unroll 1
  for (int32_t ks = ks_beg; ks < ks_end; ++ks) {
    const bool has_next = (ks + 1 < ks_end);

    muse_fitq2_store_x4_pf<128>(sXq, sXds, tid, mr, c4, x_pf, xds_pf);
    muse_fitq2_decode_1x_half_to_sW4<CODE_ID, 8>(
        w_raw, pf, has_load, sW, s_base, load_nt, lane, l16, lhi, i0, i1, i2, bo0);
    muse_fitq2_lds_barrier();

    if (has_next) {
      muse_fitq2_load_x4_pf<128>(x_q4, x_ds, m_base, m_rem, K_pad, n_ksup, ks + 1, tid, mr, c4, x_pf, xds_pf);
      tptr += static_cast<size_t>(8) * kTW;
      muse_fitq2_load_1x_half_nt<CODE_ID>(tptr, has_load, lane, pf);
    }

    if (has_compute) {
      muse_fitq2_wmma_2x2_iu4_compute_amd<CODE_ID, 8>(
          sXq, sXds, sW, m_wbase, n_wbase, lane, l16, lhi, acc00, acc01, acc10, acc11);
    }
    if (has_next) muse_fitq2_lds_barrier();
  }
  const float* const sRow = muse_fitq2_finish_rows_amd(x_ds, sXds, m_base, m_wbase, m_rem, n_ksup, ks_beg, ks_end, lane);
  muse_fitq2_add_row_bias_s4<CODE_ID>(sRow, m_wbase, lhi, acc00, acc01, acc10, acc11);
}

__device__ __forceinline__ void muse_fitq2_wmma128_iu4_dispatch(
    int32_t code_id,
    const uint32_t* __restrict__ load_row_tiles,
    bool has_load,
    bool has_compute,
    const uint8_t* __restrict__ x_q4,
    const float2* __restrict__ x_ds,
    muse_fitq2_sxq4_elem_t (*sXq)[kFitq2SXq4Cols],
    float2* __restrict__ sXds,
    muse_fitq2_sw4_elem_t (*sW)[8][kFitq2SW4Lanes],
    uint32_t* __restrict__ w_raw,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    int32_t tid,
    int32_t wm,
    int32_t wn,
    int32_t load_nt,
    int32_t load_sh,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    kps::keel::gpu_compat::f32_vec8_t& acc00,
    kps::keel::gpu_compat::f32_vec8_t& acc01,
    kps::keel::gpu_compat::f32_vec8_t& acc10,
    kps::keel::gpu_compat::f32_vec8_t& acc11) noexcept {
  switch (code_id) {
    case 0: muse_fitq2_wmma128_iu4_body<0>(load_row_tiles, has_load, has_compute, x_q4, x_ds, sXq, sXds, sW, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, load_nt, load_sh, lane, l16, lhi, acc00, acc01, acc10, acc11); break;
    case 1: muse_fitq2_wmma128_iu4_body<1>(load_row_tiles, has_load, has_compute, x_q4, x_ds, sXq, sXds, sW, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, load_nt, load_sh, lane, l16, lhi, acc00, acc01, acc10, acc11); break;
    case 2: muse_fitq2_wmma128_iu4_body<2>(load_row_tiles, has_load, has_compute, x_q4, x_ds, sXq, sXds, sW, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, load_nt, load_sh, lane, l16, lhi, acc00, acc01, acc10, acc11); break;
    case 3: muse_fitq2_wmma128_iu4_body<3>(load_row_tiles, has_load, has_compute, x_q4, x_ds, sXq, sXds, sW, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, load_nt, load_sh, lane, l16, lhi, acc00, acc01, acc10, acc11); break;
    default: muse_fitq2_wmma128_iu4_body<4>(load_row_tiles, has_load, has_compute, x_q4, x_ds, sXq, sXds, sW, w_raw, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, load_nt, load_sh, lane, l16, lhi, acc00, acc01, acc10, acc11); break;
  }
}

template <int FIXED_CODE>
__device__ __forceinline__ void muse_fitq2_wmma128_iu4_entry(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const uint8_t* __restrict__ x_q4,
    const float2* __restrict__ x_ds,
    float* __restrict__ y_out,
    int32_t M,
    int32_t N,
    int32_t K_pad,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t code_id,
    int32_t add_mode) noexcept {
  int32_t swz_bx = 0, swz_by = 0;
  muse_fitq2_swizzle_grid(swz_bx, swz_by);
  const int32_t m_base = swz_by * 128;
  const int32_t tiles_r = N >> 4;
  const int32_t num_wg_x = (tiles_r + 7) >> 3;
  if (swz_bx >= num_wg_x || m_base >= M) return;

  constexpr int32_t kWRawHalfStride =
      (FIXED_CODE == 0) ? 64 : (FIXED_CODE == 1) ? 80 : (FIXED_CODE == 2) ? 96 : 112;
  alignas(16) __shared__ muse_fitq2_sxq4_elem_t sXq[128][kFitq2SXq4Cols];
  alignas(16) __shared__ float2 sXds[128];
  alignas(16) __shared__ muse_fitq2_sw4_elem_t sW[8][8][kFitq2SW4Lanes];
  alignas(16) __shared__ uint32_t sW_raw[16][kWRawHalfStride];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = (FIXED_CODE >= 0) ? __builtin_amdgcn_readfirstlane(tid >> 5) : (tid >> 5);
  const int32_t wm = wave >> 2;      // 0..3
  const int32_t wn = wave & 3;       // 0..3
  const int32_t load_nt = wave >> 1; // 0..7
  const int32_t load_sh = wave & 1;  // 0 or 1
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t m_rem = min(128, M - m_base);
  const int32_t m_wbase = wm << 5;
  const int32_t m_rem_w = max(0, min(32, m_rem - m_wbase));
  const int32_t n_ksup = K_pad >> 7;
  const int32_t k_splits = static_cast<int32_t>(gridDim.z);
  const int32_t k_sid = static_cast<int32_t>(blockIdx.z);
  const int32_t ks_chunk = (n_ksup + k_splits - 1) / k_splits;
  const int32_t ks_beg = min(n_ksup, k_sid * ks_chunk);
  const int32_t ks_end = min(n_ksup, ks_beg + ks_chunk);
  const int32_t cid = (FIXED_CODE >= 0) ? FIXED_CODE : code_id;
  const uint32_t tw = muse_fitq2_tile_words(cid);
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(tw);
  const bool apply_scale_now = (k_splits == 1);
  float* __restrict__ y_slice = apply_scale_now
      ? y_out
      : (y_out + static_cast<size_t>(k_sid) * static_cast<size_t>(M) * static_cast<size_t>(N));
  const int32_t eff_stride = apply_scale_now ? dst_stride : N;
  const int32_t eff_col_off = apply_scale_now ? dst_col_off : 0;

  using kps::keel::gpu_compat::f32_vec8_t;
  auto store_ntile = [&](int32_t tr,
                         const f32_vec8_t& c0,
                         const f32_vec8_t& c1) __attribute__((always_inline)) {
    const int32_t out_n = (tr << 4) + l16;
    if (out_n < N) {
      const float sc = apply_scale_now ? s_eff[out_n] : 1.0f;
      const int32_t am = apply_scale_now ? add_mode : 0;
      muse_fitq2_store_tile(y_slice, M, eff_stride, eff_col_off, m_base, m_wbase + 0, out_n, lhi, sc, am, c0);
      if (m_rem_w > 16) muse_fitq2_store_tile(y_slice, M, eff_stride, eff_col_off, m_base, m_wbase + 16, out_n, lhi, sc, am, c1);
    }
  };

  for (int32_t wg_x = swz_bx;
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr_load = (wg_x << 3) + load_nt;
    const bool has_load = (tr_load < tiles_r);
    const int32_t tr0 = (wg_x << 3) + (wn << 1);
    const int32_t tr1 = tr0 + 1;
    const bool has_row0 = (tr0 < tiles_r);
    const bool has_row1 = (tr1 < tiles_r);
    const uint32_t* __restrict__ load_row_tiles =
        tiles + (has_load ? static_cast<size_t>(tr_load) * row_stride_u32 : size_t{0});
    f32_vec8_t acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if constexpr (FIXED_CODE >= 0) {
      muse_fitq2_wmma128_iu4_body<FIXED_CODE>(
          load_row_tiles, has_load, has_row0, x_q4, x_ds, sXq, sXds, sW, sW_raw[wave],
          m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, load_nt, load_sh,
          lane, l16, lhi, acc00, acc01, acc10, acc11);
    } else {
      muse_fitq2_wmma128_iu4_dispatch(
          cid, load_row_tiles, has_load, has_row0, x_q4, x_ds, sXq, sXds, sW, sW_raw[wave],
          m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, wm, wn, load_nt, load_sh,
          lane, l16, lhi, acc00, acc01, acc10, acc11);
    }
    if (m_rem_w > 0) {
      if (has_row0) store_ntile(tr0, acc00, acc10);
      if (has_row1) store_ntile(tr1, acc01, acc11);
    }
    if (wg_x + static_cast<int32_t>(gridDim.x) < num_wg_x) {
      muse_fitq2_lds_barrier();
    }
  }
}

#define ANNUL_DEFINE_FITQ2_WMMA128_IU4(NAME, CODE_VAL) \
  extern "C" __global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8, 16))) NAME( \
      const uint32_t* __restrict__ tiles, const float* __restrict__ s_eff, \
      const uint8_t* __restrict__ x_q4, const float2* __restrict__ x_ds, \
      float* __restrict__ y_out, int32_t M, int32_t N, int32_t K_pad, \
      int32_t dst_col_off, int32_t dst_stride, int32_t code_id, int32_t add_mode) { \
    muse_fitq2_wmma128_iu4_entry<CODE_VAL>(tiles, s_eff, x_q4, x_ds, y_out, M, N, K_pad, dst_col_off, dst_stride, code_id, add_mode); \
  }

ANNUL_DEFINE_FITQ2_WMMA128_IU4(k_muse_fitq2_t2_wmma128_iu4, 0)
ANNUL_DEFINE_FITQ2_WMMA128_IU4(k_muse_fitq2_t3_wmma128_iu4, 2)
ANNUL_DEFINE_FITQ2_WMMA128_IU4(k_muse_fitq2_t3p5_wmma128_iu4, 3)
ANNUL_DEFINE_FITQ2_WMMA128_IU4(k_muse_fitq2_wmma128_iu4, -1)

#undef ANNUL_DEFINE_FITQ2_WMMA128_IU4

// Shared fused 64x128 (Block=256) FITQ2 (t3 / t3p5 / mixed) MLP gate+up+SwiGLU+FWHT128+s4 IU4 body.
template <int CID_G, int CID_U>
__device__ __forceinline__ void muse_fitq2_mlp_gu_swiglu_prep_x_m64_iu4_impl(
    const uint32_t* __restrict__ tiles_g,
    const float* __restrict__ s_eff_g,
    const uint32_t* __restrict__ tiles_u,
    const float* __restrict__ s_eff_u,
    const uint8_t* __restrict__ x_q4,
    const float2* __restrict__ x_ds,
    const uint8_t* __restrict__ suh_bits_dn,
    uint8_t* __restrict__ x_q4_dn,
    float2* __restrict__ x_ds_dn,
    int32_t M,
    int32_t H,
    int32_t K_pad,
    float clip) noexcept {
  constexpr uint32_t kTW_G = (CID_G == 3) ? 28u : 24u;
  constexpr uint32_t kTW_U = (CID_U == 3) ? 28u : 24u;
  constexpr int32_t kWRawHalfStride = ((CID_G == 3) || (CID_U == 3)) ? 112 : 96;
  int32_t blk = 0, swz_by = 0;
  muse_fitq2_swizzle_grid(blk, swz_by);
  const int32_t m_base = swz_by * 64;
  if (m_base >= M || (blk << 7) >= H) return;

  __shared__ union {
    struct {
      alignas(16) muse_fitq2_sxq4_elem_t sXq[64][kFitq2SXq4Cols];
      alignas(16) float2 sXds[64];
      alignas(16) muse_fitq2_sw4_elem_t sW[8][8][kFitq2SW4Lanes];
      alignas(16) uint32_t sW_raw[8][kWRawHalfStride];
    } gemm;
    alignas(16) float sH[32][128];
  } smem;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t wm = wave >> 2;
  const int32_t wn = wave & 3;
  const int32_t m_wbase = wm << 5;
  const int32_t n_wbase = wn << 1;
  const int32_t s_base = wm << 2;
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t c4 = tid & 3;
  const int32_t mr = tid >> 2;
  const int32_t m_rem = min(64, M - m_base);
  const int32_t n_ksup = K_pad >> 7;

  const int32_t tr0 = (blk << 3) + n_wbase;
  const size_t row_stride_g = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(kTW_G);
  const size_t row_stride_u = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(kTW_U);
  const uint32_t* __restrict__ tp_g0 = tiles_g + static_cast<size_t>(tr0) * row_stride_g + static_cast<size_t>(s_base) * kTW_G;
  const uint32_t* __restrict__ tp_u0 = tiles_u + static_cast<size_t>(tr0) * row_stride_u + static_cast<size_t>(s_base) * kTW_U;
  uint32_t* __restrict__ w_raw = smem.gemm.sW_raw[wave];

  using kps::keel::gpu_compat::f32_vec8_t;
  f32_vec8_t ag00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t ag01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t ag10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t ag11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  uint4 x_pf = make_uint4(0u, 0u, 0u, 0u);
  float2 xds_pf = make_float2(0.0f, 0.0f);
  uint4 pf0 = make_uint4(0u, 0u, 0u, 0u), pf1 = make_uint4(0u, 0u, 0u, 0u);
  if (n_ksup > 0) {
    muse_fitq2_load_x4_pf<64>(x_q4, x_ds, m_base, m_rem, K_pad, n_ksup, 0, tid, mr, c4, x_pf, xds_pf);
    muse_fitq2_load_1x_half_nt<CID_G>(tp_g0, true, lane, pf0);
    muse_fitq2_load_1x_half_nt<CID_G>(tp_g0 + row_stride_g, true, lane, pf1);
  }

#pragma unroll 1
  for (int32_t ks = 0; ks < n_ksup; ++ks) {
    const bool has_next = (ks + 1 < n_ksup);

    muse_fitq2_store_x4_pf<64>(smem.gemm.sXq, smem.gemm.sXds, tid, mr, c4, x_pf, xds_pf);
    {
      uint32_t r_g = static_cast<uint32_t>(l16);
#if ANNUL_AMD_GFX12
      if constexpr (CID_G != CID_U) asm volatile("" : "+v"(r_g));
      const int32_t l16_g = static_cast<int32_t>(r_g);
#else
      const int32_t l16_g = l16;
#endif
      uint32_t i0_g = 0u, i1_g = 0u, i2_g = 0u, bo0_g = 0u;
      muse_fitq2_row_window_params<CID_G>(r_g, i0_g, i1_g, i2_g, bo0_g);
      muse_fitq2_decode_1x_half_to_sW4<CID_G, 8>(
          w_raw, pf0, true, smem.gemm.sW, s_base, n_wbase, lane, l16_g, lhi, i0_g, i1_g, i2_g, bo0_g);
      muse_fitq2_decode_1x_half_to_sW4<CID_G, 8>(
          w_raw, pf1, true, smem.gemm.sW, s_base, n_wbase + 1, lane, l16_g, lhi, i0_g, i1_g, i2_g, bo0_g);
    }
    muse_fitq2_lds_barrier();

    muse_fitq2_load_1x_half_nt<CID_U>(tp_u0, true, lane, pf0);
    muse_fitq2_load_1x_half_nt<CID_U>(tp_u0 + row_stride_u, true, lane, pf1);
    muse_fitq2_wmma_2x2_iu4_compute_amd<CID_G, 8>(
        smem.gemm.sXq, smem.gemm.sXds, smem.gemm.sW, m_wbase, n_wbase, lane, l16, lhi, ag00, ag01, ag10, ag11);
    muse_fitq2_lds_barrier();

    {
      uint32_t r_u = static_cast<uint32_t>(l16);
#if ANNUL_AMD_GFX12
      if constexpr (CID_G != CID_U) asm volatile("" : "+v"(r_u));
      const int32_t l16_u = static_cast<int32_t>(r_u);
#else
      const int32_t l16_u = l16;
#endif
      uint32_t i0_u = 0u, i1_u = 0u, i2_u = 0u, bo0_u = 0u;
      muse_fitq2_row_window_params<CID_U>(r_u, i0_u, i1_u, i2_u, bo0_u);
      muse_fitq2_decode_1x_half_to_sW4<CID_U, 8>(
          w_raw, pf0, true, smem.gemm.sW, s_base, n_wbase, lane, l16_u, lhi, i0_u, i1_u, i2_u, bo0_u);
      muse_fitq2_decode_1x_half_to_sW4<CID_U, 8>(
          w_raw, pf1, true, smem.gemm.sW, s_base, n_wbase + 1, lane, l16_u, lhi, i0_u, i1_u, i2_u, bo0_u);
    }
    muse_fitq2_lds_barrier();

    if (has_next) {
      tp_g0 += static_cast<size_t>(8) * kTW_G;
      tp_u0 += static_cast<size_t>(8) * kTW_U;
      muse_fitq2_load_1x_half_nt<CID_G>(tp_g0, true, lane, pf0);
      muse_fitq2_load_1x_half_nt<CID_G>(tp_g0 + row_stride_g, true, lane, pf1);
      muse_fitq2_load_x4_pf<64>(x_q4, x_ds, m_base, m_rem, K_pad, n_ksup, ks + 1, tid, mr, c4, x_pf, xds_pf);
    }
    muse_fitq2_wmma_2x2_iu4_compute_amd<CID_U, 8>(
        smem.gemm.sXq, smem.gemm.sXds, smem.gemm.sW, m_wbase, n_wbase, lane, l16, lhi, au00, au01, au10, au11);
    if (has_next) muse_fitq2_lds_barrier();
  }

  {
    const float* const sRow = muse_fitq2_finish_rows_amd(
        x_ds, smem.gemm.sXds, m_base, m_wbase, m_rem, n_ksup, 0, n_ksup, lane);
    muse_fitq2_add_row_bias_s4<CID_G>(sRow, m_wbase, lhi, ag00, ag01, ag10, ag11);
    muse_fitq2_add_row_bias_s4<CID_U>(sRow, m_wbase, lhi, au00, au01, au10, au11);
  }

  muse_fitq2_mlp_2x2_epilogue_amd<8, 2, true>(
      smem.sH, s_eff_g, s_eff_u, suh_bits_dn, x_q4_dn, x_ds_dn,
      blk, m_base, M, H, wave, wm, wn, lane, l16, lhi, clip,
      ag00, ag01, ag10, ag11, au00, au01, au10, au11);
}

// Shared fused 128x128 (Block=512) FITQ2 (t3 / t3p5 / mixed) MLP gate+up+SwiGLU+FWHT128+s4 IU4 body.
template <int CID_G, int CID_U>
__device__ __forceinline__ void muse_fitq2_mlp_gu_swiglu_prep_x_m128_iu4_impl(
    const uint32_t* __restrict__ tiles_g,
    const float* __restrict__ s_eff_g,
    const uint32_t* __restrict__ tiles_u,
    const float* __restrict__ s_eff_u,
    const uint8_t* __restrict__ x_q4,
    const float2* __restrict__ x_ds,
    const uint8_t* __restrict__ suh_bits_dn,
    uint8_t* __restrict__ x_q4_dn,
    float2* __restrict__ x_ds_dn,
    int32_t M,
    int32_t H,
    int32_t K_pad,
    float clip) noexcept {
  constexpr uint32_t kTW_G = (CID_G == 3) ? 28u : 24u;
  constexpr uint32_t kTW_U = (CID_U == 3) ? 28u : 24u;
  constexpr int32_t kWRawHalfStride = ((CID_G == 3) || (CID_U == 3)) ? 112 : 96;
  int32_t blk = 0, swz_by = 0;
  muse_fitq2_swizzle_grid(blk, swz_by);
  const int32_t m_base = swz_by * 128;
  if (m_base >= M || (blk << 7) >= H) return;

  __shared__ union {
    struct {
      alignas(16) muse_fitq2_sxq4_elem_t sXq[128][kFitq2SXq4Cols];
      alignas(16) float2 sXds[128];
      alignas(16) muse_fitq2_sw4_elem_t sW[8][8][kFitq2SW4Lanes];
      alignas(16) uint32_t sW_raw[16][kWRawHalfStride];
    } gemm;
    alignas(16) float sH[32][128];
  } smem;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int32_t wm = wave >> 2;
  const int32_t wn = wave & 3;
  const int32_t load_nt = wave >> 1;
  const int32_t load_sh = wave & 1;
  const int32_t m_wbase = wm << 5;
  const int32_t n_wbase = wn << 1;
  const int32_t s_base = load_sh << 2;
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t c4 = tid & 3;
  const int32_t mr = tid >> 2;
  const int32_t m_rem = min(128, M - m_base);
  const int32_t n_ksup = K_pad >> 7;

  const int32_t tr_load = (blk << 3) + load_nt;
  const size_t row_stride_g = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(kTW_G);
  const size_t row_stride_u = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(kTW_U);
  const uint32_t* __restrict__ tp_g = tiles_g + static_cast<size_t>(tr_load) * row_stride_g + static_cast<size_t>(s_base) * kTW_G;
  const uint32_t* __restrict__ tp_u = tiles_u + static_cast<size_t>(tr_load) * row_stride_u + static_cast<size_t>(s_base) * kTW_U;
  uint32_t* __restrict__ w_raw = smem.gemm.sW_raw[wave];

  using kps::keel::gpu_compat::f32_vec8_t;
  f32_vec8_t ag00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t ag01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t ag10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t ag11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t au11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  uint4 x_pf = make_uint4(0u, 0u, 0u, 0u);
  float2 xds_pf = make_float2(0.0f, 0.0f);
  uint4 pf = make_uint4(0u, 0u, 0u, 0u);
  if (n_ksup > 0) {
    muse_fitq2_load_x4_pf<128>(x_q4, x_ds, m_base, m_rem, K_pad, n_ksup, 0, tid, mr, c4, x_pf, xds_pf);
    muse_fitq2_load_1x_half_nt<CID_G>(tp_g, true, lane, pf);
  }

#pragma unroll 1
  for (int32_t ks = 0; ks < n_ksup; ++ks) {
    const bool has_next = (ks + 1 < n_ksup);

    muse_fitq2_store_x4_pf<128>(smem.gemm.sXq, smem.gemm.sXds, tid, mr, c4, x_pf, xds_pf);
    {
      uint32_t r_g = static_cast<uint32_t>(l16);
#if ANNUL_AMD_GFX12
      if constexpr (CID_G != CID_U) asm volatile("" : "+v"(r_g));
#endif
      uint32_t i0_g = 0u, i1_g = 0u, i2_g = 0u, bo0_g = 0u;
      muse_fitq2_row_window_params<CID_G>(r_g, i0_g, i1_g, i2_g, bo0_g);
      muse_fitq2_decode_1x_half_to_sW4<CID_G, 8>(
          w_raw, pf, true, smem.gemm.sW, s_base, load_nt, lane, l16, lhi, i0_g, i1_g, i2_g, bo0_g);
    }
    muse_fitq2_lds_barrier();

    muse_fitq2_load_1x_half_nt<CID_U>(tp_u, true, lane, pf);
    muse_fitq2_wmma_2x2_iu4_compute_amd<CID_G, 8>(
        smem.gemm.sXq, smem.gemm.sXds, smem.gemm.sW, m_wbase, n_wbase, lane, l16, lhi, ag00, ag01, ag10, ag11);
    muse_fitq2_lds_barrier();

    {
      uint32_t r_u = static_cast<uint32_t>(l16);
#if ANNUL_AMD_GFX12
      if constexpr (CID_G != CID_U) asm volatile("" : "+v"(r_u));
#endif
      uint32_t i0_u = 0u, i1_u = 0u, i2_u = 0u, bo0_u = 0u;
      muse_fitq2_row_window_params<CID_U>(r_u, i0_u, i1_u, i2_u, bo0_u);
      muse_fitq2_decode_1x_half_to_sW4<CID_U, 8>(
          w_raw, pf, true, smem.gemm.sW, s_base, load_nt, lane, l16, lhi, i0_u, i1_u, i2_u, bo0_u);
    }
    muse_fitq2_lds_barrier();

    if (has_next) {
      tp_g += static_cast<size_t>(8) * kTW_G;
      tp_u += static_cast<size_t>(8) * kTW_U;
      muse_fitq2_load_1x_half_nt<CID_G>(tp_g, true, lane, pf);
      muse_fitq2_load_x4_pf<128>(x_q4, x_ds, m_base, m_rem, K_pad, n_ksup, ks + 1, tid, mr, c4, x_pf, xds_pf);
    }
    muse_fitq2_wmma_2x2_iu4_compute_amd<CID_U, 8>(
        smem.gemm.sXq, smem.gemm.sXds, smem.gemm.sW, m_wbase, n_wbase, lane, l16, lhi, au00, au01, au10, au11);
    if (has_next) muse_fitq2_lds_barrier();
  }

  {
    const float* const sRow = muse_fitq2_finish_rows_amd(
        x_ds, smem.gemm.sXds, m_base, m_wbase, m_rem, n_ksup, 0, n_ksup, lane);
    muse_fitq2_add_row_bias_s4<CID_G>(sRow, m_wbase, lhi, ag00, ag01, ag10, ag11);
    muse_fitq2_add_row_bias_s4<CID_U>(sRow, m_wbase, lhi, au00, au01, au10, au11);
  }

  muse_fitq2_mlp_2x2_epilogue_amd<16, 4, true>(
      smem.sH, s_eff_g, s_eff_u, suh_bits_dn, x_q4_dn, x_ds_dn,
      blk, m_base, M, H, wave, wm, wn, lane, l16, lhi, clip,
      ag00, ag01, ag10, ag11, au00, au01, au10, au11);
}

#define ANNUL_DEFINE_FITQ2_MLP_IU4_PAIR(PREFIX, CID_G, CID_U)                                   \
  extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 16))) \
  PREFIX##_m64_iu4(                                                                             \
      const uint32_t* __restrict__ tiles_g, const float* __restrict__ s_eff_g,                  \
      const uint32_t* __restrict__ tiles_u, const float* __restrict__ s_eff_u,                  \
      const uint8_t* __restrict__ x_q4, const float2* __restrict__ x_ds,                        \
      const uint8_t* __restrict__ suh_bits_dn, uint8_t* __restrict__ x_q4_dn,                   \
      float2* __restrict__ x_ds_dn, int32_t M, int32_t H, int32_t K_pad, float clip) {          \
    muse_fitq2_mlp_gu_swiglu_prep_x_m64_iu4_impl<CID_G, CID_U>(                                 \
        tiles_g, s_eff_g, tiles_u, s_eff_u, x_q4, x_ds, suh_bits_dn, x_q4_dn, x_ds_dn,          \
        M, H, K_pad, clip);                                                                     \
  }                                                                                             \
  extern "C" __global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8, 16))) \
  PREFIX##_m128_iu4(                                                                            \
      const uint32_t* __restrict__ tiles_g, const float* __restrict__ s_eff_g,                  \
      const uint32_t* __restrict__ tiles_u, const float* __restrict__ s_eff_u,                  \
      const uint8_t* __restrict__ x_q4, const float2* __restrict__ x_ds,                        \
      const uint8_t* __restrict__ suh_bits_dn, uint8_t* __restrict__ x_q4_dn,                   \
      float2* __restrict__ x_ds_dn, int32_t M, int32_t H, int32_t K_pad, float clip) {          \
    muse_fitq2_mlp_gu_swiglu_prep_x_m128_iu4_impl<CID_G, CID_U>(                                \
        tiles_g, s_eff_g, tiles_u, s_eff_u, x_q4, x_ds, suh_bits_dn, x_q4_dn, x_ds_dn,          \
        M, H, K_pad, clip);                                                                     \
  }

ANNUL_DEFINE_FITQ2_MLP_IU4_PAIR(k_muse_fitq2_t3_mlp_gu_swiglu_prep_x, 2, 2)
ANNUL_DEFINE_FITQ2_MLP_IU4_PAIR(k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x, 3, 3)
ANNUL_DEFINE_FITQ2_MLP_IU4_PAIR(k_muse_fitq2_t3_t3p5_mlp_gu_swiglu_prep_x, 2, 3)
ANNUL_DEFINE_FITQ2_MLP_IU4_PAIR(k_muse_fitq2_t3p5_t3_mlp_gu_swiglu_prep_x, 3, 2)
#undef ANNUL_DEFINE_FITQ2_MLP_IU4_PAIR
#endif  // !__CUDACC__

#if defined(__CUDACC__)
// 4b-CUDA. High-throughput 128x128 2x4 warp-tiled Ampere Tensor Core prefill kernel.
//          Block=256 (8 warps = 2 m_grp x 4 n_grp), 2 N-subtiles per block reusing
//          sXq[128][8] + sXds[128] once per ks. Each m_grp loads half the K_SUPER weight
//          tiles (4*kTW u32s = 1 coalesced cp.async burst/warp) double-buffered across
//          n_sub=0/n_sub=1/ks+1 and decodes into conflict-free sW_dec[8][4][16][4].
//          Two-half M-loop holds only 16 int32 acc regs live -> <= 128 regs/thread, 0 spills.
// Runtime-code_id decode helper for generic (FIXED_CODE == -1) prefill fallback (single K-loop, 0 spills).
__device__ __forceinline__ uint32_t muse_fitq2_decode_step_smem_dyn_cuda(
    int32_t code_id,
    const uint32_t* __restrict__ tw,
    uint32_t r,
    const Fitq2StepParamCuda& sp,
    uint32_t kt,
    uint32_t fsh) noexcept {
  if (code_id == 3) return muse_fitq2_decode_step_smem_cuda<3>(tw, r, sp, kt, fsh);
  if (code_id == 4) return muse_fitq2_decode_step_smem_cuda<4>(tw, r, sp, kt, fsh);
  return muse_fitq2_decode_step_smem_cuda<2>(tw, r, sp, kt, fsh);
}

template <int CODE_ID, int WRAW_HALF_STRIDE>
__device__ __forceinline__ void muse_fitq2_wmma128_prefill_body_cuda(
    const uint32_t* __restrict__ row_tiles0,
    uint32_t stride4_u32,
    uint32_t row_flags,  // bit 0: has_row0, bit 1: has_row1
    int32_t dyn_cid,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    uint4 (*sXq)[8],
    float2* __restrict__ sXds,
    uint32_t (*sW_dec)[4][16][4],
    uint32_t (*sW_raw)[8][WRAW_HALF_STRIDE],
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3,
    kps::keel::gpu_compat::f32_vec8_t& acc4,
    kps::keel::gpu_compat::f32_vec8_t& acc5,
    kps::keel::gpu_compat::f32_vec8_t& acc6,
    kps::keel::gpu_compat::f32_vec8_t& acc7) noexcept {
  if (ks_beg >= ks_end) return;
  const int32_t cid = (CODE_ID >= 0) ? CODE_ID : dyn_cid;
  const uint32_t kTW = (CODE_ID >= 0)
      ? ((CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u)
      : muse_fitq2_tile_words(cid);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t m_grp = wave >> 2;
  const int32_t n_grp = wave & 3;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t s_base = m_grp << 2;
  const bool has_row0 = (row_flags & 1u) != 0u;
  const bool has_row1 = (row_flags & 2u) != 0u;

  auto get_params = [&](uint32_t r) __attribute__((always_inline)) -> Fitq2StepParamCuda {
    if constexpr (CODE_ID >= 0) {
      return muse_fitq2_step_params_cuda<CODE_ID>(r, static_cast<uint32_t>(tid4));
    } else {
      if (cid == 0) return muse_fitq2_step_params_cuda<0>(r, static_cast<uint32_t>(tid4));
      if (cid == 1) return muse_fitq2_step_params_cuda<1>(r, static_cast<uint32_t>(tid4));
      if (cid == 2) return muse_fitq2_step_params_cuda<2>(r, static_cast<uint32_t>(tid4));
      return muse_fitq2_step_params_cuda<3>(r, static_cast<uint32_t>(tid4));
    }
  };
  const Fitq2StepParamCuda p_lo = get_params(static_cast<uint32_t>(gid));
  const Fitq2StepParamCuda p_hi = get_params(static_cast<uint32_t>(gid + 8));
  const uint32_t packed_p =
      p_lo.w0 | (p_lo.w1 << 5u) | (p_lo.bo << 10u) |
      (p_hi.w0 << 15u) | (p_hi.w1 << 20u) | (p_hi.bo << 25u);
  const uint32_t kt = (CODE_ID >= 0)
      ? muse_fitq2_phase_k_cuda<(CODE_ID >= 0 ? CODE_ID : 2)>(static_cast<uint32_t>(tid4))
      : ((cid == 3 || cid == 4) ? muse_fitq2_phase_k_cuda<3>(static_cast<uint32_t>(tid4))
                                : muse_fitq2_phase_k_cuda<2>(static_cast<uint32_t>(tid4)));

  auto issue_w_half = [&](int32_t buf, bool is_r1, int32_t ks_idx, bool valid) __attribute__((always_inline)) {
    if (valid && static_cast<uint32_t>(lane) < kTW) {
      const uint32_t* base = is_r1 ? (row_tiles0 + stride4_u32) : row_tiles0;
      const uint32_t* src = base + static_cast<size_t>(ks_idx * 8 + s_base) * kTW;
      muse_fitq2_cp_async_16(sW_raw[buf][wave] + (lane << 2), src + (lane << 2));
    }
  };

  auto decode_half_to_sW = [&](int32_t buf) __attribute__((always_inline)) {
    const uint32_t* __restrict__ wr = sW_raw[buf][wave];
    uint32_t pp = packed_p;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    // Keep bit-window params packed in 1 reg across the K-loop on Blackwell.
    asm volatile("" : "+r"(pp));
#endif
    const Fitq2StepParamCuda lo_p = {pp & 31u, (pp >> 5u) & 31u, (pp >> 10u) & 31u};
    const Fitq2StepParamCuda hi_p = {(pp >> 15u) & 31u, (pp >> 20u) & 31u, (pp >> 25u) & 31u};
    const uint32_t fsh = static_cast<uint32_t>(tid4) << 1u;
#pragma unroll
    for (int32_t sl = 0; sl < 4; ++sl) {
      const uint32_t* tw = wr + static_cast<size_t>(sl) * kTW;
      if constexpr (CODE_ID >= 0) {
        sW_dec[s_base + sl][n_grp][gid][tid4] =
            muse_fitq2_decode_step_smem_cuda<CODE_ID>(tw, static_cast<uint32_t>(gid), lo_p, kt, fsh);
        sW_dec[s_base + sl][n_grp][gid + 8][tid4] =
            muse_fitq2_decode_step_smem_cuda<CODE_ID>(tw, static_cast<uint32_t>(gid + 8), hi_p, kt, fsh);
      } else {
        sW_dec[s_base + sl][n_grp][gid][tid4] =
            muse_fitq2_decode_step_smem_dyn_cuda(cid, tw, static_cast<uint32_t>(gid), lo_p, kt, fsh);
        sW_dec[s_base + sl][n_grp][gid + 8][tid4] =
            muse_fitq2_decode_step_smem_dyn_cuda(cid, tw, static_cast<uint32_t>(gid + 8), hi_p, kt, fsh);
      }
    }
  };

  auto compute_half_m = [&](int32_t m_off,
                            kps::keel::gpu_compat::f32_vec8_t& c0,
                            kps::keel::gpu_compat::f32_vec8_t& c1) __attribute__((always_inline)) {
    int32_t ilo0[4] = {0, 0, 0, 0}, ihi0[4] = {0, 0, 0, 0};
    int32_t ilo1[4] = {0, 0, 0, 0}, ihi1[4] = {0, 0, 0, 0};
#pragma unroll 1
    for (int32_t c = 0; c < 4; ++c) {
      const uint32_t b0_lo = sW_dec[2 * c][n_grp][gid][tid4];
      const uint32_t b1_lo = sW_dec[2 * c + 1][n_grp][gid][tid4];
      const uint32_t b0_hi = sW_dec[2 * c][n_grp][gid + 8][tid4];
      const uint32_t b1_hi = sW_dec[2 * c + 1][n_grp][gid + 8][tid4];
      const int32_t cb0 = (2 * c) ^ gid;
      const int32_t cb1 = (2 * c + 1) ^ gid;
      {
        const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sXq[m_off + gid][cb0])[tid4];
        const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sXq[m_off + 8 + gid][cb0])[tid4];
        const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sXq[m_off + gid][cb1])[tid4];
        const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sXq[m_off + 8 + gid][cb1])[tid4];
        muse_fitq2_mma_m16n8k32_s8(ilo0, a0, a1, a2, a3, b0_lo, b1_lo);
        muse_fitq2_mma_m16n8k32_s8(ihi0, a0, a1, a2, a3, b0_hi, b1_hi);
      }
      {
        const uint32_t a0 = reinterpret_cast<const uint32_t*>(&sXq[m_off + 16 + gid][cb0])[tid4];
        const uint32_t a1 = reinterpret_cast<const uint32_t*>(&sXq[m_off + 24 + gid][cb0])[tid4];
        const uint32_t a2 = reinterpret_cast<const uint32_t*>(&sXq[m_off + 16 + gid][cb1])[tid4];
        const uint32_t a3 = reinterpret_cast<const uint32_t*>(&sXq[m_off + 24 + gid][cb1])[tid4];
        muse_fitq2_mma_m16n8k32_s8(ilo1, a0, a1, a2, a3, b0_lo, b1_lo);
        muse_fitq2_mma_m16n8k32_s8(ihi1, a0, a1, a2, a3, b0_hi, b1_hi);
      }
    }
    if constexpr (CODE_ID >= 0) {
      muse_fitq2_rescale_ksup_cuda<CODE_ID>(sXds, m_off, gid, ilo0, ihi0, c0);
      muse_fitq2_rescale_ksup_cuda<CODE_ID>(sXds, m_off + 16, gid, ilo1, ihi1, c1);
    } else if (cid == 3 || cid == 4) {
      muse_fitq2_rescale_ksup_cuda<3>(sXds, m_off, gid, ilo0, ihi0, c0);
      muse_fitq2_rescale_ksup_cuda<3>(sXds, m_off + 16, gid, ilo1, ihi1, c1);
    } else {
      muse_fitq2_rescale_ksup_cuda<2>(sXds, m_off, gid, ilo0, ihi0, c0);
      muse_fitq2_rescale_ksup_cuda<2>(sXds, m_off + 16, gid, ilo1, ihi1, c1);
    }
  };

  // Prologue: async prefetch ks_beg n_sub=0 weights into sW_raw[0].
  issue_w_half(0, false, ks_beg, has_row0);
  muse_fitq2_cp_async_commit();

#pragma unroll 1
  for (int32_t ks = ks_beg; ks < ks_end; ++ks) {
    const bool has_next = (ks + 1 < ks_end);

    // Issue sXq[128][8] + n_sub=1 weights into sW_raw[1] while waiting only for sW_raw[0] + sXq.
    int32_t mb_loop = m_base;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    // Prevent LICM from hoisting x_q8 / x_ds row-stride multiplies across the K-loop on Blackwell.
    asm volatile("" : "+r"(mb_loop));
#endif
    const int32_t c8 = tid & 7;
    const int32_t mr0 = tid >> 3;
    const int32_t gk = (ks << 7) + (c8 << 4);
#pragma unroll
    for (int32_t mi = 0; mi < 4; ++mi) {
      const int32_t mr = mr0 + (mi << 5);
      const bool valid = (mr < m_rem);
      const void* gptr = valid
          ? static_cast<const void*>(x_q8 + static_cast<size_t>(mb_loop + mr) * static_cast<size_t>(K_pad) + gk)
          : static_cast<const void*>(x_q8);
      muse_fitq2_cp_async_16_z(&sXq[mr][c8 ^ (mr & 7)], gptr, valid);
    }
    muse_fitq2_cp_async_commit();
    issue_w_half(1, true, ks, has_row1);
    muse_fitq2_cp_async_commit();

    if (tid < 128) {
      sXds[tid] = (tid < m_rem)
          ? x_ds[static_cast<size_t>(mb_loop + tid) * static_cast<size_t>(n_ksup) + ks]
          : make_float2(0.0f, 0.0f);
    }

    // Wait for sW_raw[0] and sXq (keep sW_raw[1] group in flight!).
    muse_fitq2_cp_async_wait<1>();
    __syncwarp();
    if (has_row0) decode_half_to_sW(0);
    __syncthreads();

    // Compute n_sub=0 (64 MMAs/warp reusing sW_dec across both m_grps).
    const int32_t m_wbase = m_grp << 6;
    if (has_row0) {
      compute_half_m(m_wbase + 0, acc0, acc1);
      compute_half_m(m_wbase + 32, acc2, acc3);
    }
    __syncthreads();

    // Wait for n_sub=1 weights in sW_raw[1], immediately prefetch ks+1 n_sub=0 into sW_raw[0].
    muse_fitq2_cp_async_wait<0>();
    __syncwarp();
    if (has_next) {
      issue_w_half(0, false, ks + 1, has_row0);
      muse_fitq2_cp_async_commit();
    }
    if (has_row1) decode_half_to_sW(1);
    __syncthreads();

    // Compute n_sub=1 reusing sXq and sXds.
    if (has_row1) {
      compute_half_m(m_wbase + 0, acc4, acc5);
      compute_half_m(m_wbase + 32, acc6, acc7);
    }
    if (has_next) {
      __syncthreads();
    }
  }
}

template <int FIXED_CODE>
__device__ __forceinline__ void muse_fitq2_wmma128_prefill_entry_cuda(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    float* __restrict__ y_out,
    int32_t M,
    int32_t N,
    int32_t K_pad,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t code_id,
    int32_t add_mode) noexcept {
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 128;
  const int32_t tiles_r = N >> 4;
  const int32_t num_wg_x = (tiles_r + 7) >> 3;
  if (static_cast<int32_t>(blockIdx.x) >= num_wg_x || m_base >= M) return;

  constexpr int32_t kWRawHalfStride =
      (FIXED_CODE == 0) ? 64 : (FIXED_CODE == 1) ? 80 : (FIXED_CODE == 2) ? 96 : 112;
  alignas(16) __shared__ uint4 sXq[128][8];
  alignas(16) __shared__ float2 sXds[128];
  alignas(16) __shared__ uint32_t sW_dec[8][4][16][4];
  alignas(16) __shared__ uint32_t sW_raw[2][8][kWRawHalfStride];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t m_grp = wave >> 2;  // 0 or 1
  const int32_t n_grp = wave & 3;   // 0..3
  const int32_t lane = tid & 31;
  const int32_t m_rem = min(128, M - m_base);
  const int32_t n_ksup = K_pad >> 7;
  const int32_t k_splits = static_cast<int32_t>(gridDim.z);
  const int32_t k_sid = static_cast<int32_t>(blockIdx.z);
  const int32_t ks_chunk = (n_ksup + k_splits - 1) / k_splits;
  const int32_t ks_beg = min(n_ksup, k_sid * ks_chunk);
  const int32_t ks_end = min(n_ksup, ks_beg + ks_chunk);
  const int32_t cid = (FIXED_CODE >= 0) ? FIXED_CODE : code_id;
  const uint32_t tw = muse_fitq2_tile_words(cid);
  const uint32_t row_stride_u32 = static_cast<uint32_t>(K_pad >> 4) * tw;
  const uint32_t stride4_u32 = row_stride_u32 << 2u;

  using kps::keel::gpu_compat::f32_vec8_t;
  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr0 = (wg_x << 3) + n_grp;
    const int32_t tr1 = tr0 + 4;
    const bool has_row0 = (tr0 < tiles_r);
    const bool has_row1 = (tr1 < tiles_r);
    const uint32_t row_flags = (has_row0 ? 1u : 0u) | (has_row1 ? 2u : 0u);
    const uint32_t* __restrict__ row_tiles0 =
        tiles + (has_row0 ? static_cast<size_t>(tr0) * static_cast<size_t>(row_stride_u32) : size_t{0});
    f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc4 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc5 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc6 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc7 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    muse_fitq2_wmma128_prefill_body_cuda<FIXED_CODE, kWRawHalfStride>(
        row_tiles0, stride4_u32, row_flags, cid, x_q8, x_ds, sXq, sXds, sW_dec, sW_raw,
        m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end,
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
    // Recompute epilogue pointers after the K-loop so they stay out of the inner live set.
    int32_t m_wbase = m_grp << 6;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    // Prevent nvcc/ptxas from hoisting epilogue row-offset 64-bit multiplies above the K-loop.
    asm volatile("" : "+r"(m_wbase));
#endif
    const int32_t m_rem_w = max(0, min(64, m_rem - m_wbase));
    if (m_rem_w > 0) {
      const bool apply_scale_now = (gridDim.z == 1u);
      float* __restrict__ y_slice = apply_scale_now
          ? y_out
          : (y_out + static_cast<size_t>(blockIdx.z) * static_cast<size_t>(M) * static_cast<size_t>(N));
      const int32_t eff_stride = apply_scale_now ? dst_stride : N;
      const int32_t eff_col_off = apply_scale_now ? dst_col_off : 0;
      const int32_t am = apply_scale_now ? add_mode : 0;
      auto store_subtile = [&](int32_t tr,
                               const f32_vec8_t& c0, const f32_vec8_t& c1,
                               const f32_vec8_t& c2, const f32_vec8_t& c3) __attribute__((always_inline)) {
        const int32_t n_base = tr << 4;
        muse_fitq2_store_tile_cuda(y_slice, s_eff, apply_scale_now, M, N, eff_stride, eff_col_off, m_base, m_wbase + 0, n_base, lane, am, c0);
        if (m_rem_w > 16) muse_fitq2_store_tile_cuda(y_slice, s_eff, apply_scale_now, M, N, eff_stride, eff_col_off, m_base, m_wbase + 16, n_base, lane, am, c1);
        if (m_rem_w > 32) muse_fitq2_store_tile_cuda(y_slice, s_eff, apply_scale_now, M, N, eff_stride, eff_col_off, m_base, m_wbase + 32, n_base, lane, am, c2);
        if (m_rem_w > 48) muse_fitq2_store_tile_cuda(y_slice, s_eff, apply_scale_now, M, N, eff_stride, eff_col_off, m_base, m_wbase + 48, n_base, lane, am, c3);
      };
      if (has_row0) store_subtile(tr0, acc0, acc1, acc2, acc3);
      if (has_row1) store_subtile(tr1, acc4, acc5, acc6, acc7);
    }
    if (wg_x + static_cast<int32_t>(gridDim.x) < num_wg_x) {
      __syncthreads();
    }
  }
}

#define ANNUL_DEFINE_FITQ2_WMMA128_CUDA(NAME, CODE_VAL) \
  extern "C" __global__ void __launch_bounds__(256, 2) NAME( \
      const uint32_t* __restrict__ tiles, const float* __restrict__ s_eff, \
      const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds, \
      float* __restrict__ y_out, int32_t M, int32_t N, int32_t K_pad, \
      int32_t dst_col_off, int32_t dst_stride, int32_t code_id, int32_t add_mode) { \
    muse_fitq2_wmma128_prefill_entry_cuda<CODE_VAL>(tiles, s_eff, x_q8, x_ds, y_out, M, N, K_pad, dst_col_off, dst_stride, code_id, add_mode); \
  }

ANNUL_DEFINE_FITQ2_WMMA128_CUDA(k_muse_fitq2_t3_wmma128_prefill, 2)
ANNUL_DEFINE_FITQ2_WMMA128_CUDA(k_muse_fitq2_t3p5_wmma128_prefill, 3)
ANNUL_DEFINE_FITQ2_WMMA128_CUDA(k_muse_fitq2_wmma128_prefill, -1)

#undef ANNUL_DEFINE_FITQ2_WMMA128_CUDA

// 4c-CUDA. Fused t3 MLP gate+up MMA + SiLU + mlp_down suh + FWHT-128 + FITQ2 quantize.
//          Shared epilogue helper writes one 16x16 fragment tile of SiLU(g)*u*sgn into sH[16][128].
__device__ __forceinline__ void muse_fitq2_swiglu_write_sH_cuda(
    float (*sH)[128],
    int32_t lcol_base,
    int32_t gcol_base,
    const float* __restrict__ s_eff_g,
    const float* __restrict__ s_eff_u,
    const uint8_t* __restrict__ suh_bits_dn,
    int32_t gid,
    int32_t tid4,
    const kps::keel::gpu_compat::f32_vec8_t& ag,
    const kps::keel::gpu_compat::f32_vec8_t& au) noexcept {
  const int32_t c0 = tid4 * 2;
  const int32_t c1 = c0 + 1;
  const int32_t c2 = c0 + 8;
  const int32_t c3 = c2 + 1;
  auto emit_pair = [&](int32_t c_loc, float gv0, float uv0, float gv1, float uv1) __attribute__((always_inline)) {
    const int32_t gc = gcol_base + c_loc;
    const float sg = s_eff_g[gc];
    const float su = s_eff_u[gc];
    const float sgn = (suh_bits_dn != nullptr) ? muse_exl3_sign_at(suh_bits_dn, gc) : 1.0f;
    const float g0 = sg * gv0;
    const float g1 = sg * gv1;
    sH[gid][lcol_base + c_loc]     = (g0 / (1.0f + expf(-g0))) * (su * uv0) * sgn;
    sH[gid + 8][lcol_base + c_loc] = (g1 / (1.0f + expf(-g1))) * (su * uv1) * sgn;
  };
  emit_pair(c0, ag[0], au[0], ag[2], au[2]);
  emit_pair(c1, ag[1], au[1], ag[3], au[3]);
  emit_pair(c2, ag[4], au[4], ag[6], au[6]);
  emit_pair(c3, ag[5], au[5], ag[7], au[7]);
}

// m16 (M_TILES=1) and m32 (M_TILES=2): 8 warps = 8 N-tiles (128 cols).
// Gate and up of 128 columns take turns, and while one is multiplied the two after it are on their way. With one ahead a
// group had too little under way, and the last groups, alone on their processors, took as long as a full card.
template <int M_TILES, int CODE_ID = 2>
__device__ __forceinline__ void muse_fitq2_mlp_gu_swiglu_prep_x_m16_32_cuda(
    const uint32_t* __restrict__ tiles_g,
    const float* __restrict__ s_eff_g,
    const uint32_t* __restrict__ tiles_u,
    const float* __restrict__ s_eff_u,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    const uint8_t* __restrict__ suh_bits_dn,
    int8_t* __restrict__ x_q8_dn,
    float2* __restrict__ x_ds_dn,
    int32_t M,
    int32_t H,
    int32_t K_pad) noexcept {
  static_assert(CODE_ID == 2 || CODE_ID == 3, "Supported FitQ2 MLP code IDs: 2 (t3), 3 (t3p5)");
  constexpr int32_t kMRows = M_TILES * 16;
  constexpr uint32_t kTW = (CODE_ID == 3) ? 28u : 24u;
  constexpr uint32_t kWRawWords = 8u * kTW;
  const int32_t blk = static_cast<int32_t>(blockIdx.x);
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kMRows;
  if (m_base >= M || (blk << 7) >= H) return;

  __shared__ union {
    struct {
      alignas(16) uint4 sXq[2][kMRows][kFitq2XRowCuda];
      alignas(16) float2 sXds[2][kMRows];
      alignas(16) uint32_t sW_raw[3][8][kWRawWords];
    } gemm;
    alignas(16) float sH[16][128];
  } smem;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t c8 = tid & 7;
  const int32_t mr0 = tid >> 3;  // 0..31 across 256 threads
  const int32_t m_rem = min(kMRows, M - m_base);
  const int32_t n_ksup = K_pad >> 7;
  const int32_t tr = (blk << 3) + wave;
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(kTW);
  const uint32_t* __restrict__ tp_g = tiles_g + static_cast<size_t>(tr) * row_stride_u32;
  const uint32_t* __restrict__ tp_u = tiles_u + static_cast<size_t>(tr) * row_stride_u32;

  auto fetch_x = [&](int32_t ks_idx) __attribute__((always_inline)) {
    const int32_t xstg = ks_idx & 1;
    const int32_t gk = (ks_idx << 7) + (c8 << 4);
    if (mr0 < kMRows) {
      const bool valid = (mr0 < m_rem);
      const void* gptr = valid
          ? static_cast<const void*>(x_q8 + static_cast<size_t>(m_base + mr0) * static_cast<size_t>(K_pad) + gk)
          : static_cast<const void*>(x_q8);
      muse_fitq2_cp_async_16_z(&smem.gemm.sXq[xstg][mr0][c8], gptr, valid);
    }
    if (tid < kMRows) {
      const bool valid = (tid < m_rem);
      const float2* sptr = valid ? (x_ds + static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_ksup) + ks_idx) : x_ds;
      muse_fitq2_cp_async_8_z(&smem.gemm.sXds[xstg][tid], sptr, valid);
    }
  };
  // One commit a step also where nothing follows, so a wait for all but the last always means the step at hand.
  auto fetch_w = [&](int32_t buf, bool in, const uint32_t* __restrict__ wp) __attribute__((always_inline)) {
    if (in) muse_fitq2_cp_async_w_ksup_cuda<CODE_ID>(smem.gemm.sW_raw[buf][wave], wp, lane);
    muse_fitq2_cp_async_commit();
  };

  using kps::keel::gpu_compat::f32_vec8_t;
  f32_vec8_t accG0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accG1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accU0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accU1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t dummy2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t dummy3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  constexpr size_t kKsupWords = static_cast<size_t>(8) * kTW;
  if (n_ksup > 0) {
    fetch_x(0);
    fetch_w(0, true, tp_g);
    fetch_w(1, true, tp_u);
  }

  int32_t buf = 0;  // where the matrix at hand lies; the two after it in the next two
  const auto after = [](int32_t b) __attribute__((always_inline)) { return (b == 2) ? 0 : (b + 1); };
#pragma unroll 1
  for (int32_t ks = 0; ks < n_ksup; ++ks) {
    const int32_t xcur = ks & 1;
    const bool has_next = (ks + 1 < n_ksup);
    tp_g += kKsupWords;
    tp_u += kKsupWords;

    muse_fitq2_cp_async_wait<1>();
    __syncthreads();  // this step's rows are in for all, and nobody still reads those of the step before
    if (has_next) fetch_x(ks + 1);
    const int32_t bu = after(buf), bn = after(bu);
    fetch_w(bn, has_next, tp_g);
    muse_fitq2_wmma_ksup_compute_cuda<CODE_ID, M_TILES>(
        smem.gemm.sXq[xcur], smem.gemm.sXds[xcur], smem.gemm.sW_raw[buf][wave],
        m_rem, gid, tid4, accG0, accG1, dummy2, dummy3);

    muse_fitq2_cp_async_wait<1>();
    __syncwarp();  // weights belong to one warp alone
    fetch_w(buf, has_next, tp_u);
    muse_fitq2_wmma_ksup_compute_cuda<CODE_ID, M_TILES>(
        smem.gemm.sXq[xcur], smem.gemm.sXds[xcur], smem.gemm.sW_raw[bu][wave],
        m_rem, gid, tid4, accU0, accU1, dummy2, dummy3);
    buf = bn;
  }

  __syncthreads();
  const int32_t n_hblk = H >> 7;
  auto emit_swiglu_tile = [&](int32_t mt, const f32_vec8_t& ag, const f32_vec8_t& au, bool need_post_sync)
      __attribute__((always_inline)) {
    const int32_t m_tile_base = m_base + (mt << 4);
    if (m_tile_base >= M) return;
    muse_fitq2_swiglu_write_sH_cuda(
        smem.sH, wave << 4, (blk << 7) + (wave << 4),
        s_eff_g, s_eff_u, suh_bits_dn, gid, tid4, ag, au);
    __syncthreads();
#pragma unroll 1
    for (int32_t pass = 0; pass < 2; ++pass) {
      const int32_t r = wave + (pass << 3);
      const int32_t gm = m_tile_base + r;
      if (gm < M) {
        float4 v = *reinterpret_cast<const float4*>(&smem.sH[r][lane << 2]);
        if (suh_bits_dn != nullptr) muse_exl3_fwht128_wave32(v, lane);
        muse_fitq2_quant_store_wave32(v, x_q8_dn, x_ds_dn, gm, blk, H, n_hblk, lane);
      }
    }
    if (need_post_sync) __syncthreads();
  };

  emit_swiglu_tile(0, accG0, accU0, M_TILES > 1);
  if constexpr (M_TILES >= 2) emit_swiglu_tile(1, accG1, accU1, false);
}

// m64: 2 m_grp x 4 n_grp (64x128), sharing decoded sW_dec[8][4][16][4] across m_grp=0,1
//      and sXq[64][8] across n_grp=0..3 with pipelined cp.async sW_raw[2][8][4*kTW] (22.5-23.5 KiB SMEM).
template <int CODE_ID = 2>
__device__ __forceinline__ void muse_fitq2_mlp_gu_swiglu_prep_x_m64_cuda(
    const uint32_t* __restrict__ tiles_g,
    const float* __restrict__ s_eff_g,
    const uint32_t* __restrict__ tiles_u,
    const float* __restrict__ s_eff_u,
    const int8_t* __restrict__ x_q8,
    const float2* __restrict__ x_ds,
    const uint8_t* __restrict__ suh_bits_dn,
    int8_t* __restrict__ x_q8_dn,
    float2* __restrict__ x_ds_dn,
    int32_t M,
    int32_t H,
    int32_t K_pad) noexcept {
  static_assert(CODE_ID == 2 || CODE_ID == 3, "Supported FitQ2 MLP code IDs: 2 (t3), 3 (t3p5)");
  constexpr uint32_t kTW = (CODE_ID == 3) ? 28u : 24u;
  constexpr uint32_t kWRawHalfWords = 4u * kTW;
  const int32_t blk = static_cast<int32_t>(blockIdx.x);
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 64;
  if (m_base >= M || (blk << 7) >= H) return;

  __shared__ union {
    struct {
      alignas(16) uint4 sXq[64][8];
      alignas(16) float2 sXds[64];
      alignas(16) uint32_t sW_dec[8][4][16][4];
      alignas(16) uint32_t sW_raw[2][8][kWRawHalfWords];
    } gemm;
    alignas(16) float sH[16][128];
  } smem;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t m_grp = wave >> 2;     // 0 (rows 0..31) or 1 (rows 32..63)
  const int32_t n_grp = wave & 3;      // 0..3
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t c8 = tid & 7;
  const int32_t mr0 = tid >> 3;        // 0..31 across 256 threads
  const int32_t m_rem = min(64, M - m_base);
  const int32_t m_wbase = m_grp << 5;  // 0 or 32
  const int32_t s_base = m_grp << 2;   // 0 (S=0..3) or 4 (S=4..7)
  const bool lane_in_v4 = (lane < static_cast<int32_t>(kTW));
  const int32_t n_ksup = K_pad >> 7;
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(kTW);
  const int32_t tr0 = (blk << 3) + n_grp;
  const int32_t tr1 = tr0 + 4;
  const uint32_t* __restrict__ tpg0 = tiles_g + static_cast<size_t>(tr0) * row_stride_u32 + static_cast<size_t>(s_base) * kTW;
  const uint32_t* __restrict__ tpu0 = tiles_u + static_cast<size_t>(tr0) * row_stride_u32 + static_cast<size_t>(s_base) * kTW;
  const uint32_t* __restrict__ tpg1 = tiles_g + static_cast<size_t>(tr1) * row_stride_u32 + static_cast<size_t>(s_base) * kTW;
  const uint32_t* __restrict__ tpu1 = tiles_u + static_cast<size_t>(tr1) * row_stride_u32 + static_cast<size_t>(s_base) * kTW;

  const Fitq2StepParamCuda p_lo =
      muse_fitq2_step_params_cuda<CODE_ID>(static_cast<uint32_t>(gid), static_cast<uint32_t>(tid4));
  const Fitq2StepParamCuda p_hi =
      muse_fitq2_step_params_cuda<CODE_ID>(static_cast<uint32_t>(gid + 8), static_cast<uint32_t>(tid4));
  const uint32_t kt = muse_fitq2_phase_k_cuda<CODE_ID>(static_cast<uint32_t>(tid4));
  const uint32_t fsh = static_cast<uint32_t>(tid4) << 1u;

  auto issue_w = [&](int32_t buf, const uint32_t* __restrict__ src) __attribute__((always_inline)) {
    if (lane_in_v4) {
      muse_fitq2_cp_async_16(smem.gemm.sW_raw[buf][wave] + (lane << 2), src + (lane << 2));
    }
  };

  auto decode_half = [&](int32_t buf) __attribute__((always_inline)) {
    const uint32_t* __restrict__ wr = smem.gemm.sW_raw[buf][wave];
#pragma unroll
    for (int32_t sl = 0; sl < 4; ++sl) {
      const uint32_t* tw = wr + static_cast<size_t>(sl) * kTW;
      smem.gemm.sW_dec[s_base + sl][n_grp][gid][tid4] =
          muse_fitq2_decode_step_smem_cuda<CODE_ID>(tw, static_cast<uint32_t>(gid), p_lo, kt, fsh);
      smem.gemm.sW_dec[s_base + sl][n_grp][gid + 8][tid4] =
          muse_fitq2_decode_step_smem_cuda<CODE_ID>(tw, static_cast<uint32_t>(gid + 8), p_hi, kt, fsh);
    }
  };

  auto compute_m32 = [&](kps::keel::gpu_compat::f32_vec8_t& c0,
                         kps::keel::gpu_compat::f32_vec8_t& c1) __attribute__((always_inline)) {
    int32_t ilo0[4] = {0, 0, 0, 0}, ihi0[4] = {0, 0, 0, 0};
    int32_t ilo1[4] = {0, 0, 0, 0}, ihi1[4] = {0, 0, 0, 0};
#pragma unroll 1
    for (int32_t c = 0; c < 4; ++c) {
      const uint32_t b0_lo = smem.gemm.sW_dec[2 * c][n_grp][gid][tid4];
      const uint32_t b1_lo = smem.gemm.sW_dec[2 * c + 1][n_grp][gid][tid4];
      const uint32_t b0_hi = smem.gemm.sW_dec[2 * c][n_grp][gid + 8][tid4];
      const uint32_t b1_hi = smem.gemm.sW_dec[2 * c + 1][n_grp][gid + 8][tid4];
      const int32_t cb0 = (2 * c) ^ gid;
      const int32_t cb1 = (2 * c + 1) ^ gid;
      {
        const uint32_t a0 = reinterpret_cast<const uint32_t*>(&smem.gemm.sXq[m_wbase + gid][cb0])[tid4];
        const uint32_t a1 = reinterpret_cast<const uint32_t*>(&smem.gemm.sXq[m_wbase + 8 + gid][cb0])[tid4];
        const uint32_t a2 = reinterpret_cast<const uint32_t*>(&smem.gemm.sXq[m_wbase + gid][cb1])[tid4];
        const uint32_t a3 = reinterpret_cast<const uint32_t*>(&smem.gemm.sXq[m_wbase + 8 + gid][cb1])[tid4];
        muse_fitq2_mma_m16n8k32_s8(ilo0, a0, a1, a2, a3, b0_lo, b1_lo);
        muse_fitq2_mma_m16n8k32_s8(ihi0, a0, a1, a2, a3, b0_hi, b1_hi);
      }
      {
        const uint32_t a0 = reinterpret_cast<const uint32_t*>(&smem.gemm.sXq[m_wbase + 16 + gid][cb0])[tid4];
        const uint32_t a1 = reinterpret_cast<const uint32_t*>(&smem.gemm.sXq[m_wbase + 24 + gid][cb0])[tid4];
        const uint32_t a2 = reinterpret_cast<const uint32_t*>(&smem.gemm.sXq[m_wbase + 16 + gid][cb1])[tid4];
        const uint32_t a3 = reinterpret_cast<const uint32_t*>(&smem.gemm.sXq[m_wbase + 24 + gid][cb1])[tid4];
        muse_fitq2_mma_m16n8k32_s8(ilo1, a0, a1, a2, a3, b0_lo, b1_lo);
        muse_fitq2_mma_m16n8k32_s8(ihi1, a0, a1, a2, a3, b0_hi, b1_hi);
      }
    }
    muse_fitq2_rescale_ksup_cuda<CODE_ID>(smem.gemm.sXds, m_wbase + 0, gid, ilo0, ihi0, c0);
    muse_fitq2_rescale_ksup_cuda<CODE_ID>(smem.gemm.sXds, m_wbase + 16, gid, ilo1, ihi1, c1);
  };

  using kps::keel::gpu_compat::f32_vec8_t;
  f32_vec8_t accG0_n0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accG1_n0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accU0_n0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accU1_n0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accG0_n1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accG1_n1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accU0_n1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accU1_n1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if (n_ksup > 0) {
    issue_w(0, tpg0);
    muse_fitq2_cp_async_commit();
  }

#pragma unroll 1
  for (int32_t ks = 0; ks < n_ksup; ++ks) {
    const bool has_next = (ks + 1 < n_ksup);
    const int32_t gk = (ks << 7) + (c8 << 4);
#pragma unroll
    for (int32_t mi = 0; mi < 2; ++mi) {
      const int32_t mr = mr0 + (mi << 5);
      const bool valid = (mr < m_rem);
      const void* gptr = valid
          ? static_cast<const void*>(x_q8 + static_cast<size_t>(m_base + mr) * static_cast<size_t>(K_pad) + gk)
          : static_cast<const void*>(x_q8);
      muse_fitq2_cp_async_16_z(&smem.gemm.sXq[mr][c8 ^ (mr & 7)], gptr, valid);
    }
    muse_fitq2_cp_async_commit();
    issue_w(1, tpu0);
    muse_fitq2_cp_async_commit();
    if (tid < 64) {
      smem.gemm.sXds[tid] = (tid < m_rem)
          ? x_ds[static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_ksup) + ks]
          : make_float2(0.0f, 0.0f);
    }

    // 1. gate_n0
    muse_fitq2_cp_async_wait<1>();
    __syncwarp();
    decode_half(0);
    __syncthreads();
    compute_m32(accG0_n0, accG1_n0);
    __syncthreads();

    // 2. up_n0 (prefetch gate_n1 into buf 0)
    muse_fitq2_cp_async_wait<0>();
    __syncwarp();
    issue_w(0, tpg1);
    muse_fitq2_cp_async_commit();
    decode_half(1);
    __syncthreads();
    compute_m32(accU0_n0, accU1_n0);
    __syncthreads();

    // 3. gate_n1 (prefetch up_n1 into buf 1)
    muse_fitq2_cp_async_wait<0>();
    __syncwarp();
    issue_w(1, tpu1);
    muse_fitq2_cp_async_commit();
    decode_half(0);
    __syncthreads();
    compute_m32(accG0_n1, accG1_n1);
    __syncthreads();

    // 4. up_n1 (prefetch ks+1 gate_n0 into buf 0)
    muse_fitq2_cp_async_wait<0>();
    __syncwarp();
    if (has_next) {
      tpg0 += static_cast<size_t>(8) * kTW;
      tpu0 += static_cast<size_t>(8) * kTW;
      tpg1 += static_cast<size_t>(8) * kTW;
      tpu1 += static_cast<size_t>(8) * kTW;
      issue_w(0, tpg0);
      muse_fitq2_cp_async_commit();
    }
    decode_half(1);
    __syncthreads();
    compute_m32(accU0_n1, accU1_n1);
    if (has_next) __syncthreads();
  }

  __syncthreads();
  int32_t m_ep = m_base;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile("" : "+r"(m_ep));
#endif
  const int32_t n_hblk = H >> 7;
  auto emit_m16_group = [&](int32_t mt, int32_t owner_mgrp,
                            const f32_vec8_t& ag0, const f32_vec8_t& au0,
                            const f32_vec8_t& ag1, const f32_vec8_t& au1,
                            bool need_post_sync) __attribute__((always_inline)) {
    const int32_t m_tile_base = m_ep + (mt << 4);
    if (m_tile_base >= M) return;
    if (m_grp == owner_mgrp) {
      muse_fitq2_swiglu_write_sH_cuda(
          smem.sH, n_grp << 4, (blk << 7) + (n_grp << 4),
          s_eff_g, s_eff_u, suh_bits_dn, gid, tid4, ag0, au0);
      muse_fitq2_swiglu_write_sH_cuda(
          smem.sH, (n_grp + 4) << 4, (blk << 7) + ((n_grp + 4) << 4),
          s_eff_g, s_eff_u, suh_bits_dn, gid, tid4, ag1, au1);
    }
    __syncthreads();
#pragma unroll 1
    for (int32_t pass = 0; pass < 2; ++pass) {
      const int32_t r = wave + (pass << 3);
      const int32_t gm = m_tile_base + r;
      if (gm < M) {
        float4 v = *reinterpret_cast<const float4*>(&smem.sH[r][lane << 2]);
        if (suh_bits_dn != nullptr) muse_exl3_fwht128_wave32(v, lane);
        muse_fitq2_quant_store_wave32(v, x_q8_dn, x_ds_dn, gm, blk, H, n_hblk, lane);
      }
    }
    if (need_post_sync) __syncthreads();
  };

  emit_m16_group(0, 0, accG0_n0, accU0_n0, accG0_n1, accU0_n1, true);
  emit_m16_group(1, 0, accG1_n0, accU1_n0, accG1_n1, accU1_n1, true);
  emit_m16_group(2, 1, accG0_n0, accU0_n0, accG0_n1, accU0_n1, true);
  emit_m16_group(3, 1, accG1_n0, accU1_n0, accG1_n1, accU1_n1, false);
}

#define ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_Q8_CUDA(NAME, IMPL)                                \
  extern "C" __global__ void __launch_bounds__(256, 2) NAME(                                       \
      const uint32_t* __restrict__ tiles_g, const float* __restrict__ s_eff_g,                     \
      const uint32_t* __restrict__ tiles_u, const float* __restrict__ s_eff_u,                     \
      const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,                            \
      const uint8_t* __restrict__ suh_bits_dn,                                                     \
      int8_t* __restrict__ x_q8_dn, float2* __restrict__ x_ds_dn,                                  \
      int32_t M, int32_t H, int32_t K_pad) {                                                       \
    IMPL(tiles_g, s_eff_g, tiles_u, s_eff_u, x_q8, x_ds, suh_bits_dn, x_q8_dn, x_ds_dn, M, H, K_pad); \
  }

ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_Q8_CUDA(
    k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m16, (muse_fitq2_mlp_gu_swiglu_prep_x_m16_32_cuda<1, 2>))
ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_Q8_CUDA(
    k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x_m16, (muse_fitq2_mlp_gu_swiglu_prep_x_m16_32_cuda<1, 3>))
ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_Q8_CUDA(
    k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m32, (muse_fitq2_mlp_gu_swiglu_prep_x_m16_32_cuda<2, 2>))
ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_Q8_CUDA(
    k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x_m32, (muse_fitq2_mlp_gu_swiglu_prep_x_m16_32_cuda<2, 3>))
ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_Q8_CUDA(
    k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m64, (muse_fitq2_mlp_gu_swiglu_prep_x_m64_cuda<2>))
ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_Q8_CUDA(
    k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x_m64, (muse_fitq2_mlp_gu_swiglu_prep_x_m64_cuda<3>))

#undef ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_Q8_CUDA

// 4d-CUDA. Native Zero-Upscale FITQ2 IU4 Prefill & Fused MLP (sm_80+/sm_86+ mma.m16n8k64.s4.u4).
//          Direct in-register 4-bit projection from packed FITQ2 tiles (zero DRAM shadow/repack),
//          composing shared k_muse_fitq2_prep_x_s4 and muse_fitq2_quant_store_s4_wave32 above,
//          0-way bank-conflict sXq[M][4] swizzle (col ^ ((mr>>1)&3)) and sW_dec[4][4][16][4].
__device__ __forceinline__ void muse_fitq2_mma_m16n8k64_s4u4(
    int32_t d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) noexcept {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t muse_fitq2_pack_u4x8_syav_cuda(
    uint32_t u0, uint32_t u1) noexcept {
  uint32_t a = (u0 >> 4u) & 0x0F0F0F0Fu;
  a |= (a >> 4u);
  uint32_t b = (u1 >> 4u) & 0x0F0F0F0Fu;
  b |= (b >> 4u);
  return __byte_perm(a, b, 0x6420u);
}

__device__ __forceinline__ uint32_t muse_fitq2_pack_u4x8_t3p5_cuda(
    uint32_t u0, uint32_t u1) noexcept {
  const uint32_t lo0 = ((u0 & 0x00FF00FFu) * 86u) >> 8u;
  const uint32_t hi0 = (((u0 >> 8u) & 0x00FF00FFu) * 86u) >> 4u;
  const uint32_t a = (lo0 & 0x000F000Fu) | (hi0 & 0x00F000F0u);
  const uint32_t lo1 = ((u1 & 0x00FF00FFu) * 86u) >> 8u;
  const uint32_t hi1 = (((u1 >> 8u) & 0x00FF00FFu) * 86u) >> 4u;
  const uint32_t b = (lo1 & 0x000F000Fu) | (hi1 & 0x00F000F0u);
  return __byte_perm(a, b, 0x6420u);
}

__device__ __forceinline__ uint32_t muse_fitq2_pack_u4x8_t1p5_cuda(
    uint32_t u0, uint32_t u1) noexcept {
  uint32_t a = (u0 >> 1u) & 0x0F0F0F0Fu;
  a |= (a >> 4u);
  uint32_t b = (u1 >> 1u) & 0x0F0F0F0Fu;
  b |= (b >> 4u);
  return __byte_perm(a, b, 0x6420u);
}

// Decode two consecutive FITQ2 phases (p0, p1) of row r into 8 sequential unsigned u4 nibbles.
template <int CODE_ID>
__device__ __forceinline__ uint32_t muse_fitq2_decode_pair_u4_smem_cuda(
    const uint32_t* __restrict__ tw,
    uint32_t r,
    const Fitq2StepParamCuda& sp0,
    const Fitq2StepParamCuda& sp1,
    uint32_t kt0,
    uint32_t kt1,
    uint32_t fsh0,
    uint32_t fsh1) noexcept {
  if constexpr (CODE_ID == 3) {
    const uint32_t fw = tw[12u + r];
    const uint32_t st0 = __funnelshift_l(tw[sp0.w1], tw[sp0.w0], sp0.bo);
    const uint32_t A0 = (st0 >> 8u) * kt0;
    const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4u) & 0x0F0F0F0Fu);
    const uint32_t f0 = (fw >> fsh0) & 0x03030303u;
    const uint32_t u0 = c0 + (f0 << 2u);
    const uint32_t st1 = __funnelshift_l(tw[sp1.w1], tw[sp1.w0], sp1.bo);
    const uint32_t A1 = (st1 >> 8u) * kt1;
    const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4u) & 0x0F0F0F0Fu);
    const uint32_t f1 = (fw >> fsh1) & 0x03030303u;
    const uint32_t u1 = c1 + (f1 << 2u);
    return muse_fitq2_pack_u4x8_t3p5_cuda(u0, u1);
  } else if constexpr (CODE_ID == 4) {
    (void)r;
    (void)fsh0;
    (void)fsh1;
    const uint32_t st0 = __funnelshift_l(tw[sp0.w1], tw[sp0.w0], sp0.bo);
    const uint32_t A0 = (st0 >> 8u) * kt0;
    const uint32_t c0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4u) & 0x0F0F0F0Fu);
    const uint32_t st1 = __funnelshift_l(tw[sp1.w1], tw[sp1.w0], sp1.bo);
    const uint32_t A1 = (st1 >> 8u) * kt1;
    const uint32_t c1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4u) & 0x0F0F0F0Fu);
    return muse_fitq2_pack_u4x8_t1p5_cuda(c0, c1);
  } else {
    (void)r;
    (void)fsh0;
    (void)fsh1;
    const uint32_t st0 = __funnelshift_l(tw[sp0.w1], tw[sp0.w0], sp0.bo);
    const uint32_t r0 = st0 * kt0;
    const uint32_t t0 = r0 & 0x87878787u;
    const uint32_t u0 = ((t0 << 4u) | t0) + r0;
    const uint32_t st1 = __funnelshift_l(tw[sp1.w1], tw[sp1.w0], sp1.bo);
    const uint32_t r1 = st1 * kt1;
    const uint32_t t1 = r1 & 0x87878787u;
    const uint32_t u1 = ((t1 << 4u) | t1) + r1;
    return muse_fitq2_pack_u4x8_syav_cuda(u0, u1);
  }
}

__device__ __forceinline__ uint32_t muse_fitq2_decode_pair_u4_smem_dyn_cuda(
    int32_t code_id,
    const uint32_t* __restrict__ tw,
    uint32_t r,
    const Fitq2StepParamCuda& sp0,
    const Fitq2StepParamCuda& sp1,
    uint32_t kt0,
    uint32_t kt1,
    uint32_t fsh0,
    uint32_t fsh1) noexcept {
  if (code_id == 3) {
    return muse_fitq2_decode_pair_u4_smem_cuda<3>(tw, r, sp0, sp1, kt0, kt1, fsh0, fsh1);
  }
  if (code_id == 4) {
    return muse_fitq2_decode_pair_u4_smem_cuda<4>(tw, r, sp0, sp1, kt0, kt1, fsh0, fsh1);
  }
  return muse_fitq2_decode_pair_u4_smem_cuda<2>(tw, r, sp0, sp1, kt0, kt1, fsh0, fsh1);
}

template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_rescale_ksup_iu4_cuda(
    const float2* __restrict__ sXds,
    int32_t m_off,
    int32_t gid,
    const int32_t ilo[4],
    const int32_t ihi[4],
    kps::keel::gpu_compat::f32_vec8_t& acc) noexcept {
  constexpr float kStep = (CODE_ID == 3) ? 3.0f : (CODE_ID == 4) ? 2.0f : 16.0f;
  constexpr float kBias = (CODE_ID == 3) ? -20.0f : (CODE_ID == 4) ? -14.5f : (7.5f - kps::keel::muse_fitq2::kSyAvCentre);
  const float2 ds0 = sXds[m_off + gid];
  const float2 ds1 = sXds[m_off + gid + 8];
  const float s0 = kStep * ds0.x;
  const float s1 = kStep * ds1.x;
  acc[0] = fmaf(s0, static_cast<float>(ilo[0]), fmaf(kBias, ds0.y, acc[0]));
  acc[1] = fmaf(s0, static_cast<float>(ilo[1]), fmaf(kBias, ds0.y, acc[1]));
  acc[2] = fmaf(s1, static_cast<float>(ilo[2]), fmaf(kBias, ds1.y, acc[2]));
  acc[3] = fmaf(s1, static_cast<float>(ilo[3]), fmaf(kBias, ds1.y, acc[3]));
  acc[4] = fmaf(s0, static_cast<float>(ihi[0]), fmaf(kBias, ds0.y, acc[4]));
  acc[5] = fmaf(s0, static_cast<float>(ihi[1]), fmaf(kBias, ds0.y, acc[5]));
  acc[6] = fmaf(s1, static_cast<float>(ihi[2]), fmaf(kBias, ds1.y, acc[6]));
  acc[7] = fmaf(s1, static_cast<float>(ihi[3]), fmaf(kBias, ds1.y, acc[7]));
}

template <int CODE_ID>
__device__ __forceinline__ void muse_fitq2_compute_m32_iu4_cuda(
    const uint4 (*sXq)[4],
    const float2* __restrict__ sXds,
    const uint32_t (*sW_dec)[4][16][4],
    int32_t dyn_cid,
    int32_t m_off,
    int32_t n_grp,
    int32_t gid,
    int32_t tid4,
    kps::keel::gpu_compat::f32_vec8_t& c0,
    kps::keel::gpu_compat::f32_vec8_t& c1) noexcept {
  int32_t ilo0[4] = {0, 0, 0, 0}, ihi0[4] = {0, 0, 0, 0};
  int32_t ilo1[4] = {0, 0, 0, 0}, ihi1[4] = {0, 0, 0, 0};
  // One matrix load brings the four pieces a tensor step wants. Word by word it was three loads a step where a processor
  // takes 16 addresses a clock, more than the multiplying itself.
  const int32_t l = gid * 4 + tid4, r16 = l & 15, half = l >> 4;
#pragma unroll
  for (int32_t c = 0; c < 2; ++c) {
    uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
    muse_cuda_ldmatrix_x4_b16(b0_lo, b1_lo, b0_hi, b1_hi, &sW_dec[2 * c + ((l >> 3) & 1)][n_grp][(l & 7) + half * 8][0]);
    const auto rows = [&](int32_t at, int32_t (&lo)[4], int32_t (&hi)[4]) __attribute__((always_inline)) {
      uint32_t a0, a1, a2, a3;
      muse_cuda_ldmatrix_x4_b16(a0, a1, a2, a3, &sXq[at + r16][(2 * c + half) ^ ((r16 >> 1) & 3)]);
      muse_fitq2_mma_m16n8k64_s4u4(lo, a0, a1, a2, a3, b0_lo, b1_lo);
      muse_fitq2_mma_m16n8k64_s4u4(hi, a0, a1, a2, a3, b0_hi, b1_hi);
    };
    rows(m_off, ilo0, ihi0);
    rows(m_off + 16, ilo1, ihi1);
  }
  if constexpr (CODE_ID >= 0) {
    muse_fitq2_rescale_ksup_iu4_cuda<CODE_ID>(sXds, m_off, gid, ilo0, ihi0, c0);
    muse_fitq2_rescale_ksup_iu4_cuda<CODE_ID>(sXds, m_off + 16, gid, ilo1, ihi1, c1);
  } else if (dyn_cid == 3) {
    muse_fitq2_rescale_ksup_iu4_cuda<3>(sXds, m_off, gid, ilo0, ihi0, c0);
    muse_fitq2_rescale_ksup_iu4_cuda<3>(sXds, m_off + 16, gid, ilo1, ihi1, c1);
  } else if (dyn_cid == 4) {
    muse_fitq2_rescale_ksup_iu4_cuda<4>(sXds, m_off, gid, ilo0, ihi0, c0);
    muse_fitq2_rescale_ksup_iu4_cuda<4>(sXds, m_off + 16, gid, ilo1, ihi1, c1);
  } else {
    muse_fitq2_rescale_ksup_iu4_cuda<2>(sXds, m_off, gid, ilo0, ihi0, c0);
    muse_fitq2_rescale_ksup_iu4_cuda<2>(sXds, m_off + 16, gid, ilo1, ihi1, c1);
  }
}

template <int CODE_ID, int WRAW_HALF_STRIDE>
__device__ __forceinline__ void muse_fitq2_wmma128_iu4_body_cuda(
    const uint32_t* __restrict__ row_tiles0,
    uint32_t stride4_u32,
    uint32_t row_flags,
    int32_t dyn_cid,
    const uint8_t* __restrict__ x_q4,
    const float2* __restrict__ x_ds,
    uint4 (*sXq)[4],
    float2* __restrict__ sXds,
    uint32_t (*sW_dec)[4][16][4],
    uint32_t (*sW_raw)[8][WRAW_HALF_STRIDE],
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3,
    kps::keel::gpu_compat::f32_vec8_t& acc4,
    kps::keel::gpu_compat::f32_vec8_t& acc5,
    kps::keel::gpu_compat::f32_vec8_t& acc6,
    kps::keel::gpu_compat::f32_vec8_t& acc7) noexcept {
  if (ks_beg >= ks_end) return;
  const int32_t cid = (CODE_ID >= 0) ? CODE_ID : dyn_cid;
  const uint32_t kTW = (CODE_ID >= 0)
      ? ((CODE_ID == 0) ? 16u : (CODE_ID == 1) ? 20u : (CODE_ID == 2) ? 24u : (CODE_ID == 3) ? 28u : 12u)
      : muse_fitq2_tile_words(cid);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t m_grp = wave >> 2;
  const int32_t n_grp = wave & 3;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t s_base = m_grp << 2;
  const int32_t sp_base = m_grp << 1;
  const bool has_row0 = (row_flags & 1u) != 0u;
  const bool has_row1 = (row_flags & 2u) != 0u;

  auto issue_w_half = [&](int32_t buf, bool is_r1, int32_t ks_idx, bool valid) __attribute__((always_inline)) {
    if (valid && static_cast<uint32_t>(lane) < kTW) {
      const uint32_t* base = row_tiles0;
      if (is_r1) {
        uint32_t s4 = stride4_u32;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
        // Prevent LICM from keeping a second 64-bit row_tiles1 pointer live across the K-loop on Blackwell.
        asm volatile("" : "+r"(s4));
#endif
        base = row_tiles0 + s4;
      }
      const uint32_t* src = base + static_cast<size_t>(ks_idx * 8 + s_base) * kTW;
      muse_fitq2_cp_async_16(sW_raw[buf][wave] + (lane << 2), src + (lane << 2));
    }
  };

  auto get_params = [&](uint32_t r, uint32_t p) __attribute__((always_inline)) -> Fitq2StepParamCuda {
    if constexpr (CODE_ID >= 0) {
      return muse_fitq2_step_params_cuda<CODE_ID>(r, p);
    } else {
      if (cid == 0) return muse_fitq2_step_params_cuda<0>(r, p);
      if (cid == 1) return muse_fitq2_step_params_cuda<1>(r, p);
      if (cid == 2) return muse_fitq2_step_params_cuda<2>(r, p);
      return muse_fitq2_step_params_cuda<3>(r, p);
    }
  };
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 1200)
  const uint32_t p0_idx = static_cast<uint32_t>((tid4 & 1) << 1);
  const uint32_t p1_idx = p0_idx | 1u;
  const Fitq2StepParamCuda p0_lo = get_params(static_cast<uint32_t>(gid), p0_idx);
  const Fitq2StepParamCuda p0_hi = get_params(static_cast<uint32_t>(gid + 8), p0_idx);
  const Fitq2StepParamCuda p1_lo = get_params(static_cast<uint32_t>(gid), p1_idx);
  const Fitq2StepParamCuda p1_hi = get_params(static_cast<uint32_t>(gid + 8), p1_idx);
  const uint32_t packed_p0 =
      p0_lo.w0 | (p0_lo.w1 << 5u) | (p0_lo.bo << 10u) |
      (p0_hi.w0 << 15u) | (p0_hi.w1 << 20u) | (p0_hi.bo << 25u);
  const uint32_t packed_p1 =
      p1_lo.w0 | (p1_lo.w1 << 5u) | (p1_lo.bo << 10u) |
      (p1_hi.w0 << 15u) | (p1_hi.w1 << 20u) | (p1_hi.bo << 25u);
#endif

  auto decode_half_to_sW = [&](int32_t buf) __attribute__((always_inline)) {
    const uint32_t* __restrict__ wr = sW_raw[buf][wave];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    // Recompute bit-window params inside decode on Blackwell so 0 param regs stay live across compute_m32_iu4.
    uint32_t lgid = static_cast<uint32_t>(gid);
    uint32_t lp0 = static_cast<uint32_t>((tid4 & 1) << 1);
    asm volatile("" : "+r"(lgid), "+r"(lp0));
    const uint32_t lp1 = lp0 | 1u;
    const uint32_t kt0 = (CODE_ID >= 0)
        ? muse_fitq2_phase_k_cuda<(CODE_ID >= 0 ? CODE_ID : 2)>(lp0)
        : ((cid == 3 || cid == 4) ? muse_fitq2_phase_k_cuda<3>(lp0) : muse_fitq2_phase_k_cuda<2>(lp0));
    const uint32_t kt1 = (CODE_ID >= 0)
        ? muse_fitq2_phase_k_cuda<(CODE_ID >= 0 ? CODE_ID : 2)>(lp1)
        : ((cid == 3 || cid == 4) ? muse_fitq2_phase_k_cuda<3>(lp1) : muse_fitq2_phase_k_cuda<2>(lp1));
    const uint32_t fsh0 = lp0 << 1u;
    const uint32_t fsh1 = fsh0 + 2u;
    const int32_t sl_odd = tid4 >> 1;
#pragma unroll 1
    for (int32_t sp_loc = 0; sp_loc < 2; ++sp_loc) {
      const uint32_t* tw = wr + static_cast<size_t>((sp_loc << 1) | sl_odd) * kTW;
      {
        const Fitq2StepParamCuda lo0 = get_params(lgid, lp0);
        const Fitq2StepParamCuda lo1 = get_params(lgid, lp1);
        if constexpr (CODE_ID >= 0) {
          sW_dec[sp_base + sp_loc][n_grp][lgid][tid4] =
              muse_fitq2_decode_pair_u4_smem_cuda<CODE_ID>(tw, lgid, lo0, lo1, kt0, kt1, fsh0, fsh1);
        } else {
          sW_dec[sp_base + sp_loc][n_grp][lgid][tid4] =
              muse_fitq2_decode_pair_u4_smem_dyn_cuda(cid, tw, lgid, lo0, lo1, kt0, kt1, fsh0, fsh1);
        }
      }
      {
        const Fitq2StepParamCuda hi0 = get_params(lgid + 8u, lp0);
        const Fitq2StepParamCuda hi1 = get_params(lgid + 8u, lp1);
        if constexpr (CODE_ID >= 0) {
          sW_dec[sp_base + sp_loc][n_grp][lgid + 8u][tid4] =
              muse_fitq2_decode_pair_u4_smem_cuda<CODE_ID>(tw, lgid + 8u, hi0, hi1, kt0, kt1, fsh0, fsh1);
        } else {
          sW_dec[sp_base + sp_loc][n_grp][lgid + 8u][tid4] =
              muse_fitq2_decode_pair_u4_smem_dyn_cuda(cid, tw, lgid + 8u, hi0, hi1, kt0, kt1, fsh0, fsh1);
        }
      }
    }
#else
    const uint32_t lp0 = p0_idx;
    const uint32_t lp1 = lp0 | 1u;
    const uint32_t kt0 = (CODE_ID >= 0)
        ? muse_fitq2_phase_k_cuda<(CODE_ID >= 0 ? CODE_ID : 2)>(lp0)
        : ((cid == 3 || cid == 4) ? muse_fitq2_phase_k_cuda<3>(lp0) : muse_fitq2_phase_k_cuda<2>(lp0));
    const uint32_t kt1 = (CODE_ID >= 0)
        ? muse_fitq2_phase_k_cuda<(CODE_ID >= 0 ? CODE_ID : 2)>(lp1)
        : ((cid == 3 || cid == 4) ? muse_fitq2_phase_k_cuda<3>(lp1) : muse_fitq2_phase_k_cuda<2>(lp1));
    const uint32_t fsh0 = lp0 << 1u;
    const uint32_t fsh1 = fsh0 + 2u;
    const int32_t sl_odd = tid4 >> 1;
    const Fitq2StepParamCuda lo0 = {packed_p0 & 31u, (packed_p0 >> 5u) & 31u, (packed_p0 >> 10u) & 31u};
    const Fitq2StepParamCuda hi0 = {(packed_p0 >> 15u) & 31u, (packed_p0 >> 20u) & 31u, (packed_p0 >> 25u) & 31u};
    const Fitq2StepParamCuda lo1 = {packed_p1 & 31u, (packed_p1 >> 5u) & 31u, (packed_p1 >> 10u) & 31u};
    const Fitq2StepParamCuda hi1 = {(packed_p1 >> 15u) & 31u, (packed_p1 >> 20u) & 31u, (packed_p1 >> 25u) & 31u};
#pragma unroll
    for (int32_t sp_loc = 0; sp_loc < 2; ++sp_loc) {
      const uint32_t* tw = wr + static_cast<size_t>((sp_loc << 1) | sl_odd) * kTW;
      if constexpr (CODE_ID >= 0) {
        sW_dec[sp_base + sp_loc][n_grp][gid][tid4] =
            muse_fitq2_decode_pair_u4_smem_cuda<CODE_ID>(
                tw, static_cast<uint32_t>(gid), lo0, lo1, kt0, kt1, fsh0, fsh1);
        sW_dec[sp_base + sp_loc][n_grp][gid + 8][tid4] =
            muse_fitq2_decode_pair_u4_smem_cuda<CODE_ID>(
                tw, static_cast<uint32_t>(gid + 8), hi0, hi1, kt0, kt1, fsh0, fsh1);
      } else {
        sW_dec[sp_base + sp_loc][n_grp][gid][tid4] =
            muse_fitq2_decode_pair_u4_smem_dyn_cuda(
                cid, tw, static_cast<uint32_t>(gid), lo0, lo1, kt0, kt1, fsh0, fsh1);
        sW_dec[sp_base + sp_loc][n_grp][gid + 8][tid4] =
            muse_fitq2_decode_pair_u4_smem_dyn_cuda(
                cid, tw, static_cast<uint32_t>(gid + 8), hi0, hi1, kt0, kt1, fsh0, fsh1);
      }
    }
#endif
  };

  issue_w_half(0, false, ks_beg, has_row0);
  muse_fitq2_cp_async_commit();

#pragma unroll 1
  for (int32_t ks = ks_beg; ks < ks_end; ++ks) {
    const bool has_next = (ks + 1 < ks_end);

    int32_t mb_loop = m_base;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    // Prevent LICM from hoisting x_q4 / x_ds row-stride multiplies across the K-loop on Blackwell.
    asm volatile("" : "+r"(mb_loop));
#endif
    const int32_t c4 = tid & 3;
    const int32_t mr0 = tid >> 2;  // 0..63 across 256 threads
    const int32_t gk = (ks << 6) + (c4 << 4);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#pragma unroll 1
#else
#pragma unroll
#endif
    for (int32_t mi = 0; mi < 2; ++mi) {
      const int32_t mr = mr0 + (mi << 6);
      const bool valid = (mr < m_rem);
      const void* gptr = valid
          ? static_cast<const void*>(
                x_q4 + static_cast<size_t>(mb_loop + mr) * static_cast<size_t>(K_pad >> 1) + gk)
          : static_cast<const void*>(x_q4);
      muse_fitq2_cp_async_16_z(&sXq[mr][c4 ^ ((mr >> 1) & 3)], gptr, valid);
    }
    muse_fitq2_cp_async_commit();
    issue_w_half(1, true, ks, has_row1);
    muse_fitq2_cp_async_commit();

    if (tid < 128) {
      sXds[tid] = (tid < m_rem)
          ? x_ds[static_cast<size_t>(mb_loop + tid) * static_cast<size_t>(n_ksup) + ks]
          : make_float2(0.0f, 0.0f);
    }

    muse_fitq2_cp_async_wait<1>();
    __syncwarp();
    if (has_row0) decode_half_to_sW(0);
    __syncthreads();

    const int32_t m_wbase = m_grp << 6;
    if (has_row0) {
      muse_fitq2_compute_m32_iu4_cuda<CODE_ID>(
          sXq, sXds, sW_dec, cid, m_wbase + 0, n_grp, gid, tid4, acc0, acc1);
      muse_fitq2_compute_m32_iu4_cuda<CODE_ID>(
          sXq, sXds, sW_dec, cid, m_wbase + 32, n_grp, gid, tid4, acc2, acc3);
    }
    __syncthreads();

    muse_fitq2_cp_async_wait<0>();
    __syncwarp();
    if (has_next) {
      issue_w_half(0, false, ks + 1, has_row0);
      muse_fitq2_cp_async_commit();
    }
    if (has_row1) decode_half_to_sW(1);
    __syncthreads();

    if (has_row1) {
      muse_fitq2_compute_m32_iu4_cuda<CODE_ID>(
          sXq, sXds, sW_dec, cid, m_wbase + 0, n_grp, gid, tid4, acc4, acc5);
      muse_fitq2_compute_m32_iu4_cuda<CODE_ID>(
          sXq, sXds, sW_dec, cid, m_wbase + 32, n_grp, gid, tid4, acc6, acc7);
    }
    if (has_next) {
      __syncthreads();
    }
  }
}

template <int FIXED_CODE>
__device__ __forceinline__ void muse_fitq2_wmma128_iu4_entry_cuda(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ s_eff,
    const uint8_t* __restrict__ x_q4,
    const float2* __restrict__ x_ds,
    float* __restrict__ y_out,
    int32_t M,
    int32_t N,
    int32_t K_pad,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t code_id,
    int32_t add_mode) noexcept {
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 128;
  const int32_t tiles_r = N >> 4;
  const int32_t num_wg_x = (tiles_r + 7) >> 3;
  if (static_cast<int32_t>(blockIdx.x) >= num_wg_x || m_base >= M) return;

  constexpr int32_t kWRawHalfStride =
      (FIXED_CODE == 0) ? 64 : (FIXED_CODE == 1) ? 80 : (FIXED_CODE == 2) ? 96 : 112;
  alignas(16) __shared__ uint4 sXq[128][4];
  alignas(16) __shared__ float2 sXds[128];
  alignas(16) __shared__ uint32_t sW_dec[4][4][16][4];
  alignas(16) __shared__ uint32_t sW_raw[2][8][kWRawHalfStride];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t m_grp = wave >> 2;
  const int32_t n_grp = wave & 3;
  const int32_t lane = tid & 31;
  const int32_t m_rem = min(128, M - m_base);
  const int32_t n_ksup = K_pad >> 7;
  const int32_t k_splits = static_cast<int32_t>(gridDim.z);
  const int32_t k_sid = static_cast<int32_t>(blockIdx.z);
  const int32_t ks_chunk = (n_ksup + k_splits - 1) / k_splits;
  const int32_t ks_beg = min(n_ksup, k_sid * ks_chunk);
  const int32_t ks_end = min(n_ksup, ks_beg + ks_chunk);
  const int32_t cid = (FIXED_CODE >= 0) ? FIXED_CODE : code_id;
  const uint32_t tw = muse_fitq2_tile_words(cid);
  const uint32_t row_stride_u32 = static_cast<uint32_t>(K_pad >> 4) * tw;
  const uint32_t stride4_u32 = row_stride_u32 << 2u;

  using kps::keel::gpu_compat::f32_vec8_t;
  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr0 = (wg_x << 3) + n_grp;
    const int32_t tr1 = tr0 + 4;
    const bool has_row0 = (tr0 < tiles_r);
    const bool has_row1 = (tr1 < tiles_r);
    const uint32_t row_flags = (has_row0 ? 1u : 0u) | (has_row1 ? 2u : 0u);
    const uint32_t* __restrict__ row_tiles0 =
        tiles + (has_row0 ? static_cast<size_t>(tr0) * static_cast<size_t>(row_stride_u32) : size_t{0});
    f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc4 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc5 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc6 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc7 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    muse_fitq2_wmma128_iu4_body_cuda<FIXED_CODE, kWRawHalfStride>(
        row_tiles0, stride4_u32, row_flags, cid, x_q4, x_ds, sXq, sXds, sW_dec, sW_raw,
        m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end,
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
    int32_t m_wbase = m_grp << 6;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    // Prevent nvcc/ptxas from hoisting the 8 epilogue row-offset 64-bit multiplies
    // above the K-loop (which otherwise spills 48-64 B across K on Blackwell).
    asm volatile("" : "+r"(m_wbase));
#endif
    const int32_t m_rem_w = max(0, min(64, m_rem - m_wbase));
    if (m_rem_w > 0) {
      const bool apply_scale_now = (gridDim.z == 1u);
      float* __restrict__ y_slice = apply_scale_now
          ? y_out
          : (y_out + static_cast<size_t>(blockIdx.z) * static_cast<size_t>(M) * static_cast<size_t>(N));
      const int32_t eff_stride = apply_scale_now ? dst_stride : N;
      const int32_t eff_col_off = apply_scale_now ? dst_col_off : 0;
      const int32_t am = apply_scale_now ? add_mode : 0;
      auto store_subtile = [&](int32_t tr,
                               const f32_vec8_t& c0, const f32_vec8_t& c1,
                               const f32_vec8_t& c2, const f32_vec8_t& c3) __attribute__((always_inline)) {
        const int32_t n_base = tr << 4;
        muse_fitq2_store_tile_cuda(y_slice, s_eff, apply_scale_now, M, N, eff_stride, eff_col_off, m_base, m_wbase + 0, n_base, lane, am, c0);
        if (m_rem_w > 16) muse_fitq2_store_tile_cuda(y_slice, s_eff, apply_scale_now, M, N, eff_stride, eff_col_off, m_base, m_wbase + 16, n_base, lane, am, c1);
        if (m_rem_w > 32) muse_fitq2_store_tile_cuda(y_slice, s_eff, apply_scale_now, M, N, eff_stride, eff_col_off, m_base, m_wbase + 32, n_base, lane, am, c2);
        if (m_rem_w > 48) muse_fitq2_store_tile_cuda(y_slice, s_eff, apply_scale_now, M, N, eff_stride, eff_col_off, m_base, m_wbase + 48, n_base, lane, am, c3);
      };
      if (has_row0) store_subtile(tr0, acc0, acc1, acc2, acc3);
      if (has_row1) store_subtile(tr1, acc4, acc5, acc6, acc7);
    }
    if (wg_x + static_cast<int32_t>(gridDim.x) < num_wg_x) {
      __syncthreads();
    }
  }
}

#define ANNUL_DEFINE_FITQ2_WMMA128_IU4_CUDA(NAME, CODE_VAL) \
  extern "C" __global__ void __launch_bounds__(256, 2) NAME( \
      const uint32_t* __restrict__ tiles, const float* __restrict__ s_eff, \
      const uint8_t* __restrict__ x_q4, const float2* __restrict__ x_ds, \
      float* __restrict__ y_out, int32_t M, int32_t N, int32_t K_pad, \
      int32_t dst_col_off, int32_t dst_stride, int32_t code_id, int32_t add_mode) { \
    muse_fitq2_wmma128_iu4_entry_cuda<CODE_VAL>(tiles, s_eff, x_q4, x_ds, y_out, M, N, K_pad, dst_col_off, dst_stride, code_id, add_mode); \
  }

ANNUL_DEFINE_FITQ2_WMMA128_IU4_CUDA(k_muse_fitq2_t2_wmma128_iu4, 0)
ANNUL_DEFINE_FITQ2_WMMA128_IU4_CUDA(k_muse_fitq2_t3_wmma128_iu4, 2)
ANNUL_DEFINE_FITQ2_WMMA128_IU4_CUDA(k_muse_fitq2_t3p5_wmma128_iu4, 3)
ANNUL_DEFINE_FITQ2_WMMA128_IU4_CUDA(k_muse_fitq2_wmma128_iu4, -1)

#undef ANNUL_DEFINE_FITQ2_WMMA128_IU4_CUDA

// Fused t3/t3p5 MLP gate+up IU4 MMA + SiLU + mlp_down suh + FWHT-128 + s4 quantize
// (M_GROUPS=2 -> 64x128 @ 256 threads / 15.5 KiB SMEM; M_GROUPS=4 -> 128x128 @ 512 threads / 20.0 KiB SMEM).
template <int M_GROUPS, int CID_G = 2, int CID_U = 2>
__device__ __forceinline__ void muse_fitq2_mlp_gu_swiglu_prep_x_iu4_cuda(
    const uint32_t* __restrict__ tiles_g,
    const float* __restrict__ s_eff_g,
    const uint32_t* __restrict__ tiles_u,
    const float* __restrict__ s_eff_u,
    const uint8_t* __restrict__ x_q4,
    const float2* __restrict__ x_ds,
    const uint8_t* __restrict__ suh_bits_dn,
    uint8_t* __restrict__ x_q4_dn,
    float2* __restrict__ x_ds_dn,
    int32_t M,
    int32_t H,
    int32_t K_pad,
    float clip) noexcept {
  static_assert(M_GROUPS == 2 || M_GROUPS == 4, "Supported M_GROUPS: 2 (m64), 4 (m128)");
  static_assert((CID_G == 2 || CID_G == 3) && (CID_U == 2 || CID_U == 3),
                "Supported FitQ2 IU4 MLP code IDs: 2 (t3), 3 (t3p5)");
  constexpr int32_t kMRows = 32 * M_GROUPS;
  constexpr uint32_t kTW_G = (CID_G == 3) ? 28u : 24u;
  constexpr uint32_t kTW_U = (CID_U == 3) ? 28u : 24u;
  constexpr uint32_t kTW_Max = (kTW_G > kTW_U) ? kTW_G : kTW_U;
  const int32_t blk = static_cast<int32_t>(blockIdx.x);
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kMRows;
  if (m_base >= M || (blk << 7) >= H) return;

  __shared__ union {
    struct {
      alignas(16) uint4 sXq[kMRows][4];
      alignas(16) float2 sXds[kMRows];
      alignas(16) uint32_t sW_dec[4][4][16][4];
      alignas(16) uint32_t sW_raw[2][8][4u * kTW_Max];
    } gemm;
    alignas(16) float sH[16][128];
  } smem;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t m_grp = wave >> 2;
  const int32_t n_grp = wave & 3;
  const int32_t lane = tid & 31;
  const int32_t gid = lane >> 2;
  const int32_t tid4 = lane & 3;
  const int32_t m_rem = min(kMRows, M - m_base);
  const int32_t m_wbase = m_grp << 5;
  const int32_t w_half = m_grp & 1;
  const int32_t s_base = w_half << 2;
  const int32_t sp_base = w_half << 1;
  const int32_t n_ksup = K_pad >> 7;
  const uint32_t row_stride_g = static_cast<uint32_t>(K_pad >> 4) * kTW_G;
  const uint32_t row_stride_u = static_cast<uint32_t>(K_pad >> 4) * kTW_U;
  const uint32_t stride4_g = row_stride_g << 2u;
  const uint32_t stride4_u = row_stride_u << 2u;
  const int32_t tr0 = (blk << 3) + n_grp;
  const uint32_t* __restrict__ tpg0 =
      tiles_g + static_cast<size_t>(tr0) * static_cast<size_t>(row_stride_g) + static_cast<size_t>(s_base) * kTW_G;
  const uint32_t* __restrict__ tpu0 =
      tiles_u + static_cast<size_t>(tr0) * static_cast<size_t>(row_stride_u) + static_cast<size_t>(s_base) * kTW_U;

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 1200)
  const uint32_t p0_idx = static_cast<uint32_t>((tid4 & 1) << 1);
  const uint32_t p1_idx = p0_idx | 1u;
  const uint32_t base_fsh = p0_idx << 1u;
  const Fitq2StepParamCuda p0_lo = muse_fitq2_step_params_cuda<CID_G>(static_cast<uint32_t>(gid), p0_idx);
  const Fitq2StepParamCuda p0_hi = muse_fitq2_step_params_cuda<CID_G>(static_cast<uint32_t>(gid + 8), p0_idx);
  const Fitq2StepParamCuda p1_lo = muse_fitq2_step_params_cuda<CID_G>(static_cast<uint32_t>(gid), p1_idx);
  const Fitq2StepParamCuda p1_hi = muse_fitq2_step_params_cuda<CID_G>(static_cast<uint32_t>(gid + 8), p1_idx);
  const uint32_t packed_p0 =
      p0_lo.w0 | (p0_lo.w1 << 5u) | (p0_lo.bo << 10u) |
      (p0_hi.w0 << 15u) | (p0_hi.w1 << 20u) | (p0_hi.bo << 25u);
  const uint32_t packed_p1 =
      p1_lo.w0 | (p1_lo.w1 << 5u) | (p1_lo.bo << 10u) |
      (p1_hi.w0 << 15u) | (p1_hi.w1 << 20u) | (p1_hi.bo << 25u);
  const uint32_t kt0_g = muse_fitq2_phase_k_cuda<CID_G>(p0_idx);
  const uint32_t kt1_g = muse_fitq2_phase_k_cuda<CID_G>(p1_idx);
#endif

  auto issue_w = [&](int32_t buf, const uint32_t* __restrict__ src, uint32_t tw_words) __attribute__((always_inline)) {
    if ((M_GROUPS == 2 || wave < 8) && static_cast<uint32_t>(lane) < tw_words) {
      muse_fitq2_cp_async_16(smem.gemm.sW_raw[buf][wave & 7] + (lane << 2), src + (lane << 2));
    }
  };

  auto decode_half = [&](int32_t buf, auto is_up_tag) __attribute__((always_inline)) {
    if constexpr (M_GROUPS > 2) {
      if (wave >= 8) return;
    }
    constexpr bool kIsUp = decltype(is_up_tag)::value;
    constexpr int kCid = kIsUp ? CID_U : CID_G;
    constexpr uint32_t kTW = kIsUp ? kTW_U : kTW_G;
    const uint32_t* __restrict__ wr = smem.gemm.sW_raw[buf][wave & 7];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    // Recompute step params + kt0/kt1 inside decode on Blackwell so 0 param regs stay live across compute_m32_iu4.
    uint32_t lgid = static_cast<uint32_t>(gid);
    uint32_t lp0 = static_cast<uint32_t>((tid4 & 1) << 1);
    asm volatile("" : "+r"(lgid), "+r"(lp0));
    const uint32_t lp1 = lp0 | 1u;
    const uint32_t kt0 = muse_fitq2_phase_k_cuda<kCid>(lp0);
    const uint32_t kt1 = muse_fitq2_phase_k_cuda<kCid>(lp1);
    const uint32_t fsh0 = lp0 << 1u;
    const uint32_t fsh1 = fsh0 + 2u;
    const int32_t sl_odd = tid4 >> 1;
#pragma unroll 1
    for (int32_t sp_loc = 0; sp_loc < 2; ++sp_loc) {
      const uint32_t* tw = wr + static_cast<size_t>((sp_loc << 1) | sl_odd) * kTW;
      {
        const Fitq2StepParamCuda lo0 = muse_fitq2_step_params_cuda<kCid>(lgid, lp0);
        const Fitq2StepParamCuda lo1 = muse_fitq2_step_params_cuda<kCid>(lgid, lp1);
        smem.gemm.sW_dec[sp_base + sp_loc][n_grp][lgid][tid4] =
            muse_fitq2_decode_pair_u4_smem_cuda<kCid>(tw, lgid, lo0, lo1, kt0, kt1, fsh0, fsh1);
      }
      {
        const Fitq2StepParamCuda hi0 = muse_fitq2_step_params_cuda<kCid>(lgid + 8u, lp0);
        const Fitq2StepParamCuda hi1 = muse_fitq2_step_params_cuda<kCid>(lgid + 8u, lp1);
        smem.gemm.sW_dec[sp_base + sp_loc][n_grp][lgid + 8u][tid4] =
            muse_fitq2_decode_pair_u4_smem_cuda<kCid>(tw, lgid + 8u, hi0, hi1, kt0, kt1, fsh0, fsh1);
      }
    }
#else
    const uint32_t fsh0 = base_fsh;
    const uint32_t fsh1 = fsh0 + 2u;
    Fitq2StepParamCuda lo0, hi0, lo1, hi1;
    uint32_t kt0, kt1;
    if constexpr (kCid == CID_G) {
      lo0 = {packed_p0 & 31u, (packed_p0 >> 5u) & 31u, (packed_p0 >> 10u) & 31u};
      hi0 = {(packed_p0 >> 15u) & 31u, (packed_p0 >> 20u) & 31u, (packed_p0 >> 25u) & 31u};
      lo1 = {packed_p1 & 31u, (packed_p1 >> 5u) & 31u, (packed_p1 >> 10u) & 31u};
      hi1 = {(packed_p1 >> 15u) & 31u, (packed_p1 >> 20u) & 31u, (packed_p1 >> 25u) & 31u};
      kt0 = kt0_g;
      kt1 = kt1_g;
    } else {
      lo0 = muse_fitq2_step_params_cuda<kCid>(static_cast<uint32_t>(gid), p0_idx);
      hi0 = muse_fitq2_step_params_cuda<kCid>(static_cast<uint32_t>(gid + 8), p0_idx);
      lo1 = muse_fitq2_step_params_cuda<kCid>(static_cast<uint32_t>(gid), p1_idx);
      hi1 = muse_fitq2_step_params_cuda<kCid>(static_cast<uint32_t>(gid + 8), p1_idx);
      kt0 = muse_fitq2_phase_k_cuda<kCid>(p0_idx);
      kt1 = muse_fitq2_phase_k_cuda<kCid>(p1_idx);
    }
    const int32_t sl_odd = tid4 >> 1;
#pragma unroll
    for (int32_t sp_loc = 0; sp_loc < 2; ++sp_loc) {
      const uint32_t* tw = wr + static_cast<size_t>((sp_loc << 1) | sl_odd) * kTW;
      smem.gemm.sW_dec[sp_base + sp_loc][n_grp][gid][tid4] =
          muse_fitq2_decode_pair_u4_smem_cuda<kCid>(tw, static_cast<uint32_t>(gid), lo0, lo1, kt0, kt1, fsh0, fsh1);
      smem.gemm.sW_dec[sp_base + sp_loc][n_grp][gid + 8][tid4] =
          muse_fitq2_decode_pair_u4_smem_cuda<kCid>(tw, static_cast<uint32_t>(gid + 8), hi0, hi1, kt0, kt1, fsh0, fsh1);
    }
#endif
  };

  using kps::keel::gpu_compat::f32_vec8_t;
  f32_vec8_t accG0_n0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accG1_n0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accU0_n0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accU1_n0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accG0_n1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accG1_n1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accU0_n1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t accU1_n1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  constexpr std::integral_constant<bool, false> kGateTag{};
  constexpr std::integral_constant<bool, true> kUpTag{};
  if (n_ksup > 0) {
    issue_w(0, tpg0, kTW_G);
    muse_fitq2_cp_async_commit();
  }

  const size_t x_row_stride = static_cast<size_t>(K_pad >> 1);
#pragma unroll 1
  for (int32_t ks = 0; ks < n_ksup; ++ks) {
    const bool has_next = (ks + 1 < n_ksup);
    int32_t mb_loop = m_base;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile("" : "+r"(mb_loop));
#endif
    const int32_t c4 = tid & 3;
    const int32_t mr = tid >> 2;  // 0..63 across 256 threads = 1 cp.async per thread
    const int32_t gk = (ks << 6) + (c4 << 4);
    const bool valid = (mr < m_rem);
    const void* gptr = valid
        ? static_cast<const void*>(x_q4 + static_cast<size_t>(mb_loop + mr) * x_row_stride + gk)
        : static_cast<const void*>(x_q4);
    muse_fitq2_cp_async_16_z(&smem.gemm.sXq[mr][c4 ^ ((mr >> 1) & 3)], gptr, valid);
    muse_fitq2_cp_async_commit();
    issue_w(1, tpu0, kTW_U);
    muse_fitq2_cp_async_commit();
    if (tid < kMRows) {
      smem.gemm.sXds[tid] = (tid < m_rem)
          ? x_ds[static_cast<size_t>(mb_loop + tid) * static_cast<size_t>(n_ksup) + ks]
          : make_float2(0.0f, 0.0f);
    }

    // 1. gate_n0
    muse_fitq2_cp_async_wait<1>();
    __syncwarp();
    decode_half(0, kGateTag);
    __syncthreads();
    muse_fitq2_compute_m32_iu4_cuda<CID_G>(
        smem.gemm.sXq, smem.gemm.sXds, smem.gemm.sW_dec, CID_G, m_wbase, n_grp, gid, tid4, accG0_n0, accG1_n0);
    __syncthreads();

    // 2. up_n0 (prefetch gate_n1 into buf 0)
    muse_fitq2_cp_async_wait<0>();
    __syncwarp();
    issue_w(0, tpg0 + stride4_g, kTW_G);
    muse_fitq2_cp_async_commit();
    decode_half(1, kUpTag);
    __syncthreads();
    muse_fitq2_compute_m32_iu4_cuda<CID_U>(
        smem.gemm.sXq, smem.gemm.sXds, smem.gemm.sW_dec, CID_U, m_wbase, n_grp, gid, tid4, accU0_n0, accU1_n0);
    __syncthreads();

    // 3. gate_n1 (prefetch up_n1 into buf 1)
    muse_fitq2_cp_async_wait<0>();
    __syncwarp();
    issue_w(1, tpu0 + stride4_u, kTW_U);
    muse_fitq2_cp_async_commit();
    decode_half(0, kGateTag);
    __syncthreads();
    muse_fitq2_compute_m32_iu4_cuda<CID_G>(
        smem.gemm.sXq, smem.gemm.sXds, smem.gemm.sW_dec, CID_G, m_wbase, n_grp, gid, tid4, accG0_n1, accG1_n1);
    __syncthreads();

    // 4. up_n1 (prefetch ks+1 gate_n0 into buf 0)
    muse_fitq2_cp_async_wait<0>();
    __syncwarp();
    if (has_next) {
      tpg0 += static_cast<size_t>(8) * kTW_G;
      tpu0 += static_cast<size_t>(8) * kTW_U;
      issue_w(0, tpg0, kTW_G);
      muse_fitq2_cp_async_commit();
    }
    decode_half(1, kUpTag);
    __syncthreads();
    muse_fitq2_compute_m32_iu4_cuda<CID_U>(
        smem.gemm.sXq, smem.gemm.sXds, smem.gemm.sW_dec, CID_U, m_wbase, n_grp, gid, tid4, accU0_n1, accU1_n1);
    if (has_next) __syncthreads();
  }

  __syncthreads();
  const int32_t n_hblk = H >> 7;
  auto emit_m16_group = [&](int32_t mt, int32_t owner_mgrp,
                            const f32_vec8_t& ag0, const f32_vec8_t& au0,
                            const f32_vec8_t& ag1, const f32_vec8_t& au1,
                            bool need_post_sync) __attribute__((always_inline)) {
    const int32_t m_tile_base = m_base + (mt << 4);
    if (m_tile_base >= M) return;
    if (m_grp == owner_mgrp) {
      muse_fitq2_swiglu_write_sH_cuda(
          smem.sH, n_grp << 4, (blk << 7) + (n_grp << 4),
          s_eff_g, s_eff_u, suh_bits_dn, gid, tid4, ag0, au0);
      muse_fitq2_swiglu_write_sH_cuda(
          smem.sH, (n_grp + 4) << 4, (blk << 7) + ((n_grp + 4) << 4),
          s_eff_g, s_eff_u, suh_bits_dn, gid, tid4, ag1, au1);
    }
    __syncthreads();
    constexpr int32_t kEpPasses = (M_GROUPS == 4) ? 1 : 2;
    constexpr int32_t kWarps = 4 * M_GROUPS;
#pragma unroll
    for (int32_t pass = 0; pass < kEpPasses; ++pass) {
      const int32_t r = wave + pass * kWarps;
      const int32_t gm = m_tile_base + r;
      if (gm < M) {
        float4 v = *reinterpret_cast<const float4*>(&smem.sH[r][lane << 2]);
        if (suh_bits_dn != nullptr) muse_exl3_fwht128_wave32(v, lane);
        muse_fitq2_quant_store_s4_wave32(v, x_q4_dn, x_ds_dn, gm, blk, H, n_hblk, lane, clip);
      }
    }
    if (need_post_sync) __syncthreads();
  };

#pragma unroll
  for (int32_t mg = 0; mg < M_GROUPS; ++mg) {
    emit_m16_group(2 * mg + 0, mg, accG0_n0, accU0_n0, accG0_n1, accU0_n1, true);
    emit_m16_group(2 * mg + 1, mg, accG1_n0, accU1_n0, accG1_n1, accU1_n1, (mg + 1 < M_GROUPS));
  }
}

// Eight unsigned four-bit weights out of two steps of a row.
template <int CODE_ID>
__device__ __forceinline__ uint32_t muse_fitq2_pack_steps_u4_cuda(uint32_t first, uint32_t second) noexcept {
  if constexpr (CODE_ID == 3) return muse_fitq2_pack_u4x8_t3p5_cuda(first, second);
  else if constexpr (CODE_ID == 4) return muse_fitq2_pack_u4x8_t1p5_cuda(first, second);
  else return muse_fitq2_pack_u4x8_syav_cuda(first, second);
}

// The kernel above for 128 rows, in half as many turns. There a group unpacked a quarter of 128 columns, waited, multiplied,
// waited, eight times over, and one group fills a processor: alone on the card it took as long as with 37 beside it. Here
// every warp owns 16 rows x 64 columns of both results; while the group multiplies one matrix it unpacks the next, and
// words, rows and scales of what comes after are on their way. Two waits for 128 columns instead of eight; the tensor core,
// the whole-number and the loading part of a processor work at the same time. Same sums in the same order: the same bits.
template <int CID_G, int CID_U>
__device__ __forceinline__ void muse_fitq2_mlp_gu_swiglu_prep_x_m128_turns_cuda(
    const uint32_t* __restrict__ tiles_g,
    const float* __restrict__ s_eff_g,
    const uint32_t* __restrict__ tiles_u,
    const float* __restrict__ s_eff_u,
    const uint8_t* __restrict__ x_q4,
    const float2* __restrict__ x_ds,
    const uint8_t* __restrict__ suh_bits_dn,
    uint8_t* __restrict__ x_q4_dn,
    float2* __restrict__ x_ds_dn,
    int32_t M,
    int32_t H,
    int32_t K_pad,
    float clip) noexcept {
  constexpr int32_t kRows = 128;
  // The last blocks may be cut by rows (muse_fitq2::grid_with_leftovers): 32 rows a group, each warp 16 of the columns.
  const int32_t n_whole = kps::keel::muse_fitq2::whole_blocks((H + 127) >> 7, static_cast<int32_t>(gridDim.x));
  const int32_t past = static_cast<int32_t>(blockIdx.x) - n_whole;
  const bool part = past >= 0;
  const int32_t blk = part ? n_whole + past / kps::keel::muse_fitq2::kLeftoverParts : static_cast<int32_t>(blockIdx.x);
  const int32_t rows = part ? kRows / kps::keel::muse_fitq2::kLeftoverParts : kRows;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kRows +
                         (part ? (past % kps::keel::muse_fitq2::kLeftoverParts) * rows : 0);
  if (m_base >= M || (blk << 7) >= H) return;

  __shared__ union {
    struct {
      alignas(16) uint4 x[2][kRows][4];
      alignas(16) uint4 w[2][128][4];  // a column of the result by 128 four-bit weights
      alignas(16) float2 ds[2][kRows];
    } gemm;
    alignas(16) float sH[16][128];
  } smem;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
  const int32_t mt = part ? (warp >> 3) : (warp >> 1);                // this warp's 16 rows
  const int32_t n_first = part ? (warp & 7) : ((warp & 1) * 4);       // and the first of its 16-column tiles
  const int32_t n_mine = part ? 1 : 4;
  const int32_t m_rem = min(rows, M - m_base);
  const int32_t n_ksup = K_pad >> 7;
  const int32_t r16 = lane & 15, half = lane >> 4;
  const auto quad = [](int32_t row, int32_t q) __attribute__((always_inline)) { return q ^ ((row >> 1) & 3); };

  // Unpacking: a thread takes one row of two tiles out of the 64 a matrix has in 128 columns.
  const uint32_t w_row = static_cast<uint32_t>(tid & 15);
  const int32_t w_tile = tid >> 4;
  const size_t row_tiles = static_cast<size_t>(K_pad >> 4);
  const auto load_words = [&](auto& words, const uint32_t* tiles, int32_t ks, int32_t u) __attribute__((always_inline)) {
    using Words = std::remove_reference_t<decltype(words)>;
    if (ks >= n_ksup) return;
    const int32_t t = w_tile + u * 32;
    const size_t tile = static_cast<size_t>(blk * 8 + (t >> 3)) * row_tiles + static_cast<size_t>(ks * 8 + (t & 7));
    words.load(tiles + tile * static_cast<size_t>(Words::Code::kWords), w_row);
  };
  const auto unpack = [&](const auto& words, int32_t buf, int32_t u, auto code) __attribute__((always_inline)) {
    constexpr int kCode = decltype(code)::value;
    uint32_t step[4];
    muse_fitq2_decode_words_cuda<kCode>(words, w_row, step);
    const int32_t t = w_tile + u * 32;
    const int32_t n = (t >> 3) * 16 + static_cast<int32_t>(w_row), k = t & 7;
    uint32_t* to = reinterpret_cast<uint32_t*>(&smem.gemm.w[buf][n][quad(n, k >> 1)]) + (k & 1) * 2;
    *reinterpret_cast<uint2*>(to) = make_uint2(muse_fitq2_pack_steps_u4_cuda<kCode>(step[0], step[1]),
                                               muse_fitq2_pack_steps_u4_cuda<kCode>(step[2], step[3]));
  };
  const auto fetch_rows = [&](int32_t ks) __attribute__((always_inline)) {
    if (ks < n_ksup) {
      const int32_t mr = tid >> 2, c4 = tid & 3;
      const bool in = mr < m_rem;
      muse_fitq2_cp_async_16_z(&smem.gemm.x[ks & 1][mr][quad(mr, c4)],
                               x_q4 + (in ? static_cast<size_t>(m_base + mr) * static_cast<size_t>(K_pad >> 1) + (ks << 6) + (c4 << 4) : 0u), in);
      if (tid < kRows) {
        const bool ok = tid < m_rem;
        muse_fitq2_cp_async_8_z(&smem.gemm.ds[ks & 1][tid], x_ds + (ok ? static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_ksup) + ks : 0u), ok);
      }
    }
    muse_fitq2_cp_async_commit();
  };

  using kps::keel::gpu_compat::f32_vec8_t;
  f32_vec8_t acc_g[4] = {}, acc_u[4] = {};
  // One matrix by this warp's rows. Between its four tiles the next matrix is unpacked: other parts of the processor do that.
  const auto multiply = [&](f32_vec8_t (&acc)[4], int32_t buf, int32_t ks, auto code, auto&& meanwhile) __attribute__((always_inline)) {
    uint32_t a[2][4];
#pragma unroll
    for (int32_t k = 0; k < 2; ++k) {
      const int32_t row = mt * 16 + r16;
      muse_cuda_ldmatrix_x4_b16(a[k][0], a[k][1], a[k][2], a[k][3], &smem.gemm.x[ks & 1][row][quad(row, 2 * k + half)]);
    }
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      if (j >= n_mine) {
        meanwhile(j);
        continue;
      }
      int32_t lo[4] = {0, 0, 0, 0}, hi[4] = {0, 0, 0, 0};
      const int32_t n = (n_first + j) * 16 + (lane & 7) + half * 8;
#pragma unroll
      for (int32_t k = 0; k < 2; ++k) {
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        muse_cuda_ldmatrix_x4_b16(b0_lo, b1_lo, b0_hi, b1_hi, &smem.gemm.w[buf][n][quad(n, 2 * k + ((lane >> 3) & 1))]);
        muse_fitq2_mma_m16n8k64_s4u4(lo, a[k][0], a[k][1], a[k][2], a[k][3], b0_lo, b1_lo);
        muse_fitq2_mma_m16n8k64_s4u4(hi, a[k][0], a[k][1], a[k][2], a[k][3], b0_hi, b1_hi);
      }
      meanwhile(j);
      muse_fitq2_rescale_ksup_iu4_cuda<decltype(code)::value>(smem.gemm.ds[ks & 1], mt * 16, gid, lo, hi, acc[j]);
    }
  };

  constexpr std::integral_constant<int, CID_G> kG{};
  constexpr std::integral_constant<int, CID_U> kU{};
  Fitq2RowWordsCuda<CID_G> g[2];
  Fitq2RowWordsCuda<CID_U> u[2];
#pragma unroll
  for (int32_t q = 0; q < 2; ++q) {
    load_words(g[q], tiles_g, 0, q);
    load_words(u[q], tiles_u, 0, q);
  }
  fetch_rows(0);
#pragma unroll
  for (int32_t q = 0; q < 2; ++q) {
    unpack(g[q], 0, q, kG);
    load_words(g[q], tiles_g, 1, q);
  }
#pragma unroll 1
  for (int32_t ks = 0; ks < n_ksup; ++ks) {
    muse_fitq2_cp_async_wait<0>();
    __syncthreads();  // gate and rows are in, and nobody still reads what comes next is written over
    fetch_rows(ks + 1);
    multiply(acc_g, 0, ks, kG, [&](int32_t j) __attribute__((always_inline)) {
      if ((j & 1) == 0) return;
      unpack(u[j >> 1], 1, j >> 1, kU);
      load_words(u[j >> 1], tiles_u, ks + 1, j >> 1);
    });
    __syncthreads();
    const bool more = ks + 1 < n_ksup;
    multiply(acc_u, 1, ks, kU, [&](int32_t j) __attribute__((always_inline)) {
      if ((j & 1) == 0 || !more) return;
      unpack(g[j >> 1], 0, j >> 1, kG);
      load_words(g[j >> 1], tiles_g, ks + 2, j >> 1);
    });
  }

  __syncthreads();
  const int32_t n_hblk = H >> 7;
#pragma unroll 1
  for (int32_t t = 0; t < rows / 16; ++t) {
    if (m_base + t * 16 >= M) break;
    if (mt == t) {
#pragma unroll
      for (int32_t j = 0; j < 4; ++j) {
        if (j >= n_mine) break;
        muse_fitq2_swiglu_write_sH_cuda(smem.sH, (n_first + j) << 4, (blk << 7) + ((n_first + j) << 4),
                                        s_eff_g, s_eff_u, suh_bits_dn, gid, tid4, acc_g[j], acc_u[j]);
      }
    }
    __syncthreads();
    const int32_t gm = m_base + t * 16 + warp;
    if (gm < M) {
      float4 v = *reinterpret_cast<const float4*>(&smem.sH[warp][lane << 2]);
      if (suh_bits_dn != nullptr) muse_exl3_fwht128_wave32(v, lane);
      muse_fitq2_quant_store_s4_wave32(v, x_q4_dn, x_ds_dn, gm, blk, H, n_hblk, lane, clip);
    }
    __syncthreads();
  }
}

template <int M_GROUPS, int CID_G, int CID_U>
struct Fitq2MlpIu4Cuda {
  template <typename... A>
  __device__ __forceinline__ static void run(A... args) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
    if constexpr (M_GROUPS == 4) return muse_fitq2_mlp_gu_swiglu_prep_x_m128_turns_cuda<CID_G, CID_U>(args...);
#endif
    muse_fitq2_mlp_gu_swiglu_prep_x_iu4_cuda<M_GROUPS, CID_G, CID_U>(args...);
  }
};
#define ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_IU4_CUDA(NAME, THREADS, MIN_BLOCKS, M_GROUPS, CID_G, CID_U) \
  extern "C" __global__ void __launch_bounds__(THREADS, MIN_BLOCKS) NAME(                                   \
      const uint32_t* __restrict__ tiles_g, const float* __restrict__ s_eff_g,                              \
      const uint32_t* __restrict__ tiles_u, const float* __restrict__ s_eff_u,                              \
      const uint8_t* __restrict__ x_q4, const float2* __restrict__ x_ds,                                    \
      const uint8_t* __restrict__ suh_bits_dn,                                                              \
      uint8_t* __restrict__ x_q4_dn, float2* __restrict__ x_ds_dn,                                          \
      int32_t M, int32_t H, int32_t K_pad, float clip) {                                                    \
    Fitq2MlpIu4Cuda<M_GROUPS, CID_G, CID_U>::run(                                                           \
        tiles_g, s_eff_g, tiles_u, s_eff_u, x_q4, x_ds, suh_bits_dn, x_q4_dn, x_ds_dn, M, H, K_pad, clip);  \
  }

ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_IU4_CUDA(k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m64_iu4, 256, 2, 2, 2, 2)
ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_IU4_CUDA(k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x_m64_iu4, 256, 2, 2, 3, 3)
ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_IU4_CUDA(k_muse_fitq2_t3_t3p5_mlp_gu_swiglu_prep_x_m64_iu4, 256, 2, 2, 2, 3)
ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_IU4_CUDA(k_muse_fitq2_t3p5_t3_mlp_gu_swiglu_prep_x_m64_iu4, 256, 2, 2, 3, 2)
ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_IU4_CUDA(k_muse_fitq2_t3_mlp_gu_swiglu_prep_x_m128_iu4, 512, 1, 4, 2, 2)
ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_IU4_CUDA(k_muse_fitq2_t3p5_mlp_gu_swiglu_prep_x_m128_iu4, 512, 1, 4, 3, 3)
ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_IU4_CUDA(k_muse_fitq2_t3_t3p5_mlp_gu_swiglu_prep_x_m128_iu4, 512, 1, 4, 2, 3)
ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_IU4_CUDA(k_muse_fitq2_t3p5_t3_mlp_gu_swiglu_prep_x_m128_iu4, 512, 1, 4, 3, 2)

#undef ANNUL_DEFINE_FITQ2_MLP_GU_SWIGLU_PREP_X_IU4_CUDA
#endif  // __CUDACC__

// 5. Fused pair WMMA (q + attn_gate or mlp_gate + mlp_up, supports mixed t3p5 + t3!).
template <int CODE0, int CODE1, int M_TILES>
__device__ __forceinline__ void muse_fitq2_wmma_pair_entry(
    const uint32_t* __restrict__ tiles0, const float* __restrict__ s_eff0,
    const uint32_t* __restrict__ tiles1, const float* __restrict__ s_eff1,
    const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds,
    float* __restrict__ y_out,
    int32_t M, int32_t N0, int32_t N1, int32_t K_pad,
    int32_t dst_col_off0, int32_t dst_col_off1, int32_t dst_stride,
    int32_t code_id0, int32_t code_id1) noexcept {
  constexpr int32_t kMRows = M_TILES * 16;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kMRows;
  const int32_t tiles_r0 = N0 >> 4;
  const int32_t tiles_r1 = N1 >> 4;
  const int32_t n_wg0 = (tiles_r0 + 3) >> 2;
  const int32_t n_wg1 = (tiles_r1 + 3) >> 2;
  const int32_t wg_x = static_cast<int32_t>(blockIdx.x);
  if (wg_x >= n_wg0 + n_wg1 || m_base >= M) return;

  constexpr int32_t kWRawStride = (CODE0 == 2 && CODE1 == 2) ? 192 : 224;
#if defined(__CUDACC__)
  alignas(16) __shared__ uint4 sXq[kFitq2CudaStages<M_TILES>][kMRows][kFitq2XRowCuda];
  alignas(16) __shared__ float2 sXds[kFitq2CudaStages<M_TILES>][kMRows];
  alignas(16) __shared__ uint32_t sW_raw[kFitq2CudaStages<M_TILES>][4][kWRawStride];
#else
  constexpr int32_t kStages = (M_TILES <= 2) ? 2 : 1;
  alignas(16) __shared__ uint4 sXq[kStages][kMRows][8];
  alignas(16) __shared__ float2 sXds[kStages][kMRows];
  alignas(16) __shared__ uint32_t sW_raw[4][kWRawStride];
#endif

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t m_rem = min(kMRows, M - m_base);
  const int32_t n_ksup = K_pad >> 7;

  const bool is_m0 = (wg_x < n_wg0);
  const int32_t local_wg = is_m0 ? wg_x : (wg_x - n_wg0);
  const int32_t tiles_r = is_m0 ? tiles_r0 : tiles_r1;
  const int32_t N = is_m0 ? N0 : N1;
  const int32_t dst_off = is_m0 ? dst_col_off0 : dst_col_off1;
  const int32_t cid = (CODE0 >= 0 && CODE1 >= 0) ? (is_m0 ? CODE0 : CODE1) : (is_m0 ? code_id0 : code_id1);
  const uint32_t tw = muse_fitq2_tile_words(cid);
  const size_t row_stride_u32 = static_cast<size_t>(K_pad >> 4) * static_cast<size_t>(tw);
  const int32_t tr = (local_wg << 2) + wave;
#if defined(__CUDACC__)
  const uint32_t* row_tiles =
      (tr < tiles_r) ? ((is_m0 ? tiles0 : tiles1) + static_cast<size_t>(tr) * row_stride_u32) : nullptr;
#else
  const bool has_row = (tr < tiles_r);
  const uint32_t* __restrict__ base_tiles = is_m0 ? tiles0 : tiles1;
  const uint32_t* __restrict__ row_tiles =
      base_tiles + (has_row ? static_cast<size_t>(tr) * row_stride_u32 : size_t{0});
#endif
  const float* se = is_m0 ? s_eff0 : s_eff1;

  using kps::keel::gpu_compat::f32_vec8_t;
  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if defined(__CUDACC__)
  (void)l16;
  (void)lhi;
  if constexpr (CODE0 >= 0 && CODE1 >= 0) {
    if constexpr (CODE0 == CODE1) {
      muse_fitq2_wmma_ksup_body_cuda<CODE0, M_TILES, kWRawStride>(
          row_tiles, x_q8, x_ds, sXq, sXds, sW_raw, m_base, m_rem, K_pad, n_ksup, 0, n_ksup,
          tid, wave, lane, acc0, acc1, acc2, acc3);
    } else if (is_m0) {
      muse_fitq2_wmma_ksup_body_cuda<CODE0, M_TILES, kWRawStride>(
          row_tiles, x_q8, x_ds, sXq, sXds, sW_raw, m_base, m_rem, K_pad, n_ksup, 0, n_ksup,
          tid, wave, lane, acc0, acc1, acc2, acc3);
    } else {
      muse_fitq2_wmma_ksup_body_cuda<CODE1, M_TILES, kWRawStride>(
          row_tiles, x_q8, x_ds, sXq, sXds, sW_raw, m_base, m_rem, K_pad, n_ksup, 0, n_ksup,
          tid, wave, lane, acc0, acc1, acc2, acc3);
    }
  } else {
    muse_fitq2_wmma_dispatch_cuda<M_TILES, kWRawStride>(
        cid, row_tiles, x_q8, x_ds, sXq, sXds, sW_raw, m_base, m_rem, K_pad, n_ksup, 0, n_ksup,
        tid, wave, lane, acc0, acc1, acc2, acc3);
  }
  if (row_tiles != nullptr) {
    const int32_t n_base = tr << 4;
    muse_fitq2_store_tile_cuda(y_out, se, true, M, N, dst_stride, dst_off, m_base, 0, n_base, lane, 0, acc0);
    if constexpr (M_TILES >= 2) {
      if (m_rem > 16) muse_fitq2_store_tile_cuda(y_out, se, true, M, N, dst_stride, dst_off, m_base, 16, n_base, lane, 0, acc1);
    }
    if constexpr (M_TILES >= 4) {
      if (m_rem > 32) muse_fitq2_store_tile_cuda(y_out, se, true, M, N, dst_stride, dst_off, m_base, 32, n_base, lane, 0, acc2);
      if (m_rem > 48) muse_fitq2_store_tile_cuda(y_out, se, true, M, N, dst_stride, dst_off, m_base, 48, n_base, lane, 0, acc3);
    }
  }
#else
  if constexpr (CODE0 >= 0 && CODE1 >= 0) {
    if constexpr (CODE0 == CODE1) {
      muse_fitq2_wmma_ksup_body_amd<CODE0, M_TILES, kStages>(
          row_tiles, has_row, x_q8, x_ds, sXq, sXds, sW_raw[wave], m_base, m_rem, K_pad, n_ksup, 0, n_ksup,
          tid, lane, l16, lhi, acc0, acc1, acc2, acc3);
    } else if (is_m0) {
      muse_fitq2_wmma_ksup_body_amd<CODE0, M_TILES, kStages>(
          row_tiles, has_row, x_q8, x_ds, sXq, sXds, sW_raw[wave], m_base, m_rem, K_pad, n_ksup, 0, n_ksup,
          tid, lane, l16, lhi, acc0, acc1, acc2, acc3);
    } else {
      muse_fitq2_wmma_ksup_body_amd<CODE1, M_TILES, kStages>(
          row_tiles, has_row, x_q8, x_ds, sXq, sXds, sW_raw[wave], m_base, m_rem, K_pad, n_ksup, 0, n_ksup,
          tid, lane, l16, lhi, acc0, acc1, acc2, acc3);
    }
  } else {
    muse_fitq2_wmma_dispatch_amd<M_TILES, kStages>(
        cid, row_tiles, has_row, x_q8, x_ds, sXq, sXds, sW_raw[wave], m_base, m_rem, K_pad, n_ksup, 0, n_ksup,
        tid, lane, l16, lhi, acc0, acc1, acc2, acc3);
  }
  if (has_row) {
    const int32_t out_n = (tr << 4) + l16;
    if (out_n < N) {
      const float sc = se[out_n];
      muse_fitq2_store_tile(y_out, M, dst_stride, dst_off, m_base, 0, out_n, lhi, sc, 0, acc0);
      if constexpr (M_TILES >= 2) {
        if (m_rem > 16) muse_fitq2_store_tile(y_out, M, dst_stride, dst_off, m_base, 16, out_n, lhi, sc, 0, acc1);
      }
      if constexpr (M_TILES >= 4) {
        if (m_rem > 32) muse_fitq2_store_tile(y_out, M, dst_stride, dst_off, m_base, 32, out_n, lhi, sc, 0, acc2);
        if (m_rem > 48) muse_fitq2_store_tile(y_out, M, dst_stride, dst_off, m_base, 48, out_n, lhi, sc, 0, acc3);
      }
    }
  }
#endif
}

#define ANNUL_DEFINE_FITQ2_WMMA_PAIR(NAME, CODE0_VAL, CODE1_VAL, MT, MIN_WG) \
  extern "C" __global__ void __launch_bounds__(128, ANNUL_FITQ2_WMMA_MIN_WG(MIN_WG)) NAME( \
      const uint32_t* __restrict__ tiles0, const float* __restrict__ s_eff0, \
      const uint32_t* __restrict__ tiles1, const float* __restrict__ s_eff1, \
      const int8_t* __restrict__ x_q8, const float2* __restrict__ x_ds, \
      float* __restrict__ y_out, \
      int32_t M, int32_t N0, int32_t N1, int32_t K_pad, \
      int32_t dst_col_off0, int32_t dst_col_off1, int32_t dst_stride, \
      int32_t code_id0, int32_t code_id1) { \
    muse_fitq2_wmma_pair_entry<CODE0_VAL, CODE1_VAL, MT>(tiles0, s_eff0, tiles1, s_eff1, x_q8, x_ds, y_out, M, N0, N1, K_pad, dst_col_off0, dst_col_off1, dst_stride, code_id0, code_id1); \
  }

ANNUL_DEFINE_FITQ2_WMMA_PAIR(k_muse_fitq2_wmma16_pair, -1, -1, 1, 4)
ANNUL_DEFINE_FITQ2_WMMA_PAIR(k_muse_fitq2_wmma32_regb_pair, -1, -1, 2, 4)
ANNUL_DEFINE_FITQ2_WMMA_PAIR(k_muse_fitq2_wmma64_regb_pair, -1, -1, 4, 8)
ANNUL_DEFINE_FITQ2_WMMA_PAIR(k_muse_fitq2_t3_wmma16_pair, 2, 2, 1, 4)
ANNUL_DEFINE_FITQ2_WMMA_PAIR(k_muse_fitq2_t3_wmma32_regb_pair, 2, 2, 2, 4)
ANNUL_DEFINE_FITQ2_WMMA_PAIR(k_muse_fitq2_t3_wmma64_regb_pair, 2, 2, 4, 8)
ANNUL_DEFINE_FITQ2_WMMA_PAIR(k_muse_fitq2_t3p5_wmma16_pair, 3, 3, 1, 4)
ANNUL_DEFINE_FITQ2_WMMA_PAIR(k_muse_fitq2_t3p5_t2_wmma16_pair, 3, 0, 1, 4)
ANNUL_DEFINE_FITQ2_WMMA_PAIR(k_muse_fitq2_t3p5_t2_wmma32_regb_pair, 3, 0, 2, 4)
ANNUL_DEFINE_FITQ2_WMMA_PAIR(k_muse_fitq2_t3p5_t2_wmma64_regb_pair, 3, 0, 4, 8)

#undef ANNUL_DEFINE_FITQ2_WMMA_PAIR

// 6. Split-K partial reduction + s_eff row scaling (replaces unrot_y; zero FWHT!).
extern "C" __global__ void __launch_bounds__(256) k_muse_fitq2_reduce_splitk(
    const float* __restrict__ partials,
    const float* __restrict__ s_eff,
    float* __restrict__ y_out,
    int32_t M,
    int32_t N,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t k_splits,
    int32_t add_mode) {
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || n >= N) return;
  const size_t mn = static_cast<size_t>(M) * static_cast<size_t>(N);
  const size_t src_idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n);
  float sum = 0.0f;
  for (int32_t s = 0; s < k_splits; ++s) {
    sum += partials[static_cast<size_t>(s) * mn + src_idx];
  }
  const float val = sum * s_eff[n];
  const size_t dst_idx = static_cast<size_t>(m) * static_cast<size_t>(dst_stride) +
                         static_cast<size_t>(dst_col_off + n);
  if (add_mode) y_out[dst_idx] += val;
  else y_out[dst_idx] = val;
}

}  // namespace kps::keel::muse_kernels

#endif  // __HIP_PLATFORM_AMD__ || __HIPCC__ || __CUDACC__
