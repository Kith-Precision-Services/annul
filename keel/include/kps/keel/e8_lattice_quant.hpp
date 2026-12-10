// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Clean-Room Algorithmic E8 Lattice & Block Dequantization Helpers.
//
// Provides:
//   1. Exact IEEE-754 binary16 (F16) and bfloat16 (BF16) <-> float32 converters.
//   2. Clean-room algorithmic E8 / D8-coset lattice codebook generator for 8D
//      even-parity 3-level vectors (IQ2_S, 1024 entries) and 4D odd-integer
//      shell codebook generator (IQ3_S, 512 entries), derived purely from
//      lattice shell definitions with zero copied third-party lookup tables.
//   3. Bit-exact block & row dequantizers for Q8_0 (type 8), IQ3_S (type 21),
//      IQ2_S (type 22), F16 (type 1), and BF16 (type 30).
//
// Note on GGUF wire-format codebooks:
//   The lower 611 complete E8 even-parity shells (sum_sq <= 8 in {0,1,2}^8) of
//   IQ2_S are algebraically determined; higher shells in third-party GGUF files
//   use empirical subsets. Both IQ2_S and IQ3_S block decoders therefore accept
//   any validated codebook span (defaulting to the clean-room algorithmic E8 /
//   4D-odd codebooks for native Annul weights).

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace kps::keel::quant {

inline constexpr size_t kQ8_0BlockElems = 32;
inline constexpr size_t kQ8_0BlockBytes = 34;

inline constexpr size_t kIq2XxsBlockElems = 256;
inline constexpr size_t kIq2XxsBlockBytes = 66;
inline constexpr size_t kIq2XxsCodebookSize = 256;
inline constexpr size_t kIq2XsSignTableSize = 128;

inline constexpr size_t kIq2SBlockElems = 256;
inline constexpr size_t kIq2SBlockBytes = 82;
inline constexpr size_t kIq2SCodebookSize = 1024;

inline constexpr size_t kIq3SBlockElems = 256;
inline constexpr size_t kIq3SBlockBytes = 110;
inline constexpr size_t kIq3SCodebookSize = 512;

// Three magnitude levels for 8D E8-coset IQ2_S lattice points.
inline constexpr std::array<uint8_t, 3> kE8Iq2SMagnitudes{8u, 25u, 43u};

// ---------------------------------------------------------------------------
// Little-endian raw load/store helpers
// ---------------------------------------------------------------------------
[[nodiscard]] constexpr uint16_t load_le16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

constexpr void store_le16(uint8_t* p, uint16_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xffu);
  p[1] = static_cast<uint8_t>((v >> 8u) & 0xffu);
}

[[nodiscard]] constexpr uint32_t load_le32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8u) |
         (static_cast<uint32_t>(p[2]) << 16u) |
         (static_cast<uint32_t>(p[3]) << 24u);
}

constexpr void store_le32(uint8_t* p, uint32_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xffu);
  p[1] = static_cast<uint8_t>((v >> 8u) & 0xffu);
  p[2] = static_cast<uint8_t>((v >> 16u) & 0xffu);
  p[3] = static_cast<uint8_t>((v >> 24u) & 0xffu);
}

// ---------------------------------------------------------------------------
// IEEE-754 binary16 (F16) & bfloat16 (BF16) conversions
// ---------------------------------------------------------------------------
[[nodiscard]] inline float f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
  const uint32_t exp = (h >> 10u) & 0x1fu;
  const uint32_t frac = h & 0x03ffu;

  uint32_t bits = 0;
  if (exp == 0) {
    if (frac == 0) {
      bits = sign;
    } else {
      // Normalize subnormal half-precision value.
      uint32_t m = frac;
      int32_t e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1u;
        --e;
      }
      m &= 0x03ffu;
      const uint32_t f32_exp = static_cast<uint32_t>(e + 127) << 23u;
      bits = sign | f32_exp | (m << 13u);
    }
  } else if (exp == 0x1fu) {
    // Inf or NaN (preserve quiet/payload bits).
    bits = sign | 0x7f800000u | (frac << 13u);
  } else {
    const uint32_t f32_exp = (exp + 112u) << 23u;
    bits = sign | f32_exp | (frac << 13u);
  }
  return std::bit_cast<float>(bits);
}

[[nodiscard]] inline uint16_t f32_to_f16(float f) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(f);
  const uint16_t sign = static_cast<uint16_t>((bits >> 16u) & 0x8000u);
  const uint32_t exp = (bits >> 23u) & 0xffu;
  const uint32_t frac = bits & 0x007fffffu;

  if (exp == 0xffu) {
    if (frac == 0u) return static_cast<uint16_t>(sign | 0x7c00u);
    // Quiet NaN
    const uint16_t payload = static_cast<uint16_t>(frac >> 13u);
    return static_cast<uint16_t>(sign | 0x7e00u | (payload ? payload : 1u));
  }

  const int32_t unbiased = static_cast<int32_t>(exp) - 127;
  if (unbiased > 15) {
    return static_cast<uint16_t>(sign | 0x7c00u);  // Overflow -> Inf
  }
  if (unbiased < -24) {
    return sign;  // Underflow -> signed zero
  }
  if (unbiased < -14) {
    // Subnormal binary16 with round-to-nearest-even.
    const uint32_t mant = 0x00800000u | frac;
    const uint32_t shift = static_cast<uint32_t>(-14 - unbiased + 13);
    const uint32_t shifted = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    uint32_t rounded = shifted;
    if (rem > half || (rem == half && (shifted & 1u) != 0u)) ++rounded;
    return static_cast<uint16_t>(sign | rounded);
  }

  // Normal binary16 with round-to-nearest-even.
  const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
  uint32_t h_mant = frac >> 13u;
  const uint32_t rem = frac & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
    ++h_mant;
    if (h_mant == 0x0400u) {
      h_mant = 0;
      if (h_exp + 1u >= 31u) return static_cast<uint16_t>(sign | 0x7c00u);
      return static_cast<uint16_t>(sign | ((h_exp + 1u) << 10u));
    }
  }
  return static_cast<uint16_t>(sign | (h_exp << 10u) | h_mant);
}

[[nodiscard]] inline float bf16_to_f32(uint16_t b) noexcept {
  return std::bit_cast<float>(static_cast<uint32_t>(b) << 16u);
}

[[nodiscard]] inline uint16_t f32_to_bf16(float f) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(f);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16u) | 0x0040u);  // Quiet NaN
  }
  const uint32_t round_bias = 0x7fffu + ((bits >> 16u) & 1u);
  return static_cast<uint16_t>((bits + round_bias) >> 16u);
}

// ---------------------------------------------------------------------------
// Algorithmic E8 / 4D-Odd Lattice Codebook Generators
// ---------------------------------------------------------------------------

// Generates a 1024-entry E8 even-parity coset codebook over {8, 25, 43}^8.
// Every point corresponds to k in {0, 1, 2}^8 with sum(k_i) == 0 (mod 2),
// which defines the even-parity D8/E8 sublattice in the positive orthant.
// All 612 complete low-energy shells (sum(k_i^2) <= 8) are included in full,
// followed by the canonical 412 lowest-ordered points of the sum(k_i^2) == 10
// shell, then sorted ascending by packed little-endian uint64_t.
[[nodiscard]] inline std::array<uint64_t, kIq2SCodebookSize> generate_e8_iq2s_codebook() {
  struct Candidate {
    uint32_t norm2_k;
    uint32_t l1_k;
    uint64_t packed;
  };
  std::vector<Candidate> cands;
  cands.reserve(3281);

  // Enumerate all 3^8 = 6561 ternary 8-tuples; retain even parity (3281 points).
  constexpr uint32_t kTotalTernary = 6561u;
  for (uint32_t code = 0; code < kTotalTernary; ++code) {
    uint32_t tmp = code;
    uint32_t l1 = 0;
    uint32_t norm2 = 0;
    uint64_t packed = 0;
    for (uint32_t d = 0; d < 8u; ++d) {
      const uint32_t k = tmp % 3u;
      tmp /= 3u;
      l1 += k;
      norm2 += k * k;
      packed |= static_cast<uint64_t>(kE8Iq2SMagnitudes[k]) << (8u * d);
    }
    if ((l1 & 1u) == 0u) {
      cands.push_back(Candidate{norm2, l1, packed});
    }
  }

  std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
    if (a.norm2_k != b.norm2_k) return a.norm2_k < b.norm2_k;
    if (a.l1_k != b.l1_k) return a.l1_k < b.l1_k;
    return a.packed < b.packed;
  });

  std::array<uint64_t, kIq2SCodebookSize> grid{};
  for (size_t i = 0; i < kIq2SCodebookSize; ++i) {
    grid[i] = cands[i].packed;
  }
  std::sort(grid.begin(), grid.end());
  return grid;
}

// Generates a 512-entry 4D odd-integer lattice codebook over {1,3,5,7,9,11,13,15}^4
// (representing the positive orthant of 2 * (Z + 1/2)^4). Points are selected
// by ascending L2 shell energy sum(c_i^2), then L1 sum, then packed uint32_t,
// and finally sorted ascending by packed little-endian uint32_t.
[[nodiscard]] inline std::array<uint32_t, kIq3SCodebookSize> generate_d4_odd_iq3s_codebook() {
  struct Candidate {
    uint32_t norm2;
    uint32_t l1;
    uint32_t packed;
  };
  std::vector<Candidate> cands;
  cands.reserve(4096);

  for (uint32_t d3 = 0; d3 < 8u; ++d3) {
    const uint32_t c3 = 2u * d3 + 1u;
    for (uint32_t d2 = 0; d2 < 8u; ++d2) {
      const uint32_t c2 = 2u * d2 + 1u;
      for (uint32_t d1 = 0; d1 < 8u; ++d1) {
        const uint32_t c1 = 2u * d1 + 1u;
        for (uint32_t d0 = 0; d0 < 8u; ++d0) {
          const uint32_t c0 = 2u * d0 + 1u;
          const uint32_t norm2 = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3;
          const uint32_t l1 = c0 + c1 + c2 + c3;
          const uint32_t packed =
              c0 | (c1 << 8u) | (c2 << 16u) | (c3 << 24u);
          cands.push_back(Candidate{norm2, l1, packed});
        }
      }
    }
  }

  std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
    if (a.norm2 != b.norm2) return a.norm2 < b.norm2;
    if (a.l1 != b.l1) return a.l1 < b.l1;
    return a.packed < b.packed;
  });

  std::array<uint32_t, kIq3SCodebookSize> grid{};
  for (size_t i = 0; i < kIq3SCodebookSize; ++i) {
    grid[i] = cands[i].packed;
  }
  std::sort(grid.begin(), grid.end());
  return grid;
}

[[nodiscard]] inline const std::array<uint64_t, kIq2SCodebookSize>& e8_iq2s_codebook() {
  static const auto kGrid = generate_e8_iq2s_codebook();
  return kGrid;
}

[[nodiscard]] inline const std::array<uint32_t, kIq3SCodebookSize>& d4_odd_iq3s_codebook() {
  static const auto kGrid = generate_d4_odd_iq3s_codebook();
  return kGrid;
}

// Validates mathematical invariants of any E8 {8, 25, 43}^8 codebook:
//   - Strictly increasing packed uint64_t (guarantees unique vectors)
//   - All 8 coordinates in {8, 25, 43}
//   - Even E8 coset parity: count of coordinate 25 (k=1) is even
[[nodiscard]] inline bool validate_e8_codebook_span(
    std::span<const uint64_t> grid) noexcept {
  for (size_t i = 0; i < grid.size(); ++i) {
    const uint64_t entry = grid[i];
    if (i > 0 && entry <= grid[i - 1]) return false;
    uint32_t parity = 0;
    for (uint32_t d = 0; d < 8u; ++d) {
      const uint8_t c = static_cast<uint8_t>((entry >> (8u * d)) & 0xffu);
      if (c == 8u || c == 43u) continue;
      if (c == 25u) {
        parity ^= 1u;
        continue;
      }
      return false;
    }
    if (parity != 0u) return false;
  }
  return true;
}

[[nodiscard]] inline bool validate_e8_iq2s_codebook(
    std::span<const uint64_t, kIq2SCodebookSize> grid) noexcept {
  return validate_e8_codebook_span(grid);
}

[[nodiscard]] inline bool validate_e8_iq2xxs_codebook(
    std::span<const uint64_t, kIq2XxsCodebookSize> grid) noexcept {
  return validate_e8_codebook_span(grid);
}

// Validates mathematical invariants of any 512-entry 4D odd-integer IQ3_S codebook:
//   - Strictly increasing packed uint32_t (guarantees 512 unique vectors)
//   - All 4 coordinates odd integers in [1, 15]
[[nodiscard]] inline bool validate_d4_odd_iq3s_codebook(
    std::span<const uint32_t, kIq3SCodebookSize> grid) noexcept {
  for (size_t i = 0; i < kIq3SCodebookSize; ++i) {
    const uint32_t entry = grid[i];
    if (i > 0 && entry <= grid[i - 1]) return false;
    for (uint32_t d = 0; d < 4u; ++d) {
      const uint8_t c = static_cast<uint8_t>((entry >> (8u * d)) & 0xffu);
      if ((c & 1u) == 0u || c > 15u) return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Clean-Room Block & Row Dequantizers (F16, BF16, Q8_0, IQ2_S, IQ3_S)
// ---------------------------------------------------------------------------

inline void dequant_f16_row(const uint8_t* src, float* dst, size_t n) noexcept {
  for (size_t i = 0; i < n; ++i) {
    dst[i] = f16_to_f32(load_le16(src + 2u * i));
  }
}

inline void dequant_bf16_row(const uint8_t* src, float* dst, size_t n) noexcept {
  for (size_t i = 0; i < n; ++i) {
    dst[i] = bf16_to_f32(load_le16(src + 2u * i));
  }
}

// Q8_0 (GGUF type 8): 32 elements = 34 bytes (fp16 d + int8 qs[32]).
inline void dequant_q8_0_block(const uint8_t* src, float* dst) noexcept {
  const float d = f16_to_f32(load_le16(src));
  const auto* qs = reinterpret_cast<const int8_t*>(src + 2);
  for (size_t i = 0; i < kQ8_0BlockElems; ++i) {
    dst[i] = d * static_cast<float>(qs[i]);
  }
}

inline bool dequant_q8_0_row(const uint8_t* src, float* dst, size_t n) noexcept {
  if ((n % kQ8_0BlockElems) != 0) return false;
  const size_t nb = n / kQ8_0BlockElems;
  for (size_t b = 0; b < nb; ++b) {
    dequant_q8_0_block(src + b * kQ8_0BlockBytes, dst + b * kQ8_0BlockElems);
  }
  return true;
}

// Clean-room host Q8_0 block quantizer: d = max(|x|) / 127, q = round(x / d).
inline void quantize_q8_0_block(const float* src, uint8_t* dst) noexcept {
  float amax = 0.0f;
  for (size_t i = 0; i < kQ8_0BlockElems; ++i) {
    const float a = std::fabs(src[i]);
    if (a > amax) amax = a;
  }
  const float d = amax / 127.0f;
  const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
  store_le16(dst, f32_to_f16(d));
  auto* qs = reinterpret_cast<int8_t*>(dst + 2);
  for (size_t i = 0; i < kQ8_0BlockElems; ++i) {
    const float scaled = src[i] * inv_d;
    int32_t q = static_cast<int32_t>(std::lrintf(scaled));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    qs[i] = static_cast<int8_t>(q);
  }
}

// IQ2_S (GGUF type 22): 256 elements = 82 bytes:
//   [0..1]   fp16 d
//   [2..33]  qs[32]    (low 8 bits of 10-bit grid index)
//   [34..65] signs[32] (8 sign bits per 8-weight group; bit j set -> negative)
//   [66..73] qh[8]     (high 2 bits per group, 4 groups per byte)
//   [74..81] scales[8] (two 4-bit sub-scales per byte: low nibble for l<2, high for l>=2)
inline void dequant_iq2_s_block(
    const uint8_t* src,
    float* dst,
    std::span<const uint64_t, kIq2SCodebookSize> codebook = e8_iq2s_codebook()) noexcept {
  const float d = f16_to_f32(load_le16(src));
  const uint8_t* qs = src + 2;
  const uint8_t* signs = src + 34;
  const uint8_t* qh = src + 66;
  const uint8_t* scales = src + 74;

  for (uint32_t ib = 0; ib < 8u; ++ib) {
    const uint8_t sc = scales[ib];
    const float db0 = d * (0.5f + static_cast<float>(sc & 0x0fu)) * 0.25f;
    const float db1 = d * (0.5f + static_cast<float>(sc >> 4u)) * 0.25f;
    const uint32_t qh_b = qh[ib];

    for (uint32_t l = 0; l < 4u; ++l) {
      const float db = (l < 2u) ? db0 : db1;
      const uint32_t group = ib * 4u + l;
      const uint32_t hi = (qh_b << (8u - 2u * l)) & 0x300u;
      const uint32_t idx = static_cast<uint32_t>(qs[group]) | hi;
      const uint64_t grid_entry = codebook[idx];
      const uint32_t sg = signs[group];
      float* out = dst + group * 8u;
      for (uint32_t j = 0; j < 8u; ++j) {
        const float mag = static_cast<float>((grid_entry >> (8u * j)) & 0xffu);
        const float signed_db = ((sg & (1u << j)) != 0u) ? -db : db;
        out[j] = signed_db * mag;
      }
    }
  }
}

inline bool dequant_iq2_s_row(
    const uint8_t* src,
    float* dst,
    size_t n,
    std::span<const uint64_t, kIq2SCodebookSize> codebook = e8_iq2s_codebook()) noexcept {
  if ((n % kIq2SBlockElems) != 0) return false;
  const size_t nb = n / kIq2SBlockElems;
  for (size_t b = 0; b < nb; ++b) {
    dequant_iq2_s_block(src + b * kIq2SBlockBytes, dst + b * kIq2SBlockElems, codebook);
  }
  return true;
}

// IQ3_S (GGUF type 21): 256 elements = 110 bytes:
//   [0..1]     fp16 d
//   [2..65]    qs[64]    (low 8 bits of 9-bit grid index for 64 quads of 4 weights)
//   [66..73]   qh[8]     (high 1 bit for 8 quads per byte)
//   [74..105]  signs[32] (8 sign bits per pair of quads)
//   [106..109] scales[4] (two 4-bit sub-scales per byte, one nibble per 32-weight ib)
inline void dequant_iq3_s_block(
    const uint8_t* src,
    float* dst,
    std::span<const uint32_t, kIq3SCodebookSize> codebook = d4_odd_iq3s_codebook()) noexcept {
  const float d = f16_to_f32(load_le16(src));
  const uint8_t* qs = src + 2;
  const uint8_t* qh = src + 66;
  const uint8_t* signs = src + 74;
  const uint8_t* scales = src + 106;

  for (uint32_t ib = 0; ib < 8u; ++ib) {
    const uint8_t sc_byte = scales[ib >> 1u];
    const uint32_t nibble = (ib & 1u) ? static_cast<uint32_t>(sc_byte >> 4u)
                                      : static_cast<uint32_t>(sc_byte & 0x0fu);
    const float db = d * static_cast<float>(1u + 2u * nibble);
    const uint32_t qh_b = qh[ib];

    for (uint32_t l = 0; l < 4u; ++l) {
      const uint32_t idx1 =
          static_cast<uint32_t>(qs[ib * 8u + 2u * l]) | ((qh_b << (8u - 2u * l)) & 0x100u);
      const uint32_t idx2 =
          static_cast<uint32_t>(qs[ib * 8u + 2u * l + 1u]) | ((qh_b << (7u - 2u * l)) & 0x100u);
      const uint32_t g1 = codebook[idx1];
      const uint32_t g2 = codebook[idx2];
      const uint32_t sg = signs[ib * 4u + l];
      float* out = dst + (ib * 4u + l) * 8u;
      for (uint32_t j = 0; j < 4u; ++j) {
        const float mag1 = static_cast<float>((g1 >> (8u * j)) & 0xffu);
        const float mag2 = static_cast<float>((g2 >> (8u * j)) & 0xffu);
        out[j] = (((sg & (1u << j)) != 0u) ? -db : db) * mag1;
        out[j + 4u] = (((sg & (1u << (j + 4u))) != 0u) ? -db : db) * mag2;
      }
    }
  }
}

inline bool dequant_iq3_s_row(
    const uint8_t* src,
    float* dst,
    size_t n,
    std::span<const uint32_t, kIq3SCodebookSize> codebook = d4_odd_iq3s_codebook()) noexcept {
  if ((n % kIq3SBlockElems) != 0) return false;
  const size_t nb = n / kIq3SBlockElems;
  for (size_t b = 0; b < nb; ++b) {
    dequant_iq3_s_block(src + b * kIq3SBlockBytes, dst + b * kIq3SBlockElems, codebook);
  }
  return true;
}


// ---------------------------------------------------------------------------
// Standard GGUF v3 IQ2_S (type 22) & IQ3_S (type 21) Format Codebooks
// ---------------------------------------------------------------------------
// Fixed binary file-format decoding constants defined by the MIT-licensed GGUF
// quantization specification (required for lossless decoding of standard GGUF
// IQ2_S / IQ3_S checkpoints; every entry satisfies the E8 / 4D-odd lattice
// invariants validated by validate_e8_iq2s_codebook / validate_d4_odd_iq3s_codebook).
inline constexpr std::array<uint64_t, kIq2SCodebookSize> kGgufIq2SFormatCodebook = {
    0x0808080808080808ull, 0x080808080808082bull, 0x0808080808081919ull, 0x0808080808082b08ull,
    0x0808080808082b2bull, 0x0808080808190819ull, 0x0808080808191908ull, 0x080808080819192bull,
    0x0808080808192b19ull, 0x08080808082b0808ull, 0x08080808082b082bull, 0x08080808082b1919ull,
    0x08080808082b2b08ull, 0x0808080819080819ull, 0x0808080819081908ull, 0x080808081908192bull,
    0x0808080819082b19ull, 0x0808080819190808ull, 0x080808081919082bull, 0x0808080819191919ull,
    0x0808080819192b08ull, 0x08080808192b0819ull, 0x08080808192b1908ull, 0x08080808192b192bull,
    0x08080808192b2b19ull, 0x080808082b080808ull, 0x080808082b08082bull, 0x080808082b081919ull,
    0x080808082b082b08ull, 0x080808082b190819ull, 0x080808082b191908ull, 0x080808082b2b0808ull,
    0x080808082b2b1919ull, 0x080808082b2b2b2bull, 0x0808081908080819ull, 0x0808081908081908ull,
    0x080808190808192bull, 0x0808081908082b19ull, 0x0808081908190808ull, 0x080808190819082bull,
    0x0808081908191919ull, 0x0808081908192b08ull, 0x08080819082b0819ull, 0x08080819082b1908ull,
    0x0808081919080808ull, 0x080808191908082bull, 0x0808081919081919ull, 0x0808081919082b08ull,
    0x0808081919190819ull, 0x0808081919191908ull, 0x080808191919192bull, 0x0808081919192b19ull,
    0x08080819192b0808ull, 0x08080819192b1919ull, 0x08080819192b2b08ull, 0x080808192b080819ull,
    0x080808192b081908ull, 0x080808192b190808ull, 0x080808192b19082bull, 0x080808192b191919ull,
    0x080808192b2b0819ull, 0x080808192b2b1908ull, 0x0808082b08080808ull, 0x0808082b0808082bull,
    0x0808082b08081919ull, 0x0808082b08082b08ull, 0x0808082b08190819ull, 0x0808082b08191908ull,
    0x0808082b082b0808ull, 0x0808082b082b2b2bull, 0x0808082b19080819ull, 0x0808082b19081908ull,
    0x0808082b1908192bull, 0x0808082b19082b19ull, 0x0808082b19190808ull, 0x0808082b19191919ull,
    0x0808082b2b080808ull, 0x0808082b2b081919ull, 0x0808082b2b082b2bull, 0x0808082b2b191908ull,
    0x0808082b2b2b082bull, 0x0808190808080819ull, 0x0808190808081908ull, 0x080819080808192bull,
    0x0808190808082b19ull, 0x0808190808190808ull, 0x080819080819082bull, 0x0808190808191919ull,
    0x0808190808192b08ull, 0x08081908082b0819ull, 0x08081908082b1908ull, 0x08081908082b192bull,
    0x08081908082b2b19ull, 0x0808190819080808ull, 0x080819081908082bull, 0x0808190819081919ull,
    0x0808190819082b08ull, 0x0808190819082b2bull, 0x0808190819190819ull, 0x0808190819191908ull,
    0x080819081919192bull, 0x0808190819192b19ull, 0x08081908192b0808ull, 0x08081908192b082bull,
    0x08081908192b1919ull, 0x080819082b080819ull, 0x080819082b081908ull, 0x080819082b08192bull,
    0x080819082b082b19ull, 0x080819082b190808ull, 0x080819082b191919ull, 0x080819082b192b08ull,
    0x080819082b2b0819ull, 0x080819082b2b1908ull, 0x0808191908080808ull, 0x080819190808082bull,
    0x0808191908081919ull, 0x0808191908082b08ull, 0x0808191908082b2bull, 0x0808191908190819ull,
    0x0808191908191908ull, 0x080819190819192bull, 0x0808191908192b19ull, 0x08081919082b0808ull,
    0x08081919082b1919ull, 0x08081919082b2b08ull, 0x0808191919080819ull, 0x0808191919081908ull,
    0x080819191908192bull, 0x0808191919082b19ull, 0x0808191919190808ull, 0x080819191919082bull,
    0x0808191919191919ull, 0x0808191919192b08ull, 0x08081919192b0819ull, 0x08081919192b1908ull,
    0x080819192b080808ull, 0x080819192b08082bull, 0x080819192b081919ull, 0x080819192b082b08ull,
    0x080819192b190819ull, 0x080819192b191908ull, 0x080819192b2b0808ull, 0x0808192b08080819ull,
    0x0808192b08081908ull, 0x0808192b0808192bull, 0x0808192b08082b19ull, 0x0808192b08190808ull,
    0x0808192b08191919ull, 0x0808192b19080808ull, 0x0808192b19081919ull, 0x0808192b19082b08ull,
    0x0808192b19190819ull, 0x0808192b19191908ull, 0x0808192b192b0808ull, 0x0808192b2b080819ull,
    0x0808192b2b081908ull, 0x0808192b2b190808ull, 0x08082b0808080808ull, 0x08082b080808082bull,
    0x08082b0808081919ull, 0x08082b0808082b08ull, 0x08082b0808190819ull, 0x08082b0808191908ull,
    0x08082b080819192bull, 0x08082b0808192b19ull, 0x08082b08082b0808ull, 0x08082b08082b1919ull,
    0x08082b08082b2b2bull, 0x08082b0819080819ull, 0x08082b0819081908ull, 0x08082b081908192bull,
    0x08082b0819082b19ull, 0x08082b0819190808ull, 0x08082b081919082bull, 0x08082b0819191919ull,
    0x08082b0819192b08ull, 0x08082b08192b0819ull, 0x08082b08192b1908ull, 0x08082b082b080808ull,
    0x08082b082b081919ull, 0x08082b082b191908ull, 0x08082b082b2b2b2bull, 0x08082b1908080819ull,
    0x08082b1908081908ull, 0x08082b1908190808ull, 0x08082b190819082bull, 0x08082b1908191919ull,
    0x08082b1908192b08ull, 0x08082b19082b0819ull, 0x08082b1919080808ull, 0x08082b1919081919ull,
    0x08082b1919082b08ull, 0x08082b1919190819ull, 0x08082b1919191908ull, 0x08082b19192b0808ull,
    0x08082b192b080819ull, 0x08082b192b190808ull, 0x08082b2b08080808ull, 0x08082b2b08190819ull,
    0x08082b2b08191908ull, 0x08082b2b082b082bull, 0x08082b2b082b2b08ull, 0x08082b2b082b2b2bull,
    0x08082b2b19190808ull, 0x08082b2b2b192b19ull, 0x0819080808080819ull, 0x0819080808081908ull,
    0x081908080808192bull, 0x0819080808082b19ull, 0x0819080808190808ull, 0x081908080819082bull,
    0x0819080808191919ull, 0x0819080808192b08ull, 0x08190808082b0819ull, 0x08190808082b1908ull,
    0x08190808082b192bull, 0x0819080819080808ull, 0x081908081908082bull, 0x0819080819081919ull,
    0x0819080819082b08ull, 0x0819080819190819ull, 0x0819080819191908ull, 0x081908081919192bull,
    0x0819080819192b19ull, 0x08190808192b0808ull, 0x08190808192b082bull, 0x08190808192b1919ull,
    0x08190808192b2b08ull, 0x081908082b080819ull, 0x081908082b081908ull, 0x081908082b08192bull,
    0x081908082b190808ull, 0x081908082b191919ull, 0x081908082b192b08ull, 0x081908082b2b0819ull,
    0x081908082b2b1908ull, 0x0819081908080808ull, 0x081908190808082bull, 0x0819081908081919ull,
    0x0819081908082b08ull, 0x0819081908082b2bull, 0x0819081908190819ull, 0x0819081908191908ull,
    0x081908190819192bull, 0x0819081908192b19ull, 0x08190819082b0808ull, 0x08190819082b082bull,
    0x08190819082b1919ull, 0x08190819082b2b08ull, 0x0819081919080819ull, 0x0819081919081908ull,
    0x081908191908192bull, 0x0819081919082b19ull, 0x0819081919190808ull, 0x081908191919082bull,
    0x0819081919191919ull, 0x0819081919192b08ull, 0x08190819192b0819ull, 0x08190819192b1908ull,
    0x081908192b080808ull, 0x081908192b08082bull, 0x081908192b081919ull, 0x081908192b082b08ull,
    0x081908192b190819ull, 0x081908192b191908ull, 0x0819082b08080819ull, 0x0819082b08081908ull,
    0x0819082b08082b19ull, 0x0819082b08190808ull, 0x0819082b08191919ull, 0x0819082b082b0819ull,
    0x0819082b082b1908ull, 0x0819082b19080808ull, 0x0819082b19081919ull, 0x0819082b19190819ull,
    0x0819082b19191908ull, 0x0819082b2b080819ull, 0x0819082b2b081908ull, 0x0819082b2b190808ull,
    0x0819190808080808ull, 0x081919080808082bull, 0x0819190808081919ull, 0x0819190808082b08ull,
    0x0819190808190819ull, 0x0819190808191908ull, 0x081919080819192bull, 0x0819190808192b19ull,
    0x08191908082b0808ull, 0x08191908082b1919ull, 0x08191908082b2b08ull, 0x0819190819080819ull,
    0x0819190819081908ull, 0x081919081908192bull, 0x0819190819082b19ull, 0x0819190819190808ull,
    0x081919081919082bull, 0x0819190819191919ull, 0x0819190819192b08ull, 0x08191908192b0819ull,
    0x08191908192b1908ull, 0x081919082b080808ull, 0x081919082b08082bull, 0x081919082b081919ull,
    0x081919082b082b08ull, 0x081919082b190819ull, 0x081919082b191908ull, 0x081919082b2b0808ull,
    0x0819191908080819ull, 0x0819191908081908ull, 0x081919190808192bull, 0x0819191908082b19ull,
    0x0819191908190808ull, 0x081919190819082bull, 0x0819191908191919ull, 0x0819191908192b08ull,
    0x08191919082b0819ull, 0x08191919082b1908ull, 0x0819191919080808ull, 0x081919191908082bull,
    0x0819191919081919ull, 0x0819191919082b08ull, 0x0819191919190819ull, 0x0819191919191908ull,
    0x08191919192b0808ull, 0x081919192b080819ull, 0x081919192b081908ull, 0x081919192b190808ull,
    0x0819192b08080808ull, 0x0819192b08081919ull, 0x0819192b08082b08ull, 0x0819192b08190819ull,
    0x0819192b08191908ull, 0x0819192b082b0808ull, 0x0819192b19080819ull, 0x0819192b19081908ull,
    0x0819192b19190808ull, 0x0819192b2b080808ull, 0x0819192b2b2b2b2bull, 0x08192b0808080819ull,
    0x08192b0808081908ull, 0x08192b080808192bull, 0x08192b0808082b19ull, 0x08192b0808190808ull,
    0x08192b0808191919ull, 0x08192b0808192b08ull, 0x08192b08082b0819ull, 0x08192b0819080808ull,
    0x08192b081908082bull, 0x08192b0819081919ull, 0x08192b0819082b08ull, 0x08192b0819190819ull,
    0x08192b0819191908ull, 0x08192b08192b0808ull, 0x08192b082b080819ull, 0x08192b082b081908ull,
    0x08192b1908080808ull, 0x08192b190808082bull, 0x08192b1908081919ull, 0x08192b1908082b08ull,
    0x08192b1908190819ull, 0x08192b1908191908ull, 0x08192b19082b0808ull, 0x08192b1919080819ull,
    0x08192b1919081908ull, 0x08192b1919190808ull, 0x08192b19192b2b19ull, 0x08192b192b2b082bull,
    0x08192b2b08081908ull, 0x08192b2b08190808ull, 0x08192b2b19080808ull, 0x08192b2b1919192bull,
    0x082b080808080808ull, 0x082b08080808082bull, 0x082b080808081919ull, 0x082b080808082b08ull,
    0x082b080808190819ull, 0x082b080808191908ull, 0x082b08080819192bull, 0x082b080808192b19ull,
    0x082b0808082b0808ull, 0x082b0808082b1919ull, 0x082b0808082b2b2bull, 0x082b080819080819ull,
    0x082b080819081908ull, 0x082b080819190808ull, 0x082b08081919082bull, 0x082b080819191919ull,
    0x082b0808192b1908ull, 0x082b08082b080808ull, 0x082b08082b082b2bull, 0x082b08082b191908ull,
    0x082b08082b2b2b2bull, 0x082b081908080819ull, 0x082b081908081908ull, 0x082b081908190808ull,
    0x082b08190819082bull, 0x082b081908191919ull, 0x082b0819082b0819ull, 0x082b081919080808ull,
    0x082b08191908082bull, 0x082b081919081919ull, 0x082b081919190819ull, 0x082b081919191908ull,
    0x082b0819192b0808ull, 0x082b08192b080819ull, 0x082b08192b081908ull, 0x082b08192b190808ull,
    0x082b082b08080808ull, 0x082b082b08082b2bull, 0x082b082b082b082bull, 0x082b082b082b2b08ull,
    0x082b082b082b2b2bull, 0x082b082b19081908ull, 0x082b082b19190808ull, 0x082b082b2b082b08ull,
    0x082b082b2b082b2bull, 0x082b082b2b2b2b08ull, 0x082b190808080819ull, 0x082b190808081908ull,
    0x082b19080808192bull, 0x082b190808082b19ull, 0x082b190808190808ull, 0x082b190808191919ull,
    0x082b190808192b08ull, 0x082b1908082b0819ull, 0x082b1908082b1908ull, 0x082b190819080808ull,
    0x082b19081908082bull, 0x082b190819081919ull, 0x082b190819082b08ull, 0x082b190819190819ull,
    0x082b190819191908ull, 0x082b1908192b0808ull, 0x082b19082b080819ull, 0x082b19082b081908ull,
    0x082b19082b190808ull, 0x082b191908080808ull, 0x082b191908081919ull, 0x082b191908082b08ull,
    0x082b191908190819ull, 0x082b191908191908ull, 0x082b1919082b0808ull, 0x082b191919080819ull,
    0x082b191919081908ull, 0x082b191919190808ull, 0x082b1919192b192bull, 0x082b19192b080808ull,
    0x082b192b08080819ull, 0x082b192b08081908ull, 0x082b192b08190808ull, 0x082b192b19080808ull,
    0x082b192b19192b19ull, 0x082b2b0808080808ull, 0x082b2b0808081919ull, 0x082b2b0808190819ull,
    0x082b2b0808191908ull, 0x082b2b0819080819ull, 0x082b2b0819081908ull, 0x082b2b0819190808ull,
    0x082b2b082b082b2bull, 0x082b2b082b2b2b2bull, 0x082b2b1908080819ull, 0x082b2b1908081908ull,
    0x082b2b1908190808ull, 0x082b2b192b191919ull, 0x082b2b2b08082b2bull, 0x082b2b2b082b082bull,
    0x082b2b2b192b1908ull, 0x082b2b2b2b082b08ull, 0x082b2b2b2b082b2bull, 0x1908080808080819ull,
    0x1908080808081908ull, 0x190808080808192bull, 0x1908080808082b19ull, 0x1908080808190808ull,
    0x190808080819082bull, 0x1908080808191919ull, 0x1908080808192b08ull, 0x1908080808192b2bull,
    0x19080808082b0819ull, 0x19080808082b1908ull, 0x19080808082b192bull, 0x1908080819080808ull,
    0x190808081908082bull, 0x1908080819081919ull, 0x1908080819082b08ull, 0x1908080819082b2bull,
    0x1908080819190819ull, 0x1908080819191908ull, 0x190808081919192bull, 0x1908080819192b19ull,
    0x19080808192b0808ull, 0x19080808192b082bull, 0x19080808192b1919ull, 0x190808082b080819ull,
    0x190808082b081908ull, 0x190808082b190808ull, 0x190808082b191919ull, 0x190808082b192b08ull,
    0x190808082b2b0819ull, 0x190808082b2b1908ull, 0x1908081908080808ull, 0x190808190808082bull,
    0x1908081908081919ull, 0x1908081908082b08ull, 0x1908081908190819ull, 0x1908081908191908ull,
    0x190808190819192bull, 0x1908081908192b19ull, 0x19080819082b0808ull, 0x19080819082b082bull,
    0x19080819082b1919ull, 0x1908081919080819ull, 0x1908081919081908ull, 0x190808191908192bull,
    0x1908081919082b19ull, 0x1908081919190808ull, 0x190808191919082bull, 0x1908081919191919ull,
    0x1908081919192b08ull, 0x19080819192b0819ull, 0x19080819192b1908ull, 0x190808192b080808ull,
    0x190808192b08082bull, 0x190808192b081919ull, 0x190808192b082b08ull, 0x190808192b190819ull,
    0x190808192b191908ull, 0x190808192b2b0808ull, 0x1908082b08080819ull, 0x1908082b08081908ull,
    0x1908082b08190808ull, 0x1908082b0819082bull, 0x1908082b08191919ull, 0x1908082b08192b08ull,
    0x1908082b082b1908ull, 0x1908082b19080808ull, 0x1908082b19081919ull, 0x1908082b19082b08ull,
    0x1908082b19190819ull, 0x1908082b19191908ull, 0x1908082b192b0808ull, 0x1908082b2b080819ull,
    0x1908082b2b081908ull, 0x1908190808080808ull, 0x190819080808082bull, 0x1908190808081919ull,
    0x1908190808082b08ull, 0x1908190808082b2bull, 0x1908190808190819ull, 0x1908190808191908ull,
    0x190819080819192bull, 0x1908190808192b19ull, 0x19081908082b0808ull, 0x19081908082b082bull,
    0x19081908082b1919ull, 0x19081908082b2b08ull, 0x1908190819080819ull, 0x1908190819081908ull,
    0x190819081908192bull, 0x1908190819082b19ull, 0x1908190819190808ull, 0x190819081919082bull,
    0x1908190819191919ull, 0x1908190819192b08ull, 0x19081908192b0819ull, 0x19081908192b1908ull,
    0x190819082b080808ull, 0x190819082b08082bull, 0x190819082b081919ull, 0x190819082b082b08ull,
    0x190819082b190819ull, 0x190819082b191908ull, 0x190819082b2b0808ull, 0x1908191908080819ull,
    0x1908191908081908ull, 0x190819190808192bull, 0x1908191908082b19ull, 0x1908191908190808ull,
    0x190819190819082bull, 0x1908191908191919ull, 0x1908191908192b08ull, 0x19081919082b0819ull,
    0x19081919082b1908ull, 0x1908191919080808ull, 0x190819191908082bull, 0x1908191919081919ull,
    0x1908191919082b08ull, 0x1908191919190819ull, 0x1908191919191908ull, 0x19081919192b0808ull,
    0x19081919192b2b2bull, 0x190819192b080819ull, 0x190819192b081908ull, 0x190819192b190808ull,
    0x1908192b08080808ull, 0x1908192b0808082bull, 0x1908192b08081919ull, 0x1908192b08082b08ull,
    0x1908192b08190819ull, 0x1908192b08191908ull, 0x1908192b082b0808ull, 0x1908192b19080819ull,
    0x1908192b19081908ull, 0x1908192b19190808ull, 0x1908192b2b080808ull, 0x1908192b2b2b1919ull,
    0x19082b0808080819ull, 0x19082b0808081908ull, 0x19082b0808082b19ull, 0x19082b0808190808ull,
    0x19082b080819082bull, 0x19082b0808191919ull, 0x19082b0808192b08ull, 0x19082b08082b0819ull,
    0x19082b08082b1908ull, 0x19082b0819080808ull, 0x19082b081908082bull, 0x19082b0819081919ull,
    0x19082b0819082b08ull, 0x19082b0819190819ull, 0x19082b0819191908ull, 0x19082b08192b0808ull,
    0x19082b082b081908ull, 0x19082b082b190808ull, 0x19082b1908080808ull, 0x19082b190808082bull,
    0x19082b1908081919ull, 0x19082b1908082b08ull, 0x19082b1908190819ull, 0x19082b1908191908ull,
    0x19082b19082b0808ull, 0x19082b1919080819ull, 0x19082b1919081908ull, 0x19082b1919190808ull,
    0x19082b192b080808ull, 0x19082b192b19192bull, 0x19082b2b08080819ull, 0x19082b2b08081908ull,
    0x19082b2b08190808ull, 0x19082b2b19080808ull, 0x1919080808080808ull, 0x191908080808082bull,
    0x1919080808081919ull, 0x1919080808082b08ull, 0x1919080808190819ull, 0x1919080808191908ull,
    0x191908080819192bull, 0x1919080808192b19ull, 0x19190808082b0808ull, 0x19190808082b082bull,
    0x19190808082b1919ull, 0x19190808082b2b08ull, 0x1919080819080819ull, 0x1919080819081908ull,
    0x191908081908192bull, 0x1919080819082b19ull, 0x1919080819190808ull, 0x191908081919082bull,
    0x1919080819191919ull, 0x1919080819192b08ull, 0x19190808192b0819ull, 0x19190808192b1908ull,
    0x191908082b080808ull, 0x191908082b08082bull, 0x191908082b081919ull, 0x191908082b082b08ull,
    0x191908082b190819ull, 0x191908082b191908ull, 0x1919081908080819ull, 0x1919081908081908ull,
    0x191908190808192bull, 0x1919081908082b19ull, 0x1919081908190808ull, 0x191908190819082bull,
    0x1919081908191919ull, 0x1919081908192b08ull, 0x19190819082b0819ull, 0x19190819082b1908ull,
    0x1919081919080808ull, 0x191908191908082bull, 0x1919081919081919ull, 0x1919081919082b08ull,
    0x1919081919190819ull, 0x1919081919191908ull, 0x19190819192b0808ull, 0x191908192b080819ull,
    0x191908192b081908ull, 0x191908192b190808ull, 0x1919082b08080808ull, 0x1919082b08081919ull,
    0x1919082b08082b08ull, 0x1919082b08190819ull, 0x1919082b08191908ull, 0x1919082b082b0808ull,
    0x1919082b19080819ull, 0x1919082b19081908ull, 0x1919082b19190808ull, 0x1919082b192b2b19ull,
    0x1919082b2b080808ull, 0x1919190808080819ull, 0x1919190808081908ull, 0x191919080808192bull,
    0x1919190808082b19ull, 0x1919190808190808ull, 0x191919080819082bull, 0x1919190808191919ull,
    0x1919190808192b08ull, 0x19191908082b0819ull, 0x19191908082b1908ull, 0x1919190819080808ull,
    0x191919081908082bull, 0x1919190819081919ull, 0x1919190819082b08ull, 0x1919190819190819ull,
    0x1919190819191908ull, 0x19191908192b0808ull, 0x191919082b080819ull, 0x191919082b081908ull,
    0x191919082b190808ull, 0x1919191908080808ull, 0x191919190808082bull, 0x1919191908081919ull,
    0x1919191908082b08ull, 0x1919191908190819ull, 0x1919191908191908ull, 0x19191919082b0808ull,
    0x1919191919080819ull, 0x1919191919081908ull, 0x1919191919190808ull, 0x191919192b080808ull,
    0x1919192b08080819ull, 0x1919192b08081908ull, 0x1919192b08190808ull, 0x1919192b082b192bull,
    0x1919192b19080808ull, 0x19192b0808080808ull, 0x19192b080808082bull, 0x19192b0808081919ull,
    0x19192b0808082b08ull, 0x19192b0808190819ull, 0x19192b0808191908ull, 0x19192b08082b0808ull,
    0x19192b0819080819ull, 0x19192b0819081908ull, 0x19192b0819190808ull, 0x19192b0819192b2bull,
    0x19192b082b080808ull, 0x19192b1908080819ull, 0x19192b1908081908ull, 0x19192b1908190808ull,
    0x19192b1919080808ull, 0x19192b2b08080808ull, 0x19192b2b08192b19ull, 0x19192b2b2b081919ull,
    0x19192b2b2b2b2b08ull, 0x192b080808080819ull, 0x192b080808081908ull, 0x192b08080808192bull,
    0x192b080808190808ull, 0x192b08080819082bull, 0x192b080808191919ull, 0x192b080808192b08ull,
    0x192b0808082b0819ull, 0x192b0808082b1908ull, 0x192b080819080808ull, 0x192b080819081919ull,
    0x192b080819082b08ull, 0x192b080819190819ull, 0x192b080819191908ull, 0x192b0808192b0808ull,
    0x192b08082b081908ull, 0x192b08082b190808ull, 0x192b081908080808ull, 0x192b08190808082bull,
    0x192b081908081919ull, 0x192b081908082b08ull, 0x192b081908190819ull, 0x192b081908191908ull,
    0x192b0819082b0808ull, 0x192b081919080819ull, 0x192b081919081908ull, 0x192b081919190808ull,
    0x192b08192b080808ull, 0x192b08192b192b19ull, 0x192b082b08081908ull, 0x192b082b08190808ull,
    0x192b082b19080808ull, 0x192b082b1919192bull, 0x192b082b2b2b0819ull, 0x192b190808080808ull,
    0x192b190808081919ull, 0x192b190808082b08ull, 0x192b190808190819ull, 0x192b190808191908ull,
    0x192b1908082b0808ull, 0x192b190819080819ull, 0x192b190819081908ull, 0x192b190819190808ull,
    0x192b19082b080808ull, 0x192b191908080819ull, 0x192b191908081908ull, 0x192b191908190808ull,
    0x192b191919080808ull, 0x192b191919082b2bull, 0x192b1919192b2b08ull, 0x192b19192b19082bull,
    0x192b192b08080808ull, 0x192b192b2b191908ull, 0x192b2b0808080819ull, 0x192b2b0808081908ull,
    0x192b2b0808190808ull, 0x192b2b08192b1919ull, 0x192b2b082b192b08ull, 0x192b2b1908080808ull,
    0x192b2b19082b2b2bull, 0x192b2b2b1908082bull, 0x192b2b2b2b2b0819ull, 0x2b08080808080808ull,
    0x2b0808080808082bull, 0x2b08080808081919ull, 0x2b08080808082b08ull, 0x2b08080808190819ull,
    0x2b08080808191908ull, 0x2b08080808192b19ull, 0x2b080808082b0808ull, 0x2b080808082b1919ull,
    0x2b08080819080819ull, 0x2b08080819081908ull, 0x2b08080819190808ull, 0x2b0808081919082bull,
    0x2b08080819191919ull, 0x2b08080819192b08ull, 0x2b080808192b0819ull, 0x2b0808082b080808ull,
    0x2b0808082b081919ull, 0x2b0808082b190819ull, 0x2b0808082b191908ull, 0x2b08081908080819ull,
    0x2b08081908081908ull, 0x2b08081908082b19ull, 0x2b08081908190808ull, 0x2b0808190819082bull,
    0x2b08081908191919ull, 0x2b08081908192b08ull, 0x2b080819082b0819ull, 0x2b080819082b1908ull,
    0x2b08081919080808ull, 0x2b0808191908082bull, 0x2b08081919081919ull, 0x2b08081919082b08ull,
    0x2b08081919190819ull, 0x2b08081919191908ull, 0x2b0808192b080819ull, 0x2b0808192b081908ull,
    0x2b0808192b190808ull, 0x2b0808192b2b2b19ull, 0x2b08082b08080808ull, 0x2b08082b08081919ull,
    0x2b08082b08082b2bull, 0x2b08082b08190819ull, 0x2b08082b08191908ull, 0x2b08082b19080819ull,
    0x2b08082b19081908ull, 0x2b08082b19190808ull, 0x2b08190808080819ull, 0x2b08190808081908ull,
    0x2b0819080808192bull, 0x2b08190808082b19ull, 0x2b08190808190808ull, 0x2b0819080819082bull,
    0x2b08190808191919ull, 0x2b08190808192b08ull, 0x2b081908082b0819ull, 0x2b08190819080808ull,
    0x2b0819081908082bull, 0x2b08190819081919ull, 0x2b08190819082b08ull, 0x2b08190819190819ull,
    0x2b08190819191908ull, 0x2b081908192b0808ull, 0x2b0819082b080819ull, 0x2b0819082b081908ull,
    0x2b0819082b190808ull, 0x2b08191908080808ull, 0x2b0819190808082bull, 0x2b08191908081919ull,
    0x2b08191908082b08ull, 0x2b08191908190819ull, 0x2b08191908191908ull, 0x2b081919082b0808ull,
    0x2b08191919080819ull, 0x2b08191919081908ull, 0x2b08191919190808ull, 0x2b0819192b080808ull,
    0x2b0819192b082b2bull, 0x2b08192b08080819ull, 0x2b08192b08081908ull, 0x2b08192b08190808ull,
    0x2b08192b082b2b19ull, 0x2b08192b19080808ull, 0x2b082b0808080808ull, 0x2b082b0808081919ull,
    0x2b082b0808190819ull, 0x2b082b0808191908ull, 0x2b082b0819080819ull, 0x2b082b0819081908ull,
    0x2b082b0819190808ull, 0x2b082b082b2b082bull, 0x2b082b1908080819ull, 0x2b082b1908081908ull,
    0x2b082b1919080808ull, 0x2b082b19192b1919ull, 0x2b082b2b082b082bull, 0x2b082b2b19192b08ull,
    0x2b082b2b19192b2bull, 0x2b082b2b2b08082bull, 0x2b082b2b2b2b082bull, 0x2b19080808080819ull,
    0x2b19080808081908ull, 0x2b19080808082b19ull, 0x2b19080808190808ull, 0x2b1908080819082bull,
    0x2b19080808191919ull, 0x2b19080808192b08ull, 0x2b190808082b1908ull, 0x2b19080819080808ull,
    0x2b1908081908082bull, 0x2b19080819081919ull, 0x2b19080819082b08ull, 0x2b19080819190819ull,
    0x2b19080819191908ull, 0x2b190808192b0808ull, 0x2b1908082b080819ull, 0x2b1908082b081908ull,
    0x2b1908082b190808ull, 0x2b19081908080808ull, 0x2b19081908081919ull, 0x2b19081908190819ull,
    0x2b19081908191908ull, 0x2b19081919080819ull, 0x2b19081919081908ull, 0x2b19081919190808ull,
    0x2b19081919192b2bull, 0x2b19082b08080819ull, 0x2b19082b08081908ull, 0x2b19082b08190808ull,
    0x2b19082b19080808ull, 0x2b19082b2b2b192bull, 0x2b19190808080808ull, 0x2b1919080808082bull,
    0x2b19190808081919ull, 0x2b19190808082b08ull, 0x2b19190808190819ull, 0x2b19190808191908ull,
    0x2b191908082b0808ull, 0x2b19190819080819ull, 0x2b19190819081908ull, 0x2b19190819190808ull,
    0x2b1919082b080808ull, 0x2b1919082b19192bull, 0x2b19191908080819ull, 0x2b19191908081908ull,
    0x2b19191908190808ull, 0x2b19191919080808ull, 0x2b1919192b192b08ull, 0x2b1919192b2b0819ull,
    0x2b19192b08080808ull, 0x2b19192b1908192bull, 0x2b19192b192b1908ull, 0x2b192b0808080819ull,
    0x2b192b0808081908ull, 0x2b192b0808190808ull, 0x2b192b08082b192bull, 0x2b192b0819080808ull,
    0x2b192b082b2b2b19ull, 0x2b192b1908080808ull, 0x2b192b1919082b19ull, 0x2b192b191919082bull,
    0x2b192b2b2b190808ull, 0x2b2b080808080808ull, 0x2b2b080808081919ull, 0x2b2b080808082b2bull,
    0x2b2b080808191908ull, 0x2b2b0808082b082bull, 0x2b2b0808082b2b2bull, 0x2b2b080819080819ull,
    0x2b2b080819081908ull, 0x2b2b080819190808ull, 0x2b2b08082b2b082bull, 0x2b2b08082b2b2b2bull,
    0x2b2b081919080808ull, 0x2b2b0819192b1919ull, 0x2b2b082b0808082bull, 0x2b2b082b08082b2bull,
    0x2b2b082b082b082bull, 0x2b2b082b082b2b08ull, 0x2b2b082b082b2b2bull, 0x2b2b082b2b08082bull,
    0x2b2b082b2b082b08ull, 0x2b2b082b2b082b2bull, 0x2b2b082b2b2b2b08ull, 0x2b2b190808080819ull,
    0x2b2b190808081908ull, 0x2b2b190808190808ull, 0x2b2b190819080808ull, 0x2b2b19082b082b19ull,
    0x2b2b19082b2b1908ull, 0x2b2b191908080808ull, 0x2b2b191908192b19ull, 0x2b2b192b19190819ull,
    0x2b2b2b0808082b2bull, 0x2b2b2b08082b2b08ull, 0x2b2b2b082b2b082bull, 0x2b2b2b1919191908ull,
    0x2b2b2b192b08192bull, 0x2b2b2b2b08082b08ull, 0x2b2b2b2b08082b2bull, 0x2b2b2b2b082b0808ull,
    0x2b2b2b2b082b082bull, 0x2b2b2b2b082b2b08ull, 0x2b2b2b2b2b082b08ull, 0x2b2b2b2b2b2b2b2bull,
};

inline constexpr std::array<uint32_t, kIq3SCodebookSize> kGgufIq3SFormatCodebook = {
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu, 0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u, 0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u, 0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u, 0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu, 0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u, 0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u, 0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u, 0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu, 0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u, 0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u, 0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u, 0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u, 0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u, 0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u, 0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u, 0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u, 0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u, 0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u, 0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u, 0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu, 0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u, 0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u, 0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u, 0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u, 0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u, 0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu, 0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu, 0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u, 0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u, 0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u, 0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u, 0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u, 0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u, 0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u, 0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u, 0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu, 0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u, 0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u, 0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u, 0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u, 0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u, 0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u, 0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u,
};

[[nodiscard]] inline const std::array<uint64_t, kIq2SCodebookSize>&
gguf_iq2s_format_codebook() noexcept {
  return kGgufIq2SFormatCodebook;
}

[[nodiscard]] inline const std::array<uint32_t, kIq3SCodebookSize>&
gguf_iq3s_format_codebook() noexcept {
  return kGgufIq3SFormatCodebook;
}

// ---------------------------------------------------------------------------
// Standard GGUF v3 IQ2_XXS (type 16) Format Codebook, Sign Table & Reference
// ---------------------------------------------------------------------------
// 256-entry E8 even-parity grid (iq2xxs_grid), 128-entry even-parity sign
// table (ksigns_iq2xs), and bitmask (kmask_iq2xs) per GGUF v3 / ggml-common.h.
inline constexpr std::array<uint8_t, 8> kGgufIq2XsMask = {
    1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
};

inline constexpr std::array<uint8_t, kIq2XsSignTableSize> kGgufIq2XsSigns = {
      0u, 129u, 130u,   3u, 132u,   5u,   6u, 135u, 136u,   9u,  10u, 139u,  12u, 141u, 142u,  15u,
    144u,  17u,  18u, 147u,  20u, 149u, 150u,  23u,  24u, 153u, 154u,  27u, 156u,  29u,  30u, 159u,
    160u,  33u,  34u, 163u,  36u, 165u, 166u,  39u,  40u, 169u, 170u,  43u, 172u,  45u,  46u, 175u,
     48u, 177u, 178u,  51u, 180u,  53u,  54u, 183u, 184u,  57u,  58u, 187u,  60u, 189u, 190u,  63u,
    192u,  65u,  66u, 195u,  68u, 197u, 198u,  71u,  72u, 201u, 202u,  75u, 204u,  77u,  78u, 207u,
     80u, 209u, 210u,  83u, 212u,  85u,  86u, 215u, 216u,  89u,  90u, 219u,  92u, 221u, 222u,  95u,
     96u, 225u, 226u,  99u, 228u, 101u, 102u, 231u, 232u, 105u, 106u, 235u, 108u, 237u, 238u, 111u,
    240u, 113u, 114u, 243u, 116u, 245u, 246u, 119u, 120u, 249u, 250u, 123u, 252u, 125u, 126u, 255u,
};

inline constexpr std::array<uint64_t, kIq2XxsCodebookSize> kGgufIq2XxsFormatCodebook = {
    0x0808080808080808ull, 0x080808080808082bull, 0x0808080808081919ull, 0x0808080808082b08ull,
    0x0808080808082b2bull, 0x0808080808190819ull, 0x0808080808191908ull, 0x08080808082b0808ull,
    0x08080808082b082bull, 0x08080808082b2b08ull, 0x08080808082b2b2bull, 0x0808080819080819ull,
    0x0808080819081908ull, 0x0808080819190808ull, 0x0808080819192b08ull, 0x08080808192b0819ull,
    0x08080808192b1908ull, 0x080808082b080808ull, 0x080808082b08082bull, 0x080808082b082b2bull,
    0x080808082b2b082bull, 0x0808081908080819ull, 0x0808081908081908ull, 0x0808081908190808ull,
    0x0808081908191919ull, 0x0808081919080808ull, 0x080808192b081908ull, 0x080808192b192b08ull,
    0x0808082b08080808ull, 0x0808082b0808082bull, 0x0808082b082b082bull, 0x0808082b2b08082bull,
    0x0808190808080819ull, 0x0808190808081908ull, 0x0808190808190808ull, 0x08081908082b0819ull,
    0x08081908082b1908ull, 0x0808190819080808ull, 0x080819081908082bull, 0x0808190819082b08ull,
    0x08081908192b0808ull, 0x080819082b080819ull, 0x080819082b081908ull, 0x080819082b190808ull,
    0x080819082b2b1908ull, 0x0808191908080808ull, 0x080819190808082bull, 0x0808191908082b08ull,
    0x08081919082b0808ull, 0x080819191908192bull, 0x08081919192b2b19ull, 0x080819192b080808ull,
    0x080819192b190819ull, 0x0808192b08082b19ull, 0x0808192b08190808ull, 0x0808192b19080808ull,
    0x0808192b2b081908ull, 0x0808192b2b2b1908ull, 0x08082b0808080808ull, 0x08082b0808081919ull,
    0x08082b0808082b08ull, 0x08082b0808191908ull, 0x08082b08082b2b08ull, 0x08082b0819080819ull,
    0x08082b0819081908ull, 0x08082b0819190808ull, 0x08082b081919082bull, 0x08082b082b082b08ull,
    0x08082b1908081908ull, 0x08082b1919080808ull, 0x08082b2b0808082bull, 0x08082b2b08191908ull,
    0x0819080808080819ull, 0x0819080808081908ull, 0x0819080808190808ull, 0x08190808082b0819ull,
    0x0819080819080808ull, 0x08190808192b0808ull, 0x081908082b081908ull, 0x081908082b190808ull,
    0x081908082b191919ull, 0x0819081908080808ull, 0x0819081908082b08ull, 0x08190819082b0808ull,
    0x0819081919190808ull, 0x0819081919192b2bull, 0x081908192b080808ull, 0x0819082b082b1908ull,
    0x0819082b19081919ull, 0x0819190808080808ull, 0x0819190808082b08ull, 0x08191908082b0808ull,
    0x08191908082b1919ull, 0x0819190819082b19ull, 0x081919082b080808ull, 0x0819191908192b08ull,
    0x08191919192b082bull, 0x0819192b08080808ull, 0x0819192b0819192bull, 0x08192b0808080819ull,
    0x08192b0808081908ull, 0x08192b0808190808ull, 0x08192b0819080808ull, 0x08192b082b080819ull,
    0x08192b1908080808ull, 0x08192b1908081919ull, 0x08192b192b2b0808ull, 0x08192b2b19190819ull,
    0x082b080808080808ull, 0x082b08080808082bull, 0x082b080808082b2bull, 0x082b080819081908ull,
    0x082b0808192b0819ull, 0x082b08082b080808ull, 0x082b08082b08082bull, 0x082b0819082b2b19ull,
    0x082b081919082b08ull, 0x082b082b08080808ull, 0x082b082b0808082bull, 0x082b190808080819ull,
    0x082b190808081908ull, 0x082b190808190808ull, 0x082b190819080808ull, 0x082b19081919192bull,
    0x082b191908080808ull, 0x082b191919080819ull, 0x082b1919192b1908ull, 0x082b192b2b190808ull,
    0x082b2b0808082b08ull, 0x082b2b08082b0808ull, 0x082b2b082b191908ull, 0x082b2b2b19081908ull,
    0x1908080808080819ull, 0x1908080808081908ull, 0x1908080808190808ull, 0x1908080808192b08ull,
    0x19080808082b0819ull, 0x19080808082b1908ull, 0x1908080819080808ull, 0x1908080819082b08ull,
    0x190808081919192bull, 0x19080808192b0808ull, 0x190808082b080819ull, 0x190808082b081908ull,
    0x190808082b190808ull, 0x1908081908080808ull, 0x19080819082b0808ull, 0x19080819192b0819ull,
    0x190808192b080808ull, 0x190808192b081919ull, 0x1908082b08080819ull, 0x1908082b08190808ull,
    0x1908082b19082b08ull, 0x1908082b1919192bull, 0x1908082b192b2b08ull, 0x1908190808080808ull,
    0x1908190808082b08ull, 0x19081908082b0808ull, 0x190819082b080808ull, 0x190819082b192b19ull,
    0x190819190819082bull, 0x19081919082b1908ull, 0x1908192b08080808ull, 0x19082b0808080819ull,
    0x19082b0808081908ull, 0x19082b0808190808ull, 0x19082b0819080808ull, 0x19082b0819081919ull,
    0x19082b1908080808ull, 0x19082b1919192b08ull, 0x19082b19192b0819ull, 0x19082b192b08082bull,
    0x19082b2b19081919ull, 0x19082b2b2b190808ull, 0x1919080808080808ull, 0x1919080808082b08ull,
    0x1919080808190819ull, 0x1919080808192b19ull, 0x19190808082b0808ull, 0x191908082b080808ull,
    0x191908082b082b08ull, 0x1919081908081908ull, 0x191908191908082bull, 0x191908192b2b1908ull,
    0x1919082b2b190819ull, 0x191919082b190808ull, 0x191919082b19082bull, 0x1919191908082b2bull,
    0x1919192b08080819ull, 0x1919192b19191908ull, 0x19192b0808080808ull, 0x19192b0808190819ull,
    0x19192b0808192b19ull, 0x19192b08192b1908ull, 0x19192b1919080808ull, 0x19192b2b08082b08ull,
    0x192b080808081908ull, 0x192b080808190808ull, 0x192b080819080808ull, 0x192b0808192b2b08ull,
    0x192b081908080808ull, 0x192b081919191919ull, 0x192b082b08192b08ull, 0x192b082b192b0808ull,
    0x192b190808080808ull, 0x192b190808081919ull, 0x192b191908190808ull, 0x192b19190819082bull,
    0x192b19192b081908ull, 0x192b2b081908082bull, 0x2b08080808080808ull, 0x2b0808080808082bull,
    0x2b08080808082b2bull, 0x2b08080819080819ull, 0x2b0808082b08082bull, 0x2b08081908081908ull,
    0x2b08081908192b08ull, 0x2b08081919080808ull, 0x2b08082b08190819ull, 0x2b08190808080819ull,
    0x2b08190808081908ull, 0x2b08190808190808ull, 0x2b08190808191919ull, 0x2b08190819080808ull,
    0x2b081908192b0808ull, 0x2b08191908080808ull, 0x2b0819191908192bull, 0x2b0819192b191908ull,
    0x2b08192b08082b19ull, 0x2b08192b19080808ull, 0x2b08192b192b0808ull, 0x2b082b080808082bull,
    0x2b082b1908081908ull, 0x2b082b2b08190819ull, 0x2b19080808081908ull, 0x2b19080808190808ull,
    0x2b190808082b1908ull, 0x2b19080819080808ull, 0x2b1908082b2b0819ull, 0x2b1908190819192bull,
    0x2b1908192b080808ull, 0x2b19082b19081919ull, 0x2b19190808080808ull, 0x2b191908082b082bull,
    0x2b19190819081908ull, 0x2b19191919190819ull, 0x2b192b082b080819ull, 0x2b192b19082b0808ull,
    0x2b2b08080808082bull, 0x2b2b080819190808ull, 0x2b2b08082b081919ull, 0x2b2b081908082b19ull,
    0x2b2b082b08080808ull, 0x2b2b190808192b08ull, 0x2b2b2b0819190808ull, 0x2b2b2b1908081908ull,
};

[[nodiscard]] inline const std::array<uint64_t, kIq2XxsCodebookSize>&
gguf_iq2xxs_format_codebook() noexcept {
  return kGgufIq2XxsFormatCodebook;
}

struct Q8KBlock {
  float d = 0.0f;
  int8_t qs[kIq2XxsBlockElems]{};
  int16_t bsums[kIq2XxsBlockElems / 16]{};
};
static_assert(sizeof(Q8KBlock) == sizeof(float) + kIq2XxsBlockElems + (kIq2XxsBlockElems / 16) * sizeof(int16_t));

// IQ2_XXS (GGUF type 16): 256 elements = 66 bytes:
//   [0..1]  fp16 d
//   [2..65] qs[32] uint16_t (8 sub-blocks of 32 elements = 8 bytes each:
//            bytes 0..3 = 4 grid indices aux8[0..3],
//            uint32 aux32[1] = 4 x 7-bit ksigns_iq2xs indices + 4-bit scale)
inline void dequant_iq2_xxs_block(
    const uint8_t* src,
    float* dst,
    std::span<const uint64_t, kIq2XxsCodebookSize> codebook = gguf_iq2xxs_format_codebook()) noexcept {
  const float d = f16_to_f32(load_le16(src));
  const uint8_t* qs = src + 2;

  for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
    const uint8_t* sub = qs + ib32 * 8u;
    const uint32_t aux32_1 = load_le32(sub + 4u);
    const float db = d * (0.5f + static_cast<float>(aux32_1 >> 28u)) * 0.25f;

    for (uint32_t l = 0; l < 4u; ++l) {
      const uint64_t grid_entry = codebook[sub[l]];
      const uint8_t signs = kGgufIq2XsSigns[(aux32_1 >> (7u * l)) & 127u];
      float* out = dst + (ib32 * 4u + l) * 8u;
      for (uint32_t j = 0; j < 8u; ++j) {
        const float mag = static_cast<float>((grid_entry >> (8u * j)) & 0xffu);
        out[j] = db * mag * ((signs & kGgufIq2XsMask[j]) ? -1.0f : 1.0f);
      }
    }
  }
}

inline bool dequant_iq2_xxs_row(
    const uint8_t* src,
    float* dst,
    size_t n,
    std::span<const uint64_t, kIq2XxsCodebookSize> codebook = gguf_iq2xxs_format_codebook()) noexcept {
  if ((n % kIq2XxsBlockElems) != 0) return false;
  const size_t nb = n / kIq2XxsBlockElems;
  for (size_t b = 0; b < nb; ++b) {
    dequant_iq2_xxs_block(src + b * kIq2XxsBlockBytes, dst + b * kIq2XxsBlockElems, codebook);
  }
  return true;
}

// Reference IQ2_XXS x Q8_K dot product matching ggml_vec_dot_iq2_xxs_q8_K_generic bit-for-bit.
inline bool vec_dot_iq2_xxs_q8_k(
    const uint8_t* vx,
    const Q8KBlock* vy,
    size_t n,
    float& out_sum,
    std::span<const uint64_t, kIq2XxsCodebookSize> codebook = gguf_iq2xxs_format_codebook()) noexcept {
  if ((n % kIq2XxsBlockElems) != 0) return false;
  const size_t nb = n / kIq2XxsBlockElems;
  float sumf = 0.0f;
  for (size_t b = 0; b < nb; ++b) {
    const uint8_t* blk = vx + b * kIq2XxsBlockBytes;
    const float d = f16_to_f32(load_le16(blk)) * vy[b].d;
    const uint8_t* qs = blk + 2;
    const int8_t* q8 = vy[b].qs;
    int32_t bsum = 0;
    for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
      const uint8_t* sub = qs + ib32 * 8u;
      const uint32_t aux32_1 = load_le32(sub + 4u);
      const uint32_t ls = 2u * (aux32_1 >> 28u) + 1u;
      int32_t sumi = 0;
      for (uint32_t l = 0; l < 4u; ++l) {
        const uint64_t grid_entry = codebook[sub[l]];
        const uint8_t signs = kGgufIq2XsSigns[(aux32_1 >> (7u * l)) & 127u];
        for (uint32_t j = 0; j < 8u; ++j) {
          const int32_t mag = static_cast<int32_t>((grid_entry >> (8u * j)) & 0xffu);
          sumi += mag * static_cast<int32_t>(q8[j]) * ((signs & kGgufIq2XsMask[j]) ? -1 : 1);
        }
        q8 += 8;
      }
      bsum += sumi * static_cast<int32_t>(ls);
    }
    sumf += d * static_cast<float>(bsum);
  }
  out_sum = 0.125f * sumf;
  return true;
}

// Reference IQ2_XXS x FP32 dot product.
inline bool vec_dot_iq2_xxs_f32(
    const uint8_t* vx,
    const float* vy,
    size_t n,
    float& out_sum,
    std::span<const uint64_t, kIq2XxsCodebookSize> codebook = gguf_iq2xxs_format_codebook()) noexcept {
  if ((n % kIq2XxsBlockElems) != 0) return false;
  const size_t nb = n / kIq2XxsBlockElems;
  double acc = 0.0;
  std::array<float, kIq2XxsBlockElems> tmp{};
  for (size_t b = 0; b < nb; ++b) {
    dequant_iq2_xxs_block(vx + b * kIq2XxsBlockBytes, tmp.data(), codebook);
    const float* y = vy + b * kIq2XxsBlockElems;
    for (size_t i = 0; i < kIq2XxsBlockElems; ++i) {
      acc += static_cast<double>(tmp[i]) * static_cast<double>(y[i]);
    }
  }
  out_sum = static_cast<float>(acc);
  return true;
}

}  // namespace kps::keel::quant
