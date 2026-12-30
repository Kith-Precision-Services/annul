// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Dory 2.0 Sturmian FITQ2 Quantizer, Codec & Planner.
//
// Wire-exact 1-to-1 parity with canonical "FTQ2" format (T1p5, T2, T2p5, T3, T3p5),
// 1-sided SUH Hadamard-128 rotation, Reverse-LDLQ Block-16 error feedback with
// multi-damping Cholesky selection, circular tail-biting beam Viterbi trellis search,
// closed-form FP32 optimal row-scale refit, Q8_0 / Q6_K / BF16 / F32 codecs,
// GGUF v3 streaming writer/reader, and Dory 2.0 ELR Sturmian bit-allocation planner.
//
// Zero external dependencies (pure C++20; host + CUDA __host__ __device__ ready).

#pragma once

#include "kps/keel/dory2_arch.hpp"
#include "kps/keel/dory2_natural_forms_fitq2.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef __CUDACC__
#define DORY2_HD __host__ __device__
#else
#define DORY2_HD
#endif

namespace kps::keel::dory2_fitq2 {

// ============================================================================
// 1. Canonical "FTQ2" Wire Constants & 32-Byte Header
// ============================================================================

inline constexpr char kFitq2Magic[4] = {'F', 'T', 'Q', '2'};
inline constexpr std::size_t kFitq2HeaderBytes = 32u;
inline constexpr std::uint8_t kFitq2FlagHasSuhHad128 = 1u;

inline constexpr std::uint32_t kFitq2SyAvK[4] = {
    0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
inline constexpr std::uint32_t kFitq2SplitK0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};

DORY2_HD inline constexpr std::uint32_t fitq2_syav_k(std::uint32_t phase) noexcept {
  switch (phase & 3u) {
    case 0u: return 0x229C08B7u;
    case 1u: return 0x1721C301u;
    case 2u: return 0x1CBE79B1u;
    default: return 0xEF93FDEDu;
  }
}

DORY2_HD inline constexpr std::uint32_t fitq2_split_k0(std::uint32_t phase) noexcept {
  switch (phase & 3u) {
    case 0u: return 0xA4B0A0D3u;
    case 1u: return 0x56A38BFBu;
    case 2u: return 0x67BC822Du;
    default: return 0xED744423u;
  }
}

inline constexpr float kFitq2CentreSyAv = 32347.0f / 256.0f;  // 126.35546875f
inline constexpr float kFitq2CentreT3p5 = 21.0f;
inline constexpr float kFitq2CentreT1p5 = 15.0f;
inline constexpr float kFitq2CentreT5p5 = 45.0f;

inline constexpr float kFitq2UnitT1p5 = 0.147f;
inline constexpr float kFitq2UnitT2 = static_cast<float>(1.12 / 55.50307062459885);
inline constexpr float kFitq2UnitT2p5 = 0.020539404824376106f;  // 0x3CA84241
inline constexpr float kFitq2UnitT3 = 0.02089974470436573f;     // 0x3CAB35F1
inline constexpr float kFitq2UnitT3p5 = 0.14546477794647217f;   // 0x3E14F4B8
inline constexpr float kFitq2UnitT5p5 = 0.074f;

enum class Fitq2Code : std::uint8_t {
  T2 = 0,
  T2p5 = 1,
  T3 = 2,
  T3p5 = 3,
  T1p5 = 4,
  T5p5 = 5,
};

DORY2_HD inline constexpr std::uint8_t fitq2_k_s(Fitq2Code c) noexcept {
  switch (c) {
    case Fitq2Code::T1p5: return 6u;
    case Fitq2Code::T2: return 8u;
    case Fitq2Code::T2p5: return 10u;
    case Fitq2Code::T3: return 12u;
    case Fitq2Code::T3p5: return 14u;
    case Fitq2Code::T5p5: return 22u;
  }
  return 0u;
}

DORY2_HD inline constexpr std::uint8_t fitq2_l_bits(Fitq2Code c) noexcept {
  switch (c) {
    case Fitq2Code::T2:
    case Fitq2Code::T2p5:
    case Fitq2Code::T3: return 32u;
    case Fitq2Code::T1p5:
    case Fitq2Code::T3p5:
    case Fitq2Code::T5p5: return 24u;
  }
  return 0u;
}

DORY2_HD inline constexpr std::uint32_t fitq2_tile_words(Fitq2Code c) noexcept {
  switch (c) {
    case Fitq2Code::T1p5: return 12u;
    case Fitq2Code::T2: return 16u;
    case Fitq2Code::T2p5: return 20u;
    case Fitq2Code::T3: return 24u;
    case Fitq2Code::T3p5: return 28u;
    case Fitq2Code::T5p5: return 44u;
  }
  return 0u;
}

DORY2_HD inline constexpr float fitq2_unit(Fitq2Code c) noexcept {
  switch (c) {
    case Fitq2Code::T1p5: return kFitq2UnitT1p5;
    case Fitq2Code::T2: return kFitq2UnitT2;
    case Fitq2Code::T2p5: return kFitq2UnitT2p5;
    case Fitq2Code::T3: return kFitq2UnitT3;
    case Fitq2Code::T3p5: return kFitq2UnitT3p5;
    case Fitq2Code::T5p5: return kFitq2UnitT5p5;
  }
  return 1.0f;
}

DORY2_HD inline constexpr float fitq2_centre(Fitq2Code c) noexcept {
  switch (c) {
    case Fitq2Code::T1p5: return kFitq2CentreT1p5;
    case Fitq2Code::T2:
    case Fitq2Code::T2p5:
    case Fitq2Code::T3: return kFitq2CentreSyAv;
    case Fitq2Code::T3p5: return kFitq2CentreT3p5;
    case Fitq2Code::T5p5: return kFitq2CentreT5p5;
  }
  return 0.0f;
}

DORY2_HD inline constexpr double fitq2_nominal_bpw(Fitq2Code c) noexcept {
  switch (c) {
    case Fitq2Code::T1p5: return 1.5;
    case Fitq2Code::T2: return 2.0;
    case Fitq2Code::T2p5: return 2.5;
    case Fitq2Code::T3: return 3.0;
    case Fitq2Code::T3p5: return 3.5;
    case Fitq2Code::T5p5: return 5.5;
  }
  return 0.0;
}

DORY2_HD inline constexpr float fitq2_syav_prescale(Fitq2Code c) noexcept {
  switch (c) {
    case Fitq2Code::T2:
    case Fitq2Code::T2p5: return 1.08f;
    case Fitq2Code::T1p5:
    case Fitq2Code::T3:
    case Fitq2Code::T3p5:
    case Fitq2Code::T5p5: return 1.0f;
  }
  return 1.0f;
}

inline constexpr const char* fitq2_code_name(Fitq2Code c) noexcept {
  switch (c) {
    case Fitq2Code::T1p5: return "t1p5";
    case Fitq2Code::T2: return "t2";
    case Fitq2Code::T2p5: return "t2p5";
    case Fitq2Code::T3: return "t3";
    case Fitq2Code::T3p5: return "t3p5";
    case Fitq2Code::T5p5: return "t5p5";
  }
  return "unknown";
}

inline std::optional<Fitq2Code> fitq2_code_from_name(std::string_view s) {
  if (s == "t1p5" || s == "T1P5") return Fitq2Code::T1p5;
  if (s == "t2" || s == "T2") return Fitq2Code::T2;
  if (s == "t2p5" || s == "T2P5") return Fitq2Code::T2p5;
  if (s == "t3" || s == "T3") return Fitq2Code::T3;
  if (s == "t3p5" || s == "T3P5") return Fitq2Code::T3p5;
  if (s == "t5p5" || s == "T5P5") return Fitq2Code::T5p5;
  return std::nullopt;
}

struct Fitq2Header {
  char magic[4] = {'F', 'T', 'Q', '2'};
  std::uint8_t code_id = 0u;
  std::uint8_t k_s = 0u;
  std::uint8_t l_bits = 0u;
  std::uint8_t flags = 0u;
  std::uint32_t rows = 0u;
  std::uint32_t cols = 0u;
  std::uint32_t tile_words = 0u;
  std::uint32_t reserved = 0u;
  float unit_f32 = 0.0f;
  float centre_f32 = 0.0f;

  [[nodiscard]] bool has_suh_had128() const noexcept {
    return (flags & kFitq2FlagHasSuhHad128) != 0u;
  }

  [[nodiscard]] std::size_t expected_bytes() const noexcept {
    const std::size_t tr = static_cast<std::size_t>(rows) / 16u;
    const std::size_t tc = static_cast<std::size_t>(cols) / 16u;
    const std::size_t tile_bytes = tr * tc * static_cast<std::size_t>(tile_words) * 4u;
    const std::size_t scale_bytes = static_cast<std::size_t>(rows) * 4u;
    const std::size_t suh_bytes = has_suh_had128() ? (static_cast<std::size_t>(cols) / 8u) : 0u;
    return kFitq2HeaderBytes + tile_bytes + scale_bytes + suh_bytes;
  }

  [[nodiscard]] static Fitq2Header make(Fitq2Code code, std::uint32_t rows, std::uint32_t cols,
                                        bool has_suh) noexcept {
    Fitq2Header h{};
    h.code_id = static_cast<std::uint8_t>(code);
    h.k_s = fitq2_k_s(code);
    h.l_bits = fitq2_l_bits(code);
    h.flags = has_suh ? kFitq2FlagHasSuhHad128 : 0u;
    h.rows = rows;
    h.cols = cols;
    h.tile_words = fitq2_tile_words(code);
    h.reserved = 0u;
    h.unit_f32 = fitq2_unit(code);
    h.centre_f32 = fitq2_centre(code);
    return h;
  }

  [[nodiscard]] std::array<std::uint8_t, kFitq2HeaderBytes> encode() const noexcept {
    std::array<std::uint8_t, kFitq2HeaderBytes> out{};
    std::memcpy(out.data(), this, kFitq2HeaderBytes);
    return out;
  }

  [[nodiscard]] static bool parse(const std::uint8_t* data, std::size_t nbytes, Fitq2Header& out,
                                  std::string& err) {
    if (data == nullptr || nbytes < kFitq2HeaderBytes) {
      err = "FTQ2 buffer smaller than 32-byte header";
      return false;
    }
    std::memcpy(&out, data, kFitq2HeaderBytes);
    if (std::memcmp(out.magic, kFitq2Magic, 4) != 0) {
      err = "invalid FTQ2 magic";
      return false;
    }
    if (out.code_id > 5u) {
      err = "unsupported FTQ2 code_id";
      return false;
    }
    const auto code = static_cast<Fitq2Code>(out.code_id);
    if (out.k_s != fitq2_k_s(code) || out.l_bits != fitq2_l_bits(code) ||
        out.tile_words != fitq2_tile_words(code)) {
      err = "FTQ2 header field mismatch for code_id";
      return false;
    }
    if (out.reserved != 0u) {
      err = "FTQ2 reserved field must be 0";
      return false;
    }
    if (out.rows == 0u || out.cols == 0u || (out.rows % 16u) != 0u || (out.cols % 128u) != 0u) {
      err = "FTQ2 requires rows % 16 == 0 and cols % 128 == 0";
      return false;
    }
    if (!std::isfinite(out.unit_f32) || out.unit_f32 <= 0.0f || !std::isfinite(out.centre_f32)) {
      err = "FTQ2 non-finite unit or centre";
      return false;
    }
    const std::size_t exp = out.expected_bytes();
    if (nbytes != exp) {
      err = "FTQ2 payload byte size mismatch: got " + std::to_string(nbytes) + ", expected " +
            std::to_string(exp);
      return false;
    }
    return true;
  }
};
static_assert(sizeof(Fitq2Header) == kFitq2HeaderBytes, "Fitq2Header must be 32 bytes");

// ============================================================================
// 2. Bit-Exact Ring Packing & Zero-LDS SWAR Decode (Host + Device)
// ============================================================================

DORY2_HD inline void symbols_to_msb_ring_words_tile(const std::uint32_t syms_64[64],
                                                    std::uint32_t k_s,
                                                    std::uint32_t* out_words) noexcept {
  const std::uint32_t w_cnt = (64u * k_s) / 32u;
  const std::uint64_t mask = (1ull << k_s) - 1ull;
  for (std::uint32_t w = 0u; w < w_cnt; ++w) {
    std::uint64_t acc = 0ull;
    const std::uint32_t t0 = (32u * w) / k_s;
    std::uint32_t t1 = (32u * w + 31u) / k_s + 1u;
    if (t1 > 64u) t1 = 64u;
    for (std::uint32_t t = t0; t < t1; ++t) {
      const std::uint64_t sym = static_cast<std::uint64_t>(syms_64[t]) & mask;
      const std::int32_t sh =
          static_cast<std::int32_t>(32u * (w + 1u)) - static_cast<std::int32_t>((t + 1u) * k_s);
      if (sh >= 0) {
        acc |= sym << static_cast<std::uint32_t>(sh);
      } else {
        acc |= sym >> static_cast<std::uint32_t>(-sh);
      }
    }
    out_words[w] = static_cast<std::uint32_t>(acc & 0xFFFFFFFFull);
  }
}

DORY2_HD inline void pack_fine_words_f2_tile(const std::uint16_t f_pack_64[64],
                                             std::uint32_t out_wf_16[16]) noexcept {
  for (std::uint32_t g = 0u; g < 16u; ++g) {
    std::uint32_t word = 0u;
    for (std::uint32_t s = 0u; s < 4u; ++s) {
      const std::uint32_t fp = static_cast<std::uint32_t>(f_pack_64[g * 4u + s]);
      const std::uint32_t lanes = (fp & 0x3u) | (((fp >> 4u) & 0x3u) << 8u) |
                                  (((fp >> 8u) & 0x3u) << 16u) | (((fp >> 12u) & 0x3u) << 24u);
      word |= lanes << (2u * s);
    }
    out_wf_16[g] = word;
  }
}

DORY2_HD inline void pack_fine_words_f4_tile(const std::uint16_t f_pack_64[64],
                                             std::uint32_t out_wf_32[32]) noexcept {
  for (std::uint32_t g = 0u; g < 32u; ++g) {
    const std::uint32_t fp0 = static_cast<std::uint32_t>(f_pack_64[2u * g]);
    const std::uint32_t fp1 = static_cast<std::uint32_t>(f_pack_64[2u * g + 1u]);
    const std::uint32_t lo = (fp0 & 0xFu) | (((fp0 >> 4u) & 0xFu) << 8u) |
                             (((fp0 >> 8u) & 0xFu) << 16u) | (((fp0 >> 12u) & 0xFu) << 24u);
    const std::uint32_t hi = (fp1 & 0xFu) | (((fp1 >> 4u) & 0xFu) << 8u) |
                             (((fp1 >> 8u) & 0xFu) << 16u) | (((fp1 >> 12u) & 0xFu) << 24u);
    out_wf_32[g] = lo | (hi << 4u);
  }
}

DORY2_HD inline std::uint32_t extract_msb_ring_state(const std::uint32_t* words,
                                                     std::uint32_t w_cnt, std::uint32_t t,
                                                     std::uint32_t k_s,
                                                     std::uint32_t l_bits) noexcept {
  const std::uint32_t total_bits = 64u * k_s;
  const std::uint32_t b0 = ((t + 1u) * k_s + total_bits - l_bits) % total_bits;
  const std::uint32_t wi = b0 >> 5u;
  const std::uint32_t bi = b0 & 31u;
  const std::uint64_t hi = static_cast<std::uint64_t>(words[wi]);
  const std::uint64_t lo = static_cast<std::uint64_t>(words[(wi + 1u) % w_cnt]);
  const std::uint64_t combined = (hi << 32u) | lo;
  const std::uint32_t shift = 64u - bi - l_bits;
  const std::uint64_t mask = (l_bits == 32u) ? 0xFFFFFFFFull : ((1ull << l_bits) - 1ull);
  return static_cast<std::uint32_t>((combined >> shift) & mask);
}

DORY2_HD inline std::uint32_t fitq2_syav_decode_u8x4(std::uint32_t state,
                                                     std::uint32_t t) noexcept {
  const std::uint32_t r1 = state * fitq2_syav_k(t);
  return (r1 & 0x87878787u) * 0x11u + r1;
}

DORY2_HD inline std::uint32_t fitq2_t1p5_decode_u8x4(std::uint32_t state_c,
                                                     std::uint32_t t) noexcept {
  const std::uint32_t a = state_c * fitq2_split_k0(t);
  return (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
}

DORY2_HD inline std::uint32_t fitq2_t3p5_decode_u8x4(std::uint32_t state_c, std::uint32_t wf_word,
                                                     std::uint32_t t) noexcept {
  const std::uint32_t c = fitq2_t1p5_decode_u8x4(state_c, t);
  const std::uint32_t f = (wf_word >> (2u * (t & 3u))) & 0x03030303u;
  return c + (f << 2u);
}

DORY2_HD inline std::uint32_t fitq2_t3p5_u8x4_to_i8x4_packed(std::uint32_t r) noexcept {
  return (r + 0x6B6B6B6Bu) ^ 0x80808080u;
}

DORY2_HD inline std::uint32_t fitq2_t5p5_decode_u8x4(std::uint32_t state_c, std::uint32_t wf_word,
                                                     std::uint32_t t) noexcept {
  const std::uint32_t c = fitq2_t1p5_decode_u8x4(state_c, t);
  const std::uint32_t f = (wf_word >> ((t & 1u) << 2u)) & 0x0F0F0F0Fu;
  return c + (f << 2u);
}

DORY2_HD inline std::uint32_t fitq2_t5p5_u8x4_to_i8x4_packed(std::uint32_t r) noexcept {
  return (r + 0x53535353u) ^ 0x80808080u;
}

// ============================================================================
// 3. SUH Hadamard-128 Sign Rotation & Orthonormal FWHT
// ============================================================================

inline std::uint64_t splitmix64_next(std::uint64_t& state) noexcept {
  std::uint64_t z = (state += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31u);
}

inline void make_suh_signs(std::size_t cols, std::uint64_t seed, std::vector<float>& signs,
                           std::vector<std::uint8_t>& bits) {
  signs.resize(cols);
  bits.assign(cols / 8u, 0u);
  std::uint64_t st = seed;
  for (std::size_t c = 0u; c < cols; ++c) {
    const bool neg = (splitmix64_next(st) & 1ull) != 0ull;
    signs[c] = neg ? -1.0f : 1.0f;
    if (neg) bits[c >> 3u] |= static_cast<std::uint8_t>(1u << (c & 7u));
  }
}

DORY2_HD inline void fwht_in_place_f32(float* slice, std::size_t n) noexcept {
  if (n <= 1u) return;
  for (std::size_t h = 1u; h < n; h <<= 1u) {
    const std::size_t step = h << 1u;
    for (std::size_t i = 0u; i < n; i += step) {
      for (std::size_t j = i; j < i + h; ++j) {
        const float x = slice[j];
        const float y = slice[j + h];
        slice[j] = x + y;
        slice[j + h] = x - y;
      }
    }
  }
  const float norm = 1.0f / std::sqrt(static_cast<float>(n));
  for (std::size_t i = 0u; i < n; ++i) slice[i] *= norm;
}

DORY2_HD inline void fwht128_in_place_f32(float* x) noexcept {
  fwht_in_place_f32(x, 128u);
}

inline void fwht_in_place_f64(double* slice, std::size_t n) noexcept {
  if (n <= 1u) return;
  for (std::size_t h = 1u; h < n; h <<= 1u) {
    const std::size_t step = h << 1u;
    for (std::size_t i = 0u; i < n; i += step) {
      for (std::size_t j = i; j < i + h; ++j) {
        const double x = slice[j];
        const double y = slice[j + h];
        slice[j] = x + y;
        slice[j + h] = x - y;
      }
    }
  }
  const double norm = 1.0 / std::sqrt(static_cast<double>(n));
  for (std::size_t i = 0u; i < n; ++i) slice[i] *= norm;
}

inline std::vector<float> had128_fwd_rows(const float* w, std::size_t rows, std::size_t cols,
                                          const float* suh) {
  std::vector<float> out(rows * cols);
  for (std::size_t r = 0u; r < rows; ++r) {
    const float* src = w + r * cols;
    float* dst = out.data() + r * cols;
    for (std::size_t c = 0u; c < cols; ++c) dst[c] = src[c] * suh[c];
    for (std::size_t c = 0u; c < cols; c += 128u) fwht128_in_place_f32(dst + c);
  }
  return out;
}

inline std::vector<float> had128_inv_rows(const float* w_rot, std::size_t rows, std::size_t cols,
                                          const float* suh) {
  std::vector<float> out(rows * cols);
  for (std::size_t r = 0u; r < rows; ++r) {
    const float* src = w_rot + r * cols;
    float* dst = out.data() + r * cols;
    std::memcpy(dst, src, cols * sizeof(float));
    for (std::size_t c = 0u; c < cols; c += 128u) fwht128_in_place_f32(dst + c);
    for (std::size_t c = 0u; c < cols; ++c) dst[c] *= suh[c];
  }
  return out;
}

inline std::vector<double> had128_fwd_hessian(const double* h, std::size_t cols,
                                              const float* suh) {
  std::vector<double> tmp(cols * cols);
  for (std::size_t r = 0u; r < cols; ++r) {
    const double sr = static_cast<double>(suh[r]);
    for (std::size_t c = 0u; c < cols; ++c) {
      tmp[r * cols + c] = h[r * cols + c] * sr * static_cast<double>(suh[c]);
    }
    for (std::size_t c = 0u; c < cols; c += 128u) fwht_in_place_f64(tmp.data() + r * cols + c, 128u);
  }
  std::vector<double> tmp2(cols * cols);
  for (std::size_t r = 0u; r < cols; ++r) {
    for (std::size_t c = 0u; c < cols; ++c) tmp2[c * cols + r] = tmp[r * cols + c];
  }
  for (std::size_t r = 0u; r < cols; ++r) {
    for (std::size_t c = 0u; c < cols; c += 128u) {
      fwht_in_place_f64(tmp2.data() + r * cols + c, 128u);
    }
  }
  std::vector<double> out(cols * cols);
  for (std::size_t r = 0u; r < cols; ++r) {
    for (std::size_t c = 0u; c < cols; ++c) {
      out[r * cols + c] = 0.5 * (tmp2[r * cols + c] + tmp2[c * cols + r]);
    }
  }
  return out;
}

/// Block-128 Hadamard-128 forward rotation for block-diagonal Hessian `[n_blk, 128, 128]`.
inline std::vector<double> had128_fwd_hessian_blk128(const double* h_blk128, std::size_t cols,
                                                     const float* suh) {
  const std::size_t n_blk = cols / 128u;
  std::vector<double> out(n_blk * 128u * 128u);
  std::vector<double> tmp(128u * 128u);
  std::vector<double> tmp2(128u * 128u);
  for (std::size_t b = 0u; b < n_blk; ++b) {
    const double* hb = h_blk128 + b * 128u * 128u;
    const float* sb = suh + b * 128u;
    for (std::size_t r = 0u; r < 128u; ++r) {
      const double sr = static_cast<double>(sb[r]);
      for (std::size_t c = 0u; c < 128u; ++c) {
        tmp[r * 128u + c] = hb[r * 128u + c] * sr * static_cast<double>(sb[c]);
      }
      fwht_in_place_f64(tmp.data() + r * 128u, 128u);
    }
    for (std::size_t r = 0u; r < 128u; ++r) {
      for (std::size_t c = 0u; c < 128u; ++c) tmp2[c * 128u + r] = tmp[r * 128u + c];
    }
    for (std::size_t r = 0u; r < 128u; ++r) fwht_in_place_f64(tmp2.data() + r * 128u, 128u);
    double* dst = out.data() + b * 128u * 128u;
    for (std::size_t r = 0u; r < 128u; ++r) {
      for (std::size_t c = 0u; c < 128u; ++c) {
        dst[r * 128u + c] = 0.5 * (tmp2[r * 128u + c] + tmp2[c * 128u + r]);
      }
    }
  }
  return out;
}

// ============================================================================
// 4. FTQ2 Binary Pack & Dequantize
// ============================================================================

inline bool pack_fitq2_matrix(Fitq2Code code, std::uint32_t rows, std::uint32_t cols,
                              const std::vector<std::uint32_t>& tile_words_u32,
                              const std::vector<float>& s_row_f32,
                              const std::vector<std::uint8_t>* suh_bits,
                              std::vector<std::uint8_t>& out, std::string& err) {
  if (rows == 0u || cols == 0u || (rows % 16u) != 0u || (cols % 128u) != 0u) {
    err = "FTQ2 requires rows % 16 == 0 and cols % 128 == 0";
    return false;
  }
  const std::size_t tr = static_cast<std::size_t>(rows) / 16u;
  const std::size_t tc = static_cast<std::size_t>(cols) / 16u;
  const std::size_t tw = static_cast<std::size_t>(fitq2_tile_words(code));
  if (tile_words_u32.size() != tr * tc * tw) {
    err = "FTQ2 tile_words size mismatch";
    return false;
  }
  if (s_row_f32.size() != static_cast<std::size_t>(rows)) {
    err = "FTQ2 s_row_f32 size mismatch";
    return false;
  }
  if (suh_bits != nullptr && suh_bits->size() != static_cast<std::size_t>(cols) / 8u) {
    err = "FTQ2 suh_bits size mismatch";
    return false;
  }
  const Fitq2Header hdr = Fitq2Header::make(code, rows, cols, suh_bits != nullptr);
  out.resize(hdr.expected_bytes());
  auto hdr_bytes = hdr.encode();
  std::size_t pos = 0u;
  std::memcpy(out.data() + pos, hdr_bytes.data(), kFitq2HeaderBytes);
  pos += kFitq2HeaderBytes;

  const std::size_t tile_bytes = tile_words_u32.size() * sizeof(std::uint32_t);
  std::memcpy(out.data() + pos, tile_words_u32.data(), tile_bytes);
  pos += tile_bytes;

  const float unit = hdr.unit_f32;
  for (std::uint32_t r = 0u; r < rows; ++r) {
    const float s_eff = s_row_f32[r] * unit;
    if (!std::isfinite(s_eff)) {
      err = "FTQ2 non-finite effective row scale";
      return false;
    }
    std::memcpy(out.data() + pos, &s_eff, sizeof(float));
    pos += sizeof(float);
  }
  if (suh_bits != nullptr) {
    std::memcpy(out.data() + pos, suh_bits->data(), suh_bits->size());
    pos += suh_bits->size();
  }
  return pos == out.size();
}

inline bool dequantize_matrix_fitq2(const std::uint8_t* bytes, std::size_t nbytes,
                                    std::uint32_t& out_rows, std::uint32_t& out_cols,
                                    std::vector<float>& out_w, std::string& err) {
  Fitq2Header hdr{};
  if (!Fitq2Header::parse(bytes, nbytes, hdr, err)) return false;
  out_rows = hdr.rows;
  out_cols = hdr.cols;
  const std::size_t rows = hdr.rows;
  const std::size_t cols = hdr.cols;
  const std::size_t tr = rows / 16u;
  const std::size_t tc = cols / 16u;
  const std::size_t tw = hdr.tile_words;
  const auto code = static_cast<Fitq2Code>(hdr.code_id);

  const std::size_t tiles_bytes = tr * tc * tw * 4u;
  const std::uint8_t* tiles_ptr = bytes + kFitq2HeaderBytes;
  const std::uint8_t* scales_ptr = tiles_ptr + tiles_bytes;
  std::vector<float> s_eff(rows);
  std::memcpy(s_eff.data(), scales_ptr, rows * sizeof(float));

  std::vector<float> suh;
  if (hdr.has_suh_had128()) {
    const std::uint8_t* sb = scales_ptr + rows * sizeof(float);
    suh.resize(cols);
    for (std::size_t c = 0u; c < cols; ++c) {
      const bool neg = ((sb[c >> 3u] >> (c & 7u)) & 1u) != 0u;
      suh[c] = neg ? -1.0f : 1.0f;
    }
  }

  out_w.assign(rows * cols, 0.0f);
  std::uint32_t tile_w[44];
  for (std::size_t rt = 0u; rt < tr; ++rt) {
    const std::size_t r0 = rt * 16u;
    for (std::size_t ct = 0u; ct < tc; ++ct) {
      const std::size_t c0 = ct * 16u;
      std::memcpy(tile_w, tiles_ptr + (rt * tc + ct) * tw * 4u, tw * 4u);
      for (std::uint32_t t = 0u; t < 64u; ++t) {
        std::uint32_t packed = 0u;
        if (code == Fitq2Code::T1p5) {
          const std::uint32_t st = extract_msb_ring_state(tile_w, 12u, t, 6u, 24u);
          packed = fitq2_t1p5_decode_u8x4(st, t);
        } else if (code == Fitq2Code::T3p5) {
          const std::uint32_t st = extract_msb_ring_state(tile_w, 12u, t, 6u, 24u);
          packed = fitq2_t3p5_decode_u8x4(st, tile_w[12u + (t >> 2u)], t);
        } else if (code == Fitq2Code::T5p5) {
          const std::uint32_t st = extract_msb_ring_state(tile_w, 12u, t, 6u, 24u);
          packed = fitq2_t5p5_decode_u8x4(st, tile_w[12u + (t >> 1u)], t);
        } else {
          const std::uint32_t st =
              extract_msb_ring_state(tile_w, static_cast<std::uint32_t>(tw), t, hdr.k_s, hdr.l_bits);
          packed = fitq2_syav_decode_u8x4(st, t);
        }
        const std::size_t row = r0 + (t >> 2u);
        const std::size_t lc0 = (t & 3u) * 4u;
        const float se = s_eff[row];
        float* dst = out_w.data() + row * cols + c0 + lc0;
        for (std::uint32_t v = 0u; v < 4u; ++v) {
          const float q = static_cast<float>((packed >> (8u * v)) & 0xFFu);
          dst[v] = (q - hdr.centre_f32) * se;
        }
      }
    }
    if (!suh.empty()) {
      for (std::size_t lr = 0u; lr < 16u; ++lr) {
        float* row_p = out_w.data() + (r0 + lr) * cols;
        for (std::size_t c = 0u; c < cols; c += 128u) fwht128_in_place_f32(row_p + c);
        for (std::size_t c = 0u; c < cols; ++c) row_p[c] *= suh[c];
      }
    }
  }
  return true;
}

// ============================================================================
// 5. Host Tail-Biting Beam Viterbi + Reverse-LDLQ + Multi-Damping Quantizer
// ============================================================================

namespace detail {

struct BeamState {
  float cost;
  std::uint32_t g;  // surviving low LG bits of state
};

struct BeamCand {
  float cost;
  std::uint32_t g_next;
  std::uint32_t bt_pack;  // (parent_idx << 16) | sym
};

inline void run_split_viterbi_pass_host(const float* x_steps, std::uint32_t n_steps,
                                        std::uint32_t step_shift, std::uint32_t keep,
                                        int f_bits, bool skip_fine,
                                        std::optional<std::uint32_t> cstart,
                                        std::optional<std::uint32_t> cend,
                                        std::vector<std::uint32_t>& out_states_c,
                                        std::vector<std::uint16_t>& out_fpack) {
  constexpr std::uint32_t kKs = 6u;
  constexpr std::uint32_t kLg = 18u;
  constexpr std::uint32_t kMaskG = (1u << kLg) - 1u;
  const float centre = (f_bits == 4) ? kFitq2CentreT5p5
                                     : ((f_bits == 2) ? kFitq2CentreT3p5 : kFitq2CentreT1p5);
  const float unit = (f_bits == 4) ? kFitq2UnitT5p5
                                   : ((f_bits == 2) ? kFitq2UnitT3p5 : kFitq2UnitT1p5);
  const float inv_unit = 1.0f / unit;
  const bool emit_fine = (f_bits > 0) && !skip_fine;

  std::vector<BeamState> beam;
  beam.reserve(keep);
  beam.push_back({0.0f, cstart.value_or(0u) & kMaskG});

  std::vector<std::uint32_t> bt(static_cast<std::size_t>(n_steps) * keep, 0u);
  std::vector<BeamCand> cands;
  cands.reserve(static_cast<std::size_t>(keep) * 64u);

  float tab_err[4][31];

  for (std::uint32_t t = 0u; t < n_steps; ++t) {
    const std::uint32_t x_step = (step_shift > 0u) ? ((t + step_shift) & 63u) : t;
    const float* xv = x_steps + static_cast<std::size_t>(x_step) * 4u;
    const std::uint32_t k0 = fitq2_split_k0(t);

    for (int lane = 0; lane < 4; ++lane) {
      const float x = xv[lane];
      const float x_u = x * inv_unit + centre;
      for (int c = 0; c <= 30; ++c) {
        if (f_bits == 0) {
          const float d = x - (static_cast<float>(c) - centre) * unit;
          tab_err[lane][c] = d * d;
        } else if (f_bits == 2) {
          float best_e = 1e30f;
          for (int f = 0; f < 4; ++f) {
            const float d = x - (static_cast<float>(c + 4 * f) - centre) * unit;
            const float e = d * d;
            if (e < best_e) best_e = e;
          }
          tab_err[lane][c] = best_e;
        } else {
          const int best_f = std::clamp(
              static_cast<int>(std::nearbyintf((x_u - static_cast<float>(c)) * 0.25f)), 0, 15);
          const float d = x - (static_cast<float>(c + 4 * best_f) - centre) * unit;
          tab_err[lane][c] = d * d;
        }
      }
    }

    std::uint32_t cbits = 0u;
    std::uint32_t cmask = 0u;
    std::uint32_t cval = 0u;
    if (cend.has_value()) {
      const std::uint32_t rem = (n_steps - 1u - t) * kKs;
      if (rem < kLg) {
        cbits = std::min<std::uint32_t>(kKs, kLg - rem);
        cmask = (1u << cbits) - 1u;
        cval = (*cend >> rem) & cmask;
      }
    }

    cands.clear();
    const std::uint32_t k_cur = static_cast<std::uint32_t>(beam.size());
    for (std::uint32_t j = 0u; j < k_cur; ++j) {
      const float base_cost = beam[j].cost;
      const std::uint32_t g_sh = beam[j].g << kKs;
      if (cbits == kKs) {
        const std::uint32_t sym = cval;
        const std::uint32_t st = g_sh | sym;
        const std::uint32_t a = st * k0;
        const std::uint32_t cw = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
        const float e = tab_err[0][cw & 0xFFu] + tab_err[1][(cw >> 8u) & 0xFFu] +
                        tab_err[2][(cw >> 16u) & 0xFFu] + tab_err[3][(cw >> 24u) & 0xFFu];
        cands.push_back({base_cost + e, st & kMaskG, (j << 16u) | sym});
      } else {
        for (std::uint32_t sym = 0u; sym < 64u; ++sym) {
          if (cbits > 0u && ((sym & cmask) != cval)) continue;
          const std::uint32_t st = g_sh | sym;
          const std::uint32_t a = st * k0;
          const std::uint32_t cw = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
          const float e = tab_err[0][cw & 0xFFu] + tab_err[1][(cw >> 8u) & 0xFFu] +
                          tab_err[2][(cw >> 16u) & 0xFFu] + tab_err[3][(cw >> 24u) & 0xFFu];
          cands.push_back({base_cost + e, st & kMaskG, (j << 16u) | sym});
        }
      }
    }

    // Deduplicate colliding g_next by keeping lowest cost per g_next.
    std::sort(cands.begin(), cands.end(), [](const BeamCand& a, const BeamCand& b) {
      if (a.g_next != b.g_next) return a.g_next < b.g_next;
      return a.cost < b.cost;
    });
    std::size_t uniq = 0u;
    for (std::size_t i = 0u; i < cands.size(); ++i) {
      if (uniq == 0u || cands[i].g_next != cands[uniq - 1u].g_next) {
        cands[uniq++] = cands[i];
      }
    }
    cands.resize(uniq);

    const std::size_t next_k = std::min<std::size_t>(keep, cands.size());
    std::nth_element(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(next_k),
                     cands.end(), [](const BeamCand& a, const BeamCand& b) {
                       return a.cost < b.cost;
                     });
    std::sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(next_k),
              [](const BeamCand& a, const BeamCand& b) { return a.cost < b.cost; });

    beam.resize(next_k);
    for (std::size_t j = 0u; j < next_k; ++j) {
      beam[j] = {cands[j].cost, cands[j].g_next};
      bt[static_cast<std::size_t>(t) * keep + j] = cands[j].bt_pack;
    }
  }

  out_states_c.assign(n_steps, 0u);
  out_fpack.assign(n_steps, 0u);
  std::uint32_t cur = 0u;
  std::vector<std::uint32_t> syms(n_steps, 0u);
  for (std::int32_t t = static_cast<std::int32_t>(n_steps) - 1; t >= 0; --t) {
    const std::uint32_t pack = bt[static_cast<std::size_t>(t) * keep + cur];
    syms[static_cast<std::size_t>(t)] = pack & 0xFFFFu;
    cur = pack >> 16u;
  }
  std::uint32_t g = cstart.value_or(0u) & kMaskG;
  for (std::uint32_t t = 0u; t < n_steps; ++t) {
    const std::uint32_t st = (g << kKs) | syms[t];
    out_states_c[t] = st;
    if (emit_fine) {
      const std::uint32_t x_step = (step_shift > 0u) ? ((t + step_shift) & 63u) : t;
      const float* xv = x_steps + static_cast<std::size_t>(x_step) * 4u;
      const std::uint32_t cw = fitq2_t1p5_decode_u8x4(st, t);
      std::uint16_t fp = 0u;
      for (int lane = 0; lane < 4; ++lane) {
        const std::uint32_t cv = (cw >> (8u * lane)) & 0xFFu;
        std::uint16_t best_f = 0u;
        if (f_bits == 2) {
          float best_e = 1e30f;
          for (std::uint16_t f = 0u; f < 4u; ++f) {
            const float d = xv[lane] - (static_cast<float>(cv + 4u * f) - centre) * unit;
            const float e = d * d;
            if (e < best_e) {
              best_e = e;
              best_f = f;
            }
          }
        } else {
          best_f = static_cast<std::uint16_t>(std::clamp(
              static_cast<int>(std::nearbyintf(
                  (xv[lane] * inv_unit + centre - static_cast<float>(cv)) * 0.25f)),
              0, 15));
        }
        fp |= static_cast<std::uint16_t>(best_f << (4u * lane));
      }
      out_fpack[t] = fp;
    }
    g = st & kMaskG;
  }
}

inline void run_syav_viterbi_pass_host(Fitq2Code code, const float* x_steps, std::uint32_t n_steps,
                                       std::uint32_t step_shift, std::uint32_t keep,
                                       std::optional<std::uint32_t> cstart,
                                       std::optional<std::uint32_t> cend,
                                       std::vector<std::uint32_t>& out_states) {
  const std::uint32_t k_s = fitq2_k_s(code);
  const std::uint32_t lg = 32u - k_s;
  const std::uint32_t mask_g = (1u << lg) - 1u;
  const std::uint32_t m_hi = 1u << (k_s - 8u);
  const float centre = fitq2_centre(code);
  const float unit = fitq2_unit(code);

  // Lane-0 residue shortlist size: 96 for T2, 64 for T2p5, 48 for T3 (exact on constrained steps).
  const std::uint32_t r0_limit =
      (code == Fitq2Code::T2) ? 96u : ((code == Fitq2Code::T2p5) ? 64u : 48u);

  std::vector<BeamState> beam;
  beam.reserve(keep);
  beam.push_back({0.0f, cstart.value_or(0u) & mask_g});

  std::vector<std::uint32_t> bt(static_cast<std::size_t>(n_steps) * keep, 0u);
  std::vector<BeamCand> cands;
  cands.reserve(static_cast<std::size_t>(keep) * 128u);

  std::array<std::pair<float, std::uint32_t>, 256> r0_order{};

  for (std::uint32_t t = 0u; t < n_steps; ++t) {
    const std::uint32_t x_step = (step_shift > 0u) ? ((t + step_shift) & 63u) : t;
    const float* xv = x_steps + static_cast<std::size_t>(x_step) * 4u;
    const float x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
    const std::uint32_t kp = kFitq2SyAvK[t & 3u];

    std::uint32_t cbits = 0u;
    std::uint32_t cmask = 0u;
    std::uint32_t cval = 0u;
    if (cend.has_value()) {
      const std::uint32_t rem = (n_steps - 1u - t) * k_s;
      if (rem < lg) {
        cbits = std::min<std::uint32_t>(k_s, lg - rem);
        cmask = (1u << cbits) - 1u;
        cval = (*cend >> rem) & cmask;
      }
    }

    // Build candidate symbol list for this step.
    std::vector<std::uint32_t> syms_step;
    if (cbits == k_s) {
      syms_step.push_back(cval);
    } else if (cbits > 0u) {
      const std::uint32_t n_free = 1u << (k_s - cbits);
      syms_step.reserve(n_free);
      for (std::uint32_t hi = 0u; hi < n_free; ++hi) {
        syms_step.push_back((hi << cbits) | cval);
      }
    } else {
      for (std::uint32_t r0 = 0u; r0 < 256u; ++r0) {
        const std::uint32_t w0 = fitq2_syav_decode_u8x4(r0, t) & 0xFFu;
        const float d0 = x0 - (static_cast<float>(w0) - centre) * unit;
        r0_order[r0] = {d0 * d0, r0};
      }
      std::partial_sort(r0_order.begin(), r0_order.begin() + r0_limit, r0_order.end(),
                        [](const auto& a, const auto& b) { return a.first < b.first; });
      syms_step.reserve(r0_limit * m_hi);
      for (std::uint32_t i = 0u; i < r0_limit; ++i) {
        const std::uint32_t lo = r0_order[i].second;
        for (std::uint32_t hi = 0u; hi < m_hi; ++hi) {
          syms_step.push_back((hi << 8u) | lo);
        }
      }
    }

    cands.clear();
    const std::uint32_t k_cur = static_cast<std::uint32_t>(beam.size());
    for (std::uint32_t j = 0u; j < k_cur; ++j) {
      const float base_cost = beam[j].cost;
      const std::uint32_t g_sh = beam[j].g << k_s;
      for (const std::uint32_t sym : syms_step) {
        const std::uint32_t st = g_sh | sym;
        const std::uint32_t r1 = st * kp;
        const std::uint32_t w = (r1 & 0x87878787u) * 0x11u + r1;
        const float d0 = x0 - (static_cast<float>(w & 0xFFu) - centre) * unit;
        const float d1 = x1 - (static_cast<float>((w >> 8u) & 0xFFu) - centre) * unit;
        const float d2 = x2 - (static_cast<float>((w >> 16u) & 0xFFu) - centre) * unit;
        const float d3 = x3 - (static_cast<float>((w >> 24u) & 0xFFu) - centre) * unit;
        const float e = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        cands.push_back({base_cost + e, st & mask_g, (j << 16u) | sym});
      }
    }

    std::sort(cands.begin(), cands.end(), [](const BeamCand& a, const BeamCand& b) {
      if (a.g_next != b.g_next) return a.g_next < b.g_next;
      return a.cost < b.cost;
    });
    std::size_t uniq = 0u;
    for (std::size_t i = 0u; i < cands.size(); ++i) {
      if (uniq == 0u || cands[i].g_next != cands[uniq - 1u].g_next) cands[uniq++] = cands[i];
    }
    cands.resize(uniq);

    const std::size_t next_k = std::min<std::size_t>(keep, cands.size());
    std::nth_element(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(next_k),
                     cands.end(), [](const BeamCand& a, const BeamCand& b) {
                       return a.cost < b.cost;
                     });
    std::sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(next_k),
              [](const BeamCand& a, const BeamCand& b) { return a.cost < b.cost; });

    beam.resize(next_k);
    for (std::size_t j = 0u; j < next_k; ++j) {
      beam[j] = {cands[j].cost, cands[j].g_next};
      bt[static_cast<std::size_t>(t) * keep + j] = cands[j].bt_pack;
    }
  }

  out_states.assign(n_steps, 0u);
  std::uint32_t cur = 0u;
  std::vector<std::uint32_t> syms(n_steps, 0u);
  for (std::int32_t t = static_cast<std::int32_t>(n_steps) - 1; t >= 0; --t) {
    const std::uint32_t pack = bt[static_cast<std::size_t>(t) * keep + cur];
    syms[static_cast<std::size_t>(t)] = pack & 0xFFFFu;
    cur = pack >> 16u;
  }
  std::uint32_t g = cstart.value_or(0u) & mask_g;
  for (std::uint32_t t = 0u; t < n_steps; ++t) {
    const std::uint32_t st = (g << k_s) | syms[t];
    out_states[t] = st;
    g = st & mask_g;
  }
}

}  // namespace detail

/// Encode one normalized 16x16 tile (`x_256`, row-major) with 2-pass circular tail-biting Viterbi.
/// Writes packed ring words into `out_words` (`fitq2_tile_words(code)` u32s) and decoded normalized
/// tile values into `out_dec_256`.
inline void encode_tile_tailbite_host(Fitq2Code code, const float x_256[256], std::uint32_t keep,
                                      std::uint32_t* out_words, float out_dec_256[256]) {
  const float centre = fitq2_centre(code);
  const float unit = fitq2_unit(code);
  if (code == Fitq2Code::T1p5 || code == Fitq2Code::T3p5 || code == Fitq2Code::T5p5) {
    const int f_bits = (code == Fitq2Code::T5p5) ? 4 : ((code == Fitq2Code::T3p5) ? 2 : 0);
    std::vector<std::uint32_t> st1, st2;
    std::vector<std::uint16_t> fp1, fp2;
    const std::uint32_t mask_g = (1u << 18u) - 1u;
    detail::run_split_viterbi_pass_host(x_256, 64u, 32u, keep, f_bits, true, 0u, std::nullopt,
                                        st1, fp1);
    const std::uint32_t ov = (st1[32u] >> 6u) & mask_g;
    detail::run_split_viterbi_pass_host(x_256, 64u, 0u, keep, f_bits, false, ov, ov, st2, fp2);

    std::uint32_t syms_c[64];
    for (std::uint32_t t = 0u; t < 64u; ++t) syms_c[t] = st2[t] & 0x3Fu;
    symbols_to_msb_ring_words_tile(syms_c, 6u, out_words);
    if (f_bits == 2 || f_bits == 4) {
      std::uint16_t f_arr[64];
      for (std::uint32_t t = 0u; t < 64u; ++t) f_arr[t] = fp2[t];
      if (f_bits == 2) pack_fine_words_f2_tile(f_arr, out_words + 12u);
      else pack_fine_words_f4_tile(f_arr, out_words + 12u);
    }
    for (std::uint32_t t = 0u; t < 64u; ++t) {
      const std::uint32_t packed =
          (f_bits == 4)
              ? fitq2_t5p5_decode_u8x4(st2[t], out_words[12u + (t >> 1u)], t)
              : ((f_bits == 2) ? fitq2_t3p5_decode_u8x4(st2[t], out_words[12u + (t >> 2u)], t)
                               : fitq2_t1p5_decode_u8x4(st2[t], t));
      for (std::uint32_t v = 0u; v < 4u; ++v) {
        const float q = static_cast<float>((packed >> (8u * v)) & 0xFFu);
        out_dec_256[t * 4u + v] = (q - centre) * unit;
      }
    }
  } else {
    const std::uint32_t k_s = fitq2_k_s(code);
    const std::uint32_t lg = 32u - k_s;
    const std::uint32_t mask_g = (1u << lg) - 1u;
    const std::uint32_t keep_p1 = std::min<std::uint32_t>(keep, std::max<std::uint32_t>(16u, keep / 2u));
    std::vector<std::uint32_t> st1, st2;
    // Pass 1: 20 steps = 12 warm-up (x[52..63]) + 8 lookahead (x[0..7]), shift=52%4==0.
    detail::run_syav_viterbi_pass_host(code, x_256, 20u, 52u, keep_p1, 0u, std::nullopt, st1);
    const std::uint32_t ov = (st1[12u] >> k_s) & mask_g;
    detail::run_syav_viterbi_pass_host(code, x_256, 64u, 0u, keep, ov, ov, st2);

    std::uint32_t syms[64];
    const std::uint32_t mask_s = (1u << k_s) - 1u;
    for (std::uint32_t t = 0u; t < 64u; ++t) {
      syms[t] = st2[t] & mask_s;
      const std::uint32_t packed = fitq2_syav_decode_u8x4(st2[t], t);
      for (std::uint32_t v = 0u; v < 4u; ++v) {
        const float q = static_cast<float>((packed >> (8u * v)) & 0xFFu);
        out_dec_256[t * 4u + v] = (q - centre) * unit;
      }
    }
    symbols_to_msb_ring_words_tile(syms, k_s, out_words);
  }
}

/// Reverse-LDLQ factorization: computes unit upper-triangular `U` (`cols x cols`, row-major)
/// and positive diagonal `D` such that `H_rot + damp * mean(diag(H_rot)) * I = U D U^T`.
inline bool factor_reverse_ldlq_f64(const double* h_rot, std::size_t cols, double damp,
                                    std::vector<float>& out_u_f32, std::vector<double>* out_d = nullptr) {
  std::vector<double> a(h_rot, h_rot + cols * cols);
  double diag_sum = 0.0;
  for (std::size_t i = 0u; i < cols; ++i) {
    for (std::size_t j = i + 1u; j < cols; ++j) {
      const double sym = 0.5 * (a[i * cols + j] + a[j * cols + i]);
      a[i * cols + j] = sym;
      a[j * cols + i] = sym;
    }
    diag_sum += std::max(0.0, a[i * cols + i]);
  }
  const double mean_diag = std::max(1e-12, diag_sum / static_cast<double>(std::max<std::size_t>(1u, cols)));
  const double ridge = damp * mean_diag;
  for (std::size_t i = 0u; i < cols; ++i) a[i * cols + i] += ridge;

  const double floor_d = 1e-8 * mean_diag;
  std::vector<double> d_vec(cols, 0.0);
  out_u_f32.assign(cols * cols, 0.0f);

  for (std::size_t j_rev = 0u; j_rev < cols; ++j_rev) {
    const std::size_t j = cols - 1u - j_rev;
    const double dj = std::max(floor_d, a[j * cols + j]);
    d_vec[j] = dj;
    const double inv_dj = 1.0 / dj;
    out_u_f32[j * cols + j] = 1.0f;
    for (std::size_t i = 0u; i < j; ++i) {
      const double u_ij = a[i * cols + j] * inv_dj;
      a[i * cols + j] = u_ij;
      out_u_f32[i * cols + j] = static_cast<float>(u_ij);
    }
    for (std::size_t i = 0u; i < j; ++i) {
      const double scale = dj * a[i * cols + j];
      if (scale == 0.0) continue;
      for (std::size_t k = i; k < j; ++k) {
        a[i * cols + k] -= scale * a[k * cols + j];
      }
    }
    for (std::size_t i = 0u; i < j; ++i) {
      for (std::size_t k = i + 1u; k < j; ++k) a[k * cols + i] = a[i * cols + k];
    }
  }
  if (out_d != nullptr) *out_d = std::move(d_vec);
  return true;
}

/// Block-128 Reverse-LDLQ factorization with global-mean-diag damping consistency:
/// Computes unit upper-triangular `U_b` (`128 x 128`) for each superblock `b = 0..(cols/128)-1`.
inline bool factor_reverse_ldlq_blk128_f64(const double* h_rot_blk128, std::size_t cols, double damp,
                                           std::vector<float>& out_u_blk128_f32) {
  const std::size_t n_blk = cols / 128u;
  double diag_sum = 0.0;
  for (std::size_t b = 0u; b < n_blk; ++b) {
    const double* hb = h_rot_blk128 + b * 128u * 128u;
    for (std::size_t i = 0u; i < 128u; ++i) diag_sum += std::max(0.0, hb[i * 128u + i]);
  }
  const double mean_diag =
      std::max(1e-12, diag_sum / static_cast<double>(std::max<std::size_t>(1u, cols)));
  const double ridge = damp * mean_diag;
  const double floor_d = 1e-8 * mean_diag;

  out_u_blk128_f32.assign(n_blk * 128u * 128u, 0.0f);
  std::vector<double> a(128u * 128u);
  for (std::size_t b = 0u; b < n_blk; ++b) {
    const double* hb = h_rot_blk128 + b * 128u * 128u;
    float* ub = out_u_blk128_f32.data() + b * 128u * 128u;
    for (std::size_t i = 0u; i < 128u; ++i) {
      a[i * 128u + i] = hb[i * 128u + i] + ridge;
      for (std::size_t j = i + 1u; j < 128u; ++j) {
        const double sym = 0.5 * (hb[i * 128u + j] + hb[j * 128u + i]);
        a[i * 128u + j] = sym;
        a[j * 128u + i] = sym;
      }
    }
    for (std::size_t j_rev = 0u; j_rev < 128u; ++j_rev) {
      const std::size_t j = 127u - j_rev;
      const double dj = std::max(floor_d, a[j * 128u + j]);
      const double inv_dj = 1.0 / dj;
      ub[j * 128u + j] = 1.0f;
      for (std::size_t i = 0u; i < j; ++i) {
        const double u_ij = a[i * 128u + j] * inv_dj;
        a[i * 128u + j] = u_ij;
        ub[i * 128u + j] = static_cast<float>(u_ij);
      }
      for (std::size_t i = 0u; i < j; ++i) {
        const double scale = dj * a[i * 128u + j];
        if (scale == 0.0) continue;
        for (std::size_t k = i; k < j; ++k) a[i * 128u + k] -= scale * a[k * 128u + j];
      }
      for (std::size_t i = 0u; i < j; ++i) {
        for (std::size_t k = i + 1u; k < j; ++k) a[k * 128u + i] = a[i * 128u + k];
      }
    }
  }
  return true;
}

struct Fitq2QuantResult {
  std::vector<std::uint8_t> blob;
  double snr_before_refit_db = 0.0;
  double snr_after_refit_db = 0.0;
  double rel_err = 0.0;
  double h_err_abs = 0.0;
  double selected_damp = 0.0;
};

struct Fitq2QuantOptions {
  std::uint32_t beam_width = 64u;
  bool row_scale_refit = true;
  std::vector<double> damp_candidates = {1e-3, 1e-2, 5e-2};
};

/// Quantize `[rows, cols]` matrix on host using SUH Hadamard-128 + Block-16 Reverse-LDLQ
/// (with optional multi-damping Cholesky selection when `h_orig != nullptr`) + circular
/// tail-biting Viterbi + closed-form FP32 optimal per-row scale refit.
inline bool quantize_matrix_fitq2_host(const float* w_orig, std::uint32_t rows, std::uint32_t cols,
                                       Fitq2Code code, std::uint64_t suh_seed,
                                       const double* h_orig, const Fitq2QuantOptions& opts,
                                       Fitq2QuantResult& out, std::string& err) {
  if (rows == 0u || cols == 0u || (rows % 16u) != 0u || (cols % 128u) != 0u) {
    err = "quantize_matrix_fitq2_host requires rows % 16 == 0 and cols % 128 == 0";
    return false;
  }
  std::vector<float> suh_signs;
  std::vector<std::uint8_t> suh_bits;
  make_suh_signs(cols, suh_seed, suh_signs, suh_bits);

  const std::vector<float> w_rot_orig = had128_fwd_rows(w_orig, rows, cols, suh_signs.data());
  const float gamma = fitq2_syav_prescale(code);
  std::vector<float> s_row_init(rows, 1.0f);
  for (std::uint32_t r = 0u; r < rows; ++r) {
    double ss = 0.0;
    const float* row = w_rot_orig.data() + static_cast<std::size_t>(r) * cols;
    for (std::uint32_t c = 0u; c < cols; ++c) ss += static_cast<double>(row[c]) * row[c];
    const float rms = static_cast<float>(std::sqrt(ss / static_cast<double>(cols)));
    s_row_init[r] = (rms > 1e-12f && std::isfinite(rms)) ? (rms * gamma) : 1.0f;
  }

  std::vector<double> h_rot;
  if (h_orig != nullptr) {
    h_rot = had128_fwd_hessian(h_orig, cols, suh_signs.data());
  }

  const std::vector<double> damps =
      (h_orig != nullptr && !opts.damp_candidates.empty()) ? opts.damp_candidates : std::vector<double>{0.0};

  const std::size_t tr = rows / 16u;
  const std::size_t tc = cols / 16u;
  const std::size_t tw = fitq2_tile_words(code);

  bool have_best = false;
  double best_metric = std::numeric_limits<double>::infinity();

  for (const double damp : damps) {
    std::vector<float> u_mat;
    if (h_orig != nullptr) {
      factor_reverse_ldlq_f64(h_rot.data(), cols, damp, u_mat);
    }

    std::vector<std::uint32_t> tile_words_all(tr * tc * tw, 0u);
    std::vector<float> w_acc(static_cast<std::size_t>(rows) * cols, 0.0f);
    std::vector<float> q_rot(static_cast<std::size_t>(rows) * cols, 0.0f);

    float x_tile[256];
    float dec_tile[256];
    std::uint32_t words_tile[44];

    for (std::size_t ct = 0u; ct < tc; ++ct) {
      const std::size_t c0 = ct * 16u;
      const std::size_t c1 = c0 + 16u;
      const std::size_t rest = cols - c1;
      for (std::size_t rt = 0u; rt < tr; ++rt) {
        const std::size_t r0 = rt * 16u;
        for (std::size_t lr = 0u; lr < 16u; ++lr) {
          const std::size_t row = r0 + lr;
          const float inv_s = 1.0f / s_row_init[row];
          const float* wr = w_rot_orig.data() + row * cols + c0;
          if (!u_mat.empty()) {
            const float* ar = w_acc.data() + row * cols + c0;
            float x16[16];
            for (std::size_t j = 0u; j < 16u; ++j) {
              float v = ar[j];
              for (std::size_t i = 0u; i < j; ++i) {
                v -= x16[i] * u_mat[(c0 + i) * cols + (c0 + j)];
              }
              x16[j] = v;
              x_tile[lr * 16u + j] = (wr[j] + v) * inv_s;
            }
          } else {
            for (std::size_t j = 0u; j < 16u; ++j) x_tile[lr * 16u + j] = wr[j] * inv_s;
          }
        }

        encode_tile_tailbite_host(code, x_tile, opts.beam_width, words_tile, dec_tile);
        std::memcpy(tile_words_all.data() + (rt * tc + ct) * tw, words_tile, tw * sizeof(std::uint32_t));

        for (std::size_t lr = 0u; lr < 16u; ++lr) {
          const std::size_t row = r0 + lr;
          const float s = s_row_init[row];
          float* qr = q_rot.data() + row * cols + c0;
          const float* wr = w_rot_orig.data() + row * cols + c0;
          float e16[16];
          for (std::size_t lc = 0u; lc < 16u; ++lc) {
            const float qv = dec_tile[lr * 16u + lc] * s;
            qr[lc] = qv;
            e16[lc] = wr[lc] - qv;
          }
          if (!u_mat.empty() && rest > 0u) {
            float* wa = w_acc.data() + row * cols + c1;
            for (std::size_t k = 0u; k < 16u; ++k) {
              const float ek = e16[k];
              if (ek == 0.0f) continue;
              const float* urow = u_mat.data() + (c0 + k) * cols + c1;
              for (std::size_t j = 0u; j < rest; ++j) wa[j] += ek * urow[j];
            }
          }
        }
      }
    }

    // Evaluate H-weighted (or Euclidean) error + optimal per-row scale refit.
    std::vector<float> s_final = s_row_init;
    double whw_tot = 0.0;
    double e1_tot = 0.0;
    double e2_tot = 0.0;

    if (h_orig == nullptr) {
      for (std::size_t r = 0u; r < rows; ++r) {
        const float* wr = w_rot_orig.data() + r * cols;
        const float* qr = q_rot.data() + r * cols;
        double num = 0.0, den = 0.0, ww = 0.0, e1 = 0.0;
        for (std::size_t c = 0u; c < cols; ++c) {
          const double wv = wr[c], qv = qr[c];
          num += wv * qv;
          den += qv * qv;
          ww += wv * wv;
          const double d = wv - qv;
          e1 += d * d;
        }
        const double alpha = (opts.row_scale_refit && den > 1e-30 && std::isfinite(num)) ? (num / den) : 1.0;
        s_final[r] = s_row_init[r] * static_cast<float>(alpha);
        const double e2 = std::max(0.0, ww - 2.0 * alpha * num + alpha * alpha * den);
        whw_tot += ww;
        e1_tot += e1;
        e2_tot += e2;
      }
    } else {
      const std::vector<float> q_orig = had128_inv_rows(q_rot.data(), rows, cols, suh_signs.data());
      std::vector<double> wh(cols), qh(cols);
      for (std::size_t r = 0u; r < rows; ++r) {
        const float* wr = w_orig + r * cols;
        const float* qr = q_orig.data() + r * cols;
        std::fill(wh.begin(), wh.end(), 0.0);
        std::fill(qh.begin(), qh.end(), 0.0);
        for (std::size_t j = 0u; j < cols; ++j) {
          const double wj = wr[j], qj = qr[j];
          const double* hrow = h_orig + j * cols;
          for (std::size_t k = 0u; k < cols; ++k) {
            wh[k] += wj * hrow[k];
            qh[k] += qj * hrow[k];
          }
        }
        double num = 0.0, den = 0.0, ww = 0.0, e1 = 0.0;
        for (std::size_t k = 0u; k < cols; ++k) {
          const double wk = wr[k], qk = qr[k];
          num += qh[k] * wk;
          den += qh[k] * qk;
          ww += wh[k] * wk;
          e1 += (wh[k] - qh[k]) * (wk - qk);
        }
        const double alpha = (opts.row_scale_refit && den > 1e-30 && std::isfinite(num)) ? (num / den) : 1.0;
        s_final[r] = s_row_init[r] * static_cast<float>(alpha);
        const double e2 = std::max(0.0, ww - 2.0 * alpha * num + alpha * alpha * den);
        whw_tot += std::max(0.0, ww);
        e1_tot += std::max(0.0, e1);
        e2_tot += e2;
      }
    }

    if (!have_best || e2_tot < best_metric) {
      have_best = true;
      best_metric = e2_tot;
      const double rel1 = std::max(1e-16, e1_tot / std::max(1e-30, whw_tot));
      const double rel2 = std::max(1e-16, e2_tot / std::max(1e-30, whw_tot));
      Fitq2QuantResult cand{};
      if (!pack_fitq2_matrix(code, rows, cols, tile_words_all, s_final, &suh_bits, cand.blob, err)) {
        return false;
      }
      cand.snr_before_refit_db = 10.0 * std::log10(1.0 / rel1);
      cand.snr_after_refit_db = 10.0 * std::log10(1.0 / rel2);
      cand.rel_err = rel2;
      cand.h_err_abs = e2_tot;
      cand.selected_damp = damp;
      out = std::move(cand);
    }
  }
  return have_best;
}

// ============================================================================
// 6. IEEE-754 FP16 / BF16, Q8_0 (34 B/32), and Q6_K (210 B/256) Codecs
// ============================================================================

DORY2_HD inline std::uint16_t f32_to_bf16_bits(float f) noexcept {
  std::uint32_t u = 0u;
  std::memcpy(&u, &f, 4u);
  if ((u & 0x7F800000u) == 0x7F800000u) {
    return static_cast<std::uint16_t>((u >> 16u) | ((u & 0x007FFFFFu) ? 1u : 0u));
  }
  const std::uint32_t lsb = (u >> 16u) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<std::uint16_t>(u >> 16u);
}

DORY2_HD inline float bf16_bits_to_f32(std::uint16_t b) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, 4u);
  return f;
}

DORY2_HD inline std::uint16_t f32_to_f16_bits(float f) noexcept {
  std::uint32_t x = 0u;
  std::memcpy(&x, &f, 4u);
  const std::uint32_t sign = (x >> 16u) & 0x8000u;
  std::uint32_t mant = x & 0x007FFFFFu;
  std::int32_t exp = static_cast<std::int32_t>((x >> 23u) & 0xFFu) - 127 + 15;
  if (exp >= 31) {
    if (exp == 128 + 15 && mant != 0u) return static_cast<std::uint16_t>(sign | 0x7E00u);
    return static_cast<std::uint16_t>(sign | 0x7C00u);
  }
  if (exp <= 0) {
    if (exp < -10) return static_cast<std::uint16_t>(sign);
    mant |= 0x00800000u;
    const std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
    std::uint32_t half_m = mant >> shift;
    const std::uint32_t rem = mant & ((1u << shift) - 1u);
    const std::uint32_t half_bit = 1u << (shift - 1u);
    if (rem > half_bit || (rem == half_bit && (half_m & 1u) != 0u)) ++half_m;
    return static_cast<std::uint16_t>(sign | half_m);
  }
  std::uint32_t out = sign | (static_cast<std::uint32_t>(exp) << 10u) | (mant >> 13u);
  const std::uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (out & 1u) != 0u)) ++out;
  return static_cast<std::uint16_t>(out);
}

DORY2_HD inline float f16_bits_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16u;
  std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10u) & 0x1Fu;
  std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x03FFu;
  std::uint32_t out = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      exp = 127u - 14u;
      while ((mant & 0x0400u) == 0u) {
        mant <<= 1u;
        --exp;
      }
      mant &= 0x03FFu;
      out = sign | (exp << 23u) | (mant << 13u);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13u);
  } else {
    out = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, 4u);
  return f;
}

inline bool quant_q8_0(const float* vals, std::size_t n, std::vector<std::uint8_t>& out,
                       std::string& err) {
  if ((n % 32u) != 0u) {
    err = "Q8_0 requires count divisible by 32";
    return false;
  }
  const std::size_t nb = n / 32u;
  out.resize(nb * 34u);
  for (std::size_t b = 0u; b < nb; ++b) {
    const float* blk = vals + b * 32u;
    std::uint8_t* dst = out.data() + b * 34u;
    float amax = 0.0f;
    for (std::size_t j = 0u; j < 32u; ++j) {
      const float ax = std::fabs(blk[j]);
      if (ax > amax) amax = ax;
    }
    const std::uint16_t d_bits = f32_to_f16_bits(amax / 127.0f);
    const float d = f16_bits_to_f32(d_bits);
    std::memcpy(dst, &d_bits, 2u);
    if (d == 0.0f) {
      std::memset(dst + 2u, 0, 32u);
    } else {
      const float inv_d = 1.0f / d;
      for (std::size_t j = 0u; j < 32u; ++j) {
        const float qf = std::clamp(std::round(blk[j] * inv_d), -127.0f, 127.0f);
        dst[2u + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qf));
      }
    }
  }
  return true;
}

inline bool dequant_q8_0(const std::uint8_t* raw, std::size_t n, std::vector<float>& out,
                         std::string& err) {
  if ((n % 32u) != 0u) {
    err = "Q8_0 dequant requires count divisible by 32";
    return false;
  }
  const std::size_t nb = n / 32u;
  out.resize(n);
  for (std::size_t b = 0u; b < nb; ++b) {
    const std::uint8_t* src = raw + b * 34u;
    std::uint16_t d_bits = 0u;
    std::memcpy(&d_bits, src, 2u);
    const float d = f16_bits_to_f32(d_bits);
    for (std::size_t j = 0u; j < 32u; ++j) {
      out[b * 32u + j] = static_cast<float>(static_cast<std::int8_t>(src[2u + j])) * d;
    }
  }
  return true;
}

/// Exact GGUF `block_q6_K` encoder (`256` floats -> `210` bytes: `ql[128], qh[64], scales[16], d[2]`).
inline bool quant_q6_k(const float* vals, std::size_t n, std::vector<std::uint8_t>& out,
                       std::string& err) {
  if ((n % 256u) != 0u) {
    err = "Q6_K requires count divisible by 256";
    return false;
  }
  const std::size_t nb = n / 256u;
  out.assign(nb * 210u, 0u);
  for (std::size_t bi = 0u; bi < nb; ++bi) {
    const float* x = vals + bi * 256u;
    std::uint8_t* dst = out.data() + bi * 210u;
    float raw_scales[16];
    float max_abs_scale = 0.0f;
    for (std::size_t sg = 0u; sg < 16u; ++sg) {
      float max_x = 0.0f, amax = 0.0f;
      for (std::size_t j = 0u; j < 16u; ++j) {
        const float v = x[sg * 16u + j];
        if (std::fabs(v) > amax) {
          amax = std::fabs(v);
          max_x = v;
        }
      }
      const float sc = (max_x >= 0.0f) ? (max_x / 31.0f) : (-max_x / 32.0f);
      raw_scales[sg] = sc;
      if (std::fabs(sc) > max_abs_scale) max_abs_scale = std::fabs(sc);
    }
    if (max_abs_scale == 0.0f) continue;
    const std::uint16_t d_bits = f32_to_f16_bits(max_abs_scale / 127.0f);
    const float d = f16_bits_to_f32(d_bits);
    if (d == 0.0f) continue;
    const float inv_d = 1.0f / d;

    std::uint8_t q_vals[256];
    std::int8_t sc_i8[16];
    for (std::size_t sg = 0u; sg < 16u; ++sg) {
      const auto q_sc = static_cast<std::int8_t>(std::clamp(std::round(raw_scales[sg] * inv_d), -127.0f, 127.0f));
      sc_i8[sg] = q_sc;
      const float eff_sc = d * static_cast<float>(q_sc);
      if (eff_sc == 0.0f) {
        for (std::size_t j = 0u; j < 16u; ++j) q_vals[sg * 16u + j] = 32u;
      } else {
        const float inv_eff = 1.0f / eff_sc;
        for (std::size_t j = 0u; j < 16u; ++j) {
          const int q = static_cast<int>(std::clamp(std::round(x[sg * 16u + j] * inv_eff), -32.0f, 31.0f));
          q_vals[sg * 16u + j] = static_cast<std::uint8_t>(q + 32);
        }
      }
    }

    std::uint8_t* ql = dst;
    std::uint8_t* qh = dst + 128u;
    std::uint8_t* scales_b = dst + 192u;
    std::uint8_t* d_b = dst + 208u;
    for (std::size_t half_idx = 0u; half_idx < 2u; ++half_idx) {
      const std::size_t q_off = half_idx * 128u;
      const std::size_t ql_off = half_idx * 64u;
      const std::size_t qh_off = half_idx * 32u;
      for (std::size_t l = 0u; l < 32u; ++l) {
        const std::uint8_t q1 = q_vals[q_off + l];
        const std::uint8_t q2 = q_vals[q_off + l + 32u];
        const std::uint8_t q3 = q_vals[q_off + l + 64u];
        const std::uint8_t q4 = q_vals[q_off + l + 96u];
        ql[ql_off + l] = static_cast<std::uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4u));
        ql[ql_off + l + 32u] = static_cast<std::uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4u));
        qh[qh_off + l] = static_cast<std::uint8_t>(((q1 >> 4u) & 3u) | (((q2 >> 4u) & 3u) << 2u) |
                                                   (((q3 >> 4u) & 3u) << 4u) |
                                                   (((q4 >> 4u) & 3u) << 6u));
      }
    }
    for (std::size_t sg = 0u; sg < 16u; ++sg) scales_b[sg] = static_cast<std::uint8_t>(sc_i8[sg]);
    std::memcpy(d_b, &d_bits, 2u);
  }
  return true;
}

inline bool dequant_q6_k(const std::uint8_t* raw, std::size_t n, std::vector<float>& out,
                         std::string& err) {
  if ((n % 256u) != 0u) {
    err = "Q6_K dequant requires count divisible by 256";
    return false;
  }
  const std::size_t nb = n / 256u;
  out.assign(n, 0.0f);
  for (std::size_t bi = 0u; bi < nb; ++bi) {
    const std::uint8_t* blk = raw + bi * 210u;
    const std::uint8_t* ql = blk;
    const std::uint8_t* qh = blk + 128u;
    const std::uint8_t* sc = blk + 192u;
    std::uint16_t d_bits = 0u;
    std::memcpy(&d_bits, blk + 208u, 2u);
    const float d = f16_bits_to_f32(d_bits);
    float* y = out.data() + bi * 256u;
    for (std::size_t half_idx = 0u; half_idx < 2u; ++half_idx) {
      const std::size_t y_off = half_idx * 128u;
      const std::size_t ql_off = half_idx * 64u;
      const std::size_t qh_off = half_idx * 32u;
      const std::size_t sc_off = half_idx * 8u;
      for (std::size_t l = 0u; l < 32u; ++l) {
        const std::size_t is = l / 16u;
        const int q1 = static_cast<int>((ql[ql_off + l] & 0x0Fu) | ((qh[qh_off + l] & 3u) << 4u)) - 32;
        const int q2 = static_cast<int>((ql[ql_off + l + 32u] & 0x0Fu) | (((qh[qh_off + l] >> 2u) & 3u) << 4u)) - 32;
        const int q3 = static_cast<int>((ql[ql_off + l] >> 4u) | (((qh[qh_off + l] >> 4u) & 3u) << 4u)) - 32;
        const int q4 = static_cast<int>((ql[ql_off + l + 32u] >> 4u) | (((qh[qh_off + l] >> 6u) & 3u) << 4u)) - 32;
        y[y_off + l] = d * static_cast<float>(static_cast<std::int8_t>(sc[sc_off + is])) * static_cast<float>(q1);
        y[y_off + l + 32u] = d * static_cast<float>(static_cast<std::int8_t>(sc[sc_off + is + 2u])) * static_cast<float>(q2);
        y[y_off + l + 64u] = d * static_cast<float>(static_cast<std::int8_t>(sc[sc_off + is + 4u])) * static_cast<float>(q3);
        y[y_off + l + 96u] = d * static_cast<float>(static_cast<std::int8_t>(sc[sc_off + is + 6u])) * static_cast<float>(q4);
      }
    }
  }
  return true;
}

inline std::vector<std::uint8_t> encode_bf16_bytes(const float* vals, std::size_t n) {
  std::vector<std::uint8_t> out(n * 2u);
  for (std::size_t i = 0u; i < n; ++i) {
    const std::uint16_t b = f32_to_bf16_bits(vals[i]);
    std::memcpy(out.data() + i * 2u, &b, 2u);
  }
  return out;
}

inline std::vector<std::uint8_t> encode_bf16_bytes(const std::uint16_t* bf16_words, std::size_t n) {
  std::vector<std::uint8_t> out(n * 2u);
  if (n > 0u) std::memcpy(out.data(), bf16_words, n * 2u);
  return out;
}

inline std::vector<std::uint8_t> encode_f32_bytes(const float* vals, std::size_t n) {
  std::vector<std::uint8_t> out(n * 4u);
  std::memcpy(out.data(), vals, n * 4u);
  return out;
}

// ============================================================================
// 7. GGUF v3 Streaming Writer & Reader (32-Byte Alignment)
// ============================================================================

inline constexpr std::uint32_t kGgufVersion = 3u;
inline constexpr std::size_t kGgufAlignment = 32u;

inline constexpr std::uint32_t kGgufValU32 = 4u;
inline constexpr std::uint32_t kGgufValI32 = 5u;
inline constexpr std::uint32_t kGgufValF32 = 6u;
inline constexpr std::uint32_t kGgufValBool = 7u;
inline constexpr std::uint32_t kGgufValString = 8u;
inline constexpr std::uint32_t kGgufValArray = 9u;
inline constexpr std::uint32_t kGgufValU64 = 10u;

inline constexpr std::uint32_t kGgufTypeF32 = 0u;
inline constexpr std::uint32_t kGgufTypeF16 = 1u;
inline constexpr std::uint32_t kGgufTypeQ8_0 = 8u;
inline constexpr std::uint32_t kGgufTypeQ6_K = 14u;
inline constexpr std::uint32_t kGgufTypeI8 = 24u;
inline constexpr std::uint32_t kGgufTypeBF16 = 30u;

inline std::uint64_t gguf_align_up(std::uint64_t n, std::uint64_t align = kGgufAlignment) noexcept {
  const std::uint64_t r = n % align;
  return (r == 0u) ? n : (n + (align - r));
}

struct GgufKv {
  std::string key;
  std::uint32_t val_type = kGgufValString;
  std::string str_val;
  std::uint32_t u32_val = 0u;
  std::int32_t i32_val = 0;
  std::uint64_t u64_val = 0u;
  float f32_val = 0.0f;
  bool bool_val = false;
  std::vector<std::string> str_array;
  std::vector<std::uint32_t> u32_array;

  static GgufKv make_str(std::string k, std::string v) {
    GgufKv kv;
    kv.key = std::move(k);
    kv.val_type = kGgufValString;
    kv.str_val = std::move(v);
    return kv;
  }
  static GgufKv make_u32(std::string k, std::uint32_t v) {
    GgufKv kv;
    kv.key = std::move(k);
    kv.val_type = kGgufValU32;
    kv.u32_val = v;
    return kv;
  }
  static GgufKv make_i32(std::string k, std::int32_t v) {
    GgufKv kv;
    kv.key = std::move(k);
    kv.val_type = kGgufValI32;
    kv.i32_val = v;
    return kv;
  }
  static GgufKv make_u64(std::string k, std::uint64_t v) {
    GgufKv kv;
    kv.key = std::move(k);
    kv.val_type = kGgufValU64;
    kv.u64_val = v;
    return kv;
  }
  static GgufKv make_f32(std::string k, float v) {
    GgufKv kv;
    kv.key = std::move(k);
    kv.val_type = kGgufValF32;
    kv.f32_val = v;
    return kv;
  }
  static GgufKv make_bool(std::string k, bool v) {
    GgufKv kv;
    kv.key = std::move(k);
    kv.val_type = kGgufValBool;
    kv.bool_val = v;
    return kv;
  }
  static GgufKv make_str_array(std::string k, std::vector<std::string> v) {
    GgufKv kv;
    kv.key = std::move(k);
    kv.val_type = kGgufValArray;
    kv.str_array = std::move(v);
    return kv;
  }
};

struct GgufTensorSpec {
  std::string name;
  std::vector<std::uint64_t> ne;  // GGUF order: ne[0] is fastest axis
  std::uint32_t dtype = kGgufTypeF32;
  std::uint64_t byte_size = 0u;
  std::uint64_t offset = 0u;      // relative to data section start
};

class GgufStreamingWriter {
 public:
  bool begin(const std::string& path, const std::vector<GgufKv>& kvs,
             std::vector<GgufTensorSpec>& specs, std::string& err) {
    out_.open(path, std::ios::binary | std::ios::trunc);
    if (!out_) {
      err = "cannot open GGUF output path: " + path;
      return false;
    }
    written_ = 0u;
    specs_ = specs;
    next_tensor_idx_ = 0u;

    const char magic[4] = {'G', 'G', 'U', 'F'};
    write_raw(magic, 4u);
    write_pod(kGgufVersion);
    write_pod(static_cast<std::uint64_t>(specs_.size()));
    write_pod(static_cast<std::uint64_t>(kvs.size()));

    for (const auto& kv : kvs) {
      write_str(kv.key);
      write_pod(kv.val_type);
      switch (kv.val_type) {
        case kGgufValString: write_str(kv.str_val); break;
        case kGgufValU32: write_pod(kv.u32_val); break;
        case kGgufValI32: write_pod(kv.i32_val); break;
        case kGgufValU64: write_pod(kv.u64_val); break;
        case kGgufValF32: write_pod(kv.f32_val); break;
        case kGgufValBool: {
          const std::uint8_t b = kv.bool_val ? 1u : 0u;
          write_pod(b);
          break;
        }
        case kGgufValArray: {
          if (!kv.str_array.empty() || kv.u32_array.empty()) {
            write_pod(kGgufValString);
            write_pod(static_cast<std::uint64_t>(kv.str_array.size()));
            for (const auto& s : kv.str_array) write_str(s);
          } else {
            write_pod(kGgufValU32);
            write_pod(static_cast<std::uint64_t>(kv.u32_array.size()));
            for (const auto v : kv.u32_array) write_pod(v);
          }
          break;
        }
        default: err = "unsupported GGUF KV val_type"; return false;
      }
    }

    std::uint64_t off = 0u;
    for (std::size_t i = 0u; i < specs_.size(); ++i) {
      specs_[i].offset = off;
      specs[i].offset = off;
      write_str(specs_[i].name);
      write_pod(static_cast<std::uint32_t>(specs_[i].ne.size()));
      for (const std::uint64_t d : specs_[i].ne) write_pod(d);
      write_pod(specs_[i].dtype);
      write_pod(specs_[i].offset);
      off += gguf_align_up(specs_[i].byte_size, kGgufAlignment);
    }
    write_pad(kGgufAlignment);
    data_start_ = written_;
    if (!out_) {
      err = "I/O error writing GGUF header";
      return false;
    }
    return true;
  }

  bool write_next_tensor(const std::string& expected_name, const std::uint8_t* data,
                         std::size_t nbytes, std::string& err) {
    if (next_tensor_idx_ >= specs_.size()) {
      err = "too many tensors written to GGUF";
      return false;
    }
    const auto& sp = specs_[next_tensor_idx_];
    if (sp.name != expected_name) {
      err = "GGUF tensor order mismatch: expected " + sp.name + ", got " + expected_name;
      return false;
    }
    if (nbytes != sp.byte_size) {
      err = "GGUF tensor byte_size mismatch for " + sp.name + ": expected " +
            std::to_string(sp.byte_size) + ", got " + std::to_string(nbytes);
      return false;
    }
    if (written_ - data_start_ != sp.offset) {
      err = "GGUF tensor alignment offset drift at " + sp.name;
      return false;
    }
    write_raw(data, nbytes);
    write_pad(kGgufAlignment);
    ++next_tensor_idx_;
    if (!out_) {
      err = "I/O error writing GGUF tensor " + sp.name;
      return false;
    }
    return true;
  }

  bool finish(std::string& err) {
    if (next_tensor_idx_ != specs_.size()) {
      err = "GGUF finished with unwritten tensors (" + std::to_string(next_tensor_idx_) + "/" +
            std::to_string(specs_.size()) + ")";
      return false;
    }
    out_.flush();
    out_.close();
    return true;
  }

  [[nodiscard]] std::uint64_t bytes_written() const noexcept { return written_; }

 private:
  void write_raw(const void* p, std::size_t n) {
    out_.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n));
    written_ += n;
  }
  template <typename T>
  void write_pod(const T& v) {
    write_raw(&v, sizeof(T));
  }
  void write_str(const std::string& s) {
    write_pod(static_cast<std::uint64_t>(s.size()));
    if (!s.empty()) write_raw(s.data(), s.size());
  }
  void write_pad(std::size_t align) {
    const std::uint64_t target = gguf_align_up(written_, align);
    const std::size_t pad = static_cast<std::size_t>(target - written_);
    if (pad > 0u) {
      static constexpr std::uint8_t kZeros[64] = {};
      std::size_t left = pad;
      while (left > 0u) {
        const std::size_t chunk = std::min<std::size_t>(left, sizeof(kZeros));
        write_raw(kZeros, chunk);
        left -= chunk;
      }
    }
  }

  std::ofstream out_;
  std::uint64_t written_ = 0u;
  std::uint64_t data_start_ = 0u;
  std::vector<GgufTensorSpec> specs_;
  std::size_t next_tensor_idx_ = 0u;
};

struct GgufParsedFile {
  std::uint32_t version = 0u;
  std::map<std::string, GgufKv> kvs;
  std::map<std::string, GgufTensorSpec> tensors;
  std::uint64_t data_start = 0u;
};

inline bool parse_gguf_header(const std::string& path, GgufParsedFile& out, std::string& err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    err = "cannot open GGUF file: " + path;
    return false;
  }
  auto read_pod = [&](auto& v) -> bool {
    in.read(reinterpret_cast<char*>(&v), sizeof(v));
    return static_cast<bool>(in);
  };
  auto read_str = [&](std::string& s) -> bool {
    std::uint64_t len = 0u;
    if (!read_pod(len) || len > 16ull * 1024ull * 1024ull) return false;
    s.resize(static_cast<std::size_t>(len));
    if (len > 0u) in.read(s.data(), static_cast<std::streamsize>(len));
    return static_cast<bool>(in);
  };

  char magic[4] = {};
  in.read(magic, 4);
  if (!in || std::memcmp(magic, "GGUF", 4) != 0) {
    err = "bad GGUF magic";
    return false;
  }
  std::uint64_t n_tensors = 0u, n_kv = 0u;
  if (!read_pod(out.version) || !read_pod(n_tensors) || !read_pod(n_kv)) {
    err = "truncated GGUF header";
    return false;
  }
  if (out.version != kGgufVersion) {
    err = "unsupported GGUF version";
    return false;
  }
  out.kvs.clear();
  out.tensors.clear();
  for (std::uint64_t i = 0u; i < n_kv; ++i) {
    GgufKv kv;
    if (!read_str(kv.key) || !read_pod(kv.val_type)) {
      err = "truncated GGUF KV";
      return false;
    }
    switch (kv.val_type) {
      case kGgufValString:
        if (!read_str(kv.str_val)) return false;
        break;
      case kGgufValU32:
        if (!read_pod(kv.u32_val)) return false;
        break;
      case kGgufValI32:
        if (!read_pod(kv.i32_val)) return false;
        break;
      case kGgufValU64:
        if (!read_pod(kv.u64_val)) return false;
        break;
      case kGgufValF32:
        if (!read_pod(kv.f32_val)) return false;
        break;
      case kGgufValBool: {
        std::uint8_t b = 0u;
        if (!read_pod(b)) return false;
        kv.bool_val = (b != 0u);
        break;
      }
      case kGgufValArray: {
        std::uint32_t elem_type = 0u;
        std::uint64_t len = 0u;
        if (!read_pod(elem_type) || !read_pod(len)) return false;
        if (elem_type == kGgufValString) {
          kv.str_array.resize(static_cast<std::size_t>(len));
          for (std::uint64_t k = 0u; k < len; ++k) {
            if (!read_str(kv.str_array[static_cast<std::size_t>(k)])) return false;
          }
        } else if (elem_type == kGgufValU32) {
          kv.u32_array.resize(static_cast<std::size_t>(len));
          for (std::uint64_t k = 0u; k < len; ++k) {
            if (!read_pod(kv.u32_array[static_cast<std::size_t>(k)])) return false;
          }
        } else {
          err = "unsupported GGUF array element type";
          return false;
        }
        break;
      }
      default: err = "unsupported GGUF KV value type"; return false;
    }
    out.kvs[kv.key] = std::move(kv);
  }

  for (std::uint64_t i = 0u; i < n_tensors; ++i) {
    GgufTensorSpec sp;
    std::uint32_t ndim = 0u;
    if (!read_str(sp.name) || !read_pod(ndim) || ndim > 8u) {
      err = "truncated GGUF tensor spec";
      return false;
    }
    sp.ne.resize(ndim);
    for (std::uint32_t d = 0u; d < ndim; ++d) {
      if (!read_pod(sp.ne[d])) return false;
    }
    if (!read_pod(sp.dtype) || !read_pod(sp.offset)) return false;
    out.tensors[sp.name] = std::move(sp);
  }
  const auto cur_pos = static_cast<std::uint64_t>(in.tellg());
  out.data_start = gguf_align_up(cur_pos, kGgufAlignment);
  return true;
}

// ============================================================================
// 8. Dory 2.0 Sturmian Bit-Allocation Planner (Dory2Fitq2Plan)
// ============================================================================

inline kps::keel::dory2::Config default_dory2_config() {
  kps::keel::dory2::Config c;
  c.layer_types = {
      "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention", "full_attention",
      "mlp", "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
      "full_attention", "mlp", "linear_attention", "mlp", "linear_attention", "mlp",
      "linear_attention", "full_attention", "mlp", "linear_attention", "mlp", "linear_attention",
      "mlp", "linear_attention", "full_attention", "mlp", "linear_attention", "mlp",
      "linear_attention", "mlp", "linear_attention", "full_attention", "mlp", "linear_attention",
      "mlp", "linear_attention", "mlp", "linear_attention", "mlp", "linear_attention",
      "full_attention", "mlp", "linear_attention", "mlp", "linear_attention", "mlp",
      "linear_attention", "mlp", "linear_attention", "mlp"};
  return c;
}

enum class Dory2Schedule : std::uint8_t {
  Greedy = 0,
  OstrowskiSqrt3 = 1,
  KolmoSqrt3 = 2,
  ElrLoopSturmian = 3,
  ElrLoopSturmianEmp = 4,
  BareUniform = 5,
  ChlorophyllFunnel = 6,
};

inline const char* dory2_schedule_name(Dory2Schedule s) noexcept {
  switch (s) {
    case Dory2Schedule::Greedy: return "greedy";
    case Dory2Schedule::OstrowskiSqrt3: return "ostrowski_sqrt3";
    case Dory2Schedule::KolmoSqrt3: return "kolmo_sqrt3";
    case Dory2Schedule::ElrLoopSturmian: return "elr_loop_sturmian";
    case Dory2Schedule::ElrLoopSturmianEmp: return "elr_loop_sturmian_emp";
    case Dory2Schedule::BareUniform: return "bare_uniform";
    case Dory2Schedule::ChlorophyllFunnel: return "chlorophyll_funnel";
  }
  return "elr_loop_sturmian";
}

inline std::optional<Dory2Schedule> dory2_schedule_from_name(std::string_view s) {
  if (s == "greedy") return Dory2Schedule::Greedy;
  if (s == "ostrowski_sqrt3" || s == "ostrowski") return Dory2Schedule::OstrowskiSqrt3;
  if (s == "kolmo_sqrt3" || s == "kolmogorov") return Dory2Schedule::KolmoSqrt3;
  if (s == "elr_loop_sturmian" || s == "elr") return Dory2Schedule::ElrLoopSturmian;
  if (s == "elr_loop_sturmian_emp" || s == "elr_emp") return Dory2Schedule::ElrLoopSturmianEmp;
  if (s == "bare_uniform" || s == "bare") return Dory2Schedule::BareUniform;
  if (s == "chlorophyll_funnel" || s == "chlorophyll") return Dory2Schedule::ChlorophyllFunnel;
  return std::nullopt;
}

enum class Dory2MatFormat : std::uint8_t {
  F32 = 0,
  BF16 = 1,
  Q8_0 = 2,
  Q6_K = 3,
  Fitq2T1p5 = 4,
  Fitq2T2 = 5,
  Fitq2T2p5 = 6,
  Fitq2T3 = 7,
  Fitq2T3p5 = 8,
  Fitq2T5p5 = 9,
};

inline bool is_fitq2_format(Dory2MatFormat f) noexcept {
  return static_cast<std::uint8_t>(f) >= static_cast<std::uint8_t>(Dory2MatFormat::Fitq2T1p5);
}

inline Fitq2Code format_to_fitq2_code(Dory2MatFormat f) noexcept {
  switch (f) {
    case Dory2MatFormat::Fitq2T1p5: return Fitq2Code::T1p5;
    case Dory2MatFormat::Fitq2T2: return Fitq2Code::T2;
    case Dory2MatFormat::Fitq2T2p5: return Fitq2Code::T2p5;
    case Dory2MatFormat::Fitq2T3: return Fitq2Code::T3;
    case Dory2MatFormat::Fitq2T3p5: return Fitq2Code::T3p5;
    case Dory2MatFormat::Fitq2T5p5: return Fitq2Code::T5p5;
    default: return Fitq2Code::T3p5;
  }
}

inline Dory2MatFormat fitq2_code_to_format(Fitq2Code c) noexcept {
  switch (c) {
    case Fitq2Code::T1p5: return Dory2MatFormat::Fitq2T1p5;
    case Fitq2Code::T2: return Dory2MatFormat::Fitq2T2;
    case Fitq2Code::T2p5: return Dory2MatFormat::Fitq2T2p5;
    case Fitq2Code::T3: return Dory2MatFormat::Fitq2T3;
    case Fitq2Code::T3p5: return Dory2MatFormat::Fitq2T3p5;
    case Fitq2Code::T5p5: return Dory2MatFormat::Fitq2T5p5;
  }
  return Dory2MatFormat::Fitq2T3p5;
}

inline const char* dory2_format_name(Dory2MatFormat f) noexcept {
  switch (f) {
    case Dory2MatFormat::F32: return "F32";
    case Dory2MatFormat::BF16: return "BF16";
    case Dory2MatFormat::Q8_0: return "Q8_0";
    case Dory2MatFormat::Q6_K: return "Q6_K";
    case Dory2MatFormat::Fitq2T1p5: return "FTQ2_T1P5";
    case Dory2MatFormat::Fitq2T2: return "FTQ2_T2";
    case Dory2MatFormat::Fitq2T2p5: return "FTQ2_T2P5";
    case Dory2MatFormat::Fitq2T3: return "FTQ2_T3";
    case Dory2MatFormat::Fitq2T3p5: return "FTQ2_T3P5";
    case Dory2MatFormat::Fitq2T5p5: return "FTQ2_T5P5";
  }
  return "UNKNOWN";
}

inline const char* dory2_format_short_name(Dory2MatFormat f) noexcept {
  switch (f) {
    case Dory2MatFormat::F32: return "f32";
    case Dory2MatFormat::BF16: return "bf16";
    case Dory2MatFormat::Q8_0: return "q8_0";
    case Dory2MatFormat::Q6_K: return "q6_k";
    case Dory2MatFormat::Fitq2T1p5: return "t1p5";
    case Dory2MatFormat::Fitq2T2: return "t2";
    case Dory2MatFormat::Fitq2T2p5: return "t2p5";
    case Dory2MatFormat::Fitq2T3: return "t3";
    case Dory2MatFormat::Fitq2T3p5: return "t3p5";
    case Dory2MatFormat::Fitq2T5p5: return "t5p5";
  }
  return "unknown";
}

inline std::optional<Dory2MatFormat> dory2_format_from_name(std::string_view s) {
  if (s == "f32" || s == "F32") return Dory2MatFormat::F32;
  if (s == "bf16" || s == "BF16") return Dory2MatFormat::BF16;
  if (s == "q8_0" || s == "Q8_0" || s == "q8") return Dory2MatFormat::Q8_0;
  if (s == "q6_k" || s == "Q6_K" || s == "q6k") return Dory2MatFormat::Q6_K;
  if (s == "t1p5" || s == "T1P5" || s == "ftq2_t1p5" || s == "FTQ2_T1P5") {
    return Dory2MatFormat::Fitq2T1p5;
  }
  if (s == "t2" || s == "T2" || s == "ftq2_t2" || s == "FTQ2_T2") {
    return Dory2MatFormat::Fitq2T2;
  }
  if (s == "t2p5" || s == "T2P5" || s == "ftq2_t2p5" || s == "FTQ2_T2P5") {
    return Dory2MatFormat::Fitq2T2p5;
  }
  if (s == "t3" || s == "T3" || s == "ftq2_t3" || s == "FTQ2_T3") {
    return Dory2MatFormat::Fitq2T3;
  }
  if (s == "t3p5" || s == "T3P5" || s == "ftq2_t3p5" || s == "FTQ2_T3P5") {
    return Dory2MatFormat::Fitq2T3p5;
  }
  if (s == "t5p5" || s == "T5P5" || s == "ftq2_t5p5" || s == "FTQ2_T5P5") {
    return Dory2MatFormat::Fitq2T5p5;
  }
  return std::nullopt;
}

inline double dory2_format_nominal_bpw(Dory2MatFormat f) noexcept {
  switch (f) {
    case Dory2MatFormat::F32: return 32.0;
    case Dory2MatFormat::BF16: return 16.0;
    case Dory2MatFormat::Q8_0: return 8.50;
    case Dory2MatFormat::Q6_K: return 6.5625;
    case Dory2MatFormat::Fitq2T1p5: return 1.5;
    case Dory2MatFormat::Fitq2T2: return 2.0;
    case Dory2MatFormat::Fitq2T2p5: return 2.5;
    case Dory2MatFormat::Fitq2T3: return 3.0;
    case Dory2MatFormat::Fitq2T3p5: return 3.5;
    case Dory2MatFormat::Fitq2T5p5: return 5.5;
  }
  return 0.0;
}

inline std::uint32_t dory2_format_gguf_dtype(Dory2MatFormat f) noexcept {
  switch (f) {
    case Dory2MatFormat::F32: return kGgufTypeF32;
    case Dory2MatFormat::BF16: return kGgufTypeBF16;
    case Dory2MatFormat::Q8_0: return kGgufTypeQ8_0;
    case Dory2MatFormat::Q6_K: return kGgufTypeQ6_K;
    default: return kGgufTypeI8;  // "FTQ2" raw byte payload
  }
}

inline std::uint64_t dory2_format_payload_bytes(Dory2MatFormat f,
                                                const std::vector<std::int64_t>& shape) noexcept {
  std::uint64_t elems = 1u;
  for (std::int64_t d : shape) elems *= static_cast<std::uint64_t>(d);
  switch (f) {
    case Dory2MatFormat::F32: return elems * 4u;
    case Dory2MatFormat::BF16: return elems * 2u;
    case Dory2MatFormat::Q8_0: return (elems / 32u) * 34u;
    case Dory2MatFormat::Q6_K: return (elems / 256u) * 210u;
    default: {
      const auto rows = static_cast<std::uint32_t>(shape[0]);
      const auto cols = static_cast<std::uint32_t>(shape[1]);
      return Fitq2Header::make(format_to_fitq2_code(f), rows, cols, true).expected_bytes();
    }
  }
}

enum class Dory2Component : std::uint8_t {
  ControlNorm = 0,
  Mouth = 1,
  GdpTrunk = 2,
  MlpTrunk = 3,
  GqaAttn = 4,
  LoopAdapter = 5,
  LoopHeadSeam = 6,
};

inline const char* dory2_component_name(Dory2Component c) noexcept {
  switch (c) {
    case Dory2Component::ControlNorm: return "control_norm";
    case Dory2Component::Mouth: return "mouth";
    case Dory2Component::GdpTrunk: return "gdp_trunk";
    case Dory2Component::MlpTrunk: return "mlp_trunk";
    case Dory2Component::GqaAttn: return "gqa_attn";
    case Dory2Component::LoopAdapter: return "loop_adapter";
    case Dory2Component::LoopHeadSeam: return "loop_head_seam";
  }
  return "other";
}

struct Dory2BankMetric {
  std::string name;
  Dory2MatFormat format = Dory2MatFormat::Fitq2T3;
  double rel_err = 0.0;       // H-weighted (or Euclidean) relative squared error
  double h_err_abs = 0.0;     // absolute H-weighted squared error tr((W-Q) H (W-Q)^T)
  double snr_before_db = 0.0;
  double snr_after_db = 0.0;
  double selected_damp = 0.0;
  std::uint64_t payload_bytes = 0u;
};

struct Dory2PlanOptions {
  Dory2Schedule schedule = Dory2Schedule::ElrLoopSturmian;
  double target_bpw = 3.00;
  double loop_boost = 1.60;
  double sturmian_eps = 0.20;
  std::string gqa_mode = "q8_0";           // bf16 | q8_0 | fitq2
  std::string loop_adapter_mode = "q8_0";  // bf16 | q8_0 | t3p5
  std::string mouth_mode = "q8_0";         // q8_0 | q6_k | bf16 (lm_head.weight)
  // Decoupled embed_tokens mode (bf16 | q8_0 | q6_k). When empty, defaults to "q8_0" if
  // mouth_mode == "q6_k" (keeping host-mmapped embed_tokens crisp at 0 GPU VRAM), else mouth_mode.
  std::string embed_mode = "";
  bool gdp_qk_protect = false;             // Automatically enabled by ElrLoopSturmianEmp
  Fitq2Code trunk_floor = Fitq2Code::T2;   // allow T1p5 when target_bpw < 2.0
  // Optional per-tensor Hessian sensitivity multipliers (normalized around 1.0).
  std::map<std::string, double> sensitivity_overrides;
  // Measured-error bank planner options (exact mirror of KPS Incubator fitq2_bank):
  // If max_err_bar > 0.0, any trunk matrix whose measured T3p5 rel_err exceeds max_err_bar
  // is automatically pinned to Q8_0 (or BF16 if trunk_ceiling == "bf16").
  double max_err_bar = 0.0;
  bool use_measured_errors = false;
  std::map<std::pair<std::string, Dory2MatFormat>, Dory2BankMetric> bank_metrics;
  std::string trunk_ceiling = "q8_0";      // "t3p5" | "t5p5" | "q8_0" | "bf16"
  bool allow_t5p5 = false;                 // Enable smooth T3p5 -> T5p5 (5.50 bpw) -> Q8_0 tier
  bool ca_relax = false;
  double ca_valley_floor_bpw = 3.25;
};

struct Dory2TensorPlanEntry {
  std::string name;
  std::vector<std::int64_t> shape;
  std::int32_t layer = -1;
  Dory2Component component = Dory2Component::ControlNorm;
  Dory2MatFormat format = Dory2MatFormat::F32;
  bool in_trunk_budget = false;
  double sensitivity = 1.0;
  std::uint64_t suh_seed = 0u;
  std::uint64_t param_count = 0u;
  std::uint64_t payload_bytes = 0u;
};

struct Dory2Fitq2Plan {
  Dory2PlanOptions options;
  std::vector<Dory2TensorPlanEntry> entries;
  std::uint64_t total_params = 0u;
  std::uint64_t total_payload_bytes = 0u;
  std::uint64_t trunk_params = 0u;
  std::size_t auto_pinned_count = 0u;
  double actual_trunk_bpw = 0.0;
  double total_bpw = 0.0;
  kps::keel::dory2_natural_forms::CaRelaxReport ca_report{};
};

/// Schedule modulation matching `kith-incubator/src/glimmer/fitq2_bank.rs` plus
/// Dory 2.0's `elr_loop_sturmian` recurrent-ring anti-resonance schedule.
inline double dory2_schedule_modulation(const kps::keel::dory2::Config& cfg,
                                        Dory2Schedule sched, std::int32_t layer,
                                        double loop_boost, double sturmian_eps) noexcept {
  constexpr double kSqrt3 = 1.7320508075688772935;
  constexpr double kPi = 3.14159265358979323846;
  const double raw_frac =
      (static_cast<double>(layer + 1) * kSqrt3) - std::floor(static_cast<double>(layer + 1) * kSqrt3);
  const double sturm = 1.0 + sturmian_eps * (raw_frac - 0.5);

  switch (sched) {
    case Dory2Schedule::Greedy:
    case Dory2Schedule::BareUniform: return 1.0;
    case Dory2Schedule::OstrowskiSqrt3: return sturm;
    case Dory2Schedule::KolmoSqrt3: {
      const double nl = static_cast<double>(std::max<std::int32_t>(1, cfg.num_hidden_layers));
      const double k_norm = 1.0 + 3.5 * std::sin(kPi * (static_cast<double>(layer) + 0.5) / nl);
      return (0.72 + 0.58 * std::pow(k_norm, -5.0 / 3.0)) * sturm;
    }
    case Dory2Schedule::ElrLoopSturmian:
    case Dory2Schedule::ElrLoopSturmianEmp: {
      const auto sec = kps::keel::dory2::section_of(cfg, layer);
      if (sec == kps::keel::dory2::Section::Recurrent) {
        const std::int32_t ring_pos = layer - cfg.n_input_layers;
        const double r_val = static_cast<double>(ring_pos + 1) * kSqrt3;
        const double ring_frac = r_val - std::floor(r_val);
        const double ring_sturm = 1.0 + sturmian_eps * (ring_frac - 0.5);
        const bool is_seam = (ring_pos == 0 || ring_pos + 1 == cfg.n_recurrent_layers);
        const double seam_boost = is_seam ? 1.10 : 1.0;
        return loop_boost * seam_boost * ring_sturm;
      }
      if (sec == kps::keel::dory2::Section::Input) {
        const double early = 1.0 + 0.15 * std::exp(-static_cast<double>(layer) / 3.0);
        return early * sturm;
      }
      const std::int32_t dist_end = (cfg.num_hidden_layers - 1) - layer;
      const double late = 1.0 + 0.20 * std::exp(-static_cast<double>(std::max(0, dist_end)) / 3.0);
      return late * sturm;
    }
    case Dory2Schedule::ChlorophyllFunnel: {
      const std::string_view ltype =
          (layer >= 0 && static_cast<std::size_t>(layer) < cfg.layer_types.size())
              ? std::string_view(cfg.layer_types[static_cast<std::size_t>(layer)])
              : std::string_view("linear_attention");
      return kps::keel::dory2_natural_forms::chlorophyll_funnel_layer_modulation(
          layer, ltype, cfg.n_input_layers, cfg.n_recurrent_layers, cfg.num_hidden_layers);
    }
  }
  return 1.0;
}

/// Deterministic SUH seed sharing input rotation across projections that share the same input tensor.
inline std::uint64_t dory2_shared_suh_seed(std::int32_t layer, std::string_view suffix) noexcept {
  std::uint64_t group = 0u;
  if (suffix == "mixer.q_proj.weight" || suffix == "mixer.k_proj.weight" ||
      suffix == "mixer.v_proj.weight" || suffix == "mixer.z_proj.weight") {
    group = 1u;
  } else if (suffix == "mixer.out_proj.weight" || suffix == "mixer.o_proj.weight") {
    group = 2u;
  } else if (suffix == "mixer.up_proj.weight") {
    group = 3u;
  } else if (suffix == "mixer.down_proj.weight") {
    group = 4u;
  } else if (suffix == "loop_conditioning.down_proj.weight") {
    group = 5u;
  } else if (suffix == "loop_conditioning.up_proj.weight") {
    group = 6u;
  } else {
    group = 7u;
  }
  return 0xD021202600000000ull ^ (static_cast<std::uint64_t>(layer + 1) * 0x9E3779B97F4A7C15ull) ^
         (group * 0xBF58476D1CE4E5B9ull);
}

inline double dory2_fitq2_ref_distortion(Fitq2Code c) noexcept {
  // Empirical N(0,1) FITQ2 SNRs: T1p5=8.32, T2=11.45, T2p5=14.35, T3=17.25, T3p5=20.15, T5p5=30.60 dB.
  double snr_db = 20.15;
  switch (c) {
    case Fitq2Code::T1p5: snr_db = 8.32; break;
    case Fitq2Code::T2: snr_db = 11.45; break;
    case Fitq2Code::T2p5: snr_db = 14.35; break;
    case Fitq2Code::T3: snr_db = 17.25; break;
    case Fitq2Code::T3p5: snr_db = 20.15; break;
    case Fitq2Code::T5p5: snr_db = 30.60; break;
  }
  return std::pow(10.0, -snr_db / 10.0);
}

inline double dory2_format_ref_distortion(Dory2MatFormat f) noexcept {
  switch (f) {
    case Dory2MatFormat::F32:
    case Dory2MatFormat::BF16: return 0.0;
    case Dory2MatFormat::Q8_0: return std::pow(10.0, -45.0 / 10.0);
    case Dory2MatFormat::Q6_K: return std::pow(10.0, -34.0 / 10.0);
    default: return dory2_fitq2_ref_distortion(format_to_fitq2_code(f));
  }
}

inline bool build_dory2_fitq2_plan(const kps::keel::dory2::Config& cfg,
                                   const Dory2PlanOptions& opts, Dory2Fitq2Plan& out,
                                   std::string& err) {
  std::vector<std::string> names = kps::keel::dory2::expected_tensor_names(cfg, err);
  if (names.empty()) return false;

  auto parse_mode_mouth = [&](const std::string& m, const char* label, Dory2MatFormat& fmt) -> bool {
    if (m == "q8_0") { fmt = Dory2MatFormat::Q8_0; return true; }
    if (m == "q6_k") { fmt = Dory2MatFormat::Q6_K; return true; }
    if (m == "bf16") { fmt = Dory2MatFormat::BF16; return true; }
    err = std::string("invalid ") + label + ": " + m;
    return false;
  };
  auto parse_mode_adapter = [&](const std::string& m, Dory2MatFormat& fmt) -> bool {
    if (m == "bf16") { fmt = Dory2MatFormat::BF16; return true; }
    if (m == "q8_0") { fmt = Dory2MatFormat::Q8_0; return true; }
    if (m == "t3p5") { fmt = Dory2MatFormat::Fitq2T3p5; return true; }
    if (m == "t5p5") { fmt = Dory2MatFormat::Fitq2T5p5; return true; }
    err = "invalid loop_adapter_mode: " + m;
    return false;
  };
  if (opts.gqa_mode != "bf16" && opts.gqa_mode != "q8_0" && opts.gqa_mode != "fitq2") {
    err = "invalid gqa_mode: " + opts.gqa_mode;
    return false;
  }
  if (opts.trunk_ceiling != "t3p5" && opts.trunk_ceiling != "t5p5" &&
      opts.trunk_ceiling != "q8_0" && opts.trunk_ceiling != "bf16") {
    err = "invalid trunk_ceiling: " + opts.trunk_ceiling;
    return false;
  }
  bool bank_has_t5p5 = false;
  for (const auto& [k, _] : opts.bank_metrics) {
    if (k.second == Dory2MatFormat::Fitq2T5p5) {
      bank_has_t5p5 = true;
      break;
    }
  }
  const bool t5p5_enabled = opts.allow_t5p5 || (opts.trunk_ceiling == "t5p5") || bank_has_t5p5;
  const std::string eff_embed_mode =
      !opts.embed_mode.empty()
          ? opts.embed_mode
          : ((opts.mouth_mode == "q6_k") ? std::string("q8_0") : opts.mouth_mode);
  Dory2MatFormat mouth_fmt = Dory2MatFormat::Q8_0;
  Dory2MatFormat embed_fmt = Dory2MatFormat::Q8_0;
  Dory2MatFormat adapter_fmt = Dory2MatFormat::Q8_0;
  if (!parse_mode_mouth(opts.mouth_mode, "mouth_mode", mouth_fmt)) return false;
  if (!parse_mode_mouth(eff_embed_mode, "embed_mode", embed_fmt)) return false;
  if (!parse_mode_adapter(opts.loop_adapter_mode, adapter_fmt)) return false;
  const bool is_bare = (opts.schedule == Dory2Schedule::BareUniform);
  const bool protect_gdp_qk =
      !is_bare && (opts.gdp_qk_protect ||
                   opts.schedule == Dory2Schedule::ElrLoopSturmianEmp ||
                   opts.schedule == Dory2Schedule::ChlorophyllFunnel);
  const bool use_meas = !is_bare && opts.use_measured_errors && !opts.bank_metrics.empty();

  out = Dory2Fitq2Plan{};
  out.options = opts;
  out.options.embed_mode = eff_embed_mode;
  out.options.gdp_qk_protect = protect_gdp_qk;
  out.options.use_measured_errors = use_meas;
  out.entries.reserve(names.size());

  for (const auto& name : names) {
    const auto exp = kps::keel::dory2::expected_shape(name, cfg);
    if (!exp.shape_verified || exp.shape.empty()) {
      err = "unverified shape for tensor: " + name;
      return false;
    }
    Dory2TensorPlanEntry e;
    e.name = name;
    e.shape = exp.shape;
    e.param_count = 1u;
    for (std::int64_t d : exp.shape) e.param_count *= static_cast<std::uint64_t>(d);

    if (name == "model.embed_tokens.weight") {
      e.component = Dory2Component::Mouth;
      e.format = embed_fmt;
    } else if (name == "lm_head.weight") {
      e.component = Dory2Component::Mouth;
      e.format = mouth_fmt;
    } else if (name == "model.state_update.proj.weight") {
      e.component = Dory2Component::LoopAdapter;
      e.format = adapter_fmt;
      e.suh_seed = dory2_shared_suh_seed(-1, name);
    } else if (name == "model.norm_f.weight" || name == "model.state_update.proj.bias" ||
               name == "model.state_update.base_alpha_raw" ||
               name == "model.loop_seam.entry_norm.weight") {
      e.component = Dory2Component::ControlNorm;
      e.format = Dory2MatFormat::F32;
    } else if (name.starts_with("model.loop_conditioner.") || name.starts_with("model.loop_seam.")) {
      e.component = Dory2Component::LoopHeadSeam;
      e.format = (exp.shape.size() == 1u) ? Dory2MatFormat::F32 : Dory2MatFormat::BF16;
    } else if (auto parsed = kps::keel::dory2::parse_layer_suffix(name)) {
      e.layer = parsed->first;
      const std::string& suf = parsed->second;
      const std::string& ltype = cfg.layer_types[static_cast<std::size_t>(e.layer)];
      e.suh_seed = dory2_shared_suh_seed(e.layer, suf);

      if (suf == "norm.weight" || suf == "mixer.norm.weight" || suf == "mixer.A_log" ||
          suf == "mixer.dt_bias" || suf == "mixer.conv1d.weight") {
        e.component = Dory2Component::ControlNorm;
        e.format = Dory2MatFormat::F32;
      } else if (suf == "mixer.a_proj.weight" || suf == "mixer.b_proj.weight") {
        e.component = Dory2Component::ControlNorm;
        e.format = Dory2MatFormat::BF16;
      } else if (suf == "loop_conditioning.down_proj.weight" ||
                 suf == "loop_conditioning.up_proj.weight") {
        e.component = Dory2Component::LoopAdapter;
        e.format = adapter_fmt;
      } else if (suf.starts_with("loop_conditioning.")) {
        e.component = Dory2Component::LoopHeadSeam;
        e.format = (exp.shape.size() == 1u) ? Dory2MatFormat::F32 : Dory2MatFormat::BF16;
      } else if (ltype == "full_attention") {
        e.component = Dory2Component::GqaAttn;
        if (opts.gqa_mode == "bf16") {
          e.format = Dory2MatFormat::BF16;
        } else if (opts.gqa_mode == "q8_0") {
          e.format = Dory2MatFormat::Q8_0;
        } else {
          e.format = Dory2MatFormat::Fitq2T3p5;
          e.in_trunk_budget = true;
          const double base_w = (suf == "mixer.o_proj.weight") ? 2.4 :
                                (suf == "mixer.q_proj.weight") ? 1.5 : 1.8;
          e.sensitivity = base_w * dory2_schedule_modulation(cfg, opts.schedule, e.layer,
                                                             opts.loop_boost, opts.sturmian_eps);
        }
      } else if (ltype == "linear_attention") {
        e.component = Dory2Component::GdpTrunk;
        e.format = Dory2MatFormat::Fitq2T3p5;
        e.in_trunk_budget = true;
        double base_w = 1.4;
        if (suf == "mixer.out_proj.weight") {
          base_w = 2.20;
        } else if (suf == "mixer.v_proj.weight") {
          base_w = protect_gdp_qk ? 1.65 : 1.55;
        } else if (suf == "mixer.z_proj.weight") {
          base_w = 1.35;
        } else if (suf == "mixer.q_proj.weight") {
          base_w = protect_gdp_qk ? 2.30 : 1.20;
        } else if (suf == "mixer.k_proj.weight") {
          base_w = protect_gdp_qk ? 2.35 : 1.20;
        }
        e.sensitivity = base_w * dory2_schedule_modulation(cfg, opts.schedule, e.layer,
                                                           opts.loop_boost, opts.sturmian_eps);
      } else {
        e.component = Dory2Component::MlpTrunk;
        e.format = Dory2MatFormat::Fitq2T3p5;
        e.in_trunk_budget = true;
        const double base_w = (suf == "mixer.down_proj.weight") ? 2.0 : 1.75;
        e.sensitivity = base_w * dory2_schedule_modulation(cfg, opts.schedule, e.layer,
                                                           opts.loop_boost, opts.sturmian_eps);
      }
    } else {
      err = "unclassified Dory2 tensor: " + name;
      return false;
    }

    if (use_meas && opts.schedule == Dory2Schedule::Greedy && !protect_gdp_qk && e.in_trunk_budget) {
      e.sensitivity = 1.0;
    }
    auto it_ov = opts.sensitivity_overrides.find(name);
    if (it_ov != opts.sensitivity_overrides.end() && std::isfinite(it_ov->second) &&
        it_ov->second > 0.0) {
      e.sensitivity *= it_ov->second;
    }
    if (is_bare && e.in_trunk_budget) {
      e.sensitivity = 1.0;
    }
    out.entries.push_back(std::move(e));
  }

  auto lookup_distortion = [&](const std::string& name, Dory2MatFormat fmt) -> double {
    if (use_meas) {
      const auto it = opts.bank_metrics.find({name, fmt});
      if (it != opts.bank_metrics.end() && std::isfinite(it->second.rel_err) &&
          it->second.rel_err >= 0.0) {
        return it->second.rel_err;
      }
      if (fmt == Dory2MatFormat::BF16 || fmt == Dory2MatFormat::F32) return 0.0;
      if (fmt == Dory2MatFormat::Q8_0 || fmt == Dory2MatFormat::Q6_K) {
        auto it_ref = opts.bank_metrics.find({name, Dory2MatFormat::Fitq2T3p5});
        if (it_ref == opts.bank_metrics.end()) {
          it_ref = opts.bank_metrics.find({name, Dory2MatFormat::Fitq2T3});
        }
        if (it_ref != opts.bank_metrics.end() && std::isfinite(it_ref->second.rel_err) &&
            it_ref->second.rel_err >= 0.0) {
          const double ratio = (fmt == Dory2MatFormat::Q8_0) ? 0.005 : 0.08;
          return it_ref->second.rel_err * ratio;
        }
      }
    }
    return dory2_format_ref_distortion(fmt);
  };

  // Budget-constrained greedy marginal-distortion-per-bit step-down across trunk FITQ2 matrices.
  const std::array<Fitq2Code, 5> ladder = {
      Fitq2Code::T1p5, Fitq2Code::T2, Fitq2Code::T2p5, Fitq2Code::T3, Fitq2Code::T3p5};
  const std::size_t floor_idx =
      (opts.target_bpw < 2.0 || opts.trunk_floor == Fitq2Code::T1p5) ? 0u :
      (opts.trunk_floor == Fitq2Code::T2) ? 1u :
      (opts.trunk_floor == Fitq2Code::T2p5) ? 2u :
      (opts.trunk_floor == Fitq2Code::T3) ? 3u : 4u;

  const Dory2MatFormat pin_fmt =
      (opts.trunk_ceiling == "bf16")
          ? Dory2MatFormat::BF16
          : ((opts.trunk_ceiling == "t5p5") ? Dory2MatFormat::Fitq2T5p5 : Dory2MatFormat::Q8_0);
  std::vector<std::size_t> trunk_idxs;
  std::vector<std::size_t> tier(out.entries.size(), 4u);  // start at T3p5
  std::vector<bool> pinned(out.entries.size(), false);
  std::uint64_t trunk_params = 0u;
  double trunk_bits = 0.0;
  for (std::size_t i = 0u; i < out.entries.size(); ++i) {
    if (!out.entries[i].in_trunk_budget) continue;
    trunk_idxs.push_back(i);
    trunk_params += out.entries[i].param_count;
    bool auto_pin = false;
    if (!is_bare && opts.max_err_bar > 0.0 && !opts.bank_metrics.empty()) {
      const auto it_t3p5 =
          opts.bank_metrics.find({out.entries[i].name, Dory2MatFormat::Fitq2T3p5});
      if (it_t3p5 != opts.bank_metrics.end() && std::isfinite(it_t3p5->second.rel_err) &&
          it_t3p5->second.rel_err > opts.max_err_bar) {
        auto_pin = true;
      }
    }
    if (auto_pin) {
      pinned[i] = true;
      out.entries[i].format = pin_fmt;
      ++out.auto_pinned_count;
      trunk_bits +=
          static_cast<double>(out.entries[i].param_count) * dory2_format_nominal_bpw(pin_fmt);
    } else {
      trunk_bits +=
          static_cast<double>(out.entries[i].param_count) * fitq2_nominal_bpw(ladder[4u]);
    }
  }

  while (trunk_params > 0u && (trunk_bits / static_cast<double>(trunk_params)) > opts.target_bpw + 1e-6) {
    std::size_t best_idx = out.entries.size();
    double best_marginal = std::numeric_limits<double>::infinity();
    for (const std::size_t idx : trunk_idxs) {
      if (pinned[idx]) continue;
      const std::size_t cur = tier[idx];
      if (cur <= floor_idx) continue;
      const double d_cur = lookup_distortion(out.entries[idx].name, fitq2_code_to_format(ladder[cur]));
      const double d_next =
          lookup_distortion(out.entries[idx].name, fitq2_code_to_format(ladder[cur - 1u]));
      const double dbpw = fitq2_nominal_bpw(ladder[cur]) - fitq2_nominal_bpw(ladder[cur - 1u]);
      const double delta_d = use_meas ? std::max(1e-12, d_next - d_cur) : (d_next - d_cur);
      const double marginal = out.entries[idx].sensitivity * delta_d / dbpw;
      if (marginal < best_marginal - 1e-15 ||
          (std::fabs(marginal - best_marginal) <= 1e-15 && best_idx < out.entries.size() &&
           out.entries[idx].name < out.entries[best_idx].name)) {
        best_marginal = marginal;
        best_idx = idx;
      }
    }
    if (best_idx >= out.entries.size()) break;
    const std::size_t prev_t = tier[best_idx];
    tier[best_idx] = prev_t - 1u;
    const double dbpw = fitq2_nominal_bpw(ladder[prev_t]) - fitq2_nominal_bpw(ladder[prev_t - 1u]);
    trunk_bits -= static_cast<double>(out.entries[best_idx].param_count) * dbpw;
    out.entries[best_idx].format = fitq2_code_to_format(ladder[tier[best_idx]]);
  }

  // Blended-Trunk FITQ2 v2 upward promotion (> 3.50 bpw, e.g. 4.01 / 4.25 / 4.50 / 5.00 / 5.50 bpw):
  // When T5p5 is enabled (opts.allow_t5p5, trunk_ceiling == "t5p5", or T5p5 in bank_metrics),
  // promotes smoothly along T3p5 (3.50) -> T5p5 (5.50) -> Q8_0 (8.50) / BF16 (16.00).
  // Otherwise preserves exact direct T3p5 -> Q8_0 / BF16 promotion for backward compatibility.
  if (trunk_params > 0u && opts.target_bpw > 3.50 + 1e-6 && opts.trunk_ceiling != "t3p5") {
    const Dory2MatFormat promo_fmt =
        (opts.trunk_ceiling == "bf16")
            ? Dory2MatFormat::BF16
            : ((opts.trunk_ceiling == "t5p5") ? Dory2MatFormat::Fitq2T5p5 : Dory2MatFormat::Q8_0);
    const double target_bits = opts.target_bpw * static_cast<double>(trunk_params);
    if (!t5p5_enabled) {
      const double promo_bpw = dory2_format_nominal_bpw(promo_fmt);
      const double delta_bpw = promo_bpw - 3.50;
      std::vector<std::pair<double, std::size_t>> scored;
      scored.reserve(trunk_idxs.size());
      for (const std::size_t idx : trunk_idxs) {
        if (pinned[idx] || out.entries[idx].format != Dory2MatFormat::Fitq2T3p5) continue;
        const double d_t3p5 = lookup_distortion(out.entries[idx].name, Dory2MatFormat::Fitq2T3p5);
        const double d_up = lookup_distortion(out.entries[idx].name, promo_fmt);
        const double gain_per_bit = std::max(0.0, d_t3p5 - d_up) / delta_bpw;
        scored.emplace_back(out.entries[idx].sensitivity * gain_per_bit, idx);
      }
      std::sort(scored.begin(), scored.end(), [&](const auto& a, const auto& b) {
        if (std::fabs(a.first - b.first) > 1e-15) return a.first > b.first;
        return out.entries[a.second].name < out.entries[b.second].name;
      });
      for (const auto& [score, idx] : scored) {
        (void)score;
        if (trunk_bits >= target_bits) break;
        const double add_bits = static_cast<double>(out.entries[idx].param_count) * delta_bpw;
        if (trunk_bits + add_bits <= target_bits + 0.08 * static_cast<double>(trunk_params)) {
          out.entries[idx].format = promo_fmt;
          trunk_bits += add_bits;
        }
      }
    } else {
      const double overshoot_slack = (is_bare && std::fabs(opts.target_bpw - 5.50) < 1e-3)
                                         ? (1e-3 * static_cast<double>(trunk_params))
                                         : (0.08 * static_cast<double>(trunk_params));
      while (trunk_bits < target_bits - 1e-6 * static_cast<double>(trunk_params)) {
        std::size_t best_idx = out.entries.size();
        Dory2MatFormat best_next = Dory2MatFormat::Fitq2T5p5;
        double best_gain = -1.0;
        double best_add_bits = 0.0;
        for (const std::size_t idx : trunk_idxs) {
          if (pinned[idx]) continue;
          const Dory2MatFormat cur_fmt = out.entries[idx].format;
          Dory2MatFormat next_fmt = cur_fmt;
          if (cur_fmt == Dory2MatFormat::Fitq2T3p5) {
            next_fmt = Dory2MatFormat::Fitq2T5p5;
          } else if (cur_fmt == Dory2MatFormat::Fitq2T5p5 && opts.trunk_ceiling != "t5p5") {
            next_fmt = promo_fmt;
          } else {
            continue;
          }
          const double dbpw = dory2_format_nominal_bpw(next_fmt) - dory2_format_nominal_bpw(cur_fmt);
          const double add_bits = static_cast<double>(out.entries[idx].param_count) * dbpw;
          if (trunk_bits + add_bits > target_bits + overshoot_slack) continue;
          const double d_cur = lookup_distortion(out.entries[idx].name, cur_fmt);
          const double d_next = lookup_distortion(out.entries[idx].name, next_fmt);
          const double gain =
              out.entries[idx].sensitivity * std::max(0.0, d_cur - d_next) / dbpw;
          if (gain > best_gain + 1e-15 ||
              (std::fabs(gain - best_gain) <= 1e-15 && best_idx < out.entries.size() &&
               out.entries[idx].name < out.entries[best_idx].name)) {
            best_gain = gain;
            best_idx = idx;
            best_next = next_fmt;
            best_add_bits = add_bits;
          }
        }
        if (best_idx >= out.entries.size()) break;
        out.entries[best_idx].format = best_next;
        trunk_bits += best_add_bits;
      }
    }
  }

  // Optional 1D Deterministic Cellular Automaton (CA) Iso-Budget Bank Relaxation
  if (opts.ca_relax && !is_bare && trunk_params > 0u) {
    std::vector<Dory2MatFormat> base_tiers;
    for (std::size_t ti = floor_idx; ti < ladder.size(); ++ti) {
      base_tiers.push_back(fitq2_code_to_format(ladder[ti]));
    }
    if (t5p5_enabled && opts.trunk_ceiling != "t3p5") {
      base_tiers.push_back(Dory2MatFormat::Fitq2T5p5);
    }
    if (opts.trunk_ceiling != "t3p5" && opts.trunk_ceiling != "t5p5") {
      const Dory2MatFormat ceil_fmt =
          (opts.trunk_ceiling == "bf16") ? Dory2MatFormat::BF16 : Dory2MatFormat::Q8_0;
      base_tiers.push_back(ceil_fmt);
    }

    std::vector<std::vector<Dory2MatFormat>> slot_tiers(trunk_idxs.size());
    std::vector<kps::keel::dory2_natural_forms::CaMatrixSlot> ca_slots;
    ca_slots.reserve(trunk_idxs.size());
    for (std::size_t k = 0u; k < trunk_idxs.size(); ++k) {
      const std::size_t idx = trunk_idxs[k];
      const auto& e = out.entries[idx];
      auto& stiers = slot_tiers[k];
      if (use_meas) {
        for (Dory2MatFormat fmt : base_tiers) {
          if (fmt == e.format || opts.bank_metrics.find({e.name, fmt}) != opts.bank_metrics.end()) {
            stiers.push_back(fmt);
          }
        }
      }
      if (stiers.empty()) stiers = base_tiers;
      std::size_t cur_ti = 0u;
      for (std::size_t ti = 0u; ti < stiers.size(); ++ti) {
        if (stiers[ti] == e.format) {
          cur_ti = ti;
          break;
        }
      }
      kps::keel::dory2_natural_forms::CaMatrixSlot slot;
      slot.name = e.name;
      slot.layer = e.layer;
      slot.param_count = e.param_count;
      slot.sensitivity = e.sensitivity;
      slot.tier_idx = cur_ti;
      slot.pinned = pinned[idx];
      slot.tier_bpw.reserve(stiers.size());
      slot.tier_rel_err.reserve(stiers.size());
      for (Dory2MatFormat fmt : stiers) {
        slot.tier_bpw.push_back(dory2_format_nominal_bpw(fmt));
        slot.tier_rel_err.push_back(lookup_distortion(e.name, fmt));
      }
      ca_slots.push_back(std::move(slot));
    }

    kps::keel::dory2_natural_forms::CaRelaxOptions ca_opts;
    ca_opts.target_trunk_bpw =
        std::max(opts.target_bpw, trunk_bits / static_cast<double>(trunk_params));
    ca_opts.valley_floor_bpw = opts.ca_valley_floor_bpw;
    ca_opts.n_layers = cfg.num_hidden_layers;
    ca_opts.rec_start = cfg.n_input_layers;
    ca_opts.rec_end = cfg.n_input_layers + cfg.n_recurrent_layers;

    out.ca_report = kps::keel::dory2_natural_forms::ca_relax_plan_on_bank(ca_slots, ca_opts);
    trunk_bits = 0.0;
    for (std::size_t k = 0u; k < trunk_idxs.size(); ++k) {
      const std::size_t idx = trunk_idxs[k];
      const Dory2MatFormat new_fmt = slot_tiers[k][ca_slots[k].tier_idx];
      out.entries[idx].format = new_fmt;
      trunk_bits += static_cast<double>(out.entries[idx].param_count) *
                    dory2_format_nominal_bpw(new_fmt);
    }
  }

  // Finalize exact byte budgets.
  out.trunk_params = trunk_params;
  out.actual_trunk_bpw =
      (trunk_params > 0u) ? (trunk_bits / static_cast<double>(trunk_params)) : 0.0;
  for (auto& e : out.entries) {
    e.payload_bytes = dory2_format_payload_bytes(e.format, e.shape);
    out.total_params += e.param_count;
    out.total_payload_bytes += e.payload_bytes;
  }
  out.total_bpw = (out.total_params > 0u)
                      ? (static_cast<double>(out.total_payload_bytes) * 8.0 /
                         static_cast<double>(out.total_params))
                      : 0.0;
  return true;
}

}  // namespace kps::keel::dory2_fitq2
