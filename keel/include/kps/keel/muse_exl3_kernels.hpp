// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Native Mix-A EXL3T16 (Had128 + Reverse-Cholesky Block-LDLQ + T16 0x3A2F Trellis)
// + 256-Aligned Zero-Pad (`padkeep`) GGUF Loader & GFX1151 Catalyst-AQL Kernels (HSACO_V14).
//
// Clean-room Apache-2.0 Catalyst-AQL / Catalyst-CUDA implementation:
//   - Zero-overhead (`0` extra VRAM bytes) on-load SIMD32 `K_SUPER=8` (`128` K-col) MSB-first
//     bitplane repacker (`repack_exl3t16_simd32_k8_rows`): eliminates `100%` of `sTile` LDS,
//     `100%` of `ds_write` / `ds_read` tile staging, and `100%` of sequential trellis warmup loops!
//   - 3-cycle VALU DPP `prev_msb` (`v_permlanex16_b32` + `row_ror:1` + `v_cndmask_b32`, 0 `ds_bpermute`)
//     + 4 parallel bitfield extractions (`t0..t3`) + `0.5..0.875` coalesced 128B VMEM loads per tile!
//   - Pre-scaled `v_pk_mul_f16` `b_vec` (0 post-WMMA `v_fmac_f32`, -32 temp VGPRs) + per-`B_BITS`
//     specialized `L=12` & `L=16` kernels (`< 96` VGPRs -> full 16..24 waves/CU occupancy on `gfx1151`)
//     + `2x4` wave (`64N x 64M`, `K_SUPER=8` = 128 K-cols/barrier, 0 Split-K `sRed`) 64-node
//     Coupled Gumbel-Max DFlash-2 TreeVerify & Prefill.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#include "kps/keel/gpu_compat.hpp"
#endif

namespace kps::keel::muse_exl3 {

inline constexpr uint32_t kExl3T16McgMult = 0x3A2F5C91u;
inline constexpr size_t kExl3TileDim = 16u;
inline constexpr size_t kExl3TileElems = 256u;
inline constexpr size_t kExl3TilePairs = 128u;

inline constexpr size_t kExl3IcdfLutOffsetF2 = 65536u;
inline constexpr size_t kExl3IcdfLutBins = 1600u;
inline constexpr uint32_t kExl3IcdfBaseBits = 102u << 23u;
inline constexpr size_t kExl3Cb12Fp16x2OffsetF2 = 67136u;
inline constexpr size_t kExl3Cb12Entries = 4096u;
inline constexpr size_t kExl3Cb12I8x2OffsetF2 = kExl3Cb12Fp16x2OffsetF2 + (kExl3Cb12Entries / 2u);
inline constexpr size_t kExl3Cb12I8ScaleOffsetF2 = kExl3Cb12I8x2OffsetF2 + (kExl3Cb12Entries / 4u);

inline constexpr uint32_t kGgufTypeF32 = 0u;
inline constexpr uint32_t kGgufTypeF16 = 1u;
inline constexpr uint32_t kGgufTypeQ4_0 = 2u;
inline constexpr uint32_t kGgufTypeQ8_0 = 8u;
inline constexpr uint32_t kGgufTypeQ6_K = 14u;
inline constexpr uint32_t kGgufTypeI8 = 24u;
inline constexpr uint32_t kGgufTypeI32 = 26u;
inline constexpr uint32_t kGgufTypeBF16 = 30u;

[[nodiscard]] inline double acklam_gaussian_icdf(double p_in) noexcept {
  const double p = std::clamp(p_in, 1e-12, 1.0 - 1e-12);
  static constexpr double A[6] = {
      -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
       1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00,
  };
  static constexpr double B[5] = {
      -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
       6.680131188771972e+01, -1.328068155288572e+01,
  };
  static constexpr double C[6] = {
      -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00,
  };
  static constexpr double D[4] = {
       7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
       3.754408661907416e+00,
  };
  constexpr double kPLow = 0.02425;
  constexpr double kPHigh = 1.0 - kPLow;

  if (p < kPLow) {
    const double q = std::sqrt(-2.0 * std::log(p));
    return (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) /
           ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
  }
  if (p <= kPHigh) {
    const double q = p - 0.5;
    const double r = q * q;
    return (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q /
           (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0);
  }
  const double q = std::sqrt(-2.0 * std::log(1.0 - p));
  return -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) /
          ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
}

[[nodiscard]] inline uint16_t host_f32_to_f16(float f) noexcept {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(float));
  const uint32_t s = (x >> 16u) & 0x8000u;
  const int32_t e = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127 + 15;
  uint32_t m = x & 0x7FFFFFu;
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(s);
    m |= 0x800000u;
    const uint32_t sh = static_cast<uint32_t>(14 - e);
    return static_cast<uint16_t>(s | ((m + (1u << (sh - 1u))) >> sh));
  }
  if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
  const uint32_t exp_mant = (static_cast<uint32_t>(e) << 10u) + ((m + 0x1000u) >> 13u);
  if (exp_mant >= 0x7C00u) return static_cast<uint16_t>(s | 0x7C00u);
  return static_cast<uint16_t>(s | exp_mant);
}

inline void build_t16_codebook_f32x2(std::vector<float>& out_f32) {
  out_f32.resize((kExl3Cb12I8ScaleOffsetF2 + 1u) * 2u);
  for (uint32_t idx = 0; idx < 65536u; ++idx) {
    uint32_t h0 = (idx ^ 0x3A2Fu) * kExl3T16McgMult;
    h0 ^= h0 >> 16u;
    h0 *= 0x85EBCA6Bu;
    h0 ^= h0 >> 13u;

    uint32_t h1 = (idx + 0x9E3779B9u) * (kExl3T16McgMult ^ 0x05A53A2Fu);
    h1 ^= h1 >> 16u;
    h1 *= 0xC2B2AE35u;
    h1 ^= h1 >> 13u;

    const double u0 = (static_cast<double>(h0 >> 8u) + 0.5) / 16777216.0;
    const double u1 = (static_cast<double>(h1 >> 8u) + 0.5) / 16777216.0;
    out_f32[2u * idx + 0u] = static_cast<float>(acklam_gaussian_icdf(u0));
    out_f32[2u * idx + 1u] = static_cast<float>(acklam_gaussian_icdf(u1));
  }

  auto u32_to_f32 = [](uint32_t u) noexcept -> float {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
  };
  for (uint32_t b = 0; b < static_cast<uint32_t>(kExl3IcdfLutBins); ++b) {
    const double p0 = static_cast<double>(u32_to_f32(kExl3IcdfBaseBits + (b << 17u)));
    const double p1 = static_cast<double>(u32_to_f32(kExl3IcdfBaseBits + ((b + 1u) << 17u)));
    float c_y0 = 0.0f;
    float c_dy = 0.0f;
    if (p0 < 0.5) {
      const double p1c = std::min(0.5, p1);
      const double y0 = -acklam_gaussian_icdf(p0);
      const double y1 = (p1c >= 0.5) ? 0.0 : -acklam_gaussian_icdf(p1c);
      const double pm = 0.5 * (p0 + p1c);
      const double ym = (pm >= 0.5) ? 0.0 : -acklam_gaussian_icdf(pm);
      const double mid_err = ym - 0.5 * (y0 + y1);
      c_y0 = static_cast<float>(y0 + 0.5 * mid_err);
      c_dy = static_cast<float>((y1 - y0) * (1.0 / 131072.0));
    }
    out_f32[2u * (kExl3IcdfLutOffsetF2 + b) + 0u] = c_y0;
    out_f32[2u * (kExl3IcdfLutOffsetF2 + b) + 1u] = c_dy;
  }

  uint32_t* cb12_dst = reinterpret_cast<uint32_t*>(&out_f32[2u * kExl3Cb12Fp16x2OffsetF2]);
  float cb12_amax = 0.0f;
  for (uint32_t trans = 0; trans < static_cast<uint32_t>(kExl3Cb12Entries); ++trans) {
    const uint32_t idx16 = ((trans << 4u) | (trans & 0xFu)) & 0xFFFFu;
    const float g0 = out_f32[2u * idx16 + 0u];
    const float g1 = out_f32[2u * idx16 + 1u];
    cb12_amax = std::max(cb12_amax, std::max(std::fabs(g0), std::fabs(g1)));
    const uint16_t g0_h = host_f32_to_f16(g0);
    const uint16_t g1_h = host_f32_to_f16(g1);
    cb12_dst[trans] = static_cast<uint32_t>(g0_h) | (static_cast<uint32_t>(g1_h) << 16u);
  }
  const float cb12_i8_scale = cb12_amax * (1.0f / 127.0f);
  const float inv_cb12_i8_scale = (cb12_amax > 0.0f) ? (127.0f / cb12_amax) : 0.0f;
  uint16_t* cb12_i8_dst = reinterpret_cast<uint16_t*>(&out_f32[2u * kExl3Cb12I8x2OffsetF2]);
  for (uint32_t trans = 0; trans < static_cast<uint32_t>(kExl3Cb12Entries); ++trans) {
    const uint32_t idx16 = ((trans << 4u) | (trans & 0xFu)) & 0xFFFFu;
    const float g0 = out_f32[2u * idx16 + 0u];
    const float g1 = out_f32[2u * idx16 + 1u];
    const int32_t q0 = std::clamp<int32_t>(static_cast<int32_t>(std::lrint(g0 * inv_cb12_i8_scale)), -127, 127);
    const int32_t q1 = std::clamp<int32_t>(static_cast<int32_t>(std::lrint(g1 * inv_cb12_i8_scale)), -127, 127);
    cb12_i8_dst[trans] = static_cast<uint16_t>(
        (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8u));
  }
  out_f32[2u * kExl3Cb12I8ScaleOffsetF2 + 0u] = cb12_i8_scale;
  out_f32[2u * kExl3Cb12I8ScaleOffsetF2 + 1u] = cb12_amax;
}

// Shared 8-tile bitstream -> SIMD32 MSB-first plane packer (`uint32_t planes[b_bits][32]`).
// Used by both EXL3T16 (zero-overhead repack) and EXL3I8 (16B-aligned ksup repack).
inline void pack_exl3_ksup_planes_simd32(
    const uint8_t* const tile_pays[8],
    const bool tile_active[8],
    uint8_t b_bits,
    uint32_t* dst_planes) noexcept {
  const uint32_t sym_mask = (1u << b_bits) - 1u;
  const size_t pay_bytes = 16u * static_cast<size_t>(b_bits);
  uint32_t msb_tile_lane[8][32];
  for (size_t s = 0; s < 8u; ++s) {
    if (!tile_active[s]) {
      std::memset(msb_tile_lane[s], 0, sizeof(msb_tile_lane[s]));
      continue;
    }
    const uint8_t* pay = tile_pays[s];
    for (uint32_t lane = 0; lane < 32u; ++lane) {
      const uint32_t chunk_k = ((lane & 15u) << 1u) | (lane >> 4u);
      const size_t bit0 = static_cast<size_t>(chunk_k) * (4u * static_cast<size_t>(b_bits));
      const size_t byte0 = bit0 >> 3u;
      const uint32_t sh0 = static_cast<uint32_t>(bit0 & 7u);
      uint64_t raw64 = 0u;
      const size_t n_copy = std::min<size_t>(8u, pay_bytes - byte0);
      std::memcpy(&raw64, pay + byte0, n_copy);
      const uint32_t raw_m = static_cast<uint32_t>(raw64 >> sh0);
      const uint32_t sym0 = (raw_m >> (0u * b_bits)) & sym_mask;
      const uint32_t sym1 = (raw_m >> (1u * b_bits)) & sym_mask;
      const uint32_t sym2 = (raw_m >> (2u * b_bits)) & sym_mask;
      const uint32_t sym3 = (raw_m >> (3u * b_bits)) & sym_mask;
      msb_tile_lane[s][lane] =
          (sym0 << (3u * b_bits)) |
          (sym1 << (2u * b_bits)) |
          (sym2 << (1u * b_bits)) |
          sym3;
    }
  }
  for (uint32_t lane = 0; lane < 32u; ++lane) {
    uint32_t lw[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    for (uint32_t s = 0; s < 8u; ++s) {
      const uint32_t cm = msb_tile_lane[s][lane];
      const uint32_t bpos = s * (4u * b_bits);
      const uint32_t wi = bpos >> 5u;
      const uint32_t sh = bpos & 31u;
      lw[wi] |= (cm << sh);
      if (sh > 0u && (sh + 4u * b_bits) > 32u) {
        lw[wi + 1u] |= (cm >> (32u - sh));
      }
    }
    for (uint32_t p = 0; p < b_bits; ++p) {
      dst_planes[p * 32u + lane] = lw[p];
    }
  }
}

// Lossless, zero-byte-overhead (`total_tiles_bytes` identical!) on-load repacker from serial GGUF
// EXL3T16 tiles into 16-byte-aligned `K_SUPER=8` (`128` K-col) SIMD32 MSB-first lane planes:
//   `[uint16_t sc_h[8] (16 B)] + [uint32_t planes[b_bits][32] (128 * b_bits B)]`
// where hardware `lane in 0..31` owns `chunk_k = ((lane & 15) << 1) | (lane >> 4)`.
inline void repack_exl3t16_simd32_k8_rows(
    const uint8_t* src_tiles,
    uint8_t* dst_tiles,
    int32_t in_dim,
    uint8_t b_bits,
    int32_t tr_beg,
    int32_t tr_end) noexcept {
  const size_t tiles_c = static_cast<size_t>(in_dim) >> 4u;
  const size_t n_ksup = tiles_c >> 3u;
  const size_t tile_bytes = 2u + 16u * static_cast<size_t>(b_bits);
  const size_t ksup_bytes = 8u * tile_bytes;

  for (int32_t tr = tr_beg; tr < tr_end; ++tr) {
    const uint8_t* src_row = src_tiles + static_cast<size_t>(tr) * tiles_c * tile_bytes;
    uint8_t* dst_row = dst_tiles + static_cast<size_t>(tr) * n_ksup * ksup_bytes;
    for (size_t ks = 0; ks < n_ksup; ++ks) {
      uint8_t* dst_ks = dst_row + ks * ksup_bytes;
      uint16_t sc_arr[8];
      const uint8_t* tile_pays[8];
      bool tile_active[8];
      for (size_t s = 0; s < 8u; ++s) {
        const uint8_t* st = src_row + (ks * 8u + s) * tile_bytes;
        uint16_t sc_h = 0;
        std::memcpy(&sc_h, st, 2u);
        sc_arr[s] = sc_h;
        tile_pays[s] = st + 2u;
        tile_active[s] = ((sc_h & 0x7FFFu) != 0u);
      }
      std::memcpy(dst_ks, sc_arr, 16u);
      pack_exl3_ksup_planes_simd32(
          tile_pays, tile_active, b_bits, reinterpret_cast<uint32_t*>(dst_ks + 16u));
    }
  }
}

// On-load repacker from serial GGUF EXL3I8 ksup blocks (`[f32 d_ksup (4B)] + [8 * 16*b_bits B]`)
// into 16-byte-aligned SIMD32 MSB-first lane planes matching `Exl3KSupWords<B_BITS>`:
//   `[float d_ksup, uint32_t pad[3] (16 B)] + [uint32_t planes[b_bits][32] (128 * b_bits B)]`.
inline void repack_exl3i8_simd32_k8_rows(
    const uint8_t* src_ksup,
    uint8_t* dst_ksup,
    int32_t in_dim,
    uint8_t b_bits,
    int32_t tr_beg,
    int32_t tr_end) noexcept {
  const size_t n_ksup = static_cast<size_t>(in_dim) >> 7u;
  const size_t pay_bytes = 16u * static_cast<size_t>(b_bits);
  const size_t src_ksup_bytes = 4u + 8u * pay_bytes;
  const size_t dst_ksup_bytes = 16u + 8u * pay_bytes;

  for (int32_t tr = tr_beg; tr < tr_end; ++tr) {
    const uint8_t* src_row = src_ksup + static_cast<size_t>(tr) * n_ksup * src_ksup_bytes;
    uint8_t* dst_row = dst_ksup + static_cast<size_t>(tr) * n_ksup * dst_ksup_bytes;
    for (size_t ks = 0; ks < n_ksup; ++ks) {
      const uint8_t* sk = src_row + ks * src_ksup_bytes;
      uint8_t* dk = dst_row + ks * dst_ksup_bytes;
      float d_ksup = 0.0f;
      std::memcpy(&d_ksup, sk, 4u);
      const bool active = (d_ksup != 0.0f) && std::isfinite(d_ksup);
      const uint32_t hdr[4] = {0u, 0u, 0u, 0u};
      std::memcpy(dk, hdr, 16u);
      std::memcpy(dk, &d_ksup, 4u);
      const uint8_t* tile_pays[8];
      bool tile_active[8];
      for (size_t s = 0; s < 8u; ++s) {
        tile_pays[s] = sk + 4u + s * pay_bytes;
        tile_active[s] = active;
      }
      pack_exl3_ksup_planes_simd32(
          tile_pays, tile_active, b_bits, reinterpret_cast<uint32_t*>(dk + 16u));
    }
  }
}

// Folds `svh_bits` sign (`0 -> +1, 1 -> -1`) with per-row FP32 scale `row_scale_f32` on load.
inline void fold_exl3i8_svh_scale_f32(
    const uint8_t* svh_bits,
    const uint8_t* row_scale_raw,
    int32_t out_dim,
    float* dst_svh_scale) noexcept {
  for (int32_t i = 0; i < out_dim; ++i) {
    float rs = 0.0f;
    std::memcpy(&rs, row_scale_raw + static_cast<size_t>(i) * 4u, 4u);
    const float sgn = ((svh_bits[i >> 3] >> (i & 7)) & 1u) ? -1.0f : 1.0f;
    dst_svh_scale[i] = sgn * rs;
  }
}

struct Exl3ParsedHeader {
  bool is_i8 = false;
  int32_t out_dim = 0;
  int32_t in_dim = 0;
  uint8_t b_bits = 0;
  uint8_t l_bits = 0;
  uint16_t had_in_blk = 128;
  uint16_t had_out_blk = 128;
  uint16_t pad_in_delta = 0;
  size_t suh_off = 0;
  size_t suh_bytes = 0;
  size_t svh_off = 0;
  size_t svh_bytes = 0;
  size_t row_scale_off = 0;
  size_t row_scale_bytes = 0;
  size_t tiles_off = 0;
  size_t tile_bytes = 0;
  size_t total_tiles_bytes = 0;
  size_t repacked_tiles_bytes = 0;
};

[[nodiscard]] inline bool is_exl3i8_magic(const uint8_t* bytes, size_t len) noexcept {
  return bytes != nullptr && len >= 24u && std::memcmp(bytes, "EXL3I8\0\0", 8u) == 0;
}

[[nodiscard]] inline bool parse_exl3i8_header(
    const uint8_t* bytes,
    size_t len,
    Exl3ParsedHeader& out,
    std::string& err) {
  if (!is_exl3i8_magic(bytes, len)) {
    err = "invalid EXL3I8 magic header";
    return false;
  }
  uint32_t out_d = 0, in_d = 0;
  uint16_t had_in = 0, had_out = 0, pad_delta = 0;
  std::memcpy(&out_d, bytes + 8u, 4u);
  std::memcpy(&in_d, bytes + 12u, 4u);
  const uint8_t b = bytes[16u];
  const uint8_t l = bytes[17u];
  std::memcpy(&had_in, bytes + 18u, 2u);
  std::memcpy(&had_out, bytes + 20u, 2u);
  std::memcpy(&pad_delta, bytes + 22u, 2u);

  if (out_d == 0u || in_d == 0u || (out_d % 16u) != 0u || (in_d % 16u) != 0u) {
    err = "EXL3I8 matrix dims must be positive multiples of 16";
    return false;
  }
  if (b < 4u || b > 8u || l != 12u) {
    err = "EXL3I8 requires b_bits in 4..8 and l_bits == 12";
    return false;
  }
  if (had_in == 0u) had_in = 128u;
  if (had_out == 0u) had_out = 128u;
  if (had_in != 128u || had_out != 128u || (in_d % 128u) != 0u || (out_d % 128u) != 0u) {
    err = "EXL3I8 GPU fast path requires 128-divisible padded dims (had_in=had_out=128)";
    return false;
  }

  const size_t suh_b = (static_cast<size_t>(in_d) + 7u) / 8u;
  const size_t svh_b = (static_cast<size_t>(out_d) + 7u) / 8u;
  const size_t rs_b = static_cast<size_t>(out_d) * 4u;
  const size_t n_tiles_r = static_cast<size_t>(out_d) / 16u;
  const size_t n_ksup = static_cast<size_t>(in_d) / 128u;
  const size_t src_ksup_b = 4u + 128u * static_cast<size_t>(b);
  const size_t dst_ksup_b = 16u + 128u * static_cast<size_t>(b);
  const size_t tiles_b = n_tiles_r * n_ksup * src_ksup_b;
  const size_t repacked_b = n_tiles_r * n_ksup * dst_ksup_b;
  const size_t expected = 24u + suh_b + svh_b + rs_b + tiles_b;
  if (len != expected) {
    err = "EXL3I8 payload byte length mismatch (got " + std::to_string(len) +
          ", expected " + std::to_string(expected) + ")";
    return false;
  }

  out = Exl3ParsedHeader{};
  out.is_i8 = true;
  out.out_dim = static_cast<int32_t>(out_d);
  out.in_dim = static_cast<int32_t>(in_d);
  out.b_bits = b;
  out.l_bits = l;
  out.had_in_blk = had_in;
  out.had_out_blk = had_out;
  out.pad_in_delta = pad_delta;
  out.suh_off = 24u;
  out.suh_bytes = suh_b;
  out.svh_off = 24u + suh_b;
  out.svh_bytes = svh_b;
  out.row_scale_off = 24u + suh_b + svh_b;
  out.row_scale_bytes = rs_b;
  out.tiles_off = 24u + suh_b + svh_b + rs_b;
  out.tile_bytes = src_ksup_b;
  out.total_tiles_bytes = tiles_b;
  out.repacked_tiles_bytes = repacked_b;
  return true;
}

[[nodiscard]] inline bool parse_exl3t16_header(
    const uint8_t* bytes,
    size_t len,
    Exl3ParsedHeader& out,
    std::string& err) {
  if (bytes == nullptr || len < 24u || std::memcmp(bytes, "EXL3T16\0", 8u) != 0) {
    err = "invalid EXL3T16 magic header";
    return false;
  }
  uint32_t out_d = 0, in_d = 0;
  uint16_t had_in = 0, had_out = 0, rsv = 0;
  std::memcpy(&out_d, bytes + 8u, 4u);
  std::memcpy(&in_d, bytes + 12u, 4u);
  const uint8_t b = bytes[16u];
  const uint8_t l = bytes[17u];
  std::memcpy(&had_in, bytes + 18u, 2u);
  std::memcpy(&had_out, bytes + 20u, 2u);
  std::memcpy(&rsv, bytes + 22u, 2u);

  if (out_d == 0u || in_d == 0u || (out_d % 16u) != 0u || (in_d % 16u) != 0u) {
    err = "EXL3T16 matrix dims must be positive multiples of 16";
    return false;
  }
  if (b < 4u || b > 8u || l < 8u || l > 16u || l < b) {
    err = "EXL3T16 invalid (b_bits, l_bits)";
    return false;
  }
  if (had_in == 0u) had_in = 128u;
  if (had_out == 0u) had_out = 128u;
  if (had_in != 128u || had_out != 128u || (in_d % 128u) != 0u || (out_d % 128u) != 0u) {
    err = "EXL3T16 GPU fast path requires 128-divisible padded dims (had_in=had_out=128)";
    return false;
  }

  const size_t suh_b = (static_cast<size_t>(in_d) + 7u) / 8u;
  const size_t svh_b = (static_cast<size_t>(out_d) + 7u) / 8u;
  const size_t tile_b = 2u + 16u * static_cast<size_t>(b);
  const size_t n_tiles = (static_cast<size_t>(out_d) / 16u) * (static_cast<size_t>(in_d) / 16u);
  const size_t tiles_b = n_tiles * tile_b;
  const size_t expected = 24u + suh_b + svh_b + tiles_b;
  if (len != expected) {
    err = "EXL3T16 payload byte length mismatch (got " + std::to_string(len) +
          ", expected " + std::to_string(expected) + ")";
    return false;
  }

  out.out_dim = static_cast<int32_t>(out_d);
  out.in_dim = static_cast<int32_t>(in_d);
  out.b_bits = b;
  out.l_bits = l;
  out.had_in_blk = had_in;
  out.had_out_blk = had_out;
  out.pad_in_delta = rsv;
  out.suh_off = 24u;
  out.suh_bytes = suh_b;
  out.svh_off = 24u + suh_b;
  out.svh_bytes = svh_b;
  out.tiles_off = 24u + suh_b + svh_b;
  out.tile_bytes = tile_b;
  out.total_tiles_bytes = tiles_b;
  out.repacked_tiles_bytes = tiles_b;
  return true;
}

struct MixAGgufTensor {
  std::string name;
  uint32_t gguf_type = 0;
  uint32_t n_dims = 0;
  std::array<uint64_t, 4> ne{1, 1, 1, 1};
  uint64_t rel_offset = 0;
  size_t n_bytes = 0;
  const uint8_t* data = nullptr;
};

class MixAGgufFile {
 public:
  MixAGgufFile() = default;
  ~MixAGgufFile() { close(); }
  MixAGgufFile(const MixAGgufFile&) = delete;
  MixAGgufFile& operator=(const MixAGgufFile&) = delete;

  void close() noexcept {
    if (base_ != nullptr && size_ > 0u) {
      ::munmap(const_cast<uint8_t*>(base_), size_);
    }
    base_ = nullptr;
    size_ = 0u;
    tensors_.clear();
    index_.clear();
    u64_kv_.clear();
    f32_kv_.clear();
    u32_arr_kv_.clear();
    f32_arr_kv_.clear();
    str_kv_.clear();
    kv_vtype_.clear();
  }

  void advise_dontneed() noexcept {
    if (base_ != nullptr && size_ > 0u) {
      (void)::madvise(const_cast<uint8_t*>(base_), size_, MADV_DONTNEED);
    }
  }

  [[nodiscard]] bool open(const std::string& path, std::string& err) {
    close();
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      err = "MixAGgufFile: cannot open " + path + ": " + std::strerror(errno);
      return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 24) {
      ::close(fd);
      err = "MixAGgufFile: invalid regular file " + path;
      return false;
    }
    const size_t fsz = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    const int m_err = errno;
    ::close(fd);
    if (ptr == MAP_FAILED) {
      err = "MixAGgufFile: mmap failed on " + path + ": " + std::strerror(m_err);
      return false;
    }
    base_ = static_cast<const uint8_t*>(ptr);
    size_ = fsz;
    if (!parse(err)) {
      close();
      return false;
    }
    return true;
  }

  [[nodiscard]] const MixAGgufTensor* find_tensor(std::string_view name) const {
    const auto it = index_.find(std::string(name));
    return (it == index_.end()) ? nullptr : &tensors_[it->second];
  }

  [[nodiscard]] std::optional<uint64_t> kv_u64(std::string_view key) const {
    const auto it = u64_kv_.find(std::string(key));
    return (it == u64_kv_.end()) ? std::nullopt : std::optional<uint64_t>(it->second);
  }

  [[nodiscard]] std::optional<float> kv_f32(std::string_view key) const {
    const auto it = f32_kv_.find(std::string(key));
    return (it == f32_kv_.end()) ? std::nullopt : std::optional<float>(it->second);
  }

  [[nodiscard]] const std::vector<uint32_t>* kv_u32_array(std::string_view key) const {
    const auto it = u32_arr_kv_.find(std::string(key));
    return (it == u32_arr_kv_.end()) ? nullptr : &it->second;
  }

  [[nodiscard]] const std::vector<float>* kv_f32_array(std::string_view key) const {
    const auto it = f32_arr_kv_.find(std::string(key));
    return (it == f32_arr_kv_.end()) ? nullptr : &it->second;
  }

  [[nodiscard]] std::optional<std::string_view> kv_str(std::string_view key) const {
    const auto it = str_kv_.find(std::string(key));
    return (it == str_kv_.end()) ? std::nullopt : std::optional<std::string_view>(it->second);
  }

  [[nodiscard]] std::optional<uint32_t> kv_vtype(std::string_view key) const {
    const auto it = kv_vtype_.find(std::string(key));
    return (it == kv_vtype_.end()) ? std::nullopt : std::optional<uint32_t>(it->second);
  }

  [[nodiscard]] bool has_kv(std::string_view key) const {
    return kv_vtype_.find(std::string(key)) != kv_vtype_.end();
  }

  [[nodiscard]] const std::vector<MixAGgufTensor>& tensors() const noexcept { return tensors_; }
  [[nodiscard]] size_t file_size() const noexcept { return size_; }

 private:
  [[nodiscard]] static bool type_block_info(uint32_t t, size_t& blk_elems, size_t& blk_bytes) noexcept {
    switch (t) {
      case kGgufTypeF32:  blk_elems = 1u;   blk_bytes = 4u;   return true;
      case kGgufTypeF16:  blk_elems = 1u;   blk_bytes = 2u;   return true;
      case kGgufTypeQ4_0: blk_elems = 32u;  blk_bytes = 18u;  return true;
      case kGgufTypeQ8_0: blk_elems = 32u;  blk_bytes = 34u;  return true;
      case kGgufTypeQ6_K: blk_elems = 256u; blk_bytes = 210u; return true;
      case kGgufTypeI8:   blk_elems = 1u;   blk_bytes = 1u;   return true;
      case kGgufTypeI32:  blk_elems = 1u;   blk_bytes = 4u;   return true;
      case kGgufTypeBF16: blk_elems = 1u;   blk_bytes = 2u;   return true;
      default: return false;
    }
  }

  bool skip_val(
      uint32_t vtype,
      size_t& pos,
      std::string* cap_str,
      uint64_t* cap_u64,
      float* cap_f32,
      std::vector<uint32_t>* cap_u32_arr,
      std::vector<float>* cap_f32_arr,
      std::string& err,
      uint32_t* out_arr_et = nullptr) {
    auto need = [&](size_t n) -> bool {
      if (n > size_ - pos) { err = "MixAGgufFile: truncated metadata"; return false; }
      return true;
    };
    switch (vtype) {
      case 0: case 1: case 7: {
        if (!need(1u)) return false;
        if (cap_u64) *cap_u64 = base_[pos];
        pos += 1u;
        return true;
      }
      case 2: case 3: {
        if (!need(2u)) return false;
        uint16_t v = 0; std::memcpy(&v, base_ + pos, 2u);
        if (cap_u64) *cap_u64 = v;
        pos += 2u;
        return true;
      }
      case 4: case 5: case 6: {
        if (!need(4u)) return false;
        if (vtype == 6u) {
          float fv = 0.0f; std::memcpy(&fv, base_ + pos, 4u);
          if (cap_f32) *cap_f32 = fv;
        } else {
          uint32_t v = 0; std::memcpy(&v, base_ + pos, 4u);
          if (cap_u64) *cap_u64 = v;
        }
        pos += 4u;
        return true;
      }
      case 10: case 11: case 12: {
        if (!need(8u)) return false;
        uint64_t v = 0; std::memcpy(&v, base_ + pos, 8u);
        if (cap_u64 && vtype != 12u) *cap_u64 = v;
        pos += 8u;
        return true;
      }
      case 8: {
        if (!need(8u)) return false;
        uint64_t slen = 0; std::memcpy(&slen, base_ + pos, 8u); pos += 8u;
        if (slen > size_ - pos) { err = "MixAGgufFile: string overflow"; return false; }
        if (cap_str && slen <= 65536u) {
          cap_str->assign(reinterpret_cast<const char*>(base_ + pos), static_cast<size_t>(slen));
        }
        pos += static_cast<size_t>(slen);
        return true;
      }
      case 9: {
        if (!need(12u)) return false;
        uint32_t et = 0; uint64_t cnt = 0;
        std::memcpy(&et, base_ + pos, 4u);
        std::memcpy(&cnt, base_ + pos + 4u, 8u);
        pos += 12u;
        if (out_arr_et != nullptr && cnt <= 65536u) *out_arr_et = et;
        const bool keep_u32 = (cap_u32_arr != nullptr && et == 4u && cnt <= 65536u);
        const bool keep_f32 = (cap_f32_arr != nullptr && et == 6u && cnt <= 65536u);
        if (keep_u32) cap_u32_arr->reserve(static_cast<size_t>(cnt));
        if (keep_f32) cap_f32_arr->reserve(static_cast<size_t>(cnt));
        for (uint64_t i = 0; i < cnt; ++i) {
          uint64_t elem_u64 = 0;
          float elem_f32 = 0.0f;
          if (!skip_val(et, pos, nullptr, keep_u32 ? &elem_u64 : nullptr,
                        keep_f32 ? &elem_f32 : nullptr, nullptr, nullptr, err)) {
            return false;
          }
          if (keep_u32) cap_u32_arr->push_back(static_cast<uint32_t>(elem_u64));
          if (keep_f32) cap_f32_arr->push_back(elem_f32);
        }
        return true;
      }
      default:
        err = "MixAGgufFile: unknown GGUF KV type " + std::to_string(vtype);
        return false;
    }
  }

  bool parse(std::string& err) {
    if (size_ < 24u || std::memcmp(base_, "GGUF", 4u) != 0) {
      err = "MixAGgufFile: bad GGUF magic";
      return false;
    }
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    std::memcpy(&ver, base_ + 4u, 4u);
    std::memcpy(&n_tensors, base_ + 8u, 8u);
    std::memcpy(&n_kv, base_ + 16u, 8u);
    if ((ver != 2u && ver != 3u) || n_tensors > 65536u || n_kv > 65536u) {
      err = "MixAGgufFile: unsupported GGUF version or header counts";
      return false;
    }
    size_t pos = 24u;
    auto read_str = [&](std::string& out) -> bool {
      if (8u > size_ - pos) { err = "MixAGgufFile: truncated string len"; return false; }
      uint64_t slen = 0; std::memcpy(&slen, base_ + pos, 8u); pos += 8u;
      if (slen > size_ - pos || slen > (16ull << 20)) { err = "MixAGgufFile: invalid string len"; return false; }
      out.assign(reinterpret_cast<const char*>(base_ + pos), static_cast<size_t>(slen));
      pos += static_cast<size_t>(slen);
      return true;
    };

    size_t alignment = 32u;
    for (uint64_t i = 0; i < n_kv; ++i) {
      std::string key;
      if (!read_str(key)) return false;
      if (4u > size_ - pos) { err = "MixAGgufFile: truncated kv type"; return false; }
      uint32_t vtype = 0; std::memcpy(&vtype, base_ + pos, 4u); pos += 4u;
      std::string s_val;
      uint64_t u_val = UINT64_MAX;
      float f_val = 0.0f;
      std::vector<uint32_t> u32_arr;
      std::vector<float> f32_arr;
      uint32_t arr_et = UINT32_MAX;
      if (!skip_val(vtype, pos, &s_val, &u_val, (vtype == 6u) ? &f_val : nullptr,
                    (vtype == 9u) ? &u32_arr : nullptr,
                    (vtype == 9u) ? &f32_arr : nullptr, err,
                    (vtype == 9u) ? &arr_et : nullptr)) {
        return false;
      }
      if (key == "general.alignment" && u_val != UINT64_MAX && u_val >= 1u && (u_val & (u_val - 1u)) == 0u) {
        alignment = static_cast<size_t>(u_val);
      }
      kv_vtype_[key] = vtype;
      if (u_val != UINT64_MAX) u64_kv_[key] = u_val;
      if (vtype == 6u) f32_kv_[key] = f_val;
      if (vtype == 9u && arr_et == 4u) u32_arr_kv_[key] = std::move(u32_arr);
      if (vtype == 9u && arr_et == 6u) f32_arr_kv_[key] = std::move(f32_arr);
      if (vtype == 8u) str_kv_[key] = std::move(s_val);
    }

    tensors_.resize(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
      auto& t = tensors_[static_cast<size_t>(i)];
      if (!read_str(t.name)) return false;
      if (4u > size_ - pos) { err = "MixAGgufFile: truncated tensor ndims"; return false; }
      std::memcpy(&t.n_dims, base_ + pos, 4u); pos += 4u;
      if (t.n_dims == 0u || t.n_dims > 4u) { err = "MixAGgufFile: invalid tensor ndims"; return false; }
      if (static_cast<size_t>(t.n_dims) * 8u + 12u > size_ - pos) {
        err = "MixAGgufFile: truncated tensor info";
        return false;
      }
      for (uint32_t d = 0; d < t.n_dims; ++d) {
        std::memcpy(&t.ne[d], base_ + pos, 8u);
        pos += 8u;
      }
      std::memcpy(&t.gguf_type, base_ + pos, 4u); pos += 4u;
      std::memcpy(&t.rel_offset, base_ + pos, 8u); pos += 8u;

      size_t blk_elems = 0, blk_bytes = 0;
      if (!type_block_info(t.gguf_type, blk_elems, blk_bytes)) {
        err = "MixAGgufFile: unsupported GGUF tensor type " + std::to_string(t.gguf_type) +
              " on " + t.name;
        return false;
      }
      if ((t.ne[0] % blk_elems) != 0u) {
        err = "MixAGgufFile: tensor ne[0] not divisible by block size on " + t.name;
        return false;
      }
      const size_t row_b = (static_cast<size_t>(t.ne[0]) / blk_elems) * blk_bytes;
      size_t rows = 1u;
      for (uint32_t d = 1; d < t.n_dims; ++d) rows *= static_cast<size_t>(t.ne[d]);
      t.n_bytes = rows * row_b;
      index_[t.name] = static_cast<size_t>(i);
    }

    const size_t data_base = (pos + alignment - 1u) & ~(alignment - 1u);
    for (auto& t : tensors_) {
      const size_t abs_off = data_base + static_cast<size_t>(t.rel_offset);
      if (abs_off > size_ || t.n_bytes > size_ - abs_off) {
        err = "MixAGgufFile: tensor payload out of bounds on " + t.name;
        return false;
      }
      t.data = base_ + abs_off;
    }
    return true;
  }

  const uint8_t* base_ = nullptr;
  size_t size_ = 0u;
  std::vector<MixAGgufTensor> tensors_;
  std::unordered_map<std::string, size_t> index_;
  std::unordered_map<std::string, uint64_t> u64_kv_;
  std::unordered_map<std::string, float> f32_kv_;
  std::unordered_map<std::string, std::vector<uint32_t>> u32_arr_kv_;
  std::unordered_map<std::string, std::vector<float>> f32_arr_kv_;
  std::unordered_map<std::string, std::string> str_kv_;
  std::unordered_map<std::string, uint32_t> kv_vtype_;
};

[[nodiscard]] inline float host_f16_to_f32(uint16_t h) noexcept {
  const uint32_t s = (static_cast<uint32_t>(h) >> 15u) & 1u;
  const uint32_t e = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
  const uint32_t m = static_cast<uint32_t>(h) & 0x3FFu;
  uint32_t u = 0;
  if (e == 0u) {
    if (m == 0u) u = s << 31u;
    else {
      uint32_t em = m, ee = 127u - 14u;
      while ((em & 0x400u) == 0u) { em <<= 1u; --ee; }
      em &= 0x3FFu;
      u = (s << 31u) | (ee << 23u) | (em << 13u);
    }
  } else if (e == 31u) {
    u = (s << 31u) | (0xFFu << 23u) | (m << 13u);
  } else {
    u = (s << 31u) | ((e + 112u) << 23u) | (m << 13u);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

inline void dequant_gguf_q4_0_row(const uint8_t* row_raw, size_t padded_cols, float* out_f32) noexcept {
  const size_t nblk = padded_cols / 32u;
  for (size_t b = 0; b < nblk; ++b) {
    const uint8_t* blk = row_raw + b * 18u;
    uint16_t d_h = 0;
    std::memcpy(&d_h, blk, 2u);
    const float d = host_f16_to_f32(d_h);
    const uint8_t* qs = blk + 2u;
    float* y = out_f32 + b * 32u;
    for (size_t j = 0; j < 16u; ++j) {
      const uint8_t byte = qs[j];
      y[j]       = d * static_cast<float>(static_cast<int32_t>(byte & 0x0Fu) - 8);
      y[j + 16u] = d * static_cast<float>(static_cast<int32_t>(byte >> 4u) - 8);
    }
  }
}

inline void dequant_gguf_q6_k_row(const uint8_t* row_raw, size_t padded_cols, float* out_f32) noexcept {
  const size_t n_sb = padded_cols / 256u;
  for (size_t bi = 0; bi < n_sb; ++bi) {
    const uint8_t* blk = row_raw + bi * 210u;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128u;
    const uint8_t* sc = blk + 192u;
    uint16_t d_h = 0;
    std::memcpy(&d_h, blk + 208u, 2u);
    const float d = host_f16_to_f32(d_h);
    float* y = out_f32 + bi * 256u;
    for (size_t half_idx = 0; half_idx < 2u; ++half_idx) {
      const size_t y_off = half_idx * 128u;
      const size_t ql_off = half_idx * 64u;
      const size_t qh_off = half_idx * 32u;
      const size_t sc_off = half_idx * 8u;
      for (size_t l = 0; l < 32u; ++l) {
        const size_t is = l / 16u;
        const int32_t q1 = static_cast<int32_t>((ql[ql_off + l] & 0x0Fu) | ((qh[qh_off + l] & 3u) << 4u)) - 32;
        const int32_t q2 = static_cast<int32_t>((ql[ql_off + l + 32u] & 0x0Fu) | (((qh[qh_off + l] >> 2u) & 3u) << 4u)) - 32;
        const int32_t q3 = static_cast<int32_t>((ql[ql_off + l] >> 4u) | (((qh[qh_off + l] >> 4u) & 3u) << 4u)) - 32;
        const int32_t q4 = static_cast<int32_t>((ql[ql_off + l + 32u] >> 4u) | (((qh[qh_off + l] >> 6u) & 3u) << 4u)) - 32;
        y[y_off + l]       = d * static_cast<float>(static_cast<int8_t>(sc[sc_off + is + 0u])) * static_cast<float>(q1);
        y[y_off + l + 32u] = d * static_cast<float>(static_cast<int8_t>(sc[sc_off + is + 2u])) * static_cast<float>(q2);
        y[y_off + l + 64u] = d * static_cast<float>(static_cast<int8_t>(sc[sc_off + is + 4u])) * static_cast<float>(q3);
        y[y_off + l + 96u] = d * static_cast<float>(static_cast<int8_t>(sc[sc_off + is + 6u])) * static_cast<float>(q4);
      }
    }
  }
}

inline void unpack_gguf_q8_0_row_to_soa(
    const uint8_t* row_raw,
    size_t logical_cols,
    int8_t* dst_qs,
    uint16_t* dst_sc,
    size_t sc_stride) noexcept {
  const size_t nblk = logical_cols / 32u;
  for (size_t b = 0; b < nblk; ++b) {
    const uint8_t* blk = row_raw + b * 34u;
    uint16_t d_h = 0;
    std::memcpy(&d_h, blk, 2u);
    dst_sc[b] = d_h;
    std::memcpy(dst_qs + b * 32u, blk + 2u, 32u);
  }
  if (sc_stride > nblk) {
    std::memset(dst_sc + nblk, 0, (sc_stride - nblk) * sizeof(uint16_t));
  }
}

}  // namespace kps::keel::muse_exl3

#if defined(__HIPCC__) || defined(__CUDACC__)

namespace kps::keel::muse_kernels {

__device__ __forceinline__ int32_t muse_exl3_wave_id(int32_t tid) noexcept {
#if !defined(__CUDACC__)
  return __builtin_amdgcn_readfirstlane(tid >> 5);
#else
  return tid >> 5;
#endif
}

__device__ __forceinline__ void muse_exl3_fwht128_wave32(float4& v, int32_t lane) noexcept {
  {
    const float a0 = v.x, a1 = v.y, a2 = v.z, a3 = v.w;
    v.x = a0 + a1;
    v.y = a0 - a1;
    v.z = a2 + a3;
    v.w = a2 - a3;
  }
  {
    const float b0 = v.x, b1 = v.y, b2 = v.z, b3 = v.w;
    v.x = b0 + b2;
    v.y = b1 + b3;
    v.z = b0 - b2;
    v.w = b1 - b3;
  }
#pragma unroll
  for (int32_t mask = 1; mask <= 16; mask <<= 1) {
#if defined(__CUDACC__)
    const float px = __shfl_xor_sync(0xFFFFFFFFu, v.x, mask, 32);
    const float py = __shfl_xor_sync(0xFFFFFFFFu, v.y, mask, 32);
    const float pz = __shfl_xor_sync(0xFFFFFFFFu, v.z, mask, 32);
    const float pw = __shfl_xor_sync(0xFFFFFFFFu, v.w, mask, 32);
#else
    const float px = __shfl_xor(v.x, mask, 32);
    const float py = __shfl_xor(v.y, mask, 32);
    const float pz = __shfl_xor(v.z, mask, 32);
    const float pw = __shfl_xor(v.w, mask, 32);
#endif
    if ((lane & mask) != 0) {
      v.x = px - v.x;
      v.y = py - v.y;
      v.z = pz - v.z;
      v.w = pw - v.w;
    } else {
      v.x = v.x + px;
      v.y = v.y + py;
      v.z = v.z + pz;
      v.w = v.w + pw;
    }
  }
  constexpr float kInvSqrt128 = 0.08838834764831844f;
  v.x *= kInvSqrt128;
  v.y *= kInvSqrt128;
  v.z *= kInvSqrt128;
  v.w *= kInvSqrt128;
}

__device__ __forceinline__ float muse_exl3_sign_at(const uint8_t* __restrict__ bits, int32_t idx) noexcept {
  const uint8_t byte_v = bits[idx >> 3];
  return ((byte_v >> (idx & 7)) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float muse_exl3_icdf_from_hash_lds(
    uint32_t h,
    const float2* __restrict__ s_icdf) noexcept {
  const uint32_t q24 = h >> 8u;
  const bool neg = (q24 < 8388608u);
  const uint32_t pq = neg ? q24 : (16777215u - q24);
  const float p = (static_cast<float>(pq) + 0.5f) * (1.0f / 16777216.0f);
  const uint32_t pb = __float_as_uint(p) - muse_exl3::kExl3IcdfBaseBits;
  const float2 c = s_icdf[pb >> 17u];
  const float mag = fmaf(c.y, static_cast<float>(pb & 0x1FFFFu), c.x);
  return neg ? -mag : mag;
}

__device__ __forceinline__ void muse_exl3_t16_pair_unscaled_lds(
    uint32_t idx16,
    const float2* __restrict__ s_icdf,
    float& oa,
    float& ob) noexcept {
  uint32_t h0 = (idx16 ^ 0x3A2Fu) * muse_exl3::kExl3T16McgMult;
  h0 ^= h0 >> 16u;
  h0 *= 0x85EBCA6Bu;
  h0 ^= h0 >> 13u;

  uint32_t h1 = (idx16 + 0x9E3779B9u) * (muse_exl3::kExl3T16McgMult ^ 0x05A53A2Fu);
  h1 ^= h1 >> 16u;
  h1 *= 0xC2B2AE35u;
  h1 ^= h1 >> 13u;

  oa = muse_exl3_icdf_from_hash_lds(h0, s_icdf);
  ob = muse_exl3_icdf_from_hash_lds(h1, s_icdf);
}

// ---------------------------------------------------------------------------
// Zero-LDS `K_SUPER=8` (`128` K-col) Coalesced SIMD32 MSB-First Unpack Primitives
// ---------------------------------------------------------------------------
template <int B_BITS>
struct Exl3KSupWords {
  uint4 sc_vec;
  uint32_t pw[B_BITS];
};

template <int B_BITS, bool NT_LOAD>
__device__ __forceinline__ Exl3KSupWords<B_BITS> muse_exl3_load_ksup(
    const uint8_t* __restrict__ ksup_ptr,
    int32_t lane) noexcept {
  Exl3KSupWords<B_BITS> out;
  out.sc_vec = *reinterpret_cast<const uint4*>(ksup_ptr);
  const uint32_t* __restrict__ planes = reinterpret_cast<const uint32_t*>(ksup_ptr + 16u);
#pragma unroll
  for (int32_t p = 0; p < B_BITS; ++p) {
#if !defined(__CUDACC__)
    if constexpr (NT_LOAD) {
      out.pw[p] = __builtin_nontemporal_load(&planes[p * 32 + lane]);
    } else {
      out.pw[p] = planes[p * 32 + lane];
    }
#else
    out.pw[p] = planes[p * 32 + lane];
#endif
  }
  return out;
}

template <int S>
__device__ __forceinline__ uint32_t muse_exl3_extract_sc_h(const uint4& sc_vec) noexcept {
  if constexpr (S == 0) return sc_vec.x & 0xFFFFu;
  if constexpr (S == 1) return sc_vec.x >> 16u;
  if constexpr (S == 2) return sc_vec.y & 0xFFFFu;
  if constexpr (S == 3) return sc_vec.y >> 16u;
  if constexpr (S == 4) return sc_vec.z & 0xFFFFu;
  if constexpr (S == 5) return sc_vec.z >> 16u;
  if constexpr (S == 6) return sc_vec.w & 0xFFFFu;
  return sc_vec.w >> 16u;
}

template <int B_BITS, int S>
__device__ __forceinline__ uint32_t muse_exl3_extract_tile_msb(const uint32_t* pw) noexcept {
  constexpr uint32_t kChunkBits = static_cast<uint32_t>(4 * B_BITS);
  constexpr uint32_t kChunkMask = (kChunkBits >= 32u) ? 0xFFFFFFFFu : ((1u << (kChunkBits & 31u)) - 1u);
  constexpr uint32_t kBit0 = static_cast<uint32_t>(S) * kChunkBits;
  constexpr uint32_t kWi = kBit0 >> 5u;
  constexpr uint32_t kSh = kBit0 & 31u;
  if constexpr (kSh == 0u) {
    return pw[kWi] & kChunkMask;
  } else if constexpr (kSh + kChunkBits <= 32u) {
    return (pw[kWi] >> kSh) & kChunkMask;
  } else {
#if !defined(__CUDACC__)
    return __builtin_amdgcn_alignbit(pw[kWi + 1u], pw[kWi], kSh) & kChunkMask;
#else
    return static_cast<uint32_t>(((static_cast<uint64_t>(pw[kWi + 1u]) << 32u) | pw[kWi]) >> kSh) & kChunkMask;
#endif
  }
}

// 1-cycle VALU `v_permlanex16_b32` lane-16 swap (`lane ^ 16`) with ZERO `ds_bpermute_b32`!
__device__ __forceinline__ uint32_t muse_exl3_swap_lane16(uint32_t x) noexcept {
#if !defined(__CUDACC__)
  return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xFEDCBA98u, false, false);
#else
  return __shfl_xor_sync(0xFFFFFFFFu, x, 16, 32);
#endif
}

// 3-cycle VALU DPP `prev_msb` (`chunk_k - 1 mod 32`) with ZERO `ds_bpermute_b32` and ZERO LDS!
__device__ __forceinline__ uint32_t muse_exl3_prev_chunk_msb(
    uint32_t curr_msb,
    int32_t lhi,
    int32_t prev_hw_lane) noexcept {
#if !defined(__CUDACC__)
  (void)prev_hw_lane;
  const uint32_t sw = muse_exl3_swap_lane16(curr_msb);
  uint32_t rt;
  asm("v_mov_b32_dpp %0, %1 row_ror:1 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(rt) : "v"(sw));
  return lhi ? sw : rt;
#else
  (void)lhi;
  return __shfl_sync(0xFFFFFFFFu, curr_msb, prev_hw_lane, 32);
#endif
}

template <int B_BITS, int L_BITS>
__device__ __forceinline__ void muse_exl3_unpack_msb_trans4(
    uint32_t prev_msb,
    uint32_t curr_msb,
    int32_t rt_l_bits,
    uint32_t& t0,
    uint32_t& t1,
    uint32_t& t2,
    uint32_t& t3) noexcept {
  const uint32_t lb = (L_BITS > 0) ? static_cast<uint32_t>(L_BITS) : static_cast<uint32_t>(rt_l_bits);
  const uint32_t l_mask = (1u << lb) - 1u;
  const uint32_t s_mask = (lb > static_cast<uint32_t>(B_BITS))
      ? ((1u << (lb - static_cast<uint32_t>(B_BITS))) - 1u)
      : 0u;
  const uint32_t ps = prev_msb & s_mask;
  t0 = ((ps << B_BITS) | (curr_msb >> (3 * B_BITS))) & l_mask;
  if constexpr (L_BITS > 0 && 2 * B_BITS >= L_BITS) {
    t1 = (curr_msb >> (2 * B_BITS)) & l_mask;
  } else {
    t1 = ((ps << (2 * B_BITS)) | (curr_msb >> (2 * B_BITS))) & l_mask;
  }
  if constexpr (L_BITS > 0 && 3 * B_BITS >= L_BITS) {
    t2 = (curr_msb >> B_BITS) & l_mask;
  } else {
    t2 = ((ps << (3 * B_BITS)) | (curr_msb >> B_BITS)) & l_mask;
  }
  t3 = curr_msb & l_mask;
}

__device__ __forceinline__ uint32_t muse_exl3_scale_fp16x2(uint32_t pk, uint32_t sc_pk) noexcept {
#if !defined(__CUDACC__)
  using kps::keel::gpu_compat::fp16_vec2_t;
  const fp16_vec2_t prod =
      __builtin_bit_cast(fp16_vec2_t, pk) * __builtin_bit_cast(fp16_vec2_t, sc_pk);
  return __builtin_bit_cast(uint32_t, prod);
#else
  const float sc = dev_f16_to_f32(static_cast<uint16_t>(sc_pk));
  const uint16_t h0 = dev_f32_to_f16(dev_f16_to_f32(static_cast<uint16_t>(pk)) * sc);
  const uint16_t h1 = dev_f32_to_f16(dev_f16_to_f32(static_cast<uint16_t>(pk >> 16u)) * sc);
  return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16u);
#endif
}

template <int L_BITS>
__device__ __forceinline__ void muse_exl3_icdf_wu4_scaled(
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    float scale,
    int32_t rt_l_bits,
    const float2* __restrict__ s_icdf,
    uint32_t& wu0, uint32_t& wu1, uint32_t& wu2, uint32_t& wu3) noexcept {
  uint32_t i0, i1, i2, i3;
  if constexpr (L_BITS == 16) {
    i0 = t0; i1 = t1; i2 = t2; i3 = t3;
  } else {
    const uint32_t shift = static_cast<uint32_t>(16 - rt_l_bits);
    const uint32_t lo_mask = (shift > 0u) ? ((1u << shift) - 1u) : 0u;
    i0 = ((t0 << shift) | (t0 & lo_mask)) & 0xFFFFu;
    i1 = ((t1 << shift) | (t1 & lo_mask)) & 0xFFFFu;
    i2 = ((t2 << shift) | (t2 & lo_mask)) & 0xFFFFu;
    i3 = ((t3 << shift) | (t3 & lo_mask)) & 0xFFFFu;
  }
  float g0, g1, g2, g3, g4, g5, g6, g7;
  muse_exl3_t16_pair_unscaled_lds(i0, s_icdf, g0, g1);
  muse_exl3_t16_pair_unscaled_lds(i1, s_icdf, g2, g3);
  muse_exl3_t16_pair_unscaled_lds(i2, s_icdf, g4, g5);
  muse_exl3_t16_pair_unscaled_lds(i3, s_icdf, g6, g7);
  wu0 = static_cast<uint32_t>(dev_f32_to_f16(g0 * scale)) | (static_cast<uint32_t>(dev_f32_to_f16(g1 * scale)) << 16u);
  wu1 = static_cast<uint32_t>(dev_f32_to_f16(g2 * scale)) | (static_cast<uint32_t>(dev_f32_to_f16(g3 * scale)) << 16u);
  wu2 = static_cast<uint32_t>(dev_f32_to_f16(g4 * scale)) | (static_cast<uint32_t>(dev_f32_to_f16(g5 * scale)) << 16u);
  wu3 = static_cast<uint32_t>(dev_f32_to_f16(g6 * scale)) | (static_cast<uint32_t>(dev_f32_to_f16(g7 * scale)) << 16u);
}

__device__ __forceinline__ kps::keel::gpu_compat::fp16_vec16_t muse_exl3_u32x8_to_fp16x16(
    const uint32_t (&u)[8]) noexcept {
  kps::keel::gpu_compat::fp16_vec16_t out;
  __builtin_memcpy(&out, u, sizeof(out));
  return out;
}

__device__ __forceinline__ kps::keel::gpu_compat::fp16_vec16_t muse_exl3_pack_bvec_w32(
    uint32_t wu0, uint32_t wu1, uint32_t wu2, uint32_t wu3, int32_t lhi) noexcept {
#if defined(ANNUL_AMD_GFX12) && ANNUL_AMD_GFX12
  (void)lhi;
  const uint32_t bu[8] = {wu0, wu1, wu2, wu3, wu0, wu1, wu2, wu3};
  return muse_exl3_u32x8_to_fp16x16(bu);
#else
  const uint32_t p0 = muse_exl3_swap_lane16(wu0);
  const uint32_t p1 = muse_exl3_swap_lane16(wu1);
  const uint32_t p2 = muse_exl3_swap_lane16(wu2);
  const uint32_t p3 = muse_exl3_swap_lane16(wu3);
  const uint32_t bu[8] = {
      lhi ? p0 : wu0, lhi ? p1 : wu1, lhi ? p2 : wu2, lhi ? p3 : wu3,
      lhi ? wu0 : p0, lhi ? wu1 : p1, lhi ? wu2 : p2, lhi ? wu3 : p3,
  };
  return muse_exl3_u32x8_to_fp16x16(bu);
#endif
}

__device__ __forceinline__ float muse_exl3_dot8_f16x2(
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
    const uint4& xh) noexcept {
#if !defined(__CUDACC__)
  using kps::keel::gpu_compat::fp16_vec2_t;
  float d = 0.0f;
  d = __builtin_amdgcn_fdot2(__builtin_bit_cast(fp16_vec2_t, p0), __builtin_bit_cast(fp16_vec2_t, xh.x), d, false);
  d = __builtin_amdgcn_fdot2(__builtin_bit_cast(fp16_vec2_t, p1), __builtin_bit_cast(fp16_vec2_t, xh.y), d, false);
  d = __builtin_amdgcn_fdot2(__builtin_bit_cast(fp16_vec2_t, p2), __builtin_bit_cast(fp16_vec2_t, xh.z), d, false);
  d = __builtin_amdgcn_fdot2(__builtin_bit_cast(fp16_vec2_t, p3), __builtin_bit_cast(fp16_vec2_t, xh.w), d, false);
  return d;
#else
  float d = 0.0f;
  d = fmaf(dev_f16_to_f32(static_cast<uint16_t>(p0)), dev_f16_to_f32(static_cast<uint16_t>(xh.x)), d);
  d = fmaf(dev_f16_to_f32(static_cast<uint16_t>(p0 >> 16u)), dev_f16_to_f32(static_cast<uint16_t>(xh.x >> 16u)), d);
  d = fmaf(dev_f16_to_f32(static_cast<uint16_t>(p1)), dev_f16_to_f32(static_cast<uint16_t>(xh.y)), d);
  d = fmaf(dev_f16_to_f32(static_cast<uint16_t>(p1 >> 16u)), dev_f16_to_f32(static_cast<uint16_t>(xh.y >> 16u)), d);
  d = fmaf(dev_f16_to_f32(static_cast<uint16_t>(p2)), dev_f16_to_f32(static_cast<uint16_t>(xh.z)), d);
  d = fmaf(dev_f16_to_f32(static_cast<uint16_t>(p2 >> 16u)), dev_f16_to_f32(static_cast<uint16_t>(xh.z >> 16u)), d);
  d = fmaf(dev_f16_to_f32(static_cast<uint16_t>(p3)), dev_f16_to_f32(static_cast<uint16_t>(xh.w)), d);
  d = fmaf(dev_f16_to_f32(static_cast<uint16_t>(p3 >> 16u)), dev_f16_to_f32(static_cast<uint16_t>(xh.w >> 16u)), d);
  return d;
#endif
}

// ---------------------------------------------------------------------------
// 1. Input 128-Aligned Zero-Pad + `suh` Sign + Pure Sylvester FWHT-128 (`x -> x_rot_f32 + x_rot_f16`).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) k_muse_exl3_prep_x(
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ suh_bits,
    float* __restrict__ x_rot_f32,
    uint16_t* __restrict__ x_rot_f16,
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
  v.x = (c0 + 0 < logical_K) ? (xm[c0 + 0] * muse_exl3_sign_at(suh_bits, c0 + 0)) : 0.0f;
  v.y = (c0 + 1 < logical_K) ? (xm[c0 + 1] * muse_exl3_sign_at(suh_bits, c0 + 1)) : 0.0f;
  v.z = (c0 + 2 < logical_K) ? (xm[c0 + 2] * muse_exl3_sign_at(suh_bits, c0 + 2)) : 0.0f;
  v.w = (c0 + 3 < logical_K) ? (xm[c0 + 3] * muse_exl3_sign_at(suh_bits, c0 + 3)) : 0.0f;

  muse_exl3_fwht128_wave32(v, lane);

  if (x_rot_f32 != nullptr) {
    *reinterpret_cast<float4*>(
        x_rot_f32 + static_cast<size_t>(m) * static_cast<size_t>(K_pad) + c0) = v;
  }
  if (x_rot_f16 != nullptr) {
    const uint32_t p01 = static_cast<uint32_t>(dev_f32_to_f16(v.x)) |
                         (static_cast<uint32_t>(dev_f32_to_f16(v.y)) << 16u);
    const uint32_t p23 = static_cast<uint32_t>(dev_f32_to_f16(v.z)) |
                         (static_cast<uint32_t>(dev_f32_to_f16(v.w)) << 16u);
    *reinterpret_cast<uint2*>(
        x_rot_f16 + static_cast<size_t>(m) * static_cast<size_t>(K_pad) + c0) = make_uint2(p01, p23);
  }
}

__device__ __forceinline__ void muse_exl3_store_x_rot(
    const float4& v,
    float* __restrict__ x_rot_f32,
    uint16_t* __restrict__ x_rot_f16,
    int32_t m,
    int32_t K_pad,
    int32_t c0) noexcept {
  const size_t off = static_cast<size_t>(m) * static_cast<size_t>(K_pad) + c0;
  if (x_rot_f32 != nullptr) {
    *reinterpret_cast<float4*>(x_rot_f32 + off) = v;
  }
  if (x_rot_f16 != nullptr) {
    const uint32_t p01 = static_cast<uint32_t>(dev_f32_to_f16(v.x)) |
                         (static_cast<uint32_t>(dev_f32_to_f16(v.y)) << 16u);
    const uint32_t p23 = static_cast<uint32_t>(dev_f32_to_f16(v.z)) |
                         (static_cast<uint32_t>(dev_f32_to_f16(v.w)) << 16u);
    *reinterpret_cast<uint2*>(x_rot_f16 + off) = make_uint2(p01, p23);
  }
}

// 1B. Fused Pair Input Prep: reads x_f32 once, emits rotated buffers for (mat0, mat1).
//     Skips the 2nd FWHT-128 & write completely when x_rot_*_1 are both null (same suh_va),
//     and skips the 2nd FWHT-128 per 128-elem block whenever suh1's 128-bit mask matches suh0.
extern "C" __global__ void __launch_bounds__(256) k_muse_exl3_prep_x_pair(
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ suh0_bits,
    const uint8_t* __restrict__ suh1_bits,
    float* __restrict__ x_rot_f32_0,
    uint16_t* __restrict__ x_rot_f16_0,
    float* __restrict__ x_rot_f32_1,
    uint16_t* __restrict__ x_rot_f16_1,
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
  float4 raw;
  raw.x = (c0 + 0 < logical_K) ? xm[c0 + 0] : 0.0f;
  raw.y = (c0 + 1 < logical_K) ? xm[c0 + 1] : 0.0f;
  raw.z = (c0 + 2 < logical_K) ? xm[c0 + 2] : 0.0f;
  raw.w = (c0 + 3 < logical_K) ? xm[c0 + 3] : 0.0f;

  float4 v0;
  v0.x = (c0 + 0 < logical_K) ? (raw.x * muse_exl3_sign_at(suh0_bits, c0 + 0)) : 0.0f;
  v0.y = (c0 + 1 < logical_K) ? (raw.y * muse_exl3_sign_at(suh0_bits, c0 + 1)) : 0.0f;
  v0.z = (c0 + 2 < logical_K) ? (raw.z * muse_exl3_sign_at(suh0_bits, c0 + 2)) : 0.0f;
  v0.w = (c0 + 3 < logical_K) ? (raw.w * muse_exl3_sign_at(suh0_bits, c0 + 3)) : 0.0f;
  muse_exl3_fwht128_wave32(v0, lane);
  muse_exl3_store_x_rot(v0, x_rot_f32_0, x_rot_f16_0, m, K_pad, c0);

  if (x_rot_f32_1 == nullptr && x_rot_f16_1 == nullptr) return;
  const uint4 s0 = *reinterpret_cast<const uint4*>(suh0_bits + (blk << 4));
  const uint4 s1 = *reinterpret_cast<const uint4*>(suh1_bits + (blk << 4));
  const bool same_blk = (s0.x == s1.x) && (s0.y == s1.y) && (s0.z == s1.z) && (s0.w == s1.w);
  if (same_blk) {
    muse_exl3_store_x_rot(v0, x_rot_f32_1, x_rot_f16_1, m, K_pad, c0);
    return;
  }
  float4 v1;
  v1.x = (c0 + 0 < logical_K) ? (raw.x * muse_exl3_sign_at(suh1_bits, c0 + 0)) : 0.0f;
  v1.y = (c0 + 1 < logical_K) ? (raw.y * muse_exl3_sign_at(suh1_bits, c0 + 1)) : 0.0f;
  v1.z = (c0 + 2 < logical_K) ? (raw.z * muse_exl3_sign_at(suh1_bits, c0 + 2)) : 0.0f;
  v1.w = (c0 + 3 < logical_K) ? (raw.w * muse_exl3_sign_at(suh1_bits, c0 + 3)) : 0.0f;
  muse_exl3_fwht128_wave32(v1, lane);
  muse_exl3_store_x_rot(v1, x_rot_f32_1, x_rot_f16_1, m, K_pad, c0);
}

// 1C. Fused SwiGLU + FFN Down Zero-Pad + `suh` Sign + FWHT-128.
//     Writes `out_sw_f32` only when a downstream LoRA needs the unrotated FP32 SwiGLU output.
extern "C" __global__ void __launch_bounds__(256) k_muse_exl3_swiglu_prep_x(
    const float* __restrict__ gu,
    const uint8_t* __restrict__ suh_bits,
    float* __restrict__ out_sw_f32,
    float* __restrict__ x_rot_f32,
    uint16_t* __restrict__ x_rot_f16,
    int32_t M,
    int32_t logical_H,
    int32_t H_pad) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t blk = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || (blk << 7) >= H_pad) return;

  const int32_t c0 = (blk << 7) + (lane << 2);
  const float* row = gu + static_cast<size_t>(m) * static_cast<size_t>(2 * logical_H);
  float4 sw = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (c0 + 3 < logical_H) {
    const float4 g = *reinterpret_cast<const float4*>(row + c0);
    const float4 u = *reinterpret_cast<const float4*>(row + logical_H + c0);
    sw.x = muse_silu(g.x) * u.x;
    sw.y = muse_silu(g.y) * u.y;
    sw.z = muse_silu(g.z) * u.z;
    sw.w = muse_silu(g.w) * u.w;
    if (out_sw_f32 != nullptr) {
      *reinterpret_cast<float4*>(
          out_sw_f32 + static_cast<size_t>(m) * static_cast<size_t>(logical_H) + c0) = sw;
    }
  } else {
    float* sw_row = out_sw_f32 ? (out_sw_f32 + static_cast<size_t>(m) * static_cast<size_t>(logical_H)) : nullptr;
    if (c0 + 0 < logical_H) { sw.x = muse_silu(row[c0 + 0]) * row[logical_H + c0 + 0]; if (sw_row) sw_row[c0 + 0] = sw.x; }
    if (c0 + 1 < logical_H) { sw.y = muse_silu(row[c0 + 1]) * row[logical_H + c0 + 1]; if (sw_row) sw_row[c0 + 1] = sw.y; }
    if (c0 + 2 < logical_H) { sw.z = muse_silu(row[c0 + 2]) * row[logical_H + c0 + 2]; if (sw_row) sw_row[c0 + 2] = sw.z; }
    if (c0 + 3 < logical_H) { sw.w = muse_silu(row[c0 + 3]) * row[logical_H + c0 + 3]; if (sw_row) sw_row[c0 + 3] = sw.w; }
  }

  float4 v;
  v.x = (c0 + 0 < logical_H) ? (sw.x * muse_exl3_sign_at(suh_bits, c0 + 0)) : 0.0f;
  v.y = (c0 + 1 < logical_H) ? (sw.y * muse_exl3_sign_at(suh_bits, c0 + 1)) : 0.0f;
  v.z = (c0 + 2 < logical_H) ? (sw.z * muse_exl3_sign_at(suh_bits, c0 + 2)) : 0.0f;
  v.w = (c0 + 3 < logical_H) ? (sw.w * muse_exl3_sign_at(suh_bits, c0 + 3)) : 0.0f;

  muse_exl3_fwht128_wave32(v, lane);
  muse_exl3_store_x_rot(v, x_rot_f32, x_rot_f16, m, H_pad, c0);
}

// ---------------------------------------------------------------------------
// 2. Zero-`sTile` `K_SUPER=8` Persistent 2-Tile-Row (`32` Rows) Wave32 Split-K GEMV (`M == 1`).
//    `17.4 KiB` LDS -> `3 WGs/CU = 24 active waves/CU = 960 waves` across 40 CUs!
// ---------------------------------------------------------------------------
template <int B_BITS, int S>
__device__ __forceinline__ void muse_exl3_gemv_tile_l12(
    const Exl3KSupWords<B_BITS>& kw,
    const uint32_t* __restrict__ s_cb12,
    const uint4& xh,
    int32_t lhi,
    int32_t prev_hw_lane,
    float& acc) noexcept {
  const uint32_t sc_h = muse_exl3_extract_sc_h<S>(kw.sc_vec);
  if ((sc_h & 0x7FFFu) == 0u) return;
  const uint32_t curr_msb = muse_exl3_extract_tile_msb<B_BITS, S>(kw.pw);
  const uint32_t prev_msb = muse_exl3_prev_chunk_msb(curr_msb, lhi, prev_hw_lane);
  uint32_t t0, t1, t2, t3;
  muse_exl3_unpack_msb_trans4<B_BITS, 12>(prev_msb, curr_msb, 12, t0, t1, t2, t3);
  const float d = muse_exl3_dot8_f16x2(s_cb12[t0], s_cb12[t1], s_cb12[t2], s_cb12[t3], xh);
  acc = fmaf(d, dev_f16_to_f32(static_cast<uint16_t>(sc_h)), acc);
}

template <int B_BITS>
__device__ __forceinline__ void muse_exl3_gemv_m1_2row_ksup_l12(
    const uint8_t* __restrict__ row_ks0,
    const uint8_t* __restrict__ row_ks1,
    const uint32_t* __restrict__ s_cb12,
    const uint16_t* __restrict__ x_rot_f16,
    int32_t n_ksup,
    int32_t wave,
    int32_t lane,
    int32_t lhi,
    int32_t prev_hw_lane,
    int32_t half_col,
    float& acc0,
    float& acc1) noexcept {
  constexpr size_t kSupBytes = static_cast<size_t>(16 + 128 * B_BITS);
  acc0 = 0.0f;
  acc1 = 0.0f;
  if (wave >= n_ksup) return;

  Exl3KSupWords<B_BITS> kw0 =
      muse_exl3_load_ksup<B_BITS, true>(row_ks0 + static_cast<size_t>(wave) * kSupBytes, lane);
  Exl3KSupWords<B_BITS> kw1{};
  if (row_ks1 != nullptr) {
    kw1 = muse_exl3_load_ksup<B_BITS, true>(row_ks1 + static_cast<size_t>(wave) * kSupBytes, lane);
  }

#pragma unroll 1
  for (int32_t ks = wave; ks < n_ksup; ks += 8) {
    const Exl3KSupWords<B_BITS> cur0 = kw0;
    const Exl3KSupWords<B_BITS> cur1 = kw1;
    if (ks + 8 < n_ksup) {
      kw0 = muse_exl3_load_ksup<B_BITS, true>(row_ks0 + static_cast<size_t>(ks + 8) * kSupBytes, lane);
      if (row_ks1 != nullptr) {
        kw1 = muse_exl3_load_ksup<B_BITS, true>(row_ks1 + static_cast<size_t>(ks + 8) * kSupBytes, lane);
      }
    }
    const uint16_t* x_base = x_rot_f16 + (ks << 7) + half_col;
    const uint4 x0 = *reinterpret_cast<const uint4*>(x_base + 0 * 16);
    const uint4 x1 = *reinterpret_cast<const uint4*>(x_base + 1 * 16);
    const uint4 x2 = *reinterpret_cast<const uint4*>(x_base + 2 * 16);
    const uint4 x3 = *reinterpret_cast<const uint4*>(x_base + 3 * 16);
    const uint4 x4 = *reinterpret_cast<const uint4*>(x_base + 4 * 16);
    const uint4 x5 = *reinterpret_cast<const uint4*>(x_base + 5 * 16);
    const uint4 x6 = *reinterpret_cast<const uint4*>(x_base + 6 * 16);
    const uint4 x7 = *reinterpret_cast<const uint4*>(x_base + 7 * 16);

    muse_exl3_gemv_tile_l12<B_BITS, 0>(cur0, s_cb12, x0, lhi, prev_hw_lane, acc0);
    muse_exl3_gemv_tile_l12<B_BITS, 1>(cur0, s_cb12, x1, lhi, prev_hw_lane, acc0);
    muse_exl3_gemv_tile_l12<B_BITS, 2>(cur0, s_cb12, x2, lhi, prev_hw_lane, acc0);
    muse_exl3_gemv_tile_l12<B_BITS, 3>(cur0, s_cb12, x3, lhi, prev_hw_lane, acc0);
    muse_exl3_gemv_tile_l12<B_BITS, 4>(cur0, s_cb12, x4, lhi, prev_hw_lane, acc0);
    muse_exl3_gemv_tile_l12<B_BITS, 5>(cur0, s_cb12, x5, lhi, prev_hw_lane, acc0);
    muse_exl3_gemv_tile_l12<B_BITS, 6>(cur0, s_cb12, x6, lhi, prev_hw_lane, acc0);
    muse_exl3_gemv_tile_l12<B_BITS, 7>(cur0, s_cb12, x7, lhi, prev_hw_lane, acc0);

    if (row_ks1 != nullptr) {
      muse_exl3_gemv_tile_l12<B_BITS, 0>(cur1, s_cb12, x0, lhi, prev_hw_lane, acc1);
      muse_exl3_gemv_tile_l12<B_BITS, 1>(cur1, s_cb12, x1, lhi, prev_hw_lane, acc1);
      muse_exl3_gemv_tile_l12<B_BITS, 2>(cur1, s_cb12, x2, lhi, prev_hw_lane, acc1);
      muse_exl3_gemv_tile_l12<B_BITS, 3>(cur1, s_cb12, x3, lhi, prev_hw_lane, acc1);
      muse_exl3_gemv_tile_l12<B_BITS, 4>(cur1, s_cb12, x4, lhi, prev_hw_lane, acc1);
      muse_exl3_gemv_tile_l12<B_BITS, 5>(cur1, s_cb12, x5, lhi, prev_hw_lane, acc1);
      muse_exl3_gemv_tile_l12<B_BITS, 6>(cur1, s_cb12, x6, lhi, prev_hw_lane, acc1);
      muse_exl3_gemv_tile_l12<B_BITS, 7>(cur1, s_cb12, x7, lhi, prev_hw_lane, acc1);
    }
  }
}

template <int B_BITS, int L_BITS, int S>
__device__ __forceinline__ void muse_exl3_gemv_tile_icdf(
    const Exl3KSupWords<B_BITS>& kw,
    const float2* __restrict__ s_icdf,
    const float* __restrict__ x_tile,
    int32_t lhi,
    int32_t prev_hw_lane,
    int32_t rt_l_bits,
    uint32_t shift,
    uint32_t lo_mask,
    float& acc) noexcept {
  const uint32_t sc_h = muse_exl3_extract_sc_h<S>(kw.sc_vec);
  if ((sc_h & 0x7FFFu) == 0u) return;
  const uint32_t curr_msb = muse_exl3_extract_tile_msb<B_BITS, S>(kw.pw);
  const uint32_t prev_msb = muse_exl3_prev_chunk_msb(curr_msb, lhi, prev_hw_lane);
  uint32_t t0, t1, t2, t3;
  muse_exl3_unpack_msb_trans4<B_BITS, L_BITS>(prev_msb, curr_msb, rt_l_bits, t0, t1, t2, t3);
  const float4 xa = *reinterpret_cast<const float4*>(x_tile);
  const float4 xb = *reinterpret_cast<const float4*>(x_tile + 4);
  float g0, g1, g2, g3, g4, g5, g6, g7;
  if constexpr (L_BITS == 16) {
    muse_exl3_t16_pair_unscaled_lds(t0, s_icdf, g0, g1);
    muse_exl3_t16_pair_unscaled_lds(t1, s_icdf, g2, g3);
    muse_exl3_t16_pair_unscaled_lds(t2, s_icdf, g4, g5);
    muse_exl3_t16_pair_unscaled_lds(t3, s_icdf, g6, g7);
  } else {
    muse_exl3_t16_pair_unscaled_lds(((t0 << shift) | (t0 & lo_mask)) & 0xFFFFu, s_icdf, g0, g1);
    muse_exl3_t16_pair_unscaled_lds(((t1 << shift) | (t1 & lo_mask)) & 0xFFFFu, s_icdf, g2, g3);
    muse_exl3_t16_pair_unscaled_lds(((t2 << shift) | (t2 & lo_mask)) & 0xFFFFu, s_icdf, g4, g5);
    muse_exl3_t16_pair_unscaled_lds(((t3 << shift) | (t3 & lo_mask)) & 0xFFFFu, s_icdf, g6, g7);
  }
  float d = 0.0f;
  d = fmaf(g0, xa.x, d); d = fmaf(g1, xa.y, d); d = fmaf(g2, xa.z, d); d = fmaf(g3, xa.w, d);
  d = fmaf(g4, xb.x, d); d = fmaf(g5, xb.y, d); d = fmaf(g6, xb.z, d); d = fmaf(g7, xb.w, d);
  acc = fmaf(d, dev_f16_to_f32(static_cast<uint16_t>(sc_h)), acc);
}

template <int B_BITS, int L_BITS>
__device__ __forceinline__ void muse_exl3_gemv_m1_2row_ksup_icdf(
    const uint8_t* __restrict__ row_ks0,
    const uint8_t* __restrict__ row_ks1,
    const float2* __restrict__ s_icdf,
    const float* __restrict__ x_rot_f32,
    int32_t n_ksup,
    int32_t wave,
    int32_t lane,
    int32_t lhi,
    int32_t prev_hw_lane,
    int32_t half_col,
    int32_t rt_l_bits,
    float& acc0,
    float& acc1) noexcept {
  constexpr size_t kSupBytes = static_cast<size_t>(16 + 128 * B_BITS);
  const uint32_t shift = static_cast<uint32_t>(16 - ((L_BITS > 0) ? L_BITS : rt_l_bits));
  const uint32_t lo_mask = (shift > 0u) ? ((1u << shift) - 1u) : 0u;
  acc0 = 0.0f;
  acc1 = 0.0f;
  if (wave >= n_ksup) return;

  Exl3KSupWords<B_BITS> kw0 =
      muse_exl3_load_ksup<B_BITS, true>(row_ks0 + static_cast<size_t>(wave) * kSupBytes, lane);
  Exl3KSupWords<B_BITS> kw1{};
  if (row_ks1 != nullptr) {
    kw1 = muse_exl3_load_ksup<B_BITS, true>(row_ks1 + static_cast<size_t>(wave) * kSupBytes, lane);
  }

#pragma unroll 1
  for (int32_t ks = wave; ks < n_ksup; ks += 8) {
    const Exl3KSupWords<B_BITS> cur0 = kw0;
    const Exl3KSupWords<B_BITS> cur1 = kw1;
    if (ks + 8 < n_ksup) {
      kw0 = muse_exl3_load_ksup<B_BITS, true>(row_ks0 + static_cast<size_t>(ks + 8) * kSupBytes, lane);
      if (row_ks1 != nullptr) {
        kw1 = muse_exl3_load_ksup<B_BITS, true>(row_ks1 + static_cast<size_t>(ks + 8) * kSupBytes, lane);
      }
    }
    const float* x_base = x_rot_f32 + (ks << 7) + half_col;
    muse_exl3_gemv_tile_icdf<B_BITS, L_BITS, 0>(cur0, s_icdf, x_base + 0 * 16, lhi, prev_hw_lane, rt_l_bits, shift, lo_mask, acc0);
    muse_exl3_gemv_tile_icdf<B_BITS, L_BITS, 1>(cur0, s_icdf, x_base + 1 * 16, lhi, prev_hw_lane, rt_l_bits, shift, lo_mask, acc0);
    muse_exl3_gemv_tile_icdf<B_BITS, L_BITS, 2>(cur0, s_icdf, x_base + 2 * 16, lhi, prev_hw_lane, rt_l_bits, shift, lo_mask, acc0);
    muse_exl3_gemv_tile_icdf<B_BITS, L_BITS, 3>(cur0, s_icdf, x_base + 3 * 16, lhi, prev_hw_lane, rt_l_bits, shift, lo_mask, acc0);
    muse_exl3_gemv_tile_icdf<B_BITS, L_BITS, 4>(cur0, s_icdf, x_base + 4 * 16, lhi, prev_hw_lane, rt_l_bits, shift, lo_mask, acc0);
    muse_exl3_gemv_tile_icdf<B_BITS, L_BITS, 5>(cur0, s_icdf, x_base + 5 * 16, lhi, prev_hw_lane, rt_l_bits, shift, lo_mask, acc0);
    muse_exl3_gemv_tile_icdf<B_BITS, L_BITS, 6>(cur0, s_icdf, x_base + 6 * 16, lhi, prev_hw_lane, rt_l_bits, shift, lo_mask, acc0);
    muse_exl3_gemv_tile_icdf<B_BITS, L_BITS, 7>(cur0, s_icdf, x_base + 7 * 16, lhi, prev_hw_lane, rt_l_bits, shift, lo_mask, acc0);

    if (row_ks1 != nullptr) {
      muse_exl3_gemv_tile_icdf<B_BITS, L_BITS, 0>(cur1, s_icdf, x_base + 0 * 16, lhi, prev_hw_lane, rt_l_bits, shift, lo_mask, acc1);
      muse_exl3_gemv_tile_icdf<B_BITS, L_BITS, 1>(cur1, s_icdf, x_base + 1 * 16, lhi, prev_hw_lane, rt_l_bits, shift, lo_mask, acc1);
      muse_exl3_gemv_tile_icdf<B_BITS, L_BITS, 2>(cur1, s_icdf, x_base + 2 * 16, lhi, prev_hw_lane, rt_l_bits, shift, lo_mask, acc1);
      muse_exl3_gemv_tile_icdf<B_BITS, L_BITS, 3>(cur1, s_icdf, x_base + 3 * 16, lhi, prev_hw_lane, rt_l_bits, shift, lo_mask, acc1);
      muse_exl3_gemv_tile_icdf<B_BITS, L_BITS, 4>(cur1, s_icdf, x_base + 4 * 16, lhi, prev_hw_lane, rt_l_bits, shift, lo_mask, acc1);
      muse_exl3_gemv_tile_icdf<B_BITS, L_BITS, 5>(cur1, s_icdf, x_base + 5 * 16, lhi, prev_hw_lane, rt_l_bits, shift, lo_mask, acc1);
      muse_exl3_gemv_tile_icdf<B_BITS, L_BITS, 6>(cur1, s_icdf, x_base + 6 * 16, lhi, prev_hw_lane, rt_l_bits, shift, lo_mask, acc1);
      muse_exl3_gemv_tile_icdf<B_BITS, L_BITS, 7>(cur1, s_icdf, x_base + 7 * 16, lhi, prev_hw_lane, rt_l_bits, shift, lo_mask, acc1);
    }
  }
}

template <int FIXED_B>
__device__ __forceinline__ void muse_exl3_gemv_m1_l12_entry(
    const uint8_t* __restrict__ tiles,
    const float2* __restrict__ cb_f32x2,
    const uint16_t* __restrict__ x_rot_f16,
    float* __restrict__ y_rot_f32,
    int32_t N_pad,
    int32_t K_pad,
    int32_t b_bits) {
  const int32_t tiles_r = N_pad >> 4;
  const int32_t num_wg_x = (tiles_r + 1) >> 1;
  if (static_cast<int32_t>(blockIdx.x) >= num_wg_x) return;

  __shared__ uint32_t s_cb12[4096];
  __shared__ float s_part[8][32];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint4* __restrict__ src4 =
      reinterpret_cast<const uint4*>(cb_f32x2 + muse_exl3::kExl3Cb12Fp16x2OffsetF2);
  uint4* dst4 = reinterpret_cast<uint4*>(s_cb12);
  for (int32_t i = tid; i < 1024; i += 256) dst4[i] = src4[i];
  __syncthreads();

  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t half_col = lhi << 3;
  const int32_t n_ksup = K_pad >> 7;
  const int32_t eb = (FIXED_B > 0) ? FIXED_B : b_bits;
  const size_t row_ks_stride = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * eb);

  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr0 = wg_x << 1;
    const int32_t tr1 = tr0 + 1;
    const uint8_t* row_ks0 = tiles + static_cast<size_t>(tr0) * row_ks_stride;
    const uint8_t* row_ks1 = (tr1 < tiles_r) ? (row_ks0 + row_ks_stride) : nullptr;

    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (FIXED_B > 0) {
      muse_exl3_gemv_m1_2row_ksup_l12<FIXED_B>(row_ks0, row_ks1, s_cb12, x_rot_f16, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1);
    } else {
      switch (b_bits) {
        case 4: muse_exl3_gemv_m1_2row_ksup_l12<4>(row_ks0, row_ks1, s_cb12, x_rot_f16, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
        case 5: muse_exl3_gemv_m1_2row_ksup_l12<5>(row_ks0, row_ks1, s_cb12, x_rot_f16, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
        case 6: muse_exl3_gemv_m1_2row_ksup_l12<6>(row_ks0, row_ks1, s_cb12, x_rot_f16, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
        case 7: muse_exl3_gemv_m1_2row_ksup_l12<7>(row_ks0, row_ks1, s_cb12, x_rot_f16, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
        default: muse_exl3_gemv_m1_2row_ksup_l12<8>(row_ks0, row_ks1, s_cb12, x_rot_f16, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
      }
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
    if (tid < 32 && ((tr0 << 4) + tid) < N_pad) {
      y_rot_f32[(tr0 << 4) + tid] =
          s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] +
          s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid];
    }
    if (wg_x + static_cast<int32_t>(gridDim.x) < num_wg_x) {
      __syncthreads();
    }
  }
}

#define ANNUL_DEFINE_EXL3_GEMV_M1_L12(NAME, BVAL) \
  extern "C" __global__ void __launch_bounds__(256, 3) NAME( \
      const uint8_t* __restrict__ tiles, \
      const float2* __restrict__ cb_f32x2, \
      const uint16_t* __restrict__ x_rot_f16, \
      float* __restrict__ y_rot_f32, \
      int32_t N_pad, int32_t K_pad, int32_t b_bits, int32_t /*l_bits*/) { \
    muse_exl3_gemv_m1_l12_entry<BVAL>(tiles, cb_f32x2, x_rot_f16, y_rot_f32, N_pad, K_pad, b_bits); \
  }

ANNUL_DEFINE_EXL3_GEMV_M1_L12(k_muse_exl3_b4_gemv_m1_l12, 4)
ANNUL_DEFINE_EXL3_GEMV_M1_L12(k_muse_exl3_b5_gemv_m1_l12, 5)
ANNUL_DEFINE_EXL3_GEMV_M1_L12(k_muse_exl3_b6_gemv_m1_l12, 6)
ANNUL_DEFINE_EXL3_GEMV_M1_L12(k_muse_exl3_b7_gemv_m1_l12, 7)
ANNUL_DEFINE_EXL3_GEMV_M1_L12(k_muse_exl3_gemv_m1_l12, 0)

#undef ANNUL_DEFINE_EXL3_GEMV_M1_L12

extern "C" __global__ void __launch_bounds__(256, 3) k_muse_exl3_gemv_m1(
    const uint8_t* __restrict__ tiles,
    const float2* __restrict__ cb_f32x2,
    const float* __restrict__ x_rot_f32,
    float* __restrict__ y_rot_f32,
    int32_t N_pad,
    int32_t K_pad,
    int32_t b_bits,
    int32_t l_bits) {
  const int32_t tiles_r = N_pad >> 4;
  const int32_t num_wg_x = (tiles_r + 1) >> 1;
  if (static_cast<int32_t>(blockIdx.x) >= num_wg_x) return;

  __shared__ float2 s_icdf[1600];
  __shared__ float s_part[8][32];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float2* __restrict__ src2 = cb_f32x2 + muse_exl3::kExl3IcdfLutOffsetF2;
  for (int32_t i = tid; i < static_cast<int32_t>(muse_exl3::kExl3IcdfLutBins); i += 256) {
    s_icdf[i] = src2[i];
  }
  __syncthreads();

  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t half_col = lhi << 3;
  const int32_t n_ksup = K_pad >> 7;
  const size_t row_ks_stride = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * b_bits);

  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr0 = wg_x << 1;
    const int32_t tr1 = tr0 + 1;
    const uint8_t* row_ks0 = tiles + static_cast<size_t>(tr0) * row_ks_stride;
    const uint8_t* row_ks1 = (tr1 < tiles_r) ? (row_ks0 + row_ks_stride) : nullptr;

    float acc0 = 0.0f, acc1 = 0.0f;
    if (l_bits == 16) {
      switch (b_bits) {
        case 4: muse_exl3_gemv_m1_2row_ksup_icdf<4, 16>(row_ks0, row_ks1, s_icdf, x_rot_f32, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, 16, acc0, acc1); break;
        case 5: muse_exl3_gemv_m1_2row_ksup_icdf<5, 16>(row_ks0, row_ks1, s_icdf, x_rot_f32, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, 16, acc0, acc1); break;
        case 6: muse_exl3_gemv_m1_2row_ksup_icdf<6, 16>(row_ks0, row_ks1, s_icdf, x_rot_f32, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, 16, acc0, acc1); break;
        case 7: muse_exl3_gemv_m1_2row_ksup_icdf<7, 16>(row_ks0, row_ks1, s_icdf, x_rot_f32, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, 16, acc0, acc1); break;
        default: muse_exl3_gemv_m1_2row_ksup_icdf<8, 16>(row_ks0, row_ks1, s_icdf, x_rot_f32, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, 16, acc0, acc1); break;
      }
    } else {
      switch (b_bits) {
        case 4: muse_exl3_gemv_m1_2row_ksup_icdf<4, 0>(row_ks0, row_ks1, s_icdf, x_rot_f32, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, l_bits, acc0, acc1); break;
        case 5: muse_exl3_gemv_m1_2row_ksup_icdf<5, 0>(row_ks0, row_ks1, s_icdf, x_rot_f32, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, l_bits, acc0, acc1); break;
        case 6: muse_exl3_gemv_m1_2row_ksup_icdf<6, 0>(row_ks0, row_ks1, s_icdf, x_rot_f32, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, l_bits, acc0, acc1); break;
        case 7: muse_exl3_gemv_m1_2row_ksup_icdf<7, 0>(row_ks0, row_ks1, s_icdf, x_rot_f32, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, l_bits, acc0, acc1); break;
        default: muse_exl3_gemv_m1_2row_ksup_icdf<8, 0>(row_ks0, row_ks1, s_icdf, x_rot_f32, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, l_bits, acc0, acc1); break;
      }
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
    if (tid < 32 && ((tr0 << 4) + tid) < N_pad) {
      y_rot_f32[(tr0 << 4) + tid] =
          s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] +
          s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid];
    }
    if (wg_x + static_cast<int32_t>(gridDim.x) < num_wg_x) {
      __syncthreads();
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Zero-`sTile` `64N x 16M` `K_SUPER=8` (`128` K-col/barrier) Hardware FP16 WMMA (`2 <= M <= 16`).
//    - `20.0 KiB` LDS -> `3 WGs/CU = 12 waves/CU`, ZERO Split-K `sRed` epilogue, ZERO post-WMMA `v_fmac`!
// ---------------------------------------------------------------------------
template <int B_BITS, int L_BITS, int S>
__device__ __forceinline__ void muse_exl3_wmma16_tile(
    const Exl3KSupWords<B_BITS>& kw,
    const uint32_t* __restrict__ s_cb12,
    const float2* __restrict__ s_icdf,
    const uint4 (*sX)[16],
    int32_t rt_l_bits,
    int32_t l16,
    int32_t lhi,
    int32_t prev_hw_lane,
    kps::keel::gpu_compat::f32_vec8_t& acc0) noexcept {
  using kps::keel::gpu_compat::fp16_vec16_t;
  const uint32_t sc_h = muse_exl3_extract_sc_h<S>(kw.sc_vec);
  if ((sc_h & 0x7FFFu) == 0u) return;
  const uint32_t curr_msb = muse_exl3_extract_tile_msb<B_BITS, S>(kw.pw);
  const uint32_t prev_msb = muse_exl3_prev_chunk_msb(curr_msb, lhi, prev_hw_lane);
  uint32_t t0, t1, t2, t3;
  muse_exl3_unpack_msb_trans4<B_BITS, L_BITS>(prev_msb, curr_msb, rt_l_bits, t0, t1, t2, t3);

  uint32_t wu0, wu1, wu2, wu3;
  if constexpr (L_BITS == 12) {
    const uint32_t sc_pk = sc_h | (sc_h << 16u);
    wu0 = muse_exl3_scale_fp16x2(s_cb12[t0], sc_pk);
    wu1 = muse_exl3_scale_fp16x2(s_cb12[t1], sc_pk);
    wu2 = muse_exl3_scale_fp16x2(s_cb12[t2], sc_pk);
    wu3 = muse_exl3_scale_fp16x2(s_cb12[t3], sc_pk);
  } else {
    muse_exl3_icdf_wu4_scaled<L_BITS>(
        t0, t1, t2, t3, dev_f16_to_f32(static_cast<uint16_t>(sc_h)), rt_l_bits, s_icdf, wu0, wu1, wu2, wu3);
  }
  const fp16_vec16_t b_vec = muse_exl3_pack_bvec_w32(wu0, wu1, wu2, wu3, lhi);
  const int32_t swz = l16 & 7;
  const uint4 u0 = sX[l16][(S * 2) ^ swz];
  const uint4 u1 = sX[l16][(S * 2 + 1) ^ swz];
  const uint32_t au[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
  acc0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(muse_exl3_u32x8_to_fp16x16(au), b_vec, acc0);
}

template <int B_BITS, int L_BITS>
__device__ __forceinline__ void muse_exl3_wmma16_ksup_body(
    const uint8_t* __restrict__ row_ks,
    const uint32_t* __restrict__ s_cb12,
    const float2* __restrict__ s_icdf,
    const uint16_t* __restrict__ x_rot_f16,
    uint4 (*sX)[16],
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t rt_l_bits,
    int32_t tid,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    int32_t prev_hw_lane,
    kps::keel::gpu_compat::f32_vec8_t& acc0) noexcept {
  constexpr size_t kSupBytes = static_cast<size_t>(16 + 128 * B_BITS);
  const int32_t c_u4 = tid & 15;
  const int32_t mr0 = tid >> 4;
  const int32_t mr1 = mr0 + 8;

  Exl3KSupWords<B_BITS> kw{};
  if (row_ks != nullptr && n_ksup > 0) {
    kw = muse_exl3_load_ksup<B_BITS, true>(row_ks, lane);
  }

#pragma unroll 1
  for (int32_t ks = 0; ks < n_ksup; ++ks) {
    const int32_t gk = (ks << 7) + (c_u4 << 3);
    sX[mr0][c_u4 ^ (mr0 & 7)] = (mr0 < m_rem)
        ? *reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(m_base + mr0) * static_cast<size_t>(K_pad) + gk)
        : make_uint4(0u, 0u, 0u, 0u);
    sX[mr1][c_u4 ^ (mr1 & 7)] = (mr1 < m_rem)
        ? *reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(m_base + mr1) * static_cast<size_t>(K_pad) + gk)
        : make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    const Exl3KSupWords<B_BITS> cur = kw;
    if (row_ks != nullptr && ks + 1 < n_ksup) {
      kw = muse_exl3_load_ksup<B_BITS, true>(row_ks + static_cast<size_t>(ks + 1) * kSupBytes, lane);
    }

    if (row_ks != nullptr) {
      muse_exl3_wmma16_tile<B_BITS, L_BITS, 0>(cur, s_cb12, s_icdf, sX, rt_l_bits, l16, lhi, prev_hw_lane, acc0);
      muse_exl3_wmma16_tile<B_BITS, L_BITS, 1>(cur, s_cb12, s_icdf, sX, rt_l_bits, l16, lhi, prev_hw_lane, acc0);
      muse_exl3_wmma16_tile<B_BITS, L_BITS, 2>(cur, s_cb12, s_icdf, sX, rt_l_bits, l16, lhi, prev_hw_lane, acc0);
      muse_exl3_wmma16_tile<B_BITS, L_BITS, 3>(cur, s_cb12, s_icdf, sX, rt_l_bits, l16, lhi, prev_hw_lane, acc0);
      muse_exl3_wmma16_tile<B_BITS, L_BITS, 4>(cur, s_cb12, s_icdf, sX, rt_l_bits, l16, lhi, prev_hw_lane, acc0);
      muse_exl3_wmma16_tile<B_BITS, L_BITS, 5>(cur, s_cb12, s_icdf, sX, rt_l_bits, l16, lhi, prev_hw_lane, acc0);
      muse_exl3_wmma16_tile<B_BITS, L_BITS, 6>(cur, s_cb12, s_icdf, sX, rt_l_bits, l16, lhi, prev_hw_lane, acc0);
      muse_exl3_wmma16_tile<B_BITS, L_BITS, 7>(cur, s_cb12, s_icdf, sX, rt_l_bits, l16, lhi, prev_hw_lane, acc0);
    }
    __syncthreads();
  }
}

template <int FIXED_B>
__device__ __forceinline__ void muse_exl3_wmma16_l12_entry(
    const uint8_t* __restrict__ tiles,
    const float2* __restrict__ cb_f32x2,
    const uint16_t* __restrict__ x_rot_f16,
    float* __restrict__ y_rot_f32,
    int32_t M,
    int32_t N_pad,
    int32_t K_pad,
    int32_t b_bits) {
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 16;
  const int32_t tiles_r = N_pad >> 4;
  const int32_t num_wg_x = (tiles_r + 3) >> 2;
  if (static_cast<int32_t>(blockIdx.x) >= num_wg_x || m_base >= M) return;

  __shared__ uint32_t s_cb12[4096];
  __shared__ uint4 sX[16][16];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint4* __restrict__ src4 =
      reinterpret_cast<const uint4*>(cb_f32x2 + muse_exl3::kExl3Cb12Fp16x2OffsetF2);
  uint4* dst4 = reinterpret_cast<uint4*>(s_cb12);
  for (int32_t i = tid; i < 1024; i += 128) dst4[i] = src4[i];

  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t m_rem = min(16, M - m_base);
  const int32_t n_ksup = K_pad >> 7;
  const int32_t eb = (FIXED_B > 0) ? FIXED_B : b_bits;
  const size_t row_ks_stride = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * eb);

  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr = (wg_x << 2) + wave;
    const uint8_t* row_ks =
        (tr < tiles_r) ? (tiles + static_cast<size_t>(tr) * row_ks_stride) : nullptr;

    kps::keel::gpu_compat::f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if constexpr (FIXED_B > 0) {
      muse_exl3_wmma16_ksup_body<FIXED_B, 12>(row_ks, s_cb12, nullptr, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, 12, tid, lane, l16, lhi, prev_hw_lane, acc0);
    } else {
      switch (b_bits) {
        case 4: muse_exl3_wmma16_ksup_body<4, 12>(row_ks, s_cb12, nullptr, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, 12, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
        case 5: muse_exl3_wmma16_ksup_body<5, 12>(row_ks, s_cb12, nullptr, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, 12, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
        case 6: muse_exl3_wmma16_ksup_body<6, 12>(row_ks, s_cb12, nullptr, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, 12, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
        case 7: muse_exl3_wmma16_ksup_body<7, 12>(row_ks, s_cb12, nullptr, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, 12, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
        default: muse_exl3_wmma16_ksup_body<8, 12>(row_ks, s_cb12, nullptr, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, 12, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
      }
    }

    if (row_ks != nullptr) {
      const int32_t out_n = (tr << 4) + l16;
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t gm = m_base + kps::keel::gpu_compat::wmma_row_off(lhi, k);
        if (gm < M) {
          y_rot_f32[static_cast<size_t>(gm) * static_cast<size_t>(N_pad) + out_n] = acc0[k];
        }
      }
    }
  }
}

#define ANNUL_DEFINE_EXL3_WMMA16_L12(NAME, BVAL) \
  extern "C" __global__ void __launch_bounds__(128, 3) NAME( \
      const uint8_t* __restrict__ tiles, \
      const float2* __restrict__ cb_f32x2, \
      const uint16_t* __restrict__ x_rot_f16, \
      float* __restrict__ y_rot_f32, \
      int32_t M, int32_t N_pad, int32_t K_pad, int32_t b_bits, int32_t /*l_bits*/) { \
    muse_exl3_wmma16_l12_entry<BVAL>(tiles, cb_f32x2, x_rot_f16, y_rot_f32, M, N_pad, K_pad, b_bits); \
  }

ANNUL_DEFINE_EXL3_WMMA16_L12(k_muse_exl3_b4_wmma16_l12, 4)
ANNUL_DEFINE_EXL3_WMMA16_L12(k_muse_exl3_b5_wmma16_l12, 5)
ANNUL_DEFINE_EXL3_WMMA16_L12(k_muse_exl3_b6_wmma16_l12, 6)
ANNUL_DEFINE_EXL3_WMMA16_L12(k_muse_exl3_b7_wmma16_l12, 7)
ANNUL_DEFINE_EXL3_WMMA16_L12(k_muse_exl3_wmma16_l12, 0)

#undef ANNUL_DEFINE_EXL3_WMMA16_L12

extern "C" __global__ void __launch_bounds__(128, 3) k_muse_exl3_wmma16(
    const uint8_t* __restrict__ tiles,
    const float2* __restrict__ cb_f32x2,
    const uint16_t* __restrict__ x_rot_f16,
    float* __restrict__ y_rot_f32,
    int32_t M,
    int32_t N_pad,
    int32_t K_pad,
    int32_t b_bits,
    int32_t l_bits) {
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 16;
  const int32_t tiles_r = N_pad >> 4;
  const int32_t num_wg_x = (tiles_r + 3) >> 2;
  if (static_cast<int32_t>(blockIdx.x) >= num_wg_x || m_base >= M) return;

  __shared__ float2 s_icdf[1600];
  __shared__ uint4 sX[16][16];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float2* __restrict__ src2 = cb_f32x2 + muse_exl3::kExl3IcdfLutOffsetF2;
  for (int32_t i = tid; i < static_cast<int32_t>(muse_exl3::kExl3IcdfLutBins); i += 128) {
    s_icdf[i] = src2[i];
  }

  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t m_rem = min(16, M - m_base);
  const int32_t n_ksup = K_pad >> 7;
  const size_t row_ks_stride = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * b_bits);

  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr = (wg_x << 2) + wave;
    const uint8_t* row_ks =
        (tr < tiles_r) ? (tiles + static_cast<size_t>(tr) * row_ks_stride) : nullptr;

    kps::keel::gpu_compat::f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (l_bits == 16) {
      switch (b_bits) {
        case 4: muse_exl3_wmma16_ksup_body<4, 16>(row_ks, nullptr, s_icdf, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, 16, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
        case 5: muse_exl3_wmma16_ksup_body<5, 16>(row_ks, nullptr, s_icdf, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, 16, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
        case 6: muse_exl3_wmma16_ksup_body<6, 16>(row_ks, nullptr, s_icdf, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, 16, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
        case 7: muse_exl3_wmma16_ksup_body<7, 16>(row_ks, nullptr, s_icdf, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, 16, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
        default: muse_exl3_wmma16_ksup_body<8, 16>(row_ks, nullptr, s_icdf, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, 16, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
      }
    } else {
      switch (b_bits) {
        case 4: muse_exl3_wmma16_ksup_body<4, 0>(row_ks, nullptr, s_icdf, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, l_bits, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
        case 5: muse_exl3_wmma16_ksup_body<5, 0>(row_ks, nullptr, s_icdf, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, l_bits, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
        case 6: muse_exl3_wmma16_ksup_body<6, 0>(row_ks, nullptr, s_icdf, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, l_bits, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
        case 7: muse_exl3_wmma16_ksup_body<7, 0>(row_ks, nullptr, s_icdf, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, l_bits, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
        default: muse_exl3_wmma16_ksup_body<8, 0>(row_ks, nullptr, s_icdf, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, l_bits, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
      }
    }

    if (row_ks != nullptr) {
      const int32_t out_n = (tr << 4) + l16;
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t gm = m_base + kps::keel::gpu_compat::wmma_row_off(lhi, k);
        if (gm < M) {
          y_rot_f32[static_cast<size_t>(gm) * static_cast<size_t>(N_pad) + out_n] = acc0[k];
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 4 & 5. Zero-`sTile` `2x4` Wave (`64M x 128N`, `256` threads = 8 waves, `K_SUPER=8` = 128 K-col)
//        Lossless FP16 `2x2` Register-Blocked WMMA + `gridDim.z` Split-K (`HSACO_V12`):
//        - `256` threads (`8` waves/WG x `2` WGs/CU = `16` active waves/CU = `4` waves/SIMD32)!
//        - All `8` waves decode `8` distinct EXL3 tile-rows (`128` N-rows -> `1.0x` DRAM read,
//          `0` `permlanex16` on `B` via direct bank-conflict-free `sB[128][4]` store)!
//        - `2x2` register-blocked FP16 WMMAs (`acc00, acc01, acc10, acc11` = 32 VGPRs, `< 112` VGPRs total,
//          `0` spills) + `28.0 KiB` exact LDS (`s_cb12` 16 KiB + `sX[64][4]` 4 KiB + `sB[128][4]` 8 KiB)!
// ---------------------------------------------------------------------------
__device__ __forceinline__ kps::keel::gpu_compat::fp16_vec16_t muse_exl3_pack_u4x2(
    const uint4& u0,
    const uint4& u1) noexcept {
  const uint32_t au[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
  return muse_exl3_u32x8_to_fp16x16(au);
}

template <int B_BITS, int L_BITS, int S>
__device__ __forceinline__ uint4 muse_exl3_decode_tile_u4(
    bool has_row,
    const Exl3KSupWords<B_BITS>& kw,
    const uint32_t* __restrict__ s_cb12,
    const float2* __restrict__ s_icdf,
    int32_t rt_l_bits,
    int32_t lhi,
    int32_t prev_hw_lane) noexcept {
  if (!has_row) return make_uint4(0u, 0u, 0u, 0u);
  const uint32_t sc_h = muse_exl3_extract_sc_h<S>(kw.sc_vec);
  if ((sc_h & 0x7FFFu) == 0u) return make_uint4(0u, 0u, 0u, 0u);
  const uint32_t curr_msb = muse_exl3_extract_tile_msb<B_BITS, S>(kw.pw);
  const uint32_t prev_msb = muse_exl3_prev_chunk_msb(curr_msb, lhi, prev_hw_lane);
  uint32_t t0, t1, t2, t3;
  muse_exl3_unpack_msb_trans4<B_BITS, L_BITS>(prev_msb, curr_msb, rt_l_bits, t0, t1, t2, t3);

  uint32_t wu0, wu1, wu2, wu3;
  if constexpr (L_BITS == 12) {
    const uint32_t sc_pk = sc_h | (sc_h << 16u);
    wu0 = muse_exl3_scale_fp16x2(s_cb12[t0], sc_pk);
    wu1 = muse_exl3_scale_fp16x2(s_cb12[t1], sc_pk);
    wu2 = muse_exl3_scale_fp16x2(s_cb12[t2], sc_pk);
    wu3 = muse_exl3_scale_fp16x2(s_cb12[t3], sc_pk);
  } else {
    muse_exl3_icdf_wu4_scaled<L_BITS>(
        t0, t1, t2, t3, dev_f16_to_f32(static_cast<uint16_t>(sc_h)), rt_l_bits, s_icdf, wu0, wu1, wu2, wu3);
  }
  return make_uint4(wu0, wu1, wu2, wu3);
}

template <int B_BITS, int L_BITS, int S0, int S1>
__device__ __forceinline__ void muse_exl3_wmma64_2x4_substep(
    bool has_row,
    const Exl3KSupWords<B_BITS>& cur,
    const uint32_t* __restrict__ s_cb12,
    const float2* __restrict__ s_icdf,
    const uint16_t* __restrict__ x_rot_f16,
    uint4 (*sX)[4],
    uint4 (*sB)[4],
    int32_t ks,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t rt_l_bits,
    int32_t tid,
    int32_t wave,
    int32_t wm,
    int32_t wn,
    int32_t l16,
    int32_t lhi,
    int32_t prev_hw_lane,
    kps::keel::gpu_compat::f32_vec8_t& acc00,
    kps::keel::gpu_compat::f32_vec8_t& acc01,
    kps::keel::gpu_compat::f32_vec8_t& acc10,
    kps::keel::gpu_compat::f32_vec8_t& acc11) noexcept {
  const int32_t mr = tid >> 2;
  const int32_t c4 = tid & 3;
  const int32_t gk = (ks << 7) + (S0 << 4) + (c4 << 3);
  sX[mr][c4 ^ ((mr >> 1) & 3)] = (mr < m_rem)
      ? *reinterpret_cast<const uint4*>(
            x_rot_f16 + static_cast<size_t>(m_base + mr) * static_cast<size_t>(K_pad) + gk)
      : make_uint4(0u, 0u, 0u, 0u);

  const int32_t nr = (wave << 4) + l16;
  const int32_t swz = (l16 >> 1) & 3;
  sB[nr][(0 + lhi) ^ swz] =
      muse_exl3_decode_tile_u4<B_BITS, L_BITS, S0>(has_row, cur, s_cb12, s_icdf, rt_l_bits, lhi, prev_hw_lane);
  sB[nr][(2 + lhi) ^ swz] =
      muse_exl3_decode_tile_u4<B_BITS, L_BITS, S1>(has_row, cur, s_cb12, s_icdf, rt_l_bits, lhi, prev_hw_lane);
  __syncthreads();

  if (wm < m_rem) {
    {
      const int32_t c0 = 0 ^ swz;
      const int32_t c1 = 1 ^ swz;
      const auto b0 = muse_exl3_pack_u4x2(sB[wn + l16][c0], sB[wn + l16][c1]);
      const auto b1 = muse_exl3_pack_u4x2(sB[wn + 16 + l16][c0], sB[wn + 16 + l16][c1]);
      const auto a0 = muse_exl3_pack_u4x2(sX[wm + l16][c0], sX[wm + l16][c1]);
      acc00 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a0, b0, acc00);
      acc01 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a0, b1, acc01);
      if (wm + 16 < m_rem) {
        const auto a1 = muse_exl3_pack_u4x2(sX[wm + 16 + l16][c0], sX[wm + 16 + l16][c1]);
        acc10 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a1, b0, acc10);
        acc11 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a1, b1, acc11);
      }
    }
    {
      const int32_t c2 = 2 ^ swz;
      const int32_t c3 = 3 ^ swz;
      const auto b0 = muse_exl3_pack_u4x2(sB[wn + l16][c2], sB[wn + l16][c3]);
      const auto b1 = muse_exl3_pack_u4x2(sB[wn + 16 + l16][c2], sB[wn + 16 + l16][c3]);
      const auto a0 = muse_exl3_pack_u4x2(sX[wm + l16][c2], sX[wm + l16][c3]);
      acc00 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a0, b0, acc00);
      acc01 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a0, b1, acc01);
      if (wm + 16 < m_rem) {
        const auto a1 = muse_exl3_pack_u4x2(sX[wm + 16 + l16][c2], sX[wm + 16 + l16][c3]);
        acc10 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a1, b0, acc10);
        acc11 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(a1, b1, acc11);
      }
    }
  }
  __syncthreads();
}

template <int B_BITS, int L_BITS, bool NT_LOAD>
__device__ __forceinline__ void muse_exl3_wmma64_2x4_body(
    const uint8_t* __restrict__ row_ks,
    const uint32_t* __restrict__ s_cb12,
    const float2* __restrict__ s_icdf,
    const uint16_t* __restrict__ x_rot_f16,
    uint4 (*sX)[4],
    uint4 (*sB)[4],
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t ks_beg,
    int32_t ks_end,
    int32_t rt_l_bits,
    int32_t tid,
    int32_t wave,
    int32_t wm,
    int32_t wn,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    int32_t prev_hw_lane,
    kps::keel::gpu_compat::f32_vec8_t& acc00,
    kps::keel::gpu_compat::f32_vec8_t& acc01,
    kps::keel::gpu_compat::f32_vec8_t& acc10,
    kps::keel::gpu_compat::f32_vec8_t& acc11) noexcept {
  constexpr size_t kSupBytes = static_cast<size_t>(16 + 128 * B_BITS);
  const bool has_row = (row_ks != nullptr);

  Exl3KSupWords<B_BITS> kw{};
  if (has_row && ks_beg < ks_end) {
    kw = muse_exl3_load_ksup<B_BITS, NT_LOAD>(row_ks + static_cast<size_t>(ks_beg) * kSupBytes, lane);
  }

#pragma unroll 1
  for (int32_t ks = ks_beg; ks < ks_end; ++ks) {
    const Exl3KSupWords<B_BITS> cur = kw;
    if (has_row && ks + 1 < ks_end) {
      kw = muse_exl3_load_ksup<B_BITS, NT_LOAD>(row_ks + static_cast<size_t>(ks + 1) * kSupBytes, lane);
    }

    muse_exl3_wmma64_2x4_substep<B_BITS, L_BITS, 0, 1>(
        has_row, cur, s_cb12, s_icdf, x_rot_f16, sX, sB, ks, m_base, m_rem, K_pad, rt_l_bits,
        tid, wave, wm, wn, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11);
    muse_exl3_wmma64_2x4_substep<B_BITS, L_BITS, 2, 3>(
        has_row, cur, s_cb12, s_icdf, x_rot_f16, sX, sB, ks, m_base, m_rem, K_pad, rt_l_bits,
        tid, wave, wm, wn, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11);
    muse_exl3_wmma64_2x4_substep<B_BITS, L_BITS, 4, 5>(
        has_row, cur, s_cb12, s_icdf, x_rot_f16, sX, sB, ks, m_base, m_rem, K_pad, rt_l_bits,
        tid, wave, wm, wn, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11);
    muse_exl3_wmma64_2x4_substep<B_BITS, L_BITS, 6, 7>(
        has_row, cur, s_cb12, s_icdf, x_rot_f16, sX, sB, ks, m_base, m_rem, K_pad, rt_l_bits,
        tid, wave, wm, wn, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11);
  }
}

__device__ __forceinline__ void muse_exl3_wmma64_2x4_store(
    float* __restrict__ y_slice,
    int32_t M,
    int32_t N_pad,
    int32_t m_base,
    int32_t wm,
    int32_t out_n0,
    int32_t out_n1,
    int32_t lhi,
    const kps::keel::gpu_compat::f32_vec8_t& acc00,
    const kps::keel::gpu_compat::f32_vec8_t& acc01,
    const kps::keel::gpu_compat::f32_vec8_t& acc10,
    const kps::keel::gpu_compat::f32_vec8_t& acc11) noexcept {
  if (out_n0 < N_pad) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t gm0 = m_base + wm + kps::keel::gpu_compat::wmma_row_off(lhi, k);
      if (gm0 < M) y_slice[static_cast<size_t>(gm0) * static_cast<size_t>(N_pad) + out_n0] = acc00[k];
      const int32_t gm1 = gm0 + 16;
      if (gm1 < M) y_slice[static_cast<size_t>(gm1) * static_cast<size_t>(N_pad) + out_n0] = acc10[k];
    }
  }
  if (out_n1 < N_pad) {
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t gm0 = m_base + wm + kps::keel::gpu_compat::wmma_row_off(lhi, k);
      if (gm0 < M) y_slice[static_cast<size_t>(gm0) * static_cast<size_t>(N_pad) + out_n1] = acc01[k];
      const int32_t gm1 = gm0 + 16;
      if (gm1 < M) y_slice[static_cast<size_t>(gm1) * static_cast<size_t>(N_pad) + out_n1] = acc11[k];
    }
  }
}

template <int FIXED_B, bool NT_LOAD>
__device__ __forceinline__ void muse_exl3_wmma64_l12_entry(
    const uint8_t* __restrict__ tiles,
    const float2* __restrict__ cb_f32x2,
    const uint16_t* __restrict__ x_rot_f16,
    float* __restrict__ y_rot_f32,
    int32_t M,
    int32_t N_pad,
    int32_t K_pad,
    int32_t b_bits) {
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 64;
  const int32_t tiles_r = N_pad >> 4;
  const int32_t num_wg_x = (tiles_r + 7) >> 3;
  if (static_cast<int32_t>(blockIdx.x) >= num_wg_x || m_base >= M) return;

  __shared__ uint32_t s_cb12[4096];
  __shared__ uint4 sX[64][4];
  __shared__ uint4 sB[128][4];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint4* __restrict__ src4 =
      reinterpret_cast<const uint4*>(cb_f32x2 + muse_exl3::kExl3Cb12Fp16x2OffsetF2);
  uint4* dst4 = reinterpret_cast<uint4*>(s_cb12);
  for (int32_t i = tid; i < 1024; i += 256) dst4[i] = src4[i];
  __syncthreads();

  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t wm = (wave >> 2) << 5;
  const int32_t wn = (wave & 3) << 5;
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t m_rem = min(64, M - m_base);
  const int32_t n_ksup = K_pad >> 7;
  const int32_t k_splits = static_cast<int32_t>(gridDim.z);
  const int32_t k_sid = static_cast<int32_t>(blockIdx.z);
  const int32_t ks_chunk = (n_ksup + k_splits - 1) / k_splits;
  const int32_t ks_beg = min(n_ksup, k_sid * ks_chunk);
  const int32_t ks_end = min(n_ksup, ks_beg + ks_chunk);
  const int32_t eb = (FIXED_B > 0) ? FIXED_B : b_bits;
  const size_t row_ks_stride = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * eb);
  float* __restrict__ y_slice =
      y_rot_f32 + static_cast<size_t>(k_sid) * static_cast<size_t>(M) * static_cast<size_t>(N_pad);

  using kps::keel::gpu_compat::f32_vec8_t;
  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr = (wg_x << 3) + wave;
    const uint8_t* row_ks =
        (tr < tiles_r) ? (tiles + static_cast<size_t>(tr) * row_ks_stride) : nullptr;

    f32_vec8_t acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if constexpr (FIXED_B > 0) {
      muse_exl3_wmma64_2x4_body<FIXED_B, 12, NT_LOAD>(
          row_ks, s_cb12, nullptr, x_rot_f16, sX, sB, m_base, m_rem, K_pad, ks_beg, ks_end, 12,
          tid, wave, wm, wn, lane, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11);
    } else {
      switch (b_bits) {
        case 4: muse_exl3_wmma64_2x4_body<4, 12, NT_LOAD>(row_ks, s_cb12, nullptr, x_rot_f16, sX, sB, m_base, m_rem, K_pad, ks_beg, ks_end, 12, tid, wave, wm, wn, lane, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11); break;
        case 5: muse_exl3_wmma64_2x4_body<5, 12, NT_LOAD>(row_ks, s_cb12, nullptr, x_rot_f16, sX, sB, m_base, m_rem, K_pad, ks_beg, ks_end, 12, tid, wave, wm, wn, lane, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11); break;
        case 6: muse_exl3_wmma64_2x4_body<6, 12, NT_LOAD>(row_ks, s_cb12, nullptr, x_rot_f16, sX, sB, m_base, m_rem, K_pad, ks_beg, ks_end, 12, tid, wave, wm, wn, lane, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11); break;
        case 7: muse_exl3_wmma64_2x4_body<7, 12, NT_LOAD>(row_ks, s_cb12, nullptr, x_rot_f16, sX, sB, m_base, m_rem, K_pad, ks_beg, ks_end, 12, tid, wave, wm, wn, lane, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11); break;
        default: muse_exl3_wmma64_2x4_body<8, 12, NT_LOAD>(row_ks, s_cb12, nullptr, x_rot_f16, sX, sB, m_base, m_rem, K_pad, ks_beg, ks_end, 12, tid, wave, wm, wn, lane, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11); break;
      }
    }

    const int32_t out_n0 = (wg_x << 7) + wn + l16;
    muse_exl3_wmma64_2x4_store(y_slice, M, N_pad, m_base, wm, out_n0, out_n0 + 16, lhi, acc00, acc01, acc10, acc11);
  }
}

#define ANNUL_DEFINE_EXL3_WMMA64_L12(NAME, BVAL, NTFLAG) \
  extern "C" __global__ void __launch_bounds__(256, 2) NAME( \
      const uint8_t* __restrict__ tiles, \
      const float2* __restrict__ cb_f32x2, \
      const uint16_t* __restrict__ x_rot_f16, \
      float* __restrict__ y_rot_f32, \
      int32_t M, int32_t N_pad, int32_t K_pad, int32_t b_bits, int32_t /*l_bits*/) { \
    muse_exl3_wmma64_l12_entry<BVAL, NTFLAG>(tiles, cb_f32x2, x_rot_f16, y_rot_f32, M, N_pad, K_pad, b_bits); \
  }

ANNUL_DEFINE_EXL3_WMMA64_L12(k_muse_exl3_b4_wmma64_sk_l12, 4, true)
ANNUL_DEFINE_EXL3_WMMA64_L12(k_muse_exl3_b5_wmma64_sk_l12, 5, true)
ANNUL_DEFINE_EXL3_WMMA64_L12(k_muse_exl3_b6_wmma64_sk_l12, 6, true)
ANNUL_DEFINE_EXL3_WMMA64_L12(k_muse_exl3_b7_wmma64_sk_l12, 7, true)
ANNUL_DEFINE_EXL3_WMMA64_L12(k_muse_exl3_wmma64_sk_l12, 0, true)

ANNUL_DEFINE_EXL3_WMMA64_L12(k_muse_exl3_b4_wmma64_l12, 4, false)
ANNUL_DEFINE_EXL3_WMMA64_L12(k_muse_exl3_b5_wmma64_l12, 5, false)
ANNUL_DEFINE_EXL3_WMMA64_L12(k_muse_exl3_b6_wmma64_l12, 6, false)
ANNUL_DEFINE_EXL3_WMMA64_L12(k_muse_exl3_b7_wmma64_l12, 7, false)
ANNUL_DEFINE_EXL3_WMMA64_L12(k_muse_exl3_wmma64_l12, 0, false)

#undef ANNUL_DEFINE_EXL3_WMMA64_L12

template <bool NT_LOAD>
__device__ __forceinline__ void muse_exl3_wmma64_icdf_entry(
    const uint8_t* __restrict__ tiles,
    const float2* __restrict__ cb_f32x2,
    const uint16_t* __restrict__ x_rot_f16,
    float* __restrict__ y_rot_f32,
    int32_t M,
    int32_t N_pad,
    int32_t K_pad,
    int32_t b_bits,
    int32_t l_bits) {
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 64;
  const int32_t tiles_r = N_pad >> 4;
  const int32_t num_wg_x = (tiles_r + 7) >> 3;
  if (static_cast<int32_t>(blockIdx.x) >= num_wg_x || m_base >= M) return;

  __shared__ float2 s_icdf[1600];
  __shared__ uint4 sX[64][4];
  __shared__ uint4 sB[128][4];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float2* __restrict__ src2 = cb_f32x2 + muse_exl3::kExl3IcdfLutOffsetF2;
  for (int32_t i = tid; i < static_cast<int32_t>(muse_exl3::kExl3IcdfLutBins); i += 256) {
    s_icdf[i] = src2[i];
  }
  __syncthreads();

  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t wm = (wave >> 2) << 5;
  const int32_t wn = (wave & 3) << 5;
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t m_rem = min(64, M - m_base);
  const int32_t n_ksup = K_pad >> 7;
  const int32_t k_splits = static_cast<int32_t>(gridDim.z);
  const int32_t k_sid = static_cast<int32_t>(blockIdx.z);
  const int32_t ks_chunk = (n_ksup + k_splits - 1) / k_splits;
  const int32_t ks_beg = min(n_ksup, k_sid * ks_chunk);
  const int32_t ks_end = min(n_ksup, ks_beg + ks_chunk);
  const size_t row_ks_stride = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * b_bits);
  float* __restrict__ y_slice =
      y_rot_f32 + static_cast<size_t>(k_sid) * static_cast<size_t>(M) * static_cast<size_t>(N_pad);

  using kps::keel::gpu_compat::f32_vec8_t;
  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr = (wg_x << 3) + wave;
    const uint8_t* row_ks =
        (tr < tiles_r) ? (tiles + static_cast<size_t>(tr) * row_ks_stride) : nullptr;

    f32_vec8_t acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (l_bits == 16) {
      switch (b_bits) {
        case 4: muse_exl3_wmma64_2x4_body<4, 16, NT_LOAD>(row_ks, nullptr, s_icdf, x_rot_f16, sX, sB, m_base, m_rem, K_pad, ks_beg, ks_end, 16, tid, wave, wm, wn, lane, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11); break;
        case 5: muse_exl3_wmma64_2x4_body<5, 16, NT_LOAD>(row_ks, nullptr, s_icdf, x_rot_f16, sX, sB, m_base, m_rem, K_pad, ks_beg, ks_end, 16, tid, wave, wm, wn, lane, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11); break;
        case 6: muse_exl3_wmma64_2x4_body<6, 16, NT_LOAD>(row_ks, nullptr, s_icdf, x_rot_f16, sX, sB, m_base, m_rem, K_pad, ks_beg, ks_end, 16, tid, wave, wm, wn, lane, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11); break;
        case 7: muse_exl3_wmma64_2x4_body<7, 16, NT_LOAD>(row_ks, nullptr, s_icdf, x_rot_f16, sX, sB, m_base, m_rem, K_pad, ks_beg, ks_end, 16, tid, wave, wm, wn, lane, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11); break;
        default: muse_exl3_wmma64_2x4_body<8, 16, NT_LOAD>(row_ks, nullptr, s_icdf, x_rot_f16, sX, sB, m_base, m_rem, K_pad, ks_beg, ks_end, 16, tid, wave, wm, wn, lane, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11); break;
      }
    } else {
      switch (b_bits) {
        case 4: muse_exl3_wmma64_2x4_body<4, 0, NT_LOAD>(row_ks, nullptr, s_icdf, x_rot_f16, sX, sB, m_base, m_rem, K_pad, ks_beg, ks_end, l_bits, tid, wave, wm, wn, lane, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11); break;
        case 5: muse_exl3_wmma64_2x4_body<5, 0, NT_LOAD>(row_ks, nullptr, s_icdf, x_rot_f16, sX, sB, m_base, m_rem, K_pad, ks_beg, ks_end, l_bits, tid, wave, wm, wn, lane, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11); break;
        case 6: muse_exl3_wmma64_2x4_body<6, 0, NT_LOAD>(row_ks, nullptr, s_icdf, x_rot_f16, sX, sB, m_base, m_rem, K_pad, ks_beg, ks_end, l_bits, tid, wave, wm, wn, lane, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11); break;
        case 7: muse_exl3_wmma64_2x4_body<7, 0, NT_LOAD>(row_ks, nullptr, s_icdf, x_rot_f16, sX, sB, m_base, m_rem, K_pad, ks_beg, ks_end, l_bits, tid, wave, wm, wn, lane, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11); break;
        default: muse_exl3_wmma64_2x4_body<8, 0, NT_LOAD>(row_ks, nullptr, s_icdf, x_rot_f16, sX, sB, m_base, m_rem, K_pad, ks_beg, ks_end, l_bits, tid, wave, wm, wn, lane, l16, lhi, prev_hw_lane, acc00, acc01, acc10, acc11); break;
      }
    }

    const int32_t out_n0 = (wg_x << 7) + wn + l16;
    muse_exl3_wmma64_2x4_store(y_slice, M, N_pad, m_base, wm, out_n0, out_n0 + 16, lhi, acc00, acc01, acc10, acc11);
  }
}

extern "C" __global__ void __launch_bounds__(256, 2) k_muse_exl3_wmma64_sk(
    const uint8_t* __restrict__ tiles,
    const float2* __restrict__ cb_f32x2,
    const uint16_t* __restrict__ x_rot_f16,
    float* __restrict__ y_rot_f32,
    int32_t M,
    int32_t N_pad,
    int32_t K_pad,
    int32_t b_bits,
    int32_t l_bits) {
  muse_exl3_wmma64_icdf_entry<true>(tiles, cb_f32x2, x_rot_f16, y_rot_f32, M, N_pad, K_pad, b_bits, l_bits);
}

extern "C" __global__ void __launch_bounds__(256, 2) k_muse_exl3_wmma64(
    const uint8_t* __restrict__ tiles,
    const float2* __restrict__ cb_f32x2,
    const uint16_t* __restrict__ x_rot_f16,
    float* __restrict__ y_rot_f32,
    int32_t M,
    int32_t N_pad,
    int32_t K_pad,
    int32_t b_bits,
    int32_t l_bits) {
  muse_exl3_wmma64_icdf_entry<false>(tiles, cb_f32x2, x_rot_f16, y_rot_f32, M, N_pad, K_pad, b_bits, l_bits);
}

// ---------------------------------------------------------------------------
// 5B. HSACO_V14 4-Wave (`128` threads, `__launch_bounds__(128, 2)`) Zero-`sB`
//     Register-B `64M x 64N` `WMMA64` (`L=12`, `k_splits = 1` everywhere):
//     - LDS = `s_cb12[4096]` (16 KiB) + swizzled `sX[64][16]` (16 KiB) = 32.0 KiB exact!
//     - `0` bytes `sB` LDS, `2` barriers per `128` K-cols (vs `8` in `2x4`).
//     - Each wave decodes `b_vec` once in registers and issues 4 back-to-back WMMAs
//       for `m = 0, 16, 32, 48` (`32` acc VGPRs).
// ---------------------------------------------------------------------------
template <int B_BITS, int S>
__device__ __forceinline__ void muse_exl3_wmma64_regb_tile_l12(
    const Exl3KSupWords<B_BITS>& kw,
    const uint32_t* __restrict__ s_cb12,
    const uint4 (*sX)[16],
    int32_t m_rem,
    int32_t l16,
    int32_t lhi,
    int32_t prev_hw_lane,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3) noexcept {
  using kps::keel::gpu_compat::fp16_vec16_t;
  const uint32_t sc_h = muse_exl3_extract_sc_h<S>(kw.sc_vec);
  if ((sc_h & 0x7FFFu) == 0u) return;
  const uint32_t curr_msb = muse_exl3_extract_tile_msb<B_BITS, S>(kw.pw);
  const uint32_t prev_msb = muse_exl3_prev_chunk_msb(curr_msb, lhi, prev_hw_lane);
  uint32_t t0, t1, t2, t3;
  muse_exl3_unpack_msb_trans4<B_BITS, 12>(prev_msb, curr_msb, 12, t0, t1, t2, t3);

  const uint32_t sc_pk = sc_h | (sc_h << 16u);
  const uint32_t wu0 = muse_exl3_scale_fp16x2(s_cb12[t0], sc_pk);
  const uint32_t wu1 = muse_exl3_scale_fp16x2(s_cb12[t1], sc_pk);
  const uint32_t wu2 = muse_exl3_scale_fp16x2(s_cb12[t2], sc_pk);
  const uint32_t wu3 = muse_exl3_scale_fp16x2(s_cb12[t3], sc_pk);
  const fp16_vec16_t b_vec = muse_exl3_pack_bvec_w32(wu0, wu1, wu2, wu3, lhi);

  const int32_t swz = l16 & 7;
  const int32_t c0 = (S * 2) ^ swz;
  const int32_t c1 = (S * 2 + 1) ^ swz;
  {
    const uint4 u0 = sX[l16][c0];
    const uint4 u1 = sX[l16][c1];
    acc0 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(muse_exl3_pack_u4x2(u0, u1), b_vec, acc0);
  }
  if (m_rem > 16) {
    const uint4 u0 = sX[16 + l16][c0];
    const uint4 u1 = sX[16 + l16][c1];
    acc1 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(muse_exl3_pack_u4x2(u0, u1), b_vec, acc1);
  }
  if (m_rem > 32) {
    const uint4 u0 = sX[32 + l16][c0];
    const uint4 u1 = sX[32 + l16][c1];
    acc2 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(muse_exl3_pack_u4x2(u0, u1), b_vec, acc2);
  }
  if (m_rem > 48) {
    const uint4 u0 = sX[48 + l16][c0];
    const uint4 u1 = sX[48 + l16][c1];
    acc3 = kps::keel::gpu_compat::wmma_f32_16x16x16_f16(muse_exl3_pack_u4x2(u0, u1), b_vec, acc3);
  }
}

template <int B_BITS, bool NT_LOAD>
__device__ __forceinline__ void muse_exl3_wmma64_regb_ksup_body_l12(
    const uint8_t* __restrict__ row_ks,
    const uint32_t* __restrict__ s_cb12,
    const uint16_t* __restrict__ x_rot_f16,
    uint4 (*sX)[16],
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t tid,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    int32_t prev_hw_lane,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3) noexcept {
  constexpr size_t kSupBytes = static_cast<size_t>(16 + 128 * B_BITS);
  const int32_t c16 = tid & 15;
  const int32_t mr0 = tid >> 4;
  const bool has_row = (row_ks != nullptr);

  Exl3KSupWords<B_BITS> kw{};
  if (has_row && n_ksup > 0) {
    kw = muse_exl3_load_ksup<B_BITS, NT_LOAD>(row_ks, lane);
  }

#pragma unroll 1
  for (int32_t ks = 0; ks < n_ksup; ++ks) {
    const int32_t gk = (ks << 7) + (c16 << 3);
#pragma unroll
    for (int32_t mi = 0; mi < 8; ++mi) {
      const int32_t mr = mr0 + (mi << 3);
      sX[mr][c16 ^ mr0] = (mr < m_rem)
          ? *reinterpret_cast<const uint4*>(
                x_rot_f16 + static_cast<size_t>(m_base + mr) * static_cast<size_t>(K_pad) + gk)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const Exl3KSupWords<B_BITS> cur = kw;
    if (has_row && ks + 1 < n_ksup) {
      kw = muse_exl3_load_ksup<B_BITS, NT_LOAD>(row_ks + static_cast<size_t>(ks + 1) * kSupBytes, lane);
    }

    if (has_row) {
      muse_exl3_wmma64_regb_tile_l12<B_BITS, 0>(cur, s_cb12, sX, m_rem, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);
      muse_exl3_wmma64_regb_tile_l12<B_BITS, 1>(cur, s_cb12, sX, m_rem, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);
      muse_exl3_wmma64_regb_tile_l12<B_BITS, 2>(cur, s_cb12, sX, m_rem, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);
      muse_exl3_wmma64_regb_tile_l12<B_BITS, 3>(cur, s_cb12, sX, m_rem, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);
      muse_exl3_wmma64_regb_tile_l12<B_BITS, 4>(cur, s_cb12, sX, m_rem, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);
      muse_exl3_wmma64_regb_tile_l12<B_BITS, 5>(cur, s_cb12, sX, m_rem, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);
      muse_exl3_wmma64_regb_tile_l12<B_BITS, 6>(cur, s_cb12, sX, m_rem, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);
      muse_exl3_wmma64_regb_tile_l12<B_BITS, 7>(cur, s_cb12, sX, m_rem, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void muse_exl3_wmma64_regb_store_tile(
    float* __restrict__ y_rot_f32,
    int32_t M,
    int32_t N_pad,
    int32_t m_base,
    int32_t m_off,
    int32_t out_n,
    int32_t lhi,
    const kps::keel::gpu_compat::f32_vec8_t& acc) noexcept {
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const int32_t gm = m_base + m_off + kps::keel::gpu_compat::wmma_row_off(lhi, k);
    if (gm < M) {
      y_rot_f32[static_cast<size_t>(gm) * static_cast<size_t>(N_pad) + out_n] = acc[k];
    }
  }
}

__device__ __forceinline__ void muse_exl3_wmma64_regb_store4(
    float* __restrict__ y_rot_f32,
    int32_t M,
    int32_t N_pad,
    int32_t m_base,
    int32_t m_rem,
    int32_t out_n,
    int32_t lhi,
    const kps::keel::gpu_compat::f32_vec8_t& acc0,
    const kps::keel::gpu_compat::f32_vec8_t& acc1,
    const kps::keel::gpu_compat::f32_vec8_t& acc2,
    const kps::keel::gpu_compat::f32_vec8_t& acc3) noexcept {
  if (out_n >= N_pad) return;
  muse_exl3_wmma64_regb_store_tile(y_rot_f32, M, N_pad, m_base, 0, out_n, lhi, acc0);
  if (m_rem > 16) muse_exl3_wmma64_regb_store_tile(y_rot_f32, M, N_pad, m_base, 16, out_n, lhi, acc1);
  if (m_rem > 32) muse_exl3_wmma64_regb_store_tile(y_rot_f32, M, N_pad, m_base, 32, out_n, lhi, acc2);
  if (m_rem > 48) muse_exl3_wmma64_regb_store_tile(y_rot_f32, M, N_pad, m_base, 48, out_n, lhi, acc3);
}

template <int FIXED_B, bool NT_LOAD>
__device__ __forceinline__ void muse_exl3_wmma64_regb_dispatch_l12(
    const uint8_t* __restrict__ row_ks,
    const uint32_t* __restrict__ s_cb12,
    const uint16_t* __restrict__ x_rot_f16,
    uint4 (*sX)[16],
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t b_bits,
    int32_t tid,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    int32_t prev_hw_lane,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3) noexcept {
  if constexpr (FIXED_B > 0) {
    (void)b_bits;
    muse_exl3_wmma64_regb_ksup_body_l12<FIXED_B, NT_LOAD>(
        row_ks, s_cb12, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup,
        tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);
  } else {
    switch (b_bits) {
      case 4: muse_exl3_wmma64_regb_ksup_body_l12<4, NT_LOAD>(row_ks, s_cb12, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3); break;
      case 5: muse_exl3_wmma64_regb_ksup_body_l12<5, NT_LOAD>(row_ks, s_cb12, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3); break;
      case 6: muse_exl3_wmma64_regb_ksup_body_l12<6, NT_LOAD>(row_ks, s_cb12, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3); break;
      case 7: muse_exl3_wmma64_regb_ksup_body_l12<7, NT_LOAD>(row_ks, s_cb12, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3); break;
      default: muse_exl3_wmma64_regb_ksup_body_l12<8, NT_LOAD>(row_ks, s_cb12, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3); break;
    }
  }
}

template <int FIXED_B>
__device__ __forceinline__ void muse_exl3_wmma64_regb_l12_entry(
    const uint8_t* __restrict__ tiles,
    const float2* __restrict__ cb_f32x2,
    const uint16_t* __restrict__ x_rot_f16,
    float* __restrict__ y_rot_f32,
    int32_t M,
    int32_t N_pad,
    int32_t K_pad,
    int32_t b_bits) {
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 64;
  const int32_t tiles_r = N_pad >> 4;
  const int32_t num_wg_x = (tiles_r + 3) >> 2;
  if (static_cast<int32_t>(blockIdx.x) >= num_wg_x || m_base >= M) return;

  __shared__ uint32_t s_cb12[4096];
  __shared__ uint4 sX[64][16];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint4* __restrict__ src4 =
      reinterpret_cast<const uint4*>(cb_f32x2 + muse_exl3::kExl3Cb12Fp16x2OffsetF2);
  uint4* dst4 = reinterpret_cast<uint4*>(s_cb12);
  for (int32_t i = tid; i < 1024; i += 128) dst4[i] = src4[i];

  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t m_rem = min(64, M - m_base);
  const int32_t n_ksup = K_pad >> 7;
  const int32_t eb = (FIXED_B > 0) ? FIXED_B : b_bits;
  const size_t row_ks_stride = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * eb);

  using kps::keel::gpu_compat::f32_vec8_t;
  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr = (wg_x << 2) + wave;
    const uint8_t* row_ks =
        (tr < tiles_r) ? (tiles + static_cast<size_t>(tr) * row_ks_stride) : nullptr;

    f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    muse_exl3_wmma64_regb_dispatch_l12<FIXED_B, true>(
        row_ks, s_cb12, x_rot_f16, sX, m_base, m_rem, K_pad, n_ksup, b_bits,
        tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);

    if (row_ks != nullptr) {
      muse_exl3_wmma64_regb_store4(
          y_rot_f32, M, N_pad, m_base, m_rem, (tr << 4) + l16, lhi, acc0, acc1, acc2, acc3);
    }
  }
}

#define ANNUL_DEFINE_EXL3_WMMA64_REGB_L12(NAME, BVAL) \
  extern "C" __global__ void __launch_bounds__(128, 2) NAME( \
      const uint8_t* __restrict__ tiles, \
      const float2* __restrict__ cb_f32x2, \
      const uint16_t* __restrict__ x_rot_f16, \
      float* __restrict__ y_rot_f32, \
      int32_t M, int32_t N_pad, int32_t K_pad, int32_t b_bits, int32_t /*l_bits*/) { \
    muse_exl3_wmma64_regb_l12_entry<BVAL>(tiles, cb_f32x2, x_rot_f16, y_rot_f32, M, N_pad, K_pad, b_bits); \
  }

ANNUL_DEFINE_EXL3_WMMA64_REGB_L12(k_muse_exl3_b4_wmma64_regb_l12, 4)
ANNUL_DEFINE_EXL3_WMMA64_REGB_L12(k_muse_exl3_b5_wmma64_regb_l12, 5)
ANNUL_DEFINE_EXL3_WMMA64_REGB_L12(k_muse_exl3_b6_wmma64_regb_l12, 6)
ANNUL_DEFINE_EXL3_WMMA64_REGB_L12(k_muse_exl3_b7_wmma64_regb_l12, 7)
ANNUL_DEFINE_EXL3_WMMA64_REGB_L12(k_muse_exl3_wmma64_regb_l12, 0)

#undef ANNUL_DEFINE_EXL3_WMMA64_REGB_L12

// ---------------------------------------------------------------------------
// 5C. Fused Pair GEMV / WMMA16 / WMMA64-RegB Kernels (`L=12`):
//     (Q + AttnGate) and (FFN Gate + FFN Up) share one launch (`wg_x < n_wg0` -> mat0, else mat1).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 3) k_muse_exl3_gemv_m1_l12_pair(
    const uint8_t* __restrict__ tiles0,
    const uint8_t* __restrict__ tiles1,
    const float2* __restrict__ cb_f32x2,
    const uint16_t* __restrict__ x_rot_f16_0,
    const uint16_t* __restrict__ x_rot_f16_1,
    float* __restrict__ y_rot_f32_0,
    float* __restrict__ y_rot_f32_1,
    int32_t N_pad0,
    int32_t N_pad1,
    int32_t K_pad,
    int32_t b_bits0,
    int32_t b_bits1) {
  const int32_t tiles_r0 = N_pad0 >> 4;
  const int32_t tiles_r1 = N_pad1 >> 4;
  const int32_t n_wg0 = (tiles_r0 + 1) >> 1;
  const int32_t n_wg1 = (tiles_r1 + 1) >> 1;
  const int32_t total_wg = n_wg0 + n_wg1;
  if (static_cast<int32_t>(blockIdx.x) >= total_wg) return;

  __shared__ uint32_t s_cb12[4096];
  __shared__ float s_part[8][32];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint4* __restrict__ src4 =
      reinterpret_cast<const uint4*>(cb_f32x2 + muse_exl3::kExl3Cb12Fp16x2OffsetF2);
  uint4* dst4 = reinterpret_cast<uint4*>(s_cb12);
  for (int32_t i = tid; i < 1024; i += 256) dst4[i] = src4[i];
  __syncthreads();

  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t half_col = lhi << 3;
  const int32_t n_ksup = K_pad >> 7;
  const size_t stride0 = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * b_bits0);
  const size_t stride1 = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * b_bits1);

  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < total_wg;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const bool is_m0 = (wg_x < n_wg0);
    const int32_t tr0 = (is_m0 ? wg_x : (wg_x - n_wg0)) << 1;
    const int32_t tr1 = tr0 + 1;
    const int32_t tiles_r = is_m0 ? tiles_r0 : tiles_r1;
    const int32_t N_pad = is_m0 ? N_pad0 : N_pad1;
    const int32_t eb = is_m0 ? b_bits0 : b_bits1;
    const size_t row_ks_stride = is_m0 ? stride0 : stride1;
    const uint8_t* row_ks0 = (is_m0 ? tiles0 : tiles1) + static_cast<size_t>(tr0) * row_ks_stride;
    const uint8_t* row_ks1 = (tr1 < tiles_r) ? (row_ks0 + row_ks_stride) : nullptr;
    const uint16_t* xr = is_m0 ? x_rot_f16_0 : x_rot_f16_1;
    float* yr = is_m0 ? y_rot_f32_0 : y_rot_f32_1;

    float acc0 = 0.0f, acc1 = 0.0f;
    switch (eb) {
      case 4: muse_exl3_gemv_m1_2row_ksup_l12<4>(row_ks0, row_ks1, s_cb12, xr, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
      case 5: muse_exl3_gemv_m1_2row_ksup_l12<5>(row_ks0, row_ks1, s_cb12, xr, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
      case 6: muse_exl3_gemv_m1_2row_ksup_l12<6>(row_ks0, row_ks1, s_cb12, xr, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
      case 7: muse_exl3_gemv_m1_2row_ksup_l12<7>(row_ks0, row_ks1, s_cb12, xr, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
      default: muse_exl3_gemv_m1_2row_ksup_l12<8>(row_ks0, row_ks1, s_cb12, xr, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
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
    if (tid < 32 && ((tr0 << 4) + tid) < N_pad) {
      yr[(tr0 << 4) + tid] =
          s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] +
          s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid];
    }
    if (wg_x + static_cast<int32_t>(gridDim.x) < total_wg) {
      __syncthreads();
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 3) k_muse_exl3_wmma16_l12_pair(
    const uint8_t* __restrict__ tiles0,
    const uint8_t* __restrict__ tiles1,
    const float2* __restrict__ cb_f32x2,
    const uint16_t* __restrict__ x_rot_f16_0,
    const uint16_t* __restrict__ x_rot_f16_1,
    float* __restrict__ y_rot_f32_0,
    float* __restrict__ y_rot_f32_1,
    int32_t M,
    int32_t N_pad0,
    int32_t N_pad1,
    int32_t K_pad,
    int32_t b_bits0,
    int32_t b_bits1) {
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 16;
  const int32_t tiles_r0 = N_pad0 >> 4;
  const int32_t tiles_r1 = N_pad1 >> 4;
  const int32_t n_wg0 = (tiles_r0 + 3) >> 2;
  const int32_t n_wg1 = (tiles_r1 + 3) >> 2;
  const int32_t total_wg = n_wg0 + n_wg1;
  if (static_cast<int32_t>(blockIdx.x) >= total_wg || m_base >= M) return;

  __shared__ uint32_t s_cb12[4096];
  __shared__ uint4 sX[16][16];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint4* __restrict__ src4 =
      reinterpret_cast<const uint4*>(cb_f32x2 + muse_exl3::kExl3Cb12Fp16x2OffsetF2);
  uint4* dst4 = reinterpret_cast<uint4*>(s_cb12);
  for (int32_t i = tid; i < 1024; i += 128) dst4[i] = src4[i];

  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t m_rem = min(16, M - m_base);
  const int32_t n_ksup = K_pad >> 7;
  const size_t stride0 = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * b_bits0);
  const size_t stride1 = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * b_bits1);

  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < total_wg;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const bool is_m0 = (wg_x < n_wg0);
    const int32_t local_wg = is_m0 ? wg_x : (wg_x - n_wg0);
    const int32_t tiles_r = is_m0 ? tiles_r0 : tiles_r1;
    const int32_t N_pad = is_m0 ? N_pad0 : N_pad1;
    const int32_t eb = is_m0 ? b_bits0 : b_bits1;
    const size_t row_ks_stride = is_m0 ? stride0 : stride1;
    const int32_t tr = (local_wg << 2) + wave;
    const uint8_t* row_ks =
        (tr < tiles_r) ? ((is_m0 ? tiles0 : tiles1) + static_cast<size_t>(tr) * row_ks_stride) : nullptr;
    const uint16_t* xr = is_m0 ? x_rot_f16_0 : x_rot_f16_1;
    float* yr = is_m0 ? y_rot_f32_0 : y_rot_f32_1;

    kps::keel::gpu_compat::f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    switch (eb) {
      case 4: muse_exl3_wmma16_ksup_body<4, 12>(row_ks, s_cb12, nullptr, xr, sX, m_base, m_rem, K_pad, n_ksup, 12, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
      case 5: muse_exl3_wmma16_ksup_body<5, 12>(row_ks, s_cb12, nullptr, xr, sX, m_base, m_rem, K_pad, n_ksup, 12, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
      case 6: muse_exl3_wmma16_ksup_body<6, 12>(row_ks, s_cb12, nullptr, xr, sX, m_base, m_rem, K_pad, n_ksup, 12, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
      case 7: muse_exl3_wmma16_ksup_body<7, 12>(row_ks, s_cb12, nullptr, xr, sX, m_base, m_rem, K_pad, n_ksup, 12, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
      default: muse_exl3_wmma16_ksup_body<8, 12>(row_ks, s_cb12, nullptr, xr, sX, m_base, m_rem, K_pad, n_ksup, 12, tid, lane, l16, lhi, prev_hw_lane, acc0); break;
    }

    if (row_ks != nullptr) {
      const int32_t out_n = (tr << 4) + l16;
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        const int32_t gm = m_base + kps::keel::gpu_compat::wmma_row_off(lhi, k);
        if (gm < M) {
          yr[static_cast<size_t>(gm) * static_cast<size_t>(N_pad) + out_n] = acc0[k];
        }
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 2) k_muse_exl3_wmma64_regb_l12_pair(
    const uint8_t* __restrict__ tiles0,
    const uint8_t* __restrict__ tiles1,
    const float2* __restrict__ cb_f32x2,
    const uint16_t* __restrict__ x_rot_f16_0,
    const uint16_t* __restrict__ x_rot_f16_1,
    float* __restrict__ y_rot_f32_0,
    float* __restrict__ y_rot_f32_1,
    int32_t M,
    int32_t N_pad0,
    int32_t N_pad1,
    int32_t K_pad,
    int32_t b_bits0,
    int32_t b_bits1) {
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * 64;
  const int32_t tiles_r0 = N_pad0 >> 4;
  const int32_t tiles_r1 = N_pad1 >> 4;
  const int32_t n_wg0 = (tiles_r0 + 3) >> 2;
  const int32_t n_wg1 = (tiles_r1 + 3) >> 2;
  const int32_t total_wg = n_wg0 + n_wg1;
  if (static_cast<int32_t>(blockIdx.x) >= total_wg || m_base >= M) return;

  __shared__ uint32_t s_cb12[4096];
  __shared__ uint4 sX[64][16];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint4* __restrict__ src4 =
      reinterpret_cast<const uint4*>(cb_f32x2 + muse_exl3::kExl3Cb12Fp16x2OffsetF2);
  uint4* dst4 = reinterpret_cast<uint4*>(s_cb12);
  for (int32_t i = tid; i < 1024; i += 128) dst4[i] = src4[i];

  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t m_rem = min(64, M - m_base);
  const int32_t n_ksup = K_pad >> 7;
  const size_t stride0 = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * b_bits0);
  const size_t stride1 = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * b_bits1);

  using kps::keel::gpu_compat::f32_vec8_t;
  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < total_wg;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const bool is_m0 = (wg_x < n_wg0);
    const int32_t local_wg = is_m0 ? wg_x : (wg_x - n_wg0);
    const int32_t tiles_r = is_m0 ? tiles_r0 : tiles_r1;
    const int32_t N_pad = is_m0 ? N_pad0 : N_pad1;
    const int32_t eb = is_m0 ? b_bits0 : b_bits1;
    const size_t row_ks_stride = is_m0 ? stride0 : stride1;
    const int32_t tr = (local_wg << 2) + wave;
    const uint8_t* row_ks =
        (tr < tiles_r) ? ((is_m0 ? tiles0 : tiles1) + static_cast<size_t>(tr) * row_ks_stride) : nullptr;
    const uint16_t* xr = is_m0 ? x_rot_f16_0 : x_rot_f16_1;
    float* yr = is_m0 ? y_rot_f32_0 : y_rot_f32_1;

    f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    muse_exl3_wmma64_regb_dispatch_l12<0, true>(
        row_ks, s_cb12, xr, sX, m_base, m_rem, K_pad, n_ksup, eb,
        tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);

    if (row_ks != nullptr) {
      muse_exl3_wmma64_regb_store4(
          yr, M, N_pad, m_base, m_rem, (tr << 4) + l16, lhi, acc0, acc1, acc2, acc3);
    }
  }
}

// ---------------------------------------------------------------------------
// 6. Output Split-K Sum + Pure Sylvester FWHT-128 + `svh` Sign + Unpad Slice + Strided Store.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void muse_exl3_unrot_y_impl(
    const float* __restrict__ y_rot_f32,
    const uint8_t* __restrict__ svh_bits,
    float* __restrict__ y_dst,
    int32_t M,
    int32_t logical_N,
    int32_t N_pad,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t add_res,
    int32_t k_splits) noexcept {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t blk = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || (blk << 7) >= N_pad) return;

  const int32_t n0 = (blk << 7) + (lane << 2);
  const size_t slice_stride = static_cast<size_t>(M) * static_cast<size_t>(N_pad);
  const float* base_ptr = y_rot_f32 + static_cast<size_t>(m) * static_cast<size_t>(N_pad) + n0;
  float4 v = *reinterpret_cast<const float4*>(base_ptr);
  for (int32_t s = 1; s < k_splits; ++s) {
    const float4 vs = *reinterpret_cast<const float4*>(base_ptr + static_cast<size_t>(s) * slice_stride);
    v.x += vs.x;
    v.y += vs.y;
    v.z += vs.z;
    v.w += vs.w;
  }

  muse_exl3_fwht128_wave32(v, lane);

  v.x *= muse_exl3_sign_at(svh_bits, n0 + 0);
  v.y *= muse_exl3_sign_at(svh_bits, n0 + 1);
  v.z *= muse_exl3_sign_at(svh_bits, n0 + 2);
  v.w *= muse_exl3_sign_at(svh_bits, n0 + 3);

  float* dst_row = y_dst + static_cast<size_t>(m) * static_cast<size_t>(dst_stride) + dst_col_off;
  if (n0 + 0 < logical_N) dst_row[n0 + 0] = add_res ? (dst_row[n0 + 0] + v.x) : v.x;
  if (n0 + 1 < logical_N) dst_row[n0 + 1] = add_res ? (dst_row[n0 + 1] + v.y) : v.y;
  if (n0 + 2 < logical_N) dst_row[n0 + 2] = add_res ? (dst_row[n0 + 2] + v.z) : v.z;
  if (n0 + 3 < logical_N) dst_row[n0 + 3] = add_res ? (dst_row[n0 + 3] + v.w) : v.w;
}

extern "C" __global__ void __launch_bounds__(256) k_muse_exl3_unrot_y(
    const float* __restrict__ y_rot_f32,
    const uint8_t* __restrict__ svh_bits,
    float* __restrict__ y_dst,
    int32_t M,
    int32_t logical_N,
    int32_t N_pad,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t add_res,
    int32_t k_splits) {
  muse_exl3_unrot_y_impl(y_rot_f32, svh_bits, y_dst, M, logical_N, N_pad,
                         dst_col_off, dst_stride, add_res, k_splits);
}

extern "C" __global__ void __launch_bounds__(256) k_muse_exl3_unrot_y_pair(
    const float* __restrict__ y_rot_f32_0,
    const float* __restrict__ y_rot_f32_1,
    const uint8_t* __restrict__ svh0_bits,
    const uint8_t* __restrict__ svh1_bits,
    float* __restrict__ y_dst,
    int32_t M,
    int32_t logical_N0,
    int32_t N_pad0,
    int32_t dst_col_off0,
    int32_t logical_N1,
    int32_t N_pad1,
    int32_t dst_col_off1,
    int32_t dst_stride,
    int32_t add_res) {
  if (blockIdx.z == 0u) {
    muse_exl3_unrot_y_impl(y_rot_f32_0, svh0_bits, y_dst, M, logical_N0, N_pad0,
                           dst_col_off0, dst_stride, add_res, 1);
  } else {
    muse_exl3_unrot_y_impl(y_rot_f32_1, svh1_bits, y_dst, M, logical_N1, N_pad1,
                           dst_col_off1, dst_stride, add_res, 1);
  }
}

extern "C" __global__ void __launch_bounds__(256) k_muse_copy_cols_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int32_t M,
    int32_t cols,
    int32_t dst_col_off,
    int32_t dst_stride) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || c >= cols) return;
  dst[static_cast<size_t>(m) * static_cast<size_t>(dst_stride) + dst_col_off + c] =
      src[static_cast<size_t>(m) * static_cast<size_t>(cols) + c];
}

// ===========================================================================
// Mix-A-I8 (`EXL3I8\0\0`, Zero-LUT 6-Field Weighted Irwin-Hall INT8 Trellis)
// Native `dot4_i8` (M=1, 1 KiB LDS) + `wmma_i32_16x16x16_iu8` (M>1, 8.25 KiB LDS).
// ===========================================================================

// Exact cross-platform integer pair decode matching Rust / CUDA / Metal bit-for-bit.
// Symmetric in [-119..+119], mean = 0, analytical variance = 1060.5 (std = 32.5653189759).
__device__ __forceinline__ uint32_t muse_exl3i8_decode_pair_u16(uint32_t idx12) noexcept {
  uint32_t h0 = ((idx12 & 0xFFFu) ^ 0xA53u) * 0x9E3779B1u;
  h0 ^= h0 >> 15u;
  h0 *= 0x85EBCA77u;
  const int32_t q0 =
      7 * static_cast<int32_t>((h0 & 7u) + ((h0 >> 3u) & 7u)) +
      6 * static_cast<int32_t>(((h0 >> 6u) & 7u) + ((h0 >> 9u) & 7u)) +
      4 * static_cast<int32_t>(((h0 >> 12u) & 7u) + ((h0 >> 15u) & 7u)) - 119;

  uint32_t h1 = ((idx12 & 0xFFFu) ^ 0x5CAu) * 0xC2B2AE3Du;
  h1 ^= h1 >> 15u;
  h1 *= 0x27D4EB2Fu;
  const int32_t q1 =
      7 * static_cast<int32_t>((h1 & 7u) + ((h1 >> 3u) & 7u)) +
      6 * static_cast<int32_t>(((h1 >> 6u) & 7u) + ((h1 >> 9u) & 7u)) +
      4 * static_cast<int32_t>(((h1 >> 12u) & 7u) + ((h1 >> 15u) & 7u)) - 119;

  return (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8u);
}

__device__ __forceinline__ void muse_exl3i8_decode_t4_i8x8(
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    uint32_t& w0, uint32_t& w1) noexcept {
  w0 = muse_exl3i8_decode_pair_u16(t0) | (muse_exl3i8_decode_pair_u16(t1) << 16u);
  w1 = muse_exl3i8_decode_pair_u16(t2) | (muse_exl3i8_decode_pair_u16(t3) << 16u);
}

__device__ __forceinline__ kps::keel::gpu_compat::i32_vec4_t muse_exl3i8_pack_bvec_w32(
    uint32_t w0, uint32_t w1, int32_t lhi) noexcept {
#if defined(ANNUL_AMD_GFX12) && ANNUL_AMD_GFX12
  (void)lhi;
  return {
      static_cast<int32_t>(w0),
      static_cast<int32_t>(w1),
      static_cast<int32_t>(w0),
      static_cast<int32_t>(w1),
  };
#else
  const uint32_t p0 = muse_exl3_swap_lane16(w0);
  const uint32_t p1 = muse_exl3_swap_lane16(w1);
  return {
      static_cast<int32_t>(lhi ? p0 : w0),
      static_cast<int32_t>(lhi ? p1 : w1),
      static_cast<int32_t>(lhi ? w0 : p0),
      static_cast<int32_t>(lhi ? w1 : p1),
  };
#endif
}

__device__ __forceinline__ void muse_exl3i8_quant_store_wave32(
    const float4& v,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_d,
    int32_t m,
    int32_t blk,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t lane) noexcept {
  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int32_t mask = 16; mask > 0; mask >>= 1) {
#if defined(__CUDACC__)
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, 32));
#else
    amax = fmaxf(amax, __shfl_xor(amax, mask, 32));
#endif
  }
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  if (lane == 0) {
    x_d[static_cast<size_t>(m) * static_cast<size_t>(n_ksup) + blk] = d;
  }
  const int32_t q0 = max(-127, min(127, __float2int_rn(v.x * inv_d)));
  const int32_t q1 = max(-127, min(127, __float2int_rn(v.y * inv_d)));
  const int32_t q2 = max(-127, min(127, __float2int_rn(v.z * inv_d)));
  const int32_t q3 = max(-127, min(127, __float2int_rn(v.w * inv_d)));
  const uint32_t pk =
      (static_cast<uint32_t>(q0) & 0xFFu) |
      ((static_cast<uint32_t>(q1) & 0xFFu) << 8u) |
      ((static_cast<uint32_t>(q2) & 0xFFu) << 16u) |
      ((static_cast<uint32_t>(q3) & 0xFFu) << 24u);
  *reinterpret_cast<uint32_t*>(
      x_q8 + static_cast<size_t>(m) * static_cast<size_t>(K_pad) + (blk << 7) + (lane << 2)) = pk;
}

extern "C" __global__ void __launch_bounds__(256) k_muse_exl3i8_prep_x(
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ suh_bits,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_d,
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
  v.x = (c0 + 0 < logical_K) ? (xm[c0 + 0] * muse_exl3_sign_at(suh_bits, c0 + 0)) : 0.0f;
  v.y = (c0 + 1 < logical_K) ? (xm[c0 + 1] * muse_exl3_sign_at(suh_bits, c0 + 1)) : 0.0f;
  v.z = (c0 + 2 < logical_K) ? (xm[c0 + 2] * muse_exl3_sign_at(suh_bits, c0 + 2)) : 0.0f;
  v.w = (c0 + 3 < logical_K) ? (xm[c0 + 3] * muse_exl3_sign_at(suh_bits, c0 + 3)) : 0.0f;

  muse_exl3_fwht128_wave32(v, lane);
  muse_exl3i8_quant_store_wave32(v, x_q8, x_d, m, blk, K_pad, K_pad >> 7, lane);
}

extern "C" __global__ void __launch_bounds__(256) k_muse_exl3i8_prep_x_pair(
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ suh0_bits,
    const uint8_t* __restrict__ suh1_bits,
    int8_t* __restrict__ x_q8_0,
    float* __restrict__ x_d_0,
    int8_t* __restrict__ x_q8_1,
    float* __restrict__ x_d_1,
    int32_t M,
    int32_t logical_K,
    int32_t K_pad) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t blk = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || (blk << 7) >= K_pad) return;

  const int32_t n_ksup = K_pad >> 7;
  const int32_t c0 = (blk << 7) + (lane << 2);
  const float* xm = x_f32 + static_cast<size_t>(m) * static_cast<size_t>(logical_K);
  float4 raw;
  raw.x = (c0 + 0 < logical_K) ? xm[c0 + 0] : 0.0f;
  raw.y = (c0 + 1 < logical_K) ? xm[c0 + 1] : 0.0f;
  raw.z = (c0 + 2 < logical_K) ? xm[c0 + 2] : 0.0f;
  raw.w = (c0 + 3 < logical_K) ? xm[c0 + 3] : 0.0f;

  float4 v0;
  v0.x = (c0 + 0 < logical_K) ? (raw.x * muse_exl3_sign_at(suh0_bits, c0 + 0)) : 0.0f;
  v0.y = (c0 + 1 < logical_K) ? (raw.y * muse_exl3_sign_at(suh0_bits, c0 + 1)) : 0.0f;
  v0.z = (c0 + 2 < logical_K) ? (raw.z * muse_exl3_sign_at(suh0_bits, c0 + 2)) : 0.0f;
  v0.w = (c0 + 3 < logical_K) ? (raw.w * muse_exl3_sign_at(suh0_bits, c0 + 3)) : 0.0f;
  muse_exl3_fwht128_wave32(v0, lane);
  muse_exl3i8_quant_store_wave32(v0, x_q8_0, x_d_0, m, blk, K_pad, n_ksup, lane);

  if (x_q8_1 == nullptr || x_d_1 == nullptr) return;
  const uint4 s0 = *reinterpret_cast<const uint4*>(suh0_bits + (blk << 4));
  const uint4 s1 = *reinterpret_cast<const uint4*>(suh1_bits + (blk << 4));
  if (s0.x == s1.x && s0.y == s1.y && s0.z == s1.z && s0.w == s1.w) {
    muse_exl3i8_quant_store_wave32(v0, x_q8_1, x_d_1, m, blk, K_pad, n_ksup, lane);
    return;
  }
  float4 v1;
  v1.x = (c0 + 0 < logical_K) ? (raw.x * muse_exl3_sign_at(suh1_bits, c0 + 0)) : 0.0f;
  v1.y = (c0 + 1 < logical_K) ? (raw.y * muse_exl3_sign_at(suh1_bits, c0 + 1)) : 0.0f;
  v1.z = (c0 + 2 < logical_K) ? (raw.z * muse_exl3_sign_at(suh1_bits, c0 + 2)) : 0.0f;
  v1.w = (c0 + 3 < logical_K) ? (raw.w * muse_exl3_sign_at(suh1_bits, c0 + 3)) : 0.0f;
  muse_exl3_fwht128_wave32(v1, lane);
  muse_exl3i8_quant_store_wave32(v1, x_q8_1, x_d_1, m, blk, K_pad, n_ksup, lane);
}

extern "C" __global__ void __launch_bounds__(256) k_muse_exl3i8_swiglu_prep_x(
    const float* __restrict__ gu,
    const uint8_t* __restrict__ suh_bits,
    float* __restrict__ out_sw_f32,
    int8_t* __restrict__ x_q8,
    float* __restrict__ x_d,
    int32_t M,
    int32_t logical_H,
    int32_t H_pad) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t blk = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || (blk << 7) >= H_pad) return;

  const int32_t c0 = (blk << 7) + (lane << 2);
  const float* row = gu + static_cast<size_t>(m) * static_cast<size_t>(2 * logical_H);
  float4 sw = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (c0 + 3 < logical_H) {
    const float4 g = *reinterpret_cast<const float4*>(row + c0);
    const float4 u = *reinterpret_cast<const float4*>(row + logical_H + c0);
    sw.x = muse_silu(g.x) * u.x;
    sw.y = muse_silu(g.y) * u.y;
    sw.z = muse_silu(g.z) * u.z;
    sw.w = muse_silu(g.w) * u.w;
    if (out_sw_f32 != nullptr) {
      *reinterpret_cast<float4*>(
          out_sw_f32 + static_cast<size_t>(m) * static_cast<size_t>(logical_H) + c0) = sw;
    }
  } else {
    float* sw_row = out_sw_f32 ? (out_sw_f32 + static_cast<size_t>(m) * static_cast<size_t>(logical_H)) : nullptr;
    if (c0 + 0 < logical_H) { sw.x = muse_silu(row[c0 + 0]) * row[logical_H + c0 + 0]; if (sw_row) sw_row[c0 + 0] = sw.x; }
    if (c0 + 1 < logical_H) { sw.y = muse_silu(row[c0 + 1]) * row[logical_H + c0 + 1]; if (sw_row) sw_row[c0 + 1] = sw.y; }
    if (c0 + 2 < logical_H) { sw.z = muse_silu(row[c0 + 2]) * row[logical_H + c0 + 2]; if (sw_row) sw_row[c0 + 2] = sw.z; }
    if (c0 + 3 < logical_H) { sw.w = muse_silu(row[c0 + 3]) * row[logical_H + c0 + 3]; if (sw_row) sw_row[c0 + 3] = sw.w; }
  }

  float4 v;
  v.x = (c0 + 0 < logical_H) ? (sw.x * muse_exl3_sign_at(suh_bits, c0 + 0)) : 0.0f;
  v.y = (c0 + 1 < logical_H) ? (sw.y * muse_exl3_sign_at(suh_bits, c0 + 1)) : 0.0f;
  v.z = (c0 + 2 < logical_H) ? (sw.z * muse_exl3_sign_at(suh_bits, c0 + 2)) : 0.0f;
  v.w = (c0 + 3 < logical_H) ? (sw.w * muse_exl3_sign_at(suh_bits, c0 + 3)) : 0.0f;

  muse_exl3_fwht128_wave32(v, lane);
  muse_exl3i8_quant_store_wave32(v, x_q8, x_d, m, blk, H_pad, H_pad >> 7, lane);
}

// ---------------------------------------------------------------------------
// EXL3I8 M=1 GEMV: Zero LUT LDS (`1 KiB` total `s_part[8][32]`), `dot4_i8` (`sudot4`/`__dp4a`).
// ---------------------------------------------------------------------------
template <int B_BITS, int S>
__device__ __forceinline__ void muse_exl3i8_gemv_tile(
    const Exl3KSupWords<B_BITS>& kw,
    const uint2& xq,
    int32_t lhi,
    int32_t prev_hw_lane,
    int32_t& iz) noexcept {
  const uint32_t curr_msb = muse_exl3_extract_tile_msb<B_BITS, S>(kw.pw);
  const uint32_t prev_msb = muse_exl3_prev_chunk_msb(curr_msb, lhi, prev_hw_lane);
  uint32_t t0, t1, t2, t3;
  muse_exl3_unpack_msb_trans4<B_BITS, 12>(prev_msb, curr_msb, 12, t0, t1, t2, t3);
  uint32_t w0, w1;
  muse_exl3i8_decode_t4_i8x8(t0, t1, t2, t3, w0, w1);
  iz = kps::keel::gpu_compat::dot4_i8(w0, xq.x, iz);
  iz = kps::keel::gpu_compat::dot4_i8(w1, xq.y, iz);
}

template <int B_BITS>
__device__ __forceinline__ void muse_exl3i8_gemv_m1_2row_ksup(
    const uint8_t* __restrict__ row_ks0,
    const uint8_t* __restrict__ row_ks1,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_d,
    int32_t n_ksup,
    int32_t wave,
    int32_t lane,
    int32_t lhi,
    int32_t prev_hw_lane,
    int32_t half_col,
    float& acc0,
    float& acc1) noexcept {
  constexpr size_t kSupBytes = static_cast<size_t>(16 + 128 * B_BITS);
  acc0 = 0.0f;
  acc1 = 0.0f;
  if (wave >= n_ksup) return;

  Exl3KSupWords<B_BITS> kw0 =
      muse_exl3_load_ksup<B_BITS, true>(row_ks0 + static_cast<size_t>(wave) * kSupBytes, lane);
  Exl3KSupWords<B_BITS> kw1{};
  if (row_ks1 != nullptr) {
    kw1 = muse_exl3_load_ksup<B_BITS, true>(row_ks1 + static_cast<size_t>(wave) * kSupBytes, lane);
  }

#pragma unroll 1
  for (int32_t ks = wave; ks < n_ksup; ks += 8) {
    const Exl3KSupWords<B_BITS> cur0 = kw0;
    const Exl3KSupWords<B_BITS> cur1 = kw1;
    if (ks + 8 < n_ksup) {
      kw0 = muse_exl3_load_ksup<B_BITS, true>(row_ks0 + static_cast<size_t>(ks + 8) * kSupBytes, lane);
      if (row_ks1 != nullptr) {
        kw1 = muse_exl3_load_ksup<B_BITS, true>(row_ks1 + static_cast<size_t>(ks + 8) * kSupBytes, lane);
      }
    }
    const float xd_ks = x_d[ks];
    const float d0 = __uint_as_float(cur0.sc_vec.x);
    const float d1 = (row_ks1 != nullptr) ? __uint_as_float(cur1.sc_vec.x) : 0.0f;
    if (d0 == 0.0f && d1 == 0.0f) continue;

    const int8_t* x_base = x_q8 + (ks << 7) + half_col;
    const uint2 x0 = *reinterpret_cast<const uint2*>(x_base + 0 * 16);
    const uint2 x1 = *reinterpret_cast<const uint2*>(x_base + 1 * 16);
    const uint2 x2 = *reinterpret_cast<const uint2*>(x_base + 2 * 16);
    const uint2 x3 = *reinterpret_cast<const uint2*>(x_base + 3 * 16);
    const uint2 x4 = *reinterpret_cast<const uint2*>(x_base + 4 * 16);
    const uint2 x5 = *reinterpret_cast<const uint2*>(x_base + 5 * 16);
    const uint2 x6 = *reinterpret_cast<const uint2*>(x_base + 6 * 16);
    const uint2 x7 = *reinterpret_cast<const uint2*>(x_base + 7 * 16);

    if (d0 != 0.0f) {
      int32_t iz0 = 0;
      muse_exl3i8_gemv_tile<B_BITS, 0>(cur0, x0, lhi, prev_hw_lane, iz0);
      muse_exl3i8_gemv_tile<B_BITS, 1>(cur0, x1, lhi, prev_hw_lane, iz0);
      muse_exl3i8_gemv_tile<B_BITS, 2>(cur0, x2, lhi, prev_hw_lane, iz0);
      muse_exl3i8_gemv_tile<B_BITS, 3>(cur0, x3, lhi, prev_hw_lane, iz0);
      muse_exl3i8_gemv_tile<B_BITS, 4>(cur0, x4, lhi, prev_hw_lane, iz0);
      muse_exl3i8_gemv_tile<B_BITS, 5>(cur0, x5, lhi, prev_hw_lane, iz0);
      muse_exl3i8_gemv_tile<B_BITS, 6>(cur0, x6, lhi, prev_hw_lane, iz0);
      muse_exl3i8_gemv_tile<B_BITS, 7>(cur0, x7, lhi, prev_hw_lane, iz0);
      acc0 = fmaf(d0 * xd_ks, static_cast<float>(iz0), acc0);
    }
    if (d1 != 0.0f) {
      int32_t iz1 = 0;
      muse_exl3i8_gemv_tile<B_BITS, 0>(cur1, x0, lhi, prev_hw_lane, iz1);
      muse_exl3i8_gemv_tile<B_BITS, 1>(cur1, x1, lhi, prev_hw_lane, iz1);
      muse_exl3i8_gemv_tile<B_BITS, 2>(cur1, x2, lhi, prev_hw_lane, iz1);
      muse_exl3i8_gemv_tile<B_BITS, 3>(cur1, x3, lhi, prev_hw_lane, iz1);
      muse_exl3i8_gemv_tile<B_BITS, 4>(cur1, x4, lhi, prev_hw_lane, iz1);
      muse_exl3i8_gemv_tile<B_BITS, 5>(cur1, x5, lhi, prev_hw_lane, iz1);
      muse_exl3i8_gemv_tile<B_BITS, 6>(cur1, x6, lhi, prev_hw_lane, iz1);
      muse_exl3i8_gemv_tile<B_BITS, 7>(cur1, x7, lhi, prev_hw_lane, iz1);
      acc1 = fmaf(d1 * xd_ks, static_cast<float>(iz1), acc1);
    }
  }
}

template <int FIXED_B>
__device__ __forceinline__ void muse_exl3i8_gemv_m1_dispatch(
    const uint8_t* __restrict__ row_ks0,
    const uint8_t* __restrict__ row_ks1,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_d,
    int32_t n_ksup,
    int32_t b_bits,
    int32_t wave,
    int32_t lane,
    int32_t lhi,
    int32_t prev_hw_lane,
    int32_t half_col,
    float& acc0,
    float& acc1) noexcept {
  if constexpr (FIXED_B > 0) {
    (void)b_bits;
    muse_exl3i8_gemv_m1_2row_ksup<FIXED_B>(
        row_ks0, row_ks1, x_q8, x_d, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1);
  } else {
    switch (b_bits) {
      case 4: muse_exl3i8_gemv_m1_2row_ksup<4>(row_ks0, row_ks1, x_q8, x_d, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
      case 5: muse_exl3i8_gemv_m1_2row_ksup<5>(row_ks0, row_ks1, x_q8, x_d, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
      case 6: muse_exl3i8_gemv_m1_2row_ksup<6>(row_ks0, row_ks1, x_q8, x_d, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
      case 7: muse_exl3i8_gemv_m1_2row_ksup<7>(row_ks0, row_ks1, x_q8, x_d, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
      default: muse_exl3i8_gemv_m1_2row_ksup<8>(row_ks0, row_ks1, x_q8, x_d, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
    }
  }
}

template <int FIXED_B>
__device__ __forceinline__ void muse_exl3i8_gemv_m1_entry(
    const uint8_t* __restrict__ tiles,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_d,
    float* __restrict__ y_rot_f32,
    int32_t N_pad,
    int32_t K_pad,
    int32_t b_bits) noexcept {
  const int32_t tiles_r = N_pad >> 4;
  const int32_t num_wg_x = (tiles_r + 1) >> 1;
  if (static_cast<int32_t>(blockIdx.x) >= num_wg_x) return;

  __shared__ float s_part[8][32];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t half_col = lhi << 3;
  const int32_t n_ksup = K_pad >> 7;
  const int32_t eb = (FIXED_B > 0) ? FIXED_B : b_bits;
  const size_t row_ks_stride = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * eb);

  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr0 = wg_x << 1;
    const int32_t tr1 = tr0 + 1;
    const uint8_t* row_ks0 = tiles + static_cast<size_t>(tr0) * row_ks_stride;
    const uint8_t* row_ks1 = (tr1 < tiles_r) ? (row_ks0 + row_ks_stride) : nullptr;
    float acc0 = 0.0f, acc1 = 0.0f;
    muse_exl3i8_gemv_m1_dispatch<FIXED_B>(
        row_ks0, row_ks1, x_q8, x_d, n_ksup, b_bits, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1);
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
    if (tid < 32 && ((tr0 << 4) + tid) < N_pad) {
      y_rot_f32[(tr0 << 4) + tid] =
          s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] +
          s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid];
    }
    if (wg_x + static_cast<int32_t>(gridDim.x) < num_wg_x) __syncthreads();
  }
}

#define ANNUL_DEFINE_EXL3I8_GEMV_M1(NAME, BVAL) \
  extern "C" __global__ void __launch_bounds__(256, 3) NAME( \
      const uint8_t* __restrict__ tiles, \
      const int8_t* __restrict__ x_q8, \
      const float* __restrict__ x_d, \
      float* __restrict__ y_rot_f32, \
      int32_t N_pad, int32_t K_pad, int32_t b_bits) { \
    muse_exl3i8_gemv_m1_entry<BVAL>(tiles, x_q8, x_d, y_rot_f32, N_pad, K_pad, b_bits); \
  }

ANNUL_DEFINE_EXL3I8_GEMV_M1(k_muse_exl3i8_b4_gemv_m1, 4)
ANNUL_DEFINE_EXL3I8_GEMV_M1(k_muse_exl3i8_b5_gemv_m1, 5)
ANNUL_DEFINE_EXL3I8_GEMV_M1(k_muse_exl3i8_b6_gemv_m1, 6)
ANNUL_DEFINE_EXL3I8_GEMV_M1(k_muse_exl3i8_b7_gemv_m1, 7)
ANNUL_DEFINE_EXL3I8_GEMV_M1(k_muse_exl3i8_b8_gemv_m1, 8)
ANNUL_DEFINE_EXL3I8_GEMV_M1(k_muse_exl3i8_gemv_m1, 0)

#undef ANNUL_DEFINE_EXL3I8_GEMV_M1

// ---------------------------------------------------------------------------
// EXL3I8 WMMA16 (`2 <= M <= 16`, `2.06 KiB` LDS) & WMMA64-RegB (`M > 16`, `8.25 KiB` LDS):
//   Native `wmma_i32_16x16x16_iu8<true, true, false>` (2x FP16 WMMA TOPS on gfx1151!).
// ---------------------------------------------------------------------------
template <int B_BITS, int S, int M_TILES>
__device__ __forceinline__ void muse_exl3i8_wmma_tile(
    const Exl3KSupWords<B_BITS>& kw,
    const uint4 (*sXq)[8],
    int32_t m_rem,
    int32_t l16,
    int32_t lhi,
    int32_t prev_hw_lane,
    kps::keel::gpu_compat::i32_vec8_t& iacc0,
    kps::keel::gpu_compat::i32_vec8_t& iacc1,
    kps::keel::gpu_compat::i32_vec8_t& iacc2,
    kps::keel::gpu_compat::i32_vec8_t& iacc3) noexcept {
  using kps::keel::gpu_compat::i32_vec4_t;
  const uint32_t curr_msb = muse_exl3_extract_tile_msb<B_BITS, S>(kw.pw);
  const uint32_t prev_msb = muse_exl3_prev_chunk_msb(curr_msb, lhi, prev_hw_lane);
  uint32_t t0, t1, t2, t3;
  muse_exl3_unpack_msb_trans4<B_BITS, 12>(prev_msb, curr_msb, 12, t0, t1, t2, t3);
  uint32_t w0, w1;
  muse_exl3i8_decode_t4_i8x8(t0, t1, t2, t3, w0, w1);
  const i32_vec4_t b_vec = muse_exl3i8_pack_bvec_w32(w0, w1, lhi);
  const int32_t col = S ^ (l16 & 7);
  {
    const uint4 u = sXq[l16][col];
    const i32_vec4_t a0 = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                           static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
    iacc0 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b_vec, iacc0);
  }
  if constexpr (M_TILES >= 2) {
    if (m_rem > 16) {
      const uint4 u = sXq[16 + l16][col];
      const i32_vec4_t a1 = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                             static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
      iacc1 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b_vec, iacc1);
    }
  }
  if constexpr (M_TILES >= 4) {
    if (m_rem > 32) {
      const uint4 u = sXq[32 + l16][col];
      const i32_vec4_t a2 = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                             static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
      iacc2 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a2, b_vec, iacc2);
    }
    if (m_rem > 48) {
      const uint4 u = sXq[48 + l16][col];
      const i32_vec4_t a3 = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                             static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
      iacc3 = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a3, b_vec, iacc3);
    }
  }
}

__device__ __forceinline__ void muse_exl3i8_rescale_tile(
    float d_ksup,
    const float* __restrict__ sXd,
    int32_t m_off,
    int32_t lhi,
    const kps::keel::gpu_compat::i32_vec8_t& iacc,
    kps::keel::gpu_compat::f32_vec8_t& acc) noexcept {
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    const float s = d_ksup * sXd[m_off + kps::keel::gpu_compat::wmma_row_off(lhi, k)];
    acc[k] = fmaf(s, static_cast<float>(iacc[k]), acc[k]);
  }
}

template <int B_BITS, int M_TILES>
__device__ __forceinline__ void muse_exl3i8_wmma_ksup_body(
    const uint8_t* __restrict__ row_ks,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_d,
    uint4 (*sXq)[8],
    float* __restrict__ sXd,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t tid,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    int32_t prev_hw_lane,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3) noexcept {
  constexpr size_t kSupBytes = static_cast<size_t>(16 + 128 * B_BITS);
  constexpr int32_t kMRows = M_TILES * 16;
  constexpr int32_t kLoadIters = kMRows / 16;
  const int32_t c8 = tid & 7;
  const int32_t mr0 = tid >> 3;
  const bool has_row = (row_ks != nullptr);

  Exl3KSupWords<B_BITS> kw{};
  if (has_row && n_ksup > 0) {
    kw = muse_exl3_load_ksup<B_BITS, true>(row_ks, lane);
  }

#pragma unroll 1
  for (int32_t ks = 0; ks < n_ksup; ++ks) {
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
      sXd[tid] = (tid < m_rem)
          ? x_d[static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_ksup) + ks]
          : 0.0f;
    }
    __syncthreads();

    const Exl3KSupWords<B_BITS> cur = kw;
    if (has_row && ks + 1 < n_ksup) {
      kw = muse_exl3_load_ksup<B_BITS, true>(row_ks + static_cast<size_t>(ks + 1) * kSupBytes, lane);
    }

    if (has_row) {
      const float d_ksup = __uint_as_float(cur.sc_vec.x);
      if (d_ksup != 0.0f) {
        using kps::keel::gpu_compat::i32_vec8_t;
        i32_vec8_t iacc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32_vec8_t iacc1 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32_vec8_t iacc2 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32_vec8_t iacc3 = {0, 0, 0, 0, 0, 0, 0, 0};
        muse_exl3i8_wmma_tile<B_BITS, 0, M_TILES>(cur, sXq, m_rem, l16, lhi, prev_hw_lane, iacc0, iacc1, iacc2, iacc3);
        muse_exl3i8_wmma_tile<B_BITS, 1, M_TILES>(cur, sXq, m_rem, l16, lhi, prev_hw_lane, iacc0, iacc1, iacc2, iacc3);
        muse_exl3i8_wmma_tile<B_BITS, 2, M_TILES>(cur, sXq, m_rem, l16, lhi, prev_hw_lane, iacc0, iacc1, iacc2, iacc3);
        muse_exl3i8_wmma_tile<B_BITS, 3, M_TILES>(cur, sXq, m_rem, l16, lhi, prev_hw_lane, iacc0, iacc1, iacc2, iacc3);
        muse_exl3i8_wmma_tile<B_BITS, 4, M_TILES>(cur, sXq, m_rem, l16, lhi, prev_hw_lane, iacc0, iacc1, iacc2, iacc3);
        muse_exl3i8_wmma_tile<B_BITS, 5, M_TILES>(cur, sXq, m_rem, l16, lhi, prev_hw_lane, iacc0, iacc1, iacc2, iacc3);
        muse_exl3i8_wmma_tile<B_BITS, 6, M_TILES>(cur, sXq, m_rem, l16, lhi, prev_hw_lane, iacc0, iacc1, iacc2, iacc3);
        muse_exl3i8_wmma_tile<B_BITS, 7, M_TILES>(cur, sXq, m_rem, l16, lhi, prev_hw_lane, iacc0, iacc1, iacc2, iacc3);
        muse_exl3i8_rescale_tile(d_ksup, sXd, 0, lhi, iacc0, acc0);
        if constexpr (M_TILES >= 2) {
          if (m_rem > 16) muse_exl3i8_rescale_tile(d_ksup, sXd, 16, lhi, iacc1, acc1);
        }
        if constexpr (M_TILES >= 4) {
          if (m_rem > 32) muse_exl3i8_rescale_tile(d_ksup, sXd, 32, lhi, iacc2, acc2);
          if (m_rem > 48) muse_exl3i8_rescale_tile(d_ksup, sXd, 48, lhi, iacc3, acc3);
        }
      }
    }
    __syncthreads();
  }
}

template <int FIXED_B, int M_TILES>
__device__ __forceinline__ void muse_exl3i8_wmma_dispatch(
    const uint8_t* __restrict__ row_ks,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_d,
    uint4 (*sXq)[8],
    float* __restrict__ sXd,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t b_bits,
    int32_t tid,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    int32_t prev_hw_lane,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3) noexcept {
  if constexpr (FIXED_B > 0) {
    (void)b_bits;
    muse_exl3i8_wmma_ksup_body<FIXED_B, M_TILES>(
        row_ks, x_q8, x_d, sXq, sXd, m_base, m_rem, K_pad, n_ksup,
        tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);
  } else {
    switch (b_bits) {
      case 4: muse_exl3i8_wmma_ksup_body<4, M_TILES>(row_ks, x_q8, x_d, sXq, sXd, m_base, m_rem, K_pad, n_ksup, tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3); break;
      case 5: muse_exl3i8_wmma_ksup_body<5, M_TILES>(row_ks, x_q8, x_d, sXq, sXd, m_base, m_rem, K_pad, n_ksup, tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3); break;
      case 6: muse_exl3i8_wmma_ksup_body<6, M_TILES>(row_ks, x_q8, x_d, sXq, sXd, m_base, m_rem, K_pad, n_ksup, tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3); break;
      case 7: muse_exl3i8_wmma_ksup_body<7, M_TILES>(row_ks, x_q8, x_d, sXq, sXd, m_base, m_rem, K_pad, n_ksup, tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3); break;
      default: muse_exl3i8_wmma_ksup_body<8, M_TILES>(row_ks, x_q8, x_d, sXq, sXd, m_base, m_rem, K_pad, n_ksup, tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3); break;
    }
  }
}

template <int FIXED_B, int M_TILES>
__device__ __forceinline__ void muse_exl3i8_wmma_entry(
    const uint8_t* __restrict__ tiles,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_d,
    float* __restrict__ y_rot_f32,
    int32_t M,
    int32_t N_pad,
    int32_t K_pad,
    int32_t b_bits) noexcept {
  constexpr int32_t kMRows = M_TILES * 16;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kMRows;
  const int32_t tiles_r = N_pad >> 4;
  const int32_t num_wg_x = (tiles_r + 3) >> 2;
  if (static_cast<int32_t>(blockIdx.x) >= num_wg_x || m_base >= M) return;

  __shared__ uint4 sXq[kMRows][8];
  __shared__ float sXd[kMRows];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t m_rem = min(kMRows, M - m_base);
  const int32_t n_ksup = K_pad >> 7;
  const int32_t eb = (FIXED_B > 0) ? FIXED_B : b_bits;
  const size_t row_ks_stride = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * eb);

  // Non-persistent 1 WG per tile: EXL3I8 has zero codebook LDS to amortize.
  const int32_t tr = (static_cast<int32_t>(blockIdx.x) << 2) + wave;
  const uint8_t* row_ks =
      (tr < tiles_r) ? (tiles + static_cast<size_t>(tr) * row_ks_stride) : nullptr;
  using kps::keel::gpu_compat::f32_vec8_t;
  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  muse_exl3i8_wmma_dispatch<FIXED_B, M_TILES>(
      row_ks, x_q8, x_d, sXq, sXd, m_base, m_rem, K_pad, n_ksup, b_bits,
      tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);
  if (row_ks != nullptr) {
    const int32_t out_n = (tr << 4) + l16;
    if (out_n < N_pad) {
      muse_exl3_wmma64_regb_store_tile(y_rot_f32, M, N_pad, m_base, 0, out_n, lhi, acc0);
      if constexpr (M_TILES >= 2) {
        if (m_rem > 16) muse_exl3_wmma64_regb_store_tile(y_rot_f32, M, N_pad, m_base, 16, out_n, lhi, acc1);
      }
      if constexpr (M_TILES >= 4) {
        if (m_rem > 32) muse_exl3_wmma64_regb_store_tile(y_rot_f32, M, N_pad, m_base, 32, out_n, lhi, acc2);
        if (m_rem > 48) muse_exl3_wmma64_regb_store_tile(y_rot_f32, M, N_pad, m_base, 48, out_n, lhi, acc3);
      }
    }
  }
}

#define ANNUL_DEFINE_EXL3I8_WMMA16(NAME, BVAL) \
  extern "C" __global__ void __launch_bounds__(128, 4) NAME( \
      const uint8_t* __restrict__ tiles, \
      const int8_t* __restrict__ x_q8, \
      const float* __restrict__ x_d, \
      float* __restrict__ y_rot_f32, \
      int32_t M, int32_t N_pad, int32_t K_pad, int32_t b_bits) { \
    muse_exl3i8_wmma_entry<BVAL, 1>(tiles, x_q8, x_d, y_rot_f32, M, N_pad, K_pad, b_bits); \
  }

#define ANNUL_DEFINE_EXL3I8_WMMA32_REGB(NAME, BVAL) \
  extern "C" __global__ void __launch_bounds__(128, 4) NAME( \
      const uint8_t* __restrict__ tiles, \
      const int8_t* __restrict__ x_q8, \
      const float* __restrict__ x_d, \
      float* __restrict__ y_rot_f32, \
      int32_t M, int32_t N_pad, int32_t K_pad, int32_t b_bits) { \
    muse_exl3i8_wmma_entry<BVAL, 2>(tiles, x_q8, x_d, y_rot_f32, M, N_pad, K_pad, b_bits); \
  }

#define ANNUL_DEFINE_EXL3I8_WMMA64_REGB(NAME, BVAL) \
  extern "C" __global__ void __launch_bounds__(128, 4) NAME( \
      const uint8_t* __restrict__ tiles, \
      const int8_t* __restrict__ x_q8, \
      const float* __restrict__ x_d, \
      float* __restrict__ y_rot_f32, \
      int32_t M, int32_t N_pad, int32_t K_pad, int32_t b_bits) { \
    muse_exl3i8_wmma_entry<BVAL, 4>(tiles, x_q8, x_d, y_rot_f32, M, N_pad, K_pad, b_bits); \
  }

ANNUL_DEFINE_EXL3I8_WMMA16(k_muse_exl3i8_b4_wmma16, 4)
ANNUL_DEFINE_EXL3I8_WMMA16(k_muse_exl3i8_b5_wmma16, 5)
ANNUL_DEFINE_EXL3I8_WMMA16(k_muse_exl3i8_b6_wmma16, 6)
ANNUL_DEFINE_EXL3I8_WMMA16(k_muse_exl3i8_b7_wmma16, 7)
ANNUL_DEFINE_EXL3I8_WMMA16(k_muse_exl3i8_b8_wmma16, 8)
ANNUL_DEFINE_EXL3I8_WMMA16(k_muse_exl3i8_wmma16, 0)

ANNUL_DEFINE_EXL3I8_WMMA32_REGB(k_muse_exl3i8_b4_wmma32_regb, 4)
ANNUL_DEFINE_EXL3I8_WMMA32_REGB(k_muse_exl3i8_b5_wmma32_regb, 5)
ANNUL_DEFINE_EXL3I8_WMMA32_REGB(k_muse_exl3i8_b6_wmma32_regb, 6)
ANNUL_DEFINE_EXL3I8_WMMA32_REGB(k_muse_exl3i8_b7_wmma32_regb, 7)
ANNUL_DEFINE_EXL3I8_WMMA32_REGB(k_muse_exl3i8_b8_wmma32_regb, 8)
ANNUL_DEFINE_EXL3I8_WMMA32_REGB(k_muse_exl3i8_wmma32_regb, 0)

ANNUL_DEFINE_EXL3I8_WMMA64_REGB(k_muse_exl3i8_b4_wmma64_regb, 4)
ANNUL_DEFINE_EXL3I8_WMMA64_REGB(k_muse_exl3i8_b5_wmma64_regb, 5)
ANNUL_DEFINE_EXL3I8_WMMA64_REGB(k_muse_exl3i8_b6_wmma64_regb, 6)
ANNUL_DEFINE_EXL3I8_WMMA64_REGB(k_muse_exl3i8_b7_wmma64_regb, 7)
ANNUL_DEFINE_EXL3I8_WMMA64_REGB(k_muse_exl3i8_b8_wmma64_regb, 8)
ANNUL_DEFINE_EXL3I8_WMMA64_REGB(k_muse_exl3i8_wmma64_regb, 0)

#undef ANNUL_DEFINE_EXL3I8_WMMA16
#undef ANNUL_DEFINE_EXL3I8_WMMA32_REGB
#undef ANNUL_DEFINE_EXL3I8_WMMA64_REGB

// ---------------------------------------------------------------------------
// EXL3I8 Fused Pair GEMV / WMMA16 / WMMA64-RegB Kernels
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 3) k_muse_exl3i8_gemv_m1_pair(
    const uint8_t* __restrict__ tiles0,
    const uint8_t* __restrict__ tiles1,
    const int8_t* __restrict__ x_q8_0,
    const float* __restrict__ x_d_0,
    const int8_t* __restrict__ x_q8_1,
    const float* __restrict__ x_d_1,
    float* __restrict__ y_rot_f32_0,
    float* __restrict__ y_rot_f32_1,
    int32_t N_pad0,
    int32_t N_pad1,
    int32_t K_pad,
    int32_t b_bits0,
    int32_t b_bits1) {
  const int32_t tiles_r0 = N_pad0 >> 4;
  const int32_t tiles_r1 = N_pad1 >> 4;
  const int32_t n_wg0 = (tiles_r0 + 1) >> 1;
  const int32_t n_wg1 = (tiles_r1 + 1) >> 1;
  const int32_t total_wg = n_wg0 + n_wg1;
  if (static_cast<int32_t>(blockIdx.x) >= total_wg) return;

  __shared__ float s_part[8][32];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t half_col = lhi << 3;
  const int32_t n_ksup = K_pad >> 7;
  const size_t stride0 = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * b_bits0);
  const size_t stride1 = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * b_bits1);

  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < total_wg;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const bool is_m0 = (wg_x < n_wg0);
    const int32_t tr0 = (is_m0 ? wg_x : (wg_x - n_wg0)) << 1;
    const int32_t tr1 = tr0 + 1;
    const int32_t tiles_r = is_m0 ? tiles_r0 : tiles_r1;
    const int32_t N_pad = is_m0 ? N_pad0 : N_pad1;
    const int32_t eb = is_m0 ? b_bits0 : b_bits1;
    const size_t row_ks_stride = is_m0 ? stride0 : stride1;
    const uint8_t* row_ks0 = (is_m0 ? tiles0 : tiles1) + static_cast<size_t>(tr0) * row_ks_stride;
    const uint8_t* row_ks1 = (tr1 < tiles_r) ? (row_ks0 + row_ks_stride) : nullptr;
    const int8_t* xq = is_m0 ? x_q8_0 : x_q8_1;
    const float* xd = is_m0 ? x_d_0 : x_d_1;
    float* yr = is_m0 ? y_rot_f32_0 : y_rot_f32_1;

    float acc0 = 0.0f, acc1 = 0.0f;
    muse_exl3i8_gemv_m1_dispatch<0>(
        row_ks0, row_ks1, xq, xd, n_ksup, eb, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1);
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
    if (tid < 32 && ((tr0 << 4) + tid) < N_pad) {
      yr[(tr0 << 4) + tid] =
          s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] +
          s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid];
    }
    if (wg_x + static_cast<int32_t>(gridDim.x) < total_wg) __syncthreads();
  }
}

template <int M_TILES>
__device__ __forceinline__ void muse_exl3i8_wmma_pair_entry(
    const uint8_t* __restrict__ tiles0,
    const uint8_t* __restrict__ tiles1,
    const int8_t* __restrict__ x_q8_0,
    const float* __restrict__ x_d_0,
    const int8_t* __restrict__ x_q8_1,
    const float* __restrict__ x_d_1,
    float* __restrict__ y_rot_f32_0,
    float* __restrict__ y_rot_f32_1,
    int32_t M,
    int32_t N_pad0,
    int32_t N_pad1,
    int32_t K_pad,
    int32_t b_bits0,
    int32_t b_bits1) noexcept {
  constexpr int32_t kMRows = M_TILES * 16;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kMRows;
  const int32_t tiles_r0 = N_pad0 >> 4;
  const int32_t tiles_r1 = N_pad1 >> 4;
  const int32_t n_wg0 = (tiles_r0 + 3) >> 2;
  const int32_t n_wg1 = (tiles_r1 + 3) >> 2;
  const int32_t total_wg = n_wg0 + n_wg1;
  if (static_cast<int32_t>(blockIdx.x) >= total_wg || m_base >= M) return;

  __shared__ uint4 sXq[kMRows][8];
  __shared__ float sXd[kMRows];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t m_rem = min(kMRows, M - m_base);
  const int32_t n_ksup = K_pad >> 7;

  // Non-persistent 1 WG per tile: EXL3I8 has zero codebook LDS to amortize, and dropping
  // the outer wg_x loop lets all pair pointers/dims die before the ks loop (0 SGPR spills!).
  const int32_t wg_x = static_cast<int32_t>(blockIdx.x);
  const bool is_m0 = (wg_x < n_wg0);
  const int32_t local_wg = is_m0 ? wg_x : (wg_x - n_wg0);
  const int32_t tiles_r = is_m0 ? tiles_r0 : tiles_r1;
  const int32_t N_pad = is_m0 ? N_pad0 : N_pad1;
  const int32_t eb = is_m0 ? b_bits0 : b_bits1;
  const size_t row_ks_stride = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * eb);
  const int32_t tr = (local_wg << 2) + wave;
  const uint8_t* row_ks =
      (tr < tiles_r) ? ((is_m0 ? tiles0 : tiles1) + static_cast<size_t>(tr) * row_ks_stride) : nullptr;
  const int8_t* xq = is_m0 ? x_q8_0 : x_q8_1;
  const float* xd = is_m0 ? x_d_0 : x_d_1;
  float* yr = is_m0 ? y_rot_f32_0 : y_rot_f32_1;

  using kps::keel::gpu_compat::f32_vec8_t;
  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  muse_exl3i8_wmma_dispatch<0, M_TILES>(
      row_ks, xq, xd, sXq, sXd, m_base, m_rem, K_pad, n_ksup, eb,
      tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);
  if (row_ks != nullptr) {
    const int32_t out_n = (tr << 4) + l16;
    if (out_n < N_pad) {
      muse_exl3_wmma64_regb_store_tile(yr, M, N_pad, m_base, 0, out_n, lhi, acc0);
      if constexpr (M_TILES >= 2) {
        if (m_rem > 16) muse_exl3_wmma64_regb_store_tile(yr, M, N_pad, m_base, 16, out_n, lhi, acc1);
      }
      if constexpr (M_TILES >= 4) {
        if (m_rem > 32) muse_exl3_wmma64_regb_store_tile(yr, M, N_pad, m_base, 32, out_n, lhi, acc2);
        if (m_rem > 48) muse_exl3_wmma64_regb_store_tile(yr, M, N_pad, m_base, 48, out_n, lhi, acc3);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 4) k_muse_exl3i8_wmma16_pair(
    const uint8_t* __restrict__ tiles0,
    const uint8_t* __restrict__ tiles1,
    const int8_t* __restrict__ x_q8_0,
    const float* __restrict__ x_d_0,
    const int8_t* __restrict__ x_q8_1,
    const float* __restrict__ x_d_1,
    float* __restrict__ y_rot_f32_0,
    float* __restrict__ y_rot_f32_1,
    int32_t M, int32_t N_pad0, int32_t N_pad1, int32_t K_pad,
    int32_t b_bits0, int32_t b_bits1) {
  muse_exl3i8_wmma_pair_entry<1>(
      tiles0, tiles1, x_q8_0, x_d_0, x_q8_1, x_d_1, y_rot_f32_0, y_rot_f32_1,
      M, N_pad0, N_pad1, K_pad, b_bits0, b_bits1);
}

extern "C" __global__ void __launch_bounds__(128, 4) k_muse_exl3i8_wmma32_regb_pair(
    const uint8_t* __restrict__ tiles0,
    const uint8_t* __restrict__ tiles1,
    const int8_t* __restrict__ x_q8_0,
    const float* __restrict__ x_d_0,
    const int8_t* __restrict__ x_q8_1,
    const float* __restrict__ x_d_1,
    float* __restrict__ y_rot_f32_0,
    float* __restrict__ y_rot_f32_1,
    int32_t M, int32_t N_pad0, int32_t N_pad1, int32_t K_pad,
    int32_t b_bits0, int32_t b_bits1) {
  muse_exl3i8_wmma_pair_entry<2>(
      tiles0, tiles1, x_q8_0, x_d_0, x_q8_1, x_d_1, y_rot_f32_0, y_rot_f32_1,
      M, N_pad0, N_pad1, K_pad, b_bits0, b_bits1);
}

extern "C" __global__ void __launch_bounds__(128, 4) k_muse_exl3i8_wmma64_regb_pair(
    const uint8_t* __restrict__ tiles0,
    const uint8_t* __restrict__ tiles1,
    const int8_t* __restrict__ x_q8_0,
    const float* __restrict__ x_d_0,
    const int8_t* __restrict__ x_q8_1,
    const float* __restrict__ x_d_1,
    float* __restrict__ y_rot_f32_0,
    float* __restrict__ y_rot_f32_1,
    int32_t M, int32_t N_pad0, int32_t N_pad1, int32_t K_pad,
    int32_t b_bits0, int32_t b_bits1) {
  muse_exl3i8_wmma_pair_entry<4>(
      tiles0, tiles1, x_q8_0, x_d_0, x_q8_1, x_d_1, y_rot_f32_0, y_rot_f32_1,
      M, N_pad0, N_pad1, K_pad, b_bits0, b_bits1);
}

// ---------------------------------------------------------------------------
// EXL3I8 Output FWHT-128 + Pre-Folded `svh_scale_f32` (`svh_sign * row_scale_f32`) + Unpad Store.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void muse_exl3i8_unrot_y_impl(
    const float* __restrict__ y_rot_f32,
    const float* __restrict__ svh_scale_f32,
    float* __restrict__ y_dst,
    int32_t M,
    int32_t logical_N,
    int32_t N_pad,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t add_res) noexcept {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t blk = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || (blk << 7) >= N_pad) return;

  const int32_t n0 = (blk << 7) + (lane << 2);
  float4 v = *reinterpret_cast<const float4*>(
      y_rot_f32 + static_cast<size_t>(m) * static_cast<size_t>(N_pad) + n0);

  muse_exl3_fwht128_wave32(v, lane);

  const float4 sc = *reinterpret_cast<const float4*>(svh_scale_f32 + n0);
  v.x *= sc.x;
  v.y *= sc.y;
  v.z *= sc.z;
  v.w *= sc.w;

  float* dst_row = y_dst + static_cast<size_t>(m) * static_cast<size_t>(dst_stride) + dst_col_off;
  if (n0 + 0 < logical_N) dst_row[n0 + 0] = add_res ? (dst_row[n0 + 0] + v.x) : v.x;
  if (n0 + 1 < logical_N) dst_row[n0 + 1] = add_res ? (dst_row[n0 + 1] + v.y) : v.y;
  if (n0 + 2 < logical_N) dst_row[n0 + 2] = add_res ? (dst_row[n0 + 2] + v.z) : v.z;
  if (n0 + 3 < logical_N) dst_row[n0 + 3] = add_res ? (dst_row[n0 + 3] + v.w) : v.w;
}

extern "C" __global__ void __launch_bounds__(256) k_muse_exl3i8_unrot_y(
    const float* __restrict__ y_rot_f32,
    const float* __restrict__ svh_scale_f32,
    float* __restrict__ y_dst,
    int32_t M,
    int32_t logical_N,
    int32_t N_pad,
    int32_t dst_col_off,
    int32_t dst_stride,
    int32_t add_res) {
  muse_exl3i8_unrot_y_impl(
      y_rot_f32, svh_scale_f32, y_dst, M, logical_N, N_pad, dst_col_off, dst_stride, add_res);
}

extern "C" __global__ void __launch_bounds__(256) k_muse_exl3i8_unrot_y_pair(
    const float* __restrict__ y_rot_f32_0,
    const float* __restrict__ y_rot_f32_1,
    const float* __restrict__ svh0_scale_f32,
    const float* __restrict__ svh1_scale_f32,
    float* __restrict__ y_dst,
    int32_t M,
    int32_t logical_N0,
    int32_t N_pad0,
    int32_t dst_col_off0,
    int32_t logical_N1,
    int32_t N_pad1,
    int32_t dst_col_off1,
    int32_t dst_stride,
    int32_t add_res) {
  if (blockIdx.z == 0u) {
    muse_exl3i8_unrot_y_impl(
        y_rot_f32_0, svh0_scale_f32, y_dst, M, logical_N0, N_pad0, dst_col_off0, dst_stride, add_res);
  } else {
    muse_exl3i8_unrot_y_impl(
        y_rot_f32_1, svh1_scale_f32, y_dst, M, logical_N1, N_pad1, dst_col_off1, dst_stride, add_res);
  }
}

// ===========================================================================
// Zero-Recut EXL3T16 -> cb12_i8 (`IU8` WMMA + `dot4_i8`) Fast Path (`L=12`)
//   - Pre-quantizes static 4,096-entry cb12 FP32 codebook once to int8_t [-127..127]
//     (`8 KiB` LDS `s_cb12_i8[4096]` vs `16 KiB` FP16, `cb_scale = cb_amax / 127.0f`).
//   - Reuses `k_muse_exl3i8_prep_x{_pair}` / `k_muse_exl3i8_swiglu_prep_x` (`x_q8`, `x_d`)
//     and `k_muse_exl3_unrot_y{_pair}` (`svh_bits`).
//   - Folds `cb_scale` into `x_d` in FP32 (zero FP16 subnormal underflow on tiny tile scales).
// ===========================================================================

template <int B_BITS, int S>
__device__ __forceinline__ void muse_exl3_gemv_tile_cb12i8(
    const Exl3KSupWords<B_BITS>& kw,
    const uint16_t* __restrict__ s_cb12_i8,
    const uint2& xq,
    int32_t lhi,
    int32_t prev_hw_lane,
    float& ks_acc) noexcept {
  const uint32_t sc_h = muse_exl3_extract_sc_h<S>(kw.sc_vec);
  if ((sc_h & 0x7FFFu) == 0u) return;
  const uint32_t curr_msb = muse_exl3_extract_tile_msb<B_BITS, S>(kw.pw);
  const uint32_t prev_msb = muse_exl3_prev_chunk_msb(curr_msb, lhi, prev_hw_lane);
  uint32_t t0, t1, t2, t3;
  muse_exl3_unpack_msb_trans4<B_BITS, 12>(prev_msb, curr_msb, 12, t0, t1, t2, t3);
  const uint32_t w0 = static_cast<uint32_t>(s_cb12_i8[t0]) | (static_cast<uint32_t>(s_cb12_i8[t1]) << 16u);
  const uint32_t w1 = static_cast<uint32_t>(s_cb12_i8[t2]) | (static_cast<uint32_t>(s_cb12_i8[t3]) << 16u);
  int32_t iz = kps::keel::gpu_compat::dot4_i8(w0, xq.x, 0);
  iz = kps::keel::gpu_compat::dot4_i8(w1, xq.y, iz);
  ks_acc = fmaf(dev_f16_to_f32(static_cast<uint16_t>(sc_h)), static_cast<float>(iz), ks_acc);
}

template <int B_BITS>
__device__ __forceinline__ void muse_exl3_gemv_m1_2row_ksup_cb12i8(
    const uint8_t* __restrict__ row_ks0,
    const uint8_t* __restrict__ row_ks1,
    const uint16_t* __restrict__ s_cb12_i8,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_d,
    float cb_scale,
    int32_t n_ksup,
    int32_t wave,
    int32_t lane,
    int32_t lhi,
    int32_t prev_hw_lane,
    int32_t half_col,
    float& acc0,
    float& acc1) noexcept {
  constexpr size_t kSupBytes = static_cast<size_t>(16 + 128 * B_BITS);
  acc0 = 0.0f;
  acc1 = 0.0f;
  if (wave >= n_ksup) return;

  Exl3KSupWords<B_BITS> kw0 =
      muse_exl3_load_ksup<B_BITS, true>(row_ks0 + static_cast<size_t>(wave) * kSupBytes, lane);
  Exl3KSupWords<B_BITS> kw1{};
  if (row_ks1 != nullptr) {
    kw1 = muse_exl3_load_ksup<B_BITS, true>(row_ks1 + static_cast<size_t>(wave) * kSupBytes, lane);
  }

#pragma unroll 1
  for (int32_t ks = wave; ks < n_ksup; ks += 8) {
    const Exl3KSupWords<B_BITS> cur0 = kw0;
    const Exl3KSupWords<B_BITS> cur1 = kw1;
    if (ks + 8 < n_ksup) {
      kw0 = muse_exl3_load_ksup<B_BITS, true>(row_ks0 + static_cast<size_t>(ks + 8) * kSupBytes, lane);
      if (row_ks1 != nullptr) {
        kw1 = muse_exl3_load_ksup<B_BITS, true>(row_ks1 + static_cast<size_t>(ks + 8) * kSupBytes, lane);
      }
    }
    const float xd_ks = x_d[ks] * cb_scale;
    if (xd_ks == 0.0f) continue;

    const int8_t* x_base = x_q8 + (ks << 7) + half_col;
    const uint2 x0 = *reinterpret_cast<const uint2*>(x_base + 0 * 16);
    const uint2 x1 = *reinterpret_cast<const uint2*>(x_base + 1 * 16);
    const uint2 x2 = *reinterpret_cast<const uint2*>(x_base + 2 * 16);
    const uint2 x3 = *reinterpret_cast<const uint2*>(x_base + 3 * 16);
    const uint2 x4 = *reinterpret_cast<const uint2*>(x_base + 4 * 16);
    const uint2 x5 = *reinterpret_cast<const uint2*>(x_base + 5 * 16);
    const uint2 x6 = *reinterpret_cast<const uint2*>(x_base + 6 * 16);
    const uint2 x7 = *reinterpret_cast<const uint2*>(x_base + 7 * 16);

    float ks_acc0 = 0.0f;
    muse_exl3_gemv_tile_cb12i8<B_BITS, 0>(cur0, s_cb12_i8, x0, lhi, prev_hw_lane, ks_acc0);
    muse_exl3_gemv_tile_cb12i8<B_BITS, 1>(cur0, s_cb12_i8, x1, lhi, prev_hw_lane, ks_acc0);
    muse_exl3_gemv_tile_cb12i8<B_BITS, 2>(cur0, s_cb12_i8, x2, lhi, prev_hw_lane, ks_acc0);
    muse_exl3_gemv_tile_cb12i8<B_BITS, 3>(cur0, s_cb12_i8, x3, lhi, prev_hw_lane, ks_acc0);
    muse_exl3_gemv_tile_cb12i8<B_BITS, 4>(cur0, s_cb12_i8, x4, lhi, prev_hw_lane, ks_acc0);
    muse_exl3_gemv_tile_cb12i8<B_BITS, 5>(cur0, s_cb12_i8, x5, lhi, prev_hw_lane, ks_acc0);
    muse_exl3_gemv_tile_cb12i8<B_BITS, 6>(cur0, s_cb12_i8, x6, lhi, prev_hw_lane, ks_acc0);
    muse_exl3_gemv_tile_cb12i8<B_BITS, 7>(cur0, s_cb12_i8, x7, lhi, prev_hw_lane, ks_acc0);
    acc0 = fmaf(xd_ks, ks_acc0, acc0);

    if (row_ks1 != nullptr) {
      float ks_acc1 = 0.0f;
      muse_exl3_gemv_tile_cb12i8<B_BITS, 0>(cur1, s_cb12_i8, x0, lhi, prev_hw_lane, ks_acc1);
      muse_exl3_gemv_tile_cb12i8<B_BITS, 1>(cur1, s_cb12_i8, x1, lhi, prev_hw_lane, ks_acc1);
      muse_exl3_gemv_tile_cb12i8<B_BITS, 2>(cur1, s_cb12_i8, x2, lhi, prev_hw_lane, ks_acc1);
      muse_exl3_gemv_tile_cb12i8<B_BITS, 3>(cur1, s_cb12_i8, x3, lhi, prev_hw_lane, ks_acc1);
      muse_exl3_gemv_tile_cb12i8<B_BITS, 4>(cur1, s_cb12_i8, x4, lhi, prev_hw_lane, ks_acc1);
      muse_exl3_gemv_tile_cb12i8<B_BITS, 5>(cur1, s_cb12_i8, x5, lhi, prev_hw_lane, ks_acc1);
      muse_exl3_gemv_tile_cb12i8<B_BITS, 6>(cur1, s_cb12_i8, x6, lhi, prev_hw_lane, ks_acc1);
      muse_exl3_gemv_tile_cb12i8<B_BITS, 7>(cur1, s_cb12_i8, x7, lhi, prev_hw_lane, ks_acc1);
      acc1 = fmaf(xd_ks, ks_acc1, acc1);
    }
  }
}

template <int FIXED_B>
__device__ __forceinline__ void muse_exl3_gemv_m1_cb12i8_dispatch(
    const uint8_t* __restrict__ row_ks0,
    const uint8_t* __restrict__ row_ks1,
    const uint16_t* __restrict__ s_cb12_i8,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_d,
    float cb_scale,
    int32_t n_ksup,
    int32_t b_bits,
    int32_t wave,
    int32_t lane,
    int32_t lhi,
    int32_t prev_hw_lane,
    int32_t half_col,
    float& acc0,
    float& acc1) noexcept {
  if constexpr (FIXED_B > 0) {
    (void)b_bits;
    muse_exl3_gemv_m1_2row_ksup_cb12i8<FIXED_B>(
        row_ks0, row_ks1, s_cb12_i8, x_q8, x_d, cb_scale, n_ksup,
        wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1);
  } else {
    switch (b_bits) {
      case 4: muse_exl3_gemv_m1_2row_ksup_cb12i8<4>(row_ks0, row_ks1, s_cb12_i8, x_q8, x_d, cb_scale, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
      case 5: muse_exl3_gemv_m1_2row_ksup_cb12i8<5>(row_ks0, row_ks1, s_cb12_i8, x_q8, x_d, cb_scale, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
      case 6: muse_exl3_gemv_m1_2row_ksup_cb12i8<6>(row_ks0, row_ks1, s_cb12_i8, x_q8, x_d, cb_scale, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
      case 7: muse_exl3_gemv_m1_2row_ksup_cb12i8<7>(row_ks0, row_ks1, s_cb12_i8, x_q8, x_d, cb_scale, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
      default: muse_exl3_gemv_m1_2row_ksup_cb12i8<8>(row_ks0, row_ks1, s_cb12_i8, x_q8, x_d, cb_scale, n_ksup, wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1); break;
    }
  }
}

template <int FIXED_B>
__device__ __forceinline__ void muse_exl3_gemv_m1_cb12i8_entry(
    const uint8_t* __restrict__ tiles,
    const float2* __restrict__ cb_f32x2,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_d,
    float* __restrict__ y_rot_f32,
    int32_t N_pad,
    int32_t K_pad,
    int32_t b_bits) noexcept {
  const int32_t tiles_r = N_pad >> 4;
  const int32_t num_wg_x = (tiles_r + 1) >> 1;
  if (static_cast<int32_t>(blockIdx.x) >= num_wg_x) return;

  __shared__ uint16_t s_cb12_i8[4096];
  __shared__ float s_part[8][32];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint4* __restrict__ src4 =
      reinterpret_cast<const uint4*>(cb_f32x2 + muse_exl3::kExl3Cb12I8x2OffsetF2);
  uint4* dst4 = reinterpret_cast<uint4*>(s_cb12_i8);
  for (int32_t i = tid; i < 512; i += 256) dst4[i] = src4[i];
  const float cb_scale = cb_f32x2[muse_exl3::kExl3Cb12I8ScaleOffsetF2].x;
  __syncthreads();

  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t half_col = lhi << 3;
  const int32_t n_ksup = K_pad >> 7;
  const int32_t eb = (FIXED_B > 0) ? FIXED_B : b_bits;
  const size_t row_ks_stride = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * eb);

  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr0 = wg_x << 1;
    const int32_t tr1 = tr0 + 1;
    const uint8_t* row_ks0 = tiles + static_cast<size_t>(tr0) * row_ks_stride;
    const uint8_t* row_ks1 = (tr1 < tiles_r) ? (row_ks0 + row_ks_stride) : nullptr;
    float acc0 = 0.0f, acc1 = 0.0f;
    muse_exl3_gemv_m1_cb12i8_dispatch<FIXED_B>(
        row_ks0, row_ks1, s_cb12_i8, x_q8, x_d, cb_scale, n_ksup, b_bits,
        wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1);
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
    if (tid < 32 && ((tr0 << 4) + tid) < N_pad) {
      y_rot_f32[(tr0 << 4) + tid] =
          s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] +
          s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid];
    }
    if (wg_x + static_cast<int32_t>(gridDim.x) < num_wg_x) __syncthreads();
  }
}

#define ANNUL_DEFINE_EXL3_GEMV_M1_CB12I8(NAME, BVAL) \
  extern "C" __global__ void __launch_bounds__(256, 4) NAME( \
      const uint8_t* __restrict__ tiles, \
      const float2* __restrict__ cb_f32x2, \
      const int8_t* __restrict__ x_q8, \
      const float* __restrict__ x_d, \
      float* __restrict__ y_rot_f32, \
      int32_t N_pad, int32_t K_pad, int32_t b_bits) { \
    muse_exl3_gemv_m1_cb12i8_entry<BVAL>(tiles, cb_f32x2, x_q8, x_d, y_rot_f32, N_pad, K_pad, b_bits); \
  }

ANNUL_DEFINE_EXL3_GEMV_M1_CB12I8(k_muse_exl3_b4_gemv_m1_cb12i8, 4)
ANNUL_DEFINE_EXL3_GEMV_M1_CB12I8(k_muse_exl3_b5_gemv_m1_cb12i8, 5)
ANNUL_DEFINE_EXL3_GEMV_M1_CB12I8(k_muse_exl3_b6_gemv_m1_cb12i8, 6)
ANNUL_DEFINE_EXL3_GEMV_M1_CB12I8(k_muse_exl3_b7_gemv_m1_cb12i8, 7)
ANNUL_DEFINE_EXL3_GEMV_M1_CB12I8(k_muse_exl3_gemv_m1_cb12i8, 0)

#undef ANNUL_DEFINE_EXL3_GEMV_M1_CB12I8

extern "C" __global__ void __launch_bounds__(256, 4) k_muse_exl3_gemv_m1_cb12i8_pair(
    const uint8_t* __restrict__ tiles0,
    const uint8_t* __restrict__ tiles1,
    const float2* __restrict__ cb_f32x2,
    const int8_t* __restrict__ x_q8_0,
    const float* __restrict__ x_d_0,
    const int8_t* __restrict__ x_q8_1,
    const float* __restrict__ x_d_1,
    float* __restrict__ y_rot_f32_0,
    float* __restrict__ y_rot_f32_1,
    int32_t N_pad0,
    int32_t N_pad1,
    int32_t K_pad,
    int32_t b_bits0,
    int32_t b_bits1) {
  const int32_t tiles_r0 = N_pad0 >> 4;
  const int32_t tiles_r1 = N_pad1 >> 4;
  const int32_t n_wg0 = (tiles_r0 + 1) >> 1;
  const int32_t n_wg1 = (tiles_r1 + 1) >> 1;
  const int32_t total_wg = n_wg0 + n_wg1;
  if (static_cast<int32_t>(blockIdx.x) >= total_wg) return;

  __shared__ uint16_t s_cb12_i8[4096];
  __shared__ float s_part[8][32];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint4* __restrict__ src4 =
      reinterpret_cast<const uint4*>(cb_f32x2 + muse_exl3::kExl3Cb12I8x2OffsetF2);
  uint4* dst4 = reinterpret_cast<uint4*>(s_cb12_i8);
  for (int32_t i = tid; i < 512; i += 256) dst4[i] = src4[i];
  const float cb_scale = cb_f32x2[muse_exl3::kExl3Cb12I8ScaleOffsetF2].x;
  __syncthreads();

  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t half_col = lhi << 3;
  const int32_t n_ksup = K_pad >> 7;
  const size_t stride0 = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * b_bits0);
  const size_t stride1 = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * b_bits1);

  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < total_wg;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const bool is_m0 = (wg_x < n_wg0);
    const int32_t tr0 = (is_m0 ? wg_x : (wg_x - n_wg0)) << 1;
    const int32_t tr1 = tr0 + 1;
    const int32_t tiles_r = is_m0 ? tiles_r0 : tiles_r1;
    const int32_t N_pad = is_m0 ? N_pad0 : N_pad1;
    const int32_t eb = is_m0 ? b_bits0 : b_bits1;
    const size_t row_ks_stride = is_m0 ? stride0 : stride1;
    const uint8_t* row_ks0 = (is_m0 ? tiles0 : tiles1) + static_cast<size_t>(tr0) * row_ks_stride;
    const uint8_t* row_ks1 = (tr1 < tiles_r) ? (row_ks0 + row_ks_stride) : nullptr;
    const int8_t* xq = is_m0 ? x_q8_0 : x_q8_1;
    const float* xd = is_m0 ? x_d_0 : x_d_1;
    float* yr = is_m0 ? y_rot_f32_0 : y_rot_f32_1;

    float acc0 = 0.0f, acc1 = 0.0f;
    muse_exl3_gemv_m1_cb12i8_dispatch<0>(
        row_ks0, row_ks1, s_cb12_i8, xq, xd, cb_scale, n_ksup, eb,
        wave, lane, lhi, prev_hw_lane, half_col, acc0, acc1);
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
    if (tid < 32 && ((tr0 << 4) + tid) < N_pad) {
      yr[(tr0 << 4) + tid] =
          s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] +
          s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid];
    }
    if (wg_x + static_cast<int32_t>(gridDim.x) < total_wg) __syncthreads();
  }
}

template <int B_BITS, int S, int M_TILES>
__device__ __forceinline__ void muse_exl3_wmma_cb12i8_tile(
    const Exl3KSupWords<B_BITS>& kw,
    const uint16_t* __restrict__ s_cb12_i8,
    const uint4 (*sXq)[8],
    int32_t m_rem,
    int32_t l16,
    int32_t lhi,
    int32_t prev_hw_lane,
    kps::keel::gpu_compat::f32_vec8_t& kacc0,
    kps::keel::gpu_compat::f32_vec8_t& kacc1,
    kps::keel::gpu_compat::f32_vec8_t& kacc2,
    kps::keel::gpu_compat::f32_vec8_t& kacc3) noexcept {
  using kps::keel::gpu_compat::i32_vec4_t;
  using kps::keel::gpu_compat::i32_vec8_t;
  const uint32_t sc_h = muse_exl3_extract_sc_h<S>(kw.sc_vec);
  if ((sc_h & 0x7FFFu) == 0u) return;
  const float sc_s = dev_f16_to_f32(static_cast<uint16_t>(sc_h));
  const uint32_t curr_msb = muse_exl3_extract_tile_msb<B_BITS, S>(kw.pw);
  const uint32_t prev_msb = muse_exl3_prev_chunk_msb(curr_msb, lhi, prev_hw_lane);
  uint32_t t0, t1, t2, t3;
  muse_exl3_unpack_msb_trans4<B_BITS, 12>(prev_msb, curr_msb, 12, t0, t1, t2, t3);
  const uint32_t w0 = static_cast<uint32_t>(s_cb12_i8[t0]) | (static_cast<uint32_t>(s_cb12_i8[t1]) << 16u);
  const uint32_t w1 = static_cast<uint32_t>(s_cb12_i8[t2]) | (static_cast<uint32_t>(s_cb12_i8[t3]) << 16u);
  const i32_vec4_t b_vec = muse_exl3i8_pack_bvec_w32(w0, w1, lhi);
  const int32_t col = S ^ (l16 & 7);
  constexpr i32_vec8_t kZero8 = {0, 0, 0, 0, 0, 0, 0, 0};
  {
    const uint4 u = sXq[l16][col];
    const i32_vec4_t a0 = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                           static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
    const i32_vec8_t iz = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a0, b_vec, kZero8);
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) kacc0[k] = fmaf(sc_s, static_cast<float>(iz[k]), kacc0[k]);
  }
  if constexpr (M_TILES >= 2) {
    if (m_rem > 16) {
      const uint4 u = sXq[16 + l16][col];
      const i32_vec4_t a1 = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                             static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
      const i32_vec8_t iz = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a1, b_vec, kZero8);
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) kacc1[k] = fmaf(sc_s, static_cast<float>(iz[k]), kacc1[k]);
    }
  }
  if constexpr (M_TILES >= 4) {
    if (m_rem > 32) {
      const uint4 u = sXq[32 + l16][col];
      const i32_vec4_t a2 = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                             static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
      const i32_vec8_t iz = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a2, b_vec, kZero8);
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) kacc2[k] = fmaf(sc_s, static_cast<float>(iz[k]), kacc2[k]);
    }
    if (m_rem > 48) {
      const uint4 u = sXq[48 + l16][col];
      const i32_vec4_t a3 = {static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                             static_cast<int32_t>(u.z), static_cast<int32_t>(u.w)};
      const i32_vec8_t iz = kps::keel::gpu_compat::wmma_i32_16x16x16_iu8<true, true, false>(a3, b_vec, kZero8);
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) kacc3[k] = fmaf(sc_s, static_cast<float>(iz[k]), kacc3[k]);
    }
  }
}

__device__ __forceinline__ void muse_exl3_cb12i8_rescale_tile(
    const float* __restrict__ sXd,
    int32_t m_off,
    int32_t lhi,
    const kps::keel::gpu_compat::f32_vec8_t& kacc,
    kps::keel::gpu_compat::f32_vec8_t& acc) noexcept {
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    acc[k] = fmaf(sXd[m_off + kps::keel::gpu_compat::wmma_row_off(lhi, k)], kacc[k], acc[k]);
  }
}

template <int B_BITS, int M_TILES>
__device__ __forceinline__ void muse_exl3_wmma_cb12i8_ksup_body(
    const uint8_t* __restrict__ row_ks,
    const uint16_t* __restrict__ s_cb12_i8,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_d,
    float cb_scale,
    uint4 (*sXq)[8],
    float* __restrict__ sXd,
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
    int32_t prev_hw_lane,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3) noexcept {
  constexpr size_t kSupBytes = static_cast<size_t>(16 + 128 * B_BITS);
  constexpr int32_t kMRows = M_TILES * 16;
  constexpr int32_t kLoadIters = kMRows / 16;
  const int32_t c8 = tid & 7;
  const int32_t mr0 = tid >> 3;
  const bool has_row = (row_ks != nullptr);

  Exl3KSupWords<B_BITS> kw{};
  if (has_row && ks_beg < ks_end) {
    kw = muse_exl3_load_ksup<B_BITS, true>(row_ks + static_cast<size_t>(ks_beg) * kSupBytes, lane);
  }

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
      sXd[tid] = (tid < m_rem)
          ? (x_d[static_cast<size_t>(m_base + tid) * static_cast<size_t>(n_ksup) + ks] * cb_scale)
          : 0.0f;
    }
    __syncthreads();

    const Exl3KSupWords<B_BITS> cur = kw;
    if (has_row && ks + 1 < ks_end) {
      kw = muse_exl3_load_ksup<B_BITS, true>(row_ks + static_cast<size_t>(ks + 1) * kSupBytes, lane);
    }

    if (has_row) {
      using kps::keel::gpu_compat::f32_vec8_t;
      f32_vec8_t kacc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      f32_vec8_t kacc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      f32_vec8_t kacc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      f32_vec8_t kacc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      muse_exl3_wmma_cb12i8_tile<B_BITS, 0, M_TILES>(cur, s_cb12_i8, sXq, m_rem, l16, lhi, prev_hw_lane, kacc0, kacc1, kacc2, kacc3);
      muse_exl3_wmma_cb12i8_tile<B_BITS, 1, M_TILES>(cur, s_cb12_i8, sXq, m_rem, l16, lhi, prev_hw_lane, kacc0, kacc1, kacc2, kacc3);
      muse_exl3_wmma_cb12i8_tile<B_BITS, 2, M_TILES>(cur, s_cb12_i8, sXq, m_rem, l16, lhi, prev_hw_lane, kacc0, kacc1, kacc2, kacc3);
      muse_exl3_wmma_cb12i8_tile<B_BITS, 3, M_TILES>(cur, s_cb12_i8, sXq, m_rem, l16, lhi, prev_hw_lane, kacc0, kacc1, kacc2, kacc3);
      muse_exl3_wmma_cb12i8_tile<B_BITS, 4, M_TILES>(cur, s_cb12_i8, sXq, m_rem, l16, lhi, prev_hw_lane, kacc0, kacc1, kacc2, kacc3);
      muse_exl3_wmma_cb12i8_tile<B_BITS, 5, M_TILES>(cur, s_cb12_i8, sXq, m_rem, l16, lhi, prev_hw_lane, kacc0, kacc1, kacc2, kacc3);
      muse_exl3_wmma_cb12i8_tile<B_BITS, 6, M_TILES>(cur, s_cb12_i8, sXq, m_rem, l16, lhi, prev_hw_lane, kacc0, kacc1, kacc2, kacc3);
      muse_exl3_wmma_cb12i8_tile<B_BITS, 7, M_TILES>(cur, s_cb12_i8, sXq, m_rem, l16, lhi, prev_hw_lane, kacc0, kacc1, kacc2, kacc3);
      muse_exl3_cb12i8_rescale_tile(sXd, 0, lhi, kacc0, acc0);
      if constexpr (M_TILES >= 2) {
        if (m_rem > 16) muse_exl3_cb12i8_rescale_tile(sXd, 16, lhi, kacc1, acc1);
      }
      if constexpr (M_TILES >= 4) {
        if (m_rem > 32) muse_exl3_cb12i8_rescale_tile(sXd, 32, lhi, kacc2, acc2);
        if (m_rem > 48) muse_exl3_cb12i8_rescale_tile(sXd, 48, lhi, kacc3, acc3);
      }
    }
    __syncthreads();
  }
}

template <int FIXED_B, int M_TILES>
__device__ __forceinline__ void muse_exl3_wmma_cb12i8_dispatch(
    const uint8_t* __restrict__ row_ks,
    const uint16_t* __restrict__ s_cb12_i8,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_d,
    float cb_scale,
    uint4 (*sXq)[8],
    float* __restrict__ sXd,
    int32_t m_base,
    int32_t m_rem,
    int32_t K_pad,
    int32_t n_ksup,
    int32_t ks_beg,
    int32_t ks_end,
    int32_t b_bits,
    int32_t tid,
    int32_t lane,
    int32_t l16,
    int32_t lhi,
    int32_t prev_hw_lane,
    kps::keel::gpu_compat::f32_vec8_t& acc0,
    kps::keel::gpu_compat::f32_vec8_t& acc1,
    kps::keel::gpu_compat::f32_vec8_t& acc2,
    kps::keel::gpu_compat::f32_vec8_t& acc3) noexcept {
  if constexpr (FIXED_B > 0) {
    (void)b_bits;
    muse_exl3_wmma_cb12i8_ksup_body<FIXED_B, M_TILES>(
        row_ks, s_cb12_i8, x_q8, x_d, cb_scale, sXq, sXd, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end,
        tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);
  } else {
    switch (b_bits) {
      case 4: muse_exl3_wmma_cb12i8_ksup_body<4, M_TILES>(row_ks, s_cb12_i8, x_q8, x_d, cb_scale, sXq, sXd, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3); break;
      case 5: muse_exl3_wmma_cb12i8_ksup_body<5, M_TILES>(row_ks, s_cb12_i8, x_q8, x_d, cb_scale, sXq, sXd, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3); break;
      case 6: muse_exl3_wmma_cb12i8_ksup_body<6, M_TILES>(row_ks, s_cb12_i8, x_q8, x_d, cb_scale, sXq, sXd, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3); break;
      case 7: muse_exl3_wmma_cb12i8_ksup_body<7, M_TILES>(row_ks, s_cb12_i8, x_q8, x_d, cb_scale, sXq, sXd, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3); break;
      default: muse_exl3_wmma_cb12i8_ksup_body<8, M_TILES>(row_ks, s_cb12_i8, x_q8, x_d, cb_scale, sXq, sXd, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3); break;
    }
  }
}

template <int FIXED_B, int M_TILES>
__device__ __forceinline__ void muse_exl3_wmma_cb12i8_entry(
    const uint8_t* __restrict__ tiles,
    const float2* __restrict__ cb_f32x2,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_d,
    float* __restrict__ y_rot_f32,
    int32_t M,
    int32_t N_pad,
    int32_t K_pad,
    int32_t b_bits) noexcept {
  constexpr int32_t kMRows = M_TILES * 16;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kMRows;
  const int32_t tiles_r = N_pad >> 4;
  const int32_t num_wg_x = (tiles_r + 3) >> 2;
  if (static_cast<int32_t>(blockIdx.x) >= num_wg_x || m_base >= M) return;

  __shared__ uint16_t s_cb12_i8[4096];
  __shared__ uint4 sXq[kMRows][8];
  __shared__ float sXd[kMRows];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint4* __restrict__ src4 =
      reinterpret_cast<const uint4*>(cb_f32x2 + muse_exl3::kExl3Cb12I8x2OffsetF2);
  uint4* dst4 = reinterpret_cast<uint4*>(s_cb12_i8);
  for (int32_t i = tid; i < 512; i += 128) dst4[i] = src4[i];
  const float cb_scale = cb_f32x2[muse_exl3::kExl3Cb12I8ScaleOffsetF2].x;
  __syncthreads();

  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t m_rem = min(kMRows, M - m_base);
  const int32_t n_ksup = K_pad >> 7;
  const int32_t k_splits = static_cast<int32_t>(gridDim.z);
  const int32_t k_sid = static_cast<int32_t>(blockIdx.z);
  const int32_t ks_chunk = (n_ksup + k_splits - 1) / k_splits;
  const int32_t ks_beg = min(n_ksup, k_sid * ks_chunk);
  const int32_t ks_end = min(n_ksup, ks_beg + ks_chunk);
  const int32_t eb = (FIXED_B > 0) ? FIXED_B : b_bits;
  const size_t row_ks_stride = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * eb);
  float* __restrict__ y_slice =
      y_rot_f32 + static_cast<size_t>(k_sid) * static_cast<size_t>(M) * static_cast<size_t>(N_pad);

  using kps::keel::gpu_compat::f32_vec8_t;
  for (int32_t wg_x = static_cast<int32_t>(blockIdx.x);
       wg_x < num_wg_x;
       wg_x += static_cast<int32_t>(gridDim.x)) {
    const int32_t tr = (wg_x << 2) + wave;
    const uint8_t* row_ks =
        (tr < tiles_r) ? (tiles + static_cast<size_t>(tr) * row_ks_stride) : nullptr;
    f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32_vec8_t acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    muse_exl3_wmma_cb12i8_dispatch<FIXED_B, M_TILES>(
        row_ks, s_cb12_i8, x_q8, x_d, cb_scale, sXq, sXd, m_base, m_rem, K_pad, n_ksup, ks_beg, ks_end, b_bits,
        tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);
    if (row_ks != nullptr) {
      const int32_t out_n = (tr << 4) + l16;
      if (out_n < N_pad) {
        muse_exl3_wmma64_regb_store_tile(y_slice, M, N_pad, m_base, 0, out_n, lhi, acc0);
        if constexpr (M_TILES >= 2) {
          if (m_rem > 16) muse_exl3_wmma64_regb_store_tile(y_slice, M, N_pad, m_base, 16, out_n, lhi, acc1);
        }
        if constexpr (M_TILES >= 4) {
          if (m_rem > 32) muse_exl3_wmma64_regb_store_tile(y_slice, M, N_pad, m_base, 32, out_n, lhi, acc2);
          if (m_rem > 48) muse_exl3_wmma64_regb_store_tile(y_slice, M, N_pad, m_base, 48, out_n, lhi, acc3);
        }
      }
    }
  }
}

#define ANNUL_DEFINE_EXL3_WMMA16_CB12I8(NAME, BVAL) \
  extern "C" __global__ void __launch_bounds__(128, 4) NAME( \
      const uint8_t* __restrict__ tiles, \
      const float2* __restrict__ cb_f32x2, \
      const int8_t* __restrict__ x_q8, \
      const float* __restrict__ x_d, \
      float* __restrict__ y_rot_f32, \
      int32_t M, int32_t N_pad, int32_t K_pad, int32_t b_bits) { \
    muse_exl3_wmma_cb12i8_entry<BVAL, 1>(tiles, cb_f32x2, x_q8, x_d, y_rot_f32, M, N_pad, K_pad, b_bits); \
  }

#define ANNUL_DEFINE_EXL3_WMMA32_REGB_CB12I8(NAME, BVAL) \
  extern "C" __global__ void __launch_bounds__(128, 4) NAME( \
      const uint8_t* __restrict__ tiles, \
      const float2* __restrict__ cb_f32x2, \
      const int8_t* __restrict__ x_q8, \
      const float* __restrict__ x_d, \
      float* __restrict__ y_rot_f32, \
      int32_t M, int32_t N_pad, int32_t K_pad, int32_t b_bits) { \
    muse_exl3_wmma_cb12i8_entry<BVAL, 2>(tiles, cb_f32x2, x_q8, x_d, y_rot_f32, M, N_pad, K_pad, b_bits); \
  }

#define ANNUL_DEFINE_EXL3_WMMA64_REGB_CB12I8(NAME, BVAL) \
  extern "C" __global__ void __launch_bounds__(128, 3) NAME( \
      const uint8_t* __restrict__ tiles, \
      const float2* __restrict__ cb_f32x2, \
      const int8_t* __restrict__ x_q8, \
      const float* __restrict__ x_d, \
      float* __restrict__ y_rot_f32, \
      int32_t M, int32_t N_pad, int32_t K_pad, int32_t b_bits) { \
    muse_exl3_wmma_cb12i8_entry<BVAL, 4>(tiles, cb_f32x2, x_q8, x_d, y_rot_f32, M, N_pad, K_pad, b_bits); \
  }

ANNUL_DEFINE_EXL3_WMMA16_CB12I8(k_muse_exl3_b4_wmma16_cb12i8, 4)
ANNUL_DEFINE_EXL3_WMMA16_CB12I8(k_muse_exl3_b5_wmma16_cb12i8, 5)
ANNUL_DEFINE_EXL3_WMMA16_CB12I8(k_muse_exl3_b6_wmma16_cb12i8, 6)
ANNUL_DEFINE_EXL3_WMMA16_CB12I8(k_muse_exl3_b7_wmma16_cb12i8, 7)
ANNUL_DEFINE_EXL3_WMMA16_CB12I8(k_muse_exl3_wmma16_cb12i8, 0)

ANNUL_DEFINE_EXL3_WMMA32_REGB_CB12I8(k_muse_exl3_b4_wmma32_regb_cb12i8, 4)
ANNUL_DEFINE_EXL3_WMMA32_REGB_CB12I8(k_muse_exl3_b5_wmma32_regb_cb12i8, 5)
ANNUL_DEFINE_EXL3_WMMA32_REGB_CB12I8(k_muse_exl3_b6_wmma32_regb_cb12i8, 6)
ANNUL_DEFINE_EXL3_WMMA32_REGB_CB12I8(k_muse_exl3_b7_wmma32_regb_cb12i8, 7)
ANNUL_DEFINE_EXL3_WMMA32_REGB_CB12I8(k_muse_exl3_wmma32_regb_cb12i8, 0)

ANNUL_DEFINE_EXL3_WMMA64_REGB_CB12I8(k_muse_exl3_b4_wmma64_regb_cb12i8, 4)
ANNUL_DEFINE_EXL3_WMMA64_REGB_CB12I8(k_muse_exl3_b5_wmma64_regb_cb12i8, 5)
ANNUL_DEFINE_EXL3_WMMA64_REGB_CB12I8(k_muse_exl3_b6_wmma64_regb_cb12i8, 6)
ANNUL_DEFINE_EXL3_WMMA64_REGB_CB12I8(k_muse_exl3_b7_wmma64_regb_cb12i8, 7)
ANNUL_DEFINE_EXL3_WMMA64_REGB_CB12I8(k_muse_exl3_wmma64_regb_cb12i8, 0)

#undef ANNUL_DEFINE_EXL3_WMMA16_CB12I8
#undef ANNUL_DEFINE_EXL3_WMMA32_REGB_CB12I8
#undef ANNUL_DEFINE_EXL3_WMMA64_REGB_CB12I8

template <int M_TILES>
__device__ __forceinline__ void muse_exl3_wmma_cb12i8_pair_entry(
    const uint8_t* __restrict__ tiles0,
    const uint8_t* __restrict__ tiles1,
    const float2* __restrict__ cb_f32x2,
    const int8_t* __restrict__ x_q8_0,
    const float* __restrict__ x_d_0,
    const int8_t* __restrict__ x_q8_1,
    const float* __restrict__ x_d_1,
    float* __restrict__ y_rot_f32_0,
    float* __restrict__ y_rot_f32_1,
    int32_t M,
    int32_t N_pad0,
    int32_t N_pad1,
    int32_t K_pad,
    int32_t b_bits0,
    int32_t b_bits1) noexcept {
  constexpr int32_t kMRows = M_TILES * 16;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kMRows;
  const int32_t tiles_r0 = N_pad0 >> 4;
  const int32_t tiles_r1 = N_pad1 >> 4;
  const int32_t n_wg0 = (tiles_r0 + 3) >> 2;
  const int32_t n_wg1 = (tiles_r1 + 3) >> 2;
  const int32_t total_wg = n_wg0 + n_wg1;
  if (static_cast<int32_t>(blockIdx.x) >= total_wg || m_base >= M) return;

  __shared__ uint16_t s_cb12_i8[4096];
  __shared__ uint4 sXq[kMRows][8];
  __shared__ float sXd[kMRows];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uint4* __restrict__ src4 =
      reinterpret_cast<const uint4*>(cb_f32x2 + muse_exl3::kExl3Cb12I8x2OffsetF2);
  uint4* dst4 = reinterpret_cast<uint4*>(s_cb12_i8);
  for (int32_t i = tid; i < 512; i += 128) dst4[i] = src4[i];
  const float cb_scale = cb_f32x2[muse_exl3::kExl3Cb12I8ScaleOffsetF2].x;
  __syncthreads();

  const int32_t wave = muse_exl3_wave_id(tid);
  const int32_t lane = tid & 31;
  const int32_t l16 = lane & 15;
  const int32_t lhi = lane >> 4;
  const int32_t chunk_k = (l16 << 1) | lhi;
  const int32_t prev_ck = (chunk_k + 31) & 31;
  const int32_t prev_hw_lane = ((prev_ck & 1) << 4) | (prev_ck >> 1);
  const int32_t m_rem = min(kMRows, M - m_base);
  const int32_t n_ksup = K_pad >> 7;

  // Non-persistent 1 WG per tile keeps all pair pointers/dims dead before ks loop (0 SGPR spills).
  const int32_t wg_x = static_cast<int32_t>(blockIdx.x);
  const bool is_m0 = (wg_x < n_wg0);
  const int32_t local_wg = is_m0 ? wg_x : (wg_x - n_wg0);
  const int32_t tiles_r = is_m0 ? tiles_r0 : tiles_r1;
  const int32_t N_pad = is_m0 ? N_pad0 : N_pad1;
  const int32_t eb = is_m0 ? b_bits0 : b_bits1;
  const size_t row_ks_stride = static_cast<size_t>(n_ksup) * static_cast<size_t>(16 + 128 * eb);
  const int32_t tr = (local_wg << 2) + wave;
  const uint8_t* row_ks =
      (tr < tiles_r) ? ((is_m0 ? tiles0 : tiles1) + static_cast<size_t>(tr) * row_ks_stride) : nullptr;
  const int8_t* xq = is_m0 ? x_q8_0 : x_q8_1;
  const float* xd = is_m0 ? x_d_0 : x_d_1;
  float* yr = is_m0 ? y_rot_f32_0 : y_rot_f32_1;

  using kps::keel::gpu_compat::f32_vec8_t;
  f32_vec8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  f32_vec8_t acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  muse_exl3_wmma_cb12i8_dispatch<0, M_TILES>(
      row_ks, s_cb12_i8, xq, xd, cb_scale, sXq, sXd, m_base, m_rem, K_pad, n_ksup, 0, n_ksup, eb,
      tid, lane, l16, lhi, prev_hw_lane, acc0, acc1, acc2, acc3);
  if (row_ks != nullptr) {
    const int32_t out_n = (tr << 4) + l16;
    if (out_n < N_pad) {
      muse_exl3_wmma64_regb_store_tile(yr, M, N_pad, m_base, 0, out_n, lhi, acc0);
      if constexpr (M_TILES >= 2) {
        if (m_rem > 16) muse_exl3_wmma64_regb_store_tile(yr, M, N_pad, m_base, 16, out_n, lhi, acc1);
      }
      if constexpr (M_TILES >= 4) {
        if (m_rem > 32) muse_exl3_wmma64_regb_store_tile(yr, M, N_pad, m_base, 32, out_n, lhi, acc2);
        if (m_rem > 48) muse_exl3_wmma64_regb_store_tile(yr, M, N_pad, m_base, 48, out_n, lhi, acc3);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 4) k_muse_exl3_wmma16_cb12i8_pair(
    const uint8_t* __restrict__ tiles0,
    const uint8_t* __restrict__ tiles1,
    const float2* __restrict__ cb_f32x2,
    const int8_t* __restrict__ x_q8_0,
    const float* __restrict__ x_d_0,
    const int8_t* __restrict__ x_q8_1,
    const float* __restrict__ x_d_1,
    float* __restrict__ y_rot_f32_0,
    float* __restrict__ y_rot_f32_1,
    int32_t M, int32_t N_pad0, int32_t N_pad1, int32_t K_pad,
    int32_t b_bits0, int32_t b_bits1) {
  muse_exl3_wmma_cb12i8_pair_entry<1>(
      tiles0, tiles1, cb_f32x2, x_q8_0, x_d_0, x_q8_1, x_d_1, y_rot_f32_0, y_rot_f32_1,
      M, N_pad0, N_pad1, K_pad, b_bits0, b_bits1);
}

extern "C" __global__ void __launch_bounds__(128, 4) k_muse_exl3_wmma32_regb_cb12i8_pair(
    const uint8_t* __restrict__ tiles0,
    const uint8_t* __restrict__ tiles1,
    const float2* __restrict__ cb_f32x2,
    const int8_t* __restrict__ x_q8_0,
    const float* __restrict__ x_d_0,
    const int8_t* __restrict__ x_q8_1,
    const float* __restrict__ x_d_1,
    float* __restrict__ y_rot_f32_0,
    float* __restrict__ y_rot_f32_1,
    int32_t M, int32_t N_pad0, int32_t N_pad1, int32_t K_pad,
    int32_t b_bits0, int32_t b_bits1) {
  muse_exl3_wmma_cb12i8_pair_entry<2>(
      tiles0, tiles1, cb_f32x2, x_q8_0, x_d_0, x_q8_1, x_d_1, y_rot_f32_0, y_rot_f32_1,
      M, N_pad0, N_pad1, K_pad, b_bits0, b_bits1);
}

extern "C" __global__ void __launch_bounds__(128, 3) k_muse_exl3_wmma64_regb_cb12i8_pair(
    const uint8_t* __restrict__ tiles0,
    const uint8_t* __restrict__ tiles1,
    const float2* __restrict__ cb_f32x2,
    const int8_t* __restrict__ x_q8_0,
    const float* __restrict__ x_d_0,
    const int8_t* __restrict__ x_q8_1,
    const float* __restrict__ x_d_1,
    float* __restrict__ y_rot_f32_0,
    float* __restrict__ y_rot_f32_1,
    int32_t M, int32_t N_pad0, int32_t N_pad1, int32_t K_pad,
    int32_t b_bits0, int32_t b_bits1) {
  muse_exl3_wmma_cb12i8_pair_entry<4>(
      tiles0, tiles1, cb_f32x2, x_q8_0, x_d_0, x_q8_1, x_d_1, y_rot_f32_0, y_rot_f32_1,
      M, N_pad0, N_pad1, K_pad, b_bits0, b_bits1);
}

}  // namespace kps::keel::muse_kernels

#endif  // defined(__HIPCC__) || defined(__CUDACC__)
