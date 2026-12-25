// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Clean-Room Zero-Upcode FWHT-TurboQuant 4-Bit & 8-Bit KV Compression.
//
// Implements orthogonal Randomized Fast Walsh-Hadamard Transform (FWHT) preconditioning
// on head_dim = 128 coupled with:
//   - TQ4 (4.125 bits/elem): 16-level optimal Gaussian Lloyd-Max quantization (64 B/head)
//     + 1 FP16 scale/head (2 B/head = 66 B/head, 3.88x smaller than FP16's 256 B/head).
//     Keys use exact inner-product-unbiased projection scale alpha_K = ||u||^2 / <u, z_hat>
//     (zero needle-logit bias); Values use exact MSE-optimal scale alpha_V = <u, z_hat> / ||z_hat||^2.
//   - TQ8 (8.125 bits/elem): FWHT-preconditioned symmetric int8 quantization (128 B/head)
//     + 1 FP16 scale/head (2 B/head = 130 B/head, 1.97x smaller than FP16, >40 dB SNR).
//
// Zero-Upcode Attention Invariance:
//   For orthogonal R = (1/sqrt(128)) * H_128 * diag(s), (R q)^T (R k) = q^T k and
//   R^T (sum_j p_j (R v_j)) = sum_j p_j v_j. Q is rotated once on entry and O is inverse-
//   rotated once on exit (~15 Wave32 ops), requiring zero per-token un-rotation in the KV loop.
//
// Host-testable with zero ROCm SDK required; AMD RDNA3.5 (gfx1151) Wave32 helpers enabled
// under __HIP_PLATFORM_AMD__ / __HIPCC__.

#pragma once

#include "kps/keel/e8_lattice_quant.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
#include "kps/keel/gpu_compat.hpp"
#endif

namespace kps::keel::tq_kv {

// Global KV cache quantization mode.
enum class VellumKvQuantMode : uint8_t {
  FP16 = 0,  // 256 B/head (16.000 bits/elem)
  TQ8 = 1,   // 128 B/head + 2 B FP16 scale (8.125 bits/elem, FWHT-Q8)
  TQ4 = 2,   //  64 B/head + 2 B FP16 scale (4.125 bits/elem, FWHT-TurboQuant 4-bit)
};

[[nodiscard]] constexpr size_t kv_head_payload_bytes(VellumKvQuantMode mode, int32_t head_dim = 128) noexcept {
  switch (mode) {
    case VellumKvQuantMode::FP16:
      return static_cast<size_t>(head_dim) * sizeof(uint16_t);
    case VellumKvQuantMode::TQ8:
      return static_cast<size_t>(head_dim);
    case VellumKvQuantMode::TQ4:
      return static_cast<size_t>(head_dim / 2);
  }
  return static_cast<size_t>(head_dim) * sizeof(uint16_t);
}

[[nodiscard]] constexpr int32_t kv_subblock_count(int32_t head_dim) noexcept {
  return (head_dim >= 128 && (head_dim % 128) == 0) ? (head_dim / 128) : 1;
}

[[nodiscard]] constexpr size_t kv_head_scale_bytes(
    VellumKvQuantMode mode, int32_t head_dim = 128) noexcept {
  return (mode == VellumKvQuantMode::FP16)
             ? 0u
             : static_cast<size_t>(kv_subblock_count(head_dim)) * sizeof(uint16_t);
}

[[nodiscard]] constexpr size_t kv_head_total_bytes(
    VellumKvQuantMode mode, int32_t head_dim = 128) noexcept {
  return kv_head_payload_bytes(mode, head_dim) + kv_head_scale_bytes(mode, head_dim);
}

// Unified TurboQuant FWHT-128 symmetric INT4 matrix layout for [R, K] (K % 128 == 0):
//   [0 .. R*(K/128)*64)              : packed signed INT4 nibbles (4 x uint4 = 64 B / 128 elems)
//   [R*(K/128)*64 .. R*(K/128)*68)   : FP32 per-128-element scales (4 B / 128 elems)
[[nodiscard]] constexpr size_t tq4_fwht128_q_bytes(int32_t rows, int32_t cols) noexcept {
  return static_cast<size_t>(rows) * static_cast<size_t>(cols >> 7) * 64u;
}
[[nodiscard]] constexpr size_t tq4_fwht128_total_bytes(int32_t rows, int32_t cols) noexcept {
  return static_cast<size_t>(rows) * static_cast<size_t>(cols >> 7) * 68u;
}

// Exact E8 lattice magnitude scale for blk128 rescaled signed INT4 [-7..+7] (max mag 43 -> 7) * 0.25.
inline constexpr float kE8Blk128Int4SubScale = (43.0f / 7.0f) * 0.25f;

[[nodiscard]] constexpr const char* kv_quant_mode_name(VellumKvQuantMode mode) noexcept {
  switch (mode) {
    case VellumKvQuantMode::FP16:
      return "fp16";
    case VellumKvQuantMode::TQ8:
      return "tq8";
    case VellumKvQuantMode::TQ4:
      return "tq4";
  }
  return "fp16";
}

// Deterministic splitmix64-derived 128-bit sign vector for R = (1/sqrt(128)) * H_128 * diag(s).
// Bit (d & 31) of kFwhtSignMask[d >> 5] selects +1 (1) or -1 (0) for dimension d in [0, 128).
inline constexpr uint32_t kFwhtSignMask0 = 0x9e3779b9u;
inline constexpr uint32_t kFwhtSignMask1 = 0x7f4a7c15u;
inline constexpr uint32_t kFwhtSignMask2 = 0xf39cc060u;
inline constexpr uint32_t kFwhtSignMask3 = 0x4b9ace1du;
// Distinct sub-block salt for MQA-256 (sb=1 uses kFwhtSignMask* ^ kFwhtSb1Salt; sb=0 / hd=128 stay 0u).
inline constexpr uint32_t kFwhtSb1Salt   = 0x5bd1e995u;

inline constexpr float kInvSqrt128 = 0.08838834764831844f;
inline constexpr float kInvSqrt64 = 0.125f;  // Exact 1 / sqrt(64) = 1 / 8.

// Exact 16-level optimal Gaussian N(0,1) Lloyd-Max centroids (MSE = 0.009501, SNR = 20.22 dB),
// derived analytically from truncated-normal fixed-point iteration E[X | t_i < X < t_{i+1}].
inline constexpr std::array<float, 16> kTq4Centroids = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f,
};

// Exact 15 midpoints between consecutive kTq4Centroids for nearest-centroid search.
inline constexpr std::array<float, 15> kTq4Thresholds = {
    -2.4008034f, -1.8435318f, -1.4371388f, -1.0992858f,
    -0.7995498f, -0.5224037f, -0.2582216f,  0.0000000f,
     0.2582216f,  0.5224037f,  0.7995498f,  1.0992858f,
     1.4371388f,  1.8435318f,  2.4008034f,
};

[[nodiscard]] constexpr uint32_t splitmix32(uint32_t x) noexcept {
  x += 0x9e3779b9u;
  x = (x ^ (x >> 16u)) * 0x85ebca6bu;
  x = (x ^ (x >> 13u)) * 0xc2b2ae35u;
  return x ^ (x >> 16u);
}

// Per-(layer, kv_head) orthogonal sign-mask salt for NoPE KV decorrelation.
// Returns 0u (legacy unsalted mask) when layer_idx < 0.
[[nodiscard]] constexpr uint32_t fwht_kv_salt(int32_t layer_idx, int32_t kv_head) noexcept {
  return (layer_idx < 0)
             ? 0u
             : splitmix32(static_cast<uint32_t>(layer_idx) * 131u +
                          static_cast<uint32_t>(kv_head));
}

[[nodiscard]] constexpr float fwht_sign_for_dim(int32_t d, uint32_t salt = 0u) noexcept {
  const uint32_t word = ((d < 32)   ? kFwhtSignMask0
                         : (d < 64) ? kFwhtSignMask1
                         : (d < 96) ? kFwhtSignMask2
                                    : kFwhtSignMask3) ^ salt;
  return ((word >> static_cast<uint32_t>(d & 31)) & 1u) ? 1.0f : -1.0f;
}

// Branchless 4-step binary search into kTq4Centroids (0..15).
[[nodiscard]] constexpr uint8_t tq4_quantize_scalar(float xn) noexcept {
  uint32_t idx = (xn >= 0.0f) ? 8u : 0u;
  if (idx == 8u) {
    if (xn >= kTq4Thresholds[11]) {
      idx = (xn >= kTq4Thresholds[13]) ? ((xn >= kTq4Thresholds[14]) ? 15u : 14u)
                                       : ((xn >= kTq4Thresholds[12]) ? 13u : 12u);
    } else {
      idx = (xn >= kTq4Thresholds[9]) ? ((xn >= kTq4Thresholds[10]) ? 11u : 10u)
                                      : ((xn >= kTq4Thresholds[8]) ? 9u : 8u);
    }
  } else {
    if (xn >= kTq4Thresholds[3]) {
      idx = (xn >= kTq4Thresholds[5]) ? ((xn >= kTq4Thresholds[6]) ? 7u : 6u)
                                      : ((xn >= kTq4Thresholds[4]) ? 5u : 4u);
    } else {
      idx = (xn >= kTq4Thresholds[1]) ? ((xn >= kTq4Thresholds[2]) ? 3u : 2u)
                                      : ((xn >= kTq4Thresholds[0]) ? 1u : 0u);
    }
  }
  return static_cast<uint8_t>(idx);
}

// ---------------------------------------------------------------------------
// Host Reference Implementation (128-dim FWHT, TQ4, TQ8)
// ---------------------------------------------------------------------------

inline void fwht128_host(float* x, bool inverse, uint32_t salt = 0u) noexcept {
  if (!inverse) {
    for (int32_t d = 0; d < 128; ++d) x[d] *= fwht_sign_for_dim(d, salt);
  }
  for (int32_t h = 1; h < 128; h <<= 1) {
    for (int32_t i = 0; i < 128; i += (h << 1)) {
      for (int32_t j = i; j < i + h; ++j) {
        const float a = x[j];
        const float b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
    }
  }
  for (int32_t d = 0; d < 128; ++d) {
    x[d] *= kInvSqrt128;
    if (inverse) x[d] *= fwht_sign_for_dim(d, salt);
  }
}

inline void tq4_quantize_128_host(
    const float* x_in,
    bool is_key,
    uint8_t* out64,
    uint16_t* out_scale_f16,
    uint32_t salt = 0u) noexcept {
  float u[128];
  std::memcpy(u, x_in, sizeof(u));
  fwht128_host(u, /*inverse=*/false, salt);

  float uu = 0.0f;
  for (int32_t d = 0; d < 128; ++d) uu += u[d] * u[d];
  const float rms = std::sqrt(uu * (1.0f / 128.0f));
  if (!(rms > 1e-12f)) {
    std::memset(out64, 0, 64);
    *out_scale_f16 = 0u;
    return;
  }
  const float inv_rms = 1.0f / rms;
  uint8_t q[128];
  float uz = 0.0f;
  float zz = 0.0f;
  for (int32_t d = 0; d < 128; ++d) {
    const uint8_t qi = tq4_quantize_scalar(u[d] * inv_rms);
    q[d] = qi;
    const float c = kTq4Centroids[qi];
    uz += u[d] * c;
    zz += c * c;
  }
  const float alpha = is_key ? ((uz > 1e-12f) ? (uu / uz) : rms)
                             : ((zz > 1e-12f) ? (uz / zz) : rms);
  for (int32_t i = 0; i < 64; ++i) {
    out64[i] = static_cast<uint8_t>((q[2 * i] & 0x0fu) | ((q[2 * i + 1] & 0x0fu) << 4u));
  }
  *out_scale_f16 = quant::f32_to_f16(alpha);
}

inline void tq4_dequantize_128_host(
    const uint8_t* in64,
    uint16_t scale_f16,
    float* out_rot) noexcept {
  const float sc = quant::f16_to_f32(scale_f16);
  for (int32_t i = 0; i < 64; ++i) {
    const uint8_t b = in64[i];
    out_rot[2 * i] = kTq4Centroids[b & 0x0fu] * sc;
    out_rot[2 * i + 1] = kTq4Centroids[(b >> 4u) & 0x0fu] * sc;
  }
}

inline void tq8_quantize_128_host(
    const float* x_in,
    int8_t* out128,
    uint16_t* out_scale_f16,
    uint32_t salt = 0u) noexcept {
  float u[128];
  std::memcpy(u, x_in, sizeof(u));
  fwht128_host(u, /*inverse=*/false, salt);

  float amax = 0.0f;
  for (int32_t d = 0; d < 128; ++d) amax = std::max(amax, std::fabs(u[d]));
  if (!(amax > 1e-12f)) {
    std::memset(out128, 0, 128);
    *out_scale_f16 = 0u;
    return;
  }
  const float sc = amax / 127.0f;
  const float inv_sc = 127.0f / amax;
  for (int32_t d = 0; d < 128; ++d) {
    const int32_t qi = std::clamp(static_cast<int32_t>(std::lrintf(u[d] * inv_sc)), -127, 127);
    out128[d] = static_cast<int8_t>(qi);
  }
  *out_scale_f16 = quant::f32_to_f16(sc);
}

inline void tq8_dequantize_128_host(
    const int8_t* in128,
    uint16_t scale_f16,
    float* out_rot) noexcept {
  const float sc = quant::f16_to_f32(scale_f16);
  for (int32_t d = 0; d < 128; ++d) {
    out_rot[d] = static_cast<float>(in128[d]) * sc;
  }
}

// ---------------------------------------------------------------------------
// Multi-Block N*128 FWHT / TQ4 / TQ8 Helpers (e.g. head_dim = 256 B=2, 512 B=4)
// ---------------------------------------------------------------------------

inline bool fwht_n128_host(float* x, int32_t head_dim, bool inverse) noexcept {
  if (x == nullptr || head_dim < 128 || (head_dim % 128) != 0) return false;
  const int32_t n_blocks = head_dim / 128;
  for (int32_t b = 0; b < n_blocks; ++b) {
    fwht128_host(x + static_cast<size_t>(b) * 128u, inverse);
  }
  return true;
}

inline bool tq4_quantize_n128_host(
    const float* x_in,
    int32_t head_dim,
    bool is_key,
    uint8_t* out_payload,
    uint16_t* out_scales_f16) noexcept {
  if (x_in == nullptr || out_payload == nullptr || out_scales_f16 == nullptr ||
      head_dim < 128 || (head_dim % 128) != 0) {
    return false;
  }
  const int32_t n_blocks = head_dim / 128;
  for (int32_t b = 0; b < n_blocks; ++b) {
    tq4_quantize_128_host(
        x_in + static_cast<size_t>(b) * 128u,
        is_key,
        out_payload + static_cast<size_t>(b) * 64u,
        out_scales_f16 + b);
  }
  return true;
}

inline bool tq4_dequantize_n128_host(
    const uint8_t* in_payload,
    const uint16_t* in_scales_f16,
    int32_t head_dim,
    float* out_rot) noexcept {
  if (in_payload == nullptr || in_scales_f16 == nullptr || out_rot == nullptr ||
      head_dim < 128 || (head_dim % 128) != 0) {
    return false;
  }
  const int32_t n_blocks = head_dim / 128;
  for (int32_t b = 0; b < n_blocks; ++b) {
    tq4_dequantize_128_host(
        in_payload + static_cast<size_t>(b) * 64u,
        in_scales_f16[b],
        out_rot + static_cast<size_t>(b) * 128u);
  }
  return true;
}

inline bool tq8_quantize_n128_host(
    const float* x_in,
    int32_t head_dim,
    int8_t* out_payload,
    uint16_t* out_scales_f16) noexcept {
  if (x_in == nullptr || out_payload == nullptr || out_scales_f16 == nullptr ||
      head_dim < 128 || (head_dim % 128) != 0) {
    return false;
  }
  const int32_t n_blocks = head_dim / 128;
  for (int32_t b = 0; b < n_blocks; ++b) {
    tq8_quantize_128_host(
        x_in + static_cast<size_t>(b) * 128u,
        out_payload + static_cast<size_t>(b) * 128u,
        out_scales_f16 + b);
  }
  return true;
}

inline bool tq8_dequantize_n128_host(
    const int8_t* in_payload,
    const uint16_t* in_scales_f16,
    int32_t head_dim,
    float* out_rot) noexcept {
  if (in_payload == nullptr || in_scales_f16 == nullptr || out_rot == nullptr ||
      head_dim < 128 || (head_dim % 128) != 0) {
    return false;
  }
  const int32_t n_blocks = head_dim / 128;
  for (int32_t b = 0; b < n_blocks; ++b) {
    tq8_dequantize_128_host(
        in_payload + static_cast<size_t>(b) * 128u,
        in_scales_f16[b],
        out_rot + static_cast<size_t>(b) * 128u);
  }
  return true;
}

// Page-internal SoA layout helper for 64-token K/V pages (256-byte aligned).
// Layout per half (K or V): [page_payload (page_tokens * n_kv * hd_payload) |
//                            page_scales  (page_tokens * n_kv * B * 2 B)]
struct KvPageSoaLayout {
  VellumKvQuantMode mode = VellumKvQuantMode::FP16;
  int32_t page_tokens = 64;
  int32_t n_kv_heads = 1;
  int32_t head_dim = 256;

  [[nodiscard]] constexpr size_t half_payload_bytes() const noexcept {
    return static_cast<size_t>(page_tokens) * static_cast<size_t>(n_kv_heads) *
           kv_head_payload_bytes(mode, head_dim);
  }
  [[nodiscard]] constexpr size_t half_scale_bytes() const noexcept {
    return static_cast<size_t>(page_tokens) * static_cast<size_t>(n_kv_heads) *
           kv_head_scale_bytes(mode, head_dim);
  }
  [[nodiscard]] constexpr size_t half_stride_bytes() const noexcept {
    const size_t raw = half_payload_bytes() + half_scale_bytes();
    return (raw + 255u) & ~size_t(255u);
  }
  [[nodiscard]] constexpr size_t page_bytes() const noexcept {
    return 2u * half_stride_bytes();
  }
  [[nodiscard]] constexpr size_t token_payload_offset(
      bool is_v, int32_t tok_in_page, int32_t kv_head) const noexcept {
    const size_t base = is_v ? half_stride_bytes() : 0u;
    const size_t row = (static_cast<size_t>(tok_in_page) * static_cast<size_t>(n_kv_heads) +
                        static_cast<size_t>(kv_head)) *
                       kv_head_payload_bytes(mode, head_dim);
    return base + row;
  }
  [[nodiscard]] constexpr size_t token_scale_offset(
      bool is_v, int32_t tok_in_page, int32_t kv_head) const noexcept {
    const size_t base = (is_v ? half_stride_bytes() : 0u) + half_payload_bytes();
    const size_t row = (static_cast<size_t>(tok_in_page) * static_cast<size_t>(n_kv_heads) +
                        static_cast<size_t>(kv_head)) *
                       kv_head_scale_bytes(mode, head_dim);
    return base + row;
  }
};

// ---------------------------------------------------------------------------
// Host Reference Implementation (64-dim FWHT, TQ4, TQ8 — e.g. Hearth head_dim=64)
// ---------------------------------------------------------------------------

inline void fwht64_host(float* x, bool inverse) noexcept {
  if (!inverse) {
    for (int32_t d = 0; d < 64; ++d) x[d] *= fwht_sign_for_dim(d);
  }
  for (int32_t h = 1; h < 64; h <<= 1) {
    for (int32_t i = 0; i < 64; i += (h << 1)) {
      for (int32_t j = i; j < i + h; ++j) {
        const float a = x[j];
        const float b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
    }
  }
  for (int32_t d = 0; d < 64; ++d) {
    x[d] *= kInvSqrt64;
    if (inverse) x[d] *= fwht_sign_for_dim(d);
  }
}

inline void tq4_quantize_64_host(
    const float* x_in,
    bool is_key,
    uint8_t* out32,
    uint16_t* out_scale_f16) noexcept {
  float u[64];
  std::memcpy(u, x_in, sizeof(u));
  fwht64_host(u, /*inverse=*/false);

  float uu = 0.0f;
  for (int32_t d = 0; d < 64; ++d) uu += u[d] * u[d];
  const float rms = std::sqrt(uu * (1.0f / 64.0f));
  if (!(rms > 1e-12f)) {
    std::memset(out32, 0, 32);
    *out_scale_f16 = 0u;
    return;
  }
  const float inv_rms = 1.0f / rms;
  uint8_t q[64];
  float uz = 0.0f;
  float zz = 0.0f;
  for (int32_t d = 0; d < 64; ++d) {
    const uint8_t qi = tq4_quantize_scalar(u[d] * inv_rms);
    q[d] = qi;
    const float c = kTq4Centroids[qi];
    uz += u[d] * c;
    zz += c * c;
  }
  const float alpha = is_key ? ((uz > 1e-12f) ? (uu / uz) : rms)
                             : ((zz > 1e-12f) ? (uz / zz) : rms);
  for (int32_t i = 0; i < 32; ++i) {
    out32[i] = static_cast<uint8_t>((q[2 * i] & 0x0fu) | ((q[2 * i + 1] & 0x0fu) << 4u));
  }
  *out_scale_f16 = quant::f32_to_f16(alpha);
}

inline void tq4_dequantize_64_host(
    const uint8_t* in32,
    uint16_t scale_f16,
    float* out_rot) noexcept {
  const float sc = quant::f16_to_f32(scale_f16);
  for (int32_t i = 0; i < 32; ++i) {
    const uint8_t b = in32[i];
    out_rot[2 * i] = kTq4Centroids[b & 0x0fu] * sc;
    out_rot[2 * i + 1] = kTq4Centroids[(b >> 4u) & 0x0fu] * sc;
  }
}

inline void tq8_quantize_64_host(
    const float* x_in,
    int8_t* out64,
    uint16_t* out_scale_f16) noexcept {
  float u[64];
  std::memcpy(u, x_in, sizeof(u));
  fwht64_host(u, /*inverse=*/false);

  float amax = 0.0f;
  for (int32_t d = 0; d < 64; ++d) amax = std::max(amax, std::fabs(u[d]));
  if (!(amax > 1e-12f)) {
    std::memset(out64, 0, 64);
    *out_scale_f16 = 0u;
    return;
  }
  const float sc = amax / 127.0f;
  const float inv_sc = 127.0f / amax;
  for (int32_t d = 0; d < 64; ++d) {
    const int32_t qi = std::clamp(static_cast<int32_t>(std::lrintf(u[d] * inv_sc)), -127, 127);
    out64[d] = static_cast<int8_t>(qi);
  }
  *out_scale_f16 = quant::f32_to_f16(sc);
}

inline void tq8_dequantize_64_host(
    const int8_t* in64,
    uint16_t scale_f16,
    float* out_rot) noexcept {
  const float sc = quant::f16_to_f32(scale_f16);
  for (int32_t d = 0; d < 64; ++d) {
    out_rot[d] = static_cast<float>(in64[d]) * sc;
  }
}

// ---------------------------------------------------------------------------
// AMD RDNA3.5 (gfx1151) Wave32 Device Helpers (Zero Spill, ~15 Instructions)
// ---------------------------------------------------------------------------
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

__device__ __forceinline__ uint32_t dev_splitmix32(uint32_t x) noexcept {
  x += 0x9e3779b9u;
  x = (x ^ (x >> 16u)) * 0x85ebca6bu;
  x = (x ^ (x >> 13u)) * 0xc2b2ae35u;
  return x ^ (x >> 16u);
}

__device__ __forceinline__ uint32_t dev_fwht_kv_salt(int32_t layer_idx, int32_t kv_head) noexcept {
  return (layer_idx < 0)
             ? 0u
             : dev_splitmix32(static_cast<uint32_t>(layer_idx) * 131u +
                              static_cast<uint32_t>(kv_head));
}

__device__ __forceinline__ float dev_fwht_sign(int32_t d, uint32_t salt = 0u) noexcept {
  const uint32_t word = ((d < 32)   ? kFwhtSignMask0
                         : (d < 64) ? kFwhtSignMask1
                         : (d < 96) ? kFwhtSignMask2
                                    : kFwhtSignMask3) ^ salt;
  return ((word >> static_cast<uint32_t>(d & 31)) & 1u) ? 1.0f : -1.0f;
}

__device__ __forceinline__ float dev_tq4_centroid(uint32_t idx) noexcept {
  static constexpr float kC[16] = {
      -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
      -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
       0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
       1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f,
  };
  return kC[idx & 15u];
}

__device__ __forceinline__ uint32_t dev_tq4_quantize(float xn) noexcept {
  if (xn >= 0.0f) {
    if (xn >= 1.0992858f) {
      return (xn >= 1.8435318f) ? ((xn >= 2.4008034f) ? 15u : 14u)
                                : ((xn >= 1.4371388f) ? 13u : 12u);
    } else {
      return (xn >= 0.5224037f) ? ((xn >= 0.7995498f) ? 11u : 10u)
                                : ((xn >= 0.2582216f) ? 9u : 8u);
    }
  } else {
    if (xn >= -1.0992858f) {
      return (xn >= -0.5224037f) ? ((xn >= -0.2582216f) ? 7u : 6u)
                                 : ((xn >= -0.7995498f) ? 5u : 4u);
    } else {
      return (xn >= -1.8435318f) ? ((xn >= -1.4371388f) ? 3u : 2u)
                                 : ((xn >= -2.4008034f) ? 1u : 0u);
    }
  }
}

// In-place Wave32 128-dim FWHT for contiguous float4 layout (lane holds d = lane*4 + {0,1,2,3}).
__device__ __forceinline__ void dev_fwht128_wave32_contig(
    float4& v, int32_t lane, bool inverse, uint32_t salt = 0u) noexcept {
  const int32_t d4 = lane << 2;
  if (!inverse) {
    v.x *= dev_fwht_sign(d4 + 0, salt);
    v.y *= dev_fwht_sign(d4 + 1, salt);
    v.z *= dev_fwht_sign(d4 + 2, salt);
    v.w *= dev_fwht_sign(d4 + 3, salt);
  }
  // Stage 0 (stride 1) & Stage 1 (stride 2): pure in-register, zero shuffles.
  {
    const float a0 = v.x + v.y, b0 = v.x - v.y;
    const float a1 = v.z + v.w, b1 = v.z - v.w;
    v.x = a0 + a1;
    v.y = b0 + b1;
    v.z = a0 - a1;
    v.w = b0 - b1;
  }
  // Stages 2..6 (strides 4, 8, 16, 32, 64): 5 Wave32 XOR butterflies.
#pragma unroll
  for (int32_t mask = 1; mask < 32; mask <<= 1) {
    const float sgn = (lane & mask) ? -1.0f : 1.0f;
    const float px = __shfl_xor(v.x, mask, 32);
    const float py = __shfl_xor(v.y, mask, 32);
    const float pz = __shfl_xor(v.z, mask, 32);
    const float pw = __shfl_xor(v.w, mask, 32);
    v.x = px + sgn * v.x;
    v.y = py + sgn * v.y;
    v.z = pz + sgn * v.z;
    v.w = pw + sgn * v.w;
    // Correct sign when (lane & mask) == 1: want (partner - self) = px - v.x (already px + (-1)*v.x).
    // When (lane & mask) == 0: want (self + partner) = v.x + px (already px + (+1)*v.x).
  }
  v.x *= kInvSqrt128;
  v.y *= kInvSqrt128;
  v.z *= kInvSqrt128;
  v.w *= kInvSqrt128;
  if (inverse) {
    v.x *= dev_fwht_sign(d4 + 0, salt);
    v.y *= dev_fwht_sign(d4 + 1, salt);
    v.z *= dev_fwht_sign(d4 + 2, salt);
    v.w *= dev_fwht_sign(d4 + 3, salt);
  }
}

// Wave32 TurboQuant FWHT-128 symmetric INT4 [-7..+7] quantizer (lane holds 4 contiguous elems d4..d4+3).
// Applies orthogonal R = (1/sqrt(128)) * H_128 * diag(s), computes MSE-optimal Gaussian 15-level
// clip = min(absmax, 2.60f * rms) (~20.0 dB SNR), packs 4 nibbles into out_u16, returns out_scale.
__device__ __forceinline__ void dev_tq4_fwht128_quant_wave32(
    float4 v, int32_t lane, uint16_t& out_u16, float& out_scale) noexcept {
  dev_fwht128_wave32_contig(v, lane, /*inverse=*/false);
  float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    ss += __shfl_xor(ss, off, 32);
    mx = fmaxf(mx, __shfl_xor(mx, off, 32));
  }
  const float rms = sqrtf(ss * (1.0f / 128.0f));
  const float clip = fminf(mx, 2.60f * rms);
  const float inv = (clip > 1e-30f) ? (7.0f / clip) : 0.0f;
  auto q4 = [inv](float x) __attribute__((always_inline)) -> uint32_t {
    const int32_t q = __float2int_rn(fmaxf(-7.0f, fminf(7.0f, x * inv)));
    return static_cast<uint32_t>(q) & 0xfu;
  };
  out_u16 = static_cast<uint16_t>(
      q4(v.x) | (q4(v.y) << 4u) | (q4(v.z) << 8u) | (q4(v.w) << 12u));
  out_scale = clip * (1.0f / 7.0f);
}

// Pack 8 E8 lattice bytes (each in {8, 25, 43}) into 8 unsigned 4-bit nibbles in {1, 3, 5}.
// Formula ((b >> 4) << 1) | 1 maps 8->1, 25->3, 43->5 branchlessly.
__device__ __forceinline__ uint32_t dev_e8_u64_to_i4_nibbles(uint64_t g64) noexcept {
  uint32_t out = 0u;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const uint32_t b = static_cast<uint32_t>((g64 >> (i * 8)) & 0xffu);
    const uint32_t m = (((b >> 4u) << 1u) | 1u) & 0xfu;
    out |= (m << (i * 4));
  }
  return out;
}

// Expand 8 sign bits into 8 1-bit-per-nibble masks (0x0 or 0x1 per 4-bit slot).
__device__ __forceinline__ uint32_t dev_sign8_to_nmask1(uint32_t s8) noexcept {
  uint32_t out = 0u;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    if ((s8 >> i) & 1u) out |= (1u << (i * 4));
  }
  return out;
}

// Compute quantized INT4 magnitude levels {q0, q1, q2} in [0..7] for an E8 sub-block with
// relative scale ratio r = (0.5 + ls) / (0.5 + max_ls) in (0, 1].
__device__ __forceinline__ void dev_e8_qlevels(
    float r, uint32_t& q0, uint32_t& q1, uint32_t& q2) noexcept {
  q0 = static_cast<uint32_t>(__float2int_rn(r * (56.0f / 43.0f)));
  q1 = static_cast<uint32_t>(__float2int_rn(r * (175.0f / 43.0f)));
  q2 = static_cast<uint32_t>(__float2int_rn(r * 7.0f));
}

// Map 8 packed E8 nibbles (c in {1,3,5}^8) + 8-nibble sign mask smask1 (0x0/0x1 per nibble) +
// sub-block quantized magnitudes {q0, q1, q2} into 8 exact signed 2's-complement INT4 nibbles
// in [-7..+7] with zero cross-nibble carry (even when a magnitude rounds to 0).
__device__ __forceinline__ uint32_t dev_e8_scale_sign_i4(
    uint32_t c, uint32_t smask1, uint32_t q0, uint32_t q1, uint32_t q2) noexcept {
  const uint32_t m1 = (c >> 1u) & 0x11111111u;
  const uint32_t m2 = (c >> 2u) & 0x11111111u;
  const uint32_t m0 = 0x11111111u ^ m1 ^ m2;
  const uint32_t mag = m0 * q0 + m1 * q1 + m2 * q2;
  const uint32_t nz1 = (mag | (mag >> 1u) | (mag >> 2u)) & 0x11111111u;
  const uint32_t sm1 = smask1 & nz1;
  return (mag ^ (sm1 * 15u)) + sm1;
}

// D4 odd-lattice (IQ3_S) per-128 INT4 scale multiplier: max odd coord in the 512-entry
// IQ3_S codebook is 11 ({1,3,5,7,9,11}), mapped onto signed INT4 [-7..+7].
inline constexpr float kD4Iq3sBlk128Int4SubScale = 11.0f / 7.0f;

// Convert 4 packed IQ3_S odd coordinates (each byte in {1,3,5,7,9,11}) into a 4-byte
// v_perm_b32 selector with each byte (c >> 1) in {0,1,2,3,4,5}.
__device__ __forceinline__ uint32_t dev_d4_iq3s_u32_to_perm_sel(uint32_t g32) noexcept {
  return (g32 >> 1u) & 0x07070707u;
}

// Compute the 6 quantized INT4 magnitude levels q[0..5] in [0..7] for an IQ3_S sub-block
// with relative scale ratio r = (1 + 2*nib) / (1 + 2*max_nib) in (0, 1], packed as 6 bytes
// into uint2 { q0|(q1<<8)|(q2<<16)|(q3<<24), q4|(q5<<8) } for single-cycle v_perm_b32.
__device__ __forceinline__ uint2 dev_d4_iq3s_qlevels(float r) noexcept {
  const float s = r * (7.0f / 11.0f);
  const uint32_t q0 = static_cast<uint32_t>(__float2int_rn(s * 1.0f)) & 7u;
  const uint32_t q1 = static_cast<uint32_t>(__float2int_rn(s * 3.0f)) & 7u;
  const uint32_t q2 = static_cast<uint32_t>(__float2int_rn(s * 5.0f)) & 7u;
  const uint32_t q3 = static_cast<uint32_t>(__float2int_rn(s * 7.0f)) & 7u;
  const uint32_t q4 = static_cast<uint32_t>(__float2int_rn(s * 9.0f)) & 7u;
  const uint32_t q5 = static_cast<uint32_t>(__float2int_rn(s * 11.0f)) & 7u;
  return make_uint2(
      q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u),
      q4 | (q5 << 8u));
}

// Map two 4-coord IQ3_S perm selectors (sel0, sel1) + 6-byte quantized magnitude LUT qlut
// + 8-nibble sign mask smask1 into 8 signed 2's-complement INT4 nibbles in [-7..+7].
__device__ __forceinline__ uint32_t dev_d4_iq3s_scale_sign_i4(
    uint32_t sel0, uint32_t sel1, uint2 qlut, uint32_t smask1) noexcept {
#if defined(__gfx1151__) || defined(__CUDACC__)
  const uint32_t m0 = __builtin_amdgcn_perm(qlut.y, qlut.x, sel0);
  const uint32_t m1 = __builtin_amdgcn_perm(qlut.y, qlut.x, sel1);
#else
  auto pick4 = [&](uint32_t sel) noexcept -> uint32_t {
    uint32_t out = 0u;
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      const uint32_t idx = (sel >> (i * 8)) & 7u;
      const uint32_t v = (idx < 4u) ? ((qlut.x >> (idx * 8u)) & 0xffu)
                                    : ((qlut.y >> ((idx - 4u) * 8u)) & 0xffu);
      out |= (v << (i * 8));
    }
    return out;
  };
  const uint32_t m0 = pick4(sel0);
  const uint32_t m1 = pick4(sel1);
#endif
  const uint32_t lo4 = (m0 & 0x000f000fu) | ((m0 & 0x0f000f00u) >> 4u);
  const uint32_t hi4 = (m1 & 0x000f000fu) | ((m1 & 0x0f000f00u) >> 4u);
  const uint32_t mag = (lo4 & 0xffu) | ((lo4 >> 8u) & 0xff00u) |
                       ((hi4 & 0xffu) << 16u) | ((hi4 & 0xff0000u) << 8u);
  const uint32_t nz1 = (mag | (mag >> 1u) | (mag >> 2u)) & 0x11111111u;
  const uint32_t sm1 = smask1 & nz1;
  return (mag ^ (sm1 * 15u)) + sm1;
}

// Wave32 plain (no-FWHT) per-128 symmetric INT4 [-7..+7] quantizer with least-squares scale.
__device__ __forceinline__ void dev_i4_blk128_quant_wave32(
    float4 v, int32_t lane, uint16_t& out_u16, float& out_scale) noexcept {
  (void)lane;
  float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor(mx, off, 32));
  }
  const float inv = (mx > 1e-30f) ? (7.0f / mx) : 0.0f;
  const int32_t q0 = __float2int_rn(fmaxf(-7.0f, fminf(7.0f, v.x * inv)));
  const int32_t q1 = __float2int_rn(fmaxf(-7.0f, fminf(7.0f, v.y * inv)));
  const int32_t q2 = __float2int_rn(fmaxf(-7.0f, fminf(7.0f, v.z * inv)));
  const int32_t q3 = __float2int_rn(fmaxf(-7.0f, fminf(7.0f, v.w * inv)));
  const float f0 = static_cast<float>(q0), f1 = static_cast<float>(q1);
  const float f2 = static_cast<float>(q2), f3 = static_cast<float>(q3);
  float xq = fmaf(v.x, f0, fmaf(v.y, f1, fmaf(v.z, f2, v.w * f3)));
  float qq = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3)));
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    xq += __shfl_xor(xq, off, 32);
    qq += __shfl_xor(qq, off, 32);
  }
  out_u16 = static_cast<uint16_t>(
      (static_cast<uint32_t>(q0) & 0xfu) |
      ((static_cast<uint32_t>(q1) & 0xfu) << 4u) |
      ((static_cast<uint32_t>(q2) & 0xfu) << 8u) |
      ((static_cast<uint32_t>(q3) & 0xfu) << 12u));
  out_scale = (qq > 0.0f) ? (xq / qq) : 0.0f;
}

// In-place Wave32 128-dim FWHT for strided layout (lane holds d = lane + i*32, i in 0..3).
// Used directly inside split-KV reduce with zero transposes!
__device__ __forceinline__ void dev_fwht128_wave32_strided(
    float o[4], int32_t lane, bool inverse, uint32_t salt = 0u) noexcept {
  if (!inverse) {
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] *= dev_fwht_sign(lane + i * 32, salt);
  }
  // Stages 0..4 (strides 1, 2, 4, 8, 16): 5 Wave32 XOR butterflies on lane.
#pragma unroll
  for (int32_t mask = 1; mask < 32; mask <<= 1) {
    const float sgn = (lane & mask) ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float p = __shfl_xor(o[i], mask, 32);
      o[i] = p + sgn * o[i];
    }
  }
  // Stages 5..6 (strides 32, 64): pure in-register across o[0..3].
  {
    const float a0 = o[0] + o[1], b0 = o[0] - o[1];
    const float a1 = o[2] + o[3], b1 = o[2] - o[3];
    o[0] = (a0 + a1) * kInvSqrt128;
    o[1] = (b0 + b1) * kInvSqrt128;
    o[2] = (a0 - a1) * kInvSqrt128;
    o[3] = (b0 - b1) * kInvSqrt128;
  }
  if (inverse) {
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] *= dev_fwht_sign(lane + i * 32, salt);
  }
}

// In-place Wave32 64-dim FWHT for contiguous float2 layout (lane holds d = lane*2 + {0,1}).
__device__ __forceinline__ void dev_fwht64_wave32_contig(
    float2& v, int32_t lane, bool inverse) noexcept {
  const int32_t d2 = lane << 1;
  if (!inverse) {
    v.x *= dev_fwht_sign(d2 + 0);
    v.y *= dev_fwht_sign(d2 + 1);
  }
  // Stage 0 (stride 1): pure in-register, zero shuffles.
  {
    const float a = v.x + v.y;
    const float b = v.x - v.y;
    v.x = a;
    v.y = b;
  }
  // Stages 1..5 (strides 2, 4, 8, 16, 32): 5 Wave32 XOR butterflies.
#pragma unroll
  for (int32_t mask = 1; mask < 32; mask <<= 1) {
    const float sgn = (lane & mask) ? -1.0f : 1.0f;
    const float px = __shfl_xor(v.x, mask, 32);
    const float py = __shfl_xor(v.y, mask, 32);
    v.x = px + sgn * v.x;
    v.y = py + sgn * v.y;
  }
  v.x *= kInvSqrt64;
  v.y *= kInvSqrt64;
  if (inverse) {
    v.x *= dev_fwht_sign(d2 + 0);
    v.y *= dev_fwht_sign(d2 + 1);
  }
}

// In-place Wave32 64-dim FWHT for strided layout (lane holds d = lane + i*32, i in 0..1).
// Used directly inside Hearth split-KV reduce and prefill writeback with zero transposes!
__device__ __forceinline__ void dev_fwht64_wave32_strided(
    float o[2], int32_t lane, bool inverse) noexcept {
  if (!inverse) {
    o[0] *= dev_fwht_sign(lane);
    o[1] *= dev_fwht_sign(lane + 32);
  }
  // Stages 0..4 (strides 1, 2, 4, 8, 16): 5 Wave32 XOR butterflies.
#pragma unroll
  for (int32_t mask = 1; mask < 32; mask <<= 1) {
    const float sgn = (lane & mask) ? -1.0f : 1.0f;
    const float p0 = __shfl_xor(o[0], mask, 32);
    const float p1 = __shfl_xor(o[1], mask, 32);
    o[0] = p0 + sgn * o[0];
    o[1] = p1 + sgn * o[1];
  }
  // Stage 5 (stride 32): pure in-register across o[0..1].
  {
    const float a = (o[0] + o[1]) * kInvSqrt64;
    const float b = (o[0] - o[1]) * kInvSqrt64;
    o[0] = a;
    o[1] = b;
  }
  if (inverse) {
    o[0] *= dev_fwht_sign(lane);
    o[1] *= dev_fwht_sign(lane + 32);
  }
}

// 1-instruction Wave32 permute LUT for TQ4 centroids (ZERO .rodata global loads!).
// Call `dev_tq4_lut_init(lane)` ONCE outside the KV loop; each centroid lookup is
// a single `ds_bpermute_b32` (`__shfl` width=16).
__device__ __forceinline__ float dev_tq4_lut_init(int32_t lane) noexcept {
  const uint32_t i = static_cast<uint32_t>(lane & 15);
  const uint32_t m = (i < 8u) ? (7u - i) : (i - 8u);
  float v = 0.1283950f;
  if (m == 1u) v = 0.3880483f;
  else if (m == 2u) v = 0.6567591f;
  else if (m == 3u) v = 0.9423405f;
  else if (m == 4u) v = 1.2562312f;
  else if (m == 5u) v = 1.6180464f;
  else if (m == 6u) v = 2.0690172f;
  else if (m == 7u) v = 2.7325896f;
  return (i < 8u) ? -v : v;
}

__device__ __forceinline__ float2 dev_tq4_unpack2_lut_f32(
    uint8_t packed2, float lut_reg, float sc) noexcept {
  const float c0 = __shfl(lut_reg, static_cast<int>(packed2 & 0x0fu), 16);
  const float c1 = __shfl(lut_reg, static_cast<int>((packed2 >> 4u) & 0x0fu), 16);
  return make_float2(c0 * sc, c1 * sc);
}

// Unpack 4 consecutive 4-bit nibbles into float4 via 1-instruction Wave32 permute LUT (0 .rodata loads).
__device__ __forceinline__ float4 dev_tq4_unpack4_lut_f32(
    uint16_t packed4, float lut_reg, float sc) noexcept {
  const float c0 = __shfl(lut_reg, static_cast<int>(packed4 & 0x0fu), 16);
  const float c1 = __shfl(lut_reg, static_cast<int>((packed4 >> 4u) & 0x0fu), 16);
  const float c2 = __shfl(lut_reg, static_cast<int>((packed4 >> 8u) & 0x0fu), 16);
  const float c3 = __shfl(lut_reg, static_cast<int>((packed4 >> 12u) & 0x0fu), 16);
  return make_float4(c0 * sc, c1 * sc, c2 * sc, c3 * sc);
}

// Unpack 8 consecutive 4-bit nibbles into 8 x fp16_t (uint4) via Wave32 permute LUT (0 .rodata loads).
__device__ __forceinline__ uint4 dev_tq4_unpack8_lut_f16(
    uint32_t packed8, float lut_reg, float sc) noexcept {
  kps::keel::gpu_compat::fp16_t h[8];
  h[0] = static_cast<kps::keel::gpu_compat::fp16_t>(__shfl(lut_reg, static_cast<int>(packed8 & 0x0fu), 16) * sc);
  h[1] = static_cast<kps::keel::gpu_compat::fp16_t>(__shfl(lut_reg, static_cast<int>((packed8 >> 4u) & 0x0fu), 16) * sc);
  h[2] = static_cast<kps::keel::gpu_compat::fp16_t>(__shfl(lut_reg, static_cast<int>((packed8 >> 8u) & 0x0fu), 16) * sc);
  h[3] = static_cast<kps::keel::gpu_compat::fp16_t>(__shfl(lut_reg, static_cast<int>((packed8 >> 12u) & 0x0fu), 16) * sc);
  h[4] = static_cast<kps::keel::gpu_compat::fp16_t>(__shfl(lut_reg, static_cast<int>((packed8 >> 16u) & 0x0fu), 16) * sc);
  h[5] = static_cast<kps::keel::gpu_compat::fp16_t>(__shfl(lut_reg, static_cast<int>((packed8 >> 20u) & 0x0fu), 16) * sc);
  h[6] = static_cast<kps::keel::gpu_compat::fp16_t>(__shfl(lut_reg, static_cast<int>((packed8 >> 24u) & 0x0fu), 16) * sc);
  h[7] = static_cast<kps::keel::gpu_compat::fp16_t>(__shfl(lut_reg, static_cast<int>((packed8 >> 28u) & 0x0fu), 16) * sc);
  uint4 out;
  __builtin_memcpy(&out, h, 16);
  return out;
}

// Unpack 2 consecutive 4-bit nibbles (1 byte) into float2 scaled by `sc`.
__device__ __forceinline__ float2 dev_tq4_unpack2_f32(uint8_t packed2, float sc) noexcept {
  return make_float2(
      dev_tq4_centroid(packed2 & 0x0fu) * sc,
      dev_tq4_centroid((packed2 >> 4u) & 0x0fu) * sc);
}

// Unpack 2 consecutive int8 values (uint16_t) into float2 scaled by `sc`.
__device__ __forceinline__ float2 dev_tq8_unpack2_f32(uint16_t packed2, float sc) noexcept {
  return make_float2(
      static_cast<float>(static_cast<int8_t>(packed2 & 0xffu)) * sc,
      static_cast<float>(static_cast<int8_t>((packed2 >> 8u) & 0xffu)) * sc);
}

// Unpack 4 consecutive 4-bit nibbles (2 bytes) into float4 scaled by `sc`.
__device__ __forceinline__ float4 dev_tq4_unpack4_f32(uint16_t packed4, float sc) noexcept {
  return make_float4(
      dev_tq4_centroid(packed4 & 0x0fu) * sc,
      dev_tq4_centroid((packed4 >> 4u) & 0x0fu) * sc,
      dev_tq4_centroid((packed4 >> 8u) & 0x0fu) * sc,
      dev_tq4_centroid((packed4 >> 12u) & 0x0fu) * sc);
}

// Unpack 8 consecutive 4-bit nibbles (4 bytes) into uint4 (8 x kps::keel::gpu_compat::fp16_t) scaled by `sc`.
__device__ __forceinline__ uint4 dev_tq4_unpack8_f16(uint32_t packed8, float sc) noexcept {
  kps::keel::gpu_compat::fp16_t h[8];
  h[0] = static_cast<kps::keel::gpu_compat::fp16_t>(dev_tq4_centroid(packed8 & 0x0fu) * sc);
  h[1] = static_cast<kps::keel::gpu_compat::fp16_t>(dev_tq4_centroid((packed8 >> 4u) & 0x0fu) * sc);
  h[2] = static_cast<kps::keel::gpu_compat::fp16_t>(dev_tq4_centroid((packed8 >> 8u) & 0x0fu) * sc);
  h[3] = static_cast<kps::keel::gpu_compat::fp16_t>(dev_tq4_centroid((packed8 >> 12u) & 0x0fu) * sc);
  h[4] = static_cast<kps::keel::gpu_compat::fp16_t>(dev_tq4_centroid((packed8 >> 16u) & 0x0fu) * sc);
  h[5] = static_cast<kps::keel::gpu_compat::fp16_t>(dev_tq4_centroid((packed8 >> 20u) & 0x0fu) * sc);
  h[6] = static_cast<kps::keel::gpu_compat::fp16_t>(dev_tq4_centroid((packed8 >> 24u) & 0x0fu) * sc);
  h[7] = static_cast<kps::keel::gpu_compat::fp16_t>(dev_tq4_centroid((packed8 >> 28u) & 0x0fu) * sc);
  uint4 out;
  __builtin_memcpy(&out, h, 16);
  return out;
}

// Unpack 4 consecutive int8 values (uint32_t) into float4 scaled by `sc`.
__device__ __forceinline__ float4 dev_tq8_unpack4_f32(uint32_t packed4, float sc) noexcept {
  return make_float4(
      static_cast<float>(static_cast<int8_t>(packed4 & 0xffu)) * sc,
      static_cast<float>(static_cast<int8_t>((packed4 >> 8u) & 0xffu)) * sc,
      static_cast<float>(static_cast<int8_t>((packed4 >> 16u) & 0xffu)) * sc,
      static_cast<float>(static_cast<int8_t>((packed4 >> 24u) & 0xffu)) * sc);
}

// Unpack 8 consecutive int8 values (uint2) into uint4 (8 x kps::keel::gpu_compat::fp16_t) scaled by `sc`.
__device__ __forceinline__ uint4 dev_tq8_unpack8_f16(uint2 packed8, float sc) noexcept {
  kps::keel::gpu_compat::fp16_t h[8];
  h[0] = static_cast<kps::keel::gpu_compat::fp16_t>(static_cast<float>(static_cast<int8_t>(packed8.x & 0xffu)) * sc);
  h[1] = static_cast<kps::keel::gpu_compat::fp16_t>(static_cast<float>(static_cast<int8_t>((packed8.x >> 8u) & 0xffu)) * sc);
  h[2] = static_cast<kps::keel::gpu_compat::fp16_t>(static_cast<float>(static_cast<int8_t>((packed8.x >> 16u) & 0xffu)) * sc);
  h[3] = static_cast<kps::keel::gpu_compat::fp16_t>(static_cast<float>(static_cast<int8_t>((packed8.x >> 24u) & 0xffu)) * sc);
  h[4] = static_cast<kps::keel::gpu_compat::fp16_t>(static_cast<float>(static_cast<int8_t>(packed8.y & 0xffu)) * sc);
  h[5] = static_cast<kps::keel::gpu_compat::fp16_t>(static_cast<float>(static_cast<int8_t>((packed8.y >> 8u) & 0xffu)) * sc);
  h[6] = static_cast<kps::keel::gpu_compat::fp16_t>(static_cast<float>(static_cast<int8_t>((packed8.y >> 16u) & 0xffu)) * sc);
  h[7] = static_cast<kps::keel::gpu_compat::fp16_t>(static_cast<float>(static_cast<int8_t>((packed8.y >> 24u) & 0xffu)) * sc);
  uint4 out;
  __builtin_memcpy(&out, h, 16);
  return out;
}

#endif  // __HIP_PLATFORM_AMD__ || __HIPCC__

}  // namespace kps::keel::tq_kv
