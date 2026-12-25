// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Zero-Scale Split Bit-Plane 2-Bit lm_head Shortlist.
//
// Single-source constants, options, host packer (from Q8_0 SOA or BF16 weights),
// and exact host reference for the two-regime vocab shortlist:
//   - Plane 0 (1-bit sign):      bit = (w >= 0) ? 1 : 0
//   - Plane 1 (1-bit magnitude): bit = (|w| >= 0.9816 * row_std) ? 1 : 0
//   - Per-row FP16 row_std scale (0.4 MB for V=202048) for non-unit-norm models.
//   - M == 1 (1b2b): Plane 0 -> K1 -> Plane 0+1 -> K2 -> exact Q8_0 gather.
//   - M >= 2 (or 2b): Plane 0+1 -> K2 (+ forced draft IDs) -> exact Q8_0 gather.
//
// All dot-product scoring uses branchless 4-bit-to-int8x4 unpacking against Q8_1
// activations: 1-bit {-1, +1} and 2-bit Lloyd-Max {-10, -3, +3, +10} (ratio
// 3.3333 vs exact Gaussian Lloyd-Max 1.5104 / 0.4528 = 3.3357, 0.07% delta).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace kps::keel {

enum class MuseLmHeadShortlistMode : uint8_t {
  Auto = 0,       // M==1: 1b->K1->2b->K2->Q8_0; M>=2: 2b->K2->Q8_0
  OneTwoBit = 1,  // Same as Auto; explicit opt-in label
  TwoBit = 2,     // Single-stage 2b->K2->Q8_0 for all M
  Off = 3,        // Disabled; always full exact lm_head
};

inline constexpr float kLmHeadLloydMaxThr = 0.9816f;
inline constexpr float kLmHeadLloydMaxLo = 0.4528f;
inline constexpr float kLmHeadLloydMaxHi = 1.5104f;
inline constexpr float kLmHead1bOptScale = 0.7978845608f;   // sqrt(2 / pi)
inline constexpr float kLmHead2bInt8Scale = 0.1510f;       // maps {-10,-3,+3,+10} to ~Lloyd-Max
inline constexpr float kLmHeadShortlistSentinel = -1e30f;  // finite sentinel outside shortlist
inline constexpr int32_t kLmHeadDefaultShortlistK = 1024;
inline constexpr int32_t kLmHeadDefaultShortlistK1 = 8192;
inline constexpr int32_t kLmHeadDefaultMinVocab = 32768;
inline constexpr int32_t kLmHeadMaxForceIds = 32;
inline constexpr int32_t kMuseLmHeadMaxForceIds = 256;
inline constexpr int32_t kLmHeadBatchChunkRows = 16;

namespace lm_head_sl {

inline uint16_t f32_to_f16(float f) noexcept {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(float));
  const uint32_t sign = (x >> 16u) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127 + 15;
  const uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  const uint32_t hm = mant >> 13u;
  const uint32_t rem = mant & 0x1FFFu;
  const uint32_t carry = (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) ? 1u : 0u;
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | hm) +
         static_cast<uint16_t>(carry);
}

inline float f16_to_f32(uint16_t h) noexcept {
  const uint32_t s = (static_cast<uint32_t>(h) >> 15u) & 1u;
  const uint32_t e = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
  const uint32_t m = static_cast<uint32_t>(h) & 0x3FFu;
  uint32_t out = 0u;
  if (e == 0u) {
    if (m != 0u) {
      int32_t sh = -14;
      uint32_t mm = m;
      while ((mm & 0x400u) == 0u) {
        mm <<= 1u;
        --sh;
      }
      mm &= 0x3FFu;
      out = (s << 31u) | (static_cast<uint32_t>(sh + 127) << 23u) | (mm << 13u);
    } else {
      out = s << 31u;
    }
  } else if (e == 31u) {
    out = (s << 31u) | 0x7F800000u | (m << 13u);
  } else {
    out = (s << 31u) | ((e + 112u) << 23u) | (m << 13u);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(float));
  return f;
}

inline float bf16_to_f32(uint16_t b) noexcept {
  const uint32_t u = static_cast<uint32_t>(b) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

inline uint32_t float_to_ordered_u32(float v) noexcept {
  uint32_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(float));
  if ((bits & 0x7FFFFFFFu) >= 0x7F800000u) return 0u;  // sanitize NaN/Inf below finite range
  const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return bits ^ mask;
}

inline float ordered_u32_to_float(uint32_t key) noexcept {
  const uint32_t mask = (key & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
  const uint32_t bits = key ^ mask;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(float));
  return f;
}

// Branchless 4-bit sign nibble -> packed int8x4 in {-1, +1}.
inline uint32_t unpack_1b_nibble_i8x4(uint32_t s4) noexcept {
  const uint32_t s_spread = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
  const uint32_t s_neg = (~s_spread) & 0x01010101u;
  return (s_neg * 0xFEu) | 0x01010101u;
}

// Branchless 4-bit (sign, mag) nibbles -> packed int8x4 in {-10, -3, +3, +10}.
inline uint32_t unpack_2b_nibble_i8x4(uint32_t s4, uint32_t m4) noexcept {
  const uint32_t s_spread = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
  const uint32_t m_spread = ((m4 & 0xFu) * 0x00204081u) & 0x01010101u;
  const uint32_t s_neg = (~s_spread) & 0x01010101u;
  const uint32_t mag = m_spread * 7u + 0x03030303u;
  return (mag ^ (s_neg * 0xFFu)) + s_neg;
}

inline int32_t dot_i8x4_host(uint32_t a, uint32_t b) noexcept {
  int32_t acc = 0;
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t ai = static_cast<int8_t>((a >> (i * 8)) & 0xFFu);
    const int32_t bi = static_cast<int8_t>((b >> (i * 8)) & 0xFFu);
    acc += ai * bi;
  }
  return acc;
}

inline size_t align_up(size_t v, size_t a) noexcept {
  return (v + a - 1u) & ~(a - 1u);
}

struct BitPlaneLayout {
  int32_t rows = 0;
  int32_t cols = 0;
  int32_t words_per_row = 0;
  size_t plane0_off = 0;
  size_t plane1_off = 0;
  size_t row_scale_off = 0;
  size_t total_bytes = 0;
};

inline BitPlaneLayout compute_bitplane_layout(int32_t rows, int32_t cols) noexcept {
  BitPlaneLayout L{};
  L.rows = rows;
  L.cols = cols;
  L.words_per_row = cols / 32;
  const size_t plane_bytes =
      static_cast<size_t>(rows) * static_cast<size_t>(L.words_per_row) * sizeof(uint32_t);
  L.plane0_off = 0u;
  L.plane1_off = align_up(plane_bytes, 256u);
  L.row_scale_off = align_up(L.plane1_off + plane_bytes, 256u);
  L.total_bytes = align_up(L.row_scale_off + static_cast<size_t>(rows) * sizeof(uint16_t), 256u);
  return L;
}

inline void pack_one_row_f32(
    const float* row,
    int32_t words_per_row,
    uint32_t* p0_row,
    uint32_t* p1_row,
    uint16_t* dst_scale) noexcept {
  const int32_t cols = words_per_row * 32;
  double sum_sq = 0.0;
  for (int32_t c = 0; c < cols; ++c) {
    const double v = static_cast<double>(row[c]);
    sum_sq += v * v;
  }
  const float row_std = (cols > 0) ? static_cast<float>(std::sqrt(sum_sq / cols)) : 0.0f;
  const float tau = kLmHeadLloydMaxThr * row_std;
  *dst_scale = f32_to_f16(row_std);
  for (int32_t w = 0; w < words_per_row; ++w) {
    const int32_t base = w * 32;
    uint32_t s_word = 0u;
    uint32_t m_word = 0u;
    for (int32_t b = 0; b < 32; ++b) {
      const float v = row[base + b];
      if (v >= 0.0f) s_word |= (1u << static_cast<uint32_t>(b));
      if (std::fabs(v) >= tau) m_word |= (1u << static_cast<uint32_t>(b));
    }
    p0_row[w] = s_word;
    p1_row[w] = m_word;
  }
}

// Pack Plane 0, Plane 1, and FP16 row_scale from Q8_0 SOA weights in parallel.
inline void pack_bitplanes_from_q8_soa(
    const int8_t* w_qs,
    const uint16_t* w_d,
    int32_t rows,
    int32_t cols,
    int32_t d_stride,
    uint8_t* dst_base,
    unsigned n_threads = 0u) {
  const BitPlaneLayout L = compute_bitplane_layout(rows, cols);
  uint32_t* p0 = reinterpret_cast<uint32_t*>(dst_base + L.plane0_off);
  uint32_t* p1 = reinterpret_cast<uint32_t*>(dst_base + L.plane1_off);
  uint16_t* rs = reinterpret_cast<uint16_t*>(dst_base + L.row_scale_off);
  const int32_t nblk = L.words_per_row;
  if (n_threads == 0u) {
    n_threads = std::min<unsigned>(16u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
  }
  auto do_range = [&](int32_t r0, int32_t r1) {
    for (int32_t r = r0; r < r1; ++r) {
      const int8_t* qrow = w_qs + static_cast<size_t>(r) * static_cast<size_t>(cols);
      const uint16_t* drow = w_d + static_cast<size_t>(r) * static_cast<size_t>(d_stride);
      double sum_sq = 0.0;
      for (int32_t b = 0; b < nblk; ++b) {
        const float d = f16_to_f32(drow[b]);
        const double d2 = static_cast<double>(d) * static_cast<double>(d);
        int32_t q2 = 0;
        const int8_t* qb = qrow + static_cast<size_t>(b) * 32u;
        for (int32_t i = 0; i < 32; ++i) {
          const int32_t q = static_cast<int32_t>(qb[i]);
          q2 += q * q;
        }
        sum_sq += d2 * static_cast<double>(q2);
      }
      const float row_std = (cols > 0) ? static_cast<float>(std::sqrt(sum_sq / cols)) : 0.0f;
      const float tau = kLmHeadLloydMaxThr * row_std;
      rs[r] = f32_to_f16(row_std);
      uint32_t* p0_row = p0 + static_cast<size_t>(r) * static_cast<size_t>(nblk);
      uint32_t* p1_row = p1 + static_cast<size_t>(r) * static_cast<size_t>(nblk);
      for (int32_t b = 0; b < nblk; ++b) {
        const float d = f16_to_f32(drow[b]);
        const float abs_d = std::fabs(d);
        const float q_tau = (abs_d > 0.0f) ? (tau / abs_d) : std::numeric_limits<float>::infinity();
        const bool neg_d = (d < 0.0f);
        const int8_t* qb = qrow + static_cast<size_t>(b) * 32u;
        uint32_t s_word = 0u;
        uint32_t m_word = 0u;
        for (int32_t i = 0; i < 32; ++i) {
          const int32_t q = static_cast<int32_t>(qb[i]);
          if (neg_d ? (q <= 0) : (q >= 0)) s_word |= (1u << static_cast<uint32_t>(i));
          if (static_cast<float>(std::abs(q)) >= q_tau) m_word |= (1u << static_cast<uint32_t>(i));
        }
        p0_row[b] = s_word;
        p1_row[b] = m_word;
      }
    }
  };
  if (rows >= 256 && n_threads > 1u) {
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    const int32_t chunk = (rows + static_cast<int32_t>(n_threads) - 1) / static_cast<int32_t>(n_threads);
    for (unsigned t = 0; t < n_threads; ++t) {
      const int32_t rb = static_cast<int32_t>(t) * chunk;
      const int32_t re = std::min(rows, rb + chunk);
      if (rb < re) workers.emplace_back(do_range, rb, re);
    }
    for (auto& th : workers) th.join();
  } else {
    do_range(0, rows);
  }
}

// Pack Plane 0, Plane 1, and FP16 row_scale from BF16 row-major weights in parallel.
inline void pack_bitplanes_from_bf16(
    const uint16_t* w_bf16,
    int32_t rows,
    int32_t cols,
    uint8_t* dst_base,
    unsigned n_threads = 0u) {
  const BitPlaneLayout L = compute_bitplane_layout(rows, cols);
  uint32_t* p0 = reinterpret_cast<uint32_t*>(dst_base + L.plane0_off);
  uint32_t* p1 = reinterpret_cast<uint32_t*>(dst_base + L.plane1_off);
  uint16_t* rs = reinterpret_cast<uint16_t*>(dst_base + L.row_scale_off);
  const int32_t wpr = L.words_per_row;
  if (n_threads == 0u) {
    n_threads = std::min<unsigned>(16u, std::max<unsigned>(1u, std::thread::hardware_concurrency()));
  }
  auto do_range = [&](int32_t r0, int32_t r1) {
    std::vector<float> tmp(static_cast<size_t>(cols));
    for (int32_t r = r0; r < r1; ++r) {
      const uint16_t* src = w_bf16 + static_cast<size_t>(r) * static_cast<size_t>(cols);
      for (int32_t c = 0; c < cols; ++c) tmp[static_cast<size_t>(c)] = bf16_to_f32(src[c]);
      pack_one_row_f32(tmp.data(), wpr,
                       p0 + static_cast<size_t>(r) * static_cast<size_t>(wpr),
                       p1 + static_cast<size_t>(r) * static_cast<size_t>(wpr),
                       &rs[r]);
    }
  };
  if (rows >= 256 && n_threads > 1u) {
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    const int32_t chunk = (rows + static_cast<int32_t>(n_threads) - 1) / static_cast<int32_t>(n_threads);
    for (unsigned t = 0; t < n_threads; ++t) {
      const int32_t rb = static_cast<int32_t>(t) * chunk;
      const int32_t re = std::min(rows, rb + chunk);
      if (rb < re) workers.emplace_back(do_range, rb, re);
    }
    for (auto& th : workers) th.join();
  } else {
    do_range(0, rows);
  }
}

inline void quant_x_q8_1_host(
    const float* x,
    int32_t cols,
    int8_t* out_qs,
    float* out_qd) noexcept {
  const int32_t nblk = cols / 32;
  for (int32_t b = 0; b < nblk; ++b) {
    const float* blk = x + static_cast<size_t>(b) * 32u;
    float amax = 0.0f;
    for (int32_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(blk[i]));
    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out_qd[b] = d;
    int8_t* qdst = out_qs + static_cast<size_t>(b) * 32u;
    for (int32_t i = 0; i < 32; ++i) {
      qdst[i] = static_cast<int8_t>(std::clamp(static_cast<int32_t>(std::lrint(blk[i] * id)), -127, 127));
    }
  }
}

// Host reference 1-bit sign dot product against Q8_1 vector (matches GPU bit-plane scoring).
inline float score_row_1b_q8(
    const uint32_t* p0_row,
    uint16_t row_scale_f16,
    int32_t nblk,
    const int8_t* x_qs,
    const float* x_qd) noexcept {
  float acc = 0.0f;
  for (int32_t b = 0; b < nblk; ++b) {
    const uint32_t sw = p0_row[b];
    const int8_t* xb = x_qs + static_cast<size_t>(b) * 32u;
    int32_t bsum = 0;
    for (int32_t k = 0; k < 8; ++k) {
      uint32_t xk = 0u;
      std::memcpy(&xk, xb + static_cast<size_t>(k) * 4u, sizeof(uint32_t));
      bsum += dot_i8x4_host(unpack_1b_nibble_i8x4(sw >> static_cast<uint32_t>(k * 4)), xk);
    }
    acc += x_qd[b] * static_cast<float>(bsum);
  }
  return acc * f16_to_f32(row_scale_f16) * kLmHead1bOptScale;
}

// Host reference 2-bit Lloyd-Max dot product against Q8_1 vector (matches GPU bit-plane scoring).
inline float score_row_2b_q8(
    const uint32_t* p0_row,
    const uint32_t* p1_row,
    uint16_t row_scale_f16,
    int32_t nblk,
    const int8_t* x_qs,
    const float* x_qd) noexcept {
  float acc = 0.0f;
  for (int32_t b = 0; b < nblk; ++b) {
    const uint32_t sw = p0_row[b];
    const uint32_t mw = p1_row[b];
    const int8_t* xb = x_qs + static_cast<size_t>(b) * 32u;
    int32_t bsum = 0;
    for (int32_t k = 0; k < 8; ++k) {
      uint32_t xk = 0u;
      std::memcpy(&xk, xb + static_cast<size_t>(k) * 4u, sizeof(uint32_t));
      bsum += dot_i8x4_host(
          unpack_2b_nibble_i8x4(sw >> static_cast<uint32_t>(k * 4),
                                mw >> static_cast<uint32_t>(k * 4)),
          xk);
    }
    acc += x_qd[b] * static_cast<float>(bsum);
  }
  return acc * f16_to_f32(row_scale_f16) * kLmHead2bInt8Scale;
}

// Exact host Q8_0 x Q8_1 dot product for one row (matches GPU gather kernel).
inline float dot_row_q8_0_q8_1(
    const int8_t* w_qs_row,
    const uint16_t* w_d_row,
    int32_t nblk,
    const int8_t* x_qs,
    const float* x_qd) noexcept {
  float acc = 0.0f;
  for (int32_t b = 0; b < nblk; ++b) {
    const int8_t* wb = w_qs_row + static_cast<size_t>(b) * 32u;
    const int8_t* xb = x_qs + static_cast<size_t>(b) * 32u;
    int32_t bsum = 0;
    for (int32_t i = 0; i < 32; ++i) bsum += static_cast<int32_t>(wb[i]) * static_cast<int32_t>(xb[i]);
    acc += (f16_to_f32(w_d_row[b]) * x_qd[b]) * static_cast<float>(bsum);
  }
  return acc;
}

inline int32_t dedup_force_ids(
    const int32_t* raw,
    int32_t n_raw,
    int32_t vocab_size,
    int32_t* out_unique,
    int32_t max_out = kLmHeadMaxForceIds) noexcept {
  int32_t cnt = 0;
  for (int32_t i = 0; i < n_raw && cnt < max_out; ++i) {
    const int32_t id = raw[i];
    if (id < 0 || id >= vocab_size) continue;
    bool seen = false;
    for (int32_t j = 0; j < cnt; ++j) {
      if (out_unique[j] == id) {
        seen = true;
        break;
      }
    }
    if (!seen) out_unique[cnt++] = id;
  }
  return cnt;
}

struct HostShortlistResult {
  std::vector<int32_t> argmax;
  std::vector<float> margins;
  bool fell_back_full = false;
};

// Complete host reference shortlist pipeline (for CPU parity, ASan/UBSan, and recall tests).
inline HostShortlistResult run_host_shortlist_q8(
    const uint8_t* bitplane_base,
    const int8_t* w_qs,
    const uint16_t* w_d,
    int32_t d_stride,
    const float* x_f32,
    int32_t M,
    int32_t V,
    int32_t D,
    MuseLmHeadShortlistMode mode,
    int32_t k1,
    int32_t k2,
    float margin_min,
    float output_multiplier,
    float softcap,
    const int32_t* raw_force_ids,
    int32_t n_raw_force,
    float* out_logits) {
  HostShortlistResult res{};
  res.argmax.assign(static_cast<size_t>(M), 0);
  res.margins.assign(static_cast<size_t>(M), 0.0f);
  const BitPlaneLayout L = compute_bitplane_layout(V, D);
  const int32_t nblk = L.words_per_row;
  const uint32_t* p0 = reinterpret_cast<const uint32_t*>(bitplane_base + L.plane0_off);
  const uint32_t* p1 = reinterpret_cast<const uint32_t*>(bitplane_base + L.plane1_off);
  const uint16_t* rs = reinterpret_cast<const uint16_t*>(bitplane_base + L.row_scale_off);

  int32_t force_ids[kLmHeadMaxForceIds]{};
  const int32_t n_force =
      (raw_force_ids != nullptr && n_raw_force > 0)
          ? dedup_force_ids(raw_force_ids, n_raw_force, V, force_ids)
          : 0;

  auto apply_sc = [&](float v) noexcept -> float {
    float x = v * output_multiplier;
    if (softcap > 0.0f) x = softcap * std::tanh(x / softcap);
    return x;
  };

  auto run_full = [&](const std::vector<int8_t>& x_qs_all, const std::vector<float>& x_qd_all) {
    res.fell_back_full = true;
    for (int32_t m = 0; m < M; ++m) {
      const int8_t* xq = x_qs_all.data() + static_cast<size_t>(m) * D;
      const float* xd = x_qd_all.data() + static_cast<size_t>(m) * nblk;
      float* lrow = out_logits + static_cast<size_t>(m) * V;
      int32_t best = 0;
      float best_v = -std::numeric_limits<float>::infinity();
      for (int32_t r = 0; r < V; ++r) {
        const float v = apply_sc(dot_row_q8_0_q8_1(
            w_qs + static_cast<size_t>(r) * D, w_d + static_cast<size_t>(r) * d_stride, nblk, xq, xd));
        lrow[r] = v;
        if (v > best_v) {
          best_v = v;
          best = r;
        }
      }
      res.argmax[static_cast<size_t>(m)] = best;
    }
  };

  std::vector<int8_t> x_qs_all(static_cast<size_t>(M) * D);
  std::vector<float> x_qd_all(static_cast<size_t>(M) * nblk);
  for (int32_t m = 0; m < M; ++m) {
    quant_x_q8_1_host(x_f32 + static_cast<size_t>(m) * D, D,
                      x_qs_all.data() + static_cast<size_t>(m) * D,
                      x_qd_all.data() + static_cast<size_t>(m) * nblk);
  }

  if (mode == MuseLmHeadShortlistMode::Off || k2 <= 0) {
    run_full(x_qs_all, x_qd_all);
    return res;
  }

  const int32_t eff_k2 = std::min(V, k2);
  const int32_t eff_k1 = std::min(V, std::max(eff_k2, k1));
  const bool use_1b2b = (M == 1) && (mode != MuseLmHeadShortlistMode::TwoBit);

  std::vector<std::vector<int32_t>> cand_lists(static_cast<size_t>(M));
  std::vector<std::pair<float, int32_t>> scored;
  scored.reserve(static_cast<size_t>(V));

  for (int32_t m = 0; m < M; ++m) {
    const int8_t* xq = x_qs_all.data() + static_cast<size_t>(m) * D;
    const float* xd = x_qd_all.data() + static_cast<size_t>(m) * nblk;
    scored.clear();
    if (use_1b2b) {
      for (int32_t r = 0; r < V; ++r) {
        const float s = score_row_1b_q8(p0 + static_cast<size_t>(r) * nblk, rs[r], nblk, xq, xd);
        scored.emplace_back(s, r);
      }
      auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
      };
      if (eff_k1 < V) std::nth_element(scored.begin(), scored.begin() + eff_k1, scored.end(), cmp);
      const int32_t n1 = std::min(eff_k1, static_cast<int32_t>(scored.size()));
      std::vector<std::pair<float, int32_t>> s2;
      s2.reserve(static_cast<size_t>(n1));
      for (int32_t i = 0; i < n1; ++i) {
        const int32_t r = scored[static_cast<size_t>(i)].second;
        const float s = score_row_2b_q8(
            p0 + static_cast<size_t>(r) * nblk, p1 + static_cast<size_t>(r) * nblk, rs[r], nblk, xq, xd);
        s2.emplace_back(s, r);
      }
      scored.swap(s2);
    } else {
      for (int32_t r = 0; r < V; ++r) {
        const float s = score_row_2b_q8(
            p0 + static_cast<size_t>(r) * nblk, p1 + static_cast<size_t>(r) * nblk, rs[r], nblk, xq, xd);
        scored.emplace_back(s, r);
      }
    }
    auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    const int32_t n2 = std::min(eff_k2, static_cast<int32_t>(scored.size()));
    if (n2 < static_cast<int32_t>(scored.size())) {
      std::nth_element(scored.begin(), scored.begin() + n2, scored.end(), cmp);
    }
    float max_s = -std::numeric_limits<float>::infinity();
    float thr_s = std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n2; ++i) {
      max_s = std::max(max_s, scored[static_cast<size_t>(i)].first);
      thr_s = std::min(thr_s, scored[static_cast<size_t>(i)].first);
    }
    res.margins[static_cast<size_t>(m)] =
        (n2 < static_cast<int32_t>(scored.size())) ? (max_s - thr_s) : 1e30f;

    if (margin_min > 0.0f && res.margins[static_cast<size_t>(m)] < margin_min) {
      run_full(x_qs_all, x_qd_all);
      return res;
    }

    auto& cl = cand_lists[static_cast<size_t>(m)];
    cl.reserve(static_cast<size_t>(n2 + n_force));
    uint8_t seen_f[kLmHeadMaxForceIds]{};
    for (int32_t i = 0; i < n2; ++i) {
      const int32_t id = scored[static_cast<size_t>(i)].second;
      cl.push_back(id);
      for (int32_t j = 0; j < n_force; ++j) {
        if (force_ids[j] == id) seen_f[j] = 1u;
      }
    }
    for (int32_t j = 0; j < n_force; ++j) {
      if (!seen_f[j]) cl.push_back(force_ids[j]);
    }
  }

  for (int32_t m = 0; m < M; ++m) {
    float* lrow = out_logits + static_cast<size_t>(m) * V;
    std::fill(lrow, lrow + V, kLmHeadShortlistSentinel);
    const int8_t* xq = x_qs_all.data() + static_cast<size_t>(m) * D;
    const float* xd = x_qd_all.data() + static_cast<size_t>(m) * nblk;
    int32_t best = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int32_t id : cand_lists[static_cast<size_t>(m)]) {
      const float v = apply_sc(dot_row_q8_0_q8_1(
          w_qs + static_cast<size_t>(id) * D, w_d + static_cast<size_t>(id) * d_stride, nblk, xq, xd));
      lrow[id] = v;
      if (v > best_v || (v == best_v && id < best)) {
        best_v = v;
        best = id;
      }
    }
    res.argmax[static_cast<size_t>(m)] = best;
  }
  return res;
}

}  // namespace lm_head_sl

}  // namespace kps::keel
