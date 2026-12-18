// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Milestone 4 Decode Optimization Kernels (gfx1151):
//   1. Hardware `sudot4` (v_dot4_i32_iu8) inline Q8_0 x Q8_1 multi-row GEMV
//      for M=1..8 across QKV (Fused6), Q8_0 W_o + ShortConv4 SoloSpec epilogue,
//      and softcap unembed (full vocab & shortlist), using ~4.5 KiB double-
//      buffered LDS with zero Q8_0 weight duplication.
//   2. BF16 W_o WMMA 16x32 split-K=4 (M=2..8 / 2..16 + SoloSpec ShortConv4)
//      and BF16 32x64 WMMA (M=17..64, closing the is_looped=true gap).
//   3. Fused Decode MessageGate (M=2..8): fused norm+down across slabs,
//      576-WG parallel apply with L2 sum-sq reduction, 40-CU parallel RMSNorm
//      + optional Q8_1 quant, and BF16 AttnRes depth-mix options.

#pragma once

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/vellum_hip_backend.hpp"
#include "kps/keel/vellum_hip_gemm_moe.hpp"
#include "kps/keel/vellum_hip_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace kps::keel::vellum_decode_sdot4 {

// ---------------------------------------------------------------------------
// 1. Shared ABI Structs & Launch Grid Helpers (Host + Device)
// ---------------------------------------------------------------------------

struct MsgGateDecodeSlabs {
  const float* h_cur[3]{};
  const uint16_t* h_cur_bf16[3]{};
  const float* h_msg[3]{};
  const uint16_t* h_msg_bf16[3]{};
  const uint16_t* w_down[3]{};    // [rank, 2*D] BF16
  const uint16_t* w_forget[3]{};  // [D, rank] BF16
  const uint16_t* w_gain[3]{};    // [D, rank] BF16
  float* z_out[3]{};              // [M, rank] F32
  float* out_f32[3]{};            // [M, D] F32
  uint16_t* out_bf16[3]{};        // [M, D] BF16
  const float* rms_w[3]{};        // [D] F32
  float* norm_out_f32[3]{};       // [M, D] F32
  int8_t* norm_out_q8_qs[3]{};    // [M, D] int8_t
  float* norm_out_q8_d[3]{};      // [M, D/32] F32
};
static_assert(std::is_trivially_copyable_v<MsgGateDecodeSlabs>);

struct DecodeSourcePtrs16 {
  const float* p[16]{};
};
static_assert(std::is_trivially_copyable_v<DecodeSourcePtrs16>);

[[nodiscard]] constexpr uint32_t q8_sdot4_grid_x(int32_t total_n) noexcept {
  if (total_n <= 0) return 0u;
  return (static_cast<uint32_t>(total_n) + 7u) / 8u;
}

[[nodiscard]] constexpr uint32_t msggate_apply_grid_x(int32_t D) noexcept {
  if (D <= 0) return 0u;
  return (static_cast<uint32_t>(D) + 15u) / 16u;
}

[[nodiscard]] constexpr uint32_t bf16_wo_16x32_grid_x(int32_t D) noexcept {
  if (D <= 0) return 0u;
  return (static_cast<uint32_t>(D) + 31u) / 32u;
}

[[nodiscard]] constexpr uint32_t bf16_32x64_grid_x(int32_t N) noexcept {
  if (N <= 0) return 0u;
  return (static_cast<uint32_t>(N) + 63u) / 64u;
}

[[nodiscard]] constexpr uint32_t bf16_32x64_grid_y(int32_t M) noexcept {
  if (M <= 0) return 0u;
  return (static_cast<uint32_t>(M) + 31u) / 32u;
}

[[nodiscard]] constexpr size_t q8_1_qs_bytes(int32_t M, int32_t K) noexcept {
  if (M <= 0 || K <= 0) return 0u;
  const size_t raw = static_cast<size_t>(M) * static_cast<size_t>(K);
  return (raw + 15u) & ~size_t{15u};
}

[[nodiscard]] constexpr size_t q8_1_total_bytes(int32_t M, int32_t K) noexcept {
  if (M <= 0 || K <= 0) return 0u;
  const size_t nblk = static_cast<size_t>(K / 32);
  return q8_1_qs_bytes(M, K) + static_cast<size_t>(M) * nblk * sizeof(float);
}

// ---------------------------------------------------------------------------
// 2. Host Reference Models for CPU Parity & Unit Tests
// ---------------------------------------------------------------------------

namespace detail {

[[nodiscard]] inline uint16_t host_load_u16(const uint8_t* p) noexcept {
  uint16_t v = 0u;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

[[nodiscard]] inline float host_bf16_to_f32(uint16_t b) noexcept {
  const uint32_t bits = static_cast<uint32_t>(b) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

[[nodiscard]] inline uint16_t host_f32_to_bf16(float f) noexcept {
  uint32_t bits = 0u;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
  }
  const uint32_t bias = 0x7fffu + ((bits >> 16u) & 1u);
  return static_cast<uint16_t>((bits + bias) >> 16u);
}

}  // namespace detail

inline bool host_quant_f32_to_q8_1(
    const float* X,
    int8_t* X_qs,
    float* X_d,
    int32_t M,
    int32_t K) noexcept {
  if (!X || !X_qs || !X_d || M <= 0 || K <= 0 || (K & 31) != 0) return false;
  const int32_t nblk = K >> 5;
  for (int32_t m = 0; m < M; ++m) {
    const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K);
    int8_t* qm = X_qs + static_cast<size_t>(m) * static_cast<size_t>(K);
    float* dm = X_d + static_cast<size_t>(m) * static_cast<size_t>(nblk);
    for (int32_t b = 0; b < nblk; ++b) {
      const float* xb = xm + static_cast<size_t>(b) * 32u;
      int8_t* qb = qm + static_cast<size_t>(b) * 32u;
      float amax = 0.0f;
      for (int32_t j = 0; j < 32; ++j) {
        const float av = std::fabs(xb[j]);
        if (av > amax) amax = av;
      }
      const float d = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      dm[b] = d;
      for (int32_t j = 0; j < 32; ++j) {
        const float scaled = std::fmax(-127.0f, std::fmin(127.0f, xb[j] * inv));
        const int32_t qi = static_cast<int32_t>(std::nearbyint(scaled));
        qb[j] = static_cast<int8_t>(std::max(-127, std::min(127, qi)));
      }
    }
  }
  return true;
}

inline bool host_q8_0_x_q8_1_sdot4_ref(
    const uint8_t* W_q8,
    const float* X_f32,
    const float* bias,
    float* Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  if (!W_q8 || !X_f32 || !Y || M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return false;
  const int32_t nblk = K >> 5;
  std::vector<int8_t> x_qs(static_cast<size_t>(M) * static_cast<size_t>(K));
  std::vector<float> x_d(static_cast<size_t>(M) * static_cast<size_t>(nblk));
  if (!host_quant_f32_to_q8_1(X_f32, x_qs.data(), x_d.data(), M, K)) return false;

  const size_t row_bytes = static_cast<size_t>(nblk) * quant::kQ8_0BlockBytes;
  for (int32_t m = 0; m < M; ++m) {
    const int8_t* qm = x_qs.data() + static_cast<size_t>(m) * static_cast<size_t>(K);
    const float* dm = x_d.data() + static_cast<size_t>(m) * static_cast<size_t>(nblk);
    for (int32_t r = 0; r < N; ++r) {
      const uint8_t* w_row = W_q8 + static_cast<size_t>(r) * row_bytes;
      float acc = 0.0f;
      for (int32_t b = 0; b < nblk; ++b) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * quant::kQ8_0BlockBytes;
        const float d_w = quant::f16_to_f32(detail::host_load_u16(blk));
        const int8_t* wq = reinterpret_cast<const int8_t*>(blk + 2u);
        const int8_t* xq = qm + static_cast<size_t>(b) * 32u;
        int32_t dot_i32 = 0;
        for (int32_t j = 0; j < 32; ++j) {
          dot_i32 += static_cast<int32_t>(wq[j]) * static_cast<int32_t>(xq[j]);
        }
        acc = std::fma(d_w * dm[b], static_cast<float>(dot_i32), acc);
      }
      if (bias) acc += bias[r];
      Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(r)] = acc;
    }
  }
  return true;
}

inline bool host_apply_sconv4_solospec_epilogue_ref(
    const float* o_proj,
    float* y_out,
    const float* weight_c4,
    const hip_ops::ShortConvSpanDesc* spans,
    const int8_t* tree_parents,
    int32_t n_spans,
    const uint16_t* hist_live,
    uint16_t* hist_trace,
    int32_t n_visits,
    int32_t read_visit,
    int32_t write_visit,
    int32_t M,
    int32_t D,
    int32_t mode,
    bool add_to_out) noexcept {
  if (!o_proj || !y_out || !weight_c4 || !spans || !hist_live) return false;
  if (M <= 0 || D <= 0 || n_spans <= 0) return false;

  constexpr float kInvNorm = 0.4472135955f;
  const size_t ch = static_cast<size_t>(D);
  for (int32_t c = 0; c < D; ++c) {
    const float bw0 = weight_c4[static_cast<size_t>(c) * 4u + 0u];
    const float bw1 = weight_c4[static_cast<size_t>(c) * 4u + 1u];
    const float bw2 = weight_c4[static_cast<size_t>(c) * 4u + 2u];
    const float bw3 = weight_c4[static_cast<size_t>(c) * 4u + 3u];
    for (int32_t sp_idx = 0; sp_idx < n_spans; ++sp_idx) {
      const auto sp = spans[sp_idx];
      const size_t h_base =
          (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
           static_cast<size_t>(read_visit)) *
          3u * ch;
      const uint16_t init_t0 = hist_live[h_base + 0u * ch + static_cast<size_t>(c)];
      const uint16_t init_t1 = hist_live[h_base + 1u * ch + static_cast<size_t>(c)];
      const uint16_t init_t2 = hist_live[h_base + 2u * ch + static_cast<size_t>(c)];

      if (mode == 1 && hist_trace) {
        const size_t tr0 =
            ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
              static_cast<size_t>(write_visit)) *
                 kVellumSconvTraceSlots +
             0u) *
            3u * ch;
        hist_trace[tr0 + 0u * ch + static_cast<size_t>(c)] = init_t0;
        hist_trace[tr0 + 1u * ch + static_cast<size_t>(c)] = init_t1;
        hist_trace[tr0 + 2u * ch + static_cast<size_t>(c)] = init_t2;
      }

      if (mode == 0) {
        uint16_t t0 = init_t0, t1 = init_t1, t2 = init_t2;
        for (int32_t r = 0; r < sp.n_rows; ++r) {
          const int32_t row = sp.row_offset + r;
          const float xc = o_proj[static_cast<size_t>(row) * ch + static_cast<size_t>(c)];
          const float conv = bw0 * detail::host_bf16_to_f32(t0) +
                             bw1 * detail::host_bf16_to_f32(t1) +
                             bw2 * detail::host_bf16_to_f32(t2) + bw3 * xc;
          const float val = (conv + xc) * kInvNorm;
          const size_t row_off = static_cast<size_t>(row) * ch + static_cast<size_t>(c);
          y_out[row_off] = add_to_out ? (y_out[row_off] + val) : val;
          t0 = t1;
          t1 = t2;
          t2 = detail::host_f32_to_bf16(xc);
        }
        continue;
      }

      for (int32_t u = 0; u < sp.n_rows; ++u) {
        const int32_t p1 = tree_parents ? static_cast<int32_t>(tree_parents[sp.row_offset + u]) : (u - 1);
        const int32_t p2 = (p1 >= 0)
                               ? (tree_parents ? static_cast<int32_t>(tree_parents[sp.row_offset + p1]) : (p1 - 1))
                               : -1;
        const int32_t p3 = (p2 >= 0)
                               ? (tree_parents ? static_cast<int32_t>(tree_parents[sp.row_offset + p2]) : (p2 - 1))
                               : -1;
        auto node_b = [&](int32_t node) -> uint16_t {
          const int32_t idx = sp.row_offset + node;
          return detail::host_f32_to_bf16(o_proj[static_cast<size_t>(idx) * ch + static_cast<size_t>(c)]);
        };
        uint16_t t0 = init_t0, t1 = init_t1, t2 = init_t2;
        if (p1 < 0) {
        } else if (p2 < 0) {
          t0 = init_t1;
          t1 = init_t2;
          t2 = node_b(p1);
        } else if (p3 < 0) {
          t0 = init_t2;
          t1 = node_b(p2);
          t2 = node_b(p1);
        } else {
          t0 = node_b(p3);
          t1 = node_b(p2);
          t2 = node_b(p1);
        }
        const int32_t row = sp.row_offset + u;
        const float xc = o_proj[static_cast<size_t>(row) * ch + static_cast<size_t>(c)];
        const float conv = bw0 * detail::host_bf16_to_f32(t0) +
                           bw1 * detail::host_bf16_to_f32(t1) +
                           bw2 * detail::host_bf16_to_f32(t2) + bw3 * xc;
        const float val = (conv + xc) * kInvNorm;
        const size_t row_off = static_cast<size_t>(row) * ch + static_cast<size_t>(c);
        y_out[row_off] = add_to_out ? (y_out[row_off] + val) : val;
        if (hist_trace) {
          const size_t tr_base =
              ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
                static_cast<size_t>(write_visit)) *
                   kVellumSconvTraceSlots +
               static_cast<size_t>(u + 1)) *
              3u * ch;
          hist_trace[tr_base + 0u * ch + static_cast<size_t>(c)] = t1;
          hist_trace[tr_base + 1u * ch + static_cast<size_t>(c)] = t2;
          hist_trace[tr_base + 2u * ch + static_cast<size_t>(c)] = detail::host_f32_to_bf16(xc);
        }
      }
    }
  }
  return true;
}

inline bool host_w_o_q8_sdot4_sconv_solospec_ref(
    const uint8_t* W_q8,
    const float* X,
    float* y_out,
    const float* weight_c4,
    const hip_ops::ShortConvSpanDesc* spans,
    const int8_t* tree_parents,
    int32_t n_spans,
    const uint16_t* hist_live,
    uint16_t* hist_trace,
    int32_t n_visits,
    int32_t read_visit,
    int32_t write_visit,
    int32_t M,
    int32_t D,
    int32_t q_dim,
    int32_t mode,
    bool add_to_out) {
  if (!W_q8 || !X || M <= 0 || D <= 0 || q_dim <= 0 || (q_dim & 31) != 0) return false;
  std::vector<float> o_proj(static_cast<size_t>(M) * static_cast<size_t>(D), 0.0f);
  if (!host_q8_0_x_q8_1_sdot4_ref(W_q8, X, nullptr, o_proj.data(), M, D, q_dim)) return false;
  return host_apply_sconv4_solospec_epilogue_ref(
      o_proj.data(), y_out, weight_c4, spans, tree_parents, n_spans, hist_live, hist_trace,
      n_visits, read_visit, write_visit, M, D, mode, add_to_out);
}

inline bool host_unembed_softcap_q8_sdot4_ref(
    const float* h_norm,
    const uint8_t* w_out_q8,
    float* logits_out,
    int32_t n_logit_rows,
    int32_t hidden,
    int32_t vocab_unpadded,
    float softcap) {
  if (!host_q8_0_x_q8_1_sdot4_ref(
          w_out_q8, h_norm, nullptr, logits_out, n_logit_rows, vocab_unpadded, hidden)) {
    return false;
  }
  if (softcap > 0.0f) {
    const float inv_cap = 1.0f / softcap;
    const size_t total = static_cast<size_t>(n_logit_rows) * static_cast<size_t>(vocab_unpadded);
    for (size_t i = 0; i < total; ++i) {
      logits_out[i] = softcap * std::tanh(logits_out[i] * inv_cap);
    }
  }
  return true;
}

inline bool host_w_o_bf16_wmma_sconv_solospec_ref(
    const uint16_t* W_bf16,
    const float* X,
    float* y_out,
    const float* weight_c4,
    const hip_ops::ShortConvSpanDesc* spans,
    const int8_t* tree_parents,
    int32_t n_spans,
    const uint16_t* hist_live,
    uint16_t* hist_trace,
    int32_t n_visits,
    int32_t read_visit,
    int32_t write_visit,
    int32_t M,
    int32_t D,
    int32_t q_dim,
    int32_t mode,
    bool add_to_out) {
  if (!W_bf16 || !X || M <= 0 || D <= 0 || q_dim <= 0 || (q_dim & 63) != 0) return false;
  std::vector<float> o_proj(static_cast<size_t>(M) * static_cast<size_t>(D), 0.0f);
  for (int32_t m = 0; m < M; ++m) {
    const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(q_dim);
    for (int32_t c = 0; c < D; ++c) {
      const uint16_t* wc = W_bf16 + static_cast<size_t>(c) * static_cast<size_t>(q_dim);
      float acc = 0.0f;
      for (int32_t k = 0; k < q_dim; ++k) {
        const float xf = detail::host_bf16_to_f32(detail::host_f32_to_bf16(xm[k]));
        const float wf = detail::host_bf16_to_f32(wc[k]);
        acc = std::fma(wf, xf, acc);
      }
      o_proj[static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(c)] = acc;
    }
  }
  return host_apply_sconv4_solospec_epilogue_ref(
      o_proj.data(), y_out, weight_c4, spans, tree_parents, n_spans, hist_live, hist_trace,
      n_visits, read_visit, write_visit, M, D, mode, add_to_out);
}

inline bool host_msggate_fused_decode_ref(
    const float* h_cur,
    const float* h_msg,
    const uint16_t* w_down_bf16,
    const uint16_t* w_forget_bf16,
    const uint16_t* w_gain_bf16,
    const float* rms_weight,
    float* ctrl_out,
    float* norm_out,
    int8_t* norm_q8_qs,
    float* norm_q8_d,
    int32_t M,
    int32_t D,
    int32_t rank,
    float eps,
    bool quant_bf16_io = false) {
  if (!h_cur || !h_msg || !w_down_bf16 || !w_forget_bf16 || !w_gain_bf16 || !ctrl_out ||
      M <= 0 || D <= 0 || rank <= 0) {
    return false;
  }
  auto maybe_bf16 = [quant_bf16_io](float v) -> float {
    return quant_bf16_io ? detail::host_bf16_to_f32(detail::host_f32_to_bf16(v)) : v;
  };
  std::vector<float> z(static_cast<size_t>(M) * static_cast<size_t>(rank), 0.0f);
  for (int32_t m = 0; m < M; ++m) {
    const float* hc = h_cur + static_cast<size_t>(m) * static_cast<size_t>(D);
    const float* hm = h_msg + static_cast<size_t>(m) * static_cast<size_t>(D);
    double ssh = 0.0, ssm = 0.0;
    for (int32_t j = 0; j < D; ++j) {
      const double ch = static_cast<double>(maybe_bf16(hc[j]));
      const double cm = static_cast<double>(maybe_bf16(hm[j]));
      ssh += ch * ch;
      ssm += cm * cm;
    }
    const float inv_h = static_cast<float>(1.0 / std::sqrt(ssh / static_cast<double>(D) + eps));
    const float inv_m = static_cast<float>(1.0 / std::sqrt(ssm / static_cast<double>(D) + eps));
    for (int32_t k = 0; k < rank; ++k) {
      const uint16_t* wd_h = w_down_bf16 + static_cast<size_t>(k) * static_cast<size_t>(2 * D);
      const uint16_t* wd_m = wd_h + static_cast<size_t>(D);
      float ah = 0.0f, am = 0.0f;
      for (int32_t j = 0; j < D; ++j) {
        ah = std::fma(detail::host_bf16_to_f32(wd_h[j]), maybe_bf16(hc[j]), ah);
        am = std::fma(detail::host_bf16_to_f32(wd_m[j]), maybe_bf16(hm[j]), am);
      }
      z[static_cast<size_t>(m) * static_cast<size_t>(rank) + static_cast<size_t>(k)] =
          ah * inv_h + am * inv_m;
    }
    double ss_out = 0.0;
    for (int32_t j = 0; j < D; ++j) {
      const uint16_t* wf = w_forget_bf16 + static_cast<size_t>(j) * static_cast<size_t>(rank);
      const uint16_t* wg = w_gain_bf16 + static_cast<size_t>(j) * static_cast<size_t>(rank);
      float df = 0.0f, dg = 0.0f;
      for (int32_t k = 0; k < rank; ++k) {
        const float zk = z[static_cast<size_t>(m) * static_cast<size_t>(rank) + static_cast<size_t>(k)];
        df = std::fma(detail::host_bf16_to_f32(wf[k]), zk, df);
        dg = std::fma(detail::host_bf16_to_f32(wg[k]), zk, dg);
      }
      const float val = maybe_bf16(
          (1.0f - std::tanh(df)) * maybe_bf16(hc[j]) + std::tanh(dg) * maybe_bf16(hm[j]));
      ctrl_out[static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(j)] = val;
      ss_out += static_cast<double>(val) * static_cast<double>(val);
    }
    if (norm_out || (norm_q8_qs && norm_q8_d)) {
      const float inv_rms = static_cast<float>(1.0 / std::sqrt(ss_out / static_cast<double>(D) + eps));
      std::vector<float> tmp_norm(static_cast<size_t>(D));
      for (int32_t j = 0; j < D; ++j) {
        const float w = rms_weight ? rms_weight[j] : 1.0f;
        const float nv =
            ctrl_out[static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(j)] *
            inv_rms * w;
        tmp_norm[static_cast<size_t>(j)] = nv;
        if (norm_out) {
          norm_out[static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(j)] = nv;
        }
      }
      if (norm_q8_qs && norm_q8_d && (D & 31) == 0) {
        host_quant_f32_to_q8_1(
            tmp_norm.data(),
            norm_q8_qs + static_cast<size_t>(m) * static_cast<size_t>(D),
            norm_q8_d + static_cast<size_t>(m) * static_cast<size_t>(D >> 5),
            1, D);
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// 3. AMDGPU RDNA3.5 (gfx1151) Device Kernels
// ---------------------------------------------------------------------------

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

namespace hip_kernels {

using bf16_vec16_t = kps::keel::gpu_compat::bf16_vec16_t;
using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;

__device__ __forceinline__ float dev_warp_sum32(float v) noexcept {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    v += __shfl_xor(v, off, 32);
  }
  return v;
}

__device__ __forceinline__ int32_t dev_sudot4(int32_t a, int32_t b, int32_t acc) noexcept {
#if defined(__HIPCC__)
  return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#elif defined(__CUDACC__)
  return __dp4a(a, b, acc);
#else
  (void)a;
  (void)b;
  return acc;
#endif
}

__device__ __forceinline__ float dev_f16_to_f32(uint16_t bits) noexcept {
  kps::keel::gpu_compat::fp16_t h{};
  __builtin_memcpy(&h, &bits, sizeof(h));
  return static_cast<float>(h);
}

__device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) noexcept {
  return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t dev_f32_to_bf16(float f) noexcept {
  const uint32_t bits = __float_as_uint(f);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
  }
  const uint32_t bias = 0x7fffu + ((bits >> 16u) & 1u);
  return static_cast<uint16_t>((bits + bias) >> 16u);
}

__device__ __forceinline__ uint32_t dev_pack_bf16_pair_finite(float a, float b) noexcept {
  uint32_t ua = __float_as_uint(a);
  uint32_t ub = __float_as_uint(b);
  ua += 0x7fffu + ((ua >> 16u) & 1u);
  ub += 0x7fffu + ((ub >> 16u) & 1u);
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
#else
  return (ua >> 16u) | (ub & 0xffff0000u);
#endif
}

__device__ __forceinline__ bf16_vec16_t dev_ld_bf16_frag16_2x8(
    const uint16_t* p0, const uint16_t* p1) noexcept {
  bf16_vec16_t frag{};
  const uint4 lo = *reinterpret_cast<const uint4*>(p0);
  const uint4 hi = *reinterpret_cast<const uint4*>(p1);
  __builtin_memcpy(&frag, &lo, 16);
  __builtin_memcpy(reinterpret_cast<char*>(&frag) + 16, &hi, 16);
  return frag;
}

__device__ __forceinline__ uint32_t dev_quant4_f32_to_i8x4(
    const float4& v, float inv_scale) noexcept {
  auto q_byte = [&](float x) __attribute__((always_inline)) -> uint32_t {
    const int32_t q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, x * inv_scale)));
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
  };
  return q_byte(v.x) | (q_byte(v.y) << 8u) | (q_byte(v.z) << 16u) | (q_byte(v.w) << 24u);
}

// ---------------------------------------------------------------------------
// 3A. Shared SoloSpec ShortConv4 Epilogue (matches eng_apply_sconv4_solospec_epilogue)
// ---------------------------------------------------------------------------
template <int32_t kMaxM>
__device__ __forceinline__ void sdot4_apply_sconv4_solospec_epilogue(
    int32_t c,
    const float (&xc)[kMaxM],
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    const int8_t* __restrict__ tree_parents,
    int32_t n_spans,
    const uint16_t* __restrict__ hist_live,
    uint16_t* __restrict__ hist_trace,
    int32_t n_visits,
    int32_t read_visit,
    int32_t write_visit,
    int32_t D,
    int32_t mode,
    bool add_to_out) noexcept {
  const float4 bw = *reinterpret_cast<const float4*>(weight_c4 + static_cast<size_t>(c) * 4u);
  const float inv_norm = 0.4472135955f;
  const size_t ch = static_cast<size_t>(D);
  uint16_t x_bf16[kMaxM];
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) x_bf16[m] = dev_f32_to_bf16(xc[m]);

  for (int32_t sp_idx = 0; sp_idx < n_spans; ++sp_idx) {
    const auto sp = spans[sp_idx];
    const size_t h_base =
        (static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
         static_cast<size_t>(read_visit)) *
        3u * ch;
    const uint16_t init_t0 = hist_live[h_base + 0u * ch + static_cast<size_t>(c)];
    const uint16_t init_t1 = hist_live[h_base + 1u * ch + static_cast<size_t>(c)];
    const uint16_t init_t2 = hist_live[h_base + 2u * ch + static_cast<size_t>(c)];

    if (mode == 1 && hist_trace) {
      const size_t tr0 =
          ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
            static_cast<size_t>(write_visit)) *
               kVellumSconvTraceSlots +
           0u) *
          3u * ch;
      hist_trace[tr0 + 0u * ch + static_cast<size_t>(c)] = init_t0;
      hist_trace[tr0 + 1u * ch + static_cast<size_t>(c)] = init_t1;
      hist_trace[tr0 + 2u * ch + static_cast<size_t>(c)] = init_t2;
    }

    if (mode == 0) {
      uint16_t t0 = init_t0, t1 = init_t1, t2 = init_t2;
      for (int32_t r = 0; r < sp.n_rows; ++r) {
        const int32_t row = sp.row_offset + r;
        const float xcu = (row >= 0 && row < kMaxM) ? xc[row] : 0.0f;
        const float conv = bw.x * dev_bf16_to_f32(t0) + bw.y * dev_bf16_to_f32(t1) +
                           bw.z * dev_bf16_to_f32(t2) + bw.w * xcu;
        const float val = (conv + xcu) * inv_norm;
        const size_t row_off = static_cast<size_t>(row) * ch + static_cast<size_t>(c);
        if (add_to_out) y_out[row_off] += val;
        else y_out[row_off] = val;
        t0 = t1;
        t1 = t2;
        t2 = (row >= 0 && row < kMaxM) ? x_bf16[row] : 0u;
      }
      continue;
    }

    for (int32_t u = 0; u < sp.n_rows; ++u) {
      const int32_t p1 = tree_parents ? static_cast<int32_t>(tree_parents[sp.row_offset + u]) : (u - 1);
      const int32_t p2 = (p1 >= 0)
                             ? (tree_parents ? static_cast<int32_t>(tree_parents[sp.row_offset + p1]) : (p1 - 1))
                             : -1;
      const int32_t p3 = (p2 >= 0)
                             ? (tree_parents ? static_cast<int32_t>(tree_parents[sp.row_offset + p2]) : (p2 - 1))
                             : -1;
      uint16_t t0 = init_t0, t1 = init_t1, t2 = init_t2;
      auto node_b = [&](int32_t node) -> uint16_t {
        const int32_t idx = sp.row_offset + node;
        return (idx >= 0 && idx < kMaxM) ? x_bf16[idx] : 0u;
      };
      if (p1 < 0) {
      } else if (p2 < 0) {
        t0 = init_t1;
        t1 = init_t2;
        t2 = node_b(p1);
      } else if (p3 < 0) {
        t0 = init_t2;
        t1 = node_b(p2);
        t2 = node_b(p1);
      } else {
        t0 = node_b(p3);
        t1 = node_b(p2);
        t2 = node_b(p1);
      }
      const int32_t row = sp.row_offset + u;
      const float xcu = (row >= 0 && row < kMaxM) ? xc[row] : 0.0f;
      const float conv = bw.x * dev_bf16_to_f32(t0) + bw.y * dev_bf16_to_f32(t1) +
                         bw.z * dev_bf16_to_f32(t2) + bw.w * xcu;
      const float val = (conv + xcu) * inv_norm;
      const size_t row_off = static_cast<size_t>(row) * ch + static_cast<size_t>(c);
      if (add_to_out) y_out[row_off] += val;
      else y_out[row_off] = val;
      if (hist_trace) {
        const size_t tr_base =
            ((static_cast<size_t>(sp.slot) * static_cast<size_t>(n_visits) +
              static_cast<size_t>(write_visit)) *
                 kVellumSconvTraceSlots +
             static_cast<size_t>(u + 1)) *
            3u * ch;
        hist_trace[tr_base + 0u * ch + static_cast<size_t>(c)] = t1;
        hist_trace[tr_base + 1u * ch + static_cast<size_t>(c)] = t2;
        hist_trace[tr_base + 2u * ch + static_cast<size_t>(c)] =
            (row >= 0 && row < kMaxM) ? x_bf16[row] : 0u;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3B. Standalone F32 -> Q8_1 Quantization Kernel (ideal for 200k unembed!)
// Grid: (ceil((K >> 5) / 8), M, 1), Block: 64 (8 groups x 8 threads = 8 blocks/WG).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(64) k_engine_quant_f32_to_q8_1(
    const float* __restrict__ X,
    int8_t* __restrict__ X_qs,
    float* __restrict__ X_d,
    int32_t M,
    int32_t K) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t g8 = tid >> 3;
  const int32_t t8 = tid & 7;
  const int32_t b = static_cast<int32_t>(blockIdx.x) * 8 + g8;
  const int32_t nblk = K >> 5;
  if (b >= nblk) return;

  const float* x_ptr = X + static_cast<size_t>(m) * static_cast<size_t>(K) +
                       static_cast<size_t>(b) * 32u + static_cast<size_t>(t8) * 4u;
  const float4 v = *reinterpret_cast<const float4*>(x_ptr);
  float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
  amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
  amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

  const float d_x = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
  const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
  const uint32_t q4 = dev_quant4_f32_to_i8x4(v, inv);

  uint32_t* q_dst = reinterpret_cast<uint32_t*>(
      X_qs + static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(b) * 32u);
  q_dst[t8] = q4;
  if (t8 == 0) {
    X_d[static_cast<size_t>(m) * static_cast<size_t>(nblk) + b] = d_x;
  }
}

// ---------------------------------------------------------------------------
// 3C. Cooperative 8-Wave sudot4 Inline Q8_0 x Q8_1 Row Dot (~4.5 KiB LDS for M<=8)
// Zero weight duplication: reads 34B Q8_0 blocks via 100% coalesced uint32 + __shfl.
// Supports both inline F32->Q8_1 (kPreQuantX=false) and pre-quantized Q8_1 (true).
// ALL 256 threads MUST enter this function (guard inactive rows with active_row).
// ---------------------------------------------------------------------------
template <int32_t kMaxM, bool kPreQuantX = false>
__device__ __forceinline__ void eng_q8_0_row_dot_sdot4_lds8(
    const uint8_t* __restrict__ w_row,
    bool active_row,
    const void* __restrict__ X_or_qs,
    const float* __restrict__ X_d,
    int32_t M,
    int32_t K,
    int32_t nblk,
    int32_t wave,
    int32_t lane,
    float (&acc)[kMaxM]) noexcept {
  static_assert(kMaxM >= 1 && kMaxM <= 8, "kMaxM must be 1..8");
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

  alignas(16) __shared__ uint32_t sQ_a[2][kMaxM][32];
  alignas(16) __shared__ uint32_t sQ_b[2][kMaxM][32];
  alignas(16) __shared__ float sD_a[2][kMaxM][4];
  alignas(16) __shared__ float sD_b[2][kMaxM][4];

  const int32_t tid = (wave << 5) | lane;
  const int32_t p = lane >> 4;
  const int32_t g = lane & 15;
  const int32_t base_pair_lane = p << 4;
  const int32_t next_lane = base_pair_lane + ((g < 15) ? (g + 1) : 15);

  auto stage_x_blocks = [&](int32_t buf, int32_t blk, int32_t n_blocks_to_stage)
      __attribute__((always_inline)) {
    if constexpr (kPreQuantX) {
      const int8_t* X_qs = static_cast<const int8_t*>(X_or_qs);
      if (wave < kMaxM && wave < M) {
        const size_t x_off_a =
            static_cast<size_t>(wave) * static_cast<size_t>(K) + static_cast<size_t>(blk) * 32u;
        const size_t d_off_a =
            static_cast<size_t>(wave) * static_cast<size_t>(nblk) + static_cast<size_t>(blk);
        if (n_blocks_to_stage >= 4) {
          sQ_a[buf][wave][lane] = reinterpret_cast<const uint32_t*>(X_qs + x_off_a)[lane];
          if (lane < 4) sD_a[buf][wave][lane] = X_d[d_off_a + lane];
        } else {
          if (lane < (n_blocks_to_stage << 3)) {
            sQ_a[buf][wave][lane] = reinterpret_cast<const uint32_t*>(X_qs + x_off_a)[lane];
          }
          if (lane < n_blocks_to_stage) sD_a[buf][wave][lane] = X_d[d_off_a + lane];
        }
        if (n_blocks_to_stage == 8) {
          const size_t x_off_b = x_off_a + 128u;
          sQ_b[buf][wave][lane] = reinterpret_cast<const uint32_t*>(X_qs + x_off_b)[lane];
          if (lane < 4) sD_b[buf][wave][lane] = X_d[d_off_a + 4u + lane];
        }
      }
    } else {
      const float* X = static_cast<const float*>(X_or_qs);
      const int32_t g8 = tid >> 3;
      const int32_t t8 = tid & 7;
      auto quant_blk = [&](int32_t m, int32_t b_abs, uint32_t* dst_q, float* dst_d, int32_t b_loc)
          __attribute__((always_inline)) {
        const float* xr = X + static_cast<size_t>(m) * static_cast<size_t>(K) +
                          static_cast<size_t>(b_abs) * 32u + static_cast<size_t>(t8) * 4u;
        const float4 v = *reinterpret_cast<const float4*>(xr);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float d_x = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        dst_q[(b_loc << 3) + t8] = dev_quant4_f32_to_i8x4(v, inv);
        if (t8 == 0) dst_d[b_loc] = d_x;
      };

      if (n_blocks_to_stage == 8) {
        if constexpr (kMaxM <= 4) {
          const int32_t m = g8 >> 3;
          const int32_t b_loc = g8 & 7;
          if (m < M) {
            if (b_loc < 4) {
              quant_blk(m, blk + b_loc, sQ_a[buf][m], sD_a[buf][m], b_loc);
            } else {
              quant_blk(m, blk + b_loc, sQ_b[buf][m], sD_b[buf][m], b_loc - 4);
            }
          }
        } else {
          const int32_t m = g8 >> 2;
          const int32_t b_loc = g8 & 3;
          if (m < M) {
            quant_blk(m, blk + b_loc, sQ_a[buf][m], sD_a[buf][m], b_loc);
            quant_blk(m, blk + 4 + b_loc, sQ_b[buf][m], sD_b[buf][m], b_loc);
          }
        }
      } else if (n_blocks_to_stage == 4) {
        const int32_t m = g8 >> 2;
        const int32_t b_loc = g8 & 3;
        if (m < kMaxM && m < M) {
          quant_blk(m, blk + b_loc, sQ_a[buf][m], sD_a[buf][m], b_loc);
        }
      } else if (n_blocks_to_stage == 2) {
        const int32_t m = g8 >> 1;
        const int32_t b_loc = g8 & 1;
        if (m < kMaxM && m < M) {
          quant_blk(m, blk + b_loc, sQ_a[buf][m], sD_a[buf][m], b_loc);
        }
      } else {
        const int32_t m = g8;
        if (m < kMaxM && m < M) {
          quant_blk(m, blk, sQ_a[buf][m], sD_a[buf][m], 0);
        }
      }
    }
  };

  auto accum_pair_sdot4 = [&](uint32_t u, uint32_t u_last,
                              const uint32_t (&sQ)[kMaxM][32],
                              const float (&sD)[kMaxM][4],
                              bool active) __attribute__((always_inline)) {
    const uint32_t u_next_shfl = __shfl(u, next_lane, 32);
    const uint32_t u_next = (g < 15) ? u_next_shfl : u_last;
    const uint32_t d_word0 = __shfl(u, base_pair_lane, 32);
    const uint32_t d_word8 = __shfl(u, base_pair_lane + 8, 32);
    const uint16_t d_bits = (g < 8) ? static_cast<uint16_t>(d_word0 & 0xffffu)
                                    : static_cast<uint16_t>(d_word8 >> 16u);
    const uint32_t q4p = (g < 8) ? ((u >> 16u) | (u_next << 16u)) : u_next;
    if (active) {
      const float d_w = dev_f16_to_f32(d_bits);
      const int32_t b_loc = lane >> 3;
#pragma unroll
      for (int32_t m = 0; m < kMaxM; ++m) {
        if (m < M) {
          const uint32_t x4p = sQ[m][lane];
          const float d_x = sD[m][b_loc];
          const int32_t d4 = dev_sudot4(static_cast<int32_t>(q4p), static_cast<int32_t>(x4p), 0);
          acc[m] = fmaf(d_w * d_x, static_cast<float>(d4), acc[m]);
        }
      }
    }
  };

  int32_t b0 = 0;
  int32_t cur = 0;
  if (b0 + 7 < nblk) {
    uint32_t ua = 0u, ua_last = 0u, ub = 0u, ub_last = 0u;
    if (active_row) {
      const uint32_t* w32_a = reinterpret_cast<const uint32_t*>(
          w_row + static_cast<size_t>(p * 2) * quant::kQ8_0BlockBytes);
      const uint32_t* w32_b = reinterpret_cast<const uint32_t*>(
          w_row + static_cast<size_t>(4 + p * 2) * quant::kQ8_0BlockBytes);
      ua = w32_a[g];
      ua_last = (g == 15) ? w32_a[16] : 0u;
      ub = w32_b[g];
      ub_last = (g == 15) ? w32_b[16] : 0u;
    }
    stage_x_blocks(0, 0, 8);
    __syncthreads();

    for (; b0 + 7 < nblk; b0 += 8) {
      const int32_t nxt = cur ^ 1;
      const bool has_next = (b0 + 15 < nblk);
      uint32_t ua_n = 0u, ua_last_n = 0u, ub_n = 0u, ub_last_n = 0u;
      if (has_next) {
        if (active_row) {
          const uint32_t* w32_a = reinterpret_cast<const uint32_t*>(
              w_row + static_cast<size_t>(b0 + 8 + p * 2) * quant::kQ8_0BlockBytes);
          const uint32_t* w32_b = reinterpret_cast<const uint32_t*>(
              w_row + static_cast<size_t>(b0 + 12 + p * 2) * quant::kQ8_0BlockBytes);
          ua_n = w32_a[g];
          ua_last_n = (g == 15) ? w32_a[16] : 0u;
          ub_n = w32_b[g];
          ub_last_n = (g == 15) ? w32_b[16] : 0u;
        }
        stage_x_blocks(nxt, b0 + 8, 8);
      }
      if (active_row) {
        accum_pair_sdot4(ua, ua_last, sQ_a[cur], sD_a[cur], true);
        accum_pair_sdot4(ub, ub_last, sQ_b[cur], sD_b[cur], true);
      }
      if (has_next) {
        __syncthreads();
        cur = nxt;
        ua = ua_n;
        ua_last = ua_last_n;
        ub = ub_n;
        ub_last = ub_last_n;
      }
    }
    if (b0 < nblk) __syncthreads();
  }

  for (; b0 + 3 < nblk; b0 += 4) {
    uint32_t ua = 0u, ua_last = 0u;
    if (active_row) {
      const uint32_t* w32_a = reinterpret_cast<const uint32_t*>(
          w_row + static_cast<size_t>(b0 + p * 2) * quant::kQ8_0BlockBytes);
      ua = w32_a[g];
      ua_last = (g == 15) ? w32_a[16] : 0u;
    }
    stage_x_blocks(0, b0, 4);
    __syncthreads();
    if (active_row) {
      accum_pair_sdot4(ua, ua_last, sQ_a[0], sD_a[0], true);
    }
    __syncthreads();
  }

  if (b0 + 1 < nblk) {
    uint32_t ua = 0u, ua_last = 0u;
    if (active_row && p == 0) {
      const uint32_t* w32_a = reinterpret_cast<const uint32_t*>(
          w_row + static_cast<size_t>(b0) * quant::kQ8_0BlockBytes);
      ua = w32_a[g];
      ua_last = (g == 15) ? w32_a[16] : 0u;
    }
    stage_x_blocks(0, b0, 2);
    __syncthreads();
    if (active_row) {
      accum_pair_sdot4(ua, ua_last, sQ_a[0], sD_a[0], p == 0);
    }
    __syncthreads();
    b0 += 2;
  }

  if (b0 < nblk) {
    uint32_t u = 0u, u_last = 0u;
    if (active_row && p == 0 && g < 8) {
      const uint32_t* w32 = reinterpret_cast<const uint32_t*>(
          w_row + static_cast<size_t>(b0) * quant::kQ8_0BlockBytes);
      u = w32[g];
      if (g == 7) {
        u_last = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(w32)[16]);
      }
    }
    stage_x_blocks(0, b0, 1);
    __syncthreads();
    if (active_row) {
      const uint32_t u_next_shfl = __shfl(u, (g < 7) ? (g + 1) : 7, 32);
      const uint32_t u_next = (g < 7) ? u_next_shfl : u_last;
      const uint32_t d_word0 = __shfl(u, 0, 32);
      if (p == 0 && g < 8) {
        const uint16_t d_bits = static_cast<uint16_t>(d_word0 & 0xffffu);
        const float d_w = dev_f16_to_f32(d_bits);
        const uint32_t q4p = (u >> 16u) | (u_next << 16u);
#pragma unroll
        for (int32_t m = 0; m < kMaxM; ++m) {
          if (m < M) {
            const uint32_t x4p = sQ_a[0][m][lane];
            const float d_x = sD_a[0][m][0];
            const int32_t d4 = dev_sudot4(static_cast<int32_t>(q4p), static_cast<int32_t>(x4p), 0);
            acc[m] = fmaf(d_w * d_x, static_cast<float>(d4), acc[m]);
          }
        }
      }
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// 3D. sudot4 Fused6 Q8_0 x Q8_1 GEMV for M=1..8 (QKV + dense linear)
// Grid: (ceil(total_n / 8), 1, 1), Block: 256. Requires (K & 31) == 0.
// ---------------------------------------------------------------------------
template <int32_t kMaxM, bool kPreQuantX = false>
__global__ void __launch_bounds__(256) k_engine_q8_0_gemv_sdot4_lds_fused6(
    hip_gemm_moe::hip_kernels::FusedQ8Slabs6 slabs,
    const void* __restrict__ X_or_qs,
    const float* __restrict__ X_d,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t g_row = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const bool active_row = (g_row < slabs.off[n_slabs]);

  int32_t si = 0;
  int32_t local_n = 0;
  int32_t slab_n = 0;
  const uint8_t* w_row = nullptr;
  float* y_dst = nullptr;
  const int32_t nblk = K >> 5;
  if (active_row) {
#pragma unroll
    for (int32_t s = 0; s < 6; ++s) {
      if (s < n_slabs && g_row >= slabs.off[s]) si = s;
    }
    local_n = g_row - slabs.off[si];
    slab_n = slabs.n[si];
    const size_t row_bytes = static_cast<size_t>(nblk) * quant::kQ8_0BlockBytes;
    w_row = slabs.w[si] + static_cast<size_t>(local_n) * row_bytes;
    y_dst = slabs.y[si];
  }

  float acc[kMaxM];
  eng_q8_0_row_dot_sdot4_lds8<kMaxM, kPreQuantX>(
      w_row, active_row, X_or_qs, X_d, M, K, nblk, wave, lane, acc);
  if (!active_row) return;

#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) {
    if (m < M) {
      const float v = dev_warp_sum32(acc[m]);
      if (lane == 0) {
        y_dst[static_cast<size_t>(m) * static_cast<size_t>(slab_n) + local_n] = v;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3E. sudot4 Q8_0 W_o + SoloSpec ShortConv4 (mode 0 draft / mode 1 tree)
// Grid: (ceil(D / 8), 1, 1), Block: 256. Requires (q_dim & 31) == 0.
// ---------------------------------------------------------------------------
template <int32_t kMaxM, bool kPreQuantX = false>
__global__ void __launch_bounds__(256) k_engine_w_o_q8_sdot4_sconv_solospec(
    const uint8_t* __restrict__ W_q8,
    const void* __restrict__ X_or_qs,
    const float* __restrict__ X_d,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    const int8_t* __restrict__ tree_parents,
    int32_t n_spans,
    const uint16_t* __restrict__ hist_live,
    uint16_t* __restrict__ hist_trace,
    int32_t n_visits,
    int32_t read_visit,
    int32_t write_visit,
    int32_t M,
    int32_t D,
    int32_t q_dim,
    int32_t mode,
    bool add_to_out) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const bool active_row = (c < D);

  const int32_t nblk = q_dim >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * quant::kQ8_0BlockBytes;
  const uint8_t* w_row = active_row ? (W_q8 + static_cast<size_t>(c) * row_bytes) : nullptr;

  float acc[kMaxM];
  eng_q8_0_row_dot_sdot4_lds8<kMaxM, kPreQuantX>(
      w_row, active_row, X_or_qs, X_d, M, q_dim, nblk, wave, lane, acc);
  if (!active_row) return;

  float xc[kMaxM];
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) {
    xc[m] = (m < M) ? dev_warp_sum32(acc[m]) : 0.0f;
  }
  if (lane != 0) return;

  sdot4_apply_sconv4_solospec_epilogue<kMaxM>(
      c, xc, y_out, weight_c4, spans, tree_parents, n_spans,
      hist_live, hist_trace, n_visits, read_visit, write_visit, D, mode, add_to_out);
}

// ---------------------------------------------------------------------------
// 3F. sudot4 Q8_0 Softcap Unembed GEMV (200k full & 64k shortlist, M=1..8)
// Grid: (ceil(vocab_unpadded / 8), 1, 1), Block: 256. Requires (hidden & 31) == 0.
// ---------------------------------------------------------------------------
template <int32_t kMaxM, bool kPreQuantX = false>
__global__ void __launch_bounds__(256) k_engine_unembed_softcap_q8_0_sdot4_lds(
    const void* __restrict__ h_norm_or_qs,
    const float* __restrict__ h_d,
    const uint8_t* __restrict__ w_out_q8,
    float* __restrict__ logits_out,
    int32_t n_logit_rows,
    int32_t hidden,
    int32_t vocab_unpadded,
    float softcap) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t v = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  const bool active_row = (v < vocab_unpadded);

  const int32_t nblk = hidden >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * quant::kQ8_0BlockBytes;
  const uint8_t* w_row = active_row ? (w_out_q8 + static_cast<size_t>(v) * row_bytes) : nullptr;

  float acc[kMaxM];
  eng_q8_0_row_dot_sdot4_lds8<kMaxM, kPreQuantX>(
      w_row, active_row, h_norm_or_qs, h_d, n_logit_rows, hidden, nblk, wave, lane, acc);
  if (!active_row) return;

  const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) {
    if (m < n_logit_rows) {
      const float dot = dev_warp_sum32(acc[m]);
      if (lane == 0) {
        logits_out[static_cast<size_t>(m) * static_cast<size_t>(vocab_unpadded) + v] =
            (softcap > 0.0f) ? (softcap * tanhf(dot * inv_cap)) : dot;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3G. BF16 W_o WMMA 16x32x64 (Split-K=4) + SoloSpec ShortConv4 (M=2..8 / 2..16)
// Block=256 (8 waves = 2 N-tiles x 4 K-splits), 6 KiB union LDS (for kMaxM<=8),
// 72 WGs on D=2304 (100% CU saturation vs 36 WGs on 16x64), <=40 VGPRs, 0 spill.
// Grid: (ceil(D / 32), 1, 1), Block: 256. Requires (q_dim & 63) == 0.
// ---------------------------------------------------------------------------
template <int32_t kMaxM>
__global__ void __launch_bounds__(256) k_engine_w_o_bf16_wmma16x32_sconv_solospec(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ X,
    float* __restrict__ y_out,
    const float* __restrict__ weight_c4,
    const hip_ops::ShortConvSpanDesc* __restrict__ spans,
    const int8_t* __restrict__ tree_parents,
    int32_t n_spans,
    const uint16_t* __restrict__ hist_live,
    uint16_t* __restrict__ hist_trace,
    int32_t n_visits,
    int32_t read_visit,
    int32_t write_visit,
    int32_t M,
    int32_t D,
    int32_t q_dim,
    int32_t mode,
    bool add_to_out) {
  static_assert(kMaxM >= 2 && kMaxM <= 16, "kMaxM must be 2..16");
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 32;
  if (tile_n >= D) return;

  union SharedWoBf16 {
    struct {
      alignas(16) uint16_t sX[16][64];
      alignas(16) uint16_t sW[32][64];
    } wm;
    struct {
      alignas(16) float sRed[3][kMaxM][32];
      alignas(16) float sOut[kMaxM][32];
    } ep;
  };
  __shared__ SharedWoBf16 smem;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wave_n = wave & 1;
  const int32_t wave_k = wave >> 1;
  const int32_t wn = wave_n * 16;
  const int32_t wk = wave_k * 16;
  const int32_t row_in_16 = lane & 15;
  const int32_t row_swz = (row_in_16 & 7) << 3;

  f32_vec8_t acc{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) acc[i] = 0.0f;

  // X staging: 256 threads -> 16 rows x 16 cols of 4 floats (1024 floats = 16x64).
  const int32_t x_r = tid >> 4;
  const int32_t x_c = (tid & 15) << 2;
  const int32_t x_swz_c = x_c ^ ((x_r & 7) << 3);
  const float* x_ptr =
      (x_r < M) ? (X + static_cast<size_t>(x_r) * static_cast<size_t>(q_dim) + x_c) : nullptr;

  // W staging: 256 threads -> 32 rows x 8 cols of 8 BF16s (2048 BF16s = 32x64).
  const int32_t w_r = tid >> 3;
  const int32_t w_c = (tid & 7) << 3;
  const int32_t w_swz_c = w_c ^ ((w_r & 7) << 3);
  const int32_t gn = tile_n + w_r;
  const uint16_t* w_ptr =
      (gn < D) ? (W_bf16 + static_cast<size_t>(gn) * static_cast<size_t>(q_dim) + w_c) : nullptr;

  auto load_x4 = [&](int32_t k0) __attribute__((always_inline)) -> uint2 {
    if (!x_ptr) return make_uint2(0u, 0u);
    const float4 v = *reinterpret_cast<const float4*>(x_ptr + k0);
    return make_uint2(dev_pack_bf16_pair_finite(v.x, v.y),
                      dev_pack_bf16_pair_finite(v.z, v.w));
  };
  auto load_w8 = [&](int32_t k0) __attribute__((always_inline)) -> uint4 {
    return w_ptr ? *reinterpret_cast<const uint4*>(w_ptr + k0) : make_uint4(0u, 0u, 0u, 0u);
  };

  if (q_dim >= 64) {
    uint2 px = load_x4(0);
    uint4 pw = load_w8(0);
#pragma unroll 1
    for (int32_t k0 = 0; k0 < q_dim; k0 += 64) {
      *reinterpret_cast<uint2*>(&smem.wm.sX[x_r][x_swz_c]) = px;
      *reinterpret_cast<uint4*>(&smem.wm.sW[w_r][w_swz_c]) = pw;
      __syncthreads();

      const int32_t k_next = k0 + 64;
      if (k_next < q_dim) {
        px = load_x4(k_next);
        pw = load_w8(k_next);
      }

      const int32_t ks0 = wk ^ row_swz;
      const int32_t ks1 = (wk + 8) ^ row_swz;
      const bf16_vec16_t fa = dev_ld_bf16_frag16_2x8(
          &smem.wm.sX[row_in_16][ks0], &smem.wm.sX[row_in_16][ks1]);
      const bf16_vec16_t fb = dev_ld_bf16_frag16_2x8(
          &smem.wm.sW[wn + row_in_16][ks0], &smem.wm.sW[wn + row_in_16][ks1]);
      acc = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fb, acc);
      __builtin_amdgcn_sched_barrier(0);
      if (k_next < q_dim) __syncthreads();
    }
  }
  __syncthreads();

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  if (wave_k > 0) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t r = i * 2 + half_off;
      if (r < kMaxM && r < M) {
        smem.ep.sRed[wave_k - 1][r][wn + col] = acc[i];
      }
    }
  }
  __syncthreads();

  if (wave_k == 0) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t r = i * 2 + half_off;
      if (r < kMaxM && r < M) {
        smem.ep.sOut[r][wn + col] =
            acc[i] + smem.ep.sRed[0][r][wn + col] +
            smem.ep.sRed[1][r][wn + col] + smem.ep.sRed[2][r][wn + col];
      }
    }
  }
  __syncthreads();

  if (tid >= 32) return;
  const int32_t c = tile_n + tid;
  if (c >= D) return;

  float xc[kMaxM];
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) {
    xc[m] = (m < M) ? smem.ep.sOut[m][tid] : 0.0f;
  }

  sdot4_apply_sconv4_solospec_epilogue<kMaxM>(
      c, xc, y_out, weight_c4, spans, tree_parents, n_spans,
      hist_live, hist_trace, n_visits, read_visit, write_visit, D, mode, add_to_out);
}

// ---------------------------------------------------------------------------
// 3H. Mid-Batch (M=17..64) 32x64x64 BF16 WMMA Fused6 GEMM (F32 or BF16 input)
// Closes the is_looped=true M=17..64 BF16 W_o / linear gap (36..72 WGs on D=2304,
// 12 KiB XOR-swizzled LDS, zero f32_to_bf16 kernel launch when kInputBf16=false!).
// Grid: (slabs.off[n_slabs], ceil(M / 32), 1), Block: 256. Requires (K & 7) == 0.
// ---------------------------------------------------------------------------
template <bool kInputBf16 = false>
__global__ void __launch_bounds__(256) k_engine_bf16_wmma_gemm_32x64_fused6(
    hip_gemm_moe::hip_kernels::FusedGemvSlabs6 slabs,
    const void* __restrict__ X_ptr,
    const float* __restrict__ single_bias,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 64;

  const int32_t g_n_tile = static_cast<int32_t>(blockIdx.x);
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  if (g_n_tile >= slabs.off[n_slabs] || tile_m >= M) return;

  int32_t si = 0;
#pragma unroll
  for (int32_t s = 0; s < 6; ++s) {
    if (s < n_slabs && g_n_tile >= slabs.off[s]) si = s;
  }
  const uint16_t* __restrict__ W_bf16 = slabs.w[si];
  float* __restrict__ Y = slabs.y[si];
  const int32_t N = slabs.n[si];
  const int32_t tile_n = (g_n_tile - slabs.off[si]) * kBn;

  __shared__ alignas(16) uint16_t sX[kBm][kBk];
  __shared__ alignas(16) uint16_t sW[kBn][kBk];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 16;  // 0 or 16
  const int32_t wn = (wave & 3) * 16;   // 0, 16, 32, 48
  const int32_t row_in_16 = lane & 15;
  const int32_t row_swz = (row_in_16 & 7) << 3;

  f32_vec8_t acc{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) acc[i] = 0.0f;

  const int32_t ld_r = tid >> 3;        // 0..31
  const int32_t ld_c = (tid & 7) << 3;  // 0, 8, ..., 56
  const int32_t swz_c = ld_c ^ ((ld_r & 7) << 3);

  const int32_t gm_x = tile_m + ld_r;
  const int32_t gn0 = tile_n + ld_r;
  const int32_t gn1 = tile_n + ld_r + 32;

  const float* x_f32_base = (!kInputBf16 && gm_x < M)
      ? (static_cast<const float*>(X_ptr) + static_cast<size_t>(gm_x) * static_cast<size_t>(K) + ld_c)
      : nullptr;
  const uint16_t* x_bf16_base = (kInputBf16 && gm_x < M)
      ? (static_cast<const uint16_t*>(X_ptr) + static_cast<size_t>(gm_x) * static_cast<size_t>(K) + ld_c)
      : nullptr;
  const uint16_t* w0_base = (gn0 < N)
      ? (W_bf16 + static_cast<size_t>(gn0) * static_cast<size_t>(K) + ld_c)
      : nullptr;
  const uint16_t* w1_base = (gn1 < N)
      ? (W_bf16 + static_cast<size_t>(gn1) * static_cast<size_t>(K) + ld_c)
      : nullptr;

  auto load_x8 = [&](int32_t k0) __attribute__((always_inline)) -> uint4 {
    if (k0 + ld_c + 7 >= K) return make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kInputBf16) {
      return x_bf16_base ? *reinterpret_cast<const uint4*>(x_bf16_base + k0)
                         : make_uint4(0u, 0u, 0u, 0u);
    } else {
      if (!x_f32_base) return make_uint4(0u, 0u, 0u, 0u);
      const float4 v0 = *reinterpret_cast<const float4*>(x_f32_base + k0);
      const float4 v1 = *reinterpret_cast<const float4*>(x_f32_base + k0 + 4);
      return make_uint4(
          dev_pack_bf16_pair_finite(v0.x, v0.y), dev_pack_bf16_pair_finite(v0.z, v0.w),
          dev_pack_bf16_pair_finite(v1.x, v1.y), dev_pack_bf16_pair_finite(v1.z, v1.w));
    }
  };
  auto load_w8 = [&](const uint16_t* wb, int32_t k0) __attribute__((always_inline)) -> uint4 {
    return (wb && k0 + ld_c + 7 < K) ? *reinterpret_cast<const uint4*>(wb + k0)
                                     : make_uint4(0u, 0u, 0u, 0u);
  };

  if (K > 0) {
    uint4 px = load_x8(0);
    uint4 pw0 = load_w8(w0_base, 0);
    uint4 pw1 = load_w8(w1_base, 0);
#pragma unroll 1
    for (int32_t k0 = 0; k0 < K; k0 += kBk) {
      *reinterpret_cast<uint4*>(&sX[ld_r][swz_c]) = px;
      *reinterpret_cast<uint4*>(&sW[ld_r][swz_c]) = pw0;
      *reinterpret_cast<uint4*>(&sW[ld_r + 32][swz_c]) = pw1;
      __syncthreads();

      const int32_t k_next = k0 + kBk;
      if (k_next < K) {
        px = load_x8(k_next);
        pw0 = load_w8(w0_base, k_next);
        pw1 = load_w8(w1_base, k_next);
      }

#pragma unroll
      for (int32_t ks = 0; ks < kBk; ks += 16) {
        const int32_t ks0 = ks ^ row_swz;
        const int32_t ks1 = (ks + 8) ^ row_swz;
        const bf16_vec16_t fa = dev_ld_bf16_frag16_2x8(
            &sX[wm + row_in_16][ks0], &sX[wm + row_in_16][ks1]);
        const bf16_vec16_t fb = dev_ld_bf16_frag16_2x8(
            &sW[wn + row_in_16][ks0], &sW[wn + row_in_16][ks1]);
        acc = hip_gemm_moe::hip_kernels::wmma_bf16_16x16x16(fa, fb, acc);
        __builtin_amdgcn_sched_barrier(0);
      }
      if (k_next < K) __syncthreads();
    }
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = tile_n + wn + col;
  if (gn < N) {
    const float b_val = (n_slabs == 1 && single_bias) ? single_bias[gn] : 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = tile_m + wm + i * 2 + half_off;
      if (gm < M) {
        Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[i] + b_val;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3I. Fused Decode MessageGate (M=2..8) without CU Starvation
//   1) k_engine_msggate_norm_down_slabs: fuses norms + down_bf16 across kS slabs
//      (kS=1 FFN, kS=3 Q/K/V) and zeroes optional ss_out[kS, M].
//   2) k_engine_msggate_apply_slabs: keeps D/4 = 576 WGs/slab (0 CU starvation),
//      supports BF16 out & accumulates L2 sum-of-squares ss_out[kS, M].
//   3) k_engine_rmsnorm_from_ss_slabs: 40-CU parallel RMSNorm + optional Q8_1 quant.
// ---------------------------------------------------------------------------
template <int32_t kMaxM, int32_t kS, bool kCurBf16 = false, bool kMsgBf16 = false>
__global__ void __launch_bounds__(128) k_engine_msggate_norm_down_slabs(
    MsgGateDecodeSlabs slabs,
    float* __restrict__ ss_out,
    int32_t M,
    int32_t D,
    int32_t rank,
    float eps) {
  static_assert(kMaxM >= 1 && kMaxM <= 8, "kMaxM must be 1..8");
  static_assert(kS == 1 || kS == 3, "kS must be 1 or 3");
  const int32_t k = static_cast<int32_t>(blockIdx.x);
  const int32_t si = static_cast<int32_t>(blockIdx.y);
  if (k >= rank || si >= kS) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  (void)ss_out;

  const uint16_t* wd_h = slabs.w_down[si] + static_cast<size_t>(k) * static_cast<size_t>(2 * D);
  const uint16_t* wd_m = wd_h + static_cast<size_t>(D);
  const int32_t d8 = D >> 3;
  const uint4* wdh4 = reinterpret_cast<const uint4*>(wd_h);
  const uint4* wdm4 = reinterpret_cast<const uint4*>(wd_m);

  float acc_h[kMaxM];
  float acc_m[kMaxM];
  float ssh[kMaxM];
  float ssm[kMaxM];
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) {
    acc_h[m] = 0.0f;
    acc_m[m] = 0.0f;
    ssh[m] = 0.0f;
    ssm[m] = 0.0f;
  }

  for (int32_t i8 = tid; i8 < d8; i8 += 128) {
    const int32_t col = i8 << 3;
    const uint4 wh = wdh4[i8];
    const uint4 wm = wdm4[i8];
    const float wh0 = dev_bf16_to_f32(static_cast<uint16_t>(wh.x & 0xffffu));
    const float wh1 = dev_bf16_to_f32(static_cast<uint16_t>(wh.x >> 16u));
    const float wh2 = dev_bf16_to_f32(static_cast<uint16_t>(wh.y & 0xffffu));
    const float wh3 = dev_bf16_to_f32(static_cast<uint16_t>(wh.y >> 16u));
    const float wh4 = dev_bf16_to_f32(static_cast<uint16_t>(wh.z & 0xffffu));
    const float wh5 = dev_bf16_to_f32(static_cast<uint16_t>(wh.z >> 16u));
    const float wh6 = dev_bf16_to_f32(static_cast<uint16_t>(wh.w & 0xffffu));
    const float wh7 = dev_bf16_to_f32(static_cast<uint16_t>(wh.w >> 16u));
    const float wm0 = dev_bf16_to_f32(static_cast<uint16_t>(wm.x & 0xffffu));
    const float wm1 = dev_bf16_to_f32(static_cast<uint16_t>(wm.x >> 16u));
    const float wm2 = dev_bf16_to_f32(static_cast<uint16_t>(wm.y & 0xffffu));
    const float wm3 = dev_bf16_to_f32(static_cast<uint16_t>(wm.y >> 16u));
    const float wm4 = dev_bf16_to_f32(static_cast<uint16_t>(wm.z & 0xffffu));
    const float wm5 = dev_bf16_to_f32(static_cast<uint16_t>(wm.z >> 16u));
    const float wm6 = dev_bf16_to_f32(static_cast<uint16_t>(wm.w & 0xffffu));
    const float wm7 = dev_bf16_to_f32(static_cast<uint16_t>(wm.w >> 16u));

#pragma unroll
    for (int32_t m = 0; m < kMaxM; ++m) {
      if (m < M) {
        const size_t ro = static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(col);
        float4 ch0, ch1;
        if constexpr (kCurBf16) {
          const uint4 cu = *reinterpret_cast<const uint4*>(slabs.h_cur_bf16[si] + ro);
          ch0 = make_float4(
              dev_bf16_to_f32(static_cast<uint16_t>(cu.x & 0xffffu)),
              dev_bf16_to_f32(static_cast<uint16_t>(cu.x >> 16u)),
              dev_bf16_to_f32(static_cast<uint16_t>(cu.y & 0xffffu)),
              dev_bf16_to_f32(static_cast<uint16_t>(cu.y >> 16u)));
          ch1 = make_float4(
              dev_bf16_to_f32(static_cast<uint16_t>(cu.z & 0xffffu)),
              dev_bf16_to_f32(static_cast<uint16_t>(cu.z >> 16u)),
              dev_bf16_to_f32(static_cast<uint16_t>(cu.w & 0xffffu)),
              dev_bf16_to_f32(static_cast<uint16_t>(cu.w >> 16u)));
        } else {
          ch0 = *reinterpret_cast<const float4*>(slabs.h_cur[si] + ro);
          ch1 = *reinterpret_cast<const float4*>(slabs.h_cur[si] + ro + 4);
        }
        float4 cm0, cm1;
        if constexpr (kMsgBf16) {
          const uint4 hu = *reinterpret_cast<const uint4*>(slabs.h_msg_bf16[si] + ro);
          cm0 = make_float4(
              dev_bf16_to_f32(static_cast<uint16_t>(hu.x & 0xffffu)),
              dev_bf16_to_f32(static_cast<uint16_t>(hu.x >> 16u)),
              dev_bf16_to_f32(static_cast<uint16_t>(hu.y & 0xffffu)),
              dev_bf16_to_f32(static_cast<uint16_t>(hu.y >> 16u)));
          cm1 = make_float4(
              dev_bf16_to_f32(static_cast<uint16_t>(hu.z & 0xffffu)),
              dev_bf16_to_f32(static_cast<uint16_t>(hu.z >> 16u)),
              dev_bf16_to_f32(static_cast<uint16_t>(hu.w & 0xffffu)),
              dev_bf16_to_f32(static_cast<uint16_t>(hu.w >> 16u)));
        } else {
          cm0 = *reinterpret_cast<const float4*>(slabs.h_msg[si] + ro);
          cm1 = *reinterpret_cast<const float4*>(slabs.h_msg[si] + ro + 4);
        }

        acc_h[m] = fmaf(wh0, ch0.x, fmaf(wh1, ch0.y, fmaf(wh2, ch0.z, fmaf(wh3, ch0.w, acc_h[m]))));
        acc_h[m] = fmaf(wh4, ch1.x, fmaf(wh5, ch1.y, fmaf(wh6, ch1.z, fmaf(wh7, ch1.w, acc_h[m]))));
        acc_m[m] = fmaf(wm0, cm0.x, fmaf(wm1, cm0.y, fmaf(wm2, cm0.z, fmaf(wm3, cm0.w, acc_m[m]))));
        acc_m[m] = fmaf(wm4, cm1.x, fmaf(wm5, cm1.y, fmaf(wm6, cm1.z, fmaf(wm7, cm1.w, acc_m[m]))));

        ssh[m] = fmaf(ch0.x, ch0.x, fmaf(ch0.y, ch0.y, fmaf(ch0.z, ch0.z, fmaf(ch0.w, ch0.w, ssh[m]))));
        ssh[m] = fmaf(ch1.x, ch1.x, fmaf(ch1.y, ch1.y, fmaf(ch1.z, ch1.z, fmaf(ch1.w, ch1.w, ssh[m]))));
        ssm[m] = fmaf(cm0.x, cm0.x, fmaf(cm0.y, cm0.y, fmaf(cm0.z, cm0.z, fmaf(cm0.w, cm0.w, ssm[m]))));
        ssm[m] = fmaf(cm1.x, cm1.x, fmaf(cm1.y, cm1.y, fmaf(cm1.z, cm1.z, fmaf(cm1.w, cm1.w, ssm[m]))));
      }
    }
  }

  __shared__ float s_red[4][4][kMaxM];
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) {
    if (m < M) {
      const float vh = dev_warp_sum32(acc_h[m]);
      const float vm = dev_warp_sum32(acc_m[m]);
      const float sh = dev_warp_sum32(ssh[m]);
      const float sm = dev_warp_sum32(ssm[m]);
      if (lane == 0) {
        s_red[0][wave][m] = vh;
        s_red[1][wave][m] = vm;
        s_red[2][wave][m] = sh;
        s_red[3][wave][m] = sm;
      }
    }
  }
  __syncthreads();

  if (tid < M && tid < kMaxM) {
    const float tot_ah = s_red[0][0][tid] + s_red[0][1][tid] + s_red[0][2][tid] + s_red[0][3][tid];
    const float tot_am = s_red[1][0][tid] + s_red[1][1][tid] + s_red[1][2][tid] + s_red[1][3][tid];
    const float tot_sh = s_red[2][0][tid] + s_red[2][1][tid] + s_red[2][2][tid] + s_red[2][3][tid];
    const float tot_sm = s_red[3][0][tid] + s_red[3][1][tid] + s_red[3][2][tid] + s_red[3][3][tid];
    const float inv_h = rsqrtf(tot_sh / static_cast<float>(D) + eps);
    const float inv_m = rsqrtf(tot_sm / static_cast<float>(D) + eps);
    slabs.z_out[si][static_cast<size_t>(tid) * static_cast<size_t>(rank) + k] =
        tot_ah * inv_h + tot_am * inv_m;
  }
}

template <int32_t kMaxM, int32_t kS, bool kCurBf16 = false, bool kMsgBf16 = false, bool kOutBf16 = false>
__global__ void __launch_bounds__(128) k_engine_msggate_apply_slabs(
    MsgGateDecodeSlabs slabs,
    float* __restrict__ ss_part,
    int32_t M,
    int32_t D,
    int32_t rank) {
  static_assert(kMaxM >= 1 && kMaxM <= 8, "kMaxM must be 1..8");
  static_assert(kS == 1 || kS == 3, "kS must be 1 or 3");
  const int32_t si = static_cast<int32_t>(blockIdx.y);
  if (si >= kS) return;

  __shared__ float sZ[kMaxM > 1 ? kMaxM : 1][kMaxM > 1 ? 64 : 1];
  __shared__ float s_sq[4][kMaxM];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const float* z_in = slabs.z_out[si];
  if constexpr (kMaxM > 1) {
    const int32_t tot_z = M * rank;
    for (int32_t idx = tid; idx < tot_z; idx += 128) {
      const int32_t m = idx / rank;
      const int32_t k = idx - m * rank;
      sZ[m][k] = z_in[idx];
    }
    __syncthreads();
  }

  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t k = lane * 2;

  float sq_acc[kMaxM];
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) sq_acc[m] = 0.0f;

#pragma unroll
  for (int32_t c = 0; c < 4; ++c) {
    const int32_t j = static_cast<int32_t>(blockIdx.x) * 16 + c * 4 + wave;
    const bool active_j = (j < D);
    float wf0 = 0.0f, wf1 = 0.0f, wg0 = 0.0f, wg1 = 0.0f;
    if (active_j) {
      const uint16_t* wf = slabs.w_forget[si] + static_cast<size_t>(j) * static_cast<size_t>(rank);
      const uint16_t* wg = slabs.w_gain[si] + static_cast<size_t>(j) * static_cast<size_t>(rank);
      if (k + 1 < rank) {
        const uint32_t f2 = *reinterpret_cast<const uint32_t*>(wf + k);
        const uint32_t g2 = *reinterpret_cast<const uint32_t*>(wg + k);
        wf0 = dev_bf16_to_f32(static_cast<uint16_t>(f2 & 0xffffu));
        wf1 = dev_bf16_to_f32(static_cast<uint16_t>(f2 >> 16u));
        wg0 = dev_bf16_to_f32(static_cast<uint16_t>(g2 & 0xffffu));
        wg1 = dev_bf16_to_f32(static_cast<uint16_t>(g2 >> 16u));
      } else if (k < rank) {
        wf0 = dev_bf16_to_f32(wf[k]);
        wg0 = dev_bf16_to_f32(wg[k]);
      }
    }

#pragma unroll
    for (int32_t m = 0; m < kMaxM; ++m) {
      if (m < M) {
        float df = 0.0f;
        float dg = 0.0f;
        if (active_j) {
          if constexpr (kMaxM == 1) {
            if (k + 1 < rank) {
              const float2 zv = *reinterpret_cast<const float2*>(z_in + k);
              df = fmaf(wf0, zv.x, wf1 * zv.y);
              dg = fmaf(wg0, zv.x, wg1 * zv.y);
            } else if (k < rank) {
              const float z0 = z_in[k];
              df = wf0 * z0;
              dg = wg0 * z0;
            }
          } else {
            if (k + 1 < rank) {
              const float z0 = sZ[m][k];
              const float z1 = sZ[m][k + 1];
              df = fmaf(wf0, z0, wf1 * z1);
              dg = fmaf(wg0, z0, wg1 * z1);
            } else if (k < rank) {
              const float z0 = sZ[m][k];
              df = wf0 * z0;
              dg = wg0 * z0;
            }
          }
        }
        df = dev_warp_sum32(df);
        dg = dev_warp_sum32(dg);
        if (active_j && lane == 0) {
          const size_t off = static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(j);
          const float hc = kCurBf16 ? dev_bf16_to_f32(slabs.h_cur_bf16[si][off]) : slabs.h_cur[si][off];
          const float hm = kMsgBf16 ? dev_bf16_to_f32(slabs.h_msg_bf16[si][off]) : slabs.h_msg[si][off];
          const float val = (1.0f - tanhf(df)) * hc + tanhf(dg) * hm;
          if constexpr (kOutBf16) {
            const uint16_t b = dev_f32_to_bf16(val);
            slabs.out_bf16[si][off] = b;
            if (ss_part != nullptr) {
              const float bv = dev_bf16_to_f32(b);
              sq_acc[m] = fmaf(bv, bv, sq_acc[m]);
            }
          } else {
            slabs.out_f32[si][off] = val;
            if (ss_part != nullptr) {
              sq_acc[m] = fmaf(val, val, sq_acc[m]);
            }
          }
        }
      }
    }
  }

  if (ss_part != nullptr) {
    if (lane == 0) {
#pragma unroll
      for (int32_t m = 0; m < kMaxM; ++m) s_sq[wave][m] = sq_acc[m];
    }
    __syncthreads();
    if (tid < M && tid < kMaxM) {
      const float wg_ss = s_sq[0][tid] + s_sq[1][tid] + s_sq[2][tid] + s_sq[3][tid];
      const size_t row_idx =
          (static_cast<size_t>(si) * static_cast<size_t>(M) + static_cast<size_t>(tid)) *
              static_cast<size_t>(gridDim.x) +
          static_cast<size_t>(blockIdx.x);
      ss_part[row_idx] = wg_ss;
    }
  }
}

template <int32_t kS, bool kInBf16 = false, bool kOutF32 = true, bool kOutQ8 = false>
__global__ void __launch_bounds__(128) k_engine_rmsnorm_from_ss_slabs(
    MsgGateDecodeSlabs slabs,
    const float* __restrict__ ss_part,
    int32_t M,
    int32_t D,
    float eps) {
  static_assert(kS == 1 || kS == 3, "kS must be 1 or 3");
  const int32_t nblk = D >> 5;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t b = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  const int32_t si = static_cast<int32_t>(blockIdx.z);
  if (m >= M || si >= kS) return;

  const int32_t n_parts = static_cast<int32_t>(msggate_apply_grid_x(D));
  const float* part_row =
      ss_part + (static_cast<size_t>(si) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                    static_cast<size_t>(n_parts);
  float local_ss = 0.0f;
  for (int32_t p = tid; p < n_parts; p += 128) {
    local_ss += part_row[p];
  }
  local_ss = dev_warp_sum32(local_ss);
  __shared__ float s_part_red[4];
  if (lane == 0) s_part_red[wave] = local_ss;
  __syncthreads();
  if (b >= nblk) return;

  const float ss = s_part_red[0] + s_part_red[1] + s_part_red[2] + s_part_red[3];
  const int32_t col = (b << 5) + lane;
  const size_t off = static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(col);
  const float inv_rms = rsqrtf(ss / static_cast<float>(D) + eps);
  const float x_val = kInBf16 ? dev_bf16_to_f32(slabs.out_bf16[si][off]) : slabs.out_f32[si][off];
  const float w = slabs.rms_w[si] ? slabs.rms_w[si][col] : 1.0f;
  const float o = x_val * inv_rms * w;

  if constexpr (kOutF32) {
    if (slabs.norm_out_f32[si]) slabs.norm_out_f32[si][off] = o;
  }
  if constexpr (kOutQ8) {
    if (slabs.norm_out_q8_qs[si] && slabs.norm_out_q8_d[si]) {
      float amax = fabsf(o);
#pragma unroll
      for (int32_t sh = 16; sh > 0; sh >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, sh, 32));
      }
      const float d_x = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      const int32_t q = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, o * inv)));
      slabs.norm_out_q8_qs[si][off] = static_cast<int8_t>(q);
      if (lane == 0) {
        slabs.norm_out_q8_d[si][static_cast<size_t>(m) * static_cast<size_t>(nblk) + b] = d_x;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3J. Decode AttnRes Depth Mix with BF16 Output (halves d_msg_out / d_ar_out traffic)
// Grid: (M), Block: 256. Requires (D & 3) == 0 && n_src in 1..16.
// ---------------------------------------------------------------------------
template <int32_t NQ>
__global__ void __launch_bounds__(256) k_engine_attnres_depth_mix_f32_outbf16(
    DecodeSourcePtrs16 sources,
    int32_t n_src,
    const float* __restrict__ queries,
    uint16_t* __restrict__ out_bf16,
    int32_t M,
    int32_t D) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || n_src <= 0 || n_src > 16 || (D & 3) != 0) return;
  __shared__ float smem[NQ][8];
  __shared__ float logits[NQ][16];
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float scale = rsqrtf(static_cast<float>(D));
  const int32_t d4 = D >> 2;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  for (int32_t s = 0; s < n_src; ++s) {
    const float4* xs4 = reinterpret_cast<const float4*>(sources.p[s] + row_off);
    float dot[NQ];
#pragma unroll
    for (int32_t qi = 0; qi < NQ; ++qi) dot[qi] = 0.0f;
    for (int32_t j = tid; j < d4; j += 256) {
      const float4 a = xs4[j];
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        const float4 b = reinterpret_cast<const float4*>(
            queries + static_cast<size_t>(qi) * static_cast<size_t>(D))[j];
        dot[qi] = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, dot[qi]))));
      }
    }
#pragma unroll
    for (int32_t qi = 0; qi < NQ; ++qi) {
      const float wd = dev_warp_sum32(dot[qi]);
      if (lane == 0) smem[qi][wave] = wd;
    }
    __syncthreads();
    if (wave == 0) {
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        float tot = dev_warp_sum32((lane < 8) ? smem[qi][lane] : 0.0f);
        if (lane == 0) logits[qi][s] = tot * scale;
      }
    }
    __syncthreads();
  }
  if (tid < NQ) {
    float mx = logits[tid][0];
    for (int32_t s = 1; s < n_src; ++s) mx = fmaxf(mx, logits[tid][s]);
    float sum = 0.0f;
    for (int32_t s = 0; s < n_src; ++s) {
      logits[tid][s] = __expf(logits[tid][s] - mx);
      sum += logits[tid][s];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int32_t s = 0; s < n_src; ++s) logits[tid][s] *= inv;
  }
  __syncthreads();
  for (int32_t j = tid; j < d4; j += 256) {
    float4 acc[NQ];
#pragma unroll
    for (int32_t qi = 0; qi < NQ; ++qi) acc[qi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int32_t s = 0; s < n_src; ++s) {
      const float4 v = reinterpret_cast<const float4*>(sources.p[s] + row_off)[j];
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        const float w = logits[qi][s];
        acc[qi].x = fmaf(w, v.x, acc[qi].x);
        acc[qi].y = fmaf(w, v.y, acc[qi].y);
        acc[qi].z = fmaf(w, v.z, acc[qi].z);
        acc[qi].w = fmaf(w, v.w, acc[qi].w);
      }
    }
#pragma unroll
    for (int32_t qi = 0; qi < NQ; ++qi) {
      uint16_t* y = out_bf16 +
                    (static_cast<size_t>(qi) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                        static_cast<size_t>(D);
      reinterpret_cast<uint2*>(y)[j] = make_uint2(
          dev_pack_bf16_pair_finite(acc[qi].x, acc[qi].y),
          dev_pack_bf16_pair_finite(acc[qi].z, acc[qi].w));
    }
  }
}

template <int32_t NQ>
__global__ void __launch_bounds__(256) k_engine_attnres_depth_mix_cur_f32_outbf16(
    DecodeSourcePtrs16 completed_blocks,
    int32_t n_blocks,
    const float* __restrict__ cur_hidden,
    const float* __restrict__ queries,
    uint16_t* __restrict__ out_bf16,
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || n_blocks <= 0 || n_blocks > 15 || (D & 3) != 0 || D > 5120) return;
  __shared__ float smem[15][NQ][8];
  __shared__ float smem_ss[8];
  __shared__ float logits[NQ][16];
  __shared__ float s_cur_inv;
  const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(D);
  const float scale = rsqrtf(static_cast<float>(D));
  const int32_t d4 = D >> 2;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  const float4* cur4 = reinterpret_cast<const float4*>(cur_hidden + row_off);
  float4 h_reg[5];
  float4 q_reg[NQ][5];
  float cur_ss = 0.0f;
  float cur_dot[NQ];
#pragma unroll
  for (int32_t qi = 0; qi < NQ; ++qi) cur_dot[qi] = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 5; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      const float4 a = cur4[j];
      h_reg[k] = a;
      cur_ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, cur_ss))));
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        const float4 b = reinterpret_cast<const float4*>(
            queries + static_cast<size_t>(qi) * static_cast<size_t>(D))[j];
        q_reg[qi][k] = b;
        cur_dot[qi] = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, cur_dot[qi]))));
      }
    }
  }
  cur_ss = dev_warp_sum32(cur_ss);
  if (lane == 0) smem_ss[wave] = cur_ss;
#pragma unroll
  for (int32_t qi = 0; qi < NQ; ++qi) {
    const float wd = dev_warp_sum32(cur_dot[qi]);
    if (lane == 0) smem[0][qi][wave] = wd;
  }
  __syncthreads();
  if (wave == 0) {
    float tot_ss = dev_warp_sum32((lane < 8) ? smem_ss[lane] : 0.0f);
    if (lane == 0) s_cur_inv = rsqrtf(tot_ss / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float cur_inv = s_cur_inv;

  if (wave < NQ) {
    float tot = dev_warp_sum32((lane < 8) ? smem[0][wave][lane] : 0.0f);
    if (lane == 0) logits[wave][n_blocks] = tot * cur_inv * scale;
  }
  __syncthreads();
  for (int32_t s = 0; s < n_blocks; ++s) {
    const float4* xs4 = reinterpret_cast<const float4*>(completed_blocks.p[s] + row_off);
    float dot[NQ];
#pragma unroll
    for (int32_t qi = 0; qi < NQ; ++qi) dot[qi] = 0.0f;
#pragma unroll
    for (int32_t k = 0; k < 5; ++k) {
      const int32_t j = tid + k * 256;
      if (j < d4) {
        const float4 a = xs4[j];
#pragma unroll
        for (int32_t qi = 0; qi < NQ; ++qi) {
          const float4 b = q_reg[qi][k];
          dot[qi] = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, dot[qi]))));
        }
      }
    }
#pragma unroll
    for (int32_t qi = 0; qi < NQ; ++qi) {
      const float wd = dev_warp_sum32(dot[qi]);
      if (lane == 0) smem[s][qi][wave] = wd;
    }
  }
  __syncthreads();
  if (wave < NQ) {
    for (int32_t s = 0; s < n_blocks; ++s) {
      float tot = dev_warp_sum32((lane < 8) ? smem[s][wave][lane] : 0.0f);
      if (lane == 0) logits[wave][s] = tot * scale;
    }
  }
  __syncthreads();

  const int32_t n_src = n_blocks + 1;
  if (tid < NQ) {
    float mx = logits[tid][0];
    for (int32_t s = 1; s < n_src; ++s) mx = fmaxf(mx, logits[tid][s]);
    float sum = 0.0f;
    for (int32_t s = 0; s < n_src; ++s) {
      logits[tid][s] = __expf(logits[tid][s] - mx);
      sum += logits[tid][s];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int32_t s = 0; s < n_src; ++s) logits[tid][s] *= inv;
  }
  __syncthreads();

#pragma unroll
  for (int32_t k = 0; k < 5; ++k) {
    const int32_t j = tid + k * 256;
    if (j < d4) {
      float4 acc[NQ];
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        const float wc = logits[qi][n_blocks] * cur_inv;
        acc[qi] = make_float4(h_reg[k].x * wc, h_reg[k].y * wc,
                              h_reg[k].z * wc, h_reg[k].w * wc);
      }
      for (int32_t s = 0; s < n_blocks; ++s) {
        const float4 v = reinterpret_cast<const float4*>(completed_blocks.p[s] + row_off)[j];
#pragma unroll
        for (int32_t qi = 0; qi < NQ; ++qi) {
          const float w = logits[qi][s];
          acc[qi].x = fmaf(w, v.x, acc[qi].x);
          acc[qi].y = fmaf(w, v.y, acc[qi].y);
          acc[qi].z = fmaf(w, v.z, acc[qi].z);
          acc[qi].w = fmaf(w, v.w, acc[qi].w);
        }
      }
#pragma unroll
      for (int32_t qi = 0; qi < NQ; ++qi) {
        uint16_t* y = out_bf16 +
                      (static_cast<size_t>(qi) * static_cast<size_t>(M) + static_cast<size_t>(m)) *
                          static_cast<size_t>(D);
        reinterpret_cast<uint2*>(y)[j] = make_uint2(
            dev_pack_bf16_pair_finite(acc[qi].x, acc[qi].y),
            dev_pack_bf16_pair_finite(acc[qi].z, acc[qi].w));
      }
    }
  }
}

}  // namespace hip_kernels

#endif  // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace kps::keel::vellum_decode_sdot4
