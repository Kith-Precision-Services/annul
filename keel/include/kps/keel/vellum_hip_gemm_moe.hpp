// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Clean-Room Vellum Dense BF16/Q8_0 Linear, Top-8 Sigmoid+Bias Router,
// Compact Expert Bucket Builder, and Grouped Mix-a IQ2_S/IQ3_S/MXFP4 MoE Kernels.
//
// Dual host-reference (C++20, ASan+UBSan testable) + AMD ROCm/HIP RDNA3.5 (gfx1151)
// Wave32 WMMA kernels guarded cleanly under #if defined(__HIP_PLATFORM_AMD__).
// Built strictly over kps::keel::quant (e8_lattice_quant.hpp) with zero borrowed
// third-party headers or lookup tables.

#pragma once

#include "kps/keel/e8_lattice_quant.hpp"
#include "kps/keel/vellum_hip_backend.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#endif

namespace kps::keel::hip_gemm_moe {

inline constexpr int32_t kDefaultNumExperts = 128;
inline constexpr int32_t kDefaultTopK = 8;
inline constexpr float kDefaultRouteScale = 8.0f;
inline constexpr float kDefaultSituBeta = 4.0f;
inline constexpr float kDefaultSituLinearBeta = 25.0f;
inline constexpr size_t kMxfp4BlockElems = 32;
inline constexpr size_t kMxfp4BlockBytes = 17;

// Standard OCP Microscaling FP4 E2M1 table (doubled integer magnitudes; paired
// with half-UE8M0 exponent scale 0.5 * 2^(e - 127)).
inline constexpr std::array<int8_t, 16> kOcpMxfp4E2M1Doubled{
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

#if defined(__HIP_PLATFORM_AMD__)
#define KPS_VELLUM_HD __host__ __device__ inline
#else
#define KPS_VELLUM_HD inline
#endif

// Half-UE8M0 scale: 0.5 * 2^(e - 127).
[[nodiscard]] KPS_VELLUM_HD float mxfp4_e8m0_half_scale(uint8_t e) noexcept {
  uint32_t bits = 0;
  if (e < 2u) {
    bits = 0x00200000u << e;  // 2^-128 or 2^-127
  } else {
    bits = static_cast<uint32_t>(e - 1u) << 23u;
  }
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
  return __uint_as_float(bits);
#else
  return std::bit_cast<float>(bits);
#endif
}

// Exact Inkling-2-Mini SiTU gated activation:
//   SiTU(g, u; beta=4, linear_beta=25) = (beta * tanh(g / beta) * sigmoid(g))
//                                      * (linear_beta * tanh(u / linear_beta))
[[nodiscard]] KPS_VELLUM_HD float situ_f32(
    float g,
    float u,
    float beta = kDefaultSituBeta,
    float linear_beta = kDefaultSituLinearBeta) noexcept {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
  const float sig = 1.0f / (1.0f + __expf(-g));
  const float g_act = beta * tanhf(g / beta) * sig;
  const float u_act = linear_beta * tanhf(u / linear_beta);
#else
  const float sig = 1.0f / (1.0f + std::exp(-g));
  const float g_act = beta * std::tanh(g / beta) * sig;
  const float u_act = linear_beta * std::tanh(u / linear_beta);
#endif
  return g_act * u_act;
}

// Clean-room host MXFP4 (type 39) block & row dequantizers.
inline void dequant_mxfp4_block(const uint8_t* src, float* dst) noexcept {
  const float sc = mxfp4_e8m0_half_scale(src[0]);
  const uint8_t* qs = src + 1;
  for (size_t i = 0; i < 16u; ++i) {
    const uint8_t byte = qs[i];
    dst[i] = sc * static_cast<float>(kOcpMxfp4E2M1Doubled[byte & 0x0fu]);
    dst[i + 16u] = sc * static_cast<float>(kOcpMxfp4E2M1Doubled[byte >> 4u]);
  }
}

inline bool dequant_mxfp4_row(const uint8_t* src, float* dst, size_t n) noexcept {
  if ((n % kMxfp4BlockElems) != 0) return false;
  const size_t nb = n / kMxfp4BlockElems;
  for (size_t b = 0; b < nb; ++b) {
    dequant_mxfp4_block(src + b * kMxfp4BlockBytes, dst + b * kMxfp4BlockElems);
  }
  return true;
}

// ---------------------------------------------------------------------------
// 1. Dense BF16 / Q8_0 Linear GEMM/GEMV & Co-Issued K/V Projection (Host Ref)
// ---------------------------------------------------------------------------

// Y[m, n] = bias[n] + sum_k W_bf16[n, k] * X[m, k]
inline void host_bf16_linear(
    const uint16_t* W_bf16,
    const float* X,
    const float* bias,
    float* Y,
    int32_t M,
    int32_t N,
    int32_t K) noexcept {
  for (int32_t m = 0; m < M; ++m) {
    const float* x_row = X + static_cast<size_t>(m) * static_cast<size_t>(K);
    float* y_row = Y + static_cast<size_t>(m) * static_cast<size_t>(N);
    for (int32_t n = 0; n < N; ++n) {
      const uint16_t* w_row = W_bf16 + static_cast<size_t>(n) * static_cast<size_t>(K);
      float acc = bias ? bias[n] : 0.0f;
      for (int32_t k = 0; k < K; ++k) {
        acc += quant::bf16_to_f32(w_row[k]) * x_row[k];
      }
      y_row[n] = acc;
    }
  }
}

// Co-issued K/V BF16 projection sharing each activation row load X[m] across Wk and Wv.
inline void host_bf16_kv_coissue(
    const uint16_t* Wk_bf16,
    const uint16_t* Wv_bf16,
    const float* X,
    float* Yk,
    float* Yv,
    int32_t M,
    int32_t Nk,
    int32_t Nv,
    int32_t K) noexcept {
  for (int32_t m = 0; m < M; ++m) {
    const float* x_row = X + static_cast<size_t>(m) * static_cast<size_t>(K);
    float* yk_row = Yk + static_cast<size_t>(m) * static_cast<size_t>(Nk);
    float* yv_row = Yv + static_cast<size_t>(m) * static_cast<size_t>(Nv);
    for (int32_t n = 0; n < Nk; ++n) {
      const uint16_t* wk = Wk_bf16 + static_cast<size_t>(n) * static_cast<size_t>(K);
      float acc = 0.0f;
      for (int32_t k = 0; k < K; ++k) acc += quant::bf16_to_f32(wk[k]) * x_row[k];
      yk_row[n] = acc;
    }
    for (int32_t n = 0; n < Nv; ++n) {
      const uint16_t* wv = Wv_bf16 + static_cast<size_t>(n) * static_cast<size_t>(K);
      float acc = 0.0f;
      for (int32_t k = 0; k < K; ++k) acc += quant::bf16_to_f32(wv[k]) * x_row[k];
      yv_row[n] = acc;
    }
  }
}

// Y[m, n] = bias[n] + sum_k dequant_q8_0(W_q8[n, k]) * X[m, k]
inline bool host_q8_0_linear(
    const uint8_t* W_q8,
    const float* X,
    const float* bias,
    float* Y,
    int32_t M,
    int32_t N,
    int32_t K) noexcept {
  if (K <= 0 || (static_cast<size_t>(K) % quant::kQ8_0BlockElems) != 0) return false;
  const size_t nblk = static_cast<size_t>(K) / quant::kQ8_0BlockElems;
  const size_t row_bytes = nblk * quant::kQ8_0BlockBytes;
  for (int32_t m = 0; m < M; ++m) {
    const float* x_row = X + static_cast<size_t>(m) * static_cast<size_t>(K);
    float* y_row = Y + static_cast<size_t>(m) * static_cast<size_t>(N);
    for (int32_t n = 0; n < N; ++n) {
      const uint8_t* w_row = W_q8 + static_cast<size_t>(n) * row_bytes;
      float acc = bias ? bias[n] : 0.0f;
      for (size_t b = 0; b < nblk; ++b) {
        const uint8_t* blk = w_row + b * quant::kQ8_0BlockBytes;
        const float d = quant::f16_to_f32(quant::load_le16(blk));
        const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const float* xb = x_row + b * quant::kQ8_0BlockElems;
        float blk_sum = 0.0f;
        for (size_t i = 0; i < quant::kQ8_0BlockElems; ++i) {
          blk_sum += static_cast<float>(qs[i]) * xb[i];
        }
        acc += d * blk_sum;
      }
      y_row[n] = acc;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// 2. Top-8 Sigmoid + Routing-Bias Router & Compact Tile-Local Bucket Builder
// ---------------------------------------------------------------------------

struct RouterConfig {
  int32_t n_experts = kDefaultNumExperts;
  int32_t top_k = kDefaultTopK;
  float route_scale = kDefaultRouteScale;
};

// Deterministic Top-K sigmoid+bias router:
//   p[e] = sigmoid(logits[m, e]) (NaN -> 0)
//   score[e] = p[e] + bias[e]    (NaN -> -1e29)
//   Selects top_k experts by descending score[e] (smallest expert ID breaks ties).
//   Outputs unbiased normalized weights: w[k] = (p[id_k] / sum_j p[id_j]) * route_scale.
inline bool host_router_top8_sigmoid_bias(
    const float* logits,
    const float* bias,
    int32_t* topk_ids,
    float* topk_weights,
    int32_t M,
    const RouterConfig& cfg = {}) noexcept {
  if (M < 0 || cfg.n_experts <= 0 || cfg.top_k <= 0 || cfg.top_k > cfg.n_experts) {
    return false;
  }
  std::vector<float> probs(static_cast<size_t>(cfg.n_experts));
  std::vector<float> scores(static_cast<size_t>(cfg.n_experts));
  std::vector<uint8_t> chosen(static_cast<size_t>(cfg.n_experts));

  for (int32_t m = 0; m < M; ++m) {
    const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(cfg.n_experts);
    std::fill(chosen.begin(), chosen.end(), 0u);
    for (int32_t e = 0; e < cfg.n_experts; ++e) {
      float p = 1.0f / (1.0f + std::exp(-row[e]));
      if (!(p == p)) p = 0.0f;
      probs[static_cast<size_t>(e)] = p;
      float sc = p + (bias ? bias[e] : 0.0f);
      if (!(sc == sc)) sc = -1e29f;
      scores[static_cast<size_t>(e)] = sc;
    }

    int32_t* ids_out = topk_ids + static_cast<size_t>(m) * static_cast<size_t>(cfg.top_k);
    float* w_out = topk_weights + static_cast<size_t>(m) * static_cast<size_t>(cfg.top_k);
    float prob_sum = 0.0f;
    for (int32_t k = 0; k < cfg.top_k; ++k) {
      int32_t best_e = -1;
      float best_sc = -1e30f;
      for (int32_t e = 0; e < cfg.n_experts; ++e) {
        if (chosen[static_cast<size_t>(e)]) continue;
        const float sc = scores[static_cast<size_t>(e)];
        if (best_e < 0 || sc > best_sc || (sc == best_sc && e < best_e)) {
          best_e = e;
          best_sc = sc;
        }
      }
      chosen[static_cast<size_t>(best_e)] = 1u;
      ids_out[k] = best_e;
      const float p = probs[static_cast<size_t>(best_e)];
      w_out[k] = p;
      prob_sum += p;
    }
    const float inv_sum = (prob_sum > 0.0f) ? (cfg.route_scale / prob_sum) : 0.0f;
    for (int32_t k = 0; k < cfg.top_k; ++k) {
      w_out[k] *= inv_sum;
    }
  }
  return true;
}

// Compact expert bucket & tile-local worklist ticket plan.
struct ExpertTileTicket {
  int32_t expert_id = 0;
  int32_t bucket_start = 0;
  int32_t count = 0;  // 1..tile_rows
};

struct ExpertBucketPlan {
  int32_t n_experts = 0;
  int32_t top_k = 0;
  int32_t n_tokens = 0;
  int32_t tile_rows = 16;
  std::vector<int32_t> expert_offsets{};  // [n_experts + 1]
  std::vector<int32_t> bucket_token{};    // [M * top_k] -> token index m
  std::vector<int32_t> bucket_slot{};     // [M * top_k] -> m * top_k + k
  std::vector<int32_t> active_experts{};  // unique experts with count > 0
  std::vector<ExpertTileTicket> tiles{};  // striped tile-local execution tickets
};

inline ExpertBucketPlan host_build_expert_buckets(
    const int32_t* topk_ids,
    int32_t M,
    int32_t n_experts = kDefaultNumExperts,
    int32_t top_k = kDefaultTopK,
    int32_t tile_rows = 16) {
  ExpertBucketPlan plan{};
  plan.n_experts = n_experts;
  plan.top_k = top_k;
  plan.n_tokens = M;
  plan.tile_rows = std::max(1, tile_rows);
  plan.expert_offsets.assign(static_cast<size_t>(n_experts + 1), 0);

  const int32_t total = M * top_k;
  std::vector<int32_t> counts(static_cast<size_t>(n_experts), 0);
  for (int32_t i = 0; i < total; ++i) {
    const int32_t e = topk_ids[i];
    if (e >= 0 && e < n_experts) ++counts[static_cast<size_t>(e)];
  }
  for (int32_t e = 0; e < n_experts; ++e) {
    plan.expert_offsets[static_cast<size_t>(e + 1)] =
        plan.expert_offsets[static_cast<size_t>(e)] + counts[static_cast<size_t>(e)];
  }

  const int32_t assigned = plan.expert_offsets[static_cast<size_t>(n_experts)];
  plan.bucket_token.assign(static_cast<size_t>(assigned), 0);
  plan.bucket_slot.assign(static_cast<size_t>(assigned), 0);

  std::vector<int32_t> cursor(plan.expert_offsets.begin(),
                              plan.expert_offsets.begin() + n_experts);
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t k = 0; k < top_k; ++k) {
      const int32_t slot = m * top_k + k;
      const int32_t e = topk_ids[slot];
      if (e < 0 || e >= n_experts) continue;
      const int32_t dst = cursor[static_cast<size_t>(e)]++;
      plan.bucket_token[static_cast<size_t>(dst)] = m;
      plan.bucket_slot[static_cast<size_t>(dst)] = slot;
    }
  }

  for (int32_t e = 0; e < n_experts; ++e) {
    const int32_t beg = plan.expert_offsets[static_cast<size_t>(e)];
    const int32_t end = plan.expert_offsets[static_cast<size_t>(e + 1)];
    if (beg == end) continue;
    plan.active_experts.push_back(e);
    for (int32_t pos = beg; pos < end; pos += plan.tile_rows) {
      plan.tiles.push_back(ExpertTileTicket{e, pos, std::min(plan.tile_rows, end - pos)});
    }
  }
  return plan;
}

// ---------------------------------------------------------------------------
// 3. Grouped Mix-a IQ2_S / IQ3_S / MXFP4 MoE W13(SiTU) -> W2 Weighted Reduce
// ---------------------------------------------------------------------------

struct MixAExpertLayerView {
  VellumQuantFormat gu_fmt = VellumQuantFormat::IQ3_S;
  VellumQuantFormat dn_fmt = VellumQuantFormat::IQ2_S;
  int32_t hidden = 2304;
  int32_t logical_inter = 1152;
  int32_t stored_dn_inter = 1280;
  int32_t n_experts = kDefaultNumExperts;
  int32_t top_k = kDefaultTopK;
  bool interleaved_gu = true;  // true: rows 2*i=gate[i], 2*i+1=up[i]; false: [gate][up]
  float situ_beta = kDefaultSituBeta;
  float situ_linear_beta = kDefaultSituLinearBeta;

  const uint8_t* gu_base = nullptr;
  size_t gu_expert_stride = 0;
  const uint8_t* dn_base = nullptr;
  size_t dn_expert_stride = 0;
  const float* gate_scale = nullptr;  // optional [n_experts]
  const float* up_scale = nullptr;    // optional [n_experts]
  const float* dn_scale = nullptr;    // optional [n_experts]

  std::span<const uint64_t, quant::kIq2SCodebookSize> iq2s_cb = quant::e8_iq2s_codebook();
  std::span<const uint32_t, quant::kIq3SCodebookSize> iq3s_cb = quant::d4_odd_iq3s_codebook();
};

inline bool host_decode_quant_row(
    VellumQuantFormat fmt,
    const uint8_t* row_src,
    float* dst,
    size_t stored_cols,
    std::span<const uint64_t, quant::kIq2SCodebookSize> iq2s_cb,
    std::span<const uint32_t, quant::kIq3SCodebookSize> iq3s_cb) noexcept {
  switch (fmt) {
    case VellumQuantFormat::IQ2_S:
      return quant::dequant_iq2_s_row(row_src, dst, stored_cols, iq2s_cb);
    case VellumQuantFormat::IQ3_S:
      return quant::dequant_iq3_s_row(row_src, dst, stored_cols, iq3s_cb);
    case VellumQuantFormat::MXFP4:
      return dequant_mxfp4_row(row_src, dst, stored_cols);
    case VellumQuantFormat::Q8_0:
      return quant::dequant_q8_0_row(row_src, dst, stored_cols);
    case VellumQuantFormat::BF16:
      quant::dequant_bf16_row(row_src, dst, stored_cols);
      return true;
    case VellumQuantFormat::F16:
      quant::dequant_f16_row(row_src, dst, stored_cols);
      return true;
    case VellumQuantFormat::F32:
      std::memcpy(dst, row_src, stored_cols * sizeof(float));
      return true;
  }
  return false;
}

// End-to-end grouped Mix-a MoE forward:
//   For each active tile ticket (expert e, token subset):
//     1. W13: gate = W_g[e] @ x, up = W_u[e] @ x -> mid = SiTU(gate, up, beta=4, lb=25)
//     2. W2:  out = W_dn[e, :, 0..logical_inter) @ mid  (strided by stored_dn_inter=1280)
//     3. Weighted reduction across top_k=8 experts into Y_out[m, 0..hidden).
inline bool host_moe_grouped_w13_situ_w2_reduce(
    const MixAExpertLayerView& layer,
    const float* X,
    const float* topk_weights,
    const ExpertBucketPlan& plan,
    float* Y_out) noexcept {
  const int32_t M = plan.n_tokens;
  const int32_t D = layer.hidden;
  const int32_t inter = layer.logical_inter;
  const int32_t dn_cols = layer.stored_dn_inter;
  if (!layer.gu_base || !layer.dn_base || !X || !topk_weights || !Y_out) return false;
  if (D <= 0 || inter <= 0 || dn_cols < inter) return false;

  const size_t gu_row_bytes = quant_row_bytes(layer.gu_fmt, static_cast<size_t>(D));
  const size_t dn_row_bytes = quant_row_bytes(layer.dn_fmt, static_cast<size_t>(dn_cols));
  if (gu_row_bytes == 0 || dn_row_bytes == 0) return false;

  std::memset(Y_out, 0, static_cast<size_t>(M) * static_cast<size_t>(D) * sizeof(float));

  std::vector<float> w_row_d(static_cast<size_t>(D));
  std::vector<float> w_row_dn(static_cast<size_t>(dn_cols));
  std::vector<float> mid(static_cast<size_t>(plan.tile_rows) * static_cast<size_t>(inter));

  for (const ExpertTileTicket& tk : plan.tiles) {
    const int32_t e = tk.expert_id;
    const uint8_t* gu_exp =
        layer.gu_base + static_cast<size_t>(e) * layer.gu_expert_stride;
    const uint8_t* dn_exp =
        layer.dn_base + static_cast<size_t>(e) * layer.dn_expert_stride;
    const float g_sc = layer.gate_scale ? layer.gate_scale[e] : 1.0f;
    const float u_sc = layer.up_scale ? layer.up_scale[e] : 1.0f;
    const float d_sc = layer.dn_scale ? layer.dn_scale[e] : 1.0f;

    // Stage 1: W13 + fused SiTU for every token in this tile ticket.
    for (int32_t i = 0; i < inter; ++i) {
      const size_t g_idx = layer.interleaved_gu ? static_cast<size_t>(2 * i)
                                                : static_cast<size_t>(i);
      const size_t u_idx = layer.interleaved_gu ? static_cast<size_t>(2 * i + 1)
                                                : static_cast<size_t>(inter + i);
      if (!host_decode_quant_row(layer.gu_fmt, gu_exp + g_idx * gu_row_bytes,
                                 w_row_d.data(), static_cast<size_t>(D),
                                 layer.iq2s_cb, layer.iq3s_cb)) {
        return false;
      }
      // Compute gate for all tokens in tile while gate row is hot in L1.
      std::array<float, 64> g_vals{};
      const int32_t cnt = tk.count;
      if (cnt > 64) return false;
      for (int32_t t = 0; t < cnt; ++t) {
        const int32_t m = plan.bucket_token[static_cast<size_t>(tk.bucket_start + t)];
        const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(D);
        float acc = 0.0f;
        for (int32_t d = 0; d < D; ++d) acc += w_row_d[static_cast<size_t>(d)] * xm[d];
        g_vals[static_cast<size_t>(t)] = acc * g_sc;
      }

      if (!host_decode_quant_row(layer.gu_fmt, gu_exp + u_idx * gu_row_bytes,
                                 w_row_d.data(), static_cast<size_t>(D),
                                 layer.iq2s_cb, layer.iq3s_cb)) {
        return false;
      }
      for (int32_t t = 0; t < cnt; ++t) {
        const int32_t m = plan.bucket_token[static_cast<size_t>(tk.bucket_start + t)];
        const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(D);
        float acc = 0.0f;
        for (int32_t d = 0; d < D; ++d) acc += w_row_d[static_cast<size_t>(d)] * xm[d];
        const float u_val = acc * u_sc;
        mid[static_cast<size_t>(t) * static_cast<size_t>(inter) + static_cast<size_t>(i)] =
            situ_f32(g_vals[static_cast<size_t>(t)], u_val,
                     layer.situ_beta, layer.situ_linear_beta);
      }
    }

    // Stage 2: W2 (stored stride = stored_dn_inter=1280, logical dot = 0..logical_inter)
    //          + weighted accumulation into Y_out.
    for (int32_t out_d = 0; out_d < D; ++out_d) {
      if (!host_decode_quant_row(layer.dn_fmt, dn_exp + static_cast<size_t>(out_d) * dn_row_bytes,
                                 w_row_dn.data(), static_cast<size_t>(dn_cols),
                                 layer.iq2s_cb, layer.iq3s_cb)) {
        return false;
      }
      for (int32_t t = 0; t < tk.count; ++t) {
        const int32_t pos = tk.bucket_start + t;
        const int32_t m = plan.bucket_token[static_cast<size_t>(pos)];
        const int32_t slot = plan.bucket_slot[static_cast<size_t>(pos)];
        const float rw = topk_weights[slot] * d_sc;
        const float* mt = mid.data() + static_cast<size_t>(t) * static_cast<size_t>(inter);
        float acc = 0.0f;
        for (int32_t i = 0; i < inter; ++i) {
          acc += w_row_dn[static_cast<size_t>(i)] * mt[i];
        }
        Y_out[static_cast<size_t>(m) * static_cast<size_t>(D) + static_cast<size_t>(out_d)] +=
            rw * acc;
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// 4. AMD ROCm/HIP RDNA3.5 (gfx1151) Wave32 WMMA & MoE Kernels
// ---------------------------------------------------------------------------

#if defined(__HIP_PLATFORM_AMD__)

namespace hip_kernels {

using fp16_t = _Float16;
using bf16_vec16_t = short __attribute__((ext_vector_type(16)));
using fp16_vec16_t = _Float16 __attribute__((ext_vector_type(16)));
using f32_vec8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) noexcept {
  return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t dev_f32_to_bf16(float f) noexcept {
  const uint32_t bits = __float_as_uint(f);
  const uint32_t bias = 0x7fffu + ((bits >> 16u) & 1u);
  return static_cast<uint16_t>((bits + bias) >> 16u);
}

__device__ __forceinline__ float dev_f16_to_f32(uint16_t h) noexcept {
  fp16_t v;
  __builtin_memcpy(&v, &h, sizeof(v));
  return static_cast<float>(v);
}

__device__ __forceinline__ uint16_t dev_ld_u16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

// Wave32 RDNA3 / RDNA3.5 (gfx11xx) 16x16x16 BF16->FP32 WMMA primitive.
__device__ __forceinline__ f32_vec8_t wmma_bf16_16x16x16(
    bf16_vec16_t a, bf16_vec16_t b, f32_vec8_t c) noexcept {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__)
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
  (void)a;
  (void)b;
  return c;
#endif
}

// Wave32 RDNA3 / RDNA3.5 (gfx11xx) 16x16x16 FP16->FP32 WMMA primitive.
__device__ __forceinline__ f32_vec8_t wmma_f16_16x16x16(
    fp16_vec16_t a, fp16_vec16_t b, f32_vec8_t c) noexcept {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__)
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
  (void)a;
  (void)b;
  return c;
#endif
}

// 4A. Prefill BF16 Wave32 WMMA GEMM: Y[M, N] = bias[N] + X_bf16[M, K] @ W_bf16[N, K]^T
// Block = 128 threads (4 Wave32 warps arranged 2x2 over a 32x32 output tile, BK=16).
__global__ void __launch_bounds__(128) k_vellum_bf16_wmma_gemm(
    const uint16_t* __restrict__ W_bf16,
    const uint16_t* __restrict__ X_bf16,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 32;
  constexpr int32_t kBk = 16;

  __shared__ uint16_t sX[kBm][kBk + 4];
  __shared__ uint16_t sW[kBn][kBk + 4];

  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * kBn;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;
  const int32_t wn = (wave & 1) * 16;

  f32_vec8_t acc{};
  for (int32_t i = 0; i < 8; ++i) acc[i] = 0.0f;

  for (int32_t k0 = 0; k0 < K; k0 += kBk) {
    // Cooperative 128-thread load of 32x16 X tile and 32x16 W tile (4 elems/thread).
    for (int32_t idx = tid; idx < kBm * kBk; idx += 128) {
      const int32_t r = idx / kBk;
      const int32_t c = idx % kBk;
      const int32_t gm = tile_m + r;
      const int32_t gk = k0 + c;
      sX[r][c] = (gm < M && gk < K)
                     ? X_bf16[static_cast<size_t>(gm) * static_cast<size_t>(K) + gk]
                     : 0u;
    }
    for (int32_t idx = tid; idx < kBn * kBk; idx += 128) {
      const int32_t r = idx / kBk;
      const int32_t c = idx % kBk;
      const int32_t gn = tile_n + r;
      const int32_t gk = k0 + c;
      sW[r][c] = (gn < N && gk < K)
                     ? W_bf16[static_cast<size_t>(gn) * static_cast<size_t>(K) + gk]
                     : 0u;
    }
    __syncthreads();

    bf16_vec16_t frag_a{};
    bf16_vec16_t frag_b{};
    const int32_t row_in_16 = lane & 15;
    for (int32_t kk = 0; kk < 16; ++kk) {
      frag_a[kk] = static_cast<short>(sX[wm + row_in_16][kk]);
      frag_b[kk] = static_cast<short>(sW[wn + row_in_16][kk]);
    }
    acc = wmma_bf16_16x16x16(frag_a, frag_b, acc);
    __syncthreads();
  }

  // Store 16x16 Wave32 WMMA fragment (lane 0..15 holds even rows, lane 16..31 holds odd rows).
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = tile_n + wn + col;
  if (gn < N) {
    const float b_val = bias ? bias[gn] : 0.0f;
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = tile_m + wm + i * 2 + half_off;
      if (gm < M) {
        Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[i] + b_val;
      }
    }
  }
}

// 4B. Co-Issued K/V BF16 WMMA Projection (shares X tile load across Wk and Wv in LDS!).
// Grid: (ceil(Nk/32), ceil(M/32), 1) assuming Nk == Nv (both 8*128 = 1024 on Inkling-2-Mini).
__global__ void __launch_bounds__(128) k_vellum_bf16_kv_coissue_wmma(
    const uint16_t* __restrict__ Wk_bf16,
    const uint16_t* __restrict__ Wv_bf16,
    const uint16_t* __restrict__ X_bf16,
    float* __restrict__ Yk,
    float* __restrict__ Yv,
    int32_t M,
    int32_t Nkv,
    int32_t K) {
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 32;
  constexpr int32_t kBk = 16;

  __shared__ uint16_t sX[kBm][kBk + 4];
  __shared__ uint16_t sWk[kBn][kBk + 4];
  __shared__ uint16_t sWv[kBn][kBk + 4];

  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * kBn;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;
  const int32_t wn = (wave & 1) * 16;

  f32_vec8_t acc_k{};
  f32_vec8_t acc_v{};
  for (int32_t i = 0; i < 8; ++i) {
    acc_k[i] = 0.0f;
    acc_v[i] = 0.0f;
  }

  for (int32_t k0 = 0; k0 < K; k0 += kBk) {
    for (int32_t idx = tid; idx < kBm * kBk; idx += 128) {
      const int32_t r = idx / kBk;
      const int32_t c = idx % kBk;
      const int32_t gm = tile_m + r;
      const int32_t gk = k0 + c;
      sX[r][c] = (gm < M && gk < K)
                     ? X_bf16[static_cast<size_t>(gm) * static_cast<size_t>(K) + gk]
                     : 0u;
    }
    for (int32_t idx = tid; idx < kBn * kBk; idx += 128) {
      const int32_t r = idx / kBk;
      const int32_t c = idx % kBk;
      const int32_t gn = tile_n + r;
      const int32_t gk = k0 + c;
      const bool ok = (gn < Nkv && gk < K);
      const size_t w_off = static_cast<size_t>(gn) * static_cast<size_t>(K) + gk;
      sWk[r][c] = ok ? Wk_bf16[w_off] : 0u;
      sWv[r][c] = ok ? Wv_bf16[w_off] : 0u;
    }
    __syncthreads();

    bf16_vec16_t frag_x{};
    bf16_vec16_t frag_wk{};
    bf16_vec16_t frag_wv{};
    const int32_t row_in_16 = lane & 15;
    for (int32_t kk = 0; kk < 16; ++kk) {
      frag_x[kk] = static_cast<short>(sX[wm + row_in_16][kk]);
      frag_wk[kk] = static_cast<short>(sWk[wn + row_in_16][kk]);
      frag_wv[kk] = static_cast<short>(sWv[wn + row_in_16][kk]);
    }
    acc_k = wmma_bf16_16x16x16(frag_x, frag_wk, acc_k);
    acc_v = wmma_bf16_16x16x16(frag_x, frag_wv, acc_v);
    __syncthreads();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = tile_n + wn + col;
  if (gn < Nkv) {
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = tile_m + wm + i * 2 + half_off;
      if (gm < M) {
        const size_t off = static_cast<size_t>(gm) * static_cast<size_t>(Nkv) + gn;
        Yk[off] = acc_k[i];
        Yv[off] = acc_v[i];
      }
    }
  }
}

// 4C. Decode / Verify BF16 & Q8_0 Wave32 GEMV (M = 1..16, 4 output rows per 128-thread WG).
__global__ void __launch_bounds__(128) k_vellum_bf16_gemv(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ X,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (n >= N || m >= M) return;

  const uint16_t* w_row = W_bf16 + static_cast<size_t>(n) * static_cast<size_t>(K);
  const float* x_row = X + static_cast<size_t>(m) * static_cast<size_t>(K);
  float acc = 0.0f;
  for (int32_t k = lane; k < K; k += 32) {
    acc += dev_bf16_to_f32(w_row[k]) * x_row[k];
  }
  for (int32_t off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor(acc, off, 32);
  }
  if (lane == 0) {
    Y[static_cast<size_t>(m) * static_cast<size_t>(N) + n] = acc + (bias ? bias[n] : 0.0f);
  }
}

__global__ void __launch_bounds__(128) k_vellum_q8_0_gemv(
    const uint8_t* __restrict__ W_q8,
    const float* __restrict__ X,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (n >= N || m >= M) return;

  const int32_t nblk = K >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * quant::kQ8_0BlockBytes;
  const uint8_t* w_row = W_q8 + static_cast<size_t>(n) * row_bytes;
  const float* x_row = X + static_cast<size_t>(m) * static_cast<size_t>(K);

  float acc = 0.0f;
  for (int32_t b = 0; b < nblk; ++b) {
    const uint8_t* blk = w_row + static_cast<size_t>(b) * quant::kQ8_0BlockBytes;
    const float d = dev_f16_to_f32(dev_ld_u16(blk));
    const int8_t q = static_cast<int8_t>(blk[2 + lane]);
    acc += d * static_cast<float>(q) * x_row[b * 32 + lane];
  }
  for (int32_t off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor(acc, off, 32);
  }
  if (lane == 0) {
    Y[static_cast<size_t>(m) * static_cast<size_t>(N) + n] = acc + (bias ? bias[n] : 0.0f);
  }
}

// 4D. Top-8 Sigmoid + Bias Router Kernel (128 threads / 4 waves per token).
__global__ void __launch_bounds__(128) k_vellum_router_top8_sigmoid_bias(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t M,
    float route_scale) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M) return;
  const int32_t e = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = e >> 5;
  const int32_t lane = e & 31;

  __shared__ float s_prob[128];
  __shared__ float s_wmax[4];
  __shared__ int32_t s_wid[4];
  __shared__ int32_t s_chosen[8];

  const float lg = logits[static_cast<size_t>(m) * 128u + static_cast<size_t>(e)];
  float p = 1.0f / (1.0f + __expf(-lg));
  if (!(p == p)) p = 0.0f;
  s_prob[e] = p;
  float my_sc = p + (bias ? bias[e] : 0.0f);
  if (!(my_sc == my_sc)) my_sc = -1e29f;
  __syncthreads();

  for (int32_t k = 0; k < 8; ++k) {
    float bv = my_sc;
    int32_t bi = e;
    for (int32_t off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 32);
      const int32_t oi = __shfl_xor(bi, off, 32);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      s_wmax[wave] = bv;
      s_wid[wave] = bi;
    }
    __syncthreads();
    if (e == 0) {
      float gv = s_wmax[0];
      int32_t gi = s_wid[0];
      for (int32_t w = 1; w < 4; ++w) {
        if (s_wmax[w] > gv || (s_wmax[w] == gv && s_wid[w] < gi)) {
          gv = s_wmax[w];
          gi = s_wid[w];
        }
      }
      s_chosen[k] = gi;
    }
    __syncthreads();
    if (e == s_chosen[k]) my_sc = -1e30f;
  }

  if (e == 0) {
    float sum = 0.0f;
    for (int32_t k = 0; k < 8; ++k) sum += s_prob[s_chosen[k]];
    const float inv = (sum > 0.0f) ? (route_scale / sum) : 0.0f;
    for (int32_t k = 0; k < 8; ++k) {
      const int32_t cid = s_chosen[k];
      topk_ids[static_cast<size_t>(m) * 8u + k] = cid;
      topk_weights[static_cast<size_t>(m) * 8u + k] = s_prob[cid] * inv;
    }
  }
}

// 4E. Device-side IQ2_S / IQ3_S / MXFP4 8-weight decoders (codebooks passed by pointer).
__device__ __forceinline__ void dev_decode_iq2s_8(
    const uint8_t* __restrict__ row,
    int32_t col,
    const uint64_t* __restrict__ iq2s_cb,
    float* out8) noexcept {
  const int32_t blk_idx = col >> 8;
  const int32_t in_blk = col & 255;
  const int32_t ib = in_blk >> 5;
  const int32_t l = (in_blk >> 3) & 3;
  const uint8_t* blk = row + static_cast<size_t>(blk_idx) * quant::kIq2SBlockBytes;
  const float d = dev_f16_to_f32(dev_ld_u16(blk));
  const uint8_t sc = blk[74 + ib];
  const float db = d * (0.5f + static_cast<float>((l < 2) ? (sc & 0x0fu) : (sc >> 4u))) * 0.25f;
  const uint32_t qh = blk[66 + ib];
  const uint32_t idx =
      static_cast<uint32_t>(blk[2 + ib * 4 + l]) | ((qh << (8 - 2 * l)) & 0x300u);
  const uint64_t g = iq2s_cb[idx];
  const uint32_t sg = blk[34 + ib * 4 + l];
  for (int32_t j = 0; j < 8; ++j) {
    const float mag = static_cast<float>((g >> (8 * j)) & 0xffu);
    out8[j] = (((sg & (1u << j)) != 0u) ? -db : db) * mag;
  }
}

__device__ __forceinline__ void dev_decode_iq3s_8(
    const uint8_t* __restrict__ row,
    int32_t col,
    const uint32_t* __restrict__ iq3s_cb,
    float* out8) noexcept {
  const int32_t blk_idx = col >> 8;
  const int32_t in_blk = col & 255;
  const int32_t ib = in_blk >> 5;
  const int32_t l = (in_blk >> 3) & 3;
  const uint8_t* blk = row + static_cast<size_t>(blk_idx) * quant::kIq3SBlockBytes;
  const float d = dev_f16_to_f32(dev_ld_u16(blk));
  const uint8_t sb = blk[106 + (ib >> 1)];
  const uint32_t nib = (ib & 1) ? static_cast<uint32_t>(sb >> 4u)
                                : static_cast<uint32_t>(sb & 0x0fu);
  const float db = d * static_cast<float>(1u + 2u * nib);
  const uint32_t qh = blk[66 + ib];
  const uint32_t idx1 =
      static_cast<uint32_t>(blk[2 + ib * 8 + 2 * l]) | ((qh << (8 - 2 * l)) & 0x100u);
  const uint32_t idx2 =
      static_cast<uint32_t>(blk[2 + ib * 8 + 2 * l + 1]) | ((qh << (7 - 2 * l)) & 0x100u);
  const uint32_t g1 = iq3s_cb[idx1];
  const uint32_t g2 = iq3s_cb[idx2];
  const uint32_t sg = blk[74 + ib * 4 + l];
  for (int32_t j = 0; j < 4; ++j) {
    const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xffu);
    const float m2 = static_cast<float>((g2 >> (8 * j)) & 0xffu);
    out8[j] = (((sg & (1u << j)) != 0u) ? -db : db) * m1;
    out8[j + 4] = (((sg & (1u << (j + 4))) != 0u) ? -db : db) * m2;
  }
}

__device__ __forceinline__ void dev_decode_mxfp4_8(
    const uint8_t* __restrict__ row,
    int32_t col,
    float* out8) noexcept {
  const int32_t blk_idx = col >> 5;
  const int32_t in_blk = col & 31;
  const uint8_t* blk = row + static_cast<size_t>(blk_idx) * kMxfp4BlockBytes;
  const float sc = mxfp4_e8m0_half_scale(blk[0]);
  const uint8_t* qs = blk + 1;
  static constexpr int8_t kLut[16] = {
      0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  for (int32_t j = 0; j < 8; ++j) {
    const int32_t idx = in_blk + j;
    const uint8_t nib = (idx < 16) ? (qs[idx] & 0x0fu) : (qs[idx - 16] >> 4u);
    out8[j] = sc * static_cast<float>(kLut[nib]);
  }
}

// 4F. Grouped Mix-a W13(SiTU) Kernel (IQ2_S / IQ3_S / MXFP4).
// Grid: (ceil(logical_inter / 4), num_tickets, 1), Block: 128 (4 Wave32 warps).
__global__ void __launch_bounds__(128) k_vellum_moe_grouped_w13_situ(
    const uint8_t* __restrict__ gu_base,
    size_t gu_expert_stride,
    uint32_t gu_fmt,
    const float* __restrict__ X,
    const ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_token,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    const uint32_t* __restrict__ iq3s_cb,
    float* __restrict__ mid_out,  // [M * top_k, logical_inter]
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb,
    bool interleaved_gu = true) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t row_i = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (row_i >= logical_inter) return;

  const ExpertTileTicket tk = tickets[blockIdx.y];
  const size_t row_bytes = quant_row_bytes(
      static_cast<VellumQuantFormat>(gu_fmt), static_cast<size_t>(D));
  const uint8_t* exp_ptr = gu_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const size_t g_idx = interleaved_gu ? static_cast<size_t>(2 * row_i)
                                      : static_cast<size_t>(row_i);
  const size_t u_idx = interleaved_gu ? static_cast<size_t>(2 * row_i + 1)
                                      : static_cast<size_t>(logical_inter + row_i);
  const uint8_t* g_row = exp_ptr + g_idx * row_bytes;
  const uint8_t* u_row = exp_ptr + u_idx * row_bytes;

  for (int32_t t = 0; t < tk.count; ++t) {
    const int32_t bpos = tk.bucket_start + t;
    const int32_t m = bucket_token[bpos];
    const int32_t slot = bucket_slot[bpos];
    const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(D);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int32_t col = lane * 8; col < D; col += 256) {
      float wg[8];
      float wu[8];
      if (gu_fmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
        dev_decode_iq2s_8(g_row, col, iq2s_cb, wg);
        dev_decode_iq2s_8(u_row, col, iq2s_cb, wu);
      } else if (gu_fmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
        dev_decode_iq3s_8(g_row, col, iq3s_cb, wg);
        dev_decode_iq3s_8(u_row, col, iq3s_cb, wu);
      } else {
        dev_decode_mxfp4_8(g_row, col, wg);
        dev_decode_mxfp4_8(u_row, col, wu);
      }
      for (int32_t j = 0; j < 8; ++j) {
        const float xv = xm[col + j];
        g_acc += wg[j] * xv;
        u_acc += wu[j] * xv;
      }
    }
    for (int32_t off = 16; off > 0; off >>= 1) {
      g_acc += __shfl_xor(g_acc, off, 32);
      u_acc += __shfl_xor(u_acc, off, 32);
    }
    if (lane == 0) {
      mid_out[static_cast<size_t>(slot) * static_cast<size_t>(logical_inter) + row_i] =
          situ_f32(g_acc, u_acc, situ_beta, situ_lb);
    }
  }
}

// 4G. Grouped Mix-a W2 Kernel (strided by stored_dn_inter=1280, dots logical_inter=1152).
__global__ void __launch_bounds__(128) k_vellum_moe_grouped_w2(
    const uint8_t* __restrict__ dn_base,
    size_t dn_expert_stride,
    uint32_t dn_fmt,
    const float* __restrict__ mid_in,  // [M * top_k, logical_inter]
    const ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    const uint32_t* __restrict__ iq3s_cb,
    float* __restrict__ slot_out,      // [M * top_k, D]
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t out_d = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (out_d >= D) return;

  const ExpertTileTicket tk = tickets[blockIdx.y];
  const size_t row_bytes = quant_row_bytes(
      static_cast<VellumQuantFormat>(dn_fmt), static_cast<size_t>(stored_dn_inter));
  const uint8_t* dn_row =
      dn_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride +
      static_cast<size_t>(out_d) * row_bytes;

  for (int32_t t = 0; t < tk.count; ++t) {
    const int32_t slot = bucket_slot[tk.bucket_start + t];
    const float* ms = mid_in + static_cast<size_t>(slot) * static_cast<size_t>(logical_inter);
    float acc = 0.0f;
    for (int32_t col = lane * 8; col < logical_inter; col += 256) {
      float wd[8];
      if (dn_fmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
        dev_decode_iq2s_8(dn_row, col, iq2s_cb, wd);
      } else if (dn_fmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
        dev_decode_iq3s_8(dn_row, col, iq3s_cb, wd);
      } else {
        dev_decode_mxfp4_8(dn_row, col, wd);
      }
      for (int32_t j = 0; j < 8 && (col + j) < logical_inter; ++j) {
        acc += wd[j] * ms[col + j];
      }
    }
    for (int32_t off = 16; off > 0; off >>= 1) {
      acc += __shfl_xor(acc, off, 32);
    }
    if (lane == 0) {
      slot_out[static_cast<size_t>(slot) * static_cast<size_t>(D) + out_d] = acc;
    }
  }
}

// 4H. Weighted Top-K Expert Output Reduction: Y[m, d] = sum_{k=0..top_k-1} w[m, k] * slot_out[m*K+k, d].
__global__ void __launch_bounds__(256) k_vellum_moe_weighted_reduce(
    const float* __restrict__ slot_out,
    const float* __restrict__ topk_weights,
    float* __restrict__ Y,
    int32_t M,
    int32_t D,
    int32_t top_k) {
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (d >= D || m >= M) return;

  float acc = 0.0f;
  for (int32_t k = 0; k < top_k; ++k) {
    const int32_t slot = m * top_k + k;
    acc += topk_weights[slot] * slot_out[static_cast<size_t>(slot) * static_cast<size_t>(D) + d];
  }
  Y[static_cast<size_t>(m) * static_cast<size_t>(D) + d] = acc;
}

}  // namespace hip_kernels
#endif  // defined(__HIP_PLATFORM_AMD__)

}  // namespace kps::keel::hip_gemm_moe
