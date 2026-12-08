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
#include <type_traits>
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
static_assert(std::is_trivially_copyable_v<ExpertTileTicket>);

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

namespace hip_kernels {
// Shared by host Catalyst-AQL kernarg packing and device HIP kernels.
struct FusedGemvSlabs6 {
  const uint16_t* w[6];
  float* y[6];
  int32_t n[6];
  int32_t off[7];  // prefix sum of n[0..5]
};
static_assert(std::is_trivially_copyable_v<FusedGemvSlabs6>);
}  // namespace hip_kernels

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
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
  }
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

// Helper: load 16 consecutive BF16 values from 16-byte-aligned LDS into a WMMA fragment (2x ds_read_b128).
__device__ __forceinline__ bf16_vec16_t ld_bf16_frag16(const uint16_t* aligned_lds) noexcept {
  bf16_vec16_t frag{};
  const uint4* p4 = reinterpret_cast<const uint4*>(aligned_lds);
  const uint4 lo = p4[0];
  const uint4 hi = p4[1];
  __builtin_memcpy(&frag, &lo, 16);
  __builtin_memcpy(reinterpret_cast<char*>(&frag) + 16, &hi, 16);
  return frag;
}

// 4A-fast. Prefill 64x64x32 BF16 Wave32 WMMA GEMM with uint4 16-byte coalesced global->LDS
// AND ds_read_b128 LDS->register fragment loads (halves barriers, 8x fewer LDS loads!).
// Block = 128 threads (4 Wave32 warps, each computing a 32x32 = 2x2 WMMA output tile).
// Requires (K & 7) == 0.
__global__ void __launch_bounds__(128) k_vellum_bf16_wmma_gemm_64x64(
    const uint16_t* __restrict__ W_bf16,
    const uint16_t* __restrict__ X_bf16,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  constexpr int32_t kBm = 64;
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 32;

  __shared__ alignas(16) uint16_t sX[kBm][kBk + 8];
  __shared__ alignas(16) uint16_t sW[kBn][kBk + 8];

  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * kBn;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;

  f32_vec8_t acc[2][2]{};
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  // 128 threads load 64x32 uint16_t (256 x uint4): 2 coalesced 16-byte loads/thread!
  const int32_t ld_r0 = tid >> 2;        // 0..31
  const int32_t ld_c = (tid & 3) << 3;   // 0, 8, 16, 24
  const int32_t row_in_16 = lane & 15;

  for (int32_t k0 = 0; k0 < K; k0 += kBk) {
    const int32_t gk = k0 + ld_c;
    const bool k_ok = (gk + 8 <= K);
#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t lr = ld_r0 + p * 32;
      const int32_t gm_ld = tile_m + lr;
      const int32_t gn_ld = tile_n + lr;
      if (gm_ld < M && k_ok) {
        *reinterpret_cast<uint4*>(&sX[lr][ld_c]) = *reinterpret_cast<const uint4*>(
            X_bf16 + static_cast<size_t>(gm_ld) * static_cast<size_t>(K) + gk);
      } else {
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          sX[lr][ld_c + j] = (gm_ld < M && (gk + j) < K)
                                 ? X_bf16[static_cast<size_t>(gm_ld) * static_cast<size_t>(K) + gk + j]
                                 : 0u;
        }
      }
      if (gn_ld < N && k_ok) {
        *reinterpret_cast<uint4*>(&sW[lr][ld_c]) = *reinterpret_cast<const uint4*>(
            W_bf16 + static_cast<size_t>(gn_ld) * static_cast<size_t>(K) + gk);
      } else {
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          sW[lr][ld_c + j] = (gn_ld < N && (gk + j) < K)
                                 ? W_bf16[static_cast<size_t>(gn_ld) * static_cast<size_t>(K) + gk + j]
                                 : 0u;
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const bf16_vec16_t fa0 = ld_bf16_frag16(&sX[wm + row_in_16][ks]);
      const bf16_vec16_t fa1 = ld_bf16_frag16(&sX[wm + 16 + row_in_16][ks]);
      const bf16_vec16_t fb0 = ld_bf16_frag16(&sW[wn + row_in_16][ks]);
      const bf16_vec16_t fb1 = ld_bf16_frag16(&sW[wn + 16 + row_in_16][ks]);
      acc[0][0] = wmma_bf16_16x16x16(fa0, fb0, acc[0][0]);
      acc[0][1] = wmma_bf16_16x16x16(fa0, fb1, acc[0][1]);
      acc[1][0] = wmma_bf16_16x16x16(fa1, fb0, acc[1][0]);
      acc[1][1] = wmma_bf16_16x16x16(fa1, fb1, acc[1][1]);
    }
    __syncthreads();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < N) {
      const float b_val = bias ? bias[gn] : 0.0f;
#pragma unroll
      for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = tile_m + wm + im * 16 + i * 2 + half_off;
          if (gm < M) {
            Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in][i] + b_val;
          }
        }
      }
    }
  }
}

// 4A3. High-Throughput 128x128 Wave32 BF16 WMMA Prefill GEMM (256 threads = 8 waves, BK=32).
// Each of 8 waves (2 along M x 4 along N) computes a 64x32 sub-tile (4x2 WMMA 16x16x16),
// halving both X and W global reads vs 64x64 with 20 KB LDS!
// Grid: (ceil(N/128), ceil(M/128), 1), Block: 256. Requires (K & 7) == 0.
__global__ void __launch_bounds__(256) k_vellum_bf16_wmma_gemm_128x128(
    const uint16_t* __restrict__ W_bf16,
    const uint16_t* __restrict__ X_bf16,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  constexpr int32_t kBm = 128;
  constexpr int32_t kBn = 128;
  constexpr int32_t kBk = 32;

  __shared__ alignas(16) uint16_t sX[kBm][kBk + 8];
  __shared__ alignas(16) uint16_t sW[kBn][kBk + 8];

  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * kBn;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 64;   // 0 or 64 (4x16 along M)
  const int32_t wn = (wave & 3) * 32;    // 0, 32, 64, 96 (2x16 along N)

  f32_vec8_t acc[4][2]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  // 256 threads load 128x32 uint16_t (512 x uint4): 2 coalesced uint4 loads/thread!
  // Software-pipelined prefetch overlaps next K-slice global loads with the 16 WMMAs!
  const int32_t ld_r0 = tid >> 2;        // 0..63
  const int32_t ld_c = (tid & 3) << 3;   // 0, 8, 16, 24
  const int32_t row_in_16 = lane & 15;
  const int32_t gm0 = tile_m + ld_r0;
  const int32_t gm1 = tile_m + ld_r0 + 64;
  const int32_t gn0 = tile_n + ld_r0;
  const int32_t gn1 = tile_n + ld_r0 + 64;
  const uint16_t* x_r0 = (gm0 < M) ? (X_bf16 + static_cast<size_t>(gm0) * static_cast<size_t>(K) + ld_c) : nullptr;
  const uint16_t* x_r1 = (gm1 < M) ? (X_bf16 + static_cast<size_t>(gm1) * static_cast<size_t>(K) + ld_c) : nullptr;
  const uint16_t* w_r0 = (gn0 < N) ? (W_bf16 + static_cast<size_t>(gn0) * static_cast<size_t>(K) + ld_c) : nullptr;
  const uint16_t* w_r1 = (gn1 < N) ? (W_bf16 + static_cast<size_t>(gn1) * static_cast<size_t>(K) + ld_c) : nullptr;

  auto prefetch_tile = [&](int32_t k_base, uint4& px0, uint4& px1, uint4& pw0, uint4& pw1) __attribute__((always_inline)) {
    const bool k_ok = (k_base + ld_c + 8 <= K);
    px0 = (x_r0 && k_ok) ? *reinterpret_cast<const uint4*>(x_r0 + k_base) : make_uint4(0u, 0u, 0u, 0u);
    px1 = (x_r1 && k_ok) ? *reinterpret_cast<const uint4*>(x_r1 + k_base) : make_uint4(0u, 0u, 0u, 0u);
    pw0 = (w_r0 && k_ok) ? *reinterpret_cast<const uint4*>(w_r0 + k_base) : make_uint4(0u, 0u, 0u, 0u);
    pw1 = (w_r1 && k_ok) ? *reinterpret_cast<const uint4*>(w_r1 + k_base) : make_uint4(0u, 0u, 0u, 0u);
  };

  uint4 px0{}, px1{}, pw0{}, pw1{};
  if (0 < K) prefetch_tile(0, px0, px1, pw0, pw1);

  for (int32_t k0 = 0; k0 < K; k0 += kBk) {
    *reinterpret_cast<uint4*>(&sX[ld_r0][ld_c]) = px0;
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 64][ld_c]) = px1;
    *reinterpret_cast<uint4*>(&sW[ld_r0][ld_c]) = pw0;
    *reinterpret_cast<uint4*>(&sW[ld_r0 + 64][ld_c]) = pw1;
    __syncthreads();

    if (k0 + kBk < K) prefetch_tile(k0 + kBk, px0, px1, pw0, pw1);

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const bf16_vec16_t fb0 = ld_bf16_frag16(&sW[wn + row_in_16][ks]);
      const bf16_vec16_t fb1 = ld_bf16_frag16(&sW[wn + 16 + row_in_16][ks]);
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        const bf16_vec16_t fa = ld_bf16_frag16(&sX[wm + im * 16 + row_in_16][ks]);
        acc[im][0] = wmma_bf16_16x16x16(fa, fb0, acc[im][0]);
        acc[im][1] = wmma_bf16_16x16x16(fa, fb1, acc[im][1]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < N) {
      const float b_val = bias ? bias[gn] : 0.0f;
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = tile_m + wm + im * 16 + i * 2 + half_off;
          if (gm < M) {
            Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in][i] + b_val;
          }
        }
      }
    }
  }
}

// 4A4. Fused Multi-Slab 128x128 Wave32 BF16 WMMA Prefill GEMM with L2-Resident 2D Super-Tiling.
// Runs up to 6 projections sharing one X_bf16 (e.g., Q + Gate + Rel + Sink + K + V) in ONE AQL
// launch! Uses kGroupN=28 (~16.1 MB of W <= 32 MB L2/MALL) with n_tile varying fastest per m_tile:
// every W tile stays 100% resident in L2 (read 1.0x!) while each m_tile of X is reused 28x in L2!
// Grid: (n_m_tiles * min(28, total_n_tiles), ceil(total_n_tiles / 28), 1), Block: 256.
// slabs.off[s] = cumulative 128-col N-tile count; slabs.n[s] = slab output columns.
__global__ void __launch_bounds__(256) k_vellum_bf16_wmma_gemm_128x128_fused6(
    FusedGemvSlabs6 slabs,
    const uint16_t* __restrict__ X_bf16,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  constexpr int32_t kBm = 128;
  constexpr int32_t kBn = 128;
  constexpr int32_t kBk = 32;
  constexpr int32_t kGroupN = 28;

  const int32_t n_m_tiles = (M + kBm - 1) / kBm;
  const int32_t total_n_tiles = slabs.off[n_slabs];
  const int32_t gn_start = static_cast<int32_t>(blockIdx.y) * kGroupN;
  const int32_t gn_rem = total_n_tiles - gn_start;
  const int32_t gn_len = (gn_rem < kGroupN) ? gn_rem : kGroupN;
  const int32_t lin = static_cast<int32_t>(blockIdx.x);
  if (gn_len <= 0 || lin >= n_m_tiles * gn_len) return;

  // n_tile varies fastest inside each m_tile so each 576 KB X-tile is reused gn_len times in L2,
  // while the gn_len <= 28 W-tiles (~16.1 MB) stay 100% resident in the 32 MB L2 across all M!
  const int32_t m_tile = lin / gn_len;
  const int32_t g_n_tile = gn_start + (lin - m_tile * gn_len);

  int32_t si = 0;
#pragma unroll
  for (int32_t s = 0; s < 6; ++s) {
    if (s < n_slabs && g_n_tile >= slabs.off[s]) si = s;
  }
  const uint16_t* __restrict__ W_bf16 = slabs.w[si];
  float* __restrict__ Y = slabs.y[si];
  const int32_t N = slabs.n[si];
  const int32_t tile_n = (g_n_tile - slabs.off[si]) * kBn;
  const int32_t tile_m = m_tile * kBm;

  __shared__ alignas(16) uint16_t sX[kBm][kBk + 8];
  __shared__ alignas(16) uint16_t sW[kBn][kBk + 8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 64;   // 0 or 64 (4x16 along M)
  const int32_t wn = (wave & 3) * 32;    // 0, 32, 64, 96 (2x16 along N)

  f32_vec8_t acc[4][2]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t ld_r0 = tid >> 2;        // 0..63
  const int32_t ld_c = (tid & 3) << 3;   // 0, 8, 16, 24
  const int32_t row_in_16 = lane & 15;
  const int32_t gm0 = tile_m + ld_r0;
  const int32_t gm1 = tile_m + ld_r0 + 64;
  const int32_t gn0 = tile_n + ld_r0;
  const int32_t gn1 = tile_n + ld_r0 + 64;
  const uint16_t* x_r0 = (gm0 < M) ? (X_bf16 + static_cast<size_t>(gm0) * static_cast<size_t>(K) + ld_c) : nullptr;
  const uint16_t* x_r1 = (gm1 < M) ? (X_bf16 + static_cast<size_t>(gm1) * static_cast<size_t>(K) + ld_c) : nullptr;
  const uint16_t* w_r0 = (gn0 < N) ? (W_bf16 + static_cast<size_t>(gn0) * static_cast<size_t>(K) + ld_c) : nullptr;
  const uint16_t* w_r1 = (gn1 < N) ? (W_bf16 + static_cast<size_t>(gn1) * static_cast<size_t>(K) + ld_c) : nullptr;

  auto prefetch_tile = [&](int32_t k_base, uint4& px0, uint4& px1, uint4& pw0, uint4& pw1) __attribute__((always_inline)) {
    const bool k_ok = (k_base + ld_c + 8 <= K);
    px0 = (x_r0 && k_ok) ? *reinterpret_cast<const uint4*>(x_r0 + k_base) : make_uint4(0u, 0u, 0u, 0u);
    px1 = (x_r1 && k_ok) ? *reinterpret_cast<const uint4*>(x_r1 + k_base) : make_uint4(0u, 0u, 0u, 0u);
    pw0 = (w_r0 && k_ok) ? *reinterpret_cast<const uint4*>(w_r0 + k_base) : make_uint4(0u, 0u, 0u, 0u);
    pw1 = (w_r1 && k_ok) ? *reinterpret_cast<const uint4*>(w_r1 + k_base) : make_uint4(0u, 0u, 0u, 0u);
  };

  uint4 px0{}, px1{}, pw0{}, pw1{};
  if (0 < K) prefetch_tile(0, px0, px1, pw0, pw1);

  for (int32_t k0 = 0; k0 < K; k0 += kBk) {
    *reinterpret_cast<uint4*>(&sX[ld_r0][ld_c]) = px0;
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 64][ld_c]) = px1;
    *reinterpret_cast<uint4*>(&sW[ld_r0][ld_c]) = pw0;
    *reinterpret_cast<uint4*>(&sW[ld_r0 + 64][ld_c]) = pw1;
    __syncthreads();

    if (k0 + kBk < K) prefetch_tile(k0 + kBk, px0, px1, pw0, pw1);

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const bf16_vec16_t fb0 = ld_bf16_frag16(&sW[wn + row_in_16][ks]);
      const bf16_vec16_t fb1 = ld_bf16_frag16(&sW[wn + 16 + row_in_16][ks]);
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        const bf16_vec16_t fa = ld_bf16_frag16(&sX[wm + im * 16 + row_in_16][ks]);
        acc[im][0] = wmma_bf16_16x16x16(fa, fb0, acc[im][0]);
        acc[im][1] = wmma_bf16_16x16x16(fa, fb1, acc[im][1]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < N) {
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = tile_m + wm + im * 16 + i * 2 + half_off;
          if (gm < M) {
            Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in][i];
          }
        }
      }
    }
  }
}

// 4A5. Low-M (M=16..127) Fused Multi-Slab 32x128 Wave32 BF16 WMMA GEMM (256 threads = 8 warps, 12.5 KB LDS).
// Eliminates the M=16..31 C6/C8 verify cliff! All 8 warps map 1x8 along N (each computes 32x16 = 2 WMMAs)
// so 100% of warps stay busy at M=16..32 while reading W once and sharing X across up to 6 slabs!
// Grid: (total_n_tiles, ceil(M / 32), 1), Block: 256. Requires (K & 7) == 0.
__global__ void __launch_bounds__(256) k_vellum_bf16_wmma_gemm_32x128_fused6(
    FusedGemvSlabs6 slabs,
    const uint16_t* __restrict__ X_bf16,
    const float* __restrict__ single_bias,  // optional bias when n_slabs == 1 (e.g., router)
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 128;
  constexpr int32_t kBk = 32;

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

  __shared__ alignas(16) uint16_t sX[kBm][kBk + 8];   //  2,560 B
  __shared__ alignas(16) uint16_t sW[kBn][kBk + 8];   // 10,240 B (total 12.5 KB -> high occupancy!)

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wn = wave * 16;          // 0, 16, 32, ..., 112 (all 8 warps along N!)
  const int32_t row_in_16 = lane & 15;

  f32_vec8_t acc0{};
  f32_vec8_t acc1{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }

  const int32_t ld_r0 = tid >> 2;        // 0..63
  const int32_t ld_c = (tid & 3) << 3;   // 0, 8, 16, 24
  const int32_t gm_x = tile_m + ld_r0;
  const int32_t gn0 = tile_n + ld_r0;
  const int32_t gn1 = tile_n + ld_r0 + 64;
  const uint16_t* x_ptr = (tid < 128 && gm_x < M) ? (X_bf16 + static_cast<size_t>(gm_x) * static_cast<size_t>(K) + ld_c) : nullptr;
  const uint16_t* w_r0 = (gn0 < N) ? (W_bf16 + static_cast<size_t>(gn0) * static_cast<size_t>(K) + ld_c) : nullptr;
  const uint16_t* w_r1 = (gn1 < N) ? (W_bf16 + static_cast<size_t>(gn1) * static_cast<size_t>(K) + ld_c) : nullptr;

  auto prefetch_tile = [&](int32_t k_base, uint4& px, uint4& pw0, uint4& pw1) __attribute__((always_inline)) {
    const bool k_ok = (k_base + ld_c + 8 <= K);
    px = (x_ptr && k_ok) ? *reinterpret_cast<const uint4*>(x_ptr + k_base) : make_uint4(0u, 0u, 0u, 0u);
    pw0 = (w_r0 && k_ok) ? *reinterpret_cast<const uint4*>(w_r0 + k_base) : make_uint4(0u, 0u, 0u, 0u);
    pw1 = (w_r1 && k_ok) ? *reinterpret_cast<const uint4*>(w_r1 + k_base) : make_uint4(0u, 0u, 0u, 0u);
  };

  uint4 px{}, pw0{}, pw1{};
  if (0 < K) prefetch_tile(0, px, pw0, pw1);

  for (int32_t k0 = 0; k0 < K; k0 += kBk) {
    if (tid < 128) *reinterpret_cast<uint4*>(&sX[ld_r0][ld_c]) = px;
    *reinterpret_cast<uint4*>(&sW[ld_r0][ld_c]) = pw0;
    *reinterpret_cast<uint4*>(&sW[ld_r0 + 64][ld_c]) = pw1;
    __syncthreads();

    if (k0 + kBk < K) prefetch_tile(k0 + kBk, px, pw0, pw1);

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const bf16_vec16_t fb = ld_bf16_frag16(&sW[wn + row_in_16][ks]);
      const bf16_vec16_t fa0 = ld_bf16_frag16(&sX[row_in_16][ks]);
      const bf16_vec16_t fa1 = ld_bf16_frag16(&sX[16 + row_in_16][ks]);
      acc0 = wmma_bf16_16x16x16(fa0, fb, acc0);
      acc1 = wmma_bf16_16x16x16(fa1, fb, acc1);
    }
    __syncthreads();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = tile_n + wn + col;
  if (gn < N) {
    const float b_val = (n_slabs == 1 && single_bias) ? single_bias[gn] : 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm0 = tile_m + i * 2 + half_off;
      const int32_t gm1 = gm0 + 16;
      if (gm0 < M) Y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn] = acc0[i] + b_val;
      if (gm1 < M) Y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn] = acc1[i] + b_val;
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

// 4C-fast. Vectorized uint4 (8 BF16s/load) Multi-Row Wave32 GEMV (loads W_bf16 ONCE across M_ROWS!).
// Grid: (ceil(N / 4), 1, 1), Block: 128 (4 Wave32 warps). Requires (K & 7) == 0.
template <int32_t kMaxM>
__global__ void __launch_bounds__(128) k_vellum_bf16_gemv_vec8_multirow(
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
  if (n >= N) return;

  const uint4* w_v4 = reinterpret_cast<const uint4*>(
      W_bf16 + static_cast<size_t>(n) * static_cast<size_t>(K));
  const int32_t k8_total = K >> 3;

  float acc[kMaxM];
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

  for (int32_t k8 = lane; k8 < k8_total; k8 += 32) {
    const uint4 wq = w_v4[k8];
    const float w0 = dev_bf16_to_f32(static_cast<uint16_t>(wq.x & 0xffffu));
    const float w1 = dev_bf16_to_f32(static_cast<uint16_t>(wq.x >> 16u));
    const float w2 = dev_bf16_to_f32(static_cast<uint16_t>(wq.y & 0xffffu));
    const float w3 = dev_bf16_to_f32(static_cast<uint16_t>(wq.y >> 16u));
    const float w4 = dev_bf16_to_f32(static_cast<uint16_t>(wq.z & 0xffffu));
    const float w5 = dev_bf16_to_f32(static_cast<uint16_t>(wq.z >> 16u));
    const float w6 = dev_bf16_to_f32(static_cast<uint16_t>(wq.w & 0xffffu));
    const float w7 = dev_bf16_to_f32(static_cast<uint16_t>(wq.w >> 16u));
    const int32_t col = k8 << 3;
    if constexpr (kMaxM == 1) {
      const float4 x0 = *reinterpret_cast<const float4*>(X + col);
      const float4 x1 = *reinterpret_cast<const float4*>(X + col + 4);
      acc[0] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc[0]))));
      acc[0] = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[0]))));
    } else {
#pragma unroll
      for (int32_t m = 0; m < kMaxM; ++m) {
        if (m < M) {
          const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K) + col;
          const float4 x0 = *reinterpret_cast<const float4*>(xm);
          const float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
          acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc[m]))));
          acc[m] = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[m]))));
        }
      }
    }
  }

  const float b_val = bias ? bias[n] : 0.0f;
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
      if (lane == 0) {
        Y[static_cast<size_t>(m) * static_cast<size_t>(N) + n] = v + b_val;
      }
    }
  }
}

// 4C-fused6. Fused multi-slab BF16 GEMV for up to 6 projections sharing one X_in (Q, Gate, Rel, Sink, K, V).
// Eliminates 5 launches/visit + tail-effect on small slabs (Rel/Sink) while keeping 100% CU saturation!
template <int32_t kMaxM>
__global__ void __launch_bounds__(128) k_vellum_bf16_gemv_fused6(
    FusedGemvSlabs6 slabs,
    const float* __restrict__ X,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t g_row = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (g_row >= slabs.off[n_slabs]) return;

  int32_t si = 0;
#pragma unroll
  for (int32_t s = 0; s < 6; ++s) {
    if (s < n_slabs && g_row >= slabs.off[s]) si = s;
  }
  const int32_t local_n = g_row - slabs.off[si];
  const int32_t slab_n = slabs.n[si];
  const uint4* w_v4 = reinterpret_cast<const uint4*>(
      slabs.w[si] + static_cast<size_t>(local_n) * static_cast<size_t>(K));
  float* y_dst = slabs.y[si];
  const int32_t k8_total = K >> 3;

  float acc[kMaxM];
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

  for (int32_t k8 = lane; k8 < k8_total; k8 += 32) {
    const uint4 wq = w_v4[k8];
    const float w0 = dev_bf16_to_f32(static_cast<uint16_t>(wq.x & 0xffffu));
    const float w1 = dev_bf16_to_f32(static_cast<uint16_t>(wq.x >> 16u));
    const float w2 = dev_bf16_to_f32(static_cast<uint16_t>(wq.y & 0xffffu));
    const float w3 = dev_bf16_to_f32(static_cast<uint16_t>(wq.y >> 16u));
    const float w4 = dev_bf16_to_f32(static_cast<uint16_t>(wq.z & 0xffffu));
    const float w5 = dev_bf16_to_f32(static_cast<uint16_t>(wq.z >> 16u));
    const float w6 = dev_bf16_to_f32(static_cast<uint16_t>(wq.w & 0xffffu));
    const float w7 = dev_bf16_to_f32(static_cast<uint16_t>(wq.w >> 16u));
    const int32_t col = k8 << 3;
    if constexpr (kMaxM == 1) {
      const float4 x0 = *reinterpret_cast<const float4*>(X + col);
      const float4 x1 = *reinterpret_cast<const float4*>(X + col + 4);
      acc[0] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc[0]))));
      acc[0] = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[0]))));
    } else {
#pragma unroll
      for (int32_t m = 0; m < kMaxM; ++m) {
        if (m < M) {
          const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K) + col;
          const float4 x0 = *reinterpret_cast<const float4*>(xm);
          const float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
          acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc[m]))));
          acc[m] = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[m]))));
        }
      }
    }
  }
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
      if (lane == 0) {
        y_dst[static_cast<size_t>(m) * static_cast<size_t>(slab_n) + local_n] = v;
      }
    }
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

// 4F-fast. Template-specialized, weight-reusing Token-Batched Mix-a W13(SiTU) Kernel.
// Decodes each expert weight row ONCE and dots across all tk.count (1..16) tokens in the tile!
template <uint32_t kFmt>
__global__ void __launch_bounds__(128) k_vellum_moe_grouped_w13_situ_fast(
    const uint8_t* __restrict__ gu_base,
    size_t gu_expert_stride,
    const float* __restrict__ X,
    const ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_token,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    const uint32_t* __restrict__ iq3s_cb,
    float* __restrict__ mid_out,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb,
    bool interleaved_gu = false) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = tk.count;
  if (cnt <= 0) return;

  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t row_i = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (row_i >= logical_inter) return;

  const size_t row_bytes = quant_row_bytes(
      static_cast<VellumQuantFormat>(kFmt), static_cast<size_t>(D));
  const uint8_t* exp_ptr = gu_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const size_t g_idx = interleaved_gu ? static_cast<size_t>(2 * row_i)
                                      : static_cast<size_t>(row_i);
  const size_t u_idx = interleaved_gu ? static_cast<size_t>(2 * row_i + 1)
                                      : static_cast<size_t>(logical_inter + row_i);
  const uint8_t* g_row = exp_ptr + g_idx * row_bytes;
  const uint8_t* u_row = exp_ptr + u_idx * row_bytes;

  auto decode8 = [&](const uint8_t* r, int32_t col, float* out8) {
    if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
      dev_decode_iq2s_8(r, col, iq2s_cb, out8);
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
      dev_decode_iq3s_8(r, col, iq3s_cb, out8);
    } else {
      dev_decode_mxfp4_8(r, col, out8);
    }
  };

  if (cnt == 1) {
    const int32_t bpos = tk.bucket_start;
    const int32_t m = bucket_token[bpos];
    const int32_t slot = bucket_slot[bpos];
    const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(D);
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int32_t col = lane * 8; col < D; col += 256) {
      float wg[8];
      float wu[8];
      decode8(g_row, col, wg);
      decode8(u_row, col, wu);
      const float4 x0 = *reinterpret_cast<const float4*>(xm + col);
      const float4 x1 = *reinterpret_cast<const float4*>(xm + col + 4);
      g_acc = fmaf(wg[0], x0.x, fmaf(wg[1], x0.y, fmaf(wg[2], x0.z, fmaf(wg[3], x0.w, g_acc))));
      g_acc = fmaf(wg[4], x1.x, fmaf(wg[5], x1.y, fmaf(wg[6], x1.z, fmaf(wg[7], x1.w, g_acc))));
      u_acc = fmaf(wu[0], x0.x, fmaf(wu[1], x0.y, fmaf(wu[2], x0.z, fmaf(wu[3], x0.w, u_acc))));
      u_acc = fmaf(wu[4], x1.x, fmaf(wu[5], x1.y, fmaf(wu[6], x1.z, fmaf(wu[7], x1.w, u_acc))));
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      g_acc += __shfl_xor(g_acc, off, 32);
      u_acc += __shfl_xor(u_acc, off, 32);
    }
    if (lane == 0) {
      mid_out[static_cast<size_t>(slot) * static_cast<size_t>(logical_inter) + row_i] =
          situ_f32(g_acc, u_acc, situ_beta, situ_lb);
    }
    return;
  }

  int32_t tok_m[16];
  int32_t tok_slot[16];
  float g_acc[16];
  float u_acc[16];
  const int32_t lim = (cnt < 16) ? cnt : 16;
  for (int32_t t = 0; t < lim; ++t) {
    const int32_t bpos = tk.bucket_start + t;
    tok_m[t] = bucket_token[bpos];
    tok_slot[t] = bucket_slot[bpos];
    g_acc[t] = 0.0f;
    u_acc[t] = 0.0f;
  }

  for (int32_t col = lane * 8; col < D; col += 256) {
    float wg[8];
    float wu[8];
    decode8(g_row, col, wg);
    decode8(u_row, col, wu);
    for (int32_t t = 0; t < lim; ++t) {
      const float* xm = X + static_cast<size_t>(tok_m[t]) * static_cast<size_t>(D) + col;
      const float4 x0 = *reinterpret_cast<const float4*>(xm);
      const float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
      g_acc[t] = fmaf(wg[0], x0.x, fmaf(wg[1], x0.y, fmaf(wg[2], x0.z, fmaf(wg[3], x0.w, g_acc[t]))));
      g_acc[t] = fmaf(wg[4], x1.x, fmaf(wg[5], x1.y, fmaf(wg[6], x1.z, fmaf(wg[7], x1.w, g_acc[t]))));
      u_acc[t] = fmaf(wu[0], x0.x, fmaf(wu[1], x0.y, fmaf(wu[2], x0.z, fmaf(wu[3], x0.w, u_acc[t]))));
      u_acc[t] = fmaf(wu[4], x1.x, fmaf(wu[5], x1.y, fmaf(wu[6], x1.z, fmaf(wu[7], x1.w, u_acc[t]))));
    }
  }
  for (int32_t t = 0; t < lim; ++t) {
    float gv = g_acc[t];
    float uv = u_acc[t];
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      gv += __shfl_xor(gv, off, 32);
      uv += __shfl_xor(uv, off, 32);
    }
    if (lane == 0) {
      mid_out[static_cast<size_t>(tok_slot[t]) * static_cast<size_t>(logical_inter) + row_i] =
          situ_f32(gv, uv, situ_beta, situ_lb);
    }
  }
}

// 4G-fast. Template-specialized, weight-reusing Token-Batched Mix-a W2 Kernel.
template <uint32_t kFmt>
__global__ void __launch_bounds__(128) k_vellum_moe_grouped_w2_fast(
    const uint8_t* __restrict__ dn_base,
    size_t dn_expert_stride,
    const float* __restrict__ mid_in,
    const ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    const uint32_t* __restrict__ iq3s_cb,
    float* __restrict__ slot_out,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = tk.count;
  if (cnt <= 0) return;

  const int32_t wave = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t out_d = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (out_d >= D) return;

  const size_t row_bytes = quant_row_bytes(
      static_cast<VellumQuantFormat>(kFmt), static_cast<size_t>(stored_dn_inter));
  const uint8_t* dn_row =
      dn_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride +
      static_cast<size_t>(out_d) * row_bytes;

  auto decode8 = [&](const uint8_t* r, int32_t col, float* out8) {
    if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
      dev_decode_iq2s_8(r, col, iq2s_cb, out8);
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
      dev_decode_iq3s_8(r, col, iq3s_cb, out8);
    } else {
      dev_decode_mxfp4_8(r, col, out8);
    }
  };

  if (cnt == 1) {
    const int32_t slot = bucket_slot[tk.bucket_start];
    const float* ms = mid_in + static_cast<size_t>(slot) * static_cast<size_t>(logical_inter);
    float acc = 0.0f;
    for (int32_t col = lane * 8; col < logical_inter; col += 256) {
      float wd[8];
      decode8(dn_row, col, wd);
      const float4 x0 = *reinterpret_cast<const float4*>(ms + col);
      const float4 x1 = *reinterpret_cast<const float4*>(ms + col + 4);
      acc = fmaf(wd[0], x0.x, fmaf(wd[1], x0.y, fmaf(wd[2], x0.z, fmaf(wd[3], x0.w, acc))));
      acc = fmaf(wd[4], x1.x, fmaf(wd[5], x1.y, fmaf(wd[6], x1.z, fmaf(wd[7], x1.w, acc))));
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) {
      slot_out[static_cast<size_t>(slot) * static_cast<size_t>(D) + out_d] = acc;
    }
    return;
  }

  int32_t tok_slot[16];
  float acc[16];
  const int32_t lim = (cnt < 16) ? cnt : 16;
  for (int32_t t = 0; t < lim; ++t) {
    tok_slot[t] = bucket_slot[tk.bucket_start + t];
    acc[t] = 0.0f;
  }

  for (int32_t col = lane * 8; col < logical_inter; col += 256) {
    float wd[8];
    decode8(dn_row, col, wd);
    for (int32_t t = 0; t < lim; ++t) {
      const float* ms =
          mid_in + static_cast<size_t>(tok_slot[t]) * static_cast<size_t>(logical_inter) + col;
      const float4 x0 = *reinterpret_cast<const float4*>(ms);
      const float4 x1 = *reinterpret_cast<const float4*>(ms + 4);
      acc[t] = fmaf(wd[0], x0.x, fmaf(wd[1], x0.y, fmaf(wd[2], x0.z, fmaf(wd[3], x0.w, acc[t]))));
      acc[t] = fmaf(wd[4], x1.x, fmaf(wd[5], x1.y, fmaf(wd[6], x1.z, fmaf(wd[7], x1.w, acc[t]))));
    }
  }
  for (int32_t t = 0; t < lim; ++t) {
    float v = acc[t];
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    if (lane == 0) {
      slot_out[static_cast<size_t>(tok_slot[t]) * static_cast<size_t>(D) + out_d] = v;
    }
  }
}

// 4F-wmma. Prefill Wave32 WMMA Mix-a W13(SiTU) Kernel (IQ2_S / IQ3_S / MXFP4 -> BF16 LDS -> WMMA).
// Grid: (ceil(logical_inter / 64), num_tickets, 1), Block: 128 (4 Wave32 warps, 16 rows/wave).
// Tile: up to 16 tokens x 64 (gate+up) output rows, BK = 32. Requires (D % 32) == 0.
template <uint32_t kFmt>
__global__ void __launch_bounds__(128) k_vellum_moe_grouped_w13_situ_wmma(
    const uint8_t* __restrict__ gu_base,
    size_t gu_expert_stride,
    const float* __restrict__ X,
    const ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_token,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    const uint32_t* __restrict__ iq3s_cb,
    float* __restrict__ mid_out,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb,
    bool interleaved_gu = false) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 16) ? tk.count : 16;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;

  __shared__ int32_t s_tok_m[16];
  __shared__ int32_t s_tok_slot[16];
  __shared__ uint16_t sX[16][32 + 8];
  __shared__ uint16_t sWg[64][32 + 8];
  __shared__ uint16_t sWu[64][32 + 8];

  if (tid < cnt) {
    const int32_t bpos = tk.bucket_start + tid;
    s_tok_m[tid] = bucket_token[bpos];
    s_tok_slot[tid] = bucket_slot[bpos];
  }
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(
      static_cast<VellumQuantFormat>(kFmt), static_cast<size_t>(D));
  const uint8_t* exp_ptr = gu_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;

  auto decode8 = [&](const uint8_t* r, int32_t col, float* out8) {
    if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
      dev_decode_iq2s_8(r, col, iq2s_cb, out8);
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
      dev_decode_iq3s_8(r, col, iq3s_cb, out8);
    } else {
      dev_decode_mxfp4_8(r, col, out8);
    }
  };

  f32_vec8_t acc_g{};
  f32_vec8_t acc_u{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    acc_g[i] = 0.0f;
    acc_u[i] = 0.0f;
  }

  // X loader geometry: 128 threads load 16x32 floats via 128 float4 loads.
  const int32_t x_t = tid >> 3;
  const int32_t x_c = (tid & 7) << 2;
  const bool x_valid = (x_t < cnt);
  const float* x_row_ptr =
      x_valid ? (X + static_cast<size_t>(s_tok_m[x_t]) * static_cast<size_t>(D)) : nullptr;

  // Weight decoder geometry: 64 rows x 4 groups of 8 = 256 groups -> 2 groups/thread.
  const int32_t w_r0 = tid >> 2;         // 0..31
  const int32_t w_c = (tid & 3) << 3;    // 0, 8, 16, 24
  const int32_t row_in_16 = lane & 15;
  const int32_t wn = wave * 16;

  for (int32_t k0 = 0; k0 < D; k0 += 32) {
    if (x_valid) {
      const float4 xv = *reinterpret_cast<const float4*>(x_row_ptr + k0 + x_c);
      sX[x_t][x_c + 0] = dev_f32_to_bf16(xv.x);
      sX[x_t][x_c + 1] = dev_f32_to_bf16(xv.y);
      sX[x_t][x_c + 2] = dev_f32_to_bf16(xv.z);
      sX[x_t][x_c + 3] = dev_f32_to_bf16(xv.w);
    } else {
      sX[x_t][x_c + 0] = 0u;
      sX[x_t][x_c + 1] = 0u;
      sX[x_t][x_c + 2] = 0u;
      sX[x_t][x_c + 3] = 0u;
    }

#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t lr = w_r0 + p * 32;
      const int32_t gr = tile_n + lr;
      if (gr < logical_inter) {
        const size_t g_idx = interleaved_gu ? static_cast<size_t>(2 * gr)
                                            : static_cast<size_t>(gr);
        const size_t u_idx = interleaved_gu ? static_cast<size_t>(2 * gr + 1)
                                            : static_cast<size_t>(logical_inter + gr);
        float wg[8];
        float wu[8];
        decode8(exp_ptr + g_idx * row_bytes, k0 + w_c, wg);
        decode8(exp_ptr + u_idx * row_bytes, k0 + w_c, wu);
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          sWg[lr][w_c + j] = dev_f32_to_bf16(wg[j]);
          sWu[lr][w_c + j] = dev_f32_to_bf16(wu[j]);
        }
      } else {
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          sWg[lr][w_c + j] = 0u;
          sWu[lr][w_c + j] = 0u;
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      bf16_vec16_t fa{}, fg{}, fu{};
#pragma unroll
      for (int32_t kk = 0; kk < 16; ++kk) {
        fa[kk] = static_cast<short>(sX[row_in_16][ks + kk]);
        fg[kk] = static_cast<short>(sWg[wn + row_in_16][ks + kk]);
        fu[kk] = static_cast<short>(sWu[wn + row_in_16][ks + kk]);
      }
      acc_g = wmma_bf16_16x16x16(fa, fg, acc_g);
      acc_u = wmma_bf16_16x16x16(fa, fu, acc_u);
    }
    __syncthreads();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = tile_n + wn + col;
  if (gn < logical_inter) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = i * 2 + half_off;
      if (gm < cnt) {
        mid_out[static_cast<size_t>(s_tok_slot[gm]) * static_cast<size_t>(logical_inter) + gn] =
            situ_f32(acc_g[i], acc_u[i], situ_beta, situ_lb);
      }
    }
  }
}

// 4G-wmma. Prefill Wave32 WMMA Mix-a W2 Kernel (IQ2_S / IQ3_S / MXFP4 -> BF16 LDS -> WMMA).
// Grid: (ceil(D / 64), num_tickets, 1), Block: 128 (4 Wave32 warps, 16 output dims/wave).
// Requires (logical_inter % 32) == 0.
template <uint32_t kFmt>
__global__ void __launch_bounds__(128) k_vellum_moe_grouped_w2_wmma(
    const uint8_t* __restrict__ dn_base,
    size_t dn_expert_stride,
    const float* __restrict__ mid_in,
    const ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    const uint32_t* __restrict__ iq3s_cb,
    float* __restrict__ slot_out,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 16) ? tk.count : 16;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;

  __shared__ int32_t s_tok_slot[16];
  __shared__ uint16_t sX[16][32 + 8];
  __shared__ uint16_t sW[64][32 + 8];

  if (tid < cnt) {
    s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  }
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(
      static_cast<VellumQuantFormat>(kFmt), static_cast<size_t>(stored_dn_inter));
  const uint8_t* exp_ptr = dn_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;

  auto decode8 = [&](const uint8_t* r, int32_t col, float* out8) {
    if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
      dev_decode_iq2s_8(r, col, iq2s_cb, out8);
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
      dev_decode_iq3s_8(r, col, iq3s_cb, out8);
    } else {
      dev_decode_mxfp4_8(r, col, out8);
    }
  };

  f32_vec8_t acc{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) acc[i] = 0.0f;

  const int32_t x_t = tid >> 3;
  const int32_t x_c = (tid & 7) << 2;
  const bool x_valid = (x_t < cnt);
  const float* x_row_ptr =
      x_valid ? (mid_in + static_cast<size_t>(s_tok_slot[x_t]) * static_cast<size_t>(logical_inter))
              : nullptr;

  const int32_t w_r0 = tid >> 2;
  const int32_t w_c = (tid & 3) << 3;
  const int32_t row_in_16 = lane & 15;
  const int32_t wn = wave * 16;

  for (int32_t k0 = 0; k0 < logical_inter; k0 += 32) {
    if (x_valid) {
      const float4 xv = *reinterpret_cast<const float4*>(x_row_ptr + k0 + x_c);
      sX[x_t][x_c + 0] = dev_f32_to_bf16(xv.x);
      sX[x_t][x_c + 1] = dev_f32_to_bf16(xv.y);
      sX[x_t][x_c + 2] = dev_f32_to_bf16(xv.z);
      sX[x_t][x_c + 3] = dev_f32_to_bf16(xv.w);
    } else {
      sX[x_t][x_c + 0] = 0u;
      sX[x_t][x_c + 1] = 0u;
      sX[x_t][x_c + 2] = 0u;
      sX[x_t][x_c + 3] = 0u;
    }

#pragma unroll
    for (int32_t p = 0; p < 2; ++p) {
      const int32_t lr = w_r0 + p * 32;
      const int32_t gr = tile_n + lr;
      if (gr < D) {
        float wd[8];
        decode8(exp_ptr + static_cast<size_t>(gr) * row_bytes, k0 + w_c, wd);
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) sW[lr][w_c + j] = dev_f32_to_bf16(wd[j]);
      } else {
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) sW[lr][w_c + j] = 0u;
      }
    }
    __syncthreads();

#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      bf16_vec16_t fa{}, fb{};
#pragma unroll
      for (int32_t kk = 0; kk < 16; ++kk) {
        fa[kk] = static_cast<short>(sX[row_in_16][ks + kk]);
        fb[kk] = static_cast<short>(sW[wn + row_in_16][ks + kk]);
      }
      acc = wmma_bf16_16x16x16(fa, fb, acc);
    }
    __syncthreads();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = tile_n + wn + col;
  if (gn < D) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = i * 2 + half_off;
      if (gm < cnt) {
        slot_out[static_cast<size_t>(s_tok_slot[gm]) * static_cast<size_t>(D) + gn] = acc[i];
      }
    }
  }
}

__device__ __forceinline__ uint32_t dev_pack_bf16_pair(float a, float b) noexcept {
  return static_cast<uint32_t>(dev_f32_to_bf16(a)) |
         (static_cast<uint32_t>(dev_f32_to_bf16(b)) << 16u);
}

// Track A RDNA3.5 ISA fast finite BF16 pair pack + dual-sign XOR:
// Packs 2 positive magnitudes with +0x8000u round + 1x v_perm_b32, then flips both BF16 sign bits
// in one packed XOR (eliminates 56 VALU instructions per 16 weights vs per-element RNE + sign!).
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

__device__ __forceinline__ uint32_t dev_pack_bf16_pair_pos_sign(
    float a, float b, uint32_t sign_mask) noexcept {
  const uint32_t ua = __float_as_uint(a) + 0x8000u;
  const uint32_t ub = __float_as_uint(b) + 0x8000u;
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_perm(ub, ua, 0x07060302u) ^ sign_mask;
#else
  return ((ua >> 16u) | (ub & 0xffff0000u)) ^ sign_mask;
#endif
}

// 4E-fast. 16-element half-sub-block BF16 decoders with 32-bit v_cvt_f32_ubyte0..3 +
// v_perm_b32 packed-pair sign XOR + uint4 (ds_write_b128) stores!
// Supports preloaded compact 2-VGPR quant words (for WMMA-overlapped software pipelining).
__device__ __forceinline__ void dev_decode_iq2s_16_bf16_words(
    uint32_t q_w0,  // qs2 | (sg2 << 16)
    uint32_t q_w1,  // qh | (sc << 8)
    float d,
    int32_t l0,
    const uint64_t* __restrict__ iq2s_cb,
    uint16_t* dst16) noexcept {
  const uint32_t sc = (q_w1 >> 8u) & 0xffu;
  const float db = d * (0.5f + static_cast<float>((l0 == 0) ? (sc & 0x0fu) : (sc >> 4u))) * 0.25f;
  const uint32_t qh = q_w1 & 0xffu;
  const uint32_t qs2 = q_w0 & 0xffffu;
  const uint32_t sg2 = q_w0 >> 16u;
#pragma unroll
  for (int32_t sub = 0; sub < 2; ++sub) {
    const int32_t l = l0 + sub;
    const uint32_t q_byte = (sub == 0) ? (qs2 & 0xffu) : (qs2 >> 8u);
    const uint32_t idx = q_byte | ((qh << (8 - 2 * l)) & 0x300u);
    const uint64_t g = iq2s_cb[idx];
    const uint32_t g0 = static_cast<uint32_t>(g);
    const uint32_t g1 = static_cast<uint32_t>(g >> 32u);
    const uint32_t sg = (sub == 0) ? (sg2 & 0xffu) : (sg2 >> 8u);
    auto u8_mag = [&](uint32_t word, int32_t b_idx) -> float {
      return db * static_cast<float>((word >> (8 * b_idx)) & 0xffu);
    };
    *reinterpret_cast<uint4*>(dst16 + sub * 8) = make_uint4(
        dev_pack_bf16_pair_pos_sign(
            u8_mag(g0, 0), u8_mag(g0, 1), ((sg & 1u) << 15u) | ((sg & 2u) << 30u)),
        dev_pack_bf16_pair_pos_sign(
            u8_mag(g0, 2), u8_mag(g0, 3), ((sg & 4u) << 13u) | ((sg & 8u) << 28u)),
        dev_pack_bf16_pair_pos_sign(
            u8_mag(g1, 0), u8_mag(g1, 1), ((sg & 16u) << 11u) | ((sg & 32u) << 26u)),
        dev_pack_bf16_pair_pos_sign(
            u8_mag(g1, 2), u8_mag(g1, 3), ((sg & 64u) << 9u) | ((sg & 128u) << 24u)));
    __builtin_amdgcn_sched_barrier(0);
  }
}

__device__ __forceinline__ void dev_prefetch_iq2s_16_words(
    const uint8_t* __restrict__ blk,
    int32_t in_blk,
    uint32_t& q_w0,
    uint32_t& q_w1) noexcept {
  const int32_t ib = in_blk >> 5;
  const int32_t l0 = (in_blk >> 3) & 2;
  const uint32_t qs2 = dev_ld_u16(blk + 2 + ib * 4 + l0);
  const uint32_t sg2 = dev_ld_u16(blk + 34 + ib * 4 + l0);
  const uint32_t qh = blk[66 + ib];
  const uint32_t sc = blk[74 + ib];
  q_w0 = qs2 | (sg2 << 16u);
  q_w1 = qh | (sc << 8u);
}

__device__ __forceinline__ void dev_decode_iq2s_16_bf16_blk(
    const uint8_t* __restrict__ blk,
    float d,
    int32_t in_blk,
    const uint64_t* __restrict__ iq2s_cb,
    uint16_t* dst16) noexcept {
  uint32_t q_w0, q_w1;
  dev_prefetch_iq2s_16_words(blk, in_blk, q_w0, q_w1);
  dev_decode_iq2s_16_bf16_words(q_w0, q_w1, d, (in_blk >> 3) & 2, iq2s_cb, dst16);
}

__device__ __forceinline__ void dev_decode_iq2s_16_bf16(
    const uint8_t* __restrict__ row,
    int32_t col,
    const uint64_t* __restrict__ iq2s_cb,
    uint16_t* dst16) noexcept {
  const uint8_t* blk = row + static_cast<size_t>(col >> 8) * quant::kIq2SBlockBytes;
  const float d = dev_f16_to_f32(dev_ld_u16(blk));
  dev_decode_iq2s_16_bf16_blk(blk, d, col & 255, iq2s_cb, dst16);
}

__device__ __forceinline__ void dev_decode_iq3s_16_bf16_words(
    uint32_t q_w0,  // qpair0 | (qpair1 << 16)
    uint32_t q_w1,  // sg2 | (qh << 16) | (sb << 24)
    float d,
    int32_t ib,
    int32_t l0,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* dst16) noexcept {
  const uint32_t sb = q_w1 >> 24u;
  const uint32_t nib = (ib & 1) ? (sb >> 4u) : (sb & 0x0fu);
  const float db = d * static_cast<float>(1u + 2u * nib);
  const uint32_t qh = (q_w1 >> 16u) & 0xffu;
  const uint32_t sg2 = q_w1 & 0xffffu;
#pragma unroll
  for (int32_t sub = 0; sub < 2; ++sub) {
    const int32_t l = l0 + sub;
    const uint32_t qpair = (sub == 0) ? (q_w0 & 0xffffu) : (q_w0 >> 16u);
    const uint32_t idx1 = (qpair & 0xffu) | ((qh << (8 - 2 * l)) & 0x100u);
    const uint32_t idx2 = (qpair >> 8u) | ((qh << (7 - 2 * l)) & 0x100u);
    const uint32_t g1 = iq3s_cb[idx1];
    const uint32_t g2 = iq3s_cb[idx2];
    const uint32_t sg = (sub == 0) ? (sg2 & 0xffu) : (sg2 >> 8u);
    auto u8_mag = [&](uint32_t word, int32_t b_idx) -> float {
      return db * static_cast<float>((word >> (8 * b_idx)) & 0xffu);
    };
    *reinterpret_cast<uint4*>(dst16 + sub * 8) = make_uint4(
        dev_pack_bf16_pair_pos_sign(
            u8_mag(g1, 0), u8_mag(g1, 1), ((sg & 1u) << 15u) | ((sg & 2u) << 30u)),
        dev_pack_bf16_pair_pos_sign(
            u8_mag(g1, 2), u8_mag(g1, 3), ((sg & 4u) << 13u) | ((sg & 8u) << 28u)),
        dev_pack_bf16_pair_pos_sign(
            u8_mag(g2, 0), u8_mag(g2, 1), ((sg & 16u) << 11u) | ((sg & 32u) << 26u)),
        dev_pack_bf16_pair_pos_sign(
            u8_mag(g2, 2), u8_mag(g2, 3), ((sg & 64u) << 9u) | ((sg & 128u) << 24u)));
    __builtin_amdgcn_sched_barrier(0);
  }
}

__device__ __forceinline__ void dev_prefetch_iq3s_16_words(
    const uint8_t* __restrict__ blk,
    int32_t in_blk,
    uint32_t& q_w0,
    uint32_t& q_w1) noexcept {
  const int32_t ib = in_blk >> 5;
  const int32_t l0 = (in_blk >> 3) & 2;
  const uint32_t qp0 = dev_ld_u16(blk + 2 + ib * 8 + 2 * l0);
  const uint32_t qp1 = dev_ld_u16(blk + 2 + ib * 8 + 2 * l0 + 2);
  const uint32_t sg2 = dev_ld_u16(blk + 74 + ib * 4 + l0);
  const uint32_t qh = blk[66 + ib];
  const uint32_t sb = blk[106 + (ib >> 1)];
  q_w0 = qp0 | (qp1 << 16u);
  q_w1 = sg2 | (qh << 16u) | (sb << 24u);
}

__device__ __forceinline__ void dev_decode_iq3s_16_bf16_blk(
    const uint8_t* __restrict__ blk,
    float d,
    int32_t in_blk,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* dst16) noexcept {
  uint32_t q_w0, q_w1;
  dev_prefetch_iq3s_16_words(blk, in_blk, q_w0, q_w1);
  dev_decode_iq3s_16_bf16_words(q_w0, q_w1, d, in_blk >> 5, (in_blk >> 3) & 2, iq3s_cb, dst16);
}

__device__ __forceinline__ void dev_decode_iq3s_16_bf16(
    const uint8_t* __restrict__ row,
    int32_t col,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* dst16) noexcept {
  const uint8_t* blk = row + static_cast<size_t>(col >> 8) * quant::kIq3SBlockBytes;
  const float d = dev_f16_to_f32(dev_ld_u16(blk));
  dev_decode_iq3s_16_bf16_blk(blk, d, col & 255, iq3s_cb, dst16);
}

__device__ __forceinline__ void dev_decode_mxfp4_16_bf16(
    const uint8_t* __restrict__ row,
    int32_t col,
    uint16_t* dst16) noexcept {
  const int32_t blk_idx = col >> 5;
  const int32_t half_hi = (col >> 4) & 1;
  const uint8_t* blk = row + static_cast<size_t>(blk_idx) * kMxfp4BlockBytes;
  const float sc = mxfp4_e8m0_half_scale(blk[0]);
  const uint8_t* qs = blk + 1;
  static constexpr int8_t kLut[16] = {
      0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  auto elem = [&](int32_t j) -> float {
    const uint8_t nib = half_hi ? (qs[j] >> 4u) : (qs[j] & 0x0fu);
    return sc * static_cast<float>(kLut[nib]);
  };
  *reinterpret_cast<uint4*>(dst16 + 0) = make_uint4(
      dev_pack_bf16_pair(elem(0), elem(1)), dev_pack_bf16_pair(elem(2), elem(3)),
      dev_pack_bf16_pair(elem(4), elem(5)), dev_pack_bf16_pair(elem(6), elem(7)));
  *reinterpret_cast<uint4*>(dst16 + 8) = make_uint4(
      dev_pack_bf16_pair(elem(8), elem(9)), dev_pack_bf16_pair(elem(10), elem(11)),
      dev_pack_bf16_pair(elem(12), elem(13)), dev_pack_bf16_pair(elem(14), elem(15)));
}

// 4F-wmma64. 64-Token x 64-Output-Row Wave32 WMMA Mix-a W13(SiTU) Kernel (256 threads = 8 waves, BK = 32).
// Half the threads decode Gate while the other half decode Up in parallel (1 decode16/thread!),
// LDS-cached IQ2_S/IQ3_S codebook + uint4 (ds_write_b128) stores + 32-VGPR 1x2 WMMA per wave!
template <uint32_t kFmt>
__global__ void __launch_bounds__(256) k_vellum_moe_grouped_w13_situ_wmma64(
    const uint8_t* __restrict__ gu_base,
    size_t gu_expert_stride,
    const float* __restrict__ X,
    const ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_token,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    const uint32_t* __restrict__ iq3s_cb,
    float* __restrict__ mid_out,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb,
    bool interleaved_gu = false) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 64) ? tk.count : 64;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;   // 0, 16, 32, 48 (4 waves along M)
  const int32_t wn = (wave & 1) * 32;    // 0, 32 (2 waves along N)
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;

  __shared__ int32_t s_tok_m[64];
  __shared__ int32_t s_tok_slot[64];
  __shared__ alignas(16) uint16_t sX[64][32 + 8];
  __shared__ alignas(16) uint16_t sWg[64][32 + 8];
  __shared__ alignas(16) uint16_t sWu[64][32 + 8];
  __shared__ alignas(16) uint64_t s_cb2[kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S) ? 1024 : 1];
  __shared__ alignas(16) uint32_t s_cb3[kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S) ? 512 : 1];

  if (tid < cnt) {
    const int32_t bpos = tk.bucket_start + tid;
    s_tok_m[tid] = bucket_token[bpos];
    s_tok_slot[tid] = bucket_slot[bpos];
  }
  if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
    for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
    for (int32_t i = tid; i < 512; i += 256) s_cb3[i] = iq3s_cb[i];
  }
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(
      static_cast<VellumQuantFormat>(kFmt), static_cast<size_t>(D));
  const uint8_t* exp_ptr = gu_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;

  auto decode16 = [&](const uint8_t* r, int32_t col, uint16_t* dst16) {
    if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
      dev_decode_iq2s_16_bf16(r, col, s_cb2, dst16);
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
      dev_decode_iq3s_16_bf16(r, col, s_cb3, dst16);
    } else {
      dev_decode_mxfp4_16_bf16(r, col, dst16);
    }
  };

  f32_vec8_t acc_g[2]{};
  f32_vec8_t acc_u[2]{};
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc_g[in][i] = 0.0f;
      acc_u[in][i] = 0.0f;
    }
  }

  // X loader: 256 threads load 64x32 floats -> 1 uint4 BF16 store/thread!
  const int32_t x_r = tid >> 2;          // 0..63
  const int32_t x_c = (tid & 3) << 3;    // 0, 8, 16, 24
  const float* x_ptr = (x_r < cnt) ? (X + static_cast<size_t>(s_tok_m[x_r]) * static_cast<size_t>(D)) : nullptr;

  // Weight decoder: 256 threads = 64 rows x 2 halves x {Gate, Up} -> EXACTLY 1 decode16/thread!
  const int32_t w_r = tid >> 2;                // 0..63
  const int32_t w_c = ((tid >> 1) & 1) << 4;   // 0 or 16
  const int32_t is_up = tid & 1;               // 0 = Gate, 1 = Up
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < logical_inter);
  const size_t w_idx = is_up
                           ? (interleaved_gu ? static_cast<size_t>(2 * gr + 1)
                                             : static_cast<size_t>(logical_inter + gr))
                           : (interleaved_gu ? static_cast<size_t>(2 * gr)
                                             : static_cast<size_t>(gr));
  const uint8_t* w_row = w_valid ? (exp_ptr + w_idx * row_bytes) : nullptr;
  uint16_t* w_lds_dst = is_up ? &sWu[w_r][w_c] : &sWg[w_r][w_c];
  const int32_t row_in_16 = lane & 15;

  for (int32_t k0 = 0; k0 < D; k0 += 32) {
    if (x_ptr) {
      const float4 v0 = *reinterpret_cast<const float4*>(x_ptr + k0 + x_c);
      const float4 v1 = *reinterpret_cast<const float4*>(x_ptr + k0 + x_c + 4);
      *reinterpret_cast<uint4*>(&sX[x_r][x_c]) = make_uint4(
          dev_pack_bf16_pair(v0.x, v0.y), dev_pack_bf16_pair(v0.z, v0.w),
          dev_pack_bf16_pair(v1.x, v1.y), dev_pack_bf16_pair(v1.z, v1.w));
    } else {
      *reinterpret_cast<uint4*>(&sX[x_r][x_c]) = make_uint4(0u, 0u, 0u, 0u);
    }

    if (w_valid) {
      decode16(w_row, k0 + w_c, w_lds_dst);
    } else {
      *reinterpret_cast<uint4*>(w_lds_dst) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(w_lds_dst + 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      const bf16_vec16_t fa = ld_bf16_frag16(&sX[wm + row_in_16][ks]);
      const bf16_vec16_t fg0 = ld_bf16_frag16(&sWg[wn + row_in_16][ks]);
      const bf16_vec16_t fg1 = ld_bf16_frag16(&sWg[wn + 16 + row_in_16][ks]);
      const bf16_vec16_t fu0 = ld_bf16_frag16(&sWu[wn + row_in_16][ks]);
      const bf16_vec16_t fu1 = ld_bf16_frag16(&sWu[wn + 16 + row_in_16][ks]);
      acc_g[0] = wmma_bf16_16x16x16(fa, fg0, acc_g[0]);
      acc_g[1] = wmma_bf16_16x16x16(fa, fg1, acc_g[1]);
      acc_u[0] = wmma_bf16_16x16x16(fa, fu0, acc_u[0]);
      acc_u[1] = wmma_bf16_16x16x16(fa, fu1, acc_u[1]);
    }
    __syncthreads();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < logical_inter) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = wm + i * 2 + half_off;
        if (gm < cnt) {
          mid_out[static_cast<size_t>(s_tok_slot[gm]) * static_cast<size_t>(logical_inter) + gn] =
              situ_f32(acc_g[in][i], acc_u[in][i], situ_beta, situ_lb);
        }
      }
    }
  }
}

// 4G-wmma64x128. 64-Token x 128-Output-Row Wave32 WMMA Mix-a W2 Kernel (256 threads = 8 waves, BK = 32).
// LDS-cached IQ2_S/IQ3_S codebook + 2x fewer mid_in reads + 1 decode16 per thread!
template <uint32_t kFmt>
__global__ void __launch_bounds__(256) k_vellum_moe_grouped_w2_wmma64x128(
    const uint8_t* __restrict__ dn_base,
    size_t dn_expert_stride,
    const float* __restrict__ mid_in,
    const ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    const uint32_t* __restrict__ iq3s_cb,
    float* __restrict__ slot_out,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 64) ? tk.count : 64;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 32;   // 0 or 32
  const int32_t wn = (wave & 3) * 32;    // 0, 32, 64, 96
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;

  __shared__ int32_t s_tok_slot[64];
  __shared__ alignas(16) uint16_t sX[64][32 + 8];
  __shared__ alignas(16) uint16_t sW[128][32 + 8];
  __shared__ alignas(16) uint64_t s_cb2[kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S) ? 1024 : 1];
  __shared__ alignas(16) uint32_t s_cb3[kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S) ? 512 : 1];

  if (tid < cnt) s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
    for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
    for (int32_t i = tid; i < 512; i += 256) s_cb3[i] = iq3s_cb[i];
  }
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(
      static_cast<VellumQuantFormat>(kFmt), static_cast<size_t>(stored_dn_inter));
  const uint8_t* exp_ptr = dn_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;

  auto decode16 = [&](const uint8_t* r, int32_t col, uint16_t* dst16) {
    if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
      dev_decode_iq2s_16_bf16(r, col, s_cb2, dst16);
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
      dev_decode_iq3s_16_bf16(r, col, s_cb3, dst16);
    } else {
      dev_decode_mxfp4_16_bf16(r, col, dst16);
    }
  };

  f32_vec8_t acc[2][2]{};
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  // 256 threads load 64x32 floats (512 float4 = 2 float4/thread -> 1 uint4 BF16 store/thread!).
  const int32_t x_r = tid >> 2;         // 0..63
  const int32_t x_c = (tid & 3) << 3;   // 0, 8, 16, 24
  const float* x_ptr = (x_r < cnt) ? (mid_in + static_cast<size_t>(s_tok_slot[x_r]) * static_cast<size_t>(logical_inter)) : nullptr;

  // 256 threads decode 128x32 weights: 128 rows x 2 half-sub-blocks = EXACTLY 1 decode16/thread!
  const int32_t w_r = tid >> 1;         // 0..127
  const int32_t w_c = (tid & 1) << 4;   // 0 or 16
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < D);
  const uint8_t* dn_row = w_valid ? (exp_ptr + static_cast<size_t>(gr) * row_bytes) : nullptr;
  const int32_t row_in_16 = lane & 15;

  for (int32_t k0 = 0; k0 < logical_inter; k0 += 32) {
    if (x_ptr) {
      const float4 v0 = *reinterpret_cast<const float4*>(x_ptr + k0 + x_c);
      const float4 v1 = *reinterpret_cast<const float4*>(x_ptr + k0 + x_c + 4);
      *reinterpret_cast<uint4*>(&sX[x_r][x_c]) = make_uint4(
          dev_pack_bf16_pair(v0.x, v0.y), dev_pack_bf16_pair(v0.z, v0.w),
          dev_pack_bf16_pair(v1.x, v1.y), dev_pack_bf16_pair(v1.z, v1.w));
    } else {
      *reinterpret_cast<uint4*>(&sX[x_r][x_c]) = make_uint4(0u, 0u, 0u, 0u);
    }

    if (w_valid) {
      decode16(dn_row, k0 + w_c, &sW[w_r][w_c]);
    } else {
      *reinterpret_cast<uint4*>(&sW[w_r][w_c]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sW[w_r][w_c + 8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      const bf16_vec16_t fa0 = ld_bf16_frag16(&sX[wm + row_in_16][ks]);
      const bf16_vec16_t fa1 = ld_bf16_frag16(&sX[wm + 16 + row_in_16][ks]);
      const bf16_vec16_t fb0 = ld_bf16_frag16(&sW[wn + row_in_16][ks]);
      const bf16_vec16_t fb1 = ld_bf16_frag16(&sW[wn + 16 + row_in_16][ks]);
      acc[0][0] = wmma_bf16_16x16x16(fa0, fb0, acc[0][0]);
      acc[0][1] = wmma_bf16_16x16x16(fa0, fb1, acc[0][1]);
      acc[1][0] = wmma_bf16_16x16x16(fa1, fb0, acc[1][0]);
      acc[1][1] = wmma_bf16_16x16x16(fa1, fb1, acc[1][1]);
    }
    __syncthreads();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < D) {
#pragma unroll
      for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = wm + im * 16 + i * 2 + half_off;
          if (gm < cnt) {
            slot_out[static_cast<size_t>(s_tok_slot[gm]) * static_cast<size_t>(D) + gn] = acc[im][in][i];
          }
        }
      }
    }
  }
}

// 4G-wmma64. 64-Token x 64-Output-Row Wave32 WMMA Mix-a W2 Kernel (tile_rows = 64, BK = 32).
template <uint32_t kFmt>
__global__ void __launch_bounds__(128) k_vellum_moe_grouped_w2_wmma64(
    const uint8_t* __restrict__ dn_base,
    size_t dn_expert_stride,
    const float* __restrict__ mid_in,
    const ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    const uint32_t* __restrict__ iq3s_cb,
    float* __restrict__ slot_out,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 64) ? tk.count : 64;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;

  __shared__ int32_t s_tok_slot[64];
  __shared__ alignas(16) uint16_t sX[64][32 + 8];
  __shared__ alignas(16) uint16_t sW[64][32 + 8];

  if (tid < cnt) {
    s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  }
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(
      static_cast<VellumQuantFormat>(kFmt), static_cast<size_t>(stored_dn_inter));
  const uint8_t* exp_ptr = dn_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;

  auto decode16 = [&](const uint8_t* r, int32_t col, uint16_t* dst16) {
    if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
      dev_decode_iq2s_16_bf16(r, col, iq2s_cb, dst16);
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
      dev_decode_iq3s_16_bf16(r, col, iq3s_cb, dst16);
    } else {
      dev_decode_mxfp4_16_bf16(r, col, dst16);
    }
  };

  f32_vec8_t acc[2][2]{};
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t x_r0 = tid >> 2;
  const int32_t x_c = (tid & 3) << 3;
  const float* x_ptr0 = (x_r0 < cnt) ? (mid_in + static_cast<size_t>(s_tok_slot[x_r0]) * static_cast<size_t>(logical_inter)) : nullptr;
  const float* x_ptr1 = ((x_r0 + 32) < cnt) ? (mid_in + static_cast<size_t>(s_tok_slot[x_r0 + 32]) * static_cast<size_t>(logical_inter)) : nullptr;

  const int32_t w_r = tid >> 1;
  const int32_t w_c = (tid & 1) << 4;
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < D);
  const uint8_t* dn_row = w_valid ? (exp_ptr + static_cast<size_t>(gr) * row_bytes) : nullptr;
  const int32_t row_in_16 = lane & 15;

  for (int32_t k0 = 0; k0 < logical_inter; k0 += 32) {
    auto load_x8 = [&](const float* ptr, int32_t r_dst) {
      if (ptr) {
        const float4 v0 = *reinterpret_cast<const float4*>(ptr + k0 + x_c);
        const float4 v1 = *reinterpret_cast<const float4*>(ptr + k0 + x_c + 4);
        sX[r_dst][x_c + 0] = dev_f32_to_bf16(v0.x); sX[r_dst][x_c + 1] = dev_f32_to_bf16(v0.y);
        sX[r_dst][x_c + 2] = dev_f32_to_bf16(v0.z); sX[r_dst][x_c + 3] = dev_f32_to_bf16(v0.w);
        sX[r_dst][x_c + 4] = dev_f32_to_bf16(v1.x); sX[r_dst][x_c + 5] = dev_f32_to_bf16(v1.y);
        sX[r_dst][x_c + 6] = dev_f32_to_bf16(v1.z); sX[r_dst][x_c + 7] = dev_f32_to_bf16(v1.w);
      } else {
        *reinterpret_cast<uint4*>(&sX[r_dst][x_c]) = make_uint4(0u, 0u, 0u, 0u);
      }
    };
    load_x8(x_ptr0, x_r0);
    load_x8(x_ptr1, x_r0 + 32);

    if (w_valid) {
      decode16(dn_row, k0 + w_c, &sW[w_r][w_c]);
    } else {
      *reinterpret_cast<uint4*>(&sW[w_r][w_c]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sW[w_r][w_c + 8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      const bf16_vec16_t fa0 = ld_bf16_frag16(&sX[wm + row_in_16][ks]);
      const bf16_vec16_t fa1 = ld_bf16_frag16(&sX[wm + 16 + row_in_16][ks]);
      const bf16_vec16_t fb0 = ld_bf16_frag16(&sW[wn + row_in_16][ks]);
      const bf16_vec16_t fb1 = ld_bf16_frag16(&sW[wn + 16 + row_in_16][ks]);
      acc[0][0] = wmma_bf16_16x16x16(fa0, fb0, acc[0][0]);
      acc[0][1] = wmma_bf16_16x16x16(fa0, fb1, acc[0][1]);
      acc[1][0] = wmma_bf16_16x16x16(fa1, fb0, acc[1][0]);
      acc[1][1] = wmma_bf16_16x16x16(fa1, fb1, acc[1][1]);
    }
    __syncthreads();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < D) {
#pragma unroll
      for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = wm + im * 16 + i * 2 + half_off;
          if (gm < cnt) {
            slot_out[static_cast<size_t>(s_tok_slot[gm]) * static_cast<size_t>(D) + gn] = acc[im][in][i];
          }
        }
      }
    }
  }
}

// 4F-wmma128. 128-Token x 64-Output-Row Wave32 WMMA Mix-a W13(SiTU) Kernel (256 threads = 8 waves, BK = 32).
// Reads pre-converted BF16 X (from router's act_bf16) via single uint4 loads (-192 GB/fwd) and writes
// bucket-contiguous BF16 mid_out (-4.8 GB + 100% sequential L2-coalesced writes, zero random scatter!).
template <uint32_t kFmt>
__global__ void __launch_bounds__(256, 2) k_vellum_moe_grouped_w13_situ_wmma128(
    const uint8_t* __restrict__ gu_base,
    size_t gu_expert_stride,
    const uint16_t* __restrict__ X_bf16,
    const ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_token,
    const uint64_t* __restrict__ iq2s_cb,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t D,
    int32_t logical_inter,
    float situ_beta,
    float situ_lb,
    bool interleaved_gu = false) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 32;   // 0, 32, 64, 96 (4 waves along M)
  const int32_t wn = (wave & 1) * 32;    // 0, 32 (2 waves along N)
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;

  __shared__ int32_t s_tok_m[128];
  __shared__ alignas(16) uint16_t sX[128][32 + 8];
  __shared__ alignas(16) uint16_t sWg[64][32 + 8];
  __shared__ alignas(16) uint16_t sWu[64][32 + 8];
  __shared__ alignas(16) uint64_t s_cb2[kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S) ? 1024 : 1];
  __shared__ alignas(16) uint32_t s_cb3[kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S) ? 512 : 1];

  if (tid < cnt) {
    s_tok_m[tid] = bucket_token[tk.bucket_start + tid];
  }
  if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
    for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
    for (int32_t i = tid; i < 512; i += 256) s_cb3[i] = iq3s_cb[i];
  }
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(
      static_cast<VellumQuantFormat>(kFmt), static_cast<size_t>(D));
  const uint8_t* exp_ptr = gu_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;

  auto decode16 = [&](const uint8_t* r, int32_t col, uint16_t* dst16) {
    if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
      dev_decode_iq2s_16_bf16(r, col, s_cb2, dst16);
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
      dev_decode_iq3s_16_bf16(r, col, s_cb3, dst16);
    } else {
      dev_decode_mxfp4_16_bf16(r, col, dst16);
    }
  };

  f32_vec8_t acc_g[2][2]{};
  f32_vec8_t acc_u[2][2]{};
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        acc_g[im][in][i] = 0.0f;
        acc_u[im][in][i] = 0.0f;
      }
    }
  }

  // X loader: 256 threads load 128x32 BF16 (2 single-instruction uint4 copies/thread!).
  const int32_t x_r0 = tid >> 2;         // 0..63
  const int32_t x_c = (tid & 3) << 3;    // 0, 8, 16, 24
  const uint16_t* x_ptr0 = (x_r0 < cnt) ? (X_bf16 + static_cast<size_t>(s_tok_m[x_r0]) * static_cast<size_t>(D)) : nullptr;
  const uint16_t* x_ptr1 = ((x_r0 + 64) < cnt) ? (X_bf16 + static_cast<size_t>(s_tok_m[x_r0 + 64]) * static_cast<size_t>(D)) : nullptr;

  // Weight decoder: warps 0..3 decode contiguous Gate[0..63], warps 4..7 decode contiguous Up[0..63]!
  const int32_t is_up = tid >> 7;
  const int32_t w_r = (tid & 127) >> 1;
  const int32_t w_c = (tid & 1) << 4;
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < logical_inter);
  const size_t w_idx = is_up
                           ? (interleaved_gu ? static_cast<size_t>(2 * gr + 1)
                                             : static_cast<size_t>(logical_inter + gr))
                           : (interleaved_gu ? static_cast<size_t>(2 * gr)
                                             : static_cast<size_t>(gr));
  const uint8_t* cur_blk = w_valid ? (exp_ptr + w_idx * row_bytes) : nullptr;
  uint16_t* w_lds_dst = is_up ? &sWu[w_r][w_c] : &sWg[w_r][w_c];
  const int32_t row_in_16 = lane & 15;

  // Software-pipelined prefetch: overlap next k0+32 X_bf16 (uint4 x 2) and compact 2-VGPR
  // quant-byte loads with all 16 WMMAs of the current k0 slice!
  auto prefetch_w_words = [&](int32_t k_cur, const uint8_t*& blk_ptr, float& d_val,
                              uint32_t& w0, uint32_t& w1) __attribute__((always_inline)) {
    if (!blk_ptr) return;
    if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
      if ((k_cur & 255) == 0) {
        if (k_cur > 0) blk_ptr += quant::kIq2SBlockBytes;
        d_val = dev_f16_to_f32(dev_ld_u16(blk_ptr));
      }
      dev_prefetch_iq2s_16_words(blk_ptr, (k_cur & 255) + w_c, w0, w1);
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
      if ((k_cur & 255) == 0) {
        if (k_cur > 0) blk_ptr += quant::kIq3SBlockBytes;
        d_val = dev_f16_to_f32(dev_ld_u16(blk_ptr));
      }
      dev_prefetch_iq3s_16_words(blk_ptr, (k_cur & 255) + w_c, w0, w1);
    }
  };

  float cur_d = 0.0f;
  uint32_t pf_w0 = 0u, pf_w1 = 0u;
  uint4 pf_x0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x1 = make_uint4(0u, 0u, 0u, 0u);
  const int32_t l0_const = (w_c >> 3) & 2;
  if (0 < D) {
    if (x_ptr0) pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + x_c);
    if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + x_c);
    prefetch_w_words(0, cur_blk, cur_d, pf_w0, pf_w1);
  }

  for (int32_t k0 = 0; k0 < D; k0 += 32) {
    *reinterpret_cast<uint4*>(&sX[x_r0][x_c]) = pf_x0;
    *reinterpret_cast<uint4*>(&sX[x_r0 + 64][x_c]) = pf_x1;

    if (cur_blk) {
      if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
        dev_decode_iq2s_16_bf16_words(pf_w0, pf_w1, cur_d, l0_const, s_cb2, w_lds_dst);
      } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
        dev_decode_iq3s_16_bf16_words(pf_w0, pf_w1, cur_d, (k0 & 255) >> 5, l0_const, s_cb3, w_lds_dst);
      } else {
        dev_decode_mxfp4_16_bf16(cur_blk, k0 + w_c, w_lds_dst);
      }
    } else {
      *reinterpret_cast<uint4*>(w_lds_dst) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(w_lds_dst + 8) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    if (k0 + 32 < D) {
      if (x_ptr0) pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + k0 + 32 + x_c);
      if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + k0 + 32 + x_c);
      prefetch_w_words(k0 + 32, cur_blk, cur_d, pf_w0, pf_w1);
    }

#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      const bf16_vec16_t fa0 = ld_bf16_frag16(&sX[wm + row_in_16][ks]);
      const bf16_vec16_t fa1 = ld_bf16_frag16(&sX[wm + 16 + row_in_16][ks]);
      const bf16_vec16_t fg0 = ld_bf16_frag16(&sWg[wn + row_in_16][ks]);
      const bf16_vec16_t fg1 = ld_bf16_frag16(&sWg[wn + 16 + row_in_16][ks]);
      const bf16_vec16_t fu0 = ld_bf16_frag16(&sWu[wn + row_in_16][ks]);
      const bf16_vec16_t fu1 = ld_bf16_frag16(&sWu[wn + 16 + row_in_16][ks]);
      acc_g[0][0] = wmma_bf16_16x16x16(fa0, fg0, acc_g[0][0]);
      acc_g[0][1] = wmma_bf16_16x16x16(fa0, fg1, acc_g[0][1]);
      acc_g[1][0] = wmma_bf16_16x16x16(fa1, fg0, acc_g[1][0]);
      acc_g[1][1] = wmma_bf16_16x16x16(fa1, fg1, acc_g[1][1]);
      acc_u[0][0] = wmma_bf16_16x16x16(fa0, fu0, acc_u[0][0]);
      acc_u[0][1] = wmma_bf16_16x16x16(fa0, fu1, acc_u[0][1]);
      acc_u[1][0] = wmma_bf16_16x16x16(fa1, fu0, acc_u[1][0]);
      acc_u[1][1] = wmma_bf16_16x16x16(fa1, fu1, acc_u[1][1]);
      __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < logical_inter) {
#pragma unroll
      for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = wm + im * 16 + i * 2 + half_off;
          if (gm < cnt) {
            mid_out_bf16[static_cast<size_t>(tk.bucket_start + gm) *
                             static_cast<size_t>(logical_inter) + gn] =
                dev_f32_to_bf16(situ_f32(acc_g[im][in][i], acc_u[im][in][i], situ_beta, situ_lb));
          }
        }
      }
    }
  }
}

// 4G-wmma128x128. 128-Token x 128-Output-Row Wave32 WMMA Mix-a W2 Kernel (256 threads = 8 waves, BK = 32).
// Reads bucket-contiguous BF16 mid_in via single uint4 loads (-96.6 GB/fwd, 100% sequential L2 coalesced!),
// block-hoisted ISA decode, and writes deterministic BF16 slot_out_bf16 (halves slot_out traffic -29 GB/fwd,
// zero atomic contention!).
template <uint32_t kFmt>
__global__ void __launch_bounds__(256, 2) k_vellum_moe_grouped_w2_wmma128x128(
    const uint8_t* __restrict__ dn_base,
    size_t dn_expert_stride,
    const uint16_t* __restrict__ mid_in_bf16,
    const ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 64;   // 0 or 64
  const int32_t wn = (wave & 3) * 32;    // 0, 32, 64, 96
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;

  __shared__ int32_t s_tok_slot[128];
  __shared__ alignas(16) uint16_t sX[128][32 + 8];
  __shared__ alignas(16) uint16_t sW[128][32 + 8];
  __shared__ alignas(16) uint64_t s_cb2[kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S) ? 1024 : 1];
  __shared__ alignas(16) uint32_t s_cb3[kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S) ? 512 : 1];

  if (tid < cnt) s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
    for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
    for (int32_t i = tid; i < 512; i += 256) s_cb3[i] = iq3s_cb[i];
  }
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(
      static_cast<VellumQuantFormat>(kFmt), static_cast<size_t>(stored_dn_inter));
  const uint8_t* exp_ptr = dn_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;

  f32_vec8_t acc[4][2]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t x_r0 = tid >> 2;         // 0..63
  const int32_t x_c = (tid & 3) << 3;    // 0, 8, 16, 24
  const uint16_t* x_ptr0 = (x_r0 < cnt) ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r0) * static_cast<size_t>(logical_inter)) : nullptr;
  const uint16_t* x_ptr1 = ((x_r0 + 64) < cnt) ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r0 + 64) * static_cast<size_t>(logical_inter)) : nullptr;

  const int32_t w_r = tid >> 1;          // 0..127
  const int32_t w_c = (tid & 1) << 4;    // 0 or 16
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < D);
  const uint8_t* cur_blk = w_valid ? (exp_ptr + static_cast<size_t>(gr) * row_bytes) : nullptr;
  const int32_t row_in_16 = lane & 15;

  // Software-pipelined prefetch: overlap next k0+32 mid_in_bf16 (uint4 x 2) and compact 2-VGPR
  // quant-byte loads with all 16 WMMAs of the current k0 slice!
  auto prefetch_w_words = [&](int32_t k_cur, const uint8_t*& blk_ptr, float& d_val,
                              uint32_t& w0, uint32_t& w1) __attribute__((always_inline)) {
    if (!blk_ptr) return;
    if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
      if ((k_cur & 255) == 0) {
        if (k_cur > 0) blk_ptr += quant::kIq2SBlockBytes;
        d_val = dev_f16_to_f32(dev_ld_u16(blk_ptr));
      }
      dev_prefetch_iq2s_16_words(blk_ptr, (k_cur & 255) + w_c, w0, w1);
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
      if ((k_cur & 255) == 0) {
        if (k_cur > 0) blk_ptr += quant::kIq3SBlockBytes;
        d_val = dev_f16_to_f32(dev_ld_u16(blk_ptr));
      }
      dev_prefetch_iq3s_16_words(blk_ptr, (k_cur & 255) + w_c, w0, w1);
    }
  };

  float cur_d = 0.0f;
  uint32_t pf_w0 = 0u, pf_w1 = 0u;
  uint4 pf_x0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x1 = make_uint4(0u, 0u, 0u, 0u);
  const int32_t l0_const = (w_c >> 3) & 2;
  if (0 < logical_inter) {
    if (x_ptr0) pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + x_c);
    if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + x_c);
    prefetch_w_words(0, cur_blk, cur_d, pf_w0, pf_w1);
  }

  for (int32_t k0 = 0; k0 < logical_inter; k0 += 32) {
    *reinterpret_cast<uint4*>(&sX[x_r0][x_c]) = pf_x0;
    *reinterpret_cast<uint4*>(&sX[x_r0 + 64][x_c]) = pf_x1;

    if (cur_blk) {
      if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
        dev_decode_iq2s_16_bf16_words(pf_w0, pf_w1, cur_d, l0_const, s_cb2, &sW[w_r][w_c]);
      } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
        dev_decode_iq3s_16_bf16_words(pf_w0, pf_w1, cur_d, (k0 & 255) >> 5, l0_const, s_cb3, &sW[w_r][w_c]);
      } else {
        dev_decode_mxfp4_16_bf16(cur_blk, k0 + w_c, &sW[w_r][w_c]);
      }
    } else {
      *reinterpret_cast<uint4*>(&sW[w_r][w_c]) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(&sW[w_r][w_c + 8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    if (k0 + 32 < logical_inter) {
      if (x_ptr0) pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + k0 + 32 + x_c);
      if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + k0 + 32 + x_c);
      prefetch_w_words(k0 + 32, cur_blk, cur_d, pf_w0, pf_w1);
    }

#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      const bf16_vec16_t fb0 = ld_bf16_frag16(&sW[wn + row_in_16][ks]);
      const bf16_vec16_t fb1 = ld_bf16_frag16(&sW[wn + 16 + row_in_16][ks]);
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        const bf16_vec16_t fa = ld_bf16_frag16(&sX[wm + im * 16 + row_in_16][ks]);
        acc[im][0] = wmma_bf16_16x16x16(fa, fb0, acc[im][0]);
        acc[im][1] = wmma_bf16_16x16x16(fa, fb1, acc[im][1]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
  }

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < D) {
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = wm + im * 16 + i * 2 + half_off;
          if (gm < cnt) {
            slot_out_bf16[static_cast<size_t>(s_tok_slot[gm]) * static_cast<size_t>(D) + gn] =
                dev_f32_to_bf16(acc[im][in][i]);
          }
        }
      }
    }
  }
}

// 4H-bf16. Vectorized uint4 (8 BF16s/load) Top-K Expert Output Reduction:
// Halves slot_out read bandwidth vs FP32 (-29 GB/fwd at M=8192) with deterministic ordering!
__global__ void __launch_bounds__(256) k_vellum_moe_weighted_reduce_bf16(
    const uint16_t* __restrict__ slot_out_bf16,
    const float* __restrict__ topk_weights,
    float* __restrict__ Y,
    int32_t M,
    int32_t D,
    int32_t top_k) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M) return;
  if ((D & 7) == 0) {
    const int32_t d8 = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    const int32_t D8 = D >> 3;
    if (d8 >= D8) return;
    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int32_t k = 0; k < top_k; ++k) {
      const int32_t slot = m * top_k + k;
      const float w = topk_weights[slot];
      const uint4 v = reinterpret_cast<const uint4*>(
          slot_out_bf16 + static_cast<size_t>(slot) * static_cast<size_t>(D))[d8];
      a0.x = fmaf(w, dev_bf16_to_f32(static_cast<uint16_t>(v.x & 0xffffu)), a0.x);
      a0.y = fmaf(w, dev_bf16_to_f32(static_cast<uint16_t>(v.x >> 16u)), a0.y);
      a0.z = fmaf(w, dev_bf16_to_f32(static_cast<uint16_t>(v.y & 0xffffu)), a0.z);
      a0.w = fmaf(w, dev_bf16_to_f32(static_cast<uint16_t>(v.y >> 16u)), a0.w);
      a1.x = fmaf(w, dev_bf16_to_f32(static_cast<uint16_t>(v.z & 0xffffu)), a1.x);
      a1.y = fmaf(w, dev_bf16_to_f32(static_cast<uint16_t>(v.z >> 16u)), a1.y);
      a1.z = fmaf(w, dev_bf16_to_f32(static_cast<uint16_t>(v.w & 0xffffu)), a1.z);
      a1.w = fmaf(w, dev_bf16_to_f32(static_cast<uint16_t>(v.w >> 16u)), a1.w);
    }
    float4* dst4 = reinterpret_cast<float4*>(Y + static_cast<size_t>(m) * static_cast<size_t>(D));
    dst4[d8 * 2 + 0] = a0;
    dst4[d8 * 2 + 1] = a1;
    return;
  }
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (d >= D) return;
  float acc = 0.0f;
  for (int32_t k = 0; k < top_k; ++k) {
    const int32_t slot = m * top_k + k;
    acc += topk_weights[slot] *
           dev_bf16_to_f32(slot_out_bf16[static_cast<size_t>(slot) * static_cast<size_t>(D) + d]);
  }
  Y[static_cast<size_t>(m) * static_cast<size_t>(D) + d] = acc;
}

// 4H. Weighted Top-K Expert Output Reduction: Y[m, d] = sum_{k=0..top_k-1} w[m, k] * slot_out[m*K+k, d].
__global__ void __launch_bounds__(256) k_vellum_moe_weighted_reduce(
    const float* __restrict__ slot_out,
    const float* __restrict__ topk_weights,
    float* __restrict__ Y,
    int32_t M,
    int32_t D,
    int32_t top_k) {
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M) return;
  if ((D & 3) == 0) {
    const int32_t d4 = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    const int32_t D4 = D >> 2;
    if (d4 >= D4) return;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int32_t k = 0; k < top_k; ++k) {
      const int32_t slot = m * top_k + k;
      const float w = topk_weights[slot];
      const float4 v = reinterpret_cast<const float4*>(
          slot_out + static_cast<size_t>(slot) * static_cast<size_t>(D))[d4];
      acc.x = fmaf(w, v.x, acc.x);
      acc.y = fmaf(w, v.y, acc.y);
      acc.z = fmaf(w, v.z, acc.z);
      acc.w = fmaf(w, v.w, acc.w);
    }
    reinterpret_cast<float4*>(Y + static_cast<size_t>(m) * static_cast<size_t>(D))[d4] = acc;
    return;
  }
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (d >= D) return;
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
