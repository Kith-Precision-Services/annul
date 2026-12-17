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
#include "kps/keel/turboquant_kv.hpp"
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

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
#include "kps/keel/gpu_compat.hpp"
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

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)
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
#if (defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)) || defined(__CUDA_ARCH__)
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
#if (defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)) || defined(__CUDA_ARCH__)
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

// Y[m, n] = bias[n] + sum_k bf16(dequant_q8_0(W_q8[n, k])) * bf16(X_bf16[m, k])
inline bool host_q8_0_bf16_linear(
    const uint8_t* W_q8,
    const uint16_t* X_bf16,
    const float* bias,
    float* Y,
    int32_t M,
    int32_t N,
    int32_t K) noexcept {
  if (K <= 0 || (static_cast<size_t>(K) % quant::kQ8_0BlockElems) != 0) return false;
  const size_t nblk = static_cast<size_t>(K) / quant::kQ8_0BlockElems;
  const size_t row_bytes = nblk * quant::kQ8_0BlockBytes;
  for (int32_t m = 0; m < M; ++m) {
    const uint16_t* x_row = X_bf16 + static_cast<size_t>(m) * static_cast<size_t>(K);
    float* y_row = Y + static_cast<size_t>(m) * static_cast<size_t>(N);
    for (int32_t n = 0; n < N; ++n) {
      const uint8_t* w_row = W_q8 + static_cast<size_t>(n) * row_bytes;
      float acc = bias ? bias[n] : 0.0f;
      for (size_t b = 0; b < nblk; ++b) {
        const uint8_t* blk = w_row + b * quant::kQ8_0BlockBytes;
        const float d = quant::f16_to_f32(quant::load_le16(blk));
        const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const uint16_t* xb = x_row + b * quant::kQ8_0BlockElems;
        for (size_t i = 0; i < quant::kQ8_0BlockElems; ++i) {
          const float w_bf16 = quant::bf16_to_f32(quant::f32_to_bf16(d * static_cast<float>(qs[i])));
          acc += w_bf16 * quant::bf16_to_f32(xb[i]);
        }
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
  std::span<const uint64_t, quant::kIq2XxsCodebookSize> iq2xxs_cb =
      quant::gguf_iq2xxs_format_codebook();
};

inline bool host_decode_quant_row(
    VellumQuantFormat fmt,
    const uint8_t* row_src,
    float* dst,
    size_t stored_cols,
    std::span<const uint64_t, quant::kIq2SCodebookSize> iq2s_cb,
    std::span<const uint32_t, quant::kIq3SCodebookSize> iq3s_cb,
    std::span<const uint64_t, quant::kIq2XxsCodebookSize> iq2xxs_cb =
        quant::gguf_iq2xxs_format_codebook()) noexcept {
  switch (fmt) {
    case VellumQuantFormat::IQ2_XXS:
      return quant::dequant_iq2_xxs_row(row_src, dst, stored_cols, iq2xxs_cb);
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
                                 layer.iq2s_cb, layer.iq3s_cb, layer.iq2xxs_cb)) {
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
                                 layer.iq2s_cb, layer.iq3s_cb, layer.iq2xxs_cb)) {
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
                                 layer.iq2s_cb, layer.iq3s_cb, layer.iq2xxs_cb)) {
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

struct FusedQ8Slabs6 {
  const uint8_t* w[6];
  float* y[6];
  int32_t n[6];
  int32_t off[7];  // prefix sum of n[0..5] (either row count or N-tile count)
};
static_assert(std::is_trivially_copyable_v<FusedQ8Slabs6>);
}  // namespace hip_kernels

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__CUDACC__)

namespace hip_kernels {

using fp16_t = kps::keel::gpu_compat::fp16_t;
using bf16_vec16_t = kps::keel::gpu_compat::bf16_vec16_t;
using fp16_vec16_t = kps::keel::gpu_compat::fp16_vec16_t;
using f32_vec8_t = kps::keel::gpu_compat::f32_vec8_t;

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
  uint16_t v;
  __builtin_memcpy(&v, p, sizeof(v));
  return v;
}

__device__ __forceinline__ uint16_t dev_ld_aligned_u16(const uint8_t* p) noexcept {
  return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ uint32_t dev_ld_u32(const uint8_t* p) noexcept {
  uint32_t v;
  __builtin_memcpy(&v, p, sizeof(v));
  return v;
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

// Wave32 RDNA3 / RDNA3.5 (gfx11xx) 16x16x16 BF16->FP32 WMMA primitive.
__device__ __forceinline__ f32_vec8_t wmma_bf16_16x16x16(
    bf16_vec16_t a, bf16_vec16_t b, f32_vec8_t c) noexcept {
#if ANNUL_HAS_WMMA_W32
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
  (void)a;
  (void)b;
  return c;
#endif
}

// Wave32 RDNA3 / RDNA3.5 (gfx11xx) + Ampere (sm_86) 16x16x16 FP16->FP32 WMMA primitive.
__device__ __forceinline__ f32_vec8_t wmma_f16_16x16x16(
    fp16_vec16_t a, fp16_vec16_t b, f32_vec8_t c) noexcept {
#if ANNUL_HAS_WMMA_W32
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
#if defined(__CUDACC__)
      const auto fa0 = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], kBk + 8, wm, ks, lane);
      const auto fa1 = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], kBk + 8, wm + 16, ks, lane);
      const auto fb0 = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], kBk + 8, wn, ks, lane);
      const auto fb1 = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], kBk + 8, wn + 16, ks, lane);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fb0, acc[0][0]);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fb1, acc[0][1]);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fb0, acc[1][0]);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fb1, acc[1][1]);
#else
      const bf16_vec16_t fa0 = ld_bf16_frag16(&sX[wm + row_in_16][ks]);
      const bf16_vec16_t fa1 = ld_bf16_frag16(&sX[wm + 16 + row_in_16][ks]);
      const bf16_vec16_t fb0 = ld_bf16_frag16(&sW[wn + row_in_16][ks]);
      const bf16_vec16_t fb1 = ld_bf16_frag16(&sW[wn + 16 + row_in_16][ks]);
      acc[0][0] = wmma_bf16_16x16x16(fa0, fb0, acc[0][0]);
      acc[0][1] = wmma_bf16_16x16x16(fa0, fb1, acc[0][1]);
      acc[1][0] = wmma_bf16_16x16x16(fa1, fb0, acc[1][0]);
      acc[1][1] = wmma_bf16_16x16x16(fa1, fb1, acc[1][1]);
#endif
    }
    __syncthreads();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
    for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = tile_m + wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (gm < M && gn < N) {
          const float b_val = bias ? bias[gn] : 0.0f;
          Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in].v[i] + b_val;
        }
      }
    }
  }
#else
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
#endif
}

// 4A3. High-Throughput 128x128 Wave32 BF16 WMMA Prefill GEMM (256 threads = 8 waves, BK=32).
// Each of 8 waves (2 along M x 4 along N) computes a 64x32 sub-tile (4x2 WMMA 16x16x16),
// halving both X and W global reads vs 64x64 with 20 KB LDS!
// Grid: (ceil(N/128), ceil(M/128), 1), Block: 256. Requires (K & 7) == 0.
__device__ __forceinline__ void lds_wg_barrier() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
  __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
  __syncthreads();
#endif
}

__device__ __forceinline__ bf16_vec16_t ld_bf16_frag16_2x8(const uint16_t* p0, const uint16_t* p1) noexcept {
  const uint4 a = *reinterpret_cast<const uint4*>(p0);
  const uint4 b = *reinterpret_cast<const uint4*>(p1);
  uint32_t tmp[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  bf16_vec16_t out;
  __builtin_memcpy(&out, tmp, sizeof(out));
  return out;
}

__device__ __forceinline__ int32_t dev_swiz32(int32_t row, int32_t col) noexcept {
  return col ^ ((row & 6) << 2);
}

__device__ __forceinline__ bf16_vec16_t ld_bf16_frag16_swiz32(
    const uint16_t (*arr)[32],
    int32_t r,
    int32_t ks) noexcept {
  bf16_vec16_t frag{};
  const uint4 lo = *reinterpret_cast<const uint4*>(&arr[r][dev_swiz32(r, ks)]);
  const uint4 hi = *reinterpret_cast<const uint4*>(&arr[r][dev_swiz32(r, ks + 8)]);
  __builtin_memcpy(&frag, &lo, 16);
  __builtin_memcpy(reinterpret_cast<char*>(&frag) + 16, &hi, 16);
  return frag;
}

__global__ void __launch_bounds__(256, 2) k_vellum_bf16_wmma_gemm_128x128(
    const uint16_t* __restrict__ W_bf16,
    const uint16_t* __restrict__ X_bf16,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  constexpr int32_t kBm = 128;
  constexpr int32_t kBn = 128;
  constexpr int32_t kBk = 64;

  __shared__ alignas(16) uint16_t sX[kBm][kBk];
  __shared__ alignas(16) uint16_t sW[kBn][kBk];

  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * kBn;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 32;

  f32_vec8_t acc[4][2];
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t ld_r0 = tid >> 3;        // 0..31 (4 chunks of 32 rows)
  const int32_t ld_c = (tid & 7) << 3;   // 0, 8, 16, 24, 32, 40, 48, 56
  const int32_t swz0 = ld_c ^ ((ld_r0 & 7) << 3);
  const int32_t row_in_16 = lane & 15;
  const int32_t row_swz = (row_in_16 & 7) << 3;

  auto run_k_tile = [&]() __attribute__((always_inline)) {
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const auto fb0 = kps::keel::gpu_compat::ld_ampere_b_swiz64(sW, wn, ks, lane);
      const auto fb1 = kps::keel::gpu_compat::ld_ampere_b_swiz64(sW, wn + 16, ks, lane);
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        const auto fa = kps::keel::gpu_compat::ld_ampere_a_swiz64(sX, wm + im * 16, ks, lane);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb0, acc[im][0]);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb1, acc[im][1]);
      }
    }
#else
#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const int32_t ks0 = ks ^ row_swz;
      const int32_t ks1 = (ks + 8) ^ row_swz;
      const bf16_vec16_t fb0 = ld_bf16_frag16_2x8(&sW[wn + row_in_16][ks0], &sW[wn + row_in_16][ks1]);
      const bf16_vec16_t fb1 = ld_bf16_frag16_2x8(&sW[wn + 16 + row_in_16][ks0], &sW[wn + 16 + row_in_16][ks1]);
#pragma unroll
      for (int32_t im = 0; im < 4; im += 2) {
        const bf16_vec16_t fa0 = ld_bf16_frag16_2x8(&sX[wm + im * 16 + row_in_16][ks0], &sX[wm + im * 16 + row_in_16][ks1]);
        const bf16_vec16_t fa1 = ld_bf16_frag16_2x8(&sX[wm + (im + 1) * 16 + row_in_16][ks0], &sX[wm + (im + 1) * 16 + row_in_16][ks1]);
        acc[im][0] = wmma_bf16_16x16x16(fa0, fb0, acc[im][0]);
        acc[im][1] = wmma_bf16_16x16x16(fa0, fb1, acc[im][1]);
        acc[im + 1][0] = wmma_bf16_16x16x16(fa1, fb0, acc[im + 1][0]);
        acc[im + 1][1] = wmma_bf16_16x16x16(fa1, fb1, acc[im + 1][1]);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
#endif
  };

  if (tile_m + kBm <= M && tile_n + kBn <= N && (K & 63) == 0 && K >= kBk) {
    const size_t step32 = static_cast<size_t>(32) * static_cast<size_t>(K);
    const size_t step64 = step32 * 2u;
    const size_t step96 = step32 * 3u;
    const uint16_t* x_p = X_bf16 + static_cast<size_t>(tile_m + ld_r0) * static_cast<size_t>(K) + ld_c;
    const uint16_t* w_p = W_bf16 + static_cast<size_t>(tile_n + ld_r0) * static_cast<size_t>(K) + ld_c;
    uint4 px0 = *reinterpret_cast<const uint4*>(x_p);
    uint4 px1 = *reinterpret_cast<const uint4*>(x_p + step32);
    uint4 px2 = *reinterpret_cast<const uint4*>(x_p + step64);
    uint4 px3 = *reinterpret_cast<const uint4*>(x_p + step96);
    uint4 pw0 = *reinterpret_cast<const uint4*>(w_p);
    uint4 pw1 = *reinterpret_cast<const uint4*>(w_p + step32);
    uint4 pw2 = *reinterpret_cast<const uint4*>(w_p + step64);
    uint4 pw3 = *reinterpret_cast<const uint4*>(w_p + step96);

    for (int32_t k0 = kBk; k0 < K; k0 += kBk) {
      *reinterpret_cast<uint4*>(&sX[ld_r0][swz0]) = px0;
      *reinterpret_cast<uint4*>(&sX[ld_r0 + 32][swz0]) = px1;
      *reinterpret_cast<uint4*>(&sX[ld_r0 + 64][swz0]) = px2;
      *reinterpret_cast<uint4*>(&sX[ld_r0 + 96][swz0]) = px3;
      *reinterpret_cast<uint4*>(&sW[ld_r0][swz0]) = pw0;
      *reinterpret_cast<uint4*>(&sW[ld_r0 + 32][swz0]) = pw1;
      *reinterpret_cast<uint4*>(&sW[ld_r0 + 64][swz0]) = pw2;
      *reinterpret_cast<uint4*>(&sW[ld_r0 + 96][swz0]) = pw3;
      lds_wg_barrier();

      x_p += kBk;
      w_p += kBk;
      px0 = *reinterpret_cast<const uint4*>(x_p);
      px1 = *reinterpret_cast<const uint4*>(x_p + step32);
      px2 = *reinterpret_cast<const uint4*>(x_p + step64);
      px3 = *reinterpret_cast<const uint4*>(x_p + step96);
      pw0 = *reinterpret_cast<const uint4*>(w_p);
      pw1 = *reinterpret_cast<const uint4*>(w_p + step32);
      pw2 = *reinterpret_cast<const uint4*>(w_p + step64);
      pw3 = *reinterpret_cast<const uint4*>(w_p + step96);

      run_k_tile();
      lds_wg_barrier();
    }

    *reinterpret_cast<uint4*>(&sX[ld_r0][swz0]) = px0;
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 32][swz0]) = px1;
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 64][swz0]) = px2;
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 96][swz0]) = px3;
    *reinterpret_cast<uint4*>(&sW[ld_r0][swz0]) = pw0;
    *reinterpret_cast<uint4*>(&sW[ld_r0 + 32][swz0]) = pw1;
    *reinterpret_cast<uint4*>(&sW[ld_r0 + 64][swz0]) = pw2;
    *reinterpret_cast<uint4*>(&sW[ld_r0 + 96][swz0]) = pw3;
    lds_wg_barrier();
    run_k_tile();

#if defined(__CUDACC__)
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = tile_m + wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
          const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
          Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in][i] + (bias ? bias[gn] : 0.0f);
        }
      }
    }
#else
    const int32_t col = lane & 15;
    const int32_t half_off = lane >> 4;
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
      const int32_t gn = tile_n + wn + in * 16 + col;
      const float b_val = bias ? bias[gn] : 0.0f;
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = tile_m + wm + im * 16 + i * 2 + half_off;
          Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in][i] + b_val;
        }
      }
    }
#endif
    return;
  }

  const bool warp_active = (tile_m + wm < M) && (tile_n + wn < N);
  auto load_x = [&](int32_t r_off, int32_t k_base) -> uint4 {
    const int32_t gm = tile_m + ld_r0 + r_off;
    return (gm < M && k_base + ld_c + 8 <= K)
               ? *reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(K) + ld_c + k_base)
               : make_uint4(0u, 0u, 0u, 0u);
  };
  auto load_w = [&](int32_t r_off, int32_t k_base) -> uint4 {
    const int32_t gn = tile_n + ld_r0 + r_off;
    return (gn < N && k_base + ld_c + 8 <= K)
               ? *reinterpret_cast<const uint4*>(W_bf16 + static_cast<size_t>(gn) * static_cast<size_t>(K) + ld_c + k_base)
               : make_uint4(0u, 0u, 0u, 0u);
  };

  for (int32_t k0 = 0; k0 < K; k0 += kBk) {
    *reinterpret_cast<uint4*>(&sX[ld_r0][swz0]) = load_x(0, k0);
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 32][swz0]) = load_x(32, k0);
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 64][swz0]) = load_x(64, k0);
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 96][swz0]) = load_x(96, k0);
    *reinterpret_cast<uint4*>(&sW[ld_r0][swz0]) = load_w(0, k0);
    *reinterpret_cast<uint4*>(&sW[ld_r0 + 32][swz0]) = load_w(32, k0);
    *reinterpret_cast<uint4*>(&sW[ld_r0 + 64][swz0]) = load_w(64, k0);
    *reinterpret_cast<uint4*>(&sW[ld_r0 + 96][swz0]) = load_w(96, k0);
    lds_wg_barrier();
    if (warp_active) run_k_tile();
    lds_wg_barrier();
  }

  if (warp_active) {
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = tile_m + wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
          const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
          if (gm < M && gn < N) {
            Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in][i] + (bias ? bias[gn] : 0.0f);
          }
        }
      }
    }
#else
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
#endif
  }
}

// 4A4. Fused Multi-Slab 128x128 Wave32 BF16 WMMA Prefill GEMM with L2-Resident 2D Super-Tiling.
// Runs up to 6 projections sharing one X_bf16 (e.g., Q + Gate + Rel + Sink + K + V) in ONE AQL
// launch! Uses kGroupN=28 (~16.1 MB of W <= 32 MB L2/MALL) with n_tile varying fastest per m_tile:
// every W tile stays 100% resident in L2 (read 1.0x!) while each m_tile of X is reused 28x in L2!
// Grid: (n_m_tiles * min(28, total_n_tiles), ceil(total_n_tiles / 28), 1), Block: 256.
// slabs.off[s] = cumulative 128-col N-tile count; slabs.n[s] = slab output columns.

__global__ void __launch_bounds__(256, 2) k_vellum_bf16_wmma_gemm_128x128_fused6(
    FusedGemvSlabs6 slabs,
    const uint16_t* __restrict__ X_bf16,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  constexpr int32_t kBm = 128;
  constexpr int32_t kBn = 128;
  constexpr int32_t kBk = 64;

  const int32_t n_m_tiles = (M + kBm - 1) / kBm;
  const int32_t total_n_tiles = slabs.off[n_slabs];
  const int32_t n_groups = (total_n_tiles + 33) / 34;
  const int32_t group_n = (total_n_tiles + n_groups - 1) / n_groups;
  const int32_t gn_start = static_cast<int32_t>(blockIdx.y) * group_n;
  const int32_t gn_rem = total_n_tiles - gn_start;
  const int32_t gn_len = (gn_rem < group_n) ? gn_rem : group_n;
  const int32_t lin = static_cast<int32_t>(blockIdx.x);
  if (gn_len <= 0 || lin >= n_m_tiles * gn_len) return;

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

  __shared__ alignas(16) uint16_t sX[kBm][kBk];
  __shared__ alignas(16) uint16_t sW[kBn][kBk];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 32;

  f32_vec8_t acc[4][2];
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t ld_r0 = tid >> 3;        // 0..31 (4 chunks of 32 rows)
  const int32_t ld_c = (tid & 7) << 3;   // 0, 8, 16, 24, 32, 40, 48, 56
  const int32_t swz0 = ld_c ^ ((ld_r0 & 7) << 3);
  const int32_t row_in_16 = lane & 15;
  const int32_t row_swz = (row_in_16 & 7) << 3;

  auto run_k_tile = [&]() __attribute__((always_inline)) {
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const auto fb0 = kps::keel::gpu_compat::ld_ampere_b_swiz64(sW, wn, ks, lane);
      const auto fb1 = kps::keel::gpu_compat::ld_ampere_b_swiz64(sW, wn + 16, ks, lane);
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        const auto fa = kps::keel::gpu_compat::ld_ampere_a_swiz64(sX, wm + im * 16, ks, lane);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb0, acc[im][0]);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb1, acc[im][1]);
      }
    }
#else
#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const int32_t ks0 = ks ^ row_swz;
      const int32_t ks1 = (ks + 8) ^ row_swz;
      const bf16_vec16_t fb0 = ld_bf16_frag16_2x8(&sW[wn + row_in_16][ks0], &sW[wn + row_in_16][ks1]);
      const bf16_vec16_t fb1 = ld_bf16_frag16_2x8(&sW[wn + 16 + row_in_16][ks0], &sW[wn + 16 + row_in_16][ks1]);
#pragma unroll
      for (int32_t im = 0; im < 4; im += 2) {
        const bf16_vec16_t fa0 = ld_bf16_frag16_2x8(&sX[wm + im * 16 + row_in_16][ks0], &sX[wm + im * 16 + row_in_16][ks1]);
        const bf16_vec16_t fa1 = ld_bf16_frag16_2x8(&sX[wm + (im + 1) * 16 + row_in_16][ks0], &sX[wm + (im + 1) * 16 + row_in_16][ks1]);
        acc[im][0] = wmma_bf16_16x16x16(fa0, fb0, acc[im][0]);
        acc[im][1] = wmma_bf16_16x16x16(fa0, fb1, acc[im][1]);
        acc[im + 1][0] = wmma_bf16_16x16x16(fa1, fb0, acc[im + 1][0]);
        acc[im + 1][1] = wmma_bf16_16x16x16(fa1, fb1, acc[im + 1][1]);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
#endif
  };

  if (tile_m + kBm <= M && tile_n + kBn <= N && (K & 63) == 0 && K >= kBk) {
    const size_t step32 = static_cast<size_t>(32) * static_cast<size_t>(K);
    const size_t step64 = step32 * 2u;
    const size_t step96 = step32 * 3u;
    const uint16_t* x_p = X_bf16 + static_cast<size_t>(tile_m + ld_r0) * static_cast<size_t>(K) + ld_c;
    const uint16_t* w_p = W_bf16 + static_cast<size_t>(tile_n + ld_r0) * static_cast<size_t>(K) + ld_c;
    uint4 px0 = *reinterpret_cast<const uint4*>(x_p);
    uint4 px1 = *reinterpret_cast<const uint4*>(x_p + step32);
    uint4 px2 = *reinterpret_cast<const uint4*>(x_p + step64);
    uint4 px3 = *reinterpret_cast<const uint4*>(x_p + step96);
    uint4 pw0 = *reinterpret_cast<const uint4*>(w_p);
    uint4 pw1 = *reinterpret_cast<const uint4*>(w_p + step32);
    uint4 pw2 = *reinterpret_cast<const uint4*>(w_p + step64);
    uint4 pw3 = *reinterpret_cast<const uint4*>(w_p + step96);

    for (int32_t k0 = kBk; k0 < K; k0 += kBk) {
      *reinterpret_cast<uint4*>(&sX[ld_r0][swz0]) = px0;
      *reinterpret_cast<uint4*>(&sX[ld_r0 + 32][swz0]) = px1;
      *reinterpret_cast<uint4*>(&sX[ld_r0 + 64][swz0]) = px2;
      *reinterpret_cast<uint4*>(&sX[ld_r0 + 96][swz0]) = px3;
      *reinterpret_cast<uint4*>(&sW[ld_r0][swz0]) = pw0;
      *reinterpret_cast<uint4*>(&sW[ld_r0 + 32][swz0]) = pw1;
      *reinterpret_cast<uint4*>(&sW[ld_r0 + 64][swz0]) = pw2;
      *reinterpret_cast<uint4*>(&sW[ld_r0 + 96][swz0]) = pw3;
      lds_wg_barrier();

      x_p += kBk;
      w_p += kBk;
      px0 = *reinterpret_cast<const uint4*>(x_p);
      px1 = *reinterpret_cast<const uint4*>(x_p + step32);
      px2 = *reinterpret_cast<const uint4*>(x_p + step64);
      px3 = *reinterpret_cast<const uint4*>(x_p + step96);
      pw0 = *reinterpret_cast<const uint4*>(w_p);
      pw1 = *reinterpret_cast<const uint4*>(w_p + step32);
      pw2 = *reinterpret_cast<const uint4*>(w_p + step64);
      pw3 = *reinterpret_cast<const uint4*>(w_p + step96);

      run_k_tile();
      lds_wg_barrier();
    }

    *reinterpret_cast<uint4*>(&sX[ld_r0][swz0]) = px0;
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 32][swz0]) = px1;
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 64][swz0]) = px2;
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 96][swz0]) = px3;
    *reinterpret_cast<uint4*>(&sW[ld_r0][swz0]) = pw0;
    *reinterpret_cast<uint4*>(&sW[ld_r0 + 32][swz0]) = pw1;
    *reinterpret_cast<uint4*>(&sW[ld_r0 + 64][swz0]) = pw2;
    *reinterpret_cast<uint4*>(&sW[ld_r0 + 96][swz0]) = pw3;
    lds_wg_barrier();
    run_k_tile();

#if defined(__CUDACC__)
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = tile_m + wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
          const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
          Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in][i];
        }
      }
    }
#else
    const int32_t col = lane & 15;
    const int32_t half_off = lane >> 4;
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
      const int32_t gn = tile_n + wn + in * 16 + col;
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = tile_m + wm + im * 16 + i * 2 + half_off;
          Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in][i];
        }
      }
    }
#endif
    return;
  }

  const bool warp_active = (tile_m + wm < M) && (tile_n + wn < N);
  auto load_x = [&](int32_t r_off, int32_t k_base) -> uint4 {
    const int32_t gm = tile_m + ld_r0 + r_off;
    return (gm < M && k_base + ld_c + 8 <= K)
               ? *reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(K) + ld_c + k_base)
               : make_uint4(0u, 0u, 0u, 0u);
  };
  auto load_w = [&](int32_t r_off, int32_t k_base) -> uint4 {
    const int32_t gn = tile_n + ld_r0 + r_off;
    return (gn < N && k_base + ld_c + 8 <= K)
               ? *reinterpret_cast<const uint4*>(W_bf16 + static_cast<size_t>(gn) * static_cast<size_t>(K) + ld_c + k_base)
               : make_uint4(0u, 0u, 0u, 0u);
  };

  for (int32_t k0 = 0; k0 < K; k0 += kBk) {
    *reinterpret_cast<uint4*>(&sX[ld_r0][swz0]) = load_x(0, k0);
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 32][swz0]) = load_x(32, k0);
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 64][swz0]) = load_x(64, k0);
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 96][swz0]) = load_x(96, k0);
    *reinterpret_cast<uint4*>(&sW[ld_r0][swz0]) = load_w(0, k0);
    *reinterpret_cast<uint4*>(&sW[ld_r0 + 32][swz0]) = load_w(32, k0);
    *reinterpret_cast<uint4*>(&sW[ld_r0 + 64][swz0]) = load_w(64, k0);
    *reinterpret_cast<uint4*>(&sW[ld_r0 + 96][swz0]) = load_w(96, k0);
    lds_wg_barrier();
    if (warp_active) run_k_tile();
    lds_wg_barrier();
  }

  if (warp_active) {
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = tile_m + wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
          const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
          if (gm < M && gn < N) {
            Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in][i];
          }
        }
      }
    }
#else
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
#endif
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
#if defined(__CUDACC__)
      const auto fb = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], kBk + 8, wn, ks, lane);
      const auto fa0 = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], kBk + 8, 0, ks, lane);
      const auto fa1 = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], kBk + 8, 16, ks, lane);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fb, acc0);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fb, acc1);
#else
      const bf16_vec16_t fb = ld_bf16_frag16(&sW[wn + row_in_16][ks]);
      const bf16_vec16_t fa0 = ld_bf16_frag16(&sX[row_in_16][ks]);
      const bf16_vec16_t fa1 = ld_bf16_frag16(&sX[16 + row_in_16][ks]);
      acc0 = wmma_bf16_16x16x16(fa0, fb, acc0);
      acc1 = wmma_bf16_16x16x16(fa1, fb, acc1);
#endif
    }
    __syncthreads();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t gm0 = tile_m + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
    const int32_t gm1 = gm0 + 16;
    const int32_t gn = tile_n + wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
    if (gn < N) {
      const float b_val = (n_slabs == 1 && single_bias) ? single_bias[gn] : 0.0f;
      if (gm0 < M) Y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn] = acc0.v[i] + b_val;
      if (gm1 < M) Y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn] = acc1.v[i] + b_val;
    }
  }
#else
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
#endif
}

// 4A6. Low-M (M=17..64) High-Grid-Saturation 32x32 Wave32 BF16 WMMA Fused6 GEMM
// (128 threads = 4 warps, 5.12 KB LDS -> 4 WGs/CU!).
// Doubles W_o WGs (18 -> 72) and QKV WGs (68 -> 269) to saturate all 40 CUs!
// Grid: (total_n_tiles_32, ceil(M / 32), 1), Block: 128. Requires (K & 7) == 0.
__global__ void __launch_bounds__(128) k_vellum_bf16_wmma_gemm_32x32_fused6(
    FusedGemvSlabs6 slabs,
    const uint16_t* __restrict__ X_bf16,
    const float* __restrict__ single_bias,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 32;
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

  __shared__ alignas(16) uint16_t sX[kBm][kBk + 8];
  __shared__ alignas(16) uint16_t sW[kBn][kBk + 8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;  // 0 or 16
  const int32_t wn = (wave & 1) * 16;   // 0 or 16
  const int32_t row_in_16 = lane & 15;

  f32_vec8_t acc{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) acc[i] = 0.0f;

  const int32_t ld_r = tid >> 2;        // 0..31
  const int32_t ld_c = (tid & 3) << 3;  // 0, 8, 16, 24
  const int32_t gm_x = tile_m + ld_r;
  const int32_t gn_w = tile_n + ld_r;
  const uint16_t* x_ptr = (gm_x < M) ? (X_bf16 + static_cast<size_t>(gm_x) * static_cast<size_t>(K) + ld_c) : nullptr;
  const uint16_t* w_ptr = (gn_w < N) ? (W_bf16 + static_cast<size_t>(gn_w) * static_cast<size_t>(K) + ld_c) : nullptr;

  auto prefetch_tile = [&](int32_t k_base, uint4& px, uint4& pw) __attribute__((always_inline)) {
    const bool k_ok = (k_base + ld_c + 8 <= K);
    px = (x_ptr && k_ok) ? *reinterpret_cast<const uint4*>(x_ptr + k_base) : make_uint4(0u, 0u, 0u, 0u);
    pw = (w_ptr && k_ok) ? *reinterpret_cast<const uint4*>(w_ptr + k_base) : make_uint4(0u, 0u, 0u, 0u);
  };

  uint4 px{}, pw{};
  if (0 < K) prefetch_tile(0, px, pw);

  for (int32_t k0 = 0; k0 < K; k0 += kBk) {
    *reinterpret_cast<uint4*>(&sX[ld_r][ld_c]) = px;
    *reinterpret_cast<uint4*>(&sW[ld_r][ld_c]) = pw;
    __syncthreads();

    if (k0 + kBk < K) prefetch_tile(k0 + kBk, px, pw);

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
#if defined(__CUDACC__)
      const auto fa = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], kBk + 8, wm, ks, lane);
      const auto fb = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], kBk + 8, wn, ks, lane);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb, acc);
#else
      const bf16_vec16_t fa = ld_bf16_frag16(&sX[wm + row_in_16][ks]);
      const bf16_vec16_t fb = ld_bf16_frag16(&sW[wn + row_in_16][ks]);
      acc = wmma_bf16_16x16x16(fa, fb, acc);
#endif
    }
    __syncthreads();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t gm = tile_m + wm + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
    const int32_t gn = tile_n + wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
    if (gm < M && gn < N) {
      const float b_val = (n_slabs == 1 && single_bias) ? single_bias[gn] : 0.0f;
      Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc.v[i] + b_val;
    }
  }
#else
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = tile_n + wn + col;
  if (gn < N) {
    const float b_val = (n_slabs == 1 && single_bias) ? single_bias[gn] : 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = tile_m + wm + i * 2 + half_off;
      if (gm < M) Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[i] + b_val;
    }
  }
#endif
}

// 4A6b. Split-K 32x32 Wave32 BF16 WMMA Fused6 GEMM for low-M narrow-N projections (e.g. w_o at M=17..32).
// Launches k_splits along blockIdx.z so 72 -> 288 WGs saturate all 40 CUs at 5.1 KB LDS / 61 VGPRs.
// Grid: (total_n_tiles, ceil(M / 32), k_splits), Block: 128. Requires (K & 31) == 0, n_slabs == 1.
__global__ void __launch_bounds__(128) k_vellum_bf16_wmma_gemm_32x32_splitk_fused6(
    FusedGemvSlabs6 slabs,
    const uint16_t* __restrict__ X_bf16,
    float* __restrict__ scratch_part,
    int32_t M,
    int32_t K,
    int32_t n_slabs,
    int32_t k_splits) {
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 32;
  constexpr int32_t kBk = 32;

  const int32_t g_n_tile = static_cast<int32_t>(blockIdx.x);
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  const int32_t sp = static_cast<int32_t>(blockIdx.z);
  if (g_n_tile >= slabs.off[n_slabs] || tile_m >= M || sp >= k_splits) return;

  const uint16_t* __restrict__ W_bf16 = slabs.w[0];
  const int32_t N = slabs.n[0];
  const int32_t tile_n = g_n_tile * kBn;

  const int32_t k_chunks = K >> 5;
  const int32_t k0_start = ((k_chunks * sp) / k_splits) << 5;
  const int32_t k0_end = ((k_chunks * (sp + 1)) / k_splits) << 5;

  __shared__ alignas(16) uint16_t sX[kBm][kBk + 8];
  __shared__ alignas(16) uint16_t sW[kBn][kBk + 8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;
  const int32_t wn = (wave & 1) * 16;
  const int32_t row_in_16 = lane & 15;

  f32_vec8_t acc{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) acc[i] = 0.0f;

  const int32_t ld_r = tid >> 2;
  const int32_t ld_c = (tid & 3) << 3;
  const int32_t gm_x = tile_m + ld_r;
  const int32_t gn_w = tile_n + ld_r;
  const uint16_t* x_ptr = (gm_x < M) ? (X_bf16 + static_cast<size_t>(gm_x) * static_cast<size_t>(K) + ld_c) : nullptr;
  const uint16_t* w_ptr = (gn_w < N) ? (W_bf16 + static_cast<size_t>(gn_w) * static_cast<size_t>(K) + ld_c) : nullptr;

  auto prefetch_tile = [&](int32_t k_base, uint4& px, uint4& pw) __attribute__((always_inline)) {
    px = x_ptr ? *reinterpret_cast<const uint4*>(x_ptr + k_base) : make_uint4(0u, 0u, 0u, 0u);
    pw = w_ptr ? *reinterpret_cast<const uint4*>(w_ptr + k_base) : make_uint4(0u, 0u, 0u, 0u);
  };

  uint4 px{}, pw{};
  if (k0_start < k0_end) prefetch_tile(k0_start, px, pw);

  for (int32_t k0 = k0_start; k0 < k0_end; k0 += kBk) {
    *reinterpret_cast<uint4*>(&sX[ld_r][ld_c]) = px;
    *reinterpret_cast<uint4*>(&sW[ld_r][ld_c]) = pw;
    __syncthreads();

    if (k0 + kBk < k0_end) prefetch_tile(k0 + kBk, px, pw);

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
#if defined(__CUDACC__)
      const auto fa = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], kBk + 8, wm, ks, lane);
      const auto fb = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], kBk + 8, wn, ks, lane);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb, acc);
#else
      const bf16_vec16_t fa = ld_bf16_frag16(&sX[wm + row_in_16][ks]);
      const bf16_vec16_t fb = ld_bf16_frag16(&sW[wn + row_in_16][ks]);
      acc = wmma_bf16_16x16x16(fa, fb, acc);
#endif
    }
    __syncthreads();
  }

  float* out_sp = scratch_part + static_cast<size_t>(sp) * static_cast<size_t>(M) * static_cast<size_t>(N);
#if defined(__CUDACC__)
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t gm = tile_m + wm + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
    const int32_t gn = tile_n + wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
    if (gm < M && gn < N) out_sp[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc.v[i];
  }
#else
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = tile_n + wn + col;
  if (gn < N) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = tile_m + wm + i * 2 + half_off;
      if (gm < M) out_sp[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[i];
    }
  }
#endif
}

// 4A7. Ultra-Low-M (M=8..16) 16x32x64 Split-K Wave32 BF16 WMMA Fused6 GEMM
// (128 threads = 4 warps: 2 along N x 2 K-halves, 8.9 KB LDS).
// Replaces slow SIMT GEMV at M=8..15 (C4 verify!) with 100%-utilized 16x16x16 WMMA!
// Grid: (total_n_tiles_32, 1, 1), Block: 128. Requires (K & 63) == 0.
__global__ void __launch_bounds__(128) k_vellum_bf16_wmma_gemm_16x32_fused6(
    FusedGemvSlabs6 slabs,
    const uint16_t* __restrict__ X_bf16,
    const float* __restrict__ single_bias,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  constexpr int32_t kBm = 16;
  constexpr int32_t kBn = 32;
  constexpr int32_t kBk = 64;

  const int32_t g_n_tile = static_cast<int32_t>(blockIdx.x);
  if (g_n_tile >= slabs.off[n_slabs]) return;

  int32_t si = 0;
#pragma unroll
  for (int32_t s = 0; s < 6; ++s) {
    if (s < n_slabs && g_n_tile >= slabs.off[s]) si = s;
  }
  const uint16_t* __restrict__ W_bf16 = slabs.w[si];
  float* __restrict__ Y = slabs.y[si];
  const int32_t N = slabs.n[si];
  const int32_t tile_n = (g_n_tile - slabs.off[si]) * kBn;

  __shared__ alignas(16) uint16_t sX[kBm][kBk + 8];
  __shared__ alignas(16) uint16_t sW[kBn][kBk + 8];
  __shared__ float sRed[2][16][16];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wn_idx = wave & 1;
  const int32_t wn = wn_idx * 16;
  const int32_t wk = (wave >> 1) * 32;  // 0 or 32
  const int32_t row_in_16 = lane & 15;

  f32_vec8_t acc{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) acc[i] = 0.0f;

  const int32_t ld_r = tid >> 3;        // 0..15
  const int32_t ld_c = (tid & 7) << 3;  // 0, 8, ..., 56
  const uint16_t* x_ptr = (ld_r < M) ? (X_bf16 + static_cast<size_t>(ld_r) * static_cast<size_t>(K) + ld_c) : nullptr;
  const int32_t gn0 = tile_n + ld_r;
  const int32_t gn1 = gn0 + 16;
  const uint16_t* w_ptr0 = (gn0 < N) ? (W_bf16 + static_cast<size_t>(gn0) * static_cast<size_t>(K) + ld_c) : nullptr;
  const uint16_t* w_ptr1 = (gn1 < N) ? (W_bf16 + static_cast<size_t>(gn1) * static_cast<size_t>(K) + ld_c) : nullptr;

  if (K >= kBk) {
    uint4 px = x_ptr ? *reinterpret_cast<const uint4*>(x_ptr) : make_uint4(0u, 0u, 0u, 0u);
    uint4 pw0 = w_ptr0 ? *reinterpret_cast<const uint4*>(w_ptr0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 pw1 = w_ptr1 ? *reinterpret_cast<const uint4*>(w_ptr1) : make_uint4(0u, 0u, 0u, 0u);

    for (int32_t k0 = kBk; k0 < K; k0 += kBk) {
      *reinterpret_cast<uint4*>(&sX[ld_r][ld_c]) = px;
      *reinterpret_cast<uint4*>(&sW[ld_r][ld_c]) = pw0;
      *reinterpret_cast<uint4*>(&sW[ld_r + 16][ld_c]) = pw1;
      lds_wg_barrier();

      if (x_ptr) { x_ptr += kBk; px = *reinterpret_cast<const uint4*>(x_ptr); }
      if (w_ptr0) { w_ptr0 += kBk; pw0 = *reinterpret_cast<const uint4*>(w_ptr0); }
      if (w_ptr1) { w_ptr1 += kBk; pw1 = *reinterpret_cast<const uint4*>(w_ptr1); }

#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
#if defined(__CUDACC__)
        const auto fa = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], kBk + 8, 0, wk + ks, lane);
        const auto fb = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], kBk + 8, wn, wk + ks, lane);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb, acc);
#else
        const bf16_vec16_t fa = ld_bf16_frag16(&sX[row_in_16][wk + ks]);
        const bf16_vec16_t fb = ld_bf16_frag16(&sW[wn + row_in_16][wk + ks]);
        acc = wmma_bf16_16x16x16(fa, fb, acc);
#endif
      }
      lds_wg_barrier();
    }

    *reinterpret_cast<uint4*>(&sX[ld_r][ld_c]) = px;
    *reinterpret_cast<uint4*>(&sW[ld_r][ld_c]) = pw0;
    *reinterpret_cast<uint4*>(&sW[ld_r + 16][ld_c]) = pw1;
    lds_wg_barrier();
#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
#if defined(__CUDACC__)
      const auto fa = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], kBk + 8, 0, wk + ks, lane);
      const auto fb = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], kBk + 8, wn, wk + ks, lane);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb, acc);
#else
      const bf16_vec16_t fa = ld_bf16_frag16(&sX[row_in_16][wk + ks]);
      const bf16_vec16_t fb = ld_bf16_frag16(&sW[wn + row_in_16][wk + ks]);
      acc = wmma_bf16_16x16x16(fa, fb, acc);
#endif
    }
    lds_wg_barrier();
  }

#if defined(__CUDACC__)
  if (wk != 0) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = kps::keel::gpu_compat::ampere_d_row_off(lane, i);
      const int32_t c = kps::keel::gpu_compat::ampere_d_col_off(lane, i);
      sRed[wn_idx][gm][c] = acc.v[i];
    }
  }
  lds_wg_barrier();

  if (wk == 0) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = kps::keel::gpu_compat::ampere_d_row_off(lane, i);
      const int32_t c = kps::keel::gpu_compat::ampere_d_col_off(lane, i);
      const int32_t gn = tile_n + wn + c;
      if (gm < M && gn < N) {
        const float b_val = (n_slabs == 1 && single_bias) ? single_bias[gn] : 0.0f;
        Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] =
            acc.v[i] + sRed[wn_idx][gm][c] + b_val;
      }
    }
  }
#else
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  if (wk != 0) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      sRed[wn_idx][i * 2 + half_off][col] = acc[i];
    }
  }
  lds_wg_barrier();

  if (wk == 0) {
    const int32_t gn = tile_n + wn + col;
    if (gn < N) {
      const float b_val = (n_slabs == 1 && single_bias) ? single_bias[gn] : 0.0f;
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = i * 2 + half_off;
        if (gm < M) {
          Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] =
              acc[i] + sRed[wn_idx][gm][col] + b_val;
        }
      }
    }
  }
#endif
}

// 4A8. Low-M (M <= 16) 16x64x64 Wave32 BF16 WMMA Fused6 GEMM directly from F32 X.
// 128 threads (4 Wave32 warps, wn = wave * 16), 10 KiB XOR-swizzled LDS (sX[16][64] + sW[64][64]),
// double-buffered 16B coalesced W loads + direct F32->BF16 X packing (eliminates f32_to_bf16 launch!),
// zero split-K reduction, zero bank conflicts on RDNA3.5 & Ampere, <= 64 VGPRs (0 B spill!).
// Grid: (slabs.off[n_slabs], (M + 15) / 16, 1), Block: 128. Requires (K & 63) == 0.
__global__ void __launch_bounds__(128) k_vellum_bf16_wmma_gemm_16x64_fused6_f32(
    FusedGemvSlabs6 slabs,
    const float* __restrict__ X_f32,
    const float* __restrict__ single_bias,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  constexpr int32_t kBm = 16;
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

  // 10 KiB XOR-swizzled LDS: sX (2 KiB) + sW (8 KiB).
  __shared__ alignas(16) uint16_t sX[kBm][kBk];
  __shared__ alignas(16) uint16_t sW[kBn][kBk];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wn = wave * 16;
  const int32_t row_in_16 = lane & 15;
  const int32_t row_swz = (row_in_16 & 7) << 3;

  f32_vec8_t acc;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) acc[i] = 0.0f;

  // 128 threads -> 16 rows x 8 cols of 8 elements (swiz64 matches all 4 W passes dr=0,16,32,48!).
  const int32_t ld_r = tid >> 3;        // 0..15
  const int32_t ld_c = (tid & 7) << 3;  // 0, 8, ..., 56
  const int32_t swz_c = ld_c ^ ((ld_r & 7) << 3);

  const int32_t gm_x = tile_m + ld_r;
  const float* x_ptr =
      (gm_x < M) ? (X_f32 + static_cast<size_t>(gm_x) * static_cast<size_t>(K) + ld_c) : nullptr;

  const int32_t gn0 = tile_n + ld_r;
  const size_t step16 = static_cast<size_t>(16) * static_cast<size_t>(K);
  const uint16_t* w_base = W_bf16 + static_cast<size_t>(gn0) * static_cast<size_t>(K) + ld_c;

  auto load_x_bf16 = [&](int32_t k0) __attribute__((always_inline)) -> uint4 {
    uint4 r = make_uint4(0u, 0u, 0u, 0u);
    if (x_ptr) {
      const float4 v0 = *reinterpret_cast<const float4*>(x_ptr + k0);
      const float4 v1 = *reinterpret_cast<const float4*>(x_ptr + k0 + 4);
      r.x = dev_pack_bf16_pair_finite(v0.x, v0.y);
      r.y = dev_pack_bf16_pair_finite(v0.z, v0.w);
      r.z = dev_pack_bf16_pair_finite(v1.x, v1.y);
      r.w = dev_pack_bf16_pair_finite(v1.z, v1.w);
    }
    return r;
  };
  auto load_w_row = [&](int32_t dr, size_t off_k) __attribute__((always_inline)) -> uint4 {
    uint4 r = make_uint4(0u, 0u, 0u, 0u);
    if (gn0 + dr < N) {
      r = *reinterpret_cast<const uint4*>(w_base + off_k);
    }
    return r;
  };
  auto run_wmma_k64 = [&]() __attribute__((always_inline)) {
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const auto fa = kps::keel::gpu_compat::ld_ampere_a_swiz64(sX, 0, ks, lane);
      const auto fb = kps::keel::gpu_compat::ld_ampere_b_swiz64(sW, wn, ks, lane);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb, acc);
    }
#else
#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const int32_t ks0 = ks ^ row_swz;
      const int32_t ks1 = (ks + 8) ^ row_swz;
      const bf16_vec16_t fa = ld_bf16_frag16_2x8(&sX[row_in_16][ks0], &sX[row_in_16][ks1]);
      const bf16_vec16_t fb = ld_bf16_frag16_2x8(&sW[wn + row_in_16][ks0], &sW[wn + row_in_16][ks1]);
      acc = wmma_bf16_16x16x16(fa, fb, acc);
      __builtin_amdgcn_sched_barrier(0);
    }
#endif
  };

  if (K >= kBk) {
    uint4 px = load_x_bf16(0);
    uint4 pw0 = load_w_row(0, 0u);
    uint4 pw1 = load_w_row(16, step16);
    uint4 pw2 = load_w_row(32, step16 * 2u);
    uint4 pw3 = load_w_row(48, step16 * 3u);

    for (int32_t k0 = kBk; k0 < K; k0 += kBk) {
      *reinterpret_cast<uint4*>(&sX[ld_r][swz_c]) = px;
      *reinterpret_cast<uint4*>(&sW[ld_r][swz_c]) = pw0;
      *reinterpret_cast<uint4*>(&sW[ld_r + 16][swz_c]) = pw1;
      *reinterpret_cast<uint4*>(&sW[ld_r + 32][swz_c]) = pw2;
      *reinterpret_cast<uint4*>(&sW[ld_r + 48][swz_c]) = pw3;
      lds_wg_barrier();

      const size_t uk = static_cast<size_t>(k0);
      px = load_x_bf16(k0);
      pw0 = load_w_row(0, uk);
      pw1 = load_w_row(16, step16 + uk);
      pw2 = load_w_row(32, step16 * 2u + uk);
      pw3 = load_w_row(48, step16 * 3u + uk);

      run_wmma_k64();
      lds_wg_barrier();
    }

    *reinterpret_cast<uint4*>(&sX[ld_r][swz_c]) = px;
    *reinterpret_cast<uint4*>(&sW[ld_r][swz_c]) = pw0;
    *reinterpret_cast<uint4*>(&sW[ld_r + 16][swz_c]) = pw1;
    *reinterpret_cast<uint4*>(&sW[ld_r + 32][swz_c]) = pw2;
    *reinterpret_cast<uint4*>(&sW[ld_r + 48][swz_c]) = pw3;
    lds_wg_barrier();

    run_wmma_k64();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t gm = tile_m + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
    const int32_t gn = tile_n + wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
    if (gm < M && gn < N) {
      const float b_val = (n_slabs == 1 && single_bias) ? single_bias[gn] : 0.0f;
      Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc.v[i] + b_val;
    }
  }
#else
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = tile_n + wn + col;
  if (gn < N) {
    const float b_val = (n_slabs == 1 && single_bias) ? single_bias[gn] : 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = tile_m + i * 2 + half_off;
      if (gm < M) {
        Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[i] + b_val;
      }
    }
  }
#endif
}

// Fast dual-arch (RDNA3.5 + Ampere) F32-weight BF16-WMMA GEMM (32x32x64, 8 KiB swiz64 LDS, SPILLS=0).
// Eliminates scalar FP32 router bottleneck on small/medium N (e.g. MoE router M=44..2048).
// Grid: ((N + 31) / 32, (M + 31) / 32, 1), Block: 128 (4 Wave32 warps, 16x16/warp).
__global__ void __launch_bounds__(128) k_vellum_f32_wmma_gemm_32x32(
    const float* __restrict__ W_f32,
    const float* __restrict__ X_f32,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 32;
  constexpr int32_t kBk = 64;

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * kBn;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  if (tile_n >= N || tile_m >= M) return;

  // 8 KiB total LDS (4 KiB sX + 4 KiB sW), XOR-swizzled swiz64 (0 bank conflicts on RDNA3.5 & Ampere).
  __shared__ alignas(16) uint16_t sX[kBm][kBk];
  __shared__ alignas(16) uint16_t sW[kBn][kBk];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;  // 0, 0, 16, 16
  const int32_t wn = (wave & 1) * 16;   // 0, 16, 0, 16

  f32_vec8_t acc;
#if defined(__CUDACC__)
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) acc.v[i] = 0.0f;
#else
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) acc[i] = 0.0f;
#endif

  // 128 threads = 8 rows x 16 cols of float4 (64 K-elements = 256B coalesced per row), 4 passes (dr=0,8,16,24).
  // (ld_r0 + dr) & 7 == ld_r0 for all 4 passes, so swz_c is shared across all 4 passes!
  const int32_t ld_r0 = tid >> 4;
  const int32_t ld_c = (tid & 15) << 2;
  const int32_t swz_c = ld_c ^ ((ld_r0 & 7) << 3);
  const bool k_mult4 = ((K & 3) == 0);

  auto load_f32x4_bf16 = [&](const float* __restrict__ base, int32_t row, int32_t max_rows, int32_t k0) noexcept
      -> uint2 {
    if (row >= max_rows) return make_uint2(0u, 0u);
    const int32_t col = k0 + ld_c;
    if (k_mult4 && col + 4 <= K) {
      const float4 v = *reinterpret_cast<const float4*>(
          base + static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(col));
      return make_uint2(
          dev_pack_bf16_pair_finite(v.x, v.y),
          dev_pack_bf16_pair_finite(v.z, v.w));
    }
    if (col < K) {
      const float* p = base + static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(col);
      const float f0 = p[0];
      const float f1 = (col + 1 < K) ? p[1] : 0.0f;
      const float f2 = (col + 2 < K) ? p[2] : 0.0f;
      const float f3 = (col + 3 < K) ? p[3] : 0.0f;
      return make_uint2(
          dev_pack_bf16_pair_finite(f0, f1),
          dev_pack_bf16_pair_finite(f2, f3));
    }
    return make_uint2(0u, 0u);
  };

#if !defined(__CUDACC__)
  const int32_t row_in_16 = lane & 15;
  const int32_t row_swz = (row_in_16 & 7) << 3;
#endif

  auto run_wmma_k64 = [&]() __attribute__((always_inline)) {
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const auto fa = kps::keel::gpu_compat::ld_ampere_a_swiz64(sX, wm, ks, lane);
      const auto fb = kps::keel::gpu_compat::ld_ampere_b_swiz64(sW, wn, ks, lane);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb, acc);
    }
#else
#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const int32_t ks0 = ks ^ row_swz;
      const int32_t ks1 = (ks + 8) ^ row_swz;
      const bf16_vec16_t fa = ld_bf16_frag16_2x8(&sX[wm + row_in_16][ks0], &sX[wm + row_in_16][ks1]);
      const bf16_vec16_t fb = ld_bf16_frag16_2x8(&sW[wn + row_in_16][ks0], &sW[wn + row_in_16][ks1]);
      acc = wmma_bf16_16x16x16(fa, fb, acc);
      __builtin_amdgcn_sched_barrier(0);
    }
#endif
  };

  if (K > 0) {
    uint2 px0 = load_f32x4_bf16(X_f32, tile_m + ld_r0, M, 0);
    uint2 px1 = load_f32x4_bf16(X_f32, tile_m + ld_r0 + 8, M, 0);
    uint2 px2 = load_f32x4_bf16(X_f32, tile_m + ld_r0 + 16, M, 0);
    uint2 px3 = load_f32x4_bf16(X_f32, tile_m + ld_r0 + 24, M, 0);
    uint2 pw0 = load_f32x4_bf16(W_f32, tile_n + ld_r0, N, 0);
    uint2 pw1 = load_f32x4_bf16(W_f32, tile_n + ld_r0 + 8, N, 0);
    uint2 pw2 = load_f32x4_bf16(W_f32, tile_n + ld_r0 + 16, N, 0);
    uint2 pw3 = load_f32x4_bf16(W_f32, tile_n + ld_r0 + 24, N, 0);

    for (int32_t k0 = kBk; k0 < K; k0 += kBk) {
      *reinterpret_cast<uint2*>(&sX[ld_r0][swz_c]) = px0;
      *reinterpret_cast<uint2*>(&sX[ld_r0 + 8][swz_c]) = px1;
      *reinterpret_cast<uint2*>(&sX[ld_r0 + 16][swz_c]) = px2;
      *reinterpret_cast<uint2*>(&sX[ld_r0 + 24][swz_c]) = px3;
      *reinterpret_cast<uint2*>(&sW[ld_r0][swz_c]) = pw0;
      *reinterpret_cast<uint2*>(&sW[ld_r0 + 8][swz_c]) = pw1;
      *reinterpret_cast<uint2*>(&sW[ld_r0 + 16][swz_c]) = pw2;
      *reinterpret_cast<uint2*>(&sW[ld_r0 + 24][swz_c]) = pw3;
      lds_wg_barrier();

      px0 = load_f32x4_bf16(X_f32, tile_m + ld_r0, M, k0);
      px1 = load_f32x4_bf16(X_f32, tile_m + ld_r0 + 8, M, k0);
      px2 = load_f32x4_bf16(X_f32, tile_m + ld_r0 + 16, M, k0);
      px3 = load_f32x4_bf16(X_f32, tile_m + ld_r0 + 24, M, k0);
      pw0 = load_f32x4_bf16(W_f32, tile_n + ld_r0, N, k0);
      pw1 = load_f32x4_bf16(W_f32, tile_n + ld_r0 + 8, N, k0);
      pw2 = load_f32x4_bf16(W_f32, tile_n + ld_r0 + 16, N, k0);
      pw3 = load_f32x4_bf16(W_f32, tile_n + ld_r0 + 24, N, k0);

      run_wmma_k64();
      lds_wg_barrier();
    }

    *reinterpret_cast<uint2*>(&sX[ld_r0][swz_c]) = px0;
    *reinterpret_cast<uint2*>(&sX[ld_r0 + 8][swz_c]) = px1;
    *reinterpret_cast<uint2*>(&sX[ld_r0 + 16][swz_c]) = px2;
    *reinterpret_cast<uint2*>(&sX[ld_r0 + 24][swz_c]) = px3;
    *reinterpret_cast<uint2*>(&sW[ld_r0][swz_c]) = pw0;
    *reinterpret_cast<uint2*>(&sW[ld_r0 + 8][swz_c]) = pw1;
    *reinterpret_cast<uint2*>(&sW[ld_r0 + 16][swz_c]) = pw2;
    *reinterpret_cast<uint2*>(&sW[ld_r0 + 24][swz_c]) = pw3;
    lds_wg_barrier();

    run_wmma_k64();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t gm = tile_m + wm + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
    const int32_t gn = tile_n + wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
    if (gm < M && gn < N) {
      const float b_val = bias ? bias[gn] : 0.0f;
      Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc.v[i] + b_val;
    }
  }
#else
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = tile_n + wn + col;
  if (gn < N) {
    const float b_val = bias ? bias[gn] : 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = tile_m + wm + i * 2 + half_off;
      if (gm < M) {
        Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[i] + b_val;
      }
    }
  }
#endif
}

// 128x128 (kBk=32, 4 waves = 2x2 of 64x64 = 4x4 wave tiles, 0.50 LDS frags/WMMA) FP32-weight x
// BF16-activation WMMA GEMM for large-M F32 router projections (e.g. Inkwell M=8192, N=255, K=4608).
// Reuses act_bf16 directly (eliminating F32 d_norm write/read) and cuts X/W reads 8x vs 32x32.
// Grid: ((N + 127) / 128, (M + 127) / 128, 1), Block: 128.
__global__ void __launch_bounds__(128) k_vellum_f32w_bf16x_wmma_gemm_128x128(
    const float* __restrict__ W_f32,
    const uint16_t* __restrict__ X_bf16,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  constexpr int32_t kBm = 128;
  constexpr int32_t kBn = 128;
  constexpr int32_t kBk = 32;

  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * kBn;
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  if (tile_n >= N || tile_m >= M) return;

  alignas(16) __shared__ uint16_t sX[kBm][kBk];  // 8,192 B (XOR-swizzled)
  alignas(16) __shared__ uint16_t sW[kBn][kBk];  // 8,192 B (XOR-swizzled)

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 64;  // 0, 0, 64, 64
  const int32_t wn = (wave & 1) * 64;   // 0, 64, 0, 64
  const int32_t row_in_16 = lane & 15;

  f32_vec8_t acc[4][4]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 4; ++in) {
#if defined(__CUDACC__)
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in].v[i] = 0.0f;
#else
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
#endif
    }
  }

  // sX load: 128 threads = 32 rows x 4 cols of uint4 (8 bf16 = 16 B), 4 passes (dr = 0, 32, 64, 96).
  const int32_t xr0 = tid >> 2;
  const int32_t xc = (tid & 3) << 3;
  const int32_t swz_x = dev_swiz32(xr0, xc);
  const size_t k_stride = static_cast<size_t>(K);
  const uint16_t* px_base = X_bf16 + static_cast<size_t>(tile_m + xr0) * k_stride + xc;

  // sW load: 128 threads = 16 rows x 8 cols of float4 (4 f32 -> uint2 bf16), 8 passes (dr = 0..112 step 16).
  const int32_t wr0 = tid >> 3;
  const int32_t wc = (tid & 7) << 2;
  const int32_t swz_w = dev_swiz32(wr0, wc);
  const float* pw_base = W_f32 + static_cast<size_t>(tile_n + wr0) * k_stride + wc;

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const uint2 z2 = make_uint2(0u, 0u);
  auto fetch_w_u2 = [&](int32_t p, int32_t k0) __attribute__((always_inline)) -> uint2 {
    const int32_t lr = wr0 + p * 16;
    if (tile_n + lr >= N) return z2;
    const float4 v = *reinterpret_cast<const float4*>(pw_base + static_cast<size_t>(p * 16) * k_stride + k0);
    return make_uint2(dev_pack_bf16_pair_finite(v.x, v.y), dev_pack_bf16_pair_finite(v.z, v.w));
  };
  auto fetch_x_u4 = [&](int32_t p, int32_t k0) __attribute__((always_inline)) -> uint4 {
    const int32_t lr = xr0 + p * 32;
    return (tile_m + lr < M)
               ? *reinterpret_cast<const uint4*>(px_base + static_cast<size_t>(p * 32) * k_stride + k0)
               : z4;
  };

  uint4 px0 = z4, px1 = z4, px2 = z4, px3 = z4;
  uint2 pw0 = z2, pw1 = z2, pw2 = z2, pw3 = z2, pw4 = z2, pw5 = z2, pw6 = z2, pw7 = z2;
  if (0 < K) {
    px0 = fetch_x_u4(0, 0); px1 = fetch_x_u4(1, 0); px2 = fetch_x_u4(2, 0); px3 = fetch_x_u4(3, 0);
    pw0 = fetch_w_u2(0, 0); pw1 = fetch_w_u2(1, 0); pw2 = fetch_w_u2(2, 0); pw3 = fetch_w_u2(3, 0);
    pw4 = fetch_w_u2(4, 0); pw5 = fetch_w_u2(5, 0); pw6 = fetch_w_u2(6, 0); pw7 = fetch_w_u2(7, 0);
  }

#if defined(__gfx1151__)
#pragma unroll 1
#endif
  for (int32_t k0 = 0; k0 < K; k0 += kBk) {
    *reinterpret_cast<uint4*>(&sX[xr0][swz_x]) = px0;
    *reinterpret_cast<uint4*>(&sX[xr0 + 32][swz_x]) = px1;
    *reinterpret_cast<uint4*>(&sX[xr0 + 64][swz_x]) = px2;
    *reinterpret_cast<uint4*>(&sX[xr0 + 96][swz_x]) = px3;
    *reinterpret_cast<uint2*>(&sW[wr0][swz_w]) = pw0;
    *reinterpret_cast<uint2*>(&sW[wr0 + 16][swz_w]) = pw1;
    *reinterpret_cast<uint2*>(&sW[wr0 + 32][swz_w]) = pw2;
    *reinterpret_cast<uint2*>(&sW[wr0 + 48][swz_w]) = pw3;
    *reinterpret_cast<uint2*>(&sW[wr0 + 64][swz_w]) = pw4;
    *reinterpret_cast<uint2*>(&sW[wr0 + 80][swz_w]) = pw5;
    *reinterpret_cast<uint2*>(&sW[wr0 + 96][swz_w]) = pw6;
    *reinterpret_cast<uint2*>(&sW[wr0 + 112][swz_w]) = pw7;
    lds_wg_barrier();

    const int32_t next_k = k0 + kBk;
    if (next_k < K) {
      px0 = fetch_x_u4(0, next_k); px1 = fetch_x_u4(1, next_k);
      px2 = fetch_x_u4(2, next_k); px3 = fetch_x_u4(3, next_k);
      pw0 = fetch_w_u2(0, next_k); pw1 = fetch_w_u2(1, next_k);
      pw2 = fetch_w_u2(2, next_k); pw3 = fetch_w_u2(3, next_k);
      pw4 = fetch_w_u2(4, next_k); pw5 = fetch_w_u2(5, next_k);
      pw6 = fetch_w_u2(6, next_k); pw7 = fetch_w_u2(7, next_k);
    }

    if (tile_m + wm < M) {
#pragma unroll 1
      for (int32_t ks = 0; ks < kBk; ks += 16) {
#if defined(__CUDACC__)
        const auto fb0 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sW, wn, ks, lane);
        const auto fb1 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sW, wn + 16, ks, lane);
        const auto fb2 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sW, wn + 32, ks, lane);
        const auto fb3 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sW, wn + 48, ks, lane);
#pragma unroll
        for (int32_t im = 0; im < 4; ++im) {
          const auto fa = kps::keel::gpu_compat::ld_ampere_a_swiz32(sX, wm + im * 16, ks, lane);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb0, acc[im][0]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb1, acc[im][1]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb2, acc[im][2]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb3, acc[im][3]);
        }
#else
        const bf16_vec16_t fb0 = ld_bf16_frag16_swiz32(sW, wn + row_in_16, ks);
        const bf16_vec16_t fb1 = ld_bf16_frag16_swiz32(sW, wn + 16 + row_in_16, ks);
        const bf16_vec16_t fb2 = ld_bf16_frag16_swiz32(sW, wn + 32 + row_in_16, ks);
        const bf16_vec16_t fb3 = ld_bf16_frag16_swiz32(sW, wn + 48 + row_in_16, ks);
#pragma unroll
        for (int32_t im = 0; im < 4; ++im) {
          const bf16_vec16_t fa = ld_bf16_frag16_swiz32(sX, wm + im * 16 + row_in_16, ks);
          acc[im][0] = wmma_bf16_16x16x16(fa, fb0, acc[im][0]);
          acc[im][1] = wmma_bf16_16x16x16(fa, fb1, acc[im][1]);
          acc[im][2] = wmma_bf16_16x16x16(fa, fb2, acc[im][2]);
          acc[im][3] = wmma_bf16_16x16x16(fa, fb3, acc[im][3]);
        }
        __builtin_amdgcn_sched_barrier(0);
#endif
      }
    }
    if (k0 + kBk < K) lds_wg_barrier();
  }

  if (tile_m + wm >= M) return;
#if defined(__CUDACC__)
#pragma unroll
  for (int32_t in = 0; in < 4; ++in) {
#pragma unroll
    for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = tile_m + wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (gm < M && gn < N) {
          const float b_val = bias ? bias[gn] : 0.0f;
          Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in].v[i] + b_val;
        }
      }
    }
  }
#else
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 4; ++in) {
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
#endif
}

__global__ void __launch_bounds__(128, 8) k_vellum_bf16_wmma_gemm_32x64_bk32_fast(
    FusedGemvSlabs6 slabs,
    const uint16_t* __restrict__ X_bf16,
    const float* __restrict__ single_bias,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 64;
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

  __shared__ alignas(16) uint16_t sX[kBm][kBk + 8];  // 2,560 B
  __shared__ alignas(16) uint16_t sW[kBn][kBk + 8];  // 5,120 B -> 7,680 B total

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;   // 0 or 16
  const int32_t wn = (wave & 1) * 32;    // 0 or 32
  const int32_t row_in_16 = lane & 15;

  f32_vec8_t acc0{}, acc1{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }

  const int32_t ld_r = tid >> 2;        // 0..31
  const int32_t ld_c = (tid & 3) << 3;  // 0, 8, 16, 24
  const bool xm_ok = (tile_m + ld_r < M);

  auto run_k_tile = [&]() __attribute__((always_inline)) {
#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
#if defined(__CUDACC__)
      const auto fa = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], kBk + 8, wm, ks, lane);
      const auto fb0 = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], kBk + 8, wn, ks, lane);
      const auto fb1 = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], kBk + 8, wn + 16, ks, lane);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb0, acc0);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb1, acc1);
#else
      const bf16_vec16_t fa = ld_bf16_frag16(&sX[wm + row_in_16][ks]);
      const bf16_vec16_t fb0 = ld_bf16_frag16(&sW[wn + row_in_16][ks]);
      const bf16_vec16_t fb1 = ld_bf16_frag16(&sW[wn + 16 + row_in_16][ks]);
      acc0 = wmma_bf16_16x16x16(fa, fb0, acc0);
      acc1 = wmma_bf16_16x16x16(fa, fb1, acc1);
#endif
    }
  };

  if (tile_n + kBn <= N && (K & 31) == 0 && K >= kBk) {
    const size_t step32 = static_cast<size_t>(32) * static_cast<size_t>(K);
    const uint16_t* xp = xm_ok ? (X_bf16 + static_cast<size_t>(tile_m + ld_r) * static_cast<size_t>(K) + ld_c) : nullptr;
    const uint16_t* w_p = W_bf16 + static_cast<size_t>(tile_n + ld_r) * static_cast<size_t>(K) + ld_c;
    uint4 px = xp ? *reinterpret_cast<const uint4*>(xp) : make_uint4(0u, 0u, 0u, 0u);
    uint4 pw0 = *reinterpret_cast<const uint4*>(w_p);
    uint4 pw1 = *reinterpret_cast<const uint4*>(w_p + step32);

    for (int32_t k0 = kBk; k0 < K; k0 += kBk) {
      *reinterpret_cast<uint4*>(&sX[ld_r][ld_c]) = px;
      *reinterpret_cast<uint4*>(&sW[ld_r][ld_c]) = pw0;
      *reinterpret_cast<uint4*>(&sW[ld_r + 32][ld_c]) = pw1;
      lds_wg_barrier();

      if (xp) { xp += kBk; px = *reinterpret_cast<const uint4*>(xp); }
      w_p += kBk;
      pw0 = *reinterpret_cast<const uint4*>(w_p);
      pw1 = *reinterpret_cast<const uint4*>(w_p + step32);

      run_k_tile();
      lds_wg_barrier();
    }

    *reinterpret_cast<uint4*>(&sX[ld_r][ld_c]) = px;
    *reinterpret_cast<uint4*>(&sW[ld_r][ld_c]) = pw0;
    *reinterpret_cast<uint4*>(&sW[ld_r + 32][ld_c]) = pw1;
    lds_wg_barrier();
    run_k_tile();

#if defined(__CUDACC__)
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = tile_m + wm + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
      if (gm < M) {
        const int32_t gn0 = tile_n + wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        const int32_t gn1 = gn0 + 16;
        const float b0 = (n_slabs == 1 && single_bias) ? single_bias[gn0] : 0.0f;
        const float b1 = (n_slabs == 1 && single_bias) ? single_bias[gn1] : 0.0f;
        Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn0] = acc0.v[i] + b0;
        Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn1] = acc1.v[i] + b1;
      }
    }
#else
    const int32_t col = lane & 15;
    const int32_t half_off = lane >> 4;
    const int32_t gn0 = tile_n + wn + col;
    const int32_t gn1 = gn0 + 16;
    const float b0 = (n_slabs == 1 && single_bias) ? single_bias[gn0] : 0.0f;
    const float b1 = (n_slabs == 1 && single_bias) ? single_bias[gn1] : 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = tile_m + wm + i * 2 + half_off;
      if (gm < M) {
        Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn0] = acc0[i] + b0;
        Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn1] = acc1[i] + b1;
      }
    }
#endif
    return;
  }

  for (int32_t k0 = 0; k0 < K; k0 += kBk) {
    const bool k_ok = (k0 + ld_c + 8 <= K);
    *reinterpret_cast<uint4*>(&sX[ld_r][ld_c]) =
        (xm_ok && k_ok) ? *reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(tile_m + ld_r) * static_cast<size_t>(K) + ld_c + k0)
                        : make_uint4(0u, 0u, 0u, 0u);
    const int32_t gn0_w = tile_n + ld_r;
    const int32_t gn1_w = gn0_w + 32;
    *reinterpret_cast<uint4*>(&sW[ld_r][ld_c]) =
        (gn0_w < N && k_ok) ? *reinterpret_cast<const uint4*>(W_bf16 + static_cast<size_t>(gn0_w) * static_cast<size_t>(K) + ld_c + k0)
                            : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(&sW[ld_r + 32][ld_c]) =
        (gn1_w < N && k_ok) ? *reinterpret_cast<const uint4*>(W_bf16 + static_cast<size_t>(gn1_w) * static_cast<size_t>(K) + ld_c + k0)
                            : make_uint4(0u, 0u, 0u, 0u);
    lds_wg_barrier();
    run_k_tile();
    lds_wg_barrier();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t gm = tile_m + wm + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
    if (gm < M) {
      const int32_t gn0 = tile_n + wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
      const int32_t gn1 = gn0 + 16;
      if (gn0 < N) {
        const float b0 = (n_slabs == 1 && single_bias) ? single_bias[gn0] : 0.0f;
        Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn0] = acc0.v[i] + b0;
      }
      if (gn1 < N) {
        const float b1 = (n_slabs == 1 && single_bias) ? single_bias[gn1] : 0.0f;
        Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn1] = acc1.v[i] + b1;
      }
    }
  }
#else
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn0 = tile_n + wn + col;
  const int32_t gn1 = gn0 + 16;
  const float b0 = (n_slabs == 1 && single_bias && gn0 < N) ? single_bias[gn0] : 0.0f;
  const float b1 = (n_slabs == 1 && single_bias && gn1 < N) ? single_bias[gn1] : 0.0f;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t gm = tile_m + wm + i * 2 + half_off;
    if (gm < M) {
      if (gn0 < N) Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn0] = acc0[i] + b0;
      if (gn1 < N) Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn1] = acc1[i] + b1;
    }
  }
#endif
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

  if constexpr (kMaxM == 1) {
    float acc1 = 0.0f;
    int32_t k8 = lane;
    for (; k8 + 32 < k8_total; k8 += 64) {
      const uint4 wq0 = w_v4[k8];
      const uint4 wq1 = w_v4[k8 + 32];
      const int32_t c0 = k8 << 3;
      const int32_t c1 = (k8 + 32) << 3;
      const float4 x00 = *reinterpret_cast<const float4*>(X + c0);
      const float4 x01 = *reinterpret_cast<const float4*>(X + c0 + 4);
      const float4 x10 = *reinterpret_cast<const float4*>(X + c1);
      const float4 x11 = *reinterpret_cast<const float4*>(X + c1 + 4);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq0.x & 0xffffu)), x00.x, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq0.x >> 16u)),    x00.y, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq0.y & 0xffffu)), x00.z, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq0.y >> 16u)),    x00.w, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq0.z & 0xffffu)), x01.x, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq0.z >> 16u)),    x01.y, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq0.w & 0xffffu)), x01.z, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq0.w >> 16u)),    x01.w, acc[0]);

      acc1 = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq1.x & 0xffffu)), x10.x, acc1);
      acc1 = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq1.x >> 16u)),    x10.y, acc1);
      acc1 = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq1.y & 0xffffu)), x10.z, acc1);
      acc1 = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq1.y >> 16u)),    x10.w, acc1);
      acc1 = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq1.z & 0xffffu)), x11.x, acc1);
      acc1 = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq1.z >> 16u)),    x11.y, acc1);
      acc1 = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq1.w & 0xffffu)), x11.z, acc1);
      acc1 = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq1.w >> 16u)),    x11.w, acc1);
    }
    if (k8 < k8_total) {
      const uint4 wq = w_v4[k8];
      const int32_t col = k8 << 3;
      const float4 x0 = *reinterpret_cast<const float4*>(X + col);
      const float4 x1 = *reinterpret_cast<const float4*>(X + col + 4);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq.x & 0xffffu)), x0.x, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq.x >> 16u)),    x0.y, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq.y & 0xffffu)), x0.z, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq.y >> 16u)),    x0.w, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq.z & 0xffffu)), x1.x, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq.z >> 16u)),    x1.y, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq.w & 0xffffu)), x1.z, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq.w >> 16u)),    x1.w, acc[0]);
    }
    acc[0] += acc1;
  } else {
    int32_t k8 = lane;
    if constexpr (kMaxM == 4) {
      for (; k8 + 32 < k8_total; k8 += 64) {
        const uint4 wq0 = w_v4[k8];
        const uint4 wq1 = w_v4[k8 + 32];
        const int32_t c0 = k8 << 3;
        const int32_t c1 = (k8 + 32) << 3;
        const float w00 = dev_bf16_to_f32(static_cast<uint16_t>(wq0.x & 0xffffu));
        const float w01 = dev_bf16_to_f32(static_cast<uint16_t>(wq0.x >> 16u));
        const float w02 = dev_bf16_to_f32(static_cast<uint16_t>(wq0.y & 0xffffu));
        const float w03 = dev_bf16_to_f32(static_cast<uint16_t>(wq0.y >> 16u));
        const float w04 = dev_bf16_to_f32(static_cast<uint16_t>(wq0.z & 0xffffu));
        const float w05 = dev_bf16_to_f32(static_cast<uint16_t>(wq0.z >> 16u));
        const float w06 = dev_bf16_to_f32(static_cast<uint16_t>(wq0.w & 0xffffu));
        const float w07 = dev_bf16_to_f32(static_cast<uint16_t>(wq0.w >> 16u));
        const float w10 = dev_bf16_to_f32(static_cast<uint16_t>(wq1.x & 0xffffu));
        const float w11 = dev_bf16_to_f32(static_cast<uint16_t>(wq1.x >> 16u));
        const float w12 = dev_bf16_to_f32(static_cast<uint16_t>(wq1.y & 0xffffu));
        const float w13 = dev_bf16_to_f32(static_cast<uint16_t>(wq1.y >> 16u));
        const float w14 = dev_bf16_to_f32(static_cast<uint16_t>(wq1.z & 0xffffu));
        const float w15 = dev_bf16_to_f32(static_cast<uint16_t>(wq1.z >> 16u));
        const float w16 = dev_bf16_to_f32(static_cast<uint16_t>(wq1.w & 0xffffu));
        const float w17 = dev_bf16_to_f32(static_cast<uint16_t>(wq1.w >> 16u));
#pragma unroll
        for (int32_t m = 0; m < 4; ++m) {
          if (m < M) {
            const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K);
            const float4 x00 = *reinterpret_cast<const float4*>(xm + c0);
            const float4 x01 = *reinterpret_cast<const float4*>(xm + c0 + 4);
            const float4 x10 = *reinterpret_cast<const float4*>(xm + c1);
            const float4 x11 = *reinterpret_cast<const float4*>(xm + c1 + 4);
            acc[m] = fmaf(w00, x00.x, fmaf(w01, x00.y, fmaf(w02, x00.z, fmaf(w03, x00.w, acc[m]))));
            acc[m] = fmaf(w04, x01.x, fmaf(w05, x01.y, fmaf(w06, x01.z, fmaf(w07, x01.w, acc[m]))));
            acc[m] = fmaf(w10, x10.x, fmaf(w11, x10.y, fmaf(w12, x10.z, fmaf(w13, x10.w, acc[m]))));
            acc[m] = fmaf(w14, x11.x, fmaf(w15, x11.y, fmaf(w16, x11.z, fmaf(w17, x11.w, acc[m]))));
          }
        }
      }
    }
    for (; k8 < k8_total; k8 += 32) {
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

  if constexpr (kMaxM == 1) {
    float acc1 = 0.0f;
    int32_t k8 = lane;
    for (; k8 + 32 < k8_total; k8 += 64) {
      const uint4 wq0 = w_v4[k8];
      const uint4 wq1 = w_v4[k8 + 32];
      const int32_t c0 = k8 << 3;
      const int32_t c1 = (k8 + 32) << 3;
      const float4 x00 = *reinterpret_cast<const float4*>(X + c0);
      const float4 x01 = *reinterpret_cast<const float4*>(X + c0 + 4);
      const float4 x10 = *reinterpret_cast<const float4*>(X + c1);
      const float4 x11 = *reinterpret_cast<const float4*>(X + c1 + 4);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq0.x & 0xffffu)), x00.x, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq0.x >> 16u)),    x00.y, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq0.y & 0xffffu)), x00.z, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq0.y >> 16u)),    x00.w, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq0.z & 0xffffu)), x01.x, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq0.z >> 16u)),    x01.y, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq0.w & 0xffffu)), x01.z, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq0.w >> 16u)),    x01.w, acc[0]);

      acc1 = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq1.x & 0xffffu)), x10.x, acc1);
      acc1 = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq1.x >> 16u)),    x10.y, acc1);
      acc1 = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq1.y & 0xffffu)), x10.z, acc1);
      acc1 = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq1.y >> 16u)),    x10.w, acc1);
      acc1 = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq1.z & 0xffffu)), x11.x, acc1);
      acc1 = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq1.z >> 16u)),    x11.y, acc1);
      acc1 = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq1.w & 0xffffu)), x11.z, acc1);
      acc1 = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq1.w >> 16u)),    x11.w, acc1);
    }
    if (k8 < k8_total) {
      const uint4 wq = w_v4[k8];
      const int32_t col = k8 << 3;
      const float4 x0 = *reinterpret_cast<const float4*>(X + col);
      const float4 x1 = *reinterpret_cast<const float4*>(X + col + 4);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq.x & 0xffffu)), x0.x, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq.x >> 16u)),    x0.y, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq.y & 0xffffu)), x0.z, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq.y >> 16u)),    x0.w, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq.z & 0xffffu)), x1.x, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq.z >> 16u)),    x1.y, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq.w & 0xffffu)), x1.z, acc[0]);
      acc[0] = fmaf(dev_bf16_to_f32(static_cast<uint16_t>(wq.w >> 16u)),    x1.w, acc[0]);
    }
    acc[0] += acc1;
  } else {
    int32_t k8 = lane;
    if constexpr (kMaxM == 4) {
      for (; k8 + 32 < k8_total; k8 += 64) {
        const uint4 wq0 = w_v4[k8];
        const uint4 wq1 = w_v4[k8 + 32];
        const int32_t c0 = k8 << 3;
        const int32_t c1 = (k8 + 32) << 3;
        const float w00 = dev_bf16_to_f32(static_cast<uint16_t>(wq0.x & 0xffffu));
        const float w01 = dev_bf16_to_f32(static_cast<uint16_t>(wq0.x >> 16u));
        const float w02 = dev_bf16_to_f32(static_cast<uint16_t>(wq0.y & 0xffffu));
        const float w03 = dev_bf16_to_f32(static_cast<uint16_t>(wq0.y >> 16u));
        const float w04 = dev_bf16_to_f32(static_cast<uint16_t>(wq0.z & 0xffffu));
        const float w05 = dev_bf16_to_f32(static_cast<uint16_t>(wq0.z >> 16u));
        const float w06 = dev_bf16_to_f32(static_cast<uint16_t>(wq0.w & 0xffffu));
        const float w07 = dev_bf16_to_f32(static_cast<uint16_t>(wq0.w >> 16u));
        const float w10 = dev_bf16_to_f32(static_cast<uint16_t>(wq1.x & 0xffffu));
        const float w11 = dev_bf16_to_f32(static_cast<uint16_t>(wq1.x >> 16u));
        const float w12 = dev_bf16_to_f32(static_cast<uint16_t>(wq1.y & 0xffffu));
        const float w13 = dev_bf16_to_f32(static_cast<uint16_t>(wq1.y >> 16u));
        const float w14 = dev_bf16_to_f32(static_cast<uint16_t>(wq1.z & 0xffffu));
        const float w15 = dev_bf16_to_f32(static_cast<uint16_t>(wq1.z >> 16u));
        const float w16 = dev_bf16_to_f32(static_cast<uint16_t>(wq1.w & 0xffffu));
        const float w17 = dev_bf16_to_f32(static_cast<uint16_t>(wq1.w >> 16u));
#pragma unroll
        for (int32_t m = 0; m < 4; ++m) {
          if (m < M) {
            const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K);
            const float4 x00 = *reinterpret_cast<const float4*>(xm + c0);
            const float4 x01 = *reinterpret_cast<const float4*>(xm + c0 + 4);
            const float4 x10 = *reinterpret_cast<const float4*>(xm + c1);
            const float4 x11 = *reinterpret_cast<const float4*>(xm + c1 + 4);
            acc[m] = fmaf(w00, x00.x, fmaf(w01, x00.y, fmaf(w02, x00.z, fmaf(w03, x00.w, acc[m]))));
            acc[m] = fmaf(w04, x01.x, fmaf(w05, x01.y, fmaf(w06, x01.z, fmaf(w07, x01.w, acc[m]))));
            acc[m] = fmaf(w10, x10.x, fmaf(w11, x10.y, fmaf(w12, x10.z, fmaf(w13, x10.w, acc[m]))));
            acc[m] = fmaf(w14, x11.x, fmaf(w15, x11.y, fmaf(w16, x11.z, fmaf(w17, x11.w, acc[m]))));
          }
        }
      }
    }
    for (; k8 < k8_total; k8 += 32) {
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

// 4C-1row-wg. 1-WG-per-output-row multi-row BF16 GEMV for small-N slabs (e.g. w_router N=128).
// Saturates all 40 CUs (128 WGs instead of 1 WG in 32x128 WMMA!) while reading W ONCE across M!
// Grid: (N, 1, 1), Block: 128 (4 Wave32 warps). Requires (K & 7) == 0.
template <int32_t kMaxM>
__global__ void __launch_bounds__((kMaxM == 1) ? 32 : 128) k_vellum_bf16_gemv_1row_wg_multirow(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ X,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  const int32_t n = static_cast<int32_t>(blockIdx.x);
  if (n >= N) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const uint4* w_v4 = reinterpret_cast<const uint4*>(
      W_bf16 + static_cast<size_t>(n) * static_cast<size_t>(K));
  const int32_t k8_total = K >> 3;

  if constexpr (kMaxM == 1) {
    float acc0 = 0.0f;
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
      const float4 x0 = *reinterpret_cast<const float4*>(X + col);
      const float4 x1 = *reinterpret_cast<const float4*>(X + col + 4);
      acc0 = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc0))));
      acc0 = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc0))));
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) acc0 += __shfl_xor(acc0, off, 32);
    if (lane == 0) {
      const float b_val = bias ? bias[n] : 0.0f;
      Y[n] = acc0 + b_val;
    }
    return;
  }

  float acc[kMaxM];
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

  for (int32_t k8 = tid; k8 < k8_total; k8 += 128) {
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
    for (int32_t m = 0; m < M && m < kMaxM; ++m) {
      const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K) + col;
      const float4 x0 = *reinterpret_cast<const float4*>(xm);
      const float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
      acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc[m]))));
      acc[m] = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[m]))));
    }
  }

  __shared__ float s_red[4][kMaxM];
  for (int32_t m = 0; m < M && m < kMaxM; ++m) {
    float v = acc[m];
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    if (lane == 0) s_red[wave][m] = v;
  }
  __syncthreads();

  const float b_val = bias ? bias[n] : 0.0f;
  for (int32_t m = tid; m < M && m < kMaxM; m += 128) {
    Y[static_cast<size_t>(m) * static_cast<size_t>(N) + n] =
        s_red[0][m] + s_red[1][m] + s_red[2][m] + s_red[3][m] + b_val;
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

// Shared 4-block/iter vectorized Q8_0 multi-row GEMV core (zero LDS barriers!).
// For kMaxM == 1 hoists FP16 scale `d` out of the 4-element dot (saves 3 VALU muls/4 weights).
template <int32_t kMaxM>
__device__ __forceinline__ void dev_q8_0_row_dot_direct(
    const uint8_t* __restrict__ w_row,
    const float* __restrict__ X,
    int32_t M,
    int32_t K,
    int32_t nblk,
    int32_t lane,
    float (&acc)[kMaxM]) noexcept {
  const int32_t b_sub = lane >> 3;        // 0..3
  const int32_t q4 = (lane & 7) << 2;     // 0, 4, ..., 28
#pragma unroll
  for (int32_t m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

  for (int32_t b = b_sub; b < nblk; b += 4) {
    const uint8_t* blk = w_row + static_cast<size_t>(b) * quant::kQ8_0BlockBytes;
    const float d = dev_f16_to_f32(dev_ld_aligned_u16(blk));
    const uint16_t p0 = dev_ld_aligned_u16(blk + 2 + q4);
    const uint16_t p1 = dev_ld_aligned_u16(blk + 4 + q4);
    const float q0 = static_cast<float>(static_cast<int8_t>(p0 & 0xffu));
    const float q1 = static_cast<float>(static_cast<int8_t>(p0 >> 8u));
    const float q2 = static_cast<float>(static_cast<int8_t>(p1 & 0xffu));
    const float q3 = static_cast<float>(static_cast<int8_t>(p1 >> 8u));
    const size_t col = static_cast<size_t>(b) * 32u + static_cast<size_t>(q4);
    if constexpr (kMaxM == 1) {
      const float4 xv = *reinterpret_cast<const float4*>(X + col);
      acc[0] = fmaf(d, fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, q3 * xv.w))), acc[0]);
    } else {
      const float w0 = d * q0;
      const float w1 = d * q1;
      const float w2 = d * q2;
      const float w3 = d * q3;
#pragma unroll
      for (int32_t m = 0; m < kMaxM; ++m) {
        if (m < M) {
          const float4 xv = *reinterpret_cast<const float4*>(
              X + static_cast<size_t>(m) * static_cast<size_t>(K) + col);
          acc[m] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[m]))));
        }
      }
    }
  }
}

template <int32_t kMaxM>
__device__ __forceinline__ void dev_q8_0_gemv_lds_multirow_impl(
    const uint8_t* __restrict__ W_q8,
    const float* __restrict__ X,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) noexcept {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t n = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (n >= N) return;

  const int32_t nblk = K >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * quant::kQ8_0BlockBytes;
  const uint8_t* w_row = W_q8 + static_cast<size_t>(n) * row_bytes;

  float acc[kMaxM];
  dev_q8_0_row_dot_direct<kMaxM>(w_row, X, M, K, nblk, lane, acc);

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

template <int32_t kMaxM>
__device__ __forceinline__ void dev_q8_0_gemv_lds_fused6_impl(
    FusedQ8Slabs6 slabs,
    const float* __restrict__ X,
    int32_t M,
    int32_t K,
    int32_t n_slabs) noexcept {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g_row = static_cast<int32_t>(blockIdx.x) * 4 + wave;

  const int32_t total_n = slabs.off[n_slabs];
  if (g_row >= total_n) return;
  int32_t si = 0;
#pragma unroll
  for (int32_t s = 0; s < 6; ++s) {
    if (s < n_slabs && g_row >= slabs.off[s]) si = s;
  }
  const int32_t local_n = g_row - slabs.off[si];
  const int32_t slab_n = slabs.n[si];
  const int32_t nblk = K >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * quant::kQ8_0BlockBytes;
  const uint8_t* w_row = slabs.w[si] + static_cast<size_t>(local_n) * row_bytes;
  float* y_dst = slabs.y[si];

  float acc[kMaxM];
  dev_q8_0_row_dot_direct<kMaxM>(w_row, X, M, K, nblk, lane, acc);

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

template <int32_t kMaxM>
__global__ void __launch_bounds__(128) k_vellum_q8_0_gemv_multirow(
    const uint8_t* __restrict__ W_q8,
    const float* __restrict__ X,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  dev_q8_0_gemv_lds_multirow_impl<kMaxM>(W_q8, X, bias, Y, M, N, K);
}

template <int32_t kMaxM>
__global__ void __launch_bounds__(128) k_vellum_q8_0_gemv_lds_multirow(
    const uint8_t* __restrict__ W_q8,
    const float* __restrict__ X,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  dev_q8_0_gemv_lds_multirow_impl<kMaxM>(W_q8, X, bias, Y, M, N, K);
}

template <int32_t kMaxM>
__global__ void __launch_bounds__(128) k_vellum_q8_0_gemv_fused6(
    FusedQ8Slabs6 slabs,
    const float* __restrict__ X,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  dev_q8_0_gemv_lds_fused6_impl<kMaxM>(slabs, X, M, K, n_slabs);
}

template <int32_t kMaxM>
__global__ void __launch_bounds__(128) k_vellum_q8_0_gemv_lds_fused6(
    FusedQ8Slabs6 slabs,
    const float* __restrict__ X,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  dev_q8_0_gemv_lds_fused6_impl<kMaxM>(slabs, X, M, K, n_slabs);
}

__device__ __forceinline__ void dev_prefetch_q8_0_8(
    const uint8_t* __restrict__ blk,
    int32_t in_blk_8,
    int32_t lane,
    float& d_out,
    uint32_t& q_lo,
    uint32_t& q_hi) noexcept {
  const float d_self = ((lane & 3) == 0)
                           ? dev_f16_to_f32(kps::keel::gpu_compat::dev_ld_q8_0_u16(blk))
                           : 0.0f;
  d_out = __shfl(d_self, lane & ~3, 32);
  kps::keel::gpu_compat::dev_ld_q8_0_8b(blk + 2 + in_blk_8, q_lo, q_hi);
}

__device__ __forceinline__ uint4 dev_decode_q8_0_8_bf16_words(
    float d, uint32_t q_lo, uint32_t q_hi) noexcept {
  return make_uint4(
      dev_pack_bf16_pair_finite(d * static_cast<float>(static_cast<int8_t>(q_lo & 0xffu)),
                                d * static_cast<float>(static_cast<int8_t>((q_lo >> 8u) & 0xffu))),
      dev_pack_bf16_pair_finite(d * static_cast<float>(static_cast<int8_t>((q_lo >> 16u) & 0xffu)),
                                d * static_cast<float>(static_cast<int8_t>(q_lo >> 24u))),
      dev_pack_bf16_pair_finite(d * static_cast<float>(static_cast<int8_t>(q_hi & 0xffu)),
                                d * static_cast<float>(static_cast<int8_t>((q_hi >> 8u) & 0xffu))),
      dev_pack_bf16_pair_finite(d * static_cast<float>(static_cast<int8_t>((q_hi >> 16u) & 0xffu)),
                                d * static_cast<float>(static_cast<int8_t>(q_hi >> 24u))));
}

__device__ __forceinline__ uint4 dev_decode_q8_0_8_bf16(
    const uint8_t* __restrict__ blk, int32_t in_blk_8) noexcept {
  const float d = dev_f16_to_f32(kps::keel::gpu_compat::dev_ld_q8_0_u16(blk));
  uint32_t q_lo = 0u, q_hi = 0u;
  kps::keel::gpu_compat::dev_ld_q8_0_8b(blk + 2 + in_blk_8, q_lo, q_hi);
  return dev_decode_q8_0_8_bf16_words(d, q_lo, q_hi);
}

__global__ void __launch_bounds__(128) k_vellum_q8_0_wmma_gemm(
    const uint8_t* __restrict__ W_q8,
    const uint16_t* __restrict__ X_bf16,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  constexpr int32_t kBm = 64;
  constexpr int32_t kBn = 64;
  constexpr int32_t kBk = 32;

  alignas(16) __shared__ uint16_t sX[kBm][kBk + 8];
  alignas(16) __shared__ uint16_t sW[kBn][kBk + 8];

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

  const int32_t ld_r0 = tid >> 2;
  const int32_t ld_c = (tid & 3) << 3;
  const int32_t row_in_16 = lane & 15;
  const size_t row_bytes = static_cast<size_t>(K >> 5) * quant::kQ8_0BlockBytes;

  for (int32_t k0 = 0; k0 < K; k0 += kBk) {
    const int32_t gk = k0 + ld_c;
    const int32_t blk_idx = k0 >> 5;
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
        const uint8_t* blk = W_q8 + static_cast<size_t>(gn_ld) * row_bytes +
                             static_cast<size_t>(blk_idx) * quant::kQ8_0BlockBytes;
        *reinterpret_cast<uint4*>(&sW[lr][ld_c]) = dev_decode_q8_0_8_bf16(blk, ld_c);
      } else {
        *reinterpret_cast<uint4*>(&sW[lr][ld_c]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
#if defined(__CUDACC__)
      const auto fa0 = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], kBk + 8, wm, ks, lane);
      const auto fa1 = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], kBk + 8, wm + 16, ks, lane);
      const auto fb0 = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], kBk + 8, wn, ks, lane);
      const auto fb1 = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], kBk + 8, wn + 16, ks, lane);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fb0, acc[0][0]);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fb1, acc[0][1]);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fb0, acc[1][0]);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fb1, acc[1][1]);
#else
      const bf16_vec16_t fa0 = ld_bf16_frag16(&sX[wm + row_in_16][ks]);
      const bf16_vec16_t fa1 = ld_bf16_frag16(&sX[wm + 16 + row_in_16][ks]);
      const bf16_vec16_t fb0 = ld_bf16_frag16(&sW[wn + row_in_16][ks]);
      const bf16_vec16_t fb1 = ld_bf16_frag16(&sW[wn + 16 + row_in_16][ks]);
      acc[0][0] = wmma_bf16_16x16x16(fa0, fb0, acc[0][0]);
      acc[0][1] = wmma_bf16_16x16x16(fa0, fb1, acc[0][1]);
      acc[1][0] = wmma_bf16_16x16x16(fa1, fb0, acc[1][0]);
      acc[1][1] = wmma_bf16_16x16x16(fa1, fb1, acc[1][1]);
#endif
    }
    __syncthreads();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
    for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = tile_m + wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (gm < M && gn < N) {
          const float b_val = bias ? bias[gn] : 0.0f;
          Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in].v[i] + b_val;
        }
      }
    }
  }
#else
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
#endif
}

// Wave-coalesced 17-uint32 Q8_0 loader & BF16 LDS storer for 2 consecutive blocks (64 K-elements = 68 B).
// 16 consecutive lanes (g = lane & 15, half-wave p = lane >> 4) cooperatively load 1 row (16 uint32s = 64B
// cache line + 1 tail uint32), so each Wave32 loads 2 rows in 100% coalesced 32-bit transactions with zero
// uncoalesced row scatter. Streams 2 row-pairs (4 rows) via 4 scalar VGPRs (zero local arrays -> 0 B spill!).
template <int32_t kStrideCols, bool kSwiz64>
__device__ __forceinline__ void dev_q8_0_wave_load_store_2pairs(
    const uint8_t* __restrict__ W_q8,
    size_t row_bytes,
    int32_t N,
    int32_t tile_n,
    int32_t row_base,
    int32_t b0,
    int32_t nblk,
    bool aligned_68,
    int32_t p,
    int32_t g,
    int32_t base_pair_lane,
    int32_t next_lane,
    uint16_t (*sW)[kStrideCols]) noexcept {
  uint32_t u0 = 0u, l0 = 0u, u1 = 0u, l1 = 0u;
  const int32_t wr0 = row_base + p;
  const int32_t wr1 = row_base + 2 + p;
  const int32_t gn0 = tile_n + wr0;
  const int32_t gn1 = tile_n + wr1;

  if (aligned_68) {
    const size_t blk_off = static_cast<size_t>(b0) * quant::kQ8_0BlockBytes;
    if (gn0 < N) {
      const uint32_t* w32 = reinterpret_cast<const uint32_t*>(
          W_q8 + static_cast<size_t>(gn0) * row_bytes + blk_off);
      u0 = w32[g];
      if (g == 15) l0 = w32[16];
    }
    if (gn1 < N) {
      const uint32_t* w32 = reinterpret_cast<const uint32_t*>(
          W_q8 + static_cast<size_t>(gn1) * row_bytes + blk_off);
      u1 = w32[g];
      if (g == 15) l1 = w32[16];
    }
    auto decode_store = [&](int32_t wr, int32_t gn_w, uint32_t u, uint32_t u_last)
        __attribute__((always_inline)) {
      const uint32_t u_next_shfl = __shfl(u, next_lane, 32);
      const uint32_t u_next = (g < 15) ? u_next_shfl : u_last;
      const uint32_t d_word0 = __shfl(u, base_pair_lane, 32);
      const uint32_t d_word8 = __shfl(u, base_pair_lane + 8, 32);
      const uint16_t d_bits = (g < 8) ? static_cast<uint16_t>(d_word0 & 0xffffu)
                                      : static_cast<uint16_t>(d_word8 >> 16u);
      const uint32_t q4p = (g < 8) ? ((u >> 16u) | (u_next << 16u)) : u_next;
      const float d = (gn_w < N) ? dev_f16_to_f32(d_bits) : 0.0f;
      const int32_t col = kSwiz64 ? ((g << 2) ^ ((wr & 7) << 3)) : (g << 2);
      *reinterpret_cast<uint2*>(&sW[wr][col]) = make_uint2(
          dev_pack_bf16_pair_finite(d * static_cast<float>(static_cast<int8_t>(q4p & 0xffu)),
                                    d * static_cast<float>(static_cast<int8_t>((q4p >> 8u) & 0xffu))),
          dev_pack_bf16_pair_finite(d * static_cast<float>(static_cast<int8_t>((q4p >> 16u) & 0xffu)),
                                    d * static_cast<float>(static_cast<int8_t>(q4p >> 24u))));
    };
    decode_store(wr0, gn0, u0, l0);
    decode_store(wr1, gn1, u1, l1);
  } else {
    const int32_t b_idx = b0 + (g >> 3);
    const int32_t q_off = (g & 7) << 2;
    auto ld_fb = [&](int32_t gn_w, uint32_t& u_out, uint32_t& d_out) __attribute__((always_inline)) {
      if (gn_w < N && b_idx < nblk) {
        const uint8_t* blk = W_q8 + static_cast<size_t>(gn_w) * row_bytes +
                             static_cast<size_t>(b_idx) * quant::kQ8_0BlockBytes;
        d_out = static_cast<uint32_t>(kps::keel::gpu_compat::dev_ld_q8_0_u16(blk));
        const uint8_t* qp = blk + 2 + q_off;
        const uint16_t lo16 = *reinterpret_cast<const uint16_t*>(qp);
        const uint16_t hi16 = *reinterpret_cast<const uint16_t*>(qp + 2);
        u_out = static_cast<uint32_t>(lo16) | (static_cast<uint32_t>(hi16) << 16u);
      }
    };
    ld_fb(gn0, u0, l0);
    ld_fb(gn1, u1, l1);
    auto st_fb = [&](int32_t wr, uint32_t q4p, uint32_t d_raw) __attribute__((always_inline)) {
      const float d = (d_raw != 0u) ? dev_f16_to_f32(static_cast<uint16_t>(d_raw)) : 0.0f;
      const int32_t col = kSwiz64 ? ((g << 2) ^ ((wr & 7) << 3)) : (g << 2);
      *reinterpret_cast<uint2*>(&sW[wr][col]) = make_uint2(
          dev_pack_bf16_pair_finite(d * static_cast<float>(static_cast<int8_t>(q4p & 0xffu)),
                                    d * static_cast<float>(static_cast<int8_t>((q4p >> 8u) & 0xffu))),
          dev_pack_bf16_pair_finite(d * static_cast<float>(static_cast<int8_t>((q4p >> 16u) & 0xffu)),
                                    d * static_cast<float>(static_cast<int8_t>(q4p >> 24u))));
    };
    st_fb(wr0, u0, l0);
    st_fb(wr1, u1, l1);
  }
}

// Shared 128x128x64 XOR-swizzled (exact 32 KiB LDS -> 2 WGs/CU) Q8_0 BF16 WMMA body with
// wave-coalesced 17-uint32 weight loading (eliminating 8-row scatter; 0 register spills!).
__device__ __forceinline__ void dev_vellum_q8_0_wmma_128x128_impl(
    const uint8_t* __restrict__ W_q8,
    const uint16_t* __restrict__ X_bf16,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t tile_m,
    int32_t tile_n) noexcept {
  constexpr int32_t kBm = 128;
  constexpr int32_t kBn = 128;
  constexpr int32_t kBk = 64;

  // Exact 32,768 B LDS (16,384 + 16,384), XOR-swizzled for 0 bank conflicts on RDNA3.5 & Ampere.
  __shared__ alignas(16) uint16_t sX[kBm][kBk];
  __shared__ alignas(16) uint16_t sW[kBn][kBk];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 32;

  f32_vec8_t acc[4][2];
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t nblk = K >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * quant::kQ8_0BlockBytes;

  const int32_t ld_r0 = tid >> 3;
  const int32_t ld_c = (tid & 7) << 3;
  const int32_t swz_x = ld_c ^ ((ld_r0 & 7) << 3);
  const int32_t p = lane >> 4;
  const int32_t g = lane & 15;
  const int32_t base_pair_lane = p << 4;
  const int32_t next_lane = base_pair_lane + ((g < 15) ? (g + 1) : 15);
  const int32_t w_row_base = wave * 16;
  const bool w_aligned_68 = (((nblk & 1) == 0) && ((reinterpret_cast<uintptr_t>(W_q8) & 3u) == 0u));

  auto load_x_row = [&](int32_t dr, int32_t k0, bool k_ok) noexcept -> uint4 {
    const int32_t gm = tile_m + ld_r0 + dr;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (gm < M && k_ok) {
      v = *reinterpret_cast<const uint4*>(
          X_bf16 + static_cast<size_t>(gm) * static_cast<size_t>(K) + static_cast<size_t>(k0 + ld_c));
    }
    return v;
  };

  uint4 px0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 px1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 px2 = make_uint4(0u, 0u, 0u, 0u);
  uint4 px3 = make_uint4(0u, 0u, 0u, 0u);
#if defined(__gfx1151__)
  // For full Inkwell projection tiles each lane consumes eight Q8 values.
  // The packed block starts on a two-byte boundary, not necessarily four.
  const bool stream_q8 = M >= kBm && (K == 4608 || K == 6144) && tile_n + kBn <= N;
  struct PackedLane {
    uint16_t scale;
    uint2 words;
  };
  PackedLane next_w[4];
  auto fetch_w = [&](int32_t b) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const auto* blk = W_q8 + static_cast<size_t>(tile_n + ld_r0 + 32 * r) * row_bytes +
                        static_cast<size_t>(b + (ld_c >> 5)) * quant::kQ8_0BlockBytes;
      __builtin_memcpy(&next_w[r].scale, blk, sizeof(uint16_t));
      __builtin_memcpy(&next_w[r].words, blk + 2 + (ld_c & 31), sizeof(uint2));
    }
  };
  if (stream_q8) fetch_w(0);
#endif
  if (nblk > 0) {
    const bool k_ok0 = (ld_c + 8 <= K);
    px0 = load_x_row(0, 0, k_ok0);
    px1 = load_x_row(32, 0, k_ok0);
    px2 = load_x_row(64, 0, k_ok0);
    px3 = load_x_row(96, 0, k_ok0);
  }

  for (int32_t b0 = 0; b0 < nblk; b0 += 2) {
    *reinterpret_cast<uint4*>(&sX[ld_r0][swz_x]) = px0;
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 32][swz_x]) = px1;
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 64][swz_x]) = px2;
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 96][swz_x]) = px3;

#if defined(__gfx1151__)
    if (stream_q8) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const auto v = next_w[r];
        *reinterpret_cast<uint4*>(&sW[ld_r0 + 32 * r][swz_x]) =
            dev_decode_q8_0_8_bf16_words(dev_f16_to_f32(v.scale), v.words.x, v.words.y);
      }
    } else
#endif
    {
      const bool aligned_68 = ((b0 + 1) < nblk) && w_aligned_68;
#pragma unroll
      for (int32_t ri = 0; ri < 16; ri += 4) {
        dev_q8_0_wave_load_store_2pairs<kBk, true>(
            W_q8, row_bytes, N, tile_n, w_row_base + ri, b0, nblk, aligned_68,
            p, g, base_pair_lane, next_lane, sW);
      }
    }
    lds_wg_barrier();

    const bool has_next = (b0 + 2 < nblk);
    if (has_next) {
#if defined(__gfx1151__)
      if (stream_q8) fetch_w(b0 + 2);
#endif
      const int32_t next_k0 = (b0 + 2) << 5;
      const bool next_k_ok = (next_k0 + ld_c + 8 <= K);
      px0 = load_x_row(0, next_k0, next_k_ok);
      px1 = load_x_row(32, next_k0, next_k_ok);
      px2 = load_x_row(64, next_k0, next_k_ok);
      px3 = load_x_row(96, next_k0, next_k_ok);
    }

#if defined(__CUDACC__)
#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const auto fb0 = kps::keel::gpu_compat::ld_ampere_b_swiz64(sW, wn, ks, lane);
      const auto fb1 = kps::keel::gpu_compat::ld_ampere_b_swiz64(sW, wn + 16, ks, lane);
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        const auto fa = kps::keel::gpu_compat::ld_ampere_a_swiz64(sX, wm + im * 16, ks, lane);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb0, acc[im][0]);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb1, acc[im][1]);
      }
    }
#else
    const int32_t row_in_16 = lane & 15;
    const int32_t row_swz = (row_in_16 & 7) << 3;
#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
      const int32_t ks0 = ks ^ row_swz;
      const int32_t ks1 = (ks + 8) ^ row_swz;
      const bf16_vec16_t fb0 = ld_bf16_frag16_2x8(&sW[wn + row_in_16][ks0], &sW[wn + row_in_16][ks1]);
      const bf16_vec16_t fb1 = ld_bf16_frag16_2x8(&sW[wn + 16 + row_in_16][ks0], &sW[wn + 16 + row_in_16][ks1]);
#pragma unroll
      for (int32_t im = 0; im < 4; im += 2) {
        const bf16_vec16_t fa0 =
            ld_bf16_frag16_2x8(&sX[wm + im * 16 + row_in_16][ks0], &sX[wm + im * 16 + row_in_16][ks1]);
        const bf16_vec16_t fa1 =
            ld_bf16_frag16_2x8(&sX[wm + (im + 1) * 16 + row_in_16][ks0], &sX[wm + (im + 1) * 16 + row_in_16][ks1]);
        acc[im][0] = wmma_bf16_16x16x16(fa0, fb0, acc[im][0]);
        acc[im][1] = wmma_bf16_16x16x16(fa0, fb1, acc[im][1]);
        acc[im + 1][0] = wmma_bf16_16x16x16(fa1, fb0, acc[im + 1][0]);
        acc[im + 1][1] = wmma_bf16_16x16x16(fa1, fb1, acc[im + 1][1]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
#endif
    if (has_next) lds_wg_barrier();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
    for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = tile_m + wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (gm < M && gn < N) {
          const float b_val = bias ? bias[gn] : 0.0f;
          Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in].v[i] + b_val;
        }
      }
    }
  }
#else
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
#endif
}

__global__ void __launch_bounds__(256, 1) k_vellum_q8_0_wmma_gemm_128x128(
    const uint8_t* __restrict__ W_q8,
    const uint16_t* __restrict__ X_bf16,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * 128;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;
  if (tile_m >= M || tile_n >= N) return;
  dev_vellum_q8_0_wmma_128x128_impl(W_q8, X_bf16, bias, Y, M, N, K, tile_m, tile_n);
}

__global__ void __launch_bounds__(256, 1) k_vellum_q8_0_wmma_gemm_128x128_fused6(
    FusedQ8Slabs6 slabs,
    const uint16_t* __restrict__ X_bf16,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  constexpr int32_t kBm = 128;
  constexpr int32_t kBn = 128;
  constexpr int32_t kGroupN = 28;

  const int32_t n_m_tiles = (M + kBm - 1) / kBm;
  const int32_t total_n_tiles = slabs.off[n_slabs];
  const int32_t gn_start = static_cast<int32_t>(blockIdx.y) * kGroupN;
  const int32_t gn_rem = total_n_tiles - gn_start;
  const int32_t gn_len = (gn_rem < kGroupN) ? gn_rem : kGroupN;
  const int32_t lin = static_cast<int32_t>(blockIdx.x);
  if (gn_len <= 0 || lin >= n_m_tiles * gn_len) return;

  const int32_t m_tile = lin / gn_len;
  const int32_t g_n_tile = gn_start + (lin - m_tile * gn_len);

  int32_t si = 0;
#pragma unroll
  for (int32_t s = 0; s < 6; ++s) {
    if (s < n_slabs && g_n_tile >= slabs.off[s]) si = s;
  }
  const uint8_t* __restrict__ W_q8 = slabs.w[si];
  float* __restrict__ Y = slabs.y[si];
  const int32_t N = slabs.n[si];
  const int32_t tile_n = (g_n_tile - slabs.off[si]) * kBn;
  const int32_t tile_m = m_tile * kBm;
  dev_vellum_q8_0_wmma_128x128_impl(W_q8, X_bf16, nullptr, Y, M, N, K, tile_m, tile_n);
}

// 256x128 (kBk=32, 4x4 wave tiles = 0.50 LDS frags/WMMA) Fused6 Q8_0 WMMA GEMM for large prefill
// (M >= 512). Halves Q8_0 weight reads, Q8_0 dequant ALU, and WG count vs 128x128 while staying in
// 24,576 B <= 32 KiB LDS and preserving exact FP32 WMMA accumulation order.
__global__ void __launch_bounds__(256) k_vellum_q8_0_wmma_gemm_256x128_fused6(
    FusedQ8Slabs6 slabs,
    const uint16_t* __restrict__ X_bf16,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  constexpr int32_t kBm = 256;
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

  const int32_t m_tile = lin / gn_len;
  const int32_t g_n_tile = gn_start + (lin - m_tile * gn_len);

  int32_t si = 0;
#pragma unroll
  for (int32_t s = 0; s < 6; ++s) {
    if (s < n_slabs && g_n_tile >= slabs.off[s]) si = s;
  }
  const uint8_t* __restrict__ W_q8 = slabs.w[si];
  float* __restrict__ Y = slabs.y[si];
  const int32_t N = slabs.n[si];
  const int32_t tile_n = (g_n_tile - slabs.off[si]) * kBn;
  const int32_t tile_m = m_tile * kBm;
  if (tile_m >= M || tile_n >= N) return;

  alignas(16) __shared__ uint16_t sX[kBm][kBk];  // 16,384 B (XOR-swizzled)
  alignas(16) __shared__ uint16_t sW[kBn][kBk];  //  8,192 B (XOR-swizzled)

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 64;  // 0, 64, 128, 192
  const int32_t wn = (wave & 1) * 64;   // 0, 64
  const int32_t row_in_16 = lane & 15;

  f32_vec8_t acc[4][4]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 4; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t nblk = K >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * quant::kQ8_0BlockBytes;

  const int32_t ld_r0 = tid >> 2;        // 0..63
  const int32_t ld_c = (tid & 3) << 3;   // 0, 8, 16, 24
  const int32_t swz = dev_swiz32(ld_r0, ld_c);

  const uint16_t* px_ptr0 = (tile_m + ld_r0 < M)
      ? (X_bf16 + static_cast<size_t>(tile_m + ld_r0) * static_cast<size_t>(K) + ld_c) : nullptr;
  const uint16_t* px_ptr1 = (tile_m + ld_r0 + 64 < M)
      ? (X_bf16 + static_cast<size_t>(tile_m + ld_r0 + 64) * static_cast<size_t>(K) + ld_c) : nullptr;
  const uint16_t* px_ptr2 = (tile_m + ld_r0 + 128 < M)
      ? (X_bf16 + static_cast<size_t>(tile_m + ld_r0 + 128) * static_cast<size_t>(K) + ld_c) : nullptr;
  const uint16_t* px_ptr3 = (tile_m + ld_r0 + 192 < M)
      ? (X_bf16 + static_cast<size_t>(tile_m + ld_r0 + 192) * static_cast<size_t>(K) + ld_c) : nullptr;

  const uint8_t* pw_ptr0 = (tile_n + ld_r0 < N)
      ? (W_q8 + static_cast<size_t>(tile_n + ld_r0) * row_bytes) : nullptr;
  const uint8_t* pw_ptr1 = (tile_n + ld_r0 + 64 < N)
      ? (W_q8 + static_cast<size_t>(tile_n + ld_r0 + 64) * row_bytes) : nullptr;

  struct PackedLaneQ8 {
    uint16_t scale;
    uint2 words;
  };
  auto fetch_w_row = [&](const uint8_t* base, int32_t b) __attribute__((always_inline)) -> PackedLaneQ8 {
    PackedLaneQ8 out{0u, make_uint2(0u, 0u)};
    if (base) {
      const uint8_t* blk = base + static_cast<size_t>(b) * quant::kQ8_0BlockBytes;
      __builtin_memcpy(&out.scale, blk, sizeof(uint16_t));
      __builtin_memcpy(&out.words, blk + 2 + ld_c, sizeof(uint2));
    }
    return out;
  };

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 px0 = z4, px1 = z4, px2 = z4, px3 = z4;
  PackedLaneQ8 pw0{0u, make_uint2(0u, 0u)}, pw1{0u, make_uint2(0u, 0u)};
  if (nblk > 0) {
    if (px_ptr0) px0 = *reinterpret_cast<const uint4*>(px_ptr0);
    if (px_ptr1) px1 = *reinterpret_cast<const uint4*>(px_ptr1);
    if (px_ptr2) px2 = *reinterpret_cast<const uint4*>(px_ptr2);
    if (px_ptr3) px3 = *reinterpret_cast<const uint4*>(px_ptr3);
    pw0 = fetch_w_row(pw_ptr0, 0);
    pw1 = fetch_w_row(pw_ptr1, 0);
  }

#if defined(__gfx1151__)
#pragma unroll 1
#endif
  for (int32_t b0 = 0; b0 < nblk; ++b0) {
    *reinterpret_cast<uint4*>(&sX[ld_r0][swz]) = px0;
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 64][swz]) = px1;
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 128][swz]) = px2;
    *reinterpret_cast<uint4*>(&sX[ld_r0 + 192][swz]) = px3;
    *reinterpret_cast<uint4*>(&sW[ld_r0][swz]) =
        pw_ptr0 ? dev_decode_q8_0_8_bf16_words(dev_f16_to_f32(pw0.scale), pw0.words.x, pw0.words.y) : z4;
    *reinterpret_cast<uint4*>(&sW[ld_r0 + 64][swz]) =
        pw_ptr1 ? dev_decode_q8_0_8_bf16_words(dev_f16_to_f32(pw1.scale), pw1.words.x, pw1.words.y) : z4;
    lds_wg_barrier();

    const bool has_next = (b0 + 1 < nblk);
    if (has_next) {
      const int32_t next_k0 = (b0 + 1) << 5;
      if (px_ptr0) px0 = *reinterpret_cast<const uint4*>(px_ptr0 + next_k0);
      if (px_ptr1) px1 = *reinterpret_cast<const uint4*>(px_ptr1 + next_k0);
      if (px_ptr2) px2 = *reinterpret_cast<const uint4*>(px_ptr2 + next_k0);
      if (px_ptr3) px3 = *reinterpret_cast<const uint4*>(px_ptr3 + next_k0);
      pw0 = fetch_w_row(pw_ptr0, b0 + 1);
      pw1 = fetch_w_row(pw_ptr1, b0 + 1);
    }

    if (tile_m + wm < M) {
#pragma unroll 1
      for (int32_t ks = 0; ks < 32; ks += 16) {
#if defined(__CUDACC__)
        const auto fb0 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sW, wn, ks, lane);
        const auto fb1 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sW, wn + 16, ks, lane);
        const auto fb2 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sW, wn + 32, ks, lane);
        const auto fb3 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sW, wn + 48, ks, lane);
#pragma unroll
        for (int32_t im = 0; im < 4; ++im) {
          const auto fa = kps::keel::gpu_compat::ld_ampere_a_swiz32(sX, wm + im * 16, ks, lane);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb0, acc[im][0]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb1, acc[im][1]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb2, acc[im][2]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb3, acc[im][3]);
        }
#else
        const bf16_vec16_t fb0 = ld_bf16_frag16_swiz32(sW, wn + row_in_16, ks);
        const bf16_vec16_t fb1 = ld_bf16_frag16_swiz32(sW, wn + 16 + row_in_16, ks);
        const bf16_vec16_t fb2 = ld_bf16_frag16_swiz32(sW, wn + 32 + row_in_16, ks);
        const bf16_vec16_t fb3 = ld_bf16_frag16_swiz32(sW, wn + 48 + row_in_16, ks);
#pragma unroll
        for (int32_t im = 0; im < 4; ++im) {
          const bf16_vec16_t fa = ld_bf16_frag16_swiz32(sX, wm + im * 16 + row_in_16, ks);
          acc[im][0] = wmma_bf16_16x16x16(fa, fb0, acc[im][0]);
          acc[im][1] = wmma_bf16_16x16x16(fa, fb1, acc[im][1]);
          acc[im][2] = wmma_bf16_16x16x16(fa, fb2, acc[im][2]);
          acc[im][3] = wmma_bf16_16x16x16(fa, fb3, acc[im][3]);
        }
        __builtin_amdgcn_sched_barrier(0);
#endif
      }
    }
    if (has_next) lds_wg_barrier();
  }

  if (tile_m + wm >= M) return;
#if defined(__CUDACC__)
#pragma unroll
  for (int32_t in = 0; in < 4; ++in) {
#pragma unroll
    for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t gm = tile_m + wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (gm < M && gn < N) {
          Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in].v[i];
        }
      }
    }
  }
#else
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 4; ++in) {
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
#endif
}

// Quantize BF16 [R, K] (K % 128 == 0) into TurboQuant FWHT-128 INT4 layout:
//   dst[0 .. R*(K/128)*64)           : uint4[R][K/128][4] packed signed int4 nibbles
//   dst[R*(K/128)*64 .. R*(K/128)*68): float[R][K/128] per-128 scales
// Grid: (K / 128, (R + 7) / 8, 1), Block: 256 (8 Wave32s = 8 rows per WG).
__global__ void __launch_bounds__(256) k_vellum_tq4_fwht128_quant_bf16(
    const uint16_t* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_tq4,
    int32_t R,
    int32_t K) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.y) * 8 + wave;
  const int32_t blk = static_cast<int32_t>(blockIdx.x);
  const int32_t nblk = K >> 7;
  if (row >= R || blk >= nblk) return;

  const uint2 u = *reinterpret_cast<const uint2*>(
      src_bf16 + static_cast<size_t>(row) * static_cast<size_t>(K) +
      static_cast<size_t>(blk << 7) + static_cast<size_t>(lane << 2));
  const float4 v = make_float4(
      dev_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu)),
      dev_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u)),
      dev_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu)),
      dev_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u)));
  uint16_t q16 = 0u;
  float sc = 0.0f;
  tq_kv::dev_tq4_fwht128_quant_wave32(v, lane, q16, sc);

  const uint32_t partner = __shfl_down(static_cast<uint32_t>(q16), 1, 32);
  const size_t blk_idx = static_cast<size_t>(row) * static_cast<size_t>(nblk) + static_cast<size_t>(blk);
  if ((lane & 1) == 0) {
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_tq4 + blk_idx * 64u);
    dst_u32[lane >> 1] = static_cast<uint32_t>(q16) | (partner << 16u);
  }
  if (lane == 0) {
    float* dst_sc = reinterpret_cast<float*>(dst_tq4 + tq_kv::tq4_fwht128_q_bytes(R, K));
    dst_sc[blk_idx] = sc;
  }
}

// Quantize Q8_0 [R, K] (K % 128 == 0) into TurboQuant FWHT-128 INT4 layout (runs once at load time).
// Grid: (K / 128, (R + 7) / 8, 1), Block: 256 (8 Wave32s = 8 rows per WG).
__global__ void __launch_bounds__(256) k_vellum_tq4_fwht128_quant_q8_0(
    const uint8_t* __restrict__ src_q8,
    uint8_t* __restrict__ dst_tq4,
    int32_t R,
    int32_t K) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.y) * 8 + wave;
  const int32_t blk = static_cast<int32_t>(blockIdx.x);
  const int32_t nblk = K >> 7;
  if (row >= R || blk >= nblk) return;

  const size_t row_bytes = static_cast<size_t>(K >> 5) * quant::kQ8_0BlockBytes;
  const int32_t q8_blk = (blk << 2) + (lane >> 3);
  const int32_t sub = (lane & 7) << 2;
  const uint8_t* bptr = src_q8 + static_cast<size_t>(row) * row_bytes +
                        static_cast<size_t>(q8_blk) * quant::kQ8_0BlockBytes;
  uint16_t d_f16 = 0u;
  __builtin_memcpy(&d_f16, bptr, sizeof(uint16_t));
  const float d = dev_f16_to_f32(d_f16);
  const int8_t* qs = reinterpret_cast<const int8_t*>(bptr + 2 + sub);
  const float4 v = make_float4(
      static_cast<float>(qs[0]) * d,
      static_cast<float>(qs[1]) * d,
      static_cast<float>(qs[2]) * d,
      static_cast<float>(qs[3]) * d);

  uint16_t q16 = 0u;
  float sc = 0.0f;
  tq_kv::dev_tq4_fwht128_quant_wave32(v, lane, q16, sc);

  const uint32_t partner = __shfl_down(static_cast<uint32_t>(q16), 1, 32);
  const size_t blk_idx = static_cast<size_t>(row) * static_cast<size_t>(nblk) + static_cast<size_t>(blk);
  if ((lane & 1) == 0) {
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_tq4 + blk_idx * 64u);
    dst_u32[lane >> 1] = static_cast<uint32_t>(q16) | (partner << 16u);
  }
  if (lane == 0) {
    float* dst_sc = reinterpret_cast<float*>(dst_tq4 + tq_kv::tq4_fwht128_q_bytes(R, K));
    dst_sc[blk_idx] = sc;
  }
}

// Quantize BF16 [R, K] (K % 128 == 0) into plain (no-FWHT) per-128 symmetric INT4 layout
// (same 68 B / 128-elem layout as tq4_fwht128, with least-squares scale) for Direct E8 MoE prefill.
// Grid: (K / 128, (R + 7) / 8, 1), Block: 256 (8 Wave32s = 8 rows per WG).
__global__ void __launch_bounds__(256) k_vellum_i4_blk128_quant_bf16(
    const uint16_t* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_i4,
    int32_t R,
    int32_t K) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.y) * 8 + wave;
  const int32_t blk = static_cast<int32_t>(blockIdx.x);
  const int32_t nblk = K >> 7;
  if (row >= R || blk >= nblk) return;

  const uint2 u = *reinterpret_cast<const uint2*>(
      src_bf16 + static_cast<size_t>(row) * static_cast<size_t>(K) +
      static_cast<size_t>(blk << 7) + static_cast<size_t>(lane << 2));
  const float4 v = make_float4(
      dev_bf16_to_f32(static_cast<uint16_t>(u.x & 0xffffu)),
      dev_bf16_to_f32(static_cast<uint16_t>(u.x >> 16u)),
      dev_bf16_to_f32(static_cast<uint16_t>(u.y & 0xffffu)),
      dev_bf16_to_f32(static_cast<uint16_t>(u.y >> 16u)));
  uint16_t q16 = 0u;
  float sc = 0.0f;
  tq_kv::dev_i4_blk128_quant_wave32(v, lane, q16, sc);

  const uint32_t partner = __shfl_down(static_cast<uint32_t>(q16), 1, 32);
  const size_t blk_idx = static_cast<size_t>(row) * static_cast<size_t>(nblk) + static_cast<size_t>(blk);
  if ((lane & 1) == 0) {
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_i4 + blk_idx * 64u);
    dst_u32[lane >> 1] = static_cast<uint32_t>(q16) | (partner << 16u);
  }
  if (lane == 0) {
    float* dst_sc = reinterpret_cast<float*>(dst_i4 + tq_kv::tq4_fwht128_q_bytes(R, K));
    dst_sc[blk_idx] = sc;
  }
}

// 256x128x128 TurboQuant FWHT-128 INT4 WMMA Fused6 GEMM (gfx1151 110.8 TOPS/s pipe -> ~80 TOPS/s real).
// 0 spills, 239 VGPRs, 26,112 B LDS, L2 super-tiled (kGroupN=12). Reuses FusedQ8Slabs6 ABI where
// slabs.w[si] points to unified tq4_fwht128 buffer ([q_i4 | scales]).
__global__ void __launch_bounds__(256) k_vellum_tq4_i4_wmma_gemm_256x128x128_fused6(
    FusedQ8Slabs6 slabs,
    const uint8_t* __restrict__ X_tq4,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
#if defined(__gfx1151__)
  using i32_vec2_t = int32_t __attribute__((ext_vector_type(2)));
  using i32_vec8_t = int32_t __attribute__((ext_vector_type(8)));

  constexpr int32_t kBm = 256;
  constexpr int32_t kBn = 128;
  constexpr int32_t kGroupN = 12;

  const int32_t n_m_tiles = (M + kBm - 1) / kBm;
  int32_t total_n_tiles = slabs.off[1];
#pragma unroll
  for (int32_t s = 2; s <= 6; ++s) {
    if (s == n_slabs) total_n_tiles = slabs.off[s];
  }
  const int32_t gn_start = static_cast<int32_t>(blockIdx.y) * kGroupN;
  const int32_t gn_rem = total_n_tiles - gn_start;
  const int32_t gn_len = (gn_rem < kGroupN) ? gn_rem : kGroupN;
  const int32_t lin = static_cast<int32_t>(blockIdx.x);
  if (gn_len <= 0 || lin >= n_m_tiles * gn_len) return;

  const int32_t m_tile = lin / gn_len;
  const int32_t g_n_tile = gn_start + (lin - m_tile * gn_len);

  const uint8_t* __restrict__ W_tq4 = slabs.w[0];
  float* __restrict__ Y = slabs.y[0];
  int32_t N = slabs.n[0];
  int32_t slab_off = slabs.off[0];
#pragma unroll
  for (int32_t s = 1; s < 6; ++s) {
    if (s < n_slabs && g_n_tile >= slabs.off[s]) {
      W_tq4 = slabs.w[s];
      Y = slabs.y[s];
      N = slabs.n[s];
      slab_off = slabs.off[s];
    }
  }
  const int32_t tile_n = (g_n_tile - slab_off) * kBn;
  const int32_t tile_m = m_tile * kBm;
  if (tile_m >= M || tile_n >= N) return;

  alignas(16) __shared__ uint4 sX[kBm][4];  // 16,384 B (XOR-swizzled)
  alignas(16) __shared__ uint4 sW[kBn][4];  //  8,192 B (XOR-swizzled)
  alignas(16) __shared__ float sSx[kBm];    //  1,024 B
  alignas(16) __shared__ float sSw[kBn];    //    512 B

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 64;
  const int32_t wn = (wave & 1) * 64;
  const int32_t row16 = lane & 15;
  const int32_t col16 = lane & 15;
  const int32_t half = lane >> 4;
  const int32_t sw_r = row16 & 3;

  f32_vec8_t acc[4][4]{};
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 4; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t nblk = K >> 7;
  const uint4* __restrict__ X_i4 = reinterpret_cast<const uint4*>(X_tq4);
  const float* __restrict__ Sx = reinterpret_cast<const float*>(X_tq4 + tq_kv::tq4_fwht128_q_bytes(M, K));
  const uint4* __restrict__ W_i4 = reinterpret_cast<const uint4*>(W_tq4);
  const float* __restrict__ Sw = reinterpret_cast<const float*>(W_tq4 + tq_kv::tq4_fwht128_q_bytes(N, K));

  const int32_t r0 = tid >> 2;  // 0..63
  const int32_t c4 = tid & 3;   // 0..3
  const int32_t swz = c4 ^ (r0 & 3);
  const size_t stride_u4 = static_cast<size_t>(nblk) * 4u;

  const uint4* __restrict__ px0 = (tile_m + r0 < M) ? (X_i4 + static_cast<size_t>(tile_m + r0) * stride_u4 + c4) : nullptr;
  const uint4* __restrict__ px1 = (tile_m + r0 + 64 < M) ? (X_i4 + static_cast<size_t>(tile_m + r0 + 64) * stride_u4 + c4) : nullptr;
  const uint4* __restrict__ px2 = (tile_m + r0 + 128 < M) ? (X_i4 + static_cast<size_t>(tile_m + r0 + 128) * stride_u4 + c4) : nullptr;
  const uint4* __restrict__ px3 = (tile_m + r0 + 192 < M) ? (X_i4 + static_cast<size_t>(tile_m + r0 + 192) * stride_u4 + c4) : nullptr;
  const uint4* __restrict__ pw0 = (tile_n + r0 < N) ? (W_i4 + static_cast<size_t>(tile_n + r0) * stride_u4 + c4) : nullptr;
  const uint4* __restrict__ pw1 = (tile_n + r0 + 64 < N) ? (W_i4 + static_cast<size_t>(tile_n + r0 + 64) * stride_u4 + c4) : nullptr;
  const float* __restrict__ psx = (tile_m + tid < M) ? (Sx + static_cast<size_t>(tile_m + tid) * static_cast<size_t>(nblk)) : nullptr;
  const float* __restrict__ psw = (tid < 128 && tile_n + tid < N) ? (Sw + static_cast<size_t>(tile_n + tid) * static_cast<size_t>(nblk)) : nullptr;

  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 vx0 = z4, vx1 = z4, vx2 = z4, vx3 = z4;
  uint4 vw0 = z4, vw1 = z4;
  float vsx = 0.0f, vsw = 0.0f;
  if (nblk > 0) {
    if (px0) vx0 = px0[0];
    if (px1) vx1 = px1[0];
    if (px2) vx2 = px2[0];
    if (px3) vx3 = px3[0];
    if (pw0) vw0 = pw0[0];
    if (pw1) vw1 = pw1[0];
    if (psx) vsx = psx[0];
    if (psw) vsw = psw[0];
  }

#pragma unroll 1
  for (int32_t b = 0; b < nblk; ++b) {
    sX[r0][swz] = vx0;
    sX[r0 + 64][swz] = vx1;
    sX[r0 + 128][swz] = vx2;
    sX[r0 + 192][swz] = vx3;
    sW[r0][swz] = vw0;
    sW[r0 + 64][swz] = vw1;
    sSx[tid] = vsx;
    if (tid < 128) sSw[tid] = vsw;
    lds_wg_barrier();

    const int32_t nb = b + 1;
    if (nb < nblk) {
      const size_t off = static_cast<size_t>(nb) * 4u;
      if (px0) vx0 = px0[off];
      if (px1) vx1 = px1[off];
      if (px2) vx2 = px2[off];
      if (px3) vx3 = px3[off];
      if (pw0) vw0 = pw0[off];
      if (pw1) vw1 = pw1[off];
      if (psx) vsx = psx[nb];
      if (psw) vsw = psw[nb];
    }

    const float sw0 = sSw[wn + col16];
    const float sw1 = sSw[wn + 16 + col16];
    const float sw2 = sSw[wn + 32 + col16];
    const float sw3 = sSw[wn + 48 + col16];
    const int32_t rb0 = wn + row16;

    auto do_im = [&](int32_t im, f32_vec8_t& c0, f32_vec8_t& c1, f32_vec8_t& c2, f32_vec8_t& c3)
        __attribute__((always_inline)) {
      i32_vec8_t t0 = {}, t1 = {}, t2 = {}, t3 = {};
      const int32_t ra = wm + im * 16 + row16;
#pragma unroll 1
      for (int32_t q = 0; q < 4; ++q) {
        const int32_t sq = q ^ sw_r;
        const uint4 aq = sX[ra][sq];
        const uint4 b0q = sW[rb0][sq];
        const uint4 b1q = sW[rb0 + 16][sq];
        const uint4 b2q = sW[rb0 + 32][sq];
        const uint4 b3q = sW[rb0 + 48][sq];
        const i32_vec2_t fa0 = {static_cast<int32_t>(aq.x), static_cast<int32_t>(aq.y)};
        const i32_vec2_t fb0 = {static_cast<int32_t>(b0q.x), static_cast<int32_t>(b0q.y)};
        const i32_vec2_t fb1 = {static_cast<int32_t>(b1q.x), static_cast<int32_t>(b1q.y)};
        const i32_vec2_t fb2 = {static_cast<int32_t>(b2q.x), static_cast<int32_t>(b2q.y)};
        const i32_vec2_t fb3 = {static_cast<int32_t>(b3q.x), static_cast<int32_t>(b3q.y)};
        t0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, fb0, t0, false);
        t1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, fb1, t1, false);
        t2 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, fb2, t2, false);
        t3 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0, true, fb3, t3, false);
        const i32_vec2_t fa1 = {static_cast<int32_t>(aq.z), static_cast<int32_t>(aq.w)};
        const i32_vec2_t fb0h = {static_cast<int32_t>(b0q.z), static_cast<int32_t>(b0q.w)};
        const i32_vec2_t fb1h = {static_cast<int32_t>(b1q.z), static_cast<int32_t>(b1q.w)};
        const i32_vec2_t fb2h = {static_cast<int32_t>(b2q.z), static_cast<int32_t>(b2q.w)};
        const i32_vec2_t fb3h = {static_cast<int32_t>(b3q.z), static_cast<int32_t>(b3q.w)};
        t0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, fb0h, t0, false);
        t1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, fb1h, t1, false);
        t2 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, fb2h, t2, false);
        t3 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1, true, fb3h, t3, false);
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const float sx = sSx[wm + im * 16 + i * 2 + half];
        c0[i] = fmaf(sx * sw0, static_cast<float>(t0[i]), c0[i]);
        c1[i] = fmaf(sx * sw1, static_cast<float>(t1[i]), c1[i]);
        c2[i] = fmaf(sx * sw2, static_cast<float>(t2[i]), c2[i]);
        c3[i] = fmaf(sx * sw3, static_cast<float>(t3[i]), c3[i]);
      }
    };
    do_im(0, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
    do_im(1, acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
    do_im(2, acc[2][0], acc[2][1], acc[2][2], acc[2][3]);
    do_im(3, acc[3][0], acc[3][1], acc[3][2], acc[3][3]);
    if (nb < nblk) lds_wg_barrier();
  }

  if (tile_m + wm >= M) return;
#pragma unroll
  for (int32_t in = 0; in < 4; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col16;
    if (gn < N) {
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = tile_m + wm + im * 16 + i * 2 + half;
          if (gm < M) {
            Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[im][in][i];
          }
        }
      }
    }
  }
#else
  (void)slabs; (void)X_tq4; (void)M; (void)K; (void)n_slabs;
#endif
}

__global__ void __launch_bounds__(256) k_vellum_q8_0_wmma_gemm_32x128_fused6(
    FusedQ8Slabs6 slabs,
    const uint16_t* __restrict__ X_bf16,
    const float* __restrict__ single_bias,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  constexpr int32_t kBm = 32;
  constexpr int32_t kBn = 128;
  constexpr int32_t kBk = 64;

  const int32_t g_n_tile = static_cast<int32_t>(blockIdx.x);
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  if (g_n_tile >= slabs.off[n_slabs] || tile_m >= M) return;

  int32_t si = 0;
#pragma unroll
  for (int32_t s = 0; s < 6; ++s) {
    if (s < n_slabs && g_n_tile >= slabs.off[s]) si = s;
  }
  const uint8_t* __restrict__ W_q8 = slabs.w[si];
  float* __restrict__ Y = slabs.y[si];
  const int32_t N = slabs.n[si];
  const int32_t tile_n = (g_n_tile - slabs.off[si]) * kBn;

  alignas(16) __shared__ uint16_t sX[kBm][kBk + 8];
  alignas(16) __shared__ uint16_t sW[kBn][kBk + 8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wn = wave * 16;
  const int32_t row_in_16 = lane & 15;
  const int32_t nblk = K >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * quant::kQ8_0BlockBytes;
  const bool aligned_68 = (((nblk & 1) == 0) && ((reinterpret_cast<uintptr_t>(W_q8) & 3u) == 0u));

  f32_vec8_t acc0{};
  f32_vec8_t acc1{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }

  // X staging: 256 threads load sX[32][64] (1 uint4 = 8 BF16 per thread).
  const int32_t x_r = tid >> 3;          // 0..31
  const int32_t x_c = (tid & 7) << 3;    // 0, 8, ..., 56
  const int32_t gm_x = tile_m + x_r;
  const uint16_t* x_ptr =
      (gm_x < M) ? (X_bf16 + static_cast<size_t>(gm_x) * static_cast<size_t>(K)) : nullptr;

  // W staging: each of 8 waves streams 16 rows in 4x2-pair coalesced 17-uint32 steps (0 spill!).
  const int32_t p = lane >> 4;
  const int32_t g = lane & 15;
  const int32_t base_pair_lane = p << 4;
  const int32_t next_lane = base_pair_lane + ((g < 15) ? (g + 1) : 15);
  const int32_t w_row_base = wave * 16;

  for (int32_t b0 = 0; b0 < nblk; b0 += 2) {
    const int32_t g_col = (b0 << 5) + x_c;
    *reinterpret_cast<uint4*>(&sX[x_r][x_c]) =
        (x_ptr && g_col + 8 <= K) ? *reinterpret_cast<const uint4*>(x_ptr + g_col)
                                  : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int32_t r_off = 0; r_off < 16; r_off += 4) {
      dev_q8_0_wave_load_store_2pairs<kBk + 8, false>(
          W_q8, row_bytes, N, tile_n, w_row_base + r_off, b0, nblk, aligned_68,
          p, g, base_pair_lane, next_lane, sW);
    }
    __syncthreads();

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
#if defined(__CUDACC__)
      const auto fb = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], kBk + 8, wn, ks, lane);
      const auto fa0 = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], kBk + 8, 0, ks, lane);
      const auto fa1 = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], kBk + 8, 16, ks, lane);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fb, acc0);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fb, acc1);
#else
      const bf16_vec16_t fb = ld_bf16_frag16(&sW[wn + row_in_16][ks]);
      const bf16_vec16_t fa0 = ld_bf16_frag16(&sX[row_in_16][ks]);
      const bf16_vec16_t fa1 = ld_bf16_frag16(&sX[16 + row_in_16][ks]);
      acc0 = wmma_bf16_16x16x16(fa0, fb, acc0);
      acc1 = wmma_bf16_16x16x16(fa1, fb, acc1);
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
    __syncthreads();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t gm0 = tile_m + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
    const int32_t gm1 = gm0 + 16;
    const int32_t gn = tile_n + wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
    if (gn < N) {
      const float b_val = (n_slabs == 1 && single_bias) ? single_bias[gn] : 0.0f;
      if (gm0 < M) Y[static_cast<size_t>(gm0) * static_cast<size_t>(N) + gn] = acc0.v[i] + b_val;
      if (gm1 < M) Y[static_cast<size_t>(gm1) * static_cast<size_t>(N) + gn] = acc1.v[i] + b_val;
    }
  }
#else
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
#endif
}

__global__ void __launch_bounds__(256) k_vellum_q8_0_wmma_gemm_16x128_fused6_f32(
    FusedQ8Slabs6 slabs,
    const float* __restrict__ X,
    const float* __restrict__ single_bias,
    int32_t M,
    int32_t K,
    int32_t n_slabs) {
  constexpr int32_t kBm = 16;
  constexpr int32_t kBn = 128;
  constexpr int32_t kBk = 64;

  const int32_t g_n_tile = static_cast<int32_t>(blockIdx.x);
  const int32_t tile_m = static_cast<int32_t>(blockIdx.y) * kBm;
  if (g_n_tile >= slabs.off[n_slabs] || tile_m >= M) return;

  int32_t si = 0;
#pragma unroll
  for (int32_t s = 0; s < 6; ++s) {
    if (s < n_slabs && g_n_tile >= slabs.off[s]) si = s;
  }
  const uint8_t* __restrict__ W_q8 = slabs.w[si];
  float* __restrict__ Y = slabs.y[si];
  const int32_t N = slabs.n[si];
  const int32_t tile_n = (g_n_tile - slabs.off[si]) * kBn;

  alignas(16) __shared__ uint16_t sX[kBm][kBk + 8];
  alignas(16) __shared__ uint16_t sW[kBn][kBk + 8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wn = wave * 16;
  const int32_t row_in_16 = lane & 15;
  const int32_t nblk = K >> 5;
  const size_t row_bytes = static_cast<size_t>(nblk) * quant::kQ8_0BlockBytes;
  const bool aligned_68 = (((nblk & 1) == 0) && ((reinterpret_cast<uintptr_t>(W_q8) & 3u) == 0u));

  f32_vec8_t acc{};
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) acc[i] = 0.0f;

  const int32_t x_r = tid >> 4;
  const int32_t x_c = (tid & 15) << 2;
  const int32_t gm_x = tile_m + x_r;
  const float* x_ptr = (gm_x < M) ? (X + static_cast<size_t>(gm_x) * static_cast<size_t>(K)) : nullptr;

  const int32_t p = lane >> 4;
  const int32_t g = lane & 15;
  const int32_t base_pair_lane = p << 4;
  const int32_t next_lane = base_pair_lane + ((g < 15) ? (g + 1) : 15);
  const int32_t w_row_base = wave * 16;

  for (int32_t b0 = 0; b0 < nblk; b0 += 2) {
    const int32_t g_col = (b0 << 5) + x_c;
    const float4 xv = (x_ptr && g_col + 4 <= K) ? *reinterpret_cast<const float4*>(x_ptr + g_col)
                                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    *reinterpret_cast<uint2*>(&sX[x_r][x_c]) = make_uint2(
        dev_pack_bf16_pair_finite(xv.x, xv.y),
        dev_pack_bf16_pair_finite(xv.z, xv.w));
#pragma unroll
    for (int32_t r_off = 0; r_off < 16; r_off += 4) {
      dev_q8_0_wave_load_store_2pairs<kBk + 8, false>(
          W_q8, row_bytes, N, tile_n, w_row_base + r_off, b0, nblk, aligned_68,
          p, g, base_pair_lane, next_lane, sW);
    }
    __syncthreads();

#pragma unroll
    for (int32_t ks = 0; ks < kBk; ks += 16) {
#if defined(__CUDACC__)
      const auto fa = kps::keel::gpu_compat::ld_ampere_a_strided(&sX[0][0], kBk + 8, 0, ks, lane);
      const auto fb = kps::keel::gpu_compat::ld_ampere_b_strided(&sW[0][0], kBk + 8, wn, ks, lane);
      kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb, acc);
#else
      const bf16_vec16_t fa = ld_bf16_frag16(&sX[row_in_16][ks]);
      const bf16_vec16_t fb = ld_bf16_frag16(&sW[wn + row_in_16][ks]);
      acc = wmma_bf16_16x16x16(fa, fb, acc);
#endif
    }
    __syncthreads();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const int32_t gm = tile_m + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
    const int32_t gn = tile_n + wn + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
    if (gm < M && gn < N) {
      const float b_val = (n_slabs == 1 && single_bias) ? single_bias[gn] : 0.0f;
      Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc.v[i] + b_val;
    }
  }
#else
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
  const int32_t gn = tile_n + wn + col;
  if (gn < N) {
    const float b_val = (n_slabs == 1 && single_bias) ? single_bias[gn] : 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t gm = tile_m + i * 2 + half_off;
      if (gm < M) Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + gn] = acc[i] + b_val;
    }
  }
#endif
}

// 4D. Top-8 Sigmoid + Bias Router Kernel (128 threads / 4 waves per token).
__global__ void __launch_bounds__(128) k_vellum_router_top8_sigmoid_bias(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t M,
    float route_scale) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t m = static_cast<int32_t>(blockIdx.x) * 4 + wave;
  if (m >= M) return;

  const int32_t e0 = lane * 4;
  const float4 lg4 = *reinterpret_cast<const float4*>(logits + static_cast<size_t>(m) * 128u + e0);
  const float4 b4 = bias ? *reinterpret_cast<const float4*>(bias + e0)
                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float p[4];
  float sc[4];
  auto prep = [&](float lg, float b, int32_t idx) __attribute__((always_inline)) {
    float pv = 1.0f / (1.0f + __expf(-lg));
    if (!(pv == pv)) pv = 0.0f;
    p[idx] = pv;
    float s = pv + b;
    if (!(s == s)) s = -1e29f;
    sc[idx] = s;
  };
  prep(lg4.x, b4.x, 0);
  prep(lg4.y, b4.y, 1);
  prep(lg4.z, b4.z, 2);
  prep(lg4.w, b4.w, 3);

  float sum_p = 0.0f;
  int32_t my_cid = 0;
  float my_cp = 0.0f;
#pragma unroll
  for (int32_t k = 0; k < 8; ++k) {
    float bv = sc[0];
    int32_t bi = e0;
    if (sc[1] > bv) { bv = sc[1]; bi = e0 + 1; }
    if (sc[2] > bv) { bv = sc[2]; bi = e0 + 2; }
    if (sc[3] > bv) { bv = sc[3]; bi = e0 + 3; }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 32);
      const int32_t oi = __shfl_xor(bi, off, 32);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    const int32_t win_lane = bi >> 2;
    const float local_win_p = (lane == win_lane) ? p[bi & 3] : 0.0f;
    const float win_p = __shfl(local_win_p, win_lane, 32);
    sum_p += win_p;
    if (lane == k) {
      my_cid = bi;
      my_cp = win_p;
    }
    if (lane == win_lane) {
      sc[bi & 3] = -1e30f;
    }
  }
  if (lane < 8) {
    const float inv = (sum_p > 0.0f) ? (route_scale / sum_p) : 0.0f;
    topk_ids[static_cast<size_t>(m) * 8u + lane] = my_cid;
    topk_weights[static_cast<size_t>(m) * 8u + lane] = my_cp * inv;
  }
}

// Ragged-expert Top-K Sigmoid + Bias Router Kernel (256 threads / 8 waves per token).
// Supports ragged n_experts up to kVellumMaxExperts (256) and top_k <= 8.
__global__ void __launch_bounds__(256) k_vellum_router_top8_sigmoid_bias_ragged(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t M,
    int32_t n_experts,
    int32_t top_k,
    float route_scale) {
  const int32_t m = static_cast<int32_t>(blockIdx.x);
  if (m >= M || n_experts <= 0 || n_experts > kVellumMaxExperts || top_k <= 0 || top_k > 8) return;
  const int32_t e = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = e >> 5;
  const int32_t lane = e & 31;

  __shared__ float s_prob[256];
  __shared__ float s_wmax[8];
  __shared__ int32_t s_wid[8];
  __shared__ int32_t s_chosen[8];

  float my_sc = -INFINITY;
  if (e < n_experts) {
    const float lg = logits[static_cast<size_t>(m) * static_cast<size_t>(n_experts) + static_cast<size_t>(e)];
    float p = 1.0f / (1.0f + __expf(-lg));
    if (!(p == p)) p = 0.0f;
    s_prob[e] = p;
    my_sc = p + (bias ? bias[e] : 0.0f);
    if (!(my_sc == my_sc)) my_sc = -1e29f;
  } else {
    s_prob[e] = 0.0f;
  }
  __syncthreads();

  for (int32_t k = 0; k < top_k; ++k) {
    float bv = my_sc;
    int32_t bi = e;
#pragma unroll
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
      for (int32_t w = 1; w < 8; ++w) {
        if (s_wmax[w] > gv || (s_wmax[w] == gv && s_wid[w] < gi)) {
          gv = s_wmax[w];
          gi = s_wid[w];
        }
      }
      s_chosen[k] = gi;
    }
    __syncthreads();
    if (e == s_chosen[k]) my_sc = -INFINITY;
  }

  if (e == 0) {
    float sum = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) sum += s_prob[s_chosen[k]];
    const float inv = (sum > 0.0f) ? (route_scale / sum) : 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
      const int32_t cid = s_chosen[k];
      topk_ids[static_cast<size_t>(m) * static_cast<size_t>(top_k) + k] = cid;
      topk_weights[static_cast<size_t>(m) * static_cast<size_t>(top_k) + k] = s_prob[cid] * inv;
    }
  }
}

// Zero-barrier Wave32-per-token ragged router top-k (n_experts <= 256, top_k <= 8).
// Each Wave32 holds 8 experts/lane in registers (0 LDS, 0 __syncthreads(), 8 tokens/WG).
// Bit-exact tie-breaking (smaller expert index wins) and identical route_scale normalization.
// Grid: ((M + 7) / 8, 1, 1), Block: 256.
__global__ void __launch_bounds__(256) k_vellum_router_top8_sigmoid_bias_ragged_w32(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t M,
    int32_t n_experts,
    int32_t top_k,
    float route_scale) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t m = static_cast<int32_t>(blockIdx.x) * 8 + wave;
  if (m >= M || n_experts <= 0 || n_experts > 256 || top_k <= 0 || top_k > 8) return;

  const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(n_experts);
  float p[8];
  float sc[8];
#pragma unroll
  for (int32_t r = 0; r < 8; ++r) {
    const int32_t e = lane + r * 32;
    if (e < n_experts) {
      const float lg = row[e];
      float pv = 1.0f / (1.0f + __expf(-lg));
      if (!(pv == pv)) pv = 0.0f;
      p[r] = pv;
      float sv = pv + (bias ? bias[e] : 0.0f);
      if (!(sv == sv)) sv = -1e29f;
      sc[r] = sv;
    } else {
      p[r] = 0.0f;
      sc[r] = -INFINITY;
    }
  }

  int32_t chosen_id[8];
  float chosen_p[8];
  for (int32_t k = 0; k < top_k; ++k) {
    float bv = sc[0];
    int32_t bi = lane;
    float bp = p[0];
#pragma unroll
    for (int32_t r = 1; r < 8; ++r) {
      const int32_t ei = lane + r * 32;
      if (sc[r] > bv || (sc[r] == bv && ei < bi)) {
        bv = sc[r];
        bi = ei;
        bp = p[r];
      }
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 32);
      const int32_t oi = __shfl_xor(bi, off, 32);
      const float op = __shfl_xor(bp, off, 32);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bp = op;
      }
    }
    chosen_id[k] = bi;
    chosen_p[k] = bp;
    if (lane == (bi & 31)) {
      const int32_t wr = bi >> 5;
#pragma unroll
      for (int32_t r = 0; r < 8; ++r) {
        if (r == wr) sc[r] = -INFINITY;
      }
    }
  }

  if (lane == 0) {
    float sum = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) sum += chosen_p[k];
    const float inv = (sum > 0.0f) ? (route_scale / sum) : 0.0f;
    const size_t base = static_cast<size_t>(m) * static_cast<size_t>(top_k);
    for (int32_t k = 0; k < top_k; ++k) {
      topk_ids[base + static_cast<size_t>(k)] = chosen_id[k];
      topk_weights[base + static_cast<size_t>(k)] = chosen_p[k] * inv;
    }
  }
}

// 4E. Device-side IQ2_XXS / IQ2_S / IQ3_S / MXFP4 decoders (branchless sign XOR + unscaled scale hoist).
#if defined(__CUDACC__)
__device__ __constant__
#else
inline
#endif
constexpr uint64_t kDevIq2XxsGrid[256] = {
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

__device__ __forceinline__ uint32_t dev_iq2xs_sign8(uint32_t idx7) noexcept {
  const uint32_t b = idx7 & 0x7fu;
#if defined(__HIP_DEVICE_COMPILE__)
  return b | ((static_cast<uint32_t>(__popc(b)) & 1u) << 7u);
#else
  return b | ((static_cast<uint32_t>(__builtin_popcount(b)) & 1u) << 7u);
#endif
}

__device__ __forceinline__ void dev_decode_iq2xxs_8(
    const uint8_t* __restrict__ row,
    int32_t col,
    const uint64_t* __restrict__ iq2xxs_cb,
    float* out8) noexcept {
  const int32_t blk_idx = col >> 8;
  const int32_t in_blk = col & 255;
  const int32_t ib32 = in_blk >> 5;
  const int32_t l = (in_blk >> 3) & 3;
  const uint8_t* blk = row + static_cast<size_t>(blk_idx) * quant::kIq2XxsBlockBytes;
  const float d = dev_f16_to_f32(dev_ld_aligned_u16(blk));
  const uint8_t* sub = blk + 2 + ib32 * 8;
  const uint32_t aux32_1 =
      static_cast<uint32_t>(dev_ld_aligned_u16(sub + 4)) |
      (static_cast<uint32_t>(dev_ld_aligned_u16(sub + 6)) << 16u);
  const float db = d * (0.5f + static_cast<float>(aux32_1 >> 28u)) * 0.25f;
  const uint8_t q_idx = sub[l];
  const uint64_t g = iq2xxs_cb ? iq2xxs_cb[q_idx] : kDevIq2XxsGrid[q_idx];
  const uint32_t sg = dev_iq2xs_sign8(aux32_1 >> (7u * static_cast<uint32_t>(l)));
#pragma unroll
  for (int32_t j = 0; j < 8; ++j) {
    const float mag = db * static_cast<float>((g >> (8 * j)) & 0xffu);
    out8[j] = __uint_as_float(__float_as_uint(mag) ^ ((sg << (31 - j)) & 0x80000000u));
  }
}

__device__ __forceinline__ float dev_decode_iq2xxs_8_unscaled(
    const uint8_t* __restrict__ row,
    int32_t col,
    const uint64_t* __restrict__ iq2xxs_cb,
    float* out8) noexcept {
  const int32_t blk_idx = col >> 8;
  const int32_t in_blk = col & 255;
  const int32_t ib32 = in_blk >> 5;
  const int32_t l = (in_blk >> 3) & 3;
  const uint8_t* blk = row + static_cast<size_t>(blk_idx) * quant::kIq2XxsBlockBytes;
  const float d = dev_f16_to_f32(dev_ld_aligned_u16(blk));
  const uint8_t* sub = blk + 2 + ib32 * 8;
  const uint32_t aux32_1 =
      static_cast<uint32_t>(dev_ld_aligned_u16(sub + 4)) |
      (static_cast<uint32_t>(dev_ld_aligned_u16(sub + 6)) << 16u);
  const float db = d * (0.5f + static_cast<float>(aux32_1 >> 28u)) * 0.25f;
  const uint8_t q_idx = sub[l];
  const uint64_t g = iq2xxs_cb ? iq2xxs_cb[q_idx] : kDevIq2XxsGrid[q_idx];
  const uint32_t sg = dev_iq2xs_sign8(aux32_1 >> (7u * static_cast<uint32_t>(l)));
#pragma unroll
  for (int32_t j = 0; j < 8; ++j) {
    const float mag = static_cast<float>((g >> (8 * j)) & 0xffu);
    out8[j] = __uint_as_float(__float_as_uint(mag) ^ ((sg << (31 - j)) & 0x80000000u));
  }
  return db;
}

// 4E. Device-side IQ2_S / IQ3_S / MXFP4 8-weight & 4-weight decoders (branchless sign XOR).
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
#pragma unroll
  for (int32_t j = 0; j < 8; ++j) {
    const float mag = static_cast<float>((g >> (8 * j)) & 0xffu);
    const uint32_t pbits = __float_as_uint(db * mag);
    const uint32_t sbit = (sg << (31 - j)) & 0x80000000u;
    out8[j] = __uint_as_float(pbits ^ sbit);
  }
}

__device__ __forceinline__ float dev_decode_iq2s_8_unscaled(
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
#pragma unroll
  for (int32_t j = 0; j < 8; ++j) {
    const float mag = static_cast<float>((g >> (8 * j)) & 0xffu);
    const uint32_t pbits = __float_as_uint(mag);
    const uint32_t sbit = (sg << (31 - j)) & 0x80000000u;
    out8[j] = __uint_as_float(pbits ^ sbit);
  }
  return db;
}

__device__ __forceinline__ float dev_decode_iq3s_8_unscaled(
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
  const uint32_t q12 = dev_ld_u16(blk + 2 + ib * 8 + 2 * l);
  const uint32_t idx1 = (q12 & 0xffu) | ((qh << (8 - 2 * l)) & 0x100u);
  const uint32_t idx2 = (q12 >> 8u) | ((qh << (7 - 2 * l)) & 0x100u);
  const uint32_t g1 = iq3s_cb[idx1];
  const uint32_t g2 = iq3s_cb[idx2];
  const uint32_t sg = blk[74 + ib * 4 + l];
#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xffu);
    const float m2 = static_cast<float>((g2 >> (8 * j)) & 0xffu);
    out8[j] = __uint_as_float(__float_as_uint(m1) ^ ((sg << (31 - j)) & 0x80000000u));
    out8[j + 4] = __uint_as_float(__float_as_uint(m2) ^ ((sg << (27 - j)) & 0x80000000u));
  }
  return db;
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
  const uint32_t q12 = dev_ld_u16(blk + 2 + ib * 8 + 2 * l);
  const uint32_t idx1 = (q12 & 0xffu) | ((qh << (8 - 2 * l)) & 0x100u);
  const uint32_t idx2 = (q12 >> 8u) | ((qh << (7 - 2 * l)) & 0x100u);
  const uint32_t g1 = iq3s_cb[idx1];
  const uint32_t g2 = iq3s_cb[idx2];
  const uint32_t sg = blk[74 + ib * 4 + l];
#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xffu);
    const float m2 = static_cast<float>((g2 >> (8 * j)) & 0xffu);
    out8[j] = __uint_as_float(__float_as_uint(db * m1) ^ ((sg << (31 - j)) & 0x80000000u));
    out8[j + 4] = __uint_as_float(__float_as_uint(db * m2) ^ ((sg << (27 - j)) & 0x80000000u));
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
  const int32_t q_off = in_blk & 15;
  const uint32_t w0 = dev_ld_u32(qs + q_off);
  const uint32_t w1 = dev_ld_u32(qs + q_off + 4);
  const uint32_t shift = (in_blk < 16) ? 0u : 4u;
#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    out8[j] = sc * static_cast<float>(kLut[((w0 >> (8 * j)) >> shift) & 0x0fu]);
    out8[j + 4] = sc * static_cast<float>(kLut[((w1 >> (8 * j)) >> shift) & 0x0fu]);
  }
}

__device__ __forceinline__ void dev_decode_iq2s_4(
    const uint8_t* __restrict__ row,
    int32_t col,
    const uint64_t* __restrict__ iq2s_cb,
    float* out4) noexcept {
  const int32_t blk_idx = col >> 8;
  const int32_t in_blk = col & 255;
  const int32_t ib = in_blk >> 5;
  const int32_t l = (in_blk >> 3) & 3;
  const int32_t half4 = (col >> 2) & 1;
  const uint8_t* blk = row + static_cast<size_t>(blk_idx) * quant::kIq2SBlockBytes;
  const float d = dev_f16_to_f32(dev_ld_u16(blk));
  const uint8_t sc = blk[74 + ib];
  const float db = d * (0.5f + static_cast<float>((l < 2) ? (sc & 0x0fu) : (sc >> 4u))) * 0.25f;
  const uint32_t qh = blk[66 + ib];
  const uint32_t idx =
      static_cast<uint32_t>(blk[2 + ib * 4 + l]) | ((qh << (8 - 2 * l)) & 0x300u);
  const uint32_t g32 = reinterpret_cast<const uint32_t*>(iq2s_cb)[idx * 2u + static_cast<uint32_t>(half4)];
  const uint32_t sg4 = (static_cast<uint32_t>(blk[34 + ib * 4 + l]) >> (half4 * 4)) & 0x0fu;
#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    const float mag = static_cast<float>((g32 >> (8 * j)) & 0xffu);
    out4[j] = __uint_as_float(__float_as_uint(db * mag) ^ ((sg4 << (31 - j)) & 0x80000000u));
  }
}

__device__ __forceinline__ void dev_decode_iq3s_4(
    const uint8_t* __restrict__ row,
    int32_t col,
    const uint32_t* __restrict__ iq3s_cb,
    float* out4) noexcept {
  const int32_t blk_idx = col >> 8;
  const int32_t in_blk = col & 255;
  const int32_t ib = in_blk >> 5;
  const int32_t l = (in_blk >> 3) & 3;
  const int32_t half4 = (col >> 2) & 1;
  const uint8_t* blk = row + static_cast<size_t>(blk_idx) * quant::kIq3SBlockBytes;
  const float d = dev_f16_to_f32(dev_ld_u16(blk));
  const uint8_t sb = blk[106 + (ib >> 1)];
  const uint32_t nib = (ib & 1) ? static_cast<uint32_t>(sb >> 4u)
                                : static_cast<uint32_t>(sb & 0x0fu);
  const float db = d * static_cast<float>(1u + 2u * nib);
  const uint32_t qh = blk[66 + ib];
  const uint32_t idx = half4
      ? (static_cast<uint32_t>(blk[2 + ib * 8 + 2 * l + 1]) | ((qh << (7 - 2 * l)) & 0x100u))
      : (static_cast<uint32_t>(blk[2 + ib * 8 + 2 * l]) | ((qh << (8 - 2 * l)) & 0x100u));
  const uint32_t g = iq3s_cb[idx];
  const uint32_t sg4 = (static_cast<uint32_t>(blk[74 + ib * 4 + l]) >> (half4 * 4)) & 0x0fu;
#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    const float mag = static_cast<float>((g >> (8 * j)) & 0xffu);
    out4[j] = __uint_as_float(__float_as_uint(db * mag) ^ ((sg4 << (31 - j)) & 0x80000000u));
  }
}

__device__ __forceinline__ void dev_decode_mxfp4_4(
    const uint8_t* __restrict__ row,
    int32_t col,
    float* out4) noexcept {
  const int32_t blk_idx = col >> 5;
  const int32_t in_blk = col & 31;
  const uint8_t* blk = row + static_cast<size_t>(blk_idx) * kMxfp4BlockBytes;
  const float sc = mxfp4_e8m0_half_scale(blk[0]);
  const uint8_t* qs = blk + 1;
  static constexpr int8_t kLut[16] = {
      0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    const int32_t idx = in_blk + j;
    const uint8_t nib = (idx < 16) ? (qs[idx] & 0x0fu) : (qs[idx - 16] >> 4u);
    out4[j] = sc * static_cast<float>(kLut[nib]);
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
      } else if (gu_fmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
        dev_decode_iq2xxs_8(g_row, col, iq2s_cb, wg);
        dev_decode_iq2xxs_8(u_row, col, iq2s_cb, wu);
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
      } else if (dn_fmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
        dev_decode_iq2xxs_8(dn_row, col, iq2s_cb, wd);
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
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
      dev_decode_iq2xxs_8(r, col, iq2s_cb, out8);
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
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
      dev_decode_iq2xxs_8(r, col, iq2s_cb, out8);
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

// 4F-mc & 4G-mc: Low-VGPR specialized small-cnt MoE kernels (kMaxCnt=1,4 -> 16 waves/SIMD!)
// plus 100%-lane-utilized 4-elem W2 path for logical_inter multiples of 128 (1152 = 9 * 128).
template <uint32_t kFmt, int32_t kMaxCnt>
__global__ void __launch_bounds__(128) k_vellum_moe_grouped_w13_situ_fast_mc(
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

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  constexpr bool kUseLdsCb2 = false;
  constexpr bool kUseLdsCb3 = (kMaxCnt > 1) && (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S));
  __shared__ alignas(16) uint64_t s_cb2[kUseLdsCb2 ? 1024 : 1];
  __shared__ alignas(16) uint32_t s_cb3[kUseLdsCb3 ? 512 : 1];
  if constexpr (kUseLdsCb2) {
    for (int32_t i = tid; i < 1024; i += 128) s_cb2[i] = iq2s_cb[i];
    __syncthreads();
  } else if constexpr (kUseLdsCb3) {
    for (int32_t i = tid; i < 512; i += 128) s_cb3[i] = iq3s_cb[i];
    __syncthreads();
  }

  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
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
      dev_decode_iq2s_8(r, col, kUseLdsCb2 ? s_cb2 : iq2s_cb, out8);
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
      dev_decode_iq2xxs_8(r, col, iq2s_cb, out8);
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
      dev_decode_iq3s_8(r, col, kUseLdsCb3 ? s_cb3 : iq3s_cb, out8);
    } else {
      dev_decode_mxfp4_8(r, col, out8);
    }
  };

  constexpr bool kUnscaledIq2 =
      (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) ||
      (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS));
  auto decode8_unscaled = [&](const uint8_t* r, int32_t col, float* out8) -> float {
    if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
      return dev_decode_iq2s_8_unscaled(r, col, kUseLdsCb2 ? s_cb2 : iq2s_cb, out8);
    } else {
      return dev_decode_iq2xxs_8_unscaled(r, col, iq2s_cb, out8);
    }
  };

  if (kMaxCnt == 1 || cnt == 1) {
    const int32_t bpos = tk.bucket_start;
    const int32_t m = bucket_token[bpos];
    const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(D);
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int32_t col = lane * 8; col < D; col += 256) {
      const float4 x0 = *reinterpret_cast<const float4*>(xm + col);
      const float4 x1 = *reinterpret_cast<const float4*>(xm + col + 4);
      if constexpr (kUnscaledIq2) {
        float wg[8], wu[8];
        const float dbg = decode8_unscaled(g_row, col, wg);
        const float dbu = decode8_unscaled(u_row, col, wu);
        const float sg = fmaf(wg[0], x0.x, fmaf(wg[1], x0.y, fmaf(wg[2], x0.z, wg[3] * x0.w))) +
                         fmaf(wg[4], x1.x, fmaf(wg[5], x1.y, fmaf(wg[6], x1.z, wg[7] * x1.w)));
        const float su = fmaf(wu[0], x0.x, fmaf(wu[1], x0.y, fmaf(wu[2], x0.z, wu[3] * x0.w))) +
                         fmaf(wu[4], x1.x, fmaf(wu[5], x1.y, fmaf(wu[6], x1.z, wu[7] * x1.w)));
        g_acc = fmaf(dbg, sg, g_acc);
        u_acc = fmaf(dbu, su, u_acc);
      } else {
        float wg[8], wu[8];
        decode8(g_row, col, wg);
        decode8(u_row, col, wu);
        g_acc = fmaf(wg[0], x0.x, fmaf(wg[1], x0.y, fmaf(wg[2], x0.z, fmaf(wg[3], x0.w, g_acc))));
        g_acc = fmaf(wg[4], x1.x, fmaf(wg[5], x1.y, fmaf(wg[6], x1.z, fmaf(wg[7], x1.w, g_acc))));
        u_acc = fmaf(wu[0], x0.x, fmaf(wu[1], x0.y, fmaf(wu[2], x0.z, fmaf(wu[3], x0.w, u_acc))));
        u_acc = fmaf(wu[4], x1.x, fmaf(wu[5], x1.y, fmaf(wu[6], x1.z, fmaf(wu[7], x1.w, u_acc))));
      }
    }
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      g_acc += __shfl_xor(g_acc, off, 32);
      u_acc += __shfl_xor(u_acc, off, 32);
    }
    if (lane == 0) {
      const int32_t slot = bucket_slot[bpos];
      mid_out[static_cast<size_t>(slot) * static_cast<size_t>(logical_inter) + row_i] =
          situ_f32(g_acc, u_acc, situ_beta, situ_lb);
    }
    return;
  }

  if constexpr (kMaxCnt > 4) {
    if (cnt <= 4) {
      int32_t tok_m4[4];
      int32_t tok_slot4[4];
      float g_acc4[4];
      float u_acc4[4];
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        if (t < cnt) {
          const int32_t bpos = tk.bucket_start + t;
          tok_m4[t] = bucket_token[bpos];
          tok_slot4[t] = bucket_slot[bpos];
        } else {
          tok_m4[t] = 0;
          tok_slot4[t] = 0;
        }
        g_acc4[t] = 0.0f;
        u_acc4[t] = 0.0f;
      }
      for (int32_t col = lane * 8; col < D; col += 256) {
        if constexpr (kUnscaledIq2) {
          float wg[8], wu[8];
          const float dbg = decode8_unscaled(g_row, col, wg);
          const float dbu = decode8_unscaled(u_row, col, wu);
#pragma unroll
          for (int32_t t = 0; t < 4; ++t) {
            if (t < cnt) {
              const float* xm = X + static_cast<size_t>(tok_m4[t]) * static_cast<size_t>(D) + col;
              const float4 x0 = *reinterpret_cast<const float4*>(xm);
              const float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
              const float sg = fmaf(wg[0], x0.x, fmaf(wg[1], x0.y, fmaf(wg[2], x0.z, wg[3] * x0.w))) +
                               fmaf(wg[4], x1.x, fmaf(wg[5], x1.y, fmaf(wg[6], x1.z, wg[7] * x1.w)));
              const float su = fmaf(wu[0], x0.x, fmaf(wu[1], x0.y, fmaf(wu[2], x0.z, wu[3] * x0.w))) +
                               fmaf(wu[4], x1.x, fmaf(wu[5], x1.y, fmaf(wu[6], x1.z, wu[7] * x1.w)));
              g_acc4[t] = fmaf(dbg, sg, g_acc4[t]);
              u_acc4[t] = fmaf(dbu, su, u_acc4[t]);
            }
          }
        } else {
          float wg[8], wu[8];
          decode8(g_row, col, wg);
          decode8(u_row, col, wu);
#pragma unroll
          for (int32_t t = 0; t < 4; ++t) {
            if (t < cnt) {
              const float* xm = X + static_cast<size_t>(tok_m4[t]) * static_cast<size_t>(D) + col;
              const float4 x0 = *reinterpret_cast<const float4*>(xm);
              const float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
              g_acc4[t] = fmaf(wg[0], x0.x, fmaf(wg[1], x0.y, fmaf(wg[2], x0.z, fmaf(wg[3], x0.w, g_acc4[t]))));
              g_acc4[t] = fmaf(wg[4], x1.x, fmaf(wg[5], x1.y, fmaf(wg[6], x1.z, fmaf(wg[7], x1.w, g_acc4[t]))));
              u_acc4[t] = fmaf(wu[0], x0.x, fmaf(wu[1], x0.y, fmaf(wu[2], x0.z, fmaf(wu[3], x0.w, u_acc4[t]))));
              u_acc4[t] = fmaf(wu[4], x1.x, fmaf(wu[5], x1.y, fmaf(wu[6], x1.z, fmaf(wu[7], x1.w, u_acc4[t]))));
            }
          }
        }
      }
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        if (t < cnt) {
          float gv = g_acc4[t];
          float uv = u_acc4[t];
#pragma unroll
          for (int32_t off = 16; off > 0; off >>= 1) {
            gv += __shfl_xor(gv, off, 32);
            uv += __shfl_xor(uv, off, 32);
          }
          if (lane == 0) {
            mid_out[static_cast<size_t>(tok_slot4[t]) * static_cast<size_t>(logical_inter) + row_i] =
                situ_f32(gv, uv, situ_beta, situ_lb);
          }
        }
      }
      return;
    }
  }

  int32_t tok_m[kMaxCnt];
  int32_t tok_slot[kMaxCnt];
  float g_acc[kMaxCnt];
  float u_acc[kMaxCnt];
  const int32_t lim = (cnt < kMaxCnt) ? cnt : kMaxCnt;
#pragma unroll
  for (int32_t t = 0; t < kMaxCnt; ++t) {
    if (t < lim) {
      const int32_t bpos = tk.bucket_start + t;
      tok_m[t] = bucket_token[bpos];
      tok_slot[t] = bucket_slot[bpos];
    } else {
      tok_m[t] = 0;
      tok_slot[t] = 0;
    }
    g_acc[t] = 0.0f;
    u_acc[t] = 0.0f;
  }

  for (int32_t col = lane * 8; col < D; col += 256) {
    if constexpr (kUnscaledIq2 && kMaxCnt <= 4) {
      float wg[8], wu[8];
      const float dbg = decode8_unscaled(g_row, col, wg);
      const float dbu = decode8_unscaled(u_row, col, wu);
#pragma unroll
      for (int32_t t = 0; t < kMaxCnt; ++t) {
        if (t < lim) {
          const float* xm = X + static_cast<size_t>(tok_m[t]) * static_cast<size_t>(D) + col;
          const float4 x0 = *reinterpret_cast<const float4*>(xm);
          const float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
          const float sg = fmaf(wg[0], x0.x, fmaf(wg[1], x0.y, fmaf(wg[2], x0.z, wg[3] * x0.w))) +
                           fmaf(wg[4], x1.x, fmaf(wg[5], x1.y, fmaf(wg[6], x1.z, wg[7] * x1.w)));
          const float su = fmaf(wu[0], x0.x, fmaf(wu[1], x0.y, fmaf(wu[2], x0.z, wu[3] * x0.w))) +
                           fmaf(wu[4], x1.x, fmaf(wu[5], x1.y, fmaf(wu[6], x1.z, wu[7] * x1.w)));
          g_acc[t] = fmaf(dbg, sg, g_acc[t]);
          u_acc[t] = fmaf(dbu, su, u_acc[t]);
        }
      }
    } else {
      float wg[8], wu[8];
      decode8(g_row, col, wg);
      decode8(u_row, col, wu);
#pragma unroll
      for (int32_t t = 0; t < kMaxCnt; ++t) {
        if (t < lim) {
          const float* xm = X + static_cast<size_t>(tok_m[t]) * static_cast<size_t>(D) + col;
          const float4 x0 = *reinterpret_cast<const float4*>(xm);
          const float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
          g_acc[t] = fmaf(wg[0], x0.x, fmaf(wg[1], x0.y, fmaf(wg[2], x0.z, fmaf(wg[3], x0.w, g_acc[t]))));
          g_acc[t] = fmaf(wg[4], x1.x, fmaf(wg[5], x1.y, fmaf(wg[6], x1.z, fmaf(wg[7], x1.w, g_acc[t]))));
          u_acc[t] = fmaf(wu[0], x0.x, fmaf(wu[1], x0.y, fmaf(wu[2], x0.z, fmaf(wu[3], x0.w, u_acc[t]))));
          u_acc[t] = fmaf(wu[4], x1.x, fmaf(wu[5], x1.y, fmaf(wu[6], x1.z, fmaf(wu[7], x1.w, u_acc[t]))));
        }
      }
    }
  }
#pragma unroll
  for (int32_t t = 0; t < kMaxCnt; ++t) {
    if (t < lim) {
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
}

template <uint32_t kFmt, int32_t kMaxCnt>
__global__ void __launch_bounds__(128) k_vellum_moe_grouped_w2_fast_mc(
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

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  constexpr bool kUseLdsCb2 = false;
  constexpr bool kUseLdsCb3 = (kMaxCnt > 1) && (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S));
  __shared__ alignas(16) uint64_t s_cb2[kUseLdsCb2 ? 1024 : 1];
  __shared__ alignas(16) uint32_t s_cb3[kUseLdsCb3 ? 512 : 1];
  if constexpr (kUseLdsCb2) {
    for (int32_t i = tid; i < 1024; i += 128) s_cb2[i] = iq2s_cb[i];
    __syncthreads();
  } else if constexpr (kUseLdsCb3) {
    for (int32_t i = tid; i < 512; i += 128) s_cb3[i] = iq3s_cb[i];
    __syncthreads();
  }

  constexpr int32_t kRowsPerWave = (kMaxCnt == 1) ? 2 : ((kMaxCnt > 4) ? 2 : 4);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t out_base = (static_cast<int32_t>(blockIdx.x) * 4 + wave) * kRowsPerWave;
  if (out_base >= D) return;

  const size_t row_bytes = quant_row_bytes(
      static_cast<VellumQuantFormat>(kFmt), static_cast<size_t>(stored_dn_inter));
  const uint8_t* dn_base_row =
      dn_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride +
      static_cast<size_t>(out_base) * row_bytes;

  auto decode8 = [&](const uint8_t* r, int32_t col, float* out8) {
    if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
      dev_decode_iq2s_8(r, col, kUseLdsCb2 ? s_cb2 : iq2s_cb, out8);
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
      dev_decode_iq2xxs_8(r, col, iq2s_cb, out8);
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
      dev_decode_iq3s_8(r, col, kUseLdsCb3 ? s_cb3 : iq3s_cb, out8);
    } else {
      dev_decode_mxfp4_8(r, col, out8);
    }
  };

  constexpr bool kUnscaledIq2 =
      (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) ||
      (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS));
  auto decode8_unscaled = [&](const uint8_t* r, int32_t col, float* out8) -> float {
    if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
      return dev_decode_iq2s_8_unscaled(r, col, kUseLdsCb2 ? s_cb2 : iq2s_cb, out8);
    } else {
      return dev_decode_iq2xxs_8_unscaled(r, col, iq2s_cb, out8);
    }
  };

  if (kMaxCnt == 1 || cnt == 1) {
    const float* ms = mid_in + static_cast<size_t>(bucket_slot[tk.bucket_start]) * static_cast<size_t>(logical_inter);
    float acc[kRowsPerWave];
#pragma unroll
    for (int32_t r = 0; r < kRowsPerWave; ++r) acc[r] = 0.0f;
    for (int32_t col = lane * 8; col < logical_inter; col += 256) {
      const float4 x0 = *reinterpret_cast<const float4*>(ms + col);
      const float4 x1 = *reinterpret_cast<const float4*>(ms + col + 4);
#pragma unroll
      for (int32_t r = 0; r < kRowsPerWave; ++r) {
        if (out_base + r < D) {
          if constexpr (kUnscaledIq2) {
            float wd[8];
            const float dbd = decode8_unscaled(
                dn_base_row + static_cast<size_t>(r) * row_bytes, col, wd);
            const float sd = fmaf(wd[0], x0.x, fmaf(wd[1], x0.y, fmaf(wd[2], x0.z, wd[3] * x0.w))) +
                             fmaf(wd[4], x1.x, fmaf(wd[5], x1.y, fmaf(wd[6], x1.z, wd[7] * x1.w)));
            acc[r] = fmaf(dbd, sd, acc[r]);
          } else {
            float wd[8];
            decode8(dn_base_row + static_cast<size_t>(r) * row_bytes, col, wd);
            acc[r] = fmaf(wd[0], x0.x, fmaf(wd[1], x0.y, fmaf(wd[2], x0.z, fmaf(wd[3], x0.w, acc[r]))));
            acc[r] = fmaf(wd[4], x1.x, fmaf(wd[5], x1.y, fmaf(wd[6], x1.z, fmaf(wd[7], x1.w, acc[r]))));
          }
        }
      }
    }
    const int32_t slot = bucket_slot[tk.bucket_start];
#pragma unroll
    for (int32_t r = 0; r < kRowsPerWave; ++r) {
      if (out_base + r < D) {
        float v = acc[r];
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0) {
          slot_out[static_cast<size_t>(slot) * static_cast<size_t>(D) + out_base + r] = v;
        }
      }
    }
    return;
  }

  if constexpr (kMaxCnt > 4) {
    if (cnt <= 4) {
      int32_t tok_slot4[4];
      float acc4[kRowsPerWave][4];
#pragma unroll
      for (int32_t t = 0; t < 4; ++t) {
        tok_slot4[t] = (t < cnt) ? bucket_slot[tk.bucket_start + t] : 0;
#pragma unroll
        for (int32_t r = 0; r < kRowsPerWave; ++r) acc4[r][t] = 0.0f;
      }
      for (int32_t col = lane * 8; col < logical_inter; col += 256) {
#pragma unroll
        for (int32_t r = 0; r < kRowsPerWave; ++r) {
          if (out_base + r < D) {
            if constexpr (kUnscaledIq2) {
              float wd[8];
              const float dbd = decode8_unscaled(
                  dn_base_row + static_cast<size_t>(r) * row_bytes, col, wd);
#pragma unroll
              for (int32_t t = 0; t < 4; ++t) {
                if (t < cnt) {
                  const float* ms =
                      mid_in + static_cast<size_t>(tok_slot4[t]) * static_cast<size_t>(logical_inter) + col;
                  const float4 x0 = *reinterpret_cast<const float4*>(ms);
                  const float4 x1 = *reinterpret_cast<const float4*>(ms + 4);
                  const float sd = fmaf(wd[0], x0.x, fmaf(wd[1], x0.y, fmaf(wd[2], x0.z, wd[3] * x0.w))) +
                                   fmaf(wd[4], x1.x, fmaf(wd[5], x1.y, fmaf(wd[6], x1.z, wd[7] * x1.w)));
                  acc4[r][t] = fmaf(dbd, sd, acc4[r][t]);
                }
              }
            } else {
              float wd[8];
              decode8(dn_base_row + static_cast<size_t>(r) * row_bytes, col, wd);
#pragma unroll
              for (int32_t t = 0; t < 4; ++t) {
                if (t < cnt) {
                  const float* ms =
                      mid_in + static_cast<size_t>(tok_slot4[t]) * static_cast<size_t>(logical_inter) + col;
                  const float4 x0 = *reinterpret_cast<const float4*>(ms);
                  const float4 x1 = *reinterpret_cast<const float4*>(ms + 4);
                  acc4[r][t] = fmaf(wd[0], x0.x, fmaf(wd[1], x0.y, fmaf(wd[2], x0.z, fmaf(wd[3], x0.w, acc4[r][t]))));
                  acc4[r][t] = fmaf(wd[4], x1.x, fmaf(wd[5], x1.y, fmaf(wd[6], x1.z, fmaf(wd[7], x1.w, acc4[r][t]))));
                }
              }
            }
          }
        }
      }
#pragma unroll
      for (int32_t r = 0; r < kRowsPerWave; ++r) {
        if (out_base + r < D) {
#pragma unroll
          for (int32_t t = 0; t < 4; ++t) {
            if (t < cnt) {
              float v = acc4[r][t];
#pragma unroll
              for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
              if (lane == 0) {
                slot_out[static_cast<size_t>(tok_slot4[t]) * static_cast<size_t>(D) + out_base + r] = v;
              }
            }
          }
        }
      }
      return;
    }
  }

  int32_t tok_slot[kMaxCnt];
  float acc[kRowsPerWave][kMaxCnt];
  const int32_t lim = (cnt < kMaxCnt) ? cnt : kMaxCnt;
#pragma unroll
  for (int32_t t = 0; t < kMaxCnt; ++t) {
    tok_slot[t] = (t < lim) ? bucket_slot[tk.bucket_start + t] : 0;
#pragma unroll
    for (int32_t r = 0; r < kRowsPerWave; ++r) acc[r][t] = 0.0f;
  }

  for (int32_t col = lane * 8; col < logical_inter; col += 256) {
#pragma unroll
    for (int32_t r = 0; r < kRowsPerWave; ++r) {
      if (out_base + r < D) {
        if constexpr (kUnscaledIq2 && kMaxCnt <= 4) {
          float wd[8];
          const float dbd = decode8_unscaled(
              dn_base_row + static_cast<size_t>(r) * row_bytes, col, wd);
#pragma unroll
          for (int32_t t = 0; t < kMaxCnt; ++t) {
            if (t < lim) {
              const float* ms =
                  mid_in + static_cast<size_t>(tok_slot[t]) * static_cast<size_t>(logical_inter) + col;
              const float4 x0 = *reinterpret_cast<const float4*>(ms);
              const float4 x1 = *reinterpret_cast<const float4*>(ms + 4);
              const float sd = fmaf(wd[0], x0.x, fmaf(wd[1], x0.y, fmaf(wd[2], x0.z, wd[3] * x0.w))) +
                               fmaf(wd[4], x1.x, fmaf(wd[5], x1.y, fmaf(wd[6], x1.z, wd[7] * x1.w)));
              acc[r][t] = fmaf(dbd, sd, acc[r][t]);
            }
          }
        } else {
          float wd[8];
          decode8(dn_base_row + static_cast<size_t>(r) * row_bytes, col, wd);
#pragma unroll
          for (int32_t t = 0; t < kMaxCnt; ++t) {
            if (t < lim) {
              const float* ms =
                  mid_in + static_cast<size_t>(tok_slot[t]) * static_cast<size_t>(logical_inter) + col;
              const float4 x0 = *reinterpret_cast<const float4*>(ms);
              const float4 x1 = *reinterpret_cast<const float4*>(ms + 4);
              acc[r][t] = fmaf(wd[0], x0.x, fmaf(wd[1], x0.y, fmaf(wd[2], x0.z, fmaf(wd[3], x0.w, acc[r][t]))));
              acc[r][t] = fmaf(wd[4], x1.x, fmaf(wd[5], x1.y, fmaf(wd[6], x1.z, fmaf(wd[7], x1.w, acc[r][t]))));
            }
          }
        }
      }
    }
  }
#pragma unroll
  for (int32_t r = 0; r < kRowsPerWave; ++r) {
    if (out_base + r < D) {
#pragma unroll
      for (int32_t t = 0; t < kMaxCnt; ++t) {
        if (t < lim) {
          float v = acc[r][t];
#pragma unroll
          for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
          if (lane == 0) {
            slot_out[static_cast<size_t>(tok_slot[t]) * static_cast<size_t>(D) + out_base + r] = v;
          }
        }
      }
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
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
      dev_decode_iq2xxs_8(r, col, iq2s_cb, out8);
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
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
      dev_decode_iq2xxs_8(r, col, iq2s_cb, out8);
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

__device__ __forceinline__ void dev_decode_iq2xxs_16_bf16_words(
    uint32_t q_w0,  // aux32 (28 sign bits + 4-bit scale)
    uint32_t q_w1,  // qs[l0] | (qs[l0 + 1] << 8)
    float d,
    int32_t l0,
    const uint64_t* __restrict__ iq2xxs_cb,
    uint16_t* dst16) noexcept {
  const float db = d * (0.5f + static_cast<float>(q_w0 >> 28u)) * 0.25f;
#pragma unroll
  for (int32_t sub = 0; sub < 2; ++sub) {
    const int32_t l = l0 + sub;
    const uint32_t q_byte = (sub == 0) ? (q_w1 & 0xffu) : ((q_w1 >> 8u) & 0xffu);
    const uint64_t g = iq2xxs_cb ? iq2xxs_cb[q_byte] : kDevIq2XxsGrid[q_byte];
    const uint32_t g0 = static_cast<uint32_t>(g);
    const uint32_t g1 = static_cast<uint32_t>(g >> 32u);
    const uint32_t sg = dev_iq2xs_sign8(q_w0 >> (7 * l));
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
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
  }
}

__device__ __forceinline__ void dev_prefetch_iq2xxs_16_words(
    const uint8_t* __restrict__ blk,
    int32_t in_blk,
    uint32_t& q_w0,
    uint32_t& q_w1) noexcept {
  const int32_t ib = in_blk >> 5;
  const int32_t l0 = (in_blk >> 3) & 2;
  const uint8_t* sub = blk + 2 + ib * 8;
  const uint32_t aux_lo = dev_ld_aligned_u16(sub + 4);
  const uint32_t aux_hi = dev_ld_aligned_u16(sub + 6);
  q_w0 = aux_lo | (aux_hi << 16u);
  q_w1 = dev_ld_aligned_u16(sub + l0);
}

__device__ __forceinline__ void dev_decode_iq2xxs_16_bf16(
    const uint8_t* __restrict__ row,
    int32_t col,
    const uint64_t* __restrict__ iq2xxs_cb,
    uint16_t* dst16) noexcept {
  const uint8_t* blk = row + static_cast<size_t>(col >> 8) * quant::kIq2XxsBlockBytes;
  const float d = dev_f16_to_f32(dev_ld_u16(blk));
  uint32_t q_w0, q_w1;
  const int32_t in_blk = col & 255;
  dev_prefetch_iq2xxs_16_words(blk, in_blk, q_w0, q_w1);
  dev_decode_iq2xxs_16_bf16_words(q_w0, q_w1, d, (in_blk >> 3) & 2, iq2xxs_cb, dst16);
}

// 4E-fast. 16-element half-sub-block BF16 decoders with 32-bit v_cvt_f32_ubyte0..3 +
// v_perm_b32 packed-pair sign XOR + uint4 (ds_write_b128) stores!
// Supports preloaded compact 2-VGPR quant words (for WMMA-overlapped software pipelining).
template <bool kSched = true>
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
    if constexpr (kSched) __builtin_amdgcn_sched_barrier(0);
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

template <bool kSched = true>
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
    if constexpr (kSched) __builtin_amdgcn_sched_barrier(0);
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
  __shared__ alignas(16) uint64_t s_cb2[
      kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)
          ? 1024
          : (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS) ? 256 : 1)];
  __shared__ alignas(16) uint32_t s_cb3[kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S) ? 512 : 1];

  if (tid < cnt) {
    const int32_t bpos = tk.bucket_start + tid;
    s_tok_m[tid] = bucket_token[bpos];
    s_tok_slot[tid] = bucket_slot[bpos];
  }
  if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
    for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
    for (int32_t i = tid; i < 256; i += 256) {
      s_cb2[i] = iq2s_cb ? iq2s_cb[i] : kDevIq2XxsGrid[i];
    }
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
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
      dev_decode_iq2xxs_16_bf16(r, col, s_cb2, dst16);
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
  __shared__ alignas(16) uint64_t s_cb2[
      kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)
          ? 1024
          : (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS) ? 256 : 1)];
  __shared__ alignas(16) uint32_t s_cb3[kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S) ? 512 : 1];

  if (tid < cnt) s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
    for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
    for (int32_t i = tid; i < 256; i += 256) {
      s_cb2[i] = iq2s_cb ? iq2s_cb[i] : kDevIq2XxsGrid[i];
    }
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
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
      dev_decode_iq2xxs_16_bf16(r, col, s_cb2, dst16);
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
    } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
      dev_decode_iq2xxs_16_bf16(r, col, iq2s_cb, dst16);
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

// Shared hoisted quant-block prefetch state for IQ2_S / IQ3_S BF16 WMMA MoE kernels.
// Hoists d16, qh[0..7], and sc/sb[0..7] once per 256-elem block and keeps global loads
// completely free of arithmetic until after the WMMA barrier so global_load overlaps WMMAs.
struct HoistedQuantPrefetch {
  uint32_t pf_qs_sg = 0u;
  uint32_t pf_qp1 = 0u;
  uint32_t pf_d16 = 0u;
  uint32_t pf_qh0 = 0u;
  uint32_t pf_qh1 = 0u;
  uint32_t pf_sc0 = 0u;
  uint32_t pf_sc1 = 0u;
  uint16_t cur_d16 = 0u;
  uint32_t cur_qh0 = 0u;
  uint32_t cur_qh1 = 0u;
  uint32_t cur_sc0 = 0u;
  uint32_t cur_sc1 = 0u;
};

template <uint32_t kFmt>
__device__ __forceinline__ void dev_prefetch_quant_slice(
    const uint8_t* __restrict__ row_base,
    int32_t k_cur,
    int32_t l0_const,
    HoistedQuantPrefetch& st) noexcept {
  if (!row_base) return;
  if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
    const uint8_t* b = row_base + static_cast<size_t>(k_cur >> 8) * quant::kIq2SBlockBytes;
    const int32_t ib = (k_cur & 255) >> 5;
    const uint32_t qs = *reinterpret_cast<const uint16_t*>(b + 2 + ib * 4 + l0_const);
    const uint32_t sg = *reinterpret_cast<const uint16_t*>(b + 34 + ib * 4 + l0_const);
    st.pf_qs_sg = qs | (sg << 16u);
    if ((k_cur & 255) == 0) {
      st.pf_d16 = *reinterpret_cast<const uint16_t*>(b);
      st.pf_qh0 = *reinterpret_cast<const uint16_t*>(b + 66) |
                  (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(b + 68)) << 16u);
      st.pf_qh1 = *reinterpret_cast<const uint16_t*>(b + 70) |
                  (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(b + 72)) << 16u);
      st.pf_sc0 = *reinterpret_cast<const uint16_t*>(b + 74) |
                  (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(b + 76)) << 16u);
      st.pf_sc1 = *reinterpret_cast<const uint16_t*>(b + 78) |
                  (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(b + 80)) << 16u);
    }
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
    const uint8_t* b = row_base + static_cast<size_t>(k_cur >> 8) * quant::kIq2XxsBlockBytes;
    const int32_t ib = (k_cur & 255) >> 5;
    const uint8_t* sub = b + 2 + ib * 8;
    const uint32_t aux_lo = dev_ld_aligned_u16(sub + 4);
    const uint32_t aux_hi = dev_ld_aligned_u16(sub + 6);
    st.pf_qs_sg = aux_lo | (aux_hi << 16u);
    st.pf_qp1 = dev_ld_aligned_u16(sub + l0_const);
    if ((k_cur & 255) == 0) {
      st.pf_d16 = dev_ld_aligned_u16(b);
    }
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
    const uint8_t* b = row_base + static_cast<size_t>(k_cur >> 8) * quant::kIq3SBlockBytes;
    const int32_t ib = (k_cur & 255) >> 5;
    const uint32_t qs = *reinterpret_cast<const uint16_t*>(b + 2 + ib * 8 + 2 * l0_const);
    const uint32_t sg = *reinterpret_cast<const uint16_t*>(b + 74 + ib * 4 + l0_const);
    st.pf_qs_sg = qs | (sg << 16u);
    st.pf_qp1 = *reinterpret_cast<const uint16_t*>(b + 2 + ib * 8 + 2 * l0_const + 2);
    if ((k_cur & 255) == 0) {
      st.pf_d16 = *reinterpret_cast<const uint16_t*>(b);
      st.pf_qh0 = *reinterpret_cast<const uint16_t*>(b + 66) |
                  (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(b + 68)) << 16u);
      st.pf_qh1 = *reinterpret_cast<const uint16_t*>(b + 70) |
                  (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(b + 72)) << 16u);
      st.pf_sc0 = *reinterpret_cast<const uint16_t*>(b + 106) |
                  (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(b + 108)) << 16u);
    }
  }
}

// Prefetch full 32-weight slice (both halves l0=0 and l0=2) sharing one block metadata struct!
template <uint32_t kFmt>
__device__ __forceinline__ void dev_prefetch_quant_slice32(
    const uint8_t* __restrict__ row_base,
    int32_t k_cur,
    HoistedQuantPrefetch& st,
    uint32_t& pf_qs_sg1,
    uint32_t& pf_qp1_1) noexcept {
  if (!row_base) return;
  if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
    const uint8_t* b = row_base + static_cast<size_t>(k_cur >> 8) * quant::kIq2SBlockBytes;
    const int32_t ib = (k_cur & 255) >> 5;
    const uint32_t qs_pair = *reinterpret_cast<const uint32_t*>(b + 2 + ib * 4);
    const uint32_t sg_pair = *reinterpret_cast<const uint32_t*>(b + 34 + ib * 4);
    st.pf_qs_sg = (qs_pair & 0xffffu) | ((sg_pair & 0xffffu) << 16u);
    pf_qs_sg1 = (qs_pair >> 16u) | (sg_pair & 0xffff0000u);
    if ((k_cur & 255) == 0) {
      st.pf_d16 = *reinterpret_cast<const uint16_t*>(b);
      st.pf_qh0 = *reinterpret_cast<const uint16_t*>(b + 66) |
                  (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(b + 68)) << 16u);
      st.pf_qh1 = *reinterpret_cast<const uint16_t*>(b + 70) |
                  (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(b + 72)) << 16u);
      st.pf_sc0 = *reinterpret_cast<const uint16_t*>(b + 74) |
                  (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(b + 76)) << 16u);
      st.pf_sc1 = *reinterpret_cast<const uint16_t*>(b + 78) |
                  (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(b + 80)) << 16u);
    }
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
    const uint8_t* b = row_base + static_cast<size_t>(k_cur >> 8) * quant::kIq2XxsBlockBytes;
    const int32_t ib = (k_cur & 255) >> 5;
    const uint8_t* sub = b + 2 + ib * 8;
    const uint32_t aux_lo = dev_ld_aligned_u16(sub + 4);
    const uint32_t aux_hi = dev_ld_aligned_u16(sub + 6);
    st.pf_qs_sg = aux_lo | (aux_hi << 16u);
    st.pf_qp1 = dev_ld_aligned_u16(sub + 0);
    pf_qs_sg1 = st.pf_qs_sg;
    pf_qp1_1 = dev_ld_aligned_u16(sub + 2);
    if ((k_cur & 255) == 0) {
      st.pf_d16 = dev_ld_aligned_u16(b);
    }
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
    const uint8_t* b = row_base + static_cast<size_t>(k_cur >> 8) * quant::kIq3SBlockBytes;
    const int32_t ib = (k_cur & 255) >> 5;
    const uint32_t q01 = *reinterpret_cast<const uint32_t*>(b + 2 + ib * 8);
    const uint32_t q23 = *reinterpret_cast<const uint32_t*>(b + 2 + ib * 8 + 4);
    const uint32_t sg_pair = *reinterpret_cast<const uint32_t*>(b + 74 + ib * 4);
    st.pf_qs_sg = (q01 & 0xffffu) | ((sg_pair & 0xffffu) << 16u);
    st.pf_qp1 = q01 >> 16u;
    pf_qs_sg1 = (q23 & 0xffffu) | (sg_pair & 0xffff0000u);
    pf_qp1_1 = q23 >> 16u;
    if ((k_cur & 255) == 0) {
      st.pf_d16 = *reinterpret_cast<const uint16_t*>(b);
      st.pf_qh0 = *reinterpret_cast<const uint16_t*>(b + 66) |
                  (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(b + 68)) << 16u);
      st.pf_qh1 = *reinterpret_cast<const uint16_t*>(b + 70) |
                  (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(b + 72)) << 16u);
      st.pf_sc0 = *reinterpret_cast<const uint16_t*>(b + 106) |
                  (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(b + 108)) << 16u);
    }
  }
}

template <uint32_t kFmt>
__device__ __forceinline__ void dev_decode_hoisted_slice(
    const uint8_t* __restrict__ row_base,
    int32_t k0,
    int32_t w_c,
    int32_t l0_const,
    HoistedQuantPrefetch& st,
    const uint64_t* __restrict__ cb2,
    const uint32_t* __restrict__ cb3,
    uint16_t* dst16) noexcept {
  if (!row_base) {
    *reinterpret_cast<uint4*>(dst16) = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(dst16 + 8) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
    if ((k0 & 255) == 0) {
      st.cur_d16 = static_cast<uint16_t>(st.pf_d16);
      st.cur_qh0 = st.pf_qh0;
      st.cur_qh1 = st.pf_qh1;
      st.cur_sc0 = st.pf_sc0;
      st.cur_sc1 = st.pf_sc1;
    }
    const int32_t ib = (k0 & 255) >> 5;
    const uint32_t qh = ((ib < 4 ? st.cur_qh0 : st.cur_qh1) >> ((ib & 3) * 8)) & 0xffu;
    const uint32_t sc = ((ib < 4 ? st.cur_sc0 : st.cur_sc1) >> ((ib & 3) * 8)) & 0xffu;
    const float d_val = dev_f16_to_f32(st.cur_d16);
    const uint32_t q_w0 = st.pf_qs_sg;
    const uint32_t q_w1 = qh | (sc << 8u);
    dev_decode_iq2s_16_bf16_words(q_w0, q_w1, d_val, l0_const, cb2, dst16);
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
    if ((k0 & 255) == 0) {
      st.cur_d16 = static_cast<uint16_t>(st.pf_d16);
    }
    const float d_val = dev_f16_to_f32(st.cur_d16);
    dev_decode_iq2xxs_16_bf16_words(st.pf_qs_sg, st.pf_qp1, d_val, l0_const, cb2, dst16);
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
    if ((k0 & 255) == 0) {
      st.cur_d16 = static_cast<uint16_t>(st.pf_d16);
      st.cur_qh0 = st.pf_qh0;
      st.cur_qh1 = st.pf_qh1;
      st.cur_sc0 = st.pf_sc0;
    }
    const int32_t ib = (k0 & 255) >> 5;
    const uint32_t qh = ((ib < 4 ? st.cur_qh0 : st.cur_qh1) >> ((ib & 3) * 8)) & 0xffu;
    const uint32_t sb = (st.cur_sc0 >> ((ib >> 1) * 8)) & 0xffu;
    const float d_val = dev_f16_to_f32(st.cur_d16);
    const uint32_t q_w0 = (st.pf_qs_sg & 0xffffu) | (st.pf_qp1 << 16u);
    const uint32_t q_w1 = (st.pf_qs_sg >> 16u) | (qh << 16u) | (sb << 24u);
    dev_decode_iq3s_16_bf16_words(q_w0, q_w1, d_val, ib, l0_const, cb3, dst16);
  } else {
    dev_decode_mxfp4_16_bf16(row_base, k0 + w_c, dst16);
  }
}

template <uint32_t kFmt>
__device__ __forceinline__ void dev_decode_hoisted_second16(
    const uint8_t* __restrict__ row_base,
    int32_t k0,
    uint32_t pf_qs_sg1,
    uint32_t pf_qp1_1,
    const HoistedQuantPrefetch& st,
    const uint64_t* __restrict__ cb2,
    const uint32_t* __restrict__ cb3,
    uint16_t* dst16) noexcept {
  if (!row_base) {
    *reinterpret_cast<uint4*>(dst16) = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(dst16 + 8) = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
    const int32_t ib = (k0 & 255) >> 5;
    const uint32_t qh = ((ib < 4 ? st.cur_qh0 : st.cur_qh1) >> ((ib & 3) * 8)) & 0xffu;
    const uint32_t sc = ((ib < 4 ? st.cur_sc0 : st.cur_sc1) >> ((ib & 3) * 8)) & 0xffu;
    const float d_val = dev_f16_to_f32(st.cur_d16);
    dev_decode_iq2s_16_bf16_words(pf_qs_sg1, qh | (sc << 8u), d_val, 2, cb2, dst16);
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
    const float d_val = dev_f16_to_f32(st.cur_d16);
    dev_decode_iq2xxs_16_bf16_words(pf_qs_sg1, pf_qp1_1, d_val, 2, cb2, dst16);
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
    const int32_t ib = (k0 & 255) >> 5;
    const uint32_t qh = ((ib < 4 ? st.cur_qh0 : st.cur_qh1) >> ((ib & 3) * 8)) & 0xffu;
    const uint32_t sb = (st.cur_sc0 >> ((ib >> 1) * 8)) & 0xffu;
    const float d_val = dev_f16_to_f32(st.cur_d16);
    const uint32_t q_w0 = (pf_qs_sg1 & 0xffffu) | (pf_qp1_1 << 16u);
    const uint32_t q_w1 = (pf_qs_sg1 >> 16u) | (qh << 16u) | (sb << 24u);
    dev_decode_iq3s_16_bf16_words(q_w0, q_w1, d_val, ib, 2, cb3, dst16);
  } else {
    dev_decode_mxfp4_16_bf16(row_base, k0 + 16, dst16);
  }
}

// 4F-wmma128. 128-Token x 64-Output-Row Wave32 WMMA Mix-a W13(SiTU) Kernel (256 threads = 8 waves, BK = 32).
// Dynamically packs cnt<=64 tiles into 64x128 (halving WGs & X_bucket reads) and uses 128x64 for cnt>64,
// keeping LDS at 28 KB and <=192 VGPRs (2 WGs/CU).
template <uint32_t kFmt>
__global__ void __launch_bounds__(256, 2) k_vellum_moe_grouped_w13_situ_wmma128(
    const uint8_t* __restrict__ gu_base,
    size_t gu_expert_stride,
    const uint16_t* __restrict__ X_bucket_bf16,
    const ExpertTileTicket* __restrict__ tickets,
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
  if (cnt <= 64 && (static_cast<int32_t>(blockIdx.x) & 1) != 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  struct Lds128 {
    alignas(16) uint16_t sX[128][32 + 8];
    alignas(16) uint16_t sWg[64][32 + 8];
    alignas(16) uint16_t sWu[64][32 + 8];
  };
  struct Lds64x128 {
    alignas(16) uint16_t sX[64][32];
    alignas(16) uint16_t sWg[128][32];
    alignas(16) uint16_t sWu[128][32];
  };
  __shared__ union {
    Lds128 b128;
    Lds64x128 b64;
  } u_lds;
  __shared__ alignas(16) uint64_t s_cb2[
      kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)
          ? 1024
          : (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS) ? 256 : 1)];
  __shared__ alignas(16) uint32_t s_cb3[kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S) ? 512 : 1];

  if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
    for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
    for (int32_t i = tid; i < 256; i += 256) {
      s_cb2[i] = iq2s_cb ? iq2s_cb[i] : kDevIq2XxsGrid[i];
    }
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
    for (int32_t i = tid; i < 512; i += 256) s_cb3[i] = iq3s_cb[i];
  }
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(
      static_cast<VellumQuantFormat>(kFmt), static_cast<size_t>(D));
  const uint8_t* exp_ptr = gu_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t row_in_16 = lane & 15;

  if (cnt <= 64) {
    const int32_t wm = (wave >> 2) * 32;  // 0, 32
    const int32_t wn = (wave & 3) * 32;   // 0, 32, 64, 96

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

    const int32_t x_r = tid >> 2;
    const int32_t x_c = (tid & 3) << 3;
    const int32_t x_sc = dev_swiz32(x_r, x_c);
    const uint16_t* x_ptr = (x_r < cnt)
                                ? (X_bucket_bf16 + static_cast<size_t>(tk.bucket_start + x_r) * static_cast<size_t>(D))
                                : nullptr;

    const int32_t is_up = tid >> 7;
    const int32_t w_r = tid & 127;
    const int32_t gr = tile_n + w_r;
    const size_t w_idx = is_up
                             ? (interleaved_gu ? static_cast<size_t>(2 * gr + 1)
                                               : static_cast<size_t>(logical_inter + gr))
                             : (interleaved_gu ? static_cast<size_t>(2 * gr)
                                               : static_cast<size_t>(gr));
    const uint8_t* w_row_base = (gr < logical_inter) ? (exp_ptr + w_idx * row_bytes) : nullptr;
    uint16_t (*w_lds)[32] = is_up ? u_lds.b64.sWu : u_lds.b64.sWg;
    const int32_t w_sc0 = dev_swiz32(w_r, 0);
    const int32_t w_sc1 = dev_swiz32(w_r, 8);
    const int32_t w_sc2 = dev_swiz32(w_r, 16);
    const int32_t w_sc3 = dev_swiz32(w_r, 24);

    HoistedQuantPrefetch wst{};
    uint32_t pf_qs_sg1 = 0u, pf_qp1_1 = 0u;
    uint4 pf_x = make_uint4(0u, 0u, 0u, 0u);
    if (0 < D) {
      if (x_ptr) pf_x = *reinterpret_cast<const uint4*>(x_ptr + x_c);
      dev_prefetch_quant_slice32<kFmt>(w_row_base, 0, wst, pf_qs_sg1, pf_qp1_1);
    }

    const bool do_m0 = (wm < cnt);
    const bool do_m1 = (wm + 16 < cnt);
    for (int32_t k0 = 0; k0 < D; k0 += 32) {
      *reinterpret_cast<uint4*>(&u_lds.b64.sX[x_r][x_sc]) = pf_x;
      uint16_t tmp16[16];
      dev_decode_hoisted_slice<kFmt>(w_row_base, k0, 0, 0, wst, s_cb2, s_cb3, tmp16);
      *reinterpret_cast<uint4*>(&w_lds[w_r][w_sc0]) = *reinterpret_cast<const uint4*>(tmp16);
      *reinterpret_cast<uint4*>(&w_lds[w_r][w_sc1]) = *reinterpret_cast<const uint4*>(tmp16 + 8);
      dev_decode_hoisted_second16<kFmt>(w_row_base, k0, pf_qs_sg1, pf_qp1_1, wst, s_cb2, s_cb3, tmp16);
      *reinterpret_cast<uint4*>(&w_lds[w_r][w_sc2]) = *reinterpret_cast<const uint4*>(tmp16);
      *reinterpret_cast<uint4*>(&w_lds[w_r][w_sc3]) = *reinterpret_cast<const uint4*>(tmp16 + 8);
      __syncthreads();

      if (k0 + 32 < D) {
        if (x_ptr) pf_x = *reinterpret_cast<const uint4*>(x_ptr + k0 + 32 + x_c);
        dev_prefetch_quant_slice32<kFmt>(w_row_base, k0 + 32, wst, pf_qs_sg1, pf_qp1_1);
      }

      if (do_m0) {
#pragma unroll
        for (int32_t ks = 0; ks < 32; ks += 16) {
          const bf16_vec16_t fa0 = ld_bf16_frag16_swiz32(u_lds.b64.sX, wm + row_in_16, ks);
          const bf16_vec16_t fg0 = ld_bf16_frag16_swiz32(u_lds.b64.sWg, wn + row_in_16, ks);
          const bf16_vec16_t fg1 = ld_bf16_frag16_swiz32(u_lds.b64.sWg, wn + 16 + row_in_16, ks);
          const bf16_vec16_t fu0 = ld_bf16_frag16_swiz32(u_lds.b64.sWu, wn + row_in_16, ks);
          const bf16_vec16_t fu1 = ld_bf16_frag16_swiz32(u_lds.b64.sWu, wn + 16 + row_in_16, ks);
          acc_g[0][0] = wmma_bf16_16x16x16(fa0, fg0, acc_g[0][0]);
          acc_g[0][1] = wmma_bf16_16x16x16(fa0, fg1, acc_g[0][1]);
          acc_u[0][0] = wmma_bf16_16x16x16(fa0, fu0, acc_u[0][0]);
          acc_u[0][1] = wmma_bf16_16x16x16(fa0, fu1, acc_u[0][1]);
          if (do_m1) {
            const bf16_vec16_t fa1 = ld_bf16_frag16_swiz32(u_lds.b64.sX, wm + 16 + row_in_16, ks);
            acc_g[1][0] = wmma_bf16_16x16x16(fa1, fg0, acc_g[1][0]);
            acc_g[1][1] = wmma_bf16_16x16x16(fa1, fg1, acc_g[1][1]);
            acc_u[1][0] = wmma_bf16_16x16x16(fa1, fu0, acc_u[1][0]);
            acc_u[1][1] = wmma_bf16_16x16x16(fa1, fu1, acc_u[1][1]);
          }
          __builtin_amdgcn_sched_barrier(0);
        }
      }
      __syncthreads();
    }
    if (!do_m0) return;

    const int32_t col = lane & 15;
    const int32_t half_off = lane >> 4;
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
      const int32_t gn = tile_n + wn + in * 16 + col;
      if (gn < logical_inter) {
#pragma unroll
        for (int32_t im = 0; im < 2; ++im) {
          if (wm + im * 16 >= cnt) continue;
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
    return;
  }

  // cnt > 64: 128 x 64
  const int32_t wm = (wave >> 1) * 32;   // 0, 32, 64, 96
  const int32_t wn = (wave & 1) * 32;    // 0, 32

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

  const int32_t x_r0 = tid >> 2;         // 0..63
  const int32_t x_c = (tid & 3) << 3;    // 0, 8, 16, 24
  const uint16_t* x_ptr0 = (x_r0 < cnt) ? (X_bucket_bf16 + static_cast<size_t>(tk.bucket_start + x_r0) * static_cast<size_t>(D)) : nullptr;
  const uint16_t* x_ptr1 = ((x_r0 + 64) < cnt) ? (X_bucket_bf16 + static_cast<size_t>(tk.bucket_start + x_r0 + 64) * static_cast<size_t>(D)) : nullptr;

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
  const uint8_t* w_row_base = w_valid ? (exp_ptr + w_idx * row_bytes) : nullptr;
  uint16_t* w_lds_dst = is_up ? &u_lds.b128.sWu[w_r][w_c] : &u_lds.b128.sWg[w_r][w_c];
  const int32_t l0_const = (w_c >> 3) & 2;

  HoistedQuantPrefetch wst{};
  uint4 pf_x0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x1 = make_uint4(0u, 0u, 0u, 0u);

  if (0 < D) {
    if (x_ptr0) pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + x_c);
    if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + x_c);
    dev_prefetch_quant_slice<kFmt>(w_row_base, 0, l0_const, wst);
  }

  const bool do_m0 = (wm < cnt);
  const bool do_m1 = (wm + 16 < cnt);
  for (int32_t k0 = 0; k0 < D; k0 += 32) {
    *reinterpret_cast<uint4*>(&u_lds.b128.sX[x_r0][x_c]) = pf_x0;
    *reinterpret_cast<uint4*>(&u_lds.b128.sX[x_r0 + 64][x_c]) = pf_x1;
    dev_decode_hoisted_slice<kFmt>(w_row_base, k0, w_c, l0_const, wst, s_cb2, s_cb3, w_lds_dst);
    __syncthreads();

    if (k0 + 32 < D) {
      if (x_ptr0) pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + k0 + 32 + x_c);
      if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + k0 + 32 + x_c);
      dev_prefetch_quant_slice<kFmt>(w_row_base, k0 + 32, l0_const, wst);
    }

    if (do_m0) {
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const bf16_vec16_t fa0 = ld_bf16_frag16(&u_lds.b128.sX[wm + row_in_16][ks]);
        const bf16_vec16_t fg0 = ld_bf16_frag16(&u_lds.b128.sWg[wn + row_in_16][ks]);
        const bf16_vec16_t fg1 = ld_bf16_frag16(&u_lds.b128.sWg[wn + 16 + row_in_16][ks]);
        const bf16_vec16_t fu0 = ld_bf16_frag16(&u_lds.b128.sWu[wn + row_in_16][ks]);
        const bf16_vec16_t fu1 = ld_bf16_frag16(&u_lds.b128.sWu[wn + 16 + row_in_16][ks]);
        acc_g[0][0] = wmma_bf16_16x16x16(fa0, fg0, acc_g[0][0]);
        acc_g[0][1] = wmma_bf16_16x16x16(fa0, fg1, acc_g[0][1]);
        acc_u[0][0] = wmma_bf16_16x16x16(fa0, fu0, acc_u[0][0]);
        acc_u[0][1] = wmma_bf16_16x16x16(fa0, fu1, acc_u[0][1]);
        if (do_m1) {
          const bf16_vec16_t fa1 = ld_bf16_frag16(&u_lds.b128.sX[wm + 16 + row_in_16][ks]);
          acc_g[1][0] = wmma_bf16_16x16x16(fa1, fg0, acc_g[1][0]);
          acc_g[1][1] = wmma_bf16_16x16x16(fa1, fg1, acc_g[1][1]);
          acc_u[1][0] = wmma_bf16_16x16x16(fa1, fu0, acc_u[1][0]);
          acc_u[1][1] = wmma_bf16_16x16x16(fa1, fu1, acc_u[1][1]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    __syncthreads();
  }
  if (!do_m0) return;

  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t in = 0; in < 2; ++in) {
    const int32_t gn = tile_n + wn + in * 16 + col;
    if (gn < logical_inter) {
#pragma unroll
      for (int32_t im = 0; im < 2; ++im) {
        if (wm + im * 16 >= cnt) continue;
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

// 4F-wmma64-bf16. 64-Token x 64-Output-Row Wave32 WMMA Mix-a W13(SiTU) Kernel for M=64..1023.
// Reads bucket-contiguous X_bucket_bf16 and writes bucket-contiguous mid_out_bf16.
template <uint32_t kFmt>
__global__ void __launch_bounds__(256, 2) k_vellum_moe_grouped_w13_situ_wmma64_bf16(
    const uint8_t* __restrict__ gu_base,
    size_t gu_expert_stride,
    const uint16_t* __restrict__ X_bucket_bf16,
    const ExpertTileTicket* __restrict__ tickets,
    const uint64_t* __restrict__ iq2s_cb,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ mid_out_bf16,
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
  const int32_t wm = (wave >> 1) * 16;   // 0, 16, 32, 48
  const int32_t wn = (wave & 1) * 32;    // 0, 32
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;

  __shared__ alignas(16) uint16_t sX[64][32 + 8];
  __shared__ alignas(16) uint16_t sWg[64][32 + 8];
  __shared__ alignas(16) uint16_t sWu[64][32 + 8];
  __shared__ alignas(16) uint64_t s_cb2[
      kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)
          ? 1024
          : (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS) ? 256 : 1)];
  __shared__ alignas(16) uint32_t s_cb3[kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S) ? 512 : 1];

  if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
    for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
    for (int32_t i = tid; i < 256; i += 256) {
      s_cb2[i] = iq2s_cb ? iq2s_cb[i] : kDevIq2XxsGrid[i];
    }
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
    for (int32_t i = tid; i < 512; i += 256) s_cb3[i] = iq3s_cb[i];
  }
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(
      static_cast<VellumQuantFormat>(kFmt), static_cast<size_t>(D));
  const uint8_t* exp_ptr = gu_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;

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

  const int32_t x_r = tid >> 2;          // 0..63
  const int32_t x_c = (tid & 3) << 3;    // 0, 8, 16, 24
  const uint16_t* x_ptr = (x_r < cnt) ? (X_bucket_bf16 + static_cast<size_t>(tk.bucket_start + x_r) * static_cast<size_t>(D)) : nullptr;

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
  const uint8_t* w_row_base = w_valid ? (exp_ptr + w_idx * row_bytes) : nullptr;
  uint16_t* w_lds_dst = is_up ? &sWu[w_r][w_c] : &sWg[w_r][w_c];
  const int32_t row_in_16 = lane & 15;
  const int32_t l0_const = (w_c >> 3) & 2;

  HoistedQuantPrefetch wst{};
  uint4 pf_x = make_uint4(0u, 0u, 0u, 0u);
  if (0 < D) {
    if (x_ptr) pf_x = *reinterpret_cast<const uint4*>(x_ptr + x_c);
    dev_prefetch_quant_slice<kFmt>(w_row_base, 0, l0_const, wst);
  }

  for (int32_t k0 = 0; k0 < D; k0 += 32) {
    *reinterpret_cast<uint4*>(&sX[x_r][x_c]) = pf_x;
    dev_decode_hoisted_slice<kFmt>(w_row_base, k0, w_c, l0_const, wst, s_cb2, s_cb3, w_lds_dst);
    __syncthreads();

    if (k0 + 32 < D) {
      if (x_ptr) pf_x = *reinterpret_cast<const uint4*>(x_ptr + k0 + 32 + x_c);
      dev_prefetch_quant_slice<kFmt>(w_row_base, k0 + 32, l0_const, wst);
    }

    if (wm < cnt) {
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
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    __syncthreads();
  }
  if (wm >= cnt) return;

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
          mid_out_bf16[static_cast<size_t>(tk.bucket_start + gm) *
                           static_cast<size_t>(logical_inter) + gn] =
              dev_f32_to_bf16(situ_f32(acc_g[in][i], acc_u[in][i], situ_beta, situ_lb));
        }
      }
    }
  }
}

// 4G-wmma128x128. 128-Token x 128-Output-Row Wave32 WMMA Mix-a W2 Kernel (256 threads = 8 waves, BK = 32).
// Dynamically packs cnt<=64 tiles into 64x256 (halving WGs & mid_in reads) and uses unbranched 128x128 for cnt>64,
// staying <=192 VGPRs (2 WGs/CU).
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
  if (cnt <= 64 && (static_cast<int32_t>(blockIdx.x) & 1) != 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;

  struct Lds128 {
    int32_t s_tok_slot[128];
    alignas(16) uint16_t sX[128][32 + 8];
    alignas(16) uint16_t sW[128][32 + 8];
  };
  struct Lds64x256 {
    int32_t s_tok_slot[64];
    alignas(16) uint16_t sX[64][32];
    alignas(16) uint16_t sW[256][32];
  };
  __shared__ union {
    Lds128 b128;
    Lds64x256 b64;
  } u_lds;
  __shared__ alignas(16) uint64_t s_cb2[
      kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)
          ? 1024
          : (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS) ? 256 : 1)];
  __shared__ alignas(16) uint32_t s_cb3[kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S) ? 512 : 1];

  if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
    for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
    for (int32_t i = tid; i < 256; i += 256) {
      s_cb2[i] = iq2s_cb ? iq2s_cb[i] : kDevIq2XxsGrid[i];
    }
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
    for (int32_t i = tid; i < 512; i += 256) s_cb3[i] = iq3s_cb[i];
  }

  const size_t row_bytes = quant_row_bytes(
      static_cast<VellumQuantFormat>(kFmt), static_cast<size_t>(stored_dn_inter));
  const uint8_t* exp_ptr = dn_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const int32_t row_in_16 = lane & 15;

  if (cnt <= 64) {
    if (tid < cnt) u_lds.b64.s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
    __syncthreads();

    const int32_t wm = (wave >> 2) * 32;  // 0, 32
    const int32_t wn = (wave & 3) * 64;   // 0, 64, 128, 192
    const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;

    f32_vec8_t acc[2][4]{};
#pragma unroll
    for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
      for (int32_t in = 0; in < 4; ++in) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
      }
    }

    const int32_t x_r = tid >> 2;
    const int32_t x_c = (tid & 3) << 3;
    const int32_t x_sc = dev_swiz32(x_r, x_c);
    const uint16_t* x_ptr = (x_r < cnt)
                                ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r) * static_cast<size_t>(logical_inter))
                                : nullptr;

    const int32_t w_r = tid;
    const int32_t gr = tile_n + w_r;
    const uint8_t* w_row_base = (gr < D) ? (exp_ptr + static_cast<size_t>(gr) * row_bytes) : nullptr;
    const int32_t w_sc0 = dev_swiz32(w_r, 0);
    const int32_t w_sc1 = dev_swiz32(w_r, 8);
    const int32_t w_sc2 = dev_swiz32(w_r, 16);
    const int32_t w_sc3 = dev_swiz32(w_r, 24);

    HoistedQuantPrefetch wst{};
    uint32_t pf_qs_sg1 = 0u, pf_qp1_1 = 0u;
    uint4 pf_x = make_uint4(0u, 0u, 0u, 0u);
    if (0 < logical_inter) {
      if (x_ptr) pf_x = *reinterpret_cast<const uint4*>(x_ptr + x_c);
      dev_prefetch_quant_slice32<kFmt>(w_row_base, 0, wst, pf_qs_sg1, pf_qp1_1);
    }

    const bool do_m0 = (wm < cnt);
    const bool do_m1 = (wm + 16 < cnt);

    for (int32_t k0 = 0; k0 < logical_inter; k0 += 32) {
      *reinterpret_cast<uint4*>(&u_lds.b64.sX[x_r][x_sc]) = pf_x;
      uint16_t tmp16[16];
      dev_decode_hoisted_slice<kFmt>(w_row_base, k0, 0, 0, wst, s_cb2, s_cb3, tmp16);
      *reinterpret_cast<uint4*>(&u_lds.b64.sW[w_r][w_sc0]) = *reinterpret_cast<const uint4*>(tmp16);
      *reinterpret_cast<uint4*>(&u_lds.b64.sW[w_r][w_sc1]) = *reinterpret_cast<const uint4*>(tmp16 + 8);
      dev_decode_hoisted_second16<kFmt>(w_row_base, k0, pf_qs_sg1, pf_qp1_1, wst, s_cb2, s_cb3, tmp16);
      *reinterpret_cast<uint4*>(&u_lds.b64.sW[w_r][w_sc2]) = *reinterpret_cast<const uint4*>(tmp16);
      *reinterpret_cast<uint4*>(&u_lds.b64.sW[w_r][w_sc3]) = *reinterpret_cast<const uint4*>(tmp16 + 8);
      __syncthreads();

      if (k0 + 32 < logical_inter) {
        if (x_ptr) pf_x = *reinterpret_cast<const uint4*>(x_ptr + k0 + 32 + x_c);
        dev_prefetch_quant_slice32<kFmt>(w_row_base, k0 + 32, wst, pf_qs_sg1, pf_qp1_1);
      }

      if (do_m0) {
#pragma unroll
        for (int32_t ks = 0; ks < 32; ks += 16) {
          const bf16_vec16_t fa0 = ld_bf16_frag16_swiz32(u_lds.b64.sX, wm + row_in_16, ks);
#pragma unroll
          for (int32_t in = 0; in < 4; ++in) {
            const bf16_vec16_t fb = ld_bf16_frag16_swiz32(u_lds.b64.sW, wn + in * 16 + row_in_16, ks);
            acc[0][in] = wmma_bf16_16x16x16(fa0, fb, acc[0][in]);
          }
          if (do_m1) {
            const bf16_vec16_t fa1 = ld_bf16_frag16_swiz32(u_lds.b64.sX, wm + 16 + row_in_16, ks);
#pragma unroll
            for (int32_t in = 0; in < 4; ++in) {
              const bf16_vec16_t fb = ld_bf16_frag16_swiz32(u_lds.b64.sW, wn + in * 16 + row_in_16, ks);
              acc[1][in] = wmma_bf16_16x16x16(fa1, fb, acc[1][in]);
            }
          }
          __builtin_amdgcn_sched_barrier(0);
        }
      }
      __syncthreads();
    }

    if (!do_m0) return;
    const int32_t col = lane & 15;
    const int32_t half_off = lane >> 4;
#pragma unroll
    for (int32_t in = 0; in < 4; ++in) {
      const int32_t gn = tile_n + wn + in * 16 + col;
      if (gn < D) {
#pragma unroll
        for (int32_t im = 0; im < 2; ++im) {
          if (wm + im * 16 >= cnt) continue;
#pragma unroll
          for (int32_t i = 0; i < 8; ++i) {
            const int32_t gm = wm + im * 16 + i * 2 + half_off;
            if (gm < cnt) {
              slot_out_bf16[static_cast<size_t>(u_lds.b64.s_tok_slot[gm]) * static_cast<size_t>(D) + gn] =
                  dev_f32_to_bf16(acc[im][in][i]);
            }
          }
        }
      }
    }
    return;
  }

  // cnt > 64: 128 x 128
  const int32_t wm = (wave >> 2) * 64;   // 0 or 64
  const int32_t wn = (wave & 3) * 32;    // 0, 32, 64, 96
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;

  if (tid < cnt) u_lds.b128.s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  __syncthreads();

  f32_vec8_t acc[4][2];
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t x_r0 = tid >> 2;
  const int32_t x_c = (tid & 3) << 3;
  const uint16_t* x_ptr0 = mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r0) * static_cast<size_t>(logical_inter);
  const uint16_t* x_ptr1 = ((x_r0 + 64) < cnt) ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r0 + 64) * static_cast<size_t>(logical_inter)) : nullptr;

  const int32_t w_r = tid >> 1;
  const int32_t w_c = (tid & 1) << 4;
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < D);
  const uint8_t* w_row_base = w_valid ? (exp_ptr + static_cast<size_t>(gr) * row_bytes) : nullptr;
  const int32_t l0_const = (w_c >> 3) & 2;

  HoistedQuantPrefetch wst{};
  uint4 pf_x0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x1 = make_uint4(0u, 0u, 0u, 0u);
  if (0 < logical_inter) {
    pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + x_c);
    if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + x_c);
    dev_prefetch_quant_slice<kFmt>(w_row_base, 0, l0_const, wst);
  }

  for (int32_t k0 = 0; k0 < logical_inter; k0 += 32) {
    *reinterpret_cast<uint4*>(&u_lds.b128.sX[x_r0][x_c]) = pf_x0;
    *reinterpret_cast<uint4*>(&u_lds.b128.sX[x_r0 + 64][x_c]) = pf_x1;
    dev_decode_hoisted_slice<kFmt>(w_row_base, k0, w_c, l0_const, wst, s_cb2, s_cb3, &u_lds.b128.sW[w_r][w_c]);
    __syncthreads();

    if (k0 + 32 < logical_inter) {
      pf_x0 = *reinterpret_cast<const uint4*>(x_ptr0 + k0 + 32 + x_c);
      if (x_ptr1) pf_x1 = *reinterpret_cast<const uint4*>(x_ptr1 + k0 + 32 + x_c);
      dev_prefetch_quant_slice<kFmt>(w_row_base, k0 + 32, l0_const, wst);
    }

#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      const bf16_vec16_t fb0 = ld_bf16_frag16(&u_lds.b128.sW[wn + row_in_16][ks]);
      const bf16_vec16_t fb1 = ld_bf16_frag16(&u_lds.b128.sW[wn + 16 + row_in_16][ks]);
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        const bf16_vec16_t fa = ld_bf16_frag16(&u_lds.b128.sX[wm + im * 16 + row_in_16][ks]);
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
        if (wm + im * 16 >= cnt) continue;
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t gm = wm + im * 16 + i * 2 + half_off;
          if (gm < cnt) {
            slot_out_bf16[static_cast<size_t>(u_lds.b128.s_tok_slot[gm]) * static_cast<size_t>(D) + gn] =
                dev_f32_to_bf16(acc[im][in][i]);
          }
        }
      }
    }
  }
}

// 4G-wmma64x128-bf16. 64-Token x 128-Output-Row Wave32 WMMA Mix-a W2 Kernel for M=64..1023.
// Reads bucket-contiguous BF16 mid_in, uses hoisted block-metadata async prefetch, and writes slot_out_bf16.
template <uint32_t kFmt>
__global__ void __launch_bounds__(256, 2) k_vellum_moe_grouped_w2_wmma64x128_bf16(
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
  __shared__ alignas(16) uint64_t s_cb2[
      kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)
          ? 1024
          : (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS) ? 256 : 1)];
  __shared__ alignas(16) uint32_t s_cb3[kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S) ? 512 : 1];

  if (tid < cnt) s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_S)) {
    for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ2_XXS)) {
    for (int32_t i = tid; i < 256; i += 256) {
      s_cb2[i] = iq2s_cb ? iq2s_cb[i] : kDevIq2XxsGrid[i];
    }
  } else if constexpr (kFmt == static_cast<uint32_t>(VellumQuantFormat::IQ3_S)) {
    for (int32_t i = tid; i < 512; i += 256) s_cb3[i] = iq3s_cb[i];
  }
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(
      static_cast<VellumQuantFormat>(kFmt), static_cast<size_t>(stored_dn_inter));
  const uint8_t* exp_ptr = dn_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;

  f32_vec8_t acc[2][2]{};
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) acc[im][in][i] = 0.0f;
    }
  }

  const int32_t x_r = tid >> 2;          // 0..63
  const int32_t x_c = (tid & 3) << 3;    // 0, 8, 16, 24
  const uint16_t* x_ptr = (x_r < cnt) ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r) * static_cast<size_t>(logical_inter)) : nullptr;

  const int32_t w_r = tid >> 1;          // 0..127
  const int32_t w_c = (tid & 1) << 4;    // 0 or 16
  const int32_t gr = tile_n + w_r;
  const bool w_valid = (gr < D);
  const uint8_t* w_row_base = w_valid ? (exp_ptr + static_cast<size_t>(gr) * row_bytes) : nullptr;
  const int32_t row_in_16 = lane & 15;
  const int32_t l0_const = (w_c >> 3) & 2;

  HoistedQuantPrefetch wst{};
  uint4 pf_x = make_uint4(0u, 0u, 0u, 0u);
  if (0 < logical_inter) {
    if (x_ptr) pf_x = *reinterpret_cast<const uint4*>(x_ptr + x_c);
    dev_prefetch_quant_slice<kFmt>(w_row_base, 0, l0_const, wst);
  }

  for (int32_t k0 = 0; k0 < logical_inter; k0 += 32) {
    *reinterpret_cast<uint4*>(&sX[x_r][x_c]) = pf_x;
    dev_decode_hoisted_slice<kFmt>(w_row_base, k0, w_c, l0_const, wst, s_cb2, s_cb3, &sW[w_r][w_c]);
    __syncthreads();

    if (k0 + 32 < logical_inter) {
      if (x_ptr) pf_x = *reinterpret_cast<const uint4*>(x_ptr + k0 + 32 + x_c);
      dev_prefetch_quant_slice<kFmt>(w_row_base, k0 + 32, l0_const, wst);
    }

    if (wm < cnt) {
      const bool do_m1 = (wm + 16 < cnt);
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const bf16_vec16_t fb0 = ld_bf16_frag16(&sW[wn + row_in_16][ks]);
        const bf16_vec16_t fb1 = ld_bf16_frag16(&sW[wn + 16 + row_in_16][ks]);
        const bf16_vec16_t fa0 = ld_bf16_frag16(&sX[wm + row_in_16][ks]);
        acc[0][0] = wmma_bf16_16x16x16(fa0, fb0, acc[0][0]);
        acc[0][1] = wmma_bf16_16x16x16(fa0, fb1, acc[0][1]);
        if (do_m1) {
          const bf16_vec16_t fa1 = ld_bf16_frag16(&sX[wm + 16 + row_in_16][ks]);
          acc[1][0] = wmma_bf16_16x16x16(fa1, fb0, acc[1][0]);
          acc[1][1] = wmma_bf16_16x16x16(fa1, fb1, acc[1][1]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    __syncthreads();
  }
  if (wm >= cnt) return;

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

// 4H-hoist-iq2s. Specialized IQ2_S W13(SiTU) kernel for cnt > 64 using 128-element hoisted
// block loads across 2 threads per weight row + dev_swiz32 (~160 VGPRs, 24 KB LDS, 0 spill, 2 WGs/CU).
__global__ void __launch_bounds__(256, 2) k_vellum_moe_grouped_w13_situ_wmma128_hoist_iq2s(
    const uint8_t* __restrict__ gu_base,
    size_t gu_expert_stride,
    const uint16_t* __restrict__ X_bucket_bf16,
    const ExpertTileTicket* __restrict__ tickets,
    const uint64_t* __restrict__ iq2s_cb,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t D,
    int32_t logical_inter,
    float beta,
    float linear_beta,
    bool interleaved_gu) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 64) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;

  __shared__ alignas(16) uint16_t sX[128][32];
  __shared__ alignas(16) uint16_t sG[64][32];
  __shared__ alignas(16) uint16_t sU[64][32];
  __shared__ alignas(16) uint64_t s_cb2[1024];
  for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(VellumQuantFormat::IQ2_S, static_cast<size_t>(D));
  const uint8_t* exp_ptr = gu_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const bool is_up = (tid >= 128);
  const int32_t w_r = (tid & 127) >> 1;
  const int32_t half = tid & 1;
  const int32_t gr = tile_n + w_r;
  const size_t w_idx = is_up
      ? (interleaved_gu ? static_cast<size_t>(2 * gr + 1) : static_cast<size_t>(logical_inter + gr))
      : (interleaved_gu ? static_cast<size_t>(2 * gr) : static_cast<size_t>(gr));
  const uint8_t* row_base = (gr < logical_inter) ? (exp_ptr + w_idx * row_bytes) : nullptr;

  f32_vec8_t acc_g[2][2]{};
  f32_vec8_t acc_u[2][2]{};
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
#pragma unroll
      for (int32_t q = 0; q < 8; ++q) {
        acc_g[i][j][q] = 0.0f;
        acc_u[i][j][q] = 0.0f;
      }
    }
  }

  const int32_t x_r0 = tid >> 2;
  const int32_t x_c = (tid & 3) << 3;
  const int32_t x_sc0 = dev_swiz32(x_r0, x_c);
  const int32_t x_sc1 = dev_swiz32(x_r0 + 64, x_c);
  const int32_t w_sc0 = dev_swiz32(w_r, half * 16);
  const int32_t w_sc1 = dev_swiz32(w_r, half * 16 + 8);
  const int32_t row_in_16 = lane & 15;
  const uint16_t* xp0 = (x_r0 < cnt) ? (X_bucket_bf16 + static_cast<size_t>(tk.bucket_start + x_r0) * static_cast<size_t>(D)) : nullptr;
  const uint16_t* xp1 = (x_r0 + 64 < cnt) ? (X_bucket_bf16 + static_cast<size_t>(tk.bucket_start + x_r0 + 64) * static_cast<size_t>(D)) : nullptr;
  uint4 pf_x0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x1 = make_uint4(0u, 0u, 0u, 0u);
  if (0 < D && (x_c + 8 <= D)) {
    if (xp0) pf_x0 = *reinterpret_cast<const uint4*>(xp0 + x_c);
    if (xp1) pf_x1 = *reinterpret_cast<const uint4*>(xp1 + x_c);
  }

  float d_val = 0.0f;
  uint32_t qh_w = 0u, sc_w = 0u, qs_p0 = 0u, qs_p1 = 0u, sg_p0 = 0u, sg_p1 = 0u;
  auto load_w128 = [&](int32_t k_base) {
    if (row_base) {
      const uint16_t* b16 = reinterpret_cast<const uint16_t*>(row_base + static_cast<size_t>(k_base >> 8) * 82u);
      const int32_t hi = (k_base >> 7) & 1;
      if (hi == 0) d_val = dev_f16_to_f32(b16[0]);
      qh_w = static_cast<uint32_t>(b16[33 + hi * 2]) | (static_cast<uint32_t>(b16[34 + hi * 2]) << 16u);
      sc_w = static_cast<uint32_t>(b16[37 + hi * 2]) | (static_cast<uint32_t>(b16[38 + hi * 2]) << 16u);
      const int32_t qb = 1 + hi * 8 + half;
      const int32_t sb = 17 + hi * 8 + half;
      qs_p0 = static_cast<uint32_t>(b16[qb])     | (static_cast<uint32_t>(b16[qb + 2]) << 16u);
      qs_p1 = static_cast<uint32_t>(b16[qb + 4]) | (static_cast<uint32_t>(b16[qb + 6]) << 16u);
      sg_p0 = static_cast<uint32_t>(b16[sb])     | (static_cast<uint32_t>(b16[sb + 2]) << 16u);
      sg_p1 = static_cast<uint32_t>(b16[sb + 4]) | (static_cast<uint32_t>(b16[sb + 6]) << 16u);
    }
  };
  if (0 < D) load_w128(0);
  for (int32_t k0 = 0; k0 < D; k0 += 32) {
    *reinterpret_cast<uint4*>(&sX[x_r0][x_sc0]) = pf_x0;
    *reinterpret_cast<uint4*>(&sX[x_r0 + 64][x_sc1]) = pf_x1;

    const int32_t ib = (k0 >> 5) & 3;
    const uint32_t qh_b = (qh_w >> (ib * 8)) & 0xffu;
    const uint32_t sc_b = (sc_w >> (ib * 8)) & 0xffu;
    const uint32_t q2 = ((ib < 2 ? qs_p0 : qs_p1) >> ((ib & 1) * 16)) & 0xffffu;
    const uint32_t s2 = ((ib < 2 ? sg_p0 : sg_p1) >> ((ib & 1) * 16)) & 0xffffu;
    uint16_t tmp[16];
    const uint4* u = reinterpret_cast<const uint4*>(tmp);
    dev_decode_iq2s_16_bf16_words<false>(q2 | (s2 << 16u), qh_b | (sc_b << 8u), d_val, half * 2, s_cb2, tmp);
    if (is_up) {
      *reinterpret_cast<uint4*>(&sU[w_r][w_sc0]) = u[0];
      *reinterpret_cast<uint4*>(&sU[w_r][w_sc1]) = u[1];
    } else {
      *reinterpret_cast<uint4*>(&sG[w_r][w_sc0]) = u[0];
      *reinterpret_cast<uint4*>(&sG[w_r][w_sc1]) = u[1];
    }
    __syncthreads();

    if (k0 + 32 < D) {
      const bool k_ok = (k0 + 32 + x_c + 8 <= D);
      pf_x0 = (xp0 && k_ok) ? *reinterpret_cast<const uint4*>(xp0 + k0 + 32 + x_c) : make_uint4(0u, 0u, 0u, 0u);
      pf_x1 = (xp1 && k_ok) ? *reinterpret_cast<const uint4*>(xp1 + k0 + 32 + x_c) : make_uint4(0u, 0u, 0u, 0u);
      if ((k0 & 127) == 96) load_w128(k0 + 32);
    }

    if (wm < cnt) {
#if defined(__CUDACC__)
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const auto fa0 = kps::keel::gpu_compat::ld_ampere_a_swiz32(sX, wm, ks, lane);
        const auto fa1 = kps::keel::gpu_compat::ld_ampere_a_swiz32(sX, wm + 16, ks, lane);
        {
          const auto fg0 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sG, wn, ks, lane);
          const auto fg1 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sG, wn + 16, ks, lane);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fg0, acc_g[0][0]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fg1, acc_g[0][1]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fg0, acc_g[1][0]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fg1, acc_g[1][1]);
        }
        {
          const auto fu0 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sU, wn, ks, lane);
          const auto fu1 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sU, wn + 16, ks, lane);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fu0, acc_u[0][0]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fu1, acc_u[0][1]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fu0, acc_u[1][0]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fu1, acc_u[1][1]);
        }
      }
#else
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const bf16_vec16_t fa0 = ld_bf16_frag16_swiz32(sX, wm + row_in_16, ks);
        const bf16_vec16_t fa1 = ld_bf16_frag16_swiz32(sX, wm + 16 + row_in_16, ks);
        {
          const bf16_vec16_t fg0 = ld_bf16_frag16_swiz32(sG, wn + row_in_16, ks);
          const bf16_vec16_t fg1 = ld_bf16_frag16_swiz32(sG, wn + 16 + row_in_16, ks);
          acc_g[0][0] = wmma_bf16_16x16x16(fa0, fg0, acc_g[0][0]);
          acc_g[0][1] = wmma_bf16_16x16x16(fa0, fg1, acc_g[0][1]);
          acc_g[1][0] = wmma_bf16_16x16x16(fa1, fg0, acc_g[1][0]);
          acc_g[1][1] = wmma_bf16_16x16x16(fa1, fg1, acc_g[1][1]);
        }
        {
          const bf16_vec16_t fu0 = ld_bf16_frag16_swiz32(sU, wn + row_in_16, ks);
          const bf16_vec16_t fu1 = ld_bf16_frag16_swiz32(sU, wn + 16 + row_in_16, ks);
          acc_u[0][0] = wmma_bf16_16x16x16(fa0, fu0, acc_u[0][0]);
          acc_u[0][1] = wmma_bf16_16x16x16(fa0, fu1, acc_u[0][1]);
          acc_u[1][0] = wmma_bf16_16x16x16(fa1, fu0, acc_u[1][0]);
          acc_u[1][1] = wmma_bf16_16x16x16(fa1, fu1, acc_u[1][1]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
#endif
    }
    __syncthreads();
  }
  if (wm >= cnt) return;

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t tm = wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (tm < cnt && gn < logical_inter) {
          mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) * static_cast<size_t>(logical_inter) + gn] =
              dev_f32_to_bf16(situ_f32(acc_g[im][in][i], acc_u[im][in][i], beta, linear_beta));
        }
      }
    }
  }
#else
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
      const int32_t gn = tile_n + wn + in * 16 + col;
      if (gn < logical_inter) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t tm = wm + im * 16 + i * 2 + half_off;
          if (tm < cnt) {
            mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) * static_cast<size_t>(logical_inter) + gn] =
                dev_f32_to_bf16(situ_f32(acc_g[im][in][i], acc_u[im][in][i], beta, linear_beta));
          }
        }
      }
    }
  }
#endif
}

// 4I-pack64-iq2s. Specialized IQ2_S W13(SiTU) 64x64 packed kernel for 1 <= cnt <= 64
// using 2 threads per weight row + dev_swiz32 (~112 VGPRs, 20 KB LDS, 0 spill, 3 WGs/CU).
__global__ void __launch_bounds__(256, 3) k_vellum_moe_grouped_w13_situ_wmma128_pack64_iq2s(
    const uint8_t* __restrict__ gu_base,
    size_t gu_expert_stride,
    const uint16_t* __restrict__ X_bucket_bf16,
    const ExpertTileTicket* __restrict__ tickets,
    const uint64_t* __restrict__ iq2s_cb,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t D,
    int32_t logical_inter,
    float beta,
    float linear_beta,
    bool interleaved_gu) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0 || cnt > 64) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;
  const int32_t wn = (wave & 1) * 32;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;

  __shared__ alignas(16) uint16_t sX[64][32];
  __shared__ alignas(16) uint16_t sG[64][32];
  __shared__ alignas(16) uint16_t sU[64][32];
  __shared__ alignas(16) uint64_t s_cb2[1024];
  for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(VellumQuantFormat::IQ2_S, static_cast<size_t>(D));
  const uint8_t* exp_ptr = gu_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const bool is_up = (tid >= 128);
  const int32_t w_r = (tid & 127) >> 1;
  const int32_t half = tid & 1;
  const int32_t gr = tile_n + w_r;
  const size_t w_idx = is_up
      ? (interleaved_gu ? static_cast<size_t>(2 * gr + 1) : static_cast<size_t>(logical_inter + gr))
      : (interleaved_gu ? static_cast<size_t>(2 * gr) : static_cast<size_t>(gr));
  const uint8_t* row_base = (gr < logical_inter) ? (exp_ptr + w_idx * row_bytes) : nullptr;

  f32_vec8_t acc_g[2]{};
  f32_vec8_t acc_u[2]{};
#pragma unroll
  for (int32_t j = 0; j < 2; ++j) {
#pragma unroll
    for (int32_t q = 0; q < 8; ++q) {
      acc_g[j][q] = 0.0f;
      acc_u[j][q] = 0.0f;
    }
  }

  const int32_t x_r = tid >> 2;
  const int32_t x_c = (tid & 3) << 3;
  const int32_t x_sc = dev_swiz32(x_r, x_c);
  const int32_t w_sc0 = dev_swiz32(w_r, half * 16);
  const int32_t w_sc1 = dev_swiz32(w_r, half * 16 + 8);
  const int32_t row_in_16 = lane & 15;
  const uint16_t* x_ptr = (x_r < cnt) ? (X_bucket_bf16 + static_cast<size_t>(tk.bucket_start + x_r) * static_cast<size_t>(D)) : nullptr;
  uint4 pf_x = make_uint4(0u, 0u, 0u, 0u);
  if (0 < D && x_ptr && (x_c + 8 <= D)) pf_x = *reinterpret_cast<const uint4*>(x_ptr + x_c);

  float d_val = 0.0f;
  uint32_t qh_w = 0u, sc_w = 0u, qs_p0 = 0u, qs_p1 = 0u, sg_p0 = 0u, sg_p1 = 0u;
  for (int32_t k0 = 0; k0 < D; k0 += 32) {
    if ((k0 & 127) == 0 && row_base) {
      const uint16_t* b16 = reinterpret_cast<const uint16_t*>(row_base + static_cast<size_t>(k0 >> 8) * 82u);
      const int32_t hi = (k0 >> 7) & 1;
      if (hi == 0) d_val = dev_f16_to_f32(b16[0]);
      qh_w = static_cast<uint32_t>(b16[33 + hi * 2]) | (static_cast<uint32_t>(b16[34 + hi * 2]) << 16u);
      sc_w = static_cast<uint32_t>(b16[37 + hi * 2]) | (static_cast<uint32_t>(b16[38 + hi * 2]) << 16u);
      const int32_t qb = 1 + hi * 8 + half;
      const int32_t sb = 17 + hi * 8 + half;
      qs_p0 = static_cast<uint32_t>(b16[qb])     | (static_cast<uint32_t>(b16[qb + 2]) << 16u);
      qs_p1 = static_cast<uint32_t>(b16[qb + 4]) | (static_cast<uint32_t>(b16[qb + 6]) << 16u);
      sg_p0 = static_cast<uint32_t>(b16[sb])     | (static_cast<uint32_t>(b16[sb + 2]) << 16u);
      sg_p1 = static_cast<uint32_t>(b16[sb + 4]) | (static_cast<uint32_t>(b16[sb + 6]) << 16u);
    }
    *reinterpret_cast<uint4*>(&sX[x_r][x_sc]) = pf_x;

    const int32_t ib = (k0 >> 5) & 3;
    const uint32_t qh_b = (qh_w >> (ib * 8u)) & 0xffu;
    const uint32_t sc_b = (sc_w >> (ib * 8u)) & 0xffu;
    const uint32_t q2 = ((ib < 2 ? qs_p0 : qs_p1) >> ((ib & 1) * 16u)) & 0xffffu;
    const uint32_t s2 = ((ib < 2 ? sg_p0 : sg_p1) >> ((ib & 1) * 16u)) & 0xffffu;
    uint16_t tmp[16];
    const uint4* u = reinterpret_cast<const uint4*>(tmp);
    dev_decode_iq2s_16_bf16_words(q2 | (s2 << 16u), qh_b | (sc_b << 8u), d_val, half * 2, s_cb2, tmp);
    if (is_up) {
      *reinterpret_cast<uint4*>(&sU[w_r][w_sc0]) = u[0];
      *reinterpret_cast<uint4*>(&sU[w_r][w_sc1]) = u[1];
    } else {
      *reinterpret_cast<uint4*>(&sG[w_r][w_sc0]) = u[0];
      *reinterpret_cast<uint4*>(&sG[w_r][w_sc1]) = u[1];
    }
    __syncthreads();

    if (k0 + 32 < D) {
      pf_x = (x_ptr && (k0 + 32 + x_c + 8 <= D))
                 ? *reinterpret_cast<const uint4*>(x_ptr + k0 + 32 + x_c)
                 : make_uint4(0u, 0u, 0u, 0u);
    }

    if (wm < cnt) {
#if defined(__CUDACC__)
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const auto fa = kps::keel::gpu_compat::ld_ampere_a_swiz32(sX, wm, ks, lane);
        {
          const auto fg0 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sG, wn, ks, lane);
          const auto fg1 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sG, wn + 16, ks, lane);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fg0, acc_g[0]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fg1, acc_g[1]);
        }
        {
          const auto fu0 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sU, wn, ks, lane);
          const auto fu1 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sU, wn + 16, ks, lane);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fu0, acc_u[0]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fu1, acc_u[1]);
        }
      }
#else
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const bf16_vec16_t fa = ld_bf16_frag16_swiz32(sX, wm + row_in_16, ks);
        {
          const bf16_vec16_t fg0 = ld_bf16_frag16_swiz32(sG, wn + row_in_16, ks);
          const bf16_vec16_t fg1 = ld_bf16_frag16_swiz32(sG, wn + 16 + row_in_16, ks);
          acc_g[0] = wmma_bf16_16x16x16(fa, fg0, acc_g[0]);
          acc_g[1] = wmma_bf16_16x16x16(fa, fg1, acc_g[1]);
        }
        {
          const bf16_vec16_t fu0 = ld_bf16_frag16_swiz32(sU, wn + row_in_16, ks);
          const bf16_vec16_t fu1 = ld_bf16_frag16_swiz32(sU, wn + 16 + row_in_16, ks);
          acc_u[0] = wmma_bf16_16x16x16(fa, fu0, acc_u[0]);
          acc_u[1] = wmma_bf16_16x16x16(fa, fu1, acc_u[1]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
#endif
    }
    __syncthreads();
  }

  if (wm < cnt) {
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t tm = wm + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (tm < cnt && gn < logical_inter) {
          mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) * static_cast<size_t>(logical_inter) + gn] =
              dev_f32_to_bf16(situ_f32(acc_g[in][i], acc_u[in][i], beta, linear_beta));
        }
      }
    }
#else
    const int32_t col = lane & 15;
    const int32_t half_off = lane >> 4;
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
      const int32_t gn = tile_n + wn + in * 16 + col;
      if (gn < logical_inter) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t tm = wm + i * 2 + half_off;
          if (tm < cnt) {
            mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) * static_cast<size_t>(logical_inter) + gn] =
                dev_f32_to_bf16(situ_f32(acc_g[in][i], acc_u[in][i], beta, linear_beta));
          }
        }
      }
    }
#endif
  }
}

// 4J-hoist-iq2s. Specialized IQ2_S W2 kernel for cnt > 64 using 256-element hoisted
// block loads across 2 threads per weight row + dev_swiz32 (~159 VGPRs, 25 KB LDS, 0 spill, 2 WGs/CU).
__global__ void __launch_bounds__(256, 2) k_vellum_moe_grouped_w2_wmma128x128_hoist_iq2s(
    const uint8_t* __restrict__ dn_base,
    size_t dn_expert_stride,
    const uint16_t* __restrict__ mid_in_bf16,
    const ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 64) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 32;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;

  __shared__ int32_t s_tok_slot[128];
  __shared__ alignas(16) uint16_t sX[128][32];
  __shared__ alignas(16) uint16_t sW[128][32];
  __shared__ alignas(16) uint64_t s_cb2[1024];
  if (tid < cnt) s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(VellumQuantFormat::IQ2_S, static_cast<size_t>(stored_dn_inter));
  const uint8_t* exp_ptr = dn_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const int32_t w_r = tid >> 1;
  const int32_t half = tid & 1;
  const int32_t gr = tile_n + w_r;
  const uint8_t* row_base = (gr < D) ? (exp_ptr + static_cast<size_t>(gr) * row_bytes) : nullptr;

  f32_vec8_t acc[4][2];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
#pragma unroll
      for (int32_t q = 0; q < 8; ++q) acc[i][j][q] = 0.0f;
    }
  }

  const int32_t x_r0 = tid >> 2;
  const int32_t x_c = (tid & 3) << 3;
  const int32_t x_sc0 = dev_swiz32(x_r0, x_c);
  const int32_t x_sc1 = dev_swiz32(x_r0 + 64, x_c);
  const int32_t w_sc0 = dev_swiz32(w_r, half * 16);
  const int32_t w_sc1 = dev_swiz32(w_r, half * 16 + 8);
  const int32_t row_in_16 = lane & 15;
  const uint16_t* xp0 = (x_r0 < cnt) ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r0) * static_cast<size_t>(logical_inter)) : nullptr;
  const uint16_t* xp1 = (x_r0 + 64 < cnt) ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r0 + 64) * static_cast<size_t>(logical_inter)) : nullptr;
  uint4 pf_x0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x1 = make_uint4(0u, 0u, 0u, 0u);
  if (0 < logical_inter && (x_c + 8 <= logical_inter)) {
    if (xp0) pf_x0 = *reinterpret_cast<const uint4*>(xp0 + x_c);
    if (xp1) pf_x1 = *reinterpret_cast<const uint4*>(xp1 + x_c);
  }

  float d_val = 0.0f;
  uint32_t qh_w = 0u, sc_w = 0u, qs_p0 = 0u, qs_p1 = 0u, sg_p0 = 0u, sg_p1 = 0u;
  auto load_w128 = [&](int32_t k_base) {
    if (row_base) {
      const uint16_t* b16 = reinterpret_cast<const uint16_t*>(row_base + static_cast<size_t>(k_base >> 8) * 82u);
      const int32_t hi = (k_base >> 7) & 1;
      if (hi == 0) d_val = dev_f16_to_f32(b16[0]);
      qh_w = static_cast<uint32_t>(b16[33 + hi * 2]) | (static_cast<uint32_t>(b16[34 + hi * 2]) << 16u);
      sc_w = static_cast<uint32_t>(b16[37 + hi * 2]) | (static_cast<uint32_t>(b16[38 + hi * 2]) << 16u);
      const int32_t qb = 1 + hi * 8 + half;
      const int32_t sb = 17 + hi * 8 + half;
      qs_p0 = static_cast<uint32_t>(b16[qb])     | (static_cast<uint32_t>(b16[qb + 2]) << 16u);
      qs_p1 = static_cast<uint32_t>(b16[qb + 4]) | (static_cast<uint32_t>(b16[qb + 6]) << 16u);
      sg_p0 = static_cast<uint32_t>(b16[sb])     | (static_cast<uint32_t>(b16[sb + 2]) << 16u);
      sg_p1 = static_cast<uint32_t>(b16[sb + 4]) | (static_cast<uint32_t>(b16[sb + 6]) << 16u);
    }
  };
  if (0 < logical_inter) load_w128(0);
  for (int32_t k0 = 0; k0 < logical_inter; k0 += 32) {
    *reinterpret_cast<uint4*>(&sX[x_r0][x_sc0]) = pf_x0;
    *reinterpret_cast<uint4*>(&sX[x_r0 + 64][x_sc1]) = pf_x1;
    const int32_t ib = (k0 >> 5) & 3;
    const uint32_t qh_b = (qh_w >> (ib * 8u)) & 0xffu;
    const uint32_t sc_b = (sc_w >> (ib * 8u)) & 0xffu;
    const uint32_t q2 = ((ib < 2 ? qs_p0 : qs_p1) >> ((ib & 1) * 16u)) & 0xffffu;
    const uint32_t s2 = ((ib < 2 ? sg_p0 : sg_p1) >> ((ib & 1) * 16u)) & 0xffffu;
    uint16_t tmp[16];
    const uint4* u = reinterpret_cast<const uint4*>(tmp);
    dev_decode_iq2s_16_bf16_words<false>(q2 | (s2 << 16u), qh_b | (sc_b << 8u), d_val, half * 2, s_cb2, tmp);
    *reinterpret_cast<uint4*>(&sW[w_r][w_sc0]) = u[0];
    *reinterpret_cast<uint4*>(&sW[w_r][w_sc1]) = u[1];
    __syncthreads();

    if (k0 + 32 < logical_inter) {
      const bool k_ok = (k0 + 32 + x_c + 8 <= logical_inter);
      pf_x0 = (xp0 && k_ok) ? *reinterpret_cast<const uint4*>(xp0 + k0 + 32 + x_c) : make_uint4(0u, 0u, 0u, 0u);
      pf_x1 = (xp1 && k_ok) ? *reinterpret_cast<const uint4*>(xp1 + k0 + 32 + x_c) : make_uint4(0u, 0u, 0u, 0u);
      if ((k0 & 127) == 96) load_w128(k0 + 32);
    }

#if defined(__CUDACC__)
#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      const auto fb0 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sW, wn, ks, lane);
      const auto fb1 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sW, wn + 16, ks, lane);
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        if (wm + im * 16 >= cnt) continue;
        const auto fa = kps::keel::gpu_compat::ld_ampere_a_swiz32(sX, wm + im * 16, ks, lane);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb0, acc[im][0]);
        kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb1, acc[im][1]);
      }
    }
#else
#pragma unroll
    for (int32_t ks = 0; ks < 32; ks += 16) {
      const bf16_vec16_t fb0 = ld_bf16_frag16_swiz32(sW, wn + row_in_16, ks);
      const bf16_vec16_t fb1 = ld_bf16_frag16_swiz32(sW, wn + 16 + row_in_16, ks);
#pragma unroll
      for (int32_t im = 0; im < 4; ++im) {
        if (wm + im * 16 >= cnt) continue;
        const bf16_vec16_t fa = ld_bf16_frag16_swiz32(sX, wm + im * 16 + row_in_16, ks);
        acc[im][0] = wmma_bf16_16x16x16(fa, fb0, acc[im][0]);
        acc[im][1] = wmma_bf16_16x16x16(fa, fb1, acc[im][1]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
#endif
    __syncthreads();
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t tm = wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
      if (tm < cnt) {
        const int32_t ds = s_tok_slot[tm];
        const int32_t col_o = kps::keel::gpu_compat::ampere_d_col_off(lane, i);
#pragma unroll
        for (int32_t in = 0; in < 2; ++in) {
          const int32_t gn = tile_n + wn + in * 16 + col_o;
          if (gn < D) {
            slot_out_bf16[static_cast<size_t>(ds) * static_cast<size_t>(D) + gn] = dev_f32_to_bf16(acc[im][in][i]);
          }
        }
      }
    }
  }
#else
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t tm = wm + im * 16 + i * 2 + half_off;
      if (tm < cnt) {
        const int32_t ds = s_tok_slot[tm];
#pragma unroll
        for (int32_t in = 0; in < 2; ++in) {
          const int32_t gn = tile_n + wn + in * 16 + col;
          if (gn < D) {
            slot_out_bf16[static_cast<size_t>(ds) * static_cast<size_t>(D) + gn] = dev_f32_to_bf16(acc[im][in][i]);
          }
        }
      }
    }
  }
#endif
}

// 4K-pack64-iq2s. Specialized IQ2_S W2 64x128 packed kernel for 1 <= cnt <= 64
// using 2 threads per weight row + dev_swiz32 (~123 VGPRs, 20.7 KB LDS, 0 spill, 3 WGs/CU).
__global__ void __launch_bounds__(256, 3) k_vellum_moe_grouped_w2_wmma128x128_pack64_iq2s(
    const uint8_t* __restrict__ dn_base,
    size_t dn_expert_stride,
    const uint16_t* __restrict__ mid_in_bf16,
    const ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint64_t* __restrict__ iq2s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0 || cnt > 64) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 32;
  const int32_t wn = (wave & 3) * 32;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;

  __shared__ alignas(16) uint16_t sX[64][32];
  __shared__ alignas(16) uint16_t sW[128][32];
  __shared__ alignas(16) uint64_t s_cb2[1024];
  for (int32_t i = tid; i < 1024; i += 256) s_cb2[i] = iq2s_cb[i];
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(VellumQuantFormat::IQ2_S, static_cast<size_t>(stored_dn_inter));
  const uint8_t* exp_ptr = dn_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const int32_t w_r = tid >> 1;
  const int32_t half = tid & 1;
  const int32_t gr = tile_n + w_r;
  const uint8_t* row_base = (gr < D) ? (exp_ptr + static_cast<size_t>(gr) * row_bytes) : nullptr;

  f32_vec8_t acc[2][2]{};
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
#pragma unroll
      for (int32_t q = 0; q < 8; ++q) acc[i][j][q] = 0.0f;
    }
  }

  const int32_t x_r = tid >> 2;
  const int32_t x_c = (tid & 3) << 3;
  const int32_t x_sc = dev_swiz32(x_r, x_c);
  const int32_t w_sc0 = dev_swiz32(w_r, half * 16);
  const int32_t w_sc1 = dev_swiz32(w_r, half * 16 + 8);
  const int32_t row_in_16 = lane & 15;
  const uint16_t* x_ptr = (x_r < cnt) ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r) * static_cast<size_t>(logical_inter)) : nullptr;
  uint4 pf_x = make_uint4(0u, 0u, 0u, 0u);
  if (0 < logical_inter && x_ptr && (x_c + 8 <= logical_inter)) pf_x = *reinterpret_cast<const uint4*>(x_ptr + x_c);

  float d_val = 0.0f;
  uint32_t qh_w = 0u, sc_w = 0u, qs_p0 = 0u, qs_p1 = 0u, sg_p0 = 0u, sg_p1 = 0u;
  for (int32_t k0 = 0; k0 < logical_inter; k0 += 32) {
    if ((k0 & 127) == 0 && row_base) {
      const uint16_t* b16 = reinterpret_cast<const uint16_t*>(row_base + static_cast<size_t>(k0 >> 8) * 82u);
      const int32_t hi = (k0 >> 7) & 1;
      if (hi == 0) d_val = dev_f16_to_f32(b16[0]);
      qh_w = static_cast<uint32_t>(b16[33 + hi * 2]) | (static_cast<uint32_t>(b16[34 + hi * 2]) << 16u);
      sc_w = static_cast<uint32_t>(b16[37 + hi * 2]) | (static_cast<uint32_t>(b16[38 + hi * 2]) << 16u);
      const int32_t qb = 1 + hi * 8 + half;
      const int32_t sb = 17 + hi * 8 + half;
      qs_p0 = static_cast<uint32_t>(b16[qb])     | (static_cast<uint32_t>(b16[qb + 2]) << 16u);
      qs_p1 = static_cast<uint32_t>(b16[qb + 4]) | (static_cast<uint32_t>(b16[qb + 6]) << 16u);
      sg_p0 = static_cast<uint32_t>(b16[sb])     | (static_cast<uint32_t>(b16[sb + 2]) << 16u);
      sg_p1 = static_cast<uint32_t>(b16[sb + 4]) | (static_cast<uint32_t>(b16[sb + 6]) << 16u);
    }
    *reinterpret_cast<uint4*>(&sX[x_r][x_sc]) = pf_x;

    const int32_t ib = (k0 >> 5) & 3;
    const uint32_t qh_b = (qh_w >> (ib * 8u)) & 0xffu;
    const uint32_t sc_b = (sc_w >> (ib * 8u)) & 0xffu;
    const uint32_t q2 = ((ib < 2 ? qs_p0 : qs_p1) >> ((ib & 1) * 16u)) & 0xffffu;
    const uint32_t s2 = ((ib < 2 ? sg_p0 : sg_p1) >> ((ib & 1) * 16u)) & 0xffffu;
    uint16_t tmp[16];
    const uint4* u = reinterpret_cast<const uint4*>(tmp);
    dev_decode_iq2s_16_bf16_words<false>(q2 | (s2 << 16u), qh_b | (sc_b << 8u), d_val, half * 2, s_cb2, tmp);
    *reinterpret_cast<uint4*>(&sW[w_r][w_sc0]) = u[0];
    *reinterpret_cast<uint4*>(&sW[w_r][w_sc1]) = u[1];
    __syncthreads();

    if (k0 + 32 < logical_inter) {
      pf_x = (x_ptr && (k0 + 32 + x_c + 8 <= logical_inter))
                 ? *reinterpret_cast<const uint4*>(x_ptr + k0 + 32 + x_c)
                 : make_uint4(0u, 0u, 0u, 0u);
    }

    if (wm < cnt) {
      const bool do_m1 = (wm + 16 < cnt);
#if defined(__CUDACC__)
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const auto fa0 = kps::keel::gpu_compat::ld_ampere_a_swiz32(sX, wm, ks, lane);
        const auto fa1 = do_m1 ? kps::keel::gpu_compat::ld_ampere_a_swiz32(sX, wm + 16, ks, lane)
                               : kps::keel::gpu_compat::AmpereFragA{0u, 0u, 0u, 0u};
#pragma unroll
        for (int32_t in = 0; in < 2; ++in) {
          const auto fb = kps::keel::gpu_compat::ld_ampere_b_swiz32(sW, wn + in * 16, ks, lane);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fb, acc[0][in]);
          if (do_m1) kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fb, acc[1][in]);
        }
      }
#else
#pragma nounroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const bf16_vec16_t fa0 = ld_bf16_frag16_swiz32(sX, wm + row_in_16, ks);
        const bf16_vec16_t fa1 = do_m1 ? ld_bf16_frag16_swiz32(sX, wm + 16 + row_in_16, ks) : bf16_vec16_t{};
#pragma unroll
        for (int32_t in = 0; in < 2; ++in) {
          const bf16_vec16_t fb = ld_bf16_frag16_swiz32(sW, wn + in * 16 + row_in_16, ks);
          acc[0][in] = wmma_bf16_16x16x16(fa0, fb, acc[0][in]);
          if (do_m1) acc[1][in] = wmma_bf16_16x16x16(fa1, fb, acc[1][in]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
#endif
    }
    __syncthreads();
  }

  int32_t* s_tok_slot = reinterpret_cast<int32_t*>(&sX[0][0]);
  if (tid < cnt) s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  __syncthreads();

  if (wm < cnt) {
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t tm = wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        if (tm < cnt) {
          const int32_t ds = s_tok_slot[tm];
          const int32_t col_o = kps::keel::gpu_compat::ampere_d_col_off(lane, i);
#pragma unroll
          for (int32_t in = 0; in < 2; ++in) {
            const int32_t gn = tile_n + wn + in * 16 + col_o;
            if (gn < D) {
              slot_out_bf16[static_cast<size_t>(ds) * static_cast<size_t>(D) + gn] = dev_f32_to_bf16(acc[im][in][i]);
            }
          }
        }
      }
    }
#else
    const int32_t col = lane & 15;
    const int32_t half_off = lane >> 4;
#pragma unroll
    for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t tm = wm + im * 16 + i * 2 + half_off;
        if (tm < cnt) {
          const int32_t ds = s_tok_slot[tm];
#pragma unroll
          for (int32_t in = 0; in < 2; ++in) {
            const int32_t gn = tile_n + wn + in * 16 + col;
            if (gn < D) {
              slot_out_bf16[static_cast<size_t>(ds) * static_cast<size_t>(D) + gn] = dev_f32_to_bf16(acc[im][in][i]);
            }
          }
        }
      }
    }
#endif
  }
}

// 4L-hoist-iq3s. Specialized IQ3_S W13(SiTU) kernel for cnt > 64 using 128-element hoisted
// block loads across 2 threads per weight row + dev_swiz32 (~162 VGPRs, 18 KB LDS, 0 spill, 2 WGs/CU).
__global__ void __launch_bounds__(256, 2) k_vellum_moe_grouped_w13_situ_wmma128_hoist_iq3s(
    const uint8_t* __restrict__ gu_base,
    size_t gu_expert_stride,
    const uint16_t* __restrict__ X_bucket_bf16,
    const ExpertTileTicket* __restrict__ tickets,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t D,
    int32_t logical_inter,
    float beta,
    float linear_beta,
    bool interleaved_gu) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 64) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 32;
  const int32_t wn = (wave & 1) * 32;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;

  __shared__ alignas(16) uint16_t sX[128][32];
  __shared__ alignas(16) uint16_t sG[64][32];
  __shared__ alignas(16) uint16_t sU[64][32];
  __shared__ alignas(16) uint32_t s_cb3[512];
  for (int32_t i = tid; i < 512; i += 256) s_cb3[i] = iq3s_cb[i];
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(VellumQuantFormat::IQ3_S, static_cast<size_t>(D));
  const uint8_t* exp_ptr = gu_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const bool is_up = (tid >= 128);
  const int32_t w_r = (tid & 127) >> 1;
  const int32_t half = tid & 1;
  const int32_t gr = tile_n + w_r;
  const size_t w_idx = is_up
      ? (interleaved_gu ? static_cast<size_t>(2 * gr + 1) : static_cast<size_t>(logical_inter + gr))
      : (interleaved_gu ? static_cast<size_t>(2 * gr) : static_cast<size_t>(gr));
  const uint8_t* row_base = (gr < logical_inter) ? (exp_ptr + w_idx * row_bytes) : nullptr;

  f32_vec8_t acc_g[2][2]{};
  f32_vec8_t acc_u[2][2]{};
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
#pragma unroll
      for (int32_t q = 0; q < 8; ++q) {
        acc_g[i][j][q] = 0.0f;
        acc_u[i][j][q] = 0.0f;
      }
    }
  }

  const int32_t x_r0 = tid >> 2;
  const int32_t x_c = (tid & 3) << 3;
  const int32_t x_sc0 = dev_swiz32(x_r0, x_c);
  const int32_t x_sc1 = dev_swiz32(x_r0 + 64, x_c);
  const int32_t w_sc0 = dev_swiz32(w_r, half * 16);
  const int32_t w_sc1 = dev_swiz32(w_r, half * 16 + 8);
  const int32_t row_in_16 = lane & 15;
  const uint16_t* xp0 = (x_r0 < cnt) ? (X_bucket_bf16 + static_cast<size_t>(tk.bucket_start + x_r0) * static_cast<size_t>(D)) : nullptr;
  const uint16_t* xp1 = (x_r0 + 64 < cnt) ? (X_bucket_bf16 + static_cast<size_t>(tk.bucket_start + x_r0 + 64) * static_cast<size_t>(D)) : nullptr;
  uint4 pf_x0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x1 = make_uint4(0u, 0u, 0u, 0u);
  if (0 < D && (x_c + 8 <= D)) {
    if (xp0) pf_x0 = *reinterpret_cast<const uint4*>(xp0 + x_c);
    if (xp1) pf_x1 = *reinterpret_cast<const uint4*>(xp1 + x_c);
  }

  float d_val = 0.0f;
  uint32_t qh_w = 0u, sc_w = 0u;
  uint32_t qp[4]{0u, 0u, 0u, 0u};
  uint32_t sg[2]{0u, 0u};
  for (int32_t k0 = 0; k0 < D; k0 += 32) {
    if ((k0 & 127) == 0 && row_base) {
      const uint16_t* b16 = reinterpret_cast<const uint16_t*>(row_base + static_cast<size_t>(k0 >> 8) * 110u);
      const int32_t hi = (k0 >> 7) & 1;
      if (hi == 0) d_val = dev_f16_to_f32(b16[0]);
      qh_w = static_cast<uint32_t>(b16[33 + hi * 2]) | (static_cast<uint32_t>(b16[34 + hi * 2]) << 16u);
      sc_w = static_cast<uint32_t>(b16[53 + hi]);
      const int32_t qb = 1 + hi * 16 + half * 2;
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        qp[i] = static_cast<uint32_t>(b16[qb + i * 4]) | (static_cast<uint32_t>(b16[qb + i * 4 + 1]) << 16u);
      }
      const int32_t sb = 37 + hi * 8 + half;
      sg[0] = static_cast<uint32_t>(b16[sb])     | (static_cast<uint32_t>(b16[sb + 2]) << 16u);
      sg[1] = static_cast<uint32_t>(b16[sb + 4]) | (static_cast<uint32_t>(b16[sb + 6]) << 16u);
    }
    *reinterpret_cast<uint4*>(&sX[x_r0][x_sc0]) = pf_x0;
    *reinterpret_cast<uint4*>(&sX[x_r0 + 64][x_sc1]) = pf_x1;

    const int32_t ib = (k0 >> 5) & 7;
    const int32_t ib_h = ib & 3;
    const uint32_t qh_b = (qh_w >> (ib_h * 8)) & 0xffu;
    const uint32_t sc_b = (sc_w >> ((ib_h >> 1) * 8)) & 0xffu;
    const uint32_t sg2 = (sg[ib_h >> 1] >> ((ib_h & 1) * 16)) & 0xffffu;
    uint16_t tmp[16];
    const uint4* u = reinterpret_cast<const uint4*>(tmp);
    dev_decode_iq3s_16_bf16_words<false>(qp[ib_h], sg2 | (qh_b << 16u) | (sc_b << 24u), d_val, ib, half * 2, s_cb3, tmp);
    if (is_up) {
      *reinterpret_cast<uint4*>(&sU[w_r][w_sc0]) = u[0];
      *reinterpret_cast<uint4*>(&sU[w_r][w_sc1]) = u[1];
    } else {
      *reinterpret_cast<uint4*>(&sG[w_r][w_sc0]) = u[0];
      *reinterpret_cast<uint4*>(&sG[w_r][w_sc1]) = u[1];
    }
    __syncthreads();

    if (k0 + 32 < D) {
      const bool k_ok = (k0 + 32 + x_c + 8 <= D);
      pf_x0 = (xp0 && k_ok) ? *reinterpret_cast<const uint4*>(xp0 + k0 + 32 + x_c) : make_uint4(0u, 0u, 0u, 0u);
      pf_x1 = (xp1 && k_ok) ? *reinterpret_cast<const uint4*>(xp1 + k0 + 32 + x_c) : make_uint4(0u, 0u, 0u, 0u);
    }

    if (wm < cnt) {
#if defined(__CUDACC__)
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const auto fa0 = kps::keel::gpu_compat::ld_ampere_a_swiz32(sX, wm, ks, lane);
        const auto fa1 = kps::keel::gpu_compat::ld_ampere_a_swiz32(sX, wm + 16, ks, lane);
        {
          const auto fg0 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sG, wn, ks, lane);
          const auto fg1 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sG, wn + 16, ks, lane);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fg0, acc_g[0][0]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fg1, acc_g[0][1]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fg0, acc_g[1][0]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fg1, acc_g[1][1]);
        }
        {
          const auto fu0 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sU, wn, ks, lane);
          const auto fu1 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sU, wn + 16, ks, lane);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fu0, acc_u[0][0]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fu1, acc_u[0][1]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fu0, acc_u[1][0]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fu1, acc_u[1][1]);
        }
      }
#else
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const bf16_vec16_t fa0 = ld_bf16_frag16_swiz32(sX, wm + row_in_16, ks);
        const bf16_vec16_t fa1 = ld_bf16_frag16_swiz32(sX, wm + 16 + row_in_16, ks);
        {
          const bf16_vec16_t fg0 = ld_bf16_frag16_swiz32(sG, wn + row_in_16, ks);
          const bf16_vec16_t fg1 = ld_bf16_frag16_swiz32(sG, wn + 16 + row_in_16, ks);
          acc_g[0][0] = wmma_bf16_16x16x16(fa0, fg0, acc_g[0][0]);
          acc_g[0][1] = wmma_bf16_16x16x16(fa0, fg1, acc_g[0][1]);
          acc_g[1][0] = wmma_bf16_16x16x16(fa1, fg0, acc_g[1][0]);
          acc_g[1][1] = wmma_bf16_16x16x16(fa1, fg1, acc_g[1][1]);
        }
        {
          const bf16_vec16_t fu0 = ld_bf16_frag16_swiz32(sU, wn + row_in_16, ks);
          const bf16_vec16_t fu1 = ld_bf16_frag16_swiz32(sU, wn + 16 + row_in_16, ks);
          acc_u[0][0] = wmma_bf16_16x16x16(fa0, fu0, acc_u[0][0]);
          acc_u[0][1] = wmma_bf16_16x16x16(fa0, fu1, acc_u[0][1]);
          acc_u[1][0] = wmma_bf16_16x16x16(fa1, fu0, acc_u[1][0]);
          acc_u[1][1] = wmma_bf16_16x16x16(fa1, fu1, acc_u[1][1]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
#endif
    }
    __syncthreads();
  }
  if (wm >= cnt) return;

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t tm = wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (tm < cnt && gn < logical_inter) {
          mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) * static_cast<size_t>(logical_inter) + gn] =
              dev_f32_to_bf16(situ_f32(acc_g[im][in][i], acc_u[im][in][i], beta, linear_beta));
        }
      }
    }
  }
#else
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
      const int32_t gn = tile_n + wn + in * 16 + col;
      if (gn < logical_inter) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t tm = wm + im * 16 + i * 2 + half_off;
          if (tm < cnt) {
            mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) * static_cast<size_t>(logical_inter) + gn] =
                dev_f32_to_bf16(situ_f32(acc_g[im][in][i], acc_u[im][in][i], beta, linear_beta));
          }
        }
      }
    }
  }
#endif
}

// 4M-pack64-iq3s. Specialized IQ3_S W13(SiTU) 64x64 packed kernel for 1 <= cnt <= 64
// using 2 threads per weight row + dev_swiz32 (~116 VGPRs, 14 KB LDS, 0 spill, 3 WGs/CU).
__global__ void __launch_bounds__(256, 3) k_vellum_moe_grouped_w13_situ_wmma128_pack64_iq3s(
    const uint8_t* __restrict__ gu_base,
    size_t gu_expert_stride,
    const uint16_t* __restrict__ X_bucket_bf16,
    const ExpertTileTicket* __restrict__ tickets,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ mid_out_bf16,
    int32_t D,
    int32_t logical_inter,
    float beta,
    float linear_beta,
    bool interleaved_gu) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0 || cnt > 64) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 1) * 16;
  const int32_t wn = (wave & 1) * 32;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 64;

  __shared__ alignas(16) uint16_t sX[64][32];
  __shared__ alignas(16) uint16_t sG[64][32];
  __shared__ alignas(16) uint16_t sU[64][32];
  __shared__ alignas(16) uint32_t s_cb3[512];
  for (int32_t i = tid; i < 512; i += 256) s_cb3[i] = iq3s_cb[i];
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(VellumQuantFormat::IQ3_S, static_cast<size_t>(D));
  const uint8_t* exp_ptr = gu_base + static_cast<size_t>(tk.expert_id) * gu_expert_stride;
  const bool is_up = (tid >= 128);
  const int32_t w_r = (tid & 127) >> 1;
  const int32_t half = tid & 1;
  const int32_t gr = tile_n + w_r;
  const size_t w_idx = is_up
      ? (interleaved_gu ? static_cast<size_t>(2 * gr + 1) : static_cast<size_t>(logical_inter + gr))
      : (interleaved_gu ? static_cast<size_t>(2 * gr) : static_cast<size_t>(gr));
  const uint8_t* row_base = (gr < logical_inter) ? (exp_ptr + w_idx * row_bytes) : nullptr;

  f32_vec8_t acc_g[2]{};
  f32_vec8_t acc_u[2]{};
#pragma unroll
  for (int32_t j = 0; j < 2; ++j) {
#pragma unroll
    for (int32_t q = 0; q < 8; ++q) {
      acc_g[j][q] = 0.0f;
      acc_u[j][q] = 0.0f;
    }
  }

  const int32_t x_r = tid >> 2;
  const int32_t x_c = (tid & 3) << 3;
  const int32_t x_sc = dev_swiz32(x_r, x_c);
  const int32_t w_sc0 = dev_swiz32(w_r, half * 16);
  const int32_t w_sc1 = dev_swiz32(w_r, half * 16 + 8);
  const int32_t row_in_16 = lane & 15;
  const uint16_t* x_ptr = (x_r < cnt) ? (X_bucket_bf16 + static_cast<size_t>(tk.bucket_start + x_r) * static_cast<size_t>(D)) : nullptr;
  uint4 pf_x = make_uint4(0u, 0u, 0u, 0u);
  if (0 < D && x_ptr && (x_c + 8 <= D)) pf_x = *reinterpret_cast<const uint4*>(x_ptr + x_c);

  float d_val = 0.0f;
  uint32_t qh_w = 0u, sc_w = 0u;
  uint32_t qp[4]{0u, 0u, 0u, 0u};
  uint32_t sg[2]{0u, 0u};
  for (int32_t k0 = 0; k0 < D; k0 += 32) {
    if ((k0 & 127) == 0 && row_base) {
      const uint16_t* b16 = reinterpret_cast<const uint16_t*>(row_base + static_cast<size_t>(k0 >> 8) * 110u);
      const int32_t hi = (k0 >> 7) & 1;
      if (hi == 0) d_val = dev_f16_to_f32(b16[0]);
      qh_w = static_cast<uint32_t>(b16[33 + hi * 2]) | (static_cast<uint32_t>(b16[34 + hi * 2]) << 16u);
      sc_w = static_cast<uint32_t>(b16[53 + hi]);
      const int32_t qb = 1 + hi * 16 + half * 2;
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        qp[i] = static_cast<uint32_t>(b16[qb + i * 4]) | (static_cast<uint32_t>(b16[qb + i * 4 + 1]) << 16u);
      }
      const int32_t sb = 37 + hi * 8 + half;
      sg[0] = static_cast<uint32_t>(b16[sb])     | (static_cast<uint32_t>(b16[sb + 2]) << 16u);
      sg[1] = static_cast<uint32_t>(b16[sb + 4]) | (static_cast<uint32_t>(b16[sb + 6]) << 16u);
    }
    *reinterpret_cast<uint4*>(&sX[x_r][x_sc]) = pf_x;

    const int32_t ib = (k0 >> 5) & 7;
    const int32_t ib_h = ib & 3;
    const uint32_t qh_b = (qh_w >> (ib_h * 8u)) & 0xffu;
    const uint32_t sc_b = (sc_w >> ((ib_h >> 1) * 8u)) & 0xffu;
    const uint32_t sg2 = (sg[ib_h >> 1] >> ((ib_h & 1) * 16u)) & 0xffffu;
    uint16_t tmp[16];
    const uint4* u = reinterpret_cast<const uint4*>(tmp);
    dev_decode_iq3s_16_bf16_words(qp[ib_h], sg2 | (qh_b << 16u) | (sc_b << 24u), d_val, ib, half * 2, s_cb3, tmp);
    if (is_up) {
      *reinterpret_cast<uint4*>(&sU[w_r][w_sc0]) = u[0];
      *reinterpret_cast<uint4*>(&sU[w_r][w_sc1]) = u[1];
    } else {
      *reinterpret_cast<uint4*>(&sG[w_r][w_sc0]) = u[0];
      *reinterpret_cast<uint4*>(&sG[w_r][w_sc1]) = u[1];
    }
    __syncthreads();

    if (k0 + 32 < D) {
      pf_x = (x_ptr && (k0 + 32 + x_c + 8 <= D))
                 ? *reinterpret_cast<const uint4*>(x_ptr + k0 + 32 + x_c)
                 : make_uint4(0u, 0u, 0u, 0u);
    }

    if (wm < cnt) {
#if defined(__CUDACC__)
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const auto fa = kps::keel::gpu_compat::ld_ampere_a_swiz32(sX, wm, ks, lane);
        {
          const auto fg0 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sG, wn, ks, lane);
          const auto fg1 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sG, wn + 16, ks, lane);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fg0, acc_g[0]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fg1, acc_g[1]);
        }
        {
          const auto fu0 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sU, wn, ks, lane);
          const auto fu1 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sU, wn + 16, ks, lane);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fu0, acc_u[0]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fu1, acc_u[1]);
        }
      }
#else
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const bf16_vec16_t fa = ld_bf16_frag16_swiz32(sX, wm + row_in_16, ks);
        {
          const bf16_vec16_t fg0 = ld_bf16_frag16_swiz32(sG, wn + row_in_16, ks);
          const bf16_vec16_t fg1 = ld_bf16_frag16_swiz32(sG, wn + 16 + row_in_16, ks);
          acc_g[0] = wmma_bf16_16x16x16(fa, fg0, acc_g[0]);
          acc_g[1] = wmma_bf16_16x16x16(fa, fg1, acc_g[1]);
        }
        {
          const bf16_vec16_t fu0 = ld_bf16_frag16_swiz32(sU, wn + row_in_16, ks);
          const bf16_vec16_t fu1 = ld_bf16_frag16_swiz32(sU, wn + 16 + row_in_16, ks);
          acc_u[0] = wmma_bf16_16x16x16(fa, fu0, acc_u[0]);
          acc_u[1] = wmma_bf16_16x16x16(fa, fu1, acc_u[1]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
#endif
    }
    __syncthreads();
  }

  if (wm < cnt) {
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t tm = wm + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        const int32_t gn = tile_n + wn + in * 16 + kps::keel::gpu_compat::ampere_d_col_off(lane, i);
        if (tm < cnt && gn < logical_inter) {
          mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) * static_cast<size_t>(logical_inter) + gn] =
              dev_f32_to_bf16(situ_f32(acc_g[in][i], acc_u[in][i], beta, linear_beta));
        }
      }
    }
#else
    const int32_t col = lane & 15;
    const int32_t half_off = lane >> 4;
#pragma unroll
    for (int32_t in = 0; in < 2; ++in) {
      const int32_t gn = tile_n + wn + in * 16 + col;
      if (gn < logical_inter) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
          const int32_t tm = wm + i * 2 + half_off;
          if (tm < cnt) {
            mid_out_bf16[static_cast<size_t>(tk.bucket_start + tm) * static_cast<size_t>(logical_inter) + gn] =
                dev_f32_to_bf16(situ_f32(acc_g[in][i], acc_u[in][i], beta, linear_beta));
          }
        }
      }
    }
#endif
  }
}

// 4N-hoist-iq3s. Specialized IQ3_S W2 kernel for cnt > 64 using 256-element hoisted
// block loads across 2 threads per weight row + dev_swiz32 (~164 VGPRs, 19 KB LDS, 0 spill, 2 WGs/CU).
__global__ void __launch_bounds__(256, 2) k_vellum_moe_grouped_w2_wmma128x128_hoist_iq3s(
    const uint8_t* __restrict__ dn_base,
    size_t dn_expert_stride,
    const uint16_t* __restrict__ mid_in_bf16,
    const ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 64) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 64;
  const int32_t wn = (wave & 3) * 32;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;

  __shared__ int32_t s_tok_slot[128];
  __shared__ alignas(16) uint16_t sX[128][32];
  __shared__ alignas(16) uint16_t sW[128][32];
  __shared__ alignas(16) uint32_t s_cb3[512];
  if (tid < cnt) s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  for (int32_t i = tid; i < 512; i += 256) s_cb3[i] = iq3s_cb[i];
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(VellumQuantFormat::IQ3_S, static_cast<size_t>(stored_dn_inter));
  const uint8_t* exp_ptr = dn_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const int32_t w_r = tid >> 1;
  const int32_t half = tid & 1;
  const int32_t gr = tile_n + w_r;
  const uint8_t* row_base = (gr < D) ? (exp_ptr + static_cast<size_t>(gr) * row_bytes) : nullptr;

  f32_vec8_t acc[4][2];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
#pragma unroll
      for (int32_t q = 0; q < 8; ++q) acc[i][j][q] = 0.0f;
    }
  }

  const int32_t x_r0 = tid >> 2;
  const int32_t x_c = (tid & 3) << 3;
  const int32_t x_sc0 = dev_swiz32(x_r0, x_c);
  const int32_t x_sc1 = dev_swiz32(x_r0 + 64, x_c);
  const int32_t w_sc0 = dev_swiz32(w_r, half * 16);
  const int32_t w_sc1 = dev_swiz32(w_r, half * 16 + 8);
  const int32_t row_in_16 = lane & 15;
  const uint16_t* xp0 = (x_r0 < cnt) ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r0) * static_cast<size_t>(logical_inter)) : nullptr;
  const uint16_t* xp1 = (x_r0 + 64 < cnt) ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r0 + 64) * static_cast<size_t>(logical_inter)) : nullptr;
  uint4 pf_x0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 pf_x1 = make_uint4(0u, 0u, 0u, 0u);
  if (0 < logical_inter && (x_c + 8 <= logical_inter)) {
    if (xp0) pf_x0 = *reinterpret_cast<const uint4*>(xp0 + x_c);
    if (xp1) pf_x1 = *reinterpret_cast<const uint4*>(xp1 + x_c);
  }

  for (int32_t kb = 0; kb < logical_inter; kb += 256) {
    float d_val = 0.0f;
    uint32_t qh0 = 0u, qh1 = 0u, sc_all = 0u;
    uint32_t qp[8]{};
    uint32_t sg[4]{};
    if (row_base) {
      const uint16_t* b16 = reinterpret_cast<const uint16_t*>(row_base + static_cast<size_t>(kb >> 8) * 110u);
      d_val = dev_f16_to_f32(b16[0]);
      qh0 = static_cast<uint32_t>(b16[33]) | (static_cast<uint32_t>(b16[34]) << 16u);
      qh1 = static_cast<uint32_t>(b16[35]) | (static_cast<uint32_t>(b16[36]) << 16u);
      sc_all = static_cast<uint32_t>(b16[53]) | (static_cast<uint32_t>(b16[54]) << 16u);
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        qp[i] = static_cast<uint32_t>(b16[1 + half * 2 + i * 4]) |
                (static_cast<uint32_t>(b16[2 + half * 2 + i * 4]) << 16u);
      }
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        sg[i] = static_cast<uint32_t>(b16[37 + half + i * 4]) |
                (static_cast<uint32_t>(b16[39 + half + i * 4]) << 16u);
      }
    }
#pragma unroll 1
    for (int32_t ib = 0; ib < 8 && (kb + ib * 32) < logical_inter; ++ib) {
      *reinterpret_cast<uint4*>(&sX[x_r0][x_sc0]) = pf_x0;
      *reinterpret_cast<uint4*>(&sX[x_r0 + 64][x_sc1]) = pf_x1;
      const uint32_t qh_b = (((ib < 4) ? qh0 : qh1) >> ((ib & 3) * 8u)) & 0xffu;
      const uint32_t sc_b = (sc_all >> ((ib >> 1) * 8u)) & 0xffu;
      const uint32_t sg2 = (sg[ib >> 1] >> ((ib & 1) * 16u)) & 0xffffu;
      uint16_t tmp[16];
      const uint4* u = reinterpret_cast<const uint4*>(tmp);
      dev_decode_iq3s_16_bf16_words<false>(qp[ib], sg2 | (qh_b << 16u) | (sc_b << 24u), d_val, ib, half * 2, s_cb3, tmp);
      *reinterpret_cast<uint4*>(&sW[w_r][w_sc0]) = u[0];
      *reinterpret_cast<uint4*>(&sW[w_r][w_sc1]) = u[1];
      __syncthreads();

      const int32_t next_k0 = kb + (ib + 1) * 32;
      if (next_k0 < logical_inter) {
        const bool k_ok = (next_k0 + x_c + 8 <= logical_inter);
        pf_x0 = (xp0 && k_ok) ? *reinterpret_cast<const uint4*>(xp0 + next_k0 + x_c) : make_uint4(0u, 0u, 0u, 0u);
        pf_x1 = (xp1 && k_ok) ? *reinterpret_cast<const uint4*>(xp1 + next_k0 + x_c) : make_uint4(0u, 0u, 0u, 0u);
      }

#if defined(__CUDACC__)
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const auto fb0 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sW, wn, ks, lane);
        const auto fb1 = kps::keel::gpu_compat::ld_ampere_b_swiz32(sW, wn + 16, ks, lane);
#pragma unroll
        for (int32_t im = 0; im < 4; ++im) {
          if (wm + im * 16 >= cnt) continue;
          const auto fa = kps::keel::gpu_compat::ld_ampere_a_swiz32(sX, wm + im * 16, ks, lane);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb0, acc[im][0]);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa, fb1, acc[im][1]);
        }
      }
#else
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const bf16_vec16_t fb0 = ld_bf16_frag16_swiz32(sW, wn + row_in_16, ks);
        const bf16_vec16_t fb1 = ld_bf16_frag16_swiz32(sW, wn + 16 + row_in_16, ks);
#pragma unroll
        for (int32_t im = 0; im < 4; ++im) {
          if (wm + im * 16 >= cnt) continue;
          const bf16_vec16_t fa = ld_bf16_frag16_swiz32(sX, wm + im * 16 + row_in_16, ks);
          acc[im][0] = wmma_bf16_16x16x16(fa, fb0, acc[im][0]);
          acc[im][1] = wmma_bf16_16x16x16(fa, fb1, acc[im][1]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
#endif
      __syncthreads();
    }
  }

#if defined(__CUDACC__)
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t tm = wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
      if (tm < cnt) {
        const int32_t ds = s_tok_slot[tm];
        const int32_t col_o = kps::keel::gpu_compat::ampere_d_col_off(lane, i);
#pragma unroll
        for (int32_t in = 0; in < 2; ++in) {
          const int32_t gn = tile_n + wn + in * 16 + col_o;
          if (gn < D) {
            slot_out_bf16[static_cast<size_t>(ds) * static_cast<size_t>(D) + gn] = dev_f32_to_bf16(acc[im][in][i]);
          }
        }
      }
    }
  }
#else
  const int32_t col = lane & 15;
  const int32_t half_off = lane >> 4;
#pragma unroll
  for (int32_t im = 0; im < 4; ++im) {
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const int32_t tm = wm + im * 16 + i * 2 + half_off;
      if (tm < cnt) {
        const int32_t ds = s_tok_slot[tm];
#pragma unroll
        for (int32_t in = 0; in < 2; ++in) {
          const int32_t gn = tile_n + wn + in * 16 + col;
          if (gn < D) {
            slot_out_bf16[static_cast<size_t>(ds) * static_cast<size_t>(D) + gn] = dev_f32_to_bf16(acc[im][in][i]);
          }
        }
      }
    }
  }
#endif
}

// 4O-pack64-iq3s. Specialized IQ3_S W2 64x128 packed kernel for 1 <= cnt <= 64
// using 2 threads per weight row + dev_swiz32 (~126 VGPRs, 14.6 KB LDS, 0 spill, 3 WGs/CU).
__global__ void __launch_bounds__(256, 3) k_vellum_moe_grouped_w2_wmma128x128_pack64_iq3s(
    const uint8_t* __restrict__ dn_base,
    size_t dn_expert_stride,
    const uint16_t* __restrict__ mid_in_bf16,
    const ExpertTileTicket* __restrict__ tickets,
    const int32_t* __restrict__ bucket_slot,
    const uint32_t* __restrict__ iq3s_cb,
    uint16_t* __restrict__ slot_out_bf16,
    int32_t D,
    int32_t logical_inter,
    int32_t stored_dn_inter) {
  const ExpertTileTicket tk = tickets[blockIdx.y];
  const int32_t cnt = (tk.count < 128) ? tk.count : 128;
  if (cnt <= 0 || cnt > 64) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wm = (wave >> 2) * 32;
  const int32_t wn = (wave & 3) * 32;
  const int32_t tile_n = static_cast<int32_t>(blockIdx.x) * 128;

  __shared__ alignas(16) uint16_t sX[64][32];
  __shared__ alignas(16) uint16_t sW[128][32];
  __shared__ alignas(16) uint32_t s_cb3[512];
  for (int32_t i = tid; i < 512; i += 256) s_cb3[i] = iq3s_cb[i];
  __syncthreads();

  const size_t row_bytes = quant_row_bytes(VellumQuantFormat::IQ3_S, static_cast<size_t>(stored_dn_inter));
  const uint8_t* exp_ptr = dn_base + static_cast<size_t>(tk.expert_id) * dn_expert_stride;
  const int32_t w_r = tid >> 1;
  const int32_t half = tid & 1;
  const int32_t gr = tile_n + w_r;
  const uint8_t* row_base = (gr < D) ? (exp_ptr + static_cast<size_t>(gr) * row_bytes) : nullptr;

  f32_vec8_t acc[2][2]{};
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
    for (int32_t j = 0; j < 2; ++j) {
#pragma unroll
      for (int32_t q = 0; q < 8; ++q) acc[i][j][q] = 0.0f;
    }
  }

  const int32_t x_r = tid >> 2;
  const int32_t x_c = (tid & 3) << 3;
  const int32_t x_sc = dev_swiz32(x_r, x_c);
  const int32_t w_sc0 = dev_swiz32(w_r, half * 16);
  const int32_t w_sc1 = dev_swiz32(w_r, half * 16 + 8);
  const int32_t row_in_16 = lane & 15;
  const uint16_t* x_ptr = (x_r < cnt) ? (mid_in_bf16 + static_cast<size_t>(tk.bucket_start + x_r) * static_cast<size_t>(logical_inter)) : nullptr;
  uint4 pf_x = make_uint4(0u, 0u, 0u, 0u);
  if (0 < logical_inter && x_ptr && (x_c + 8 <= logical_inter)) pf_x = *reinterpret_cast<const uint4*>(x_ptr + x_c);

  float d_val = 0.0f;
  uint32_t qh_w = 0u, sc_w = 0u;
  uint32_t qp[4]{0u, 0u, 0u, 0u};
  uint32_t sg[2]{0u, 0u};
  for (int32_t k0 = 0; k0 < logical_inter; k0 += 32) {
    if ((k0 & 127) == 0 && row_base) {
      const uint16_t* b16 = reinterpret_cast<const uint16_t*>(row_base + static_cast<size_t>(k0 >> 8) * 110u);
      const int32_t hi = (k0 >> 7) & 1;
      if (hi == 0) d_val = dev_f16_to_f32(b16[0]);
      qh_w = static_cast<uint32_t>(b16[33 + hi * 2]) | (static_cast<uint32_t>(b16[34 + hi * 2]) << 16u);
      sc_w = static_cast<uint32_t>(b16[53 + hi]);
      const int32_t qb = 1 + hi * 16 + half * 2;
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        qp[i] = static_cast<uint32_t>(b16[qb + i * 4]) | (static_cast<uint32_t>(b16[qb + i * 4 + 1]) << 16u);
      }
      const int32_t sb = 37 + hi * 8 + half;
      sg[0] = static_cast<uint32_t>(b16[sb])     | (static_cast<uint32_t>(b16[sb + 2]) << 16u);
      sg[1] = static_cast<uint32_t>(b16[sb + 4]) | (static_cast<uint32_t>(b16[sb + 6]) << 16u);
    }
    *reinterpret_cast<uint4*>(&sX[x_r][x_sc]) = pf_x;

    const int32_t ib = (k0 >> 5) & 7;
    const int32_t ib_h = ib & 3;
    const uint32_t qh_b = (qh_w >> (ib_h * 8u)) & 0xffu;
    const uint32_t sc_b = (sc_w >> ((ib_h >> 1) * 8u)) & 0xffu;
    const uint32_t sg2 = (sg[ib_h >> 1] >> ((ib_h & 1) * 16u)) & 0xffffu;
    uint16_t tmp[16];
    const uint4* u = reinterpret_cast<const uint4*>(tmp);
    dev_decode_iq3s_16_bf16_words<false>(qp[ib_h], sg2 | (qh_b << 16u) | (sc_b << 24u), d_val, ib, half * 2, s_cb3, tmp);
    *reinterpret_cast<uint4*>(&sW[w_r][w_sc0]) = u[0];
    *reinterpret_cast<uint4*>(&sW[w_r][w_sc1]) = u[1];
    __syncthreads();

    if (k0 + 32 < logical_inter) {
      pf_x = (x_ptr && (k0 + 32 + x_c + 8 <= logical_inter))
                 ? *reinterpret_cast<const uint4*>(x_ptr + k0 + 32 + x_c)
                 : make_uint4(0u, 0u, 0u, 0u);
    }

    if (wm < cnt) {
      const bool do_m1 = (wm + 16 < cnt);
#if defined(__CUDACC__)
#pragma unroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const auto fa0 = kps::keel::gpu_compat::ld_ampere_a_swiz32(sX, wm, ks, lane);
        const auto fa1 = do_m1 ? kps::keel::gpu_compat::ld_ampere_a_swiz32(sX, wm + 16, ks, lane)
                               : kps::keel::gpu_compat::AmpereFragA{0u, 0u, 0u, 0u};
#pragma unroll
        for (int32_t in = 0; in < 2; ++in) {
          const auto fb = kps::keel::gpu_compat::ld_ampere_b_swiz32(sW, wn + in * 16, ks, lane);
          kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa0, fb, acc[0][in]);
          if (do_m1) kps::keel::gpu_compat::ampere_mma_16x16x16_acc<true>(fa1, fb, acc[1][in]);
        }
      }
#else
#pragma nounroll
      for (int32_t ks = 0; ks < 32; ks += 16) {
        const bf16_vec16_t fa0 = ld_bf16_frag16_swiz32(sX, wm + row_in_16, ks);
        const bf16_vec16_t fa1 = do_m1 ? ld_bf16_frag16_swiz32(sX, wm + 16 + row_in_16, ks) : bf16_vec16_t{};
#pragma unroll
        for (int32_t in = 0; in < 2; ++in) {
          const bf16_vec16_t fb = ld_bf16_frag16_swiz32(sW, wn + in * 16 + row_in_16, ks);
          acc[0][in] = wmma_bf16_16x16x16(fa0, fb, acc[0][in]);
          if (do_m1) acc[1][in] = wmma_bf16_16x16x16(fa1, fb, acc[1][in]);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
#endif
    }
    __syncthreads();
  }

  int32_t* s_tok_slot = reinterpret_cast<int32_t*>(&sX[0][0]);
  if (tid < cnt) s_tok_slot[tid] = bucket_slot[tk.bucket_start + tid];
  __syncthreads();

  if (wm < cnt) {
#if defined(__CUDACC__)
#pragma unroll
    for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t tm = wm + im * 16 + kps::keel::gpu_compat::ampere_d_row_off(lane, i);
        if (tm < cnt) {
          const int32_t ds = s_tok_slot[tm];
          const int32_t col_o = kps::keel::gpu_compat::ampere_d_col_off(lane, i);
#pragma unroll
          for (int32_t in = 0; in < 2; ++in) {
            const int32_t gn = tile_n + wn + in * 16 + col_o;
            if (gn < D) {
              slot_out_bf16[static_cast<size_t>(ds) * static_cast<size_t>(D) + gn] = dev_f32_to_bf16(acc[im][in][i]);
            }
          }
        }
      }
    }
#else
    const int32_t col = lane & 15;
    const int32_t half_off = lane >> 4;
#pragma unroll
    for (int32_t im = 0; im < 2; ++im) {
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        const int32_t tm = wm + im * 16 + i * 2 + half_off;
        if (tm < cnt) {
          const int32_t ds = s_tok_slot[tm];
#pragma unroll
          for (int32_t in = 0; in < 2; ++in) {
            const int32_t gn = tile_n + wn + in * 16 + col;
            if (gn < D) {
              slot_out_bf16[static_cast<size_t>(ds) * static_cast<size_t>(D) + gn] = dev_f32_to_bf16(acc[im][in][i]);
            }
          }
        }
      }
    }
#endif
  }
}

}  // namespace hip_kernels
#endif  // defined(__HIP_PLATFORM_AMD__)

}  // namespace kps::keel::hip_gemm_moe
