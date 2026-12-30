// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — stock Dory 2.0 GDP layer forward (single token).
//
// Pre-norm layer: y = x + out_proj( GDP( RMSNorm(x) * norm.weight ) ).
// Projections are row-major [out][in] GEMVs over the BF16-decoded
// weights. The GDP recurrence itself is dory2_gdp.hpp; this header
// only wires stock weights into it. Norm placement is the family
// pre-LN convention and is flagged for full-forward verification.
//
// Header-only, host C++20.

#pragma once

#include "kps/keel/dory2_gdp.hpp"
#include "kps/keel/dory2_shard.hpp"

#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace kps::keel::dory2 {

[[nodiscard]] inline std::vector<float> gemv_row_major(std::span<const float> w, std::span<const float> x,
                                                       std::int32_t out_dim, std::int32_t in_dim) {
  std::vector<float> y(static_cast<std::size_t>(out_dim));
  for (std::int32_t o = 0; o < out_dim; ++o) {
    float acc = 0.0f;
    const float* row = w.data() + static_cast<std::size_t>(o) * in_dim;
    for (std::int32_t i = 0; i < in_dim; ++i) acc += row[i] * x[static_cast<std::size_t>(i)];
    y[static_cast<std::size_t>(o)] = acc;
  }
  return y;
}

struct StockGdpLayer {
  std::span<const float> q_proj;      // [8*64, d]
  std::span<const float> k_proj;      // [3*8*64, d]
  std::span<const float> v_proj;      // [3*96*32, d]
  std::span<const float> z_proj;      // [96*32, d]
  std::span<const float> a_proj;      // [96, d]  decay raw
  std::span<const float> b_proj;      // [3*96, d] beta raw, update-major
  std::span<const float> out_proj;    // [d, 96*32]
  std::span<const float> conv_w;      // [11264, 4] (shape [11264,1,4], flattened)
  std::span<const float> a_log;       // [96]
  std::span<const float> dt_bias;     // [96]
  std::span<const float> norm_w;      // [96*32] gated norm
  std::span<const float> layer_norm_w;  // [d] pre-norm
};

// GDP mixer on an already-normed input: projections -> GDP state step
// -> out_proj. Mutates the layer's GDP state.
[[nodiscard]] inline bool stock_gdp_mixer_forward(std::span<const float> xn, const StockGdpLayer& layer,
                                                  GdpState& state, std::span<float> out, float rms_eps,
                                                  std::string& err) {
  const GdpGeometry g = kDory2GdpGeometry;
  if (xn.size() != 3072 || out.size() != 3072) {
    err = "stock GDP mixer expects hidden 3072";
    return false;
  }
  const auto q = gemv_row_major(layer.q_proj, xn, g.q_dim(), 3072);
  const auto k = gemv_row_major(layer.k_proj, xn, g.k_dim(), 3072);
  const auto v = gemv_row_major(layer.v_proj, xn, g.v_dim(), 3072);
  const auto z = gemv_row_major(layer.z_proj, xn, g.num_value_heads * g.value_dim, 3072);
  const auto decay = gemv_row_major(layer.a_proj, xn, g.num_value_heads, 3072);
  const auto beta = gemv_row_major(layer.b_proj, xn, g.num_householder * g.num_value_heads, 3072);
  GdpStepInput in;
  in.q = q;
  in.k = k;
  in.v = v;
  in.decay = decay;
  in.beta = beta;
  in.gate = z;
  in.conv_w = layer.conv_w;
  in.a_log = layer.a_log;
  in.dt_bias = layer.dt_bias;
  in.norm_w = layer.norm_w;
  in.rms_eps = rms_eps;
  std::vector<float> gdp_out(static_cast<std::size_t>(g.num_value_heads) * g.value_dim);
  if (!gdp_step_single_token(g, state, in, gdp_out, err)) return false;
  const auto projected = gemv_row_major(layer.out_proj, gdp_out, 3072, g.num_value_heads * g.value_dim);
  std::copy(projected.begin(), projected.end(), out.begin());
  return true;
}

// Stock GDP layer: y = x + mixer( RMSNorm(x) * layer_norm_w ).
[[nodiscard]] inline bool stock_gdp_layer_forward(std::span<const float> x, const StockGdpLayer& layer,
                                                  GdpState& state, std::span<float> out, float rms_eps,
                                                  std::string& err) {
  if (x.size() != 3072 || out.size() != 3072) {
    err = "stock GDP layer expects hidden 3072";
    return false;
  }
  float sq = 0.0f;
  for (float v : x) sq += v * v;
  const float inv = 1.0f / std::sqrt(sq / 3072.0f + rms_eps);
  std::vector<float> xn(3072);
  for (std::int32_t i = 0; i < 3072; ++i)
    xn[static_cast<std::size_t>(i)] = x[static_cast<std::size_t>(i)] * inv * layer.layer_norm_w[static_cast<std::size_t>(i)];
  std::vector<float> mixer_out(3072);
  if (!stock_gdp_mixer_forward(xn, layer, state, mixer_out, rms_eps, err)) return false;
  for (std::int32_t i = 0; i < 3072; ++i) out[static_cast<std::size_t>(i)] = x[static_cast<std::size_t>(i)] + mixer_out[static_cast<std::size_t>(i)];
  return true;
}

}  // namespace kps::keel::dory2
