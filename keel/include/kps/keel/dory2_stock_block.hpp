// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — stock Dory 2.0 input-block forward (layers 0..13), one
// token, position 0.
//
// Implements exactly the stock interfaces the input block needs:
//   * GDP layers   — dory2_stock_gdp.hpp (pre-norm + residual)
//   * ReLU^2 MLP   — up -> relu(x)^2 -> down, pre-norm + residual
//   * full attention — q/k/v/o projections, pre-norm + residual.
//
// Position-0 attention is an exact special case, NOT a general
// attention implementation: with a single causal key, softmax is
// exactly 1.0 and each query head returns its KV head's value vector.
// GDP-Hybrid-4B uses no position encoding (paper Table 4), and the
// pinned config carries no RoPE fields, so no rotation exists to
// guess. This header does not claim autoregressive or full-model
// logits; prefill/decode attention is a later, separate interface.
//
// Header-only, host C++20.

#pragma once

#include "kps/keel/dory2_stock_gdp.hpp"

#include <cmath>
#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace kps::keel::dory2 {

[[nodiscard]] inline std::vector<float> rms_norm_pre(std::span<const float> x,
                                                     std::span<const float> weight, float eps) {
  float sq = 0.0f;
  for (float v : x) sq += v * v;
  const float inv = 1.0f / std::sqrt(sq / static_cast<float>(std::max<std::size_t>(x.size(), 1)) + eps);
  std::vector<float> y(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * weight[i];
  return y;
}

// Stock MLP mixer on an already-normed input: down( relu(up(x))^2 ).
[[nodiscard]] inline std::vector<float> stock_mlp_mixer(std::span<const float> xn,
                                                        std::span<const float> up_proj,
                                                        std::span<const float> down_proj) {
  const auto up = gemv_row_major(up_proj, xn, 12288, 3072);
  std::vector<float> act(up.size());
  for (std::size_t i = 0; i < up.size(); ++i) {
    const float r = up[i] > 0.0f ? up[i] : 0.0f;
    act[i] = r * r;  // ReLU-squared (hidden_act "relu2")
  }
  return gemv_row_major(down_proj, act, 3072, 12288);
}

// Stock ReLU^2 MLP layer: y = x + down( relu(up(RMSNorm(x)))^2 ).
[[nodiscard]] inline bool stock_mlp_layer_forward(std::span<const float> x, std::span<const float> up_proj,
                                                  std::span<const float> down_proj,
                                                  std::span<const float> norm_w, std::span<float> out,
                                                  float rms_eps, std::string& err) {
  if (x.size() != 3072 || out.size() != 3072) {
    err = "stock MLP layer expects hidden 3072";
    return false;
  }
  const auto mixer_out = stock_mlp_mixer(rms_norm_pre(x, norm_w, rms_eps), up_proj, down_proj);
  for (std::int32_t i = 0; i < 3072; ++i) out[static_cast<std::size_t>(i)] = x[static_cast<std::size_t>(i)] + mixer_out[static_cast<std::size_t>(i)];
  return true;
}

// ONE-TOKEN ONLY (position 0): stock full-attention mixer at position 0,
// single token, on an already-normed input. 24 query heads x 128, 8 KV
// heads x 128, GQA group of 3: query head h reads KV head h/3. With one
// causal key the softmax is exactly 1, so the attention output is the
// KV head's value vector verbatim. Multi-token code uses
// stock_attention_mixer_multi below.
[[nodiscard]] inline std::vector<float> stock_attention_mixer(std::span<const float> xn,
                                                              std::span<const float> q_proj,
                                                              std::span<const float> k_proj,
                                                              std::span<const float> v_proj,
                                                              std::span<const float> o_proj) {
  constexpr std::int32_t kQHeads = 24;
  constexpr std::int32_t kKvHeads = 8;
  constexpr std::int32_t kHeadDim = 128;
  (void)q_proj;
  (void)k_proj;  // single causal key: softmax weight is exactly 1.0
  const auto v = gemv_row_major(v_proj, xn, kKvHeads * kHeadDim, 3072);
  std::vector<float> attn(kQHeads * kHeadDim);
  for (std::int32_t h = 0; h < kQHeads; ++h) {
    const std::int32_t kv = h / (kQHeads / kKvHeads);
    for (std::int32_t d = 0; d < kHeadDim; ++d)
      attn[static_cast<std::size_t>(h) * kHeadDim + d] =
          v[static_cast<std::size_t>(kv) * kHeadDim + d];
  }
  return gemv_row_major(o_proj, attn, 3072, kQHeads * kHeadDim);
}

// ONE-TOKEN ONLY (position 0): stock full-attention layer.
[[nodiscard]] inline bool stock_attention_layer_forward(std::span<const float> x,
                                                        std::span<const float> q_proj,
                                                        std::span<const float> k_proj,
                                                        std::span<const float> v_proj,
                                                        std::span<const float> o_proj,
                                                        std::span<const float> norm_w, std::span<float> out,
                                                        float rms_eps, std::string& err) {
  if (x.size() != 3072 || out.size() != 3072) {
    err = "stock attention layer expects hidden 3072";
    return false;
  }
  const auto mixer_out = stock_attention_mixer(rms_norm_pre(x, norm_w, rms_eps), q_proj, k_proj, v_proj, o_proj);
  for (std::int32_t i = 0; i < 3072; ++i) out[static_cast<std::size_t>(i)] = x[static_cast<std::size_t>(i)] + mixer_out[static_cast<std::size_t>(i)];
  return true;
}

// Causal KV history for one full-attention layer. Append-only:
// k_hist / v_hist are [num_tokens][num_kv_heads * head_dim]. No
// position encoding exists for this architecture (pinned config has
// no RoPE fields; the reference attention is unpositioned), so the
// history is the only positional state.
struct AttnCache {
  std::vector<float> k_hist;
  std::vector<float> v_hist;
  [[nodiscard]] std::int32_t tokens() const noexcept {
    return static_cast<std::int32_t>(k_hist.size() / (8 * 128));
  }
  void reset() { k_hist.clear(); v_hist.clear(); }
};

// Multi-token full-attention mixer on an already-normed input. Appends
// the current k/v to the cache, then attends causally over the whole
// history with scale 1/sqrt(head_dim). Query head h reads KV head h/3.
[[nodiscard]] inline std::vector<float> stock_attention_mixer_multi(
    std::span<const float> xn, std::span<const float> q_proj, std::span<const float> k_proj,
    std::span<const float> v_proj, std::span<const float> o_proj, AttnCache& cache) {
  constexpr std::int32_t kQHeads = 24;
  constexpr std::int32_t kKvHeads = 8;
  constexpr std::int32_t kHeadDim = 128;
  const auto q = gemv_row_major(q_proj, xn, kQHeads * kHeadDim, 3072);
  const auto k = gemv_row_major(k_proj, xn, kKvHeads * kHeadDim, 3072);
  const auto v = gemv_row_major(v_proj, xn, kKvHeads * kHeadDim, 3072);
  cache.k_hist.insert(cache.k_hist.end(), k.begin(), k.end());
  cache.v_hist.insert(cache.v_hist.end(), v.begin(), v.end());
  const std::int32_t t = cache.tokens();
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  std::vector<float> attn(kQHeads * kHeadDim);
  for (std::int32_t h = 0; h < kQHeads; ++h) {
    const std::int32_t kv = h / (kQHeads / kKvHeads);
    std::vector<float> scores(static_cast<std::size_t>(t));
    float mx = -std::numeric_limits<float>::infinity();
    for (std::int32_t tt = 0; tt < t; ++tt) {
      float dot = 0.0f;
      for (std::int32_t d = 0; d < kHeadDim; ++d)
        dot += q[static_cast<std::size_t>(h) * kHeadDim + d] *
               cache.k_hist[(static_cast<std::size_t>(tt) * kKvHeads + kv) * kHeadDim + d];
      scores[static_cast<std::size_t>(tt)] = dot * scale;
      mx = std::max(mx, scores[static_cast<std::size_t>(tt)]);
    }
    float denom = 0.0f;
    for (std::int32_t tt = 0; tt < t; ++tt) {
      scores[static_cast<std::size_t>(tt)] = std::exp(scores[static_cast<std::size_t>(tt)] - mx);
      denom += scores[static_cast<std::size_t>(tt)];
    }
    for (std::int32_t d = 0; d < kHeadDim; ++d) {
      float acc = 0.0f;
      for (std::int32_t tt = 0; tt < t; ++tt)
        acc += scores[static_cast<std::size_t>(tt)] *
               cache.v_hist[(static_cast<std::size_t>(tt) * kKvHeads + kv) * kHeadDim + d];
      attn[static_cast<std::size_t>(h) * kHeadDim + d] = acc / denom;
    }
  }
  return gemv_row_major(o_proj, attn, 3072, kQHeads * kHeadDim);
}

// Multi-token full-attention layer: y = x + mixer(RMSNorm(x)) with the
// layer's KV cache appended.
[[nodiscard]] inline bool stock_attention_layer_forward_multi(std::span<const float> x,
                                                              std::span<const float> q_proj,
                                                              std::span<const float> k_proj,
                                                              std::span<const float> v_proj,
                                                              std::span<const float> o_proj,
                                                              std::span<const float> norm_w,
                                                              AttnCache& cache, std::span<float> out, float rms_eps,
                                                              std::string& err) {
  if (x.size() != 3072 || out.size() != 3072) {
    err = "stock attention layer expects hidden 3072";
    return false;
  }
  const auto mixer_out =
      stock_attention_mixer_multi(rms_norm_pre(x, norm_w, rms_eps), q_proj, k_proj, v_proj, o_proj, cache);
  for (std::int32_t i = 0; i < 3072; ++i) out[static_cast<std::size_t>(i)] = x[static_cast<std::size_t>(i)] + mixer_out[static_cast<std::size_t>(i)];
  return true;
}

// Loads one named tensor by name (shard file, or a fixture). The
// driver owns no I/O; callers supply the loader.
using StockTensorLoader = std::function<bool(const std::string&, ShardTensor&, std::string&)>;

// Runs stock layers 0..13 on one token. `x` is the embedding row;
// returns the hidden state after layer 13 in `out`. GDP state starts
// zero per layer (single token at position 0). `boundary` (when
// non-null) receives a copy of the hidden state after every layer, in
// order, for oracle comparison. Every tensor is fetched by its exact
// stock name and shape-checked against the shape table; any miss
// fails loudly with the name.
[[nodiscard]] inline bool stock_input_block_forward(std::span<const float> x, const StockTensorLoader& load,
                                                    const std::vector<std::string>& layer_types,
                                                    std::map<std::int32_t, GdpState>* gdp_states,
                                                    std::map<std::int32_t, AttnCache>* attn_caches,
                                                    std::span<float> out,
                                                    std::vector<std::vector<float>>* boundary,
                                                    float rms_eps, std::string& err) {
  if (x.size() != 3072 || out.size() != 3072) {
    err = "stock input block expects hidden 3072";
    return false;
  }
  if (layer_types.size() < 14) {
    err = "stock input block needs the pinned config layer_types";
    return false;
  }
  Config cfg;
  cfg.layer_types = layer_types;
  std::vector<float> cur(x.begin(), x.end());
  for (std::int32_t layer = 0; layer < 14; ++layer) {
    const std::string base = "model.layers." + std::to_string(layer) + ".";
    const auto fetch = [&](const std::string& name, ShardTensor& t) {
      if (!load(name, t, err)) return false;
      const auto exp = expected_shape(name, cfg);
      if (!exp.shape_verified || exp.shape != t.shape) {
        err = "stock tensor shape mismatch: " + name;
        return false;
      }
      return true;
    };
    // Type from the parsed pinned config, never a hardcoded array.
    const std::string type = layer_types[static_cast<std::size_t>(layer)];
    std::vector<float> next(3072);
    if (type == "linear_attention") {
      ShardTensor q, k, v, z, a, b, out_w, conv, a_log, dt, mixer_norm, layer_norm;
      if (!fetch(base + "mixer.q_proj.weight", q) || !fetch(base + "mixer.k_proj.weight", k) ||
          !fetch(base + "mixer.v_proj.weight", v) || !fetch(base + "mixer.z_proj.weight", z) ||
          !fetch(base + "mixer.a_proj.weight", a) || !fetch(base + "mixer.b_proj.weight", b) ||
          !fetch(base + "mixer.out_proj.weight", out_w) ||
          !fetch(base + "mixer.conv1d.weight", conv) || !fetch(base + "mixer.A_log", a_log) ||
          !fetch(base + "mixer.dt_bias", dt) || !fetch(base + "mixer.norm.weight", mixer_norm) ||
          !fetch(base + "norm.weight", layer_norm))
        return false;
      StockGdpLayer gdp;
      gdp.q_proj = q.values;
      gdp.k_proj = k.values;
      gdp.v_proj = v.values;
      gdp.z_proj = z.values;
      gdp.a_proj = a.values;
      gdp.b_proj = b.values;
      gdp.out_proj = out_w.values;
      gdp.conv_w = conv.values;
      gdp.a_log = a_log.values;
      gdp.dt_bias = dt.values;
      gdp.norm_w = mixer_norm.values;
      gdp.layer_norm_w = layer_norm.values;
      GdpState fresh_state = GdpState::zero(kDory2GdpGeometry);
      GdpState& state = gdp_states
                            ? [&]() -> GdpState& {
                                if (gdp_states->find(layer) == gdp_states->end())
                                  (*gdp_states)[layer] = GdpState::zero(kDory2GdpGeometry);
                                return (*gdp_states)[layer];
                              }()
                            : fresh_state;
      if (!stock_gdp_layer_forward(cur, gdp, state, next, rms_eps, err)) return false;
    } else if (type == "mlp") {
      ShardTensor up, down, layer_norm;
      if (!fetch(base + "mixer.up_proj.weight", up) || !fetch(base + "mixer.down_proj.weight", down) ||
          !fetch(base + "norm.weight", layer_norm))
        return false;
      if (!stock_mlp_layer_forward(cur, up.values, down.values, layer_norm.values, next, rms_eps, err))
        return false;
    } else if (type == "full_attention") {
      ShardTensor q, k, v, o, layer_norm;
      if (!fetch(base + "mixer.q_proj.weight", q) || !fetch(base + "mixer.k_proj.weight", k) ||
          !fetch(base + "mixer.v_proj.weight", v) || !fetch(base + "mixer.o_proj.weight", o) ||
          !fetch(base + "norm.weight", layer_norm))
        return false;
      if (attn_caches) {
        AttnCache& cache = (*attn_caches)[layer];
        if (!stock_attention_layer_forward_multi(cur, q.values, k.values, v.values, o.values,
                                                layer_norm.values, cache, next, rms_eps, err))
          return false;
      } else if (!stock_attention_layer_forward(cur, q.values, k.values, v.values, o.values,
                                                layer_norm.values, next, rms_eps, err)) {
        return false;
      }
    } else {
      err = "stock input block: layer " + std::to_string(layer) + " has no stock layer_type";
      return false;
    }
    cur = next;
    if (boundary) boundary->push_back(cur);
  }
  std::copy(cur.begin(), cur.end(), out.begin());
  return true;
}

}  // namespace kps::keel::dory2
