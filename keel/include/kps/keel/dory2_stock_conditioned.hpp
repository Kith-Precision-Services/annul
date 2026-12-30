// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — stock Dory 2.0 loop-conditioned forward, K=1 boundary.
//
// Conditioning semantics are pinned by the two official references
// (vLLM dory2-rebase-20261103 dory2.py L457-486 and llama.cpp
// c7a2009584dce855eb7dece379010e89f1ceb521 src/models/dory2.cpp
// L157-166), used as specification only:
//   * phi(s): 128 cos values then 128 sin values, frequency
//     j = 100^(-j/128), phase = 100 * s * freq.
//   * c = MLP([phi(progress); phi(budget)]): affine 512->256, SiLU,
//     affine 256->256.
//   * Layer: normed = RMSNorm(x) * norm.weight; modulate (scale =
//     1 + gamma_head(c), shift = beta_head(c), adapter correction
//     up(adapter_gate(c) * down(y))); mixer; gate = 1 + gate_head(c);
//     y = x + gate * mixer_out.
//   * Loop 1 entry is unmodulated (x = state + h_in); state update
//     beta = sigmoid(proj(loop_input)) * softplus(base_alpha_raw);
//     exit factor = 1 + exit_gate(c) at loop 1 (prior 1, else 0).
//
// This header proves K=1 only, at position 0, one token. It does not
// claim multi-loop, prefill, or logits behavior.
//
// Header-only, host C++20.

#pragma once

#include "kps/keel/dory2_loop.hpp"
#include "kps/keel/dory2_stock_block.hpp"

#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace kps::keel::dory2 {

// Sinusoidal phi(s) for dim 256: 128 cos then 128 sin.
[[nodiscard]] inline std::vector<float> dory_phi(double s) {
  std::vector<float> out;
  out.reserve(256);
  for (std::int32_t j = 0; j < 128; ++j) {
    const double freq = std::exp(-std::log(100.0) * static_cast<double>(j) / 128.0);
    out.push_back(static_cast<float>(std::cos(100.0 * s * freq)));
  }
  for (std::int32_t j = 0; j < 128; ++j) {
    const double freq = std::exp(-std::log(100.0) * static_cast<double>(j) / 128.0);
    out.push_back(static_cast<float>(std::sin(100.0 * s * freq)));
  }
  return out;
}

// Loop-conditioning vector c for progress tau and budget kappa, from
// the stock loop_conditioner weights (mlp.0 [256,512], mlp.2 [256,256]).
[[nodiscard]] inline std::vector<float> stock_conditioning_vector(
    double progress, double budget, std::span<const float> mlp0_w, std::span<const float> mlp0_b,
    std::span<const float> mlp2_w, std::span<const float> mlp2_b, std::string& err) {
  std::vector<float> input = dory_phi(progress);
  std::vector<float> kappa_phi = dory_phi(budget);
  input.insert(input.end(), kappa_phi.begin(), kappa_phi.end());
  if (input.size() != 512) {
    err = "conditioning input must be 512";
    return {};
  }
  std::vector<float> hidden(256);
  for (std::int32_t o = 0; o < 256; ++o) {
    float acc = mlp0_b[static_cast<std::size_t>(o)];
    for (std::int32_t i = 0; i < 512; ++i) acc += mlp0_w[static_cast<std::size_t>(o) * 512 + i] * input[static_cast<std::size_t>(i)];
    hidden[static_cast<std::size_t>(o)] = acc / (1.0f + std::exp(-acc));  // SiLU
  }
  std::vector<float> c(256);
  for (std::int32_t o = 0; o < 256; ++o) {
    float acc = mlp2_b[static_cast<std::size_t>(o)];
    for (std::int32_t i = 0; i < 256; ++i) acc += mlp2_w[static_cast<std::size_t>(o) * 256 + i] * hidden[static_cast<std::size_t>(i)];
    c[static_cast<std::size_t>(o)] = acc;
  }
  return c;
}

// Loads the loop_conditioning heads of one layer into a LoopLayerModulation.
[[nodiscard]] inline bool load_loop_modulation(const StockTensorLoader& load, std::int32_t layer,
                                               LoopLayerModulation& mod, std::string& err) {
  const std::string base = "model.layers." + std::to_string(layer) + ".loop_conditioning.";
  auto fetch = [&](const std::string& name, ShardTensor& t) {
    if (!load(name, t, err)) return false;
    const auto exp = expected_shape(name, Config{});
    if (!exp.shape_verified || exp.shape != t.shape) {
      err = "loop-conditioning tensor shape mismatch: " + name;
      return false;
    }
    return true;
  };
  ShardTensor gamma_w, gamma_b, beta_w, beta_b, gate_w, gate_b, adapter_w, adapter_b, down, up;
  if (!fetch(base + "gamma_head.weight", gamma_w) || !fetch(base + "gamma_head.bias", gamma_b) ||
      !fetch(base + "beta_head.weight", beta_w) || !fetch(base + "beta_head.bias", beta_b) ||
      !fetch(base + "gate_head.weight", gate_w) || !fetch(base + "gate_head.bias", gate_b) ||
      !fetch(base + "adapter_gate.weight", adapter_w) || !fetch(base + "adapter_gate.bias", adapter_b) ||
      !fetch(base + "down_proj.weight", down) || !fetch(base + "up_proj.weight", up))
    return false;
  mod.gamma_head = LinearHead{gamma_w.values, gamma_b.values};
  mod.beta_head = LinearHead{beta_w.values, beta_b.values};
  mod.gate_head = LinearHead{gate_w.values, gate_b.values};
  mod.adapter_gate = LinearHead{adapter_w.values, adapter_b.values};
  mod.down_proj = down.values;
  mod.up_proj = up.values;
  return true;
}

// One conditioned stock layer (recurrent or output block). `state` is
// the GDP state for GDP layers (zero-initialized by caller).
[[nodiscard]] inline bool stock_conditioned_layer_forward(std::span<const float> x,
                                                          const std::string& type, std::int32_t layer,
                                                          const StockTensorLoader& load,
                                                          const std::vector<float>& c, GdpState& state,
                                                          AttnCache* attn_cache, std::span<float> out,
                                                          float rms_eps, std::string& err) {
  if (x.size() != 3072 || out.size() != 3072) {
    err = "conditioned layer expects hidden 3072";
    return false;
  }
  const std::string base = "model.layers." + std::to_string(layer) + ".";
  auto fetch = [&](const std::string& name, ShardTensor& t) {
    if (!load(name, t, err)) return false;
    Config cfg;
    cfg.layer_types.assign(52, "");
    cfg.layer_types[static_cast<std::size_t>(layer)] = type;
    const auto exp = expected_shape(name, cfg);
    if (!exp.shape_verified || exp.shape != t.shape) {
      err = "conditioned tensor shape mismatch: " + name;
      return false;
    }
    return true;
  };
  ShardTensor layer_norm;
  if (!fetch(base + "norm.weight", layer_norm)) return false;
  LoopLayerModulation mod;
  if (!load_loop_modulation(load, layer, mod, err)) return false;
  const auto normed = rms_norm_pre(x, layer_norm.values, rms_eps);
  // Mixer dispatch on the modulated input. Fetch failures inside the
  // mixer are kept in mixer_err so the first real error (missing or
  // mis-shaped tensor, GDP step failure) survives instead of being
  // replaced by a generic dimension error.
  std::string mixer_err;
  auto fetch_mixer = [&](const std::string& name, ShardTensor& t) {
    if (!load(name, t, mixer_err)) return false;
    Config cfg;
    cfg.layer_types.assign(52, "");
    cfg.layer_types[static_cast<std::size_t>(layer)] = type;
    const auto exp = expected_shape(name, cfg);
    if (!exp.shape_verified || exp.shape != t.shape) {
      mixer_err = "conditioned tensor shape mismatch: " + name;
      return false;
    }
    return true;
  };
  std::vector<float> mixer_out(3072);
  ModulatedLayerResult modulated;
  std::function<std::vector<float>(std::span<const float>)> mixer = [&](std::span<const float> xn) {
    if (type == "linear_attention") {
      ShardTensor q, k, v, z, a, b, out_w, conv, a_log, dt, mixer_norm;
      bool ok = fetch_mixer(base + "mixer.q_proj.weight", q) && fetch_mixer(base + "mixer.k_proj.weight", k) &&
                fetch_mixer(base + "mixer.v_proj.weight", v) && fetch_mixer(base + "mixer.z_proj.weight", z) &&
                fetch_mixer(base + "mixer.a_proj.weight", a) && fetch_mixer(base + "mixer.b_proj.weight", b) &&
                fetch_mixer(base + "mixer.out_proj.weight", out_w) && fetch_mixer(base + "mixer.conv1d.weight", conv) &&
                fetch_mixer(base + "mixer.A_log", a_log) && fetch_mixer(base + "mixer.dt_bias", dt) &&
                fetch_mixer(base + "mixer.norm.weight", mixer_norm);
      if (!ok) return std::vector<float>{};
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
      std::vector<float> mo(3072);
      std::string mix_err;
      if (!stock_gdp_mixer_forward(xn, gdp, state, mo, rms_eps, mix_err)) {
        mixer_err = mix_err;
        return std::vector<float>{};
      }
      return mo;
    }
    if (type == "mlp") {
      ShardTensor up, down;
      if (!fetch_mixer(base + "mixer.up_proj.weight", up) || !fetch_mixer(base + "mixer.down_proj.weight", down))
        return std::vector<float>{};
      return stock_mlp_mixer(xn, up.values, down.values);
    }
    if (type == "full_attention") {
      ShardTensor q, k, v, o;
      if (!fetch_mixer(base + "mixer.q_proj.weight", q) || !fetch_mixer(base + "mixer.k_proj.weight", k) ||
          !fetch_mixer(base + "mixer.v_proj.weight", v) || !fetch_mixer(base + "mixer.o_proj.weight", o))
        return std::vector<float>{};
      if (attn_cache) return stock_attention_mixer_multi(xn, q.values, k.values, v.values, o.values, *attn_cache);
      return stock_attention_mixer(xn, q.values, k.values, v.values, o.values);
    }
    return std::vector<float>{};
  };
  if (!apply_loop_layer_modulation(x, normed, c, mod, mixer, modulated, err)) {
    if (!mixer_err.empty()) err = mixer_err;  // preserve the first fetch/GDP error
    return false;
  }
  std::copy(modulated.output.begin(), modulated.output.end(), out.begin());
  return true;
}

// K=1 recurrent block: loop_input = state + h_in (loop 1 entry is
// unmodulated), layers 14..37 conditioned on (tau=1, kappa=1/4),
// state update with beta from state_update, exit factor 1 + exit_gate(c).
[[nodiscard]] inline bool stock_recurrent_k1(std::span<const float> h_in, const StockTensorLoader& load,
                                             const std::vector<std::string>& layer_types,
                                             std::map<std::int32_t, GdpState>* gdp_states,
                                             std::map<std::int32_t, AttnCache>* attn_caches,
                                             const std::vector<float>& c, std::span<float> out, float rms_eps,
                                             std::string& err) {
  if (layer_types.size() < 38) {
    err = "recurrent block needs the pinned config layer_types";
    return false;
  }
  std::vector<float> state(h_in.begin(), h_in.end());
  std::vector<float> loop_input(3072);
  for (std::int32_t i = 0; i < 3072; ++i) loop_input[static_cast<std::size_t>(i)] = state[static_cast<std::size_t>(i)] + h_in[static_cast<std::size_t>(i)];
  std::vector<float> cur = loop_input;
  for (std::int32_t idx = 0; idx < 24; ++idx) {
    const std::int32_t layer = 14 + idx;
    GdpState fresh_state = GdpState::zero(kDory2GdpGeometry);
    GdpState& gstate = (gdp_states && layer_types[static_cast<std::size_t>(layer)] == "linear_attention")
                           ? [&]() -> GdpState& {
                               if (gdp_states->find(layer) == gdp_states->end())
                                 (*gdp_states)[layer] = GdpState::zero(kDory2GdpGeometry);
                               return (*gdp_states)[layer];
                             }()
                           : fresh_state;
    AttnCache* attn_cache = (attn_caches && layer_types[static_cast<std::size_t>(layer)] == "full_attention") ? &(*attn_caches)[layer] : nullptr;
    std::vector<float> next(3072);
    if (!stock_conditioned_layer_forward(cur, layer_types[static_cast<std::size_t>(layer)], layer, load, c,
                                        gstate, attn_cache, next, rms_eps, err))
      return false;
    cur = next;
  }
  // State update: beta = sigmoid(proj(loop_input)) * softplus(base_alpha_raw).
  ShardTensor proj_w, proj_b, alpha, exit_w, exit_b;
  if (!load("model.state_update.proj.weight", proj_w, err) || !load("model.state_update.proj.bias", proj_b, err) ||
      !load("model.state_update.base_alpha_raw", alpha, err) ||
      !load("model.loop_seam.exit_gate.weight", exit_w, err) || !load("model.loop_seam.exit_gate.bias", exit_b, err))
    return false;
  std::vector<float> new_state(3072);
  for (std::int32_t i = 0; i < 3072; ++i) {
    float logit = proj_b.values[static_cast<std::size_t>(i)];
    for (std::int32_t j = 0; j < 3072; ++j)
      logit += proj_w.values[static_cast<std::size_t>(i) * 3072 + j] * loop_input[static_cast<std::size_t>(j)];
    const float beta = gdp_sigmoid(logit) * gdp_softplus(alpha.values[static_cast<std::size_t>(i)]);
    new_state[static_cast<std::size_t>(i)] = state[static_cast<std::size_t>(i)] + beta * (cur[static_cast<std::size_t>(i)] - state[static_cast<std::size_t>(i)]);
  }
  // Exit: state + (1 + exit_gate(c)) * (new_state - state).
  for (std::int32_t i = 0; i < 3072; ++i) {
    float exit_acc = exit_b.values[static_cast<std::size_t>(i)];
    for (std::int32_t j = 0; j < 256; ++j)
      exit_acc += exit_w.values[static_cast<std::size_t>(i) * 256 + j] * c[static_cast<std::size_t>(j)];
    out[static_cast<std::size_t>(i)] =
        state[static_cast<std::size_t>(i)] + (1.0f + exit_acc) * (new_state[static_cast<std::size_t>(i)] - state[static_cast<std::size_t>(i)]);
  }
  return true;
}

// K=1 output block: layers 38..51 conditioned on (tau=1, kappa=1/4),
// then final norm_f.
[[nodiscard]] inline bool stock_output_k1(std::span<const float> state, const StockTensorLoader& load,
                                          const std::vector<std::string>& layer_types,
                                          std::map<std::int32_t, GdpState>* gdp_states,
                                          std::map<std::int32_t, AttnCache>* attn_caches,
                                          const std::vector<float>& c, std::span<float> out, float rms_eps,
                                          std::string& err) {
  if (layer_types.size() < 52) {
    err = "output block needs the pinned config layer_types";
    return false;
  }
  std::vector<float> cur(state.begin(), state.end());
  for (std::int32_t idx = 0; idx < 14; ++idx) {
    const std::int32_t layer = 38 + idx;
    GdpState fresh_state = GdpState::zero(kDory2GdpGeometry);
    GdpState& gstate = (gdp_states && layer_types[static_cast<std::size_t>(layer)] == "linear_attention")
                           ? [&]() -> GdpState& {
                               if (gdp_states->find(layer) == gdp_states->end())
                                 (*gdp_states)[layer] = GdpState::zero(kDory2GdpGeometry);
                               return (*gdp_states)[layer];
                             }()
                           : fresh_state;
    AttnCache* attn_cache = (attn_caches && layer_types[static_cast<std::size_t>(layer)] == "full_attention") ? &(*attn_caches)[layer] : nullptr;
    std::vector<float> next(3072);
    if (!stock_conditioned_layer_forward(cur, layer_types[static_cast<std::size_t>(layer)], layer, load, c,
                                        gstate, attn_cache, next, rms_eps, err))
      return false;
    cur = next;
  }
  ShardTensor norm_f;
  if (!load("model.norm_f.weight", norm_f, err)) return false;
  const auto final_norm = rms_norm_pre(cur, norm_f.values, rms_eps);
  std::copy(final_norm.begin(), final_norm.end(), out.begin());
  return true;
}

}  // namespace kps::keel::dory2
