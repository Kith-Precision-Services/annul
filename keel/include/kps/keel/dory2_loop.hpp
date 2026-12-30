// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Dory 2.0 Elastic Latent Recurrence (ELR) loop controller.
//
// Implements the loop mechanics of "One Model to Loop Them All" (arXiv
// 2610.12582, Sec. 3.1 and 3.3) in host float32, with the three blocks
// owned separately:
//   * input block    — called ONCE, produces the saved h_in;
//   * recurrent block — the SHARED block, called exactly k times;
//   * output block   — called ONCE after the final loop.
// h_in is saved once and re-injected every loop (s_tilde = s_{i-1} +
// h_in); it is never recomputed. This controller proves loop mechanics,
// adaptive-delta interpolation, entry/exit conditioning and budget
// dependence. It does NOT produce stock logits: the recurrent/output
// block functions are injected (stubs in tests, real native blocks when
// the stock forward lands), and the conditioning heads / state-update
// parameters are injected explicitly. Conditioning depends on the
// intended final budget k (tau = i/k, kappa = k/K), so a prefix of a
// budget-4 run is NOT a stock budget-1 run — the controller makes that
// structural, and the tests assert it.
//
// Pending upstream conventions (flagged, never guessed): the sinusoidal
// phi embedding formula, the loop_conditioner MLP activation, and the
// head semantics of adapter_gate / gate_head / input_mix. Callers supply
// phi and the activation explicitly; head parameters are named by their
// Eq. 4 role.
//
// Header-only, host C++20. No GPU, no PyTorch.

#pragma once

#include "kps/keel/dory2_arch.hpp"
#include "kps/keel/dory2_gdp.hpp"

#include <cmath>
#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace kps::keel::dory2 {

// Valid loop budgets for the stock checkpoint: 1..4. Anything else is a
// caller bug, not a degraded mode.
[[nodiscard]] inline bool valid_loop_budget(std::int32_t k, std::int32_t max_k = 4) noexcept {
  return k >= 1 && k <= max_k;
}

// One linear head: y = W * x + b, W row-major [out][in].
struct LinearHead {
  std::vector<float> weight;  // [out][in]
  std::vector<float> bias;    // [out]
  [[nodiscard]] std::int32_t out_dim() const noexcept {
    return static_cast<std::int32_t>(bias.size());
  }
  [[nodiscard]] std::int32_t in_dim() const noexcept {
    return bias.empty() || weight.empty()
               ? 0
               : static_cast<std::int32_t>(weight.size() / bias.size());
  }
  [[nodiscard]] bool ok() const noexcept {
    return !bias.empty() && weight.size() == bias.size() * static_cast<std::size_t>(in_dim()) &&
           in_dim() > 0;
  }
};

[[nodiscard]] inline std::vector<float> apply_linear(const LinearHead& head,
                                                     std::span<const float> x,
                                                     std::string& err) {
  if (!head.ok() || x.size() != static_cast<std::size_t>(head.in_dim())) {
    err = "linear head shape mismatch";
    return {};
  }
  std::vector<float> y(static_cast<std::size_t>(head.out_dim()));
  for (std::int32_t o = 0; o < head.out_dim(); ++o) {
    float acc = head.bias[static_cast<std::size_t>(o)];
    for (std::int32_t i = 0; i < head.in_dim(); ++i)
      acc += head.weight[static_cast<std::size_t>(o) * head.in_dim() + i] * x[static_cast<std::size_t>(i)];
    y[static_cast<std::size_t>(o)] = acc;
  }
  return y;
}

// Per-token RMSNorm with a weight. Used by the entry modulation.
[[nodiscard]] inline std::vector<float> rms_norm_weighted(std::span<const float> x,
                                                          std::span<const float> weight,
                                                          float eps) {
  float sq = 0.0f;
  for (float v : x) sq += v * v;
  const float inv = 1.0f / std::sqrt(sq / static_cast<float>(std::max<std::size_t>(x.size(), 1)) + eps);
  std::vector<float> y(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * weight[i];
  return y;
}

// Loop-conditioning MLP: c_i = MLP([phi(tau_i); phi(kappa)]).
// phi and the hidden activation are supplied by the caller because the
// pinned artifacts do not state their conventions.
enum class LoopConditionerActivation : std::uint8_t { Gelu = 0, Relu = 1, Tanh = 2 };
struct LoopConditioner {
  LinearHead first;   // [cond_dim][2 * phi_dim]
  LinearHead second;  // [cond_dim][cond_dim]
  LoopConditionerActivation activation = LoopConditionerActivation::Gelu;
  std::function<std::vector<float>(double)> phi;  // sinusoidal embedding (caller-supplied)
};
[[nodiscard]] inline float loop_conditioner_activation(LoopConditionerActivation act, float x) noexcept {
  switch (act) {
    case LoopConditionerActivation::Relu: return x > 0.0f ? x : 0.0f;
    case LoopConditionerActivation::Tanh: return std::tanh(x);
    case LoopConditionerActivation::Gelu:
      return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f));
  }
  return x;
}

// Conditioning vector for loop i of budget k (1-based i).
// tau = i/k (progress), kappa = k/K (budget fraction), K = max loops.
[[nodiscard]] inline std::vector<float> loop_conditioning_vector(
    std::int32_t i, std::int32_t k, std::int32_t max_k, const LoopConditioner& cond,
    std::string& err) {
  if (!valid_loop_budget(k, max_k) || i < 1 || i > k) {
    err = "loop_conditioning_vector: i/k out of range";
    return {};
  }
  if (!cond.phi) {
    err = "loop_conditioning_vector: phi not supplied (convention pending)";
    return {};
  }
  std::vector<float> input = cond.phi(static_cast<double>(i) / static_cast<double>(k));
  std::vector<float> kappa_phi = cond.phi(static_cast<double>(k) / static_cast<double>(max_k));
  input.insert(input.end(), kappa_phi.begin(), kappa_phi.end());
  std::vector<float> hidden = apply_linear(cond.first, input, err);
  if (hidden.empty()) return {};
  for (float& v : hidden) v = loop_conditioner_activation(cond.activation, v);
  return apply_linear(cond.second, hidden, err);
}

// Output-block conditioning is fixed: (tau, kappa) = (1, k/K).
[[nodiscard]] inline std::vector<float> output_conditioning_vector(std::int32_t k, std::int32_t max_k,
                                                                    const LoopConditioner& cond,
                                                                    std::string& err) {
  // tau = k/k = 1, kappa = k/K: exactly the paper's output-block point.
  return loop_conditioning_vector(k, k, max_k, cond, err);
}

// Per-layer loop conditioning, reference semantics (vLLM dory2-rebase
// Dory2LoopConditioning / Dory2DecoderLayer): the layer's own RMSNorm
// applies first; modulation then scales/shifts the normed input and
// adds a low-rank correction; the mixer output is rescaled by the
// gate before the residual add. Heads are per-layer, shared across
// loops. Zero heads => exact identity (the graft invariant).
struct LoopLayerModulation {
  LinearHead gamma_head;    // [d][cond]  scale = 1 + gamma_head(c)
  LinearHead beta_head;     // [d][cond]  shift
  LinearHead gate_head;     // [d][cond]  gate = 1 + gate_head(c)
  LinearHead adapter_gate;  // [rank][cond] gate on the adapter vector
  std::vector<float> down_proj;  // [rank][d]
  std::vector<float> up_proj;    // [d][rank]
};

struct ModulatedLayerResult {
  std::vector<float> x_hat;  // modulated input to the mixer
  std::vector<float> output; // x + gate(c) * f(x_hat)
};

// Applies reference modulation around a mixer f. `x` is the residual
// input, `normed` is RMSNorm(x) * norm.weight (already computed).
// Zero heads => x_hat = normed, output = x + f(normed) — the graft
// invariant.
[[nodiscard]] inline bool apply_loop_layer_modulation(
    std::span<const float> x, std::span<const float> normed, const std::vector<float>& c,
    const LoopLayerModulation& mod,
    const std::function<std::vector<float>(std::span<const float>)>& f, ModulatedLayerResult& out,
    std::string& err) {
  const std::int32_t d = static_cast<std::int32_t>(x.size());
  if (static_cast<std::int32_t>(normed.size()) != d || !mod.gamma_head.ok() || !mod.beta_head.ok() ||
      !mod.gate_head.ok() || !mod.adapter_gate.ok() || mod.gamma_head.out_dim() != d ||
      mod.beta_head.out_dim() != d || mod.gate_head.out_dim() != d) {
    err = "loop layer modulation head shape mismatch";
    return false;
  }
  const std::int32_t rank = mod.adapter_gate.out_dim();
  if (static_cast<std::int32_t>(mod.down_proj.size()) != rank * d ||
      static_cast<std::int32_t>(mod.up_proj.size()) != d * rank) {
    err = "loop layer adapter shape mismatch";
    return false;
  }
  std::vector<float> gamma = apply_linear(mod.gamma_head, c, err);
  std::vector<float> beta = apply_linear(mod.beta_head, c, err);
  std::vector<float> gate_head = apply_linear(mod.gate_head, c, err);
  std::vector<float> adapter_gate = apply_linear(mod.adapter_gate, c, err);
  if (gamma.empty() || beta.empty() || gate_head.empty() || adapter_gate.empty()) return false;
  out.x_hat.resize(static_cast<std::size_t>(d));
  for (std::int32_t i = 0; i < d; ++i)
    out.x_hat[static_cast<std::size_t>(i)] =
        (1.0f + gamma[static_cast<std::size_t>(i)]) * normed[static_cast<std::size_t>(i)] +
        beta[static_cast<std::size_t>(i)];
  // Adapter correction: up( adapter_gate(c) * down(x_hat) ).
  std::vector<float> adapter(static_cast<std::size_t>(rank));
  for (std::int32_t r = 0; r < rank; ++r) {
    float acc = 0.0f;
    for (std::int32_t i = 0; i < d; ++i)
      acc += mod.down_proj[static_cast<std::size_t>(r) * d + i] * out.x_hat[static_cast<std::size_t>(i)];
    adapter[static_cast<std::size_t>(r)] = adapter_gate[static_cast<std::size_t>(r)] * acc;
  }
  for (std::int32_t i = 0; i < d; ++i) {
    float corr = 0.0f;
    for (std::int32_t r = 0; r < rank; ++r)
      corr += mod.up_proj[static_cast<std::size_t>(i) * rank + r] * adapter[static_cast<std::size_t>(r)];
    out.x_hat[static_cast<std::size_t>(i)] += corr;
  }
  std::vector<float> f_out = f(out.x_hat);
  if (static_cast<std::int32_t>(f_out.size()) != d) {
    err = "loop layer mixer returned wrong dimension";
    return false;
  }
  out.output.resize(static_cast<std::size_t>(d));
  for (std::int32_t i = 0; i < d; ++i)
    out.output[static_cast<std::size_t>(i)] =
        x[static_cast<std::size_t>(i)] + (1.0f + gate_head[static_cast<std::size_t>(i)]) * f_out[static_cast<std::size_t>(i)];
  return true;
}

// Global loop seam: entry modulation (i >= 2) and exit gating.
struct LoopSeam {
  LinearHead entry_beta;   // [d][cond]  entry lambda_e
  LinearHead entry_gamma;  // [d][cond]  entry mu_e
  std::vector<float> entry_norm;  // [d] RMSNorm weight for entry
  LinearHead input_mix;    // [d][cond]  eta(c) re-injection scale
  LinearHead exit_gate;    // [d][cond]  g_exit(c)
};

// State update (model.state_update.*): beta_i = sigmoid(W * s_tilde +
// b) * softplus(gamma), gamma = base_alpha_raw (per-channel constant).
struct StateUpdate {
  LinearHead proj;              // [d][d] W_beta + b_beta
  std::vector<float> base_alpha_raw;  // [d] gamma
};

// Entry modulation (paper Sec. 3.3):
//   i == 1: z = s_tilde  (which is 2*h_in when s0 = h_in)
//   i >= 2: z = (1 + lambda_e(c)) * RMSNorm(s_tilde) + mu_e(c)
//             + eta(c) * h_in
[[nodiscard]] inline std::vector<float> loop_entry(std::int32_t i, std::span<const float> s_tilde,
                                                   std::span<const float> h_in, const std::vector<float>& c,
                                                   const LoopSeam& seam, float rms_eps, std::string& err) {
  if (i == 1) return std::vector<float>(s_tilde.begin(), s_tilde.end());
  std::vector<float> lam = apply_linear(seam.entry_beta, c, err);
  std::vector<float> mu = apply_linear(seam.entry_gamma, c, err);
  std::vector<float> eta = apply_linear(seam.input_mix, c, err);
  if (lam.empty() || mu.empty() || eta.empty()) return {};
  std::vector<float> normed = rms_norm_weighted(s_tilde, seam.entry_norm, rms_eps);
  std::vector<float> z(s_tilde.size());
  for (std::size_t i2 = 0; i2 < z.size(); ++i2)
    z[i2] = (1.0f + lam[i2]) * normed[i2] + mu[i2] + eta[i2] * h_in[i2];
  return z;
}

// Adaptive-delta update with exit gate (paper Sec. 3.3):
//   factor = (pi_i + g_exit(c_i)) * beta_i,  pi_1 = 1, pi_{i>1} = 0
//   s_i = s_{i-1} + factor * (r_i - s_{i-1})
// The gate beta_i uses the UNMODULATED s_tilde, not z_i.
[[nodiscard]] inline std::vector<float> loop_state_update(std::int32_t i, std::span<const float> s_prev,
                                                          std::span<const float> r,
                                                          std::span<const float> s_tilde,
                                                          const std::vector<float>& c, const StateUpdate& upd,
                                                          const LoopSeam& seam, std::string& err) {
  std::vector<float> beta_pre = apply_linear(upd.proj, s_tilde, err);
  if (beta_pre.empty() || beta_pre.size() != upd.base_alpha_raw.size()) return {};
  std::vector<float> exit = apply_linear(seam.exit_gate, c, err);
  if (exit.empty()) return {};
  std::vector<float> s(s_prev.size());
  const float pi = (i == 1) ? 1.0f : 0.0f;
  for (std::size_t j = 0; j < s.size(); ++j) {
    const float beta = gdp_sigmoid(beta_pre[j]) * gdp_softplus(upd.base_alpha_raw[j]);
    s[j] = s_prev[j] + (pi + exit[j]) * beta * (r[j] - s_prev[j]);
  }
  return s;
}

// Block function types. The recurrent block receives the entry-modulated
// z_i and the loop conditioning c_i; per-layer Eq. 4 modulation lives
// inside the real block implementation when it lands.
using InputBlockFn = std::function<std::vector<float>(std::span<const float>)>;
using RecurrentBlockFn = std::function<std::vector<float>(std::span<const float>, const std::vector<float>&)>;
using OutputBlockFn = std::function<std::vector<float>(std::span<const float>, const std::vector<float>&)>;

struct LoopRunResult {
  std::vector<float> h_in;             // saved input state, computed once
  std::vector<float> final_state;      // s_k
  std::vector<float> output;           // output block result
  std::vector<std::vector<float>> loop_states;     // s_1 .. s_k
  std::vector<std::vector<float>> conditioning;    // c_1 .. c_k
};

// Runs the full ELR loop for one token embedding. Ownership: the input
// block is called once; the shared recurrent block exactly k times; the
// output block once, with (tau, kappa) = (1, k/K) conditioning.
// Returns false with a reason on any contract violation.
[[nodiscard]] inline bool run_elr_loops(std::span<const float> embedding, std::int32_t k, std::int32_t max_k,
                                        const InputBlockFn& input_block, const RecurrentBlockFn& recurrent_block,
                                        const OutputBlockFn& output_block, const LoopConditioner& cond,
                                        const LoopSeam& seam, const StateUpdate& upd, float rms_eps,
                                        LoopRunResult& out, std::string& err) {
  if (!valid_loop_budget(k, max_k)) {
    err = "run_elr_loops: budget k out of range 1..K";
    return false;
  }
  if (!input_block || !recurrent_block || !output_block) {
    err = "run_elr_loops: missing block function";
    return false;
  }
  out = LoopRunResult{};
  out.h_in = input_block(embedding);
  if (out.h_in.empty()) {
    err = "run_elr_loops: input block returned empty h_in";
    return false;
  }
  std::vector<float> s_prev = out.h_in;  // s_0 = h_in
  for (std::int32_t i = 1; i <= k; ++i) {
    std::vector<float> c = loop_conditioning_vector(i, k, max_k, cond, err);
    if (c.empty()) return false;
    out.conditioning.push_back(c);
    std::vector<float> s_tilde(s_prev.size());
    for (std::size_t j = 0; j < s_tilde.size(); ++j) s_tilde[j] = s_prev[j] + out.h_in[j];
    std::vector<float> z = loop_entry(i, s_tilde, out.h_in, c, seam, rms_eps, err);
    if (z.empty()) return false;
    std::vector<float> r = recurrent_block(z, c);
    if (r.size() != s_prev.size()) {
      err = "run_elr_loops: recurrent block returned wrong dimension";
      return false;
    }
    std::vector<float> s = loop_state_update(i, s_prev, r, s_tilde, c, upd, seam, err);
    if (s.empty()) return false;
    out.loop_states.push_back(s);
    s_prev = s;
  }
  out.final_state = s_prev;
  std::vector<float> c_out = output_conditioning_vector(k, max_k, cond, err);
  if (c_out.empty()) return false;
  out.output = output_block(out.final_state, c_out);
  if (out.output.empty()) {
    err = "run_elr_loops: output block returned empty result";
    return false;
  }
  return true;
}

}  // namespace kps::keel::dory2
