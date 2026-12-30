// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — native Dory 2.0 GDP (Gated DeltaProduct) state step.
//
// Host-side, float32, single-token reference implementation of the GDP
// recurrence for the Dory 2.0 geometry: 8 key heads x 64, 96 value heads
// x 32, 3 Householder updates, causal conv4. This is NOT the NemoChonk
// kernel (keel/include/kps/keel/nemochonk_aql_kernels.hpp): that tuned
// kernel assumes 24 qk heads x 128 with value dim 64 and one value head
// per qk head. Dory groups 12 value heads per key head and keeps ONE
// state S[vh] PER VALUE HEAD; the group's key vector k is shared across
// the 12 value heads in the group. Reusing the NemoChonk kernel by name
// would silently change the math.
//
// Settled from the pinned shard headers (2026-12-27, read-only):
//   q_proj [512,3072], k_proj [1536,3072], v_proj [9216,3072],
//   z_proj [3072,3072], a_proj [96,3072], b_proj [288,3072],
//   out_proj [3072,3072], conv1d [11264,1,4], A_log [96], dt_bias [96],
//   norm.weight [3072] — all BF16. So decay/beta are PER VALUE HEAD.
//
// Conventions carried from the GDP family (audit:
// k_nc_gdp_conv_delta3_norm_gate), each still flagged for stock
// full-forward verification:
//   * conv1d: causal, taps oldest-first; conv state holds the last
//     kernel-1 raw inputs per channel, oldest first; output SiLU'd.
//   * L2-norm: q scaled by 1/sqrt(key_dim), k unscaled, eps in rsqrt.
//   * decay: exp(-exp(A_log[vh]) * softplus(decay_raw[vh] + dt_bias[vh]))
//     per value head.
//   * gated RMSNorm per key-head group: y = o * silu(z), then RMSNorm(y)
//     scaled by mixer.norm.weight.
//
// State ownership is explicit: GdpState is passed in and out by the
// caller. The loop controller (dory2_loop.hpp) decides when GDP state
// is saved/restored across loops; this core never hides a copy.
//
// Header-only, host C++20. No GPU, no PyTorch.

#pragma once

#include "kps/keel/dory2_arch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

namespace kps::keel::dory2 {

struct GdpGeometry {
  std::int32_t num_key_heads = 8;
  std::int32_t key_dim = 64;
  std::int32_t num_value_heads = 96;
  std::int32_t value_dim = 32;
  std::int32_t num_householder = 3;
  std::int32_t conv_kernel = 4;
  [[nodiscard]] int32_t group_size() const noexcept {
    return num_value_heads / num_key_heads;
  }
  [[nodiscard]] int32_t q_dim() const noexcept { return num_key_heads * key_dim; }
  [[nodiscard]] int32_t k_dim() const noexcept {
    return num_householder * num_key_heads * key_dim;
  }
  [[nodiscard]] int32_t v_dim() const noexcept {
    return num_householder * num_value_heads * value_dim;
  }
  [[nodiscard]] int32_t conv_channels() const noexcept { return q_dim() + k_dim() + v_dim(); }
  // One S matrix per VALUE head: [num_value_heads][key_dim][value_dim].
  [[nodiscard]] std::size_t state_floats() const noexcept {
    return static_cast<std::size_t>(num_value_heads) * key_dim * value_dim;
  }
};

inline constexpr GdpGeometry kDory2GdpGeometry{};

[[nodiscard]] inline GdpGeometry gdp_geometry_from_config(const Config& c) noexcept {
  GdpGeometry g;
  g.num_key_heads = c.linear_num_key_heads;
  g.key_dim = c.linear_key_head_dim;
  g.num_value_heads = c.linear_num_value_heads;
  g.value_dim = c.linear_value_head_dim;
  g.num_householder = c.linear_num_householder;
  g.conv_kernel = c.linear_conv_kernel_dim;
  return g;
}

// Recurrent state for one GDP layer: the per-value-head S matrices plus
// conv history. S layout: [num_value_heads][key_dim][value_dim].
// conv layout: [(conv_kernel-1)][conv_channels], oldest tap first.
struct GdpState {
  std::vector<float> s;
  std::vector<float> conv;
  [[nodiscard]] static GdpState zero(const GdpGeometry& g) {
    GdpState st;
    st.s.assign(g.state_floats(), 0.0f);
    st.conv.assign(static_cast<std::size_t>(std::max<std::int32_t>(g.conv_kernel - 1, 0)) *
                       static_cast<std::size_t>(g.conv_channels()),
                   0.0f);
    return st;
  }
  [[nodiscard]] bool shape_ok(const GdpGeometry& g) const noexcept {
    const std::size_t expect_conv = static_cast<std::size_t>(std::max<std::int32_t>(g.conv_kernel - 1, 0)) *
                                    static_cast<std::size_t>(g.conv_channels());
    return s.size() == g.state_floats() && conv.size() == expect_conv;
  }
};

struct GdpStepInput {
  std::span<const float> q;        // [num_key_heads * key_dim]
  std::span<const float> k;        // [num_householder][num_key_heads * key_dim]
  std::span<const float> v;        // [num_householder][num_value_heads * value_dim]
  std::span<const float> decay;    // [num_value_heads] raw (pre-softplus)
  std::span<const float> beta;     // [num_householder][num_value_heads]
  std::span<const float> gate;     // [num_value_heads * value_dim] z
  std::span<const float> conv_w;   // [conv_channels][conv_kernel], tap 0 = oldest
  std::span<const float> a_log;    // [num_value_heads]
  std::span<const float> dt_bias;  // [num_value_heads]
  std::span<const float> norm_w;   // [num_value_heads * value_dim]
  float rms_eps = 1e-5f;
};

[[nodiscard]] inline float gdp_softplus(float x) noexcept {
  return x > 20.0f ? x : std::log1pf(std::exp(x));
}
[[nodiscard]] inline float gdp_sigmoid(float x) noexcept {
  return 1.0f / (1.0f + std::exp(-x));
}
[[nodiscard]] inline float gdp_silu(float x) noexcept {
  return x / (1.0f + std::exp(-x));
}

[[nodiscard]] inline bool gdp_validate_input(const GdpGeometry& g, const GdpStepInput& in,
                                             std::string& err) {
  const auto expect = [&](std::size_t got, std::size_t want, const char* what) {
    if (got != want) {
      err = std::string("GDP input ") + what + " has size " + std::to_string(got) + ", expected " +
            std::to_string(want);
      return false;
    }
    return true;
  };
  if (g.num_value_heads % g.num_key_heads != 0) {
    err = "GDP geometry: value heads not divisible by key heads";
    return false;
  }
  if (!expect(in.q.size(), static_cast<std::size_t>(g.q_dim()), "q")) return false;
  if (!expect(in.k.size(), static_cast<std::size_t>(g.k_dim()), "k")) return false;
  if (!expect(in.v.size(), static_cast<std::size_t>(g.v_dim()), "v")) return false;
  if (!expect(in.decay.size(), static_cast<std::size_t>(g.num_value_heads), "decay")) return false;
  if (!expect(in.beta.size(),
              static_cast<std::size_t>(g.num_householder) * g.num_value_heads, "beta"))
    return false;
  if (!expect(in.gate.size(), static_cast<std::size_t>(g.num_value_heads) * g.value_dim, "gate"))
    return false;
  if (!expect(in.conv_w.size(),
              static_cast<std::size_t>(g.conv_channels()) * static_cast<std::size_t>(g.conv_kernel),
              "conv_w"))
    return false;
  if (!expect(in.a_log.size(), static_cast<std::size_t>(g.num_value_heads), "a_log")) return false;
  if (!expect(in.dt_bias.size(), static_cast<std::size_t>(g.num_value_heads), "dt_bias")) return false;
  if (!expect(in.norm_w.size(), static_cast<std::size_t>(g.num_value_heads) * g.value_dim, "norm_w"))
    return false;
  return true;
}

// One single-token GDP step. Mutates state (S and conv history) and
// writes out [num_value_heads * value_dim]. Returns false with a reason
// on any shape mismatch; state is untouched on failure.
[[nodiscard]] inline bool gdp_step_single_token(const GdpGeometry& g, GdpState& state,
                                                const GdpStepInput& in,
                                                std::span<float> out, std::string& err) {
  if (!gdp_validate_input(g, in, err)) return false;
  if (!state.shape_ok(g)) {
    err = "GDP state shape does not match geometry";
    return false;
  }
  if (out.size() != static_cast<std::size_t>(g.num_value_heads) * g.value_dim) {
    err = "GDP output size does not match num_value_heads * value_dim";
    return false;
  }
  const std::int32_t H = g.num_householder;
  const std::int32_t gs = g.group_size();
  const std::int32_t K = g.conv_kernel;
  const std::int32_t cd = g.conv_channels();

  // Stock convolution rows are [v updates | k updates | q].
  const auto k_offset = static_cast<std::size_t>(g.v_dim());
  const auto q_offset = k_offset + g.k_dim();
  std::vector<float> raw(static_cast<std::size_t>(cd));
  std::copy_n(in.v.begin(), g.v_dim(), raw.begin());
  std::copy_n(in.k.begin(), g.k_dim(), raw.begin() + k_offset);
  std::copy_n(in.q.begin(), g.q_dim(), raw.begin() + q_offset);
  std::vector<float> conv_out(static_cast<std::size_t>(cd));
  for (std::int32_t ch = 0; ch < cd; ++ch) {
    float acc = 0.0f;
    for (std::int32_t tap = 0; tap < K - 1; ++tap) {
      acc += state.conv[static_cast<std::size_t>(tap) * cd + ch] *
             in.conv_w[static_cast<std::size_t>(ch) * K + tap];
    }
    acc += raw[static_cast<std::size_t>(ch)] * in.conv_w[static_cast<std::size_t>(ch) * K + (K - 1)];
    conv_out[static_cast<std::size_t>(ch)] = gdp_silu(acc);
  }
  for (std::int32_t tap = 0; tap + 1 < K - 1; ++tap) {
    std::copy_n(state.conv.begin() + static_cast<std::size_t>(tap + 1) * cd, cd,
                state.conv.begin() + static_cast<std::size_t>(tap) * cd);
  }
  if (K > 1) std::copy_n(raw.begin(), cd, state.conv.begin() + static_cast<std::size_t>(K - 2) * cd);

  // 2. L2-normalize q and each k update.
  std::vector<float> qn(static_cast<std::size_t>(g.q_dim()));
  for (std::int32_t h = 0; h < g.num_key_heads; ++h) {
    float sq = 0.0f;
    for (std::int32_t d = 0; d < g.key_dim; ++d) {
      const float x = conv_out[q_offset + static_cast<std::size_t>(h) * g.key_dim + d];
      sq += x * x;
    }
    const float inv = 1.0f / std::sqrt(sq + 1e-6f) / std::sqrt(static_cast<float>(g.key_dim));
    for (std::int32_t d = 0; d < g.key_dim; ++d)
      qn[static_cast<std::size_t>(h) * g.key_dim + d] =
          conv_out[q_offset + static_cast<std::size_t>(h) * g.key_dim + d] * inv;
  }
  std::vector<float> kn(static_cast<std::size_t>(g.k_dim()));
  for (std::int32_t u = 0; u < H; ++u) {
    for (std::int32_t h = 0; h < g.num_key_heads; ++h) {
      const std::size_t base = (static_cast<std::size_t>(u) * g.num_key_heads + h) * g.key_dim;
      float sq = 0.0f;
      for (std::int32_t d = 0; d < g.key_dim; ++d) {
        const float x = conv_out[k_offset + base + d];
        sq += x * x;
      }
      const float inv = 1.0f / std::sqrt(sq + 1e-6f);
      for (std::int32_t d = 0; d < g.key_dim; ++d)
        kn[base + d] = conv_out[k_offset + base + d] * inv;
    }
  }
  const float* v_conv = conv_out.data();

  // 3. Per-value-head decay, then Householder delta updates in order.
  //    Update order is load-bearing: u ascending, then value head
  //    ascending. Each value head owns its S[vh]; the key head h = vh/gs
  //    only selects the shared k vector.
  for (std::int32_t vh = 0; vh < g.num_value_heads; ++vh) {
    const float decay_factor =
        std::exp(-std::exp(in.a_log[static_cast<std::size_t>(vh)]) *
                 gdp_softplus(in.decay[static_cast<std::size_t>(vh)] +
                              in.dt_bias[static_cast<std::size_t>(vh)]));
    float* sh = state.s.data() + static_cast<std::size_t>(vh) * g.key_dim * g.value_dim;
    for (std::size_t i = 0; i < static_cast<std::size_t>(g.key_dim) * g.value_dim; ++i)
      sh[i] *= decay_factor;
  }
  for (std::int32_t u = 0; u < H; ++u) {
    for (std::int32_t vh = 0; vh < g.num_value_heads; ++vh) {
      const std::int32_t h = vh / gs;
      const std::size_t k_base = (static_cast<std::size_t>(u) * g.num_key_heads + h) * g.key_dim;
      const float beta = gdp_sigmoid(in.beta[static_cast<std::size_t>(u) * g.num_value_heads + vh]);
      const float* vv = v_conv + (static_cast<std::size_t>(u) * g.num_value_heads + vh) * g.value_dim;
      float* sh = state.s.data() + static_cast<std::size_t>(vh) * g.key_dim * g.value_dim;
      for (std::int32_t d = 0; d < g.value_dim; ++d) {
        float sk = 0.0f;
        for (std::int32_t kd = 0; kd < g.key_dim; ++kd)
          sk += sh[static_cast<std::size_t>(kd) * g.value_dim + d] * kn[k_base + kd];
        const float delta = beta * (vv[d] - sk);
        for (std::int32_t kd = 0; kd < g.key_dim; ++kd)
          sh[static_cast<std::size_t>(kd) * g.value_dim + d] += delta * kn[k_base + kd];
      }
    }
  }

  // Apply the gate before RMSNorm over all value channels sharing a key head.
  const auto group_width = static_cast<std::size_t>(gs) * g.value_dim;
  for (std::int32_t h = 0; h < g.num_key_heads; ++h) {
    float sq = 0.0f;
    for (std::int32_t member = 0; member < gs; ++member) {
      const auto vh = h * gs + member;
      const auto base = static_cast<std::size_t>(vh) * g.value_dim;
      const auto* sh = state.s.data() + static_cast<std::size_t>(vh) * g.key_dim * g.value_dim;
      for (std::int32_t d = 0; d < g.value_dim; ++d) {
        float readout = 0.0f;
        for (std::int32_t kd = 0; kd < g.key_dim; ++kd)
          readout += sh[static_cast<std::size_t>(kd) * g.value_dim + d] *
                     qn[static_cast<std::size_t>(h) * g.key_dim + kd];
        const float gated = readout * gdp_silu(in.gate[base + d]);
        out[base + d] = gated;
        sq += gated * gated;
      }
    }
    const float inv = 1.0f / std::sqrt(sq / static_cast<float>(group_width) + in.rms_eps);
    const auto start = static_cast<std::size_t>(h) * group_width;
    for (std::size_t d = start; d < start + group_width; ++d)
      out[d] *= inv * in.norm_w[d];
  }
  return true;
}

}  // namespace kps::keel::dory2
