// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Dory 2.0 Multimodal H=3072 Projection & Span Adapter:
//   - Bridges Gemma-4 (enc_dim=1536) and Pixtral (enc_dim=3072) encoder outputs
//     into Dory 2.0's native hidden space (hidden_size=3072).
//   - Modes:
//       * CheckpointWeights: loads optional safetensors (`mm_vision_projector.*`,
//         `mm_audio_projector.*`) supporting 1-layer linear or 2-layer MLP
//         (`w_in`/`w_out` + GELU(tanh)) with optional pre-RMSNorm.
//       * DeterministicBridge: norm-preserving orthogonal paired expansion
//         (1536 -> 3072) or identity/RMS-scaled bridge (3072 -> 3072).
//   - Exposes `projector_sha256()`, `effective_rms()`, and fail-closed finite
//     and dimension checks (`dst_3072.size() == num_tokens * 3072`).

#pragma once

#include "kps/keel/dory2_arch.hpp"
#include "kps/keel/dory2_stock_sequence.hpp"
#include "kps/keel/gemma4_preproc.hpp"
#include "kps/keel/gemma4_vision.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::dory2 {

enum class Dory2ProjectorMode : uint8_t {
  DeterministicBridge = 0,
  CheckpointWeights = 1,
};

class Dory2MmProjector {
 public:
  static constexpr uint32_t kDory2HiddenSize = 3072u;

  Dory2MmProjector() { init_deterministic_bridge(0.0f); }

  void init_deterministic_bridge(float target_rms = 0.0f) {
    mode_ = Dory2ProjectorMode::DeterministicBridge;
    target_rms_ = (std::isfinite(target_rms) && target_rms > 0.0f) ? target_rms : 0.0f;
    vision_proj_ = ProjectorBranch{};
    audio_proj_ = ProjectorBranch{};
    recompute_sha256();
  }

  [[nodiscard]] bool load_safetensors(
      const std::string& path, float target_rms, std::string& err) {
    MmapSafetensorsDir sf;
    if (!sf.open(path, err)) return false;

    auto lookup = [&](std::string_view name, std::vector<float>& vals,
                      std::vector<int64_t>& shape, std::string& e) -> bool {
      if (!sf.has(std::string(name))) return false;
      return sf.load_f32(std::string(name), vals, &shape, e);
    };

    const bool ok = load_from_fetcher(lookup, target_rms, err);
    sf.advise_dontneed_all();
    return ok;
  }

  template <typename FetchFn>
  [[nodiscard]] bool load_from_fetcher(
      FetchFn&& fetch_tensor, float target_rms, std::string& err) {
    ProjectorBranch next_vis;
    ProjectorBranch next_aud;
    if (!parse_branch("mm_vision_projector", fetch_tensor, next_vis, err)) return false;
    if (!parse_branch("mm_audio_projector", fetch_tensor, next_aud, err)) return false;
    if (!next_vis.loaded && !next_aud.loaded) {
      err = "dory2-mm-projector: no mm_vision_projector.* or mm_audio_projector.* tensors found";
      return false;
    }
    mode_ = Dory2ProjectorMode::CheckpointWeights;
    target_rms_ = (std::isfinite(target_rms) && target_rms > 0.0f) ? target_rms : 0.0f;
    vision_proj_ = std::move(next_vis);
    audio_proj_ = std::move(next_aud);
    recompute_sha256();
    return true;
  }

  [[nodiscard]] Dory2ProjectorMode mode() const noexcept { return mode_; }
  [[nodiscard]] const std::array<uint8_t, 32>& projector_sha256() const noexcept {
    return projector_sha256_;
  }
  [[nodiscard]] float effective_rms() const noexcept { return target_rms_; }
  [[nodiscard]] uint32_t effective_rms_bits() const noexcept {
    return std::bit_cast<uint32_t>(target_rms_);
  }
  [[nodiscard]] bool has_vision_weights() const noexcept { return vision_proj_.loaded; }
  [[nodiscard]] bool has_audio_weights() const noexcept { return audio_proj_.loaded; }

  // Projects `[num_tokens, src_dim]` -> `dst_3072` (`[num_tokens, 3072]`).
  // Fails closed on dimension mismatch or any non-finite input/output value.
  [[nodiscard]] bool project(
      gemma4::MediaKind kind,
      std::span<const float> src,
      uint32_t num_tokens,
      uint32_t src_dim,
      std::vector<float>& dst_3072,
      std::string& err) const {
    if (num_tokens == 0u || src_dim == 0u) {
      err = "dory2-mm-projector: num_tokens and src_dim must be positive";
      return false;
    }
    const size_t expected_in = static_cast<size_t>(num_tokens) * static_cast<size_t>(src_dim);
    if (src.size() != expected_in) {
      err = "dory2-mm-projector: input size mismatch";
      return false;
    }
    for (float v : src) {
      if (!std::isfinite(v)) {
        err = "dory2-mm-projector: input contains non-finite value";
        return false;
      }
    }

    const ProjectorBranch& branch =
        (kind == gemma4::MediaKind::Audio) ? audio_proj_ : vision_proj_;

    dst_3072.resize(static_cast<size_t>(num_tokens) * kDory2HiddenSize);

    if (mode_ == Dory2ProjectorMode::CheckpointWeights && branch.loaded) {
      if (branch.in_dim != src_dim) {
        err = "dory2-mm-projector: checkpoint input dim " + std::to_string(branch.in_dim) +
              " != encoder dim " + std::to_string(src_dim);
        return false;
      }
      if (!run_checkpoint_branch(branch, src, num_tokens, dst_3072, err)) return false;
    } else {
      if (!run_deterministic_bridge(src, num_tokens, src_dim, dst_3072, err)) return false;
    }

    if (target_rms_ > 0.0f) {
      for (uint32_t t = 0; t < num_tokens; ++t) {
        float* row = dst_3072.data() + static_cast<size_t>(t) * kDory2HiddenSize;
        double ss = 0.0;
        for (uint32_t d = 0; d < kDory2HiddenSize; ++d) {
          ss += static_cast<double>(row[d]) * static_cast<double>(row[d]);
        }
        const float rms = static_cast<float>(std::sqrt(ss / static_cast<double>(kDory2HiddenSize)));
        if (rms > 1e-8f) {
          const float scale = target_rms_ / rms;
          for (uint32_t d = 0; d < kDory2HiddenSize; ++d) row[d] *= scale;
        }
      }
    }

    if (dst_3072.size() != static_cast<size_t>(num_tokens) * kDory2HiddenSize) {
      err = "dory2-mm-projector: output dimension invariant violated";
      return false;
    }
    for (float v : dst_3072) {
      if (!std::isfinite(v)) {
        err = "dory2-mm-projector: output contains non-finite value";
        return false;
      }
    }
    return true;
  }

 private:
  struct ProjectorBranch {
    bool loaded = false;
    bool two_layer = false;
    uint32_t in_dim = 0;
    uint32_t mid_dim = 0;
    std::vector<float> norm_w;  // optional [in_dim]
    std::vector<float> w1;      // [mid_dim or 3072, in_dim]
    std::vector<float> b1;      // optional [mid_dim or 3072]
    std::vector<float> w2;      // [3072, mid_dim] (if two_layer)
    std::vector<float> b2;      // optional [3072] (if two_layer)
  };

  template <typename FetchFn>
  [[nodiscard]] static bool parse_branch(
      std::string_view prefix,
      FetchFn&& fetch_tensor,
      ProjectorBranch& out,
      std::string& err) {
    out = ProjectorBranch{};
    const std::string p(prefix);
    std::vector<float> w1, b1, w2, b2, nw;
    std::vector<int64_t> s_w1, s_b1, s_w2, s_b2, s_nw;
    std::string ferr;

    const bool has_linear = fetch_tensor(p + ".linear.weight", w1, s_w1, ferr);
    if (!ferr.empty()) { err = ferr; return false; }
    const bool has_win = !has_linear && fetch_tensor(p + ".w_in.weight", w1, s_w1, ferr);
    if (!ferr.empty()) { err = ferr; return false; }

    if (!has_linear && !has_win) {
      return true;  // optional branch absent
    }

    if (s_w1.size() != 2u || s_w1[0] <= 0 || s_w1[1] <= 0) {
      err = p + ": weight must be a 2D non-empty matrix";
      return false;
    }

    if (has_linear) {
      if (s_w1[0] != static_cast<int64_t>(kDory2HiddenSize)) {
        err = p + ".linear.weight rows must equal 3072";
        return false;
      }
      out.loaded = true;
      out.two_layer = false;
      out.in_dim = static_cast<uint32_t>(s_w1[1]);
      out.mid_dim = kDory2HiddenSize;
      out.w1 = std::move(w1);
      if (fetch_tensor(p + ".linear.bias", b1, s_b1, ferr)) {
        if (b1.size() != kDory2HiddenSize) {
          err = p + ".linear.bias size mismatch";
          return false;
        }
        out.b1 = std::move(b1);
      } else if (!ferr.empty()) {
        err = ferr;
        return false;
      }
    } else {
      if (!fetch_tensor(p + ".w_out.weight", w2, s_w2, ferr)) {
        err = ferr.empty() ? (p + ".w_out.weight missing for 2-layer MLP") : ferr;
        return false;
      }
      if (s_w2.size() != 2u || s_w2[0] != static_cast<int64_t>(kDory2HiddenSize) ||
          s_w2[1] != s_w1[0]) {
        err = p + ".w_out.weight shape mismatch (expected [3072, mid_dim])";
        return false;
      }
      out.loaded = true;
      out.two_layer = true;
      out.in_dim = static_cast<uint32_t>(s_w1[1]);
      out.mid_dim = static_cast<uint32_t>(s_w1[0]);
      out.w1 = std::move(w1);
      out.w2 = std::move(w2);
      if (fetch_tensor(p + ".w_in.bias", b1, s_b1, ferr)) {
        if (b1.size() != out.mid_dim) {
          err = p + ".w_in.bias size mismatch";
          return false;
        }
        out.b1 = std::move(b1);
      } else if (!ferr.empty()) {
        err = ferr;
        return false;
      }
      if (fetch_tensor(p + ".w_out.bias", b2, s_b2, ferr)) {
        if (b2.size() != kDory2HiddenSize) {
          err = p + ".w_out.bias size mismatch";
          return false;
        }
        out.b2 = std::move(b2);
      } else if (!ferr.empty()) {
        err = ferr;
        return false;
      }
    }

    if (fetch_tensor(p + ".norm.weight", nw, s_nw, ferr)) {
      if (nw.size() != out.in_dim) {
        err = p + ".norm.weight size mismatch";
        return false;
      }
      out.norm_w = std::move(nw);
    } else if (!ferr.empty()) {
      err = ferr;
      return false;
    }

    for (float v : out.w1) { if (!std::isfinite(v)) { err = p + ": non-finite w1"; return false; } }
    for (float v : out.b1) { if (!std::isfinite(v)) { err = p + ": non-finite b1"; return false; } }
    for (float v : out.w2) { if (!std::isfinite(v)) { err = p + ": non-finite w2"; return false; } }
    for (float v : out.b2) { if (!std::isfinite(v)) { err = p + ": non-finite b2"; return false; } }
    for (float v : out.norm_w) { if (!std::isfinite(v)) { err = p + ": non-finite norm"; return false; } }
    return true;
  }

  [[nodiscard]] static bool run_checkpoint_branch(
      const ProjectorBranch& br,
      std::span<const float> src,
      uint32_t num_tokens,
      std::vector<float>& dst_3072,
      std::string& /*err*/) {
    std::vector<float> normed;
    const float* in_ptr = src.data();
    if (!br.norm_w.empty()) {
      normed.resize(src.size());
      gemma4::mm_ops::rms_norm_f32(
          src.data(), num_tokens, br.in_dim, 1e-5f, br.norm_w.data(), normed.data());
      in_ptr = normed.data();
    }

    auto make_f32_view = [](const std::vector<float>& w, uint32_t rows, uint32_t cols) {
      gemma4::MmTensorView tv;
      tv.data = reinterpret_cast<const uint8_t*>(w.data());
      tv.n_bytes = w.size() * sizeof(float);
      tv.format = VellumQuantFormat::F32;
      tv.ndim = 2u;
      tv.dims = {rows, cols, 1u, 1u};
      return tv;
    };

    if (!br.two_layer) {
      const auto w1_view = make_f32_view(br.w1, kDory2HiddenSize, br.in_dim);
      gemma4::mm_ops::linear_f32(
          w1_view, in_ptr, num_tokens, br.in_dim, kDory2HiddenSize,
          dst_3072.data(), br.b1.empty() ? nullptr : br.b1.data());
      return true;
    }

    std::vector<float> mid(static_cast<size_t>(num_tokens) * br.mid_dim);
    const auto w1_view = make_f32_view(br.w1, br.mid_dim, br.in_dim);
    gemma4::mm_ops::linear_f32(
        w1_view, in_ptr, num_tokens, br.in_dim, br.mid_dim,
        mid.data(), br.b1.empty() ? nullptr : br.b1.data());
    for (float& v : mid) v = gemma4::mm_ops::gelu_pytorch_tanh(v);

    const auto w2_view = make_f32_view(br.w2, kDory2HiddenSize, br.mid_dim);
    gemma4::mm_ops::linear_f32(
        w2_view, mid.data(), num_tokens, br.mid_dim, kDory2HiddenSize,
        dst_3072.data(), br.b2.empty() ? nullptr : br.b2.data());
    return true;
  }

  // Deterministic norm-preserving bridge:
  //   * src_dim == 3072: direct copy (target_rms_ scaling applied afterward if > 0)
  //   * src_dim == 1536: orthogonal paired Hadamard expansion preserving exact L2 norm:
  //       first half  [0..1535]:    0.5 * (x[2k] + x[2k+1], x[2k] - x[2k+1])
  //       second half [1536..3071]: 0.5 * (x[k]  + x[k+768], x[k] - x[k+768])
  [[nodiscard]] static bool run_deterministic_bridge(
      std::span<const float> src,
      uint32_t num_tokens,
      uint32_t src_dim,
      std::vector<float>& dst_3072,
      std::string& err) {
    if (src_dim == kDory2HiddenSize) {
      std::memcpy(dst_3072.data(), src.data(), src.size() * sizeof(float));
      return true;
    }
    if (src_dim == 1536u) {
      constexpr uint32_t kHalfPairs = 768u;
      for (uint32_t t = 0; t < num_tokens; ++t) {
        const float* x = src.data() + static_cast<size_t>(t) * 1536u;
        float* y = dst_3072.data() + static_cast<size_t>(t) * kDory2HiddenSize;
        for (uint32_t k = 0; k < kHalfPairs; ++k) {
          const float a0 = x[2u * k];
          const float b0 = x[2u * k + 1u];
          y[2u * k] = 0.5f * (a0 + b0);
          y[2u * k + 1u] = 0.5f * (a0 - b0);

          const float a1 = x[k];
          const float b1 = x[k + kHalfPairs];
          y[1536u + 2u * k] = 0.5f * (a1 + b1);
          y[1536u + 2u * k + 1u] = 0.5f * (a1 - b1);
        }
      }
      return true;
    }
    err = "dory2-mm-projector: deterministic bridge only supports enc_dim 1536 or 3072 (got " +
          std::to_string(src_dim) + ")";
    return false;
  }

  void recompute_sha256() {
    gemma4::Sha256Hasher h;
    h.update_str("dory2-mm-projector-v1");
    h.update_u8(static_cast<uint8_t>(mode_));
    h.update_u32_le(effective_rms_bits());
    auto feed_branch = [&](std::string_view tag, const ProjectorBranch& br) {
      h.update_str(tag);
      h.update_u8(br.loaded ? 1u : 0u);
      h.update_u8(br.two_layer ? 1u : 0u);
      h.update_u32_le(br.in_dim);
      h.update_u32_le(br.mid_dim);
      auto feed_vec = [&](const std::vector<float>& v) {
        h.update_u64_le(static_cast<uint64_t>(v.size()));
        for (float f : v) h.update_u32_le(std::bit_cast<uint32_t>(f));
      };
      feed_vec(br.norm_w);
      feed_vec(br.w1);
      feed_vec(br.b1);
      feed_vec(br.w2);
      feed_vec(br.b2);
    };
    feed_branch("vision", vision_proj_);
    feed_branch("audio", audio_proj_);
    projector_sha256_ = h.finalize();
  }

  Dory2ProjectorMode mode_{Dory2ProjectorMode::DeterministicBridge};
  float target_rms_{0.0f};
  ProjectorBranch vision_proj_;
  ProjectorBranch audio_proj_;
  std::array<uint8_t, 32> projector_sha256_{};
};

}  // namespace kps::keel::dory2
