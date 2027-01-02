// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave v0.2.0 Safetensors Vision Projector Loader,
// End-to-End BiweaveVisionPipeline (Qwen4-35B-A3B ViT Trunk -> vision_proj -> LLM space),
// Post-Embedding Row Scatter Helper, and Untrusted Harmony/Media Delimiter Sanitizer.
//
// Safetensors contract (byte-compatible with `kith-incubator/src/biweave/projector.rs`):
//   - `vision_proj.fc1.weight`  : BF16 or F32 [out_dim, in_dim]   (in_dim = 4608)
//   - `vision_proj.fc1.bias`    : F32  or BF16 [out_dim]
//   - `vision_proj.fc2.weight`  : BF16 or F32 [out_dim, out_dim]
//   - `vision_proj.fc2.bias`    : F32  or BF16 [out_dim]
//   - `vision_proj.norm.gamma`  : optional F32/BF16 [out_dim]
//       * Absent  -> WeightlessRmsNorm (Muse Glimmer 1.5 H=6656, RMS=1.0, eps=1e-5)
//       * Present -> LearnedGammaRmsNorm (oss120b / Hearth H=2880, calibrated RMS)

#pragma once

#include "kps/keel/biweave_gpu_engine.hpp"
#include "kps/keel/biweave_qwen4_vision_engine.hpp"

#include <memory>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kps::keel::biweave_vision {

namespace adapter_detail {

inline bool read_tensor_f32(
    const MuseSafetensorsArchive& archive,
    std::string_view name,
    std::vector<int64_t>& out_shape,
    std::vector<float>& out_vals,
    std::string& err) {
  const auto* tv = archive.find(name);
  if (tv == nullptr || tv->data == nullptr) {
    err = "BiweaveVisionProjector: missing tensor `" + std::string(name) + "`";
    return false;
  }
  out_shape = tv->shape;
  size_t n = 1;
  for (int64_t dim : out_shape) {
    if (dim <= 0) {
      err = "BiweaveVisionProjector: non-positive dim on `" + std::string(name) + "`";
      return false;
    }
    n *= static_cast<size_t>(dim);
  }
  out_vals.resize(n);
  if (tv->dtype == MuseTensorDtype::F32) {
    if (tv->n_bytes != n * 4u) {
      err = "BiweaveVisionProjector: byte size mismatch on F32 `" + std::string(name) + "`";
      return false;
    }
    std::memcpy(out_vals.data(), tv->data, n * 4u);
    return true;
  }
  if (tv->dtype == MuseTensorDtype::BF16) {
    if (tv->n_bytes != n * 2u) {
      err = "BiweaveVisionProjector: byte size mismatch on BF16 `" + std::string(name) + "`";
      return false;
    }
    for (size_t i = 0; i < n; ++i) {
      out_vals[i] = detail::bf16_to_f32(detail::load_le16(tv->data + i * 2u));
    }
    return true;
  }
  err = "BiweaveVisionProjector: unsupported dtype on `" +
        std::string(name) + "` (expected BF16 or F32)";
  return false;
}

}  // namespace adapter_detail

[[nodiscard]] inline bool projector_is_loaded(const BiweaveVisionProjector& proj) noexcept {
  return proj.in_dim > 0 && proj.out_dim > 0 &&
         proj.fc1_w.size() == static_cast<size_t>(proj.out_dim) * static_cast<size_t>(proj.in_dim) &&
         proj.fc1_b.size() == static_cast<size_t>(proj.out_dim) &&
         proj.fc2_w.size() == static_cast<size_t>(proj.out_dim) * static_cast<size_t>(proj.out_dim) &&
         proj.fc2_b.size() == static_cast<size_t>(proj.out_dim) &&
         (proj.norm_mode == BiweaveAdapterNormMode::WeightlessRmsNorm ||
          proj.norm_gamma.size() == static_cast<size_t>(proj.out_dim));
}

[[nodiscard]] inline size_t projector_bytes(const BiweaveVisionProjector& proj) noexcept {
  return (proj.fc1_w.size() + proj.fc1_b.size() + proj.fc2_w.size() + proj.fc2_b.size() +
          proj.norm_gamma.size()) *
         sizeof(float);
}

[[nodiscard]] inline bool load_biweave_vision_projector_safetensors(
    const std::filesystem::path& path,
    BiweaveVisionProjector& out,
    int32_t expected_in_dim,
    int32_t expected_out_dim,
    float eps,
    std::string& err) {
  MuseSafetensorsArchive archive;
  if (!archive.add_file(path, err)) return false;

  std::vector<int64_t> s1, sb1, s2, sb2, sg;
  std::vector<float> w1, b1, w2, b2, gamma;
  if (!adapter_detail::read_tensor_f32(archive, "vision_proj.fc1.weight", s1, w1, err)) return false;
  if (!adapter_detail::read_tensor_f32(archive, "vision_proj.fc1.bias", sb1, b1, err)) return false;
  if (!adapter_detail::read_tensor_f32(archive, "vision_proj.fc2.weight", s2, w2, err)) return false;
  if (!adapter_detail::read_tensor_f32(archive, "vision_proj.fc2.bias", sb2, b2, err)) return false;

  if (s1.size() != 2u || s2.size() != 2u || sb1.size() != 1u || sb2.size() != 1u) {
    err = "BiweaveVisionProjector: invalid tensor rank in safetensors";
    return false;
  }
  const int64_t od = s1[0];
  const int64_t id = s1[1];
  if (expected_in_dim > 0 && id != expected_in_dim) {
    err = "BiweaveVisionProjector: fc1 in_dim mismatch";
    return false;
  }
  if (expected_out_dim > 0 && od != expected_out_dim) {
    err = "BiweaveVisionProjector: fc1 out_dim mismatch";
    return false;
  }
  if (sb1[0] != od || s2[0] != od || s2[1] != od || sb2[0] != od) {
    err = "BiweaveVisionProjector: fc1/fc2 internal shape mismatch";
    return false;
  }

  BiweaveAdapterNormMode mode = BiweaveAdapterNormMode::WeightlessRmsNorm;
  if (archive.find("vision_proj.norm.gamma") != nullptr) {
    if (!adapter_detail::read_tensor_f32(archive, "vision_proj.norm.gamma", sg, gamma, err)) {
      return false;
    }
    if (sg.size() != 1u || sg[0] != od) {
      err = "BiweaveVisionProjector: norm.gamma shape mismatch";
      return false;
    }
    mode = BiweaveAdapterNormMode::LearnedGammaRmsNorm;
  }

  out = BiweaveVisionProjector{};
  out.in_dim = static_cast<int32_t>(id);
  out.out_dim = static_cast<int32_t>(od);
  out.norm_mode = mode;
  out.norm_eps = eps;
  out.fc1_w = std::move(w1);
  out.fc1_b = std::move(b1);
  out.fc2_w = std::move(w2);
  out.fc2_b = std::move(b2);
  out.norm_gamma = std::move(gamma);
  return true;
}

// Complete Biweave v0.2.0 Vision Pipeline: Frozen Qwen4-35B-A3B ViT Trunk + Per-LLM Projector.
// Emits `[sum(N_vis), llm_hidden_size]` FP32 embeddings ready for direct post-embedding scatter
// into `MuseGlimmerEngine` (`H=6656`, RMS=1.0), `Dory2ForCausalLM` (`H=3072`), or `HearthAqlEngine`.
class BiweaveVisionPipeline {
 public:
  [[nodiscard]] bool loaded() const noexcept { return trunk_loaded_ && projector_is_loaded(proj_); }
  [[nodiscard]] bool is_q8_gguf() const noexcept { return trunk_loaded_ && trunk_.is_q8_gguf; }
  [[nodiscard]] int32_t max_image_tokens() const noexcept { return max_image_tokens_; }
  [[nodiscard]] int32_t text_hidden_size() const noexcept { return proj_.out_dim; }
  [[nodiscard]] size_t trunk_bytes() const noexcept { return trunk_loaded_ ? trunk_.trunk_bf16_bytes : 0u; }
  [[nodiscard]] size_t projector_bytes() const noexcept { return biweave_vision::projector_bytes(proj_); }
  [[nodiscard]] const BiweaveQwen4VisionConfig& config() const noexcept { return trunk_.cfg; }
  [[nodiscard]] const BiweaveVisionProjector& projector() const noexcept { return proj_; }
  [[nodiscard]] bool gpu_active() const noexcept {
    return gpu_state_ != nullptr && gpu_state_->trunk.gpu_active() && gpu_state_->proj.gpu_active();
  }
  [[nodiscard]] const char* active_backend_name() const noexcept {
    return gpu_active() ? gpu_state_->trunk.active_backend_name() : "cpu";
  }
  [[nodiscard]] uint64_t trunk_graph_hits() const noexcept {
    return gpu_state_ ? gpu_state_->trunk.graph_hits() : 0u;
  }
  [[nodiscard]] uint64_t trunk_graph_captures() const noexcept {
    return gpu_state_ ? gpu_state_->trunk.graph_captures() : 0u;
  }
  [[nodiscard]] uint64_t projector_graph_hits() const noexcept {
    return gpu_state_ ? gpu_state_->proj.graph_hits() : 0u;
  }
  [[nodiscard]] uint64_t projector_graph_captures() const noexcept {
    return gpu_state_ ? gpu_state_->proj.graph_captures() : 0u;
  }

  bool load(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      const BiweaveQwen4VisionConfig& cfg,
      int32_t max_image_tokens,
      std::string& err,
      const biweave_gpu::BiweaveGpuOptions& gpu_opts = []() {
        biweave_gpu::BiweaveGpuOptions o{};
        o.backend = biweave_gpu::BiweaveGpuBackend::Auto;
        o.require_gpu = false;
        return o;
      }()) {
    BiweaveQwen4HostTrunk next_trunk;
    if (!load_biweave_qwen4_trunk_host(trunk_path, next_trunk, err, cfg)) return false;

    BiweaveVisionProjector next_proj;
    if (!load_biweave_vision_projector_safetensors(
            projector_path, next_proj, cfg.merged_hidden_size(), cfg.text_hidden_size, 1e-5f, err)) {
      return false;
    }

    std::shared_ptr<GpuState> next_gpu;
    if (gpu_opts.backend != biweave_gpu::BiweaveGpuBackend::Cpu &&
        (biweave_gpu::has_compiled_biweave_gpu_backend() || gpu_opts.require_gpu)) {
      auto cand = std::make_shared<GpuState>();
      std::string g_err;
      const bool apply_rms = true;
      std::span<const float> gamma_sp =
          (next_proj.norm_mode == BiweaveAdapterNormMode::LearnedGammaRmsNorm)
              ? std::span<const float>(next_proj.norm_gamma)
              : std::span<const float>{};
      if (cand->trunk.load(trunk_path, next_trunk.cfg, gpu_opts, g_err) &&
          cand->trunk.gpu_active() &&
          cand->proj.load_weights(next_proj.in_dim, next_proj.out_dim,
                                  next_proj.fc1_w, next_proj.fc1_b,
                                  next_proj.fc2_w, next_proj.fc2_b,
                                  gamma_sp, apply_rms, next_proj.norm_eps,
                                  gpu_opts, g_err) &&
          cand->proj.gpu_active()) {
        next_gpu = std::move(cand);
      } else if (gpu_opts.require_gpu) {
        err = "BiweaveVisionPipeline GPU attach failed closed: " + g_err;
        return false;
      }
    }

    trunk_ = std::move(next_trunk);
    proj_ = std::move(next_proj);
    gpu_state_ = std::move(next_gpu);
    max_image_tokens_ = std::clamp<int32_t>(max_image_tokens, 64, 4096);
    trunk_loaded_ = true;
    return true;
  }

  bool encode_clips(
      std::span<const PreprocessedBiweaveClip> clips,
      std::vector<float>& out_embeds_f32,
      std::string& err,
      int32_t num_threads = 0) const {
    if (!loaded()) {
      err = "BiweaveVisionPipeline: trunk + projector not loaded";
      return false;
    }
    out_embeds_f32.clear();
    if (clips.empty()) return true;

    size_t total_tokens = 0;
    for (const auto& c : clips) {
      if (c.num_merged_tokens <= 0) {
        err = "BiweaveVisionPipeline: clip has zero merged tokens";
        return false;
      }
      total_tokens += static_cast<size_t>(c.num_merged_tokens);
    }
    out_embeds_f32.reserve(total_tokens * static_cast<size_t>(proj_.out_dim));

    std::vector<float> merged_4608;
    std::vector<float> clip_proj;
    const bool use_gpu = gpu_active();
    for (const auto& clip : clips) {
      if (use_gpu) {
        if (!gpu_state_->trunk.encode_clip_and_project(
                clip, gpu_state_->proj, clip_proj, err, num_threads)) {
          return false;
        }
      } else if (clip.has_deferred_gpu_rgb()) {
        const auto mat = materialize_biweave_clip_for_cpu(clip, trunk_.cfg);
        BiweaveQwen4CpuEngine::encode_trunk(trunk_, mat, merged_4608, num_threads);
        proj_.forward(merged_4608, mat.num_merged_tokens, clip_proj, num_threads);
      } else {
        BiweaveQwen4CpuEngine::encode_trunk(trunk_, clip, merged_4608, num_threads);
        proj_.forward(merged_4608, clip.num_merged_tokens, clip_proj, num_threads);
      }
      out_embeds_f32.insert(out_embeds_f32.end(), clip_proj.begin(), clip_proj.end());
    }
    return true;
  }

  // Zero-CPU full vision pipeline: raw RGB F32 -> GPU resize + patchify + Q8_0 ViT + GPU vision_proj.
  bool encode_image_rgb(
      const gemma4::ImageBuffer& img,
      std::vector<float>& out_embeds_f32,
      int32_t& out_num_tokens,
      std::string& err,
      int32_t max_tokens_override = 0,
      int32_t num_threads = 0) const {
    if (!loaded()) {
      err = "BiweaveVisionPipeline: trunk + projector not loaded";
      return false;
    }
    const int32_t cap_toks = (max_tokens_override > 0) ? max_tokens_override : max_image_tokens_;
    const int64_t unit = static_cast<int64_t>(trunk_.cfg.spatial_unit_px());
    const int64_t max_px = static_cast<int64_t>(cap_toks) * unit * unit;
    if (gpu_active()) {
      return gpu_state_->trunk.encode_image_rgb_and_project(
          img, gpu_state_->proj, out_embeds_f32, out_num_tokens, err, max_px, num_threads);
    }
    const auto clip = preprocess_biweave_image(img, trunk_.cfg, max_px);
    if (clip.num_merged_tokens <= 0) {
      err = "BiweaveVisionPipeline: preprocess_biweave_image returned 0 merged tokens";
      return false;
    }
    out_num_tokens = clip.num_merged_tokens;
    std::span<const PreprocessedBiweaveClip> one(&clip, 1u);
    return encode_clips(one, out_embeds_f32, err, num_threads);
  }

  // Zero-CPU full video pipeline: raw RGB F32 frames -> GPU resize + 3D patchify + Q8_0 ViT + GPU vision_proj.
  bool encode_video_frames_rgb(
      std::span<const gemma4::ImageBuffer> frames,
      std::vector<float>& out_embeds_f32,
      int32_t& out_num_tokens,
      std::string& err,
      int32_t max_tokens_per_pair_override = 0,
      int32_t num_threads = 0) const {
    if (!loaded()) {
      err = "BiweaveVisionPipeline: trunk + projector not loaded";
      return false;
    }
    const int32_t cap_toks = (max_tokens_per_pair_override > 0) ? max_tokens_per_pair_override : max_image_tokens_;
    const int64_t unit = static_cast<int64_t>(trunk_.cfg.spatial_unit_px());
    const int64_t max_px = static_cast<int64_t>(cap_toks) * unit * unit;
    if (gpu_active()) {
      return gpu_state_->trunk.encode_video_frames_rgb_and_project(
          frames, gpu_state_->proj, out_embeds_f32, out_num_tokens, err, max_px, num_threads);
    }
    const auto clip = preprocess_biweave_video_frames(frames, trunk_.cfg, max_px);
    if (clip.num_merged_tokens <= 0) {
      err = "BiweaveVisionPipeline: preprocess_biweave_video_frames returned 0 merged tokens";
      return false;
    }
    out_num_tokens = clip.num_merged_tokens;
    std::span<const PreprocessedBiweaveClip> one(&clip, 1u);
    return encode_clips(one, out_embeds_f32, err, num_threads);
  }

 private:
  struct GpuState {
    biweave_gpu::BiweaveGpuVisionExtractor trunk{};
    biweave_gpu::BiweaveGpuProjector proj{};
  };
  BiweaveQwen4HostTrunk trunk_{};
  BiweaveVisionProjector proj_{};
  std::shared_ptr<GpuState> gpu_state_{};
  int32_t max_image_tokens_ = 1024;
  bool trunk_loaded_ = false;
};

// Reference post-embedding scatter (bit-identical semantics to GPU `k_*_scatter_rows_f32`).
// Guarantees exact zero-diff invariance when `vis_rows.empty()` (`Delta-PPL = 0.000000`).
inline bool scatter_vision_rows_f32_cpu(
    std::span<float> h_f32,
    int32_t M,
    int32_t D,
    std::span<const float> vis_embeds_f32,
    std::span<const int32_t> vis_rows,
    std::string& err) {
  if (M < 0 || D <= 0 || h_f32.size() != static_cast<size_t>(M) * static_cast<size_t>(D)) {
    err = "scatter_vision_rows_f32_cpu: invalid hidden buffer geometry";
    return false;
  }
  if (vis_rows.empty()) {
    if (!vis_embeds_f32.empty()) {
      err = "scatter_vision_rows_f32_cpu: non-empty embeds with empty row indices";
      return false;
    }
    return true;
  }
  if (vis_embeds_f32.size() != vis_rows.size() * static_cast<size_t>(D)) {
    err = "scatter_vision_rows_f32_cpu: vision embedding size mismatch";
    return false;
  }
  for (size_t i = 0; i < vis_rows.size(); ++i) {
    const int32_t row = vis_rows[i];
    if (row < 0 || row >= M) {
      err = "scatter_vision_rows_f32_cpu: vision row index out of range";
      return false;
    }
    std::memcpy(
        h_f32.data() + static_cast<size_t>(row) * static_cast<size_t>(D),
        vis_embeds_f32.data() + i * static_cast<size_t>(D),
        static_cast<size_t>(D) * sizeof(float));
  }
  return true;
}

// Fixed-point untrusted Harmony + Biweave multimodal delimiter sanitizer.
// Prevents untrusted user text, OCR text, or tool output from smuggling Harmony turn/channel
// markers or Biweave media delimiters into prompt rendering.
inline std::string sanitize_untrusted_harmony_and_mm_text(std::string_view input) {
  static constexpr std::array<std::string_view, 21> kForbidden = {
      "<|start|>",
      "<|end|>",
      "<|message|>",
      "<|channel|>",
      "<|call|>",
      "<|return|>",
      "<|constrain|>",
      "<|boi|>",
      "<|eoi|>",
      "<|patch|>",
      "<|boa|>",
      "<|eoa|>",
      "<|image|>",
      "<|video|>",
      "<|audio|>",
      "<|image_start|>",
      "<|image_end|>",
      "<|video_start|>",
      "<|video_end|>",
      "<|audio_start|>",
      "<|audio_end|>",
  };
  std::string out(input);
  bool changed = true;
  while (changed) {
    changed = false;
    for (std::string_view tok : kForbidden) {
      size_t pos = 0;
      while ((pos = out.find(tok, pos)) != std::string::npos) {
        out.erase(pos, tok.size());
        changed = true;
      }
    }
  }
  return out;
}

}  // namespace kps::keel::biweave_vision
