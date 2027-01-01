// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave v0.2.0 Multimodal Vision + Hearing Adapter for
// Dory2ForCausalLM (Tetractys v4: hidden_size=3072, rms_norm_eps=1e-5, vocab_size=131072, NoPE).
//
// Design invariants:
//   - Stock Dory2 checkpoints remain 100% text-only and bit-identical when no multimodal
//     scatter is staged (`has_pending_scatter() == false` -> zero writes, zero per-token overhead).
//   - Shares the frozen Biweave Qwen4-35B-A3B ViT trunk (vision) and Qwen3-ASR-1.7B 12.5 Hz AuT
//     trunk (hearing) with per-LLM `vision_proj` (`4608 -> 3072 -> 3072`) and `audio_proj`
//     (`1024 -> 3072 -> 3072`), supporting both WeightlessRmsNorm and LearnedGammaRmsNorm.
//   - Multi-chunk safe: `apply_chunk_scatter()` overlays staged vision & audio `[3072]` FP32 rows
//     directly onto Dory2's host-gathered `[chunk, 3072]` embedding staging buffer across arbitrary
//     prefill chunk boundaries, failing closed on duplicate/overlapping or out-of-bounds row indices.
//   - Composed uniformly by Dory2AqlEngine, Dory2CudaEngine, and Dory2ZeEngine with zero GPU
//     kernel changes required.

#pragma once

#include "kps/keel/biweave_audio_adapter.hpp"
#include "kps/keel/biweave_modality_bank.hpp"
#include "kps/keel/biweave_vision_adapter.hpp"
#include "kps/keel/dory2_arch.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kps::keel::dory2 {

// Empirical core-vocab token RMS of stock Dory2.0-4B-BF16 `model.embed_tokens.weight`
// (`[131072, 3072]` BF16, fed raw into `d_hidden_` with no embedding RMSNorm and no sqrt(H) scale):
//   mean = 0.019915, p50 = 0.020216 -> LearnedGammaRmsNorm gamma_init = 0.020f.
inline constexpr float kDory2EmbedRmsGammaInit = 0.020f;

class Dory2BiweaveMultimodal {
 public:
  struct ScopedScatterClear {
    Dory2BiweaveMultimodal* owner = nullptr;
    ~ScopedScatterClear() {
      if (owner != nullptr) owner->clear_pending_multimodal_scatter();
    }
  };

  [[nodiscard]] bool has_vision() const noexcept { return bank_.has_vision_primary(); }
  [[nodiscard]] bool has_biweave_vision() const noexcept { return bank_.has_vision_primary(); }
  [[nodiscard]] bool has_audio() const noexcept { return bank_.has_hearing_primary(); }
  [[nodiscard]] bool has_biweave_audio() const noexcept { return bank_.has_hearing_primary(); }
  [[nodiscard]] bool has_ast_tagger() const noexcept { return bank_.has_ast_tagger(); }
  [[nodiscard]] bool has_pending_scatter() const noexcept { return overrides_.active(); }
  [[nodiscard]] size_t pending_scatter_count() const noexcept { return overrides_.count(); }
  [[nodiscard]] size_t vision_host_weights_bytes() const noexcept {
    return bank_.slot(biweave::ModalitySlotId::VisionPrimaryQwen4Vit).weights_bytes;
  }
  [[nodiscard]] size_t audio_host_weights_bytes() const noexcept {
    return bank_.slot(biweave::ModalitySlotId::HearingPrimaryQwen3Aut).weights_bytes;
  }
  [[nodiscard]] float vision_gamma_rms() const noexcept {
    return bank_.slot(biweave::ModalitySlotId::VisionPrimaryQwen4Vit).calibrated_gamma_rms;
  }
  [[nodiscard]] float audio_gamma_rms() const noexcept {
    return bank_.slot(biweave::ModalitySlotId::HearingPrimaryQwen3Aut).calibrated_gamma_rms;
  }
  [[nodiscard]] const biweave::BiweaveModalityBank& modality_bank() const noexcept { return bank_; }
  [[nodiscard]] biweave::BiweaveModalityBank& modality_bank() noexcept { return bank_; }

  void clear_modality_bank() noexcept { bank_.clear_pipelines(); }

  // Enforces Trap #4 fail-closed radial guard: requires LearnedGammaRmsNorm with
  // gamma_rms in [0.005f, 0.150f] (refuses WeightlessRmsNorm RMS=1.0 projectors).
  [[nodiscard]] bool load_biweave_vision_model(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      int32_t max_image_tokens,
      int32_t hidden_size,
      std::string& err,
      const biweave_gpu::BiweaveGpuOptions& gpu_opts = biweave::BiweaveModalityBank::default_auto_gpu_opts()) {
    auto cfg = biweave_vision::BiweaveQwen4VisionConfig::ForDory2();
    if (hidden_size > 0) cfg.text_hidden_size = hidden_size;
    return bank_.load_vision_primary(
        trunk_path, projector_path, cfg, max_image_tokens,
        /*enforce_dory2_gamma_guard=*/true, err, gpu_opts);
  }

  // Enforces Trap #4 fail-closed radial guard: requires LearnedGammaRmsNorm with
  // gamma_rms in [0.005f, 0.150f] (refuses WeightlessRmsNorm RMS=1.0 projectors).
  [[nodiscard]] bool load_biweave_audio_model(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      int32_t hidden_size,
      std::string& err,
      const biweave_gpu::BiweaveGpuOptions& gpu_opts = biweave::BiweaveModalityBank::default_auto_gpu_opts()) {
    auto cfg = biweave_audio::BiweaveQwen3AudioConfig::ForDory2();
    if (hidden_size > 0) cfg.text_hidden_size = hidden_size;
    return bank_.load_hearing_primary(
        trunk_path, projector_path, cfg,
        /*enforce_dory2_gamma_guard=*/true, err, gpu_opts);
  }

  [[nodiscard]] bool load_ast_audio_tagger(
      const std::filesystem::path& model_dir,
      std::string& err,
      const biweave_gpu::BiweaveGpuOptions& gpu_opts = biweave::BiweaveModalityBank::default_auto_gpu_opts()) {
    return bank_.load_ast_audio_tagger(model_dir, err, gpu_opts);
  }

  [[nodiscard]] bool encode_biweave_clips(
      std::span<const biweave_vision::PreprocessedBiweaveClip> clips,
      std::vector<float>& out_embeds_f32,
      double& out_encode_ms,
      std::string& err,
      std::string_view scope_id = {}) const {
    const auto t0 = std::chrono::steady_clock::now();
    out_embeds_f32.clear();
    if (!bank_.has_vision_primary()) {
      err = "Dory2BiweaveMultimodal: Biweave vision model is not loaded";
      out_encode_ms = 0.0;
      return false;
    }
    const size_t H = static_cast<size_t>(bank_.vision_primary().config().text_hidden_size);
    size_t total_toks = 0u;
    for (const auto& c : clips) total_toks += static_cast<size_t>(std::max<int32_t>(0, c.num_merged_tokens));
    out_embeds_f32.reserve(total_toks * H);
    std::vector<float> clip_emb;
    for (const auto& c : clips) {
      if (!bank_.encode_vision_clip_cached(c, scope_id, /*use_specialist=*/false, clip_emb, err)) {
        out_embeds_f32.clear();
        out_encode_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        return false;
      }
      out_embeds_f32.insert(out_embeds_f32.end(), clip_emb.begin(), clip_emb.end());
    }
    out_encode_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    return true;
  }

  [[nodiscard]] bool encode_biweave_clips(
      std::span<const biweave_vision::PreprocessedBiweaveClip> clips,
      std::vector<float>& out_embeds_f32,
      std::string& err) const {
    double ms = 0.0;
    return encode_biweave_clips(clips, out_embeds_f32, ms, err);
  }

  [[nodiscard]] bool encode_biweave_audio(
      std::span<const float> pcm_16khz_f32,
      std::vector<float>& out_embeds_f32,
      int32_t& out_num_tokens,
      double& out_encode_ms,
      std::string& err,
      std::string_view scope_id = {}) const {
    const auto t0 = std::chrono::steady_clock::now();
    if (!bank_.has_hearing_primary()) {
      err = "Dory2BiweaveMultimodal: Biweave audio model is not loaded";
      out_num_tokens = 0;
      out_encode_ms = 0.0;
      return false;
    }
    const auto sha = gemma4::compute_pcm_f32_content_sha256(pcm_16khz_f32, gemma4::kAudioSampleRate);
    const bool ok = bank_.encode_audio_chunk_cached(
        pcm_16khz_f32, sha, scope_id, out_embeds_f32, out_num_tokens, err);
    out_encode_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    return ok;
  }

  [[nodiscard]] bool encode_biweave_audio(
      std::span<const float> pcm_16khz_f32,
      std::vector<float>& out_embeds_f32,
      int32_t& out_num_tokens,
      std::string& err) const {
    double ms = 0.0;
    return encode_biweave_audio(pcm_16khz_f32, out_embeds_f32, out_num_tokens, ms, err);
  }

  [[nodiscard]] bool encode_biweave_audio_chunks(
      std::span<const std::vector<float>> chunks_16khz,
      std::vector<float>& out_embeds_f32,
      std::vector<int32_t>* out_chunk_tokens,
      double& out_encode_ms,
      std::string& err,
      std::string_view scope_id = {}) const {
    const auto t0 = std::chrono::steady_clock::now();
    out_embeds_f32.clear();
    if (out_chunk_tokens != nullptr) out_chunk_tokens->clear();
    if (!bank_.has_hearing_primary()) {
      err = "Dory2BiweaveMultimodal: Biweave audio model is not loaded";
      out_encode_ms = 0.0;
      return false;
    }
    std::vector<float> chunk_emb;
    for (const auto& pcm : chunks_16khz) {
      int32_t nt = 0;
      const auto sha = gemma4::compute_pcm_f32_content_sha256(pcm, gemma4::kAudioSampleRate);
      if (!bank_.encode_audio_chunk_cached(pcm, sha, scope_id, chunk_emb, nt, err)) {
        out_embeds_f32.clear();
        if (out_chunk_tokens != nullptr) out_chunk_tokens->clear();
        out_encode_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        return false;
      }
      out_embeds_f32.insert(out_embeds_f32.end(), chunk_emb.begin(), chunk_emb.end());
      if (out_chunk_tokens != nullptr) out_chunk_tokens->push_back(nt);
    }
    out_encode_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    return true;
  }

  // Stage vision and/or audio `[hidden_size]` FP32 embeddings to overwrite the corresponding
  // token rows right after `gather_embedding_row` during the next forward pass.
  // Passing empty spans clears pending scatter (guaranteed zero-diff stock text path).
  [[nodiscard]] bool set_pending_multimodal_scatter(
      std::span<const float> vis_embeds_f32,
      std::span<const int32_t> vis_rows,
      std::span<const float> aud_embeds_f32,
      std::span<const int32_t> aud_rows,
      int32_t hidden_size,
      std::string& err) {
    return overrides_.stage(vis_embeds_f32, vis_rows, aud_embeds_f32, aud_rows, hidden_size, err);
  }

  void clear_pending_multimodal_scatter() noexcept { overrides_.clear(); }

  // Overlays any staged rows falling inside `[chunk_off, chunk_off + chunk_len)` onto
  // `chunk_emb_f32` (`[chunk_len, hidden_size]`). Exact zero-diff no-op when no scatter is staged.
  [[nodiscard]] bool apply_chunk_scatter(
      float* chunk_emb_f32,
      int32_t chunk_off,
      int32_t chunk_len,
      int32_t total_tokens,
      int32_t hidden_size,
      std::string& err) const {
    return overrides_.apply_chunk(
        chunk_emb_f32, chunk_off, chunk_len, total_tokens, hidden_size, err);
  }

  // Host convenience helper matching full-sequence scatter semantics (clears pending state).
  [[nodiscard]] bool scatter_into_sequence(
      std::span<float> seq_emb_f32,
      int32_t total_tokens,
      int32_t hidden_size,
      std::string& err) {
    return overrides_.scatter_into_sequence(seq_emb_f32, total_tokens, hidden_size, err);
  }

 private:
  biweave::BiweaveModalityBank bank_{};
  biweave::BiweaveEmbedOverrides overrides_{};
};

}  // namespace kps::keel::dory2
