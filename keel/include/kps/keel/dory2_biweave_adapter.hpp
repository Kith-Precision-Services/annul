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

  [[nodiscard]] bool has_vision() const noexcept { return vis_.loaded(); }
  [[nodiscard]] bool has_biweave_vision() const noexcept { return vis_.loaded(); }
  [[nodiscard]] bool has_audio() const noexcept { return aud_.loaded(); }
  [[nodiscard]] bool has_biweave_audio() const noexcept { return aud_.loaded(); }
  [[nodiscard]] bool has_pending_scatter() const noexcept {
    return pending_active_ && !pending_entries_.empty();
  }
  [[nodiscard]] size_t pending_scatter_count() const noexcept {
    return pending_active_ ? pending_entries_.size() : 0u;
  }
  [[nodiscard]] size_t vision_host_weights_bytes() const noexcept {
    return vis_.loaded() ? (vis_.trunk_bytes() + vis_.projector_bytes()) : 0u;
  }
  [[nodiscard]] size_t audio_host_weights_bytes() const noexcept {
    return aud_.loaded() ? (aud_.trunk_bytes() + aud_.projector_bytes()) : 0u;
  }

  [[nodiscard]] bool load_biweave_vision_model(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      int32_t max_image_tokens,
      int32_t hidden_size,
      std::string& err) {
    auto cfg = biweave_vision::BiweaveQwen4VisionConfig::ForDory2();
    if (hidden_size > 0) cfg.text_hidden_size = hidden_size;
    return vis_.load(trunk_path, projector_path, cfg, max_image_tokens, err);
  }

  [[nodiscard]] bool load_biweave_audio_model(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      int32_t hidden_size,
      std::string& err) {
    auto cfg = biweave_audio::BiweaveQwen3AudioConfig::ForDory2();
    if (hidden_size > 0) cfg.text_hidden_size = hidden_size;
    return aud_.load(trunk_path, projector_path, cfg, err);
  }

  [[nodiscard]] bool encode_biweave_clips(
      std::span<const biweave_vision::PreprocessedBiweaveClip> clips,
      std::vector<float>& out_embeds_f32,
      double& out_encode_ms,
      std::string& err) const {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = vis_.encode_clips(clips, out_embeds_f32, err);
    out_encode_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    return ok;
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
      std::string& err) const {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = aud_.encode_pcm_16khz(pcm_16khz_f32, out_embeds_f32, out_num_tokens, err);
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
      std::string& err) const {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = aud_.encode_pcm_chunks(chunks_16khz, out_embeds_f32, out_chunk_tokens, err);
    out_encode_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    return ok;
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
    clear_pending_multimodal_scatter();
    if (vis_rows.empty() && aud_rows.empty()) {
      if (!vis_embeds_f32.empty() || !aud_embeds_f32.empty()) {
        err = "Dory2BiweaveMultimodal: non-empty embeds with empty row indices";
        return false;
      }
      return true;
    }
    if (hidden_size <= 0) {
      err = "Dory2BiweaveMultimodal: invalid hidden_size";
      return false;
    }
    const size_t D = static_cast<size_t>(hidden_size);
    if (vis_embeds_f32.size() != vis_rows.size() * D) {
      err = "Dory2BiweaveMultimodal: vision embedding size mismatch";
      return false;
    }
    if (aud_embeds_f32.size() != aud_rows.size() * D) {
      err = "Dory2BiweaveMultimodal: audio embedding size mismatch";
      return false;
    }

    const size_t total_rows = vis_rows.size() + aud_rows.size();
    std::unordered_set<int32_t> seen;
    seen.reserve(total_rows * 2u);
    pending_entries_.reserve(total_rows);
    pending_embeds_.reserve(total_rows * D);

    auto stage_group = [&](std::span<const float> embs, std::span<const int32_t> rows,
                           const char* label) -> bool {
      for (size_t i = 0; i < rows.size(); ++i) {
        const int32_t r = rows[i];
        if (r < 0) {
          err = std::string("Dory2BiweaveMultimodal: negative ") + label + " row index";
          clear_pending_multimodal_scatter();
          return false;
        }
        if (!seen.insert(r).second) {
          err = "Dory2BiweaveMultimodal: duplicate or overlapping multimodal scatter row index";
          clear_pending_multimodal_scatter();
          return false;
        }
        const size_t slot_idx = pending_entries_.size();
        pending_entries_.push_back(ScatterEntry{r, slot_idx});
        const float* src = embs.data() + i * D;
        pending_embeds_.insert(pending_embeds_.end(), src, src + D);
      }
      return true;
    };

    if (!stage_group(vis_embeds_f32, vis_rows, "vision") ||
        !stage_group(aud_embeds_f32, aud_rows, "audio")) {
      return false;
    }

    std::sort(pending_entries_.begin(), pending_entries_.end(),
              [](const ScatterEntry& a, const ScatterEntry& b) noexcept {
                return a.row < b.row;
              });
    pending_hidden_size_ = hidden_size;
    pending_active_ = true;
    return true;
  }

  void clear_pending_multimodal_scatter() noexcept {
    pending_entries_.clear();
    pending_embeds_.clear();
    pending_hidden_size_ = 0;
    pending_active_ = false;
  }

  // Overlays any staged rows falling inside `[chunk_off, chunk_off + chunk_len)` onto
  // `chunk_emb_f32` (`[chunk_len, hidden_size]`). Exact zero-diff no-op when no scatter is staged.
  [[nodiscard]] bool apply_chunk_scatter(
      float* chunk_emb_f32,
      int32_t chunk_off,
      int32_t chunk_len,
      int32_t total_tokens,
      int32_t hidden_size,
      std::string& err) const {
    if (!pending_active_ || pending_entries_.empty()) return true;
    if (chunk_emb_f32 == nullptr || chunk_off < 0 || chunk_len < 0 ||
        total_tokens < chunk_off + chunk_len || hidden_size != pending_hidden_size_) {
      err = "Dory2BiweaveMultimodal: invalid chunk geometry or hidden_size mismatch";
      return false;
    }
    if (pending_entries_.back().row >= total_tokens) {
      err = "Dory2BiweaveMultimodal: staged scatter row index out of sequence bounds";
      return false;
    }
    const size_t D = static_cast<size_t>(hidden_size);
    const int32_t chunk_end = chunk_off + chunk_len;
    auto it = std::lower_bound(
        pending_entries_.begin(), pending_entries_.end(), chunk_off,
        [](const ScatterEntry& e, int32_t target) noexcept { return e.row < target; });
    for (; it != pending_entries_.end() && it->row < chunk_end; ++it) {
      const int32_t local_row = it->row - chunk_off;
      std::memcpy(
          chunk_emb_f32 + static_cast<size_t>(local_row) * D,
          pending_embeds_.data() + it->embed_slot * D,
          D * sizeof(float));
    }
    return true;
  }

  // Host convenience helper matching full-sequence scatter semantics (clears pending state).
  [[nodiscard]] bool scatter_into_sequence(
      std::span<float> seq_emb_f32,
      int32_t total_tokens,
      int32_t hidden_size,
      std::string& err) {
    ScopedScatterClear guard{this};
    if (total_tokens < 0 || hidden_size <= 0 ||
        seq_emb_f32.size() != static_cast<size_t>(total_tokens) * static_cast<size_t>(hidden_size)) {
      err = "Dory2BiweaveMultimodal: invalid sequence embedding buffer geometry";
      return false;
    }
    return apply_chunk_scatter(seq_emb_f32.data(), 0, total_tokens, total_tokens, hidden_size, err);
  }

 private:
  struct ScatterEntry {
    int32_t row = 0;
    size_t embed_slot = 0;
  };

  biweave_vision::BiweaveVisionPipeline vis_{};
  biweave_audio::BiweaveAudioPipeline aud_{};
  std::vector<ScatterEntry> pending_entries_;
  std::vector<float> pending_embeds_;
  int32_t pending_hidden_size_ = 0;
  bool pending_active_ = false;
};

}  // namespace kps::keel::dory2
