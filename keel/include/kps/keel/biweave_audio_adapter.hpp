// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave v0.2.0 Track-2 Audio Projector (`audio_proj`) Loader &
// End-to-End BiweaveAudioPipeline (16 kHz PCM -> Whisper-128 log-mel -> Frozen Qwen3-ASR-1.7B
// AuT Trunk [N, 1024] -> Per-LLM audio_proj [N, llm_hidden_size]).
//
// Safetensors contract (mirrors `vision_proj` byte-for-byte with `audio_proj.` prefix):
//   - `audio_proj.fc1.weight`  : BF16 or F32 [out_dim, in_dim]   (in_dim = 1024)
//   - `audio_proj.fc1.bias`    : F32  or BF16 [out_dim]
//   - `audio_proj.fc2.weight`  : BF16 or F32 [out_dim, out_dim]
//   - `audio_proj.fc2.bias`    : F32  or BF16 [out_dim]
//   - `audio_proj.norm.gamma`  : optional F32/BF16 [out_dim]
//       * Absent  -> WeightlessRmsNorm (Muse Glimmer 1.5 H=6656, RMS=1.0, eps=1e-5)
//       * Present -> LearnedGammaRmsNorm (oss120b / Hearth H=2880, calibrated RMS)

#pragma once

#include "kps/keel/biweave_gpu_engine.hpp"
#include "kps/keel/biweave_qwen3_audio_engine.hpp"
#include "kps/keel/biweave_vision_adapter.hpp"

#include <memory>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace kps::keel::biweave_audio {

struct BiweaveAudioProjector {
  int32_t in_dim = 1024;
  int32_t out_dim = 6656;
  biweave_vision::BiweaveAdapterNormMode norm_mode =
      biweave_vision::BiweaveAdapterNormMode::WeightlessRmsNorm;
  float norm_eps = 1e-5f;

  // Row-major F32 weights: fc1_w [out_dim, in_dim], fc1_b [out_dim],
  //                        fc2_w [out_dim, out_dim], fc2_b [out_dim],
  //                        norm_gamma [out_dim] (used when LearnedGammaRmsNorm).
  std::vector<float> fc1_w;
  std::vector<float> fc1_b;
  std::vector<float> fc2_w;
  std::vector<float> fc2_b;
  std::vector<float> norm_gamma;

  void forward(
      std::span<const float> trunk_1024,
      int32_t n_tokens,
      std::vector<float>& out_hidden,
      int32_t num_threads = 0) const {
    const size_t N = static_cast<size_t>(n_tokens);
    const size_t I = static_cast<size_t>(in_dim);
    const size_t O = static_cast<size_t>(out_dim);
    out_hidden.resize(N * O);
    if (N == 0) return;

    const size_t hw = static_cast<size_t>(std::max<unsigned>(1u, std::thread::hardware_concurrency()));
    const size_t raw_nt = std::clamp<size_t>((num_threads > 0) ? static_cast<size_t>(num_threads) : hw, 1u, N);
    const size_t nt = (N * O * (I + O) < 262144u) ? 1u : raw_nt;

    auto worker = [&](size_t tid) {
      const size_t t0 = (N * tid) / nt;
      const size_t t1 = (N * (tid + 1u)) / nt;
      std::vector<float> mid(O);
      for (size_t t = t0; t < t1; ++t) {
        const float* x = trunk_1024.data() + t * I;
        for (size_t r = 0; r < O; ++r) {
          const float* wr = fc1_w.data() + r * I;
          float acc = fc1_b.empty() ? 0.0f : fc1_b[r];
          for (size_t c = 0; c < I; ++c) acc += x[c] * wr[c];
          mid[r] = gelu_exact_erf(acc);
        }
        float* y = out_hidden.data() + t * O;
        double sum_sq = 0.0;
        for (size_t r = 0; r < O; ++r) {
          const float* wr = fc2_w.data() + r * O;
          float acc = fc2_b.empty() ? 0.0f : fc2_b[r];
          for (size_t c = 0; c < O; ++c) acc += mid[c] * wr[c];
          y[r] = acc;
          sum_sq += static_cast<double>(acc) * static_cast<double>(acc);
        }
        const float inv_rms = static_cast<float>(
            1.0 / std::sqrt(sum_sq / static_cast<double>(O) + static_cast<double>(norm_eps)));
        if (norm_mode == biweave_vision::BiweaveAdapterNormMode::WeightlessRmsNorm) {
          for (size_t r = 0; r < O; ++r) y[r] *= inv_rms;
        } else {
          for (size_t r = 0; r < O; ++r) {
            const float g = (r < norm_gamma.size()) ? norm_gamma[r] : 1.0f;
            y[r] = (y[r] * inv_rms) * g;
          }
        }
      }
    };

    if (nt <= 1u) {
      worker(0);
      return;
    }
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (size_t t = 0; t < nt; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();
  }
};

[[nodiscard]] inline bool audio_projector_is_loaded(const BiweaveAudioProjector& proj) noexcept {
  return proj.in_dim > 0 && proj.out_dim > 0 &&
         proj.fc1_w.size() == static_cast<size_t>(proj.out_dim) * static_cast<size_t>(proj.in_dim) &&
         proj.fc1_b.size() == static_cast<size_t>(proj.out_dim) &&
         proj.fc2_w.size() == static_cast<size_t>(proj.out_dim) * static_cast<size_t>(proj.out_dim) &&
         proj.fc2_b.size() == static_cast<size_t>(proj.out_dim) &&
         (proj.norm_mode == biweave_vision::BiweaveAdapterNormMode::WeightlessRmsNorm ||
          proj.norm_gamma.size() == static_cast<size_t>(proj.out_dim));
}

[[nodiscard]] inline size_t audio_projector_bytes(const BiweaveAudioProjector& proj) noexcept {
  return (proj.fc1_w.size() + proj.fc1_b.size() + proj.fc2_w.size() + proj.fc2_b.size() +
          proj.norm_gamma.size()) *
         sizeof(float);
}

[[nodiscard]] inline bool load_biweave_audio_projector_safetensors(
    const std::filesystem::path& path,
    BiweaveAudioProjector& out,
    int32_t expected_in_dim,
    int32_t expected_out_dim,
    float eps,
    std::string& err) {
  MuseSafetensorsArchive archive;
  if (!archive.add_file(path, err)) return false;

  std::vector<int64_t> s1, sb1, s2, sb2, sg;
  std::vector<float> w1, b1, w2, b2, gamma;
  if (!biweave_vision::adapter_detail::read_tensor_f32(archive, "audio_proj.fc1.weight", s1, w1, err)) return false;
  if (!biweave_vision::adapter_detail::read_tensor_f32(archive, "audio_proj.fc1.bias", sb1, b1, err)) return false;
  if (!biweave_vision::adapter_detail::read_tensor_f32(archive, "audio_proj.fc2.weight", s2, w2, err)) return false;
  if (!biweave_vision::adapter_detail::read_tensor_f32(archive, "audio_proj.fc2.bias", sb2, b2, err)) return false;

  if (s1.size() != 2u || s2.size() != 2u || sb1.size() != 1u || sb2.size() != 1u) {
    err = "BiweaveAudioProjector: invalid tensor rank in safetensors";
    return false;
  }
  const int64_t od = s1[0];
  const int64_t id = s1[1];
  if (expected_in_dim > 0 && id != expected_in_dim) {
    err = "BiweaveAudioProjector: fc1 in_dim mismatch";
    return false;
  }
  if (expected_out_dim > 0 && od != expected_out_dim) {
    err = "BiweaveAudioProjector: fc1 out_dim mismatch";
    return false;
  }
  if (sb1[0] != od || s2[0] != od || s2[1] != od || sb2[0] != od) {
    err = "BiweaveAudioProjector: fc1/fc2 internal shape mismatch";
    return false;
  }

  auto mode = biweave_vision::BiweaveAdapterNormMode::WeightlessRmsNorm;
  if (archive.find("audio_proj.norm.gamma") != nullptr) {
    if (!biweave_vision::adapter_detail::read_tensor_f32(archive, "audio_proj.norm.gamma", sg, gamma, err)) {
      return false;
    }
    if (sg.size() != 1u || sg[0] != od) {
      err = "BiweaveAudioProjector: norm.gamma shape mismatch";
      return false;
    }
    mode = biweave_vision::BiweaveAdapterNormMode::LearnedGammaRmsNorm;
  }

  out = BiweaveAudioProjector{};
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

// Complete Biweave v0.2.0 Track-2 Audio Pipeline:
// 16 kHz mono PCM -> Whisper-128 log-mel -> Frozen Qwen3-ASR-1.7B AuT -> Per-LLM `audio_proj`.
class BiweaveAudioPipeline {
 public:
  [[nodiscard]] bool loaded() const noexcept { return trunk_loaded_ && audio_projector_is_loaded(proj_); }
  [[nodiscard]] int32_t text_hidden_size() const noexcept { return proj_.out_dim; }
  [[nodiscard]] size_t trunk_bytes() const noexcept { return trunk_loaded_ ? trunk_.trunk_bf16_bytes : 0u; }
  [[nodiscard]] size_t projector_bytes() const noexcept { return audio_projector_bytes(proj_); }
  [[nodiscard]] const BiweaveQwen3AudioConfig& config() const noexcept { return trunk_.cfg; }
  [[nodiscard]] const BiweaveAudioProjector& projector() const noexcept { return proj_; }
  [[nodiscard]] int32_t expected_tokens_for_pcm(size_t n_samples) const noexcept {
    return trunk_.cfg.output_tokens_for_pcm_samples(n_samples);
  }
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
      const BiweaveQwen3AudioConfig& cfg,
      std::string& err,
      const biweave_gpu::BiweaveGpuOptions& gpu_opts = []() {
        biweave_gpu::BiweaveGpuOptions o{};
        o.backend = biweave_gpu::BiweaveGpuBackend::Auto;
        o.require_gpu = false;
        return o;
      }()) {
    BiweaveQwen3AudioCpuModel next_trunk;
    if (!load_biweave_qwen3_audio_cpu_model(trunk_path, next_trunk, err, cfg)) return false;

    BiweaveAudioProjector next_proj;
    if (!load_biweave_audio_projector_safetensors(
            projector_path, next_proj, cfg.d_model, cfg.text_hidden_size, cfg.adapter_norm_eps, err)) {
      return false;
    }

    std::shared_ptr<GpuState> next_gpu;
    if (gpu_opts.backend != biweave_gpu::BiweaveGpuBackend::Cpu &&
        (biweave_gpu::has_compiled_biweave_gpu_backend() || gpu_opts.require_gpu)) {
      auto cand = std::make_shared<GpuState>();
      std::string g_err;
      const bool apply_rms = true;
      std::span<const float> gamma_sp =
          (next_proj.norm_mode == biweave_vision::BiweaveAdapterNormMode::LearnedGammaRmsNorm)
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
        err = "BiweaveAudioPipeline GPU attach failed closed: " + g_err;
        return false;
      }
    }

    trunk_ = std::move(next_trunk);
    proj_ = std::move(next_proj);
    gpu_state_ = std::move(next_gpu);
    trunk_loaded_ = true;
    return true;
  }

  bool encode_pcm_16khz(
      std::span<const float> pcm_16khz,
      std::vector<float>& out_embeds_f32,
      int32_t& out_num_tokens,
      std::string& err,
      int32_t num_threads = 0) const {
    if (!loaded()) {
      err = "BiweaveAudioPipeline: trunk + audio_proj not loaded";
      return false;
    }
    out_embeds_f32.clear();
    out_num_tokens = 0;
    if (pcm_16khz.empty()) return true;

    if (gpu_active()) {
      return gpu_state_->trunk.encode_pcm_16khz_and_project(
          pcm_16khz, gpu_state_->proj, out_embeds_f32, out_num_tokens, err, num_threads);
    }

    const auto mel = compute_whisper_log_mel_128(pcm_16khz, trunk_.cfg);
    if (mel.num_frames <= 0) {
      err = "BiweaveAudioPipeline: PCM produced zero mel frames";
      return false;
    }
    std::vector<float> trunk_1024;
    if (!biweave_qwen3_audio_forward_cpu(trunk_, mel.data, mel.num_frames, trunk_1024, out_num_tokens, err)) {
      return false;
    }
    proj_.forward(trunk_1024, out_num_tokens, out_embeds_f32, num_threads);
    return true;
  }

  bool encode_pcm_chunks(
      std::span<const std::vector<float>> chunks_16khz,
      std::vector<float>& out_embeds_f32,
      std::vector<int32_t>* out_chunk_token_counts,
      std::string& err,
      int32_t num_threads = 0) const {
    if (!loaded()) {
      err = "BiweaveAudioPipeline: trunk + audio_proj not loaded";
      return false;
    }
    out_embeds_f32.clear();
    if (out_chunk_token_counts) out_chunk_token_counts->clear();
    if (chunks_16khz.empty()) return true;

    size_t est_tokens = 0;
    for (const auto& ch : chunks_16khz) {
      if (ch.empty()) {
        err = "BiweaveAudioPipeline: audio chunk has zero PCM samples";
        return false;
      }
      est_tokens += static_cast<size_t>(expected_tokens_for_pcm(ch.size()));
    }
    out_embeds_f32.reserve(est_tokens * static_cast<size_t>(proj_.out_dim));
    if (out_chunk_token_counts) out_chunk_token_counts->reserve(chunks_16khz.size());

    std::vector<float> chunk_emb;
    for (const auto& ch : chunks_16khz) {
      int32_t n_tok = 0;
      if (!encode_pcm_16khz(ch, chunk_emb, n_tok, err, num_threads)) return false;
      if (out_chunk_token_counts) out_chunk_token_counts->push_back(n_tok);
      out_embeds_f32.insert(out_embeds_f32.end(), chunk_emb.begin(), chunk_emb.end());
    }
    return true;
  }

 private:
  struct GpuState {
    biweave_gpu::BiweaveGpuAudioExtractor trunk{};
    biweave_gpu::BiweaveGpuProjector proj{};
  };
  BiweaveQwen3AudioCpuModel trunk_{};
  BiweaveAudioProjector proj_{};
  std::shared_ptr<GpuState> gpu_state_{};
  bool trunk_loaded_ = false;
};

// Reference post-embedding audio row scatter (zero-diff invariance when `aud_rows.empty()`).
inline bool scatter_audio_rows_f32_cpu(
    std::span<float> h_f32,
    int32_t M,
    int32_t D,
    std::span<const float> aud_embeds_f32,
    std::span<const int32_t> aud_rows,
    std::string& err) {
  return biweave_vision::scatter_vision_rows_f32_cpu(h_f32, M, D, aud_embeds_f32, aud_rows, err);
}

// Reference coexisting vision + audio post-embedding scatter (zero-diff when both are empty,
// fail-closed on overlapping vision/audio row indices or out-of-bounds indices).
inline bool scatter_multimodal_rows_f32_cpu(
    std::span<float> h_f32,
    int32_t M,
    int32_t D,
    std::span<const float> vis_embeds_f32,
    std::span<const int32_t> vis_rows,
    std::span<const float> aud_embeds_f32,
    std::span<const int32_t> aud_rows,
    std::string& err) {
  if (M < 0 || D <= 0 || h_f32.size() != static_cast<size_t>(M) * static_cast<size_t>(D)) {
    err = "scatter_multimodal_rows_f32_cpu: invalid hidden buffer geometry";
    return false;
  }
  if (vis_rows.empty() && aud_rows.empty()) {
    if (!vis_embeds_f32.empty() || !aud_embeds_f32.empty()) {
      err = "scatter_multimodal_rows_f32_cpu: non-empty embeds with empty row indices";
      return false;
    }
    return true;
  }
  if (!vis_rows.empty() && !aud_rows.empty()) {
    std::unordered_set<int32_t> seen(vis_rows.begin(), vis_rows.end());
    for (int32_t r : aud_rows) {
      if (seen.count(r) != 0u) {
        err = "scatter_multimodal_rows_f32_cpu: overlapping vision and audio scatter row index";
        return false;
      }
    }
  }
  if (!biweave_vision::scatter_vision_rows_f32_cpu(h_f32, M, D, vis_embeds_f32, vis_rows, err)) {
    return false;
  }
  return biweave_vision::scatter_vision_rows_f32_cpu(h_f32, M, D, aud_embeds_f32, aud_rows, err);
}

}  // namespace kps::keel::biweave_audio
