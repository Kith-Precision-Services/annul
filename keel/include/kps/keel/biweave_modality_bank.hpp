// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave Multi-Specialist Frozen Modality Bank
// (shared-multimodal-trunk-kit schema v1.0.0, 12.5 Hz unified audio clock).
//
// Manages best-of-best frozen specialist trunks independently of per-LLM adapters:
//   - vision.primary.qwen4_vit      (Qwen4-35B-A3B ViT, 32 px/tok, Conv2d/Conv3d, 4608-d)
//   - vision.specialist.doc_ocr     (Optional high-density OCR/layout ViT slot)
//   - hearing.primary.qwen3_aut     (Qwen3-ASR-1.7B 12.5 Hz AuT, 104 tok / 8.0s, 1024-d)
//   - hearing.specialist.ast_events (AstAudioTagger 527 AudioSet classes + is_pure_speech_only gate)
//   - hearing.swap.voxtral_rt       (Optional 12.5 Hz strictly causal 3+ hr live-stream slot, 1280-d)
//   - speech.primary.qwen3_tts      (Optional 12.5 Hz Track-3 interactive voice sidecar slot)
//   - speech.swap.voxcpm2           (Optional 48 kHz studio speech sidecar slot)
// Plus tenant-isolated MediaEmbeddingLruCache and Dory2 radial gamma_rms fail-closed validation.

#pragma once

#include "kps/keel/ast_audio_tagger.hpp"
#include "kps/keel/biweave_audio_adapter.hpp"
#include "kps/keel/biweave_vision_adapter.hpp"
#include "kps/keel/gemma4_mm_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <list>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kps::keel::biweave {

// Empirical Dory2 (Tetractys v4) embed_tokens.weight RMS = 0.019915 (p50 = 0.020216).
// Trap #4 fail-closed radial guard: rejects WeightlessRmsNorm (RMS=1.0, 2,500x L2 power shock
// into GDP conv1d / un-normed embedding streams) as well as zeroed/NaN/exploded gamma vectors
// before serving a single request.
inline constexpr float kDory2GammaRmsMin = 0.005f;
inline constexpr float kDory2GammaRmsMax = 0.150f;
// Empirical gpt-oss-120b (Hearth) token_embd.weight Q8_0 RMS across vocab slices 0..101000:
//   mean = 1.754, p50 = 1.747, p10 = 1.554, p90 = 2.051 (raw un-normed embed_q8 into layer 0).
// Guard window [0.020f, 4.000f] accepts empirically calibrated ~1.75 projectors while still
// rejecting WeightlessRmsNorm, zeroed, NaN, and exploded gamma vectors fail-closed.
inline constexpr float kOss120bEmbedRmsGammaInit = 1.750f;
inline constexpr float kOss120bGammaRmsMin = 0.020f;
inline constexpr float kOss120bGammaRmsMax = 4.000f;
inline constexpr float kMistralNanoEmbedRmsGammaInit = 0.040f;
inline constexpr float kMistralNanoGammaRmsMin = 0.005f;
inline constexpr float kMistralNanoGammaRmsMax = 0.250f;
inline constexpr float kMuseGlimmer15EmbedRmsGammaInit = 1.000f;
inline constexpr float kMuseGlimmer15GammaRmsMin = 0.250f;
inline constexpr float kMuseGlimmer15GammaRmsMax = 4.000f;

struct RadialGammaGuard {
  float min_rms = kDory2GammaRmsMin;
  float max_rms = kDory2GammaRmsMax;
  float nominal_gamma = 0.020f;
  const char* target_name = "Dory2";

  [[nodiscard]] static constexpr RadialGammaGuard ForDory2() noexcept {
    return RadialGammaGuard{kDory2GammaRmsMin, kDory2GammaRmsMax, 0.020f, "Dory2"};
  }
  [[nodiscard]] static constexpr RadialGammaGuard ForOss120b() noexcept {
    return RadialGammaGuard{
        kOss120bGammaRmsMin, kOss120bGammaRmsMax, kOss120bEmbedRmsGammaInit, "oss120b"};
  }
  [[nodiscard]] static constexpr RadialGammaGuard ForMistralNano() noexcept {
    return RadialGammaGuard{
        kMistralNanoGammaRmsMin, kMistralNanoGammaRmsMax, kMistralNanoEmbedRmsGammaInit,
        "MistralNano"};
  }
  [[nodiscard]] static constexpr RadialGammaGuard ForMuseGlimmer15() noexcept {
    return RadialGammaGuard{
        kMuseGlimmer15GammaRmsMin, kMuseGlimmer15GammaRmsMax, kMuseGlimmer15EmbedRmsGammaInit,
        "MuseGlimmer15"};
  }
  // Canonical NemoChonk-Nano-95B-A7B alias: covers both measured token_embd Q8_0 RMS (~0.019)
  // and native Pixtral vision adapter RMS (~0.066) inside [0.005, 0.250].
  [[nodiscard]] static constexpr RadialGammaGuard ForNemoChonkNano() noexcept {
    return ForMistralNano();
  }
};

enum class ModalitySlotId : uint8_t {
  VisionPrimaryQwen4Vit = 0,
  VisionSpecialistDocOcr = 1,
  HearingPrimaryQwen3Aut = 2,
  HearingSpecialistAstEvents = 3,
  HearingSwapVoxtralRt = 4,
  SpeechPrimaryQwen3Tts = 5,
  SpeechSwapVoxCpm2 = 6,
};

[[nodiscard]] inline std::string_view modality_slot_name(ModalitySlotId id) noexcept {
  switch (id) {
    case ModalitySlotId::VisionPrimaryQwen4Vit: return "vision.primary.qwen4_vit";
    case ModalitySlotId::VisionSpecialistDocOcr: return "vision.specialist.doc_ocr";
    case ModalitySlotId::HearingPrimaryQwen3Aut: return "hearing.primary.qwen3_aut";
    case ModalitySlotId::HearingSpecialistAstEvents: return "hearing.specialist.ast_events";
    case ModalitySlotId::HearingSwapVoxtralRt: return "hearing.swap.voxtral_rt";
    case ModalitySlotId::SpeechPrimaryQwen3Tts: return "speech.primary.qwen3_tts";
    case ModalitySlotId::SpeechSwapVoxCpm2: return "speech.swap.voxcpm2";
  }
  return "unknown";
}

struct ModalitySlotDescriptor {
  ModalitySlotId id = ModalitySlotId::VisionPrimaryQwen4Vit;
  std::string canonical_name;
  std::string license;
  double clock_hz = 0.0;
  int32_t pre_adapter_dim = 0;
  bool loaded = false;
  std::string trunk_path;
  std::string projector_path;
  size_t weights_bytes = 0;
  float calibrated_gamma_rms = 0.0f;
  std::string note;
};

// Fail-closed Trap #4 radial energy validator shared across un-normed embedding hosts
// (Dory2ForCausalLM, Hearth / oss120b, Mistral / Nano Nemochonk).
[[nodiscard]] inline bool validate_projector_gamma_rms(
    biweave_vision::BiweaveAdapterNormMode norm_mode,
    std::span<const float> norm_gamma,
    const char* label,
    const RadialGammaGuard& guard,
    float& out_gamma_rms,
    std::string& err) {
  out_gamma_rms = 0.0f;
  const std::string target = (guard.target_name != nullptr) ? guard.target_name : "LLM";
  if (norm_mode != biweave_vision::BiweaveAdapterNormMode::LearnedGammaRmsNorm ||
      norm_gamma.empty()) {
    err = std::string(label) + ": " + target +
          " requires LearnedGammaRmsNorm (*.norm.gamma tensor calibrated to ~" +
          std::to_string(guard.nominal_gamma) +
          "); refusing WeightlessRmsNorm (RMS=1.0) projector to prevent radial power shock";
    return false;
  }
  double sum_sq = 0.0;
  for (float g : norm_gamma) {
    if (!std::isfinite(g)) {
      err = std::string(label) + ": non-finite value in norm.gamma";
      return false;
    }
    sum_sq += static_cast<double>(g) * static_cast<double>(g);
  }
  const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(norm_gamma.size())));
  out_gamma_rms = rms;
  if (!std::isfinite(rms) || rms < guard.min_rms || rms > guard.max_rms) {
    err = std::string(label) + ": " + target + " projector gamma_rms=" + std::to_string(rms) +
          " outside safe calibrated window [" + std::to_string(guard.min_rms) + ", " +
          std::to_string(guard.max_rms) + "] (expected ~" + std::to_string(guard.nominal_gamma) +
          ")";
    return false;
  }
  return true;
}

// Fail-closed Trap #4 radial energy validator for Dory2ForCausalLM projectors.
[[nodiscard]] inline bool validate_dory2_projector_gamma_rms(
    biweave_vision::BiweaveAdapterNormMode norm_mode,
    std::span<const float> norm_gamma,
    const char* label,
    float& out_gamma_rms,
    std::string& err) {
  return validate_projector_gamma_rms(
      norm_mode, norm_gamma, label, RadialGammaGuard::ForDory2(), out_gamma_rms, err);
}

// Zero-diff disjoint multimodal row-override table shared across Dory2, Hearth, and Nemochonk.
// When `active() == false` (no media staged), every scatter call is a guaranteed 0.0-ULP no-op.
class BiweaveEmbedOverrides {
 public:
  struct ScopedClear {
    BiweaveEmbedOverrides* owner = nullptr;
    ~ScopedClear() {
      if (owner != nullptr) owner->clear();
    }
  };

  [[nodiscard]] bool active() const noexcept { return active_ && !entries_.empty(); }
  [[nodiscard]] size_t count() const noexcept { return active_ ? entries_.size() : 0u; }
  [[nodiscard]] int32_t hidden_size() const noexcept { return active_ ? hidden_size_ : 0; }

  void clear() noexcept {
    entries_.clear();
    embeds_.clear();
    hidden_size_ = 0;
    active_ = false;
  }

  // Stage vision and/or audio `[hidden_size]` FP32 rows. Passing empty spans clears state.
  // Fails closed on negative indices, size mismatch, or duplicate/overlapping row indices.
  [[nodiscard]] bool stage(
      std::span<const float> vis_embeds_f32,
      std::span<const int32_t> vis_rows,
      std::span<const float> aud_embeds_f32,
      std::span<const int32_t> aud_rows,
      int32_t hidden_size,
      std::string& err) {
    clear();
    if (vis_rows.empty() && aud_rows.empty()) {
      if (!vis_embeds_f32.empty() || !aud_embeds_f32.empty()) {
        err = "BiweaveEmbedOverrides: non-empty embeds with empty row indices";
        return false;
      }
      return true;
    }
    if (hidden_size <= 0) {
      err = "BiweaveEmbedOverrides: invalid hidden_size";
      return false;
    }
    const size_t D = static_cast<size_t>(hidden_size);
    if (vis_embeds_f32.size() != vis_rows.size() * D) {
      err = "BiweaveEmbedOverrides: vision embedding size mismatch";
      return false;
    }
    if (aud_embeds_f32.size() != aud_rows.size() * D) {
      err = "BiweaveEmbedOverrides: audio embedding size mismatch";
      return false;
    }

    const size_t total_rows = vis_rows.size() + aud_rows.size();
    std::unordered_set<int32_t> seen;
    seen.reserve(total_rows * 2u);
    entries_.reserve(total_rows);
    embeds_.reserve(total_rows * D);

    auto stage_group = [&](std::span<const float> embs, std::span<const int32_t> rows,
                           const char* label) -> bool {
      for (size_t i = 0; i < rows.size(); ++i) {
        const int32_t r = rows[i];
        if (r < 0) {
          err = std::string("BiweaveEmbedOverrides: negative ") + label + " row index";
          clear();
          return false;
        }
        if (!seen.insert(r).second) {
          err = "BiweaveEmbedOverrides: duplicate or overlapping multimodal scatter row index";
          clear();
          return false;
        }
        const size_t slot_idx = entries_.size();
        entries_.push_back(Entry{r, slot_idx});
        const float* src = embs.data() + i * D;
        embeds_.insert(embeds_.end(), src, src + D);
      }
      return true;
    };

    if (!stage_group(vis_embeds_f32, vis_rows, "vision") ||
        !stage_group(aud_embeds_f32, aud_rows, "audio")) {
      return false;
    }

    std::sort(entries_.begin(), entries_.end(),
              [](const Entry& a, const Entry& b) noexcept { return a.row < b.row; });
    hidden_size_ = hidden_size;
    active_ = true;
    return true;
  }

  [[nodiscard]] bool validate_bounds(int32_t total_tokens, std::string& err) const {
    if (!active_ || entries_.empty()) return true;
    if (total_tokens <= 0 || entries_.back().row >= total_tokens) {
      err = "BiweaveEmbedOverrides: staged scatter row index out of sequence bounds";
      return false;
    }
    return true;
  }

  // Overlays any staged rows in `[chunk_off, chunk_off + chunk_len)` onto `chunk_emb_f32`.
  // Exact 0.0-ULP no-op when `!active()`.
  [[nodiscard]] bool apply_chunk(
      float* chunk_emb_f32,
      int32_t chunk_off,
      int32_t chunk_len,
      int32_t total_tokens,
      int32_t hidden_size,
      std::string& err) const {
    if (!active_ || entries_.empty()) return true;
    if (chunk_emb_f32 == nullptr || chunk_off < 0 || chunk_len < 0 ||
        total_tokens < chunk_off + chunk_len || hidden_size != hidden_size_) {
      err = "BiweaveEmbedOverrides: invalid chunk geometry or hidden_size mismatch";
      return false;
    }
    if (!validate_bounds(total_tokens, err)) return false;
    const size_t D = static_cast<size_t>(hidden_size);
    const int32_t chunk_end = chunk_off + chunk_len;
    auto it = std::lower_bound(
        entries_.begin(), entries_.end(), chunk_off,
        [](const Entry& e, int32_t target) noexcept { return e.row < target; });
    for (; it != entries_.end() && it->row < chunk_end; ++it) {
      const int32_t local_row = it->row - chunk_off;
      std::memcpy(
          chunk_emb_f32 + static_cast<size_t>(local_row) * D,
          embeds_.data() + it->embed_slot * D,
          D * sizeof(float));
    }
    return true;
  }

  // Extract contiguous chunk-local `(local_rows, embeds)` arrays for GPU scatter kernels.
  [[nodiscard]] bool slice_chunk(
      int32_t chunk_off,
      int32_t chunk_len,
      int32_t total_tokens,
      std::vector<int32_t>& out_local_rows,
      std::vector<float>& out_embeds,
      std::string& err) const {
    out_local_rows.clear();
    out_embeds.clear();
    if (!active_ || entries_.empty()) return true;
    if (chunk_off < 0 || chunk_len < 0 || total_tokens < chunk_off + chunk_len) {
      err = "BiweaveEmbedOverrides: invalid chunk slice geometry";
      return false;
    }
    if (!validate_bounds(total_tokens, err)) return false;
    const size_t D = static_cast<size_t>(hidden_size_);
    const int32_t chunk_end = chunk_off + chunk_len;
    auto it = std::lower_bound(
        entries_.begin(), entries_.end(), chunk_off,
        [](const Entry& e, int32_t target) noexcept { return e.row < target; });
    for (; it != entries_.end() && it->row < chunk_end; ++it) {
      out_local_rows.push_back(it->row - chunk_off);
      const float* src = embeds_.data() + it->embed_slot * D;
      out_embeds.insert(out_embeds.end(), src, src + D);
    }
    return true;
  }

  // Materialize all staged rows in ascending row order as contiguous `(rows, embeds)` buffers.
  void materialize_contiguous(
      std::vector<int32_t>& out_rows,
      std::vector<float>& out_embeds) const {
    out_rows.clear();
    out_embeds.clear();
    if (!active_ || entries_.empty() || hidden_size_ <= 0) return;
    const size_t D = static_cast<size_t>(hidden_size_);
    out_rows.reserve(entries_.size());
    out_embeds.reserve(entries_.size() * D);
    for (const auto& e : entries_) {
      out_rows.push_back(e.row);
      const float* src = embeds_.data() + e.embed_slot * D;
      out_embeds.insert(out_embeds.end(), src, src + D);
    }
  }

  // Full-sequence scatter convenience (clears pending state on return, including on error).
  [[nodiscard]] bool scatter_into_sequence(
      std::span<float> seq_emb_f32,
      int32_t total_tokens,
      int32_t hidden_size,
      std::string& err) {
    ScopedClear guard{this};
    if (total_tokens < 0 || hidden_size <= 0 ||
        seq_emb_f32.size() != static_cast<size_t>(total_tokens) * static_cast<size_t>(hidden_size)) {
      err = "BiweaveEmbedOverrides: invalid sequence embedding buffer geometry";
      return false;
    }
    return apply_chunk(seq_emb_f32.data(), 0, total_tokens, total_tokens, hidden_size, err);
  }

 private:
  struct Entry {
    int32_t row = 0;
    size_t embed_slot = 0;
  };

  std::vector<Entry> entries_;
  std::vector<float> embeds_;
  int32_t hidden_size_ = 0;
  bool active_ = false;
};

// Shared `/health` readiness descriptor composed across Dory2, Hearth, Nemochonk, and Muse servers.
struct BiweaveHealthStatus {
  bool vision_ready = false;
  bool audio_ready = false;
  bool ast_audio_tagger_ready = false;
  bool tts_ready = false;
  std::string tts_backend = "qwen3_tts_12hz";
  size_t vision_host_weights_bytes = 0u;
  size_t audio_host_weights_bytes = 0u;
  std::string vision_backend = "none";
  std::string audio_backend = "none";
  bool vision_gpu_active = false;
  bool audio_gpu_active = false;
  bool ast_gpu_active = false;
  uint64_t vision_graph_captures = 0u;
  uint64_t vision_graph_hits = 0u;
  uint64_t audio_graph_captures = 0u;
  uint64_t audio_graph_hits = 0u;
  std::string audio_event_model;

  [[nodiscard]] bool voice_loop_ready() const noexcept { return audio_ready && tts_ready; }
};

inline void append_biweave_health_json_fields(
    std::string& out,
    const BiweaveHealthStatus& st) {
  auto append_escaped = [&](std::string_view s) {
    for (char c : s) {
      if (c == '"' || c == '\\') out.push_back('\\');
      out.push_back(c);
    }
  };
  out += ",\"biweave_vision_ready\":";
  out += st.vision_ready ? "true" : "false";
  out += ",\"biweave_vision_backend\":\"";
  append_escaped(st.vision_backend);
  out += "\"";
  out += ",\"biweave_vision_gpu_active\":";
  out += st.vision_gpu_active ? "true" : "false";
  out += ",\"biweave_vision_graph_captures\":" + std::to_string(st.vision_graph_captures);
  out += ",\"biweave_vision_graph_hits\":" + std::to_string(st.vision_graph_hits);
  out += ",\"biweave_audio_ready\":";
  out += st.audio_ready ? "true" : "false";
  out += ",\"biweave_audio_backend\":\"";
  append_escaped(st.audio_backend);
  out += "\"";
  out += ",\"biweave_audio_gpu_active\":";
  out += st.audio_gpu_active ? "true" : "false";
  out += ",\"biweave_audio_graph_captures\":" + std::to_string(st.audio_graph_captures);
  out += ",\"biweave_audio_graph_hits\":" + std::to_string(st.audio_graph_hits);
  out += ",\"ast_audio_tagger_ready\":";
  out += st.ast_audio_tagger_ready ? "true" : "false";
  out += ",\"ast_gpu_active\":";
  out += st.ast_gpu_active ? "true" : "false";
  if (!st.audio_event_model.empty()) {
    out += ",\"audio_event_model\":\"";
    append_escaped(st.audio_event_model);
    out += "\"";
  }
  out += ",\"biweave_tts_ready\":";
  out += st.tts_ready ? "true" : "false";
  out += ",\"biweave_voice_loop_ready\":";
  out += st.voice_loop_ready() ? "true" : "false";
  out += ",\"biweave_tts_backend\":\"";
  append_escaped(st.tts_backend);
  out += "\"";
  out += ",\"vision_host_weights_bytes\":" + std::to_string(st.vision_host_weights_bytes);
  out += ",\"audio_host_weights_bytes\":" + std::to_string(st.audio_host_weights_bytes);
}

class BiweaveModalityBank {
 public:
  explicit BiweaveModalityBank(
      size_t embed_lru_max_bytes = 256u * 1024u * 1024u,
      size_t embed_lru_max_entries = 256u,
      size_t ast_lru_max_entries = 256u)
      : embed_lru_(embed_lru_max_bytes, embed_lru_max_entries),
        ast_lru_max_entries_(ast_lru_max_entries) {
    init_default_slot_descriptors();
  }

  static biweave_gpu::BiweaveGpuOptions default_auto_gpu_opts() noexcept {
    biweave_gpu::BiweaveGpuOptions o{};
    o.backend = biweave_gpu::BiweaveGpuBackend::Auto;
    o.require_gpu = false;
    return o;
  }

  void clear_pipelines() noexcept {
    vis_primary_ = {};
    vis_specialist_ = {};
    aud_primary_ = {};
    ast_tagger_.unload();
    slot_ref(ModalitySlotId::VisionPrimaryQwen4Vit).loaded = false;
    slot_ref(ModalitySlotId::VisionSpecialistDocOcr).loaded = false;
    slot_ref(ModalitySlotId::HearingPrimaryQwen3Aut).loaded = false;
    slot_ref(ModalitySlotId::HearingSpecialistAstEvents).loaded = false;
  }

  // ---- Primary Vision (vision.primary.qwen4_vit) ----
  [[nodiscard]] bool load_vision_primary(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      const biweave_vision::BiweaveQwen4VisionConfig& cfg,
      int32_t max_image_tokens,
      std::optional<RadialGammaGuard> gamma_guard,
      std::string& err,
      const biweave_gpu::BiweaveGpuOptions& gpu_opts = default_auto_gpu_opts()) {
    biweave_vision::BiweaveVisionPipeline candidate;
    if (!candidate.load(trunk_path, projector_path, cfg, max_image_tokens, err, gpu_opts)) {
      return false;
    }
    float g_rms = 0.0f;
    if (gamma_guard.has_value()) {
      if (!validate_projector_gamma_rms(
              candidate.projector().norm_mode, candidate.projector().norm_gamma,
              "vision.primary.qwen4_vit", *gamma_guard, g_rms, err)) {
        return false;
      }
    }
    vis_primary_ = std::move(candidate);
    vis_primary_proj_sha_ = hash_path_and_bytes(trunk_path, projector_path, vis_primary_.projector_bytes());
    auto& d = slot_ref(ModalitySlotId::VisionPrimaryQwen4Vit);
    d.loaded = true;
    d.trunk_path = trunk_path.string();
    d.projector_path = projector_path.string();
    d.weights_bytes = vis_primary_.trunk_bytes() + vis_primary_.projector_bytes();
    d.calibrated_gamma_rms = g_rms;
    return true;
  }

  [[nodiscard]] bool load_vision_primary(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      const biweave_vision::BiweaveQwen4VisionConfig& cfg,
      int32_t max_image_tokens,
      bool enforce_dory2_gamma_guard,
      std::string& err,
      const biweave_gpu::BiweaveGpuOptions& gpu_opts = default_auto_gpu_opts()) {
    return load_vision_primary(
        trunk_path, projector_path, cfg, max_image_tokens,
        enforce_dory2_gamma_guard ? std::optional<RadialGammaGuard>(RadialGammaGuard::ForDory2())
                                  : std::nullopt,
        err, gpu_opts);
  }

  // ---- Optional Vision Specialist (vision.specialist.doc_ocr) ----
  [[nodiscard]] bool load_vision_specialist(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      const biweave_vision::BiweaveQwen4VisionConfig& cfg,
      int32_t max_image_tokens,
      std::optional<RadialGammaGuard> gamma_guard,
      std::string& err) {
    biweave_vision::BiweaveVisionPipeline candidate;
    if (!candidate.load(trunk_path, projector_path, cfg, max_image_tokens, err)) {
      return false;
    }
    float g_rms = 0.0f;
    if (gamma_guard.has_value()) {
      if (!validate_projector_gamma_rms(
              candidate.projector().norm_mode, candidate.projector().norm_gamma,
              "vision.specialist.doc_ocr", *gamma_guard, g_rms, err)) {
        return false;
      }
    }
    vis_specialist_ = std::move(candidate);
    vis_specialist_proj_sha_ = hash_path_and_bytes(trunk_path, projector_path, vis_specialist_.projector_bytes());
    auto& d = slot_ref(ModalitySlotId::VisionSpecialistDocOcr);
    d.loaded = true;
    d.trunk_path = trunk_path.string();
    d.projector_path = projector_path.string();
    d.weights_bytes = vis_specialist_.trunk_bytes() + vis_specialist_.projector_bytes();
    d.calibrated_gamma_rms = g_rms;
    return true;
  }

  [[nodiscard]] bool load_vision_specialist(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      const biweave_vision::BiweaveQwen4VisionConfig& cfg,
      int32_t max_image_tokens,
      bool enforce_dory2_gamma_guard,
      std::string& err) {
    return load_vision_specialist(
        trunk_path, projector_path, cfg, max_image_tokens,
        enforce_dory2_gamma_guard ? std::optional<RadialGammaGuard>(RadialGammaGuard::ForDory2())
                                  : std::nullopt,
        err);
  }

  // ---- Primary Hearing (hearing.primary.qwen3_aut, 12.5 Hz) ----
  [[nodiscard]] bool load_hearing_primary(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      const biweave_audio::BiweaveQwen3AudioConfig& cfg,
      std::optional<RadialGammaGuard> gamma_guard,
      std::string& err,
      const biweave_gpu::BiweaveGpuOptions& gpu_opts = default_auto_gpu_opts()) {
    biweave_audio::BiweaveAudioPipeline candidate;
    if (!candidate.load(trunk_path, projector_path, cfg, err, gpu_opts)) {
      return false;
    }
    float g_rms = 0.0f;
    if (gamma_guard.has_value()) {
      if (!validate_projector_gamma_rms(
              candidate.projector().norm_mode, candidate.projector().norm_gamma,
              "hearing.primary.qwen3_aut", *gamma_guard, g_rms, err)) {
        return false;
      }
    }
    aud_primary_ = std::move(candidate);
    aud_primary_proj_sha_ = hash_path_and_bytes(trunk_path, projector_path, aud_primary_.projector_bytes());
    auto& d = slot_ref(ModalitySlotId::HearingPrimaryQwen3Aut);
    d.loaded = true;
    d.trunk_path = trunk_path.string();
    d.projector_path = projector_path.string();
    d.weights_bytes = aud_primary_.trunk_bytes() + aud_primary_.projector_bytes();
    d.calibrated_gamma_rms = g_rms;
    return true;
  }

  [[nodiscard]] bool load_hearing_primary(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      const biweave_audio::BiweaveQwen3AudioConfig& cfg,
      bool enforce_dory2_gamma_guard,
      std::string& err,
      const biweave_gpu::BiweaveGpuOptions& gpu_opts = default_auto_gpu_opts()) {
    return load_hearing_primary(
        trunk_path, projector_path, cfg,
        enforce_dory2_gamma_guard ? std::optional<RadialGammaGuard>(RadialGammaGuard::ForDory2())
                                  : std::nullopt,
        err, gpu_opts);
  }

  // ---- Hearing Specialist #2 (hearing.specialist.ast_events) ----
  [[nodiscard]] bool load_ast_audio_tagger(
      const std::filesystem::path& model_dir,
      std::string& err,
      const biweave_gpu::BiweaveGpuOptions& gpu_opts = default_auto_gpu_opts()) {
    if (!ast_tagger_.load(model_dir, err, gpu_opts)) {
      return false;
    }
    auto& d = slot_ref(ModalitySlotId::HearingSpecialistAstEvents);
    d.loaded = true;
    d.trunk_path = model_dir.string();
    if (ast_tagger_.is_ced()) {
      d.license = "Apache-2.0";
      d.note = "CED 5.5M 527-class AudioSet (Apache-2.0), 5.0s windows + is_pure_speech_only gate";
    }
    return true;
  }

  // ---- External / Swap / Sidecar Slot Registration (Voxtral-RT, Qwen3-TTS-12Hz, VoxCPM2) ----
  void register_external_slot(
      ModalitySlotId id,
      std::string trunk_path,
      std::string projector_path,
      size_t weights_bytes = 0,
      std::string note = {}) {
    auto& d = slot_ref(id);
    d.loaded = true;
    d.trunk_path = std::move(trunk_path);
    d.projector_path = std::move(projector_path);
    d.weights_bytes = weights_bytes;
    if (!note.empty()) d.note = std::move(note);
  }

  // ---- Introspection ----
  [[nodiscard]] bool has_vision_primary() const noexcept { return vis_primary_.loaded(); }
  [[nodiscard]] bool has_vision_specialist() const noexcept { return vis_specialist_.loaded(); }
  [[nodiscard]] bool has_hearing_primary() const noexcept { return aud_primary_.loaded(); }
  [[nodiscard]] bool has_ast_tagger() const noexcept { return ast_tagger_.loaded(); }
  [[nodiscard]] bool vision_gpu_active() const noexcept { return vis_primary_.gpu_active(); }
  [[nodiscard]] bool hearing_gpu_active() const noexcept { return aud_primary_.gpu_active(); }
  [[nodiscard]] bool ast_gpu_active() const noexcept { return ast_tagger_.gpu_active(); }
  [[nodiscard]] uint64_t vision_graph_hits() const noexcept { return vis_primary_.trunk_graph_hits(); }
  [[nodiscard]] uint64_t vision_graph_captures() const noexcept { return vis_primary_.trunk_graph_captures(); }
  [[nodiscard]] uint64_t hearing_graph_hits() const noexcept { return aud_primary_.trunk_graph_hits(); }
  [[nodiscard]] uint64_t hearing_graph_captures() const noexcept { return aud_primary_.trunk_graph_captures(); }
  [[nodiscard]] const char* vision_primary_backend_name() const noexcept {
    return vis_primary_.loaded() ? vis_primary_.active_backend_name() : "none";
  }
  [[nodiscard]] const char* hearing_primary_backend_name() const noexcept {
    return aud_primary_.loaded() ? aud_primary_.active_backend_name() : "none";
  }
  [[nodiscard]] std::string audio_event_model_name() const {
    return ast_tagger_.loaded() ? ast_tagger_.model_name() : std::string{};
  }
  [[nodiscard]] std::string audio_event_model_sha256_prefix(size_t n = 16u) const {
    return ast_tagger_.loaded() ? ast_tagger_.weights_sha256_prefix(n) : std::string{};
  }
  [[nodiscard]] bool is_slot_loaded(ModalitySlotId id) const noexcept {
    return slots_[static_cast<size_t>(id)].loaded;
  }
  [[nodiscard]] const ModalitySlotDescriptor& slot(ModalitySlotId id) const noexcept {
    return slots_[static_cast<size_t>(id)];
  }
  [[nodiscard]] const std::array<ModalitySlotDescriptor, 7>& list_slots() const noexcept {
    return slots_;
  }
  [[nodiscard]] const biweave_vision::BiweaveVisionPipeline& vision_primary() const noexcept {
    return vis_primary_;
  }
  [[nodiscard]] const biweave_vision::BiweaveVisionPipeline& vision_specialist() const noexcept {
    return vis_specialist_;
  }
  [[nodiscard]] const biweave_audio::BiweaveAudioPipeline& hearing_primary() const noexcept {
    return aud_primary_;
  }
  [[nodiscard]] const ast::AstAudioTagger& ast_tagger() const noexcept {
    return ast_tagger_.cpu_tagger();
  }
  [[nodiscard]] const biweave_gpu::BiweaveGpuAstTagger& gpu_ast_tagger() const noexcept {
    return ast_tagger_;
  }

  // ---- Tenant-Isolated MediaEmbeddingLruCache Access ----
  [[nodiscard]] static std::array<uint8_t, 32> make_scoped_params_sha(
      ModalitySlotId slot_id,
      const std::array<uint8_t, 32>& proj_sha,
      uint32_t param0,
      uint32_t param1,
      std::string_view scope_id) {
    gemma4::Sha256Hasher h;
    h.update_str("biweave_lru_v1");
    h.update_u8(static_cast<uint8_t>(slot_id));
    h.update(proj_sha);
    h.update_u32_le(param0);
    h.update_u32_le(param1);
    h.update_u64_le(static_cast<uint64_t>(scope_id.size()));
    h.update_str(scope_id);
    return h.finalize();
  }

  [[nodiscard]] bool encode_vision_clip_cached(
      const biweave_vision::PreprocessedBiweaveClip& clip,
      std::string_view scope_id,
      bool use_specialist,
      std::vector<float>& out_embeds_f32,
      std::string& err) const {
    const bool specialist_active = use_specialist && vis_specialist_.loaded();
    const auto& pipe = specialist_active ? vis_specialist_ : vis_primary_;
    const auto slot_id = specialist_active
                             ? ModalitySlotId::VisionSpecialistDocOcr
                             : ModalitySlotId::VisionPrimaryQwen4Vit;
    const auto& psha = specialist_active ? vis_specialist_proj_sha_ : vis_primary_proj_sha_;

    gemma4::Sha256Hasher ch;
    ch.update_str("biweave_clip_content_v1");
    ch.update_u64_le(clip.content_hash);
    ch.update_u32_le(static_cast<uint32_t>(clip.grid_t));
    ch.update_u32_le(static_cast<uint32_t>(clip.grid_h));
    ch.update_u32_le(static_cast<uint32_t>(clip.grid_w));
    const auto content_sha = ch.finalize();
    const auto params_sha = make_scoped_params_sha(
        slot_id, psha, static_cast<uint32_t>(clip.num_merged_tokens),
        static_cast<uint32_t>(pipe.config().text_hidden_size), scope_id);

    uint32_t cached_toks = 0u;
    if (embed_lru_.get(gemma4::MediaKind::Image, content_sha, params_sha, out_embeds_f32, cached_toks)) {
      lru_hits_.fetch_add(1u, std::memory_order_relaxed);
      return true;
    }
    lru_misses_.fetch_add(1u, std::memory_order_relaxed);
    std::array<biweave_vision::PreprocessedBiweaveClip, 1> arr = {clip};
    if (!pipe.encode_clips(arr, out_embeds_f32, err)) return false;
    embed_lru_.put(gemma4::MediaKind::Image, content_sha, params_sha,
                   static_cast<uint32_t>(clip.num_merged_tokens), out_embeds_f32);
    return true;
  }

  // Zero-CPU raw RGB image ingest: skips CPU PreprocessedBiweaveClip and runs resize+patchify+ViT+proj on GPU.
  [[nodiscard]] bool encode_vision_rgb_cached(
      const gemma4::ImageBuffer& img,
      const std::array<uint8_t, 32>& content_sha,
      std::string_view scope_id,
      bool use_specialist,
      std::vector<float>& out_embeds_f32,
      int32_t& out_num_tokens,
      std::string& err) const {
    const bool specialist_active = use_specialist && vis_specialist_.loaded();
    const auto& pipe = specialist_active ? vis_specialist_ : vis_primary_;
    const auto slot_id = specialist_active
                             ? ModalitySlotId::VisionSpecialistDocOcr
                             : ModalitySlotId::VisionPrimaryQwen4Vit;
    const auto& psha = specialist_active ? vis_specialist_proj_sha_ : vis_primary_proj_sha_;
    const auto params_sha = make_scoped_params_sha(
        slot_id, psha, static_cast<uint32_t>(pipe.max_image_tokens()),
        static_cast<uint32_t>(pipe.config().text_hidden_size), scope_id);

    uint32_t cached_toks = 0u;
    if (embed_lru_.get(gemma4::MediaKind::Image, content_sha, params_sha, out_embeds_f32, cached_toks)) {
      out_num_tokens = static_cast<int32_t>(cached_toks);
      lru_hits_.fetch_add(1u, std::memory_order_relaxed);
      return true;
    }
    lru_misses_.fetch_add(1u, std::memory_order_relaxed);
    if (!pipe.encode_image_rgb(img, out_embeds_f32, out_num_tokens, err)) return false;
    embed_lru_.put(gemma4::MediaKind::Image, content_sha, params_sha,
                   static_cast<uint32_t>(out_num_tokens), out_embeds_f32);
    return true;
  }

  [[nodiscard]] bool encode_audio_chunk_cached(
      std::span<const float> pcm_16khz,
      const std::array<uint8_t, 32>& content_sha,
      std::string_view scope_id,
      std::vector<float>& out_embeds_f32,
      int32_t& out_num_tokens,
      std::string& err) const {
    const auto params_sha = make_scoped_params_sha(
        ModalitySlotId::HearingPrimaryQwen3Aut, aud_primary_proj_sha_,
        static_cast<uint32_t>(pcm_16khz.size()),
        static_cast<uint32_t>(aud_primary_.config().text_hidden_size), scope_id);
    uint32_t cached_toks = 0u;
    if (embed_lru_.get(gemma4::MediaKind::Audio, content_sha, params_sha, out_embeds_f32, cached_toks)) {
      out_num_tokens = static_cast<int32_t>(cached_toks);
      lru_hits_.fetch_add(1u, std::memory_order_relaxed);
      return true;
    }
    lru_misses_.fetch_add(1u, std::memory_order_relaxed);
    if (!aud_primary_.encode_pcm_16khz(pcm_16khz, out_embeds_f32, out_num_tokens, err)) {
      return false;
    }
    embed_lru_.put(gemma4::MediaKind::Audio, content_sha, params_sha,
                   static_cast<uint32_t>(out_num_tokens), out_embeds_f32);
    return true;
  }

  [[nodiscard]] bool get_cached_embedding(
      gemma4::MediaKind kind,
      const std::array<uint8_t, 32>& content_sha,
      const std::array<uint8_t, 32>& params_sha,
      std::vector<float>& out_embeds,
      uint32_t& out_tokens) const {
    const bool hit = embed_lru_.get(kind, content_sha, params_sha, out_embeds, out_tokens);
    if (hit) lru_hits_.fetch_add(1u, std::memory_order_relaxed);
    else lru_misses_.fetch_add(1u, std::memory_order_relaxed);
    return hit;
  }

  void put_cached_embedding(
      gemma4::MediaKind kind,
      const std::array<uint8_t, 32>& content_sha,
      const std::array<uint8_t, 32>& params_sha,
      uint32_t num_tokens,
      std::vector<float> embeds) const {
    embed_lru_.put(kind, content_sha, params_sha, num_tokens, std::move(embeds));
  }

  [[nodiscard]] uint64_t embed_lru_hits() const noexcept {
    return lru_hits_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t embed_lru_misses() const noexcept {
    return lru_misses_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] size_t embed_lru_entries() const { return embed_lru_.size(); }

  // ---- Cached Windowed AstAudioTagger (5.0s windows + is_pure_speech_only gate) ----
  [[nodiscard]] bool tag_audio_pcm_cached(
      std::span<const float> pcm_16khz,
      uint32_t sample_rate,
      const std::array<uint8_t, 32>& pcm_sha256,
      ast::AstTagResult& out_result,
      bool& out_pure_speech_only,
      std::string& err,
      const ast::AstTagOptions& opts = {}) const {
    out_result = ast::AstTagResult{};
    out_pure_speech_only = true;
    if (!ast_tagger_.loaded()) {
      err = "AstAudioTagger is not loaded";
      return false;
    }
    const std::string key = gemma4::sha256_to_hex(pcm_sha256);
    {
      std::lock_guard<std::mutex> lk(ast_mu_);
      if (auto it = ast_lru_map_.find(key); it != ast_lru_map_.end()) {
        ast_lru_order_.splice(ast_lru_order_.begin(), ast_lru_order_, it->second.lru_it);
        out_result = it->second.res;
        out_pure_speech_only =
            ast::AstAudioTagger::is_pure_speech_only(out_result.overall.tags, 0.50f, 0.25f);
        return true;
      }
    }

    if (!ast_tagger_.tag_waveform(pcm_16khz, sample_rate, out_result, err, opts)) {
      return false;
    }
    out_pure_speech_only =
        ast::AstAudioTagger::is_pure_speech_only(out_result.overall.tags, 0.50f, 0.25f);
    {
      std::lock_guard<std::mutex> lk(ast_mu_);
      if (auto it = ast_lru_map_.find(key); it != ast_lru_map_.end()) {
        it->second.res = out_result;
        ast_lru_order_.splice(ast_lru_order_.begin(), ast_lru_order_, it->second.lru_it);
      } else {
        ast_lru_order_.push_front(key);
        ast_lru_map_.emplace(key, AstLruItem{out_result, ast_lru_order_.begin()});
        while (ast_lru_map_.size() > ast_lru_max_entries_ && !ast_lru_order_.empty()) {
          ast_lru_map_.erase(ast_lru_order_.back());
          ast_lru_order_.pop_back();
        }
      }
    }
    return true;
  }

 private:
  struct AstLruItem {
    ast::AstTagResult res;
    std::list<std::string>::iterator lru_it;
  };

  void init_default_slot_descriptors() {
    auto set = [&](ModalitySlotId id, std::string lic, double hz, int32_t dim, std::string note) {
      auto& d = slot_ref(id);
      d.id = id;
      d.canonical_name = std::string(modality_slot_name(id));
      d.license = std::move(lic);
      d.clock_hz = hz;
      d.pre_adapter_dim = dim;
      d.note = std::move(note);
    };
    set(ModalitySlotId::VisionPrimaryQwen4Vit, "Apache-2.0", 0.0, 4608,
        "Qwen4-35B-A3B ViT 27L, 32 px/tok, Conv2d/Conv3d");
    set(ModalitySlotId::VisionSpecialistDocOcr, "Apache-2.0", 0.0, 4608,
        "Optional dense OCR/table/formula specialist ViT");
    set(ModalitySlotId::HearingPrimaryQwen3Aut, "Apache-2.0", 12.5, 1024,
        "Qwen3-ASR-1.7B AuT 24L, 12.5 Hz (104 tok / 8.0s)");
    set(ModalitySlotId::HearingSpecialistAstEvents, "BSD-3-Clause", 0.2, 527,
        "MIT AudioSet 12L DeiT-B, 5.0s windows + is_pure_speech_only gate");
    set(ModalitySlotId::HearingSwapVoxtralRt, "Apache-2.0", 12.5, 1280,
        "Voxtral-Mini-4B-Realtime 12.5 Hz strictly causal streaming swap");
    set(ModalitySlotId::SpeechPrimaryQwen3Tts, "Apache-2.0", 12.5, 2048,
        "Qwen3-TTS-12Hz-1.7B 16-RVQ interactive voice sidecar");
    set(ModalitySlotId::SpeechSwapVoxCpm2, "Apache-2.0", 12.5, 0,
        "VoxCPM2 48 kHz studio narration sidecar");
  }

  [[nodiscard]] ModalitySlotDescriptor& slot_ref(ModalitySlotId id) noexcept {
    return slots_[static_cast<size_t>(id)];
  }

  [[nodiscard]] static std::array<uint8_t, 32> hash_path_and_bytes(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& proj_path,
      size_t proj_bytes) {
    gemma4::Sha256Hasher h;
    h.update_str(trunk_path.string());
    h.update_u8(0u);
    h.update_str(proj_path.string());
    h.update_u64_le(static_cast<uint64_t>(proj_bytes));
    return h.finalize();
  }

  std::array<ModalitySlotDescriptor, 7> slots_{};
  biweave_vision::BiweaveVisionPipeline vis_primary_{};
  biweave_vision::BiweaveVisionPipeline vis_specialist_{};
  biweave_audio::BiweaveAudioPipeline aud_primary_{};
  biweave_gpu::BiweaveGpuAstTagger ast_tagger_{};
  std::array<uint8_t, 32> vis_primary_proj_sha_{};
  std::array<uint8_t, 32> vis_specialist_proj_sha_{};
  std::array<uint8_t, 32> aud_primary_proj_sha_{};

  mutable gemma4::MediaEmbeddingLruCache embed_lru_;
  mutable std::atomic<uint64_t> lru_hits_{0};
  mutable std::atomic<uint64_t> lru_misses_{0};

  size_t ast_lru_max_entries_ = 256u;
  mutable std::mutex ast_mu_;
  mutable std::list<std::string> ast_lru_order_;
  mutable std::unordered_map<std::string, AstLruItem> ast_lru_map_;
};

}  // namespace kps::keel::biweave
