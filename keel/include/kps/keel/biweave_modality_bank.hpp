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

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <list>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kps::keel::biweave {

// Empirical Dory2 (Tetractys v4) embed_tokens.weight RMS = 0.019915 (p50 = 0.020216).
// Trap #4 fail-closed radial guard: rejects WeightlessRmsNorm (RMS=1.0, 2,500x L2 power shock
// into GDP conv1d) as well as zeroed/NaN/exploded gamma vectors before serving a single request.
inline constexpr float kDory2GammaRmsMin = 0.005f;
inline constexpr float kDory2GammaRmsMax = 0.150f;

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

// Fail-closed Trap #4 radial energy validator for Dory2ForCausalLM projectors.
[[nodiscard]] inline bool validate_dory2_projector_gamma_rms(
    biweave_vision::BiweaveAdapterNormMode norm_mode,
    std::span<const float> norm_gamma,
    const char* label,
    float& out_gamma_rms,
    std::string& err) {
  out_gamma_rms = 0.0f;
  if (norm_mode != biweave_vision::BiweaveAdapterNormMode::LearnedGammaRmsNorm ||
      norm_gamma.empty()) {
    err = std::string(label) +
          ": Dory2 requires LearnedGammaRmsNorm (*.norm.gamma tensor calibrated to ~0.020); "
          "refusing WeightlessRmsNorm (RMS=1.0) projector to prevent 2,500x GDP conv1d radial shock";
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
  if (!std::isfinite(rms) || rms < kDory2GammaRmsMin || rms > kDory2GammaRmsMax) {
    err = std::string(label) + ": Dory2 projector gamma_rms=" + std::to_string(rms) +
          " outside safe calibrated window [" + std::to_string(kDory2GammaRmsMin) + ", " +
          std::to_string(kDory2GammaRmsMax) + "] (expected ~0.020)";
    return false;
  }
  return true;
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

  // ---- Primary Vision (vision.primary.qwen4_vit) ----
  [[nodiscard]] bool load_vision_primary(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      const biweave_vision::BiweaveQwen4VisionConfig& cfg,
      int32_t max_image_tokens,
      bool enforce_dory2_gamma_guard,
      std::string& err) {
    biweave_vision::BiweaveVisionPipeline candidate;
    if (!candidate.load(trunk_path, projector_path, cfg, max_image_tokens, err)) {
      return false;
    }
    float g_rms = 0.0f;
    if (enforce_dory2_gamma_guard) {
      if (!validate_dory2_projector_gamma_rms(
              candidate.projector().norm_mode, candidate.projector().norm_gamma,
              "vision.primary.qwen4_vit", g_rms, err)) {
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

  // ---- Optional Vision Specialist (vision.specialist.doc_ocr) ----
  [[nodiscard]] bool load_vision_specialist(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      const biweave_vision::BiweaveQwen4VisionConfig& cfg,
      int32_t max_image_tokens,
      bool enforce_dory2_gamma_guard,
      std::string& err) {
    biweave_vision::BiweaveVisionPipeline candidate;
    if (!candidate.load(trunk_path, projector_path, cfg, max_image_tokens, err)) {
      return false;
    }
    float g_rms = 0.0f;
    if (enforce_dory2_gamma_guard) {
      if (!validate_dory2_projector_gamma_rms(
              candidate.projector().norm_mode, candidate.projector().norm_gamma,
              "vision.specialist.doc_ocr", g_rms, err)) {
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

  // ---- Primary Hearing (hearing.primary.qwen3_aut, 12.5 Hz) ----
  [[nodiscard]] bool load_hearing_primary(
      const std::filesystem::path& trunk_path,
      const std::filesystem::path& projector_path,
      const biweave_audio::BiweaveQwen3AudioConfig& cfg,
      bool enforce_dory2_gamma_guard,
      std::string& err) {
    biweave_audio::BiweaveAudioPipeline candidate;
    if (!candidate.load(trunk_path, projector_path, cfg, err)) {
      return false;
    }
    float g_rms = 0.0f;
    if (enforce_dory2_gamma_guard) {
      if (!validate_dory2_projector_gamma_rms(
              candidate.projector().norm_mode, candidate.projector().norm_gamma,
              "hearing.primary.qwen3_aut", g_rms, err)) {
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

  // ---- Hearing Specialist #2 (hearing.specialist.ast_events) ----
  [[nodiscard]] bool load_ast_audio_tagger(
      const std::filesystem::path& model_dir,
      std::string& err) {
    if (!ast_tagger_.load(model_dir.string(), err)) {
      return false;
    }
    auto& d = slot_ref(ModalitySlotId::HearingSpecialistAstEvents);
    d.loaded = true;
    d.trunk_path = model_dir.string();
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
  [[nodiscard]] const ast::AstAudioTagger& ast_tagger() const noexcept { return ast_tagger_; }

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
  ast::AstAudioTagger ast_tagger_{};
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
