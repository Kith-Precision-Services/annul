// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Annul Multimodal Nano Server (`NanoMmServer`):
//   - Endpoints on HttpEdge:
//       POST /v1/decide
//       POST /v1/advise
//       POST /v1/chat/completions  (text + multimodal image/audio + SSE + return_logits)
//       GET  /health               (honest memory breakdown + tolerance-qualified mode)
//       GET  /props
//       GET  /slots
//       GET  /v1/models
//       POST /tokenize
//       POST /cache/reclaim
//   - Preserves all 5 operational organs (score, ns, noul, choice, urgency)
//     and all 6 existing pre-serve substrates (default_temps + caller overrides,
//     score_trim tilt, triggers outage/calm routing, structured facts,
//     journal_rules -> JournalFacts, route_profile marginalization & substitutes)
//     plus the 7th latent loop-depth dial substrate (T=1 layers 15..34).
//   - Multimodal media[] (image png/rgb24/rgbf32, audio wav/pcm_f32), fail-closed
//     400 Unsupported Media Codec & bounds enforcement, literal marker rule,
//     authenticated scope check before prefix-cache lookup, cache key with
//     media_content_sha256 + loop_passes, and transport_cancelled() SWA-ring-safe
//     checkpoint rollback.

#pragma once

#include "kps/keel/host_simd.hpp"
#include "kps/keel/ast_audio_tagger.hpp"
#include "kps/keel/catalyst_cuda_runtime.hpp"
#include "kps/keel/gemma4_arch.hpp"
#include "kps/keel/gemma4_audio.hpp"
#include "kps/keel/gemma4_engine.hpp"
#include "kps/keel/gemma4_loader.hpp"
#include "kps/keel/gemma4_media_ingest.hpp"
#include "kps/keel/gemma4_mm_cache.hpp"
#include "kps/keel/gemma4_preproc.hpp"
#include "kps/keel/gemma4_vision.hpp"
#include "kps/keel/gemma4_vulkan_runtime.hpp"
#include "kps/keel/native_json_wire.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/serve/idle_reclaim.hpp"
#include "kps/serve/nano_substrates.hpp"
#include "kps/serve/vellum_hop_identity.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

namespace kps::serve::nano_mm {

// ---------------------------------------------------------------------------
// Live Host RSS Probe (separated from mmap virtual footprint & GPU allocs)
// ---------------------------------------------------------------------------

[[nodiscard]] inline uint64_t query_process_rss_bytes() noexcept {
#if defined(__APPLE__)
  mach_task_basic_info_data_t info{};
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
    return static_cast<uint64_t>(info.resident_size);
  }
  return 0u;
#elif defined(__linux__)
  std::ifstream ifs("/proc/self/statm");
  uint64_t size_pages = 0, resident_pages = 0;
  if (ifs >> size_pages >> resident_pages) {
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    if (page_sz > 0) {
      return resident_pages * static_cast<uint64_t>(page_sz);
    }
  }
  return 0u;
#else
  return 0u;
#endif
}

// ---------------------------------------------------------------------------
// Hex Digest & Scope HMAC Key Helpers
// ---------------------------------------------------------------------------

[[nodiscard]] inline std::array<uint8_t, 32> hex_to_sha256(std::string_view hex) noexcept {
  std::array<uint8_t, 32> out{};
  if (hex.size() < 64u) return out;
  auto nib = [](char c) noexcept -> uint8_t {
    if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(c - 'A' + 10);
    return 0u;
  };
  for (size_t i = 0; i < 32u; ++i) {
    out[i] = static_cast<uint8_t>((nib(hex[i * 2u]) << 4u) | nib(hex[i * 2u + 1u]));
  }
  return out;
}

[[nodiscard]] inline bool parse_scope_hmac_key_spec(std::string_view spec,
                                                    std::vector<uint8_t>& out_key,
                                                    std::string& err) {
  out_key.clear();
  auto is_hex_str = [](std::string_view sv) noexcept {
    if (sv.empty() || (sv.size() % 2u) != 0u) return false;
    for (char c : sv) {
      const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
      if (!ok) return false;
    }
    return true;
  };
  auto decode_hex_or_raw = [&](std::string_view val) {
    if (is_hex_str(val)) {
      out_key.resize(val.size() / 2u);
      auto hex_val = [](char c) noexcept -> uint8_t {
        if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
        if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(c - 'A' + 10);
        return 0u;
      };
      for (size_t i = 0; i < out_key.size(); ++i) {
        out_key[i] = static_cast<uint8_t>((hex_val(val[i * 2u]) << 4) | hex_val(val[i * 2u + 1u]));
      }
    } else {
      out_key.assign(val.begin(), val.end());
    }
  };

  if (spec.empty()) {
    err = "scope HMAC key must be non-empty";
    return false;
  }
  if (spec.rfind("env:", 0) == 0) {
    const std::string var_name(spec.substr(4));
    if (var_name.empty()) {
      err = "scope HMAC env: specification missing variable name";
      return false;
    }
    const char* ev = std::getenv(var_name.c_str());
    if (!ev || *ev == '\0') {
      err = "scope HMAC environment variable '" + var_name + "' is not set or empty";
      return false;
    }
    decode_hex_or_raw(ev);
    return !out_key.empty();
  }
  if (is_hex_str(spec)) {
    decode_hex_or_raw(spec);
    return !out_key.empty();
  }
  const std::string spec_str(spec);
  if (const char* ev = std::getenv(spec_str.c_str()); ev && *ev != '\0') {
    decode_hex_or_raw(ev);
    return !out_key.empty();
  }
  if (spec == "ANNUL_SCOPE_HMAC_KEY") {
    err = "ANNUL_SCOPE_HMAC_KEY environment variable is not set or empty";
    return false;
  }
  out_key.assign(spec.begin(), spec.end());
  return !out_key.empty();
}

// ---------------------------------------------------------------------------
// Media Parsing Helpers
// ---------------------------------------------------------------------------

struct ParsedMediaRequest {
  std::vector<kps::keel::gemma4::MediaInputPayload> payloads;
  std::vector<kps::keel::gemma4::MediaKind> kinds_order;
  std::vector<uint32_t> target_soft_tokens;
  std::string extracted_text;  // sanitized PDF text (via sanitize_untrusted_mm_delimiters)
  std::string prompt_markers;  // concatenated <|image|>/<|audio|> markers in exact payload order
};

[[nodiscard]] inline bool parse_one_media_object(
    const kps::keel::gemma4::JsonValue& item,
    size_t idx,
    kps::keel::gemma4::MediaInputPayload& payload,
    int& http_status,
    std::string& err,
    size_t max_decoded_bytes = kps::keel::gemma4::kMaxHttpMediaBytes) {
  if (!item.as_object()) {
    http_status = 400;
    err = "media[" + std::to_string(idx) + "] must be a JSON object";
    return false;
  }

  auto type_sv = item.get_str("type");
  if (!type_sv) type_sv = item.get_str("modality");
  if (!type_sv) {
    http_status = 400;
    err = "media[" + std::to_string(idx) + "] missing 'type' (image|audio)";
    return false;
  }
  const std::string kind_s = ascii_lower(*type_sv);

  auto fmt_sv = item.get_str("format");
  if (!fmt_sv) fmt_sv = item.get_str("mime_type");
  if (!fmt_sv) fmt_sv = item.get_str("encoding");
  std::string fmt = fmt_sv ? ascii_lower(*fmt_sv) : std::string("auto");

  auto data_sv = item.get_str("data");
  if (!data_sv) data_sv = item.get_str("base64");
  if (!data_sv || data_sv->empty()) {
    http_status = 400;
    err = "media[" + std::to_string(idx) + "] missing non-empty 'data' base64 string";
    return false;
  }

  if (kind_s == "image") {
    payload.kind = kps::keel::gemma4::MediaKind::Image;
  } else if (kind_s == "audio") {
    payload.kind = kps::keel::gemma4::MediaKind::Audio;
  } else {
    http_status = 400;
    err = "Unsupported Media Codec/Type: " + kind_s;
    return false;
  }

  std::string detected_mime;
  std::string b64_err;
  if (!kps::keel::gemma4::decode_data_uri_or_base64(
          *data_sv, detected_mime, payload.bytes, http_status, b64_err, max_decoded_bytes)) {
    err = "media[" + std::to_string(idx) + "]: " + b64_err;
    return false;
  }
  if ((fmt == "auto" || fmt.empty()) && !detected_mime.empty()) {
    if (detected_mime == "image/png") fmt = "png";
    else if (detected_mime == "audio/wav" || detected_mime == "audio/x-wav") fmt = "wav";
  }

  if (fmt == "jpeg" || fmt == "jpg" || fmt == "webp" || fmt == "gif" ||
      fmt == "bmp" || fmt == "tiff" || fmt == "heic" || fmt == "avif" ||
      fmt == "mp3" || fmt == "ogg" || fmt == "opus" || fmt == "flac" ||
      fmt == "aac" || fmt == "m4a" || fmt == "webm") {
    http_status = 400;
    err = "Unsupported Media Codec: " + fmt;
    return false;
  }

  payload.format = fmt;
  if (const auto w = item.get_i64("width")) {
    if (*w <= 0) {
      http_status = 400;
      err = "media[" + std::to_string(idx) + "] width must be positive";
      return false;
    }
    payload.width = static_cast<uint32_t>(*w);
  }
  if (const auto h = item.get_i64("height")) {
    if (*h <= 0) {
      http_status = 400;
      err = "media[" + std::to_string(idx) + "] height must be positive";
      return false;
    }
    payload.height = static_cast<uint32_t>(*h);
  }
  if (const auto sr = item.get_i64("sample_rate")) {
    if (*sr <= 0) {
      http_status = 400;
      err = "media[" + std::to_string(idx) + "] sample_rate must be positive";
      return false;
    }
    payload.sample_rate = static_cast<uint32_t>(*sr);
  }
  return true;
}

using AudioEventHook = std::function<bool(
    const kps::keel::gemma4::MediaInputPayload&, std::string&, int&, std::string&)>;

inline void append_sanitized_audio_event_text(std::string& dst, std::string_view raw_text) {
  const std::string cleaned =
      trim_ws(kps::keel::gemma4::ingest_detail::sanitize_untrusted_mm_delimiters(raw_text));
  if (!cleaned.empty()) {
    if (!dst.empty()) dst.push_back('\n');
    dst += cleaned;
  }
}

[[nodiscard]] inline bool ingest_one_media_object(
    const kps::keel::gemma4::JsonValue& item,
    size_t idx,
    ParsedMediaRequest& out,
    int& http_status,
    std::string& err,
    size_t max_decoded_bytes = kps::keel::gemma4::kMaxHttpMediaBytes,
    const kps::keel::gemma4::IngestToolRegistry* tools = nullptr,
    bool allow_video_audio = true,
    bool allow_vision = true,
    size_t* out_raw_decoded_bytes = nullptr,
    const AudioEventHook* audio_event_hook = nullptr) {
  if (out_raw_decoded_bytes) *out_raw_decoded_bytes = 0u;
  if (!item.as_object()) {
    http_status = 400;
    err = "media[" + std::to_string(idx) + "] must be a JSON object";
    return false;
  }
  auto type_sv = item.get_str("type");
  if (!type_sv) type_sv = item.get_str("modality");
  const std::string kind_s = type_sv ? ascii_lower(*type_sv) : std::string{};

  if (kind_s == "video" || kind_s == "pdf" || kind_s == "document") {
    if (!allow_vision) {
      http_status = 400;
      err = "vision_tower weights are not loaded in this model archive";
      return false;
    }
    if (kind_s == "video" && !allow_video_audio) {
      if (const auto* inc_v = item.get("include_audio"); inc_v && !inc_v->is_null()) {
        const bool* b = inc_v->as_bool();
        if (!b) {
          http_status = 400;
          err = "media[" + std::to_string(idx) + "] 'include_audio' must be a boolean";
          return false;
        }
        if (*b) {
          http_status = 400;
          err = "audio_tower weights are not loaded in this model archive";
          return false;
        }
      }
    }
    kps::keel::gemma4::IngestLimits lim;
    lim.max_bytes = std::min<size_t>(max_decoded_bytes, kps::keel::gemma4::IngestLimits::kHardMaxBytes);
    lim.extract_video_audio = allow_video_audio;
    const kps::keel::gemma4::IngestToolRegistry empty_tools;
    const auto& eff_tools = tools ? *tools : empty_tools;
    kps::keel::gemma4::HttpMediaIngestResult ing;
    kps::keel::gemma4::IngestStatus ist;
    if (!kps::keel::gemma4::ingest_http_media_json(item, lim, eff_tools, ing, ist)) {
      http_status = ist.http_status;
      err = ist.message;
      return false;
    }
    if (out_raw_decoded_bytes) *out_raw_decoded_bytes = ing.total_decoded_bytes;
    for (size_t i = 0; i < ing.payloads.size(); ++i) {
      out.kinds_order.push_back(ing.kinds_order[i]);
      out.payloads.push_back(std::move(ing.payloads[i]));
      out.target_soft_tokens.push_back(
          i < ing.target_soft_tokens.size() ? ing.target_soft_tokens[i] : 0u);
      if (audio_event_hook && *audio_event_hook &&
          out.kinds_order.back() == kps::keel::gemma4::MediaKind::Audio) {
        std::string ev_text;
        if (!(*audio_event_hook)(out.payloads.back(), ev_text, http_status, err)) {
          return false;
        }
        append_sanitized_audio_event_text(out.extracted_text, ev_text);
      }
    }
    out.prompt_markers += ing.prompt_markers;
    for (const auto& b : ing.bundles) {
      for (size_t p = 0; p < b.pdf_page_texts.size(); ++p) {
        const std::string cleaned =
            trim_ws(kps::keel::gemma4::ingest_detail::sanitize_untrusted_mm_delimiters(
                b.pdf_page_texts[p]));
        if (!cleaned.empty()) {
          if (!out.extracted_text.empty()) out.extracted_text.push_back('\n');
          out.extracted_text += "[PDF Page " + std::to_string(p + 1u) + "]\n" + cleaned;
        }
      }
    }
    http_status = 200;
    return true;
  }

  kps::keel::gemma4::MediaInputPayload payload;
  if (!parse_one_media_object(item, idx, payload, http_status, err, max_decoded_bytes)) {
    return false;
  }
  const size_t raw_sz = payload.bytes.size();
  if (out_raw_decoded_bytes) *out_raw_decoded_bytes = raw_sz;
  const auto k = payload.kind;
  if (audio_event_hook && *audio_event_hook && k == kps::keel::gemma4::MediaKind::Audio) {
    std::string ev_text;
    if (!(*audio_event_hook)(payload, ev_text, http_status, err)) {
      return false;
    }
    append_sanitized_audio_event_text(out.extracted_text, ev_text);
  }
  out.kinds_order.push_back(k);
  out.payloads.push_back(std::move(payload));
  out.target_soft_tokens.push_back(0u);
  out.prompt_markers += (k == kps::keel::gemma4::MediaKind::Audio) ? "<|audio|>" : "<|image|>";
  return true;
}

[[nodiscard]] inline bool parse_media_array_json(
    const kps::keel::gemma4::JsonValue* media_val,
    ParsedMediaRequest& out,
    int& http_status,
    std::string& err,
    size_t max_decoded_bytes = kps::keel::gemma4::kMaxHttpMediaBytes,
    const kps::keel::gemma4::IngestToolRegistry* tools = nullptr,
    bool allow_video_audio = true,
    bool allow_vision = true,
    size_t existing_items = 0u,
    size_t existing_raw_bytes = 0u,
    const AudioEventHook* audio_event_hook = nullptr) {
  out = {};
  if (!media_val || media_val->is_null()) return true;
  const auto* arr = media_val->as_array();
  if (!arr) {
    http_status = 400;
    err = "'media' must be a JSON array";
    return false;
  }
  if (existing_items > kps::keel::gemma4::kMaxHttpMediaItems ||
      arr->size() > kps::keel::gemma4::kMaxHttpMediaItems - existing_items) {
    http_status = 400;
    err = "media item count exceeds maximum allowed items (" +
          std::to_string(kps::keel::gemma4::kMaxHttpMediaItems) + ")";
    return false;
  }
  size_t consumed_bytes = existing_raw_bytes;
  for (size_t idx = 0; idx < arr->size(); ++idx) {
    if (consumed_bytes >= max_decoded_bytes) {
      http_status = 400;
      err = "cumulative decoded media bytes exceeded limit";
      return false;
    }
    size_t raw_item_bytes = 0u;
    if (!ingest_one_media_object((*arr)[idx], existing_items + idx, out, http_status, err,
                                 max_decoded_bytes - consumed_bytes, tools, allow_video_audio,
                                 allow_vision, &raw_item_bytes, audio_event_hook)) {
      return false;
    }
    consumed_bytes += raw_item_bytes;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Server Configuration & Multimodal Gemma-4 Serving Engine
// ---------------------------------------------------------------------------

enum class RequestedDevice : uint8_t {
  Auto = 0,
  Cpu = 1,
  Metal = 2,
  Vulkan = 3,
  Cuda = 4,
};

[[nodiscard]] inline const char* requested_device_name(RequestedDevice d) noexcept {
  switch (d) {
    case RequestedDevice::Auto: return "auto";
    case RequestedDevice::Cpu: return "cpu";
    case RequestedDevice::Metal: return "metal";
    case RequestedDevice::Vulkan: return "vulkan";
    case RequestedDevice::Cuda: return "cuda";
  }
  return "auto";
}

struct NanoMmServerConfig {
  std::string model_alias{"kith-nano-v3"};
  std::string model_path;
  std::string serve_id{"annul-nano-serve"};
  std::string model_version;  // shown in /health when given; the model name stays the alias
  std::string bind_host{"127.0.0.1"};
  std::string assets_dir;
  std::string route_profile_path;
  std::string route_profile_variant;
  std::string route_path{"profile"};
  std::optional<std::string> route_substitutes;
  std::string triggers_path;
  std::optional<double> score_trim_tilt;
  std::optional<double> abstain_threshold;
  std::string cubin_path;
  RequestedDevice device{RequestedDevice::Auto};
  int32_t device_ordinal{0};
  kps::keel::gemma4::Gemma4VramProfile vram_profile{
      kps::keel::gemma4::Gemma4VramProfile::ProfileA_Bf16};
  kps::keel::tq_kv::VellumKvQuantMode kv_quant{kps::keel::tq_kv::VellumKvQuantMode::FP16};
  int32_t max_slots{4};
  int32_t media_lanes{4};  // callers whose picture or sound is read at once, never more than slots
  int32_t media_threads{0};  // host threads that all of them share; 0: what the encoders take by default
  int32_t max_ctx{4096};
  bool elastic_global_kv{true};
  int32_t prefill_chunk{64};
  bool prefill_chunk_explicit{false};
  // Most words one GPU pass carries when several callers wait (two-way models; 0 = one by one).
  int32_t pass_words{4096};
  int32_t lm_head_tile_rows{8192};
  int32_t default_loop_passes{1};
  bool loop_passes_explicit{false};
  int32_t choice_perms{1};  // 0=auto min(K, 4), 1=off (exact parity), 2..10=cyclic rotations
  // System-1.5 short-thought defaults (opt-in; 0 = fast T=1 System-1 path only).
  int32_t default_think_tokens{0};
  double default_think_margin{0.0};
  double default_think_logpool_w{0.0};
  bool default_think_calc{false};
  int32_t default_think_chains{1};
  double default_think_temp{0.55};
  // Wave-2 empowering unlocks (all default off -> exact bit-for-bit identity).
  bool compare_facts{false};
  bool compare_facts_tail{false};
  double choice_rev_margin{0.0};
  double duel_top2_margin{0.0};
  double fewshot_debias_gamma{0.0};
  double fewshot_zs_fuse{0.0};
  double fewshot_ttt_lam{0.0};
  double fewshot_ttt_ridge{0.0};
  double fewshot_ttt_alpha{1.0};
  bool fewshot_ttt_ridge_l14{false};
  bool fewshot_ttt_sym{false};
  bool fewshot_ttt_loocv{false};
  double rubric_verify_w{0.0};
  double rubric_verify_margin{1.0};
  bool hoist_letters{false};
  SandwichAskMode sandwich_ask{SandwichAskMode::Off};
  bool audio_event_sidecar{false};
  std::string audio_event_model_path;
  uint64_t max_body_bytes{32ull << 20};
  std::vector<uint8_t> scope_hmac_key;
  bool require_authenticated_scope{false};
  std::shared_ptr<VellumHopVerifier> hop_verifier;  // active when ANNUL_WIDE_SIGNED_SCOPE=1
};

class NanoMmServer {
 public:
  explicit NanoMmServer(NanoMmServerConfig cfg = {})
      : cfg_(std::move(cfg)),
        created_epoch_(unix_now_seconds()),
        prefix_cache_(64u),
        media_lru_(128u * 1024u * 1024u, 128u) {}

  ~NanoMmServer() { shutdown(); }

  NanoMmServer(const NanoMmServer&) = delete;
  NanoMmServer& operator=(const NanoMmServer&) = delete;

  [[nodiscard]] bool init(std::string& err) {
    std::lock_guard<std::mutex> lk(slot_mu_);
    if (initialized_) return true;
    if (cfg_.model_path.empty()) {
      err = "NanoMmServer: model_path is required";
      return false;
    }
    if (cfg_.route_path != "profile" && cfg_.route_path != "direct") {
      err = "NanoMmServer: route_path must be 'profile' or 'direct', got '" + cfg_.route_path + "'";
      return false;
    }
    if (cfg_.score_trim_tilt && !std::isfinite(*cfg_.score_trim_tilt)) {
      err = "NanoMmServer: score_trim_tilt must be finite";
      return false;
    }
    if (cfg_.abstain_threshold &&
        (!std::isfinite(*cfg_.abstain_threshold) || *cfg_.abstain_threshold < 0.0 ||
         *cfg_.abstain_threshold > 1.0)) {
      err = "NanoMmServer: abstain_threshold must be in [0.0, 1.0]";
      return false;
    }
    if (cfg_.default_think_tokens < 0 || cfg_.default_think_tokens > 128) {
      err = "NanoMmServer: default_think_tokens must be in [0, 128]";
      return false;
    }
    if (!std::isfinite(cfg_.default_think_margin) || cfg_.default_think_margin < 0.0 ||
        cfg_.default_think_margin > 1.0) {
      err = "NanoMmServer: default_think_margin must be in [0.0, 1.0]";
      return false;
    }
    if (!std::isfinite(cfg_.default_think_logpool_w) || cfg_.default_think_logpool_w < 0.0 ||
        cfg_.default_think_logpool_w > 1.0) {
      err = "NanoMmServer: default_think_logpool_w must be in [0.0, 1.0]";
      return false;
    }
    if (cfg_.default_think_chains < 1 || cfg_.default_think_chains > 8) {
      err = "NanoMmServer: default_think_chains must be in [1, 8]";
      return false;
    }
    if (!std::isfinite(cfg_.default_think_temp) || cfg_.default_think_temp < 0.0 ||
        cfg_.default_think_temp > 2.0) {
      err = "NanoMmServer: default_think_temp must be in [0.0, 2.0]";
      return false;
    }
    if (!std::isfinite(cfg_.choice_rev_margin) || cfg_.choice_rev_margin < 0.0 ||
        cfg_.choice_rev_margin > 1.0) {
      err = "NanoMmServer: choice_rev_margin must be in [0.0, 1.0]";
      return false;
    }
    if (!std::isfinite(cfg_.duel_top2_margin) || cfg_.duel_top2_margin < 0.0 ||
        cfg_.duel_top2_margin > 1.0) {
      err = "NanoMmServer: duel_top2_margin must be in [0.0, 1.0]";
      return false;
    }
    if (!std::isfinite(cfg_.fewshot_debias_gamma) || cfg_.fewshot_debias_gamma < 0.0 ||
        cfg_.fewshot_debias_gamma > 2.0) {
      err = "NanoMmServer: fewshot_debias_gamma must be in [0.0, 2.0]";
      return false;
    }
    if (!std::isfinite(cfg_.fewshot_zs_fuse) || cfg_.fewshot_zs_fuse < 0.0 ||
        cfg_.fewshot_zs_fuse > 1.0) {
      err = "NanoMmServer: fewshot_zs_fuse must be in [0.0, 1.0]";
      return false;
    }
    if (!std::isfinite(cfg_.fewshot_ttt_lam) || cfg_.fewshot_ttt_lam < 0.0) {
      err = "NanoMmServer: fewshot_ttt_lam must be finite and >= 0.0";
      return false;
    }
    if (!std::isfinite(cfg_.fewshot_ttt_ridge) || cfg_.fewshot_ttt_ridge < 0.0) {
      err = "NanoMmServer: fewshot_ttt_ridge must be finite and >= 0.0";
      return false;
    }
    if (!std::isfinite(cfg_.fewshot_ttt_alpha) || cfg_.fewshot_ttt_alpha < 0.0) {
      err = "NanoMmServer: fewshot_ttt_alpha must be finite and >= 0.0";
      return false;
    }
    if (!std::isfinite(cfg_.rubric_verify_w) || cfg_.rubric_verify_w < 0.0 ||
        cfg_.rubric_verify_w > 1.0) {
      err = "NanoMmServer: rubric_verify_w must be in [0.0, 1.0]";
      return false;
    }
    if (!std::isfinite(cfg_.rubric_verify_margin) || cfg_.rubric_verify_margin < 0.0 ||
        cfg_.rubric_verify_margin > 1.0) {
      err = "NanoMmServer: rubric_verify_margin must be in [0.0, 1.0]";
      return false;
    }

    if (cfg_.scope_hmac_key.empty()) {
      if (const char* env_k = std::getenv("ANNUL_SCOPE_HMAC_KEY"); env_k && *env_k != '\0') {
        if (!parse_scope_hmac_key_spec(env_k, cfg_.scope_hmac_key, err)) {
          return false;
        }
      }
    }
    if (cfg_.require_authenticated_scope && cfg_.scope_hmac_key.empty() && !cfg_.hop_verifier) {
      err = "NanoMmServer: --require-auth-scope requires --scope-hmac-key / "
            "ANNUL_SCOPE_HMAC_KEY or hop_verifier";
      return false;
    }

    if (!archive_.open(cfg_.model_path, err)) return false;
    if (!archive_.has_tokenizer()) {
      err = "NanoMmServer: model archive has no loaded Gemma-4 tokenizer";
      return false;
    }

    // Load optional pre-serve substrate files (triggers.json, route_profile.json, config.json).
    if (!load_substrates(err)) return false;

    // Validate static --route-substitutes spec eagerly at startup.
    if (cfg_.route_substitutes) {
      std::map<std::string, RouteProfileSubstrate::SubSpec> dummy_subs;
      if (!route_profile_.effective_substitutes(
              cfg_.route_substitutes,
              cfg_.route_profile_variant.empty()
                  ? std::nullopt
                  : std::optional<std::string>(cfg_.route_profile_variant),
              dummy_subs, err)) {
        return false;
      }
    }

    // Honor bundle upper_loop.default_passes when --loop-passes was not explicitly set.
    if (!cfg_.loop_passes_explicit && cfg_.default_loop_passes == 1 &&
        archive_.arch().upper_loop.default_passes > 1) {
      cfg_.default_loop_passes = archive_.arch().upper_loop.default_passes;
    }

    // Validate default_loop_passes against archive config.
    const int32_t max_passes = std::max(1, archive_.arch().upper_loop.max_passes);
    if (cfg_.default_loop_passes < 1 || cfg_.default_loop_passes > max_passes) {
      err = "NanoMmServer: --loop-passes (" + std::to_string(cfg_.default_loop_passes) +
            ") out of bounds [1, " + std::to_string(max_passes) + "]";
      return false;
    }
    if (cfg_.choice_perms < 0 || cfg_.choice_perms > 10) {
      err = "NanoMmServer: --choice-perms (" + std::to_string(cfg_.choice_perms) +
            ") out of bounds [0, 10] (0=auto, 1=off)";
      return false;
    }
    if (cfg_.audio_event_sidecar && cfg_.audio_event_model_path.empty()) {
      err = "NanoMmServer: --audio-event-sidecar on requires --audio-event-model <dir>";
      return false;
    }
    if (!cfg_.audio_event_model_path.empty()) {
      if (!audio_event_tagger_.load(cfg_.audio_event_model_path, err)) {
        return false;
      }
      audio_event_ready_ = audio_event_tagger_.loaded();
    }

    // Initialize requested hardware runtime.
    kps::keel::gemma4::Gemma4BackendKind engine_backend =
        kps::keel::gemma4::Gemma4BackendKind::Auto;
    if (cfg_.device == RequestedDevice::Cpu) {
      engine_backend = kps::keel::gemma4::Gemma4BackendKind::Cpu;
    } else if (cfg_.device == RequestedDevice::Metal) {
      engine_backend = kps::keel::gemma4::Gemma4BackendKind::Metal;
    } else if (cfg_.device == RequestedDevice::Vulkan) {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
      if (!vulkan_rt_.init(cfg_.device_ordinal, err)) {
        return false;
      }
      engine_backend = kps::keel::gemma4::Gemma4BackendKind::Vulkan;
#else
      err = "NanoMmServer: Vulkan backend requested but ANNUL_BACKEND_VULKAN is disabled";
      return false;
#endif
    } else if (cfg_.device == RequestedDevice::Cuda) {
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
      if (!cuda_rt_.init(cfg_.device_ordinal, err)) {
        return false;
      }
      if (cfg_.cubin_path.empty()) {
        cuda_rt_.shutdown();
        err = "NanoMmServer: --device cuda requires --cubin <gemma4_sm_*.cubin>";
        return false;
      }
      if (!cuda_rt_.load_cubin_file(cfg_.cubin_path, cuda_mod_, err)) {
        cuda_rt_.shutdown();
        return false;
      }
      if (!gemma4_cuda_rt_.init(&cuda_rt_, &cuda_mod_, err)) {
        cuda_mod_ = {};
        cuda_rt_.shutdown();
        return false;
      }
      engine_backend = kps::keel::gemma4::Gemma4BackendKind::Cuda;
#else
      err = "NanoMmServer: CUDA backend requested but ANNUL_HAS_CATALYST_CUDA is disabled";
      return false;
#endif
    } else {
      // Auto: prefer Metal on Apple Silicon; on non-Apple Vulkan builds, prefer a
      // discrete Vulkan GPU when present.
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN && !defined(__APPLE__)
      std::string vk_probe_err;
      if (vulkan_rt_.init(cfg_.device_ordinal, vk_probe_err)) {
        if (vulkan_rt_.device_info().is_discrete) {
          engine_backend = kps::keel::gemma4::Gemma4BackendKind::Vulkan;
        } else {
          vulkan_rt_.shutdown();
        }
      }
#endif
    }

    kps::keel::gemma4::Gemma4EngineOptions eng_opts;
    eng_opts.backend = engine_backend;
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
    if (engine_backend == kps::keel::gemma4::Gemma4BackendKind::Vulkan) {
      eng_opts.vulkan_rt = &vulkan_rt_;
    }
#endif
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    if (engine_backend == kps::keel::gemma4::Gemma4BackendKind::Cuda) {
      eng_opts.cuda_rt = &gemma4_cuda_rt_;
    }
#endif
    eng_opts.vram_profile = cfg_.vram_profile;
    eng_opts.kv_mode = cfg_.kv_quant;
    eng_opts.max_slots = std::max(1, cfg_.max_slots);
    eng_opts.max_full_ctx = std::max(64, cfg_.max_ctx);
    eng_opts.elastic_global_kv = cfg_.elastic_global_kv;
    const bool vk_backend = (engine_backend == kps::keel::gemma4::Gemma4BackendKind::Vulkan);
    const bool cuda_backend = (engine_backend == kps::keel::gemma4::Gemma4BackendKind::Cuda);
    const bool gpu_rt_backend = (vk_backend || cuda_backend);
    const int32_t default_chunk =
        !cfg_.prefill_chunk_explicit
            ? (cuda_backend ? 1024 : (vk_backend ? 512 : cfg_.prefill_chunk))
            : cfg_.prefill_chunk;
    eng_opts.prefill_chunk_size = std::clamp(default_chunk, 1, gpu_rt_backend ? 4096 : 64);
    eng_opts.packed_pass_words = std::max(0, cfg_.pass_words);
    eng_opts.lm_head_tile_rows = std::max(256, cfg_.lm_head_tile_rows);
    eng_opts.default_loop_passes = cfg_.default_loop_passes;

    if (!engine_.init(archive_, eng_opts, err)) return false;

    // Probe optional Vision and Audio encoders without keeping encoder weights or
    // conv arenas resident (encode_staged binds/runs one layer at a time).
    if (archive_.find_tensor("model.vision_tower.patch_embedder.input_proj.weight") ||
        archive_.find_tensor("vision.patch_embedder.input_proj.weight")) {
      kps::keel::gemma4::Gemma4VisionWeights probe_vw;
      if (!probe_vw.bind_top_level(kps::keel::gemma4::make_archive_lookup(archive_),
                                   archive_.arch().vision,
                                   archive_.arch().hidden_size, err)) {
        return false;
      }
      vision_ready_ = true;
    }
    if (archive_.find_tensor("model.audio_tower.subsample_conv_projection.layer0.conv.weight") ||
        archive_.find_tensor("audio.subsample_conv.layer0.conv.weight")) {
      kps::keel::gemma4::Gemma4AudioWeights probe_aw;
      if (!probe_aw.bind_top_level(kps::keel::gemma4::make_archive_lookup(archive_),
                                   archive_.arch().audio,
                                   archive_.arch().hidden_size, err)) {
        return false;
      }
      audio_ready_ = true;
    }
    ingest_tools_ = kps::keel::gemma4::IngestToolRegistry::discover();

    // Optional score_trim 4-element residual tilt vector & route_attr.3.bias [20].
    if (const auto* st_tv = archive_.find_tensor("score_trim.weight")) {
      std::vector<float> tmp;
      if (st_tv->read_f32(tmp, err) && tmp.size() == 4u) {
        score_trim_weights_ = std::move(tmp);
      }
    }
    if (const auto* rb_tv = archive_.find_tensor("route_attr.3.bias")) {
      std::vector<float> tmp;
      if (rb_tv->read_f32(tmp, err) && tmp.size() == 20u) {
        route_attr_bias_ = std::move(tmp);
      }
    }

    if (!cfg_.scope_hmac_key.empty()) {
      prefix_cache_.set_hmac_key(cfg_.scope_hmac_key);
    }

    model_weights_sha256_ = hex_to_sha256(archive_.weights_sha256_hex());
    // Probe whether the bundle tokenizer supports UTF-8 em-dash (all real Gemma-4
    // tokenizers have byte fallback; minimal ASCII-only synthetic tokenizers do not).
    {
      std::vector<uint32_t> probe_ids;
      std::string probe_err;
      try {
        tokenizer_supports_emdash_ =
            archive_.tokenize("\xe2\x80\x94", probe_ids, false, false, probe_err) &&
            !probe_ids.empty();
      } catch (const std::exception&) {
        tokenizer_supports_emdash_ = false;
      }
    }
    slot_states_.resize(static_cast<size_t>(eng_opts.max_slots));
    for (int32_t s = 0; s < eng_opts.max_slots; ++s) {
      slot_states_[static_cast<size_t>(s)].slot_id = s;
    }

    device_peak_high_water_bytes_.store(0u, std::memory_order_release);
    live_media_scratch_bytes_.store(0u, std::memory_order_release);
    if (cfg_.media_threads > 0) kps::keel::gemma4::mm_ops::HostThreads::set_most(cfg_.media_threads);
    record_device_high_water(current_device_alloc_bytes());

    initialized_ = true;
    return true;
  }

  void shutdown() noexcept {
    std::lock_guard<std::mutex> lk(slot_mu_);
    engine_.shutdown();
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
    gemma4_cuda_rt_.shutdown();
#endif
    if (cuda_mod_.valid()) cuda_rt_.unload_module(cuda_mod_);
    cuda_rt_.shutdown();
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
    vulkan_rt_.shutdown();
#endif
    initialized_ = false;
  }

  void bind_http_edge(HttpEdge& edge) {
    edge.set_decide_request_handler([this](HttpRequest&& req) {
      return handle_decide_request(std::move(req));
    });
    edge.set_advise_request_handler([this](HttpRequest&& req) {
      return handle_advise_request(std::move(req));
    });
    edge.set_systemone_request_handler([this](HttpRequest&& req) {
      return handle_systemone_request(std::move(req));
    });
    edge.set_decisions_request_handler([this](HttpRequest&& req) {
      return handle_decisions_request(std::move(req));
    });
    edge.set_chat_request_handler([this](HttpRequest&& req) {
      return handle_chat_request(std::move(req));
    });
    edge.set_health_handler([this]() { return health_json(); });
    edge.set_props_handler([this]() { return props_json(); });
    edge.set_slots_handler([this]() { return slots_json(); });
    edge.set_models_handler([this]() { return models_json(); });
    edge.set_model_utility_handler([this](HttpRequest&& req) {
      return handle_utility_request(std::move(req));
    });
    edge.set_health_note("nano-mm:" + cfg_.model_alias + ":" + active_backend_label());
  }

  // -------------------------------------------------------------------------
  // Telemetry & Discovery Routes (/health, /props, /slots, /v1/models)
  // -------------------------------------------------------------------------

  [[nodiscard]] std::string active_backend_label() const noexcept {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
    if (engine_.active_backend() == kps::keel::gemma4::Gemma4BackendKind::Vulkan ||
        vulkan_rt_.is_initialized()) {
      return "vulkan";
    }
#endif
    if (engine_.active_backend() == kps::keel::gemma4::Gemma4BackendKind::Cuda) return "cuda";
    return (engine_.active_backend() == kps::keel::gemma4::Gemma4BackendKind::Metal)
               ? "metal"
               : "cpu";
  }

  [[nodiscard]] std::string health_json() const {
    const auto& arch = engine_.arch();
    const auto& vram = engine_.vram_usage();
    const uint64_t rss = query_process_rss_bytes();
    const bool is_q8 = (cfg_.vram_profile == kps::keel::gemma4::Gemma4VramProfile::ProfileB_HybridQ8);
    const char* qual_mode =
        is_q8 ? "tolerance_qualified_q8_0" : "bf16_weights_fp16_kv_tolerance";
    const char* weight_dtype = is_q8 ? "q8_0" : "bf16";
    const char* limit_key = is_q8 ? "max_delta_p_limit" : "max_delta_logit_limit";
    const uint64_t dev_alloc = current_device_alloc_bytes();
    const uint64_t live_scratch = live_media_scratch_bytes_.load(std::memory_order_acquire);
    const uint64_t media_scratch = std::max<uint64_t>(vram.media_scratch_bytes, live_scratch);
    const uint64_t dev_peak =
        std::max<uint64_t>(dev_alloc + live_scratch,
                           device_peak_high_water_bytes_.load(std::memory_order_acquire));

    std::string out;
    out.reserve(1024);
    out += "{\"status\":\"ok\"";
    out += ",\"form\":\"nano-mm\"";
    out += ",\"model\":" + json_quote(cfg_.model_alias);
    if (!cfg_.model_version.empty()) out += ",\"model_version\":" + json_quote(cfg_.model_version);
    out += ",\"serve_id\":" + json_quote(cfg_.serve_id);
    out += ",\"bind_host\":" + json_quote(cfg_.bind_host);
    out += ",\"loopback_default_scope\":" +
           std::string(is_loopback_bind_host(cfg_.bind_host) ? "true" : "false");
    out += ",\"backend\":" + json_quote(active_backend_label());
    out += ",\"weight_dtype\":" + json_quote(weight_dtype);
    out += ",\"staged_encoders\":true";
    out += ",\"host_simd\":" + json_quote(kps::keel::kHostSimd);
    out += ",\"keel_host_simd\":" + json_quote(kps::keel::keel_host_simd());
    {
      std::lock_guard<std::mutex> lk(slot_mu_);
      out += ",\"requests_in_hand\":" + std::to_string(active_requests_);
      out += ",\"media_in_hand\":" + std::to_string(media_in_hand_);
      out += ",\"media_lanes\":" + std::to_string(media_lanes());
    }
    out += ",\"qualification_mode\":" + json_quote(qual_mode);
    out += ",\"" + std::string(limit_key) + "\":0.05";
    out += ",\"zero_q4\":true";
    out += ",\"loop_passes\":" + std::to_string(cfg_.default_loop_passes);
    out += ",\"upper_loop_passes\":" + std::to_string(cfg_.default_loop_passes);
    out += ",\"loop_max_passes\":" + std::to_string(arch.upper_loop.max_passes);
    out += ",\"max_seq\":" + std::to_string(cfg_.max_ctx);
    const auto passes = engine_.packed_pass_stats();
    out += ",\"packed_pass\":{\"on\":" + std::string(engine_.can_pack(2u) ? "true" : "false") +
           ",\"max_words\":" + std::to_string(cfg_.pass_words) +
           ",\"passes\":" + std::to_string(passes.passes) +
           ",\"prompts\":" + std::to_string(passes.rows) +
           ",\"words\":" + std::to_string(passes.words) +
           ",\"most_prompts\":" + std::to_string(passes.most_rows) + "}";
    out += ",\"elastic_kv\":" + std::string(cfg_.elastic_global_kv ? "true" : "false");
    if (cfg_.elastic_global_kv) {
      const uint64_t full_b = engine_.elastic_full_bytes();
      out += ",\"elastic_full_bytes\":" + std::to_string(full_b);
      out += ",\"kv_resident_bytes\":" + std::to_string(full_b);
    }
    out += ",\"mem_available_bytes\":" + std::to_string(read_host_mem_available_bytes());
    out += ",\"max_body_bytes\":" + std::to_string(cfg_.max_body_bytes);
    out += ",\"choice_lm\":" + std::string(engine_.has_choice_lm() ? "true" : "false");
    out += ",\"choice_span\":" + std::string(engine_.has_choice_span() ? "true" : "false");
    out += ",\"choice_span_xopt\":" + std::string(engine_.has_choice_span_xopt() ? "true" : "false");
    out += ",\"choice_span_s15\":" + std::string(engine_.has_choice_span_s15() ? "true" : "false");
    out += ",\"kv_unshare_upper\":" + std::string(engine_.has_kv_unshare_upper() ? "true" : "false");
    out += ",\"kv_unshare_rank\":" + std::to_string(engine_.kv_unshare_rank());
    out += ",\"xval_num\":" + std::string(engine_.has_xval_num() ? "true" : "false");
    out += ",\"compare_facts\":" + std::string(compare_facts_active() ? "true" : "false");
    out += ",\"compare_facts_tail\":" + std::string(compare_facts_tail_active() ? "true" : "false");
    out += ",\"choice_rev_margin\":" + json_double(cfg_.choice_rev_margin);
    out += ",\"duel_top2_margin\":" + json_double(cfg_.duel_top2_margin);
    out += ",\"fewshot_debias_gamma\":" + json_double(cfg_.fewshot_debias_gamma);
    out += ",\"fewshot_zs_fuse\":" + json_double(cfg_.fewshot_zs_fuse);
    out += ",\"fewshot_ttt_lam\":" + json_double(cfg_.fewshot_ttt_lam);
    out += ",\"fewshot_ttt_ridge\":" + json_double(cfg_.fewshot_ttt_ridge);
    out += ",\"fewshot_ttt_alpha\":" + json_double(cfg_.fewshot_ttt_alpha);
    out += ",\"fewshot_ttt_ridge_l14\":" + std::string(cfg_.fewshot_ttt_ridge_l14 ? "true" : "false");
    out += ",\"fewshot_ttt_sym\":" + std::string(cfg_.fewshot_ttt_sym ? "true" : "false");
    out += ",\"fewshot_ttt_loocv\":" + std::string(cfg_.fewshot_ttt_loocv ? "true" : "false");
    out += ",\"rubric_verify_w\":" + json_double(cfg_.rubric_verify_w);
    out += ",\"rubric_verify_margin\":" + json_double(cfg_.rubric_verify_margin);
    out += ",\"hoist_letters\":" + std::string(cfg_.hoist_letters ? "true" : "false");
    out += ",\"bidirectional_full\":" +
           std::string(engine_.arch().bidirectional_full ? "true" : "false");
    out += ",\"choice_perms\":" + std::to_string(cfg_.choice_perms);
    out += ",\"think_tokens\":" + std::to_string(cfg_.default_think_tokens);
    out += ",\"think_margin\":" + json_double(cfg_.default_think_margin);
    out += ",\"think_logpool_w\":" + json_double(cfg_.default_think_logpool_w);
    out += ",\"think_calc\":" + std::string(cfg_.default_think_calc ? "true" : "false");
    out += ",\"think_chains\":" + std::to_string(cfg_.default_think_chains);
    out += ",\"think_temp\":" + json_double(cfg_.default_think_temp);
    out += ",\"sandwich_ask\":" + json_quote(sandwich_ask_mode_name(cfg_.sandwich_ask));
    out += ",\"audio_event_sidecar\":" + json_quote(cfg_.audio_event_sidecar ? "on" : "off");
    out += ",\"audio_event_ready\":" + std::string(audio_event_ready_ ? "true" : "false");
    out += ",\"prompt_style\":" + json_quote(prompt_style_);
    out += ",\"route_path\":" + json_quote(cfg_.route_path);
    out += ",\"route_profile_loaded\":" + std::string(route_profile_.loaded() ? "true" : "false");
    out += ",\"route_profile_full\":" + std::string(route_profile_.has_full_profile() ? "true" : "false");
    if (!cfg_.route_profile_variant.empty()) {
      out += ",\"route_profile_variant\":" + json_quote(cfg_.route_profile_variant);
    }
    out += ",\"triggers_loaded\":" + std::string(triggers_.loaded_from_file() ? "true" : "false");
    if (score_trim_tilt_) {
      out += ",\"score_trim_tilt\":" + json_double(*score_trim_tilt_);
    }
    if (cfg_.abstain_threshold) {
      out += ",\"abstain_threshold\":" + json_double(*cfg_.abstain_threshold);
    }
    const bool video_ready = vision_ready_ && ingest_tools_.has_ffmpeg();
    const bool pdf_ready =
        vision_ready_ && (ingest_tools_.has_pdftoppm() || ingest_tools_.has_mutool());
    out += ",\"modalities\":{\"vision\":" + std::string(vision_ready_ ? "true" : "false") +
           ",\"audio\":" + std::string(audio_ready_ ? "true" : "false") +
           ",\"video\":" + std::string(video_ready ? "true" : "false") +
           ",\"pdf\":" + std::string(pdf_ready ? "true" : "false") + "}";
    out += ",\"organs\":[\"score\",\"ns\",\"noul\",\"choice\",\"urgency\"]";
    out += ",\"substrates\":[\"default_temps\",\"score_trim\",\"triggers\",\"facts\","
           "\"journal_rules\",\"route_profile\",\"upper_loop\"]";
    out += ",\"memory\":{";
    out += "\"host_mapped_bytes\":" + std::to_string(vram.host_mapped_bytes);
    out += ",\"host_rss_bytes\":" + std::to_string(rss);
    out += ",\"host_staging_bytes\":" + std::to_string(vram.host_staging_bytes);
    out += ",\"device_alloc_bytes\":" + std::to_string(dev_alloc);
    out += ",\"device_peak_high_water_bytes\":" + std::to_string(dev_peak);
    out += ",\"device_kv_bytes\":" + std::to_string(vram.device_kv_bytes);
    out += ",\"device_scratch_bytes\":" + std::to_string(vram.device_scratch_bytes);
    out += ",\"media_scratch_bytes\":" + std::to_string(media_scratch);
    out += ",\"media_cache_bytes\":" + std::to_string(media_lru_.current_bytes());
    out += ",\"unified_memory\":" + std::string(vram.unified_memory ? "true" : "false");
    out += "}}";
    return out;
  }

  [[nodiscard]] std::string props_json() const {
    const std::string h = health_json();
    std::string out = h.substr(0, h.size() - 1);
    out += ",\"total_slots\":" + std::to_string(cfg_.max_slots);
    out += ",\"prefix_cache_entries\":" + std::to_string(prefix_cache_.size());
    out += "}";
    return out;
  }

  [[nodiscard]] std::string slots_json() const {
    std::lock_guard<std::mutex> lk(slot_mu_);
    std::string out = "[";
    for (size_t i = 0; i < slot_states_.size(); ++i) {
      if (i > 0) out.push_back(',');
      const auto& s = slot_states_[i];
      out += "{\"id\":" + std::to_string(s.slot_id) +
             ",\"seq_len\":" + std::to_string(s.seq_len) +
             ",\"in_use\":" + std::string(s.in_use ? "true" : "false") +
             ",\"scope_id\":" + std::to_string(s.scope_id) + "}";
    }
    out += "]";
    return out;
  }

  [[nodiscard]] std::string models_json() const {
    return "{\"object\":\"list\",\"data\":[{\"id\":" + json_quote(cfg_.model_alias) +
           ",\"object\":\"model\",\"created\":" + std::to_string(created_epoch_) +
           ",\"owned_by\":\"kps-annul\"}]}";
  }

  // -------------------------------------------------------------------------
  // HTTP Endpoints
  // -------------------------------------------------------------------------

  ChatPathResult handle_decide_request(HttpRequest&& req) {
    return handle_decide_or_advise(std::move(req), false);
  }

  ChatPathResult handle_advise_request(HttpRequest&& req) {
    return handle_decide_or_advise(std::move(req), true);
  }

  // POST /v1/systemone (TypeSafe/Jev format): translate to the shared decide
  // pipeline, then remap answers to the systemone shape. The forward-pass /
  // permutation / loop pipeline lives once in handle_decide_or_advise.
  ChatPathResult handle_systemone_request(HttpRequest&& req) {
    if (!initialized_) {
      return error_result(503, "NanoMmServer is not initialized", "service_unavailable");
    }
    kps::keel::gemma4::JsonValue root;
    std::string jerr;
    if (!kps::keel::gemma4::parse_json(req.body_view(), root, jerr) || !root.as_object()) {
      return error_result(400, "request body must be a valid JSON object", "invalid_request_error");
    }
    const auto state = root.get_str("state").value_or(root.get_str("input").value_or(std::string_view{}));
    if (state.empty()) {
      return error_result(400, "'state' (or 'input') must be a non-empty string", "invalid_request_error");
    }
    const auto* qobj = root.get("questions") ? root.get("questions")->as_object() : nullptr;
    if (!qobj || qobj->empty()) {
      return error_result(400, "'questions' must be a non-empty JSON object", "invalid_request_error");
    }
    // Build the translated decide request, preserving request order of questions.
    std::string body = "{\"state\":" + json_quote(state) + ",\"questions\":{";
    bool first_q = true;
    for (const auto& [qid, qv] : *qobj) {
      if (!qv.as_object()) {
        return error_result(400, "question '" + qid + "' must be a JSON object", "invalid_request_error");
      }
      const std::string qtype = std::string(qv.get_str("type").value_or(""));
      if (qtype != "choice" && qtype != "noul" && qtype != "score") {
        return error_result(400, "question '" + qid + "' has unknown type '" + qtype + "'",
                            "invalid_request_error");
      }
      std::string ask = std::string(qv.get_str("instructions").value_or(""));
      const auto* crit = qv.get("criteria");
      std::string crit_json;
      if (qtype == "choice") {
        if (!crit || crit->is_null()) {
          return error_result(400, "question '" + qid + "' requires 'criteria'", "invalid_request_error");
        }
        if (const auto* co = crit->as_object()) {
          // Fallback: {"options": [...]} list of keys.
          if (const auto opts_it = co->find("options"); opts_it != co->end()) {
            const auto* arr = opts_it->second.as_array();
            if (!arr || arr->empty()) {
              return error_result(400, "question '" + qid + "' has empty choices", "invalid_request_error");
            }
            crit_json = "{";
            bool first_c = true;
            for (const auto& v : *arr) {
              if (!first_c) crit_json.push_back(',');
              first_c = false;
              crit_json += json_quote(json_value_to_str(v)) + ":\"\"";
            }
            crit_json.push_back('}');
          } else {
            crit_json = "{";
            bool first_c = true;
            std::vector<std::pair<std::string, std::string>> crit_examples;
            std::vector<std::string> ckeys = crit->ordered_keys();
            if (ckeys.empty()) {
              for (const auto& [k, _] : *co) ckeys.push_back(k);
              std::sort(ckeys.begin(), ckeys.end());
            }
            for (const auto& k : ckeys) {
              const auto& v = co->at(k);
              std::string desc, ex;
              if (!sys1_crit_desc(v, desc, ex)) {
                return error_result(400, "question '" + qid + "' has malformed criteria for '" + k + "'",
                                    "invalid_request_error");
              }
              if (!ex.empty()) crit_examples.emplace_back(k, ex);
              if (!first_c) crit_json.push_back(',');
              first_c = false;
              crit_json += json_quote(k) + ":" + json_quote(desc);
            }
            crit_json.push_back('}');
            if (!crit_examples.empty()) {
              std::sort(crit_examples.begin(), crit_examples.end());
              ask += "\n\nSolved examples of this decision (the inputs below are not the input to decide):";
              for (size_t ei = 0; ei < crit_examples.size(); ++ei) {
                ask += "\n\nExample " + std::to_string(ei + 1) + ".\nInput: " +
                       crit_examples[ei].second + "\nAnswer: " + crit_examples[ei].first;
              }
            }
          }
        } else if (const auto* arr = crit->as_array()) {
          if (arr->empty()) {
            return error_result(400, "question '" + qid + "' has empty choices", "invalid_request_error");
          }
          crit_json = "{";
          bool first_c = true;
          for (const auto& v : *arr) {
            if (!first_c) crit_json.push_back(',');
            first_c = false;
            crit_json += json_quote(json_value_to_str(v)) + ":\"\"";
          }
          crit_json.push_back('}');
        } else {
          return error_result(400, "question '" + qid + "' requires object or array 'criteria'",
                              "invalid_request_error");
        }
        if (crit_json == "{}") {
          return error_result(400, "question '" + qid + "' has empty choices", "invalid_request_error");
        }
      } else if (qtype == "score") {
        const kps::keel::gemma4::JsonValue::Array* levels = nullptr;
        if (crit && crit->as_object()) levels = crit->get("levels") ? crit->get("levels")->as_array() : nullptr;
        if (!levels || levels->empty()) {
          return error_result(400, "question '" + qid + "' requires non-empty criteria.levels",
                              "invalid_request_error");
        }
        crit_json = "[";
        bool first_c = true;
        for (const auto& v : *levels) {
          if (!first_c) crit_json.push_back(',');
          first_c = false;
          crit_json += json_quote(json_value_to_str(v));
        }
        crit_json.push_back(']');
      } else {  // noul
        if (crit && crit->as_object()) {
          crit_json = "{";
          bool first_c = true;
          for (const auto& [k, v] : *crit->as_object()) {
            if (!first_c) crit_json.push_back(',');
            first_c = false;
            crit_json += json_quote(k) + ":" + json_quote(json_value_to_str(v));
          }
          crit_json.push_back('}');
        }
      }
      if (!first_q) body.push_back(',');
      first_q = false;
      body += json_quote(qid) + ":{\"type\":" + json_quote(qtype) + ",\"ask\":" + json_quote(ask);
      if (!crit_json.empty()) body += ",\"criteria\":" + crit_json;
      body.push_back('}');
    }
    body += "}";
    {
      int fwd_status = 200;
      std::string fwd_err;
      if (!append_forwarded_readout_params(root, body, fwd_status, fwd_err)) {
        return error_result(fwd_status, fwd_err, "invalid_request_error");
      }
    }
    body += "}";
    HttpRequest sub;
    sub.method = "POST";
    sub.target = "/v1/decide";
    sub.body = std::move(body);
    sub.transport_cancelled = req.transport_cancelled;
    auto res = handle_decide_or_advise(std::move(sub), false);
    if (res.http_status != 200) return res;
    kps::keel::gemma4::JsonValue resp;
    if (!kps::keel::gemma4::parse_json(res.body, resp, jerr) || !resp.as_object()) {
      return error_result(500, "decide pipeline returned an unparseable response", "engine_error");
    }
    const auto* answers = resp.get("answers") ? resp.get("answers")->as_object() : nullptr;
    if (!answers) return error_result(500, "decide pipeline returned no answers", "engine_error");
    std::string out = "{\"model\":" + json_quote(cfg_.model_alias) + ",\"answers\":{";
    bool first_a = true;
    for (const auto& [qid, qv] : *qobj) {
      const auto it = answers->find(qid);
      if (it == answers->end()) {
        return error_result(500, "decide pipeline returned no answer for '" + qid + "'", "engine_error");
      }
      const auto& src = it->second;
      const std::string qtype = std::string(qv.get_str("type").value_or(""));
      if (!first_a) out.push_back(',');
      first_a = false;
      out += json_quote(qid) + ":";
      if (qtype == "noul") {
        const double pyes = src.get_f64("noul").value_or(0.0);
        const double pno = 1.0 - pyes;
        out += "{\"type\":\"noul\",\"value\":" + json_double(pyes) +
               ",\"probability\":" + json_double(pyes) +
               ",\"choice\":" + json_quote(pyes >= pno ? "yes" : "no") +
               ",\"probabilities\":{\"yes\":" + json_double(pyes) + ",\"no\":" + json_double(pno) +
               "},\"confidence\":" + json_double(std::max(pyes, pno)) + "}";
      } else if (qtype == "score") {
        const auto* probs = src.get("probabilities") ? src.get("probabilities")->as_object() : nullptr;
        const auto* legend = src.get("legend") ? src.get("legend")->as_object() : nullptr;
        std::string best_level;
        double best_p = -1.0;
        std::string prob_json = "{";
        bool first_p = true;
        if (probs) {
          for (const auto& [idx, pv] : *probs) {
            const double p = pv.as_number() ?  *pv.as_number() : 0.0;
            const std::string lvl =
                (legend && legend->count(idx)) ? json_value_to_str(legend->at(idx)) : idx;
            if (p > best_p) { best_p = p; best_level = lvl; }
            if (!first_p) prob_json.push_back(',');
            first_p = false;
            prob_json += json_quote(lvl) + ":" + json_double(p);
          }
        }
        prob_json.push_back('}');
        out += "{\"type\":\"score\",\"score\":" + json_quote(best_level) +
               ",\"choice\":" + json_quote(best_level) +
               ",\"probabilities\":" + prob_json +
               ",\"confidence\":" + json_double(std::max(0.0, best_p)) + "}";
      } else {
        const auto* probs = src.get("probabilities") ? src.get("probabilities")->as_object() : nullptr;
        std::string prob_json = "{";
        bool first_p = true;
        if (probs) {
          for (const auto& [k, pv] : *probs) {
            if (!first_p) prob_json.push_back(',');
            first_p = false;
            prob_json += json_quote(k) + ":" + json_double(pv.as_number() ?  *pv.as_number() : 0.0);
          }
        }
        prob_json.push_back('}');
        out += "{\"type\":\"choice\",\"choice\":" +
               json_quote(src.get_str("choice").value_or("")) +
               ",\"probabilities\":" + prob_json +
               ",\"confidence\":" + json_double(src.get_f64("confidence").value_or(0.0)) + "}";
      }
    }
    out += "},\"usage\":{\"input_tokens\":" +
           std::to_string(resp.get("usage") ? resp.get("usage")->get_i64("input_tokens").value_or(0) : 0) +
           ",\"thought_tokens\":" +
           std::to_string(resp.get("usage") ? resp.get("usage")->get_i64("thought_tokens").value_or(0) : 0) +
           ",\"output_tokens\":0}}";
    ChatPathResult r;
    r.http_status = 200;
    r.body = std::move(out);
    return r;
  }

  // POST /v1/decisions (OpenAI Decisions format): same shared pipeline as
  // /v1/systemone; answers are an array in request order.
  ChatPathResult handle_decisions_request(HttpRequest&& req) {
    if (!initialized_) {
      return error_result(503, "NanoMmServer is not initialized", "service_unavailable");
    }
    kps::keel::gemma4::JsonValue root;
    std::string jerr;
    if (!kps::keel::gemma4::parse_json(req.body_view(), root, jerr) || !root.as_object()) {
      return error_result(400, "request body must be a valid JSON object", "invalid_request_error");
    }
    const auto state = root.get_str("input").value_or(root.get_str("state").value_or(std::string_view{}));
    if (state.empty()) {
      return error_result(400, "'input' (or 'state') must be a non-empty string", "invalid_request_error");
    }
    const auto* qarr = root.get("questions") ? root.get("questions")->as_array() : nullptr;
    if (!qarr || qarr->empty()) {
      return error_result(400, "'questions' must be a non-empty array", "invalid_request_error");
    }
    struct DecQ { std::string name, type, ask; std::vector<std::pair<std::string, std::string>> choices; };
    std::vector<DecQ> parsed;
    for (const auto& qv : *qarr) {
      if (!qv.as_object()) {
        return error_result(400, "each question must be a JSON object", "invalid_request_error");
      }
      DecQ dq;
      dq.name = std::string(qv.get_str("name").value_or(""));
      dq.type = std::string(qv.get_str("type").value_or(""));
      dq.ask = std::string(qv.get_str("instructions").value_or(qv.get_str("ask").value_or("")));
      if (dq.name.empty()) {
        return error_result(400, "each question requires a 'name'", "invalid_request_error");
      }
      if (dq.type != "choice" && dq.type != "noul" && dq.type != "score") {
        return error_result(400, "question '" + dq.name + "' has unknown type '" + dq.type + "'",
                            "invalid_request_error");
      }
      if (const auto* carr = qv.get("choices") ? qv.get("choices")->as_array() : nullptr) {
        for (const auto& cv : *carr) {
          if (!cv.as_object()) {
            return error_result(400, "question '" + dq.name + "' has malformed 'choices'",
                                "invalid_request_error");
          }
          dq.choices.emplace_back(std::string(cv.get_str("value").value_or("")),
                                   std::string(cv.get_str("description").value_or("")));
        }
      }
      if (dq.type != "noul" && dq.choices.empty()) {
        return error_result(400, "question '" + dq.name + "' has empty choices", "invalid_request_error");
      }
      for (const auto& [v, _] : dq.choices) {
        if (v.empty()) {
          return error_result(400, "question '" + dq.name + "' has a choice with no value",
                              "invalid_request_error");
        }
      }
      parsed.push_back(std::move(dq));
    }
    std::string body = "{\"state\":" + json_quote(state) + ",\"questions\":{";
    for (size_t i = 0; i < parsed.size(); ++i) {
      if (i) body.push_back(',');
      const auto& dq = parsed[i];
      body += json_quote(dq.name) + ":{\"type\":" + json_quote(dq.type) + ",\"ask\":" + json_quote(dq.ask);
      if (!dq.choices.empty()) {
        body += ",\"criteria\":{";
        for (size_t j = 0; j < dq.choices.size(); ++j) {
          if (j) body.push_back(',');
          body += json_quote(dq.choices[j].first) + ":" + json_quote(dq.choices[j].second);
        }
        body.push_back('}');
      }
      body.push_back('}');
    }
    body += "}";
    {
      int fwd_status = 200;
      std::string fwd_err;
      if (!append_forwarded_readout_params(root, body, fwd_status, fwd_err)) {
        return error_result(fwd_status, fwd_err, "invalid_request_error");
      }
    }
    body += "}";
    HttpRequest sub;
    sub.method = "POST";
    sub.target = "/v1/decide";
    sub.body = std::move(body);
    sub.transport_cancelled = req.transport_cancelled;
    auto res = handle_decide_or_advise(std::move(sub), false);
    if (res.http_status != 200) return res;
    kps::keel::gemma4::JsonValue resp;
    if (!kps::keel::gemma4::parse_json(res.body, resp, jerr) || !resp.as_object()) {
      return error_result(500, "decide pipeline returned an unparseable response", "engine_error");
    }
    const auto* answers = resp.get("answers") ? resp.get("answers")->as_object() : nullptr;
    if (!answers) return error_result(500, "decide pipeline returned no answers", "engine_error");
    std::string out = "{\"model\":" + json_quote(cfg_.model_alias) + ",\"answers\":[";
    for (size_t i = 0; i < parsed.size(); ++i) {
      if (i) out.push_back(',');
      const auto& dq = parsed[i];
      const auto it = answers->find(dq.name);
      if (it == answers->end()) {
        return error_result(500, "decide pipeline returned no answer for '" + dq.name + "'", "engine_error");
      }
      const auto& src = it->second;
      if (dq.type == "noul") {
        const double pyes = src.get_f64("noul").value_or(0.0);
        const double pno = 1.0 - pyes;
        out += "{\"type\":\"noul\",\"name\":" + json_quote(dq.name) +
               ",\"value\":" + json_double(pyes) +
               ",\"probability\":" + json_double(pyes) +
               ",\"choice\":" + json_quote(pyes >= pno ? "yes" : "no") +
               ",\"probabilities\":[{\"value\":\"yes\",\"probability\":" + json_double(pyes) +
               "},{\"value\":\"no\",\"probability\":" + json_double(pno) + "}]," +
               "\"confidence\":" + json_double(std::max(pyes, pno)) + "}";
      } else {
        const auto* probs = src.get("probabilities") ? src.get("probabilities")->as_object() : nullptr;
        std::string prob_json = "[";
        bool first_p = true;
        std::string best_key;
        double best_p = -1.0;
        if (probs) {
          for (const auto& [k, pv] : *probs) {
            const double p = pv.as_number() ?  *pv.as_number() : 0.0;
            if (p > best_p) { best_p = p; best_key = k; }
            if (!first_p) prob_json.push_back(',');
            first_p = false;
            prob_json += "{\"value\":" + json_quote(k) + ",\"probability\":" + json_double(p) + "}";
          }
        }
        prob_json.push_back(']');
        out += "{\"type\":" + json_quote(dq.type) + ",\"name\":" + json_quote(dq.name) +
               ",\"choice\":" + json_quote(src.get_str("choice").value_or(best_key));
        if (dq.type == "score") {
          out += ",\"score\":" + json_quote(src.get_str("choice").value_or(best_key));
        }
        out += ",\"probabilities\":" + prob_json +
               ",\"confidence\":" + json_double(std::max(0.0, best_p)) + "}";
      }
    }
    out += "],\"usage\":{\"input_tokens\":" +
           std::to_string(resp.get("usage") ? resp.get("usage")->get_i64("input_tokens").value_or(0) : 0) +
           ",\"thought_tokens\":" +
           std::to_string(resp.get("usage") ? resp.get("usage")->get_i64("thought_tokens").value_or(0) : 0) +
           ",\"output_tokens\":0}}";
    ChatPathResult r;
    r.http_status = 200;
    r.body = std::move(out);
    return r;
  }

  // Extract a choice description: plain string, or {"what": ..., "examples": [...]}.
  // Appends "e1; e2" to examples_out when examples are present.
  static bool sys1_crit_desc(const kps::keel::gemma4::JsonValue& v, std::string& desc, std::string& examples_out) {
    if (const auto* s = v.as_string()) { desc = *s; return true; }
    if (const auto* o = v.as_object()) {
      if (const auto w = o->find("what"); w != o->end()) {
        if (const auto* s = w->second.as_string()) desc = *s;
        else desc = json_value_to_str(w->second);
        if (const auto e = o->find("examples"); e != o->end()) {
          if (const auto* arr = e->second.as_array()) {
            bool first = true;
            for (const auto& ex : *arr) {
              if (!first) examples_out += "; ";
              first = false;
              examples_out += json_value_to_str(ex);
            }
          }
        }
        return true;
      }
      return false;
    }
    if (v.is_null()) { desc.clear(); return true; }
    return false;
  }

  // Hoist DecideBench-style worked-example blocks ("Solved examples of this decision...") from
  // `ask` into a canonical (answer, input)-sorted prefix BEFORE `state`, keeping the bare question
  // in `ask`. Zero-shot or non-matching prompts are left 100% bit-for-bit untouched.
  // Proven +8.00 pp on DecideBench v2 few-shot (58.00% -> 66.00%) and enables KV prefix caching.
 public:
  struct FewShotExample {
    std::string state;
    std::string label;
  };

  struct FewShotContext {
    bool found{false};
    std::string bare_ask;
    std::string target_state;
    std::vector<FewShotExample> examples;
  };

  [[nodiscard]] size_t prior_cache_size() const {
    std::lock_guard<std::mutex> lk(prior_cache_mu_);
    return prior_lru_map_.size();
  }

  [[nodiscard]] size_t support_cache_size() const {
    std::lock_guard<std::mutex> lk(support_cache_mu_);
    return support_lru_map_.size();
  }

  [[nodiscard]] uint64_t support_cache_hits() const noexcept {
    return support_cache_hits_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] uint64_t support_cache_misses() const noexcept {
    return support_cache_misses_.load(std::memory_order_relaxed);
  }

  static std::string_view trim_sv_ws(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' ||
                           sv.front() == '\n')) {
      sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' ||
                           sv.back() == '\n')) {
      sv.remove_suffix(1);
    }
    return sv;
  }

  static size_t find_example_marker(std::string_view body, size_t from,
                                    bool require_dot) noexcept {
    size_t cur = from;
    while (cur < body.size()) {
      const size_t ep = body.find("Example ", cur);
      if (ep == std::string_view::npos) return std::string_view::npos;
      const bool ok_prev =
          (ep == 0u) || (body[ep - 1u] == '\n') || (body[ep - 1u] == ' ') ||
          (body[ep - 1u] == '\t') || (body[ep - 1u] == '#');
      size_t p = ep + 8u;
      if (!ok_prev || p >= body.size() || !std::isdigit(static_cast<unsigned char>(body[p]))) {
        cur = p;
        continue;
      }
      while (p < body.size() && std::isdigit(static_cast<unsigned char>(body[p]))) ++p;
      if (p < body.size() && (body[p] == '.' || (!require_dot && body[p] == ':'))) {
        return ep;
      }
      cur = p;
    }
    return std::string_view::npos;
  }

  // Strip optional leading active-option letter prefix (`A) `, `C) `, etc.) from a worked-example
  // answer label so letter-bound hoisted prompts round-trip cleanly back to canonical keys.
  static std::string_view strip_choice_letter_prefix(std::string_view label) noexcept {
    const std::string_view tr = trim_sv_ws(label);
    if (tr.size() >= 3u && tr[1] == ')' && tr[2] == ' ' &&
        kps::keel::gemma4::kChoiceOptionLabels.find(tr[0]) != std::string_view::npos) {
      return trim_sv_ws(tr.substr(3u));
    }
    return tr;
  }

  // Shared parser for DecideBench ("Example N.\nInput: ...\nAnswer: ...") and
  // compact ("Example N: ... Answer: ...") worked-example blocks.
  static size_t parse_example_entries(std::string_view body, bool strict_hoist,
                                      std::vector<FewShotExample>& out_exs) {
    out_exs.clear();
    size_t cur = 0u;
    size_t end_pos = 0u;
    while (cur < body.size()) {
      const size_t ep = find_example_marker(body, cur, strict_hoist);
      if (ep == std::string_view::npos) break;
      size_t p = ep + 8u;
      while (p < body.size() && std::isdigit(static_cast<unsigned char>(body[p]))) ++p;
      ++p;  // skip '.' or ':'
      const size_t next_ep = find_example_marker(body, p, strict_hoist);
      const size_t limit = (next_ep == std::string_view::npos) ? body.size() : next_ep;

      size_t in_start = std::string_view::npos;
      const size_t ip = body.find("\nInput:", p);
      if (ip != std::string_view::npos && ip < limit) {
        in_start = ip + 7u;
      } else if (!strict_hoist) {
        size_t ws = p;
        while (ws < limit && (body[ws] == ' ' || body[ws] == '\t' || body[ws] == '\r' ||
                              body[ws] == '\n')) {
          ++ws;
        }
        if (limit - ws >= 6u && body.substr(ws, 6u) == "Input:") {
          in_start = ws + 6u;
        } else {
          in_start = ws;
        }
      } else {
        break;
      }

      size_t ap = body.find("\nAnswer:", in_start);
      if (ap == std::string_view::npos || ap >= limit) {
        if (strict_hoist) break;
        ap = body.find(" Answer:", in_start);
        if (ap == std::string_view::npos || ap >= limit) {
          cur = limit;
          continue;
        }
      }
      const size_t ans_start = ap + 8u;
      size_t ans_end = body.find('\n', ans_start);
      if (ans_end == std::string_view::npos || ans_end > limit) ans_end = limit;
      const std::string_view in_sv = trim_sv_ws(body.substr(in_start, ap - in_start));
      const std::string_view ans_sv =
          strip_choice_letter_prefix(body.substr(ans_start, ans_end - ans_start));
      if (!in_sv.empty() && !ans_sv.empty()) {
        out_exs.push_back({std::string(in_sv), std::string(ans_sv)});
        end_pos = ans_end;
      }
      cur = (ans_end >= body.size()) ? body.size()
                                     : (body[ans_end] == '\n' ? ans_end + 1u : ans_end);
    }
    return end_pos;
  }

  static bool find_fewshot_header(std::string_view text, bool include_compact,
                                  size_t& out_pos, std::string_view& out_hdr) noexcept {
    static constexpr std::string_view kHoistHeaders[] = {
        "Solved examples of this decision (the inputs below are not the input to decide):",
        "Solved examples of this decision, for reference (not the input to decide):",
        "Solved examples of this decision",
    };
    static constexpr std::string_view kCompactHeaders[] = {
        "Worked examples:",
        "### Examples:",
        "### Examples",
        "Examples:",
        "### Example",
    };
    out_pos = std::string_view::npos;
    out_hdr = {};
    auto scan = [&](std::string_view h, bool check_boundary) {
      size_t from = 0u;
      while (from < text.size()) {
        const size_t p = text.find(h, from);
        if (p == std::string_view::npos) break;
        bool ok = true;
        if (check_boundary && p > 0u) {
          const char prev = text[p - 1u];
          ok = (prev == '\n' || prev == '\r' || prev == ' ' || prev == '\t');
        }
        if (ok && h == "### Example") {
          const size_t after = p + h.size();
          ok = (after < text.size() &&
                (text[after] == ' ' || text[after] == '\t' || text[after] == ':'));
        }
        if (ok) {
          if (out_pos == std::string_view::npos || p < out_pos ||
              (p == out_pos && h.size() > out_hdr.size())) {
            out_pos = p;
            out_hdr = h;
          }
          break;
        }
        from = p + 1u;
      }
    };
    for (const auto h : kHoistHeaders) scan(h, false);
    if (include_compact) {
      for (const auto h : kCompactHeaders) scan(h, true);
    }
    return out_pos != std::string_view::npos;
  }

  static bool find_target_split_marker(std::string_view text, size_t from,
                                       size_t& out_pos, size_t& out_end) noexcept {
    static constexpr std::string_view kMarkers[] = {
        "now decide this input:",
        "current case:",
        "now decide:",
        "now evaluate:",
        "now classify:",
        "now answer:",
        "input to decide:",
        "target input:",
        "test input:",
    };
    size_t line_start = from;
    while (line_start < text.size()) {
      size_t line_end = text.find('\n', line_start);
      if (line_end == std::string_view::npos) line_end = text.size();
      const std::string_view line = trim_sv_ws(text.substr(line_start, line_end - line_start));
      if (!line.empty()) {
        const std::string low = ascii_lower(line);
        for (const auto m : kMarkers) {
          if (low.size() >= m.size() && low.compare(0u, m.size(), m) == 0) {
            out_pos = line_start;
            // Advance past the matched marker prefix (same byte length for ASCII).
            const size_t raw_off = text.substr(line_start, line_end - line_start).find_first_not_of(" \t\r");
            out_end = line_start + (raw_off == std::string_view::npos ? 0u : raw_off) + m.size();
            return true;
          }
        }
      }
      line_start = (line_end >= text.size()) ? text.size() : (line_end + 1u);
    }
    return false;
  }

  // Extract structured worked examples + zero-shot (target_state, bare_ask) from either
  // `style=ask` (examples embedded in `ask`) or `style=prefix` (examples embedded in `state`).
  static FewShotContext extract_fewshot_context(std::string_view state, std::string_view ask) {
    FewShotContext ctx;

    // 1. style=ask: header or headerless Example block inside `ask`.
    {
      size_t hpos = std::string_view::npos;
      std::string_view hdr;
      if (find_fewshot_header(ask, /*include_compact=*/true, hpos, hdr)) {
        const std::string_view body =
            (hdr == "### Example") ? ask.substr(hpos) : ask.substr(hpos + hdr.size());
        std::vector<FewShotExample> exs;
        (void)parse_example_entries(body, /*strict_hoist=*/false, exs);
        if (!exs.empty()) {
          ctx.found = true;
          ctx.bare_ask = std::string(trim_sv_ws(ask.substr(0u, hpos)));
          ctx.target_state = std::string(state);
          ctx.examples = std::move(exs);
          return ctx;
        }
      } else {
        const size_t ep = find_example_marker(ask, 0u, /*require_dot=*/false);
        if (ep != std::string_view::npos) {
          std::vector<FewShotExample> exs;
          (void)parse_example_entries(ask.substr(ep), /*strict_hoist=*/false, exs);
          if (!exs.empty()) {
            ctx.found = true;
            ctx.bare_ask = std::string(trim_sv_ws(ask.substr(0u, ep)));
            ctx.target_state = std::string(state);
            ctx.examples = std::move(exs);
            return ctx;
          }
        }
      }
    }

    // 2. style=prefix: header or headerless Example block inside `state`, followed by target.
    {
      size_t hpos = std::string_view::npos;
      std::string_view hdr;
      size_t body_start = std::string_view::npos;
      size_t pre_end = 0u;
      if (find_fewshot_header(state, /*include_compact=*/true, hpos, hdr)) {
        body_start = (hdr == "### Example") ? hpos : (hpos + hdr.size());
        pre_end = hpos;
      } else {
        const size_t ep = find_example_marker(state, 0u, /*require_dot=*/false);
        if (ep != std::string_view::npos) {
          body_start = ep;
          pre_end = ep;
        }
      }
      if (body_start != std::string_view::npos) {
        size_t tpos = std::string_view::npos;
        size_t tend = std::string_view::npos;
        std::vector<FewShotExample> exs;
        std::string_view target_sv;
        if (find_target_split_marker(state, body_start, tpos, tend)) {
          (void)parse_example_entries(state.substr(body_start, tpos - body_start),
                                      /*strict_hoist=*/false, exs);
          target_sv = trim_sv_ws(state.substr(tend));
        } else {
          const size_t end_rel =
              parse_example_entries(state.substr(body_start), /*strict_hoist=*/false, exs);
          if (!exs.empty() && body_start + end_rel < state.size()) {
            target_sv = trim_sv_ws(state.substr(body_start + end_rel));
          }
        }
        if (!exs.empty() && !target_sv.empty()) {
          ctx.found = true;
          const std::string_view trimmed_ask = trim_sv_ws(ask);
          ctx.bare_ask = trimmed_ask.empty() ? std::string(trim_sv_ws(state.substr(0u, pre_end)))
                                             : std::string(trimmed_ask);
          ctx.target_state = std::string(target_sv);
          ctx.examples = std::move(exs);
          return ctx;
        }
      }
    }

    return ctx;
  }

  static int match_option_key(std::string_view raw_label,
                              const std::vector<std::string>& keys) {
    const std::string_view trimmed = trim_sv_ws(raw_label);
    if (trimmed.empty()) return -1;
    for (size_t i = 0u; i < keys.size(); ++i) {
      if (keys[i] == trimmed) return static_cast<int>(i);
    }
    const std::string low = ascii_lower(trimmed);
    for (size_t i = 0u; i < keys.size(); ++i) {
      if (ascii_lower(trim_sv_ws(keys[i])) == low) return static_cast<int>(i);
    }
    return -1;
  }

  static std::vector<double> center_f64(std::vector<double> v) {
    if (v.empty()) return v;
    double mean = 0.0;
    for (double x : v) mean += x;
    mean /= static_cast<double>(v.size());
    for (double& x : v) x -= mean;
    return v;
  }

  // Strictly convex K-variable Sinkhorn/Platt calibration bias on zero-shot support logits:
  //   b* = argmin_{sum b = 0} -(1/M) sum_m log softmax(z_m + b)_{y_m} + lam * ||b||_2^2
  // 200 steps of zero-sum projected gradient descent (lr = 0.25, stability-clamped for large lam).
  static std::vector<double> solve_convex_support_bias(
      const std::vector<std::vector<double>>& z_support,
      const std::vector<size_t>& y_support,
      size_t num_classes,
      double lam) {
    if (num_classes == 0u || z_support.empty() || z_support.size() != y_support.size() ||
        !std::isfinite(lam) || lam < 0.0) {
      return std::vector<double>(num_classes, 0.0);
    }
    const size_t m_cnt = z_support.size();
    for (size_t m = 0u; m < m_cnt; ++m) {
      if (z_support[m].size() != num_classes || y_support[m] >= num_classes) {
        return std::vector<double>(num_classes, 0.0);
      }
      for (double v : z_support[m]) {
        if (!std::isfinite(v)) return std::vector<double>(num_classes, 0.0);
      }
    }
    std::vector<double> b(num_classes, 0.0);
    std::vector<double> grad(num_classes, 0.0);
    std::vector<double> shifted(num_classes, 0.0);
    std::vector<double> probs(num_classes, 0.0);
    const double inv_m = 1.0 / static_cast<double>(m_cnt);
    const double step_lr = std::min(0.25, 1.0 / (0.5 + 2.0 * lam + 1e-6));
    for (int step = 0; step < 200; ++step) {
      std::fill(grad.begin(), grad.end(), 0.0);
      for (size_t m = 0u; m < m_cnt; ++m) {
        double mx = -std::numeric_limits<double>::infinity();
        for (size_t c = 0u; c < num_classes; ++c) {
          const double s = z_support[m][c] + b[c];
          shifted[c] = s;
          if (s > mx) mx = s;
        }
        double sum_exp = 0.0;
        for (size_t c = 0u; c < num_classes; ++c) {
          const double e = std::exp(shifted[c] - mx);
          probs[c] = e;
          sum_exp += e;
        }
        if (!std::isfinite(sum_exp) || sum_exp <= 0.0) {
          return std::vector<double>(num_classes, 0.0);
        }
        const double inv_s = 1.0 / sum_exp;
        for (size_t c = 0u; c < num_classes; ++c) {
          grad[c] += probs[c] * inv_s;
        }
        grad[y_support[m]] -= 1.0;
      }
      double sum_b = 0.0;
      for (size_t c = 0u; c < num_classes; ++c) {
        b[c] -= step_lr * (grad[c] * inv_m + 2.0 * lam * b[c]);
        if (!std::isfinite(b[c])) return std::vector<double>(num_classes, 0.0);
        sum_b += b[c];
      }
      const double mean_b = sum_b / static_cast<double>(num_classes);
      for (double& v : b) v -= mean_b;
    }
    return b;
  }

  static constexpr size_t kKernelRidgeMaxSupport = 64u;

  // Closed-form centered/L2-normalized Kernel Ridge over final decision-token hidden states
  // with arbitrary [M, K] target matrix (e.g., zero-sum calibrated residuals Y_onehot - P_cal_zs
  // or one-hot labels). M <= 64, Gaussian elimination with partial pivoting; zero-centered output.
  static std::vector<double> solve_kernel_ridge_targets(
      const std::vector<std::vector<float>>& support_h,
      const std::vector<double>& target_matrix,
      const std::vector<float>& target_h,
      size_t num_classes,
      double mu = 0.25) {
    if (num_classes == 0u || support_h.empty() || support_h.size() > kKernelRidgeMaxSupport ||
        target_matrix.size() != support_h.size() * num_classes || target_h.empty() ||
        !std::isfinite(mu) || mu <= 0.0) {
      return std::vector<double>(num_classes, 0.0);
    }
    const size_t m_cnt = support_h.size();
    const size_t h_dim = target_h.size();
    for (float v : target_h) {
      if (!std::isfinite(v)) return std::vector<double>(num_classes, 0.0);
    }
    for (double v : target_matrix) {
      if (!std::isfinite(v)) return std::vector<double>(num_classes, 0.0);
    }
    for (size_t m = 0u; m < m_cnt; ++m) {
      if (support_h[m].size() != h_dim) {
        return std::vector<double>(num_classes, 0.0);
      }
      for (float v : support_h[m]) {
        if (!std::isfinite(v)) return std::vector<double>(num_classes, 0.0);
      }
    }

    // 1. Center across support set to remove shared boilerplate / common-mode offset.
    std::vector<double> mean_supp(h_dim, 0.0);
    for (size_t m = 0u; m < m_cnt; ++m) {
      for (size_t d = 0u; d < h_dim; ++d) mean_supp[d] += static_cast<double>(support_h[m][d]);
    }
    const double inv_m = 1.0 / static_cast<double>(m_cnt);
    for (double& v : mean_supp) v *= inv_m;

    auto center_norm = [&](const std::vector<float>& raw, std::vector<double>& out) {
      out.resize(h_dim);
      double norm2 = 0.0;
      for (size_t d = 0u; d < h_dim; ++d) {
        const double c = static_cast<double>(raw[d]) - mean_supp[d];
        out[d] = c;
        norm2 += c * c;
      }
      const double inv_n = 1.0 / (std::sqrt(norm2) + 1e-6);
      for (double& v : out) v *= inv_n;
    };

    std::vector<std::vector<double>> h_supp(m_cnt);
    for (size_t m = 0u; m < m_cnt; ++m) center_norm(support_h[m], h_supp[m]);
    std::vector<double> h_tgt;
    center_norm(target_h, h_tgt);

    // 2. Build (G + mu * I) and copy [M, K] target RHS.
    std::vector<double> mat(m_cnt * m_cnt, 0.0);
    std::vector<double> rhs = target_matrix;
    for (size_t i = 0u; i < m_cnt; ++i) {
      for (size_t j = i; j < m_cnt; ++j) {
        double dot = 0.0;
        for (size_t d = 0u; d < h_dim; ++d) dot += h_supp[i][d] * h_supp[j][d];
        mat[i * m_cnt + j] = dot;
        mat[j * m_cnt + i] = dot;
      }
      mat[i * m_cnt + i] += mu;
    }

    // 3. Gaussian elimination with partial pivoting on M x M system with K RHS columns.
    for (size_t col = 0u; col < m_cnt; ++col) {
      size_t piv = col;
      double piv_abs = std::abs(mat[col * m_cnt + col]);
      for (size_t row = col + 1u; row < m_cnt; ++row) {
        const double cand = std::abs(mat[row * m_cnt + col]);
        if (cand > piv_abs) {
          piv_abs = cand;
          piv = row;
        }
      }
      if (!std::isfinite(piv_abs) || piv_abs < 1e-12) {
        return std::vector<double>(num_classes, 0.0);
      }
      if (piv != col) {
        for (size_t k = col; k < m_cnt; ++k) {
          std::swap(mat[col * m_cnt + k], mat[piv * m_cnt + k]);
        }
        for (size_t c = 0u; c < num_classes; ++c) {
          std::swap(rhs[col * num_classes + c], rhs[piv * num_classes + c]);
        }
      }
      const double diag = mat[col * m_cnt + col];
      for (size_t row = col + 1u; row < m_cnt; ++row) {
        const double factor = mat[row * m_cnt + col] / diag;
        mat[row * m_cnt + col] = 0.0;
        for (size_t k = col + 1u; k < m_cnt; ++k) {
          mat[row * m_cnt + k] -= factor * mat[col * m_cnt + k];
        }
        for (size_t c = 0u; c < num_classes; ++c) {
          rhs[row * num_classes + c] -= factor * rhs[col * num_classes + c];
        }
      }
    }
    for (size_t row_rev = m_cnt; row_rev > 0u; --row_rev) {
      const size_t row = row_rev - 1u;
      const double diag = mat[row * m_cnt + row];
      for (size_t c = 0u; c < num_classes; ++c) {
        double sum = rhs[row * num_classes + c];
        for (size_t k = row + 1u; k < m_cnt; ++k) {
          sum -= mat[row * m_cnt + k] * rhs[k * num_classes + c];
        }
        const double val = sum / diag;
        if (!std::isfinite(val)) return std::vector<double>(num_classes, 0.0);
        rhs[row * num_classes + c] = val;
      }
    }

    // 4. Score target s_ridge = A^T k(x) and center to zero mean.
    std::vector<double> scores(num_classes, 0.0);
    for (size_t m = 0u; m < m_cnt; ++m) {
      double km = 0.0;
      for (size_t d = 0u; d < h_dim; ++d) km += h_tgt[d] * h_supp[m][d];
      for (size_t c = 0u; c < num_classes; ++c) {
        scores[c] += rhs[m * num_classes + c] * km;
      }
    }
    scores = center_f64(std::move(scores));
    for (double v : scores) {
      if (!std::isfinite(v)) return std::vector<double>(num_classes, 0.0);
    }
    return scores;
  }

  // Convenience wrapper for one-hot prototype targets (`solve_kernel_ridge_targets`).
  static std::vector<double> solve_kernel_ridge_prototype(
      const std::vector<std::vector<float>>& support_h,
      const std::vector<size_t>& support_y,
      const std::vector<float>& target_h,
      size_t num_classes,
      double mu = 0.25) {
    if (num_classes == 0u || support_h.size() != support_y.size()) {
      return std::vector<double>(num_classes, 0.0);
    }
    std::vector<double> y_onehot(support_h.size() * num_classes, 0.0);
    for (size_t m = 0u; m < support_y.size(); ++m) {
      if (support_y[m] >= num_classes) return std::vector<double>(num_classes, 0.0);
      y_onehot[m * num_classes + support_y[m]] = 1.0;
    }
    return solve_kernel_ridge_targets(support_h, y_onehot, target_h, num_classes, mu);
  }

  // Center `l14_mean_hidden` by the per-request task mean across ALL `M` support examples + target
  // (`M + 1` vectors), center `l34` across the support set, L2-normalize each block independently,
  // then concatenate `[L2_norm(h_l14 - mean_l14_task) ; L2_norm(h_l34 - mean_l34_supp)]` into
  // `[M][2*H]` support vectors and `[2*H]` target vector for `solve_kernel_ridge_targets`.
  static bool build_concat_l14_l34_ridge_features(
      const std::vector<std::vector<float>>& support_l14,
      const std::vector<float>& target_l14,
      const std::vector<std::vector<float>>& support_l34,
      const std::vector<float>& target_l34,
      std::vector<std::vector<float>>& out_support,
      std::vector<float>& out_target) {
    out_support.clear();
    out_target.clear();
    const size_t m_cnt = support_l14.size();
    if (m_cnt == 0u || support_l34.size() != m_cnt || target_l14.empty() || target_l34.empty()) {
      return false;
    }
    const size_t d14 = target_l14.size();
    const size_t d34 = target_l34.size();
    auto check_block = [&](const std::vector<std::vector<float>>& supp,
                           const std::vector<float>& tgt, size_t dim) {
      for (float v : tgt) {
        if (!std::isfinite(v)) return false;
      }
      for (const auto& row : supp) {
        if (row.size() != dim) return false;
        for (float v : row) {
          if (!std::isfinite(v)) return false;
        }
      }
      return true;
    };
    if (!check_block(support_l14, target_l14, d14) ||
        !check_block(support_l34, target_l34, d34)) {
      return false;
    }

    auto compute_task_mean = [&](const std::vector<std::vector<float>>& supp,
                                 const std::vector<float>& tgt, size_t dim) {
      std::vector<double> mean(dim, 0.0);
      for (const auto& row : supp) {
        for (size_t d = 0u; d < dim; ++d) mean[d] += static_cast<double>(row[d]);
      }
      for (size_t d = 0u; d < dim; ++d) mean[d] += static_cast<double>(tgt[d]);
      const double inv_n = 1.0 / static_cast<double>(m_cnt + 1u);
      for (double& v : mean) v *= inv_n;
      return mean;
    };
    auto compute_supp_mean = [&](const std::vector<std::vector<float>>& supp, size_t dim) {
      std::vector<double> mean(dim, 0.0);
      for (const auto& row : supp) {
        for (size_t d = 0u; d < dim; ++d) mean[d] += static_cast<double>(row[d]);
      }
      const double inv_m = 1.0 / static_cast<double>(m_cnt);
      for (double& v : mean) v *= inv_m;
      return mean;
    };
    const auto mean14 = compute_task_mean(support_l14, target_l14, d14);
    const auto mean34 = compute_supp_mean(support_l34, d34);

    auto write_normed = [](const std::vector<float>& raw, const std::vector<double>& mean,
                           float* dst) {
      const size_t dim = raw.size();
      double norm2 = 0.0;
      for (size_t d = 0u; d < dim; ++d) {
        const double c = static_cast<double>(raw[d]) - mean[d];
        norm2 += c * c;
      }
      const double inv_n = 1.0 / (std::sqrt(norm2) + 1e-6);
      for (size_t d = 0u; d < dim; ++d) {
        dst[d] = static_cast<float>((static_cast<double>(raw[d]) - mean[d]) * inv_n);
      }
    };

    const size_t total_d = d14 + d34;
    out_support.resize(m_cnt, std::vector<float>(total_d, 0.0f));
    for (size_t m = 0u; m < m_cnt; ++m) {
      write_normed(support_l14[m], mean14, out_support[m].data());
      write_normed(support_l34[m], mean34, out_support[m].data() + d14);
    }
    out_target.assign(total_d, 0.0f);
    write_normed(target_l14, mean14, out_target.data());
    write_normed(target_l34, mean34, out_target.data() + d14);
    return true;
  }

  // Two-pass Modified Gram-Schmidt orthonormalization of the active K rows of `choice_e_letters`
  // into Q_E in R^{K' x H} (K' <= K <= 10).
  static std::vector<std::vector<double>> orthonormalize_choice_subspace(
      const std::vector<float>& e_letters,
      size_t num_active_rows,
      size_t h_dim) {
    std::vector<std::vector<double>> basis;
    if (h_dim == 0u || num_active_rows == 0u || e_letters.size() < h_dim) return basis;
    const size_t avail_rows = e_letters.size() / h_dim;
    const size_t k_rows = std::min(num_active_rows, avail_rows);
    basis.reserve(k_rows);
    for (size_t r = 0u; r < k_rows; ++r) {
      std::vector<double> v(h_dim, 0.0);
      const float* src = e_letters.data() + r * h_dim;
      bool finite_ok = true;
      for (size_t d = 0u; d < h_dim; ++d) {
        if (!std::isfinite(src[d])) {
          finite_ok = false;
          break;
        }
        v[d] = static_cast<double>(src[d]);
      }
      if (!finite_ok) continue;
      for (int pass = 0; pass < 2; ++pass) {
        for (const auto& q : basis) {
          double dot = 0.0;
          for (size_t d = 0u; d < h_dim; ++d) dot += q[d] * v[d];
          for (size_t d = 0u; d < h_dim; ++d) v[d] -= dot * q[d];
        }
      }
      double n2 = 0.0;
      for (double x : v) n2 += x * x;
      const double n = std::sqrt(n2);
      if (std::isfinite(n) && n > 1e-12) {
        const double inv_n = 1.0 / n;
        for (double& x : v) x *= inv_n;
        basis.push_back(std::move(v));
      }
    }
    return basis;
  }

  // Project out the predicted-letter collapse subspace: h_perp = h - Q_E^T (Q_E h).
  static std::vector<float> project_out_subspace(
      const std::vector<float>& h,
      const std::vector<std::vector<double>>& basis) {
    if (basis.empty() || h.empty()) return h;
    const size_t h_dim = h.size();
    std::vector<double> v(h_dim, 0.0);
    for (size_t d = 0u; d < h_dim; ++d) v[d] = static_cast<double>(h[d]);
    for (const auto& q : basis) {
      if (q.size() != h_dim) continue;
      double dot = 0.0;
      for (size_t d = 0u; d < h_dim; ++d) dot += q[d] * v[d];
      for (size_t d = 0u; d < h_dim; ++d) v[d] -= dot * q[d];
    }
    std::vector<float> out(h_dim, 0.0f);
    for (size_t d = 0u; d < h_dim; ++d) out[d] = static_cast<float>(v[d]);
    return out;
  }

  // Build centered L2-normalized Gram matrix G [M x M] and target kernel k [M].
  static bool build_centered_l2_gram_and_target(
      const std::vector<std::vector<float>>& support_h,
      const std::vector<float>& target_h,
      bool task_mean_center,
      std::vector<double>& out_G,
      std::vector<double>& out_k) {
    out_G.clear();
    out_k.clear();
    const size_t m_cnt = support_h.size();
    if (m_cnt == 0u || m_cnt > kKernelRidgeMaxSupport || target_h.empty()) return false;
    const size_t h_dim = target_h.size();
    for (float v : target_h) {
      if (!std::isfinite(v)) return false;
    }
    for (const auto& row : support_h) {
      if (row.size() != h_dim) return false;
      for (float v : row) {
        if (!std::isfinite(v)) return false;
      }
    }
    std::vector<double> mean(h_dim, 0.0);
    for (const auto& row : support_h) {
      for (size_t d = 0u; d < h_dim; ++d) mean[d] += static_cast<double>(row[d]);
    }
    if (task_mean_center) {
      for (size_t d = 0u; d < h_dim; ++d) mean[d] += static_cast<double>(target_h[d]);
    }
    const double inv_n = 1.0 / static_cast<double>(task_mean_center ? (m_cnt + 1u) : m_cnt);
    for (double& x : mean) x *= inv_n;

    auto center_norm = [&](const std::vector<float>& raw, std::vector<double>& dst) {
      dst.resize(h_dim);
      double norm2 = 0.0;
      for (size_t d = 0u; d < h_dim; ++d) {
        const double c = static_cast<double>(raw[d]) - mean[d];
        dst[d] = c;
        norm2 += c * c;
      }
      const double inv_l = 1.0 / (std::sqrt(norm2) + 1e-6);
      for (double& x : dst) x *= inv_l;
    };
    std::vector<std::vector<double>> u_supp(m_cnt);
    for (size_t m = 0u; m < m_cnt; ++m) center_norm(support_h[m], u_supp[m]);
    std::vector<double> u_tgt;
    center_norm(target_h, u_tgt);

    out_G.assign(m_cnt * m_cnt, 0.0);
    for (size_t i = 0u; i < m_cnt; ++i) {
      for (size_t j = i; j < m_cnt; ++j) {
        double dot = 0.0;
        for (size_t d = 0u; d < h_dim; ++d) dot += u_supp[i][d] * u_supp[j][d];
        out_G[i * m_cnt + j] = dot;
        out_G[j * m_cnt + i] = dot;
      }
    }
    out_k.assign(m_cnt, 0.0);
    for (size_t m = 0u; m < m_cnt; ++m) {
      double dot = 0.0;
      for (size_t d = 0u; d < h_dim; ++d) dot += u_tgt[d] * u_supp[m][d];
      out_k[m] = dot;
    }
    return true;
  }

  // Solve dense linear system A * X = B in-place via Gaussian elimination with partial pivoting.
  // A is [m x m], B is [m x n_rhs] row-major (overwritten with X).
  static bool solve_dense_linear_f64(
      std::vector<double>& a,
      std::vector<double>& b,
      size_t m,
      size_t n_rhs) {
    if (m == 0u || n_rhs == 0u || a.size() != m * m || b.size() != m * n_rhs) return false;
    for (size_t col = 0u; col < m; ++col) {
      size_t piv = col;
      double piv_abs = std::abs(a[col * m + col]);
      for (size_t row = col + 1u; row < m; ++row) {
        const double cand = std::abs(a[row * m + col]);
        if (cand > piv_abs) {
          piv_abs = cand;
          piv = row;
        }
      }
      if (!std::isfinite(piv_abs) || piv_abs < 1e-12) return false;
      if (piv != col) {
        for (size_t k = col; k < m; ++k) std::swap(a[col * m + k], a[piv * m + k]);
        for (size_t c = 0u; c < n_rhs; ++c) std::swap(b[col * n_rhs + c], b[piv * n_rhs + c]);
      }
      const double diag = a[col * m + col];
      for (size_t row = col + 1u; row < m; ++row) {
        const double factor = a[row * m + col] / diag;
        a[row * m + col] = 0.0;
        for (size_t k = col + 1u; k < m; ++k) a[row * m + k] -= factor * a[col * m + k];
        for (size_t c = 0u; c < n_rhs; ++c) b[row * n_rhs + c] -= factor * b[col * n_rhs + c];
      }
    }
    for (size_t rev = m; rev > 0u; --rev) {
      const size_t row = rev - 1u;
      const double diag = a[row * m + row];
      for (size_t c = 0u; c < n_rhs; ++c) {
        double sum = b[row * n_rhs + c];
        for (size_t k = row + 1u; k < m; ++k) sum -= a[row * m + k] * b[k * n_rhs + c];
        const double val = sum / diag;
        if (!std::isfinite(val)) return false;
        b[row * n_rhs + c] = val;
      }
    }
    return true;
  }

  struct LoocvTttResult {
    bool gated_on{false};
    double alpha_star{0.0};
    double gamma_star{0.0};
    double w14_star{0.0};
    double mu_star{0.25};
    double l0_nll{0.0};
    double best_loo{0.0};
    double acc_supp_zs{0.0};
    std::vector<double> b_star;
    std::vector<double> delta_target;
  };

  // Exact Closed-Form Golub-Heath-Wahba LOOCV Per-Task TTT Gating over:
  //   alpha in {0.0, 0.5, 1.0}, gamma in {0.0, 0.75, 1.5, 3.0},
  //   w14 in {0.0, 0.5, 1.0} (if G14 available else {0.0}), mu in {0.25, 1.0}.
  // Strict Gate: forces (alpha*=0, gamma*=0) unless min L_loo < L_loo(0,0) - 0.01.
  static LoocvTttResult solve_ttt_loocv(
      const std::vector<std::vector<double>>& z_supp,
      const std::vector<size_t>& y_supp,
      size_t num_classes,
      double lam,
      const std::vector<double>& g34p,
      const std::vector<double>& k34p,
      const std::vector<double>& g14 = {},
      const std::vector<double>& k14 = {}) {
    LoocvTttResult res;
    res.b_star.assign(num_classes, 0.0);
    res.delta_target.assign(num_classes, 0.0);
    const size_t m_cnt = z_supp.size();
    if (num_classes == 0u || m_cnt < 2u || y_supp.size() != m_cnt ||
        !std::isfinite(lam) || lam < 0.0) {
      return res;
    }
    for (size_t m = 0u; m < m_cnt; ++m) {
      if (z_supp[m].size() != num_classes || y_supp[m] >= num_classes) return res;
      for (double v : z_supp[m]) {
        if (!std::isfinite(v)) return res;
      }
    }

    // 1. Baseline zero-shot support accuracy & NLL = L_loo(0, 0).
    size_t correct = 0u;
    double l0_sum = 0.0;
    for (size_t m = 0u; m < m_cnt; ++m) {
      size_t best_c = 0u;
      for (size_t c = 1u; c < num_classes; ++c) {
        if (z_supp[m][c] > z_supp[m][best_c]) best_c = c;
      }
      if (best_c == y_supp[m]) ++correct;
      const auto lp = log_softmax_f64(z_supp[m]);
      l0_sum -= lp[y_supp[m]];
    }
    const double inv_m = 1.0 / static_cast<double>(m_cnt);
    res.acc_supp_zs = static_cast<double>(correct) * inv_m;
    res.l0_nll = l0_sum * inv_m;
    res.best_loo = res.l0_nll;

    // 2. Exact LOO convex support bias b*_{-m} for each m = 0..M-1.
    std::vector<std::vector<double>> b_loo(m_cnt);
    std::vector<std::vector<double>> z_minus(m_cnt - 1u);
    std::vector<size_t> y_minus(m_cnt - 1u);
    for (size_t m = 0u; m < m_cnt; ++m) {
      size_t dst = 0u;
      for (size_t j = 0u; j < m_cnt; ++j) {
        if (j == m) continue;
        z_minus[dst] = z_supp[j];
        y_minus[dst] = y_supp[j];
        ++dst;
      }
      b_loo[m] = solve_convex_support_bias(z_minus, y_minus, num_classes, lam);
    }

    static constexpr std::array<double, 3> kAlphas = {0.0, 0.5, 1.0};
    static constexpr std::array<double, 4> kGammas = {0.0, 0.75, 1.5, 3.0};
    static constexpr std::array<double, 2> kMus = {0.25, 1.0};

    const bool has_g34p = (g34p.size() == m_cnt * m_cnt && k34p.size() == m_cnt);
    const bool has_g14 = (has_g34p && g14.size() == m_cnt * m_cnt && k14.size() == m_cnt);
    std::vector<double> w14_grid;
    if (has_g14) {
      w14_grid = {0.0, 0.5, 1.0};
    } else {
      w14_grid = {0.0};
    }

    // 3. Precompute LOO residual matrix R(alpha)[m, c] = 1[c == y_m] - softmax(z_m + alpha*b_{-m})[c].
    std::array<std::vector<double>, 3> r_by_alpha;
    for (size_t ai = 0u; ai < kAlphas.size(); ++ai) {
      const double a = kAlphas[ai];
      r_by_alpha[ai].assign(m_cnt * num_classes, 0.0);
      std::vector<double> z_cal(num_classes, 0.0);
      for (size_t m = 0u; m < m_cnt; ++m) {
        for (size_t c = 0u; c < num_classes; ++c) z_cal[c] = z_supp[m][c] + a * b_loo[m][c];
        const auto p_cal = softmax_f64(z_cal);
        for (size_t c = 0u; c < num_classes; ++c) {
          r_by_alpha[ai][m * num_classes + c] = (c == y_supp[m] ? 1.0 : 0.0) - p_cal[c];
        }
      }
    }

    double best_score = res.l0_nll;
    double best_alpha = 0.0;
    double best_gamma = 0.0;
    double best_w14 = 0.0;
    double best_mu = 0.25;

    // 4a. Evaluate gamma == 0.0 candidates (pure bias b*_{-m}).
    std::vector<double> z_eval(num_classes, 0.0);
    for (size_t ai = 0u; ai < kAlphas.size(); ++ai) {
      const double a = kAlphas[ai];
      double nll_sum = 0.0;
      for (size_t m = 0u; m < m_cnt; ++m) {
        for (size_t c = 0u; c < num_classes; ++c) z_eval[c] = z_supp[m][c] + a * b_loo[m][c];
        const auto lp = log_softmax_f64(z_eval);
        nll_sum -= lp[y_supp[m]];
      }
      const double score = nll_sum * inv_m + 0.02 * (a * a);
      if (score < best_score) {
        best_score = score;
        best_alpha = a;
        best_gamma = 0.0;
        best_w14 = 0.0;
        best_mu = 0.25;
      }
    }

    // 4b. Evaluate gamma > 0.0 candidates with exact Golub-Heath-Wahba LOO hat matrix H = G (G + mu I)^{-1}.
    if (has_g34p) {
      std::vector<double> g_comb(m_cnt * m_cnt, 0.0);
      std::vector<double> mat_lhs(m_cnt * m_cnt, 0.0);
      std::vector<double> hat_h(m_cnt * m_cnt, 0.0);
      std::vector<std::vector<double>> s_loo(m_cnt, std::vector<double>(num_classes, 0.0));
      for (double w14 : w14_grid) {
        for (size_t i = 0u; i < m_cnt * m_cnt; ++i) {
          g_comb[i] = has_g14 ? ((1.0 - w14) * g34p[i] + w14 * g14[i]) : g34p[i];
        }
        for (double mu : kMus) {
          mat_lhs = g_comb;
          for (size_t m = 0u; m < m_cnt; ++m) mat_lhs[m * m_cnt + m] += mu;
          hat_h = g_comb;
          if (!solve_dense_linear_f64(mat_lhs, hat_h, m_cnt, m_cnt)) continue;

          for (size_t ai = 0u; ai < kAlphas.size(); ++ai) {
            const double a = kAlphas[ai];
            const auto& r_mat = r_by_alpha[ai];
            // Exact Golub-Heath-Wahba LOO: s_loo[m] = center(((H R)[m] - H[m,m] R[m]) / max(1 - H[m,m], 1e-6))
            for (size_t m = 0u; m < m_cnt; ++m) {
              const double hmm = hat_h[m * m_cnt + m];
              const double denom = std::max(1.0 - hmm, 1e-6);
              const double inv_d = 1.0 / denom;
              double mean_s = 0.0;
              for (size_t c = 0u; c < num_classes; ++c) {
                double hr_mc = 0.0;
                for (size_t j = 0u; j < m_cnt; ++j) {
                  hr_mc += hat_h[m * m_cnt + j] * r_mat[j * num_classes + c];
                }
                const double val = (hr_mc - hmm * r_mat[m * num_classes + c]) * inv_d;
                s_loo[m][c] = val;
                mean_s += val;
              }
              mean_s /= static_cast<double>(num_classes);
              for (size_t c = 0u; c < num_classes; ++c) s_loo[m][c] -= mean_s;
            }

            for (size_t gi = 1u; gi < kGammas.size(); ++gi) {
              const double gam = kGammas[gi];
              double nll_sum = 0.0;
              for (size_t m = 0u; m < m_cnt; ++m) {
                for (size_t c = 0u; c < num_classes; ++c) {
                  z_eval[c] = z_supp[m][c] + a * b_loo[m][c] + gam * s_loo[m][c];
                }
                const auto lp = log_softmax_f64(z_eval);
                nll_sum -= lp[y_supp[m]];
              }
              const double score = nll_sum * inv_m + 0.02 * (a * a + gam * gam);
              if (score < best_score) {
                best_score = score;
                best_alpha = a;
                best_gamma = gam;
                best_w14 = w14;
                best_mu = mu;
              }
            }
          }
        }
      }
    }

    res.best_loo = best_score;
    // 5. Strict Gate: only activate if LOOCV strictly beats baseline by > 0.01 nats.
    if (best_score >= res.l0_nll - 0.01) {
      res.gated_on = false;
      res.alpha_star = 0.0;
      res.gamma_star = 0.0;
      return res;
    }

    res.gated_on = true;
    res.alpha_star = best_alpha;
    res.gamma_star = best_gamma;
    res.w14_star = best_w14;
    res.mu_star = best_mu;

    // 6. Fit full-support bias b* and (if gamma* > 0) full-support Kernel Ridge on (G*, k_tgt*, mu*).
    res.b_star = solve_convex_support_bias(z_supp, y_supp, num_classes, lam);
    for (size_t c = 0u; c < num_classes; ++c) {
      res.delta_target[c] = best_alpha * res.b_star[c];
    }
    if (best_gamma > 0.0 && has_g34p) {
      std::vector<double> r_full(m_cnt * num_classes, 0.0);
      std::vector<double> z_cal(num_classes, 0.0);
      for (size_t m = 0u; m < m_cnt; ++m) {
        for (size_t c = 0u; c < num_classes; ++c) {
          z_cal[c] = z_supp[m][c] + best_alpha * res.b_star[c];
        }
        const auto p_cal = softmax_f64(z_cal);
        for (size_t c = 0u; c < num_classes; ++c) {
          r_full[m * num_classes + c] = (c == y_supp[m] ? 1.0 : 0.0) - p_cal[c];
        }
      }
      std::vector<double> mat_lhs(m_cnt * m_cnt, 0.0);
      std::vector<double> k_comb(m_cnt, 0.0);
      for (size_t i = 0u; i < m_cnt * m_cnt; ++i) {
        mat_lhs[i] = has_g14 ? ((1.0 - best_w14) * g34p[i] + best_w14 * g14[i]) : g34p[i];
      }
      for (size_t m = 0u; m < m_cnt; ++m) {
        mat_lhs[m * m_cnt + m] += best_mu;
        k_comb[m] = has_g14 ? ((1.0 - best_w14) * k34p[m] + best_w14 * k14[m]) : k34p[m];
      }
      if (solve_dense_linear_f64(mat_lhs, r_full, m_cnt, num_classes)) {
        std::vector<double> s_tgt(num_classes, 0.0);
        for (size_t m = 0u; m < m_cnt; ++m) {
          for (size_t c = 0u; c < num_classes; ++c) {
            s_tgt[c] += r_full[m * num_classes + c] * k_comb[m];
          }
        }
        s_tgt = center_f64(std::move(s_tgt));
        for (size_t c = 0u; c < num_classes; ++c) {
          if (std::isfinite(s_tgt[c])) {
            res.delta_target[c] += best_gamma * s_tgt[c];
          }
        }
      }
    }
    return res;
  }

  // Build State-Last Shared-Prefix + K ultra-short binary verification tails for the
  // Rubric Verifier: all K option definitions come FIRST (preserving mutual exclusion &
  // precedence), then Question, then Case State at the VERY END so all 28 sliding-512
  // layers attend equally to ~485 tokens of Case State across every candidate tail.
  static void build_rubric_verify_prompts(
      std::string_view prompt_style,
      std::string_view target_state,
      std::string_view bare_ask,
      const std::vector<std::pair<std::string, std::string>>& options,
      bool supports_emdash,
      std::string& out_prefix,
      std::vector<std::string>& out_tails) {
    const bool is_chat = (prompt_style == "gemma4-chat");
    const std::string_view dash = supports_emdash ? " \xe2\x80\x94 " : " - ";

    out_prefix.clear();
    if (is_chat) {
      out_prefix +=
          "<|turn>system\nYou are a calibrated single-pass decision engine. Read the state, "
          "question, and labeled options, then output only the single letter of the best "
          "option.<turn|>\n<|turn>user\n";
    }
    out_prefix += "All Candidate Options (mutually exclusive):\n";
    for (size_t k = 0u; k < options.size(); ++k) {
      out_prefix += std::to_string(k + 1u);
      out_prefix += ") ";
      out_prefix += options[k].first;
      if (!options[k].second.empty()) {
        out_prefix.append(dash);
        out_prefix += options[k].second;
      }
      out_prefix.push_back('\n');
    }
    if (!trim_ws(bare_ask).empty()) {
      out_prefix += "\nQuestion: ";
      out_prefix.append(bare_ask);
      out_prefix.push_back('\n');
    }
    out_prefix += "\nCase State:\n";
    out_prefix.append(target_state);
    out_prefix += "\n\n";

    out_tails.clear();
    out_tails.reserve(options.size());
    for (size_t k = 0u; k < options.size(); ++k) {
      std::string tail;
      tail += "Question: Candidate Option: ";
      tail += options[k].first;
      if (!options[k].second.empty()) {
        tail.append(dash);
        tail += options[k].second;
      }
      tail += "\nDoes the Case State satisfy ALL required conditions and precedence rules for '";
      tail += options[k].first;
      tail += "'?\n\nOptions:\n"
              "A) yes: All required conditions, thresholds, and precedence rules hold.\n"
              "B) no: At least one condition fails or a higher-precedence option applies.";
      if (is_chat) {
        tail += "\n\nAnswer with the single letter (A-B) of the best option:<turn|>\n<|turn>model\n";
      } else {
        tail += "\nAnswer:";
      }
      out_tails.push_back(std::move(tail));
    }
  }

  static bool hoist_fewshot_examples_to_prefix(
      std::string& state,
      std::string& ask,
      const std::vector<std::pair<std::string, std::string>>* options = nullptr) {
    size_t hpos = std::string_view::npos;
    std::string_view header;
    std::vector<FewShotExample> parsed_exs;
    std::string bare_ask_str;
    std::string target_state_str;

    if (find_fewshot_header(ask, /*include_compact=*/false, hpos, header)) {
      const std::string_view body = std::string_view(ask).substr(hpos + header.size());
      (void)parse_example_entries(body, /*strict_hoist=*/true, parsed_exs);
      if (parsed_exs.empty()) return false;
      const std::string_view bare_ask = trim_sv_ws(std::string_view(ask).substr(0, hpos));
      bare_ask_str.assign(bare_ask.data(), bare_ask.size());
      target_state_str = state;
    } else if (options != nullptr && !options->empty() &&
               find_fewshot_header(state, /*include_compact=*/false, hpos, header)) {
      size_t tpos = std::string_view::npos;
      size_t tend = std::string_view::npos;
      if (!find_target_split_marker(state, hpos + header.size(), tpos, tend)) return false;
      const std::string_view body =
          std::string_view(state).substr(hpos + header.size(), tpos - (hpos + header.size()));
      (void)parse_example_entries(body, /*strict_hoist=*/true, parsed_exs);
      if (parsed_exs.empty()) return false;
      const std::string_view trimmed_ask = trim_sv_ws(ask);
      if (!trimmed_ask.empty()) {
        bare_ask_str.assign(trimmed_ask.data(), trimmed_ask.size());
      } else {
        const std::string_view pre_ask = trim_sv_ws(std::string_view(state).substr(0, hpos));
        bare_ask_str.assign(pre_ask.data(), pre_ask.size());
      }
      const std::string_view tgt_sv = trim_sv_ws(std::string_view(state).substr(tend));
      target_state_str.assign(tgt_sv.data(), tgt_sv.size());
    } else {
      return false;
    }

    struct HoistItem {
      std::string label;
      std::string input;
      int opt_idx{-1};
      size_t rank{0u};
    };
    std::vector<HoistItem> items;
    items.reserve(parsed_exs.size());
    if (options != nullptr && !options->empty()) {
      std::vector<std::string> opt_keys;
      opt_keys.reserve(options->size());
      for (const auto& kv : *options) opt_keys.push_back(kv.first);
      for (auto& ex : parsed_exs) {
        const int idx = match_option_key(ex.label, opt_keys);
        const size_t rank = (idx >= 0) ? static_cast<size_t>(idx) : options->size();
        items.push_back({std::move(ex.label), std::move(ex.state), idx, rank});
      }
      std::stable_sort(items.begin(), items.end(),
                       [](const HoistItem& a, const HoistItem& b) { return a.rank < b.rank; });
    } else {
      for (auto& ex : parsed_exs) {
        items.push_back({std::move(ex.label), std::move(ex.state), -1, 0u});
      }
      std::sort(items.begin(), items.end(), [](const HoistItem& a, const HoistItem& b) {
        if (a.label != b.label) return a.label < b.label;
        return a.input < b.input;
      });
    }

    std::string prefix;
    if (!bare_ask_str.empty()) {
      prefix.append(bare_ask_str);
      prefix += "\n\n";
    }
    prefix.append(header);
    for (size_t i = 0; i < items.size(); ++i) {
      prefix += "\n\nExample " + std::to_string(i + 1) + ".\nInput: " + items[i].input +
                "\nAnswer: ";
      if (items[i].opt_idx >= 0 &&
          static_cast<size_t>(items[i].opt_idx) < kps::keel::gemma4::kMaxChoiceOptions) {
        prefix.push_back(
            kps::keel::gemma4::choice_option_label(static_cast<size_t>(items[i].opt_idx)));
        prefix += ") ";
      }
      prefix += items[i].label;
    }
    prefix += "\n\nNow decide this input:\n";
    prefix += target_state_str;
    state = std::move(prefix);
    ask = std::move(bare_ask_str);
    return true;
  }

  // Deterministic SplitMix64 PRNG for reproducible stochastic S1.5 thought chains.
  struct DeterministicRng {
    uint64_t state;
    explicit DeterministicRng(uint64_t seed) noexcept : state(seed) {}
    uint64_t next_u64() noexcept {
      uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
      return z ^ (z >> 31);
    }
    double next_unit() noexcept {
      return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
  };

  [[nodiscard]] static uint64_t derive_thought_chain_seed(std::string_view prompt,
                                                          int32_t chain_idx) noexcept {
    const auto dig = kps::keel::gemma4::sha256_bytes(
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(prompt.data()), prompt.size()));
    uint64_t h = 0u;
    for (size_t i = 0u; i < 8u; ++i) {
      h = (h << 8u) | static_cast<uint64_t>(dig[i]);
    }
    return h ^ (static_cast<uint64_t>(chain_idx + 1) * 0x9e3779b97f4a7c15ULL);
  }

  [[nodiscard]] static int32_t sample_token_temp_top_p(const std::vector<float>& logits,
                                                       int32_t argmax_tok,
                                                       double temp,
                                                       double top_p,
                                                       DeterministicRng& rng) {
    if (temp <= 1e-6 || logits.empty()) return argmax_tok;
    float max_l = -std::numeric_limits<float>::infinity();
    for (float v : logits) {
      if (std::isfinite(v) && v > max_l) max_l = v;
    }
    if (!std::isfinite(max_l)) return argmax_tok;
    const double inv_t = 1.0 / temp;
    double total_exp = 0.0;
    std::vector<std::pair<float, uint32_t>> cands;
    cands.reserve(256u);
    for (uint32_t i = 0u; i < static_cast<uint32_t>(logits.size()); ++i) {
      const float v = logits[i];
      if (!std::isfinite(v)) continue;
      const double scaled = (static_cast<double>(v) - static_cast<double>(max_l)) * inv_t;
      if (scaled >= -32.0) {
        total_exp += std::exp(scaled);
        if (scaled >= -18.0) cands.emplace_back(v, i);
      }
    }
    if (cands.empty() || total_exp <= 0.0) return argmax_tok;
    auto cmp = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
      return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    static constexpr size_t kMaxNucleusK = 512u;
    if (cands.size() > kMaxNucleusK) {
      std::partial_sort(cands.begin(), cands.begin() + kMaxNucleusK, cands.end(), cmp);
      cands.resize(kMaxNucleusK);
    } else {
      std::sort(cands.begin(), cands.end(), cmp);
    }
    std::vector<double> probs;
    probs.reserve(cands.size());
    double cum_p = 0.0;
    for (const auto& [v, id] : cands) {
      const double p =
          std::exp((static_cast<double>(v) - static_cast<double>(max_l)) * inv_t) / total_exp;
      probs.push_back(p);
      cum_p += p;
      if (cum_p >= top_p) break;
    }
    const double target = rng.next_unit() * cum_p;
    double acc = 0.0;
    for (size_t i = 0u; i < probs.size(); ++i) {
      acc += probs[i];
      if (acc >= target || i + 1u == probs.size()) {
        return static_cast<int32_t>(cands[i].second);
      }
    }
    return argmax_tok;
  }

  // Soft downweight penalty (1.0 if thought commits explicitly to an answer token/verdict, else 0.0).
  [[nodiscard]] static double compute_thought_commit_penalty(std::string_view thought_text) {
    const std::string low = ascii_lower(thought_text);
    static constexpr std::string_view kCommitPatterns[] = {
        "->", "=>", "answer:", "choose ", "pick ", "verdict:",
    };
    for (const auto pat : kCommitPatterns) {
      if (low.find(pat) != std::string::npos) return 1.0;
    }
    return 0.0;
  }

  // Build pruned 2-option state/ask for symmetric AB + BA top-2 counterfactual duels.
  // When worked examples are present, keeps ONLY examples matching {first_idx, second_idx}
  // ordered [ex_first..., ex_second...] so AB vs BA cancels example-order bias too.
  static void build_pruned_duel_inputs(const FewShotContext& fs_split,
                                       const std::string& orig_state,
                                       const std::string& orig_ask,
                                       const std::vector<std::string>& orig_keys,
                                       size_t first_idx,
                                       size_t second_idx,
                                       std::string& out_state,
                                       std::string& out_ask) {
    if (!fs_split.found) {
      out_state = orig_state;
      out_ask = orig_ask;
      return;
    }
    std::vector<const FewShotExample*> first_exs;
    std::vector<const FewShotExample*> second_exs;
    for (const auto& ex : fs_split.examples) {
      const int idx = match_option_key(ex.label, orig_keys);
      if (idx == static_cast<int>(first_idx)) {
        first_exs.push_back(&ex);
      } else if (idx == static_cast<int>(second_idx)) {
        second_exs.push_back(&ex);
      }
    }
    out_ask = fs_split.bare_ask;
    if (first_exs.empty() && second_exs.empty()) {
      out_state = fs_split.target_state;
      return;
    }
    std::string prefix;
    if (!fs_split.bare_ask.empty()) {
      prefix += fs_split.bare_ask;
      prefix += "\n\n";
    }
    prefix += "Solved examples of this decision (the inputs below are not the input to decide):";
    size_t ex_num = 1u;
    auto append_exs = [&](const std::vector<const FewShotExample*>& list, char letter) {
      for (const auto* ex : list) {
        prefix += "\n\nExample " + std::to_string(ex_num++) + ".\nInput: " +
                  ex->state + "\nAnswer: ";
        prefix.push_back(letter);
        prefix += ") ";
        prefix += ex->label;
      }
    };
    append_exs(first_exs, kps::keel::gemma4::choice_option_label(0u));
    append_exs(second_exs, kps::keel::gemma4::choice_option_label(1u));
    prefix += "\n\nNow decide this input:\n";
    prefix += fs_split.target_state;
    out_state = std::move(prefix);
  }

  ChatPathResult handle_chat_request(HttpRequest&& http_req) {
    if (!initialized_) {
      return error_result(503, "NanoMmServer is not initialized", "service_unavailable");
    }
    const auto t0 = std::chrono::steady_clock::now();

    kps::keel::gemma4::JsonValue root;
    std::string jerr;
    if (!kps::keel::gemma4::parse_json(http_req.body_view(), root, jerr) || !root.as_object()) {
      return error_result(400, "request body must be a valid JSON object", "invalid_request_error");
    }

    // Extract scope authentication BEFORE cache lookup.
    kps::keel::gemma4::ScopeAuthContext scope;
    std::string scope_ns;
    bool allow_shared_cache = false;
    int auth_status = 200;
    std::string auth_err;
    if (!resolve_scope_auth(http_req, root, scope, scope_ns, allow_shared_cache, auth_status,
                            auth_err)) {
      return error_result(auth_status, auth_err, "scope_auth_failed");
    }

    // Validate loop_passes / upper_loop_depth.
    int32_t loop_passes = cfg_.default_loop_passes;
    int lp_status = 200;
    std::string lp_err;
    if (!parse_loop_passes(root, loop_passes, lp_status, lp_err)) {
      return error_result(lp_status, lp_err, "invalid_request_error");
    }

    bool req_audio_event_sidecar = cfg_.audio_event_sidecar;
    int ae_status = 200;
    std::string ae_err;
    if (!parse_audio_event_sidecar(root, req_audio_event_sidecar, ae_status, ae_err)) {
      return error_result(ae_status, ae_err, "invalid_request_error");
    }
    const AudioEventHook audio_event_hook = make_audio_event_hook(req_audio_event_sidecar);

    int32_t max_tokens = 128;
    if (const auto mt = root.get_i64("max_tokens")) {
      if (*mt < 1 || *mt > cfg_.max_ctx) {
        return error_result(400, "max_tokens out of range", "invalid_request_error");
      }
      max_tokens = static_cast<int32_t>(*mt);
    }
    const bool return_logits = root.get_bool("return_logits").value_or(false);
    const bool want_stream = root.get_bool("stream").value_or(false);

    // Parse messages[] (supporting string content AND OpenAI multimodal content-part arrays).
    const auto* msgs_v = root.get("messages");
    if (!msgs_v || !msgs_v->as_array() || msgs_v->as_array()->empty()) {
      return error_result(400, "missing non-empty 'messages' array", "invalid_request_error");
    }

    // Non-blocking capacity admission BEFORE expensive media ingest/encode (never spin/queue).
    std::optional<AdmissionLease> admission;
    if (!try_admit_request(admission)) {
      return busy_result();
    }

    std::string prompt_text;
    ParsedMediaRequest parsed_media;
    const size_t max_media_bytes =
        std::min<size_t>(cfg_.max_body_bytes, kps::keel::gemma4::kMaxHttpMediaBytes);
    size_t total_media_items = 0u;
    size_t total_media_raw_bytes = 0u;
    auto check_media_budget = [&](std::string& berr) -> bool {
      if (total_media_items >= kps::keel::gemma4::kMaxHttpMediaItems) {
        berr = "media item count exceeds maximum allowed items (" +
               std::to_string(kps::keel::gemma4::kMaxHttpMediaItems) + ")";
        return false;
      }
      if (total_media_raw_bytes >= max_media_bytes) {
        berr = "cumulative decoded media bytes exceeded limit";
        return false;
      }
      return true;
    };

    for (const auto& m : *msgs_v->as_array()) {
      const auto role_raw = m.get_str("role").value_or("user");
      const std::string_view role =
          (role_raw == "assistant") ? std::string_view("model") : role_raw;
      prompt_text += "<|turn>" + std::string(role) + "\n";
      if (const auto* c_str = m.get_str("content") ? nullptr : m.get("content")) {
        if (const auto* arr = c_str->as_array()) {
          for (const auto& part : *arr) {
            const auto pt = part.get_str("type").value_or("");
            if (pt == "text") {
              if (const auto txt = part.get_str("text")) prompt_text += *txt;
            } else if (pt == "image_url") {
              std::string berr;
              if (!check_media_budget(berr)) {
                return error_result(400, berr, "invalid_request_error");
              }
              const auto* iu = part.get("image_url");
              const auto url = iu ? iu->get_str("url") : std::nullopt;
              if (!url) {
                return error_result(400, "image_url part missing url", "invalid_request_error");
              }
              kps::keel::gemma4::MediaInputPayload mp;
              mp.kind = kps::keel::gemma4::MediaKind::Image;
              std::string mime, dec_err;
              int dec_st = 200;
              if (!kps::keel::gemma4::decode_data_uri_or_base64(
                      *url, mime, mp.bytes, dec_st, dec_err,
                      max_media_bytes - total_media_raw_bytes)) {
                return error_result(dec_st, dec_err, "invalid_request_error");
              }
              total_media_items += 1u;
              total_media_raw_bytes += mp.bytes.size();
              mp.format = (mime == "image/png") ? "png" : "auto";
              parsed_media.kinds_order.push_back(mp.kind);
              parsed_media.payloads.push_back(std::move(mp));
              parsed_media.target_soft_tokens.push_back(0u);
              prompt_text += "<|image|>";
            } else if (pt == "input_audio" ||
                       (pt == "audio" && (part.get("input_audio") || part.get("audio")))) {
              std::string berr;
              if (!check_media_budget(berr)) {
                return error_result(400, berr, "invalid_request_error");
              }
              const auto* ia = part.get("input_audio") ? part.get("input_audio") : part.get("audio");
              const auto b64 = ia ? (ia->get_str("data") ? ia->get_str("data") : ia->get_str("base64"))
                                  : std::nullopt;
              if (!b64) {
                return error_result(400, std::string(pt) + " part missing data", "invalid_request_error");
              }
              kps::keel::gemma4::MediaInputPayload mp;
              mp.kind = kps::keel::gemma4::MediaKind::Audio;
              mp.format = std::string(ia->get_str("format").value_or("wav"));
              std::string mime, dec_err;
              int dec_st = 200;
              if (!kps::keel::gemma4::decode_data_uri_or_base64(
                      *b64, mime, mp.bytes, dec_st, dec_err,
                      max_media_bytes - total_media_raw_bytes)) {
                return error_result(dec_st, dec_err, "invalid_request_error");
              }
              total_media_items += 1u;
              total_media_raw_bytes += mp.bytes.size();
              std::string ev_text;
              if (audio_event_hook) {
                int ev_st = 200;
                std::string ev_err;
                if (!audio_event_hook(mp, ev_text, ev_st, ev_err)) {
                  return error_result(ev_st, ev_err, "invalid_request_error");
                }
              }
              parsed_media.kinds_order.push_back(mp.kind);
              parsed_media.payloads.push_back(std::move(mp));
              parsed_media.target_soft_tokens.push_back(0u);
              prompt_text += "<|audio|>";
              if (!ev_text.empty()) {
                std::string cleaned_ev;
                append_sanitized_audio_event_text(cleaned_ev, ev_text);
                if (!cleaned_ev.empty()) prompt_text += "\n" + cleaned_ev + "\n";
              }
            } else if (pt == "image" || pt == "audio" || pt == "video" || pt == "pdf" ||
                       pt == "document") {
              std::string berr;
              if (!check_media_budget(berr)) {
                return error_result(400, berr, "invalid_request_error");
              }
              ParsedMediaRequest part_res;
              int st = 200;
              std::string perr;
              size_t raw_item_bytes = 0u;
              if (!ingest_one_media_object(part, total_media_items, part_res, st, perr,
                                           max_media_bytes - total_media_raw_bytes, &ingest_tools_,
                                           audio_ready_, vision_ready_, &raw_item_bytes,
                                           audio_event_hook ? &audio_event_hook : nullptr)) {
                return error_result(st, perr, "invalid_request_error");
              }
              total_media_items += 1u;
              total_media_raw_bytes += raw_item_bytes;
              for (size_t pi = 0; pi < part_res.payloads.size(); ++pi) {
                parsed_media.kinds_order.push_back(part_res.kinds_order[pi]);
                parsed_media.payloads.push_back(std::move(part_res.payloads[pi]));
                parsed_media.target_soft_tokens.push_back(
                    pi < part_res.target_soft_tokens.size() ? part_res.target_soft_tokens[pi] : 0u);
              }
              prompt_text += part_res.prompt_markers;
              if (!part_res.extracted_text.empty()) {
                prompt_text += "\n" + part_res.extracted_text + "\n";
              }
            } else {
              return error_result(400, "unsupported content part type: " + std::string(pt),
                                  "invalid_request_error");
            }
          }
        }
      } else if (const auto txt = m.get_str("content")) {
        prompt_text += *txt;
      }
      prompt_text += "<turn|>\n";
    }

    // Optional top-level media[] field (inserted inside final user turn BEFORE <turn|>\n<|turn>model\n).
    if (const auto* top_m = root.get("media"); top_m && !top_m->is_null()) {
      const bool had_inline_media = !parsed_media.payloads.empty();
      const bool has_existing_markers =
          (prompt_text.find("<|image|>") != std::string::npos) ||
          (prompt_text.find("<|audio|>") != std::string::npos);
      ParsedMediaRequest extra;
      int st = 200;
      std::string merr;
      if (!parse_media_array_json(top_m, extra, st, merr, max_media_bytes,
                                  &ingest_tools_, audio_ready_, vision_ready_,
                                  total_media_items, total_media_raw_bytes,
                                  audio_event_hook ? &audio_event_hook : nullptr)) {
        return error_result(st, merr, "invalid_request_error");
      }
      for (size_t i = 0; i < extra.payloads.size(); ++i) {
        parsed_media.kinds_order.push_back(extra.kinds_order[i]);
        parsed_media.payloads.push_back(std::move(extra.payloads[i]));
        parsed_media.target_soft_tokens.push_back(
            i < extra.target_soft_tokens.size() ? extra.target_soft_tokens[i] : 0u);
      }
      std::string top_insert;
      if (!extra.prompt_markers.empty() && (had_inline_media || !has_existing_markers)) {
        top_insert += extra.prompt_markers;
      }
      if (!extra.extracted_text.empty()) {
        top_insert += "\n" + extra.extracted_text + "\n";
      }
      if (!top_insert.empty()) {
        static constexpr std::string_view kTurnEnd = "<turn|>\n";
        if (prompt_text.size() >= kTurnEnd.size() &&
            prompt_text.compare(prompt_text.size() - kTurnEnd.size(), kTurnEnd.size(), kTurnEnd) ==
                0) {
          prompt_text.insert(prompt_text.size() - kTurnEnd.size(), top_insert);
        } else {
          prompt_text += top_insert;
        }
      }
    }
    prompt_text += "<|turn>model\n";

    // Preprocess & encode media lock-free before acquiring any engine slot.
    kps::keel::gemma4::MultimodalSequence mm_seq;
    std::vector<kps::keel::gemma4::MediaInsertionItem> media_items;
    int prep_status = 200;
    std::string prep_err;
    if (!prepare_sequence(prompt_text, parsed_media, http_req.transport_cancelled, mm_seq, media_items, prep_status, prep_err)) {
      return prepare_error(prep_status, prep_err);
    }

    const uint32_t prompt_toks = static_cast<uint32_t>(mm_seq.token_ids.size());
    if (prompt_toks + static_cast<uint32_t>(max_tokens) > static_cast<uint32_t>(cfg_.max_ctx)) {
      max_tokens = std::max<int32_t>(1, cfg_.max_ctx - static_cast<int32_t>(prompt_toks));
    }

    kps::keel::gemma4::Gemma4ForwardResult fwd;
    uint32_t cached_tokens = 0;
    int exec_status = 200;
    std::string exec_err;
    int32_t slot = -1;
    std::optional<SlotLease> lease;
    if (!run_cached_prefill_auto_slot(scope, scope_ns, allow_shared_cache, mm_seq, media_items,
                                      loop_passes, /*compute_logits=*/true, false,
                                      http_req.transport_cancelled, slot, lease, fwd,
                                      cached_tokens, exec_status, exec_err)) {
      if (exec_status == 503) return busy_result();
      return error_result(exec_status, exec_err,
                          exec_status == 499 ? "request_cancelled" : "engine_error");
    }

    std::vector<uint32_t> generated;
    {
      // Always decode from fwd.argmax_token (compute_logits=true above); return_logits only
      // adds the top-logits readout below, it never suppresses generation.
      const uint32_t eot_id = resolve_special_token_id("<turn|>", 106u);
      int32_t next_tok = fwd.argmax_token;
      for (int32_t step = 0; step < max_tokens && next_tok >= 0; ++step) {
        if (http_req.transport_cancelled && http_req.transport_cancelled()) {
          (void)rollback_slot_safe(slot, scope.scope_id);
          return error_result(499, "client disconnected during generation", "request_cancelled");
        }
        const uint32_t tok_u = static_cast<uint32_t>(next_tok);
        if (tok_u == engine_.arch().tokens.eos_token_id || tok_u == eot_id) break;
        generated.push_back(tok_u);
        if (step + 1 >= max_tokens) break;
        kps::keel::gemma4::Gemma4ForwardResult step_out;
        if (!engine_.decode_step(slot, tok_u, loop_passes, true, false, step_out, exec_err)) {
          (void)rollback_slot_safe(slot, scope.scope_id);
          return error_result(500, exec_err, "engine_error");
        }
        next_tok = step_out.argmax_token;
      }
    }
    if (!allow_shared_cache) {
      clear_ephemeral_slot(slot);
    } else {
      const int32_t post_decode_len = engine_.slot_seq_len(slot);
      {
        std::lock_guard<std::mutex> lk(slot_mu_);
        slot_states_[static_cast<size_t>(slot)].seq_len = post_decode_len;
      }
    }
    lease.reset();

    std::vector<uint64_t> gen64(generated.begin(), generated.end());
    const std::string reply_text = kps::keel::detokenize_ids(archive_.tokenizer(), gen64);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();

    if (want_stream) {
      // Single-chunk clean SSE wrapper over completed reply.
      class SingleSseStream final : public ChatPathResult::Stream {
       public:
        SingleSseStream(std::string model, std::string text)
            : model_(std::move(model)), text_(std::move(text)) {}
        bool next(std::string* out) override {
          if (cancelled_ || step_ >= 2) return false;
          if (step_ == 0) {
            *out = "data: {\"object\":\"chat.completion.chunk\",\"model\":" +
                   json_quote(model_) + ",\"choices\":[{\"index\":0,\"delta\":{\"role\":"
                   "\"assistant\",\"content\":" + json_quote(text_) +
                   "},\"finish_reason\":\"stop\"}]}\n\n";
          } else {
            *out = "data: [DONE]\n\n";
          }
          ++step_;
          return true;
        }
        void cancel() override { cancelled_ = true; }
       private:
        std::string model_;
        std::string text_;
        int step_{0};
        bool cancelled_{false};
      };
      ChatPathResult res;
      res.http_status = 200;
      res.stream = std::make_shared<SingleSseStream>(cfg_.model_alias, reply_text);
      return res;
    }

    std::string body;
    body.reserve(512 + reply_text.size());
    body += "{\"id\":\"chatcmpl-nano-mm\",\"object\":\"chat.completion\"";
    body += ",\"created\":" + std::to_string(created_epoch_);
    body += ",\"model\":" + json_quote(cfg_.model_alias);
    body += ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":" +
            json_quote(reply_text) + "},\"finish_reason\":\"stop\"}]";
    body += ",\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_toks) +
            ",\"completion_tokens\":" + std::to_string(generated.size()) +
            ",\"total_tokens\":" + std::to_string(prompt_toks + generated.size()) +
            ",\"cached_tokens\":" + std::to_string(cached_tokens) +
            ",\"loop_passes\":" + std::to_string(loop_passes) +
            ",\"latency_ms\":" + json_double(ms) + "}";
    if (return_logits && !fwd.logits.empty()) {
      // Return top-16 logits + optional requested probe token IDs for HF parity verification.
      std::vector<std::pair<uint32_t, float>> top;
      top.reserve(fwd.logits.size());
      for (uint32_t i = 0; i < static_cast<uint32_t>(fwd.logits.size()); ++i) {
        top.emplace_back(i, fwd.logits[i]);
      }
      const size_t k = std::min<size_t>(16u, top.size());
      std::partial_sort(top.begin(), top.begin() + static_cast<ptrdiff_t>(k), top.end(),
                        [](const auto& a, const auto& b) { return a.second > b.second; });
      body += ",\"top_logits\":[";
      for (size_t i = 0; i < k; ++i) {
        if (i > 0) body.push_back(',');
        body += "{\"id\":" + std::to_string(top[i].first) +
                ",\"logit\":" + json_double(top[i].second) + "}";
      }
      body += "]";
      if (const auto* probe_ids = root.get("probe_token_ids")) {
        if (const auto* parr = probe_ids->as_array()) {
          body += ",\"probe_logits\":{";
          bool first = true;
          for (const auto& pid_v : *parr) {
            if (const auto* num = pid_v.as_number()) {
              const auto pid = static_cast<int64_t>(std::llround(*num));
              if (pid >= 0 && static_cast<size_t>(pid) < fwd.logits.size()) {
                if (!first) body.push_back(',');
                first = false;
                body += json_quote(std::to_string(pid)) + ":" +
                        json_double(fwd.logits[static_cast<size_t>(pid)]);
              }
            }
          }
          body += "}";
        }
      }
    }
    body += "}";

    ChatPathResult res;
    res.http_status = 200;
    res.body = std::move(body);
    return res;
  }

  HttpRouteResponse handle_utility_request(HttpRequest&& req) {
    if (req.target == "/cache/reclaim") {
      std::unique_lock<std::mutex> lk(slot_mu_);
      if (reclaiming_ || active_requests_ > 0) {
        return {503,
                "{\"error\":{\"code\":\"server_busy\",\"type\":\"capacity\",\"message\":\"all slots busy\"}}",
                "application/json"};
      }
      for (const auto& s : slot_states_) {
        if (s.in_use) {
          return {503,
                  "{\"error\":{\"code\":\"server_busy\",\"type\":\"capacity\",\"message\":\"all slots busy\"}}",
                  "application/json"};
        }
      }
      reclaiming_ = true;
      for (int32_t s = 0; s < cfg_.max_slots; ++s) {
        engine_.reset_slot(s);
        prefix_cache_.invalidate_slot(static_cast<uint32_t>(s));
        auto& sb = slot_states_[static_cast<size_t>(s)];
        sb.has_checkpoint = false;
        sb.has_last_fwd = false;
        sb.last_fwd_has_choice = false;
        sb.last_fwd = {};
        sb.seq_len = 0;
        sb.last_used_seq = 0;
        sb.scope_id = 0;
      }
      reclaiming_ = false;
      slot_cv_.notify_all();
      return {200, "{\"ok\":true,\"reclaimed\":true}", "application/json"};
    }
    if (req.target == "/tokenize") {
      kps::keel::gemma4::JsonValue root;
      std::string err;
      if (!kps::keel::gemma4::parse_json(req.body_view(), root, err) || !root.as_object()) {
        return {400, "{\"error\":\"invalid JSON\"}", "application/json"};
      }
      const auto content = root.get_str("content");
      if (!content) return {400, "{\"error\":\"missing 'content'\"}", "application/json"};
      std::vector<uint32_t> ids;
      try {
        if (!archive_.tokenize(*content, ids, false, true, err)) {
          return {400, "{\"error\":" + json_quote(err) + "}", "application/json"};
        }
      } catch (const std::exception& ex) {
        return {400, "{\"error\":" + json_quote(ex.what()) + "}", "application/json"};
      }
      std::string out = "{\"tokens\":[";
      for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) out.push_back(',');
        out += std::to_string(ids[i]);
      }
      out += "]}";
      return {200, std::move(out), "application/json"};
    }
    return {404, "{\"error\":\"unknown utility route\"}", "application/json"};
  }

 private:
  struct SlotBookkeeping {
    int32_t slot_id{0};
    bool in_use{false};
    uint64_t scope_id{0};
    uint64_t last_used_seq{0};
    int32_t seq_len{0};
    bool has_checkpoint{false};
    kps::keel::gemma4::Gemma4SlotCheckpoint checkpoint{};
    bool has_last_fwd{false};
    bool last_fwd_has_choice{false};
    size_t last_fwd_l14_pool_start{0u};
    size_t last_fwd_l14_pool_end{0u};
    kps::keel::gemma4::Gemma4ForwardResult last_fwd{};
  };

  class SlotLease {
   public:
    SlotLease(NanoMmServer* owner, int32_t slot) noexcept : owner_(owner), slot_(slot) {}
    SlotLease(SlotLease&& other) noexcept : owner_(other.owner_), slot_(other.slot_) {
      other.owner_ = nullptr;
      other.slot_ = -1;
    }
    SlotLease& operator=(SlotLease&& other) noexcept {
      if (this != &other) {
        release();
        owner_ = other.owner_;
        slot_ = other.slot_;
        other.owner_ = nullptr;
        other.slot_ = -1;
      }
      return *this;
    }
    SlotLease(const SlotLease&) = delete;
    SlotLease& operator=(const SlotLease&) = delete;
    ~SlotLease() { release(); }

    void release() noexcept {
      if (owner_ && slot_ >= 0) {
        std::lock_guard<std::mutex> lk(owner_->slot_mu_);
        owner_->slot_states_[static_cast<size_t>(slot_)].in_use = false;
        owner_->slot_cv_.notify_all();
      }
      owner_ = nullptr;
      slot_ = -1;
    }

   private:
    NanoMmServer* owner_{nullptr};
    int32_t slot_{-1};
  };

  class AdmissionLease {
   public:
    explicit AdmissionLease(NanoMmServer* owner) noexcept : owner_(owner) {}
    AdmissionLease(AdmissionLease&& other) noexcept : owner_(other.owner_) {
      other.owner_ = nullptr;
    }
    AdmissionLease& operator=(AdmissionLease&& other) noexcept {
      if (this != &other) {
        release();
        owner_ = other.owner_;
        other.owner_ = nullptr;
      }
      return *this;
    }
    AdmissionLease(const AdmissionLease&) = delete;
    AdmissionLease& operator=(const AdmissionLease&) = delete;
    ~AdmissionLease() { release(); }

    void release() noexcept {
      if (owner_) {
        std::lock_guard<std::mutex> lk(owner_->slot_mu_);
        if (owner_->active_requests_ > 0) --owner_->active_requests_;
        owner_->slot_cv_.notify_all();
        owner_ = nullptr;
      }
    }

   private:
    NanoMmServer* owner_{nullptr};
  };

  [[nodiscard]] int32_t media_lanes() const noexcept {
    return std::clamp(cfg_.media_lanes, 1, std::max(1, cfg_.max_slots));
  }

  // One of the few places where a picture or a sound is read. Without a GPU path that takes the CPU
  // for seconds, and callers who bring only text must not find every slot taken by it.
  class MediaPlace {
   public:
    explicit MediaPlace(NanoMmServer* owner) noexcept : owner_(owner) {}
    MediaPlace(const MediaPlace&) = delete;
    MediaPlace& operator=(const MediaPlace&) = delete;
    ~MediaPlace() {
      if (!taken_) return;
      std::lock_guard<std::mutex> lk(owner_->slot_mu_);
      --owner_->media_in_hand_;
    }
    [[nodiscard]] bool take() noexcept {
      if (taken_) return true;
      std::lock_guard<std::mutex> lk(owner_->slot_mu_);
      if (owner_->media_in_hand_ >= owner_->media_lanes()) return false;
      ++owner_->media_in_hand_;
      return taken_ = true;
    }

   private:
    NanoMmServer* owner_;
    bool taken_ = false;
  };

  class MediaScratchGuard {
   public:
    MediaScratchGuard(NanoMmServer* owner, uint64_t bytes) noexcept
        : owner_(owner), bytes_(bytes) {
      if (owner_ && bytes_ > 0u) {
        const uint64_t live =
            owner_->live_media_scratch_bytes_.fetch_add(bytes_, std::memory_order_acq_rel) + bytes_;
        owner_->record_device_high_water(owner_->current_device_alloc_bytes() + live);
      }
    }
    ~MediaScratchGuard() {
      if (owner_ && bytes_ > 0u) {
        owner_->live_media_scratch_bytes_.fetch_sub(bytes_, std::memory_order_acq_rel);
      }
    }
    MediaScratchGuard(const MediaScratchGuard&) = delete;
    MediaScratchGuard& operator=(const MediaScratchGuard&) = delete;

   private:
    NanoMmServer* owner_{nullptr};
    uint64_t bytes_{0u};
  };

  [[nodiscard]] bool try_admit_request(std::optional<AdmissionLease>& out) noexcept {
    std::lock_guard<std::mutex> lk(slot_mu_);
    if (reclaiming_ || active_requests_ >= cfg_.max_slots) {
      return false;
    }
    ++active_requests_;
    out.emplace(this);
    return true;
  }

  void clear_ephemeral_slot(int32_t slot) noexcept {
    if (slot < 0) return;
    engine_.reset_slot(slot);
    prefix_cache_.invalidate_slot(static_cast<uint32_t>(slot));
    std::lock_guard<std::mutex> lk(slot_mu_);
    auto& sb = slot_states_[static_cast<size_t>(slot)];
    sb.has_checkpoint = false;
    sb.has_last_fwd = false;
    sb.last_fwd_has_choice = false;
    sb.last_fwd = {};
    sb.seq_len = 0;
    sb.scope_id = 0;
  }

  [[nodiscard]] uint64_t current_device_alloc_bytes() const noexcept {
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
    if (vulkan_rt_.is_initialized()) {
      return vulkan_rt_.device_info().active_allocated_bytes;
    }
#endif
    return engine_.vram_usage().total_device_active_bytes();
  }

  void record_device_high_water(uint64_t sample_bytes) const noexcept {
    uint64_t cur = device_peak_high_water_bytes_.load(std::memory_order_relaxed);
    while (sample_bytes > cur &&
           !device_peak_high_water_bytes_.compare_exchange_weak(
               cur, sample_bytes, std::memory_order_acq_rel, std::memory_order_relaxed)) {
    }
  }

  [[nodiscard]] static bool is_loopback_bind_host(std::string_view host) {
    std::string h = ascii_lower(trim_ws(host));
    if (h.size() >= 2u && h.front() == '[' && h.back() == ']') {
      h = h.substr(1u, h.size() - 2u);
    }
    return h == "127.0.0.1" || h == "::1" || h == "localhost";
  }

  static int64_t unix_now_seconds() noexcept {
    return static_cast<int64_t>(std::chrono::duration_cast<std::chrono::seconds>(
                                    std::chrono::system_clock::now().time_since_epoch())
                                    .count());
  }

  static ChatPathResult prepare_error(int status, const std::string& msg) {
    if (status == 503) return busy_result(msg);
    return error_result(status, msg, status == 499 ? "request_cancelled" : "invalid_request_error");
  }

  static ChatPathResult busy_result(std::string_view msg = "all slots busy") {
    ChatPathResult res;
    res.http_status = 503;
    res.is_error = true;
    res.body = "{\"error\":{\"code\":\"server_busy\",\"type\":\"capacity\",\"message\":" + json_quote(msg) + "}}";
    res.response_headers.emplace_back("Retry-After", "1");
    return res;
  }

  static ChatPathResult error_result(int status, std::string msg, std::string code) {
    ChatPathResult res;
    res.http_status = status;
    res.is_error = true;
    res.body = "{\"error\":{\"message\":" + json_quote(msg) +
               ",\"type\":\"nano_mm_error\",\"code\":" + json_quote(code) + "}}";
    return res;
  }

  bool load_substrates(std::string& err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path mp(cfg_.model_path);
    const fs::path bundle_dir = fs::is_directory(mp, ec) ? mp : mp.parent_path();

    prompt_style_ = "base";
    score_trim_tilt_ = cfg_.score_trim_tilt;
    std::optional<std::string> cfg_triggers_rel;
    std::optional<std::string> cfg_route_rel;

    // 1. Load bundle config.json (refusing symlinks & invalid JSON).
    {
      const fs::path cp = bundle_dir / "config.json";
      const fs::file_status st = fs::symlink_status(cp, ec);
      if (!ec) {
        std::string raw;
        if (!read_regular_file_no_symlink(cp, raw, err, bundle_dir)) return false;
        kps::keel::gemma4::JsonValue jv;
        if (!kps::keel::gemma4::parse_json(raw, jv, err) || !jv.as_object()) {
          err = "invalid config.json: " + err;
          return false;
        }
        if (const auto* g4 = jv.get("gemma4"); g4 && g4->as_object()) {
          if (const auto ps = g4->get_str("prompt_style")) {
            if (*ps != "base" && *ps != "gemma4-chat") {
              err = "config.json gemma4.prompt_style must be 'base' or 'gemma4-chat', got '" +
                    std::string(*ps) + "'";
              return false;
            }
            prompt_style_ = std::string(*ps);
          }
        }
        if (const auto* dt = jv.get("default_temps"); dt && !dt->is_null()) {
          if (!default_temps_.load_from_json(*dt, err)) return false;
        }
        if (!score_trim_tilt_) {
          if (const auto* stv = jv.get("score_trim_tilt"); stv && !stv->is_null()) {
            double tilt = 0.0;
            if (!parse_finite_json_f64(*stv, "config.score_trim_tilt", tilt, err)) return false;
            score_trim_tilt_ = tilt;
          }
        }
        if (!cfg_.loop_passes_explicit) {
          if (const auto* lp = jv.get("loop"); lp && lp->as_object()) {
            if (const auto dp = lp->get_i64("default_passes")) {
              if (*dp >= 1 && *dp <= 16) {
                cfg_.default_loop_passes = static_cast<int32_t>(*dp);
              }
            }
          }
        }
        if (const auto* profs = jv.get("profiles"); profs && profs->as_object()) {
          if (const auto tr = profs->get_str("triggers"); tr && !tr->empty()) {
            fs::path chk;
            if (!validate_relative_normal_path(*tr, chk, err, "profiles.triggers")) return false;
            cfg_triggers_rel = std::string(*tr);
          }
          if (const auto rp = profs->get_str("route_profile"); rp && !rp->empty()) {
            fs::path chk;
            if (!validate_relative_normal_path(*rp, chk, err, "profiles.route_profile")) {
              return false;
            }
            cfg_route_rel = std::string(*rp);
          }
        }
      } else if (st.type() != fs::file_type::not_found) {
        err = "cannot stat config.json: " + ec.message();
        return false;
      }
    }

    auto load_json_substrate = [&](const std::string& explicit_path,
                                   const std::optional<std::string>& cfg_rel,
                                   const char* filename,
                                   auto&& loader_fn) -> bool {
      if (!explicit_path.empty()) {
        std::string raw;
        if (!read_regular_file_no_symlink(fs::path(explicit_path), raw, err)) return false;
        kps::keel::gemma4::JsonValue jv;
        if (!kps::keel::gemma4::parse_json(raw, jv, err)) {
          err = std::string(filename) + ": " + err;
          return false;
        }
        return loader_fn(jv, err);
      }

      struct Cand {
        fs::path path;
        std::optional<fs::path> root;
      };
      std::vector<Cand> cands;
      if (!cfg_.assets_dir.empty()) {
        const fs::path ad(cfg_.assets_dir);
        cands.push_back({ad / filename, ad});
      }
      if (cfg_rel) {
        cands.push_back({bundle_dir / *cfg_rel, bundle_dir});
      }
      cands.push_back({bundle_dir / "profiles" / filename, bundle_dir});
      cands.push_back({bundle_dir / filename, bundle_dir});

      for (const auto& c : cands) {
        std::error_code sec;
        const fs::file_status st = fs::symlink_status(c.path, sec);
        if (sec) {
          if (st.type() == fs::file_type::not_found ||
              sec == std::errc::no_such_file_or_directory) {
            continue;
          }
          err = "cannot stat " + c.path.string() + ": " + sec.message();
          return false;
        }
        std::string raw;
        if (!read_regular_file_no_symlink(c.path, raw, err, c.root)) return false;
        kps::keel::gemma4::JsonValue jv;
        if (!kps::keel::gemma4::parse_json(raw, jv, err)) {
          err = c.path.string() + ": " + err;
          return false;
        }
        return loader_fn(jv, err);
      }
      return true;
    };

    if (!load_json_substrate(cfg_.triggers_path, cfg_triggers_rel, "triggers.json",
                             [this](const kps::keel::gemma4::JsonValue& jv, std::string& e) {
                               return triggers_.load_from_json(jv, e);
                             })) {
      return false;
    }
    if (!load_json_substrate(cfg_.route_profile_path, cfg_route_rel, "route_profile.json",
                             [this](const kps::keel::gemma4::JsonValue& jv, std::string& e) {
                               return route_profile_.load_from_json(jv, e);
                             })) {
      return false;
    }
    return true;
  }

  [[nodiscard]] bool resolve_scope_auth(const HttpRequest& http_req,
                                        const kps::keel::gemma4::JsonValue& root,
                                        kps::keel::gemma4::ScopeAuthContext& out_scope,
                                        std::string& out_ns,
                                        bool& out_allow_shared_cache,
                                        int& out_status,
                                        std::string& out_err) const {
    out_scope = kps::keel::gemma4::ScopeAuthContext{};
    out_ns = std::string(root.get_str("scope_key").value_or("default"));
    out_scope.caller_id = http_req.caller_request_id.empty() ? out_ns : http_req.caller_request_id;
    out_allow_shared_cache = false;
    const bool allow_cache_arch =
        !engine_.arch().bidirectional_full && !engine_.has_xval_num();

#if defined(ANNUL_WIDE_SIGNED_SCOPE) && ANNUL_WIDE_SIGNED_SCOPE
    if (cfg_.hop_verifier && !http_req.vellum_hop_envelope.empty()) {
      const auto verified =
          cfg_.hop_verifier->verify(http_req, static_cast<uint64_t>(unix_now_seconds()));
      if (!verified) {
        out_status = 403;
        out_err = "scope authentication failed: invalid X-Annul-Cache-Namespace token";
        return false;
      }
      out_scope.authenticated = true;
      uint64_t sid = 0u;
      std::memcpy(&sid, verified->bytes().data(), sizeof(sid));
      out_scope.scope_id = sid ? sid : 1u;
      out_ns = "verified:" + kps::keel::gemma4::sha256_to_hex(verified->bytes());
      out_allow_shared_cache = allow_cache_arch;
      return true;
    }
#endif

    const auto mac_hex = root.get_str("scope_mac_hex");
    if (mac_hex && !mac_hex->empty()) {
      if (cfg_.scope_hmac_key.empty()) {
        out_status = 403;
        out_err = "scope HMAC key is not configured on this server";
        return false;
      }
      if (mac_hex->size() != 64u) {
        out_status = 403;
        out_err = "invalid scope_mac_hex length (expected 64 hex chars)";
        return false;
      }
      out_scope.auth_mac = hex_to_sha256(*mac_hex);
      out_scope.scope_id = static_cast<uint64_t>(root.get_i64("scope_id").value_or(1));
      out_scope.authenticated = true;
      if (!prefix_cache_.verify_scope(out_scope, out_err)) {
        out_status = 403;
        return false;
      }
      out_allow_shared_cache = allow_cache_arch;
      return true;
    }

    if (cfg_.require_authenticated_scope) {
      out_status = 403;
      out_err = "authenticated scope required before prefix-cache lookup";
      return false;
    }

    // Loopback-only implicit shared default scope (127.0.0.1 / ::1 / localhost) when no HMAC key
    // is configured to partition callers.
    if (cfg_.scope_hmac_key.empty() && is_loopback_bind_host(cfg_.bind_host)) {
      out_scope.authenticated = true;
      const auto digest = kps::keel::gemma4::sha256_bytes(
          std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(out_ns.data()), out_ns.size()));
      uint64_t sid = 0u;
      std::memcpy(&sid, digest.data(), sizeof(sid));
      out_scope.scope_id = sid ? sid : 1u;
      out_allow_shared_cache = allow_cache_arch;
      return true;
    }

    // Non-loopback listener without authenticated scope: force cold / unshared ephemeral scope
    // (zero shared prefix-cache lookup or publish).
    const uint64_t eph =
        0x8000000000000000ull |
        (ephemeral_scope_seq_.fetch_add(1u, std::memory_order_relaxed) + 1u);
    out_scope.authenticated = false;
    out_scope.scope_id = eph;
    out_ns = "ephemeral:" + std::to_string(eph);
    out_allow_shared_cache = false;
    return true;
  }

  [[nodiscard]] bool parse_loop_passes(const kps::keel::gemma4::JsonValue& root,
                                       int32_t& out_passes,
                                       int& out_status,
                                       std::string& out_err) const {
    const auto* lp_v = root.get("loop_passes");
    const auto* ul_v = root.get("upper_loop_depth");
    if (lp_v && !lp_v->is_null() && ul_v && !ul_v->is_null()) {
      out_status = 400;
      out_err = "specify either 'loop_passes' or 'upper_loop_depth', not both";
      return false;
    }
    const auto* chosen = (lp_v && !lp_v->is_null()) ? lp_v : ul_v;
    if (!chosen || chosen->is_null()) {
      out_passes = cfg_.default_loop_passes;
      return true;
    }
    const auto* num = chosen->as_number();
    if (!num || !std::isfinite(*num) || std::floor(*num) != *num) {
      out_status = 400;
      out_err = "loop_passes must be an integer";
      return false;
    }
    const int64_t val = static_cast<int64_t>(std::llround(*num));
    const int32_t max_p = std::max(1, engine_.arch().upper_loop.max_passes);
    if (val < 1 || val > max_p) {
      out_status = 400;
      out_err = "loop_passes (" + std::to_string(val) + ") out of bounds [1, " +
                std::to_string(max_p) + "]";
      return false;
    }
    out_passes = static_cast<int32_t>(val);
    return true;
  }

  [[nodiscard]] bool parse_choice_perms(const kps::keel::gemma4::JsonValue& root,
                                        int32_t& out_perms,
                                        int& out_status,
                                        std::string& out_err) const {
    const auto* cp_v = root.get("choice_perms");
    if (!cp_v || cp_v->is_null()) {
      out_perms = cfg_.choice_perms;
      return true;
    }
    const auto* num = cp_v->as_number();
    if (!num || !std::isfinite(*num) || std::floor(*num) != *num) {
      out_status = 400;
      out_err = "choice_perms must be an integer in [0, 10] (0=auto, 1=off)";
      return false;
    }
    const int64_t val = static_cast<int64_t>(std::llround(*num));
    if (val < 0 || val > 10) {
      out_status = 400;
      out_err = "choice_perms (" + std::to_string(val) +
                ") out of bounds [0, 10] (0=auto, 1=off)";
      return false;
    }
    out_perms = static_cast<int32_t>(val);
    return true;
  }

  [[nodiscard]] bool parse_audio_event_sidecar(const kps::keel::gemma4::JsonValue& root,
                                               bool& out_enabled,
                                               int& out_status,
                                               std::string& out_err) const {
    const auto* av = root.get("audio_event_sidecar");
    if (!av || av->is_null()) {
      out_enabled = cfg_.audio_event_sidecar;
    } else if (const auto* b = av->as_bool()) {
      out_enabled = *b;
    } else {
      out_status = 400;
      out_err = "audio_event_sidecar must be a boolean";
      return false;
    }
    if (out_enabled && !audio_event_ready_) {
      out_status = 400;
      out_err = "audio_event_sidecar requested but no audio-event model is loaded";
      return false;
    }
    return true;
  }

  [[nodiscard]] AudioEventHook make_audio_event_hook(bool enabled) {
    if (!enabled) return {};
    return [this](const kps::keel::gemma4::MediaInputPayload& mp,
                  std::string& out_text, int& out_status, std::string& out_err) -> bool {
      return tag_audio_event_cached(mp, out_text, out_status, out_err);
    };
  }

  [[nodiscard]] bool tag_audio_event_cached(const kps::keel::gemma4::MediaInputPayload& mp,
                                            std::string& out_text,
                                            int& out_status,
                                            std::string& out_err) {
    out_text.clear();
    if (!audio_event_ready_) {
      out_status = 400;
      out_err = "audio_event_sidecar requested but no audio-event model is loaded";
      return false;
    }
    kps::keel::gemma4::AudioBuffer audio;
    std::array<uint8_t, 32> sha256{};
    if (!kps::keel::ast::AstAudioTagger::decode_media_payload_to_wave(
            mp, audio, sha256, out_status, out_err)) {
      return false;
    }
    const std::string key = kps::keel::gemma4::sha256_to_hex(sha256);
    {
      std::lock_guard<std::mutex> lk(audio_event_cache_mu_);
      if (auto it = audio_event_lru_map_.find(key); it != audio_event_lru_map_.end()) {
        out_text = it->second->second;
        audio_event_lru_list_.splice(audio_event_lru_list_.begin(), audio_event_lru_list_,
                                     it->second);
        out_status = 200;
        return true;
      }
    }
    kps::keel::ast::AstTagResult tag_res;
    if (!audio_event_tagger_.tag_waveform(audio.mono_f32, audio.sample_rate, tag_res, out_err)) {
      out_status = 500;
      return false;
    }
    out_text = kps::keel::ast::AstAudioTagger::is_pure_speech_only(tag_res.overall.tags)
                   ? std::string{}
                   : kps::keel::gemma4::ingest_detail::sanitize_untrusted_mm_delimiters(
                         tag_res.formatted);
    {
      std::lock_guard<std::mutex> lk(audio_event_cache_mu_);
      if (auto it = audio_event_lru_map_.find(key); it != audio_event_lru_map_.end()) {
        it->second->second = out_text;
        audio_event_lru_list_.splice(audio_event_lru_list_.begin(), audio_event_lru_list_,
                                     it->second);
      } else {
        audio_event_lru_list_.emplace_front(key, out_text);
        audio_event_lru_map_[key] = audio_event_lru_list_.begin();
        constexpr size_t kMaxAudioEventCacheEntries = 256u;
        while (audio_event_lru_list_.size() > kMaxAudioEventCacheEntries) {
          audio_event_lru_map_.erase(audio_event_lru_list_.back().first);
          audio_event_lru_list_.pop_back();
        }
      }
    }
    out_status = 200;
    return true;
  }

  // `cancelled` is asked before every encoder layer: a caller who left gives his slot back at once.
  [[nodiscard]] bool encode_media_items(
      const ParsedMediaRequest& media,
      const std::function<bool()>& cancelled,
      std::vector<kps::keel::gemma4::MediaInsertionItem>& out_items,
      int& out_status,
      std::string& out_err) {
    out_items.clear();
    out_items.reserve(media.payloads.size());
    MediaPlace place(this);  // taken with the first piece that has to be read, kept for the rest
    auto no_place = [&] {
      out_status = 503;
      out_err = "all places for reading media are taken";
      return false;
    };
    for (size_t i = 0; i < media.payloads.size(); ++i) {
      const auto& mp = media.payloads[i];
      kps::keel::gemma4::MediaInsertionItem item;
      item.kind = mp.kind;
      if (mp.kind == kps::keel::gemma4::MediaKind::Image) {
        if (!vision_ready_) {
          out_status = 400;
          out_err = "vision_tower weights are not loaded in this model archive";
          return false;
        }
        const uint32_t arch_vis_len =
            static_cast<uint32_t>(engine_.arch().vision.default_output_length);
        uint32_t eff_soft_tokens = arch_vis_len;
        if (i < media.target_soft_tokens.size() && media.target_soft_tokens[i] > 0u) {
          eff_soft_tokens =
              (arch_vis_len >= 70u)
                  ? media.target_soft_tokens[i]
                  : std::min(media.target_soft_tokens[i], arch_vis_len);
        }
        kps::keel::gemma4::PreprocessedImage pimg;
        if (!kps::keel::gemma4::preprocess_image(
                mp, pimg, out_status, out_err, eff_soft_tokens)) {
          return false;
        }
        item.content_sha256 = pimg.content_sha256;
        item.preproc_params_sha256 = pimg.preproc_params_sha256;
        item.preproc_params_hash = pimg.preproc_params_hash;
        if (!media_lru_.get(mp.kind, item.content_sha256, item.preproc_params_sha256,
                            item.embeddings, item.num_soft_tokens)) {
          if (!place.take()) return no_place();
          const uint64_t est_vis_scratch =
              static_cast<uint64_t>(pimg.patch_pixels.size()) * sizeof(float) +
              static_cast<uint64_t>(pimg.num_soft_tokens) *
                  static_cast<uint64_t>(engine_.arch().hidden_size) * sizeof(float) +
              static_cast<uint64_t>(engine_.arch().vision.hidden_size) *
                  static_cast<uint64_t>(pimg.num_patches) * sizeof(float) * 4u;
          MediaScratchGuard sguard(this, est_vis_scratch);
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
          kps::keel::gemma4::mm_ops::MmGpuHooks mm_hooks{};
          if (gemma4_cuda_rt_.is_initialized()) {
            mm_hooks.linear_fn = &kps::keel::gemma4_cuda::Gemma4CudaRuntime::mm_linear_trampoline;
            mm_hooks.vision_attn_fn = &kps::keel::gemma4_cuda::Gemma4CudaRuntime::mm_vision_attn_trampoline;
            mm_hooks.vision_layers_fn = &kps::keel::gemma4_cuda::Gemma4CudaRuntime::mm_vision_layers_trampoline;
            mm_hooks.ctx = &gemma4_cuda_rt_;
          }
          kps::keel::gemma4::mm_ops::ScopedMmGpuHooks scoped_mm_gpu(
              gemma4_cuda_rt_.is_initialized() ? &mm_hooks : nullptr);
#endif
          if (!kps::keel::gemma4::Gemma4VisionEncoder::encode_staged(
                  archive_, pimg, item.embeddings, out_err, nullptr, nullptr, cancelled)) {
            out_status = cancelled && cancelled() ? 499 : 500;
            return false;
          }
          item.num_soft_tokens = pimg.num_soft_tokens;
          media_lru_.put(mp.kind, item.content_sha256, item.preproc_params_sha256,
                         item.num_soft_tokens, item.embeddings);
        }
      } else {
        if (!audio_ready_) {
          out_status = 400;
          out_err = "audio_tower weights are not loaded in this model archive";
          return false;
        }
        kps::keel::gemma4::PreprocessedAudio paud;
        if (!kps::keel::gemma4::preprocess_audio(mp, paud, out_status, out_err)) {
          return false;
        }
        item.content_sha256 = paud.content_sha256;
        item.preproc_params_sha256 = paud.preproc_params_sha256;
        item.preproc_params_hash = paud.preproc_params_hash;
        if (!media_lru_.get(mp.kind, item.content_sha256, item.preproc_params_sha256,
                            item.embeddings, item.num_soft_tokens)) {
          if (!place.take()) return no_place();
          const uint64_t est_aud_scratch =
              static_cast<uint64_t>(paud.mel_features.size()) * sizeof(float) +
              static_cast<uint64_t>(paud.num_tokens) *
                  static_cast<uint64_t>(engine_.arch().hidden_size) * sizeof(float) +
              static_cast<uint64_t>(engine_.arch().audio.hidden_size) *
                  static_cast<uint64_t>(paud.num_frames) * sizeof(float) * 4u;
          MediaScratchGuard sguard(this, est_aud_scratch);
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
          kps::keel::gemma4::mm_ops::MmGpuHooks mm_hooks{};
          if (gemma4_cuda_rt_.is_initialized()) {
            mm_hooks.linear_fn = &kps::keel::gemma4_cuda::Gemma4CudaRuntime::mm_linear_trampoline;
            mm_hooks.ctx = &gemma4_cuda_rt_;
          }
          kps::keel::gemma4::mm_ops::ScopedMmGpuHooks scoped_mm_gpu(
              gemma4_cuda_rt_.is_initialized() ? &mm_hooks : nullptr);
#endif
          if (!kps::keel::gemma4::Gemma4AudioEncoder::encode_staged(
                  archive_, paud, item.embeddings, out_err, nullptr, nullptr, cancelled)) {
            out_status = cancelled && cancelled() ? 499 : 500;
            return false;
          }
          item.num_soft_tokens = paud.num_tokens;
          media_lru_.put(mp.kind, item.content_sha256, item.preproc_params_sha256,
                         item.num_soft_tokens, item.embeddings);
        }
      }
      out_items.push_back(std::move(item));
    }
    out_status = 200;
    return true;
  }

  [[nodiscard]] bool tokenize_sequence_with_items(
      std::string_view prompt_text,
      const ParsedMediaRequest& media,
      const std::vector<kps::keel::gemma4::MediaInsertionItem>& items,
      kps::keel::gemma4::MultimodalSequence& out_seq,
      int& out_status,
      std::string& out_err) const {
    std::vector<std::string_view> segments;
    if (!kps::keel::gemma4::split_prompt_media_placeholders(
            prompt_text, media.kinds_order, segments, out_status, out_err)) {
      return false;
    }
    std::vector<std::vector<uint32_t>> seg_tokens(segments.size());
    for (size_t i = 0; i < segments.size(); ++i) {
      if (!segments[i].empty()) {
        try {
          if (!archive_.tokenize(segments[i], seg_tokens[i], (i == 0), true, out_err)) {
            out_status = 400;
            return false;
          }
        } catch (const std::exception& ex) {
          out_status = 400;
          out_err = std::string("tokenization failed: ") + ex.what();
          return false;
        }
      } else if (i == 0 && engine_.arch().tokens.bos_token_id > 0) {
        seg_tokens[i].push_back(engine_.arch().tokens.bos_token_id);
      }
    }
    if (!kps::keel::gemma4::build_multimodal_sequence(
            seg_tokens, items, out_seq, out_err, engine_.arch().tokens)) {
      out_status = 400;
      return false;
    }
    if (out_seq.token_ids.size() > static_cast<size_t>(cfg_.max_ctx)) {
      out_status = 400;
      out_err = "multimodal prompt exceeds max_seq budget (" +
                std::to_string(out_seq.token_ids.size()) + " > " +
                std::to_string(cfg_.max_ctx) + ")";
      return false;
    }
    out_status = 200;
    return true;
  }

  [[nodiscard]] bool prepare_sequence(
      std::string_view prompt_text,
      const ParsedMediaRequest& media,
      const std::function<bool()>& cancelled,
      kps::keel::gemma4::MultimodalSequence& out_seq,
      std::vector<kps::keel::gemma4::MediaInsertionItem>& out_items,
      int& out_status,
      std::string& out_err) {
    if (!encode_media_items(media, cancelled, out_items, out_status, out_err)) {
      return false;
    }
    return tokenize_sequence_with_items(
        prompt_text, media, out_items, out_seq, out_status, out_err);
  }

  [[nodiscard]] bool rollback_slot_safe(int32_t slot, uint64_t scope_id) {
    bool has_cp = false;
    kps::keel::gemma4::Gemma4SlotCheckpoint cp{};
    {
      std::lock_guard<std::mutex> lk(slot_mu_);
      const auto& sb = slot_states_[static_cast<size_t>(slot)];
      has_cp = sb.has_checkpoint;
      if (has_cp) cp = sb.checkpoint;
    }

    if (!has_cp || cp.scope_id != scope_id) {
      engine_.reset_slot(slot);
      prefix_cache_.invalidate_slot(static_cast<uint32_t>(slot));
      std::lock_guard<std::mutex> lk(slot_mu_);
      auto& sb = slot_states_[static_cast<size_t>(slot)];
      sb.has_checkpoint = false;
      sb.has_last_fwd = false;
      sb.seq_len = 0;
      return true;
    }

    std::string rerr;
    if (!engine_.rollback_slot(cp, rerr)) {
      engine_.reset_slot(slot);
      prefix_cache_.invalidate_slot(static_cast<uint32_t>(slot));
      std::lock_guard<std::mutex> lk(slot_mu_);
      auto& sb = slot_states_[static_cast<size_t>(slot)];
      sb.has_checkpoint = false;
      sb.has_last_fwd = false;
      sb.seq_len = 0;
      return false;
    }

    const int32_t rolled_len = engine_.slot_seq_len(slot);
    {
      std::lock_guard<std::mutex> lk(slot_mu_);
      slot_states_[static_cast<size_t>(slot)].seq_len = rolled_len;
    }
    return true;
  }

  // A whole prompt as the engine's packed pass takes it. `media` must outlive the row.
  [[nodiscard]] static kps::keel::gemma4::Gemma4RowRequest whole_prompt_row(
      const kps::keel::gemma4::MultimodalSequence& seq,
      const std::vector<kps::keel::gemma4::MediaInsertionItem>& items,
      std::vector<kps::keel::gemma4::Gemma4MediaSpan>& media,
      kps::keel::gemma4::Gemma4ForwardResult& out) {
    media.resize(seq.media_spans.size());
    for (size_t i = 0u; i < media.size(); ++i) {
      media[i] = {seq.media_spans[i].soft_start, seq.media_spans[i].soft_len, items[i].embeddings.data()};
    }
    kps::keel::gemma4::Gemma4RowRequest row;
    row.token_ids = seq.token_ids.data();
    row.n_tokens = seq.token_ids.size();
    row.media_spans = media.data();
    row.n_media_spans = media.size();
    row.out = &out;
    return row;
  }

  // Score whole prompts that nobody continues and whose pages nobody may share. They need no slot
  // and ride in the engine's next pass with whoever else waits.
  [[nodiscard]] bool score_rows(std::span<const kps::keel::gemma4::Gemma4RowRequest> rows,
                                const std::function<bool()>& transport_cancelled,
                                int& out_status,
                                std::string& out_err) {
    const bool ok = engine_.eval_rows(rows, out_err, nullptr, transport_cancelled);
    out_status = ok ? 200 : (out_err.find("cancelled") != std::string::npos ? 499 : 500);
    record_device_high_water(current_device_alloc_bytes() +
                             live_media_scratch_bytes_.load(std::memory_order_acquire));
    return ok;
  }

  [[nodiscard]] bool run_cached_prefill_auto_slot(
      const kps::keel::gemma4::ScopeAuthContext& scope,
      std::string_view scope_ns,
      bool allow_shared_cache,
      const kps::keel::gemma4::MultimodalSequence& seq,
      const std::vector<kps::keel::gemma4::MediaInsertionItem>& items,
      int32_t loop_passes,
      bool compute_logits,
      bool compute_choice,
      const std::function<bool()>& transport_cancelled,
      int32_t& out_slot,
      std::optional<SlotLease>& out_lease,
      kps::keel::gemma4::Gemma4ForwardResult& out_fwd,
      uint32_t& out_cached_tokens,
      int& out_status,
      std::string& out_err,
      const kps::keel::gemma4::Gemma4ChoiceSpan* choice_spans = nullptr,
      size_t n_choice_spans = 0u,
      bool capture_l14_mean = false,
      size_t l14_pool_start = 0u,
      size_t l14_pool_end = 0u,
      bool continued = true) {
    // `continued`: someone reads on from this slot. A pure score leaves no KV behind.
    out_cached_tokens = 0u;
    out_slot = -1;
    out_lease.reset();
    if (transport_cancelled && transport_cancelled()) {
      out_status = 499;
      out_err = "request cancelled before prefill";
      return false;
    }
    if (!allow_shared_cache && !continued && engine_.can_pack(seq.token_ids.size(), loop_passes)) {
      std::vector<kps::keel::gemma4::Gemma4MediaSpan> media;
      auto row = whole_prompt_row(seq, items, media, out_fwd);
      row.choice_spans = choice_spans;
      row.n_choice_spans = n_choice_spans;
      row.compute_logits = compute_logits;
      row.compute_choice = compute_choice;
      row.capture_l14_mean = capture_l14_mean;
      row.l14_pool_start = l14_pool_start;
      row.l14_pool_end = l14_pool_end;
      return score_rows({&row, 1u}, transport_cancelled, out_status, out_err);
    }

    kps::keel::gemma4::MmCacheKeyInput key_in;
    key_in.model_weights_sha256 = model_weights_sha256_;
    key_in.model_revision = engine_.arch().model_revision;
    key_in.adapter_id = "";
    key_in.kv_profile.vram_profile = cfg_.vram_profile;
    key_in.kv_profile.weight_dtype =
        (cfg_.vram_profile == kps::keel::gemma4::Gemma4VramProfile::ProfileB_HybridQ8)
            ? kps::keel::gemma4::MmWeightDtypeTag::Q8_0
            : kps::keel::gemma4::MmWeightDtypeTag::BF16;
    key_in.kv_profile.kv_quant = cfg_.kv_quant;
    key_in.preproc_version = engine_.arch().preproc_version;
    key_in.loop_passes = static_cast<uint32_t>(loop_passes);
    key_in.scope_namespace = scope_ns;
    key_in.token_ids = seq.token_ids;
    key_in.media_spans = seq.media_spans;

    // 1. Non-blocking short-lock slot acquisition + optional authenticated prefix-cache lookup.
    // Annul NEVER spins or queues at capacity: if all C slots are busy or reclaiming, return 503.
    kps::keel::gemma4::MmPrefixLookupResult lcp_res;
    int32_t slot = -1;
    uint32_t reuse_len = 0u;
    kps::keel::gemma4::Gemma4SlotCheckpoint snap_cp{};
    bool exact_full_hit = false;
    {
      std::lock_guard<std::mutex> lk(slot_mu_);
      if (reclaiming_) {
        out_status = 503;
        out_err = "all slots busy";
        return false;
      }

      if (allow_shared_cache) {
        lcp_res = prefix_cache_.find_lcp(scope, key_in);
        if (lcp_res.auth_rejected) {
          out_status = 403;
          out_err = lcp_res.error;
          return false;
        }
      }

      auto can_reuse_checkpoint = [&](const SlotBookkeeping& cand, uint32_t matched) -> bool {
        if (cand.in_use || cand.scope_id != scope.scope_id || !cand.has_checkpoint ||
            cand.checkpoint.scope_id != scope.scope_id || matched == 0u ||
            matched > static_cast<uint32_t>(seq.token_ids.size())) {
          return false;
        }
        if (cand.checkpoint.seq_len == static_cast<int32_t>(matched)) return true;
        // Partial-prefix O(1) truncation reuse: require >= 16 matched tokens and never
        // partially reuse across differing media spans.
        if (matched < 16u || !seq.media_spans.empty()) return false;
        return cand.checkpoint.seq_len > static_cast<int32_t>(matched) &&
               engine_.can_truncate_checkpoint(cand.checkpoint, static_cast<int32_t>(matched));
      };

      int32_t chosen = -1;
      // Priority 1: Free slot with an exact or O(1)-truncatable checkpoint LCP hit (shared scopes only).
      if (allow_shared_cache && lcp_res.hit && lcp_res.matched_len > 0u &&
          lcp_res.slot_id < slot_states_.size()) {
        const auto& cand = slot_states_[lcp_res.slot_id];
        if (can_reuse_checkpoint(cand, lcp_res.matched_len)) {
          chosen = static_cast<int32_t>(lcp_res.slot_id);
        }
      }
      // Priority 2: Completely unused free slot (preserves existing cached prefixes on other slots).
      if (chosen < 0) {
        for (size_t i = 0; i < slot_states_.size(); ++i) {
          const auto& cand = slot_states_[i];
          if (!cand.in_use && cand.last_used_seq == 0 && !cand.has_checkpoint) {
            chosen = cand.slot_id;
            break;
          }
        }
      }
      // Priority 3: Least-recently-used free slot.
      if (chosen < 0) {
        uint64_t best_lru = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < slot_states_.size(); ++i) {
          const auto& cand = slot_states_[i];
          if (!cand.in_use && cand.last_used_seq < best_lru) {
            best_lru = cand.last_used_seq;
            chosen = cand.slot_id;
          }
        }
      }

      if (chosen < 0) {
        out_status = 503;
        out_err = "all slots busy";
        return false;
      }

      auto& sb = slot_states_[static_cast<size_t>(chosen)];
      const bool can_reuse =
          allow_shared_cache && lcp_res.hit && static_cast<int32_t>(lcp_res.slot_id) == chosen &&
          can_reuse_checkpoint(sb, lcp_res.matched_len);
      sb.in_use = true;
      sb.last_used_seq = ++slot_lru_clock_;
      slot = chosen;
      if (can_reuse) {
        reuse_len = lcp_res.matched_len;
        snap_cp = sb.checkpoint;
        if (reuse_len == static_cast<uint32_t>(seq.token_ids.size())) {
          if (!compute_logits && !compute_choice) {
            exact_full_hit = true;
            out_fwd = {};
          } else if (sb.checkpoint.seq_len == static_cast<int32_t>(reuse_len) && sb.has_last_fwd &&
                     (!compute_logits || !sb.last_fwd.logits.empty()) &&
                     (!compute_choice || sb.last_fwd_has_choice) &&
                     (!capture_l14_mean ||
                      (!sb.last_fwd.l14_mean_hidden.empty() &&
                       sb.last_fwd_l14_pool_start == l14_pool_start &&
                       sb.last_fwd_l14_pool_end == l14_pool_end))) {
            exact_full_hit = true;
            out_fwd = sb.last_fwd;
          } else if (!capture_l14_mean && reuse_len > 1u &&
                     engine_.can_truncate_checkpoint(sb.checkpoint, static_cast<int32_t>(reuse_len - 1u))) {
            // Evaluate only the final token to obtain logits/choice without recomputing the prefix.
            reuse_len = reuse_len - 1u;
          } else {
            reuse_len = 0u;
          }
        } else if (capture_l14_mean || engine_.arch().bidirectional_full) {
          // Capturing full-sequence L14 mean or running bidirectional_full requires full prefill.
          reuse_len = 0u;
        } else if (choice_spans != nullptr && n_choice_spans > 0u) {
          size_t min_span_start = seq.token_ids.size();
          for (size_t k = 0u; k < n_choice_spans; ++k) {
            min_span_start = std::min<size_t>(min_span_start, choice_spans[k].start);
          }
          if (reuse_len > min_span_start) {
            if (min_span_start >= 16u &&
                engine_.can_truncate_checkpoint(sb.checkpoint, static_cast<int32_t>(min_span_start))) {
              reuse_len = static_cast<uint32_t>(min_span_start);
            } else {
              reuse_len = 0u;
            }
          }
        }
      }
    }

    out_slot = slot;
    out_lease.emplace(this, slot);

    // Exact full-prompt (or prefix-only) cache hit: restore/truncate without recomputing KV.
    if (exact_full_hit) {
      bool rollback_ok = true;
      const int32_t target_len = static_cast<int32_t>(reuse_len);
      const int32_t cur_slot_len = engine_.slot_seq_len(slot);
      if (cur_slot_len != target_len && !engine_.truncate_slot_seq_len(slot, target_len)) {
        std::string rerr;
        rollback_ok = engine_.rollback_slot(snap_cp, rerr) &&
                      (snap_cp.seq_len == target_len ||
                       engine_.truncate_slot_seq_len(slot, target_len));
      }
      if (rollback_ok) {
        const int32_t cur_len = engine_.slot_seq_len(slot);
        {
          std::lock_guard<std::mutex> lk(slot_mu_);
          slot_states_[static_cast<size_t>(slot)].seq_len = cur_len;
        }
        out_cached_tokens = reuse_len;
        out_status = 200;
        return true;
      }
      reuse_len = 0u;
      out_fwd = {};
    }

    if (reuse_len == 0u) {
      engine_.reset_slot(slot);
      prefix_cache_.invalidate_slot(static_cast<uint32_t>(slot));
      std::lock_guard<std::mutex> lk(slot_mu_);
      auto& sb = slot_states_[static_cast<size_t>(slot)];
      sb.scope_id = scope.scope_id;
      sb.has_last_fwd = false;
      sb.last_fwd_has_choice = false;
      sb.seq_len = 0;
    } else {
      out_cached_tokens = reuse_len;
      const int32_t target_len = static_cast<int32_t>(reuse_len);
      const int32_t cur_slot_len = engine_.slot_seq_len(slot);
      bool restored = (cur_slot_len == target_len) || engine_.truncate_slot_seq_len(slot, target_len);
      if (!restored) {
        std::string rerr;
        restored = engine_.rollback_slot(snap_cp, rerr) &&
                   (snap_cp.seq_len == target_len ||
                    engine_.truncate_slot_seq_len(slot, target_len));
      }
      if (!restored) {
        engine_.reset_slot(slot);
        prefix_cache_.invalidate_slot(static_cast<uint32_t>(slot));
        reuse_len = 0u;
        out_cached_tokens = 0u;
        std::lock_guard<std::mutex> lk(slot_mu_);
        auto& sb = slot_states_[static_cast<size_t>(slot)];
        sb.has_last_fwd = false;
        sb.last_fwd_has_choice = false;
        sb.seq_len = 0;
      } else {
        // We are about to overwrite slot KV at positions >= reuse_len; invalidate
        // any older prefix-cache entries pointing at this slot so stale suffixes
        // can never be matched against overwritten KV.
        prefix_cache_.invalidate_slot(static_cast<uint32_t>(slot));
      }
    }

    // Save seal checkpoint BEFORE mutating slot KV.
    {
      auto pre_cp = engine_.save_seal_checkpoint(slot, scope.scope_id);
      std::lock_guard<std::mutex> lk(slot_mu_);
      auto& sb = slot_states_[static_cast<size_t>(slot)];
      sb.scope_id = scope.scope_id;
      sb.checkpoint = std::move(pre_cp);
      sb.has_checkpoint = true;
    }

    // Build suffix media spans relative to suffix start (reuse_len).
    std::vector<kps::keel::gemma4::Gemma4MediaSpan> suffix_spans;
    for (size_t i = 0; i < seq.media_spans.size(); ++i) {
      const auto& sp = seq.media_spans[i];
      if (sp.soft_start >= reuse_len) {
        kps::keel::gemma4::Gemma4MediaSpan ms;
        ms.start_pos = sp.soft_start - reuse_len;
        ms.length = sp.soft_len;
        ms.embeddings = items[i].embeddings.data();
        suffix_spans.push_back(ms);
      }
    }

    const size_t suffix_len = seq.token_ids.size() - reuse_len;
    if (!engine_.prefill_and_eval(
            slot,
            seq.token_ids.data() + reuse_len,
            suffix_len,
            suffix_spans.data(),
            suffix_spans.size(),
            loop_passes,
            compute_logits,
            compute_choice,
            out_fwd,
            out_err,
            nullptr,
            transport_cancelled,
            choice_spans,
            n_choice_spans,
            capture_l14_mean,
            l14_pool_start,
            l14_pool_end,
            /*keep_kv=*/allow_shared_cache || continued)) {
      const bool cancelled =
          (transport_cancelled && transport_cancelled()) ||
          (out_err.find("cancelled") != std::string::npos);
      (void)rollback_slot_safe(slot, scope.scope_id);
      out_status = cancelled ? 499 : 500;
      return false;
    }

    // Seal new checkpoint and publish complete prefix to cache ONLY for shared scopes.
    record_device_high_water(current_device_alloc_bytes() +
                             live_media_scratch_bytes_.load(std::memory_order_acquire));
    if (allow_shared_cache) {
      auto sealed_cp = engine_.save_seal_checkpoint(slot, scope.scope_id);
      const int32_t sealed_len = engine_.slot_seq_len(slot);
      {
        std::lock_guard<std::mutex> lk(slot_mu_);
        auto& sb = slot_states_[static_cast<size_t>(slot)];
        sb.checkpoint = std::move(sealed_cp);
        sb.has_checkpoint = true;
        sb.seq_len = sealed_len;
        sb.last_fwd = out_fwd;
        sb.last_fwd_has_choice = compute_choice;
        sb.last_fwd_l14_pool_start = capture_l14_mean ? l14_pool_start : 0u;
        sb.last_fwd_l14_pool_end = capture_l14_mean ? l14_pool_end : 0u;
        sb.has_last_fwd = true;
      }
      std::string perr;
      (void)prefix_cache_.publish_sealed(scope, key_in, static_cast<uint32_t>(slot), perr);
    }
    out_status = 200;
    return true;
  }

  [[nodiscard]] std::optional<double> resolve_caller_temp(
      const kps::keel::gemma4::JsonValue* temps_obj,
      const kps::keel::gemma4::JsonValue& q,
      std::string_view organ,
      std::string& err) const {
    const auto* q_val = q.get("temperature");
    const auto* val = (q_val && !q_val->is_null())
                          ? q_val
                          : (temps_obj ? temps_obj->get(organ) : nullptr);
    if (!val || val->is_null()) return std::nullopt;
    double num = 0.0;
    if (!parse_finite_json_f64(*val, "temperature for " + std::string(organ), num, err) ||
        num <= 0.0) {
      if (err.empty()) err = "temperature for " + std::string(organ) + " must be a finite number > 0";
      return std::nullopt;
    }
    return std::max(num, 1e-3);
  }

  [[nodiscard]] double choice_lm_seat_temp(double seat_tau, std::string_view organ) const noexcept {
    return std::max(seat_tau * default_temps_.choice_lm_scale(organ), 1e-3);
  }
  // Resolve a special token (e.g. "<turn|>") via the loaded tokenizer, falling back to a
  // fixed Gemma-4 id when the tokenizer does not carry it. Zero cost when not called.
  [[nodiscard]] uint32_t resolve_special_token_id(std::string_view text, uint32_t fallback) const {
    // Only a single-token special entry counts: a character-wise BPE encoding of
    // an unknown special string is not the special token, so fall back instead.
    const auto& tok = archive_.tokenizer();
    if (const auto it = tok.piece_to_id.find(std::string(text)); it != tok.piece_to_id.end()) {
      return static_cast<uint32_t>(it->second);
    }
    std::vector<uint32_t> ids;
    std::string terr;
    try {
      if (archive_.tokenize(text, ids, /*add_bos=*/false, /*parse_special=*/true, terr) &&
          ids.size() == 1u) {
        return ids[0];
      }
    } catch (const std::exception&) {
    }
    return fallback;
  }

  [[nodiscard]] bool compare_facts_tail_active() const noexcept {
    return cfg_.compare_facts_tail || engine_.has_compare_facts_tail();
  }

  [[nodiscard]] bool compare_facts_active() const noexcept {
    return cfg_.compare_facts || engine_.has_compare_facts();
  }

  void resolve_compare_facts_placement(
      std::string_view state,
      std::string_view ask,
      const std::vector<std::pair<std::string, std::string>>& opts,
      std::string& out_eff_state,
      std::string& out_tail_compare) const {
    if (compare_facts_tail_active()) {
      out_eff_state.assign(state);
      out_tail_compare = kps::keel::gemma4::extract_compare_facts(state, ask, opts);
    } else if (compare_facts_active()) {
      out_eff_state = kps::keel::gemma4::append_compare_facts_to_state(state, ask, opts);
      out_tail_compare.clear();
    } else {
      out_eff_state.assign(state);
      out_tail_compare.clear();
    }
  }

  struct ThinkParams {
    int32_t tokens{0};
    double margin{0.0};
    double logpool_w{0.0};
    bool calc{false};
    int32_t chains{1};
    double temp{0.55};
  };

  [[nodiscard]] ThinkParams default_think_params() const noexcept {
    return {cfg_.default_think_tokens, cfg_.default_think_margin, cfg_.default_think_logpool_w,
            cfg_.default_think_calc,   cfg_.default_think_chains, cfg_.default_think_temp};
  }

  struct Wave2ReadoutParams {
    double choice_rev_margin{0.0};
    double duel_top2_margin{0.0};
    double fewshot_debias_gamma{0.0};
    double fewshot_zs_fuse{0.0};
    double fewshot_ttt_lam{0.0};
    double fewshot_ttt_ridge{0.0};
    double fewshot_ttt_alpha{1.0};
    bool fewshot_ttt_ridge_l14{false};
    bool fewshot_ttt_sym{false};
    bool fewshot_ttt_loocv{false};
    double rubric_verify_w{0.0};
    double rubric_verify_margin{1.0};
  };

  [[nodiscard]] Wave2ReadoutParams default_wave2_readout_params() const noexcept {
    return {cfg_.choice_rev_margin,     cfg_.duel_top2_margin,       cfg_.fewshot_debias_gamma,
            cfg_.fewshot_zs_fuse,       cfg_.fewshot_ttt_lam,        cfg_.fewshot_ttt_ridge,
            cfg_.fewshot_ttt_alpha,     cfg_.fewshot_ttt_ridge_l14,  cfg_.fewshot_ttt_sym,
            cfg_.fewshot_ttt_loocv,     cfg_.rubric_verify_w,        cfg_.rubric_verify_margin};
  }

  [[nodiscard]] bool parse_wave2_readout_params(const kps::keel::gemma4::JsonValue& root,
                                                Wave2ReadoutParams& out,
                                                int& out_status,
                                                std::string& out_err) const {
    auto parse_bounded = [&](std::string_view key, double& dst, double lo,
                             std::optional<double> hi, const char* msg) -> bool {
      const auto* v = root.get(key);
      if (!v || v->is_null()) return true;
      double num = 0.0;
      std::string perr;
      if (!parse_finite_json_f64(*v, std::string(key), num, perr) || num < lo ||
          (hi && num > *hi)) {
        out_status = 400;
        out_err = msg;
        return false;
      }
      dst = num;
      return true;
    };
    if (!parse_bounded("choice_rev_margin", out.choice_rev_margin, 0.0, 1.0,
                       "choice_rev_margin must be in [0.0, 1.0]")) return false;
    if (!parse_bounded("duel_top2_margin", out.duel_top2_margin, 0.0, 1.0,
                       "duel_top2_margin must be in [0.0, 1.0]")) return false;
    if (!parse_bounded("fewshot_debias_gamma", out.fewshot_debias_gamma, 0.0, 2.0,
                       "fewshot_debias_gamma must be in [0.0, 2.0]")) return false;
    if (!parse_bounded("fewshot_zs_fuse", out.fewshot_zs_fuse, 0.0, 1.0,
                       "fewshot_zs_fuse must be in [0.0, 1.0]")) return false;
    if (!parse_bounded("fewshot_ttt_lam", out.fewshot_ttt_lam, 0.0, std::nullopt,
                       "fewshot_ttt_lam must be finite and >= 0.0")) return false;
    if (!parse_bounded("fewshot_ttt_ridge", out.fewshot_ttt_ridge, 0.0, std::nullopt,
                       "fewshot_ttt_ridge must be finite and >= 0.0")) return false;
    if (!parse_bounded("fewshot_ttt_alpha", out.fewshot_ttt_alpha, 0.0, std::nullopt,
                       "fewshot_ttt_alpha must be finite and >= 0.0")) return false;
    if (const auto* l14_v = root.get("fewshot_ttt_ridge_l14"); l14_v && !l14_v->is_null()) {
      const auto b = l14_v->as_bool();
      if (!b) {
        out_status = 400;
        out_err = "fewshot_ttt_ridge_l14 must be a boolean";
        return false;
      }
      out.fewshot_ttt_ridge_l14 = *b;
    }
    if (const auto* sym_v = root.get("fewshot_ttt_sym"); sym_v && !sym_v->is_null()) {
      const auto b = sym_v->as_bool();
      if (!b) {
        out_status = 400;
        out_err = "fewshot_ttt_sym must be a boolean";
        return false;
      }
      out.fewshot_ttt_sym = *b;
    }
    if (const auto* loocv_v = root.get("fewshot_ttt_loocv"); loocv_v && !loocv_v->is_null()) {
      const auto b = loocv_v->as_bool();
      if (!b) {
        out_status = 400;
        out_err = "fewshot_ttt_loocv must be a boolean";
        return false;
      }
      out.fewshot_ttt_loocv = *b;
    }
    if (!parse_bounded("rubric_verify_w", out.rubric_verify_w, 0.0, 1.0,
                       "rubric_verify_w must be in [0.0, 1.0]")) return false;
    if (!parse_bounded("rubric_verify_margin", out.rubric_verify_margin, 0.0, 1.0,
                       "rubric_verify_margin must be in [0.0, 1.0]")) return false;
    out_status = 200;
    return true;
  }

  // Forward System-1.5 think and Wave-2/TTT-Support overrides from /v1/systemone and
  // /v1/decisions into the shared /v1/decide request JSON (validated here, re-validated there).
  [[nodiscard]] bool append_forwarded_readout_params(const kps::keel::gemma4::JsonValue& root,
                                                     std::string& body,
                                                     int& out_status,
                                                     std::string& out_err) const {
    ThinkParams fwd_tk = default_think_params();
    if (!parse_think_params(root, fwd_tk, out_status, out_err)) {
      return false;
    }
    Wave2ReadoutParams fwd_w2 = default_wave2_readout_params();
    if (!parse_wave2_readout_params(root, fwd_w2, out_status, out_err)) {
      return false;
    }
    body += ",\"think_tokens\":" + std::to_string(fwd_tk.tokens) +
            ",\"think_margin\":" + json_double(fwd_tk.margin) +
            ",\"think_logpool_w\":" + json_double(fwd_tk.logpool_w) +
            ",\"think_calc\":" + std::string(fwd_tk.calc ? "true" : "false") +
            ",\"think_chains\":" + std::to_string(fwd_tk.chains) +
            ",\"think_temp\":" + json_double(fwd_tk.temp) +
            ",\"choice_rev_margin\":" + json_double(fwd_w2.choice_rev_margin) +
            ",\"duel_top2_margin\":" + json_double(fwd_w2.duel_top2_margin) +
            ",\"fewshot_debias_gamma\":" + json_double(fwd_w2.fewshot_debias_gamma) +
            ",\"fewshot_zs_fuse\":" + json_double(fwd_w2.fewshot_zs_fuse) +
            ",\"fewshot_ttt_lam\":" + json_double(fwd_w2.fewshot_ttt_lam) +
            ",\"fewshot_ttt_ridge\":" + json_double(fwd_w2.fewshot_ttt_ridge) +
            ",\"fewshot_ttt_alpha\":" + json_double(fwd_w2.fewshot_ttt_alpha) +
            ",\"fewshot_ttt_ridge_l14\":" +
            std::string(fwd_w2.fewshot_ttt_ridge_l14 ? "true" : "false") +
            ",\"fewshot_ttt_sym\":" +
            std::string(fwd_w2.fewshot_ttt_sym ? "true" : "false") +
            ",\"fewshot_ttt_loocv\":" +
            std::string(fwd_w2.fewshot_ttt_loocv ? "true" : "false") +
            ",\"rubric_verify_w\":" + json_double(fwd_w2.rubric_verify_w) +
            ",\"rubric_verify_margin\":" + json_double(fwd_w2.rubric_verify_margin);
    return true;
  }

  static bool has_fewshot_markers(std::string_view text) noexcept {
    return text.find("Example 1") != std::string_view::npos ||
           text.find("Examples:") != std::string_view::npos ||
           text.find("### Example") != std::string_view::npos;
  }

  static std::vector<double> log_softmax_f64(const std::vector<double>& logits) {
    if (logits.empty()) return {};
    double mx = logits[0];
    for (double v : logits) mx = std::max(mx, v);
    double sum_exp = 0.0;
    for (double v : logits) sum_exp += std::exp(v - mx);
    const double lse = mx + std::log(std::max(sum_exp, 1e-300));
    std::vector<double> out(logits.size(), 0.0);
    for (size_t i = 0u; i < logits.size(); ++i) out[i] = logits[i] - lse;
    return out;
  }

  static std::vector<double> centered_log_softmax_scaled(const std::vector<double>& raw_logits,
                                                         double t_eff) {
    std::vector<double> scaled(raw_logits.size(), 0.0);
    for (size_t i = 0u; i < raw_logits.size(); ++i) scaled[i] = raw_logits[i] / t_eff;
    return center_f64(log_softmax_f64(scaled));
  }

  static std::string hash_cache_key(std::string_view raw) {
    const auto dig = kps::keel::gemma4::sha256_bytes(
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(raw.data()), raw.size()));
    return kps::keel::gemma4::sha256_to_hex(dig);
  }

  static void append_options_to_key(
      std::string& raw,
      const std::vector<std::pair<std::string, std::string>>& options) {
    for (const auto& [k, d] : options) {
      raw.push_back('\x1e');
      raw.append(k);
      raw.push_back('\x1d');
      raw.append(d);
    }
  }

  static constexpr size_t kPriorCacheMaxEntries = 256u;
  static constexpr size_t kSupportCacheMaxEntries = 1024u;

  struct SupportCacheEntry {
    std::vector<double> raw_logits;
    double seat_tau{1.0};
    std::vector<float> last_hidden;
    std::vector<float> l14_mean_hidden;
  };

  struct TttSupportBranch {
    bool applied{false};
    size_t support_n{0u};
    bool ridge_applied{false};
    bool sym_applied{false};
    bool loocv_applied{false};
    bool loocv_gated_on{false};
    double loocv_alpha{0.0};
    double loocv_gamma{0.0};
    double eff_zs_fuse{0.0};
    std::vector<double> z_branch;
    std::vector<double> b_star;
  };

  std::string make_prior_cache_key(
      std::string_view ask,
      const std::vector<std::pair<std::string, std::string>>& options,
      int32_t loop_passes,
      bool sandwich_ask) const {
    std::string raw;
    raw.reserve(128u + ask.size());
    raw += prompt_style_;
    raw.push_back('\x1f');
    raw += std::to_string(loop_passes);
    raw.push_back(sandwich_ask ? '1' : '0');
    raw.push_back('\x1f');
    raw.append(ask);
    append_options_to_key(raw, options);
    return hash_cache_key(raw);
  }

  std::string make_support_cache_key(
      std::string_view tenant_ns,
      std::string_view ex_state,
      std::string_view bare_ask,
      const std::vector<std::pair<std::string, std::string>>& options,
      int32_t loop_passes,
      bool sandwich_ask) const {
    std::string raw;
    raw.reserve(160u + tenant_ns.size() + ex_state.size() + bare_ask.size());
    if (!tenant_ns.empty()) {
      raw.append(tenant_ns);
      raw.push_back('\x1b');
    }
    raw += prompt_style_;
    raw.push_back('\x1f');
    raw += std::to_string(loop_passes);
    raw.push_back(sandwich_ask ? '1' : '0');
    raw.push_back(compare_facts_active() ? '1' : '0');
    raw.push_back(compare_facts_tail_active() ? '1' : '0');
    raw.push_back('\x1f');
    raw.append(ex_state);
    raw.push_back('\x1c');
    raw.append(bare_ask);
    append_options_to_key(raw, options);
    return hash_cache_key(raw);
  }

  // Scores of worked examples, kept by tenant namespace when authenticated/strict so private scopes
  // stay isolated; pure stateless entries are kept even on two-way models.
  std::string support_key(const kps::keel::gemma4::ScopeAuthContext& scope,
                          std::string_view scope_ns,
                          std::string_view ex_state,
                          std::string_view bare_ask,
                          const std::vector<std::pair<std::string, std::string>>& options,
                          int32_t loop_passes,
                          bool sandwich_ask) const {
    const std::string_view tenant_ns =
        (scope.authenticated || cfg_.require_authenticated_scope) ? scope_ns : std::string_view{};
    return make_support_cache_key(tenant_ns, ex_state, bare_ask, options, loop_passes, sandwich_ask);
  }

  [[nodiscard]] bool find_support(const std::string& key, bool need_l14, SupportCacheEntry& out) {
    std::lock_guard<std::mutex> lk(support_cache_mu_);
    const auto it = support_lru_map_.find(key);
    if (it == support_lru_map_.end() || (need_l14 && it->second->second.l14_mean_hidden.empty())) {
      return false;
    }
    support_lru_list_.splice(support_lru_list_.begin(), support_lru_list_, it->second);
    out = it->second->second;
    support_cache_hits_.fetch_add(1u, std::memory_order_relaxed);
    return true;
  }

  void keep_support(const std::string& key, const SupportCacheEntry& entry) {
    support_cache_misses_.fetch_add(1u, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(support_cache_mu_);
    if (auto it = support_lru_map_.find(key); it != support_lru_map_.end()) {
      it->second->second = entry;
      support_lru_list_.splice(support_lru_list_.begin(), support_lru_list_, it->second);
      return;
    }
    while (support_lru_list_.size() >= kSupportCacheMaxEntries) {
      support_lru_map_.erase(support_lru_list_.back().first);
      support_lru_list_.pop_back();
    }
    support_lru_list_.emplace_front(key, entry);
    support_lru_map_.emplace(key, support_lru_list_.begin());
  }

  [[nodiscard]] bool eval_fewshot_ttt_branch(
      const kps::keel::gemma4::ScopeAuthContext& scope,
      std::string_view scope_ns,
      bool allow_shared_cache,
      const FewShotContext& fs_ctx,
      const std::vector<std::pair<std::string, std::string>>& options,
      const std::vector<std::string>& orig_keys,
      const ParsedMediaRequest& media,
      int32_t loop_passes,
      bool sandwich_ask,
      double t_eff,
      const Wave2ReadoutParams& w2,
      const std::function<bool()>& transport_cancelled,
      TttSupportBranch& out_branch,
      uint32_t& io_cached_tokens,
      int& out_status,
      std::string& out_err) {
    out_branch = {};
    out_branch.eff_zs_fuse = w2.fewshot_zs_fuse;
    if (!fs_ctx.found || fs_ctx.target_state.empty() || options.empty() ||
        orig_keys.size() != options.size()) {
      out_status = 200;
      return true;
    }
    const bool use_loocv = w2.fewshot_ttt_loocv;
    const bool use_support = (w2.fewshot_ttt_lam > 0.0 || use_loocv);
    const double eff_lam = (w2.fewshot_ttt_lam > 0.0) ? w2.fewshot_ttt_lam : 0.5;
    std::vector<std::pair<const FewShotExample*, size_t>> matched;
    if (use_support) {
      matched.reserve(fs_ctx.examples.size());
      for (const auto& ex : fs_ctx.examples) {
        const int idx = match_option_key(ex.label, orig_keys);
        if (idx >= 0) matched.emplace_back(&ex, static_cast<size_t>(idx));
      }
    }
    const bool want_l14 =
        ((use_loocv || (w2.fewshot_ttt_ridge_l14 && w2.fewshot_ttt_lam > 0.0 &&
                        w2.fewshot_ttt_ridge > 0.0)) &&
         matched.size() >= 2u && matched.size() <= kKernelRidgeMaxSupport);
    const bool use_sym = (w2.fewshot_ttt_sym && options.size() >= 2u);
    std::vector<std::pair<std::string, std::string>> rev_opts;
    if (use_sym) {
      rev_opts.assign(options.rbegin(), options.rend());
    }
    auto avg_f32_vecs = [](const std::vector<float>& a,
                           const std::vector<float>& b) -> std::vector<float> {
      if (a.empty() || a.size() != b.size()) return a;
      std::vector<float> out(a.size(), 0.0f);
      for (size_t d = 0u; d < a.size(); ++d) out[d] = 0.5f * (a[d] + b[d]);
      return out;
    };

    // The bare question and every worked example not yet known, each in one or two option orders.
    // None needs another's answer, so they are asked together.
    const bool ask_support = use_support && matched.size() >= 2u;
    const size_t orders = use_sym ? 2u : 1u;
    const std::array<const std::vector<std::pair<std::string, std::string>>*, 2> order{&options, &rev_opts};
    const ParsedMediaRequest no_media;
    std::array<ChoiceLmRawOut, 2> zs_outs;
    std::vector<SupportCacheEntry> support(ask_support ? matched.size() * orders : 0u);
    std::vector<ChoiceAsk> asks;
    std::vector<ChoiceLmRawOut> unknown_outs(support.size());
    std::vector<std::pair<size_t, std::string>> unknown;  // support entry and its key, in ask order
    for (size_t o = 0u; o < orders; ++o) {
      asks.push_back({fs_ctx.target_state, fs_ctx.bare_ask, order[o], &media, sandwich_ask, want_l14,
                      &zs_outs[o]});
    }
    for (size_t e = 0u; e < support.size(); ++e) {
      const std::string& ex_state = matched[e / orders].first->state;
      std::string key = support_key(scope, scope_ns, ex_state, fs_ctx.bare_ask, *order[e % orders],
                                    loop_passes, sandwich_ask);
      if (find_support(key, want_l14, support[e])) continue;
      asks.push_back({ex_state, fs_ctx.bare_ask, order[e % orders], &no_media, sandwich_ask, want_l14,
                      &unknown_outs[unknown.size()]});
      unknown.emplace_back(e, std::move(key));
    }
    if (!eval_choice_asks(scope, scope_ns, allow_shared_cache, asks, loop_passes, transport_cancelled,
                          out_status, out_err)) {
      return false;
    }
    for (size_t u = 0u; u < unknown.size(); ++u) {
      auto& got = unknown_outs[u];
      io_cached_tokens += got.cached_tokens;
      auto& entry = support[unknown[u].first];
      entry = {std::move(got.raw_logits), got.seat_tau, std::move(got.last_hidden),
               std::move(got.l14_mean_hidden)};
      keep_support(unknown[u].second, entry);
    }
    ChoiceLmRawOut& zs_out = zs_outs[0];
    io_cached_tokens += zs_out.cached_tokens;
    std::vector<double> z_zs = centered_log_softmax_scaled(zs_out.raw_logits, t_eff);
    std::vector<float> zs_last_hidden = std::move(zs_out.last_hidden);
    std::vector<float> zs_l14_hidden = std::move(zs_out.l14_mean_hidden);
    if (use_sym) {
      const ChoiceLmRawOut& zs_rev = zs_outs[1];
      io_cached_tokens += zs_rev.cached_tokens;
      const auto z_zs_rev = centered_log_softmax_scaled(zs_rev.raw_logits, t_eff);
      const size_t k = options.size();
      for (size_t i = 0u; i < k && i < z_zs.size() && i < z_zs_rev.size(); ++i) {
        z_zs[i] = 0.5 * (z_zs[i] + z_zs_rev[k - 1u - i]);
      }
      zs_last_hidden = avg_f32_vecs(zs_last_hidden, zs_rev.last_hidden);
      if (want_l14) {
        zs_l14_hidden = avg_f32_vecs(zs_l14_hidden, zs_rev.l14_mean_hidden);
      }
    }
    out_branch.z_branch = std::move(z_zs);
    out_branch.applied = true;
    out_branch.sym_applied = use_sym;

    if (use_support) {
      if (matched.size() >= 2u) {
        const bool want_ridge =
            ((use_loocv || w2.fewshot_ttt_ridge > 0.0) &&
             matched.size() <= kKernelRidgeMaxSupport && !zs_last_hidden.empty());
        std::vector<std::vector<double>> z_supp;
        std::vector<size_t> y_supp;
        std::vector<std::vector<float>> h_supp;
        std::vector<std::vector<float>> l14_supp;
        z_supp.reserve(matched.size());
        y_supp.reserve(matched.size());
        if (want_ridge) h_supp.reserve(matched.size());
        if (want_l14) l14_supp.reserve(matched.size());
        bool h_dims_ok = want_ridge;
        bool l14_dims_ok = (want_ridge && want_l14 && !zs_l14_hidden.empty());
        const size_t h_dim = zs_last_hidden.size();
        const size_t l14_dim = zs_l14_hidden.size();
        for (size_t m = 0u; m < matched.size(); ++m) {
          const size_t y_idx = matched[m].second;
          SupportCacheEntry& entry = support[m * orders];
          auto z_m = centered_log_softmax_scaled(entry.raw_logits, t_eff);
          std::vector<float> h_m = std::move(entry.last_hidden);
          std::vector<float> l14_m = std::move(entry.l14_mean_hidden);
          if (use_sym) {
            const SupportCacheEntry& entry_rev = support[m * orders + 1u];
            const auto z_m_rev = centered_log_softmax_scaled(entry_rev.raw_logits, t_eff);
            const size_t k = options.size();
            for (size_t i = 0u; i < k && i < z_m.size() && i < z_m_rev.size(); ++i) {
              z_m[i] = 0.5 * (z_m[i] + z_m_rev[k - 1u - i]);
            }
            if (want_ridge) {
              h_m = avg_f32_vecs(h_m, entry_rev.last_hidden);
            }
            if (want_l14) {
              l14_m = avg_f32_vecs(l14_m, entry_rev.l14_mean_hidden);
            }
          }
          z_supp.push_back(std::move(z_m));
          y_supp.push_back(y_idx);
          if (want_ridge) {
            if (h_m.size() != h_dim) h_dims_ok = false;
            h_supp.push_back(std::move(h_m));
          }
          if (want_l14) {
            if (l14_m.size() != l14_dim) l14_dims_ok = false;
            l14_supp.push_back(std::move(l14_m));
          }
        }
        out_branch.support_n = matched.size();

        if (use_loocv) {
          // Orthonormalize active K rows of choice_e_letters into Q_E and project out collapse
          // subspace from h_34 -> h_34_perp = h_34 - Q_E^T (Q_E h_34).
          std::vector<double> g34p, k34p, g14, k14;
          if (h_dims_ok) {
            const auto& e_letters = engine_.choice_e_letters();
            const size_t active_k = std::min(options.size(), engine_.choice_e_letters_rows());
            const auto q_e = orthonormalize_choice_subspace(e_letters, active_k, h_dim);
            std::vector<std::vector<float>> h_supp_perp;
            h_supp_perp.reserve(h_supp.size());
            for (const auto& hm : h_supp) {
              h_supp_perp.push_back(project_out_subspace(hm, q_e));
            }
            const auto h_tgt_perp = project_out_subspace(zs_last_hidden, q_e);
            (void)build_centered_l2_gram_and_target(
                h_supp_perp, h_tgt_perp, /*task_mean_center=*/false, g34p, k34p);
            if (l14_dims_ok) {
              (void)build_centered_l2_gram_and_target(
                  l14_supp, zs_l14_hidden, /*task_mean_center=*/true, g14, k14);
            }
          }
          const auto loocv = solve_ttt_loocv(
              z_supp, y_supp, options.size(), eff_lam, g34p, k34p, g14, k14);
          for (size_t i = 0u; i < out_branch.z_branch.size() && i < loocv.delta_target.size();
               ++i) {
            out_branch.z_branch[i] += loocv.delta_target[i];
          }
          out_branch.b_star = loocv.b_star;
          out_branch.loocv_applied = true;
          out_branch.loocv_gated_on = loocv.gated_on;
          out_branch.loocv_alpha = loocv.alpha_star;
          out_branch.loocv_gamma = loocv.gamma_star;
          out_branch.ridge_applied = (loocv.gamma_star > 0.0);
          // Support-Mastery Adaptive beta_fuse*: when zero-shot support mastery is spotless and
          // ridge is gated off, lift effective zs_fuse to >= 0.85 so long z_fs dilution cannot drag
          // clean zero-shot predictions down.
          if (loocv.acc_supp_zs == 1.0 && loocv.l0_nll < 0.25 && loocv.gamma_star == 0.0) {
            out_branch.eff_zs_fuse = std::max(w2.fewshot_zs_fuse, 0.85);
          }
        } else {
          const auto b_star = solve_convex_support_bias(z_supp, y_supp, options.size(),
                                                        w2.fewshot_ttt_lam);
          for (size_t i = 0u; i < out_branch.z_branch.size() && i < b_star.size(); ++i) {
            out_branch.z_branch[i] += w2.fewshot_ttt_alpha * b_star[i];
          }
          out_branch.b_star = b_star;
          if (h_dims_ok) {
            const size_t k_cls = options.size();
            std::vector<double> residual_targets(matched.size() * k_cls, 0.0);
            std::vector<double> z_cal_m(k_cls, 0.0);
            for (size_t m = 0u; m < matched.size(); ++m) {
              for (size_t c = 0u; c < k_cls; ++c) {
                z_cal_m[c] = z_supp[m][c] + w2.fewshot_ttt_alpha * b_star[c];
              }
              const auto p_cal_m = softmax_f64(z_cal_m);
              for (size_t c = 0u; c < k_cls; ++c) {
                residual_targets[m * k_cls + c] = (c == y_supp[m] ? 1.0 : 0.0) - p_cal_m[c];
              }
            }
            std::vector<double> s_ridge;
            if (l14_dims_ok) {
              std::vector<std::vector<float>> concat_supp;
              std::vector<float> concat_tgt;
              if (build_concat_l14_l34_ridge_features(
                      l14_supp, zs_l14_hidden, h_supp, zs_last_hidden,
                      concat_supp, concat_tgt)) {
                s_ridge = solve_kernel_ridge_targets(
                    concat_supp, residual_targets, concat_tgt, k_cls, 0.25);
              }
            }
            if (s_ridge.empty()) {
              s_ridge = solve_kernel_ridge_targets(
                  h_supp, residual_targets, zs_last_hidden, k_cls, 0.25);
            }
            for (size_t i = 0u; i < out_branch.z_branch.size() && i < s_ridge.size(); ++i) {
              out_branch.z_branch[i] += w2.fewshot_ttt_ridge * s_ridge[i];
            }
            out_branch.ridge_applied = true;
          }
        }
      }
    }
    out_status = 200;
    return true;
  }

  // Evaluate State-Last Shared-Prefix K-Tail Binary Rubric Verifier in ONE batched
  // `eval_shared_prefix_tails_batch` call, returning centered verification scores
  // `center((z_tail_k[A] - z_tail_k[B]) / tau_ver)`.
  [[nodiscard]] bool eval_rubric_verify_scores(
      const kps::keel::gemma4::ScopeAuthContext& scope,
      std::string_view scope_ns,
      bool allow_shared_cache,
      std::string_view target_state,
      std::string_view bare_ask,
      const std::vector<std::pair<std::string, std::string>>& options,
      const ParsedMediaRequest& media,
      int32_t loop_passes,
      const std::function<bool()>& transport_cancelled,
      std::vector<double>& out_v_centered,
      uint32_t& io_cached_tokens,
      int& out_status,
      std::string& out_err) {
    out_v_centered.clear();
    const size_t k_cnt = options.size();
    if (k_cnt < 2u) {
      out_status = 200;
      return true;
    }

    std::vector<std::pair<std::string, std::string>> safe_options;
    const auto* opts_ptr = &options;
    if (!tokenizer_supports_emdash_) {
      safe_options = options;
      for (auto& kv : safe_options) {
        size_t pos = 0u;
        while ((pos = kv.second.find("\xe2\x80\x94", pos)) != std::string::npos) {
          kv.second.replace(pos, 3u, "-");
          pos += 1u;
        }
      }
      opts_ptr = &safe_options;
    }

    std::vector<kps::keel::gemma4::MediaInsertionItem> qitems;
    if (!encode_media_items(media, transport_cancelled, qitems, out_status, out_err)) {
      return false;
    }

    std::string eff_target_state(target_state);
    std::string shared_prefix;
    std::vector<std::string> tails;
    build_rubric_verify_prompts(prompt_style_, eff_target_state, bare_ask, *opts_ptr,
                                tokenizer_supports_emdash_, shared_prefix, tails);

    // If text-only prompt exceeds max_ctx for any tail, head+tail truncate target_state cleanly.
    if (media.payloads.empty() && cfg_.max_ctx > 64) {
      const size_t cap = static_cast<size_t>(cfg_.max_ctx) - 4u;
      auto fits_all = [&](std::string_view st) -> bool {
        std::string pfx;
        std::vector<std::string> ts;
        build_rubric_verify_prompts(prompt_style_, st, bare_ask, *opts_ptr,
                                    tokenizer_supports_emdash_, pfx, ts);
        std::vector<uint32_t> ids;
        std::string terr;
        for (const auto& t : ts) {
          if (!archive_.tokenize(pfx + t, ids, /*add_bos=*/true, /*parse_special=*/true, terr) ||
              ids.size() > cap) {
            return false;
          }
        }
        return true;
      };
      if (!fits_all(eff_target_state) && !eff_target_state.empty() && fits_all("")) {
        const size_t total_chars = utf8_char_offsets(eff_target_state).size() - 1u;
        size_t lo = 0u, hi = total_chars;
        std::string best;
        while (lo <= hi) {
          const size_t mid = lo + (hi - lo) / 2u;
          const std::string cand = truncate_state_head_tail(eff_target_state, mid);
          if (fits_all(cand)) {
            best = cand;
            if (mid == total_chars) break;
            lo = mid + 1u;
          } else if (mid == 0u) {
            break;
          } else {
            hi = mid - 1u;
          }
        }
        eff_target_state = std::move(best);
        build_rubric_verify_prompts(prompt_style_, eff_target_state, bare_ask, *opts_ptr,
                                    tokenizer_supports_emdash_, shared_prefix, tails);
      }
    }

    std::vector<kps::keel::gemma4::MultimodalSequence> qseqs(k_cnt);
    size_t min_seq_len = std::numeric_limits<size_t>::max();
    for (size_t k = 0u; k < k_cnt; ++k) {
      const std::string full_prompt = shared_prefix + tails[k];
      if (!tokenize_sequence_with_items(full_prompt, media, qitems, qseqs[k],
                                        out_status, out_err)) {
        return false;
      }
      min_seq_len = std::min(min_seq_len, qseqs[k].token_ids.size());
    }

    // Exact common token prefix across all K candidate tails (never splitting inside a media span).
    size_t shared_len = (min_seq_len > 1u) ? (min_seq_len - 1u) : 0u;
    for (size_t k = 1u; k < k_cnt && shared_len > 0u; ++k) {
      size_t lcp = 0u;
      while (lcp < shared_len && qseqs[k].token_ids[lcp] == qseqs[0].token_ids[lcp]) ++lcp;
      shared_len = lcp;
    }
    for (const auto& sp : qseqs[0].media_spans) {
      if (sp.span_start >= shared_len) break;
      if (sp.span_start + sp.span_len > shared_len) {
        shared_len = sp.span_start;
        break;
      }
    }

    const bool use_choice_lm = engine_.has_choice_lm();
    std::vector<kps::keel::gemma4::Gemma4ForwardResult> fwds;
    if (shared_len > 0u) {
      const auto prefix_seq = slice_prefix_sequence(qseqs[0], shared_len);
      kps::keel::gemma4::Gemma4ForwardResult prefix_fwd;
      int32_t slot = -1;
      std::optional<SlotLease> lease;
      uint32_t pfx_cached = 0u;
      if (!run_cached_prefill_auto_slot(scope, scope_ns, allow_shared_cache, prefix_seq, qitems,
                                        loop_passes, /*compute_logits=*/false,
                                        /*compute_choice=*/false, transport_cancelled, slot, lease,
                                        prefix_fwd, pfx_cached, out_status, out_err)) {
        return false;
      }
      io_cached_tokens += pfx_cached;

      std::vector<std::vector<kps::keel::gemma4::Gemma4MediaSpan>> tail_media_spans(k_cnt);
      std::vector<kps::keel::gemma4::Gemma4TailItem> tail_items(k_cnt);
      for (size_t k = 0u; k < k_cnt; ++k) {
        for (size_t mi = 0u; mi < qseqs[k].media_spans.size(); ++mi) {
          const auto& sp = qseqs[k].media_spans[mi];
          if (sp.soft_start >= shared_len) {
            kps::keel::gemma4::Gemma4MediaSpan ms;
            ms.start_pos = sp.soft_start - shared_len;
            ms.length = sp.soft_len;
            ms.embeddings = qitems[mi].embeddings.data();
            tail_media_spans[k].push_back(ms);
          }
        }
        tail_items[k].token_ids = qseqs[k].token_ids.data() + shared_len;
        tail_items[k].n_tokens = qseqs[k].token_ids.size() - shared_len;
        tail_items[k].media_spans =
            tail_media_spans[k].empty() ? nullptr : tail_media_spans[k].data();
        tail_items[k].n_media_spans = tail_media_spans[k].size();
      }

      if (!engine_.eval_shared_prefix_tails_batch(
              slot, tail_items.data(), tail_items.size(), loop_passes, !use_choice_lm,
              use_choice_lm, fwds, out_err, nullptr, transport_cancelled)) {
        const bool cancelled =
            (transport_cancelled && transport_cancelled()) ||
            (out_err.find("cancelled") != std::string::npos);
        clear_ephemeral_slot(slot);
        out_status = cancelled ? 499 : 500;
        return false;
      }
      if (!allow_shared_cache) {
        clear_ephemeral_slot(slot);
      }
      lease.reset();
    } else {
      fwds.resize(k_cnt);
      for (size_t k = 0u; k < k_cnt; ++k) {
        int32_t slot = -1;
        std::optional<SlotLease> lease;
        uint32_t cached_k = 0u;
        if (!run_cached_prefill_auto_slot(scope, scope_ns, allow_shared_cache, qseqs[k], qitems,
                                          loop_passes, !use_choice_lm, use_choice_lm,
                                          transport_cancelled, slot, lease, fwds[k], cached_k,
                                          out_status, out_err)) {
          return false;
        }
        io_cached_tokens += cached_k;
        if (!allow_shared_cache) clear_ephemeral_slot(slot);
        lease.reset();
      }
    }

    std::vector<double> v_scores(k_cnt, 0.0);
    for (size_t k = 0u; k < k_cnt; ++k) {
      ChoiceLmRawOut ver_out;
      if (!extract_choice_lm_out(2u, use_choice_lm, fwds[k], ver_out, out_status, out_err)) {
        return false;
      }
      const double tau_ver = std::max(choice_lm_seat_temp(ver_out.seat_tau, "choice"), 1e-3);
      v_scores[k] = (ver_out.raw_logits[0] - ver_out.raw_logits[1]) / tau_ver;
    }
    out_v_centered = center_f64(std::move(v_scores));
    out_status = 200;
    return true;
  }

  [[nodiscard]] bool get_or_eval_fewshot_prior(
      const kps::keel::gemma4::ScopeAuthContext& scope,
      std::string_view scope_ns,
      bool allow_shared_cache,
      std::string_view ask,
      const std::vector<std::pair<std::string, std::string>>& options,
      int32_t loop_passes,
      bool sandwich_ask,
      const std::function<bool()>& transport_cancelled,
      std::vector<double>& out_z_prior,
      int& out_status,
      std::string& out_err) {
    const std::string key = make_prior_cache_key(ask, options, loop_passes, sandwich_ask);
    {
      std::lock_guard<std::mutex> lk(prior_cache_mu_);
      if (auto it = prior_lru_map_.find(key); it != prior_lru_map_.end()) {
        prior_lru_list_.splice(prior_lru_list_.begin(), prior_lru_list_, it->second);
        out_z_prior = it->second->second;
        out_status = 200;
        return true;
      }
    }
    ChoiceLmRawOut p_out;
    ParsedMediaRequest empty_media;
    if (!eval_choice_lm_raw(scope, scope_ns, allow_shared_cache, "[N/A]", ask, options,
                            empty_media, loop_passes, transport_cancelled, p_out, out_status,
                            out_err, sandwich_ask, /*think_tokens=*/0, /*think_margin=*/0.0)) {
      return false;
    }
    out_z_prior = p_out.raw_logits;
    {
      std::lock_guard<std::mutex> lk(prior_cache_mu_);
      if (auto it = prior_lru_map_.find(key); it != prior_lru_map_.end()) {
        it->second->second = out_z_prior;
        prior_lru_list_.splice(prior_lru_list_.begin(), prior_lru_list_, it->second);
      } else {
        while (prior_lru_list_.size() >= kPriorCacheMaxEntries) {
          prior_lru_map_.erase(prior_lru_list_.back().first);
          prior_lru_list_.pop_back();
        }
        prior_lru_list_.emplace_front(key, out_z_prior);
        prior_lru_map_.emplace(key, prior_lru_list_.begin());
      }
    }
    out_status = 200;
    return true;
  }

  // Per-request System-1.5 think overrides. Caller seeds `out` from default_think_params();
  // a present, non-null field replaces it after fail-closed validation.
  // think_tokens: integer in [0, 128]; think_margin & think_logpool_w: finite in [0.0, 1.0];
  // think_calc: boolean; think_chains: integer in [1, 8]; think_temp: finite in [0.0, 2.0].
  [[nodiscard]] bool parse_think_params(const kps::keel::gemma4::JsonValue& root,
                                        ThinkParams& out,
                                        int& out_status, std::string& out_err) const {
    if (const auto* tv = root.get("think_tokens"); tv && !tv->is_null()) {
      double num = 0.0;
      std::string terr;
      if (!parse_finite_json_f64(*tv, "think_tokens", num, terr) ||
          std::floor(num) != num || num < 0.0 || num > 128.0) {
        out_status = 400;
        out_err = "think_tokens must be an integer in [0, 128]";
        return false;
      }
      out.tokens = static_cast<int32_t>(num);
    }
    if (const auto* mv = root.get("think_margin"); mv && !mv->is_null()) {
      double num = 0.0;
      std::string terr;
      if (!parse_finite_json_f64(*mv, "think_margin", num, terr) || num < 0.0 || num > 1.0) {
        out_status = 400;
        out_err = "think_margin must be in [0.0, 1.0]";
        return false;
      }
      out.margin = num;
    }
    if (const auto* lw = root.get("think_logpool_w"); lw && !lw->is_null()) {
      double num = 0.0;
      std::string terr;
      if (!parse_finite_json_f64(*lw, "think_logpool_w", num, terr) || num < 0.0 || num > 1.0) {
        out_status = 400;
        out_err = "think_logpool_w must be in [0.0, 1.0]";
        return false;
      }
      out.logpool_w = num;
    }
    if (const auto* cv = root.get("think_calc"); cv && !cv->is_null()) {
      const auto* b = cv->as_bool();
      if (!b) {
        out_status = 400;
        out_err = "think_calc must be a boolean";
        return false;
      }
      out.calc = *b;
    }
    if (const auto* chv = root.get("think_chains"); chv && !chv->is_null()) {
      double num = 0.0;
      std::string terr;
      if (!parse_finite_json_f64(*chv, "think_chains", num, terr) ||
          std::floor(num) != num || num < 1.0 || num > 8.0) {
        out_status = 400;
        out_err = "think_chains must be an integer in [1, 8]";
        return false;
      }
      out.chains = static_cast<int32_t>(num);
    }
    if (const auto* tmpv = root.get("think_temp"); tmpv && !tmpv->is_null()) {
      double num = 0.0;
      std::string terr;
      if (!parse_finite_json_f64(*tmpv, "think_temp", num, terr) || num < 0.0 || num > 2.0) {
        out_status = 400;
        out_err = "think_temp must be in [0.0, 2.0]";
        return false;
      }
      out.temp = num;
    }
    out_status = 200;
    return true;
  }

  // SentencePiece U+2581 (UTF-8 E2 96 81) -> ASCII space, for thought detokenization.
  static std::string clean_sentencepiece_spaces(std::string s) {
    const std::string marker = "\xe2\x96\x81";
    size_t pos = 0;
    while ((pos = s.find(marker, pos)) != std::string::npos) {
      s.replace(pos, marker.size(), " ");
      ++pos;
    }
    return s;
  }

  // Top-1 minus top-2 gap of a probability vector (top-2 defaults to 0 for a single option).
  static double top1_top2_gap(const std::vector<double>& probs) noexcept {
    if (probs.empty()) return 0.0;
    double top1 = -std::numeric_limits<double>::infinity();
    double top2 = 0.0;
    for (double p : probs) {
      if (p > top1) {
        top2 = top1;
        top1 = p;
      } else if (p > top2) {
        top2 = p;
      }
    }
    if (top1 == -std::numeric_limits<double>::infinity()) return 0.0;
    return top1 - std::max(top2, 0.0);
  }

  struct S15ChainResult {
    std::vector<double> raw_logits;
    double seat_tau{1.0};
    double commit_penalty{0.0};
  };

  struct ChoiceLmRawOut {
    std::vector<double> raw_logits;
    double seat_tau{1.0};
    std::vector<float> last_hidden;
    std::vector<float> l14_mean_hidden;
    uint32_t cached_tokens{0};
    // System-1.5 short-thought readout (all zero/empty on the fast T=1 path).
    int32_t thought_tokens_used{0};
    bool thought_applied{false};
    std::string thought_text;
    // Multi-chain S1.5 self-consistency results (empty when think_chains == 1).
    std::vector<S15ChainResult> thought_chains_out;
    int32_t think_chains_run{0};
    // Fast T=1 readout preserved whenever thought_applied == true (for T=1/S1.5 log-pooling).
    std::vector<double> fast_raw_logits;
    double fast_seat_tau{1.0};
    std::vector<float> fast_last_hidden;
  };

  [[nodiscard]] bool extract_choice_lm_out(
      size_t n_options,
      bool use_choice_lm,
      kps::keel::gemma4::Gemma4ForwardResult& fwd,
      ChoiceLmRawOut& out,
      int& out_status,
      std::string& out_err) const {
    if (use_choice_lm) {
      if (!std::isfinite(fwd.choice_tau) || fwd.choice_tau <= 0.0f) {
        out_status = 500;
        out_err = "choice_lm returned non-finite or non-positive choice_tau";
        return false;
      }
      out.seat_tau = std::max(static_cast<double>(fwd.choice_tau), 1e-3);
    } else {
      if (fwd.logits.empty()) {
        out_status = 500;
        out_err = "engine forward returned empty logits for choice_lm fallback";
        return false;
      }
      out.seat_tau = 1.0;
    }
    out.last_hidden = std::move(fwd.last_hidden);
    out.l14_mean_hidden = std::move(fwd.l14_mean_hidden);
    out.raw_logits.assign(n_options, 0.0);
    for (size_t i = 0; i < n_options; ++i) {
      if (use_choice_lm) {
        if (!std::isfinite(fwd.choice_logits[i])) {
          out_status = 500;
          out_err = "choice_lm returned non-finite logit at index " + std::to_string(i);
          return false;
        }
        // Recover exact raw softcapped logit before tau division.
        const double raw =
            static_cast<double>(fwd.choice_logits[i]) * static_cast<double>(fwd.choice_tau);
        if (!std::isfinite(raw)) {
          out_status = 500;
          out_err = "choice_lm raw logit overflow at index " + std::to_string(i);
          return false;
        }
        out.raw_logits[i] = raw;
      } else {
        const char letter_str[2] = {kps::keel::gemma4::choice_option_label(i), '\0'};
        std::vector<uint32_t> ltok;
        std::string dummy;
        bool ok_tok = false;
        try {
          ok_tok = archive_.tokenize(letter_str, ltok, false, false, dummy);
        } catch (const std::exception&) {
          ok_tok = false;
        }
        if (ok_tok && !ltok.empty() && ltok[0] < fwd.logits.size()) {
          const double v = static_cast<double>(fwd.logits[ltok[0]]);
          if (!std::isfinite(v)) {
            out_status = 500;
            out_err = "engine returned non-finite vocab logit for choice letter";
            return false;
          }
          out.raw_logits[i] = v;
        }
      }
    }
    out_status = 200;
    return true;
  }

  // Shared single-pass choice_lm letter-logit forward across all 5 organs (choice, noul, score,
  // urgency, route_model). Returns un-scaled softcapped raw logits + seat_tau so caller temperature
  // overrides never double-divide by choice_tau.
  size_t find_hoisted_prefix_tokens(
      std::string_view prompt,
      const kps::keel::gemma4::MultimodalSequence& qseq) const {
    static constexpr std::string_view kMarker = "\n\nNow decide this input:\n";
    static constexpr std::string_view kHdr = "Solved examples of this decision";
    const size_t hpos = prompt.find(kHdr);
    if (hpos == std::string_view::npos) return 0u;
    const size_t mpos = prompt.find(kMarker, hpos);
    if (mpos == std::string_view::npos) return 0u;
    const size_t end_bytes = mpos + kMarker.size();
    std::vector<uint32_t> pids;
    std::string terr;
    try {
      if (!archive_.tokenize(prompt.substr(0u, end_bytes), pids,
                             /*add_bos=*/true, /*parse_special=*/true, terr)) {
        return 0u;
      }
    } catch (const std::exception&) {
      return 0u;
    }
    const size_t max_len = (qseq.token_ids.size() > 1u) ? (qseq.token_ids.size() - 1u) : 0u;
    const size_t n = std::min(pids.size(), max_len);
    size_t lcp = 0u;
    while (lcp < n && pids[lcp] == qseq.token_ids[lcp]) ++lcp;
    return (lcp >= 16u) ? lcp : 0u;
  }

  static kps::keel::gemma4::MultimodalSequence slice_prefix_sequence(
      const kps::keel::gemma4::MultimodalSequence& src,
      size_t prefix_len) {
    kps::keel::gemma4::MultimodalSequence out;
    const auto p = static_cast<ptrdiff_t>(prefix_len);
    out.token_ids.assign(src.token_ids.begin(), src.token_ids.begin() + p);
    out.masked_token_ids.assign(src.masked_token_ids.begin(), src.masked_token_ids.begin() + p);
    out.multimodal_mask.assign(src.multimodal_mask.begin(), src.multimodal_mask.begin() + p);
    out.position_ids.assign(src.position_ids.begin(), src.position_ids.begin() + p);
    for (const auto& sp : src.media_spans) {
      if (sp.span_start + sp.span_len <= prefix_len) {
        out.media_spans.push_back(sp);
      }
    }
    return out;
  }
  // Single-chain System-1.5 thought decode starting from a slot parked right after `open_ids`.
  // When `sample_temp <= 1e-6`, runs exact greedy decode bit-for-bit identical to v11.
  // When `choice_span.v3` is active and `choice_span_h_opts` is provided, collects the
  // post-final-norm hidden states of decoded thought tokens and adds `g_s15_span * s_s15`
  // onto `final_fwd.choice_logits` (exact 0.00e+00 delta at birth / when `T_th == 0`).
  [[nodiscard]] bool decode_one_thought_chain(
      int32_t slot, int32_t loop_passes, size_t n_options, int32_t think_tokens,
      bool think_calc, uint32_t eot_id, uint32_t eos_id,
      const kps::keel::gemma4::Gemma4ForwardResult& open_step_out,
      double sample_temp, uint64_t sample_seed,
      const std::function<bool()>& transport_cancelled,
      ChoiceLmRawOut& chain_out, int& out_status, std::string& out_err,
      const std::vector<float>* choice_span_h_opts = nullptr) {
    static constexpr double kThinkTopP = 0.90;
    DeterministicRng rng(sample_seed);
    auto pick_tok = [&](const kps::keel::gemma4::Gemma4ForwardResult& fwd_step) -> int32_t {
      if (sample_temp <= 1e-6) return fwd_step.argmax_token;
      return sample_token_temp_top_p(
          fwd_step.logits, fwd_step.argmax_token, sample_temp, kThinkTopP, rng);
    };

    const bool collect_s15_thought =
        engine_.has_choice_span_s15() && choice_span_h_opts != nullptr &&
        !choice_span_h_opts->empty();
    const size_t h_dim = static_cast<size_t>(engine_.arch().hidden_size);
    std::vector<float> h_thought_acc;
    size_t n_thought_states = 0u;
    auto push_thought_hidden = [&](const kps::keel::gemma4::Gemma4ForwardResult& step_res) {
      if (!collect_s15_thought || step_res.last_hidden.size() != h_dim) return;
      h_thought_acc.insert(h_thought_acc.end(), step_res.last_hidden.begin(),
                           step_res.last_hidden.end());
      ++n_thought_states;
    };

    int32_t next_tok = pick_tok(open_step_out);
    std::vector<uint32_t> thought_ids;
    std::string thought_text_acc;
    size_t calc_triggers = 0u;
    size_t injected_tokens = 0u;
    for (int32_t step = 0; step < think_tokens && next_tok >= 0; ++step) {
      if (transport_cancelled && transport_cancelled()) {
        out_status = 499;
        out_err = "request cancelled during short-thought";
        return false;
      }
      const uint32_t tok_u = static_cast<uint32_t>(next_tok);
      if (tok_u == 101u || tok_u == eot_id || tok_u == eos_id) break;
      thought_ids.push_back(tok_u);
      bool did_inject = false;
      if (think_calc) {
        thought_text_acc += clean_sentencepiece_spaces(
            kps::keel::token_to_piece(archive_.tokenizer(), tok_u, /*special=*/true));
        if (calc_triggers < kps::keel::gemma4::kS15CalcMaxTriggers &&
            injected_tokens < kps::keel::gemma4::kS15CalcMaxInjectedTokens &&
            thought_text_acc.size() >= 4u &&
            thought_text_acc.compare(thought_text_acc.size() - 2u, 2u, "]]") == 0) {
          if (const auto res_str =
                  kps::keel::gemma4::detect_and_eval_s15_calc_trigger(thought_text_acc)) {
            std::vector<uint32_t> inj_ids;
            std::string terr;
            bool tok_ok = false;
            try {
              tok_ok = archive_.tokenize(*res_str, inj_ids, /*add_bos=*/false,
                                         /*parse_special=*/false, terr);
            } catch (const std::exception&) {
              tok_ok = false;
            }
            const int32_t cur_seq = engine_.slot_seq_len(slot);
            if (tok_ok && !inj_ids.empty() &&
                injected_tokens + inj_ids.size() <=
                    kps::keel::gemma4::kS15CalcMaxInjectedTokens &&
                cur_seq + 1 + static_cast<int32_t>(inj_ids.size()) + 1 <= cfg_.max_ctx) {
              kps::keel::gemma4::Gemma4ForwardResult tok_out;
              if (!engine_.decode_step(slot, tok_u, loop_passes, /*compute_logits=*/false,
                                       /*compute_choice=*/false, tok_out, out_err)) {
                out_status = 500;
                return false;
              }
              push_thought_hidden(tok_out);
              const bool want_next_logits = (step + 1 < think_tokens);
              for (size_t ii = 0u; ii < inj_ids.size(); ++ii) {
                const bool is_last = (ii + 1u == inj_ids.size());
                kps::keel::gemma4::Gemma4ForwardResult inj_out;
                if (!engine_.decode_step(slot, inj_ids[ii], loop_passes,
                                         /*compute_logits=*/(is_last && want_next_logits),
                                         /*compute_choice=*/false, inj_out, out_err)) {
                  out_status = 500;
                  return false;
                }
                push_thought_hidden(inj_out);
                thought_ids.push_back(inj_ids[ii]);
                thought_text_acc += clean_sentencepiece_spaces(kps::keel::token_to_piece(
                    archive_.tokenizer(), inj_ids[ii], /*special=*/true));
                if (is_last && want_next_logits) {
                  next_tok = pick_tok(inj_out);
                }
              }
              ++calc_triggers;
              injected_tokens += inj_ids.size();
              did_inject = true;
            }
          }
        }
      }
      if (step + 1 >= think_tokens) break;
      if (!did_inject) {
        kps::keel::gemma4::Gemma4ForwardResult step_out;
        if (!engine_.decode_step(slot, tok_u, loop_passes, /*compute_logits=*/true,
                                 /*compute_choice=*/false, step_out, out_err)) {
          out_status = 500;
          return false;
        }
        push_thought_hidden(step_out);
        next_tok = pick_tok(step_out);
      }
    }
    kps::keel::gemma4::Gemma4ForwardResult final_fwd;
    if (!engine_.decode_step(slot, 101u, loop_passes, /*compute_logits=*/false,
                             /*compute_choice=*/true, final_fwd, out_err)) {
      out_status = 500;
      return false;
    }
    if (collect_s15_thought && n_thought_states > 0u) {
      if (!engine_.apply_choice_span_s15(
              *choice_span_h_opts, n_options, h_thought_acc, n_thought_states,
              final_fwd.choice_logits, out_err)) {
        out_status = 500;
        return false;
      }
    }
    if (!extract_choice_lm_out(n_options, /*use_choice_lm=*/true, final_fwd, chain_out,
                               out_status, out_err)) {
      return false;
    }
    std::vector<uint64_t> gen64(thought_ids.begin(), thought_ids.end());
    chain_out.thought_tokens_used = static_cast<int32_t>(thought_ids.size());
    chain_out.thought_applied = true;
    chain_out.thought_text = clean_sentencepiece_spaces(
        kps::keel::detokenize_ids(archive_.tokenizer(), gen64));
    out_status = 200;
    return true;
  }

  // System-1.5 short-thought readout on the SAME KV slot already holding the exact
  // choice_lm prefill (fast T=1). `fast_fwd` is that prefill's forward result. On a
  // confident fast answer (think_margin > 0 and top1-top2 gap >= margin) this returns
  // the fast readout untouched with thought_tokens_used == 0. Otherwise it opens the
  // Gemma-4 thought channel (100 + encode("thought\n")), decodes `canon_chains`
  // chains (chain 0 greedy, chains 1..canon_chains-1 stochastic via KV rewind with
  // zero prompt re-prefill!), stopping on 101 / <turn|> / EOS, then feeds 101 with
  // compute_choice=true. Caller owns slot cleanup after return.
  [[nodiscard]] bool apply_short_thought(
      int32_t slot, int32_t loop_passes, size_t n_options, int32_t think_tokens,
      double think_margin, const std::function<bool()>& transport_cancelled,
      kps::keel::gemma4::Gemma4ForwardResult& fast_fwd, ChoiceLmRawOut& out,
      int& out_status, std::string& out_err, bool think_calc = false,
      int32_t canon_chains = 1, double think_temp = 0.55,
      std::string_view prompt_for_seed = {},
      std::optional<double> force_sample_temp = std::nullopt,
      uint64_t force_sample_seed = 0u) {
    if (!extract_choice_lm_out(n_options, /*use_choice_lm=*/true, fast_fwd, out, out_status,
                               out_err)) {
      return false;
    }
    if (think_margin > 0.0) {
      const double eff_tau = choice_lm_seat_temp(out.seat_tau, "choice");
      std::vector<double> scaled_logits(out.raw_logits.size());
      for (size_t i = 0; i < out.raw_logits.size(); ++i) {
        scaled_logits[i] = out.raw_logits[i] / eff_tau;
      }
      const std::vector<double> fast_probs = softmax_f64(scaled_logits);
      if (top1_top2_gap(fast_probs) >= think_margin) {
        out.thought_tokens_used = 0;
        out.thought_applied = false;
        out.thought_text.clear();
        out.thought_chains_out.clear();
        out.think_chains_run = 0;
        out_status = 200;
        return true;
      }
    }
    std::vector<double> saved_fast_raw_logits = out.raw_logits;
    const double saved_fast_seat_tau = out.seat_tau;
    std::vector<float> saved_fast_last_hidden = out.last_hidden;
    std::vector<uint32_t> open_ids;
    open_ids.push_back(100u);  // '<|channel>'
    {
      std::vector<uint32_t> thought_ids;
      std::string terr;
      try {
        if (!archive_.tokenize("thought\n", thought_ids, /*add_bos=*/false,
                               /*parse_special=*/true, terr)) {
          out_status = 500;
          out_err = "short-thought: failed to tokenize 'thought\\n'";
          return false;
        }
      } catch (const std::exception&) {
        out_status = 500;
        out_err = "short-thought: failed to tokenize 'thought\\n'";
        return false;
      }
      open_ids.insert(open_ids.end(), thought_ids.begin(), thought_ids.end());
    }
    if (open_ids.empty()) {
      out_status = 500;
      out_err = "short-thought: empty thought-open token sequence";
      return false;
    }
    const uint32_t eot_id = resolve_special_token_id("<turn|>", 106u);
    const uint32_t eos_id = engine_.arch().tokens.eos_token_id;
    kps::keel::gemma4::Gemma4ForwardResult open_step_out;
    for (size_t oi = 0u; oi < open_ids.size(); ++oi) {
      const bool is_last_open = (oi + 1u == open_ids.size());
      if (!engine_.decode_step(slot, open_ids[oi], loop_passes,
                               /*compute_logits=*/is_last_open,
                               /*compute_choice=*/false, open_step_out, out_err)) {
        out_status = 500;
        return false;
      }
    }

    const std::vector<float>* h_opts_ptr =
        fast_fwd.choice_span_h_opts.empty() ? nullptr : &fast_fwd.choice_span_h_opts;
    const int32_t m_canon = std::max(1, canon_chains);
    if (m_canon == 1) {
      const double eff_temp = force_sample_temp.value_or(0.0);
      const uint64_t eff_seed = force_sample_temp.has_value()
                                    ? force_sample_seed
                                    : derive_thought_chain_seed(prompt_for_seed, 0);
      ChoiceLmRawOut ch0;
      if (!decode_one_thought_chain(slot, loop_passes, n_options, think_tokens, think_calc,
                                    eot_id, eos_id, open_step_out, eff_temp, eff_seed,
                                    transport_cancelled, ch0, out_status, out_err, h_opts_ptr)) {
        return false;
      }
      out.raw_logits = std::move(ch0.raw_logits);
      out.seat_tau = ch0.seat_tau;
      out.last_hidden = std::move(ch0.last_hidden);
      out.thought_tokens_used = ch0.thought_tokens_used;
      out.thought_applied = true;
      out.thought_text = std::move(ch0.thought_text);
      out.thought_chains_out.clear();
      out.think_chains_run = 1;
      out.fast_raw_logits = std::move(saved_fast_raw_logits);
      out.fast_seat_tau = saved_fast_seat_tau;
      out.fast_last_hidden = std::move(saved_fast_last_hidden);
      out_status = 200;
      return true;
    }

    // Multi-chain canonical KV-forked decode: park right after `open_ids`, rewind between chains.
    const int32_t open_seq_len = engine_.slot_seq_len(slot);
    const int32_t max_chain_growth =
        think_tokens + static_cast<int32_t>(kps::keel::gemma4::kS15CalcMaxInjectedTokens) + 2;
    const bool need_seal_cp = !engine_.can_grow_and_return(slot, max_chain_growth);
    kps::keel::gemma4::Gemma4SlotCheckpoint open_cp{};
    if (need_seal_cp) {
      open_cp = engine_.save_seal_checkpoint(slot, 0u);
    }

    out.thought_chains_out.clear();
    out.thought_chains_out.reserve(static_cast<size_t>(m_canon));
    int32_t total_toks = 0;
    for (int32_t m = 0; m < m_canon; ++m) {
      if (m > 0) {
        if (engine_.slot_seq_len(slot) != open_seq_len &&
            !engine_.truncate_slot_seq_len(slot, open_seq_len)) {
          if (!need_seal_cp) out_err = "short-thought: SWA ring wrapped unexpectedly between chains";
          if (!need_seal_cp || !engine_.rollback_slot(open_cp, out_err)) {
            out_status = 500;
            return false;
          }
        }
      }
      const double ch_temp = (m == 0) ? 0.0 : think_temp;
      const uint64_t ch_seed = derive_thought_chain_seed(prompt_for_seed, m);
      ChoiceLmRawOut ch_out;
      if (!decode_one_thought_chain(slot, loop_passes, n_options, think_tokens, think_calc,
                                    eot_id, eos_id, open_step_out, ch_temp, ch_seed,
                                    transport_cancelled, ch_out, out_status, out_err, h_opts_ptr)) {
        return false;
      }
      const double pen = compute_thought_commit_penalty(ch_out.thought_text);
      total_toks += ch_out.thought_tokens_used;
      out.thought_chains_out.push_back({ch_out.raw_logits, ch_out.seat_tau, pen});
      if (m == 0) {
        out.raw_logits = std::move(ch_out.raw_logits);
        out.seat_tau = ch_out.seat_tau;
        out.last_hidden = std::move(ch_out.last_hidden);
        out.thought_text = std::move(ch_out.thought_text);
      }
    }
    out.thought_tokens_used = total_toks;
    out.thought_applied = true;
    out.think_chains_run = m_canon;
    out.fast_raw_logits = std::move(saved_fast_raw_logits);
    out.fast_seat_tau = saved_fast_seat_tau;
    out.fast_last_hidden = std::move(saved_fast_last_hidden);
    out_status = 200;
    return true;
  }

  // One choice question as a whole prompt: its words, media, option spans and state span.
  struct ChoicePrompt {
    std::string text;
    kps::keel::gemma4::MultimodalSequence seq;
    std::vector<kps::keel::gemma4::MediaInsertionItem> items;
    std::vector<kps::keel::gemma4::Gemma4ChoiceSpan> spans;
    size_t l14_pool_start{0u};
    size_t l14_pool_end{0u};
  };

  [[nodiscard]] bool prepare_choice_prompt(
      std::string_view state,
      std::string_view ask,
      const std::vector<std::pair<std::string, std::string>>& options,
      const ParsedMediaRequest& media,
      const std::function<bool()>& transport_cancelled,
      bool sandwich_ask,
      bool capture_l14_mean,
      ChoicePrompt& out,
      int& out_status,
      std::string& out_err) {
    out = {};
    auto& [prompt, qseq, qitems, span_vec, l14_pool_start, l14_pool_end] = out;
    if (options.empty()) {
      out_status = 400;
      out_err = "choice_lm requires at least 1 option";
      return false;
    }
    if (options.size() > kps::keel::gemma4::kMaxChoiceOptions) {
      out_status = 400;
      out_err = "choice criteria count (" + std::to_string(options.size()) +
                ") exceeds choice_lm limit of " +
                std::to_string(kps::keel::gemma4::kMaxChoiceOptions) + " options";
      return false;
    }

    auto tok_len = [this](std::string_view txt) -> std::optional<size_t> {
      std::vector<uint32_t> ids;
      std::string terr;
      try {
        if (!archive_.tokenize(txt, ids, /*add_bos=*/true, /*parse_special=*/true, terr)) {
          return std::nullopt;
        }
      } catch (const std::exception&) {
        return std::nullopt;
      }
      return ids.size();
    };
    std::vector<std::pair<std::string, std::string>> safe_options;
    const auto* opts_ptr = &options;
    if (!tokenizer_supports_emdash_) {
      safe_options = options;
      for (auto& kv : safe_options) {
        size_t pos = 0;
        while ((pos = kv.second.find("\xe2\x80\x94", pos)) != std::string::npos) {
          kv.second.replace(pos, 3u, "-");
          pos += 1u;
        }
      }
      opts_ptr = &safe_options;
    }
    std::string eff_state;
    std::string tail_compare;
    resolve_compare_facts_placement(state, ask, *opts_ptr, eff_state, tail_compare);
    std::pair<size_t, size_t> state_byte_range{0u, 0u};
    prompt = build_lm_choice_prompt_text(
        prompt_style_, eff_state, ask, *opts_ptr, static_cast<size_t>(cfg_.max_ctx),
        !media.payloads.empty(), tok_len, sandwich_ask, &state_byte_range, tail_compare);

    if (!prepare_sequence(prompt, media, transport_cancelled, qseq, qitems, out_status, out_err)) {
      return false;
    }

    // Compute exact State-only token span `[state_tok_start, state_tok_end)` from exact UTF-8
    // byte offsets whenever L14 mean capture is requested (`fewshot_ttt_ridge_l14`).
    if (capture_l14_mean && state_byte_range.second > state_byte_range.first &&
        state_byte_range.second <= prompt.size() && !qseq.token_ids.empty()) {
      const size_t n_tok = qseq.token_ids.size();
      std::vector<uint32_t> prefix_ids;
      std::string terr;
      const std::string_view prefix_sv(prompt.data(), state_byte_range.first);
      if (archive_.tokenize(prefix_sv, prefix_ids, /*add_bos=*/true, /*parse_special=*/true, terr)) {
        size_t lcp_s = 0u;
        while (lcp_s < prefix_ids.size() && lcp_s < n_tok &&
               prefix_ids[lcp_s] == qseq.token_ids[lcp_s]) {
          ++lcp_s;
        }
        size_t tok_e = 0u;
        if (qseq.media_spans.empty()) {
          std::vector<uint32_t> through_ids;
          const std::string_view through_sv(prompt.data(), state_byte_range.second);
          if (archive_.tokenize(through_sv, through_ids, /*add_bos=*/true, /*parse_special=*/true,
                                terr)) {
            size_t lcp_e = 0u;
            while (lcp_e < through_ids.size() && lcp_e < n_tok &&
                   through_ids[lcp_e] == qseq.token_ids[lcp_e]) {
              ++lcp_e;
            }
            tok_e = (lcp_e == through_ids.size()) ? lcp_e : std::min(lcp_e + 1u, n_tok);
          }
        } else {
          std::vector<uint32_t> tail_ids;
          const std::string_view tail_sv(prompt.data() + state_byte_range.second,
                                         prompt.size() - state_byte_range.second);
          if (archive_.tokenize(tail_sv, tail_ids, /*add_bos=*/false, /*parse_special=*/true,
                                terr)) {
            size_t lcs = 0u;
            while (lcs < tail_ids.size() && lcs < n_tok &&
                   tail_ids[tail_ids.size() - 1u - lcs] == qseq.token_ids[n_tok - 1u - lcs]) {
              ++lcs;
            }
            tok_e = n_tok - lcs;
          }
        }
        if (tok_e > lcp_s && tok_e <= n_tok) {
          l14_pool_start = lcp_s;
          l14_pool_end = tok_e;
        }
      }
    }

    const bool use_choice_lm = engine_.has_choice_lm();
    if (engine_.has_choice_span() && archive_.has_tokenizer()) {
      std::vector<const float*> mm_mask(qseq.token_ids.size(), nullptr);
      float dummy_mm = 0.0f;
      for (const auto& sp : qseq.media_spans) {
        const size_t end = std::min<size_t>(
            qseq.token_ids.size(),
            static_cast<size_t>(sp.soft_start) + static_cast<size_t>(sp.soft_len));
        for (size_t p = sp.soft_start; p < end; ++p) mm_mask[p] = &dummy_mm;
      }
      span_vec = kps::keel::gemma4::find_lm_choice_option_token_spans(
          archive_.tokenizer(), qseq.token_ids.data(), qseq.token_ids.size(),
          options.size(), mm_mask.data());
    }
    if (use_choice_lm && options.size() > engine_.choice_e_letters_rows() &&
        (!engine_.has_choice_span() || span_vec.size() != options.size())) {
      out_status = 400;
      out_err = "choice criteria count (" + std::to_string(options.size()) +
                ") exceeds bundle choice_lm limit (" +
                std::to_string(engine_.choice_e_letters_rows()) +
                ") without active choice_span fallback";
      return false;
    }
    return true;
  }

  // One of several independent questions of a call.
  struct ChoiceAsk {
    std::string_view state;
    std::string_view ask;
    const std::vector<std::pair<std::string, std::string>>* options{nullptr};
    const ParsedMediaRequest* media{nullptr};
    bool sandwich_ask{false};
    bool capture_l14_mean{false};
    ChoiceLmRawOut* out{nullptr};
  };

  // Answer questions that do not need each other's answers. Where the engine packs and no page may
  // be shared they go in together and share its passes; elsewhere one follows the other.
  [[nodiscard]] bool eval_choice_asks(
      const kps::keel::gemma4::ScopeAuthContext& scope,
      std::string_view scope_ns,
      bool allow_shared_cache,
      std::span<const ChoiceAsk> asks,
      int32_t loop_passes,
      const std::function<bool()>& transport_cancelled,
      int& out_status,
      std::string& out_err) {
    out_status = 200;
    std::vector<ChoicePrompt> prompts(asks.size());
    bool together = asks.size() > 1u && !allow_shared_cache && engine_.can_pack(2u, loop_passes);
    for (size_t i = 0u; i < asks.size() && together; ++i) {
      const auto& q = asks[i];
      if (!prepare_choice_prompt(q.state, q.ask, *q.options, *q.media, transport_cancelled, q.sandwich_ask,
                                 q.capture_l14_mean, prompts[i], out_status, out_err)) {
        return false;
      }
      together = engine_.can_pack(prompts[i].seq.token_ids.size(), loop_passes);
    }
    if (!together) {
      for (const auto& q : asks) {
        if (!eval_choice_lm_raw(scope, scope_ns, allow_shared_cache, q.state, q.ask, *q.options, *q.media,
                                loop_passes, transport_cancelled, *q.out, out_status, out_err,
                                q.sandwich_ask, /*think_tokens=*/0, /*think_margin=*/0.0,
                                q.capture_l14_mean)) {
          return false;
        }
      }
      return true;
    }
    const bool use_choice_lm = engine_.has_choice_lm();
    std::vector<kps::keel::gemma4::Gemma4ForwardResult> fwds(asks.size());
    std::vector<std::vector<kps::keel::gemma4::Gemma4MediaSpan>> media(asks.size());
    std::vector<kps::keel::gemma4::Gemma4RowRequest> rows;
    for (size_t i = 0u; i < asks.size(); ++i) {
      auto row = whole_prompt_row(prompts[i].seq, prompts[i].items, media[i], fwds[i]);
      row.choice_spans = prompts[i].spans.empty() ? nullptr : prompts[i].spans.data();
      row.n_choice_spans = prompts[i].spans.size();
      row.compute_logits = !use_choice_lm;
      row.compute_choice = use_choice_lm;
      row.capture_l14_mean = asks[i].capture_l14_mean;
      row.l14_pool_start = prompts[i].l14_pool_start;
      row.l14_pool_end = prompts[i].l14_pool_end;
      rows.push_back(row);
    }
    if (!score_rows(rows, transport_cancelled, out_status, out_err)) return false;
    for (size_t i = 0u; i < asks.size(); ++i) {
      *asks[i].out = {};
      if (!extract_choice_lm_out(asks[i].options->size(), use_choice_lm, fwds[i], *asks[i].out,
                                 out_status, out_err)) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] bool eval_choice_lm_raw(
      const kps::keel::gemma4::ScopeAuthContext& scope,
      std::string_view scope_ns,
      bool allow_shared_cache,
      std::string_view state,
      std::string_view ask,
      const std::vector<std::pair<std::string, std::string>>& options,
      const ParsedMediaRequest& media,
      int32_t loop_passes,
      const std::function<bool()>& transport_cancelled,
      ChoiceLmRawOut& out,
      int& out_status,
      std::string& out_err,
      bool sandwich_ask = false, int32_t think_tokens = 0, double think_margin = 0.0,
      bool capture_l14_mean = false, bool think_calc = false,
      int32_t think_chains = 1, double think_temp = 0.55,
      std::optional<double> force_sample_temp = std::nullopt,
      uint64_t force_sample_seed = 0u) {
    out = {};
    ChoicePrompt whole;
    if (!prepare_choice_prompt(state, ask, options, media, transport_cancelled, sandwich_ask, capture_l14_mean, whole,
                               out_status, out_err)) {
      return false;
    }
    auto& [prompt, qseq, qitems, span_vec, l14_pool_start, l14_pool_end] = whole;
    kps::keel::gemma4::Gemma4ForwardResult fwd;
    const bool use_choice_lm = engine_.has_choice_lm();
    int32_t q_slot = -1;
    std::optional<SlotLease> q_lease;
    const bool think_active = (think_tokens > 0 && use_choice_lm);
    const int32_t m_total = std::max(1, think_chains);
    const int32_t m_perm =
        (think_active && m_total >= 4 && options.size() >= 2u) ? (m_total >= 5 ? 2 : 1) : 0;
    const int32_t m_canon = m_total - m_perm;
    auto run_permuted_thought_chains = [&]() -> bool {
      if (!out.thought_applied || m_perm <= 0) return true;
      for (int32_t pi = 0; pi < m_perm; ++pi) {
        const int32_t chain_idx = m_canon + pi;
        const bool is_reversed = (pi + 1 == m_perm);
        const size_t cyclic_shift = is_reversed ? 0u : (options.size() / 2u);
        std::vector<std::pair<std::string, std::string>> perm_opts =
            is_reversed
                ? std::vector<std::pair<std::string, std::string>>(options.rbegin(), options.rend())
                : rotate_options_cyclic(options, cyclic_shift);
        std::string perm_state(state);
        std::string perm_ask(ask);
        (void)hoist_fewshot_examples_to_prefix(perm_state, perm_ask,
                                               cfg_.hoist_letters ? &perm_opts : nullptr);
        ChoiceLmRawOut perm_out;
        const uint64_t perm_seed = derive_thought_chain_seed(prompt, chain_idx);
        if (!eval_choice_lm_raw(scope, scope_ns, allow_shared_cache, perm_state, perm_ask,
                                perm_opts, media, loop_passes, transport_cancelled, perm_out,
                                out_status, out_err, sandwich_ask, think_tokens,
                                /*think_margin=*/0.0, /*capture_l14_mean=*/false, think_calc,
                                /*think_chains=*/1, /*think_temp=*/0.35,
                                /*force_sample_temp=*/0.35, /*force_sample_seed=*/perm_seed)) {
          return false;
        }
        const size_t k = options.size();
        std::vector<double> canon_raw(k, 0.0);
        if (is_reversed) {
          for (size_t c = 0u; c < k; ++c) canon_raw[c] = perm_out.raw_logits[k - 1u - c];
        } else {
          canon_raw = unrotate_vector_cyclic(perm_out.raw_logits, cyclic_shift);
        }
        out.thought_chains_out.push_back(
            {std::move(canon_raw), perm_out.seat_tau,
             compute_thought_commit_penalty(perm_out.thought_text)});
        out.thought_tokens_used += perm_out.thought_tokens_used;
        out.cached_tokens += perm_out.cached_tokens;
        out.think_chains_run += 1;
      }
      return true;
    };
    const size_t hoisted_len =
        (!capture_l14_mean && allow_shared_cache && media.payloads.empty() &&
         !engine_.arch().bidirectional_full && !engine_.has_choice_span() && !engine_.has_xval_num())
            ? find_hoisted_prefix_tokens(prompt, qseq)
            : 0u;
    if (hoisted_len > 0u) {
      // Cache and park slot at the hoisted few-shot prefix so subsequent items
      // on the same task reuse the entire worked-example KV cache.
      const auto prefix_seq = slice_prefix_sequence(qseq, hoisted_len);
      kps::keel::gemma4::Gemma4ForwardResult prefix_fwd;
      if (!run_cached_prefill_auto_slot(scope, scope_ns, /*allow_shared_cache=*/true,
                                        prefix_seq, qitems, loop_passes,
                                        /*compute_logits=*/false, /*compute_choice=*/false,
                                        transport_cancelled, q_slot, q_lease, prefix_fwd,
                                        out.cached_tokens, out_status, out_err)) {
        return false;
      }
      kps::keel::gemma4::Gemma4SlotCheckpoint prefix_cp{};
      bool have_cp = false;
      {
        std::lock_guard<std::mutex> lk(slot_mu_);
        const auto& sb = slot_states_[static_cast<size_t>(q_slot)];
        if (sb.has_checkpoint && sb.checkpoint.scope_id == scope.scope_id &&
            sb.checkpoint.seq_len == static_cast<int32_t>(hoisted_len)) {
          prefix_cp = sb.checkpoint;
          have_cp = true;
        }
      }
      if (!have_cp) {
        prefix_cp = engine_.save_seal_checkpoint(q_slot, scope.scope_id);
        std::lock_guard<std::mutex> lk(slot_mu_);
        auto& sb = slot_states_[static_cast<size_t>(q_slot)];
        sb.checkpoint = prefix_cp;
        sb.has_checkpoint = true;
      }
      const size_t suffix_len = qseq.token_ids.size() - hoisted_len;
      if (!engine_.prefill_and_eval(q_slot, qseq.token_ids.data() + hoisted_len, suffix_len,
                                    nullptr, 0u, loop_passes, !use_choice_lm, use_choice_lm,
                                    fwd, out_err, nullptr, transport_cancelled)) {
        const bool cancelled =
            (transport_cancelled && transport_cancelled()) ||
            (out_err.find("cancelled") != std::string::npos);
        (void)rollback_slot_safe(q_slot, scope.scope_id);
        out_status = cancelled ? 499 : 500;
        return false;
      }
      bool thought_ok = true;
      if (think_active) {
        thought_ok = apply_short_thought(
            q_slot, loop_passes, options.size(), think_tokens, think_margin,
            transport_cancelled, fwd, out, out_status, out_err, think_calc,
            m_canon, think_temp, prompt, force_sample_temp, force_sample_seed);
      }
      std::string rerr;
      if (!engine_.rollback_slot(prefix_cp, rerr)) {
        clear_ephemeral_slot(q_slot);
      } else {
        std::lock_guard<std::mutex> lk(slot_mu_);
        slot_states_[static_cast<size_t>(q_slot)].seq_len = engine_.slot_seq_len(q_slot);
      }
      q_lease.reset();
      if (think_active) {
        if (!thought_ok) return false;
        return run_permuted_thought_chains();
      }
    } else {
      if (!run_cached_prefill_auto_slot(scope, scope_ns, allow_shared_cache, qseq, qitems,
                                        loop_passes, !use_choice_lm, use_choice_lm,
                                        transport_cancelled, q_slot, q_lease,
                                        fwd, out.cached_tokens, out_status, out_err,
                                        span_vec.empty() ? nullptr : span_vec.data(),
                                        span_vec.size(), capture_l14_mean,
                                        l14_pool_start, l14_pool_end,
                                        /*continued=*/think_active)) {
        return false;
      }
      if (think_active) {
        // Same KV slot, same prompt: fast readout first (margin skip), else think
        // on this slot and read the choice head off the 101 step. On failure the
        // slot is restored/cleared below before returning.
        const bool thought_ok = apply_short_thought(
            q_slot, loop_passes, options.size(), think_tokens, think_margin,
            transport_cancelled, fwd, out, out_status, out_err, think_calc,
            m_canon, think_temp, prompt, force_sample_temp, force_sample_seed);
        if (!allow_shared_cache) {
          clear_ephemeral_slot(q_slot);
        } else {
          (void)rollback_slot_safe(q_slot, scope.scope_id);
        }
        q_lease.reset();
        if (!thought_ok) return false;
        return run_permuted_thought_chains();
      }
      if (!allow_shared_cache) {
        clear_ephemeral_slot(q_slot);
      }
      q_lease.reset();
    }

    return extract_choice_lm_out(
        options.size(), use_choice_lm, fwd, out, out_status, out_err);
  }

  // Evaluates `shifts.size()` cyclic rotations of `options` while prefilling the longest common
  // token prefix (state + media + ask + Options header) ONCE on a single leased slot and rolling
  // back to that sealed prefix checkpoint between rotations.
  [[nodiscard]] bool eval_choice_lm_perms(
      const kps::keel::gemma4::ScopeAuthContext& scope,
      std::string_view scope_ns,
      bool allow_shared_cache,
      std::string_view state,
      std::string_view ask,
      const std::vector<std::pair<std::string, std::string>>& options,
      const std::vector<size_t>& shifts,
      const ParsedMediaRequest& media,
      int32_t loop_passes,
      bool sandwich_ask,
      const std::function<bool()>& transport_cancelled,
      std::vector<ChoiceLmRawOut>& out_perms,
      uint32_t& out_prefix_cached_tokens,
      int& out_status,
      std::string& out_err) {
    out_perms.clear();
    out_prefix_cached_tokens = 0u;
    if (options.empty() || shifts.empty()) {
      out_status = 400;
      out_err = "choice_lm requires at least 1 option and 1 permutation";
      return false;
    }
    if (options.size() > kps::keel::gemma4::kMaxChoiceOptions) {
      out_status = 400;
      out_err = "choice criteria count (" + std::to_string(options.size()) +
                ") exceeds choice_lm limit of " +
                std::to_string(kps::keel::gemma4::kMaxChoiceOptions) + " options";
      return false;
    }
    if (engine_.has_choice_lm() && options.size() > engine_.choice_e_letters_rows() &&
        !engine_.has_choice_span()) {
      out_status = 400;
      out_err = "choice criteria count (" + std::to_string(options.size()) +
                ") exceeds bundle choice_lm limit (" +
                std::to_string(engine_.choice_e_letters_rows()) +
                ") without active choice_span fallback";
      return false;
    }

    auto tok_len = [this](std::string_view txt) -> std::optional<size_t> {
      std::vector<uint32_t> ids;
      std::string terr;
      try {
        if (!archive_.tokenize(txt, ids, /*add_bos=*/true, /*parse_special=*/true, terr)) {
          return std::nullopt;
        }
      } catch (const std::exception&) {
        return std::nullopt;
      }
      return ids.size();
    };
    std::vector<std::pair<std::string, std::string>> safe_options;
    const auto* opts_ptr = &options;
    if (!tokenizer_supports_emdash_) {
      safe_options = options;
      for (auto& kv : safe_options) {
        size_t pos = 0;
        while ((pos = kv.second.find("\xe2\x80\x94", pos)) != std::string::npos) {
          kv.second.replace(pos, 3u, "-");
          pos += 1u;
        }
      }
      opts_ptr = &safe_options;
    }

    std::vector<kps::keel::gemma4::MediaInsertionItem> qitems;
    if (!encode_media_items(media, transport_cancelled, qitems, out_status, out_err)) {
      return false;
    }

    std::string prompt0;
    std::vector<kps::keel::gemma4::MultimodalSequence> qseqs(shifts.size());
    size_t min_seq_len = std::numeric_limits<size_t>::max();
    for (size_t p = 0; p < shifts.size(); ++p) {
      const auto rot_opts = rotate_options_cyclic(*opts_ptr, shifts[p]);
      std::string eff_state;
      std::string tail_compare;
      resolve_compare_facts_placement(state, ask, rot_opts, eff_state, tail_compare);
      const std::string prompt = build_lm_choice_prompt_text(
          prompt_style_, eff_state, ask, rot_opts, static_cast<size_t>(cfg_.max_ctx),
          !media.payloads.empty(), tok_len, sandwich_ask, nullptr, tail_compare);
      if (p == 0u) prompt0 = prompt;
      if (!tokenize_sequence_with_items(prompt, media, qitems, qseqs[p], out_status, out_err)) {
        return false;
      }
      min_seq_len = std::min(min_seq_len, qseqs[p].token_ids.size());
    }

    // Find the exact common token prefix across all rotations, leaving >= 1 suffix token and
    // never splitting inside a media span.
    size_t shared_len = (min_seq_len > 1u) ? (min_seq_len - 1u) : 0u;
    for (size_t p = 1; p < qseqs.size() && shared_len > 0u; ++p) {
      size_t lcp = 0u;
      while (lcp < shared_len && qseqs[p].token_ids[lcp] == qseqs[0].token_ids[lcp]) {
        ++lcp;
      }
      shared_len = lcp;
    }
    auto clamp_spans = [&](const std::vector<kps::keel::gemma4::MediaSpanRecord>& spans) {
      for (const auto& sp : spans) {
        if (sp.span_start >= shared_len) break;
        if (sp.span_start + sp.span_len > shared_len) {
          shared_len = sp.span_start;
          break;
        }
        bool all_match = true;
        for (size_t p = 1; p < qseqs.size(); ++p) {
          bool matched = false;
          for (const auto& qs : qseqs[p].media_spans) {
            if (qs.span_start == sp.span_start && qs.span_len == sp.span_len &&
                qs.kind == sp.kind && qs.content_sha256 == sp.content_sha256 &&
                qs.preproc_params_sha256 == sp.preproc_params_sha256) {
              matched = true;
              break;
            }
          }
          if (!matched) {
            all_match = false;
            break;
          }
        }
        if (!all_match) {
          shared_len = sp.span_start;
          break;
        }
      }
    };
    clamp_spans(qseqs[0].media_spans);

    // Degenerate zero-prefix fallback: score each rotation independently.
    if (shared_len == 0u || engine_.arch().bidirectional_full ||
        engine_.has_choice_span() || engine_.has_xval_num()) {
      out_perms.resize(shifts.size());
      std::vector<std::vector<std::pair<std::string, std::string>>> orders;
      std::vector<ChoiceAsk> asks;
      for (const size_t shift : shifts) orders.push_back(rotate_options_cyclic(options, shift));
      for (size_t p = 0; p < shifts.size(); ++p) {
        asks.push_back({state, ask, &orders[p], &media, sandwich_ask, false, &out_perms[p]});
      }
      if (!eval_choice_asks(scope, scope_ns, allow_shared_cache, asks, loop_passes, transport_cancelled,
                            out_status, out_err)) {
        return false;
      }
      if (!out_perms.empty()) out_prefix_cached_tokens = out_perms[0].cached_tokens;
      return true;
    }

    // Build shared prefix sequence [0, shared_len) and prefill/reuse ONCE on a leased slot.
    // When a hoisted few-shot prefix exists inside [0, shared_len), seal and park the slot at
    // `hoisted_len` so subsequent items on the same task skip recomputing the worked examples.
    const size_t raw_hoisted_len =
        (allow_shared_cache && media.payloads.empty())
            ? find_hoisted_prefix_tokens(prompt0, qseqs[0])
            : 0u;
    const size_t hoisted_len = (raw_hoisted_len > 0u && raw_hoisted_len < shared_len) ? raw_hoisted_len : 0u;

    kps::keel::gemma4::Gemma4ForwardResult prefix_fwd;
    int32_t slot = -1;
    std::optional<SlotLease> lease;
    kps::keel::gemma4::Gemma4SlotCheckpoint prefix_cp{};
    kps::keel::gemma4::Gemma4SlotCheckpoint restore_cp{};
    if (hoisted_len > 0u) {
      const auto examples_seq = slice_prefix_sequence(qseqs[0], hoisted_len);
      if (!run_cached_prefill_auto_slot(scope, scope_ns, /*allow_shared_cache=*/true,
                                        examples_seq, qitems, loop_passes,
                                        /*compute_logits=*/false, /*compute_choice=*/false,
                                        transport_cancelled, slot, lease, prefix_fwd,
                                        out_prefix_cached_tokens, out_status, out_err)) {
        return false;
      }
      bool have_ex_cp = false;
      {
        std::lock_guard<std::mutex> lk(slot_mu_);
        const auto& sb = slot_states_[static_cast<size_t>(slot)];
        if (sb.has_checkpoint && sb.checkpoint.scope_id == scope.scope_id &&
            sb.checkpoint.seq_len == static_cast<int32_t>(hoisted_len)) {
          restore_cp = sb.checkpoint;
          have_ex_cp = true;
        }
      }
      if (!have_ex_cp) {
        restore_cp = engine_.save_seal_checkpoint(slot, scope.scope_id);
        std::lock_guard<std::mutex> lk(slot_mu_);
        auto& sb = slot_states_[static_cast<size_t>(slot)];
        sb.checkpoint = restore_cp;
        sb.has_checkpoint = true;
      }
      const size_t state_tail_len = shared_len - hoisted_len;
      if (!engine_.prefill_and_eval(
              slot, qseqs[0].token_ids.data() + hoisted_len, state_tail_len,
              nullptr, 0u, loop_passes, /*compute_logits=*/false, /*compute_choice=*/false,
              prefix_fwd, out_err, nullptr, transport_cancelled)) {
        const bool cancelled =
            (transport_cancelled && transport_cancelled()) ||
            (out_err.find("cancelled") != std::string::npos);
        (void)rollback_slot_safe(slot, scope.scope_id);
        out_status = cancelled ? 499 : 500;
        return false;
      }
      prefix_cp = engine_.save_seal_checkpoint(slot, scope.scope_id);
    } else {
      const auto prefix_seq = slice_prefix_sequence(qseqs[0], shared_len);
      if (!run_cached_prefill_auto_slot(scope, scope_ns, allow_shared_cache, prefix_seq, qitems,
                                        loop_passes, /*compute_logits=*/false,
                                        /*compute_choice=*/false, transport_cancelled,
                                        slot, lease, prefix_fwd, out_prefix_cached_tokens,
                                        out_status, out_err)) {
        return false;
      }
      bool have_saved_cp = false;
      if (allow_shared_cache) {
        std::lock_guard<std::mutex> lk(slot_mu_);
        const auto& sb = slot_states_[static_cast<size_t>(slot)];
        if (sb.has_checkpoint && sb.checkpoint.scope_id == scope.scope_id &&
            sb.checkpoint.seq_len == static_cast<int32_t>(shared_len)) {
          prefix_cp = sb.checkpoint;
          have_saved_cp = true;
        }
      }
      if (!have_saved_cp) {
        prefix_cp = engine_.save_seal_checkpoint(slot, scope.scope_id);
        if (allow_shared_cache) {
          std::lock_guard<std::mutex> lk(slot_mu_);
          auto& sb = slot_states_[static_cast<size_t>(slot)];
          sb.checkpoint = prefix_cp;
          sb.has_checkpoint = true;
        }
      }
      restore_cp = prefix_cp;
    }

    const bool use_choice_lm = engine_.has_choice_lm();
    std::vector<std::vector<kps::keel::gemma4::Gemma4MediaSpan>> all_suffix_spans(shifts.size());
    std::vector<kps::keel::gemma4::Gemma4TailItem> tail_items(shifts.size());
    for (size_t p = 0; p < shifts.size(); ++p) {
      for (size_t mi = 0; mi < qseqs[p].media_spans.size(); ++mi) {
        const auto& sp = qseqs[p].media_spans[mi];
        if (sp.soft_start >= shared_len) {
          kps::keel::gemma4::Gemma4MediaSpan ms;
          ms.start_pos = sp.soft_start - shared_len;
          ms.length = sp.soft_len;
          ms.embeddings = qitems[mi].embeddings.data();
          all_suffix_spans[p].push_back(ms);
        }
      }
      tail_items[p].token_ids = qseqs[p].token_ids.data() + shared_len;
      tail_items[p].n_tokens = qseqs[p].token_ids.size() - shared_len;
      tail_items[p].media_spans =
          all_suffix_spans[p].empty() ? nullptr : all_suffix_spans[p].data();
      tail_items[p].n_media_spans = all_suffix_spans[p].size();
    }

    std::vector<kps::keel::gemma4::Gemma4ForwardResult> fwds;
    if (!engine_.eval_shared_prefix_tails_batch(
            slot, tail_items.data(), tail_items.size(), loop_passes, !use_choice_lm,
            use_choice_lm, fwds, out_err, nullptr, transport_cancelled)) {
      const bool cancelled =
          (transport_cancelled && transport_cancelled()) ||
          (out_err.find("cancelled") != std::string::npos);
      if (!allow_shared_cache) {
        clear_ephemeral_slot(slot);
      } else {
        (void)rollback_slot_safe(slot, scope.scope_id);
      }
      out_status = cancelled ? 499 : 500;
      return false;
    }

    out_perms.reserve(shifts.size());
    for (size_t p = 0; p < shifts.size(); ++p) {
      ChoiceLmRawOut one;
      one.cached_tokens = (p == 0u) ? out_prefix_cached_tokens : static_cast<uint32_t>(shared_len);
      if (!extract_choice_lm_out(options.size(), use_choice_lm, fwds[p], one, out_status, out_err)) {
        if (!allow_shared_cache) {
          clear_ephemeral_slot(slot);
        } else {
          (void)rollback_slot_safe(slot, scope.scope_id);
        }
        return false;
      }
      out_perms.push_back(std::move(one));
    }

    // Restore slot cleanly to the parked checkpoint (hoisted examples prefix when present,
    // otherwise the shared prompt prefix) so the next request hits it immediately.
    if (!allow_shared_cache) {
      clear_ephemeral_slot(slot);
    } else if (hoisted_len > 0u) {
      std::string rerr;
      if (!engine_.rollback_slot(restore_cp, rerr)) {
        clear_ephemeral_slot(slot);
      } else {
        std::lock_guard<std::mutex> lk(slot_mu_);
        slot_states_[static_cast<size_t>(slot)].seq_len = engine_.slot_seq_len(slot);
      }
    }
    lease.reset();
    out_status = 200;
    return true;
  }

  struct ChoiceLmBatchItem {
    std::string state;
    std::string ask;
    std::vector<std::pair<std::string, std::string>> options;
    bool sandwich_ask{false};
    // System-1.5 short-thought (choice questions only, single non-permuted item).
    int32_t think_tokens{0};
    double think_margin{0.0};
    bool think_calc{false};
    int32_t think_chains{1};
    double think_temp{0.55};
  };

  // Evaluates N choice_lm items in a single /v1/decide or /v1/advise request by partitioning
  // by state, prefilling each group's exact common token prefix ONCE into a leased slot, and
  // evaluating all tails in one batched pass against the read-only prefix KV.
  [[nodiscard]] bool eval_choice_lm_batch(
      const kps::keel::gemma4::ScopeAuthContext& scope,
      std::string_view scope_ns,
      bool allow_shared_cache,
      const std::vector<ChoiceLmBatchItem>& items,
      const ParsedMediaRequest& media,
      int32_t loop_passes,
      const std::function<bool()>& transport_cancelled,
      std::vector<ChoiceLmRawOut>& out_results,
      int& out_status,
      std::string& out_err) {
    out_results.clear();
    if (items.empty()) {
      out_status = 200;
      return true;
    }
    for (const auto& it : items) {
      if (it.options.empty()) {
        out_status = 400;
        out_err = "choice_lm requires at least 1 option";
        return false;
      }
      if (it.options.size() > kps::keel::gemma4::kMaxChoiceOptions) {
        out_status = 400;
        out_err = "choice criteria count (" + std::to_string(it.options.size()) +
                  ") exceeds choice_lm limit of " +
                  std::to_string(kps::keel::gemma4::kMaxChoiceOptions) + " options";
        return false;
      }
      if (engine_.has_choice_lm() && it.options.size() > engine_.choice_e_letters_rows() &&
          !engine_.has_choice_span()) {
        out_status = 400;
        out_err = "choice criteria count (" + std::to_string(it.options.size()) +
                  ") exceeds bundle choice_lm limit (" +
                  std::to_string(engine_.choice_e_letters_rows()) +
                  ") without active choice_span fallback";
        return false;
      }
    }
    if (items.size() == 1u) {
      out_results.resize(1u);
      return eval_choice_lm_raw(scope, scope_ns, allow_shared_cache, items[0].state, items[0].ask,
                                items[0].options, media, loop_passes, transport_cancelled,
                                out_results[0], out_status, out_err, items[0].sandwich_ask);
    }

    auto tok_len = [this](std::string_view txt) -> std::optional<size_t> {
      std::vector<uint32_t> ids;
      std::string terr;
      try {
        if (!archive_.tokenize(txt, ids, /*add_bos=*/true, /*parse_special=*/true, terr)) {
          return std::nullopt;
        }
      } catch (const std::exception&) {
        return std::nullopt;
      }
      return ids.size();
    };

    std::vector<kps::keel::gemma4::MediaInsertionItem> qitems;
    if (!encode_media_items(media, transport_cancelled, qitems, out_status, out_err)) {
      return false;
    }

    std::vector<std::string> eff_states(items.size());
    std::vector<std::string> prompts(items.size());
    std::vector<kps::keel::gemma4::MultimodalSequence> qseqs(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      std::vector<std::pair<std::string, std::string>> safe_options;
      const auto* opts_ptr = &items[i].options;
      if (!tokenizer_supports_emdash_) {
        safe_options = items[i].options;
        for (auto& kv : safe_options) {
          size_t pos = 0;
          while ((pos = kv.second.find("\xe2\x80\x94", pos)) != std::string::npos) {
            kv.second.replace(pos, 3u, "-");
            pos += 1u;
          }
        }
        opts_ptr = &safe_options;
      }
      std::string tail_compare;
      resolve_compare_facts_placement(items[i].state, items[i].ask, *opts_ptr,
                                      eff_states[i], tail_compare);
      prompts[i] = build_lm_choice_prompt_text(
          prompt_style_, eff_states[i], items[i].ask, *opts_ptr,
          static_cast<size_t>(cfg_.max_ctx), !media.payloads.empty(), tok_len,
          items[i].sandwich_ask, nullptr, tail_compare);
      if (!tokenize_sequence_with_items(prompts[i], media, qitems, qseqs[i], out_status, out_err)) {
        return false;
      }
    }

    // Partition items by effective state (incl. `[COMPARE]`) so questions with custom facts
    // don't shrink the shared prefix of sibling questions that share the unmodified state.
    std::vector<std::vector<size_t>> groups;
    std::unordered_map<std::string, size_t> state_to_group;
    for (size_t i = 0; i < items.size(); ++i) {
      auto it = state_to_group.find(eff_states[i]);
      if (it == state_to_group.end()) {
        state_to_group.emplace(eff_states[i], groups.size());
        groups.push_back({i});
      } else {
        groups[it->second].push_back(i);
      }
    }

    out_results.resize(items.size());
    const bool use_choice_lm = engine_.has_choice_lm();

    auto whole_ask = [&](size_t idx) {
      return ChoiceAsk{items[idx].state, items[idx].ask,          &items[idx].options, &media,
                       items[idx].sandwich_ask, false, &out_results[idx]};
    };
    if (engine_.arch().bidirectional_full || engine_.has_choice_span() || engine_.has_xval_num()) {
      std::vector<ChoiceAsk> asks;
      for (size_t idx = 0u; idx < items.size(); ++idx) asks.push_back(whole_ask(idx));
      return eval_choice_asks(scope, scope_ns, allow_shared_cache, asks, loop_passes,
                              transport_cancelled, out_status, out_err);
    }

    for (const auto& grp : groups) {
      if (grp.size() == 1u) {
        const ChoiceAsk one = whole_ask(grp[0]);
        if (!eval_choice_asks(scope, scope_ns, allow_shared_cache, {&one, 1u}, loop_passes,
                              transport_cancelled, out_status, out_err)) {
          return false;
        }
        continue;
      }

      size_t min_seq_len = std::numeric_limits<size_t>::max();
      for (size_t idx : grp) min_seq_len = std::min(min_seq_len, qseqs[idx].token_ids.size());
      size_t shared_len = (min_seq_len > 1u) ? (min_seq_len - 1u) : 0u;
      const auto& ref_seq = qseqs[grp[0]];
      for (size_t g = 1u; g < grp.size() && shared_len > 0u; ++g) {
        const auto& s = qseqs[grp[g]];
        size_t lcp = 0u;
        while (lcp < shared_len && s.token_ids[lcp] == ref_seq.token_ids[lcp]) ++lcp;
        shared_len = lcp;
      }
      for (const auto& sp : ref_seq.media_spans) {
        if (sp.span_start >= shared_len) break;
        if (sp.span_start + sp.span_len > shared_len) {
          shared_len = sp.span_start;
          break;
        }
        bool all_match = true;
        for (size_t g = 1u; g < grp.size(); ++g) {
          bool matched = false;
          for (const auto& qs : qseqs[grp[g]].media_spans) {
            if (qs.span_start == sp.span_start && qs.span_len == sp.span_len &&
                qs.kind == sp.kind && qs.content_sha256 == sp.content_sha256 &&
                qs.preproc_params_sha256 == sp.preproc_params_sha256) {
              matched = true;
              break;
            }
          }
          if (!matched) {
            all_match = false;
            break;
          }
        }
        if (!all_match) {
          shared_len = sp.span_start;
          break;
        }
      }

      int32_t slot = -1;
      std::optional<SlotLease> lease;
      uint32_t prefix_cached_tokens = 0u;
      size_t hoisted_len = 0u;
      kps::keel::gemma4::Gemma4SlotCheckpoint restore_cp{};

      if (shared_len > 0u) {
        const size_t raw_hoisted_len =
            (allow_shared_cache && media.payloads.empty())
                ? find_hoisted_prefix_tokens(prompts[grp[0]], ref_seq)
                : 0u;
        hoisted_len = (raw_hoisted_len > 0u && raw_hoisted_len < shared_len) ? raw_hoisted_len : 0u;
        kps::keel::gemma4::Gemma4ForwardResult prefix_fwd;
        if (hoisted_len > 0u) {
          const auto examples_seq = slice_prefix_sequence(ref_seq, hoisted_len);
          if (!run_cached_prefill_auto_slot(scope, scope_ns, /*allow_shared_cache=*/true,
                                            examples_seq, qitems, loop_passes,
                                            /*compute_logits=*/false, /*compute_choice=*/false,
                                            transport_cancelled, slot, lease, prefix_fwd,
                                            prefix_cached_tokens, out_status, out_err)) {
            return false;
          }
          bool have_ex_cp = false;
          {
            std::lock_guard<std::mutex> lk(slot_mu_);
            const auto& sb = slot_states_[static_cast<size_t>(slot)];
            if (sb.has_checkpoint && sb.checkpoint.scope_id == scope.scope_id &&
                sb.checkpoint.seq_len == static_cast<int32_t>(hoisted_len)) {
              restore_cp = sb.checkpoint;
              have_ex_cp = true;
            }
          }
          if (!have_ex_cp) {
            restore_cp = engine_.save_seal_checkpoint(slot, scope.scope_id);
            std::lock_guard<std::mutex> lk(slot_mu_);
            auto& sb = slot_states_[static_cast<size_t>(slot)];
            sb.checkpoint = restore_cp;
            sb.has_checkpoint = true;
          }
          const size_t state_tail_len = shared_len - hoisted_len;
          if (!engine_.prefill_and_eval(
                  slot, ref_seq.token_ids.data() + hoisted_len, state_tail_len,
                  nullptr, 0u, loop_passes, /*compute_logits=*/false, /*compute_choice=*/false,
                  prefix_fwd, out_err, nullptr, transport_cancelled)) {
            const bool cancelled =
                (transport_cancelled && transport_cancelled()) ||
                (out_err.find("cancelled") != std::string::npos);
            (void)rollback_slot_safe(slot, scope.scope_id);
            out_status = cancelled ? 499 : 500;
            return false;
          }
        } else {
          const auto prefix_seq = slice_prefix_sequence(ref_seq, shared_len);
          if (!run_cached_prefill_auto_slot(scope, scope_ns, allow_shared_cache, prefix_seq, qitems,
                                            loop_passes, /*compute_logits=*/false,
                                            /*compute_choice=*/false, transport_cancelled, slot,
                                            lease, prefix_fwd, prefix_cached_tokens, out_status,
                                            out_err)) {
            return false;
          }
        }
      } else {
        // Acquire a free slot reset to seq_len=0 for zero-prefix batched evaluation.
        std::lock_guard<std::mutex> lk(slot_mu_);
        if (reclaiming_) {
          out_status = 503;
          out_err = "all slots busy";
          return false;
        }
        int32_t chosen = -1;
        uint64_t best_lru = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < slot_states_.size(); ++i) {
          const auto& cand = slot_states_[i];
          if (!cand.in_use && cand.last_used_seq < best_lru) {
            best_lru = cand.last_used_seq;
            chosen = cand.slot_id;
          }
        }
        if (chosen < 0) {
          out_status = 503;
          out_err = "all slots busy";
          return false;
        }
        auto& sb = slot_states_[static_cast<size_t>(chosen)];
        sb.in_use = true;
        sb.last_used_seq = ++slot_lru_clock_;
        slot = chosen;
      }
      if (!lease.has_value()) {
        lease.emplace(this, slot);
        clear_ephemeral_slot(slot);
      }

      std::vector<std::vector<kps::keel::gemma4::Gemma4MediaSpan>> all_suffix_spans(grp.size());
      std::vector<kps::keel::gemma4::Gemma4TailItem> tail_items(grp.size());
      for (size_t g = 0; g < grp.size(); ++g) {
        const auto& s = qseqs[grp[g]];
        for (size_t mi = 0; mi < s.media_spans.size(); ++mi) {
          const auto& sp = s.media_spans[mi];
          if (sp.soft_start >= shared_len) {
            kps::keel::gemma4::Gemma4MediaSpan ms;
            ms.start_pos = sp.soft_start - shared_len;
            ms.length = sp.soft_len;
            ms.embeddings = qitems[mi].embeddings.data();
            all_suffix_spans[g].push_back(ms);
          }
        }
        tail_items[g].token_ids = s.token_ids.data() + shared_len;
        tail_items[g].n_tokens = s.token_ids.size() - shared_len;
        tail_items[g].media_spans =
            all_suffix_spans[g].empty() ? nullptr : all_suffix_spans[g].data();
        tail_items[g].n_media_spans = all_suffix_spans[g].size();
      }

      std::vector<kps::keel::gemma4::Gemma4ForwardResult> fwds;
      if (!engine_.eval_shared_prefix_tails_batch(
              slot, tail_items.data(), tail_items.size(), loop_passes, !use_choice_lm,
              use_choice_lm, fwds, out_err, nullptr, transport_cancelled)) {
        const bool cancelled =
            (transport_cancelled && transport_cancelled()) ||
            (out_err.find("cancelled") != std::string::npos);
        if (!allow_shared_cache || shared_len == 0u) {
          clear_ephemeral_slot(slot);
        } else if (hoisted_len > 0u) {
          std::string rerr;
          if (!engine_.rollback_slot(restore_cp, rerr)) clear_ephemeral_slot(slot);
        }
        out_status = cancelled ? 499 : 500;
        return false;
      }

      for (size_t g = 0; g < grp.size(); ++g) {
        const size_t idx = grp[g];
        ChoiceLmRawOut one;
        one.cached_tokens =
            (g == 0u) ? prefix_cached_tokens : static_cast<uint32_t>(shared_len);
        if (!extract_choice_lm_out(items[idx].options.size(), use_choice_lm, fwds[g], one,
                                   out_status, out_err)) {
          if (!allow_shared_cache || shared_len == 0u) {
            clear_ephemeral_slot(slot);
          }
          return false;
        }
        out_results[idx] = std::move(one);
      }

      if (!allow_shared_cache || shared_len == 0u) {
        clear_ephemeral_slot(slot);
      } else if (hoisted_len > 0u) {
        std::string rerr;
        if (!engine_.rollback_slot(restore_cp, rerr)) {
          clear_ephemeral_slot(slot);
        } else {
          std::lock_guard<std::mutex> lk(slot_mu_);
          slot_states_[static_cast<size_t>(slot)].seq_len = engine_.slot_seq_len(slot);
        }
      }
      lease.reset();
    }

    out_status = 200;
    return true;
  }

  ChatPathResult handle_decide_or_advise(HttpRequest&& http_req, bool is_advise) {
    if (!initialized_) {
      return error_result(503, "NanoMmServer is not initialized", "service_unavailable");
    }
    const auto t0 = std::chrono::steady_clock::now();

    kps::keel::gemma4::JsonValue root;
    std::string jerr;
    if (!kps::keel::gemma4::parse_json(http_req.body_view(), root, jerr) || !root.as_object()) {
      return error_result(400, "request body must be a valid JSON object", "invalid_request_error");
    }

    // Authenticated scope check BEFORE cache lookup.
    kps::keel::gemma4::ScopeAuthContext scope;
    std::string scope_ns;
    bool allow_shared_cache = false;
    int auth_status = 200;
    std::string auth_err;
    if (!resolve_scope_auth(http_req, root, scope, scope_ns, allow_shared_cache, auth_status,
                            auth_err)) {
      return error_result(auth_status, auth_err, "scope_auth_failed");
    }

    // 7th substrate: loop_passes / upper_loop_depth.
    int32_t loop_passes = cfg_.default_loop_passes;
    int lp_status = 200;
    std::string lp_err;
    if (!parse_loop_passes(root, loop_passes, lp_status, lp_err)) {
      return error_result(lp_status, lp_err, "invalid_request_error");
    }
    // System-1.5 short-thought overrides (seeded from config, per-request override).
    // think_tokens == 0 keeps the fast T=1 path bit-for-bit untouched.
    ThinkParams req_think = default_think_params();
    {
      int tk_status = 200;
      std::string tk_err;
      if (!parse_think_params(root, req_think, tk_status, tk_err)) {
        return error_result(tk_status, tk_err, "invalid_request_error");
      }
    }
    Wave2ReadoutParams req_w2 = default_wave2_readout_params();
    {
      int w2_status = 200;
      std::string w2_err;
      if (!parse_wave2_readout_params(root, req_w2, w2_status, w2_err)) {
        return error_result(w2_status, w2_err, "invalid_request_error");
      }
    }

    // Optional per-request choice permutation & sandwich-ask overrides (validated fail-closed).
    int32_t req_choice_perms = cfg_.choice_perms;
    int cp_status = 200;
    std::string cp_err;
    if (!parse_choice_perms(root, req_choice_perms, cp_status, cp_err)) {
      return error_result(cp_status, cp_err, "invalid_request_error");
    }
    std::optional<bool> req_sandwich_ask;
    if (const auto* sv = root.get("sandwich_ask"); sv && !sv->is_null()) {
      const auto* b = sv->as_bool();
      if (!b) {
        return error_result(400, "sandwich_ask must be a boolean", "invalid_request_error");
      }
      req_sandwich_ask = *b;
    }
    bool req_audio_event_sidecar = cfg_.audio_event_sidecar;
    int ae_status = 200;
    std::string ae_err;
    if (!parse_audio_event_sidecar(root, req_audio_event_sidecar, ae_status, ae_err)) {
      return error_result(ae_status, ae_err, "invalid_request_error");
    }
    const AudioEventHook audio_event_hook = make_audio_event_hook(req_audio_event_sidecar);

    // Optional per-request substrate overrides (validated fail-closed).
    std::string req_route_path = cfg_.route_path;
    if (const auto* rpv = root.get("route_path"); rpv && !rpv->is_null()) {
      const auto* s = rpv->as_string();
      if (!s) {
        return error_result(400, "route_path must be 'profile' or 'direct'", "invalid_request_error");
      }
      const std::string low = ascii_lower(trim_ws(*s));
      if (low != "profile" && low != "direct") {
        return error_result(400, "route_path must be 'profile' or 'direct'", "invalid_request_error");
      }
      req_route_path = low;
    }
    std::optional<std::string> req_route_variant =
        cfg_.route_profile_variant.empty() ? std::nullopt
                                           : std::optional<std::string>(cfg_.route_profile_variant);
    if (const auto* rvv = root.get("route_profile_variant"); rvv && !rvv->is_null()) {
      const auto* s = rvv->as_string();
      if (!s) {
        return error_result(400, "route_profile_variant must be a string", "invalid_request_error");
      }
      req_route_variant = *s;
    }
    std::optional<std::string> req_route_subs = cfg_.route_substitutes;
    if (const auto* rsv = root.get("route_substitutes"); rsv && !rsv->is_null()) {
      const auto* s = rsv->as_string();
      if (!s) {
        return error_result(400, "route_substitutes must be a string", "invalid_request_error");
      }
      req_route_subs = *s;
    }
    std::optional<double> req_abstain_thr = cfg_.abstain_threshold;
    if (const auto* av = root.get("abstain_threshold"); av && !av->is_null()) {
      double thr = 0.0;
      std::string aerr;
      if (!parse_finite_json_f64(*av, "abstain_threshold", thr, aerr) || thr < 0.0 || thr > 1.0) {
        return error_result(400, "abstain_threshold must be in [0.0, 1.0]", "invalid_request_error");
      }
      req_abstain_thr = thr;
    }

    const auto state_opt = root.get_str("state");
    if (!state_opt || state_opt->empty()) {
      return error_result(400, "'state' must be a non-empty string", "invalid_request_error");
    }
    std::string state_raw(*state_opt);

    // Non-blocking capacity admission BEFORE expensive media ingest/encode (never spin/queue).
    std::optional<AdmissionLease> admission;
    if (!try_admit_request(admission)) {
      return busy_result();
    }

    // Media[] validation & decoding (image, audio, video+audio, multi-page PDF).
    ParsedMediaRequest parsed_media;
    int mstatus = 200;
    std::string merr;
    if (!parse_media_array_json(root.get("media"), parsed_media, mstatus, merr,
                                cfg_.max_body_bytes, &ingest_tools_, audio_ready_,
                                vision_ready_, 0u, 0u,
                                audio_event_hook ? &audio_event_hook : nullptr)) {
      return error_result(mstatus, merr, "invalid_request_error");
    }
    if (!parsed_media.extracted_text.empty()) {
      state_raw += "\n" + parsed_media.extracted_text;
    }

    // Validate top-level temps map.
    const auto* temps_v = root.get("temps");
    if (temps_v && !temps_v->is_null()) {
      const auto* tm = temps_v->as_object();
      if (!tm) {
        return error_result(400, "'temps' must be a JSON object", "invalid_request_error");
      }
      for (const auto& [k, v] : *tm) {
        if (!v.is_null()) {
          double d = 0.0;
          std::string derr;
          if (!parse_finite_json_f64(v, "temps." + k, d, derr) || d <= 0.0) {
            return error_result(400, "temps." + k + " must be finite > 0", "invalid_request_error");
          }
        }
      }
    }

    // Build ordered question list (supports AdviseRequest questions{} AND shorthand ask/options).
    struct QEntry {
      std::string id;
      kps::keel::gemma4::JsonValue spec;
    };
    std::vector<QEntry> questions;
    if (const auto* qv = root.get("questions"); qv && !qv->is_null()) {
      const auto* qobj = qv->as_object();
      if (!qobj) {
        return error_result(400, "'questions' must be a JSON object", "invalid_request_error");
      }
      for (const auto& [qid, qspec] : *qobj) {
        if (!qspec.as_object()) {
          return error_result(400, "question '" + qid + "' must be a JSON object",
                              "invalid_request_error");
        }
        questions.push_back({qid, qspec});
      }
      std::sort(questions.begin(), questions.end(),
                [](const QEntry& a, const QEntry& b) { return a.id < b.id; });
    } else if (root.get("options") || root.get("ask")) {
      kps::keel::gemma4::JsonValue::Object syn;
      syn["type"] = kps::keel::gemma4::JsonValue{std::string("choice"), {}};
      if (const auto a = root.get_str("ask")) {
        syn["ask"] = kps::keel::gemma4::JsonValue{std::string(*a), {}};
      }
      if (const auto* opts = root.get("options")) {
        syn["criteria"] = *opts;
      }
      questions.push_back({"q0", kps::keel::gemma4::JsonValue{std::move(syn), {}}});
    } else {
      return error_result(400, "'questions' must be provided", "invalid_request_error");
    }

    const bool want_why = root.get_bool("want_why").value_or(is_advise);

    // Prepare base multimodal sequence lock-free for token count & shared media embeddings.
    kps::keel::gemma4::MultimodalSequence base_seq;
    std::vector<kps::keel::gemma4::MediaInsertionItem> base_items;
    int prep_status = 200;
    std::string prep_err;
    if (!prepare_sequence(state_raw, parsed_media, http_req.transport_cancelled, base_seq, base_items, prep_status, prep_err)) {
      return prepare_error(prep_status, prep_err);
    }

    uint32_t total_media_tokens = 0u;
    for (const auto& sp : base_seq.media_spans) total_media_tokens += sp.span_len;

    std::string answers_json = "{";
    bool first_ans = true;
    uint32_t total_cached = 0u;

    auto validate_crit = [](const kps::keel::gemma4::JsonValue* crit, std::string& err) -> bool {
      if (!crit || crit->is_null() || crit->as_array() || crit->as_object()) return true;
      err = "criteria must be a list, dict, or null";
      return false;
    };

    enum class PrepKind : uint8_t {
      EmptyKind = 0,
      UnsupportedKind = 1,
      EmptyChoice = 2,
      ChoiceProfileRoute = 3,
      ChoiceDirectSingle = 4,
      ChoiceDirectPerms = 5,
      Urgency = 6,
      Score = 7,
      NoulOrNs = 8,
    };

    struct PreparedQuestion {
      size_t q_idx{0};
      PrepKind kind{PrepKind::EmptyKind};
      std::string qtype;
      std::string ask;
      std::optional<double> q_abstain;
      std::optional<double> t_call;
      size_t batch_start{0};
      size_t batch_count{0};

      // Choice / Route fields
      std::vector<std::string> keys;
      bool legacy_route{false};
      std::optional<std::string> task_kind;
      std::map<std::string, std::string> mapped;
      std::set<std::string> uniq_eids;
      std::map<std::string, RouteProfileSubstrate::SubSpec> subs;
      size_t eff_perms{1u};
      std::vector<size_t> shifts;
      std::vector<std::pair<std::string, std::string>> pairs_orig;
      FewShotContext fs_split;

      // Score / Urgency fields
      std::vector<std::string> levels;
      std::string premise;
      size_t n_rungs{5u};
      size_t n_score_pairs{0u};
      std::optional<double> rerank;
    };

    std::vector<PreparedQuestion> prep_qs;
    prep_qs.reserve(questions.size());
    std::vector<ChoiceLmBatchItem> batch_items;

    // Pass 1: Validate all questions fail-closed and collect all choice_lm items.
    for (size_t qi = 0; qi < questions.size(); ++qi) {
      const auto& qe = questions[qi];
      const auto& q = qe.spec;
      PreparedQuestion pq;
      pq.q_idx = qi;
      pq.qtype = std::string(q.get_str("type").value_or(q.get_str("kind").value_or("")));
      pq.ask = std::string(q.get_str("ask").value_or(q.get_str("instructions").value_or("")));

      if (pq.qtype.empty()) {
        pq.kind = PrepKind::EmptyKind;
        prep_qs.push_back(std::move(pq));
        continue;
      }

      const auto* crit = q.get("criteria");
      std::string cerr;
      if (!validate_crit(crit, cerr)) {
        return error_result(400, cerr, "invalid_request_error");
      }

      pq.q_abstain = req_abstain_thr;
      if (const auto* qav = q.get("abstain_threshold"); qav && !qav->is_null()) {
        double thr = 0.0;
        std::string aerr;
        if (!parse_finite_json_f64(*qav, "abstain_threshold", thr, aerr) || thr < 0.0 || thr > 1.0) {
          return error_result(400, "abstain_threshold must be in [0.0, 1.0]", "invalid_request_error");
        }
        pq.q_abstain = thr;
      }

      if (pq.qtype == "choice") {
        std::vector<std::string> glosses;
        if (crit && crit->as_object()) {
          const auto& cobj = *crit->as_object();
          if (!crit->ordered_keys().empty()) {
            pq.keys = crit->ordered_keys();
          } else {
            for (const auto& [k, _] : cobj) pq.keys.push_back(k);
            std::sort(pq.keys.begin(), pq.keys.end());
          }
          for (const auto& k : pq.keys) {
            const auto& v = cobj.at(k);
            if (const auto* s = v.as_string()) glosses.push_back(*s);
            else if (v.is_null()) glosses.push_back({});
            else glosses.push_back(json_value_to_str(v));
          }
        } else if (crit && crit->as_array()) {
          for (const auto& v : *crit->as_array()) {
            const std::string s = json_value_to_str(v);
            pq.keys.push_back(s);
            glosses.push_back(s);
          }
        }
        if (pq.keys.empty()) {
          pq.kind = PrepKind::EmptyChoice;
          prep_qs.push_back(std::move(pq));
          continue;
        }

        std::string terr;
        pq.t_call = resolve_caller_temp(temps_v, q, "choice", terr);
        if (!terr.empty()) return error_result(400, terr, "invalid_request_error");

        const bool is_route_ask = (qe.id == "route_model" || trim_ws(pq.ask) == kRouteAsk);
        bool matched_full_route = false;
        if (is_route_ask && req_route_path != "direct" && route_profile_.has_full_profile()) {
          pq.task_kind = RouteProfileSubstrate::parse_task_kind(state_raw);
          pq.mapped = route_profile_.resolve_route_options(pq.keys, pq.task_kind);
          for (const auto& [_, eid] : pq.mapped) pq.uniq_eids.insert(eid);
          if (!pq.mapped.empty() && pq.uniq_eids.size() >= 2u &&
              pq.uniq_eids.size() == pq.mapped.size()) {
            std::string serr;
            if (!route_profile_.effective_substitutes(req_route_subs, req_route_variant, pq.subs,
                                                      serr)) {
              return error_result(400, serr, "invalid_request_error");
            }
            const bool eff_sandwich = should_sandwich_ask(
                cfg_.sandwich_ask, req_sandwich_ask, state_raw, !parsed_media.payloads.empty());
            pq.kind = PrepKind::ChoiceProfileRoute;
            pq.batch_start = batch_items.size();
            pq.batch_count = 5u;
            for (size_t gi = 0; gi < 5u; ++gi) {
              const auto [attr_ask, attr_opts] = route_attr_prompt(gi);
              batch_items.push_back(
                  {state_raw, std::string(attr_ask), attr_opts, eff_sandwich});
            }
            matched_full_route = true;
          }
        }

        if (!matched_full_route) {
          std::string eff_state;
          std::string ferr;
          if (!apply_structured_facts(state_raw, q.get("facts"), eff_state, ferr)) {
            return error_result(400, ferr, "invalid_request_error");
          }
          pq.legacy_route =
              is_route_ask && req_route_path != "direct" && route_profile_.loaded() &&
              !route_profile_.has_full_profile();
          std::vector<std::pair<std::string, std::string>> pairs;
          pairs.reserve(pq.keys.size());
          for (size_t i = 0; i < pq.keys.size(); ++i) {
            const std::string label =
                pq.legacy_route ? route_profile_.resolve_option_legacy(pq.keys[i]) : pq.keys[i];
            pairs.emplace_back(label, glosses[i]);
          }
          std::string eff_ask = pq.ask;
          if (req_w2.fewshot_zs_fuse > 0.0 ||
              (req_w2.duel_top2_margin > 0.0 && pq.keys.size() >= 3u) ||
              (req_w2.rubric_verify_w > 0.0 && pq.keys.size() >= 2u)) {
            pq.fs_split = extract_fewshot_context(eff_state, eff_ask);
          }
          pq.eff_perms = resolve_effective_choice_perms(req_choice_perms, pq.keys.size());
          if ((req_w2.fewshot_debias_gamma > 0.0 && req_w2.fewshot_zs_fuse == 0.0) ||
              (req_w2.fewshot_zs_fuse > 0.0 && pq.fs_split.found) ||
              (req_w2.duel_top2_margin > 0.0 && pq.keys.size() >= 3u) ||
              (req_w2.rubric_verify_w > 0.0 && pq.keys.size() >= 2u)) {
            pq.pairs_orig = pairs;
          }
          if (pq.eff_perms <= 1u) {
            (void)hoist_fewshot_examples_to_prefix(eff_state, eff_ask,
                                                   cfg_.hoist_letters ? &pairs : nullptr);
            const bool eff_sandwich = should_sandwich_ask(
                cfg_.sandwich_ask, req_sandwich_ask, eff_state, !parsed_media.payloads.empty());
            pq.kind = PrepKind::ChoiceDirectSingle;
            pq.batch_start = batch_items.size();
            pq.batch_count = 1u;
            batch_items.push_back(
                {std::move(eff_state), std::move(eff_ask), std::move(pairs), eff_sandwich});
            if (pq.qtype == "choice") {
              batch_items.back().think_tokens = req_think.tokens;
              batch_items.back().think_margin = req_think.margin;
              batch_items.back().think_calc = req_think.calc;
              batch_items.back().think_chains = req_think.chains;
              batch_items.back().think_temp = req_think.temp;
            }
          } else {
            pq.kind = PrepKind::ChoiceDirectPerms;
            pq.shifts = build_cyclic_perm_shifts(pq.keys.size(), pq.eff_perms);
            pq.batch_start = batch_items.size();
            pq.batch_count = pq.shifts.size();
            for (size_t p = 0; p < pq.shifts.size(); ++p) {
              auto rot_pairs = rotate_options_cyclic(pairs, pq.shifts[p]);
              std::string perm_state = eff_state;
              std::string perm_ask = eff_ask;
              (void)hoist_fewshot_examples_to_prefix(perm_state, perm_ask,
                                                     cfg_.hoist_letters ? &rot_pairs : nullptr);
              const bool perm_sandwich = should_sandwich_ask(
                  cfg_.sandwich_ask, req_sandwich_ask, perm_state, !parsed_media.payloads.empty());
              batch_items.push_back(
                  {std::move(perm_state), std::move(perm_ask), std::move(rot_pairs), perm_sandwich});
            }
          }
        }
      } else if (pq.qtype == "score" || pq.qtype == "urgency") {
        const bool is_urg = is_urgency_question(pq.qtype, pq.ask, q, triggers_);
        if (crit && crit->as_array() && !crit->as_array()->empty()) {
          for (const auto& v : *crit->as_array()) pq.levels.push_back(json_value_to_str(v));
        } else if (crit && crit->as_object() && !crit->as_object()->empty()) {
          const auto& cobj = *crit->as_object();
          std::vector<std::string> ckeys = crit->ordered_keys();
          if (ckeys.empty()) {
            for (const auto& [k, _] : cobj) ckeys.push_back(k);
            std::sort(ckeys.begin(), ckeys.end());
          }
          for (const auto& k : ckeys) pq.levels.push_back(json_value_to_str(cobj.at(k)));
        } else {
          for (auto lv : kLevels5) pq.levels.emplace_back(lv);
        }

        if (is_urg) {
          std::string ferr;
          if (!apply_structured_facts(state_raw, q.get("facts"), pq.premise, ferr)) {
            return error_result(400, ferr, "invalid_request_error");
          }
          std::string terr;
          pq.t_call = resolve_caller_temp(temps_v, q, "urgency", terr);
          if (!terr.empty()) return error_result(400, terr, "invalid_request_error");

          const bool crit_non_empty =
              (crit && crit->as_array() && !crit->as_array()->empty()) ||
              (crit && crit->as_object() && !crit->as_object()->empty());
          pq.n_rungs = crit_non_empty ? pq.levels.size() : 5u;
          if (pq.n_rungs > 64u) {
            return error_result(400, "urgency criteria count (" + std::to_string(pq.n_rungs) +
                                         ") exceeds maximum of 64 rungs",
                                "invalid_request_error");
          }

          const std::string ask_eff =
              trim_ws(pq.ask).empty() ? std::string("How urgent is this?") : pq.ask;
          std::vector<std::pair<std::string, std::string>> urg_opts;
          urg_opts.reserve(5);
          for (size_t i = 0; i < 5u; ++i) {
            urg_opts.emplace_back(std::string(kUrgencyDefault[i]), std::string(kUrgencyDescs[i]));
          }
          const bool eff_sandwich = should_sandwich_ask(
              cfg_.sandwich_ask, req_sandwich_ask, pq.premise, !parsed_media.payloads.empty());
          pq.kind = PrepKind::Urgency;
          pq.batch_start = batch_items.size();
          pq.batch_count = 1u;
          batch_items.push_back({pq.premise, ask_eff, std::move(urg_opts), eff_sandwich});
        } else {
          std::string terr;
          pq.t_call = resolve_caller_temp(temps_v, q, "score", terr);
          if (!terr.empty()) return error_result(400, terr, "invalid_request_error");

          std::vector<std::pair<std::string, std::string>> pairs;
          if (crit && crit->as_object() && !crit->as_object()->empty()) {
            const auto& cobj = *crit->as_object();
            std::vector<std::string> ckeys = crit->ordered_keys();
            if (ckeys.empty()) {
              for (const auto& [k, _] : cobj) ckeys.push_back(k);
              std::sort(ckeys.begin(), ckeys.end());
            }
            for (const auto& k : ckeys) {
              const auto& v = cobj.at(k);
              std::string desc = v.is_null() ? k : json_value_to_str(v);
              pairs.emplace_back(k, std::move(desc));
            }
          } else {
            for (const auto& r : pq.levels) pairs.emplace_back(r, r);
          }
          const std::string ask_eff =
              trim_ws(pq.ask).empty() ? std::string("Choose the best matching rating.") : pq.ask;
          const bool eff_sandwich = should_sandwich_ask(
              cfg_.sandwich_ask, req_sandwich_ask, state_raw, !parsed_media.payloads.empty());
          pq.kind = PrepKind::Score;
          pq.n_score_pairs = pairs.size();
          if (const auto rr = q.get_f64("rerank"); rr && std::isfinite(*rr)) {
            pq.rerank = *rr;
          }
          pq.batch_start = batch_items.size();
          pq.batch_count = 1u;
          batch_items.push_back({state_raw, ask_eff, std::move(pairs), eff_sandwich});
        }
      } else if (pq.qtype == "noul" || pq.qtype == "ns") {
        std::string terr;
        pq.t_call = resolve_caller_temp(temps_v, q, pq.qtype, terr);
        if (!terr.empty()) return error_result(400, terr, "invalid_request_error");

        const std::string ask_eff =
            trim_ws(pq.ask).empty() ? std::string("(empty)") : trim_ws(pq.ask);
        const auto [yes_desc, no_desc] = noul_choice_lm_rubrics(crit);
        std::vector<std::pair<std::string, std::string>> opts = {
            {"yes", yes_desc.empty() ? "Yes" : ("Yes — " + yes_desc)},
            {"no", no_desc.empty() ? "No" : ("No — " + no_desc)},
        };
        const bool eff_sandwich = should_sandwich_ask(
            cfg_.sandwich_ask, req_sandwich_ask, state_raw, !parsed_media.payloads.empty());
        pq.kind = PrepKind::NoulOrNs;
        pq.batch_start = batch_items.size();
        pq.batch_count = 1u;
        batch_items.push_back({state_raw, ask_eff, std::move(opts), eff_sandwich});
      } else {
        pq.kind = PrepKind::UnsupportedKind;
      }

      prep_qs.push_back(std::move(pq));
    }

    // Pass 2: Evaluate all choice_lm items together using shared-prefix KV reuse & batched tails.
    std::vector<ChoiceLmRawOut> batch_outs;
    if (!batch_items.empty()) {
      int est = 200;
      std::string eerr;
      // System-1.5: a think-enabled choice item needs its own single-KV-slot
      // think decode, which the batched shared-prefix path cannot express. When
      // any item asks to think, evaluate every item individually (think items
      // with their budget, all others on the unchanged fast path). With no
      // think items this branch is skipped entirely.
      const bool any_think =
          std::any_of(batch_items.begin(), batch_items.end(),
                      [](const ChoiceLmBatchItem& it) { return it.think_tokens > 0; });
      if (any_think) {
        batch_outs.resize(batch_items.size());
        for (size_t bi = 0; bi < batch_items.size(); ++bi) {
          if (!eval_choice_lm_raw(scope, scope_ns, allow_shared_cache, batch_items[bi].state,
                                  batch_items[bi].ask, batch_items[bi].options, parsed_media,
                                  loop_passes, http_req.transport_cancelled, batch_outs[bi], est,
                                  eerr, batch_items[bi].sandwich_ask,
                                  batch_items[bi].think_tokens, batch_items[bi].think_margin,
                                  /*capture_l14_mean=*/false, batch_items[bi].think_calc,
                                  batch_items[bi].think_chains, batch_items[bi].think_temp)) {
            if (est == 503) return busy_result();
            return error_result(est, eerr, est == 499 ? "request_cancelled" : "engine_error");
          }
        }
      } else if (!eval_choice_lm_batch(scope, scope_ns, allow_shared_cache, batch_items, parsed_media,
                                       loop_passes, http_req.transport_cancelled, batch_outs, est,
                                       eerr)) {
        if (est == 503) return busy_result();
        return error_result(est, eerr, est == 499 ? "request_cancelled" : "engine_error");
      }
    }

    int32_t extra_thought_tokens = 0;

    // Pass 3: Render answers in exact question order with identical calibration & substrates.
    for (const auto& pq : prep_qs) {
      if (!first_ans) answers_json.push_back(',');
      first_ans = false;
      const auto& qe = questions[pq.q_idx];

      if (pq.kind == PrepKind::EmptyKind) {
        answers_json += json_quote(qe.id) +
                        ":{\"type\":\"unrouted\",\"confidence\":0.0,\"sure\":0.0,"
                        "\"why\":\"the ask declares no kind\"}";
      } else if (pq.kind == PrepKind::EmptyChoice) {
        answers_json += json_quote(qe.id) +
                        ":{\"type\":\"choice\",\"choice\":\"unknown\",\"p\":{},"
                        "\"probabilities\":{},\"confidence\":0.0,\"sure\":0.0}";
      } else if (pq.kind == PrepKind::ChoiceProfileRoute ||
                 pq.kind == PrepKind::ChoiceDirectSingle ||
                 pq.kind == PrepKind::ChoiceDirectPerms) {
        const bool profile_route = (pq.kind == PrepKind::ChoiceProfileRoute);
        const bool profile_attr = profile_route;
        double reported_t = 1.0;
        const char* t_by = pq.t_call ? "caller" : "seat";
        std::vector<double> probs;
        size_t best_i = 0;
        double perm_js_div = 0.0;
        double perm_agree_rate = 1.0;
        bool rev_avg_applied = false;
        bool fewshot_debias_applied = false;
        bool think_logpool_applied = false;
        bool rubric_verify_applied = false;
        bool duel_top2_applied = false;
        bool perms_s15_applied = false;
        int32_t perms_s15_chains_run = 0;
        std::string perms_s15_thought_text;
        TttSupportBranch ttt_branch;

        auto compute_s15_mixture_probs_from = [&](const ChoiceLmRawOut& s_out,
                                                  std::vector<double>& out_p_s15) {
          const size_t k = pq.keys.size();
          out_p_s15.assign(k, 0.0);
          double sum_w = 0.0;
          std::vector<double> ws;
          ws.reserve(s_out.thought_chains_out.size());
          for (const auto& ch : s_out.thought_chains_out) {
            const double w = std::exp(-2.0 * ch.commit_penalty);
            ws.push_back(w);
            sum_w += w;
          }
          const double inv_sum_w =
              (sum_w > 0.0) ? (1.0 / sum_w) : (1.0 / static_cast<double>(ws.size()));
          for (size_t ci = 0u; ci < s_out.thought_chains_out.size(); ++ci) {
            const auto& ch = s_out.thought_chains_out[ci];
            const double w_norm = ws[ci] * inv_sum_w;
            const double t_seat_c = choice_lm_seat_temp(ch.seat_tau, "choice");
            const double t_eff_c = std::max(pq.t_call.value_or(t_seat_c), 1e-3);
            std::vector<double> z_c(k, 0.0);
            for (size_t i = 0u; i < k; ++i) {
              double z = ch.raw_logits[i] / t_eff_c;
              if (pq.legacy_route) {
                if (const auto bonus = route_profile_.score_entry_legacy(
                        route_profile_.resolve_option_legacy(pq.keys[i]), s_out.last_hidden)) {
                  z += *bonus / t_eff_c;
                }
              }
              z_c[i] = z;
            }
            const auto p_c = softmax_f64(z_c);
            for (size_t i = 0u; i < k; ++i) {
              out_p_s15[i] += w_norm * p_c[i];
            }
          }
          double sp = 0.0;
          for (double v : out_p_s15) sp += v;
          if (sp > 0.0) {
            for (double& v : out_p_s15) v /= sp;
          }
        };
        auto compute_s15_centered_logits = [&](const ChoiceLmRawOut& s_out) {
          const bool mc =
              (s_out.thought_applied && s_out.think_chains_run > 1 &&
               s_out.thought_chains_out.size() >= 2u);
          if (mc) {
            std::vector<double> p_s15;
            compute_s15_mixture_probs_from(s_out, p_s15);
            std::vector<double> log_p_s15(pq.keys.size(), 0.0);
            for (size_t i = 0u; i < pq.keys.size(); ++i) {
              log_p_s15[i] = std::log(std::max(p_s15[i], 1e-12));
            }
            return center_f64(std::move(log_p_s15));
          }
          const double t_seat_s15 = choice_lm_seat_temp(s_out.seat_tau, "choice");
          const double t_eff_s15 = std::max(pq.t_call.value_or(t_seat_s15), 1e-3);
          std::vector<double> s15_logits;
          s15_logits.reserve(pq.keys.size());
          for (size_t i = 0u; i < pq.keys.size(); ++i) {
            double z = s_out.raw_logits[i] / t_eff_s15;
            if (pq.legacy_route) {
              if (const auto bonus = route_profile_.score_entry_legacy(
                      route_profile_.resolve_option_legacy(pq.keys[i]), s_out.last_hidden)) {
                z += *bonus / t_eff_s15;
              }
            }
            s15_logits.push_back(z);
          }
          return center_f64(log_softmax_f64(s15_logits));
        };

        if (pq.kind == PrepKind::ChoiceProfileRoute) {
          std::array<std::vector<double>, 5> gp;
          for (size_t gi = 0; gi < 5u; ++gi) {
            const auto& g_out = batch_outs[pq.batch_start + gi];
            total_cached += g_out.cached_tokens;
            const size_t lo = kAttrGroups[gi].lo;
            std::vector<double> scaled_g(g_out.raw_logits.size(), 0.0);
            for (size_t j = 0; j < g_out.raw_logits.size(); ++j) {
              const double bias = (route_attr_bias_.size() == 20u)
                                      ? static_cast<double>(route_attr_bias_[lo + j])
                                      : 0.0;
              scaled_g[j] = g_out.raw_logits[j] / g_out.seat_tau + bias;
            }
            gp[gi] = softmax_f64(scaled_g);
          }
          const auto pm = route_profile_.marginalize_model_probs(gp, &pq.uniq_eids, pq.task_kind,
                                                                 &pq.subs);
          std::vector<double> logits;
          logits.reserve(pq.keys.size());
          for (const auto& k : pq.keys) {
            double z = -30.0;
            if (auto mit = pq.mapped.find(k); mit != pq.mapped.end()) {
              double p_val = 0.0;
              if (auto pit = pm.find(mit->second); pit != pm.end()) p_val = pit->second;
              z = std::log(std::max(p_val, 1e-9));
            }
            logits.push_back(pq.t_call ? (z / *pq.t_call) : z);
          }
          if (!pq.subs.empty()) {
            const auto pr = softmax_f64(logits);
            const auto np = route_profile_.apply_pick_substitutes(pr, pq.keys, pq.mapped, pq.subs,
                                                                  pq.task_kind);
            if (np != pr) {
              logits.resize(np.size());
              for (size_t i = 0; i < np.size(); ++i) logits[i] = std::log(std::max(np[i], 1e-9));
            }
          }
          reported_t = pq.t_call.value_or(1.0);
          probs = softmax_f64(logits);
          for (size_t i = 1; i < probs.size(); ++i) {
            if (probs[i] > probs[best_i]) best_i = i;
          }
        } else if (pq.kind == PrepKind::ChoiceDirectSingle) {
          const auto& c_out = batch_outs[pq.batch_start];
          const auto& orig_item = batch_items[pq.batch_start];
          total_cached += c_out.cached_tokens;
          const bool has_multichain_s15 =
              (c_out.thought_applied && c_out.think_chains_run > 1 &&
               c_out.thought_chains_out.size() >= 2u);
          const bool do_think_logpool =
              (c_out.thought_applied && req_think.logpool_w > 0.0 &&
               c_out.fast_raw_logits.size() == pq.keys.size());
          const std::vector<double>& base_raw_logits =
              do_think_logpool ? c_out.fast_raw_logits : c_out.raw_logits;
          const double base_seat_tau =
              do_think_logpool ? c_out.fast_seat_tau : c_out.seat_tau;
          const std::vector<float>& base_last_hidden =
              do_think_logpool ? c_out.fast_last_hidden : c_out.last_hidden;
          const double t_seat = choice_lm_seat_temp(base_seat_tau, "choice");
          const double t_eff = std::max(pq.t_call.value_or(t_seat), 1e-3);
          reported_t = t_eff;
          std::vector<double> raw_comb = base_raw_logits;
          std::vector<double> logits;
          logits.reserve(pq.keys.size());
          if (has_multichain_s15 && !do_think_logpool) {
            compute_s15_mixture_probs_from(c_out, probs);
            for (size_t i = 0u; i < pq.keys.size(); ++i) {
              logits.push_back(std::log(std::max(probs[i], 1e-12)));
            }
          } else {
            for (size_t i = 0; i < pq.keys.size(); ++i) {
              double z = raw_comb[i] / t_eff;
              if (pq.legacy_route) {
                if (const auto bonus = route_profile_.score_entry_legacy(
                        route_profile_.resolve_option_legacy(pq.keys[i]), base_last_hidden)) {
                  z += *bonus / t_eff;
                }
              }
              logits.push_back(z);
            }
            probs = softmax_f64(logits);
          }

          // Selective T=1 option-reversal averaging when margin is narrow.
          if (pq.keys.size() >= 2u && req_w2.choice_rev_margin > 0.0 &&
              top1_top2_gap(probs) < req_w2.choice_rev_margin) {
            std::vector<std::pair<std::string, std::string>> rev_opts(
                orig_item.options.rbegin(), orig_item.options.rend());
            std::string rev_state = orig_item.state;
            std::string rev_ask = orig_item.ask;
            (void)hoist_fewshot_examples_to_prefix(rev_state, rev_ask,
                                                   cfg_.hoist_letters ? &rev_opts : nullptr);
            ChoiceLmRawOut rev_out;
            int rev_st = 200;
            std::string rev_err;
            if (!eval_choice_lm_raw(scope, scope_ns, allow_shared_cache, rev_state,
                                    rev_ask, rev_opts, parsed_media, loop_passes,
                                    http_req.transport_cancelled, rev_out, rev_st, rev_err,
                                    orig_item.sandwich_ask, /*think_tokens=*/0,
                                    /*think_margin=*/0.0)) {
              if (rev_st == 503) return busy_result();
              return error_result(rev_st, rev_err,
                                  rev_st == 499 ? "request_cancelled" : "engine_error");
            }
            total_cached += rev_out.cached_tokens;
            const size_t k = pq.keys.size();
            for (size_t i = 0u; i < k; ++i) {
              raw_comb[i] = 0.5 * (base_raw_logits[i] + rev_out.raw_logits[k - 1u - i]);
              double z = raw_comb[i] / t_eff;
              if (pq.legacy_route) {
                if (const auto bonus = route_profile_.score_entry_legacy(
                        route_profile_.resolve_option_legacy(pq.keys[i]), base_last_hidden)) {
                  z += *bonus / t_eff;
                }
              }
              logits[i] = z;
            }
            rev_avg_applied = true;
          }

          // Cached contextual calibration for few-shot prompts (bypassed when TTT-Support ZS-fuse is active).
          if (req_w2.fewshot_debias_gamma > 0.0 && req_w2.fewshot_zs_fuse == 0.0 &&
              (has_fewshot_markers(orig_item.state) || has_fewshot_markers(pq.ask))) {
            std::vector<double> z_prior;
            int pr_st = 200;
            std::string pr_err;
            const auto& prior_opts = pq.pairs_orig.empty() ? orig_item.options : pq.pairs_orig;
            if (!get_or_eval_fewshot_prior(scope, scope_ns, allow_shared_cache, pq.ask,
                                           prior_opts, loop_passes, orig_item.sandwich_ask,
                                           http_req.transport_cancelled, z_prior, pr_st, pr_err)) {
              if (pr_st == 503) return busy_result();
              return error_result(pr_st, pr_err,
                                  pr_st == 499 ? "request_cancelled" : "engine_error");
            }
            std::vector<double> z_prior_scaled(z_prior.size(), 0.0);
            for (size_t i = 0u; i < z_prior.size(); ++i) z_prior_scaled[i] = z_prior[i] / t_eff;
            const auto log_p_prior = log_softmax_f64(z_prior_scaled);
            for (size_t i = 0u; i < logits.size() && i < log_p_prior.size(); ++i) {
              logits[i] -= req_w2.fewshot_debias_gamma * log_p_prior[i];
            }
            fewshot_debias_applied = true;
          }

          // TTT-Support: ZS/FS de-dilution + convex support bias b* + Kernel Ridge Prototype.
          if (req_w2.fewshot_zs_fuse > 0.0 && pq.fs_split.found) {
            int ttt_st = 200;
            std::string ttt_err;
            const auto& ttt_opts = pq.pairs_orig.empty() ? orig_item.options : pq.pairs_orig;
            if (!eval_fewshot_ttt_branch(
                    scope, scope_ns, allow_shared_cache, pq.fs_split, ttt_opts, pq.keys,
                    parsed_media, loop_passes, orig_item.sandwich_ask, t_eff, req_w2,
                    http_req.transport_cancelled, ttt_branch, total_cached, ttt_st, ttt_err)) {
              if (ttt_st == 503) return busy_result();
              return error_result(ttt_st, ttt_err,
                                  ttt_st == 499 ? "request_cancelled" : "engine_error");
            }
            if (ttt_branch.applied && ttt_branch.z_branch.size() == logits.size()) {
              const auto z_fs = center_f64(log_softmax_f64(logits));
              const double eff_fuse = ttt_branch.eff_zs_fuse;
              for (size_t i = 0u; i < logits.size(); ++i) {
                logits[i] = (1.0 - eff_fuse) * z_fs[i] +
                            eff_fuse * ttt_branch.z_branch[i];
              }
            }
          }

          // Rung-3 T=1 / System-1.5 log-pool: combine centered log-probs of the T=1 (or TTT-Support)
          // readout z_t1 and the post-thought S1.5 readout z_s15 (single chain or Bayesian mixture).
          if (do_think_logpool) {
            const auto z_s15 = compute_s15_centered_logits(c_out);
            const auto z_t1 = center_f64(log_softmax_f64(logits));
            const double w = req_think.logpool_w;
            for (size_t i = 0u; i < logits.size(); ++i) {
              logits[i] = (1.0 - w) * z_t1[i] + w * z_s15[i];
            }
            think_logpool_applied = true;
          }

          if (rev_avg_applied || fewshot_debias_applied || ttt_branch.applied ||
              think_logpool_applied) {
            probs = softmax_f64(logits);
          }
          for (size_t i = 1; i < probs.size(); ++i) {
            if (probs[i] > probs[best_i]) best_i = i;
          }
        } else {
          const auto& orig_item = batch_items[pq.batch_start];
          total_cached += batch_outs[pq.batch_start].cached_tokens;
          const double t_seat = choice_lm_seat_temp(batch_outs[pq.batch_start].seat_tau, "choice");
          const double t_eff = std::max(pq.t_call.value_or(t_seat), 1e-3);
          reported_t = t_eff;
          std::vector<double> log_p_prior;
          if (req_w2.fewshot_debias_gamma > 0.0 && req_w2.fewshot_zs_fuse == 0.0 &&
              (has_fewshot_markers(orig_item.state) || has_fewshot_markers(pq.ask))) {
            std::vector<double> z_prior;
            int pr_st = 200;
            std::string pr_err;
            const auto& prior_opts = pq.pairs_orig.empty() ? orig_item.options : pq.pairs_orig;
            if (!get_or_eval_fewshot_prior(scope, scope_ns, allow_shared_cache, pq.ask,
                                           prior_opts, loop_passes, orig_item.sandwich_ask,
                                           http_req.transport_cancelled, z_prior, pr_st, pr_err)) {
              if (pr_st == 503) return busy_result();
              return error_result(pr_st, pr_err,
                                  pr_st == 499 ? "request_cancelled" : "engine_error");
            }
            std::vector<double> z_prior_scaled(z_prior.size(), 0.0);
            for (size_t i = 0u; i < z_prior.size(); ++i) z_prior_scaled[i] = z_prior[i] / t_eff;
            log_p_prior = log_softmax_f64(z_prior_scaled);
            fewshot_debias_applied = true;
          }
          if (req_w2.fewshot_zs_fuse > 0.0 && pq.fs_split.found) {
            int ttt_st = 200;
            std::string ttt_err;
            const auto& ttt_opts = pq.pairs_orig.empty() ? orig_item.options : pq.pairs_orig;
            if (!eval_fewshot_ttt_branch(
                    scope, scope_ns, allow_shared_cache, pq.fs_split, ttt_opts, pq.keys,
                    parsed_media, loop_passes, orig_item.sandwich_ask, t_eff, req_w2,
                    http_req.transport_cancelled, ttt_branch, total_cached, ttt_st, ttt_err)) {
              if (ttt_st == 503) return busy_result();
              return error_result(ttt_st, ttt_err,
                                  ttt_st == 499 ? "request_cancelled" : "engine_error");
            }
          }
          std::vector<std::vector<double>> unrot_probs;
          unrot_probs.reserve(pq.shifts.size());
          for (size_t p = 0; p < pq.shifts.size(); ++p) {
            const auto& p_out = batch_outs[pq.batch_start + p];
            std::vector<double> rot_logits(pq.keys.size(), 0.0);
            for (size_t j = 0; j < pq.keys.size(); ++j) {
              const size_t orig_idx = (j + pq.shifts[p]) % pq.keys.size();
              double z = p_out.raw_logits[j] / t_eff;
              if (pq.legacy_route) {
                if (const auto bonus = route_profile_.score_entry_legacy(
                        route_profile_.resolve_option_legacy(pq.keys[orig_idx]),
                        p_out.last_hidden)) {
                  z += *bonus / t_eff;
                }
              }
              if (fewshot_debias_applied && orig_idx < log_p_prior.size()) {
                z -= req_w2.fewshot_debias_gamma * log_p_prior[orig_idx];
              }
              rot_logits[j] = z;
            }
            if (ttt_branch.applied && ttt_branch.z_branch.size() == pq.keys.size()) {
              const auto z_fs_rot = center_f64(log_softmax_f64(rot_logits));
              const double eff_fuse = ttt_branch.eff_zs_fuse;
              for (size_t j = 0u; j < pq.keys.size(); ++j) {
                const size_t orig_idx = (j + pq.shifts[p]) % pq.keys.size();
                rot_logits[j] = (1.0 - eff_fuse) * z_fs_rot[j] +
                                eff_fuse * ttt_branch.z_branch[orig_idx];
              }
            }
            unrot_probs.push_back(unrotate_vector_cyclic(softmax_f64(rot_logits), pq.shifts[p]));
          }
          const auto agg = aggregate_perm_probs(unrot_probs);
          probs = agg.mean_probs;
          best_i = agg.best_idx;
          perm_js_div = agg.perm_js_div;
          perm_agree_rate = agg.perm_agree_rate;

          // ChoiceDirectPerms + Selective S1.5 Log-Pooling: when post-fusion 4-perm+TTT
          // margin is narrow (or think_margin == 0.0), run KV-forked S1.5 on the uncertain
          // item only and log-pool z_final = (1 - w) * z_4perm_ttt + w * z_s15.
          if (pq.qtype == "choice" && req_think.tokens > 0 &&
              (req_think.margin <= 0.0 || top1_top2_gap(probs) < req_think.margin)) {
            ChoiceLmRawOut s15_out;
            int s15_st = 200;
            std::string s15_err;
            if (!eval_choice_lm_raw(
                    scope, scope_ns, allow_shared_cache, orig_item.state, orig_item.ask,
                    orig_item.options, parsed_media, loop_passes, http_req.transport_cancelled,
                    s15_out, s15_st, s15_err, orig_item.sandwich_ask, req_think.tokens,
                    /*think_margin=*/0.0, /*capture_l14_mean=*/false, req_think.calc,
                    req_think.chains, req_think.temp)) {
              if (s15_st == 503) return busy_result();
              return error_result(s15_st, s15_err,
                                  s15_st == 499 ? "request_cancelled" : "engine_error");
            }
            total_cached += s15_out.cached_tokens;
            extra_thought_tokens += s15_out.thought_tokens_used;
            if (s15_out.thought_applied && s15_out.raw_logits.size() == pq.keys.size()) {
              const auto z_s15 = compute_s15_centered_logits(s15_out);
              std::vector<double> log_p_4perm(pq.keys.size(), 0.0);
              for (size_t i = 0u; i < pq.keys.size(); ++i) {
                log_p_4perm[i] = std::log(std::max(probs[i], 1e-12));
              }
              const auto z_4perm = center_f64(std::move(log_p_4perm));
              const double w = (req_think.logpool_w > 0.0) ? req_think.logpool_w : 0.40;
              std::vector<double> z_final(pq.keys.size(), 0.0);
              for (size_t i = 0u; i < pq.keys.size(); ++i) {
                z_final[i] = (1.0 - w) * z_4perm[i] + w * z_s15[i];
              }
              probs = softmax_f64(z_final);
              best_i = 0u;
              for (size_t i = 1u; i < probs.size(); ++i) {
                if (probs[i] > probs[best_i]) best_i = i;
              }
              think_logpool_applied = true;
              perms_s15_applied = true;
              perms_s15_chains_run = s15_out.think_chains_run;
              perms_s15_thought_text = std::move(s15_out.thought_text);
            }
          }
        }

        // State-Last Shared-Prefix K-Tail Binary Rubric Verifier:
        // evaluates all K candidate binary rubrics against the State-Last prefix in ONE batched
        // `eval_shared_prefix_tails_batch` call and blends `(1 - w) * z_joint + w * center(v)`.
        if ((pq.kind == PrepKind::ChoiceDirectSingle || pq.kind == PrepKind::ChoiceDirectPerms) &&
            pq.keys.size() >= 2u && req_w2.rubric_verify_w > 0.0 &&
            probs.size() == pq.keys.size() &&
            top1_top2_gap(probs) < req_w2.rubric_verify_margin) {
          const auto& orig_item = batch_items[pq.batch_start];
          const auto& orig_pairs = pq.pairs_orig.empty() ? orig_item.options : pq.pairs_orig;
          const std::string& ver_state =
              pq.fs_split.found ? pq.fs_split.target_state : orig_item.state;
          const std::string& ver_ask =
              pq.fs_split.found ? pq.fs_split.bare_ask : pq.ask;
          std::vector<double> v_centered;
          int v_st = 200;
          std::string v_err;
          if (!eval_rubric_verify_scores(scope, scope_ns, allow_shared_cache, ver_state, ver_ask,
                                         orig_pairs, parsed_media, loop_passes,
                                         http_req.transport_cancelled, v_centered, total_cached,
                                         v_st, v_err)) {
            if (v_st == 503) return busy_result();
            return error_result(v_st, v_err,
                                v_st == 499 ? "request_cancelled" : "engine_error");
          }
          if (v_centered.size() == pq.keys.size()) {
            std::vector<double> z_joint(pq.keys.size(), 0.0);
            for (size_t i = 0u; i < pq.keys.size(); ++i) {
              z_joint[i] = std::log(std::max(probs[i], 1e-12));
            }
            z_joint = center_f64(std::move(z_joint));
            const double w = req_w2.rubric_verify_w;
            std::vector<double> z_blend(pq.keys.size(), 0.0);
            for (size_t i = 0u; i < pq.keys.size(); ++i) {
              z_blend[i] = (1.0 - w) * z_joint[i] + w * v_centered[i];
            }
            probs = softmax_f64(z_blend);
            best_i = 0u;
            for (size_t i = 1u; i < probs.size(); ++i) {
              if (probs[i] > probs[best_i]) best_i = i;
            }
            rubric_verify_applied = true;
          }
        }

        // Narrow-margin symmetric AB + BA pruned top-2 counterfactual duel (K >= 3),
        // gated on top-2 probability mass >= 0.80 so 3-way splits never collapse.
        if ((pq.kind == PrepKind::ChoiceDirectSingle || pq.kind == PrepKind::ChoiceDirectPerms) &&
            pq.keys.size() >= 3u && req_w2.duel_top2_margin > 0.0 &&
            probs.size() == pq.keys.size()) {
          size_t c1 = 0u;
          for (size_t i = 1u; i < probs.size(); ++i) {
            if (probs[i] > probs[c1]) c1 = i;
          }
          size_t c2 = (c1 == 0u) ? 1u : 0u;
          for (size_t i = 0u; i < probs.size(); ++i) {
            if (i != c1 && probs[i] > probs[c2]) c2 = i;
          }
          const double top2_mass = probs[c1] + probs[c2];
          if (top2_mass >= 0.80 && (probs[c1] - probs[c2]) < req_w2.duel_top2_margin) {
            const auto& orig_item = batch_items[pq.batch_start];
            const auto& orig_pairs = pq.pairs_orig.empty() ? orig_item.options : pq.pairs_orig;
            const int32_t duel_think_tokens =
                (req_think.tokens > 0 && pq.qtype == "choice")
                    ? std::min(req_think.tokens, 40)
                    : 0;
            auto eval_duel_dir = [&](size_t first_idx, size_t second_idx,
                                     std::array<double, 2>& out_p, int& d_st,
                                     std::string& d_err) -> bool {
              std::string duel_state;
              std::string duel_ask;
              build_pruned_duel_inputs(pq.fs_split, orig_item.state, orig_item.ask, pq.keys,
                                       first_idx, second_idx, duel_state, duel_ask);
              const std::vector<std::pair<std::string, std::string>> duel_opts = {
                  orig_pairs[first_idx], orig_pairs[second_idx]};
              const bool duel_sandwich = should_sandwich_ask(
                  cfg_.sandwich_ask, req_sandwich_ask, duel_state, !parsed_media.payloads.empty());
              ChoiceLmRawOut d_out;
              if (!eval_choice_lm_raw(scope, scope_ns, allow_shared_cache, duel_state, duel_ask,
                                      duel_opts, parsed_media, loop_passes,
                                      http_req.transport_cancelled, d_out, d_st, d_err,
                                      duel_sandwich, duel_think_tokens, /*think_margin=*/0.0,
                                      /*capture_l14_mean=*/false, req_think.calc,
                                      /*think_chains=*/1, req_think.temp)) {
                return false;
              }
              total_cached += d_out.cached_tokens;
              extra_thought_tokens += d_out.thought_tokens_used;
              const auto score_pair = [&](const std::vector<double>& raw_l, double stau,
                                          const std::vector<float>& hid) {
                const double ts = choice_lm_seat_temp(stau, "choice");
                const double te = std::max(pq.t_call.value_or(ts), 1e-3);
                const size_t idxs[2] = {first_idx, second_idx};
                std::vector<double> z(2u, 0.0);
                for (size_t j = 0u; j < 2u; ++j) {
                  z[j] = raw_l[j] / te;
                  if (pq.legacy_route) {
                    if (const auto bonus = route_profile_.score_entry_legacy(
                            route_profile_.resolve_option_legacy(pq.keys[idxs[j]]), hid)) {
                      z[j] += *bonus / te;
                    }
                  }
                }
                return z;
              };
              std::vector<double> z_d =
                  score_pair(d_out.raw_logits, d_out.seat_tau, d_out.last_hidden);
              if (d_out.thought_applied && req_think.logpool_w > 0.0 &&
                  d_out.fast_raw_logits.size() == 2u) {
                const auto z_fast = center_f64(log_softmax_f64(score_pair(
                    d_out.fast_raw_logits, d_out.fast_seat_tau, d_out.fast_last_hidden)));
                const auto z_s15 = center_f64(log_softmax_f64(z_d));
                const double w = req_think.logpool_w;
                z_d[0] = (1.0 - w) * z_fast[0] + w * z_s15[0];
                z_d[1] = (1.0 - w) * z_fast[1] + w * z_s15[1];
              }
              const auto p2 = softmax_f64(z_d);
              out_p = {p2[0], p2[1]};
              return true;
            };

            std::array<double, 2> p_ab{0.5, 0.5};
            std::array<double, 2> p_ba{0.5, 0.5};
            int d_st = 200;
            std::string d_err;
            if (!eval_duel_dir(c1, c2, p_ab, d_st, d_err) ||
                !eval_duel_dir(c2, c1, p_ba, d_st, d_err)) {
              if (d_st == 503) return busy_result();
              return error_result(d_st, d_err,
                                  d_st == 499 ? "request_cancelled" : "engine_error");
            }
            const double lo_ab =
                std::log(std::max(p_ab[0], 1e-12)) - std::log(std::max(p_ab[1], 1e-12));
            const double lo_ba =
                std::log(std::max(p_ba[1], 1e-12)) - std::log(std::max(p_ba[0], 1e-12));
            double ttt_bias_12 = 0.0;
            if (ttt_branch.applied && c1 < ttt_branch.b_star.size() &&
                c2 < ttt_branch.b_star.size()) {
              const double eff_alpha =
                  ttt_branch.loocv_applied ? ttt_branch.loocv_alpha : req_w2.fewshot_ttt_alpha;
              ttt_bias_12 = eff_alpha * (ttt_branch.b_star[c1] - ttt_branch.b_star[c2]);
            }
            const double delta_12 = 0.5 * (lo_ab + lo_ba) + ttt_bias_12;
            const double lo_p1 =
                std::log(std::max(probs[c1], 1e-12)) - std::log(std::max(probs[c2], 1e-12));
            static constexpr double kDuelBlendWeight = 0.35;
            const double lo_blend =
                (1.0 - kDuelBlendWeight) * lo_p1 + kDuelBlendWeight * delta_12;
            const double s1 = (lo_blend >= 0.0)
                                  ? (1.0 / (1.0 + std::exp(-lo_blend)))
                                  : (std::exp(lo_blend) / (1.0 + std::exp(lo_blend)));
            probs[c1] = top2_mass * s1;
            probs[c2] = top2_mass * (1.0 - s1);
            best_i = 0u;
            for (size_t i = 1u; i < probs.size(); ++i) {
              if (probs[i] > probs[best_i]) best_i = i;
            }
            duel_top2_applied = true;
          }
        }

        const double best_p = std::max(probs[best_i], 0.0);
        const double sure = competing_log_odds(probs);

        std::string dist_json = "{";
        for (size_t i = 0; i < pq.keys.size(); ++i) {
          if (i > 0) dist_json.push_back(',');
          dist_json += json_quote(pq.keys[i]) + ":" + json_double(probs[i]);
        }
        dist_json.push_back('}');

        answers_json += json_quote(qe.id) + ":{\"type\":\"choice\",\"choice\":" +
                        json_quote(pq.keys[best_i]) + ",\"p\":" + dist_json +
                        ",\"probabilities\":" + dist_json +
                        ",\"confidence\":" + json_double(best_p) +
                        ",\"sure\":" + json_double(sure);
        if (pq.eff_perms > 1u) {
          answers_json += ",\"perm_js_div\":" + json_double(perm_js_div) +
                          ",\"perm_agree_rate\":" + json_double(perm_agree_rate) +
                          ",\"choice_perms\":" + std::to_string(pq.eff_perms);
        }
        if (rev_avg_applied) {
          answers_json += ",\"choice_rev_applied\":true";
        }
        if (fewshot_debias_applied) {
          answers_json += ",\"fewshot_debias_applied\":true";
        }
        if (ttt_branch.applied) {
          answers_json += ",\"fewshot_zs_fuse_applied\":true";
          if (ttt_branch.support_n >= 2u) {
            answers_json += ",\"fewshot_ttt_support_n\":" + std::to_string(ttt_branch.support_n);
          }
          if (ttt_branch.ridge_applied) {
            answers_json += ",\"fewshot_ttt_ridge_applied\":true";
          }
          if (ttt_branch.loocv_applied) {
            answers_json += ",\"fewshot_ttt_loocv_applied\":true"
                            ",\"fewshot_ttt_loocv_gated_on\":" +
                            std::string(ttt_branch.loocv_gated_on ? "true" : "false") +
                            ",\"fewshot_ttt_loocv_alpha\":" + json_double(ttt_branch.loocv_alpha) +
                            ",\"fewshot_ttt_loocv_gamma\":" + json_double(ttt_branch.loocv_gamma) +
                            ",\"fewshot_ttt_eff_zs_fuse\":" + json_double(ttt_branch.eff_zs_fuse);
          }
        }
        if (rubric_verify_applied) {
          answers_json += ",\"rubric_verify_applied\":true";
        }
        if (think_logpool_applied) {
          answers_json += ",\"think_logpool_applied\":true";
        }
        if (pq.kind == PrepKind::ChoiceDirectSingle &&
            pq.batch_start < batch_outs.size() &&
            batch_outs[pq.batch_start].thought_applied &&
            batch_outs[pq.batch_start].think_chains_run > 1) {
          answers_json += ",\"think_chains_run\":" +
                          std::to_string(batch_outs[pq.batch_start].think_chains_run);
        } else if (perms_s15_applied && perms_s15_chains_run > 1) {
          answers_json += ",\"think_chains_run\":" + std::to_string(perms_s15_chains_run);
        }
        if (duel_top2_applied) {
          answers_json += ",\"duel_top2_applied\":true";
        }
        if (profile_route) {
          answers_json += ",\"profile_route\":true,\"profile_attr\":" +
                          std::string(profile_attr ? "true" : "false");
        }
        if (pq.q_abstain) {
          answers_json +=
              ",\"abstain\":" + std::string(best_p < *pq.q_abstain ? "true" : "false");
        }
        answers_json += ",\"temperature\":" + json_double(round6(reported_t)) +
                        ",\"temperature_by\":" + json_quote(t_by);
        if (want_why) {
          char wbuf[128];
          std::snprintf(wbuf, sizeof(wbuf),
                        "confidence %.2f; closed head, %d pass(es)", best_p, loop_passes);
          answers_json += ",\"why\":" + json_quote(wbuf);
        }
        if (want_why && pq.kind == PrepKind::ChoiceDirectSingle &&
            pq.batch_start < batch_outs.size() &&
            batch_outs[pq.batch_start].thought_applied) {
          answers_json += ",\"thought\":" + json_quote(batch_outs[pq.batch_start].thought_text);
        } else if (want_why && perms_s15_applied) {
          answers_json += ",\"thought\":" + json_quote(perms_s15_thought_text);
        }
        answers_json.push_back('}');
      } else if (pq.kind == PrepKind::Urgency || pq.kind == PrepKind::Score) {
        std::vector<double> probs;
        double reported_t = 1.0;
        const char* t_by = pq.t_call ? "caller" : "seat";

        if (pq.kind == PrepKind::Urgency) {
          const auto& u_out = batch_outs[pq.batch_start];
          total_cached += u_out.cached_tokens;
          const double t_seat = choice_lm_seat_temp(u_out.seat_tau, "urgency");
          const double t_eff = std::max(pq.t_call.value_or(t_seat), 1e-3);
          reported_t = t_eff;

          const auto bias = urgency_substrate_logit_bias(pq.premise, pq.ask, triggers_);
          std::vector<double> logits(5u, 0.0);
          for (size_t i = 0; i < 5u; ++i) {
            logits[i] = u_out.raw_logits[i] / t_eff + bias[i];
          }
          probs = fold_to_ladder(softmax_f64(logits), pq.n_rungs);
        } else {
          const auto& s_out = batch_outs[pq.batch_start];
          total_cached += s_out.cached_tokens;
          const double t_seat = choice_lm_seat_temp(s_out.seat_tau, "score");
          const double t_eff = std::max(pq.t_call.value_or(t_seat), 1e-3);
          reported_t = t_eff;

          std::vector<double> logits(pq.n_score_pairs, 0.0);
          for (size_t i = 0; i < pq.n_score_pairs; ++i) logits[i] = s_out.raw_logits[i] / t_eff;
          if (score_trim_tilt_) {
            apply_score_trim_tilt(logits, *score_trim_tilt_);
          } else if (!pq.t_call && score_trim_weights_.size() == 4u && logits.size() >= 4u &&
                     pq.rerank) {
            for (size_t j = 0; j < 4u; ++j) {
              logits[j] += static_cast<double>(score_trim_weights_[j]) * (*pq.rerank);
            }
          }
          probs = softmax_f64(logits);
        }

        size_t best_bin = 0;
        double expected = 0.0;
        double sum_p = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
          if (probs[i] > probs[best_bin]) best_bin = i;
          expected += static_cast<double>(i) * probs[i];
          sum_p += probs[i];
        }
        const size_t n_head = probs.size();
        const size_t n_leg = std::max<size_t>(1, pq.levels.size());
        const double jev = expected * static_cast<double>(n_leg - 1) /
                           static_cast<double>(std::max<size_t>(1, n_head > 0 ? n_head - 1 : 0));
        const double best_p = probs.empty() ? 0.0 : std::max(probs[best_bin], 0.0);
        const double sure = competing_log_odds(probs);

        answers_json += json_quote(qe.id) + ":{\"type\":" + json_quote(pq.qtype) +
                        ",\"bin\":" + std::to_string(best_bin) +
                        ",\"score\":" + json_double(jev) + ",\"p\":[";
        for (size_t i = 0; i < probs.size(); ++i) {
          if (i > 0) answers_json.push_back(',');
          answers_json += json_double(probs[i]);
        }
        answers_json += "],\"probabilities\":{";
        for (size_t i = 0; i < probs.size(); ++i) {
          if (i > 0) answers_json.push_back(',');
          answers_json += json_quote(std::to_string(i)) + ":" + json_double(probs[i]);
        }
        answers_json += "},\"legend\":{";
        for (size_t i = 0; i < probs.size(); ++i) {
          if (i > 0) answers_json.push_back(',');
          const std::string lbl =
              (i < pq.levels.size()) ? pq.levels[i] : ("bin" + std::to_string(i));
          answers_json += json_quote(std::to_string(i)) + ":" + json_quote(lbl);
        }
        answers_json += "},\"sum_p\":" + json_double(round6(sum_p)) +
                        ",\"confidence\":" + json_double(best_p) +
                        ",\"sure\":" + json_double(sure) +
                        ",\"shape\":\"legacy\"";
        if (pq.q_abstain) {
          answers_json +=
              ",\"abstain\":" + std::string(best_p < *pq.q_abstain ? "true" : "false");
        }
        answers_json += ",\"temperature\":" + json_double(round6(reported_t)) +
                        ",\"temperature_by\":" + json_quote(t_by);
        if (want_why) {
          char wbuf[128];
          std::snprintf(wbuf, sizeof(wbuf),
                        "confidence %.2f; closed head, %d pass(es)", best_p, loop_passes);
          answers_json += ",\"why\":" + json_quote(wbuf);
        }
        answers_json.push_back('}');
      } else if (pq.kind == PrepKind::NoulOrNs) {
        const auto& n_out = batch_outs[pq.batch_start];
        total_cached += n_out.cached_tokens;
        const double t_seat = choice_lm_seat_temp(n_out.seat_tau, pq.qtype);
        const double t_eff = std::max(pq.t_call.value_or(t_seat), 1e-3);
        const char* t_by = pq.t_call ? "caller" : "seat";
        const auto probs = softmax_f64({n_out.raw_logits[0] / t_eff, n_out.raw_logits[1] / t_eff});
        const double pyes = probs[0];
        const double pno = probs[1];
        const double conf = std::max(pno, pyes);
        const double sure = competing_log_odds({pno, pyes});

        answers_json += json_quote(qe.id) + ":{\"type\":" + json_quote(pq.qtype) +
                        ",\"noul\":" + json_double(pyes) +
                        ",\"p\":[" + json_double(pno) + "," + json_double(pyes) + "]" +
                        ",\"confidence\":" + json_double(conf) +
                        ",\"sure\":" + json_double(sure) +
                        ",\"shape\":\"legacy\"";
        if (pq.q_abstain) {
          answers_json +=
              ",\"abstain\":" + std::string(conf < *pq.q_abstain ? "true" : "false");
        }
        answers_json += ",\"temperature\":" + json_double(round6(t_eff)) +
                        ",\"temperature_by\":" + json_quote(t_by);
        if (want_why) {
          char wbuf[128];
          std::snprintf(wbuf, sizeof(wbuf),
                        "confidence %.2f; closed head, %d pass(es)", conf, loop_passes);
          answers_json += ",\"why\":" + json_quote(wbuf);
        }
        answers_json.push_back('}');
      } else {
        answers_json += json_quote(qe.id) +
                        ":{\"type\":\"unrouted\",\"confidence\":0.0,\"sure\":0.0,"
                        "\"why\":" + json_quote("unsupported kind '" + pq.qtype + "'") + "}";
      }
    }
    answers_json.push_back('}');

    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    int32_t total_thought_tokens = extra_thought_tokens;
    for (const auto& bo : batch_outs) total_thought_tokens += bo.thought_tokens_used;
    std::string resp = "{\"answers\":" + answers_json +
                       ",\"usage\":{\"input_tokens\":" +
                       std::to_string(base_seq.token_ids.size()) +
                       ",\"media_tokens\":" + std::to_string(total_media_tokens) +
                       ",\"output_tokens\":0" +
                       ",\"cached_tokens\":" + std::to_string(total_cached) +
                       ",\"thought_tokens\":" + std::to_string(total_thought_tokens) +
                       ",\"loop_passes\":" + std::to_string(loop_passes) +
                       ",\"latency_ms\":" + json_double(ms) + "}";
    if (is_advise) {
      const auto jf = triggers_.extract_journal_facts(state_raw);
      if (jf.has_signals()) {
        resp += ",\"journal_facts\":" + jf.to_json();
      }
    }
    resp.push_back('}');

    ChatPathResult res;
    res.http_status = 200;
    res.body = std::move(resp);
    return res;
  }

  NanoMmServerConfig cfg_;
  int64_t created_epoch_{0};
  mutable std::mutex slot_mu_;
  std::condition_variable slot_cv_;
  uint64_t slot_lru_clock_{0};
  int32_t active_requests_{0};
  int32_t media_in_hand_{0};
  bool reclaiming_{false};
  bool initialized_{false};
  mutable std::atomic<uint64_t> ephemeral_scope_seq_{0};
  mutable std::atomic<uint64_t> device_peak_high_water_bytes_{0};
  std::atomic<uint64_t> live_media_scratch_bytes_{0};

  // Declare runtimes before engine_ so ~Gemma4Engine() releases device buffers
  // while vulkan_rt_ / cuda_rt_ / archive_ are still alive.
  kps::keel::gemma4::Gemma4ModelArchive archive_;
#if defined(ANNUL_HAS_GEMMA4_VULKAN) && ANNUL_HAS_GEMMA4_VULKAN
  kps::keel::gemma4_vulkan::Gemma4VulkanRuntime vulkan_rt_;
#endif
  kps::keel::catalyst_cuda::CudaRuntime cuda_rt_;
  kps::keel::catalyst_cuda::CudaModule cuda_mod_;
#if defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA
  kps::keel::gemma4_cuda::Gemma4CudaRuntime gemma4_cuda_rt_;
#endif
  kps::keel::gemma4::Gemma4Engine engine_;

  bool vision_ready_{false};
  bool audio_ready_{false};
  bool audio_event_ready_{false};
  bool tokenizer_supports_emdash_{true};
  kps::keel::ast::AstAudioTagger audio_event_tagger_;
  std::mutex audio_event_cache_mu_;
  std::list<std::pair<std::string, std::string>> audio_event_lru_list_;
  std::unordered_map<std::string, std::list<std::pair<std::string, std::string>>::iterator>
      audio_event_lru_map_;
  mutable std::mutex prior_cache_mu_;
  std::list<std::pair<std::string, std::vector<double>>> prior_lru_list_;
  std::unordered_map<std::string,
                     std::list<std::pair<std::string, std::vector<double>>>::iterator>
      prior_lru_map_;
  mutable std::mutex support_cache_mu_;
  std::list<std::pair<std::string, SupportCacheEntry>> support_lru_list_;
  std::unordered_map<std::string,
                     std::list<std::pair<std::string, SupportCacheEntry>>::iterator>
      support_lru_map_;
  std::atomic<uint64_t> support_cache_hits_{0u};
  std::atomic<uint64_t> support_cache_misses_{0u};
  kps::keel::gemma4::IngestToolRegistry ingest_tools_;

  std::string prompt_style_{"base"};
  DefaultTemps default_temps_;
  TriggerSubstrate triggers_;
  RouteProfileSubstrate route_profile_;
  std::optional<double> score_trim_tilt_;
  std::vector<float> score_trim_weights_;
  std::vector<float> route_attr_bias_;

  std::array<uint8_t, 32> model_weights_sha256_{};
  kps::keel::gemma4::MmPrefixCache prefix_cache_;
  kps::keel::gemma4::MediaEmbeddingLruCache media_lru_;
  std::vector<SlotBookkeeping> slot_states_;
};

}  // namespace kps::serve::nano_mm
