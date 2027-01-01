// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Shared Biweave Modality Bank CLI option parsing, validation, usage formatting,
// and Track-3 TTS sidecar bootstrap for House servers (Hearth / Nemochonk / Dory2).

#pragma once

#include "kps/keel/biweave_modality_bank.hpp"
#include "kps/keel/biweave_tts_sidecar.hpp"
#include "kps/keel/native_json_wire.hpp"
#include "kps/serve/http_edge.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <ostream>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace kps::serve {

struct BiweaveHouseCliOptions {
  std::string vision_trunk_path;
  std::string vision_proj_path;
  std::string audio_trunk_path;
  std::string audio_proj_path;
  std::string ast_model_dir;
  bool disable_ast_auto_discover{false};
  std::string tts_url;
  kps::keel::biweave_tts::BiweaveTtsBackend tts_backend{
      kps::keel::biweave_tts::BiweaveTtsBackend::Qwen3Tts12Hz};
  int32_t tts_timeout_ms{15000};
  int32_t vision_max_tokens{1024};

  [[nodiscard]] bool has_vision_paths() const noexcept {
    return !vision_trunk_path.empty() && !vision_proj_path.empty();
  }
  [[nodiscard]] bool has_audio_paths() const noexcept {
    return !audio_trunk_path.empty() && !audio_proj_path.empty();
  }
  [[nodiscard]] bool has_ast_path() const noexcept { return !ast_model_dir.empty(); }
  [[nodiscard]] bool has_tts_url() const noexcept { return !tts_url.empty(); }
};

inline void print_biweave_cli_usage(
    std::ostream& os,
    std::string_view target_label,
    bool include_vision_max_tokens = true) {
  os << "  --biweave-vision-trunk <path>  Biweave Qwen4 ViT safetensors trunk\n"
     << "  --biweave-vision-proj <path>   Biweave " << target_label
     << " vision_proj safetensors\n"
     << "  --biweave-audio-trunk <path>   Biweave Qwen3-ASR 12.5 Hz AuT safetensors trunk\n"
     << "  --biweave-audio-proj <path>    Biweave " << target_label
     << " audio_proj safetensors\n"
     << "  --ast-model <dir>              AstAudioTagger 527-class audio event specialist dir\n"
     << "  --biweave-tts-url <url>        Loopback-only Track-3 TTS sidecar URL (127.0.0.1 / localhost / [::1])\n"
     << "  --biweave-tts-backend <name>   Track-3 TTS backend profile: qwen3_tts_12hz | voxcpm2 (default: qwen3_tts_12hz)\n"
     << "  --biweave-tts-timeout-ms <N>   Track-3 TTS sidecar HTTP timeout in ms (default: 15000)\n";
  if (include_vision_max_tokens) {
    os << "  --vision-max-tokens <N>        Max merged vision tokens per image/frame (64..4096, default: 1024)\n";
  }
}

// Attempts to parse one Biweave CLI flag at argv[i].
// Returns true if the flag was recognized (advancing `i` past its value); `err` is set on error.
[[nodiscard]] inline bool try_parse_biweave_cli_arg(
    int argc,
    char** argv,
    int& i,
    BiweaveHouseCliOptions& opts,
    bool handle_vision_max_tokens,
    std::string& err) {
  const std::string_view arg(argv[i]);
  auto need_val = [&](std::string_view flag) -> std::string_view {
    if (i + 1 >= argc) {
      err = "missing value for " + std::string(flag);
      return {};
    }
    return std::string_view(argv[++i]);
  };
  auto parse_int = [](std::string_view s, int64_t& out) -> bool {
    if (s.empty()) return false;
    char* end = nullptr;
    std::string tmp(s);
    out = std::strtoll(tmp.c_str(), &end, 10);
    return end != nullptr && *end == '\0';
  };

  if (arg == "--biweave-vision-trunk") {
    opts.vision_trunk_path = std::string(need_val(arg));
    return true;
  }
  if (arg == "--biweave-vision-proj") {
    opts.vision_proj_path = std::string(need_val(arg));
    return true;
  }
  if (arg == "--biweave-audio-trunk") {
    opts.audio_trunk_path = std::string(need_val(arg));
    return true;
  }
  if (arg == "--biweave-audio-proj") {
    opts.audio_proj_path = std::string(need_val(arg));
    return true;
  }
  if (arg == "--ast-model") {
    opts.ast_model_dir = std::string(need_val(arg));
    opts.disable_ast_auto_discover = false;
    return true;
  }
  if (arg == "--no-ast-model") {
    opts.ast_model_dir.clear();
    opts.disable_ast_auto_discover = true;
    return true;
  }
  if (arg == "--biweave-tts-url") {
    opts.tts_url = std::string(need_val(arg));
    return true;
  }
  if (arg == "--biweave-tts-backend") {
    const auto v = need_val(arg);
    if (!err.empty()) return true;
    if (!kps::keel::biweave_tts::parse_biweave_tts_backend(v, opts.tts_backend)) {
      err = "invalid --biweave-tts-backend (expected qwen3_tts_12hz or voxcpm2): " + std::string(v);
    }
    return true;
  }
  if (arg == "--biweave-tts-timeout-ms") {
    const auto v = need_val(arg);
    if (!err.empty()) return true;
    int64_t n = 0;
    if (!parse_int(v, n) || n < 500 || n > 600000) {
      err = "invalid --biweave-tts-timeout-ms (expected 500..600000): " + std::string(v);
      return true;
    }
    opts.tts_timeout_ms = static_cast<int32_t>(n);
    return true;
  }
  if (handle_vision_max_tokens && arg == "--vision-max-tokens") {
    const auto v = need_val(arg);
    if (!err.empty()) return true;
    int64_t n = 0;
    if (!parse_int(v, n) || n < 64 || n > 4096) {
      err = "invalid --vision-max-tokens (expected 64..4096): " + std::string(v);
      return true;
    }
    opts.vision_max_tokens = static_cast<int32_t>(n);
    return true;
  }
  return false;
}

[[nodiscard]] inline std::string discover_sibling_ced_tiny(const std::string& audio_trunk_path) {
  if (audio_trunk_path.empty()) return {};
  std::error_code ec;
  const std::filesystem::path aud_dir = std::filesystem::path(audio_trunk_path).parent_path();
  const std::array<std::filesystem::path, 3> cands = {
      aud_dir / "ced-tiny",
      aud_dir.parent_path() / "ced-tiny",
      aud_dir.parent_path().parent_path() / "ced-tiny",
  };
  for (const auto& c : cands) {
    if (!c.empty() &&
        std::filesystem::is_regular_file(c / "config.json", ec) && !ec &&
        std::filesystem::is_regular_file(c / "model.safetensors", ec) && !ec) {
      return c.string();
    }
  }
  return {};
}

[[nodiscard]] inline bool validate_biweave_cli_options(
    const BiweaveHouseCliOptions& opts,
    std::string& err) {
  if (!opts.vision_trunk_path.empty() != !opts.vision_proj_path.empty()) {
    err = "--biweave-vision-trunk and --biweave-vision-proj must be provided together";
    return false;
  }
  if (!opts.audio_trunk_path.empty() != !opts.audio_proj_path.empty()) {
    err = "--biweave-audio-trunk and --biweave-audio-proj must be provided together";
    return false;
  }
  if (!opts.tts_url.empty()) {
    kps::keel::biweave_tts::ParsedLoopbackUrl parsed{};
    if (!kps::keel::biweave_tts::parse_and_validate_loopback_tts_url(opts.tts_url, parsed, err)) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] inline bool validate_biweave_cli_options(
    BiweaveHouseCliOptions& opts,
    std::string& err) {
  if (!validate_biweave_cli_options(static_cast<const BiweaveHouseCliOptions&>(opts), err)) {
    return false;
  }
  if (opts.has_audio_paths() && opts.ast_model_dir.empty() && !opts.disable_ast_auto_discover) {
    opts.ast_model_dir = discover_sibling_ced_tiny(opts.audio_trunk_path);
  }
  return true;
}

[[nodiscard]] inline bool configure_biweave_tts_client(
    const BiweaveHouseCliOptions& opts,
    kps::keel::biweave_tts::BiweaveTtsSidecarClient& client,
    std::string& err) {
  if (opts.tts_url.empty()) return true;
  return client.configure(
      opts.tts_url, opts.tts_backend, static_cast<uint32_t>(opts.tts_timeout_ms), err);
}

[[nodiscard]] inline kps::keel::biweave::BiweaveHealthStatus make_biweave_health_status(
    const kps::keel::biweave::BiweaveModalityBank& bank,
    bool tts_ready,
    kps::keel::biweave_tts::BiweaveTtsBackend tts_backend) {
  kps::keel::biweave::BiweaveHealthStatus st{};
  st.vision_ready = bank.has_vision_primary();
  st.audio_ready = bank.has_hearing_primary();
  st.ast_audio_tagger_ready = bank.has_ast_tagger();
  st.tts_ready = tts_ready;
  st.tts_backend = std::string(kps::keel::biweave_tts::biweave_tts_backend_name(tts_backend));
  st.vision_host_weights_bytes =
      bank.slot(kps::keel::biweave::ModalitySlotId::VisionPrimaryQwen4Vit).weights_bytes;
  st.audio_host_weights_bytes =
      bank.slot(kps::keel::biweave::ModalitySlotId::HearingPrimaryQwen3Aut).weights_bytes;
  st.vision_backend = bank.vision_primary_backend_name();
  st.audio_backend = bank.hearing_primary_backend_name();
  st.vision_gpu_active = bank.vision_gpu_active();
  st.audio_gpu_active = bank.hearing_gpu_active();
  st.ast_gpu_active = bank.ast_gpu_active();
  st.vision_graph_captures = bank.vision_graph_captures();
  st.vision_graph_hits = bank.vision_graph_hits();
  st.audio_graph_captures = bank.hearing_graph_captures();
  st.audio_graph_hits = bank.hearing_graph_hits();
  st.audio_event_model = bank.audio_event_model_name();
  return st;
}

namespace biweave_http_detail {

[[nodiscard]] inline std::string_view trim_ws(std::string_view s) noexcept {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
    s.remove_prefix(1u);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
    s.remove_suffix(1u);
  }
  return s;
}

[[nodiscard]] inline std::string ascii_lower(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    out.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
  }
  return out;
}

[[nodiscard]] inline bool has_ascii_ctl(std::string_view s) noexcept {
  for (unsigned char c : s) {
    if (c < 0x20u || c == 0x7Fu) return true;
  }
  return false;
}

[[nodiscard]] inline std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8u);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20u) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

[[nodiscard]] inline std::string encode_base64(std::span<const uint8_t> bytes) {
  static constexpr char kTab[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((bytes.size() + 2u) / 3u) * 4u);
  for (size_t i = 0u; i < bytes.size(); i += 3u) {
    const uint32_t b0 = bytes[i];
    const uint32_t b1 = (i + 1u < bytes.size()) ? bytes[i + 1u] : 0u;
    const uint32_t b2 = (i + 2u < bytes.size()) ? bytes[i + 2u] : 0u;
    const uint32_t triple = (b0 << 16u) | (b1 << 8u) | b2;
    out.push_back(kTab[(triple >> 18u) & 0x3Fu]);
    out.push_back(kTab[(triple >> 12u) & 0x3Fu]);
    out.push_back((i + 1u < bytes.size()) ? kTab[(triple >> 6u) & 0x3Fu] : '=');
    out.push_back((i + 2u < bytes.size()) ? kTab[triple & 0x3Fu] : '=');
  }
  return out;
}

}  // namespace biweave_http_detail

// Opt-in `/v1/chat/completions` Track-3 voice output request (`modalities: ["text", "audio"]`).
// Strictly NO-OP (`want_audio == false`) when `"modalities"` omits `"audio"`.
struct BiweaveChatAudioOutputSpec {
  bool want_audio = false;
  std::string voice;
  std::string format = "wav";  // "wav" or "pcm"
  double speed = 1.0;
};

[[nodiscard]] inline bool parse_biweave_chat_audio_output_from_body(
    std::string_view json_body,
    BiweaveChatAudioOutputSpec& out,
    std::string& err) {
  out = BiweaveChatAudioOutputSpec{};
  err.clear();
  try {
    const auto root = kps::keel::native_json_wire::object(biweave_http_detail::trim_ws(json_body));
    auto mit = root.find("modalities");
    if (mit == root.end() || biweave_http_detail::trim_ws(mit->second) == "null") {
      return true;
    }
    const auto mods = kps::keel::native_json_wire::array(biweave_http_detail::trim_ws(mit->second));
    if (mods.empty()) {
      err = "modalities array must not be empty";
      return false;
    }
    for (std::string_view item : mods) {
      const std::string m =
          biweave_http_detail::ascii_lower(kps::keel::native_json_wire::string(item));
      if (m == "audio") {
        out.want_audio = true;
      } else if (m != "text") {
        err = "unsupported modality '" + m + "' (supported: text, audio)";
        return false;
      }
    }
    if (!out.want_audio) return true;

    auto ait = root.find("audio");
    if (ait != root.end() && biweave_http_detail::trim_ws(ait->second) != "null") {
      const auto aobj = kps::keel::native_json_wire::object(biweave_http_detail::trim_ws(ait->second));
      if (auto vit = aobj.find("voice"); vit != aobj.end() &&
                                         biweave_http_detail::trim_ws(vit->second) != "null") {
        std::string voice = kps::keel::native_json_wire::string(vit->second);
        if (voice.empty() || voice.size() > 128u || biweave_http_detail::has_ascii_ctl(voice)) {
          err = "audio.voice must be a non-empty printable string (<= 128 bytes)";
          return false;
        }
        out.voice = std::move(voice);
      }
      if (auto fit = aobj.find("format"); fit != aobj.end() &&
                                          biweave_http_detail::trim_ws(fit->second) != "null") {
        std::string fmt =
            biweave_http_detail::ascii_lower(kps::keel::native_json_wire::string(fit->second));
        if (fmt != "wav" && fmt != "pcm") {
          err = "unsupported audio.format '" + fmt + "' (supported: wav, pcm)";
          return false;
        }
        out.format = std::move(fmt);
      }
      if (auto sit = aobj.find("speed"); sit != aobj.end() &&
                                         biweave_http_detail::trim_ws(sit->second) != "null") {
        const double sp = kps::keel::native_json_wire::number(sit->second, "audio.speed");
        if (!std::isfinite(sp) || sp < 0.5 || sp > 2.0) {
          err = "audio.speed must be in [0.5, 2.0]";
          return false;
        }
        out.speed = sp;
      }
    }
    return true;
  } catch (const std::exception& ex) {
    err = std::string("malformed modalities/audio fields: ") + ex.what();
    return false;
  }
}

// Shared `POST /v1/audio/speech` handler for Hearth, Nemochonk, and Muse servers.
[[nodiscard]] inline HttpRouteResponse handle_biweave_audio_speech_request(
    const kps::keel::biweave_tts::BiweaveTtsSidecarClient* tts_client,
    std::string_view json_body) {
  if (tts_client == nullptr || !tts_client->is_configured()) {
    return {503,
            "{\"error\":{\"message\":\"Biweave TTS sidecar is not configured (--biweave-tts-url)\"}}",
            "application/json"};
  }
  kps::keel::biweave_tts::BiweaveSpeechRequest sreq{};
  std::string serr;
  if (!kps::keel::biweave_tts::parse_and_validate_speech_request(json_body, sreq, serr)) {
    return {400,
            "{\"error\":{\"message\":\"" + biweave_http_detail::json_escape(serr) + "\"}}",
            "application/json"};
  }
  std::vector<uint8_t> audio_bytes;
  std::string ctype;
  if (!tts_client->synthesize(sreq, audio_bytes, ctype, serr)) {
    return {502,
            "{\"error\":{\"message\":\"" + biweave_http_detail::json_escape(serr) + "\"}}",
            "application/json"};
  }
  std::string body(reinterpret_cast<const char*>(audio_bytes.data()), audio_bytes.size());
  return {200, std::move(body), std::move(ctype)};
}

// Synthesizes assistant text through the loopback Track-3 TTS sidecar and formats the
// OpenAI `choices[0].message.audio` JSON fragment (prefixed with a leading comma).
// Guaranteed 0-byte no-op when `!spec.want_audio`; strips `<think>...</think>` and control tokens.
[[nodiscard]] inline bool synthesize_biweave_chat_audio_json_field(
    const kps::keel::biweave_tts::BiweaveTtsSidecarClient* tts_client,
    const BiweaveChatAudioOutputSpec& spec,
    std::string_view assistant_text,
    std::string_view audio_id,
    std::string& out_json_fragment,
    int& out_http_status,
    std::string& err) {
  out_json_fragment.clear();
  out_http_status = 200;
  if (!spec.want_audio) return true;

  if (tts_client == nullptr || !tts_client->is_configured()) {
    out_http_status = 503;
    err = "modalities includes \"audio\" but Biweave TTS sidecar is not configured (--biweave-tts-url)";
    return false;
  }

  const std::string spoken = kps::keel::biweave_tts::sanitize_tts_spoken_text(assistant_text);
  if (spoken.empty()) {
    out_json_fragment = ",\"audio\":null";
    return true;
  }

  kps::keel::biweave_tts::BiweaveSpeechRequest sreq{};
  sreq.model = std::string(tts_client->profile().canonical_name);
  sreq.input = spoken;
  sreq.sanitized_input = spoken;
  sreq.voice = spec.voice.empty() ? std::string(tts_client->profile().default_voice) : spec.voice;
  sreq.response_format = (spec.format == "pcm") ? "pcm" : "wav";
  sreq.speed = spec.speed;

  std::vector<uint8_t> audio_bytes;
  std::string ctype;
  if (!tts_client->synthesize(sreq, audio_bytes, ctype, err)) {
    out_http_status = 502;
    return false;
  }

  const std::string b64 = biweave_http_detail::encode_base64(audio_bytes);
  std::ostringstream oss;
  oss << ",\"audio\":{\"id\":\"" << biweave_http_detail::json_escape(audio_id)
      << "\",\"data\":\"" << b64
      << "\",\"transcript\":\"" << biweave_http_detail::json_escape(spoken)
      << "\",\"format\":\"" << biweave_http_detail::json_escape(sreq.response_format)
      << "\",\"sample_rate_hz\":" << tts_client->profile().sample_rate_hz << "}";
  out_json_fragment = oss.str();
  return true;
}

}  // namespace kps::serve
