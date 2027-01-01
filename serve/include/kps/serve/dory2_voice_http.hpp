// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave v0.2.0 Bidirectional Voice Loop HTTP Helpers for
// Dory2ForCausalLM (Tetractys v4: H=3072, 12.5 Hz AuT, Track-3 TTS Sidecar):
//   - RFC 2046 `multipart/form-data` boundary extraction & bounded zero-copy part parser.
//   - OpenAI-compatible `POST /v1/audio/transcriptions` request parser (`multipart/form-data`
//     WAV/audio upload OR `application/json` base64 / jailed `--media-root` file_path) +
//     frozen-Dory2 ASR prompt assembly (`<s>Audio: <audio_tokens>\nTranscript:`) +
//     `json` / `text` / `verbose_json` response formatting.
//   - OpenAI-compatible `POST /v1/chat/completions` audio output (`modalities: ["text", "audio"]`
//     + `audio: {"voice", "format", "speed"}`) wired directly to Track-3 `BiweaveTtsSidecarClient`
//     with `<think>...</think>` stripping, strict loopback SSRF guard, and zero text-only diff.

#pragma once

#include "kps/keel/biweave_media_ingest.hpp"
#include "kps/keel/biweave_tts_sidecar.hpp"
#include "kps/keel/native_json_wire.hpp"
#include "kps/serve/dory2_biweave_http.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <map>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kps::serve::dory2 {

// ---------------------------------------------------------------------------
// 1. Minimal String, Base64, JSON-Escape & HTTP Header Helpers
// ---------------------------------------------------------------------------

[[nodiscard]] inline std::string voice_ascii_lower(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());
  for (unsigned char c : sv) {
    out.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
  }
  return out;
}

[[nodiscard]] inline std::string voice_json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 16u);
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

[[nodiscard]] inline std::string encode_base64_bytes(std::span<const uint8_t> bytes) {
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

// Extracts the first matching HTTP header value from a raw HTTP/1.1 request head
// (scanning strictly up to the CRLFCRLF header terminator).
[[nodiscard]] inline std::string extract_http_header_value(
    std::string_view raw_http,
    std::string_view header_name_lower) {
  const size_t term = raw_http.find("\r\n\r\n");
  if (term == std::string_view::npos) return {};
  const std::string_view head = raw_http.substr(0, term);
  const size_t first_crlf = head.find("\r\n");
  if (first_crlf == std::string_view::npos) return {};

  size_t pos = first_crlf + 2u;
  while (pos < head.size()) {
    size_t eol = head.find("\r\n", pos);
    if (eol == std::string_view::npos) eol = head.size();
    const std::string_view line = head.substr(pos, eol - pos);
    const size_t colon = line.find(':');
    if (colon != std::string_view::npos && colon > 0u) {
      if (voice_ascii_lower(line.substr(0, colon)) == header_name_lower) {
        return std::string(detail::trim_ws(line.substr(colon + 1u)));
      }
    }
    if (eol >= head.size()) break;
    pos = eol + 2u;
  }
  return {};
}

// ---------------------------------------------------------------------------
// 2. Clean-Room RFC 2046 `multipart/form-data` Parser
// ---------------------------------------------------------------------------

struct MultipartFormPart {
  std::string name;
  std::string filename;
  std::string content_type;
  std::string_view data;
};

[[nodiscard]] inline bool extract_multipart_boundary(
    std::string_view content_type,
    std::string& out_boundary,
    std::string& err) {
  out_boundary.clear();
  const std::string low = voice_ascii_lower(content_type);
  const size_t semi = low.find(';');
  const std::string_view media = detail::trim_ws(
      (semi == std::string::npos) ? std::string_view(low) : std::string_view(low).substr(0, semi));
  if (media != "multipart/form-data") {
    err = "Content-Type is not multipart/form-data";
    return false;
  }
  if (semi == std::string::npos) {
    err = "multipart/form-data missing boundary parameter";
    return false;
  }

  size_t pos = semi + 1u;
  while (pos < content_type.size()) {
    size_t next_semi = content_type.find(';', pos);
    if (next_semi == std::string::npos) next_semi = content_type.size();
    const std::string_view param = detail::trim_ws(content_type.substr(pos, next_semi - pos));
    const size_t eq = param.find('=');
    if (eq != std::string_view::npos) {
      if (voice_ascii_lower(detail::trim_ws(param.substr(0, eq))) == "boundary") {
        std::string_view val = detail::trim_ws(param.substr(eq + 1u));
        if (val.size() >= 2u && val.front() == '"' && val.back() == '"') {
          val = val.substr(1u, val.size() - 2u);
        }
        if (val.empty() || val.size() > 70u) {
          err = "multipart/form-data boundary length must be in [1, 70]";
          return false;
        }
        for (unsigned char c : val) {
          if (c < 0x20u || c == 0x7Fu) {
            err = "multipart/form-data boundary contains invalid control character";
            return false;
          }
        }
        out_boundary.assign(val.begin(), val.end());
        return true;
      }
    }
    if (next_semi >= content_type.size()) break;
    pos = next_semi + 1u;
  }
  err = "multipart/form-data missing boundary parameter";
  return false;
}

namespace voice_detail {

[[nodiscard]] inline bool parse_content_disposition_params(
    std::string_view header_val,
    std::string& out_name,
    std::string& out_filename) {
  out_name.clear();
  out_filename.clear();
  size_t pos = 0u;
  while (pos < header_val.size()) {
    size_t semi = header_val.find(';', pos);
    if (semi == std::string_view::npos) semi = header_val.size();
    const std::string_view tok = detail::trim_ws(header_val.substr(pos, semi - pos));
    const size_t eq = tok.find('=');
    if (eq != std::string_view::npos) {
      const std::string k = voice_ascii_lower(detail::trim_ws(tok.substr(0, eq)));
      std::string_view v = detail::trim_ws(tok.substr(eq + 1u));
      if (v.size() >= 2u && v.front() == '"' && v.back() == '"') {
        v = v.substr(1u, v.size() - 2u);
      }
      if (k == "name") out_name.assign(v.begin(), v.end());
      else if (k == "filename") out_filename.assign(v.begin(), v.end());
    }
    if (semi >= header_val.size()) break;
    pos = semi + 1u;
  }
  return !out_name.empty();
}

[[nodiscard]] inline std::string infer_audio_format_hint(
    std::string_view filename,
    std::string_view mime_type) {
  const std::string fn = voice_ascii_lower(filename);
  const size_t dot = fn.rfind('.');
  if (dot != std::string::npos && dot + 1u < fn.size()) {
    const std::string ext = fn.substr(dot + 1u);
    if (ext == "wav" || ext == "wave") return "wav";
    if (ext == "pcm" || ext == "raw") return "pcm";
    if (ext == "flac") return "flac";
    if (ext == "ogg" || ext == "oga" || ext == "opus") return "ogg";
    if (ext == "mp3") return "mp3";
    if (ext == "m4a" || ext == "aac" || ext == "mp4") return "m4a";
    if (ext == "webm") return "webm";
  }
  const std::string m = voice_ascii_lower(mime_type);
  if (m.find("wav") != std::string::npos) return "wav";
  if (m.find("pcm") != std::string::npos || m.find("l16") != std::string::npos) return "pcm";
  if (m.find("flac") != std::string::npos) return "flac";
  if (m.find("ogg") != std::string::npos || m.find("opus") != std::string::npos) return "ogg";
  if (m.find("mpeg") != std::string::npos || m.find("mp3") != std::string::npos) return "mp3";
  if (m.find("mp4") != std::string::npos || m.find("m4a") != std::string::npos) return "m4a";
  if (m.find("webm") != std::string::npos) return "webm";
  return "auto";
}

[[nodiscard]] inline bool parse_strict_double(std::string_view sv, double& out) noexcept {
  const std::string_view t = detail::trim_ws(sv);
  if (t.empty()) return false;
  std::string tmp(t);
  char* end = nullptr;
  const double v = std::strtod(tmp.c_str(), &end);
  if (end == nullptr || *end != '\0' || !std::isfinite(v)) return false;
  out = v;
  return true;
}

[[nodiscard]] inline bool parse_strict_i32(std::string_view sv, int32_t& out) noexcept {
  const std::string_view t = detail::trim_ws(sv);
  if (t.empty()) return false;
  std::string tmp(t);
  char* end = nullptr;
  const long long v = std::strtoll(tmp.c_str(), &end, 10);
  if (end == nullptr || *end != '\0') return false;
  if (v < static_cast<long long>(std::numeric_limits<int32_t>::min()) ||
      v > static_cast<long long>(std::numeric_limits<int32_t>::max())) {
    return false;
  }
  out = static_cast<int32_t>(v);
  return true;
}

[[nodiscard]] inline bool is_valid_language_tag(std::string_view lang) noexcept {
  if (lang.empty() || lang.size() > 16u) return false;
  for (unsigned char c : lang) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '-' || c == '_';
    if (!ok) return false;
  }
  return true;
}

[[nodiscard]] inline bool has_ascii_ctl(std::string_view s) noexcept {
  for (unsigned char c : s) {
    if (c < 0x20u || c == 0x7Fu) return true;
  }
  return false;
}

}  // namespace voice_detail

[[nodiscard]] inline bool parse_multipart_form_data(
    std::string_view body,
    std::string_view boundary,
    std::vector<MultipartFormPart>& out_parts,
    std::string& err,
    size_t max_parts = 32u) {
  out_parts.clear();
  if (boundary.empty()) {
    err = "empty multipart boundary";
    return false;
  }

  const std::string dash_boundary = "--" + std::string(boundary);
  const std::string delim = "\r\n" + dash_boundary;

  size_t pos = 0u;
  if (body.size() >= dash_boundary.size() && body.substr(0, dash_boundary.size()) == dash_boundary) {
    pos = dash_boundary.size();
  } else {
    const size_t first = body.find(delim);
    if (first == std::string_view::npos) {
      err = "multipart/form-data missing opening boundary";
      return false;
    }
    pos = first + delim.size();
  }

  bool saw_closing = false;
  while (pos < body.size()) {
    if (pos + 2u <= body.size() && body[pos] == '-' && body[pos + 1u] == '-') {
      saw_closing = true;
      break;
    }
    if (pos + 2u > body.size() || body[pos] != '\r' || body[pos + 1u] != '\n') {
      err = "multipart/form-data malformed boundary line ending";
      return false;
    }
    pos += 2u;

    const size_t hdr_end = body.find("\r\n\r\n", pos);
    if (hdr_end == std::string_view::npos) {
      err = "multipart/form-data part missing header terminator";
      return false;
    }
    const std::string_view part_hdrs = body.substr(pos, hdr_end - pos);
    const size_t data_start = hdr_end + 4u;

    const size_t next_delim = body.find(delim, data_start);
    if (next_delim == std::string_view::npos) {
      err = "multipart/form-data missing closing boundary";
      return false;
    }
    const std::string_view part_data = body.substr(data_start, next_delim - data_start);

    if (out_parts.size() >= max_parts) {
      err = "multipart/form-data exceeds maximum part count";
      return false;
    }

    MultipartFormPart part{};
    part.data = part_data;
    bool got_disp = false;
    size_t hpos = 0u;
    while (hpos < part_hdrs.size()) {
      size_t heol = part_hdrs.find("\r\n", hpos);
      if (heol == std::string_view::npos) heol = part_hdrs.size();
      const std::string_view hline = part_hdrs.substr(hpos, heol - hpos);
      const size_t colon = hline.find(':');
      if (colon == std::string_view::npos || colon == 0u) {
        err = "multipart/form-data malformed part header";
        return false;
      }
      const std::string hname = voice_ascii_lower(detail::trim_ws(hline.substr(0, colon)));
      const std::string_view hval = detail::trim_ws(hline.substr(colon + 1u));
      if (hname == "content-disposition") {
        got_disp = voice_detail::parse_content_disposition_params(hval, part.name, part.filename);
      } else if (hname == "content-type") {
        part.content_type.assign(hval.begin(), hval.end());
      }
      if (heol >= part_hdrs.size()) break;
      hpos = heol + 2u;
    }
    if (!got_disp || part.name.empty()) {
      err = "multipart/form-data part missing Content-Disposition name";
      return false;
    }
    out_parts.push_back(std::move(part));
    pos = next_delim + delim.size();
  }

  if (!saw_closing) {
    err = "multipart/form-data missing closing boundary terminator";
    return false;
  }
  return !out_parts.empty();
}

// ---------------------------------------------------------------------------
// 3. OpenAI-Compatible `/v1/audio/transcriptions` Parser & Formatter
// ---------------------------------------------------------------------------

enum class TranscriptionResponseFormat : uint8_t {
  Json = 0,
  Text = 1,
  VerboseJson = 2,
};

[[nodiscard]] inline bool parse_transcription_response_format(
    std::string_view raw,
    TranscriptionResponseFormat& out) noexcept {
  const std::string low = voice_ascii_lower(detail::trim_ws(raw));
  if (low.empty() || low == "json") {
    out = TranscriptionResponseFormat::Json;
    return true;
  }
  if (low == "text") {
    out = TranscriptionResponseFormat::Text;
    return true;
  }
  if (low == "verbose_json") {
    out = TranscriptionResponseFormat::VerboseJson;
    return true;
  }
  return false;
}

struct Dory2TranscriptionRequest {
  Dory2MultimodalRequest multimodal;
  std::string model;
  std::string prompt;
  std::string language;
  TranscriptionResponseFormat response_format = TranscriptionResponseFormat::Json;
  double temperature = 0.0;
  int32_t max_tokens = 256;
  int32_t loops = 0;  // 0 => server default
  double duration_sec = 0.0;
};

// Assembles the exact frozen-Dory2 + `biweave_dory2_audio_proj_100h` ASR prompt framing:
//   Default (empty prompt & language): `<s>Audio: <audio_tokens>\nTranscript:`
//   With optional sanitized prompt/language context:
//     `<s>Audio: <audio_tokens>\nContext: <sanitized>\nTranscript:`
inline void build_dory2_transcription_prompt_segments(
    std::vector<kps::keel::biweave_vision::BiweaveAudioChunkRecord>&& chunks,
    std::string_view optional_prompt,
    std::string_view optional_language,
    Dory2MultimodalRequest& out_mm,
    double& out_duration_sec) {
  out_mm = Dory2MultimodalRequest{};
  out_duration_sec = 0.0;

  out_mm.segments.push_back(Dory2PromptSegment{
      Dory2PromptSegmentKind::TemplateText, "<s>Audio: ", 0, 0, 0});

  for (auto& ch : chunks) {
    if (ch.num_audio_tokens <= 0) continue;
    const int32_t n_aud = ch.num_audio_tokens;
    const double sr = (ch.sample_rate > 0u) ? static_cast<double>(ch.sample_rate) : 16000.0;
    out_duration_sec += static_cast<double>(ch.mono_f32.size()) / sr;
    const size_t idx = out_mm.audio_chunks.size();
    out_mm.audio_chunks.push_back(std::move(ch));
    out_mm.segments.push_back(Dory2PromptSegment{
        Dory2PromptSegmentKind::AudioTokens, {}, idx, 0, n_aud});
  }

  std::string ctx;
  const std::string safe_lang = kps::keel::biweave_vision::sanitize_biweave_untrusted_text(optional_language);
  const std::string safe_prompt = kps::keel::biweave_vision::sanitize_biweave_untrusted_text(optional_prompt);
  if (!safe_lang.empty()) {
    ctx += "language=" + safe_lang;
  }
  if (!safe_prompt.empty()) {
    if (!ctx.empty()) ctx += "; ";
    ctx += safe_prompt;
  }
  if (!ctx.empty()) {
    out_mm.segments.push_back(Dory2PromptSegment{
        Dory2PromptSegmentKind::TemplateText, "\nContext: ", 0, 0, 0});
    out_mm.segments.push_back(Dory2PromptSegment{
        Dory2PromptSegmentKind::UntrustedText, std::move(ctx), 0, 0, 0});
  }

  out_mm.segments.push_back(Dory2PromptSegment{
      Dory2PromptSegmentKind::TemplateText, "\nTranscript:", 0, 0, 0});
}

// Parses OpenAI-compatible `POST /v1/audio/transcriptions` from either:
//   - `multipart/form-data` (`file` raw audio bytes + optional `model`, `prompt`, `language`,
//     `response_format`, `temperature`, `max_tokens`, `loops`), OR
//   - `application/json` (base64 `file`/`audio`/`data`/`input_audio` or jailed `file_path`).
// Sets `out_http_status` to 400 / 413 / 503 on failure.
[[nodiscard]] inline bool parse_dory2_transcription_request(
    std::string_view content_type,
    std::string_view body,
    const Dory2MultimodalParseOptions& mm_opts,
    Dory2TranscriptionRequest& out,
    int& out_http_status,
    std::string& err,
    size_t max_audio_bytes = kps::keel::gemma4::IngestLimits::kHardMaxBytes) {
  out = Dory2TranscriptionRequest{};
  out_http_status = 400;
  err.clear();

  if (!mm_opts.allow_audio) {
    out_http_status = 503;
    err = "Biweave audio model is not loaded on this server (--biweave-audio-trunk / --biweave-audio-proj)";
    return false;
  }

  const auto policy = kps::keel::biweave_vision::BiweaveIngestPolicy::ForDory2();
  const auto tools = kps::keel::gemma4::IngestToolRegistry::discover();
  std::vector<kps::keel::biweave_vision::BiweaveAudioChunkRecord> chunks;
  kps::keel::gemma4::IngestStatus status;

  const std::string ct_low = voice_ascii_lower(content_type);
  const bool is_multipart = (ct_low.find("multipart/form-data") != std::string::npos);

  if (is_multipart) {
    std::string boundary;
    if (!extract_multipart_boundary(content_type, boundary, err)) {
      out_http_status = 400;
      return false;
    }
    std::vector<MultipartFormPart> parts;
    if (!parse_multipart_form_data(body, boundary, parts, err)) {
      out_http_status = 400;
      return false;
    }

    const MultipartFormPart* file_part = nullptr;
    std::string explicit_format;
    uint32_t raw_sr = kps::keel::gemma4::kAudioSampleRate;
    for (const auto& p : parts) {
      if (p.name == "file" || p.name == "audio") {
        file_part = &p;
      } else if (p.name == "model") {
        out.model.assign(detail::trim_ws(p.data));
      } else if (p.name == "prompt") {
        out.prompt.assign(p.data);
      } else if (p.name == "language") {
        out.language.assign(detail::trim_ws(p.data));
      } else if (p.name == "format") {
        explicit_format.assign(detail::trim_ws(p.data));
      } else if (p.name == "response_format") {
        if (!parse_transcription_response_format(p.data, out.response_format)) {
          err = "unsupported response_format (supported: json, text, verbose_json)";
          return false;
        }
      } else if (p.name == "temperature") {
        if (!voice_detail::parse_strict_double(p.data, out.temperature) ||
            out.temperature < 0.0 || out.temperature > 2.0) {
          err = "temperature must be a finite number in [0.0, 2.0]";
          return false;
        }
      } else if (p.name == "max_tokens") {
        if (!voice_detail::parse_strict_i32(p.data, out.max_tokens) ||
            out.max_tokens < 1 || out.max_tokens > 2048) {
          err = "max_tokens must be in [1, 2048]";
          return false;
        }
      } else if (p.name == "loops" || p.name == "recurrent_loops") {
        if (!voice_detail::parse_strict_i32(p.data, out.loops) ||
            out.loops < 1 || out.loops > 4) {
          err = "loops must be in [1, 4]";
          return false;
        }
      } else if (p.name == "sample_rate") {
        int32_t sr = 0;
        if (!voice_detail::parse_strict_i32(p.data, sr) || sr < 8000 || sr > 192000) {
          err = "sample_rate must be in [8000, 192000]";
          return false;
        }
        raw_sr = static_cast<uint32_t>(sr);
      }
    }

    if (file_part == nullptr || file_part->data.empty()) {
      err = "multipart/form-data missing non-empty 'file' audio part";
      return false;
    }
    if (file_part->data.size() > max_audio_bytes) {
      out_http_status = 413;
      err = "uploaded audio exceeds maximum allowed bytes (" + std::to_string(max_audio_bytes) + ")";
      return false;
    }
    if (!out.language.empty() && !voice_detail::is_valid_language_tag(out.language)) {
      err = "invalid language tag";
      return false;
    }
    if (out.prompt.size() > 4096u) {
      err = "prompt exceeds maximum 4096 bytes";
      return false;
    }

    const std::string fmt_hint = !explicit_format.empty()
        ? explicit_format
        : voice_detail::infer_audio_format_hint(file_part->filename, file_part->content_type);
    const std::span<const uint8_t> raw_bytes(
        reinterpret_cast<const uint8_t*>(file_part->data.data()), file_part->data.size());
    if (!kps::keel::biweave_vision::ingest_biweave_audio_bytes(
            raw_bytes, fmt_hint, policy, tools, chunks, status, raw_sr)) {
      out_http_status = (status.code == kps::keel::gemma4::IngestErrorCode::BoundsExceeded) ? 413 : 400;
      err = "failed to decode audio file: " + status.message;
      return false;
    }
  } else {
    // JSON fallback (`application/json` or base64 WAV JSON body).
    try {
      const auto obj = kps::keel::native_json_wire::object(detail::trim_ws(body));

      (void)detail::json_string_field(obj, "model", out.model);
      (void)detail::json_string_field(obj, "prompt", out.prompt);
      (void)detail::json_string_field(obj, "language", out.language);
      if (!out.language.empty() && !voice_detail::is_valid_language_tag(out.language)) {
        err = "invalid language tag";
        return false;
      }
      if (out.prompt.size() > 4096u) {
        err = "prompt exceeds maximum 4096 bytes";
        return false;
      }

      if (auto it = obj.find("response_format"); it != obj.end() && detail::trim_ws(it->second) != "null") {
        std::string rf;
        if (!detail::json_string_field(obj, "response_format", rf)) {
          err = "response_format must be a string (supported: json, text, verbose_json)";
          return false;
        }
        if (!parse_transcription_response_format(rf, out.response_format)) {
          err = "unsupported response_format (supported: json, text, verbose_json)";
          return false;
        }
      }
      if (auto it = obj.find("temperature"); it != obj.end() && detail::trim_ws(it->second) != "null") {
        out.temperature = kps::keel::native_json_wire::number(it->second, "temperature");
        if (!std::isfinite(out.temperature) || out.temperature < 0.0 || out.temperature > 2.0) {
          err = "temperature must be in [0.0, 2.0]";
          return false;
        }
      }
      if (auto it = obj.find("max_tokens"); it != obj.end() && detail::trim_ws(it->second) != "null") {
        const double mv = kps::keel::native_json_wire::number(it->second, "max_tokens");
        if (!std::isfinite(mv) || mv < 1.0 || mv > 2048.0) {
          err = "max_tokens must be in [1, 2048]";
          return false;
        }
        out.max_tokens = static_cast<int32_t>(std::llround(mv));
      }
      if (auto it = obj.find("loops"); it != obj.end() && detail::trim_ws(it->second) != "null") {
        const double lv = kps::keel::native_json_wire::number(it->second, "loops");
        if (!std::isfinite(lv) || lv < 1.0 || lv > 4.0) {
          err = "loops must be in [1, 4]";
          return false;
        }
        out.loops = static_cast<int32_t>(std::llround(lv));
      }

      // Extract audio payload from `input_audio` object OR top-level `file` / `audio` / `data` / `file_path`.
      std::map<std::string, std::string_view> inner = obj;
      for (const char* nk : {"input_audio", "audio", "file"}) {
        auto it = obj.find(nk);
        if (it == obj.end()) continue;
        const std::string_view v = detail::trim_ws(it->second);
        if (!v.empty() && v.front() == '{') {
          inner = kps::keel::native_json_wire::object(v);
          break;
        }
      }

      std::string file_path;
      (void)detail::json_string_field(inner, "file_path", file_path);
      std::string data_or_url;
      if (!detail::json_string_field(inner, "data", data_or_url)) {
        if (!detail::json_string_field(inner, "file", data_or_url)) {
          if (!detail::json_string_field(inner, "audio", data_or_url)) {
            if (!detail::json_string_field(inner, "base64", data_or_url)) {
              (void)detail::json_string_field(inner, "url", data_or_url);
            }
          }
        }
      }
      if (file_path.empty() && data_or_url.rfind("file://", 0) == 0) {
        file_path = data_or_url.substr(7);
        data_or_url.clear();
      }

      if (!file_path.empty()) {
        if (mm_opts.allowed_media_root.empty()) {
          err = "local media file ingest requires --media-root";
          return false;
        }
        if (!kps::keel::biweave_vision::ingest_biweave_audio_file(
                file_path, policy, tools, chunks, status,
                std::filesystem::path(mm_opts.allowed_media_root))) {
          out_http_status = (status.code == kps::keel::gemma4::IngestErrorCode::BoundsExceeded) ? 413 : 400;
          err = "failed to ingest audio file: " + status.message;
          return false;
        }
      } else {
        if (data_or_url.empty()) {
          err = "transcription request missing audio data (send multipart/form-data 'file' or JSON base64 'file'/'data')";
          return false;
        }
        const std::string low_url = voice_ascii_lower(data_or_url);
        if (low_url.rfind("http://", 0) == 0 || low_url.rfind("https://", 0) == 0) {
          err = "transcriptions endpoint does not allow remote HTTP/HTTPS URLs; upload WAV/audio bytes or base64 data";
          return false;
        }
        std::vector<uint8_t> raw_bytes;
        std::string mime;
        if (!kps::keel::gemma4::decode_ingest_data_uri_or_base64(
                data_or_url, mime, raw_bytes, status, max_audio_bytes)) {
          out_http_status = (status.code == kps::keel::gemma4::IngestErrorCode::BoundsExceeded) ? 413 : 400;
          err = "invalid base64 audio payload: " + status.message;
          return false;
        }
        if (raw_bytes.size() > max_audio_bytes) {
          out_http_status = 413;
          err = "decoded audio exceeds maximum allowed bytes (" + std::to_string(max_audio_bytes) + ")";
          return false;
        }
        std::string fmt;
        if (!detail::json_string_field(inner, "format", fmt) || fmt.empty()) {
          fmt = mime.empty() ? std::string("auto") : mime;
        }
        uint32_t raw_sr = kps::keel::gemma4::kAudioSampleRate;
        if (auto sr_it = inner.find("sample_rate"); sr_it != inner.end() && detail::trim_ws(sr_it->second) != "null") {
          const double srv = kps::keel::native_json_wire::number(sr_it->second, "sample_rate");
          if (!std::isfinite(srv) || srv < 8000.0 || srv > 192000.0) {
            err = "sample_rate must be in [8000, 192000]";
            return false;
          }
          raw_sr = static_cast<uint32_t>(std::llround(srv));
        }
        if (!kps::keel::biweave_vision::ingest_biweave_audio_bytes(
                raw_bytes, fmt, policy, tools, chunks, status, raw_sr)) {
          out_http_status = (status.code == kps::keel::gemma4::IngestErrorCode::BoundsExceeded) ? 413 : 400;
          err = "failed to decode audio payload: " + status.message;
          return false;
        }
      }
    } catch (const std::exception& ex) {
      out_http_status = 400;
      err = std::string("malformed /v1/audio/transcriptions request: ") + ex.what();
      return false;
    }
  }

  if (chunks.empty()) {
    out_http_status = 400;
    err = "audio ingest produced 0 valid audio chunks";
    return false;
  }

  build_dory2_transcription_prompt_segments(
      std::move(chunks), out.prompt, out.language, out.multimodal, out.duration_sec);
  if (!out.multimodal.has_audio()) {
    out_http_status = 400;
    err = "audio ingest produced 0 audio tokens";
    return false;
  }
  out_http_status = 200;
  return true;
}

// Strips internal `<think>...</think>` blocks and control delimiters and trims whitespace.
[[nodiscard]] inline std::string clean_transcription_output(std::string_view raw_text) {
  std::string cleaned = kps::keel::biweave_tts::sanitize_tts_spoken_text(raw_text);
  const size_t nl = cleaned.find('\n');
  if (nl != std::string::npos) {
    cleaned.resize(nl);
  }
  const std::string_view tv = detail::trim_ws(cleaned);
  return std::string(tv.begin(), tv.end());
}

inline void format_transcription_response(
    const std::string& transcript,
    TranscriptionResponseFormat fmt,
    double duration_sec,
    std::string_view language,
    std::string& out_body,
    std::string& out_content_type) {
  if (fmt == TranscriptionResponseFormat::Text) {
    out_body = transcript;
    out_content_type = "text/plain; charset=utf-8";
    return;
  }
  if (fmt == TranscriptionResponseFormat::VerboseJson) {
    char dur_buf[48];
    std::snprintf(dur_buf, sizeof(dur_buf), "%.3f", std::isfinite(duration_sec) ? duration_sec : 0.0);
    const std::string_view lang = language.empty() ? std::string_view("en") : language;
    out_body = "{\"task\":\"transcribe\",\"language\":\"" + voice_json_escape(lang) +
               "\",\"duration\":" + dur_buf +
               ",\"text\":\"" + voice_json_escape(transcript) + "\"}";
    out_content_type = "application/json";
    return;
  }
  out_body = "{\"text\":\"" + voice_json_escape(transcript) + "\"}";
  out_content_type = "application/json";
}

// ---------------------------------------------------------------------------
// 4. Full-Duplex `/v1/chat/completions` Audio Output (`modalities` + `audio`)
// ---------------------------------------------------------------------------

struct Dory2ChatAudioOutputSpec {
  bool want_audio = false;
  std::string voice = "default";
  std::string format = "wav";  // "wav" or "pcm"
  double speed = 1.0;          // [0.5, 2.0]
};

[[nodiscard]] inline bool parse_chat_modalities_json(
    std::string_view raw_array_json,
    bool& out_want_audio,
    std::string& err) {
  out_want_audio = false;
  try {
    const auto items = kps::keel::native_json_wire::array(detail::trim_ws(raw_array_json));
    if (items.empty()) {
      err = "modalities must be a non-empty array containing \"text\" and/or \"audio\"";
      return false;
    }
    for (std::string_view item : items) {
      const std::string_view tv = detail::trim_ws(item);
      if (tv.empty() || tv.front() != '"') {
        err = "modalities entries must be strings";
        return false;
      }
      const std::string m = voice_ascii_lower(kps::keel::native_json_wire::string(tv));
      if (m == "audio") {
        out_want_audio = true;
      } else if (m != "text") {
        err = "unsupported modality '" + m + "' (supported: text, audio)";
        return false;
      }
    }
    return true;
  } catch (const std::exception& ex) {
    err = std::string("malformed modalities array: ") + ex.what();
    return false;
  }
}

[[nodiscard]] inline bool parse_chat_audio_output_json(
    std::string_view raw_obj_json,
    Dory2ChatAudioOutputSpec& out,
    std::string& err) {
  try {
    const auto obj = kps::keel::native_json_wire::object(detail::trim_ws(raw_obj_json));
    if (auto it = obj.find("voice"); it != obj.end() && detail::trim_ws(it->second) != "null") {
      std::string voice;
      if (!detail::json_string_field(obj, "voice", voice) ||
          voice.empty() || voice.size() > 128u || voice_detail::has_ascii_ctl(voice)) {
        err = "audio.voice must be a non-empty printable string (<= 128 bytes)";
        return false;
      }
      out.voice = std::move(voice);
    }
    if (auto it = obj.find("format"); it != obj.end() && detail::trim_ws(it->second) != "null") {
      std::string fmt;
      if (!detail::json_string_field(obj, "format", fmt)) {
        err = "audio.format must be a string (supported: wav, pcm)";
        return false;
      }
      fmt = voice_ascii_lower(fmt);
      if (fmt != "wav" && fmt != "pcm") {
        err = "unsupported audio.format '" + fmt + "' (supported: wav, pcm)";
        return false;
      }
      out.format = std::move(fmt);
    }
    if (auto sit = obj.find("speed"); sit != obj.end() && detail::trim_ws(sit->second) != "null") {
      const double sp = kps::keel::native_json_wire::number(sit->second, "audio.speed");
      if (!std::isfinite(sp) || sp < 0.5 || sp > 2.0) {
        err = "audio.speed must be in [0.5, 2.0]";
        return false;
      }
      out.speed = sp;
    }
    return true;
  } catch (const std::exception& ex) {
    err = std::string("malformed audio output config: ") + ex.what();
    return false;
  }
}

// Synthesizes assistant text through the Track-3 loopback TTS sidecar and formats the
// OpenAI `choices[0].message.audio` JSON fragment (prefixed with a leading comma).
// Strips `<think>...</think>` blocks and control delimiters before synthesis so internal
// chain-of-thought is NEVER spoken aloud.
[[nodiscard]] inline bool synthesize_chat_audio_json_field(
    const kps::keel::biweave_tts::BiweaveTtsSidecarClient& tts_client,
    const Dory2ChatAudioOutputSpec& spec,
    std::string_view assistant_text,
    std::string& out_json_fragment,
    int& out_http_status,
    std::string& err,
    std::string_view audio_id = "audio_dory2") {
  out_json_fragment.clear();
  out_http_status = 200;
  if (!spec.want_audio) return true;

  if (!tts_client.is_configured()) {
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
  sreq.model = std::string(tts_client.profile().canonical_name);
  sreq.input = spoken;
  sreq.sanitized_input = spoken;
  sreq.voice = spec.voice.empty() ? std::string(tts_client.profile().default_voice) : spec.voice;
  sreq.response_format = (spec.format == "pcm") ? "pcm" : "wav";
  sreq.speed = spec.speed;

  std::vector<uint8_t> audio_bytes;
  std::string ctype;
  if (!tts_client.synthesize(sreq, audio_bytes, ctype, err)) {
    out_http_status = 502;
    return false;
  }

  const std::string b64 = encode_base64_bytes(audio_bytes);
  std::ostringstream oss;
  oss << ",\"audio\":{\"id\":\"" << voice_json_escape(audio_id.empty() ? std::string_view("audio_dory2") : audio_id)
      << "\",\"data\":\"" << b64
      << "\",\"transcript\":\"" << voice_json_escape(spoken)
      << "\",\"format\":\"" << voice_json_escape(sreq.response_format)
      << "\",\"sample_rate_hz\":" << tts_client.profile().sample_rate_hz << "}";
  out_json_fragment = oss.str();
  return true;
}

}  // namespace kps::serve::dory2
