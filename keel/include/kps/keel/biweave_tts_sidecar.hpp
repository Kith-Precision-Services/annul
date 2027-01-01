// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Biweave Track-3 Speech Out Sidecar & Phase-2 Prosody Hook
// (shared-multimodal-trunk-kit schema v1.0.0, 12.5 Hz unified clock).
//
// Supports:
//   - Phase-1 Zero-Retraining Streaming Sidecar:
//       * Primary: Qwen3-TTS-12Hz (12.5 Hz 16-RVQ + Causal ConvNet, ~97 ms TTFA, 24 kHz)
//       * Swap:    VoxCPM2        (48 kHz studio narration AudioVAE V2)
//       * Streaming UTF-8 clause chunker (`BiweaveTtsTextChunker`) with fixed-point
//         `<think>...</think>` reasoning-block & Harmony/Biweave control-token stripping
//         so internal chain-of-thought is NEVER spoken aloud.
//       * OpenAI-compatible `/v1/audio/speech` JSON validator + pure C++20 PCM16/RIFF WAV.
//       * Strict loopback-only POSIX HTTP sidecar client (`127.0.0.1` / `[::1]` / `localhost`),
//         zero SSRF, zero shell execution, zero PyTorch / Python runtime deps.
//   - Phase-2 Native Prosody Hook (`BiweaveHiddenToTalker`):
//       * Thin `Linear(llm_hidden -> d_talker)` (`hidden_to_talker.weight` + optional `bias`)
//         BF16/F32 safetensors loader + multithreaded forward with exact `n_hid == 0` invariance
//         and presets `ForDory2(3072)`, `ForMuse(6656)`, `ForOss120b(2880)`.

#pragma once

#include "kps/keel/biweave_vision_adapter.hpp"
#include "kps/keel/native_json_wire.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace kps::keel::biweave_tts {

// ---------------------------------------------------------------------------
// 1. Track-3 Backend Profiles (12.5 Hz Unified Clock)
// ---------------------------------------------------------------------------

enum class BiweaveTtsBackend : uint8_t {
  Qwen3Tts12Hz = 0,
  VoxCpm2 = 1,
};

struct BiweaveTtsProfile {
  BiweaveTtsBackend backend = BiweaveTtsBackend::Qwen3Tts12Hz;
  std::string_view canonical_name = "qwen3_tts_12hz";
  std::string_view slot_name = "speech.primary.qwen3_tts";
  std::string_view license = "Apache-2.0";
  double clock_hz = 12.5;
  uint32_t sample_rate_hz = 24000u;
  int32_t talker_dim = 2048;
  uint32_t target_ttfa_ms = 97u;
  size_t max_clause_chars = 160u;
  std::string_view default_voice = "default";
};

[[nodiscard]] inline BiweaveTtsProfile biweave_tts_profile(BiweaveTtsBackend b) noexcept {
  if (b == BiweaveTtsBackend::VoxCpm2) {
    BiweaveTtsProfile p{};
    p.backend = BiweaveTtsBackend::VoxCpm2;
    p.canonical_name = "voxcpm2";
    p.slot_name = "speech.swap.voxcpm2";
    p.license = "Apache-2.0";
    p.clock_hz = 12.5;
    p.sample_rate_hz = 48000u;
    p.talker_dim = 2048;
    p.target_ttfa_ms = 180u;
    p.max_clause_chars = 320u;
    p.default_voice = "studio";
    return p;
  }
  return BiweaveTtsProfile{};
}

[[nodiscard]] inline std::string_view biweave_tts_backend_name(BiweaveTtsBackend b) noexcept {
  return biweave_tts_profile(b).canonical_name;
}

[[nodiscard]] inline bool parse_biweave_tts_backend(
    std::string_view raw, BiweaveTtsBackend& out) noexcept {
  std::string low;
  low.reserve(raw.size());
  for (unsigned char c : raw) {
    low.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
  }
  if (low == "qwen3_tts_12hz" || low == "qwen3-tts-12hz" || low == "qwen3_tts" ||
      low == "qwen3-tts" || low == "qwen3") {
    out = BiweaveTtsBackend::Qwen3Tts12Hz;
    return true;
  }
  if (low == "voxcpm2" || low == "voxcpm-2" || low == "voxcpm") {
    out = BiweaveTtsBackend::VoxCpm2;
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// 2. Strict Loopback-Only Sidecar URL Guard (Zero SSRF, Zero Header Injection)
// ---------------------------------------------------------------------------

struct ParsedLoopbackUrl {
  std::string host;         // "127.0.0.1", "localhost", or "::1"
  std::string connect_ip;   // "127.0.0.1" or "::1"
  uint16_t port = 80;
  std::string base_path;    // "" or "/prefix" (no trailing slash)
  bool is_ipv6 = false;
};

[[nodiscard]] inline bool parse_and_validate_loopback_tts_url(
    std::string_view url,
    ParsedLoopbackUrl& out,
    std::string& err) {
  out = ParsedLoopbackUrl{};
  if (url.empty()) {
    err = "TTS sidecar URL is empty";
    return false;
  }
  for (unsigned char c : url) {
    if (c <= 0x20u || c == 0x7Fu) {
      err = "TTS sidecar URL contains whitespace or control characters";
      return false;
    }
  }
  constexpr std::string_view kScheme = "http://";
  if (url.size() <= kScheme.size() || url.substr(0, kScheme.size()) != kScheme) {
    err = "TTS sidecar URL must use http:// loopback scheme (non-http schemes rejected)";
    return false;
  }
  const std::string_view rest = url.substr(kScheme.size());
  const size_t slash = rest.find('/');
  const std::string_view authority = (slash == std::string_view::npos) ? rest : rest.substr(0, slash);
  const std::string_view path = (slash == std::string_view::npos) ? std::string_view{} : rest.substr(slash);

  if (authority.empty()) {
    err = "TTS sidecar URL missing host";
    return false;
  }
  if (authority.find('@') != std::string_view::npos ||
      authority.find('?') != std::string_view::npos ||
      authority.find('#') != std::string_view::npos) {
    err = "TTS sidecar URL authority must not contain credentials, query, or fragment";
    return false;
  }

  std::string_view host_sv;
  std::string_view port_sv;
  bool bracketed_v6 = false;
  if (authority.front() == '[') {
    const size_t rb = authority.find(']');
    if (rb == std::string_view::npos) {
      err = "TTS sidecar URL malformed IPv6 bracketed host";
      return false;
    }
    host_sv = authority.substr(1, rb - 1);
    bracketed_v6 = true;
    if (rb + 1u < authority.size()) {
      if (authority[rb + 1u] != ':') {
        err = "TTS sidecar URL unexpected character after ']'";
        return false;
      }
      port_sv = authority.substr(rb + 2u);
    }
  } else {
    const size_t colon = authority.find(':');
    if (colon == std::string_view::npos) {
      host_sv = authority;
    } else {
      if (authority.find(':', colon + 1u) != std::string_view::npos) {
        err = "TTS sidecar URL IPv6 address must be bracketed as [::1]";
        return false;
      }
      host_sv = authority.substr(0, colon);
      port_sv = authority.substr(colon + 1u);
    }
  }

  std::string host_low;
  host_low.reserve(host_sv.size());
  for (unsigned char c : host_sv) {
    host_low.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
  }

  if (bracketed_v6) {
    if (host_low != "::1") {
      err = "TTS sidecar URL rejected: non-loopback IPv6 host (only [::1] allowed)";
      return false;
    }
    out.host = "::1";
    out.connect_ip = "::1";
    out.is_ipv6 = true;
  } else if (host_low == "127.0.0.1") {
    out.host = "127.0.0.1";
    out.connect_ip = "127.0.0.1";
    out.is_ipv6 = false;
  } else if (host_low == "localhost") {
    out.host = "localhost";
    out.connect_ip = "127.0.0.1";
    out.is_ipv6 = false;
  } else {
    err = "TTS sidecar URL rejected: non-loopback host '" + std::string(host_sv) +
          "' (only 127.0.0.1, localhost, or [::1] allowed)";
    return false;
  }

  uint16_t port = 80u;
  if (!port_sv.empty()) {
    uint64_t pv = 0u;
    for (char c : port_sv) {
      if (c < '0' || c > '9') {
        err = "TTS sidecar URL invalid port";
        return false;
      }
      pv = pv * 10u + static_cast<uint64_t>(c - '0');
      if (pv > 65535u) {
        err = "TTS sidecar URL port out of range";
        return false;
      }
    }
    if (pv == 0u) {
      err = "TTS sidecar URL port must be in [1, 65535]";
      return false;
    }
    port = static_cast<uint16_t>(pv);
  }
  out.port = port;

  if (!path.empty()) {
    if (path.find("..") != std::string_view::npos ||
        path.find('?') != std::string_view::npos ||
        path.find('#') != std::string_view::npos) {
      err = "TTS sidecar URL path must not contain traversal, query, or fragment";
      return false;
    }
    std::string p(path);
    while (!p.empty() && p.back() == '/') p.pop_back();
    out.base_path = std::move(p);
  }
  return true;
}

// ---------------------------------------------------------------------------
// 3. Spoken-Text Sanitizer & Streaming Clause Chunker (<120 ms TTFA Ready)
// ---------------------------------------------------------------------------

// Strips `<think>...</think>` blocks (including unclosed trailing `<think>...`) and
// fixed-point strips Harmony/Biweave/ChatML/Muse control delimiters so internal
// chain-of-thought or control tokens are NEVER spoken aloud.
[[nodiscard]] inline std::string sanitize_tts_spoken_text(std::string_view raw) {
  std::string out(raw);

  // Pass 1: Fixed-point strip `<think>...</think>` reasoning blocks (and unclosed `<think>` tail).
  constexpr std::string_view kOpenThink = "<think>";
  constexpr std::string_view kCloseThink = "</think>";
  while (true) {
    const size_t op = out.find(kOpenThink);
    if (op == std::string::npos) break;
    const size_t cl = out.find(kCloseThink, op + kOpenThink.size());
    if (cl == std::string::npos) {
      out.erase(op);
      break;
    }
    out.erase(op, (cl + kCloseThink.size()) - op);
  }

  // Pass 2: Fixed-point strip all control delimiters (immune to nested smuggling).
  constexpr std::array<std::string_view, 29> kControlTokens = {
      "<think>", "</think>",
      "<|im_start|>", "<|im_end|>",
      "<|start|>", "<|end|>", "<|message|>", "<|channel|>",
      "<|call|>", "<|return|>", "<|constrain|>",
      "<|boi|>", "<|eoi|>", "<|patch|>", "<|boa|>", "<|eoa|>",
      "<|image|>", "<|video|>", "<|audio|>",
      "<|image_start|>", "<|image_end|>",
      "<|video_start|>", "<|video_end|>",
      "<|audio_start|>", "<|audio_end|>",
      "<|turn>", "<turn|>",
      "<|endoftext|>", "<|end_message|>",
  };
  bool changed = true;
  while (changed) {
    changed = false;
    for (std::string_view tok : kControlTokens) {
      size_t pos = 0u;
      while ((pos = out.find(tok, pos)) != std::string::npos) {
        out.erase(pos, tok.size());
        changed = true;
      }
    }
  }

  // Pass 3: Normalize whitespace & strip raw ASCII control chars (< 0x20 except '\n').
  std::string clean;
  clean.reserve(out.size());
  bool prev_space = true;
  for (unsigned char c : out) {
    if (c == '\r' || c == '\t' || c == ' ') {
      if (!prev_space) {
        clean.push_back(' ');
        prev_space = true;
      }
    } else if (c == '\n') {
      while (!clean.empty() && clean.back() == ' ') clean.pop_back();
      if (!clean.empty() && clean.back() != '\n') {
        clean.push_back('\n');
      }
      prev_space = true;
    } else if (c >= 0x20u && c != 0x7Fu) {
      clean.push_back(static_cast<char>(c));
      prev_space = false;
    }
  }
  while (!clean.empty() && (clean.back() == ' ' || clean.back() == '\n')) clean.pop_back();
  return clean;
}

struct BiweaveTtsChunkerConfig {
  size_t min_clause_chars = 16u;
  size_t soft_clause_chars = 64u;
  size_t max_clause_chars = 160u;
};

class BiweaveTtsTextChunker {
 public:
  explicit BiweaveTtsTextChunker(BiweaveTtsChunkerConfig cfg = {}) : cfg_(cfg) {
    if (cfg_.min_clause_chars < 4u) cfg_.min_clause_chars = 4u;
    if (cfg_.soft_clause_chars < cfg_.min_clause_chars) cfg_.soft_clause_chars = cfg_.min_clause_chars;
    if (cfg_.max_clause_chars < cfg_.soft_clause_chars) cfg_.max_clause_chars = cfg_.soft_clause_chars;
  }

  void push(std::string_view delta, std::vector<std::string>& out_ready_clauses) {
    if (delta.empty()) return;
    raw_buf_.append(delta);
    drain_think_safe();
    extract_ready_clauses(out_ready_clauses, /*force_flush=*/false);
  }

  void flush(std::vector<std::string>& out_ready_clauses) {
    if (!in_think_) {
      speak_buf_.append(raw_buf_);
    }
    raw_buf_.clear();
    extract_ready_clauses(out_ready_clauses, /*force_flush=*/true);
  }

  void reset() noexcept {
    raw_buf_.clear();
    speak_buf_.clear();
    in_think_ = false;
  }

 private:
  static constexpr std::string_view kOpenThink = "<think>";
  static constexpr std::string_view kCloseThink = "</think>";

  static size_t partial_tag_suffix_len(std::string_view s, std::string_view tag) noexcept {
    const size_t max_k = std::min(s.size(), tag.size() - 1u);
    for (size_t k = max_k; k >= 1u; --k) {
      if (s.substr(s.size() - k) == tag.substr(0, k)) return k;
      if (k == 1u) break;
    }
    return 0u;
  }

  void drain_think_safe() {
    while (!raw_buf_.empty()) {
      if (in_think_) {
        const size_t cl = raw_buf_.find(kCloseThink);
        if (cl != std::string::npos) {
          raw_buf_.erase(0, cl + kCloseThink.size());
          in_think_ = false;
          continue;
        }
        // Keep only a possible partial `</think>` prefix at the end.
        const size_t keep = partial_tag_suffix_len(raw_buf_, kCloseThink);
        if (raw_buf_.size() > keep) raw_buf_.erase(0, raw_buf_.size() - keep);
        break;
      } else {
        const size_t op = raw_buf_.find(kOpenThink);
        if (op != std::string::npos) {
          speak_buf_.append(raw_buf_, 0, op);
          raw_buf_.erase(0, op + kOpenThink.size());
          in_think_ = true;
          continue;
        }
        // Hold back a possible partial `<think>` prefix or partial `<|...|>` token.
        size_t hold = partial_tag_suffix_len(raw_buf_, kOpenThink);
        const size_t lb = raw_buf_.rfind("<|");
        if (lb != std::string::npos && raw_buf_.find("|>", lb + 2u) == std::string::npos &&
            (raw_buf_.size() - lb) <= 24u) {
          hold = std::max(hold, raw_buf_.size() - lb);
        }
        if (raw_buf_.size() > hold) {
          speak_buf_.append(raw_buf_, 0, raw_buf_.size() - hold);
          raw_buf_.erase(0, raw_buf_.size() - hold);
        }
        break;
      }
    }
  }

  static size_t safe_utf8_floor(std::string_view s, size_t max_bytes) noexcept {
    if (max_bytes >= s.size()) return s.size();
    size_t p = max_bytes;
    while (p > 0u && (static_cast<unsigned char>(s[p]) & 0xC0u) == 0x80u) --p;
    return p;
  }

  void extract_ready_clauses(std::vector<std::string>& out, bool force_flush) {
    while (!speak_buf_.empty()) {
      const std::string_view sv(speak_buf_);
      size_t cut = std::string_view::npos;

      // 1. Prefer sentence boundary ('.', '!', '?', '\n') once >= min_clause_chars.
      const size_t scan_lim = std::min(sv.size(), cfg_.max_clause_chars);
      for (size_t i = cfg_.min_clause_chars; i <= scan_lim && i > 0u; ++i) {
        const char ch = sv[i - 1u];
        if (ch == '\n' || ch == '.' || ch == '!' || ch == '?') {
          if (i == sv.size() || sv[i] == ' ' || sv[i] == '\n' || sv[i] == '"' || sv[i] == ')') {
            cut = i;
            break;
          }
        }
      }

      // 2. Clause boundary (',', ';', ':') once >= soft_clause_chars.
      if (cut == std::string_view::npos && sv.size() >= cfg_.soft_clause_chars) {
        for (size_t i = cfg_.soft_clause_chars; i <= scan_lim; ++i) {
          const char ch = sv[i - 1u];
          if (ch == ',' || ch == ';' || ch == ':') {
            if (i == sv.size() || sv[i] == ' ' || sv[i] == '\n') {
              cut = i;
              break;
            }
          }
        }
      }

      // 3. Hard max_clause_chars whitespace wrap (UTF-8 safe).
      if (cut == std::string_view::npos && sv.size() >= cfg_.max_clause_chars) {
        const size_t lim = safe_utf8_floor(sv, cfg_.max_clause_chars);
        size_t sp = sv.rfind(' ', lim);
        if (sp != std::string_view::npos && sp >= cfg_.min_clause_chars) {
          cut = sp + 1u;
        } else {
          cut = (lim > 0u) ? lim : sv.size();
        }
      }

      if (cut == std::string_view::npos) {
        if (!force_flush) break;
        cut = sv.size();
      }

      const std::string clause = sanitize_tts_spoken_text(sv.substr(0, cut));
      speak_buf_.erase(0, cut);
      if (!clause.empty()) out.push_back(clause);
    }
  }

  BiweaveTtsChunkerConfig cfg_;
  std::string raw_buf_;
  std::string speak_buf_;
  bool in_think_ = false;
};

[[nodiscard]] inline std::vector<std::string> chunk_tts_text(
    std::string_view text,
    const BiweaveTtsChunkerConfig& cfg = {}) {
  BiweaveTtsTextChunker chunker(cfg);
  std::vector<std::string> out;
  chunker.push(text, out);
  chunker.flush(out);
  return out;
}

// ---------------------------------------------------------------------------
// 4. OpenAI `/v1/audio/speech` Validator & Pure C++20 PCM16 -> RIFF WAV Builder
// ---------------------------------------------------------------------------

struct BiweaveSpeechRequest {
  std::string model = "qwen3_tts_12hz";
  std::string input;             // Raw input from request
  std::string sanitized_input;   // Sanitized spoken text (no <think>, no control tokens)
  std::string voice = "default";
  std::string response_format = "wav";  // "wav" or "pcm"
  double speed = 1.0;                   // [0.5, 2.0]
};

[[nodiscard]] inline bool parse_and_validate_speech_request(
    std::string_view json_body,
    BiweaveSpeechRequest& out,
    std::string& err,
    size_t max_input_bytes = 32768u,
    std::string_view default_voice = {}) {
  out = BiweaveSpeechRequest{};
  if (!default_voice.empty()) {
    out.voice = std::string(default_voice);
  }
  try {
    const auto obj = kps::keel::native_json_wire::object(json_body);
    auto read_opt_str = [&](const char* key, std::string& dst, bool& present) -> bool {
      present = false;
      auto it = obj.find(key);
      if (it == obj.end()) return true;
      std::string_view v = it->second;
      while (!v.empty() && (v.front() == ' ' || v.front() == '\t' || v.front() == '\r' || v.front() == '\n')) {
        v.remove_prefix(1);
      }
      if (v == "null") return true;
      if (v.empty() || v.front() != '"') {
        err = std::string(key) + " must be a JSON string";
        return false;
      }
      dst = kps::keel::native_json_wire::string(v);
      present = true;
      return true;
    };

    bool has_input = false, has_model = false, has_voice = false, has_fmt = false;
    if (!read_opt_str("input", out.input, has_input)) return false;
    if (!has_input || out.input.empty()) {
      err = "input is required and must be non-empty";
      return false;
    }
    if (out.input.size() > max_input_bytes) {
      err = "input exceeds maximum allowed bytes (" + std::to_string(max_input_bytes) + ")";
      return false;
    }
    if (!read_opt_str("model", out.model, has_model)) return false;
    if (!read_opt_str("voice", out.voice, has_voice)) return false;
    if (!read_opt_str("response_format", out.response_format, has_fmt)) return false;

    for (char& c : out.response_format) {
      if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (out.response_format != "wav" && out.response_format != "pcm") {
      err = "unsupported response_format '" + out.response_format + "' (supported: wav, pcm)";
      return false;
    }

    auto has_ctl = [](std::string_view s) noexcept {
      for (unsigned char c : s) {
        if (c < 0x20u || c == 0x7Fu) return true;
      }
      return false;
    };
    if (out.voice.empty() || out.voice.size() > 128u || has_ctl(out.voice)) {
      err = "invalid voice identifier";
      return false;
    }
    if (out.model.size() > 128u || has_ctl(out.model)) {
      err = "invalid model identifier";
      return false;
    }

    if (auto sit = obj.find("speed"); sit != obj.end() && sit->second != "null") {
      out.speed = kps::keel::native_json_wire::number(sit->second, "speed");
      if (!std::isfinite(out.speed) || out.speed < 0.5 || out.speed > 2.0) {
        err = "speed must be in [0.5, 2.0]";
        return false;
      }
    }

    out.sanitized_input = sanitize_tts_spoken_text(out.input);
    if (out.sanitized_input.empty()) {
      err = "no speakable text after removing reasoning/control tokens";
      return false;
    }
    return true;
  } catch (const std::exception& ex) {
    err = std::string("malformed /v1/audio/speech JSON: ") + ex.what();
    return false;
  }
}

[[nodiscard]] inline std::array<uint8_t, 44> build_wav_header_pcm16(
    uint32_t sample_rate_hz,
    uint16_t channels,
    uint32_t num_pcm_bytes) noexcept {
  std::array<uint8_t, 44> h{};
  auto put_le16 = [&](size_t off, uint16_t v) {
    h[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    h[off + 1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
  };
  auto put_le32 = [&](size_t off, uint32_t v) {
    h[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    h[off + 1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    h[off + 2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    h[off + 3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
  };
  const uint16_t ch = (channels == 0u) ? 1u : channels;
  const uint16_t block_align = static_cast<uint16_t>(ch * 2u);
  const uint32_t byte_rate = sample_rate_hz * static_cast<uint32_t>(block_align);
  const uint32_t riff_size = 36u + num_pcm_bytes;

  h[0] = 'R'; h[1] = 'I'; h[2] = 'F'; h[3] = 'F';
  put_le32(4u, riff_size);
  h[8] = 'W'; h[9] = 'A'; h[10] = 'V'; h[11] = 'E';
  h[12] = 'f'; h[13] = 'm'; h[14] = 't'; h[15] = ' ';
  put_le32(16u, 16u);
  put_le16(20u, 1u);  // PCM
  put_le16(22u, ch);
  put_le32(24u, sample_rate_hz);
  put_le32(28u, byte_rate);
  put_le16(32u, block_align);
  put_le16(34u, 16u);  // 16 bits/sample
  h[36] = 'd'; h[37] = 'a'; h[38] = 't'; h[39] = 'a';
  put_le32(40u, num_pcm_bytes);
  return h;
}

[[nodiscard]] inline bool wrap_pcm16_as_wav(
    std::span<const uint8_t> pcm16_le_bytes,
    uint32_t sample_rate_hz,
    uint16_t channels,
    std::vector<uint8_t>& out_wav,
    std::string& err) {
  out_wav.clear();
  if (sample_rate_hz < 8000u || sample_rate_hz > 192000u || channels == 0u || channels > 2u) {
    err = "invalid WAV sample_rate_hz or channel count";
    return false;
  }
  const size_t align = static_cast<size_t>(channels) * 2u;
  if ((pcm16_le_bytes.size() % align) != 0u) {
    err = "PCM16 payload byte length is not aligned to sample frame size";
    return false;
  }
  if (pcm16_le_bytes.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max() - 44u)) {
    err = "PCM16 payload exceeds 4 GiB RIFF WAV limit";
    return false;
  }
  const auto hdr = build_wav_header_pcm16(
      sample_rate_hz, channels, static_cast<uint32_t>(pcm16_le_bytes.size()));
  out_wav.reserve(44u + pcm16_le_bytes.size());
  out_wav.insert(out_wav.end(), hdr.begin(), hdr.end());
  out_wav.insert(out_wav.end(), pcm16_le_bytes.begin(), pcm16_le_bytes.end());
  return true;
}

[[nodiscard]] inline std::vector<uint8_t> float_pcm_to_pcm16_le(std::span<const float> mono_f32) {
  std::vector<uint8_t> out;
  out.reserve(mono_f32.size() * 2u);
  for (float x : mono_f32) {
    const float clamped = std::isfinite(x) ? std::clamp(x, -1.0f, 1.0f) : 0.0f;
    const int32_t q = static_cast<int32_t>(std::lrintf(clamped * 32767.0f));
    const int16_t s = static_cast<int16_t>(std::clamp<int32_t>(q, -32768, 32767));
    const uint16_t u = static_cast<uint16_t>(s);
    out.push_back(static_cast<uint8_t>(u & 0xFFu));
    out.push_back(static_cast<uint8_t>((u >> 8u) & 0xFFu));
  }
  return out;
}

// ---------------------------------------------------------------------------
// 5. Loopback-Only POSIX HTTP Sidecar Client (Zero Shell, Zero SSRF)
// ---------------------------------------------------------------------------

class BiweaveTtsSidecarClient {
 public:
  [[nodiscard]] bool configure(
      std::string_view url,
      BiweaveTtsBackend backend,
      uint32_t timeout_ms,
      std::string& err) {
    ParsedLoopbackUrl parsed{};
    if (!parse_and_validate_loopback_tts_url(url, parsed, err)) {
      configured_ = false;
      return false;
    }
    url_ = std::move(parsed);
    profile_ = biweave_tts_profile(backend);
    timeout_ms_ = std::clamp<uint32_t>(timeout_ms, 500u, 120000u);
    configured_ = true;
    return true;
  }

  [[nodiscard]] bool is_configured() const noexcept { return configured_; }
  [[nodiscard]] const BiweaveTtsProfile& profile() const noexcept { return profile_; }
  [[nodiscard]] const ParsedLoopbackUrl& parsed_url() const noexcept { return url_; }

  [[nodiscard]] bool synthesize(
      const BiweaveSpeechRequest& req,
      std::vector<uint8_t>& out_audio_bytes,
      std::string& out_content_type,
      std::string& err) const {
    out_audio_bytes.clear();
    out_content_type.clear();
    if (!configured_) {
      err = "Biweave TTS sidecar is not configured";
      return false;
    }
    const std::string spoken = req.sanitized_input.empty()
                                   ? sanitize_tts_spoken_text(req.input)
                                   : req.sanitized_input;
    if (spoken.empty()) {
      err = "no speakable text after sanitization";
      return false;
    }

    BiweaveTtsChunkerConfig ccfg{};
    ccfg.max_clause_chars = profile_.max_clause_chars;
    const auto clauses = chunk_tts_text(spoken, ccfg);
    if (clauses.empty()) {
      err = "TTS chunker produced 0 speakable clauses";
      return false;
    }

    std::vector<uint8_t> all_pcm;
    for (const std::string& clause : clauses) {
      std::vector<uint8_t> chunk_bytes;
      if (!post_clause_pcm(clause, req, chunk_bytes, err)) {
        return false;
      }
      // If sidecar returned a RIFF WAV envelope despite requesting pcm, strip its 44-byte header.
      if (chunk_bytes.size() >= 44u &&
          chunk_bytes[0] == 'R' && chunk_bytes[1] == 'I' &&
          chunk_bytes[2] == 'F' && chunk_bytes[3] == 'F' &&
          chunk_bytes[8] == 'W' && chunk_bytes[9] == 'A' &&
          chunk_bytes[10] == 'V' && chunk_bytes[11] == 'E') {
        all_pcm.insert(all_pcm.end(), chunk_bytes.begin() + 44, chunk_bytes.end());
      } else {
        all_pcm.insert(all_pcm.end(), chunk_bytes.begin(), chunk_bytes.end());
      }
    }

    if (req.response_format == "pcm") {
      out_audio_bytes = std::move(all_pcm);
      out_content_type = "audio/pcm";
      return true;
    }
    if (!wrap_pcm16_as_wav(all_pcm, profile_.sample_rate_hz, 1u, out_audio_bytes, err)) {
      return false;
    }
    out_content_type = "audio/wav";
    return true;
  }

 private:
  static std::string json_escape_str(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16u);
    for (unsigned char c : s) {
      switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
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

  [[nodiscard]] bool post_clause_pcm(
      const std::string& clause,
      const BiweaveSpeechRequest& req,
      std::vector<uint8_t>& out_body,
      std::string& err) const {
    out_body.clear();
    const int family = url_.is_ipv6 ? AF_INET6 : AF_INET;
    const int fd = ::socket(family, SOCK_STREAM, 0);
    if (fd < 0) {
      err = std::string("TTS sidecar socket() failed: ") + std::strerror(errno);
      return false;
    }
    struct FdGuard {
      int f = -1;
      ~FdGuard() { if (f >= 0) ::close(f); }
    } fg{fd};

    timeval tv{};
    tv.tv_sec = static_cast<decltype(tv.tv_sec)>(timeout_ms_ / 1000u);
    tv.tv_usec = static_cast<decltype(tv.tv_usec)>((timeout_ms_ % 1000u) * 1000u);
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    const int nodelay = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

    if (url_.is_ipv6) {
      sockaddr_in6 sa6{};
      sa6.sin6_family = AF_INET6;
      sa6.sin6_port = htons(url_.port);
      if (::inet_pton(AF_INET6, url_.connect_ip.c_str(), &sa6.sin6_addr) != 1 ||
          ::connect(fd, reinterpret_cast<const sockaddr*>(&sa6), sizeof(sa6)) != 0) {
        err = std::string("TTS sidecar connect([::1]) failed: ") + std::strerror(errno);
        return false;
      }
    } else {
      sockaddr_in sa4{};
      sa4.sin_family = AF_INET;
      sa4.sin_port = htons(url_.port);
      if (::inet_pton(AF_INET, url_.connect_ip.c_str(), &sa4.sin_addr) != 1 ||
          ::connect(fd, reinterpret_cast<const sockaddr*>(&sa4), sizeof(sa4)) != 0) {
        err = std::string("TTS sidecar connect(127.0.0.1) failed: ") + std::strerror(errno);
        return false;
      }
    }

    const std::string target_path =
        (url_.base_path.size() >= 16u &&
         url_.base_path.substr(url_.base_path.size() - 16u) == "/v1/audio/speech")
            ? url_.base_path
            : (url_.base_path + "/v1/audio/speech");

    char speed_buf[32];
    std::snprintf(speed_buf, sizeof(speed_buf), "%.4g", req.speed);
    const std::string payload =
        std::string("{\"model\":\"") + json_escape_str(profile_.canonical_name) +
        "\",\"input\":\"" + json_escape_str(clause) +
        "\",\"voice\":\"" + json_escape_str(req.voice.empty() ? profile_.default_voice : std::string_view(req.voice)) +
        "\",\"response_format\":\"pcm\",\"speed\":" + speed_buf + "}";

    std::ostringstream req_wire;
    req_wire << "POST " << target_path << " HTTP/1.1\r\n"
             << "Host: " << (url_.is_ipv6 ? "[::1]" : url_.host) << ":" << url_.port << "\r\n"
             << "Content-Type: application/json\r\n"
             << "Content-Length: " << payload.size() << "\r\n"
             << "Connection: close\r\n\r\n"
             << payload;
    const std::string wire_str = req_wire.str();

    size_t sent = 0u;
    while (sent < wire_str.size()) {
#ifdef MSG_NOSIGNAL
      const int sflags = MSG_NOSIGNAL;
#else
      const int sflags = 0;
#endif
      const ssize_t n = ::send(fd, wire_str.data() + sent, wire_str.size() - sent, sflags);
      if (n > 0) {
        sent += static_cast<size_t>(n);
      } else if (n < 0 && errno == EINTR) {
        continue;
      } else {
        err = std::string("TTS sidecar send() failed: ") + std::strerror(errno);
        return false;
      }
    }

    constexpr size_t kMaxRespBytes = 64ull << 20;
    std::string raw_resp;
    char buf[8192];
    while (true) {
      const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
      if (n > 0) {
        if (raw_resp.size() + static_cast<size_t>(n) > kMaxRespBytes) {
          err = "TTS sidecar response exceeded 64 MiB limit";
          return false;
        }
        raw_resp.append(buf, static_cast<size_t>(n));
      } else if (n == 0) {
        break;
      } else if (errno == EINTR) {
        continue;
      } else {
        err = std::string("TTS sidecar recv() failed: ") + std::strerror(errno);
        return false;
      }
    }

    const size_t sep = raw_resp.find("\r\n\r\n");
    if (sep == std::string::npos) {
      err = "TTS sidecar returned malformed HTTP response";
      return false;
    }
    const std::string_view status_line =
        std::string_view(raw_resp).substr(0, raw_resp.find("\r\n"));
    const size_t sp1 = status_line.find(' ');
    int http_status = 0;
    if (sp1 != std::string_view::npos && sp1 + 4u <= status_line.size()) {
      http_status = std::atoi(std::string(status_line.substr(sp1 + 1u, 3u)).c_str());
    }
    if (http_status != 200) {
      err = "TTS sidecar returned HTTP " + std::to_string(http_status);
      return false;
    }
    const std::string_view body_sv = std::string_view(raw_resp).substr(sep + 4u);
    out_body.assign(
        reinterpret_cast<const uint8_t*>(body_sv.data()),
        reinterpret_cast<const uint8_t*>(body_sv.data()) + body_sv.size());
    return true;
  }

  ParsedLoopbackUrl url_{};
  BiweaveTtsProfile profile_{};
  uint32_t timeout_ms_ = 15000u;
  bool configured_ = false;
};

// ---------------------------------------------------------------------------
// 6. Phase-2 Native Prosody Hook: BiweaveHiddenToTalker (`Linear(H -> d_talker)`)
// ---------------------------------------------------------------------------

struct BiweaveHiddenToTalkerConfig {
  int32_t llm_hidden_size = 3072;
  int32_t talker_dim = 2048;

  [[nodiscard]] static BiweaveHiddenToTalkerConfig ForDory2(int32_t talker_dim = 2048) noexcept {
    return BiweaveHiddenToTalkerConfig{3072, talker_dim};
  }
  [[nodiscard]] static BiweaveHiddenToTalkerConfig ForMuse(int32_t talker_dim = 2048) noexcept {
    return BiweaveHiddenToTalkerConfig{6656, talker_dim};
  }
  [[nodiscard]] static BiweaveHiddenToTalkerConfig ForOss120b(int32_t talker_dim = 2048) noexcept {
    return BiweaveHiddenToTalkerConfig{2880, talker_dim};
  }
  [[nodiscard]] static BiweaveHiddenToTalkerConfig ForMistralNano(
      int32_t text_hidden_size = 3072,
      int32_t talker_dim = 2048) noexcept {
    return BiweaveHiddenToTalkerConfig{
        (text_hidden_size > 0) ? text_hidden_size : 3072, talker_dim};
  }
};

class BiweaveHiddenToTalker {
 public:
  [[nodiscard]] bool load_safetensors(
      const std::filesystem::path& path,
      const BiweaveHiddenToTalkerConfig& expected_cfg,
      std::string& err) {
    MuseSafetensorsArchive archive;
    if (!archive.add_file(path, err)) return false;

    std::vector<int64_t> sw, sb;
    std::vector<float> w, b;
    if (!biweave_vision::adapter_detail::read_tensor_f32(
            archive, "hidden_to_talker.weight", sw, w, err)) {
      return false;
    }
    if (sw.size() != 2u || sw[0] <= 0 || sw[1] <= 0) {
      err = "BiweaveHiddenToTalker: hidden_to_talker.weight must have rank 2";
      return false;
    }
    const int32_t od = static_cast<int32_t>(sw[0]);
    const int32_t id = static_cast<int32_t>(sw[1]);
    if (expected_cfg.llm_hidden_size > 0 && id != expected_cfg.llm_hidden_size) {
      err = "BiweaveHiddenToTalker: llm_hidden_size mismatch (got " + std::to_string(id) +
            ", expected " + std::to_string(expected_cfg.llm_hidden_size) + ")";
      return false;
    }
    if (expected_cfg.talker_dim > 0 && od != expected_cfg.talker_dim) {
      err = "BiweaveHiddenToTalker: talker_dim mismatch (got " + std::to_string(od) +
            ", expected " + std::to_string(expected_cfg.talker_dim) + ")";
      return false;
    }
    for (float v : w) {
      if (!std::isfinite(v)) {
        err = "BiweaveHiddenToTalker: non-finite weight value";
        return false;
      }
    }

    if (archive.find("hidden_to_talker.bias") != nullptr) {
      if (!biweave_vision::adapter_detail::read_tensor_f32(
              archive, "hidden_to_talker.bias", sb, b, err)) {
        return false;
      }
      if (sb.size() != 1u || static_cast<int32_t>(sb[0]) != od) {
        err = "BiweaveHiddenToTalker: hidden_to_talker.bias shape mismatch";
        return false;
      }
      for (float v : b) {
        if (!std::isfinite(v)) {
          err = "BiweaveHiddenToTalker: non-finite bias value";
          return false;
        }
      }
    }

    cfg_.llm_hidden_size = id;
    cfg_.talker_dim = od;
    weight_ = std::move(w);
    bias_ = std::move(b);
    loaded_ = true;
    return true;
  }

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }
  [[nodiscard]] const BiweaveHiddenToTalkerConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] bool has_bias() const noexcept { return !bias_.empty(); }
  [[nodiscard]] size_t bytes() const noexcept {
    return (weight_.size() + bias_.size()) * sizeof(float);
  }

  // Projects `[n_hid, llm_hidden_size]` -> `[n_hid, talker_dim]`.
  // Exact zero-diff invariance when `n_hid == 0`: leaves `out_talker` untouched (zero writes).
  [[nodiscard]] bool forward(
      std::span<const float> llm_hidden,
      int32_t n_hid,
      std::vector<float>& out_talker,
      std::string& err,
      int32_t num_threads = 0) const {
    if (n_hid == 0) {
      if (!llm_hidden.empty()) {
        err = "BiweaveHiddenToTalker: non-empty input with n_hid == 0";
        return false;
      }
      return true;
    }
    if (n_hid < 0) {
      err = "BiweaveHiddenToTalker: negative n_hid";
      return false;
    }
    if (!loaded_) {
      err = "BiweaveHiddenToTalker: projector not loaded";
      return false;
    }
    const size_t N = static_cast<size_t>(n_hid);
    const size_t I = static_cast<size_t>(cfg_.llm_hidden_size);
    const size_t O = static_cast<size_t>(cfg_.talker_dim);
    if (llm_hidden.size() != N * I) {
      err = "BiweaveHiddenToTalker: input size mismatch";
      return false;
    }

    out_talker.resize(N * O);
    const size_t hw = static_cast<size_t>(std::max<unsigned>(1u, std::thread::hardware_concurrency()));
    const size_t raw_nt = std::clamp<size_t>((num_threads > 0) ? static_cast<size_t>(num_threads) : hw, 1u, N);
    const size_t nt = (N * O * I < 262144u) ? 1u : raw_nt;

    auto worker = [&](size_t tid) {
      const size_t t0 = (N * tid) / nt;
      const size_t t1 = (N * (tid + 1u)) / nt;
      for (size_t t = t0; t < t1; ++t) {
        const float* x = llm_hidden.data() + t * I;
        float* y = out_talker.data() + t * O;
        for (size_t r = 0u; r < O; ++r) {
          const float* wr = weight_.data() + r * I;
          double acc = bias_.empty() ? 0.0 : static_cast<double>(bias_[r]);
          for (size_t c = 0u; c < I; ++c) {
            acc += static_cast<double>(x[c]) * static_cast<double>(wr[c]);
          }
          y[r] = static_cast<float>(acc);
        }
      }
    };

    if (nt <= 1u) {
      worker(0u);
    } else {
      std::vector<std::thread> pool;
      pool.reserve(nt);
      for (size_t t = 0u; t < nt; ++t) pool.emplace_back(worker, t);
      for (auto& th : pool) th.join();
    }
    return true;
  }

 private:
  BiweaveHiddenToTalkerConfig cfg_{};
  std::vector<float> weight_;
  std::vector<float> bias_;
  bool loaded_ = false;
};

}  // namespace kps::keel::biweave_tts
