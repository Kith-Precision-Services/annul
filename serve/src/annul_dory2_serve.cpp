// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Annul Catalyst-AQL / Catalyst-CUDA Dory 2.0 (Dory2ForCausalLM) CLI & HTTP Server.
// Zero ROCm/HIP runtime libs, zero libcudart, zero libcublas, zero third-party HTTP/ML frameworks.
//
// Supports:
//   * --model <bf16-safetensors-dir>
//   * --weights-f32-dir <f32-dir> [--stock-fallback <bf16-dir>]
//   * --gguf <ftq2-or-q8-gguf>
//   * --hsaco <dory2_gfx1151.hsaco> (Catalyst-AQL) | --cubin <dory2_sm80.cubin> (Catalyst-CUDA)
//   * --parity-check (GPU vs host FP32 oracle at K=1..4)
//   * --bench (prefill + decode tok/s + memory telemetry)
//   * --dump-logits <bin> / --eval-kld <ref.bin>
//   * --collect-hessians <out_dir>
//   * --serve --host 127.0.0.1 --port 8190 (OpenAI + Dory Serving-Engine API Primitives:
//       /v1/dory/snapshot, /v1/dory/rewind, /v1/dory/score, /v1/dory/generate,
//       /v1/chat/completions with dory_telemetry & post-</think> verdict_option_logits)

#include "kps/keel/annul_commit.hpp"
#if defined(ANNUL_HAS_CATALYST_ZE) && !defined(ANNUL_HAS_CATALYST_CUDA) && !defined(ANNUL_HAS_CATALYST_AQL)
#include "kps/keel/dory2_ze_engine.hpp"
#define DORY2_HAS_SERVING_PRIMITIVES 1
#elif defined(ANNUL_HAS_CATALYST_AQL) && !defined(ANNUL_HAS_CATALYST_CUDA)
#include "kps/keel/dory2_aql_engine.hpp"
#define DORY2_HAS_SERVING_PRIMITIVES 1
#else
#include "kps/keel/dory2_cuda_engine.hpp"
#endif
#include "kps/keel/biweave_tts_sidecar.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/serve/dory2_batch_scheduler.hpp"
#include "kps/serve/dory2_biweave_http.hpp"
#include "kps/serve/dory2_prefix_cache.hpp"
#include "kps/serve/dory2_voice_http.hpp"
#include "kps/serve/http_edge.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

#if defined(ANNUL_HAS_CATALYST_ZE) && !defined(ANNUL_HAS_CATALYST_CUDA) && !defined(ANNUL_HAS_CATALYST_AQL)
using ActiveDory2Engine = kps::keel::dory2::Dory2ZeEngine;
constexpr const char* kBackendLabel = "catalyst_ze";
#elif defined(ANNUL_HAS_CATALYST_AQL) && !defined(ANNUL_HAS_CATALYST_CUDA)
using ActiveDory2Engine = kps::keel::dory2::Dory2AqlEngine;
constexpr const char* kBackendLabel = "catalyst_aql";
#else
using ActiveDory2Engine = kps::keel::dory2::Dory2CudaEngine;
constexpr const char* kBackendLabel = "catalyst_cuda";
#endif

constexpr int32_t kDoryEndThinkTokenId = 13;  // </think> in Dory 2.0 tokenizer

std::atomic<bool> g_stop_server{false};

void handle_signal(int) noexcept {
  g_stop_server.store(true, std::memory_order_release);
}

std::string json_escape(std::string_view s) {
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

std::string fmt_double(double v) {
  if (!std::isfinite(v)) return "0.0";
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%.9g", v);
  return std::string(buf);
}

std::string fmt_f32_array(const std::vector<float>& vals) {
  std::string out = "[";
  for (size_t i = 0; i < vals.size(); ++i) {
    if (i > 0u) out.push_back(',');
    out += fmt_double(static_cast<double>(vals[i]));
  }
  out.push_back(']');
  return out;
}

std::string fmt_i32_array(const std::vector<int32_t>& vals) {
  std::string out = "[";
  for (size_t i = 0; i < vals.size(); ++i) {
    if (i > 0u) out.push_back(',');
    out += std::to_string(vals[i]);
  }
  out.push_back(']');
  return out;
}

std::string fmt_u64_array(const std::vector<uint64_t>& vals) {
  std::string out = "[";
  for (size_t i = 0; i < vals.size(); ++i) {
    if (i > 0u) out.push_back(',');
    out += std::to_string(vals[i]);
  }
  out.push_back(']');
  return out;
}

// ---------------------------------------------------------------------------
// Minimal Streaming JSON Helpers (for HF tokenizer.json & HTTP request bodies)
// ---------------------------------------------------------------------------

struct MiniJsonCursor {
  std::string_view s;
  size_t i = 0;

  void skip_ws() noexcept {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
  }

  char peek() noexcept {
    skip_ws();
    return (i < s.size()) ? s[i] : '\0';
  }

  bool consume(char ch) noexcept {
    skip_ws();
    if (i < s.size() && s[i] == ch) {
      ++i;
      return true;
    }
    return false;
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
      out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
      out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }

  static bool parse_hex4(std::string_view sv, size_t pos, uint32_t& out) noexcept {
    if (pos + 4u > sv.size()) return false;
    uint32_t v = 0;
    for (size_t k = 0; k < 4u; ++k) {
      char c = sv[pos + k];
      uint32_t d = 0;
      if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
      else return false;
      v = (v << 4u) | d;
    }
    out = v;
    return true;
  }

  bool parse_string(std::string& out) {
    skip_ws();
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size() && s[i] != '"') {
      if (s[i] == '\\') {
        ++i;
        if (i >= s.size()) return false;
        switch (s[i]) {
          case '"': out.push_back('"'); ++i; break;
          case '\\': out.push_back('\\'); ++i; break;
          case '/': out.push_back('/'); ++i; break;
          case 'b': out.push_back('\b'); ++i; break;
          case 'f': out.push_back('\f'); ++i; break;
          case 'n': out.push_back('\n'); ++i; break;
          case 'r': out.push_back('\r'); ++i; break;
          case 't': out.push_back('\t'); ++i; break;
          case 'u': {
            uint32_t cp = 0;
            if (!parse_hex4(s, i + 1u, cp)) return false;
            i += 5u;
            if (cp >= 0xD800u && cp <= 0xDBFFu && i + 6u <= s.size() && s[i] == '\\' && s[i + 1u] == 'u') {
              uint32_t lo = 0;
              if (parse_hex4(s, i + 2u, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                cp = 0x10000u + (((cp - 0xD800u) << 10u) | (lo - 0xDC00u));
                i += 6u;
              }
            }
            append_utf8(out, cp);
            break;
          }
          default: out.push_back(s[i]); ++i; break;
        }
      } else {
        out.push_back(s[i++]);
      }
    }
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    return true;
  }

  bool parse_number(double& out) {
    skip_ws();
    if (i >= s.size()) return false;
    const size_t start = i;
    if (s[i] == '-') ++i;
    while (i < s.size() && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.' ||
                            s[i] == 'e' || s[i] == 'E' || s[i] == '+' || s[i] == '-')) {
      ++i;
    }
    if (i == start) return false;
    std::string tmp(s.substr(start, i - start));
    char* end = nullptr;
    out = std::strtod(tmp.c_str(), &end);
    return end && *end == '\0';
  }

  bool parse_bool(bool& out) {
    const char p = peek();
    if (p == 't' && s.substr(i, 4) == "true") { out = true; i += 4; return true; }
    if (p == 'f' && s.substr(i, 5) == "false") { out = false; i += 5; return true; }
    return false;
  }

  bool parse_string_or_int(std::string& out) {
    const char p = peek();
    if (p == '"') return parse_string(out);
    if (p == 'n' && s.substr(i, 4) == "null") {
      i += 4;
      out.clear();
      return true;
    }
    double d = 0.0;
    if (!parse_number(d)) return false;
    out = std::to_string(static_cast<int64_t>(std::llround(d)));
    return true;
  }

  bool parse_int_array(std::vector<int32_t>& out) {
    out.clear();
    if (!consume('[')) return false;
    if (consume(']')) return true;
    while (true) {
      double v = 0.0;
      if (!parse_number(v)) return false;
      out.push_back(static_cast<int32_t>(std::llround(v)));
      if (consume(']')) return true;
      if (!consume(',')) return false;
    }
  }

  bool skip_value() {
    const char c = peek();
    if (c == '"') {
      std::string dummy;
      return parse_string(dummy);
    }
    if (c == '{') {
      ++i;
      if (consume('}')) return true;
      while (true) {
        std::string k;
        if (!parse_string(k) || !consume(':') || !skip_value()) return false;
        if (consume('}')) return true;
        if (!consume(',')) return false;
      }
    }
    if (c == '[') {
      ++i;
      if (consume(']')) return true;
      while (true) {
        if (!skip_value()) return false;
        if (consume(']')) return true;
        if (!consume(',')) return false;
      }
    }
    if (s.substr(i, 4) == "true") { i += 4; return true; }
    if (s.substr(i, 5) == "false") { i += 5; return true; }
    if (s.substr(i, 4) == "null") { i += 4; return true; }
    double d = 0.0;
    return parse_number(d);
  }
};

// Load Dory 2.0 HF ByteLevel BPE tokenizer.json into kps::keel::TokenizerTable.
bool load_dory2_tokenizer_json(const std::string& path, kps::keel::TokenizerTable& out, std::string& err) {
  kps::keel::dory2::MmapRegion mr;
  if (!mr.open(path, err)) return false;
  MiniJsonCursor cur{std::string_view(reinterpret_cast<const char*>(mr.data()), mr.size()), 0};

  out = kps::keel::TokenizerTable{};
  out.path = path;
  out.model = "gpt2";
  out.pre = "gpt-4o";
  out.bos_id = 1;
  out.eos_id = 11;
  out.pad_id = 11;
  out.unk_id = 0;
  out.bos_known = true;
  out.eos_known = true;
  out.pad_known = true;
  out.unk_known = true;
  out.add_bos = false;
  out.add_bos_known = true;

  if (!cur.consume('{')) {
    err = "tokenizer.json: expected root object";
    return false;
  }

  std::vector<std::pair<uint64_t, std::string>> vocab_entries;
  std::vector<std::pair<uint64_t, bool>> added_specials;
  bool got_vocab = false;

  if (!cur.consume('}')) {
    while (true) {
      std::string key;
      if (!cur.parse_string(key) || !cur.consume(':')) {
        err = "tokenizer.json: malformed root key";
        return false;
      }
      if (key == "added_tokens") {
        if (!cur.consume('[')) return false;
        if (!cur.consume(']')) {
          while (true) {
            if (!cur.consume('{')) return false;
            int64_t id = -1;
            bool sp = false;
            if (!cur.consume('}')) {
              while (true) {
                std::string ak;
                if (!cur.parse_string(ak) || !cur.consume(':')) return false;
                if (ak == "id") {
                  double v = 0;
                  if (!cur.parse_number(v)) return false;
                  id = static_cast<int64_t>(std::llround(v));
                } else if (ak == "special") {
                  if (!cur.parse_bool(sp)) return false;
                } else {
                  if (!cur.skip_value()) return false;
                }
                if (cur.consume('}')) break;
                if (!cur.consume(',')) return false;
              }
            }
            if (id >= 0) added_specials.emplace_back(static_cast<uint64_t>(id), sp);
            if (cur.consume(']')) break;
            if (!cur.consume(',')) return false;
          }
        }
      } else if (key == "model") {
        if (!cur.consume('{')) return false;
        if (!cur.consume('}')) {
          while (true) {
            std::string mk;
            if (!cur.parse_string(mk) || !cur.consume(':')) return false;
            if (mk == "vocab") {
              if (!cur.consume('{')) return false;
              got_vocab = true;
              vocab_entries.reserve(131072u);
              if (!cur.consume('}')) {
                std::string piece;
                double id_v = 0.0;
                while (true) {
                  if (!cur.parse_string(piece) || !cur.consume(':') || !cur.parse_number(id_v)) {
                    err = "tokenizer.json: malformed vocab entry";
                    return false;
                  }
                  vocab_entries.emplace_back(static_cast<uint64_t>(std::llround(id_v)), std::move(piece));
                  if (cur.consume('}')) break;
                  if (!cur.consume(',')) return false;
                }
              }
            } else if (mk == "merges") {
              if (!cur.consume('[')) return false;
              out.bpe_ranks.reserve(300000u);
              int rank = 0;
              if (!cur.consume(']')) {
                std::string a, b, pair;
                while (true) {
                  if (cur.peek() == '[') {
                    (void)cur.consume('[');
                    if (!cur.parse_string(a) || !cur.consume(',') || !cur.parse_string(b) || !cur.consume(']')) {
                      return false;
                    }
                    pair.clear();
                    pair.reserve(a.size() + 1u + b.size());
                    pair.append(a);
                    pair.push_back(' ');
                    pair.append(b);
                    out.bpe_ranks.emplace(std::move(pair), rank++);
                  } else {
                    if (!cur.parse_string(pair)) return false;
                    out.bpe_ranks.emplace(std::move(pair), rank++);
                  }
                  if (cur.consume(']')) break;
                  if (!cur.consume(',')) return false;
                }
              }
              out.n_merges = static_cast<uint64_t>(out.bpe_ranks.size());
            } else {
              if (!cur.skip_value()) return false;
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) return false;
          }
        }
      } else {
        if (!cur.skip_value()) return false;
      }
      if (cur.consume('}')) break;
      if (!cur.consume(',')) return false;
    }
  }

  if (!got_vocab || vocab_entries.empty()) {
    err = "tokenizer.json: missing model.vocab";
    return false;
  }
  uint64_t max_id = 0;
  for (const auto& [id, _] : vocab_entries) max_id = std::max(max_id, id);
  out.vocab = max_id + 1u;
  out.tokens.assign(static_cast<size_t>(out.vocab), std::string());
  out.token_types.assign(static_cast<size_t>(out.vocab), static_cast<uint8_t>(kps::keel::TokenType::Normal));
  for (auto& [id, piece] : vocab_entries) out.tokens[static_cast<size_t>(id)] = std::move(piece);
  for (const auto& [id, sp] : added_specials) {
    if (id < out.vocab) {
      out.token_types[static_cast<size_t>(id)] = static_cast<uint8_t>(
          sp ? kps::keel::TokenType::Control : kps::keel::TokenType::UserDefined);
    }
  }
  out.loaded = true;
  kps::keel::finalize_tokenizer_table(&out);
  out.eog_ids.insert(2u);   // </s>
  out.eog_ids.insert(11u);  // eos / pad
  return true;
}

// ---------------------------------------------------------------------------
// Minimal Sampling, Request Parsing & Telemetry Formatting Helpers
// ---------------------------------------------------------------------------

int32_t sample_logits(const std::vector<float>& logits, double temperature, double top_p, std::mt19937_64& rng) {
  if (temperature <= 0.0) {
    return kps::keel::dory2::lm_head_argmax(logits);
  }
  const float inv_t = static_cast<float>(1.0 / temperature);
  float mx = -1e38f;
  for (float v : logits) mx = std::max(mx, v);
  std::vector<std::pair<float, int32_t>> probs;
  probs.reserve(logits.size());
  double sum = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    const float p = std::exp((logits[i] - mx) * inv_t);
    if (p > 1e-12f) {
      probs.emplace_back(p, static_cast<int32_t>(i));
      sum += p;
    }
  }
  if (probs.empty()) return kps::keel::dory2::lm_head_argmax(logits);
  if (top_p > 0.0 && top_p < 1.0) {
    std::sort(probs.begin(), probs.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    double cum = 0.0;
    size_t keep = probs.size();
    for (size_t i = 0; i < probs.size(); ++i) {
      cum += probs[i].first / sum;
      if (cum >= top_p) {
        keep = i + 1u;
        break;
      }
    }
    probs.resize(keep);
  }
  double wsum = 0.0;
  for (const auto& kv : probs) wsum += kv.first;
  std::uniform_real_distribution<double> dist(0.0, wsum);
  double r = dist(rng);
  for (const auto& kv : probs) {
    r -= kv.first;
    if (r <= 0.0) return kv.second;
  }
  return probs.back().second;
}

bool parse_i32(std::string_view s, int32_t& out) {
  if (s.empty()) return false;
  std::string tmp(s);
  errno = 0;
  char* end = nullptr;
  const long long v = std::strtoll(tmp.c_str(), &end, 10);
  if (errno == ERANGE || !end || *end != '\0') return false;
  if (v < static_cast<long long>(std::numeric_limits<int32_t>::min()) ||
      v > static_cast<long long>(std::numeric_limits<int32_t>::max())) {
    return false;
  }
  out = static_cast<int32_t>(v);
  return true;
}

std::vector<int32_t> parse_token_csv(std::string_view s) {
  std::vector<int32_t> out;
  size_t pos = 0;
  while (pos < s.size()) {
    size_t sep = s.find_first_of(", \t\n\r", pos);
    if (sep == std::string_view::npos) sep = s.size();
    if (sep > pos) {
      int32_t v = 0;
      if (parse_i32(s.substr(pos, sep - pos), v)) out.push_back(v);
    }
    pos = sep + 1u;
  }
  return out;
}

bool load_token_sequences_file(const std::string& path, std::vector<std::vector<int32_t>>& out, std::string& err) {
  std::ifstream ifs(path);
  if (!ifs) {
    err = "cannot open tokens file: " + path;
    return false;
  }
  std::string line;
  while (std::getline(ifs, line)) {
    auto seq = parse_token_csv(line);
    if (!seq.empty()) out.push_back(std::move(seq));
  }
  if (out.empty()) {
    err = "tokens file contains no tokens: " + path;
    return false;
  }
  return true;
}

struct DoryApiRequest {
  std::string prompt;
  std::vector<int32_t> tokens;
  bool has_tokens = false;
  kps::serve::dory2::Dory2MultimodalRequest multimodal;
  int32_t slot = 0;
  bool has_slot = false;
  int32_t max_tokens = 128;
  double temperature = 0.0;
  double top_p = 1.0;
  int32_t loops = 0;  // 0 => default
  bool enable_thinking = false;
  std::vector<int32_t> option_token_ids;
  bool compute_z3_full = false;
  bool return_hidden = false;
  bool allow_prefix_reuse = true;
  std::string snapshot_id;
  std::string save_snapshot_id;
  std::optional<bool> reset;
  kps::serve::dory2::Dory2ChatAudioOutputSpec audio_out;

  [[nodiscard]] bool has_multimodal() const noexcept { return multimodal.has_multimodal(); }
};

bool parse_dory_request(
    std::string_view body,
    bool is_chat,
    const kps::serve::dory2::Dory2MultimodalParseOptions& mm_opts,
    DoryApiRequest& out,
    std::string& err) {
  err.clear();
  MiniJsonCursor cur{body, 0};
  if (!cur.consume('{')) {
    err = "malformed JSON request body";
    return false;
  }
  if (cur.consume('}')) return true;
  std::string_view messages_raw;
  bool saw_messages = false;
  while (true) {
    std::string k;
    if (!cur.parse_string(k) || !cur.consume(':')) {
      err = "malformed JSON request body";
      return false;
    }
    if (k == "prompt") {
      if (!cur.parse_string(out.prompt)) { err = "invalid prompt"; return false; }
    } else if (k == "tokens" || k == "prompt_tokens") {
      if (!cur.parse_int_array(out.tokens)) { err = "invalid tokens array"; return false; }
      out.has_tokens = true;
    } else if (k == "option_token_ids") {
      if (!cur.parse_int_array(out.option_token_ids)) { err = "invalid option_token_ids"; return false; }
    } else if (k == "snapshot_id") {
      if (!cur.parse_string_or_int(out.snapshot_id)) { err = "invalid snapshot_id"; return false; }
    } else if (k == "save_snapshot_id") {
      if (!cur.parse_string_or_int(out.save_snapshot_id)) { err = "invalid save_snapshot_id"; return false; }
    } else if (k == "slot") {
      double v = 0.0;
      if (!cur.parse_number(v)) { err = "invalid slot"; return false; }
      out.slot = static_cast<int32_t>(std::llround(v));
      out.has_slot = true;
    } else if (k == "reset") {
      bool b = false;
      if (!cur.parse_bool(b)) { err = "invalid reset"; return false; }
      out.reset = b;
    } else if (k == "compute_z3_full") {
      if (!cur.parse_bool(out.compute_z3_full)) { err = "invalid compute_z3_full"; return false; }
    } else if (k == "return_hidden") {
      if (!cur.parse_bool(out.return_hidden)) { err = "invalid return_hidden"; return false; }
    } else if (k == "allow_prefix_reuse") {
      if (!cur.parse_bool(out.allow_prefix_reuse)) { err = "invalid allow_prefix_reuse"; return false; }
    } else if (k == "messages") {
      saw_messages = true;
      cur.skip_ws();
      if (cur.i >= body.size() || body[cur.i] != '[') {
        err = "messages must be a JSON array";
        return false;
      }
      const size_t msg_start = cur.i;
      if (!cur.skip_value()) {
        err = "malformed messages array";
        return false;
      }
      messages_raw = body.substr(msg_start, cur.i - msg_start);
    } else if (k == "enable_thinking") {
      if (!cur.parse_bool(out.enable_thinking)) { err = "invalid enable_thinking"; return false; }
    } else if (k == "chat_template_kwargs") {
      if (!cur.consume('{')) { err = "invalid chat_template_kwargs"; return false; }
      if (!cur.consume('}')) {
        while (true) {
          std::string tk;
          if (!cur.parse_string(tk) || !cur.consume(':')) { err = "invalid chat_template_kwargs"; return false; }
          if (tk == "enable_thinking") {
            if (!cur.parse_bool(out.enable_thinking)) { err = "invalid enable_thinking"; return false; }
          } else {
            if (!cur.skip_value()) { err = "invalid chat_template_kwargs"; return false; }
          }
          if (cur.consume('}')) break;
          if (!cur.consume(',')) { err = "invalid chat_template_kwargs"; return false; }
        }
      }
    } else if (k == "max_tokens" || k == "max_completion_tokens") {
      double v = 0;
      if (!cur.parse_number(v)) { err = "invalid max_tokens"; return false; }
      out.max_tokens = std::max<int32_t>(1, static_cast<int32_t>(std::llround(v)));
    } else if (k == "temperature") {
      if (!cur.parse_number(out.temperature)) { err = "invalid temperature"; return false; }
    } else if (k == "top_p") {
      if (!cur.parse_number(out.top_p)) { err = "invalid top_p"; return false; }
    } else if (k == "loops" || k == "recurrent_loops") {
      double v = 0;
      if (!cur.parse_number(v)) { err = "invalid loops"; return false; }
      out.loops = static_cast<int32_t>(std::llround(v));
    } else if (k == "modalities") {
      cur.skip_ws();
      if (cur.i < body.size() && body.substr(cur.i, 4) == "null") {
        cur.i += 4;
      } else {
        const size_t mod_start = cur.i;
        if (!cur.skip_value()) { err = "invalid modalities"; return false; }
        const std::string_view mod_raw = body.substr(mod_start, cur.i - mod_start);
        if (!kps::serve::dory2::parse_chat_modalities_json(mod_raw, out.audio_out.want_audio, err)) {
          return false;
        }
      }
    } else if (k == "audio") {
      cur.skip_ws();
      if (cur.i < body.size() && body.substr(cur.i, 4) == "null") {
        cur.i += 4;
      } else {
        const size_t aud_start = cur.i;
        if (!cur.skip_value()) { err = "invalid audio"; return false; }
        const std::string_view aud_raw = body.substr(aud_start, cur.i - aud_start);
        if (!kps::serve::dory2::parse_chat_audio_output_json(aud_raw, out.audio_out, err)) {
          return false;
        }
      }
    } else {
      if (!cur.skip_value()) { err = "malformed JSON request body"; return false; }
    }
    if (cur.consume('}')) break;
    if (!cur.consume(',')) { err = "malformed JSON request body"; return false; }
  }
  if ((is_chat || saw_messages) && !out.has_tokens && !messages_raw.empty()) {
    if (!kps::serve::dory2::parse_dory2_chat_messages_json(
            messages_raw, out.enable_thinking, mm_opts, out.prompt, out.multimodal, err)) {
      return false;
    }
  }
  return true;
}

template <typename EngineT>
concept HasDory2TelemetryForward = requires(
    EngineT& e,
    int32_t slot,
    std::span<const int32_t> tokens,
    int32_t loops,
    std::span<const int32_t> opts,
    bool z3,
    std::vector<float>* logits,
    kps::keel::dory2::DoryTelemetryResult* tel,
    std::string& err) {
  { e.forward_tokens_with_telemetry(slot, tokens, loops, opts, z3, logits, tel, err) }
      -> std::convertible_to<bool>;
};

template <typename TelemetryT>
std::string format_telemetry_json(const TelemetryT& tel) {
  std::ostringstream oss;
  if (tel.valid) {
    oss << "{\"telemetry_available\":true,\"loops\":" << tel.loops
        << ",\"loop_delta_norm\":" << fmt_double(tel.loop_delta_norm)
        << ",\"cos_s3_s4\":" << fmt_double(tel.cos_s3_s4);
  } else {
    oss << "{\"telemetry_available\":false,\"loops\":" << tel.loops
        << ",\"loop_delta_norm\":null,\"cos_s3_s4\":null";
  }
  oss << ",\"option_token_ids\":" << fmt_i32_array(tel.option_token_ids)
      << ",\"z4_options\":" << fmt_f32_array(tel.z4_options);
  if (tel.has_z3_full) {
    oss << ",\"z3_full_options\":" << fmt_f32_array(tel.z3_full_options);
  }
  if constexpr (requires { tel.h_final.empty(); }) {
    if (!tel.h_final.empty()) {
      oss << ",\"h_final\":" << fmt_f32_array(tel.h_final);
    }
  }
  oss << "}";
  return oss.str();
}

// ---------------------------------------------------------------------------
// Minimal Clean-Room POSIX HTTP/1.1 Server Loop composing kps::serve::parse_http_request
// & kps::serve::format_http_response (supports OpenAI + /v1/dory/* endpoints).
// ---------------------------------------------------------------------------

bool send_all_fd(int fd, std::string_view data) {
  size_t off = 0;
  while (off < data.size()) {
#ifdef MSG_NOSIGNAL
    const int flags = MSG_NOSIGNAL;
#else
    const int flags = 0;
#endif
    const ssize_t n = ::send(fd, data.data() + off, data.size() - off, flags);
    if (n > 0) {
      off += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
}

bool read_http_request_fd(int fd, size_t max_body_bytes, std::string& raw) {
  raw.clear();
  char buf[4096];
  size_t hdr_end = std::string::npos;
  size_t content_length = 0;
  bool has_cl = false;
  bool is_chunked = false;

  while (true) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n > 0) {
      raw.append(buf, static_cast<size_t>(n));
    } else if (n == 0) {
      break;
    } else {
      if (errno == EINTR) continue;
      return false;
    }

    if (hdr_end == std::string::npos) {
      const size_t pos = raw.find("\r\n\r\n");
      if (pos != std::string::npos) {
        hdr_end = pos + 4u;
        std::string hdr_lower = raw.substr(0, pos);
        for (char& c : hdr_lower) {
          if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        const size_t cl_pos = hdr_lower.find("\r\ncontent-length:");
        if (cl_pos != std::string::npos) {
          size_t v0 = cl_pos + 17u;
          while (v0 < hdr_lower.size() && (hdr_lower[v0] == ' ' || hdr_lower[v0] == '\t')) ++v0;
          size_t v1 = hdr_lower.find("\r\n", v0);
          if (v1 == std::string::npos) v1 = hdr_lower.size();
          const std::string cl_str = hdr_lower.substr(v0, v1 - v0);
          errno = 0;
          char* endp = nullptr;
          const unsigned long long parsed_cl = std::strtoull(cl_str.c_str(), &endp, 10);
          if (errno == ERANGE || endp == cl_str.c_str() || parsed_cl > max_body_bytes) {
            return false;
          }
          content_length = static_cast<size_t>(parsed_cl);
          has_cl = true;
        }
        if (hdr_lower.find("\r\ntransfer-encoding:") != std::string::npos &&
            hdr_lower.find("chunked") != std::string::npos) {
          is_chunked = true;
        }
      } else if (raw.size() > 65536u) {
        return false;
      }
    }

    if (hdr_end != std::string::npos) {
      if (raw.size() - hdr_end > max_body_bytes + 65536u) return false;
      if (has_cl) {
        if (raw.size() >= hdr_end + content_length) break;
      } else if (is_chunked) {
        if (raw.find("\r\n0\r\n\r\n", hdr_end - 2u) != std::string::npos) break;
      } else {
        break;
      }
    }
  }
  return !raw.empty();
}

struct CliOptions {
  kps::keel::dory2::EngineOptions eng;
  bool parity_check = false;
  bool bench = false;
  bool serve = false;
  bool show_help = false;
  bool hessian_linear_depth_weighting = false;
  bool user_set_chunk = false;
  bool user_set_bench_prefill = false;
  bool user_set_bench_decode = false;
  bool prefix_cache_enabled = true;
  std::string tokenizer_path;
  std::string dump_logits_path;
  std::string eval_kld_path;
  std::string collect_hessians_dir;
  std::string tokens_csv;
  std::string tokens_file;
  std::string host = "127.0.0.1";
  uint16_t port = 8190;
  std::string alias = "dory2-4b";
  int32_t bench_prefill = 256;
  int32_t bench_decode = 64;
  int32_t bench_batch = 0;
  int32_t bench_prefix = 192;
  int32_t http_threads = 0;
  int64_t batch_wait_us = -1;
  int32_t prefix_cache_min_tokens = 16;
  int32_t prefix_cache_max_snapshots = 8;
  std::string biweave_vision_trunk_path;
  std::string biweave_vision_proj_path;
  std::string biweave_audio_trunk_path;
  std::string biweave_audio_proj_path;
  std::string ast_model_dir;
  std::string media_root;
  int32_t vision_max_tokens = 1024;
  bool grounded_visual_facts = false;
  bool auto_roi_crop = false;
  bool grounded_audio_facts = false;
  std::string biweave_tts_url;
  kps::keel::biweave_tts::BiweaveTtsBackend biweave_tts_backend =
      kps::keel::biweave_tts::BiweaveTtsBackend::Qwen3Tts12Hz;
  int32_t biweave_tts_timeout_ms = 15000;
};

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " (--hsaco <dory2_gfx1151.hsaco> | --zebin <dory2_bmg_g31.zebin> | --cubin <dory2_sm80.cubin>) "
      << "(--model <dir> | --gguf <file> | --weights-f32-dir <dir>) [options]\n"
      << "  --model <dir>                      BF16 safetensors directory (config.json + tokenizer.json)\n"
      << "  --gguf <path>                      Native FTQ2 / Q8_0 / Q6_K / BF16 GGUF model\n"
      << "  --tokenizer <path>                 Explicit HF tokenizer.json path (auto-probes <gguf_dir>/tokenizer.json)\n"
      << "  --weights-f32-dir <dir>            Per-tensor .f32 weights directory\n"
      << "  --stock-fallback <dir>             BF16 safetensors fallback for missing .f32 tensors\n"
      << "  --hsaco <path>                     Compiled gfx1151/gfx1201 .hsaco module (Catalyst-AQL)\n"
      << "  --zebin <path>                     Compiled bmg-g31 .zebin module (Catalyst-ZE)\n"
      << "  --ze-pci-bdf <bdf>                 Strict PCI BDF card selector for Catalyst-ZE (e.g. 0000:8a:00.0)\n"
      << "  --cubin <path>                     Compiled sm_80 .cubin module (Catalyst-CUDA)\n"
      << "  --loops <1..4>                     ELR recurrent loop budget (default: 4)\n"
      << "  --max-vram-mib <N>                 Hard VRAM/UMA ceiling in MiB\n"
      << "  --slots <N>                        Concurrent KV/GDP slots (default: 1)\n"
      << "  --ctx <N>                          Max context length per slot (default: 4096)\n"
      << "  --chunk <N>, --max-chunk <N>       Prefill chunk size (default: 256; auto >=2048 when slots>=8)\n"
      << "  --device-ordinal <N>               GPU device ordinal (default: 0)\n"
      << "  --tokens <id,id,...>               Explicit token IDs for parity/dump/hessians\n"
      << "  --tokens-file <path>               Lines of token IDs for multi-seq D2L2 dump/hessians\n"
      << "  --parity-check                     Verify GPU logits vs host FP32 oracle\n"
      << "  --bench                            Measure single-slot prefill & decode tok/s + VRAM\n"
      << "  --bench-batch <B>, --bench-c32     Measure C=1 cold/prefix + C=B batched decision & decode throughput\n"
      << "  --bench-prefix <N>                 Shared prefix tokens for --bench-batch (default: 192)\n"
      << "  --bench-prefill <N>                Prefill tokens (--bench default: 256; --bench-batch delta default: 64)\n"
      << "  --bench-decode <N>                 Decode tokens (--bench default: 64; --bench-batch default: 16)\n"
      << "  --dump-logits <path>               Dump per-token logits binary (D2L2 for --tokens-file, D2LG for --tokens)\n"
      << "  --eval-kld <ref_logits.bin>        Compute mean KLD, Top-1 match %, delta-PPL vs ref\n"
      << "  --collect-hessians <out_dir>       Accumulate per-matrix diag + block-128 Hessians\n"
      << "  --hessian-depth-weighting <m>      uniform | linear (default: uniform)\n"
      << "  --serve                            Start concurrent HTTP OpenAI + Dory API server\n"
      << "  --host <ip>                        Listen host (default: 127.0.0.1)\n"
      << "  --port <port>                      Listen port (default: 8190)\n"
      << "  --alias <name>                     Served model ID (default: dory2-4b)\n"
      << "  --http-threads <N>                 Concurrent HTTP worker threads (default: min(64, max(8, slots*2)))\n"
      << "  --batch-wait-us <N>                Score micro-batch coalesce window in us (default: 1000 if slots>1 else 0)\n"
      << "  --prefix-cache-min-tokens <N>      Min shared prefix length for reuse (default: 16)\n"
      << "  --prefix-cache-max-snapshots <N>   Max auto-captured shared-prefix snapshots (default: 8)\n"
      << "  --no-prefix-cache                  Disable automatic prompt-prefix cache\n"
      << "  --biweave-vision-trunk <path>      Biweave Qwen4 ViT safetensors trunk\n"
      << "  --biweave-vision-proj <path>       Biweave Dory2 H=3072 vision_proj safetensors\n"
      << "  --biweave-audio-trunk <path>       Biweave Qwen3-ASR 12.5 Hz AuT safetensors trunk\n"
      << "  --biweave-audio-proj <path>        Biweave Dory2 H=3072 audio_proj safetensors\n"
      << "  --ast-model <dir>                  AstAudioTagger 527-class environmental audio specialist dir\n"
      << "  --media-root <dir>                 Allowed root directory for O_NOFOLLOW local media ingest (disabled if unset)\n"
      << "  --vision-max-tokens <N>            Max merged vision tokens per image/frame (default: 1024)\n"
      << "  --grounded-visual-facts            Emit grounded visual determinist header (color/shape/OCR/ROI/tier)\n"
      << "  --auto-roi-crop                    Auto-crop sparse non-primitive image canvases to tight ROI\n"
      << "  --grounded-audio-facts             Emit grounded audio determinist header (VAD/prosody/route/splits)\n"
      << "  --biweave-tts-url <url>            Loopback-only Track-3 TTS sidecar URL (127.0.0.1 / localhost / [::1])\n"
      << "  --biweave-tts-backend <name>       Track-3 TTS backend profile: qwen3_tts_12hz | voxcpm2 (default: qwen3_tts_12hz)\n"
      << "  --biweave-tts-timeout-ms <N>       Track-3 TTS sidecar HTTP timeout in ms (default: 15000)\n"
      << "  --version                          Print build commit and exit\n"
      << "  -h, --help                         Show help\n";
}

bool parse_cli(int argc, char** argv, CliOptions& opts, std::string& err) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view a(argv[i]);
    auto need = [&]() -> std::string_view {
      if (i + 1 >= argc) {
        err = "missing value for " + std::string(a);
        return {};
      }
      return std::string_view(argv[++i]);
    };
    if (a == "-h" || a == "--help") { opts.show_help = true; return true; }
    else if (a == "--model") opts.eng.model_dir = std::string(need());
    else if (a == "--gguf") opts.eng.gguf_path = std::string(need());
    else if (a == "--tokenizer") opts.tokenizer_path = std::string(need());
    else if (a == "--weights-f32-dir") opts.eng.weights_f32_dir = std::string(need());
    else if (a == "--stock-fallback") opts.eng.stock_fallback = std::string(need());
    else if (a == "--hsaco") {
#if defined(ANNUL_HAS_CATALYST_ZE) && !defined(ANNUL_HAS_CATALYST_CUDA) && !defined(ANNUL_HAS_CATALYST_AQL)
      opts.eng.hsaco_path = std::string(need());
#elif defined(ANNUL_HAS_CATALYST_AQL) && !defined(ANNUL_HAS_CATALYST_CUDA)
      opts.eng.hsaco_path = std::string(need());
#else
      opts.eng.cubin_path = std::string(need());
#endif
    } else if (a == "--zebin") {
#if defined(ANNUL_HAS_CATALYST_ZE) && !defined(ANNUL_HAS_CATALYST_CUDA) && !defined(ANNUL_HAS_CATALYST_AQL)
      opts.eng.zebin_path = std::string(need());
#else
      (void)need();
#endif
    } else if (a == "--ze-pci-bdf") {
#if defined(ANNUL_HAS_CATALYST_ZE) && !defined(ANNUL_HAS_CATALYST_CUDA) && !defined(ANNUL_HAS_CATALYST_AQL)
      opts.eng.pci_bdf = std::string(need());
#else
      (void)need();
#endif
    } else if (a == "--cubin") {
      opts.eng.cubin_path = std::string(need());
    } else if (a == "--loops") {
      if (!parse_i32(need(), opts.eng.default_loops)) { err = "invalid --loops"; return false; }
    } else if (a == "--max-vram-mib") {
      int32_t v = 0;
      if (!parse_i32(need(), v) || v < 512) { err = "invalid --max-vram-mib"; return false; }
      opts.eng.max_vram_mib = static_cast<size_t>(v);
    } else if (a == "--slots") {
      if (!parse_i32(need(), opts.eng.num_slots) || opts.eng.num_slots < 1) { err = "invalid --slots"; return false; }
    } else if (a == "--ctx") {
      if (!parse_i32(need(), opts.eng.max_ctx) || opts.eng.max_ctx < 16) { err = "invalid --ctx"; return false; }
    } else if (a == "--chunk" || a == "--max-chunk") {
      if (!parse_i32(need(), opts.eng.max_chunk) || opts.eng.max_chunk < 1) { err = "invalid --chunk"; return false; }
      opts.user_set_chunk = true;
    } else if (a == "--device-ordinal") {
      if (!parse_i32(need(), opts.eng.device_ordinal) || opts.eng.device_ordinal < 0) {
        err = "invalid --device-ordinal";
        return false;
      }
    } else if (a == "--tokens") opts.tokens_csv = std::string(need());
    else if (a == "--tokens-file") opts.tokens_file = std::string(need());
    else if (a == "--parity-check") opts.parity_check = true;
    else if (a == "--bench") opts.bench = true;
    else if (a == "--bench-c32") opts.bench_batch = 32;
    else if (a == "--bench-batch") {
      if (!parse_i32(need(), opts.bench_batch) || opts.bench_batch < 1) { err = "invalid --bench-batch"; return false; }
    } else if (a == "--bench-prefix") {
      if (!parse_i32(need(), opts.bench_prefix) || opts.bench_prefix < 0) { err = "invalid --bench-prefix"; return false; }
    } else if (a == "--bench-prefill") {
      if (!parse_i32(need(), opts.bench_prefill) || opts.bench_prefill < 1) { err = "invalid --bench-prefill"; return false; }
      opts.user_set_bench_prefill = true;
    } else if (a == "--bench-decode") {
      if (!parse_i32(need(), opts.bench_decode) || opts.bench_decode < 1) { err = "invalid --bench-decode"; return false; }
      opts.user_set_bench_decode = true;
    } else if (a == "--dump-logits") opts.dump_logits_path = std::string(need());
    else if (a == "--eval-kld") opts.eval_kld_path = std::string(need());
    else if (a == "--collect-hessians") opts.collect_hessians_dir = std::string(need());
    else if (a == "--hessian-depth-weighting") {
      const std::string_view m = need();
      if (m == "uniform") opts.hessian_linear_depth_weighting = false;
      else if (m == "linear") opts.hessian_linear_depth_weighting = true;
      else { err = "invalid --hessian-depth-weighting (expected uniform or linear)"; return false; }
    } else if (a == "--serve") opts.serve = true;
    else if (a == "--host") opts.host = std::string(need());
    else if (a == "--port") {
      int32_t v = 0;
      if (!parse_i32(need(), v) || v < 0 || v > 65535) { err = "invalid --port"; return false; }
      opts.port = static_cast<uint16_t>(v);
    } else if (a == "--alias") opts.alias = std::string(need());
    else if (a == "--http-threads") {
      if (!parse_i32(need(), opts.http_threads) || opts.http_threads < 1) { err = "invalid --http-threads"; return false; }
    } else if (a == "--batch-wait-us") {
      int32_t v = 0;
      if (!parse_i32(need(), v) || v < 0) { err = "invalid --batch-wait-us"; return false; }
      opts.batch_wait_us = static_cast<int64_t>(v);
    } else if (a == "--prefix-cache-min-tokens") {
      if (!parse_i32(need(), opts.prefix_cache_min_tokens) || opts.prefix_cache_min_tokens < 0) {
        err = "invalid --prefix-cache-min-tokens";
        return false;
      }
    } else if (a == "--prefix-cache-max-snapshots") {
      if (!parse_i32(need(), opts.prefix_cache_max_snapshots) || opts.prefix_cache_max_snapshots < 0) {
        err = "invalid --prefix-cache-max-snapshots";
        return false;
      }
    } else if (a == "--no-prefix-cache") {
      opts.prefix_cache_enabled = false;
    } else if (a == "--biweave-vision-trunk") {
      opts.biweave_vision_trunk_path = std::string(need());
    } else if (a == "--biweave-vision-proj") {
      opts.biweave_vision_proj_path = std::string(need());
    } else if (a == "--biweave-audio-trunk") {
      opts.biweave_audio_trunk_path = std::string(need());
    } else if (a == "--biweave-audio-proj") {
      opts.biweave_audio_proj_path = std::string(need());
    } else if (a == "--ast-model") {
      opts.ast_model_dir = std::string(need());
    } else if (a == "--media-root") {
      opts.media_root = std::string(need());
    } else if (a == "--vision-max-tokens") {
      if (!parse_i32(need(), opts.vision_max_tokens) || opts.vision_max_tokens < 1) {
        err = "invalid --vision-max-tokens";
        return false;
      }
    } else if (a == "--grounded-visual-facts") {
      opts.grounded_visual_facts = true;
    } else if (a == "--auto-roi-crop") {
      opts.auto_roi_crop = true;
    } else if (a == "--grounded-audio-facts") {
      opts.grounded_audio_facts = true;
    } else if (a == "--biweave-tts-url") {
      opts.biweave_tts_url = std::string(need());
    } else if (a == "--biweave-tts-backend") {
      const std::string_view b = need();
      if (!kps::keel::biweave_tts::parse_biweave_tts_backend(b, opts.biweave_tts_backend)) {
        err = "invalid --biweave-tts-backend (expected qwen3_tts_12hz or voxcpm2)";
        return false;
      }
    } else if (a == "--biweave-tts-timeout-ms") {
      if (!parse_i32(need(), opts.biweave_tts_timeout_ms) || opts.biweave_tts_timeout_ms < 500) {
        err = "invalid --biweave-tts-timeout-ms";
        return false;
      }
    } else {
      err = "unknown option: " + std::string(a);
      return false;
    }
    if (!err.empty()) return false;
  }
  if (!opts.biweave_vision_trunk_path.empty() != !opts.biweave_vision_proj_path.empty()) {
    err = "--biweave-vision-trunk and --biweave-vision-proj must be provided together";
    return false;
  }
  if (!opts.biweave_audio_trunk_path.empty() != !opts.biweave_audio_proj_path.empty()) {
    err = "--biweave-audio-trunk and --biweave-audio-proj must be provided together";
    return false;
  }
  if (!opts.biweave_tts_url.empty()) {
    kps::keel::biweave_tts::ParsedLoopbackUrl parsed_tts{};
    if (!kps::keel::biweave_tts::parse_and_validate_loopback_tts_url(
            opts.biweave_tts_url, parsed_tts, err)) {
      return false;
    }
  }
  return true;
}

int32_t compute_auto_max_chunk(const CliOptions& opts) noexcept {
  if (opts.user_set_chunk || opts.eng.num_slots < 8) {
    return opts.eng.max_chunk;
  }
  const int32_t desired = std::max<int32_t>(opts.eng.max_chunk, 2048);
  // Estimate baseline weights + per-slot KV/GDP footprint so auto-bump never breaches max_vram_mib.
  const double weights_est_mib = opts.eng.gguf_path.empty() ? 5200.0 : 3200.0;
  const double per_slot_mib = 50.0 + (static_cast<double>(opts.eng.max_ctx) * 0.06);
  const double base_mib = weights_est_mib + static_cast<double>(opts.eng.num_slots) * per_slot_mib;
  const double cap_mib = static_cast<double>(opts.eng.max_vram_mib);
  const double headroom_mib = std::max(0.0, cap_mib - base_mib);
  // Conservative ~384 KiB scratch per chunk token.
  const int32_t safe_chunk = static_cast<int32_t>((headroom_mib * 1024.0) / 384.0);
  if (safe_chunk <= opts.eng.max_chunk) return opts.eng.max_chunk;
  return std::min(desired, safe_chunk);
}

}  // namespace

int main(int argc, char** argv) {
  if (kps::keel::said_version(argc, argv, "annul_dory2_serve")) return 0;

  CliOptions opts;
  std::string err;
  if (!parse_cli(argc, argv, opts, err)) {
    std::cerr << "annul_dory2_serve: " << err << "\n";
    print_usage(argv[0]);
    return 2;
  }
  if (opts.show_help) {
    print_usage(argv[0]);
    return 0;
  }

  if (opts.bench_batch > 0 && opts.eng.num_slots < opts.bench_batch) {
    opts.eng.num_slots = opts.bench_batch;
  }
  opts.eng.max_chunk = compute_auto_max_chunk(opts);

  if (!opts.media_root.empty()) {
    std::error_code ec;
    const auto canon = std::filesystem::canonical(opts.media_root, ec);
    if (ec || !std::filesystem::is_directory(canon)) {
      std::cerr << "annul_dory2_serve: --media-root is not an accessible directory: " << opts.media_root << "\n";
      return 2;
    }
    opts.media_root = canon.string();
  }

  ActiveDory2Engine engine;
  const auto t0 = std::chrono::steady_clock::now();
  if (!engine.load(opts.eng, err)) {
    std::cerr << "annul_dory2_serve: load failed: " << err << "\n";
    return 1;
  }
  if (!opts.biweave_vision_trunk_path.empty()) {
    if (!engine.load_biweave_vision_model(
            opts.biweave_vision_trunk_path, opts.biweave_vision_proj_path,
            opts.vision_max_tokens, err)) {
      std::cerr << "annul_dory2_serve: Biweave vision load failed: " << err << "\n";
      return 1;
    }
  }
  if (!opts.biweave_audio_trunk_path.empty()) {
    if (!engine.load_biweave_audio_model(
            opts.biweave_audio_trunk_path, opts.biweave_audio_proj_path, err)) {
      std::cerr << "annul_dory2_serve: Biweave audio load failed: " << err << "\n";
      return 1;
    }
  }
  if (!opts.ast_model_dir.empty()) {
    if (!engine.load_ast_audio_tagger(opts.ast_model_dir, err)) {
      std::cerr << "annul_dory2_serve: AstAudioTagger load failed: " << err << "\n";
      return 1;
    }
  }
  kps::keel::biweave_tts::BiweaveTtsSidecarClient tts_client;
  if (!opts.biweave_tts_url.empty()) {
    if (!tts_client.configure(
            opts.biweave_tts_url, opts.biweave_tts_backend,
            static_cast<uint32_t>(opts.biweave_tts_timeout_ms), err)) {
      std::cerr << "annul_dory2_serve: Biweave TTS sidecar config failed: " << err << "\n";
      return 2;
    }
  }
  const double load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf(
      "DORY2_LOADED backend=%s device=\"%s\" load_sec=%.2f tracked_vram_mib=%.1f "
      "(weights=%.1f kv=%.1f gdp=%.1f scratch=%.1f) driver_delta_mib=%.1f cap_mib=%zu "
      "slots=%d max_chunk=%d loops=%d biweave_vision_ready=%d biweave_audio_ready=%d ast_ready=%d biweave_tts_ready=%d\n",
      kBackendLabel,
      engine.device_name().c_str(),
      load_sec,
      static_cast<double>(engine.tracked_vram_bytes()) / (1024.0 * 1024.0),
      static_cast<double>(engine.weights_vram_bytes()) / (1024.0 * 1024.0),
      static_cast<double>(engine.kv_vram_bytes()) / (1024.0 * 1024.0),
      static_cast<double>(engine.gdp_vram_bytes()) / (1024.0 * 1024.0),
      static_cast<double>(engine.scratch_vram_bytes()) / (1024.0 * 1024.0),
      static_cast<double>(engine.driver_vram_delta_bytes()) / (1024.0 * 1024.0),
      opts.eng.max_vram_mib,
      opts.eng.num_slots,
      opts.eng.max_chunk,
      opts.eng.default_loops,
      engine.has_vision() ? 1 : 0,
      engine.has_audio() ? 1 : 0,
      engine.has_ast_tagger() ? 1 : 0,
      tts_client.is_configured() ? 1 : 0);
  std::fflush(stdout);

  // 1. --parity-check
  if (opts.parity_check) {
    std::vector<std::vector<int32_t>> suites;
    if (!opts.tokens_csv.empty()) {
      suites.push_back(parse_token_csv(opts.tokens_csv));
    } else {
      suites.push_back({1, 11});
      suites.push_back({1, 100, 200, 300, 11});
    }
    bool all_ok = true;
    for (size_t s = 0; s < suites.size(); ++s) {
      std::vector<kps::keel::dory2::ParityPositionStats> stats;
      if (!engine.run_parity_check(suites[s], opts.eng.default_loops, stats, err)) {
        std::cerr << "annul_dory2_serve: parity-check failed: " << err << "\n";
        return 1;
      }
      double worst_abs = 0.0;
      for (const auto& st : stats) {
        worst_abs = std::max(worst_abs, st.max_abs);
        std::printf(
            "PARITY suite=%zu K=%d pos=%d tok=%d max_abs=%.6g rmse=%.6g "
            "gpu_top1=%d cpu_top1=%d top1=%s top5=%s\n",
            s, opts.eng.default_loops, st.pos, st.token_id, st.max_abs, st.rmse,
            st.gpu_top1, st.cpu_top1,
            st.top1_match ? "MATCH" : "MISMATCH",
            st.top5_match ? "MATCH" : "MISMATCH");
        if (!st.top1_match || st.max_abs >= 5e-2) all_ok = false;
      }
      std::printf("PARITY_SUITE_SUMMARY suite=%zu K=%d n_tokens=%zu worst_max_abs=%.6g status=%s\n",
                  s, opts.eng.default_loops, stats.size(), worst_abs,
                  all_ok ? "PASS" : "FAIL");
    }
    std::fflush(stdout);
    if (!all_ok) return 3;
  }

  // 2. --dump-logits
  if (!opts.dump_logits_path.empty()) {
    if (!opts.tokens_file.empty()) {
      std::vector<std::vector<int32_t>> seqs;
      if (!load_token_sequences_file(opts.tokens_file, seqs, err)) {
        std::cerr << "annul_dory2_serve: " << err << "\n";
        return 1;
      }
      if (!engine.dump_logits_sequences(opts.dump_logits_path, seqs, opts.eng.default_loops, err)) {
        std::cerr << "annul_dory2_serve: dump-logits failed: " << err << "\n";
        return 1;
      }
      size_t total_toks = 0;
      for (const auto& sq : seqs) total_toks += sq.size();
      std::printf("DORY2_DUMP_LOGITS_OK format=D2L2 path=%s sequences=%zu tokens=%zu K=%d\n",
                  opts.dump_logits_path.c_str(), seqs.size(), total_toks, opts.eng.default_loops);
    } else {
      std::vector<int32_t> toks = !opts.tokens_csv.empty()
          ? parse_token_csv(opts.tokens_csv)
          : std::vector<int32_t>{1, 100, 200, 300, 400, 500, 600, 700, 11};
      if (!engine.dump_logits_binary(opts.dump_logits_path, toks, opts.eng.default_loops, err)) {
        std::cerr << "annul_dory2_serve: dump-logits failed: " << err << "\n";
        return 1;
      }
      std::printf("DORY2_DUMP_LOGITS_OK format=D2LG path=%s tokens=%zu K=%d\n",
                  opts.dump_logits_path.c_str(), toks.size(), opts.eng.default_loops);
    }
  }

  // 3. --eval-kld
  if (!opts.eval_kld_path.empty()) {
    kps::keel::dory2::KldEvalReport rep{};
    if (!engine.eval_kld_against_ref(opts.eval_kld_path, opts.eng.default_loops, rep, err)) {
      std::cerr << "annul_dory2_serve: eval-kld failed: " << err << "\n";
      return 1;
    }
    std::printf(
        "DORY2_KLD_EVAL K=%d n_tokens=%d mean_kld=%.6f max_kld=%.6f top1_match=%.2f%% "
        "ref_ppl=%.4f test_ppl=%.4f delta_ppl=%+.4f\n",
        rep.loops, rep.n_tokens, rep.mean_kld, rep.max_kld, rep.top1_match_pct,
        rep.ref_ppl, rep.test_ppl, rep.delta_ppl);
  }

  // 4. --collect-hessians
  if (!opts.collect_hessians_dir.empty()) {
    std::vector<std::vector<int32_t>> seqs;
    if (!opts.tokens_file.empty()) {
      if (!load_token_sequences_file(opts.tokens_file, seqs, err)) {
        std::cerr << "annul_dory2_serve: " << err << "\n";
        return 1;
      }
    } else if (!opts.tokens_csv.empty()) {
      seqs.push_back(parse_token_csv(opts.tokens_csv));
    } else {
      std::vector<int32_t> def(64);
      for (size_t i = 0; i < def.size(); ++i) def[i] = static_cast<int32_t>(1 + (i * 97) % 50000);
      seqs.push_back(std::move(def));
    }
    const auto h0 = std::chrono::steady_clock::now();
    if (!engine.collect_hessians(opts.collect_hessians_dir, seqs, opts.eng.default_loops, err,
                                 opts.hessian_linear_depth_weighting)) {
      std::cerr << "annul_dory2_serve: collect-hessians failed: " << err << "\n";
      return 1;
    }
    const double hsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - h0).count();
    std::printf("DORY2_HESSIANS_OK out_dir=%s sequences=%zu K=%d depth_weighting=%s sec=%.2f\n",
                opts.collect_hessians_dir.c_str(), seqs.size(), opts.eng.default_loops,
                opts.hessian_linear_depth_weighting ? "linear" : "uniform", hsec);
  }

  // 5. --bench
  if (opts.bench) {
    if (!engine.reset_slot(0, err)) {
      std::cerr << "bench reset failed: " << err << "\n";
      return 1;
    }
    std::vector<int32_t> warm = {1, 11};
    std::vector<float> dummy_logits;
    if (!engine.forward_tokens(0, warm, opts.eng.default_loops, &dummy_logits, nullptr, err)) {
      std::cerr << "bench warmup failed: " << err << "\n";
      return 1;
    }

    if (!engine.reset_slot(0, err)) return 1;
    std::vector<int32_t> prompt(static_cast<size_t>(opts.bench_prefill));
    for (size_t i = 0; i < prompt.size(); ++i) {
      prompt[i] = static_cast<int32_t>(1 + ((i * 131 + 17) % 60000));
    }
    const auto p0 = std::chrono::steady_clock::now();
    if (!engine.forward_tokens(0, prompt, opts.eng.default_loops, &dummy_logits, nullptr, err)) {
      std::cerr << "bench prefill failed: " << err << "\n";
      return 1;
    }
    const double p_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - p0).count();
    const double p_tps = static_cast<double>(prompt.size()) / std::max(1e-9, p_sec);

    int32_t tok = kps::keel::dory2::lm_head_argmax(dummy_logits);
    const auto d0 = std::chrono::steady_clock::now();
    for (int32_t step = 0; step < opts.bench_decode; ++step) {
      int32_t nxt = 0;
      if (!engine.decode_token_argmax(0, tok, opts.eng.default_loops, nxt, err)) {
        std::cerr << "bench decode failed: " << err << "\n";
        return 1;
      }
      tok = nxt;
    }
    const double d_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count();
    const double d_tps = static_cast<double>(opts.bench_decode) / std::max(1e-9, d_sec);
    std::printf(
        "DORY2_BENCH backend=%s K=%d prefill_tok=%d prefill_sec=%.4f prefill_tps=%.2f "
        "decode_tok=%d decode_sec=%.4f decode_tps=%.2f tracked_vram_mib=%.1f driver_delta_mib=%.1f\n",
        kBackendLabel,
        opts.eng.default_loops,
        opts.bench_prefill, p_sec, p_tps,
        opts.bench_decode, d_sec, d_tps,
        static_cast<double>(engine.tracked_vram_bytes()) / (1024.0 * 1024.0),
        static_cast<double>(engine.driver_vram_delta_bytes()) / (1024.0 * 1024.0));
    std::fflush(stdout);
  }

  // 5b. --bench-batch <B> / --bench-c32 (C=1 cold/prefix + C=B batched decision & decode benchmark)
  if (opts.bench_batch > 0) {
    const int32_t B = opts.bench_batch;
    const int32_t prefix_len = opts.bench_prefix;
    const int32_t delta_len = opts.user_set_bench_prefill ? opts.bench_prefill : 64;
    const int32_t decode_steps = opts.user_set_bench_decode ? opts.bench_decode : 16;
    const int32_t loops = opts.eng.default_loops;
    const std::vector<int32_t> opt_ids = {100, 200, 300, 400};

    std::vector<int32_t> shared_prefix(static_cast<size_t>(prefix_len));
    for (int32_t i = 0; i < prefix_len; ++i) {
      shared_prefix[static_cast<size_t>(i)] = static_cast<int32_t>(1 + ((i * 131 + 17) % 60000));
    }
    std::vector<std::vector<int32_t>> deltas(static_cast<size_t>(B + 2));
    std::vector<std::vector<int32_t>> full_prompts(static_cast<size_t>(B + 2));
    for (int32_t b = 0; b < B + 2; ++b) {
      deltas[static_cast<size_t>(b)].resize(static_cast<size_t>(delta_len));
      for (int32_t j = 0; j < delta_len; ++j) {
        deltas[static_cast<size_t>(b)][static_cast<size_t>(j)] =
            static_cast<int32_t>(1000 + ((b * 997 + j * 137 + 29) % 58000));
      }
      auto& fp = full_prompts[static_cast<size_t>(b)];
      fp.reserve(static_cast<size_t>(prefix_len + delta_len));
      fp.insert(fp.end(), shared_prefix.begin(), shared_prefix.end());
      fp.insert(fp.end(), deltas[static_cast<size_t>(b)].begin(), deltas[static_cast<size_t>(b)].end());
    }

    // Warmup GPU kernels on slot 0.
    {
      if (!engine.reset_slot(0, err)) {
        std::cerr << "bench-batch warmup reset failed: " << err << "\n";
        return 1;
      }
      std::vector<int32_t> warm = {1, 11};
      kps::keel::dory2::BatchPromptItem witem{};
      witem.slot = 0;
      witem.tokens = warm;
      witem.option_token_ids = opt_ids;
      std::vector<kps::keel::dory2::DoryTelemetryResult> wtel;
      if (!engine.score_batch_prompts(std::span<const kps::keel::dory2::BatchPromptItem>(&witem, 1u),
                                      loops, wtel, err)) {
        std::cerr << "bench-batch warmup failed: " << err << "\n";
        return 1;
      }
    }

    // (1) Cold & Prefix-Cached C=1 Decision Latency via Dory2ScoreBatcher (/v1/dory/score path).
    {
      using BenchBatcher = kps::serve::dory2::Dory2ScoreBatcher<
          ActiveDory2Engine,
          kps::keel::dory2::DoryTelemetryResult,
          kps::keel::dory2::BatchPromptItem>;
      kps::serve::dory2::BatchSchedulerConfig bcfg{};
      bcfg.num_slots = 1;
      bcfg.default_loops = loops;
      bcfg.batch_wait_us = 0;
      bcfg.prefix_cache.num_slots = 1;
      bcfg.prefix_cache.min_prefix_tokens =
          static_cast<size_t>(std::max<int32_t>(1, std::min<int32_t>(16, prefix_len)));
      bcfg.prefix_cache.max_snapshots = 4;
      bcfg.prefix_cache.enabled = (prefix_len > 0);
      BenchBatcher c1_batcher(engine, bcfg);

      // Cold C=1 decision
      BenchBatcher::ScoreRequest cold_req{};
      cold_req.prompt_ids = full_prompts[0];
      cold_req.option_token_ids = opt_ids;
      cold_req.loops = loops;
      cold_req.allow_prefix_reuse = false;
      const auto c0 = std::chrono::steady_clock::now();
      const auto cold_resp = c1_batcher.submit_score(cold_req);
      const double cold_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
      if (!cold_resp.ok) {
        std::cerr << "bench-batch C=1 cold failed: " << cold_resp.error << "\n";
        return 1;
      }

      // Prime shared-prefix cache, then measure Prefix-Cached C=1 decision.
      double cached_ms = cold_ms;
      bool cached_hit = false;
      size_t cached_matched = 0;
      if (prefix_len > 0) {
        if constexpr (kps::serve::dory2::HasDory2Snapshots<ActiveDory2Engine>) {
          BenchBatcher::ScoreRequest prime1{full_prompts[0], opt_ids, loops, false, false, true};
          BenchBatcher::ScoreRequest prime2{full_prompts[1], opt_ids, loops, false, false, true};
          if (!c1_batcher.submit_score(prime1).ok || !c1_batcher.submit_score(prime2).ok) {
            std::cerr << "bench-batch C=1 prefix prime failed\n";
            return 1;
          }
        } else {
          // Direct-continuation prime when backend has no snapshot_slot.
          BenchBatcher::ScoreRequest prime_pfx{shared_prefix, opt_ids, loops, false, false, true};
          if (!c1_batcher.submit_score(prime_pfx).ok) {
            std::cerr << "bench-batch C=1 prefix prime failed\n";
            return 1;
          }
        }
        BenchBatcher::ScoreRequest probe_req{
            full_prompts[static_cast<size_t>(B + 1)], opt_ids, loops, false, false, true};
        const auto p0 = std::chrono::steady_clock::now();
        const auto probe_resp = c1_batcher.submit_score(probe_req);
        cached_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();
        if (!probe_resp.ok) {
          std::cerr << "bench-batch C=1 cached failed: " << probe_resp.error << "\n";
          return 1;
        }
        cached_hit = probe_resp.prefix_hit;
        cached_matched = probe_resp.matched_prefix_len;
      }
      c1_batcher.stop();

      std::printf(
          "DORY2_BENCH_C1_DECISION backend=%s K=%d cold_tokens=%d cold_ms=%.3f "
          "prefix_tokens=%d delta_tokens=%d cached_hit=%d cached_matched=%zu cached_ms=%.3f speedup=%.2fx\n",
          kBackendLabel,
          loops,
          prefix_len + delta_len,
          cold_ms,
          prefix_len,
          delta_len,
          cached_hit ? 1 : 0,
          cached_matched,
          cached_ms,
          cold_ms / std::max(1e-6, cached_ms));
    }

    // (2a) Batched C=B Cold Zero-Token Decision Throughput & Latency via score_batch_prompts.
    {
      for (int32_t b = 0; b < B; ++b) {
        if (!engine.reset_slot(b, err)) {
          std::cerr << "bench-batch cold reset failed on slot " << b << ": " << err << "\n";
          return 1;
        }
      }
      std::vector<kps::keel::dory2::BatchPromptItem> batch_items(static_cast<size_t>(B));
      for (int32_t b = 0; b < B; ++b) {
        batch_items[static_cast<size_t>(b)].slot = b;
        batch_items[static_cast<size_t>(b)].tokens = full_prompts[static_cast<size_t>(b)];
        batch_items[static_cast<size_t>(b)].option_token_ids = opt_ids;
      }
      std::vector<kps::keel::dory2::DoryTelemetryResult> batch_tel;
      const auto b0 = std::chrono::steady_clock::now();
      if (!engine.score_batch_prompts(batch_items, loops, batch_tel, err)) {
        std::cerr << "bench-batch cold score_batch_prompts failed: " << err << "\n";
        return 1;
      }
      const double batch_sec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - b0).count();
      const double batch_ms = batch_sec * 1000.0;
      const int64_t total_toks = static_cast<int64_t>(B) * (prefix_len + delta_len);
      std::printf(
          "DORY2_BENCH_BATCH_DECISION_COLD backend=%s K=%d B=%d tokens_per_req=%d total_tokens=%lld "
          "batch_ms=%.3f ms_per_decision=%.3f decisions_per_sec=%.2f prefill_tps=%.2f\n",
          kBackendLabel,
          loops,
          B,
          prefix_len + delta_len,
          static_cast<long long>(total_toks),
          batch_ms,
          batch_ms / static_cast<double>(B),
          static_cast<double>(B) / std::max(1e-9, batch_sec),
          static_cast<double>(total_toks) / std::max(1e-9, batch_sec));
    }

    // (2b) Batched C=B Prefix-Cached Delta Zero-Token Decision Throughput & Latency.
    {
      for (int32_t b = 0; b < B; ++b) {
        if (!engine.reset_slot(b, err)) {
          std::cerr << "bench-batch delta reset failed on slot " << b << ": " << err << "\n";
          return 1;
        }
      }
      double rewind_ms = 0.0;
      if (prefix_len > 0) {
        std::vector<kps::keel::dory2::BatchPromptItem> pfx_items(static_cast<size_t>(B));
        for (int32_t b = 0; b < B; ++b) {
          pfx_items[static_cast<size_t>(b)].slot = b;
          pfx_items[static_cast<size_t>(b)].tokens = shared_prefix;
        }
        std::vector<kps::keel::dory2::DoryTelemetryResult> pfx_tel;
        if (!engine.score_batch_prompts(pfx_items, loops, pfx_tel, err)) {
          std::cerr << "bench-batch prefix prime failed: " << err << "\n";
          return 1;
        }
        auto run_snap_and_rewind = [&](auto& eng) -> bool {
          if constexpr (kps::serve::dory2::HasDory2Snapshots<std::decay_t<decltype(eng)>>) {
            for (int32_t b = 0; b < B; ++b) {
              int32_t spos = 0;
              if (!eng.snapshot_slot(b, "__bench_c_pfx_" + std::to_string(b), spos, err)) {
                return false;
              }
            }
            // Advance slots once, then time the steady-state rewind + delta batch!
            std::vector<kps::keel::dory2::BatchPromptItem> warm_d(static_cast<size_t>(B));
            for (int32_t b = 0; b < B; ++b) {
              warm_d[static_cast<size_t>(b)].slot = b;
              warm_d[static_cast<size_t>(b)].tokens = deltas[static_cast<size_t>(b)];
            }
            std::vector<kps::keel::dory2::DoryTelemetryResult> wt;
            if (!eng.score_batch_prompts(warm_d, loops, wt, err)) return false;

            const auto r0 = std::chrono::steady_clock::now();
            for (int32_t b = 0; b < B; ++b) {
              int32_t rpos = 0;
              if (!eng.rewind_slot(b, "__bench_c_pfx_" + std::to_string(b), rpos, err)) {
                return false;
              }
            }
            rewind_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - r0)
                            .count();
          }
          return true;
        };
        if (!run_snap_and_rewind(engine)) {
          std::cerr << "bench-batch snapshot/rewind failed: " << err << "\n";
          return 1;
        }
      }

      std::vector<kps::keel::dory2::BatchPromptItem> delta_items(static_cast<size_t>(B));
      for (int32_t b = 0; b < B; ++b) {
        delta_items[static_cast<size_t>(b)].slot = b;
        delta_items[static_cast<size_t>(b)].tokens = deltas[static_cast<size_t>(b)];
        delta_items[static_cast<size_t>(b)].option_token_ids = opt_ids;
      }
      std::vector<kps::keel::dory2::DoryTelemetryResult> delta_tel;
      const auto d0 = std::chrono::steady_clock::now();
      if (!engine.score_batch_prompts(delta_items, loops, delta_tel, err)) {
        std::cerr << "bench-batch delta score_batch_prompts failed: " << err << "\n";
        return 1;
      }
      const double batch_sec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count();
      const double batch_ms = batch_sec * 1000.0;
      const double total_ms = rewind_ms + batch_ms;
      const double total_sec = total_ms / 1000.0;
      const int64_t total_delta = static_cast<int64_t>(B) * delta_len;
      std::printf(
          "DORY2_BENCH_BATCH_DECISION_DELTA backend=%s K=%d B=%d prefix_tokens=%d delta_tokens=%d "
          "total_delta_tokens=%lld rewind_ms=%.3f batch_ms=%.3f total_ms=%.3f "
          "ms_per_decision=%.3f decisions_per_sec=%.2f prefill_tps=%.2f\n",
          kBackendLabel,
          loops,
          B,
          prefix_len,
          delta_len,
          static_cast<long long>(total_delta),
          rewind_ms,
          batch_ms,
          total_ms,
          total_ms / static_cast<double>(B),
          static_cast<double>(B) / std::max(1e-9, total_sec),
          static_cast<double>(total_delta) / std::max(1e-9, batch_sec));
    }

    // (3) Batched C=B Decode Throughput via forward_batch_1tok.
    {
      std::vector<int32_t> cur_toks(static_cast<size_t>(B), 100);
      for (int32_t b = 0; b < B; ++b) {
        cur_toks[static_cast<size_t>(b)] = deltas[static_cast<size_t>(b)].back();
      }
      std::vector<kps::keel::dory2::BatchTokenItem> tok_items(static_cast<size_t>(B));
      std::vector<std::vector<float>> out_logits;
      const auto g0 = std::chrono::steady_clock::now();
      for (int32_t step = 0; step < decode_steps; ++step) {
        for (int32_t b = 0; b < B; ++b) {
          tok_items[static_cast<size_t>(b)].slot = b;
          tok_items[static_cast<size_t>(b)].token = cur_toks[static_cast<size_t>(b)];
          tok_items[static_cast<size_t>(b)].option_token_ids = {};
          tok_items[static_cast<size_t>(b)].compute_z3_full = false;
        }
        if (!engine.forward_batch_1tok(tok_items, loops, &out_logits, nullptr, err)) {
          std::cerr << "bench-batch forward_batch_1tok failed at step " << step << ": " << err << "\n";
          return 1;
        }
        for (int32_t b = 0; b < B; ++b) {
          if (static_cast<size_t>(b) < out_logits.size() && !out_logits[static_cast<size_t>(b)].empty()) {
            cur_toks[static_cast<size_t>(b)] = kps::keel::dory2::lm_head_argmax(out_logits[static_cast<size_t>(b)]);
          }
        }
      }
      const double dec_sec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count();
      const int64_t total_dec = static_cast<int64_t>(B) * decode_steps;
      const double agg_tps = static_cast<double>(total_dec) / std::max(1e-9, dec_sec);
      const double per_slot_tps = static_cast<double>(decode_steps) / std::max(1e-9, dec_sec);
      const double ms_per_step = (dec_sec * 1000.0) / static_cast<double>(std::max<int32_t>(1, decode_steps));
      std::printf(
          "DORY2_BENCH_BATCH_DECODE backend=%s K=%d B=%d steps=%d total_tokens=%lld "
          "decode_sec=%.4f ms_per_step=%.3f per_slot_tok_s=%.2f agg_tok_s=%.2f tracked_vram_mib=%.1f\n",
          kBackendLabel,
          loops,
          B,
          decode_steps,
          static_cast<long long>(total_dec),
          dec_sec,
          ms_per_step,
          per_slot_tps,
          agg_tps,
          static_cast<double>(engine.tracked_vram_bytes()) / (1024.0 * 1024.0));
    }
    std::fflush(stdout);
  }

  // 6. --serve (Native HTTP/1.1 Server with OpenAI + All 3 Dory Serving-Engine API Primitives)
  if (opts.serve) {
    kps::keel::TokenizerTable tok_table;
    bool tok_ok = false;
    if (!opts.tokenizer_path.empty()) {
      std::string terr;
      if (!load_dory2_tokenizer_json(opts.tokenizer_path, tok_table, terr)) {
        std::cerr << "annul_dory2_serve: --tokenizer load failed (" << opts.tokenizer_path
                  << "): " << terr << "\n";
        return 1;
      }
      tok_ok = true;
    }
    if (!tok_ok && !opts.eng.gguf_path.empty()) {
      tok_table = kps::keel::load_tokenizer_from_gguf(opts.eng.gguf_path);
      tok_ok = tok_table.loaded && tok_table.encode_ready;
    }
    if (!tok_ok && !opts.eng.gguf_path.empty()) {
      const auto gguf_tok = std::filesystem::path(opts.eng.gguf_path).parent_path() / "tokenizer.json";
      if (std::filesystem::exists(gguf_tok)) {
        std::string terr;
        if (load_dory2_tokenizer_json(gguf_tok.string(), tok_table, terr)) tok_ok = true;
      }
    }
    if (!tok_ok) {
      const std::string tok_dir = !opts.eng.model_dir.empty() ? opts.eng.model_dir : opts.eng.stock_fallback;
      if (!tok_dir.empty() && std::filesystem::exists(tok_dir + "/tokenizer.json")) {
        std::string terr;
        if (load_dory2_tokenizer_json(tok_dir + "/tokenizer.json", tok_table, terr)) tok_ok = true;
      }
    }
    if (!tok_ok) {
      std::cerr << "annul_dory2_serve: --serve requires a loadable tokenizer (--tokenizer, GGUF, or tokenizer.json)\n";
      return 1;
    }

    using ScoreBatcher = kps::serve::dory2::Dory2ScoreBatcher<
        ActiveDory2Engine,
        kps::keel::dory2::DoryTelemetryResult,
        kps::keel::dory2::BatchPromptItem>;

    kps::serve::dory2::BatchSchedulerConfig sched_cfg{};
    sched_cfg.num_slots = opts.eng.num_slots;
    sched_cfg.default_loops = opts.eng.default_loops;
    sched_cfg.batch_wait_us =
        (opts.batch_wait_us >= 0) ? opts.batch_wait_us : ((opts.eng.num_slots > 1) ? 1000 : 0);
    sched_cfg.prefix_cache.num_slots = opts.eng.num_slots;
    sched_cfg.prefix_cache.min_prefix_tokens = static_cast<size_t>(opts.prefix_cache_min_tokens);
    sched_cfg.prefix_cache.max_snapshots = static_cast<size_t>(opts.prefix_cache_max_snapshots);
    sched_cfg.prefix_cache.enabled = opts.prefix_cache_enabled && (opts.prefix_cache_min_tokens > 0);

    ScoreBatcher scheduler(engine, sched_cfg);
    std::mt19937_64 rng(0xD022026ull);  // Accessed exclusively on the GPU scheduler thread.

    struct PreparedPrompt {
      std::vector<int32_t> prompt_ids;
      std::vector<float> vis_embeds;
      std::vector<int32_t> vis_rows;
      std::vector<float> aud_embeds;
      std::vector<int32_t> aud_rows;
      std::vector<kps::serve::dory2::Dory2MediaSpanDigest> media_spans;

      [[nodiscard]] bool has_multimodal() const noexcept {
        return !vis_rows.empty() || !aud_rows.empty();
      }
    };

    auto prepare_prompt = [&](const DoryApiRequest& req, PreparedPrompt& out, std::string& perr) -> bool {
      out = PreparedPrompt{};
      if (!req.has_multimodal()) {
        if (req.has_tokens) {
          out.prompt_ids = req.tokens;
          if (out.prompt_ids.empty()) {
            perr = "empty tokenized input";
            return false;
          }
          return true;
        }
        const auto ids64 = kps::keel::tokenize(tok_table, req.prompt, /*add_special=*/false, /*parse_special=*/true);
        out.prompt_ids.reserve(ids64.size());
        for (uint64_t id : ids64) out.prompt_ids.push_back(static_cast<int32_t>(id));
        if (out.prompt_ids.empty()) {
          perr = "empty tokenized prompt";
          return false;
        }
        return true;
      }

      kps::serve::dory2::Dory2TokenizedMultimodalPrompt tok_mm;
      if (!kps::serve::dory2::tokenize_dory2_multimodal_prompt(tok_table, req.multimodal, tok_mm, perr)) {
        return false;
      }
      out.prompt_ids = std::move(tok_mm.token_ids);
      out.vis_rows = std::move(tok_mm.vision_rows);
      out.aud_rows = std::move(tok_mm.audio_rows);
      out.media_spans = std::move(tok_mm.media_spans);

      if (!req.multimodal.vision_clips.empty()) {
        double vis_ms = 0.0;
        if (!engine.encode_biweave_clips(req.multimodal.vision_clips, out.vis_embeds, vis_ms, perr)) {
          return false;
        }
      }
      if (!req.multimodal.audio_chunks.empty()) {
        std::vector<std::vector<float>> pcm_chunks;
        pcm_chunks.reserve(req.multimodal.audio_chunks.size());
        for (const auto& ch : req.multimodal.audio_chunks) {
          pcm_chunks.push_back(ch.mono_f32);
        }
        std::vector<int32_t> chunk_toks;
        double aud_ms = 0.0;
        if (!engine.encode_biweave_audio_chunks(pcm_chunks, out.aud_embeds, &chunk_toks, aud_ms, perr)) {
          return false;
        }
      }
      return true;
    };

    auto slice_option_logits = [&](const std::vector<float>& logits,
                                   const std::vector<int32_t>& opt_ids) -> std::vector<float> {
      std::vector<float> res;
      res.reserve(opt_ids.size());
      for (int32_t tok : opt_ids) {
        res.push_back((tok >= 0 && static_cast<size_t>(tok) < logits.size())
                          ? logits[static_cast<size_t>(tok)]
                          : -1e30f);
      }
      return res;
    };

    auto handle_snapshot = [&](const DoryApiRequest& req) -> kps::serve::HttpRouteResponse {
      if (req.snapshot_id.empty()) {
        return {400, "{\"error\":{\"message\":\"snapshot_id is required\"}}", "application/json"};
      }
      kps::serve::HttpRouteResponse resp{500, "{\"error\":{\"message\":\"scheduler stopped\"}}", "application/json"};
      (void)scheduler.run_exclusive([&](auto& eng, kps::serve::dory2::Dory2SlotPrefixCache&) {
        if constexpr (kps::serve::dory2::HasDory2Snapshots<std::decay_t<decltype(eng)>>) {
          int32_t pos = 0;
          std::string serr;
          if (!eng.snapshot_slot(req.slot, req.snapshot_id, pos, serr)) {
            resp = {500, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
            return;
          }
          if constexpr (requires { eng.flush_pending(serr); }) {
            if (!eng.flush_pending(serr)) {
              resp = {500, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
              return;
            }
          }
          resp = {200,
                  "{\"ok\":true,\"slot\":" + std::to_string(req.slot) +
                      ",\"snapshot_id\":\"" + json_escape(req.snapshot_id) +
                      "\",\"pos\":" + std::to_string(pos) + "}",
                  "application/json"};
        } else {
          resp = {501,
                  "{\"error\":{\"message\":\"snapshot_slot not supported by this backend\"}}",
                  "application/json"};
        }
      });
      return resp;
    };

    auto handle_rewind = [&](const DoryApiRequest& req) -> kps::serve::HttpRouteResponse {
      if (req.snapshot_id.empty()) {
        return {400, "{\"error\":{\"message\":\"snapshot_id is required\"}}", "application/json"};
      }
      kps::serve::HttpRouteResponse resp{500, "{\"error\":{\"message\":\"scheduler stopped\"}}", "application/json"};
      (void)scheduler.run_exclusive([&](auto& eng, kps::serve::dory2::Dory2SlotPrefixCache& cache) {
        if constexpr (kps::serve::dory2::HasDory2Snapshots<std::decay_t<decltype(eng)>>) {
          int32_t pos = 0;
          std::string serr;
          if (!eng.rewind_slot(req.slot, req.snapshot_id, pos, serr)) {
            resp = {404, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
            return;
          }
          if constexpr (requires { eng.flush_pending(serr); }) {
            if (!eng.flush_pending(serr)) {
              resp = {500, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
              return;
            }
          }
          cache.invalidate_slot(req.slot);
          resp = {200,
                  "{\"ok\":true,\"slot\":" + std::to_string(req.slot) +
                      ",\"snapshot_id\":\"" + json_escape(req.snapshot_id) +
                      "\",\"pos\":" + std::to_string(pos) + "}",
                  "application/json"};
        } else {
          resp = {501,
                  "{\"error\":{\"message\":\"rewind_slot not supported by this backend\"}}",
                  "application/json"};
        }
      });
      return resp;
    };

    auto handle_score = [&](const DoryApiRequest& req) -> kps::serve::HttpRouteResponse {
      const int32_t loops = (req.loops >= 1 && req.loops <= 4) ? req.loops : opts.eng.default_loops;
      PreparedPrompt prep;
      std::string perr;
      if (!prepare_prompt(req, prep, perr)) {
        return {400, "{\"error\":{\"message\":\"" + json_escape(perr) + "\"}}", "application/json"};
      }
      const bool has_mm = prep.has_multimodal();

      // Fast concurrent micro-batched path for stateless text-only /v1/dory/score calls.
      const bool use_batched_path =
          !has_mm && !req.has_slot && req.reset.value_or(true) &&
          req.snapshot_id.empty() && req.save_snapshot_id.empty();
      if (use_batched_path) {
        ScoreBatcher::ScoreRequest sreq{};
        sreq.prompt_ids = std::move(prep.prompt_ids);
        sreq.option_token_ids = req.option_token_ids;
        sreq.loops = loops;
        sreq.compute_z3_full = req.compute_z3_full;
        sreq.return_hidden = req.return_hidden;
        sreq.allow_prefix_reuse = req.allow_prefix_reuse;

        const size_t n_prompt_tokens = sreq.prompt_ids.size();
        const auto sresp = scheduler.submit_score(std::move(sreq));
        if (!sresp.ok) {
          return {500, "{\"error\":{\"message\":\"" + json_escape(sresp.error) + "\"}}", "application/json"};
        }
        std::ostringstream oss;
        oss << "{\"slot\":" << sresp.slot
            << ",\"pos\":" << sresp.pos
            << ",\"loops\":" << sresp.loops
            << ",\"prompt_tokens\":" << n_prompt_tokens
            << ",\"prefix_hit\":" << (sresp.prefix_hit ? "true" : "false")
            << ",\"prefix_tokens_saved\":" << sresp.matched_prefix_len
            << ",\"dory_telemetry\":" << format_telemetry_json(sresp.telemetry)
            << "}";
        return {200, oss.str(), "application/json"};
      }

      // Stateful or multimodal /v1/dory/score path (bypasses prefix cache whenever has_mm is true).
      if (req.slot < 0 || req.slot >= opts.eng.num_slots) {
        return {400, "{\"error\":{\"message\":\"slot index out of range\"}}", "application/json"};
      }
      kps::serve::HttpRouteResponse resp{500, "{\"error\":{\"message\":\"scheduler stopped\"}}", "application/json"};
      (void)scheduler.run_exclusive([&](auto& eng, kps::serve::dory2::Dory2SlotPrefixCache& cache) {
        struct ScatterGuard {
          ActiveDory2Engine* e = nullptr;
          ~ScatterGuard() { if (e != nullptr) e->clear_pending_multimodal_scatter(); }
        } scatter_guard{&eng};
        std::string serr;
        if (!req.snapshot_id.empty()) {
          if constexpr (kps::serve::dory2::HasDory2Snapshots<std::decay_t<decltype(eng)>>) {
            int32_t rpos = 0;
            if (!eng.rewind_slot(req.slot, req.snapshot_id, rpos, serr)) {
              resp = {404, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
              return;
            }
            cache.invalidate_slot(req.slot);
          } else {
            resp = {501,
                    "{\"error\":{\"message\":\"snapshot rewind not supported by this backend\"}}",
                    "application/json"};
            return;
          }
        } else if (req.reset.value_or(true) || has_mm) {
          if (!eng.reset_slot(req.slot, serr)) {
            cache.on_slot_reset(req.slot);
            resp = {500, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
            return;
          }
          cache.on_slot_reset(req.slot);
        } else {
          cache.invalidate_slot(req.slot);
        }

        if (has_mm) {
          cache.invalidate_slot(req.slot);
          if (!eng.set_pending_multimodal_scatter(
                  prep.vis_embeds, prep.vis_rows, prep.aud_embeds, prep.aud_rows, serr)) {
            resp = {400, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
            return;
          }
        }

        kps::keel::dory2::BatchPromptItem item{};
        item.slot = req.slot;
        item.tokens = prep.prompt_ids;
        item.option_token_ids = req.option_token_ids;
        item.compute_z3_full = req.compute_z3_full;
        if constexpr (requires { item.return_hidden = true; }) {
          item.return_hidden = req.return_hidden;
        }
        std::vector<kps::keel::dory2::DoryTelemetryResult> out_tel;
        if (!eng.score_batch_prompts(
                std::span<const kps::keel::dory2::BatchPromptItem>(&item, 1u), loops, out_tel, serr) ||
            out_tel.empty()) {
          cache.invalidate_slot(req.slot);
          resp = {500, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
          return;
        }

        if (!req.save_snapshot_id.empty()) {
          if constexpr (kps::serve::dory2::HasDory2Snapshots<std::decay_t<decltype(eng)>>) {
            int32_t spos = 0;
            if (!eng.snapshot_slot(req.slot, req.save_snapshot_id, spos, serr)) {
              resp = {500, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
              return;
            }
            if constexpr (requires { eng.flush_pending(serr); }) {
              if (!eng.flush_pending(serr)) {
                resp = {500, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
                return;
              }
            }
          } else {
            resp = {501,
                    "{\"error\":{\"message\":\"snapshot save not supported by this backend\"}}",
                    "application/json"};
            return;
          }
        }

        if (req.reset.value_or(true) && req.snapshot_id.empty() &&
            (!has_mm || !prep.media_spans.empty())) {
          cache.on_slot_committed(req.slot, prep.prompt_ids, loops, prep.media_spans);
        } else {
          cache.invalidate_slot(req.slot);
        }

        std::ostringstream oss;
        oss << "{\"slot\":" << req.slot
            << ",\"pos\":" << eng.slot_pos(req.slot)
            << ",\"loops\":" << loops
            << ",\"prompt_tokens\":" << prep.prompt_ids.size()
            << ",\"dory_telemetry\":" << format_telemetry_json(out_tel[0])
            << "}";
        resp = {200, oss.str(), "application/json"};
      });
      return resp;
    };

    auto handle_gen = [&](const DoryApiRequest& req, bool is_chat) -> kps::serve::HttpRouteResponse {
      if (is_chat && req.audio_out.want_audio && !tts_client.is_configured()) {
        return {503,
                "{\"error\":{\"message\":\"modalities includes \\\"audio\\\" but Biweave TTS sidecar is not configured (--biweave-tts-url)\"}}",
                "application/json"};
      }
      const int32_t loops = (req.loops >= 1 && req.loops <= 4) ? req.loops : opts.eng.default_loops;
      PreparedPrompt prep;
      std::string perr;
      if (!prepare_prompt(req, prep, perr)) {
        return {400, "{\"error\":{\"message\":\"" + json_escape(perr) + "\"}}", "application/json"};
      }
      const bool has_mm = prep.has_multimodal();

      std::vector<uint64_t> generated;
      std::vector<float> verdict_option_logits;
      bool captured_verdict = false;
      std::string finish_reason = "length";
      std::string telemetry_json;
      std::optional<kps::serve::HttpRouteResponse> early_err;

      // Determine whether the prompt itself already closes </think> (token 13).
      const bool prompt_closed_think =
          (!prep.prompt_ids.empty() && prep.prompt_ids.back() == kDoryEndThinkTokenId);

      const bool ran = scheduler.run_exclusive([&](auto& eng, kps::serve::dory2::Dory2SlotPrefixCache& cache) {
        struct ScatterGuard {
          ActiveDory2Engine* e = nullptr;
          ~ScatterGuard() { if (e != nullptr) e->clear_pending_multimodal_scatter(); }
        } scatter_guard{&eng};
        std::string gerr;
        const bool clean_from_zero =
            req.reset.value_or(true) && req.snapshot_id.empty() &&
            (!has_mm || !prep.media_spans.empty());
        if (!req.snapshot_id.empty()) {
          if constexpr (kps::serve::dory2::HasDory2Snapshots<std::decay_t<decltype(eng)>>) {
            int32_t rpos = 0;
            if (!eng.rewind_slot(req.slot, req.snapshot_id, rpos, gerr)) {
              early_err = kps::serve::HttpRouteResponse{
                  404, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
              return;
            }
            cache.invalidate_slot(req.slot);
          } else {
            early_err = kps::serve::HttpRouteResponse{
                501, "{\"error\":{\"message\":\"snapshot rewind not supported by this backend\"}}",
                "application/json"};
            return;
          }
        } else if (req.reset.value_or(true) || has_mm) {
          if (!eng.reset_slot(req.slot, gerr)) {
            cache.on_slot_reset(req.slot);
            early_err = kps::serve::HttpRouteResponse{
                500, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
            return;
          }
          cache.on_slot_reset(req.slot);
        } else {
          cache.invalidate_slot(req.slot);
        }

        if (has_mm) {
          cache.invalidate_slot(req.slot);
          if (!eng.set_pending_multimodal_scatter(
                  prep.vis_embeds, prep.vis_rows, prep.aud_embeds, prep.aud_rows, gerr)) {
            early_err = kps::serve::HttpRouteResponse{
                400, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
            return;
          }
        }

        std::vector<float> logits;
        if constexpr (HasDory2TelemetryForward<std::decay_t<decltype(eng)>>) {
          kps::keel::dory2::DoryTelemetryResult tel{};
          if (!eng.forward_tokens_with_telemetry(
                  req.slot, prep.prompt_ids, loops, req.option_token_ids, req.compute_z3_full,
                  &logits, &tel, gerr)) {
            cache.invalidate_slot(req.slot);
            early_err = kps::serve::HttpRouteResponse{
                500, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
            return;
          }
          telemetry_json = format_telemetry_json(tel);
        } else {
          if (!eng.forward_tokens(req.slot, prep.prompt_ids, loops, &logits, nullptr, gerr)) {
            cache.invalidate_slot(req.slot);
            early_err = kps::serve::HttpRouteResponse{
                500, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
            return;
          }
          kps::keel::dory2::DoryTelemetryResult tel{};
          tel.valid = false;
          tel.loops = loops;
          tel.option_token_ids = req.option_token_ids;
          tel.z4_options = slice_option_logits(logits, req.option_token_ids);
          telemetry_json = format_telemetry_json(tel);
        }
        eng.clear_pending_multimodal_scatter();

        if (!req.save_snapshot_id.empty()) {
          if constexpr (kps::serve::dory2::HasDory2Snapshots<std::decay_t<decltype(eng)>>) {
            int32_t spos = 0;
            if (!eng.snapshot_slot(req.slot, req.save_snapshot_id, spos, gerr)) {
              early_err = kps::serve::HttpRouteResponse{
                  500, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
              return;
            }
          } else {
            early_err = kps::serve::HttpRouteResponse{
                501, "{\"error\":{\"message\":\"snapshot save not supported by this backend\"}}",
                "application/json"};
            return;
          }
        }

        if (!req.option_token_ids.empty() && prompt_closed_think) {
          verdict_option_logits = slice_option_logits(logits, req.option_token_ids);
          captured_verdict = true;
        }

        std::vector<int32_t> committed_tokens;
        if (clean_from_zero) {
          committed_tokens = prep.prompt_ids;
          committed_tokens.reserve(prep.prompt_ids.size() + static_cast<size_t>(req.max_tokens));
        }

        for (int32_t step = 0; step < req.max_tokens; ++step) {
          const int32_t nxt = sample_logits(logits, req.temperature, req.top_p, rng);
          if (kps::keel::is_eog(tok_table, static_cast<uint64_t>(nxt)) || nxt == 2 || nxt == 11) {
            finish_reason = "stop";
            break;
          }
          generated.push_back(static_cast<uint64_t>(nxt));
          const bool need_step_forward =
              (step + 1 < req.max_tokens) ||
              (!captured_verdict && !req.option_token_ids.empty() && nxt == kDoryEndThinkTokenId);
          if (need_step_forward) {
            int32_t one[1] = {nxt};
            if (!eng.forward_tokens(req.slot, one, loops, &logits, nullptr, gerr)) {
              cache.invalidate_slot(req.slot);
              early_err = kps::serve::HttpRouteResponse{
                  500, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
              return;
            }
            if (clean_from_zero) committed_tokens.push_back(nxt);
            if (!captured_verdict && !req.option_token_ids.empty() && nxt == kDoryEndThinkTokenId) {
              verdict_option_logits = slice_option_logits(logits, req.option_token_ids);
              captured_verdict = true;
            }
          }
        }

        if (clean_from_zero) {
          cache.on_slot_committed(req.slot, committed_tokens, loops, prep.media_spans);
        } else {
          cache.invalidate_slot(req.slot);
        }
      });

      if (!ran) {
        return {503, "{\"error\":{\"message\":\"scheduler stopped\"}}", "application/json"};
      }
      if (early_err.has_value()) {
        return *early_err;
      }

      const std::string text = kps::keel::detokenize_ids(tok_table, generated);
      std::string audio_field_json;
      if (is_chat && req.audio_out.want_audio) {
        int tts_status = 200;
        std::string tts_err;
        if (!kps::serve::dory2::synthesize_chat_audio_json_field(
                tts_client, req.audio_out, text, audio_field_json, tts_status, tts_err)) {
          return {tts_status,
                  "{\"error\":{\"message\":\"" + json_escape(tts_err) + "\"}}",
                  "application/json"};
        }
      }
      std::ostringstream oss;
      if (is_chat) {
        oss << "{\"id\":\"dory2-chat\",\"object\":\"chat.completion\",\"model\":\""
            << json_escape(opts.alias)
            << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
            << json_escape(text) << "\"" << audio_field_json
            << "},\"finish_reason\":\"" << finish_reason << "\"}]";
      } else {
        oss << "{\"id\":\"dory2-cmpl\",\"object\":\"text_completion\",\"model\":\""
            << json_escape(opts.alias)
            << "\",\"choices\":[{\"index\":0,\"text\":\""
            << json_escape(text)
            << "\",\"finish_reason\":\"" << finish_reason << "\"}]";
      }
      oss << ",\"finish_reason\":\"" << finish_reason
          << "\",\"emitted_token_ids\":" << fmt_u64_array(generated)
          << ",\"dory_telemetry\":" << telemetry_json;
      if (captured_verdict) {
        oss << ",\"verdict_option_logits\":" << fmt_f32_array(verdict_option_logits);
      }
      oss << ",\"usage\":{\"prompt_tokens\":" << prep.prompt_ids.size()
          << ",\"completion_tokens\":" << generated.size()
          << ",\"total_tokens\":" << (prep.prompt_ids.size() + generated.size()) << "}}";
      return {200, oss.str(), "application/json"};
    };

    auto handle_transcription = [&](std::string_view raw_http,
                                    std::string_view req_body) -> kps::serve::HttpRouteResponse {
      if (!engine.has_audio()) {
        return {503,
                "{\"error\":{\"message\":\"Biweave audio model is not loaded on this server (--biweave-audio-trunk / --biweave-audio-proj)\"}}",
                "application/json"};
      }
      const std::string content_type =
          kps::serve::dory2::extract_http_header_value(raw_http, "content-type");
      kps::serve::dory2::Dory2TranscriptionRequest treq{};
      int parse_status = 400;
      std::string terr;
      const kps::serve::dory2::Dory2MultimodalParseOptions tr_mm_opts{
          false, engine.has_audio(), opts.vision_max_tokens, opts.media_root,
          &engine.modality_bank(), false, false, false};
      if (!kps::serve::dory2::parse_dory2_transcription_request(
              content_type, req_body, tr_mm_opts, treq, parse_status, terr)) {
        return {parse_status, "{\"error\":{\"message\":\"" + json_escape(terr) + "\"}}",
                "application/json"};
      }

      DoryApiRequest dreq{};
      dreq.multimodal = std::move(treq.multimodal);
      dreq.max_tokens = treq.max_tokens;
      dreq.temperature = treq.temperature;
      dreq.loops = treq.loops;
      dreq.reset = true;

      PreparedPrompt prep;
      std::string perr;
      if (!prepare_prompt(dreq, prep, perr)) {
        return {400, "{\"error\":{\"message\":\"" + json_escape(perr) + "\"}}", "application/json"};
      }

      const int32_t loops = (dreq.loops >= 1 && dreq.loops <= 4) ? dreq.loops : opts.eng.default_loops;
      std::vector<uint64_t> generated;
      std::optional<kps::serve::HttpRouteResponse> early_err;
      const bool ran = scheduler.run_exclusive([&](auto& eng, kps::serve::dory2::Dory2SlotPrefixCache& cache) {
        struct ScatterGuard {
          ActiveDory2Engine* e = nullptr;
          ~ScatterGuard() { if (e != nullptr) e->clear_pending_multimodal_scatter(); }
        } scatter_guard{&eng};
        std::string gerr;
        if (!eng.reset_slot(0, gerr)) {
          cache.on_slot_reset(0);
          early_err = kps::serve::HttpRouteResponse{
              500, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
          return;
        }
        cache.on_slot_reset(0);
        cache.invalidate_slot(0);
        if (!eng.set_pending_multimodal_scatter(
                prep.vis_embeds, prep.vis_rows, prep.aud_embeds, prep.aud_rows, gerr)) {
          early_err = kps::serve::HttpRouteResponse{
              400, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
          return;
        }
        std::vector<float> logits;
        if (!eng.forward_tokens(0, prep.prompt_ids, loops, &logits, nullptr, gerr)) {
          cache.invalidate_slot(0);
          early_err = kps::serve::HttpRouteResponse{
              500, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
          return;
        }
        eng.clear_pending_multimodal_scatter();

        for (int32_t step = 0; step < dreq.max_tokens; ++step) {
          const int32_t nxt = sample_logits(logits, dreq.temperature, 1.0, rng);
          if (kps::keel::is_eog(tok_table, static_cast<uint64_t>(nxt)) || nxt == 2 || nxt == 11) {
            break;
          }
          const std::string piece = kps::keel::detokenize_id(tok_table, static_cast<uint64_t>(nxt));
          generated.push_back(static_cast<uint64_t>(nxt));
          if (piece.find('\n') != std::string::npos) {
            break;
          }
          if (step + 1 < dreq.max_tokens) {
            int32_t one[1] = {nxt};
            if (!eng.forward_tokens(0, one, loops, &logits, nullptr, gerr)) {
              cache.invalidate_slot(0);
              early_err = kps::serve::HttpRouteResponse{
                  500, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
              return;
            }
          }
        }
        cache.invalidate_slot(0);
      });

      if (!ran) {
        return {503, "{\"error\":{\"message\":\"scheduler stopped\"}}", "application/json"};
      }
      if (early_err.has_value()) {
        return *early_err;
      }

      const std::string raw_transcript = kps::keel::detokenize_ids(tok_table, generated);
      const std::string transcript = kps::serve::dory2::clean_transcription_output(raw_transcript);
      std::string resp_body;
      std::string resp_ctype;
      kps::serve::dory2::format_transcription_response(
          transcript, treq.response_format, treq.duration_sec, treq.language, resp_body, resp_ctype);
      return {200, std::move(resp_body), std::move(resp_ctype)};
    };

    // Bind TCP socket cleanly (loopback or explicit IPv4).
    struct in_addr addr4{};
    if (opts.host.empty() || ::inet_pton(AF_INET, opts.host.c_str(), &addr4) != 1) {
      std::cerr << "annul_dory2_serve: invalid IPv4 --host " << opts.host << "\n";
      return 1;
    }
    const int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
      std::cerr << "annul_dory2_serve: socket() failed: " << std::strerror(errno) << "\n";
      return 1;
    }
    const int one = 1;
    (void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in sin{};
    sin.sin_family = AF_INET;
    sin.sin_addr = addr4;
    sin.sin_port = htons(opts.port);
    if (::bind(listen_fd, reinterpret_cast<const sockaddr*>(&sin), sizeof(sin)) != 0 ||
        ::listen(listen_fd, 128) != 0) {
      std::cerr << "annul_dory2_serve: bind/listen failed: " << std::strerror(errno) << "\n";
      ::close(listen_fd);
      return 1;
    }
    socklen_t slen = sizeof(sin);
    (void)::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&sin), &slen);
    const uint16_t bound_port = ntohs(sin.sin_port);

    const size_t n_http_threads = static_cast<size_t>(
        (opts.http_threads > 0)
            ? opts.http_threads
            : std::min<int32_t>(64, std::max<int32_t>(8, opts.eng.num_slots * 2)));

    const size_t max_body_bytes =
        (engine.has_vision() || engine.has_audio()) ? (64ull << 20) : (16ull << 20);
    const kps::serve::dory2::Dory2MultimodalParseOptions mm_parse_opts{
        engine.has_vision(), engine.has_audio(), opts.vision_max_tokens, opts.media_root,
        &engine.modality_bank(), opts.grounded_visual_facts, opts.auto_roi_crop,
        opts.grounded_audio_facts};
    auto handle_client = [&](int cfd) {
      timeval tv{30, 0};
      const int nodelay = 1;
      (void)::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      (void)::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
      (void)::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

      std::string raw;
      if (read_http_request_fd(cfd, max_body_bytes, raw)) {
        const auto req = kps::serve::parse_http_request(raw, max_body_bytes);
        kps::serve::HttpRouteResponse resp{404, "{\"error\":{\"message\":\"unknown route\"}}", "application/json"};
        if (!req.ok) {
          resp = {req.refusal_status,
                  "{\"error\":{\"message\":\"" + json_escape(req.refusal) + "\"}}",
                  "application/json"};
        } else if (req.target == "/health" && req.method == "GET") {
          const auto st = scheduler.stats();
          std::ostringstream hoss;
          hoss << "{\"status\":\"ok\",\"arch\":\"dory2\",\"backend\":\"" << kBackendLabel
               << "\",\"loops\":" << opts.eng.default_loops
               << ",\"tracked_vram_mib\":"
               << (engine.tracked_vram_bytes() / (1024ull * 1024ull))
               << ",\"biweave_vision_ready\":" << (engine.has_vision() ? "true" : "false")
               << ",\"biweave_audio_ready\":" << (engine.has_audio() ? "true" : "false")
               << ",\"ast_audio_tagger_ready\":" << (engine.has_ast_tagger() ? "true" : "false")
               << ",\"biweave_tts_ready\":" << (tts_client.is_configured() ? "true" : "false")
               << ",\"biweave_voice_loop_ready\":"
               << ((engine.has_audio() && tts_client.is_configured()) ? "true" : "false")
               << ",\"biweave_tts_backend\":\""
               << kps::keel::biweave_tts::biweave_tts_backend_name(opts.biweave_tts_backend) << "\""
               << ",\"vision_host_weights_bytes\":" << engine.vision_host_weights_bytes()
               << ",\"audio_host_weights_bytes\":" << engine.audio_host_weights_bytes()
               << ",\"prefix_hits\":" << st.prefix_hits
               << ",\"prefix_misses\":" << st.prefix_misses
               << ",\"prefix_tokens_saved\":" << st.prefix_tokens_saved
               << ",\"slots_busy\":" << st.slots_busy
               << ",\"slots_total\":" << st.slots_total
               << ",\"cached_snapshots\":" << st.cached_snapshots
               << ",\"batches_dispatched\":" << st.batches_dispatched
               << ",\"avg_batch_size\":" << fmt_double(st.avg_batch_size)
               << ",\"http_threads\":" << n_http_threads
               << ",\"commit\":\"" << kps::keel::annul_commit() << "\"}";
          resp = {200, hoss.str(), "application/json"};
        } else if (req.target == "/v1/models" && req.method == "GET") {
          resp = {200,
                  "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(opts.alias) +
                      "\",\"object\":\"model\",\"owned_by\":\"annul\"}]}",
                  "application/json"};
        } else if (req.method == "POST" && req.target == "/v1/audio/transcriptions") {
          resp = handle_transcription(raw, req.body_view());
        } else if (req.method == "POST" && req.target == "/v1/audio/speech") {
          if (!tts_client.is_configured()) {
            resp = {503,
                    "{\"error\":{\"message\":\"Biweave TTS sidecar is not configured (--biweave-tts-url)\"}}",
                    "application/json"};
          } else {
            kps::keel::biweave_tts::BiweaveSpeechRequest sreq{};
            std::string serr;
            if (!kps::keel::biweave_tts::parse_and_validate_speech_request(req.body_view(), sreq, serr)) {
              resp = {400, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
            } else {
              std::vector<uint8_t> audio_bytes;
              std::string ctype;
              if (!tts_client.synthesize(sreq, audio_bytes, ctype, serr)) {
                resp = {502, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
              } else {
                std::string bin_body(
                    reinterpret_cast<const char*>(audio_bytes.data()), audio_bytes.size());
                resp = {200, std::move(bin_body), std::move(ctype)};
              }
            }
          }
        } else if (req.method == "POST" &&
                   (req.target == "/v1/chat/completions" || req.target == "/v1/completions" ||
                    req.target == "/completion" || req.target == "/v1/dory/generate" ||
                    req.target == "/v1/dory/score" || req.target == "/v1/dory/snapshot" ||
                    req.target == "/v1/dory/rewind")) {
          DoryApiRequest dreq;
          std::string perr;
          const bool is_chat = (req.target == "/v1/chat/completions");
          if (!parse_dory_request(req.body_view(), is_chat, mm_parse_opts, dreq, perr)) {
            resp = {400,
                    "{\"error\":{\"message\":\"" +
                        json_escape(perr.empty() ? std::string("malformed JSON request body") : perr) +
                        "\"}}",
                    "application/json"};
          } else if (req.target == "/v1/dory/snapshot") {
            resp = handle_snapshot(dreq);
          } else if (req.target == "/v1/dory/rewind") {
            resp = handle_rewind(dreq);
          } else if (req.target == "/v1/dory/score") {
            resp = handle_score(dreq);
          } else {
            resp = handle_gen(dreq, is_chat);
          }
        }
        const std::string wire = kps::serve::format_http_response(
            resp.status, resp.body, resp.content_type, {}, false);
        (void)send_all_fd(cfd, wire);
      }
      ::close(cfd);
    };

    kps::serve::dory2::Dory2HttpThreadPool http_pool(n_http_threads, handle_client);

    g_stop_server.store(false, std::memory_order_release);
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
#ifdef SIGPIPE
    std::signal(SIGPIPE, SIG_IGN);
#endif
    std::cerr << "annul_dory2_serve: listening on http://" << opts.host << ":" << bound_port
              << " backend=" << kBackendLabel << " model=" << opts.alias
              << " slots=" << opts.eng.num_slots << " http_threads=" << n_http_threads
              << " batch_wait_us=" << sched_cfg.batch_wait_us
              << " prefix_cache=" << (sched_cfg.prefix_cache.enabled ? "on" : "off")
              << " loops=" << opts.eng.default_loops
              << " biweave_vision_ready=" << (engine.has_vision() ? 1 : 0)
              << " biweave_audio_ready=" << (engine.has_audio() ? 1 : 0)
              << " ast_ready=" << (engine.has_ast_tagger() ? 1 : 0)
              << " biweave_tts_ready=" << (tts_client.is_configured() ? 1 : 0) << "\n";

    while (!g_stop_server.load(std::memory_order_acquire)) {
      pollfd pfd{listen_fd, POLLIN, 0};
      const int pr = ::poll(&pfd, 1, 50);
      if (pr <= 0 || !(pfd.revents & POLLIN)) continue;

      const int cfd = ::accept(listen_fd, nullptr, nullptr);
      if (cfd < 0) continue;

      if (!http_pool.enqueue(cfd)) {
        const std::string busy_wire = kps::serve::format_http_response(
            503, "{\"error\":{\"message\":\"server overloaded\"}}", "application/json", {}, false);
        (void)send_all_fd(cfd, busy_wire);
        ::close(cfd);
      }
    }
    ::close(listen_fd);
    http_pool.stop();
    scheduler.stop();
  }

  engine.shutdown();
  return 0;
}
