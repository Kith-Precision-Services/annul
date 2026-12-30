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
#include "kps/keel/tokenizer.hpp"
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
  char* end = nullptr;
  const long v = std::strtol(tmp.c_str(), &end, 10);
  if (!end || *end != '\0') return false;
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
  int32_t slot = 0;
  int32_t max_tokens = 128;
  double temperature = 0.0;
  double top_p = 1.0;
  int32_t loops = 0;  // 0 => default
  bool enable_thinking = false;
  std::vector<int32_t> option_token_ids;
  bool compute_z3_full = false;
  std::string snapshot_id;
  std::string save_snapshot_id;
  std::optional<bool> reset;
};

bool parse_dory_request(std::string_view body, bool is_chat, DoryApiRequest& out) {
  MiniJsonCursor cur{body, 0};
  if (!cur.consume('{')) return false;
  if (cur.consume('}')) return true;
  std::vector<std::pair<std::string, std::string>> messages;
  bool saw_messages = false;
  while (true) {
    std::string k;
    if (!cur.parse_string(k) || !cur.consume(':')) return false;
    if (k == "prompt") {
      if (!cur.parse_string(out.prompt)) return false;
    } else if (k == "tokens" || k == "prompt_tokens") {
      if (!cur.parse_int_array(out.tokens)) return false;
      out.has_tokens = true;
    } else if (k == "option_token_ids") {
      if (!cur.parse_int_array(out.option_token_ids)) return false;
    } else if (k == "snapshot_id") {
      if (!cur.parse_string_or_int(out.snapshot_id)) return false;
    } else if (k == "save_snapshot_id") {
      if (!cur.parse_string_or_int(out.save_snapshot_id)) return false;
    } else if (k == "slot") {
      double v = 0.0;
      if (!cur.parse_number(v)) return false;
      out.slot = static_cast<int32_t>(std::llround(v));
    } else if (k == "reset") {
      bool b = false;
      if (!cur.parse_bool(b)) return false;
      out.reset = b;
    } else if (k == "compute_z3_full") {
      if (!cur.parse_bool(out.compute_z3_full)) return false;
    } else if (k == "messages") {
      saw_messages = true;
      if (!cur.consume('[')) return false;
      if (!cur.consume(']')) {
        while (true) {
          if (!cur.consume('{')) return false;
          std::string role, content;
          if (!cur.consume('}')) {
            while (true) {
              std::string mk;
              if (!cur.parse_string(mk) || !cur.consume(':')) return false;
              if (mk == "role") { if (!cur.parse_string(role)) return false; }
              else if (mk == "content") { if (!cur.parse_string(content)) return false; }
              else { if (!cur.skip_value()) return false; }
              if (cur.consume('}')) break;
              if (!cur.consume(',')) return false;
            }
          }
          messages.emplace_back(std::move(role), std::move(content));
          if (cur.consume(']')) break;
          if (!cur.consume(',')) return false;
        }
      }
    } else if (k == "enable_thinking") {
      if (!cur.parse_bool(out.enable_thinking)) return false;
    } else if (k == "chat_template_kwargs") {
      if (!cur.consume('{')) return false;
      if (!cur.consume('}')) {
        while (true) {
          std::string tk;
          if (!cur.parse_string(tk) || !cur.consume(':')) return false;
          if (tk == "enable_thinking") {
            if (!cur.parse_bool(out.enable_thinking)) return false;
          } else {
            if (!cur.skip_value()) return false;
          }
          if (cur.consume('}')) break;
          if (!cur.consume(',')) return false;
        }
      }
    } else if (k == "max_tokens" || k == "max_completion_tokens") {
      double v = 0;
      if (!cur.parse_number(v)) return false;
      out.max_tokens = std::max<int32_t>(1, static_cast<int32_t>(std::llround(v)));
    } else if (k == "temperature") {
      if (!cur.parse_number(out.temperature)) return false;
    } else if (k == "top_p") {
      if (!cur.parse_number(out.top_p)) return false;
    } else if (k == "loops" || k == "recurrent_loops") {
      double v = 0;
      if (!cur.parse_number(v)) return false;
      out.loops = static_cast<int32_t>(std::llround(v));
    } else {
      if (!cur.skip_value()) return false;
    }
    if (cur.consume('}')) break;
    if (!cur.consume(',')) return false;
  }
  if ((is_chat || saw_messages) && !out.has_tokens && !messages.empty()) {
    // Exact Dory 2.0 ChatML template (add_bos=false; <|im_start|>=10, <|im_end|>=11, <think>=12, </think>=13).
    std::ostringstream chat_prompt;
    for (const auto& [role, content] : messages) {
      chat_prompt << "<|im_start|>" << role << "\n" << content << "<|im_end|>\n";
    }
    if (out.enable_thinking) {
      chat_prompt << "<|im_start|>assistant\n<think>\n";
    } else {
      chat_prompt << "<|im_start|>assistant\n<think></think>";
    }
    out.prompt = chat_prompt.str();
  }
  return true;
}

#if defined(DORY2_HAS_SERVING_PRIMITIVES)
std::string format_telemetry_json(const kps::keel::dory2::DoryTelemetryResult& tel) {
  std::ostringstream oss;
  oss << "{\"telemetry_available\":true,\"loops\":" << tel.loops
      << ",\"loop_delta_norm\":" << fmt_double(tel.loop_delta_norm)
      << ",\"cos_s3_s4\":" << fmt_double(tel.cos_s3_s4)
      << ",\"option_token_ids\":" << fmt_i32_array(tel.option_token_ids)
      << ",\"z4_options\":" << fmt_f32_array(tel.z4_options);
  if (tel.has_z3_full) {
    oss << ",\"z3_full_options\":" << fmt_f32_array(tel.z3_full_options);
  }
  oss << "}";
  return oss.str();
}
#endif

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
};

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " (--hsaco <dory2_gfx1151.hsaco> | --zebin <dory2_bmg_g31.zebin> | --cubin <dory2_sm80.cubin>) "
      << "(--model <dir> | --gguf <file> | --weights-f32-dir <dir>) [options]\n"
      << "  --model <dir>                 BF16 safetensors directory (config.json + tokenizer.json)\n"
      << "  --gguf <path>                 Native FTQ2 / Q8_0 / Q6_K / BF16 GGUF model\n"
      << "  --tokenizer <path>            Explicit HF tokenizer.json path (auto-probes <gguf_dir>/tokenizer.json)\n"
      << "  --weights-f32-dir <dir>       Per-tensor .f32 weights directory\n"
      << "  --stock-fallback <dir>        BF16 safetensors fallback for missing .f32 tensors\n"
      << "  --hsaco <path>                Compiled gfx1151/gfx1201 .hsaco module (Catalyst-AQL)\n"
      << "  --zebin <path>                Compiled bmg-g31 .zebin module (Catalyst-ZE)\n"
      << "  --ze-pci-bdf <bdf>            Strict PCI BDF card selector for Catalyst-ZE (e.g. 0000:8a:00.0)\n"
      << "  --cubin <path>                Compiled sm_80 .cubin module (Catalyst-CUDA)\n"
      << "  --loops <1..4>                ELR recurrent loop budget (default: 4)\n"
      << "  --max-vram-mib <N>            Hard VRAM/UMA ceiling in MiB\n"
      << "  --slots <N>                   Concurrent KV/GDP slots (default: 1)\n"
      << "  --ctx <N>                     Max context length per slot (default: 4096)\n"
      << "  --chunk <N>                   Prefill chunk size (default: 256)\n"
      << "  --device-ordinal <N>          GPU device ordinal (default: 0)\n"
      << "  --tokens <id,id,...>          Explicit token IDs for parity/dump/hessians\n"
      << "  --tokens-file <path>          Lines of token IDs for multi-seq D2L2 dump/hessians\n"
      << "  --parity-check                Verify GPU logits vs host FP32 oracle\n"
      << "  --bench                       Measure prefill & decode tok/s + VRAM\n"
      << "  --bench-prefill <N>           Prefill benchmark tokens (default: 256)\n"
      << "  --bench-decode <N>            Decode benchmark tokens (default: 64)\n"
      << "  --dump-logits <path>          Dump per-token logits binary (D2L2 for --tokens-file, D2LG for --tokens)\n"
      << "  --eval-kld <ref_logits.bin>   Compute mean KLD, Top-1 match %, delta-PPL vs ref\n"
      << "  --collect-hessians <out_dir>  Accumulate per-matrix diag + block-128 Hessians\n"
      << "  --hessian-depth-weighting <m> uniform | linear (default: uniform)\n"
      << "  --serve                       Start native HTTP OpenAI + Dory API server\n"
      << "  --host <ip>                   Listen host (default: 127.0.0.1)\n"
      << "  --port <port>                 Listen port (default: 8190)\n"
      << "  --alias <name>                Served model ID (default: dory2-4b)\n"
      << "  --version                     Print build commit and exit\n"
      << "  -h, --help                    Show help\n";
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
    } else if (a == "--chunk") {
      if (!parse_i32(need(), opts.eng.max_chunk) || opts.eng.max_chunk < 1) { err = "invalid --chunk"; return false; }
    } else if (a == "--device-ordinal") {
      if (!parse_i32(need(), opts.eng.device_ordinal) || opts.eng.device_ordinal < 0) {
        err = "invalid --device-ordinal";
        return false;
      }
    } else if (a == "--tokens") opts.tokens_csv = std::string(need());
    else if (a == "--tokens-file") opts.tokens_file = std::string(need());
    else if (a == "--parity-check") opts.parity_check = true;
    else if (a == "--bench") opts.bench = true;
    else if (a == "--bench-prefill") {
      if (!parse_i32(need(), opts.bench_prefill) || opts.bench_prefill < 1) { err = "invalid --bench-prefill"; return false; }
    } else if (a == "--bench-decode") {
      if (!parse_i32(need(), opts.bench_decode) || opts.bench_decode < 1) { err = "invalid --bench-decode"; return false; }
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
    else {
      err = "unknown option: " + std::string(a);
      return false;
    }
    if (!err.empty()) return false;
  }
  return true;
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

  ActiveDory2Engine engine;
  const auto t0 = std::chrono::steady_clock::now();
  if (!engine.load(opts.eng, err)) {
    std::cerr << "annul_dory2_serve: load failed: " << err << "\n";
    return 1;
  }
  const double load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf(
      "DORY2_LOADED backend=%s device=\"%s\" load_sec=%.2f tracked_vram_mib=%.1f "
      "(weights=%.1f kv=%.1f gdp=%.1f scratch=%.1f) driver_delta_mib=%.1f cap_mib=%zu loops=%d\n",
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
      opts.eng.default_loops);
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

    std::mutex engine_mu;
    std::mt19937_64 rng(0xD022026ull);

    auto resolve_prompt_tokens = [&](const DoryApiRequest& req, std::vector<int32_t>& out_ids) -> bool {
      if (req.has_tokens) {
        out_ids = req.tokens;
        return !out_ids.empty();
      }
      const auto ids64 = kps::keel::tokenize(tok_table, req.prompt, /*add_special=*/false, /*parse_special=*/true);
      out_ids.clear();
      out_ids.reserve(ids64.size());
      for (uint64_t id : ids64) out_ids.push_back(static_cast<int32_t>(id));
      return !out_ids.empty();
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
#if defined(DORY2_HAS_SERVING_PRIMITIVES)
      if (req.snapshot_id.empty()) {
        return {400, "{\"error\":{\"message\":\"snapshot_id is required\"}}", "application/json"};
      }
      std::lock_guard<std::mutex> lk(engine_mu);
      int32_t pos = 0;
      std::string serr;
      if (!engine.snapshot_slot(req.slot, req.snapshot_id, pos, serr)) {
        return {500, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
      }
      return {200,
              "{\"ok\":true,\"slot\":" + std::to_string(req.slot) +
                  ",\"snapshot_id\":\"" + json_escape(req.snapshot_id) +
                  "\",\"pos\":" + std::to_string(pos) + "}",
              "application/json"};
#else
      (void)req;
      return {501, "{\"error\":{\"message\":\"snapshot requires Catalyst-AQL backend\"}}", "application/json"};
#endif
    };

    auto handle_rewind = [&](const DoryApiRequest& req) -> kps::serve::HttpRouteResponse {
#if defined(DORY2_HAS_SERVING_PRIMITIVES)
      if (req.snapshot_id.empty()) {
        return {400, "{\"error\":{\"message\":\"snapshot_id is required\"}}", "application/json"};
      }
      std::lock_guard<std::mutex> lk(engine_mu);
      int32_t pos = 0;
      std::string serr;
      if (!engine.rewind_slot(req.slot, req.snapshot_id, pos, serr)) {
        return {404, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
      }
      return {200,
              "{\"ok\":true,\"slot\":" + std::to_string(req.slot) +
                  ",\"snapshot_id\":\"" + json_escape(req.snapshot_id) +
                  "\",\"pos\":" + std::to_string(pos) + "}",
              "application/json"};
#else
      (void)req;
      return {501, "{\"error\":{\"message\":\"rewind requires Catalyst-AQL backend\"}}", "application/json"};
#endif
    };

    auto handle_score = [&](const DoryApiRequest& req) -> kps::serve::HttpRouteResponse {
      const int32_t loops = (req.loops >= 1 && req.loops <= 4) ? req.loops : opts.eng.default_loops;
      std::vector<int32_t> prompt_ids;
      if (!resolve_prompt_tokens(req, prompt_ids)) {
        return {400, "{\"error\":{\"message\":\"empty tokenized input for /v1/dory/score\"}}", "application/json"};
      }
      std::lock_guard<std::mutex> lk(engine_mu);
      std::string serr;
#if defined(DORY2_HAS_SERVING_PRIMITIVES)
      if (!req.snapshot_id.empty()) {
        int32_t rpos = 0;
        if (!engine.rewind_slot(req.slot, req.snapshot_id, rpos, serr)) {
          return {404, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
        }
      } else if (req.reset.value_or(true)) {
        if (!engine.reset_slot(req.slot, serr)) {
          return {500, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
        }
      }
      kps::keel::dory2::DoryTelemetryResult tel{};
      if (!engine.forward_tokens_with_telemetry(
              req.slot, prompt_ids, loops, req.option_token_ids, req.compute_z3_full,
              nullptr, &tel, serr)) {
        return {500, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
      }
      if (!req.save_snapshot_id.empty()) {
        int32_t spos = 0;
        if (!engine.snapshot_slot(req.slot, req.save_snapshot_id, spos, serr)) {
          return {500, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
        }
      }
      std::ostringstream oss;
      oss << "{\"slot\":" << req.slot
          << ",\"pos\":" << engine.slot_pos(req.slot)
          << ",\"loops\":" << loops
          << ",\"prompt_tokens\":" << prompt_ids.size()
          << ",\"dory_telemetry\":" << format_telemetry_json(tel)
          << "}";
      return {200, oss.str(), "application/json"};
#else
      if (req.reset.value_or(true)) {
        if (!engine.reset_slot(req.slot, serr)) {
          return {500, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
        }
      }
      std::vector<float> logits;
      if (!engine.forward_tokens(req.slot, prompt_ids, loops, &logits, nullptr, serr)) {
        return {500, "{\"error\":{\"message\":\"" + json_escape(serr) + "\"}}", "application/json"};
      }
      const auto z4 = slice_option_logits(logits, req.option_token_ids);
      std::ostringstream oss;
      oss << "{\"slot\":" << req.slot
          << ",\"pos\":" << engine.slot_pos(req.slot)
          << ",\"loops\":" << loops
          << ",\"prompt_tokens\":" << prompt_ids.size()
          << ",\"dory_telemetry\":{\"telemetry_available\":false,\"loops\":" << loops
          << ",\"loop_delta_norm\":null,\"cos_s3_s4\":null,\"option_token_ids\":"
          << fmt_i32_array(req.option_token_ids)
          << ",\"z4_options\":" << fmt_f32_array(z4) << "}}";
      return {200, oss.str(), "application/json"};
#endif
    };

    auto handle_gen = [&](const DoryApiRequest& req, bool is_chat) -> kps::serve::HttpRouteResponse {
      const int32_t loops = (req.loops >= 1 && req.loops <= 4) ? req.loops : opts.eng.default_loops;
      std::vector<int32_t> prompt_ids;
      if (!resolve_prompt_tokens(req, prompt_ids)) {
        return {400, "{\"error\":{\"message\":\"empty tokenized prompt\"}}", "application/json"};
      }

      std::vector<uint64_t> generated;
      std::vector<float> verdict_option_logits;
      bool captured_verdict = false;
      std::string finish_reason = "length";
      std::string telemetry_json;
      std::string gerr;

      // Determine whether the prompt itself already closes </think> (token 13).
      bool prompt_closed_think = (!prompt_ids.empty() && prompt_ids.back() == kDoryEndThinkTokenId);

      {
        std::lock_guard<std::mutex> lk(engine_mu);
#if defined(DORY2_HAS_SERVING_PRIMITIVES)
        if (!req.snapshot_id.empty()) {
          int32_t rpos = 0;
          if (!engine.rewind_slot(req.slot, req.snapshot_id, rpos, gerr)) {
            return {404, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
          }
        } else if (req.reset.value_or(true)) {
          if (!engine.reset_slot(req.slot, gerr)) {
            return {500, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
          }
        }
        std::vector<float> logits;
        kps::keel::dory2::DoryTelemetryResult tel{};
        if (!engine.forward_tokens_with_telemetry(
                req.slot, prompt_ids, loops, req.option_token_ids, req.compute_z3_full,
                &logits, &tel, gerr)) {
          return {500, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
        }
        telemetry_json = format_telemetry_json(tel);
        if (!req.save_snapshot_id.empty()) {
          int32_t spos = 0;
          if (!engine.snapshot_slot(req.slot, req.save_snapshot_id, spos, gerr)) {
            return {500, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
          }
        }
#else
        if (req.reset.value_or(true)) {
          if (!engine.reset_slot(req.slot, gerr)) {
            return {500, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
          }
        }
        std::vector<float> logits;
        if (!engine.forward_tokens(req.slot, prompt_ids, loops, &logits, nullptr, gerr)) {
          return {500, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
        }
        const auto z4 = slice_option_logits(logits, req.option_token_ids);
        telemetry_json = "{\"telemetry_available\":false,\"loops\":" + std::to_string(loops) +
                         ",\"loop_delta_norm\":null,\"cos_s3_s4\":null,\"option_token_ids\":" +
                         fmt_i32_array(req.option_token_ids) + ",\"z4_options\":" +
                         fmt_f32_array(z4) + "}";
#endif

        if (!req.option_token_ids.empty() && prompt_closed_think) {
          verdict_option_logits = slice_option_logits(logits, req.option_token_ids);
          captured_verdict = true;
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
            if (!engine.forward_tokens(req.slot, one, loops, &logits, nullptr, gerr)) {
              return {500, "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}", "application/json"};
            }
            if (!captured_verdict && !req.option_token_ids.empty() && nxt == kDoryEndThinkTokenId) {
              verdict_option_logits = slice_option_logits(logits, req.option_token_ids);
              captured_verdict = true;
            }
          }
        }
      }

      const std::string text = kps::keel::detokenize_ids(tok_table, generated);
      std::ostringstream oss;
      if (is_chat) {
        oss << "{\"id\":\"dory2-chat\",\"object\":\"chat.completion\",\"model\":\""
            << json_escape(opts.alias)
            << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
            << json_escape(text)
            << "\"},\"finish_reason\":\"" << finish_reason << "\"}]";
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
      oss << ",\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
          << ",\"completion_tokens\":" << generated.size()
          << ",\"total_tokens\":" << (prompt_ids.size() + generated.size()) << "}}";
      return {200, oss.str(), "application/json"};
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
        ::listen(listen_fd, 32) != 0) {
      std::cerr << "annul_dory2_serve: bind/listen failed: " << std::strerror(errno) << "\n";
      ::close(listen_fd);
      return 1;
    }
    socklen_t slen = sizeof(sin);
    (void)::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&sin), &slen);
    const uint16_t bound_port = ntohs(sin.sin_port);

    g_stop_server.store(false, std::memory_order_release);
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    std::cerr << "annul_dory2_serve: listening on http://" << opts.host << ":" << bound_port
              << " backend=" << kBackendLabel << " model=" << opts.alias
              << " loops=" << opts.eng.default_loops << "\n";

    constexpr size_t kMaxBodyBytes = 16ull << 20;
    while (!g_stop_server.load(std::memory_order_acquire)) {
      pollfd pfd{listen_fd, POLLIN, 0};
      const int pr = ::poll(&pfd, 1, 50);
      if (pr <= 0 || !(pfd.revents & POLLIN)) continue;

      const int cfd = ::accept(listen_fd, nullptr, nullptr);
      if (cfd < 0) continue;

      timeval tv{30, 0};
      (void)::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      (void)::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
      (void)::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

      std::string raw;
      if (read_http_request_fd(cfd, kMaxBodyBytes, raw)) {
        const auto req = kps::serve::parse_http_request(raw, kMaxBodyBytes);
        kps::serve::HttpRouteResponse resp{404, "{\"error\":{\"message\":\"unknown route\"}}", "application/json"};
        if (!req.ok) {
          resp = {req.refusal_status,
                  "{\"error\":{\"message\":\"" + json_escape(req.refusal) + "\"}}",
                  "application/json"};
        } else if (req.target == "/health" && req.method == "GET") {
          resp = {200,
                  std::string("{\"status\":\"ok\",\"arch\":\"dory2\",\"backend\":\"") + kBackendLabel +
                      "\",\"loops\":" + std::to_string(opts.eng.default_loops) +
                      ",\"tracked_vram_mib\":" +
                      std::to_string(engine.tracked_vram_bytes() / (1024ull * 1024ull)) +
                      ",\"commit\":\"" + std::string(kps::keel::annul_commit()) + "\"}",
                  "application/json"};
        } else if (req.target == "/v1/models" && req.method == "GET") {
          resp = {200,
                  "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(opts.alias) +
                      "\",\"object\":\"model\",\"owned_by\":\"annul\"}]}",
                  "application/json"};
        } else if (req.method == "POST" &&
                   (req.target == "/v1/chat/completions" || req.target == "/v1/completions" ||
                    req.target == "/completion" || req.target == "/v1/dory/generate" ||
                    req.target == "/v1/dory/score" || req.target == "/v1/dory/snapshot" ||
                    req.target == "/v1/dory/rewind")) {
          DoryApiRequest dreq;
          const bool is_chat = (req.target == "/v1/chat/completions");
          if (!parse_dory_request(req.body_view(), is_chat, dreq)) {
            resp = {400, "{\"error\":{\"message\":\"malformed JSON request body\"}}", "application/json"};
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
    }
    ::close(listen_fd);
  }

  engine.shutdown();
  return 0;
}
