// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 Annul Dory 2.0 Multimodal Serving Server (`Dory2MmServer`):
//   - Template server wrapping any Dory 2.0 engine (`Dory2AqlEngine`, `Dory2CudaEngine`,
//     `Dory2CpuEngine`) via compile-time capability traits (`kSupportsCausalRewind`,
//     `kSupportsLoopTelemetry`), `Dory2MmEncoder`, `Dory2MmPrefixCache`, and `HttpEdge`.
//   - Endpoints on `HttpEdge`:
//       GET  /health
//       GET  /props
//       GET  /slots
//       GET  /v1/models
//       POST /tokenize
//       POST /cache/reclaim
//       POST /v1/dory/snapshot
//       POST /v1/dory/rewind
//       POST /v1/dory/score
//       POST /v1/dory/generate
//       POST /v1/chat/completions   (ChatML + <think> + OpenAI multimodal parts + media[] + SSE)
//       POST /v1/completions        (prompt/tokens/messages + media[] + telemetry)
//       POST /completion            (alias of /v1/completions)
//       POST /v1/decide             (decision scoring via option-token logprobs + media[])
//       POST /v1/advise             (decision scoring + diagnostic why/usage)
//       POST /v1/systemone          (TypeSafe decision format mapped onto /v1/decide)
//       POST /v1/decisions          (OpenAI Decisions format mapped onto /v1/decide)
//   - Epoch-fenced prefix cache (`Dory2MmPrefixCache`) guarding full-attention KV rows
//     against stale `rewind_slot` across overwrites/resets.
//   - Non-blocking capacity admission (`503` + `Retry-After`) and cooperative
//     `transport_cancelled()` (`499`) with epoch-checked slot rollback.

#pragma once

#include "kps/keel/annul_commit.hpp"
#include "kps/keel/dory2_arch.hpp"
#include "kps/keel/dory2_aql_engine.hpp"
#include "kps/keel/dory2_cuda_engine.hpp"
#if defined(ANNUL_HAS_CATALYST_ZE)
#include "kps/keel/dory2_ze_engine.hpp"
#endif
#include "kps/keel/dory2_mm_cache.hpp"
#include "kps/keel/dory2_mm_encoder.hpp"
#include "kps/keel/dory2_stock_sequence.hpp"
#include "kps/keel/gemma4_loader.hpp"
#include "kps/keel/gemma4_media_ingest.hpp"
#include "kps/keel/gemma4_preproc.hpp"
#include "kps/keel/tokenizer.hpp"
#include "kps/serve/http_edge.hpp"
#include "kps/serve/nano_mm_server.hpp"
#include "kps/serve/nano_substrates.hpp"
#include "kps/serve/rendered_prompt.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kps::serve::dory2_mm {

// ---------------------------------------------------------------------------
// 1. Streaming HuggingFace tokenizer.json Loader & Synthetic Test Tokenizer
// ---------------------------------------------------------------------------

namespace detail {

struct TokenizerJsonCursor {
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
      const char c = sv[pos + k];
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
            if (cp >= 0xD800u && cp <= 0xDBFFu && i + 6u <= s.size() &&
                s[i] == '\\' && s[i + 1u] == 'u') {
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

[[nodiscard]] inline std::array<std::string, 256> build_gpt2_byte_pieces() {
  std::array<std::string, 256> table{};
  std::array<bool, 256> direct{};
  auto mark = [&](int lo, int hi) {
    for (int b = lo; b <= hi; ++b) direct[static_cast<size_t>(b)] = true;
  };
  mark('!', '~');
  mark(0xA1, 0xAC);
  mark(0xAE, 0xFF);
  auto utf8_of = [](unsigned int cp) {
    std::string s;
    if (cp < 0x80) {
      s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      s.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
      s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      s.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
      s.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
      s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
  };
  unsigned int extra = 0;
  for (int b = 0; b < 256; ++b) {
    const auto ub = static_cast<size_t>(b);
    table[ub] = direct[ub] ? utf8_of(static_cast<unsigned int>(b))
                           : utf8_of(0x100u + extra);
    if (!direct[ub]) ++extra;
  }
  return table;
}

[[nodiscard]] inline std::string fmt_f32_array(std::span<const float> vals) {
  std::string out = "[";
  for (size_t i = 0; i < vals.size(); ++i) {
    if (i > 0u) out.push_back(',');
    out += nano_mm::json_double(static_cast<double>(vals[i]));
  }
  out.push_back(']');
  return out;
}

[[nodiscard]] inline std::string fmt_i32_array(std::span<const int32_t> vals) {
  std::string out = "[";
  for (size_t i = 0; i < vals.size(); ++i) {
    if (i > 0u) out.push_back(',');
    out += std::to_string(vals[i]);
  }
  out.push_back(']');
  return out;
}

[[nodiscard]] inline std::string fmt_u64_array(std::span<const uint64_t> vals) {
  std::string out = "[";
  for (size_t i = 0; i < vals.size(); ++i) {
    if (i > 0u) out.push_back(',');
    out += std::to_string(vals[i]);
  }
  out.push_back(']');
  return out;
}

[[nodiscard]] inline std::string format_telemetry_json(
    const kps::keel::dory2::DoryTelemetryResult& tel) {
  std::ostringstream oss;
  oss << "{\"loops\":" << tel.loops
      << ",\"loop_delta_norm\":" << nano_mm::json_double(tel.loop_delta_norm)
      << ",\"cos_s3_s4\":" << nano_mm::json_double(tel.cos_s3_s4)
      << ",\"option_token_ids\":" << fmt_i32_array(tel.option_token_ids)
      << ",\"z4_options\":" << fmt_f32_array(tel.z4_options);
  if (tel.has_z3_full) {
    oss << ",\"z3_full_options\":" << fmt_f32_array(tel.z3_full_options);
  }
  oss << "}";
  return oss.str();
}

}  // namespace detail

// Loads Dory 2.0 HuggingFace ByteLevel BPE tokenizer.json into kps::keel::TokenizerTable.
[[nodiscard]] inline bool load_dory2_tokenizer_json(
    const std::string& path, kps::keel::TokenizerTable& out, std::string& err) {
  kps::keel::dory2::MmapRegion mr;
  if (!mr.open(path, err)) return false;
  detail::TokenizerJsonCursor cur{
      std::string_view(reinterpret_cast<const char*>(mr.data()), mr.size()), 0};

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

  struct AddedTok {
    uint64_t id{0};
    std::string content;
    bool special{false};
  };
  std::vector<std::pair<uint64_t, std::string>> vocab_entries;
  std::vector<AddedTok> added_specials;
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
            std::string content;
            bool sp = false;
            if (!cur.consume('}')) {
              while (true) {
                std::string ak;
                if (!cur.parse_string(ak) || !cur.consume(':')) return false;
                if (ak == "id") {
                  double v = 0;
                  if (!cur.parse_number(v)) return false;
                  id = static_cast<int64_t>(std::llround(v));
                } else if (ak == "content") {
                  if (!cur.parse_string(content)) return false;
                } else if (ak == "special") {
                  if (!cur.parse_bool(sp)) return false;
                } else {
                  if (!cur.skip_value()) return false;
                }
                if (cur.consume('}')) break;
                if (!cur.consume(',')) return false;
              }
            }
            if (id >= 0) {
              added_specials.push_back({static_cast<uint64_t>(id), std::move(content), sp});
            }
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
                  vocab_entries.emplace_back(static_cast<uint64_t>(std::llround(id_v)),
                                             std::move(piece));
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
                    if (!cur.parse_string(a) || !cur.consume(',') ||
                        !cur.parse_string(b) || !cur.consume(']')) {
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
  for (const auto& at : added_specials) max_id = std::max(max_id, at.id);

  out.vocab = max_id + 1u;
  out.tokens.assign(static_cast<size_t>(out.vocab), std::string());
  out.token_types.assign(static_cast<size_t>(out.vocab),
                         static_cast<uint8_t>(kps::keel::TokenType::Normal));
  for (auto& [id, piece] : vocab_entries) out.tokens[static_cast<size_t>(id)] = std::move(piece);
  for (const auto& at : added_specials) {
    if (at.id < out.vocab) {
      if (out.tokens[static_cast<size_t>(at.id)].empty() && !at.content.empty()) {
        out.tokens[static_cast<size_t>(at.id)] = at.content;
      }
      out.token_types[static_cast<size_t>(at.id)] = static_cast<uint8_t>(
          at.special ? kps::keel::TokenType::Control : kps::keel::TokenType::UserDefined);
    }
  }
  out.loaded = true;
  kps::keel::finalize_tokenizer_table(&out);
  out.eog_ids.insert(2u);   // </s>
  out.eog_ids.insert(11u);  // <|im_end|> / eos / pad
  return true;
}

// Builds a deterministic byte-level synthetic Dory 2.0 tokenizer (for --device cpu tests).
// Minimum vocab_size is 288 (0..24 special tokens + 32..287 GPT-2 byte fallback table).
[[nodiscard]] inline kps::keel::TokenizerTable make_synthetic_dory2_tokenizer(
    int32_t vocab_size = 512) {
  const uint32_t v = static_cast<uint32_t>(std::max<int32_t>(288, vocab_size));
  kps::keel::TokenizerTable t;
  t.path = "<synthetic-dory2>";
  t.model = "gpt2";
  t.pre = "gpt-4o";
  t.vocab = v;
  t.bos_id = 1;
  t.eos_id = 11;
  t.pad_id = 11;
  t.unk_id = 0;
  t.bos_known = true;
  t.eos_known = true;
  t.pad_known = true;
  t.unk_known = true;
  t.add_bos = false;
  t.add_bos_known = true;
  t.ignore_merges = true;
  t.ignore_merges_known = true;
  t.tokens.resize(v);
  t.token_types.assign(v, static_cast<uint8_t>(kps::keel::TokenType::Normal));

  auto set_special = [&](uint32_t id, const char* txt, bool is_ctrl) {
    t.tokens[id] = txt;
    t.token_types[id] = static_cast<uint8_t>(
        is_ctrl ? kps::keel::TokenType::Control : kps::keel::TokenType::UserDefined);
  };
  set_special(0, "<unk>", true);
  set_special(1, "<s>", true);
  set_special(2, "</s>", true);
  set_special(3, "[INST]", true);
  set_special(4, "[/INST]", true);
  set_special(5, "[AVAILABLE_TOOLS]", true);
  set_special(6, "[/AVAILABLE_TOOLS]", true);
  set_special(7, "[TOOL_RESULTS]", true);
  set_special(8, "[/TOOL_RESULTS]", true);
  set_special(9, "[TOOL_CALLS]", true);
  set_special(10, "<|im_start|>", true);
  set_special(11, "<|im_end|>", true);
  set_special(12, "<think>", false);
  set_special(13, "</think>", false);
  set_special(14, "<tool_call>", false);
  set_special(15, "</tool_call>", false);
  set_special(16, "<tool_response>", false);
  set_special(17, "</tool_response>", false);
  set_special(18, "<SPECIAL_18>", true);
  set_special(19, "<SPECIAL_19>", true);
  set_special(20, "<SPECIAL_20>", true);
  set_special(21, "<SPECIAL_21>", true);
  set_special(22, "<SPECIAL_22>", true);
  set_special(23, "<SPECIAL_23>", true);
  set_special(24, "<SPECIAL_24>", true);

  const auto bytes = detail::build_gpt2_byte_pieces();
  for (uint32_t b = 0; b < 256u; ++b) {
    t.tokens[32u + b] = bytes[b];
  }
  for (uint32_t id = 0; id < v; ++id) {
    if (t.tokens[id].empty()) t.tokens[id] = "<unused_" + std::to_string(id) + ">";
  }

  t.loaded = true;
  kps::keel::finalize_tokenizer_table(&t);
  t.eog_ids.insert(2u);
  t.eog_ids.insert(11u);
  return t;
}

// ---------------------------------------------------------------------------
// 2. Engine Concept & Backend Labels
// ---------------------------------------------------------------------------

template <typename Engine>
concept Dory2EngineConcept = requires(
    Engine& e,
    const Engine& ce,
    const kps::keel::dory2::EngineOptions& opts,
    std::span<const int32_t> toks,
    std::span<const kps::keel::dory2::Dory2MediaSpan> spans,
    std::span<const int32_t> opt_ids,
    std::vector<float>* out_logits,
    kps::keel::dory2::DoryTelemetryResult* out_tel,
    std::string& err,
    int32_t slot,
    const std::string& snap_id,
    int32_t& pos_ref) {
  { Engine::kSupportsCausalRewind } -> std::convertible_to<bool>;
  { Engine::kSupportsLoopTelemetry } -> std::convertible_to<bool>;
  { e.load(opts, err) } -> std::convertible_to<bool>;
  { e.shutdown() };
  { ce.is_loaded() } -> std::convertible_to<bool>;
  { ce.config() } -> std::same_as<const kps::keel::dory2::Config&>;
  { ce.options() } -> std::same_as<const kps::keel::dory2::EngineOptions&>;
  { ce.slot_pos(slot) } -> std::convertible_to<int32_t>;
  { ce.tracked_vram_bytes() } -> std::convertible_to<size_t>;
  { e.reset_slot(slot, err) } -> std::convertible_to<bool>;
  { e.snapshot_slot(slot, snap_id, pos_ref, err) } -> std::convertible_to<bool>;
  { e.rewind_slot(slot, snap_id, pos_ref, err) } -> std::convertible_to<bool>;
  { e.forward_sequence_with_telemetry(slot, toks, spans, 4, opt_ids, false, out_logits, out_tel, err) }
      -> std::convertible_to<bool>;
  { e.forward_tokens(slot, toks, 4, out_logits, nullptr, err) } -> std::convertible_to<bool>;
};

template <typename Engine>
[[nodiscard]] inline constexpr const char* dory2_backend_label() noexcept {
  if constexpr (std::is_same_v<Engine, kps::keel::dory2::Dory2AqlEngine>) {
    return "catalyst_aql";
  } else if constexpr (std::is_same_v<Engine, kps::keel::dory2::Dory2CudaEngine>) {
    return "catalyst_cuda";
#if defined(ANNUL_HAS_CATALYST_ZE)
  } else if constexpr (std::is_same_v<Engine, kps::keel::dory2::Dory2ZeEngine>) {
    return "catalyst_ze";
#endif
  } else {
    return "cpu";
  }
}

// ---------------------------------------------------------------------------
// 3. Server Configuration & Dory2MmServer
// ---------------------------------------------------------------------------

struct Dory2MmServerConfig {
  std::string model_alias{"dory2-4b"};
  std::string serve_id{"annul-dory2-serve"};
  std::string bind_host{"127.0.0.1"};
  kps::keel::dory2::EngineOptions eng{};
  kps::keel::dory2::Dory2MmEncoderConfig mm{};
  std::string tokenizer_path;
  std::string adapter_id;
  std::array<uint8_t, 32> adapter_content_sha256{};
  uint64_t max_body_bytes{32ull << 20};
  std::vector<uint8_t> scope_hmac_key;
  bool require_authenticated_scope{false};
  bool allow_synthetic_tokenizer{false};
  uint64_t rng_seed{0xD022026ull};
};

template <typename Engine = kps::keel::dory2::Dory2CpuEngine>
  requires Dory2EngineConcept<Engine>
class Dory2MmServer {
 public:
  explicit Dory2MmServer(Dory2MmServerConfig cfg = {})
      : cfg_(std::move(cfg)),
        created_epoch_(unix_now_seconds()),
        prefix_cache_(64u),
        rng_(cfg_.rng_seed) {}

  ~Dory2MmServer() { shutdown(); }

  Dory2MmServer(const Dory2MmServer&) = delete;
  Dory2MmServer& operator=(const Dory2MmServer&) = delete;

  [[nodiscard]] bool init(std::string& err) {
    std::lock_guard<std::mutex> lk(slot_mu_);
    if (initialized_) return true;

    if (!init_auth_and_seed_check(err)) return false;

    if (!engine_.load(cfg_.eng, err)) return false;

    // Auto-calibrate DeterministicBridge target RMS to Dory 2.0's measured embed_tokens RMS
    // (~0.0195) unless --mm-projector (CheckpointWeights) or explicit --mm-embed-rms was set.
    auto eff_mm = cfg_.mm;
    if (!eff_mm.mm_embed_rms_explicit && eff_mm.mm_projector_path.empty()) {
      float auto_rms = 0.0f;
      std::string rms_err;
      if (engine_.compute_embed_tokens_rms(2048u, auto_rms, rms_err) &&
          std::isfinite(auto_rms) && auto_rms > 0.0f) {
        eff_mm.mm_embed_rms = auto_rms;
      }
    }

    kps::keel::dory2::Dory2AqlEngine* aql_ptr = nullptr;
    if constexpr (std::is_same_v<Engine, kps::keel::dory2::Dory2AqlEngine>) {
      aql_ptr = &engine_;
    }
    if (!encoder_.init(eff_mm, aql_ptr, err)) {
      engine_.shutdown();
      return false;
    }
    cfg_.mm.mm_embed_rms = encoder_.effective_mm_embed_rms();

    if (!load_tokenizer(err)) {
      encoder_.shutdown();
      engine_.shutdown();
      return false;
    }

    finish_init();
    return true;
  }

  // Test helper: allows unit/integration tests to wire a synthetic Dory2CpuEngine
  // (`load_with_loader`), synthetic Dory2MmEncoder (`init_synthetic_for_test`), and
  // optional custom TokenizerTable without requiring checkpoint files on disk.
  template <typename EngineInitFn, typename EncoderInitFn>
  [[nodiscard]] bool init_for_test(
      EngineInitFn&& engine_init_fn,
      EncoderInitFn&& encoder_init_fn,
      std::optional<kps::keel::TokenizerTable> custom_tok,
      std::string& err) {
    std::lock_guard<std::mutex> lk(slot_mu_);
    if (initialized_) return true;

    if (!init_auth_and_seed_check(err)) return false;
    if (!engine_init_fn(engine_, err)) return false;
    if (!encoder_init_fn(encoder_, err)) {
      engine_.shutdown();
      return false;
    }
    if (custom_tok) {
      tok_table_ = std::move(*custom_tok);
    } else if (!cfg_.tokenizer_path.empty()) {
      if (!load_dory2_tokenizer_json(cfg_.tokenizer_path, tok_table_, err)) {
        encoder_.shutdown();
        engine_.shutdown();
        return false;
      }
    } else {
      tok_table_ = make_synthetic_dory2_tokenizer(engine_.config().vocab_size);
    }
    if (!tok_table_.loaded || !tok_table_.encode_ready) {
      err = "Dory2MmServer::init_for_test: tokenizer is not encode_ready";
      encoder_.shutdown();
      engine_.shutdown();
      return false;
    }
    finish_init();
    return true;
  }

  void shutdown() noexcept {
    std::lock_guard<std::mutex> lk(slot_mu_);
    std::lock_guard<std::mutex> elk(engine_mu_);
    // Free auxiliary Pixtral AQL buffers BEFORE shutting down Dory2AqlEngine.
    encoder_.shutdown();
    engine_.shutdown();
    slot_states_.clear();
    snapshot_meta_.clear();
    initialized_ = false;
  }

  [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
  [[nodiscard]] const Dory2MmServerConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] const kps::keel::TokenizerTable& tokenizer() const noexcept { return tok_table_; }
  [[nodiscard]] const Engine& engine() const noexcept { return engine_; }
  [[nodiscard]] const kps::keel::dory2::Dory2MmEncoder& encoder() const noexcept { return encoder_; }
  [[nodiscard]] size_t prefix_cache_size() const { return prefix_cache_.size(); }
  [[nodiscard]] uint64_t slot_epoch(int32_t slot) const {
    return prefix_cache_.slot_epoch(static_cast<uint32_t>(slot));
  }

  void bind_http_edge(HttpEdge& edge) {
    edge.set_chat_request_handler([this](HttpRequest&& req) {
      return handle_chat_request(std::move(req));
    });
    edge.set_completion_request_handler([this](HttpRequest&& req) {
      return handle_completion_request(std::move(req));
    });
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
    edge.set_dory_request_handler([this](HttpRequest&& req) {
      return handle_dory_request(std::move(req));
    });
    edge.set_health_handler([this]() { return health_json(/*include_commit=*/false); });
    edge.set_props_handler([this]() { return props_json(); });
    edge.set_slots_handler([this]() { return slots_json(); });
    edge.set_models_handler([this]() { return models_json(); });
    edge.set_model_utility_handler([this](HttpRequest&& req) {
      return handle_utility_request(std::move(req));
    });
    edge.set_health_note(
        std::string("dory2-mm:") + cfg_.model_alias + ":" + dory2_backend_label<Engine>());
  }

  // -------------------------------------------------------------------------
  // Telemetry & Discovery Routes (/health, /props, /slots, /v1/models)
  // -------------------------------------------------------------------------

  [[nodiscard]] std::string health_json(bool include_commit = true) const {
    const size_t tracked_bytes = engine_.tracked_vram_bytes();
    const uint64_t tracked_mib = static_cast<uint64_t>(tracked_bytes / (1024ull * 1024ull));
    const uint64_t rss = nano_mm::query_process_rss_bytes();
    const bool vis = encoder_.vision_ready();
    const bool aud = encoder_.audio_ready();
    const bool ae = encoder_.audio_event_ready();
    const bool vid = vis && encoder_.ingest_tools().has_ffmpeg();
    const bool pdf = vis && (encoder_.ingest_tools().has_pdftoppm() ||
                             encoder_.ingest_tools().has_mutool());

    std::string out;
    out.reserve(768);
    out += "{\"status\":\"ok\"";
    out += ",\"arch\":\"dory2\"";
    out += ",\"model\":" + nano_mm::json_quote(cfg_.model_alias);
    out += ",\"serve_id\":" + nano_mm::json_quote(cfg_.serve_id);
    out += ",\"backend\":" + nano_mm::json_quote(dory2_backend_label<Engine>());
    out += ",\"vision_backend\":" + nano_mm::json_quote(encoder_.vision_backend_id());
    out += ",\"hidden_size\":" + std::to_string(engine_.config().hidden_size);
    out += ",\"loops\":" + std::to_string(cfg_.eng.default_loops);
    out += ",\"loop_passes\":" + std::to_string(cfg_.eng.default_loops);
    out += ",\"loop_max_passes\":4";
    out += ",\"max_ctx\":" + std::to_string(cfg_.eng.max_ctx);
    out += ",\"max_seq\":" + std::to_string(cfg_.eng.max_ctx);
    out += ",\"mm_embed_rms\":" +
           nano_mm::json_double(static_cast<double>(encoder_.effective_mm_embed_rms()));
    out += ",\"vision_ready\":" + std::string(vis ? "true" : "false");
    out += ",\"audio_ready\":" + std::string(aud ? "true" : "false");
    out += ",\"audio_event_ready\":" + std::string(ae ? "true" : "false");
    out += ",\"supports_causal_rewind\":" +
           std::string(Engine::kSupportsCausalRewind ? "true" : "false");
    out += ",\"supports_loop_telemetry\":" +
           std::string(Engine::kSupportsLoopTelemetry ? "true" : "false");
    out += ",\"tracked_vram_mib\":" + std::to_string(tracked_mib);
    out += ",\"tracked_vram_bytes\":" + std::to_string(tracked_bytes);
    out += ",\"host_rss_bytes\":" + std::to_string(rss);
    out += ",\"media_cache_bytes\":" + std::to_string(encoder_.media_lru_bytes());
    out += ",\"max_body_bytes\":" + std::to_string(cfg_.max_body_bytes);
    out += ",\"modalities\":{\"vision\":" + std::string(vis ? "true" : "false") +
           ",\"audio\":" + std::string(aud ? "true" : "false") +
           ",\"video\":" + std::string(vid ? "true" : "false") +
           ",\"pdf\":" + std::string(pdf ? "true" : "false") + "}";
    if (include_commit) {
      out += ",\"commit\":" + nano_mm::json_quote(kps::keel::annul_commit());
    }
    out += "}";
    return out;
  }

  [[nodiscard]] std::string props_json() const {
    std::string out = health_json(/*include_commit=*/true);
    out.pop_back();
    out += ",\"total_slots\":" + std::to_string(cfg_.eng.num_slots);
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
             ",\"sealed_len\":" + std::to_string(s.sealed_len) +
             ",\"slot_epoch\":" + std::to_string(s.slot_epoch) +
             ",\"in_use\":" + std::string(s.in_use ? "true" : "false") +
             ",\"scope_id\":" + std::to_string(s.scope_id) + "}";
    }
    out += "]";
    return out;
  }

  [[nodiscard]] std::string models_json() const {
    return "{\"object\":\"list\",\"data\":[{\"id\":" + nano_mm::json_quote(cfg_.model_alias) +
           ",\"object\":\"model\",\"created\":" + std::to_string(created_epoch_) +
           ",\"owned_by\":\"annul\"}]}";
  }

  // -------------------------------------------------------------------------
  // HTTP Route Handlers
  // -------------------------------------------------------------------------

  HttpRouteResponse handle_utility_request(HttpRequest&& req) {
    if (!initialized_) {
      return {503, error_json("Dory2MmServer is not initialized", "service_unavailable"),
              "application/json"};
    }
    if (req.target == "/cache/reclaim") {
      std::unique_lock<std::mutex> lk(slot_mu_);
      if (reclaiming_ || active_requests_ > 0) {
        return {503, error_json("all slots busy", "server_busy"), "application/json"};
      }
      for (const auto& s : slot_states_) {
        if (s.in_use) {
          return {503, error_json("all slots busy", "server_busy"), "application/json"};
        }
      }
      reclaiming_ = true;
      lk.unlock();

      std::string rerr;
      {
        std::lock_guard<std::mutex> elk(engine_mu_);
        for (int32_t s = 0; s < cfg_.eng.num_slots; ++s) {
          (void)engine_.reset_slot(s, rerr);
          engine_.erase_slot_snapshots(s);
          const uint64_t new_ep = prefix_cache_.on_slot_reset(static_cast<uint32_t>(s));
          std::lock_guard<std::mutex> slk(slot_mu_);
          auto& sb = slot_states_[static_cast<size_t>(s)];
          sb.seq_len = 0;
          sb.sealed_len = 0;
          sb.slot_epoch = new_ep;
          sb.active_snapshot_id.clear();
          sb.auto_snapshots.clear();
          sb.has_last_tel = false;
          sb.last_tel = {};
          sb.last_logits.clear();
          sb.scope_id = 0;
          erase_slot_snapshots_unlocked(s);
        }
      }

      lk.lock();
      reclaiming_ = false;
      return {200, "{\"ok\":true,\"reclaimed\":true}", "application/json"};
    }
    if (req.target == "/tokenize") {
      kps::keel::gemma4::JsonValue root;
      std::string err;
      if (!kps::keel::gemma4::parse_json(req.body_view(), root, err) || !root.as_object()) {
        return {400, error_json("invalid JSON body", "invalid_request_error"), "application/json"};
      }
      const auto content = root.get_str("content");
      if (!content) {
        return {400, error_json("missing 'content'", "invalid_request_error"), "application/json"};
      }
      const bool add_special = root.get_bool("add_special").value_or(false);
      const bool parse_special = root.get_bool("parse_special").value_or(true);
      std::vector<uint64_t> ids;
      try {
        ids = kps::keel::tokenize(tok_table_, *content, add_special, parse_special);
      } catch (const std::exception& ex) {
        return {400, error_json(ex.what(), "invalid_request_error"), "application/json"};
      }
      return {200, "{\"tokens\":" + detail::fmt_u64_array(ids) + "}", "application/json"};
    }
    return {404, error_json("unknown utility route", "unknown_route"), "application/json"};
  }

  HttpRouteResponse handle_dory_request(HttpRequest&& req) {
    if (!initialized_) {
      return {503, error_json("Dory2MmServer is not initialized", "service_unavailable"),
              "application/json"};
    }
    if (req.target == "/v1/dory/snapshot") {
      return handle_dory_snapshot(std::move(req));
    }
    if (req.target == "/v1/dory/rewind") {
      return handle_dory_rewind(std::move(req));
    }
    if (req.target == "/v1/dory/score") {
      const ChatPathResult r = handle_dory_score(std::move(req));
      return {r.http_status, r.body, "application/json"};
    }
    if (req.target == "/v1/dory/generate") {
      const ChatPathResult r = handle_generation_like(std::move(req), GenRoute::DoryGenerate);
      return {r.http_status, r.body, "application/json"};
    }
    return {404, error_json("unknown /v1/dory route: " + req.target, "unknown_route"),
            "application/json"};
  }

  ChatPathResult handle_chat_request(HttpRequest&& req) {
    return handle_generation_like(std::move(req), GenRoute::ChatCompletions);
  }

  ChatPathResult handle_completion_request(HttpRequest&& req) {
    return handle_generation_like(std::move(req), GenRoute::Completions);
  }

  ChatPathResult handle_decide_request(HttpRequest&& req) {
    return handle_decide_or_advise(std::move(req), /*is_advise=*/false);
  }

  ChatPathResult handle_advise_request(HttpRequest&& req) {
    return handle_decide_or_advise(std::move(req), /*is_advise=*/true);
  }

  ChatPathResult handle_systemone_request(HttpRequest&& req) {
    if (!initialized_) {
      return error_result(503, "Dory2MmServer is not initialized", "service_unavailable");
    }
    kps::keel::gemma4::JsonValue root;
    std::string jerr;
    if (!kps::keel::gemma4::parse_json(req.body_view(), root, jerr) || !root.as_object()) {
      return error_result(400, "request body must be a valid JSON object", "invalid_request_error");
    }
    const auto state =
        root.get_str("state").value_or(root.get_str("input").value_or(std::string_view{}));
    if (state.empty()) {
      return error_result(400, "'state' (or 'input') must be a non-empty string",
                          "invalid_request_error");
    }
    const auto* qobj = root.get("questions") ? root.get("questions")->as_object() : nullptr;
    if (!qobj || qobj->empty()) {
      return error_result(400, "'questions' must be a non-empty JSON object",
                          "invalid_request_error");
    }

    std::string body = "{\"state\":" + nano_mm::json_quote(state) + ",\"questions\":{";
    bool first_q = true;
    for (const auto& [qid, qv] : *qobj) {
      if (!qv.as_object()) {
        return error_result(400, "question '" + qid + "' must be a JSON object",
                            "invalid_request_error");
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
          return error_result(400, "question '" + qid + "' requires 'criteria'",
                              "invalid_request_error");
        }
        if (const auto* co = crit->as_object()) {
          if (const auto opts_it = co->find("options"); opts_it != co->end()) {
            const auto* arr = opts_it->second.as_array();
            if (!arr || arr->empty()) {
              return error_result(400, "question '" + qid + "' has empty choices",
                                  "invalid_request_error");
            }
            crit_json = "{";
            bool first_c = true;
            for (const auto& v : *arr) {
              if (!first_c) crit_json.push_back(',');
              first_c = false;
              crit_json += nano_mm::json_quote(nano_mm::json_value_to_str(v)) + ":\"\"";
            }
            crit_json.push_back('}');
          } else {
            crit_json = "{";
            bool first_c = true;
            std::vector<std::pair<std::string, std::string>> crit_examples;
            for (const auto& [k, v] : *co) {
              std::string desc, ex;
              if (!nano_mm::NanoMmServer::sys1_crit_desc(v, desc, ex)) {
                return error_result(400,
                                    "question '" + qid + "' has malformed criteria for '" + k + "'",
                                    "invalid_request_error");
              }
              if (!ex.empty()) crit_examples.emplace_back(k, ex);
              if (!first_c) crit_json.push_back(',');
              first_c = false;
              crit_json += nano_mm::json_quote(k) + ":" + nano_mm::json_quote(desc);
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
            return error_result(400, "question '" + qid + "' has empty choices",
                                "invalid_request_error");
          }
          crit_json = "{";
          bool first_c = true;
          for (const auto& v : *arr) {
            if (!first_c) crit_json.push_back(',');
            first_c = false;
            crit_json += nano_mm::json_quote(nano_mm::json_value_to_str(v)) + ":\"\"";
          }
          crit_json.push_back('}');
        } else {
          return error_result(400, "question '" + qid + "' requires object or array 'criteria'",
                              "invalid_request_error");
        }
        if (crit_json == "{}") {
          return error_result(400, "question '" + qid + "' has empty choices",
                              "invalid_request_error");
        }
      } else if (qtype == "score") {
        const kps::keel::gemma4::JsonValue::Array* levels = nullptr;
        if (crit && crit->as_object()) {
          levels = crit->get("levels") ? crit->get("levels")->as_array() : nullptr;
        }
        if (!levels || levels->empty()) {
          return error_result(400, "question '" + qid + "' requires non-empty criteria.levels",
                              "invalid_request_error");
        }
        crit_json = "[";
        bool first_c = true;
        for (const auto& v : *levels) {
          if (!first_c) crit_json.push_back(',');
          first_c = false;
          crit_json += nano_mm::json_quote(nano_mm::json_value_to_str(v));
        }
        crit_json.push_back(']');
      } else {
        if (crit && crit->as_object()) {
          crit_json = "{";
          bool first_c = true;
          for (const auto& [k, v] : *crit->as_object()) {
            if (!first_c) crit_json.push_back(',');
            first_c = false;
            crit_json += nano_mm::json_quote(k) + ":" +
                         nano_mm::json_quote(nano_mm::json_value_to_str(v));
          }
          crit_json.push_back('}');
        }
      }
      if (!first_q) body.push_back(',');
      first_q = false;
      body += nano_mm::json_quote(qid) + ":{\"type\":" + nano_mm::json_quote(qtype) +
              ",\"ask\":" + nano_mm::json_quote(ask);
      if (!crit_json.empty()) body += ",\"criteria\":" + crit_json;
      body.push_back('}');
    }
    body += "}" + forward_decide_envelope_fields(root, req.body_view()) + "}";

    HttpRequest sub;
    sub.method = "POST";
    sub.target = "/v1/decide";
    sub.body = std::move(body);
    sub.caller_request_id = req.caller_request_id;
    sub.transport_cancelled = req.transport_cancelled;
    auto res = handle_decide_or_advise(std::move(sub), false);
    if (res.http_status != 200) return res;

    kps::keel::gemma4::JsonValue resp;
    if (!kps::keel::gemma4::parse_json(res.body, resp, jerr) || !resp.as_object()) {
      return error_result(500, "decide pipeline returned an unparseable response", "engine_error");
    }
    const auto* answers = resp.get("answers") ? resp.get("answers")->as_object() : nullptr;
    if (!answers) return error_result(500, "decide pipeline returned no answers", "engine_error");

    std::string out = "{\"model\":" + nano_mm::json_quote(cfg_.model_alias) + ",\"answers\":{";
    bool first_a = true;
    for (const auto& [qid, qv] : *qobj) {
      const auto it = answers->find(qid);
      if (it == answers->end()) {
        return error_result(500, "decide pipeline returned no answer for '" + qid + "'",
                            "engine_error");
      }
      const auto& src = it->second;
      const std::string qtype = std::string(qv.get_str("type").value_or(""));
      if (!first_a) out.push_back(',');
      first_a = false;
      out += nano_mm::json_quote(qid) + ":";
      if (qtype == "noul") {
        const double pyes = src.get_f64("noul").value_or(0.0);
        const double pno = 1.0 - pyes;
        out += "{\"type\":\"noul\",\"value\":" + nano_mm::json_double(pyes) +
               ",\"probability\":" + nano_mm::json_double(pyes) +
               ",\"choice\":" + nano_mm::json_quote(pyes >= pno ? "yes" : "no") +
               ",\"probabilities\":{\"yes\":" + nano_mm::json_double(pyes) +
               ",\"no\":" + nano_mm::json_double(pno) +
               "},\"confidence\":" + nano_mm::json_double(std::max(pyes, pno)) + "}";
      } else if (qtype == "score") {
        const auto* probs = src.get("probabilities") ? src.get("probabilities")->as_object() : nullptr;
        const auto* legend = src.get("legend") ? src.get("legend")->as_object() : nullptr;
        std::string best_level;
        double best_p = -1.0;
        std::string prob_json = "{";
        bool first_p = true;
        if (probs) {
          for (const auto& [idx, pv] : *probs) {
            const double p = pv.as_number() ? *pv.as_number() : 0.0;
            const std::string lvl =
                (legend && legend->count(idx)) ? nano_mm::json_value_to_str(legend->at(idx)) : idx;
            if (p > best_p) { best_p = p; best_level = lvl; }
            if (!first_p) prob_json.push_back(',');
            first_p = false;
            prob_json += nano_mm::json_quote(lvl) + ":" + nano_mm::json_double(p);
          }
        }
        prob_json.push_back('}');
        out += "{\"type\":\"score\",\"score\":" + nano_mm::json_quote(best_level) +
               ",\"choice\":" + nano_mm::json_quote(best_level) +
               ",\"probabilities\":" + prob_json +
               ",\"confidence\":" + nano_mm::json_double(std::max(0.0, best_p)) + "}";
      } else {
        const auto* probs = src.get("probabilities") ? src.get("probabilities")->as_object() : nullptr;
        std::string prob_json = "{";
        bool first_p = true;
        if (probs) {
          for (const auto& [k, pv] : *probs) {
            if (!first_p) prob_json.push_back(',');
            first_p = false;
            prob_json += nano_mm::json_quote(k) + ":" +
                         nano_mm::json_double(pv.as_number() ? *pv.as_number() : 0.0);
          }
        }
        prob_json.push_back('}');
        out += "{\"type\":\"choice\",\"choice\":" +
               nano_mm::json_quote(src.get_str("choice").value_or("")) +
               ",\"probabilities\":" + prob_json +
               ",\"confidence\":" + nano_mm::json_double(src.get_f64("confidence").value_or(0.0)) +
               "}";
      }
    }
    const auto* uobj = resp.get("usage");
    out += "},\"usage\":{\"input_tokens\":" +
           std::to_string(uobj ? uobj->get_i64("input_tokens").value_or(0) : 0) +
           ",\"media_tokens\":" +
           std::to_string(uobj ? uobj->get_i64("media_tokens").value_or(0) : 0) +
           ",\"output_tokens\":0}}";

    ChatPathResult r;
    r.http_status = 200;
    r.body = std::move(out);
    return r;
  }

  ChatPathResult handle_decisions_request(HttpRequest&& req) {
    if (!initialized_) {
      return error_result(503, "Dory2MmServer is not initialized", "service_unavailable");
    }
    kps::keel::gemma4::JsonValue root;
    std::string jerr;
    if (!kps::keel::gemma4::parse_json(req.body_view(), root, jerr) || !root.as_object()) {
      return error_result(400, "request body must be a valid JSON object", "invalid_request_error");
    }
    const auto state =
        root.get_str("input").value_or(root.get_str("state").value_or(std::string_view{}));
    if (state.empty()) {
      return error_result(400, "'input' (or 'state') must be a non-empty string",
                          "invalid_request_error");
    }
    const auto* qarr = root.get("questions") ? root.get("questions")->as_array() : nullptr;
    if (!qarr || qarr->empty()) {
      return error_result(400, "'questions' must be a non-empty array", "invalid_request_error");
    }

    struct DecQ {
      std::string name, type, ask;
      std::vector<std::pair<std::string, std::string>> choices;
    };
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
        return error_result(400, "question '" + dq.name + "' has empty choices",
                            "invalid_request_error");
      }
      for (const auto& [v, _] : dq.choices) {
        if (v.empty()) {
          return error_result(400, "question '" + dq.name + "' has a choice with no value",
                              "invalid_request_error");
        }
      }
      parsed.push_back(std::move(dq));
    }

    std::string body = "{\"state\":" + nano_mm::json_quote(state) + ",\"questions\":{";
    for (size_t i = 0; i < parsed.size(); ++i) {
      if (i) body.push_back(',');
      const auto& dq = parsed[i];
      body += nano_mm::json_quote(dq.name) + ":{\"type\":" + nano_mm::json_quote(dq.type) +
              ",\"ask\":" + nano_mm::json_quote(dq.ask);
      if (!dq.choices.empty()) {
        body += ",\"criteria\":{";
        for (size_t j = 0; j < dq.choices.size(); ++j) {
          if (j) body.push_back(',');
          body += nano_mm::json_quote(dq.choices[j].first) + ":" +
                  nano_mm::json_quote(dq.choices[j].second);
        }
        body.push_back('}');
      }
      body.push_back('}');
    }
    body += "}" + forward_decide_envelope_fields(root, req.body_view()) + "}";

    HttpRequest sub;
    sub.method = "POST";
    sub.target = "/v1/decide";
    sub.body = std::move(body);
    sub.caller_request_id = req.caller_request_id;
    sub.transport_cancelled = req.transport_cancelled;
    auto res = handle_decide_or_advise(std::move(sub), false);
    if (res.http_status != 200) return res;

    kps::keel::gemma4::JsonValue resp;
    if (!kps::keel::gemma4::parse_json(res.body, resp, jerr) || !resp.as_object()) {
      return error_result(500, "decide pipeline returned an unparseable response", "engine_error");
    }
    const auto* answers = resp.get("answers") ? resp.get("answers")->as_object() : nullptr;
    if (!answers) return error_result(500, "decide pipeline returned no answers", "engine_error");

    std::string out = "{\"model\":" + nano_mm::json_quote(cfg_.model_alias) + ",\"answers\":[";
    for (size_t i = 0; i < parsed.size(); ++i) {
      if (i) out.push_back(',');
      const auto& dq = parsed[i];
      const auto it = answers->find(dq.name);
      if (it == answers->end()) {
        return error_result(500, "decide pipeline returned no answer for '" + dq.name + "'",
                            "engine_error");
      }
      const auto& src = it->second;
      if (dq.type == "noul") {
        const double pyes = src.get_f64("noul").value_or(0.0);
        const double pno = 1.0 - pyes;
        out += "{\"type\":\"noul\",\"name\":" + nano_mm::json_quote(dq.name) +
               ",\"value\":" + nano_mm::json_double(pyes) +
               ",\"probability\":" + nano_mm::json_double(pyes) +
               ",\"choice\":" + nano_mm::json_quote(pyes >= pno ? "yes" : "no") +
               ",\"probabilities\":[{\"value\":\"yes\",\"probability\":" +
               nano_mm::json_double(pyes) +
               "},{\"value\":\"no\",\"probability\":" + nano_mm::json_double(pno) +
               "}],\"confidence\":" + nano_mm::json_double(std::max(pyes, pno)) + "}";
      } else {
        const auto* probs = src.get("probabilities") ? src.get("probabilities")->as_object() : nullptr;
        std::string prob_json = "[";
        bool first_p = true;
        std::string best_key;
        double best_p = -1.0;
        if (probs) {
          for (const auto& [k, pv] : *probs) {
            const double p = pv.as_number() ? *pv.as_number() : 0.0;
            if (p > best_p) { best_p = p; best_key = k; }
            if (!first_p) prob_json.push_back(',');
            first_p = false;
            prob_json += "{\"value\":" + nano_mm::json_quote(k) +
                         ",\"probability\":" + nano_mm::json_double(p) + "}";
          }
        }
        prob_json.push_back(']');
        out += "{\"type\":" + nano_mm::json_quote(dq.type) +
               ",\"name\":" + nano_mm::json_quote(dq.name) +
               ",\"choice\":" + nano_mm::json_quote(src.get_str("choice").value_or(best_key));
        if (dq.type == "score") {
          out += ",\"score\":" + nano_mm::json_quote(src.get_str("choice").value_or(best_key));
        }
        out += ",\"probabilities\":" + prob_json +
               ",\"confidence\":" + nano_mm::json_double(std::max(0.0, best_p)) + "}";
      }
    }
    const auto* uobj = resp.get("usage");
    out += "],\"usage\":{\"input_tokens\":" +
           std::to_string(uobj ? uobj->get_i64("input_tokens").value_or(0) : 0) +
           ",\"media_tokens\":" +
           std::to_string(uobj ? uobj->get_i64("media_tokens").value_or(0) : 0) +
           ",\"output_tokens\":0}}";

    ChatPathResult r;
    r.http_status = 200;
    r.body = std::move(out);
    return r;
  }

 private:
  enum class GenRoute : uint8_t {
    ChatCompletions = 0,
    Completions = 1,
    DoryGenerate = 2,
  };

  struct AutoSnapshotRecord {
    std::string id;
    int32_t pos{0};
  };

  struct SlotBookkeeping {
    int32_t slot_id{0};
    bool in_use{false};
    uint64_t scope_id{0};
    uint64_t last_used_seq{0};
    int32_t seq_len{0};
    uint32_t sealed_len{0};
    uint64_t slot_epoch{1ull};
    std::string active_snapshot_id;
    std::vector<AutoSnapshotRecord> auto_snapshots;
    bool has_last_tel{false};
    kps::keel::dory2::DoryTelemetryResult last_tel{};
    std::vector<float> last_logits;
  };

  struct SnapshotMeta {
    int32_t slot_id{0};
    uint64_t slot_epoch{0};
    int32_t pos{0};
  };

  class SlotLease {
   public:
    SlotLease(Dory2MmServer* owner, int32_t slot) noexcept : owner_(owner), slot_(slot) {}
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
        if (static_cast<size_t>(slot_) < owner_->slot_states_.size()) {
          owner_->slot_states_[static_cast<size_t>(slot_)].in_use = false;
        }
      }
      owner_ = nullptr;
      slot_ = -1;
    }

   private:
    Dory2MmServer* owner_{nullptr};
    int32_t slot_{-1};
  };

  class AdmissionLease {
   public:
    explicit AdmissionLease(Dory2MmServer* owner) noexcept : owner_(owner) {}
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
        owner_ = nullptr;
      }
    }

   private:
    Dory2MmServer* owner_{nullptr};
  };

  struct IngestedMediaState {
    std::vector<kps::keel::gemma4::MediaInputPayload> payloads;
    std::vector<kps::keel::dory2::MediaKind> kinds_order;
    std::vector<uint32_t> target_soft_tokens;
    std::string prompt_markers;
    std::string extracted_text;
  };

  [[nodiscard]] bool init_auth_and_seed_check(std::string& err) {
    if (cfg_.eng.default_loops < 1 || cfg_.eng.default_loops > 4) {
      err = "Dory2MmServer: default_loops must be in 1..4";
      return false;
    }
    if (cfg_.scope_hmac_key.empty()) {
      if (const char* env_k = std::getenv("ANNUL_SCOPE_HMAC_KEY"); env_k && *env_k != '\0') {
        if (!nano_mm::parse_scope_hmac_key_spec(env_k, cfg_.scope_hmac_key, err)) {
          return false;
        }
      }
    }
    if (cfg_.require_authenticated_scope && cfg_.scope_hmac_key.empty()) {
      err = "Dory2MmServer: --require-auth-scope requires --scope-hmac-key or ANNUL_SCOPE_HMAC_KEY";
      return false;
    }
    if (!cfg_.scope_hmac_key.empty()) {
      prefix_cache_.set_hmac_key(cfg_.scope_hmac_key);
    }
    return true;
  }

  void finish_init() {
    model_weights_sha256_ = compute_model_weights_sha256();
    const int32_t n_slots = std::max(1, cfg_.eng.num_slots);
    slot_states_.assign(static_cast<size_t>(n_slots), SlotBookkeeping{});
    for (int32_t s = 0; s < n_slots; ++s) {
      slot_states_[static_cast<size_t>(s)].slot_id = s;
      slot_states_[static_cast<size_t>(s)].slot_epoch =
          prefix_cache_.slot_epoch(static_cast<uint32_t>(s));
    }
    snapshot_meta_.clear();
    initialized_ = true;
  }

  [[nodiscard]] bool load_tokenizer(std::string& err) {
    if (!cfg_.tokenizer_path.empty()) {
      return load_dory2_tokenizer_json(cfg_.tokenizer_path, tok_table_, err);
    }
    if (!cfg_.eng.gguf_path.empty()) {
      tok_table_ = kps::keel::load_tokenizer_from_gguf(cfg_.eng.gguf_path);
      if (tok_table_.loaded && tok_table_.encode_ready) {
        tok_table_.eog_ids.insert(2u);
        tok_table_.eog_ids.insert(11u);
        return true;
      }
      const auto gguf_tok =
          std::filesystem::path(cfg_.eng.gguf_path).parent_path() / "tokenizer.json";
      if (std::filesystem::exists(gguf_tok)) {
        if (load_dory2_tokenizer_json(gguf_tok.string(), tok_table_, err)) return true;
      }
    }
    const std::string tok_dir =
        !cfg_.eng.model_dir.empty() ? cfg_.eng.model_dir : cfg_.eng.stock_fallback;
    if (!tok_dir.empty()) {
      const std::string p = tok_dir + "/tokenizer.json";
      if (std::filesystem::exists(p)) {
        return load_dory2_tokenizer_json(p, tok_table_, err);
      }
    }
    if (cfg_.allow_synthetic_tokenizer) {
      tok_table_ = make_synthetic_dory2_tokenizer(engine_.config().vocab_size);
      return true;
    }
    err = "Dory2MmServer: requires a loadable tokenizer (--tokenizer, GGUF, or tokenizer.json)";
    return false;
  }

  [[nodiscard]] std::array<uint8_t, 32> compute_model_weights_sha256() const {
    kps::keel::gemma4::Sha256Hasher h;
    h.update_str("dory2-weights-id-v2");
    h.update_str(dory2_backend_label<Engine>());
    h.update_str(cfg_.model_alias);
    h.update_str(cfg_.eng.model_dir);
    h.update_str(cfg_.eng.gguf_path);
    h.update_str(cfg_.eng.weights_f32_dir);
    h.update_str(cfg_.eng.stock_fallback);
    h.update_u32_le(static_cast<uint32_t>(engine_.config().vocab_size));
    h.update_u32_le(static_cast<uint32_t>(engine_.config().hidden_size));
    auto hash_file_head = [&](const std::string& p, size_t max_read = 65536u) {
      if (p.empty() || !std::filesystem::is_regular_file(p)) return;
      std::error_code ec;
      const auto sz = std::filesystem::file_size(p, ec);
      if (ec) return;
      h.update_str(p);
      h.update_u64_le(static_cast<uint64_t>(sz));
      std::ifstream ifs(p, std::ios::binary);
      if (!ifs) return;
      std::vector<uint8_t> buf(std::min<size_t>(max_read, static_cast<size_t>(sz)));
      if (!buf.empty() && ifs.read(reinterpret_cast<char*>(buf.data()),
                                   static_cast<std::streamsize>(buf.size()))) {
        h.update(buf);
      }
    };
    auto hash_dir_shards = [&](const std::string& dir) {
      if (dir.empty() || !std::filesystem::is_directory(dir)) return;
      hash_file_head(dir + "/model.safetensors.index.json", 262144u);
      hash_file_head(dir + "/config.json", 65536u);
      std::vector<std::string> shards;
      std::error_code ec;
      for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
        if (!ec && de.is_regular_file()) {
          const auto ext = de.path().extension();
          if (ext == ".safetensors" || ext == ".f32") shards.push_back(de.path().string());
        }
      }
      std::sort(shards.begin(), shards.end());
      for (const auto& sp : shards) hash_file_head(sp, 8192u);
    };
    hash_dir_shards(cfg_.eng.model_dir);
    hash_dir_shards(cfg_.eng.weights_f32_dir);
    hash_dir_shards(cfg_.eng.stock_fallback);
    hash_file_head(cfg_.eng.gguf_path, 65536u);
    return h.finalize();
  }

  [[nodiscard]] kps::keel::dory2::Dory2WeightDtypeTag current_weight_dtype_tag() const noexcept {
    constexpr bool kIsGpuEngine =
        std::is_same_v<Engine, kps::keel::dory2::Dory2AqlEngine> ||
        std::is_same_v<Engine, kps::keel::dory2::Dory2CudaEngine>
#if defined(ANNUL_HAS_CATALYST_ZE)
        || std::is_same_v<Engine, kps::keel::dory2::Dory2ZeEngine>
#endif
        ;
    if constexpr (!kIsGpuEngine) {
      return kps::keel::dory2::Dory2WeightDtypeTag::F32;
    } else {
      if (!cfg_.eng.gguf_path.empty()) return kps::keel::dory2::Dory2WeightDtypeTag::FTQ2;
      if (!cfg_.eng.weights_f32_dir.empty()) return kps::keel::dory2::Dory2WeightDtypeTag::F32;
      return kps::keel::dory2::Dory2WeightDtypeTag::BF16;
    }
  }

  [[nodiscard]] bool try_admit_request(std::optional<AdmissionLease>& out) noexcept {
    std::lock_guard<std::mutex> lk(slot_mu_);
    if (reclaiming_ || active_requests_ >= std::max(1, cfg_.eng.num_slots)) {
      return false;
    }
    ++active_requests_;
    out.emplace(this);
    return true;
  }

  std::vector<std::string> erase_slot_snapshots_unlocked(int32_t slot) {
    std::vector<std::string> erased;
    for (auto it = snapshot_meta_.begin(); it != snapshot_meta_.end();) {
      if (it->second.slot_id == slot) {
        erased.push_back(it->first);
        it = snapshot_meta_.erase(it);
      } else {
        ++it;
      }
    }
    if (slot >= 0 && static_cast<size_t>(slot) < slot_states_.size()) {
      auto& autos = slot_states_[static_cast<size_t>(slot)].auto_snapshots;
      for (const auto& rec : autos) erased.push_back(rec.id);
      autos.clear();
    }
    return erased;
  }

  std::vector<std::string> erase_slot_snapshots_above_pos_unlocked(int32_t slot, int32_t pos) {
    std::vector<std::string> erased;
    for (auto it = snapshot_meta_.begin(); it != snapshot_meta_.end();) {
      if (it->second.slot_id == slot && it->second.pos > pos) {
        erased.push_back(it->first);
        it = snapshot_meta_.erase(it);
      } else {
        ++it;
      }
    }
    if (slot >= 0 && static_cast<size_t>(slot) < slot_states_.size()) {
      auto& autos = slot_states_[static_cast<size_t>(slot)].auto_snapshots;
      for (auto it = autos.begin(); it != autos.end();) {
        if (it->pos > pos) {
          erased.push_back(it->id);
          it = autos.erase(it);
        } else {
          ++it;
        }
      }
    }
    return erased;
  }

  void update_surviving_slot_snapshot_epochs_unlocked(int32_t slot, uint64_t new_ep) {
    for (auto& [_, meta] : snapshot_meta_) {
      if (meta.slot_id == slot) meta.slot_epoch = new_ep;
    }
  }

  void record_auto_snapshot_locked(int32_t slot, const std::string& snap_id, int32_t pos) {
    constexpr size_t kMaxAutoSnapshotsPerSlot = 64u;
    std::vector<std::string> to_erase;
    {
      std::lock_guard<std::mutex> slk(slot_mu_);
      if (slot < 0 || static_cast<size_t>(slot) >= slot_states_.size()) return;
      auto& sb = slot_states_[static_cast<size_t>(slot)];
      for (auto it = sb.auto_snapshots.begin(); it != sb.auto_snapshots.end();) {
        if (it->id == snap_id) it = sb.auto_snapshots.erase(it);
        else ++it;
      }
      sb.auto_snapshots.push_back({snap_id, pos});
      while (sb.auto_snapshots.size() > kMaxAutoSnapshotsPerSlot) {
        to_erase.push_back(sb.auto_snapshots.front().id);
        sb.auto_snapshots.erase(sb.auto_snapshots.begin());
      }
    }
    for (const auto& id : to_erase) (void)engine_.erase_snapshot(id);
  }

  void erase_engine_snapshots_list(const std::vector<std::string>& ids) noexcept {
    for (const auto& id : ids) (void)engine_.erase_snapshot(id);
  }

  static int64_t unix_now_seconds() noexcept {
    return static_cast<int64_t>(std::chrono::duration_cast<std::chrono::seconds>(
                                    std::chrono::system_clock::now().time_since_epoch())
                                    .count());
  }

  [[nodiscard]] static bool is_loopback_bind_host(std::string_view host) {
    std::string h = nano_mm::ascii_lower(nano_mm::trim_ws(host));
    if (h.size() >= 2u && h.front() == '[' && h.back() == ']') {
      h = h.substr(1u, h.size() - 2u);
    }
    return h == "127.0.0.1" || h == "::1" || h == "localhost";
  }

  [[nodiscard]] static std::string error_json(std::string_view msg, std::string_view code) {
    return "{\"error\":{\"message\":" + nano_mm::json_quote(msg) +
           ",\"type\":\"dory2_mm_error\",\"code\":" + nano_mm::json_quote(code) + "}}";
  }

  [[nodiscard]] static ChatPathResult error_result(int status, std::string_view msg,
                                                   std::string_view code) {
    ChatPathResult res;
    res.http_status = status;
    res.is_error = true;
    res.body = error_json(msg, code);
    return res;
  }

  [[nodiscard]] static ChatPathResult busy_result() {
    ChatPathResult res;
    res.http_status = 503;
    res.is_error = true;
    res.body = error_json("all slots busy", "server_busy");
    res.response_headers.emplace_back("Retry-After", "1");
    return res;
  }

  [[nodiscard]] bool resolve_scope_auth(
      const HttpRequest& http_req,
      const kps::keel::gemma4::JsonValue& root,
      kps::keel::dory2::ScopeAuthContext& out_scope,
      std::string& out_ns,
      bool& out_allow_shared_cache,
      int& out_status,
      std::string& out_err) const {
    out_scope = kps::keel::dory2::ScopeAuthContext{};
    out_ns = std::string(root.get_str("scope_key").value_or("default"));
    out_scope.caller_id = http_req.caller_request_id.empty() ? out_ns : http_req.caller_request_id;
    out_allow_shared_cache = false;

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
      out_scope.auth_mac = nano_mm::hex_to_sha256(*mac_hex);
      out_scope.scope_id = static_cast<uint64_t>(root.get_i64("scope_id").value_or(1));
      out_scope.authenticated = true;
      if (!prefix_cache_.verify_scope(out_scope, out_err)) {
        out_status = 403;
        return false;
      }
      out_allow_shared_cache = true;
      return true;
    }

    if (cfg_.require_authenticated_scope) {
      out_status = 403;
      out_err = "authenticated scope required before prefix-cache lookup";
      return false;
    }

    if (cfg_.scope_hmac_key.empty() && is_loopback_bind_host(cfg_.bind_host)) {
      out_scope.authenticated = true;
      const auto digest = kps::keel::gemma4::sha256_bytes(std::span<const uint8_t>(
          reinterpret_cast<const uint8_t*>(out_ns.data()), out_ns.size()));
      uint64_t sid = 0u;
      std::memcpy(&sid, digest.data(), sizeof(sid));
      out_scope.scope_id = sid ? sid : 1u;
      out_allow_shared_cache = true;
      return true;
    }

    const uint64_t eph =
        0x8000000000000000ull |
        (ephemeral_scope_seq_.fetch_add(1u, std::memory_order_relaxed) + 1u);
    out_scope.authenticated = false;
    out_scope.scope_id = eph;
    out_ns = "ephemeral:" + std::to_string(eph);
    out_allow_shared_cache = false;
    return true;
  }

  [[nodiscard]] static bool parse_cache_prompt(
      const kps::keel::gemma4::JsonValue& root, bool& out_keeps, std::string& out_err) {
    const auto* v = root.get("cache_prompt");
    if (!v || v->is_null()) return true;
    const auto* b = v->as_bool();
    if (!b) {
      out_err = "cache_prompt must be a boolean";
      return false;
    }
    out_keeps = *b;
    return true;
  }

  [[nodiscard]] bool parse_loops(
      const kps::keel::gemma4::JsonValue& root,
      int32_t& out_loops,
      int& out_status,
      std::string& out_err) const {
    const kps::keel::gemma4::JsonValue* chosen = nullptr;
    for (const char* k : {"loops", "loop_passes", "recurrent_loops"}) {
      if (const auto* v = root.get(k); v && !v->is_null()) {
        if (chosen != nullptr) {
          out_status = 400;
          out_err = "specify only one of 'loops', 'loop_passes', or 'recurrent_loops'";
          return false;
        }
        chosen = v;
      }
    }
    if (!chosen) {
      out_loops = cfg_.eng.default_loops;
      return true;
    }
    const auto* num = chosen->as_number();
    if (!num || !std::isfinite(*num) || std::floor(*num) != *num) {
      out_status = 400;
      out_err = "loops must be an integer in [1, 4]";
      return false;
    }
    const int64_t val = static_cast<int64_t>(std::llround(*num));
    if (val < 1 || val > 4) {
      out_status = 400;
      out_err = "loops (" + std::to_string(val) + ") out of bounds [1, 4]";
      return false;
    }
    out_loops = static_cast<int32_t>(val);
    return true;
  }

  [[nodiscard]] static bool parse_int32_array(
      const kps::keel::gemma4::JsonValue* v,
      std::string_view name,
      std::vector<int32_t>& out,
      std::string& err) {
    out.clear();
    if (!v || v->is_null()) return true;
    const auto* arr = v->as_array();
    if (!arr) {
      err = std::string(name) + " must be a JSON array";
      return false;
    }
    out.reserve(arr->size());
    for (size_t i = 0; i < arr->size(); ++i) {
      const auto* num = (*arr)[i].as_number();
      if (!num || !std::isfinite(*num) || std::floor(*num) != *num) {
        err = std::string(name) + "[" + std::to_string(i) + "] must be an integer";
        return false;
      }
      out.push_back(static_cast<int32_t>(std::llround(*num)));
    }
    return true;
  }

  [[nodiscard]] bool parse_soft_token_override(
      const kps::keel::gemma4::JsonValue& obj,
      uint32_t& out_soft,
      int& http_status,
      std::string& err) const {
    out_soft = 0u;
    const kps::keel::gemma4::JsonValue* sv = obj.get("soft_tokens");
    if (!sv || sv->is_null()) sv = obj.get("target_soft_tokens");
    if (!sv || sv->is_null()) return true;
    const auto* num = sv->as_number();
    const bool is_pixtral =
        (encoder_.active_vision_backend() == kps::keel::dory2::Dory2VisionBackend::Pixtral);
    if (!num || !std::isfinite(*num) || std::floor(*num) != *num || *num < 0.0) {
      http_status = 400;
      err = is_pixtral ? "soft_tokens must be in [16, 4096] or {70,140,280,560,1120}"
                       : "soft_tokens must be in {70,140,280,560,1120}";
      return false;
    }
    const uint32_t u = static_cast<uint32_t>(std::llround(*num));
    if (u != 0u) {
      const bool ok_tier = kps::keel::gemma4::is_valid_visual_soft_tokens(u);
      const bool ok_pix = is_pixtral && (u >= 16u && u <= 4096u && u != 999u);
      if (!ok_tier && !ok_pix) {
        http_status = 400;
        err = "soft_tokens must be in {70,140,280,560,1120}";
        return false;
      }
    }
    out_soft = u;
    return true;
  }

  [[nodiscard]] bool ingest_normalized_media_json(
      const kps::keel::gemma4::JsonValue& media_json,
      uint32_t default_soft_tokens,
      size_t& remaining_bytes,
      size_t& remaining_items,
      IngestedMediaState& out_state,
      int& http_status,
      std::string& err) const {
    if (const auto* arr_empty = media_json.as_array(); arr_empty && arr_empty->empty()) {
      http_status = 200;
      return true;
    }
    if (remaining_items == 0u) {
      http_status = 400;
      err = "media item count exceeds maximum allowed items (" +
            std::to_string(kps::keel::gemma4::kMaxHttpMediaItems) + ")";
      return false;
    }
    if (remaining_bytes == 0u) {
      http_status = 400;
      err = "cumulative decoded media bytes exceeded limit";
      return false;
    }

    // Collect per-item soft_tokens / target_soft_tokens overrides on the raw JSON.
    std::vector<uint32_t> soft_overrides;
    if (media_json.as_object()) {
      uint32_t ov = 0u;
      if (!parse_soft_token_override(media_json, ov, http_status, err)) return false;
      soft_overrides.push_back(ov ? ov : default_soft_tokens);
    } else if (const auto* arr = media_json.as_array()) {
      if (arr->size() > remaining_items) {
        http_status = 400;
        err = "media item count exceeds maximum allowed items (" +
              std::to_string(kps::keel::gemma4::kMaxHttpMediaItems) + ")";
        return false;
      }
      soft_overrides.reserve(arr->size());
      for (const auto& el : *arr) {
        if (!el.as_object()) {
          http_status = 400;
          err = "media[] elements must be JSON objects";
          return false;
        }
        uint32_t ov = 0u;
        if (!parse_soft_token_override(el, ov, http_status, err)) return false;
        soft_overrides.push_back(ov ? ov : default_soft_tokens);
      }
    } else {
      http_status = 400;
      err = "'media' must be a JSON object or array";
      return false;
    }

    kps::keel::gemma4::IngestLimits lim;
    lim.max_bytes =
        std::min<size_t>(remaining_bytes, kps::keel::gemma4::IngestLimits::kHardMaxBytes);
    if (default_soft_tokens > 0u &&
        kps::keel::gemma4::is_valid_visual_soft_tokens(default_soft_tokens)) {
      lim.image_soft_tokens = default_soft_tokens;
      lim.frame_soft_tokens = default_soft_tokens;
    }

    kps::keel::gemma4::HttpMediaIngestResult ing;
    std::string extracted;
    if (!encoder_.ingest_http_media_for_dory2(media_json, lim, ing, extracted, http_status, err)) {
      return false;
    }

    if (ing.total_decoded_bytes > remaining_bytes) {
      http_status = 400;
      err = "cumulative decoded media bytes exceeded limit";
      return false;
    }
    remaining_bytes -= ing.total_decoded_bytes;
    if (media_json.as_array()) {
      remaining_items -= std::min(remaining_items, media_json.as_array()->size());
    } else {
      --remaining_items;
    }

    // Apply item-level soft_tokens overrides across generated visual payloads for each bundle.
    // When AST sidecar runs without audio_tower, ingest_http_media_for_dory2 omits Audio items
    // from ing.payloads while keeping them in ing.bundles[bi].items; skip them here too.
    const bool audio_dropped_for_ast =
        encoder_.audio_event_ready() && !encoder_.audio_ready();
    size_t payload_cursor = 0u;
    for (size_t bi = 0; bi < ing.bundles.size(); ++bi) {
      const uint32_t ov = (bi < soft_overrides.size()) ? soft_overrides[bi] : 0u;
      for (const auto& bitem : ing.bundles[bi].items) {
        if (audio_dropped_for_ast &&
            bitem.kind == kps::keel::gemma4::BundleItemKind::Audio) {
          continue;
        }
        if (payload_cursor >= ing.payloads.size()) break;
        const uint32_t base_soft =
            (payload_cursor < ing.target_soft_tokens.size())
                ? ing.target_soft_tokens[payload_cursor]
                : 0u;
        const uint32_t eff_soft =
            (bitem.kind == kps::keel::gemma4::BundleItemKind::Image && ov > 0u) ? ov : base_soft;
        out_state.payloads.push_back(std::move(ing.payloads[payload_cursor]));
        out_state.kinds_order.push_back(ing.kinds_order[payload_cursor]);
        out_state.target_soft_tokens.push_back(eff_soft);
        ++payload_cursor;
      }
    }
    while (payload_cursor < ing.payloads.size()) {
      out_state.payloads.push_back(std::move(ing.payloads[payload_cursor]));
      out_state.kinds_order.push_back(ing.kinds_order[payload_cursor]);
      out_state.target_soft_tokens.push_back(
          payload_cursor < ing.target_soft_tokens.size()
              ? ing.target_soft_tokens[payload_cursor]
              : default_soft_tokens);
      ++payload_cursor;
    }

    out_state.prompt_markers += ing.prompt_markers;
    if (!extracted.empty()) {
      if (!out_state.extracted_text.empty()) out_state.extracted_text.push_back('\n');
      out_state.extracted_text += extracted;
    }
    http_status = 200;
    return true;
  }

  // Provenance-tracking rendered prompt composing kps::keel::ContentSpan +
  // kps::keel::tokenize_rendered (from rendered_prompt.hpp / tokenizer.hpp):
  // Control tokens (<|im_start|>, <|im_end|>, <s>, </s>, <SPECIAL_18..255>) are
  // parsed ONLY where written by .tmpl(...); message/document bytes in .content(...)
  // encode as ordinary BPE words and can NEVER forge turns or media boundaries.
  struct TrackedPrompt {
    std::string text;
    std::vector<kps::keel::ContentSpan> spans;

    TrackedPrompt& tmpl(std::string_view s) {
      text.append(s);
      return *this;
    }

    TrackedPrompt& content(std::string_view s) {
      if (s.empty()) return *this;
      if (!spans.empty() && spans.back().end == text.size()) {
        spans.back().end += s.size();
      } else {
        spans.push_back({text.size(), text.size() + s.size()});
      }
      text.append(s);
      return *this;
    }

    [[nodiscard]] std::vector<kps::keel::ContentSpan> slice_spans(
        size_t seg_begin, size_t seg_end) const {
      std::vector<kps::keel::ContentSpan> out;
      for (const auto& sp : spans) {
        if (sp.end <= seg_begin) continue;
        if (sp.begin >= seg_end) break;
        const size_t b = std::max(sp.begin, seg_begin) - seg_begin;
        const size_t e = std::min(sp.end, seg_end) - seg_begin;
        if (e > b) out.push_back({b, e});
      }
      return out;
    }
  };

  struct InlinePartPiece {
    std::string markers_tmpl;
    std::string extracted_content;
  };

  [[nodiscard]] bool ingest_openai_content_part(
      const kps::keel::gemma4::JsonValue& part,
      std::string_view pt,
      uint32_t default_soft_tokens,
      size_t& remaining_bytes,
      size_t& remaining_items,
      IngestedMediaState& out_state,
      InlinePartPiece& out_piece,
      int& http_status,
      std::string& err) const {
    out_piece = {};
    IngestedMediaState part_state;

    if (pt == "image_url") {
      const auto* iu = part.get("image_url");
      const auto url = iu ? iu->get_str("url") : std::nullopt;
      if (!url || url->empty()) {
        http_status = 400;
        err = "image_url part missing url";
        return false;
      }
      kps::keel::gemma4::JsonValue::Object norm;
      norm["type"] = kps::keel::gemma4::JsonValue{std::string("image"), {}};
      norm["data"] = kps::keel::gemma4::JsonValue{std::string(*url), {}};
      if (const auto* sv = part.get("soft_tokens")) norm["soft_tokens"] = *sv;
      if (const auto* sv = part.get("target_soft_tokens")) norm["target_soft_tokens"] = *sv;
      if (!ingest_normalized_media_json(
              kps::keel::gemma4::JsonValue{std::move(norm), {}}, default_soft_tokens,
              remaining_bytes, remaining_items, part_state, http_status, err)) {
        return false;
      }
    } else if (pt == "input_audio" ||
               (pt == "audio" && (part.get("input_audio") || part.get("audio")))) {
      const auto* ia = part.get("input_audio") ? part.get("input_audio") : part.get("audio");
      const auto b64 = ia ? (ia->get_str("data") ? ia->get_str("data") : ia->get_str("base64"))
                          : std::nullopt;
      if (!b64 || b64->empty()) {
        http_status = 400;
        err = std::string(pt) + " part missing data";
        return false;
      }
      kps::keel::gemma4::JsonValue::Object norm;
      norm["type"] = kps::keel::gemma4::JsonValue{std::string("audio"), {}};
      norm["format"] = kps::keel::gemma4::JsonValue{
          std::string(ia->get_str("format").value_or("wav")), {}};
      norm["data"] = kps::keel::gemma4::JsonValue{std::string(*b64), {}};
      if (!ingest_normalized_media_json(
              kps::keel::gemma4::JsonValue{std::move(norm), {}}, default_soft_tokens,
              remaining_bytes, remaining_items, part_state, http_status, err)) {
        return false;
      }
    } else {
      if (!ingest_normalized_media_json(
              part, default_soft_tokens, remaining_bytes, remaining_items,
              part_state, http_status, err)) {
        return false;
      }
    }

    for (size_t i = 0; i < part_state.payloads.size(); ++i) {
      out_state.payloads.push_back(std::move(part_state.payloads[i]));
      out_state.kinds_order.push_back(part_state.kinds_order[i]);
      out_state.target_soft_tokens.push_back(part_state.target_soft_tokens[i]);
    }
    out_piece.markers_tmpl = part_state.prompt_markers;
    if (!part_state.extracted_text.empty()) {
      out_piece.extracted_content = "\n" + part_state.extracted_text + "\n";
    }
    return true;
  }

  [[nodiscard]] static bool parse_enable_thinking(const kps::keel::gemma4::JsonValue& root) {
    bool enable_thinking = false;
    if (const auto et = root.get_bool("enable_thinking")) {
      enable_thinking = *et;
    } else if (const auto* ctk = root.get("chat_template_kwargs"); ctk && ctk->as_object()) {
      if (const auto cet = ctk->get_bool("enable_thinking")) {
        enable_thinking = *cet;
      }
    }
    return enable_thinking;
  }

  [[nodiscard]] static bool format_chatml_messages_tracked(
      const kps::keel::gemma4::JsonValue::Array& msgs,
      bool enable_thinking,
      const std::function<bool(const kps::keel::gemma4::JsonValue&, InlinePartPiece&, std::string&)>&
          part_fn,
      const InlinePartPiece& trailing_top_media,
      TrackedPrompt& out_tp,
      std::string& err) {
    out_tp = TrackedPrompt{};
    for (size_t mi = 0; mi < msgs.size(); ++mi) {
      const auto& m = msgs[mi];
      if (!m.as_object()) {
        err = "each message must be a JSON object";
        return false;
      }
      const auto role = m.get_str("role").value_or("user");
      for (unsigned char c : role) {
        if (c < 0x20u || c == 0x7fu) {
          err = "message role contains forbidden control character";
          return false;
        }
      }
      out_tp.tmpl("<|im_start|>").content(role).tmpl("\n");
      const auto* c_val = m.get("content");
      if (c_val && c_val->as_array()) {
        const auto& parts = *c_val->as_array();
        bool array_has_inline_media = false;
        for (const auto& part : parts) {
          if (part.as_object() && part.get_str("type").value_or("") != "text") {
            array_has_inline_media = true;
            break;
          }
        }
        for (const auto& part : parts) {
          if (!part.as_object()) {
            err = "message content part must be a JSON object";
            return false;
          }
          const auto pt = part.get_str("type").value_or("");
          if (pt == "text") {
            if (const auto txt = part.get_str("text")) {
              if (array_has_inline_media) {
                out_tp.content(
                    kps::keel::gemma4::ingest_detail::sanitize_untrusted_mm_delimiters(*txt));
              } else {
                out_tp.content(*txt);
              }
            }
          } else {
            InlinePartPiece piece;
            if (!part_fn(part, piece, err)) return false;
            out_tp.tmpl(piece.markers_tmpl);
            out_tp.content(piece.extracted_content);
          }
        }
      } else if (const auto txt = m.get_str("content")) {
        out_tp.content(*txt);
      }
      if (mi + 1u == msgs.size()) {
        out_tp.tmpl(trailing_top_media.markers_tmpl);
        out_tp.content(trailing_top_media.extracted_content);
      }
      out_tp.tmpl("<|im_end|>\n");
    }
    if (enable_thinking) {
      out_tp.tmpl("<|im_start|>").content("assistant").tmpl("\n<think>\n");
    } else {
      out_tp.tmpl("<|im_start|>").content("assistant").tmpl("\n<think></think>");
    }
    return true;
  }

  [[nodiscard]] bool encode_and_build_sequence(
      const TrackedPrompt& tp,
      const IngestedMediaState& media,
      bool keeps,
      kps::keel::dory2::MultimodalSequence& out_seq,
      std::vector<kps::keel::dory2::MediaInsertionItem>& out_items,
      int& http_status,
      std::string& err) {
    out_items.clear();
    if (!media.payloads.empty()) {
      if (!encoder_.encode_media_payloads(
              media.payloads, media.target_soft_tokens, out_items,
              http_status, err, /*use_cache=*/keeps)) {
        return false;
      }
    }

    std::vector<std::string_view> segments;
    if (!kps::keel::dory2::split_prompt_media_placeholders(
            tp.text, media.kinds_order, segments, http_status, err)) {
      return false;
    }

    std::vector<std::vector<uint32_t>> seg_tokens(segments.size());
    for (size_t i = 0; i < segments.size(); ++i) {
      if (segments[i].empty()) continue;
      const size_t seg_begin = static_cast<size_t>(segments[i].data() - tp.text.data());
      const size_t seg_end = seg_begin + segments[i].size();
      const auto seg_spans = tp.slice_spans(seg_begin, seg_end);
      try {
        const auto ids64 = kps::keel::tokenize_rendered(
            tok_table_, segments[i], seg_spans, /*add_special=*/false);
        seg_tokens[i].reserve(ids64.size());
        for (uint64_t id : ids64) {
          const uint32_t tid = static_cast<uint32_t>(id);
          if (kps::keel::dory2::is_dory2_reserved_mm_token(tid)) {
            http_status = 400;
            err = "reserved multimodal special token is forbidden in text segment";
            return false;
          }
          seg_tokens[i].push_back(tid);
        }
      } catch (const std::exception& ex) {
        http_status = 400;
        err = std::string("tokenization failed: ") + ex.what();
        return false;
      }
    }

    if (!kps::keel::dory2::build_multimodal_sequence(
            seg_tokens, out_items, out_seq, err, kps::keel::dory2::dory2_special_tokens())) {
      http_status = 400;
      return false;
    }

    if (out_seq.token_ids.empty()) {
      http_status = 400;
      err = "empty tokenized input";
      return false;
    }
    if (out_seq.token_ids.size() > static_cast<size_t>(cfg_.eng.max_ctx)) {
      http_status = 400;
      err = "prompt exceeds max_ctx (" + std::to_string(out_seq.token_ids.size()) + " > " +
            std::to_string(cfg_.eng.max_ctx) + ")";
      return false;
    }
    http_status = 200;
    return true;
  }

  [[nodiscard]] bool build_sequence_from_raw_tokens(
      const std::vector<int32_t>& raw_tokens,
      const IngestedMediaState& media,
      bool keeps,
      kps::keel::dory2::MultimodalSequence& out_seq,
      std::vector<kps::keel::dory2::MediaInsertionItem>& out_items,
      int& http_status,
      std::string& err) {
    if (raw_tokens.empty()) {
      http_status = 400;
      err = "empty tokens array";
      return false;
    }
    if (raw_tokens.size() > static_cast<size_t>(cfg_.eng.max_ctx)) {
      http_status = 400;
      err = "tokens exceed max_ctx (" + std::to_string(raw_tokens.size()) + " > " +
            std::to_string(cfg_.eng.max_ctx) + ")";
      return false;
    }
    out_seq = kps::keel::dory2::MultimodalSequence{};
    out_items.clear();

    out_seq.token_ids.reserve(raw_tokens.size());
    out_seq.masked_token_ids.reserve(raw_tokens.size());
    out_seq.multimodal_mask.assign(raw_tokens.size(), 0u);
    out_seq.position_ids.resize(raw_tokens.size());
    for (size_t i = 0; i < raw_tokens.size(); ++i) {
      if (raw_tokens[i] < 0 || raw_tokens[i] >= engine_.config().vocab_size) {
        http_status = 400;
        err = "token id out of range at index " + std::to_string(i);
        return false;
      }
      const uint32_t tid = static_cast<uint32_t>(raw_tokens[i]);
      out_seq.token_ids.push_back(tid);
      out_seq.masked_token_ids.push_back(tid);
      out_seq.position_ids[i] = static_cast<int32_t>(i);
    }

    auto reject_unbacked_mm_placeholders = [&]() -> bool {
      for (size_t i = 0; i < out_seq.token_ids.size(); ++i) {
        if (out_seq.multimodal_mask[i] != 0u) continue;
        const uint32_t tid = out_seq.token_ids[i];
        if (tid == kps::keel::dory2::kDory2ImageTokenId ||
            tid == kps::keel::dory2::kDory2AudioTokenId ||
            tid == kps::keel::dory2::kDory2VideoTokenId) {
          http_status = 400;
          err = "unbacked multimodal placeholder token in raw tokens at index " +
                std::to_string(i);
          return false;
        }
      }
      return true;
    };

    if (media.payloads.empty()) {
      if (!reject_unbacked_mm_placeholders()) return false;
      http_status = 200;
      return true;
    }

    if (!encoder_.encode_media_payloads(
            media.payloads, media.target_soft_tokens, out_items, http_status, err, keeps)) {
      return false;
    }

    // Locate soft-token runs in raw_tokens matching image(20) / audio(23).
    size_t pos = 0u;
    for (size_t mi = 0; mi < out_items.size(); ++mi) {
      const auto& item = out_items[mi];
      const uint32_t target_tok = (item.kind == kps::keel::dory2::MediaKind::Audio)
                                      ? kps::keel::dory2::kDory2AudioTokenId
                                      : kps::keel::dory2::kDory2ImageTokenId;
      while (pos < out_seq.token_ids.size() && out_seq.token_ids[pos] != target_tok) ++pos;
      if (pos + item.num_soft_tokens > out_seq.token_ids.size()) {
        http_status = 400;
        err = "raw tokens do not contain matching soft-token placeholder run for media[" +
              std::to_string(mi) + "]";
        return false;
      }
      for (uint32_t k = 0; k < item.num_soft_tokens; ++k) {
        if (out_seq.token_ids[pos + k] != target_tok) {
          http_status = 400;
          err = "raw tokens soft-token run shorter than encoded media[" +
                std::to_string(mi) + "]";
          return false;
        }
        out_seq.masked_token_ids[pos + k] = kps::keel::dory2::kDory2PadTokenId;
        out_seq.multimodal_mask[pos + k] = 1u;
      }
      kps::keel::dory2::MediaSpanRecord rec;
      rec.kind = item.kind;
      rec.soft_start = static_cast<uint32_t>(pos);
      rec.soft_len = item.num_soft_tokens;
      rec.span_start = rec.soft_start;
      rec.span_len = rec.soft_len;
      rec.content_sha256 = item.content_sha256;
      rec.preproc_params_sha256 = item.preproc_params_sha256;
      rec.preproc_params_hash = item.preproc_params_hash;
      out_seq.media_spans.push_back(rec);
      pos += item.num_soft_tokens;
    }

    if (!reject_unbacked_mm_placeholders()) return false;
    http_status = 200;
    return true;
  }

  [[nodiscard]] kps::keel::dory2::Dory2CacheKeyInput make_cache_key(
      std::string_view scope_ns,
      int32_t loops,
      std::span<const uint32_t> token_ids,
      std::span<const kps::keel::dory2::MediaSpanRecord> media_spans) const {
    kps::keel::dory2::Dory2CacheKeyInput key_in;
    key_in.model_weights_sha256 = model_weights_sha256_;
    key_in.model_revision = kps::keel::dory2::kPinnedRevision;
    key_in.adapter_id = cfg_.adapter_id;
    key_in.adapter_content_sha256 = cfg_.adapter_content_sha256;
    key_in.vision_backend_id = encoder_.vision_backend_id();
    key_in.encoder_weights_sha256 = encoder_.encoder_weights_sha256();
    key_in.projector_sha256 = encoder_.projector_sha256();
    key_in.mm_embed_rms_bits = encoder_.mm_embed_rms_bits();
    key_in.weight_dtype = current_weight_dtype_tag();
    key_in.kv_quant = kps::keel::tq_kv::VellumKvQuantMode::FP16;
    key_in.preproc_version = kps::keel::gemma4::kPreprocVersion;
    key_in.loop_passes = static_cast<uint32_t>(loops);
    key_in.scope_namespace = scope_ns;
    key_in.token_ids = token_ids;
    key_in.media_spans = media_spans;
    return key_in;
  }

  [[nodiscard]] static std::vector<kps::keel::dory2::Dory2MediaSpan> build_engine_spans(
      const kps::keel::dory2::MultimodalSequence& seq,
      const std::vector<kps::keel::dory2::MediaInsertionItem>& items,
      uint32_t offset,
      uint32_t len) {
    std::vector<kps::keel::dory2::Dory2MediaSpan> out;
    const uint32_t end = offset + len;
    for (size_t i = 0; i < seq.media_spans.size() && i < items.size(); ++i) {
      const auto& sp = seq.media_spans[i];
      const uint32_t sp_end = sp.soft_start + sp.soft_len;
      if (sp_end <= offset || sp.soft_start >= end) continue;
      const uint32_t ov_start = std::max(sp.soft_start, offset);
      const uint32_t ov_end = std::min(sp_end, end);
      kps::keel::dory2::Dory2MediaSpan ms;
      ms.soft_start = ov_start - offset;
      ms.soft_len = ov_end - ov_start;
      ms.embeddings = items[i].embeddings.data() +
                      static_cast<size_t>(ov_start - sp.soft_start) * 3072u;
      out.push_back(ms);
    }
    return out;
  }

  // Executes chunked prefill under engine_mu_ with cooperative transport_cancelled()
  // checking between chunks and epoch-fenced rollback/reset on cancel.
  [[nodiscard]] bool run_chunked_prefill_locked(
      int32_t slot,
      const kps::keel::dory2::MultimodalSequence& seq,
      const std::vector<kps::keel::dory2::MediaInsertionItem>& items,
      uint32_t seq_start_offset,
      uint32_t seq_end_offset,
      uint32_t slot_write_base,
      int32_t loops,
      std::span<const int32_t> option_token_ids,
      bool compute_z3_full,
      bool want_logits,
      bool want_tel,
      const std::function<bool()>& transport_cancelled,
      std::vector<float>* out_last_logits,
      kps::keel::dory2::DoryTelemetryResult* out_tel,
      int& out_status,
      std::string& out_err) {
    const uint32_t chunk_sz = static_cast<uint32_t>(std::max<int32_t>(1, cfg_.eng.max_chunk));
    const uint32_t total = seq_end_offset - seq_start_offset;
    const int64_t slot_shift =
        static_cast<int64_t>(slot_write_base) - static_cast<int64_t>(seq_start_offset);
    uint32_t cur = 0u;
    while (cur < total) {
      if (transport_cancelled && transport_cancelled()) {
        out_status = 499;
        out_err = "client disconnected during prefill";
        return false;
      }
      const uint32_t take = std::min(chunk_sz, total - cur);
      const uint32_t seq_off = seq_start_offset + cur;
      const uint32_t write_pos = slot_write_base + cur;
      const bool is_last = (cur + take == total);

      std::vector<int32_t> chunk_toks(take);
      for (uint32_t k = 0; k < take; ++k) {
        chunk_toks[k] = static_cast<int32_t>(seq.masked_token_ids[seq_off + k]);
      }
      const auto chunk_spans = build_engine_spans(seq, items, seq_off, take);

      if (!engine_.forward_sequence_with_telemetry(
              slot,
              chunk_toks,
              chunk_spans,
              loops,
              is_last ? option_token_ids : std::span<const int32_t>{},
              is_last ? compute_z3_full : false,
              (is_last && want_logits) ? out_last_logits : nullptr,
              (is_last && want_tel) ? out_tel : nullptr,
              out_err)) {
        out_status = 500;
        return false;
      }

      // Sync residency tracking in slot-absolute coordinates, including chunk-crossing
      // media spans whose end falls inside `(write_pos, write_pos + take]`.
      std::vector<kps::keel::dory2::MediaSpanRecord> rel_spans;
      for (const auto& sp : seq.media_spans) {
        const int64_t abs_span_start = static_cast<int64_t>(sp.span_start) + slot_shift;
        const int64_t abs_soft_start = static_cast<int64_t>(sp.soft_start) + slot_shift;
        if (abs_span_start < 0 || abs_soft_start < 0) continue;
        const uint64_t abs_end =
            static_cast<uint64_t>(abs_span_start) + static_cast<uint64_t>(sp.span_len);
        if (abs_end > write_pos && abs_end <= static_cast<uint64_t>(write_pos) + take) {
          auto shifted = sp;
          shifted.span_start = static_cast<uint32_t>(abs_span_start);
          shifted.soft_start = static_cast<uint32_t>(abs_soft_start);
          rel_spans.push_back(shifted);
        }
      }
      const uint64_t new_ep = prefix_cache_.note_slot_write(
          static_cast<uint32_t>(slot),
          write_pos,
          std::span<const uint32_t>(seq.token_ids.data() + seq_off, take),
          rel_spans);
      std::vector<std::string> erased_snaps;
      {
        std::lock_guard<std::mutex> slk(slot_mu_);
        auto& sb = slot_states_[static_cast<size_t>(slot)];
        const uint64_t prev_ep = sb.slot_epoch;
        sb.slot_epoch = new_ep;
        sb.seq_len = engine_.slot_pos(slot);
        sb.sealed_len = write_pos + take;
        erased_snaps = erase_slot_snapshots_above_pos_unlocked(
            slot, static_cast<int32_t>(write_pos));
        if (new_ep != prev_ep) {
          update_surviving_slot_snapshot_epochs_unlocked(slot, new_ep);
        }
      }
      erase_engine_snapshots_list(erased_snaps);

      cur += take;
    }
    out_status = 200;
    return true;
  }

  // Safely rolls back or resets a slot upon cancellation or execution failure.
  void rollback_or_reset_slot_locked(
      int32_t slot,
      uint64_t pre_epoch,
      int32_t pre_pos,
      std::string_view pre_snap_id) {
    std::string rerr;
    if constexpr (Engine::kSupportsCausalRewind) {
      bool can_rewind = false;
      if (!pre_snap_id.empty()) {
        std::string cerr;
        if (pre_pos > 0 &&
            prefix_cache_.can_rewind_slot(
                static_cast<uint32_t>(slot), pre_epoch,
                static_cast<uint32_t>(pre_pos), pre_snap_id, cerr)) {
          can_rewind = true;
        } else {
          std::lock_guard<std::mutex> slk(slot_mu_);
          const auto sit = snapshot_meta_.find(std::string(pre_snap_id));
          const uint64_t live_ep = slot_states_[static_cast<size_t>(slot)].slot_epoch;
          if (sit != snapshot_meta_.end() &&
              sit->second.slot_id == slot &&
              sit->second.slot_epoch == live_ep &&
              sit->second.pos <= engine_.slot_pos(slot)) {
            can_rewind = true;
          }
        }
      }
      if (can_rewind) {
        int32_t rewound_pos = 0;
        if (engine_.rewind_slot(slot, std::string(pre_snap_id), rewound_pos, rerr)) {
          std::vector<std::string> erased_snaps;
          {
            std::lock_guard<std::mutex> slk(slot_mu_);
            erased_snaps = erase_slot_snapshots_above_pos_unlocked(slot, rewound_pos);
          }
          erase_engine_snapshots_list(erased_snaps);
          const uint64_t new_ep = prefix_cache_.note_slot_write(
              static_cast<uint32_t>(slot), static_cast<uint32_t>(rewound_pos), {}, {});
          std::lock_guard<std::mutex> slk(slot_mu_);
          auto& sb = slot_states_[static_cast<size_t>(slot)];
          sb.slot_epoch = new_ep;
          sb.seq_len = rewound_pos;
          sb.sealed_len = std::min(sb.sealed_len, static_cast<uint32_t>(rewound_pos));
          update_surviving_slot_snapshot_epochs_unlocked(slot, new_ep);
          return;
        }
      }
    }
    (void)engine_.reset_slot(slot, rerr);
    (void)engine_.erase_slot_snapshots(slot);
    const uint64_t new_ep = prefix_cache_.on_slot_reset(static_cast<uint32_t>(slot));
    std::lock_guard<std::mutex> slk(slot_mu_);
    auto& sb = slot_states_[static_cast<size_t>(slot)];
    sb.slot_epoch = new_ep;
    sb.seq_len = 0;
    sb.sealed_len = 0;
    sb.active_snapshot_id.clear();
    sb.has_last_tel = false;
    sb.last_tel = {};
    sb.last_logits.clear();
    (void)erase_slot_snapshots_unlocked(slot);
  }

  // Executes cached or cold prefill for a sequence, acquiring a slot lease and engine_mu_.
  [[nodiscard]] bool execute_prefill_with_cache(
      const kps::keel::dory2::ScopeAuthContext& scope,
      std::string_view scope_ns,
      bool allow_shared_cache,
      std::optional<int32_t> explicit_slot,
      std::optional<bool> explicit_reset,
      std::string_view explicit_snapshot_id,
      std::string_view explicit_save_snapshot_id,
      const kps::keel::dory2::MultimodalSequence& seq,
      const std::vector<kps::keel::dory2::MediaInsertionItem>& items,
      int32_t loops,
      std::span<const int32_t> option_token_ids,
      bool compute_z3_full,
      bool want_logits,
      bool want_tel,
      const std::function<bool()>& transport_cancelled,
      int32_t& out_slot,
      std::optional<SlotLease>& out_lease,
      std::vector<float>& out_logits,
      kps::keel::dory2::DoryTelemetryResult& out_tel,
      uint32_t& out_cached_tokens,
      int& out_status,
      std::string& out_err) {
    out_cached_tokens = 0u;
    out_slot = -1;
    out_lease.reset();

    if (transport_cancelled && transport_cancelled()) {
      out_status = 499;
      out_err = "request cancelled before prefill";
      return false;
    }

    const auto key_in = make_cache_key(scope_ns, loops, seq.token_ids, seq.media_spans);

    // 1. Choose slot (non-blocking) and optionally consult epoch-fenced prefix cache.
    int32_t slot = -1;
    uint32_t reuse_len = 0u;
    uint64_t reuse_epoch = 0ull;
    std::string reuse_snap_id;
    bool exact_hit_ready = false;
    bool exact_payload_cached = false;

    {
      std::lock_guard<std::mutex> slk(slot_mu_);
      if (reclaiming_) {
        out_status = 503;
        out_err = "all slots busy";
        return false;
      }

      if (explicit_slot) {
        if (*explicit_slot < 0 || *explicit_slot >= static_cast<int32_t>(slot_states_.size())) {
          out_status = 400;
          out_err = "invalid slot index";
          return false;
        }
        if (slot_states_[static_cast<size_t>(*explicit_slot)].in_use) {
          out_status = 503;
          out_err = "requested slot is busy";
          return false;
        }
        slot = *explicit_slot;
      } else {
        kps::keel::dory2::Dory2PrefixLookupResult lcp_res;
        if (allow_shared_cache && Engine::kSupportsCausalRewind) {
          lcp_res = prefix_cache_.find_lcp(scope, key_in);
          if (lcp_res.auth_rejected) {
            out_status = 403;
            out_err = lcp_res.error;
            return false;
          }
        }

        if (lcp_res.hit && lcp_res.rewind_allowed &&
            lcp_res.slot_id < slot_states_.size()) {
          const auto& cand = slot_states_[lcp_res.slot_id];
          if (!cand.in_use && cand.scope_id == scope.scope_id &&
              cand.slot_epoch == lcp_res.slot_epoch) {
            slot = static_cast<int32_t>(lcp_res.slot_id);
            reuse_len = lcp_res.matched_len;
            reuse_epoch = lcp_res.slot_epoch;
            reuse_snap_id = lcp_res.snapshot_id;
          }
        }
        if (slot < 0) {
          for (const auto& cand : slot_states_) {
            if (!cand.in_use && cand.seq_len == 0) {
              slot = cand.slot_id;
              break;
            }
          }
        }
        if (slot < 0) {
          uint64_t best_lru = std::numeric_limits<uint64_t>::max();
          for (const auto& cand : slot_states_) {
            if (!cand.in_use && cand.last_used_seq < best_lru) {
              best_lru = cand.last_used_seq;
              slot = cand.slot_id;
            }
          }
        }
      }

      if (slot < 0) {
        out_status = 503;
        out_err = "all slots busy";
        return false;
      }

      auto& sb = slot_states_[static_cast<size_t>(slot)];
      sb.in_use = true;
      sb.last_used_seq = ++slot_lru_clock_;
      if (reuse_len == static_cast<uint32_t>(seq.token_ids.size()) &&
          sb.sealed_len == reuse_len &&
          (!want_logits || !sb.last_logits.empty()) &&
          (!want_tel || (sb.has_last_tel && sb.last_tel.option_token_ids.size() == option_token_ids.size() &&
                         std::equal(sb.last_tel.option_token_ids.begin(),
                                    sb.last_tel.option_token_ids.end(),
                                    option_token_ids.begin()) &&
                         (!compute_z3_full || sb.last_tel.has_z3_full)))) {
        exact_payload_cached = true;
        out_logits = sb.last_logits;
        out_tel = sb.last_tel;
        if (sb.seq_len == static_cast<int32_t>(reuse_len)) {
          exact_hit_ready = true;
        }
      }
    }

    out_slot = slot;
    out_lease.emplace(this, slot);

    if (exact_hit_ready && explicit_snapshot_id.empty() && !explicit_reset.value_or(false)) {
      out_cached_tokens = reuse_len;
      out_status = 200;
      return true;
    }

    std::lock_guard<std::mutex> elk(engine_mu_);

    // Explicit snapshot rewind (/v1/dory/score or /v1/dory/generate) takes precedence.
    if (!explicit_snapshot_id.empty()) {
      if constexpr (!Engine::kSupportsCausalRewind) {
        out_status = 501;
        out_err = "snapshot/rewind requires causal rewind support";
        return false;
      } else {
        uint64_t live_ep = 0;
        {
          std::lock_guard<std::mutex> slk(slot_mu_);
          const auto sit = snapshot_meta_.find(std::string(explicit_snapshot_id));
          if (sit == snapshot_meta_.end()) {
            out_status = 404;
            out_err = "unknown snapshot_id: " + std::string(explicit_snapshot_id);
            return false;
          }
          live_ep = slot_states_[static_cast<size_t>(slot)].slot_epoch;
          if (sit->second.slot_id != slot || sit->second.slot_epoch != live_ep ||
              sit->second.pos > engine_.slot_pos(slot)) {
            out_status = 409;
            out_err = "stale snapshot_id rejected by slot_epoch fence";
            return false;
          }
        }
        int32_t rpos = 0;
        if (!engine_.rewind_slot(slot, std::string(explicit_snapshot_id), rpos, out_err)) {
          out_status = 404;
          return false;
        }
        std::vector<std::string> erased_snaps;
        {
          std::lock_guard<std::mutex> slk(slot_mu_);
          erased_snaps = erase_slot_snapshots_above_pos_unlocked(slot, rpos);
        }
        erase_engine_snapshots_list(erased_snaps);
        const uint64_t new_ep = prefix_cache_.note_slot_write(
            static_cast<uint32_t>(slot), static_cast<uint32_t>(rpos), {}, {});
        {
          std::lock_guard<std::mutex> slk(slot_mu_);
          auto& sb = slot_states_[static_cast<size_t>(slot)];
          sb.slot_epoch = new_ep;
          sb.seq_len = rpos;
          sb.sealed_len = std::min(sb.sealed_len, static_cast<uint32_t>(rpos));
          update_surviving_slot_snapshot_epochs_unlocked(slot, new_ep);
        }
        // `seq` is the suffix starting at `rpos`.
        if (!run_chunked_prefill_locked(
                slot, seq, items, 0u, static_cast<uint32_t>(seq.token_ids.size()),
                static_cast<uint32_t>(rpos),
                loops, option_token_ids, compute_z3_full, want_logits, want_tel,
                transport_cancelled, &out_logits, &out_tel, out_status, out_err)) {
          rollback_or_reset_slot_locked(slot, new_ep, rpos, explicit_snapshot_id);
          return false;
        }
        if (!explicit_save_snapshot_id.empty()) {
          int32_t spos = 0;
          if (!engine_.snapshot_slot(slot, std::string(explicit_save_snapshot_id), spos, out_err)) {
            out_status = 500;
            return false;
          }
          std::lock_guard<std::mutex> slk(slot_mu_);
          snapshot_meta_[std::string(explicit_save_snapshot_id)] = {
              slot, slot_states_[static_cast<size_t>(slot)].slot_epoch, spos};
        }
        out_status = 200;
        return true;
      }
    }

    // Explicit continuation (`reset: false`) appends directly at current slot_pos.
    if (explicit_reset.has_value() && !*explicit_reset) {
      const int32_t pre_pos = engine_.slot_pos(slot);
      const uint64_t pre_ep = prefix_cache_.slot_epoch(static_cast<uint32_t>(slot));
      std::string pre_snap;
      {
        std::lock_guard<std::mutex> slk(slot_mu_);
        const uint64_t live_ep = slot_states_[static_cast<size_t>(slot)].slot_epoch;
        for (const auto& [sid, meta] : snapshot_meta_) {
          if (meta.slot_id == slot && meta.slot_epoch == live_ep && meta.pos == pre_pos) {
            pre_snap = sid;
            break;
          }
        }
      }
      if (!run_chunked_prefill_locked(
              slot, seq, items, 0u, static_cast<uint32_t>(seq.token_ids.size()),
              static_cast<uint32_t>(pre_pos),
              loops, option_token_ids, compute_z3_full, want_logits, want_tel,
              transport_cancelled, &out_logits, &out_tel, out_status, out_err)) {
        rollback_or_reset_slot_locked(slot, pre_ep, pre_pos, pre_snap);
        return false;
      }
      if (!explicit_save_snapshot_id.empty() && Engine::kSupportsCausalRewind) {
        int32_t spos = 0;
        if (!engine_.snapshot_slot(slot, std::string(explicit_save_snapshot_id), spos, out_err)) {
          out_status = 500;
          return false;
        }
        std::lock_guard<std::mutex> slk(slot_mu_);
        snapshot_meta_[std::string(explicit_save_snapshot_id)] = {
            slot, slot_states_[static_cast<size_t>(slot)].slot_epoch, spos};
      }
      out_status = 200;
      return true;
    }

    // Automatic epoch-fenced prefix cache path:
    uint64_t active_epoch = 0ull;
    std::string active_snap;
    if (reuse_len > 0u && Engine::kSupportsCausalRewind) {
      std::string cerr;
      if (prefix_cache_.can_rewind_slot(
              static_cast<uint32_t>(slot), reuse_epoch, reuse_len, reuse_snap_id, cerr)) {
        int32_t rpos = 0;
        if (engine_.rewind_slot(slot, reuse_snap_id, rpos, cerr) &&
            rpos == static_cast<int32_t>(reuse_len)) {
          std::vector<std::string> erased_snaps;
          {
            std::lock_guard<std::mutex> slk(slot_mu_);
            erased_snaps = erase_slot_snapshots_above_pos_unlocked(slot, rpos);
          }
          erase_engine_snapshots_list(erased_snaps);
          active_epoch = reuse_epoch;
          active_snap = reuse_snap_id;
          out_cached_tokens = reuse_len;
          // Trim any unsealed decode tail > rpos without disturbing sealed entries <= rpos.
          const uint64_t trimmed_ep = prefix_cache_.note_slot_write(
              static_cast<uint32_t>(slot), static_cast<uint32_t>(rpos), {}, {});
          {
            std::lock_guard<std::mutex> slk(slot_mu_);
            auto& sb = slot_states_[static_cast<size_t>(slot)];
            sb.slot_epoch = trimmed_ep;
            sb.seq_len = rpos;
          }
          if (exact_payload_cached &&
              reuse_len == static_cast<uint32_t>(seq.token_ids.size()) &&
              explicit_save_snapshot_id.empty()) {
            out_status = 200;
            return true;
          }
        } else {
          reuse_len = 0u;
        }
      } else {
        reuse_len = 0u;
      }
    } else {
      reuse_len = 0u;
    }

    // If reusing exact full prompt without cached logits/telemetry (for ANY length >= 1),
    // re-evaluate from cold so out_logits / out_tel are always populated.
    if (reuse_len == static_cast<uint32_t>(seq.token_ids.size()) && reuse_len >= 1u) {
      reuse_len = 0u;
      out_cached_tokens = 0u;
    }

    if (reuse_len == 0u) {
      if (!engine_.reset_slot(slot, out_err)) {
        out_status = 500;
        return false;
      }
      (void)engine_.erase_slot_snapshots(slot);
      active_epoch = prefix_cache_.on_slot_reset(static_cast<uint32_t>(slot));
      {
        std::lock_guard<std::mutex> slk(slot_mu_);
        auto& sb = slot_states_[static_cast<size_t>(slot)];
        sb.scope_id = scope.scope_id;
        sb.slot_epoch = active_epoch;
        sb.seq_len = 0;
        sb.sealed_len = 0;
        sb.active_snapshot_id.clear();
        sb.has_last_tel = false;
        sb.last_logits.clear();
        (void)erase_slot_snapshots_unlocked(slot);
      }
    }

    // Optional pre-media prefix hoisting (saves a snapshot strictly before media_spans[0]).
    uint32_t cursor = reuse_len;
    const uint32_t hoist_len =
        (Engine::kSupportsCausalRewind && allow_shared_cache && reuse_len == 0u &&
         !seq.media_spans.empty())
            ? kps::keel::dory2::Dory2MmPrefixCache::pre_media_hoist_length(
                  static_cast<uint32_t>(seq.token_ids.size()), seq.media_spans)
            : 0u;

    if (hoist_len >= 16u && hoist_len < static_cast<uint32_t>(seq.token_ids.size())) {
      if (!run_chunked_prefill_locked(
              slot, seq, items, 0u, hoist_len, 0u, loops, {}, false, false, false,
              transport_cancelled, nullptr, nullptr, out_status, out_err)) {
        rollback_or_reset_slot_locked(slot, active_epoch, 0, {});
        return false;
      }
      const std::string hoist_snap =
          "auto_s" + std::to_string(slot) + "_p" + std::to_string(hoist_len) +
          "_e" + std::to_string(active_epoch);
      int32_t spos = 0;
      if (engine_.snapshot_slot(slot, hoist_snap, spos, out_err)) {
        record_auto_snapshot_locked(slot, hoist_snap, spos);
        const auto hoist_key = make_cache_key(
            scope_ns, loops,
            std::span<const uint32_t>(seq.token_ids.data(), hoist_len), {});
        std::string perr;
        (void)prefix_cache_.publish_sealed(scope, hoist_key, static_cast<uint32_t>(slot),
                                           hoist_snap, perr);
        active_snap = hoist_snap;
      }
      cursor = hoist_len;
    }

    if (cursor < static_cast<uint32_t>(seq.token_ids.size())) {
      if (!run_chunked_prefill_locked(
              slot, seq, items, cursor, static_cast<uint32_t>(seq.token_ids.size()),
              cursor, loops, option_token_ids, compute_z3_full, want_logits, want_tel,
              transport_cancelled, &out_logits, &out_tel, out_status, out_err)) {
        rollback_or_reset_slot_locked(slot, active_epoch, static_cast<int32_t>(cursor), active_snap);
        return false;
      }
    }

    // Seal completed prompt into epoch-fenced prefix cache when shared cache is allowed.
    if (allow_shared_cache && Engine::kSupportsCausalRewind) {
      const uint32_t full_len = static_cast<uint32_t>(seq.token_ids.size());
      const uint64_t live_ep = prefix_cache_.slot_epoch(static_cast<uint32_t>(slot));
      const std::string full_snap =
          "auto_s" + std::to_string(slot) + "_p" + std::to_string(full_len) +
          "_e" + std::to_string(live_ep);
      int32_t spos = 0;
      if (engine_.snapshot_slot(slot, full_snap, spos, out_err)) {
        record_auto_snapshot_locked(slot, full_snap, spos);
        std::string perr;
        (void)prefix_cache_.publish_sealed(
            scope, key_in, static_cast<uint32_t>(slot), full_snap, perr);
        // Re-publish any shared pre-media hoist prefix under live_ep if reuse overwrote suffix.
        if (reuse_len > 0u && reuse_len < full_len && !reuse_snap_id.empty()) {
          if (!kps::keel::dory2::is_inside_media_span(reuse_len, seq.media_spans)) {
            std::vector<kps::keel::dory2::MediaSpanRecord> pre_spans;
            for (const auto& sp : seq.media_spans) {
              if (sp.span_start + sp.span_len <= reuse_len) pre_spans.push_back(sp);
            }
            const auto pre_full_key = make_cache_key(
                scope_ns, loops,
                std::span<const uint32_t>(seq.token_ids.data(), reuse_len), pre_spans);
            (void)prefix_cache_.publish_sealed(
                scope, pre_full_key, static_cast<uint32_t>(slot), reuse_snap_id, perr);
          }
        }
        std::lock_guard<std::mutex> slk(slot_mu_);
        auto& sb = slot_states_[static_cast<size_t>(slot)];
        sb.scope_id = scope.scope_id;
        sb.slot_epoch = live_ep;
        sb.seq_len = spos;
        sb.sealed_len = full_len;
        sb.active_snapshot_id = full_snap;
        sb.has_last_tel = want_tel;
        if (want_tel) sb.last_tel = out_tel;
        if (want_logits) sb.last_logits = out_logits;
      }
    }

    if (!explicit_save_snapshot_id.empty()) {
      if constexpr (Engine::kSupportsCausalRewind) {
        int32_t spos = 0;
        if (!engine_.snapshot_slot(slot, std::string(explicit_save_snapshot_id), spos, out_err)) {
          out_status = 500;
          return false;
        }
        std::lock_guard<std::mutex> slk(slot_mu_);
        snapshot_meta_[std::string(explicit_save_snapshot_id)] = {
            slot, slot_states_[static_cast<size_t>(slot)].slot_epoch, spos};
      }
    }

    out_status = 200;
    return true;
  }

  [[nodiscard]] int32_t sample_logits_locked(
      const std::vector<float>& logits,
      double temperature,
      double top_p,
      std::mt19937_64* custom_rng = nullptr) {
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
    double r = dist(custom_rng ? *custom_rng : rng_);
    for (const auto& kv : probs) {
      r -= kv.first;
      if (r <= 0.0) return kv.second;
    }
    return probs.back().second;
  }

  [[nodiscard]] static std::vector<float> slice_option_logits(
      const std::vector<float>& logits, std::span<const int32_t> opt_ids) {
    std::vector<float> res;
    res.reserve(opt_ids.size());
    for (int32_t tok : opt_ids) {
      res.push_back((tok >= 0 && static_cast<size_t>(tok) < logits.size())
                        ? logits[static_cast<size_t>(tok)]
                        : -1e30f);
    }
    return res;
  }

  HttpRouteResponse handle_dory_snapshot(HttpRequest&& http_req) {
    if constexpr (!Engine::kSupportsCausalRewind) {
      (void)http_req;
      return {501, error_json("snapshot requires causal rewind support", "not_implemented"),
              "application/json"};
    } else {
      kps::keel::gemma4::JsonValue root;
      std::string jerr;
      if (!kps::keel::gemma4::parse_json(http_req.body_view(), root, jerr) || !root.as_object()) {
        return {400, error_json("malformed JSON request body", "invalid_request_error"),
                "application/json"};
      }
      const std::string snap_id = root.get_str("snapshot_id")
                                      ? std::string(*root.get_str("snapshot_id"))
                                      : (root.get_i64("snapshot_id")
                                             ? std::to_string(*root.get_i64("snapshot_id"))
                                             : std::string());
      if (snap_id.empty()) {
        return {400, error_json("snapshot_id is required", "invalid_request_error"),
                "application/json"};
      }
      const int32_t slot = static_cast<int32_t>(root.get_i64("slot").value_or(0));
      std::optional<AdmissionLease> admission;
      if (!try_admit_request(admission)) {
        return {503, error_json("all slots busy", "server_busy"), "application/json"};
      }
      std::optional<SlotLease> lease;
      {
        std::lock_guard<std::mutex> slk(slot_mu_);
        if (slot < 0 || static_cast<size_t>(slot) >= slot_states_.size()) {
          return {400, error_json("invalid slot index", "invalid_request_error"),
                  "application/json"};
        }
        auto& sb = slot_states_[static_cast<size_t>(slot)];
        if (sb.in_use) {
          return {503, error_json("requested slot is busy", "server_busy"), "application/json"};
        }
        sb.in_use = true;
        sb.last_used_seq = ++slot_lru_clock_;
        lease.emplace(this, slot);
      }
      std::lock_guard<std::mutex> elk(engine_mu_);
      int32_t pos = 0;
      std::string serr;
      if (!engine_.snapshot_slot(slot, snap_id, pos, serr)) {
        return {500, error_json(serr, "engine_error"), "application/json"};
      }
      uint64_t live_ep = 0;
      {
        std::lock_guard<std::mutex> slk(slot_mu_);
        live_ep = slot_states_[static_cast<size_t>(slot)].slot_epoch;
        snapshot_meta_[snap_id] = {slot, live_ep, pos};
      }
      return {200,
              "{\"ok\":true,\"slot\":" + std::to_string(slot) +
                  ",\"slot_epoch\":" + std::to_string(live_ep) +
                  ",\"snapshot_id\":" + nano_mm::json_quote(snap_id) +
                  ",\"pos\":" + std::to_string(pos) + "}",
              "application/json"};
    }
  }

  HttpRouteResponse handle_dory_rewind(HttpRequest&& http_req) {
    if constexpr (!Engine::kSupportsCausalRewind) {
      (void)http_req;
      return {501, error_json("rewind requires causal rewind support", "not_implemented"),
              "application/json"};
    } else {
      kps::keel::gemma4::JsonValue root;
      std::string jerr;
      if (!kps::keel::gemma4::parse_json(http_req.body_view(), root, jerr) || !root.as_object()) {
        return {400, error_json("malformed JSON request body", "invalid_request_error"),
                "application/json"};
      }
      const std::string snap_id = root.get_str("snapshot_id")
                                      ? std::string(*root.get_str("snapshot_id"))
                                      : (root.get_i64("snapshot_id")
                                             ? std::to_string(*root.get_i64("snapshot_id"))
                                             : std::string());
      if (snap_id.empty()) {
        return {400, error_json("snapshot_id is required", "invalid_request_error"),
                "application/json"};
      }
      const int32_t slot = static_cast<int32_t>(root.get_i64("slot").value_or(0));
      std::optional<AdmissionLease> admission;
      if (!try_admit_request(admission)) {
        return {503, error_json("all slots busy", "server_busy"), "application/json"};
      }
      std::optional<SlotLease> lease;
      {
        std::lock_guard<std::mutex> slk(slot_mu_);
        if (slot < 0 || static_cast<size_t>(slot) >= slot_states_.size()) {
          return {400, error_json("invalid slot index", "invalid_request_error"),
                  "application/json"};
        }
        auto& sb = slot_states_[static_cast<size_t>(slot)];
        if (sb.in_use) {
          return {503, error_json("requested slot is busy", "server_busy"), "application/json"};
        }
        sb.in_use = true;
        sb.last_used_seq = ++slot_lru_clock_;
        lease.emplace(this, slot);
      }
      std::lock_guard<std::mutex> elk(engine_mu_);
      {
        std::lock_guard<std::mutex> slk(slot_mu_);
        const auto it = snapshot_meta_.find(snap_id);
        if (it == snapshot_meta_.end()) {
          return {404, error_json("unknown snapshot_id: " + snap_id, "not_found"),
                  "application/json"};
        }
        const uint64_t live_ep = slot_states_[static_cast<size_t>(slot)].slot_epoch;
        if (it->second.slot_id != slot || it->second.slot_epoch != live_ep ||
            it->second.pos > engine_.slot_pos(slot)) {
          return {409, error_json("stale snapshot_id rejected by slot_epoch fence", "stale_epoch"),
                  "application/json"};
        }
      }
      int32_t pos = 0;
      std::string serr;
      if (!engine_.rewind_slot(slot, snap_id, pos, serr)) {
        return {404, error_json(serr, "not_found"), "application/json"};
      }
      std::vector<std::string> erased_snaps;
      {
        std::lock_guard<std::mutex> slk(slot_mu_);
        erased_snaps = erase_slot_snapshots_above_pos_unlocked(slot, pos);
      }
      erase_engine_snapshots_list(erased_snaps);
      const uint64_t new_ep = prefix_cache_.note_slot_write(
          static_cast<uint32_t>(slot), static_cast<uint32_t>(pos), {}, {});
      {
        std::lock_guard<std::mutex> slk(slot_mu_);
        auto& sb = slot_states_[static_cast<size_t>(slot)];
        sb.slot_epoch = new_ep;
        sb.seq_len = pos;
        sb.sealed_len = std::min(sb.sealed_len, static_cast<uint32_t>(pos));
        update_surviving_slot_snapshot_epochs_unlocked(slot, new_ep);
      }
      return {200,
              "{\"ok\":true,\"slot\":" + std::to_string(slot) +
                  ",\"slot_epoch\":" + std::to_string(new_ep) +
                  ",\"snapshot_id\":" + nano_mm::json_quote(snap_id) +
                  ",\"pos\":" + std::to_string(pos) + "}",
              "application/json"};
    }
  }

  // Parses prompt/tokens/messages + media[] common to /v1/dory/score, /v1/dory/generate,
  // /v1/chat/completions, /v1/completions, /completion.
  [[nodiscard]] bool parse_sequence_request_common(
      const kps::keel::gemma4::JsonValue& root,
      bool is_chat,
      bool allow_raw_tokens,
      bool keeps,
      kps::keel::dory2::MultimodalSequence& out_seq,
      std::vector<kps::keel::dory2::MediaInsertionItem>& out_items,
      int& http_status,
      std::string& err) {
    (void)is_chat;
    uint32_t default_soft = 0u;
    if (!parse_soft_token_override(root, default_soft, http_status, err)) return false;

    const auto* toks_v =
        root.get("tokens") ? root.get("tokens") : root.get("prompt_tokens");
    const auto* msgs_v = root.get("messages");
    const auto prompt_sv = root.get_str("prompt");
    const bool has_msgs = (msgs_v && !msgs_v->is_null());

    IngestedMediaState media;
    size_t remaining_bytes =
        std::min<size_t>(cfg_.max_body_bytes, kps::keel::gemma4::kMaxHttpMediaBytes);
    size_t remaining_items = kps::keel::gemma4::kMaxHttpMediaItems;

    if (has_msgs && (!msgs_v->as_array() || msgs_v->as_array()->empty())) {
      http_status = 400;
      err = "missing non-empty 'messages' array";
      return false;
    }

    if (!has_msgs && allow_raw_tokens && toks_v && !toks_v->is_null()) {
      std::vector<int32_t> raw_toks;
      if (!parse_int32_array(toks_v, "tokens", raw_toks, err)) {
        http_status = 400;
        return false;
      }
      if (const auto* top_m = root.get("media"); top_m && !top_m->is_null()) {
        if (!ingest_normalized_media_json(
                *top_m, default_soft, remaining_bytes, remaining_items,
                media, http_status, err)) {
          return false;
        }
      }
      return build_sequence_from_raw_tokens(
          raw_toks, media, keeps, out_seq, out_items, http_status, err);
    }

    TrackedPrompt tp;
    if (has_msgs) {
      const bool enable_thinking = parse_enable_thinking(root);
      // Pre-check whether any message text explicitly carries <|image|>/<|audio|> markers.
      bool msgs_have_explicit_markers = false;
      for (const auto& m : *msgs_v->as_array()) {
        if (!m.as_object()) continue;
        if (const auto txt = m.get_str("content")) {
          if (txt->find("<|image|>") != std::string_view::npos ||
              txt->find("<|audio|>") != std::string_view::npos) {
            msgs_have_explicit_markers = true;
            break;
          }
        }
      }
      // First pass: format messages with inline OpenAI parts, then append optional top-level media[]
      // cleanly right before closing the final user message's <|im_end|>\n.
      std::vector<InlinePartPiece> inline_pieces;
      IngestedMediaState inline_media;
      size_t inline_rem_bytes = remaining_bytes;
      size_t inline_rem_items = remaining_items;
      InlinePartPiece top_piece;
      IngestedMediaState top_extra;
      const auto* top_m = root.get("media");
      const bool has_top_m = (top_m && !top_m->is_null());

      // Check inline parts count first so remaining_bytes/items cover inline + top-level together.
      TrackedPrompt dummy_tp;
      size_t piece_cursor = 0u;
      if (!format_chatml_messages_tracked(
              *msgs_v->as_array(), enable_thinking,
              [&](const kps::keel::gemma4::JsonValue& part, InlinePartPiece& piece,
                  std::string& perr) -> bool {
                const auto pt = part.get_str("type").value_or("");
                if (pt == "image_url" || pt == "input_audio" || pt == "image" ||
                    pt == "audio" || pt == "video" || pt == "pdf" || pt == "document") {
                  int st = 200;
                  const bool ok = ingest_openai_content_part(
                      part, pt, default_soft, inline_rem_bytes, inline_rem_items,
                      inline_media, piece, st, perr);
                  if (!ok) http_status = st;
                  else inline_pieces.push_back(piece);
                  return ok;
                }
                http_status = 400;
                perr = "unsupported content part type: " + std::string(pt);
                return false;
              },
              InlinePartPiece{}, dummy_tp, err)) {
        if (http_status == 200) http_status = 400;
        return false;
      }
      media = std::move(inline_media);
      remaining_bytes = inline_rem_bytes;
      remaining_items = inline_rem_items;

      if (has_top_m) {
        const bool had_inline_media = !media.payloads.empty();
        if (!ingest_normalized_media_json(
                *top_m, default_soft, remaining_bytes, remaining_items,
                top_extra, http_status, err)) {
          return false;
        }
        for (size_t i = 0; i < top_extra.payloads.size(); ++i) {
          media.payloads.push_back(std::move(top_extra.payloads[i]));
          media.kinds_order.push_back(top_extra.kinds_order[i]);
          media.target_soft_tokens.push_back(top_extra.target_soft_tokens[i]);
        }
        if (!top_extra.prompt_markers.empty() &&
            (had_inline_media || !msgs_have_explicit_markers)) {
          top_piece.markers_tmpl = top_extra.prompt_markers;
        }
        if (!top_extra.extracted_text.empty()) {
          top_piece.extracted_content = "\n" + top_extra.extracted_text + "\n";
        }
        if (!format_chatml_messages_tracked(
                *msgs_v->as_array(), enable_thinking,
                [&](const kps::keel::gemma4::JsonValue&, InlinePartPiece& piece,
                    std::string&) -> bool {
                  piece = inline_pieces[piece_cursor++];
                  return true;
                },
                top_piece, tp, err)) {
          if (http_status == 200) http_status = 400;
          return false;
        }
      } else {
        tp = std::move(dummy_tp);
      }
    } else if (prompt_sv) {
      // Raw completion prompt: preserve caller's ChatML tags while scrubbing <SPECIAL_N>
      // so raw prompt strings can never spoof <SPECIAL_18>..<SPECIAL_24> media boundaries.
      const std::string safe_prompt =
          kps::keel::dory2::sanitize_dory2_special_number_tags(*prompt_sv);
      tp.tmpl(safe_prompt);
      if (const auto* top_m = root.get("media"); top_m && !top_m->is_null()) {
        const bool has_existing_markers =
            (safe_prompt.find("<|image|>") != std::string::npos) ||
            (safe_prompt.find("<|audio|>") != std::string::npos);
        IngestedMediaState extra;
        if (!ingest_normalized_media_json(
                *top_m, default_soft, remaining_bytes, remaining_items,
                extra, http_status, err)) {
          return false;
        }
        for (size_t i = 0; i < extra.payloads.size(); ++i) {
          media.payloads.push_back(std::move(extra.payloads[i]));
          media.kinds_order.push_back(extra.kinds_order[i]);
          media.target_soft_tokens.push_back(extra.target_soft_tokens[i]);
        }
        if (!extra.prompt_markers.empty() && !has_existing_markers) {
          tp.tmpl(extra.prompt_markers);
        }
        if (!extra.extracted_text.empty()) {
          tp.content("\n" + extra.extracted_text + "\n");
        }
      }
    } else {
      http_status = 400;
      err = "request must include 'messages', 'prompt', or 'tokens'";
      return false;
    }

    return encode_and_build_sequence(
        tp, media, keeps, out_seq, out_items, http_status, err);
  }

  ChatPathResult handle_dory_score(HttpRequest&& http_req) {
    kps::keel::gemma4::JsonValue root;
    std::string jerr;
    if (!kps::keel::gemma4::parse_json(http_req.body_view(), root, jerr) || !root.as_object()) {
      return error_result(400, "malformed JSON request body", "invalid_request_error");
    }

    kps::keel::dory2::ScopeAuthContext scope;
    std::string scope_ns;
    bool allow_shared_cache = false;
    int auth_st = 200;
    std::string auth_err;
    if (!resolve_scope_auth(http_req, root, scope, scope_ns, allow_shared_cache, auth_st,
                            auth_err)) {
      return error_result(auth_st, auth_err, "scope_auth_failed");
    }
    bool keeps = true;
    if (std::string kerr; !parse_cache_prompt(root, keeps, kerr)) {
      return error_result(400, kerr, "invalid_request_error");
    }
    allow_shared_cache = allow_shared_cache && keeps;

    int32_t loops = cfg_.eng.default_loops;
    int lp_st = 200;
    std::string lp_err;
    if (!parse_loops(root, loops, lp_st, lp_err)) {
      return error_result(lp_st, lp_err, "invalid_request_error");
    }

    std::vector<int32_t> option_token_ids;
    std::string oerr;
    if (!parse_int32_array(root.get("option_token_ids"), "option_token_ids",
                           option_token_ids, oerr)) {
      return error_result(400, oerr, "invalid_request_error");
    }
    const bool compute_z3_full = root.get_bool("compute_z3_full").value_or(false);

    std::optional<int32_t> explicit_slot;
    if (const auto sl = root.get_i64("slot")) explicit_slot = static_cast<int32_t>(*sl);
    std::optional<bool> explicit_reset = root.get_bool("reset");
    const std::string snap_id = root.get_str("snapshot_id")
                                    ? std::string(*root.get_str("snapshot_id"))
                                    : (root.get_i64("snapshot_id")
                                           ? std::to_string(*root.get_i64("snapshot_id"))
                                           : std::string());
    const std::string save_snap_id = root.get_str("save_snapshot_id")
                                         ? std::string(*root.get_str("save_snapshot_id"))
                                         : (root.get_i64("save_snapshot_id")
                                                ? std::to_string(*root.get_i64("save_snapshot_id"))
                                                : std::string());
    if (!snap_id.empty() || !save_snap_id.empty() || explicit_slot.has_value() ||
        explicit_reset.has_value()) {
      allow_shared_cache = false;
      if (!explicit_slot) explicit_slot = 0;
      if (!explicit_reset && snap_id.empty()) explicit_reset = true;
    }

    std::optional<AdmissionLease> admission;
    if (!try_admit_request(admission)) return busy_result();

    kps::keel::dory2::MultimodalSequence seq;
    std::vector<kps::keel::dory2::MediaInsertionItem> items;
    int prep_st = 200;
    std::string prep_err;
    if (!parse_sequence_request_common(
            root, /*is_chat=*/false, /*allow_raw_tokens=*/true, keeps,
            seq, items, prep_st, prep_err)) {
      return error_result(prep_st, prep_err, "invalid_request_error");
    }

    int32_t slot = -1;
    std::optional<SlotLease> lease;
    std::vector<float> logits;
    kps::keel::dory2::DoryTelemetryResult tel{};
    uint32_t cached_tokens = 0u;
    int exec_st = 200;
    std::string exec_err;
    if (!execute_prefill_with_cache(
            scope, scope_ns, allow_shared_cache, explicit_slot, explicit_reset,
            snap_id, save_snap_id, seq, items, loops, option_token_ids,
            compute_z3_full, /*want_logits=*/!Engine::kSupportsLoopTelemetry,
            /*want_tel=*/true, http_req.transport_cancelled,
            slot, lease, logits, tel, cached_tokens, exec_st, exec_err)) {
      if (exec_st == 503) return busy_result();
      return error_result(exec_st, exec_err,
                          exec_st == 499 ? "request_cancelled" : "engine_error");
    }

    int32_t post_pos = 0;
    {
      std::lock_guard<std::mutex> elk(engine_mu_);
      post_pos = engine_.slot_pos(slot);
    }
    std::ostringstream oss;
    oss << "{\"slot\":" << slot
        << ",\"pos\":" << post_pos
        << ",\"loops\":" << loops
        << ",\"prompt_tokens\":" << seq.token_ids.size()
        << ",\"cached_tokens\":" << cached_tokens
        << ",\"dory_telemetry\":" << detail::format_telemetry_json(tel)
        << "}";
    ChatPathResult r;
    r.http_status = 200;
    r.body = oss.str();
    return r;
  }

  ChatPathResult handle_generation_like(HttpRequest&& http_req, GenRoute route) {
    if (!initialized_) {
      return error_result(503, "Dory2MmServer is not initialized", "service_unavailable");
    }
    const auto t0 = std::chrono::steady_clock::now();

    kps::keel::gemma4::JsonValue root;
    std::string jerr;
    if (!kps::keel::gemma4::parse_json(http_req.body_view(), root, jerr) || !root.as_object()) {
      return error_result(400, "malformed JSON request body", "invalid_request_error");
    }

    kps::keel::dory2::ScopeAuthContext scope;
    std::string scope_ns;
    bool allow_shared_cache = false;
    int auth_st = 200;
    std::string auth_err;
    if (!resolve_scope_auth(http_req, root, scope, scope_ns, allow_shared_cache, auth_st,
                            auth_err)) {
      return error_result(auth_st, auth_err, "scope_auth_failed");
    }
    bool keeps = true;
    if (std::string kerr; !parse_cache_prompt(root, keeps, kerr)) {
      return error_result(400, kerr, "invalid_request_error");
    }
    allow_shared_cache = allow_shared_cache && keeps;

    int32_t loops = cfg_.eng.default_loops;
    int lp_st = 200;
    std::string lp_err;
    if (!parse_loops(root, loops, lp_st, lp_err)) {
      return error_result(lp_st, lp_err, "invalid_request_error");
    }

    int32_t max_tokens = 128;
    if (const auto mt = root.get_i64("max_tokens").has_value()
                            ? root.get_i64("max_tokens")
                            : root.get_i64("max_completion_tokens")) {
      if (*mt < 1 || *mt > cfg_.eng.max_ctx) {
        return error_result(400, "max_tokens out of range", "invalid_request_error");
      }
      max_tokens = static_cast<int32_t>(*mt);
    }
    const double temperature = root.get_f64("temperature").value_or(0.0);
    const double top_p = root.get_f64("top_p").value_or(1.0);
    std::optional<std::mt19937_64> req_rng;
    if (const auto* sv = root.get("seed"); sv && !sv->is_null()) {
      const auto seed_i64 = root.get_i64("seed");
      if (!seed_i64) {
        return error_result(400, "seed must be an integer", "invalid_request_error");
      }
      req_rng.emplace(static_cast<uint64_t>(*seed_i64));
    }
    const bool want_stream = root.get_bool("stream").value_or(false);
    const bool compute_z3_full = root.get_bool("compute_z3_full").value_or(false);
    const bool return_logits = root.get_bool("return_logits").value_or(false);
    std::vector<int32_t> option_token_ids;
    std::string oerr;
    if (!parse_int32_array(root.get("option_token_ids"), "option_token_ids",
                           option_token_ids, oerr)) {
      return error_result(400, oerr, "invalid_request_error");
    }

    std::optional<int32_t> explicit_slot;
    if (const auto sl = root.get_i64("slot")) explicit_slot = static_cast<int32_t>(*sl);
    std::optional<bool> explicit_reset = root.get_bool("reset");
    const std::string snap_id = root.get_str("snapshot_id")
                                    ? std::string(*root.get_str("snapshot_id"))
                                    : (root.get_i64("snapshot_id")
                                           ? std::to_string(*root.get_i64("snapshot_id"))
                                           : std::string());
    const std::string save_snap_id = root.get_str("save_snapshot_id")
                                         ? std::string(*root.get_str("save_snapshot_id"))
                                         : (root.get_i64("save_snapshot_id")
                                                ? std::to_string(*root.get_i64("save_snapshot_id"))
                                                : std::string());
    if (!snap_id.empty() || !save_snap_id.empty() || explicit_slot.has_value() ||
        explicit_reset.has_value()) {
      allow_shared_cache = false;
      if (!explicit_slot) explicit_slot = 0;
      if (!explicit_reset && snap_id.empty()) explicit_reset = true;
    }

    std::optional<AdmissionLease> admission;
    if (!try_admit_request(admission)) return busy_result();

    const bool is_chat = (route == GenRoute::ChatCompletions);
    kps::keel::dory2::MultimodalSequence seq;
    std::vector<kps::keel::dory2::MediaInsertionItem> items;
    int prep_st = 200;
    std::string prep_err;
    if (!parse_sequence_request_common(
            root, is_chat, /*allow_raw_tokens=*/true, keeps,
            seq, items, prep_st, prep_err)) {
      return error_result(prep_st, prep_err, "invalid_request_error");
    }

    const int32_t prompt_toks = static_cast<int32_t>(seq.token_ids.size());
    if (prompt_toks + max_tokens > cfg_.eng.max_ctx) {
      max_tokens = std::max<int32_t>(1, cfg_.eng.max_ctx - prompt_toks);
    }

    int32_t slot = -1;
    std::optional<SlotLease> lease;
    std::vector<float> logits;
    kps::keel::dory2::DoryTelemetryResult tel{};
    uint32_t cached_tokens = 0u;
    int exec_st = 200;
    std::string exec_err;
    if (!execute_prefill_with_cache(
            scope, scope_ns, allow_shared_cache, explicit_slot, explicit_reset,
            snap_id, save_snap_id, seq, items, loops, option_token_ids,
            compute_z3_full, /*want_logits=*/true, /*want_tel=*/true,
            http_req.transport_cancelled, slot, lease, logits, tel,
            cached_tokens, exec_st, exec_err)) {
      if (exec_st == 503) return busy_result();
      return error_result(exec_st, exec_err,
                          exec_st == 499 ? "request_cancelled" : "engine_error");
    }

    const std::vector<float> prompt_logits = return_logits ? logits : std::vector<float>{};
    std::vector<uint64_t> generated;
    std::vector<float> verdict_option_logits;
    bool captured_verdict = false;
    std::string finish_reason = "length";

    const bool prompt_closed_think =
        (!seq.token_ids.empty() &&
         seq.token_ids.back() == kps::keel::dory2::kDory2ThinkEndTokenId);
    if (!option_token_ids.empty() && prompt_closed_think) {
      verdict_option_logits = slice_option_logits(logits, option_token_ids);
      captured_verdict = true;
    }

    // Autoregressive decode loop under engine_mu_ with transport_cancelled() checks.
    {
      std::lock_guard<std::mutex> elk(engine_mu_);
      const int32_t pre_decode_pos = engine_.slot_pos(slot);
      const uint64_t pre_decode_ep = prefix_cache_.slot_epoch(static_cast<uint32_t>(slot));
      std::string pre_decode_snap;
      if (!save_snap_id.empty()) {
        pre_decode_snap = save_snap_id;
      } else {
        std::lock_guard<std::mutex> slk(slot_mu_);
        pre_decode_snap = slot_states_[static_cast<size_t>(slot)].active_snapshot_id;
      }
      if (pre_decode_snap.empty() && !snap_id.empty()) {
        pre_decode_snap = snap_id;
      }

      for (int32_t step = 0; step < max_tokens; ++step) {
        if (http_req.transport_cancelled && http_req.transport_cancelled()) {
          rollback_or_reset_slot_locked(slot, pre_decode_ep, pre_decode_pos, pre_decode_snap);
          return error_result(499, "client disconnected during generation", "request_cancelled");
        }
        const int32_t nxt =
            sample_logits_locked(logits, temperature, top_p, req_rng ? &*req_rng : nullptr);
        if (kps::keel::is_eog(tok_table_, static_cast<uint64_t>(nxt)) ||
            nxt == 2 || nxt == 11) {
          finish_reason = "stop";
          break;
        }
        generated.push_back(static_cast<uint64_t>(nxt));
        const bool need_step_forward =
            (step + 1 < max_tokens) ||
            (!captured_verdict && !option_token_ids.empty() &&
             nxt == static_cast<int32_t>(kps::keel::dory2::kDory2ThinkEndTokenId));
        if (need_step_forward) {
          int32_t one[1] = {nxt};
          if (!engine_.forward_tokens(slot, one, loops, &logits, nullptr, exec_err)) {
            rollback_or_reset_slot_locked(slot, pre_decode_ep, pre_decode_pos, pre_decode_snap);
            return error_result(500, exec_err, "engine_error");
          }
          const uint32_t wpos = static_cast<uint32_t>(engine_.slot_pos(slot) - 1);
          const uint32_t u_nxt = static_cast<uint32_t>(nxt);
          const uint64_t new_ep = prefix_cache_.note_slot_write(
              static_cast<uint32_t>(slot), wpos, std::span<const uint32_t>(&u_nxt, 1u), {});
          {
            std::lock_guard<std::mutex> slk(slot_mu_);
            auto& sb = slot_states_[static_cast<size_t>(slot)];
            sb.slot_epoch = new_ep;
            sb.seq_len = engine_.slot_pos(slot);
          }
          if (!captured_verdict && !option_token_ids.empty() &&
              nxt == static_cast<int32_t>(kps::keel::dory2::kDory2ThinkEndTokenId)) {
            verdict_option_logits = slice_option_logits(logits, option_token_ids);
            captured_verdict = true;
          }
        }
      }
    }

    if (!allow_shared_cache && save_snap_id.empty() && snap_id.empty() &&
        !explicit_slot.has_value() && explicit_reset.value_or(true)) {
      std::lock_guard<std::mutex> elk(engine_mu_);
      std::string rerr;
      (void)engine_.reset_slot(slot, rerr);
      (void)engine_.erase_slot_snapshots(slot);
      const uint64_t new_ep = prefix_cache_.on_slot_reset(static_cast<uint32_t>(slot));
      std::lock_guard<std::mutex> slk(slot_mu_);
      auto& sb = slot_states_[static_cast<size_t>(slot)];
      sb.slot_epoch = new_ep;
      sb.seq_len = 0;
      sb.sealed_len = 0;
      sb.active_snapshot_id.clear();
      sb.has_last_tel = false;
      sb.last_logits.clear();
      (void)erase_slot_snapshots_unlocked(slot);
    }
    lease.reset();

    const std::string reply_text = kps::keel::detokenize_ids(tok_table_, generated);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    uint32_t total_media_tokens = 0u;
    for (const auto& sp : seq.media_spans) total_media_tokens += sp.soft_len;

    if (want_stream) {
      class Dory2SseStream final : public ChatPathResult::Stream {
       public:
        Dory2SseStream(std::string model, std::string text, std::string finish, bool chat)
            : model_(std::move(model)),
              text_(std::move(text)),
              finish_(std::move(finish)),
              chat_(chat) {}
        bool next(std::string* out) override {
          if (cancelled_ || step_ >= 2) return false;
          if (step_ == 0) {
            if (chat_) {
              *out = "data: {\"object\":\"chat.completion.chunk\",\"model\":" +
                     nano_mm::json_quote(model_) +
                     ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\","
                     "\"content\":" + nano_mm::json_quote(text_) +
                     "},\"finish_reason\":" + nano_mm::json_quote(finish_) + "}]}\n\n";
            } else {
              *out = "data: {\"object\":\"text_completion\",\"model\":" +
                     nano_mm::json_quote(model_) +
                     ",\"choices\":[{\"index\":0,\"text\":" + nano_mm::json_quote(text_) +
                     ",\"finish_reason\":" + nano_mm::json_quote(finish_) + "}]}\n\n";
            }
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
        std::string finish_;
        bool chat_;
        int step_{0};
        bool cancelled_{false};
      };
      ChatPathResult res;
      res.http_status = 200;
      res.stream = std::make_shared<Dory2SseStream>(
          cfg_.model_alias, reply_text, finish_reason, is_chat);
      return res;
    }

    std::ostringstream oss;
    if (is_chat) {
      oss << "{\"id\":\"dory2-chat\",\"object\":\"chat.completion\",\"created\":"
          << created_epoch_ << ",\"model\":" << nano_mm::json_quote(cfg_.model_alias)
          << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
          << nano_mm::json_quote(reply_text)
          << "},\"finish_reason\":" << nano_mm::json_quote(finish_reason) << "}]";
    } else {
      oss << "{\"id\":\"dory2-cmpl\",\"object\":\"text_completion\",\"created\":"
          << created_epoch_ << ",\"model\":" << nano_mm::json_quote(cfg_.model_alias)
          << ",\"choices\":[{\"index\":0,\"text\":" << nano_mm::json_quote(reply_text)
          << ",\"finish_reason\":" << nano_mm::json_quote(finish_reason) << "}]";
    }
    oss << ",\"finish_reason\":" << nano_mm::json_quote(finish_reason)
        << ",\"emitted_token_ids\":" << detail::fmt_u64_array(generated)
        << ",\"dory_telemetry\":" << detail::format_telemetry_json(tel);
    if (captured_verdict) {
      oss << ",\"verdict_option_logits\":" << detail::fmt_f32_array(verdict_option_logits);
    }
    if (return_logits && !prompt_logits.empty()) {
      oss << ",\"logits\":" << detail::fmt_f32_array(prompt_logits);
      std::vector<std::pair<uint32_t, float>> top;
      top.reserve(prompt_logits.size());
      for (uint32_t i = 0; i < static_cast<uint32_t>(prompt_logits.size()); ++i) {
        top.emplace_back(i, prompt_logits[i]);
      }
      const size_t k = std::min<size_t>(16u, top.size());
      std::partial_sort(top.begin(), top.begin() + static_cast<ptrdiff_t>(k), top.end(),
                        [](const auto& a, const auto& b) { return a.second > b.second; });
      oss << ",\"top_logits\":[";
      for (size_t i = 0; i < k; ++i) {
        if (i > 0) oss << ",";
        oss << "{\"id\":" << top[i].first
            << ",\"logit\":" << nano_mm::json_double(prompt_logits[top[i].first]) << "}";
      }
      oss << "]";
    }
    oss << ",\"usage\":{\"prompt_tokens\":" << seq.token_ids.size()
        << ",\"completion_tokens\":" << generated.size()
        << ",\"total_tokens\":" << (seq.token_ids.size() + generated.size())
        << ",\"cached_tokens\":" << cached_tokens
        << ",\"media_tokens\":" << total_media_tokens
        << ",\"loop_passes\":" << loops
        << ",\"latency_ms\":" << nano_mm::json_double(ms) << "}}";

    ChatPathResult r;
    r.http_status = 200;
    r.body = oss.str();
    return r;
  }

  // Resolves single-token option IDs for decision letters 'A'..'Z'.
  [[nodiscard]] std::vector<int32_t> resolve_decision_letter_tokens(size_t n_options) const {
    std::vector<int32_t> out;
    out.reserve(n_options);
    for (size_t i = 0; i < n_options; ++i) {
      const char ch[2] = {static_cast<char>('A' + i), '\0'};
      int32_t tid = 0;
      try {
        const auto ids = kps::keel::tokenize(tok_table_, ch, false, false);
        if (!ids.empty()) tid = static_cast<int32_t>(ids.back());
      } catch (const std::exception&) {
        tid = 0;
      }
      if (tid <= 0 && (32 + static_cast<int32_t>(ch[0])) < engine_.config().vocab_size) {
        tid = 32 + static_cast<int32_t>(ch[0]);
      }
      out.push_back(tid);
    }
    return out;
  }

  // Forwards shared envelope keys (`scope_key`, `cache_prompt`, `media`, `loops`, `loop_passes`)
  // from /v1/systemone and /v1/decisions onto the translated /v1/decide payload.
  [[nodiscard]] static std::string forward_decide_envelope_fields(
      const kps::keel::gemma4::JsonValue& root, std::string_view raw_body) {
    (void)raw_body;
    std::string out;
    if (const auto owner = root.get_str("scope_key")) {
      out += ",\"scope_key\":" + nano_mm::json_quote(*owner);
    }
    if (const auto sid = root.get_i64("scope_id")) {
      out += ",\"scope_id\":" + std::to_string(*sid);
    }
    if (const auto mac = root.get_str("scope_mac_hex")) {
      out += ",\"scope_mac_hex\":" + nano_mm::json_quote(*mac);
    }
    if (const auto* v = root.get("cache_prompt"); v && !v->is_null()) {
      if (const auto* b = v->as_bool()) {
        out += std::string(",\"cache_prompt\":") + (*b ? "true" : "false");
      }
    }
    if (const auto* lv = root.get("loops"); lv && !lv->is_null()) {
      if (const auto* n = lv->as_number()) {
        out += ",\"loops\":" + std::to_string(static_cast<int64_t>(std::llround(*n)));
      }
    } else if (const auto* lpv = root.get("loop_passes"); lpv && !lpv->is_null()) {
      if (const auto* n = lpv->as_number()) {
        out += ",\"loop_passes\":" + std::to_string(static_cast<int64_t>(std::llround(*n)));
      }
    }
    if (const auto* mv = root.get("media"); mv && !mv->is_null()) {
      out += ",\"media\":" + serialize_json_value(*mv);
    }
    if (const auto* av = root.get("abstain_threshold"); av && !av->is_null()) {
      out += ",\"abstain_threshold\":" + serialize_json_value(*av);
    }
    if (const auto* tv = root.get("temps"); tv && !tv->is_null()) {
      out += ",\"temps\":" + serialize_json_value(*tv);
    }
    if (const auto* wv = root.get("want_why"); wv && !wv->is_null()) {
      out += ",\"want_why\":" + serialize_json_value(*wv);
    }
    if (const auto* stv = root.get("soft_tokens"); stv && !stv->is_null()) {
      out += ",\"soft_tokens\":" + serialize_json_value(*stv);
    } else if (const auto* tstv = root.get("target_soft_tokens"); tstv && !tstv->is_null()) {
      out += ",\"target_soft_tokens\":" + serialize_json_value(*tstv);
    }
    return out;
  }

  [[nodiscard]] static std::string serialize_json_value(const kps::keel::gemma4::JsonValue& v) {
    if (v.is_null()) return "null";
    if (const auto* b = v.as_bool()) return *b ? "true" : "false";
    if (const auto* s = v.as_string()) return nano_mm::json_quote(*s);
    if (const auto* n = v.as_number()) {
      if (std::isfinite(*n) && std::floor(*n) == *n && std::abs(*n) < 9e15) {
        return std::to_string(static_cast<int64_t>(std::llround(*n)));
      }
      return nano_mm::json_double(*n);
    }
    if (const auto* arr = v.as_array()) {
      std::string out = "[";
      for (size_t i = 0; i < arr->size(); ++i) {
        if (i > 0) out.push_back(',');
        out += serialize_json_value((*arr)[i]);
      }
      out.push_back(']');
      return out;
    }
    if (const auto* obj = v.as_object()) {
      std::string out = "{";
      bool first = true;
      const auto& keys = v.ordered_keys();
      if (!keys.empty()) {
        for (const auto& k : keys) {
          if (const auto it = obj->find(k); it != obj->end()) {
            if (!first) out.push_back(',');
            first = false;
            out += nano_mm::json_quote(k) + ":" + serialize_json_value(it->second);
          }
        }
      } else {
        for (const auto& [k, val] : *obj) {
          if (!first) out.push_back(',');
          first = false;
          out += nano_mm::json_quote(k) + ":" + serialize_json_value(val);
        }
      }
      out.push_back('}');
      return out;
    }
    return "null";
  }

  [[nodiscard]] static TrackedPrompt build_dory2_decision_prompt(
      std::string_view state,
      std::string_view ask,
      const std::vector<std::pair<std::string, std::string>>& options,
      std::string_view media_markers) {
    TrackedPrompt tp;
    tp.tmpl("<|im_start|>").content("user").tmpl("\n");
    if (!media_markers.empty() && state.find("<|image|>") == std::string_view::npos &&
        state.find("<|audio|>") == std::string_view::npos) {
      tp.tmpl(media_markers);
    }
    tp.content(state).tmpl("\n\n");
    if (!ask.empty()) {
      tp.content(ask).tmpl("\n");
    }
    tp.tmpl("Respond with ONLY the single option letter:\n");
    for (size_t i = 0; i < options.size(); ++i) {
      const char letter[4] = {static_cast<char>('A' + i), '.', ' ', '\0'};
      tp.tmpl(letter).content(options[i].first);
      if (!options[i].second.empty() && options[i].second != options[i].first) {
        tp.tmpl(" — ").content(options[i].second);
      }
      tp.tmpl("\n");
    }
    tp.tmpl("<|im_end|>\n<|im_start|>").content("assistant").tmpl("\n<think></think>");
    return tp;
  }

  ChatPathResult handle_decide_or_advise(HttpRequest&& http_req, bool is_advise) {
    if (!initialized_) {
      return error_result(503, "Dory2MmServer is not initialized", "service_unavailable");
    }
    const auto t0 = std::chrono::steady_clock::now();

    kps::keel::gemma4::JsonValue root;
    std::string jerr;
    if (!kps::keel::gemma4::parse_json(http_req.body_view(), root, jerr) || !root.as_object()) {
      return error_result(400, "request body must be a valid JSON object", "invalid_request_error");
    }

    kps::keel::dory2::ScopeAuthContext scope;
    std::string scope_ns;
    bool allow_shared_cache = false;
    int auth_st = 200;
    std::string auth_err;
    if (!resolve_scope_auth(http_req, root, scope, scope_ns, allow_shared_cache, auth_st,
                            auth_err)) {
      return error_result(auth_st, auth_err, "scope_auth_failed");
    }
    bool keeps = true;
    if (std::string kerr; !parse_cache_prompt(root, keeps, kerr)) {
      return error_result(400, kerr, "invalid_request_error");
    }
    allow_shared_cache = allow_shared_cache && keeps;

    int32_t loops = cfg_.eng.default_loops;
    int lp_st = 200;
    std::string lp_err;
    if (!parse_loops(root, loops, lp_st, lp_err)) {
      return error_result(lp_st, lp_err, "invalid_request_error");
    }

    std::optional<double> req_abstain_thr;
    if (const auto* av = root.get("abstain_threshold"); av && !av->is_null()) {
      double thr = 0.0;
      std::string aerr;
      if (!nano_mm::parse_finite_json_f64(*av, "abstain_threshold", thr, aerr) ||
          thr < 0.0 || thr > 1.0) {
        return error_result(400, "abstain_threshold must be in [0.0, 1.0]",
                            "invalid_request_error");
      }
      req_abstain_thr = thr;
    }

    const auto state_opt = root.get_str("state");
    if (!state_opt || state_opt->empty()) {
      return error_result(400, "'state' must be a non-empty string", "invalid_request_error");
    }
    std::string state_raw(*state_opt);

    const auto* temps_v = root.get("temps");
    if (temps_v && !temps_v->is_null() && !temps_v->as_object()) {
      return error_result(400, "'temps' must be a JSON object", "invalid_request_error");
    }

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
      if (const auto* opts = root.get("options")) syn["criteria"] = *opts;
      questions.push_back({"q0", kps::keel::gemma4::JsonValue{std::move(syn), {}}});
    } else {
      return error_result(400, "'questions' must be provided", "invalid_request_error");
    }

    std::optional<AdmissionLease> admission;
    if (!try_admit_request(admission)) return busy_result();

    IngestedMediaState media;
    if (const auto* mv = root.get("media"); mv && !mv->is_null()) {
      uint32_t default_soft = 0u;
      int soft_st = 200;
      std::string soft_err;
      if (!parse_soft_token_override(root, default_soft, soft_st, soft_err)) {
        return error_result(soft_st, soft_err, "invalid_request_error");
      }
      size_t rem_bytes =
          std::min<size_t>(cfg_.max_body_bytes, kps::keel::gemma4::kMaxHttpMediaBytes);
      size_t rem_items = kps::keel::gemma4::kMaxHttpMediaItems;
      int mstatus = 200;
      std::string merr;
      if (!ingest_normalized_media_json(
              *mv, default_soft, rem_bytes, rem_items, media, mstatus, merr)) {
        return error_result(mstatus, merr, "invalid_request_error");
      }
      if (!media.extracted_text.empty()) {
        state_raw += "\n" + media.extracted_text;
      }
    }

    const bool want_why = root.get_bool("want_why").value_or(is_advise);
    std::string answers_json = "{";
    bool first_ans = true;
    uint32_t max_input_tokens = 0u;
    uint32_t total_media_tokens = 0u;
    uint32_t total_cached_tokens = 0u;

    auto resolve_temp = [&](const kps::keel::gemma4::JsonValue& q, std::string_view organ,
                            double& out_t, std::string& terr) -> bool {
      const auto* qv = q.get("temperature");
      const auto* tv = (qv && !qv->is_null())
                           ? qv
                           : (temps_v ? temps_v->get(organ) : nullptr);
      if (!tv || tv->is_null()) {
        out_t = 1.0;
        return true;
      }
      double num = 1.0;
      if (!nano_mm::parse_finite_json_f64(*tv, "temperature", num, terr) || num <= 0.0) {
        if (terr.empty()) terr = "temperature must be finite > 0";
        return false;
      }
      out_t = std::max(num, 1e-3);
      return true;
    };

    for (const auto& qe : questions) {
      if (!first_ans) answers_json.push_back(',');
      first_ans = false;

      const auto& q = qe.spec;
      const std::string qtype =
          std::string(q.get_str("type").value_or(q.get_str("kind").value_or("")));
      const std::string ask =
          std::string(q.get_str("ask").value_or(q.get_str("instructions").value_or("")));

      if (qtype.empty()) {
        answers_json += nano_mm::json_quote(qe.id) +
                        ":{\"type\":\"unrouted\",\"confidence\":0.0,\"sure\":0.0,"
                        "\"why\":\"the ask declares no kind\"}";
        continue;
      }

      const auto* crit = q.get("criteria");
      if (crit && !crit->is_null() && !crit->as_array() && !crit->as_object()) {
        return error_result(400, "criteria must be a list, dict, or null",
                            "invalid_request_error");
      }

      std::optional<double> q_abstain = req_abstain_thr;
      if (const auto* qav = q.get("abstain_threshold"); qav && !qav->is_null()) {
        double thr = 0.0;
        std::string aerr;
        if (!nano_mm::parse_finite_json_f64(*qav, "abstain_threshold", thr, aerr) ||
            thr < 0.0 || thr > 1.0) {
          return error_result(400, "abstain_threshold must be in [0.0, 1.0]",
                              "invalid_request_error");
        }
        q_abstain = thr;
      }

      double temp = 1.0;
      std::string terr;
      if (!resolve_temp(q, qtype, temp, terr)) {
        return error_result(400, terr, "invalid_request_error");
      }

      std::vector<std::string> keys;
      std::vector<std::pair<std::string, std::string>> opts;
      std::vector<std::string> levels;
      size_t n_rungs = 5u;

      if (qtype == "choice") {
        if (crit && crit->as_object()) {
          const auto& cobj = *crit->as_object();
          keys = crit->ordered_keys();
          if (keys.empty()) {
            for (const auto& [k, _] : cobj) keys.push_back(k);
            std::sort(keys.begin(), keys.end());
          }
          for (const auto& k : keys) {
            const auto& v = cobj.at(k);
            opts.emplace_back(k, v.is_null() ? std::string{} : nano_mm::json_value_to_str(v));
          }
        } else if (crit && crit->as_array()) {
          for (const auto& v : *crit->as_array()) {
            const std::string s = nano_mm::json_value_to_str(v);
            keys.push_back(s);
            opts.emplace_back(s, s);
          }
        }
        if (keys.empty()) {
          answers_json += nano_mm::json_quote(qe.id) +
                          ":{\"type\":\"choice\",\"choice\":\"unknown\",\"p\":{},"
                          "\"probabilities\":{},\"confidence\":0.0,\"sure\":0.0}";
          continue;
        }
      } else if (qtype == "score" || qtype == "urgency") {
        if (crit && crit->as_array() && !crit->as_array()->empty()) {
          for (const auto& v : *crit->as_array()) {
            const std::string s = nano_mm::json_value_to_str(v);
            levels.push_back(s);
            opts.emplace_back(s, s);
          }
        } else if (crit && crit->as_object() && !crit->as_object()->empty()) {
          const auto& cobj = *crit->as_object();
          std::vector<std::string> ckeys = crit->ordered_keys();
          if (ckeys.empty()) {
            for (const auto& [k, _] : cobj) ckeys.push_back(k);
            std::sort(ckeys.begin(), ckeys.end());
          }
          for (const auto& k : ckeys) {
            const auto& v = cobj.at(k);
            const std::string desc = v.is_null() ? k : nano_mm::json_value_to_str(v);
            levels.push_back(desc);
            opts.emplace_back(k, desc);
          }
        } else {
          for (auto lv : nano_mm::kLevels5) {
            levels.emplace_back(lv);
            opts.emplace_back(std::string(lv), std::string(lv));
          }
        }
        n_rungs = levels.size();
        if (qtype == "urgency" && opts.size() > 5u) {
          opts.resize(5u);
        }
      } else if (qtype == "noul" || qtype == "ns") {
        opts = {{"yes", "Yes"}, {"no", "No"}};
      } else {
        answers_json += nano_mm::json_quote(qe.id) +
                        ":{\"type\":\"unrouted\",\"confidence\":0.0,\"sure\":0.0,"
                        "\"why\":" + nano_mm::json_quote("unsupported kind '" + qtype + "'") + "}";
        continue;
      }

      if (opts.size() > 26u) {
        return error_result(400, "decision options exceed limit of 26", "invalid_request_error");
      }

      std::string eff_state = state_raw;
      std::string eff_ask = ask;
      if (qtype == "choice") {
        (void)nano_mm::NanoMmServer::hoist_fewshot_examples_to_prefix(eff_state, eff_ask);
      }

      const TrackedPrompt prompt_tp =
          build_dory2_decision_prompt(eff_state, eff_ask, opts, media.prompt_markers);
      kps::keel::dory2::MultimodalSequence seq;
      std::vector<kps::keel::dory2::MediaInsertionItem> items;
      int prep_st = 200;
      std::string prep_err;
      if (!encode_and_build_sequence(
              prompt_tp, media, keeps, seq, items, prep_st, prep_err)) {
        return error_result(prep_st, prep_err, "invalid_request_error");
      }
      max_input_tokens = std::max(max_input_tokens, static_cast<uint32_t>(seq.token_ids.size()));
      uint32_t q_media_toks = 0u;
      for (const auto& sp : seq.media_spans) q_media_toks += sp.soft_len;
      total_media_tokens = std::max(total_media_tokens, q_media_toks);

      const std::vector<int32_t> opt_ids = resolve_decision_letter_tokens(opts.size());
      int32_t slot = -1;
      std::optional<SlotLease> lease;
      std::vector<float> logits;
      kps::keel::dory2::DoryTelemetryResult tel{};
      uint32_t cached_toks = 0u;
      int exec_st = 200;
      std::string exec_err;
      if (!execute_prefill_with_cache(
              scope, scope_ns, allow_shared_cache, std::nullopt, std::nullopt, {}, {},
              seq, items, loops, opt_ids, false,
              /*want_logits=*/!Engine::kSupportsLoopTelemetry, /*want_tel=*/true,
              http_req.transport_cancelled, slot, lease, logits, tel, cached_toks,
              exec_st, exec_err)) {
        if (exec_st == 503) return busy_result();
        return error_result(exec_st, exec_err,
                            exec_st == 499 ? "request_cancelled" : "engine_error");
      }
      total_cached_tokens += cached_toks;
      if (!allow_shared_cache) {
        std::lock_guard<std::mutex> elk(engine_mu_);
        std::string rerr;
        (void)engine_.reset_slot(slot, rerr);
        (void)engine_.erase_slot_snapshots(slot);
        const uint64_t new_ep = prefix_cache_.on_slot_reset(static_cast<uint32_t>(slot));
        std::lock_guard<std::mutex> slk(slot_mu_);
        auto& sb = slot_states_[static_cast<size_t>(slot)];
        sb.slot_epoch = new_ep;
        sb.seq_len = 0;
        sb.sealed_len = 0;
        sb.active_snapshot_id.clear();
        sb.has_last_tel = false;
        sb.last_logits.clear();
        (void)erase_slot_snapshots_unlocked(slot);
      }
      lease.reset();

      std::vector<double> scaled_logits(opts.size(), 0.0);
      for (size_t i = 0; i < opts.size(); ++i) {
        const float z = (i < tel.z4_options.size()) ? tel.z4_options[i] : 0.0f;
        scaled_logits[i] = static_cast<double>(z) / temp;
      }
      std::vector<double> probs = nano_mm::softmax_f64(scaled_logits);

      if (qtype == "choice") {
        size_t best_i = 0;
        for (size_t i = 1; i < probs.size(); ++i) {
          if (probs[i] > probs[best_i]) best_i = i;
        }
        const double best_p = std::max(probs[best_i], 0.0);
        const double sure = nano_mm::competing_log_odds(probs);
        std::string dist_json = "{";
        for (size_t i = 0; i < keys.size(); ++i) {
          if (i > 0) dist_json.push_back(',');
          dist_json += nano_mm::json_quote(keys[i]) + ":" + nano_mm::json_double(probs[i]);
        }
        dist_json.push_back('}');
        answers_json += nano_mm::json_quote(qe.id) + ":{\"type\":\"choice\",\"choice\":" +
                        nano_mm::json_quote(keys[best_i]) + ",\"p\":" + dist_json +
                        ",\"probabilities\":" + dist_json +
                        ",\"confidence\":" + nano_mm::json_double(best_p) +
                        ",\"sure\":" + nano_mm::json_double(sure);
        if (q_abstain) {
          answers_json += ",\"abstain\":" +
                          std::string(best_p < *q_abstain ? "true" : "false");
        }
        answers_json += ",\"temperature\":" + nano_mm::json_double(nano_mm::round6(temp));
        if (want_why) {
          answers_json += ",\"why\":\"dory2 option logprobs\"";
        }
        answers_json.push_back('}');
      } else if (qtype == "score" || qtype == "urgency") {
        if (qtype == "urgency") probs = nano_mm::fold_to_ladder(probs, n_rungs);
        size_t best_bin = 0;
        double expected = 0.0;
        double sum_p = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
          if (probs[i] > probs[best_bin]) best_bin = i;
          expected += static_cast<double>(i) * probs[i];
          sum_p += probs[i];
        }
        const double best_p = probs.empty() ? 0.0 : std::max(probs[best_bin], 0.0);
        const double sure = nano_mm::competing_log_odds(probs);
        answers_json += nano_mm::json_quote(qe.id) + ":{\"type\":" + nano_mm::json_quote(qtype) +
                        ",\"bin\":" + std::to_string(best_bin) +
                        ",\"score\":" + nano_mm::json_double(expected) + ",\"p\":[";
        for (size_t i = 0; i < probs.size(); ++i) {
          if (i > 0) answers_json.push_back(',');
          answers_json += nano_mm::json_double(probs[i]);
        }
        answers_json += "],\"probabilities\":{";
        for (size_t i = 0; i < probs.size(); ++i) {
          if (i > 0) answers_json.push_back(',');
          answers_json += nano_mm::json_quote(std::to_string(i)) + ":" +
                          nano_mm::json_double(probs[i]);
        }
        answers_json += "},\"legend\":{";
        for (size_t i = 0; i < probs.size(); ++i) {
          if (i > 0) answers_json.push_back(',');
          const std::string lbl =
              (i < levels.size()) ? levels[i] : ("bin" + std::to_string(i));
          answers_json += nano_mm::json_quote(std::to_string(i)) + ":" +
                          nano_mm::json_quote(lbl);
        }
        answers_json += "},\"sum_p\":" + nano_mm::json_double(nano_mm::round6(sum_p)) +
                        ",\"confidence\":" + nano_mm::json_double(best_p) +
                        ",\"sure\":" + nano_mm::json_double(sure);
        if (q_abstain) {
          answers_json += ",\"abstain\":" +
                          std::string(best_p < *q_abstain ? "true" : "false");
        }
        answers_json += ",\"temperature\":" + nano_mm::json_double(nano_mm::round6(temp));
        if (want_why) answers_json += ",\"why\":\"dory2 option logprobs\"";
        answers_json.push_back('}');
      } else {
        const double pyes = probs[0];
        const double pno = probs[1];
        const double conf = std::max(pyes, pno);
        const double sure = nano_mm::competing_log_odds({pno, pyes});
        answers_json += nano_mm::json_quote(qe.id) + ":{\"type\":" + nano_mm::json_quote(qtype) +
                        ",\"noul\":" + nano_mm::json_double(pyes) +
                        ",\"p\":[" + nano_mm::json_double(pno) + "," +
                        nano_mm::json_double(pyes) + "]" +
                        ",\"confidence\":" + nano_mm::json_double(conf) +
                        ",\"sure\":" + nano_mm::json_double(sure);
        if (q_abstain) {
          answers_json += ",\"abstain\":" +
                          std::string(conf < *q_abstain ? "true" : "false");
        }
        answers_json += ",\"temperature\":" + nano_mm::json_double(nano_mm::round6(temp));
        if (want_why) answers_json += ",\"why\":\"dory2 option logprobs\"";
        answers_json.push_back('}');
      }
    }
    answers_json.push_back('}');

    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    std::string resp = "{\"answers\":" + answers_json +
                       ",\"usage\":{\"input_tokens\":" + std::to_string(max_input_tokens) +
                       ",\"media_tokens\":" + std::to_string(total_media_tokens) +
                       ",\"output_tokens\":0" +
                       ",\"cached_tokens\":" + std::to_string(total_cached_tokens) +
                       ",\"loop_passes\":" + std::to_string(loops) +
                       ",\"latency_ms\":" + nano_mm::json_double(ms) + "}}";

    ChatPathResult r;
    r.http_status = 200;
    r.body = std::move(resp);
    return r;
  }

  Dory2MmServerConfig cfg_;
  int64_t created_epoch_{0};
  mutable std::mutex slot_mu_;
  mutable std::mutex engine_mu_;
  uint64_t slot_lru_clock_{0};
  int32_t active_requests_{0};
  bool reclaiming_{false};
  bool initialized_{false};
  mutable std::atomic<uint64_t> ephemeral_scope_seq_{0};

  Engine engine_;
  kps::keel::dory2::Dory2MmEncoder encoder_;
  kps::keel::dory2::Dory2MmPrefixCache prefix_cache_;
  kps::keel::TokenizerTable tok_table_;
  std::array<uint8_t, 32> model_weights_sha256_{};
  std::vector<SlotBookkeeping> slot_states_;
  std::unordered_map<std::string, SnapshotMeta> snapshot_meta_;
  std::mt19937_64 rng_;
};

}  // namespace kps::serve::dory2_mm
