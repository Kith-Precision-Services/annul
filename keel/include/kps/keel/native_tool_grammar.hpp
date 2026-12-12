// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Clean-room Apache-2.0 unified grammar-enforced tool-calling organ for ALL
// Annul serving families:
//   - Hearth / gpt-oss (120B & 20B) Harmony protocol
//   - Vellum / Inkling 2 Mini, Inkwell / Inkling 2 Small, and Nano protocol
//
// Plugs directly into NativeVellumSampler via NativeToolConstraint so every
// backend (Catalyst-AQL, Catalyst-CUDA, Catalyst-Metal, MLX, CPU) and every
// speculative verifier (ngram-map-k, DSpark) shares one single implementation.
//
// Contract:
//   - "required": unconstrained thinking, then must emit offered tool(s) + valid schema args.
//   - named     : unconstrained thinking, then must emit the named tool + valid schema args.
//   - "auto"    : lazy; thinking & prose stay unconstrained, wakes on call opener, holds name & schema.
//   - "none"    : forbids call openers; thinking & prose stay unconstrained.
//   - Parallel calls supported in both Harmony (<|end|><|start|>assistant...) and Inkling (<|end_message|><|message_model|>...).
//   - Precompiled & cached per tools-set hash; zero third-party / MIT / ggml dependencies.
#pragma once

#include "kps/keel/native_tool_constraint.hpp"
#include "kps/keel/native_tool_schema.hpp"
#include "kps/keel/native_tool_schema_state.hpp"
#include "kps/keel/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kps::keel {

enum class ToolGrammarFamily {
  Harmony,  // gpt-oss-120b / gpt-oss-20b Harmony wire protocol
  Inkling,  // Inkling 2 Mini (Vellum) / Small (Inkwell) / Nano wire protocol
};

enum class ToolChoicePolicy {
  Auto,      // Lazy: prose & thinking free; wakes on call opener
  Required,  // Thinking free; must emit >= 1 offered tool call
  Named,     // Thinking free; must emit >= 1 call to the named tool
  None,      // Forbids opening any tool call
};

struct ToolGrammarSpec {
  std::string name;
  std::string schema_json;
  std::shared_ptr<const NativeToolSchema> schema;
};

// Lab kill-switch respected across all Annul serves (default: enabled).
// Set ANNUL_TOOL_GRAMMAR=0|off|false|no|disabled for unconstrained lab probes.
inline bool tool_grammar_env_enabled() noexcept {
  const char* env = std::getenv("ANNUL_TOOL_GRAMMAR");
  if (!env || !*env) return true;
  std::string v(env);
  for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return !(v == "0" || v == "off" || v == "false" || v == "no" || v == "disabled");
}

// Pre-indexed vocabulary built once per server startup from TokenizerTable.
struct NativeToolGrammarVocab {
  ToolGrammarFamily family{ToolGrammarFamily::Harmony};
  std::vector<std::optional<std::string>> pieces;
  std::vector<std::uint8_t> is_turn_eog;   // True turn-ending EOG (NOT <|end|> or <|call|>)
  std::vector<std::uint8_t> is_control;    // Protocol control tokens (forbidden inside JSON strings)
  std::array<std::vector<std::uint32_t>, 256> tokens_by_first_byte;
  // Pre-indexed acceleration tables built once at server startup:
  //   - plain_json_string_words: bitset of non-control, non-EOG tokens whose piece
  //     is valid complete UTF-8 with no '"', '\\', or byte < 0x20 (legal in O(1)
  //     inside any unbounded JSON string body!).
  //   - special_json_string_tokens: small complement (~5% of vocab) needing FSM check.
  //   - pure_ws_tokens & tokens_by_first_non_ws_byte: lets JSON Lex::None skip
  //     ~100K leading-space prose tokens and inspect only structural candidates!
  std::vector<std::uint32_t> plain_json_string_words;
  std::vector<std::uint32_t> special_json_string_tokens;
  std::vector<std::uint32_t> pure_ws_tokens;
  std::array<std::vector<std::uint32_t>, 256> tokens_by_first_non_ws_byte;

  // Harmony special token IDs (UINT32_MAX if absent).
  std::uint32_t harmony_start_id{UINT32_MAX};
  std::uint32_t harmony_end_id{UINT32_MAX};
  std::uint32_t harmony_channel_id{UINT32_MAX};
  std::uint32_t harmony_constrain_id{UINT32_MAX};
  std::uint32_t harmony_message_id{UINT32_MAX};
  std::uint32_t harmony_call_id{UINT32_MAX};
  std::uint32_t harmony_return_id{UINT32_MAX};

  // Inkling special token IDs (UINT32_MAX if absent).
  std::uint32_t inkling_message_model_id{UINT32_MAX};
  std::uint32_t inkling_thinking_id{UINT32_MAX};
  std::uint32_t inkling_text_id{UINT32_MAX};
  std::uint32_t inkling_invoke_json_id{UINT32_MAX};
  std::uint32_t inkling_invoke_text_id{UINT32_MAX};
  std::uint32_t inkling_end_message_id{UINT32_MAX};

  std::size_t size() const noexcept { return pieces.size(); }

  static std::shared_ptr<const NativeToolGrammarVocab> build(
      const TokenizerTable& tok,
      ToolGrammarFamily fam,
      std::size_t override_vocab_size = 0) {
    if (!tok.loaded || tok.tokens.empty()) {
      throw std::invalid_argument("cannot build tool grammar vocabulary from unloaded tokenizer");
    }
    const std::size_t n_tok = tok.tokens.size();
    const std::size_t n = (override_vocab_size > n_tok) ? override_vocab_size : n_tok;
    auto v = std::make_shared<NativeToolGrammarVocab>();
    v->family = fam;
    v->pieces.resize(n);
    v->is_turn_eog.assign(n, 0u);
    v->is_control.assign(n, 0u);

    auto is_harmony_protocol = [](std::string_view p) {
      return p == "<|start|>" || p == "<|end|>" || p == "<|channel|>" ||
             p == "<|constrain|>" || p == "<|message|>" || p == "<|call|>";
    };
    auto is_inkling_protocol = [](std::string_view p) {
      return p == "<|message_model|>" || p == "<|content_thinking|>" ||
             p == "<|content_text|>" || p == "<|content_invoke_tool_json|>" ||
             p == "<|content_invoke_tool_text|>" || p == "<|end_message|>";
    };

    for (std::uint32_t id = 0; id < n_tok; ++id) {
      const std::string& raw = tok.tokens[id];
      if (fam == ToolGrammarFamily::Harmony) {
        if (raw == "<|start|>") v->harmony_start_id = id;
        else if (raw == "<|end|>") v->harmony_end_id = id;
        else if (raw == "<|channel|>") v->harmony_channel_id = id;
        else if (raw == "<|constrain|>") v->harmony_constrain_id = id;
        else if (raw == "<|message|>") v->harmony_message_id = id;
        else if (raw == "<|call|>") v->harmony_call_id = id;
        else if (raw == "<|return|>") v->harmony_return_id = id;

        if (is_harmony_protocol(raw)) {
          v->is_control[id] = 1u;
          v->pieces[id] = raw;
          continue;
        }
        if (raw == "<|return|>" || raw == "<|endoftext|>" ||
            (is_eog(tok, id) && raw != "<|end|>" && raw != "<|call|>")) {
          v->is_turn_eog[id] = 1u;
          v->is_control[id] = 1u;
          v->pieces[id] = std::nullopt;
          continue;
        }
      } else {
        if (raw == "<|message_model|>") v->inkling_message_model_id = id;
        else if (raw == "<|content_thinking|>") v->inkling_thinking_id = id;
        else if (raw == "<|content_text|>") v->inkling_text_id = id;
        else if (raw == "<|content_invoke_tool_json|>") v->inkling_invoke_json_id = id;
        else if (raw == "<|content_invoke_tool_text|>") v->inkling_invoke_text_id = id;
        else if (raw == "<|end_message|>") v->inkling_end_message_id = id;

        if (is_inkling_protocol(raw)) {
          v->is_control[id] = 1u;
          v->pieces[id] = raw;
          continue;
        }
        if (is_eog(tok, id)) {
          v->is_turn_eog[id] = 1u;
          v->is_control[id] = 1u;
          v->pieces[id] = std::nullopt;
          continue;
        }
      }

      if (is_control_token(tok, id)) {
        v->is_control[id] = 1u;
        v->pieces[id] = std::nullopt;
        continue;
      }
      const TokenType tt =
          (id < tok.token_types.size()) ? static_cast<TokenType>(tok.token_types[id])
                                        : TokenType::Normal;
      if (tt == TokenType::Unused) {
        v->pieces[id] = std::nullopt;
        continue;
      }
      v->pieces[id] = token_to_piece(tok, id, /*special=*/false);
    }

    if (tok.eos_known && tok.eos_id < n_tok) {
      const auto eos = static_cast<std::uint32_t>(tok.eos_id);
      if (eos != v->harmony_end_id && eos != v->harmony_call_id) {
        v->is_turn_eog[eos] = 1u;
      }
    }

    auto is_plain_json_str = [](std::string_view s) noexcept -> bool {
      if (s.empty()) return false;
      std::size_t i = 0;
      const std::size_t len = s.size();
      while (i < len) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x20 || c == '"' || c == '\\') return false;
        if (c < 0x80) {
          ++i;
          continue;
        }
        unsigned need = 0;
        unsigned char min1 = 0x80, max1 = 0xbf;
        if (c >= 0xc2 && c <= 0xdf) {
          need = 1;
        } else if (c >= 0xe0 && c <= 0xef) {
          need = 2;
          if (c == 0xe0) min1 = 0xa0;
          if (c == 0xed) max1 = 0x9f;
        } else if (c >= 0xf0 && c <= 0xf4) {
          need = 3;
          if (c == 0xf0) min1 = 0x90;
          if (c == 0xf4) max1 = 0x8f;
        } else {
          return false;
        }
        if (i + need >= len) return false;
        const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        if (c1 < min1 || c1 > max1) return false;
        for (unsigned k = 2; k <= need; ++k) {
          const unsigned char ck = static_cast<unsigned char>(s[i + k]);
          if (ck < 0x80 || ck > 0xbf) return false;
        }
        i += 1 + need;
      }
      return true;
    };

    v->plain_json_string_words.assign((n + 31) / 32, 0u);
    for (std::uint32_t id = 0; id < n_tok; ++id) {
      if (v->is_turn_eog[id]) continue;
      if (v->pieces[id] && !v->pieces[id]->empty()) {
        const std::string& p = *v->pieces[id];
        v->tokens_by_first_byte[static_cast<unsigned char>(p[0])].push_back(id);
        if (!v->is_control[id]) {
          if (is_plain_json_str(p)) {
            v->plain_json_string_words[id / 32] |= (1u << (id % 32));
          } else {
            v->special_json_string_tokens.push_back(id);
          }
          std::size_t pos = 0;
          while (pos < p.size() && (p[pos] == ' ' || p[pos] == '\t' || p[pos] == '\n' || p[pos] == '\r')) {
            ++pos;
          }
          if (pos == p.size()) {
            v->pure_ws_tokens.push_back(id);
          } else {
            v->tokens_by_first_non_ws_byte[static_cast<unsigned char>(p[pos])].push_back(id);
          }
        }
      }
    }
    return v;
  }
};

// Shared compiled tool-set + cross-request MaskMemo cache entry.
struct NativeCompiledToolSet {
  ToolGrammarFamily family{ToolGrammarFamily::Harmony};
  ToolChoicePolicy policy{ToolChoicePolicy::Auto};
  std::uint64_t hash{0};
  std::vector<ToolGrammarSpec> tools;  // Filtered for Named; empty for None

  struct MaskMemo {
    mutable std::mutex mu;
    std::unordered_map<std::string, std::vector<std::uint32_t>> masks;
    std::uint64_t builds{0};
    std::uint64_t hits{0};
  };
  std::shared_ptr<MaskMemo> memo{std::make_shared<MaskMemo>()};
};

// Thread-safe LRU cache of compiled tool sets keyed by exact tools-set signature.
class NativeToolGrammarCache {
 public:
  explicit NativeToolGrammarCache(std::size_t max_entries = 128) : max_entries_(max_entries) {}

  std::shared_ptr<const NativeCompiledToolSet> get_or_compile(
      ToolGrammarFamily family,
      ToolChoicePolicy policy,
      std::string_view named_function,
      const std::vector<ToolGrammarSpec>& offered_tools) {
    // Filter offered tools for Named policy; clear for None.
    std::vector<ToolGrammarSpec> active;
    if (policy != ToolChoicePolicy::None) {
      if (policy == ToolChoicePolicy::Named && !named_function.empty()) {
        for (const auto& t : offered_tools) {
          if (t.name == named_function) active.push_back(t);
        }
        // If named_function is not in offered_tools, fall back to a permissive
        // object schema under that exact name so the named choice still holds.
        if (active.empty()) {
          ToolGrammarSpec fallback;
          fallback.name = std::string(named_function);
          fallback.schema_json = "{}";
          active.push_back(std::move(fallback));
        }
      } else {
        active = offered_tools;
      }
    }

    // Build canonical cache key & FNV-1a hash.
    std::string key;
    key.reserve(64 + active.size() * 64);
    key.push_back(static_cast<char>('0' + static_cast<int>(family)));
    key.push_back(':');
    key.push_back(static_cast<char>('0' + static_cast<int>(policy)));
    key.push_back(':');
    for (const auto& t : active) {
      key += t.name;
      key.push_back('=');
      key += t.schema_json.empty() ? "{}" : t.schema_json;
      key.push_back('\x1f');
    }
    const std::uint64_t h = fnv1a_64(key);

    {
      std::lock_guard<std::mutex> lock(mu_);
      const auto it = map_.find(key);
      if (it != map_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);
        return it->second->second;
      }
    }

    auto compiled = std::make_shared<NativeCompiledToolSet>();
    compiled->family = family;
    compiled->policy = policy;
    compiled->hash = h;
    compiled->tools.reserve(active.size());
    for (auto& t : active) {
      if (!t.schema) {
        try {
          if (!t.schema_json.empty()) {
            t.schema = native_compile_tool_schema(t.schema_json);
          }
        } catch (const std::exception&) {
          t.schema.reset();
        }
        if (!t.schema || !(t.schema->types & NativeToolSchema::Object)) {
          auto obj = std::make_shared<NativeToolSchema>();
          obj->types = NativeToolSchema::Object;
          t.schema = std::move(obj);
        }
      }
      compiled->tools.push_back(std::move(t));
    }

    {
      std::lock_guard<std::mutex> lock(mu_);
      const auto it = map_.find(key);
      if (it != map_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);
        return it->second->second;
      }
      lru_.emplace_front(key, compiled);
      map_[key] = lru_.begin();
      if (lru_.size() > max_entries_) {
        map_.erase(lru_.back().first);
        lru_.pop_back();
      }
    }
    return compiled;
  }

 private:
  static std::uint64_t fnv1a_64(std::string_view s) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
      h ^= static_cast<std::uint64_t>(c);
      h *= 1099511628211ULL;
    }
    return h;
  }

  std::size_t max_entries_{128};
  mutable std::mutex mu_;
  using Entry = std::pair<std::string, std::shared_ptr<const NativeCompiledToolSet>>;
  std::list<Entry> lru_;
  std::unordered_map<std::string, std::list<Entry>::iterator> map_;
};

// ---------------------------------------------------------------------------
// Family FSM 1: Harmony (gpt-oss-120b / gpt-oss-20b)
// ---------------------------------------------------------------------------
// Tracks Harmony generation immediately after prefilled "<|start|>assistant".
// - Never constrains thinking inside BodyAnalysis.
// - Never constrains prose inside BodyFinal.
// - Supports BOTH canonical Harmony header orders:
//     Order A: " to=functions.<NAME><|channel|>commentary[ json|<|constrain|>json]<|message|>"
//     Order B: "<|channel|>commentary to=functions.<NAME>[ json|<|constrain|>json]<|message|>"
// - Supports parallel calls via "<|end|><|start|>assistant..." after completing a call.
class HarmonyToolFsm {
 public:
  explicit HarmonyToolFsm(std::shared_ptr<const NativeCompiledToolSet> compiled)
      : compiled_(std::move(compiled)) {}

  bool ended() const noexcept { return phase_ == Phase::Ended; }
  bool in_json_args() const noexcept { return phase_ == Phase::Args; }
  bool is_unbounded_json_string_body() const noexcept {
    return phase_ == Phase::Args && args_state_ && args_state_->is_unbounded_string_body();
  }
  bool is_json_lex_none() const noexcept {
    return phase_ == Phase::Args && args_state_ && args_state_->is_lex_none();
  }
  std::size_t json_ws_remaining() const noexcept {
    return (phase_ == Phase::Args && args_state_) ? args_state_->ws_remaining() : 0;
  }
  bool may_accept_json_non_ws_byte(unsigned char c) const {
    return phase_ == Phase::Args && args_state_ && args_state_->may_accept_first_non_ws_byte(c);
  }
  std::string diagnostic_state() const {
    const char* p = "unknown";
    switch (phase_) {
      case Phase::HeaderStart: p = "HeaderStart"; break;
      case Phase::HeaderChannel: p = "HeaderChannel"; break;
      case Phase::HeaderRecipName: p = "HeaderRecipName"; break;
      case Phase::HeaderPostNameChannel: p = "HeaderPostNameChannel"; break;
      case Phase::HeaderChanRecipName: p = "HeaderChanRecipName"; break;
      case Phase::HeaderPreMessage: p = "HeaderPreMessage"; break;
      case Phase::HeaderConstrain: p = "HeaderConstrain"; break;
      case Phase::BodyAnalysis: p = "BodyAnalysis"; break;
      case Phase::BodyFinal: p = "BodyFinal"; break;
      case Phase::Args: p = "Args"; break;
      case Phase::AfterArgs: p = "AfterArgs"; break;
      case Phase::BetweenMessages: p = "BetweenMessages"; break;
      case Phase::ExpectAssistant: p = "ExpectAssistant"; break;
      case Phase::Ended: p = "Ended"; break;
    }
    std::string out = std::string("phase=") + p;
    if (phase_ == Phase::Args && args_state_) {
      out += " lex=";
      out += args_state_->diagnostic_lex();
      out += " ws=";
      out += std::to_string(args_state_->ws_streak());
    }
    return out;
  }

  // Zero-overhead fast check: true ONLY when this step must mask tokens.
  bool is_active() const noexcept {
    if (phase_ == Phase::Ended) return false;
    const auto pol = compiled_->policy;
    if (phase_ == Phase::BodyAnalysis) {
      // Thinking text is 100% unconstrained on the O(1) fast-body path, while
      // always blocking stray <|call|> (invalid inside analysis in every mode)
      // and premature EOG in Required/Named so selection and commit never disagree.
      return true;
    }
    if (phase_ == Phase::BodyFinal) {
      // Visible prose is completely unconstrained in Auto/Required(post-call);
      // in None mode we only guard against <|call|>.
      return pol == ToolChoicePolicy::None;
    }
    // Header / Args / AfterArgs / BetweenMessages are compact structural states.
    return true;
  }

  // Fast O(1) path for BodyAnalysis & BodyFinal (skips piece byte-stepping!).
  bool is_fast_body_phase() const noexcept {
    return phase_ == Phase::BodyAnalysis || phase_ == Phase::BodyFinal;
  }

  bool is_token_allowed_fast(std::uint32_t id, const NativeToolGrammarVocab& vocab) const noexcept {
    if (phase_ == Phase::BodyAnalysis) {
      if (id == vocab.harmony_call_id) return false;
      if (id < vocab.is_turn_eog.size() && vocab.is_turn_eog[id]) {
        const auto pol = compiled_->policy;
        return !((pol == ToolChoicePolicy::Required || pol == ToolChoicePolicy::Named) &&
                 calls_completed_ == 0);
      }
      return true;
    }
    if (phase_ == Phase::BodyFinal) {
      if (compiled_->policy == ToolChoicePolicy::None && id == vocab.harmony_call_id) {
        return false;
      }
      return true;
    }
    return false;
  }

  bool accepts_turn_eog() const noexcept {
    if (phase_ == Phase::Ended) return false;
    const bool must_call =
        (compiled_->policy == ToolChoicePolicy::Required ||
         compiled_->policy == ToolChoicePolicy::Named) &&
        calls_completed_ == 0;
    if (phase_ == Phase::BodyFinal) return !must_call;
    if (phase_ == Phase::BodyAnalysis) return !must_call;
    if (phase_ == Phase::BetweenMessages) return !must_call;
    return false;
  }

  std::string cache_key() const {
    if (phase_ == Phase::Args && args_state_) {
      const auto inner = args_state_->word_cache_key();
      if (inner.empty()) return {};
      return "h-args:" + std::to_string(compiled_->hash) + ":" +
             std::to_string(selected_tool_) + ":" + inner;
    }
    if (phase_ == Phase::HeaderStart && buf_.empty()) {
      return "h-hdr-start:" + std::to_string(compiled_->hash) + ":" +
             std::to_string(int(had_analysis_)) + ":" + std::to_string(calls_completed_ > 0);
    }
    if (phase_ == Phase::BetweenMessages && buf_.empty()) {
      return "h-between:" + std::to_string(compiled_->hash) + ":" +
             std::to_string(calls_completed_ > 0);
    }
    if (phase_ == Phase::AfterArgs && after_ws_ == 0) {
      return "h-after-args:" + std::to_string(compiled_->hash);
    }
    return {};
  }

  bool may_accept_first_byte(unsigned char c) const noexcept {
    switch (phase_) {
      case Phase::Ended:
        return false;
      case Phase::BodyAnalysis:
      case Phase::BodyFinal:
        return true;
      case Phase::BetweenMessages:
        return c == '<';
      case Phase::ExpectAssistant:
        return expect_pos_ < 9 && c == static_cast<unsigned char>("assistant"[expect_pos_]);
      case Phase::HeaderStart:
        if (buf_.empty()) {
          if (c == '<') return true;
          if (allow_tool_open()) return c == ' ' || c == 't';
          return false;
        }
        return c == 't' || c == 'o' || c == '=' || c == 'f' || c == 'u' || c == 'n' ||
               c == 'c' || c == 'i' || c == 's' || c == '.' || c == '<' || c == ' ';
      case Phase::HeaderChannel:
        return c == 'a' || c == 'n' || c == 'l' || c == 'y' || c == 's' || c == 'i' ||
               c == 'f' || c == 'c' || c == 'o' || c == 'm' || c == 'e' || c == 't' ||
               c == 'r' || c == '<' || c == ' ' || c == '=' || c == 'u' || c == '.';
      case Phase::HeaderRecipName:
      case Phase::HeaderChanRecipName: {
        const std::size_t n = buf_.size();
        for (const auto& t : compiled_->tools) {
          if (t.name.size() > n && t.name.compare(0, n, buf_) == 0 &&
              static_cast<unsigned char>(t.name[n]) == c) {
            return true;
          }
          if (t.name == buf_) {
            if (phase_ == Phase::HeaderRecipName && (c == '<' || c == ' ')) return true;
            if (phase_ == Phase::HeaderChanRecipName && (c == '<' || c == ' ')) return true;
          }
        }
        return false;
      }
      case Phase::HeaderPostNameChannel: {
        static constexpr std::string_view kComm = "commentary";
        return expect_pos_ < kComm.size() && c == static_cast<unsigned char>(kComm[expect_pos_]);
      }
      case Phase::HeaderPreMessage:
        return c == '<' || c == ' ' || c == 'j' || c == 's' || c == 'o' || c == 'n';
      case Phase::HeaderConstrain:
        return c == 'j' || c == 's' || c == 'o' || c == 'n' || c == '<' || c == ' ';
      case Phase::Args:
        return args_state_ ? args_state_->may_accept_first_byte(c) : false;
      case Phase::AfterArgs:
        return c == '<' || (after_ws_ < 8 && (c == ' ' || c == '\n' || c == '\r' || c == '\t'));
    }
    return false;
  }

  bool can_advance(std::string_view piece, bool is_ctrl) const {
    if (piece.empty() || phase_ == Phase::Ended) return false;
    if (!may_accept_first_byte(static_cast<unsigned char>(piece[0]))) return false;
    HarmonyToolFsm probe(*this);
    return probe.consume(piece, is_ctrl);
  }

  bool advance_token(std::uint32_t id, const NativeToolGrammarVocab& vocab) {
    if (phase_ == Phase::Ended || id >= vocab.size()) return false;
    if (vocab.is_turn_eog[id]) {
      if (!accepts_turn_eog()) return false;
      phase_ = Phase::Ended;
      return true;
    }
    // Fast O(1) path inside unconstrained thinking or prose bodies.
    if (phase_ == Phase::BodyAnalysis) {
      if (id == vocab.harmony_call_id) return false;
      if (id == vocab.harmony_end_id) {
        phase_ = Phase::BetweenMessages;
        buf_.clear();
      }
      return true;
    }
    if (phase_ == Phase::BodyFinal) {
      if (compiled_->policy == ToolChoicePolicy::None && id == vocab.harmony_call_id) {
        return false;
      }
      if (id == vocab.harmony_end_id) {
        phase_ = Phase::BetweenMessages;
        buf_.clear();
      }
      return true;
    }
    const bool is_ctrl = vocab.is_control[id] != 0u;
    if (phase_ == Phase::Args && is_ctrl) return false;
    const auto& piece = vocab.pieces[id];
    if (!piece) return false;
    HarmonyToolFsm next(*this);
    if (!next.consume(*piece, is_ctrl)) return false;
    *this = std::move(next);
    return true;
  }

 private:
  enum class Phase {
    HeaderStart,            // right after <|start|>assistant
    HeaderChannel,          // right after <|channel|>
    HeaderRecipName,        // Order A: matching <NAME> after " to=functions."
    HeaderPostNameChannel,  // Order A: matching "commentary" after "<|channel|>"
    HeaderChanRecipName,    // Order B: matching <NAME> after "<|channel|>commentary to=functions."
    HeaderPreMessage,       // optional " json" or "<|constrain|>json", then "<|message|>"
    HeaderConstrain,        // right after "<|constrain|>", matching "json<|message|>"
    BodyAnalysis,           // unconstrained thinking until "<|end|>"
    BodyFinal,              // unconstrained final/commentary prose until "<|end|>" or EOG
    Args,                   // schema-constrained JSON object for selected_tool_
    AfterArgs,              // optional ws then "<|call|>" or "<|end|>"
    BetweenMessages,        // after "<|end|>", expecting "<|start|>" or EOG
    ExpectAssistant,        // after "<|start|>", expecting "assistant"
    Ended,
  };

  std::shared_ptr<const NativeCompiledToolSet> compiled_;
  Phase phase_{Phase::HeaderStart};
  bool had_analysis_{false};
  std::size_t calls_completed_{0};
  std::size_t selected_tool_{0};
  std::size_t expect_pos_{0};
  std::size_t after_ws_{0};
  std::string buf_;
  std::optional<NativeToolSchemaState> args_state_;

  bool allow_tool_open() const noexcept {
    return compiled_->policy != ToolChoicePolicy::None && !compiled_->tools.empty();
  }
  bool allow_analysis() const noexcept {
    if (compiled_->policy == ToolChoicePolicy::Required ||
        compiled_->policy == ToolChoicePolicy::Named) {
      return !had_analysis_ && calls_completed_ == 0;
    }
    return true;
  }
  bool allow_final() const noexcept {
    if (compiled_->policy == ToolChoicePolicy::Required ||
        compiled_->policy == ToolChoicePolicy::Named) {
      return calls_completed_ > 0;
    }
    return true;
  }

  static bool is_prefix(std::string_view full, std::string_view p) noexcept {
    return p.size() <= full.size() && full.compare(0, p.size(), p) == 0;
  }

  std::optional<std::size_t> exact_tool_index(std::string_view name) const noexcept {
    for (std::size_t i = 0; i < compiled_->tools.size(); ++i) {
      if (compiled_->tools[i].name == name) return i;
    }
    return std::nullopt;
  }

  bool has_tool_prefix(std::string_view prefix) const noexcept {
    for (const auto& t : compiled_->tools) {
      if (is_prefix(t.name, prefix)) return true;
    }
    return false;
  }

  void enter_args() {
    phase_ = Phase::Args;
    buf_.clear();
    args_state_.emplace(compiled_->tools[selected_tool_].schema);
  }

  bool consume(std::string_view piece, bool is_ctrl) {
    std::size_t i = 0;
    while (i < piece.size()) {
      if (phase_ == Phase::Args) {
        if (is_ctrl) return false;
        // Chunk up to and including the next '}' so tokens like "}}" transition
        // cleanly to AfterArgs without over-feeding args_state_.
        const std::size_t close_pos = piece.find('}', i);
        const std::size_t end =
            (close_pos == std::string_view::npos) ? piece.size() : (close_pos + 1);
        const std::string_view chunk = piece.substr(i, end - i);
        if (!args_state_->advance(chunk)) return false;
        i = end;
        if (args_state_->accepting()) {
          phase_ = Phase::AfterArgs;
          after_ws_ = 0;
          buf_.clear();
        }
        continue;
      }
      if (!step_byte(static_cast<unsigned char>(piece[i]), is_ctrl)) return false;
      ++i;
    }
    return true;
  }

  bool step_byte(unsigned char uc, bool is_ctrl) {
    const char c = static_cast<char>(uc);
    // In Harmony structural phases (everything except BodyAnalysis/BodyFinal/Args),
    // protocol tags "<|...|>" may ONLY be produced by real control tokens, never
    // spoofed character-by-character by plain text '<' tokens.
    if (phase_ != Phase::BodyAnalysis && phase_ != Phase::BodyFinal &&
        c == '<' && !is_ctrl) {
      return false;
    }
    switch (phase_) {
      case Phase::Ended:
        return false;

      case Phase::BodyAnalysis:
        if (c == '<' || !buf_.empty()) {
          buf_.push_back(c);
          if (is_prefix("<|end|>", buf_)) {
            if (buf_ == "<|end|>") {
              buf_.clear();
              phase_ = Phase::BetweenMessages;
            }
            return true;
          }
          if (is_prefix("<|call|>", buf_)) {
            return buf_ != "<|call|>";  // forbid <|call|> inside analysis
          }
          buf_.clear();
        }
        return true;

      case Phase::BodyFinal:
        if (c == '<' || !buf_.empty()) {
          buf_.push_back(c);
          if (is_prefix("<|end|>", buf_)) {
            if (buf_ == "<|end|>") {
              buf_.clear();
              phase_ = Phase::BetweenMessages;
            }
            return true;
          }
          if (compiled_->policy == ToolChoicePolicy::None && is_prefix("<|call|>", buf_)) {
            return buf_ != "<|call|>";
          }
          buf_.clear();
        }
        return true;

      case Phase::BetweenMessages:
        buf_.push_back(c);
        if (!is_prefix("<|start|>", buf_)) return false;
        if (buf_ == "<|start|>") {
          buf_.clear();
          phase_ = Phase::ExpectAssistant;
          expect_pos_ = 0;
        }
        return true;

      case Phase::ExpectAssistant: {
        static constexpr std::string_view kAsst = "assistant";
        if (expect_pos_ >= kAsst.size() || c != kAsst[expect_pos_]) return false;
        if (++expect_pos_ == kAsst.size()) {
          phase_ = Phase::HeaderStart;
          buf_.clear();
        }
        return true;
      }

      case Phase::HeaderStart: {
        // Branch 1: "<|channel|>"
        // Branch 2 (Order A, if tool open allowed): "[ ]to=functions."
        buf_.push_back(c);
        if (is_prefix("<|channel|>", buf_)) {
          if (buf_ == "<|channel|>") {
            buf_.clear();
            phase_ = Phase::HeaderChannel;
          }
          return true;
        }
        if (allow_tool_open()) {
          if (is_prefix(" to=functions.", buf_) || is_prefix("to=functions.", buf_)) {
            if (buf_ == " to=functions." || buf_ == "to=functions.") {
              buf_.clear();
              phase_ = Phase::HeaderRecipName;
            }
            return true;
          }
        }
        return false;
      }

      case Phase::HeaderChannel: {
        // Matches:
        //   "analysis<|message|>"                (if allow_analysis())
        //   "final<|message|>"                   (if allow_final())
        //   "commentary<|message|>"              (if allow_final())
        //   "commentary to=functions."           (Order B, if allow_tool_open())
        buf_.push_back(c);
        if (allow_analysis() && is_prefix("analysis<|message|>", buf_)) {
          if (buf_ == "analysis<|message|>") {
            buf_.clear();
            had_analysis_ = true;
            phase_ = Phase::BodyAnalysis;
          }
          return true;
        }
        if (allow_final() && is_prefix("final<|message|>", buf_)) {
          if (buf_ == "final<|message|>") {
            buf_.clear();
            phase_ = Phase::BodyFinal;
          }
          return true;
        }
        if (allow_final() && is_prefix("commentary<|message|>", buf_)) {
          if (buf_ == "commentary<|message|>") {
            buf_.clear();
            phase_ = Phase::BodyFinal;
          }
          return true;
        }
        if (allow_tool_open() && is_prefix("commentary to=functions.", buf_)) {
          if (buf_ == "commentary to=functions.") {
            buf_.clear();
            phase_ = Phase::HeaderChanRecipName;
          }
          return true;
        }
        return false;
      }

      case Phase::HeaderRecipName: {
        // Order A: matching offered tool name, terminated by "<|channel|>"
        // (with optional space) or directly "<|constrain|>" / "<|message|>".
        if (c == '<' || c == ' ' ||
            (!buf_.empty() && (buf_.find('<') != std::string::npos || buf_.find(' ') != std::string::npos))) {
          const auto sep = buf_.find_first_of("< ");
          const std::string_view name_part =
              (sep == std::string::npos) ? std::string_view(buf_) : std::string_view(buf_).substr(0, sep);
          const auto idx = exact_tool_index(name_part);
          if (!idx) return false;
          std::string tag = (sep == std::string::npos) ? std::string() : buf_.substr(sep);
          tag.push_back(c);
          if (tag == " ") {
            buf_.push_back(c);
            return true;
          }
          std::string_view tview = tag;
          if (!tview.empty() && tview.front() == ' ') tview.remove_prefix(1);
          if (is_prefix("<|channel|>", tview)) {
            if (tview == "<|channel|>") {
              selected_tool_ = *idx;
              buf_.clear();
              phase_ = Phase::HeaderPostNameChannel;
              expect_pos_ = 0;
              return true;
            }
            buf_.push_back(c);
            return true;
          }
          if (is_prefix("<|constrain|>", tview)) {
            if (tview == "<|constrain|>") {
              selected_tool_ = *idx;
              buf_.clear();
              phase_ = Phase::HeaderConstrain;
              return true;
            }
            buf_.push_back(c);
            return true;
          }
          if (is_prefix("<|message|>", tview)) {
            if (tview == "<|message|>") {
              selected_tool_ = *idx;
              enter_args();
              return true;
            }
            buf_.push_back(c);
            return true;
          }
          return false;
        }
        buf_.push_back(c);
        return has_tool_prefix(buf_);
      }

      case Phase::HeaderPostNameChannel: {
        static constexpr std::string_view kComm = "commentary";
        if (expect_pos_ >= kComm.size() || c != kComm[expect_pos_]) return false;
        if (++expect_pos_ == kComm.size()) {
          phase_ = Phase::HeaderPreMessage;
          buf_.clear();
        }
        return true;
      }

      case Phase::HeaderChanRecipName: {
        // Order B: matching offered tool name, terminated by "<|message|>", "<|constrain|>", or " ".
        if (c == '<' || c == ' ' ||
            (!buf_.empty() && (buf_.find('<') != std::string::npos || buf_.find(' ') != std::string::npos))) {
          const auto sep = buf_.find_first_of("< ");
          const std::string_view name_part =
              (sep == std::string::npos) ? std::string_view(buf_) : std::string_view(buf_).substr(0, sep);
          const auto idx = exact_tool_index(name_part);
          if (!idx) return false;
          selected_tool_ = *idx;
          if (sep == std::string::npos) {
            buf_.clear();
            phase_ = Phase::HeaderPreMessage;
            return step_byte(uc, is_ctrl);
          }
          return false;
        }
        buf_.push_back(c);
        return has_tool_prefix(buf_);
      }

      case Phase::HeaderPreMessage: {
        // Accepts:
        //   "<|message|>"
        //   "<|constrain|>"          -> HeaderConstrain
        //   " <|constrain|>"         -> HeaderConstrain
        //   " json<|message|>"       -> Args
        //   " json<|constrain|>..."  (not needed; canonical is " json<|message|>" or "<|constrain|>json<|message|>")
        //   " <|message|>"           -> Args
        buf_.push_back(c);
        if (is_prefix("<|message|>", buf_) || is_prefix(" <|message|>", buf_) ||
            is_prefix(" json<|message|>", buf_)) {
          if (buf_ == "<|message|>" || buf_ == " <|message|>" || buf_ == " json<|message|>") {
            enter_args();
          }
          return true;
        }
        if (is_prefix("<|constrain|>", buf_) || is_prefix(" <|constrain|>", buf_)) {
          if (buf_ == "<|constrain|>" || buf_ == " <|constrain|>") {
            buf_.clear();
            phase_ = Phase::HeaderConstrain;
          }
          return true;
        }
        return false;
      }

      case Phase::HeaderConstrain: {
        buf_.push_back(c);
        if (is_prefix("json<|message|>", buf_) || is_prefix(" json<|message|>", buf_)) {
          if (buf_ == "json<|message|>" || buf_ == " json<|message|>") {
            enter_args();
          }
          return true;
        }
        return false;
      }

      case Phase::AfterArgs: {
        if (buf_.empty() && (c == ' ' || c == '\n' || c == '\r' || c == '\t')) {
          if (after_ws_ >= 8) return false;
          ++after_ws_;
          return true;
        }
        buf_.push_back(c);
        if (is_prefix("<|call|>", buf_)) {
          if (buf_ == "<|call|>") {
            ++calls_completed_;
            buf_.clear();
            phase_ = Phase::Ended;
          }
          return true;
        }
        if (is_prefix("<|end|>", buf_)) {
          if (buf_ == "<|end|>") {
            ++calls_completed_;
            buf_.clear();
            phase_ = Phase::BetweenMessages;
          }
          return true;
        }
        return false;
      }

      case Phase::Args:
        return false;  // handled in consume()
    }
    return false;
  }
};

// ---------------------------------------------------------------------------
// Family FSM 2: Inkling 2 (Vellum / Inkwell / Nano)
// ---------------------------------------------------------------------------
// Wire protocol:
//   - Thinking : <|message_model|><|content_thinking|>...<|end_message|> (NEVER constrained!)
//   - Prose    : <|message_model|><|content_text|>...<|end_message|>     (free in Auto/None)
//   - Tool call: <|message_model|>[<NAME>]<|content_invoke_tool_json|>{"name":"<NAME>","args":<SCHEMA>}<|end_message|>
//   - Parallel : after <|end_message|>, allows EOG or another <|message_model|> call!
class InklingToolFsm {
 public:
  explicit InklingToolFsm(std::shared_ptr<const NativeCompiledToolSet> compiled)
      : compiled_(std::move(compiled)) {
    if (compiled_->policy == ToolChoicePolicy::Auto ||
        compiled_->policy == ToolChoicePolicy::None) {
      phase_ = Phase::Dormant;
    } else {
      phase_ = Phase::RoleTag;
    }
  }

  bool ended() const noexcept { return phase_ == Phase::Ended; }
  bool in_json_args() const noexcept {
    return phase_ == Phase::OuterOpen || phase_ == Phase::NameKey ||
           phase_ == Phase::NameColon || phase_ == Phase::NameValue ||
           phase_ == Phase::Comma || phase_ == Phase::ArgsKey ||
           phase_ == Phase::ArgsColon || phase_ == Phase::Args ||
           phase_ == Phase::OuterClose;
  }
  bool is_unbounded_json_string_body() const noexcept {
    return phase_ == Phase::Args && args_state_ && args_state_->is_unbounded_string_body();
  }
  bool is_json_lex_none() const noexcept {
    return phase_ == Phase::Args && args_state_ && args_state_->is_lex_none();
  }
  std::size_t json_ws_remaining() const noexcept {
    return (phase_ == Phase::Args && args_state_) ? args_state_->ws_remaining() : 0;
  }
  bool may_accept_json_non_ws_byte(unsigned char c) const {
    return phase_ == Phase::Args && args_state_ && args_state_->may_accept_first_non_ws_byte(c);
  }
  std::string diagnostic_state() const {
    std::string out = "phase=" + std::to_string(static_cast<int>(phase_));
    if (phase_ == Phase::Args && args_state_) {
      out += " lex=";
      out += args_state_->diagnostic_lex();
      out += " ws=";
      out += std::to_string(args_state_->ws_streak());
    }
    return out;
  }

  bool is_active() const noexcept {
    if (phase_ == Phase::Ended) return false;
    if (phase_ == Phase::Dormant) {
      return compiled_->policy == ToolChoicePolicy::None;
    }
    if (phase_ == Phase::ThinkingBody) {
      return (compiled_->policy == ToolChoicePolicy::Required ||
              compiled_->policy == ToolChoicePolicy::Named) &&
             calls_completed_ == 0;
    }
    return true;
  }

  bool is_fast_body_phase() const noexcept {
    return phase_ == Phase::Dormant || phase_ == Phase::ThinkingBody;
  }

  bool is_token_allowed_fast(std::uint32_t id, const NativeToolGrammarVocab& vocab) const noexcept {
    if (phase_ == Phase::Dormant) {
      if (compiled_->policy == ToolChoicePolicy::None &&
          (id == vocab.inkling_invoke_json_id || id == vocab.inkling_invoke_text_id)) {
        return false;
      }
      return true;
    }
    if (phase_ == Phase::ThinkingBody) {
      if (id < vocab.is_turn_eog.size() && vocab.is_turn_eog[id]) {
        return calls_completed_ > 0;
      }
      return true;
    }
    return false;
  }

  bool accepts_turn_eog() const noexcept {
    if (phase_ == Phase::Ended) return false;
    if (phase_ == Phase::Dormant) return true;
    if (phase_ == Phase::AfterCallEnd) return calls_completed_ > 0;
    return false;
  }

  std::string cache_key() const {
    if (phase_ == Phase::Args && args_state_) {
      const auto inner = args_state_->word_cache_key();
      if (inner.empty()) return {};
      return "i-args:" + std::to_string(compiled_->hash) + ":" +
             std::to_string(selected_tool_) + ":" + inner;
    }
    if (phase_ == Phase::OuterOpen) return "i-open:" + std::to_string(compiled_->hash);
    if (phase_ == Phase::AfterCallEnd) return "i-after:" + std::to_string(compiled_->hash);
    return {};
  }

  bool may_accept_first_byte(unsigned char c) const noexcept {
    switch (phase_) {
      case Phase::Ended: return false;
      case Phase::Dormant:
      case Phase::ThinkingBody: return true;
      case Phase::AfterCallEnd: return c == '<';
      case Phase::RoleTag: return c == '<' || !buf_.empty();
      case Phase::AfterRole: {
        if (c == '<') return true;
        for (const auto& t : compiled_->tools) {
          if (!t.name.empty() && static_cast<unsigned char>(t.name[0]) == c) return true;
        }
        return false;
      }
      case Phase::HeaderName:
        return true;
      case Phase::InvokeTag:
        return c == '<' || !buf_.empty();
      case Phase::OuterOpen: return ws(c) || c == '{';
      case Phase::NameKey: return ws(c) || c == '"' || !buf_.empty();
      case Phase::NameColon: return ws(c) || c == ':';
      case Phase::NameValue: return ws(c) || c == '"' || !buf_.empty();
      case Phase::Comma: return ws(c) || c == ',';
      case Phase::ArgsKey: return ws(c) || c == '"' || !buf_.empty();
      case Phase::ArgsColon: return ws(c) || c == ':';
      case Phase::Args: return args_state_ ? args_state_->may_accept_first_byte(c) : false;
      case Phase::OuterClose: return ws(c) || c == '}';
      case Phase::EndMessage: return c == '<' || !buf_.empty();
    }
    return false;
  }

  bool can_advance(std::string_view piece, bool is_ctrl) const {
    if (piece.empty() || phase_ == Phase::Ended) return false;
    if (!may_accept_first_byte(static_cast<unsigned char>(piece[0]))) return false;
    InklingToolFsm probe(*this);
    return probe.consume(piece, is_ctrl);
  }

  bool advance_token(std::uint32_t id, const NativeToolGrammarVocab& vocab) {
    if (phase_ == Phase::Ended || id >= vocab.size()) return false;
    if (vocab.is_turn_eog[id]) {
      if (!accepts_turn_eog()) return false;
      phase_ = Phase::Ended;
      return true;
    }
    if (phase_ == Phase::Dormant) {
      if (compiled_->policy == ToolChoicePolicy::None) {
        if (id == vocab.inkling_invoke_json_id || id == vocab.inkling_invoke_text_id) {
          return false;
        }
        return true;
      }
      // Auto mode dormant: watch for <|content_invoke_tool_json|> to wake!
      if (id == vocab.inkling_invoke_json_id && !compiled_->tools.empty()) {
        // If header immediately before invoke named a specific offered tool, pin it.
        header_locked_tool_ = extract_header_tool_from_dormant();
        dormant_tail_.clear();
        phase_ = Phase::OuterOpen;
        buf_.clear();
        return true;
      }
      if (const auto& p = vocab.pieces[id]) {
        dormant_tail_.append(p->data(), p->size());
        if (dormant_tail_.size() > 128) {
          dormant_tail_.erase(0, dormant_tail_.size() - 128);
        }
      }
      return true;
    }
    if (phase_ == Phase::ThinkingBody) {
      if (id == vocab.inkling_end_message_id) {
        had_thinking_ = true;
        phase_ = Phase::RoleTag;
        buf_.clear();
      }
      return true;
    }
    const bool is_ctrl = vocab.is_control[id] != 0u;
    if (in_json_args() && is_ctrl) return false;
    const auto& piece = vocab.pieces[id];
    if (!piece) return false;
    InklingToolFsm next(*this);
    if (!next.consume(*piece, is_ctrl)) return false;
    *this = std::move(next);
    return true;
  }

 private:
  enum class Phase {
    Dormant,
    RoleTag,
    AfterRole,
    ThinkingBody,
    HeaderName,
    InvokeTag,
    OuterOpen,
    NameKey,
    NameColon,
    NameValue,
    Comma,
    ArgsKey,
    ArgsColon,
    Args,
    OuterClose,
    EndMessage,
    AfterCallEnd,
    Ended,
  };

  std::shared_ptr<const NativeCompiledToolSet> compiled_;
  Phase phase_{Phase::Dormant};
  bool had_thinking_{false};
  std::size_t calls_completed_{0};
  std::optional<std::size_t> header_locked_tool_;
  std::size_t selected_tool_{0};
  std::string buf_;
  std::string dormant_tail_;
  std::optional<NativeToolSchemaState> args_state_;

  static bool ws(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
  }
  static bool is_prefix(std::string_view full, std::string_view p) noexcept {
    return p.size() <= full.size() && full.compare(0, p.size(), p) == 0;
  }

  std::optional<std::size_t> extract_header_tool_from_dormant() const {
    static constexpr std::string_view kModel = "<|message_model|>";
    const auto pos = dormant_tail_.rfind(kModel);
    if (pos == std::string::npos) return std::nullopt;
    const std::string_view name = std::string_view(dormant_tail_).substr(pos + kModel.size());
    for (std::size_t i = 0; i < compiled_->tools.size(); ++i) {
      if (compiled_->tools[i].name == name) return i;
    }
    return std::nullopt;
  }

  bool consume(std::string_view piece, bool is_ctrl) {
    std::size_t i = 0;
    while (i < piece.size()) {
      if (phase_ == Phase::Args) {
        if (is_ctrl) return false;
        const std::size_t close_pos = piece.find('}', i);
        const std::size_t end =
            (close_pos == std::string_view::npos) ? piece.size() : (close_pos + 1);
        const std::string_view chunk = piece.substr(i, end - i);
        if (!args_state_->advance(chunk)) return false;
        i = end;
        if (args_state_->accepting()) {
          phase_ = Phase::OuterClose;
          buf_.clear();
        }
        continue;
      }
      if (!step_byte(static_cast<unsigned char>(piece[i]), is_ctrl)) return false;
      ++i;
    }
    return true;
  }

  bool step_byte(unsigned char uc, bool is_ctrl) {
    const char c = static_cast<char>(uc);
    if (phase_ != Phase::Dormant && phase_ != Phase::ThinkingBody &&
        c == '<' && !is_ctrl) {
      return false;
    }
    switch (phase_) {
      case Phase::Ended:
      case Phase::Dormant:
      case Phase::ThinkingBody:
        return false;

      case Phase::AfterCallEnd:
        // Allow parallel tool call starting with <|message_model|>
        phase_ = Phase::RoleTag;
        buf_.clear();
        return step_byte(uc, is_ctrl);

      case Phase::RoleTag:
        buf_.push_back(c);
        if (!is_prefix("<|message_model|>", buf_)) return false;
        if (buf_ == "<|message_model|>") {
          buf_.clear();
          header_locked_tool_.reset();
          phase_ = Phase::AfterRole;
        }
        return true;

      case Phase::AfterRole:
        buf_.push_back(c);
        if (!had_thinking_ && calls_completed_ == 0 &&
            is_prefix("<|content_thinking|>", buf_)) {
          if (buf_ == "<|content_thinking|>") {
            buf_.clear();
            phase_ = Phase::ThinkingBody;
          }
          return true;
        }
        if (is_prefix("<|content_invoke_tool_json|>", buf_)) {
          if (buf_ == "<|content_invoke_tool_json|>") {
            buf_.clear();
            phase_ = Phase::OuterOpen;
          }
          return true;
        }
        // Optional tool name header right after <|message_model|>
        for (const auto& t : compiled_->tools) {
          if (is_prefix(t.name, buf_)) {
            phase_ = Phase::HeaderName;
            return true;
          }
        }
        return false;

      case Phase::HeaderName:
        if (c == '<') {
          for (std::size_t i = 0; i < compiled_->tools.size(); ++i) {
            if (compiled_->tools[i].name == buf_) {
              header_locked_tool_ = i;
              buf_.clear();
              phase_ = Phase::InvokeTag;
              return step_byte(uc, is_ctrl);
            }
          }
          return false;
        }
        buf_.push_back(c);
        for (const auto& t : compiled_->tools) {
          if (is_prefix(t.name, buf_)) return true;
        }
        return false;

      case Phase::InvokeTag:
        buf_.push_back(c);
        if (!is_prefix("<|content_invoke_tool_json|>", buf_)) return false;
        if (buf_ == "<|content_invoke_tool_json|>") {
          buf_.clear();
          phase_ = Phase::OuterOpen;
        }
        return true;

      case Phase::OuterOpen:
        if (ws(uc)) return true;
        if (c != '{') return false;
        phase_ = Phase::NameKey;
        buf_.clear();
        return true;

      case Phase::NameKey:
        if (buf_.empty() && ws(uc)) return true;
        buf_.push_back(c);
        if (!is_prefix("\"name\"", buf_)) return false;
        if (buf_ == "\"name\"") {
          buf_.clear();
          phase_ = Phase::NameColon;
        }
        return true;

      case Phase::NameColon:
        if (ws(uc)) return true;
        if (c != ':') return false;
        phase_ = Phase::NameValue;
        buf_.clear();
        return true;

      case Phase::NameValue: {
        if (buf_.empty() && ws(uc)) return true;
        buf_.push_back(c);
        auto matches = [&](std::size_t idx) -> int {
          const std::string q = native_schema_quote(compiled_->tools[idx].name);
          if (q == buf_) return 2;
          if (is_prefix(q, buf_)) return 1;
          return 0;
        };
        if (header_locked_tool_) {
          const int m = matches(*header_locked_tool_);
          if (m == 0) return false;
          if (m == 2) {
            selected_tool_ = *header_locked_tool_;
            buf_.clear();
            phase_ = Phase::Comma;
          }
          return true;
        }
        bool any_prefix = false;
        for (std::size_t i = 0; i < compiled_->tools.size(); ++i) {
          const int m = matches(i);
          if (m == 2) {
            selected_tool_ = i;
            buf_.clear();
            phase_ = Phase::Comma;
            return true;
          }
          if (m == 1) any_prefix = true;
        }
        return any_prefix;
      }

      case Phase::Comma:
        if (ws(uc)) return true;
        if (c != ',') return false;
        phase_ = Phase::ArgsKey;
        buf_.clear();
        return true;

      case Phase::ArgsKey:
        if (buf_.empty() && ws(uc)) return true;
        buf_.push_back(c);
        if (!is_prefix("\"args\"", buf_)) return false;
        if (buf_ == "\"args\"") {
          buf_.clear();
          phase_ = Phase::ArgsColon;
        }
        return true;

      case Phase::ArgsColon:
        if (ws(uc)) return true;
        if (c != ':') return false;
        phase_ = Phase::Args;
        buf_.clear();
        args_state_.emplace(compiled_->tools[selected_tool_].schema);
        return true;

      case Phase::OuterClose:
        if (ws(uc)) return true;
        if (c != '}') return false;
        phase_ = Phase::EndMessage;
        buf_.clear();
        return true;

      case Phase::EndMessage:
        buf_.push_back(c);
        if (!is_prefix("<|end_message|>", buf_)) return false;
        if (buf_ == "<|end_message|>") {
          ++calls_completed_;
          buf_.clear();
          phase_ = (compiled_->policy == ToolChoicePolicy::Auto) ? Phase::Dormant : Phase::AfterCallEnd;
        }
        return true;

      case Phase::Args:
        return false;
    }
    return false;
  }
};

// ---------------------------------------------------------------------------
// Unified Owner: NativeToolGrammarOwner (implements NativeToolConstraint)
// ---------------------------------------------------------------------------
class NativeToolGrammarOwner : public NativeToolConstraint {
 public:
  NativeToolGrammarOwner(
      std::shared_ptr<const NativeToolGrammarVocab> vocab,
      std::shared_ptr<const NativeCompiledToolSet> compiled)
      : vocab_(std::move(vocab)), compiled_(std::move(compiled)) {
    if (!vocab_ || !compiled_) {
      throw std::invalid_argument("NativeToolGrammarOwner requires vocab and compiled tool set");
    }
    if (vocab_->family == ToolGrammarFamily::Harmony) {
      harmony_.emplace(compiled_);
    } else {
      inkling_.emplace(compiled_);
    }
  }

  std::size_t vocabulary_size() const override { return vocab_->size(); }

  bool is_released() const override { return released_; }
  const char* release_reason() const override { return release_reason_; }
  void release(const char* reason) override {
    if (released_) return;
    released_ = true;
    release_reason_ = (reason && *reason) ? reason : "unknown";
    std::fprintf(stderr,
                 "annul: [tool-grammar] safety-net release reason=%s\n",
                 release_reason_);
  }

  bool is_active() const override {
    if (released_) return false;
    return harmony_ ? harmony_->is_active() : inkling_->is_active();
  }

  bool is_fast_body_phase() const override {
    if (released_) return true;
    return harmony_ ? harmony_->is_fast_body_phase() : inkling_->is_fast_body_phase();
  }

  bool is_token_allowed(std::uint32_t id) const override {
    if (id >= vocab_->size()) return false;
    if (released_) return true;
    if (harmony_) {
      if (harmony_->ended()) return false;
      if (harmony_->is_fast_body_phase()) {
        return harmony_->is_token_allowed_fast(id, *vocab_);
      }
      if (harmony_->is_unbounded_json_string_body() &&
          (vocab_->plain_json_string_words[id / 32] & (1u << (id % 32))) != 0u) {
        return true;
      }
      if (vocab_->is_turn_eog[id]) return harmony_->accepts_turn_eog();
      const bool is_ctrl = vocab_->is_control[id] != 0u;
      if (harmony_->in_json_args() && is_ctrl) return false;
      const auto& p = vocab_->pieces[id];
      return p && harmony_->can_advance(*p, is_ctrl);
    }
    if (inkling_->ended()) return false;
    if (inkling_->is_fast_body_phase()) {
      return inkling_->is_token_allowed_fast(id, *vocab_);
    }
    if (inkling_->is_unbounded_json_string_body() &&
        (vocab_->plain_json_string_words[id / 32] & (1u << (id % 32))) != 0u) {
      return true;
    }
    if (vocab_->is_turn_eog[id]) return inkling_->accepts_turn_eog();
    const bool is_ctrl = vocab_->is_control[id] != 0u;
    if (inkling_->in_json_args() && is_ctrl) return false;
    const auto& p = vocab_->pieces[id];
    return p && inkling_->can_advance(*p, is_ctrl);
  }

  std::vector<std::uint32_t> allowed_words() const override {
    const std::size_t n = vocab_->size();
    const std::size_t n_words = (n + 31) / 32;
    std::vector<std::uint32_t> out(n_words, 0u);

    if (released_) {
      std::fill(out.begin(), out.end(), 0xFFFFFFFFu);
      const std::size_t rem = n % 32;
      if (rem != 0) out.back() = (1u << rem) - 1u;
      return out;
    }

    const bool ended = harmony_ ? harmony_->ended() : inkling_->ended();
    if (ended) return out;

    // Fast path for unconstrained bodies (only mask out specific forbidden control/EOG tokens).
    if ((harmony_ && harmony_->is_fast_body_phase()) ||
        (inkling_ && inkling_->is_fast_body_phase())) {
      std::fill(out.begin(), out.end(), 0xFFFFFFFFu);
      const std::size_t rem = n % 32;
      if (rem != 0) out.back() = (1u << rem) - 1u;
      for (std::uint32_t id = 0; id < n; ++id) {
        if (!is_token_allowed(id)) {
          out[id / 32] &= ~(1u << (id % 32));
        }
      }
      return out;
    }

    const std::string ckey = harmony_ ? harmony_->cache_key() : inkling_->cache_key();
    if (!ckey.empty()) {
      std::lock_guard<std::mutex> lock(compiled_->memo->mu);
      const auto it = compiled_->memo->masks.find(ckey);
      if (it != compiled_->memo->masks.end()) {
        ++compiled_->memo->hits;
        return it->second;
      }
    }

    const bool unbounded_str = harmony_ ? harmony_->is_unbounded_json_string_body()
                                        : inkling_->is_unbounded_json_string_body();
    const bool json_lex_none = harmony_ ? harmony_->is_json_lex_none()
                                        : inkling_->is_json_lex_none();

    if (unbounded_str) {
      // O(1) memcpy of ~95% plain UTF-8 JSON string tokens; only test the small
      // complement containing '"', '\\', control bytes, or partial UTF-8!
      out = vocab_->plain_json_string_words;
      for (const std::uint32_t id : vocab_->special_json_string_tokens) {
        const auto& p = vocab_->pieces[id];
        if (!p) continue;
        const bool ok = harmony_ ? harmony_->can_advance(*p, false)
                                 : inkling_->can_advance(*p, false);
        if (ok) out[id / 32] |= (1u << (id % 32));
      }
    } else if (json_lex_none) {
      // Between JSON tokens: test ~60 pure-whitespace tokens (bounded by remaining
      // consecutive whitespace budget) plus only tokens whose FIRST NON-WHITESPACE BYTE
      // is structurally legal (skips ~100K prose words!).
      const std::size_t ws_rem = harmony_ ? harmony_->json_ws_remaining()
                                          : inkling_->json_ws_remaining();
      if (ws_rem > 0) {
        for (const std::uint32_t id : vocab_->pure_ws_tokens) {
          const auto& p = vocab_->pieces[id];
          if (p && p->size() <= ws_rem) {
            out[id / 32] |= (1u << (id % 32));
          }
        }
      }
      for (unsigned b = 0; b < 256u; ++b) {
        const bool may = harmony_
                             ? harmony_->may_accept_json_non_ws_byte(static_cast<unsigned char>(b))
                             : inkling_->may_accept_json_non_ws_byte(static_cast<unsigned char>(b));
        if (!may) continue;
        for (const std::uint32_t id : vocab_->tokens_by_first_non_ws_byte[b]) {
          const auto& p = vocab_->pieces[id];
          if (!p) continue;
          const bool ok = harmony_ ? harmony_->can_advance(*p, false)
                                   : inkling_->can_advance(*p, false);
          if (ok) out[id / 32] |= (1u << (id % 32));
        }
      }
    } else {
      const bool accept_eog = harmony_ ? harmony_->accepts_turn_eog() : inkling_->accepts_turn_eog();
      if (accept_eog) {
        for (std::uint32_t id = 0; id < n; ++id) {
          if (vocab_->is_turn_eog[id]) out[id / 32] |= (1u << (id % 32));
        }
      }

      const bool in_json = harmony_ ? harmony_->in_json_args() : inkling_->in_json_args();
      for (unsigned b = 0; b < 256u; ++b) {
        const bool may = harmony_
                             ? harmony_->may_accept_first_byte(static_cast<unsigned char>(b))
                             : inkling_->may_accept_first_byte(static_cast<unsigned char>(b));
        if (!may) continue;
        for (const std::uint32_t id : vocab_->tokens_by_first_byte[b]) {
          const bool is_ctrl = vocab_->is_control[id] != 0u;
          if (in_json && is_ctrl) continue;
          const auto& p = vocab_->pieces[id];
          if (!p) continue;
          const bool ok = harmony_ ? harmony_->can_advance(*p, is_ctrl)
                                   : inkling_->can_advance(*p, is_ctrl);
          if (ok) out[id / 32] |= (1u << (id % 32));
        }
      }
    }

    if (!ckey.empty()) {
      std::lock_guard<std::mutex> lock(compiled_->memo->mu);
      ++compiled_->memo->builds;
      if (compiled_->memo->masks.size() < 1024) {
        compiled_->memo->masks.emplace(ckey, out);
      }
    }
    return out;
  }

  bool accept_token(std::uint32_t id) override {
    if (released_) return true;
    const bool ok = harmony_ ? harmony_->advance_token(id, *vocab_)
                             : inkling_->advance_token(id, *vocab_);
    if (!ok) {
      release("accept_mismatch");
      return true;
    }
    return true;
  }

  std::unique_ptr<NativeToolConstraint> clone_probe() const override {
    auto copy = std::make_unique<NativeToolGrammarOwner>(vocab_, compiled_);
    copy->harmony_ = harmony_;
    copy->inkling_ = inkling_;
    copy->released_ = released_;
    copy->release_reason_ = release_reason_;
    return copy;
  }

  std::uint64_t mask_fire_count() const override {
    return mask_fires_.load(std::memory_order_relaxed);
  }
  void record_mask_fire() const override {
    mask_fires_.fetch_add(1, std::memory_order_relaxed);
  }
  std::string diagnostic_state() const override {
    return harmony_ ? harmony_->diagnostic_state() : inkling_->diagnostic_state();
  }

  // Filter a speculative draft prefix against a probe copy so illegal draft
  // tokens are never sent to GPU batch verification.
  std::size_t filter_draft_prefix(const std::vector<std::int32_t>& draft) const {
    if (draft.empty()) return 0;
    if (released_) return draft.size();
    auto probe = clone_probe();
    std::size_t keep = 0;
    for (const std::int32_t tok : draft) {
      if (tok < 0 || static_cast<std::size_t>(tok) >= vocab_->size()) break;
      const auto id = static_cast<std::uint32_t>(tok);
      if (probe->is_active() && !probe->is_token_allowed(id)) break;
      if (!probe->accept_token(id) || probe->is_released()) break;
      ++keep;
    }
    return keep;
  }

 private:
  std::shared_ptr<const NativeToolGrammarVocab> vocab_;
  std::shared_ptr<const NativeCompiledToolSet> compiled_;
  std::optional<HarmonyToolFsm> harmony_;
  std::optional<InklingToolFsm> inkling_;
  bool released_{false};
  const char* release_reason_{""};
  mutable std::atomic<std::uint64_t> mask_fires_{0};
};

}  // namespace kps::keel
