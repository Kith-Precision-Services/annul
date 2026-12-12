// SPDX-License-Identifier: Apache-2.0
// KPS Keel — Native Inkling 2 Tool-Call Constraint FSM (Required + Lazy Auto).
// Built directly on NativeToolSchemaState + NativeConstraintVocabulary with
// MaskMemo + speculative MaskPlan. Zero GBNF / llama_grammar dependencies.
#pragma once

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#endif
#include "kps/keel/native_constraint_owner.hpp"
#include "kps/keel/native_tool_constraint.hpp"
#include "kps/keel/native_tool_schema.hpp"
#include "kps/keel/native_tool_schema_state.hpp"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#include "kps/keel/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kps::keel {

// Inkling 2 protocol control token literals.
inline constexpr std::string_view kInklingMessageModel = "<|message_model|>";
inline constexpr std::string_view kInklingContentThinking = "<|content_thinking|>";
inline constexpr std::string_view kInklingContentText = "<|content_text|>";
inline constexpr std::string_view kInklingInvokeToolJson = "<|content_invoke_tool_json|>";
inline constexpr std::string_view kInklingEndMessage = "<|end_message|>";
inline constexpr std::string_view kInklingEndSampling = "<|content_model_end_sampling|>";
inline constexpr std::string_view kInklingEndOfText = "<|endoftext|>";

enum class InklingToolMode {
  Required,  // Eager constraint active from token 0
  Auto,      // Dormant until <|content_invoke_tool_json|> is observed
};

struct NativeInklingToolSpec {
  std::string name;
  std::shared_ptr<const NativeToolSchema> schema;
  std::string schema_json;
};

struct NativeInklingVocabulary {
  NativeConstraintVocabulary base;
  std::unordered_set<std::uint32_t> eog_ids;
  // Flat O(1) lookup table mirroring eog_ids (1 if EOG, 0 otherwise).
  std::vector<std::uint8_t> is_eog;
  // 1 if token id is a protocol/control token (TokenType::Control), 0 otherwise.
  // Control tokens are strictly forbidden inside JSON tool payload phases
  // (e.g. Phase::Args string values) even though their ASCII spelling would
  // otherwise be valid JSON string characters.
  std::vector<std::uint8_t> is_control;
  // First-byte inverted index of non-empty non-EOG pieces for O(|matching|)
  // grammar bitmask builds instead of O(vocab_size) scans.
  std::array<std::vector<std::uint32_t>, 256> tokens_by_first_byte;
  bool first_byte_index_ready{false};
  std::uint32_t invoke_tool_json_id{UINT32_MAX};
  std::uint32_t end_message_id{UINT32_MAX};
  std::uint32_t message_model_id{UINT32_MAX};
  std::uint32_t content_thinking_id{UINT32_MAX};
  std::uint32_t content_text_id{UINT32_MAX};
};

// Build a NativeInklingVocabulary directly from a loaded Keel TokenizerTable.
// Normal tokens decode to their exact raw byte pieces; Inkling protocol control
// tokens retain their literal markers; EOG and foreign/unused control tokens
// become nullopt in base.pieces so constrained decoding never emits them as text.
inline NativeInklingVocabulary build_inkling_constraint_vocabulary(
    const TokenizerTable& tok) {
  if (!tok.loaded || tok.tokens.empty() || tok.tokens.size() > UINT32_MAX) {
    throw std::invalid_argument("cannot build Inkling constraint vocabulary from unloaded tokenizer");
  }
  NativeInklingVocabulary out;
  out.base.pieces.resize(tok.tokens.size());
  out.is_eog.assign(tok.tokens.size(), 0u);
  out.is_control.assign(tok.tokens.size(), 0u);
  out.base.eos = tok.eos_known ? static_cast<std::uint32_t>(tok.eos_id) : UINT32_MAX;

  auto is_allowed_protocol_control = [](std::string_view p) {
    return p == kInklingMessageModel || p == kInklingContentThinking ||
           p == kInklingContentText || p == kInklingInvokeToolJson ||
           p == kInklingEndMessage || p == "<|content_invoke_tool_text|>" ||
           p == "<|content_tool_error|>" || p == "<|content_xml|>";
  };

  for (std::uint32_t id = 0; id < tok.tokens.size(); ++id) {
    const std::string& raw = tok.tokens[id];
    if (is_eog(tok, id)) {
      out.eog_ids.insert(id);
      out.is_eog[id] = 1u;
      if (out.base.eos == UINT32_MAX) out.base.eos = id;
      out.base.pieces[id] = std::nullopt;
      continue;
    }
    if (raw == kInklingInvokeToolJson) out.invoke_tool_json_id = id;
    if (raw == kInklingEndMessage) out.end_message_id = id;
    if (raw == kInklingMessageModel) out.message_model_id = id;
    if (raw == kInklingContentThinking) out.content_thinking_id = id;
    if (raw == kInklingContentText) out.content_text_id = id;

    if (is_control_token(tok, id)) {
      out.is_control[id] = 1u;
      if (is_allowed_protocol_control(raw)) {
        out.base.pieces[id] = raw;
      } else {
        out.base.pieces[id] = std::nullopt;
      }
      continue;
    }
    const TokenType tt =
        (id < tok.token_types.size()) ? static_cast<TokenType>(tok.token_types[id])
                                      : TokenType::Normal;
    if (tt == TokenType::Unused) {
      out.base.pieces[id] = std::nullopt;
      continue;
    }
    out.base.pieces[id] = token_to_piece(tok, id, /*special=*/false);
  }
  if (out.base.eos == UINT32_MAX || out.base.eos >= out.base.pieces.size()) {
    throw std::invalid_argument("Inkling constraint vocabulary requires at least one EOG token");
  }
  out.is_eog[out.base.eos] = 1u;
  out.eog_ids.insert(out.base.eos);
  for (std::uint32_t id = 0; id < out.base.pieces.size(); ++id) {
    if (out.is_eog[id]) continue;
    const auto& piece = out.base.pieces[id];
    if (piece && !piece->empty()) {
      out.tokens_by_first_byte[static_cast<unsigned char>((*piece)[0])].push_back(id);
    }
  }
  out.first_byte_index_ready = true;
  return out;
}

// Single-tool Inkling 2 wire FSM built directly over NativeToolSchemaState.
//
// Wire grammar:
//   Required mode:
//     ( <|message_model|> <|content_thinking|> <utf8-text> <|end_message|> )*
//     <|message_model|> [ <tool_name> ] <|content_invoke_tool_json|>
//     { "name" : "<tool_name>" , "args" : <NativeToolSchemaState> }
//     <|end_message|>
//
//   Auto mode (entered immediately after <|content_invoke_tool_json|>):
//     { "name" : "<tool_name>" , "args" : <NativeToolSchemaState> }
//     <|end_message|>
class NativeInklingToolState {
 public:
  NativeInklingToolState(NativeInklingToolSpec spec, InklingToolMode mode,
                         bool allow_thinking = true)
      : mode_(mode), allow_thinking_(allow_thinking) {
    if (!native_tool_identifier(spec.name)) {
      throw std::invalid_argument("invalid Inkling tool identifier: " + spec.name);
    }
    if (!spec.schema) {
      if (!spec.schema_json.empty()) {
        spec.schema = native_compile_tool_schema(spec.schema_json);
      } else {
        auto obj = std::make_shared<NativeToolSchema>();
        obj->types = NativeToolSchema::Object;
        spec.schema = std::move(obj);
      }
    }
    // Validate that the root schema is a valid Object schema up front.
    (void)NativeToolSchemaState(spec.schema);
    spec_ = std::make_shared<const NativeInklingToolSpec>(std::move(spec));
    quoted_name_ = native_schema_quote(spec_->name);

    if (mode_ == InklingToolMode::Auto) {
      phase_ = Phase::OuterOpenBrace;
    } else {
      phase_ = Phase::RoleTag;
      literal_ = std::string(kInklingMessageModel);
      offset_ = 0;
    }
  }

  bool accepting() const { return phase_ == Phase::Complete; }
  bool in_json_payload() const {
    return phase_ == Phase::OuterOpenBrace || phase_ == Phase::AfterOpenBrace ||
           phase_ == Phase::NameKey || phase_ == Phase::AfterNameKey ||
           phase_ == Phase::AfterNameColon || phase_ == Phase::NameValue ||
           phase_ == Phase::AfterNameValue || phase_ == Phase::AfterComma ||
           phase_ == Phase::ArgsKey || phase_ == Phase::AfterArgsKey ||
           phase_ == Phase::AfterArgsColon || phase_ == Phase::Args ||
           phase_ == Phase::OuterCloseBrace;
  }
  const std::string& name() const { return spec_->name; }
  const std::string& arguments() const { return arguments_; }
  const std::string& thinking() const { return thinking_; }

  bool stable_thinking_mask() const {
    return phase_ == Phase::ThinkingBody && pending_.empty() && utf_left_ == 0;
  }

  // Forward NativeToolSchemaState's unbounded-string word_cache_key so MaskMemo
  // hits across all string-value tokens inside tool arguments.
  std::string word_cache_key() const {
    if (phase_ != Phase::Args || !args_state_) return {};
    const auto inner = args_state_->word_cache_key();
    if (inner.empty()) return {};
    return "inkling-typed-v1:" +
           std::to_string(reinterpret_cast<std::uintptr_t>(spec_.get())) + ":" +
           inner;
  }

  // Fast O(1) first-byte prefilter to skip impossible tokens without probing.
  bool may_accept_first_byte(unsigned char c) const {
    switch (phase_) {
      case Phase::Complete:
        return false;
      case Phase::RoleTag:
      case Phase::InvokeTag:
      case Phase::NameKey:
      case Phase::NameValue:
      case Phase::ArgsKey:
      case Phase::EndMessage:
        return offset_ < literal_.size() &&
               c == static_cast<unsigned char>(literal_[offset_]);
      case Phase::AfterRole:
        return c == '<' || (!spec_->name.empty() &&
                            c == static_cast<unsigned char>(spec_->name[0]));
      case Phase::HeaderName:
        if (offset_ < spec_->name.size()) {
          return c == static_cast<unsigned char>(spec_->name[offset_]);
        }
        return c == '<';
      case Phase::ThinkingTag: {
        const std::size_t n = pending_.size();
        const bool ok_think =
            allow_thinking_ && n < kInklingContentThinking.size() &&
            c == static_cast<unsigned char>(kInklingContentThinking[n]);
        const bool ok_invoke =
            n < kInklingInvokeToolJson.size() &&
            c == static_cast<unsigned char>(kInklingInvokeToolJson[n]);
        return ok_think || ok_invoke;
      }
      case Phase::ThinkingBody:
        if (utf_left_ > 0) return c >= utf_min_ && c <= utf_max_;
        return true;
      case Phase::OuterOpenBrace:
        return ws(c) || c == '{';
      case Phase::AfterOpenBrace:
        return ws(c) || c == '"';
      case Phase::AfterNameKey:
      case Phase::AfterArgsKey:
        return ws(c) || c == ':';
      case Phase::AfterNameColon:
        return ws(c) || c == '"';
      case Phase::AfterNameValue:
        return ws(c) || c == ',';
      case Phase::AfterComma:
        return ws(c) || c == '"';
      case Phase::AfterArgsColon:
        return ws(c) || c == '{';
      case Phase::Args:
        return true;
      case Phase::OuterCloseBrace:
        return ws(c) || c == '}';
    }
    return false;
  }

  bool can_advance(std::string_view piece) const {
    if (piece.empty()) return false;
    if (!may_accept_first_byte(static_cast<unsigned char>(piece.front()))) {
      return false;
    }
    NativeInklingToolState probe(*this, GrammarProbe{});
    return probe.consume(piece, /*record=*/false);
  }

  bool advance(std::string_view piece) {
    if (piece.empty()) return false;
    if (!may_accept_first_byte(static_cast<unsigned char>(piece.front()))) {
      return false;
    }
    auto next = *this;
    if (!next.consume(piece, /*record=*/true)) return false;
    *this = std::move(next);
    return true;
  }

 private:
  enum class Phase {
    RoleTag,
    AfterRole,
    ThinkingTag,
    ThinkingBody,
    HeaderName,
    InvokeTag,
    OuterOpenBrace,
    AfterOpenBrace,
    NameKey,
    AfterNameKey,
    AfterNameColon,
    NameValue,
    AfterNameValue,
    AfterComma,
    ArgsKey,
    AfterArgsKey,
    AfterArgsColon,
    Args,
    OuterCloseBrace,
    EndMessage,
    Complete,
  };

  struct GrammarProbe {};

  NativeInklingToolState(const NativeInklingToolState& s, GrammarProbe)
      : spec_(s.spec_),
        mode_(s.mode_),
        allow_thinking_(s.allow_thinking_),
        quoted_name_(s.quoted_name_),
        phase_(s.phase_),
        literal_(s.literal_),
        pending_(s.pending_),
        offset_(s.offset_),
        utf_left_(s.utf_left_),
        utf_min_(s.utf_min_),
        utf_max_(s.utf_max_),
        args_state_(s.args_state_) {}

  static bool ws(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
  }

  void expect_literal(Phase p, std::string_view lit) {
    phase_ = p;
    literal_.assign(lit.data(), lit.size());
    offset_ = 0;
  }

  bool consume_utf8_byte(unsigned char c, bool record) {
    if (utf_left_ > 0) {
      if (c < utf_min_ || c > utf_max_) return false;
      --utf_left_;
      utf_min_ = 0x80;
      utf_max_ = 0xbf;
      if (record) thinking_.push_back(static_cast<char>(c));
      return true;
    }
    if (c < 0x80) {
      if (record) thinking_.push_back(static_cast<char>(c));
      return true;
    }
    if (c >= 0xc2 && c <= 0xdf) {
      utf_left_ = 1;
      utf_min_ = 0x80;
      utf_max_ = 0xbf;
    } else if (c >= 0xe0 && c <= 0xef) {
      utf_left_ = 2;
      utf_min_ = (c == 0xe0) ? 0xa0 : 0x80;
      utf_max_ = (c == 0xed) ? 0x9f : 0xbf;
    } else if (c >= 0xf0 && c <= 0xf4) {
      utf_left_ = 3;
      utf_min_ = (c == 0xf0) ? 0x90 : 0x80;
      utf_max_ = (c == 0xf4) ? 0x8f : 0xbf;
    } else {
      return false;
    }
    if (record) thinking_.push_back(static_cast<char>(c));
    return true;
  }

  bool consume(std::string_view piece, bool record) {
    std::size_t i = 0;
    while (i < piece.size()) {
      if (phase_ == Phase::Args) {
        // Chunk up to and including the next '}' so tokens like "}}" transition
        // cleanly from Args to OuterCloseBrace without over-feeding args_state_.
        const std::size_t close_pos = piece.find('}', i);
        const std::size_t chunk_end =
            (close_pos == std::string_view::npos) ? piece.size() : (close_pos + 1);
        const std::string_view chunk = piece.substr(i, chunk_end - i);
        if (!args_state_->advance(chunk)) return false;
        if (record) arguments_.append(chunk.data(), chunk.size());
        i = chunk_end;
        if (args_state_->accepting()) {
          phase_ = Phase::OuterCloseBrace;
        }
        continue;
      }
      if (!step_byte(static_cast<unsigned char>(piece[i]), record)) return false;
      ++i;
    }
    return true;
  }

  bool step_byte(unsigned char c, bool record) {
    switch (phase_) {
      case Phase::Complete:
        return false;

      case Phase::RoleTag:
        if (offset_ >= literal_.size() ||
            c != static_cast<unsigned char>(literal_[offset_])) {
          return false;
        }
        if (++offset_ == literal_.size()) {
          phase_ = Phase::AfterRole;
          offset_ = 0;
        }
        return true;

      case Phase::AfterRole:
        if (c == '<') {
          // Could be <|content_thinking|> (if allowed) or <|content_invoke_tool_json|>.
          pending_.assign(1, '<');
          phase_ = Phase::ThinkingTag;
          literal_.clear();
          offset_ = 1;
          return true;
        }
        if (!spec_->name.empty() &&
            c == static_cast<unsigned char>(spec_->name[0])) {
          phase_ = Phase::HeaderName;
          offset_ = 1;
          if (offset_ == spec_->name.size()) {
            expect_literal(Phase::InvokeTag, kInklingInvokeToolJson);
          }
          return true;
        }
        return false;

      case Phase::ThinkingTag: {
        // Disambiguate <|content_thinking|> vs <|content_invoke_tool_json|>
        // starting right after <|message_model|>.
        pending_.push_back(static_cast<char>(c));
        const bool match_think =
            allow_thinking_ &&
            kInklingContentThinking.compare(0, pending_.size(), pending_) == 0;
        const bool match_invoke =
            kInklingInvokeToolJson.compare(0, pending_.size(), pending_) == 0;
        if (!match_think && !match_invoke) return false;
        if (match_think && pending_.size() == kInklingContentThinking.size()) {
          pending_.clear();
          utf_left_ = 0;
          phase_ = Phase::ThinkingBody;
          return true;
        }
        if (match_invoke && pending_.size() == kInklingInvokeToolJson.size()) {
          pending_.clear();
          phase_ = Phase::OuterOpenBrace;
          return true;
        }
        return true;
      }

      case Phase::ThinkingBody:
        if (utf_left_ > 0) {
          return consume_utf8_byte(c, record);
        }
        if (pending_.empty() && c != '<') {
          return consume_utf8_byte(c, record);
        }
        pending_.push_back(static_cast<char>(c));
        if (kInklingEndMessage.compare(0, pending_.size(), pending_) == 0) {
          if (pending_.size() == kInklingEndMessage.size()) {
            pending_.clear();
            expect_literal(Phase::RoleTag, kInklingMessageModel);
          }
          return true;
        }
        // Reject foreign Inkling control tokens like <|content_text|> inside thinking.
        if (pending_.size() >= 2 && pending_[0] == '<' && pending_[1] == '|') {
          return false;
        }
        {
          const std::string flush = std::move(pending_);
          pending_.clear();
          for (unsigned char b : flush) {
            if (!consume_utf8_byte(b, record)) return false;
          }
        }
        return true;

      case Phase::HeaderName:
        if (offset_ < spec_->name.size()) {
          if (c != static_cast<unsigned char>(spec_->name[offset_])) return false;
          if (++offset_ == spec_->name.size()) {
            expect_literal(Phase::InvokeTag, kInklingInvokeToolJson);
          }
          return true;
        }
        return false;

      case Phase::InvokeTag:
        if (offset_ >= literal_.size() ||
            c != static_cast<unsigned char>(literal_[offset_])) {
          return false;
        }
        if (++offset_ == literal_.size()) {
          phase_ = Phase::OuterOpenBrace;
        }
        return true;

      case Phase::OuterOpenBrace:
        if (ws(c)) return true;
        if (c != '{') return false;
        phase_ = Phase::AfterOpenBrace;
        return true;

      case Phase::AfterOpenBrace:
        if (ws(c)) return true;
        if (c != '"') return false;
        expect_literal(Phase::NameKey, "name\"");
        return true;

      case Phase::NameKey:
        if (offset_ >= literal_.size() ||
            c != static_cast<unsigned char>(literal_[offset_])) {
          return false;
        }
        if (++offset_ == literal_.size()) {
          phase_ = Phase::AfterNameKey;
        }
        return true;

      case Phase::AfterNameKey:
        if (ws(c)) return true;
        if (c != ':') return false;
        phase_ = Phase::AfterNameColon;
        return true;

      case Phase::AfterNameColon:
        if (ws(c)) return true;
        if (c != '"') return false;
        // quoted_name_ starts with '"'; match the remainder starting at index 1.
        phase_ = Phase::NameValue;
        literal_ = quoted_name_;
        offset_ = 1;
        return true;

      case Phase::NameValue:
        if (offset_ >= literal_.size() ||
            c != static_cast<unsigned char>(literal_[offset_])) {
          return false;
        }
        if (++offset_ == literal_.size()) {
          phase_ = Phase::AfterNameValue;
        }
        return true;

      case Phase::AfterNameValue:
        if (ws(c)) return true;
        if (c != ',') return false;
        phase_ = Phase::AfterComma;
        return true;

      case Phase::AfterComma:
        if (ws(c)) return true;
        if (c != '"') return false;
        expect_literal(Phase::ArgsKey, "args\"");
        return true;

      case Phase::ArgsKey:
        if (offset_ >= literal_.size() ||
            c != static_cast<unsigned char>(literal_[offset_])) {
          return false;
        }
        if (++offset_ == literal_.size()) {
          phase_ = Phase::AfterArgsKey;
        }
        return true;

      case Phase::AfterArgsKey:
        if (ws(c)) return true;
        if (c != ':') return false;
        phase_ = Phase::AfterArgsColon;
        return true;

      case Phase::AfterArgsColon:
        if (ws(c)) return true;
        if (c != '{') return false;
        args_state_.emplace(spec_->schema);
        if (!args_state_->advance("{")) return false;
        if (record) arguments_.push_back('{');
        phase_ = Phase::Args;
        return true;

      case Phase::Args:
        // Handled in consume().
        return false;

      case Phase::OuterCloseBrace:
        if (ws(c)) return true;
        if (c != '}') return false;
        expect_literal(Phase::EndMessage, kInklingEndMessage);
        return true;

      case Phase::EndMessage:
        if (offset_ >= literal_.size() ||
            c != static_cast<unsigned char>(literal_[offset_])) {
          return false;
        }
        if (++offset_ == literal_.size()) {
          phase_ = Phase::Complete;
        }
        return true;
    }
    return false;
  }

  std::shared_ptr<const NativeInklingToolSpec> spec_;
  InklingToolMode mode_{InklingToolMode::Required};
  bool allow_thinking_{true};
  std::string quoted_name_;
  Phase phase_{Phase::RoleTag};
  std::string literal_, pending_, thinking_, arguments_;
  std::size_t offset_{0};
  unsigned utf_left_{0}, utf_min_{0x80}, utf_max_{0xbf};
  std::optional<NativeToolSchemaState> args_state_;
};

// Multi-tool Inkling 2 choice FSM supporting both eager Required and lazy Auto.
//
// In Auto mode:
//   - Starts dormant (is_active() == false): every token is allowed with zero
//     grammar overhead.
//   - Watches the stream for <|content_invoke_tool_json|>. If a valid offered
//     tool name appeared immediately after <|message_model|>, locks onto that
//     tool; otherwise activates the union of all offered tools.
//   - Once triggered, constrains {"name":"<fn>","args":{...}}<|end_message|>.
//
// In Required mode:
//   - Active from token 0: constrains the union of all offered tools.
class NativeInklingToolChoiceState {
 public:
  NativeInklingToolChoiceState(std::vector<NativeInklingToolSpec> tools,
                               InklingToolMode mode,
                               bool allow_thinking = true)
      : mode_(mode), allow_thinking_(allow_thinking) {
    if (tools.empty() || tools.size() > 128) {
      throw std::invalid_argument("Inkling tool choice requires 1..128 tools");
    }
    std::set<std::string> names;
    for (auto& tool : tools) {
      if (!names.insert(tool.name).second) {
        throw std::invalid_argument("duplicate Inkling tool name: " + tool.name);
      }
      // Validate each spec immediately via NativeInklingToolState constructor.
      NativeInklingToolState state(tool, mode_, allow_thinking_);
      if (mode_ == InklingToolMode::Required) {
        active_branches_.push_back(std::move(state));
      }
      specs_.push_back(std::move(tool));
    }
    active_ = (mode_ == InklingToolMode::Required);
  }

  InklingToolMode mode() const { return mode_; }
  bool is_active() const { return active_; }

  // In Auto mode while dormant, the model may stop at EOG anytime (pure text turn).
  // Once active (or in Required mode), accepting() holds only after a complete
  // schema-valid tool call ending with <|end_message|>.
  bool accepting() const {
    if (!active_) return true;
    return active_branches_.size() == 1 && active_branches_.front().accepting();
  }

  // True when every active branch is inside the JSON tool payload
  // ({"name":...,"args":{...}}), where protocol control tokens are forbidden.
  bool in_json_payload() const {
    if (!active_ || active_branches_.empty()) return false;
    for (const auto& b : active_branches_) {
      if (!b.in_json_payload()) return false;
    }
    return true;
  }

  bool stable_thinking_mask() const {
    if (!active_ || active_branches_.empty()) return false;
    for (const auto& b : active_branches_) {
      if (!b.stable_thinking_mask()) return false;
    }
    return true;
  }

  std::string word_cache_key() const {
    if (!active_ || active_branches_.size() != 1) return {};
    return active_branches_.front().word_cache_key();
  }

  std::string selected_name() const {
    if (!active_ || active_branches_.size() != 1) return {};
    return active_branches_.front().name();
  }

  std::string arguments() const {
    if (!active_ || active_branches_.size() != 1) return {};
    return active_branches_.front().arguments();
  }

  std::string thinking() const {
    if (!active_ || active_branches_.empty()) return {};
    return active_branches_.front().thinking();
  }

  bool may_accept_first_byte(unsigned char c) const {
    if (!active_) return true;
    for (const auto& b : active_branches_) {
      if (b.may_accept_first_byte(c)) return true;
    }
    return false;
  }

  bool can_advance(std::string_view piece) const {
    if (piece.empty()) return false;
    if (!active_) return true;
    for (const auto& b : active_branches_) {
      if (b.can_advance(piece)) return true;
    }
    return false;
  }

  bool advance(std::string_view piece) {
    if (piece.empty()) return false;
    if (!active_) {
      return advance_dormant(piece);
    }
    std::vector<NativeInklingToolState> next;
    next.reserve(active_branches_.size());
    for (const auto& b : active_branches_) {
      auto copy = b;
      if (copy.advance(piece)) next.push_back(std::move(copy));
    }
    if (next.empty()) return false;
    active_branches_ = std::move(next);
    return true;
  }

 private:
  void activate_from_header(const std::string& header_name) {
    active_branches_.clear();
    if (!header_name.empty()) {
      for (const auto& spec : specs_) {
        if (spec.name == header_name) {
          active_branches_.emplace_back(spec, InklingToolMode::Auto,
                                        allow_thinking_);
          active_ = true;
          return;
        }
      }
    }
    active_branches_.reserve(specs_.size());
    for (const auto& spec : specs_) {
      active_branches_.emplace_back(spec, InklingToolMode::Auto, allow_thinking_);
    }
    active_ = true;
  }

  bool advance_dormant(std::string_view piece) {
    // Buffer enough tail to detect <|content_invoke_tool_json|> even across
    // arbitrary token splits and to extract any preceding <|message_model|><name>.
    dormant_tail_.append(piece.data(), piece.size());

    const std::size_t trig = dormant_tail_.find(kInklingInvokeToolJson);
    if (trig != std::string::npos) {
      std::string header_candidate;
      const std::size_t role_pos =
          dormant_tail_.rfind(kInklingMessageModel, trig);
      if (role_pos != std::string::npos) {
        const std::size_t name_start = role_pos + kInklingMessageModel.size();
        if (name_start <= trig && trig - name_start <= 64) {
          const std::string span =
              dormant_tail_.substr(name_start, trig - name_start);
          if (span.find("<|") == std::string::npos &&
              span.find("|>") == std::string::npos) {
            header_candidate = span;
          }
        }
      }
      const std::size_t after_trig = trig + kInklingInvokeToolJson.size();
      const std::string trailing = dormant_tail_.substr(after_trig);
      dormant_tail_.clear();

      activate_from_header(header_candidate);
      if (!trailing.empty()) {
        return advance(trailing);
      }
      return true;
    }

    // Keep enough tail for <|message_model|> (17) + max name (64) + trigger (28).
    constexpr std::size_t kKeep = 128;
    if (dormant_tail_.size() > kKeep) {
      dormant_tail_.erase(0, dormant_tail_.size() - kKeep);
    }
    return true;
  }

  InklingToolMode mode_{InklingToolMode::Required};
  bool allow_thinking_{true};
  bool active_{false};
  std::vector<NativeInklingToolSpec> specs_;
  std::vector<NativeInklingToolState> active_branches_;
  std::string dormant_tail_;
};

// Request-owned Inkling tool constraint owner with MaskMemo + speculative MaskPlan.
// Directly parallels NativeJsonConstraintOwner while supporting both eager Required
// and lazy Auto modes over Vellum's 200,058-token Inkling vocabulary.
class NativeInklingConstraintOwner : public NativeToolConstraint {
  struct MaskMemo {
    mutable std::mutex mutex;
    std::optional<std::vector<std::uint32_t>> all_allowed;
    std::optional<std::vector<std::uint32_t>> thinking;
    std::map<std::string, std::vector<std::uint32_t>> body;
    std::uint64_t builds{0};
    std::uint64_t hits{0};
  };

 public:
  using Binding = NativeJsonConstraintOwner::Binding;

  struct MaskMemoStats {
    std::uint64_t builds{0};
    std::uint64_t hits{0};
    std::size_t body_entries{0};
    bool thinking_cached{false};
  };

  class Trial {
    friend class NativeInklingConstraintOwner;
    std::uint64_t owner_{0};
    std::uint64_t revision_{0};
    std::optional<NativeInklingToolChoiceState> state_;
    bool ended_{false};

   public:
    Trial() = default;
  };

  class MaskPlan {
    friend class NativeInklingConstraintOwner;
    std::uint64_t owner_{0};
    std::uint64_t revision_{0};
    std::vector<std::uint32_t> draft_;
    std::vector<std::uint32_t> words_;
    unsigned vocabulary_{0};

   public:
    const std::vector<std::uint32_t>& draft() const { return draft_; }
    const std::vector<std::uint32_t>& words() const { return words_; }
    unsigned vocabulary_size() const { return vocabulary_; }
    std::size_t rows() const { return draft_.size() + 1; }
  };

  NativeInklingConstraintOwner(
      Binding binding,
      std::shared_ptr<const NativeInklingVocabulary> vocabulary,
      std::vector<NativeInklingToolSpec> tools, InklingToolMode mode,
      bool allow_thinking = true)
      : binding_(std::move(binding)),
        vocabulary_(std::move(vocabulary)),
        owner_(next_owner()),
        state_(std::move(tools), mode, allow_thinking) {
    if (!vocabulary_ || binding_.model.empty() || !binding_.request ||
        !binding_.lease || vocabulary_->base.pieces.empty() ||
        vocabulary_->base.pieces.size() > UINT32_MAX ||
        vocabulary_->base.eos >= vocabulary_->base.pieces.size()) {
      throw std::invalid_argument("Inkling constraint owner/vocabulary identity invalid");
    }
  }

  NativeInklingConstraintOwner(const NativeInklingConstraintOwner&) = delete;
  NativeInklingConstraintOwner& operator=(const NativeInklingConstraintOwner&) = delete;

  std::size_t vocabulary_size() const override {
    return vocabulary_->base.pieces.size();
  }
  std::uint64_t revision() const { return revision_; }
  const Binding& binding() const { return binding_; }
  InklingToolMode mode() const { return state_.mode(); }
  bool is_active() const override { return !ended_ && state_.is_active(); }
  bool accepting() const { return state_.accepting(); }
  bool ended() const { return ended_; }
  std::uint64_t mask_fire_count() const override {
    return mask_fires_.load(std::memory_order_relaxed);
  }
  void record_mask_fire() const override {
    mask_fires_.fetch_add(1, std::memory_order_relaxed);
  }
  std::unique_ptr<NativeToolConstraint> clone_probe() const override {
    return std::unique_ptr<NativeInklingConstraintOwner>(
        new NativeInklingConstraintOwner(*this, Snapshot{}));
  }

  std::string selected_name() const { return state_.selected_name(); }
  std::string arguments() const { return state_.arguments(); }
  std::string thinking() const { return state_.thinking(); }

  MaskMemoStats mask_memo_stats() const {
    std::lock_guard<std::mutex> lock(memo_->mutex);
    return {memo_->builds, memo_->hits, memo_->body.size(),
            bool(memo_->thinking)};
  }

  bool is_eog_token(std::uint32_t id) const {
    if (id == vocabulary_->base.eos) return true;
    if (!vocabulary_->is_eog.empty()) {
      return id < vocabulary_->is_eog.size() && vocabulary_->is_eog[id] != 0u;
    }
    return vocabulary_->eog_ids.find(id) != vocabulary_->eog_ids.end();
  }

  bool is_protocol_control_token(std::uint32_t id) const {
    return id < vocabulary_->is_control.size() && vocabulary_->is_control[id] != 0u;
  }

  bool is_token_allowed(std::uint32_t id) const override {
    if (ended_ || id >= vocabulary_->base.pieces.size()) return false;
    if (!state_.is_active()) return true;
    if (is_eog_token(id)) return state_.accepting();
    if (state_.in_json_payload() && is_protocol_control_token(id)) return false;
    const auto& piece = vocabulary_->base.pieces[id];
    if (!piece) return false;
    return state_.can_advance(*piece);
  }

  // Transactional prepare over a token sequence; rolls back completely on failure.
  std::optional<Trial> prepare(const std::vector<std::uint32_t>& ids) const {
    if (ids.empty() || ended_) return {};
    Trial t;
    t.owner_ = owner_;
    t.revision_ = revision_;
    t.state_ = state_;
    for (std::uint32_t id : ids) {
      if (t.ended_ || id >= vocabulary_->base.pieces.size()) return {};
      if (is_eog_token(id)) {
        if (!t.state_->accepting()) return {};
        t.ended_ = true;
      } else if (!t.state_->is_active()) {
        // Auto dormant: any token is legal; feed piece if present to detect trigger.
        const auto& piece = vocabulary_->base.pieces[id];
        if (piece && !t.state_->advance(*piece)) return {};
      } else {
        if (t.state_->in_json_payload() && is_protocol_control_token(id)) return {};
        const auto& piece = vocabulary_->base.pieces[id];
        if (!piece || !t.state_->advance(*piece)) return {};
      }
    }
    return t;
  }

  bool commit(Trial& t) {
    if (t.owner_ != owner_ || t.revision_ != revision_ || ended_ ||
        revision_ == UINT64_MAX || !t.state_) {
      return false;
    }
    state_ = std::move(*t.state_);
    ended_ = t.ended_;
    t.owner_ = 0;
    ++revision_;
    return true;
  }

  // Convenience single-token accept (used by NativeVellumSampler).
  bool accept_token(std::uint32_t id) override {
    auto trial = prepare({id});
    if (!trial) return false;
    return commit(*trial);
  }

  // Build speculative MaskPlan rows for a draft proposal prefix without mutating
  // durable owner state. Row i is the allowed bitmask after draft[0..i).
  std::optional<MaskPlan> plan_masks(const std::vector<std::uint32_t>& proposal,
                                     std::size_t remaining_output,
                                     unsigned max_queries = 48) const {
    if (ended_ || !remaining_output || !max_queries || max_queries > 48 ||
        revision_ == UINT64_MAX) {
      return {};
    }
    NativeInklingConstraintOwner snapshot(*this, Snapshot{});
    MaskPlan out;
    out.owner_ = owner_;
    out.revision_ = revision_;
    out.vocabulary_ = static_cast<unsigned>(vocabulary_size());
    out.words_ = snapshot.allowed_words();
    const auto limit = std::min<std::size_t>(
        proposal.size(),
        std::min<std::size_t>(max_queries - 1, remaining_output - 1));
    for (std::size_t i = 0; i < limit; ++i) {
      const std::uint32_t id = proposal[i];
      if (snapshot.is_eog_token(id)) break;
      auto t = snapshot.prepare({id});
      if (!t || !snapshot.commit(*t)) break;
      out.draft_.push_back(id);
      const auto row = snapshot.allowed_words();
      out.words_.insert(out.words_.end(), row.begin(), row.end());
    }
    return out;
  }

  bool owns(const MaskPlan& plan) const {
    return !ended_ && revision_ != UINT64_MAX && plan.owner_ == owner_ &&
           plan.revision_ == revision_ && plan.vocabulary_ == vocabulary_size() &&
           plan.rows() <= 48 &&
           plan.words_.size() ==
               plan.rows() * ((std::size_t(plan.vocabulary_) + 31) / 32);
  }

  std::optional<Trial> prepare_verified(
      const MaskPlan& plan, const std::vector<std::uint32_t>& output) const {
    if (!owns(plan) || output.empty() || output.size() > plan.rows()) return {};
    for (std::size_t i = 0; i + 1 < output.size(); ++i) {
      if (output[i] != plan.draft_[i]) return {};
    }
    return prepare(output);
  }

  // Compute packed bitset of allowed tokens (bit id%32 of word id/32), backed
  // by request-scoped MaskMemo for thinking and unbounded schema string states.
  std::vector<std::uint32_t> allowed_words() const override {
    const std::size_t n = vocabulary_->base.pieces.size();
    const std::size_t n_words = (n + 31) / 32;
    std::vector<std::uint32_t> out(n_words, 0);
    if (ended_) return out;

    std::lock_guard<std::mutex> lock(memo_->mutex);
    if (!state_.is_active()) {
      if (memo_->all_allowed) {
        ++memo_->hits;
        return *memo_->all_allowed;
      }
      ++memo_->builds;
      std::fill(out.begin(), out.end(), 0xFFFFFFFFu);
      const std::size_t rem = n % 32;
      if (rem != 0) {
        out.back() = (1u << rem) - 1u;
      }
      memo_->all_allowed = out;
      return out;
    }

    const bool stable_think = state_.stable_thinking_mask();
    if (stable_think && memo_->thinking) {
      ++memo_->hits;
      return *memo_->thinking;
    }
    const std::string key = state_.word_cache_key();
    if (!key.empty()) {
      const auto found = memo_->body.find(key);
      if (found != memo_->body.end()) {
        ++memo_->hits;
        return found->second;
      }
    }

    ++memo_->builds;
    const bool accept_eog = state_.accepting();
    const bool in_json = state_.in_json_payload();
    if (vocabulary_->first_byte_index_ready) {
      if (accept_eog) {
        if (vocabulary_->base.eos < n) {
          out[vocabulary_->base.eos / 32] |= (1u << (vocabulary_->base.eos % 32));
        }
        for (const std::uint32_t id : vocabulary_->eog_ids) {
          if (id < n) out[id / 32] |= (1u << (id % 32));
        }
      }
      for (unsigned b = 0; b < 256u; ++b) {
        if (!state_.may_accept_first_byte(static_cast<unsigned char>(b))) continue;
        const auto& bucket = vocabulary_->tokens_by_first_byte[b];
        for (const std::uint32_t id : bucket) {
          if (in_json && is_protocol_control_token(id)) continue;
          const auto& piece = vocabulary_->base.pieces[id];
          if (piece && state_.can_advance(*piece)) {
            out[id / 32] |= (1u << (id % 32));
          }
        }
      }
    } else {
      for (std::uint32_t id = 0; id < n; ++id) {
        bool legal = false;
        if (is_eog_token(id)) {
          legal = accept_eog;
        } else if (in_json && is_protocol_control_token(id)) {
          legal = false;
        } else if (const auto& piece = vocabulary_->base.pieces[id]) {
          legal = state_.can_advance(*piece);
        }
        if (legal) out[id / 32] |= (1u << (id % 32));
      }
    }
    if (stable_think) memo_->thinking = out;
    if (!key.empty() && memo_->body.size() < 64) memo_->body[key] = out;
    return out;
  }

 private:
  struct Snapshot {};
  NativeInklingConstraintOwner(const NativeInklingConstraintOwner& src, Snapshot)
      : binding_(src.binding_),
        vocabulary_(src.vocabulary_),
        memo_(src.memo_),
        owner_(next_owner()),
        revision_(src.revision_),
        state_(src.state_),
        ended_(src.ended_) {}

  static std::uint64_t next_owner() {
    static std::atomic<std::uint64_t> n{1};
    return n.fetch_add(1);
  }

  Binding binding_;
  std::shared_ptr<const NativeInklingVocabulary> vocabulary_;
  std::shared_ptr<MaskMemo> memo_{std::make_shared<MaskMemo>()};
  std::uint64_t owner_{0};
  std::uint64_t revision_{1};
  NativeInklingToolChoiceState state_;
  bool ended_{false};
  mutable std::atomic<std::uint64_t> mask_fires_{0};
};

}  // namespace kps::keel
