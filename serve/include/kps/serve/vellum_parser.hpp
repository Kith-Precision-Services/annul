// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// O(N) incremental streaming parser for Vellum (Inkling 2) assistant output.
// Parses <|message_model|>, <|content_thinking|>, <|content_text|>,
// <|content_invoke_tool_text|>, <|content_tool_error|>, <|content_xml|>,
// <|content_invoke_tool_json|>, <|end_message|>, <|content_model_end_sampling|>
// with partial '<|' control-tag buffering and strict malformed-tool refusal.
#pragma once

#include "kps/keel/native_json_constraint.hpp"
#include "kps/keel/native_json_wire.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kps::serve {

struct VellumParsedToolCall {
  std::string name;
  std::string arguments_json;
};

struct VellumParseOptions {
  bool extract_reasoning{true};
  bool tools_allowed{false};
  bool tool_required{false};
  bool parallel_tool_calls{false};
  // When non-empty, tool calls naming a function outside this set are refused.
  std::unordered_set<std::string> allowed_tools;
};

struct VellumParseResult {
  bool ok{false};
  bool ended{false};
  std::string content;
  std::string reasoning_content;
  std::vector<VellumParsedToolCall> tool_calls;
  std::string error;
};

class VellumStreamParser {
 public:
  explicit VellumStreamParser(VellumParseOptions options = {})
      : options_(std::move(options)) {}

  // Feed arbitrary chunk sizes (including single bytes or multi-token pieces).
  // Runs in O(chunk.size()) amortized time. Returns false if a hard protocol
  // or malformed-tool violation occurred.
  bool feed(std::string_view chunk) {
    if (failed_) return false;
    for (const char ch : chunk) {
      if (!step_byte(ch)) return false;
    }
    return true;
  }

  // Finalize stream at EOG / stop or length cutoff. Flushes any buffered
  // non-control '<' prefix and validates terminal invariants.
  bool finish(bool is_partial = false) {
    if (failed_) return false;
    if (!tag_buf_.empty()) {
      // At a hard end-of-stream, a trailing partial '<' or '<|...' that never
      // completed a control tag is literal payload in text/thinking, or a
      // truncated tool JSON / echo when inside tool/idle states.
      if (!is_partial) {
        const std::string leftover = std::move(tag_buf_);
        tag_buf_.clear();
        if (!emit_literal(leftover)) return false;
      }
    }
    if (!is_partial) {
      if (state_ == State::ToolJson) {
        if (!finalize_tool_json()) return false;
        state_ = State::BetweenBlocks;
      } else if (state_ == State::BetweenBlocks && !pending_echo_.empty()) {
        if (options_.tool_required) {
          return fail("model emitted bare text instead of required tool call");
        }
        append_content(pending_echo_);
        pending_echo_.clear();
      }
      if (options_.tool_required && tool_calls_.empty()) {
        return fail("required tool call missing before turn end");
      }
    }
    return !failed_;
  }

  // Return newly finalized UTF-8-complete visible content bytes since the
  // previous call, optionally holding back up to `holdback_bytes` for stop-sequence checks.
  std::string take_content_delta(std::size_t holdback_bytes = 0) {
    const std::size_t safe = kps::keel::native_json_wire::utf8_complete_prefix(content_);
    const std::size_t limit = (safe > holdback_bytes) ? (safe - holdback_bytes) : 0;
    if (limit <= published_content_) return {};
    std::string delta = content_.substr(published_content_, limit - published_content_);
    published_content_ = limit;
    return delta;
  }

  void trim_content_tail(std::size_t n) {
    if (n >= content_.size()) {
      content_.clear();
    } else {
      content_.resize(content_.size() - n);
    }
    if (published_content_ > content_.size()) {
      published_content_ = content_.size();
    }
  }

  // Return newly finalized tool calls since the previous call.
  std::vector<VellumParsedToolCall> take_new_tool_calls() {
    if (published_tools_ >= tool_calls_.size()) return {};
    std::vector<VellumParsedToolCall> out(
        tool_calls_.begin() + static_cast<std::ptrdiff_t>(published_tools_), tool_calls_.end());
    published_tools_ = tool_calls_.size();
    return out;
  }

  // Return newly finalized UTF-8-complete reasoning bytes since the previous call.
  std::string take_reasoning_delta() {
    const std::size_t safe = kps::keel::native_json_wire::utf8_complete_prefix(reasoning_);
    if (safe <= published_reasoning_) return {};
    std::string delta = reasoning_.substr(published_reasoning_, safe - published_reasoning_);
    published_reasoning_ = safe;
    return delta;
  }

  bool ok() const noexcept { return !failed_; }
  bool ended() const noexcept { return ended_; }
  bool in_text_block() const noexcept { return state_ == State::Text; }
  bool in_thinking_block() const noexcept { return state_ == State::Thinking; }
  bool in_tool_block() const noexcept { return state_ == State::ToolJson; }
  const std::string& content() const noexcept { return content_; }
  const std::string& reasoning_content() const noexcept { return reasoning_; }
  const std::vector<VellumParsedToolCall>& tool_calls() const noexcept { return tool_calls_; }
  const std::string& error() const noexcept { return error_; }

  VellumParseResult snapshot() const {
    return VellumParseResult{
        !failed_,
        ended_,
        content_,
        reasoning_,
        tool_calls_,
        error_,
    };
  }

 private:
  enum class State {
    BetweenBlocks,
    Thinking,
    Text,
    ToolJson,
    Ended,
  };

  enum class ControlTag {
    None,
    MessageModel,
    ContentThinking,
    ContentText,
    ContentInvokeToolText,
    ContentToolError,
    ContentXml,
    ContentInvokeToolJson,
    EndMessage,
    EndSampling,
  };

  struct TagSpec {
    std::string_view literal;
    ControlTag tag;
  };

  static constexpr std::array<TagSpec, 9> kControlTags{{
      {"<|message_model|>", ControlTag::MessageModel},
      {"<|content_thinking|>", ControlTag::ContentThinking},
      {"<|content_text|>", ControlTag::ContentText},
      {"<|content_invoke_tool_text|>", ControlTag::ContentInvokeToolText},
      {"<|content_tool_error|>", ControlTag::ContentToolError},
      {"<|content_xml|>", ControlTag::ContentXml},
      {"<|content_invoke_tool_json|>", ControlTag::ContentInvokeToolJson},
      {"<|end_message|>", ControlTag::EndMessage},
      {"<|content_model_end_sampling|>", ControlTag::EndSampling},
  }};

  bool fail(std::string why) {
    failed_ = true;
    error_ = std::move(why);
    return false;
  }

  void append_content(std::string_view s) {
    content_.append(s.data(), s.size());
  }

  void open_text_block() {
    // Match Inkling CONTENT_BREAK: a second visible content part starts on a
    // new line so separate parts never fuse, unless reasoning is kept inline.
    if (options_.extract_reasoning && !content_.empty() && content_.back() != '\n') {
      content_.push_back('\n');
    }
    pending_echo_.clear();
    state_ = State::Text;
  }

  bool emit_literal(std::string_view s) {
    if (s.empty()) return true;
    switch (state_) {
      case State::BetweenBlocks:
        if (!options_.tools_allowed) {
          // Bare text without an explicit <|content_text|> opener is legal
          // when tools are disabled; stream immediately.
          state_ = State::Text;
          append_content(s);
        } else {
          // Hold potential tool name echo until a block marker classifies it.
          pending_echo_.append(s.data(), s.size());
          if (pending_echo_.size() > 64u * 1024u) {
            return fail("unclassified prefix exceeded limit while tools are enabled");
          }
        }
        return true;
      case State::Thinking:
        if (options_.extract_reasoning) {
          reasoning_.append(s.data(), s.size());
        } else {
          append_content(s);
        }
        return true;
      case State::Text:
        append_content(s);
        return true;
      case State::ToolJson:
        tool_buf_.append(s.data(), s.size());
        if (tool_buf_.size() > 1024u * 1024u) {
          return fail("tool call JSON payload exceeded size limit");
        }
        return true;
      case State::Ended:
        for (char c : s) {
          if (c != ' ' && c != '\n' && c != '\r' && c != '\t') {
            return fail("unexpected non-whitespace bytes after end of sampling marker");
          }
        }
        return true;
    }
    return false;
  }

  bool finalize_tool_json() {
    using namespace kps::keel::native_json_wire;
    std::string_view raw = tool_buf_;
    while (!raw.empty() && space(raw.front())) raw.remove_prefix(1);
    while (!raw.empty() && space(raw.back())) raw.remove_suffix(1);
    if (raw.empty()) {
      return fail("empty tool call JSON body");
    }
    kps::keel::NativeJsonObjectState syntax;
    if (!syntax.advance(raw) || !syntax.accepting()) {
      return fail("malformed or incomplete tool call JSON");
    }
    try {
      const auto fields = object(raw);
      if (fields.size() != 2 || !fields.count("name") || !fields.count("args")) {
        return fail("tool call JSON must contain exactly 'name' and 'args' keys");
      }
      const auto name_raw = fields.at("name");
      if (name_raw.empty() || name_raw.front() != '"') {
        return fail("tool call 'name' must be a JSON string");
      }
      std::string name = string(name_raw);
      if (name.empty()) {
        return fail("tool call 'name' must not be empty");
      }
      if (!options_.allowed_tools.empty() && !options_.allowed_tools.count(name)) {
        return fail("tool call named an unoffered function: " + name);
      }
      std::string_view args_raw = fields.at("args");
      while (!args_raw.empty() && space(args_raw.front())) args_raw.remove_prefix(1);
      while (!args_raw.empty() && space(args_raw.back())) args_raw.remove_suffix(1);
      if (args_raw.empty() || args_raw.front() != '{' || args_raw.back() != '}') {
        return fail("tool call 'args' must be a JSON object");
      }
      kps::keel::NativeJsonObjectState args_syntax;
      if (!args_syntax.advance(args_raw) || !args_syntax.accepting()) {
        return fail("tool call 'args' is not a valid JSON object");
      }
      if (!options_.parallel_tool_calls && !tool_calls_.empty()) {
        return fail("parallel tool calls are unsupported");
      }
      tool_calls_.push_back(VellumParsedToolCall{
          std::move(name),
          std::string(args_raw.data(), args_raw.size()),
      });
    } catch (const std::exception&) {
      return fail("malformed tool call JSON structure");
    }
    tool_buf_.clear();
    return true;
  }

  bool handle_control(ControlTag tag, std::string_view literal) {
    if (state_ == State::Ended) {
      if (tag == ControlTag::EndSampling) return true;
      return fail("unexpected control token after end of sampling marker");
    }

    // Closing an in-progress ToolJson block requires valid JSON.
    if (state_ == State::ToolJson) {
      if (tag == ControlTag::EndMessage || tag == ControlTag::EndSampling) {
        if (!finalize_tool_json()) return false;
        state_ = (tag == ControlTag::EndSampling) ? State::Ended : State::BetweenBlocks;
        if (tag == ControlTag::EndSampling) ended_ = true;
        return true;
      }
      return fail("unexpected control marker inside tool call JSON block");
    }

    switch (tag) {
      case ControlTag::MessageModel:
        if (state_ == State::Thinking) {
          // A new <|message_model|> closes an unclosed thinking block.
          state_ = State::BetweenBlocks;
        } else if (state_ == State::Text) {
          state_ = State::BetweenBlocks;
        }
        pending_echo_.clear();
        return true;

      case ControlTag::ContentThinking:
        pending_echo_.clear();
        state_ = State::Thinking;
        if (!options_.extract_reasoning) {
          append_content(literal);
        }
        return true;

      case ControlTag::ContentText:
      case ControlTag::ContentInvokeToolText:
      case ControlTag::ContentToolError:
      case ControlTag::ContentXml:
        if (options_.tool_required) {
          // Under tool_choice=required, visible text blocks are not permitted
          // as a substitute for a tool call; reject eagerly.
          return fail("visible text block is forbidden when tool_choice is required");
        }
        open_text_block();
        return true;

      case ControlTag::ContentInvokeToolJson:
        if (!options_.tools_allowed) {
          return fail("tool invocation marker received when tools are disabled");
        }
        // Any buffered name echo before <|content_invoke_tool_json|> is consumed here.
        pending_echo_.clear();
        tool_buf_.clear();
        state_ = State::ToolJson;
        return true;

      case ControlTag::EndMessage:
        if (state_ == State::Thinking) {
          if (!options_.extract_reasoning) append_content(literal);
          state_ = State::BetweenBlocks;
        } else if (state_ == State::Text) {
          state_ = State::BetweenBlocks;
        } else if (state_ == State::BetweenBlocks && !pending_echo_.empty()) {
          if (options_.tool_required) {
            return fail("bare text message is forbidden when tool_choice is required");
          }
          append_content(pending_echo_);
          pending_echo_.clear();
        }
        return true;

      case ControlTag::EndSampling:
        if (state_ == State::BetweenBlocks && !pending_echo_.empty()) {
          if (options_.tool_required) {
            return fail("bare text before end of sampling when tool_choice is required");
          }
          append_content(pending_echo_);
          pending_echo_.clear();
        }
        state_ = State::Ended;
        ended_ = true;
        return true;

      case ControlTag::None:
        return true;
    }
    return false;
  }

  bool step_byte(char ch) {
    if (tag_buf_.empty()) {
      if (ch == '<') {
        tag_buf_.push_back(ch);
        return true;
      }
      return emit_literal(std::string_view(&ch, 1));
    }

    tag_buf_.push_back(ch);
    ControlTag exact = ControlTag::None;
    std::string_view exact_lit;
    bool any_prefix = false;
    for (const auto& spec : kControlTags) {
      if (spec.literal.size() >= tag_buf_.size() &&
          spec.literal.compare(0, tag_buf_.size(), tag_buf_) == 0) {
        any_prefix = true;
        if (spec.literal.size() == tag_buf_.size()) {
          exact = spec.tag;
          exact_lit = spec.literal;
        }
      }
    }

    if (exact != ControlTag::None) {
      tag_buf_.clear();
      return handle_control(exact, exact_lit);
    }
    if (any_prefix) {
      return true;
    }

    // Diverged from every known Inkling control tag. Flush prefix up to the
    // next possible '<' (which may be the just-appended ch itself!).
    std::string buffered = std::move(tag_buf_);
    tag_buf_.clear();
    // The first byte was '<'; emit it as literal and re-feed the remaining bytes
    // so an embedded '<' (e.g. "<<|content_text|>") is never missed.
    if (!emit_literal(std::string_view(buffered.data(), 1))) return false;
    for (std::size_t i = 1; i < buffered.size(); ++i) {
      if (!step_byte(buffered[i])) return false;
    }
    return true;
  }

  VellumParseOptions options_;
  State state_{State::BetweenBlocks};
  bool failed_{false};
  bool ended_{false};
  std::string error_;
  std::string tag_buf_;
  std::string pending_echo_;
  std::string tool_buf_;
  std::string content_;
  std::string reasoning_;
  std::size_t published_content_{0};
  std::size_t published_reasoning_{0};
  std::size_t published_tools_{0};
  std::vector<VellumParsedToolCall> tool_calls_;
};

// One-shot convenience entry point replacing common_chat_parse for Inkling.
inline VellumParseResult parse_vellum_output(std::string_view raw,
                                             bool is_partial = false,
                                             VellumParseOptions options = {}) {
  VellumStreamParser parser(std::move(options));
  if (parser.feed(raw)) {
    (void)parser.finish(is_partial);
  }
  return parser.snapshot();
}

}  // namespace kps::serve
