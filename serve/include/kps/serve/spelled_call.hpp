// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// A mind taught several forms of tool call mixes them: `<parameter name=path>`, `<function=grep>`, `<path>` for the
// field itself, a JSON object inside `<tool_call>`. Such a body is read as the call it plainly is, and only then: every
// tag names this tool, one of its own fields or the frame of a call, no field is said twice, and nothing is left over.
// Any other body is not a call spelled another way, and its words are the reader's to see.
#pragma once

#include "kps/serve/tool_value.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kps::serve {

struct SpelledCall {
  std::string object;                                             // her JSON object as she wrote it, or
  std::vector<std::pair<std::string, std::string_view>> fields;   // each field and its text
};

namespace spelled_call_detail {

namespace wire = kps::keel::native_json_wire;

// `<word>`, `<word name="n">`, `<word=n>` and their closers; a prefix such as `atem:` is left off the word.
struct Tag {
  bool close = false;
  std::string_view word, name;
  std::size_t end = 0;
};

inline std::string_view unquoted(std::string_view s) {
  return s.size() >= 2 && s.front() == '"' && s.back() == '"' ? s.substr(1, s.size() - 2) : s;
}

inline std::optional<Tag> tag_at(std::string_view s, std::size_t at) {
  if (at >= s.size() || s[at] != '<') return std::nullopt;
  const std::size_t end = s.find('>', at);
  if (end == std::string_view::npos) return std::nullopt;
  Tag tag;
  tag.end = end + 1;
  std::string_view in = s.substr(at + 1, end - at - 1);
  if (in.starts_with('/')) {
    tag.close = true;
    in.remove_prefix(1);
  }
  const auto is_word = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.'; };
  std::size_t n = 0;
  while (n < in.size() && is_word(in[n])) ++n;
  if (n > 0 && n < in.size() && in[n] == ':') {
    in.remove_prefix(n + 1);
    for (n = 0; n < in.size() && is_word(in[n]);) ++n;
  }
  tag.word = in.substr(0, n);
  in.remove_prefix(n);
  if (tag.word.empty()) return std::nullopt;
  if (in.starts_with(" name=")) in.remove_prefix(5);
  if (in.starts_with('=')) {
    tag.name = unquoted(in.substr(1));
    if (tag.name.empty() || !std::all_of(tag.name.begin(), tag.name.end(), is_word)) return std::nullopt;
    in = {};
  }
  return in.empty() ? std::optional(tag) : std::nullopt;
}

// Where the JSON object that opens at `at` ends, past its brace; npos when it does not.
inline std::size_t object_end(std::string_view s, std::size_t at) {
  bool quoted = false;
  std::size_t depth = 0;
  for (std::size_t p = at; p < s.size(); ++p) {
    const char c = s[p];
    if (quoted) {
      if (c == '\\') ++p;
      else if (c == '"') quoted = false;
    } else if (c == '"') {
      quoted = true;
    } else if (c == '{' || c == '[') {
      ++depth;
    } else if ((c == '}' || c == ']') && --depth == 0) {
      return p + 1;
    }
  }
  return std::string_view::npos;
}

class Reader {
 public:
  Reader(std::string_view body, std::string_view tool, std::string_view parameters) : s_(body), tool_(tool) {
    if (const auto properties = tool_value_detail::field(parameters, "properties")) {
      for (const auto& [name, unused] : wire::object(*properties)) fields_.push_back(name);
    }
  }

  std::optional<SpelledCall> read() {
    if (fields_.empty() || is_field(tool_)) return std::nullopt;
    skip();
    while (const auto tag = next_tag(/*close=*/false)) {
      if (!frames(*tag)) break;
      framed_by_atem_ = framed_by_atem_ || tag->word == "atem";
      at_ = tag->end;
      skip();
    }
    const bool named = s_.substr(at_).starts_with(tool_);  // `grep {…}` and `grep({…})`
    if (named) {
      at_ += tool_.size();
      skip();
    }
    const bool in_parens = named && take('(');
    if (at_ < s_.size() && s_[at_] == '{') {
      const std::size_t end = object_end(s_, at_);
      if (end == std::string_view::npos || !take_object(s_.substr(at_, end - at_))) return std::nullopt;
      at_ = end;
      skip();
      if (in_parens && !take(')')) return std::nullopt;
    } else if (named) {
      return std::nullopt;
    } else {
      while (const auto tag = next_tag(/*close=*/false)) {
        if (!take_field(*tag)) return std::nullopt;
        skip();
      }
    }
    while (const auto tag = next_tag(/*close=*/true)) {
      if (!frames(*tag) && !(framed_by_atem_ && tag->word == "parameter" && tag->name.empty())) break;
      at_ = tag->end;
      skip();
    }
    if (at_ != s_.size() || (call_.object.empty() && call_.fields.empty())) return std::nullopt;
    return std::move(call_);
  }

 private:
  void skip() { while (at_ < s_.size() && wire::space(s_[at_])) ++at_; }

  bool take(char c) {
    if (at_ >= s_.size() || s_[at_] != c) return false;
    ++at_;
    skip();
    return true;
  }

  std::optional<Tag> next_tag(bool close) const {
    const auto tag = tag_at(s_, at_);
    return tag && tag->close == close ? tag : std::nullopt;
  }

  bool is_field(std::string_view name) const {
    return std::find(fields_.begin(), fields_.end(), name) != fields_.end();
  }

  // A tag around the call itself: a word every form knows, or this tool's own name. One that names another tool is not.
  bool frames(const Tag& tag) const {
    static constexpr std::array<std::string_view, 6> kFrames{"function_calls", "function_call", "tool_call", "invoke",
                                                             "function", "atem"};
    if (!tag.name.empty() && tag.name != tool_) return false;
    if (tag.word == "atem") return !tag.name.empty();
    return tag.word == tool_ || std::find(kFrames.begin(), kFrames.end(), tag.word) != kFrames.end();
  }

  bool take_field(const Tag& open) {
    enum class By { Parameter, Itself, Atem };
    const By by = open.word == "parameter" ? By::Parameter : open.word == "atem" ? By::Atem : By::Itself;
    const std::string_view name = by == By::Itself ? open.word : open.name;
    if (by == By::Itself && !open.name.empty()) return false;
    const auto closes = [&](const Tag& tag) {
      if (by == By::Itself) return tag.word == name && tag.name.empty();
      if (tag.word == "parameter") return tag.name.empty() || tag.name == name;
      return by == By::Atem && tag.word == "atem" && tag.name == name;
    };
    for (std::size_t p = s_.find("</", open.end); p != std::string_view::npos; p = s_.find("</", p + 2)) {
      const auto tag = tag_at(s_, p);
      if (!tag || !closes(*tag)) continue;
      std::string_view text = s_.substr(open.end, p - open.end);
      // A value set on its own lines: one newline beside each tag is the form's, every other byte is hers.
      text.remove_prefix(text.starts_with("\r\n") ? 2 : text.starts_with('\n'));
      text.remove_suffix(text.ends_with("\r\n") ? 2 : text.ends_with('\n'));
      at_ = tag->end;
      if (!is_field(name)) return name == "arguments" && call_.fields.empty() && call_.object.empty() && take_object(text);
      for (const auto& [said, unused] : call_.fields) {
        if (said == name) return false;
      }
      if (!call_.object.empty()) return false;
      call_.fields.emplace_back(std::string(name), text);
      return true;
    }
    return false;
  }

  // The arguments themselves, or the whole call around them, `{"name": …, "arguments": {…}}`.
  bool take_object(std::string_view text) {
    const auto whole = tool_value_detail::one_json_value(text);
    if (!whole || whole->front() != '{') return false;
    const auto keys = wire::object(*whole);
    if (const auto inner = keys.find("arguments"); inner != keys.end() && !is_field("arguments")) {
      const auto name = keys.find("name");
      if (keys.size() != (name == keys.end() ? 1u : 2u) || inner->second.front() != '{') return false;
      if (name != keys.end() && (name->second.front() != '"' || wire::string(name->second) != tool_)) return false;
      return take_object(std::string(inner->second));
    }
    for (const auto& [key, unused] : keys) {
      if (!is_field(key)) return false;
    }
    call_.object = *whole;
    return true;
  }

  std::string_view s_, tool_;
  std::vector<std::string> fields_;
  std::size_t at_ = 0;
  bool framed_by_atem_ = false;
  SpelledCall call_;
};

}  // namespace spelled_call_detail

// The call to `tool` that `body` plainly is, whatever tags it is spelled in; nullopt when any of it is left to guess.
inline std::optional<SpelledCall> read_spelled_call(std::string_view body, std::string_view tool,
                                                    std::string_view parameters) {
  try {
    return spelled_call_detail::Reader(body, tool, parameters).read();
  } catch (const std::exception&) {
    return std::nullopt;  // a schema or an object that is not JSON says nothing plainly
  }
}

}  // namespace kps::serve
