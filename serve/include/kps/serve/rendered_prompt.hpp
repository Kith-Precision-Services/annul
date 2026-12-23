// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// A rendered chat prompt that remembers who wrote each byte: the template, or a message. A control
// token is real only where the template wrote it. Spelled in a page, a file, a tool's answer or a
// call's arguments it reaches the mind as the words it is, so no message can open another's turn.
#pragma once

#include "kps/keel/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace kps::serve {

class RenderedPrompt {
 public:
  // The template's own bytes: the control tokens it spells are real.
  RenderedPrompt& tmpl(std::string_view s) {
    text_.append(s);
    return *this;
  }

  // Bytes that arrived in the request, whatever the role or field.
  RenderedPrompt& content(std::string_view s) {
    if (s.empty()) return *this;
    if (!spans_.empty() && spans_.back().end == text_.size()) {
      spans_.back().end += s.size();
    } else {
      spans_.push_back({text_.size(), text_.size() + s.size()});
    }
    text_.append(s);
    return *this;
  }

  RenderedPrompt& append(const RenderedPrompt& o) {
    std::size_t at = 0;
    for (const auto& span : o.spans_) {
      tmpl(std::string_view(o.text_).substr(at, span.begin - at));
      content(std::string_view(o.text_).substr(span.begin, span.end - span.begin));
      at = span.end;
    }
    return tmpl(std::string_view(o.text_).substr(at));
  }

  void clear() {
    text_.clear();
    spans_.clear();
  }

  // Where the template last wrote `marker` at or after `from`; npos when only a message spells it.
  [[nodiscard]] std::size_t rfind_tmpl(std::string_view marker, std::size_t from = 0) const {
    std::size_t at = text_.rfind(marker);
    while (at != std::string::npos && at >= from) {
      bool in_content = false;
      for (const auto& span : spans_) {
        if (span.begin < at + marker.size() && at < span.end) in_content = true;
      }
      if (!in_content) return at;
      if (at == 0) break;
      at = text_.rfind(marker, at - 1);
    }
    return std::string::npos;
  }

  [[nodiscard]] std::vector<std::uint64_t> encode(const kps::keel::TokenizerTable& tok,
                                                  bool add_special) const {
    return kps::keel::tokenize_rendered(tok, text_, spans_, add_special);
  }

  [[nodiscard]] const std::string& str() const noexcept { return text_; }
  [[nodiscard]] std::size_t size() const noexcept { return text_.size(); }

 private:
  std::string text_;
  std::vector<kps::keel::ContentSpan> spans_;  // sorted, disjoint, none empty
};

}  // namespace kps::serve
