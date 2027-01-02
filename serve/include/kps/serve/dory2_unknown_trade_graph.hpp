// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Sentence-bound, ordered decisions with exact rational arithmetic.
// The parser intentionally knows only list punctuation and English comparison
// words; all application-specific keys arrive through `valid_keys`.

#pragma once

#include "kps/serve/dory2_zero_token_determinists.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kps::serve::dory2_unknown_graph {

using dory2_det::CmpOp;
using dory2_det::ExactRational;

struct NumericBound {
  CmpOp op = CmpOp::Gt;
  ExactRational thr{};
  bool is_pct = false;
  bool is_delta = false;
  bool is_rise = false;
};

// A rule is (condition, result key).  Keeping the two strings together makes
// the ordered list cheap to inspect without giving it any domain semantics.
using Rule = std::pair<std::string, std::string>;

struct ParsedRules {
  std::vector<Rule> rules;
  std::string otherwise_key;

  [[nodiscard]] bool empty() const noexcept { return rules.size() < 2u; }
};

using Options = std::vector<std::pair<std::string, std::string>>;
using Choice = std::pair<std::string, double>;
using EvalChoiceFn =
    std::function<Choice(std::string_view, std::string_view, const Options&)>;
using Decision = Choice;

namespace detail {

[[nodiscard]] inline std::string trim_copy(std::string_view s) {
  size_t first = 0u;
  size_t last = s.size();
  while (first < last && std::isspace(static_cast<unsigned char>(s[first]))) ++first;
  while (last > first && std::isspace(static_cast<unsigned char>(s[last - 1u]))) --last;
  return std::string(s.substr(first, last - first));
}

[[nodiscard]] inline std::string lower_copy(std::string_view s) {
  std::string out(s);
  for (char& ch : out) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return out;
}

[[nodiscard]] inline bool word_boundary(char ch) noexcept {
  return !std::isalnum(static_cast<unsigned char>(ch)) && ch != '_';
}

[[nodiscard]] inline bool contains_word(std::string_view text,
                                        std::string_view word) {
  size_t at = 0u;
  while ((at = text.find(word, at)) != std::string_view::npos) {
    const bool left = at == 0u || word_boundary(text[at - 1u]);
    const size_t end = at + word.size();
    const bool right = end == text.size() || word_boundary(text[end]);
    if (left && right) return true;
    ++at;
  }
  return false;
}

[[nodiscard]] inline bool contains_phrase(std::string_view text,
                                          std::string_view phrase) {
  size_t at = 0u;
  while ((at = text.find(phrase, at)) != std::string_view::npos) {
    const bool left = at == 0u || word_boundary(text[at - 1u]);
    const size_t end = at + phrase.size();
    const bool right = end == text.size() || word_boundary(text[end]);
    if (left && right) return true;
    ++at;
  }
  return false;
}

[[nodiscard]] inline bool starts_word(std::string_view text,
                                      std::string_view word) {
  if (!text.starts_with(word)) return false;
  return text.size() == word.size() || word_boundary(text[word.size()]);
}

[[nodiscard]] inline bool fallback_text(std::string_view condition) {
  const std::string low = lower_copy(trim_copy(condition));
  return low == "otherwise" || low == "nothing above" || low == "none of these";
}

[[nodiscard]] inline std::string without_trailing_period(std::string_view s) {
  std::string out = trim_copy(s);
  if (!out.empty() && out.back() == '.') out.pop_back();
  return trim_copy(out);
}

struct NumberToken {
  size_t begin = 0u;
  size_t end = 0u;
  ExactRational value{};
  bool percent = false;
};

// Scan numeric literals without interpreting their units.  In particular, a
// percent sign is metadata here; the public extraction function returns the
// literal value and the evaluator decides when a fraction is required.
[[nodiscard]] inline std::vector<NumberToken> scan_number_tokens(std::string_view s) {
  std::vector<NumberToken> out;
  for (size_t i = 0u; i < s.size();) {
    const char ch = s[i];
    const bool sign = (ch == '+' || ch == '-');
    size_t p = i;
    if (sign) {
      if (i > 0u && !word_boundary(s[i - 1u])) { ++i; continue; }
      ++p;
      if (p >= s.size() ||
          (!std::isdigit(static_cast<unsigned char>(s[p])) && s[p] != '.')) {
        ++i;
        continue;
      }
    } else if (!std::isdigit(static_cast<unsigned char>(ch)) &&
               !(ch == '.' && i + 1u < s.size() &&
                 std::isdigit(static_cast<unsigned char>(s[i + 1u])))) {
      ++i;
      continue;
    }
    if (i > 0u && (std::isalpha(static_cast<unsigned char>(s[i - 1u])) ||
                   s[i - 1u] == '_')) {
      ++i;
      continue;
    }

    bool dot = false;
    bool digit = false;
    while (p < s.size()) {
      const char c = s[p];
      if (std::isdigit(static_cast<unsigned char>(c))) {
        digit = true;
        ++p;
        continue;
      }
      if (c == '.' && !dot) {
        dot = true;
        ++p;
        continue;
      }
      if (c == ',' && digit && p + 3u < s.size() &&
          std::isdigit(static_cast<unsigned char>(s[p + 1u])) &&
          std::isdigit(static_cast<unsigned char>(s[p + 2u])) &&
          std::isdigit(static_cast<unsigned char>(s[p + 3u]))) {
        ++p;
        continue;
      }
      break;
    }
    if (!digit) { ++i; continue; }

    const auto value = ExactRational::parse_decimal(s.substr(i, p - i));
    if (!value) { i = p; continue; }

    size_t suffix = p;
    size_t after = p;
    while (after < s.size() && std::isspace(static_cast<unsigned char>(s[after]))) ++after;
    bool percent = false;
    if (after < s.size() && s[after] == '%') {
      percent = true;
      suffix = after + 1u;
    } else {
      const std::string tail = lower_copy(s.substr(after));
      for (std::string_view word : {std::string_view("percentage"),
                                    std::string_view("percent")}) {
        if (tail.starts_with(word) &&
            (tail.size() == word.size() || word_boundary(tail[word.size()]))) {
          percent = true;
          suffix = after + word.size();
          break;
        }
      }
    }
    out.push_back(NumberToken{i, p, *value, percent});
    i = suffix > p ? suffix : p;
  }
  return out;
}

[[nodiscard]] inline bool has_digit(std::string_view s) {
  for (char ch : s) {
    if (std::isdigit(static_cast<unsigned char>(ch))) return true;
  }
  return false;
}

[[nodiscard]] inline bool ends_word(std::string_view text, std::string_view word) {
  if (text.size() < word.size() || !text.ends_with(word)) return false;
  const size_t at = text.size() - word.size();
  return at == 0u || word_boundary(text[at - 1u]);
}

[[nodiscard]] inline bool key_suffix(std::string_view segment, std::string_view key,
                                     size_t& key_at) {
  if (key.empty() || segment.size() < key.size() ||
      segment.substr(segment.size() - key.size()) != key) {
    return false;
  }
  key_at = segment.size() - key.size();
  if (key_at == 0u) return true;
  const char before = segment[key_at - 1u];
  return std::isspace(static_cast<unsigned char>(before)) || before == ',' ||
         before == ':' || before == '>' || before == '-';
}

[[nodiscard]] inline bool has_delimiter(std::string_view left) {
  const std::string trimmed = trim_copy(left);
  if (trimmed.empty()) return false;
  if (trimmed.back() == ',' || trimmed.back() == ':') return true;
  if (trimmed.ends_with("->")) return true;
  return trimmed.ends_with("\xE2\x86\x92");
}

[[nodiscard]] inline std::string strip_delimiter(std::string_view left) {
  std::string out = trim_copy(left);
  if (!out.empty() && (out.back() == ',' || out.back() == ':')) out.pop_back();
  else if (out.ends_with("->")) out.erase(out.size() - 2u);
  else if (out.ends_with("\xE2\x86\x92")) out.erase(out.size() - 3u);
  return trim_copy(out);
}

[[nodiscard]] inline std::string strip_rule_intro(std::string_view condition) {
  std::string out = trim_copy(condition);
  const std::string low = lower_copy(out);
  for (std::string_view intro : {std::string_view("when"), std::string_view("if")}) {
    if (starts_word(low, intro)) {
      out = trim_copy(std::string_view(out).substr(intro.size()));
      break;
    }
  }
  return out;
}

[[nodiscard]] inline bool numbered_prefix(std::string_view line, size_t& prefix) {
  size_t p = 0u;
  while (p < line.size() && std::isdigit(static_cast<unsigned char>(line[p]))) ++p;
  if (p == 0u || p >= line.size() || (line[p] != '.' && line[p] != ')')) return false;
  ++p;
  if (p < line.size() && std::isspace(static_cast<unsigned char>(line[p]))) ++p;
  prefix = p;
  return true;
}

[[nodiscard]] inline bool total_word(std::string_view low) {
  for (std::string_view word : {std::string_view("total"), std::string_view("whole"),
                                std::string_view("overall"), std::string_view("out of")}) {
    if (contains_phrase(low, word)) return true;
  }
  return contains_word(low, "of");
}

[[nodiscard]] inline bool parts_word(std::string_view low) {
  return low.find(',') != std::string_view::npos || contains_word(low, "and");
}

[[nodiscard]] inline ExactRational times_hundredth(const ExactRational& value) noexcept {
  return value * ExactRational(1, 100);
}

[[nodiscard]] inline ExactRational evaluation_number(const NumberToken& token,
                                                      bool pct_rule,
                                                      bool other_percent = false) {
  if (token.percent || other_percent ||
      (pct_rule && (token.value > ExactRational(1, 1) ||
                    token.value < ExactRational(-1, 1)))) {
    return times_hundredth(token.value);
  }
  return token.value;
}

[[nodiscard]] inline bool compare_exact(const ExactRational& value, CmpOp op,
                                        const ExactRational& threshold) {
  if (!value.valid || !threshold.valid) return false;
  switch (op) {
    case CmpOp::Lt: return value < threshold;
    case CmpOp::Le: return value <= threshold;
    case CmpOp::Gt: return value > threshold;
    case CmpOp::Ge: return value >= threshold;
    case CmpOp::Eq: return value == threshold;
  }
  return false;
}

[[nodiscard]] inline bool bullet_prefix(std::string_view line, size_t& prefix) {
  if (line.size() >= 2u && (line[0] == '-' || line[0] == '*') &&
      std::isspace(static_cast<unsigned char>(line[1]))) {
    prefix = 2u;
    while (prefix < line.size() && std::isspace(static_cast<unsigned char>(line[prefix]))) ++prefix;
    return true;
  }
  if (line.size() >= 4u && line.starts_with("\xE2\x80\xA2") &&
      std::isspace(static_cast<unsigned char>(line[3]))) {
    prefix = 4u;
    while (prefix < line.size() && std::isspace(static_cast<unsigned char>(line[prefix]))) ++prefix;
    return true;
  }
  return false;
}

[[nodiscard]] inline bool key_prefix(std::string_view segment, std::string_view key,
                                     size_t& after_delim) {
  if (key.empty() || segment.size() <= key.size() || !segment.starts_with(key)) return false;
  size_t p = key.size();
  while (p < segment.size() && std::isspace(static_cast<unsigned char>(segment[p]))) ++p;
  if (p >= segment.size()) return false;
  if (segment[p] == ':' || segment[p] == '-') {
    after_delim = p + 1u;
    if (segment.substr(p).starts_with("->")) after_delim = p + 2u;
    return true;
  }
  if (segment.substr(p).starts_with("\xE2\x80\x94") ||
      segment.substr(p).starts_with("\xE2\x80\x93") ||
      segment.substr(p).starts_with("\xE2\x86\x92")) {
    after_delim = p + 3u;
    return true;
  }
  return false;
}

[[nodiscard]] inline std::string format_rational_clean(const ExactRational& r) {
  if (!r.valid || r.den == 0) return "0";
  if (r.den == 1) {
    __int128 v = r.num;
    if (v == 0) return "0";
    bool neg = v < 0;
    if (neg) v = -v;
    std::string s;
    while (v > 0) {
      s.push_back(static_cast<char>('0' + static_cast<int>(v % 10)));
      v /= 10;
    }
    if (neg) s.push_back('-');
    std::reverse(s.begin(), s.end());
    return s;
  }
  const double d = static_cast<double>(r.num) / static_cast<double>(r.den);
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.6g", d);
  return std::string(buf);
}

[[nodiscard]] inline Choice yes_no_choice(const EvalChoiceFn& eval,
                                          std::string_view state,
                                          std::string_view condition) {
  if (!eval) return {};
  const std::string q = "Does this condition hold right now: " + std::string(condition) + "?";
  const Options opts = {{"yes", "Yes, this condition holds right now."},
                        {"no", "No, this condition does not hold right now."}};
  return eval(state, q, opts);
}

}  // namespace detail

[[nodiscard]] inline ParsedRules parse_ordered_rules(
    std::string_view ask, const std::unordered_set<std::string>& valid_keys) {
  struct FormatResult {
    ParsedRules parsed;
    bool saw = false;
  };

  auto add_rule = [&](ParsedRules& parsed, std::string condition, std::string key) {
    condition = detail::trim_copy(condition);
    key = detail::without_trailing_period(key);
    if (condition.empty() || !valid_keys.count(key)) return;
    condition = detail::strip_rule_intro(condition);
    if (detail::fallback_text(condition)) {
      parsed.otherwise_key = key;
    } else if (!condition.empty()) {
      parsed.rules.emplace_back(std::move(condition), std::move(key));
    }
  };

  // Markdown pipe tables.  Headers and alignment rows fail the valid-key
  // filter naturally, so they need no domain-specific header vocabulary.
  FormatResult table;
  size_t line_at = 0u;
  while (line_at <= ask.size()) {
    const size_t nl = ask.find('\n', line_at);
    const size_t end = nl == std::string_view::npos ? ask.size() : nl;
    const std::string line = detail::trim_copy(ask.substr(line_at, end - line_at));
    if (line.size() >= 2u && line.front() == '|') {
      table.saw = true;
      std::vector<std::string> cells;
      size_t p = 1u;
      while (p <= line.size()) {
        const size_t pipe = line.find('|', p);
        const size_t cell_end = pipe == std::string::npos ? line.size() : pipe;
        cells.push_back(detail::trim_copy(std::string_view(line).substr(p, cell_end - p)));
        if (pipe == std::string::npos) break;
        p = pipe + 1u;
      }
      if (cells.size() >= 2u) add_rule(table.parsed, cells[0], cells[1]);
    }
    if (nl == std::string_view::npos) break;
    line_at = nl + 1u;
  }
  if (table.saw) {
    return table.parsed.empty() ? ParsedRules{} : table.parsed;
  }

  // Numbered or bulleted lists, with arrow, em/en dash, colon, or trailing-key comma delimiter.
  FormatResult numbered;
  line_at = 0u;
  while (line_at <= ask.size()) {
    const size_t nl = ask.find('\n', line_at);
    const size_t end = nl == std::string_view::npos ? ask.size() : nl;
    const std::string line = detail::trim_copy(ask.substr(line_at, end - line_at));
    size_t prefix = 0u;
    if (detail::numbered_prefix(line, prefix) || detail::bullet_prefix(line, prefix)) {
      numbered.saw = true;
      const std::string_view body(line.data() + prefix, line.size() - prefix);
      bool matched_line = false;
      // Check key-first form (`key: when cond` / `key — if cond`).
      for (const auto& key : valid_keys) {
        size_t after_delim = 0u;
        if (detail::key_prefix(body, key, after_delim)) {
          add_rule(numbered.parsed, std::string(body.substr(after_delim)), key);
          matched_line = true;
          break;
        }
      }
      if (!matched_line) {
        size_t at = body.find("->");
        size_t width = 2u;
        const size_t utf_arrow = body.find("\xE2\x86\x92");
        if (utf_arrow != std::string_view::npos &&
            (at == std::string_view::npos || utf_arrow < at)) {
          at = utf_arrow;
          width = 3u;
        }
        const size_t colon = body.rfind(':');
        if (colon != std::string_view::npos &&
            (at == std::string_view::npos || colon > at)) {
          at = colon;
          width = 1u;
        }
        if (at != std::string_view::npos) {
          add_rule(numbered.parsed, std::string(body.substr(0u, at)),
                   std::string(body.substr(at + width)));
        } else {
          const std::string clean_body = detail::without_trailing_period(body);
          std::string best_key;
          size_t key_at = 0u;
          for (const auto& key : valid_keys) {
            size_t cand_at = 0u;
            if (key.size() > best_key.size() && detail::key_suffix(clean_body, key, cand_at)) {
              best_key = key;
              key_at = cand_at;
            }
          }
          if (!best_key.empty()) {
            const std::string left = detail::strip_delimiter(clean_body.substr(0u, key_at));
            if (detail::fallback_text(left) || detail::has_delimiter(clean_body.substr(0u, key_at))) {
              add_rule(numbered.parsed, left, best_key);
            }
          }
        }
      }
    }
    if (nl == std::string_view::npos) break;
    line_at = nl + 1u;
  }
  if (numbered.saw && !numbered.parsed.empty()) {
    return numbered.parsed;
  }

  // Semicolon prose: `when/if condition, key; ...; otherwise key`.
  FormatResult sentence;
  const std::string low_ask = detail::lower_copy(ask);
  size_t start = 0u;
  while (start < low_ask.size() &&
         !detail::starts_word(std::string_view(low_ask).substr(start), "when") &&
         !detail::starts_word(std::string_view(low_ask).substr(start), "if")) {
    ++start;
  }
  if (start < low_ask.size() && low_ask.find(';', start) != std::string_view::npos) {
    sentence.saw = true;
    size_t segment_at = start;
    bool first = true;
    while (segment_at <= ask.size()) {
      const size_t semi = ask.find(';', segment_at);
      const size_t end = semi == std::string_view::npos ? ask.size() : semi;
      std::string segment = detail::without_trailing_period(ask.substr(segment_at, end - segment_at));
      if (!segment.empty()) {
        size_t key_at = 0u;
        std::string best_key;
        for (const auto& key : valid_keys) {
          size_t candidate_at = 0u;
          if (key.size() > best_key.size() && detail::key_suffix(segment, key, candidate_at)) {
            best_key = key;
            key_at = candidate_at;
          }
        }
        if (!best_key.empty()) {
          const std::string left = detail::strip_delimiter(segment.substr(0u, key_at));
          if (detail::fallback_text(left)) {
            if (valid_keys.count(best_key)) sentence.parsed.otherwise_key = best_key;
          } else {
            const bool has_intro = detail::starts_word(detail::lower_copy(left), "when") ||
                                   detail::starts_word(detail::lower_copy(left), "if");
            const bool has_delimiter = detail::has_delimiter(segment.substr(0u, key_at));
            if (has_delimiter && (!first || has_intro)) {
              add_rule(sentence.parsed, detail::strip_rule_intro(left), best_key);
            }
          }
        }
      }
      first = false;
      if (semi == std::string_view::npos) break;
      segment_at = semi + 1u;
    }
  }
  if (sentence.saw && !sentence.parsed.empty()) {
    return sentence.parsed;
  }

  // Multi-line or period-separated prose rules (`If cond, key. When cond2, key2. Otherwise key3.`
  // or `key: when cond.`).
  FormatResult prose;
  size_t seg_start = 0u;
  auto process_prose_seg = [&](std::string_view raw_seg) {
    const std::string segment = detail::without_trailing_period(raw_seg);
    if (segment.empty()) return;
    // Key-first line/sentence (`key: when ...` / `key — if ...`).
    for (const auto& key : valid_keys) {
      size_t after_delim = 0u;
      if (detail::key_prefix(segment, key, after_delim)) {
        add_rule(prose.parsed, segment.substr(after_delim), key);
        return;
      }
    }
    std::string best_key;
    size_t key_at = 0u;
    for (const auto& key : valid_keys) {
      size_t cand_at = 0u;
      if (key.size() > best_key.size() && detail::key_suffix(segment, key, cand_at)) {
        best_key = key;
        key_at = cand_at;
      }
    }
    if (best_key.empty()) return;
    const std::string left = detail::strip_delimiter(segment.substr(0u, key_at));
    if (detail::fallback_text(left)) {
      prose.parsed.otherwise_key = best_key;
      return;
    }
    const std::string low_left = detail::lower_copy(left);
    const bool has_intro = detail::starts_word(low_left, "when") ||
                           detail::starts_word(low_left, "if");
    if (has_intro && detail::has_delimiter(segment.substr(0u, key_at))) {
      add_rule(prose.parsed, detail::strip_rule_intro(left), best_key);
    }
  };
  for (size_t i = 0u; i < ask.size(); ++i) {
    const char ch = ask[i];
    if (ch == '\n' || ch == '\r') {
      process_prose_seg(ask.substr(seg_start, i - seg_start));
      seg_start = i + 1u;
      continue;
    }
    if (ch == '.' || ch == '!' || ch == '?') {
      if (ch == '.' && i + 1u < ask.size() &&
          std::isdigit(static_cast<unsigned char>(ask[i + 1u]))) {
        continue;
      }
      process_prose_seg(ask.substr(seg_start, i - seg_start));
      seg_start = i + 1u;
    }
  }
  process_prose_seg(ask.substr(seg_start));
  if (!prose.parsed.empty()) {
    return prose.parsed;
  }
  return {};
}

[[nodiscard]] inline ParsedRules parse_ordered_rules_with_options(
    std::string_view ask, const Options& options) {
  std::unordered_set<std::string> valid_keys;
  for (const auto& o : options) valid_keys.insert(o.first);
  ParsedRules parsed = parse_ordered_rules(ask, valid_keys);
  if (!parsed.empty()) return parsed;

  // Fallback: rules written directly in option descriptions (`criteria[key] = description`).
  // Require at least one numeric bound and at least two explicit conditional/numeric
  // descriptions so plain label glosses (`{"low": "low", "full": "full"}`) pass through untouched.
  ParsedRules from_opts;
  size_t numeric_desc_count = 0u;
  size_t cond_desc_count = 0u;
  for (const auto& [key, desc] : options) {
    const std::string clean = detail::without_trailing_period(desc);
    if (clean.empty() || clean == key) continue;
    const std::string low = detail::lower_copy(clean);
    if (detail::fallback_text(low) || detail::contains_word(low, "otherwise") ||
        detail::contains_phrase(low, "none of the above") ||
        detail::contains_phrase(low, "nothing above")) {
      from_opts.otherwise_key = key;
    } else {
      const bool has_intro = detail::starts_word(low, "when") || detail::starts_word(low, "if");
      const bool has_num = detail::has_digit(clean);
      if (has_intro || has_num) ++cond_desc_count;
      if (has_num) ++numeric_desc_count;
      from_opts.rules.emplace_back(detail::strip_rule_intro(clean), key);
    }
  }
  if (from_opts.empty() || numeric_desc_count == 0u || cond_desc_count < 2u) {
    return {};
  }
  return from_opts;
}

[[nodiscard]] inline std::optional<NumericBound> parse_numeric_bound(std::string_view cond) {
  struct Phrase {
    std::string_view text;
    CmpOp op;
  };
  constexpr Phrase phrases[] = {
      {std::string_view("less than"), CmpOp::Lt},
      {std::string_view("lower than"), CmpOp::Lt},
      {std::string_view("fewer than"), CmpOp::Lt},
      {std::string_view("shorter than"), CmpOp::Lt},
      {std::string_view("colder than"), CmpOp::Lt},
      {std::string_view("cooler than"), CmpOp::Lt},
      {std::string_view("drier than"), CmpOp::Lt},
      {std::string_view("at most"), CmpOp::Le},
      {std::string_view("no more than"), CmpOp::Le},
      {std::string_view("under"), CmpOp::Lt},
      {std::string_view("below"), CmpOp::Lt},
      {std::string_view("more than"), CmpOp::Gt},
      {std::string_view("greater than"), CmpOp::Gt},
      {std::string_view("higher than"), CmpOp::Gt},
      {std::string_view("hotter than"), CmpOp::Gt},
      {std::string_view("warmer than"), CmpOp::Gt},
      {std::string_view("longer than"), CmpOp::Gt},
      {std::string_view("taller than"), CmpOp::Gt},
      {std::string_view("larger than"), CmpOp::Gt},
      {std::string_view("older than"), CmpOp::Gt},
      {std::string_view("at least"), CmpOp::Ge},
      {std::string_view("no less than"), CmpOp::Ge},
      {std::string_view("exceeds"), CmpOp::Gt},
      {std::string_view("exceeded"), CmpOp::Gt},
      {std::string_view("passed"), CmpOp::Gt},
      {std::string_view("above"), CmpOp::Gt},
      {std::string_view("over"), CmpOp::Gt},
      {std::string_view("beyond"), CmpOp::Gt},
  };

  const std::string low = detail::lower_copy(cond);
  const auto tokens = detail::scan_number_tokens(cond);
  for (const auto& token : tokens) {
    bool found = false;
    size_t best_end = 0u;
    CmpOp best_op = CmpOp::Gt;
    for (const auto& phrase : phrases) {
      size_t at = 0u;
      while ((at = low.find(phrase.text, at)) != std::string_view::npos) {
        const size_t end = at + phrase.text.size();
        const bool left = at == 0u || detail::word_boundary(low[at - 1u]);
        const bool right = end == low.size() || detail::word_boundary(low[end]);
        if (left && right && end <= token.begin && (!found || end > best_end)) {
          found = true;
          best_end = end;
          best_op = phrase.op;
        }
        ++at;
      }
    }
    for (size_t at = 0u; at < token.begin; ++at) {
      if (low[at] != '<' && low[at] != '>') continue;
      const bool eq = (at + 1u < low.size() && low[at + 1u] == '=');
      const size_t end = at + (eq ? 2u : 1u);
      if (end <= token.begin && (!found || end > best_end)) {
        found = true;
        best_end = end;
        if (low[at] == '<') best_op = eq ? CmpOp::Le : CmpOp::Lt;
        else best_op = eq ? CmpOp::Ge : CmpOp::Gt;
      }
    }
    if (!found) continue;

    NumericBound bound;
    bound.op = best_op;
    bound.is_pct = token.percent;
    bound.thr = bound.is_pct ? detail::times_hundredth(token.value) : token.value;

    const bool is_fraction_pct =
        bound.is_pct &&
        (detail::contains_word(low, "left") || detail::contains_word(low, "remaining") ||
         detail::contains_word(low, "full") || detail::contains_phrase(low, "of the") ||
         detail::contains_phrase(low, "of what") || detail::contains_phrase(low, "of this") ||
         detail::contains_phrase(low, "of all") || detail::contains_word(low, "share"));

    const std::string_view post_num = std::string_view(low).substr(token.end);
    const bool num_more_delta = detail::starts_word(detail::trim_copy(post_num), "more");
    bool level_than_num = false;
    for (std::string_view cmp_adj :
         {std::string_view("hotter than"), std::string_view("colder than"),
          std::string_view("cooler than"), std::string_view("warmer than"),
          std::string_view("higher than"), std::string_view("lower than"),
          std::string_view("longer than"), std::string_view("shorter than"),
          std::string_view("older than"), std::string_view("larger than"),
          std::string_view("taller than")}) {
      const size_t pos = low.find(cmp_adj);
      if (pos != std::string::npos && pos + cmp_adj.size() == best_end) {
        level_than_num = true;
        break;
      }
    }
    const bool rise = detail::contains_word(low, "climbed") ||
                      detail::contains_word(low, "climb") ||
                      detail::contains_word(low, "rose") ||
                      detail::contains_word(low, "risen") ||
                      detail::contains_word(low, "rise") ||
                      detail::contains_word(low, "rises") ||
                      detail::contains_word(low, "rising") ||
                      detail::contains_word(low, "increased") ||
                      detail::contains_word(low, "increase") ||
                      detail::contains_word(low, "increases") ||
                      detail::contains_word(low, "grew") ||
                      detail::contains_word(low, "grown") ||
                      detail::contains_word(low, "grows") ||
                      detail::contains_word(low, "warmed") ||
                      detail::contains_word(low, "warms") ||
                      (!level_than_num && detail::contains_word(low, "warmer")) ||
                      (!level_than_num && detail::contains_word(low, "hotter")) ||
                      detail::contains_word(low, "heated") ||
                      detail::contains_word(low, "heats") ||
                      detail::contains_word(low, "spread") ||
                      detail::contains_word(low, "gained") ||
                      num_more_delta;
    const bool fall = detail::contains_word(low, "cooled") ||
                      detail::contains_word(low, "cool") ||
                      (!level_than_num && detail::contains_word(low, "cooler")) ||
                      (!level_than_num && detail::contains_word(low, "colder")) ||
                      detail::contains_word(low, "fell") ||
                      detail::contains_word(low, "fallen") ||
                      detail::contains_word(low, "fall") ||
                      detail::contains_word(low, "falls") ||
                      detail::contains_word(low, "falling") ||
                      detail::contains_word(low, "dropped") ||
                      detail::contains_word(low, "drop") ||
                      detail::contains_word(low, "drops") ||
                      detail::contains_word(low, "declined") ||
                      detail::contains_word(low, "decline") ||
                      detail::contains_word(low, "declines") ||
                      detail::contains_word(low, "decreased") ||
                      detail::contains_word(low, "decrease") ||
                      detail::contains_word(low, "decreases") ||
                      detail::contains_word(low, "lost") ||
                      (!level_than_num && detail::contains_word(low, "drier"));
    bound.is_delta = !is_fraction_pct && !level_than_num &&
                     (rise || fall || detail::contains_word(low, "delta") ||
                      detail::contains_word(low, "difference") ||
                      detail::contains_word(low, "changed") ||
                      detail::contains_word(low, "change") ||
                      detail::contains_word(low, "moved") ||
                      detail::contains_word(low, "shifted") ||
                      detail::contains_word(low, "since") ||
                      detail::contains_word(low, "by"));
    bound.is_rise = rise && !fall;
    return bound;
  }
  return std::nullopt;
}

[[nodiscard]] inline std::vector<std::string> split_numeric_sentences(std::string_view state) {
  std::vector<std::string> out;
  size_t start = 0u;
  auto flush = [&](size_t end) {
    const std::string piece = detail::trim_copy(state.substr(start, end - start));
    if (detail::has_digit(piece)) out.push_back(piece);
  };
  for (size_t i = 0u; i < state.size(); ++i) {
    const char ch = state[i];
    if (ch == '\n' || ch == '\r') {
      flush(i);
      start = i + 1u;
      continue;
    }
    if (ch != '.' && ch != '!' && ch != '?') continue;
    if (ch == '.' && i + 1u < state.size() &&
        std::isdigit(static_cast<unsigned char>(state[i + 1u])) &&
        (i == 0u || std::isdigit(static_cast<unsigned char>(state[i - 1u])) ||
         !std::isalnum(static_cast<unsigned char>(state[i - 1u])))) {
      continue;  // a decimal point, not a sentence boundary
    }
    flush(i + 1u);
    start = i + 1u;
  }
  flush(state.size());
  return out;
}

[[nodiscard]] inline std::vector<ExactRational> extract_sentence_numbers(std::string_view sent) {
  std::vector<ExactRational> out;
  for (const auto& token : detail::scan_number_tokens(sent)) out.push_back(token.value);
  return out;
}

[[nodiscard]] inline bool detect_from_before_order(std::string_view sent) {
  const auto tokens = detail::scan_number_tokens(sent);
  if (tokens.size() < 2u) return false;
  const std::string low = detail::lower_copy(sent);
  const std::string before_second = detail::trim_copy(
      std::string_view(low).substr(0u, tokens[1u].begin));
  if (detail::ends_word(before_second, "from") ||
      detail::ends_word(before_second, "than")) {
    return true;
  }
  // Only treat trailing "yesterday" AFTER the second number (e.g. "1.4 C, 2.8 C yesterday")
  // as marking the second number earlier — never match "79 last evening and stands at 69"!
  const std::string_view after_second = std::string_view(low).substr(tokens[1u].end);
  if (detail::contains_word(after_second, "yesterday") ||
      detail::contains_phrase(after_second, "last evening")) {
    return true;
  }
  return false;
}

[[nodiscard]] inline Decision run_unknown_trade_tree(
    std::string_view state, std::string_view ask, const Options& options,
    const EvalChoiceFn& eval_choice_fn) {
  const ParsedRules parsed = parse_ordered_rules_with_options(ask, options);
  if (parsed.empty()) return {};

  auto fallback = [&](const Rule& rule, std::string_view choice_state) -> std::optional<Decision> {
    const Choice choice = detail::yes_no_choice(eval_choice_fn, choice_state, rule.first);
    if (choice.first == "yes" || choice.first == "true") {
      return Decision{rule.second, std::min(choice.second, 0.70)};
    }
    return std::nullopt;
  };

  for (const auto& rule : parsed.rules) {
    const auto bound = parse_numeric_bound(rule.first);
    if (!bound) {
      const Choice choice = detail::yes_no_choice(eval_choice_fn, state, rule.first);
      if (choice.first == "yes" || choice.first == "true") {
        return Decision{rule.second, choice.second};
      }
      continue;
    }

    const auto sentences = split_numeric_sentences(state);
    std::string selected;
    double bind_conf = 0.99;
    if (sentences.size() == 1u) {
      selected = sentences.front();
    } else if (sentences.size() > 1u) {
      if (!eval_choice_fn) {
        if (const auto choice = fallback(rule, state)) return *choice;
        continue;
      }
      Options sentence_opts;
      for (size_t i = 0u; i < sentences.size(); ++i) {
        sentence_opts.emplace_back(std::to_string(i), sentences[i]);
      }
      const std::string bind_ask =
          "Which single sentence from the text provides the number(s) needed to check this rule: \"" +
          rule.first + "\"?";
      const Choice choice = eval_choice_fn(state, bind_ask, sentence_opts);
      bool bound_sentence = false;
      for (size_t i = 0u; i < sentences.size(); ++i) {
        if (choice.first == std::to_string(i) ||
            choice.first == "sentence_" + std::to_string(i) ||
            choice.first == sentences[i]) {
          selected = sentences[i];
          bind_conf = choice.second;
          bound_sentence = true;
          break;
        }
      }
      if (!bound_sentence) {
        if (const auto choice = fallback(rule, state)) return *choice;
        continue;
      }
    } else {
      if (const auto choice = fallback(rule, state)) return *choice;
      continue;
    }

    const auto tokens = detail::scan_number_tokens(selected);
    if (tokens.size() == 1u && !bound->is_delta) {
      const ExactRational value = detail::evaluation_number(tokens[0], bound->is_pct);
      if (detail::compare_exact(value, bound->op, bound->thr)) {
        return Decision{rule.second, sentences.size() == 1u ? 1.0 : bind_conf};
      }
      continue;
    }

    if (tokens.size() == 2u && bound->is_delta) {
      bool first_to_second = false;
      double dir_conf = bind_conf;
      if (detect_from_before_order(selected)) {
        first_to_second = false;  // second number is the explicit earlier value
      } else {
        if (!eval_choice_fn) {
          if (const auto choice = fallback(rule, selected)) return *choice;
          continue;
        }
        const std::string n0 = detail::format_rational_clean(tokens[0].value);
        const std::string n1 = detail::format_rational_clean(tokens[1].value);
        const std::string dir_ask =
            "In this sentence, which number was the EARLIER/STARTING reading and which number is the CURRENT/NOW reading?\nSentence: " +
            selected;
        const Options direction_opts = {
            {"first_to_second", n0 + " came earlier (before), and " + n1 + " is current (now)."},
            {"second_to_first", n1 + " came earlier (before), and " + n0 + " is current (now)."}};
        const Choice choice = eval_choice_fn(selected, dir_ask, direction_opts);
        if (choice.first == "first_to_second") {
          first_to_second = true;
          dir_conf = std::min(dir_conf, choice.second);
        } else if (choice.first == "second_to_first") {
          first_to_second = false;
          dir_conf = std::min(dir_conf, choice.second);
        } else {
          if (const auto fallback_choice = fallback(rule, selected)) return *fallback_choice;
          continue;
        }
      }
      const detail::NumberToken& earlier = first_to_second ? tokens[0] : tokens[1];
      const detail::NumberToken& later = first_to_second ? tokens[1] : tokens[0];
      const bool both_pct = earlier.percent && later.percent;
      ExactRational magnitude;
      if (bound->is_pct && !both_pct && earlier.value > ExactRational(0, 1)) {
        const ExactRational signed_rel = (later.value - earlier.value) / earlier.value;
        if (bound->is_rise) {
          if (signed_rel <= ExactRational(0, 1)) continue;
          magnitude = signed_rel;
        } else {
          if (signed_rel >= ExactRational(0, 1)) continue;
          magnitude = ExactRational(0, 1) - signed_rel;
        }
      } else {
        const ExactRational before = detail::evaluation_number(
            earlier, bound->is_pct, later.percent || earlier.percent);
        const ExactRational now = detail::evaluation_number(
            later, bound->is_pct, earlier.percent || later.percent);
        const ExactRational signed_delta = now - before;
        if (bound->is_rise) {
          if (signed_delta <= ExactRational(0, 1)) continue;
          magnitude = signed_delta;
        } else {
          if (signed_delta >= ExactRational(0, 1)) continue;
          magnitude = ExactRational(0, 1) - signed_delta;
        }
      }
      if (detail::compare_exact(magnitude, bound->op, bound->thr)) {
        return Decision{rule.second, dir_conf};
      }
      continue;
    }

    if (tokens.size() == 2u && bound->is_pct) {
      if (!eval_choice_fn) {
        if (const auto choice = fallback(rule, selected)) return *choice;
        continue;
      }
      const bool both_percent = tokens[0].percent && tokens[1].percent;
      const ExactRational part_min =
          tokens[0].value <= tokens[1].value ? tokens[0].value : tokens[1].value;
      const ExactRational whole_max =
          tokens[0].value <= tokens[1].value ? tokens[1].value : tokens[0].value;
      const std::string p_str = detail::format_rational_clean(part_min);
      const std::string w_str = detail::format_rational_clean(whole_max);
      const std::string ratio_ask =
          "To check the rule \"" + rule.first +
          "\", does the rule measure the stated amount (" + p_str + " out of " + w_str +
          ") directly, or what is LEFT OVER (" + w_str + " minus " + p_str + ", out of " +
          w_str + ")?";
      const Options ratio_opts = {
          {"stated", "The stated amount directly (" + p_str + " out of " + w_str + ")."},
          {"leftover", "What is left over / remaining (" + w_str + " minus " + p_str +
                           ", out of " + w_str + ")."}};
      const Choice choice = eval_choice_fn(selected, ratio_ask, ratio_opts);
      if (choice.first != "stated" && choice.first != "leftover") {
        if (const auto fallback_choice = fallback(rule, selected)) return *fallback_choice;
        continue;
      }
      const double ratio_conf = std::min(bind_conf, choice.second);
      ExactRational value;
      if (both_percent) {
        const ExactRational first = detail::evaluation_number(tokens[0], true, true);
        const ExactRational second = detail::evaluation_number(tokens[1], true, true);
        value = choice.first == "stated" ? first : second;
      } else {
        const std::string low = detail::lower_copy(selected);
        const bool parts = !detail::total_word(low) &&
                           (detail::parts_word(low) ||
                            tokens[0].value + tokens[1].value == ExactRational(100, 1));
        if (parts) {
          const ExactRational total = tokens[0].value + tokens[1].value;
          if (total <= ExactRational(0, 1)) {
            if (const auto fallback_choice = fallback(rule, selected)) return *fallback_choice;
            continue;
          }
          value = choice.first == "stated" ? tokens[0].value / total : tokens[1].value / total;
        } else {
          // Whole is always the larger positive quantity (never invert "Of 300 ..., 204 used"!).
          if (whole_max <= ExactRational(0, 1) || part_min < ExactRational(0, 1)) {
            if (const auto fallback_choice = fallback(rule, selected)) return *fallback_choice;
            continue;
          }
          value = choice.first == "stated" ? part_min / whole_max
                                           : (whole_max - part_min) / whole_max;
        }
      }
      if (detail::compare_exact(value, bound->op, bound->thr)) {
        return Decision{rule.second, ratio_conf};
      }
      continue;
    }

    // A missing number, an unsupported arity, or an unclear delta is never
    // promoted to a certain answer.  The model may resolve it only at <= 0.70.
    if (const auto choice = fallback(rule, selected)) return *choice;
  }
  const std::string final_key =
      !parsed.otherwise_key.empty() ? parsed.otherwise_key
                                    : (options.empty() ? std::string{} : options.back().first);
  return Decision{final_key, 0.95};
}

}  // namespace kps::serve::dory2_unknown_graph
