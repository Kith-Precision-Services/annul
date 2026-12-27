// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Wave-2 zero-init birth-identity architectural upgrades for Tetractys Nano (Gemma-4-E2B),
// matching `incubator/src/nano/wave2.rs` byte-for-byte:
//   1. `choice_span.v1`: per-option joint span scoring head over KV-shared upper tail hidden states.
//   2. `xval_num.v1`: continuous scalar numeric embeddings added right after `tok_emb`.

#pragma once

#include "kps/keel/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kps::keel::gemma4 {

inline constexpr int32_t kChoiceSpanRank = 256;
inline constexpr int32_t kChoiceSpanXoptHeads = 4;
inline constexpr double kChoiceSpanXoptRmsEps = 1e-6;
inline constexpr size_t kChoiceSpanS15MaxThoughtTokens = 128u;
inline constexpr int32_t kKvUnshareDefaultRank = 64;
inline constexpr int32_t kXvalNumFeats = 4;
inline constexpr char kXvalSpecialSentinel = '\x01';
inline constexpr size_t kLegacyChoiceOptions = 26u;
inline constexpr size_t kMaxChoiceOptions = 64u;
inline constexpr std::string_view kChoiceOptionLabels =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789@#";

[[nodiscard]] inline char choice_option_label(size_t idx) noexcept {
  return kChoiceOptionLabels[idx];
}

struct Gemma4ChoiceSpan {
  uint32_t start = 0u;
  uint32_t end = 0u;
};

struct ChoiceSpanWeights {
  bool active = false;
  int32_t rank = kChoiceSpanRank;
  std::vector<float> w_u;      // [rank, hidden_size]
  std::vector<float> w_v;      // [rank, hidden_size]
  std::vector<float> w_unary;  // [hidden_size]
  float g_span = 0.0f;         // zero at birth -> exact identity
  // Optional `choice_span.v2` permutation-equivariant KxK cross-option attention block.
  bool xopt_active = false;
  std::vector<float> xopt_wq;   // [rank, rank]
  std::vector<float> xopt_wk;   // [rank, rank]
  std::vector<float> xopt_wv;   // [rank, rank]
  std::vector<float> xopt_wo;   // [rank, rank]
  std::vector<float> xopt_out;  // [rank]
  float g_xopt = 0.0f;          // zero at birth -> exact 0.00e+00 identity
  // Optional `choice_span.v3` joint equivariant `[Options + S1.5 Thought Clauses]` cross-attention.
  bool s15_active = false;
  std::vector<float> w_v_s15;    // [rank, hidden_size]
  std::vector<float> s15_qkv;    // [3 * rank, rank] (rows 0..R = Q, R..2R = K, 2R..3R = V)
  std::vector<float> s15_out;    // [rank, rank]
  std::vector<float> s15_score;  // [rank]
  float g_s15_span = 0.0f;       // zero at birth -> exact 0.00e+00 identity
};

struct XvalNumWeights {
  bool active = false;
  std::vector<float> w_proj;   // [4, hidden_size] (zero at birth -> exact identity)
};

namespace wave2_detail {

inline bool is_ascii_alnum_or_underscore(unsigned char c) noexcept {
  return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') ||
         (c >= 'a' && c <= 'z') || c == '_';
}

inline bool is_ascii_digit(unsigned char c) noexcept {
  return c >= '0' && c <= '9';
}

inline bool is_special_piece_marker(std::string_view p) noexcept {
  return p == "<bos>" || p == "<eos>" || p == "<pad>" || p == "<unk>" ||
         p == "<|turn>" || p == "<turn|>" || p == "<|image|>" || p == "<|audio|>" ||
         p == "<start_of_turn>" || p == "<end_of_turn>";
}

inline double sign_f64(double x) noexcept {
  if (x > 0.0) return 1.0;
  if (x < 0.0) return -1.0;
  return 0.0;
}

// Howard Hinnant's exact civil-to-days algorithm with strict Gregorian calendar validation.
inline std::optional<int64_t> days_from_civil(int64_t y, uint32_t m, uint32_t d) noexcept {
  if (y < 1 || y > 9999 || m < 1u || m > 12u) return std::nullopt;
  const bool is_leap = (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
  uint32_t max_d = 31u;
  if (m == 4u || m == 6u || m == 9u || m == 11u) {
    max_d = 30u;
  } else if (m == 2u) {
    max_d = is_leap ? 29u : 28u;
  }
  if (d < 1u || d > max_d) return std::nullopt;
  const int64_t y_adj = y - (m <= 2u ? 1 : 0);
  const int64_t era = (y_adj >= 0 ? y_adj : y_adj - 399) / 400;
  const uint64_t yoe = static_cast<uint64_t>(y_adj - era * 400);
  const uint64_t m_adj = static_cast<uint64_t>(m > 2u ? m - 3u : m + 9u);
  const uint64_t doy = (153u * m_adj + 2u) / 5u + static_cast<uint64_t>(d) - 1u;
  const uint64_t doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
  return era * 146097 + static_cast<int64_t>(doe) - 719468;
}

inline std::optional<uint32_t> parse_u32_digits(std::string_view s, size_t pos,
                                                size_t count) noexcept {
  if (pos + count > s.size()) return std::nullopt;
  uint32_t val = 0u;
  for (size_t i = 0u; i < count; ++i) {
    const unsigned char c = static_cast<unsigned char>(s[pos + i]);
    if (c < '0' || c > '9') return std::nullopt;
    val = val * 10u + static_cast<uint32_t>(c - '0');
  }
  return val;
}

inline bool looks_like_date_prefix(std::string_view s, size_t pos) noexcept {
  if (pos + 10u > s.size()) return false;
  auto is_d = [&](size_t idx) noexcept {
    const unsigned char c = static_cast<unsigned char>(s[idx]);
    return c >= '0' && c <= '9';
  };
  return is_d(pos) && is_d(pos + 1u) && is_d(pos + 2u) && is_d(pos + 3u) &&
         s[pos + 4u] == '-' && is_d(pos + 5u) && is_d(pos + 6u) && s[pos + 7u] == '-' &&
         is_d(pos + 8u) && is_d(pos + 9u) && (pos + 10u == s.size() || !is_d(pos + 10u));
}

inline std::optional<int64_t> parse_hhmm(std::string_view s, size_t& p) noexcept {
  const size_t h0 = p;
  while (p < s.size() && is_ascii_digit(static_cast<unsigned char>(s[p]))) ++p;
  const size_t hlen = p - h0;
  if (hlen < 1u || hlen > 2u || p >= s.size() || s[p] != ':') return std::nullopt;
  const auto hh = parse_u32_digits(s, h0, hlen);
  ++p;
  const auto mm = parse_u32_digits(s, p, 2u);
  if (!hh || !mm) return std::nullopt;
  p += 2u;
  if (p < s.size() && is_ascii_digit(static_cast<unsigned char>(s[p]))) {
    return std::nullopt;
  }
  if (*hh > 23u || *mm > 59u) return std::nullopt;
  return static_cast<int64_t>(*hh) * 60 + static_cast<int64_t>(*mm);
}

}  // namespace wave2_detail

// Normalize leading GPT-2 `Ġ` or SentencePiece `▁` to ASCII space (matches Rust `wave2.rs`).
[[nodiscard]] inline std::string normalize_piece_for_scan(std::string_view piece) {
  if (piece.size() >= 2u && static_cast<unsigned char>(piece[0]) == 0xC4u &&
      static_cast<unsigned char>(piece[1]) == 0xA0u) {
    std::string out;
    out.reserve(1u + piece.size() - 2u);
    out.push_back(' ');
    out.append(piece.substr(2u));
    return out;
  }
  if (piece.size() >= 3u && static_cast<unsigned char>(piece[0]) == 0xE2u &&
      static_cast<unsigned char>(piece[1]) == 0x96u &&
      static_cast<unsigned char>(piece[2]) == 0x81u) {
    std::string out;
    out.reserve(1u + piece.size() - 3u);
    out.push_back(' ');
    out.append(piece.substr(3u));
    return out;
  }
  return std::string(piece);
}

// Build concatenated normalized text and per-token `(byte_start, byte_end)` ranges.
inline void build_concat_and_token_ranges(
    const std::vector<std::pair<bool, std::string>>& pieces,
    std::string& out_concat,
    std::vector<std::pair<size_t, size_t>>& out_ranges) {
  out_concat.clear();
  out_ranges.clear();
  out_ranges.reserve(pieces.size());
  for (const auto& [is_special, raw] : pieces) {
    if (is_special || raw.empty() || wave2_detail::is_special_piece_marker(raw)) {
      out_concat.push_back(kXvalSpecialSentinel);
      out_ranges.emplace_back(0u, 0u);
      continue;
    }
    const std::string norm = normalize_piece_for_scan(raw);
    const size_t start = out_concat.size();
    out_concat.append(norm);
    const size_t end = out_concat.size();
    out_ranges.emplace_back(start, end);
  }
}

struct NumericSpan {
  size_t start = 0u;
  size_t end = 0u;
  double value = 0.0;
};

// Return true if `low` is a clean attached unit suffix allowed right after a numeric literal
// in `scan_numeric_spans` (`212ms`, `48h`, `14d`, `10k`, `2.5x`, `50MB`, `1.5GB`, etc.).
inline bool is_clean_attached_unit_suffix(std::string_view low) noexcept {
  static constexpr std::string_view kSuffixes[] = {
      "ms", "msec", "msecs", "s",  "sec", "secs", "min", "mins", "h",   "hr",
      "hrs", "d",   "day",   "days", "w", "wk",   "wks", "mo",   "yr",  "yrs",
      "b",  "kb",   "kib",   "mb", "mib", "gb",   "gib", "tb",   "tib", "k",
      "m",  "x",    "pp",    "bps", "pct",
  };
  for (const auto s : kSuffixes) {
    if (low == s) return true;
  }
  return false;
}

// Scan an integer digit run starting at `d0`, consuming strict thousands separators (`,DDD`
// not followed by another digit, only when the leading group has 1..=3 digits).
inline std::pair<size_t, bool> scan_digits_with_commas(std::string_view s, size_t d0) noexcept {
  const size_t n = s.size();
  size_t j = d0;
  while (j < n && wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[j]))) {
    ++j;
  }
  const size_t first_len = j - d0;
  bool has_comma = false;
  if (first_len >= 1u && first_len <= 3u) {
    while (j + 4u <= n && s[j] == ',' &&
           wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[j + 1u])) &&
           wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[j + 2u])) &&
           wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[j + 3u])) &&
           (j + 4u >= n ||
            !wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[j + 4u])))) {
      has_comma = true;
      j += 4u;
    }
  }
  return {j, has_comma};
}

inline bool parse_f64_strip_commas(std::string_view slice, bool has_comma, double& out) {
  std::string buf;
  if (!has_comma) {
    buf.assign(slice);
  } else {
    buf.reserve(slice.size());
    for (char c : slice) {
      if (c != ',') buf.push_back(c);
    }
  }
  char* parse_end = nullptr;
  const double v = std::strtod(buf.c_str(), &parse_end);
  if (parse_end != buf.c_str() + buf.size() || !std::isfinite(v)) return false;
  out = v;
  return true;
}

inline std::string ascii_lower_w2(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a')
                                         : static_cast<char>(c));
  }
  return out;
}

// Pure ASCII deterministic numeric scanner matching Rust `wave2.rs::scan_numeric_spans`.
[[nodiscard]] inline std::vector<NumericSpan> scan_numeric_spans(std::string_view text) {
  const size_t n = text.size();
  std::vector<NumericSpan> out;
  size_t i = 0u;

  while (i < n) {
    const size_t start = i;
    const unsigned char ch = static_cast<unsigned char>(text[i]);
    size_t d0 = i;
    if (ch == '-') {
      if (i + 1u >= n ||
          !wave2_detail::is_ascii_digit(static_cast<unsigned char>(text[i + 1u]))) {
        ++i;
        continue;
      }
      if (start > 0u) {
        const unsigned char prev = static_cast<unsigned char>(text[start - 1u]);
        if (wave2_detail::is_ascii_alnum_or_underscore(prev) || prev == '.' || prev == ')') {
          ++i;
          continue;
        }
      }
      d0 = i + 1u;
    } else if (wave2_detail::is_ascii_digit(ch)) {
      if (start > 0u) {
        const unsigned char prev = static_cast<unsigned char>(text[start - 1u]);
        if (wave2_detail::is_ascii_alnum_or_underscore(prev) || prev == '.') {
          ++i;
          continue;
        }
        if (prev == '-' && start >= 2u &&
            wave2_detail::is_ascii_alnum_or_underscore(
                static_cast<unsigned char>(text[start - 2u]))) {
          ++i;
          continue;
        }
      }
      d0 = i;
    } else {
      ++i;
      continue;
    }

    auto [j, has_comma] = scan_digits_with_commas(text, d0);
    if (j < n && text[j] == '.' && j + 1u < n &&
        wave2_detail::is_ascii_digit(static_cast<unsigned char>(text[j + 1u]))) {
      ++j;
      while (j < n && wave2_detail::is_ascii_digit(static_cast<unsigned char>(text[j]))) {
        ++j;
      }
    }
    const size_t end = j;

    bool ok_right = true;
    size_t advance_to = end;
    if (end < n) {
      const unsigned char nxt = static_cast<unsigned char>(text[end]);
      if (nxt == '_') {
        ok_right = false;
      } else if (nxt == '.' && end + 1u < n &&
                 wave2_detail::is_ascii_digit(static_cast<unsigned char>(text[end + 1u]))) {
        ok_right = false;
      } else if ((nxt >= 'A' && nxt <= 'Z') || (nxt >= 'a' && nxt <= 'z')) {
        size_t u_end = end;
        while (u_end < n) {
          const unsigned char uc = static_cast<unsigned char>(text[u_end]);
          if ((uc >= 'A' && uc <= 'Z') || (uc >= 'a' && uc <= 'z')) ++u_end;
          else break;
        }
        const std::string u_low = ascii_lower_w2(text.substr(end, u_end - end));
        const bool boundary_ok =
            u_end >= n ||
            !wave2_detail::is_ascii_alnum_or_underscore(static_cast<unsigned char>(text[u_end]));
        if (boundary_ok && is_clean_attached_unit_suffix(u_low)) {
          advance_to = u_end;
        } else {
          ok_right = false;
          advance_to = u_end;
        }
      }
    }
    if (ok_right && end > start && (end - start) <= 64u) {
      double v = 0.0;
      if (parse_f64_strip_commas(text.substr(start, end - start), has_comma, v)) {
        out.push_back({start, end, (v == 0.0) ? 0.0 : v});
      }
      i = advance_to;
    } else {
      i = std::max(advance_to, start + 1u);
    }
  }
  return out;
}

// Compute `[f0, f1, f2, f3]` per numeric span matching Rust `wave2.rs::compute_numeric_span_features`.
[[nodiscard]] inline std::vector<std::array<double, kXvalNumFeats>> compute_numeric_span_features(
    const std::vector<double>& vals) {
  const size_t m = vals.size();
  if (m == 0u) return {};
  std::vector<size_t> order(m);
  std::iota(order.begin(), order.end(), 0u);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    if (vals[a] < vals[b]) return true;
    if (vals[a] > vals[b]) return false;
    return a < b;
  });

  std::vector<double> avg_ranks(m, 0.0);
  size_t lo = 0u;
  while (lo < m) {
    size_t hi = lo + 1u;
    while (hi < m && vals[order[hi]] == vals[order[lo]]) ++hi;
    const double rank = 0.5 * static_cast<double>(lo + hi - 1u);
    for (size_t k = lo; k < hi; ++k) avg_ranks[order[k]] = rank;
    lo = hi;
  }

  const double median = (m % 2u == 1u)
                            ? vals[order[m / 2u]]
                            : 0.5 * (vals[order[m / 2u - 1u]] + vals[order[m / 2u]]);
  const double denom = (m > 1u) ? static_cast<double>(m - 1u) : 1.0;

  std::vector<std::array<double, kXvalNumFeats>> feats(m);
  for (size_t idx = 0u; idx < m; ++idx) {
    const double v = vals[idx];
    const double diff = v - median;
    feats[idx][0] = wave2_detail::sign_f64(v);
    feats[idx][1] = std::log1p(std::fabs(v)) / 10.0;
    feats[idx][2] = (m <= 1u) ? 0.0 : ((avg_ranks[idx] / denom) * 2.0 - 1.0);
    feats[idx][3] = wave2_detail::sign_f64(diff) * std::log1p(std::fabs(diff)) / 10.0;
  }
  return feats;
}

// Extract flat `[T * 4]` `f32` numeric features from `(is_special, piece)` pairs.
[[nodiscard]] inline std::vector<float> extract_xval_num_features_from_pieces(
    const std::vector<std::pair<bool, std::string>>& pieces) {
  const size_t t = pieces.size();
  std::vector<float> out(t * static_cast<size_t>(kXvalNumFeats), 0.0f);
  if (t == 0u) return out;

  std::string concat;
  std::vector<std::pair<size_t, size_t>> tok_ranges;
  build_concat_and_token_ranges(pieces, concat, tok_ranges);
  const auto spans = scan_numeric_spans(concat);
  if (spans.empty()) return out;

  std::vector<double> vals;
  vals.reserve(spans.size());
  for (const auto& sp : spans) vals.push_back(sp.value);
  const auto span_feats = compute_numeric_span_features(vals);

  for (size_t ti = 0u; ti < t; ++ti) {
    const auto [ts, te] = tok_ranges[ti];
    if (te <= ts) continue;
    std::array<double, kXvalNumFeats> acc{0.0, 0.0, 0.0, 0.0};
    size_t cnt = 0u;
    for (size_t si = 0u; si < spans.size(); ++si) {
      if (spans[si].end > ts && spans[si].start < te) {
        for (int f = 0; f < kXvalNumFeats; ++f) acc[f] += span_feats[si][f];
        ++cnt;
      } else if (spans[si].start >= te) {
        break;
      }
    }
    if (cnt > 0u) {
      const double inv = 1.0 / static_cast<double>(cnt);
      const size_t base = ti * static_cast<size_t>(kXvalNumFeats);
      for (int f = 0; f < kXvalNumFeats; ++f) {
        out[base + static_cast<size_t>(f)] = static_cast<float>(acc[f] * inv);
      }
    }
  }
  return out;
}

// Convert token IDs + optional media mask into `(is_special, raw_piece)` pairs using `TokenizerTable`.
[[nodiscard]] inline std::vector<std::pair<bool, std::string>> token_ids_to_pieces(
    const kps::keel::TokenizerTable& tok,
    const uint32_t* token_ids,
    size_t n_tokens,
    const float* const* mm_embeds = nullptr) {
  std::vector<std::pair<bool, std::string>> pieces;
  pieces.reserve(n_tokens);
  for (size_t i = 0u; i < n_tokens; ++i) {
    if (mm_embeds && mm_embeds[i] != nullptr) {
      pieces.emplace_back(true, std::string{});
      continue;
    }
    const uint64_t tid = token_ids[i];
    if (!tok.loaded || tid >= tok.tokens.size()) {
      pieces.emplace_back(true, std::string{});
      continue;
    }
    bool is_spec = false;
    if (tid < tok.token_types.size()) {
      const auto tt = static_cast<kps::keel::TokenType>(tok.token_types[static_cast<size_t>(tid)]);
      is_spec = (tt == kps::keel::TokenType::Control ||
                 tt == kps::keel::TokenType::Unused ||
                 tt == kps::keel::TokenType::UserDefined);
    }
    pieces.emplace_back(is_spec, tok.tokens[static_cast<size_t>(tid)]);
  }
  return pieces;
}

inline constexpr std::string_view kXvalTargetSplitMarker = "Now decide this input:\n";

// Target-scoped `xval_num.v1` extraction: when `explicit_target_start > 0` or the hoisted
// few-shot split marker `"Now decide this input:\n"` is present in the concatenated prompt,
// computes numeric rank/median strictly on `[target_start .. T)` and leaves prefix tokens
// `[0 .. target_start)` exact `0.0f` so worked-example numbers never warp target numeric ranks.
// On zero-shot prompts (no marker and `explicit_target_start == 0`), bit-exact identical to
// `extract_xval_num_features_from_pieces`.
[[nodiscard]] inline std::vector<float> extract_xval_num_features_from_pieces_scoped(
    const std::vector<std::pair<bool, std::string>>& pieces,
    size_t explicit_target_start = 0u) {
  const size_t t = pieces.size();
  if (t == 0u) return {};

  size_t target_start = explicit_target_start;
  if (target_start == 0u) {
    std::string concat;
    std::vector<std::pair<size_t, size_t>> tok_ranges;
    build_concat_and_token_ranges(pieces, concat, tok_ranges);
    const size_t m_pos = concat.rfind(kXvalTargetSplitMarker);
    if (m_pos == std::string::npos) {
      return extract_xval_num_features_from_pieces(pieces);
    }
    const size_t target_byte_start = m_pos + kXvalTargetSplitMarker.size();
    target_start = t;
    for (size_t ti = 0u; ti < t; ++ti) {
      if (tok_ranges[ti].second > target_byte_start) {
        target_start = ti;
        break;
      }
    }
  }
  if (target_start == 0u) {
    return extract_xval_num_features_from_pieces(pieces);
  }
  std::vector<float> out(t * static_cast<size_t>(kXvalNumFeats), 0.0f);
  if (target_start >= t) return out;
  std::vector<std::pair<bool, std::string>> target_pieces(
      pieces.begin() + static_cast<std::ptrdiff_t>(target_start), pieces.end());
  const auto sub = extract_xval_num_features_from_pieces(target_pieces);
  std::copy(sub.begin(), sub.end(),
            out.begin() + static_cast<std::ptrdiff_t>(target_start * static_cast<size_t>(kXvalNumFeats)));
  return out;
}

// Extract flat `[T * 4]` `f32` numeric features from token IDs + `TokenizerTable`
// (target-scoped whenever `"Now decide this input:\n"` or `explicit_target_start > 0` is present).
[[nodiscard]] inline std::vector<float> extract_xval_num_features_from_tokenizer(
    const kps::keel::TokenizerTable& tok,
    const uint32_t* token_ids,
    size_t n_tokens,
    const float* const* mm_embeds = nullptr,
    size_t explicit_target_start = 0u) {
  return extract_xval_num_features_from_pieces_scoped(
      token_ids_to_pieces(tok, token_ids, n_tokens, mm_embeds), explicit_target_start);
}

// Map UTF-8 byte spans inside `concat` to non-empty token spans `[start_k, end_k)`.
[[nodiscard]] inline std::vector<Gemma4ChoiceSpan> map_byte_spans_to_token_spans(
    const std::vector<std::pair<size_t, size_t>>& byte_spans,
    const std::vector<std::pair<size_t, size_t>>& tok_ranges,
    size_t n_tokens) {
  std::vector<Gemma4ChoiceSpan> out;
  out.reserve(byte_spans.size());
  if (n_tokens == 0u) {
    out.resize(byte_spans.size());
    return out;
  }
  for (const auto& [bs, be] : byte_spans) {
    bool found = false;
    size_t first = 0u;
    size_t last = 0u;
    for (size_t j = 0u; j < n_tokens; ++j) {
      const auto [ts, te] = tok_ranges[j];
      if (te > ts && te > bs && ts < be) {
        if (!found) {
          first = j;
          found = true;
        }
        last = j;
      }
    }
    if (found) {
      out.push_back({static_cast<uint32_t>(first),
                     static_cast<uint32_t>(std::min(last + 1u, n_tokens))});
    } else {
      size_t best = n_tokens - 1u;
      for (size_t j = 0u; j < n_tokens; ++j) {
        if (tok_ranges[j].first <= bs) {
          best = j;
        } else {
          break;
        }
      }
      out.push_back({static_cast<uint32_t>(best),
                     static_cast<uint32_t>(std::min(best + 1u, n_tokens))});
    }
  }
  return out;
}

// Deterministically recover exact option token spans `[start_k, end_k)` for `A) key: desc` lines
// in a rendered `build_lm_choice_prompt_text` token sequence.
[[nodiscard]] inline std::vector<Gemma4ChoiceSpan> find_lm_choice_option_token_spans(
    const kps::keel::TokenizerTable& tok,
    const uint32_t* token_ids,
    size_t n_tokens,
    size_t n_options,
    const float* const* mm_embeds = nullptr) {
  if (n_tokens == 0u || n_options == 0u || n_options > kMaxChoiceOptions) return {};
  const auto pieces = token_ids_to_pieces(tok, token_ids, n_tokens, mm_embeds);
  std::string concat;
  std::vector<std::pair<size_t, size_t>> tok_ranges;
  build_concat_and_token_ranges(pieces, concat, tok_ranges);

  const size_t hdr_pos = concat.rfind("\n\nOptions:");
  if (hdr_pos == std::string::npos) return {};
  size_t cursor = hdr_pos + std::string_view("\n\nOptions:").size();

  std::vector<std::pair<size_t, size_t>> byte_spans;
  byte_spans.reserve(n_options);
  for (size_t k = 0u; k < n_options; ++k) {
    const std::string marker = std::string("\n") + choice_option_label(k) + ") ";
    const size_t mpos = concat.find(marker, cursor);
    if (mpos == std::string::npos) return {};
    const size_t opt_start = mpos + 1u;  // start at `A) ...`
    size_t opt_end = concat.find('\n', opt_start);
    if (opt_end == std::string::npos) {
      opt_end = concat.size();
    }
    if (opt_end <= opt_start) return {};
    byte_spans.emplace_back(opt_start, opt_end);
    cursor = opt_end;
  }
  return map_byte_spans_to_token_spans(byte_spans, tok_ranges, n_tokens);
}

// Add `feats[row_offset + m, 0..4) @ w_proj[4, H]` directly onto host embeddings `h_dst [M, H]`.
inline void apply_xval_num_host(
    float* h_dst,
    const float* feats_all,
    size_t row_offset,
    int32_t M,
    int32_t hidden_size,
    const XvalNumWeights& xval) noexcept {
  if (!xval.active || !h_dst || !feats_all || M <= 0 || hidden_size <= 0) return;
  const int32_t h = hidden_size;
  for (int32_t m = 0; m < M; ++m) {
    const float* fv = feats_all + (row_offset + static_cast<size_t>(m)) * kXvalNumFeats;
    if (fv[0] == 0.0f && fv[1] == 0.0f && fv[2] == 0.0f && fv[3] == 0.0f) continue;
    float* dst = h_dst + static_cast<size_t>(m) * static_cast<size_t>(h);
    for (int f = 0; f < kXvalNumFeats; ++f) {
      const float c = fv[f];
      if (c == 0.0f) continue;
      const float* wrow = xval.w_proj.data() + static_cast<size_t>(f) * static_cast<size_t>(h);
      for (int32_t d = 0; d < h; ++d) {
        dst[d] += c * wrow[d];
      }
    }
  }
}

// Compute `s_raw[k]` for each option span from final-norm `h_tail [tail_k, H]`.
// When `out_h_opts != nullptr`, also writes the `[n_opts * hidden_size]` mean-pooled option
// embeddings so S1.5 `choice_span.v3` can reuse prompt-only `H_opts` with zero re-prefill.
[[nodiscard]] inline bool score_choice_span_s_raw(
    const ChoiceSpanWeights& cs,
    const float* h_tail,
    size_t tail_k,
    int32_t hidden_size,
    const Gemma4ChoiceSpan* opt_spans,
    size_t n_opts,
    size_t options_start,
    std::array<float, kMaxChoiceOptions>& out_s_raw,
    std::string& err,
    std::vector<float>* out_h_opts = nullptr) {
  out_s_raw.fill(0.0f);
  if (out_h_opts != nullptr) out_h_opts->clear();
  if (!cs.active || n_opts == 0u) return true;
  if (n_opts > kMaxChoiceOptions) {
    err = "choice_span: option count exceeds " + std::to_string(kMaxChoiceOptions);
    return false;
  }
  if (!h_tail || tail_k == 0u || hidden_size <= 0 || !opt_spans) {
    err = "choice_span: invalid h_tail or option spans";
    return false;
  }
  const int32_t h = hidden_size;
  const int32_t r = cs.rank;
  const float inv_sqrt_r = 1.0f / std::sqrt(static_cast<float>(r));
  if (out_h_opts != nullptr) {
    out_h_opts->resize(n_opts * static_cast<size_t>(h), 0.0f);
  }

  // v = h_last @ w_v^T  [R]
  const float* h_last = h_tail + (tail_k - 1u) * static_cast<size_t>(h);
  std::vector<double> v_vec(static_cast<size_t>(r), 0.0);
  for (int32_t ri = 0; ri < r; ++ri) {
    const float* wv_row = cs.w_v.data() + static_cast<size_t>(ri) * static_cast<size_t>(h);
    double acc = 0.0;
    for (int32_t d = 0; d < h; ++d) {
      acc += static_cast<double>(h_last[d]) * static_cast<double>(wv_row[d]);
    }
    v_vec[static_cast<size_t>(ri)] = acc;
  }

  const bool run_xopt = (cs.xopt_active && cs.g_xopt != 0.0f);
  std::vector<double> u_rows;
  if (run_xopt) {
    if (r <= 0 || (r % kChoiceSpanXoptHeads) != 0) {
      err = "choice_span.xopt: rank must be positive and divisible by 4";
      return false;
    }
    const size_t rr = static_cast<size_t>(r) * static_cast<size_t>(r);
    if (cs.xopt_wq.size() != rr || cs.xopt_wk.size() != rr ||
        cs.xopt_wv.size() != rr || cs.xopt_wo.size() != rr ||
        cs.xopt_out.size() != static_cast<size_t>(r)) {
      err = "choice_span.xopt: weight shape mismatch";
      return false;
    }
    u_rows.resize(n_opts * static_cast<size_t>(r), 0.0);
  }

  std::vector<float> h_opt(static_cast<size_t>(h), 0.0f);
  for (size_t k = 0u; k < n_opts; ++k) {
    const auto sp = opt_spans[k];
    if (sp.start < options_start || sp.end <= sp.start ||
        static_cast<size_t>(sp.end) - options_start > tail_k) {
      err = "choice_span: invalid option span bounds";
      return false;
    }
    const size_t len = static_cast<size_t>(sp.end - sp.start);
    const double inv_len = 1.0 / static_cast<double>(len);
    std::fill(h_opt.begin(), h_opt.end(), 0.0f);
    for (size_t j = sp.start; j < sp.end; ++j) {
      const float* row = h_tail + (j - options_start) * static_cast<size_t>(h);
      for (int32_t d = 0; d < h; ++d) {
        h_opt[static_cast<size_t>(d)] += row[d];
      }
    }
    for (int32_t d = 0; d < h; ++d) {
      h_opt[static_cast<size_t>(d)] =
          static_cast<float>(static_cast<double>(h_opt[static_cast<size_t>(d)]) * inv_len);
    }
    if (out_h_opts != nullptr) {
      std::memcpy(out_h_opts->data() + k * static_cast<size_t>(h),
                  h_opt.data(), static_cast<size_t>(h) * sizeof(float));
    }

    double dot = 0.0;
    for (int32_t ri = 0; ri < r; ++ri) {
      const float* wu_row = cs.w_u.data() + static_cast<size_t>(ri) * static_cast<size_t>(h);
      double u_i = 0.0;
      for (int32_t d = 0; d < h; ++d) {
        u_i += static_cast<double>(h_opt[static_cast<size_t>(d)]) * static_cast<double>(wu_row[d]);
      }
      if (run_xopt) {
        u_rows[k * static_cast<size_t>(r) + static_cast<size_t>(ri)] = u_i;
      }
      dot += u_i * v_vec[static_cast<size_t>(ri)];
    }
    double unary = 0.0;
    for (int32_t d = 0; d < h; ++d) {
      unary += static_cast<double>(h_opt[static_cast<size_t>(d)]) *
               static_cast<double>(cs.w_unary[static_cast<size_t>(d)]);
    }
    out_s_raw[k] = static_cast<float>(dot * static_cast<double>(inv_sqrt_r) + unary);
  }

  if (run_xopt) {
    const size_t n_tok = n_opts + 1u;
    const size_t ru = static_cast<size_t>(r);
    const size_t nh = static_cast<size_t>(kChoiceSpanXoptHeads);
    const size_t dh = ru / nh;
    const double inv_sqrt_dh = 1.0 / std::sqrt(static_cast<double>(dh));

    auto rmsnorm_row = [&](const double* src, double* dst) {
      double ms = 0.0;
      for (size_t d = 0u; d < ru; ++d) ms += src[d] * src[d];
      const double inv = 1.0 / std::sqrt(ms / static_cast<double>(ru) + kChoiceSpanXoptRmsEps);
      for (size_t d = 0u; d < ru; ++d) dst[d] = src[d] * inv;
    };

    // X = [rmsnorm(u_0), ..., rmsnorm(u_{K-1}), rmsnorm(v_ctx)]  [K+1, R], zero positional enc.
    std::vector<double> x_mat(n_tok * ru, 0.0);
    for (size_t k = 0u; k < n_opts; ++k) {
      rmsnorm_row(u_rows.data() + k * ru, x_mat.data() + k * ru);
    }
    rmsnorm_row(v_vec.data(), x_mat.data() + n_opts * ru);

    auto matmul_nt = [&](const std::vector<double>& x, const std::vector<float>& w,
                         std::vector<double>& y) {
      y.assign(n_tok * ru, 0.0);
      for (size_t t = 0u; t < n_tok; ++t) {
        const double* xr = x.data() + t * ru;
        double* yr = y.data() + t * ru;
        for (size_t o = 0u; o < ru; ++o) {
          const float* wr = w.data() + o * ru;
          double acc = 0.0;
          for (size_t d = 0u; d < ru; ++d) acc += xr[d] * static_cast<double>(wr[d]);
          yr[o] = acc;
        }
      }
    };

    std::vector<double> q_mat, k_mat, v_mat;
    matmul_nt(x_mat, cs.xopt_wq, q_mat);
    matmul_nt(x_mat, cs.xopt_wk, k_mat);
    matmul_nt(x_mat, cs.xopt_wv, v_mat);

    // 4-head full bidirectional attention over [0..K] -> ctx [K+1, R].
    std::vector<double> ctx_mat(n_tok * ru, 0.0);
    std::vector<double> scores(n_tok, 0.0);
    for (size_t hi = 0u; hi < nh; ++hi) {
      const size_t h_off = hi * dh;
      for (size_t i = 0u; i < n_tok; ++i) {
        const double* qi = q_mat.data() + i * ru + h_off;
        double mx = -std::numeric_limits<double>::infinity();
        for (size_t j = 0u; j < n_tok; ++j) {
          const double* kj = k_mat.data() + j * ru + h_off;
          double s = 0.0;
          for (size_t d = 0u; d < dh; ++d) s += qi[d] * kj[d];
          s *= inv_sqrt_dh;
          scores[j] = s;
          if (s > mx) mx = s;
        }
        double denom = 0.0;
        for (size_t j = 0u; j < n_tok; ++j) {
          scores[j] = std::exp(scores[j] - mx);
          denom += scores[j];
        }
        const double inv_denom = 1.0 / denom;
        double* ci = ctx_mat.data() + i * ru + h_off;
        for (size_t j = 0u; j < n_tok; ++j) {
          const double wj = scores[j] * inv_denom;
          const double* vj = v_mat.data() + j * ru + h_off;
          for (size_t d = 0u; d < dh; ++d) ci[d] += wj * vj[d];
        }
      }
    }

    // Residual Y[k] = X[k] + ctx[k] @ W_o^T and gated score s_total[k] = s_v1[k] + g_xopt * (xopt_out . Y[k]).
    for (size_t k = 0u; k < n_opts; ++k) {
      const double* xk = x_mat.data() + k * ru;
      const double* ck = ctx_mat.data() + k * ru;
      double s_xopt = 0.0;
      for (size_t o = 0u; o < ru; ++o) {
        const float* wor = cs.xopt_wo.data() + o * ru;
        double ao = 0.0;
        for (size_t d = 0u; d < ru; ++d) ao += ck[d] * static_cast<double>(wor[d]);
        const double y_ko = xk[o] + ao;
        s_xopt += static_cast<double>(cs.xopt_out[o]) * y_ko;
      }
      out_s_raw[k] = static_cast<float>(
          static_cast<double>(out_s_raw[k]) + static_cast<double>(cs.g_xopt) * s_xopt);
    }
  }
  return true;
}

// Compute `choice_span.v3` joint equivariant `[Options + S1.5 Thought Clauses]` score `s_s15[k]`
// matching Rust `wave2.rs::ChoiceSpanS15Block::forward_s_s15` bit-for-bit.
// When `n_thought == 0` or `!cs.s15_active`, returns true with `out_s_s15` zero-filled.
[[nodiscard]] inline bool score_choice_span_s15(
    const ChoiceSpanWeights& cs,
    const float* h_opts,
    size_t n_opts,
    const float* h_thought,
    size_t n_thought,
    int32_t hidden_size,
    std::array<float, kMaxChoiceOptions>& out_s_s15,
    std::string& err) {
  out_s_s15.fill(0.0f);
  if (!cs.active || !cs.s15_active || n_opts == 0u || n_thought == 0u) return true;
  if (n_opts > kMaxChoiceOptions) {
    err = "choice_span.s15: option count exceeds " + std::to_string(kMaxChoiceOptions);
    return false;
  }
  if (!h_opts || !h_thought || hidden_size <= 0) {
    err = "choice_span.s15: invalid h_opts or h_thought pointer";
    return false;
  }
  const int32_t h = hidden_size;
  const int32_t r = cs.rank;
  if (r <= 0 || (r % kChoiceSpanXoptHeads) != 0) {
    err = "choice_span.s15: rank must be positive and divisible by 4";
    return false;
  }
  const size_t hu = static_cast<size_t>(h);
  const size_t ru = static_cast<size_t>(r);
  const size_t rr = ru * ru;
  if (cs.w_u.size() != ru * hu || cs.w_v_s15.size() != ru * hu ||
      cs.s15_qkv.size() != 3u * rr || cs.s15_out.size() != rr ||
      cs.s15_score.size() != ru) {
    err = "choice_span.s15: weight shape mismatch";
    return false;
  }

  // Cap to last `kChoiceSpanS15MaxThoughtTokens` (128) thought tokens identically to Rust.
  const size_t eff_th = std::min(n_thought, kChoiceSpanS15MaxThoughtTokens);
  const float* h_th_ptr = h_thought + (n_thought - eff_th) * hu;

  const size_t n_tok = n_opts + eff_th;
  const size_t nh = static_cast<size_t>(kChoiceSpanXoptHeads);
  const size_t dh = ru / nh;
  const double inv_sqrt_dh = 1.0 / std::sqrt(static_cast<double>(dh));

  auto rmsnorm_row = [&](const double* src, double* dst) {
    double ms = 0.0;
    for (size_t d = 0u; d < ru; ++d) ms += src[d] * src[d];
    const double inv = 1.0 / std::sqrt(ms / static_cast<double>(ru) + kChoiceSpanXoptRmsEps);
    for (size_t d = 0u; d < ru; ++d) dst[d] = src[d] * inv;
  };

  // X = [U; V_th] where U = RMSNorm(H_opts @ w_u^T), V_th = RMSNorm(H_thought @ w_v_s15^T).
  std::vector<double> x_mat(n_tok * ru, 0.0);
  std::vector<double> tmp_row(ru, 0.0);
  for (size_t k = 0u; k < n_opts; ++k) {
    const float* hk = h_opts + k * hu;
    for (size_t ri = 0u; ri < ru; ++ri) {
      const float* wr = cs.w_u.data() + ri * hu;
      double acc = 0.0;
      for (size_t d = 0u; d < hu; ++d) acc += static_cast<double>(hk[d]) * static_cast<double>(wr[d]);
      tmp_row[ri] = acc;
    }
    rmsnorm_row(tmp_row.data(), x_mat.data() + k * ru);
  }
  for (size_t t = 0u; t < eff_th; ++t) {
    const float* ht = h_th_ptr + t * hu;
    for (size_t ri = 0u; ri < ru; ++ri) {
      const float* wr = cs.w_v_s15.data() + ri * hu;
      double acc = 0.0;
      for (size_t d = 0u; d < hu; ++d) acc += static_cast<double>(ht[d]) * static_cast<double>(wr[d]);
      tmp_row[ri] = acc;
    }
    rmsnorm_row(tmp_row.data(), x_mat.data() + (n_opts + t) * ru);
  }

  auto matmul_nt_slice = [&](const std::vector<double>& x, const float* w_base,
                             std::vector<double>& y) {
    y.assign(n_tok * ru, 0.0);
    for (size_t t = 0u; t < n_tok; ++t) {
      const double* xr = x.data() + t * ru;
      double* yr = y.data() + t * ru;
      for (size_t o = 0u; o < ru; ++o) {
        const float* wr = w_base + o * ru;
        double acc = 0.0;
        for (size_t d = 0u; d < ru; ++d) acc += xr[d] * static_cast<double>(wr[d]);
        yr[o] = acc;
      }
    }
  };

  std::vector<double> q_mat, k_mat, v_mat;
  matmul_nt_slice(x_mat, cs.s15_qkv.data(), q_mat);
  matmul_nt_slice(x_mat, cs.s15_qkv.data() + rr, k_mat);
  matmul_nt_slice(x_mat, cs.s15_qkv.data() + 2u * rr, v_mat);

  // 4-head full bidirectional attention over [0..K + T_th) -> ctx [K + T_th, R].
  // Only option rows `0..K` are read after `s15_out`, so compute ctx for `i < n_opts`!
  std::vector<double> ctx_opts(n_opts * ru, 0.0);
  std::vector<double> scores(n_tok, 0.0);
  for (size_t hi = 0u; hi < nh; ++hi) {
    const size_t h_off = hi * dh;
    for (size_t i = 0u; i < n_opts; ++i) {
      const double* qi = q_mat.data() + i * ru + h_off;
      double mx = -std::numeric_limits<double>::infinity();
      for (size_t j = 0u; j < n_tok; ++j) {
        const double* kj = k_mat.data() + j * ru + h_off;
        double s = 0.0;
        for (size_t d = 0u; d < dh; ++d) s += qi[d] * kj[d];
        s *= inv_sqrt_dh;
        scores[j] = s;
        if (s > mx) mx = s;
      }
      double denom = 0.0;
      for (size_t j = 0u; j < n_tok; ++j) {
        scores[j] = std::exp(scores[j] - mx);
        denom += scores[j];
      }
      const double inv_denom = 1.0 / denom;
      double* ci = ctx_opts.data() + i * ru + h_off;
      for (size_t j = 0u; j < n_tok; ++j) {
        const double wj = scores[j] * inv_denom;
        const double* vj = v_mat.data() + j * ru + h_off;
        for (size_t d = 0u; d < dh; ++d) ci[d] += wj * vj[d];
      }
    }
  }

  // Residual Z[k] = U[k] + (ctx_opts[k] @ s15_out^T), score s_s15[k] = dot(Z[k], s15_score).
  for (size_t k = 0u; k < n_opts; ++k) {
    const double* uk = x_mat.data() + k * ru;
    const double* ck = ctx_opts.data() + k * ru;
    double s_val = 0.0;
    for (size_t o = 0u; o < ru; ++o) {
      const float* wor = cs.s15_out.data() + o * ru;
      double yo = 0.0;
      for (size_t d = 0u; d < ru; ++d) yo += ck[d] * static_cast<double>(wor[d]);
      const double z_ko = uk[o] + yo;
      s_val += z_ko * static_cast<double>(cs.s15_score[o]);
    }
    out_s_s15[k] = static_cast<float>(s_val);
  }
  return true;
}

// ---------------------------------------------------------------------------
// General deterministic `[COMPARE]` numeric-comparison substrate (byte-identical
// with Rust `incubator/src/nano/wave2.rs`).
// ---------------------------------------------------------------------------

inline constexpr size_t kCompareFactsMax = 12u;
inline constexpr size_t kProseDeltaFactsMax = 4u;

namespace compare_detail {

enum class UnitFamily : uint8_t {
  None = 0,
  Time = 1,
  Pct = 2,
  Size = 3,
  Currency = 4,
};

struct Unit {
  UnitFamily family{UnitFamily::None};
  double scale{1.0};
  const char* label{""};
};

enum class CmpOp : uint8_t { Lt = 0, Le = 1, Gt = 2, Ge = 3 };

inline const char* op_str(CmpOp op) noexcept {
  switch (op) {
    case CmpOp::Lt: return "<";
    case CmpOp::Le: return "<=";
    case CmpOp::Gt: return ">";
    case CmpOp::Ge: return ">=";
  }
  return "";
}

struct Measurement {
  std::string norm_key;
  std::vector<std::string> tokens;
  double value{0.0};
  Unit unit{};
  bool has_pre_arrow{false};
  double pre_value{0.0};
  Unit pre_unit{};
  bool from_prose{false};
};

struct DeltaCandidate {
  std::string norm_key;
  std::vector<std::string> tokens;
  double base_v{0.0};
  double cand_v{0.0};
  double diff{0.0};
  Unit unit{};
};

struct Threshold {
  std::string norm_key;
  std::vector<std::string> tokens;
  CmpOp op{CmpOp::Le};
  double value{0.0};
  Unit unit{};
  bool is_delta_only{false};
};

inline bool is_alnum(unsigned char c) noexcept {
  return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

inline bool is_word(unsigned char c) noexcept {
  return is_alnum(c) || c == '_';
}

inline bool is_space(unsigned char c) noexcept {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline std::string ascii_lower(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    if (c >= 'A' && c <= 'Z') out.push_back(static_cast<char>(c - 'A' + 'a'));
    else out.push_back(static_cast<char>(c));
  }
  return out;
}

inline bool lookup_unit(std::string_view tok_low, Unit& out) noexcept {
  if (tok_low == "ms" || tok_low == "msec" || tok_low == "msecs" ||
      tok_low == "millisecond" || tok_low == "milliseconds") {
    out = {UnitFamily::Time, 0.001, "ms"};
    return true;
  }
  if (tok_low == "s" || tok_low == "sec" || tok_low == "secs" ||
      tok_low == "second" || tok_low == "seconds") {
    out = {UnitFamily::Time, 1.0, "s"};
    return true;
  }
  if (tok_low == "min" || tok_low == "mins" || tok_low == "minute" || tok_low == "minutes") {
    out = {UnitFamily::Time, 60.0, "min"};
    return true;
  }
  if (tok_low == "h" || tok_low == "hr" || tok_low == "hrs" ||
      tok_low == "hour" || tok_low == "hours") {
    out = {UnitFamily::Time, 3600.0, "h"};
    return true;
  }
  if (tok_low == "d" || tok_low == "day" || tok_low == "days") {
    out = {UnitFamily::Time, 86400.0, "d"};
    return true;
  }
  if (tok_low == "%" || tok_low == "pct" || tok_low == "percent" || tok_low == "percentage") {
    out = {UnitFamily::Pct, 0.01, "%"};
    return true;
  }
  if (tok_low == "b" || tok_low == "byte" || tok_low == "bytes") {
    out = {UnitFamily::Size, 1.0, "B"};
    return true;
  }
  if (tok_low == "kb" || tok_low == "kib") {
    out = {UnitFamily::Size, 1024.0, "KB"};
    return true;
  }
  if (tok_low == "mb" || tok_low == "mib") {
    out = {UnitFamily::Size, 1024.0 * 1024.0, "MB"};
    return true;
  }
  if (tok_low == "gb" || tok_low == "gib") {
    out = {UnitFamily::Size, 1024.0 * 1024.0 * 1024.0, "GB"};
    return true;
  }
  if (tok_low == "tb" || tok_low == "tib") {
    out = {UnitFamily::Size, 1024.0 * 1024.0 * 1024.0 * 1024.0, "TB"};
    return true;
  }
  if (tok_low == "$" || tok_low == "usd") {
    out = {UnitFamily::Currency, 1.0, "USD"};
    return true;
  }
  return false;
}

inline bool is_clause_stop_word(std::string_view w) noexcept {
  return w == "if" || w == "when" || w == "while" || w == "where" ||
         w == "whether" || w == "unless" || w == "then";
}

inline bool is_delta_context_word(std::string_view w) noexcept {
  return w == "increase" || w == "increases" || w == "increased" || w == "delta" ||
         w == "shift" || w == "rise" || w == "rises" || w == "jump" ||
         w == "growth" || w == "degradation";
}

inline bool is_glue_word(std::string_view w) noexcept {
  return w == "is" || w == "are" || w == "was" || w == "were" || w == "be" ||
         w == "been" || w == "being" || w == "must" || w == "should" || w == "may" ||
         w == "can" || w == "will" || w == "would" || w == "shall" || w == "do" ||
         w == "does" || w == "did" || w == "has" || w == "have" || w == "had" ||
         w == "that" || w == "which" || w == "who" || w == "the" || w == "a" ||
         w == "an" || w == "of" || w == "to" || w == "for" || w == "in" || w == "on" ||
         w == "at" || w == "by" || w == "with" || w == "from" || w == "as" ||
         w == "than" || w == "and" || w == "or" || w == "not" || w == "no" ||
         w == "all" || w == "any" || w == "check" || w == "verify" || w == "ensure" ||
         w == "stays" || w == "remains" || w == "falls" || w == "drops" || w == "rises";
}

inline bool is_pure_number_word(std::string_view w) noexcept {
  if (w.empty()) return false;
  for (unsigned char c : w) {
    if (!((c >= '0' && c <= '9') || c == '.')) return false;
  }
  return true;
}

inline std::string normalize_display_key(std::string_view raw) {
  std::string out;
  bool prev_us = true;
  for (unsigned char c : raw) {
    if (is_alnum(c)) {
      out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a')
                                           : static_cast<char>(c));
      prev_us = false;
    } else if (!prev_us) {
      out.push_back('_');
      prev_us = true;
    }
  }
  while (!out.empty() && out.back() == '_') out.pop_back();
  return out;
}

inline std::vector<std::string> key_tokens(std::string_view raw, bool filter_glue) {
  std::vector<std::string> out;
  size_t i = 0u;
  while (i < raw.size()) {
    while (i < raw.size() && !is_alnum(static_cast<unsigned char>(raw[i]))) ++i;
    const size_t s = i;
    while (i < raw.size() && is_alnum(static_cast<unsigned char>(raw[i]))) ++i;
    if (i > s) {
      const std::string tok = ascii_lower(raw.substr(s, i - s));
      if (tok.size() >= 2u && (!filter_glue || !is_glue_word(tok))) {
        out.push_back(tok);
      }
    }
  }
  return out;
}

inline bool parse_num_and_unit(std::string_view s, size_t start, bool allow_leading_dollar,
                               double& out_val, Unit& out_unit, size_t& out_end) {
  const size_t n = s.size();
  size_t i = start;
  while (i < n && (s[i] == ' ' || s[i] == '\t')) ++i;
  if (i >= n) return false;

  Unit unit{};
  bool has_dollar = false;
  if (allow_leading_dollar && s[i] == '$') {
    has_dollar = true;
    unit = {UnitFamily::Currency, 1.0, "USD"};
    ++i;
  }
  const size_t num_start = i;
  if (i < n && s[i] == '-') ++i;
  const size_t d0 = i;
  auto [j, has_comma] = scan_digits_with_commas(s, d0);
  if (j == d0) return false;
  if (j < n && s[j] == '.' && j + 1u < n &&
      wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[j + 1u]))) {
    ++j;
    while (j < n && wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[j]))) ++j;
  }
  const size_t num_end = j;
  if (num_end < n) {
    const unsigned char nxt = static_cast<unsigned char>(s[num_end]);
    if (nxt == '.' && num_end + 1u < n &&
        wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[num_end + 1u]))) {
      return false;
    }
    if (nxt == ':' && num_end + 1u < n &&
        wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[num_end + 1u]))) {
      return false;
    }
    if (nxt == '_') return false;
  }
  if (num_end <= num_start || (num_end - num_start) > 64u) return false;
  double val = 0.0;
  if (!parse_f64_strip_commas(s.substr(num_start, num_end - num_start), has_comma, val) ||
      std::fabs(val) >= 1e15) {
    return false;
  }
  out_val = (val == 0.0) ? 0.0 : val;

  size_t u_pos = num_end;
  bool had_space = false;
  while (u_pos < n && (s[u_pos] == ' ' || s[u_pos] == '\t')) {
    had_space = true;
    ++u_pos;
  }
  size_t end_pos = num_end;
  if (u_pos < n && s[u_pos] == '%') {
    if (!has_dollar) {
      unit = {UnitFamily::Pct, 0.01, "%"};
      end_pos = u_pos + 1u;
    }
  } else if (u_pos < n &&
             ((static_cast<unsigned char>(s[u_pos]) >= 'A' &&
               static_cast<unsigned char>(s[u_pos]) <= 'Z') ||
              (static_cast<unsigned char>(s[u_pos]) >= 'a' &&
               static_cast<unsigned char>(s[u_pos]) <= 'z'))) {
    const size_t u_start = u_pos;
    while (u_pos < n &&
           ((static_cast<unsigned char>(s[u_pos]) >= 'A' &&
             static_cast<unsigned char>(s[u_pos]) <= 'Z') ||
            (static_cast<unsigned char>(s[u_pos]) >= 'a' &&
             static_cast<unsigned char>(s[u_pos]) <= 'z'))) {
      ++u_pos;
    }
    const size_t u_end = u_pos;
    const std::string u_low = ascii_lower(s.substr(u_start, u_end - u_start));
    Unit found{};
    if (lookup_unit(u_low, found)) {
      if (u_end >= n || !is_word(static_cast<unsigned char>(s[u_end]))) {
        if (!has_dollar || found.family == UnitFamily::Currency) {
          unit = found;
          end_pos = u_end;
        }
      }
    } else if (!had_space) {
      return false;
    }
  }
  out_unit = unit;
  out_end = end_pos;
  return true;
}

inline std::string_view trim_ascii(std::string_view sv) noexcept {
  while (!sv.empty() && is_space(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1u);
  while (!sv.empty() && is_space(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1u);
  return sv;
}

inline bool parse_single_value_or_ratio(std::string_view s, size_t start,
                                        bool allow_leading_dollar, double& out_val,
                                        Unit& out_unit, size_t& out_end) {
  double v1 = 0.0;
  Unit u1{};
  size_t end1 = 0u;
  if (!parse_num_and_unit(s, start, allow_leading_dollar, v1, u1, end1)) return false;

  // Check for `X / Y = Z [unit]` (e.g. `19 / 3,400 = 0.56%`): bind the resolved right-hand `Z [unit]`.
  const size_t n = s.size();
  size_t q = end1;
  while (q < n && (s[q] == ' ' || s[q] == '\t')) ++q;
  if (q < n && s[q] == '/') {
    double v_den = 0.0;
    Unit u_den{};
    size_t end_den = 0u;
    if (parse_num_and_unit(s, q + 1u, false, v_den, u_den, end_den)) {
      size_t r = end_den;
      while (r < n && (s[r] == ' ' || s[r] == '\t')) ++r;
      if (r < n && s[r] == '=' && (r + 1u >= n || s[r + 1u] != '=')) {
        double v_res = 0.0;
        Unit u_res{};
        size_t end_res = 0u;
        if (parse_num_and_unit(s, r + 1u, true, v_res, u_res, end_res)) {
          if (end_res >= n || !is_word(static_cast<unsigned char>(s[end_res]))) {
            out_val = v_res;
            out_unit = u_res;
            out_end = end_res;
            return true;
          }
        }
      }
    }
  }

  out_val = v1;
  out_unit = u1;
  out_end = end1;
  return true;
}

inline bool parse_measurement_expr(std::string_view s, size_t start, bool allow_leading_dollar,
                                   double& out_val, Unit& out_unit, bool& out_has_pre,
                                   double& out_pre_val, Unit& out_pre_unit, size_t& out_end) {
  double v1 = 0.0;
  Unit u1{};
  size_t end1 = 0u;
  if (!parse_single_value_or_ratio(s, start, allow_leading_dollar, v1, u1, end1)) return false;

  out_val = v1;
  out_unit = u1;
  out_has_pre = false;
  out_pre_val = 0.0;
  out_pre_unit = {};
  out_end = end1;

  // Check for arrow transition `A -> B` (or UTF-8 `A → B`): bind POST-arrow `B` as primary
  // and keep pre-arrow `A` for `[DELTA]` emission.
  const size_t n = s.size();
  size_t q = end1;
  while (q < n && (s[q] == ' ' || s[q] == '\t')) ++q;
  size_t after_arrow = 0u;
  if (q + 2u <= n && s[q] == '-' && s[q + 1u] == '>') {
    after_arrow = q + 2u;
  } else if (q + 3u <= n && static_cast<unsigned char>(s[q]) == 0xE2u &&
             static_cast<unsigned char>(s[q + 1u]) == 0x86u &&
             static_cast<unsigned char>(s[q + 2u]) == 0x92u) {
    after_arrow = q + 3u;
  }
  if (after_arrow > 0u) {
    double v2 = 0.0;
    Unit u2{};
    size_t end2 = 0u;
    if (parse_single_value_or_ratio(s, after_arrow, allow_leading_dollar, v2, u2, end2)) {
      if (end2 >= n || !is_word(static_cast<unsigned char>(s[end2]))) {
        if (u1.family == UnitFamily::None && u2.family != UnitFamily::None) u1 = u2;
        if (u2.family == UnitFamily::None && u1.family != UnitFamily::None) u2 = u1;
        out_val = v2;
        out_unit = u2;
        out_has_pre = true;
        out_pre_val = v1;
        out_pre_unit = u1;
        out_end = end2;
      }
    }
  }
  return true;
}

inline bool parse_strict_measurement(std::string_view cell, double& out_v, Unit& out_u,
                                     bool* out_has_pre = nullptr, double* out_pre_v = nullptr,
                                     Unit* out_pre_u = nullptr) {
  const auto tr = trim_ascii(cell);
  if (tr.empty()) return false;
  bool has_pre = false;
  double pre_v = 0.0;
  Unit pre_u{};
  size_t end = 0u;
  if (!parse_measurement_expr(tr, 0u, true, out_v, out_u, has_pre, pre_v, pre_u, end)) {
    return false;
  }
  if (!trim_ascii(tr.substr(end)).empty()) return false;
  if (out_has_pre) *out_has_pre = has_pre;
  if (out_pre_v) *out_pre_v = pre_v;
  if (out_pre_u) *out_pre_u = pre_u;
  return true;
}

inline std::pair<std::string, std::vector<std::string>> extract_preceding_key(
    std::string_view s, size_t end_pos, bool is_threshold, bool* out_is_delta_only = nullptr) {
  if (out_is_delta_only) *out_is_delta_only = false;
  size_t i = std::min(end_pos, s.size());
  while (i > 0u && is_space(static_cast<unsigned char>(s[i - 1u]))) --i;
  size_t clause_start = i;
  while (clause_start > 0u) {
    const char c = s[clause_start - 1u];
    if (c == '\n' || c == '\r' || c == ',' || c == ';' || c == '?' || c == '!' ||
        c == '|' || c == '{' || c == '}' || c == '[' || c == ']' || c == ':' || c == '"' ||
        c == ')' || c == '=') {
      break;
    }
    if (c == '.' && clause_start < s.size() &&
        is_space(static_cast<unsigned char>(s[clause_start]))) {
      break;
    }
    --clause_start;
  }
  const std::string_view slice = s.substr(clause_start, i - clause_start);
  std::vector<std::string_view> raw_words;
  size_t p = 0u;
  while (p < slice.size()) {
    while (p < slice.size() &&
           !(is_alnum(static_cast<unsigned char>(slice[p])) || slice[p] == '_' ||
             slice[p] == '-')) {
      ++p;
    }
    const size_t ws = p;
    while (p < slice.size() &&
           (is_alnum(static_cast<unsigned char>(slice[p])) || slice[p] == '_' ||
            slice[p] == '-')) {
      ++p;
    }
    if (p > ws) raw_words.push_back(slice.substr(ws, p - ws));
  }
  std::vector<std::string> kept_rev;
  bool is_delta = false;
  for (size_t ri = raw_words.size(); ri > 0u; --ri) {
    const std::string_view w = raw_words[ri - 1u];
    const std::string low = ascii_lower(w);
    if (is_threshold && is_clause_stop_word(low)) break;
    if (is_threshold && is_delta_context_word(low)) {
      is_delta = true;
      continue;
    }
    if (is_pure_number_word(low)) continue;
    if (is_threshold && is_glue_word(low)) continue;
    bool has_alnum = false;
    for (unsigned char c : low) {
      if (is_alnum(c)) {
        has_alnum = true;
        break;
      }
    }
    if (!has_alnum) continue;
    if (is_threshold) {
      const auto sub_all = key_tokens(w, false);
      bool has_delta_sub = false;
      std::string cleaned_w;
      for (const auto& st : sub_all) {
        if (is_delta_context_word(st)) {
          has_delta_sub = true;
          is_delta = true;
        } else if (!is_glue_word(st)) {
          if (!cleaned_w.empty()) cleaned_w.push_back(' ');
          cleaned_w.append(st);
        }
      }
      if (has_delta_sub) {
        if (!cleaned_w.empty()) {
          kept_rev.push_back(std::move(cleaned_w));
          if (kept_rev.size() >= 4u) break;
        }
        continue;
      }
    }
    if (key_tokens(w, is_threshold).empty()) continue;
    kept_rev.emplace_back(w);
    if (kept_rev.size() >= 4u) break;
  }
  if (out_is_delta_only) *out_is_delta_only = is_delta;
  if (kept_rev.empty()) return {{}, {}};
  std::string phrase;
  for (size_t ri = kept_rev.size(); ri > 0u; --ri) {
    if (!phrase.empty()) phrase.push_back(' ');
    phrase.append(kept_rev[ri - 1u]);
  }
  return {normalize_display_key(phrase), key_tokens(phrase, is_threshold)};
}

inline bool is_unlabeled_calendar_year(const std::vector<std::string>& tokens, double value,
                                       Unit unit) noexcept {
  if (unit.family != UnitFamily::None) return false;
  if (value < 2020.0 || value > 2035.0 || std::floor(value) != value) return false;
  for (const auto& t : tokens) {
    if (t == "year" || t == "years" || t == "yr" || t == "yrs" ||
        t == "date" || t == "dates" || t == "fy") {
      return false;
    }
  }
  return true;
}

inline void push_measurement(std::vector<Measurement>& out, std::string norm_key,
                             std::vector<std::string> tokens, double value, Unit unit,
                             bool has_pre_arrow = false, double pre_value = 0.0,
                             Unit pre_unit = {}, bool from_prose = false) {
  if (out.size() >= 64u || norm_key.empty() || tokens.empty() ||
      is_unlabeled_calendar_year(tokens, value, unit)) {
    return;
  }
  out.push_back({std::move(norm_key), std::move(tokens), value, unit, has_pre_arrow,
                 pre_value, pre_unit, from_prose});
}

inline std::vector<std::string_view> split_lines(std::string_view s) {
  std::vector<std::string_view> lines;
  size_t pos = 0u;
  while (pos <= s.size()) {
    const size_t nl = s.find('\n', pos);
    std::string_view line = (nl == std::string_view::npos) ? s.substr(pos) : s.substr(pos, nl - pos);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1u);
    lines.push_back(line);
    if (nl == std::string_view::npos) break;
    pos = nl + 1u;
  }
  return lines;
}

inline bool is_prose_ratio_num_noun(std::string_view w) noexcept {
  return w == "error" || w == "errors" || w == "failure" || w == "failures" ||
         w == "timeout" || w == "timeouts" || w == "drop" || w == "drops" ||
         w == "fault" || w == "faults" || w == "reject" || w == "rejects" ||
         w == "incident" || w == "incidents";
}

inline bool is_prose_ratio_den_noun(std::string_view w) noexcept {
  return w == "request" || w == "requests" || w == "transaction" || w == "transactions" ||
         w == "sample" || w == "samples" || w == "call" || w == "calls" ||
         w == "event" || w == "events" || w == "order" || w == "orders" ||
         w == "ticket" || w == "tickets";
}

inline bool is_prose_leading_article(std::string_view w, bool strip_current) noexcept {
  if (w == "the" || w == "a" || w == "an" || w == "observed" || w == "measured" ||
      w == "reported") {
    return true;
  }
  return strip_current && (w == "current");
}

inline bool is_prose_key_stop_word(std::string_view w) noexcept {
  return w == "and" || w == "or" || w == "but" || w == "while" || w == "whereas" ||
         w == "vs" || w == "versus" || w == "if" || w == "when" || w == "where" ||
         w == "with" || w == "for" || w == "in" || w == "on" || w == "to" ||
         w == "from" || w == "by" || w == "as" || w == "than" || w == "that" ||
         w == "which" || w == "who" || w == "into" || w == "onto" || w == "is" ||
         w == "was" || w == "are" || w == "were" || w == "be" || w == "been" ||
         w == "being" || w == "has" || w == "have" || w == "had" || w == "at" ||
         w == "of" || w == "stands" || w == "reached" || w == "hit" ||
         w == "averaging" || w == "total" || w == "totals" || w == "there" ||
         w == "it" || w == "its" || w == "this" || w == "these" || w == "those" ||
         w == "now" || w == "then" || w == "also" || w == "yet" || w == "still" ||
         w == "so" || w == "because" || w == "since" || w == "until" || w == "unless" ||
         w == "out" || w == "over" || w == "under" || w == "above" || w == "below";
}

inline bool match_prose_verb(std::string_view low, size_t pos, size_t& out_len) noexcept {
  if (pos > 0u && is_word(static_cast<unsigned char>(low[pos - 1u]))) return false;
  const size_t n = low.size();
  // Multi-word verb: "stands at" (allowing 1+ spaces/tabs between words).
  if (pos + 6u <= n && low.substr(pos, 6u) == "stands" &&
      (pos + 6u < n && (low[pos + 6u] == ' ' || low[pos + 6u] == '\t'))) {
    size_t q = pos + 6u;
    while (q < n && (low[q] == ' ' || low[q] == '\t')) ++q;
    if (q + 2u <= n && low.substr(q, 2u) == "at" &&
        (q + 2u >= n || !is_word(static_cast<unsigned char>(low[q + 2u])))) {
      out_len = (q + 2u) - pos;
      return true;
    }
  }
  static constexpr std::string_view kVerbs[] = {
      "averaging", "reached", "totals", "total", "were",
      "was",       "are",     "hit",    "is",    "at",   "of",
  };
  for (const auto v : kVerbs) {
    const size_t vlen = v.size();
    if (pos + vlen <= n && low.substr(pos, vlen) == v &&
        (pos + vlen >= n || !is_word(static_cast<unsigned char>(low[pos + vlen])))) {
      if (v == "of") {
        // Reject "out of" so ratio clauses aren't misread as prose measurements.
        size_t b = pos;
        while (b > 0u && (low[b - 1u] == ' ' || low[b - 1u] == '\t')) --b;
        if (b >= 3u && low.substr(b - 3u, 3u) == "out" &&
            (b == 3u || !is_word(static_cast<unsigned char>(low[b - 4u])))) {
          return false;
        }
      }
      out_len = vlen;
      return true;
    }
  }
  return false;
}

inline bool parse_unsigned_prose_num(std::string_view s, size_t start, double& out_v,
                                     size_t& out_end) {
  const size_t n = s.size();
  if (start >= n || !wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[start]))) {
    return false;
  }
  if (start > 0u) {
    const unsigned char prev = static_cast<unsigned char>(s[start - 1u]);
    if (is_word(prev) || prev == '.' || prev == '-' || prev == ':') return false;
  }
  auto [j, has_comma] = scan_digits_with_commas(s, start);
  if (j < n && s[j] == '.' && j + 1u < n &&
      wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[j + 1u]))) {
    ++j;
    while (j < n && wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[j]))) ++j;
  }
  if (j == start || (j - start) > 64u) return false;
  if (j < n && (is_word(static_cast<unsigned char>(s[j])) || s[j] == '.' || s[j] == ':')) {
    return false;
  }
  double v = 0.0;
  if (!parse_f64_strip_commas(s.substr(start, j - start), has_comma, v) || v < 0.0 || v >= 1e15) {
    return false;
  }
  out_v = v;
  out_end = j;
  return true;
}

inline bool scan_ascii_word(std::string_view s, size_t start, std::string& out_low,
                            size_t& out_end) {
  const size_t n = s.size();
  size_t i = start;
  while (i < n && (s[i] == ' ' || s[i] == '\t')) ++i;
  if (i == start || i >= n) return false;
  const size_t ws = i;
  while (i < n &&
         ((static_cast<unsigned char>(s[i]) >= 'A' && static_cast<unsigned char>(s[i]) <= 'Z') ||
          (static_cast<unsigned char>(s[i]) >= 'a' && static_cast<unsigned char>(s[i]) <= 'z'))) {
    ++i;
  }
  if (i == ws || (i < n && is_word(static_cast<unsigned char>(s[i])))) return false;
  out_low = ascii_lower(s.substr(ws, i - ws));
  out_end = i;
  return true;
}

inline bool text_has_prior_role(std::string_view s) {
  const std::string low = ascii_lower(s);
  const size_t n = low.size();
  for (const std::string_view w : {"prior", "previous"}) {
    size_t pos = 0u;
    while ((pos = low.find(w, pos)) != std::string::npos) {
      const bool ok_l = (pos == 0u || !is_word(static_cast<unsigned char>(low[pos - 1u])));
      const bool ok_r =
          (pos + w.size() >= n || !is_word(static_cast<unsigned char>(low[pos + w.size()])));
      if (ok_l && ok_r) return true;
      pos += w.size();
    }
  }
  return false;
}

inline std::string format_num(double v) {
  const double val = (std::fabs(v) < 1e-12) ? 0.0 : v;
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.6f", val);
  std::string s(buf);
  if (s.find('.') != std::string::npos) {
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
  }
  return (s == "-0") ? std::string("0") : s;
}

inline std::string format_fixed(double v, int dp) {
  const double val = (std::fabs(v) < 1e-12) ? 0.0 : v;
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.*f", dp, val);
  std::string s(buf);
  if (!s.empty() && s[0] == '-') {
    bool all_zero = true;
    for (size_t i = 1u; i < s.size(); ++i) {
      if (s[i] != '0' && s[i] != '.') {
        all_zero = false;
        break;
      }
    }
    if (all_zero) return s.substr(1u);
  }
  return s;
}

inline void extract_prose_ratio_and_date_time(
    std::string_view state,
    std::vector<Measurement>& out_meas,
    std::set<std::string>& out_prose_deltas,
    std::vector<std::pair<size_t, size_t>>& out_ratio_spans) {
  const size_t n = state.size();

  // Rule 4B — Natural Prose Ratios / Error Rates:
  //   `<num> (?:errors?|failures?|timeouts?|drops?|faults?|rejects?|incidents?)
  //    (?:out of|in|across|over|per) <den> (?:requests?|transactions?|samples?|calls?|events?|orders?|tickets?)`
  for (size_t i = 0u; i < n; ++i) {
    if (!wave2_detail::is_ascii_digit(static_cast<unsigned char>(state[i]))) continue;
    double num = 0.0;
    size_t p = 0u;
    if (!parse_unsigned_prose_num(state, i, num, p)) continue;
    std::string w1;
    size_t p1 = 0u;
    if (!scan_ascii_word(state, p, w1, p1) || !is_prose_ratio_num_noun(w1)) continue;
    std::string prep;
    size_t p2 = 0u;
    if (!scan_ascii_word(state, p1, prep, p2)) continue;
    size_t after_prep = p2;
    if (prep == "out") {
      std::string of_w;
      size_t p_of = 0u;
      if (!scan_ascii_word(state, p2, of_w, p_of) || of_w != "of") continue;
      after_prep = p_of;
    } else if (prep != "in" && prep != "across" && prep != "over" && prep != "per") {
      continue;
    }
    size_t den_start = after_prep;
    while (den_start < n && (state[den_start] == ' ' || state[den_start] == '\t')) ++den_start;
    if (den_start == after_prep) continue;
    double den = 0.0;
    size_t p3 = 0u;
    if (!parse_unsigned_prose_num(state, den_start, den, p3) || den <= 0.0) continue;
    std::string w2;
    size_t p4 = 0u;
    if (!scan_ascii_word(state, p3, w2, p4) || !is_prose_ratio_den_noun(w2)) continue;

    out_ratio_spans.emplace_back(i, p4);
    const double pct = (100.0 * num) / den;
    const Unit pct_u{UnitFamily::Pct, 0.01, "%"};
    push_measurement(out_meas, "computed_error_rate_pct", {"computed", "error", "rate", "pct"},
                     pct, pct_u, false, 0.0, {}, /*from_prose=*/true);
    out_prose_deltas.insert("[DELTA] computed_rate: " + format_num(num) + "/" + format_num(den) +
                            " = " + format_fixed(pct, 4) + "%");
    i = (p4 > 0u) ? (p4 - 1u) : p4;
  }

  // Rule 5A — Civil Date (`YYYY-MM-DD`) diffs via shared `days_from_civil`.
  std::map<int64_t, std::string> dates;
  for (size_t i = 0u; i + 10u <= n; ++i) {
    if (i > 0u) {
      const unsigned char prev = static_cast<unsigned char>(state[i - 1u]);
      if (wave2_detail::is_ascii_digit(prev) || prev == '-') continue;
    }
    if (!wave2_detail::looks_like_date_prefix(state, i)) continue;
    if (i + 10u < n && state[i + 10u] == '-') continue;
    const auto y = wave2_detail::parse_u32_digits(state, i, 4u);
    const auto m = wave2_detail::parse_u32_digits(state, i + 5u, 2u);
    const auto d = wave2_detail::parse_u32_digits(state, i + 8u, 2u);
    if (!y || !m || !d) continue;
    const auto days = wave2_detail::days_from_civil(static_cast<int64_t>(*y), *m, *d);
    if (!days) continue;
    dates.emplace(*days, std::string(state.substr(i, 10u)));
    i += 9u;
  }
  if (dates.size() >= 2u) {
    const auto& [min_d, min_s] = *dates.begin();
    const auto& [max_d, max_s] = *std::prev(dates.end());
    const int64_t diff_days = max_d - min_d;
    const Unit day_u{UnitFamily::Time, 86400.0, "d"};
    push_measurement(out_meas, "elapsed_days",
                     {"elapsed", "days", "window", "within", "soak", "sla", "age", "return"},
                     static_cast<double>(diff_days), day_u, false, 0.0, {}, /*from_prose=*/true);
    out_prose_deltas.insert("[DELTA] elapsed_days: " + max_s + " - " + min_s + " = " +
                            std::to_string(diff_days) + " days");
  }

  // Rule 5B — UTC Clock (`HH:MM`) diffs via shared `parse_hhmm`.
  std::map<int64_t, std::string> times;
  for (size_t i = 0u; i < n; ++i) {
    if (!wave2_detail::is_ascii_digit(static_cast<unsigned char>(state[i]))) continue;
    if (i > 0u) {
      const unsigned char prev = static_cast<unsigned char>(state[i - 1u]);
      if (prev != 'T' && prev != 't' && (is_word(prev) || prev == ':')) continue;
    }
    size_t p = i;
    const auto mins = wave2_detail::parse_hhmm(state, p);
    if (!mins) continue;
    if (p < n) {
      const unsigned char nxt = static_cast<unsigned char>(state[p]);
      if (nxt != 'Z' && nxt != 'z' && nxt != ':' && is_word(nxt)) continue;
    }
    times.emplace(*mins, std::string(state.substr(i, p - i)));
    // Skip optional `:SS` suffix so `14:10:30` does not re-match `10:30`.
    if (p + 3u <= n && state[p] == ':' &&
        wave2_detail::is_ascii_digit(static_cast<unsigned char>(state[p + 1u])) &&
        wave2_detail::is_ascii_digit(static_cast<unsigned char>(state[p + 2u]))) {
      p += 3u;
    }
    i = (p > 0u) ? (p - 1u) : p;
  }
  if (times.size() >= 2u) {
    const auto& [min_m, min_s] = *times.begin();
    const auto& [max_m, max_s] = *std::prev(times.end());
    const int64_t diff_min = max_m - min_m;
    const Unit min_u{UnitFamily::Time, 60.0, "min"};
    push_measurement(out_meas, "elapsed_minutes",
                     {"elapsed", "minutes", "time", "duration", "window", "within", "soak", "sla"},
                     static_cast<double>(diff_min), min_u, false, 0.0, {}, /*from_prose=*/true);
    out_prose_deltas.insert("[DELTA] elapsed_time: " + max_s + " - " + min_s + " = " +
                            std::to_string(diff_min) + " min");
  }
}

inline void extract_prose_measurements(
    std::string_view state,
    const std::vector<std::pair<size_t, size_t>>& skip_spans,
    std::vector<Measurement>& out_meas) {
  const bool strip_current = !text_has_prior_role(state);
  const auto inside_skip = [&](size_t abs_pos) noexcept {
    for (const auto& [s, e] : skip_spans) {
      if (abs_pos >= s && abs_pos < e) return true;
    }
    return false;
  };

  size_t line_base = 0u;
  while (line_base <= state.size()) {
    const size_t nl = state.find('\n', line_base);
    std::string_view line =
        (nl == std::string_view::npos) ? state.substr(line_base) : state.substr(line_base, nl - line_base);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1u);
    const std::string low = ascii_lower(line);
    const size_t ln = low.size();
    size_t p = 0u;
    while (p < ln) {
      size_t vlen = 0u;
      if (!match_prose_verb(low, p, vlen)) {
        ++p;
        continue;
      }
      size_t after = p + vlen;
      if (after >= ln || (line[after] != ' ' && line[after] != '\t')) {
        p += vlen;
        continue;
      }
      while (after < ln && (line[after] == ' ' || line[after] == '\t')) ++after;
      if (after >= ln || inside_skip(line_base + after)) {
        p += vlen;
        continue;
      }
      double v = 0.0;
      Unit u{};
      size_t vend = 0u;
      if (!parse_num_and_unit(line, after, /*allow_leading_dollar=*/true, v, u, vend)) {
        p += vlen;
        continue;
      }
      if (vend < ln && (is_word(static_cast<unsigned char>(line[vend])) ||
                        (line[vend] == '-' && vend + 1u < ln &&
                         wave2_detail::is_ascii_digit(static_cast<unsigned char>(line[vend + 1u]))))) {
        p = vend;
        continue;
      }
      // Scan backwards from verb start for 1..4 lowercase alpha/underscore words.
      size_t b = p;
      while (b > 0u && (line[b - 1u] == ' ' || line[b - 1u] == '\t')) --b;
      std::vector<std::string> rev_words;
      while (b > 0u && rev_words.size() < 8u) {
        if (line[b - 1u] == ' ' || line[b - 1u] == '\t' || line[b - 1u] == '-') {
          --b;
          continue;
        }
        if (!is_word(static_cast<unsigned char>(line[b - 1u]))) break;
        const size_t we = b;
        while (b > 0u && is_word(static_cast<unsigned char>(line[b - 1u]))) --b;
        const std::string w = ascii_lower(line.substr(b, we - b));
        bool has_alpha = false;
        for (unsigned char ch : w) {
          if (ch >= 'a' && ch <= 'z') {
            has_alpha = true;
            break;
          }
        }
        if (!has_alpha || is_prose_key_stop_word(w)) break;
        rev_words.push_back(w);
      }
      if (!rev_words.empty()) {
        std::vector<std::string> words(rev_words.rbegin(), rev_words.rend());
        size_t first = 0u;
        while (first < words.size() && is_prose_leading_article(words[first], strip_current)) {
          ++first;
        }
        if (first < words.size()) {
          const size_t avail = words.size() - first;
          const size_t take_from = (avail > 4u) ? (words.size() - 4u) : first;
          std::string phrase;
          for (size_t wi = take_from; wi < words.size(); ++wi) {
            if (!phrase.empty()) phrase.push_back('_');
            phrase.append(words[wi]);
          }
          std::string norm_key = normalize_display_key(phrase);
          auto tokens = key_tokens(norm_key, false);
          push_measurement(out_meas, std::move(norm_key), std::move(tokens), v, u,
                           false, 0.0, {}, /*from_prose=*/true);
        }
      }
      p = vend;
    }
    if (nl == std::string_view::npos) break;
    line_base = nl + 1u;
  }
}

inline std::vector<Measurement> extract_state_measurements(
    std::string_view state,
    std::set<std::string>* out_prose_deltas = nullptr) {
  std::vector<Measurement> out;
  const size_t n = state.size();

  // 1. JSON `"key": value` (numeric or quoted numeric+unit).
  size_t i = 0u;
  while (i < n) {
    if (state[i] == '"') {
      const size_t ks = i + 1u;
      size_t ke = ks;
      while (ke < n && state[ke] != '"' && state[ke] != '\n' && state[ke] != '\r') {
        if (state[ke] == '\\' && ke + 1u < n) ke += 2u;
        else ++ke;
      }
      if (ke < n && state[ke] == '"' && ke > ks && (ke - ks) <= 80u) {
        size_t p = ke + 1u;
        while (p < n && (state[p] == ' ' || state[p] == '\t')) ++p;
        if (p < n && state[p] == ':') {
          ++p;
          while (p < n && (state[p] == ' ' || state[p] == '\t')) ++p;
          const std::string_view key_raw = state.substr(ks, ke - ks);
          std::string norm_key = normalize_display_key(key_raw);
          auto tokens = key_tokens(key_raw, false);
          if (p < n && state[p] == '"') {
            const size_t vs = p + 1u;
            size_t ve = vs;
            while (ve < n && state[ve] != '"' && state[ve] != '\n') ++ve;
            if (ve < n && state[ve] == '"') {
              double v = 0.0;
              Unit u{};
              bool has_pre = false;
              double pre_v = 0.0;
              Unit pre_u{};
              if (parse_strict_measurement(state.substr(vs, ve - vs), v, u, &has_pre, &pre_v,
                                           &pre_u)) {
                push_measurement(out, std::move(norm_key), std::move(tokens), v, u, has_pre,
                                 pre_v, pre_u);
              }
              i = ve + 1u;
              continue;
            }
          } else {
            double v = 0.0;
            Unit u{};
            size_t end = 0u;
            if (parse_num_and_unit(state, p, true, v, u, end)) {
              if (end >= n || state[end] == ',' || state[end] == '}' || state[end] == ']' ||
                  state[end] == ')' || state[end] == ';' || state[end] == ' ' ||
                  state[end] == '\t' || state[end] == '\r' || state[end] == '\n') {
                push_measurement(out, std::move(norm_key), std::move(tokens), v, u);
                i = end;
                continue;
              }
            }
          }
        }
        i = ke + 1u;
        continue;
      }
    }
    ++i;
  }

  // 2. Markdown table rows (`| key | 14.5 days |`).
  const auto lines = split_lines(state);
  for (const auto line : lines) {
    if (line.find('|') == std::string_view::npos) continue;
    std::vector<std::string_view> cells;
    size_t pos = 0u;
    while (pos <= line.size()) {
      const size_t bar = line.find('|', pos);
      const std::string_view raw =
          (bar == std::string_view::npos) ? line.substr(pos) : line.substr(pos, bar - pos);
      const std::string_view tr = trim_ascii(raw);
      if (!tr.empty()) cells.push_back(tr);
      if (bar == std::string_view::npos) break;
      pos = bar + 1u;
    }
    if (cells.size() < 2u) continue;
    bool is_sep = true;
    for (const auto c : cells) {
      for (char ch : c) {
        if (ch != '-' && ch != ':' && ch != ' ') {
          is_sep = false;
          break;
        }
      }
      if (!is_sep) break;
    }
    if (is_sep) continue;
    for (size_t ci = 0u; ci + 1u < cells.size(); ++ci) {
      double dummy_v = 0.0;
      Unit dummy_u{};
      if (parse_strict_measurement(cells[ci], dummy_v, dummy_u)) continue;
      double v = 0.0;
      Unit u{};
      bool has_pre = false;
      double pre_v = 0.0;
      Unit pre_u{};
      if (parse_strict_measurement(cells[ci + 1u], v, u, &has_pre, &pre_v, &pre_u)) {
        push_measurement(out, normalize_display_key(cells[ci]), key_tokens(cells[ci], false), v, u,
                         has_pre, pre_v, pre_u);
      }
    }
  }

  // 3. Inline `key: value [unit]` and `key=value [unit]`.
  for (const auto line : lines) {
    const size_t ln = line.size();
    size_t p = 0u;
    while (p < ln) {
      const char c = line[p];
      if (c == ':' || c == '=') {
        if (c == '=') {
          const char prev = (p > 0u) ? line[p - 1u] : '\0';
          const char next = (p + 1u < ln) ? line[p + 1u] : '\0';
          if (prev == '<' || prev == '>' || prev == '=' || prev == '!' || next == '=') {
            ++p;
            continue;
          }
        }
        size_t prev_ns = p;
        while (prev_ns > 0u && (line[prev_ns - 1u] == ' ' || line[prev_ns - 1u] == '\t')) --prev_ns;
        if (prev_ns > 0u && line[prev_ns - 1u] == '"') {
          ++p;
          continue;
        }
        double v = 0.0;
        Unit u{};
        bool has_pre = false;
        double pre_v = 0.0;
        Unit pre_u{};
        size_t end = 0u;
        if (parse_measurement_expr(line, p + 1u, true, v, u, has_pre, pre_v, pre_u, end)) {
          if (end >= ln || !is_word(static_cast<unsigned char>(line[end]))) {
            auto [norm_key, tokens] = extract_preceding_key(line, p, false);
            push_measurement(out, std::move(norm_key), std::move(tokens), v, u, has_pre, pre_v,
                             pre_u);
            p = end;
            continue;
          }
        }
      }
      ++p;
    }
  }

  // 4B & 5. Natural prose ratios + civil-date (`YYYY-MM-DD`) & UTC-clock (`HH:MM`) diffs.
  std::set<std::string> local_prose_deltas;
  auto& prose_deltas = out_prose_deltas ? *out_prose_deltas : local_prose_deltas;
  std::vector<std::pair<size_t, size_t>> ratio_spans;
  extract_prose_ratio_and_date_time(state, out, prose_deltas, ratio_spans);

  // 4A. Natural prose measurements (`<1..4 words> <verb> <number>[unit]`).
  extract_prose_measurements(state, ratio_spans, out);

  return out;
}

inline bool match_word_op(std::string_view low, size_t pos, size_t& out_len,
                          bool& out_is_between, CmpOp& out_op) noexcept {
  if (pos > 0u && is_word(static_cast<unsigned char>(low[pos - 1u]))) return false;
  struct WordOp {
    std::string_view pat;
    bool is_between;
    CmpOp op;
  };
  static constexpr WordOp kWordOps[] = {
      {"no more than", false, CmpOp::Le},
      {"no less than", false, CmpOp::Ge},
      {"greater than", false, CmpOp::Gt},
      {"less than", false, CmpOp::Lt},
      {"more than", false, CmpOp::Gt},
      {"exceeding", false, CmpOp::Gt},
      {"at most", false, CmpOp::Le},
      {"at least", false, CmpOp::Ge},
      {"maximum", false, CmpOp::Le},
      {"minimum", false, CmpOp::Ge},
      {"between", true, CmpOp::Le},
      {"exceeds", false, CmpOp::Gt},
      {"exceed", false, CmpOp::Gt},
      {"within", false, CmpOp::Le},
      {"under", false, CmpOp::Lt},
      {"below", false, CmpOp::Lt},
      {"above", false, CmpOp::Gt},
      {"over", false, CmpOp::Gt},
      {"max", false, CmpOp::Le},
      {"min", false, CmpOp::Ge},
  };
  for (const auto& entry : kWordOps) {
    const size_t plen = entry.pat.size();
    if (pos + plen <= low.size() && low.substr(pos, plen) == entry.pat) {
      if (pos + plen >= low.size() || !is_word(static_cast<unsigned char>(low[pos + plen]))) {
        out_len = plen;
        out_is_between = entry.is_between;
        out_op = entry.op;
        return true;
      }
    }
  }
  return false;
}

inline void extract_thresholds_from_text(std::string_view text, std::vector<Threshold>& out) {
  for (const auto line : split_lines(text)) {
    const std::string low = ascii_lower(line);
    const size_t ln = low.size();
    size_t p = 0u;
    while (p < ln) {
      size_t op_len = 0u;
      bool matched = false;
      bool is_between = false;
      CmpOp op = CmpOp::Le;
      if (p + 2u <= ln && low.substr(p, 2u) == "<=") {
        matched = true;
        op_len = 2u;
        op = CmpOp::Le;
      } else if (p + 2u <= ln && low.substr(p, 2u) == ">=") {
        matched = true;
        op_len = 2u;
        op = CmpOp::Ge;
      } else if (low[p] == '<') {
        if (p + 1u < ln &&
            ((low[p + 1u] >= 'a' && low[p + 1u] <= 'z') ||
             (low[p + 1u] >= 'A' && low[p + 1u] <= 'Z'))) {
          ++p;
          continue;
        }
        matched = true;
        op_len = 1u;
        op = CmpOp::Lt;
      } else if (low[p] == '>') {
        if (p > 0u && (low[p - 1u] == '-' || low[p - 1u] == '=')) {
          ++p;
          continue;
        }
        matched = true;
        op_len = 1u;
        op = CmpOp::Gt;
      } else if (match_word_op(low, p, op_len, is_between, op)) {
        matched = true;
      }

      if (!matched) {
        ++p;
        continue;
      }
      size_t after = p + op_len;
      while (after < ln && (low[after] == ' ' || low[after] == '\t')) ++after;
      if (after < ln && (low[after] == ':' || low[after] == '=')) ++after;
      bool is_delta_only = false;
      auto [norm_key, tokens] = extract_preceding_key(line, p, true, &is_delta_only);
      if ((norm_key.empty() || tokens.empty()) && !is_delta_only) {
        p += op_len;
        continue;
      }
      if (!is_between) {
        double v = 0.0;
        Unit u{};
        size_t end = 0u;
        if (parse_num_and_unit(line, after, true, v, u, end)) {
          if (!is_unlabeled_calendar_year(tokens, v, u)) {
            out.push_back({std::move(norm_key), std::move(tokens), op, v, u, is_delta_only});
          }
          p = end;
          continue;
        }
      } else {
        double v1 = 0.0;
        Unit u1{};
        size_t mid = 0u;
        if (parse_num_and_unit(line, after, true, v1, u1, mid)) {
          size_t q = mid;
          while (q < ln && (low[q] == ' ' || low[q] == '\t')) ++q;
          if (q + 3u <= ln && low.substr(q, 3u) == "and" &&
              (q + 3u >= ln || !is_word(static_cast<unsigned char>(low[q + 3u])))) {
            double v2 = 0.0;
            Unit u2{};
            size_t end = 0u;
            if (parse_num_and_unit(line, q + 3u, true, v2, u2, end)) {
              if (u1.family == UnitFamily::None && u2.family != UnitFamily::None) u1 = u2;
              out.push_back({norm_key, tokens, CmpOp::Ge, v1, u1, is_delta_only});
              out.push_back({std::move(norm_key), std::move(tokens), CmpOp::Le, v2, u2, is_delta_only});
              p = end;
              continue;
            }
          }
        }
      }
      p += op_len;
    }
  }
}

inline bool convert_state_to_thresh_unit(const Measurement& m, const Threshold& th,
                                         double& out_val) noexcept {
  if (m.unit.family == th.unit.family) {
    out_val = m.value * (m.unit.scale / th.unit.scale);
    return true;
  }
  if (m.unit.family == UnitFamily::None && th.unit.family == UnitFamily::Pct &&
      m.value >= 0.0 && m.value <= 1.0) {
    out_val = m.value * 100.0;
    return true;
  }
  if (m.unit.family == UnitFamily::Pct && th.unit.family == UnitFamily::None &&
      th.value >= 0.0 && th.value <= 1.0) {
    out_val = m.value * 0.01;
    return true;
  }
  return false;
}

inline bool convert_delta_to_thresh_unit(const DeltaCandidate& d, const Threshold& th,
                                         double& out_val, double& out_disp_val,
                                         Unit& out_disp_unit) noexcept {
  if (d.unit.family == th.unit.family) {
    out_val = d.diff * (d.unit.scale / th.unit.scale);
    out_disp_val = d.diff;
    out_disp_unit = d.unit;
    return true;
  }
  if (d.unit.family == UnitFamily::None && th.unit.family == UnitFamily::Pct &&
      d.base_v >= 0.0 && d.base_v <= 1.0 && d.cand_v >= 0.0 && d.cand_v <= 1.0) {
    out_val = d.diff * 100.0;
    out_disp_val = out_val;
    out_disp_unit = {UnitFamily::Pct, 0.01, "%"};
    return true;
  }
  if (d.unit.family == UnitFamily::Pct && th.unit.family == UnitFamily::None &&
      th.value >= 0.0 && th.value <= 1.0) {
    out_val = d.diff * 0.01;
    out_disp_val = d.diff;
    out_disp_unit = d.unit;
    return true;
  }
  if (th.unit.family == UnitFamily::Pct && d.unit.family != UnitFamily::Pct &&
      std::fabs(d.base_v) > 1e-12) {
    const double rel_pct = (d.diff / std::fabs(d.base_v)) * 100.0;
    out_val = rel_pct;
    out_disp_val = rel_pct;
    out_disp_unit = {UnitFamily::Pct, 0.01, "%"};
    return true;
  }
  return false;
}

inline std::string format_signed(double v) {
  if (std::fabs(v) < 1e-9) return "0";
  if (v > 0.0) return "+" + format_num(v);
  return "-" + format_num(-v);
}

// Tokens too generic to establish a cross-key match on their own without an exact `norm_key`
// match or at least one distinctive non-generic overlapping token.
inline bool is_generic_token(std::string_view t) noexcept {
  static constexpr std::string_view kGeneric[] = {
      "pct",   "ms",      "sec",    "min",     "max",       "rate",     "lag",
      "err",   "days",    "usd",    "qty",     "val",       "num",      "score",
      "count", "total",   "size",   "time",    "level",     "ratio",    "limit",
      "cap",   "avg",     "id",     "status",
      "state", "data",    "value",  "metric",  "threshold", "check",    "rule",
      "item",  "case",    "unit",   "units",   "amount",    "percent",  "hours",
      "seconds", "minutes",
  };
  for (const auto g : kGeneric) {
    if (t == g) return true;
  }
  return false;
}

inline bool is_marker_left_boundary(std::string_view s, size_t pos) noexcept {
  if (pos == 0u) return true;
  const unsigned char prev = static_cast<unsigned char>(s[pos - 1u]);
  return !is_word(prev) && prev != '-' && prev != '.';
}

inline bool match_numbered_example(std::string_view low, size_t pos) noexcept {
  constexpr std::string_view kPrefix = "example ";
  const size_t n = low.size();
  if (pos + kPrefix.size() <= n && low.substr(pos, kPrefix.size()) == kPrefix) {
    size_t j = pos + kPrefix.size();
    const size_t d0 = j;
    while (j < n && wave2_detail::is_ascii_digit(static_cast<unsigned char>(low[j]))) ++j;
    if (j > d0 && j < n && (low[j] == ':' || low[j] == '.')) return true;
  }
  return false;
}

inline bool match_option_example_marker(std::string_view low, size_t pos) noexcept {
  const size_t n = low.size();
  if (pos + 9u <= n && low.substr(pos, 9u) == "examples:") return true;
  if (pos + 8u <= n && low.substr(pos, 8u) == "example:") return true;
  if (match_numbered_example(low, pos)) return true;
  if (pos + 4u <= n && low.substr(pos, 4u) == "e.g." &&
      (pos + 4u >= n || !is_alnum(static_cast<unsigned char>(low[pos + 4u])))) {
    return true;
  }
  return false;
}

inline bool find_first_example_header(std::string_view low, size_t& out_pos) noexcept {
  const size_t n = low.size();
  for (size_t p = 0u; p < n; ++p) {
    if (!is_marker_left_boundary(low, p)) continue;
    if (p + 11u <= n && low.substr(p, 11u) == "### example") {
      out_pos = p;
      return true;
    }
    if (p + 9u <= n && low.substr(p, 9u) == "examples:") {
      out_pos = p;
      return true;
    }
    if (p + 9u <= n && low.substr(p, 9u) == "example 1" &&
        (p + 9u >= n || !is_word(static_cast<unsigned char>(low[p + 9u])))) {
      out_pos = p;
      return true;
    }
  }
  return false;
}

inline bool find_last_delim_end(std::string_view low, size_t start,
                                const std::string_view* delims, size_t n_delims,
                                size_t& out_end) noexcept {
  const size_t n = low.size();
  bool found = false;
  size_t best_pos = 0u;
  size_t best_end = 0u;
  for (size_t p = start; p < n; ++p) {
    if (!is_marker_left_boundary(low, p)) continue;
    for (size_t di = 0u; di < n_delims; ++di) {
      const std::string_view d = delims[di];
      if (p + d.size() <= n && low.substr(p, d.size()) == d) {
        const size_t end = p + d.size();
        if (!found || p > best_pos || (p == best_pos && end > best_end)) {
          found = true;
          best_pos = p;
          best_end = end;
        }
      }
    }
  }
  if (found) out_end = best_end;
  return found;
}

// If `state` contains a few-shot example header, slice after the last target-case delimiter
// following that header (Tier-1 unambiguous delimiters take priority over `query:`/`input:`).
inline std::string_view isolate_target_state(std::string_view state) {
  const std::string low = ascii_lower(state);
  size_t hdr_pos = 0u;
  if (!find_first_example_header(low, hdr_pos)) return state;
  static constexpr std::string_view kTier1[] = {
      "now decide this input:",
      "current case:",
      "target case:",
      "new case:",
      "actual case:",
      "actual input:",
      "test case:",
      "test input:",
  };
  size_t end = 0u;
  if (find_last_delim_end(low, hdr_pos, kTier1, sizeof(kTier1) / sizeof(kTier1[0]), end)) {
    return state.substr(end);
  }
  static constexpr std::string_view kTier2[] = {"query:", "input:"};
  if (find_last_delim_end(low, hdr_pos, kTier2, sizeof(kTier2) / sizeof(kTier2[0]), end)) {
    return state.substr(end);
  }
  return state;
}

// Slice `ask` before the first trailing worked-example block.
inline std::string_view strip_ask_examples(std::string_view ask) {
  const std::string low = ascii_lower(ask);
  const size_t n = low.size();
  for (size_t p = 0u; p < n; ++p) {
    if (!is_marker_left_boundary(low, p)) continue;
    if (p + 11u <= n && low.substr(p, 11u) == "### example") return ask.substr(0u, p);
    if (p + 9u <= n && low.substr(p, 9u) == "examples:") return ask.substr(0u, p);
    if (p + 10u <= n && low.substr(p, 9u) == "example 1" &&
        (low[p + 9u] == ':' || low[p + 9u] == '.')) {
      return ask.substr(0u, p);
    }
  }
  return ask;
}

// Strip parenthetical or trailing worked-example spans from an option description.
inline std::string strip_option_examples(std::string_view desc) {
  const std::string low = ascii_lower(desc);
  const size_t n = desc.size();
  std::string out;
  out.reserve(n);
  size_t i = 0u;
  size_t paren_depth = 0u;
  while (i < n) {
    if (desc[i] == '(') {
      size_t j = i + 1u;
      while (j < n && (desc[j] == ' ' || desc[j] == '\t')) ++j;
      if (match_option_example_marker(low, j)) {
        size_t depth = 1u;
        size_t k = i + 1u;
        while (k < n && depth > 0u) {
          if (desc[k] == '(') ++depth;
          else if (desc[k] == ')') --depth;
          ++k;
        }
        i = k;
        continue;
      }
      ++paren_depth;
      out.push_back(desc[i]);
      ++i;
      continue;
    }
    if (desc[i] == ')') {
      if (paren_depth > 0u) --paren_depth;
      out.push_back(desc[i]);
      ++i;
      continue;
    }
    if (is_marker_left_boundary(low, i) && match_option_example_marker(low, i)) {
      if (paren_depth > 0u) {
        size_t nested = 0u;
        size_t k = i;
        while (k < n) {
          if (desc[k] == '(') {
            ++nested;
          } else if (desc[k] == ')') {
            if (nested == 0u) break;
            --nested;
          }
          ++k;
        }
        i = k;
        continue;
      }
      break;
    }
    out.push_back(desc[i]);
    ++i;
  }
  return out;
}

inline std::string format_signed_1dp_pct(double v) {
  if (std::fabs(v) < 0.05) return "0.0%";
  const std::string s = format_fixed(std::fabs(v), 1);
  return (v > 0.0) ? ("+" + s + "%") : ("-" + s + "%");
}

inline std::string format_signed_trim_dp(double v, int dp) {
  if (std::fabs(v) < 1e-9) return "0";
  std::string s = format_fixed(std::fabs(v), dp);
  if (s.find('.') != std::string::npos) {
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
  }
  if (s == "0") return s;
  return (v > 0.0) ? ("+" + s) : ("-" + s);
}

enum class CohortSide : uint8_t { Base = 0, Cand = 1 };

inline bool role_side(std::string_view tok, CohortSide& out) noexcept {
  if (tok == "baseline" || tok == "control" || tok == "prior" || tok == "previous" ||
      tok == "before") {
    out = CohortSide::Base;
    return true;
  }
  if (tok == "canary" || tok == "current" || tok == "treatment" || tok == "new" ||
      tok == "after") {
    out = CohortSide::Cand;
    return true;
  }
  return false;
}

inline bool classify_cohort_role(const std::vector<std::string>& tokens, CohortSide& out_side,
                                 std::string& out_role, std::string& out_metric_key) {
  bool found = false;
  size_t r_idx = 0u;
  CohortSide side = CohortSide::Base;
  for (size_t i = 0u; i < tokens.size(); ++i) {
    CohortSide s{};
    if (role_side(tokens[i], s)) {
      if (found) return false;
      found = true;
      r_idx = i;
      side = s;
    }
  }
  if (!found) return false;
  std::string key;
  for (size_t i = 0u; i < tokens.size(); ++i) {
    if (i == r_idx) continue;
    if (!key.empty()) key.push_back('_');
    key.append(tokens[i]);
  }
  if (key.empty()) return false;
  out_side = side;
  out_role = tokens[r_idx];
  out_metric_key = std::move(key);
  return true;
}

inline bool convert_pair_units(const Measurement& base, const Measurement& cand, double& out_base_v,
                               double& out_cand_v, Unit& out_unit) noexcept {
  if (base.unit.family == cand.unit.family) {
    out_base_v = base.value;
    out_cand_v = cand.value * (cand.unit.scale / base.unit.scale);
    out_unit = base.unit;
    return true;
  }
  const Unit pct_u{UnitFamily::Pct, 0.01, "%"};
  if (base.unit.family == UnitFamily::Pct && cand.unit.family == UnitFamily::None &&
      cand.value >= 0.0 && cand.value <= 1.0) {
    out_base_v = base.value;
    out_cand_v = cand.value * 100.0;
    out_unit = pct_u;
    return true;
  }
  if (base.unit.family == UnitFamily::None && cand.unit.family == UnitFamily::Pct &&
      base.value >= 0.0 && base.value <= 1.0) {
    out_base_v = base.value * 100.0;
    out_cand_v = cand.value;
    out_unit = pct_u;
    return true;
  }
  return false;
}

inline void emit_pair_delta(const std::string& metric_key, const std::string& base_role,
                            double base_v, const std::string& cand_role, double cand_v,
                            Unit eff_unit, bool fixed_4dp, std::set<std::string>& facts) {
  const double diff = cand_v - base_v;
  const char* delta_unit = (eff_unit.family == UnitFamily::Pct) ? "pp" : eff_unit.label;
  const std::string cand_s = fixed_4dp ? format_fixed(cand_v, 4) : format_num(cand_v);
  const std::string base_s = fixed_4dp ? format_fixed(base_v, 4) : format_num(base_v);
  const std::string diff_s = fixed_4dp ? format_signed_trim_dp(diff, 4) : format_signed(diff);
  std::string rel_suffix;
  if (std::fabs(base_v) > 1e-12) {
    const double rel_pct = (diff / std::fabs(base_v)) * 100.0;
    rel_suffix = ", " + format_signed_1dp_pct(rel_pct);
  }
  facts.insert("[DELTA] " + metric_key + ": " + cand_role + " " + cand_s + eff_unit.label +
               " vs " + base_role + " " + base_s + eff_unit.label + " (delta " + diff_s +
               delta_unit + rel_suffix + ")");
}

inline bool is_count_rate_disqualifier(std::string_view t) noexcept {
  return t == "rate" || t == "pct" || t == "percent" || t == "percentage" || t == "ratio" ||
         t == "budget" || t == "limit" || t == "threshold";
}

inline void extract_delta_facts(const std::vector<Measurement>& measurements,
                                std::set<std::string>& facts,
                                std::vector<DeltaCandidate>& out_deltas,
                                std::set<std::string>* prose_deltas = nullptr) {
  struct PairedEntry {
    bool has_base = false;
    std::string base_role;
    const Measurement* base_m = nullptr;
    bool has_cand = false;
    std::string cand_role;
    const Measurement* cand_m = nullptr;
  };
  struct CountEntry {
    bool has_num = false;
    double num = 0.0;
    bool has_den = false;
    double den = 0.0;
    bool has_side = false;
    CohortSide side = CohortSide::Base;
  };

  std::map<std::string, PairedEntry> paired;
  std::map<std::string, CountEntry> counts;

  for (const auto& m : measurements) {
    if (m.has_pre_arrow) {
      Measurement pre_m{m.norm_key, m.tokens, m.pre_value, m.pre_unit, false, 0.0, {}};
      double base_v = 0.0;
      double cand_v = 0.0;
      Unit eff_u{};
      if (convert_pair_units(pre_m, m, base_v, cand_v, eff_u)) {
        emit_pair_delta(m.norm_key, "baseline", base_v, "canary", cand_v, eff_u, false, facts);
        out_deltas.push_back({m.norm_key, m.tokens, base_v, cand_v, cand_v - base_v, eff_u});
      }
    }

    CohortSide side{};
    std::string role_name;
    std::string metric_key;
    if (classify_cohort_role(m.tokens, side, role_name, metric_key)) {
      auto& entry = paired[metric_key];
      if (side == CohortSide::Base) {
        entry.has_base = true;
        entry.base_role = role_name;
        entry.base_m = &m;
      } else {
        entry.has_cand = true;
        entry.cand_role = role_name;
        entry.cand_m = &m;
      }
    }

    if (m.unit.family == UnitFamily::None && m.value >= 0.0 && m.value <= 1e12 &&
        std::floor(m.value) == m.value) {
      bool disq = false;
      bool is_num = false;
      bool has_sample = false;
      bool has_size = false;
      bool has_den_word = false;
      bool has_den_disq = false;
      for (const auto& t : m.tokens) {
        if (is_count_rate_disqualifier(t)) {
          disq = true;
          break;
        }
        if (t == "errors" || t == "error" || t == "failed" || t == "failures") is_num = true;
        if (t == "sample") has_sample = true;
        if (t == "size") has_size = true;
        if (t == "requests" || t == "total" || t == "samples") has_den_word = true;
        if (t == "cost" || t == "time" || t == "ms") has_den_disq = true;
      }
      if (!disq) {
        const bool is_den = !is_num && !has_den_disq && (has_den_word || (has_sample && has_size));
        if (is_num || is_den) {
          std::string scope;
          bool has_side = false;
          CohortSide c_side = CohortSide::Base;
          size_t role_cnt = 0u;
          for (const auto& t : m.tokens) {
            CohortSide s{};
            if (role_side(t, s)) {
              ++role_cnt;
              scope = t;
              has_side = true;
              c_side = s;
            }
          }
          if (role_cnt <= 1u) {
            auto& ce = counts[scope];
            if (has_side) {
              ce.has_side = true;
              ce.side = c_side;
            }
            if (is_num) {
              ce.has_num = true;
              ce.num = m.value;
            } else if (m.value > 0.0) {
              ce.has_den = true;
              ce.den = m.value;
            }
          }
        }
      }
    }
  }

  for (const auto& [metric_key, e] : paired) {
    if (!e.has_base || !e.has_cand) continue;
    double base_v = 0.0;
    double cand_v = 0.0;
    Unit eff_u{};
    if (!convert_pair_units(*e.base_m, *e.cand_m, base_v, cand_v, eff_u)) continue;
    const bool is_prose_pair = (e.base_m->from_prose || e.cand_m->from_prose);
    emit_pair_delta(metric_key, e.base_role, base_v, e.cand_role, cand_v, eff_u, false,
                    (is_prose_pair && prose_deltas) ? *prose_deltas : facts);
    out_deltas.push_back({metric_key, key_tokens(metric_key, false), base_v, cand_v,
                          cand_v - base_v, eff_u});
  }

  bool has_base_rate = false;
  std::string base_rate_role;
  double base_rate_val = 0.0;
  bool has_cand_rate = false;
  std::string cand_rate_role;
  double cand_rate_val = 0.0;
  for (const auto& [scope, ce] : counts) {
    if (!ce.has_num || !ce.has_den || ce.den <= 0.0 || ce.num > ce.den) continue;
    const double rate_pct = (ce.num / ce.den) * 100.0;
    const std::string label =
        scope.empty() ? std::string("computed_rate") : (scope + "_computed_rate");
    facts.insert("[DELTA] " + label + ": " + format_num(ce.num) + "/" + format_num(ce.den) +
                 " = " + format_fixed(rate_pct, 4) + "%");
    if (ce.has_side) {
      if (ce.side == CohortSide::Base) {
        has_base_rate = true;
        base_rate_role = scope;
        base_rate_val = rate_pct;
      } else {
        has_cand_rate = true;
        cand_rate_role = scope;
        cand_rate_val = rate_pct;
      }
    }
  }
  if (has_base_rate && has_cand_rate) {
    const Unit pct_u{UnitFamily::Pct, 0.01, "%"};
    emit_pair_delta("computed_rate", base_rate_role, base_rate_val, cand_rate_role, cand_rate_val,
                    pct_u, true, facts);
    out_deltas.push_back({"computed_rate", {"computed", "rate"}, base_rate_val, cand_rate_val,
                          cand_rate_val - base_rate_val, pct_u});
  }
}

}  // namespace compare_detail

// Extract up to 12 deterministic, sorted, domain-agnostic `[COMPARE]` numeric-comparison and
// `[DELTA]` paired telemetry facts matching Rust `wave2.rs::extract_compare_facts` byte-for-byte.
[[nodiscard]] inline std::string extract_compare_facts(
    std::string_view state,
    std::string_view ask,
    const std::vector<std::pair<std::string, std::string>>& options) {
  const std::string_view target_state = compare_detail::isolate_target_state(state);
  std::set<std::string> prose_deltas;
  const auto measurements = compare_detail::extract_state_measurements(target_state, &prose_deltas);
  if (measurements.empty() && prose_deltas.empty()) return {};

  std::set<std::string> facts;
  std::vector<compare_detail::DeltaCandidate> deltas;
  compare_detail::extract_delta_facts(measurements, facts, deltas, &prose_deltas);
  size_t prose_delta_added = 0u;
  for (const auto& pd : prose_deltas) {
    if (prose_delta_added >= kProseDeltaFactsMax) break;
    if (facts.insert(pd).second) ++prose_delta_added;
  }

  std::vector<compare_detail::Threshold> thresholds;
  const std::string_view clean_ask = compare_detail::strip_ask_examples(ask);
  compare_detail::extract_thresholds_from_text(clean_ask, thresholds);
  for (const auto& [k, desc] : options) {
    (void)k;
    if (!desc.empty()) {
      const std::string clean_desc = compare_detail::strip_option_examples(desc);
      if (!clean_desc.empty()) {
        compare_detail::extract_thresholds_from_text(clean_desc, thresholds);
      }
    }
  }

  struct MatchScore {
    uint8_t exact{0};
    size_t dist_cnt{0};
    size_t dist_len{0};
    size_t overlap_cnt{0};
    size_t overlap_len{0};
    int64_t neg_extra{0};
    bool operator>(const MatchScore& o) const noexcept {
      if (exact != o.exact) return exact > o.exact;
      if (dist_cnt != o.dist_cnt) return dist_cnt > o.dist_cnt;
      if (dist_len != o.dist_len) return dist_len > o.dist_len;
      if (overlap_cnt != o.overlap_cnt) return overlap_cnt > o.overlap_cnt;
      if (overlap_len != o.overlap_len) return overlap_len > o.overlap_len;
      return neg_extra > o.neg_extra;
    }
    bool operator==(const MatchScore& o) const noexcept {
      return exact == o.exact && dist_cnt == o.dist_cnt && dist_len == o.dist_len &&
             overlap_cnt == o.overlap_cnt && overlap_len == o.overlap_len &&
             neg_extra == o.neg_extra;
    }
  };

  auto emit_compare_line = [&](const std::string& label, const std::string& disp_val,
                               const char* disp_unit, const compare_detail::Threshold& th,
                               double val_in_t) {
    const double raw_diff = val_in_t - th.value;
    const double eps = 1e-9 * std::max({std::fabs(val_in_t), std::fabs(th.value), 1.0});
    const char* rel = "EQUAL";
    double diff = 0.0;
    if (std::fabs(raw_diff) <= eps) {
      rel = "EQUAL";
      diff = 0.0;
    } else if (raw_diff < 0.0) {
      rel = "LESS";
      diff = raw_diff;
    } else {
      rel = "GREATER";
      diff = raw_diff;
    }
    bool pass = false;
    switch (th.op) {
      case compare_detail::CmpOp::Lt: pass = (raw_diff < -eps); break;
      case compare_detail::CmpOp::Le: pass = (raw_diff <= eps); break;
      case compare_detail::CmpOp::Gt: pass = (raw_diff > eps); break;
      case compare_detail::CmpOp::Ge: pass = (raw_diff >= -eps); break;
    }
    std::string line = "[COMPARE] " + label + ": " + disp_val + disp_unit + " vs " +
                       compare_detail::op_str(th.op) + " " +
                       compare_detail::format_num(th.value) + th.unit.label + " => " +
                       rel + " (" + compare_detail::format_signed(diff) + th.unit.label +
                       "; " + (pass ? "PASS" : "FAIL") + ")";
    facts.insert(std::move(line));
  };

  auto score_key_overlap = [](const std::string& cand_key,
                              const std::vector<std::string>& cand_tokens,
                              const compare_detail::Threshold& th,
                              MatchScore& out_sc) -> bool {
    const uint8_t exact = (cand_key == th.norm_key) ? 1u : 0u;
    size_t dist_cnt = 0u, dist_len = 0u, overlap_cnt = 0u, overlap_len = 0u;
    for (const auto& t : th.tokens) {
      if (std::find(cand_tokens.begin(), cand_tokens.end(), t) != cand_tokens.end()) {
        ++overlap_cnt;
        overlap_len += t.size();
        if (!compare_detail::is_generic_token(t)) {
          ++dist_cnt;
          dist_len += t.size();
        }
      }
    }
    if (exact == 0u && dist_cnt == 0u) return false;
    const int64_t extra = (cand_tokens.size() > overlap_cnt)
                              ? static_cast<int64_t>(cand_tokens.size() - overlap_cnt)
                              : 0;
    out_sc = {exact, dist_cnt, dist_len, overlap_cnt, overlap_len, -extra};
    return true;
  };

  for (const auto& th : thresholds) {
    if (th.is_delta_only) {
      if (deltas.empty()) continue;
      bool has_best = false;
      MatchScore best_score{};
      size_t best_di = 0u;
      double best_in_t = 0.0;
      double best_disp_v = 0.0;
      compare_detail::Unit best_disp_u{};
      if (th.tokens.empty()) {
        size_t compat_cnt = 0u;
        for (size_t di = 0u; di < deltas.size(); ++di) {
          double in_t = 0.0, disp_v = 0.0;
          compare_detail::Unit disp_u{};
          if (compare_detail::convert_delta_to_thresh_unit(deltas[di], th, in_t, disp_v, disp_u)) {
            ++compat_cnt;
            best_di = di;
            best_in_t = in_t;
            best_disp_v = disp_v;
            best_disp_u = disp_u;
          }
        }
        has_best = (compat_cnt == 1u);
      } else {
        for (size_t di = 0u; di < deltas.size(); ++di) {
          const auto& d = deltas[di];
          double in_t = 0.0, disp_v = 0.0;
          compare_detail::Unit disp_u{};
          if (!compare_detail::convert_delta_to_thresh_unit(d, th, in_t, disp_v, disp_u)) continue;
          MatchScore sc{};
          if (!score_key_overlap(d.norm_key, d.tokens, th, sc)) continue;
          const bool replace =
              !has_best || sc > best_score ||
              (sc == best_score &&
               (d.norm_key < deltas[best_di].norm_key ||
                (d.norm_key == deltas[best_di].norm_key && di > best_di)));
          if (replace) {
            has_best = true;
            best_score = sc;
            best_di = di;
            best_in_t = in_t;
            best_disp_v = disp_v;
            best_disp_u = disp_u;
          }
        }
      }
      if (!has_best) continue;
      emit_compare_line(deltas[best_di].norm_key + "_delta",
                        compare_detail::format_signed(best_disp_v), best_disp_u.label, th,
                        best_in_t);
      continue;
    }

    bool has_best = false;
    MatchScore best_score{};
    size_t best_mi = 0u;
    double best_state_in_t = 0.0;
    for (size_t mi = 0u; mi < measurements.size(); ++mi) {
      const auto& m = measurements[mi];
      double state_in_t = 0.0;
      if (!compare_detail::convert_state_to_thresh_unit(m, th, state_in_t)) continue;
      MatchScore sc{};
      if (!score_key_overlap(m.norm_key, m.tokens, th, sc)) continue;
      const bool replace =
          !has_best || sc > best_score ||
          (sc == best_score &&
           (m.norm_key < measurements[best_mi].norm_key ||
            (m.norm_key == measurements[best_mi].norm_key && mi > best_mi)));
      if (replace) {
        has_best = true;
        best_score = sc;
        best_mi = mi;
        best_state_in_t = state_in_t;
      }
    }
    if (!has_best) continue;
    const auto& m = measurements[best_mi];
    emit_compare_line(m.norm_key, compare_detail::format_num(m.value), m.unit.label, th,
                      best_state_in_t);
  }
  if (facts.empty()) return {};
  std::string out;
  size_t count = 0u;
  for (const auto& f : facts) {
    if (count >= kCompareFactsMax) break;
    if (count > 0u) out.push_back('\n');
    out.append(f);
    ++count;
  }
  return out;
}

[[nodiscard]] inline std::string append_compare_facts_to_state(
    std::string_view state,
    std::string_view ask,
    const std::vector<std::pair<std::string, std::string>>& options) {
  const std::string facts = extract_compare_facts(state, ask, options);
  if (facts.empty()) return std::string(state);
  if (state.empty()) return facts;
  std::string out;
  out.reserve(state.size() + 2u + facts.size());
  out.append(state);
  out.append("\n\n");
  out.append(facts);
  return out;
}

// ---------------------------------------------------------------------------
// Deterministic `5 us` Neuro-Symbolic `[[expr]]` Micro-Evaluator (S1.5)
// Byte-identical mirror of Rust `incubator/src/nano/wave2.rs`.
// ---------------------------------------------------------------------------

inline constexpr size_t kS15CalcMaxExprBytes = 64u;
inline constexpr size_t kS15CalcMaxOps = 12u;
inline constexpr size_t kS15CalcMaxDepth = 12u;
inline constexpr size_t kS15CalcMaxTriggers = 6u;
inline constexpr size_t kS15CalcMaxInjectedTokens = 32u;

namespace s15_calc_detail {

enum class TopOp : uint8_t { Other = 0, Div = 1, PctChg = 2 };
enum class CmpOp : uint8_t { Le = 0, Ge = 1, Eq = 2, Ne = 3, Lt = 4, Gt = 5 };

inline bool is_ws(char c) noexcept { return c == ' ' || c == '\t'; }

inline std::string_view trim_ws(std::string_view s) noexcept {
  while (!s.empty() && is_ws(s.front())) s.remove_prefix(1u);
  while (!s.empty() && is_ws(s.back())) s.remove_suffix(1u);
  return s;
}

using wave2_detail::days_from_civil;
using wave2_detail::looks_like_date_prefix;
using wave2_detail::parse_hhmm;
using wave2_detail::parse_u32_digits;

inline std::optional<std::string> eval_date_diff(std::string_view s) {
  if (!looks_like_date_prefix(s, 0u)) return std::nullopt;
  const auto y1 = parse_u32_digits(s, 0u, 4u);
  const auto m1 = parse_u32_digits(s, 5u, 2u);
  const auto d1 = parse_u32_digits(s, 8u, 2u);
  if (!y1 || !m1 || !d1) return std::nullopt;
  const auto days1 = days_from_civil(static_cast<int64_t>(*y1), *m1, *d1);
  if (!days1) return std::nullopt;
  size_t p = 10u;
  while (p < s.size() && is_ws(s[p])) ++p;
  if (p >= s.size() || s[p] != '-') return std::nullopt;
  ++p;
  while (p < s.size() && is_ws(s[p])) ++p;
  if (!looks_like_date_prefix(s, p)) return std::nullopt;
  const auto y2 = parse_u32_digits(s, p, 4u);
  const auto m2 = parse_u32_digits(s, p + 5u, 2u);
  const auto d2 = parse_u32_digits(s, p + 8u, 2u);
  if (!y2 || !m2 || !d2) return std::nullopt;
  const auto days2 = days_from_civil(static_cast<int64_t>(*y2), *m2, *d2);
  if (!days2) return std::nullopt;
  p += 10u;
  while (p < s.size() && is_ws(s[p])) ++p;
  if (p != s.size()) return std::nullopt;
  return "=" + std::to_string(*days1 - *days2) + "d";
}

inline std::optional<std::string> eval_time_diff(std::string_view s) {
  size_t p = 0u;
  const auto t1 = parse_hhmm(s, p);
  if (!t1) return std::nullopt;
  while (p < s.size() && is_ws(s[p])) ++p;
  if (p >= s.size() || s[p] != '-') return std::nullopt;
  ++p;
  while (p < s.size() && is_ws(s[p])) ++p;
  const auto t2 = parse_hhmm(s, p);
  if (!t2) return std::nullopt;
  while (p < s.size() && is_ws(s[p])) ++p;
  if (p != s.size()) return std::nullopt;
  return "=" + std::to_string(*t1 - *t2) + "m";
}

inline std::string format_f64(double v) {
  const double val = (std::fabs(v) < 1e-15) ? 0.0 : v;
  if (val == 0.0) return "0";
  const double av = std::fabs(val);
  char buf[64];
  if (av >= 1e-6 && av < 1e12) {
    std::snprintf(buf, sizeof(buf), "%.6f", val);
    std::string s(buf);
    if (s.find('.') != std::string::npos) {
      while (!s.empty() && s.back() == '0') s.pop_back();
      if (!s.empty() && s.back() == '.') s.pop_back();
    }
    return (s == "-0") ? std::string("0") : s;
  }
  std::snprintf(buf, sizeof(buf), "%.5e", val);
  std::string raw(buf);
  const size_t epos = raw.find_first_of("eE");
  std::string mant = (epos == std::string::npos) ? raw : raw.substr(0u, epos);
  const int exp = (epos == std::string::npos) ? 0 : std::atoi(raw.c_str() + epos + 1u);
  if (mant.find('.') != std::string::npos) {
    while (!mant.empty() && mant.back() == '0') mant.pop_back();
    if (!mant.empty() && mant.back() == '.') mant.pop_back();
  }
  return mant + "e" + std::to_string(exp);
}

struct ArithParser {
  std::string_view s;
  size_t pos{0u};
  size_t ops{0u};
  size_t depth{0u};

  void skip_ws() noexcept {
    while (pos < s.size() && is_ws(s[pos])) ++pos;
  }

  bool bump_op() noexcept {
    ++ops;
    return ops <= kS15CalcMaxOps;
  }

  bool has_later_comma_in_call(size_t from) const noexcept {
    size_t d = 0u;
    for (size_t i = from; i < s.size(); ++i) {
      if (s[i] == '(') {
        ++d;
      } else if (s[i] == ')') {
        if (d == 0u) return false;
        --d;
      } else if (s[i] == ',' && d == 0u) {
        return true;
      }
    }
    return false;
  }

  bool parse_add_sub(bool in_first_arg, double& out_v, TopOp& out_top) {
    if (!parse_mul_div(in_first_arg, out_v, out_top)) return false;
    while (true) {
      skip_ws();
      if (pos >= s.size()) break;
      const char ch = s[pos];
      if (ch != '+' && ch != '-') break;
      if (!bump_op()) return false;
      ++pos;
      double rhs = 0.0;
      TopOp rtop = TopOp::Other;
      if (!parse_mul_div(in_first_arg, rhs, rtop)) return false;
      out_v = (ch == '+') ? (out_v + rhs) : (out_v - rhs);
      if (!std::isfinite(out_v)) return false;
      out_top = TopOp::Other;
    }
    return true;
  }

  bool parse_mul_div(bool in_first_arg, double& out_v, TopOp& out_top) {
    if (!parse_unary(in_first_arg, out_v, out_top)) return false;
    while (true) {
      skip_ws();
      if (pos >= s.size()) break;
      const char ch = s[pos];
      if (ch != '*' && ch != '/') break;
      if (!bump_op()) return false;
      ++pos;
      double rhs = 0.0;
      TopOp rtop = TopOp::Other;
      if (!parse_unary(in_first_arg, rhs, rtop)) return false;
      if (ch == '*') {
        out_v *= rhs;
        out_top = TopOp::Other;
      } else {
        if (std::fabs(rhs) < 1e-15) return false;
        out_v /= rhs;
        out_top = TopOp::Div;
      }
      if (!std::isfinite(out_v)) return false;
    }
    return true;
  }

  bool parse_unary(bool in_first_arg, double& out_v, TopOp& out_top) {
    skip_ws();
    if (pos < s.size() && (s[pos] == '-' || s[pos] == '+')) {
      const bool neg = (s[pos] == '-');
      if (!bump_op()) return false;
      ++pos;
      double v = 0.0;
      TopOp vtop = TopOp::Other;
      if (!parse_unary(in_first_arg, v, vtop)) return false;
      out_v = neg ? -v : v;
      if (!std::isfinite(out_v)) return false;
      out_top = TopOp::Other;
      return true;
    }
    return parse_primary(in_first_arg, out_v, out_top);
  }

  bool parse_primary(bool in_first_arg, double& out_v, TopOp& out_top) {
    skip_ws();
    if (pos >= s.size()) return false;
    const unsigned char ch = static_cast<unsigned char>(s[pos]);
    if (ch == '(') {
      if (depth >= kS15CalcMaxDepth) return false;
      ++depth;
      ++pos;
      if (!parse_add_sub(false, out_v, out_top)) return false;
      skip_ws();
      if (pos >= s.size() || s[pos] != ')') return false;
      ++pos;
      --depth;
      return true;
    }
    if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || ch == '_') {
      const size_t id0 = pos;
      while (pos < s.size() &&
             wave2_detail::is_ascii_alnum_or_underscore(static_cast<unsigned char>(s[pos]))) {
        ++pos;
      }
      const std::string name = ascii_lower_w2(s.substr(id0, pos - id0));
      skip_ws();
      if (pos >= s.size() || s[pos] != '(') return false;
      if (depth >= kS15CalcMaxDepth) return false;
      if (!bump_op()) return false;
      ++depth;
      ++pos;
      if (name == "abs") {
        double a = 0.0;
        TopOp atop = TopOp::Other;
        if (!parse_add_sub(false, a, atop)) return false;
        skip_ws();
        if (pos >= s.size() || s[pos] != ')') return false;
        ++pos;
        out_v = std::fabs(a);
        out_top = TopOp::Other;
      } else if (name == "min" || name == "max" || name == "pct_chg") {
        double a = 0.0;
        double b = 0.0;
        TopOp atop = TopOp::Other;
        TopOp btop = TopOp::Other;
        if (!parse_add_sub(true, a, atop)) return false;
        skip_ws();
        if (pos >= s.size() || s[pos] != ',') return false;
        ++pos;
        if (!parse_add_sub(false, b, btop)) return false;
        skip_ws();
        if (pos >= s.size() || s[pos] != ')') return false;
        ++pos;
        if (name == "min") {
          out_v = std::min(a, b);
          out_top = TopOp::Other;
        } else if (name == "max") {
          out_v = std::max(a, b);
          out_top = TopOp::Other;
        } else {
          if (std::fabs(b) < 1e-15) return false;
          out_v = ((a - b) / std::fabs(b)) * 100.0;
          if (!std::isfinite(out_v)) return false;
          out_top = TopOp::PctChg;
        }
      } else {
        return false;
      }
      --depth;
      return true;
    }
    return parse_number(in_first_arg, out_v, out_top);
  }

  bool parse_number(bool in_first_arg, double& out_v, TopOp& out_top) {
    const size_t start = pos;
    size_t j = start;
    bool has_comma = false;
    while (j < s.size() && wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[j]))) ++j;
    const size_t first_len = j - start;
    if (first_len >= 1u && first_len <= 3u) {
      while (j + 4u <= s.size() && s[j] == ',' &&
             wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[j + 1u])) &&
             wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[j + 2u])) &&
             wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[j + 3u])) &&
             (j + 4u >= s.size() ||
              !wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[j + 4u]))) &&
             (!in_first_arg || has_later_comma_in_call(j + 4u))) {
        has_comma = true;
        j += 4u;
      }
    }
    bool has_digits = (j > start);
    if (j < s.size() && s[j] == '.') {
      ++j;
      const size_t frac0 = j;
      while (j < s.size() && wave2_detail::is_ascii_digit(static_cast<unsigned char>(s[j]))) ++j;
      if (j == frac0) return false;
      has_digits = true;
    }
    if (!has_digits) return false;
    double val = 0.0;
    if (!parse_f64_strip_commas(s.substr(start, j - start), has_comma, val)) return false;
    pos = j;
    if (pos < s.size() && s[pos] == '%') {
      ++pos;
      val *= 0.01;
      if (!std::isfinite(val)) return false;
    }
    out_v = val;
    out_top = TopOp::Other;
    return true;
  }
};

struct CmpHit {
  bool found{false};
  size_t start{0u};
  size_t end{0u};
  CmpOp op{CmpOp::Eq};
};

inline bool find_top_level_cmp(std::string_view s, CmpHit& out) noexcept {
  out = {};
  int depth = 0;
  size_t i = 0u;
  while (i < s.size()) {
    const char c = s[i];
    if (c == '(') {
      ++depth;
      ++i;
    } else if (c == ')') {
      --depth;
      if (depth < 0) return false;
      ++i;
    } else if (depth == 0 && (c == '<' || c == '>' || c == '=' || c == '!')) {
      CmpOp op = CmpOp::Eq;
      size_t len = 1u;
      if (i + 1u < s.size() && s[i + 1u] == '=') {
        len = 2u;
        if (c == '<') op = CmpOp::Le;
        else if (c == '>') op = CmpOp::Ge;
        else if (c == '=') op = CmpOp::Eq;
        else op = CmpOp::Ne;
      } else {
        if (c == '<') op = CmpOp::Lt;
        else if (c == '>') op = CmpOp::Gt;
        else return false;
      }
      if (out.found) return false;
      out = {true, i, i + len, op};
      i += len;
    } else {
      ++i;
    }
  }
  return depth == 0;
}

}  // namespace s15_calc_detail

// Deterministic `5 us` bounded recursive-descent micro-evaluator for S1.5 `[[expr]]` spans.
// Mirrors Rust `wave2.rs::eval_s15_calc_span` byte-for-byte.
[[nodiscard]] inline std::optional<std::string> eval_s15_calc_span(std::string_view expr) {
  if (expr.size() > kS15CalcMaxExprBytes) return std::nullopt;
  for (unsigned char b : expr) {
    if (b >= 0x80u || (b < 0x20u && b != '\t') || b == 0x7fu) return std::nullopt;
  }
  const std::string_view trimmed = s15_calc_detail::trim_ws(expr);
  if (trimmed.empty()) return std::nullopt;

  // 1. Wall-clock time diff (`HH:MM - HH:MM`).
  if (trimmed.find(':') != std::string_view::npos) {
    return s15_calc_detail::eval_time_diff(trimmed);
  }
  // 2. Gregorian civil date diff (`YYYY-MM-DD - YYYY-MM-DD`).
  if (s15_calc_detail::looks_like_date_prefix(trimmed, 0u)) {
    return s15_calc_detail::eval_date_diff(trimmed);
  }
  // 3. Direct boolean comparison (`<lhs> <op> <rhs>`).
  s15_calc_detail::CmpHit cmp{};
  if (!s15_calc_detail::find_top_level_cmp(trimmed, cmp)) return std::nullopt;
  if (cmp.found) {
    const std::string_view lhs_s = s15_calc_detail::trim_ws(trimmed.substr(0u, cmp.start));
    const std::string_view rhs_s = s15_calc_detail::trim_ws(trimmed.substr(cmp.end));
    if (lhs_s.empty() || rhs_s.empty()) return std::nullopt;
    s15_calc_detail::ArithParser p_lhs{lhs_s, 0u, 1u, 0u};
    double lhs_v = 0.0;
    s15_calc_detail::TopOp ltop = s15_calc_detail::TopOp::Other;
    if (!p_lhs.parse_add_sub(false, lhs_v, ltop)) return std::nullopt;
    p_lhs.skip_ws();
    if (p_lhs.pos != lhs_s.size()) return std::nullopt;
    s15_calc_detail::ArithParser p_rhs{rhs_s, 0u, p_lhs.ops, 0u};
    double rhs_v = 0.0;
    s15_calc_detail::TopOp rtop = s15_calc_detail::TopOp::Other;
    if (!p_rhs.parse_add_sub(false, rhs_v, rtop)) return std::nullopt;
    p_rhs.skip_ws();
    if (p_rhs.pos != rhs_s.size() || p_rhs.ops > kS15CalcMaxOps) return std::nullopt;
    if (!std::isfinite(lhs_v) || !std::isfinite(rhs_v)) return std::nullopt;
    const double eps = 1e-12 * std::max({std::fabs(lhs_v), std::fabs(rhs_v), 1.0});
    bool ok = false;
    switch (cmp.op) {
      case s15_calc_detail::CmpOp::Le: ok = (lhs_v <= rhs_v + eps); break;
      case s15_calc_detail::CmpOp::Ge: ok = (lhs_v >= rhs_v - eps); break;
      case s15_calc_detail::CmpOp::Eq: ok = (std::fabs(lhs_v - rhs_v) <= eps); break;
      case s15_calc_detail::CmpOp::Ne: ok = (std::fabs(lhs_v - rhs_v) > eps); break;
      case s15_calc_detail::CmpOp::Lt: ok = (lhs_v < rhs_v - eps); break;
      case s15_calc_detail::CmpOp::Gt: ok = (lhs_v > rhs_v + eps); break;
    }
    return std::string(ok ? "=TRUE(" : "=FALSE(") + s15_calc_detail::format_f64(lhs_v) + " vs " +
           s15_calc_detail::format_f64(rhs_v) + ")";
  }

  // 4. Arithmetic & functions (`f64`).
  s15_calc_detail::ArithParser parser{trimmed, 0u, 0u, 0u};
  double raw_val = 0.0;
  s15_calc_detail::TopOp top_op = s15_calc_detail::TopOp::Other;
  if (!parser.parse_add_sub(false, raw_val, top_op)) return std::nullopt;
  parser.skip_ws();
  if (parser.pos != trimmed.size() || parser.ops > kS15CalcMaxOps || !std::isfinite(raw_val)) {
    return std::nullopt;
  }
  const double val = (std::fabs(raw_val) < 1e-15) ? 0.0 : raw_val;
  if (top_op == s15_calc_detail::TopOp::PctChg) {
    if (std::fabs(val) < 0.005) return std::string("=+0.00%");
    char buf[64];
    std::snprintf(buf, sizeof(buf), "=%c%.2f%%", (val < 0.0) ? '-' : '+', std::fabs(val));
    return std::string(buf);
  }
  if (top_op == s15_calc_detail::TopOp::Div && val > 0.0 && val < 1.0) {
    char pbuf[64];
    std::snprintf(pbuf, sizeof(pbuf), "%.4f%%", val * 100.0);
    return "=" + s15_calc_detail::format_f64(val) + "(" + std::string(pbuf) + ")";
  }
  return "=" + s15_calc_detail::format_f64(val);
}

// Trigger helper: fires ONLY when `thought_text_so_far` ends with `]]`, locates the matching
// last `[[` without crossing another `]]`, and returns `eval_s15_calc_span(expr)`.
[[nodiscard]] inline std::optional<std::string> detect_and_eval_s15_calc_trigger(
    std::string_view thought_text_so_far) {
  if (thought_text_so_far.size() < 4u ||
      thought_text_so_far.substr(thought_text_so_far.size() - 2u) != "]]") {
    return std::nullopt;
  }
  const std::string_view before_close =
      thought_text_so_far.substr(0u, thought_text_so_far.size() - 2u);
  const size_t open_pos = before_close.rfind("[[");
  if (open_pos == std::string_view::npos) return std::nullopt;
  const std::string_view expr = before_close.substr(open_pos + 2u);
  if (expr.find("]]") != std::string_view::npos) return std::nullopt;
  return eval_s15_calc_span(expr);
}

}  // namespace kps::keel::gemma4
