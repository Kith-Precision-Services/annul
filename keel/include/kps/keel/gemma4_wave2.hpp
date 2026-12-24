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
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kps::keel::gemma4 {

inline constexpr int32_t kChoiceSpanRank = 256;
inline constexpr int32_t kXvalNumFeats = 4;
inline constexpr char kXvalSpecialSentinel = '\x01';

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

    size_t j = d0;
    while (j < n && wave2_detail::is_ascii_digit(static_cast<unsigned char>(text[j]))) {
      ++j;
    }
    if (j < n && text[j] == '.' && j + 1u < n &&
        wave2_detail::is_ascii_digit(static_cast<unsigned char>(text[j + 1u]))) {
      ++j;
      while (j < n && wave2_detail::is_ascii_digit(static_cast<unsigned char>(text[j]))) {
        ++j;
      }
    }
    const size_t end = j;

    bool ok_right = true;
    if (end < n) {
      const unsigned char nxt = static_cast<unsigned char>(text[end]);
      if (wave2_detail::is_ascii_alnum_or_underscore(nxt)) {
        ok_right = false;
      } else if (nxt == '.' && end + 1u < n &&
                 wave2_detail::is_ascii_digit(static_cast<unsigned char>(text[end + 1u]))) {
        ok_right = false;
      }
    }
    if (ok_right && end > start && (end - start) <= 64u) {
      std::string buf(text.substr(start, end - start));
      char* parse_end = nullptr;
      const double v = std::strtod(buf.c_str(), &parse_end);
      if (parse_end == buf.c_str() + buf.size() && std::isfinite(v)) {
        out.push_back({start, end, (v == 0.0) ? 0.0 : v});
      }
      i = end;
    } else {
      i = std::max(end, start + 1u);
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

// Extract flat `[T * 4]` `f32` numeric features from token IDs + `TokenizerTable`.
[[nodiscard]] inline std::vector<float> extract_xval_num_features_from_tokenizer(
    const kps::keel::TokenizerTable& tok,
    const uint32_t* token_ids,
    size_t n_tokens,
    const float* const* mm_embeds = nullptr) {
  return extract_xval_num_features_from_pieces(
      token_ids_to_pieces(tok, token_ids, n_tokens, mm_embeds));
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
  if (n_tokens == 0u || n_options == 0u || n_options > 26u) return {};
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
    const std::string marker = std::string("\n") + static_cast<char>('A' + k) + ") ";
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
[[nodiscard]] inline bool score_choice_span_s_raw(
    const ChoiceSpanWeights& cs,
    const float* h_tail,
    size_t tail_k,
    int32_t hidden_size,
    const Gemma4ChoiceSpan* opt_spans,
    size_t n_opts,
    size_t options_start,
    std::array<float, 26>& out_s_raw,
    std::string& err) {
  out_s_raw.fill(0.0f);
  if (!cs.active || n_opts == 0u) return true;
  if (n_opts > 26u) {
    err = "choice_span: option count exceeds 26";
    return false;
  }
  if (!h_tail || tail_k == 0u || hidden_size <= 0 || !opt_spans) {
    err = "choice_span: invalid h_tail or option spans";
    return false;
  }
  const int32_t h = hidden_size;
  const int32_t r = cs.rank;
  const float inv_sqrt_r = 1.0f / std::sqrt(static_cast<float>(r));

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

    double dot = 0.0;
    for (int32_t ri = 0; ri < r; ++ri) {
      const float* wu_row = cs.w_u.data() + static_cast<size_t>(ri) * static_cast<size_t>(h);
      double u_i = 0.0;
      for (int32_t d = 0; d < h; ++d) {
        u_i += static_cast<double>(h_opt[static_cast<size_t>(d)]) * static_cast<double>(wu_row[d]);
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
  return true;
}

}  // namespace kps::keel::gemma4
