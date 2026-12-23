// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Keel — Clean-Room Encoder Tokenizer Adapter.
//
// Supports all three production encoder tokenizer families straight from GGUF:
//   - "t5"    : SentencePiece Unigram Viterbi DP (bge-m3 / XLM-RoBERTa)
//   - "bert"  : BertNormalizer + BertPreTokenizer + WordPiece (opensearch-sparse-v2)
//   - "gpt2"  : Byte-level BPE reusing load_tokenizer_from_gguf() (modern-bert)
//
// Zero external tokenizer dependencies.

#pragma once

#include "kps/keel/tokenizer.hpp"
#include "kps/keel/vellum_gguf_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace kps::keel::encoder {

enum class EncoderTokKind : uint8_t {
  Unigram = 0,    // SentencePiece Unigram (t5 / xlm-r)
  WordPiece = 1,  // BERT WordPiece
  Gpt2Bpe = 2,    // Reuses kps::keel::TokenizerTable
};

class EncoderTokenizer {
 public:
  [[nodiscard]] EncoderTokKind kind() const noexcept { return kind_; }
  [[nodiscard]] int32_t bos_id() const noexcept { return bos_id_; }
  [[nodiscard]] int32_t eos_id() const noexcept { return eos_id_; }
  [[nodiscard]] int32_t sep_id() const noexcept { return sep_id_; }
  [[nodiscard]] int32_t pad_id() const noexcept { return pad_id_; }
  [[nodiscard]] int32_t unk_id() const noexcept { return unk_id_; }
  [[nodiscard]] bool add_bos() const noexcept { return add_bos_; }
  [[nodiscard]] bool add_eos() const noexcept { return add_eos_; }
  [[nodiscard]] bool add_sep() const noexcept { return add_sep_; }
  [[nodiscard]] size_t vocab_size() const noexcept {
    return (kind_ == EncoderTokKind::Gpt2Bpe) ? bpe_.tokens.size() : tokens_.size();
  }

  [[nodiscard]] bool load_from_gguf(const std::string& path, std::string& err) {
    try {
      GgufMappedFile mf(path);
      if (!parse_gguf_tok_metadata({mf.data(), mf.size()}, err)) return false;
      if (kind_ == EncoderTokKind::Gpt2Bpe) {
        bpe_ = load_tokenizer_from_gguf(path);
        if (!bpe_.loaded || !bpe_.encode_ready) {
          err = "failed to initialize GPT-2/ModernBERT BPE tokenizer: " + bpe_.note;
          return false;
        }
      }
      loaded_ = true;
      return true;
    } catch (const std::exception& e) {
      err = e.what();
      return false;
    }
  }

  [[nodiscard]] bool loaded() const noexcept { return loaded_; }

  [[nodiscard]] std::vector<int32_t> encode_raw(std::string_view text) const {
    if (!loaded_ || text.empty()) return {};
    switch (kind_) {
      case EncoderTokKind::Gpt2Bpe: {
        const auto u = tokenize(bpe_, text, false, false);
        std::vector<int32_t> out;
        out.reserve(u.size());
        for (uint64_t id : u) out.push_back(static_cast<int32_t>(id));
        return out;
      }
      case EncoderTokKind::WordPiece:
        return encode_wordpiece(text);
      case EncoderTokKind::Unigram:
        return encode_unigram(text);
    }
    return {};
  }

  [[nodiscard]] std::vector<int32_t> encode_single(
      std::string_view text, int32_t max_seq) const {
    std::vector<int32_t> ids;
    if (max_seq <= 0) return ids;
    const int32_t reserve_tail = add_eos_ ? 1 : 0;
    const int32_t reserve_head = add_bos_ ? 1 : 0;
    if (add_bos_) ids.push_back(bos_id_);
    auto body = encode_raw(text);
    const size_t max_body = static_cast<size_t>(
        std::max<int32_t>(0, max_seq - reserve_head - reserve_tail));
    if (body.size() > max_body) body.resize(max_body);
    ids.insert(ids.end(), body.begin(), body.end());
    if (add_eos_) ids.push_back(eos_id_);
    return ids;
  }

  // Matches llama.cpp format_prompt_rerank:
  //   [BOS] + query + [EOS] (+ [SEP] if add_sep) + doc + [EOS]
  [[nodiscard]] std::vector<int32_t> encode_pair(
      std::string_view query, std::string_view doc, int32_t max_seq) const {
    std::vector<int32_t> ids;
    if (max_seq <= 0) return ids;
    const int32_t specials = (add_bos_ ? 1 : 0) + (add_eos_ ? 2 : 0) + (add_sep_ ? 1 : 0);
    const size_t budget = static_cast<size_t>(std::max<int32_t>(0, max_seq - specials));
    auto q = encode_raw(query);
    auto d = encode_raw(doc);
    // Preserve query up to half the budget when query+doc exceeds max_seq.
    if (q.size() + d.size() > budget) {
      const size_t q_cap = std::min(q.size(), budget / 2u);
      q.resize(q_cap);
      if (d.size() > budget - q.size()) d.resize(budget - q.size());
    }
    if (add_bos_) ids.push_back(bos_id_);
    ids.insert(ids.end(), q.begin(), q.end());
    if (add_eos_) ids.push_back(eos_id_);
    if (add_sep_) ids.push_back(sep_id_);
    ids.insert(ids.end(), d.begin(), d.end());
    if (add_eos_) ids.push_back(eos_id_);
    return ids;
  }

 private:
  struct Reader {
    std::span<const uint8_t> buf;
    size_t pos = 0;

    void need(size_t n) const {
      if (n > buf.size() - pos) throw std::runtime_error("truncated GGUF tokenizer section");
    }
    template <typename T>
    T read_le() {
      need(sizeof(T));
      T v{};
      std::memcpy(&v, buf.data() + pos, sizeof(T));
      pos += sizeof(T);
      return v;
    }
    std::string read_str() {
      const uint64_t len = read_le<uint64_t>();
      need(static_cast<size_t>(len));
      std::string s(reinterpret_cast<const char*>(buf.data() + pos), static_cast<size_t>(len));
      pos += static_cast<size_t>(len);
      return s;
    }
    void skip_scalar(uint32_t t) {
      switch (t) {
        case 0: case 1: case 7: need(1); pos += 1; break;
        case 2: case 3: need(2); pos += 2; break;
        case 4: case 5: case 6: need(4); pos += 4; break;
        case 10: case 11: case 12: need(8); pos += 8; break;
        case 8: (void)read_str(); break;
        default: throw std::runtime_error("unsupported GGUF metadata type in tokenizer");
      }
    }
    void skip_value(uint32_t t) {
      if (t == 9) {
        const uint32_t at = read_le<uint32_t>();
        const uint64_t n = read_le<uint64_t>();
        if (at == 0 || at == 1 || at == 7) { need(n); pos += n; }
        else if (at == 2 || at == 3) { need(n * 2u); pos += n * 2u; }
        else if (at == 4 || at == 5 || at == 6) { need(n * 4u); pos += n * 4u; }
        else if (at == 10 || at == 11 || at == 12) { need(n * 8u); pos += n * 8u; }
        else {
          for (uint64_t i = 0; i < n; ++i) skip_value(at);
        }
      } else {
        skip_scalar(t);
      }
    }
  };

  bool parse_gguf_tok_metadata(std::span<const uint8_t> bytes, std::string& err) {
    Reader r{bytes, 0};
    if (bytes.size() < 24u || std::memcmp(bytes.data(), "GGUF", 4) != 0) {
      err = "invalid GGUF header";
      return false;
    }
    r.pos = 4;
    const uint32_t ver = r.read_le<uint32_t>();
    if (ver < 2u || ver > 3u) {
      err = "unsupported GGUF version: " + std::to_string(ver);
      return false;
    }
    (void)r.read_le<uint64_t>();  // n_tensors
    const uint64_t n_kv = r.read_le<uint64_t>();

    std::string tok_model;
    bool sep_known = false;
    bool eos_known = false;

    for (uint64_t i = 0; i < n_kv; ++i) {
      const std::string key = r.read_str();
      const uint32_t vt = r.read_le<uint32_t>();

      if (key == "tokenizer.ggml.model" && vt == 8u) {
        tok_model = r.read_str();
      } else if (key == "tokenizer.ggml.tokens" && vt == 9u) {
        const uint32_t at = r.read_le<uint32_t>();
        const uint64_t n = r.read_le<uint64_t>();
        if (at != 8u) { err = "tokenizer.ggml.tokens must be string array"; return false; }
        tokens_.clear();
        tokens_.reserve(static_cast<size_t>(n));
        for (uint64_t j = 0; j < n; ++j) tokens_.push_back(r.read_str());
      } else if (key == "tokenizer.ggml.scores" && vt == 9u) {
        const uint32_t at = r.read_le<uint32_t>();
        const uint64_t n = r.read_le<uint64_t>();
        if (at != 6u) { err = "tokenizer.ggml.scores must be float32 array"; return false; }
        r.need(static_cast<size_t>(n) * 4u);
        scores_.resize(static_cast<size_t>(n));
        std::memcpy(scores_.data(), bytes.data() + r.pos, static_cast<size_t>(n) * 4u);
        r.pos += static_cast<size_t>(n) * 4u;
      } else if (key == "tokenizer.ggml.token_type" && vt == 9u) {
        const uint32_t at = r.read_le<uint32_t>();
        const uint64_t n = r.read_le<uint64_t>();
        if (at != 5u) { err = "tokenizer.ggml.token_type must be int32 array"; return false; }
        r.need(static_cast<size_t>(n) * 4u);
        token_types_.resize(static_cast<size_t>(n));
        std::memcpy(token_types_.data(), bytes.data() + r.pos, static_cast<size_t>(n) * 4u);
        r.pos += static_cast<size_t>(n) * 4u;
      } else if (key == "tokenizer.ggml.bos_token_id" && vt == 4u) {
        bos_id_ = static_cast<int32_t>(r.read_le<uint32_t>());
      } else if (key == "tokenizer.ggml.eos_token_id" && vt == 4u) {
        eos_id_ = static_cast<int32_t>(r.read_le<uint32_t>());
        eos_known = true;
      } else if (key == "tokenizer.ggml.seperator_token_id" && vt == 4u) {
        sep_id_ = static_cast<int32_t>(r.read_le<uint32_t>());
        sep_known = true;
      } else if (key == "tokenizer.ggml.padding_token_id" && vt == 4u) {
        pad_id_ = static_cast<int32_t>(r.read_le<uint32_t>());
      } else if (key == "tokenizer.ggml.unknown_token_id" && vt == 4u) {
        unk_id_ = static_cast<int32_t>(r.read_le<uint32_t>());
      } else if (key == "tokenizer.ggml.add_bos_token" && vt == 7u) {
        add_bos_ = r.read_le<uint8_t>() != 0u;
      } else if (key == "tokenizer.ggml.add_eos_token" && vt == 7u) {
        add_eos_ = r.read_le<uint8_t>() != 0u;
      } else if (key == "tokenizer.ggml.add_sep_token" && vt == 7u) {
        add_sep_ = r.read_le<uint8_t>() != 0u;
      } else if (key == "tokenizer.ggml.add_space_prefix" && vt == 7u) {
        add_space_prefix_ = r.read_le<uint8_t>() != 0u;
      } else if (key == "tokenizer.ggml.remove_extra_whitespaces" && vt == 7u) {
        remove_extra_ws_ = r.read_le<uint8_t>() != 0u;
      } else {
        r.skip_value(vt);
      }
    }

    if (!eos_known && sep_known) eos_id_ = sep_id_;
    if (!sep_known && eos_known) sep_id_ = eos_id_;

    if (tok_model == "t5") {
      kind_ = EncoderTokKind::Unigram;
      if (tokens_.empty()) { err = "t5 tokenizer missing tokens"; return false; }
      piece_to_id_.reserve(tokens_.size() * 2u);
      max_piece_bytes_ = 1u;
      for (size_t i = 0; i < tokens_.size(); ++i) {
        const auto& tk = tokens_[i];
        const int32_t tt = (i < token_types_.size()) ? token_types_[i] : 1;
        // Normal/user/unused pieces participate in Viterbi segmentation.
        if (tt == 1 || tt == 0) {
          piece_to_id_.emplace(tk, static_cast<int32_t>(i));
          if (tk.size() > max_piece_bytes_) max_piece_bytes_ = tk.size();
        }
        if (tt == 6 && tk.size() == 6 && tk[0] == '<' && tk[1] == '0' &&
            tk[2] == 'x' && tk[5] == '>') {
          auto hex = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            return -1;
          };
          const int hi = hex(tk[3]);
          const int lo = hex(tk[4]);
          if (hi >= 0 && lo >= 0) {
            byte_tok_[(hi << 4) | lo] = static_cast<int32_t>(i);
          }
        }
      }
      // Match SentencePiece Unigram: score fallback for unknown chars.
      if (!scores_.empty()) {
        float min_s = 0.0f;
        for (float s : scores_) {
          if (std::isfinite(s) && s < min_s) min_s = s;
        }
        unk_score_ = min_s - 10.0f;
      }
    } else if (tok_model == "bert") {
      kind_ = EncoderTokKind::WordPiece;
      if (tokens_.empty()) { err = "bert tokenizer missing tokens"; return false; }
      piece_to_id_.reserve(tokens_.size() * 2u);
      wp_sp_prefix_ = false;
      for (size_t i = 0; i < tokens_.size(); ++i) {
        piece_to_id_.emplace(tokens_[i], static_cast<int32_t>(i));
        if (!wp_sp_prefix_ && tokens_[i].rfind("\xE2\x96\x81", 0) == 0) {
          wp_sp_prefix_ = true;
        }
      }
    } else if (tok_model == "gpt2") {
      kind_ = EncoderTokKind::Gpt2Bpe;
      tokens_.clear();
      scores_.clear();
      token_types_.clear();
    } else {
      err = "unsupported encoder tokenizer model: '" + tok_model + "'";
      return false;
    }
    return true;
  }

  // Decode one UTF-8 codepoint starting at pos; advances pos.
  static uint32_t next_utf8(std::string_view s, size_t& pos) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) { ++pos; return b0; }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1u < s.size()) {
      const uint32_t cp = ((b0 & 0x1Fu) << 6u) | (static_cast<uint8_t>(s[pos + 1u]) & 0x3Fu);
      pos += 2u; return cp;
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2u < s.size()) {
      const uint32_t cp = ((b0 & 0x0Fu) << 12u) |
                          ((static_cast<uint8_t>(s[pos + 1u]) & 0x3Fu) << 6u) |
                          (static_cast<uint8_t>(s[pos + 2u]) & 0x3Fu);
      pos += 3u; return cp;
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3u < s.size()) {
      const uint32_t cp = ((b0 & 0x07u) << 18u) |
                          ((static_cast<uint8_t>(s[pos + 1u]) & 0x3Fu) << 12u) |
                          ((static_cast<uint8_t>(s[pos + 2u]) & 0x3Fu) << 6u) |
                          (static_cast<uint8_t>(s[pos + 3u]) & 0x3Fu);
      pos += 4u; return cp;
    }
    ++pos;
    return 0xFFFDu;
  }

  static bool is_bert_punct(uint32_t cp) noexcept {
    if ((cp >= 33u && cp <= 47u) || (cp >= 58u && cp <= 64u) ||
        (cp >= 91u && cp <= 96u) || (cp >= 123u && cp <= 126u)) {
      return true;
    }
    return false;
  }

  static bool is_cjk(uint32_t cp) noexcept {
    return (cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
           (cp >= 0x20000u && cp <= 0x2A6DFu) || (cp >= 0xF900u && cp <= 0xFAFFu);
  }

  [[nodiscard]] std::vector<int32_t> encode_wordpiece(std::string_view text) const {
    // 1. BertNormalizer: clean control chars, pad CJK, lowercase ASCII, split ws/punct.
    std::vector<std::string> words;
    std::string cur;
    auto flush = [&]() {
      if (!cur.empty()) {
        words.push_back(std::move(cur));
        cur.clear();
      }
    };
    size_t pos = 0;
    while (pos < text.size()) {
      const size_t start = pos;
      const uint32_t cp = next_utf8(text, pos);
      if (cp == 0u || cp == 0xFFFDu || (cp < 0x20u && cp != '\t' && cp != '\n' && cp != '\r')) {
        continue;
      }
      if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r') {
        flush();
        continue;
      }
      if (is_cjk(cp)) {
        flush();
        words.emplace_back(text.substr(start, pos - start));
        continue;
      }
      if (is_bert_punct(cp)) {
        flush();
        words.emplace_back(1u, static_cast<char>(cp));
        continue;
      }
      if (cp >= 'A' && cp <= 'Z') {
        cur.push_back(static_cast<char>(cp - 'A' + 'a'));
      } else {
        cur.append(text.substr(start, pos - start));
      }
    }
    flush();

    // 2. Greedy longest-match WordPiece.
    // GGUF-converted BERT vocabs prefix word-initial pieces with U+2581 ("▁")
    // and leave continuations unprefixed; standard BERT vocabs prefix
    // continuations with "##".
    std::vector<int32_t> out;
    for (const auto& w : words) {
      if (w.size() > 200u) {
        out.push_back(unk_id_);
        continue;
      }
      size_t start = 0;
      bool bad = false;
      std::vector<int32_t> sub;
      while (start < w.size()) {
        size_t end = w.size();
        int32_t found = -1;
        while (start < end) {
          std::string piece;
          if (wp_sp_prefix_) {
            piece = (start == 0u) ? ("\xE2\x96\x81" + w.substr(start, end - start))
                                  : w.substr(start, end - start);
          } else {
            piece = (start > 0u) ? ("##" + w.substr(start, end - start))
                                 : w.substr(start, end - start);
          }
          const auto it = piece_to_id_.find(piece);
          if (it != piece_to_id_.end()) {
            found = it->second;
            break;
          }
          // Step back one UTF-8 character.
          --end;
          while (end > start && (static_cast<uint8_t>(w[end]) & 0xC0u) == 0x80u) --end;
        }
        if (found < 0) {
          bad = true;
          break;
        }
        sub.push_back(found);
        start = end;
      }
      if (bad) {
        out.push_back(unk_id_);
      } else {
        out.insert(out.end(), sub.begin(), sub.end());
      }
    }
    return out;
  }

  [[nodiscard]] std::vector<int32_t> encode_unigram(std::string_view text) const {
    // SentencePiece whitespace normalization + U+2581 ("▁") prefix.
    static constexpr std::string_view kSpSpace = "\xE2\x96\x81";
    std::string norm;
    norm.reserve(text.size() + 8u);
    if (add_space_prefix_) norm.append(kSpSpace);
    bool prev_ws = true;
    for (size_t i = 0; i < text.size(); ++i) {
      const char c = text[i];
      const bool is_ws = (c == ' ' || c == '\t' || c == '\n' || c == '\r');
      if (is_ws) {
        if (remove_extra_ws_ && prev_ws) continue;
        norm.append(kSpSpace);
        prev_ws = true;
      } else {
        norm.push_back(c);
        prev_ws = false;
      }
    }
    if (norm.empty()) return {};
    // Trim trailing lone space marker produced by trailing whitespace when removing extra ws.
    if (remove_extra_ws_ && norm.size() > kSpSpace.size() &&
        std::string_view(norm).ends_with(kSpSpace)) {
      norm.resize(norm.size() - kSpSpace.size());
    }

    // Viterbi DP maximizing sum of piece log-scores over UTF-8 byte boundaries.
    const size_t n = norm.size();
    constexpr float kNegInf = -1e30f;
    std::vector<float> best_score(n + 1u, kNegInf);
    std::vector<size_t> back_pos(n + 1u, 0u);
    std::vector<int32_t> back_id(n + 1u, unk_id_);
    best_score[0] = 0.0f;

    std::string_view sv(norm);
    for (size_t i = 0; i < n; ++i) {
      if (best_score[i] <= kNegInf * 0.5f) continue;
      // Only start at UTF-8 codepoint boundaries.
      if ((static_cast<uint8_t>(norm[i]) & 0xC0u) == 0x80u) continue;

      bool matched_single_cp = false;
      size_t cp_end = i;
      (void)next_utf8(sv, cp_end);
      const size_t limit = std::min(n, i + max_piece_bytes_);

      for (size_t j = cp_end; j <= limit; ) {
        const auto it = piece_to_id_.find(std::string(sv.substr(i, j - i)));
        if (it != piece_to_id_.end()) {
          const int32_t id = it->second;
          const float sc = (id >= 0 && static_cast<size_t>(id) < scores_.size())
                               ? scores_[static_cast<size_t>(id)]
                               : 0.0f;
          const float cand = best_score[i] + sc;
          if (cand > best_score[j]) {
            best_score[j] = cand;
            back_pos[j] = i;
            back_id[j] = id;
          }
          if (j == cp_end) matched_single_cp = true;
        }
        if (j == n) break;
        (void)next_utf8(sv, j);
      }

      if (!matched_single_cp) {
        const float cand = best_score[i] + unk_score_;
        if (cand > best_score[cp_end]) {
          best_score[cp_end] = cand;
          back_pos[cp_end] = i;
          back_id[cp_end] = unk_id_;
        }
      }
    }

    // Backtrack and collapse consecutive UNKs (matching SentencePiece behavior).
    std::vector<int32_t> rev;
    for (size_t cur = n; cur > 0u; ) {
      rev.push_back(back_id[cur]);
      cur = back_pos[cur];
    }
    std::vector<int32_t> out;
    out.reserve(rev.size());
    for (auto it = rev.rbegin(); it != rev.rend(); ++it) {
      if (*it == unk_id_ && !out.empty() && out.back() == unk_id_) continue;
      out.push_back(*it);
    }
    return out;
  }

  bool loaded_ = false;
  EncoderTokKind kind_ = EncoderTokKind::Unigram;
  int32_t bos_id_ = 0;
  int32_t eos_id_ = 2;
  int32_t sep_id_ = 2;
  int32_t pad_id_ = 1;
  int32_t unk_id_ = 3;
  bool add_bos_ = true;
  bool add_eos_ = true;
  bool add_sep_ = false;
  bool add_space_prefix_ = true;
  bool remove_extra_ws_ = true;
  bool wp_sp_prefix_ = false;
  float unk_score_ = -20.0f;
  size_t max_piece_bytes_ = 1u;

  std::vector<std::string> tokens_;
  std::vector<float> scores_;
  std::vector<int32_t> token_types_;
  std::unordered_map<std::string, int32_t> piece_to_id_;
  std::array<int32_t, 256> byte_tok_{[]() {
    std::array<int32_t, 256> a{};
    a.fill(-1);
    return a;
  }()};
  TokenizerTable bpe_;
};

}  // namespace kps::keel::encoder
