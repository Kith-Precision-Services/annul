// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Deterministic `engram.v1`/`engram.v2` host-RAM multi-head bigram/trigram hashing matching
// `incubator/src/nano/engram.rs` byte-for-byte. Shared by `gemma4_engine.hpp` and
// `annul_muse_engram_extract.cpp` with zero backend dependencies.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "kps/keel/tokenizer.hpp"

namespace kps::keel::gemma4 {

struct EngramTriple {
  uint32_t prev2 = 0u;
  uint32_t prev1 = 0u;
  uint32_t cur = 0u;
  int32_t abs_pos = 0;
  uint32_t c_prev2 = 0u;
  uint32_t c_prev1 = 0u;
  uint32_t c_cur = 0u;
  uint32_t c_seen = 0u;
};

static constexpr int32_t kEngramHeads = 4;
static constexpr int32_t kEngramHeadDim = 64;
static constexpr int32_t kEngramDim = kEngramHeads * kEngramHeadDim;  // 256
static constexpr int32_t kEngramBridgeSkip = -1;
static constexpr uint64_t kEngramSeeds[4] = {
    0x1111222233334444ULL, 0x5555666677778888ULL,
    0x9999AAAABBBBCCCCULL, 0xDDDDEEEEFFFF0001ULL};
static constexpr uint64_t kEngramM1 = 0x9E3779B97F4A7C15ULL;
static constexpr uint64_t kEngramM2 = 0xBF58476D1CE4E5B9ULL;
static constexpr uint64_t kEngramM3 = 0x517CC1B727220A95ULL;
static constexpr uint64_t kEngramMix = 0x94D049BB133111EBULL;

[[nodiscard]] inline size_t engram_hash2(uint32_t a, uint32_t b, uint64_t seed,
                                         size_t buckets) noexcept {
  const uint64_t x =
      ((uint64_t(a) * kEngramM1) ^ (uint64_t(b) * kEngramM2) ^ seed) * kEngramMix;
  return static_cast<size_t>(x >> 32) % buckets;
}

[[nodiscard]] inline size_t engram_hash3(uint32_t a, uint32_t b, uint32_t c, uint64_t seed,
                                         size_t buckets) noexcept {
  const uint64_t x =
      ((uint64_t(a) * kEngramM1) ^ (uint64_t(b) * kEngramM2) ^
       (uint64_t(c) * kEngramM3) ^ seed) * kEngramMix;
  return static_cast<size_t>(x >> 32) % buckets;
}

[[nodiscard]] inline uint32_t engram_canon_or_raw(
    const std::vector<int32_t>& canon, uint32_t tok) noexcept {
  const size_t idx = static_cast<size_t>(tok);
  if (idx < canon.size() && canon[idx] >= 0) {
    return static_cast<uint32_t>(canon[idx]);
  }
  return tok;
}

struct EngramCanonState {
  uint32_t c_prev2 = 0u;
  uint32_t c_prev1 = 0u;
  uint32_t c_cur = 0u;
  uint32_t c_seen = 0u;

  void advance(const std::vector<int32_t>& canon, uint32_t tok) noexcept {
    if (canon.empty()) return;
    const size_t idx = static_cast<size_t>(tok);
    const int32_t cid = (idx < canon.size()) ? canon[idx] : static_cast<int32_t>(tok);
    if (cid >= 0) {
      c_prev2 = c_prev1;
      c_prev1 = c_cur;
      c_cur = static_cast<uint32_t>(cid);
      if (c_seen != UINT32_MAX) ++c_seen;
    }
  }

  [[nodiscard]] EngramTriple to_triple(
      uint32_t prev2, uint32_t prev1, uint32_t cur, int32_t abs_pos) const noexcept {
    return {prev2, prev1, cur, abs_pos, c_prev2, c_prev1, c_cur, c_seen};
  }
};

inline void engram_bucket_ids(
    const EngramTriple& tr,
    const std::vector<int32_t>& canon,
    size_t buckets,
    uint32_t out[kEngramHeads]) noexcept {
  size_t b0, b1, b2, b3;
  if (!canon.empty()) {
    b0 = (tr.c_seen >= 2u) ? engram_hash2(tr.c_prev1, tr.c_cur, kEngramSeeds[0], buckets)
                           : engram_hash2(tr.prev1, tr.cur, kEngramSeeds[0], buckets);
    b1 = engram_hash2(tr.prev1, tr.cur, kEngramSeeds[1], buckets);
    b2 = engram_hash3(tr.c_prev2, tr.c_prev1, tr.c_cur, kEngramSeeds[2], buckets);
    b3 = engram_hash3(
        engram_canon_or_raw(canon, tr.prev2),
        engram_canon_or_raw(canon, tr.prev1),
        engram_canon_or_raw(canon, tr.cur),
        kEngramSeeds[3],
        buckets);
  } else {
    b0 = engram_hash2(tr.prev1, tr.cur, kEngramSeeds[0], buckets);
    b1 = engram_hash2(tr.prev1, tr.cur, kEngramSeeds[1], buckets);
    b2 = engram_hash3(tr.prev2, tr.prev1, tr.cur, kEngramSeeds[2], buckets);
    b3 = engram_hash3(tr.prev2, tr.prev1, tr.cur, kEngramSeeds[3], buckets);
  }
  out[0] = static_cast<uint32_t>(b0);
  out[1] = static_cast<uint32_t>(buckets + b1);
  out[2] = static_cast<uint32_t>(2u * buckets + b2);
  out[3] = static_cast<uint32_t>(3u * buckets + b3);
}

[[nodiscard]] inline std::vector<uint32_t> compute_engram_buckets(
    const std::vector<uint32_t>& ids,
    const std::vector<int32_t>& canon,
    size_t buckets) {
  std::vector<uint32_t> row_ids(ids.size() * static_cast<size_t>(kEngramHeads));
  EngramCanonState cst;
  for (size_t pos = 0; pos < ids.size(); ++pos) {
    const uint32_t cur = ids[pos];
    const uint32_t prev1 = (pos >= 1u) ? ids[pos - 1u] : 0u;
    const uint32_t prev2 = (pos >= 2u) ? ids[pos - 2u] : 0u;
    cst.advance(canon, cur);
    engram_bucket_ids(
        cst.to_triple(prev2, prev1, cur, static_cast<int32_t>(pos)),
        canon,
        buckets,
        row_ids.data() + pos * static_cast<size_t>(kEngramHeads));
  }
  return row_ids;
}

// ===========================================================================
// `engram.v3` Cross-Tokenizer Canonical UTF-8 Multi-Scale Suffix Hashing
// + Hot-Token Collision Shield (shared byte-for-byte with Rust `incubator`)
// ===========================================================================

static constexpr int32_t kEngramV3Version = 3;
static constexpr int32_t kEngramV3Heads = 8;
static constexpr size_t kEngramV3WindowBytes = 24u;
static constexpr int32_t kEngramV3SconvK = 4;
static constexpr int32_t kEngramV3LoopGammaLen = 8;
static constexpr float kEngramV3LoopGammaInit[8] = {
    1.0f, 0.15f, 0.10f, 0.05f, 0.0f, 0.0f, 0.0f, 0.0f};
static constexpr int32_t kEngramV3DefaultSliceDim = 512;
static constexpr int32_t kEngramV3FullDim = 1280;
static constexpr int32_t kEngramV3FullHeadDim = 160;
static constexpr uint32_t kEngramV3ZeroMask = 0xFFFFFFFFu;
static constexpr uint64_t kEngramV3HotPad = 0xFFFFFFFFFFFFFFFFULL;

static constexpr uint64_t kEngramV3Primes64[8] = {
    0x9E3779B97F4A7C55ULL,  // [0] Head 0 hot 6B canonical suffix key
    0xBF58476D1CE4E5FFULL,  // [1] Head 1 hot 12B canonical suffix key
    0x94D049BB13311243ULL,  // [2] Head 2 hashed 6B head A
    0x517CC1B727220AB7ULL,  // [3] Head 3 hashed 6B head B
    0xD6E8FEB86659FD99ULL,  // [4] Head 4 hashed 12B head A
    0xA5A3564E27F886ABULL,  // [5] Head 5 hashed 12B head B
    0x85EBCA77C2B2AE63ULL,  // [6] Head 6 hashed 24B head A
    0xC2B2AE3D27D4EB4FULL   // [7] Head 7 hashed 24B head B
};

[[nodiscard]] inline constexpr bool is_engram_ascii_ws(uint8_t b) noexcept {
  return b == static_cast<uint8_t>(' ') || (b >= 0x09u && b <= 0x0Du);
}

struct EngramV3State {
  std::array<uint8_t, kEngramV3WindowBytes> buf{};
  uint8_t len = 0u;
  bool prev_was_ws = true;

  void reset_special() noexcept {
    len = 0u;
    prev_was_ws = true;
  }

  void push_canon_byte(uint8_t c) noexcept {
    if (len < kEngramV3WindowBytes) {
      buf[len++] = c;
    } else {
      std::memmove(buf.data(), buf.data() + 1u, kEngramV3WindowBytes - 1u);
      buf[kEngramV3WindowBytes - 1u] = c;
    }
  }

  void push_raw_bytes(const uint8_t* raw, size_t n) noexcept {
    for (size_t i = 0u; i < n; ++i) {
      const uint8_t b = raw[i];
      if (is_engram_ascii_ws(b)) {
        if (!prev_was_ws) {
          push_canon_byte(static_cast<uint8_t>(' '));
          prev_was_ws = true;
        }
      } else {
        const uint8_t c = (b >= static_cast<uint8_t>('A') && b <= static_cast<uint8_t>('Z'))
                              ? static_cast<uint8_t>(b + 32u)
                              : b;
        push_canon_byte(c);
        prev_was_ws = false;
      }
    }
  }

  void push_raw_sv(std::string_view sv) noexcept {
    push_raw_bytes(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
  }
};

[[nodiscard]] inline std::pair<std::array<uint8_t, kEngramV3WindowBytes>, size_t>
canonicalize_window(std::string_view raw) noexcept {
  EngramV3State st;
  st.push_raw_sv(raw);
  return {st.buf, static_cast<size_t>(st.len)};
}

[[nodiscard]] inline uint64_t engram_v3_hash_bytes(const uint8_t* window,
                                                   size_t len,
                                                   uint64_t seed_prime) noexcept {
  uint64_t h = seed_prime ^ (static_cast<uint64_t>(len) * 0x9E3779B97F4A7C55ULL);
  for (size_t i = 0u; i < len; ++i) {
    h ^= static_cast<uint64_t>(window[i]);
    h *= seed_prime;
    h ^= (h >> 31u);
  }
  h = (h ^ (h >> 30u)) * 0xBF58476D1CE4E5B9ULL;
  h = (h ^ (h >> 27u)) * 0x94D049BB133111EBULL;
  const uint64_t out = h ^ (h >> 31u);
  return (out == kEngramV3HotPad) ? (kEngramV3HotPad - 1ULL) : out;
}

struct EngramHotTable {
  std::vector<uint64_t> hot_6b;
  std::vector<uint64_t> hot_12b;

  void clear() noexcept {
    hot_6b.clear();
    hot_12b.clear();
  }

  [[nodiscard]] std::optional<size_t> lookup_6b(uint64_t key) const noexcept {
    const auto it = std::lower_bound(hot_6b.begin(), hot_6b.end(), key);
    if (it != hot_6b.end() && *it == key) {
      return static_cast<size_t>(it - hot_6b.begin());
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<size_t> lookup_12b(uint64_t key) const noexcept {
    const auto it = std::lower_bound(hot_12b.begin(), hot_12b.end(), key);
    if (it != hot_12b.end() && *it == key) {
      return static_cast<size_t>(it - hot_12b.begin());
    }
    return std::nullopt;
  }

  [[nodiscard]] bool load_from_i32(const std::vector<uint64_t>& shape,
                                   const std::vector<int32_t>& data,
                                   std::string& err) {
    clear();
    if (shape.size() != 3u || shape[0] != 2u || shape[1] == 0u || shape[2] != 2u) {
      err = "engram.hot_table invalid shape (expected [2, K>=1, 2] I32)";
      return false;
    }
    const size_t k_cap = static_cast<size_t>(shape[1]);
    if (data.size() != 2u * k_cap * 2u) {
      err = "engram.hot_table I32 element count mismatch";
      return false;
    }
    auto decode_row = [&](size_t row, std::vector<uint64_t>& dst) -> bool {
      dst.reserve(k_cap);
      const size_t base = row * k_cap * 2u;
      bool have_prev = false;
      uint64_t prev = 0ULL;
      bool seen_pad = false;
      for (size_t i = 0u; i < k_cap; ++i) {
        const uint64_t lo = static_cast<uint32_t>(data[base + 2u * i]);
        const uint64_t hi = static_cast<uint32_t>(data[base + 2u * i + 1u]);
        const uint64_t v = lo | (hi << 32u);
        if (v == kEngramV3HotPad) {
          seen_pad = true;
          continue;
        }
        if (seen_pad) {
          err = "engram.hot_table has non-pad key after PAD";
          return false;
        }
        if (have_prev && v <= prev) {
          err = "engram.hot_table row is not strictly sorted ascending";
          return false;
        }
        have_prev = true;
        prev = v;
        dst.push_back(v);
      }
      return true;
    };
    return decode_row(0u, hot_6b) && decode_row(1u, hot_12b);
  }
};

inline void engram_v3_bucket_ids(
    const EngramV3State& st,
    bool is_special_pos,
    const EngramHotTable& hot,
    size_t buckets,
    uint32_t out[kEngramV3Heads]) noexcept {
  for (int i = 0; i < kEngramV3Heads; ++i) out[i] = kEngramV3ZeroMask;
  const size_t len = static_cast<size_t>(st.len);
  if (is_special_pos || len < 2u || buckets == 0u) {
    return;
  }
  const uint8_t* win = st.buf.data();

  // 1. 6B scale: Head 0 (Hot Shield) vs Heads 2..4 (hashed 6B).
  const size_t s6 = (len > 6u) ? (len - 6u) : 0u;
  const uint8_t* w6 = win + s6;
  const size_t l6 = len - s6;
  const uint64_t key6 = engram_v3_hash_bytes(w6, l6, kEngramV3Primes64[0]);
  if (const auto rank6 = hot.lookup_6b(key6); rank6 && *rank6 < buckets) {
    out[0] = static_cast<uint32_t>(*rank6);
  } else {
    const size_t b2 = static_cast<size_t>(engram_v3_hash_bytes(w6, l6, kEngramV3Primes64[2])) % buckets;
    const size_t b3 = static_cast<size_t>(engram_v3_hash_bytes(w6, l6, kEngramV3Primes64[3])) % buckets;
    out[2] = static_cast<uint32_t>(2u * buckets + b2);
    out[3] = static_cast<uint32_t>(3u * buckets + b3);
  }

  // 2. 12B scale: Head 1 (Hot Shield) vs Heads 4..6 (hashed 12B).
  bool is_hot_12b = false;
  if (len >= 4u) {
    const size_t s12 = (len > 12u) ? (len - 12u) : 0u;
    const uint8_t* w12 = win + s12;
    const size_t l12 = len - s12;
    const uint64_t key12 = engram_v3_hash_bytes(w12, l12, kEngramV3Primes64[1]);
    if (const auto rank12 = hot.lookup_12b(key12); rank12 && *rank12 < buckets) {
      out[1] = static_cast<uint32_t>(buckets + *rank12);
      is_hot_12b = true;
    } else {
      const size_t b4 = static_cast<size_t>(engram_v3_hash_bytes(w12, l12, kEngramV3Primes64[4])) % buckets;
      const size_t b5 = static_cast<size_t>(engram_v3_hash_bytes(w12, l12, kEngramV3Primes64[5])) % buckets;
      out[4] = static_cast<uint32_t>(4u * buckets + b4);
      out[5] = static_cast<uint32_t>(5u * buckets + b5);
    }
  }

  // 3. 24B scale: Heads 6..8 (hashed 24B, shielded if <=12B hot stop-pattern).
  if (len >= 8u && !(len <= 12u && is_hot_12b)) {
    const size_t b6 = static_cast<size_t>(engram_v3_hash_bytes(win, len, kEngramV3Primes64[6])) % buckets;
    const size_t b7 = static_cast<size_t>(engram_v3_hash_bytes(win, len, kEngramV3Primes64[7])) % buckets;
    out[6] = static_cast<uint32_t>(6u * buckets + b6);
    out[7] = static_cast<uint32_t>(7u * buckets + b7);
  }
}

enum class EngramVocabEncoding : uint8_t {
  SentencePiece = 0,
  Gpt2ByteLevel = 1,
  RawUtf8 = 2,
};

namespace detail_engram_v3 {

[[nodiscard]] inline bool is_engram_special_marker(std::string_view piece) noexcept {
  return piece == "<bos>" || piece == "<eos>" || piece == "<pad>" || piece == "<unk>" ||
         piece == "<|turn>" || piece == "<turn|>" || piece == "<|image|>" ||
         piece == "<|audio>" || piece == "<|audio|>" || piece == "<|video|>" ||
         piece == "<start_of_turn>" || piece == "<end_of_turn>" ||
         piece == "<|im_start|>" || piece == "<|im_end|>" || piece == "<|endoftext|>";
}

[[nodiscard]] inline std::optional<uint8_t> parse_sp_hex_byte(std::string_view piece) noexcept {
  if (piece.size() != 6u || piece[0] != '<' || piece[1] != '0' || piece[2] != 'x' ||
      piece[5] != '>') {
    return std::nullopt;
  }
  auto hex_d = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  const int hi = hex_d(piece[3]);
  const int lo = hex_d(piece[4]);
  if (hi < 0 || lo < 0) return std::nullopt;
  return static_cast<uint8_t>((hi << 4) | lo);
}

[[nodiscard]] inline const std::unordered_map<uint32_t, uint8_t>& gpt2_cp_to_byte() {
  static const std::unordered_map<uint32_t, uint8_t> m = [] {
    std::array<bool, 256> direct{};
    for (int b = '!'; b <= '~'; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[static_cast<size_t>(b)] = true;
    std::unordered_map<uint32_t, uint8_t> out;
    out.reserve(256u);
    uint32_t extra = 0u;
    for (uint32_t b = 0u; b < 256u; ++b) {
      const uint32_t cp = direct[b] ? b : (0x100u + extra++);
      out.emplace(cp, static_cast<uint8_t>(b));
    }
    return out;
  }();
  return m;
}

inline void decode_vocab_piece_to_bytes(std::string_view piece,
                                        EngramVocabEncoding enc,
                                        std::vector<uint8_t>& dst) {
  dst.clear();
  if (enc == EngramVocabEncoding::SentencePiece) {
    if (const auto bv = parse_sp_hex_byte(piece)) {
      dst.push_back(*bv);
      return;
    }
    const auto* b = reinterpret_cast<const uint8_t*>(piece.data());
    const size_t n = piece.size();
    dst.reserve(n);
    for (size_t i = 0u; i < n;) {
      if (i + 3u <= n && b[i] == 0xE2u && b[i + 1u] == 0x96u && b[i + 2u] == 0x81u) {
        dst.push_back(static_cast<uint8_t>(' '));
        i += 3u;
      } else {
        dst.push_back(b[i]);
        ++i;
      }
    }
    return;
  }
  if (enc == EngramVocabEncoding::Gpt2ByteLevel) {
    const auto& inv = gpt2_cp_to_byte();
    const auto* b = reinterpret_cast<const uint8_t*>(piece.data());
    const size_t n = piece.size();
    dst.reserve(n);
    for (size_t i = 0u; i < n;) {
      const uint8_t c0 = b[i];
      uint32_t cp = c0;
      size_t step = 1u;
      if ((c0 & 0x80u) == 0u) {
        cp = c0;
        step = 1u;
      } else if ((c0 & 0xE0u) == 0xC0u && i + 2u <= n) {
        cp = (static_cast<uint32_t>(c0 & 0x1Fu) << 6u) |
             static_cast<uint32_t>(b[i + 1u] & 0x3Fu);
        step = 2u;
      } else if ((c0 & 0xF0u) == 0xE0u && i + 3u <= n) {
        cp = (static_cast<uint32_t>(c0 & 0x0Fu) << 12u) |
             (static_cast<uint32_t>(b[i + 1u] & 0x3Fu) << 6u) |
             static_cast<uint32_t>(b[i + 2u] & 0x3Fu);
        step = 3u;
      } else if ((c0 & 0xF8u) == 0xF0u && i + 4u <= n) {
        cp = (static_cast<uint32_t>(c0 & 0x07u) << 18u) |
             (static_cast<uint32_t>(b[i + 1u] & 0x3Fu) << 12u) |
             (static_cast<uint32_t>(b[i + 2u] & 0x3Fu) << 6u) |
             static_cast<uint32_t>(b[i + 3u] & 0x3Fu);
        step = 4u;
      }
      const auto it = inv.find(cp);
      if (it != inv.end()) {
        dst.push_back(it->second);
      } else {
        dst.insert(dst.end(), b + i, b + i + step);
      }
      i += step;
    }
    return;
  }
  dst.assign(reinterpret_cast<const uint8_t*>(piece.data()),
             reinterpret_cast<const uint8_t*>(piece.data()) + piece.size());
}

}  // namespace detail_engram_v3

struct EngramPieceTable {
  static constexpr uint16_t kSpecialSentinel = 0xFFFFu;
  std::vector<uint8_t> arena;
  std::vector<std::pair<uint32_t, uint16_t>> entries;
  EngramVocabEncoding encoding = EngramVocabEncoding::RawUtf8;

  void clear() noexcept {
    arena.clear();
    entries.clear();
    encoding = EngramVocabEncoding::RawUtf8;
  }

  [[nodiscard]] bool empty() const noexcept { return entries.empty(); }

  static EngramPieceTable from_raw_pieces(
      const std::vector<std::pair<bool, std::string>>& pieces) {
    EngramPieceTable out;
    size_t sp_hits = 0u;
    size_t gi_hits = 0u;
    for (const auto& [is_spec, p] : pieces) {
      if (is_spec || p.empty()) continue;
      const auto* b = reinterpret_cast<const uint8_t*>(p.data());
      if (p.size() >= 3u && b[0] == 0xE2u && b[1] == 0x96u && b[2] == 0x81u) {
        ++sp_hits;
      } else if (p.size() >= 2u && b[0] == 0xC4u && b[1] == 0xA0u) {
        ++gi_hits;
      }
    }
    if (sp_hits > gi_hits && sp_hits > 0u) {
      out.encoding = EngramVocabEncoding::SentencePiece;
    } else if (gi_hits > sp_hits && gi_hits > 0u) {
      out.encoding = EngramVocabEncoding::Gpt2ByteLevel;
    } else {
      out.encoding = EngramVocabEncoding::RawUtf8;
    }
    out.arena.reserve(pieces.size() * 4u);
    out.entries.reserve(pieces.size());
    std::vector<uint8_t> decoded;
    for (const auto& [is_spec, raw] : pieces) {
      if (is_spec || detail_engram_v3::is_engram_special_marker(raw)) {
        out.entries.emplace_back(0u, kSpecialSentinel);
        continue;
      }
      detail_engram_v3::decode_vocab_piece_to_bytes(raw, out.encoding, decoded);
      if (decoded.size() >= kSpecialSentinel) {
        decoded.resize(kSpecialSentinel - 1u);
      }
      const uint32_t off = static_cast<uint32_t>(out.arena.size());
      const uint16_t len = static_cast<uint16_t>(decoded.size());
      out.arena.insert(out.arena.end(), decoded.begin(), decoded.end());
      out.entries.emplace_back(off, len);
    }
    return out;
  }

  static EngramPieceTable from_tokenizer_table(const kps::keel::TokenizerTable& tok) {
    std::vector<std::pair<bool, std::string>> pieces;
    if (!tok.loaded) return {};
    pieces.reserve(tok.tokens.size());
    for (size_t id = 0u; id < tok.tokens.size(); ++id) {
      bool is_spec = false;
      if (id < tok.token_types.size()) {
        const auto tt = static_cast<kps::keel::TokenType>(tok.token_types[id]);
        is_spec = (tt == kps::keel::TokenType::Control ||
                   tt == kps::keel::TokenType::Unused ||
                   tt == kps::keel::TokenType::Unknown);
      }
      pieces.emplace_back(is_spec, tok.tokens[id]);
    }
    return from_raw_pieces(pieces);
  }

  struct PieceView {
    bool is_special = true;
    const uint8_t* data = nullptr;
    size_t len = 0u;
  };

  [[nodiscard]] PieceView piece_bytes(uint32_t tid) const noexcept {
    const size_t idx = static_cast<size_t>(tid);
    if (idx >= entries.size()) return {true, nullptr, 0u};
    const auto [off, len] = entries[idx];
    if (len == kSpecialSentinel) return {true, nullptr, 0u};
    return {false, arena.data() + off, static_cast<size_t>(len)};
  }
};

[[nodiscard]] inline std::vector<uint32_t> compute_engram_v3_buckets(
    const uint32_t* ids,
    size_t n_tokens,
    const EngramPieceTable& pieces,
    const EngramHotTable& hot,
    size_t buckets,
    const uint8_t* is_media = nullptr) {
  std::vector<uint32_t> out(n_tokens * static_cast<size_t>(kEngramV3Heads), kEngramV3ZeroMask);
  EngramV3State st;
  for (size_t pos = 0u; pos < n_tokens; ++pos) {
    const bool media_here = (is_media != nullptr && is_media[pos] != 0u);
    const auto pv = media_here ? EngramPieceTable::PieceView{true, nullptr, 0u}
                               : pieces.piece_bytes(ids[pos]);
    if (pv.is_special) {
      st.reset_special();
      continue;
    }
    st.push_raw_bytes(pv.data, pv.len);
    engram_v3_bucket_ids(
        st, false, hot, buckets, out.data() + pos * static_cast<size_t>(kEngramV3Heads));
  }
  return out;
}

inline void compute_engram_v3_buckets_at_utf8_end(
    std::string_view utf8_prefix,
    const EngramHotTable& hot,
    size_t buckets,
    uint32_t out[kEngramV3Heads]) noexcept {
  EngramV3State st;
  st.push_raw_sv(utf8_prefix);
  engram_v3_bucket_ids(st, false, hot, buckets, out);
}

}  // namespace kps::keel::gemma4
