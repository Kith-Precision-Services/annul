// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Shared zero-GPU-cost CPU rolling n-gram drafter (SlotNgramTable + CpuDraftPolicy)
// composed by Hearth and NemoChonk servers. Define once, compose downstream.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace kps::serve {

// Fixed-size O(1) generation-stamped 4-way open-addressed n-gram continuation table.
// Generation-stamped clear() is O(1) across request resets with zero heap churn.
class SlotNgramTable {
 public:
  explicit SlotNgramTable(std::size_t capacity = 16384) {
    std::size_t cap = 64;
    while (cap < capacity && cap < (std::size_t{1} << 22)) cap <<= 1;
    entries_.resize(cap);
    mask_ = cap - 1;
  }

  void clear() noexcept {
    if (++generation_ == 0) {
      for (auto& e : entries_) e.generation = 0;
      generation_ = 1;
    }
  }

  void put(uint64_t key_hash, uint8_t n, int32_t next_token) noexcept {
    const std::size_t base = static_cast<std::size_t>(key_hash) & mask_;
    std::size_t victim = base;
    uint16_t min_hits = 65535u;
    for (std::size_t p = 0; p < 4u; ++p) {
      auto& slot = entries_[(base + p) & mask_];
      if (slot.generation == generation_ && slot.key_hash == key_hash && slot.n == n) {
        if (slot.next_token == next_token) {
          if (slot.hits < 65535u) ++slot.hits;
        } else {
          slot.next_token = next_token;
          slot.hits = 1u;
        }
        return;
      }
      if (slot.generation != generation_) {
        slot.key_hash = key_hash;
        slot.next_token = next_token;
        slot.generation = generation_;
        slot.n = n;
        slot.hits = 1u;
        return;
      }
      if (slot.hits < min_hits) {
        min_hits = slot.hits;
        victim = (base + p) & mask_;
      }
    }
    auto& slot = entries_[victim];
    slot.key_hash = key_hash;
    slot.next_token = next_token;
    slot.generation = generation_;
    slot.n = n;
    slot.hits = 1u;
  }

  [[nodiscard]] bool get(uint64_t key_hash, uint8_t n, int32_t& out_token,
                         uint16_t min_hits = 1u) const noexcept {
    const std::size_t base = static_cast<std::size_t>(key_hash) & mask_;
    for (std::size_t p = 0; p < 4u; ++p) {
      const auto& slot = entries_[(base + p) & mask_];
      if (slot.generation == generation_ && slot.key_hash == key_hash && slot.n == n) {
        if (slot.hits >= min_hits) {
          out_token = slot.next_token;
          return true;
        }
        return false;
      }
    }
    return false;
  }

 private:
  struct Entry {
    uint64_t key_hash{0};
    int32_t next_token{0};
    uint32_t generation{0};
    uint16_t hits{0};
    uint8_t n{0};
  };

  std::vector<Entry> entries_;
  std::size_t mask_{0};
  uint32_t generation_{1};
};

// Concurrency-adaptive CPU draft length and quality gate (shared between Hearth & Nano).
struct CpuDraftPolicy {
  int32_t min_n{4};
  int32_t max_n{12};
  int32_t max_draft_c1{15};
  int32_t max_draft_c2_4{7};
  int32_t max_draft_c5_plus{4};
  int32_t think_min_match_k{10};
  int32_t cold_min_match_k{6};
  int32_t warm_min_match_k{4};

  [[nodiscard]] int32_t max_draft_for_concurrency(int32_t active_decode_slots) const noexcept {
    if (active_decode_slots <= 1) return max_draft_c1;
    if (active_decode_slots <= 4) return max_draft_c2_4;
    return max_draft_c5_plus;
  }

  [[nodiscard]] bool should_accept_match(
      int32_t first_match_k,
      bool in_think,
      int32_t hit_streak) const noexcept {
    if (first_match_k < min_n) return false;
    if (in_think) return first_match_k >= think_min_match_k;
    if (hit_streak > 0) return first_match_k >= warm_min_match_k;
    return first_match_k >= cold_min_match_k;
  }
};

// Stateless O(max_n) indexing & chaining helpers over SlotNgramTable.
struct SlotNgramOps {
  static constexpr uint64_t kHashBasis = 14695981039346656037ull;
  static constexpr uint64_t kHashPrime = 1099511628211ull;

  [[nodiscard]] static inline uint64_t hash_step(uint64_t h, int32_t tok, int32_t k) noexcept {
    uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(tok)) +
                 0x9e3779b97f4a7c15ull * static_cast<uint64_t>(k);
    x ^= (x >> 30);
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= (x >> 27);
    x *= 0x94d049bb133111ebull;
    x ^= (x >> 31);
    return (h ^ x) * kHashPrime;
  }

  static inline void index_position(
      SlotNgramTable& table,
      std::span<const int32_t> history,
      std::size_t pos,
      int32_t min_n = 4,
      int32_t max_n = 12) noexcept {
    if (pos < static_cast<std::size_t>(min_n) || pos >= history.size()) return;
    const int32_t next_tok = history[pos];
    const int32_t max_k = static_cast<int32_t>(
        std::min<std::size_t>(static_cast<std::size_t>(max_n), pos));
    uint64_t h = kHashBasis;
    for (int32_t k = 1; k <= max_k; ++k) {
      h = hash_step(h, history[pos - static_cast<std::size_t>(k)], k);
      if (k >= min_n) {
        table.put(h, static_cast<uint8_t>(k), next_tok);
      }
    }
  }

  static inline void index_range(
      SlotNgramTable& table,
      std::span<const int32_t> history,
      std::size_t start_pos = 0,
      int32_t min_n = 4,
      int32_t max_n = 12) noexcept {
    const std::size_t begin = std::max<std::size_t>(start_pos, static_cast<std::size_t>(min_n));
    for (std::size_t pos = begin; pos < history.size(); ++pos) {
      index_position(table, history, pos, min_n, max_n);
    }
  }

  // Propose up to `max_tokens` continuation tokens from `table` preferring longest match.
  // Returns number of proposed tokens appended to `out_drafts` (cleared first).
  static inline int32_t propose(
      const SlotNgramTable& table,
      std::span<const int32_t> history,
      int32_t max_tokens,
      int32_t vocab_size,
      std::vector<int32_t>& out_drafts,
      int32_t min_n = 4,
      int32_t max_n = 12,
      const std::function<bool(int32_t)>& is_stop_token = {},
      int32_t* out_first_match_k = nullptr) {
    out_drafts.clear();
    if (out_first_match_k) *out_first_match_k = 0;
    if (max_tokens <= 0 || history.size() < static_cast<std::size_t>(min_n)) return 0;

    constexpr std::size_t kMaxScratch = 64;
    std::array<int32_t, kMaxScratch> scratch{};
    const std::size_t tail_len =
        std::min<std::size_t>(history.size(), static_cast<std::size_t>(max_n));
    for (std::size_t i = 0; i < tail_len; ++i) {
      scratch[i] = history[history.size() - tail_len + i];
    }
    std::size_t cur_len = tail_len;

    for (int32_t step = 0; step < max_tokens; ++step) {
      const int32_t max_k = static_cast<int32_t>(
          std::min<std::size_t>(static_cast<std::size_t>(max_n), cur_len));
      int32_t best_tok = -1;
      int32_t best_k = 0;
      uint64_t h = kHashBasis;
      for (int32_t k = 1; k <= max_k; ++k) {
        h = hash_step(h, scratch[cur_len - static_cast<std::size_t>(k)], k);
        if (k < min_n) continue;
        int32_t cand = -1;
        if (table.get(h, static_cast<uint8_t>(k), cand, 1u)) {
          best_tok = cand;
          best_k = k;
        }
      }
      if (best_tok < 0 || best_tok >= vocab_size) break;
      if (step == 0 && out_first_match_k) *out_first_match_k = best_k;
      out_drafts.push_back(best_tok);
      if (is_stop_token && is_stop_token(best_tok)) break;
      if (cur_len < kMaxScratch) {
        scratch[cur_len++] = best_tok;
      } else {
        std::move(scratch.begin() + 1, scratch.end(), scratch.begin());
        scratch[kMaxScratch - 1] = best_tok;
      }
    }
    return static_cast<int32_t>(out_drafts.size());
  }
};

}  // namespace kps::serve
