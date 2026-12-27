// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string_view>
#include <vector>

namespace kps::serve {

// Per-request adaptive tile-width controller for Tier-0 NgramMapPool proposals.
struct NgramSessionState {
  static constexpr int kMinSuffix = 3;
  static constexpr int kMaxMatch = 8;
  static constexpr int kRampHits = 2;
  static constexpr int kStrongJumpAccept = 12;
  static constexpr std::array<int, 3> kTileLadder = {16, 32, 64};

  uint64_t owner{0};  // whose words it may be offered, see NgramMapPool::owner_key
  int level{0};
  int strong_streak{0};
  int width{kTileLadder[0]};
  int retry_at{kMinSuffix};

  void reset() noexcept {
    level = 0;
    strong_streak = 0;
    width = kTileLadder[0];
    retry_at = kMinSuffix;
  }

  void settle(int accepted, int proposed, int generated, int max_width = 64) noexcept {
    const int cap_width = std::clamp(max_width, 4, kTileLadder.back());
    int max_lvl = 0;
    for (int i = 1; i < static_cast<int>(kTileLadder.size()); ++i) {
      if (kTileLadder[static_cast<size_t>(i)] <= cap_width) max_lvl = i;
    }
    const bool full_accept = (proposed > 0 && accepted == proposed);
    if (accepted >= kStrongJumpAccept) {
      level = max_lvl;
      strong_streak = 0;
      retry_at = generated + (full_accept ? 0 : 1);
    } else if (full_accept || (accepted >= kMinSuffix && accepted * 2 >= proposed)) {
      ++strong_streak;
      if (strong_streak >= kRampHits) {
        level = std::min(level + 1, max_lvl);
        strong_streak = 0;
      }
      retry_at = generated + (full_accept ? 0 : 1);
    } else if (accepted > 0) {
      strong_streak = 0;
      level = std::max(0, level - 1);
      retry_at = generated + 1;
    } else {
      strong_streak = 0;
      level = 0;
      retry_at = generated + 4;
    }
    width = std::min(kTileLadder[static_cast<size_t>(level)], cap_width);
  }
};

// Bounded, thread-safe cross-session token n-gram suffix pool (Tier-0 speculative drafter).
// Learns from committed responses across slots (code, JSON schemas, boilerplate, idioms)
// using a fixed ring buffer and open-addressed hash table with LRU-by-recency replacement.
// Every candidate match is verified token-by-token against the ring, and session breaks
// prevent cross-response bleed; every proposed burst is still verified by the target model.
class NgramMapPool {
 public:
  static constexpr int kMinMatch = 3;
  static constexpr int kMaxMatch = 8;
  static constexpr int kMinSuffix = 3;
  static constexpr int kMaxLinearWidth = 64;
  static constexpr int32_t kSessionBreak = -1;
  static constexpr size_t kMinMaxBytes = 64u * 1024u;
  static constexpr size_t kMaxBytesLimit = 16u * 1024u * 1024u;
  static constexpr size_t kDefaultMaxBytes = 9u * 1024u * 1024u;  // 8 MiB table + 256 KiB ring = 8.25 MiB

  explicit NgramMapPool(size_t max_bytes = kDefaultMaxBytes) {
    const size_t budget = std::clamp(max_bytes, kMinMaxBytes, kMaxBytesLimit);
    size_t ring_cap = 1024u;
    const size_t ring_budget = std::max<size_t>(1024u * sizeof(int32_t), budget / 32u);
    while (ring_cap * 2u * sizeof(int32_t) <= ring_budget && ring_cap < 262144u) {
      ring_cap *= 2u;
    }
    // Keep ring sized tightly enough that live k-grams fit comfortably in the table.
    const size_t rem_budget = budget - ring_cap * sizeof(int32_t);
    size_t table_cap = 1024u;
    while (table_cap * 2u * sizeof(Entry) <= rem_budget && table_cap < (1u << 20)) {
      table_cap *= 2u;
    }
    ring_cap_ = ring_cap;
    ring_mask_ = ring_cap - 1u;
    table_cap_ = table_cap;
    table_mask_ = table_cap - 1u;
    ring_.assign(ring_cap_, kSessionBreak);
    table_.assign(table_cap_, Entry{});
  }

  // One map serves every owner: the owner is the start of each key, so nobody finds what another said. It costs no
  // memory, and an owner's words only make way for others' as they always did. The empty name is the shared owner's.
  [[nodiscard]] static uint64_t owner_key(std::string_view name) noexcept {
    if (name.empty()) return 0u;
    uint64_t h = kFnvOffset;
    for (const char c : name) h = hash_step(h, static_cast<unsigned char>(c));
    return finalize_sig(h, static_cast<uint32_t>(name.size()));
  }

  // How many words must match before the pool speaks ahead of the drafter. A match of a few words lands fewer than the
  // drafter does; from about 16 it lands more.
  void set_min_words(int n) noexcept { min_words_ = std::clamp(n, kMinMatch, 256); }
  [[nodiscard]] int min_words() const noexcept { return min_words_; }

  [[nodiscard]] size_t memory_bytes() const noexcept {
    return ring_.capacity() * sizeof(int32_t) + table_.capacity() * sizeof(Entry);
  }
  [[nodiscard]] size_t ring_capacity() const noexcept { return ring_cap_; }
  [[nodiscard]] size_t table_capacity() const noexcept { return table_cap_; }

  void clear() {
    std::unique_lock<std::shared_mutex> lk(mu_);
    std::fill(ring_.begin(), ring_.end(), kSessionBreak);
    std::fill(table_.begin(), table_.end(), Entry{});
    write_cursor_ = 1u;
    ingested_tokens_ = 0u;
    ingested_sessions_ = 0u;
  }

  [[nodiscard]] uint64_t ingested_tokens() const noexcept {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return ingested_tokens_;
  }
  [[nodiscard]] uint64_t ingested_sessions() const noexcept {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return ingested_sessions_;
  }

  // Appends one committed response into the ring and indexes k=3..8 endings.
  // A kSessionBreak sentinel is placed after the response so suffixes never cross sessions.
  void ingest(std::span<const int32_t> tokens, uint64_t owner = 0u) {
    if (tokens.size() < static_cast<size_t>(kMinMatch + kMinSuffix)) return;
    // Skip leading excess if a single response exceeds the ring.
    if (tokens.size() >= ring_cap_) {
      tokens = tokens.last(ring_cap_ - 1u);
    }

    std::unique_lock<std::shared_mutex> lk(mu_);
    const uint64_t start_abs = write_cursor_;
    for (int32_t tok : tokens) {
      ring_[write_cursor_ & ring_mask_] = (tok >= 0) ? tok : kSessionBreak;
      ++write_cursor_;
    }
    const uint64_t end_abs_resp = write_cursor_;
    // Index every k-gram (k=3..8) that has at least kMinSuffix continuation tokens in this response.
    uint64_t seg_start = start_abs;
    for (uint64_t p = start_abs; p <= end_abs_resp; ++p) {
      const bool at_break = (p == end_abs_resp) || (ring_[p & ring_mask_] == kSessionBreak);
      if (!at_break) continue;
      if (p >= seg_start + static_cast<uint64_t>(kMinMatch + kMinSuffix)) {
        const uint64_t max_end = p - static_cast<uint64_t>(kMinSuffix);
        for (uint64_t e = seg_start + static_cast<uint64_t>(kMinMatch); e <= max_end; ++e) {
          const int max_k = static_cast<int>(std::min<uint64_t>(kMaxMatch, e - seg_start));
          uint64_t h = kFnvOffset ^ owner;
          for (int k = 1; k <= max_k; ++k) {
            const uint32_t id = static_cast<uint32_t>(ring_[(e - static_cast<uint64_t>(k)) & ring_mask_]);
            h = hash_step(h, id);
            if (k >= kMinMatch) {
              const uint64_t sig = finalize_sig(h, static_cast<uint32_t>(k));
              insert_entry(sig, e);
            }
          }
        }
      }
      seg_start = p + 1u;
    }
    ring_[write_cursor_ & ring_mask_] = kSessionBreak;
    ++write_cursor_;
    ingested_tokens_ += static_cast<uint64_t>(tokens.size());
    ++ingested_sessions_;
  }

  // Proposes a strictly linear causal chain [history.back(), drafted_0, ..., drafted_{count-1}]
  // using longest-match-first lookup across k=8..3.
  // Returns `count` (>= kMinSuffix) or 0 on miss.
  int propose_linear(std::span<const int32_t> history,
                     int generated,
                     int remaining,
                     NgramSessionState& state,
                     std::vector<int32_t>& out_tokens,
                     int max_width = kMaxLinearWidth) const {
    out_tokens.clear();
    if (remaining < kMinSuffix || generated < state.retry_at ||
        history.size() < static_cast<size_t>(kMinMatch)) {
      return 0;
    }
    const int cap_width = std::clamp(max_width, 1, kMaxLinearWidth);
    const int eff_width = std::min(state.width, cap_width);
    const int max_draft = std::min(eff_width - 1, remaining);
    if (max_draft < kMinSuffix) return 0;

    std::shared_lock<std::shared_mutex> lk(mu_);
    if (write_cursor_ <= static_cast<uint64_t>(kMinMatch + kMinSuffix)) return 0;

    const int max_k = static_cast<int>(std::min<size_t>(kMaxMatch, history.size()));
    std::array<uint64_t, kMaxMatch + 1> sigs{};
    uint64_t h = kFnvOffset ^ state.owner;
    for (int k = 1; k <= max_k; ++k) {
      const int32_t tok = history[history.size() - static_cast<size_t>(k)];
      if (tok < 0) break;
      h = hash_step(h, static_cast<uint32_t>(tok));
      if (k >= kMinMatch) {
        sigs[static_cast<size_t>(k)] = finalize_sig(h, static_cast<uint32_t>(k));
      }
    }

    for (int k = max_k; k >= kMinMatch; --k) {
      const uint64_t sig = sigs[static_cast<size_t>(k)];
      if (sig == 0u) continue;
      const size_t base = static_cast<size_t>(sig) & table_mask_;
      uint64_t best_end = 0u;
      int best_words = 0;
      for (size_t p = 0; p < kProbeSlots; ++p) {
        const Entry& ent = table_[(base + p) & table_mask_];
        if (ent.end_abs == 0u || ent.sig != sig) continue;
        if (!is_valid_match_locked(history, k, ent.end_abs)) continue;
        const int words = (min_words_ > k) ? matched_words_locked(history, k, ent.end_abs) : k;
        if (words < min_words_) continue;
        if (words > best_words || (words == best_words && ent.end_abs > best_end)) best_end = ent.end_abs, best_words = words;
      }
      if (best_end == 0u) continue;

      const int avail = available_suffix_len_locked(best_end, max_draft);
      if (avail < kMinSuffix) continue;
      out_tokens.resize(static_cast<size_t>(avail + 1));
      out_tokens[0] = history.back();
      for (int i = 0; i < avail; ++i) {
        out_tokens[static_cast<size_t>(i + 1)] = ring_[(best_end + static_cast<uint64_t>(i)) & ring_mask_];
      }
      return avail;
    }
    return 0;
  }

 private:
  struct Entry {
    uint64_t sig{0u};
    uint64_t end_abs{0u};  // 0 = empty; monotonic absolute ring index of continuation start
  };

  static constexpr size_t kProbeSlots = 4u;
  static constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
  static constexpr uint64_t kFnvPrime = 1099511628211ULL;

  static uint64_t hash_step(uint64_t h, uint32_t id) noexcept {
    return (h ^ static_cast<uint64_t>(id)) * kFnvPrime;
  }
  static uint64_t finalize_sig(uint64_t h, uint32_t k) noexcept {
    uint64_t x = h ^ (static_cast<uint64_t>(k) * 0x9e3779b97f4a7c15ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= (x >> 31);
    return (x == 0u) ? 1u : x;
  }

  void insert_entry(uint64_t sig, uint64_t end_abs) noexcept {
    const size_t base = static_cast<size_t>(sig) & table_mask_;
    size_t victim = base;
    uint64_t oldest = UINT64_MAX;
    for (size_t p = 0; p < kProbeSlots; ++p) {
      const size_t idx = (base + p) & table_mask_;
      Entry& ent = table_[idx];
      if (ent.end_abs == 0u || ent.sig == sig) {
        ent.sig = sig;
        ent.end_abs = end_abs;
        return;
      }
      if (ent.end_abs < oldest) {
        oldest = ent.end_abs;
        victim = idx;
      }
    }
    table_[victim].sig = sig;
    table_[victim].end_abs = end_abs;
  }

  bool is_valid_match_locked(std::span<const int32_t> history, int k, uint64_t end_abs) const noexcept {
    if (end_abs < static_cast<uint64_t>(k) || end_abs >= write_cursor_) return false;
    // Ensure neither the k-gram nor the required minimum suffix has been overwritten.
    if (write_cursor_ - end_abs >= ring_cap_ - static_cast<uint64_t>(k)) return false;
    for (int i = 1; i <= k; ++i) {
      const int32_t rtok = ring_[(end_abs - static_cast<uint64_t>(i)) & ring_mask_];
      if (rtok == kSessionBreak || rtok != history[history.size() - static_cast<size_t>(i)]) {
        return false;
      }
    }
    return true;
  }

  // How far back a match of `k` words really goes, up to min_words_.
  int matched_words_locked(std::span<const int32_t> history, int k, uint64_t end_abs) const noexcept {
    int n = k;
    while (n < min_words_ && static_cast<size_t>(n) < history.size() && end_abs > static_cast<uint64_t>(n) + 1u &&
           write_cursor_ - end_abs + static_cast<uint64_t>(n) + 1u < ring_cap_) {
      const int32_t rtok = ring_[(end_abs - static_cast<uint64_t>(n) - 1u) & ring_mask_];
      if (rtok == kSessionBreak || rtok != history[history.size() - static_cast<size_t>(n) - 1u]) break;
      ++n;
    }
    return n;
  }

  int available_suffix_len_locked(uint64_t end_abs, int max_draft) const noexcept {
    const uint64_t avail_ring = write_cursor_ - end_abs;
    const int limit = static_cast<int>(std::min<uint64_t>(avail_ring, static_cast<uint64_t>(max_draft)));
    int count = 0;
    for (; count < limit; ++count) {
      if (ring_[(end_abs + static_cast<uint64_t>(count)) & ring_mask_] == kSessionBreak) break;
    }
    return count;
  }

  int min_words_{kMinMatch};
  size_t ring_cap_{0u};
  size_t ring_mask_{0u};
  size_t table_cap_{0u};
  size_t table_mask_{0u};
  mutable std::shared_mutex mu_;
  std::vector<int32_t> ring_;
  std::vector<Entry> table_;
  uint64_t write_cursor_{1u};
  uint64_t ingested_tokens_{0u};
  uint64_t ingested_sessions_{0u};
};

}  // namespace kps::serve
