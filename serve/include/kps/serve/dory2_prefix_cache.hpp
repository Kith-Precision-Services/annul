// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Serve — Clean-room automatic prompt-prefix cache for Dory 2.0 multi-slot
// serving. Tracks per-slot committed token history, LRU idle-slot selection,
// zero-KV-copy GDP snapshot reuse, and bounded automatic shared-prefix snapshot
// capture with strict cross-tenant isolation. Header-only C++20.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kps::serve::dory2 {

[[nodiscard]] inline uint64_t hash_scope_ns(std::string_view ns) noexcept {
  if (ns.empty()) return 0ull;
  uint64_t h = 14695981039346656037ull;
  for (unsigned char c : ns) {
    h ^= static_cast<uint64_t>(c);
    h *= 1099511628211ull;
  }
  return h ? h : 1ull;
}

struct PrefixCacheConfig {
  int32_t num_slots = 1;
  size_t min_prefix_tokens = 16;
  size_t max_snapshots = 8;
  size_t max_recent_prompts = 64;
  size_t max_recent_prompt_tokens = 4096;
  bool enabled = true;
  std::function<bool(int32_t)> is_slot_pinned{};
};

struct PrefixCacheStats {
  uint64_t prefix_hits = 0;
  uint64_t prefix_misses = 0;
  uint64_t prefix_tokens_saved = 0;
  uint32_t slots_busy = 0;
  uint32_t slots_total = 0;
  uint32_t cached_snapshots = 0;
};

struct PromptPlanInput {
  std::span<const int32_t> prompt_ids{};
  bool allow_prefix_reuse = true;
  uint64_t scope_id = 0;
  uint64_t scope_ns = 0;
};

struct SlotAcquirePlan {
  bool acquired = false;
  int32_t slot = -1;
  bool prefix_hit = false;
  bool needs_reset = true;
  bool needs_rewind = false;
  std::string rewind_snapshot_id;
  size_t matched_prefix_len = 0;
  size_t delta_offset = 0;
  bool should_save_snapshot = false;
  size_t save_snapshot_at = 0;
  std::string save_snapshot_id;
};

class Dory2SlotPrefixCache {
 public:
  explicit Dory2SlotPrefixCache(PrefixCacheConfig cfg = {}) : cfg_(cfg) {
    if (cfg_.num_slots < 1) cfg_.num_slots = 1;
    slots_.resize(static_cast<size_t>(cfg_.num_slots));
    snap_pool_.reserve(cfg_.max_snapshots);
    for (size_t i = 0; i < cfg_.max_snapshots; ++i) {
      SnapshotEntry e{};
      e.id = "__dory2_auto_pfx_" + std::to_string(i);
      snap_pool_.push_back(std::move(e));
    }
  }

  [[nodiscard]] static size_t longest_common_prefix(
      std::span<const int32_t> a, std::span<const int32_t> b) noexcept {
    const size_t n = std::min(a.size(), b.size());
    size_t k = 0;
    while (k < n && a[k] == b[k]) ++k;
    return k;
  }

  [[nodiscard]] int32_t num_slots() const noexcept {
    return cfg_.num_slots;
  }

  [[nodiscard]] SlotAcquirePlan acquire_for_prompt(
      std::span<const int32_t> prompt_ids,
      bool allow_prefix_reuse,
      bool supports_snapshots,
      uint64_t scope_id = 0,
      uint64_t scope_ns = 0) {
    std::lock_guard<std::mutex> lk(mu_);
    PromptPlanInput single{prompt_ids, allow_prefix_reuse, scope_id, scope_ns};
    auto plans = plan_batch_locked(std::span<const PromptPlanInput>(&single, 1u), supports_snapshots);
    return plans.empty() ? SlotAcquirePlan{} : std::move(plans[0]);
  }

  // Two-pass batch planner:
  //   Pass 1 assigns prefix-hitting items to their best idle matching slots first
  //   so a miss earlier in the batch cannot evict a hot prefix needed by a later item.
  //   Pass 2 assigns remaining items to LRU idle slots.
  [[nodiscard]] std::vector<SlotAcquirePlan> plan_batch(
      std::span<const PromptPlanInput> items,
      bool supports_snapshots) {
    std::lock_guard<std::mutex> lk(mu_);
    return plan_batch_locked(items, supports_snapshots);
  }

  void on_slot_reset(int32_t slot) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return;
    auto& st = slots_[static_cast<size_t>(slot)];
    st.tokens.clear();
    st.scope_id = 0;
    st.scope_ns = 0;
    clear_slot_snapshots_locked(slot, /*clear_reserved=*/false);
  }

  void on_slot_rewound(int32_t slot, size_t new_pos) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return;
    auto& st = slots_[static_cast<size_t>(slot)];
    if (new_pos < st.tokens.size()) {
      st.tokens.resize(new_pos);
    }
    for (auto& e : snap_pool_) {
      if (e.in_use && e.slot == slot && e.pos > new_pos) {
        e.in_use = false;
        e.slot = -1;
        e.pos = 0;
        e.scope_id = 0;
        e.scope_ns = 0;
        e.last_used_tick = 0;
      }
    }
  }

  void on_snapshot_saved(
      int32_t slot,
      std::string_view snapshot_id,
      size_t pos,
      std::span<const int32_t> prefix_tokens,
      uint64_t scope_id = 0,
      uint64_t scope_ns = 0) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return;
    auto& st = slots_[static_cast<size_t>(slot)];
    st.tokens.assign(prefix_tokens.begin(), prefix_tokens.end());
    st.scope_id = scope_id;
    st.scope_ns = scope_ns;
    for (auto& e : snap_pool_) {
      if (e.id == snapshot_id) {
        e.in_use = true;
        e.reserved = false;
        e.reserved_slot = -1;
        e.slot = slot;
        e.pos = pos;
        e.scope_id = scope_id;
        e.scope_ns = scope_ns;
        e.last_used_tick = ++tick_;
        return;
      }
    }
  }

  void on_snapshot_aborted(std::string_view snapshot_id) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& e : snap_pool_) {
      if (e.id == snapshot_id) {
        e.reserved = false;
        e.reserved_slot = -1;
        return;
      }
    }
  }

  void on_slot_committed(
      int32_t slot,
      std::span<const int32_t> full_tokens,
      uint64_t scope_id = 0,
      uint64_t scope_ns = 0) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return;
    auto& st = slots_[static_cast<size_t>(slot)];
    st.tokens.assign(full_tokens.begin(), full_tokens.end());
    st.scope_id = scope_id;
    st.scope_ns = scope_ns;
    for (auto& e : snap_pool_) {
      if (e.reserved && e.reserved_slot == slot) {
        e.reserved = false;
        e.reserved_slot = -1;
      }
    }
  }

  // Invalidates tracked token history and any auto-snapshots owned by `slot`
  // (e.g., when an explicit stateful request modifies the slot outside the cache).
  void invalidate_slot(int32_t slot) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return;
    auto& st = slots_[static_cast<size_t>(slot)];
    st.tokens.clear();
    st.scope_id = 0;
    st.scope_ns = 0;
    clear_slot_snapshots_locked(slot, /*clear_reserved=*/true);
  }

  void release_slot(int32_t slot) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return;
    slots_[static_cast<size_t>(slot)].busy = false;
    for (auto& e : snap_pool_) {
      if (e.reserved && e.reserved_slot == slot) {
        e.reserved = false;
        e.reserved_slot = -1;
      }
    }
  }

  [[nodiscard]] bool is_slot_busy(int32_t slot) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return false;
    return slots_[static_cast<size_t>(slot)].busy;
  }

  [[nodiscard]] std::vector<int32_t> slot_tokens(int32_t slot) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return {};
    return slots_[static_cast<size_t>(slot)].tokens;
  }

  [[nodiscard]] size_t active_snapshot_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    size_t n = 0;
    for (const auto& e : snap_pool_) {
      if (e.in_use) ++n;
    }
    return n;
  }

  [[nodiscard]] PrefixCacheStats stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    PrefixCacheStats st{};
    st.prefix_hits = prefix_hits_;
    st.prefix_misses = prefix_misses_;
    st.prefix_tokens_saved = prefix_tokens_saved_;
    st.slots_total = static_cast<uint32_t>(slots_.size());
    for (const auto& sl : slots_) {
      if (sl.busy) ++st.slots_busy;
    }
    for (const auto& e : snap_pool_) {
      if (e.in_use) ++st.cached_snapshots;
    }
    return st;
  }

 private:
  struct SlotState {
    std::vector<int32_t> tokens;
    uint64_t scope_id = 0;
    uint64_t scope_ns = 0;
    bool busy = false;
    uint64_t last_used_tick = 0;
  };

  struct SnapshotEntry {
    std::string id;
    bool in_use = false;
    bool reserved = false;
    int32_t reserved_slot = -1;
    int32_t slot = -1;
    size_t pos = 0;
    uint64_t scope_id = 0;
    uint64_t scope_ns = 0;
    uint64_t last_used_tick = 0;
  };

  struct RecentPromptEntry {
    std::vector<int32_t> tokens;
    uint64_t scope_id = 0;
    uint64_t scope_ns = 0;
  };

  struct MatchCandidate {
    int32_t slot = -1;
    size_t matched_len = 0;
    bool needs_rewind = false;
    size_t snap_idx = std::numeric_limits<size_t>::max();
    uint64_t slot_tick = 0;
  };

  [[nodiscard]] bool valid_slot_locked(int32_t slot) const noexcept {
    return slot >= 0 && static_cast<size_t>(slot) < slots_.size();
  }

  void clear_slot_snapshots_locked(int32_t slot, bool clear_reserved) noexcept {
    for (auto& e : snap_pool_) {
      if (e.in_use && e.slot == slot) {
        e.in_use = false;
        e.slot = -1;
        e.pos = 0;
        e.scope_id = 0;
        e.scope_ns = 0;
        e.last_used_tick = 0;
      }
      if (clear_reserved && e.reserved && e.reserved_slot == slot) {
        e.reserved = false;
        e.reserved_slot = -1;
      }
    }
  }

  [[nodiscard]] MatchCandidate find_best_match_locked(
      std::span<const int32_t> prompt_ids,
      bool supports_snapshots,
      uint64_t scope_id,
      uint64_t scope_ns) const {
    MatchCandidate best{};
    if (!cfg_.enabled || cfg_.min_prefix_tokens == 0 || prompt_ids.size() < 2u) {
      return best;
    }
    const size_t max_usable = prompt_ids.size() - 1u;  // Always leave >= 1 delta token.

    for (size_t s = 0; s < slots_.size(); ++s) {
      const auto& sl = slots_[s];
      if (sl.busy || sl.tokens.empty()) continue;
      if (sl.scope_id != scope_id || sl.scope_ns != scope_ns) continue;
      if (cfg_.is_slot_pinned && cfg_.is_slot_pinned(static_cast<int32_t>(s))) continue;

      const size_t common = longest_common_prefix(sl.tokens, prompt_ids);
      if (common < cfg_.min_prefix_tokens) continue;

      MatchCandidate cand{};
      cand.slot = static_cast<int32_t>(s);
      cand.slot_tick = sl.last_used_tick;

      // Option A: Direct continuation with zero GDP rewind and zero KV copy.
      if (sl.tokens.size() >= cfg_.min_prefix_tokens &&
          sl.tokens.size() <= max_usable &&
          common == sl.tokens.size()) {
        cand.matched_len = sl.tokens.size();
        cand.needs_rewind = false;
      }

      // Option B: Rewind to longest saved snapshot on this slot <= min(common, max_usable).
      if (supports_snapshots) {
        for (size_t j = 0; j < snap_pool_.size(); ++j) {
          const auto& e = snap_pool_[j];
          if (!e.in_use || e.reserved || e.slot != static_cast<int32_t>(s)) continue;
          if (e.scope_id != scope_id || e.scope_ns != scope_ns) continue;
          if (e.pos < cfg_.min_prefix_tokens || e.pos > common ||
              e.pos > max_usable || e.pos > sl.tokens.size()) {
            continue;
          }
          if (e.pos > cand.matched_len) {
            cand.matched_len = e.pos;
            cand.needs_rewind = true;
            cand.snap_idx = j;
          }
        }
      }

      if (cand.matched_len < cfg_.min_prefix_tokens) continue;

      const bool better =
          (cand.matched_len > best.matched_len) ||
          (cand.matched_len == best.matched_len && !cand.needs_rewind && best.needs_rewind) ||
          (cand.matched_len == best.matched_len && cand.needs_rewind == best.needs_rewind &&
           (best.slot < 0 || cand.slot_tick < best.slot_tick));
      if (better) {
        best = cand;
      }
    }
    return best;
  }

  [[nodiscard]] int32_t find_lru_idle_slot_locked() const noexcept {
    int32_t best_slot = -1;
    uint64_t best_tick = std::numeric_limits<uint64_t>::max();
    for (size_t s = 0; s < slots_.size(); ++s) {
      if (slots_[s].busy) continue;
      if (cfg_.is_slot_pinned && cfg_.is_slot_pinned(static_cast<int32_t>(s))) continue;
      if (best_slot < 0 || slots_[s].last_used_tick < best_tick) {
        best_slot = static_cast<int32_t>(s);
        best_tick = slots_[s].last_used_tick;
      }
    }
    return best_slot;
  }

  [[nodiscard]] size_t find_shared_prefix_boundary_locked(
      std::span<const int32_t> prompt_ids,
      uint64_t scope_id,
      uint64_t scope_ns,
      std::span<const PromptPlanInput> batch_items,
      size_t self_idx) const noexcept {
    if (prompt_ids.size() <= cfg_.min_prefix_tokens || prompt_ids.size() < 2u) return 0;
    const size_t max_usable = prompt_ids.size() - 1u;
    size_t best_l = 0;

    for (const auto& prev : recent_prompts_) {
      if (prev.scope_id != scope_id || prev.scope_ns != scope_ns) continue;
      const size_t c = longest_common_prefix(prompt_ids, prev.tokens);
      const size_t usable = std::min(c, max_usable);
      if (usable >= cfg_.min_prefix_tokens && usable > best_l) {
        best_l = usable;
      }
    }
    for (size_t j = 0; j < batch_items.size(); ++j) {
      if (j == self_idx) continue;
      if (!batch_items[j].allow_prefix_reuse) continue;
      if (batch_items[j].scope_id != scope_id || batch_items[j].scope_ns != scope_ns) continue;
      const size_t c = longest_common_prefix(prompt_ids, batch_items[j].prompt_ids);
      const size_t usable = std::min(c, max_usable);
      if (usable >= cfg_.min_prefix_tokens && usable > best_l) {
        best_l = usable;
      }
    }
    return best_l;
  }

  [[nodiscard]] size_t reserve_snapshot_entry_locked(int32_t target_slot, bool target_will_reset) noexcept {
    if (snap_pool_.empty()) return std::numeric_limits<size_t>::max();

    // 1. Prefer an unused, unreserved pool entry.
    for (size_t j = 0; j < snap_pool_.size(); ++j) {
      if (!snap_pool_[j].in_use && !snap_pool_[j].reserved) {
        snap_pool_[j].reserved = true;
        snap_pool_[j].reserved_slot = target_slot;
        return j;
      }
    }

    // 2. If target_slot will be reset anyway, reuse an existing entry owned by target_slot.
    if (target_will_reset) {
      for (size_t j = 0; j < snap_pool_.size(); ++j) {
        if (!snap_pool_[j].reserved && snap_pool_[j].in_use && snap_pool_[j].slot == target_slot) {
          snap_pool_[j].in_use = false;
          snap_pool_[j].slot = -1;
          snap_pool_[j].pos = 0;
          snap_pool_[j].scope_id = 0;
          snap_pool_[j].scope_ns = 0;
          snap_pool_[j].reserved = true;
          snap_pool_[j].reserved_slot = target_slot;
          return j;
        }
      }
    }

    // 3. Evict the LRU snapshot whose owning slot is not currently busy.
    size_t victim = std::numeric_limits<size_t>::max();
    uint64_t victim_tick = std::numeric_limits<uint64_t>::max();
    for (size_t j = 0; j < snap_pool_.size(); ++j) {
      const auto& e = snap_pool_[j];
      if (e.reserved) continue;
      if (e.in_use && valid_slot_locked(e.slot) &&
          (slots_[static_cast<size_t>(e.slot)].busy ||
           (cfg_.is_slot_pinned && cfg_.is_slot_pinned(e.slot)))) {
        continue;
      }
      if (victim == std::numeric_limits<size_t>::max() || e.last_used_tick < victim_tick) {
        victim = j;
        victim_tick = e.last_used_tick;
      }
    }
    if (victim != std::numeric_limits<size_t>::max()) {
      snap_pool_[victim].in_use = false;
      snap_pool_[victim].slot = -1;
      snap_pool_[victim].pos = 0;
      snap_pool_[victim].scope_id = 0;
      snap_pool_[victim].scope_ns = 0;
      snap_pool_[victim].reserved = true;
      snap_pool_[victim].reserved_slot = target_slot;
    }
    return victim;
  }

  void record_recent_prompt_locked(
      std::span<const int32_t> prompt_ids, uint64_t scope_id, uint64_t scope_ns) {
    if (!cfg_.enabled || cfg_.max_recent_prompts == 0 ||
        prompt_ids.size() < cfg_.min_prefix_tokens) {
      return;
    }
    const size_t cap = std::min(prompt_ids.size(), cfg_.max_recent_prompt_tokens);
    std::vector<int32_t> copy(prompt_ids.begin(), prompt_ids.begin() + static_cast<std::ptrdiff_t>(cap));
    // Avoid duplicating the exact most-recent entry within the same scope.
    if (!recent_prompts_.empty() &&
        recent_prompts_.back().scope_id == scope_id &&
        recent_prompts_.back().scope_ns == scope_ns &&
        recent_prompts_.back().tokens == copy) {
      return;
    }
    if (recent_prompts_.size() >= cfg_.max_recent_prompts) {
      recent_prompts_.pop_front();
    }
    recent_prompts_.push_back(RecentPromptEntry{std::move(copy), scope_id, scope_ns});
  }

  [[nodiscard]] std::vector<SlotAcquirePlan> plan_batch_locked(
      std::span<const PromptPlanInput> items,
      bool supports_snapshots) {
    const size_t n = items.size();
    std::vector<SlotAcquirePlan> plans(n);
    std::vector<bool> assigned(n, false);

    // Pass 1: Greedily match prefix-hitting requests to their best idle slots first.
    if (cfg_.enabled && cfg_.min_prefix_tokens > 0) {
      while (true) {
        size_t best_item = std::numeric_limits<size_t>::max();
        MatchCandidate best_cand{};
        for (size_t i = 0; i < n; ++i) {
          if (assigned[i] || !items[i].allow_prefix_reuse) continue;
          const auto cand = find_best_match_locked(
              items[i].prompt_ids, supports_snapshots, items[i].scope_id, items[i].scope_ns);
          if (cand.slot < 0) continue;
          const bool better =
              (cand.matched_len > best_cand.matched_len) ||
              (cand.matched_len == best_cand.matched_len && !cand.needs_rewind && best_cand.needs_rewind);
          if (better) {
            best_item = i;
            best_cand = cand;
          }
        }
        if (best_item == std::numeric_limits<size_t>::max()) break;

        assigned[best_item] = true;
        auto& sl = slots_[static_cast<size_t>(best_cand.slot)];
        sl.busy = true;
        sl.last_used_tick = ++tick_;

        auto& p = plans[best_item];
        p.acquired = true;
        p.slot = best_cand.slot;
        p.prefix_hit = true;
        p.needs_reset = false;
        p.needs_rewind = best_cand.needs_rewind;
        p.matched_prefix_len = best_cand.matched_len;
        p.delta_offset = best_cand.matched_len;
        if (best_cand.needs_rewind && best_cand.snap_idx < snap_pool_.size()) {
          snap_pool_[best_cand.snap_idx].last_used_tick = tick_;
          p.rewind_snapshot_id = snap_pool_[best_cand.snap_idx].id;
        }
        ++prefix_hits_;
        prefix_tokens_saved_ += best_cand.matched_len;
      }
    }

    // Pass 2: Assign remaining (miss) items to LRU idle slots.
    for (size_t i = 0; i < n; ++i) {
      if (assigned[i]) continue;
      const int32_t lru_slot = find_lru_idle_slot_locked();
      if (lru_slot < 0) continue;

      assigned[i] = true;
      auto& sl = slots_[static_cast<size_t>(lru_slot)];
      sl.busy = true;
      sl.last_used_tick = ++tick_;

      auto& p = plans[i];
      p.acquired = true;
      p.slot = lru_slot;
      p.prefix_hit = false;
      p.needs_reset = true;
      p.needs_rewind = false;
      p.matched_prefix_len = 0;
      p.delta_offset = 0;
      ++prefix_misses_;
    }

    // Pass 3: Automatic shared-prefix snapshot proposals for acquired items.
    if (cfg_.enabled && supports_snapshots && !snap_pool_.empty()) {
      for (size_t i = 0; i < n; ++i) {
        auto& p = plans[i];
        if (!p.acquired || !items[i].allow_prefix_reuse) continue;
        const size_t shared_l = find_shared_prefix_boundary_locked(
            items[i].prompt_ids, items[i].scope_id, items[i].scope_ns, items, i);
        if (shared_l < cfg_.min_prefix_tokens || shared_l <= p.matched_prefix_len) continue;

        const size_t snap_idx = reserve_snapshot_entry_locked(p.slot, p.needs_reset);
        if (snap_idx < snap_pool_.size()) {
          p.should_save_snapshot = true;
          p.save_snapshot_at = shared_l;
          p.save_snapshot_id = snap_pool_[snap_idx].id;
        }
      }
    }

    // Pass 4: Record acquired prompts into bounded recent prompt history.
    for (size_t i = 0; i < n; ++i) {
      if (plans[i].acquired && items[i].allow_prefix_reuse) {
        record_recent_prompt_locked(items[i].prompt_ids, items[i].scope_id, items[i].scope_ns);
      }
    }

    return plans;
  }

  PrefixCacheConfig cfg_;
  mutable std::mutex mu_;
  std::vector<SlotState> slots_;
  std::vector<SnapshotEntry> snap_pool_;
  std::deque<RecentPromptEntry> recent_prompts_;
  uint64_t tick_ = 0;
  uint64_t prefix_hits_ = 0;
  uint64_t prefix_misses_ = 0;
  uint64_t prefix_tokens_saved_ = 0;
};

}  // namespace kps::serve::dory2
