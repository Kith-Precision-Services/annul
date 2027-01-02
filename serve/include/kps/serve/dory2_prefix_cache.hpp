// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Serve — Clean-room automatic prompt-prefix cache for Dory 2.0 multi-slot
// serving. Tracks per-slot committed token history, LRU idle-slot selection,
// zero-KV-copy GDP snapshot reuse, and bounded automatic shared-prefix snapshot
// capture with strict cross-tenant isolation. Header-only C++20.

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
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

// Exact identity of a scattered multimodal span inside a token sequence so Dory2SlotPrefixCache
// never aliases distinct images/audio chunks sharing placeholder token IDs (<|patch|> / pad_id).
struct Dory2MediaSpanDigest {
  int32_t start_tok = 0;
  int32_t num_tok = 0;
  uint8_t modality_slot_id = 0;  // 0=vision.primary, 1=vision.specialist, 2=hearing.primary, 3=hearing.swap
  std::array<uint8_t, 32> content_sha256{};
  std::array<uint8_t, 32> params_sha256{};
  std::string scope_id{};

  [[nodiscard]] int32_t end_tok() const noexcept { return start_tok + num_tok; }
  [[nodiscard]] bool operator==(const Dory2MediaSpanDigest& o) const noexcept {
    return start_tok == o.start_tok && num_tok == o.num_tok &&
           modality_slot_id == o.modality_slot_id &&
           content_sha256 == o.content_sha256 &&
           params_sha256 == o.params_sha256 &&
           scope_id == o.scope_id;
  }
};

struct PrefixCacheConfig {
  int32_t num_slots = 1;
  size_t min_prefix_tokens = 16;
  size_t max_snapshots = 8;
  size_t max_recent_prompts = 64;
  size_t max_recent_prompt_tokens = 8192;
  int32_t default_ttl_s = 0;  // 0 => no server-enforced idle TTL unless caller sets cache_ttl_s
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
  bool has_multimodal_scatter = false;
  int32_t loops = 0;  // ELR loop conditioning key (Trap #2: K=1..4 must never cross-alias)
  std::span<const Dory2MediaSpanDigest> media_spans{};
  std::string_view tenant_scope{};
  uint64_t scope_id = 0;
  uint64_t scope_ns = 0;
  size_t hint_snapshot_at = 0;
  size_t max_prefix_match_len = 0;  // 0 => unbounded (prompt_ids.size() - 1)
  int32_t cache_ttl_s = 0;          // 0 => inherit default_ttl_s; >0 => expire idle entry after <= N s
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

  // Media-span-aware LCP (Trap #1 fix):
  //   1. Token IDs in [0, L) must match identically.
  //   2. Every Dory2MediaSpanDigest overlapping [0, L) must match identically across a and b.
  //   3. L is clamped strictly outside any media span so a prefix boundary never splits
  //      a scattered image/audio span (preventing half-scattered GDP conv1d state).
  [[nodiscard]] static size_t longest_common_prefix_mm(
      std::span<const int32_t> a,
      std::span<const Dory2MediaSpanDigest> a_spans,
      std::span<const int32_t> b,
      std::span<const Dory2MediaSpanDigest> b_spans) noexcept {
    size_t limit = longest_common_prefix(a, b);
    if (a_spans.empty() && b_spans.empty()) return limit;

    // Compare sorted spans sequentially; any mismatch clamps limit to the earlier span start.
    size_t ia = 0u, ib = 0u;
    while (ia < a_spans.size() || ib < b_spans.size()) {
      const bool has_a = (ia < a_spans.size() && static_cast<size_t>(std::max<int32_t>(0, a_spans[ia].start_tok)) < limit);
      const bool has_b = (ib < b_spans.size() && static_cast<size_t>(std::max<int32_t>(0, b_spans[ib].start_tok)) < limit);
      if (!has_a && !has_b) break;
      if (has_a && has_b && a_spans[ia] == b_spans[ib]) {
        const size_t sp_start = static_cast<size_t>(std::max<int32_t>(0, a_spans[ia].start_tok));
        const size_t sp_end = static_cast<size_t>(std::max<int32_t>(0, a_spans[ia].end_tok()));
        if (sp_end > limit) {
          // Never land strictly inside a media span!
          limit = sp_start;
          break;
        }
        ++ia;
        ++ib;
      } else {
        size_t clamp_to = limit;
        if (has_a) clamp_to = std::min(clamp_to, static_cast<size_t>(std::max<int32_t>(0, a_spans[ia].start_tok)));
        if (has_b) clamp_to = std::min(clamp_to, static_cast<size_t>(std::max<int32_t>(0, b_spans[ib].start_tok)));
        limit = clamp_to;
        break;
      }
    }
    // Second pass: ensure limit never splits any earlier span in either list.
    for (const auto& sp : a_spans) {
      const size_t s = static_cast<size_t>(std::max<int32_t>(0, sp.start_tok));
      const size_t e = static_cast<size_t>(std::max<int32_t>(0, sp.end_tok()));
      if (s < limit && e > limit) limit = s;
    }
    for (const auto& sp : b_spans) {
      const size_t s = static_cast<size_t>(std::max<int32_t>(0, sp.start_tok));
      const size_t e = static_cast<size_t>(std::max<int32_t>(0, sp.end_tok()));
      if (s < limit && e > limit) limit = s;
    }
    return limit;
  }

  // Clamp a proposed prefix/snapshot position `pos` down so it never splits any span in `spans`.
  [[nodiscard]] static size_t clamp_outside_media_spans(
      size_t pos,
      std::span<const Dory2MediaSpanDigest> spans) noexcept {
    for (const auto& sp : spans) {
      const size_t s = static_cast<size_t>(std::max<int32_t>(0, sp.start_tok));
      const size_t e = static_cast<size_t>(std::max<int32_t>(0, sp.end_tok()));
      if (s < pos && e > pos) pos = s;
    }
    return pos;
  }

  [[nodiscard]] int32_t num_slots() const noexcept {
    return cfg_.num_slots;
  }

  [[nodiscard]] SlotAcquirePlan acquire_for_prompt(
      std::span<const int32_t> prompt_ids,
      bool allow_prefix_reuse,
      bool supports_snapshots,
      int32_t loops = 0,
      std::span<const Dory2MediaSpanDigest> media_spans = {},
      std::string_view tenant_scope = {},
      uint64_t scope_id = 0,
      uint64_t scope_ns = 0) {
    std::lock_guard<std::mutex> lk(mu_);
    PromptPlanInput single{
        prompt_ids, allow_prefix_reuse, !media_spans.empty(),
        loops, media_spans, tenant_scope, scope_id, scope_ns};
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

  // Acquires an idle, non-pinned LRU slot directly (for worker slots in shared-prefix
  // clone waves) without falsely recording a prefix cache miss.
  [[nodiscard]] int32_t acquire_idle_slot() {
    std::lock_guard<std::mutex> lk(mu_);
    const int32_t s = find_lru_idle_slot_locked();
    if (s < 0) return -1;
    auto& sl = slots_[static_cast<size_t>(s)];
    sl.busy = true;
    sl.last_used_tick = ++tick_;
    return s;
  }

  void note_clone_prefix_hit(size_t matched_len, bool replace_miss = false) {
    if (matched_len == 0u) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (replace_miss && prefix_misses_ > 0u) --prefix_misses_;
    ++prefix_hits_;
    prefix_tokens_saved_ += matched_len;
  }

  [[nodiscard]] bool has_snapshot_at(
      int32_t slot,
      size_t pos,
      int32_t loops,
      uint64_t scope_id,
      uint64_t scope_ns) const {
    std::lock_guard<std::mutex> lk(mu_);
    return has_snapshot_at_locked(slot, pos, loops, scope_id, scope_ns);
  }

  [[nodiscard]] std::string reserve_snapshot_for_slot(
      int32_t slot, bool target_will_reset = false) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!cfg_.enabled || !valid_slot_locked(slot) || snap_pool_.empty()) return {};
    const size_t idx = reserve_snapshot_entry_locked(slot, target_will_reset);
    return (idx < snap_pool_.size()) ? snap_pool_[idx].id : std::string{};
  }

  // Purges all idle slots, snapshots, and recent prompt history belonging to
  // `(scope_id, scope_ns)` (e.g., ephemeral unauthenticated scope on request exit)
  // and invokes `on_reset_slot(slot)` outside the cache mutex so GPU/Elastic KV
  // resources are immediately reclaimed.
  void evict_scope(
      uint64_t scope_id,
      uint64_t scope_ns,
      const std::function<void(int32_t)>& on_reset_slot) {
    std::vector<int32_t> slots_to_reset;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (size_t s = 0; s < slots_.size(); ++s) {
        auto& sl = slots_[s];
        if (!sl.busy && !sl.tokens.empty() &&
            sl.scope_id == scope_id && sl.scope_ns == scope_ns) {
          sl.tokens.clear();
          sl.media_spans.clear();
          sl.loops = 0;
          sl.tenant_scope.clear();
          sl.scope_id = 0;
          sl.scope_ns = 0;
          clear_slot_snapshots_locked(static_cast<int32_t>(s), /*clear_reserved=*/false);
          slots_to_reset.push_back(static_cast<int32_t>(s));
        }
      }
      for (auto& e : snap_pool_) {
        if (e.in_use && !e.reserved && e.scope_id == scope_id && e.scope_ns == scope_ns) {
          e.in_use = false;
          e.slot = -1;
          e.pos = 0;
          e.loops = 0;
          e.tenant_scope.clear();
          e.media_spans.clear();
          e.scope_id = 0;
          e.scope_ns = 0;
          e.last_used_tick = 0;
        }
      }
      std::erase_if(recent_prompts_, [scope_id, scope_ns](const RecentPromptEntry& rec) {
        return rec.scope_id == scope_id && rec.scope_ns == scope_ns;
      });
    }
    if (on_reset_slot) {
      for (int32_t s : slots_to_reset) on_reset_slot(s);
    }
  }

  [[nodiscard]] static int32_t resolve_ttl_s(int32_t req_ttl_s, int32_t server_ttl_s) noexcept {
    if (req_ttl_s > 0 && server_ttl_s > 0) return std::min(req_ttl_s, server_ttl_s);
    if (req_ttl_s > 0) return req_ttl_s;
    if (server_ttl_s > 0) return server_ttl_s;
    return 0;
  }

  [[nodiscard]] static bool is_expired_at(
      std::chrono::steady_clock::time_point last_used_at,
      int32_t ttl_s,
      std::chrono::steady_clock::time_point now) noexcept {
    if (ttl_s <= 0 || last_used_at == std::chrono::steady_clock::time_point{}) return false;
    return (now - last_used_at) >= std::chrono::seconds(ttl_s);
  }

  [[nodiscard]] bool has_active_ttl_entries() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (cfg_.default_ttl_s > 0) {
      for (const auto& sl : slots_) {
        if (!sl.tokens.empty()) return true;
      }
      for (const auto& e : snap_pool_) {
        if (e.in_use) return true;
      }
      if (!recent_prompts_.empty()) return true;
    }
    for (const auto& sl : slots_) {
      if (!sl.tokens.empty() && sl.ttl_s > 0) return true;
    }
    for (const auto& e : snap_pool_) {
      if (e.in_use && e.ttl_s > 0) return true;
    }
    for (const auto& rec : recent_prompts_) {
      if (rec.ttl_s > 0) return true;
    }
    return false;
  }

  // Purges expired recent_prompts_ immediately (zeroing token storage) and claims any
  // expired idle slots (marking busy=true) so the scheduler can call engine_.reset_slot()
  // to physically free Elastic KV pages, GDP state, and GPU/RAM snapshots even under zero traffic.
  [[nodiscard]] std::vector<int32_t> collect_expired_idle_slots(
      std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = recent_prompts_.begin(); it != recent_prompts_.end();) {
      const int32_t eff = resolve_ttl_s(it->ttl_s, cfg_.default_ttl_s);
      if (is_expired_at(it->last_used_at, eff, now)) {
        std::fill(it->tokens.begin(), it->tokens.end(), 0);
        it->tokens.clear();
        it->tokens.shrink_to_fit();
        it = recent_prompts_.erase(it);
      } else {
        ++it;
      }
    }

    std::vector<int32_t> expired_slots;
    for (size_t s = 0; s < slots_.size(); ++s) {
      auto& sl = slots_[s];
      if (sl.busy) continue;
      if (cfg_.is_slot_pinned && cfg_.is_slot_pinned(static_cast<int32_t>(s))) continue;
      bool slot_expired = false;
      if (!sl.tokens.empty()) {
        const int32_t eff = resolve_ttl_s(sl.ttl_s, cfg_.default_ttl_s);
        if (is_expired_at(sl.last_used_at, eff, now)) {
          slot_expired = true;
        }
      }
      if (!slot_expired) {
        for (const auto& e : snap_pool_) {
          if (e.in_use && !e.reserved && e.slot == static_cast<int32_t>(s)) {
            const int32_t eff = resolve_ttl_s(e.ttl_s, cfg_.default_ttl_s);
            if (is_expired_at(e.last_used_at, eff, now)) {
              slot_expired = true;
              break;
            }
          }
        }
      }
      if (slot_expired) {
        sl.busy = true;
        expired_slots.push_back(static_cast<int32_t>(s));
      }
    }
    return expired_slots;
  }

  void on_slot_reset(int32_t slot) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return;
    auto& st = slots_[static_cast<size_t>(slot)];
    std::fill(st.tokens.begin(), st.tokens.end(), 0);
    st.tokens.clear();
    st.media_spans.clear();
    st.loops = 0;
    st.tenant_scope.clear();
    st.scope_id = 0;
    st.scope_ns = 0;
    st.ttl_s = 0;
    st.last_used_at = {};
    clear_slot_snapshots_locked(slot, /*clear_reserved=*/false);
  }

  void on_slot_rewound(int32_t slot, size_t new_pos) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return;
    auto& st = slots_[static_cast<size_t>(slot)];
    if (new_pos < st.tokens.size()) {
      st.tokens.resize(new_pos);
    }
    std::erase_if(st.media_spans, [new_pos](const Dory2MediaSpanDigest& sp) {
      return static_cast<size_t>(std::max<int32_t>(0, sp.end_tok())) > new_pos;
    });
    for (auto& e : snap_pool_) {
      if (e.in_use && e.slot == slot && e.pos > new_pos) {
        e.in_use = false;
        e.slot = -1;
        e.pos = 0;
        e.loops = 0;
        e.tenant_scope.clear();
        e.media_spans.clear();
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
      int32_t loops = 0,
      std::span<const Dory2MediaSpanDigest> media_spans = {},
      std::string_view tenant_scope = {},
      uint64_t scope_id = 0,
      uint64_t scope_ns = 0,
      int32_t cache_ttl_s = 0) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return;
    const auto now = std::chrono::steady_clock::now();
    const int32_t eff_ttl = resolve_ttl_s(cache_ttl_s, cfg_.default_ttl_s);
    auto& st = slots_[static_cast<size_t>(slot)];
    st.tokens.assign(prefix_tokens.begin(), prefix_tokens.end());
    st.loops = loops;
    st.tenant_scope.assign(tenant_scope.begin(), tenant_scope.end());
    st.scope_id = scope_id;
    st.scope_ns = scope_ns;
    st.last_used_at = now;
    st.ttl_s = eff_ttl;
    st.media_spans.clear();
    for (const auto& sp : media_spans) {
      if (static_cast<size_t>(std::max<int32_t>(0, sp.end_tok())) <= pos) {
        st.media_spans.push_back(sp);
      }
    }
    for (auto& e : snap_pool_) {
      if (e.id == snapshot_id) {
        e.in_use = true;
        e.reserved = false;
        e.reserved_slot = -1;
        e.slot = slot;
        e.pos = pos;
        e.loops = loops;
        e.tenant_scope = st.tenant_scope;
        e.media_spans = st.media_spans;
        e.scope_id = scope_id;
        e.scope_ns = scope_ns;
        e.last_used_tick = ++tick_;
        e.last_used_at = now;
        e.ttl_s = eff_ttl;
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
      int32_t loops = 0,
      std::span<const Dory2MediaSpanDigest> media_spans = {},
      std::string_view tenant_scope = {},
      uint64_t scope_id = 0,
      uint64_t scope_ns = 0,
      int32_t cache_ttl_s = 0) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!valid_slot_locked(slot)) return;
    const auto now = std::chrono::steady_clock::now();
    const int32_t eff_ttl = resolve_ttl_s(cache_ttl_s, cfg_.default_ttl_s);
    auto& st = slots_[static_cast<size_t>(slot)];
    st.tokens.assign(full_tokens.begin(), full_tokens.end());
    st.loops = loops;
    st.tenant_scope.assign(tenant_scope.begin(), tenant_scope.end());
    st.media_spans.assign(media_spans.begin(), media_spans.end());
    st.scope_id = scope_id;
    st.scope_ns = scope_ns;
    st.last_used_at = now;
    st.ttl_s = eff_ttl;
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
    st.media_spans.clear();
    st.loops = 0;
    st.tenant_scope.clear();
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
    std::vector<Dory2MediaSpanDigest> media_spans;
    int32_t loops = 0;
    std::string tenant_scope;
    uint64_t scope_id = 0;
    uint64_t scope_ns = 0;
    bool busy = false;
    uint64_t last_used_tick = 0;
    std::chrono::steady_clock::time_point last_used_at{};
    int32_t ttl_s = 0;
  };

  struct SnapshotEntry {
    std::string id;
    bool in_use = false;
    bool reserved = false;
    int32_t reserved_slot = -1;
    int32_t slot = -1;
    size_t pos = 0;
    int32_t loops = 0;
    std::string tenant_scope;
    std::vector<Dory2MediaSpanDigest> media_spans;
    uint64_t scope_id = 0;
    uint64_t scope_ns = 0;
    uint64_t last_used_tick = 0;
    std::chrono::steady_clock::time_point last_used_at{};
    int32_t ttl_s = 0;
  };

  struct RecentPromptEntry {
    std::vector<int32_t> tokens;
    std::vector<Dory2MediaSpanDigest> media_spans;
    int32_t loops = 0;
    std::string tenant_scope;
    uint64_t scope_id = 0;
    uint64_t scope_ns = 0;
    std::chrono::steady_clock::time_point last_used_at{};
    int32_t ttl_s = 0;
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

  [[nodiscard]] bool has_snapshot_at_locked(
      int32_t slot,
      size_t pos,
      int32_t loops,
      uint64_t scope_id,
      uint64_t scope_ns) const noexcept {
    for (const auto& e : snap_pool_) {
      if (e.in_use && !e.reserved && e.slot == slot && e.pos == pos &&
          e.loops == loops && e.scope_id == scope_id && e.scope_ns == scope_ns) {
        return true;
      }
    }
    return false;
  }

  void clear_slot_snapshots_locked(int32_t slot, bool clear_reserved) noexcept {
    for (auto& e : snap_pool_) {
      if (e.in_use && e.slot == slot) {
        e.in_use = false;
        e.slot = -1;
        e.pos = 0;
        e.loops = 0;
        e.tenant_scope.clear();
        e.media_spans.clear();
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

  [[nodiscard]] static bool item_is_cacheable(const PromptPlanInput& item) noexcept {
    if (!item.allow_prefix_reuse) return false;
    // Fail closed if caller marks multimodal scatter without providing Dory2MediaSpanDigest keys.
    if (item.has_multimodal_scatter && item.media_spans.empty()) return false;
    return true;
  }

  [[nodiscard]] MatchCandidate find_best_match_locked(
      const PromptPlanInput& item, bool supports_snapshots) const {
    MatchCandidate best{};
    const auto prompt_ids = item.prompt_ids;
    if (!cfg_.enabled || cfg_.min_prefix_tokens == 0 || prompt_ids.size() < 2u) {
      return best;
    }
    size_t max_usable = prompt_ids.size() - 1u;  // Always leave >= 1 delta token.
    if (item.max_prefix_match_len > 0u) {
      max_usable = std::min(max_usable, item.max_prefix_match_len);
    }
    if (max_usable < cfg_.min_prefix_tokens) {
      return best;
    }

    const auto now = std::chrono::steady_clock::now();
    for (size_t s = 0; s < slots_.size(); ++s) {
      const auto& sl = slots_[s];
      if (sl.busy || sl.tokens.empty()) continue;
      if (cfg_.is_slot_pinned && cfg_.is_slot_pinned(static_cast<int32_t>(s))) continue;
      if (is_expired_at(sl.last_used_at, resolve_ttl_s(sl.ttl_s, cfg_.default_ttl_s), now)) {
        continue;
      }
      // Trap #2 + Carbon P0 scope fencing: ELR loop conditioning (K=1..4) and all tenant/scope keys MUST match.
      if (sl.loops != item.loops || sl.tenant_scope != item.tenant_scope ||
          sl.scope_id != item.scope_id || sl.scope_ns != item.scope_ns) {
        continue;
      }

      const size_t common = longest_common_prefix_mm(
          sl.tokens, sl.media_spans, prompt_ids, item.media_spans);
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
          if (is_expired_at(e.last_used_at, resolve_ttl_s(e.ttl_s, cfg_.default_ttl_s), now)) {
            continue;
          }
          if (e.loops != item.loops || e.tenant_scope != item.tenant_scope ||
              e.scope_id != item.scope_id || e.scope_ns != item.scope_ns) {
            continue;
          }
          if (e.pos < cfg_.min_prefix_tokens || e.pos > common ||
              e.pos > max_usable || e.pos > sl.tokens.size()) {
            continue;
          }
          // Never land strictly inside a media span on rewind.
          if (clamp_outside_media_spans(e.pos, item.media_spans) != e.pos) continue;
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
      const PromptPlanInput& self,
      std::span<const PromptPlanInput> batch_items,
      size_t self_idx) const noexcept {
    const auto prompt_ids = self.prompt_ids;
    if (prompt_ids.size() <= cfg_.min_prefix_tokens || prompt_ids.size() < 2u) return 0;
    size_t max_usable = prompt_ids.size() - 1u;
    if (self.max_prefix_match_len > 0u) {
      max_usable = std::min(max_usable, self.max_prefix_match_len);
    }
    if (max_usable < cfg_.min_prefix_tokens) return 0;
    size_t best_l = 0;

    const auto now = std::chrono::steady_clock::now();
    for (const auto& prev : recent_prompts_) {
      if (is_expired_at(prev.last_used_at, resolve_ttl_s(prev.ttl_s, cfg_.default_ttl_s), now)) {
        continue;
      }
      if (prev.loops != self.loops || prev.tenant_scope != self.tenant_scope ||
          prev.scope_id != self.scope_id || prev.scope_ns != self.scope_ns) {
        continue;
      }
      const size_t c = longest_common_prefix_mm(prompt_ids, self.media_spans, prev.tokens, prev.media_spans);
      const size_t usable = clamp_outside_media_spans(std::min(c, max_usable), self.media_spans);
      if (usable >= cfg_.min_prefix_tokens && usable > best_l) {
        best_l = usable;
      }
    }
    for (size_t j = 0; j < batch_items.size(); ++j) {
      if (j == self_idx || !item_is_cacheable(batch_items[j])) continue;
      if (batch_items[j].loops != self.loops ||
          batch_items[j].tenant_scope != self.tenant_scope ||
          batch_items[j].scope_id != self.scope_id ||
          batch_items[j].scope_ns != self.scope_ns) {
        continue;
      }
      const size_t c = longest_common_prefix_mm(
          prompt_ids, self.media_spans, batch_items[j].prompt_ids, batch_items[j].media_spans);
      const size_t usable = clamp_outside_media_spans(std::min(c, max_usable), self.media_spans);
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
          snap_pool_[j].loops = 0;
          snap_pool_[j].tenant_scope.clear();
          snap_pool_[j].media_spans.clear();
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
      snap_pool_[victim].loops = 0;
      snap_pool_[victim].tenant_scope.clear();
      snap_pool_[victim].media_spans.clear();
      snap_pool_[victim].scope_id = 0;
      snap_pool_[victim].scope_ns = 0;
      snap_pool_[victim].reserved = true;
      snap_pool_[victim].reserved_slot = target_slot;
    }
    return victim;
  }

  void record_recent_prompt_locked(const PromptPlanInput& item) {
    if (!cfg_.enabled || cfg_.max_recent_prompts == 0 ||
        item.prompt_ids.size() < cfg_.min_prefix_tokens) {
      return;
    }
    const size_t cap = std::min(item.prompt_ids.size(), cfg_.max_recent_prompt_tokens);
    RecentPromptEntry rec{};
    rec.tokens.assign(item.prompt_ids.begin(), item.prompt_ids.begin() + static_cast<std::ptrdiff_t>(cap));
    rec.loops = item.loops;
    rec.tenant_scope.assign(item.tenant_scope.begin(), item.tenant_scope.end());
    rec.scope_id = item.scope_id;
    rec.scope_ns = item.scope_ns;
    rec.last_used_at = std::chrono::steady_clock::now();
    rec.ttl_s = resolve_ttl_s(item.cache_ttl_s, cfg_.default_ttl_s);
    for (const auto& sp : item.media_spans) {
      if (static_cast<size_t>(std::max<int32_t>(0, sp.end_tok())) <= cap) {
        rec.media_spans.push_back(sp);
      }
    }
    // Avoid duplicating the exact most-recent entry within the same scope/loops/media.
    if (!recent_prompts_.empty() &&
        recent_prompts_.back().loops == rec.loops &&
        recent_prompts_.back().tenant_scope == rec.tenant_scope &&
        recent_prompts_.back().scope_id == rec.scope_id &&
        recent_prompts_.back().scope_ns == rec.scope_ns &&
        recent_prompts_.back().tokens == rec.tokens &&
        recent_prompts_.back().media_spans == rec.media_spans) {
      return;
    }
    if (recent_prompts_.size() >= cfg_.max_recent_prompts) {
      recent_prompts_.pop_front();
    }
    recent_prompts_.push_back(std::move(rec));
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
          if (assigned[i] || !item_is_cacheable(items[i])) continue;
          const auto cand = find_best_match_locked(items[i], supports_snapshots);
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
          snap_pool_[best_cand.snap_idx].last_used_at = std::chrono::steady_clock::now();
          snap_pool_[best_cand.snap_idx].ttl_s =
              resolve_ttl_s(items[best_item].cache_ttl_s, cfg_.default_ttl_s);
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
        if (!p.acquired || !item_is_cacheable(items[i])) continue;
        size_t shared_l = find_shared_prefix_boundary_locked(items[i], items, i);
        // Never let a short cross-template system-prompt LCP (e.g. 44 tokens) block a
        // longer explicit before_state template hint (e.g. ~2,500 few-shot tokens)!
        if (items[i].hint_snapshot_at >= cfg_.min_prefix_tokens &&
            items[i].prompt_ids.size() >= 2u) {
          size_t max_tail_safe =
              (items[i].prompt_ids.size() >= 48u) ? (items[i].prompt_ids.size() - 16u)
                                                  : (items[i].prompt_ids.size() - 1u);
          if (items[i].max_prefix_match_len > 0u) {
            max_tail_safe = std::min(max_tail_safe, items[i].max_prefix_match_len);
          }
          const size_t hinted = clamp_outside_media_spans(
              std::min(items[i].hint_snapshot_at, max_tail_safe), items[i].media_spans);
          if (hinted >= cfg_.min_prefix_tokens && hinted > p.matched_prefix_len &&
              hinted > shared_l) {
            shared_l = hinted;
          }
        }
        if (shared_l < cfg_.min_prefix_tokens || shared_l <= p.matched_prefix_len) continue;
        if (!p.needs_reset &&
            has_snapshot_at_locked(p.slot, shared_l, items[i].loops,
                                   items[i].scope_id, items[i].scope_ns)) {
          continue;
        }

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
      if (plans[i].acquired && item_is_cacheable(items[i])) {
        record_recent_prompt_locked(items[i]);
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
