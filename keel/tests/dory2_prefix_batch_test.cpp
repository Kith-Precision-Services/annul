// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Host-only unit tests for Dory 2.0 automatic prompt-prefix cache,
// micro-batching C=32 score scheduler, and concurrent HTTP worker pool.

#include "kps/serve/dory2_batch_scheduler.hpp"
#include "kps/serve/dory2_prefix_cache.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using kps::serve::dory2::BatchSchedulerConfig;
using kps::serve::dory2::Dory2HttpThreadPool;
using kps::serve::dory2::Dory2ScoreBatcher;
using kps::serve::dory2::Dory2SlotPrefixCache;
using kps::serve::dory2::PrefixCacheConfig;
using kps::serve::dory2::PromptPlanInput;

struct MockTelemetry {
  bool valid = false;
  int32_t loops = 4;
  double loop_delta_norm = 0.0;
  double cos_s3_s4 = 1.0;
  std::vector<int32_t> option_token_ids;
  std::vector<float> z4_options;
  bool has_z3_full = false;
  std::vector<float> z3_full_options;
  std::vector<float> h_final;
};

struct MockBatchPromptItem {
  int32_t slot = 0;
  std::span<const int32_t> tokens{};
  std::span<const int32_t> option_token_ids{};
  bool compute_z3_full = false;
  bool return_hidden = false;
};

uint64_t hash_tokens(std::span<const int32_t> toks) noexcept {
  uint64_t h = 14695981039346656037ull;
  for (int32_t t : toks) {
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(t));
    h *= 1099511628211ull;
  }
  return h;
}

float expected_option_logit(std::span<const int32_t> full_tokens, int32_t opt, int32_t loops) noexcept {
  const uint64_t h = hash_tokens(full_tokens) ^
                     (static_cast<uint64_t>(static_cast<uint32_t>(opt)) * 0x9E3779B97F4A7C15ull) ^
                     static_cast<uint64_t>(loops);
  return static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) * 0.001f;
}

class MockDory2Engine {
 public:
  explicit MockDory2Engine(int32_t num_slots) : slot_tokens_(static_cast<size_t>(num_slots)) {}

  [[nodiscard]] int32_t slot_pos(int32_t slot) const noexcept {
    if (slot < 0 || static_cast<size_t>(slot) >= slot_tokens_.size()) return 0;
    return static_cast<int32_t>(slot_tokens_[static_cast<size_t>(slot)].size());
  }

  [[nodiscard]] bool reset_slot(int32_t slot, std::string& err) {
    if (slot < 0 || static_cast<size_t>(slot) >= slot_tokens_.size()) {
      err = "invalid slot";
      return false;
    }
    slot_tokens_[static_cast<size_t>(slot)].clear();
    std::erase_if(snapshots_, [slot](const auto& kv) { return kv.second.slot == slot; });
    ++reset_calls_;
    return true;
  }

  [[nodiscard]] bool snapshot_slot(
      int32_t slot, const std::string& snapshot_id, int32_t& out_pos, std::string& err) {
    if (slot < 0 || static_cast<size_t>(slot) >= slot_tokens_.size() || snapshot_id.empty()) {
      err = "invalid snapshot request";
      return false;
    }
    Snapshot s{};
    s.slot = slot;
    s.pos = static_cast<int32_t>(slot_tokens_[static_cast<size_t>(slot)].size());
    s.tokens = slot_tokens_[static_cast<size_t>(slot)];
    out_pos = s.pos;
    snapshots_[snapshot_id] = std::move(s);
    ++snapshot_calls_;
    return true;
  }

  [[nodiscard]] bool rewind_slot(
      int32_t slot, const std::string& snapshot_id, int32_t& out_pos, std::string& err) {
    const auto it = snapshots_.find(snapshot_id);
    if (it == snapshots_.end()) {
      err = "unknown snapshot_id: " + snapshot_id;
      return false;
    }
    const auto& snap = it->second;
    if (snap.slot != slot) {
      err = "snapshot slot mismatch";
      return false;
    }
    auto& cur = slot_tokens_[static_cast<size_t>(slot)];
    if (static_cast<int32_t>(cur.size()) < snap.pos) {
      err = "slot behind snapshot";
      return false;
    }
    for (size_t i = 0; i < snap.tokens.size(); ++i) {
      assert(cur[i] == snap.tokens[i]);
    }
    cur.resize(static_cast<size_t>(snap.pos));
    out_pos = snap.pos;
    ++rewind_calls_;
    return true;
  }

  [[nodiscard]] bool clone_slot_prefix(int32_t src_slot, int32_t dst_slot, std::string& err) {
    if (src_slot < 0 || static_cast<size_t>(src_slot) >= slot_tokens_.size() ||
        dst_slot < 0 || static_cast<size_t>(dst_slot) >= slot_tokens_.size() ||
        src_slot == dst_slot) {
      err = "invalid clone_slot_prefix slot";
      return false;
    }
    std::erase_if(snapshots_, [dst_slot](const auto& kv) { return kv.second.slot == dst_slot; });
    slot_tokens_[static_cast<size_t>(dst_slot)] = slot_tokens_[static_cast<size_t>(src_slot)];
    ++clone_calls_;
    return true;
  }

  [[nodiscard]] bool score_batch_prompts(
      std::span<const MockBatchPromptItem> items,
      int32_t loops,
      std::vector<MockTelemetry>& out_telemetry,
      std::string& err) {
    if (items.empty()) {
      err = "empty batch";
      return false;
    }
    if (simulate_delay_us_ > 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(simulate_delay_us_));
    }
    ++batch_calls_;
    max_batch_seen_ = std::max(max_batch_seen_, items.size());
    batch_loops_history_.push_back({items.size(), loops});

    out_telemetry.clear();
    out_telemetry.reserve(items.size());
    for (const auto& item : items) {
      if (item.slot < 0 || static_cast<size_t>(item.slot) >= slot_tokens_.size()) {
        err = "invalid slot in batch";
        return false;
      }
      assert(!item.tokens.empty());
      auto& hist = slot_tokens_[static_cast<size_t>(item.slot)];
      hist.insert(hist.end(), item.tokens.begin(), item.tokens.end());
      total_prefill_tokens_ += item.tokens.size();

      MockTelemetry tel{};
      tel.valid = true;
      tel.loops = loops;
      tel.loop_delta_norm = 0.05 * static_cast<double>(loops);
      tel.cos_s3_s4 = 0.99;
      tel.option_token_ids.assign(item.option_token_ids.begin(), item.option_token_ids.end());
      tel.z4_options.reserve(item.option_token_ids.size());
      for (int32_t opt : item.option_token_ids) {
        tel.z4_options.push_back(expected_option_logit(hist, opt, loops));
      }
      if (item.compute_z3_full) {
        tel.has_z3_full = true;
        tel.z3_full_options.reserve(item.option_token_ids.size());
        for (int32_t opt : item.option_token_ids) {
          tel.z3_full_options.push_back(expected_option_logit(hist, opt, std::max(1, loops - 1)));
        }
      }
      if (item.return_hidden) {
        tel.h_final.resize(4u);
        const uint64_t h = hash_tokens(hist);
        for (size_t d = 0; d < 4u; ++d) {
          tel.h_final[d] = static_cast<float>((h >> (d * 8u)) & 0xFFu) * 0.01f;
        }
      }
      out_telemetry.push_back(std::move(tel));
    }
    return true;
  }

  void set_delay_us(int64_t us) noexcept { simulate_delay_us_ = us; }
  size_t batch_calls() const noexcept { return batch_calls_; }
  size_t max_batch_seen() const noexcept { return max_batch_seen_; }
  size_t rewind_calls() const noexcept { return rewind_calls_; }
  size_t snapshot_calls() const noexcept { return snapshot_calls_; }
  size_t reset_calls() const noexcept { return reset_calls_; }
  size_t clone_calls() const noexcept { return clone_calls_; }
  size_t total_prefill_tokens() const noexcept { return total_prefill_tokens_; }

 private:
  struct Snapshot {
    int32_t slot = -1;
    int32_t pos = 0;
    std::vector<int32_t> tokens;
  };

  std::vector<std::vector<int32_t>> slot_tokens_;
  std::unordered_map<std::string, Snapshot> snapshots_;
  int64_t simulate_delay_us_ = 0;
  size_t batch_calls_ = 0;
  size_t max_batch_seen_ = 0;
  size_t rewind_calls_ = 0;
  size_t snapshot_calls_ = 0;
  size_t reset_calls_ = 0;
  size_t clone_calls_ = 0;
  size_t total_prefill_tokens_ = 0;
  std::vector<std::pair<size_t, int32_t>> batch_loops_history_;
};

// Engine variant without snapshot_slot/rewind_slot to verify compile-time fallback.
class MockDory2EngineNoSnapshots {
 public:
  explicit MockDory2EngineNoSnapshots(int32_t num_slots)
      : slot_tokens_(static_cast<size_t>(num_slots)) {}

  [[nodiscard]] int32_t slot_pos(int32_t slot) const noexcept {
    return (slot >= 0 && static_cast<size_t>(slot) < slot_tokens_.size())
               ? static_cast<int32_t>(slot_tokens_[static_cast<size_t>(slot)].size())
               : 0;
  }

  [[nodiscard]] bool reset_slot(int32_t slot, std::string& err) {
    if (slot < 0 || static_cast<size_t>(slot) >= slot_tokens_.size()) {
      err = "invalid slot";
      return false;
    }
    slot_tokens_[static_cast<size_t>(slot)].clear();
    return true;
  }

  [[nodiscard]] bool score_batch_prompts(
      std::span<const MockBatchPromptItem> items,
      int32_t loops,
      std::vector<MockTelemetry>& out_telemetry,
      std::string& err) {
    if (items.empty()) {
      err = "empty";
      return false;
    }
    out_telemetry.clear();
    for (const auto& item : items) {
      auto& hist = slot_tokens_[static_cast<size_t>(item.slot)];
      hist.insert(hist.end(), item.tokens.begin(), item.tokens.end());
      MockTelemetry tel{};
      tel.valid = true;
      tel.loops = loops;
      tel.option_token_ids.assign(item.option_token_ids.begin(), item.option_token_ids.end());
      for (int32_t opt : item.option_token_ids) {
        tel.z4_options.push_back(expected_option_logit(hist, opt, loops));
      }
      out_telemetry.push_back(std::move(tel));
    }
    return true;
  }

 private:
  std::vector<std::vector<int32_t>> slot_tokens_;
};

static_assert(kps::serve::dory2::HasDory2Snapshots<MockDory2Engine>);
static_assert(!kps::serve::dory2::HasDory2Snapshots<MockDory2EngineNoSnapshots>);
static_assert(kps::serve::dory2::HasDory2SlotClone<MockDory2Engine>);
static_assert(!kps::serve::dory2::HasDory2SlotClone<MockDory2EngineNoSnapshots>);

std::vector<int32_t> make_seq(int32_t base, size_t len) {
  std::vector<int32_t> v(len);
  for (size_t i = 0; i < len; ++i) v[i] = base + static_cast<int32_t>(i);
  return v;
}

std::vector<int32_t> concat(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  std::vector<int32_t> out;
  out.reserve(a.size() + b.size());
  out.insert(out.end(), a.begin(), a.end());
  out.insert(out.end(), b.begin(), b.end());
  return out;
}

void test_lcp_and_direct_continuation() {
  PrefixCacheConfig cfg{};
  cfg.num_slots = 2;
  cfg.min_prefix_tokens = 16;
  cfg.max_snapshots = 4;
  Dory2SlotPrefixCache cache(cfg);

  const auto p16 = make_seq(100, 16);
  const auto p15 = make_seq(100, 15);
  const auto tail1 = make_seq(500, 8);
  const auto tail2 = make_seq(700, 8);

  // Miss on cold cache -> slot 0.
  auto plan0 = cache.acquire_for_prompt(p16, /*allow_prefix_reuse=*/true, /*supports_snapshots=*/true);
  assert(plan0.acquired);
  assert(plan0.slot == 0);
  assert(!plan0.prefix_hit);
  assert(plan0.needs_reset);
  assert(plan0.delta_offset == 0u);
  cache.on_slot_reset(0);
  cache.on_slot_committed(0, p16);
  cache.release_slot(0);

  // Exact same prompt (length 16) with no snapshot < 16 MUST NOT emit 0-length delta!
  auto plan_exact = cache.acquire_for_prompt(p16, true, true);
  assert(plan_exact.acquired);
  assert(!plan_exact.prefix_hit);
  assert(plan_exact.needs_reset);
  assert(plan_exact.delta_offset == 0u);
  cache.on_slot_reset(plan_exact.slot);
  cache.on_slot_committed(plan_exact.slot, p16);
  cache.release_slot(plan_exact.slot);

  // Direct continuation: p16 + tail1 hits slot 0 with 0 rewind and delta_offset == 16!
  const auto p16_tail1 = concat(p16, tail1);
  auto plan_hit = cache.acquire_for_prompt(p16_tail1, true, true);
  assert(plan_hit.acquired);
  assert(plan_hit.prefix_hit);
  assert(!plan_hit.needs_reset);
  assert(!plan_hit.needs_rewind);
  assert(plan_hit.matched_prefix_len == 16u);
  assert(plan_hit.delta_offset == 16u);
  cache.on_slot_committed(plan_hit.slot, p16_tail1);
  cache.release_slot(plan_hit.slot);

  // Overlap below min_prefix_tokens (15 < 16) MUST miss.
  const auto short_ov = concat(p15, tail2);
  auto plan_short = cache.acquire_for_prompt(short_ov, true, true);
  assert(plan_short.acquired);
  assert(!plan_short.prefix_hit);
  assert(plan_short.needs_reset);
  cache.release_slot(plan_short.slot);

  // allow_prefix_reuse = false MUST force reset even when prefix matches.
  const auto p16_t1_t2 = concat(p16_tail1, tail2);
  auto plan_no_reuse = cache.acquire_for_prompt(p16_t1_t2, /*allow_prefix_reuse=*/false, true);
  assert(plan_no_reuse.acquired);
  assert(!plan_no_reuse.prefix_hit);
  assert(plan_no_reuse.needs_reset);
  cache.release_slot(plan_no_reuse.slot);

  const auto st = cache.stats();
  assert(st.prefix_hits == 1u);
  assert(st.prefix_tokens_saved == 16u);
  assert(st.prefix_misses == 4u);
  std::printf("[PASS] test_lcp_and_direct_continuation\n");
}

void test_lru_busy_protection_and_two_pass_batch() {
  PrefixCacheConfig cfg{};
  cfg.num_slots = 3;
  cfg.min_prefix_tokens = 16;
  cfg.max_snapshots = 4;
  Dory2SlotPrefixCache cache(cfg);

  const auto a = make_seq(1000, 20);
  const auto b = make_seq(2000, 20);
  const auto c = make_seq(3000, 20);
  const auto d = make_seq(4000, 20);

  // Populate slots 0, 1, 2 in order (ticks 1, 2, 3).
  auto p0 = cache.acquire_for_prompt(a, true, true);
  assert(p0.slot == 0);
  cache.on_slot_committed(0, a);
  auto p1 = cache.acquire_for_prompt(b, true, true);
  assert(p1.slot == 1);
  cache.on_slot_committed(1, b);
  cache.release_slot(1);
  auto p2 = cache.acquire_for_prompt(c, true, true);
  assert(p2.slot == 2);
  cache.on_slot_committed(2, c);
  cache.release_slot(2);

  // Slot 0 is STILL BUSY (oldest tick=1), slots 1 (tick=2) and 2 (tick=3) are idle.
  // Next miss MUST evict idle LRU slot 1, NEVER busy slot 0!
  auto p3 = cache.acquire_for_prompt(d, true, true);
  assert(p3.acquired);
  assert(p3.slot == 1);
  assert(cache.is_slot_busy(0));
  assert(cache.is_slot_busy(1));
  assert(!cache.is_slot_busy(2));

  // Acquire slot 2 -> now all 3 slots are busy -> next acquire must fail cleanly.
  auto p4 = cache.acquire_for_prompt(make_seq(5000, 20), true, true);
  assert(p4.acquired);
  assert(p4.slot == 2);
  auto p_full = cache.acquire_for_prompt(make_seq(6000, 20), true, true);
  assert(!p_full.acquired);
  assert(p_full.slot == -1);

  cache.release_slot(0);
  cache.release_slot(1);
  cache.release_slot(2);

  // Two-pass batch planning:
  // Slot 0 has `a` (oldest tick=1), slot 1 has `d`, slot 2 has 5000-seq.
  // Batch has [Unrelated_Miss, Continuation_Of_A].
  // Pass 1 must assign Continuation_Of_A to slot 0 (HIT!) before Pass 2 assigns
  // Unrelated_Miss to an idle LRU slot (slot 1)!
  const auto miss_prompt = make_seq(9000, 24);
  const auto hit_prompt = concat(a, make_seq(88, 6));
  std::vector<PromptPlanInput> batch_in = {
      {miss_prompt, true},
      {hit_prompt, true},
  };
  auto plans = cache.plan_batch(batch_in, true);
  assert(plans.size() == 2u);
  assert(plans[1].acquired && plans[1].prefix_hit && plans[1].slot == 0);
  assert(plans[1].matched_prefix_len == 20u);
  assert(plans[0].acquired && !plans[0].prefix_hit && plans[0].slot != 0);
  cache.release_slot(plans[0].slot);
  cache.release_slot(plans[1].slot);

  std::printf("[PASS] test_lru_busy_protection_and_two_pass_batch\n");
}

void test_auto_snapshot_lru_and_reset_invalidation() {
  PrefixCacheConfig cfg{};
  cfg.num_slots = 3;
  cfg.min_prefix_tokens = 16;
  cfg.max_snapshots = 2;  // Bounded pool of 2 snapshots
  Dory2SlotPrefixCache cache(cfg);

  const auto shared_a = make_seq(100, 32);
  const auto shared_b = make_seq(500, 32);
  const auto shared_c = make_seq(900, 32);

  // First request with shared_a -> recorded in recent_prompts_, no snapshot yet.
  const auto qa1 = concat(shared_a, make_seq(10, 8));
  auto pa1 = cache.acquire_for_prompt(qa1, true, true);
  assert(pa1.acquired && !pa1.should_save_snapshot);
  cache.on_slot_reset(pa1.slot);
  cache.on_slot_committed(pa1.slot, qa1);
  cache.release_slot(pa1.slot);

  // Second request with shared_a + different suffix -> triggers auto-snapshot at pos 32!
  const auto qa2 = concat(shared_a, make_seq(20, 8));
  auto pa2 = cache.acquire_for_prompt(qa2, true, true);
  assert(pa2.acquired);
  assert(pa2.should_save_snapshot);
  assert(pa2.save_snapshot_at == 32u);
  assert(!pa2.save_snapshot_id.empty());
  cache.on_slot_reset(pa2.slot);
  cache.on_snapshot_saved(pa2.slot, pa2.save_snapshot_id, 32u, shared_a);
  cache.on_slot_committed(pa2.slot, qa2);
  cache.release_slot(pa2.slot);
  assert(cache.active_snapshot_count() == 1u);

  // Third request with shared_a + new suffix -> HITS saved snapshot via rewind!
  const auto qa3 = concat(shared_a, make_seq(30, 8));
  auto pa3 = cache.acquire_for_prompt(qa3, true, true);
  assert(pa3.acquired);
  assert(pa3.prefix_hit);
  assert(pa3.needs_rewind);
  assert(pa3.slot == pa2.slot);
  assert(pa3.matched_prefix_len == 32u);
  assert(pa3.rewind_snapshot_id == pa2.save_snapshot_id);
  cache.on_slot_rewound(pa3.slot, 32u);
  cache.on_slot_committed(pa3.slot, qa3);
  cache.release_slot(pa3.slot);

  // Explicit reset_slot MUST invalidate all snapshots owned by that slot (zero stale leak!).
  cache.on_slot_reset(pa2.slot);
  assert(cache.active_snapshot_count() == 0u);
  const auto qa4 = concat(shared_a, make_seq(40, 8));
  auto pa4 = cache.acquire_for_prompt(qa4, true, true);
  assert(pa4.acquired);
  assert(!pa4.prefix_hit);
  assert(pa4.needs_reset);
  assert(!pa4.needs_rewind);
  cache.release_slot(pa4.slot);

  // Verify bounded max_snapshots=2 LRU eviction across 3 distinct shared prefixes.
  auto prime_prefix = [&](const std::vector<int32_t>& pfx, int32_t tag) {
    const auto p1 = concat(pfx, make_seq(tag, 8));
    const auto p2 = concat(pfx, make_seq(tag + 100, 8));
    auto r1 = cache.acquire_for_prompt(p1, true, true);
    cache.on_slot_reset(r1.slot);
    if (r1.should_save_snapshot) {
      cache.on_snapshot_saved(r1.slot, r1.save_snapshot_id, r1.save_snapshot_at,
                              std::span<const int32_t>(p1).subspan(0, r1.save_snapshot_at));
    }
    cache.on_slot_committed(r1.slot, p1);
    cache.release_slot(r1.slot);

    auto r2 = cache.acquire_for_prompt(p2, true, true);
    cache.on_slot_reset(r2.slot);
    if (r2.should_save_snapshot) {
      cache.on_snapshot_saved(r2.slot, r2.save_snapshot_id, r2.save_snapshot_at,
                              std::span<const int32_t>(p2).subspan(0, r2.save_snapshot_at));
    }
    cache.on_slot_committed(r2.slot, p2);
    cache.release_slot(r2.slot);
  };
  prime_prefix(shared_a, 1);
  prime_prefix(shared_b, 2);
  prime_prefix(shared_c, 3);
  assert(cache.active_snapshot_count() <= 2u);

  std::printf("[PASS] test_auto_snapshot_lru_and_reset_invalidation\n");
}

void test_score_batcher_32_threads_and_loops_grouping() {
  constexpr int32_t kSlots = 32;
  MockDory2Engine engine(kSlots);
  engine.set_delay_us(500);  // Small GPU delay so concurrent threads coalesce cleanly.

  BatchSchedulerConfig cfg{};
  cfg.num_slots = kSlots;
  cfg.default_loops = 4;
  cfg.batch_wait_us = 3000;
  cfg.prefix_cache.num_slots = kSlots;
  cfg.prefix_cache.min_prefix_tokens = 16;
  cfg.prefix_cache.max_snapshots = 16;
  cfg.prefix_cache.enabled = true;

  Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem> batcher(engine, cfg);

  const auto shared_pfx = make_seq(10000, 48);
  const std::vector<int32_t> opt_ids = {11, 22, 33, 44};

  auto run_wave = [&](int32_t wave_id) {
    constexpr int32_t kThreads = 32;
    std::atomic<int32_t> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> threads;
    std::vector<Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem>::ScoreResponse>
        responses(kThreads);
    std::vector<std::vector<int32_t>> expected_prompts(kThreads);
    std::vector<int32_t> expected_loops(kThreads);
    std::vector<bool> expected_hidden(kThreads);

    for (int32_t t = 0; t < kThreads; ++t) {
      expected_prompts[static_cast<size_t>(t)] =
          concat(shared_pfx, make_seq(50000 + wave_id * 1000 + t * 20, 16));
      expected_loops[static_cast<size_t>(t)] = (t % 2 == 0) ? 4 : 2;
      expected_hidden[static_cast<size_t>(t)] = (t % 3 == 0);
    }

    threads.reserve(kThreads);
    for (int32_t t = 0; t < kThreads; ++t) {
      threads.emplace_back([&, t]() {
        ready.fetch_add(1, std::memory_order_acq_rel);
        while (!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem>::ScoreRequest req{};
        req.prompt_ids = expected_prompts[static_cast<size_t>(t)];
        req.option_token_ids = opt_ids;
        req.loops = expected_loops[static_cast<size_t>(t)];
        req.compute_z3_full = (t % 4 == 0);
        req.return_hidden = expected_hidden[static_cast<size_t>(t)];
        req.allow_prefix_reuse = true;
        responses[static_cast<size_t>(t)] = batcher.submit_score(std::move(req));
      });
    }

    while (ready.load(std::memory_order_acquire) < kThreads) {
      std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    for (auto& th : threads) th.join();

    // Verify exact per-caller routing, telemetry, z3_full, and return_hidden.
    for (int32_t t = 0; t < kThreads; ++t) {
      const auto& r = responses[static_cast<size_t>(t)];
      assert(r.ok);
      assert(r.loops == expected_loops[static_cast<size_t>(t)]);
      assert(r.pos == 64);
      assert(r.telemetry.valid);
      assert(r.telemetry.loops == expected_loops[static_cast<size_t>(t)]);
      assert(r.telemetry.z4_options.size() == opt_ids.size());
      for (size_t k = 0; k < opt_ids.size(); ++k) {
        const float exp = expected_option_logit(
            expected_prompts[static_cast<size_t>(t)], opt_ids[k], expected_loops[static_cast<size_t>(t)]);
        assert(std::fabs(r.telemetry.z4_options[k] - exp) < 1e-6f);
      }
      if (t % 4 == 0) {
        assert(r.telemetry.has_z3_full);
        assert(r.telemetry.z3_full_options.size() == opt_ids.size());
      } else {
        assert(!r.telemetry.has_z3_full);
      }
      if (expected_hidden[static_cast<size_t>(t)]) {
        assert(r.telemetry.h_final.size() == 4u);
      } else {
        assert(r.telemetry.h_final.empty());
      }
    }
  };

  // Wave 1: 32 concurrent callers (16 loops=4, 16 loops=2), captures up to 16 shared-prefix snapshots.
  run_wave(1);
  const auto st1 = batcher.stats();
  assert(st1.batches_dispatched >= 2u);
  assert(st1.batches_dispatched < 32u);
  assert(st1.avg_batch_size > 1.5);
  assert(engine.max_batch_seen() >= 4u);
  assert(st1.cached_snapshots > 0u);
  assert(st1.cached_snapshots <= 16u);

  // Wave 2: 32 more concurrent callers with SAME 48-token prefix + new suffixes -> prefix hits!
  const size_t rewinds_before = engine.rewind_calls();
  run_wave(2);
  const auto st2 = batcher.stats();
  assert(st2.prefix_hits > 0u);
  assert(st2.prefix_tokens_saved >= st2.prefix_hits * 48u);
  assert(engine.rewind_calls() > rewinds_before);

  // Exclusive operation resets slot 0 and invalidates cache cleanly.
  bool excl_ran = batcher.run_exclusive([&](MockDory2Engine& eng, Dory2SlotPrefixCache& cache) {
    std::string err;
    assert(eng.reset_slot(0, err));
    cache.on_slot_reset(0);
    assert(cache.slot_tokens(0).empty());
  });
  assert(excl_ran);

  batcher.stop();
  std::printf("[PASS] test_score_batcher_32_threads_and_loops_grouping "
              "(batches=%llu avg_batch=%.2f hits=%llu saved_tok=%llu max_batch=%zu)\n",
              static_cast<unsigned long long>(st2.batches_dispatched),
              st2.avg_batch_size,
              static_cast<unsigned long long>(st2.prefix_hits),
              static_cast<unsigned long long>(st2.prefix_tokens_saved),
              engine.max_batch_seen());
}

void test_score_batcher_no_snapshots_backend() {
  MockDory2EngineNoSnapshots engine(4);
  BatchSchedulerConfig cfg{};
  cfg.num_slots = 4;
  cfg.default_loops = 4;
  cfg.batch_wait_us = 0;
  cfg.prefix_cache.num_slots = 4;
  cfg.prefix_cache.min_prefix_tokens = 16;
  cfg.prefix_cache.max_snapshots = 4;
  cfg.prefix_cache.enabled = true;

  Dory2ScoreBatcher<MockDory2EngineNoSnapshots, MockTelemetry, MockBatchPromptItem> batcher(engine, cfg);

  const auto pfx = make_seq(200, 20);
  const auto ext = concat(pfx, make_seq(900, 6));
  const std::vector<int32_t> opts = {7, 8};

  auto r1 = batcher.submit_score({pfx, opts, 4, false, false, true});
  assert(r1.ok && !r1.prefix_hit && r1.pos == 20);

  // Direct continuation still hits even without snapshot_slot!
  auto r2 = batcher.submit_score({ext, opts, 4, false, false, true});
  assert(r2.ok && r2.prefix_hit && r2.matched_prefix_len == 20u && r2.pos == 26);
  assert(std::fabs(r2.telemetry.z4_options[0] - expected_option_logit(ext, 7, 4)) < 1e-6f);

  batcher.stop();
  std::printf("[PASS] test_score_batcher_no_snapshots_backend\n");
}

void test_http_thread_pool() {
  std::atomic<int> count{0};
  // Pass synthetic non-negative ints (not real FDs — handler doesn't close them).
  Dory2HttpThreadPool pool(8, [&](int v) {
    assert(v >= 1000);
    count.fetch_add(1, std::memory_order_relaxed);
  });
  for (int i = 0; i < 64; ++i) {
    assert(pool.enqueue(1000 + i));
  }
  pool.stop();
  assert(count.load() == 64);
  std::printf("[PASS] test_http_thread_pool\n");
}

void test_shared_prefix_group_32_on_8_slots() {
  constexpr int32_t kSlots = 8;
  constexpr size_t kQ = 32;
  constexpr size_t kPrefixLen = 128;
  constexpr size_t kTailLen = 24;
  MockDory2Engine engine(kSlots);

  BatchSchedulerConfig cfg{};
  cfg.num_slots = kSlots;
  cfg.default_loops = 4;
  cfg.batch_wait_us = 0;
  cfg.prefix_cache.num_slots = kSlots;
  cfg.prefix_cache.min_prefix_tokens = 16;
  cfg.prefix_cache.max_snapshots = 8;
  cfg.prefix_cache.enabled = true;

  Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem> batcher(engine, cfg);
  using ReqT = Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem>::ScoreRequest;

  const auto shared_pfx = make_seq(1000, kPrefixLen);
  const std::vector<int32_t> opt_ids = {11, 22, 33, 44, 55};
  std::vector<ReqT> reqs;
  std::vector<std::vector<int32_t>> full_prompts;
  reqs.reserve(kQ);
  full_prompts.reserve(kQ);
  for (size_t i = 0u; i < kQ; ++i) {
    auto full = concat(shared_pfx, make_seq(20000 + static_cast<int32_t>(i * 100), kTailLen));
    full_prompts.push_back(full);
    ReqT r{};
    r.prompt_ids = std::move(full);
    r.option_token_ids = opt_ids;
    r.loops = 4;
    r.compute_z3_full = (i % 3u == 0u);
    r.return_hidden = (i % 5u == 0u);
    r.allow_prefix_reuse = true;
    reqs.push_back(std::move(r));
  }

  auto resps = batcher.submit_shared_prefix_group(std::move(reqs));
  assert(resps.size() == kQ);
  assert(engine.total_prefill_tokens() == kPrefixLen + kQ * kTailLen);
  assert(engine.clone_calls() == kQ - 1u);
  assert(engine.max_batch_seen() == 7u);  // 4 non-final waves of 7 + 1 final wave of 4

  size_t cloned_hits = 0u;
  for (size_t i = 0u; i < kQ; ++i) {
    const auto& r = resps[i];
    assert(r.ok);
    assert(r.pos == static_cast<int32_t>(kPrefixLen + kTailLen));
    assert(r.loops == 4);
    assert(r.telemetry.valid);
    assert(r.telemetry.z4_options.size() == opt_ids.size());
    for (size_t k = 0u; k < opt_ids.size(); ++k) {
      const float exp = expected_option_logit(full_prompts[i], opt_ids[k], 4);
      assert(std::fabs(r.telemetry.z4_options[k] - exp) < 1e-6f);
    }
    if (i % 3u == 0u) {
      assert(r.telemetry.has_z3_full);
      for (size_t k = 0u; k < opt_ids.size(); ++k) {
        const float exp3 = expected_option_logit(full_prompts[i], opt_ids[k], 3);
        assert(std::fabs(r.telemetry.z3_full_options[k] - exp3) < 1e-6f);
      }
    } else {
      assert(!r.telemetry.has_z3_full);
    }
    if (i % 5u == 0u) {
      assert(r.telemetry.h_final.size() == 4u);
    } else {
      assert(r.telemetry.h_final.empty());
    }
    if (r.prefix_hit) {
      assert(r.matched_prefix_len == kPrefixLen);
      ++cloned_hits;
    } else {
      assert(r.matched_prefix_len == 0u);
    }
  }
  assert(cloned_hits == kQ - 1u);
  const auto st = batcher.stats();
  assert(st.slots_busy == 0u);
  assert(st.batches_dispatched == 5u);

  batcher.stop();
  std::printf("[PASS] test_shared_prefix_group_32_on_8_slots "
              "(prefill_tok=%zu clones=%zu waves=%llu)\n",
              engine.total_prefill_tokens(), engine.clone_calls(),
              static_cast<unsigned long long>(st.batches_dispatched));
}

void test_shared_prefix_group_32_on_48_slots() {
  constexpr int32_t kSlots = 48;
  constexpr size_t kQ = 32;
  constexpr size_t kPrefixLen = 128;
  constexpr size_t kTailLen = 20;
  MockDory2Engine engine(kSlots);

  BatchSchedulerConfig cfg{};
  cfg.num_slots = kSlots;
  cfg.default_loops = 4;
  cfg.batch_wait_us = 0;
  cfg.prefix_cache.num_slots = kSlots;
  cfg.prefix_cache.min_prefix_tokens = 16;
  cfg.prefix_cache.max_snapshots = 16;
  cfg.prefix_cache.enabled = true;

  Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem> batcher(engine, cfg);
  using ReqT = Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem>::ScoreRequest;

  const auto shared_pfx = make_seq(3000, kPrefixLen);
  const std::vector<int32_t> opt_ids = {1, 2};
  std::vector<ReqT> reqs;
  std::vector<std::vector<int32_t>> full_prompts;
  reqs.reserve(kQ);
  full_prompts.reserve(kQ);
  for (size_t i = 0u; i < kQ; ++i) {
    auto full = concat(shared_pfx, make_seq(40000 + static_cast<int32_t>(i * 50), kTailLen));
    full_prompts.push_back(full);
    ReqT r{};
    r.prompt_ids = std::move(full);
    r.option_token_ids = opt_ids;
    r.loops = 4;
    r.allow_prefix_reuse = true;
    reqs.push_back(std::move(r));
  }

  auto resps = batcher.submit_shared_prefix_group(std::move(reqs));
  assert(resps.size() == kQ);
  assert(engine.total_prefill_tokens() == kPrefixLen + kQ * kTailLen);
  assert(engine.clone_calls() == kQ - 1u);
  assert(engine.max_batch_seen() == kQ);

  for (size_t i = 0u; i < kQ; ++i) {
    assert(resps[i].ok);
    assert(resps[i].pos == static_cast<int32_t>(kPrefixLen + kTailLen));
    for (size_t k = 0u; k < opt_ids.size(); ++k) {
      const float exp = expected_option_logit(full_prompts[i], opt_ids[k], 4);
      assert(std::fabs(resps[i].telemetry.z4_options[k] - exp) < 1e-6f);
    }
    if (i == 0u) {
      assert(!resps[i].prefix_hit && resps[i].matched_prefix_len == 0u);
    } else {
      assert(resps[i].prefix_hit && resps[i].matched_prefix_len == kPrefixLen);
    }
  }
  const auto st = batcher.stats();
  assert(st.slots_busy == 0u);
  assert(st.batches_dispatched == 1u);
  assert(st.total_batched_items == kQ);

  batcher.stop();
  std::printf("[PASS] test_shared_prefix_group_32_on_48_slots "
              "(prefill_tok=%zu clones=%zu max_batch=%zu)\n",
              engine.total_prefill_tokens(), engine.clone_calls(), engine.max_batch_seen());
}

void test_shared_prefix_group_privacy_wipe_and_fallback() {
  // 1) Privacy wipe check with allow_prefix_reuse = false.
  {
    constexpr int32_t kSlots = 8;
    constexpr size_t kQ = 10;
    constexpr size_t kPrefixLen = 64;
    constexpr size_t kTailLen = 16;
    MockDory2Engine engine(kSlots);

    BatchSchedulerConfig cfg{};
    cfg.num_slots = kSlots;
    cfg.default_loops = 4;
    cfg.batch_wait_us = 0;
    cfg.prefix_cache.num_slots = kSlots;
    cfg.prefix_cache.min_prefix_tokens = 16;
    cfg.prefix_cache.max_snapshots = 8;
    cfg.prefix_cache.enabled = true;

    Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem> batcher(engine, cfg);
    using ReqT =
        Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem>::ScoreRequest;

    const auto secret_pfx = make_seq(7000, kPrefixLen);
    const std::vector<int32_t> opt_ids = {9, 10};
    std::vector<ReqT> reqs;
    std::vector<std::vector<int32_t>> full_prompts;
    for (size_t i = 0u; i < kQ; ++i) {
      auto full = concat(secret_pfx, make_seq(80000 + static_cast<int32_t>(i * 30), kTailLen));
      full_prompts.push_back(full);
      ReqT r{};
      r.prompt_ids = std::move(full);
      r.option_token_ids = opt_ids;
      r.loops = 4;
      r.allow_prefix_reuse = false;
      reqs.push_back(std::move(r));
    }

    auto resps = batcher.submit_shared_prefix_group(std::move(reqs));
    assert(resps.size() == kQ);
    assert(engine.total_prefill_tokens() == kPrefixLen + kQ * kTailLen);
    assert(engine.clone_calls() == kQ - 1u);
    for (size_t i = 0u; i < kQ; ++i) {
      assert(resps[i].ok);
      for (size_t k = 0u; k < opt_ids.size(); ++k) {
        const float exp = expected_option_logit(full_prompts[i], opt_ids[k], 4);
        assert(std::fabs(resps[i].telemetry.z4_options[k] - exp) < 1e-6f);
      }
    }

    // Every single slot MUST have been wiped clean (pos == 0) and released!
    for (int32_t s = 0; s < kSlots; ++s) {
      assert(engine.slot_pos(s) == 0);
    }
    assert(batcher.stats().slots_busy == 0u);

    // Next tenant probing the exact same prefix with allow_prefix_reuse = true MUST MISS.
    ReqT probe{};
    probe.prompt_ids = concat(secret_pfx, make_seq(99000, 8));
    probe.option_token_ids = opt_ids;
    probe.loops = 4;
    probe.allow_prefix_reuse = true;
    auto pr = batcher.submit_score(std::move(probe));
    assert(pr.ok);
    assert(!pr.prefix_hit);
    assert(pr.matched_prefix_len == 0u);
    batcher.stop();
  }

  // 2) Fallback check on backend without clone_slot_prefix (compile-time concept fallback).
  {
    MockDory2EngineNoSnapshots engine(4);
    BatchSchedulerConfig cfg{};
    cfg.num_slots = 4;
    cfg.default_loops = 4;
    cfg.batch_wait_us = 0;
    cfg.prefix_cache.num_slots = 4;
    cfg.prefix_cache.min_prefix_tokens = 16;
    cfg.prefix_cache.enabled = true;

    Dory2ScoreBatcher<MockDory2EngineNoSnapshots, MockTelemetry, MockBatchPromptItem> batcher(
        engine, cfg);
    using ReqT = Dory2ScoreBatcher<
        MockDory2EngineNoSnapshots, MockTelemetry, MockBatchPromptItem>::ScoreRequest;

    const auto pfx = make_seq(500, 48);
    const std::vector<int32_t> opts = {3, 4};
    std::vector<ReqT> reqs;
    std::vector<std::vector<int32_t>> fulls;
    for (size_t i = 0u; i < 6u; ++i) {
      auto full = concat(pfx, make_seq(6000 + static_cast<int32_t>(i * 20), 10));
      fulls.push_back(full);
      ReqT r{};
      r.prompt_ids = std::move(full);
      r.option_token_ids = opts;
      r.loops = 4;
      r.allow_prefix_reuse = true;
      reqs.push_back(std::move(r));
    }
    auto resps = batcher.submit_shared_prefix_group(std::move(reqs));
    assert(resps.size() == 6u);
    for (size_t i = 0u; i < 6u; ++i) {
      assert(resps[i].ok);
      for (size_t k = 0u; k < opts.size(); ++k) {
        assert(std::fabs(resps[i].telemetry.z4_options[k] -
                         expected_option_logit(fulls[i], opts[k], 4)) < 1e-6f);
      }
    }
    assert(batcher.stats().slots_busy == 0u);
    batcher.stop();
  }

  std::printf("[PASS] test_shared_prefix_group_privacy_wipe_and_fallback\n");
}

void test_cross_scope_isolation() {
  constexpr int32_t kSlots = 8;
  MockDory2Engine engine(kSlots);

  BatchSchedulerConfig cfg{};
  cfg.num_slots = kSlots;
  cfg.default_loops = 4;
  cfg.batch_wait_us = 0;
  cfg.prefix_cache.num_slots = kSlots;
  cfg.prefix_cache.min_prefix_tokens = 16;
  cfg.prefix_cache.max_snapshots = 8;
  cfg.prefix_cache.enabled = true;

  Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem> batcher(engine, cfg);
  using ReqT = Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem>::ScoreRequest;

  const auto pfx = make_seq(12000, 64);
  const std::vector<int32_t> opts = {11, 22};
  const uint64_t ns_a = kps::serve::dory2::hash_scope_ns("tenant_a");
  const uint64_t ns_b = kps::serve::dory2::hash_scope_ns("tenant_b");

  // 1) Single-score cross-scope isolation: Caller A (scope_id=1) commits pfx;
  //    Caller B (scope_id=2) with EXACT SAME tokens MUST MISS!
  ReqT ra1{};
  ra1.prompt_ids = pfx;
  ra1.option_token_ids = opts;
  ra1.loops = 4;
  ra1.allow_prefix_reuse = true;
  ra1.scope_id = 1u;
  ra1.scope_ns = ns_a;
  auto res_a1 = batcher.submit_score(std::move(ra1));
  assert(res_a1.ok && !res_a1.prefix_hit && res_a1.matched_prefix_len == 0u);

  // Same scope_id + same scope_ns continuation HITS.
  ReqT ra2{};
  ra2.prompt_ids = concat(pfx, make_seq(33000, 8));
  ra2.option_token_ids = opts;
  ra2.loops = 4;
  ra2.allow_prefix_reuse = true;
  ra2.scope_id = 1u;
  ra2.scope_ns = ns_a;
  auto res_a2 = batcher.submit_score(std::move(ra2));
  assert(res_a2.ok && res_a2.prefix_hit && res_a2.matched_prefix_len == 64u);

  // Different scope_id (2 vs 1) with EXACT SAME prefix MUST MISS!
  ReqT rb1{};
  rb1.prompt_ids = concat(pfx, make_seq(33000, 8));
  rb1.option_token_ids = opts;
  rb1.loops = 4;
  rb1.allow_prefix_reuse = true;
  rb1.scope_id = 2u;
  rb1.scope_ns = ns_a;
  auto res_b1 = batcher.submit_score(std::move(rb1));
  assert(res_b1.ok && !res_b1.prefix_hit && res_b1.matched_prefix_len == 0u);

  // Same scope_id (1) but different scope_ns (ns_b vs ns_a) MUST ALSO MISS!
  ReqT rb2{};
  rb2.prompt_ids = concat(pfx, make_seq(33000, 8));
  rb2.option_token_ids = opts;
  rb2.loops = 4;
  rb2.allow_prefix_reuse = true;
  rb2.scope_id = 1u;
  rb2.scope_ns = ns_b;
  auto res_b2 = batcher.submit_score(std::move(rb2));
  assert(res_b2.ok && !res_b2.prefix_hit && res_b2.matched_prefix_len == 0u);

  // 2) Shared-prefix group cross-scope isolation:
  //    Caller A runs a shared-prefix group on `shared_g` (anchor + workers committed under scope 1).
  //    Caller B (scope 2) runs a shared-prefix group on the EXACT SAME `shared_g`:
  //    its anchor MUST MISS (anchor_matched == 0, re-prefilling `shared_g` once for scope 2!).
  const auto shared_g = make_seq(55000, 80);
  auto build_group = [&](uint64_t sid, uint64_t sns, int32_t tag) {
    std::vector<ReqT> g;
    for (size_t i = 0u; i < 4u; ++i) {
      ReqT r{};
      r.prompt_ids = concat(shared_g, make_seq(tag + static_cast<int32_t>(i * 100), 20));
      r.option_token_ids = opts;
      r.loops = 4;
      r.allow_prefix_reuse = true;
      r.scope_id = sid;
      r.scope_ns = sns;
      g.push_back(std::move(r));
    }
    return g;
  };

  const size_t tok_before_a = engine.total_prefill_tokens();
  auto ga = batcher.submit_shared_prefix_group(build_group(1u, ns_a, 70000));
  assert(ga.size() == 4u && ga[0].ok && !ga[0].prefix_hit && ga[0].matched_prefix_len == 0u);
  assert(engine.total_prefill_tokens() - tok_before_a == 80u + 4u * 20u);

  // Caller B with scope_id=2 MUST NOT hit Caller A's anchor slot or snapshot!
  const size_t tok_before_b = engine.total_prefill_tokens();
  auto gb = batcher.submit_shared_prefix_group(build_group(2u, ns_a, 75000));
  assert(gb.size() == 4u);
  assert(gb[0].ok && !gb[0].prefix_hit && gb[0].matched_prefix_len == 0u);
  assert(engine.total_prefill_tokens() - tok_before_b == 80u + 4u * 20u);
  assert(batcher.stats().slots_busy == 0u);

  batcher.stop();
  std::printf("[PASS] test_cross_scope_isolation\n");
}

void test_single_score_privacy_wipe() {
  constexpr int32_t kSlots = 4;
  MockDory2Engine engine(kSlots);

  BatchSchedulerConfig cfg{};
  cfg.num_slots = kSlots;
  cfg.default_loops = 4;
  cfg.batch_wait_us = 0;
  cfg.prefix_cache.num_slots = kSlots;
  cfg.prefix_cache.min_prefix_tokens = 16;
  cfg.prefix_cache.max_snapshots = 4;
  cfg.prefix_cache.enabled = true;

  Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem> batcher(engine, cfg);
  using ReqT = Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem>::ScoreRequest;

  const auto priv_pfx = make_seq(91000, 48);
  const std::vector<int32_t> opts = {5, 6};

  ReqT r_priv{};
  r_priv.prompt_ids = priv_pfx;
  r_priv.option_token_ids = opts;
  r_priv.loops = 4;
  r_priv.allow_prefix_reuse = false;
  r_priv.scope_id = 42u;
  r_priv.scope_ns = 99u;
  auto resp_priv = batcher.submit_score(std::move(r_priv));
  assert(resp_priv.ok);
  assert(resp_priv.pos == 48);
  assert(resp_priv.slot >= 0);
  // GPU slot MUST have been wiped to pos == 0 before releasing!
  assert(engine.slot_pos(resp_priv.slot) == 0);
  assert(batcher.stats().slots_busy == 0u);

  // Subsequent same-scope caller MUST MISS (zero state survived).
  ReqT r_next{};
  r_next.prompt_ids = concat(priv_pfx, make_seq(95000, 8));
  r_next.option_token_ids = opts;
  r_next.loops = 4;
  r_next.allow_prefix_reuse = true;
  r_next.scope_id = 42u;
  r_next.scope_ns = 99u;
  auto resp_next = batcher.submit_score(std::move(r_next));
  assert(resp_next.ok);
  assert(!resp_next.prefix_hit);
  assert(resp_next.matched_prefix_len == 0u);

  batcher.stop();
  std::printf("[PASS] test_single_score_privacy_wipe\n");
}

void test_shared_prefix_tail_floor_16() {
  constexpr int32_t kSlots = 8;
  constexpr size_t kQ = 4;
  constexpr size_t kRawPrefix = 128;
  constexpr size_t kRawTail = 4;  // min_prompt_len = 132 >= 48 -> l_shared MUST clamp to 132 - 16 = 116!
  MockDory2Engine engine(kSlots);

  BatchSchedulerConfig cfg{};
  cfg.num_slots = kSlots;
  cfg.default_loops = 4;
  cfg.batch_wait_us = 0;
  cfg.prefix_cache.num_slots = kSlots;
  cfg.prefix_cache.min_prefix_tokens = 16;
  cfg.prefix_cache.max_snapshots = 8;
  cfg.prefix_cache.enabled = true;

  Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem> batcher(engine, cfg);
  using ReqT = Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem>::ScoreRequest;

  const auto pfx = make_seq(15000, kRawPrefix);
  const std::vector<int32_t> opts = {7, 8};
  std::vector<ReqT> reqs;
  std::vector<std::vector<int32_t>> fulls;
  for (size_t i = 0u; i < kQ; ++i) {
    auto full = concat(pfx, make_seq(25000 + static_cast<int32_t>(i * 10), kRawTail));
    fulls.push_back(full);
    ReqT r{};
    r.prompt_ids = std::move(full);
    r.option_token_ids = opts;
    r.loops = 4;
    r.allow_prefix_reuse = true;
    r.scope_id = 7u;
    reqs.push_back(std::move(r));
  }

  auto resps = batcher.submit_shared_prefix_group(std::move(reqs));
  assert(resps.size() == kQ);
  // Clamped l_shared == 116, so each of the 4 tails prefills 16 tokens: total = 116 + 4*16 = 180.
  assert(engine.total_prefill_tokens() == 116u + kQ * 16u);
  assert(engine.clone_calls() == kQ - 1u);
  for (size_t i = 0u; i < kQ; ++i) {
    assert(resps[i].ok);
    assert(resps[i].pos == static_cast<int32_t>(kRawPrefix + kRawTail));
    if (i > 0u) {
      assert(resps[i].prefix_hit);
      assert(resps[i].matched_prefix_len == 116u);
    }
    for (size_t k = 0u; k < opts.size(); ++k) {
      assert(std::fabs(resps[i].telemetry.z4_options[k] -
                       expected_option_logit(fulls[i], opts[k], 4)) < 1e-6f);
    }
  }
  assert(batcher.stats().slots_busy == 0u);
  batcher.stop();
  std::printf("[PASS] test_shared_prefix_tail_floor_16 (l_shared=116 tail=16 prefill_tok=%zu)\n",
              engine.total_prefill_tokens());
}

void test_dory2_mm_prefix_cache_traps_1_and_2() {
  using kps::serve::dory2::Dory2MediaSpanDigest;

  PrefixCacheConfig cfg{};
  cfg.num_slots = 2;
  cfg.min_prefix_tokens = 16;
  cfg.max_snapshots = 4;
  cfg.enabled = true;
  Dory2SlotPrefixCache cache(cfg);

  auto make_digest = [](int32_t start, int32_t num, uint8_t slot_id, uint8_t tag, std::string scope = {}) {
    Dory2MediaSpanDigest d{};
    d.start_tok = start;
    d.num_tok = num;
    d.modality_slot_id = slot_id;
    d.content_sha256.fill(tag);
    d.params_sha256.fill(static_cast<uint8_t>(tag ^ 0x5Au));
    d.scope_id = std::move(scope);
    return d;
  };

  // Build two prompts with IDENTICAL integer token IDs (placeholder token 11 at [20..52))
  // representing two DIFFERENT images (imgA vs imgB), followed by different questions.
  std::vector<int32_t> base_toks(64);
  for (size_t i = 0; i < 20u; ++i) base_toks[i] = static_cast<int32_t>(100 + i);  // 20 text tokens
  for (size_t i = 20u; i < 52u; ++i) base_toks[i] = 11;                           // 32 <|patch|> placeholders
  for (size_t i = 52u; i < 64u; ++i) base_toks[i] = static_cast<int32_t>(500 + i);  // 12 question tokens

  auto q2_toks = base_toks;
  for (size_t i = 52u; i < 64u; ++i) q2_toks[i] = static_cast<int32_t>(700 + i);  // different question!

  const std::vector<Dory2MediaSpanDigest> spans_img_a = {make_digest(20, 32, 0u, 0xAAu, "tenant1")};
  const std::vector<Dory2MediaSpanDigest> spans_img_b = {make_digest(20, 32, 0u, 0xBBu, "tenant1")};

  // 1. Direct LCP checks:
  // Same image + different question -> LCP == 52 (includes full media span [20..52))!
  assert(Dory2SlotPrefixCache::longest_common_prefix_mm(base_toks, spans_img_a, q2_toks, spans_img_a) == 52u);
  // Swapped image with IDENTICAL token IDs -> LCP MUST clamp strictly to 20 (before media span)!
  assert(Dory2SlotPrefixCache::longest_common_prefix_mm(base_toks, spans_img_a, base_toks, spans_img_b) == 20u);
  // Never split inside a media span (even if token sequence diverges mid-span at token 35)!
  auto split_toks = base_toks;
  split_toks[35] = 999;
  assert(Dory2SlotPrefixCache::longest_common_prefix_mm(base_toks, spans_img_a, split_toks, spans_img_a) == 20u);

  // 2. Commit imgA at loops=4 on slot 0 (with a snapshot at 52).
  auto p0 = cache.acquire_for_prompt(base_toks, true, true, /*loops=*/4, spans_img_a, "tenant1");
  assert(p0.acquired && !p0.prefix_hit && p0.slot == 0);
  cache.on_slot_reset(0);
  cache.on_snapshot_saved(0, "__dory2_auto_pfx_0", 52u,
                          std::span<const int32_t>(base_toks).subspan(0, 52u),
                          /*loops=*/4, spans_img_a, "tenant1");
  cache.on_slot_committed(0, base_toks, /*loops=*/4, spans_img_a, "tenant1");
  cache.release_slot(0);

  // 3. Same image + same loops=4 + different question -> PREFIX HIT at 52!
  auto p_hit = cache.acquire_for_prompt(q2_toks, true, true, /*loops=*/4, spans_img_a, "tenant1");
  assert(p_hit.acquired && p_hit.prefix_hit && p_hit.needs_rewind && p_hit.matched_prefix_len == 52u);
  cache.release_slot(p_hit.slot);

  // 4. Trap #2: Same image + SAME tokens + DIFFERENT loops (K=2 vs K=4) -> MUST MISS (no ELR aliasing)!
  auto p_k2 = cache.acquire_for_prompt(q2_toks, true, true, /*loops=*/2, spans_img_a, "tenant1");
  assert(p_k2.acquired && !p_k2.prefix_hit && p_k2.needs_reset);
  cache.release_slot(p_k2.slot);

  // 5. Trap #1: Swapped image (imgB) with IDENTICAL placeholder tokens at loops=4 -> MUST NOT hit snapshot at 52!
  auto p_swap = cache.acquire_for_prompt(q2_toks, true, true, /*loops=*/4, spans_img_b, "tenant1");
  assert(p_swap.acquired && !p_swap.prefix_hit && p_swap.needs_reset);
  cache.release_slot(p_swap.slot);

  // 6. Cross-tenant scope isolation: same image + loops=4 + tenant2 -> MUST MISS!
  auto p_t2 = cache.acquire_for_prompt(q2_toks, true, true, /*loops=*/4, spans_img_a, "tenant2");
  assert(p_t2.acquired && !p_t2.prefix_hit && p_t2.needs_reset);
  cache.release_slot(p_t2.slot);

  std::printf("[PASS] test_dory2_mm_prefix_cache_traps_1_and_2\n");
}

void test_shared_prefix_group_cold_snapshot_hint_and_ephemeral_evict() {
  constexpr int32_t kSlots = 6;
  MockDory2Engine engine(kSlots);

  BatchSchedulerConfig cfg{};
  cfg.num_slots = kSlots;
  cfg.default_loops = 4;
  cfg.batch_wait_us = 0;
  cfg.prefix_cache.num_slots = kSlots;
  cfg.prefix_cache.min_prefix_tokens = 16;
  cfg.prefix_cache.max_snapshots = 8;
  cfg.prefix_cache.enabled = true;

  Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem> batcher(engine, cfg);
  using ReqT = Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem>::ScoreRequest;

  const auto shared_pfx = make_seq(30000, 96);
  const std::vector<int32_t> opts = {11, 22, 33};
  const uint64_t scope_eph = 0x8000000000000001ull;
  const uint64_t ns_eph = kps::serve::dory2::hash_scope_ns("ephemeral:1");
  const uint64_t scope_live = 777ull;
  const uint64_t ns_live = kps::serve::dory2::hash_scope_ns("default");

  // 1) Pass 1 with proactive `hint_snapshot_at = 96` saves snapshot immediately on cold cache!
  {
    ReqT p1{};
    p1.prompt_ids = concat(shared_pfx, make_seq(40000, 20));
    p1.option_token_ids = opts;
    p1.loops = 4;
    p1.allow_prefix_reuse = true;
    p1.scope_id = scope_eph;
    p1.scope_ns = ns_eph;
    p1.hint_snapshot_at = 96u;
    auto r1 = batcher.submit_score(std::move(p1));
    assert(r1.ok && !r1.prefix_hit && r1.pos == 116);
    assert(batcher.stats().cached_snapshots == 1u);
    assert(engine.snapshot_calls() == 1u);
  }

  // 2) Wave-A shared-prefix group immediately hits Pass 1's snapshot at 96 (0 anchor prefill!)
  //    and records clone hits without falsely incrementing prefix_misses for worker slots!
  {
    const size_t toks_before = engine.total_prefill_tokens();
    const size_t rewinds_before = engine.rewind_calls();
    const uint64_t misses_before = batcher.stats().prefix_misses;
    std::vector<ReqT> wave_a;
    for (size_t i = 0u; i < 3u; ++i) {
      ReqT r{};
      r.prompt_ids = concat(shared_pfx, make_seq(50000 + static_cast<int32_t>(i * 30), 20));
      r.option_token_ids = opts;
      r.loops = 4;
      r.allow_prefix_reuse = true;
      r.scope_id = scope_eph;
      r.scope_ns = ns_eph;
      wave_a.push_back(std::move(r));
    }
    auto resps = batcher.submit_shared_prefix_group(std::move(wave_a));
    assert(resps.size() == 3u);
    for (const auto& r : resps) {
      assert(r.ok && r.prefix_hit && r.matched_prefix_len == 96u);
    }
    // Only 3 tails * 20 tokens = 60 tokens prefilled (ZERO anchor prefix re-prefill!).
    assert(engine.total_prefill_tokens() - toks_before == 60u);
    assert(engine.rewind_calls() == rewinds_before + 1u);
    assert(batcher.stats().prefix_misses == misses_before);
    assert(batcher.stats().prefix_hits >= 3u);
    assert(batcher.stats().prefix_tokens_saved >= 3u * 96u);
  }

  // 3) Plant a live persistent scope on another slot, then evict the ephemeral scope.
  {
    const auto live_pfx = make_seq(60000, 80);
    std::vector<ReqT> live_g;
    for (size_t i = 0u; i < 2u; ++i) {
      ReqT r{};
      r.prompt_ids = concat(live_pfx, make_seq(61000 + static_cast<int32_t>(i * 30), 20));
      r.option_token_ids = opts;
      r.loops = 4;
      r.allow_prefix_reuse = true;
      r.scope_id = scope_live;
      r.scope_ns = ns_live;
      live_g.push_back(std::move(r));
    }
    auto lg = batcher.submit_shared_prefix_group(std::move(live_g));
    assert(lg.size() == 2u && lg[0].ok && lg[1].ok);
    // Cold group call MUST have proactively saved a snapshot at l_shared == 80!
    assert(batcher.stats().cached_snapshots >= 2u);

    size_t wiped_count = 0u;
    batcher.evict_scope(scope_eph, ns_eph, [&](int32_t) { ++wiped_count; });
    assert(wiped_count >= 1u);
    // Ephemeral snapshot gone; live snapshot remains intact!
    assert(batcher.stats().cached_snapshots == 1u);

    // Follow-up on live scope STILL HITS its 80-token snapshot!
    ReqT live_next{};
    live_next.prompt_ids = concat(live_pfx, make_seq(65000, 20));
    live_next.option_token_ids = opts;
    live_next.loops = 4;
    live_next.allow_prefix_reuse = true;
    live_next.scope_id = scope_live;
    live_next.scope_ns = ns_live;
    auto lr = batcher.submit_score(std::move(live_next));
    assert(lr.ok && lr.prefix_hit && lr.matched_prefix_len == 80u);
  }

  batcher.stop();
  std::printf("[PASS] test_shared_prefix_group_cold_snapshot_hint_and_ephemeral_evict\n");
}

static void test_max_prefix_match_len_and_cache_prompt_false_wall() {
  constexpr int32_t kSlots = 4;
  MockDory2Engine engine(kSlots);

  BatchSchedulerConfig cfg{};
  cfg.num_slots = kSlots;
  cfg.default_loops = 4;
  cfg.batch_wait_us = 0;
  cfg.prefix_cache.num_slots = kSlots;
  cfg.prefix_cache.min_prefix_tokens = 16;
  cfg.prefix_cache.max_snapshots = 4;
  cfg.prefix_cache.enabled = true;

  Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem> batcher(engine, cfg);
  using ReqT = Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem>::ScoreRequest;

  const auto tmpl_pfx = make_seq(70000, 120);
  const std::vector<int32_t> opts = {11, 22, 33};
  const uint64_t shared_sid = 9001ull;
  const uint64_t shared_ns = kps::serve::dory2::hash_scope_ns("partner_shared_scope");

  // 1) Partner request with cache_prompt=true (allow_prefix_reuse=true) + before_state hint at 120.
  {
    ReqT r1{};
    r1.prompt_ids = concat(tmpl_pfx, make_seq(71000, 40));
    r1.option_token_ids = opts;
    r1.loops = 4;
    r1.allow_prefix_reuse = true;
    r1.scope_id = shared_sid;
    r1.scope_ns = shared_ns;
    r1.hint_snapshot_at = 120u;
    auto resp = batcher.submit_score(std::move(r1));
    assert(resp.ok && !resp.prefix_hit && resp.matched_prefix_len == 0u);
    assert(batcher.stats().cached_snapshots == 1u);
  }

  // 2) Same scope_key, cache_prompt=false (allow_prefix_reuse=false): MUST NOT read the
  //    warm 120-token snapshot AND MUST NOT write/pollute any slot or snapshot!
  {
    const uint64_t hits_before = batcher.stats().prefix_hits;
    const size_t snaps_before = batcher.stats().cached_snapshots;
    const size_t toks_before = engine.total_prefill_tokens();
    ReqT r_false{};
    r_false.prompt_ids = concat(tmpl_pfx, make_seq(72000, 40));
    r_false.option_token_ids = opts;
    r_false.loops = 4;
    r_false.allow_prefix_reuse = false;
    r_false.scope_id = shared_sid;
    r_false.scope_ns = shared_ns;
    auto resp = batcher.submit_score(std::move(r_false));
    assert(resp.ok && !resp.prefix_hit && resp.matched_prefix_len == 0u);
    assert(batcher.stats().prefix_hits == hits_before);
    assert(batcher.stats().cached_snapshots == snaps_before);
    assert(engine.total_prefill_tokens() - toks_before == 160u);  // Full uncached prefill!
  }

  // 3) Partner ticket #2 with cache_prompt=true + capture_l37_mean & max_prefix_match_len=120:
  //    MUST hit exact 120-token before_state snapshot (never crossing into [120, 160) pool!).
  {
    const size_t toks_before = engine.total_prefill_tokens();
    ReqT r2{};
    r2.prompt_ids = concat(tmpl_pfx, make_seq(73000, 40));
    r2.option_token_ids = opts;
    r2.loops = 4;
    r2.allow_prefix_reuse = true;
    r2.capture_l37_mean = true;
    r2.l37_pool_start = 120u;
    r2.l37_pool_end = 150u;
    r2.max_prefix_match_len = 120u;
    r2.scope_id = shared_sid;
    r2.scope_ns = shared_ns;
    r2.hint_snapshot_at = 120u;
    auto resp = batcher.submit_score(std::move(r2));
    assert(resp.ok && resp.prefix_hit && resp.matched_prefix_len == 120u);
    assert(engine.total_prefill_tokens() - toks_before == 40u);  // Only tail prefilled!
  }

  // 4) Even if a direct continuation could match 160 tokens, max_prefix_match_len=120 caps
  //    matched_prefix_len strictly <= 120 so l37_pool_start is never skipped!
  {
    ReqT r3{};
    r3.prompt_ids = concat(tmpl_pfx, concat(make_seq(73000, 40), make_seq(74000, 10)));
    r3.option_token_ids = opts;
    r3.loops = 4;
    r3.allow_prefix_reuse = true;
    r3.capture_l37_mean = true;
    r3.l37_pool_start = 120u;
    r3.l37_pool_end = 155u;
    r3.max_prefix_match_len = 120u;
    r3.scope_id = shared_sid;
    r3.scope_ns = shared_ns;
    auto resp = batcher.submit_score(std::move(r3));
    assert(resp.ok && resp.prefix_hit && resp.matched_prefix_len == 120u);
  }

  batcher.stop();
  std::printf("[PASS] test_max_prefix_match_len_and_cache_prompt_false_wall\n");
}

static void test_c16_burst_d2d_prefix_coalesce_and_warm_fanout() {
  constexpr int32_t kSlots = 16;
  MockDory2Engine engine(kSlots);

  BatchSchedulerConfig cfg{};
  cfg.num_slots = kSlots;
  cfg.default_loops = 4;
  cfg.batch_wait_us = 2000;  // 2 ms coalesce window so concurrent burst lands in 1 batch
  cfg.prefix_cache.num_slots = kSlots;
  cfg.prefix_cache.min_prefix_tokens = 16;
  cfg.prefix_cache.max_snapshots = 16;
  cfg.prefix_cache.enabled = true;

  Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem> batcher(engine, cfg);
  using ReqT = Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem>::ScoreRequest;

  const auto tmpl_pfx = make_seq(80000, 200);
  const std::vector<int32_t> opts = {11, 22, 33};
  const uint64_t sid = 4242ull;
  const uint64_t sns = kps::serve::dory2::hash_scope_ns("decidebench_c16");

  // 1) Cold burst of 8 concurrent tickets for the SAME template:
  //    Phase-A coalescing MUST prefill the 200-token prefix ONCE (or at most once per batch)
  //    and D2D-clone it to all sisters!
  {
    const size_t toks_before = engine.total_prefill_tokens();
    std::vector<std::thread> threads;
    std::vector<BatchSchedulerConfig> unused;
    std::vector<Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem>::ScoreResponse> resps(8);
    std::atomic<int> ready{0};
    for (size_t i = 0; i < 8; ++i) {
      threads.emplace_back([&, i]() {
        ReqT r{};
        r.prompt_ids = concat(tmpl_pfx, make_seq(81000 + static_cast<int32_t>(i * 50), 30));
        r.option_token_ids = opts;
        r.loops = 4;
        r.allow_prefix_reuse = true;
        r.scope_id = sid;
        r.scope_ns = sns;
        r.hint_snapshot_at = 200u;
        ready.fetch_add(1, std::memory_order_release);
        while (ready.load(std::memory_order_acquire) < 8) std::this_thread::yield();
        resps[i] = batcher.submit_score(std::move(r));
      });
    }
    for (auto& t : threads) t.join();
    size_t hits = 0;
    for (const auto& r : resps) {
      assert(r.ok);
      if (r.prefix_hit && r.matched_prefix_len == 200u) ++hits;
    }
    const size_t prefilled = engine.total_prefill_tokens() - toks_before;
    // Without coalescing: 8 * 230 = 1840 tokens. With coalescing: ~200 + 8*30 = 440 tokens!
    assert(hits >= 6u);
    assert(prefilled <= 800u);
  }

  // 2) Warm burst of 8 concurrent tickets for the SAME template (only 1 slot holds the snapshot!):
  //    Step 1.5 warm-prefix D2D fan-out MUST clone the warm slot to all 7 sisters -> 8/8 hits!
  {
    const size_t toks_before = engine.total_prefill_tokens();
    std::vector<std::thread> threads;
    std::vector<Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem>::ScoreResponse> resps(8);
    std::atomic<int> ready{0};
    for (size_t i = 0; i < 8; ++i) {
      threads.emplace_back([&, i]() {
        ReqT r{};
        r.prompt_ids = concat(tmpl_pfx, make_seq(85000 + static_cast<int32_t>(i * 50), 30));
        r.option_token_ids = opts;
        r.loops = 4;
        r.allow_prefix_reuse = true;
        r.scope_id = sid;
        r.scope_ns = sns;
        r.hint_snapshot_at = 200u;
        ready.fetch_add(1, std::memory_order_release);
        while (ready.load(std::memory_order_acquire) < 8) std::this_thread::yield();
        resps[i] = batcher.submit_score(std::move(r));
      });
    }
    for (auto& t : threads) t.join();
    size_t hits = 0;
    for (const auto& r : resps) {
      assert(r.ok);
      if (r.prefix_hit && r.matched_prefix_len == 200u) ++hits;
    }
    const size_t prefilled = engine.total_prefill_tokens() - toks_before;
    // All 8 tickets MUST hit the 200-token prefix -> ONLY 8 * 30 = 240 tail tokens prefilled!
    assert(hits == 8u);
    assert(prefilled == 240u);
  }

  batcher.stop();
  std::printf("[PASS] test_c16_burst_d2d_prefix_coalesce_and_warm_fanout\n");
}

static void test_active_ttl_reaper_zero_traffic_reclaims_memory() {
  constexpr int32_t kSlots = 4;
  MockDory2Engine engine(kSlots);

  std::atomic<int> reaped_cb_count{0};
  BatchSchedulerConfig cfg{};
  cfg.num_slots = kSlots;
  cfg.default_loops = 4;
  cfg.batch_wait_us = 0;
  cfg.prefix_cache.num_slots = kSlots;
  cfg.prefix_cache.min_prefix_tokens = 16;
  cfg.prefix_cache.max_snapshots = 4;
  cfg.prefix_cache.default_ttl_s = 300;  // Server cap 300s
  cfg.prefix_cache.enabled = true;
  cfg.on_slot_reaped = [&](int32_t) { reaped_cb_count.fetch_add(1, std::memory_order_relaxed); };

  Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem> batcher(engine, cfg);
  using ReqT = Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem>::ScoreRequest;

  const auto tmpl_pfx = make_seq(90000, 128);
  const std::vector<int32_t> opts = {11, 22, 33};
  const uint64_t sid = 5555ull;
  const uint64_t sns = kps::serve::dory2::hash_scope_ns("ttl_partner");

  // 1) Ticket #1 warms a snapshot at 128 with caller cache_ttl_s = 1 (< server cap 300s).
  {
    ReqT r1{};
    r1.prompt_ids = concat(tmpl_pfx, make_seq(91000, 32));
    r1.option_token_ids = opts;
    r1.loops = 4;
    r1.allow_prefix_reuse = true;
    r1.scope_id = sid;
    r1.scope_ns = sns;
    r1.hint_snapshot_at = 128u;
    r1.cache_ttl_s = 1;
    auto resp = batcher.submit_score(std::move(r1));
    assert(resp.ok && !resp.prefix_hit);
    assert(batcher.stats().cached_snapshots == 1u);
  }

  // 2) Sleep 1.8s with ZERO incoming requests -> background reaper MUST actively reset the
  //    slot, erase snapshots, invoke on_slot_reaped, and purge recent_prompts_!
  std::this_thread::sleep_for(std::chrono::milliseconds(1800));
  assert(batcher.stats().cached_snapshots == 0u);
  assert(reaped_cb_count.load(std::memory_order_relaxed) >= 1);

  // 3) Follow-up ticket with the exact same template MUST see cached == 0 (full cold prefill)!
  {
    const size_t toks_before = engine.total_prefill_tokens();
    ReqT r2{};
    r2.prompt_ids = concat(tmpl_pfx, make_seq(92000, 32));
    r2.option_token_ids = opts;
    r2.loops = 4;
    r2.allow_prefix_reuse = true;
    r2.scope_id = sid;
    r2.scope_ns = sns;
    r2.cache_ttl_s = 1;
    auto resp = batcher.submit_score(std::move(r2));
    assert(resp.ok && !resp.prefix_hit && resp.matched_prefix_len == 0u);
    assert(engine.total_prefill_tokens() - toks_before == 160u);
  }

  batcher.stop();
  std::printf("[PASS] test_active_ttl_reaper_zero_traffic_reclaims_memory\n");
}

static void test_44tok_system_prompt_never_blocks_before_state_hint_or_c4_pair_coalesce() {
  constexpr int32_t kSlots = 8;
  MockDory2Engine engine(kSlots);

  BatchSchedulerConfig cfg{};
  cfg.num_slots = kSlots;
  cfg.default_loops = 4;
  cfg.batch_wait_us = 2000;
  cfg.prefix_cache.num_slots = kSlots;
  cfg.prefix_cache.min_prefix_tokens = 16;
  cfg.prefix_cache.max_snapshots = 16;
  cfg.prefix_cache.enabled = true;

  Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem> batcher(engine, cfg);
  using ReqT = Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem>::ScoreRequest;

  const auto sys44 = make_seq(100, 44);  // Shared 44-token DoryJson system prompt across ALL templates!
  const auto tmpl_a = concat(sys44, make_seq(10000, 200));  // 244-token before_state for Template A
  const auto tmpl_b = concat(sys44, make_seq(20000, 200));  // 244-token before_state for Template B
  const std::vector<int32_t> opts = {11, 22, 33};
  const uint64_t sid = 7777ull;
  const uint64_t sns = kps::serve::dory2::hash_scope_ns("decidebench_v2");

  // 1) Warm Template A (also records Template A into recent_prompts_ with shared 44-tok sys prompt!).
  {
    ReqT a1{};
    a1.prompt_ids = concat(tmpl_a, make_seq(15000, 40));
    a1.option_token_ids = opts;
    a1.loops = 4;
    a1.allow_prefix_reuse = true;
    a1.scope_id = sid;
    a1.scope_ns = sns;
    a1.hint_snapshot_at = 244u;
    auto r = batcher.submit_score(std::move(a1));
    assert(r.ok && !r.prefix_hit);
  }

  // 2) Template B Ticket #1 arrives alone: recent_prompts_ shares 44 tokens with Template A,
  //    but hint_snapshot_at=244 MUST override 44 and save Template B's FULL 244-token snapshot!
  {
    ReqT b1{};
    b1.prompt_ids = concat(tmpl_b, make_seq(25000, 40));
    b1.option_token_ids = opts;
    b1.loops = 4;
    b1.allow_prefix_reuse = true;
    b1.scope_id = sid;
    b1.scope_ns = sns;
    b1.hint_snapshot_at = 244u;
    auto r = batcher.submit_score(std::move(b1));
    assert(r.ok);
  }

  // 3) Template B Ticket #2 arrives next -> MUST hit FULL 244 tokens (NOT 44 tokens!!)!
  {
    const size_t toks_before = engine.total_prefill_tokens();
    ReqT b2{};
    b2.prompt_ids = concat(tmpl_b, make_seq(26000, 40));
    b2.option_token_ids = opts;
    b2.loops = 4;
    b2.allow_prefix_reuse = true;
    b2.scope_id = sid;
    b2.scope_ns = sns;
    b2.hint_snapshot_at = 244u;
    auto r = batcher.submit_score(std::move(b2));
    assert(r.ok && r.prefix_hit && r.matched_prefix_len == 244u);
    assert(engine.total_prefill_tokens() - toks_before == 40u);
  }

  // 4) Pair Template C (2 tickets arriving side-by-side in one batch, even with sys44 in recent_prompts_):
  //    Phase-A coalescing MUST prefill 244 ONCE and D2D-clone to Ticket #2 (total prefill ~ 244 + 80 = 324)!
  {
    const auto tmpl_c = concat(sys44, make_seq(30000, 200));
    const size_t toks_before = engine.total_prefill_tokens();
    std::vector<std::thread> th;
    std::vector<Dory2ScoreBatcher<MockDory2Engine, MockTelemetry, MockBatchPromptItem>::ScoreResponse> res(2);
    std::atomic<int> ready{0};
    for (size_t i = 0; i < 2; ++i) {
      th.emplace_back([&, i]() {
        ReqT c{};
        c.prompt_ids = concat(tmpl_c, make_seq(35000 + static_cast<int32_t>(i * 100), 40));
        c.option_token_ids = opts;
        c.loops = 4;
        c.allow_prefix_reuse = true;
        c.scope_id = sid;
        c.scope_ns = sns;
        c.hint_snapshot_at = 244u;
        ready.fetch_add(1, std::memory_order_release);
        while (ready.load(std::memory_order_acquire) < 2) std::this_thread::yield();
        res[i] = batcher.submit_score(std::move(c));
      });
    }
    for (auto& t : th) t.join();
    assert(res[0].ok && res[1].ok);
    const size_t max_hit = std::max(res[0].matched_prefix_len, res[1].matched_prefix_len);
    assert(max_hit == 244u);
    assert(engine.total_prefill_tokens() - toks_before == 324u);
  }

  batcher.stop();
  std::printf("[PASS] test_44tok_system_prompt_never_blocks_before_state_hint_or_c4_pair_coalesce\n");
}

}  // namespace

int main() {
  test_lcp_and_direct_continuation();
  test_lru_busy_protection_and_two_pass_batch();
  test_auto_snapshot_lru_and_reset_invalidation();
  test_score_batcher_32_threads_and_loops_grouping();
  test_score_batcher_no_snapshots_backend();
  test_http_thread_pool();
  test_shared_prefix_group_32_on_8_slots();
  test_shared_prefix_group_32_on_48_slots();
  test_shared_prefix_group_privacy_wipe_and_fallback();
  test_cross_scope_isolation();
  test_single_score_privacy_wipe();
  test_shared_prefix_tail_floor_16();
  test_dory2_mm_prefix_cache_traps_1_and_2();
  test_shared_prefix_group_cold_snapshot_hint_and_ephemeral_evict();
  test_max_prefix_match_len_and_cache_prompt_false_wall();
  test_c16_burst_d2d_prefix_coalesce_and_warm_fanout();
  test_active_ttl_reaper_zero_traffic_reclaims_memory();
  test_44tok_system_prompt_never_blocks_before_state_hint_or_c4_pair_coalesce();
  std::printf("ALL DORY2 PREFIX & BATCH SCHEDULER TESTS PASSED\n");
  return 0;
}
