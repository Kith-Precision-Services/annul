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

}  // namespace

int main() {
  test_lcp_and_direct_continuation();
  test_lru_busy_protection_and_two_pass_batch();
  test_auto_snapshot_lru_and_reset_invalidation();
  test_score_batcher_32_threads_and_loops_grouping();
  test_score_batcher_no_snapshots_backend();
  test_http_thread_pool();
  test_dory2_mm_prefix_cache_traps_1_and_2();
  std::printf("ALL DORY2 PREFIX & BATCH SCHEDULER TESTS PASSED\n");
  return 0;
}
