// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// KPS Serve — Clean-room concurrent HTTP worker pool & micro-batching GPU
// scheduler for Dory 2.0 (C=32 zero-token decision scoring + stateful ops).
// Composes Dory2SlotPrefixCache for automatic shared-prefix reuse and dispatches
// same-loop /v1/dory/score bursts in one batched score_batch_prompts GPU call.
// Header-only C++20, zero external dependencies.

#pragma once

#include "kps/serve/dory2_prefix_cache.hpp"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <concepts>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace kps::serve::dory2 {

template <typename EngineT>
concept HasDory2Snapshots = requires(
    EngineT& e, int32_t slot, const std::string& sid, int32_t& pos, std::string& err) {
  { e.snapshot_slot(slot, sid, pos, err) } -> std::convertible_to<bool>;
  { e.rewind_slot(slot, sid, pos, err) } -> std::convertible_to<bool>;
};

template <typename E>
concept HasDory2SlotClone = requires(E& e, int32_t src, int32_t dst, std::string& err) {
  { e.clone_slot_prefix(src, dst, err) } -> std::convertible_to<bool>;
};

// ---------------------------------------------------------------------------
// Clean-Room POSIX HTTP Client Worker Pool (zero external dependencies)
// ---------------------------------------------------------------------------
class Dory2HttpThreadPool {
 public:
  explicit Dory2HttpThreadPool(
      size_t num_threads,
      std::function<void(int)> handle_client_fd,
      size_t max_queue = 2048)
      : handle_client_(std::move(handle_client_fd)),
        max_queue_(std::max<size_t>(16u, max_queue)) {
    const size_t n = std::max<size_t>(1u, num_threads);
    workers_.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      workers_.emplace_back([this]() { worker_loop(); });
    }
  }

  ~Dory2HttpThreadPool() { stop(); }

  Dory2HttpThreadPool(const Dory2HttpThreadPool&) = delete;
  Dory2HttpThreadPool& operator=(const Dory2HttpThreadPool&) = delete;

  [[nodiscard]] bool enqueue(int client_fd) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopped_ || queue_.size() >= max_queue_) return false;
      queue_.push_back(client_fd);
    }
    cv_.notify_one();
    return true;
  }

  [[nodiscard]] size_t thread_count() const noexcept {
    return workers_.size();
  }

  void stop() {
    std::deque<int> leftover;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopped_) return;
      stopped_ = true;
    }
    cv_.notify_all();
    for (auto& w : workers_) {
      if (w.joinable()) w.join();
    }
    workers_.clear();
    {
      std::lock_guard<std::mutex> lk(mu_);
      leftover.swap(queue_);
    }
    for (int fd : leftover) {
      if (fd >= 0) ::close(fd);
    }
  }

 private:
  void worker_loop() {
    while (true) {
      int fd = -1;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() { return stopped_ || !queue_.empty(); });
        if (queue_.empty()) {
          if (stopped_) return;
          continue;
        }
        fd = queue_.front();
        queue_.pop_front();
      }
      if (fd >= 0 && handle_client_) {
        handle_client_(fd);
      } else if (fd >= 0) {
        ::close(fd);
      }
    }
  }

  std::function<void(int)> handle_client_;
  size_t max_queue_ = 2048;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<int> queue_;
  bool stopped_ = false;
  std::vector<std::thread> workers_;
};

// ---------------------------------------------------------------------------
// Micro-Batching GPU Score & Exclusive Stateful Scheduler
// ---------------------------------------------------------------------------
struct BatchSchedulerConfig {
  int32_t num_slots = 1;
  int32_t default_loops = 4;
  int64_t batch_wait_us = 1000;  // Coalesce window in microseconds (0 when num_slots == 1)
  PrefixCacheConfig prefix_cache{};
  std::function<void(int32_t)> on_slot_reaped{};  // Called after background TTL reap resets a slot
};

struct SchedulerStats {
  uint64_t prefix_hits = 0;
  uint64_t prefix_misses = 0;
  uint64_t prefix_tokens_saved = 0;
  uint32_t slots_busy = 0;
  uint32_t slots_total = 0;
  uint32_t cached_snapshots = 0;
  uint64_t batches_dispatched = 0;
  uint64_t total_batched_items = 0;
  double avg_batch_size = 0.0;
};

template <typename EngineT, typename TelemetryT, typename BatchPromptItemT>
class Dory2ScoreBatcher {
 public:
  struct ScoreRequest {
    std::vector<int32_t> prompt_ids{};
    std::vector<int32_t> option_token_ids{};
    int32_t loops = 4;
    bool compute_z3_full = false;
    bool return_hidden = false;
    bool allow_prefix_reuse = true;
    bool capture_l37_mean = false;
    size_t l37_pool_start = 0u;
    size_t l37_pool_end = 0u;
    uint64_t scope_id = 0;
    uint64_t scope_ns = 0;
    size_t hint_snapshot_at = 0;
    size_t max_prefix_match_len = 0;
    int32_t cache_ttl_s = 0;
    bool has_multimodal_scatter = false;
    std::vector<Dory2MediaSpanDigest> media_spans{};
    std::string tenant_scope{};
  };

  struct ScoreResponse {
    bool ok = false;
    int32_t slot = -1;
    int32_t pos = 0;
    int32_t loops = 4;
    bool prefix_hit = false;
    size_t matched_prefix_len = 0;
    TelemetryT telemetry{};
    std::string error;
  };

  Dory2ScoreBatcher(EngineT& engine, BatchSchedulerConfig cfg)
      : engine_(engine),
        cfg_(normalize_cfg(cfg)),
        prefix_cache_(cfg_.prefix_cache) {
    scheduler_thread_ = std::thread([this]() { scheduler_loop(); });
  }

  ~Dory2ScoreBatcher() { stop(); }

  Dory2ScoreBatcher(const Dory2ScoreBatcher&) = delete;
  Dory2ScoreBatcher& operator=(const Dory2ScoreBatcher&) = delete;

  [[nodiscard]] ScoreResponse submit_score(ScoreRequest req) {
    if (req.prompt_ids.empty()) {
      ScoreResponse r{};
      r.ok = false;
      r.error = "empty tokenized input for /v1/dory/score";
      return r;
    }
    if (req.loops < 1 || req.loops > 4) {
      req.loops = cfg_.default_loops;
    }

    auto task = std::make_shared<ScoreTask>();
    task->req = std::move(req);
    auto fut = task->promise.get_future();

    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopped_) {
        ScoreResponse r{};
        r.ok = false;
        r.error = "scheduler stopped";
        return r;
      }
      score_queue_.push_back(task);
    }
    cv_.notify_one();
    return fut.get();
  }

  // Enqueues a group of cacheable pure-text scoring items (e.g. a 2-pass contender duel
  // or 3-4 pass cyclic wave) directly onto score_queue_ under one lock WITHOUT taking
  // run_exclusive(). Concurrent tickets' duels coalesce into one packed score_batch_prompts
  // GPU wave and share warm templates via Step 1.5 GPU D2D fan-out.
  [[nodiscard]] std::vector<ScoreResponse> submit_score_group_concurrent(
      std::vector<ScoreRequest> reqs) {
    const size_t n = reqs.size();
    if (n == 0u) return {};
    if (n == 1u) return {submit_score(std::move(reqs[0]))};

    std::vector<std::future<ScoreResponse>> futs;
    futs.reserve(n);
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopped_) {
        std::vector<ScoreResponse> out(n);
        for (size_t i = 0u; i < n; ++i) {
          out[i].ok = false;
          out[i].loops = reqs[i].loops;
          out[i].error = "scheduler stopped";
        }
        return out;
      }
      for (auto& r : reqs) {
        if (r.loops < 1 || r.loops > 4) r.loops = cfg_.default_loops;
        auto task = std::make_shared<ScoreTask>();
        task->req = std::move(r);
        futs.push_back(task->promise.get_future());
        score_queue_.push_back(std::move(task));
      }
    }
    cv_.notify_one();

    std::vector<ScoreResponse> out;
    out.reserve(n);
    for (auto& f : futs) out.push_back(f.get());
    return out;
  }

  // Evaluates a group of pure-text scoring prompts sharing a common prefix (e.g.
  // multi-question /v1/decide or 5-attribute route_model) by prefilling the exact
  // longest common prefix ONCE into an anchor slot, cloning its KV+GDP state into
  // worker slots via GPU D2D clone_slot_prefix, and scoring all tails in packed
  // score_batch_prompts waves. Bit-exact with serial evaluation and safe for Q > num_slots.
  [[nodiscard]] std::vector<ScoreResponse> submit_shared_prefix_group(
      std::vector<ScoreRequest> reqs) {
    if (reqs.empty()) return {};
    if (reqs.size() == 1u) {
      return {submit_score(std::move(reqs[0]))};
    }

    for (auto& r : reqs) {
      if (r.loops < 1 || r.loops > 4) {
        r.loops = cfg_.default_loops;
      }
    }

    std::vector<ScoreResponse> out(reqs.size());
    const bool ran = run_exclusive([&](EngineT& /*eng*/, Dory2SlotPrefixCache& /*pc*/) {
      execute_shared_prefix_group(reqs, out);
    });
    if (!ran) {
      for (size_t i = 0u; i < out.size(); ++i) {
        out[i].ok = false;
        out[i].loops = reqs[i].loops;
        out[i].error = "scheduler stopped";
      }
    }
    return out;
  }

  // Serializes explicit stateful operations (/v1/dory/snapshot, /v1/dory/rewind,
  // stateful /v1/dory/score, /v1/chat/completions, /v1/dory/generate) onto the
  // dedicated GPU scheduler thread for zero races and 0.0-ULP determinism.
  [[nodiscard]] bool run_exclusive(
      std::function<void(EngineT&, Dory2SlotPrefixCache&)> fn) {
    auto task = std::make_shared<ExclusiveTask>();
    task->fn = std::move(fn);
    auto fut = task->promise.get_future();

    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopped_) return false;
      exclusive_queue_.push_back(task);
    }
    cv_.notify_one();
    fut.get();
    return true;
  }

  // Wipes all cached slots, snapshots, and recent prompt history belonging to an
  // ephemeral scope (e.g., on unauthenticated /v1/decide request exit) so GPU/Elastic
  // KV pages are immediately released and zero cross-caller data survives.
  void evict_scope(
      uint64_t scope_id,
      uint64_t scope_ns,
      std::function<void(int32_t)> on_slot_wiped = {}) {
    (void)run_exclusive([&](EngineT& eng, Dory2SlotPrefixCache& pc) {
      pc.evict_scope(scope_id, scope_ns, [&](int32_t slot) {
        std::string rerr;
        (void)eng.reset_slot(slot, rerr);
        if (on_slot_wiped) on_slot_wiped(slot);
      });
    });
  }

  [[nodiscard]] SchedulerStats stats() const {
    const auto pcs = prefix_cache_.stats();
    SchedulerStats st{};
    st.prefix_hits = pcs.prefix_hits;
    st.prefix_misses = pcs.prefix_misses;
    st.prefix_tokens_saved = pcs.prefix_tokens_saved;
    st.slots_busy = pcs.slots_busy;
    st.slots_total = pcs.slots_total;
    st.cached_snapshots = pcs.cached_snapshots;
    st.batches_dispatched = batches_dispatched_.load(std::memory_order_relaxed);
    st.total_batched_items = total_batched_items_.load(std::memory_order_relaxed);
    st.avg_batch_size = (st.batches_dispatched > 0u)
                            ? (static_cast<double>(st.total_batched_items) /
                               static_cast<double>(st.batches_dispatched))
                            : 0.0;
    return st;
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopped_) return;
      stopped_ = true;
    }
    cv_.notify_all();
    if (scheduler_thread_.joinable()) {
      scheduler_thread_.join();
    }
  }

 private:
  struct ScoreTask {
    ScoreRequest req;
    std::promise<ScoreResponse> promise;
  };

  struct ExclusiveTask {
    std::function<void(EngineT&, Dory2SlotPrefixCache&)> fn;
    std::promise<void> promise;
  };

  static BatchSchedulerConfig normalize_cfg(BatchSchedulerConfig cfg) {
    if (cfg.num_slots < 1) cfg.num_slots = 1;
    if (cfg.default_loops < 1 || cfg.default_loops > 4) cfg.default_loops = 4;
    if (cfg.batch_wait_us < 0) cfg.batch_wait_us = 0;
    if (cfg.num_slots == 1) cfg.batch_wait_us = 0;
    cfg.prefix_cache.num_slots = cfg.num_slots;
    return cfg;
  }

  void scheduler_loop() {
    const size_t max_batch = static_cast<size_t>(cfg_.num_slots);

    while (true) {
      std::vector<std::shared_ptr<ScoreTask>> score_batch;
      int32_t batch_loops = cfg_.default_loops;
      std::shared_ptr<ExclusiveTask> excl_task;

      {
        std::unique_lock<std::mutex> lk(mu_);
        const bool need_ttl_tick =
            cfg_.prefix_cache.default_ttl_s > 0 || prefix_cache_.has_active_ttl_entries();
        if (need_ttl_tick) {
          cv_.wait_for(lk, std::chrono::milliseconds(500), [this]() {
            return stopped_ || !score_queue_.empty() || !exclusive_queue_.empty();
          });
        } else {
          cv_.wait(lk, [this]() {
            return stopped_ || !score_queue_.empty() || !exclusive_queue_.empty();
          });
        }

        if (stopped_ && score_queue_.empty() && exclusive_queue_.empty()) {
          return;
        }

        // If score tasks arrived and we can coalesce more into one GPU batch,
        // wait up to batch_wait_us unless the batch is already full or an
        // exclusive request needs the GPU.
        if (!score_queue_.empty() &&
            score_queue_.size() < max_batch &&
            cfg_.batch_wait_us > 0 &&
            exclusive_queue_.empty() &&
            !stopped_) {
          const auto deadline =
              std::chrono::steady_clock::now() + std::chrono::microseconds(cfg_.batch_wait_us);
          cv_.wait_until(lk, deadline, [this, max_batch]() {
            return stopped_ ||
                   score_queue_.size() >= max_batch ||
                   !exclusive_queue_.empty();
          });
        }

        if (!score_queue_.empty()) {
          batch_loops = score_queue_.front()->req.loops;
          // Prefer last_batch_loops_ when queued (bounded streak to prevent starvation) so
          // K=2 and K=4 bursts don't ping-pong thrash loop-keyed prefix snapshots.
          if (last_batch_loops_ > 0 && same_loops_streak_ < 4 && batch_loops != last_batch_loops_) {
            for (const auto& cand : score_queue_) {
              if (cand->req.loops == last_batch_loops_) {
                batch_loops = last_batch_loops_;
                break;
              }
            }
          }
          same_loops_streak_ = (batch_loops == last_batch_loops_) ? (same_loops_streak_ + 1) : 1;
          last_batch_loops_ = batch_loops;
          score_batch.reserve(std::min(max_batch, score_queue_.size()));
          std::deque<std::shared_ptr<ScoreTask>> remaining;
          while (!score_queue_.empty()) {
            auto t = std::move(score_queue_.front());
            score_queue_.pop_front();
            if (score_batch.size() < max_batch && t->req.loops == batch_loops) {
              score_batch.push_back(std::move(t));
            } else {
              remaining.push_back(std::move(t));
            }
          }
          score_queue_.swap(remaining);
        } else if (!exclusive_queue_.empty()) {
          excl_task = std::move(exclusive_queue_.front());
          exclusive_queue_.pop_front();
        }
      }

      // Actively reap expired idle slots, GPU/RAM snapshots, Elastic KV pages, and recent
      // prompt history even when zero new requests arrive.
      reap_expired_idle_slots();

      if (!score_batch.empty()) {
        execute_score_batch(score_batch, batch_loops);
        // Fairly serve one waiting exclusive request after a score batch so
        // stateful / chat callers never starve under heavy /v1/dory/score load.
        std::shared_ptr<ExclusiveTask> fair_excl;
        {
          std::lock_guard<std::mutex> lk(mu_);
          if (!exclusive_queue_.empty()) {
            fair_excl = std::move(exclusive_queue_.front());
            exclusive_queue_.pop_front();
          }
        }
        if (fair_excl) {
          if (fair_excl->fn) fair_excl->fn(engine_, prefix_cache_);
          fair_excl->promise.set_value();
        }
      } else if (excl_task) {
        if (excl_task->fn) excl_task->fn(engine_, prefix_cache_);
        excl_task->promise.set_value();
      }
    }
  }

  void execute_score_batch(
      std::vector<std::shared_ptr<ScoreTask>>& batch,
      int32_t loops) {
    constexpr bool kHasSnaps = HasDory2Snapshots<EngineT>;
    const size_t n = batch.size();

    std::vector<PromptPlanInput> plan_inputs;
    plan_inputs.reserve(n);
    for (const auto& t : batch) {
      const bool unkeyed_mm = t->req.has_multimodal_scatter && t->req.media_spans.empty();
      const bool l37_blocks_reuse =
          t->req.capture_l37_mean && t->req.max_prefix_match_len == 0u;
      plan_inputs.push_back(PromptPlanInput{
          std::span<const int32_t>(t->req.prompt_ids),
          t->req.allow_prefix_reuse && !l37_blocks_reuse && !unkeyed_mm,
          t->req.has_multimodal_scatter,
          loops,
          std::span<const Dory2MediaSpanDigest>(t->req.media_spans),
          t->req.tenant_scope,
          t->req.scope_id,
          t->req.scope_ns,
          t->req.hint_snapshot_at,
          t->req.max_prefix_match_len,
          t->req.cache_ttl_s});
    }

    auto plans = prefix_cache_.plan_batch(plan_inputs, kHasSnaps);
    std::vector<bool> active(n, true);
    std::vector<size_t> cur_offset(n, 0);
    std::vector<std::string> item_err(n);

    // Step 1: Prepare each slot (reset or zero-KV-copy GDP rewind).
    for (size_t i = 0; i < n; ++i) {
      auto& p = plans[i];
      if (!p.acquired) {
        active[i] = false;
        item_err[i] = "no idle slot available";
        continue;
      }
      cur_offset[i] = p.delta_offset;

      std::string serr;
      if (p.needs_reset) {
        const bool ok = engine_.reset_slot(p.slot, serr);
        prefix_cache_.on_slot_reset(p.slot);
        if (!ok) {
          active[i] = false;
          item_err[i] = serr.empty() ? "reset_slot failed" : serr;
          if (p.should_save_snapshot) prefix_cache_.on_snapshot_aborted(p.save_snapshot_id);
          prefix_cache_.release_slot(p.slot);
        }
      } else if (p.needs_rewind) {
        bool rewound_ok = false;
        if constexpr (kHasSnaps) {
          int32_t rpos = 0;
          if (engine_.rewind_slot(p.slot, p.rewind_snapshot_id, rpos, serr) &&
              static_cast<size_t>(rpos) == p.matched_prefix_len) {
            prefix_cache_.on_slot_rewound(p.slot, static_cast<size_t>(rpos));
            rewound_ok = true;
          }
        }
        if (!rewound_ok) {
          // Graceful fallback: clean reset + full prefill guarantees 0 cross-tenant leak.
          std::string rerr;
          const bool rok = engine_.reset_slot(p.slot, rerr);
          prefix_cache_.on_slot_reset(p.slot);
          p.prefix_hit = false;
          p.matched_prefix_len = 0;
          cur_offset[i] = 0;
          if (!rok) {
            active[i] = false;
            item_err[i] = rerr.empty() ? "fallback reset_slot failed" : rerr;
            if (p.should_save_snapshot) prefix_cache_.on_snapshot_aborted(p.save_snapshot_id);
            prefix_cache_.release_slot(p.slot);
          }
        }
      }
    }

    // Step 1.5: Warm-prefix GPU D2D fan-out for same-batch misses sharing an identical
    // scoped prefix with an already-warm item positioned at cur_offset[j] > 0. Eliminates
    // C=16 thundering-herd misses when one slot holds the template snapshot and sisters
    // arrive concurrently.
    if constexpr (HasDory2SlotClone<EngineT>) {
      for (size_t i = 0; i < n; ++i) {
        if (!active[i] || cur_offset[i] > 0u || !plan_inputs[i].allow_prefix_reuse ||
            !plan_inputs[i].media_spans.empty()) {
          continue;
        }
        size_t max_usable =
            batch[i]->req.prompt_ids.size() > 1u ? (batch[i]->req.prompt_ids.size() - 1u) : 0u;
        if (plan_inputs[i].max_prefix_match_len > 0u) {
          max_usable = std::min(max_usable, plan_inputs[i].max_prefix_match_len);
        }
        size_t best_j = n;
        size_t best_len = 0u;
        for (size_t j = 0; j < n; ++j) {
          if (j == i || !active[j] || cur_offset[j] < cfg_.prefix_cache.min_prefix_tokens) {
            continue;
          }
          if (!plan_inputs[j].allow_prefix_reuse || !plan_inputs[j].media_spans.empty()) {
            continue;
          }
          if (plan_inputs[j].scope_id != plan_inputs[i].scope_id ||
              plan_inputs[j].scope_ns != plan_inputs[i].scope_ns ||
              plan_inputs[j].tenant_scope != plan_inputs[i].tenant_scope) {
            continue;
          }
          const size_t cand_len = cur_offset[j];
          if (cand_len > max_usable || cand_len <= best_len ||
              cand_len > batch[j]->req.prompt_ids.size()) {
            continue;
          }
          if (std::equal(batch[j]->req.prompt_ids.begin(),
                         batch[j]->req.prompt_ids.begin() + static_cast<std::ptrdiff_t>(cand_len),
                         batch[i]->req.prompt_ids.begin())) {
            best_j = j;
            best_len = cand_len;
          }
        }
        if (best_j < n) {
          std::string cerr;
          if (engine_.clone_slot_prefix(plans[best_j].slot, plans[i].slot, cerr)) {
            if (plans[i].should_save_snapshot && plans[i].save_snapshot_at <= best_len) {
              prefix_cache_.on_snapshot_aborted(plans[i].save_snapshot_id);
              plans[i].should_save_snapshot = false;
            }
            cur_offset[i] = best_len;
            plans[i].prefix_hit = true;
            plans[i].matched_prefix_len = best_len;
            prefix_cache_.note_clone_prefix_hit(best_len, /*replace_miss=*/true);
          }
        }
      }
    }

    // Step 2: Optional Phase A — batched prefill up to shared-prefix boundary + auto-snapshot,
    // coalescing cold-burst sisters with identical scoped [0..save_snapshot_at) onto 1 leader
    // prefill + GPU D2D clone_slot_prefix.
    if constexpr (kHasSnaps) {
      std::vector<size_t> phase_a_idx;
      std::vector<BatchPromptItemT> phase_a_items;
      std::vector<std::vector<size_t>> phase_a_followers;
      for (size_t i = 0; i < n; ++i) {
        auto& p = plans[i];
        if (!active[i] || !p.should_save_snapshot || p.save_snapshot_at <= cur_offset[i]) {
          continue;
        }
        if constexpr (HasDory2SlotClone<EngineT>) {
          if (cur_offset[i] == 0u && plan_inputs[i].allow_prefix_reuse &&
              plan_inputs[i].media_spans.empty()) {
            size_t coalesced_into = phase_a_idx.size();
            for (size_t k = 0; k < phase_a_idx.size(); ++k) {
              const size_t L = phase_a_idx[k];
              if (cur_offset[L] != 0u || !plan_inputs[L].allow_prefix_reuse ||
                  !plan_inputs[L].media_spans.empty()) {
                continue;
              }
              if (plans[L].save_snapshot_at != p.save_snapshot_at ||
                  plan_inputs[L].scope_id != plan_inputs[i].scope_id ||
                  plan_inputs[L].scope_ns != plan_inputs[i].scope_ns ||
                  plan_inputs[L].tenant_scope != plan_inputs[i].tenant_scope) {
                continue;
              }
              if (std::equal(batch[L]->req.prompt_ids.begin(),
                             batch[L]->req.prompt_ids.begin() +
                                 static_cast<std::ptrdiff_t>(p.save_snapshot_at),
                             batch[i]->req.prompt_ids.begin())) {
                coalesced_into = k;
                break;
              }
            }
            if (coalesced_into < phase_a_idx.size()) {
              prefix_cache_.on_snapshot_aborted(p.save_snapshot_id);
              p.should_save_snapshot = false;
              phase_a_followers[coalesced_into].push_back(i);
              continue;
            }
          }
        }
        phase_a_idx.push_back(i);
        phase_a_followers.emplace_back();
        BatchPromptItemT it{};
        it.slot = p.slot;
        it.tokens = std::span<const int32_t>(batch[i]->req.prompt_ids)
                        .subspan(cur_offset[i], p.save_snapshot_at - cur_offset[i]);
        it.option_token_ids = {};
        it.compute_z3_full = false;
        if constexpr (requires { it.return_hidden = false; }) {
          it.return_hidden = false;
        }
        phase_a_items.push_back(it);
      }

      if (!phase_a_items.empty()) {
        std::vector<TelemetryT> dummy_tel;
        std::string perr;
        if (engine_.score_batch_prompts(phase_a_items, loops, dummy_tel, perr)) {
          for (size_t k = 0; k < phase_a_idx.size(); ++k) {
            const size_t i = phase_a_idx[k];
            const auto& p = plans[i];
            int32_t spos = 0;
            std::string serr;
            if (engine_.snapshot_slot(p.slot, p.save_snapshot_id, spos, serr) &&
                static_cast<size_t>(spos) == p.save_snapshot_at) {
              prefix_cache_.on_snapshot_saved(
                  p.slot,
                  p.save_snapshot_id,
                  p.save_snapshot_at,
                  std::span<const int32_t>(batch[i]->req.prompt_ids).subspan(0, p.save_snapshot_at),
                  loops,
                  batch[i]->req.media_spans,
                  batch[i]->req.tenant_scope,
                  batch[i]->req.scope_id,
                  batch[i]->req.scope_ns,
                  batch[i]->req.cache_ttl_s);
            } else {
              prefix_cache_.on_snapshot_aborted(p.save_snapshot_id);
            }
            cur_offset[i] = p.save_snapshot_at;
            if constexpr (HasDory2SlotClone<EngineT>) {
              for (size_t f : phase_a_followers[k]) {
                std::string cerr;
                if (engine_.clone_slot_prefix(p.slot, plans[f].slot, cerr)) {
                  cur_offset[f] = p.save_snapshot_at;
                  plans[f].prefix_hit = true;
                  plans[f].matched_prefix_len = p.save_snapshot_at;
                  prefix_cache_.note_clone_prefix_hit(p.save_snapshot_at, /*replace_miss=*/true);
                }
              }
            }
          }
        } else {
          for (size_t i : phase_a_idx) {
            active[i] = false;
            item_err[i] = perr.empty() ? "shared-prefix phase-A prefill failed" : perr;
            prefix_cache_.on_snapshot_aborted(plans[i].save_snapshot_id);
            prefix_cache_.on_slot_reset(plans[i].slot);
            prefix_cache_.release_slot(plans[i].slot);
          }
        }
      }
    }

    // Step 3: Phase B — single batched score_batch_prompts call across all active items.
    std::vector<size_t> phase_b_idx;
    std::vector<BatchPromptItemT> phase_b_items;
    phase_b_idx.reserve(n);
    phase_b_items.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      if (!active[i]) continue;
      phase_b_idx.push_back(i);
      BatchPromptItemT it{};
      it.slot = plans[i].slot;
      it.tokens = std::span<const int32_t>(batch[i]->req.prompt_ids).subspan(cur_offset[i]);
      it.option_token_ids = std::span<const int32_t>(batch[i]->req.option_token_ids);
      it.compute_z3_full = batch[i]->req.compute_z3_full;
      if constexpr (requires { it.return_hidden = true; }) {
        it.return_hidden = batch[i]->req.return_hidden;
      }
      if constexpr (requires { it.capture_l37_mean = true; }) {
        it.capture_l37_mean = batch[i]->req.capture_l37_mean;
        const size_t off = cur_offset[i];
        it.l37_pool_start =
            (batch[i]->req.l37_pool_start >= off) ? (batch[i]->req.l37_pool_start - off) : 0u;
        it.l37_pool_end =
            (batch[i]->req.l37_pool_end >= off) ? (batch[i]->req.l37_pool_end - off) : 0u;
      }
      phase_b_items.push_back(it);
    }

    std::vector<TelemetryT> out_tel;
    std::string berr;
    bool batch_ok = false;
    if (!phase_b_items.empty()) {
      batch_ok = engine_.score_batch_prompts(phase_b_items, loops, out_tel, berr);
      if (batch_ok && out_tel.size() != phase_b_items.size()) {
        batch_ok = false;
        berr = "score_batch_prompts returned mismatched telemetry count";
      }
      batches_dispatched_.fetch_add(1u, std::memory_order_relaxed);
      total_batched_items_.fetch_add(
          static_cast<uint64_t>(phase_b_items.size()), std::memory_order_relaxed);
    }

    for (size_t k = 0; k < phase_b_idx.size(); ++k) {
      const size_t i = phase_b_idx[k];
      const int32_t slot = plans[i].slot;
      ScoreResponse resp{};
      resp.slot = slot;
      resp.loops = loops;
      resp.prefix_hit = plans[i].prefix_hit;
      resp.matched_prefix_len = plans[i].matched_prefix_len;
      if (batch_ok) {
        resp.pos = engine_.slot_pos(slot);
        resp.telemetry = std::move(out_tel[k]);
        resp.ok = true;
        const bool unkeyed_mm =
            batch[i]->req.has_multimodal_scatter && batch[i]->req.media_spans.empty();
        if (!batch[i]->req.allow_prefix_reuse) {
          std::string rerr;
          (void)engine_.reset_slot(slot, rerr);
          prefix_cache_.on_slot_reset(slot);
        } else if (unkeyed_mm) {
          prefix_cache_.invalidate_slot(slot);
        } else {
          prefix_cache_.on_slot_committed(
              slot, batch[i]->req.prompt_ids, loops, batch[i]->req.media_spans,
              batch[i]->req.tenant_scope, batch[i]->req.scope_id, batch[i]->req.scope_ns,
              batch[i]->req.cache_ttl_s);
        }
      } else {
        std::string rerr;
        (void)engine_.reset_slot(slot, rerr);
        prefix_cache_.on_slot_reset(slot);
        resp.ok = false;
        resp.error = berr.empty() ? "score_batch_prompts failed" : berr;
      }
      prefix_cache_.release_slot(slot);
      batch[i]->promise.set_value(std::move(resp));
    }

    for (size_t i = 0; i < n; ++i) {
      if (active[i]) continue;
      ScoreResponse resp{};
      resp.ok = false;
      resp.slot = plans[i].slot;
      resp.loops = loops;
      resp.error = item_err[i].empty() ? "score request failed" : item_err[i];
      batch[i]->promise.set_value(std::move(resp));
    }
  }

  void execute_score_group_fallback(
      const std::vector<ScoreRequest>& reqs,
      std::vector<ScoreResponse>& out) {
    const size_t n = reqs.size();
    const size_t max_batch = static_cast<size_t>(std::max<int32_t>(1, cfg_.num_slots));

    std::vector<size_t> valid_indices;
    valid_indices.reserve(n);
    for (size_t i = 0u; i < n; ++i) {
      if (reqs[i].prompt_ids.empty()) {
        out[i] = {};
        out[i].ok = false;
        out[i].loops = reqs[i].loops;
        out[i].error = "empty tokenized input for /v1/dory/score";
      } else {
        valid_indices.push_back(i);
      }
    }

    size_t cursor = 0u;
    while (cursor < valid_indices.size()) {
      const int32_t chunk_loops = reqs[valid_indices[cursor]].loops;
      std::vector<size_t> chunk_indices;
      std::vector<std::shared_ptr<ScoreTask>> chunk_tasks;
      std::vector<std::future<ScoreResponse>> chunk_futs;
      chunk_indices.reserve(max_batch);
      chunk_tasks.reserve(max_batch);
      chunk_futs.reserve(max_batch);

      while (cursor < valid_indices.size() && chunk_tasks.size() < max_batch &&
             reqs[valid_indices[cursor]].loops == chunk_loops) {
        const size_t idx = valid_indices[cursor++];
        auto t = std::make_shared<ScoreTask>();
        t->req = reqs[idx];
        chunk_futs.push_back(t->promise.get_future());
        chunk_tasks.push_back(std::move(t));
        chunk_indices.push_back(idx);
      }

      execute_score_batch(chunk_tasks, chunk_loops);
      for (size_t k = 0u; k < chunk_indices.size(); ++k) {
        out[chunk_indices[k]] = chunk_futs[k].get();
      }
    }
  }

  void execute_shared_prefix_group(
      const std::vector<ScoreRequest>& reqs,
      std::vector<ScoreResponse>& out) {
    constexpr bool kHasSnaps = HasDory2Snapshots<EngineT>;
    constexpr bool kHasClone = HasDory2SlotClone<EngineT>;
    const size_t q_count = reqs.size();

    bool any_empty = false;
    bool any_l37 = false;
    bool any_mm = false;
    bool all_same_loops = true;
    bool all_same_scope = true;
    bool allow_reuse = true;
    const int32_t group_loops = reqs[0].loops;
    const uint64_t group_scope_id = reqs[0].scope_id;
    const uint64_t group_scope_ns = reqs[0].scope_ns;
    const std::string& group_tenant_scope = reqs[0].tenant_scope;
    size_t min_len = std::numeric_limits<size_t>::max();
    for (const auto& r : reqs) {
      if (r.prompt_ids.empty()) any_empty = true;
      if (r.capture_l37_mean) any_l37 = true;
      if (r.has_multimodal_scatter || !r.media_spans.empty()) any_mm = true;
      if (r.loops != group_loops) all_same_loops = false;
      if (r.scope_id != group_scope_id || r.scope_ns != group_scope_ns ||
          r.tenant_scope != group_tenant_scope) {
        all_same_scope = false;
      }
      if (!r.allow_prefix_reuse) allow_reuse = false;
      min_len = std::min(min_len, r.prompt_ids.size());
    }

    size_t l_shared = 0u;
    if (!any_empty && min_len > 1u) {
      size_t lcp = reqs[0].prompt_ids.size();
      for (size_t i = 1u; i < q_count && lcp > 0u; ++i) {
        lcp = std::min(lcp, Dory2SlotPrefixCache::longest_common_prefix(
                                std::span<const int32_t>(reqs[0].prompt_ids).subspan(0u, lcp),
                                std::span<const int32_t>(reqs[i].prompt_ids)));
      }
      l_shared = std::min(lcp, min_len - 1u);
      // Guarantee tail length >= 16 tokens when min_len >= 48 so every tail stays on
      // the exact M >= 2 GEMM + T >= 16 FA2 path (0.0-ULP parity with full-prompt prefill).
      if (min_len >= 48u) {
        l_shared = std::min(l_shared, min_len - 16u);
      }
    }

    if constexpr (!kHasClone) {
      execute_score_group_fallback(reqs, out);
      return;
    } else {
      if (l_shared < 32u || cfg_.num_slots < 2 || any_empty || any_l37 || any_mm ||
          !all_same_loops || !all_same_scope) {
        execute_score_group_fallback(reqs, out);
        return;
      }

      auto fail_range = [&](size_t from_idx, const std::string& msg, int32_t touched_slot = -1) {
        for (size_t i = from_idx; i < q_count; ++i) {
          out[i] = {};
          out[i].ok = false;
          out[i].slot = (i == from_idx) ? touched_slot : -1;
          out[i].loops = group_loops;
          out[i].error = msg;
        }
      };

      const std::span<const int32_t> shared_prefix(reqs[0].prompt_ids.data(), l_shared);

      // Probe prefix cache up to exact boundary l_shared using an impossible sentinel token
      // at index l_shared so find_best_match_locked can match an exact-length l_shared slot
      // or snapshot without ever matching beyond l_shared.
      std::vector<int32_t> prefix_probe;
      prefix_probe.reserve(l_shared + 1u);
      prefix_probe.insert(prefix_probe.end(), shared_prefix.begin(), shared_prefix.end());
      prefix_probe.push_back(std::numeric_limits<int32_t>::min());

      auto anchor_plan = prefix_cache_.acquire_for_prompt(
          std::span<const int32_t>(prefix_probe),
          allow_reuse,
          kHasSnaps,
          group_loops,
          {},
          group_tenant_scope,
          group_scope_id,
          group_scope_ns);
      if (!anchor_plan.acquired) {
        fail_range(0u, "no idle slot available");
        return;
      }
      const int32_t anchor_slot = anchor_plan.slot;
      size_t anchor_offset = anchor_plan.delta_offset;
      size_t anchor_matched = anchor_plan.matched_prefix_len;
      bool anchor_hit = anchor_plan.prefix_hit;

      // Step 1: Prepare anchor slot (reset or rewind).
      {
        std::string serr;
        if (anchor_plan.needs_reset) {
          const bool ok = engine_.reset_slot(anchor_slot, serr);
          prefix_cache_.on_slot_reset(anchor_slot);
          if (!ok) {
            if (anchor_plan.should_save_snapshot) {
              prefix_cache_.on_snapshot_aborted(anchor_plan.save_snapshot_id);
            }
            prefix_cache_.release_slot(anchor_slot);
            fail_range(0u, serr.empty() ? "reset_slot failed" : serr);
            return;
          }
          anchor_offset = 0u;
          anchor_matched = 0u;
          anchor_hit = false;
        } else if (anchor_plan.needs_rewind) {
          bool rewound_ok = false;
          if constexpr (kHasSnaps) {
            int32_t rpos = 0;
            if (engine_.rewind_slot(anchor_slot, anchor_plan.rewind_snapshot_id, rpos, serr) &&
                static_cast<size_t>(rpos) == anchor_plan.matched_prefix_len) {
              prefix_cache_.on_slot_rewound(anchor_slot, static_cast<size_t>(rpos));
              rewound_ok = true;
            }
          }
          if (!rewound_ok) {
            std::string rerr;
            const bool rok = engine_.reset_slot(anchor_slot, rerr);
            prefix_cache_.on_slot_reset(anchor_slot);
            anchor_hit = false;
            anchor_matched = 0u;
            anchor_offset = 0u;
            if (!rok) {
              if (anchor_plan.should_save_snapshot) {
                prefix_cache_.on_snapshot_aborted(anchor_plan.save_snapshot_id);
              }
              prefix_cache_.release_slot(anchor_slot);
              fail_range(0u, rerr.empty() ? "fallback reset_slot failed" : rerr);
              return;
            }
          }
        }
      }

      // Step 2: Prefill the shared prefix [anchor_offset .. l_shared) ONCE into anchor_slot.
      // If the planner spotted an earlier cross-request shared boundary `mid_snap_at < l_shared`,
      // capture that snapshot first so future requests with a different state still hit it, then
      // finish prefilling to `l_shared` and capture a snapshot at `l_shared` for subsequent waves.
      bool mid_snap_done = false;
      if constexpr (kHasSnaps) {
        if (allow_reuse && anchor_plan.should_save_snapshot &&
            anchor_plan.save_snapshot_at > anchor_offset &&
            anchor_plan.save_snapshot_at < l_shared) {
          const size_t mid_at = anchor_plan.save_snapshot_at;
          BatchPromptItemT mid_item{};
          mid_item.slot = anchor_slot;
          mid_item.tokens = shared_prefix.subspan(anchor_offset, mid_at - anchor_offset);
          mid_item.option_token_ids = {};
          mid_item.compute_z3_full = false;
          if constexpr (requires { mid_item.return_hidden = false; }) {
            mid_item.return_hidden = false;
          }
          std::vector<TelemetryT> dummy_tel;
          std::string perr;
          if (!engine_.score_batch_prompts(
                  std::span<const BatchPromptItemT>(&mid_item, 1u), group_loops, dummy_tel, perr)) {
            prefix_cache_.on_snapshot_aborted(anchor_plan.save_snapshot_id);
            std::string rerr;
            (void)engine_.reset_slot(anchor_slot, rerr);
            prefix_cache_.on_slot_reset(anchor_slot);
            prefix_cache_.release_slot(anchor_slot);
            fail_range(0u, perr.empty() ? "shared-prefix anchor prefill failed" : perr, anchor_slot);
            return;
          }
          int32_t spos = 0;
          std::string serr;
          if (engine_.snapshot_slot(anchor_slot, anchor_plan.save_snapshot_id, spos, serr) &&
              static_cast<size_t>(spos) == mid_at) {
            prefix_cache_.on_snapshot_saved(
                anchor_slot,
                anchor_plan.save_snapshot_id,
                mid_at,
                shared_prefix.subspan(0u, mid_at),
                group_loops,
                {},
                group_tenant_scope,
                group_scope_id,
                group_scope_ns,
                reqs[0].cache_ttl_s);
          } else {
            prefix_cache_.on_snapshot_aborted(anchor_plan.save_snapshot_id);
          }
          anchor_offset = mid_at;
          mid_snap_done = true;
        }
      }

      if (anchor_offset < l_shared) {
        BatchPromptItemT pfx_item{};
        pfx_item.slot = anchor_slot;
        pfx_item.tokens = shared_prefix.subspan(anchor_offset);
        pfx_item.option_token_ids = {};
        pfx_item.compute_z3_full = false;
        if constexpr (requires { pfx_item.return_hidden = false; }) {
          pfx_item.return_hidden = false;
        }
        std::vector<TelemetryT> dummy_tel;
        std::string perr;
        if (!engine_.score_batch_prompts(
                std::span<const BatchPromptItemT>(&pfx_item, 1u), group_loops, dummy_tel, perr)) {
          if (anchor_plan.should_save_snapshot && !mid_snap_done) {
            prefix_cache_.on_snapshot_aborted(anchor_plan.save_snapshot_id);
          }
          std::string rerr;
          (void)engine_.reset_slot(anchor_slot, rerr);
          prefix_cache_.on_slot_reset(anchor_slot);
          prefix_cache_.release_slot(anchor_slot);
          fail_range(0u, perr.empty() ? "shared-prefix anchor prefill failed" : perr, anchor_slot);
          return;
        }
      }

      // Always capture an auto-snapshot at `l_shared` when reuse is enabled and no snapshot
      // already exists at `l_shared` on `anchor_slot` (so Wave-B / follow-up calls hit in <1 ms!).
      if constexpr (kHasSnaps) {
        std::string snap_id_at_l;
        if (anchor_plan.should_save_snapshot && !mid_snap_done) {
          snap_id_at_l = anchor_plan.save_snapshot_id;
        } else if (allow_reuse &&
                   !prefix_cache_.has_snapshot_at(
                       anchor_slot, l_shared, group_loops, group_scope_id, group_scope_ns)) {
          snap_id_at_l = prefix_cache_.reserve_snapshot_for_slot(anchor_slot, false);
        }
        if (!snap_id_at_l.empty()) {
          bool saved = false;
          if (allow_reuse) {
            int32_t spos = 0;
            std::string serr;
            if (engine_.snapshot_slot(anchor_slot, snap_id_at_l, spos, serr) &&
                static_cast<size_t>(spos) == l_shared) {
              prefix_cache_.on_snapshot_saved(
                  anchor_slot,
                  snap_id_at_l,
                  l_shared,
                  shared_prefix,
                  group_loops,
                  {},
                  group_tenant_scope,
                  group_scope_id,
                  group_scope_ns,
                  reqs[0].cache_ttl_s);
              saved = true;
            }
          }
          if (!saved) {
            prefix_cache_.on_snapshot_aborted(snap_id_at_l);
          }
        }
      } else if (anchor_plan.should_save_snapshot) {
        prefix_cache_.on_snapshot_aborted(anchor_plan.save_snapshot_id);
      }
      if (allow_reuse) {
        prefix_cache_.on_slot_committed(
            anchor_slot, shared_prefix, group_loops, {},
            group_tenant_scope, group_scope_id, group_scope_ns);
      }

      // Step 3: Acquire up to min(Q - 1, num_slots - 1) idle worker slots (respecting pinned slots)
      // without falsely incrementing prefix_misses_.
      const size_t want_workers =
          std::min<size_t>(q_count - 1u, static_cast<size_t>(cfg_.num_slots - 1));
      std::vector<int32_t> worker_slots;
      worker_slots.reserve(want_workers);
      for (size_t w = 0u; w < want_workers; ++w) {
        const int32_t wslot = prefix_cache_.acquire_idle_slot();
        if (wslot < 0) break;
        worker_slots.push_back(wslot);
      }

      // If all other slots are pinned so only anchor_slot is unpinned, run tail 0 on
      // anchor_slot and fall back cleanly for tails 1..Q-1.
      if (worker_slots.empty()) {
        BatchPromptItemT t0{};
        t0.slot = anchor_slot;
        t0.tokens = std::span<const int32_t>(reqs[0].prompt_ids).subspan(l_shared);
        t0.option_token_ids = std::span<const int32_t>(reqs[0].option_token_ids);
        t0.compute_z3_full = reqs[0].compute_z3_full;
        if constexpr (requires { t0.return_hidden = true; }) {
          t0.return_hidden = reqs[0].return_hidden;
        }
        std::vector<TelemetryT> out_tel;
        std::string berr;
        const bool ok0 = engine_.score_batch_prompts(
                             std::span<const BatchPromptItemT>(&t0, 1u), group_loops, out_tel, berr) &&
                         out_tel.size() == 1u;
        batches_dispatched_.fetch_add(1u, std::memory_order_relaxed);
        total_batched_items_.fetch_add(1u, std::memory_order_relaxed);
        out[0] = {};
        out[0].slot = anchor_slot;
        out[0].loops = group_loops;
        out[0].prefix_hit = anchor_hit;
        out[0].matched_prefix_len = anchor_matched;
        if (ok0) {
          out[0].ok = true;
          out[0].pos = engine_.slot_pos(anchor_slot);
          out[0].telemetry = std::move(out_tel[0]);
          if (allow_reuse) {
            prefix_cache_.on_slot_committed(
                anchor_slot, reqs[0].prompt_ids, group_loops, {},
                group_tenant_scope, group_scope_id, group_scope_ns);
          }
        } else {
          out[0].ok = false;
          out[0].error = berr.empty() ? "score_batch_prompts failed" : berr;
          std::string rerr;
          (void)engine_.reset_slot(anchor_slot, rerr);
          prefix_cache_.on_slot_reset(anchor_slot);
        }
        if (!allow_reuse) {
          std::string rerr;
          (void)engine_.reset_slot(anchor_slot, rerr);
          prefix_cache_.on_slot_reset(anchor_slot);
        }
        prefix_cache_.release_slot(anchor_slot);

        std::vector<ScoreRequest> rest_reqs(reqs.begin() + 1, reqs.end());
        std::vector<ScoreResponse> rest_out(rest_reqs.size());
        execute_score_group_fallback(rest_reqs, rest_out);
        for (size_t i = 0u; i < rest_out.size(); ++i) {
          out[i + 1u] = std::move(rest_out[i]);
        }
        return;
      }

      // Step 4: Wave loop over all Q tails.
      // Non-final waves keep anchor_slot untouched at pos == l_shared and fan out across
      // worker_slots; the final wave runs tail 0 directly on anchor_slot (0 copy) + remaining
      // tails cloned into worker_slots.
      const size_t w_workers = worker_slots.size();
      const size_t w_max = w_workers + 1u;
      std::vector<bool> worker_touched(w_workers, false);

      size_t next_idx = 0u;
      while (next_idx < q_count) {
        const size_t rem = q_count - next_idx;
        const bool is_final_wave = (rem <= w_max);
        const size_t wave_n = is_final_wave ? rem : w_workers;

        std::vector<size_t> wave_req_idx;
        std::vector<int32_t> wave_slots;
        std::vector<bool> wave_prefix_hit;
        std::vector<size_t> wave_matched_len;
        std::vector<BatchPromptItemT> wave_items;
        wave_req_idx.reserve(wave_n);
        wave_slots.reserve(wave_n);
        wave_prefix_hit.reserve(wave_n);
        wave_matched_len.reserve(wave_n);
        wave_items.reserve(wave_n);

        bool clone_ok = true;
        std::string cerr;
        for (size_t k = 0u; k < wave_n; ++k) {
          const size_t ridx = next_idx + k;
          int32_t target_slot = -1;
          bool p_hit = false;
          size_t m_len = 0u;

          if (is_final_wave && k == 0u) {
            target_slot = anchor_slot;
            p_hit = anchor_hit;
            m_len = anchor_matched;
          } else {
            const size_t wk = is_final_wave ? (k - 1u) : k;
            target_slot = worker_slots[wk];
            prefix_cache_.on_slot_reset(target_slot);
            if (!engine_.clone_slot_prefix(anchor_slot, target_slot, cerr)) {
              clone_ok = false;
              break;
            }
            worker_touched[wk] = true;
            prefix_cache_.note_clone_prefix_hit(l_shared);
            p_hit = true;
            m_len = l_shared;
          }

          BatchPromptItemT it{};
          it.slot = target_slot;
          it.tokens = std::span<const int32_t>(reqs[ridx].prompt_ids).subspan(l_shared);
          it.option_token_ids = std::span<const int32_t>(reqs[ridx].option_token_ids);
          it.compute_z3_full = reqs[ridx].compute_z3_full;
          if constexpr (requires { it.return_hidden = true; }) {
            it.return_hidden = reqs[ridx].return_hidden;
          }
          wave_req_idx.push_back(ridx);
          wave_slots.push_back(target_slot);
          wave_prefix_hit.push_back(p_hit);
          wave_matched_len.push_back(m_len);
          wave_items.push_back(it);
        }

        if (!clone_ok) {
          fail_range(next_idx, cerr.empty() ? "clone_slot_prefix failed" : cerr, anchor_slot);
          break;
        }

        std::vector<TelemetryT> out_tel;
        std::string berr;
        bool wave_ok = engine_.score_batch_prompts(wave_items, group_loops, out_tel, berr);
        if (wave_ok && out_tel.size() != wave_items.size()) {
          wave_ok = false;
          berr = "score_batch_prompts returned mismatched telemetry count";
        }
        batches_dispatched_.fetch_add(1u, std::memory_order_relaxed);
        total_batched_items_.fetch_add(
            static_cast<uint64_t>(wave_items.size()), std::memory_order_relaxed);

        if (!wave_ok) {
          for (int32_t s : wave_slots) {
            std::string rerr;
            (void)engine_.reset_slot(s, rerr);
            prefix_cache_.on_slot_reset(s);
          }
          fail_range(next_idx, berr.empty() ? "score_batch_prompts failed" : berr, anchor_slot);
          break;
        }

        for (size_t k = 0u; k < wave_n; ++k) {
          const size_t ridx = wave_req_idx[k];
          const int32_t s = wave_slots[k];
          ScoreResponse resp{};
          resp.ok = true;
          resp.slot = s;
          resp.pos = engine_.slot_pos(s);
          resp.loops = group_loops;
          resp.prefix_hit = wave_prefix_hit[k];
          resp.matched_prefix_len = wave_matched_len[k];
          resp.telemetry = std::move(out_tel[k]);
          if (allow_reuse) {
            prefix_cache_.on_slot_committed(
                s, reqs[ridx].prompt_ids, group_loops, {},
                group_tenant_scope, group_scope_id, group_scope_ns,
                reqs[ridx].cache_ttl_s);
          }
          out[ridx] = std::move(resp);
        }
        next_idx += wave_n;
      }

      // Step 5: Privacy wipe (when allow_reuse == false) & guaranteed slot release.
      if (!allow_reuse) {
        std::string rerr;
        (void)engine_.reset_slot(anchor_slot, rerr);
        prefix_cache_.on_slot_reset(anchor_slot);
        for (size_t wk = 0u; wk < w_workers; ++wk) {
          if (worker_touched[wk]) {
            (void)engine_.reset_slot(worker_slots[wk], rerr);
            prefix_cache_.on_slot_reset(worker_slots[wk]);
          }
        }
      }
      prefix_cache_.release_slot(anchor_slot);
      for (int32_t wslot : worker_slots) {
        prefix_cache_.release_slot(wslot);
      }
    }
  }

  void reap_expired_idle_slots() {
    const auto expired = prefix_cache_.collect_expired_idle_slots(std::chrono::steady_clock::now());
    for (int32_t s : expired) {
      std::string rerr;
      (void)engine_.reset_slot(s, rerr);
      prefix_cache_.on_slot_reset(s);
      if (cfg_.on_slot_reaped) {
        cfg_.on_slot_reaped(s);
      }
      prefix_cache_.release_slot(s);
    }
  }

  EngineT& engine_;
  BatchSchedulerConfig cfg_;
  Dory2SlotPrefixCache prefix_cache_;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<ScoreTask>> score_queue_;
  std::deque<std::shared_ptr<ExclusiveTask>> exclusive_queue_;
  bool stopped_ = false;
  std::thread scheduler_thread_;

  std::atomic<uint64_t> batches_dispatched_{0};
  std::atomic<uint64_t> total_batched_items_{0};
  int32_t last_batch_loops_ = 0;
  int32_t same_loops_streak_ = 0;
};

}  // namespace kps::serve::dory2
