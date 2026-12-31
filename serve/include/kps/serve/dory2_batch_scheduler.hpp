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
    bool has_multimodal_scatter = false;
    std::vector<Dory2MediaSpanDigest> media_spans{};
    std::string scope_id{};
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
        cv_.wait(lk, [this]() {
          return stopped_ || !score_queue_.empty() || !exclusive_queue_.empty();
        });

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
      plan_inputs.push_back(PromptPlanInput{
          std::span<const int32_t>(t->req.prompt_ids),
          t->req.allow_prefix_reuse && !unkeyed_mm,
          t->req.has_multimodal_scatter,
          loops,
          std::span<const Dory2MediaSpanDigest>(t->req.media_spans),
          t->req.scope_id});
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

    // Step 2: Optional Phase A — batched prefill up to shared-prefix boundary + auto-snapshot.
    if constexpr (kHasSnaps) {
      std::vector<size_t> phase_a_idx;
      std::vector<BatchPromptItemT> phase_a_items;
      for (size_t i = 0; i < n; ++i) {
        const auto& p = plans[i];
        if (!active[i] || !p.should_save_snapshot || p.save_snapshot_at <= cur_offset[i]) {
          continue;
        }
        phase_a_idx.push_back(i);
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
          for (size_t i : phase_a_idx) {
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
                  batch[i]->req.scope_id);
            } else {
              prefix_cache_.on_snapshot_aborted(p.save_snapshot_id);
            }
            cur_offset[i] = p.save_snapshot_at;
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
        if (batch[i]->req.has_multimodal_scatter && batch[i]->req.media_spans.empty()) {
          prefix_cache_.invalidate_slot(slot);
        } else {
          prefix_cache_.on_slot_committed(
              slot, batch[i]->req.prompt_ids, loops, batch[i]->req.media_spans, batch[i]->req.scope_id);
        }
        resp.pos = engine_.slot_pos(slot);
        resp.telemetry = std::move(out_tel[k]);
        resp.ok = true;
      } else {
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
