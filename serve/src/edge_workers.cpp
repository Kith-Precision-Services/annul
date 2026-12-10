// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
// Summit S2-c — EdgeWorkerPool. Kindling draft released wrong slot (acquire+release);
// hand-fixed: submit stores slot_id, worker releases that id after job.
// S2-f-b: optional BatchPack admit/release mirrors slot lifecycle.
#include "kps/serve/edge_workers.hpp"

#include <utility>

namespace kps::serve {

EdgeWorkerPool::EdgeWorkerPool(ServeSlotPool* slots, std::uint64_t n_workers,
                               BatchPack* pack)
    : slots_(slots),
      pack_(pack),
      n_workers_(n_workers == 0 ? 1 : n_workers) {
  workers_.reserve(n_workers_);
  for (std::uint64_t i = 0; i < n_workers_; ++i) {
    workers_.emplace_back(&EdgeWorkerPool::worker_loop, this);
  }
}

EdgeWorkerPool::~EdgeWorkerPool() { stop(); }

void EdgeWorkerPool::release_slot(int sid) {
  if (sid < 0 || !slots_) return;
  const auto id = static_cast<std::uint64_t>(sid);
  if (pack_) (void)pack_->release(id);
  (void)slots_->release(id);
}

bool EdgeWorkerPool::submit(std::function<void()> job,
                            std::uint64_t tokens_queued,
                            std::function<void()> after_release) {
  if (!slots_ || !job) return false;
  if (stopped_.load(std::memory_order_acquire)) return false;

  const int sid = slots_->acquire();
  if (sid < 0) return false;
  if (pack_ && !pack_->admit(static_cast<std::uint64_t>(sid))) {
    // Pack full or already active — should not happen if capacities match.
    (void)slots_->release(static_cast<std::uint64_t>(sid));
    return false;
  }
  if (pack_ && tokens_queued > 0) {
    (void)pack_->queue_tokens(static_cast<std::uint64_t>(sid), tokens_queued);
  }

  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopped_.load(std::memory_order_acquire)) {
      release_slot(sid);
      return false;
    }
    try {
      jobs_.push(EdgeJob{sid, std::move(job), std::move(after_release)});
    } catch (...) {
      release_slot(sid);
      return false;
    }
  }
  cv_.notify_one();
  return true;
}

std::uint64_t EdgeWorkerPool::worker_count() const { return n_workers_; }

void EdgeWorkerPool::close_admission() {
  bool expected = false;
  (void)stopped_.compare_exchange_strong(expected, true);
  cv_.notify_all();
}

void EdgeWorkerPool::join() {
  for (auto& w : workers_) {
    if (w.joinable()) w.join();
  }
  workers_.clear();
  // Release any queued-but-not-run slots
  std::lock_guard<std::mutex> lock(mutex_);
  while (!jobs_.empty()) {
    EdgeJob j = std::move(jobs_.front());
    jobs_.pop();
    release_slot(j.slot_id);
  }
}

void EdgeWorkerPool::stop() {
  close_admission();
  join();
}

void EdgeWorkerPool::worker_loop() {
  while (true) {
    EdgeJob job;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [this] {
        return !jobs_.empty() || stopped_.load(std::memory_order_acquire);
      });
      if (jobs_.empty() && stopped_.load(std::memory_order_acquire)) {
        return;
      }
      if (jobs_.empty()) continue;
      job = std::move(jobs_.front());
      jobs_.pop();
    }

    if (job.fn) {
      try {
        job.fn();
      } catch (...) {
        // never leave slot held
      }
    }
    release_slot(job.slot_id);
    if (job.after_release) {
      try { job.after_release(); } catch (...) { /* slot is already released */ }
    }
  }
}

}  // namespace kps::serve
