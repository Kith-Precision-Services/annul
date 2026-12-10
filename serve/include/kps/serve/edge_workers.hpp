// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
// KPS Serve — EdgeWorkerPool (Summit S2-c). Concurrent jobs under ServeSlotPool admit.
// S2-f-b: optional BatchPack mirror on acquire/release (packed continuous batch bookkeeping).
// Thread pool + slot acquire on submit / release after job. Zero llama.
#pragma once
#include "kps/serve/batch_pack.hpp"
#include "kps/serve/serve_slots.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <utility>
#include <vector>

namespace kps::serve {

struct EdgeJob {
  int slot_id{-1};
  std::function<void()> fn;
  std::function<void()> after_release;
};

// Owns worker threads; does not own ServeSlotPool / BatchPack (caller lifetime).
class EdgeWorkerPool {
 public:
  explicit EdgeWorkerPool(ServeSlotPool* slots, std::uint64_t n_workers = 4,
                          BatchPack* pack = nullptr);
  ~EdgeWorkerPool();

  EdgeWorkerPool(const EdgeWorkerPool&) = delete;
  EdgeWorkerPool& operator=(const EdgeWorkerPool&) = delete;

  // Acquire slot then enqueue. false if stopped or slots full (no slot held).
  // S2-f-f: tokens_queued bookkeeping on BatchPack when pack_ set (not metal pack).
  bool submit(std::function<void()> job, std::uint64_t tokens_queued = 0,
              std::function<void()> after_release = {});
  std::uint64_t worker_count() const;
  void close_admission();  // refuse new work; queued/running jobs still drain
  void join();             // wait for drained workers and release leftovers
  void stop();             // close_admission + join

 private:
  void worker_loop();
  void release_slot(int sid);

  ServeSlotPool* slots_;
  BatchPack* pack_;  // optional; nullptr = slots-only (S2-c/d/e)
  std::uint64_t n_workers_;
  std::vector<std::thread> workers_;
  std::queue<EdgeJob> jobs_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::atomic<bool> stopped_{false};
};

}  // namespace kps::serve
