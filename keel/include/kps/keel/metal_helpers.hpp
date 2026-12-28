// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Work the GPU hands to somebody else in the middle of a burst: the CPU's matrix units, the Neural
// Engine. The GPU raises a count when a job's inputs stand, goes on with what does not need the result,
// and waits for the helper's own count where it does.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "kps/keel/catalyst_metal_runtime.hpp"

namespace kps::keel {

// Z = W * X in 32-bit sums on the CPU's matrix units; W and X are halves, W is [rows][cols], X
// [cols][x_stride], Z [rows][z_stride].
bool cpu_matrix_product(const uint16_t* w, int32_t rows, int32_t cols, const uint16_t* x, size_t x_stride,
                        int32_t tokens, float* z, size_t z_stride, int32_t threads, std::string& err);

// One thread that does one kind of work, a job for each count, in order.
class MetalHelper {
 public:
  using Job = std::function<bool(std::string& err)>;

  ~MetalHelper() { stop(); }

  bool start(catalyst_metal::MetalDevice& dev, std::string& err) {
    if (thread_.joinable()) return true;
    if (!done_.init(dev, err)) return false;
    thread_ = std::thread([this] { loop(); });
    return true;
  }
  void stop() {
    if (!thread_.joinable()) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    thread_.join();
  }

  [[nodiscard]] const catalyst_metal::MetalSharedEvent& done() const noexcept { return done_; }

  // Job i starts when `ready` has come to first + i; then done() is raised to the same count, whether the
  // job went well or not, so that the GPU never waits for ever.
  void give(const catalyst_metal::MetalSharedEvent& ready, uint64_t first, std::vector<Job> jobs) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      ready_ = &ready;
      first_ = first;
      jobs_ = std::move(jobs);
      err_.clear();
      busy_ = true;
    }
    cancelled_.store(false);
    cv_.notify_all();
  }
  // The GPU will not raise the counts any more: skip what is left. The caller raises them instead.
  void cancel() noexcept { cancelled_.store(true); }
  // After the burst: false, and why, if a job failed.
  bool finish(std::string& err) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return !busy_; });
    if (err_.empty()) return true;
    err = err_;
    return false;
  }

 private:
  void loop() {
    const bool log = std::getenv("ANNUL_HELPER_LOG") != nullptr;
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
      cv_.wait(lk, [&] { return stop_ || busy_; });
      if (stop_) return;
      const auto* ready = ready_;
      const uint64_t first = first_;
      auto jobs = std::move(jobs_);
      lk.unlock();
      std::string err;
      for (size_t i = 0; i < jobs.size(); ++i) {
        std::string e;
        const auto t0 = std::chrono::steady_clock::now();
        const bool came = ready->wait_for(first + i, 60000u);
        const auto t1 = std::chrono::steady_clock::now();
        if (!came) e = "a helper waited a minute for its inputs";
        else if (!cancelled_.load() && err.empty()) jobs[i](e);
        if (log) {
          const auto t2 = std::chrono::steady_clock::now();
          std::fprintf(stderr, "[helper %p] job %zu waited %.2f ms worked %.2f ms\n", static_cast<void*>(this), i,
                       std::chrono::duration<double, std::milli>(t1 - t0).count(),
                       std::chrono::duration<double, std::milli>(t2 - t1).count());
        }
        if (err.empty()) err = e;
        done_.raise_to(first + i);
      }
      lk.lock();
      err_ = err;
      busy_ = false;
      cv_.notify_all();
    }
  }

  catalyst_metal::MetalSharedEvent done_;
  std::thread thread_;
  std::mutex mu_;
  std::condition_variable cv_;
  const catalyst_metal::MetalSharedEvent* ready_ = nullptr;
  uint64_t first_ = 0;
  std::vector<Job> jobs_;
  std::string err_;
  std::atomic<bool> cancelled_{false};
  bool busy_ = false, stop_ = false;
};

}  // namespace kps::keel
