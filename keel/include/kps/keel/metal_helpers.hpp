// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Work the GPU hands to somebody else in the middle of a burst: the CPU's matrix units, the Neural
// Engine. The GPU raises a count when a job's inputs stand, goes on with what does not need the result,
// and waits for the helper's own count where it does.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

#include "kps/keel/catalyst_metal_runtime.hpp"

namespace kps::keel {

// Z = W * X in 32-bit sums on the CPU's matrix units; W and X are halves, W is [rows][cols], X
// [cols][x_stride], Z [rows][z_stride].
bool cpu_matrix_product(const uint16_t* w, int32_t rows, int32_t cols, const uint16_t* x, size_t x_stride,
                        int32_t tokens, float* z, size_t z_stride, int32_t threads, std::string& err);

// One thread that does one kind of work, job after job.
class MetalHelper {
 public:
  using Job = std::function<bool(std::string& err)>;

  ~MetalHelper() { stop(); }

  bool start(catalyst_metal::MetalDevice& dev, std::string& err) {
    if (thread_.joinable()) return true;
    if (!done_.init(dev, err)) return false;
    stop_ = false;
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

  // The job starts when `ready` has come to `count`; then done() is raised to the same count, whether the
  // job went well or not, so that the GPU never waits for ever. Counts grow from job to job.
  void post(const catalyst_metal::MetalSharedEvent& ready, uint64_t count, Job job) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      jobs_.push_back({&ready, count, std::move(job)});
    }
    cv_.notify_all();
  }
  // The GPU will not raise the counts any more: skip what is left. The caller raises them instead.
  void cancel() {
    std::lock_guard<std::mutex> lk(mu_);
    cancelled_ = true;
  }
  // After the burst: false, and why, if a job since the last call failed.
  bool finish(std::string& err) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return jobs_.empty() && !busy_; });
    cancelled_ = false;
    if (err_.empty()) return true;
    err = err_;
    err_.clear();
    return false;
  }

 private:
  struct Posted {
    const catalyst_metal::MetalSharedEvent* ready;
    uint64_t count;
    Job job;
  };

  void loop() {
    using Clock = std::chrono::steady_clock;
    const bool log = std::getenv("ANNUL_HELPER_LOG") != nullptr;
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
      const auto t0 = Clock::now();
      cv_.wait(lk, [&] { return stop_ || !jobs_.empty(); });
      if (jobs_.empty()) return;
      Posted p = std::move(jobs_.front());
      jobs_.pop_front();
      busy_ = true;
      lk.unlock();
      std::string e;
      if (!p.ready->wait_for(p.count, 60000u)) e = "a helper waited a minute for its inputs";
      const auto t1 = Clock::now();
      lk.lock();
      const bool skip = cancelled_ || !err_.empty() || !e.empty();
      lk.unlock();
      if (!skip && !p.job(e) && e.empty()) e = "a helper's job failed";
      done_.raise_to(p.count);
      if (log) {
        std::fprintf(stderr, "[helper %p] job %llu waited %.2f ms worked %.2f ms\n", static_cast<void*>(this),
                     static_cast<unsigned long long>(p.count), std::chrono::duration<double, std::milli>(t1 - t0).count(),
                     std::chrono::duration<double, std::milli>(Clock::now() - t1).count());
      }
      lk.lock();
      if (err_.empty()) err_ = e;
      busy_ = false;
      cv_.notify_all();
    }
  }

  catalyst_metal::MetalSharedEvent done_;
  std::thread thread_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Posted> jobs_;
  std::string err_;
  bool busy_ = false, stop_ = false, cancelled_ = false;
};

}  // namespace kps::keel
