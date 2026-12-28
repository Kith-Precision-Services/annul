// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Several prompts in one forward pass: how they lie in it, and who runs it.
//
// Rows are packed one behind the other, with no padding. A word keeps its place in its own
// prompt (RoPE), and every query names the first and the last+1 KV position it may read, so
// no row can see another. Nothing here touches a GPU.

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <set>
#include <span>
#include <vector>

namespace kps::keel::gemma4 {

// KV positions [first, end) of the packed plane. Matches the shader's uvec2.
struct KvSpan {
  uint32_t first = 0u;
  uint32_t end = 0u;
};
static_assert(sizeof(KvSpan) == 8u);

// Every prompt starts on a tile of 16 words, so that attention cuts it into the same tiles, and adds
// up in the same order, whoever else rides in the pass.
[[nodiscard]] constexpr int32_t whole_tiles(int32_t words) noexcept { return (words + 15) / 16 * 16; }

struct PackRowShape {
  int32_t n_tokens = 0;
  int32_t tail_start = 0;  // first word that runs through the upper layers
};

struct PackPlan {
  int32_t words = 0;
  int32_t tail_words = 0;
  std::vector<int32_t> base;       // per row: its first word in the pass
  std::vector<int32_t> tail_base;  // per row: its first word among the tails
  std::vector<int32_t> pos;        // per word: its place in its own prompt
  std::vector<int32_t> tail_pos;
  std::vector<KvSpan> both_ways;    // lower full layers: the whole row
  std::vector<KvSpan> window;       // lower sliding layers: this word and those just before it
  std::vector<KvSpan> tail_full;    // upper full layers: from the row's start to this word
  std::vector<KvSpan> tail_window;  // upper sliding layers
};

[[nodiscard]] inline PackPlan plan_pack(std::span<const PackRowShape> rows, int32_t sliding_window) {
  PackPlan p;
  p.base.reserve(rows.size());
  p.tail_base.reserve(rows.size());
  for (const auto& r : rows) {
    p.base.push_back(p.words);
    p.tail_base.push_back(p.tail_words);
    const auto first = static_cast<uint32_t>(p.words);
    const auto end = static_cast<uint32_t>(p.words + r.n_tokens);
    for (int32_t m = 0; m < r.n_tokens; ++m) {
      const uint32_t own_end = first + static_cast<uint32_t>(m) + 1u;
      const uint32_t near = first + static_cast<uint32_t>(std::max(0, m + 1 - sliding_window));
      p.pos.push_back(m);
      p.both_ways.push_back({first, end});
      p.window.push_back({near, own_end});
      if (m >= r.tail_start) {
        p.tail_pos.push_back(m);
        p.tail_full.push_back({first, own_end});
        p.tail_window.push_back({near, own_end});
      }
    }
    // Behind the prompt, up to its last tile: words that read nothing and that nobody reads.
    p.words += whole_tiles(r.n_tokens);
    p.tail_words += whole_tiles(r.n_tokens - r.tail_start);
    p.pos.resize(static_cast<size_t>(p.words), 0);
    p.tail_pos.resize(static_cast<size_t>(p.tail_words), 0);
    for (auto* spans : {&p.both_ways, &p.window}) spans->resize(static_cast<size_t>(p.words));
    for (auto* spans : {&p.tail_full, &p.tail_window}) spans->resize(static_cast<size_t>(p.tail_words));
  }
  return p;
}

// Attention in tiles works on groups of `per` neighbouring queries. The most 16-word tiles that any
// group of these queries reads, from the tile of its first word to that of its last.
[[nodiscard]] inline uint32_t widest_group(std::span<const KvSpan> spans, uint32_t per) {
  uint32_t widest = 0u;
  for (size_t g = 0u; g < spans.size(); g += per) {
    uint32_t first = UINT32_MAX, end = 0u;
    for (size_t i = g; i < std::min(spans.size(), g + per); ++i) {
      first = std::min(first, spans[i].first);
      end = std::max(end, spans[i].end);
    }
    if (first < end) widest = std::max(widest, (end + 15u) / 16u - first / 16u);
  }
  return widest;
}

// Words that callers may hold prepared at one time, given to the oldest call first. A call that
// needs several shares, one after the other, keeps its place for all of them, so later calls do not
// overtake it. A share larger than the whole budget is given when nobody else holds one.
class WordBudget {
 public:
  // The place of one call in the line.
  [[nodiscard]] uint64_t place() noexcept { return next_.fetch_add(1u, std::memory_order_relaxed); }

  class Share {
   public:
    Share(WordBudget& budget, uint64_t place, int64_t words, int64_t most) : budget_(budget), words_(words) {
      std::unique_lock<std::mutex> lk(budget_.mu_);
      const auto in_line = budget_.line_.insert(place);
      budget_.room_.wait(lk, [&] {
        return in_line == budget_.line_.begin() && (budget_.held_ == 0 || budget_.held_ + words_ <= most);
      });
      budget_.line_.erase(in_line);
      budget_.held_ += words_;
      lk.unlock();
      budget_.room_.notify_all();  // the next in line may fit as well
    }
    ~Share() {
      {
        std::lock_guard<std::mutex> lk(budget_.mu_);
        budget_.held_ -= words_;
      }
      budget_.room_.notify_all();
    }
    Share(const Share&) = delete;
    Share& operator=(const Share&) = delete;

   private:
    WordBudget& budget_;
    int64_t words_;
  };

 private:
  std::atomic<uint64_t> next_{0u};
  std::mutex mu_;
  std::condition_variable room_;
  std::multiset<uint64_t> line_;
  int64_t held_ = 0;
};

// Callers that wait for the same device share its next pass.
//
// Whoever finds the device free leads: it takes every ticket that waits, up to a budget of
// words, and runs them. A lone caller therefore leads at once.
// Callers that shared a pass tend to come back together with their next question. The leader gives
// them a moment to return, counted from the end of that pass, so that they do not split into one
// that runs and others that wait. After a pass of one there is nobody to wait for.
// A ticket has `int32_t words` and `bool done`.
template <class Ticket>
class PassGatherer {
 public:
  using Clock = std::chrono::steady_clock;
  // `back_within`: how long callers of the last pass have to return before the next one leaves.
  explicit PassGatherer(Clock::duration back_within = std::chrono::milliseconds(2))
      : back_within_(back_within) {}

  // Blocks until every ticket of `mine` has run. `run(batch)` is called with `device` held. The
  // oldest ticket always rides, so none starves. If `run` throws, its tickets count as done (they
  // carry no result), the next leader takes over, and the exception goes to this caller, whose
  // other tickets are withdrawn.
  template <class Run>
  void submit(std::span<Ticket* const> mine, std::mutex& device, int32_t max_words, size_t max_rows,
              Run&& run) {
    // All memory this needs is taken here, before anyone can depend on this caller.
    std::vector<Ticket*> batch;
    batch.reserve(max_rows);
    std::unique_lock<std::mutex> lk(mu_);
    waiting_.reserve(waiting_.size() + mine.size());
    waiting_.insert(waiting_.end(), mine.begin(), mine.end());
    if (gathering_) arrived_.notify_one();
    auto finished = [&] {
      return std::all_of(mine.begin(), mine.end(), [](const Ticket* t) { return t->done; });
    };
    while (!finished()) {
      if (led_) {
        turn_.wait(lk);
        continue;
      }
      led_ = true;
      batch.clear();
      lk.unlock();
      try {
        std::lock_guard<std::mutex> hold(device);
        lk.lock();
        gathering_ = true;
        arrived_.wait_until(lk, last_end_ + back_within_, [&] {
          return waiting_.size() >= last_rows_ || waiting_words() >= max_words;
        });
        gathering_ = false;
        take(batch, max_words, max_rows);
        lk.unlock();
        if (!batch.empty()) run(batch);
      } catch (...) {
        if (!lk.owns_lock()) lk.lock();
        gathering_ = false;
        end_turn(batch);
        std::erase_if(waiting_, [&](const Ticket* t) {
          return std::find(mine.begin(), mine.end(), t) != mine.end();
        });
        throw;
      }
      lk.lock();
      end_turn(batch);
    }
  }

 private:
  [[nodiscard]] int64_t waiting_words() const {
    int64_t words = 0;
    for (const Ticket* t : waiting_) words += t->words;
    return words;
  }

  void end_turn(const std::vector<Ticket*>& batch) noexcept {
    for (Ticket* t : batch) t->done = true;
    last_rows_ = batch.size();
    last_end_ = Clock::now();
    led_ = false;
    turn_.notify_all();
  }

  // Never allocates: `batch` has room for `max_rows`.
  void take(std::vector<Ticket*>& batch, int32_t max_words, size_t max_rows) noexcept {
    int32_t words = 0;
    std::erase_if(waiting_, [&](Ticket* t) {
      if (batch.size() == max_rows || (!batch.empty() && t->words > max_words - words)) return false;
      words += t->words;
      batch.push_back(t);
      return true;
    });
  }

  std::mutex mu_;
  std::condition_variable turn_;
  std::condition_variable arrived_;
  std::vector<Ticket*> waiting_;  // oldest first
  const Clock::duration back_within_;
  size_t last_rows_ = 1u;
  Clock::time_point last_end_{};
  bool led_ = false;
  bool gathering_ = false;
};

}  // namespace kps::keel::gemma4
