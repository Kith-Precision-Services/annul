// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// How prompts share a pass: their bounds in attention, and who runs whom. No GPU needed.

#include "kps/keel/gemma4_packed_pass.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <memory>
#include <new>
#include <thread>

using namespace kps::keel::gemma4;
using namespace std::chrono_literals;

namespace {

// Every query's bounds, worked out word by word from what the model may read.
void test_no_row_reaches_another() {
  const std::vector<PackRowShape> rows{{1, 0}, {5, 2}, {7, 6}, {3, 0}, {64, 63}, {2, 1}};
  for (const int32_t window : {1, 4, 512}) {
    const PackPlan p = plan_pack(rows, window);
    assert(p.words == 5 * 16 + 64 && p.tail_words == 6 * 16);  // every row fills its last tile
    size_t w = 0u, t = 0u;
    uint32_t base = 0u;
    for (size_t r = 0u; r < rows.size(); ++r) {
      assert(p.base[r] == static_cast<int32_t>(base) && p.tail_base[r] == static_cast<int32_t>(t));
      const uint32_t end = base + static_cast<uint32_t>(rows[r].n_tokens);
      for (int32_t m = 0; m < rows[r].n_tokens; ++m, ++w) {
        const uint32_t own = base + static_cast<uint32_t>(m);
        const uint32_t near = own - static_cast<uint32_t>(std::min(m, window - 1));
        assert(p.pos[w] == m);
        assert(p.both_ways[w].first == base && p.both_ways[w].end == end);
        assert(p.window[w].first == near && p.window[w].end == own + 1u);
        if (m >= rows[r].tail_start) {
          assert(p.tail_pos[t] == m);
          assert(p.tail_full[t].first == base && p.tail_full[t].end == own + 1u);
          assert(p.tail_window[t].first == near && p.tail_window[t].end == own + 1u);
          ++t;
        }
      }
      // Up to the next tile lie words that read nothing.
      for (; w % 16u != 0u; ++w) assert(p.both_ways[w].first == p.both_ways[w].end && p.window[w].first == p.window[w].end);
      for (; t % 16u != 0u; ++t) assert(p.tail_full[t].first == p.tail_full[t].end && p.tail_window[t].first == p.tail_window[t].end);
      base = static_cast<uint32_t>(w);
    }
    assert(w == p.pos.size() && w == p.both_ways.size() && w == p.window.size());
    assert(t == p.tail_pos.size() && t == p.tail_full.size() && t == p.tail_window.size());
  }
  std::printf("[PASS] test_no_row_reaches_another\n");
}

struct Ticket {
  int32_t words = 0;
  bool done = false;
  int runs = 0;
  int pass = -1;
};

void test_a_lone_caller_waits_for_nothing() {
  PassGatherer<Ticket> g;
  std::mutex device;
  Ticket t{100};
  Ticket* one = &t;
  const auto t0 = std::chrono::steady_clock::now();
  g.submit(std::span<Ticket* const>(&one, 1u), device, 4096, 64u, [&](std::vector<Ticket*>& batch) {
    assert(batch.size() == 1u && batch[0] == &t);
    ++t.runs;
  });
  assert(t.done && t.runs == 1);
  // Nor for its own last question: a hundred in a row take no more than the passes themselves.
  for (int i = 0; i < 100; ++i) {
    t.done = false;
    g.submit(std::span<Ticket* const>(&one, 1u), device, 4096, 64u, [&](std::vector<Ticket*>& batch) {
      assert(batch.size() == 1u);
    });
  }
  assert(std::chrono::steady_clock::now() - t0 < 50ms);
  std::printf("[PASS] test_a_lone_caller_waits_for_nothing\n");
}

// Callers that arrive while a pass runs ride together in the next one, each exactly once, and no
// two passes ever hold the device at the same time.
void test_waiting_callers_share_the_next_pass() {
  constexpr int kCallers = 24;
  PassGatherer<Ticket> g;
  std::mutex device;
  std::vector<Ticket> tickets(kCallers + 1);
  for (auto& t : tickets) t.words = 100;
  std::atomic<int> passes{0}, inside{0};
  std::atomic<bool> first_runs{false}, release{false};
  auto run = [&](std::vector<Ticket*>& batch) {
    assert(inside.fetch_add(1) == 0);
    const int pass = passes.fetch_add(1);
    if (pass == 0) {
      first_runs = true;
      while (!release) std::this_thread::sleep_for(1ms);
    }
    for (Ticket* t : batch) {
      ++t->runs;
      t->pass = pass;
    }
    assert(inside.fetch_sub(1) == 1);
  };
  auto ask = [&](size_t i) {
    Ticket* one = &tickets[i];
    g.submit(std::span<Ticket* const>(&one, 1u), device, 1000, 64u, run);
  };
  std::vector<std::thread> callers;
  callers.emplace_back(ask, 0u);
  while (!first_runs) std::this_thread::sleep_for(1ms);
  for (size_t i = 1u; i <= kCallers; ++i) callers.emplace_back(ask, i);
  std::this_thread::sleep_for(100ms);
  release = true;
  for (auto& c : callers) c.join();
  std::vector<int> per_pass(static_cast<size_t>(passes.load()), 0);
  for (const auto& t : tickets) {
    assert(t.done && t.runs == 1);
    ++per_pass[static_cast<size_t>(t.pass)];
  }
  // 24 tickets of 100 words against a budget of 1,000: ten, ten, four.
  assert((per_pass == std::vector<int>{1, 10, 10, 4}));
  std::printf("[PASS] test_waiting_callers_share_the_next_pass\n");
}

// Callers that each ask their next question as soon as they have an answer stay in one pass.
void test_callers_that_return_stay_together() {
  constexpr int kCallers = 4, kRounds = 20;
  PassGatherer<Ticket> g(2s);  // far more than they need, so the outcome does not hang on the clock
  std::mutex device;
  std::atomic<int> passes{0};
  std::vector<std::thread> callers;
  for (int c = 0; c < kCallers; ++c) {
    callers.emplace_back([&] {
      for (int r = 0; r < kRounds; ++r) {
        Ticket t{100};
        Ticket* one = &t;
        g.submit(std::span<Ticket* const>(&one, 1u), device, 4096, 64u, [&](std::vector<Ticket*>&) {
          passes.fetch_add(1);
          std::this_thread::sleep_for(20ms);
        });
        std::this_thread::sleep_for(200us);
      }
    });
  }
  for (auto& c : callers) c.join();
  // They start one by one, so the first pass may leave without some; after that all ride together
  // until the first of them stops. Without the moment to return they split: about two a round.
  std::printf("  %d callers, %d rounds: %d passes\n", kCallers, kRounds, passes.load());
  assert(passes.load() <= kRounds + 2 * kCallers);
  std::printf("[PASS] test_callers_that_return_stay_together\n");
}

// A pass that throws ends for its own callers, and nobody who waits is left waiting.
void test_a_pass_that_throws_leaves_no_one_waiting() {
  constexpr int kCallers = 12;
  PassGatherer<Ticket> g;
  std::mutex device;
  std::atomic<int> passes{0}, thrown{0}, served{0};
  std::atomic<bool> first_runs{false}, release{false};
  auto ask = [&] {
    std::vector<Ticket> t(2);
    std::vector<Ticket*> mine;
    for (auto& x : t) {
      x.words = 100;
      mine.push_back(&x);
    }
    try {
      g.submit(mine, device, 300, 64u, [&](std::vector<Ticket*>&) {
        const int pass = passes.fetch_add(1);
        if (pass == 0) {
          first_runs = true;
          while (!release) std::this_thread::sleep_for(1ms);
        }
        if (pass % 3 == 0) throw std::bad_alloc();
      });
      served.fetch_add(1);
    } catch (const std::bad_alloc&) {
      thrown.fetch_add(1);
    }
  };
  std::vector<std::thread> callers;
  callers.emplace_back(ask);
  while (!first_runs) std::this_thread::sleep_for(1ms);
  for (int c = 1; c < kCallers; ++c) callers.emplace_back(ask);
  std::this_thread::sleep_for(50ms);
  release = true;
  for (auto& c : callers) c.join();  // hangs here if anyone is left waiting
  assert(thrown > 0 && served > 0 && thrown + served == kCallers);
  // And the gatherer still works.
  Ticket t{10};
  Ticket* one = &t;
  g.submit(std::span<Ticket* const>(&one, 1u), device, 300, 64u, [&](std::vector<Ticket*>& b) { assert(b.size() == 1u); });
  assert(t.done);
  std::printf("[PASS] test_a_pass_that_throws_leaves_no_one_waiting\n");
}

// The width that attention in tiles needs: by the tiles touched, not by the words read.
void test_widest_group() {
  const std::vector<KvSpan> spans = {{0u, 5u}, {3u, 16u}, {15u, 17u}, {15u, 17u}, {100u, 300u}, {40u, 41u}, {7u, 8u}};
  assert(widest_group(std::span(spans).first(2u), 2u) == 1u);   // words 0..15
  assert(widest_group(std::span(spans).first(4u), 2u) == 2u);   // words 15 and 16 lie in two tiles
  assert(widest_group(spans, 2u) == 17u);                       // from word 40 (tile 2) to 299 (tile 18)
  assert(widest_group(std::span(spans).last(1u), 2u) == 1u);    // a last group that is not full
  assert(widest_group(std::span(spans).first(4u), 1u) == 2u && widest_group({}, 2u) == 0u);
  std::printf("[PASS] test_widest_group\n");
}

// Prepared words of all callers together stay within the budget; a share larger than it goes alone.
void test_prepared_words_are_bounded() {
  WordBudget budget;
  std::atomic<int64_t> held{0}, most{0};
  std::vector<std::thread> callers;
  for (int c = 0; c < 16; ++c) {
    callers.emplace_back([&, c] {
      for (int r = 0; r < 30; ++r) {
        const int64_t words = (c == 0 && r % 10 == 0) ? 5000 : 100 + 50 * (c % 4);
        const WordBudget::Share share(budget, budget.place(), words, 1000);
        const int64_t now = held.fetch_add(words) + words;
        assert(now <= 1000 || now == 5000);
        int64_t seen = most.load();
        while (now > seen && !most.compare_exchange_weak(seen, now)) {}
        std::this_thread::sleep_for(100us);
        held.fetch_sub(words);
      }
    });
  }
  for (auto& c : callers) c.join();
  assert(held == 0 && most == 5000);
  std::printf("[PASS] test_prepared_words_are_bounded\n");
}

// The oldest call is served first, even when a younger one would fit now or came to the line before.
void test_the_oldest_call_prepares_first() {
  for (const int64_t young_words : {int64_t{100}, int64_t{900}}) {
    WordBudget budget;
    std::mutex mu;
    std::vector<char> order;
    auto take = [&](uint64_t place, int64_t words, char name) {
      const WordBudget::Share share(budget, place, words, 1000);
      std::lock_guard<std::mutex> lk(mu);
      order.push_back(name);
    };
    const uint64_t old_place = budget.place(), young_place = budget.place();
    std::thread old_call, young_call;
    {
      const WordBudget::Share full(budget, budget.place(), 900, 1000);
      // The old call's next share reaches the line first or last: its place decides, not that.
      if (young_words == 100) {
        old_call = std::thread(take, old_place, 900, 'o');
        std::this_thread::sleep_for(50ms);
        young_call = std::thread(take, young_place, young_words, 'y');
      } else {
        young_call = std::thread(take, young_place, young_words, 'y');
        std::this_thread::sleep_for(50ms);
        old_call = std::thread(take, old_place, 900, 'o');
      }
      std::this_thread::sleep_for(50ms);
      std::lock_guard<std::mutex> lk(mu);
      assert(order.empty());
    }
    old_call.join();
    young_call.join();
    assert((order == std::vector<char>{'o', 'y'}));
  }
  std::printf("[PASS] test_the_oldest_call_prepares_first\n");
}

// A long prompt is not overtaken for ever by short ones, and one call may bring many prompts.
void test_the_oldest_always_rides() {
  PassGatherer<Ticket> g;
  std::mutex device;
  std::vector<Ticket> t(5);
  t[0].words = 900;
  t[1].words = 950;
  t[2].words = 100;
  t[3].words = 5000;  // over the budget: alone, but not refused
  t[4].words = 60;
  std::vector<Ticket*> mine;
  for (auto& x : t) mine.push_back(&x);
  std::vector<std::vector<int32_t>> seen;
  g.submit(mine, device, 1000, 64u, [&](std::vector<Ticket*>& batch) {
    std::vector<int32_t> words;
    for (const Ticket* x : batch) words.push_back(x->words);
    seen.push_back(words);
  });
  assert((seen == std::vector<std::vector<int32_t>>{{900, 100}, {950}, {5000}, {60}}));
  for (const auto& x : t) assert(x.done);

  std::vector<Ticket> many(5);
  mine.clear();
  for (auto& x : many) mine.push_back(&x);
  std::vector<size_t> sizes;
  g.submit(mine, device, 1000, 2u, [&](std::vector<Ticket*>& batch) { sizes.push_back(batch.size()); });
  assert((sizes == std::vector<size_t>{2u, 2u, 1u}));
  std::printf("[PASS] test_the_oldest_always_rides\n");
}

}  // namespace

int main() {
  test_no_row_reaches_another();
  test_a_lone_caller_waits_for_nothing();
  test_waiting_callers_share_the_next_pass();
  test_callers_that_return_stay_together();
  test_the_oldest_always_rides();
  test_widest_group();
  test_a_pass_that_throws_leaves_no_one_waiting();
  test_prepared_words_are_bounded();
  test_the_oldest_call_prepares_first();
  std::printf("GEMMA4_PACKED_PASS_TEST_PASS\n");
  return 0;
}
