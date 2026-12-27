// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The Nano serve's scheduler, driven whole over a tiny in-memory model: what a kept page answers.

#define main annul_nemochonk_serve_main
#include "../src/annul_nemochonk_serve.cpp"
#undef main

#include "../../keel/tests/nemochonk_tiny_gguf.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

kps::keel::TokenizerTable letters() {
  kps::keel::TokenizerTable tok;
  tok.loaded = true;
  tok.vocab = 64;
  for (int i = 0; i < 64; ++i) tok.tokens.push_back(std::string(1, static_cast<char>('0' + i)));
  return tok;
}

struct Answer {
  size_t cached{0};
  std::string text;
};

Answer ask(NanoScheduler& sched, const std::vector<int32_t>& prompt, SamplingParams sp) {
  sp.max_tokens = 12;
  const auto req = sched.submit(prompt, sp, {});
  std::unique_lock<std::mutex> lk(req->mu);
  req->cv.wait(lk, [&] { return req->done || req->failed; });
  assert(!req->failed);
  assert(req->generated_tokens == 12);
  return {req->cached_tokens, req->final_reasoning + req->final_content};
}

void test_same_request_again(NanoScheduler& sched, const SamplingParams& sp, int32_t first, const char* how) {
  const std::vector<int32_t> prompt{first, 11, 7, 29, 14, 5, 42, 19};
  const Answer cold = ask(sched, prompt, sp);
  assert(cold.cached == 0);
  for (int again = 0; again < 2; ++again) {
    const Answer warm = ask(sched, prompt, sp);
    assert(warm.cached == prompt.size());
    assert(!warm.text.empty() && warm.text == cold.text);
  }
  // The page still carries the next turn after it was sent again.
  std::vector<int32_t> next = prompt;
  next.insert(next.end(), {8, 61});
  assert(ask(sched, next, sp).cached == prompt.size());
  std::printf("[PASS] the same request again is answered from its kept page (%s)\n", how);
}

void test_a_dropped_page_is_cold(NanoScheduler& sched, const SamplingParams& sp, int32_t slots) {
  const std::vector<int32_t> prompt{50, 11, 7, 29};
  const Answer first = ask(sched, prompt, sp);
  assert(first.cached == 0);
  assert(ask(sched, prompt, sp).cached == prompt.size());
  for (int32_t i = 0; i < slots; ++i) assert(ask(sched, {51 + i, 2, 2, 2}, sp).cached == 0);
  const Answer after = ask(sched, prompt, sp);
  assert(after.cached == 0);
  assert(after.text == first.text);  // the slot it lands on holds nothing of the page before it
  std::printf("[PASS] a full pool drops the oldest page, and the slot starts clean\n");
}

// With sampling on, as every caller asks, the drafter still gets the prompt it drafts after.
void test_the_drafter_reads_a_sampled_prompt(
    NanoScheduler& sched, kps::keel::NemoChonkAqlEngine& engine, SamplingParams sp, int32_t first) {
  std::vector<int32_t> prompt{first};
  for (int32_t i = 1; i < 21; ++i) prompt.push_back((i * 13 + 5) % 60);
  sp.max_tokens = 1;
  const auto req = sched.submit(prompt, sp, {});
  {
    std::unique_lock<std::mutex> lk(req->mu);
    req->cv.wait(lk, [&] { return req->done || req->failed; });
  }
  assert(!req->failed);
  int32_t rows = -1;
  for (int32_t i = 0; i < engine.max_slots(); ++i) {
    if (engine.slot_pos(i) == static_cast<int32_t>(prompt.size())) rows = engine.mtp_lookback_rows(i);
  }
  assert(rows == static_cast<int32_t>(prompt.size()) - 1);
  std::printf("[PASS] a sampled request gives the drafter its prompt (%d rows, read in pieces)\n", rows);
}

// Answers with drafts and with words copied from the prompt: at their end the drafter still sees back to the start.
void test_whole_answers_keep_the_lookback(
    NanoScheduler& sched, kps::keel::NemoChonkAqlEngine& engine, SamplingParams sp, int32_t first) {
  auto answer_to = [&](const std::vector<int32_t>& prompt) {
    sp.max_tokens = 40;
    const auto req = sched.submit(prompt, sp, {});
    std::unique_lock<std::mutex> lk(req->mu);
    req->cv.wait(lk, [&] { return req->done || req->failed; });
    assert(!req->failed);
    int32_t longest = 0;
    for (int32_t i = 0; i < engine.max_slots(); ++i) {
      if (engine.slot_pos(i) > engine.slot_pos(longest)) longest = i;
    }
    assert(engine.slot_pos(longest) > static_cast<int32_t>(prompt.size()));
    assert(engine.mtp_lookback_rows(longest) == engine.slot_pos(longest) - 1);
    return req;
  };
  // Cold sampling makes so small a model repeat itself. Asked with the end of its own answer, it goes on
  // repeating, and those words stand in the prompt to be copied.
  sp.temperature = 0.02;
  uint64_t copied = 0;
  for (int32_t t = 0; t < 8 || (copied == 0 && t < 60); ++t) {
    std::vector<int32_t> prompt{first, t, 11, 7, 29, 14, 5};
    for (int32_t turn = 0; turn < 2; ++turn) {
      const auto req = answer_to(prompt);
      copied += req->reuse_accepted;
      const std::string text = req->final_reasoning + req->final_content;
      assert(text.size() >= 24);
      prompt.assign({first, (20 + t) % 60});
      for (char c : text.substr(text.size() - 24)) prompt.push_back(c - '0');
    }
  }
  assert(copied > 0);
  std::printf("[PASS] whole sampled answers keep the drafter's look-back (%llu words copied from prompts)\n",
              static_cast<unsigned long long>(copied));
}

// While a long prompt is read in pieces, a caller who writes gets his share of steps for each piece.
void test_reading_leaves_room_to_write(
    kps::keel::NemoChonkAqlEngine& engine, const kps::keel::TokenizerTable& tok, CliOptions opts, const SamplingParams& sp) {
  opts.mtp_depth = 0;  // one word a step, so that words count steps
  opts.ink_prompt_reuse = false;
  opts.prefill_chunk = 8;
  // The last round reads alone in pieces of 40, and in pieces of 8 because somebody writes.
  constexpr int32_t kPieces = 5;
  for (const int32_t round : {0, 1, 2}) {
    const int32_t share = round == 0 ? 1 : 4;
    for (int32_t i = 0; i < engine.max_slots(); ++i) engine.reset_slot(i);
    opts.write_steps_per_read = share;
    opts.prefill_chunk = round == 2 ? 8 * kPieces : 8;
    opts.prefill_chunk_shared = round == 2 ? 8 : 0;
    NanoScheduler sched(engine, tok, opts);
    SamplingParams writer_sp = sp, reader_sp = sp;
    writer_sp.max_tokens = 100;
    reader_sp.max_tokens = 1;
    const auto writer = sched.submit({5, 11, 7}, writer_sp, {});
    auto words = [&] { std::lock_guard<std::mutex> lk(writer->mu); return static_cast<int32_t>(writer->generated_tokens); };
    while (words() < 3) std::this_thread::yield();
    std::vector<int32_t> prompt;
    for (int32_t i = 0; i < 8 * kPieces; ++i) prompt.push_back((i * 13 + 5) % 60);
    const int32_t before = words();
    const auto reader = sched.submit(prompt, reader_sp, {});
    {
      std::unique_lock<std::mutex> lk(reader->mu);
      reader->cv.wait(lk, [&] { return reader->done || reader->failed; });
    }
    const int32_t during = words() - before;
    assert(!reader->failed && !writer->failed);
    std::printf("[INFO] %d steps a piece: %d words written while %d pieces were read\n", share, during, kPieces);
    assert(during >= share * (kPieces - 1));
    if (share == 1) assert(during < 4 * (kPieces - 1));  // so that the wish for 4 can fail
  }
  std::printf("[PASS] a caller who writes gets his share of steps while a prompt is read\n");
}

// Two long prompts are read at once (no speed is promised, so both are let in): the one that came first
// goes first, though the later one got the lower slot.
void test_prompts_are_read_in_the_order_they_came(
    kps::keel::NemoChonkAqlEngine& engine, const kps::keel::TokenizerTable& tok, CliOptions opts, const SamplingParams& sp) {
  opts.mtp_depth = 0;
  opts.ink_prompt_reuse = false;
  opts.prefill_chunk = 8;
  opts.min_slot_tps = 0.0;
  assert(engine.max_slots() >= 2);
  for (int32_t i = 0; i < engine.max_slots(); ++i) engine.reset_slot(i);
  NanoScheduler sched(engine, tok, opts);
  auto ask = [&](int32_t words, int32_t seed, int32_t answer) {
    std::vector<int32_t> t;
    for (int32_t i = 0; i < words; ++i) t.push_back((i * 13 + seed) % 60);
    SamplingParams p = sp;
    p.max_tokens = answer;
    return sched.submit(t, p, {});
  };
  auto wait = [](const std::shared_ptr<NanoRequest>& r) {
    std::unique_lock<std::mutex> lk(r->mu);
    r->cv.wait(lk, [&] { return r->done || r->failed; });
    assert(!r->failed);
  };
  // Every slot is taken; the first falls free while the earlier prompt is read in the last one.
  const auto brief = ask(8, 3, 1);
  std::vector<std::shared_ptr<NanoRequest>> writers;
  for (int32_t i = 2; i < engine.max_slots(); ++i) writers.push_back(ask(3, 20 + i, 100));
  const auto earlier = ask(96, 5, 1);
  wait(brief);
  const auto later = ask(96, 7, 1);
  wait(later);
  assert(earlier->done);
  for (const auto& w : writers) w->cancelled.store(true);
  std::printf("[PASS] prompts are read in the order they came\n");
}

// Word counts at each place of many sampled answers to one prompt.
constexpr int32_t kPlaces = 5;
using Counts = std::array<std::array<double, 64>, kPlaces>;

Counts sample_many(NanoScheduler& sched, SamplingParams sp, int32_t answers, uint64_t first_seed, uint64_t& accepted) {
  Counts n{};
  sp.max_tokens = kPlaces;
  for (int32_t a = 0; a < answers; ++a) {
    sp.seed = first_seed + static_cast<uint64_t>(a);
    const auto req = sched.submit({62, 11, 7, 29, 14, 5, 42, 19}, sp, {});
    std::unique_lock<std::mutex> lk(req->mu);
    req->cv.wait(lk, [&] { return req->done || req->failed; });
    assert(!req->failed);
    accepted += req->draft_accepted;
    const std::string text = req->final_reasoning + req->final_content;
    for (size_t i = 0; i < std::min<size_t>(text.size(), kPlaces); ++i) n[i][static_cast<size_t>(text[i] - '0')] += 1.0;
  }
  return n;
}

// Largest two-sample chi-square over the places, in standard deviations above its mean.
double worst_spread(const Counts& a, const Counts& b) {
  double worst = -1e9;
  for (int32_t i = 0; i < kPlaces; ++i) {
    double na = 0.0, nb = 0.0, chi = 0.0, bins = -1.0;
    for (size_t t = 0; t < 64; ++t) { na += a[i][t]; nb += b[i][t]; }
    for (size_t t = 0; t < 64; ++t) {
      const double sum = a[i][t] + b[i][t];
      if (sum <= 0.0) continue;
      const double d = a[i][t] * std::sqrt(nb / na) - b[i][t] * std::sqrt(na / nb);
      chi += d * d / sum;
      bins += 1.0;
    }
    worst = std::max(worst, (chi - bins) / std::sqrt(2.0 * bins));
  }
  return worst;
}

// Drafting changes the speed, never the words: with sampling on, every place keeps the model's own spread.
void test_drafts_keep_the_models_spread(
    kps::keel::NemoChonkAqlEngine& engine, const kps::keel::TokenizerTable& tok, CliOptions opts,
    const SamplingParams& sp, int32_t answers) {
  uint64_t accepted = 0, none = 0;
  auto sample = [&](int32_t depth, uint64_t first_seed, uint64_t& kept) {
    for (int32_t i = 0; i < engine.max_slots(); ++i) engine.reset_slot(i);
    opts.mtp_depth = depth;
    NanoScheduler sched(engine, tok, opts);
    return sample_many(sched, sp, answers, first_seed, kept);
  };
  const Counts plain = sample(0, 1u << 20, none);
  const Counts drafted = sample(4, 1u << 21, accepted);
  const Counts plain_again = sample(0, 1u << 22, none);
  assert(accepted > static_cast<uint64_t>(answers) / 20 && none == 0);
  const double noise = worst_spread(plain, plain_again);
  const double drafts = worst_spread(plain, drafted);
  assert(drafts < 5.0);
  std::printf("[PASS] sampled words keep the model's spread with drafts (%.1f sd, two plain runs %.1f sd; "
              "%d answers, %llu drafted words kept)\n",
              drafts, noise, answers, static_cast<unsigned long long>(accepted));
}

}  // namespace

int main() {
  const char* hsaco = std::getenv("ANNUL_NEMOCHONK_TEST_HSACO");
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  if (!hsaco || hsaco[0] == '\0') {
    std::printf("[SKIP] ANNUL_NEMOCHONK_TEST_HSACO not set; skipping live GPU test\n");
    return 0;
  }
#endif
  const auto gguf = kps::keel::nemochonk_test::build_synthetic_nemochonk_gguf();
  std::string err;
  kps::keel::NemoChonkAqlEngine engine;
  kps::keel::NemoChonkInitOptions init{};
  init.max_ctx = 128;
  init.max_batch = 32;
  init.max_slots = 4;
  init.warm_mtp_max_tokens = init.max_ctx;
  if (hsaco) init.hsaco_path = hsaco;
  if (!engine.init(init, err) ||
      !engine.load_model_from_memory({std::span<const uint8_t>(gguf.data(), gguf.size())}, err)) {
    std::fprintf(stderr, "tiny model did not load: %s\n", err.c_str());
    return 1;
  }
  const auto tok = letters();
  CliOptions opts{};
  opts.ctx = init.max_ctx;
  opts.min_free_ram_mib = 0;
  opts.prefill_chunk = 8;
  opts.ink_prompt_reuse = true;
  SamplingParams greedy{};
  greedy.temperature = 0.0;
  SamplingParams seeded{};
  seeded.temperature = 1.0;
  seeded.seeded = true;
  seeded.seed = 7;
  {
    NanoScheduler sched(engine, tok, opts);
    test_same_request_again(sched, greedy, 3, "greedy");
    test_same_request_again(sched, seeded, 4, "sampled, one seed");
    test_a_dropped_page_is_cold(sched, greedy, init.max_slots);
    test_the_drafter_reads_a_sampled_prompt(sched, engine, seeded, 60);
    test_whole_answers_keep_the_lookback(sched, engine, seeded, 61);
  }
  test_reading_leaves_room_to_write(engine, tok, opts, seeded);
  test_prompts_are_read_in_the_order_they_came(engine, tok, opts, seeded);
  test_drafts_keep_the_models_spread(engine, tok, opts, seeded, 1500);
  return 0;
}
