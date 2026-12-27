// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The Nano serve's scheduler, driven whole over a tiny in-memory model: what a kept page answers.

#define main annul_nemochonk_serve_main
#include "../src/annul_nemochonk_serve.cpp"
#undef main

#include "../../keel/tests/nemochonk_tiny_gguf.hpp"

#include <cassert>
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
  for (int32_t t = 0; t < 8; ++t) {
    std::vector<int32_t> prompt{first, t, 11, 7, 29, 14, 5};
    for (int32_t turn = 0; turn < 2; ++turn) {
      const auto req = answer_to(prompt);
      copied += req->reuse_accepted;
      const std::string text = req->final_reasoning + req->final_content;
      assert(text.size() >= 24);
      prompt.assign({first, 20 + t});
      for (char c : text.substr(text.size() - 24)) prompt.push_back(c - '0');
    }
  }
  assert(copied > 0);
  std::printf("[PASS] whole sampled answers keep the drafter's look-back (%llu words copied from prompts)\n",
              static_cast<unsigned long long>(copied));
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
  NanoScheduler sched(engine, tok, opts);

  SamplingParams greedy{};
  greedy.temperature = 0.0;
  SamplingParams seeded{};
  seeded.temperature = 1.0;
  seeded.seeded = true;
  seeded.seed = 7;
  test_same_request_again(sched, greedy, 3, "greedy");
  test_same_request_again(sched, seeded, 4, "sampled, one seed");
  test_a_dropped_page_is_cold(sched, greedy, init.max_slots);
  test_the_drafter_reads_a_sampled_prompt(sched, engine, seeded, 60);
  test_whole_answers_keep_the_lookback(sched, engine, seeded, 61);
  return 0;
}
