// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The Muse serve's scheduler, driven whole over a tiny in-memory model: whose page a request takes.

#define main annul_muse_serve_main
#include "../src/annul_muse_serve.cpp"
#undef main

#include "../../keel/tests/muse_tiny_model.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr int32_t kStart = 2;  // stands for <|start|>

// A page as the renderer lays it: the same 13-token system opening on every one, then each message, then the
// assistant's header.
std::vector<int32_t> page(const std::vector<std::vector<int32_t>>& messages) {
  std::vector<int32_t> t{1, kStart, 9, 5, 5, 5, 5, 5, 5, 5, 5, 5, 4};
  for (const auto& m : messages) {
    t.insert(t.end(), {kStart, 10});
    t.insert(t.end(), m.begin(), m.end());
    t.push_back(4);
  }
  t.insert(t.end(), {kStart, 11});
  return t;
}

std::vector<int32_t> words(size_t n, int32_t seed) {
  std::vector<int32_t> w(n);
  for (size_t i = 0; i < n; ++i) w[i] = 20 + static_cast<int32_t>((i * 7u + static_cast<size_t>(seed) * 13u) % 100u);
  return w;
}

// Tokens the request found warm.
int32_t ask(MuseScheduler& sched, const std::vector<int32_t>& prompt) {
  static uint64_t seq = 0;
  ParsedChatRequest req;
  req.max_tokens = 3;
  req.sampling.temperature = 0.0;
  auto job = std::make_shared<MuseJob>("t", ++seq, prompt, std::move(req), MuseToolConstraint{});
  job->first_message_end = first_message_end(job->ptoks, kStart, 2);
  sched.enqueue(job);
  std::unique_lock<std::mutex> lk(job->mu);
  job->cv.wait(lk, [&] { return job->finished; });
  assert(!job->failed);
  return job->cached_toks;
}

void test_a_warm_page_meets_strangers(MuseScheduler& sched) {
  const auto mine = page({words(1150, 1)});
  assert(mine.size() == 1168);
  assert(ask(sched, mine) == 0);
  assert(ask(sched, mine) == 1167);
  for (int32_t i = 0; i < 2; ++i) {
    const auto stranger = page({words(16, 50 + i)});
    assert(stranger.size() == 34);
    assert(ask(sched, stranger) == 0);  // an empty slot, and nothing copied for a template
  }
  assert(ask(sched, mine) == 1167);
  std::printf("[PASS] a 34-token stranger leaves an 1168-token page warm\n");
}

void test_what_continues_a_page(MuseScheduler& sched) {
  const auto ask_1 = words(200, 2), said = words(30, 3), ask_2 = words(80, 4);
  const auto turn_2 = page({ask_1, said, ask_2});
  const int32_t history = static_cast<int32_t>(page({ask_1, said}).size()) - 2;  // up to turn 2's own message
  ask(sched, turn_2);
  assert(ask(sched, turn_2) == static_cast<int32_t>(turn_2.size()) - 1);  // the same request again

  auto edited = ask_2;
  edited.back() = 121;
  assert(ask(sched, page({ask_1, said, edited})) >= history + 80);  // its last message edited at the end
  assert(ask(sched, page({ask_1, said, words(20, 5)})) >= history);  // and trimmed to another
  std::printf("[PASS] a repeat and an edited last message keep the page\n");
}

void test_a_full_seat_gives_its_oldest_page(MuseScheduler& sched, int32_t slots) {
  std::vector<std::vector<int32_t>> p;
  for (int32_t i = 0; i <= slots; ++i) p.push_back(page({words(300, 60 + i)}));
  for (int32_t i = 0; i < slots; ++i) assert(ask(sched, p[static_cast<size_t>(i)]) < 20);
  assert(ask(sched, p.back()) < 20);                                          // takes p[0]'s slot
  assert(ask(sched, p[1]) == static_cast<int32_t>(p[1].size()) - 1);
  assert(ask(sched, p[0]) < 20);
  std::printf("[PASS] a full seat gives its oldest page\n");
}

void test_the_renderer_names_the_first_message() {
  const auto starts = [](const char* json) {
    return parse_openai_chat_request(json, CliOptions{}).starts_through_first_message;
  };
  assert(starts(R"({"messages":[{"role":"user","content":"hi"}]})") == 2);
  assert(starts(R"({"messages":[{"role":"system","content":"s"},{"role":"user","content":"hi"},)"
                R"({"role":"assistant","content":"yes"},{"role":"user","content":"more"}]})") == 2);
  // A start token written inside a message is one to the tokenizer too.
  assert(starts(R"({"messages":[{"role":"system","content":"a <|start|> b"},{"role":"user","content":"hi"}]})") == 3);
  assert(first_message_end(page({words(5, 1), words(5, 2)}), kStart, 2) == 13 + 8);
  assert(first_message_end(page({words(5, 1)}), kStart, 2) == 13 + 8);
  std::printf("[PASS] the renderer names where the first message ends\n");
}

}  // namespace

int main() {
  test_the_renderer_names_the_first_message();
  const char* hsaco = std::getenv("ANNUL_MUSE_TEST_HSACO");
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  if (!hsaco || hsaco[0] == '\0') {
    std::printf("[SKIP] ANNUL_MUSE_TEST_HSACO not set; skipping live GPU test\n");
    return 0;
  }
#endif
  kps::keel::MuseGlimmerArchConfig arch;
  std::vector<uint8_t> blob;
  kps::keel::muse_test::build_synthetic_muse(arch, blob);
  kps::keel::MuseInitOptions init{};
  init.max_ctx = 2048;
  init.max_batch = 320;
  init.max_slots = 4;
  if (hsaco) init.hsaco_path = hsaco;
  const kps::keel::TokenizerTable tok{};
  CliOptions opts{};
  opts.ctx = init.max_ctx;
  opts.min_free_ram_mib = 0;
  const auto fresh_seat = [&](auto&& test) {
    std::string err;
    kps::keel::MuseGlimmerEngine engine;
    if (!engine.init(init, err) || !engine.load_from_memory(blob, arch, err)) {
      std::fprintf(stderr, "tiny model did not load: %s\n", err.c_str());
      std::exit(1);
    }
    MuseScheduler sched(engine, tok, opts);
    test(sched);
  };
  fresh_seat(test_a_warm_page_meets_strangers);
  fresh_seat(test_what_continues_a_page);
  fresh_seat([&](MuseScheduler& s) { test_a_full_seat_gives_its_oldest_page(s, init.max_slots); });
  return 0;
}
