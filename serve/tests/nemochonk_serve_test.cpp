// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The Nano serve's scheduler, driven whole over a tiny in-memory model: what a kept page answers.

#define main annul_nemochonk_serve_main
#include "../src/annul_nemochonk_serve.cpp"
#undef main

#include "../../keel/tests/box_memory_notes.hpp"
#include "../../keel/tests/nemochonk_tiny_gguf.hpp"
#include "../../keel/tests/on_its_own.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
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

void test_a_page_meets_only_its_owner(NanoScheduler& sched, SamplingParams sp) {
  const std::vector<int32_t> prompt{9, 33, 12, 47, 5, 21};
  auto hers = sp, his = sp;
  hers.scope_key = "her";
  his.scope_key = "him";
  const Answer first = ask(sched, prompt, hers);
  assert(first.cached == 0 && ask(sched, prompt, hers).cached == prompt.size());
  const Answer other = ask(sched, prompt, his);
  assert(other.cached == 0 && other.text == first.text && ask(sched, prompt, sp).cached == 0);  // nor who names nobody
  assert(ask(sched, prompt, hers).cached == prompt.size() && ask(sched, prompt, his).cached == prompt.size());
  std::printf("[PASS] the same words find a page only under the same owner\n");
}

void test_a_call_that_keeps_nothing(NanoScheduler& sched, SamplingParams sp) {
  const std::vector<int32_t> prompt{10, 34, 13, 48, 6, 22}, once{12, 35, 14, 49, 7, 23};
  sp.scope_key = "her";
  auto never = sp;
  never.cache_prompt = false;
  assert(ask(sched, prompt, sp).cached == 0);
  assert(ask(sched, prompt, never).cached == 0);            // it is read nothing, though her page is there
  assert(ask(sched, prompt, sp).cached == prompt.size());   // which stays
  const Answer a = ask(sched, once, never), b = ask(sched, once, never), after = ask(sched, once, sp);
  assert(a.cached == 0 && b.cached == 0 && after.cached == 0 && a.text == after.text);  // and nothing of it is left
  bool gone = false;
  auto hung_up = never;
  hung_up.max_tokens = 100;
  const std::vector<int32_t> cut{15, 36, 15, 50, 8, 24};
  const auto req = sched.submit(cut, hung_up, [&] { return std::exchange(gone, true); });
  {
    std::unique_lock<std::mutex> lk(req->mu);
    req->cv.wait(lk, [&] { return req->done || req->failed; });
  }
  assert(req->generated_tokens < 100 && ask(sched, cut, sp).cached == 0);
  std::printf("[PASS] a call that keeps nothing finds nothing and leaves nothing, answered or hung up\n");
}

// Less time than the serve allows: it goes when that is up, and before pages with more time left, however new it is.
void test_a_page_given_less_time(NanoScheduler& sched, const SamplingParams& sp, int32_t slots) {
  const std::vector<int32_t> his{16, 37, 16, 51}, hers{17, 38, 17, 52};
  auto brief = sp, short_one = sp;
  brief.cache_ttl_s = 1;
  short_one.cache_ttl_s = 60;
  for (int32_t i = 0; i < slots; ++i) (void)ask(sched, {18 + i, 1, 1, 1}, sp);  // no lane is empty
  assert(ask(sched, his, sp).cached == 0 && ask(sched, hers, brief).cached == 0 && ask(sched, hers, brief).cached == hers.size());
  std::this_thread::sleep_for(std::chrono::milliseconds(2200));
  assert(ask(sched, hers, short_one).cached == 0 && ask(sched, his, sp).cached == his.size());
  assert(ask(sched, hers, short_one).cached == hers.size());  // the newest page of all
  (void)ask(sched, {31, 1, 1, 1}, sp);
  assert(ask(sched, his, sp).cached == his.size() && ask(sched, hers, short_one).cached == 0);
  std::printf("[PASS] a page given less time goes when it is up, and before those with more\n");
}

// One owner, one opening, two kinds of time. His talk was kept with none given; others start from it and go on from the
// whole of it with half an hour. They neither take his page, nor shorten it, nor lengthen theirs by it.
void test_his_talk_outlives_those_who_start_from_it(NanoScheduler& sched, const SamplingParams& sp) {
  const auto later = [&](int32_t seconds) {
    sched.put_clock_forward_for_test(seconds);
    std::this_thread::sleep_for(std::chrono::milliseconds(700));
  };
  const auto and_more = [](std::vector<int32_t> p, std::initializer_list<int32_t> more) { return p.insert(p.end(), more), p; };
  const std::vector<int32_t> his{20, 39, 18, 53, 9, 25, 44, 12}, on = and_more(his, {41, 7}), hers = and_more(his, {3, 5, 8}), same_opening{20, 39, 18, 53, 1, 2};
  auto brief = sp;
  brief.cache_ttl_s = 1800;
  assert(ask(sched, his, sp).cached == 0);
  assert(ask(sched, same_opening, brief).cached == 0 && ask(sched, hers, brief).cached == 0);  // read anew: his page is not hers to go on in
  assert(ask(sched, hers, brief).cached == hers.size());                                       // she has a page of her own
  later(31 * 60);
  later(28 * 3600);
  assert(ask(sched, hers, brief).cached == 0);          // hers went after half an hour
  assert(ask(sched, on, sp).cached == his.size());      // his is whole, 28 and a half hours on
  // The other way round: who gives no time may go on in a page that had half an hour, and then it has the long time.
  later(30 * 3600);
  assert(ask(sched, hers, brief).cached == 0 && ask(sched, and_more(hers, {6}), sp).cached == hers.size());
  later(2 * 3600);
  assert(ask(sched, and_more(hers, {6}), sp).cached > 0);
  std::printf("[PASS] a talk outlives those who start from it with less time\n");
}

// Her page has a minute, and she is back within it, but another is being answered for longer than that.
void test_no_page_runs_out_while_its_caller_waits(NanoScheduler& sched, const SamplingParams& sp) {  // one at work at a time
  const std::vector<int32_t> hers{50, 11, 7, 29};
  auto brief = sp;
  brief.cache_ttl_s = 60;
  (void)ask(sched, hers, brief);
  auto at_length = sp;
  at_length.max_tokens = 1900;
  const auto busy = sched.submit({30, 1, 2, 3}, at_length, {});
  while (busy->generated_tokens == 0) std::this_thread::yield();
  const auto next = sched.submit(hers, brief, {});
  sched.put_clock_forward_for_test(61);
  const auto done = [](const std::shared_ptr<NanoRequest>& r) {
    std::unique_lock<std::mutex> lk(r->mu);
    r->cv.wait(lk, [&] { return r->done || r->failed; });
  };
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  const bool waited = !busy->done && next->generated_tokens == 0;
  // One who comes only now, after the time of her page: it is gone, though nobody may have looked since.
  done(next), done(busy);
  assert(waited && next->cached_tokens == hers.size());
  std::this_thread::sleep_for(std::chrono::milliseconds(50));  // by now the scheduler sleeps, and her call is what wakes it
  sched.put_clock_forward_for_test(61);
  assert(ask(sched, hers, brief).cached == 0);
  std::printf("[PASS] no page runs out while its caller waits\n");
}

// Another serve on the box, which holds a page for one more hour. Hers for half an hour goes first, then the other's, and
// hers for 29 hours last. While it is the other's turn she gives nothing, however short the box is.
void test_she_gives_in_her_turn(kps::keel::NemoChonkAqlEngine& engine, const kps::keel::TokenizerTable& tok, CliOptions opts, const SamplingParams& sp) {
  using namespace std::chrono_literals;
  constexpr uint64_t kTotal = 1ull << 30, kFloor = 64ull << 20, kPage = 1ull << 20;
  const std::string board = (std::filesystem::temp_directory_path() / ("nano-box." + std::to_string(::getpid()))).string();
  std::filesystem::remove_all(board);
  std::atomic<uint64_t> others{0};
  const auto left = [&] { return kTotal - others - kps::keel::box_test::idle_bytes(board); };
  const auto box = [&](const char* name) {
    return std::make_shared<kps::keel::BoxMemory>(kps::keel::BoxMemory::Options{
        .name = name, .floor_bytes = kFloor, .board = board, .read_memory = [&] { return kps::keel::HostMemory{kTotal, left()}; }});
  };
  const auto other = box("other");
  std::vector<kps::keel::BoxMemory::Walk> his{{std::chrono::steady_clock::now() + 1h, kPage}};
  int other_gave = 0;
  const auto live = [&](std::chrono::milliseconds t) {  // the other serve's turns
    for (const auto end = std::chrono::steady_clock::now() + t; std::chrono::steady_clock::now() < end; std::this_thread::sleep_for(5ms)) {
      if (other->must_give(his) >= 0) his.clear(), ++other_gave;
    }
  };
  {
    NanoScheduler sched(engine, tok, opts, box("nano"));
    const std::vector<int32_t> brief{33, 11, 7, 29, 14, 5, 42, 19}, kept{34, 12, 8, 30, 15, 6, 43, 20};
    auto half_an_hour = sp;
    half_an_hour.cache_ttl_s = 1800;
    assert(ask(sched, kept, sp).cached == 0 && ask(sched, brief, half_an_hour).cached == 0);
    live(1200ms);
    assert(kps::keel::box_test::idle_bytes(board) > kPage && other_gave == 0);  // all three are on the board, and nobody gives
    const auto short_by_a_little = [&] { others = 0; others = left() - kFloor + 1; };
    short_by_a_little();
    live(1500ms);
    assert(other_gave == 0 && left() >= kFloor);  // hers for half an hour went
    short_by_a_little();
    for (int i = 0; i < 20 && other_gave == 0; ++i) {
      std::this_thread::sleep_for(100ms);         // her turns alone, two seconds long: it is not hers to give
      if (i == 18) live(100ms);
    }
    assert(other_gave == 1 && left() >= kFloor);
    others = 0;
    assert(ask(sched, kept, sp).cached == kept.size() && ask(sched, brief, half_an_hour).cached == 0);
    live(700ms);
    others = kTotal - kps::keel::box_test::idle_bytes(board) - kPage;  // nothing older is left on the box
    live(1500ms);
    others = 0;
    assert(ask(sched, kept, sp).cached == 0);
  }
  std::filesystem::remove_all(board);
  std::printf("[PASS] what runs out first goes, whether she holds it or another serve on the box\n");
}

void test_the_fields_are_read_from_the_body() {
  const auto said = [](const std::string& fields, SamplingParams& sp) {
    kps::serve::RenderedPrompt prompt;
    std::string err;
    const std::string json = R"({"messages":[{"role":"user","content":"hi"}])" + fields + "}";
    return render_mistral5_request(json, 16, prompt, sp, err);
  };
  SamplingParams sp;
  assert(said("", sp) && sp.scope_key.empty() && sp.cache_prompt);
  assert(said(R"(,"scope_key":null,"cache_prompt":null)", sp) && sp.scope_key.empty() && sp.cache_prompt);
  assert(said(R"(,"scope_key":"ab","cache_prompt":false)", sp) && sp.scope_key == "ab" && !sp.cache_prompt);
  assert(said(R"(,"cache_ttl_s":1800)", sp) && sp.cache_ttl_s == 1800 && said("", sp) && sp.cache_ttl_s == 0);
  for (const char* wrong : {R"(,"cache_ttl_s":0)", R"(,"cache_ttl_s":-5)", R"(,"cache_ttl_s":"1800")", R"(,"cache_ttl_s":1.5)"}) assert(!said(wrong, sp));
  assert(!said(R"(,"scope_key":7)", sp) && !said(R"(,"cache_prompt":"false")", sp));
  std::printf("[PASS] scope_key, cache_prompt and cache_ttl_s are read from the body, and refused when they are neither\n");
}

// Three callers write at once, so each one's writing takes nearly as long as all of them together. A shared step whose
// time was divided among them would add up to no more than the clock shows.
void test_writing_time_is_the_callers_own_wait(NanoScheduler& sched, SamplingParams sp) {
  sp.max_tokens = 100;
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<decltype(sched.submit({}, sp, {}))> calls;
  for (int32_t i = 0; i < 3; ++i) calls.push_back(sched.submit({20 + i, 11, 7, 29}, sp, {}));
  double together = 0.0;
  for (const auto& c : calls) {
    std::unique_lock<std::mutex> lk(c->mu);
    c->cv.wait(lk, [&] { return c->done || c->failed; });
    assert(!c->failed && c->generated_tokens == 100);
    together += c->predicted_ms;
  }
  const double clock_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  assert(together > 1.5 * clock_ms && together < 3.0 * clock_ms);
  std::printf("[PASS] three callers at once: %.1f ms of writing each on average, %.1f ms by the clock\n", together / 3.0, clock_ms);
}

// An answer of one word that ends by itself: the step that ended it is counted.
void test_the_last_step_counts(
    kps::keel::NemoChonkAqlEngine& engine, const kps::keel::TokenizerTable& tok, const CliOptions& opts, const SamplingParams& sp) {
  auto start_clean = [&] { for (int32_t i = 0; i < engine.max_slots(); ++i) engine.reset_slot(i); };
  std::vector<int32_t> prompt{0, 11, 7, 29, 14, 5};
  auto ends = tok;
  {
    start_clean();
    NanoScheduler sched(engine, tok, opts);
    std::string words;
    do {
      ++prompt[0];
      words = ask(sched, prompt, sp).text;
    } while (words[1] == words[0]);  // its second word is made the end token, so the first must be another
    ends.eog_ids.insert(static_cast<uint64_t>(words[1] - '0'));
  }
  start_clean();
  NanoScheduler sched(engine, ends, opts);
  const auto req = sched.submit(prompt, sp, {});
  std::unique_lock<std::mutex> lk(req->mu);
  req->cv.wait(lk, [&] { return req->done || req->failed; });
  assert(!req->failed && req->finish_reason == "stop" && req->generated_tokens == 1);
  assert(req->predicted_ms > 0.01);  // a whole step, not the moment between two readings of the clock
  std::printf("[PASS] an answer of one word that ends by itself took %.3f ms\n", req->predicted_ms);
}

// However an answer ends, its page stays, and the next question reads only what is new.
void test_an_answer_that_ends_keeps_its_page(
    kps::keel::NemoChonkAqlEngine& engine, const kps::keel::TokenizerTable& tok, CliOptions opts) {
  enum End { kEndToken, kStopText, kToolCall, kLength, kHangUp };
  const char* const names[] = {"end token", "stop text", "tool call", "length", "caller hangs up"};
  std::vector<int> times(64);  // the word this model says most ends its answers, so that many do end
  {
    NanoScheduler sched(engine, tok, opts);
    SamplingParams sp{};
    sp.temperature = 1.0;
    sp.seeded = true;
    for (int32_t i = 0; i < 12; ++i) for (const char ch : ask(sched, {1 + i, 20, 11, 7, 29, 14}, sp).text) ++times[static_cast<size_t>(ch - '0')];
  }
  const auto last_word = static_cast<int32_t>(std::max_element(times.begin(), times.end()) - times.begin());
  auto ends = tok;
  ends.eog_ids.insert(static_cast<uint64_t>(last_word));
  auto tools = tok;
  for (uint64_t t = 2; t < 64; t += 5) tools.eog_ids.insert(t);
  for (size_t t = 4; t < 64; t += 5) tools.tokens[t] = "[TOOL_CALLS]f[ARGS]{}";
  for (const End end : {kEndToken, kStopText, kToolCall, kLength, kHangUp}) {
    int answers = 0, kept = 0, whole = 0;
    uint64_t guessed = 0;
    for (const int callers : {1, 3}) {
      for (const double temperature : {0.0, 1.0}) {
        for (const bool reuse : {false, true}) {
          for (int32_t i = 0; i < engine.max_slots(); ++i) engine.reset_slot(i);
          opts.ink_prompt_reuse = reuse;
          const auto& words = end == kEndToken ? ends : end == kToolCall ? tools : tok;
          NanoScheduler sched(engine, words, opts);
          const auto wait = [](const auto& req) {
            std::unique_lock<std::mutex> lk(req->mu);
            req->cv.wait(lk, [&] { return req->done || req->failed; });
            assert(!req->failed);
          };
          for (int32_t round = 0; round < 5; ++round) {
            std::vector<std::vector<int32_t>> prompts;
            std::vector<decltype(sched.submit({}, SamplingParams{}, {}))> calls;
            for (int32_t c = 0; c < callers; ++c) {
              SamplingParams sp{};
              sp.temperature = temperature;
              sp.seeded = true;
              sp.seed = static_cast<uint64_t>(100 * round + c + 1);
              sp.max_tokens = end == kLength ? 9 + round : 60;
              if (end == kStopText) sp.stop = {"3", "8", "=", "B", "G", "L", "Q", "V", "[", "`", "e", "j"};
              prompts.push_back({1 + round, 20 + c, 11, 7, 29, 14, 7, 29, 14, 7});
              std::function<bool()> gone;
              if (end == kHangUp) gone = [looks = std::make_shared<std::atomic<int>>(0), round] { return ++*looks > 4 + round; };
              calls.push_back(sched.submit(prompts.back(), sp, gone));
            }
            for (const auto& call : calls) wait(call);
            for (size_t c = 0; c < calls.size(); ++c) {
              const auto& call = calls[c];
              const char* const wanted = end == kToolCall ? "tool_calls" : end == kLength ? "length" : "stop";
              if (call->finish_reason != wanted) continue;
              ++answers;
              guessed += call->draft_accepted;
              auto next = prompts[c];
              for (const char ch : call->final_content) next.push_back(ch - '0');
              const size_t said = next.size();
              if (end == kEndToken) next.push_back(last_word);  // as a chat template writes it
              next.insert(next.end(), {8, 61});
              SamplingParams one{};
              one.temperature = 0.0;
              one.max_tokens = 1;
              const auto again = sched.submit(next, one, {});
              wait(again);
              kept += again->cached_tokens >= prompts[c].size();
              whole += again->cached_tokens + 1 >= said;  // the last word may not have been read yet
              assert(end != kEndToken || temperature == 0.0 || again->cached_tokens >= said);
            }
          }
        }
      }
    }
    std::printf("%-16s %3d answers, %3d found their page again, %3d of them with the whole answer; %llu guesses accepted\n", names[end],
                answers, kept, whole, static_cast<unsigned long long>(guessed));
    assert(answers > 40 && guessed > 0 && kept == answers);
  }
  std::printf("[PASS] an answer keeps its page, however it ends\n");
}

}  // namespace

int main() {
  test_the_fields_are_read_from_the_body();
  const char* hsaco = std::getenv("ANNUL_NEMOCHONK_TEST_HSACO");
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  if (!hsaco || hsaco[0] == '\0') {
    std::printf("[SKIP] ANNUL_NEMOCHONK_TEST_HSACO not set; skipping live GPU test\n");
    return 0;
  }
#endif
  const auto gguf = kps::keel::nemochonk_test::build_synthetic_nemochonk_gguf();
  kps::keel::NemoChonkInitOptions init{};
  init.max_ctx = 128;
  init.max_batch = 32;
  init.max_slots = 4;
  if (hsaco) init.hsaco_path = hsaco;
  const auto load = [&](kps::keel::NemoChonkAqlEngine& engine, const kps::keel::NemoChonkInitOptions& how) {
    std::string err;
    if (engine.init(how, err) && engine.load_model_from_memory({std::span<const uint8_t>(gguf.data(), gguf.size())}, err)) return;
    std::fprintf(stderr, "tiny model did not load: %s\n", err.c_str());
    std::exit(1);
  };
  const auto tok = letters();
  kps::keel::muse_test::on_its_own([&] {
    auto longer = init;
    longer.max_ctx = 2048;
    kps::keel::NemoChonkAqlEngine engine;
    load(engine, longer);
    CliOptions one_at_work{};
    one_at_work.ctx = longer.max_ctx;
    one_at_work.min_free_ram_mib = 0;
    one_at_work.max_active_decode = 1;
    NanoScheduler sched(engine, tok, one_at_work);
    SamplingParams greedy{};
    greedy.temperature = 0.0;
    test_no_page_runs_out_while_its_caller_waits(sched, greedy);
  });
  kps::keel::muse_test::on_its_own([&] {
    kps::keel::NemoChonkAqlEngine engine;
    load(engine, init);
    CliOptions opts{};
    opts.ctx = init.max_ctx;
    opts.min_free_ram_mib = 0;
    SamplingParams greedy{};
    greedy.temperature = 0.0;
    test_the_last_step_counts(engine, tok, opts, greedy);
    for (int32_t i = 0; i < init.max_slots; ++i) engine.reset_slot(i);
    NanoScheduler sched(engine, tok, opts);
    SamplingParams seeded{};
    seeded.temperature = 1.0;
    seeded.seeded = true;
    seeded.seed = 7;
    test_same_request_again(sched, greedy, 3, "greedy");
    test_same_request_again(sched, seeded, 4, "sampled, one seed");
    test_a_page_meets_only_its_owner(sched, greedy);
    test_a_call_that_keeps_nothing(sched, greedy);
    test_a_page_given_less_time(sched, greedy, init.max_slots);
    test_his_talk_outlives_those_who_start_from_it(sched, greedy);
    test_a_dropped_page_is_cold(sched, greedy, init.max_slots);
    test_writing_time_is_the_callers_own_wait(sched, greedy);
    test_writing_time_is_the_callers_own_wait(sched, seeded);
  });
  kps::keel::muse_test::on_its_own([&] {
    kps::keel::NemoChonkAqlEngine engine;
    load(engine, init);
    CliOptions opts{};
    opts.ctx = init.max_ctx;
    opts.min_free_ram_mib = 0;
    test_an_answer_that_ends_keeps_its_page(engine, tok, opts);
  });
  kps::keel::muse_test::on_its_own([&] {
    kps::keel::NemoChonkAqlEngine engine;
    load(engine, init);
    CliOptions opts{};
    opts.ctx = init.max_ctx;
    opts.min_free_ram_mib = 0;
    SamplingParams greedy{};
    greedy.temperature = 0.0;
    test_she_gives_in_her_turn(engine, tok, opts, greedy);
  });
  return kps::keel::muse_test::all_tests_ran();
}
