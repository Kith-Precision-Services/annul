// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The Nano serve's scheduler, driven whole over a tiny in-memory model: what a kept page answers.

#define main annul_nemochonk_serve_main
#include "../src/annul_nemochonk_serve.cpp"
#undef main

#include "../../keel/tests/nemochonk_tiny_gguf.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>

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
  done(next), done(busy);
  assert(waited && next->cached_tokens == hers.size());
  std::printf("[PASS] no page runs out while its caller waits\n");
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

}  // namespace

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
      std::printf("[INFO] turn t=%d turn=%d reuse=%llu cached=%zu\n", t, turn, (unsigned long long)req->reuse_accepted, req->cached_tokens);
      copied += req->reuse_accepted;
      const std::string text = req->final_reasoning + req->final_content;
      assert(text.size() >= 24);
      prompt.assign({first, (20 + t) % 60});
      for (char c : text.substr(text.size() - 24)) prompt.push_back(c - '0');
    }
  }
  std::printf("[INFO] copied=%llu\n", (unsigned long long)copied);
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

// Kept walks on disk: a caller who returns is not read again. The tiny model's sparse limit is 8
// places, so a 21-token prompt crosses it; the draft block is on in one round and off in the next.
namespace {

std::filesystem::path kept_walks_dir(const char* name) {
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / ("annul-kept-walks-" + std::to_string(::getpid()) + "-" + name);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  return dir;
}

std::vector<std::filesystem::path> ncwk_files(const std::filesystem::path& dir) {
  std::vector<std::filesystem::path> out;
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) return out;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (entry.path().filename().string().ends_with(".ncwk")) out.push_back(entry.path());
  }
  return out;
}

bool wait_for_file(const std::filesystem::path& dir, int timeout_ms) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    if (!ncwk_files(dir).empty()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return !ncwk_files(dir).empty();
}

bool wait_for_kept_len(const std::filesystem::path& dir, uint64_t want, int timeout_ms) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    for (const auto& f : ncwk_files(dir)) {
      kps::serve::kept_walks_detail::Footer footer;
      if (kps::serve::kept_walks_detail::read_footer_at(f, footer) && footer.kept_len == want)
        return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return false;
}

void drop_pages(NanoScheduler& sched, kps::keel::NemoChonkAqlEngine& engine) {
  (void)engine;
  sched.drop_all_pages();
}

Answer ask_one(NanoScheduler& sched, const std::vector<int32_t>& prompt, SamplingParams sp,
               const std::string& owner) {
  sp.max_tokens = 1;
  sp.scope_key = owner;
  const auto req = sched.submit(prompt, sp, {});
  std::unique_lock<std::mutex> lk(req->mu);
  req->cv.wait(lk, [&] { return req->done || req->failed; });
  assert(!req->failed);
  assert(req->generated_tokens == 1);
  return {req->cached_tokens, req->final_reasoning + req->final_content};
}

std::array<uint8_t, 32> test_model_sha256() {
  std::array<uint8_t, 32> h{};
  for (size_t i = 0; i < h.size(); ++i) h[i] = static_cast<uint8_t>(i * 7 + 1);
  return h;
}

void test_kept_walks_round(kps::keel::NemoChonkAqlEngine& engine, const kps::keel::TokenizerTable& tok,
                           CliOptions opts, const SamplingParams& greedy, const char* name, int32_t mtp_depth) {
  opts.mtp_depth = mtp_depth;
  opts.ink_prompt_reuse = false;
  opts.slot_idle_ttl_s = 300;
  const std::filesystem::path dir = kept_walks_dir(name);
  opts.keep_walks_dir = dir.string();
  std::vector<int32_t> prompt;
  for (int32_t i = 0; i < 21; ++i) prompt.push_back((i * 13 + 5) % 60);  // past the sparse limit of 8
  {
    NanoScheduler sched(engine, tok, opts);
    sched.set_kept_walk_identity(test_model_sha256());
    const Answer first = ask_one(sched, prompt, greedy, "alice");
    assert(first.cached == 0);
    // The write runs on its own thread, after the answer: poll for it, and check its hands.
    assert(wait_for_file(dir, 10000));
    assert(ncwk_files(dir).size() == 1);
    struct stat dst {};
    assert(::stat(dir.c_str(), &dst) == 0 && (dst.st_mode & 0777) == 0700);
    const auto file = ncwk_files(dir).front();
    struct stat fst {};
    assert(::stat(file.c_str(), &fst) == 0 && (fst.st_mode & 0777) == 0600);
    std::vector<uint8_t> first_bytes;
    {
      std::ifstream in(file, std::ios::binary);
      first_bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    kps::serve::kept_walks_detail::Footer ff;
    kps::serve::kept_walks_detail::Tail ft;
    assert(kps::serve::kept_walks_detail::read_footer_at(file, ff));
    assert(kps::serve::kept_walks_detail::read_tail_at(file, ff, ft));
    const uint64_t first_kv_len = ft.kv_len;
    // The same prompt again, the page gone from memory: the scores are the same bits.
    drop_pages(sched, engine);
    const Answer again = ask_one(sched, prompt, greedy, "alice");
    assert(again.cached == prompt.size());
    assert(again.text == first.text);
    assert(wait_for_kept_len(dir, prompt.size(), 10000));  // the write lands before the page drops
    // The next turn: only the new tokens are read, and the file only grows by the turn.
  std::vector<int32_t> next = prompt;
  for (int32_t i = 0; i < 12; ++i) next.push_back((i * 29 + 3) % 60);  // crosses a chunk boundary
    drop_pages(sched, engine);
    const Answer grown = ask_one(sched, next, greedy, "alice");
    assert(grown.cached == prompt.size());
    assert(wait_for_kept_len(dir, next.size(), 10000));  // the grown write lands before the page drops
    drop_pages(sched, engine);
    // A cold read of the same prompt (a caller with no kept page) must give the same answer.
    const Answer cold = ask_one(sched, next, greedy, "carol");
    assert(cold.cached == 0 && cold.text == grown.text);
    assert(wait_for_kept_len(dir, next.size(), 10000));
    // One file per conversation, grown in place: alice's old file is gone, replaced by the longer one.
    std::filesystem::path grown_file;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (;;) {
      grown_file.clear();
      int alice_files = 0;
      for (const auto& f : ncwk_files(dir)) {
        kps::serve::kept_walks_detail::Footer footer;
        kps::serve::kept_walks_detail::Tail tail;
        if (!kps::serve::kept_walks_detail::read_footer_at(f, footer) ||
            !kps::serve::kept_walks_detail::read_tail_at(f, footer, tail) || tail.owner != "named:alice") {
          continue;
        }
        ++alice_files;
        if (footer.kept_len == next.size()) grown_file = f;
      }
      if (alice_files == 1 && !grown_file.empty()) break;
      assert(std::chrono::steady_clock::now() < deadline);
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    kps::serve::kept_walks_detail::Footer gf;
    kps::serve::kept_walks_detail::Tail gt;
    assert(kps::serve::kept_walks_detail::read_footer_at(grown_file, gf));
    assert(kps::serve::kept_walks_detail::read_tail_at(grown_file, gf, gt));
    assert(gt.kv_len > first_kv_len);
    {
      std::ifstream in(grown_file, std::ios::binary);
      std::vector<uint8_t> grown_bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
      assert(grown_bytes.size() > first_kv_len);
      assert(std::memcmp(grown_bytes.data(), first_bytes.data(), static_cast<size_t>(first_kv_len)) == 0);
    }
    // Another owner reads cold, though the tokens are the same.
    drop_pages(sched, engine);
    assert(ask_one(sched, next, greedy, "bob").cached == 0);
    // A changed byte is never believed.
    {
      std::fstream f(grown_file, std::ios::in | std::ios::out | std::ios::binary);
      f.seekp(static_cast<std::streamoff>(gt.kv_len / 2), std::ios::beg);
      f.put(static_cast<char>(0x5a));
    }
    drop_pages(sched, engine);
    assert(ask_one(sched, next, greedy, "alice").cached == 0);
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::printf("[PASS] a returning caller is not read again (mtp_depth=%d)\n", mtp_depth);
}

void test_kept_walks_store_rules() {
  const std::filesystem::path dir = kept_walks_dir("store");
  kps::serve::KeptWalkIdentity id{test_model_sha256(), "test settings", "alice"};
  kps::keel::NemoChonkAqlEngine::SlotPage page;
  page.cur_pos = 4;
  page.kv_bytes.assign(64, 0x11);
  const std::vector<int32_t> tokens{1, 2, 3, 4};
  std::string err;
  // A request that asks to keep nothing never touches the disk.
  {
    kps::serve::KeptWalkStore store(kps::serve::KeptWalkConfig{dir.string()});
    assert(!store.save(id, page, tokens, {}, 0, 0, /*keep=*/false, err));
    assert(!std::filesystem::exists(dir));
  }
  // Nothing is written while less than 20 GiB are free (here: never enough).
  {
    kps::serve::KeptWalkConfig cfg;
    cfg.dir = dir.string();
    cfg.min_free_bytes = UINT64_MAX;
    kps::serve::KeptWalkStore store(cfg);
    assert(!store.save(id, page, tokens, {}, 0, 0, /*keep=*/true, err));
    assert(ncwk_files(dir).empty());
  }
  // A write lands, and a page past its age limit is dropped first.
  {
    kps::serve::KeptWalkConfig cfg;
    cfg.dir = dir.string();
    cfg.ttl_s = 1;
    kps::serve::KeptWalkStore store(cfg);
    assert(store.save(id, page, tokens, {}, 0, 0, /*keep=*/true, err));
    assert(ncwk_files(dir).size() == 1);
    const auto file = ncwk_files(dir).front();
    struct timespec ts[2]{};
    ts[0].tv_sec = ts[1].tv_sec = std::time(nullptr) - 10;
    assert(::utimensat(AT_FDCWD, file.c_str(), ts, 0) == 0);
    store.enforce();
    assert(ncwk_files(dir).empty());
  }
  // Over budget, the oldest goes first.
  {
    kps::serve::KeptWalkConfig cfg;
    cfg.dir = dir.string();
    cfg.budget_gib = 1;
    kps::serve::KeptWalkStore store(cfg);
    assert(store.save(id, page, tokens, {}, 0, 0, /*keep=*/true, err));
    const std::filesystem::path big = std::filesystem::path(dir) / "oldest.ncwk";
    const int big_fd = ::open(big.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    assert(big_fd >= 0);
    assert(::ftruncate(big_fd, static_cast<off_t>((1ull << 30) + (1ull << 20))) == 0);
    assert(::close(big_fd) == 0);
    struct timespec ts[2]{};
    ts[0].tv_sec = ts[1].tv_sec = std::time(nullptr) - 100;
    assert(::utimensat(AT_FDCWD, big.c_str(), ts, 0) == 0);
    store.enforce();
    assert(!std::filesystem::exists(big));
    assert(ncwk_files(dir).size() == 1);
  }
  // The flags parse.
  {
    const char* argv[] = {"annul", "--model", "/tmp/model.gguf", "--keep-walks-dir", "/tmp/kept",
                          "--keep-walks-gib", "3", "--keep-walks-ttl-s", "60"};
    CliOptions o;
    std::string e;
    assert(parse_cli(9, const_cast<char**>(argv), o, e));
    assert(o.keep_walks_dir == "/tmp/kept" && o.keep_walks_gib == 3 && o.keep_walks_ttl_s == 60);
    const char* bad[] = {"annul", "--keep-walks-gib", "-1"};
    assert(!parse_cli(3, const_cast<char**>(bad), o, e) && !e.empty());
  }
  // A page written under another model or build is as if it did not exist.
  {
    kps::serve::KeptWalkStore store(kps::serve::KeptWalkConfig{dir.string()});
    assert(store.save(id, page, tokens, {}, 0, 0, /*keep=*/true, err));
    kps::serve::KeptWalkLoaded loaded;
    kps::serve::KeptWalkIdentity wrong_model = id;
    wrong_model.model_sha256[0] ^= 0x5a;
    assert(!store.find(wrong_model, tokens, 0, loaded, err));
    kps::serve::KeptWalkIdentity wrong_build = id;
    wrong_build.settings = "another build";
    assert(!store.find(wrong_build, tokens, 0, loaded, err));
    assert(store.find(id, tokens, 0, loaded, err));
    assert(loaded.tokens == tokens);
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::printf("[PASS] kept walks: keep-nothing, free space, age and budget rules\n");
}

// Scope, keep-nothing, the file's own end of life, and what a cut file is worth.
void test_kept_walks_scope_ttl_and_truncation(
    kps::keel::NemoChonkAqlEngine& engine, const kps::keel::TokenizerTable& tok, CliOptions opts,
    const SamplingParams& greedy) {
  opts.mtp_depth = 0;
  opts.ink_prompt_reuse = false;
  opts.slot_idle_ttl_s = 300;
  const std::filesystem::path dir = kept_walks_dir("scope");
  opts.keep_walks_dir = dir.string();
  std::vector<int32_t> prompt;
  for (int32_t i = 0; i < 21; ++i) prompt.push_back((i * 13 + 5) % 60);
  auto ask_scoped = [&](NanoScheduler& sched, const std::vector<int32_t>& p, const std::string& scope,
                        bool cache_prompt, int32_t ttl_s) {
    SamplingParams sp = greedy;
    sp.max_tokens = 1;
    sp.scope_key = scope;
    sp.cache_prompt = cache_prompt;
    sp.cache_ttl_s = ttl_s;
    const auto req = sched.submit(p, sp, {});
    std::unique_lock<std::mutex> lk(req->mu);
    req->cv.wait(lk, [&] { return req->done || req->failed; });
    assert(!req->failed);
    assert(req->generated_tokens == 1);
    return Answer{req->cached_tokens, req->final_reasoning + req->final_content};
  };
  {
    NanoScheduler sched(engine, tok, opts);
    sched.set_kept_walk_identity(test_model_sha256());
    // Another scope_key reads cold, and so does a caller who names none.
    const Answer first = ask_scoped(sched, prompt, "her", true, 0);
    assert(first.cached == 0);
    assert(wait_for_kept_len(dir, prompt.size(), 10000));
    drop_pages(sched, engine);
    assert(ask_scoped(sched, prompt, "him", true, 0).cached == 0);
    drop_pages(sched, engine);
    assert(ask_scoped(sched, prompt, "", true, 0).cached == 0);
    drop_pages(sched, engine);
    assert(ask_scoped(sched, prompt, "her", true, 0).cached == prompt.size());
    // cache_prompt false leaves no page and no file.
    const size_t before = ncwk_files(dir).size();
    assert(ask_scoped(sched, prompt, "her", false, 0).cached == 0);
    assert(ncwk_files(dir).size() == before);
    drop_pages(sched, engine);
    assert(ask_scoped(sched, prompt, "her", true, 0).cached == prompt.size());
    // A file past its own end of life is not read, and is deleted.
    drop_pages(sched, engine);
    assert(ask_scoped(sched, prompt, "short", true, 1).cached == 0);
    assert(wait_for_kept_len(dir, prompt.size(), 10000));
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    drop_pages(sched, engine);
    assert(ask_scoped(sched, prompt, "short", true, 1).cached == 0);
    assert(!ncwk_files(dir).empty());  // her file is still there; the short one is gone
    for (const auto& f : ncwk_files(dir)) {
      kps::serve::kept_walks_detail::Footer footer;
      kps::serve::kept_walks_detail::Tail tail;
      assert(kps::serve::kept_walks_detail::read_footer_at(f, footer));
      assert(kps::serve::kept_walks_detail::read_tail_at(f, footer, tail));
      assert(tail.owner != "named:short");
    }
    // A call that gives less time than the page still has reads anew; one that gives as much takes it over.
    drop_pages(sched, engine);
    assert(ask_scoped(sched, prompt, "long", true, 60).cached == 0);
    assert(wait_for_kept_len(dir, prompt.size(), 10000));
    drop_pages(sched, engine);
    assert(ask_scoped(sched, prompt, "long", true, 1).cached == 0);
    drop_pages(sched, engine);
    assert(ask_scoped(sched, prompt, "long", true, 60).cached == prompt.size());
    // A file cut short at any quarter is never believed.
    std::filesystem::path file;
    for (const auto& f : ncwk_files(dir)) {
      kps::serve::kept_walks_detail::Footer footer;
      kps::serve::kept_walks_detail::Tail tail;
      if (kps::serve::kept_walks_detail::read_footer_at(f, footer) &&
          kps::serve::kept_walks_detail::read_tail_at(f, footer, tail) && tail.owner == "named:long") {
        file = f;
      }
    }
    assert(!file.empty());
    std::vector<uint8_t> whole;
    {
      std::ifstream in(file, std::ios::binary);
      whole.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    for (const size_t quarter : {1u, 2u, 3u}) {
      assert(::truncate(file.c_str(), static_cast<off_t>(whole.size() * quarter / 4)) == 0);
      drop_pages(sched, engine);
      assert(ask_scoped(sched, prompt, "long", true, 60).cached == 0);
      // The cold answer writes a fresh file; let it land before cutting again.
      std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
    {
      std::ofstream out(file, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(whole.data()), static_cast<std::streamsize>(whole.size()));
    }
    drop_pages(sched, engine);
    assert(ask_scoped(sched, prompt, "long", true, 60).cached == prompt.size());
  }
  // A folder that cannot be made writes nothing, and the answer still comes.
  {
    const std::filesystem::path blocker = kept_walks_dir("blocker") / "blocker";
    {
      std::ofstream out(blocker);
      out << "not a folder";
    }
    CliOptions broken = opts;
    broken.keep_walks_dir = (blocker / "walks").string();
    NanoScheduler sched(engine, tok, broken);
    sched.set_kept_walk_identity(test_model_sha256());
    SamplingParams sp = greedy;
    sp.max_tokens = 1;
    sp.scope_key = "her";
    const auto req = sched.submit(prompt, sp, {});
    std::unique_lock<std::mutex> lk(req->mu);
    req->cv.wait(lk, [&] { return req->done || req->failed; });
    assert(!req->failed && req->generated_tokens == 1);
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::printf("[PASS] kept walks: another scope reads cold, cache_prompt false keeps nothing, expiry and cut files\n");
}

// Two callers who finish at the same moment each keep their own file and answer back.
void test_kept_walks_two_callers_at_once(kps::keel::NemoChonkAqlEngine& engine,
                                         const kps::keel::TokenizerTable& tok, CliOptions opts,
                                         const SamplingParams& greedy) {
  opts.mtp_depth = 0;
  opts.ink_prompt_reuse = false;
  opts.slot_idle_ttl_s = 300;
  const std::filesystem::path dir = kept_walks_dir("two");
  opts.keep_walks_dir = dir.string();
  {
    NanoScheduler sched(engine, tok, opts);
    sched.set_kept_walk_identity(test_model_sha256());
    auto ask = [&](const std::vector<int32_t>& prompt, const char* scope) {
      SamplingParams sp = greedy;
      sp.max_tokens = 1;
      sp.scope_key = scope;
      const auto req = sched.submit(prompt, sp, {});
      std::unique_lock<std::mutex> lk(req->mu);
      req->cv.wait(lk, [&] { return req->done || req->failed; });
      assert(!req->failed);
      return Answer{req->cached_tokens, req->final_reasoning + req->final_content};
    };
    std::vector<int32_t> p1, p2;
    for (int32_t i = 0; i < 21; ++i) {
      p1.push_back((i * 13 + 5) % 60);
      p2.push_back((i * 17 + 11) % 60);
    }
    Answer first1, first2;
    std::thread t1([&] { first1 = ask(p1, "one"); });
    std::thread t2([&] { first2 = ask(p2, "two"); });
    t1.join();
    t2.join();
    assert(first1.cached == 0 && first2.cached == 0);
    // Wait until both callers' files have landed before dropping the pages.
    {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
      for (;;) {
        int landed = 0;
        for (const auto& f : ncwk_files(dir)) {
          kps::serve::kept_walks_detail::Footer footer;
          if (kps::serve::kept_walks_detail::read_footer_at(f, footer) && footer.kept_len == 21) ++landed;
        }
        if (landed >= 2) break;
        assert(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
    }
    // Each gets its own file, and its own answer back.
    drop_pages(sched, engine);
    const Answer again1 = ask(p1, "one");
    drop_pages(sched, engine);
    const Answer again2 = ask(p2, "two");
    assert(again1.cached == 21 && again1.text == first1.text);
    assert(again2.cached == 21 && again2.text == first2.text);
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::printf("[PASS] two callers finishing together each keep their own walk\n");
}

// A page of many chunks is copied a batch at a time: no batch holds the slot's lock long.
void test_capture_batches_hold_no_one_up(kps::keel::NemoChonkAqlEngine& engine) {
  std::string err;
  std::vector<int32_t> prompt;
  for (int32_t i = 0; i < 100; ++i) prompt.push_back((i * 13 + 5) % 60);  // seven chunks of 16
  int32_t first_tok = 0;
  engine.reset_slot(0);
  engine.select_slot(0);
  assert(engine.prefill(prompt, first_tok, nullptr, false, err));
  kps::keel::NemoChonkAqlEngine::SlotPage whole;
  size_t next_unit = 0;
  bool done = false;
  assert(engine.capture_slot_page(0, whole, 0, SIZE_MAX, next_unit, done, err) && done);
  kps::keel::NemoChonkAqlEngine::SlotPage batched;
  size_t unit = 0;
  bool whole_done = false;
  while (!whole_done) {
    const auto t0 = std::chrono::steady_clock::now();
    assert(engine.capture_slot_page(0, batched, unit, whole.chunk_total_bytes, unit, whole_done, err));
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    assert(ms < 50.0);
  }
  assert(batched.kv_bytes.size() == whole.kv_bytes.size());
  assert(std::memcmp(batched.kv_bytes.data(), whole.kv_bytes.data(), whole.kv_bytes.size()) == 0);
  assert(batched.cur_pos == whole.cur_pos && batched.gdp_ssm == whole.gdp_ssm);
  std::printf("[PASS] a page of many chunks is copied a batch at a time\n");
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
  {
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
  }
  kps::keel::NemoChonkAqlEngine engine;
  load(engine, init);
  CliOptions opts{};
  opts.ctx = init.max_ctx;
  opts.min_free_ram_mib = 0;
  opts.prefill_chunk = 8;
  opts.ink_prompt_reuse = true;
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
  test_the_drafter_reads_a_sampled_prompt(sched, engine, seeded, 60);
  test_whole_answers_keep_the_lookback(sched, engine, seeded, 61);
  test_reading_leaves_room_to_write(engine, tok, opts, seeded);
  test_prompts_are_read_in_the_order_they_came(engine, tok, opts, seeded);
  test_drafts_keep_the_models_spread(engine, tok, opts, seeded, 1500);
  test_kept_walks_round(engine, tok, opts, greedy, "draft", 3);
  test_kept_walks_round(engine, tok, opts, greedy, "nodraft", 0);
  test_kept_walks_store_rules();
  test_kept_walks_scope_ttl_and_truncation(engine, tok, opts, greedy);
  test_kept_walks_two_callers_at_once(engine, tok, opts, greedy);
  test_capture_batches_hold_no_one_up(engine);
  return 0;
}
