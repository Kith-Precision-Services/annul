// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// The Muse serve from request JSON to its scheduler, over a tiny in-memory model: whose page a request takes.

#define main annul_muse_serve_main
#include "../src/annul_muse_serve.cpp"
#undef main

#include "../../keel/tests/muse_tiny_model.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <functional>

namespace {

// One token a byte, and Muse's control tokens.
kps::keel::TokenizerTable byte_tokenizer() {
  kps::keel::TokenizerTable t;
  t.model = "gpt2";
  t.pre = "gpt-4o";
  const auto add = [&](std::string piece, kps::keel::TokenType type) {
    t.tokens.push_back(std::move(piece));
    t.token_types.push_back(static_cast<uint8_t>(type));
  };
  uint32_t extra = 256;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    const uint32_t cp = direct ? b : extra++;
    std::string s;
    if (cp < 0x80) {
      s.push_back(static_cast<char>(cp));
    } else {
      s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    add(std::move(s), kps::keel::TokenType::Normal);
  }
  add("th", kps::keel::TokenType::Normal);
  t.bpe_ranks.emplace("t h", 0);
  for (const char* c : {"<|begin_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"}) {
    add(c, kps::keel::TokenType::Control);
  }
  finalize_tokenizer_table(&t);
  assert(t.loaded && t.encode_ready);
  return t;
}

const kps::keel::TokenizerTable& tokenizer() {
  static const auto tok = byte_tokenizer();
  return tok;
}

// The request body a caller posts: its system words, then user and assistant by turns.
std::string body(const std::string& system, const std::vector<std::string>& turns, int max_tokens = 3) {
  std::string j = R"({"temperature":0,"max_tokens":)" + std::to_string(max_tokens) +
                  R"(,"messages":[{"role":"system","content":")" + system + "\"}";
  for (size_t i = 0; i < turns.size(); ++i) {
    j += std::string(R"(,{"role":")") + (i % 2 == 0 ? "user" : "assistant") + R"(","content":")" + turns[i] + "\"}";
  }
  return j + "]}";
}

std::string words(size_t n, int seed) {
  std::string w;
  for (size_t i = 0; i < n; ++i) w.push_back(static_cast<char>('a' + (i * 7u + static_cast<size_t>(seed) * 11u) % 26u));
  return w;
}

struct Asked {
  int32_t warm{0};    // tokens the request found on the slot it took
  int32_t prompt{0};
  int32_t first_message_end{0};
};

// `hangs_up`: asked by the scheduler whether the caller has gone, as the HTTP edge answers it.
Asked ask(MuseScheduler& sched, const std::string& json, std::function<bool()> hangs_up = {}) {
  static uint64_t seq = 0;
  auto req = parse_openai_chat_request(json, CliOptions{});
  auto enc = encode_prompt(tokenizer(), req);
  auto job = std::make_shared<MuseJob>("t", ++seq, std::move(enc.toks), std::move(req), MuseToolConstraint{});
  job->first_message_end = enc.first_message_end;
  job->transport_cancelled = hangs_up;
  sched.enqueue(job);
  std::unique_lock<std::mutex> lk(job->mu);
  job->cv.wait(lk, [&] { return job->finished; });
  assert(job->failed == static_cast<bool>(hangs_up));
  return {job->cached_toks, static_cast<int32_t>(job->ptoks.size()), job->first_message_end};
}

void test_a_warm_page_meets_strangers(MuseScheduler& sched) {
  const auto mine = body("S", {words(1100, 1)});
  const Asked cold = ask(sched, mine);
  assert(cold.warm == 0 && cold.prompt > 1100);
  assert(ask(sched, mine).warm == cold.prompt - 1);
  assert(ask(sched, body("S", {"Name a stone."})).warm == 0);      // the same opening, another conversation
  assert(ask(sched, body("Another", {"What hour?"})).warm == 0);   // only the template in common
  assert(ask(sched, mine).warm == cold.prompt - 1);
  std::printf("[PASS] strangers leave a warm page whole\n");
}

void test_what_continues_a_page(MuseScheduler& sched) {
  const std::string u1 = words(200, 2), a1 = words(30, 3), u2 = words(80, 4);
  const Asked first = ask(sched, body("S", {u1, a1, u2}));
  assert(ask(sched, body("S", {u1, a1, u2})).warm == first.prompt - 1);                // the same request again
  assert(ask(sched, body("S", {u1, a1, u2.substr(0, 79) + "!"})).warm > first.first_message_end + 79);  // edited
  assert(ask(sched, body("S", {u1, a1, "short"})).warm > first.first_message_end);     // trimmed to another
  std::printf("[PASS] a repeat and an edited last message keep the page\n");
}

void test_a_stopped_call_keeps_the_page(MuseScheduler& sched) {
  int seed = 20;
  // The scheduler looks twice before it reads, so the third look is the moment a cold page has just been read.
  for (const int looks : {2, 12}) {
    const std::vector<std::string> said{words(1100, ++seed)};
    int seen = 0;
    const Asked cut = ask(sched, body("S", said, /*max_tokens=*/400), [&] { return ++seen > looks; });
    assert(cut.warm < 300 && seen > looks);
    assert(ask(sched, body("S", said)).warm == cut.prompt - 1);
  }
  std::printf("[PASS] a stopped call keeps the page it read\n");
}

void test_only_an_allocator_means_memory() {
  for (const char* memory : {"Muse elastic KV pool budget exhausted (out of memory)",
                             "AQL allocation would consume host reserve or available memory is unknown",
                             "AMDKFD_IOC_ALLOC_MEMORY_OF_GPU failed (errno=12: Cannot allocate memory)",
                             "Catalyst-CUDA: cuMemAlloc(4096 B) failed rc=2 (free=0)",
                             "Catalyst-CUDA OOM: cuMemCreate failed rc=2"}) assert(is_oom_error(memory));
  for (const char* device : {"AMDKFD_IOC_CREATE_QUEUE failed (errno=12: Cannot allocate memory)",
                             "Catalyst-CUDA: cuLaunchKernel(k) failed rc=2",
                             "MuseGlimmerEngine: batched tail-fusion slot tap buffer is not allocated",
                             "Catalyst-Metal: replay command buffer failed: Insufficient Memory"}) assert(!is_oom_error(device));
  std::printf("[PASS] only an allocator's own words mean memory ran out\n");
}

void test_a_full_seat_gives_its_oldest_page(MuseScheduler& sched, int slots) {
  const auto page = [](int i) { return body("S", {words(300, 60 + i)}); };
  for (int i = 0; i <= slots; ++i) assert(ask(sched, page(i)).warm < 300);   // the last takes page 0's slot
  const Asked kept = ask(sched, page(1));
  assert(kept.warm == kept.prompt - 1);
  assert(ask(sched, page(0)).warm < 300);
  std::printf("[PASS] a full seat gives its oldest page\n");
}

void test_the_first_message_ends_where_the_tokenizer_says() {
  const auto start = static_cast<int32_t>(tokenizer().piece_to_id.at("<|start|>"));
  const auto check = [&](const std::string& json) {
    const auto req = parse_openai_chat_request(json, CliOptions{});
    const auto enc = encode_prompt(tokenizer(), req);
    kps::serve::RenderedPrompt full;
    full.append(req.page.to_day).append(req.page.opening).append(req.page.rest);
    std::vector<int32_t> whole;
    for (auto id : full.encode(tokenizer(), /*add_special=*/false)) whole.push_back(static_cast<int32_t>(id));
    assert(enc.toks == whole);  // cutting it changes no token
    assert(enc.toks[static_cast<size_t>(enc.first_message_end)] == start);
    return enc.first_message_end;
  };
  const int32_t one = check(body("S", {"hi"}));
  assert(check(body("S", {"hi", "yes", "more"})) == one);                  // the turns after it do not move it
  assert(check(body("S", {"hi there"})) > one);
  assert(check(body("a <|start|> b", {"hi"})) > one);                      // nor a marker written in the words
  assert(check(body("S", {"<|start|>hi"})) > one);
  assert(check(R"({"messages":[{"role":"user","content":"hi"}]})") > 0);   // no system words of its own
  std::printf("[PASS] the first message ends where the tokenizer says\n");
}

void test_one_oom_slot_does_not_fail_its_wave(const std::vector<uint8_t>& blob,
                                             const kps::keel::MuseGlimmerArchConfig& arch,
                                             const char* hsaco) {
#if !(defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL)
  (void)blob; (void)arch; (void)hsaco;
  std::printf("[SKIP] elastic 16-token page wave OOM test targets AQL\n");
  return;
#else
  kps::keel::muse_test::run_isolated([&] {
    auto make_job = [&](const std::string& content, int max_toks) {
      static uint64_t seq = 1000;
      const std::string j = R"({"temperature":0,"max_tokens":)" + std::to_string(max_toks) +
                            R"(,"messages":[{"role":"user","content":")" + content + R"("}]})";
      auto req = parse_openai_chat_request(j, CliOptions{});
      auto enc = encode_prompt(tokenizer(), req);
      auto job = std::make_shared<MuseJob>("oom", ++seq, std::move(enc.toks), std::move(req), MuseToolConstraint{});
      job->first_message_end = enc.first_message_end;
      return job;
    };

    // On AQL with max_ctx >= 4096, elastic full-KV bands allocate in 4096-token bands.
    // Size the pool to 3 bands + small headroom (< 4 bands) so 3 slots with aligned SWA
    // all admit together, j0 starts at 4095 tokens (1 band at admission and step 1), and
    // on batched decode step 2 j0 crosses into band 2 (token 4097) and fails alone with
    // 507 while j1 and j2 remain inside band 1 and finish cleanly.
    constexpr size_t kBandToks = 4096u;
    const size_t edge_toks = kBandToks - 1u;
    const size_t peer_toks = 3600u;

    kps::keel::MuseInitOptions init{};
    init.max_ctx = 8192;
    init.max_batch = 512;
    init.max_slots = 3;
    init.elastic_kv = true;
    init.kv_pool_tokens = static_cast<int64_t>(3u * kBandToks + 512u);
    if (hsaco) init.hsaco_path = hsaco;
    std::string err;
    kps::keel::MuseGlimmerEngine engine;
    if (!engine.init(init, err) || !engine.load_from_memory(blob, arch, err)) {
      std::fprintf(stderr, "tiny elastic model did not load: %s\n", err.c_str());
      std::exit(1);
    }
    CliOptions opts{};
    opts.ctx = init.max_ctx;
    opts.elastic_kv = true;
    opts.min_free_ram_mib = 0;
    opts.max_active_decode = 3;
    MuseScheduler sched(engine, tokenizer(), opts);

    auto make_sized_prompt = [&](size_t want_toks, char fill) {
      std::string s(want_toks - make_job("", 6)->ptoks.size(), fill);
      while (make_job(s, 6)->ptoks.size() < want_toks) s.push_back(fill);
      while (make_job(s, 6)->ptoks.size() > want_toks) s.pop_back();
      assert(make_job(s, 6)->ptoks.size() == want_toks);
      return s;
    };
    auto j0 = make_job(make_sized_prompt(edge_toks, 'a'), 6);
    auto j1 = make_job(make_sized_prompt(peer_toks, 'b'), 12);
    auto j2 = make_job(make_sized_prompt(peer_toks, 'c'), 12);
    assert(j1->ptoks.size() + 12u <= kBandToks && j2->ptoks.size() + 12u <= kBandToks);

    sched.enqueue(j0);
    sched.enqueue(j1);
    sched.enqueue(j2);
    for (auto* jp : {&j0, &j1, &j2}) {
      std::unique_lock<std::mutex> lk((*jp)->mu);
      (*jp)->cv.wait(lk, [&] { return (*jp)->finished; });
    }
    if (!(j0->failed && j0->http_status == 507 && !j1->failed && j1->n_gen > 0 && !j2->failed && j2->n_gen > 0)) {
      std::fprintf(stderr,
                   "507 wave test mismatch: limit=%zu est1=%zu est2=%zu res=%zu j0(failed=%d status=%d gen=%d) j1(failed=%d status=%d gen=%d) j2(failed=%d status=%d gen=%d)\n",
                   engine.kv_pool_limit_bytes(),
                   engine.estimate_slot_kv_bytes(4096),
                   engine.estimate_slot_kv_bytes(4097),
                   engine.kv_resident_bytes(),
                   int(j0->failed), j0->http_status, j0->n_gen,
                   int(j1->failed), j1->http_status, j1->n_gen,
                   int(j2->failed), j2->http_status, j2->n_gen);
    }
    assert(j0->failed && j0->http_status == 507);
    assert(!j1->failed && j1->n_gen > 0);
    assert(!j2->failed && j2->n_gen > 0);
    std::printf("[PASS] one slot hitting 507 leaves its wave peers finishing cleanly\n");
  });
#endif
}

}  // namespace

int main() {
  test_the_first_message_ends_where_the_tokenizer_says();
  test_only_an_allocator_means_memory();
  assert(test_pp_ring_pending_admission_guard());
  std::printf("[PASS] PP cohort ring pending admission guard keeps full waves unbroken\n");
  const char* hsaco = std::getenv("ANNUL_MUSE_TEST_HSACO");
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  if (!hsaco || hsaco[0] == '\0') {
    std::printf("[SKIP] ANNUL_MUSE_TEST_HSACO not set; skipping live GPU test\n");
    return 0;
  }
#endif
  kps::keel::MuseGlimmerArchConfig arch;
  std::vector<uint8_t> blob;
  kps::keel::muse_test::build_synthetic_muse(arch, blob, 512);
  kps::keel::MuseInitOptions init{};
  init.max_ctx = 2048;
  init.max_batch = 320;
  init.max_slots = 4;
  if (hsaco) init.hsaco_path = hsaco;
  CliOptions opts{};
  opts.ctx = init.max_ctx;
  opts.min_free_ram_mib = 0;
  const auto fresh_seat = [&](auto&& test) {
    kps::keel::muse_test::run_isolated([&] {
      std::string err;
      kps::keel::MuseGlimmerEngine engine;
      if (!engine.init(init, err) || !engine.load_from_memory(blob, arch, err)) {
        std::fprintf(stderr, "tiny model did not load: %s\n", err.c_str());
        std::exit(1);
      }
      MuseScheduler sched(engine, tokenizer(), opts);
      test(sched);
    });
  };
  fresh_seat(test_a_warm_page_meets_strangers);
  fresh_seat(test_what_continues_a_page);
  fresh_seat(test_a_stopped_call_keeps_the_page);
  fresh_seat([&](MuseScheduler& s) { test_a_full_seat_gives_its_oldest_page(s, init.max_slots); });
  test_one_oom_slot_does_not_fail_its_wave(blob, arch, hsaco);
  return 0;
}
