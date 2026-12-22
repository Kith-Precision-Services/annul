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

int32_t id_of(const std::string& piece) { return static_cast<int32_t>(tokenizer().piece_to_id.at(piece)); }

MuseSpecialTokens special_tokens() {
  MuseSpecialTokens sp;
  sp.start_id = id_of("<|start|>"), sp.message_id = id_of("<|message|>");
  sp.eom_id = id_of("<|eom|>"), sp.eot_id = id_of("<|eot|>"), sp.eos_id = id_of("<|end_of_text|>");
  return sp;
}

struct Asked {
  std::vector<uint64_t> said;
  int32_t warm{0};    // tokens the request found on the slot it took
  int32_t prompt{0};
  int32_t first_message_end{0};
};

// `hangs_up`: asked by the scheduler whether the caller has gone, as the HTTP edge answers it.
Asked ask(MuseScheduler& sched, const std::string& json, std::function<bool()> hangs_up = {}) {
  static uint64_t seq = 0;
  auto req = parse_openai_chat_request(json, CliOptions{});
  auto enc = encode_prompt(tokenizer(), req);
  MuseToolConstraint rule;
  std::string err;
  assert(rule.init(tokenizer(), special_tokens(), req, err));
  auto job = std::make_shared<MuseJob>("t", ++seq, std::move(enc.toks), std::move(req), std::move(rule));
  job->first_message_end = enc.first_message_end;
  job->transport_cancelled = hangs_up;
  sched.enqueue(job);
  std::unique_lock<std::mutex> lk(job->mu);
  job->cv.wait(lk, [&] { return job->finished; });
  assert(job->failed == static_cast<bool>(hangs_up));
  return {job->gen_ids, job->cached_toks, static_cast<int32_t>(job->ptoks.size()), job->first_message_end};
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

const char* kTools = R"("tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}],)";

// Walks the rule a request with tools is under, one word at a time.
struct Rule {
  MuseToolConstraint rule;
  std::mt19937_64 rng{1};
  explicit Rule(const std::string& choice) {
    const auto req = parse_openai_chat_request("{" + std::string(kTools) + choice +
        R"("messages":[{"role":"user","content":"hi"}]})", CliOptions{});
    std::string err;
    assert(rule.init(tokenizer(), special_tokens(), req, err));
  }
  // Behind the mask, wanting `want` most of all: what comes out is what the rule lets through.
  int32_t sample(int32_t want) {
    std::vector<float> logits(512, 0.0f);  // the tiny mind knows more ids than the tokenizer names
    logits[static_cast<size_t>(want)] = 50.0f;
    SamplingConfig greedy{};
    greedy.temperature = 0.0;
    return rule.sample_next(logits, greedy, rng, tokenizer());
  }
  bool draft(int32_t id) { return rule.take_drafted(id, tokenizer()); }
  void header(const std::string& text) {
    for (auto id : kps::keel::tokenize(tokenizer(), text, false, true)) {
      assert(!rule.may_draft() && sample(static_cast<int32_t>(id)) == static_cast<int32_t>(id));
    }
    assert(rule.may_draft());  // the header is closed: the body is free
  }
};

void test_drafts_keep_to_a_body() {
  const int32_t eom = id_of("<|eom|>"), eot = id_of("<|eot|>"), word = id_of("a");
  {
    Rule r("");
    assert(!r.rule.may_draft() && !r.draft(word));   // the header is never drafted
    r.header(" to=self<|message|>");
    assert(r.draft(word) && r.draft(word) && r.draft(eom) && !r.rule.may_draft());  // and neither is the next one
    r.header("<|start|>assistant to=read_file<|message|>");
    assert(!r.draft(eot) && !r.rule.may_draft());    // a call may not be empty: that word is refused,
    assert(r.sample(eot) != eot && r.rule.may_draft());  // the next is sampled behind the mask, and drafting goes on
    assert(r.draft(word) && r.draft(eom) && !r.rule.may_draft());
  }
  {
    Rule r(R"("parallel_tool_calls":false,)");
    r.header(" to=read_file<|message|>");
    assert(r.draft(word) && !r.draft(eom) && r.sample(eom) != eom && r.draft(eot));
  }
  {
    Rule r(R"("tool_choice":"required",)");
    r.header(" to=self<|message|>");
    assert(r.draft(word) && !r.draft(eot) && r.sample(eot) != eot && r.draft(eom));  // thinking may not end the turn
  }
  std::printf("[PASS] drafts keep to a body, and what the rule refuses is sampled again\n");
}

// Requests that offer tools, drafted. Every word they say is walked through the rule again, one at a time behind its
// mask, and each must be one the rule lets through there.
void test_tools_are_drafted_by_the_rule(MuseScheduler& sched) {
  size_t words_said = 0, headers = 0;
  for (const char* choice : {"", R"("parallel_tool_calls":false,)", R"("tool_choice":"required",)"}) {
    for (int seed = 1; seed <= 8; ++seed) {
      const auto json = "{" + std::string(kTools) + choice + R"("temperature":)" + (seed % 2 ? "0" : "1") +
                        R"(,"seed":3,"max_tokens":90,"messages":[{"role":"user","content":")" + words(300, seed) + "\"}]}";
      const Asked a = ask(sched, json);
      Rule again(choice);
      for (const uint64_t t : a.said) {
        headers += !again.rule.may_draft();
        assert(again.sample(static_cast<int32_t>(t)) == static_cast<int32_t>(t));
      }
      words_said += a.said.size();
    }
  }
  const auto health = sched.health_json();
  const long long proposed = std::strtoll(health.c_str() + health.find("\"draft_proposed\":") + 17, nullptr, 10);
  assert(proposed > 0 && headers > 0);
  std::printf("[PASS] tools are drafted by the rule: %zu words, %zu of them behind a mask, %lld proposed\n", words_said,
              headers, proposed);
}

// One caller's words written by a body's clock: `words(i)` is how many words the draft at word i would land.
template <class Words>
double written_ms(int n, double draft_ms, double plain_ms, Words words, bool known) {
  DraftPays pays;
  double seen = known ? plain_ms : 0.0, t = 0.0;
  for (int i = 0; i < n;) {
    if (pays.draft_now()) {
      const int w = std::min(n - i, words(i));
      t += draft_ms;
      i += w;
      pays.drafted(draft_ms, w, seen);
    } else {
      t += plain_ms;
      seen = plain_ms;
      ++i;
    }
  }
  return t;
}

void test_a_drafter_steps_aside_only_where_it_loses() {
  const auto prose = [](int i) { return 1 + (i * 7 % 3 == 0); };    // 1.3 words a draft
  const auto code = [](int i) { return 6 + i % 3; };
  // An Apple seat: a draft is 130 ms, a plain step 30. Prose drafted costs three times plain; now it is near plain.
  const double plain = 2000 * 30.0;
  assert(written_ms(2000, 130, 30, prose, true) < 1.12 * plain);
  assert(written_ms(2000, 130, 30, prose, false) < 1.12 * plain);
  // Its code drafts well and keeps drafting; and after prose it is found again.
  assert(written_ms(2000, 130, 30, code, true) < 0.85 * plain);
  assert(written_ms(4000, 130, 30, [&](int i) { return i < 500 ? prose(i) : code(i); }, true) < 0.92 * 2 * plain);
  // An AMD seat: a draft is 125 ms, a plain step 74. Even prose wins, so it never rests, once plain has been seen.
  const auto amd_prose = [](int i) { return 2 + (i % 5 != 0); };
  double drafts = 0;
  for (int i = 0; i < 2000; i += amd_prose(i)) drafts += 125;
  assert(written_ms(2000, 125, 74, amd_prose, true) == drafts);
  assert(written_ms(2000, 125, 74, amd_prose, false) < drafts + 3 * 74 + 1);
  std::printf("[PASS] a drafter steps aside only where it loses\n");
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
    auto req = parse_openai_chat_request(json, CliOptions{});
    const auto enc = encode_prompt(tokenizer(), req);
    std::vector<int32_t> whole;
    for (auto id : req.opening.append(req.rest).encode(tokenizer(), false)) whole.push_back(static_cast<int32_t>(id));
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

}  // namespace

int main() {
  test_the_first_message_ends_where_the_tokenizer_says();
  test_only_an_allocator_means_memory();
  test_drafts_keep_to_a_body();
  test_a_drafter_steps_aside_only_where_it_loses();
  const char* hsaco = std::getenv("ANNUL_MUSE_TEST_HSACO");
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  if (!hsaco || hsaco[0] == '\0') {
    std::printf("[SKIP] ANNUL_MUSE_TEST_HSACO not set; skipping live GPU test\n");
    return 0;
  }
#elif !((defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL) || \
        (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA))
  std::printf("[SKIP] the CPU reference's ring holds one window and no more, so it keeps no answered page\n");
  return 0;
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
  bool drafts = false;
  const auto fresh_seat = [&](auto&& test) {
    kps::keel::muse_test::run_isolated([&] {
      std::string err;
      kps::keel::MuseGlimmerEngine engine;
      if (!engine.init(init, err) || !engine.load_from_memory(blob, arch, err) ||
          (drafts && !engine.load_dflash2_dir(kps::keel::muse_test::write_tiny_assistant(8, 512), err))) {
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

  // As a seat serves: an assistant, TQ4 pages and the token shortlist its trees need.
  drafts = true;
  arch.sliding_window = 512;
  init.kv_quant = kps::keel::tq_kv::VellumKvQuantMode::TQ4;
  init.lm_head_shortlist_min_vocab = 0;
  init.lm_head_shortlist_k = init.lm_head_shortlist_k1 = 512;
  opts.dflash_tree_nodes = 16;
  fresh_seat(test_tools_are_drafted_by_the_rule);
  return 0;
}
