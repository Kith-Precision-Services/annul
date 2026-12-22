// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Requests that offer tools, drafted: the rule judges each drafted word, one it refuses is sampled again behind the
// mask, and what the draft wrote past it leaves no trace on the page. Over a tiny target and a tiny DFlash-2 assistant.

#define main annul_muse_serve_main
#include "../src/annul_muse_serve.cpp"
#undef main

#include "../../keel/tests/muse_tiny_model.hpp"
#include "muse_byte_tokenizer.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <functional>

namespace {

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

const char* kTools = R"("tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}],)";

// Walks the rule a request with tools is under, one word at a time.
struct Rule {
  MuseToolConstraint rule;
  std::mt19937_64 rng{1};
  explicit Rule(const std::string& choice, const std::string& tools = kTools) {
    const auto req = parse_openai_chat_request("{" + tools + choice +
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
  bool draft(const std::string& text) {
    for (auto id : kps::keel::tokenize(tokenizer(), text, false, true)) {
      if (!draft(static_cast<int32_t>(id))) return false;
    }
    return true;
  }
};

void test_a_drafted_word_is_judged_as_the_mask_would() {
  const int32_t eom = id_of("<|eom|>"), eot = id_of("<|eot|>"), word = id_of("a");
  {
    Rule r("");
    assert(!r.draft(word) && !r.rule.may_draft());       // no header begins so: refused,
    assert(r.sample(word) != word && r.rule.may_draft());  // sampled again behind the mask, and drafting goes on
  }
  {
    Rule r("");
    assert(r.draft(" to=self<|message|>") && r.draft(word) && r.draft(eom));
    assert(r.draft("<|start|>assistant to=read_file<|message|>"));  // a tool's name drafts too, when it is offered
    assert(!r.draft(eot) && r.sample(eot) != eot);                  // a call may not be empty
    assert(r.draft(word) && r.draft(eom));
    assert(!r.draft("<|start|>assistant to=write_file<|message|>"));  // and one that is not offered never gets through
  }
  for (const char* call : {"<atem:invoke name=\"read_file\">", "<atem:invoke name=\"read_file\" >", "<atem:invoke name=read_file>"}) {
    Rule r("");
    assert(r.draft(" to=read_file<|message|>") && r.draft(call) && r.draft(word));  // her own way of closing a name stands
  }
  {
    Rule r("");
    assert(r.draft(" to=read_file<|message|>") && !r.draft("<atem:invoke name=\"write_file\">"));
  }
  // A tag spelled inside a value is text, whatever name it holds. After the value, the rule holds again.
  for (const char* value : {"<atem:invoke name=\"read_file\"><atem:parameter name=\"input\">say <atem:invoke name=\"other\"> and "
                            "<function name=\"x\">, as in <atem:invoke name=\"y\"></atem:invoke></atem:parameter></atem:invoke>",
                            "{\"input\":\"<atem:invoke name=\\\"other\\\">\"}", "*** Open Freeform\n<atem:invoke name=\"other\">\n"}) {
    Rule r("");
    assert(r.draft(" to=read_file<|message|>") && r.draft(value));
  }
  {
    Rule r("");
    assert(r.draft(" to=read_file<|message|><atem:invoke name=\"read_file\"><atem:parameter name=\"input\">a</atem:parameter></atem:invoke>"));
    assert(!r.draft("<atem:invoke name=\"write_file\">"));
  }
  {
    // A tool that takes one value has nothing after it but the end: a second tag is a line of the file it holds.
    Rule r("", R"("tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"input":{"type":"string"}}}}}],)");
    assert(r.draft(" to=read_file<|message|><atem:invoke name=\"read_file\"><atem:parameter name=\"input\">As <atem:parameter name=\"a\">b</atem:parameter></atem:invoke>\n"));
    assert(r.draft("<atem:invoke name=\"other\">") && r.draft("</atem:parameter></atem:invoke>"));
  }
  for (const char* words : {"I will look.\n", "** ", "* one\n* two\n"}) {  // words before a call do not make it text
    Rule r("");
    assert(r.draft(" to=read_file<|message|>") && r.draft(words) && !r.draft("<atem:invoke name=\"other\">"));
  }
  {
    Rule r("");  // a call's tag that goes on and on before its name: under the address sanitizer, nothing is read outside it
    assert(r.draft(" to=read_file<|message|><atem:invoke") && r.draft(std::string(60, ' ') + "id=\"a-long-attribute-that-comes-first\" "));
    assert(r.draft("name=\"read_file\">"));
  }
  {
    Rule r(R"("parallel_tool_calls":false,)");
    assert(r.draft(" to=read_file<|message|>") && r.draft(word) && !r.draft(eom) && r.sample(eom) != eom && r.draft(eot));
  }
  {
    Rule r(R"("tool_choice":"required",)");
    assert(r.draft(" to=self<|message|>") && r.draft(word));
    assert(!r.draft(eot) && r.sample(eot) != eot && r.draft(eom));  // thinking may not end the turn
  }
  std::printf("[PASS] a drafted word is judged as the mask would, in a header, a name and a body\n");
}

using Toks = std::vector<int32_t>;

// How far one page read or written in other steps may stand, on any card. Another page's rows stand about 1 away.
constexpr float kRounding = 6e-2f;

// A draft wrote past a word its caller refused. The page then holds what the same words written plainly hold: what
// comes next scores the same, and it drafts on from there.
// Where a value ends, the rule must say as she writes it and the parser says when it is whole. At every tag they meet, a
// call the parser reads is one the rule held to its name, and a tag inside a value the parser hands over is let be.
void test_the_rule_and_the_parser_agree() {
  const std::string two = R"({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"mode":{"type":"string"}}})";
  const std::string tools = R"("tools":[{"type":"function","function":{"name":"write","parameters":)" + two + R"(}},{"type":"function","function":{"name":"other","parameters":)" + two + "}}],";
  const MuseToolSchemas schemas{{"write", two}, {"other", two}};
  // Two calls in one message, each in its own frame. Both could misread it alike and still agree, so here the answer is
  // known: whatever value stood open, a call behind this is a call.
  const std::string kNextFrame = "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n<atem:function_calls>\n";
  const std::vector<std::string> pieces = {"</atem:parameter>", "</atem:parameter>", "</atem:parameter>\n", "</atem:invoke>", "</atem:invoke>\n", "</atem:function_calls>\n", "</function>",
                                           "<atem:function_calls>\n", kNextFrame, "<atem:parameter name=\"content\">", "\n<atem:parameter name=\"mode\">", "<atem:invoke name=\"write\">", "<function name=\"write\">\n",
                                           "\n", "  ", "a", " and then ", "<", "</", "<b>", "</parameter>", "<atem:para"};
  std::mt19937_64 rng{7};
  int called = 0, inside = 0, bent = 0, loose = 0, framed = 0, swallowed = 0;
  for (int n = 0; n < 20000; ++n) {
    std::string body = "<atem:invoke name=\"write\">\n<atem:parameter name=\"path\">";
    for (size_t k = rng() % 9; k > 0; --k) body += pieces[rng() % pieces.size()];
    const std::string tag = "<atem:invoke name=\"other\">";
    std::vector<MuseParsedOutput::ToolCall> calls;
    append_muse_tool_calls("write", body + tag + "\n<atem:parameter name=\"path\">z</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", schemas, false, calls);
    bool is_call = false, is_value = false;
    for (const auto& c : calls) {
      is_call = is_call || c.name == "other";
      is_value = is_value || (c.arguments.find(json_escape(tag)) != std::string::npos && c.arguments.rfind("{\"input\":", 0) != 0);
    }
    if (body.ends_with(kNextFrame) && (is_call || is_value)) ++framed, swallowed += !is_call;
    if (!is_call && !is_value) continue;  // not a call at all: her words go on as text
    Rule r("", tools);
    if (!r.draft(" to=write<|message|>") || !r.draft(body)) continue;
    const bool held = !r.draft(tag);
    called += is_call, inside += is_value;
    loose += is_call && !held;
    bent += is_value && held;
  }
  if (swallowed) std::fprintf(stderr, "[FAIL] of %d calls in a frame of their own, %d were read as the first one's text\n", framed, swallowed);
  if (loose || bent) std::fprintf(stderr, "[FAIL] of %d calls the rule let %d go by, and of %d tags inside a value it bent %d\n", called, loose, inside, bent);
  assert(called > 500 && inside > 500 && framed > 200 && loose == 0 && bent == 0 && swallowed == 0);
  std::printf("[PASS] the rule and the parser agree: %d calls held to a name, %d tags in a value let be\n", called, inside);
}

void test_words_taken_back_leave_no_trace(kps::keel::MuseGlimmerEngine& engine) {
  using Engine = kps::keel::MuseGlimmerEngine;
  std::string err;
  const auto draft = [&](int32_t slot, Toks& said, size_t n) {
    std::vector<Engine::DFlash2TreeStepResult> out;
    int32_t rows = 0;
    while (said.size() < n) {
      const Engine::DFlash2TreeBatchReq req{.slot_id = slot, .anchor_tok = said.back(), .max_nodes = 16};
      assert(engine.dflash2_tree_decode_batch(std::span(&req, 1), {}, out, err));
      said.insert(said.end(), out[0].committed_tokens.begin(), out[0].committed_tokens.end());
      rows += out[0].keep_count;
    }
    return rows;
  };
  for (const int32_t kept : {0, 1, 5, 12}) {
    Toks asked(300);
    for (size_t i = 0; i < asked.size(); ++i) asked[i] = 6 + static_cast<int32_t>(i * 7 + static_cast<size_t>(kept) * 13) % 120;
    int32_t first = 0;
    assert(engine.prefill_slot(0, asked, first, nullptr, err));
    Toks said{first};
    const int32_t rows = draft(0, said, 14);
    assert(rows == static_cast<int32_t>(said.size()) - 1 && engine.slot_pos(0) == 300 + rows);
    assert(!engine.rewind_slot(0, 300 + rows + 1) && !engine.rewind_slot(0, -1));  // rows it never had: said, not guessed
    assert(engine.slot_pos(0) == 300 + rows);
    assert(engine.rewind_slot(0, rows - kept));
    assert(engine.slot_pos(0) == 300 + kept && engine.slot_dflash2_synced(0));

    const Toks next_words{77, 91, 23};
    Toks plain = asked;
    plain.insert(plain.end(), said.begin(), said.begin() + kept);
    int32_t a = 0, b = 0;
    std::vector<float> la, lb;
    for (const int32_t t : next_words) {
      plain.push_back(t);
      assert(engine.prefill_slot(0, Toks{t}, a, &la, err));
    }
    engine.reset_slot(1);
    assert(engine.prefill_slot(1, plain, b, &lb, err) && la.size() == lb.size());
    float worst = 0.0f;
    for (size_t i = 0; i < la.size(); ++i) worst = std::max(worst, std::fabs(la[i] - lb[i]));
    assert(worst < kRounding);
    Toks on{a};
    assert(draft(0, on, 4) > 0);
    engine.reset_slot(0);
  }
  std::printf("[PASS] words taken back leave no trace on the page\n");
}

std::shared_ptr<MuseJob> send(MuseScheduler& sched, const std::string& tools, const std::string& choice, int seed) {
  static uint64_t seq = 0;
  const auto json = "{" + tools + choice + R"("temperature":1,"seed":)" + std::to_string(seed) +
                    R"(,"max_tokens":90,"messages":[{"role":"user","content":")" + words(300, seed) + "\"}]}";
  auto req = parse_openai_chat_request(json, CliOptions{});
  Toks toks = encode_muse_page(tokenizer(), req, /*day=*/0).toks;
  MuseToolConstraint rule;
  std::string err;
  assert(rule.init(tokenizer(), special_tokens(), req, err));
  auto job = std::make_shared<MuseJob>("t", ++seq, std::move(toks), std::move(req), std::move(rule));
  sched.enqueue(job);
  return job;
}

void wait_for(const std::shared_ptr<MuseJob>& job) {
  std::unique_lock<std::mutex> lk(job->mu);
  job->cv.wait(lk, [&] { return job->finished; });
  assert(!job->failed);
}

long long proposed(MuseScheduler& sched) {
  const auto health = sched.health_json();
  return std::strtoll(health.c_str() + health.find("\"draft_proposed\":") + 17, nullptr, 10);
}

// Without the switch, a request that offers tools is never drafted, alone or in company. One that offers none still is.
void test_tools_are_not_drafted_unless_asked(MuseScheduler& sched) {
  for (const int callers : {1, 4}) {
    std::vector<std::shared_ptr<MuseJob>> jobs;
    for (int i = 0; i < callers; ++i) jobs.push_back(send(sched, kTools, "", 1 + i));
    for (const auto& job : jobs) wait_for(job);
  }
  assert(proposed(sched) == 0);
  wait_for(send(sched, "", "", 9));
  assert(proposed(sched) > 0);
  std::printf("[PASS] tools are not drafted unless asked\n");
}

// Every word a request says is walked through the rule again, one at a time behind its mask: each must be one the rule
// lets through there. And the page it leaves holds those words and no others. Alone, and four callers at once, who
// must all be drafting.
void test_tools_are_drafted_by_the_rule(kps::keel::MuseGlimmerEngine& engine, MuseScheduler& sched) {
  for (const int callers : {1, 4}) {
    size_t said = 0;
    const long long before = proposed(sched);
    for (const char* choice : {"", R"("parallel_tool_calls":false,)", R"("tool_choice":"required",)"}) {
      for (int seed = 1; seed <= 8; seed += callers) {
        std::vector<std::shared_ptr<MuseJob>> jobs;
        for (int i = 0; i < callers; ++i) jobs.push_back(send(sched, kTools, choice, seed + i));
        for (const auto& job : jobs) {
          wait_for(job);
          Rule again(choice);
          for (const uint64_t t : job->gen_ids) assert(again.sample(static_cast<int32_t>(t)) == static_cast<int32_t>(t));
          said += job->gen_ids.size();
        }
        for (const auto& job : jobs) {
          Toks on = job->history;
          on.push_back(3);  // no page holds this one
          int32_t held = 0;
          for (int32_t slot = 0; slot < 4; ++slot) held = std::max(held, engine.reusable_prefix_len(slot, on));
          assert(held + 1 >= static_cast<int32_t>(job->history.size()));
        }
      }
    }
    const long long drafted = proposed(sched) - before;
    std::printf("%d at once: %zu words, %lld proposed\n", callers, said, drafted);
    assert(drafted > static_cast<long long>(said));  // a wave on plain decoding proposes nothing
  }
  std::printf("[PASS] tools are drafted by the rule, alone and four at once\n");
}

}  // namespace

int main() {
  test_a_drafted_word_is_judged_as_the_mask_would();
  test_the_rule_and_the_parser_agree();
  const char* hsaco = std::getenv("ANNUL_MUSE_TEST_HSACO");
#if defined(ANNUL_HAS_CATALYST_AQL) && ANNUL_HAS_CATALYST_AQL
  if (!hsaco || hsaco[0] == '\0') {
    std::printf("[SKIP] ANNUL_MUSE_TEST_HSACO not set; skipping live GPU test\n");
    return 0;
  }
#elif !((defined(ANNUL_HAS_CATALYST_METAL) && ANNUL_HAS_CATALYST_METAL) || \
        (defined(ANNUL_HAS_CATALYST_CUDA) && ANNUL_HAS_CATALYST_CUDA))
  std::printf("[SKIP] draft trees need a card\n");
  return 0;
#endif
  // As a seat serves: an assistant, TQ4 pages and the token shortlist its trees need.
  kps::keel::MuseGlimmerArchConfig arch;
  std::vector<uint8_t> blob;
  kps::keel::muse_test::build_synthetic_muse(arch, blob, 512);
  arch.sliding_window = 512;
  kps::keel::MuseInitOptions init{};
  init.max_ctx = 2048;
  init.max_batch = 320;
  init.max_slots = 4;
  init.kv_quant = kps::keel::tq_kv::VellumKvQuantMode::TQ4;
  init.lm_head_shortlist_min_vocab = 0;
  init.lm_head_shortlist_k = init.lm_head_shortlist_k1 = 512;
  if (hsaco) init.hsaco_path = hsaco;
  CliOptions opts{};
  opts.ctx = init.max_ctx;
  opts.min_free_ram_mib = 0;
  opts.dflash_tree_nodes = 64;
  opts.mixed_tree = false;
  opts.dflash_resume_sampled = true;
  opts.draft_with_tools = true;
  const auto fresh_seat = [&](auto&& test) {
    kps::keel::muse_test::run_isolated([&] {
      std::string err;
      kps::keel::MuseGlimmerEngine engine;
      if (!engine.init(init, err) || !engine.load_from_memory(blob, arch, err) ||
          !engine.load_dflash2_dir(kps::keel::muse_test::write_tiny_assistant(8, 512), err)) {
        std::fprintf(stderr, "tiny model did not load: %s\n", err.c_str());
        std::exit(1);
      }
      test(engine);
    });
  };
  fresh_seat(test_words_taken_back_leave_no_trace);
  fresh_seat([&](kps::keel::MuseGlimmerEngine& engine) {
    MuseScheduler sched(engine, tokenizer(), opts);
    test_tools_are_drafted_by_the_rule(engine, sched);
  });
  opts.draft_with_tools = false;
  fresh_seat([&](kps::keel::MuseGlimmerEngine& engine) {
    MuseScheduler sched(engine, tokenizer(), opts);
    test_tools_are_not_drafted_unless_asked(sched);
  });
  return 0;
}
