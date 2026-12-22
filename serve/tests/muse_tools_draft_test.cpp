// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Requests that offer tools, drafted: the rule judges each drafted word, one it refuses is sampled again behind the
// mask, and what the draft wrote past it leaves no trace on the page. Over a tiny target and a tiny DFlash-2 assistant.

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
  add("\">", kps::keel::TokenType::Normal);  // as her own tokenizer has it: one token closes a name and its tag
  t.bpe_ranks.emplace("t h", 0);
  t.bpe_ranks.emplace("\" >", 1);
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

// Drafts wrote past a word their caller refused. The page then is, to the last bit, the one that stopped drafting there:
// what comes next scores the same. Both pages go by one road, so no card's rounding stands between them.
void test_words_taken_back_leave_no_trace(kps::keel::MuseGlimmerEngine& engine) {
  using Engine = kps::keel::MuseGlimmerEngine;
  std::string err;
  const auto after = [&](int32_t slot) {
    std::vector<float> scores;
    int32_t next = 0;
    for (const int32_t t : {77, 91, 23}) assert(engine.prefill_slot(slot, Toks{t}, next, &scores, err));
    return scores;
  };
  int32_t pages = 0;
  for (int32_t seed = 0; seed < 8; ++seed) {
    Toks asked(300);
    for (size_t i = 0; i < asked.size(); ++i) asked[i] = 6 + static_cast<int32_t>(i * 7 + static_cast<size_t>(seed) * 13) % 120;
    // Reads the page and drafts `steps` times. Returns how many rows the drafts wrote.
    const auto write = [&](int32_t slot, int32_t steps) {
      int32_t at = 0, rows = 0;
      engine.reset_slot(slot);
      assert(engine.prefill_slot(slot, asked, at, nullptr, err));
      for (int32_t i = 0; i < steps; ++i) {
        std::vector<Engine::DFlash2TreeStepResult> out;
        const Engine::DFlash2TreeBatchReq req{.slot_id = slot, .anchor_tok = at, .max_nodes = 16};
        assert(engine.dflash2_tree_decode_batch(std::span(&req, 1), {}, out, err));
        rows += out[0].keep_count;
        at = out[0].next_anchor;
      }
      assert(engine.slot_pos(slot) == 300 + rows);
      return rows;
    };
    for (int32_t stop = 0; stop < 6; ++stop) {
      const int32_t rows = write(0, 6), kept = write(1, stop);
      assert(kept < rows);
      assert(!engine.rewind_slot(0, 300 + rows + 1) && !engine.rewind_slot(0, -1));  // rows it never had: said, not guessed
      assert(engine.slot_pos(0) == 300 + rows && engine.rewind_slot(0, rows - kept));
      assert(engine.slot_pos(0) == 300 + kept && engine.slot_dflash2_synced(0));
      assert(after(0) == after(1));
      std::vector<Engine::DFlash2TreeStepResult> out;
      const Engine::DFlash2TreeBatchReq req{.slot_id = 0, .anchor_tok = 23, .max_nodes = 16};
      assert(engine.dflash2_tree_decode_batch(std::span(&req, 1), {}, out, err) && out[0].keep_count > 0);  // and it drafts on
      ++pages;
    }
  }
  std::printf("[PASS] words taken back leave no trace on the page: %d pages, to the last bit\n", pages);
}

// Two drafted pages could share one fault, so a drafted page is also laid beside the same words written singly. Those
// roads round differently, and how much is the card's own: it is measured here, on words nothing drafted, read whole and
// written singly. A page whose written words were others must stand well outside it, or the measure proves nothing.
void test_a_drafted_page_stands_beside_the_same_words_written_plainly(kps::keel::MuseGlimmerEngine& engine) {
  using Engine = kps::keel::MuseGlimmerEngine;
  std::string err;
  const auto apart = [](const std::vector<float>& a, const std::vector<float>& b) {
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(a[i] - b[i]));
    return worst;
  };
  // Reads the first `whole` tokens at once and writes the rest one at a time.
  const auto lay = [&](int32_t slot, const Toks& page, size_t whole) {
    std::vector<float> scores;
    int32_t next = 0;
    engine.reset_slot(slot);
    assert(engine.prefill_slot(slot, std::span(page).first(whole), next, &scores, err));
    for (size_t i = whole; i < page.size(); ++i) assert(engine.prefill_slot(slot, std::span(page).subspan(i, 1), next, &scores, err));
    return scores;
  };
  float card = 0.0f, drafted = 0.0f, changed = 1e9f;
  for (int32_t seed = 0; seed < 8; ++seed) {
    Toks page(300);
    for (size_t i = 0; i < page.size(); ++i) page[i] = 6 + static_cast<int32_t>(i * 7 + static_cast<size_t>(seed) * 13) % 120;
    int32_t at = 0;
    engine.reset_slot(0);
    assert(engine.prefill_slot(0, page, at, nullptr, err));
    while (page.size() < 316) {
      std::vector<Engine::DFlash2TreeStepResult> out;
      const Engine::DFlash2TreeBatchReq req{.slot_id = 0, .anchor_tok = at, .max_nodes = 16};
      assert(engine.dflash2_tree_decode_batch(std::span(&req, 1), {}, out, err));
      page.push_back(at);
      page.insert(page.end(), out[0].committed_tokens.begin(), out[0].committed_tokens.end() - 1);
      at = out[0].next_anchor;
    }
    assert(engine.slot_pos(0) == static_cast<int32_t>(page.size()));
    std::vector<float> here;
    int32_t next = 0;
    for (const int32_t t : {77, 91, 23}) {
      page.push_back(t);
      assert(engine.prefill_slot(0, Toks{t}, next, &here, err));
    }
    const auto plain = lay(1, page, 300);
    drafted = std::max(drafted, apart(here, plain));
    card = std::max(card, apart(lay(2, page, page.size()), plain));
    Toks other = page;
    for (size_t i = 300; i < other.size() - 3; ++i) other[i] = 6 + (other[i] + 40) % 120;
    changed = std::min(changed, apart(lay(2, other, 300), plain));
  }
  std::printf("drafted against plain %.4f, plain against itself read whole %.4f, its written words changed %.4f\n", drafted, card, changed);
  const float bound = 2.0f * card;
  assert(drafted < bound && bound < changed);
  std::printf("[PASS] a drafted page stands beside the same words written plainly, within this card's own rounding\n");
}

std::shared_ptr<MuseJob> send(MuseScheduler& sched, const std::string& tools, const std::string& choice, int seed) {
  static uint64_t seq = 0;
  const auto json = "{" + tools + choice + R"("temperature":1,"seed":)" + std::to_string(seed) +
                    R"(,"max_tokens":90,"messages":[{"role":"user","content":")" + words(300, seed) + "\"}]}";
  auto req = parse_openai_chat_request(json, CliOptions{});
  Toks toks;
  for (auto id : kps::keel::tokenize(tokenizer(), req.prompt_str, false, true)) toks.push_back(static_cast<int32_t>(id));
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
  fresh_seat(test_a_drafted_page_stands_beside_the_same_words_written_plainly);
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
