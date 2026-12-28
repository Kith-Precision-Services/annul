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
  for (const bool thinks : {true, false}) {  // a word to the person first, thought about or not, and then the call
    Rule r(R"("tool_choice":"required",)");
    const std::string next = thinks ? "<|start|>assistant to=" : " to=";
    if (thinks) assert(r.draft(" to=self<|message|>") && r.draft(word) && r.draft(eom));
    assert(r.draft(next + "commentary<|message|>") && !r.draft(eom) && r.sample(eom) != eom);  // an empty word is none
    assert(r.draft(word));
    assert(!r.draft(eot) && r.sample(eot) != eot && r.draft(eom));  // which may not end the turn either
    assert(!r.draft(eot) && r.draft("<|start|>assistant to=read_file<|message|>") && r.draft(word) && r.draft(eot));
  }
  {
    Rule r(R"("tool_choice":"required",)");  // and "user" ends it: not before a call
    assert(r.draft(" to=commentary<|message|>") && r.draft(word) && r.draft(eom) && !r.draft("<|start|>assistant to=user<|message|>"));
  }
  std::printf("[PASS] a drafted word is judged as the mask would, in a header, a name and a body\n");
}

using Toks = std::vector<int32_t>;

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

// Single-slot and batched linear verify (used by prompt reuse) must capture and commit DFlash-2 taps for only the
// accepted prefix, keeping slot_dflash2_synced true and subsequent logits/drafts bit-identical to prefill_slot.
void test_linear_verify_keeps_dflash2_synced(kps::keel::MuseGlimmerEngine& engine) {
  using Engine = kps::keel::MuseGlimmerEngine;
  std::string err;
  Toks prefix(48);
  for (size_t i = 0; i < prefix.size(); ++i) prefix[i] = 6 + static_cast<int32_t>((i * 11 + 3) % 120);
  const Toks chain0 = {17, 29, 41, 53, 67, 79, 83, 97};
  const int32_t keep0 = 5;

  // Single-slot linear verify vs same-width prefill + rewind (same kernel road -> bit-exact target & DFlash-2 KV)
  engine.reset_slot(0);
  engine.reset_slot(1);
  int32_t next0 = 0, next1 = 0;
  assert(engine.prefill_slot(0, prefix, next0, nullptr, err));
  assert(engine.prefill_slot(1, prefix, next1, nullptr, err));
  assert(engine.slot_dflash2_synced(0) && engine.slot_dflash2_synced(1));

  std::vector<int32_t> am0;
  assert(engine.forward_linear_verify(0, chain0, nullptr, &am0, err));
  assert(engine.commit_linear_verify(
      0, static_cast<int32_t>(prefix.size()), static_cast<int32_t>(chain0.size()),
      std::span<const int32_t>(chain0.data(), static_cast<size_t>(keep0)), err));
  assert(engine.slot_pos(0) == static_cast<int32_t>(prefix.size()) + keep0);
  assert(engine.slot_dflash2_synced(0));

  assert(engine.prefill_slot(1, chain0, next1, nullptr, err));
  assert(engine.rewind_slot(1, static_cast<int32_t>(chain0.size()) - keep0));
  assert(engine.slot_pos(1) == static_cast<int32_t>(prefix.size()) + keep0);
  assert(engine.slot_dflash2_synced(1));

  const auto same_draft = [](const Engine::DFlash2TreeStepResult& a,
                             const Engine::DFlash2TreeStepResult& b) {
    assert(a.committed_tokens == b.committed_tokens);
    assert(a.next_anchor == b.next_anchor);
    assert(a.n_nodes == b.n_nodes);
    assert(a.n_accepted == b.n_accepted);
    assert(a.keep_count == b.keep_count);
  };

  std::vector<float> s0, s1;
  assert(engine.prefill_slot(0, Toks{chain0[static_cast<size_t>(keep0)]}, next0, &s0, err));
  assert(engine.prefill_slot(1, Toks{chain0[static_cast<size_t>(keep0)]}, next1, &s1, err));
  assert(s0 == s1);
  std::vector<Engine::DFlash2TreeStepResult> d0, d1;
  const Engine::DFlash2TreeBatchReq rq0{.slot_id = 0, .anchor_tok = next0, .max_nodes = 16};
  const Engine::DFlash2TreeBatchReq rq1{.slot_id = 1, .anchor_tok = next1, .max_nodes = 16};
  assert(engine.dflash2_tree_decode_batch(std::span(&rq0, 1), {}, d0, err));
  assert(engine.dflash2_tree_decode_batch(std::span(&rq1, 1), {}, d1, err));
  same_draft(d0[0], d1[0]);
  assert(engine.slot_dflash2_synced(0));

  // Single-slot linear-verify reference (tap_row_off=0) for chain_a (M=6) and chain_b (M=8),
  // compared directly against batched C=2 (M=14 <= 16, same gemv_multi road) with non-zero tap_row_off
  // on both committed tokens and DFlash-2 accepted counts.
  const Toks chain_a = {19, 31, 43, 59, 71, 89};
  const Toks chain_b = {23, 37, 47, 61, 73, 83, 97, 101};
  const int32_t keep_a = 3, keep_b = 6;
  auto reset_all_prefix = [&]() {
    for (int32_t s = 0; s < 4; ++s) {
      engine.reset_slot(s);
      int32_t nt = 0;
      assert(engine.prefill_slot(s, prefix, nt, nullptr, err));
    }
  };
  reset_all_prefix();
  assert(engine.forward_linear_verify(0, chain_a, nullptr, &am0, err));
  assert(engine.commit_linear_verify(
      0, static_cast<int32_t>(prefix.size()), static_cast<int32_t>(chain_a.size()),
      std::span<const int32_t>(chain_a.data(), static_cast<size_t>(keep_a)), err));
  assert(engine.forward_linear_verify(1, chain_b, nullptr, &am0, err));
  assert(engine.commit_linear_verify(
      1, static_cast<int32_t>(prefix.size()), static_cast<int32_t>(chain_b.size()),
      std::span<const int32_t>(chain_b.data(), static_cast<size_t>(keep_b)), err));
  int32_t ref_a = 0, ref_b = 0;
  std::vector<float> sa_single, sb_single;
  assert(engine.prefill_slot(0, Toks{55}, ref_a, &sa_single, err));
  assert(engine.prefill_slot(1, Toks{65}, ref_b, &sb_single, err));
  std::vector<Engine::DFlash2TreeStepResult> ds_a, ds_b;
  const Engine::DFlash2TreeBatchReq srq_a{.slot_id = 0, .anchor_tok = ref_a, .max_nodes = 16};
  const Engine::DFlash2TreeBatchReq srq_b{.slot_id = 1, .anchor_tok = ref_b, .max_nodes = 16};
  assert(engine.dflash2_tree_decode_batch(std::span(&srq_a, 1), {}, ds_a, err));
  assert(engine.dflash2_tree_decode_batch(std::span(&srq_b, 1), {}, ds_b, err));

  // Batched C=2 linear verify with swapped slot order (M=14, distinct tap_row_off:
  // slot 0 at off=0 vs slot 2 at off=8; slot 1 at off=6 vs slot 3 at off=0) -> bit-exact parity
  // with each other and with the single-slot reference above (both tokens and n_accepted).
  reset_all_prefix();
  const std::array<Engine::BatchedLinearVerifySlot, 2> breqs1 = {{
      {0, chain_a},
      {1, chain_b},
  }};
  const std::array<Engine::BatchedLinearVerifySlot, 2> breqs2 = {{
      {3, chain_b},
      {2, chain_a},
  }};
  std::vector<int32_t> bam;
  bool bsp = false;
  assert(engine.forward_linear_verify_batch(breqs1, nullptr, nullptr, bsp, &bam, err));
  assert(engine.commit_linear_verify(
      0, static_cast<int32_t>(prefix.size()), static_cast<int32_t>(chain_a.size()),
      std::span<const int32_t>(chain_a.data(), static_cast<size_t>(keep_a)), err));
  assert(engine.commit_linear_verify(
      1, static_cast<int32_t>(prefix.size()), static_cast<int32_t>(chain_b.size()),
      std::span<const int32_t>(chain_b.data(), static_cast<size_t>(keep_b)), err));
  assert(engine.slot_dflash2_synced(0) && engine.slot_dflash2_synced(1));

  assert(engine.forward_linear_verify_batch(breqs2, nullptr, nullptr, bsp, &bam, err));
  assert(engine.commit_linear_verify(
      3, static_cast<int32_t>(prefix.size()), static_cast<int32_t>(chain_b.size()),
      std::span<const int32_t>(chain_b.data(), chain_b.size()), err));
  assert(engine.commit_linear_verify(
      2, static_cast<int32_t>(prefix.size()), static_cast<int32_t>(chain_a.size()),
      std::span<const int32_t>(chain_a.data(), chain_a.size()), err));
  assert(engine.rewind_slot(3, static_cast<int32_t>(chain_b.size()) - keep_b));
  assert(engine.rewind_slot(2, static_cast<int32_t>(chain_a.size()) - keep_a));
  assert(engine.slot_dflash2_synced(2) && engine.slot_dflash2_synced(3));

  std::vector<float> sa0, sa1, sb0, sb1;
  assert(engine.prefill_slot(0, Toks{55}, ref_a, &sa0, err));
  assert(engine.prefill_slot(2, Toks{55}, ref_a, &sa1, err));
  assert(engine.prefill_slot(1, Toks{65}, ref_b, &sb0, err));
  assert(engine.prefill_slot(3, Toks{65}, ref_b, &sb1, err));
  assert(sa0 == sa1 && sb0 == sb1);
  assert(sa0 == sa_single && sb0 == sb_single);

  // Direct single-vs-batched check on non-zero tap_row_off slots (slot 2 off=8, slot 1 off=6),
  // using the same B=1 assistant road as ds_a/ds_b so accepted counts and tokens match bit-exact.
  std::vector<Engine::DFlash2TreeStepResult> db_a_one, db_b_one;
  const Engine::DFlash2TreeBatchReq brq_a_one{.slot_id = 2, .anchor_tok = ref_a, .max_nodes = 16};
  const Engine::DFlash2TreeBatchReq brq_b_one{.slot_id = 1, .anchor_tok = ref_b, .max_nodes = 16};
  assert(engine.dflash2_tree_decode_batch(std::span(&brq_a_one, 1), {}, db_a_one, err));
  assert(engine.dflash2_tree_decode_batch(std::span(&brq_b_one, 1), {}, db_b_one, err));
  same_draft(ds_a[0], db_a_one[0]);
  same_draft(ds_b[0], db_b_one[0]);
  assert(engine.rewind_slot(2, db_a_one[0].keep_count));
  assert(engine.rewind_slot(1, db_b_one[0].keep_count));
  assert(engine.slot_dflash2_synced(2) && engine.slot_dflash2_synced(1));

  std::vector<Engine::DFlash2TreeStepResult> db0, db1;
  const std::array<Engine::DFlash2TreeBatchReq, 2> brq0 = {{
      {.slot_id = 0, .anchor_tok = ref_a, .max_nodes = 16},
      {.slot_id = 1, .anchor_tok = ref_b, .max_nodes = 16},
  }};
  const std::array<Engine::DFlash2TreeBatchReq, 2> brq1 = {{
      {.slot_id = 2, .anchor_tok = ref_a, .max_nodes = 16},
      {.slot_id = 3, .anchor_tok = ref_b, .max_nodes = 16},
  }};
  assert(engine.dflash2_tree_decode_batch(brq0, {}, db0, err));
  assert(engine.dflash2_tree_decode_batch(brq1, {}, db1, err));
  assert(db0.size() == 2u && db1.size() == 2u);
  same_draft(db0[0], db1[0]);
  same_draft(db0[1], db1[1]);
  assert(engine.slot_dflash2_synced(0) && engine.slot_dflash2_synced(1));

  // Page reused (linear verify), then drafted (DFlash-2), then drafted words taken back (rewind_slot),
  // then reused again by a second turn (prefill_with_reuse + linear verify): bit-exact vs never drafted.
  engine.reset_slot(0);
  engine.reset_slot(1);
  assert(engine.prefill_slot(0, prefix, next0, nullptr, err));
  assert(engine.prefill_slot(1, prefix, next1, nullptr, err));
  assert(engine.forward_linear_verify(0, chain0, nullptr, &am0, err));
  assert(engine.commit_linear_verify(
      0, static_cast<int32_t>(prefix.size()), static_cast<int32_t>(chain0.size()),
      std::span<const int32_t>(chain0.data(), static_cast<size_t>(keep0)), err));
  assert(engine.forward_linear_verify(1, chain0, nullptr, &am0, err));
  assert(engine.commit_linear_verify(
      1, static_cast<int32_t>(prefix.size()), static_cast<int32_t>(chain0.size()),
      std::span<const int32_t>(chain0.data(), static_cast<size_t>(keep0)), err));

  // Slot 0 drafts and takes every drafted word back; slot 1 never drafts.
  std::vector<Engine::DFlash2TreeStepResult> taken_back;
  const Engine::DFlash2TreeBatchReq rq_tb{.slot_id = 0, .anchor_tok = chain0[static_cast<size_t>(keep0)], .max_nodes = 16};
  assert(engine.dflash2_tree_decode_batch(std::span(&rq_tb, 1), {}, taken_back, err));
  assert(taken_back[0].keep_count > 0);
  assert(engine.rewind_slot(0, taken_back[0].keep_count));
  assert(engine.slot_pos(0) == engine.slot_pos(1) && engine.slot_dflash2_synced(0));

  // Second turn reuses the kept page on both slots, then runs another linear verify and drafts on.
  Toks turn2 = prefix;
  turn2.insert(turn2.end(), chain0.begin(), chain0.begin() + keep0);
  const Toks turn2_suffix = {11, 22, 33, 44, 55, 66};
  turn2.insert(turn2.end(), turn2_suffix.begin(), turn2_suffix.end());
  int32_t cached0 = 0, cached1 = 0;
  std::vector<float> t2_s0, t2_s1;
  assert(engine.prefill_with_reuse(0, turn2, next0, cached0, &t2_s0, err));
  assert(engine.prefill_with_reuse(1, turn2, next1, cached1, &t2_s1, err));
  assert(cached0 == static_cast<int32_t>(prefix.size()) + keep0 && cached0 == cached1);
  assert(t2_s0 == t2_s1);

  const Toks chain2 = {13, 26, 39, 52, 65, 78};
  const int32_t keep2 = 4;
  assert(engine.forward_linear_verify(0, chain2, nullptr, &am0, err));
  assert(engine.commit_linear_verify(
      0, static_cast<int32_t>(turn2.size()), static_cast<int32_t>(chain2.size()),
      std::span<const int32_t>(chain2.data(), static_cast<size_t>(keep2)), err));
  assert(engine.forward_linear_verify(1, chain2, nullptr, &am0, err));
  assert(engine.commit_linear_verify(
      1, static_cast<int32_t>(turn2.size()), static_cast<int32_t>(chain2.size()),
      std::span<const int32_t>(chain2.data(), static_cast<size_t>(keep2)), err));
  assert(engine.slot_dflash2_synced(0) && engine.slot_dflash2_synced(1));
  std::vector<float> fin0, fin1;
  assert(engine.prefill_slot(0, Toks{chain2[static_cast<size_t>(keep2)]}, next0, &fin0, err));
  assert(engine.prefill_slot(1, Toks{chain2[static_cast<size_t>(keep2)]}, next1, &fin1, err));
  assert(fin0 == fin1);
  std::vector<Engine::DFlash2TreeStepResult> fd0, fd1;
  const Engine::DFlash2TreeBatchReq frq0{.slot_id = 0, .anchor_tok = next0, .max_nodes = 16};
  const Engine::DFlash2TreeBatchReq frq1{.slot_id = 1, .anchor_tok = next1, .max_nodes = 16};
  assert(engine.dflash2_tree_decode_batch(std::span(&frq0, 1), {}, fd0, err));
  assert(engine.dflash2_tree_decode_batch(std::span(&frq1, 1), {}, fd1, err));
  same_draft(fd0[0], fd1[0]);
  std::printf("[PASS] linear verify keeps DFlash-2 synced (single + batched C=2 + reuse-draft-rewind-reuse, bit-exact)\n");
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
  fresh_seat(test_linear_verify_keeps_dflash2_synced);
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
