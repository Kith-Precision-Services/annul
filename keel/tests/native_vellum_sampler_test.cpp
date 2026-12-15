// SPDX-License-Identifier: Apache-2.0
// Standalone ASan+UBSan unit tests for NativeInklingTool FSM (Required + Lazy Auto,
// MaskMemo + MaskPlan) and Clean-Room Apache-2.0 NativeVellumSampler (temp, top_k,
// top_p, min_p, grammar_first, reasoning_budget_tokens=0, greedy & Leviathan
// speculative verification).
#include "kps/keel/native_inkling_tool.hpp"
#include "kps/keel/native_vellum_sampler.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace kps::keel;

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error("FAIL: " + msg);
}

// Build an in-memory Inkling2 TokenizerTable covering all 256 bytes, multi-char
// JSON/tool tokens, and the Inkling2 control token set.
struct TestVocab {
  TokenizerTable tok;
  std::shared_ptr<const NativeInklingVocabulary> ink;
  std::uint32_t id_endoftext{0};
  std::uint32_t id_msg_model{0};
  std::uint32_t id_content_text{0};
  std::uint32_t id_end_sampling{0};
  std::uint32_t id_content_thinking{0};
  std::uint32_t id_end_message{0};
  std::uint32_t id_invoke_tool_json{0};
  std::uint32_t id_unused{0};
  std::uint32_t id_double_close{0};     // "}}"
  std::uint32_t id_args_open{0};        // "\",\"args\":{"
  std::uint32_t id_read_file{0};        // "read_file"
  std::uint32_t id_write_file{0};       // "write_file"
  std::uint32_t id_hello{0};            // "hello"
};

TestVocab make_test_vocab(std::size_t pad_extra_normal = 0) {
  TestVocab tv;
  tv.tok.model = "gpt2";
  tv.tok.pre = "inkling2";

  // 256 GPT-2 byte pieces
  std::array<bool, 256> direct{};
  auto mark = [&](int lo, int hi) {
    for (int b = lo; b <= hi; ++b) direct[static_cast<std::size_t>(b)] = true;
  };
  mark('!', '~');
  mark(0xA1, 0xAC);
  mark(0xAE, 0xFF);
  auto utf8_of = [](unsigned int cp) {
    std::string s;
    if (cp < 0x80) {
      s.push_back(static_cast<char>(cp));
    } else {
      s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
  };
  unsigned int extra = 0;
  for (int b = 0; b < 256; ++b) {
    const auto ub = static_cast<std::size_t>(b);
    tv.tok.tokens.push_back(direct[ub] ? utf8_of(static_cast<unsigned int>(b))
                                       : utf8_of(0x100 + extra));
    tv.tok.token_types.push_back(static_cast<std::uint8_t>(TokenType::Normal));
    if (!direct[ub]) ++extra;
  }

  auto add_normal = [&](const std::string& p) -> std::uint32_t {
    const auto id = static_cast<std::uint32_t>(tv.tok.tokens.size());
    tv.tok.tokens.push_back(p);
    tv.tok.token_types.push_back(static_cast<std::uint8_t>(TokenType::Normal));
    return id;
  };
  auto add_ctrl = [&](const std::string& p) -> std::uint32_t {
    const auto id = static_cast<std::uint32_t>(tv.tok.tokens.size());
    tv.tok.tokens.push_back(p);
    tv.tok.token_types.push_back(static_cast<std::uint8_t>(TokenType::Control));
    return id;
  };

  tv.id_double_close = add_normal("}}");
  tv.id_args_open = add_normal("\",\"args\":{");
  tv.id_read_file = add_normal("read_file");
  tv.id_write_file = add_normal("write_file");
  tv.id_hello = add_normal("hello");

  for (std::size_t i = 0; i < pad_extra_normal; ++i) {
    add_normal("tok_" + std::to_string(i));
  }

  tv.id_unused = add_ctrl("<|unused|>");
  tv.id_endoftext = add_ctrl("<|endoftext|>");
  tv.id_msg_model = add_ctrl("<|message_model|>");
  tv.id_content_text = add_ctrl("<|content_text|>");
  tv.id_end_sampling = add_ctrl("<|content_model_end_sampling|>");
  tv.id_content_thinking = add_ctrl("<|content_thinking|>");
  tv.id_end_message = add_ctrl("<|end_message|>");
  tv.id_invoke_tool_json = add_ctrl("<|content_invoke_tool_json|>");

  tv.tok.eos_id = tv.id_end_sampling;
  tv.tok.eos_known = true;
  tv.tok.eot_id = tv.id_end_sampling;
  tv.tok.eot_known = true;
  tv.tok.pad_id = tv.id_endoftext;
  tv.tok.pad_known = true;

  finalize_tokenizer_table(&tv.tok);
  tv.ink = std::make_shared<const NativeInklingVocabulary>(
      build_inkling_constraint_vocabulary(tv.tok));
  return tv;
}

std::vector<NativeInklingToolSpec> make_tools() {
  NativeInklingToolSpec read_spec;
  read_spec.name = "read_file";
  read_spec.schema_json =
      R"({"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer","minimum":1,"maximum":100}},"required":["path"],"additionalProperties":false})";
  read_spec.schema = native_compile_tool_schema(read_spec.schema_json);

  NativeInklingToolSpec write_spec;
  write_spec.name = "write_file";
  write_spec.schema_json =
      R"({"type":"object","properties":{"path":{"type":"string","minLength":1},"body":{"type":"string"}},"required":["path","body"],"additionalProperties":false})";
  write_spec.schema = native_compile_tool_schema(write_spec.schema_json);

  return {read_spec, write_spec};
}

void test_inkling_tool_required_and_memo() {
  const auto tv = make_test_vocab();
  NativeInklingConstraintOwner owner(
      {"vellum-test", 1, 1}, tv.ink, make_tools(), InklingToolMode::Required,
      /*allow_thinking=*/true);

  require(owner.is_active(), "Required mode must be active at token 0");
  require(!owner.accepting(), "Required mode cannot accept before tool call");
  require(owner.is_token_allowed(tv.id_msg_model), "<|message_model|> allowed first");
  require(!owner.is_token_allowed(tv.id_end_sampling), "EOG disallowed initially");
  require(!owner.is_token_allowed(tv.id_content_text), "<|content_text|> disallowed in Required");
  require(!owner.is_token_allowed(tv.id_unused), "unused control disallowed");

  // Optional thinking block with literal '<' and MaskMemo hits.
  require(owner.accept_token(tv.id_msg_model), "accept <|message_model|>");
  require(owner.is_token_allowed(tv.id_content_thinking), "thinking allowed");
  require(owner.is_token_allowed(tv.id_read_file), "read_file header allowed");
  require(owner.is_token_allowed(tv.id_invoke_tool_json), "bare invoke tag allowed");
  require(owner.accept_token(tv.id_content_thinking), "enter thinking");

  const auto m0 = owner.allowed_words();
  require(m0[tv.id_end_message / 32] & (1u << (tv.id_end_message % 32)),
          "empty thinking close <|end_message|> must be allowed");
  require(!(m0[tv.id_content_text / 32] & (1u << (tv.id_content_text % 32))),
          "foreign <|content_text|> must be blocked inside thinking");
  require(owner.accept_token(tv.id_hello), "thinking word 1");
  const auto m1 = owner.allowed_words();
  require(m1 == m0, "thinking MaskMemo must match");
  require(owner.mask_memo_stats().thinking_cached &&
              owner.mask_memo_stats().hits >= 1,
          "thinking MaskMemo hit expected");

  // Literal '<' inside thinking followed by space is valid; '<|' foreign is blocked.
  const auto lt_id = static_cast<std::uint32_t>(tv.tok.piece_to_id.at("<"));
  const auto sp_id = static_cast<std::uint32_t>(tv.tok.piece_to_id.at("\xC4\xA0"));
  require(owner.accept_token(lt_id), "literal '<' in thinking");
  require(owner.accept_token(sp_id), "space after '<' in thinking");
  require(owner.accept_token(tv.id_end_message), "close thinking block");
  require(owner.thinking() == "hello< ", "thinking text captured");

  // Now emit tool call using multi-terminal tokens ("\",\"args\":{" and "}}").
  require(owner.accept_token(tv.id_msg_model), "tool <|message_model|>");
  require(owner.accept_token(tv.id_read_file), "tool header read_file");
  require(owner.accept_token(tv.id_invoke_tool_json), "tool invoke tag");

  // Speculative MaskPlan over a prefix of the JSON payload.
  const auto prefix_ids = tokenize(tv.tok, "{\"name\":\"read_file", false, false);
  std::vector<std::uint32_t> proposal(prefix_ids.begin(), prefix_ids.end());
  const auto plan = owner.plan_masks(proposal, /*remaining_output=*/32);
  require(plan.has_value() && owner.owns(*plan), "MaskPlan created and owned");
  require(plan->draft().size() == proposal.size(), "full valid prefix planned");

  // Commit verified prefix via prepare_verified.
  std::vector<std::uint32_t> verified = proposal;
  verified.push_back(tv.id_args_open);  // multi-terminal "\",\"args\":{"
  auto trial = owner.prepare_verified(*plan, verified);
  require(trial.has_value(), "prepare_verified must accept multi-terminal args open");
  require(owner.commit(*trial), "commit verified prefix");
  require(!owner.owns(*plan), "stale MaskPlan invalidated after commit");

  // Emit unbounded string argument value and verify MaskMemo body cache hits.
  const auto path_key = tokenize(tv.tok, "\"path\":\"", false, false);
  for (auto id : path_key) require(owner.accept_token(static_cast<std::uint32_t>(id)), "path key");
  const auto s_mask0 = owner.allowed_words();

  // Regression (#48/#50/#52): protocol control tokens MUST be masked out inside
  // JSON Phase::Args string values (both in allowed_words, is_token_allowed,
  // prepare, and sampler decoy selection), while ordinary text tokens remain legal.
  for (std::uint32_t ctrl_id : {tv.id_content_text, tv.id_content_thinking, tv.id_msg_model,
                                tv.id_invoke_tool_json, tv.id_end_message, tv.id_end_sampling,
                                tv.id_endoftext, tv.id_unused}) {
    require(!owner.is_token_allowed(ctrl_id),
            "protocol control token must be disallowed inside JSON string value");
    require(!(s_mask0[ctrl_id / 32] & (1u << (ctrl_id % 32))),
            "protocol control token bit must be 0 in allowed_words inside JSON string value");
    require(!owner.prepare({ctrl_id}).has_value(),
            "prepare must reject protocol control token inside JSON string value");
  }
  {
    VellumSamplerParams dp;
    dp.temperature = 0.0f;
    dp.grammar_first = true;
    NativeVellumSampler decoy_sampler(tv.tok.vocab, dp, &owner);
    std::vector<float> decoy_logits(tv.tok.vocab, -50.0f);
    decoy_logits[tv.id_content_text] = 100.0f;
    decoy_logits[tv.id_content_thinking] = 99.0f;
    decoy_logits[tv.id_end_message] = 98.0f;
    decoy_logits[tv.id_hello] = 2.0f;
    require(decoy_sampler.sample_logits(decoy_logits.data(), decoy_logits.size()) == tv.id_hello,
            "sampler must mask control token decoys inside JSON Phase::Args");
    const auto vres = decoy_sampler.verify_draft(
        decoy_logits.data(), decoy_logits.size(), tv.id_content_text,
        {{tv.id_content_text, 0.99f}, {tv.id_hello, 0.01f}});
    require(!vres.accepted && vres.token == tv.id_hello,
            "verify_draft must reject control token draft inside JSON Phase::Args");
  }

  require(owner.accept_token(tv.id_hello), "string val chunk 1");
  const auto s_mask1 = owner.allowed_words();
  require(s_mask0 == s_mask1, "typed unbounded string MaskMemo must hit");
  require(owner.mask_memo_stats().body_entries >= 1 &&
              owner.mask_memo_stats().hits >= 2,
          "body MaskMemo hit expected");

  // Reject out-of-range integer (limit: 999 > max 100) transactionally!
  const auto bad_limit = tokenize(tv.tok, "\",\"limit\":999", false, false);
  std::vector<std::uint32_t> bad_ids(bad_limit.begin(), bad_limit.end());
  require(!owner.prepare(bad_ids).has_value(),
          "integer > maximum must be rejected transactionally");

  // Accept valid integer + multi-terminal "}}" closing BOTH args and outer object!
  const auto good_tail = tokenize(tv.tok, "\",\"limit\":42", false, false);
  for (auto id : good_tail) require(owner.accept_token(static_cast<std::uint32_t>(id)), "valid limit");
  require(owner.accept_token(tv.id_double_close), "multi-terminal '}}' closes args + outer");
  require(!owner.accepting(), "cannot accept before <|end_message|>");
  require(!owner.is_token_allowed(tv.id_end_sampling), "EOG still blocked before <|end_message|>");
  require(owner.accept_token(tv.id_end_message), "final <|end_message|>");
  require(owner.accepting(), "accepting after <|end_message|>");
  require(owner.selected_name() == "read_file", "selected tool name");
  require(owner.arguments() == "{\"path\":\"hello\",\"limit\":42}", "exact arguments");
  require(native_tool_schema_accepts(*make_tools()[0].schema, owner.arguments()),
          "final arguments pass full schema validator");
  require(owner.is_token_allowed(tv.id_end_sampling), "EOG 200006 legal");
  require(owner.is_token_allowed(tv.id_endoftext), "EOG 199999 legal");
  require(owner.accept_token(tv.id_end_sampling), "commit EOG");
  require(owner.ended(), "owner ended after EOG");

  std::cout << "PASS native_inkling_tool required + MaskMemo + MaskPlan\n";
}

void test_inkling_tool_auto_lazy() {
  const auto tv = make_test_vocab();

  // Case 1: Pure text turn in Auto mode (never triggers grammar).
  {
    NativeInklingConstraintOwner owner(
        {"vellum-test", 2, 1}, tv.ink, make_tools(), InklingToolMode::Auto);
    require(!owner.is_active(), "Auto starts dormant");
    require(owner.accepting(), "Auto dormant allows EOG");
    for (std::uint32_t id :
         {tv.id_msg_model, tv.id_content_text, tv.id_hello, tv.id_end_message,
          tv.id_end_sampling}) {
      require(owner.accept_token(id), "pure text token in Auto");
    }
    require(!owner.is_active() && owner.ended(), "pure text ended cleanly");
  }

  // Case 2: Narration followed by lazy <|content_invoke_tool_json|> trigger.
  {
    NativeInklingConstraintOwner owner(
        {"vellum-test", 3, 1}, tv.ink, make_tools(), InklingToolMode::Auto);
    require(owner.accept_token(tv.id_msg_model), "narration role");
    require(owner.accept_token(tv.id_content_text), "narration text tag");
    require(owner.accept_token(tv.id_hello), "narration word");
    require(owner.accept_token(tv.id_end_message), "narration end");
    require(!owner.is_active(), "still dormant after narration");

    // Emit header + tool name + trigger!
    require(owner.accept_token(tv.id_msg_model), "tool role");
    require(owner.accept_token(tv.id_write_file), "tool header write_file");
    require(!owner.is_active(), "still dormant before trigger token");
    require(owner.accept_token(tv.id_invoke_tool_json), "lazy trigger activates FSM");
    require(owner.is_active(), "Auto must now be ACTIVE");
    require(!owner.accepting(), "EOG now blocked until complete tool JSON");
    require(!owner.is_token_allowed(tv.id_end_sampling), "EOG masked out");

    // Header bound to write_file, so "name":"read_file" must be rejected!
    const auto wrong_name = tokenize(tv.tok, "{\"name\":\"read_file\"", false, false);
    std::vector<std::uint32_t> wrong_ids(wrong_name.begin(), wrong_name.end());
    require(!owner.prepare(wrong_ids).has_value(),
            "header-bound Auto mode must reject mismatched tool name");

    // Valid write_file payload succeeds.
    const auto good_payload =
        tokenize(tv.tok, "{\"name\":\"write_file\",\"args\":{\"path\":\"a\",\"body\":\"b\"}}",
                 false, false);
    for (auto id : good_payload) {
      require(owner.accept_token(static_cast<std::uint32_t>(id)), "write_file payload token");
    }
    require(owner.accept_token(tv.id_end_message), "tool end_message");
    require(owner.accepting() && owner.selected_name() == "write_file",
            "Auto tool call complete");
    require(owner.arguments() == "{\"path\":\"a\",\"body\":\"b\"}", "Auto args exact");
    require(owner.accept_token(tv.id_end_sampling), "EOG after Auto tool");
  }

  std::cout << "PASS native_inkling_tool lazy auto trigger + header binding\n";
}

void test_sampler_validation_greedy_and_clone() {
  const std::size_t V = 16;
  std::vector<float> logits(V, -10.0f);
  logits[3] = 2.5f;
  logits[7] = 2.5f;  // exact tie -> lowest ID (3) wins
  logits[1] = std::numeric_limits<float>::quiet_NaN();
  logits[2] = std::numeric_limits<float>::infinity();

  VellumSamplerParams greedy_params;
  greedy_params.temperature = 0.0f;
  NativeVellumSampler greedy(V, greedy_params);
  require(greedy.sample_logits(logits.data(), V) == 3,
          "greedy must skip NaN/Inf and break exact ties by lowest ID");

  // Exact greedy verification
  const auto v_hit = greedy.verify_draft(logits.data(), V, 3, {{3, 1.0f}});
  require(v_hit.accepted && v_hit.token == 3, "greedy verify match");
  const auto v_miss = greedy.verify_draft(logits.data(), V, 7, {{7, 1.0f}});
  require(!v_miss.accepted && v_miss.token == 3, "greedy verify mismatch returns argmax");

  // Short logit row refusal
  bool refused = false;
  try {
    (void)greedy.sample_logits(logits.data(), V - 1);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  require(refused, "short logit row must throw std::invalid_argument");

  // Seeded clone determinism
  VellumSamplerParams stoch;
  stoch.temperature = 0.85f;
  stoch.min_p = 0.05f;
  stoch.seed = 42;
  logits[1] = -2.0f;
  logits[2] = 1.5f;
  logits[5] = 2.0f;
  NativeVellumSampler s1(V, stoch);
  NativeVellumSampler s2 = s1.clone();
  for (int i = 0; i < 50; ++i) {
    require(s1.sample_logits(logits.data(), V) ==
                s2.sample_logits(logits.data(), V),
            "cloned sampler must produce identical token sequence");
  }

  std::cout << "PASS sampler validation + exact greedy + clone determinism\n";
}

void test_sampler_filters_and_grammar_modes() {
  const std::size_t V = 10;
  std::vector<float> logits = {10.0f, 9.0f, 8.0f, 5.0f, 1.0f, 0.0f, -5.0f, -5.0f, -5.0f, -5.0f};

  // min_p = 0.2 before temp: cutoff = 10 + log(0.2) ~= 8.3906 -> only {0 (10.0), 1 (9.0)} survive.
  {
    VellumSamplerParams p;
    p.temperature = 1.0f;
    p.min_p = 0.2f;
    p.seed = 7;
    NativeVellumSampler s(V, p);
    (void)s.sample_logits(logits.data(), V);
    const auto& dist = s.last_distribution();
    require(dist.size() == 2 && dist[0].token == 0 && dist[1].token == 1,
            "min_p=0.2 must keep exactly tokens 0 and 1");
    const double e0 = 1.0;
    const double e1 = std::exp(-1.0);
    require(std::abs(dist[0].prob - e0 / (e0 + e1)) < 1e-6, "exact softmax p0");
    require(std::abs(dist[1].prob - e1 / (e0 + e1)) < 1e-6, "exact softmax p1");
  }

  // top_k = 3, top_p = 0.7: softmax(10,9,8) => p0 ~= 0.6652, p1 ~= 0.2447 -> cum >= 0.7 at idx 1 -> 2 tokens!
  {
    VellumSamplerParams p;
    p.temperature = 1.0f;
    p.top_k = 3;
    p.top_p = 0.7f;
    p.seed = 9;
    NativeVellumSampler s(V, p);
    (void)s.sample_logits(logits.data(), V);
    const auto& dist = s.last_distribution();
    require(dist.size() == 2 && dist[0].token == 0 && dist[1].token == 1,
            "top_k=3 + top_p=0.7 must truncate to 2 tokens");
    double sum = 0.0;
    for (const auto& c : dist) sum += c.prob;
    require(std::abs(sum - 1.0) < 1e-9, "renormalized top_p must sum to 1");
  }

  // grammar_first=true AND grammar_first=false retry both enforce Inkling grammar.
  const auto tv = make_test_vocab();
  for (bool gfirst : {true, false}) {
    NativeInklingConstraintOwner owner(
        {"vellum-test", 10 + unsigned(gfirst), 1}, tv.ink, make_tools(),
        InklingToolMode::Required);
    VellumSamplerParams p;
    p.temperature = 0.85f;
    p.min_p = 0.05f;
    p.grammar_first = gfirst;
    p.seed = 123;
    NativeVellumSampler sampler(tv.tok.vocab, p, &owner);

    std::vector<float> row(tv.tok.vocab, -50.0f);
    // Give huge logit to illegal token (id_hello), modest logit to legal token (id_msg_model).
    row[tv.id_hello] = 100.0f;
    row[tv.id_msg_model] = 1.0f;
    const std::uint32_t chosen = sampler.sample_logits(row.data(), row.size());
    require(chosen == tv.id_msg_model,
            "both grammar_first=true and grammar_first=false retry must enforce grammar");
  }

  std::cout << "PASS sampler filters (min_p/top_k/top_p/temp) + grammar_first/retry\n";
}

void test_reasoning_budget_zero_and_positive() {
  const auto tv = make_test_vocab();

  // Case 1: reasoning_budget_tokens=0 + tools_allowed=false -> forces {<|end_message|>, <|content_text|>}
  // Single-use + forbid_thinking_reentry=true.
  {
    VellumSamplerParams p;
    p.temperature = 0.85f;
    p.min_p = 0.05f;
    p.seed = 5;
    p.reasoning_budget_tokens = 0;
    p.reasoning_start_tokens = {tv.id_content_thinking};
    p.reasoning_end_tokens = {tv.id_end_message};
    p.reasoning_forced_tokens = {tv.id_end_message, tv.id_content_text};
    p.reasoning_single_use = true;
    p.forbid_thinking_reentry = true;

    NativeVellumSampler sampler(tv.tok.vocab, p);

    // Prompt tokens with apply_constraints=false must NOT trigger FSM!
    require(sampler.accept(tv.id_content_thinking, /*apply_constraints=*/false),
            "prompt thinking token ignored");
    require(sampler.reasoning_fsm().state() == VellumReasoningBudgetFsm::State::Idle,
            "prompt token must keep reasoning FSM Idle");

    // Generated <|content_thinking|> immediately transitions to Forcing!
    require(sampler.accept(tv.id_content_thinking, true), "generated thinking start");
    require(sampler.reasoning_fsm().state() == VellumReasoningBudgetFsm::State::Forcing,
            "budget=0 enters Forcing immediately");

    std::vector<float> row(tv.tok.vocab, -10.0f);
    row[tv.id_hello] = 50.0f;  // huge logit on non-forced token

    // Step 1: forced <|end_message|> (also tested via verify_draft!)
    const auto v1 = sampler.verify_draft(row.data(), row.size(), tv.id_hello,
                                         {{tv.id_hello, 1.0f}});
    require(!v1.accepted && v1.token == tv.id_end_message,
            "verify_draft must reject non-forced draft and return <|end_message|>");
    require(sampler.accept(v1.token, true), "accept forced <|end_message|>");

    // Step 2: forced <|content_text|>
    const auto v2 = sampler.verify_draft(row.data(), row.size(), tv.id_content_text,
                                         {{tv.id_content_text, 1.0f}});
    require(v2.accepted && v2.token == tv.id_content_text,
            "verify_draft accepts matching forced <|content_text|>");
    require(sampler.accept(v2.token, true), "accept forced <|content_text|>");
    require(sampler.reasoning_fsm().state() == VellumReasoningBudgetFsm::State::Done,
            "single-use FSM transitions to Done");

    // Re-entry forbidden: even if <|content_thinking|> has highest logit, it is masked out!
    row[tv.id_content_thinking] = 200.0f;
    row[tv.id_hello] = 10.0f;
    const std::uint32_t next = sampler.sample_logits(row.data(), row.size());
    require(next == tv.id_hello,
            "forbid_thinking_reentry must mask <|content_thinking|> after Done");
  }

  // Case 2: reasoning_budget_tokens=2 counts 2 tokens then forces close.
  {
    VellumSamplerParams p;
    p.temperature = 0.0f;
    p.reasoning_budget_tokens = 2;
    p.reasoning_start_tokens = {tv.id_content_thinking};
    p.reasoning_end_tokens = {tv.id_end_message};
    p.reasoning_forced_tokens = {tv.id_end_message};
    NativeVellumSampler sampler(tv.tok.vocab, p);

    std::vector<float> row(tv.tok.vocab, -10.0f);
    row[tv.id_hello] = 5.0f;

    require(sampler.accept(tv.id_content_thinking, true), "enter thinking");
    require(sampler.sample_logits(row.data(), row.size()) == tv.id_hello, "budget tok 1");
    require(sampler.accept(tv.id_hello, true), "accept tok 1");
    require(sampler.sample_logits(row.data(), row.size()) == tv.id_hello, "budget tok 2");
    require(sampler.accept(tv.id_hello, true), "accept tok 2 -> budget exhausted");
    require(sampler.sample_logits(row.data(), row.size()) == tv.id_end_message,
            "must force <|end_message|> after budget=2 exhausted");
  }

  std::cout << "PASS reasoning_budget_tokens=0 single-use + forbid_reentry + budget=2\n";
}

void test_leviathan_speculative_unbiasedness() {
  const std::size_t V = 8;
  // Target logits -> exact softmax p at temp=1.0
  const std::vector<float> logits = {2.2f, 1.5f, 0.9f, 0.4f, -0.2f, -1.0f, -2.0f, -3.0f};
  std::vector<double> p(V, 0.0);
  double zsum = 0.0;
  for (std::size_t i = 0; i < V; ++i) {
    p[i] = std::exp(static_cast<double>(logits[i]) - 2.2);
    zsum += p[i];
  }
  for (double& x : p) x /= zsum;

  // 1) Identical q == p must yield 100% acceptance across 10,000 draws.
  {
    std::vector<VellumProposalEntry> q_exact;
    for (std::size_t i = 0; i < V; ++i) {
      q_exact.push_back({static_cast<std::uint32_t>(i), static_cast<float>(p[i])});
    }
    VellumSamplerParams params;
    params.temperature = 1.0f;
    params.seed = 101;
    NativeVellumSampler sampler(V, params);
    VellumDeterministicRng draft_rng(202);
    std::size_t accepted = 0;
    for (int t = 0; t < 10000; ++t) {
      const double u = draft_rng.next_uniform();
      double cum = 0.0;
      std::uint32_t d = static_cast<std::uint32_t>(V - 1);
      for (std::size_t i = 0; i < V; ++i) {
        cum += p[i];
        if (u < cum) {
          d = static_cast<std::uint32_t>(i);
          break;
        }
      }
      const auto res = sampler.verify_draft(logits.data(), V, d, q_exact);
      if (res.accepted) ++accepted;
    }
    require(accepted >= 9998, "identical q==p must accept ~100% (got " +
                                  std::to_string(accepted) + "/10000)");
  }

  // 2) Deliberately mismatched q != p: verify marginal output distribution == p
  //    AND empirical acceptance rate == sum_x min(p(x), q(x))!
  {
    const std::vector<double> q_prob = {0.10, 0.35, 0.05, 0.25, 0.15, 0.05, 0.05, 0.00};
    std::vector<VellumProposalEntry> q_entries;
    for (std::size_t i = 0; i < V; ++i) {
      if (q_prob[i] > 0.0) {
        q_entries.push_back({static_cast<std::uint32_t>(i), static_cast<float>(q_prob[i])});
      }
    }
    double expected_accept = 0.0;
    for (std::size_t i = 0; i < V; ++i) expected_accept += std::min(p[i], q_prob[i]);

    VellumSamplerParams params;
    params.temperature = 1.0f;
    params.seed = 777;
    NativeVellumSampler sampler(V, params);
    VellumDeterministicRng draft_rng(888);

    constexpr int kTrials = 120000;
    std::vector<int> counts(V, 0);
    int total_accept = 0;
    for (int t = 0; t < kTrials; ++t) {
      const double u = draft_rng.next_uniform();
      double cum = 0.0;
      std::uint32_t d = 0;
      for (std::size_t i = 0; i < V; ++i) {
        cum += q_prob[i];
        if (u < cum) {
          d = static_cast<std::uint32_t>(i);
          break;
        }
      }
      const auto res = sampler.verify_draft(logits.data(), V, d, q_entries);
      if (res.accepted) ++total_accept;
      ++counts[res.token];
    }

    const double emp_accept = static_cast<double>(total_accept) / kTrials;
    double max_err = 0.0;
    for (std::size_t i = 0; i < V; ++i) {
      const double emp_p = static_cast<double>(counts[i]) / kTrials;
      max_err = std::max(max_err, std::abs(emp_p - p[i]));
    }
    require(std::abs(emp_accept - expected_accept) < 0.006,
            "acceptance rate diverged from sum min(p, q): emp=" +
                std::to_string(emp_accept) + " exp=" + std::to_string(expected_accept));
    require(max_err < 0.006,
            "marginal distribution diverged from target p: max_err=" + std::to_string(max_err));

    std::cout << "PASS Leviathan speculative verification (emp_acc=" << emp_accept
              << ", exp_acc=" << expected_accept << ", L_inf_err=" << max_err << ")\n";
  }

  // 3) Grammar-blocked draft token (p(d)=0 under active grammar) must ALWAYS reject
  //    and emit a grammar-legal residual token!
  {
    const auto tv = make_test_vocab();
    NativeInklingConstraintOwner owner(
        {"vellum-test", 99, 1}, tv.ink, make_tools(), InklingToolMode::Required);
    VellumSamplerParams params;
    params.temperature = 0.85f;
    params.min_p = 0.05f;
    params.grammar_first = true;
    params.seed = 314;
    NativeVellumSampler sampler(tv.tok.vocab, params, &owner);

    std::vector<float> row(tv.tok.vocab, -10.0f);
    row[tv.id_hello] = 20.0f;      // illegal at Required token 0
    row[tv.id_msg_model] = 2.0f;   // only legal token at Required token 0
    const auto res = sampler.verify_draft(
        row.data(), row.size(), tv.id_hello,
        {{tv.id_hello, 0.9f}, {tv.id_msg_model, 0.1f}});
    require(!res.accepted && res.token == tv.id_msg_model,
            "grammar-blocked draft must be rejected and replaced by legal residual token");
  }
}

void test_vellum_200k_scale_fast_path() {
  // Exercise compact grammar_first min-p over a full 200,058-token Vellum-sized vocab.
  const std::size_t extra = 200058 - 256 - 5 - 8;
  const auto tv = make_test_vocab(extra);
  require(tv.tok.vocab == 200058, "vocab must be exact Vellum size 200058");

  NativeInklingConstraintOwner owner(
      {"vellum-200k", 1, 1}, tv.ink, make_tools(), InklingToolMode::Required);
  VellumSamplerParams params;
  params.temperature = 0.85f;
  params.min_p = 0.05f;
  params.top_p = 1.0f;
  params.top_k = 0;
  params.grammar_first = true;
  params.seed = 17;
  NativeVellumSampler sampler(tv.tok.vocab, params, &owner);

  std::vector<float> row(tv.tok.vocab, -12.0f);
  row[tv.id_msg_model] = 8.0f;
  row[tv.id_content_thinking] = 7.5f;
  row[tv.id_hello] = 7.2f;
  row[tv.id_read_file] = 7.0f;

  const auto t0 = std::chrono::steady_clock::now();
  const std::uint32_t tok0 = sampler.sample_logits(row.data(), row.size());
  require(tok0 == tv.id_msg_model, "200K Required step 0 must select <|message_model|>");
  require(sampler.accept(tok0, true), "accept <|message_model|>");
  const std::uint32_t tok1 = sampler.sample_logits(row.data(), row.size());
  require(tok1 == tv.id_content_thinking || tok1 == tv.id_read_file,
          "200K Required step 1 legal");
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
  std::cout << "PASS vellum 200,058-vocab grammar_first compact min-p (" << ms
            << " ms for 2 full steps)\n";
}

void test_top_k_two_stage_cutoff_exactness() {
  // 1. Realistic 201K-vocab Hearth Ballroom profile (temp=1.0, top_p=1.0, top_k=100, min_p=0.0)
  //    where >= 100 tokens lie above max_logit - 28*temp: verifies exact top-100 retention.
  {
    VellumSamplerParams params;
    params.temperature = 1.0f;
    params.top_p = 1.0f;
    params.top_k = 100;
    params.min_p = 0.0f;
    params.seed = 42;
    NativeVellumSampler sampler(201088, params);

    std::vector<float> logits(201088, -40.0f);
    for (int i = 0; i < 150; ++i) {
      logits[static_cast<std::size_t>(1000 + i * 7)] = 10.0f - 0.05f * static_cast<float>(i);
    }
    const std::uint32_t tok = sampler.sample_logits(logits.data(), logits.size());
    require(sampler.last_distribution().size() == 100u,
            "top_k=100 must keep exactly 100 candidates on 201K vocab");
    require(sampler.last_distribution().front().token == 1000u,
            "top_k=100 highest candidate must be token 1000");
    require(sampler.last_distribution().back().token == 1000u + 99u * 7u,
            "top_k=100 100th candidate must be token 1693");
    require(tok >= 1000u && tok <= 1000u + 99u * 7u, "sampled token must be in top-100");
  }

  // 2. Extreme synthetic fallback where fewer than top_k tokens exceed max - 28*temp:
  //    verifies exact fallback collects the full top-k set without truncation.
  {
    VellumSamplerParams params;
    params.temperature = 1.0f;
    params.top_p = 1.0f;
    params.top_k = 5;
    params.min_p = 0.0f;
    params.seed = 7;
    NativeVellumSampler sampler(64, params);

    std::vector<float> logits(64, -100.0f);
    logits[3] = 50.0f;    // only 1 token above 50 - 28 = 22
    logits[11] = -10.0f;  // below cutoff, still must be in top-5!
    logits[17] = -20.0f;
    logits[23] = -30.0f;
    logits[29] = -40.0f;
    (void)sampler.sample_logits(logits.data(), logits.size());
    require(sampler.last_distribution().size() == 5u,
            "top_k=5 extreme tail fallback must still retain all 5 top tokens");
    require(sampler.last_distribution()[0].token == 3u &&
                sampler.last_distribution()[1].token == 11u &&
                sampler.last_distribution()[4].token == 29u,
            "top_k=5 extreme tail fallback order must be exact");
  }

  std::cout << "PASS top_k two-stage cutoff exactness (201K fast path + extreme fallback)\n";
}

}  // namespace

static void test_dry() {
  const float raw[] = {-8, -8, -8, 3, 2};
  auto check = [&](VellumSamplerParams p, uint32_t want) {
    NativeVellumSampler s(5, p);
    for (auto id : {0,1,2,3}) s.accept(id, false);
    for (auto id : {0,1,2}) s.accept(id);
    require(s.sample_logits(raw, 5) == want, "DRY target");
    const auto vr = s.verify_draft(raw, 5, 3, {{3,1}});
    require(vr.token == want && vr.accepted == (want == 3), "DRY verifier");
    require(s.sample_logits(raw, 5) == want && raw[3] == 3, "no speculative history or logit mutation");
  };
  VellumSamplerParams p;
  check(p,3);
  p.dry.multiplier = 0.8f;
  check(p,4);
  p.temperature = 1;
  p.top_k = 1;
  check(p,4);
  p.dry.last_n = 4;
  check(p,3);
  p.dry.last_n = -1;
  p.piece = [](uint32_t i) { return std::to_string(i); };
  p.dry.breakers = {"12"};
  check(p,3);
  p.dry.breakers.clear();
  check(p,4);
}

int main() {
  try {
    test_dry();
    test_inkling_tool_required_and_memo();
    test_inkling_tool_auto_lazy();
    test_sampler_validation_greedy_and_clone();
    test_sampler_filters_and_grammar_modes();
    test_reasoning_budget_zero_and_positive();
    test_leviathan_speculative_unbiasedness();
    test_vellum_200k_scale_fast_path();
    test_top_k_two_stage_cutoff_exactness();
    std::cout << "ALL NATIVE VELLUM SAMPLER + INKLING TOOL TESTS PASSED\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
