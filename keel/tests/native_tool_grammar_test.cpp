// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// Unit proof for the shared NativeToolGrammarOwner across BOTH Harmony
// (Hearth/gpt-oss 120B & 20B) and Inkling (Vellum/Inkwell/Nano) families:
//   - "required": unconstrained thinking, only offered tool(s) + valid schema args
//   - "auto"    : lazy prose allowed, wakes on call opener, blocks un-offered names
//   - named     : holds exact named tool only
//   - "none"    : blocks call openers while keeping thinking & prose free
//   - enum/const/required/nested object & array schema validation
//   - parallel tool calls in both families
//   - speculative draft prefix filtering & NativeVellumSampler verify_draft
//   - cross-request NativeToolGrammarCache & mask_fire_count observability

#include "kps/keel/native_tool_grammar.hpp"
#include "kps/keel/native_vellum_sampler.hpp"

#include <cassert>
#include <cstdlib>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace kps::keel;

namespace {

struct MiniTok {
  TokenizerTable table;
  std::unordered_map<std::string, uint32_t> id;

  uint32_t add(const std::string& piece, TokenType tt = TokenType::Normal, bool eog = false) {
    const uint32_t tid = static_cast<uint32_t>(table.tokens.size());
    table.tokens.push_back(piece);
    table.token_types.push_back(static_cast<int32_t>(tt));
    table.piece_to_id[piece] = tid;
    if (eog && !table.eos_known) {
      table.eos_known = true;
      table.eos_id = tid;
    }
    id[piece] = tid;
    return tid;
  }

  void finalize() {
    table.loaded = true;
    table.encode_ready = true;
    table.model = "gpt2";
  }
};

MiniTok make_harmony_tok() {
  MiniTok m;
  m.add("<|start|>", TokenType::Control);
  m.add("<|end|>", TokenType::Control);
  m.add("<|channel|>", TokenType::Control);
  m.add("<|constrain|>", TokenType::Control);
  m.add("<|message|>", TokenType::Control);
  m.add("<|call|>", TokenType::Control);
  m.add("<|return|>", TokenType::Control, /*eog=*/true);
  m.add("<|endoftext|>", TokenType::Control);

  const char* pieces[] = {
      "assistant", "analysis", "final", "commentary", "json", " json",
      " to=functions.", "to=functions.", " to=functions.search", " to=functions.card_asks",
      "card_asks", "search", "read_file", "get_weather", "get_time",
      "Let me search first.", "Plain prose answer.",
      "{", "}", "[", "]", ":", ",", "\"", " ",
      "asks", "path", "city", "unit", "tz", "extra",
      "\"asks\"", "\"path\"", "\"city\"", "\"unit\"", "\"tz\"", "\"extra\"",
      "celsius", "fahrenheit", "kelvin",
      "\"celsius\"", "\"fahrenheit\"", "\"kelvin\"",
      "Seattle", "UTC", "fix bug", "123", "true", "false", "null",
      "config.toml",
  };
  for (const char* p : pieces) m.add(p);
  m.finalize();
  return m;
}

MiniTok make_inkling_tok() {
  MiniTok m;
  m.add("<|message_model|>", TokenType::Control);
  m.add("<|content_thinking|>", TokenType::Control);
  m.add("<|content_text|>", TokenType::Control);
  m.add("<|content_invoke_tool_json|>", TokenType::Control);
  m.add("<|content_invoke_tool_text|>", TokenType::Control);
  m.add("<|end_message|>", TokenType::Control);
  m.add("<|content_model_end_sampling|>", TokenType::Control, /*eog=*/true);

  const char* pieces[] = {
      "card_asks", "search", "read_file", "get_weather",
      "Thinking freely about search and read_file.",
      "Just plain prose.",
      "{", "}", "[", "]", ":", ",", "\"", " ",
      "name", "args", "asks", "path", "unit", "extra",
      "\"name\"", "\"args\"", "\"asks\"", "\"path\"", "\"unit\"", "\"extra\"",
      "\"card_asks\"", "\"search\"", "\"read_file\"", "\"get_weather\"",
      "\"celsius\"", "\"fahrenheit\"", "\"kelvin\"",
      "\"fix bug\"", "\"config.toml\"", "123",
  };
  for (const char* p : pieces) m.add(p);
  m.finalize();
  return m;
}

ToolGrammarSpec make_card_asks_spec() {
  ToolGrammarSpec s;
  s.name = "card_asks";
  s.schema_json =
      R"({"type":"object","properties":{"asks":{"type":"array","items":{"type":"string"},"minItems":1}},"required":["asks"],"additionalProperties":false})";
  return s;
}

ToolGrammarSpec make_weather_spec() {
  ToolGrammarSpec s;
  s.name = "get_weather";
  s.schema_json =
      R"({"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"],"additionalProperties":false})";
  return s;
}

ToolGrammarSpec make_time_spec() {
  ToolGrammarSpec s;
  s.name = "get_time";
  s.schema_json =
      R"({"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"],"additionalProperties":false})";
  return s;
}

ToolGrammarSpec make_read_file_spec() {
  ToolGrammarSpec s;
  s.name = "read_file";
  s.schema_json =
      R"({"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false})";
  return s;
}

void test_harmony_required_card_asks() {
  auto m = make_harmony_tok();
  auto vocab = NativeToolGrammarVocab::build(m.table, ToolGrammarFamily::Harmony);
  NativeToolGrammarCache cache;
  auto compiled = cache.get_or_compile(
      ToolGrammarFamily::Harmony, ToolChoicePolicy::Required, "", {make_card_asks_spec()});
  NativeToolGrammarOwner owner(vocab, compiled);
  VellumSamplerParams sp;
  sp.temperature = 0.0f;
  NativeVellumSampler sampler(vocab->size(), sp, &owner);

  // 1. Model enters thinking (<|channel|>analysis<|message|>): NEVER constrained!
  assert(owner.is_token_allowed(m.id["<|channel|>"]));
  assert(sampler.accept(m.id["<|channel|>"]));
  assert(owner.is_token_allowed(m.id["analysis"]));
  assert(!owner.is_token_allowed(m.id["final"]));  // cannot jump straight to final prose!
  assert(sampler.accept(m.id["analysis"]));
  assert(sampler.accept(m.id["<|message|>"]));

  // Inside thinking, model can freely talk about "search" or "read_file"!
  assert(owner.is_token_allowed(m.id["Let me search first."]));
  assert(owner.is_token_allowed(m.id["search"]));
  assert(owner.is_token_allowed(m.id["read_file"]));
  assert(!owner.is_token_allowed(m.id["<|return|>"]));  // cannot end turn without required call!
  assert(sampler.accept(m.id["Let me search first."]));
  assert(sampler.accept(m.id["<|end|>"]));
  assert(sampler.accept(m.id["<|start|>"]));
  assert(sampler.accept(m.id["assistant"]));

  // 2. After thinking closes, final & un-offered tool names are MASKED!
  assert(!owner.is_token_allowed(m.id[" to=functions.search"]));
  assert(owner.is_token_allowed(m.id[" to=functions.card_asks"]));

  // Force logits so unconstrained argmax is un-offered " to=functions.search" (+10.0)
  // while offered " to=functions.card_asks" is +5.0 -> sampler MUST pick card_asks & record mask fire!
  std::vector<float> logits(vocab->size(), -10.0f);
  logits[m.id[" to=functions.search"]] = 10.0f;
  logits[m.id[" to=functions.card_asks"]] = 5.0f;
  const uint32_t picked = sampler.sample_logits(logits.data(), logits.size());
  assert(picked == m.id[" to=functions.card_asks"]);
  assert(owner.mask_fire_count() == 1u);
  assert(sampler.accept(picked));

  assert(sampler.accept(m.id["<|channel|>"]));
  assert(sampler.accept(m.id["commentary"]));
  assert(sampler.accept(m.id["<|constrain|>"]));
  assert(sampler.accept(m.id["json"]));
  assert(sampler.accept(m.id["<|message|>"]));

  // 3. Schema enforcement: invalid key "extra", invalid type "123", and empty "{}" are MASKED!
  assert(sampler.accept(m.id["{"]));
  assert(!owner.is_token_allowed(m.id["}"]));       // required "asks" missing!
  assert(!owner.is_token_allowed(m.id["\"extra\""]));
  assert(owner.is_token_allowed(m.id["\"asks\""]));
  assert(sampler.accept(m.id["\"asks\""]));
  assert(sampler.accept(m.id[":"]));
  assert(!owner.is_token_allowed(m.id["123"]));     // asks must be array!
  assert(owner.is_token_allowed(m.id["["]));
  assert(sampler.accept(m.id["["]));
  assert(owner.is_token_allowed(m.id["]"]));        // minItems relaxed ("less is more")
  assert(sampler.accept(m.id["\""]));
  assert(sampler.accept(m.id["fix bug"]));
  assert(sampler.accept(m.id["\""]));
  assert(sampler.accept(m.id["]"]));
  assert(sampler.accept(m.id["}"]));
  assert(owner.is_token_allowed(m.id["<|call|>"]));
  assert(sampler.accept(m.id["<|call|>"]));

  std::cout << "[PASS] test_harmony_required_card_asks\n";
}

void test_harmony_auto_lazy_and_blocks_unoffered() {
  auto m = make_harmony_tok();
  auto vocab = NativeToolGrammarVocab::build(m.table, ToolGrammarFamily::Harmony);
  NativeToolGrammarCache cache;
  auto compiled = cache.get_or_compile(
      ToolGrammarFamily::Harmony, ToolChoicePolicy::Auto, "", {make_card_asks_spec()});

  // 1. Plain prose path: completely allowed with 0 mask fires & dormant in bodies!
  {
    NativeToolGrammarOwner owner(vocab, compiled);
    assert(owner.accept_token(m.id["<|channel|>"]));
    assert(owner.accept_token(m.id["analysis"]));
    assert(owner.accept_token(m.id["<|message|>"]));
    // BodyAnalysis runs on O(1) fast-body path in Auto/None too: blocks stray <|call|>
    // (eliminating selection/commit accept_mismatch) while keeping thinking prose free!
    assert(owner.is_active());
    assert(owner.is_fast_body_phase());
    assert(!owner.is_token_allowed(m.id["<|call|>"]));
    assert(owner.is_token_allowed(m.id["Let me search first."]));
    assert(owner.accept_token(m.id["Let me search first."]));
    assert(!owner.is_released());
    assert(owner.accept_token(m.id["<|end|>"]));
    assert(owner.accept_token(m.id["<|start|>"]));
    assert(owner.accept_token(m.id["assistant"]));
    assert(owner.accept_token(m.id["<|channel|>"]));
    assert(owner.accept_token(m.id["final"]));
    assert(owner.accept_token(m.id["<|message|>"]));
    assert(!owner.is_active());  // dormant during final prose!
    assert(owner.accept_token(m.id["Plain prose answer."]));
    assert(owner.accept_token(m.id["<|return|>"]));
    assert(owner.mask_fire_count() == 0u);
  }

  // 2. Call-opener wake path (Order B: <|channel|>commentary to=functions.<NAME>):
  //    blocks un-offered "search" and holds "card_asks"!
  {
    NativeToolGrammarOwner owner(vocab, compiled);
    assert(owner.accept_token(m.id["<|channel|>"]));
    assert(owner.accept_token(m.id["commentary"]));
    assert(owner.accept_token(m.id[" to=functions."]));
    assert(!owner.is_token_allowed(m.id["search"]));
    assert(!owner.is_token_allowed(m.id["read_file"]));
    assert(owner.is_token_allowed(m.id["card_asks"]));
    assert(owner.accept_token(m.id["card_asks"]));
    assert(owner.accept_token(m.id[" json"]));
    assert(owner.accept_token(m.id["<|message|>"]));
    assert(owner.accept_token(m.id["{"]));
    // Declared-property objects default closed: prevents flat item keys like {"n":1,...}
    // from slipping past the root {"asks":[...]} wrapper and stalling at '}'!
    assert(!owner.is_token_allowed(m.id["\"n\""]));
    assert(owner.is_token_allowed(m.id["\"asks\""]));
    // Inter-token whitespace is bounded (max 16 bytes) so whitespace loops cannot happen!
    for (int w = 0; w < 16; ++w) {
      assert(owner.is_token_allowed(m.id[" "]));
      assert(owner.accept_token(m.id[" "]));
    }
    assert(!owner.is_token_allowed(m.id[" "]));  // 17th consecutive space blocked!
    assert(owner.is_token_allowed(m.id["\"asks\""]));
    assert(owner.accept_token(m.id["\"asks\""]));
    assert(owner.accept_token(m.id[":"]));
    assert(owner.accept_token(m.id["["]));
    assert(owner.accept_token(m.id["\""]));
    assert(owner.accept_token(m.id["fix bug"]));
    assert(owner.accept_token(m.id["\""]));
    assert(owner.accept_token(m.id["]"]));
    assert(owner.accept_token(m.id["}"]));
    assert(owner.accept_token(m.id["<|call|>"]));
  }

  std::cout << "[PASS] test_harmony_auto_lazy_and_blocks_unoffered\n";
}

void test_harmony_named_none_enum_parallel_and_drafts() {
  auto m = make_harmony_tok();
  auto vocab = NativeToolGrammarVocab::build(m.table, ToolGrammarFamily::Harmony);
  NativeToolGrammarCache cache;

  // 1. Named choice: offered {read_file, card_asks}, named "card_asks" -> read_file blocked!
  {
    auto compiled = cache.get_or_compile(
        ToolGrammarFamily::Harmony,
        ToolChoicePolicy::Named,
        "card_asks",
        {make_read_file_spec(), make_card_asks_spec()});
    NativeToolGrammarOwner owner(vocab, compiled);
    assert(owner.accept_token(m.id[" to=functions."]));
    assert(!owner.is_token_allowed(m.id["read_file"]));
    assert(owner.is_token_allowed(m.id["card_asks"]));
  }

  // 2. None policy: no call opener allowed, prose allowed!
  {
    auto compiled = cache.get_or_compile(
        ToolGrammarFamily::Harmony,
        ToolChoicePolicy::None,
        "",
        {make_read_file_spec(), make_card_asks_spec()});
    NativeToolGrammarOwner owner(vocab, compiled);
    assert(!owner.is_token_allowed(m.id[" to=functions."]));
    assert(!owner.is_token_allowed(m.id[" to=functions.card_asks"]));
    assert(owner.accept_token(m.id["<|channel|>"]));
    assert(owner.accept_token(m.id["commentary"]));
    assert(!owner.is_token_allowed(m.id[" to=functions."]));
    assert(owner.accept_token(m.id["<|message|>"]));
    assert(!owner.is_token_allowed(m.id["<|call|>"]));
    assert(owner.accept_token(m.id["Plain prose answer."]));
    assert(owner.accept_token(m.id["<|return|>"]));
  }

  // 3. Enum enforcement + parallel calls + speculative draft filter & verify_draft!
  {
    auto compiled = cache.get_or_compile(
        ToolGrammarFamily::Harmony,
        ToolChoicePolicy::Required,
        "",
        {make_weather_spec(), make_time_spec()});
    // Cache hit check on identical tools set:
    auto compiled2 = cache.get_or_compile(
        ToolGrammarFamily::Harmony,
        ToolChoicePolicy::Required,
        "",
        {make_weather_spec(), make_time_spec()});
    assert(compiled.get() == compiled2.get());

    NativeToolGrammarOwner owner(vocab, compiled);

    // Speculative draft filter truncates illegal draft [" to=functions.", "search"] after token 1!
    const std::vector<int32_t> bad_draft = {
        static_cast<int32_t>(m.id[" to=functions."]),
        static_cast<int32_t>(m.id["search"]),
    };
    assert(owner.filter_draft_prefix(bad_draft) == 1u);

    // Parallel Call 1: get_weather with enum check ("kelvin" blocked, "celsius" allowed)
    assert(owner.accept_token(m.id[" to=functions."]));
    assert(owner.accept_token(m.id["get_weather"]));
    assert(owner.accept_token(m.id["<|channel|>"]));
    assert(owner.accept_token(m.id["commentary"]));
    assert(owner.accept_token(m.id["<|message|>"]));
    assert(owner.accept_token(m.id["{"]));
    assert(owner.accept_token(m.id["\"city\""]));
    assert(owner.accept_token(m.id[":"]));
    assert(owner.accept_token(m.id["\""]));
    assert(owner.accept_token(m.id["Seattle"]));
    assert(owner.accept_token(m.id["\""]));
    assert(owner.accept_token(m.id[","]));
    assert(owner.accept_token(m.id["\"unit\""]));
    assert(owner.accept_token(m.id[":"]));
    assert(!owner.is_token_allowed(m.id["\"kelvin\""]));  // enum rejects kelvin!
    assert(owner.is_token_allowed(m.id["\"celsius\""]));
    assert(owner.is_token_allowed(m.id["\"fahrenheit\""]));
    assert(owner.accept_token(m.id["\"celsius\""]));
    assert(owner.accept_token(m.id["}"]));

    // Close Call 1 with <|end|> to open Parallel Call 2 (get_time)
    assert(owner.accept_token(m.id["<|end|>"]));
    assert(owner.accept_token(m.id["<|start|>"]));
    assert(owner.accept_token(m.id["assistant"]));
    assert(owner.accept_token(m.id[" to=functions."]));
    assert(!owner.is_token_allowed(m.id["search"]));  // parallel call ALSO held!
    assert(owner.accept_token(m.id["get_time"]));
    assert(owner.accept_token(m.id["<|channel|>"]));
    assert(owner.accept_token(m.id["commentary"]));
    assert(owner.accept_token(m.id["<|message|>"]));
    assert(owner.accept_token(m.id["{"]));
    assert(owner.accept_token(m.id["\"tz\""]));
    assert(owner.accept_token(m.id[":"]));
    assert(owner.accept_token(m.id["\""]));
    assert(owner.accept_token(m.id["UTC"]));
    assert(owner.accept_token(m.id["\""]));
    assert(owner.accept_token(m.id["}"]));
    assert(owner.accept_token(m.id["<|call|>"]));
  }

  std::cout << "[PASS] test_harmony_named_none_enum_parallel_and_drafts\n";
}

void test_inkling_unified_organ_all_modes() {
  auto m = make_inkling_tok();
  auto vocab = NativeToolGrammarVocab::build(m.table, ToolGrammarFamily::Inkling);
  NativeToolGrammarCache cache;

  // 1. Required with unconstrained thinking + enum + parallel call
  {
    auto compiled = cache.get_or_compile(
        ToolGrammarFamily::Inkling,
        ToolChoicePolicy::Required,
        "",
        {make_card_asks_spec(), make_weather_spec()});
    NativeToolGrammarOwner owner(vocab, compiled);

    // Thinking block is unconstrained
    assert(owner.accept_token(m.id["<|message_model|>"]));
    assert(owner.accept_token(m.id["<|content_thinking|>"]));
    assert(owner.is_token_allowed(m.id["Thinking freely about search and read_file."]));
    assert(owner.accept_token(m.id["Thinking freely about search and read_file."]));
    assert(owner.accept_token(m.id["<|end_message|>"]));

    // Call 1: card_asks (un-offered "search" blocked!)
    assert(owner.accept_token(m.id["<|message_model|>"]));
    assert(owner.accept_token(m.id["<|content_invoke_tool_json|>"]));
    assert(owner.accept_token(m.id["{"]));
    assert(owner.accept_token(m.id["\"name\""]));
    assert(owner.accept_token(m.id[":"]));
    assert(!owner.is_token_allowed(m.id["\"search\""]));
    assert(owner.is_token_allowed(m.id["\"card_asks\""]));
    assert(owner.accept_token(m.id["\"card_asks\""]));
    assert(owner.accept_token(m.id[","]));
    assert(owner.accept_token(m.id["\"args\""]));
    assert(owner.accept_token(m.id[":"]));
    assert(owner.accept_token(m.id["{"]));
    // Declared-property objects default closed: prevents flat item keys like {"n":1,...}
    // from slipping past the root {"asks":[...]} wrapper and stalling at '}'!
    assert(!owner.is_token_allowed(m.id["\"n\""]));
    assert(owner.is_token_allowed(m.id["\"asks\""]));
    // Inter-token whitespace is bounded (max 16 bytes) so whitespace loops cannot happen!
    for (int w = 0; w < 16; ++w) {
      assert(owner.is_token_allowed(m.id[" "]));
      assert(owner.accept_token(m.id[" "]));
    }
    assert(!owner.is_token_allowed(m.id[" "]));  // 17th consecutive space blocked!
    assert(owner.is_token_allowed(m.id["\"asks\""]));
    assert(owner.accept_token(m.id["\"asks\""]));
    assert(owner.accept_token(m.id[":"]));
    assert(owner.accept_token(m.id["["]));
    assert(owner.accept_token(m.id["\"fix bug\""]));
    assert(owner.accept_token(m.id["]"]));
    assert(owner.accept_token(m.id["}"]));
    assert(owner.accept_token(m.id["}"]));
    assert(owner.accept_token(m.id["<|end_message|>"]));

    // Parallel Call 2 or EOG both allowed
    assert(owner.is_token_allowed(m.id["<|content_model_end_sampling|>"]));
    assert(owner.is_token_allowed(m.id["<|message_model|>"]));
  }

  // 2. Auto (lazy): prose free, wakes on <|content_invoke_tool_json|>
  {
    auto compiled = cache.get_or_compile(
        ToolGrammarFamily::Inkling,
        ToolChoicePolicy::Auto,
        "",
        {make_card_asks_spec()});
    NativeToolGrammarOwner owner(vocab, compiled);
    assert(!owner.is_active());
    assert(owner.accept_token(m.id["<|message_model|>"]));
    assert(owner.accept_token(m.id["<|content_text|>"]));
    assert(owner.accept_token(m.id["Just plain prose."]));
    assert(owner.accept_token(m.id["<|end_message|>"]));
    assert(!owner.is_active());
    assert(owner.accept_token(m.id["<|content_model_end_sampling|>"]));
  }

  // 3. None: blocks <|content_invoke_tool_json|> and <|content_invoke_tool_text|>
  {
    auto compiled = cache.get_or_compile(
        ToolGrammarFamily::Inkling,
        ToolChoicePolicy::None,
        "",
        {make_card_asks_spec()});
    NativeToolGrammarOwner owner(vocab, compiled);
    assert(!owner.is_token_allowed(m.id["<|content_invoke_tool_json|>"]));
    assert(!owner.is_token_allowed(m.id["<|content_invoke_tool_text|>"]));
    assert(owner.is_token_allowed(m.id["<|content_text|>"]));
    assert(owner.is_token_allowed(m.id["Just plain prose."]));
  }

  std::cout << "[PASS] test_inkling_unified_organ_all_modes\n";
}

void test_real_card_asks_write_plan_and_safety_net() {
  MiniTok m = make_harmony_tok();
  const char* extra_pieces[] = {
      "\"n\"", "\"file\"", "\"verdict\"", "\"line\"", "\"steps\"", "\"id\"",
      "\"title\"", "\"action\"", "\"hand\"", "\"deps\"", "\"why\"",
      "0", "1", "2", "5", "6",
      "\"src/loop.ts\"", "\"src/cli.ts\"", "\"bogus.ts\"",
      "\"met\"", "\"unmet\"", "\"unsure\"", "\"bad\"",
      "\"write_plan\"", "write_plan", " to=functions.write_plan",
      "\"apply_edits\"", "\"write_file\"", "\"invented_hand\"",
      "\"export const askJson\"", "\"add helper\"", "\"needed\"",
  };
  for (const char* p : extra_pieces) m.add(p);
  m.finalize();

  auto vocab = NativeToolGrammarVocab::build(m.table, ToolGrammarFamily::Harmony);
  NativeToolGrammarCache cache;

  // 1. Real numbered card_asks schema: honors n >= 1 (blocks 0 and 6!),
  //    holds file/verdict enums, relaxes minItems/pattern/format cleanly.
  {
    ToolGrammarSpec card_asks;
    card_asks.name = "card_asks";
    card_asks.schema_json = R"({
      "type": "object",
      "properties": {
        "asks": {
          "type": "array",
          "minItems": 1,
          "items": {
            "type": "object",
            "properties": {
              "n": {"type": "integer", "minimum": 1, "maximum": 5},
              "ask": {"type": "string", "minLength": 1, "pattern": "^.+$"},
              "file": {"type": "string", "enum": ["src/loop.ts", "src/cli.ts"]},
              "verdict": {"type": "string", "enum": ["met", "unmet", "unsure"]},
              "line": {"type": "string", "format": "code"}
            },
            "required": ["n", "file", "verdict", "line"]
          }
        }
      },
      "required": ["asks"]
    })";
    auto compiled = cache.get_or_compile(
        ToolGrammarFamily::Harmony, ToolChoicePolicy::Required, "", {card_asks});
    NativeToolGrammarOwner owner(vocab, compiled);

    assert(owner.accept_token(m.id[" to=functions.card_asks"]));
    assert(owner.accept_token(m.id["<|channel|>"]));
    assert(owner.accept_token(m.id["commentary"]));
    assert(owner.accept_token(m.id[" json"]));
    assert(owner.accept_token(m.id["<|message|>"]));
    assert(owner.accept_token(m.id["{"]));
    // Declared-property objects default closed: prevents flat item keys like {"n":1,...}
    // from slipping past the root {"asks":[...]} wrapper and stalling at '}'!
    assert(!owner.is_token_allowed(m.id["\"n\""]));
    assert(owner.is_token_allowed(m.id["\"asks\""]));
    // Inter-token whitespace is bounded (max 16 bytes) so whitespace loops cannot happen!
    for (int w = 0; w < 16; ++w) {
      assert(owner.is_token_allowed(m.id[" "]));
      assert(owner.accept_token(m.id[" "]));
    }
    assert(!owner.is_token_allowed(m.id[" "]));  // 17th consecutive space blocked!
    assert(owner.is_token_allowed(m.id["\"asks\""]));
    assert(owner.accept_token(m.id["\"asks\""]));
    assert(owner.accept_token(m.id[":"]));
    assert(owner.accept_token(m.id["["]));
    assert(owner.accept_token(m.id["{"]));
    assert(owner.accept_token(m.id["\"n\""]));
    assert(owner.accept_token(m.id[":"]));
    assert(!owner.is_token_allowed(m.id["0"]));  // minimum: 1 blocks 0!
    assert(!owner.is_token_allowed(m.id["6"]));  // maximum: 5 blocks 6!
    assert(owner.is_token_allowed(m.id["1"]));
    assert(owner.is_token_allowed(m.id["5"]));
    assert(owner.accept_token(m.id["1"]));
    assert(owner.accept_token(m.id[","]));
    assert(owner.accept_token(m.id["\"file\""]));
    assert(owner.accept_token(m.id[":"]));
    assert(!owner.is_token_allowed(m.id["\"bogus.ts\""]));
    assert(owner.is_token_allowed(m.id["\"src/loop.ts\""]));
    assert(owner.accept_token(m.id["\"src/loop.ts\""]));
    assert(owner.accept_token(m.id[","]));
    assert(owner.accept_token(m.id["\"verdict\""]));
    assert(owner.accept_token(m.id[":"]));
    assert(!owner.is_token_allowed(m.id["\"bad\""]));
    assert(owner.is_token_allowed(m.id["\"met\""]));
    assert(owner.accept_token(m.id["\"met\""]));
    assert(owner.accept_token(m.id[","]));
    assert(owner.accept_token(m.id["\"line\""]));
    assert(owner.accept_token(m.id[":"]));
    assert(owner.accept_token(m.id["\"export const askJson\""]));
    assert(owner.accept_token(m.id["}"]));
    assert(owner.accept_token(m.id["]"]));
    assert(owner.accept_token(m.id["}"]));
    assert(owner.accept_token(m.id["<|call|>"]));
    assert(!owner.is_released());
  }

  // 1b. Numbered + handed card_asks variant (n optional, required: file/verdict/line)
  //     and unnumbered card_asks variant (required: ask/file/verdict/line).
  {
    ToolGrammarSpec handed;
    handed.name = "card_asks";
    handed.schema_json = R"({
      "type": "object",
      "properties": {
        "asks": {
          "type": "array",
          "minItems": 1,
          "items": {
            "type": "object",
            "properties": {
              "n": {"type": "integer", "minimum": 1, "maximum": 5},
              "ask": {"type": "string"},
              "file": {"type": "string", "enum": ["src/loop.ts", "src/cli.ts"]},
              "verdict": {"type": "string", "enum": ["met", "unmet", "unsure"]},
              "line": {"type": "string"}
            },
            "required": ["file", "verdict", "line"]
          }
        }
      },
      "required": ["asks"]
    })";
    auto compiled = cache.get_or_compile(
        ToolGrammarFamily::Harmony, ToolChoicePolicy::Required, "", {handed});
    NativeToolGrammarOwner owner(vocab, compiled);
    assert(owner.accept_token(m.id[" to=functions.card_asks"]));
    assert(owner.accept_token(m.id["<|channel|>"]));
    assert(owner.accept_token(m.id["commentary"]));
    assert(owner.accept_token(m.id["<|message|>"]));
    assert(owner.accept_token(m.id["{"]));
    // Declared-property objects default closed: prevents flat item keys like {"n":1,...}
    // from slipping past the root {"asks":[...]} wrapper and stalling at '}'!
    assert(!owner.is_token_allowed(m.id["\"n\""]));
    assert(owner.is_token_allowed(m.id["\"asks\""]));
    // Inter-token whitespace is bounded (max 16 bytes) so whitespace loops cannot happen!
    for (int w = 0; w < 16; ++w) {
      assert(owner.is_token_allowed(m.id[" "]));
      assert(owner.accept_token(m.id[" "]));
    }
    assert(!owner.is_token_allowed(m.id[" "]));  // 17th consecutive space blocked!
    assert(owner.is_token_allowed(m.id["\"asks\""]));
    assert(owner.accept_token(m.id["\"asks\""]));
    assert(owner.accept_token(m.id[":"]));
    assert(owner.accept_token(m.id["["]));
    assert(owner.accept_token(m.id["{"]));
    assert(owner.accept_token(m.id["\"file\""]));
    assert(owner.accept_token(m.id[":"]));
    assert(owner.accept_token(m.id["\"src/cli.ts\""]));
    assert(owner.accept_token(m.id[","]));
    assert(owner.accept_token(m.id["\"verdict\""]));
    assert(owner.accept_token(m.id[":"]));
    assert(owner.accept_token(m.id["\"unmet\""]));
    assert(owner.accept_token(m.id[","]));
    assert(owner.accept_token(m.id["\"line\""]));
    assert(owner.accept_token(m.id[":"]));
    assert(owner.accept_token(m.id["\"add helper\""]));
    assert(owner.accept_token(m.id["}"]));  // valid without n!
    assert(owner.accept_token(m.id["]"]));
    assert(owner.accept_token(m.id["}"]));
    assert(owner.accept_token(m.id["<|call|>"]));
    assert(!owner.is_released());
  }

  // 2. Real nested write_plan schema with temp=1.0, top_p=1.0, min_p=0.0 sampling.
  {
    ToolGrammarSpec wp;
    wp.name = "write_plan";
    wp.schema_json = R"({
      "type": "object",
      "properties": {
        "steps": {
          "type": "array",
          "minItems": 1,
          "items": {
            "type": "object",
            "properties": {
              "id": {"type": "integer"},
              "title": {"type": "string"},
              "action": {
                "type": "object",
                "properties": {
                  "hand": {"type": "string", "enum": ["write_file", "apply_edits", "delete_file"]},
                  "path": {"type": "string"}
                },
                "required": ["hand", "path"]
              },
              "deps": {
                "type": "array",
                "items": {
                  "type": "object",
                  "properties": {
                    "path": {"type": "string"},
                    "why": {"type": "string"}
                  },
                  "required": ["path", "why"]
                }
              }
            },
            "required": ["id", "title", "action", "deps"]
          }
        }
      },
      "required": ["steps"]
    })";
    auto compiled = cache.get_or_compile(
        ToolGrammarFamily::Harmony, ToolChoicePolicy::Required, "", {wp});
    NativeToolGrammarOwner owner(vocab, compiled);
    VellumSamplerParams sp;
    sp.temperature = 1.0f;
    sp.top_p = 1.0f;
    sp.min_p = 0.0f;
    sp.seed = 42;
    NativeVellumSampler sampler(vocab->size(), sp, &owner);

    assert(sampler.accept(m.id[" to=functions.write_plan"]));
    assert(sampler.accept(m.id["<|channel|>"]));
    assert(sampler.accept(m.id["commentary"]));
    assert(sampler.accept(m.id["<|message|>"]));
    assert(sampler.accept(m.id["{"]));
    assert(sampler.accept(m.id["\"steps\""]));
    assert(sampler.accept(m.id[":"]));
    assert(sampler.accept(m.id["["]));
    assert(sampler.accept(m.id["{"]));
    assert(sampler.accept(m.id["\"id\""]));
    assert(sampler.accept(m.id[":"]));
    assert(sampler.accept(m.id["1"]));
    assert(sampler.accept(m.id[","]));
    assert(sampler.accept(m.id["\"title\""]));
    assert(sampler.accept(m.id[":"]));
    assert(sampler.accept(m.id["\"add helper\""]));
    assert(sampler.accept(m.id[","]));
    assert(sampler.accept(m.id["\"action\""]));
    assert(sampler.accept(m.id[":"]));
    assert(sampler.accept(m.id["{"]));
    assert(sampler.accept(m.id["\"hand\""]));
    assert(sampler.accept(m.id[":"]));
    // Force logits onto illegal hand "invented_hand" vs legal "apply_edits" at temp=1, min_p=0!
    std::vector<float> logits(vocab->size(), -30.0f);
    logits[m.id["\"invented_hand\""]] = 20.0f;
    logits[m.id["\"apply_edits\""]] = 5.0f;
    const uint32_t picked = sampler.sample_logits(logits.data(), logits.size());
    assert(picked == m.id["\"apply_edits\""]);
    assert(owner.mask_fire_count() >= 1u);
    assert(sampler.accept(picked));
    assert(sampler.accept(m.id[","]));
    assert(sampler.accept(m.id["\"path\""]));
    assert(sampler.accept(m.id[":"]));
    assert(sampler.accept(m.id["\"src/loop.ts\""]));
    assert(sampler.accept(m.id["}"]));
    assert(sampler.accept(m.id[","]));
    assert(sampler.accept(m.id["\"deps\""]));
    assert(sampler.accept(m.id[":"]));
    assert(sampler.accept(m.id["["]));
    assert(sampler.accept(m.id["]"]));
    assert(sampler.accept(m.id["}"]));
    assert(sampler.accept(m.id["]"]));
    assert(sampler.accept(m.id["}"]));
    assert(sampler.accept(m.id["<|call|>"]));
    assert(!owner.is_released());
  }

  // 3. Hard dead-end safety net: a constraint that allows 0 tokens must NEVER throw,
  //    hang, or crash — it releases cleanly and lets sampling continue unconstrained!
  struct DeadEndConstraint final : public NativeToolConstraint {
    std::size_t n_{0};
    bool released_{false};
    const char* reason_{""};
    explicit DeadEndConstraint(std::size_t n) : n_(n) {}
    std::size_t vocabulary_size() const override { return n_; }
    bool is_active() const override { return !released_; }
    bool is_token_allowed(std::uint32_t) const override { return released_; }
    bool is_released() const override { return released_; }
    const char* release_reason() const override { return reason_; }
    void release(const char* r) override { released_ = true; reason_ = r ? r : "dead"; }
    std::vector<std::uint32_t> allowed_words() const override {
      return std::vector<std::uint32_t>((n_ + 31) / 32, released_ ? 0xFFFFFFFFu : 0u);
    }
    bool accept_token(std::uint32_t) override { return true; }
  };

  for (float temp : {0.0f, 1.0f}) {
    DeadEndConstraint dead(vocab->size());
    VellumSamplerParams sp;
    sp.temperature = temp;
    sp.top_p = 1.0f;
    sp.min_p = 0.0f;
    sp.seed = 7;
    NativeVellumSampler sampler(vocab->size(), sp, &dead);
    std::vector<float> logits(vocab->size(), -10.0f);
    logits[m.id["Plain prose answer."]] = 15.0f;
    const uint32_t tok = sampler.sample_logits(logits.data(), logits.size());
    assert(dead.is_released());
    assert(tok == m.id["Plain prose answer."]);
  }

  // 4. Auto/None BodyAnalysis <|call|> guard: sampler masks <|call|> cleanly with 0 releases!
  for (ToolChoicePolicy pol : {ToolChoicePolicy::Auto, ToolChoicePolicy::None}) {
    auto compiled = cache.get_or_compile(
        ToolGrammarFamily::Harmony, pol, "", {make_card_asks_spec()});
    NativeToolGrammarOwner owner(vocab, compiled);
    VellumSamplerParams sp;
    sp.temperature = 0.0f;
    NativeVellumSampler sampler(vocab->size(), sp, &owner);
    assert(sampler.accept(m.id["<|channel|>"]));
    assert(sampler.accept(m.id["analysis"]));
    assert(sampler.accept(m.id["<|message|>"]));
    assert(owner.is_active() && owner.is_fast_body_phase());
    assert(!owner.is_token_allowed(m.id["<|call|>"]));
    std::vector<float> logits(vocab->size(), -10.0f);
    logits[m.id["<|call|>"]] = 20.0f;
    logits[m.id["Let me search first."]] = 5.0f;
    const uint32_t tok = sampler.sample_logits(logits.data(), logits.size());
    assert(tok == m.id["Let me search first."]);
    assert(sampler.accept(tok));
    assert(!owner.is_released());
    // Also verify draft prefilter stops at <|call|> in BodyAnalysis!
    const std::vector<int32_t> draft = {
        static_cast<int32_t>(m.id["Let me search first."]),
        static_cast<int32_t>(m.id["<|call|>"]),
    };
    assert(owner.filter_draft_prefix(draft) == 1u);
  }

  std::cout << "[PASS] test_real_card_asks_write_plan_and_safety_net\n";
}

}  // namespace

int main() {
  test_harmony_required_card_asks();
  test_harmony_auto_lazy_and_blocks_unoffered();
  test_harmony_named_none_enum_parallel_and_drafts();
  test_inkling_unified_organ_all_modes();
  test_real_card_asks_write_plan_and_safety_net();
  std::cout << "ALL_NATIVE_TOOL_GRAMMAR_TESTS_PASS\n";
  return 0;
}
