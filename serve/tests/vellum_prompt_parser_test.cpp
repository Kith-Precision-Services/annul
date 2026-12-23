// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// ASan+UBSan parity tests for kps::serve::vellum_prompt and kps::serve::vellum_parser.
#include "kps/serve/vellum_parser.hpp"
#include "kps/serve/vellum_prompt.hpp"

#include <cassert>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace kps::serve;

template <class Fn>
void expect_throws(Fn&& fn, std::string_view label) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  if (!threw) {
    std::cerr << "FAIL: expected exception for: " << label << '\n';
    std::abort();
  }
}

void expect_eq(std::string_view actual, std::string_view expected, std::string_view label) {
  if (actual != expected) {
    std::cerr << "FAIL [" << label << "]\n  actual:   [" << actual
              << "]\n  expected: [" << expected << "]\n";
    std::abort();
  }
}

void test_effort_levels_and_placement() {
  struct Case {
    const char* effort;
    const char* rendered;
  };
  const Case cases[] = {
      {"none", "0"},
      {"minimal", "0.1"},
      {"low", "0.2"},
      {"medium", "0.7"},
      {"high", "0.9"},
      {"xhigh", "0.99"},
      {"max", "0.99"},
      {"  low \t", "0.2"},
  };
  for (const auto& c : cases) {
    VellumPromptInput in;
    in.options.reasoning_effort = c.effort;
    in.messages.push_back(VellumMessage{"user", {}, {}, {}, "hi", true, {}, {}});
    const std::string got = render_vellum_prompt(in).str();
    const std::string want =
        std::string("<|message_system|><|content_text|>Thinking effort level: ") +
        c.rendered + "<|end_message|><|message_user|><|content_text|>hi<|end_message|>";
    expect_eq(got, want, std::string("effort=") + c.effort);
  }

  // Default effort when omitted is 0.9; numeric 0.0 renders as "0".
  {
    VellumPromptInput in;
    in.messages.push_back(VellumMessage{"user", {}, {}, {}, "ping", true, {}, {}});
    expect_eq(render_vellum_prompt(in).str(),
              "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
              "<|message_user|><|content_text|>ping<|end_message|>",
              "default effort");
  }
  {
    VellumPromptInput in;
    in.options.numeric_reasoning_effort = 0.0;
    in.messages.push_back(VellumMessage{"user", {}, {}, {}, "ping", true, {}, {}});
    expect_eq(render_vellum_prompt(in).str(),
              "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
              "<|message_user|><|content_text|>ping<|end_message|>",
              "numeric 0.0 effort");
  }
  {
    VellumPromptInput in;
    in.options.numeric_reasoning_effort = 0.5;
    in.messages.push_back(VellumMessage{"user", {}, {}, {}, "ping", true, {}, {}});
    expect_eq(render_vellum_prompt(in).str(),
              "<|message_system|><|content_text|>Thinking effort level: 0.5<|end_message|>"
              "<|message_user|><|content_text|>ping<|end_message|>",
              "numeric 0.5 effort");
  }

  // System-only prompt emits thinking effort at the very end.
  {
    VellumPromptInput in;
    in.options.reasoning_effort = "low";
    in.messages.push_back(VellumMessage{"system", {}, {}, {}, "sys1", true, {}, {}});
    in.messages.push_back(VellumMessage{"system", {}, {}, {}, "sys2", true, {}, {}});
    expect_eq(render_vellum_prompt(in).str(),
              "<|message_system|><|content_text|>sys1<|end_message|>"
              "<|message_system|><|content_text|>sys2<|end_message|>"
              "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>",
              "system-only effort tail");
  }

  // Invalid efforts rejected.
  expect_throws([] {
    VellumPromptInput in;
    in.options.reasoning_effort = "turbo";
    (void)render_vellum_prompt(in);
  }, "unknown effort string");
  expect_throws([] {
    VellumPromptInput in;
    in.options.numeric_reasoning_effort = 1.0;
    (void)render_vellum_prompt(in);
  }, "effort > 0.99");
  expect_throws([] {
    VellumPromptInput in;
    in.options.numeric_reasoning_effort = -0.01;
    (void)render_vellum_prompt(in);
  }, "effort < 0.0");
}

void test_model_identity_tools_and_full_conversation() {
  VellumPromptInput in;
  in.options.model_identity = "You are Vellum, a concise assistant.";
  in.options.reasoning_effort = "medium";
  // Intentionally unsorted nested keys + whitespace in tool parameters.
  in.tools.push_back(VellumToolSpec{
      "function",
      "read_file",
      "Read a file by relative path",
      R"({ "required": ["path"], "type": "object", "additionalProperties": false, "properties": { "z_opt": {"type": "integer"}, "path": {"type": "string"} } })",
  });
  in.tools.push_back(VellumToolSpec{
      "function",
      "stat_file",
      "",
      "",
  });

  in.messages.push_back(VellumMessage{"system", {}, {}, {}, "Follow rules.", true, {}, {}});
  in.messages.push_back(VellumMessage{"user", {}, {}, {}, "Inspect example.txt", true, {}, {}});
  // Assistant turn with reasoning + tool call (content empty -> suppressed by template L78).
  // Top-level args keys ("b", "Z", "a") sort case-sensitively: "Z", "a", "b".
  // Nested object inside "b" MUST preserve original key order {"z":1,"a":2}.
  in.messages.push_back(VellumMessage{
      "assistant",
      {},
      {},
      "I should read example.txt first.",
      "",
      true,
      {},
      {VellumToolCall{"call_1", "read_file", R"({ "b": {"z": 1, "a": 2}, "a": "x", "Z": true })"}},
  });
  // Tool result omitting message.name -> resolved from tool_call_id == "call_1".
  in.messages.push_back(VellumMessage{"tool", {}, "call_1", {}, "hello world", true, {}, {}});
  // Assistant text reply.
  in.messages.push_back(VellumMessage{"assistant", {}, {}, {}, "Contents: hello world", true, {}, {}});
  // Explicit tool result with name override.
  in.messages.push_back(VellumMessage{"tool", "custom_tool", "call_1", {}, "ok", true, {}, {}});
  in.messages.push_back(VellumMessage{"user", {}, {}, {}, "Thanks!", true, {}, {}});

  const std::string expected =
      "<|message_system|><|content_text|>You are Vellum, a concise assistant.<|end_message|>"
      "<|message_system|>tool_declare<|content_xml|>"
      "[{\"description\":\"Read a file by relative path\",\"name\":\"read_file\","
      "\"parameters\":{\"additionalProperties\":false,"
      "\"properties\":{\"path\":{\"type\":\"string\"},\"z_opt\":{\"type\":\"integer\"}},"
      "\"required\":[\"path\"],\"type\":\"object\"},\"type\":\"function\"},"
      "{\"description\":\"\",\"name\":\"stat_file\",\"parameters\":{},\"type\":\"function\"}]"
      "<|end_message|>"
      "<|message_system|><|content_text|>Follow rules.<|end_message|>"
      "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>"
      "<|message_user|><|content_text|>Inspect example.txt<|end_message|>"
      "<|message_model|><|content_thinking|>I should read example.txt first.<|end_message|>"
      "<|message_model|>read_file<|content_invoke_tool_json|>"
      "{\"name\":\"read_file\",\"args\":{\"Z\":true,\"a\":\"x\",\"b\":{\"z\":1,\"a\":2}}}"
      "<|end_message|>"
      "<|content_model_end_sampling|>"
      "<|message_tool|>read_file<|content_text|>hello world<|end_message|>"
      "<|message_model|><|content_text|>Contents: hello world<|end_message|>"
      "<|content_model_end_sampling|>"
      "<|message_tool|>custom_tool<|content_text|>ok<|end_message|>"
      "<|message_user|><|content_text|>Thanks!<|end_message|>";

  expect_eq(render_vellum_prompt(in).str(), expected, "full multi-turn prompt parity");

  // Also test OpenAI JSON wire path directly (arguments as escaped JSON string).
  const std::string messages_json = R"([
    {"role":"system","content":"Follow rules."},
    {"role":"user","content":"Inspect example.txt"},
    {"role":"assistant","reasoning_content":"I should read example.txt first.","content":null,
     "tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{ \"b\": {\"z\": 1, \"a\": 2}, \"a\": \"x\", \"Z\": true }"}}]},
    {"role":"tool","tool_call_id":"call_1","content":"hello world"},
    {"role":"assistant","content":"Contents: hello world"},
    {"role":"tool","name":"custom_tool","tool_call_id":"call_1","content":"ok"},
    {"role":"user","content":"Thanks!"}
  ])";
  const std::string tools_json = R"([
    {"type":"function","function":{"name":"read_file","description":"Read a file by relative path",
     "parameters":{"required":["path"],"type":"object","additionalProperties":false,
                   "properties":{"z_opt":{"type":"integer"},"path":{"type":"string"}}}}},
    {"type":"function","function":{"name":"stat_file"}}
  ])";
  expect_eq(render_vellum_oaicompat_prompt(messages_json, tools_json, in.options).str(),
            expected, "oaicompat JSON prompt parity");
  // Also test empty tools_json="[]" produces no tool_declare block, and escaped
  // newlines/quotes/backslashes/UTF-8 round-trip cleanly in tool_calls args.
  {
    VellumPromptOptions opts;
    opts.reasoning_effort = "none";
    const std::string got = render_vellum_oaicompat_prompt(
        R"([{"role":"user","content":"hi"},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"write_file","arguments":"{\"content\":\"line1\\n\\\"q\\\"\\\\\\u0007\\u2713\",\"path\":\"a.txt\"}"}}]}])",
        "[]", opts).str();
    const std::string want =
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>hi<|end_message|>"
        "<|message_model|>write_file<|content_invoke_tool_json|>"
        "{\"name\":\"write_file\",\"args\":{\"content\":\"line1\\n\\\"q\\\"\\\\\\u0007\xE2\x9C\x93\",\"path\":\"a.txt\"}}"
        "<|end_message|><|content_model_end_sampling|>";
    expect_eq(got, want, "empty tools array + escaped JSON string args");
  }
}

void test_prompt_edge_cases_and_refusals() {
  // Empty assistant content with NO tool calls and NO reasoning emits <|content_text|><|end_message|>.
  {
    VellumPromptInput in;
    in.options.reasoning_effort = "none";
    in.messages.push_back(VellumMessage{"assistant", {}, {}, {}, "", true, {}, {}});
    expect_eq(render_vellum_prompt(in).str(),
              "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
              "<|message_model|><|content_text|><|end_message|><|content_model_end_sampling|>",
              "empty plain assistant message");
  }

  // Multipart user message with text + image.
  {
    VellumPromptInput in;
    in.options.reasoning_effort = "none";
    VellumMessage m;
    m.role = "user";
    m.has_string_content = false;
    m.content_parts.push_back({"text", "Look:"});
    m.content_parts.push_back({"image_url", ""});
    in.messages.push_back(m);
    expect_eq(render_vellum_prompt(in).str(),
              "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
              "<|message_user|><|content_text|>Look:<|end_message|>"
              "<|message_user|><|content_image|><|unused_200054|><|end_message|>",
              "multipart user text+image");
  }

  // OpenAI developer role renders in place as a system block (leading and mid-conversation).
  {
    VellumPromptInput in;
    in.options.reasoning_effort = "low";
    in.messages.push_back(VellumMessage{"developer", {}, {}, {}, "Leading dev rule.", true, {}, {}});
    in.messages.push_back(VellumMessage{"user", {}, {}, {}, "hi", true, {}, {}});
    in.messages.push_back(VellumMessage{"developer", {}, {}, {}, "Mid-turn reminder.", true, {}, {}});
    in.messages.push_back(VellumMessage{"user", {}, {}, {}, "next", true, {}, {}});
    const std::string want =
        "<|message_system|><|content_text|>Leading dev rule.<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
        "<|message_user|><|content_text|>hi<|end_message|>"
        "<|message_system|><|content_text|>Mid-turn reminder.<|end_message|>"
        "<|message_user|><|content_text|>next<|end_message|>";
    expect_eq(render_vellum_prompt(in).str(), want, "developer role renders as system in place");
    expect_eq(
        render_vellum_oaicompat_prompt(
            R"([{"role":"developer","content":"Leading dev rule."},{"role":"user","content":"hi"},{"role":"developer","content":"Mid-turn reminder."},{"role":"user","content":"next"}])",
            "[]", in.options).str(),
        want, "oaicompat developer role renders as system in place");
  }

  // Refusals: truly unknown role, image on assistant, audio on user, assistant name mismatch, non-object args.
  expect_throws([] {
    VellumPromptInput in;
    in.messages.push_back(VellumMessage{"reviewer", {}, {}, {}, "nope", true, {}, {}});
    (void)render_vellum_prompt(in);
  }, "unknown role");

  expect_throws([] {
    VellumPromptInput in;
    VellumMessage m;
    m.role = "assistant";
    m.has_string_content = false;
    m.content_parts.push_back({"image", ""});
    in.messages.push_back(m);
    (void)render_vellum_prompt(in);
  }, "image on assistant");

  expect_throws([] {
    VellumPromptInput in;
    VellumMessage m;
    m.role = "user";
    m.has_string_content = false;
    m.content_parts.push_back({"input_audio", ""});
    in.messages.push_back(m);
    (void)render_vellum_prompt(in);
  }, "audio input");

  expect_throws([] {
    VellumPromptInput in;
    in.messages.push_back(VellumMessage{
        "assistant", "other", {}, {}, "", true, {}, {VellumToolCall{"c1", "read_file", "{}"}}});
    (void)render_vellum_prompt(in);
  }, "assistant name != tool call name");

  expect_throws([] {
    VellumPromptInput in;
    in.messages.push_back(VellumMessage{
        "assistant", {}, {}, {}, "", true, {}, {VellumToolCall{"c1", "read_file", "[1,2,3]"}}});
    (void)render_vellum_prompt(in);
  }, "non-object tool call arguments");
}

void test_streaming_parser_chunk_parity() {
  const std::string transcript =
      "<|message_model|><|content_thinking|>Step 1: check path.<|end_message|>"
      "<|message_model|><|content_text|>24 m.<|end_message|>"
      "<|message_model|><|content_text|>ANSWER: 24<|end_message|>"
      "<|content_thinking|>Double check.<|end_message|>"
      "<|message_model|><|content_invoke_tool_text|>note<|end_message|>"
      "<|message_model|>read_file<|content_invoke_tool_json|>"
      "{\"name\":\"read_file\",\"args\":{\"path\":\"example.txt\"}}<|end_message|>"
      "<|content_model_end_sampling|>";

  VellumParseOptions opts;
  opts.extract_reasoning = true;
  opts.tools_allowed = true;
  opts.tool_required = false;
  opts.allowed_tools = {"read_file"};

  const std::size_t chunk_sizes[] = {1, 2, 3, 5, 7, 13, 31, transcript.size()};
  for (std::size_t step : chunk_sizes) {
    VellumStreamParser p(opts);
    std::string streamed_content;
    std::string streamed_reasoning;
    for (std::size_t off = 0; off < transcript.size(); off += step) {
      const auto chunk = std::string_view(transcript).substr(off, step);
      assert(p.feed(chunk));
      streamed_content += p.take_content_delta();
      streamed_reasoning += p.take_reasoning_delta();
    }
    assert(p.finish(false));
    streamed_content += p.take_content_delta();
    streamed_reasoning += p.take_reasoning_delta();

    const auto res = p.snapshot();
    assert(res.ok && res.ended);
    expect_eq(res.reasoning_content, "Step 1: check path.Double check.", "stream reasoning");
    expect_eq(res.content, "24 m.\nANSWER: 24\nnote", "stream content with CONTENT_BREAK");
    expect_eq(streamed_content, res.content, "concatenated content deltas");
    expect_eq(streamed_reasoning, res.reasoning_content, "concatenated reasoning deltas");
    assert(res.tool_calls.size() == 1);
    expect_eq(res.tool_calls[0].name, "read_file", "parsed tool name");
    expect_eq(res.tool_calls[0].arguments_json, R"({"path":"example.txt"})", "parsed tool args");
  }
}

void test_partial_tag_and_utf8_buffering() {
  VellumParseOptions opts;
  opts.extract_reasoning = true;
  opts.tools_allowed = false;

  // 1. Partial '<|' tag held back until divergence, then flushed verbatim.
  {
    VellumStreamParser p(opts);
    assert(p.feed("<|content_text|>Hello <"));
    expect_eq(p.take_content_delta(), "Hello ", "hold lone '<'");
    assert(p.feed("|content_"));
    expect_eq(p.take_content_delta(), "", "hold partial '<|content_'");
    assert(p.feed("custom|> world"));
    expect_eq(p.take_content_delta(), "<|content_custom|> world", "flush diverged pseudo-tag");
    // Embedded '<<' before a real control tag.
    assert(p.feed("x<<|end_message|><|content_model_end_sampling|>"));
    assert(p.finish(false));
    expect_eq(p.take_content_delta(), "x<", "embedded '<' before real tag");
    expect_eq(p.content(), "Hello <|content_custom|> worldx<", "final content with tags");
    assert(p.ended());
  }

  // 2. Trailing literal '<' at end-of-stream flushes on finish(false) but stays held on finish(true).
  {
    VellumStreamParser p(opts);
    assert(p.feed("<|content_text|>a <"));
    expect_eq(p.take_content_delta(), "a ", "trailing '<' held mid-stream");
    assert(p.finish(true));
    expect_eq(p.take_content_delta(), "", "trailing '<' still held on partial finish");
    assert(p.finish(false));
    expect_eq(p.take_content_delta(), "<", "trailing '<' flushed on final finish");
    expect_eq(p.content(), "a <", "final content preserves trailing '<'");
  }

  // 3. Multi-byte UTF-8 emoji split across single-byte feeds never emits partial codepoints.
  {
    VellumStreamParser p(opts);
    const std::string emoji = "\xF0\x9F\x9A\x80";  // U+1F680 ROCKET
    assert(p.feed("<|content_text|>go "));
    expect_eq(p.take_content_delta(), "go ", "ascii prefix");
    assert(p.feed(std::string_view(emoji.data(), 1)));
    expect_eq(p.take_content_delta(), "", "1/4 utf8 held");
    assert(p.feed(std::string_view(emoji.data() + 1, 1)));
    expect_eq(p.take_content_delta(), "", "2/4 utf8 held");
    assert(p.feed(std::string_view(emoji.data() + 2, 1)));
    expect_eq(p.take_content_delta(), "", "3/4 utf8 held");
    assert(p.feed(std::string_view(emoji.data() + 3, 1)));
    expect_eq(p.take_content_delta(), emoji, "4/4 utf8 emitted cleanly");
  }

  // 4. extract_reasoning=false preserves thinking markers inline without adding newlines.
  {
    VellumParseOptions inline_opts;
    inline_opts.extract_reasoning = false;
    const auto r = parse_vellum_output(
        "<|content_thinking|>plan<|end_message|><|content_text|>done<|end_message|><|content_model_end_sampling|>",
        false, inline_opts);
    assert(r.ok && r.ended);
    expect_eq(r.reasoning_content, "", "inline reasoning leaves reasoning_content empty");
    expect_eq(r.content, "<|content_thinking|>plan<|end_message|>done", "inline reasoning content");
  }
}

void test_strict_malformed_tool_refusals() {
  VellumParseOptions auto_opts;
  auto_opts.tools_allowed = true;
  auto_opts.allowed_tools = {"read_file"};

  // Truncated JSON inside tool block.
  {
    const auto r = parse_vellum_output(
        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":<|end_message|>",
        false, auto_opts);
    assert(!r.ok && !r.error.empty());
  }
  // Missing 'args' key.
  {
    const auto r = parse_vellum_output(
        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\"}<|end_message|>",
        false, auto_opts);
    assert(!r.ok);
  }
  // Extra wrapper key.
  {
    const auto r = parse_vellum_output(
        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{},\"x\":1}<|end_message|>",
        false, auto_opts);
    assert(!r.ok);
  }
  // Non-object 'args' (string or array).
  {
    const auto r1 = parse_vellum_output(
        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":\"{}\"}<|end_message|>",
        false, auto_opts);
    assert(!r1.ok);
    const auto r2 = parse_vellum_output(
        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":[1]}<|end_message|>",
        false, auto_opts);
    assert(!r2.ok);
  }
  // Hallucinated unoffered tool name ("bash").
  {
    const auto r = parse_vellum_output(
        "<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"cmd\":\"ls\"}}<|end_message|>",
        false, auto_opts);
    assert(!r.ok);
  }
  // Tool call when tools_allowed == false.
  {
    VellumParseOptions no_tools;
    no_tools.tools_allowed = false;
    const auto r = parse_vellum_output(
        "<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{}}<|end_message|>",
        false, no_tools);
    assert(!r.ok);
  }
  // Parallel tool calls refused by default, accepted when opted in.
  {
    const std::string two_calls =
        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"a\"}}<|end_message|>"
        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"b\"}}<|end_message|>"
        "<|content_model_end_sampling|>";
    assert(!parse_vellum_output(two_calls, false, auto_opts).ok);
    auto par_opts = auto_opts;
    par_opts.parallel_tool_calls = true;
    const auto ok_par = parse_vellum_output(two_calls, false, par_opts);
    assert(ok_par.ok && ok_par.tool_calls.size() == 2);
  }
  // tool_required rejects visible text block and missing tool, accepts thinking + tool.
  {
    VellumParseOptions req_opts = auto_opts;
    req_opts.tool_required = true;
    assert(!parse_vellum_output("<|content_text|>nope<|end_message|><|content_model_end_sampling|>", false, req_opts).ok);
    assert(!parse_vellum_output("<|content_thinking|>hmm<|end_message|><|content_model_end_sampling|>", false, req_opts).ok);
    const auto good = parse_vellum_output(
        "<|content_thinking|>hmm<|end_message|>"
        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"x\"}}<|end_message|>"
        "<|content_model_end_sampling|>",
        false, req_opts);
    assert(good.ok && good.tool_calls.size() == 1);
    expect_eq(good.reasoning_content, "hmm", "required tool thinking");
  }
  // Non-whitespace after <|content_model_end_sampling|> refused.
  {
    VellumParseOptions plain;
    assert(!parse_vellum_output("<|content_text|>ok<|end_message|><|content_model_end_sampling|>trailing", false, plain).ok);
  }
  // Literal '<', '<div>', and '<|custom|>' inside tool JSON string args survive
  // 1-byte chunked streaming intact without corrupting JSON or triggering tags.
  {
    const std::string html_tool =
        "<|message_model|>write_file<|content_invoke_tool_json|>"
        "{\"name\":\"write_file\",\"args\":{\"html\":\"<div>a < b && <|not_a_tag|></div>\"}}"
        "<|end_message|><|content_model_end_sampling|>";
    VellumParseOptions write_opts;
    write_opts.tools_allowed = true;
    write_opts.allowed_tools = {"write_file"};
    VellumStreamParser p(write_opts);
    for (char ch : html_tool) {
      assert(p.feed(std::string_view(&ch, 1)));
    }
    assert(p.finish(false));
    assert(p.ok() && p.ended() && p.tool_calls().size() == 1);
    expect_eq(p.tool_calls()[0].name, "write_file", "html tool name");
    expect_eq(p.tool_calls()[0].arguments_json,
              R"({"html":"<div>a < b && <|not_a_tag|></div>"})",
              "html/angle-bracket inside tool args");
  }
  // Bare text in auto mode (no <|content_text|> opener) flushes on <|end_message|>.
  {
    const auto r = parse_vellum_output(
        "<|message_model|>Just plain text<|end_message|><|content_model_end_sampling|>",
        false, auto_opts);
    assert(r.ok && r.ended && r.tool_calls.empty());
    expect_eq(r.content, "Just plain text", "bare text fallback in auto mode");
  }
}

}  // namespace

int main() {
  test_effort_levels_and_placement();
  test_model_identity_tools_and_full_conversation();
  test_prompt_edge_cases_and_refusals();
  test_streaming_parser_chunk_parity();
  test_partial_tag_and_utf8_buffering();
  test_strict_malformed_tool_refusals();
  std::cout << "VELLUM_PROMPT_PARSER_PASS all=6\n";
  return 0;
}
