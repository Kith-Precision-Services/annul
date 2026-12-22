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
  std::string finish;
  std::string sse;            // every event a streamed answer sent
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
  std::string sse;
  for (const auto& event : job->sse_queue) sse += event;
  return {job->finish_reason, sse, job->cached_toks, static_cast<int32_t>(job->ptoks.size()), job->first_message_end};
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

// A tool's name is already written when it is asked for by name, so the tiny mind's words are its call's body.
void test_a_cut_call_says_length(MuseScheduler& sched) {
  const std::string named = R"("tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}],)"
                            R"("tool_choice":{"type":"function","function":{"name":"read_file"}},)";
  const Asked cut = ask(sched, "{" + named + R"("stream":true,"temperature":0,"max_tokens":12,"messages":[{"role":"user","content":")" +
                                   words(40, 5) + "\"}]}");
  assert(cut.sse.find("\"tool_calls\":[") != std::string::npos);  // what was written of it is handed over,
  assert(cut.sse.find(R"("finish_reason":"length")") != std::string::npos);  // and the reader is told it was cut
  assert(cut.sse.find(R"("finish_reason":"tool_calls")") == std::string::npos);
}

void test_what_an_answer_with_calls_says_it_ended_by() {
  const auto calls = [](const std::string& raw) {
    MuseStreamChannelParser p;
    size_t n = p.feed(raw).tool_calls.size();
    n += p.finish().tool_calls.size();
    assert(parse_muse_channels(raw).tool_calls.size() == n);  // both roads see the same calls
    return n;
  };
  const std::string whole = "<|start|>assistant to=read_file<|message|>{\"path\":\"a\"}", cut = "<|start|>assistant to=read_file<|message|>{\"pa";
  assert(calls(whole) == 1 && finish_of(true, "stop") == "tool_calls");
  assert(calls(cut) == 1 && finish_of(true, "length") == "length");
  assert(calls(whole + "<|eom|>" + cut) == 2 && finish_of(true, "length") == "length");  // the last of them was cut
  assert(finish_of(false, "stop") == "stop" && finish_of(false, "length") == "length");
  std::printf("[PASS] a cut call says length, and a whole one tool_calls\n");
}

// What a reader gets of an answer, by both roads: whole, and streamed at every width a chunk can have.
MuseParsedOutput heard(const std::string& raw, const std::string& tools, bool cut = false) {
  auto req = parse_openai_chat_request("{\"tools\":" + tools + R"(,"messages":[{"role":"user","content":"hi"}]})", CliOptions{});
  const auto whole = parse_muse_channels(raw, {}, req.tool_schemas, cut);
  for (size_t width = 1; width <= raw.size(); ++width) {
    MuseJob job("t", 0, {}, req, MuseToolConstraint{});
    MuseParsedOutput streamed;
    const auto add = [&](const MuseStreamChannelParser::Delta& d) {
      streamed.reasoning += d.reasoning;
      streamed.content += d.content;
      for (const auto& call : d.tool_calls) streamed.tool_calls.push_back(call);
    };
    for (size_t at = 0; at < raw.size(); at += width) add(job.parser.feed(raw.substr(at, width)));
    add(job.parser.finish(cut));
    assert(streamed.content == whole.content && streamed.reasoning == whole.reasoning);
    assert(streamed.tool_calls.size() == whole.tool_calls.size());
    for (size_t i = 0; i < whole.tool_calls.size(); ++i) {
      assert(streamed.tool_calls[i].name == whole.tool_calls[i].name);
      assert(streamed.tool_calls[i].arguments == whole.tool_calls[i].arguments);
    }
  }
  return whole;
}

std::string tool(const std::string& name, const std::string& parameters) {
  return R"({"type":"function","function":{"name":")" + name + R"(","parameters":)" + parameters + "}}";
}
std::string invoke(const std::string& name, const std::string& inside) {
  return "<|start|>assistant to=" + name + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n" + inside +
         "</atem:invoke>\n</atem:function_calls>";
}
std::string param(const std::string& name, const std::string& value) {
  return "<atem:parameter name=\"" + name + "\">" + value + "</atem:parameter>\n";
}
void expect(const std::string& got, const std::string& want) {
  if (got == want) return;
  std::fprintf(stderr, "[FAIL] got  %s\n       want %s\n", got.c_str(), want.c_str());
  std::exit(1);
}

void test_a_value_is_what_its_schema_says() {
  // One field `v` under a schema, one bare value, and the arguments that reach the reader.
  const std::string defs = R"(,"$defs":{"Name":{"type":"string"},"Level":{"enum":["1","2"]},"a/b":{"type":"string"},)"
                           R"("Loop":{"$ref":"#/$defs/Loop"}})";
  const auto value = [&](const std::string& schema, const std::string& said, const std::string& want) {
    const std::string field = schema.empty() ? "" : "\"v\":" + schema;
    const auto out = heard(invoke("f", param("v", said)), "[" + tool("f", R"({"type":"object","properties":{)" + field + "}" + defs + "}") + "]");
    assert(out.tool_calls.size() == 1);
    expect(out.tool_calls[0].arguments, "{\"v\":" + want + "}");
  };
  const std::string text = R"({"type":"string"})", whole = R"({"type":"integer"})", any;
  // A text is its text, whatever it looks like.
  value(text, R"({"name":"demo","private":true})", R"("{\"name\":\"demo\",\"private\":true}")");
  value(text, "[package]\nname = \"demo\"\n", R"("[package]\nname = \"demo\"\n")");
  value(text, "[ -f .env ] && . ./.env", R"("[ -f .env ] && . ./.env")");
  for (const char* bare : {"true", "null", "90210", "1.10", "00123", " padded "}) value(text, bare, "\"" + std::string(bare) + "\"");
  value(text, "\"quoted\"", R"("\"quoted\"")");
  value(text, "", R"("")");
  // Another type is read as JSON when it parses whole and fits, and is text when it does not.
  value(whole, "300", "300");
  value(whole, "\n300\n", "300");
  value(whole, "3.5", R"("3.5")");
  value(whole, "five", R"("five")");
  value(whole, "true", R"("true")");
  value(R"({"type":"number"})", "4.5", "4.5");
  value(R"({"type":"number"})", "1e999", R"("1e999")");
  value(R"({"type":"boolean"})", "false", "false");
  value(R"({"type":"array","items":{"type":"integer"}})", "[8080, 8443]", "[8080, 8443]");
  value(R"({"type":"object"})", R"({"id": 7})", R"({"id": 7})");
  value(R"({"type":"object"})", R"({"id": 7)", R"("{\"id\": 7")");
  value(R"({"type":"array"})", R"(["a"], "more": "b")", R"("[\"a\"], \"more\": \"b\"")");  // two members are not one value
  // Nullable, union, enum, const and $ref.
  for (const char* maybe : {R"({"type":["string","null"]})", R"({"anyOf":[{"type":"string"},{"type":"null"}]})",
                            R"({"oneOf":[{"$ref":"#/$defs/Name"},{"type":"null"}]})", R"({"type":"string","nullable":true})"}) {
    value(maybe, "null", "null");
    value(maybe, "1984", R"("1984")");
    value(maybe, "[x]", R"("[x]")");
  }
  value(R"({"anyOf":[{"type":"integer"},{"type":"string"}]})", "25", "25");
  value(R"({"anyOf":[{"type":"integer"},{"type":"string"}]})", "1.10", R"("1.10")");
  value(R"({"anyOf":[{"type":"boolean"},{"type":"array","items":{"type":"string"}}]})", "[\"ready\"]", "[\"ready\"]");
  value(R"({"enum":["1.10","2.0"]})", "1.10", R"("1.10")");
  value(R"({"enum":[1,"2"]})", "1", "1");
  value(R"({"enum":[1,"2"]})", "2", R"("2")");
  value(R"({"const":"7"})", "7", R"("7")");
  value(R"({"$ref":"#/$defs/Level"})", "2", R"("2")");
  value(R"({"$ref":"#/$defs/a~1b"})", "true", R"("true")");
  value(R"({"allOf":[{"$ref":"#/$defs/Name"},{"description":"who"}]})", "true", R"("true")");
  value(R"({"$ref":"#/$defs/Loop"})", "1", "1");
  // No word on the field: JSON only when it is whole.
  for (const std::string& silent : {any, std::string("{}"), std::string(R"({"description":"any"})")}) {
    value(silent, R"({"a":[1]})", R"({"a":[1]})");
    value(silent, "true", "true");
    value(silent, "[package]", R"("[package]")");
    value(silent, "{not json}", R"("{not json}")");
  }
  const auto extra = heard(invoke("f", param("k", "true")), "[" + tool("f", R"({"type":"object","additionalProperties":{"type":"string"}})") + "]");
  expect(extra.tool_calls[0].arguments, R"({"k":"true"})");
  const auto unknown = heard(invoke("g", param("k", "[package]") + param("n", "3")), "[" + tool("f", "{}") + "]");
  expect(unknown.tool_calls[0].arguments, R"({"k":"[package]","n":3})");
  std::printf("[PASS] a value is what its schema says\n");
}

void test_each_call_keeps_its_own() {
  const std::string fields = R"({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"n":{"type":"integer"}}})";
  const std::string name = "mcp__a_long_server_name_of_a_plugin__another_long_tool";  // longer than any other header
  const std::string tools = "[" + tool("write", fields) + "," + tool("read", fields) + "," + tool(name, fields) + "]";
  const auto calls = [&](const std::string& raw, const std::vector<std::pair<std::string, std::string>>& want, bool cut = false) {
    const auto out = heard(raw, tools, cut);
    assert(out.tool_calls.size() == want.size());
    for (size_t i = 0; i < want.size(); ++i) {
      expect(out.tool_calls[i].name, want[i].first);
      expect(out.tool_calls[i].arguments, want[i].second);
    }
    return out;
  };
  const std::string open = "<|start|>assistant to=read<|message|><atem:function_calls>\n<atem:invoke name=\"read\">\n";
  // Several in one turn, words before them, the last one ended by the answer itself.
  const auto said = calls(" to=self<|message|>Both.<|eom|><|start|>assistant to=commentary<|message|>Looking.<|eom|>" +
                              invoke("read", param("path", "a") + param("n", "3")) + "<|eom|>" + invoke(name, param("path", "true")),
                          {{"read", R"({"path":"a","n":3})"}, {name, R"({"path":"true"})"}});
  assert(said.reasoning == "Both." && said.content == "Looking.");
  // A block that never closes ends at its message, or where the next call begins, and takes nothing of the other's.
  calls(open + param("path", "a") + "<|eom|>" + invoke("write", param("path", "b")), {{"read", R"({"path":"a"})"}, {"write", R"({"path":"b"})"}});
  calls(open + param("path", "a") + "<atem:invoke name=\"write\">\n" + param("path", "b") + "</atem:invoke>", {{"read", R"({"path":"a"})"}, {"write", R"({"path":"b"})"}});
  // Nor does a value that never closes lose what it says.
  calls(open + "<atem:parameter name=\"path\">src/a.ts\n</atem:invoke>\n</atem:function_calls>", {{"read", R"({"path":"src/a.ts"})"}});
  calls(open + param("n", "1") + param("n", "2") + "</atem:invoke>", {{"read", R"({"n":2})"}});
  // Words the form has no place for are handed on as she wrote them: a call never arrives emptied.
  const auto on = [&](const std::string& message) {
    return std::vector<std::pair<std::string, std::string>>{{"read", "{\"input\":\"" + json_escape(message) + "\"}"}};
  };
  for (const std::string inside : {"<tool:parameter name=\"path\">a</tool:parameter>\n", "{\"path\": \"a\"}\n", "<atem:parameter>a</atem:parameter>\n",
                                   "<atem:parameter name=\"n\">1</atem:parameter>\n<parameter name=\"path\">a</parameter>\n"}) {
    const std::string message = invoke("read", inside);
    calls(message, on(message.substr(message.find("<|message|>") + 11)));
  }
  calls(invoke("read", ""), {{"read", "{}"}});  // a tool that takes nothing
  calls(open + param("n", "1") + "<atem:parameter name=\"path\"", on(open.substr(open.find("<|message|>") + 11) + param("n", "1") + "<atem:parameter name=\"path\""));
  calls("<|start|>assistant to=read<|message|>" + param("path", "a") + "</atem:invoke>\n</atem:function_calls>", {{"read", R"({"path":"a"})"}});
  // A file may speak of the form itself.
  const std::string page = "Close with </atem:invoke> or </function>, open with <atem:invoke name=\"x\"> or <function name=\"y\">.";
  calls(invoke("write", param("content", page) + param("path", "p.md")), {{"write", "{\"content\":\"" + json_escape(page) + R"(","path":"p.md"})"}});
  const std::string raw_text = "*** Open Freeform\n*** Add File: p.md\n" + page + "\n" + param("path", "x") + "*** End Freeform";
  calls("<|start|>assistant to=write<|message|>" + raw_text, {{"write", "{\"input\":\"" + json_escape(raw_text) + "\"}"}});
  const std::string object = "{\"content\":\"" + json_escape(page) + "\"}";
  calls("<|start|>assistant to=write<|message|>" + object, {{"write", object}});
  std::printf("[PASS] each call keeps its own, streamed or not\n");
}

// The token limit fell inside the last call: it is handed over open, so that nobody runs half a command.
void test_a_cut_call_stays_open() {
  const std::string tools = "[" + tool("run", R"({"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}}})") + "]";
  const std::string whole = invoke("run", param("timeout", "15") + param("command", "rm -r /tmp/old"));
  const std::string body = whole.substr(whole.find("<|message|>") + 11);
  const size_t head = whole.size() - body.size();
  const size_t closed = whole.find("</atem:invoke>") + 14;
  assert(heard(whole.substr(0, head), tools, true).tool_calls.empty());  // nothing of it was written yet
  for (size_t at = head + 1; at <= whole.size(); ++at) {
    const auto out = heard(whole.substr(0, at), tools, /*cut=*/true);
    assert(out.tool_calls.size() == 1 && out.content.empty());
    assert(kps::serve::tool_value_detail::one_json_value(out.tool_calls[0].arguments).has_value() == (at >= closed));
  }
  expect(heard(whole.substr(0, whole.find("/old")), tools, true).tool_calls[0].arguments, R"({"timeout":15,"command":"rm -r /tmp)");
  expect(heard("<|start|>assistant to=run<|message|>*** Open Fr", tools, true).tool_calls[0].arguments, R"({"input":"*** Open Fr)");
  // A header the limit fell in is no word of hers; and the last words of an answer all arrive.
  assert(heard("<|start|>assistant to=commentary<|message|>Now.<|eom|><|start|>assistant to=ru", tools, true).content == "Now.");
  for (const char* last : {"Send to", "Set to=", "if x <", "a <|", "<|eo", "to=user"}) {
    assert(heard(std::string("<|start|>assistant to=user<|message|>") + last, tools).content == last);
  }
  std::printf("[PASS] a cut call stays open, and an answer's last words arrive\n");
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
  test_what_an_answer_with_calls_says_it_ended_by();
  test_a_value_is_what_its_schema_says();
  test_each_call_keeps_its_own();
  test_a_cut_call_stays_open();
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
  fresh_seat(test_a_cut_call_says_length);
  fresh_seat([&](MuseScheduler& s) { test_a_full_seat_gives_its_oldest_page(s, init.max_slots); });
  return 0;
}
