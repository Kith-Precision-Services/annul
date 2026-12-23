// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KPS / Annul Contributors
//
// What Muse writes to a tool is what reaches it: each spelling her template teaches and each one she has been seen to
// use, whole and streamed. No model and no card.

#define main annul_muse_serve_main
#include "../src/annul_muse_serve.cpp"
#undef main

#include <cassert>
#include <cstdio>
#include <cstdlib>

namespace {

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
  const std::string frames = "</atem:invoke>\n</atem:function_calls>\n<atem:function_calls>\n";
  for (const std::string between : {frames, frames.substr(0, frames.find("<atem:f")), std::string("</atem:invoke><atem:function_calls>")}) {  // each in its own frame
    calls(open + param("path", "a") + between + "<atem:invoke name=\"write\">\n" + param("path", "b") + "</atem:invoke>\n</atem:function_calls>",
          {{"read", R"({"path":"a"})"}, {"write", R"({"path":"b"})"}});
  }
  // Nor does a value that never closes lose what it says.
  calls(open + "<atem:parameter name=\"path\">src/a.ts\n</atem:invoke>\n</atem:function_calls>", {{"read", R"({"path":"src/a.ts"})"}});
  calls(open + param("n", "1") + param("n", "2") + "</atem:invoke>", {{"read", R"({"n":2})"}});
  // Words the form has no place for are handed on as she wrote them: a call never arrives emptied.
  const auto on = [&](const std::string& message) {
    return std::vector<std::pair<std::string, std::string>>{{"read", "{\"input\":\"" + json_escape(message) + "\"}"}};
  };
  for (const std::string inside : {"<tool:parameter name=\"where\">a</tool:parameter>\n", "{\"where\": \"a\"}\n", "<atem:parameter>a</atem:parameter>\n",
                                   "<atem:parameter name=\"n\">1</atem:parameter>\n<parameter name=\"where\">a</parameter>\n"}) {
    const std::string message = invoke("read", inside);
    calls(message, on(message.substr(message.find("<|message|>") + 11)));
  }
  calls(invoke("read", ""), {{"read", "{}"}});  // a tool that takes nothing
  for (const std::string stopped : {"<function name=read>", "<atem:function_calls>\n<atem:invoke name=\"read\">\n"}) {  // opened, and no more
    calls("<|start|>assistant to=read<|message|>" + stopped, on(stopped));
  }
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

// The block as her maker's template writes it, sign for sign, and the other ways she has been seen to write a call.
void test_every_spelling_arrives() {
  const std::string str = R"({"type":"string"})";
  const std::string tools =
      "[" + tool("tools.write", R"({"type":"object","properties":{"path":)" + str + R"(,"content":)" + str + "}}") + "," +
      tool("deploy", R"({"type":"object","properties":{"service":)" + str + R"(,"replicas":{"type":"integer"},"enabled":{"type":"boolean"},)" +
                         R"("rollback":{"type":["string","null"]},"ports":{"type":"array"},"limits":{"type":"object"}}})") + "," +
      tool("look", R"({"type":"object","properties":{"input":)" + str + R"(},"required":["input"]})") + "," +
      tool("find", R"({"type":"object","properties":{"query":)" + str + R"(,"limit":{"type":"integer"}}})") + "," + tool("status", "{}") + "]";
  const auto to = [](const std::string& name, const std::string& message) { return "<|start|>assistant to=" + name + "<|message|>" + message; };
  const auto one = [&](const std::string& name, const std::string& message, const std::string& want) {
    const auto out = heard(to(name, message), tools);
    assert(out.tool_calls.size() == 1 && out.content.empty() && out.tool_calls[0].name == name);
    expect(out.tool_calls[0].arguments, want);
  };
  const auto as_written = [&](const std::string& name, const std::string& message) {
    one(name, message, "{\"input\":\"" + json_escape(message) + "\"}");
  };
  const std::string open = "<atem:function_calls>\n<atem:invoke name=\"", shut = "</atem:invoke>\n</atem:function_calls>";

  // Her template: a value over several lines with its quotes and its last newline, a name with a dot, every type.
  const std::string lines = "This is the value for the second parameter\nthat can span\n\"multiple\" lines\n";
  one("tools.write", open + "tools.write\">\n" + param("path", " a b ") + param("content", lines) + shut,
      "{\"path\":\" a b \",\"content\":\"" + json_escape(lines) + "\"}");
  one("deploy", open + "deploy\">\n" + param("service", "8080") + param("replicas", "3") + param("enabled", "true") + param("rollback", "null") +
                    param("ports", "[8080, 8443]") + param("limits", R"({"cpu": "2000m", "memory": 4.5})") + shut,
      R"({"service":"8080","replicas":3,"enabled":true,"rollback":null,"ports":[8080, 8443],"limits":{"cpu": "2000m", "memory": 4.5}})");
  one("status", open + "status\">\n" + shut, "{}");
  const auto two = heard(to("find", open + "find\">\n" + param("query", "a") + shut) + "<|eom|>" + to("status", open + "status\">\n" + shut), tools);
  assert(two.tool_calls.size() == 2);
  expect(two.tool_calls[0].arguments, R"({"query":"a"})");

  // Seen: the block without its frame, `function` for `invoke`, names without quotes, and no block at all.
  const std::string text = "*** Open Freeform\n*** Read File: src/retry.ts\n@@ 1-60\n*** End Freeform";
  const std::string input = "{\"input\":\"" + json_escape(text) + "\"}";
  one("look", "<atem:invoke name=\"look\">\n" + param("input", text) + "</atem:invoke>", input);
  one("look", "<function name=look>\n<atem:parameter name=input>" + text + "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", input);
  one("look", "<function name=\"look\">" + param("input", text) + "</function>", input);
  one("look", param("input", text), input);
  one("look", text, input);
  one("look", input, input);
  one("find", R"({"arguments": {"query": "a"}})", R"({"arguments": {"query": "a"}})");  // her own JSON, byte for byte

  // Seen, in another form's tags: the call she plainly meant, in any frame, closed or not.
  const std::string bus = R"({"query":"bus"})";
  for (const std::string inside : {R"(<tool:parameter name="query">bus</tool:parameter>)", R"(<tool:parameter name="query">bus</atem:parameter>)",
                                   R"(<parameter name="query">bus</parameter>)", "<parameter name=query>bus</parameter>", "<parameter=query>bus</parameter>",
                                   "<query>bus</query>", "<atem:query>bus</atem:query>", R"({"query":"bus"})"}) {
    for (const std::string gap : {"", "\n"}) {
      one("find", open + "find\">" + gap + inside + gap + shut, bus);
      one("find", "<atem:invoke name=\"find\">" + gap + inside + gap + "</invoke>", bus);
      one("find", "<function=find>" + gap + inside + gap + "</function>", bus);
      one("find", "<tool_call name=\"find\">" + gap + inside + gap + "</tool_call>", bus);
      one("find", "<function name=\"find\">" + gap + inside, bus);
    }
  }
  one("find", R"(<tool_call>{"name": "find", "arguments": {"query": "bus", "limit": 10}}</tool_call>)", R"({"query": "bus", "limit": 10})");
  one("find", R"(<tool_call>{"name": "find", "arguments": {"query": "bus"}})", R"({"query": "bus"})");
  one("find", param("query", "7") + "<parameter=limit>7</parameter>", R"({"query":"7","limit":7})");  // by the schema, as ever
  // Seen, and not plainly a call: she wrote it, so the reader gets it. It never arrives as {}, and never as a guess.
  for (const std::string& message : {
           std::string("query: bus"), std::string("bus"), open + "find\">bus" + shut, open + "find\"><atem:parameter>bus</atem:parameter>" + shut,
           std::string(R"(<tool_call>{"name": "look", "arguments": {"query": "bus"}}</tool_call>)"),    // another tool's name
           std::string("<function=look><parameter=query>bus</parameter></function>"),
           std::string("<query>a</query>\n<query>b</query>"),                                          // said twice
           std::string("<query>bus</query>\n<where>src</where>"),                                      // not its field
           std::string("<query>bus</query> in src"), std::string("Try <query>bus</query>"),            // words beside it
           std::string("<query>bus"), std::string("<query>bus</limit>"),                               // never closed
           std::string("<query>say </query> twice</query>")}) {                                        // where does it end?
    as_written("find", message);
  }
  std::printf("[PASS] every spelling she uses arrives\n");
}

// Each body as it was kept from real runs of these six tools, and what must reach the reader.
void test_the_calls_we_lost() {
  const auto takes = [](std::initializer_list<const char*> fields) {
    std::string p;
    for (const char* f : fields) p += (p.empty() ? "\"" : ",\"") + std::string(f) + R"(":{"type":"string"})";
    return R"({"type":"object","properties":{)" + p + "}}";
  };
  const std::string tools = "[" + tool("grep", takes({"pattern", "path"})) + "," + tool("read_file", takes({"path"})) + "," + tool("list_dir", takes({"path"})) +
                            "," + tool("glob", takes({"pattern"})) + "," + tool("run_tests", takes({"target"})) + "," +
                            tool("write_file", takes({"path", "content"})) + "]";
  const auto lost = [&](const std::string& name, const std::string& message, const std::string& want) {
    const auto out = heard("<|start|>assistant to=" + name + "<|message|>" + message, tools);
    assert(out.tool_calls.size() == 1 && out.tool_calls[0].name == name);
    expect(out.tool_calls[0].arguments, want.empty() ? "{\"input\":\"" + json_escape(message) + "\"}" : want);
  };
  const auto kept = [&](const std::string& name, const std::string& message) { lost(name, message, ""); };
  const auto meant = [&](const std::string& name, const std::string& message, const std::string& want) {
    lost(name, message, want);
    kept(name, "x " + message);        // one word beside it, and it is no longer plainly a call
    kept(name, message + " x");
    kept("unoffered", message);        // nor for a tool nobody offered
  };
  meant("glob", "<parameter name=\"pattern\">src/router.ts</parameter>\n</invoke>", R"({"pattern":"src/router.ts"})");
  meant("grep", "<parameter name=\"path\">src</parameter>\n<parameter name=\"pattern\">export</parameter>\n</invoke>", R"({"path":"src","pattern":"export"})");
  meant("grep", "<atem=\"grep\">\n<atem=\"pattern\">buildQuery</atem=\"pattern\">\n<atem=\"path\">src/sql/</atem=\"path\">\n</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
       R"({"pattern":"buildQuery","path":"src/sql/"})");
  meant("grep", "<atem=\"grep\">\n<atem=\"pattern\">rateLimit</atem=\"pattern\">\n<atem=\"path\">src/http/</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
       R"({"pattern":"rateLimit","path":"src/http/"})");
  meant("grep", "<function=grep>\n<parameter name=arguments>{\"pattern\": \"formatDate\", \"path\": \"src/util/\"}</parameter>\n</function>",
       R"({"pattern": "formatDate", "path": "src/util/"})");
  meant("grep", "<function=grep>\n<parameter=pattern>function decodeJwt</parameter>\n<parameter=path>src/auth/</parameter>\n</function>",
       R"({"pattern":"function decodeJwt","path":"src/auth/"})");
  meant("grep", "<function_call>{\"pattern\": \"function loadUser\", \"path\": \"src/\"}</function_call>", R"({"pattern": "function loadUser", "path": "src/"})");
  meant("grep", "<grep>\n<grep>\n<parameter name=\"pattern\">loadUser</parameter>\n<parameter name=\"path\">lib</parameter>\n</grep>\n</grep>\n",
       R"({"pattern":"loadUser","path":"lib"})");
  meant("grep", "<pattern>hashPassword</pattern>\n<path>src/auth/</path>", R"({"pattern":"hashPassword","path":"src/auth/"})");
  meant("grep", "<pattern>renderTemplate</pattern>", R"({"pattern":"renderTemplate"})");
  meant("grep", "<tool_call name=\"grep\">\n{\"pattern\": \"sanitizeHtml\", \"path\": \"src/web/\"}\n</tool_call>", R"({"pattern": "sanitizeHtml", "path": "src/web/"})");
  meant("list_dir", "<path>src</path>", R"({"path":"src"})");
  meant("read_file", "<function=read_file>\n<parameter name=path>src/router.ts</parameter>\n</function=read_file>", R"({"path":"src/router.ts"})");
  meant("read_file", "<parameter name=path>package.json</parameter>", R"({"path":"package.json"})");
  meant("read_file", "<path>src/main.py</path>", R"({"path":"src/main.py"})");
  meant("read_file", "<read_file>\n<parameter name=\"path\">src/main.py</parameter>\n</function>", R"({"path":"src/main.py"})");
  meant("run_tests", "<run_tests>\n<parameter name=\"target\">src/auth.ts</parameter>\n</invoke>", R"({"target":"src/auth.ts"})");
  meant("write_file", "<path>lib/noop.ts</path>\n<content>export function noop() {}</content>", R"({"path":"lib/noop.ts","content":"export function noop() {}"})");
  meant("run_tests", "<function name=run_tests>\n<parameter name=target>src/auth.ts</parameter>\n</function>", R"({"target":"src/auth.ts"})");
  meant("grep", "grep {\"pattern\": \"title\", \"path\": \"src/\"}", R"({"pattern": "title", "path": "src/"})");
  meant("grep", "grep{\"pattern\":\"emitEvent\",\"path\":\"src/bus/\"}", R"({"pattern":"emitEvent","path":"src/bus/"})");
  meant("grep", "<tool_call>grep({\"pattern\": \"title\"})</tool_call>", R"({"pattern": "title"})");
  // The same calls with each value on its own lines: one newline beside each tag is the form's, and never more.
  meant("grep", "<function=grep>\n<parameter=pattern>\nfunction decodeJwt\n</parameter>\n<parameter=path>\nsrc/auth/\n</parameter>\n</function>",
        R"({"pattern":"function decodeJwt","path":"src/auth/"})");
  meant("read_file", "<parameter name=path>\npackage.json\n</parameter>", R"({"path":"package.json"})");
  meant("read_file", "<path>\nsrc/main.py</path>", R"({"path":"src/main.py"})");
  meant("read_file", "<path>src/main.py\n</path>", R"({"path":"src/main.py"})");
  meant("read_file", "<path>\n</path>", R"({"path":""})");
  meant("grep", "<atem=\"grep\">\n<atem=\"pattern\">\nbuildQuery\n</atem=\"pattern\">\n</atem:invoke>", R"({"pattern":"buildQuery"})");
  meant("write_file", "<path>\nlib/noop.ts\n</path>\n<content>\n\n  export function noop() {}\t\r\n\n\n</content>",
        R"({"path":"lib/noop.ts","content":"\n  export function noop() {}\t\r\n\n"})");
  meant("write_file", "<path>\r\nlib/noop.ts\r\n</path>\r\n<content>\r\none\r\ntwo\r\n\r\n</content>",
        R"({"path":"lib/noop.ts","content":"one\r\ntwo\r\n"})");  // the one newline may be a carriage return and a line feed
  // Kept as she wrote them: a frame no form has, words beside the call, two calls in one.
  for (const auto& [name, message] : std::vector<std::pair<std::string, std::string>>{
           {"grep", "<grep, {\n\"pattern\": \"emitEvent\",\n\"path\": \"src/bus/\"\n}>"},
           {"grep", "<schema> {\"pattern\": \"slug\", \"path\": \"src/\"}"},
           {"grep", "grep the title in src"},
           {"grep", "grep({\"pattern\": \"title\"}"},
           {"grep", "read_file {\"path\": \"src/\"}"},
           {"list_dir", "<path>.</path>\n<glob>{\"pattern\": \"**/*.ts\"}</glob>"},
           {"read_file", "read_file<|message|>{\"path\": \"Makefile\"}"},
           {"write_file", "<answer>\n<schema>\n- name: write_file\n<required_keys>\n- path\n- content\n</required_keys>\n</schema>\n<required_keys>\n"
                          "<path>scripts/ping.sh</path>\n<content>echo ok</content>\n</required_keys>\n</answer>"}}) {
    kept(name, message);
  }

  // A file that holds such tags is a file, in each way she can send one.
  const std::string page = "<path>src</path>\n<content>\n<parameter name=\"path\">x</parameter>\n</content>\n<function=grep>\n{\"path\": \"y\"}\n</function>\n";
  const std::string quoted = "\"" + json_escape(page) + "\"";
  lost("write_file", "{\"path\":\"p.md\",\"content\":" + quoted + "}", "{\"path\":\"p.md\",\"content\":" + quoted + "}");
  lost("write_file", "<atem:function_calls>\n<atem:invoke name=\"write_file\">\n" + param("path", "p.md") + param("content", page) + "</atem:invoke>\n</atem:function_calls>",
       "{\"path\":\"p.md\",\"content\":" + quoted + "}");
  lost("write_file", "*** Open Freeform\n*** Add File: p.md\n" + page + "*** End Freeform", "");
  lost("write_file", "<path>p.md</path>\n<content>" + page + "</content>", "");       // its own closer stands inside: not plain
  lost("write_file", "p.md\n" + page, "");
  lost("write_file", page, "");
  std::printf("[PASS] the calls we lost arrive as she meant them\n");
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

void test_json_escape_utf8_sanitization() {
  // Valid ASCII + 2/3/4-byte UTF-8 sequences pass through verbatim.
  const std::string valid = "caf\xC3\xA9 \xE2\x80\x94 \xE4\xB8\xAD \xF0\x9F\x9A\x80";
  assert(json_escape(valid) == valid);
  // Lone continuation byte (e.g. stray 0xaf from a split BPE token) becomes U+FFFD.
  assert(json_escape(std::string("a\xAF" "b")) == "a\xEF\xBF\xBD" "b");
  // Truncated 2/3/4-byte lead bytes at end-of-string become U+FFFD per ill-formed byte.
  assert(json_escape(std::string("x\xC3")) == "x\xEF\xBF\xBD");
  assert(json_escape(std::string("x\xE2\x80")) == "x\xEF\xBF\xBD\xEF\xBF\xBD");
  assert(json_escape(std::string("x\xF0\x9F\x9A")) == "x\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD");
  // Overlong 2-byte encoding (0xC0 0xAF) and UTF-16 surrogate (U+D800 = ED A0 80) rejected.
  assert(json_escape(std::string("\xC0\xAF")) == "\xEF\xBF\xBD\xEF\xBF\xBD");
  assert(json_escape(std::string("\xED\xA0\x80")) == "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD");
  // Out-of-range (> U+10FFFF: F4 90 80 80) rejected.
  assert(json_escape(std::string("\xF4\x90\x80\x80")) == "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD");
  std::printf("[PASS] json_escape emits valid UTF-8 for stray/truncated BPE bytes\n");
}

}  // namespace

int main() {
  test_what_an_answer_with_calls_says_it_ended_by();
  test_a_value_is_what_its_schema_says();
  test_each_call_keeps_its_own();
  test_every_spelling_arrives();
  test_the_calls_we_lost();
  test_a_cut_call_stays_open();
  test_json_escape_utf8_sanitization();
  return 0;
}
