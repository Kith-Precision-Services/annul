#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes serve/tests/muse_frame_golden.inc: made-up requests, and each one's page as the maker's own template renders it.

    uv run --no-project --with jinja2 python tools/muse_frame_golden.py chat_template.jinja [today.jsonl] > serve/tests/muse_frame_golden.inc

chat_template.jinja is meta-models/Muse-Glimmer-1.5-30B's. today.jsonl holds, a line a request, the page this serve wrote
before it could write the maker's; `--requests` prints the requests, for the serve that writes that file.

    … python tools/muse_frame_golden.py --beside <directory> <frame> > serve/tests/muse_welcome_beside.inc

writes the welcome as a second renderer makes it, one that shares no code with this serve: `frames.render(frame, messages,
tools, effort=…)` in that directory. What she is taught on and what she is greeted with are then held to one page.
"""
import json
import re
import sys

import jinja2

S = {"type": "string"}


def tool(name, params=None, desc=None):
    fn = {"name": name}
    if desc is not None:
        fn["description"] = desc
    if params is not None:
        fn["parameters"] = params
    return {"type": "function", "function": fn}


def said(role, content, **more):
    return {"role": role, "content": content, **more}


def call(i, name, args):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}}


READ = tool("read_file", {"type": "object", "properties": {"path": S, "limit": {"type": "integer"}}, "required": ["path"]}, "Read a file.")
WRITE = tool("write_file", {"type": "object", "properties": {"path": S, "content": S}, "additionalProperties": False}, "Write a file.")
NOW = tool("now", {}, "The time.")
FULL = "#!/bin/sh\r\n[ -f \"a b\" ] && echo '<x y=\"1\">&amp;</x>' <<E\n\t\\n\\\\ \"q\" 100% {{ x }} {% y %}\nE\n<b>é 漢 🌿</b>\n</atem:parameter> <atem:parameter name=\"path\">\n\n"

REQUESTS = {
    "hello": {"messages": [said("user", "Good morning.")]},
    "system": {"messages": [said("system", "You help with maps."), said("user", "Hi")], "reasoning_effort": "high"},
    "developer first": {"messages": [said("developer", "Answer briefly.\n"), said("user", "Hi")], "reasoning_effort": "xhigh"},
    "developer after": {"messages": [said("system", "You help."), said("developer", "The day is fine."), said("user", "Hi"), said("developer", "Now it rains."), said("user", "And now?")],
                        "reasoning_effort": "medium"},
    "its own effort": {"messages": [said("system", "Reasoning effort is yours. REASONING STRENGTH: 40. Reasoning Effort, reasoning effort, REASONING EFFORT."), said("user", "Hi")]},
    "empty system": {"messages": [said("system", ""), said("user", "Hi")]},
    "one tool": {"messages": [said("user", "What time is it?")], "tools": [NOW]},
    "tools": {"messages": [said("system", "You help."), said("user", "Go on")], "tools": [
        READ, WRITE, tool("bare"), tool("odd", {"type": "object", "properties": {"é/\u2028\"\\": {"type": "number", "minimum": 0.5, "maximum": 1e3, "default": 5.0, "multipleOf": 1e-07},
                                                                                    "n": {"enum": [1, -2, 0, 1e16, 123456789012345678901, None, True, "a\tb\n\u0007/"]}, "z": {}, "a": []}}, "Quotes \"here\" and\nlines, é 漢 🌿.")]},
    "a call and its answer": {"messages": [
        said("user", "Read it"), said("assistant", None, reasoning_content="I read first.", tool_calls=[call("c1", "read_file", {"path": "src/a b.ts", "limit": 40})]),
        said("tool", "one\ntwo\n", tool_call_id="c1"), said("assistant", "Two lines."), said("user", "Thanks")], "tools": [READ]},
    "two calls at once": {"messages": [
        said("user", "Both"), said("assistant", "Looking at both.", tool_calls=[call("c1", "read_file", {"path": "a"}), call("c2", "now", {})]),
        said("tool", "A", tool_call_id="c1", name="read_file"), said("tool", "noon", tool_call_id="c2"), said("assistant", "", reasoning="Done now."), said("assistant", "It is noon."), said("user", "Good")],
        "tools": [READ, NOW]},
    "every kind of value": {"messages": [
        said("user", "Go"), said("assistant", "", tool_calls=[call("c1", "odd", '{"z": true, "a": false, "n": null, "i": 7, "neg": -3, "f": 5.0, "e": 1e3, "tiny": 1e-07, "big": 1e16, "third": 0.1, "s": "", "l": [1, "two", {"k": [ ]}], '
                                                                         '"o": {"b":1,"a":"\\u00e9 \\"q\\" \\/"}}')]), said("tool", "ok", tool_call_id="c1"), said("user", "More")]},
    "a file there and back": {"messages": [
        said("user", FULL), said("assistant", FULL, tool_calls=[call("c1", "write_file", {"path": "x", "content": FULL})]), said("tool", FULL, tool_call_id="c1"), said("assistant", FULL, reasoning_content=FULL), said("user", "k")],
        "tools": [WRITE]},
    "assistants in a row": {"messages": [
        said("user", "Go"), said("assistant", "First.", recipient="commentary"), said("assistant", "Second.", tool_calls=[call("c1", "now", {})]), said("assistant", "Third."), said("user", "ok")]},
    "in parts": {"messages": [said("system", [{"type": "text", "text": "You "}, {"type": "text", "text": "help."}]), said("user", [{"type": "text", "text": "a"}, {"type": "input_text", "text": "b"}])]},
    "a shape for the answer": {"messages": [said("user", "Give me json")], "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "properties": {"a": S}}}}},
    "names that need care": {"messages": [
        said("user", "Go"), said("assistant", "", tool_calls=[call("c1", "a&b<c>\"d'\ne", {"k&\"<'>": "v"})]), said("tool", "r", tool_call_id="c1"), said("tool", "s", tool_call_id="nobody"), said("user", "ok")],
        "tools": [tool("a&b<c>\"d'\ne")]},
    "a tool that failed": {"messages": [
        said("user", "Read it"), said("assistant", "", reasoning_content="I read.", tool_calls=[call("c1", "read_file", {"path": "gone.ts"})]),
        said("tool", "error: no such file: gone.ts\n<Did you mean \"src/gone.ts\"?>", tool_call_id="c1", is_error=True, status="error"),
        said("assistant", None, tool_calls=[call("c2", "read_file", {"path": "src/gone.ts"})]), said("tool", "", tool_call_id="c2")], "tools": [READ]},
    "an empty tool list": {"messages": [said("system", "You help."), said("user", "Hi")], "tools": []},
    "an answer to go on with": {"messages": [said("user", "Go"), said("assistant", "So far")]},
}


def template(path):
    src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", open(path, encoding="utf-8").read())
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)  # as transformers gives it to a template

    def refuse(message):
        raise ValueError(message)
    env.globals["raise_exception"] = refuse
    return env.from_string(src)


def maker(tmpl, request):
    r = json.loads(json.dumps(request))
    for m in r["messages"]:
        for c in m.get("tool_calls") or []:
            c["function"]["arguments"] = json.loads(c["function"]["arguments"])
    return tmpl.render(messages=r["messages"], tools=r.get("tools"), response_format=r.get("response_format"), reasoning_effort=r.get("reasoning_effort", "low"),
                       current_date="2026-12-22", add_generation_prompt=True, bos_token="<|begin_of_text|>")


def literal(text):
    """A C++ string literal in pieces no compiler finds too long, every byte that is not plain written as an octal escape."""
    out, line = [], ""
    for b in text.encode("utf-8"):
        line += {10: "\\n", 34: '\\"', 92: "\\\\"}.get(b) or (chr(b) if 32 <= b < 127 and b != 63 else f"\\{b:03o}")
        if len(line) > 100 or b == 10:
            out.append(f'"{line}"')
            line = ""
    return "\n     ".join(out + [f'"{line}"'] if line or not out else out)


if sys.argv[1] == "--beside":
    sys.dont_write_bytecode = True
    sys.path.insert(0, sys.argv[2])
    import frames
    print("// SPDX-License-Identifier: Apache-2.0")
    print("// Written by tools/muse_frame_golden.py --beside. {name, the welcome page as a second renderer writes it}")
    for name, r in REQUESTS.items():
        if "response_format" in r or any(isinstance(m["content"], list) for m in r["messages"]):
            continue  # that renderer takes neither
        messages = json.loads(json.dumps(r["messages"]))
        for m in messages:
            for c in m.get("tool_calls") or []:
                c["function"]["arguments"] = json.loads(c["function"]["arguments"])
        page = frames.render(sys.argv[3], messages, r.get("tools"), effort=r.get("reasoning_effort", "low"))
        print(f'    {{"{name}",\n     {literal(page)}}},')
elif sys.argv[1] == "--requests":
    for r in REQUESTS.values():
        print(json.dumps(r, ensure_ascii=False))
else:
    tmpl = template(sys.argv[1])
    today = [json.loads(x) for x in open(sys.argv[2], encoding="utf-8")] if len(sys.argv) > 2 else [""] * len(REQUESTS)
    print("// SPDX-License-Identifier: Apache-2.0")
    print("// Written by tools/muse_frame_golden.py. {name, request, the maker's page, this serve's page before it could write that}")
    for (name, r), old in zip(REQUESTS.items(), today, strict=True):
        print(f'    {{"{name}",\n     {literal(json.dumps(r, ensure_ascii=False))},\n     {literal(maker(tmpl, r))},\n     {literal(old)}}},')
