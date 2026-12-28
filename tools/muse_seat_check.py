#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KPS Authors
"""One check for every Muse seat, before a body lands and after, on the same prompts.

  python3 muse_seat_check.py http://127.0.0.1:8146 --slack 2048 --out before.json
  python3 muse_seat_check.py http://127.0.0.1:8146 --slack 2048 --out after.json --against before.json

Python because it runs on the seat's own box, which has nothing else. It waits for the seat to be idle before each
part, and for any server named by --beside that shares the GPU. It exits 1 when an answer is wrong or a page is lost.

--slack  the ring less the 2048-token window: 512 on a 2560 ring, 2048 on a 4096 one. Only an answer longer than
         that, written beside another caller, shows whether the page is kept.

Reading solo speed: compare draft_ms (one draft and its verify), never tok/s alone. Two bodies can write different
words from the same prompt, and tok/s moves with how well the words draft.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import pathlib
import statistics
import sys
import threading
import time
import urllib.parse
import urllib.request

RAFT = "Explain the Raft consensus algorithm: leader election, log replication and safety."
CODE = ("Write a Python function that merges two sorted lists into one sorted list, with a docstring and three "
        "test cases.")
STORY = "Write a long, detailed story about a lighthouse keeper and the storm that changed the coast."
WEATHER = "What is the weather in Oslo right now, in celsius? Use the tool."
TOOL = [{"type": "function", "function": {
    "name": "get_weather", "description": "Read the weather for a city",
    "parameters": {"type": "object", "required": ["city", "unit"], "properties": {
        "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}}}}]
GREEDY = {"temperature": 0}
SEEDED = {"temperature": 1, "top_p": 1, "min_p": 0.005}
WORDS = ("river candle marble falcon copper lantern willow harbor pepper violet anchor thunder saddle ribbon cedar "
         "pebble tulip magnet barrel walnut").split()


def user(text):
    return [{"role": "user", "content": text}]


class Seat:
    def __init__(self, url, model, beside):
        self.url, self.model, self.beside = url.rstrip("/"), model, beside

    def get(self, path, url=None):
        with urllib.request.urlopen((url or self.url) + path, timeout=10) as r:
            return json.loads(r.read())

    def busy(self):
        return sum(bool(s.get("is_processing")) for u in (self.url, *self.beside) for s in self.get("/slots", u))

    def wait_idle(self, limit=900):
        quiet, start = 0, time.time()
        while quiet < 4:
            quiet = 0 if self.busy() else quiet + 1
            if time.time() - start > limit:
                sys.exit(f"the seat was never idle in {limit} s; nothing measured")
            time.sleep(0.25)

    def drafts(self):
        h = self.get("/health")
        return h.get("draft_proposed", 0), h.get("draft_accepted", 0)

    def ask(self, messages, max_tokens, cut_after=None, **kw):
        """One streamed call. `cut_after` hangs up after that many pieces, as a person stopping an answer does."""
        at = urllib.parse.urlsplit(self.url)
        c = http.client.HTTPConnection(at.hostname, at.port, timeout=1800)
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "stream": True,
                "stream_options": {"include_usage": True}, **kw}
        t0 = time.time()
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"content-type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            return {"error": f"{r.status} {r.read(300).decode(errors='replace')}"}
        first = last = finish = None
        think, text, tools, usage, pieces = "", "", {}, {}, 0
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if "error" in d:
                return {"error": json.dumps(d["error"])[:300]}
            usage = d.get("usage") or usage
            for choice in d.get("choices", []):
                x = choice.get("delta", {})
                a, b, calls = x.get("reasoning_content") or "", x.get("content") or "", x.get("tool_calls") or []
                if a or b or calls:
                    last = time.time()
                    first = first or last
                    pieces += 1
                think, text, finish = think + a, text + b, choice.get("finish_reason") or finish
                for q in calls:
                    into = tools.setdefault(q["index"], {"name": "", "arguments": ""})
                    for k in into:
                        into[k] += q.get("function", {}).get(k) or ""
            if cut_after and pieces >= cut_after:
                r.close()
                c.close()
                return {"cut_after": pieces}
        n, whole = usage.get("completion_tokens", 0), time.time() - t0
        said = json.dumps([think, text, list(tools.values())])
        return {"prompt": usage.get("prompt_tokens", 0),
                "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                "tokens": n, "finish": finish, "first_s": round(first - t0, 3) if first else None,
                "whole_s": round(whole, 3), "whole_rate": round(n / whole, 2),
                "decode": round((n - 1) / (last - first), 2) if first and last > first else None,
                "began": first or t0, "ended": last or t0,
                "sha": hashlib.sha256(said.encode()).hexdigest()[:12],
                "think": think, "text": text, "tools": list(tools.values())}


class Report:
    def __init__(self):
        self.lines, self.faults = {}, []

    def add(self, name, r, wrong=None, **more):
        r = {**r, **more}
        self.lines[name] = r
        shown = {k: v for k, v in r.items() if k not in ("think", "text", "tools", "began", "ended") and v is not None}
        if r.get("error"):
            wrong = r["error"]
        if wrong:
            self.faults.append(f"{name}: {wrong}")
        print(f"{name:32s} {json.dumps(shown)}{'   <-- ' + wrong if wrong else ''}", flush=True)
        return r


def solo(seat, out, repeats):
    for name, prompt, n, kw in (("raft greedy 128", RAFT, 128, GREEDY), ("raft greedy 512", RAFT, 512, GREEDY),
                                ("code greedy 512", CODE, 512, GREEDY),
                                ("code seeded 512", CODE, 512, {**SEEDED, "seed": 7})):
        runs = []
        for _ in range(repeats):
            seat.wait_idle()
            before = seat.drafts()
            r = seat.ask(user(prompt), n, **kw)
            after = seat.drafts()
            if r.get("error"):
                out.add(name, r)
                return
            r["proposed"], r["accepted"] = after[0] - before[0], after[1] - before[1]
            runs.append(r)
        # A draft that accepts k tokens writes k + 1, so what was not accepted counts the drafts. The first run reads
        # the prompt cold and the rest warm; near a tie that alone can change a greedy word.
        each = [1000 * (r["whole_s"] - r["first_s"]) / max(1, r["tokens"] - r["accepted"]) for r in runs]
        out.add(name, runs[-1], decode=round(statistics.median(r["decode"] for r in runs), 2),
                decode_runs=[r["decode"] for r in runs], draft_ms=round(statistics.median(each), 1),
                answers=[r["sha"] for r in runs])


def drafting(seat, out):
    """The same words asked twice, drafted and plain: a stop sequence that never comes turns drafting off."""
    for name, prompt in (("raft", RAFT), ("code", CODE), ("story", STORY)):
        for way, stop in (("drafted", None), ("plain", ["<<never>>"])):
            seat.wait_idle()
            before = seat.drafts()
            r = seat.ask(user(prompt), 400, seed=7, **SEEDED, **({"stop": stop} if stop else {}))
            after = seat.drafts()
            out.add(f"{name}, {way}", r, proposed=after[0] - before[0], accepted=after[1] - before[1])


def page_of(entries, tag):
    return f"Page {tag}. " + " ".join(f"entry {i} is quiet;" for i in range(entries))


def warm(seat, out, stamp):
    seat.wait_idle()
    ask = user(page_of(190, stamp) + "\n\nReply with exactly the one word ORANGE.")
    for name in ("one word, cold", "one word, again"):
        r = seat.ask(ask, 600, **GREEDY)
        wrong = None if "ORANGE" in r.get("text", "") else "did not say ORANGE"
        if name.endswith("again") and r.get("cached", 0) < r.get("prompt", 1) - 1:
            wrong = wrong or "the page was not kept"
        out.add(name, r, wrong)
    for entries in (190, 560, 1600):
        page = user(page_of(entries, f"{stamp}-{entries}") + " Say ok.")
        seat.ask(page, 4, **GREEDY)
        for i in range(3):
            seat.ask(user(f"{entries + i} short other question {stamp + i}, one word."), 4, **GREEDY)
        r = seat.ask(page, 4, **GREEDY)
        out.add(f"page after 3 strangers, {entries}", r,
                None if r.get("cached", 0) >= r.get("prompt", 1) - 1 else "the page was not kept")


def called(r):
    try:
        call, = r["tools"]
        args = json.loads(call["arguments"])
        return call["name"] == "get_weather" and args["city"].lower().startswith("oslo") and args["unit"] == "celsius"
    except (KeyError, ValueError, AttributeError, TypeError):
        return False


def tools(seat, out):
    seat.wait_idle()
    for choice in ("auto", "required"):
        r = seat.ask(user(WEATHER), 800, tools=TOOL, tool_choice=choice, **GREEDY)
        out.add(f"tool alone, {choice}", r, None if called(r) else "the call is not right")
    seat.wait_idle()
    got, before, t0 = {}, seat.drafts(), time.time()

    def write(i):
        got[i] = seat.ask(user(f"Write a short paragraph about the number {i + 11}, naming the number."), 700,
                          seed=20 + i, **SEEDED)

    def call():
        got["tool"] = seat.ask(user(WEATHER), 800, tools=TOOL, tool_choice="required", seed=5, temperature=1)

    together([call] + [lambda i=i: write(i) for i in range(3)])
    wall, after = time.time() - t0, seat.drafts()
    out.add("tool beside 3 writers", got["tool"], None if called(got["tool"]) else "the call is not right")
    names = (("11", "eleven"), ("12", "twelve"), ("13", "thirteen"))
    for i in range(3):
        own = any(w in got[i].get("text", "").lower() for w in names[i])
        out.add(f"writer {i + 1}", got[i], None if own else "does not name its own number")
    total = sum(r.get("tokens", 0) for r in got.values())
    out.add("the four", {"wall_s": round(wall, 2), "tokens": total, "rate": round(total / wall, 2),
                         "proposed": after[0] - before[0], "accepted": after[1] - before[1]})


def together(jobs):
    threads = [threading.Thread(target=j) for j in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def company(seat, out, stamp, slack):
    seat.wait_idle()
    ask = user(page_of(1200, stamp) + "\n\nWrite a very long, detailed story about a lighthouse. Do not stop early.")
    for beside in (False, True):
        where = "in company" if beside else "alone"
        done = threading.Event()

        def peer():  # greedy, so the batch may not resume drafting
            while not done.is_set():
                seat.ask(user(f"Count slowly in words from {int(time.time()) % 50}."), 400, **GREEDY)

        beside_it = threading.Thread(target=peer)
        if beside:
            beside_it.start()
            time.sleep(1)
        a = seat.ask(ask, slack + 600, temperature=1, seed=7)
        done.set()
        if beside:
            beside_it.join()
        out.add(f"long answer {where}", a,
                None if a.get("tokens", 0) > slack else "too short to prove anything; run it again")
        turn = ask + [{"role": "assistant", "content": a.get("text"), "reasoning_content": a.get("think")},
                      {"role": "user", "content": "Thank you. One word: done?"}]
        r = seat.ask(turn, 40, **GREEDY)
        kept = r.get("cached", 0) >= a.get("prompt", 1) - 1
        out.add(f"  the next turn, {where}", r, None if kept else "the whole page was read again")
    # Every turn of a coding session offers tools and so never drafts: its page should lose nothing at all.
    short = user(page_of(400, stamp) + "\n\nDescribe a lighthouse in about 300 words.")
    got = {}
    together([lambda: got.update(a=seat.ask(short, 500, tools=TOOL, seed=7, temperature=1)),
              lambda: seat.ask(user("Count slowly in words from 7."), 500, **GREEDY)])
    a = got["a"]
    out.add("tools offered, in company", a)
    turn = short + [{"role": "assistant", "content": a.get("text"), "reasoning_content": a.get("think")},
                    {"role": "user", "content": "Thank you. One word: done?"}]
    r = seat.ask(turn, 40, tools=TOOL, **GREEDY)
    lost = a.get("prompt", 0) + a.get("tokens", 0) - r.get("cached", 0)
    out.add("  the next turn, tools offered", r, None if lost < 32 else f"{lost} tokens were read again", lost=lost)
    seat.ask(ask, 20, **GREEDY)  # read it once, so both sides of the stop are asked of a warm page
    out.add("page before the stop", seat.ask(ask, 20, **GREEDY))
    out.add("  a stopped call", seat.ask(ask, 800, cut_after=6, **GREEDY))
    time.sleep(2)
    r = seat.ask(ask, 20, **GREEDY)
    out.add("  the next turn, after a stop", r,
            None if r.get("cached", 0) >= r.get("prompt", 1) - 1 else "stopping threw the page away")
    same = r.get("sha") == out.lines["page before the stop"].get("sha")
    out.add("  same words after the stop", {"same": same}, None if same else "the kept page reads differently")


def crowd(seat, out, n, runs, room):
    """`n` callers at once, `runs` times. Each run has its own words and every body gets the same ones, so two bodies
    can be laid side by side. Up to 8 callers draft together, and a run in which they did not is a fault."""
    done = []
    for run in range(runs):
        seat.wait_idle()
        got, before, t0 = {}, seat.drafts(), time.time()

        def one(i):
            k = run * n + i
            word = f"{WORDS[k % len(WORDS)]}-{100 + k}"
            ask = user(f"The password is {word}. Reply with only the password.")
            got[i] = (word, seat.ask(ask, room, seed=k, **SEEDED))

        together([lambda i=i: one(i) for i in range(n)])
        wall, after = time.time() - t0, seat.drafts()
        every = {w for w, _ in got.values()}
        wrong = [f"{w} got {r.get('error') or r.get('text', '')[:60]!r}, {r.get('finish')} at {r.get('tokens')}"
                 for w, r in got.values() if w not in r.get("text", "")]
        crossed = sum(any(o in r.get("text", "") for o in every - {w}) for w, r in got.values())
        total = sum(r.get("tokens", 0) for _, r in got.values())
        proposed, accepted = after[0] - before[0], after[1] - before[1]
        # The rate from the last caller's first word to the first caller's last: all of them writing, nobody reading.
        rs = [r for _, r in got.values() if r.get("tokens")]
        full = min((r["ended"] for r in rs), default=0) - max((r["began"] for r in rs), default=0)
        writing = sum((r["tokens"] - 1) / (r["ended"] - r["began"]) for r in rs if r["ended"] > r["began"])
        fault = f"{len(wrong)} wrong, {crossed} crossed" if wrong or crossed else None
        if n <= 8 and not proposed:
            fault = f"nobody drafted{'; ' + fault if fault else ''}"
        out.add(f"{n} together, run {run + 1}", {
            "right": n - len(wrong), "crossed": crossed, "wrong": wrong, "wall_s": round(wall, 2), "tokens": total,
            "rate": round(total / wall, 2), "all_writing_s": round(full, 2), "writing_rate": round(writing, 2),
            "proposed": proposed, "accepted": accepted}, fault)
        done.append((total, wall, writing))
    out.add(f"{n} together, all", {"runs": runs, "rate": round(sum(d[0] for d in done) / sum(d[1] for d in done), 2),
                                   "slowest": round(min(d[0] / d[1] for d in done), 2),
                                   "writing_rate": round(statistics.median(d[2] for d in done), 2)})


COMPARED = ("draft_ms", "decode", "first_s", "cached", "lost", "rate", "slowest", "writing_rate",
            "proposed", "accepted", "right")


def compare(now, then):
    print("\nagainst", then.get("tag") or "the earlier run")
    for name, r in now["lines"].items():
        old = then["lines"].get(name)
        if not old:
            continue
        moved = [f"{k} {old[k]} -> {r[k]}" for k in COMPARED if old.get(k) is not None and r.get(k) != old.get(k)]
        before = old.get("answers") or [old.get("sha")]
        words = "" if "sha" not in r else "same words" if r["sha"] in before else "OTHER words"
        print(f"{name:32s} {words:12s} {' | '.join(moved)}")


# Where a run shows each summit: its line, its field, and whether more is better.
SHOWN = {"raft, one caller": ("raft greedy 512", "decode", True),
         "code, one caller": ("code greedy 512", "decode", True),
         "code at temperature 1, one caller": ("code seeded 512", "decode", True),
         "eight together": ("8 together, all", "rate", True), "thirty-two together": ("32 together, all", "rate", True),
         "the turn after a long answer in company": ("  the next turn, in company", "decode", True),
         "first token of a tool call beside writers": ("tool beside 3 writers", "first_s", False)}


def summits(now, house):
    """Holds a run against the best this kind of card has reached: kept, lost, or why the two cannot be compared."""
    with open(pathlib.Path(__file__).with_name("muse_summits.json")) as f:
        best = json.load(f)[house]
    print(f"\nsummits of {house}")
    for name, top in best.items():
        line, field, more = SHOWN.get(name, (None, None, True))
        got = now["lines"].get(line, {}).get(field)
        if top["kind"] == "bench":
            verdict = "bench only; hold it against --bench"
        elif got is None:
            verdict = "not in this run"
        else:
            kept = got >= 0.97 * top["value"] if more else got <= 1.03 * top["value"]
            verdict = f"{'KEPT' if kept else 'LOST'}, {got}"
        why = f" (not like for like: {top['compare']})" if "compare" in top else ""
        print(f"  {name:44s} {top['value']:>8} {top['kind']:5s} {top['from']:50s} {verdict}{why}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("url")
    p.add_argument("--model", default="muse-glimmer-1.5")
    p.add_argument("--slack", type=int, default=2048)
    p.add_argument("--beside", action="append", default=[], help="another server on the same GPU to wait for")
    p.add_argument("--parts", default="solo,drafting,warm,tools,company,8x5,32x2",
                   help="any of these; 8x5 is eight callers at once, five times")
    p.add_argument("--room", type=int, default=1500, help="the token limit of each caller in a crowd")
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--tag", default="")
    p.add_argument("--out")
    p.add_argument("--against")
    p.add_argument("--house", help="hold the run against this card's summits: strix, rtx3090, m5pro or m3ultra")
    a = p.parse_args()
    seat, out, stamp = Seat(a.url, a.model, a.beside), Report(), int(time.time())
    health = seat.get("/health")
    print("seat", a.url, a.tag, json.dumps({k: health.get(k) for k in (
        "backend", "kv_quant", "dflash2_enabled", "dflash_resume_sampled", "mixed_tree_enabled", "max_ctx",
        "slots_total", "slot_idle_ttl_s")}), flush=True)
    seat.wait_idle()
    seat.ask(user("Say hello."), 32, **GREEDY)
    parts = {"solo": lambda: solo(seat, out, a.repeats), "drafting": lambda: drafting(seat, out),
             "warm": lambda: warm(seat, out, stamp), "tools": lambda: tools(seat, out),
             "company": lambda: company(seat, out, stamp, a.slack)}
    for part in a.parts.split(","):
        if part in parts:
            parts[part]()
        else:
            callers, _, runs = part.partition("x")
            crowd(seat, out, int(callers), int(runs or 1), a.room)
    result = {"tag": a.tag, "url": a.url, "at": time.strftime("%F %T"), "health": health, "lines": out.lines,
              "faults": out.faults}
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)
    if a.against:
        with open(a.against) as f:
            compare(result, json.load(f))
    if a.house:
        summits(result, a.house)
    print("\nfaults:", *(out.faults or ["none"]), sep="\n  ")
    sys.exit(1 if out.faults else 0)


if __name__ == "__main__":
    main()
