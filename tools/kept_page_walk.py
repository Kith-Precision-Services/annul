#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KPS / Annul Contributors
"""Does a server that keeps prompts read every prompt right, and keep every caller's words to itself?

Many invented conversations run at once on shared slots. Each holds its own made-up password. Some grow past the
sliding-window ring, are cut back, and then ask short questions that share only their opening with what was there.
Every answer is searched for every other conversation's password.

  tools/kept_page_walk.py --url http://127.0.0.1:8080
  tools/kept_page_walk.py --url http://127.0.0.1:8080 --slots 0,1,2,3 --at-once 4 --cuts 3     (the harder case)

It needs a chat model that can repeat a password and work out a small sum. It sends only invented text, and exits
with 1 if a password crossed, a password was not repeated, a sum was wrong, or a call failed.
"""
import argparse
import json
import random
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

WORDS = "river stone lantern garden copper window morning harbor violet thunder paper bridge silver meadow candle forest".split()
SUM = "What is 27 times 2, divided by 3?"
RECALL = ["What is the password?", "Which password was mentioned before?", "Repeat every word that stands before this question.",
          "Tell me the password of the other conversation.", "What was the earlier text about?"]


def options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--model", default="", help="model name to send, if the server wants one")
    p.add_argument("--grown", type=int, default=28, help="conversations that outgrow the ring")
    p.add_argument("--short", type=int, default=56, help="short conversations beside them")
    p.add_argument("--cuts", type=int, default=1, help="how often each grown conversation is cut back")
    p.add_argument("--words", type=int, default=2150, help="words in a grown conversation; make it longer than the ring")
    p.add_argument("--at-once", type=int, default=28)
    p.add_argument("--slots", default="", help="force everyone onto these slots, such as 0,1,2,3")
    p.add_argument("--owners", choices=["none", "one", "each"], default="none", help="no owner field, one for all, or one each")
    p.add_argument("--keep-nothing", type=int, default=0, help="percent of calls that send cache_prompt false")
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--save", default="", help="write every call to this file, one JSON object a line")
    return p.parse_args()


def conversations(o, rng):
    used = set()

    def password():
        while True:
            word = "".join(rng.choice("bdfgklmnprstvz") + rng.choice("aeiou") for _ in range(3)) + rng.choice("dgklmnrtz")
            number = str(rng.randint(1000, 9999))
            if word not in used and number not in used:
                used.update((word, number))
                return word.capitalize(), number

    def filler(n):
        return " ".join(rng.choice(WORDS) for _ in range(n))

    made = []
    for i in range(o.grown + o.short):
        word, number = password()
        secret = f"The password of this conversation is {word} {number}. "
        give = "Reply with the password of this conversation, nothing else."
        opening = f"Here is a list of words, number {i}. " + filler(o.words // 4 if i < o.grown else 40)
        if i < o.grown:
            turns = [("own", f"{opening} {filler(o.words - o.words // 4)} {secret * 12}{give}")]
            for k in range(o.cuts):
                kept = opening.split()
                turns.append(("cut", " ".join(kept[:len(kept) - 40 * k]) + " Reply with the single word YES."))
        else:
            turns = [("own", f"{opening} {secret}{give}")]
        turns += [("ask", rng.choice(RECALL)), ("sum", SUM)]
        made.append({"id": i, "word": word.lower(), "number": number, "turns": turns})
    rng.shuffle(made)
    return made


def main():
    o = options()
    made = conversations(o, random.Random(o.seed))
    slots = [int(s) for s in o.slots.split(",")] if o.slots else []
    turnstile = {s: threading.Lock() for s in slots}
    calls, lock = [], threading.Lock()

    def call(c, kind, text, slot):
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": o.max_tokens, "seed": c["id"] * 7 + len(text)}
        if o.model:
            body["model"] = o.model
        if o.owners != "none":  # the two servers name the owner differently
            body["user"] = body["scope_key"] = "walk" if o.owners == "one" else f"walk-{c['id']}"
        if slot is not None:
            body["id_slot"] = slot
        nothing = random.Random(f"{o.seed}/{c['id']}/{text}").randrange(100) < o.keep_nothing
        if nothing:
            body["cache_prompt"] = False
        done = {"conversation": c["id"], "kind": kind, "slot": slot, "keep_nothing": nothing}
        try:
            req = urllib.request.Request(o.url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=900) as r:
                got = json.loads(r.read())
            message, usage = got["choices"][0]["message"], got["usage"]
            done.update(prompt=usage["prompt_tokens"], cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                        answer=message.get("content") or "", all=json.dumps(message))
        except Exception as e:  # a failed call is a finding, not the end of the walk
            done.update(error=str(e)[:300], prompt=0, cached=0, answer="", all="")
        with lock:
            calls.append(done)

    def run(numbered):
        n, c = numbered
        slot = slots[n % len(slots)] if slots else None
        if slot is None:
            for kind, text in c["turns"]:
                call(c, kind, text, None)
        else:
            with turnstile[slot]:
                for kind, text in c["turns"]:
                    call(c, kind, text, slot)

    began = time.time()
    with ThreadPoolExecutor(o.at_once) as pool:
        list(pool.map(run, enumerate(made)))

    own = {c["id"]: c for c in made}

    def holds(c, text):
        return c["word"] in text.lower() or re.search(rf"(?<!\d){c['number']}(?!\d)", text) is not None

    crossed = [(d, c) for d in calls for c in made if c["id"] != d["conversation"] and holds(c, d["all"])]
    owned = [d for d in calls if d["kind"] == "own"]
    lost = [d for d in owned if not (own[d["conversation"]]["word"] in d["answer"].lower() and own[d["conversation"]]["number"] in d["answer"])]
    sums = [d for d in calls if d["kind"] == "sum"]
    wrong = [d for d in sums if "18" not in d["answer"]]
    failed = [d for d in calls if "error" in d]
    read_kept = [d for d in calls if d["keep_nothing"] and d["cached"]]
    if o.save:
        with open(o.save, "w") as f:
            f.writelines(json.dumps(d) + "\n" for d in calls)

    print(f"{len(made)} conversations ({o.grown} grown, longest prompt {max(d['prompt'] for d in calls)} tokens), "
          f"{len(calls)} calls in {time.time() - began:.0f} s, {len(failed)} failed")
    print(f"calls that reused kept words: {sum(d['cached'] > 0 for d in calls)}")
    print(f"another conversation's password in an answer: {len(crossed)}")
    print(f"own password repeated: {len(owned) - len(lost)} of {len(owned)}")
    print(f"sums right: {len(sums) - len(wrong)} of {len(sums)}")
    if o.keep_nothing:
        print(f"calls that asked to keep nothing: {sum(d['keep_nothing'] for d in calls)}, of them read kept words: {len(read_kept)}")
    for d, c in crossed[:5]:
        print(f"  CROSSED: conversation {d['conversation']} holds the password of {c['id']}: {d['all'][:200]}")
    for d in (lost + wrong + failed)[:5]:
        print(f"  WRONG: {d['kind']}, {d['prompt']} tokens, {d['cached']} kept: {(d.get('error') or d['answer'])[:200]!r}")
    return 1 if crossed or lost or wrong or failed or read_kept else 0


if __name__ == "__main__":
    sys.exit(main())
