# SPDX-License-Identifier: Apache-2.0
"""Opt-in Inkwell 32K edit witness. Use an idle isolated seat, not a production endpoint."""
import argparse
import concurrent.futures
import hashlib
import json
import threading
import time
import urllib.request
import uuid

_output_lock = threading.Lock()

SOURCE = '''def normalize_rows(rows):
    result = []
    for row in rows:
        name = row.get("name", "").strip()
        if not name:
            continue
        email = row.get("email", "").strip().lower()
        if "@" not in email:
            continue
        age = int(row.get("age", 0))
        if age < 18:
            continue
        result.append({
            "name": name,
            "email": email,
            "age": age,
            "active": bool(row.get("active", True)),
        })
    return sorted(result, key=lambda row: row["email"])'''


def fixture(n):
    return "Context: redacted test fixture. Do not include this fixture in the response.\n" + "".join(
        f"row {i} | account=acct_{i*17} | age={i%84} | active={i%3!=0}\n" for i in range(n)
    )


def conversation(base, model, reuse, lane, count_lanes, barrier=None):
    def post(route, **fields):
        request = urllib.request.Request(base + route, json.dumps(fields).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=360) as reply:
            return json.load(reply)

    with urllib.request.urlopen(base + "/slots", timeout=5) as reply:
        slots = json.load(reply)
    if len(slots) < count_lanes or any(s["state"] != "idle" for s in slots):
        raise RuntimeError("requires an idle test seat")

    source = SOURCE if not lane else SOURCE.replace("normalize_rows", f"normalize_rows_{lane}")
    prefix = "" if not lane else f"Workspace {lane}.\n"
    edit = ("Change only the age cutoff in this Python function from 18 to 21. "
            "Return the complete function, no commentary, no Markdown, keep all other bytes unchanged.\n\n"
            + source)
    n = 1250
    for _ in range(4):
        count = len(post("/tokenize", content=fixture(n) + edit)["tokens"])
        if abs(count - 32900) < 40:
            break
        n = round(n * 32900 / count)

    turns = [
        (prefix + fixture(n) + "\n" + edit, "age < 18", "age < 21"),
        ("In your previous function change only the cutoff from 21 to 25. "
         "Return the complete function. No Markdown, no commentary.", "age < 21", "age < 25"),
        ("Now change only the fallback for active from True to False. "
         "Return that entire updated function. No Markdown, no commentary.",
         '"active", True', '"active", False'),
    ]
    messages = []
    scope = str(uuid.uuid4())
    expected = source
    previous = 0
    for i, (prompt, old, new) in enumerate(turns):
        messages.append(dict(role="user", content=prompt))
        expected = expected.replace(old, new)
        if barrier is not None:
            barrier.wait(timeout=60)
        start = time.monotonic()
        response = post("/v1/chat/completions", model=model, messages=messages, max_tokens=384,
                        temperature=0, seed=42, cache_prompt=True, scope_key=scope, reasoning_effort="none")
        elapsed = time.monotonic() - start
        choice = response["choices"][0]
        text = choice["message"]["content"] or ""
        tokens = response["usage"]["prompt_tokens"]
        t = response["timings"]
        record = dict(conversation=lane, turn=i, prompt_tokens=tokens, wall_s=elapsed, timings=t,
                      raw_sha256=hashlib.sha256(text.encode()).hexdigest(), finish=choice["finish_reason"])
        with _output_lock:
            print(json.dumps(record), flush=True)
        if choice["finish_reason"] != "stop" or text.strip() != expected:
            raise RuntimeError("incorrect or unfinished edit")
        if not i and (tokens < 32000 or tokens > 34000 or t["cache_n"]):
            raise RuntimeError("not a cold 32K start")
        if i and (tokens <= previous or t["cache_n"] < previous - 1):
            raise RuntimeError("follow-up lost prompt prefix")
        # Older controls may not propose while requests overlap.
        if reuse and (barrier is None or t["reuse_proposed"]) and not 0 < t["reuse_accepted"] <= t["reuse_proposed"]:
            raise RuntimeError("prompt verification did not advance")
        if not reuse and t.get("reuse_proposed", 0):
            raise RuntimeError("unexpected reuse on control")
        previous = tokens
        messages.append(dict(role="assistant", content=text))
        yield


def verify(base, model, reuse, interleave=1, parallel=1):
    if parallel > 1:
        barrier = threading.Barrier(parallel)
        owners = [conversation(base, model, reuse, i, parallel, barrier) for i in range(parallel)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
            for _ in range(3):
                list(pool.map(next, owners))
        return
    owners = [conversation(base, model, reuse, i, interleave) for i in range(interleave)]
    for _ in zip(*owners, strict=True):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reuse", action="store_true", help="require active --ink-prompt-reuse")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--interleave", type=int, choices=(1, 2, 4), default=1,
                        help="rotate independent conversations between turns (not simultaneous)")
    mode.add_argument("--parallel", type=int, choices=(2, 3, 4), default=1,
                      help="start independent conversations simultaneously on every turn")
    args = parser.parse_args()
    verify(args.base.rstrip("/"), args.model, args.reuse, args.interleave, args.parallel)
