# SPDX-License-Identifier: Apache-2.0
"""Opt-in physical Vellum check. Run only on a reserved idle test seat."""

import argparse
import hashlib
import json
import time
import urllib.request
import uuid


def verify(base, model, rows, distance):
    def slots():
        with urllib.request.urlopen(base + "/slots", timeout=5) as reply:
            return json.load(reply)

    prompt = "Rows:\n" + "".join(f"{i}: blue\n" for i in range(rows))
    prompt += "Write every integer from 1 to 3000 in order, one per line. Do not abbreviate or use a program."
    body = dict(model=model, messages=[dict(role="user", content=prompt)],
                temperature=0, dry_multiplier=0, cache_prompt=True, scope_key=str(uuid.uuid4()))

    def send(stream):
        data = dict(body, stream=stream, max_tokens=4096 if stream else 96)
        request = urllib.request.Request(base + "/v1/chat/completions",
                                         json.dumps(data).encode(), {"Content-Type": "application/json"})
        return urllib.request.urlopen(request, timeout=300)

    def text(message):
        return (message.get("reasoning_content") or "") + (message.get("content") or "")

    initial = slots()
    if not initial or any(s["state"] != "idle" for s in initial):
        raise RuntimeError("requires an idle seat")
    pieces = []
    start = None
    with send(True) as reply:
        for line in reply:
            if not line.startswith(b"data: {"):
                continue
            choices = json.loads(line[6:]).get("choices")
            if not choices:
                continue
            piece = text(choices[0].get("delta", {}))
            if not piece:
                continue
            pieces.append(piece)
            if start is not None and len(pieces) % 128:
                continue
            active = [s for s in slots() if s["state"] != "idle"]
            if start is None and (not active or (len(active) == 1 and active[0]["state"] == "prefill")):
                continue
            if len(active) != 1 or active[0]["state"] != "decode":
                raise RuntimeError("lost exclusive decode owner")
            owner = active[0]
            if start is None:
                start = owner
            if owner["request_id"] != start["request_id"]:
                raise RuntimeError("decode request changed")
            delta = owner["n_past"] - start["n_past"]
            if delta >= distance:
                break
        else:
            raise RuntimeError("generation ended before the requested rollback distance")

    stopped = time.monotonic()
    while any(s["state"] != "idle" for s in slots()):
        if time.monotonic() - stopped > 10:
            raise RuntimeError("disconnect did not release the slot")
        time.sleep(0.05)
    idle = time.monotonic() - stopped
    with send(False) as reply:
        result = json.load(reply)
    usage = result["usage"]
    answer = text(result["choices"][0]["message"])
    if usage["prompt_tokens_details"]["cached_tokens"] != usage["prompt_tokens"] - 1:
        raise RuntimeError(f"seal not reused: {usage}")
    if not answer.strip() or not "".join(pieces).startswith(answer) or usage["completion_tokens"] != 96:
        raise RuntimeError("warm greedy continuation differed or ended early")
    print(json.dumps(dict(delta=delta, idle_seconds=idle, usage=usage,
                          prefix_sha256=hashlib.sha256(answer.encode()).hexdigest())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rows", type=int, default=6200)
    parser.add_argument("--distance", type=int, default=1100,
                        help="set above the served SWA ring minus window")
    args = parser.parse_args()
    if args.rows < 1 or not 96 < args.distance < 4096:
        parser.error("invalid rows or distance")
    verify(args.base.rstrip("/"), args.model, args.rows, args.distance)
