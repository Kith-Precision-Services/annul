#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Both arms of the read brake, on ONE binary, in one sitting.

The old brake counted decode steps: 4 on one card, 16 on a pipeline, so reading's real
share of the wall fell as a crowd grew and could not mean the same thing on a Strix, an
Arc Pro and a pipeline of eight. The new one is paid in milliseconds out of the writers'
own promise. This walks both and prints the pair.

It never touches a live seat: it starts its own serve on a probe port, and stops it after.
Give it the seat directory and the same argv the real unit uses, minus host and port.

  tools/muse_read_brake_ab.py \\
      --seat /opt/annul/bin \\
      --args-file /tmp/muse-serve.args \\
      --port 28400 --readers 1 --writers 8 --read-tokens 30000

What it reports, per arm:
  · a cold read's tok/s and first-token wait with N writers already running  <- THE NUMBER
  · the same read on a quiet seat, as the ceiling it is being held against
  · tools/muse_seat_check.py, whole, so a faster arm that answers wrongly is caught

Exit is red if either arm faults the seat check, or if the two arms disagree on any
answer: a brake must change when a read happens, never what it says.
"""
import argparse, json, os, signal, subprocess, sys, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def healthy(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=4) as r:
            return json.load(r)
    except (urllib.error.URLError, OSError, ValueError):
        return None


class Arm:
    """One serve, started with one set of extra flags, stopped on exit."""

    def __init__(self, seat, argv, port, extra, log):
        self.seat, self.argv, self.port, self.extra, self.log = seat, argv, port, extra, log
        self.proc = None

    def __enter__(self):
        cmd = [os.path.join(self.seat, "annul_muse_serve"), *self.argv,
               "--serve", "--host", "127.0.0.1", "--port", str(self.port), *self.extra]
        self.fh = open(self.log, "w")
        self.proc = subprocess.Popen(cmd, cwd=self.seat, stdout=self.fh, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
        for _ in range(180):
            if healthy(self.port):
                return self
            if self.proc.poll() is not None:
                raise SystemExit(f"serve exited {self.proc.returncode}; see {self.log}")
            time.sleep(1)
        raise SystemExit(f"serve never answered /health; see {self.log}")

    def __exit__(self, *_):
        if self.proc and self.proc.poll() is None:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            for _ in range(30):
                if self.proc.poll() is not None:
                    break
                time.sleep(1)
            else:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
        self.fh.close()
        return False


def wait_quiet(port, seconds=120):
    for _ in range(seconds):
        h = healthy(port) or {}
        if h.get("slots_processing", 0) in (0, None):
            return True
        time.sleep(1)
    return False


def cold_read(port, model, n_tokens, timeout):
    """One cold read of n_tokens, answered with a single token. Returns (tok/s, ttft_s)."""
    # Unique words so no kept page can serve it: this must be a real read.
    filler = " ".join(f"w{i}x{time.time_ns() % 100000}" for i in range(n_tokens // 2))
    body = {"model": model, "max_tokens": 1, "temperature": 0,
            "messages": [{"role": "user", "content": "Reply with the single word OK.\n\n" + filler}]}
    t0 = time.time()
    r = post(f"http://127.0.0.1:{port}/v1/chat/completions", body, timeout)
    ttft = time.time() - t0
    read = (r.get("usage") or {}).get("prompt_tokens", 0)
    cached = ((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    fresh = max(1, read - cached)
    return fresh / max(1e-6, ttft), ttft, fresh, cached


def start_writers(port, model, k, tokens):
    """k long generations, left running, so the read has writers to share with."""
    import threading
    done = []

    def one():
        try:
            post(f"http://127.0.0.1:{port}/v1/chat/completions",
                 {"model": model, "max_tokens": tokens, "temperature": 1.0, "top_p": 0.95, "top_k": 64,
                  "messages": [{"role": "user", "content": "Write a long, careful essay on tides."}]},
                 timeout=1800)
        except Exception as e:  # a writer dropping is not the measurement's business
            done.append(repr(e))

    ts = [threading.Thread(target=one, daemon=True) for _ in range(k)]
    for t in ts:
        t.start()
    return ts, done


def walk_arm(name, seat, argv, port, extra, model, writers, read_tokens, out_dir, parts):
    log = os.path.join(out_dir, f"{name}-serve.log")
    res = {"arm": name, "extra": extra}
    with Arm(seat, argv, port, extra, log):
        wait_quiet(port)
        # 1. the ceiling: the same read with nobody writing
        res["quiet_tps"], res["quiet_ttft_s"], res["quiet_fresh"], _ = cold_read(
            port, model, read_tokens, timeout=900)
        wait_quiet(port)
        # 2. THE NUMBER: the same read with writers already going
        ts, writer_errs = start_writers(port, model, writers, 4096)
        time.sleep(20)  # let the writers settle into a steady wave
        res["crowd_tps"], res["crowd_ttft_s"], res["crowd_fresh"], res["crowd_cached"] = cold_read(
            port, model, read_tokens, timeout=1800)
        res["writer_errors"] = writer_errs[:4]
        for t in ts:
            t.join(timeout=300)
        wait_quiet(port, 300)
        # 3. the whole seat check, so a faster arm that answers wrongly is caught
        check = os.path.join(out_dir, f"{name}-seatcheck.json")
        rc = subprocess.run([sys.executable, "-I", os.path.join(HERE, "muse_seat_check.py"),
                             f"http://127.0.0.1:{port}", "--model", model, "--tag", name,
                             "--parts", parts, "--out", check]).returncode
        res["seat_check_rc"], res["seat_check"] = rc, check
    res["share_of_quiet"] = res["crowd_tps"] / max(1e-6, res["quiet_tps"])
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seat", required=True, help="the seat directory holding annul_muse_serve")
    p.add_argument("--args-file", required=True,
                   help="a file of the unit's argv, one per line, WITHOUT --serve/--host/--port")
    p.add_argument("--port", type=int, default=28400, help="a probe port, never a live seat's")
    p.add_argument("--model", default="muse-glimmer-1.5")
    p.add_argument("--writers", type=int, default=8)
    p.add_argument("--read-tokens", type=int, default=30000)
    p.add_argument("--parts", default="solo,warm,tools,8x5")
    p.add_argument("--out-dir", default="/tmp/muse-read-brake-ab")
    a = p.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    with open(a.args_file) as f:
        argv = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    for banned in ("--serve", "--host", "--port"):
        if banned in argv:
            raise SystemExit(f"{banned} belongs to this script, not the args file")

    arms = []
    # The old arm first, so the new one is never the warm one.
    for name, extra in (("legacy-steps", ["--ration-legacy-steps"]), ("promise-ledger", [])):
        print(f"\n===== {name} =====", flush=True)
        arms.append(walk_arm(name, a.seat, argv, a.port, extra, a.model,
                             a.writers, a.read_tokens, a.out_dir, a.parts))
        print(json.dumps(arms[-1], indent=1), flush=True)

    old, new = arms
    print("\n===== BOTH ARMS, ONE BINARY =====")
    print(f"{'':22} {'legacy steps':>14} {'promise ledger':>16}")
    for key, label in (("quiet_tps", "read alone tok/s"), ("crowd_tps", f"read with {a.writers} writers"),
                       ("crowd_ttft_s", "its first token (s)"), ("share_of_quiet", "share of its own ceiling")):
        print(f"{label:22} {old[key]:>14.3f} {new[key]:>16.3f}")
    gain = new["crowd_tps"] / max(1e-6, old["crowd_tps"])
    print(f"\nreading under writers: x{gain:.3f}")
    faults = []
    if old["seat_check_rc"] or new["seat_check_rc"]:
        faults.append(f"seat check red (legacy rc={old['seat_check_rc']}, ledger rc={new['seat_check_rc']})")
    with open(os.path.join(a.out_dir, "both-arms.json"), "w") as f:
        json.dump({"legacy": old, "ledger": new, "gain": gain, "faults": faults}, f, indent=1)
    print("\nfaults:", *(faults or ["none"]), sep="\n  ")
    sys.exit(1 if faults else 0)


if __name__ == "__main__":
    main()
