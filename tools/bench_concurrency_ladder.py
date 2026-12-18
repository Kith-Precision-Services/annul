#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KPS Authors
"""Live HTTP concurrency ladder benchmark for annul_vellum_serve.

Measures aggregate throughput, per-slot throughput, TTFT (mean/p95), wall time,
optional process RSS/UMA memory, SoloSpec acceptance deltas, and output sanity
across concurrency levels (e.g. C = 1, 8, 16, 28) on /v1/chat/completions.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import hashlib
import http.client
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any


TOPICS = (
    "a brass astrolabe calibrated for high-altitude desert navigation",
    "coastal tidal locks regulating saltwater canals during winter storms",
    "an automated glassblowing kiln maintaining steady annealing curves",
    "high-pressure geothermal turbines operating over basalt aquifers",
    "acoustic resonance inside vaulted stone railway bridges",
    "optical interferometry measuring thermal expansion in mirror blanks",
    "wind-driven sand migration across dry lacustrine salt flats",
    "cryogenic helium recovery loops inside superconducting test bays",
    "ancient cedar joinery methods designed to resist seasonal humidity",
    "barometric wave propagation across mountain leeward valleys",
    "electroplating copper traces onto ceramic heat-spreader substrates",
    "autonomous gliders mapping deep thermoclines along continental shelves",
    "precision escapement gears machined from hardened beryllium bronze",
    "ultrasonic weld inspection on thin-walled titanium pressure vessels",
    "mineral deposition patterns around alkaline hot-spring terraces",
    "magnetic bearing damping under sudden radial shaft imbalance",
    "solar chimney convection towers built over arid gravel plains",
    "spectral drift compensation in narrowband grating spectrometers",
    "hydraulic ram pumps lifting river water to terraced orchards",
    "carbon-fiber filament winding tension control on tapered spars",
    "seismic base isolation pads beneath precision metrology tables",
    "evaporative brine ponds concentrating lithium salts in high plateaus",
    "analog mechanical tide predictors using harmonic pulley summation",
    "ceramic matrix composite heat shields tested in arc-jet tunnels",
    "subsurface radar profiling of layered glacial firn aquifers",
    "adaptive pitch control on vertical-axis offshore wind rotors",
    "vacuum-brazed microchannel cold plates for dense power electronics",
    "star-tracker baffle geometry suppressing stray planetary glare",
    "differential pressure sensors tracking dust load in baghouse filters",
    "phase-change thermal buffers smoothing pulsed laser diode loads",
    "laser Doppler velocimetry inside swirling combustion chambers",
    "braided stainless steel bellows absorbing thermal pipe growth",
)


def make_prompt(slot_idx: int, level: int, prompt_extra_rows: int = 0) -> str:
    topic = TOPICS[slot_idx % len(TOPICS)]
    prefix = ""
    if prompt_extra_rows > 0:
        lines = [f"row {r:05d}: sensor={((r * 37 + slot_idx) % 997):03d} state=nominal" for r in range(prompt_extra_rows)]
        prefix = "Telemetry context (summarize nothing from this block):\n" + "\n".join(lines) + "\n\n"
    return (
        f"{prefix}"
        f"[Lane {slot_idx:02d}/C{level:02d}] Write a clear, factual three-paragraph technical overview "
        f"explaining the operating principles, failure modes, and instrumentation of {topic}. "
        f"No title, no bullet lists, and no closing remarks."
    )


def http_get_json(base: str, route: str, timeout: float = 10.0) -> Any:
    req = urllib.request.Request(base + route, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def fetch_server_props(base: str) -> dict[str, Any]:
    health = http_get_json(base, "/health", timeout=10.0)
    try:
        props = http_get_json(base, "/props", timeout=10.0)
        if isinstance(props, dict):
            return props
    except Exception:
        pass
    return health if isinstance(health, dict) else {}


def check_output_sanity(text: str, completion_tokens: int, finish_reason: str | None) -> tuple[bool, str]:
    if finish_reason not in ("stop", "length"):
        return False, f"unexpected finish_reason={finish_reason!r}"
    if completion_tokens <= 0:
        return False, "zero completion_tokens"
    stripped = text.strip()
    if len(stripped) < 24:
        return False, f"too short ({len(stripped)} chars)"
    if "\ufffd" in text:
        return False, "replacement character U+FFFD in output"
    words = stripped.split()
    if len(words) >= 16 and len(set(words)) < max(4, len(words) // 10):
        return False, "degenerate repetitive tokens"
    return True, "ok"


def sample_memory(pid: int | None, unit: str | None) -> dict[str, Any] | None:
    resolved_pid = pid
    mem_current: int | None = None
    mem_peak: int | None = None
    if unit:
        try:
            proc = subprocess.run(
                ["systemctl", "--user", "show", unit, "-p", "MainPID", "-p", "MemoryCurrent", "-p", "MemoryPeak"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    if "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    if k == "MainPID" and v.isdigit() and int(v) > 0 and resolved_pid is None:
                        resolved_pid = int(v)
                    elif k == "MemoryCurrent" and v.isdigit():
                        mem_current = int(v)
                    elif k == "MemoryPeak" and v.isdigit():
                        mem_peak = int(v)
        except Exception:
            pass

    vm_rss_kib: int | None = None
    vm_hwm_kib: int | None = None
    if resolved_pid is not None and os.path.exists(f"/proc/{resolved_pid}/status"):
        try:
            with open(f"/proc/{resolved_pid}/status", "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        vm_rss_kib = int(line.split()[1])
                    elif line.startswith("VmHWM:"):
                        vm_hwm_kib = int(line.split()[1])
        except Exception:
            pass

    vram_used_bytes: int | None = None
    gtt_used_bytes: int | None = None
    for card_dir in sorted(glob.glob("/sys/class/drm/card*/device")):
        vram_p = os.path.join(card_dir, "mem_info_vram_used")
        gtt_p = os.path.join(card_dir, "mem_info_gtt_used")
        if os.path.exists(vram_p) and os.path.exists(gtt_p):
            try:
                with open(vram_p, "r", encoding="utf-8") as vf:
                    vram_used_bytes = int(vf.read().strip())
                with open(gtt_p, "r", encoding="utf-8") as gf:
                    gtt_used_bytes = int(gf.read().strip())
                break
            except Exception:
                pass

    if resolved_pid is None and vm_rss_kib is None and mem_current is None and vram_used_bytes is None:
        return None
    out: dict[str, Any] = {}
    if resolved_pid is not None:
        out["pid"] = resolved_pid
    if vm_rss_kib is not None:
        out["rss_mib"] = round(vm_rss_kib / 1024.0, 1)
    if vm_hwm_kib is not None:
        out["hwm_mib"] = round(vm_hwm_kib / 1024.0, 1)
    if mem_current is not None:
        out["cgroup_mem_mib"] = round(mem_current / (1024.0 * 1024.0), 1)
    if mem_peak is not None:
        out["cgroup_peak_mib"] = round(mem_peak / (1024.0 * 1024.0), 1)
    if vram_used_bytes is not None and gtt_used_bytes is not None:
        out["drm_vram_mib"] = round(vram_used_bytes / (1024.0 * 1024.0), 1)
        out["drm_gtt_mib"] = round(gtt_used_bytes / (1024.0 * 1024.0), 1)
        out["drm_uma_used_mib"] = round((vram_used_bytes + gtt_used_bytes) / (1024.0 * 1024.0), 1)
    return out


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def run_one_stream(
    base: str,
    model: str,
    slot_idx: int,
    level: int,
    max_tokens: int,
    timeout: float,
    barrier: threading.Barrier,
    prompt_extra_rows: int = 0,
    seed_base: int = 42,
) -> dict[str, Any]:
    prompt = make_prompt(slot_idx, level, prompt_extra_rows=prompt_extra_rows)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": seed_base + slot_idx,
        "reasoning_effort": "none",
        "max_tokens": max_tokens,
        "cache_prompt": False,
        "scope_key": str(uuid.uuid4()),
        "stream": True,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    barrier.wait(timeout=60.0)
    t_send = time.monotonic()
    t_first: float | None = None
    pieces: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    saw_done = False

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return {
                    "slot": slot_idx,
                    "ok": False,
                    "error": f"HTTP {resp.status}",
                    "t_send": t_send,
                    "t_done": time.monotonic(),
                }
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    saw_done = True
                    break
                chunk = json.loads(data_str)
                if "usage" in chunk and isinstance(chunk["usage"], dict):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason") is not None:
                    finish_reason = ch0["finish_reason"]
                delta = ch0.get("delta") or {}
                piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if piece:
                    if t_first is None:
                        t_first = time.monotonic()
                    pieces.append(piece)
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        http.client.HTTPException,
        OSError,
        TimeoutError,
        json.JSONDecodeError,
    ) as exc:
        return {
            "slot": slot_idx,
            "ok": False,
            "error": str(exc),
            "t_send": t_send,
            "t_done": time.monotonic(),
        }

    t_done = time.monotonic()
    text = "".join(pieces)
    comp_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    if not saw_done:
        return {
            "slot": slot_idx,
            "ok": False,
            "error": "stream ended without [DONE]",
            "t_send": t_send,
            "t_done": t_done,
        }
    sane, reason = check_output_sanity(text, comp_tokens, finish_reason)
    ttft_ms = ((t_first - t_send) * 1000.0) if t_first is not None else ((t_done - t_send) * 1000.0)
    decode_s = max(t_done - (t_first if t_first is not None else t_send), 1e-6)
    req_wall_s = max(t_done - t_send, 1e-6)
    # First generated token arrives at t_first; remaining (comp_tokens - 1) arrive over decode_s.
    decode_tps = ((comp_tokens - 1) / decode_s) if comp_tokens > 1 else (comp_tokens / req_wall_s)
    e2e_slot_tps = comp_tokens / req_wall_s
    return {
        "slot": slot_idx,
        "ok": sane,
        "error": None if sane else reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "ttft_ms": ttft_ms,
        "wall_s": req_wall_s,
        "decode_s": decode_s,
        "decode_tps": decode_tps,
        "e2e_slot_tps": e2e_slot_tps,
        "finish_reason": finish_reason,
        "digest": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "t_send": t_send,
        "t_first": t_first,
        "t_done": t_done,
    }


def run_level(
    base: str,
    model: str,
    level: int,
    max_tokens: int,
    timeout: float,
    pid: int | None,
    unit: str | None,
    mixed_prefill_rows: int = 0,
) -> dict[str, Any]:
    props_before = fetch_server_props(base)
    mem_before = sample_memory(pid, unit)

    barrier = threading.Barrier(level)
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=level) as pool:
        futures = [
            pool.submit(
                run_one_stream,
                base,
                model,
                i,
                level,
                max_tokens,
                timeout,
                barrier,
                mixed_prefill_rows if (mixed_prefill_rows > 0 and i == 0) else 0,
            )
            for i in range(level)
        ]
        for fut in futures:
            results.append(fut.result())

    props_after = fetch_server_props(base)
    mem_after = sample_memory(pid, unit)

    failures = [r for r in results if not r["ok"]]
    ok_results = [r for r in results if r["ok"]]

    t_start = min(r["t_send"] for r in results)
    t_end = max(r["t_done"] for r in results)
    wall_s = max(t_end - t_start, 1e-6)

    total_prompt_tokens = sum(r.get("prompt_tokens", 0) for r in ok_results)
    total_comp_tokens = sum(r.get("completion_tokens", 0) for r in ok_results)
    agg_e2e_tps = total_comp_tokens / wall_s
    per_slot_e2e_tps = agg_e2e_tps / level if level > 0 else 0.0

    slot_decode_tps = [r["decode_tps"] for r in ok_results]
    mean_slot_decode_tps = sum(slot_decode_tps) / len(slot_decode_tps) if slot_decode_tps else 0.0
    sum_slot_decode_tps = sum(slot_decode_tps)

    ttfts = [r["ttft_ms"] for r in ok_results]
    mean_ttft_ms = sum(ttfts) / len(ttfts) if ttfts else 0.0
    p95_ttft_ms = percentile(ttfts, 95.0)
    max_ttft_ms = max(ttfts) if ttfts else 0.0

    prop_delta = int(props_after.get("draft_proposed", 0)) - int(props_before.get("draft_proposed", 0))
    acc_delta = int(props_after.get("draft_accepted", 0)) - int(props_before.get("draft_accepted", 0))
    draft_accept_rate = (acc_delta / prop_delta) if prop_delta > 0 else None

    summary: dict[str, Any] = {
        "level": level,
        "label": f"C={level}" + (f"+mix({mixed_prefill_rows}r)" if mixed_prefill_rows > 0 else ""),
        "ok": len(failures) == 0,
        "passed": len(ok_results),
        "failed": len(failures),
        "prompt_tokens_total": total_prompt_tokens,
        "completion_tokens_total": total_comp_tokens,
        "wall_s": round(wall_s, 3),
        "agg_tps": round(agg_e2e_tps, 2),
        "per_slot_tps": round(per_slot_e2e_tps, 2),
        "sum_slot_decode_tps": round(sum_slot_decode_tps, 2),
        "mean_slot_decode_tps": round(mean_slot_decode_tps, 2),
        "ttft_mean_ms": round(mean_ttft_ms, 1),
        "ttft_p95_ms": round(p95_ttft_ms, 1),
        "ttft_max_ms": round(max_ttft_ms, 1),
        "draft_proposed_delta": prop_delta,
        "draft_accepted_delta": acc_delta,
        "draft_accept_rate": round(draft_accept_rate, 4) if draft_accept_rate is not None else None,
        "mem_before": mem_before,
        "mem_after": mem_after,
        "digests_sample": [r["digest"] for r in ok_results[:4]],
    }
    if failures:
        summary["failures"] = [{"slot": r["slot"], "error": r.get("error")} for r in failures]
    return summary


def wait_idle(base: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        h = http_get_json(base, "/health", timeout=5.0)
        if h.get("status") not in ("ok", "listening"):
            raise RuntimeError(f"server unhealthy: {h}")
        slots = http_get_json(base, "/slots", timeout=5.0)
        if isinstance(slots, list) and all(s.get("state") == "idle" for s in slots):
            return
        time.sleep(0.1)
    raise RuntimeError("timed out waiting for server slots to become idle")


def parse_levels(raw: str) -> list[int]:
    levels: list[int] = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        val = int(p)
        if val < 1:
            raise argparse.ArgumentTypeError(f"concurrency level must be >= 1, got {val}")
        levels.append(val)
    if not levels:
        raise argparse.ArgumentTypeError("at least one concurrency level is required")
    return levels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:28199", help="Server base URL")
    parser.add_argument("--model", default="vellum-v3", help="Served model alias")
    parser.add_argument("--levels", type=parse_levels, default=[1, 8, 16, 28],
                        help="Comma-separated concurrency levels (default: 1,8,16,28)")
    parser.add_argument("--max-tokens", type=int, default=192, help="Max tokens per request (default: 192)")
    parser.add_argument("--timeout", type=float, default=360.0, help="Per-request HTTP timeout in seconds")
    parser.add_argument("--pid", type=int, default=None, help="Optional server PID for /proc RSS/HWM sampling")
    parser.add_argument("--unit", default=None, help="Optional systemd --user unit for PID and memory sampling")
    parser.add_argument("--mixed-stress-rows", type=int, default=0,
                        help="If > 0, run an extra mixed prefill+decode stress arm at max level with N telemetry rows on slot 0")
    parser.add_argument("--skip-warmup", action="store_true", help="Skip 1-token warmup request")
    parser.add_argument("--json-out", default=None, help="Optional path to write full JSON report")
    args = parser.parse_args()

    base = args.base.rstrip("/")
    health0 = http_get_json(base, "/health", timeout=10.0)
    props0 = fetch_server_props(base)
    slots_total = int(props0.get("total_slots") or props0.get("slots_total") or 0)
    print(f"HEALTH: {json.dumps(health0)}", flush=True)
    print(f"PROPS: {json.dumps(props0)}", flush=True)
    if health0.get("status") not in ("ok", "listening"):
        print("ERROR: server status != ok/listening", file=sys.stderr)
        return 1

    if not args.skip_warmup:
        wait_idle(base)
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps({
                "model": args.model,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "temperature": 0,
                "seed": 1,
                "reasoning_effort": "none",
                "max_tokens": 8,
                "cache_prompt": False,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60.0) as resp:
            _ = json.load(resp)

    reports: list[dict[str, Any]] = []
    any_failed = False

    for lvl in args.levels:
        if slots_total and lvl > slots_total:
            print(f"NOTE: level C={lvl} exceeds slots_total={slots_total} (will exercise request queuing)", flush=True)
        wait_idle(base)
        rep = run_level(base, args.model, lvl, args.max_tokens, args.timeout, args.pid, args.unit)
        reports.append(rep)
        print(json.dumps(rep), flush=True)
        if not rep["ok"]:
            any_failed = True

    if args.mixed_stress_rows > 0:
        max_lvl = max(args.levels)
        wait_idle(base)
        rep = run_level(
            base,
            args.model,
            max_lvl,
            args.max_tokens,
            args.timeout,
            args.pid,
            args.unit,
            mixed_prefill_rows=args.mixed_stress_rows,
        )
        reports.append(rep)
        print(json.dumps(rep), flush=True)
        if not rep["ok"]:
            any_failed = True

    if args.json_out:
        out_payload = {"health_initial": health0, "props_initial": props0, "levels": reports}
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out_payload, f, indent=2)

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
