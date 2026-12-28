#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KPS Authors
"""Finds reads of workgroup-shared scratch that a later write can overtake.

The workers of a group do not run in step. When one reads a shared cell and a later line writes that cell, a faster
worker may write before a slower one has read, unless the group waits in between:

    const float row_max = s_val[0];   // everybody reads
    s_val[tid] = ...;                 // worker 0 writes the same cell: no wait between the two

The result is right almost always, and wrong on a busy card. No test of values finds it reliably, so this reads the code:
each kernel in the order it runs, every loop twice, inner functions and helpers where they are called.

  tools/check_shared_scratch.py                    all kernels of this repository, against the list of places already read
  tools/check_shared_scratch.py --all FILE...      everything it notices in these files
  tools/check_shared_scratch.py --self-test

It fails on a place that is not in tools/shared_scratch_read.txt. Read such a place. If the group does not wait, add the
wait, or give each step its own cells. If it cannot go wrong, say why in the list: one worker alone, one wave alone, or
two branches of which only one runs.

Its limit: scratch it cannot follow is counted at the end, not judged. That is a cell reached through a pointer kept in a
variable, or handed to a function whose body is not in the files given. For those only a run on a card tells: the same
input twice, compared bit for bit.
"""
import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
READ = ROOT / "tools" / "shared_scratch_read.txt"
KERNELS = {
    "hip": ["keel/src/*.hip", "keel/src/*.cu", "keel/include/kps/keel/*.hpp"],
    "glsl": ["keel/src/vulkan/*.comp"],
}
TYPE = r"(?:const\s+)?(?:[\w:]+(?:<[^;{}]*?>)?)"
DECLARES = {
    "hip": re.compile(r"__shared__\s+(?:alignas\([^)]*\)\s*)?" + TYPE + r"\s+([^;=()]*);"),
    "glsl": re.compile(r"^\s*shared\s+" + TYPE + r"\s+([^;=()]*);", re.M),
}
DECLARES["hip-struct"] = re.compile(r"__shared__\s+(?:alignas\([^)]*\)\s*)?(?:struct|union)\b[^{};]*\{")
DECLARES["hip-front"] = re.compile(r"alignas\([^)]*\)\s*__shared__\s+" + TYPE + r"\s+([^;=()]*);")
WAITS = re.compile(r"__syncthreads|(?<!sched_)(?<!subgroup)(?<!subgroupMemory)\w*[bB]arrier\s*\(")
NOT_A_WAIT = re.compile(r"sched_barrier|subgroup\w*Barrier|memoryBarrier")
NOT_A_FUNCTION = {
    "if", "for", "while", "switch", "return", "sizeof", "alignas", "defined", "layout", "__launch_bounds__", "__attribute__",
    "ANNUL_LAUNCH_BOUNDS", "decltype", "static_assert", "asm", "volatile",
}
# An index that names the worker, its lane or its wave: each has that cell to itself, when it is read and written by it.
OWN = re.compile(r"\b(tid|lane|wave|warp|sg_id|sg|gl_\w*Invocation\w*|gl_Subgroup\w*)\b")
# A name worked out from the worker's own number. Not from a part of the wave's: two waves may then share the cell.
FROM_OWN = re.compile(r"\b(?:const\s+)?(?:u?int(?:32_t)?|auto)\s+(\w+)\s*=\s*([^;]*);")
SHARED_BY_WAVES = re.compile(r"\b(?:wave|warp|sg)\s*(?:>>|/|&|%)|\btid\s*(?:>>\s*(?:[6-9]|1\d)|/\s*(?:64|128|256))")
WORKER = r"(?:tid|threadIdx\.x|gl_LocalInvocationIndex)"
ALONE = re.compile(r"\bif\s*\(\s*" + WORKER + r"\s*==\s*0u?\b")
ONE_WAVE = re.compile(r"\bif\s*\((?:[^|]*&&\s*)?\s*(?:(?:wave|warp|wid)\s*==\s*0|" + WORKER + r"\s*<\s*(?:4|8|16|32)u?\b)")
FEW_READ = re.compile(r"\(\s*(?:" + WORKER + r"|lane)\s*<\s*(?:4|8|16|32)u?\s*\)\s*\?|\bif\s*\(\s*" + WORKER + r"\s*<\s*(?:4|8|16|32)u?\s*\)")
EVERYBODY, WAVE, WORKER_0 = 2, 1, 0
DEPTH = 6


def who(s, now):
    """How many run a statement: worker 0 alone, one wave alone (its workers do run in step), or everybody."""
    return min(now, WORKER_0 if ALONE.search(s) else WAVE if ONE_WAVE.search(s) else EVERYBODY)


def without_comments(text):
    text = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group(0)), text, flags=re.S)
    return re.sub(r"//[^\n]*|^[ \t]*#[ \t]*pragma[^\n]*", "", text, flags=re.M)  # a pragma would hide the loop behind it


def holds_for(said, cuda):
    """Whether a preprocessor condition holds for a card: True, False, or None where it depends on something else."""
    def one(term):
        name = re.search(r"__(CUDA|NV)\w*|__(HIP|gfx|AMD)\w*", term)
        if not name:
            return None
        value = (name.group(1) is not None) == cuda
        return not value if re.match(r"\s*!", term) else value

    either = []
    for part in said.split("||"):
        both = [one(t) for t in part.split("&&")]
        either.append(False if False in both else None if None in both else True)
    return True if True in either else None if None in either else False


def for_card(text, cuda):
    """The text as one card's compiler sees it. A condition that names neither card keeps both its branches."""
    out, stack = [], []
    for line in text.split("\n"):
        d = re.match(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", line)
        if not d:
            out.append(line if all(on for on, _ in stack) else "")
            continue
        word, said = d.groups()
        if word in ("if", "ifdef", "ifndef"):
            holds = holds_for(said, cuda)
            if holds is not None and word == "ifndef":
                holds = not holds
            stack.append((holds is not False, holds))
        elif word in ("elif", "else") and stack:
            before = stack[-1][1]
            holds = holds_for(said, cuda) if word == "elif" else True
            stack[-1] = (before is not True and holds is not False, True if True in (before, holds) else None)
        elif word == "endif" and stack:
            stack.pop()
        out.append("")
    return "\n".join(out)


def closing(text, at, opening, close):
    depth = 0
    for i in range(at, len(text)):
        depth += text[i] == opening
        depth -= text[i] == close
        if depth == 0:
            return i
    return len(text)


def split_arguments(text):
    parts, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth += c in "([{"
        depth -= c in ")]}"
        if c == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    return [p.strip() for p in parts + [text[start:]] if p.strip()]


def statements(text, line):
    """(line, statement) pairs; a statement ends at ';', '{' or '}'."""
    out, now, begun, depth = [], "", None, 0
    for c in text:
        if begun is None and not c.isspace():
            begun = line
        depth += c == "("
        depth -= c == ")"
        if c == "\n":
            line += 1
            now += " "
            continue
        now += c
        if (c == ";" and depth <= 0) or c in "{}":
            if now.strip():
                out.append((begun, now.strip()))
            now, begun = "", None
    return out


def blocks(items, i=0):
    out = []
    while i < len(items):
        line, s = items[i]
        if s.endswith("}"):
            return out, i + 1
        if s.endswith("{"):
            inside, i = blocks(items, i + 1)
            out.append((line, s, inside))
        else:
            out.append((line, s, None))
            i += 1
    return out, i


class Function:
    def __init__(self, name, parameters, body, line):
        self.name, self.line = name, line
        self.parameters = [re.findall(r"\w+", re.sub(r"=.*", "", re.sub(r"\[[^\]]*\]", "", p)))[-1:] for p in split_arguments(parameters)]
        self.parameters = [p[0] if p else "" for p in self.parameters]
        self.text = body
        self.tree = blocks(statements(body, line))[0]


def functions(text):
    """Every outermost function body of a file."""
    at, opens = 0, re.compile(r"\)\s*(?:__attribute__\s*\(\([^)]*\)\)\s*)?(?:const\b\s*)?(?:noexcept\s*)?\{")
    while m := opens.search(text, at):
        brace = m.end() - 1
        end = closing(text, brace, "{", "}")
        paren, depth = m.start(), 0
        while paren >= 0:
            depth += text[paren] == ")"
            depth -= text[paren] == "("
            if depth == 0:
                break
            paren -= 1
        name = re.search(r"(\w+)\s*$", text[:paren])
        if name and name.group(1) not in NOT_A_FUNCTION:
            yield Function(name.group(1), text[paren + 1:m.start()], text[brace + 1:end], text.count("\n", 0, brace + 1) + 1)
        at = end + 1


def in_order(tree, known, renamed, inner, depth=0, by=EVERYBODY, again=False):
    """The statements as a worker meets them: loops twice, inner functions and helpers where they are called."""
    def rename(s):
        return re.sub(r"\b\w+\b", lambda m: renamed.get(m.group(0), m.group(0)), s) if renamed else s

    for line, s, inside in tree:
        if inside is not None and (m := re.search(r"\bauto\s+(\w+)\s*=\s*\[[^\]]*\]\s*(?:\((.*)\))?", s)):
            f = Function.__new__(Function)
            f.name, f.line, f.text, f.tree = m.group(1), line, "", inside
            f.parameters = [(re.findall(r"\w+", p) or [""])[-1] for p in split_arguments(re.split(r"\)\s*(?:__attribute__|mutable|->|noexcept)", (m.group(2) or "") + ")")[0].rstrip(") "))]
            inner[f.name] = (f, dict(renamed))
            continue
        said = rename(s)
        runs = who(said, by)
        yield line, said, runs
        if depth < DEPTH:
            for m in re.finditer(r"\b(\w+)(?:<[^<>;(){}]*>)?\s*\(", said):
                called = inner.get(m.group(1)) or ((known[m.group(1)], {}) if m.group(1) in known else None)
                if called is None:
                    continue
                f, outer = called
                given = split_arguments(said[m.end():closing(said, m.end() - 1, "(", ")")])
                if not outer and m.group(1) not in inner and not any(re.match(r"&?\s*(?:\w+\.)*\w+", g) for g in given):
                    continue
                names = dict(outer)
                for p, g in zip(f.parameters, given):
                    cell = re.match(r"^(?:reinterpret_cast<[^>]*>\s*\()?\s*&?\s*((?:\w+\s*\.\s*)*\w+)\s*((?:\[[^\]]*\]\s*)*)\)?$", g)
                    if p and cell:
                        names[p] = cell.group(1)
                yield from in_order(f.tree, known, names, inner, depth + 1, runs, again)
        if inside is not None:
            loop = re.match(r"\}?\s*(?:for|while|do)\b", s)
            yield from in_order(inside, known, renamed, inner, depth, runs, again)
            if loop and not again:  # what lies inside has had its own second round by now
                yield from in_order(inside, known, renamed, inner, depth, runs, True)


def uses(s, name):
    """('read' | 'write' | 'handed' | 'lost', index) for each use of a shared name in a statement."""
    for m in re.finditer(r"(?<![\w.>])" + re.escape(name) + r"\b", s):
        end, index = m.end(), ""
        while re.match(r"\s*(\[|\.\s*\w+)", s[end:]):
            step = re.match(r"\s*(\[|\.\s*\w+)", s[end:])
            if step.group(1) == "[":
                close = closing(s, end + step.end() - 1, "[", "]")
                index += s[end + step.start(1):close + 1]
                end = close + 1
            else:
                index += re.sub(r"\s", "", step.group(1))
                end += step.end()
        index = re.sub(r"\s", "", index)
        before, after = s[:m.start()].rstrip(), s[end:]
        sets = re.match(r"\s*(=(?!=)|[-+*/|&^]=|\+\+|--)", after)
        through_cast = re.match(r"^(?:.*\)\s*)?\*\s*reinterpret_cast<[^=]*\(\s*&?$", before) and re.match(r"[^=]*?\)\s*=(?!=)", after)
        if through_cast or (sets and sets.group(1) == "="):
            yield "write", index
        elif sets or re.search(r"\batomic\w*\(\s*&\s*$", before):
            yield "read", index
            yield "write", index
        elif not index and re.match(r"\s*[,)]", after) and re.search(r"[(,&]$", before):
            yield "handed", index
        elif re.search(r"\*\s*(?:__restrict__\s*)?(?:const\s+)?\w+(?:\)\[[^\]]*\](?:\[[^\]]*\])*)?\s*=[^=]*$", before) or re.search(r"\bauto\s*&\s*\w+\s*=[^=]*$", before):
            yield "lost", index
        else:
            yield "read", index


def look_at(path, text, known, language):
    patterns = [DECLARES[language]] + ([DECLARES["hip-front"]] if language == "hip" else [])

    def structs(t):
        for m in DECLARES["hip-struct"].finditer(t):
            name = re.match(r"\s*(\w+)", t[closing(t, m.end() - 1, "{", "}") + 1:])
            if name:
                yield name.group(1)

    def declared(t):
        return [(n, True) for n in structs(t) if language == "hip"] + [(re.match(r"\s*(\w+)", d).group(1), "[" in d) for p in patterns for m in p.finditer(t) for d in split_arguments(m.group(1)) if re.match(r"\s*\w+", d)]

    for_all = declared(text) if language == "glsl" else []
    found, lost = [], 0
    for f in functions(text):
        names = dict(for_all + declared(f.text))
        if not names:
            continue
        open_reads, seen, unseen, own = {}, set(), set(), set()

        def is_own(text):
            return bool(OWN.search(text)) or not own.isdisjoint(re.findall(r"[A-Za-z_]\w*", text))

        inner = {}
        for line, s, runs in in_order(f.tree, known, {}, inner):
            for m in FROM_OWN.finditer(s):
                if is_own(m.group(2)) and not SHARED_BY_WAVES.search(m.group(2)):
                    own.add(m.group(1))
            if WAITS.search(NOT_A_WAIT.sub("", s)):
                open_reads = {}
                continue
            if any(p.search(s) for p in patterns):
                continue
            for name in names:
                if s == name + ";":  # the end of its own declaration
                    continue
                here = list(uses(s, name))
                if any(kind == "handed" for kind, _ in here):
                    followed = any(c in known or c in inner for c in re.findall(r"(\w+)(?:<[^<>;(){}]*>)?\s*\(", s))
                    here = [("read" if not names[name] else "followed" if followed else "lost", i) if kind == "handed" else (kind, i) for kind, i in here]
                for kind, index in here:
                    if kind == "lost":
                        unseen.add((name, line))
                    for read_line, read_index, readers in open_reads.get(name, ()) if kind == "write" else ():
                        if (read_index == index and is_own(index)) or (name, read_line, line) in seen:
                            continue
                        if max(readers, runs) < EVERYBODY:
                            continue
                        a, b = (re.match(r"(?:\.\w+)*", i).group(0) for i in (read_index, index))
                        if a != b and not a.startswith(b) and not b.startswith(a):  # two members of one shared struct
                            continue
                        seen.add((name, read_line, line))
                        found.append((path, f.name, name, read_index, read_line, index, line))
                for kind, index in here:
                    if kind == "read":
                        open_reads.setdefault(name, set()).add((line, index, WAVE if FEW_READ.search(s) and runs else runs))
        lost += len(unseen)
    return found, lost


def check(groups):
    found, lost = {}, 0
    for language, paths in groups.items():
        texts = {p: without_comments(p.read_text(errors="replace")) for p in paths}
        texts = {p: t for p, t in texts.items() if language == "glsl" or "__device__" in t or "__shared__" in t}
        for cuda in (False, True) if language == "hip" else (False,):
            seen = {p: for_card(t, cuda) for p, t in texts.items()} if language == "hip" else texts
            known = {}
            for t in seen.values():
                for f in functions(t):
                    known.setdefault(f.name, f)
            for p, t in seen.items():
                if re.search(r"__shared__|^\s*shared\s", t, re.M):
                    f, n = look_at(p, t, known, language)
                    found.update(dict.fromkeys(f))
                    lost += n if not cuda else 0
    return list(found), lost


def places_read():
    places = {}
    for line in READ.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            place, _, why = line.partition(" : ")
            places[tuple(place.split())] = why.strip()
    return places


FAULTS = {
    "a cell everybody reads, written on the next line": "s_v[tid] = a; __syncthreads(); const float m = s_v[0]; s_v[tid] = b; __syncthreads();",
    "one row after the other through the same cells": "for (int r = 0; r < 4; ++r) { s_v[tid] = x[r]; __syncthreads(); float t = 0; for (int i = 0; i < 8; ++i) t += s_v[i]; out[r] = t; }",
    "the same, behind a pragma": "\n#pragma unroll\nfor (int r = 0; r < 4; ++r) { s_v[tid] = x[r]; __syncthreads(); float t = 0; for (int i = 0; i < 8; ++i) t += s_v[i]; out[r] = t; }",
    "the same, inside an inner function": "auto sum = [&](float* c) { float t = 0; for (int i = 0; i < 8; ++i) t += c[i]; return t; }; for (int r = 0; r < 4; ++r) { s_v[tid] = x[r]; __syncthreads(); out[r] = sum(s_v); }",
    "the same, inside a helper": "for (int r = 0; r < 4; ++r) { s_v[tid] = x[r]; __syncthreads(); out[r] = helper(s_v, 8); }",
    "one card's kernel": "for (int r = 0; r < 4; ++r) { s_v[tid] = x[r]; __syncthreads();\n#if defined(__CUDACC__)\n out[r] = 0; __syncthreads();\n#else\n out[r] = s_v[r];\n#endif\n }",
    "a cell two waves share": "const int32_t half = wave >> 1; s_v[half] = a; __syncthreads(); b = s_v[half]; s_v[half] = b * 2;",
    "scratch in a struct": "__shared__ union { struct { float a[4]; float s[8]; } tile; float b[4]; } sm; for (int r = 0; r < 4; ++r) { sm.tile.s[wave] = x[r]; __syncthreads(); float t = 0; for (int i = 0; i < 8; ++i) t += sm.tile.s[i]; out[r] = t; }",
    "a write through a cast": "for (int k = 0; k < 4; ++k) { *reinterpret_cast<uint4*>(&s_v[row][col]) = x; __syncthreads(); y += s_v[wm + r][c]; }",
}
SOUND = {
    "a wait after the read": "for (int r = 0; r < 4; ++r) { s_v[tid] = x[r]; __syncthreads(); float t = 0; for (int i = 0; i < 8; ++i) t += s_v[i]; __syncthreads(); out[r] = t; }",
    "cells of its own for each step": "s_v[wave] = a; __syncthreads(); m = s_v[0] + s_v[1]; s_w[wave] = b; __syncthreads(); n = s_w[0];",
    "two members of a struct": "__shared__ struct { float a[8]; float b[8]; } sm; sm.a[wave] = x; __syncthreads(); m = sm.a[0]; sm.b[wave] = m; __syncthreads();",
    "each worker its own cell": "s_v[tid] = a; for (int i = 0; i < 4; ++i) s_v[tid] = s_v[tid] * 2;",
    "worker 0 alone": "__syncthreads(); if (tid == 0) { float m = s_v[0]; for (int i = 0; i < 8; ++i) m = m > s_v[i] ? m : s_v[i]; for (int i = 0; i < 8; ++i) s_v[i] = m; } __syncthreads();",
    "one wave alone": "s_w[wave] = a; __syncthreads(); float t = (tid < 8) ? s_w[tid] : 0; t = wave_sum(t); if (tid == 0) s_w[0] = t; __syncthreads(); y = s_w[0];",
    "an inner function that waits": "auto sum = [&]() { float t = s_v[0]; lds_wg_barrier(); return t; }; for (int r = 0; r < 4; ++r) { s_v[tid] = x[r]; __syncthreads(); out[r] = sum(); }",
}


def self_test():
    head = "__device__ float helper(const float* c, int n) { float t = 0; for (int i = 0; i < n; ++i) t += c[i]; return t; }\nvoid k(int tid) { __shared__ float s_v[256]; __shared__ float s_w[8]; "
    bad = []
    for wanted, cases in ((True, FAULTS), (False, SOUND)):
        for name, body in cases.items():
            text = without_comments(head + body + " }\n")
            found = []
            for cuda in (False, True):
                seen = for_card(text, cuda)
                found += look_at("t", seen, {f.name: f for f in functions(seen)}, "hip")[0]
            if bool(found) != wanted:
                bad.append(name)
    print("\n".join(f"[FAIL] {b}" for b in bad) or f"[PASS] {len(FAULTS)} faults found, {len(SOUND)} sound kernels left alone")
    return bool(bad)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--self-test", action="store_true")
    a.add_argument("--all", action="store_true", help="show the places already read as well")
    a.add_argument("files", nargs="*", type=pathlib.Path)
    o = a.parse_args()
    if o.self_test:
        return self_test()
    if o.files:
        groups = {"hip": [f for f in o.files if f.suffix != ".comp"], "glsl": [f for f in o.files if f.suffix == ".comp"]}
    else:
        groups = {language: sorted(p for g in globs for p in ROOT.glob(g)) for language, globs in KERNELS.items()}
    found, lost = check(groups)
    read = places_read() if READ.exists() else {}
    new = [f for f in found if (pathlib.Path(f[0]).name, f[1], f[2]) not in read]
    for path, function, name, read_index, read_line, index, line in found if o.all else new:
        print(f"{pathlib.Path(path).name}:{line} {function}: {name}{index} is written, and {name}{read_index} was read at {read_line} with no wait between")
    if not o.files:
        for place in sorted(set(read) - {(pathlib.Path(f[0]).name, f[1], f[2]) for f in found}):
            print(f"note: {' '.join(place)} is in the list and no longer noticed")
    print(f"{len({(pathlib.Path(f[0]).name, f[1], f[2]) for f in new})} places to read, {len(read)} already read, {lost} pointers to shared scratch not followed")
    return bool(new)


if __name__ == "__main__":
    sys.exit(main())
