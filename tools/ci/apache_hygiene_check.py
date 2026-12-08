#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KPS Authors
"""Apache-2.0 clean-room release custody and CI hygiene gate for Annul.

Implements four automated release gates:
  Gate 1 (SPDX): Verify allowed SPDX-License-Identifier headers on source files
         and reject copyleft (GPL/LGPL/AGPL) or missing headers.
  Gate 2 (Leaks & Borrowed Includes): Detect internal lab IPs, hostnames, paths,
         personal/internal project identifiers, secret tokens, and borrowed
         donor #include directives.
  Gate 3 (Binary Closure, --binary): Inspect ELF/Mach-O binaries via nm and
         ldd/readelf/otool to ensure zero donor symbols and only approved
         runtime shared libraries.
  Gate 4 (Forbidden Artifacts): Reject compiled shader/binary blobs, build
         trees, env/transcript files, and private/donor directories.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Iterable, NamedTuple


class Finding(NamedTuple):
    gate: str
    severity: str
    path: str
    line: int
    rule: str
    detail: str


ALLOWED_SPDX = frozenset({
    "Apache-2.0",
    "MIT",
    "BSD-3-Clause",
    "Zlib",
})

DISALLOWED_SPDX_TOKENS = (
    "GPL",
    "LGPL",
    "AGPL",
    "SSPL",
    "CC-BY-NC",
    "CC-BY-SA",
    "Proprietary",
    "UNLICENSED",
)

SPDX_REQUIRED_EXTENSIONS = frozenset({
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".hip",
    ".cu",
    ".cuh",
    ".inc",
    ".py",
    ".sh",
    ".cmake",
    ".comp",
    ".glsl",
    ".vert",
    ".frag",
    ".js",
    ".cjs",
    ".mjs",
    ".ts",
    ".rs",
    ".go",
    ".yaml",
    ".yml",
})

SPDX_REQUIRED_BASENAMES = frozenset({
    "CMakeLists.txt",
})

EXEMPT_TEXT_BASENAMES = frozenset({
    "LICENSE",
    "NOTICE",
    "README.md",
    "SECURITY.md",
    "CONTRIBUTING.md",
})

SPDX_LINE_RE = re.compile(
    r"^\s*(?://+|#+|/\*+|\*+|--|<!--|;+)\s*SPDX-License-Identifier:\s*"
    r"([^\s*#>'\"`]+(?:\s+(?:OR|AND|WITH)\s+[^\s*#>'\"`]+)*)"
)


def _j(*parts: str) -> str:
    """Join literal fragments so this checker does not embed raw forbidden tokens."""
    return "".join(parts)


# Gate 2: Secret, internal lab, and personal leak patterns (assembled cleanly).
LEAK_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "internal-ip-10",
        re.compile(_j(r"(?<![0-9.])10", r"\.0\.0\.[0-9]{1,3}(?![0-9.])")),
    ),
    (
        "internal-ip-192-168",
        re.compile(_j(r"(?<![0-9.])192", r"\.168\.[0-9]{1,3}\.[0-9]{1,3}(?![0-9.])")),
    ),
    (
        "internal-path-macos-users",
        re.compile(_j(r"/Us", r"ers/[A-Za-z0-9._-]+")),
    ),
    (
        "internal-path-lab-home",
        re.compile(
            _j(
                r"/ho",
                r"me/(?:lus",
                r"itania|k2",
                r"so|ne",
                r"il)/",
            ),
            re.IGNORECASE,
        ),
    ),
    (
        "internal-path-root",
        re.compile(_j(r"(?<![A-Za-z0-9_])/ro", r"ot/[A-Za-z0-9._-]+")),
    ),
    (
        "internal-path-lab-dirs",
        re.compile(
            _j(
                r"(?:ann",
                r"ul-builds|git",
                r"Code/at",
                r"las|/Vol",
                r"umes/|/opt/home",
                r"brew)",
            )
        ),
    ),
    (
        "internal-hostname",
        re.compile(
            _j(
                r"\b(?:lu",
                r"si|lu",
                r"sitania|l3",
                r"-37|l3_",
                r"37|c3",
                r"po|r2",
                r"d2|k2",
                r"so|ig-",
                r"11|ig",
                r"11|alex",
                r"andria|al",
                r"bert)\b",
            ),
            re.IGNORECASE,
        ),
    ),
    (
        "internal-hop-protocol",
        re.compile(
            _j(
                r"(?:kps-",
                r"vellum-hop|x-kps-",
                r"hop-id|from_lab",
                r"_fd|ANNUL_VELLUM",
                r"_HOP_LAB)",
            ),
            re.IGNORECASE,
        ),
    ),
    (
        "internal-lab-identity",
        re.compile(
            _j(
                r"\b(?:neil",
                r"burch|Ne",
                r"il|Star",
                r"forge|Kith",
                r"line|Deep",
                r"breath|Living-Th",
                r"ings|kith-",
                r"hub)\b",
            )
        ),
    ),
    (
        "private-key-material",
        re.compile(_j(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRI", r"VATE KEY-----")),
    ),
    (
        "api-secret-token",
        re.compile(_j(r"\b(?:ghp", r"_[A-Za-z0-9]{36}|AK", r"IA[0-9A-Z]{16}|sk", r"-[A-Za-z0-9]{24,})\b")),
    ),
)

# Gate 2b: Borrowed donor #include directives prohibited in clean-room code.
BORROWED_INCLUDE_RE = re.compile(
    r'^\s*#\s*include\s*[<"]\s*(?:'
    + _j(
        r"(?:.*/)?(?:lla",
        r"ma(?:-[a-z0-9_.-]+)?\.h|gg",
        r"ml(?:-[a-z0-9_.-]+)?\.h|gg",
        r"uf\.h|ink_back",
        r"end\.h|ink_gg",
        r"uf_loader\.h|ink_h",
        r"ip_[a-z0-9_.-]+\.h|htt",
        r"plib\.h|min",
        r"ja/[a-z0-9_.-]+|ji",
        r"nja/[a-z0-9_.-]+|chat-peg-",
        r"parser\.h|peg-",
        r"parser\.h|server-",
        r"[a-z0-9_.-]+\.h)",
        r"|.*third_party/bor",
        r"rowed/.*|.*bor",
        r"rowed_llama/.*|.*st",
        r"rata/.*",
    )
    + r')\s*[>"]'
)

# Gate 3: Forbidden binary symbols and dynamic libraries.
FORBIDDEN_SYMBOL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("donor-llama-sym", re.compile(_j(r"(?:^|[^A-Za-z0-9_])(?:_?lla", r"ma_[A-Za-z0-9_]+|lla", r"ma::)"))),
    ("donor-ggml-sym", re.compile(_j(r"(?:^|[^A-Za-z0-9_])(?:_?gg", r"ml_[A-Za-z0-9_]+|gg", r"ml::)"))),
    ("donor-strata-sym", re.compile(_j(r"(?:^|[^A-Za-z0-9_])(?:_?st", r"rata_[A-Za-z0-9_]+|st", r"rata::)"))),
    ("donor-ink2-sym", re.compile(_j(r"(?:^|[^A-Za-z0-9_])ink", r"2::"))),
    ("donor-httplib-sym", re.compile(_j(r"(?:^|[^A-Za-z0-9_])htt", r"plib::"))),
    ("donor-jinja-sym", re.compile(_j(r"(?:^|[^A-Za-z0-9_])ji", r"nja::"))),
    ("donor-minja-sym", re.compile(_j(r"(?:^|[^A-Za-z0-9_])min", r"ja::"))),
    ("donor-common-chat-sym", re.compile(_j(r"(?:^|[^A-Za-z0-9_])_?common_ch", r"at_[A-Za-z0-9_]+"))),
    ("donor-common-peg-sym", re.compile(_j(r"(?:^|[^A-Za-z0-9_])_?common_p", r"eg(?:_[A-Za-z0-9_]+|::)"))),
    ("donor-common-sampler-sym", re.compile(_j(r"(?:^|[^A-Za-z0-9_])_?common_sam", r"pler_[A-Za-z0-9_]+"))),
    ("donor-common-tok-sym", re.compile(_j(r"(?:^|[^A-Za-z0-9_])_?common_tok", r"en(?:ize|_to_piece)\b"))),
)

FORBIDDEN_SHARED_LIBS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("donor-libllama", re.compile(_j(r"\bliblla", r"ma\b"), re.IGNORECASE)),
    ("donor-libggml", re.compile(_j(r"\blibgg", r"ml\b"), re.IGNORECASE)),
    ("donor-libstrata", re.compile(_j(r"\blibst", r"rata\b"), re.IGNORECASE)),
    ("gpl-libatomic", re.compile(_j(r"\blibat", r"omic\.so"), re.IGNORECASE)),
    ("legacy-openssl-1.1", re.compile(_j(r"\blib(?:cry", r"pto|ss", r"l)\.so\.1\.1\b"), re.IGNORECASE)),
)

# Gate 4: Forbidden files/artifacts and directory segments.
FORBIDDEN_EXTENSIONS = frozenset({
    ".spv",
    ".hsaco",
    ".env",
    ".jsonl",
    ".bak",
    ".gguf",
    ".whl",
    ".zip",
    ".o",
    ".a",
    ".so",
    ".dylib",
})

FORBIDDEN_BASENAMES = frozenset({
    ".DS_Store",
    "serve.log",
})

FORBIDDEN_DIR_PREFIXES = (
    "build",
    "build-",
)

FORBIDDEN_PATH_SEGMENTS = frozenset({
    "witnesses",
    "annulTools",
    "snapshots",
    "doNOTREFERENCE",
    ".kps",
    ".claude",
    ".codex",
    ".grok",
    ".security",
})

FORBIDDEN_SUBPATHS = (
    _j("third_party/", "borrowed/"),
    _j("keel/third_party/", "ggml/"),
    _j("catalyst/patches/", "amdgpu-vm-update-abort/"),
    _j("var/", "ref/"),
)

# Text file detection: skip binary blobs from regex scanning after Gate 4 flags them.
BINARY_SCAN_SKIP_EXTENSIONS = FORBIDDEN_EXTENSIONS | frozenset({
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".pdf",
    ".ico",
    ".woff",
    ".woff2",
    ".ttf",
    ".gz",
    ".tar",
    ".xz",
    ".zst",
})


def is_probably_binary(path: Path) -> bool:
    if path.suffix.lower() in BINARY_SCAN_SKIP_EXTENSIONS:
        return True
    try:
        with path.open("rb") as fh:
            chunk = fh.read(4096)
    except OSError:
        return True
    return b"\x00" in chunk


def normalize_rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def check_gate4_artifact(path: Path, rel: str) -> list[Finding]:
    findings: list[Finding] = []
    parts = Path(rel).parts
    name = path.name
    suffix = path.suffix.lower()

    if name in FORBIDDEN_BASENAMES:
        findings.append(Finding("gate4-artifact", "ERROR", rel, 0, "forbidden-basename", f"Forbidden file: {name}"))
    if suffix in FORBIDDEN_EXTENSIONS:
        findings.append(Finding("gate4-artifact", "ERROR", rel, 0, "forbidden-ext", f"Forbidden artifact extension: {suffix}"))
    for seg in parts[:-1]:
        if seg in FORBIDDEN_PATH_SEGMENTS:
            findings.append(
                Finding("gate4-artifact", "ERROR", rel, 0, "forbidden-dir", f"Forbidden private directory segment: {seg}/")
            )
            break
        if seg == "build" or any(seg.startswith(p) for p in FORBIDDEN_DIR_PREFIXES if p.endswith("-")):
            findings.append(
                Finding("gate4-artifact", "ERROR", rel, 0, "committed-build-dir", f"Committed build directory segment: {seg}/")
            )
            break
    rel_slash = rel + ("/" if path.is_dir() else "")
    for sub in FORBIDDEN_SUBPATHS:
        if sub in rel_slash:
            findings.append(
                Finding("gate4-artifact", "ERROR", rel, 0, "forbidden-subpath", f"Forbidden donor/non-Apache subtree: {sub}")
            )
    return findings


def check_gate1_spdx(path: Path, rel: str, lines: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    name = path.name
    suffix = path.suffix.lower()

    if name == "LICENSE":
        joined = "\n".join(lines[:15])
        if "Apache License" not in joined or "Version 2.0, January 2004" not in joined:
            findings.append(
                Finding("gate1-spdx", "ERROR", rel, 1, "invalid-root-license", "Root LICENSE is not canonical Apache-2.0")
            )
        return findings

    if name == "NOTICE":
        if not any(line.strip() for line in lines):
            findings.append(Finding("gate1-spdx", "ERROR", rel, 1, "empty-notice", "Root NOTICE file is empty"))
        return findings

    # Scan top 25 lines for SPDX tags.
    found_spdx: list[tuple[int, str]] = []
    for idx, line in enumerate(lines[:25], start=1):
        match = SPDX_LINE_RE.search(line)
        if match:
            found_spdx.append((idx, match.group(1).strip()))

    # Also catch any copyleft SPDX anywhere in the file.
    for idx, line in enumerate(lines, start=1):
        if "SPDX-License-Identifier:" not in line:
            continue
        match = SPDX_LINE_RE.search(line)
        if not match:
            continue
        ident = match.group(1).strip()
        upper = ident.upper()
        for bad in DISALLOWED_SPDX_TOKENS:
            if bad in upper:
                findings.append(
                    Finding("gate1-spdx", "ERROR", rel, idx, "disallowed-spdx", f"Disallowed SPDX license: {ident}")
                )
                break
        else:
            if ident not in ALLOWED_SPDX:
                findings.append(
                    Finding(
                        "gate1-spdx",
                        "ERROR",
                        rel,
                        idx,
                        "unapproved-spdx",
                        f"SPDX identifier '{ident}' not in allowlist {sorted(ALLOWED_SPDX)}",
                    )
                )

    requires_spdx = (name in SPDX_REQUIRED_BASENAMES) or (suffix in SPDX_REQUIRED_EXTENSIONS)
    if requires_spdx and name not in EXEMPT_TEXT_BASENAMES and not found_spdx:
        findings.append(
            Finding(
                "gate1-spdx",
                "ERROR",
                rel,
                1,
                "missing-spdx",
                "Missing 'SPDX-License-Identifier: Apache-2.0' in header (first 25 lines)",
            )
        )
    return findings


def check_gate2_leaks(path: Path, rel: str, lines: list[str], *, check_includes: bool) -> list[Finding]:
    findings: list[Finding] = []
    is_c_like = path.suffix.lower() in {
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hh",
        ".hpp",
        ".hxx",
        ".hip",
        ".cu",
        ".cuh",
        ".inc",
    }

    for idx, line in enumerate(lines, start=1):
        for rule_name, pattern in LEAK_RULES:
            m = pattern.search(line)
            if m:
                snippet = m.group(0)
                findings.append(
                    Finding("gate2-leak", "ERROR", rel, idx, rule_name, f"Matched '{snippet}'")
                )
        if check_includes and is_c_like:
            m_inc = BORROWED_INCLUDE_RE.search(line)
            if m_inc:
                findings.append(
                    Finding(
                        "gate2-borrowed-include",
                        "ERROR",
                        rel,
                        idx,
                        "borrowed-header-include",
                        f"Forbidden donor include: {line.strip()}",
                    )
                )
    return findings


def _run_tool(cmd: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout, proc.stderr


def check_gate3_binary(binary_path: Path, root: Path) -> list[Finding]:
    findings: list[Finding] = []
    rel = normalize_rel(binary_path, root)
    if not binary_path.is_file():
        return [Finding("gate3-binary", "ERROR", rel, 0, "binary-missing", f"Binary not found: {binary_path}")]

    nm_bin = shutil.which("nm")
    if not nm_bin:
        findings.append(Finding("gate3-binary", "ERROR", rel, 0, "nm-missing", "Required tool 'nm' not found in PATH"))
    else:
        rc, out, err = _run_tool([nm_bin, "-C", str(binary_path)])
        if rc != 0:
            # Try dynamic symbol table on stripped ELF binaries.
            rc_d, out_d, err_d = _run_tool([nm_bin, "-D", "-C", str(binary_path)])
            if rc_d != 0:
                findings.append(
                    Finding(
                        "gate3-binary",
                        "ERROR",
                        rel,
                        0,
                        "nm-failed",
                        f"nm failed ({rc}): {(err or err_d).strip()[:200]}",
                    )
                )
                out = ""
            else:
                out = out_d

        hits_by_rule: dict[str, list[str]] = {}
        for line in out.splitlines():
            parts = line.split(None, 2)
            sym = parts[-1] if parts else line
            for rule_name, pattern in FORBIDDEN_SYMBOL_PATTERNS:
                if pattern.search(sym):
                    bucket = hits_by_rule.setdefault(rule_name, [])
                    if len(bucket) < 5:
                        bucket.append(sym[:120])
                    break
        for rule_name, samples in hits_by_rule.items():
            findings.append(
                Finding(
                    "gate3-binary",
                    "ERROR",
                    rel,
                    0,
                    rule_name,
                    f"Forbidden donor symbols matched (e.g. {', '.join(samples)})",
                )
            )

    # Check dynamic shared library dependencies (ldd on Linux, otool -L on macOS).
    ldd_bin = shutil.which("ldd")
    otool_bin = shutil.which("otool")
    dep_output = ""
    if ldd_bin:
        rc, out, _ = _run_tool([ldd_bin, str(binary_path)])
        if rc == 0:
            dep_output = out
    elif otool_bin:
        rc, out, _ = _run_tool([otool_bin, "-L", str(binary_path)])
        if rc == 0:
            dep_output = out

    for line in dep_output.splitlines():
        for rule_name, pattern in FORBIDDEN_SHARED_LIBS:
            if pattern.search(line):
                findings.append(
                    Finding(
                        "gate3-binary",
                        "ERROR",
                        rel,
                        0,
                        rule_name,
                        f"Forbidden dynamic dependency: {line.strip()}",
                    )
                )
    return findings


def iter_target_files(paths: Iterable[Path], root: Path) -> list[Path]:
    collected: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = raw if raw.is_absolute() else (root / raw)
        if not p.exists():
            collected.append(p)
            continue
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                collected.append(p)
        elif p.is_dir():
            for dirpath, dirnames, filenames in os.walk(p):
                # Never descend into .git metadata.
                dirnames[:] = sorted(d for d in dirnames if d != ".git")
                for fname in sorted(filenames):
                    fp = Path(dirpath) / fname
                    rp = fp.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        collected.append(fp)
    return collected


def run_checks(
    root: Path,
    paths: list[Path],
    binaries: list[Path],
    *,
    full_tree: bool,
    check_includes: bool,
) -> tuple[int, list[Finding]]:
    findings: list[Finding] = []
    targets: list[Path] = []

    if full_tree:
        targets = iter_target_files([root], root)
        # In full-tree mode, require root LICENSE and NOTICE.
        for required in ("LICENSE", "NOTICE"):
            if not (root / required).is_file():
                findings.append(
                    Finding("gate1-spdx", "ERROR", required, 0, "missing-custody-file", f"Missing required root {required}")
                )
    elif paths:
        targets = iter_target_files(paths, root)

    files_checked = 0
    for target in targets:
        rel = normalize_rel(target, root)
        if not target.exists():
            findings.append(Finding("gate4-artifact", "ERROR", rel, 0, "path-missing", f"Path does not exist: {target}"))
            continue
        files_checked += 1
        findings.extend(check_gate4_artifact(target, rel))
        if is_probably_binary(target):
            continue
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            findings.append(Finding("gate2-leak", "ERROR", rel, 0, "read-error", str(exc)))
            continue
        lines = text.splitlines()
        findings.extend(check_gate1_spdx(target, rel, lines))
        findings.extend(check_gate2_leaks(target, rel, lines, check_includes=check_includes))

    for binary in binaries:
        bpath = binary if binary.is_absolute() else (root / binary)
        findings.extend(check_gate3_binary(bpath, root))

    return files_checked, findings


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apache-2.0 clean-room release custody and CI hygiene gate for Annul."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root directory (default: current working directory).",
    )
    parser.add_argument(
        "--paths",
        nargs="+",
        type=Path,
        default=[],
        help="Specific files or directories to audit (Gates 1, 2, 4).",
    )
    parser.add_argument(
        "--full-tree",
        action="store_true",
        help="Audit the entire repository tree under --root (requires root LICENSE & NOTICE).",
    )
    parser.add_argument(
        "--binary",
        action="append",
        type=Path,
        default=[],
        help="Compiled ELF/Mach-O binary to audit for symbol & shared-lib closure (Gate 3). Repeatable.",
    )
    parser.add_argument(
        "--no-include-check",
        action="store_true",
        help="Skip Gate 2 borrowed #include check on C/C++/HIP files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary to stdout.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if not args.full_tree and not args.paths and not args.binary:
        print("ERROR: specify at least one of --paths, --full-tree, or --binary", file=sys.stderr)
        return 2

    files_checked, findings = run_checks(
        root=args.root,
        paths=args.paths,
        binaries=args.binary,
        full_tree=args.full_tree,
        check_includes=not args.no_include_check,
    )

    if args.json:
        payload = {
            "ok": len(findings) == 0,
            "files_checked": files_checked,
            "binaries_checked": len(args.binary),
            "finding_count": len(findings),
            "findings": [f._asdict() for f in findings],
        }
        print(json.dumps(payload, indent=2))
    else:
        for f in findings:
            loc = f"{f.path}:{f.line}" if f.line else f.path
            print(f"[{f.gate}] {f.severity} {loc} ({f.rule}): {f.detail}")
        status = "PASS" if not findings else "FAIL"
        print(
            f"APACHE_HYGIENE_{status}: checked {files_checked} file(s), "
            f"{len(args.binary)} binary(ies), {len(findings)} finding(s)."
        )

    return 0 if not findings else 1


if __name__ == "__main__":
    raise SystemExit(main())
