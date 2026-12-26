#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KPS / Annul Contributors
"""Canonical Catalyst-ZE offline ocloc compiler and ELF64 .ze_info spill auditor.

Single source of truth for Intel Xe2 (bmg-g31 / bmg-g21) AOT compilation flags
and IGC .ze_info metadata auditing:
  - Always passes `-internal_options "-ze-intel-enable-auto-large-GRF-mode"` so
    low-pressure kernels remain at GRF=128 (full 8-thread/XVE occupancy) while
    high-pressure XMX DPAS kernels selectively promote to GRF=256 to eliminate
    register spills.
  - Parses ONLY the `kernels:` section of ELF64 `.ze_info` (ignoring
    `kernels_misc_info:` and IGC's synthetic `Intel_Symbol_Table_Void_Program`).
  - Reads BOTH `spill_size:` (the active IGC field) AND legacy `spill_mem_size:`
    so register spills can never be silently misreported as 0.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile


DEFAULT_ZE_ENTRY = Path("keel/src/ze/muse_ze_kernels.cl")
CANONICAL_OCLOC_OPTIONS = "-cl-std=CL3.0 -cl-intel-greater-than-4GB-buffer-required"
CANONICAL_OCLOC_INTERNAL_OPTIONS = "-ze-intel-enable-auto-large-GRF-mode"
IGC_SYNTHETIC_KERNELS = frozenset({"Intel_Symbol_Table_Void_Program"})


@dataclass(frozen=True)
class KernelZeInfo:
    name: str
    grf_count: int
    simd_size: int
    spill_bytes: int
    private_bytes: int
    slm_bytes: int


def extract_ze_info_text(elf_bytes: bytes) -> str:
    """Extract the UTF-8 YAML payload of the ELF64 `.ze_info` section."""
    if len(elf_bytes) < 64 or elf_bytes[:4] != b"\x7fELF" or elf_bytes[4] != 2:
        raise ValueError("input is not an ELF64 binary")
    endian = "<" if elf_bytes[5] == 1 else ">"
    e_shoff = struct.unpack_from(f"{endian}Q", elf_bytes, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(f"{endian}HHH", elf_bytes, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum or e_shentsize < 64:
        raise ValueError("invalid ELF64 section header table")

    def read_shdr(idx: int) -> tuple[int, int, int, int, int, int, int, int, int, int]:
        off = e_shoff + idx * e_shentsize
        if off + 64 > len(elf_bytes):
            raise ValueError(f"truncated ELF64 section header {idx}")
        return struct.unpack_from(f"{endian}IIQQQQIIQQ", elf_bytes, off)

    shstr_hdr = read_shdr(e_shstrndx)
    shstr_off, shstr_size = shstr_hdr[4], shstr_hdr[5]
    if shstr_off + shstr_size > len(elf_bytes):
        raise ValueError("truncated ELF64 .shstrtab")

    for i in range(e_shnum):
        hdr = read_shdr(i)
        name_off = shstr_off + hdr[0]
        nul = elf_bytes.find(b"\x00", name_off, shstr_off + shstr_size)
        if nul < 0:
            continue
        sec_name = elf_bytes[name_off:nul].decode("utf-8", errors="replace")
        if sec_name == ".ze_info":
            sec_off, sec_size = hdr[4], hdr[5]
            if sec_off + sec_size > len(elf_bytes):
                raise ValueError("truncated ELF64 .ze_info section")
            return elf_bytes[sec_off : sec_off + sec_size].decode("utf-8", errors="replace")

    raise ValueError(".ze_info section not found in ELF64 binary")


def parse_ze_info_kernels(ze_info_text: str) -> list[KernelZeInfo]:
    """Parse per-kernel execution_env stats from the `kernels:` section of `.ze_info`."""
    # Stop before `kernels_misc_info:` (or any other top-level YAML key after `kernels:`).
    m_start = re.search(r"(?m)^kernels:\s*$", ze_info_text)
    ksec = ze_info_text[m_start.end() :] if m_start else ze_info_text
    m_next = re.search(r"(?m)^[A-Za-z_][A-Za-z0-9_]*:\s*$", ksec)
    if m_next:
        ksec = ksec[: m_next.start()]

    blocks = re.split(r"\n\s*-\s+name:\s+", "\n" + ksec)[1:]
    kernels: list[KernelZeInfo] = []
    for block in blocks:
        kname = block.splitlines()[0].strip().strip("\"'")
        if not kname or kname in IGC_SYNTHETIC_KERNELS:
            continue

        def read_int(pattern: str, default: int = 0) -> int:
            m = re.search(pattern, block)
            return int(m.group(1)) if m else default

        grf = read_int(r"\bgrf_count:\s*(\d+)", -1)
        simd = read_int(r"\bsimd_size:\s*(\d+)", -1)
        # IGC emits `spill_size:` in current bmg-g31 builds; check both names defensively.
        spill = max(
            read_int(r"\bspill_size:\s*(\d+)", 0),
            read_int(r"\bspill_mem_size:\s*(\d+)", 0),
        )
        priv = read_int(r"\bprivate_size:\s*(\d+)", 0)
        slm = read_int(r"\bslm_size:\s*(\d+)", 0)
        kernels.append(
            KernelZeInfo(
                name=kname,
                grf_count=grf,
                simd_size=simd,
                spill_bytes=spill,
                private_bytes=priv,
                slm_bytes=slm,
            )
        )
    return kernels


def build_ocloc_cmd(
    entry_cl: Path,
    include_dir: Path,
    device: str,
    output_base: Path,
    auto_large_grf: bool = True,
) -> list[str]:
    """Build the canonical offline `ocloc compile` command line."""
    cmd = [
        "ocloc",
        "compile",
        "-file",
        str(entry_cl),
        "-device",
        device,
        "-options",
        f"{CANONICAL_OCLOC_OPTIONS} -I {include_dir}",
    ]
    if auto_large_grf:
        cmd += ["-internal_options", CANONICAL_OCLOC_INTERNAL_OPTIONS]
    cmd += ["-output", str(output_base), "-output_no_suffix"]
    return cmd


def compile_zebin(
    entry_cl: Path,
    device: str,
    output_zebin: Path,
    auto_large_grf: bool = True,
) -> None:
    if shutil.which("ocloc") is None:
        raise RuntimeError("ocloc binary not found in PATH")
    entry_cl = entry_cl.resolve()
    include_dir = entry_cl.parent
    output_zebin = output_zebin.resolve()
    output_zebin.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="annul-ocloc-") as td:
        out_base = Path(td) / "muse_out"
        cmd = build_ocloc_cmd(entry_cl, include_dir, device, out_base, auto_large_grf=auto_large_grf)
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ocloc compile failed with exit code {proc.returncode}")
        produced = Path(f"{out_base}.bin")
        if not produced.is_file():
            raise RuntimeError(f"expected ocloc output missing: {produced}")
        shutil.copyfile(produced, output_zebin)


def audit_zebin(
    zebin_path: Path,
    require_simd: int | None,
    max_total_spill_bytes: int | None,
    max_kernel_spill_bytes: int | None,
    show_all: bool,
) -> int:
    ze_info_text = extract_ze_info_text(zebin_path.read_bytes())
    kernels = parse_ze_info_kernels(ze_info_text)
    if not kernels:
        print(f"ERROR: no kernels parsed from .ze_info in {zebin_path}", file=sys.stderr)
        return 1

    grf128 = sum(1 for k in kernels if k.grf_count <= 128)
    grf256 = sum(1 for k in kernels if k.grf_count > 128)
    max_grf = max(k.grf_count for k in kernels)
    total_spill = sum(k.spill_bytes for k in kernels)
    max_spill = max(k.spill_bytes for k in kernels)
    spilling = sorted((k for k in kernels if k.spill_bytes > 0), key=lambda k: (-k.spill_bytes, k.name))
    bad_simd = [k for k in kernels if require_simd is not None and k.simd_size != require_simd]

    rows = sorted(kernels, key=lambda k: (-k.spill_bytes, -k.grf_count, k.name)) if show_all else spilling
    for k in rows:
        print(
            f"  spill={k.spill_bytes:6d}  priv={k.private_bytes:5d}  "
            f"grf={k.grf_count:3d}  simd={k.simd_size:2d}  slm={k.slm_bytes:5d}  {k.name}"
        )

    print(
        f"ZE_INFO_AUDIT: kernels={len(kernels)} grf128={grf128} grf256={grf256} "
        f"max_grf={max_grf} spilling_kernels={len(spilling)} "
        f"max_kernel_spill_bytes={max_spill} total_spill_bytes={total_spill} "
        f"bad_simd={[(k.name, k.simd_size) for k in bad_simd]}"
    )

    rc = 0
    if bad_simd:
        print(f"FAIL: {len(bad_simd)} kernel(s) did not match required simd_size={require_simd}", file=sys.stderr)
        rc = 1
    if max_kernel_spill_bytes is not None and max_spill > max_kernel_spill_bytes:
        print(
            f"FAIL: max_kernel_spill_bytes={max_spill} exceeds limit {max_kernel_spill_bytes}",
            file=sys.stderr,
        )
        rc = 1
    if max_total_spill_bytes is not None and total_spill > max_total_spill_bytes:
        print(
            f"FAIL: total_spill_bytes={total_spill} exceeds limit {max_total_spill_bytes}",
            file=sys.stderr,
        )
        rc = 1
    return rc


def _build_synthetic_elf64(ze_info_yaml: str) -> bytes:
    """Construct a minimal valid little-endian ELF64 image containing `.ze_info`."""
    shstr = b"\x00.shstrtab\x00.ze_info\x00"
    ze_bytes = ze_info_yaml.encode("utf-8")
    shstr_off = 64
    ze_off = shstr_off + len(shstr)
    pad = (8 - (ze_off % 8)) % 8
    ze_off += pad
    shoff = ze_off + len(ze_bytes)
    shoff_pad = (8 - (shoff % 8)) % 8
    shoff += shoff_pad

    ehdr = bytearray(64)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = 2  # ELFCLASS64
    ehdr[5] = 1  # ELFDATA2LSB
    ehdr[6] = 1  # EV_CURRENT
    struct.pack_into("<Q", ehdr, 40, shoff)
    struct.pack_into("<HHH", ehdr, 58, 64, 3, 1)  # e_shentsize=64, e_shnum=3, e_shstrndx=1

    sh_null = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    sh_shstr = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0)
    sh_ze = struct.pack("<IIQQQQIIQQ", 11, 1, 0, 0, ze_off, len(ze_bytes), 0, 0, 1, 0)
    return bytes(ehdr) + shstr + (b"\x00" * pad) + ze_bytes + (b"\x00" * shoff_pad) + sh_null + sh_shstr + sh_ze


def run_self_test() -> int:
    sample_yaml = """version: '1.30'
kernels:
  - name: Intel_Symbol_Table_Void_Program
    execution_env:
      grf_count: 128
      simd_size: 32
  - name: k_clean_grf128
    execution_env:
      grf_count: 128
      simd_size: 16
      slm_size: 6144
  - name: k_promoted_grf256
    execution_env:
      grf_count: 256
      simd_size: 16
      slm_size: 39936
  - name: k_spills_new_key
    execution_env:
      grf_count: 256
      simd_size: 16
      slm_size: 39936
      spill_size: 1344
  - name: k_spills_legacy_key
    execution_env:
      grf_count: 128
      simd_size: 16
      slm_size: 8192
      spill_mem_size: 256
kernels_misc_info:
  - name: k_clean_grf128
    args_info: []
"""
    elf = _build_synthetic_elf64(sample_yaml)
    extracted = extract_ze_info_text(elf)
    kernels = parse_ze_info_kernels(extracted)
    assert len(kernels) == 4, f"expected 4 real kernels, got {len(kernels)}"
    by_name = {k.name: k for k in kernels}
    assert "Intel_Symbol_Table_Void_Program" not in by_name
    assert by_name["k_clean_grf128"].grf_count == 128 and by_name["k_clean_grf128"].spill_bytes == 0
    assert by_name["k_promoted_grf256"].grf_count == 256 and by_name["k_promoted_grf256"].spill_bytes == 0
    assert by_name["k_spills_new_key"].spill_bytes == 1344
    assert by_name["k_spills_legacy_key"].spill_bytes == 256

    cmd = build_ocloc_cmd(Path("keel/src/ze/muse_ze_kernels.cl"), Path("keel/src/ze"), "bmg-g31", Path("/tmp/out"))
    assert "-internal_options" in cmd
    assert CANONICAL_OCLOC_INTERNAL_OPTIONS in cmd

    with tempfile.TemporaryDirectory(prefix="annul-ze-audit-test-") as td:
        p = Path(td) / "test.zebin"
        p.write_bytes(elf)
        assert audit_zebin(p, require_simd=16, max_total_spill_bytes=1600, max_kernel_spill_bytes=1344, show_all=False) == 0
        assert audit_zebin(p, require_simd=16, max_total_spill_bytes=1000, max_kernel_spill_bytes=None, show_all=False) == 1
        assert audit_zebin(p, require_simd=16, max_total_spill_bytes=None, max_kernel_spill_bytes=512, show_all=False) == 1

    print("[PASS] ze_compile_audit.py self-test (ELF64 .ze_info, spill_size + spill_mem_size, auto-large-GRF cmd)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile and/or audit Catalyst-ZE .zebin kernels.")
    parser.add_argument("--self-test", action="store_true", help="Run pure-CPU unit self-test and exit.")
    parser.add_argument("--compile", action="store_true", help="Compile OpenCL C TU with canonical ocloc flags.")
    parser.add_argument("--audit-only", type=Path, help="Audit an existing .zebin file without compiling.")
    parser.add_argument("--file", type=Path, default=DEFAULT_ZE_ENTRY, help="Entry OpenCL C file for --compile.")
    parser.add_argument("--device", default="bmg-g31", help="Target ocloc device (default: bmg-g31).")
    parser.add_argument("--output", type=Path, default=Path("muse_bmg_g31.zebin"), help="Output .zebin path.")
    parser.add_argument(
        "--no-auto-large-grf",
        action="store_true",
        help="Disable -ze-intel-enable-auto-large-GRF-mode (for A/B comparison only).",
    )
    parser.add_argument("--require-simd", type=int, default=16, help="Require every kernel simd_size == N (0=off).")
    parser.add_argument("--max-total-spill-bytes", type=int, default=None, help="Fail if sum(spill_bytes) > N.")
    parser.add_argument("--max-kernel-spill-bytes", type=int, default=None, help="Fail if max(spill_bytes) > N.")
    parser.add_argument("--show-all", action="store_true", help="Print stats for all kernels, not just spilling ones.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if bool(args.compile) == bool(args.audit_only):
        parser.error("specify exactly one of --compile or --audit-only (or --self-test)")

    target_zebin = args.audit_only
    if args.compile:
        compile_zebin(args.file, args.device, args.output, auto_large_grf=not args.no_auto_large_grf)
        target_zebin = args.output

    req_simd = None if args.require_simd <= 0 else args.require_simd
    return audit_zebin(
        target_zebin,
        require_simd=req_simd,
        max_total_spill_bytes=args.max_total_spill_bytes,
        max_kernel_spill_bytes=args.max_kernel_spill_bytes,
        show_all=args.show_all,
    )


if __name__ == "__main__":
    raise SystemExit(main())
