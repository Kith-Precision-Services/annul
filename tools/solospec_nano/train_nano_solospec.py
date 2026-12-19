#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KPS / Annul Contributors
"""Clean-room Apache-2.0 SoloSpec Block-Diffusion LoRA Trainer for Mistral 5 Nano (NemoChonk).

Reads the production quantized GGUF (`NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf`)
directly via read-only mmap with on-the-fly vectorized / Apple Metal GPU dequantization
of Q8_0 and OCP MXFP4 (type 39) weights across Apple MPS, ROCm/CUDA, or CPU.

Implements exact Mistral 5 Nano hybrid 40-block trunk architecture:
  - 3-stream Wide Residual hyper-connections (hc_*_read, hc_*_write, hc_*_mix)
  - 32 Gated Delta Product (GDP) linear-attention blocks (24 heads, dk=128, dv=64, 3-Householder, conv_k=4)
  - 8 DSA Sparse MQA-256 blocks (16 Q heads, 1 KV head, head_dim=256, NoPE, top-2048 indexer)
  - 4 Dense Clamped-ReLU^2 FFN blocks + 8 Attention-only GDP blocks + 28 Shortcut Latent MXFP4 MoE blocks
  - Built-in GGUF tekken-num3 BPE tokenizer & automatic mask_token_id resolution

SoloSpec draft path:
  - Soft-embedding prediction carry (top-K verifier carry)
  - Read-only GDP conv1d/SSM state during draft block execution (never mutates verifier cache)
  - Bidirectional DSA draft block attention attending to committed KV prefix + draft block
  - Exact block-shared MoE routing (nu[0]=0, nu[r]=B-r+1, early-row reserve, eta renorm)
  - Draft LoRA on attn_q/k/v/output (+ attn_gate on GDP blocks)
  - SoloSpec EL + CE distillation loss & Annul-compatible PEFT + solospec_config.json export
"""

from __future__ import annotations

import argparse
import gc
import heapq
import json
import math
import mmap
import os
import random
import struct
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


# ---------------------------------------------------------------------------
# 1. GGML Constants, Vectorized + Metal Dequantizers (Q8_0 & OCP MXFP4)
# ---------------------------------------------------------------------------

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30
GGML_TYPE_MXFP4 = 39

GGML_BLOCK_INFO: dict[int, tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_BF16: (1, 2),
    GGML_TYPE_MXFP4: (32, 17),
}

_GGUF_SCALAR_TYPES: dict[int, tuple[str, int]] = {
    0: ("B", 1),
    1: ("b", 1),
    2: ("H", 2),
    3: ("h", 2),
    4: ("I", 4),
    5: ("i", 4),
    6: ("f", 4),
    7: ("?", 1),
    10: ("Q", 8),
    11: ("q", 8),
    12: ("d", 8),
}

# Doubled E2M1 magnitudes * sign: exact integer values {-12,-8,-6,-4,-3,-2,-1,0,1,2,3,4,6,8,12}
MXFP4_LUT2X: tuple[float, ...] = (
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
    -0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
)

TEKKEN_NUM3_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|"
    r"\p{N}{1,2}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*|"
    r"\s*[\r\n]+|\s+(?!\S)|\s+"
)

DEFAULT_STRIDED_20L: list[int] = [
    0, 1, 3, 5, 7, 9, 12, 14, 17, 19,
    22, 24, 27, 29, 32, 34, 36, 37, 38, 39,
]

ALL_LORA_PROJECTIONS: tuple[str, ...] = (
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "attn_gate",
)


def select_device(req: str = "auto") -> torch.device:
    req = req.lower().strip()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req in ("cuda", "rocm"):
        if not torch.cuda.is_available():
            raise RuntimeError("Requested cuda/rocm device but torch.cuda.is_available() is False")
        return torch.device("cuda")
    if req in ("mps", "metal"):
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("Requested mps/metal device but MPS is unavailable")
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def device_mem_gb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.memory_allocated()) / (1024.0 ** 3)
    if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
        return float(torch.mps.current_allocated_memory()) / (1024.0 ** 3)
    return 0.0


def device_driver_mem_gb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3)
    if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "driver_allocated_memory"):
        return float(torch.mps.driver_allocated_memory()) / (1024.0 ** 3)
    return device_mem_gb(device)


def empty_device_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def dequant_q8_0_block_ref(blk: bytes) -> np.ndarray:
    assert len(blk) == 34
    d = float(np.frombuffer(blk[:2], dtype=np.float16)[0])
    q = np.frombuffer(blk[2:], dtype=np.int8).astype(np.float32)
    return q * d


def dequant_mxfp4_block_ref(blk: bytes) -> np.ndarray:
    assert len(blk) == 17
    e = blk[0]
    sc = 0.0 if e == 0 else math.ldexp(1.0, e - 128)
    out = np.empty(32, dtype=np.float32)
    for j in range(16):
        b = blk[1 + j]
        out[j] = sc * MXFP4_LUT2X[b & 0x0F]
        out[16 + j] = sc * MXFP4_LUT2X[(b >> 4) & 0x0F]
    return out


_METAL_NANO_DEQ_SRC = r"""
#include <metal_stdlib>
using namespace metal;

constant float kMxfp4Lut2x[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    -0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

inline float ncm_mxfp4_half_scale(uchar e) {
    if (e == 0u) return 0.0f;
    uint bits = (e == 1u) ? 0x00400000u : (uint(e - 1u) << 23u);
    return as_type<float>(bits);
}

kernel void deq_q8_0_bf16(
    device const uchar* raw [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    uint blk_idx = gid >> 2u;
    uint sub = (gid & 3u) << 3u;
    ulong blk_off = ulong(blk_idx) * 34ul;
    ushort d_bits = ushort(raw[blk_off]) | (ushort(raw[blk_off + 1ul]) << 8u);
    float d = float(as_type<half>(d_bits));
    ulong q_base = blk_off + 2ul + ulong(sub);
    ulong out_base = ulong(gid) << 3u;
    for (uint j = 0u; j < 8u; ++j) {
        float q = float(as_type<char>(raw[q_base + j]));
        out[out_base + j] = bfloat(d * q);
    }
}

kernel void deq_q8_0_f32(
    device const uchar* raw [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    uint blk_idx = gid >> 2u;
    uint sub = (gid & 3u) << 3u;
    ulong blk_off = ulong(blk_idx) * 34ul;
    ushort d_bits = ushort(raw[blk_off]) | (ushort(raw[blk_off + 1ul]) << 8u);
    float d = float(as_type<half>(d_bits));
    ulong q_base = blk_off + 2ul + ulong(sub);
    ulong out_base = ulong(gid) << 3u;
    for (uint j = 0u; j < 8u; ++j) {
        float q = float(as_type<char>(raw[q_base + j]));
        out[out_base + j] = d * q;
    }
}

kernel void deq_mxfp4_bf16(
    device const uchar* raw [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    uint blk_idx = gid >> 4u;
    uint j = gid & 15u;
    ulong blk_off = ulong(blk_idx) * 17ul;
    float sc = ncm_mxfp4_half_scale(raw[blk_off]);
    uchar b = raw[blk_off + 1ul + ulong(j)];
    ulong out_base = ulong(blk_idx) * 32ul;
    out[out_base + ulong(j)] = bfloat(sc * kMxfp4Lut2x[b & 0x0Fu]);
    out[out_base + 16ul + ulong(j)] = bfloat(sc * kMxfp4Lut2x[(b >> 4u) & 0x0Fu]);
}

kernel void deq_mxfp4_f32(
    device const uchar* raw [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    uint blk_idx = gid >> 4u;
    uint j = gid & 15u;
    ulong blk_off = ulong(blk_idx) * 17ul;
    float sc = ncm_mxfp4_half_scale(raw[blk_off]);
    uchar b = raw[blk_off + 1ul + ulong(j)];
    ulong out_base = ulong(blk_idx) * 32ul;
    out[out_base + ulong(j)] = sc * kMxfp4Lut2x[b & 0x0Fu];
    out[out_base + 16ul + ulong(j)] = sc * kMxfp4Lut2x[(b >> 4u) & 0x0Fu];
}
"""


class NanoDequantizer:
    """Device-agnostic vectorized PyTorch + Apple Metal GPU dequantizer for Q8_0 and MXFP4."""

    def __init__(self, device: torch.device, use_compile: Optional[bool] = None, use_metal: bool = True) -> None:
        self.device = device
        self.mxfp4_lut = torch.tensor(MXFP4_LUT2X, dtype=torch.float32, device=device)
        e_vals = torch.arange(256, dtype=torch.float32, device=device)
        self.ue8m0_half_scale = torch.where(e_vals == 0.0, torch.zeros_like(e_vals), torch.pow(2.0, e_vals - 128.0))

        self._metal_lib = None
        if use_metal and device.type == "mps" and hasattr(torch.mps, "compile_shader"):
            self._metal_lib = torch.mps.compile_shader(_METAL_NANO_DEQ_SRC)

        if use_compile is None:
            use_compile = (device.type == "cuda")

        lut = self.mxfp4_lut
        sc_lut = self.ue8m0_half_scale

        def _deq_q8_0_f32(raw_u8: torch.Tensor) -> torch.Tensor:
            lead = raw_u8.shape[:-1]
            n_blk = raw_u8.shape[-1] // 34
            blk = raw_u8.reshape(*lead, n_blk, 34)
            d = blk[..., :2].contiguous().view(torch.float16).float()
            q = blk[..., 2:].contiguous().view(torch.int8).float()
            return (d * q).reshape(*lead, n_blk * 32)

        def _deq_mxfp4_f32(raw_u8: torch.Tensor) -> torch.Tensor:
            lead = raw_u8.shape[:-1]
            n_blk = raw_u8.shape[-1] // 17
            blk = raw_u8.reshape(*lead, n_blk, 17)
            sc = sc_lut[blk[..., 0].to(torch.int64)].unsqueeze(-1)  # [..., n_blk, 1]
            qs = blk[..., 1:].to(torch.int64)                      # [..., n_blk, 16]
            lo = lut[qs & 0x0F]
            hi = lut[(qs >> 4) & 0x0F]
            out = torch.cat([lo, hi], dim=-1) * sc                 # [..., n_blk, 32]
            return out.reshape(*lead, n_blk * 32)

        def _deq_q8_0_bf16(raw_u8: torch.Tensor) -> torch.Tensor:
            return _deq_q8_0_f32(raw_u8).to(torch.bfloat16)

        def _deq_mxfp4_bf16(raw_u8: torch.Tensor) -> torch.Tensor:
            return _deq_mxfp4_f32(raw_u8).to(torch.bfloat16)

        if use_compile:
            self._q8_bf16 = torch.compile(_deq_q8_0_bf16, dynamic=True)
            self._mxfp4_bf16 = torch.compile(_deq_mxfp4_bf16, dynamic=True)
        else:
            self._q8_bf16 = _deq_q8_0_bf16
            self._mxfp4_bf16 = _deq_mxfp4_bf16
        self._q8_f32 = _deq_q8_0_f32
        self._mxfp4_f32 = _deq_mxfp4_f32

    def dequant_q8_0(self, raw_u8: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        if self._metal_lib is not None and raw_u8.device.type == "mps":
            raw_c = raw_u8.contiguous()
            lead = raw_c.shape[:-1]
            n_blk_last = raw_c.shape[-1] // 34
            total_blk = raw_c.numel() // 34
            out_shape = (*lead, n_blk_last * 32)
            if dtype == torch.bfloat16:
                out = torch.empty(out_shape, dtype=torch.bfloat16, device=raw_c.device)
                self._metal_lib.deq_q8_0_bf16(raw_c, out, threads=total_blk * 4)
                return out
            out = torch.empty(out_shape, dtype=torch.float32, device=raw_c.device)
            self._metal_lib.deq_q8_0_f32(raw_c, out, threads=total_blk * 4)
            return out if dtype == torch.float32 else out.to(dtype)
        if dtype == torch.bfloat16:
            return self._q8_bf16(raw_u8)
        return self._q8_f32(raw_u8).to(dtype)

    def dequant_mxfp4(self, raw_u8: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        if self._metal_lib is not None and raw_u8.device.type == "mps":
            raw_c = raw_u8.contiguous()
            lead = raw_c.shape[:-1]
            n_blk_last = raw_c.shape[-1] // 17
            total_blk = raw_c.numel() // 17
            out_shape = (*lead, n_blk_last * 32)
            if dtype == torch.bfloat16:
                out = torch.empty(out_shape, dtype=torch.bfloat16, device=raw_c.device)
                self._metal_lib.deq_mxfp4_bf16(raw_c, out, threads=total_blk * 16)
                return out
            out = torch.empty(out_shape, dtype=torch.float32, device=raw_c.device)
            self._metal_lib.deq_mxfp4_f32(raw_c, out, threads=total_blk * 16)
            return out if dtype == torch.float32 else out.to(dtype)
        if dtype == torch.bfloat16:
            return self._mxfp4_bf16(raw_u8)
        return self._mxfp4_f32(raw_u8).to(dtype)


@dataclass(frozen=True)
class GgufTensorInfo:
    name: str
    dims_gguf: tuple[int, ...]
    shape: tuple[int, ...]  # row-major PyTorch/NumPy logical shape
    ggml_type: int
    rel_offset: int
    abs_offset: int
    n_bytes: int


class NanoGgufMmapReader:
    """Zero-dependency read-only mmap reader for Nano GGUF v3 model files."""

    def __init__(self, path: str | Path, load_vocab: bool = False) -> None:
        self.path = Path(path)
        self._fd = os.open(str(self.path), os.O_RDONLY)
        st = os.fstat(self._fd)
        self.file_size = st.st_size
        self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
        self.kv: dict[str, Any] = {}
        self.tensors: dict[str, GgufTensorInfo] = {}
        self.data_offset: int = 0
        self._parse_header(load_vocab=load_vocab)

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fd", None) is not None and self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "NanoGgufMmapReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _parse_header(self, load_vocab: bool) -> None:
        pos = 0
        mm = self._mm

        def read_bytes(n: int) -> bytes:
            nonlocal pos
            out = mm[pos : pos + n]
            pos += n
            return out

        def read_u32() -> int:
            nonlocal pos
            v = struct.unpack_from("<I", mm, pos)[0]
            pos += 4
            return v

        def read_u64() -> int:
            nonlocal pos
            v = struct.unpack_from("<Q", mm, pos)[0]
            pos += 8
            return v

        def read_str() -> str:
            n = read_u64()
            return read_bytes(n).decode("utf-8", errors="replace")

        def skip_str() -> None:
            nonlocal pos
            n = read_u64()
            pos += n

        def skip_or_read_val(t: int, skip_huge: bool = False) -> Any:
            nonlocal pos
            if t == 8:
                return read_str()
            if t == 9:
                et = read_u32()
                n = read_u64()
                if skip_huge and n > 2048:
                    if et in _GGUF_SCALAR_TYPES:
                        pos += n * _GGUF_SCALAR_TYPES[et][1]
                        return f"<skipped_array len={n} type={et}>"
                    if et == 8:
                        for _ in range(n):
                            skip_str()
                        return f"<skipped_str_array len={n}>"
                if et in _GGUF_SCALAR_TYPES:
                    fmt, sz = _GGUF_SCALAR_TYPES[et]
                    vals = list(struct.unpack_from("<" + fmt * n, mm, pos))
                    pos += n * sz
                    return vals
                if et == 8:
                    return [read_str() for _ in range(n)]
                return [skip_or_read_val(et, skip_huge=False) for _ in range(n)]
            fmt, sz = _GGUF_SCALAR_TYPES[t]
            v = struct.unpack_from("<" + fmt, mm, pos)[0]
            pos += sz
            return v

        magic = read_bytes(4)
        if magic != b"GGUF":
            raise ValueError(f"{self.path}: invalid GGUF magic {magic!r}")
        ver = read_u32()
        if ver < 2 or ver > 3:
            raise ValueError(f"{self.path}: unsupported GGUF version {ver}")
        n_tensors = read_u64()
        n_kv = read_u64()

        vocab_keys = {
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.token_type",
            "tokenizer.ggml.merges",
        }
        keep_tok_keys = {
            "tokenizer.ggml.model",
            "tokenizer.ggml.pre",
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.padding_token_id",
            "tokenizer.ggml.unknown_token_id",
            "tokenizer.ggml.add_bos_token",
            "tokenizer.ggml.add_eos_token",
        }
        for _ in range(n_kv):
            k = read_str()
            t = read_u32()
            if k in vocab_keys:
                skip_huge = not load_vocab
            else:
                skip_huge = k.startswith("tokenizer.ggml.") and k not in keep_tok_keys
            self.kv[k] = skip_or_read_val(t, skip_huge=skip_huge)

        raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name = read_str()
            nd = read_u32()
            dims = struct.unpack_from("<" + "Q" * nd, mm, pos)
            pos += 8 * nd
            ttype, rel_off = struct.unpack_from("<IQ", mm, pos)
            pos += 12
            raw_tensors.append((name, dims, ttype, rel_off))

        alignment = int(self.kv.get("general.alignment", 32))
        self.data_offset = (pos + alignment - 1) // alignment * alignment

        for name, dims, ttype, rel_off in raw_tensors:
            if ttype not in GGML_BLOCK_INFO:
                raise ValueError(f"Unsupported GGML tensor type {ttype} for {name}")
            bs, bb = GGML_BLOCK_INFO[ttype]
            n_elems = 1
            for d in dims:
                n_elems *= d
            if n_elems % bs != 0:
                raise ValueError(f"Tensor {name} n_elems={n_elems} not divisible by block size {bs}")
            n_bytes = (n_elems // bs) * bb
            self.tensors[name] = GgufTensorInfo(
                name=name,
                dims_gguf=dims,
                shape=tuple(reversed(dims)),
                ggml_type=ttype,
                rel_offset=rel_off,
                abs_offset=self.data_offset + rel_off,
                n_bytes=n_bytes,
            )

    def has_tensor(self, name: str) -> bool:
        return name in self.tensors

    def raw_u8_view(self, name: str) -> np.ndarray:
        ti = self.tensors[name]
        return np.frombuffer(self._mm, dtype=np.uint8, count=ti.n_bytes, offset=ti.abs_offset)

    def expert_u8_view(self, name: str) -> tuple[np.ndarray, int, tuple[int, ...]]:
        ti = self.tensors[name]
        assert len(ti.shape) == 3, f"Expected 3D expert tensor, got {ti.shape} for {name}"
        e_cnt, out_rows, in_cols = ti.shape
        bs, bb = GGML_BLOCK_INFO[ti.ggml_type]
        row_bytes = (in_cols // bs) * bb
        arr = self.raw_u8_view(name).reshape(e_cnt, out_rows, row_bytes)
        return arr, ti.ggml_type, ti.shape

    def load_tensor(
        self,
        name: str,
        device: torch.device,
        deq: NanoDequantizer,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        ti = self.tensors[name]
        if ti.ggml_type == GGML_TYPE_F32:
            arr = np.frombuffer(self._mm, dtype=np.float32, count=ti.n_bytes // 4, offset=ti.abs_offset)
            return torch.from_numpy(arr.copy()).reshape(ti.shape).to(device=device, dtype=dtype)
        if ti.ggml_type == GGML_TYPE_F16:
            arr = np.frombuffer(self._mm, dtype=np.float16, count=ti.n_bytes // 2, offset=ti.abs_offset)
            return torch.from_numpy(arr.copy()).reshape(ti.shape).to(device=device, dtype=dtype)
        if ti.ggml_type == GGML_TYPE_BF16:
            arr = np.frombuffer(self._mm, dtype=np.uint16, count=ti.n_bytes // 2, offset=ti.abs_offset)
            return torch.from_numpy(arr.copy()).view(torch.bfloat16).reshape(ti.shape).to(device=device, dtype=dtype)
        if ti.ggml_type == GGML_TYPE_Q8_0:
            raw_np = self.raw_u8_view(name)
            if len(ti.shape) == 2 and ti.shape[0] >= 32768:
                rows, cols = ti.shape
                row_bytes = (cols // 32) * 34
                raw_2d = raw_np.reshape(rows, row_bytes)
                out = torch.empty((rows, cols), dtype=dtype, device=device)
                chunk = 16384
                for r0 in range(0, rows, chunk):
                    r1 = min(rows, r0 + chunk)
                    u8_t = torch.from_numpy(raw_2d[r0:r1].copy()).to(device)
                    out[r0:r1] = deq.dequant_q8_0(u8_t, dtype=dtype)
                return out
            u8_t = torch.from_numpy(raw_np.copy()).to(device)
            return deq.dequant_q8_0(u8_t, dtype=dtype).reshape(ti.shape)
        if ti.ggml_type == GGML_TYPE_MXFP4:
            raw_np = self.raw_u8_view(name)
            u8_t = torch.from_numpy(raw_np.copy()).to(device)
            return deq.dequant_mxfp4(u8_t, dtype=dtype).reshape(ti.shape)
        raise ValueError(f"load_tensor does not support ggml_type={ti.ggml_type} for {name}")


def self_test_dequant(device: torch.device) -> None:
    """Verify bit-exact parity of Q8_0 and OCP MXFP4 dequantizers vs reference decoders."""
    rng = np.random.default_rng(42)
    deq = NanoDequantizer(device, use_compile=False, use_metal=True)

    # 1. Q8_0
    q8_raw = rng.integers(0, 256, size=(32, 34), dtype=np.uint8)
    for i in range(32):
        val = (-1.0 if (i % 2 == 0) else 1.0) * (0.005 * (i + 1))
        q8_raw[i, :2] = np.frombuffer(np.float16(val).tobytes(), dtype=np.uint8)
    ref_q8 = np.concatenate([dequant_q8_0_block_ref(q8_raw[i].tobytes()) for i in range(32)])
    raw_q8_t = torch.from_numpy(q8_raw.reshape(4, -1)).to(device)
    got_q8 = deq.dequant_q8_0(raw_q8_t, dtype=torch.float32).cpu().numpy().reshape(-1)
    max_err_q8 = float(np.max(np.abs(ref_q8 - got_q8)))
    assert max_err_q8 < 1e-6, f"Q8_0 f32 mismatch: max_err={max_err_q8}"

    # 2. MXFP4 (include e=0, e=1, e=127, e=130)
    mx_raw = rng.integers(0, 256, size=(32, 17), dtype=np.uint8)
    for i in range(32):
        mx_raw[i, 0] = 0 if i == 0 else (1 if i == 1 else (120 + (i % 15)))
    ref_mx = np.concatenate([dequant_mxfp4_block_ref(mx_raw[i].tobytes()) for i in range(32)])
    raw_mx_t = torch.from_numpy(mx_raw.reshape(4, -1)).to(device)
    got_mx = deq.dequant_mxfp4(raw_mx_t, dtype=torch.float32).cpu().numpy().reshape(-1)
    max_err_mx = float(np.max(np.abs(ref_mx - got_mx)))
    assert max_err_mx < 1e-6, f"MXFP4 f32 mismatch: max_err={max_err_mx}"

    ref_mx_bf16 = torch.from_numpy(ref_mx).to(torch.bfloat16)
    got_mx_bf16 = deq.dequant_mxfp4(raw_mx_t, dtype=torch.bfloat16).cpu().reshape(-1)
    max_err_mx_bf16 = float((ref_mx_bf16.float() - got_mx_bf16.float()).abs().max().item())
    assert max_err_mx_bf16 < 1e-5, f"MXFP4 bf16 mismatch: max_err={max_err_mx_bf16}"

    print(
        f"[nano dequant OK on {device} (metal={deq._metal_lib is not None})] "
        f"Q8_0={max_err_q8:.2e} | MXFP4 f32={max_err_mx:.2e}/bf16={max_err_mx_bf16:.2e}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 2. Clean-Room GGUF Tokenizer & Mask Token Resolution
# ---------------------------------------------------------------------------

class NanoGgufTokenizer:
    """Wrapper matching Annul's GGUF tekken-num3 tokenizer (BOS + special tokens)."""

    def __init__(self, tok: Any, bos_id: int, eos_id: int, add_bos: bool, mask_token_id: int) -> None:
        self.tok = tok
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.add_bos = add_bos
        self.mask_token_id = mask_token_id

    @classmethod
    def from_gguf_kv(cls, kv: dict[str, Any]) -> "NanoGgufTokenizer":
        from tokenizers import AddedToken, Regex, Tokenizer
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split

        toks = kv.get("tokenizer.ggml.tokens")
        merges_raw = kv.get("tokenizer.ggml.merges")
        ttypes = kv.get("tokenizer.ggml.token_type")
        if not isinstance(toks, list) or not isinstance(merges_raw, list):
            raise ValueError("GGUF missing tokenizer.ggml.tokens or tokenizer.ggml.merges")

        if not isinstance(ttypes, list) or len(ttypes) != len(toks):
            ttypes = [1] * len(toks)

        vocab: dict[str, int] = {}
        special_tokens: list[AddedToken] = []
        for i, (s, tt) in enumerate(zip(toks, ttypes)):
            vocab[s] = i
            if tt != 1:
                special_tokens.append(
                    AddedToken(s, single_word=False, lstrip=False, rstrip=False, normalized=False, special=(tt == 3))
                )
        merges = [tuple(m.split(" ", 1)) for m in merges_raw]

        tk = Tokenizer(BPE(vocab=vocab, merges=merges))
        tk.pre_tokenizer = Sequence([
            Split(Regex(TEKKEN_NUM3_REGEX), behavior="isolated", invert=False),
            ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        tk.decoder = ByteLevelDecoder()
        tk.add_special_tokens(special_tokens)

        bos_id = int(kv.get("tokenizer.ggml.bos_token_id", 1))
        eos_id = int(kv.get("tokenizer.ggml.eos_token_id", 2))
        add_bos = bool(kv.get("tokenizer.ggml.add_bos_token", True))
        mask_id = resolve_mask_token_id(kv, toks)
        return cls(tk, bos_id=bos_id, eos_id=eos_id, add_bos=add_bos, mask_token_id=mask_id)

    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        ids = self.tok.encode(text, add_special_tokens=False).ids
        if add_bos and self.add_bos:
            return [self.bos_id] + list(ids)
        return list(ids)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.tok.decode(ids, skip_special_tokens=skip_special_tokens)


def resolve_mask_token_id(kv: dict[str, Any], toks: Optional[list[str]] = None) -> int:
    if isinstance(toks, list) and toks:
        tok_to_id = {s: i for i, s in enumerate(toks)}
        for cand in ("<|mask|>", "[MASK]", "<mask>", "<SPECIAL_38>", "<pad>"):
            if cand in tok_to_id:
                return int(tok_to_id[cand])
    return int(kv.get("tokenizer.ggml.padding_token_id", 11))


def load_or_tokenize_jsonl(
    raw_path: Path,
    tok_path: Path,
    tok: NanoGgufTokenizer,
) -> list[dict[str, Any]]:
    if tok_path.exists() and tok_path.stat().st_mtime >= raw_path.stat().st_mtime:
        return [json.loads(line) for line in tok_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records: list[dict[str, Any]] = []
    with raw_path.open("r", encoding="utf-8") as fin, tok_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            r["prompt_ids"] = tok.encode(r["prompt_text"], add_bos=True)
            r["completion_ids"] = tok.encode(r["completion_text"], add_bos=False)
            records.append(r)
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[data] Tokenized {len(records)} records -> {tok_path}", flush=True)
    return records


# ---------------------------------------------------------------------------
# 3. Core Mistral 5 Nano Primitives & Prefix State Cache
# ---------------------------------------------------------------------------

def rms_norm(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv
    if weight is not None:
        y = y * weight.float()
    return y


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = ((xf - mean) ** 2).mean(dim=-1, keepdim=True)
    y = (xf - mean) * torch.rsqrt(var + eps) * weight.float()
    if bias is not None:
        y = y + bias.float()
    return y


def clamped_relu2(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    c = clamp_scale * torch.tanh(x.float() / clamp_scale)
    r = F.relu(c)
    return r * r


class NanoPrefixCache:
    """Incremental verifier state across trunk blocks (GDP conv/SSM + DSA K/V/idx_k)."""

    def __init__(self, n_gdp: int, n_dsa: int) -> None:
        self.n_gdp = n_gdp
        self.n_dsa = n_dsa
        self.seq_len: int = 0
        self.gdp_conv: list[Optional[torch.Tensor]] = [None] * n_gdp  # [3, tot_c]
        self.gdp_ssm: list[Optional[torch.Tensor]] = [None] * n_gdp   # [nh, dv, dk]
        self.dsa_k: list[Optional[torch.Tensor]] = [None] * n_dsa     # [P, 256]
        self.dsa_v: list[Optional[torch.Tensor]] = [None] * n_dsa     # [P, 256]
        self.dsa_idx_k: list[Optional[torch.Tensor]] = [None] * n_dsa # [P, 128]

    def clone_to(self, dst_device: torch.device) -> "NanoPrefixCache":
        c = NanoPrefixCache(self.n_gdp, self.n_dsa)
        c.seq_len = self.seq_len
        for i in range(self.n_gdp):
            if self.gdp_conv[i] is not None:
                c.gdp_conv[i] = self.gdp_conv[i].detach().to(dst_device, copy=True)
            if self.gdp_ssm[i] is not None:
                c.gdp_ssm[i] = self.gdp_ssm[i].detach().to(dst_device, copy=True)
        for i in range(self.n_dsa):
            if self.dsa_k[i] is not None:
                c.dsa_k[i] = self.dsa_k[i].detach().to(dst_device, copy=True)
            if self.dsa_v[i] is not None:
                c.dsa_v[i] = self.dsa_v[i].detach().to(dst_device, copy=True)
            if self.dsa_idx_k[i] is not None:
                c.dsa_idx_k[i] = self.dsa_idx_k[i].detach().to(dst_device, copy=True)
        return c

    def clone_detached(self) -> "NanoPrefixCache":
        return self.clone_to(self._detect_device())

    def _detect_device(self) -> torch.device:
        for t in self.gdp_ssm + self.dsa_k:
            if t is not None:
                return t.device
        return torch.device("cpu")


# ---------------------------------------------------------------------------
# 4. Draft-Only SoloSpec LoRA Adapter (DSA 4-proj + GDP 5-proj)
# ---------------------------------------------------------------------------

class LoraPair(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int, alpha: float) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.alpha = alpha
        self.scale = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.empty(rank, in_dim, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_dim, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.linear(x.float(), self.lora_A)
        return F.linear(z, self.lora_B) * self.scale


class NanoSoloSpecAdapter(nn.Module):
    """Per-layer LoRA adapter matching Nano's heterogeneous GDP and DSA block projections."""

    def __init__(
        self,
        engine: "NanoSoloSpecEngine",
        rank: int = 64,
        alpha: float = 128.0,
    ) -> None:
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.layer_ids = list(engine.cfg.draft_layer_ids)
        self.phys_to_lora_idx = {phys_l: idx for idx, phys_l in enumerate(self.layer_ids)}
        self.layers = nn.ModuleList()

        for phys_l in self.layer_ids:
            lw = engine.layers[engine.phys_to_slot[phys_l]]
            d: dict[str, nn.Module] = {
                "attn_q": LoraPair(lw.w_q.shape[1], lw.w_q.shape[0], rank, alpha),
                "attn_k": LoraPair(lw.w_k.shape[1], lw.w_k.shape[0], rank, alpha),
                "attn_v": LoraPair(lw.w_v.shape[1], lw.w_v.shape[0], rank, alpha),
                "attn_output": LoraPair(lw.w_o.shape[1], lw.w_o.shape[0], rank, alpha),
            }
            if lw.is_gdp and lw.w_gate is not None:
                d["attn_gate"] = LoraPair(lw.w_gate.shape[1], lw.w_gate.shape[0], rank, alpha)
            self.layers.append(nn.ModuleDict(d))

    def layer_for_phys(self, phys_l: int) -> nn.ModuleDict:
        return self.layers[self.phys_to_lora_idx[phys_l]]

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def export_peft_state_dict(self) -> dict[str, torch.Tensor]:
        """Export PEFT tensor names accepted directly by Annul vellum_solospec.hpp."""
        sd: dict[str, torch.Tensor] = {}
        for idx, phys_l in enumerate(self.layer_ids):
            mod = self.layers[idx]
            for proj, pair in mod.items():
                assert isinstance(pair, LoraPair)
                prefix = f"model.layers.{phys_l}.self_attn.{proj}"
                sd[f"{prefix}.lora_A.weight"] = pair.lora_A.detach().to(torch.bfloat16).cpu().contiguous()
                sd[f"{prefix}.lora_B.weight"] = pair.lora_B.detach().to(torch.bfloat16).cpu().contiguous()
        return sd

    def load_peft_state_dict(self, sd: dict[str, torch.Tensor]) -> int:
        loaded = 0
        for idx, phys_l in enumerate(self.layer_ids):
            mod = self.layers[idx]
            for proj, pair in mod.items():
                assert isinstance(pair, LoraPair)
                candidates = (
                    f"model.layers.{phys_l}.self_attn.{proj}",
                    f"base_model.model.layers.{phys_l}.self_attn.{proj}",
                    f"blk.{phys_l}.{proj}",
                )
                for pref in candidates:
                    ka = f"{pref}.lora_A.weight"
                    kb = f"{pref}.lora_B.weight"
                    if ka in sd and kb in sd:
                        with torch.no_grad():
                            pair.lora_A.copy_(sd[ka].to(device=pair.lora_A.device, dtype=torch.float32))
                            pair.lora_B.copy_(sd[kb].to(device=pair.lora_B.device, dtype=torch.float32))
                        loaded += 1
                        break
        return loaded


# ---------------------------------------------------------------------------
# 5. Nano Config & GGUF-Backed Engine
# ---------------------------------------------------------------------------

@dataclass
class NanoConfig:
    dim: int = 3072
    n_blocks: int = 40
    n_mtp_blocks: int = 1
    n_heads: int = 16
    n_kv_heads: int = 1
    head_dim: int = 256
    vocab_size: int = 262144
    norm_eps: float = 1e-5
    dsa_norm_eps: float = 1e-6
    num_residuals: int = 3

    gdp_n_qk_heads: int = 24
    gdp_n_v_heads: int = 24
    gdp_qk_head_dim: int = 128
    gdp_v_head_dim: int = 64
    gdp_conv_k: int = 4
    gdp_num_householder: int = 3
    gdp_has_decay_min: bool = False
    gdp_decay_min: float = -1e30

    dsa_n_heads: int = 4
    dsa_head_dim: int = 128
    dsa_topk: int = 2048

    n_experts: int = 512
    top_k: int = 10
    moe_latent_dim: int = 768
    expert_hidden_dim: int = 4096
    routed_scale: float = 3.16
    clamp_scale: float = 16.0
    router_bias_in_score_space: bool = True

    eos_token_id: int = 2
    mask_token_id: int = 38
    active_layer_ids: list[int] = field(default_factory=lambda: list(range(40)))
    draft_layer_ids: list[int] = field(default_factory=lambda: list(range(40)))

    @classmethod
    def from_gguf_kv(
        cls,
        kv: dict[str, Any],
        layer_subset: Optional[list[int]] = None,
        draft_layer_ids: Optional[list[int]] = None,
        mask_token_id: int = 38,
    ) -> "NanoConfig":
        arch = str(kv.get("general.architecture", "nemochonk"))
        if arch != "nemochonk":
            raise ValueError(f"Expected general.architecture='nemochonk', got {arch!r}")

        total_blocks = int(kv.get("nemochonk.block_count", 41))
        n_mtp = int(kv.get("nemochonk.nextn_predict_layers", 0))
        n_blocks = total_blocks - n_mtp

        active = list(range(n_blocks)) if not layer_subset else list(layer_subset)
        draft_ids = list(active) if not draft_layer_ids else list(draft_layer_ids)
        active_set = set(active)
        for dl in draft_ids:
            if dl not in active_set:
                raise ValueError(f"draft_layer_id {dl} not in active_layer_ids")
        if draft_ids != sorted(set(draft_ids)):
            raise ValueError(f"draft_layer_ids must be strictly increasing unique ints: {draft_ids}")

        n_v = int(kv.get("nemochonk.ssm.time_step_rank", 24))
        ssm_inner = int(kv.get("nemochonk.ssm.inner_size", 1536))
        v_hd = ssm_inner // n_v if n_v > 0 else 64
        has_dmin = "nemochonk.ssm.decay_min" in kv
        dmin = float(kv.get("nemochonk.ssm.decay_min", -1e30))

        hc = kv.get("nemochonk.attention.head_count", 16)
        n_head = int(hc[0] if isinstance(hc, list) else hc)

        rbs = str(kv.get("nemochonk.router_bias_space", "score"))

        return cls(
            dim=int(kv.get("nemochonk.embedding_length", 3072)),
            n_blocks=n_blocks,
            n_mtp_blocks=n_mtp,
            n_heads=n_head,
            n_kv_heads=1,
            head_dim=int(kv.get("nemochonk.attention.key_length", 256)),
            vocab_size=int(kv.get("nemochonk.vocab_size", 262144)),
            norm_eps=float(kv.get("nemochonk.attention.layer_norm_rms_epsilon", 1e-5)),
            dsa_norm_eps=float(kv.get("nemochonk.attention.layer_norm_epsilon", 1e-6)),
            num_residuals=int(kv.get("nemochonk.hyper_connection.count", 3)),
            gdp_n_qk_heads=int(kv.get("nemochonk.ssm.group_count", 24)),
            gdp_n_v_heads=n_v,
            gdp_qk_head_dim=int(kv.get("nemochonk.ssm.state_size", 128)),
            gdp_v_head_dim=v_hd,
            gdp_conv_k=int(kv.get("nemochonk.ssm.conv_kernel", 4)),
            gdp_num_householder=3,
            gdp_has_decay_min=has_dmin,
            gdp_decay_min=dmin,
            dsa_n_heads=int(kv.get("nemochonk.attention.indexer.head_count", 4)),
            dsa_head_dim=int(kv.get("nemochonk.attention.indexer.key_length", 128)),
            dsa_topk=int(kv.get("nemochonk.attention.indexer.top_k", 2048)),
            n_experts=int(kv.get("nemochonk.expert_count", 512)),
            top_k=int(kv.get("nemochonk.expert_used_count", 10)),
            moe_latent_dim=int(kv.get("nemochonk.moe_latent_size", 768)),
            expert_hidden_dim=4096,
            routed_scale=float(kv.get("nemochonk.expert_weights_scale", 3.16)),
            clamp_scale=float(kv.get("nemochonk.ffn_activation_clamp", 16.0)),
            router_bias_in_score_space=(rbs != "logit"),
            eos_token_id=int(kv.get("tokenizer.ggml.eos_token_id", 2)),
            mask_token_id=mask_token_id,
            active_layer_ids=active,
            draft_layer_ids=draft_ids,
        )


class NanoBlockWeights:
    """One Mistral 5 Nano trunk block (dynamically GDP or DSA, Dense or Shortcut-MoE or NoFFN)."""

    def __init__(self, phys_layer: int) -> None:
        self.phys_layer = phys_layer
        self.is_gdp: bool = False
        self.gdp_idx: int = -1
        self.dsa_idx: int = -1
        self.has_dsa_indexer: bool = False
        self.has_dense_ffn: bool = False
        self.has_moe: bool = False
        self.has_shortcut_moe: bool = False

        # Wide residual [3] / [3, 3]
        self.hc_attn_read: torch.Tensor = None  # type: ignore
        self.hc_attn_write: torch.Tensor = None  # type: ignore
        self.hc_attn_mix_diag: torch.Tensor = None  # type: ignore
        self.hc_ffn_read: Optional[torch.Tensor] = None
        self.hc_ffn_write: Optional[torch.Tensor] = None
        self.hc_ffn_mix_diag: Optional[torch.Tensor] = None
        self.hc_moe_read: Optional[torch.Tensor] = None

        self.attn_norm: torch.Tensor = None  # type: ignore
        self.ffn_norm: Optional[torch.Tensor] = None
        self.ffn_pre_exp_norm: Optional[torch.Tensor] = None

        # Attention projections
        self.w_q: torch.Tensor = None  # type: ignore
        self.w_k: torch.Tensor = None  # type: ignore
        self.w_v: torch.Tensor = None  # type: ignore
        self.w_o: torch.Tensor = None  # type: ignore

        # GDP tensors
        self.ssm_conv1d: Optional[torch.Tensor] = None  # [tot_c, 4]
        self.ssm_a: Optional[torch.Tensor] = None       # [24]
        self.ssm_dt_bias: Optional[torch.Tensor] = None # [24]
        self.w_alpha: Optional[torch.Tensor] = None     # [24, D]
        self.w_beta: Optional[torch.Tensor] = None      # [72, D]
        self.w_gate: Optional[torch.Tensor] = None      # [1536, D]
        self.ssm_norm: Optional[torch.Tensor] = None    # [1536]

        # DSA indexer tensors
        self.idx_q_norm_w: Optional[torch.Tensor] = None
        self.idx_q_norm_b: Optional[torch.Tensor] = None
        self.idx_q_b: Optional[torch.Tensor] = None
        self.idx_k: Optional[torch.Tensor] = None
        self.idx_k_norm_w: Optional[torch.Tensor] = None
        self.idx_k_norm_b: Optional[torch.Tensor] = None
        self.idx_proj: Optional[torch.Tensor] = None

        # Dense FFN
        self.ffn_up: Optional[torch.Tensor] = None
        self.ffn_down: Optional[torch.Tensor] = None

        # Shortcut Latent MXFP4 MoE
        self.ffn_gate_inp: Optional[torch.Tensor] = None
        self.ffn_exp_probs_b: Optional[torch.Tensor] = None
        self.ffn_latent_down: Optional[torch.Tensor] = None
        self.ffn_routed_norm: Optional[torch.Tensor] = None
        self.ffn_latent_up: Optional[torch.Tensor] = None
        self.ffn_up_shexp: Optional[torch.Tensor] = None
        self.ffn_down_shexp: Optional[torch.Tensor] = None

        self.up_exps_np: Optional[np.ndarray] = None
        self.dn_exps_np: Optional[np.ndarray] = None
        self.up_exps_gpu: Optional[torch.Tensor] = None
        self.dn_exps_gpu: Optional[torch.Tensor] = None
        self.up_exps_dense: Optional[torch.Tensor] = None
        self.dn_exps_dense: Optional[torch.Tensor] = None


class NanoSoloSpecEngine:
    """Clean-room frozen Mistral 5 Nano model with exact verifier & SoloSpec draft paths."""

    def __init__(
        self,
        cfg: NanoConfig,
        device: torch.device,
        reader: Optional[NanoGgufMmapReader] = None,
        expert_mode: str = "mmap",
        use_compile: Optional[bool] = None,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.reader = reader
        self.expert_mode = expert_mode
        self.deq = NanoDequantizer(device, use_compile=use_compile)
        self.layers: list[NanoBlockWeights] = []
        self.phys_to_slot: dict[int, int] = {}
        self.n_gdp: int = 0
        self.n_dsa: int = 0

        self.embed_w: torch.Tensor = None  # type: ignore
        self.hc_head_read: torch.Tensor = None  # type: ignore
        self.output_norm_w: torch.Tensor = None  # type: ignore
        self.unembed_w: torch.Tensor = None  # type: ignore

    @classmethod
    def from_gguf(
        cls,
        gguf_path: str | Path,
        device: torch.device,
        expert_mode: str = "mmap",
        layer_subset: Optional[list[int]] = None,
        draft_layer_ids: Optional[list[int]] = None,
        mask_token_id: int = -1,
        use_compile: Optional[bool] = None,
        load_vocab: bool = False,
    ) -> tuple["NanoSoloSpecEngine", Optional[NanoGgufTokenizer]]:
        t0 = time.monotonic()
        reader = NanoGgufMmapReader(gguf_path, load_vocab=load_vocab)
        tok: Optional[NanoGgufTokenizer] = None
        if load_vocab:
            tok = NanoGgufTokenizer.from_gguf_kv(reader.kv)
            if mask_token_id < 0:
                mask_token_id = tok.mask_token_id
        elif mask_token_id < 0:
            mask_token_id = int(reader.kv.get("tokenizer.ggml.padding_token_id", 11))

        cfg = NanoConfig.from_gguf_kv(
            reader.kv,
            layer_subset=layer_subset,
            draft_layer_ids=draft_layer_ids,
            mask_token_id=mask_token_id,
        )
        eng = cls(cfg, device, reader=reader, expert_mode=expert_mode, use_compile=use_compile)
        print(
            f"[load] Nano GGUF {gguf_path} | trunk={len(cfg.active_layer_ids)}/{cfg.n_blocks} "
            f"| draft_layers={len(cfg.draft_layer_ids)} | expert_mode={expert_mode} | device={device} "
            f"| metal_deq={eng.deq._metal_lib is not None} | mask_id={cfg.mask_token_id}",
            flush=True,
        )

        eng.embed_w = reader.load_tensor("token_embd.weight", device, eng.deq, torch.bfloat16)
        eng.hc_head_read = reader.load_tensor("hc_head_read.weight", device, eng.deq, torch.float32)
        eng.output_norm_w = reader.load_tensor("output_norm.weight", device, eng.deq, torch.float32)
        if reader.has_tensor("output.weight"):
            eng.unembed_w = reader.load_tensor("output.weight", device, eng.deq, torch.bfloat16)
        else:
            eng.unembed_w = eng.embed_w

        gdp_cur = 0
        dsa_cur = 0
        for phys_l in cfg.active_layer_ids:
            p = f"blk.{phys_l}."
            lw = NanoBlockWeights(phys_l)

            lw.hc_attn_read = reader.load_tensor(p + "hc_attn_read.weight", device, eng.deq, torch.float32)
            lw.hc_attn_write = reader.load_tensor(p + "hc_attn_write.weight", device, eng.deq, torch.float32)
            hc_am = reader.load_tensor(p + "hc_attn_mix.weight", device, eng.deq, torch.float32)
            lw.hc_attn_mix_diag = torch.diag(hc_am).contiguous()

            if reader.has_tensor(p + "hc_ffn_read.weight"):
                lw.hc_ffn_read = reader.load_tensor(p + "hc_ffn_read.weight", device, eng.deq, torch.float32)
                lw.hc_ffn_write = reader.load_tensor(p + "hc_ffn_write.weight", device, eng.deq, torch.float32)
                hc_fm = reader.load_tensor(p + "hc_ffn_mix.weight", device, eng.deq, torch.float32)
                lw.hc_ffn_mix_diag = torch.diag(hc_fm).contiguous()
            if reader.has_tensor(p + "hc_moe_read.weight"):
                lw.hc_moe_read = reader.load_tensor(p + "hc_moe_read.weight", device, eng.deq, torch.float32)

            lw.attn_norm = reader.load_tensor(p + "attn_norm.weight", device, eng.deq, torch.float32)
            if reader.has_tensor(p + "ffn_norm.weight"):
                lw.ffn_norm = reader.load_tensor(p + "ffn_norm.weight", device, eng.deq, torch.float32)
            if reader.has_tensor(p + "ffn_pre_exp_norm.weight"):
                lw.ffn_pre_exp_norm = reader.load_tensor(p + "ffn_pre_exp_norm.weight", device, eng.deq, torch.float32)
                lw.has_shortcut_moe = True

            lw.w_q = reader.load_tensor(p + "attn_q.weight", device, eng.deq, torch.bfloat16)
            lw.w_k = reader.load_tensor(p + "attn_k.weight", device, eng.deq, torch.bfloat16)
            lw.w_v = reader.load_tensor(p + "attn_v.weight", device, eng.deq, torch.bfloat16)
            out_name = p + "ssm_out.weight" if reader.has_tensor(p + "ssm_out.weight") else p + "attn_output.weight"
            lw.w_o = reader.load_tensor(out_name, device, eng.deq, torch.bfloat16)

            if reader.has_tensor(p + "ssm_conv1d.weight"):
                lw.is_gdp = True
                lw.gdp_idx = gdp_cur
                gdp_cur += 1
                lw.ssm_conv1d = reader.load_tensor(p + "ssm_conv1d.weight", device, eng.deq, torch.float32)
                sa_name = p + "ssm_a.weight" if reader.has_tensor(p + "ssm_a.weight") else p + "ssm_a"
                lw.ssm_a = reader.load_tensor(sa_name, device, eng.deq, torch.float32)
                for db_name in (p + "ssm_dt.bias", p + "ssm_dt_bias"):
                    if reader.has_tensor(db_name):
                        lw.ssm_dt_bias = reader.load_tensor(db_name, device, eng.deq, torch.float32)
                        break
                alpha_name = p + "ssm_alpha.weight" if reader.has_tensor(p + "ssm_alpha.weight") else p + "ssm_dt.weight"
                lw.w_alpha = reader.load_tensor(alpha_name, device, eng.deq, torch.bfloat16)
                lw.w_beta = reader.load_tensor(p + "ssm_beta.weight", device, eng.deq, torch.bfloat16)
                gate_name = p + "attn_gate.weight" if reader.has_tensor(p + "attn_gate.weight") else p + "ssm_gate.weight"
                lw.w_gate = reader.load_tensor(gate_name, device, eng.deq, torch.bfloat16)
                lw.ssm_norm = reader.load_tensor(p + "ssm_norm.weight", device, eng.deq, torch.float32)

                k_out = lw.w_k.shape[0]
                base_k = cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim
                if base_k > 0 and k_out >= base_k and (k_out % base_k) == 0:
                    cfg.gdp_num_householder = k_out // base_k
            else:
                lw.is_gdp = False
                lw.dsa_idx = dsa_cur
                dsa_cur += 1
                if reader.has_tensor(p + "indexer.attn_q_b.weight") and reader.has_tensor(p + "indexer.attn_k.weight"):
                    lw.has_dsa_indexer = True
                    lw.idx_q_norm_w = reader.load_tensor(p + "indexer.q_norm.weight", device, eng.deq, torch.float32)
                    lw.idx_q_norm_b = reader.load_tensor(p + "indexer.q_norm.bias", device, eng.deq, torch.float32)
                    lw.idx_q_b = reader.load_tensor(p + "indexer.attn_q_b.weight", device, eng.deq, torch.bfloat16)
                    lw.idx_k = reader.load_tensor(p + "indexer.attn_k.weight", device, eng.deq, torch.bfloat16)
                    lw.idx_k_norm_w = reader.load_tensor(p + "indexer.k_norm.weight", device, eng.deq, torch.float32)
                    lw.idx_k_norm_b = reader.load_tensor(p + "indexer.k_norm.bias", device, eng.deq, torch.float32)
                    lw.idx_proj = reader.load_tensor(p + "indexer.proj.weight", device, eng.deq, torch.bfloat16)

            if reader.has_tensor(p + "ffn_up.weight") and reader.has_tensor(p + "ffn_down.weight"):
                lw.has_dense_ffn = True
                lw.ffn_up = reader.load_tensor(p + "ffn_up.weight", device, eng.deq, torch.bfloat16)
                lw.ffn_down = reader.load_tensor(p + "ffn_down.weight", device, eng.deq, torch.bfloat16)
            elif reader.has_tensor(p + "ffn_up_exps.weight") and reader.has_tensor(p + "ffn_down_exps.weight"):
                lw.has_moe = True
                lw.ffn_gate_inp = reader.load_tensor(p + "ffn_gate_inp.weight", device, eng.deq, torch.bfloat16)
                for rb_name in (p + "exp_probs_b.bias", p + "ffn_exp_probs_b.bias", p + "exp_probs_b", p + "ffn_exp_probs_b"):
                    if reader.has_tensor(rb_name):
                        lw.ffn_exp_probs_b = reader.load_tensor(rb_name, device, eng.deq, torch.float32)
                        break
                lw.ffn_latent_down = reader.load_tensor(p + "ffn_latent_down.weight", device, eng.deq, torch.bfloat16)
                lw.ffn_routed_norm = reader.load_tensor(p + "ffn_routed_norm.weight", device, eng.deq, torch.float32)
                lw.ffn_latent_up = reader.load_tensor(p + "ffn_latent_up.weight", device, eng.deq, torch.bfloat16)
                lw.ffn_up_shexp = reader.load_tensor(p + "ffn_up_shexp.weight", device, eng.deq, torch.bfloat16)
                lw.ffn_down_shexp = reader.load_tensor(p + "ffn_down_shexp.weight", device, eng.deq, torch.bfloat16)

                up_np, _, up_shape = reader.expert_u8_view(p + "ffn_up_exps.weight")
                dn_np, _, _ = reader.expert_u8_view(p + "ffn_down_exps.weight")
                cfg.expert_hidden_dim = up_shape[1]
                cfg.moe_latent_dim = up_shape[2]
                if expert_mode == "gpu":
                    lw.up_exps_gpu = torch.from_numpy(up_np.copy()).to(device)
                    lw.dn_exps_gpu = torch.from_numpy(dn_np.copy()).to(device)
                else:
                    lw.up_exps_np = up_np
                    lw.dn_exps_np = dn_np

            eng.phys_to_slot[phys_l] = len(eng.layers)
            eng.layers.append(lw)

        eng.n_gdp = gdp_cur
        eng.n_dsa = dsa_cur
        sync_device(device)
        print(
            f"[load] Done in {time.monotonic() - t0:.2f}s | gdp={eng.n_gdp} dsa={eng.n_dsa} "
            f"| device_mem={device_mem_gb(device):.2f} GiB",
            flush=True,
        )
        return eng, tok

    @classmethod
    def build_synthetic(
        cls,
        device: torch.device,
        seed: int = 7,
        draft_layer_ids: Optional[list[int]] = None,
    ) -> "NanoSoloSpecEngine":
        """Build a tiny 4-block synthetic Nano engine (Dense GDP + NoFFN GDP + DSA-MoE + GDP-MoE) for unit tests."""
        torch.manual_seed(seed)
        cfg = NanoConfig(
            dim=64,
            n_blocks=4,
            n_mtp_blocks=0,
            n_heads=4,
            n_kv_heads=1,
            head_dim=32,
            vocab_size=128,
            num_residuals=3,
            gdp_n_qk_heads=2,
            gdp_n_v_heads=2,
            gdp_qk_head_dim=16,
            gdp_v_head_dim=16,
            gdp_conv_k=4,
            gdp_num_householder=3,
            dsa_n_heads=2,
            dsa_head_dim=16,
            dsa_topk=16,
            n_experts=12,
            top_k=4,
            moe_latent_dim=32,
            expert_hidden_dim=64,
            eos_token_id=127,
            mask_token_id=126,
            active_layer_ids=[0, 1, 2, 3],
            draft_layer_ids=list(draft_layer_ids) if draft_layer_ids is not None else [0, 1, 2, 3],
        )
        eng = cls(cfg, device, reader=None, expert_mode="dense", use_compile=False)
        D = cfg.dim
        S = cfg.num_residuals

        def rand_bf16(*sh: int, std: float = 0.04) -> torch.Tensor:
            return (torch.randn(*sh, device=device) * std).to(torch.bfloat16)

        eng.embed_w = rand_bf16(cfg.vocab_size, D, std=0.1)
        eng.hc_head_read = torch.full((S,), 1.0 / S, device=device)
        eng.output_norm_w = torch.ones(D, device=device)
        eng.unembed_w = rand_bf16(cfg.vocab_size, D, std=0.05)

        gdp_cur = 0
        dsa_cur = 0
        for b in range(4):
            lw = NanoBlockWeights(b)
            lw.hc_attn_read = torch.full((S,), 0.3, device=device)
            lw.hc_attn_write = torch.full((S,), 0.5, device=device)
            lw.hc_attn_mix_diag = torch.full((S,), 0.9, device=device)
            lw.attn_norm = torch.ones(D, device=device)

            if b in (0, 1, 3):  # GDP
                lw.is_gdp = True
                lw.gdp_idx = gdp_cur
                gdp_cur += 1
                nh, dk, dv, Hh = cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim, cfg.gdp_num_householder
                qdim, kdim, vdim = nh * dk, Hh * nh * dk, Hh * nh * dv
                lw.w_q = rand_bf16(qdim, D)
                lw.w_k = rand_bf16(kdim, D)
                lw.w_v = rand_bf16(vdim, D)
                lw.w_o = rand_bf16(D, nh * dv)
                lw.w_alpha = rand_bf16(nh, D)
                lw.w_beta = rand_bf16(Hh * nh, D)
                lw.w_gate = rand_bf16(nh * dv, D)
                lw.ssm_conv1d = torch.randn(qdim + kdim + vdim, 4, device=device) * 0.05
                lw.ssm_a = -torch.rand(nh, device=device) - 0.1
                lw.ssm_dt_bias = torch.zeros(nh, device=device)
                lw.ssm_norm = torch.ones(nh * dv, device=device)
            else:  # b == 2: DSA
                lw.is_gdp = False
                lw.dsa_idx = dsa_cur
                dsa_cur += 1
                lw.has_dsa_indexer = True
                lw.w_q = rand_bf16(cfg.n_heads * cfg.head_dim, D)
                lw.w_k = rand_bf16(cfg.head_dim, D)
                lw.w_v = rand_bf16(cfg.head_dim, D)
                lw.w_o = rand_bf16(D, cfg.n_heads * cfg.head_dim)
                lw.idx_q_norm_w = torch.ones(D, device=device)
                lw.idx_q_norm_b = torch.zeros(D, device=device)
                lw.idx_q_b = rand_bf16(cfg.dsa_n_heads * cfg.dsa_head_dim, D)
                lw.idx_k = rand_bf16(cfg.dsa_head_dim, D)
                lw.idx_k_norm_w = torch.ones(cfg.dsa_head_dim, device=device)
                lw.idx_k_norm_b = torch.zeros(cfg.dsa_head_dim, device=device)
                lw.idx_proj = rand_bf16(cfg.dsa_n_heads, D)

            if b == 0:  # Dense FFN
                lw.has_dense_ffn = True
                lw.hc_ffn_read = torch.full((S,), 0.3, device=device)
                lw.hc_ffn_write = torch.full((S,), 0.5, device=device)
                lw.hc_ffn_mix_diag = torch.full((S,), 0.9, device=device)
                lw.ffn_norm = torch.ones(D, device=device)
                lw.ffn_up = rand_bf16(128, D)
                lw.ffn_down = rand_bf16(D, 128)
            elif b in (2, 3):  # Shortcut MoE
                lw.has_moe = True
                lw.has_shortcut_moe = True
                lw.hc_ffn_read = torch.full((S,), 0.3, device=device)
                lw.hc_ffn_write = torch.full((S,), 0.5, device=device)
                lw.hc_ffn_mix_diag = torch.full((S,), 0.9, device=device)
                lw.hc_moe_read = torch.full((S,), 0.4, device=device)
                lw.ffn_norm = torch.ones(D, device=device)
                lw.ffn_pre_exp_norm = torch.ones(D, device=device)
                lw.ffn_gate_inp = rand_bf16(cfg.n_experts, D)
                lw.ffn_exp_probs_b = torch.zeros(cfg.n_experts, device=device)
                lw.ffn_latent_down = rand_bf16(cfg.moe_latent_dim, D)
                lw.ffn_routed_norm = torch.ones(cfg.moe_latent_dim, device=device)
                lw.ffn_latent_up = rand_bf16(D, cfg.moe_latent_dim)
                lw.ffn_up_shexp = rand_bf16(cfg.expert_hidden_dim, D)
                lw.ffn_down_shexp = rand_bf16(D, cfg.expert_hidden_dim)
                lw.up_exps_dense = rand_bf16(cfg.n_experts, cfg.expert_hidden_dim, cfg.moe_latent_dim)
                lw.dn_exps_dense = rand_bf16(cfg.n_experts, cfg.moe_latent_dim, cfg.expert_hidden_dim)
            # b == 1 is NoFFN attention-only GDP!

            eng.phys_to_slot[b] = len(eng.layers)
            eng.layers.append(lw)
        eng.n_gdp = gdp_cur
        eng.n_dsa = dsa_cur
        return eng

    def _dequant_experts(self, lw: NanoBlockWeights, e_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if lw.up_exps_dense is not None and lw.dn_exps_dense is not None:
            return lw.up_exps_dense.index_select(0, e_ids), lw.dn_exps_dense.index_select(0, e_ids)
        if lw.up_exps_gpu is not None and lw.dn_exps_gpu is not None:
            up_u8 = lw.up_exps_gpu.index_select(0, e_ids)
            dn_u8 = lw.dn_exps_gpu.index_select(0, e_ids)
        else:
            assert lw.up_exps_np is not None and lw.dn_exps_np is not None
            idx_np = e_ids.detach().cpu().numpy()
            up_u8 = torch.from_numpy(np.ascontiguousarray(lw.up_exps_np[idx_np])).to(self.device, non_blocking=True)
            dn_u8 = torch.from_numpy(np.ascontiguousarray(lw.dn_exps_np[idx_np])).to(self.device, non_blocking=True)
        w_up = self.deq.dequant_mxfp4(up_u8, dtype=torch.bfloat16)
        w_dn = self.deq.dequant_mxfp4(dn_u8, dtype=torch.bfloat16)
        return w_up, w_dn

    @staticmethod
    def _linear(x: torch.Tensor, w: torch.Tensor, lora: Optional[LoraPair] = None) -> torch.Tensor:
        y = F.linear(x.to(w.dtype), w).float()
        if lora is not None:
            y = y + lora(x)
        return y

    @staticmethod
    def _wide_read_rms(
        streams: torch.Tensor,
        read_w: torch.Tensor,
        norm_w: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        # streams: [M, S, D], read_w: [S]
        mix = torch.einsum("s,msd->md", read_w.float(), streams.float())
        return rms_norm(mix, norm_w, eps)

    @staticmethod
    def _wide_write(
        streams: torch.Tensor,
        upd: torch.Tensor,
        write_w: torch.Tensor,
        mix_diag: torch.Tensor,
    ) -> torch.Tensor:
        return streams * mix_diag.view(1, -1, 1) + upd.unsqueeze(1) * write_w.view(1, -1, 1)

    def _run_gdp(
        self,
        lw: NanoBlockWeights,
        norm1: torch.Tensor,
        cache: NanoPrefixCache,
        mode: str,
        lora_layer: Optional[nn.ModuleDict],
        tree_parents: Optional[list[int]],
        commit_count: int,
        stash_gdp_out: Optional[list[Any]],
    ) -> torch.Tensor:
        c = self.cfg
        M = norm1.shape[0]
        nh = c.gdp_n_v_heads
        dk = c.gdp_qk_head_dim
        dv = c.gdp_v_head_dim
        Hh = c.gdp_num_householder
        qdim = nh * dk
        kdim = Hh * nh * dk
        vdim = Hh * nh * dv
        tot_c = qdim + kdim + vdim

        lq = lora_layer["attn_q"] if (lora_layer is not None and "attn_q" in lora_layer) else None
        lk = lora_layer["attn_k"] if (lora_layer is not None and "attn_k" in lora_layer) else None
        lv = lora_layer["attn_v"] if (lora_layer is not None and "attn_v" in lora_layer) else None
        lg = lora_layer["attn_gate"] if (lora_layer is not None and "attn_gate" in lora_layer) else None
        lo = lora_layer["attn_output"] if (lora_layer is not None and "attn_output" in lora_layer) else None

        q_raw = self._linear(norm1, lw.w_q, lq)
        k_raw = self._linear(norm1, lw.w_k, lk)
        v_raw = self._linear(norm1, lw.w_v, lv)
        dec_raw = self._linear(norm1, lw.w_alpha)  # [M, nh]
        beta_raw = self._linear(norm1, lw.w_beta)  # [M, H*nh]
        gate_raw = self._linear(norm1, lw.w_gate, lg)  # [M, nh*dv]

        gi = lw.gdp_idx
        hist = cache.gdp_conv[gi]
        if hist is None:
            hist = torch.zeros((3, tot_c), dtype=torch.float32, device=norm1.device)
        ssm0 = cache.gdp_ssm[gi]
        if ssm0 is None:
            ssm0 = torch.zeros((nh, dv, dk), dtype=torch.float32, device=norm1.device)

        qkv_cat = torch.cat([q_raw, k_raw, v_raw], dim=-1)  # [M, tot_c]
        assert lw.ssm_conv1d is not None
        cw = lw.ssm_conv1d  # [tot_c, 4]

        if tree_parents is None:
            buf = torch.cat([hist, qkv_cat], dim=0)  # [M + 3, tot_c]
            conv_y = (
                buf[0:M] * cw[:, 0]
                + buf[1 : M + 1] * cw[:, 1]
                + buf[2 : M + 2] * cw[:, 2]
                + buf[3 : M + 3] * cw[:, 3]
            )
            conv_act = F.silu(conv_y)
        else:
            ys = []
            for u in range(M):
                p1 = tree_parents[u]
                p2 = tree_parents[p1] if p1 >= 0 else -1
                p3 = tree_parents[p2] if p2 >= 0 else -1
                t_cur = qkv_cat[u]
                if p1 < 0:
                    t0, t1, t2 = hist[0], hist[1], hist[2]
                elif p2 < 0:
                    t0, t1, t2 = hist[1], hist[2], qkv_cat[p1]
                elif p3 < 0:
                    t0, t1, t2 = hist[2], qkv_cat[p2], qkv_cat[p1]
                else:
                    t0, t1, t2 = qkv_cat[p3], qkv_cat[p2], qkv_cat[p1]
                ys.append(F.silu(t0 * cw[:, 0] + t1 * cw[:, 1] + t2 * cw[:, 2] + t_cur * cw[:, 3]))
            conv_act = torch.stack(ys, dim=0)

        q_c = conv_act[:, :qdim].view(M, nh, dk)
        k_c = conv_act[:, qdim : qdim + kdim].view(M, Hh, nh, dk)
        v_c = conv_act[:, qdim + kdim :].view(M, Hh, nh, dv)

        # L2-normalize Q (* rsqrt(dk)) and K (eps = 1e-6)
        q_n = q_c * torch.rsqrt(q_c.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * (dk ** -0.5)
        k_n = k_c * torch.rsqrt(k_c.pow(2).sum(dim=-1, keepdim=True) + 1e-6)

        assert lw.ssm_a is not None
        xd = dec_raw + (lw.ssm_dt_bias.unsqueeze(0) if lw.ssm_dt_bias is not None else 0.0)
        log_g = lw.ssm_a.unsqueeze(0) * F.softplus(xd)
        if c.gdp_has_decay_min:
            log_g = log_g.clamp_min(c.gdp_decay_min)
        g_decay = torch.exp(log_g)  # [M, nh]
        beta_g = torch.sigmoid(beta_raw.view(M, Hh, nh))  # [M, H, nh]

        o_steps: list[torch.Tensor] = []
        if tree_parents is None:
            S = ssm0
            S_commit: Optional[torch.Tensor] = None
            s_history: Optional[list[torch.Tensor]] = [] if stash_gdp_out is not None else None
            for m in range(M):
                S = S * g_decay[m].view(nh, 1, 1)
                for u in range(Hh):
                    km = k_n[m, u]        # [nh, dk]
                    vm = v_c[m, u]        # [nh, dv]
                    bm = beta_g[m, u]     # [nh]
                    sk = torch.einsum("hvk,hk->hv", S, km)
                    delta = bm.unsqueeze(-1) * (vm - sk)
                    S = S + delta.unsqueeze(-1) * km.unsqueeze(1)
                om = torch.einsum("hvk,hk->hv", S, q_n[m])  # [nh, dv]
                o_steps.append(om)
                if s_history is not None:
                    s_history.append(S.detach())
                if m + 1 == commit_count:
                    S_commit = S.detach()
            if stash_gdp_out is not None:
                assert s_history is not None
                stash_gdp_out[gi] = (buf.detach(), s_history)
            if commit_count > 0 and mode == "causal":
                cache.gdp_conv[gi] = buf[commit_count : commit_count + 3].detach()
                cache.gdp_ssm[gi] = (S_commit if S_commit is not None else S).detach()
        else:
            S_nodes: list[torch.Tensor] = []
            for m in range(M):
                p = tree_parents[m]
                S_cur = (ssm0 if p < 0 else S_nodes[p]) * g_decay[m].view(nh, 1, 1)
                for u in range(Hh):
                    km = k_n[m, u]
                    vm = v_c[m, u]
                    bm = beta_g[m, u]
                    sk = torch.einsum("hvk,hk->hv", S_cur, km)
                    delta = bm.unsqueeze(-1) * (vm - sk)
                    S_cur = S_cur + delta.unsqueeze(-1) * km.unsqueeze(1)
                om = torch.einsum("hvk,hk->hv", S_cur, q_n[m])
                o_steps.append(om)
                S_nodes.append(S_cur)

        o_all = torch.stack(o_steps, dim=0)  # [M, nh, dv]
        og = o_all * F.silu(gate_raw.view(M, nh, dv))
        assert lw.ssm_norm is not None
        aout = rms_norm(og, lw.ssm_norm.view(nh, dv), c.norm_eps).reshape(M, nh * dv)
        return self._linear(aout, lw.w_o, lo)

    def _run_dsa(
        self,
        lw: NanoBlockWeights,
        norm1: torch.Tensor,
        cache: NanoPrefixCache,
        mode: str,
        lora_layer: Optional[nn.ModuleDict],
        tree_mask: Optional[torch.Tensor],
        commit_count: int,
        stash_dsa_out: Optional[list[Any]],
    ) -> torch.Tensor:
        c = self.cfg
        M = norm1.shape[0]
        nh = c.n_heads
        hd = c.head_dim

        lq = lora_layer["attn_q"] if (lora_layer is not None and "attn_q" in lora_layer) else None
        lk = lora_layer["attn_k"] if (lora_layer is not None and "attn_k" in lora_layer) else None
        lv = lora_layer["attn_v"] if (lora_layer is not None and "attn_v" in lora_layer) else None
        lo = lora_layer["attn_output"] if (lora_layer is not None and "attn_output" in lora_layer) else None

        q = self._linear(norm1, lw.w_q, lq).view(M, nh, hd)
        k_new = self._linear(norm1, lw.w_k, lk).view(M, hd)
        v_new = self._linear(norm1, lw.w_v, lv).view(M, hd)

        di = lw.dsa_idx
        k_prev = cache.dsa_k[di]
        v_prev = cache.dsa_v[di]
        P = 0 if k_prev is None else k_prev.shape[0]
        k_all = k_new if k_prev is None else torch.cat([k_prev, k_new], dim=0)  # [P+M, hd]
        v_all = v_new if v_prev is None else torch.cat([v_prev, v_new], dim=0)
        S_len = P + M

        scores = torch.einsum("mhd,sd->hms", q, k_all) * (hd ** -0.5)  # [nh, M, P+M]

        if mode == "causal":
            q_p = torch.arange(P, P + M, device=norm1.device).unsqueeze(1)
            k_p = torch.arange(S_len, device=norm1.device).unsqueeze(0)
            allowed = k_p <= q_p
        elif mode == "bidir":
            allowed = torch.ones((M, S_len), dtype=torch.bool, device=norm1.device)
        elif mode == "tree":
            assert tree_mask is not None
            pref_ok = torch.ones((M, P), dtype=torch.bool, device=norm1.device)
            allowed = torch.cat([pref_ok, tree_mask], dim=1)
        else:
            raise ValueError(f"Unknown attention mode {mode!r}")

        # Exact DSA sparse top-k indexer mask when sequence exceeds dsa_topk
        idx_k_new: Optional[torch.Tensor] = None
        if lw.has_dsa_indexer and S_len > c.dsa_topk:
            assert lw.idx_k is not None and lw.idx_k_norm_w is not None
            assert lw.idx_q_norm_w is not None and lw.idx_q_b is not None and lw.idx_proj is not None
            ik_raw = self._linear(norm1, lw.idx_k)
            idx_k_new = layer_norm(ik_raw, lw.idx_k_norm_w, lw.idx_k_norm_b, c.dsa_norm_eps)
            ik_prev = cache.dsa_idx_k[di]
            ik_all = idx_k_new if ik_prev is None else torch.cat([ik_prev, idx_k_new], dim=0)

            qn = layer_norm(norm1, lw.idx_q_norm_w, lw.idx_q_norm_b, c.dsa_norm_eps)
            iq = self._linear(qn, lw.idx_q_b).view(M, c.dsa_n_heads, c.dsa_head_dim)
            w_scale = (c.dsa_head_dim * c.dsa_n_heads) ** -0.5
            iw = self._linear(norm1, lw.idx_proj) * w_scale  # [M, 4]
            idx_dots = torch.einsum("mhd,sd->mhs", iq, ik_all)
            idx_sc = (iw.unsqueeze(-1) * F.relu(idx_dots)).sum(dim=1)  # [M, S_len]
            idx_sc = idx_sc.masked_fill(~allowed, -1e30)
            topk_ids = torch.topk(idx_sc, k=min(c.dsa_topk, S_len), dim=-1).indices
            sparse_allowed = torch.zeros_like(allowed)
            sparse_allowed.scatter_(1, topk_ids, True)
            if mode == "bidir":
                sparse_allowed[:, P:] = True
            allowed = allowed & sparse_allowed
        elif lw.has_dsa_indexer and (commit_count > 0 or stash_dsa_out is not None):
            assert lw.idx_k is not None and lw.idx_k_norm_w is not None
            ik_raw = self._linear(norm1, lw.idx_k)
            idx_k_new = layer_norm(ik_raw, lw.idx_k_norm_w, lw.idx_k_norm_b, c.dsa_norm_eps)

        scores = scores.masked_fill(~allowed.unsqueeze(0), -1e9)
        probs = F.softmax(scores, dim=-1)
        aout = torch.einsum("hms,sd->mhd", probs, v_all).reshape(M, nh * hd)
        out = self._linear(aout, lw.w_o, lo)

        if stash_dsa_out is not None:
            stash_dsa_out[di] = (
                k_new.detach(),
                v_new.detach(),
                idx_k_new.detach() if idx_k_new is not None else None,
            )
        if commit_count > 0 and mode == "causal":
            kc = k_new[:commit_count].detach()
            vc = v_new[:commit_count].detach()
            cache.dsa_k[di] = kc if cache.dsa_k[di] is None else torch.cat([cache.dsa_k[di], kc], dim=0)
            cache.dsa_v[di] = vc if cache.dsa_v[di] is None else torch.cat([cache.dsa_v[di], vc], dim=0)
            if idx_k_new is not None:
                ikc = idx_k_new[:commit_count].detach()
                cache.dsa_idx_k[di] = (
                    ikc if cache.dsa_idx_k[di] is None else torch.cat([cache.dsa_idx_k[di], ikc], dim=0)
                )
        return out

    def _moe_verifier(self, lw: NanoBlockWeights, rin: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        T = rin.shape[0]
        L = c.moe_latent_dim
        assert lw.ffn_gate_inp is not None and lw.ffn_latent_down is not None
        assert lw.ffn_routed_norm is not None and lw.ffn_latent_up is not None

        rlog = F.linear(rin.to(lw.ffn_gate_inp.dtype), lw.ffn_gate_inp).float()
        rho = torch.sigmoid(rlog)
        bias = lw.ffn_exp_probs_b.unsqueeze(0) if lw.ffn_exp_probs_b is not None else 0.0
        sel_scores = (rho if c.router_bias_in_score_space else rlog) + bias

        top_k = min(c.top_k, c.n_experts)
        top_idx = torch.topk(sel_scores, k=top_k, dim=-1).indices  # [T, K]
        top_rho = rho.gather(-1, top_idx)
        weights = (top_rho / top_rho.sum(dim=-1, keepdim=True).clamp_min(1e-12)) * c.routed_scale

        lin = self._linear(rin, lw.ffn_latent_down).to(torch.bfloat16)  # [T, L]
        uniq_e, inv = torch.unique(top_idx, return_inverse=True)
        k_u = int(uniq_e.shape[0])

        if T == 1:
            w_up, w_dn = self._dequant_experts(lw, uniq_e)
            eh = torch.einsum("l,ehl->eh", lin[0], w_up).float()
            act = clamped_relu2(eh, c.clamp_scale).to(torch.bfloat16)
            eo = torch.einsum("eh,elh->el", act, w_dn).float()
            lout = (eo.index_select(0, inv[0]) * weights[0].unsqueeze(-1)).sum(dim=0, keepdim=True)
        else:
            flat_inv = inv.reshape(-1)
            order = torch.argsort(flat_inv)
            sorted_inv = flat_inv.index_select(0, order)
            sorted_tok = torch.div(order, top_k, rounding_mode="floor")
            sorted_w = weights.reshape(-1).index_select(0, order).unsqueeze(-1)
            sorted_x = lin.index_select(0, sorted_tok)
            counts_t = torch.bincount(sorted_inv, minlength=k_u)
            counts_list = counts_t.cpu().tolist()
            starts_list = [0] * (k_u + 1)
            for i, cnt in enumerate(counts_list):
                starts_list[i + 1] = starts_list[i] + cnt

            lout = torch.zeros((T, L), dtype=torch.float32, device=rin.device)
            chunk_u = 16
            for u0 in range(0, k_u, chunk_u):
                u1 = min(u0 + chunk_u, k_u)
                s0 = starts_list[u0]
                s1 = starts_list[u1]
                if s0 == s1:
                    continue
                w_up, w_dn = self._dequant_experts(lw, uniq_e[u0:u1])
                cu = u1 - u0
                if T <= 64:
                    c_counts = counts_t[u0:u1]
                    max_m = int(c_counts.max().item())
                    c_inv = sorted_inv[s0:s1] - u0
                    c_starts = torch.cumsum(c_counts, dim=0) - c_counts
                    pos_in_bkt = torch.arange(s1 - s0, device=rin.device) - c_starts.index_select(0, c_inv)
                    x_pad = torch.zeros((cu, max_m, L), dtype=torch.bfloat16, device=rin.device)
                    x_pad[c_inv, pos_in_bkt] = sorted_x[s0:s1]
                    eh = torch.bmm(x_pad, w_up.transpose(1, 2)).float()
                    act = clamped_relu2(eh, c.clamp_scale).to(torch.bfloat16)
                    eo = torch.bmm(act, w_dn.transpose(1, 2)).float()
                    lout.index_add_(0, sorted_tok[s0:s1], eo[c_inv, pos_in_bkt] * sorted_w[s0:s1])
                else:
                    off = s0
                    for loc_i in range(cu):
                        cnt = counts_list[u0 + loc_i]
                        if cnt == 0:
                            continue
                        xs = sorted_x[off : off + cnt]
                        eh = F.linear(xs, w_up[loc_i]).float()
                        act = clamped_relu2(eh, c.clamp_scale).to(torch.bfloat16)
                        eo = F.linear(act, w_dn[loc_i]).float()
                        lout.index_add_(0, sorted_tok[off : off + cnt], eo * sorted_w[off : off + cnt])
                        off += cnt

        lout_n = rms_norm(lout, lw.ffn_routed_norm, c.norm_eps)
        return self._linear(lout_n, lw.ffn_latent_up)

    def _moe_block_shared(
        self,
        lw: NanoBlockWeights,
        rin: torch.Tensor,
        shared_k: int = 8,
        eta: float = 0.8,
    ) -> torch.Tensor:
        """Exact SoloSpec Block-Shared MoE routing over Nano's 512x10 Shortcut Latent MXFP4 MoE."""
        c = self.cfg
        B = rin.shape[0]
        ke = min(shared_k, c.n_experts)
        assert lw.ffn_gate_inp is not None and lw.ffn_latent_down is not None
        assert lw.ffn_routed_norm is not None and lw.ffn_latent_up is not None

        rlog = F.linear(rin.to(lw.ffn_gate_inp.dtype), lw.ffn_gate_inp).float()  # [B, E]
        rho = torch.sigmoid(rlog)
        bias = lw.ffn_exp_probs_b if lw.ffn_exp_probs_b is not None else torch.zeros(c.n_experts, device=rin.device)

        with torch.no_grad():
            nu = torch.zeros(B, dtype=torch.float32, device=rin.device)
            if B > 1:
                nu[1:] = torch.arange(B + 1, 2, -1, dtype=torch.float32, device=rin.device).clamp_min(1.0)
            nu_sum = nu.sum().clamp_min(1.0)
            pool_score = (nu.unsqueeze(1) * rho).sum(dim=0) / nu_sum + bias
            row_score = (rho if c.router_bias_in_score_space else rlog) + bias.unsqueeze(0)

            sel: list[int] = []
            seen: set[int] = set()

            def pick(scores_1d: torch.Tensor, row_k: int) -> None:
                if len(sel) >= ke:
                    return
                k_take = min(row_k, c.n_experts)
                cand = torch.topk(scores_1d, k=k_take).indices.tolist()
                for eid in cand:
                    if eid not in seen:
                        seen.add(eid)
                        sel.append(eid)
                        if len(sel) >= ke:
                            break

            if B > 1:
                pick(row_score[1], 2)
            pick(row_score[0], 2)
            if B > 2:
                pick(row_score[2], 1)
            if B > 3:
                pick(row_score[3], 1)
            pick(pool_score, c.n_experts)
            e_ids = torch.tensor(sel[:ke], dtype=torch.long, device=rin.device)

        rho_sel = rho.index_select(1, e_ids).clamp_min(1e-7)  # [B, Ke]
        w_pow = rho_sel.pow(eta)
        weights = (w_pow / w_pow.sum(dim=-1, keepdim=True).clamp_min(1e-12)) * c.routed_scale

        lin = self._linear(rin, lw.ffn_latent_down).to(torch.bfloat16)  # [B, L]
        w_up, w_dn = self._dequant_experts(lw, e_ids)  # [Ke, He, L], [Ke, L, He]
        eh = torch.einsum("bl,ehl->beh", lin, w_up).float()
        act = clamped_relu2(eh, c.clamp_scale).to(torch.bfloat16)
        eo = torch.einsum("beh,elh->bel", act, w_dn).float()
        lout = (eo * weights.unsqueeze(-1)).sum(dim=1)  # [B, L]
        lout_n = rms_norm(lout, lw.ffn_routed_norm, c.norm_eps)
        return self._linear(lout_n, lw.ffn_latent_up)

    def _run_layer(
        self,
        layer_slot: int,
        streams: torch.Tensor,
        cache: NanoPrefixCache,
        mode: str,
        lora_layer: Optional[nn.ModuleDict] = None,
        shared_experts: int = 8,
        shared_eta: float = 0.8,
        tree_parents: Optional[list[int]] = None,
        tree_mask: Optional[torch.Tensor] = None,
        commit_count: int = 0,
        stash_gdp: Optional[list[Any]] = None,
        stash_dsa: Optional[list[Any]] = None,
    ) -> torch.Tensor:
        c = self.cfg
        lw = self.layers[layer_slot]

        norm1 = self._wide_read_rms(streams, lw.hc_attn_read, lw.attn_norm, c.norm_eps)
        norm2: Optional[torch.Tensor] = None
        if lw.has_moe and lw.has_shortcut_moe and lw.hc_moe_read is not None and lw.ffn_pre_exp_norm is not None:
            norm2 = self._wide_read_rms(streams, lw.hc_moe_read, lw.ffn_pre_exp_norm, c.norm_eps)

        if lw.is_gdp:
            attn_upd = self._run_gdp(
                lw, norm1, cache, mode=mode, lora_layer=lora_layer,
                tree_parents=tree_parents, commit_count=commit_count, stash_gdp_out=stash_gdp,
            )
        else:
            attn_upd = self._run_dsa(
                lw, norm1, cache, mode=mode, lora_layer=lora_layer,
                tree_mask=tree_mask, commit_count=commit_count, stash_dsa_out=stash_dsa,
            )

        streams = self._wide_write(streams, attn_upd, lw.hc_attn_write, lw.hc_attn_mix_diag)

        if lw.has_dense_ffn or lw.has_moe:
            assert lw.hc_ffn_read is not None and lw.ffn_norm is not None
            assert lw.hc_ffn_write is not None and lw.hc_ffn_mix_diag is not None
            fn = self._wide_read_rms(streams, lw.hc_ffn_read, lw.ffn_norm, c.norm_eps)
            if lw.has_dense_ffn:
                assert lw.ffn_up is not None and lw.ffn_down is not None
                fh = clamped_relu2(self._linear(fn, lw.ffn_up), c.clamp_scale)
                ffn_upd = self._linear(fh, lw.ffn_down)
            else:
                assert lw.ffn_up_shexp is not None and lw.ffn_down_shexp is not None
                sh = clamped_relu2(self._linear(fn, lw.ffn_up_shexp), c.clamp_scale)
                shexp_upd = self._linear(sh, lw.ffn_down_shexp)
                rin = norm2 if norm2 is not None else fn
                if mode == "bidir" and shared_experts > 0:
                    routed_upd = self._moe_block_shared(lw, rin, shared_k=shared_experts, eta=shared_eta)
                else:
                    routed_upd = self._moe_verifier(lw, rin)
                ffn_upd = shexp_upd + routed_upd
            streams = self._wide_write(streams, ffn_upd, lw.hc_ffn_write, lw.hc_ffn_mix_diag)

        return streams

    @torch.no_grad()
    def commit_stashed(
        self,
        cache: NanoPrefixCache,
        stash_gdp: list[Any],
        stash_dsa: list[Any],
        commit_count: int,
    ) -> None:
        if commit_count <= 0:
            return
        for gi, item in enumerate(stash_gdp):
            if item is None:
                continue
            buf, s_hist = item
            cache.gdp_conv[gi] = buf[commit_count : commit_count + 3].detach()
            if isinstance(s_hist, list):
                idx = min(commit_count - 1, len(s_hist) - 1)
                cache.gdp_ssm[gi] = s_hist[idx].detach()
            else:
                cache.gdp_ssm[gi] = s_hist.detach()
        for di, item in enumerate(stash_dsa):
            if item is None:
                continue
            k_new, v_new, ik_new = item
            kc = k_new[:commit_count].detach()
            vc = v_new[:commit_count].detach()
            cache.dsa_k[di] = kc if cache.dsa_k[di] is None else torch.cat([cache.dsa_k[di], kc], dim=0)
            cache.dsa_v[di] = vc if cache.dsa_v[di] is None else torch.cat([cache.dsa_v[di], vc], dim=0)
            if ik_new is not None:
                ikc = ik_new[:commit_count].detach()
                cache.dsa_idx_k[di] = (
                    ikc if cache.dsa_idx_k[di] is None else torch.cat([cache.dsa_idx_k[di], ikc], dim=0)
                )
        cache.seq_len += commit_count

    @torch.no_grad()
    def verifier_forward(
        self,
        token_ids: torch.Tensor,
        cache: NanoPrefixCache,
        commit_count: int = 0,
        return_last_only: bool = False,
        stash_gdp: Optional[list[Any]] = None,
        stash_dsa: Optional[list[Any]] = None,
    ) -> torch.Tensor:
        c = self.cfg
        emb = self.embed_w.index_select(0, token_ids).float()
        streams = emb.unsqueeze(1).expand(-1, c.num_residuals, -1).contiguous()
        for li in range(len(self.layers)):
            streams = self._run_layer(
                li, streams, cache, mode="causal",
                commit_count=commit_count, stash_gdp=stash_gdp, stash_dsa=stash_dsa,
            )
        if commit_count > 0:
            cache.seq_len += commit_count
        if return_last_only:
            streams = streams[-1:]
        h_norm = self._wide_read_rms(streams, self.hc_head_read, self.output_norm_w, c.norm_eps)
        return F.linear(h_norm.to(self.unembed_w.dtype), self.unembed_w).float()

    @torch.no_grad()
    def verifier_tree_forward(
        self,
        tree_tokens: list[int],
        tree_parents: list[int],
        tree_mask: torch.Tensor,
        cache: NanoPrefixCache,
    ) -> torch.Tensor:
        c = self.cfg
        tok_t = torch.tensor(tree_tokens, dtype=torch.long, device=self.device)
        emb = self.embed_w.index_select(0, tok_t).float()
        streams = emb.unsqueeze(1).expand(-1, c.num_residuals, -1).contiguous()
        for li in range(len(self.layers)):
            streams = self._run_layer(
                li, streams, cache, mode="tree",
                tree_parents=tree_parents, tree_mask=tree_mask, commit_count=0,
            )
        h_norm = self._wide_read_rms(streams, self.hc_head_read, self.output_norm_w, c.norm_eps)
        return F.linear(h_norm.to(self.unembed_w.dtype), self.unembed_w).float()

    @torch.no_grad()
    def build_draft_canvas(
        self,
        pending_tok: int,
        block_size: int,
        mask_token_id: int,
        prev_v_logits: Optional[torch.Tensor],
        prev_accepted: int,
        carry_top_k: int = 8,
    ) -> torch.Tensor:
        D = self.cfg.dim
        canvas = self.embed_w[mask_token_id].float().unsqueeze(0).repeat(block_size, 1)
        canvas[0] = self.embed_w[pending_tok].float()
        if prev_v_logits is not None and carry_top_k > 0:
            n_prev = prev_v_logits.shape[0]
            start_j = prev_accepted + 1
            for r in range(1, block_size):
                src_j = start_j + (r - 1)
                if src_j >= n_prev:
                    break
                row_lg = prev_v_logits[src_j].float()
                k_eff = min(carry_top_k, row_lg.shape[-1])
                top_v, top_id = torch.topk(row_lg, k=k_eff)
                probs = F.softmax(top_v, dim=-1)
                e_sub = self.embed_w.index_select(0, top_id).float()
                canvas[r] = (probs.unsqueeze(-1) * e_sub).sum(dim=0)
        return canvas.view(block_size, D)

    def draft_forward(
        self,
        block_embeds: torch.Tensor,
        cache: NanoPrefixCache,
        adapter: NanoSoloSpecAdapter,
        shared_experts: int = 8,
        shared_eta: float = 0.8,
        use_checkpoint: bool = True,
        return_hidden: bool = False,
        draft_layer_ids: Optional[list[int]] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        streams = block_embeds.unsqueeze(1).expand(-1, c.num_residuals, -1).contiguous()
        schedule = draft_layer_ids if draft_layer_ids is not None else c.draft_layer_ids
        for phys_l in schedule:
            li = self.phys_to_slot[phys_l]
            lora_l = adapter.layer_for_phys(phys_l)
            if use_checkpoint and torch.is_grad_enabled():
                def layer_fn(s_in: torch.Tensor, _li: int = li, _ll: nn.ModuleDict = lora_l) -> torch.Tensor:
                    return self._run_layer(
                        _li, s_in, cache, mode="bidir",
                        lora_layer=_ll, shared_experts=shared_experts, shared_eta=shared_eta,
                        commit_count=0,
                    )
                streams = grad_checkpoint(layer_fn, streams, use_reentrant=False)
            else:
                streams = self._run_layer(
                    li, streams, cache, mode="bidir",
                    lora_layer=lora_l, shared_experts=shared_experts, shared_eta=shared_eta,
                    commit_count=0,
                )
        h_norm = self._wide_read_rms(streams, self.hc_head_read, self.output_norm_w, c.norm_eps)
        logits = F.linear(h_norm.to(self.unembed_w.dtype), self.unembed_w).float()
        if return_hidden:
            return logits, h_norm
        return logits


# ---------------------------------------------------------------------------
# 6. SoloSpec EL + CE Loss, Tree Builder & Held-Out Evaluator
# ---------------------------------------------------------------------------

def solospec_el_ce_loss(
    q_logits: torch.Tensor,
    p_logits: torch.Tensor,
    n_active: int,
    lambda_tv: float = 2.7,
    lambda_ce: float = 0.3,
    gamma: float = 0.043,
) -> tuple[torch.Tensor, float, float]:
    """L = lambda_tv * (1 - mean_j prod_{i<=j} (1 - TV(p_i, q_i))) + lambda_ce * sum_j exp(-gamma*j) CE(p_j, q_j)."""
    qa = q_logits[:n_active].float()
    pa = p_logits[:n_active].detach().float()

    p_probs = F.softmax(pa, dim=-1)
    q_log_probs = F.log_softmax(qa, dim=-1)
    q_probs = q_log_probs.exp()

    tv = 0.5 * (p_probs - q_probs).abs().sum(dim=-1)
    acc = (1.0 - tv).clamp(0.0, 1.0)
    cum_acc = torch.cumprod(acc, dim=0)
    loss_el = 1.0 - cum_acc.mean()

    targets = pa.argmax(dim=-1)
    ce_pos = -q_log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    decay = torch.exp(-gamma * torch.arange(n_active, device=qa.device, dtype=torch.float32))
    loss_ce = (decay * ce_pos).sum()

    total = lambda_tv * loss_el + lambda_ce * loss_ce
    return total, float(loss_el.item()), float(loss_ce.item())


@torch.no_grad()
def build_marginal_tree(
    pending_tok: int,
    q_logits: torch.Tensor,
    verify_nodes: int = 8,
    top_k_per_pos: int = 6,
) -> tuple[list[int], list[int], list[int], torch.Tensor]:
    B = q_logits.shape[0]
    step_top_lp: list[list[float]] = []
    step_top_id: list[list[int]] = []
    for d in range(B - 1):
        lp = F.log_softmax(q_logits[d].float(), dim=-1)
        kv = min(top_k_per_pos, lp.shape[-1])
        vals, ids = torch.topk(lp, k=kv)
        step_top_lp.append(vals.cpu().tolist())
        step_top_id.append(ids.cpu().tolist())

    tokens = [pending_tok]
    parents = [-1]
    depths = [0]
    cum_lp = [0.0]
    pq: list[tuple[float, int, int, int]] = []

    def push_children(u: int) -> None:
        d = depths[u]
        if d >= len(step_top_id):
            return
        for tid, lp in zip(step_top_id[d], step_top_lp[d]):
            heapq.heappush(pq, (-(cum_lp[u] + lp), d + 1, u, tid))

    push_children(0)
    while len(tokens) < verify_nodes and pq:
        neg_sc, dep, par, tid = heapq.heappop(pq)
        u = len(tokens)
        tokens.append(tid)
        parents.append(par)
        depths.append(dep)
        cum_lp.append(-neg_sc)
        push_children(u)

    N = len(tokens)
    mask = torch.zeros((N, N), dtype=torch.bool, device=q_logits.device)
    for u in range(N):
        cur = u
        while cur >= 0:
            mask[u, cur] = True
            cur = parents[cur]
    return tokens, parents, depths, mask


@torch.no_grad()
def evaluate_heldout_al(
    engine: NanoSoloSpecEngine,
    adapter: NanoSoloSpecAdapter,
    val_records: list[dict[str, Any]],
    block_size: int = 8,
    verify_nodes: int = 6,
    mask_token_id: int = 38,
    carry_top_k: int = 8,
    shared_experts: int = 8,
    shared_eta: float = 0.8,
    max_val_prompts: int = 12,
    max_blocks_per_prompt: int = 4,
    prefilled_val: Optional[list[dict[str, Any]]] = None,
) -> dict[str, float]:
    adapter.eval()
    chain_lens: list[int] = []
    tree6_lens: list[int] = []
    tree8_lens: list[int] = []
    depth_hits = [0, 0, 0, 0]
    tree_max_n = max(verify_nodes, 8)

    def _walk_tree_prefix(
        t_toks: list[int], t_pars: list[int], tv_lg: torch.Tensor, n_limit: int,
    ) -> tuple[list[int], int]:
        lim = min(n_limit, len(t_toks))
        cur = 0
        path = [0]
        while True:
            nxt_tok = int(tv_lg[cur].argmax().item())
            child = -1
            for u in range(cur + 1, lim):
                if t_pars[u] == cur and t_toks[u] == nxt_tok:
                    child = u
                    break
            if child >= 0:
                path.append(child)
                cur = child
            else:
                break
        return [t_toks[u] for u in path], int(tv_lg[cur].argmax().item())

    for idx, rec in enumerate(val_records[:max_val_prompts]):
        if prefilled_val is not None and idx < len(prefilled_val):
            cache = prefilled_val[idx]["cache"].clone_to(engine.device)
            pending = int(prefilled_val[idx]["pending0"])
        else:
            p_ids = rec["prompt_ids"]
            cache = NanoPrefixCache(engine.n_gdp, engine.n_dsa)
            pt = torch.tensor(p_ids, dtype=torch.long, device=engine.device)
            lg0 = engine.verifier_forward(pt, cache, commit_count=len(p_ids), return_last_only=True)
            pending = int(lg0[0].argmax().item())
        prev_v_lg: Optional[torch.Tensor] = None
        prev_a = 0

        for _ in range(max_blocks_per_prompt):
            if pending == engine.cfg.eos_token_id:
                break
            canvas = engine.build_draft_canvas(pending, block_size, mask_token_id, prev_v_lg, prev_a, carry_top_k)
            q_lg = engine.draft_forward(
                canvas, cache, adapter, shared_experts=shared_experts,
                shared_eta=shared_eta, use_checkpoint=False,
            )
            draft_chain = [pending] + [int(q_lg[d].argmax().item()) for d in range(block_size - 1)]
            stash_gdp: list[Any] = [None] * engine.n_gdp
            stash_dsa: list[Any] = [None] * engine.n_dsa
            v_lg = engine.verifier_forward(
                torch.tensor(draft_chain, dtype=torch.long, device=engine.device),
                cache, commit_count=0, stash_gdp=stash_gdp, stash_dsa=stash_dsa,
            )
            acc_chain = 0
            for j in range(len(draft_chain) - 1):
                if int(v_lg[j].argmax().item()) == draft_chain[j + 1]:
                    acc_chain += 1
                else:
                    break
            chain_lens.append(acc_chain + 1)
            for dd in range(min(acc_chain, 4)):
                depth_hits[dd] += 1

            t_toks, t_pars, _, t_mask = build_marginal_tree(pending, q_lg, verify_nodes=tree_max_n)
            tv_lg = engine.verifier_tree_forward(t_toks, t_pars, t_mask, cache)
            p6, next6 = _walk_tree_prefix(t_toks, t_pars, tv_lg, min(6, len(t_toks)))
            p8, next8 = _walk_tree_prefix(t_toks, t_pars, tv_lg, min(8, len(t_toks)))
            tree6_lens.append(len(p6))
            tree8_lens.append(len(p8))

            accept_seq, next_tok = (p6, next6) if verify_nodes <= 6 else (p8, next8)
            if len(accept_seq) <= len(draft_chain) and accept_seq == draft_chain[: len(accept_seq)]:
                engine.commit_stashed(cache, stash_gdp, stash_dsa, len(accept_seq))
            else:
                engine.verifier_forward(
                    torch.tensor(accept_seq, dtype=torch.long, device=engine.device),
                    cache, commit_count=len(accept_seq),
                )
            del stash_gdp, stash_dsa
            pending = next_tok
            prev_v_lg = v_lg
            prev_a = acc_chain

        del cache

    adapter.train()
    n_blk = max(len(chain_lens), 1)
    return {
        "chain_al": float(np.mean(chain_lens)) if chain_lens else 1.0,
        "tree6_al": float(np.mean(tree6_lens)) if tree6_lens else 1.0,
        "tree8_al": float(np.mean(tree8_lens)) if tree8_lens else 1.0,
        "chain_surv": [round(100.0 * h / n_blk, 1) for h in depth_hits],
        "n_blocks": len(chain_lens),
    }


def save_adapter_checkpoint(
    out_dir: Path,
    adapter: NanoSoloSpecAdapter,
    cfg: NanoConfig,
    args: argparse.Namespace,
    metrics: dict[str, Any],
) -> None:
    from safetensors.torch import save_file as safetensors_save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    safetensors_save_file(adapter.export_peft_state_dict(), str(out_dir / "adapter_model.safetensors"))

    base_name = Path(args.gguf).name if getattr(args, "gguf", None) else "NemoChonk-Nano-95B-A7B-Preview-MXFP4-MTP.gguf"
    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_name,
        "r": adapter.rank,
        "lora_alpha": int(adapter.alpha),
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "target_modules": list(ALL_LORA_PROJECTIONS),
        "inference_mode": True,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\n")

    solospec_cfg = {
        "architecture": "nemochonk",
        "base_model": base_name,
        "block_size": args.block_size,
        "verify_nodes": args.verify_nodes,
        "mask_token_id": cfg.mask_token_id,
        "carry_top_k": args.carry_top_k,
        "draft_shared_experts": args.shared_experts,
        "draft_shared_eta": args.shared_eta,
        "draft_single_loop": False,
        "draft_layer_ids": list(cfg.draft_layer_ids),
        "bidir_rel_bias_mode": "zero",
        "lora_rank": adapter.rank,
        "lora_alpha": int(adapter.alpha),
        "lora_projections": list(ALL_LORA_PROJECTIONS),
        "lora_params": adapter.total_params(),
        "num_layers": cfg.n_blocks,
        "metrics": metrics,
    }
    (out_dir / "solospec_config.json").write_text(json.dumps(solospec_cfg, indent=2) + "\n")
    print(
        f"[save] Exported Nano SoloSpec adapter -> {out_dir} "
        f"(params={adapter.total_params():,}, draft_layers={len(cfg.draft_layer_ids)}, mask_id={cfg.mask_token_id})",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 7. Synthetic & Real-GGUF Smoke Tests + Live Parity Check
# ---------------------------------------------------------------------------

def run_synthetic_smoke_test(device: torch.device) -> None:
    print(f"=== Nano SoloSpec Synthetic Smoke Test (device={device}) ===", flush=True)
    self_test_dequant(device)
    eng = NanoSoloSpecEngine.build_synthetic(device)
    adapter = NanoSoloSpecAdapter(eng, rank=8, alpha=16.0).to(device)

    prompt = torch.tensor([1, 5, 9, 13, 17, 21], dtype=torch.long, device=device)
    cache_full = NanoPrefixCache(eng.n_gdp, eng.n_dsa)
    lg_full = eng.verifier_forward(prompt, cache_full, commit_count=len(prompt))

    cache_inc = NanoPrefixCache(eng.n_gdp, eng.n_dsa)
    _ = eng.verifier_forward(prompt[:4], cache_inc, commit_count=4)
    lg_tail = eng.verifier_forward(prompt[4:], cache_inc, commit_count=2)
    kv_parity_err = float((lg_full[4:] - lg_tail).abs().max().item())
    assert kv_parity_err < 2e-2, f"Incremental GDP/DSA parity failed: max_err={kv_parity_err}"

    # Verify partial stash commit (GDP + DSA rollback before rejected draft tokens)
    cache_dir = NanoPrefixCache(eng.n_gdp, eng.n_dsa)
    cache_stash = NanoPrefixCache(eng.n_gdp, eng.n_dsa)
    _ = eng.verifier_forward(prompt[:2], cache_dir, commit_count=2)
    _ = eng.verifier_forward(prompt[:2], cache_stash, commit_count=2)
    _ = eng.verifier_forward(prompt[2:4], cache_dir, commit_count=2)
    sg_test: list[Any] = [None] * eng.n_gdp
    sd_test: list[Any] = [None] * eng.n_dsa
    spec_blk = torch.cat([prompt[2:4], torch.tensor([99, 100, 101, 102], dtype=torch.long, device=device)])
    _ = eng.verifier_forward(spec_blk, cache_stash, commit_count=0, stash_gdp=sg_test, stash_dsa=sd_test)
    eng.commit_stashed(cache_stash, sg_test, sd_test, commit_count=2)
    lg_dir_next = eng.verifier_forward(prompt[4:], cache_dir, commit_count=0)
    lg_stash_next = eng.verifier_forward(prompt[4:], cache_stash, commit_count=0)
    stash_err = float((lg_dir_next - lg_stash_next).abs().max().item())
    assert stash_err < 1e-4, f"Partial stash commit GDP/DSA parity failed: max_err={stash_err}"

    chain_toks = [25, 30, 35, 40]
    chain_pars = [-1, 0, 1, 2]
    chain_mask = torch.tril(torch.ones((4, 4), dtype=torch.bool, device=device))
    lg_lin = eng.verifier_forward(
        torch.tensor(chain_toks, dtype=torch.long, device=device),
        cache_inc.clone_detached(), commit_count=0,
    )
    lg_tree = eng.verifier_tree_forward(chain_toks, chain_pars, chain_mask, cache_inc.clone_detached())
    tree_err = float((lg_lin - lg_tree).abs().max().item())
    assert tree_err < 1e-4, f"Tree vs causal chain parity failed: max_err={tree_err}"

    canvas = eng.build_draft_canvas(25, block_size=8, mask_token_id=eng.cfg.mask_token_id, prev_v_logits=lg_lin, prev_accepted=1, carry_top_k=4)
    q_lg = eng.draft_forward(canvas, cache_inc, adapter, shared_experts=4, shared_eta=0.8, use_checkpoint=True)
    v_target = eng.verifier_forward(
        torch.tensor([25, 30, 35, 40, 45, 50, 55, 60], dtype=torch.long, device=device),
        cache_inc.clone_detached(), commit_count=0,
    )
    loss, el, ce = solospec_el_ce_loss(q_lg, v_target, n_active=4)
    loss.backward()

    nonzero_b = 0
    total_sites = 0
    for lmod in adapter.layers:
        for _proj, pair in lmod.items():
            assert isinstance(pair, LoraPair)
            total_sites += 1
            assert pair.lora_B.grad is not None and torch.isfinite(pair.lora_B.grad).all()
            if float(pair.lora_B.grad.abs().max().item()) > 0.0:
                nonzero_b += 1
    assert nonzero_b == total_sites, f"Expected gradients on all {total_sites} LoRA sites, got {nonzero_b}"

    peft_sd = adapter.export_peft_state_dict()
    assert adapter.load_peft_state_dict(peft_sd) == total_sites
    print(
        f"[smoke OK] kv_parity={kv_parity_err:.2e} | tree_parity={tree_err:.2e} "
        f"| loss={loss.item():.4f} (el={el:.4f}, ce={ce:.4f}) | nonzero_lora_grads={nonzero_b}/{total_sites}",
        flush=True,
    )


def run_gguf_subset_smoke_test(gguf_path: Path, device: torch.device) -> None:
    """Load 2 real Nano layers (blk.0 Dense GDP + blk.3 DSA+MoE) from GGUF and verify fwd+bwd."""
    print(f"=== Nano Real GGUF 2-Layer Smoke Test (blk.0 GDP + blk.3 DSA+MoE on {device}) ===", flush=True)
    eng, _ = NanoSoloSpecEngine.from_gguf(gguf_path, device, expert_mode="mmap", layer_subset=[0, 3], use_compile=False)
    adapter = NanoSoloSpecAdapter(eng, rank=8, alpha=16.0).to(device)
    cache = NanoPrefixCache(eng.n_gdp, eng.n_dsa)
    prompt = torch.tensor([1, 3, 100, 200, 4], dtype=torch.long, device=device)
    lg_p = eng.verifier_forward(prompt, cache, commit_count=len(prompt))
    assert torch.isfinite(lg_p).all(), "Non-finite verifier logits on real Nano GGUF!"

    canvas = eng.build_draft_canvas(int(lg_p[-1].argmax().item()), 8, eng.cfg.mask_token_id, None, 0, 8)
    q_lg = eng.draft_forward(canvas, cache, adapter, shared_experts=8, shared_eta=0.8, use_checkpoint=True)
    assert torch.isfinite(q_lg).all(), "Non-finite draft logits on real Nano GGUF!"

    v_blk = eng.verifier_forward(
        torch.tensor([int(lg_p[-1].argmax().item())] + [500, 501, 502, 503, 504, 505, 506], dtype=torch.long, device=device),
        cache.clone_detached(), commit_count=0,
    )
    loss, el, ce = solospec_el_ce_loss(q_lg, v_blk, n_active=4)
    loss.backward()
    nz = sum(
        1
        for lmod in adapter.layers
        for pair in lmod.values()
        if isinstance(pair, LoraPair)
        and pair.lora_B.grad is not None
        and torch.isfinite(pair.lora_B.grad).all()
        and float(pair.lora_B.grad.abs().max().item()) > 0.0
    )
    tot = sum(len(lmod) for lmod in adapter.layers)
    assert nz == tot, f"Missing grads: {nz}/{tot}"
    print(
        f"[gguf-smoke OK] 2 real Nano layers (GDP+Dense & DSA+MXFP4-MoE) "
        f"| loss={loss.item():.4f} (el={el:.4f}, ce={ce:.4f}) | nonzero_grads={nz}/{tot} | mem={device_mem_gb(device):.2f} GiB",
        flush=True,
    )


@torch.no_grad()
def run_live_parity_check(
    engine: NanoSoloSpecEngine,
    tok: NanoGgufTokenizer,
    parity_url: str,
    model_name: str = "mistral5-nano",
) -> None:
    """Compare greedy 16-token generation of our GGUF engine against live Nano serve."""
    prompt = "Return the first 8 Fibonacci numbers separated by spaces."
    payload = json.dumps({
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 24,
        "temperature": 0.0,
        "reasoning_effort": "low",
    }).encode("utf-8")
    req = urllib.request.Request(
        parity_url.rstrip("/") + "/v1/chat/completions",
        data=payload, headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    msg = res["choices"][0]["message"]
    srv_rc = msg.get("reasoning_content") or ""
    srv_content = msg.get("content") or ""
    srv_full = (f"[THINK]{srv_rc}[/THINK]" if srv_rc else "") + srv_content

    prompt_text = f'[MODEL_SETTINGS]{{"reasoning_effort": "low"}}[/MODEL_SETTINGS][INST]{prompt}[/INST]'
    p_ids = tok.encode(prompt_text, add_bos=True)
    cache = NanoPrefixCache(engine.n_gdp, engine.n_dsa)
    lg = engine.verifier_forward(
        torch.tensor(p_ids, dtype=torch.long, device=engine.device),
        cache, commit_count=len(p_ids), return_last_only=True,
    )
    gen_ids: list[int] = []
    cur = int(lg[0].argmax().item())
    for _ in range(24):
        gen_ids.append(cur)
        if cur == engine.cfg.eos_token_id:
            break
        lg = engine.verifier_forward(
            torch.tensor([cur], dtype=torch.long, device=engine.device),
            cache, commit_count=1, return_last_only=True,
        )
        cur = int(lg[0].argmax().item())
    local_text = tok.decode(gen_ids, skip_special_tokens=False)
    srv_ids = tok.encode(srv_full, add_bos=False)
    n_cmp = min(len(srv_ids), len(gen_ids))
    n_match = sum(1 for a, b in zip(srv_ids[:n_cmp], gen_ids[:n_cmp]) if a == b)
    print(f"[parity] live_serve : {srv_full!r}", flush=True)
    print(f"[parity] gguf_engine: {local_text!r}", flush=True)
    print(f"[parity] token_match: {n_match}/{n_cmp} | prompt_toks={len(p_ids)} (srv={res.get('usage', {}).get('prompt_tokens')})", flush=True)


def parse_draft_layers(spec: str, n_blocks: int = 40) -> Optional[list[int]]:
    s = spec.strip().lower()
    if not s or s == "all":
        return None
    if s == "strided20":
        return [i for i in DEFAULT_STRIDED_20L if i < n_blocks]
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


# ---------------------------------------------------------------------------
# 8. Online SoloSpec Training Loop
# ---------------------------------------------------------------------------

def run_training(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    draft_layers = parse_draft_layers(args.draft_layers)
    engine, tok = NanoSoloSpecEngine.from_gguf(
        args.gguf, device, expert_mode=args.expert_mode,
        draft_layer_ids=draft_layers,
        mask_token_id=args.mask_token_id,
        use_compile=(not args.no_compile and device.type == "cuda"),
        load_vocab=True,
    )
    assert tok is not None

    if args.parity_url:
        run_live_parity_check(engine, tok, args.parity_url, model_name=args.parity_model)
        if args.parity_only:
            return

    train_records = load_or_tokenize_jsonl(
        Path(args.rollouts), Path(args.rollouts).with_suffix(".tok.jsonl"), tok,
    )
    val_records = load_or_tokenize_jsonl(
        Path(args.val_prompts), Path(args.val_prompts).with_suffix(".tok.jsonl"), tok,
    )

    adapter = NanoSoloSpecAdapter(engine, rank=args.rank, alpha=args.alpha).to(device)
    if args.resume:
        from safetensors import safe_open
        sd = {}
        with safe_open(str(Path(args.resume) / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)
        n_ld = adapter.load_peft_state_dict(sd)
        print(f"[train] Resumed {n_ld} LoRA sites from {args.resume}", flush=True)

    print(
        f"[train] Nano SoloSpec LoRA r={args.rank} alpha={args.alpha:.0f} "
        f"draft_layers={len(engine.cfg.draft_layer_ids)}/{engine.cfg.n_blocks} "
        f"params={adapter.total_params():,} | mem={device_mem_gb(device):.2f}/{device_driver_mem_gb(device):.2f} GiB",
        flush=True,
    )

    out_root = Path(args.out_dir)
    best_dir = out_root / "adapter"
    log_path = out_root / "train_metrics.jsonl"
    out_root.mkdir(parents=True, exist_ok=True)

    val_cache_file = out_root / f"val_prefill_n{args.val_prompts_n}.pt"
    if val_cache_file.exists():
        t_vpf = time.monotonic()
        prefilled_val = torch.load(str(val_cache_file), map_location="cpu", weights_only=False)
        print(f"[val-prefill] Loaded {len(prefilled_val)} cached val prefixes in {time.monotonic()-t_vpf:.1f}s", flush=True)
    else:
        prefilled_val = []
        t_vpf = time.monotonic()
        with torch.no_grad():
            for rec in val_records[: args.val_prompts_n]:
                p_ids = rec["prompt_ids"]
                c_dev = NanoPrefixCache(engine.n_gdp, engine.n_dsa)
                lg0 = engine.verifier_forward(
                    torch.tensor(p_ids, dtype=torch.long, device=device),
                    c_dev, commit_count=len(p_ids), return_last_only=True,
                )
                prefilled_val.append({
                    "cache": c_dev.clone_to(torch.device("cpu")),
                    "pending0": int(lg0[0].argmax().item()),
                })
                del c_dev
            empty_device_cache(device)
        torch.save(prefilled_val, str(val_cache_file))
        print(f"[val-prefill] Cached {len(prefilled_val)} val prefixes -> {val_cache_file} in {time.monotonic()-t_vpf:.1f}s", flush=True)

    if args.eval_only:
        ev = evaluate_heldout_al(
            engine, adapter, val_records,
            block_size=args.block_size, verify_nodes=args.verify_nodes,
            mask_token_id=engine.cfg.mask_token_id, carry_top_k=args.carry_top_k,
            shared_experts=args.shared_experts, shared_eta=args.shared_eta,
            max_val_prompts=args.val_prompts_n, max_blocks_per_prompt=args.val_blocks,
            prefilled_val=prefilled_val,
        )
        print(json.dumps(ev, indent=2), flush=True)
        return

    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay,
    )

    def lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * float(step + 1) / float(max(args.warmup_steps, 1))
        prog = min(1.0, float(step - args.warmup_steps) / float(max(args.total_opt_steps - args.warmup_steps, 1)))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    base_val = evaluate_heldout_al(
        engine, adapter, val_records,
        block_size=args.block_size, verify_nodes=args.verify_nodes,
        mask_token_id=engine.cfg.mask_token_id, carry_top_k=args.carry_top_k,
        shared_experts=args.shared_experts, shared_eta=args.shared_eta,
        max_val_prompts=args.val_prompts_n, max_blocks_per_prompt=args.val_blocks,
        prefilled_val=prefilled_val,
    )
    print(
        f"[eval] opt_step=0 (baseline) | val_chain_AL={base_val['chain_al']:.3f} "
        f"(surv={base_val.get('chain_surv')}) | tree6={base_val['tree6_al']:.3f} "
        f"| tree8={base_val['tree8_al']:.3f} (n_blk={base_val['n_blocks']})",
        flush=True,
    )
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(json.dumps({"opt_step": 0, "event": "eval", **base_val}) + "\n")
    best_tree_al = base_val[args.select_metric]
    best_tie_al = base_val["tree8_al"]
    save_adapter_checkpoint(best_dir, adapter, engine.cfg, args, {"opt_step": 0, **base_val})

    opt_step = 0
    block_step = 0
    accum_count = 0
    r_loss = r_el = r_ce = r_al = 0.0
    r_n = 0
    t_log = time.monotonic()

    optimizer.zero_grad(set_to_none=True)
    order = list(range(len(train_records)))
    random.shuffle(order)
    ptr = 0
    block_widths = [int(x) for x in args.block_widths.split(",") if x.strip()] if args.block_widths else [args.block_size]

    while opt_step < args.total_opt_steps:
        if ptr >= len(order):
            random.shuffle(order)
            ptr = 0
        rec = train_records[order[ptr]]
        ptr += 1

        p_ids = list(rec["prompt_ids"])
        c_ids = list(rec.get("completion_ids", []))
        if len(c_ids) > 48 and random.random() < 0.65:
            cut = random.randint(0, min(len(c_ids) - 32, 220))
            seed_ids = p_ids + c_ids[:cut]
        else:
            seed_ids = p_ids

        cache = NanoPrefixCache(engine.n_gdp, engine.n_dsa)
        with torch.no_grad():
            lg0 = engine.verifier_forward(
                torch.tensor(seed_ids, dtype=torch.long, device=device),
                cache, commit_count=len(seed_ids), return_last_only=True,
            )
            pending = int(lg0[0].argmax().item())

        prev_v_lg: Optional[torch.Tensor] = None
        prev_a = 0

        for _ in range(args.blocks_per_prompt):
            if opt_step >= args.total_opt_steps:
                break
            cur_b = random.choice(block_widths)
            if pending == engine.cfg.eos_token_id or cache.seq_len + cur_b >= args.max_seq_len:
                break

            canvas = engine.build_draft_canvas(
                pending, cur_b, engine.cfg.mask_token_id, prev_v_lg, prev_a, args.carry_top_k,
            )
            q_lg = engine.draft_forward(
                canvas, cache, adapter,
                shared_experts=args.shared_experts, shared_eta=args.shared_eta,
                use_checkpoint=(not args.no_checkpoint),
            )

            with torch.no_grad():
                draft_toks = [pending] + [int(q_lg[d].argmax().item()) for d in range(cur_b - 1)]
                stash_gdp: list[Any] = [None] * engine.n_gdp
                stash_dsa: list[Any] = [None] * engine.n_dsa
                v_lg = engine.verifier_forward(
                    torch.tensor(draft_toks, dtype=torch.long, device=device),
                    cache, commit_count=0, stash_gdp=stash_gdp, stash_dsa=stash_dsa,
                )
                n_acc = 0
                for j in range(cur_b - 1):
                    if int(v_lg[j].argmax().item()) == draft_toks[j + 1]:
                        n_acc += 1
                    else:
                        break
                n_active = min(n_acc + 1, cur_b)
                next_pending = int(v_lg[n_acc].argmax().item())

            loss, el_v, ce_v = solospec_el_ce_loss(
                q_lg, v_lg, n_active=n_active,
                lambda_tv=args.lambda_tv, lambda_ce=args.lambda_ce, gamma=args.gamma,
            )
            (loss / float(args.grad_accum)).backward()
            engine.commit_stashed(cache, stash_gdp, stash_dsa, n_acc + 1)
            del q_lg, canvas, stash_gdp, stash_dsa

            block_step += 1
            accum_count += 1
            r_loss += float(loss.item())
            r_el += el_v
            r_ce += ce_v
            r_al += float(n_acc + 1)
            r_n += 1

            pending = next_pending
            prev_v_lg = v_lg
            prev_a = n_acc

            if accum_count >= args.grad_accum:
                cur_lr = lr_at(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                gnorm = float(torch.nn.utils.clip_grad_norm_(adapter.parameters(), args.grad_clip).item())
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                accum_count = 0

                if opt_step % args.log_every == 0 or opt_step == 1 or opt_step == args.total_opt_steps:
                    sync_device(device)
                    dt = time.monotonic() - t_log
                    t_log = time.monotonic()
                    print(
                        f"[step {opt_step:4d}/{args.total_opt_steps}] blk={block_step:4d} "
                        f"loss={r_loss/r_n:.4f} (el={r_el/r_n:.4f} ce={r_ce/r_n:.4f}) "
                        f"train_AL={r_al/r_n:.3f} lr={cur_lr:.2e} gnorm={gnorm:.2f} "
                        f"mem={device_mem_gb(device):.2f}/{device_driver_mem_gb(device):.2f}GiB dt={dt:.1f}s",
                        flush=True,
                    )
                    with log_path.open("a", encoding="utf-8") as lf:
                        lf.write(json.dumps({
                            "opt_step": opt_step, "block_step": block_step, "event": "train",
                            "loss": r_loss / r_n, "el": r_el / r_n, "ce": r_ce / r_n,
                            "train_al": r_al / r_n, "lr": cur_lr, "gnorm": gnorm, "dt": dt,
                            "mem_gb": round(device_mem_gb(device), 3),
                            "driver_gb": round(device_driver_mem_gb(device), 3),
                        }) + "\n")
                    r_loss = r_el = r_ce = r_al = 0.0
                    r_n = 0

                if opt_step % args.eval_every == 0 or opt_step == args.total_opt_steps:
                    val_m = evaluate_heldout_al(
                        engine, adapter, val_records,
                        block_size=args.block_size, verify_nodes=args.verify_nodes,
                        mask_token_id=engine.cfg.mask_token_id, carry_top_k=args.carry_top_k,
                        shared_experts=args.shared_experts, shared_eta=args.shared_eta,
                        max_val_prompts=args.val_prompts_n, max_blocks_per_prompt=args.val_blocks,
                        prefilled_val=prefilled_val,
                    )
                    val_m["opt_step"] = opt_step
                    val_m["block_step"] = block_step
                    cur_sel = val_m[args.select_metric]
                    cur_tie = val_m["tree8_al"]
                    is_best = (cur_sel > best_tree_al) or (cur_sel == best_tree_al and cur_tie >= best_tie_al)
                    if is_best:
                        best_tree_al = cur_sel
                        best_tie_al = cur_tie
                        save_adapter_checkpoint(best_dir, adapter, engine.cfg, args, val_m)
                    save_adapter_checkpoint(out_root / f"ckpt_step_{opt_step:04d}", adapter, engine.cfg, args, val_m)
                    print(
                        f"[eval] opt_step={opt_step} | val_chain_AL={val_m['chain_al']:.3f} "
                        f"(surv={val_m.get('chain_surv')}) | tree6={val_m['tree6_al']:.3f} | tree8={val_m['tree8_al']:.3f} "
                        f"(best_{args.select_metric}={best_tree_al:.3f})",
                        flush=True,
                    )
                    with log_path.open("a", encoding="utf-8") as lf:
                        lf.write(json.dumps({"event": "eval", **val_m}) + "\n")

        del cache
        if ptr % 4 == 0:
            gc.collect()
            empty_device_cache(device)

    print(f"[done] Nano SoloSpec complete! Best {args.select_metric}={best_tree_al:.3f} -> {best_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean-room Apache-2.0 Mistral 5 Nano SoloSpec LoRA trainer")
    ap.add_argument("--smoke-test", action="store_true", help="Run synthetic 4-block + MXFP4/Q8_0 dequant smoke test")
    ap.add_argument("--gguf-smoke", default="", help="Run 2-layer (blk.0 GDP + blk.3 DSA+MoE) real GGUF smoke test")
    ap.add_argument("--eval-only", action="store_true", help="Evaluate --resume adapter on val prompts and exit")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "rocm", "mps", "metal", "cpu"])
    ap.add_argument("--gguf", default=os.environ.get("NANO_GGUF_PATH", ""), help="Path to NemoChonk-Nano GGUF")
    ap.add_argument("--rollouts", default="", help="Path to rollouts.jsonl")
    ap.add_argument("--val-prompts", default="", help="Path to val_prompts.jsonl")
    ap.add_argument("--out-dir", default=os.environ.get("NANO_SOLOSPEC_OUT", "./out-nano-solospec"))
    ap.add_argument("--resume", default="")
    ap.add_argument("--parity-url", default=os.environ.get("NANO_SERVE_URL", ""), help="Optional live Nano endpoint for greedy parity check")
    ap.add_argument("--parity-model", default=os.environ.get("NANO_MODEL_ALIAS", "mistral5-nano"))
    ap.add_argument("--parity-only", action="store_true", help="Exit right after running --parity-url check")
    ap.add_argument("--expert-mode", default="mmap", choices=["mmap", "gpu"])
    ap.add_argument("--draft-layers", default="strided20", help="'strided20', 'all', or comma-separated physical layer IDs")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-checkpoint", action="store_true")

    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=128.0)
    ap.add_argument("--block-size", type=int, default=8)
    ap.add_argument("--block-widths", default="8,10")
    ap.add_argument("--verify-nodes", type=int, default=6)
    ap.add_argument("--mask-token-id", type=int, default=-1, help="Mask token ID (-1 = auto-resolve from GGUF vocab)")
    ap.add_argument("--carry-top-k", type=int, default=8)
    ap.add_argument("--shared-experts", type=int, default=8)
    ap.add_argument("--shared-eta", type=float, default=0.8)
    ap.add_argument("--select-metric", default="tree6_al", choices=["chain_al", "tree6_al", "tree8_al"])

    ap.add_argument("--lambda-tv", type=float, default=2.7)
    ap.add_argument("--lambda-ce", type=float, default=0.3)
    ap.add_argument("--gamma", type=float, default=0.043)

    ap.add_argument("--total-opt-steps", type=int, default=250)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--blocks-per-prompt", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr", type=float, default=1.0e-5)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--val-prompts-n", type=int, default=12)
    ap.add_argument("--val-blocks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dev = select_device(args.device)
    if args.smoke_test:
        run_synthetic_smoke_test(dev)
        return
    if args.gguf_smoke:
        run_gguf_subset_smoke_test(Path(args.gguf_smoke), dev)
        return
    if args.parity_only:
        if not (args.gguf and args.parity_url):
            ap.error("--parity-only requires --gguf and --parity-url")
        run_training(args)
        return
    if not (args.gguf and args.rollouts and args.val_prompts):
        ap.error("--gguf, --rollouts, and --val-prompts are required for training")
    run_training(args)


if __name__ == "__main__":
    main()
