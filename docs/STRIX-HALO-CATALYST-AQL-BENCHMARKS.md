<!-- SPDX-License-Identifier: Apache-2.0 -->
# AMD Strix Halo (`gfx1151`) Catalyst-AQL Benchmark & Scaling Witness

This document records verified end-to-end measurements of **Annul's clean-room Apache-2.0 Catalyst-AQL direct `/dev/kfd` runtime** (zero ROCm/HIP/HSA host linkage, `250/250` zero-spill `gfx1151` HSACO kernels) on **AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, unified LPDDR5X UMA)** serving **Inkling-2-Mini / Vellum-v1 (`IQ2_M` GGUF + DSpark `Q8_0` speculative drafter, 24 physical -> 48 looped layers, 200,058 vocab)**.

---

## 1. Deep-Context Agent / TUI Workloads (`1M` Context Lanes, `dl=2`, Multi-Turn Tool Calling)

Live multi-turn OpenAI HTTP+SSE workloads (`33,047 -> 44,033 -> 55,000` tokens per lane with full KV prefix reuse and verified structured tool calls on every turn):

| Configuration | Active Global KV Pool (`8` Lanes) | `C4` (`12/12` tools) | `C6` (`18/18` tools) | `C8` (`24/24` tools) | Cold Boot |
|---|---|---:|---:|---:|---:|
| Wave 9 Catalyst-AQL (`FP16` KV) | `8 × 64K` (`512K`, `16.0 GiB`) | `186.78 s` | `279.96 s` | `366.70 s` | `4.01 s` |
| **Wave 10 Catalyst-AQL (`FP16` KV)** | `8 × 64K` (`512K`, `16.0 GiB`) | **`136.51 s`** (`-26.9%`) | **`204.61 s`** (`-26.9%`) | **`263.71 s`** (`-28.1%`) | `~3.8 s` |
| **Wave 10 + 4-Bit FWHT-TurboQuant (`ANNUL_KV_QUANT=tq4`)** | **`8 × 256K` (`2.0M`, `16.5 GiB`)** | **`142.97 s`** (`12/12`) | **`214.69 s`** (`18/18`) | **`283.08 s`** (`24/24`) | `3.51–4.01 s` |

Key Wave 10 micro-architecture milestones on `gfx1151`:
- Composite kernel geomean: **`378.18 ms`** (`-28.23%` vs Wave 9 `526.95 ms`).
- Solo `C1` decode: **`29.61 ms`** (`33.8 tok/s`).
- `M=8192 pos=24576` prefill attention: **`1,303–1,311 ms`** (`0.6%` run-to-run spread, zero LDS bank variance).
- Eliminated the `+102 ms` `M=33..63` MoE/MessageGate dispatch cliff (`C16 dl=2` `239.5 -> 122.7 ms`, `1.95×`).

---

## 2. Zero-Upcode 4-Bit FWHT-TurboQuant KV (`TQ4`) & `TQ8` (`ANNUL_KV_QUANT=tq4|tq8|fp16`)

Because Inkling-2-Mini uses `d_rel=16` additive relative positional bias (no RoPE on `K`), an orthogonal 128-dim signed Walsh-Hadamard transform $R = \frac{1}{\sqrt{128}} H_{128} \operatorname{diag}(s)$ commutes across the entire `1M` window:
- `Q` is rotated once in Wave32 registers inside `QRKV` (`36` VGPRs, `0` spill); `O` is inverse-rotated once in `split_reduce_tq` (`17` VGPRs) or `inv_fwht_gate` (`31` VGPRs) — **zero per-token un-rotation inside attention loops**, preserving Wave32 WMMA tensor-core throughput (`177` / `236` VGPRs, `0` spill).
- `TQ4` uses the exact 16-level optimal Gaussian Lloyd-Max codebook with an **inner-product-unbiased Key scale** $\alpha_K = \frac{\|u\|^2}{\langle u, \hat{z}\rangle}$ and **MSE-optimal Value scale** $\alpha_V = \frac{\langle u, \hat{z}\rangle}{\|\hat{z}\|^2}$ (`66 B/head` = `4.125 bits/elem`, **`3.88×` smaller than `FP16`** -> **`8.25 KiB/token`** across all 8 Global visits).

### 2A. Exact 200,058-Vocab Logit Parity (`FP16` Reference vs `TQ8` vs `TQ4`)

| Depth / Op | `TQ8` (`8.125 b/e`, `2×` smaller) | `TQ4` (`4.125 b/e`, `3.88×` smaller) |
|---|---|---|
| `PARITY_100_200_300` | `top1=68014` (`1/1`), `top5=5/5`, `cos=1.000000`, `KL=0.000011` | **`top1=68014` (`1/1`), `top5=5/5`, `cos=0.999231`, `KL=0.012503`** |
| `prefill pos = 8,192` | `top1=38173` (`1/1`), `top5=4/5`, `cos=0.996492`, `KL=0.019909` | **`top1=38173` (`1/1`), `top5=4/5`, `cos=0.994963`, `KL=0.133184`** |
| `prefill pos = 32,768` | `top1=34778` (`1/1`), `top5=4/5`, `cos=0.998068`, `KL=0.083698` | **`top1=34778` (`1/1`), `top5=3/5`, `cos=0.997274`, `KL=0.167841`** |
| `decode M=1 @ 32,768` | `top1=7764` (`1/1`), `top5=5/5`, `cos=0.998728`, `KL=0.046098` | **`top1=7764` (`1/1`), `top5=3/5`, `cos=0.995762`, `KL=0.155220`** |

### 2B. Deep-Context Speed & Capacity Scaling (`32K -> 128K -> 240K`, Single `16.5 GiB` Pool)

| Mode | Active Pool (`8` Lanes) | `pos=24K..32K` Prefill (`n=8192`) | `M=1` Decode `@ 32K` | `M=1` Decode `@ 128K` | `M=1` Decode `@ 240K` (`245,760` tok) |
|---|---:|---:|---:|---:|---:|
| `FP16` | `8 × 64K` (`512K`, `16.0 GiB`) | `4,714.5 ms` (`1,738 tok/s`) | `39.84 ms` (`25.1 tok/s`) | *exceeds 16 GiB cap* | *exceeds 16 GiB cap* |
| `TQ8` | `8 × 128K` (`1.0M`, `16.25 GiB`) | **`4,477.4 ms` (`1,830 tok/s`)** | **`38.26 ms` (`26.1 tok/s`)** | supported | *exceeds 16 GiB cap* |
| **`TQ4`** | **`8 × 256K` (`2.0M`, `16.5 GiB`)** | **`4,515.3 ms` (`1,814 tok/s`)** | **`39.16 ms` (`25.5 tok/s`)** | **`57.06 ms` (`17.5 tok/s`)** | **`76.74 ms` (`13.0 tok/s`)** (`575 tok/s` prefill) |

---

## 3. Elastic Short & Medium Caller Scaling (`C1 .. C48`, 64-Lane Ceiling)

### 3A. Raw Catalyst-AQL Silicon Ceiling (`AQL` Prebaked Replay, `6/6` Replayed)

| Workload | `C` | `dl` | `M` | Step Time | Per-Caller `tok/s` | **Aggregate `tok/s`** |
|---|---:|---:|---:|---:|---:|---:|
| `ctx = 400` | `1` | `2` | `3` | `30.82 ms` | `64.9` | `64.9` |
| `ctx = 400` | `8` | `2` | `24` | `58.99 ms` | `33.9` | `271.2` |
| `ctx = 400` | `16` | `2` | `48` | `122.71 ms` | `16.3` | `260.8` |
| `ctx = 400` | `32` | `2` | `96` | `134.93 ms` | `14.8` | **`474.3`** |
| `ctx = 400` | `32` | `3` | `128` | `162.06 ms` | `18.5` | **`592.4`** |
| `ctx = 400` | `48` | `2` | `144` | `164.25 ms` | `12.2` | **`584.5`** |
| `ctx = 400` | **`48`** | **`3`** | **`192`** | **`225.85 ms`** | **`13.3`** | **`637.6`** |
| `ctx = 4,096` | `16` | `2` | `48` | `142.33 ms` | `14.1` | `224.8` |
| `ctx = 4,096` | **`32`** | **`3`** | **`128`** | **`199.46 ms`** | **`15.0`** | **`481.3`** |

### 3B. Live End-to-End HTTP+SSE Elastic Waves (`annul_vellum_peer` + `annul_vellum_executor`)

- **Short diverse callers (`~495` tok prompt, `160` gen tok, `100%` completion):**
  - `C1`: `36.3 tok/s` (`0.49 s` TTFT) -> `C8`: `96.2 tok/s` -> `C16`: `139.0 tok/s` -> `C32`: `162.2 tok/s` -> **`C48`: `168.0 tok/s` diverse / `201.7 tok/s` identical (`48/48` completed, `4.01 s` boot)**.
- **Medium diverse callers (`~6.8K` tok prompt, `24/24` completed):** `C24`: **`103.6 tok/s` aggregate decode**.
- **Dynamic `updown` elastic ramp (`C1 -> C8 -> C16 -> C32 -> C16 -> C8 -> C1`):** `37.8 -> 95.7 -> 147.0 -> 192.9 -> 157.7 -> 103.4 -> 34.4 tok/s` (`100%` completion, zero hysteresis).
