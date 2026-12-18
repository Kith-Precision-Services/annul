<!-- SPDX-License-Identifier: Apache-2.0 -->
# AMD Strix Halo (`gfx1151`) Catalyst-AQL Benchmark & Scaling Witness

This document records verified end-to-end measurements of **Annul's clean-room Apache-2.0 Catalyst-AQL direct `/dev/kfd` runtime** (zero ROCm/HIP/HSA host linkage, `250/250` zero-spill `gfx1151` HSACO kernels) on **AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X UMA)** serving **Inkling-2-Mini (`IQ2_M` GGUF + DSpark `Q8_0` speculative drafter, 24 physical -> 48 looped layers, 200,058 vocab)**.

> **Measured Live vs. Step-Time Estimate Summary (At a Glance)**
> - **Measured Live HTTP+SSE — Wave 1–6 Vellum v3 (`annul` `d2de4ef` / `9102e89`, 2026-12-18, `28` lanes × `1M` logical slot ctx in `8M` shared `TQ4` Global KV pool, drafter-free SoloSpec + INT4 `TQ4` prefill + combo-pair expert packing, `0` spills):**
>   - Deep `32.9k` cold prefill: **`10.70 s`** (**`3,075.0 tok/s`**)
>   - Solo `C=1` writer / long / exact edits / 3-turn `33k` witness: **`44.4 tok/s`** / **`33.4 tok/s`** / **`149.1 tok/s`** (6/6 exact) / **`82.8–89.6 tok/s`** (3/3 exact)
>   - Concurrent ladder: `C=8`: **`148.2 agg tok/s`** · `C=16`: **`220.2 agg tok/s`** · **`C=28` (full lanes): `283.1 agg tok/s` (`297.7` decode, `10.11/slot`)** · `C=28` SoloSpec: **`241.7 agg tok/s`** · `C=28` mixed (`400r` prefill): **`221.8 agg tok/s`** (`1,318 ms` p95 TTFT).
> - **Measured Live HTTP+SSE — Earlier DSpark Baseline (`annul` `d4b510b`, 2026-12-12, `24` lanes × `1M` logical slot ctx in `8M` shared `TQ4` Global KV pool, DSpark `dl=2`, `temp=0`, merge-sort `256` tok):**
>   - `C=1`: **`44.7 tok/s`** (`TTFT 305 ms`) · `C=4`: **`90.8 agg tok/s`** (`22.70` agg÷4, `24.3` mean req rate) · `C=8`: **`129.9 agg tok/s`** (`16.24` agg÷8, `16.7` mean req rate, `TTFT 367 ms`) · `C=16`: **`195.1 agg tok/s`** (`12.19` agg÷16, `12.7` mean req rate) · **`C=24` (full lanes): `236.5 agg tok/s`** (`9.85` agg÷24, `10.5` mean req rate, `TTFT 626 ms`, `59.4%` DSpark accept) · Deep `47,552`-tok needle: **PASS** (`1,485 tok/s` prefill).
> - **Measured Live HTTP+SSE — Wave 12 Baseline (`24 × 1M` logical lanes, `8M` shared `TQ4` Global KV pool, `6 s` boot, `2.1 GiB` host RSS):**
>   - `C=1`: **`34.6–34.7 tok/s`** · `C=8`: **`57.5 agg tok/s`** (`96.2 agg` on `~495`-tok 160-gen short bursts) · `C=16`: **`65.3–75.9 agg tok/s`** (`139.0 agg` short burst) · **`C=24` (peak): `82.8 agg tok/s`** (`2,304` tok in `27.84 s`, `24/24` PASS; `103.6 agg` on `~6.8K`-tok medium callers) · `C=48` short burst: **`168.0` diverse / `201.7` identical agg tok/s** (`48/48` PASS).
> - **Step-Time Estimates (AQL Prebaked Replay, raw GPU step ceiling without HTTP/SSE/scheduler overhead):**
>   - `C=1 dl=2`: **`64.9 tok/s`** (`30.82 ms`) · `C=8 dl=2`: **`271.2 agg tok/s`** (`58.99 ms`) · `C=32 dl=3`: **`592.4 agg tok/s`** (`162.06 ms`) · `C=48 dl=3`: **`637.6 agg tok/s`** (`225.85 ms`).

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

### 3A. Step-Time Estimates: Raw Catalyst-AQL Silicon Ceiling (`AQL` Prebaked Replay, `6/6` Replayed)

*Note: Table 3A reports raw GPU step-time ceiling estimates (`(dl + 1) × C / step_time`) assuming `100%` DSpark acceptance and excluding HTTP/SSE framing, tokenization, and host scheduling. See Tables 3B and 4 for measured live end-to-end HTTP+SSE throughput.*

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

---

## 4. Production `8M` Shared `TQ4` Global KV Pool (`24 × 1M` Elastic Lanes, Wave 12 — Measured Live HTTP+SSE)

Eliminating `~15.6 GiB` of unused host-side `dspark_slots_` backing on GPU builds dropped executor host RSS from `17.7 GiB` to **`2.1 GiB`**, enabling an **`8,388,608`-token (`8M`) shared `TQ4` Global KV pool** across **`24` concurrent `1M`-context elastic lanes** (`95.46 GiB` GTT used, `14 GiB` free host RAM on a 128 GB Strix Halo UMA box, `6 s` cold boot, `KFD_MAPS=1`, `BAD_MAPPED_LIBS=0`).

### 4A. Measured Live Concurrency Curve (`8M` Shared `TQ4` Pool, `~574`-tok Short Callers, DSpark `dl=2`)

| Concurrency | Measurement Type | Live Aggregate `tok/s` | Notes |
|---:|---|---:|---|
| `C=1` | **Measured Live HTTP+SSE** | **`34.6–34.7`** | Solo baseline (`100%` PASS) |
| `C=8` | **Measured Live HTTP+SSE** | **`57.5`** | `8/8` PASS (`96.2` on `~495`-tok 160-gen elastic burst in §3B) |
| `C=16` | **Measured Live HTTP+SSE** | **`65.3–75.9`** | `16/16` PASS (`139.0` on `~495`-tok 160-gen elastic burst in §3B) |
| **`C=24` (peak)** | **Measured Live HTTP+SSE** | **`82.8`** | **`2,304` tok in `27.84 s`, `24/24` PASS, zero errors** (`76.3` sweep box) |
| `C=28` | **Measured Live HTTP+SSE** | `71.7` | Rollover past `C=24` — establishes `24` lanes as the optimal elastic cap |

### 4B. Live Deep-Context & Functional Qualification (`24 × 1M` `TQ4` Serving Door)

- **Exact math (`17 * 23`):** **PASS** (`391`).
- **Required structured tool call (`read_file config.toml`):** **PASS** (`finish_reason=tool_calls`, `1.54 s`).
- **Deep `TQ4` needle-in-a-haystack (`26,053` tokens & `38,047` tokens):** **PASS** (exact recall at `26K` and `38K`, `0` SWA wrap corruption).

---

## 5. Live HTTP+SSE Update (`annul` `d4b510b`, 2026-12-12) — 24-Layer SOA MoE (`fdot2`), Zero-Spill WMMA DSpark, GPU Argmax

- **Commit & Date:** `annul` `main` `d4b510ba52cdd7fdc84d997c73d04ec7b96bd8a6` (`d4b510b`), measured live `2026-12-12`.
- **Hardware & Runtime:** AMD Ryzen AI Max+ 395 Strix Halo (`gfx1151`, 128 GB UMA), unified single-process `annul_vellum_serve` (`TCP_NODELAY`), Catalyst-AQL direct `/dev/kfd` (`KFD_MAPS=1`, `BAD_MAPPED_LIBS=0`, `ZERO_SPILLS_OK` — `0 B` private scratch across entire HSACO).
- **Model & Serving Shape:** `Vellum v3` (`Vellum-v3-house-IQ2_M.gguf`) + `DSpark` (`Q8_0`, `dl=2`), `--slots 24`, `--ctx 1048576` (`1M` logical per-slot context ceiling), `--kv-quant tq4 --kv-pool-tokens 8388608` (`8M` shared physical Global KV token pool shared elastically across all `24` lanes; gateway/caller concurrency caps are configured separately).
- **What Changed in `d4b510b`:**
  1. Zero-extra-VRAM 16B-aligned SOA MoE decode (`fdot2`) and prefill (Wave32 WMMA) across all 24 Vellum layers (`IQ2_S`/`IQ3_S` W13+W2), `0 B` stack spills.
  2. Single-pass FP16 Wave32-WMMA DSpark unembed screen (`k_dspark_unembed_screen_q8_0_wmma<16/32>`) with LDS top-2 merge (`0 B` private scratch spill on `gfx1151`).
  3. Alignment-safe GPU row argmax (`skip_logits_d2h`) with O(1) grammar constraint check + on-demand `read_logits_row` fallback, batched `commit_slots_many`, and dead CPU `sconv` shadow-copy skip.
- **Exact Reproducible Workload:** Streaming `POST /v1/chat/completions` (`stream=true`, `stream_options={"include_usage":true}`, `temperature=0.0`, `max_tokens=256`), prompt:
  `"[Request #i] Write a clean Python implementation of merge sort with brief inline comments explaining each step, followed by a short complexity analysis."` (distinct `[Request #i]` prefix per concurrent lane).
- **Metric Definitions:**
  - **Wall Aggregate `tok/s`** = `sum(completion_tokens) / batch_wall_seconds` (wall clock including TTFT).
  - **Agg ÷ C** = `Wall Aggregate tok/s / C` (wall-clock average per lane).
  - **Mean Req Rate** = `mean_i(completion_tokens_i / request_wall_i)` (independently averaged per-request rate).

| Concurrency | Gen Tokens / Req | Measurement Type | Wall Aggregate `tok/s` | Agg ÷ `C` (`tok/s`) | Mean Req Rate (`tok/s`) | Mean TTFT | Notes |
|---:|---:|---|---:|---:|---:|---:|---|
| `C=1` | `256` | **Measured Live HTTP+SSE** | **`44.7`** | `44.70` | `44.7` | `305 ms` | Up from `39.4 tok/s` (`8caa942`) |
| `C=4` | `256` | **Measured Live HTTP+SSE** | **`90.8`** | `22.70` | `24.3` | `537 ms` | `4/4` PASS |
| `C=8` | `256` | **Measured Live HTTP+SSE** | **`129.9`** | `16.24` | `16.7` | `367 ms` | `8/8` PASS (+33% vs `98` on `8caa942`) |
| `C=16` | `256` | **Measured Live HTTP+SSE** | **`195.1`** | `12.19` | `12.7` | `666 ms` | `16/16` PASS |
| **`C=24`** | **`256`** | **Measured Live HTTP+SSE** | **`236.5`** | **`9.85`** | **`10.5`** | **`626 ms`** | **`24/24` PASS, `59.4%` DSpark accept (+60% vs `148` on `8caa942`)** |

- **Live Functional & Deep-Context Witness (`d4b510b`, `2026-12-12`):**
  - Math (`17 * 23`): **PASS** (`'391'`).
  - Forced structured tool call (`get_weather("Tokyo")`): **PASS**.
  - Prefix cache hit (`640` cached tokens, answer `'42'`): **PASS**.
  - Deep **`47,552`-token needle-in-a-haystack**: **PASS** (`'Indigo Kingfisher'`, `32.03 s` = **`1,485 tok/s`** live prefill).

---

## 6. Live HTTP+SSE Update (`annul` `d2de4ef` / `9102e89`, 2026-12-18) — Wave 1–6 Vellum v3: `TQ4` INT4 Prefill, 28-Slot Concurrency, Combo-Pair Expert Packing

- **Commit & Date:** `annul` `main` `d2de4ef` (PR #7, `9381ad1`) & `9102e89` (PR #8, `5a088e2`), measured live `2026-12-18`.
- **Hardware & Runtime:** AMD Ryzen AI Max+ 395 Strix Halo (`gfx1151`, 128 GB UMA), unified single-process `annul_vellum_serve`, Catalyst-AQL direct `/dev/kfd` (`0 B` private scratch / `0` spills across the entire HSACO).
- **Model & Serving Shape:** `Vellum v3` (`Vellum-v3-house-IQ2_M.gguf`) + drafter-free SoloSpec (`--solospec-block 6 --solospec-verify 5 --solospec-max-batch 4 --ink-prompt-reuse`), `--slots 28 --ctx 1048576 --kv-quant tq4 --kv-pool-tokens 8388608 --prefill-chunk 1024`.
- **What Changed in Wave 1–6 (`d2de4ef` / `9102e89`):**
  1. **Direct `TQ4` INT4 Tensor Core Prefill & GQA-3 WMMA SoloSpec:** `TQ4` INT4 GEMM (`128×128×128`, `128×64×128`, fused `W_o + ShortConv4`) + GQA-3 WMMA SoloSpec verification + cursor-tracked prompt reuse (`--ink-prompt-reuse`), cutting `32.9k` cold prefill to **`10.70 s` (`3,075.0 tok/s`)**.
  2. **28-Slot Concurrency Unlock & Mid-Batch Roofline:** Compact SWA ring allocation (`-9.4 GiB` UMA freed), software-pipelined `32×32` WMMA `W_o` + 4-wave parallel `ShortConv4` (`-25%` `oscv`), 128..512-WG mid-batch router GEMV (`k_midbatch_gemv_1row_wg_mr32`), `k_unembed_softcap_q8_0_wmma<64,128>`, and all-in-LDS `fdot2_opt` MoE with 2-deep weight prefetch.
  3. **Exact Load-Time Combo-Pair & Hot-Expert Contiguous UMA Packing:** Bit-exact load-time permutation of `{w_router, router_bias, gu_exps, dn_exps}` keeping co-activated expert pairs contiguous in UMA.

| Workload (`gfx1151`, `28` lanes, `TQ4` KV, `0` spills) | Throughput | Notes |
|---|---:|---|
| Cold `32.9k` Prefill | **`3,075.0 tok/s`** | `10,700.3 ms` wall |
| Solo `C=1` Writer / Long / Exact Edits | **`44.36` / `33.41` / `149.06 tok/s`** | `6/6` exact edits PASS |
| 3-Turn `33k` Prompt-Reuse Witness | **`82.76` / `86.85` / `89.59 tok/s`** | `3/3` exact PASS |
| Concurrent `C=8` | **`148.20 agg tok/s`** | `+25.0%` vs pre-Wave 5 |
| Concurrent `C=16` | **`220.16 agg tok/s`** | `+8.4%` Wave 6 over Wave 5 (`203.17`) |
| **`C=28` (Full 28 Lanes)** | **`283.08 agg` (`297.73` decode)** | **`10.11 tok/s/slot`**, `28/28` PASS |
| `C=28` SoloSpec | **`241.74 agg tok/s`** | `+12.5%` Wave 6 gain |
| `C=28` Mixed (`400r` prefill stress) | **`221.77 agg tok/s`** | `1,317.9 ms` p95 TTFT |
