<!-- SPDX-License-Identifier: Apache-2.0 -->
# NVIDIA RTX 3090 (`sm_86`, 24 GB GDDR6X) — Clean-Room Catalyst-CUDA + `TQ4` + DSpark Witness

This document records verified silicon results for **Annul Catalyst-CUDA** running
**Inkling-2-Mini (`IQ2_M`, 10.01 GiB)** + **DSpark (`Q8_0`, 384 MiB)**
on a single **NVIDIA GeForce RTX 3090 (24 GB GDDR6X, 82 SMs, 936 GB/s)**.

> **Measured Live vs. Step-Time Estimate Summary (At a Glance)**
> - **Measured Live End-to-End HTTP+SSE — Latest Zero-Shuffle Ampere INT4/BF16 + SoloSpec (`annul` `9102e89`, PR #8 / `5a088e2`, 2026-12-18, `8` lanes, `1M` logical slot ctx in shared `TQ4` KV pool, drafter-free SoloSpec `B=8/N=6/max-batch=4`, `0` spills):**
>   - **Cold `30k` prefill (`29,063` tok):** **`7.40 s`** (**`3,929 tok/s`**, **`+74.4%` / `1.74×`** over `12.90 s` / `2,253 tok/s` baseline!)
>   - **`30.5k` cold needle recall:** exact verbatim **PASS** (`'ZIRCON-9417-AURORA'`)
>   - **Solo `C=1`:** **`72.9 tok/s`** (`80.3 tok/s` warm math `'391'`; `+4.1%` vs `70.0`) · **Required Tool Call (`get_weather`):** **PASS**
>   - **Concurrent `C=4`:** **`133.3 agg tok/s`** (`+1.7%` vs `131.1`) · **Concurrent `C=8`:** **`247.2 agg tok/s`** (`+6.3%` vs `232.5`)
> - **Measured Live End-to-End HTTP+SSE — Earlier DSpark Baseline (`annul` `d4b510b`, 2026-12-12, `8` lanes, `1M` logical slot ctx in shared `TQ4` KV pool, DSpark `dl=2`, `temp=0`, merge-sort `256` tok unless noted):**
>   - Solo `C=1` short (`64` tok): **`91.4 tok/s`** (`TTFT 150 ms`)
>   - Solo `C=1` (`256` tok): **`82.8 tok/s`** (`TTFT 212 ms`; post-systemd warm check **`82.3 tok/s`**, up from `57.9`)
>   - Concurrent `C=2` (`256` tok): **`120.6 agg tok/s`** (`60.30` agg÷2, `60.3` mean req rate)
>   - Concurrent `C=4` (`256` tok): **`184.0 agg tok/s`** (`46.00` agg÷4, `46.7` mean req rate)
>   - Concurrent `C=8` (`256` tok): **`238.9 agg tok/s`** (`29.86` agg÷8, `30.9` mean req rate, `TTFT 276 ms`; post-systemd check **`235.6 agg tok/s`**, **2.32×** over `103` baseline)
>   - Concurrent `C=8` JSON (`256` tok): **`231.4 agg tok/s`** (`28.93` agg÷8, `30.4` mean req rate)
>   - Deep `47,552`-token needle-in-a-haystack: **PASS** (`'Indigo Kingfisher'`, `26.83 s` = **`1,772 tok/s`** prefill)
> - **Measured Live End-to-End HTTP+SSE — Earlier Baseline (`8` lanes, `~736K` `TQ4` pool in `22.83 / 23.56 GiB`, DSpark `dl=2`):**
>   - Solo `C=1` short (`186` tok): **`57.9 tok/s`** live decode (`51.2 tok/s` wall incl. TTFT)
>   - Solo `C=1` deep (`32,277`-tok needle, `chunk=1024`): **`65.2 tok/s`** live decode (`2,174 tok/s` prefill @ `chunk=1024`, `2,536 tok/s` @ `chunk=2048`)
>   - Concurrent `C=4`: **`85.2 agg tok/s`** (`26.1` mean req rate, `4/4` PASS)
>   - Concurrent `C=8`: **`93.4 agg tok/s`** (`15.7` mean req rate, `8/8` PASS)
> - **Step-Time Estimates (Pre-`d4b510b` CUDA Graph Replay, raw GPU step without HTTP/SSE/scheduler overhead):**
>   - Solo `C=1 dl=0 (M=1)`: **`51.2 tok/s`** (`19.54 ms` measured GPU step, no DSpark)
>   - Solo `C=1 dl=2 (M=3)`: **`77.5 tok/s`** estimate @ `~81%` DSpark accept (`95.2 tok/s` raw max @ `100%` accept; `31.50 ms` step)
>   - Concurrent `C=8 dl=2 (M=24)`: **`206.5 agg tok/s`** estimate @ `~81%` accept (`254.0` raw max; `94.54 ms` step; `219.4` / `280.2` at `dl=3`)

## Architecture Highlights

- **One Shared 250-Kernel Codebase (`keel/include/kps/keel/gpu_compat.hpp`)**:
  The exact same 250 Wave32/Warp32 Vellum kernels compile with **0 spills** to both
  AMD RDNA3.5 (`gfx1151` HSACO, `priv=0`) and NVIDIA Ampere (`sm_86` CUBIN, `0` local spills).
- **Zero `libcudart`, Zero `libcublas`, Zero Third-Party Runtime**:
  `keel/include/kps/keel/catalyst_cuda_runtime.hpp` loads only the system NVIDIA driver
  (`dlopen("libcuda.so.1")`), parses the ELF64 `.cubin` symbol table directly, sets opt-in
  64 KiB dynamic shared memory for FlashAttn-2 `gqa3_q32_k64`, allocates discrete GDDR6X slabs
  via `cuMemAlloc`, and replays decode steps through native **CUDA Graphs (`cuGraphLaunch`)**.
  `ldd annul_vellum_executor` shows **zero** CUDA runtime or cuBLAS libraries (`libstdc++`,
  `libm`, `libdl`, `libc` only).
- **Fused `inv_fwht` Prefill Epilogue + 4-Bit FWHT-TurboQuant KV (`ANNUL_KV_QUANT=tq4`)**:
  Both AMD `gfx1151` and NVIDIA `sm_86` fuse the inverse Walsh-Hadamard transform directly into
  the `gqa3_q32_k64` prefill epilogue (`0` extra shared memory, `0` spills), removing the
  post-attention launch while shrinking Global KV `3.88×` vs FP16.
- **24 GB Shared-Pool Capacity (`8` Concurrent Lanes, up to `~736K` Single-Caller Context)**:
  With `TQ4`, a single 24 GB RTX 3090 holds all `10.01 GiB` Vellum weights, `384 MiB` DSpark
  drafter, `8` SWA sliding-window rings (`2,048` tokens/lane), `M=2,048` prefill scratch, and
  a **`~736K`-token shared paged Global KV pool** in `22.83 / 23.56 GiB` (`0.73 GiB` headroom) —
  allowing `8` concurrent callers (`92K` each) OR a single deep caller stretching up to `~736K`
  (vs `3 × 128K = 393K` without DSpark in `q8_0` KV).

## Cross-Silicon Parity (AMD Strix Halo `gfx1151` vs NVIDIA RTX 3090 `sm_86`)

- Micro-kernel numerical checks on `sm_86`: `wmma_f16_max_err = 0`, `wmma_bf16_max_err = 0`,
  `byte_perm = 0xaabb1122`, `fwht_roundtrip_max_err = 4.17e-7`.
- Full 200K-vocab `PARITY_100_200_300` witness:
  - `FP16` KV: `top1 = 68014`, `logit = 20.2694` (Strix Halo `gfx1151`: `20.2698`, `Δ = 0.0004`)
  - `TQ4` KV: `top1 = 68014`, `logit = 20.4441` (Strix Halo `gfx1151`: `20.4430`, `Δ = 0.0011`)

## Verified RTX 3090 Throughput (`TQ4`, `8` Lanes, `~736K` Pool, `n_batch=2048`)

### Step-Time Estimates: Decode & DSpark Speculative Scaling (CUDA Graph Replay)

*Note: This table reports **step-time estimates** computed from measured CUDA Graph GPU step latencies (`6/6` main + `4/4` DSpark graph) at `~81%` typical DSpark acceptance (`raw max` = `100%` acceptance), excluding HTTP/SSE, tokenization, and host scheduling overhead. See the Live HTTP + OpenAI SSE table below for measured end-to-end serving throughput.*

| Concurrency | Draft Limit (`dl`) | Main Step (ms) | DSpark Step (ms) | Total Step (ms) | Realistic tok/s/lane (~81% accept) | Realistic Aggregate tok/s | Raw Max Aggregate tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1` (solo) | `0` (`M=1`) | `19.54` (`6/6` graph) | — | `19.54` | **`51.2`** | **`51.2`** | `51.2` |
| `C1` (solo) | `2` (`M=3`) | `26.65` (`6/6` graph) | `4.85` (`4/4` graph) | `31.50` | **`77.5`** | **`77.5`** | `95.2` |
| `C4` | `2` (`M=12`) | `53.59` (`6/6` graph) | `9.90` (`4/4` graph) | `63.49` | **`38.4`** | **`153.7`** | `190.3` |
| `C8` | `2` (`M=24`) | `76.56` (`6/6` graph) | `17.98` (`4/4` graph) | `94.54` | **`25.8`** | **`206.5`** | `254.0` |
| `C8` | `3` (`M=32`) | `89.98` (`6/6` graph) | `25.22` (`4/4` graph) | `115.20` | **`27.4`** | **`219.4`** | `280.2` |

### Deep-Context `TQ4` Prefill (Wave 2 Native Zero-Shuffle Ampere MMA + Fused `inv_fwht`) & `128K` Solo Decode

| Operation (`TQ4`, Wave 2 Native `mma.sync.m16n8k16`) | Latency | Rate | VRAM Used / Total |
|---|---:|---:|---:|
| Prefill `0 .. 2K` (`M=2048` kernel profile) | **`618 ms`** (down from `2,918 ms`, **`4.72×`**!) | **`3,296 tok/s`** | — |
| Prefill `2K .. 4K` (`M=2048` kernel profile) | **`664 ms`** | **`3,081 tok/s`** | — |
| **Decode `M=1` at `131,072` (`128K`, `dl=0`)** | **`40.67 ms`** | **`24.6 tok/s`** (solo, before DSpark!) | **`22.83 / 23.56 GiB`** (`0.73 GiB` free) |

### Measured Live HTTP + OpenAI SSE End-to-End Witness (`8` Lanes, `TQ4`, DSpark `dl=2`, SWA-Safe `chunk=1024`)

| Live Workload | Result | Wall / Latency | Live Throughput |
|---|---|---:|---:|
| Deep `32,277`-token Needle-in-a-Haystack (`chunk=1024`, zero SWA wrap) | **PASS** (`ZIRCON-4812-SIGMA`) | **`14.84s`** TTFT (`12.73s` @ `2048`) | **`2,174 tok/s`** prefill (**`2,536`** @ `2048`), **`65.2 tok/s`** decode @ `32K` |
| OpenAI SSE Math (`17 * 23`) | **PASS** (`391`) | `0.93s` (`45` toks) | `48.4 tok/s` end-to-end |
| Required Tool Call (`read_file config.toml`) | **PASS** (`{"path":"config.toml"}`) | `1.86s` (`86` toks) | `46.2 tok/s` (`73.6%` DSpark accept) |
| Live Concurrent `C1` (`186` toks) | **1/1 PASS** | `3.64s` | **`57.9 tok/s`** gen (`51.2` incl. TTFT) |
| Live Concurrent `C4` (`762` toks) | **4/4 PASS** | `8.95s` | **`85.2 tok/s` agg** (`26.1 tok/s/lane`) |
| Live Concurrent `C8` (`1,435` toks) | **8/8 PASS** | `15.36s` | **`93.4 tok/s` agg** (`15.7` mean req rate) |

---

## Live HTTP+SSE Update (`annul` `d4b510b`, 2026-12-12) — SOA MoE, Native Ampere MMA, WMMA DSpark, GPU Argmax

- **Commit & Date:** `annul` `main` `d4b510ba52cdd7fdc84d997c73d04ec7b96bd8a6` (`d4b510b`), measured live `2026-12-12`.
- **Hardware & Runtime:** Single NVIDIA GeForce RTX 3090 24 GB (`sm_86`), unified single-process `annul_vellum_serve` (`TCP_NODELAY`), Catalyst-CUDA loading `libcuda.so.595.112.07` only (zero `libcudart`, zero `libcublas`).
- **Model & Serving Shape:** `Vellum` / `Inkling-2-Mini Mix-a` (`IQ2_M`) + `DSpark` (`Q8_0`, `dl=2`), `--slots 8`, `--ctx 1048576` (`1M` logical slot ceiling; actual live shared `TQ4` Global KV pool fits `~736K` active tokens in 24 GB GDDR6X; gateway/caller concurrency caps are configured separately per lane).
- **What Changed in `d4b510b`:**
  1. Zero-extra-VRAM 16B-aligned SOA MoE across all 24 Vellum layers (`IQ2_S`/`IQ3_S` W13+W2).
  2. Zero-shuffle native Ampere MMA (`mma.sync.m16n8k16`) + direct D epilogue + aligned 2B/4B `Q8_0` loads (zero `LDG.E.U8`) across BF16/`Q8_0` WMMA GEMM, unembed, and message-gate prefill kernels.
  3. Single-pass FP16 Tensor-Core WMMA DSpark unembed screen (`k_dspark_unembed_screen_q8_0_wmma<16/32>`).
  4. Alignment-safe GPU row argmax (`skip_logits_d2h`) with O(1) grammar constraint check + on-demand `read_logits_row` fallback, batched `commit_slots_many`, and dead CPU `sconv` shadow-copy skip.
- **Exact Reproducible Workload:** Streaming `POST /v1/chat/completions` (`stream=true`, `stream_options={"include_usage":true}`, `temperature=0.0`, `max_tokens=256` or `64`), prompt:
  `"[Request #i] Write a clean Python implementation of merge sort with brief inline comments explaining each step, followed by a short complexity analysis."` (with distinct `[Request #i]` prefix per concurrent lane to prevent shared-prefix collapse).
- **Metric Definitions:**
  - **Wall Aggregate `tok/s`** = `sum(completion_tokens) / batch_wall_seconds` (from first request launch to final `[DONE]`, including TTFT).
  - **Agg ÷ C** = `Wall Aggregate tok/s / C` (true wall-clock average per lane).
  - **Mean Req Rate** = `mean_i(completion_tokens_i / request_wall_i)` (independently averaged per-request rate; slightly higher than `Agg ÷ C` when faster lanes finish ahead of the straggler).

| Concurrency | Gen Tokens / Req | Measurement Type | Wall Aggregate `tok/s` | Agg ÷ `C` (`tok/s`) | Mean Req Rate (`tok/s`) | Mean TTFT | Notes |
|---:|---:|---|---:|---:|---:|---:|---|
| `C=1` | `64` | **Measured Live HTTP+SSE** | **`91.4`** | `91.40` | `91.4` | `150 ms` | Short-response burst |
| `C=1` | `256` | **Measured Live HTTP+SSE** | **`82.8`** | `82.80` | `82.8` | `212 ms` | Post-systemd warm check: `82.3 tok/s` (`TTFT 286 ms`) |
| `C=2` | `256` | **Measured Live HTTP+SSE** | **`120.6`** | `60.30` | `60.3` | `239 ms` | `2/2` PASS |
| `C=4` | `256` | **Measured Live HTTP+SSE** | **`184.0`** | `46.00` | `46.7` | `344 ms` | `4/4` PASS |
| **`C=8`** | **`256`** | **Measured Live HTTP+SSE** | **`238.9`** | **`29.86`** | **`30.9`** | **`276 ms`** | **`8/8` PASS, `56.4%` DSpark accept** (post-systemd check: `235.6 agg`, `29.45` agg÷8, `33.0` mean req) |
| `C=8` (JSON) | `256` | **Measured Live HTTP+SSE** | **`231.4`** | `28.93` | `30.4` | `321 ms` | Structured JSON prompt (`8/8` PASS) |

- **Live Functional & Deep-Context Witness (`d4b510b`, `2026-12-12`):**
  - Math (`17 * 23`): **PASS** (`'391'`).
  - Forced structured tool call (`get_weather("Tokyo")`): **PASS**.
  - Prefix cache hit (`640` cached tokens, answer `'42'`): **PASS**.
  - Deep **`47,552`-token needle-in-a-haystack**: **PASS** (`'Indigo Kingfisher'`, `26.83 s` = **`1,772 tok/s`** live prefill).

---

## Live HTTP+SSE Update (`annul` `9102e89`, 2026-12-18) — Zero-Shuffle Ampere INT4/BF16 Tensor Core MMA & `+74%` 30k Cold Prefill

- **Commit & Date:** `annul` `main` `9102e89` (PR #8, commit `5a088e2`), measured live `2026-12-18`.
- **Hardware & Runtime:** Single NVIDIA GeForce RTX 3090 24 GB (`sm_86`, 82 SMs, 936 GB/s GDDR6X), unified single-process `annul_vellum_serve`, Catalyst-CUDA loading `libcuda.so.1` only (zero `libcudart`, zero `libcublas`, `0` local spills).
- **Model & Serving Shape:** `Vellum` (`IQ2_M`) + drafter-free SoloSpec (`--solospec-block 8 --solospec-verify 6 --solospec-max-batch 4 --ink-prompt-reuse`), `--slots 8 --ctx 1048576 --kv-quant tq4 --kv-pool-tokens 0 --prefill-chunk 1024`.
- **What Changed in `9102e89`:**
  1. **Zero-Shuffle Ampere INT4 Tensor Core MMA (`mma.sync.aligned.m16n8k32.row.col.s32.{s4,u4}.s4.s32`):** Swizzled register loaders (`ld_ampere_i4_{a,b}_swiz4`) and native D-layout accumulation (`ampere_mma_{s4,u4_s4}_16x16x32_acc`) across `TQ4` INT4 GEMM (`128×128×128`, `128×64×128`, fused `W_o + ShortConv4`), `W13`/`W2` MoE prefill (`128×64` / `256×32`), and `TQ4` FlashAttn prefill (`q64_opt`, eliminating `512` warp shuffles/tile, `0` spills).
  2. **Zero-Shuffle Ampere BF16 MessageGate & Q8 Decode:** Upgraded all 5 MessageGate BF16 WMMA kernels (fixing a latent layout mismatch in `eng_msggate_norm_down_k64_impl`) and both `16×64` `Q8_0` decode kernels to native `ampere_mma_16x16x16_acc`.
  3. **Bandwidth-Matched `sm_86` Defaults & `swa_ring_tokens` Fix:** Tuned `sm_86` defaults for 936 GB/s GDDR6X (`kVellumQ8Dense=false`, `kTq4TileMode=128x128`, `kTq4PrefillOptMode=q64_opt`, native `wmma16` unembed) and fixed `--swa-ring` default so `M=1024` prefill chunking is always preserved.

| Workload (`sm_86` RTX 3090, `8` lanes, `TQ4` KV, SoloSpec) | Previous (`6bfd2c3`) | **Latest (`9102e89`)** | Delta |
|---|---:|---:|---:|
| **Cold `30k` Prefill (`29,063` tok)** | `12.90 s` (`2,253 tok/s`) | **`7.40 s` (`3,929 tok/s`)** | **`+74.4%` (`1.74×`)** |
| **`30.5k` Cold Needle Recall** | — | **PASS (`ZIRCON-9417-AURORA`)** | Exact verbatim |
| **Warm Math (`17 * 23`)** | `73.8 tok/s` | **`80.3 tok/s` (`'391'`)** | **`+8.8%`** |
| **Required Tool Call (`get_weather`)** | — | **PASS** | Exact schema |
| **Live `C=1` Solo** | `70.0 tok/s` | **`72.9 tok/s`** | **`+4.1%`** |
| **Live `C=4` Concurrent** | `131.1 agg tok/s` | **`133.3 agg tok/s`** | **`+1.7%`** |
| **Live `C=8` Concurrent (Full Lanes)** | `232.5 agg tok/s` | **`247.2 agg tok/s`** | **`+6.3%`** |
