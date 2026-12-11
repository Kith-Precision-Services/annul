<!-- SPDX-License-Identifier: Apache-2.0 -->
# NVIDIA RTX 3090 (`sm_86`, 24 GB GDDR6X) — Clean-Room Catalyst-CUDA + `TQ4` + DSpark Witness

This document records verified silicon results for **Annul Catalyst-CUDA** running
**Inkling-2-Mini (`IQ2_M`, 10.01 GiB)** + **DSpark (`Q8_0`, 384 MiB)**
on a single **NVIDIA GeForce RTX 3090 (24 GB GDDR6X, 82 SMs, 936 GB/s)**.

> **Measured Live vs. Step-Time Estimate Summary (At a Glance)**
> - **Measured Live End-to-End HTTP+SSE (`8` lanes, `~736K` `TQ4` pool in `22.83 / 23.56 GiB`, DSpark `dl=2`):**
>   - Solo `C=1` short (`186` tok): **`57.9 tok/s`** live decode (`51.2 tok/s` wall incl. TTFT)
>   - Solo `C=1` deep (`32,277`-tok needle, `chunk=1024`): **`65.2 tok/s`** live decode (`2,174 tok/s` prefill @ `chunk=1024`, `2,536 tok/s` @ `chunk=2048`)
>   - Concurrent `C=4`: **`85.2 agg tok/s`** (`26.1 tok/s/lane`, `4/4` PASS)
>   - Concurrent `C=8`: **`93.4 agg tok/s`** (`15.7 tok/s/lane`, `8/8` PASS)
> - **Step-Time Estimates (CUDA Graph Replay, raw GPU step without HTTP/SSE/scheduler overhead):**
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
| Live Concurrent `C8` (`1,435` toks) | **8/8 PASS** | `15.36s` | **`93.4 tok/s` agg** (`15.7 tok/s/lane`) |
