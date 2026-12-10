<!-- SPDX-License-Identifier: Apache-2.0 -->
# `Inkling 2 Small Lean v2` — AMD Strix Halo (`gfx1151`) Catalyst-AQL + `TQ4` Witness

This document records verified end-to-end bare-metal silicon measurements of **Annul's clean-room Apache-2.0 Catalyst-AQL direct `/dev/kfd` runtime** (zero ROCm/HIP/HSA host linkage, `367/367` zero-spill `gfx1151` HSACO kernels) on **AMD Ryzen AI Max+ 395 (Strix Halo, `gfx1151`, 40 CUs, 128 GB unified LPDDR5X UMA)** serving **Inkling 2 Small Lean v2** (`nbKPS/Inkling-2-Small-Lean-GGUF`).

---

## 1. Model Overview (`nbKPS/Inkling-2-Small-Lean-GGUF`)

| Property | Specification |
|---|---|
| **Public Checkpoint** | `nbKPS/Inkling-2-Small-Lean-GGUF` (plus optional DSpark r1 speculative drafter) |
| **Parameters** | `326.81B` total / `18.85B` active per token |
| **Layers & Geometry** | `48` physical non-looped layers, `D = 4608`, `H = 48` Q heads, `KV = 8` KV heads (**GQA-6**), `head_dim = 128`, `d_rel = 16`, `200,058` vocab |
| **Ragged MoE Routing** | `10,053` ragged experts across 48 layers (`top_k = 8`), per-layer ragged expert counts & F32 router |
| **MoE Quantization** | `IQ2_XXS` (E8 lattice) for `W13` gate/up + `IQ2_S` for `W2` down |
| **Footprint** | `96.74 GB` base model (`100.28 GB` with DSpark r1 drafter); **`106.7 GiB` peak UMA** live with unified `4 × 1M` `TQ4` KV pool |
| **Quality Witness** | **`902 / 904`** on `full-904-v4` |

---

## 2. Wave 10–12 Catalyst-AQL Architecture Milestones (`gfx1151`, `367/367` Zero-Spill)

- **Zero-Overhead 16B-Aligned SOA MoE Repack & `fdot2` / BF16 `WMMA` Kernels (`keel/include/kps/keel/inkwell_moe_soa_fdot2.hpp`)**:
  - Repacks ragged `IQ2_XXS` (`W13`) and `IQ2_S` (`W2`, 4-row/320B interleaved) expert tensors at load time with zero extra VRAM into 16-byte-aligned SOA layout for full LPDDR5X coalescing.
  - Decode (`C = 1..4`): `v_dot2_f32_f16` (`fdot2`) register-pipelined kernels (`c1` / `c4` / `c8` variants) with 8 KiB LDS staging and 2-row VGPR reuse.
  - Prefill / large batch: Wave32 BF16 `WMMA` (`wmma64` / `wmma128`) directly over SOA `IQ2_XXS` / `IQ2_S` blocks.
- **Raw Inline `Q8_0` Fused `W_o + ShortConv4` WMMA (`keel/include/kps/keel/inkwell_q8_raw_fast.hpp`)**:
  - Keeps dense `Q8_0` weights in raw GGUF layout (zero extra VRAM) and fuses `W_o` projection directly with causal `ShortConv4` decode updates in a `<= 64`-VGPR `16 × 64` BF16 WMMA kernel, paired with fused 6-slab `Q8_0` QKV projections (`q8_0_wmma16x64_fused6_f32`) and 210-WG F32 ragged router dispatch.
- **Unified `4 × 1M` Zero-Upcode 4-Bit FWHT-TurboQuant (`TQ4`) Elastic Global KV Pool**:
  - Single shared `1,048,576`-token (`--kv-pool-tokens 1048576`, `ANNUL_KV_QUANT=tq4`) Global KV pool dynamically shared across `4` `1M`-capable lanes alongside `DSpark v2` paged `TQ4` Global KV and `ShortConv4` tail rollback.
- **Lockstepped Multi-Lane Coalescing (`C = 1..4`)**:
  - Eliminates staggered-start `C = 2..4` cohort ping-pong, coalesces aligned and unaligned short prefill tails (`<= 2048` rows), and keeps `C = 4` decode lockstepped at `9.10–9.48 tok/s/lane` (`36.4–37.9 dec agg`).
- **Spotless `367 / 367` Zero-Spill HSACO**:
  - Direct `/dev/kfd` AQL submission with zero ROCm/HIP/HSA host library linkage and `0` scratch spills across all `367` compiled `gfx1151` kernels.

---

## 3. Build & Bare-Metal `4 × 1M` `TQ4` Serve Commands (Strix Halo, 128 GB UMA)

### 3A. Compile the `367`-Kernel `gfx1151` HSACO Offline (`0` Register Spills)

```sh
hipcc --genco --offload-arch=gfx1151 -O3 -std=c++20 \
  -DVELLUM_DEVICE_KERNELS_ONLY=1 -I keel/include \
  keel/src/catalyst_vellum_kernels.hip -o catalyst_vellum_gfx1151.hsaco
```

### 3B. Build `annul_vellum_executor` & `annul_vellum_peer` (Catalyst-AQL, Zero ROCm/HIP/HSA)

```sh
cmake -S . -B build-aql \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-march=native" \
  -DANNUL_BACKEND_CATALYST_AQL=ON \
  -DANNUL_BUILD_TESTS=OFF
cmake --build build-aql --target annul_vellum_executor annul_vellum_peer -j
```

### 3C. Serve `Inkling 2 Small Lean v2` (`4 × 1M` Unified `TQ4` Pool, Lockstepped `C = 1..4`)

```sh
ANNUL_KV_QUANT=tq4 \
ANNUL_CATALYST_HSACO=./catalyst_vellum_gfx1151.hsaco \
ANNUL_WIDE_DRAFT_LIMIT=2 \
ANNUL_WIDE_MULTI_DRAFT_LIMIT=0 \
./build-aql/annul_vellum_executor \
  --model /path/to/Inkling-2-Small-Lean-v2.gguf \
  --dspark /path/to/dspark-Inkling-2-Small-Lean-r1.gguf \
  --lanes 4 --ctx 1048576 --kv-pool-tokens 1048576
```

*(Pair with `annul_vellum_peer` over the binary IPC tape for multi-lane OpenAI HTTP+SSE serving, or pass `--lanes 4 --ctx 1048576 --kv-pool-tokens 1048576` from your supervisor harness.)*

---

## 4. Verified Bare-Metal Strix Halo Scaling & `500K` Needle Witness

Measured live on AMD Ryzen AI Max+ 395 (`gfx1151`, 40 CUs, 128 GB LPDDR5X UMA), `ANNUL_KV_QUANT=tq4`, `--kv-pool-tokens 1048576`, `ANNUL_WIDE_DRAFT_LIMIT=2`, `ANNUL_WIDE_MULTI_DRAFT_LIMIT=0`:

| Concurrency / Workload | Per-Lane Decode | Aggregate Decode | Prefill / Notes | Peak UMA / Faults |
|---|---:|---:|---|---|
| **`C = 1` Solo Decode** | **`18.2–21.8 tok/s`** | **`18.2–21.8 tok/s`** | DSpark r1 (`dl = 2`), zero-spill `fdot2` SOA MoE | `106.7 GiB` / `0` GPU faults |
| **`C = 2` Lockstepped** | **`13.1 tok/s`** | **`26.2 tok/s`** | Zero ping-pong cohort scheduling | `106.7 GiB` / `0` GPU faults |
| **`C = 3` Lockstepped** | **`11.1 tok/s`** | **`33.3 tok/s`** | Coalesced multi-lane decode & prefill | `106.7 GiB` / `0` GPU faults |
| **`C = 4` Lockstepped** | **`9.10–9.48 tok/s`** | **`36.4–37.9 tok/s`** | Full 4-lane lockstepped scaling on `128 GB` UMA | `106.7 GiB` / `0` GPU faults |
| **`ctx500k` Needle Recall (`492,568` tok)** | **`6.48 tok/s`** | **`6.48 tok/s`** | **`213.9 tok/s` prefill**, exact needle recall PASS | `106.7 GiB` / `0` GPU faults |
